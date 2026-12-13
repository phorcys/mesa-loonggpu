/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loong_query.h"

#include "loong_batch.h"
#include "loong_context.h"
#include "loong_context_error.h"
#include "loong_transfer.h"
#include "loong_debug.h"
#include "loong_draw.h"
#include "loong_resource.h"
#include "loong_screen.h"
#include "loong_winsys.h"

#include "pipe/p_defines.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>

/* Kernel VA map granularity. The first two words hold 64-bit samples. */
#define LOONG_QUERY_VA_SIZE 16384

static struct loong_query *
loong_query(struct pipe_query *query)
{
   return (struct loong_query *)query;
}

/* Query trace: LOONG_DBG(LOONG_DBG_DUMP_QUERY) compiles to false in an NDEBUG
 * build, so the trace is also latched from LOONG_DUMP_QUERY. */
static bool
loong_query_dump(void)
{
   return LOONG_DBG(LOONG_DBG_DUMP_QUERY) || getenv("LOONG_DUMP_QUERY") != NULL;
}

/* Elapsed-time queries carry timestamp packets on the next draw. */
static bool
loong_query_list_push(struct loong_query **list, unsigned *count, unsigned cap,
                      struct loong_query *query)
{
   if (*count >= cap) {
      loong_loge("query list overflow (cap=%u type=%u)", cap,
                 query ? (unsigned)query->type : 0);
      return false;
   }
   list[(*count)++] = query;
   return true;
}

struct pipe_query *
loong_create_query(struct pipe_context *pctx, unsigned query_type,
                   unsigned index)
{
   struct loong_context *ctx = loong_context(pctx);
   struct loong_screen *screen = loong_screen(pctx->screen);
   struct loong_winsys *ws = screen->ws;

   if (query_type != PIPE_QUERY_OCCLUSION_COUNTER &&
       query_type != PIPE_QUERY_OCCLUSION_PREDICATE &&
       query_type != PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE &&
       query_type != PIPE_QUERY_TIME_ELAPSED &&
       query_type != PIPE_QUERY_TIMESTAMP &&
       query_type != PIPE_QUERY_PRIMITIVES_GENERATED &&
       query_type != PIPE_QUERY_PRIMITIVES_EMITTED)
      return NULL;
   if (index != 0)
      return NULL;

   if (LOONG_DBG(LOONG_DBG_DUMP_QUERY))
      fprintf(stderr, "loong: create_query type=%u\n", query_type);
   struct loong_query *query = CALLOC_STRUCT(loong_query);
   if (!query)
      return NULL;
   query->type = query_type;

   const uint64_t size = LOONG_QUERY_VA_SIZE;
   const uint64_t alignment = ws->get_info(ws)->min_alignment;
   int ret = ws->bo_create(ws, size, alignment, LOONG_BO_DOMAIN_GTT,
                           LOONG_BO_CPU_ACCESS, &query->bo);
   if (ret)
      goto fail;
   loong_bo_alloc_trace("query", size, query->bo);

   struct loong_va *va = NULL;
   ret = ws->va_alloc(ws, size, alignment, &va, &query->va);
   if (ret)
      goto fail_bo;
   /* The GPU writes the result, the CPU reads it; the kernel PTE path
    * also requires the executable bit for mapped pages (the border table
    * uses READ|WRITE|EXECUTE). */
   ret = ws->bo_va_map(query->bo, 0, size, va,
                       LOONG_VA_READ | LOONG_VA_WRITE | LOONG_VA_EXECUTE);
   if (ret)
      goto fail_va;
   query->va_handle = va;

   query->ctx = ctx;
   return (struct pipe_query *)query;

fail_va:
   ws->va_free(va);
fail_bo:
   ws->bo_destroy(query->bo);
fail:
   FREE(query);
   return NULL;
}

/* Remove @query from one pending list, preserving the order of the others.
 * Returns true when it was present. */
static bool
loong_query_list_remove(struct loong_query **list, unsigned *count,
                        struct loong_query *query)
{
   for (unsigned i = 0; i < *count; ++i) {
      if (list[i] != query)
         continue;
      list[i] = list[--(*count)];
      return true;
   }
   return false;
}

void
loong_destroy_query(struct pipe_context *pctx, struct pipe_query *pquery)
{
   struct loong_query *query = loong_query(pquery);
   struct loong_context *ctx = loong_context(pctx);
   struct loong_screen *screen = loong_screen(pctx->screen);

   if (!query)
      return;
   /* The Gallium contract allows destroying a query at any time.  A query
    * that is still begun, or one whose end packet is still pending, is
    * reachable from the context's lists: leaving it there would make the next
    * suspend/resume, query flush or draw dereference freed memory.  Drop every
    * reference first, then free. */
   loong_query_list_remove(ctx->active_queries, &ctx->active_query_count,
                           query);
   loong_query_list_remove(ctx->pending_begin, &ctx->pending_begin_count,
                           query);
   loong_query_list_remove(ctx->pending_end, &ctx->pending_end_count, query);
   if (ctx->cond_query == query)
      ctx->cond_query = NULL;
   if (query->last_write)
      screen->ws->fence_reference(&query->last_write, NULL);
   /* The packets that name this VA can still be in the pending batch's IB or in
    * flight, and the BO is in that batch's residency list by raw pointer
    * (loong_draw_add_residency), so freeing either here would leave the GPU
    * writing a freed VA and leave a dangling entry for
    * loong_drm_bo_list_update.  Park the pair on the screen's retirement clock
    * instead: bo_va_unmap + va_free happen together when the grace runs, which
    * is also what stops the allocator slot leaking. */
   loong_screen_park_alloc(screen, query->bo, query->va_handle,
                           LOONG_QUERY_VA_SIZE);
   FREE(query);
}

static bool
is_occlusion(enum pipe_query_type type)
{
   return type == PIPE_QUERY_OCCLUSION_COUNTER ||
          type == PIPE_QUERY_OCCLUSION_PREDICATE ||
          type == PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE;
}

struct loong_query *
loong_query_draw_counter(struct loong_context *ctx)
{
   if (!ctx->query_flush && !ctx->query_suspended) {
      for (unsigned i = 0; i < ctx->active_query_count; ++i) {
         struct loong_query *q = ctx->active_queries[i];
         if (is_occlusion(q->type) && !q->suspended)
            return q;
      }
   }
   return NULL;
}

bool
loong_begin_query(struct pipe_context *pctx, struct pipe_query *pquery)
{
   struct loong_context *ctx = loong_context(pctx);
   struct loong_query *query = loong_query(pquery);
   if (!query || query->begun || ctx->lost || loong_context_failed(ctx))
      return false;

   if (query->type != PIPE_QUERY_TIMESTAMP &&
       ctx->active_query_count == ARRAY_SIZE(ctx->active_queries))
      return false;
   if (is_occlusion(query->type)) {
      /* Old deltas belong exclusively to the original query. Overlapping
       * brackets share only draws recorded after this point. */
      for (unsigned i = 0; i < ctx->active_query_count; i++)
         if (!loong_query_collect(ctx, ctx->active_queries[i], true))
            return false;
      if (!loong_query_collect(ctx, query, true))
         return false;
   }
   query->begun = true;
   query->ended = false;
   query->result = 0;
   query->suspended = false;
   query->complete = false;
   query->begin_draw_count = ctx->draw_count;
   /* TIMESTAMP samples the kernel-side GPU timestamp at end_query and
    * never joins the query packet/active lists. */
   if (query->type == PIPE_QUERY_TIMESTAMP)
      return true;
   const unsigned begin_slot = ctx->pending_begin_count;
   if (query->type == PIPE_QUERY_TIME_ELAPSED)
      loong_query_list_push(ctx->pending_begin, &ctx->pending_begin_count,
                            ARRAY_SIZE(ctx->pending_begin), query);
   ctx->active_queries[ctx->active_query_count++] = query;
   if (loong_query_dump())
      fprintf(stderr,
              "loong: begin_query %p type=%u slot=%u draws=%llu va=%llx\n",
              (void *)query, (unsigned)query->type, begin_slot,
              (unsigned long long)ctx->draw_count,
              (unsigned long long)query->va);
   return true;
}

bool
loong_end_query(struct pipe_context *pctx, struct pipe_query *pquery)
{
   struct loong_context *ctx = loong_context(pctx);
   struct loong_query *query = loong_query(pquery);
   if (!query || ctx->lost || loong_context_failed(ctx))
      return false;
   if (query->type == PIPE_QUERY_TIMESTAMP) {
      /* glQueryCounter reaches end_query without begin_query (Gallium
       * convention).  Standalone 0x13 packets do not retire without a
       * pipeline submission, so read the kernel-side GPU timestamp counter.
       * The counter is only meaningful once the work queued since the
       * previous sample has executed: draining the batch here makes
       * glQueryCounter ... draw ... glQueryCounter bracket the draw on the
       * GPU.  Sampling the counter while the draw is still batched would
       * measure the submit latency instead. */
      struct loong_screen *screen = loong_screen(pctx->screen);
      if (!screen->ws->query_timestamp)
         return false;
      if (!loong_batch_flush_sync(ctx) || !loong_batch_wait_all(ctx))
         return false;
      query->begun = true;
      query->ended = true;
      query->complete = true;
      query->result =
         loong_ticks_to_ns(screen->ws->query_timestamp(screen->ws));
      return true;
   }
   if (!query->begun)
      return false;

   query->ended = true;
   if (is_occlusion(query->type) || ctx->draw_count == query->begin_draw_count) {
      loong_query_list_remove(ctx->pending_begin, &ctx->pending_begin_count, query);
      loong_query_list_remove(ctx->active_queries, &ctx->active_query_count, query);
      query->complete = !query->pending_pairs;
      query->begun = false;
      return true;
   }
   if (query->type == PIPE_QUERY_PRIMITIVES_GENERATED ||
       query->type == PIPE_QUERY_PRIMITIVES_EMITTED) {
      /* Draw accounting and the GS statistics BO supply these results. A
       * counter packet cannot measure the shader's buffer stores, and a
       * drain draw would execute the application's shaders again.
       */
      if (ctx->lost || ctx->acceptance_unknown ||
          !loong_batch_flush_sync(ctx) || !loong_batch_wait_all(ctx))
         return false;
      loong_query_list_remove(ctx->pending_begin, &ctx->pending_begin_count,
                              query);
      loong_query_list_remove(ctx->active_queries, &ctx->active_query_count,
                              query);
      query->complete = true;
      query->begun = false;
      return true;
   }
   loong_query_list_push(ctx->pending_end, &ctx->pending_end_count,
                         ARRAY_SIZE(ctx->pending_end), query);
   for (unsigned i = 0; i < ctx->active_query_count; ++i) {
      if (ctx->active_queries[i] == query) {
         ctx->active_queries[i] =
            ctx->active_queries[--ctx->active_query_count];
         break;
      }
   }
   if (loong_query_dump())
      fprintf(stderr,
              "loong: end_query %p type=%u draws=%llu beg_draws=%llu"
              " (beg=%u end=%u)\n",
              (void *)query, (unsigned)query->type,
              (unsigned long long)ctx->draw_count,
              (unsigned long long)query->begin_draw_count,
              ctx->pending_begin_count, ctx->pending_end_count);
   /* Force the packets out even without an intervening draw; the flush
    * draw carries the raster-discard bit so the counter is untouched. */
   loong_query_flush(ctx);
   return !ctx->lost && !loong_context_failed(ctx);
}

bool
loong_get_query_result(struct pipe_context *pctx, struct pipe_query *pquery,
                       bool wait, union pipe_query_result *result)
{
   struct loong_query *query = loong_query(pquery);
   struct loong_context *qctx = loong_context(pctx);
   if (!query || !result || !query->ended || qctx->lost ||
       loong_context_failed(qctx))
      return false;

   if (query->pending_pairs) {
      if (!loong_query_collect(qctx, query, wait))
         return false;
      query->complete = true;
   }
   if (!query->complete)
      loong_query_flush(loong_context(pctx));
   if (!query->complete) {
      if (!wait)
         return false;
      loong_query_flush(loong_context(pctx));
   }
   if (!query->complete) {
      /* Failed/unavailable GPU data is not a CPU result.  The context loss
       * path reports failure; leave caller output and completion untouched. */
      return false;
   }

   /* The primitive counts of a counter-keyed geometry shader come from the
    * stats counter, not from the CPU accumulate: those queries complete
    * without a flush, so the readback has to happen here.  The counter is
    * read once per window and shared by the generated and emitted queries. */
   uint64_t value = query->result;
   if ((query->type == PIPE_QUERY_PRIMITIVES_EMITTED ||
        query->type == PIPE_QUERY_PRIMITIVES_GENERATED) &&
       qctx->gs_stats_pending && qctx->gs_stats_bo) {
      if (!qctx->gs_stats_read) {
         struct loong_winsys *qws = loong_screen(qctx->base.screen)->ws;
         const uint64_t timeout = wait ? UINT64_C(500000000) : 0;
         if (qctx->last_fence) {
            bool signaled = false;
            int ret = qws->fence_wait(qctx->last_fence, timeout, &signaled);
            if (ret) {
               loong_context_latch_error(qctx, ret, "query statistics fence");
               return false;
            }
            if (!signaled) return false;
         }
         if (qctx->gs_stats_size < sizeof(uint32_t) ||
             qctx->gs_stats_size > qws->bo_get_size(qctx->gs_stats_bo)) {
            loong_context_latch_error(qctx, -EINVAL, "query statistics range");
            return false;
         }
         struct loong_cpu_map map;
         if (!loong_cpu_bo_map_begin(qctx, qctx->gs_stats_bo,
               LOONG_CPU_READ | LOONG_CPU_WRITE, timeout, &map)) return false;
         uint32_t vertices;
         memcpy(&vertices, map.ptr, sizeof(vertices));
         memset(map.ptr, 0, qctx->gs_stats_size);
         if (!loong_cpu_map_end(qctx, &map)) return false;
         qctx->gs_stats_generated =
            vertices / MAX2((uint64_t)qctx->gs_stats_vpp, 1u);
         qctx->gs_stats_written =
            MIN2(qctx->gs_stats_generated, qctx->gs_stats_capacity);
         qctx->gs_stats_read = true;
      }
      value += (query->type == PIPE_QUERY_PRIMITIVES_EMITTED)
                          ? qctx->gs_stats_written
                          : qctx->gs_stats_generated;
   }

   if (loong_query_dump())
      fprintf(stderr,
              "loong: get_query_result %p type=%u result=%llu\n",
              (void *)query, (unsigned)query->type, (unsigned long long)value);
   if (query->type == PIPE_QUERY_OCCLUSION_PREDICATE ||
       query->type == PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE)
      result->b = value != 0;
   else
      result->u64 = value;
   return true;
}

static bool
loong_query_snapshot(struct loong_context *ctx, struct loong_query *query,
                      uint64_t values[2])
{
   struct loong_winsys *ws = loong_screen(ctx->base.screen)->ws;
   if (!query || !query->bo || ws->bo_get_size(query->bo) < 2 * sizeof(uint64_t)) {
      loong_context_latch_error(ctx, -EINVAL, "query snapshot range");
      return false;
   }
   struct loong_cpu_map map;
   if (!loong_cpu_bo_map_begin(ctx, query->bo, LOONG_CPU_READ,
                               UINT64_C(5000000000), &map)) return false;
   memcpy(values, map.ptr, 2 * sizeof(uint64_t));
   return loong_cpu_map_end(ctx, &map);
}

bool
loong_query_collect(struct loong_context *ctx, struct loong_query *q, bool wait)
{
   if (!q->pending_pairs)
      return true;
   struct loong_winsys *ws = loong_screen(ctx->base.screen)->ws;
   const uint64_t timeout = wait ? UINT64_C(5000000000) : 0;
   if (!q->last_write || q->pending_pairs > ws->bo_get_size(q->bo) / 16) {
      loong_context_latch_error(ctx, -EINVAL, "occlusion result range");
      return false;
   }
   bool signaled = false;
   int ret = ws->fence_wait(q->last_write, timeout, &signaled);
   if (ret || !signaled) {
      if (ret || wait)
         loong_context_latch_error(ctx, ret ? ret : -ETIME, "occlusion write fence");
      return false;
   }
   struct loong_cpu_map map;
   if (!loong_cpu_bo_map_begin(ctx, q->bo, LOONG_CPU_READ, timeout, &map))
      return false;
   uint64_t total = 0;
   for (unsigned i = 0; i < q->pending_pairs; i++) {
      uint64_t pair[2];
      memcpy(pair, (const uint8_t *)map.ptr + i * sizeof(pair), sizeof(pair));
      total += pair[1] - pair[0];
   }
   if (!loong_cpu_map_end(ctx, &map))
      return false;
   q->result += total;
   q->pending_pairs = 0;
   ws->fence_reference(&q->last_write, NULL);
   return true;
}

void
loong_query_queue_pair(struct loong_context *ctx, struct loong_query *q)
{
   /* Each EXEC depends on the preceding fence, so the newest covers all
    * earlier slots. The query BO stays parked on destruction as usual. */
   loong_screen(ctx->base.screen)->ws->fence_reference(&q->last_write, ctx->last_fence);
   q->pending_pairs++;
}

bool
loong_query_finish_draw(struct loong_context *ctx, struct loong_query *counter)
{
   uint64_t values[2];
   if (!loong_query_snapshot(ctx, counter, values))
      return false;
   if (loong_query_dump())
      fprintf(stderr, "loong: occlusion start=%llu end=%llu delta=%llu\n",
              (unsigned long long)values[0], (unsigned long long)values[1],
              (unsigned long long)(values[1] - values[0]));
   for (unsigned i = 0; i < ctx->active_query_count; ++i) {
      struct loong_query *q = ctx->active_queries[i];
      if (is_occlusion(q->type) && !q->suspended)
         q->result += values[1] - values[0];
   }
   return true;
}

bool
loong_query_readback(struct loong_context *ctx)
{
   if (ctx->lost || ctx->acceptance_unknown || loong_context_failed(ctx)) return false;
   const unsigned ne = ctx->pending_end_count;
   if (ctx->pending_begin_count > LOONG_QUERY_LIST_MAX || ne > LOONG_QUERY_LIST_MAX) {
      loong_context_latch_error(ctx, -EINVAL, "query readback list bounds");
      return false;
   }
   uint64_t end[LOONG_QUERY_LIST_MAX][2];
   for (unsigned i = 0; i < ne; i++)
      if (!loong_query_snapshot(ctx, ctx->pending_end[i], end[i]))
         return false;

   for (unsigned i = 0; i < ne; i++) {
      struct loong_query *q = ctx->pending_end[i];
      q->result = loong_ticks_to_ns(end[i][1] - end[i][0]);
      q->complete = true;
      q->begun = false;
   }
   ctx->pending_begin_count = ctx->pending_end_count = 0;
   return true;
}

/* Timestamp-only fallback when a draw cannot carry the samples. */
static void
loong_query_flush_bare(struct loong_context *ctx)
{
   if (ctx->lost || ctx->acceptance_unknown || loong_context_failed(ctx))
      return;
   if (loong_batch_has_pending(ctx) && !loong_batch_flush(ctx))
      return;
   if (ctx->pending_begin_count > LOONG_QUERY_LIST_MAX ||
       ctx->pending_end_count > LOONG_QUERY_LIST_MAX) {
      ctx->lost = true;
      return;
   }

   uint32_t ib[6 * LOONG_QUERY_LIST_MAX + 1];
   unsigned d = 0;
   for (unsigned end = 0; end < 2; end++) {
      unsigned count = end ? ctx->pending_end_count : ctx->pending_begin_count;
      unsigned selector = end ? LOONG_QUERY_SELECTOR_TIMESTAMP_END
                              : LOONG_QUERY_SELECTOR_TIMESTAMP_BEGIN;
      for (unsigned i = 0; i < count; i++) {
         struct loong_query *q = end ? ctx->pending_end[i] : ctx->pending_begin[i];
         if (!loong_batch_add_bo(ctx, q->bo))
            return;
         uint64_t va = q->va + end * 8;
         ib[d++] = (selector << 8) | LOONG_QUERY_TIMESTAMP_OPCODE;
         ib[d++] = (uint32_t)va;
         ib[d++] = (uint32_t)(va >> 32);
      }
   }
   if (!d)
      return;
   ib[d++] = UINT32_C(0xf05);
   if (ctx->pending_begin_count ? loong_batch_sync_submit_reset(ctx, ib, d)
                                : loong_batch_sync_submit(ctx, ib, d))
      loong_query_readback(ctx);
}

void
loong_query_flush(struct loong_context *ctx)
{
   if (ctx->lost || ctx->acceptance_unknown || loong_context_failed(ctx)) return;
   if (!ctx->pending_begin_count && !ctx->pending_end_count)
      return;

   if (ctx->vs && ctx->fs && ctx->framebuffer.nr_cbufs &&
       ctx->framebuffer.cbufs[0].texture) {
      const unsigned failures_before = ctx->draw_failures;
      ctx->query_flush = true;
      struct pipe_draw_info info = {0};
      info.mode = MESA_PRIM_POINTS;
      info.instance_count = 1;
      struct pipe_draw_start_count_bias draw = {
         .count = 1,
      };
      /* glEndQuery runs before glEndTransformFeedback: the transform
       * feedback targets are still bound and the flush draw would emit one
       * stray record at the advanced offset.  Hide the targets for this draw;
       * the argument descriptor then packs zero and the VS-direct stores drop
       * past the size gate. */
      const unsigned so_count_saved = ctx->so_target_count;
      ctx->so_target_count = 0;
      loong_draw_vbo(&ctx->base, &info, 0, NULL, &draw, 1);
      ctx->so_target_count = so_count_saved;
      ctx->query_flush = false;
      if (ctx->draw_failures != failures_before)
         loong_query_flush_bare(ctx);
      return;
   }

   loong_query_flush_bare(ctx);
}

bool
loong_primitives_query_active(struct loong_context *ctx)
{
   for (unsigned i = 0; i < ctx->active_query_count; ++i) {
      const struct loong_query *query = ctx->active_queries[i];
      if ((query->type == PIPE_QUERY_PRIMITIVES_GENERATED ||
           query->type == PIPE_QUERY_PRIMITIVES_EMITTED) &&
          !query->suspended)
         return true;
   }
   return false;
}

void
loong_query_init(struct loong_context *ctx)
{
   ctx->base.create_query = loong_create_query;
   ctx->base.destroy_query = loong_destroy_query;
   ctx->base.begin_query = loong_begin_query;
   ctx->base.end_query = loong_end_query;
   ctx->base.get_query_result = loong_get_query_result;
   ctx->base.render_condition = loong_render_condition;
   ctx->base.set_active_query_state = loong_set_active_query_state;
}

/* Meta draws contribute to elapsed time, but not to application counters. */
void
loong_set_active_query_state(struct pipe_context *pctx, bool enable)
{
   struct loong_context *ctx = loong_context(pctx);
   if (ctx->query_suspended == !enable)
      return;
   loong_state_generation_bump(ctx);
   ctx->query_suspended = !enable;
   for (unsigned i = 0; i < ctx->active_query_count; ++i) {
      struct loong_query *q = ctx->active_queries[i];
      if (is_occlusion(q->type) || q->type == PIPE_QUERY_PRIMITIVES_GENERATED ||
          q->type == PIPE_QUERY_PRIMITIVES_EMITTED)
         q->suspended = !enable;
   }
}

void
loong_render_condition(struct pipe_context *pctx, struct pipe_query *query,
                       bool condition, enum pipe_render_cond_flag mode)
{
   struct loong_context *ctx = loong_context(pctx);
   ctx->cond_query = query;
   ctx->cond_invert = condition;
   ctx->cond_mode = mode;
   if (LOONG_DBG(LOONG_DBG_DUMP_QUERY))
      fprintf(stderr, "loong: render_condition query=%p invert=%d\n",
              (void *)query, condition);
}

/* True when the active render condition is satisfied.  Every query result is
 * available by the time its end flushed, so WAIT/NO_WAIT and BY_REGION
 * collapse to one check. */
bool
loong_render_condition_active(struct pipe_context *pctx)
{
   struct loong_context *ctx = loong_context(pctx);
   if (!ctx->cond_query)
      return true;

   union pipe_query_result result = {0};
   if (!loong_get_query_result(pctx, ctx->cond_query, true, &result))
      return false;
   if (LOONG_DBG(LOONG_DBG_DUMP_QUERY))
      fprintf(stderr, "loong: render_condition_active result=%llu invert=%d\n",
              (unsigned long long)result.u64, ctx->cond_invert);
   /* condition=false: render when nonzero; condition=true (inverted):
    * render when zero. */
   const bool truth = result.u64 != 0;
   return truth != ctx->cond_invert;
}
