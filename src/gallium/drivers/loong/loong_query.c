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

/* The kernel VA map requires 16K GPU-page granularity; the result occupies
 * the first 8 bytes of a 16K CPU-accessible BO.  Created and unmapped with
 * the same size. */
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

/* The begin/end/partial packet lists are sized for the reachable state:
 * timestamp queries never join them, end_query flushes immediately and query
 * suspend flushes before resuming.  A change that breaks that invariant fails
 * this check instead of dropping a query from its submission. */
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

   /* The occlusion counter and the time-elapsed timestamps share one packet
    * form.  The ARB_occlusion_query2 predicate variants use the same hardware
    * selector: the frontend reduces the returned sample count to a boolean.
    * TIMESTAMP is a single end sample of the timestamp packet. */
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

   /* The kernel VA map requires 16K GPU-page granularity; the result
    * occupies the first 8 bytes of a 16K CPU-accessible BO. */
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
   loong_query_list_remove(ctx->pending_partial, &ctx->pending_partial_count,
                           query);
   if (ctx->cond_query == query)
      ctx->cond_query = NULL;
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

/* Submit one raster-discarded point draw on its own.  The occlusion counter is
 * an asynchronous accumulator whose increments for a draw are posted when a
 * later draw completes, not when the sample packet executes, so a sample that
 * rides the same buffer as the draw that drains the pipeline still misses the
 * fragments of everything submitted before it.  The start sample is therefore
 * taken in the submission after the drain draw; the end sample stays on its
 * drain draw's buffer. */
static void
loong_query_drain_draw(struct loong_context *ctx)
{
   if (ctx->lost || ctx->acceptance_unknown)
      return;
   if (!ctx->vs || !ctx->fs || !ctx->framebuffer.nr_cbufs ||
       !ctx->framebuffer.cbufs[0].texture)
      return;
   struct pipe_draw_info info = {0};
   info.mode = MESA_PRIM_POINTS;
   info.instance_count = 1;
   struct pipe_draw_start_count_bias draw = {.count = 1};
   /* Same transform-feedback hazard as the flush draw in loong_query_flush():
    * the drain must not emit a stray streamout record. */
   const unsigned so_saved = ctx->so_target_count;
   ctx->query_flush = true;
   ctx->so_target_count = 0;
   loong_draw_vbo(&ctx->base, &info, 0, NULL, &draw, 1);
   ctx->so_target_count = so_saved;
   ctx->query_flush = false;
}

/* Issue the deferred start sample for any begun occlusion bracket, right
 * before the first draw that reaches the pipeline.  The pair matters: the
 * drain draw posts the increments of everything submitted before the bracket,
 * and the following submission carries the sample itself, so an increment can
 * never land after the sample it belongs before.  Deferring it here instead of
 * issuing it in begin_query is what lets an empty bracket complete without
 * submitting. */
void
loong_query_flush_pending_begin(struct loong_context *ctx)
{
   if (!ctx || ctx->lost || ctx->acceptance_unknown || ctx->query_flush)
      return;
   bool pending = false;
   for (unsigned i = 0; i < ctx->pending_begin_count; ++i)
      if (ctx->pending_begin[i]->begin_sample_pending) {
         pending = true;
         break;
      }
   if (!pending)
      return;
   loong_query_drain_draw(ctx);
   loong_query_flush(ctx);
}

bool
loong_begin_query(struct pipe_context *pctx, struct pipe_query *pquery)
{
   struct loong_context *ctx = loong_context(pctx);
   struct loong_query *query = loong_query(pquery);
   if (!query || query->begun || ctx->lost || loong_context_failed(ctx))
      return false;

   /* The counter-based query types share the device-global counters, so two
    * contexts cannot isolate their brackets; only a single client's bracket is
    * exact, which is what the hardware can offer this driver. */
   query->begun = true;
   query->ended = false;
   query->result = 0;
   query->partial = 0;
   query->suspended = false;
   query->complete = false;
   query->begin_draw_count = ctx->draw_count;
   /* TIMESTAMP samples the kernel-side GPU timestamp at end_query and
    * never joins the query packet/active lists. */
   if (query->type == PIPE_QUERY_TIMESTAMP)
      return true;
   const unsigned begin_slot = ctx->pending_begin_count;
   const bool counter_type =
      query->type == PIPE_QUERY_OCCLUSION_COUNTER ||
      query->type == PIPE_QUERY_OCCLUSION_PREDICATE ||
      query->type == PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE;
   /* The start sample is deferred to the first draw that reaches the pipeline
    * (loong_query_flush_pending_begin): an empty bracket must not submit
    * anything, and the same drain-then-sample pair is issued just before that
    * first draw instead of inside begin_query. */
   if (counter_type)
      query->begin_sample_pending = true;
   loong_query_list_push(ctx->pending_begin, &ctx->pending_begin_count,
                         ARRAY_SIZE(ctx->pending_begin), query);
   if (ctx->active_query_count < ARRAY_SIZE(ctx->active_queries))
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
   if (ctx->draw_count == query->begin_draw_count && query->partial == 0) {
      /* No application draw happened inside the bracket: the hardware
       * counter is untouched, so the result is zero.  Completing here avoids
       * a bare query IB, which faults on the GPU when no shader state is
       * bound. */
      for (unsigned i = 0; i < ctx->pending_begin_count; ++i) {
         if (ctx->pending_begin[i] == query) {
            ctx->pending_begin[i] =
               ctx->pending_begin[--ctx->pending_begin_count];
            break;
         }
      }
      for (unsigned i = 0; i < ctx->active_query_count; ++i) {
         if (ctx->active_queries[i] == query) {
            ctx->active_queries[i] =
               ctx->active_queries[--ctx->active_query_count];
            break;
         }
      }
      query->result = 0;
      query->complete = true;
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
      query->result += query->partial;
      query->partial = 0;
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
              "loong: get_query_result %p type=%u result=%llu begin=%llu"
              " partial=%llu complete=%d\n",
              (void *)query, (unsigned)query->type,
              (unsigned long long)query->result,
              (unsigned long long)query->begin_sample,
              (unsigned long long)query->partial, (int)query->complete);
   if (query->type == PIPE_QUERY_OCCLUSION_PREDICATE ||
       query->type == PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE)
      result->b = value != 0;
   else
      result->u64 = value;
   return true;
}

static bool
loong_query_snapshot(struct loong_context *ctx, struct loong_query *query,
                      uint64_t values[3])
{
   struct loong_winsys *ws = loong_screen(ctx->base.screen)->ws;
   if (!query || !query->bo || ws->bo_get_size(query->bo) < 3 * sizeof(uint64_t)) {
      loong_context_latch_error(ctx, -EINVAL, "query snapshot range");
      return false;
   }
   struct loong_cpu_map map;
   if (!loong_cpu_bo_map_begin(ctx, query->bo, LOONG_CPU_READ,
                               UINT64_C(5000000000), &map)) return false;
   memcpy(values, map.ptr, 3 * sizeof(uint64_t));
   return loong_cpu_map_end(ctx, &map);
}

bool
loong_query_readback(struct loong_context *ctx)
{
   if (ctx->lost || ctx->acceptance_unknown || loong_context_failed(ctx)) return false;
   const unsigned nb = ctx->pending_begin_count, ne = ctx->pending_end_count,
                  np = ctx->pending_partial_count;
   if (nb > LOONG_QUERY_LIST_MAX || ne > LOONG_QUERY_LIST_MAX || np > LOONG_QUERY_LIST_MAX) {
      loong_context_latch_error(ctx, -EINVAL, "query readback list bounds");
      return false;
   }
   uint64_t begin[LOONG_QUERY_LIST_MAX][3], end[LOONG_QUERY_LIST_MAX][3],
            partial[LOONG_QUERY_LIST_MAX][3];
   for (unsigned i = 0; i < nb; i++)
      if (ctx->pending_begin[i]->begin_sample_pending &&
          !loong_query_snapshot(ctx, ctx->pending_begin[i], begin[i])) return false;
   for (unsigned i = 0; i < ne; i++)
      if (!loong_query_snapshot(ctx, ctx->pending_end[i], end[i])) return false;
   for (unsigned i = 0; i < np; i++)
      if (!loong_query_snapshot(ctx, ctx->pending_partial[i], partial[i])) return false;

   /* A query may carry its first and last sample in the same submission.
    * Install the new base and partial contribution before calculating end. */
   for (unsigned i = 0; i < nb; i++) {
      struct loong_query *q = ctx->pending_begin[i];
      if (!q->begin_sample_pending) continue;
      q->begin_sample = q->sample_base = begin[i][2];
      q->begin_sample_pending = false;
   }
   for (unsigned i = 0; i < np; i++) {
      struct loong_query *q = ctx->pending_partial[i];
      q->partial += partial[i][1] - q->sample_base;
   }
   for (unsigned i = 0; i < ne; i++) {
      struct loong_query *q = ctx->pending_end[i];
      if (q->type == PIPE_QUERY_TIME_ELAPSED)
         q->result = loong_ticks_to_ns(end[i][1] - end[i][0]);
      else if (q->type == PIPE_QUERY_TIMESTAMP)
         q->result = loong_ticks_to_ns(end[i][0]);
      else if (q->type == PIPE_QUERY_PRIMITIVES_EMITTED ||
               q->type == PIPE_QUERY_PRIMITIVES_GENERATED)
         q->result += q->partial;
      else
         q->result = end[i][0] - q->sample_base + q->partial;
      q->complete = true;
      q->begun = false;
   }
   ctx->pending_begin_count = ctx->pending_end_count = ctx->pending_partial_count = 0;
   return true;
}

/* Emit the pending query packets as a tiny standalone IB holding just the
 * reset (0x0d) and sample (0x0c) packets -- no state block, no draw.  Used for
 * empty brackets and as the fallback when no valid draw can carry the end. */
static void
loong_query_flush_bare(struct loong_context *ctx)
{
      if (ctx->lost || ctx->acceptance_unknown || loong_context_failed(ctx)) return;
      if (loong_batch_has_pending(ctx) && !loong_batch_flush(ctx)) return;
      const unsigned begin_count = ctx->pending_begin_count;
      const unsigned end_count = ctx->pending_end_count;
      const unsigned partial_count = ctx->pending_partial_count;
      if (begin_count > LOONG_QUERY_LIST_MAX || end_count > LOONG_QUERY_LIST_MAX ||
          partial_count > LOONG_QUERY_LIST_MAX) {
         ctx->lost = true;
         return;
      }
      if (!begin_count && !end_count && !partial_count) return;
      unsigned begin_dwords = 0;
      for (unsigned i = 0; i < begin_count; i++)
         begin_dwords +=
            (ctx->pending_begin[i]->type == PIPE_QUERY_TIME_ELAPSED ||
             ctx->pending_begin[i]->type == PIPE_QUERY_TIMESTAMP) ? 3
            : ctx->pending_begin[i]->begin_sample_pending ? 0
                                                          : 1;
      /* A start sample is a sample packet (3 dwords) written into the third
       * slot; it travels with the end packets so both are read the same way. */
      unsigned begin_sample_dwords = 0;
      for (unsigned i = 0; i < begin_count; i++)
         if (ctx->pending_begin[i]->begin_sample_pending)
            begin_sample_dwords += 3;
      /* A standalone query submission is exactly
       * [begin][end][va_lo][va_hi][0xf05]: the packets carry no state header
       * (a leading 0x3 belongs to the 528-dword state block, not to the query
       * command) and the stream must end with one bare 0xf05 terminator - a
       * misaligned parser runs the following draws off into unmapped VAs. */
      const unsigned ib_dwords =
         begin_dwords + begin_sample_dwords + (end_count + partial_count) * 3 + 1;
      uint32_t ib[3 * LOONG_QUERY_LIST_MAX * 3 + 1];
      unsigned d = 0;
      for (unsigned i = 0; i < begin_count; i++) {
         const struct loong_query *query = ctx->pending_begin[i];
         if (query->type == PIPE_QUERY_TIME_ELAPSED ||
             query->type == PIPE_QUERY_TIMESTAMP) {
            ib[d++] = (LOONG_QUERY_SELECTOR_TIMESTAMP_BEGIN << 8) |
                      LOONG_QUERY_TIMESTAMP_OPCODE;
            ib[d++] = (uint32_t)query->va;
            ib[d++] = (uint32_t)(query->va >> 32);
         } else if (!query->begin_sample_pending) {
            ib[d++] =
               (loong_query_selector(query->type) << 8) | UINT32_C(0x0d);
         }
      }
      for (unsigned i = 0; i < begin_count; i++) {
         const struct loong_query *query = ctx->pending_begin[i];
         if (!query->begin_sample_pending)
            continue;
         ib[d++] = (loong_query_selector(query->type) << 8) | UINT32_C(0x0c);
         ib[d++] = (uint32_t)(query->va + 16);
         ib[d++] = (uint32_t)((query->va + 16) >> 32);
      }
      for (unsigned i = 0; i < end_count; i++) {
         const struct loong_query *query = ctx->pending_end[i];
         if (query->type == PIPE_QUERY_TIME_ELAPSED) {
            ib[d++] = (LOONG_QUERY_SELECTOR_TIMESTAMP_END << 8) |
                      LOONG_QUERY_TIMESTAMP_OPCODE;
            ib[d++] = (uint32_t)(query->va + 8);
            ib[d++] = (uint32_t)((query->va + 8) >> 32);
         } else if (query->type == PIPE_QUERY_TIMESTAMP) {
            ib[d++] = (LOONG_QUERY_SELECTOR_TIMESTAMP_END << 8) |
                      LOONG_QUERY_TIMESTAMP_OPCODE;
            ib[d++] = (uint32_t)(query->va + 8);
            ib[d++] = (uint32_t)((query->va + 8) >> 32);
         } else {
            ib[d++] = (loong_query_selector(query->type) << 8) | UINT32_C(0x0c);
            ib[d++] = (uint32_t)query->va;
            ib[d++] = (uint32_t)(query->va >> 32);
         }
      }
      for (unsigned i = 0; i < partial_count; i++) {
         const struct loong_query *query = ctx->pending_partial[i];
         ib[d++] = (loong_query_selector(query->type) << 8) | UINT32_C(0x0c);
         ib[d++] = (uint32_t)(query->va + 8);
         ib[d++] = (uint32_t)((query->va + 8) >> 32);
      }
      /* Bare terminator: without it the packets never retire and the fence
       * never signals. */
      ib[d++] = UINT32_C(0xf05);
      if (d != ib_dwords || d > ARRAY_SIZE(ib)) {
         ctx->lost = true;
         return;
      }
      /* All query writes participate in the same owned residency/acceptance
       * path as ordinary standalone work, including begin-only timestamps. */
      for (unsigned i = 0; i < begin_count; ++i)
         if (!loong_batch_add_bo(ctx, ctx->pending_begin[i]->bo)) return;
      for (unsigned i = 0; i < end_count; ++i)
         if (!loong_batch_add_bo(ctx, ctx->pending_end[i]->bo)) return;
      for (unsigned i = 0; i < partial_count; ++i)
         if (!loong_batch_add_bo(ctx, ctx->pending_partial[i]->bo)) return;
      if (!(begin_count ? loong_batch_sync_submit_reset(ctx, ib, ib_dwords)
                        : loong_batch_sync_submit(ctx, ib, ib_dwords)))
         return;

      loong_query_readback(ctx);

      return;
}

void
loong_query_flush(struct loong_context *ctx)
{
   if (ctx->lost || ctx->acceptance_unknown || loong_context_failed(ctx)) return;
   if (!ctx->pending_begin_count && !ctx->pending_end_count &&
       !ctx->pending_partial_count)
      return;

   /* Prefer the raster-discarded point draw: the begin (0x0d) and end (0x0c)
    * packets ride one IB around a real draw, whose pipeline drain orders the
    * async counter reset before the sample.  A bare [0x0d][0x0c] IB races -
    * the sample can read the pre-reset value - so it is only the fallback
    * when no valid draw can carry the packets (no shaders/framebuffer, or
    * every draw fails resource validation). */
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

/* Whether a pending-end query's begin (0x0d reset) is also riding this
 * submission; decides if its 0x0c sample must go before or after the draw. */
bool
loong_query_begin_in_submission(const struct loong_context *ctx,
                                const struct loong_query *query)
{
   for (unsigned j = 0; j < ctx->pending_begin_count; j++)
      if (ctx->pending_begin[j] == query)
         return true;
   return false;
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

/* The blitter suspends active queries around its internal draws
 * (util_blitter_set_running_flag).  With the device-global counter the
 * only way to exclude the meta draws is to close the bracket around
 * them: sample the accumulated count into the query's second slot, and
 * re-open the bracket (0x0d reset) when the queries resume.  The final
 * result sums the pre-suspension partial and the post-resume count. */
void
loong_set_active_query_state(struct pipe_context *pctx, bool enable)
{
   struct loong_context *ctx = loong_context(pctx);
   loong_state_generation_bump(ctx);

   if (!enable) {
      if (ctx->query_suspended)
         return;
      ctx->query_suspended = true;
      for (unsigned i = 0; i < ctx->active_query_count; ++i) {
         struct loong_query *query = ctx->active_queries[i];
         /* The sample-count split applies to the occlusion counter only;
          * the blitter's wall-clock time legitimately belongs inside a
          * TIME_ELAPSED bracket.  CPU-accumulated primitive queries just
          * stop accumulating while suspended. */
         const bool suspend =
            query->type == PIPE_QUERY_OCCLUSION_COUNTER ||
            query->type == PIPE_QUERY_OCCLUSION_PREDICATE ||
            query->type == PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE ||
            query->type == PIPE_QUERY_PRIMITIVES_GENERATED ||
            query->type == PIPE_QUERY_PRIMITIVES_EMITTED;
         if (!suspend || query->suspended)
            continue;
         query->suspended = true;
         if ((query->type == PIPE_QUERY_OCCLUSION_COUNTER ||
              query->type == PIPE_QUERY_OCCLUSION_PREDICATE ||
              query->type == PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE))
            loong_query_list_push(ctx->pending_partial,
                                  &ctx->pending_partial_count,
                                  ARRAY_SIZE(ctx->pending_partial), query);
      }
      /* The partial sample has to see the increments of the last application
       * draw, and the counter posts them when a *later* draw completes: without
       * a drain draw in between, those increments land in the post-resume
       * bracket instead of the pre-suspension partial.  The blitter clears that
       * follow an occluded draw are exactly that shape. */
      if (ctx->pending_partial_count)
         loong_query_drain_draw(ctx);
      loong_query_flush(ctx);
      return;
   }

   if (!ctx->query_suspended)
      return;
   ctx->query_suspended = false;
   for (unsigned i = 0; i < ctx->active_query_count; ++i) {
      struct loong_query *query = ctx->active_queries[i];
      if (!query->suspended)
         continue;
      query->suspended = false;
      if ((query->type == PIPE_QUERY_OCCLUSION_COUNTER ||
           query->type == PIPE_QUERY_OCCLUSION_PREDICATE ||
           query->type == PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE) &&
          ctx->pending_begin_count < ARRAY_SIZE(ctx->pending_begin)) {
         /* The re-opened bracket restarts the counter (0x0d), so later
          * samples are measured from zero (loong_query.h sample_base). */
         query->sample_base = 0;
         query->begin_sample_pending = false;
         ctx->pending_begin[ctx->pending_begin_count++] = query;
      }
   }
}

void
loong_render_condition(struct pipe_context *pctx, struct pipe_query *query,
                       bool condition, enum pipe_render_cond_flag mode)
{
   struct loong_context *ctx = loong_context(pctx);

   /* The state tracker owns the reference; it clears the condition
    * (query=NULL) before the query object can be destroyed. */
   ctx->cond_query = query;
   ctx->cond_invert = condition;
   ctx->cond_mode = mode;
   if (LOONG_DBG(LOONG_DBG_DUMP_QUERY))
      fprintf(stderr, "loong: render_condition query=%p invert=%d mode=%u\n",
              (void *)query, condition, mode);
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
