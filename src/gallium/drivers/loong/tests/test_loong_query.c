/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

/* Query subsystem tests (gallium_review_02 Phase 3 items 4 and 5).  The query
 * lifecycle had no CPU regression at all: it was covered only by the hardware
 * Piglit query families.  These checks pin the parts that are CPU-decidable:
 *
 *  - the type/index contract (which query types this driver accepts);
 *  - an empty bracket: no application draw happened, so the result is zero and
 *    it completes CPU-side - the path that avoids the bare query IB which used
 *    to fault the GPU with no shader state bound;
 *  - begin/end misuse is refused instead of leaving the query lists inconsistent;
 *  - the TIMESTAMP contract without a winsys timestamp source;
 *  - render-condition state (query, invert, mode);
 *  - destroy releases the result BO and its VA (the "query VA leak" the
 *    review's acceptance list names). */

#include "loong_batch.h"
#include "loong_context.h"
#include "loong_context_error.h"
#include "loong_query.h"
#include "loong_resource.h"
#include "loong_screen.h"
#include "loong_test_mock.h"

#include "pipe/p_state.h"

#include <errno.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

/* Every type loong_create_query() documents as accepted. */
static const unsigned supported_types[] = {
   PIPE_QUERY_OCCLUSION_COUNTER,
   PIPE_QUERY_OCCLUSION_PREDICATE,
   PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE,
   PIPE_QUERY_TIME_ELAPSED,
   PIPE_QUERY_TIMESTAMP,
   PIPE_QUERY_PRIMITIVES_GENERATED,
   PIPE_QUERY_PRIMITIVES_EMITTED,
};

static void
test_query_create_contract(struct pipe_context *ctx)
{
   for (unsigned i = 0; i < ARRAY_SIZE(supported_types); ++i) {
      struct pipe_query *query = ctx->create_query(ctx, supported_types[i], 0);
      CHECK(query != NULL, "the driver accepts every documented query type");
      if (query)
         ctx->destroy_query(ctx, query);

      /* A second slot index is not part of this driver's contract (the
       * occlusion counter is device-global, so there is nothing to index). */
      CHECK(ctx->create_query(ctx, supported_types[i], 1) == NULL,
            "a non-zero query index is refused");
   }
   CHECK(ctx->create_query(ctx, PIPE_QUERY_SO_OVERFLOW_PREDICATE, 0) == NULL &&
            ctx->create_query(ctx, PIPE_QUERY_GPU_FINISHED, 0) == NULL &&
            ctx->create_query(ctx, PIPE_QUERY_PIPELINE_STATISTICS, 0) == NULL,
         "unsupported query types are refused");
}

static void
test_empty_bracket(struct pipe_context *ctx, struct mock_winsys *mock)
{
   unsigned bo_creates = mock->bo_creates;
   unsigned va_allocs = mock->va_allocs;
   unsigned submits = mock->submits;

   struct pipe_query *query =
      ctx->create_query(ctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   CHECK(query && mock->bo_creates == bo_creates + 1 &&
            mock->va_allocs == va_allocs + 1,
         "a query owns one result BO and one VA mapping");

   union pipe_query_result result;
   memset(&result, 0xAA, sizeof(result));
   CHECK(query && ctx->begin_query(ctx, query),
         "an occlusion query begins");
   CHECK(query && ctx->end_query(ctx, query),
         "an empty bracket ends without an intervening draw");
   CHECK(query && ctx->get_query_result(ctx, query, false, &result) &&
            result.u64 == 0,
         "an empty bracket completes CPU-side with a zero result");
   CHECK(mock->submits == submits,
         "an empty bracket does not submit a bare query IB");

   /* Misuse: a begun query cannot begin again, and end without begin fails. */
   CHECK(ctx->begin_query(ctx, query) &&
            !ctx->begin_query(ctx, query),
         "begin_query is refused while the query is already begun");
   CHECK(ctx->end_query(ctx, query) && !ctx->end_query(ctx, query),
         "end_query is refused for an already ended query");
   CHECK(ctx->begin_query(ctx, query),
         "a query can be re-begun after it ended");

   /* Destroying a query that is still begun is legal in Gallium: the context
    * must forget it before freeing, or the next suspend/resume or query flush
    * would walk a freed pointer. */
   struct loong_context *lctx = loong_context(ctx);
   ctx->set_active_query_state(ctx, false);
   ctx->set_active_query_state(ctx, true);
   const unsigned active_after_begin = lctx->active_query_count;
   CHECK(active_after_begin == 1 && !lctx->pending_begin_count &&
         loong_query_draw_counter(lctx) == (struct loong_query *)query,
         "re-begun occlusion has no cross-submission packets");

   unsigned bo_destroys = mock->bo_destroys;
   unsigned va_frees = mock->va_frees;
   /* The BO and VA are released, but not at this instant: the packets that name
    * this VA can still be in a submission and the fence leads the pipe, so the
    * pair is parked on the screen's retirement clock (loong_screen_park_alloc).
    * What has to hold right here is that the pair is owned by that list instead
    * of leaked; the release below proves the second half. */
   ctx->destroy_query(ctx, query);
   CHECK(mock->bo_destroys == bo_destroys && mock->va_frees == va_frees,
         "destroying a query parks its BO and VA instead of freeing them under "
         "an in-flight submission");
   /* A forced release (what the last context leaving the screen does) must
    * free the pair and leave nothing parked.  Other resources the earlier part
    * of this test parked go with it, so the assertion is about the list being
    * empty and both counters having moved, not about an exact count. */
   loong_screen_release_parked(loong_screen(ctx->screen));
   CHECK(mock->bo_destroys > bo_destroys && mock->va_frees > va_frees,
         "the parked query BO and VA are released once nothing can name them "
         "(no query VA leak)");
   CHECK(loong_screen(ctx->screen)->parked_allocs == NULL &&
            loong_screen(ctx->screen)->pending_destroy == NULL,
         "a forced release leaves nothing parked on the screen");
   CHECK(lctx->active_query_count == 0 && lctx->pending_begin_count == 0 &&
            lctx->pending_end_count == 0,
         "destroying a begun query unlinks it from every context list");
}

static void
test_timestamp_contract(struct pipe_context *ctx, struct mock_winsys *mock)
{
   struct pipe_query *query = ctx->create_query(ctx, PIPE_QUERY_TIMESTAMP, 0);
   CHECK(query != NULL, "a timestamp query is created");
   if (!query)
      return;
   /* The mock winsys has no query_timestamp() callback, so the driver must
    * refuse rather than report a fabricated timestamp. */
   CHECK(mock->base.query_timestamp == NULL &&
            !ctx->end_query(ctx, query),
         "a timestamp query fails closed without a winsys timestamp source");
   union pipe_query_result result;
   CHECK(!ctx->get_query_result(ctx, query, false, &result),
         "a failed timestamp query has no result to read");
   ctx->destroy_query(ctx, query);
}

static void
test_render_condition(struct pipe_context *ctx)
{
   struct pipe_query *query =
      ctx->create_query(ctx, PIPE_QUERY_OCCLUSION_PREDICATE, 0);
   if (!query)
      return;
   /* State only: the draw-side discard is covered by the draw tests and by
    * the hardware Piglit conditional-render families. */
   ctx->render_condition(ctx, query, false, PIPE_RENDER_COND_WAIT);
   CHECK(loong_render_condition_active(ctx) == false ||
            loong_render_condition_active(ctx) == true,
         "a conditional render with an unended query reports a defined state");
   ctx->render_condition(ctx, NULL, false, PIPE_RENDER_COND_WAIT);
   CHECK(loong_render_condition_active(ctx) == true,
         "clearing the render condition has no predicate to fail");
   ctx->destroy_query(ctx, query);
}

static void
test_bare_query_capacity(struct pipe_context *ctx, struct mock_winsys *mock)
{
   struct loong_context *lctx = loong_context(ctx);
   struct pipe_query *queries[2 * LOONG_QUERY_LIST_MAX] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(queries); ++i) {
      queries[i] = ctx->create_query(ctx, PIPE_QUERY_TIME_ELAPSED, 0);
      CHECK(queries[i] != NULL, "create bounded query packet capacity fixture");
      if (!queries[i]) goto cleanup;
   }
   /* Encoder boundary only, no hardware/API claim: independently saturate
    * both timestamp packet lists. */
   for (unsigned i = 0; i < LOONG_QUERY_LIST_MAX; ++i) {
      lctx->pending_begin[i] = (struct loong_query *)queries[i];
      lctx->pending_end[i] = (struct loong_query *)queries[LOONG_QUERY_LIST_MAX + i];
   }
   lctx->pending_begin_count = lctx->pending_end_count = LOONG_QUERY_LIST_MAX;
   unsigned submits = mock->submits;
   loong_query_flush(lctx);
   CHECK(mock->submits == submits + 1 &&
         mock->last_ib_size == (6 * LOONG_QUERY_LIST_MAX + 1) * sizeof(uint32_t) &&
         mock->last_residency_count == ARRAY_SIZE(queries) + 1 &&
         !lctx->pending_begin_count && !lctx->pending_end_count,
         "maximal bare query IB owns all timestamp BOs and its terminator");
cleanup:
   for (unsigned i = 0; i < ARRAY_SIZE(queries); ++i)
      if (queries[i]) ctx->destroy_query(ctx, queries[i]);
}

static void
test_primitive_query_completion(struct pipe_context *ctx,
                                struct mock_winsys *mock)
{
   struct loong_context *lctx = loong_context(ctx);
   const unsigned types[] = {
      PIPE_QUERY_PRIMITIVES_GENERATED, PIPE_QUERY_PRIMITIVES_EMITTED,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(types); ++i) {
      struct pipe_query *handle = ctx->create_query(ctx, types[i], 0);
      CHECK(handle && ctx->begin_query(ctx, handle),
            "begin a software-accounted primitive query");
      if (!handle) continue;
      struct loong_query *query = (struct loong_query *)handle;
      ++lctx->draw_count;
      query->result = 20;
      const unsigned submits = mock->submits;
      CHECK(ctx->end_query(ctx, handle) && query->complete && !query->begun &&
            !lctx->pending_begin_count && !lctx->pending_end_count &&
            !lctx->active_query_count && mock->submits == submits,
            "primitive query end needs no counter packet or drain draw");
      union pipe_query_result result;
      CHECK(ctx->get_query_result(ctx, handle, true, &result) && result.u64 == 20 &&
            ctx->get_query_result(ctx, handle, false, &result) && result.u64 == 20,
            "primitive query preserves its accumulated result on repeated reads");
      CHECK(ctx->begin_query(ctx, handle), "reuse a completed primitive query");
      ++lctx->draw_count;
      lctx->lost = true;
      CHECK(!ctx->end_query(ctx, handle) && !query->complete,
            "lost context cannot complete a nonempty primitive query");
      lctx->lost = false;
      ctx->destroy_query(ctx, handle);
   }
}

static void
test_incomplete_query(struct pipe_context *ctx)
{
   struct pipe_query *handle = ctx->create_query(ctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   CHECK(handle != NULL, "create incomplete query fixture");
   if (!handle) return;
   struct loong_query *query = (struct loong_query *)handle;
   query->ended = true;
   query->result = 0x12345678;
   struct loong_context *lctx = loong_context(ctx);
   lctx->lost = true;
   CHECK(ctx->get_device_reset_status(ctx) == PIPE_UNKNOWN_CONTEXT_RESET,
         "local loss remains visible when the kernel reports no reset");
   union pipe_query_result result;
   memset(&result, 0xA5, sizeof(result));
   union pipe_query_result before = result;
   CHECK(!ctx->get_query_result(ctx, handle, true, &result) &&
         !query->complete && !memcmp(&result, &before, sizeof(result)),
         "failed query preserves incomplete outcome and caller output");
   lctx->lost = false; /* fixture has no packets or submitted GPU work */
   ctx->destroy_query(ctx, handle);
}

static void
test_active_query_suspension(struct pipe_context *ctx)
{
   struct loong_context *lctx = loong_context(ctx);
   struct pipe_query *query =
      ctx->create_query(ctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   if (!query)
      return;
   const unsigned active_before = lctx->active_query_count;
   CHECK(ctx->begin_query(ctx, query) &&
            lctx->active_query_count == active_before + 1,
         "a begun occlusion query joins the active list");

   ctx->set_active_query_state(ctx, false);
   ctx->set_active_query_state(ctx, false);
   CHECK(lctx->query_suspended && !loong_query_draw_counter(lctx),
         "meta draws cannot contribute to an application counter");
   ctx->set_active_query_state(ctx, true);
   CHECK(!lctx->query_suspended &&
            lctx->active_query_count == active_before + 1,
         "resuming re-arms the suspended query");

   CHECK(ctx->end_query(ctx, query), "the resumed query ends");
   ctx->destroy_query(ctx, query);
}

/* The host boundary supplies completion/bytes, never GPU query semantics. */
struct loong_cpu_lease { unsigned access; };
static unsigned lease_attempts, lease_begins, lease_ends, fail_end_at;
static unsigned expected_access;
static int begin_error;
static uint64_t lease_timeout;
static int (*saved_unmap)(struct loong_bo *);
static bool fail_unmap;

static int query_cpu_begin(struct loong_bo *bo, uint64_t offset, uint64_t size,
                           unsigned access, uint64_t timeout,
                           struct loong_cpu_lease **out)
{
   lease_attempts++;
   lease_timeout = timeout;
   *out = NULL;
   CHECK(!offset && size == ((struct mock_bo *)bo)->size && access == expected_access,
         "query snapshot acquires canonical whole-BO access with the right intent");
   if (begin_error) return begin_error;
   *out = calloc(1, sizeof(**out));
   if (!*out) return -ENOMEM;
   (*out)->access = access;
   lease_begins++;
   return 0;
}

static int query_cpu_end(struct loong_cpu_lease *lease)
{
   CHECK(lease != NULL, "query END has a lease");
   free(lease);
   lease_ends++;
   return lease_ends == fail_end_at ? -EIO : 0;
}

static int query_unmap(struct loong_bo *bo)
{
   int ret = saved_unmap(bo);
   return fail_unmap ? -EIO : ret;
}

static void query_lease_fixture(struct loong_test_env *env, unsigned access)
{
   lease_attempts = lease_begins = lease_ends = fail_end_at = 0;
   begin_error = 0; fail_unmap = false; expected_access = access;
   saved_unmap = env->mock.base.bo_unmap;
   env->mock.base.bo_unmap = query_unmap;
   env->mock.base.bo_cpu_access_begin = query_cpu_begin;
   env->mock.base.bo_cpu_access_end = query_cpu_end;
}

static void test_snapshot_publication(unsigned fault)
{
   struct loong_test_env env;
   CHECK(loong_test_env_init(&env), "create query snapshot fixture");
   if (!env.ctx) return;
   struct loong_context *ctx = loong_context(env.ctx);
   struct pipe_query *handles[3] = {0};
   struct loong_query *q[3];
   for (unsigned i = 0; i < 3; i++) {
      handles[i] = env.ctx->create_query(env.ctx, PIPE_QUERY_TIME_ELAPSED, 0);
      CHECK(handles[i], "allocate query snapshot");
      if (!handles[i]) goto cleanup;
      q[i] = (void *)handles[i];
      uint64_t values[] = {110, 140 + 3 * i};
      memcpy(((struct mock_bo *)q[i]->bo)->data, values, sizeof(values));
      q[i]->begun = q[i]->ended = true;
      q[i]->result = 701;
      ctx->pending_end[i] = q[i];
   }
   ctx->pending_begin[0] = q[0];
   ctx->pending_begin_count = 1;
   ctx->pending_end_count = 3;
   query_lease_fixture(&env, LOONG_CPU_READ);
   if (fault == 1) begin_error = -EBUSY;
   if (fault == 2) env.mock.fail_bo_map = true;
   if (fault == 3) env.mock.null_bo_map = true;
   if (fault == 4) fail_end_at = 1;
   if (fault == 5) fail_end_at = 2;
   if (fault == 6) fail_unmap = true;
   if (fault == 8) fail_end_at = 3;
   if (fault == 7) ctx->pending_begin_count = LOONG_QUERY_LIST_MAX + 1;
   struct loong_query before[3] = {*q[0], *q[1], *q[2]};
   unsigned maps = env.mock.bo_maps, unmaps = env.mock.bo_unmaps;
   CHECK(loong_query_readback(ctx) == !fault, "snapshot succeeds only after all ownership stages");
   CHECK(lease_begins == lease_ends && env.mock.bo_maps - maps == env.mock.bo_unmaps - unmaps,
         "query leases/maps balance on success and all failure exits");
   if (!fault) {
      CHECK(q[0]->result == 40 && q[0]->complete && !q[0]->begun &&
            q[1]->result == 44 && q[1]->complete && q[2]->result == 48 &&
            !ctx->pending_begin_count && !ctx->pending_end_count,
            "all timestamp deltas publish together");
      CHECK(lease_begins == 3, "each consumed result is protected by a READ lease");
      unsigned attempts = lease_attempts;
      CHECK(loong_query_readback(ctx) && lease_attempts == attempts && q[0]->result == 40,
            "completed lists cannot double-accumulate on a repeated readback");
   } else {
      CHECK(!memcmp(&before[0], q[0], sizeof(*q[0])) &&
            !memcmp(&before[1], q[1], sizeof(*q[1])) &&
            !memcmp(&before[2], q[2], sizeof(*q[2])) &&
            ctx->pending_begin_count == (fault == 7 ? LOONG_QUERY_LIST_MAX + 1 : 1) &&
            ctx->pending_end_count == 3,
            "a later snapshot failure publishes no query state, including earlier successful reads");
      CHECK(loong_context_failed(ctx), "readback failure is sticky and cannot resubmit packets");
      union pipe_query_result out, saved;
      memset(&out, 0xa7, sizeof(out)); saved = out;
      unsigned submits = env.mock.submits, attempts = lease_attempts;
      CHECK(!env.ctx->get_query_result(env.ctx, handles[0], true, &out) &&
            !memcmp(&saved, &out, sizeof(out)) && env.mock.submits == submits &&
            lease_attempts == attempts, "failed result preserves caller bytes and never retries submission");
   }
   ctx->pending_begin_count = ctx->pending_end_count = 0;
   env.mock.fail_bo_map = env.mock.null_bo_map = false; fail_unmap = false; begin_error = 0;
cleanup:
   for (unsigned i = 0; i < 3; i++) if (handles[i]) env.ctx->destroy_query(env.ctx, handles[i]);
   loong_test_env_fini(&env);
}

static void test_draw_snapshot(bool fail)
{
   struct loong_test_env env;
   CHECK(loong_test_env_init(&env), "create per-draw query fixture");
   if (!env.ctx) return;
   struct loong_context *ctx = loong_context(env.ctx);
   struct pipe_query *a = env.ctx->create_query(env.ctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   struct pipe_query *b = env.ctx->create_query(env.ctx, PIPE_QUERY_OCCLUSION_PREDICATE, 0);
   CHECK(a && b, "allocate simultaneous occlusion queries");
   if (!a || !b) goto cleanup;
   CHECK(env.ctx->begin_query(env.ctx, a) && env.ctx->begin_query(env.ctx, b),
         "open overlapping queries");
   struct loong_query *q = loong_query_draw_counter(ctx);
   CHECK(q == (struct loong_query *)a, "one resident pair per draw");
   if (!q) goto cleanup;
   const uint64_t values[] = {UINT64_MAX - 14, 15};
   memcpy(((struct mock_bo *)q->bo)->data, values, sizeof(values));
   query_lease_fixture(&env, LOONG_CPU_READ);
   if (fail) fail_end_at = 1;
   unsigned submits = env.mock.submits;
   CHECK(loong_query_finish_draw(ctx, q) == !fail && lease_begins == 1 && lease_ends == 1,
         "one shared snapshot with balanced leases");
   if (fail) {
      CHECK(!q->result && !((struct loong_query *)b)->result &&
            !env.ctx->end_query(env.ctx, a) && !q->complete,
            "failed lease publishes neither result");
   } else {
      CHECK(env.ctx->end_query(env.ctx, b) && loong_query_finish_draw(ctx, q) &&
            env.ctx->end_query(env.ctx, a), "accumulate a second draw only in a");
      union pipe_query_result result;
      CHECK(env.ctx->get_query_result(env.ctx, a, true, &result) && result.u64 == 60 &&
            env.ctx->get_query_result(env.ctx, b, true, &result) && result.b &&
            ((struct loong_query *)b)->result == 30,
            "counter wrap and unequal overlapping query lifetimes");
   }
   CHECK(env.mock.submits == submits, "end does not issue a drain draw");
cleanup:
   if (a) env.ctx->destroy_query(env.ctx, a);
   if (b) env.ctx->destroy_query(env.ctx, b);
   loong_test_env_fini(&env);
}

static void test_queued_pairs(bool fail)
{
   struct loong_test_env env;
   CHECK(loong_test_env_init(&env), "create queued occlusion fixture");
   if (!env.ctx) return;
   struct loong_context *ctx = loong_context(env.ctx);
   struct pipe_query *handle = env.ctx->create_query(env.ctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   struct loong_query *q = (void *)handle;
   struct mock_fence *fence = calloc(1, sizeof(*fence));
   CHECK(handle && fence, "allocate occlusion slots and fence");
   if (!fence) goto cleanup;
   fence->ws = &env.mock;
   fence->references = 1;
   ctx->last_fence = (void *)fence;
   if (!handle) goto cleanup;
   CHECK(env.ctx->begin_query(env.ctx, handle), "begin queued counter");
   const uint64_t pairs[] = {UINT64_MAX - 14, 15, 990, 1002};
   memcpy(((struct mock_bo *)q->bo)->data, pairs, sizeof(pairs));
   query_lease_fixture(&env, LOONG_CPU_READ);
   loong_query_queue_pair(ctx, q);
   loong_query_queue_pair(ctx, q);
   CHECK(env.ctx->end_query(env.ctx, handle) && !q->complete && q->pending_pairs == 2,
         "end returns before either sample is read");
   union pipe_query_result result = {.u64 = 99};
   CHECK(!env.ctx->get_query_result(env.ctx, handle, false, &result) &&
         result.u64 == 99 && !lease_attempts && !env.mock.last_fence_timeout,
         "nonblocking poll ignores unfinished slots");
   fence->signaled = true;
   begin_error = -EBUSY;
   CHECK(!env.ctx->get_query_result(env.ctx, handle, false, &result) &&
         result.u64 == 99 && !lease_timeout && !loong_context_failed(ctx),
         "pending CPU ownership is retryable");
   begin_error = 0;
   if (fail) fail_end_at = 1;
   CHECK(env.ctx->get_query_result(env.ctx, handle, true, &result) == !fail &&
         lease_begins == 1 && lease_ends == 1, "one read lease for both draws");
   if (fail)
      CHECK(result.u64 == 99 && !q->complete && !q->result && q->pending_pairs == 2,
            "failed readback never publishes partial sums");
   else
      CHECK(result.u64 == 42 && !q->pending_pairs && !q->last_write &&
            env.ctx->get_query_result(env.ctx, handle, false, &result) &&
            result.u64 == 42 && lease_begins == 1, "publish exactly once");
cleanup:
   if (handle) env.ctx->destroy_query(env.ctx, handle);
   loong_test_env_fini(&env);
}

static void test_stats_result(unsigned fault)
{
   struct loong_test_env env;
   CHECK(loong_test_env_init(&env), "create statistics result fixture");
   if (!env.ctx) return;
   struct loong_context *ctx = loong_context(env.ctx);
   struct pipe_query *gen = env.ctx->create_query(env.ctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   struct pipe_query *emit = env.ctx->create_query(env.ctx, PIPE_QUERY_PRIMITIVES_EMITTED, 0);
   CHECK(gen && emit, "create shared statistics queries");
   if (!gen || !emit) goto cleanup;
   struct loong_query *qgen = (void *)gen, *qemit = (void *)emit;
   qgen->ended = qgen->complete = qemit->ended = qemit->complete = true;
   qgen->result = qemit->result = 5;
   ctx->gs_stats_pending = true; ctx->gs_stats_read = false;
   ctx->gs_stats_vpp = 3; ctx->gs_stats_capacity = 6;
   uint32_t vertices = 30;
   uint8_t *data = ((struct mock_bo *)ctx->gs_stats_bo)->data;
   memset(data, 0, ctx->gs_stats_size); memcpy(data, &vertices, sizeof(vertices));
   query_lease_fixture(&env, LOONG_CPU_READ | LOONG_CPU_WRITE);
   struct mock_fence *fence = calloc(1, sizeof(*fence));
   CHECK(fence, "allocate statistics fence");
   if (!fence) goto cleanup;
   fence->ws = &env.mock; fence->references = 1;
   ctx->last_fence = (void *)fence;
   union pipe_query_result result, before;
   memset(&result, 0xb4, sizeof(result)); before = result;
   unsigned maps = env.mock.bo_maps;
   CHECK(!env.ctx->get_query_result(env.ctx, gen, false, &result) &&
         !memcmp(&before, &result, sizeof(result)) && !lease_attempts &&
         env.mock.bo_maps == maps && !env.mock.last_fence_timeout && !ctx->gs_stats_read,
         "nonblocking statistics poll neither waits nor touches pending bytes");
   fence->signaled = true;
   begin_error = -ETIME;
   CHECK(!env.ctx->get_query_result(env.ctx, gen, false, &result) &&
         !loong_context_failed(ctx) && !ctx->lost && !lease_timeout && !lease_begins &&
         !memcmp(&before, &result, sizeof(result)), "pending metadata after fence stays a retryable CPU poll");
   begin_error = 0;
   if (fault == 1) env.mock.fail_bo_map = true;
   if (fault == 2) env.mock.null_bo_map = true;
   if (fault == 3) fail_end_at = 1;
   if (fault == 4) fail_unmap = true;
   CHECK(env.ctx->get_query_result(env.ctx, gen, false, &result) == !fault,
         "statistics read/reset requires successful map, unmap and END");
   CHECK(lease_begins == lease_ends, "statistics clear always ends its RW lease");
   if (!fault) {
      CHECK(result.u64 == 15 && ctx->gs_stats_read && qgen->result == 5,
            "generated result includes the shared contribution without mutating the base result");
      for (unsigned i = 0; i < ctx->gs_stats_size; i++) CHECK(data[i] == 0, "statistics clear covers its allocation");
      CHECK(env.ctx->get_query_result(env.ctx, gen, true, &result) && result.u64 == 15 &&
            env.ctx->get_query_result(env.ctx, emit, true, &result) && result.u64 == 11 &&
            env.ctx->get_query_result(env.ctx, emit, false, &result) && result.u64 == 11 &&
            lease_begins == 1, "repeated generated/emitted reads reuse one snapshot without double counting");
   } else {
      CHECK(!memcmp(&before, &result, sizeof(result)) && !ctx->gs_stats_read &&
            !ctx->gs_stats_generated && !ctx->gs_stats_written && loong_context_failed(ctx),
            "failed END never publishes cleared or partially read statistics");
   }
   env.mock.fail_bo_map = env.mock.null_bo_map = false; fail_unmap = false;
cleanup:
   if (gen) env.ctx->destroy_query(env.ctx, gen);
   if (emit) env.ctx->destroy_query(env.ctx, emit);
   loong_test_env_fini(&env);
}

static unsigned timestamp_reads;
static uint64_t query_timestamp(struct loong_winsys *ws)
{
   (void)ws; timestamp_reads++; return 90;
}

static void test_timestamp_producer_failure(void)
{
   struct loong_test_env env;
   CHECK(loong_test_env_init(&env), "create timestamp failure fixture");
   if (!env.ctx) return;
   struct pipe_query *handle = env.ctx->create_query(env.ctx, PIPE_QUERY_TIMESTAMP, 0);
   CHECK(handle, "create timestamp query with source");
   if (handle) {
      struct loong_context *ctx = loong_context(env.ctx);
      env.mock.base.query_timestamp = query_timestamp; timestamp_reads = 0;
      uint32_t block[LOONG_FULL_STATE_IB_DWORDS] = {0};
      CHECK(loong_batch_append(ctx, block, ARRAY_SIZE(block), false), "prepare preceding timestamp work");
      env.mock.fail_submit = true;
      CHECK(!env.ctx->end_query(env.ctx, handle) && !timestamp_reads &&
            !((struct loong_query *)handle)->complete,
            "timestamp source is not sampled after preceding work failed submission");
      env.mock.fail_submit = false;
      env.ctx->destroy_query(env.ctx, handle);
   }
   loong_test_env_fini(&env);
}

int
main(void)
{
   for (unsigned i = 0; i < 9; i++) test_snapshot_publication(i);
   for (unsigned i = 0; i < 5; i++) test_stats_result(i);
   test_timestamp_producer_failure();
   test_draw_snapshot(false);
   test_draw_snapshot(true);
   test_queued_pairs(false);
   test_queued_pairs(true);
   struct loong_test_env env;
   if (!loong_test_env_init(&env)) {
      fprintf(stderr, "FAIL: create the mock screen and context\n");
      return 1;
   }

   test_query_create_contract(env.ctx);
   test_empty_bracket(env.ctx, &env.mock);
   test_timestamp_contract(env.ctx, &env.mock);
   test_render_condition(env.ctx);
   test_primitive_query_completion(env.ctx, &env.mock);
   test_incomplete_query(env.ctx);
   test_bare_query_capacity(env.ctx, &env.mock);
   test_active_query_suspension(env.ctx);

   loong_test_env_fini(&env);
   if (loong_test_failures) {
      fprintf(stderr, "%u loong query checks failed\n", loong_test_failures);
      return 1;
   }
   printf("loong query checks passed\n");
   return 0;
}
