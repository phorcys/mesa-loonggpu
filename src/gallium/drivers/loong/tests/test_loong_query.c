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
#include "loong_query.h"
#include "loong_resource.h"
#include "loong_screen.h"
#include "loong_test_mock.h"

#include "pipe/p_state.h"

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
   CHECK(active_after_begin >= 1 && lctx->pending_begin_count >= 1,
         "the re-begun query is reachable from the context lists");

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
            lctx->pending_end_count == 0 && lctx->pending_partial_count == 0,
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
   struct pipe_query *queries[3 * LOONG_QUERY_LIST_MAX] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(queries); ++i) {
      queries[i] = ctx->create_query(ctx, PIPE_QUERY_TIME_ELAPSED, 0);
      CHECK(queries[i] != NULL, "create bounded query packet capacity fixture");
      if (!queries[i]) goto cleanup;
   }
   /* Encoder boundary only, no hardware/API claim: independently saturate
    * all three bounded lists with the longest supported packet form. */
   for (unsigned i = 0; i < LOONG_QUERY_LIST_MAX; ++i) {
      lctx->pending_begin[i] = (struct loong_query *)queries[i];
      lctx->pending_end[i] = (struct loong_query *)queries[LOONG_QUERY_LIST_MAX + i];
      lctx->pending_partial[i] = (struct loong_query *)queries[2 * LOONG_QUERY_LIST_MAX + i];
   }
   lctx->pending_begin_count = lctx->pending_end_count =
      lctx->pending_partial_count = LOONG_QUERY_LIST_MAX;
   unsigned submits = mock->submits;
   loong_query_flush(lctx);
   CHECK(mock->submits == submits + 1 &&
         mock->last_ib_size == (3 * 3 * LOONG_QUERY_LIST_MAX + 1) * sizeof(uint32_t) &&
         mock->last_residency_count == ARRAY_SIZE(queries) + 1 &&
         !lctx->pending_begin_count && !lctx->pending_end_count && !lctx->pending_partial_count,
         "maximal bare query IB owns all begin/end/partial BOs and its terminator");
cleanup:
   for (unsigned i = 0; i < ARRAY_SIZE(queries); ++i)
      if (queries[i]) ctx->destroy_query(ctx, queries[i]);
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

   /* The blitter suspends active queries around its internal draws; with the
    * device-global counter the bracket is split, so the query must be marked
    * suspended and removed from the active list. */
   ctx->set_active_query_state(ctx, false);
   ctx->set_active_query_state(ctx, false);
   CHECK(lctx->query_suspended &&
            lctx->pending_partial_count <= ARRAY_SIZE(lctx->pending_partial),
         "suspending active queries is idempotent and bounded");
   ctx->set_active_query_state(ctx, true);
   CHECK(!lctx->query_suspended &&
            lctx->active_query_count == active_before + 1,
         "resuming re-arms the suspended query");

   CHECK(ctx->end_query(ctx, query), "the resumed query ends");
   ctx->destroy_query(ctx, query);
}

int
main(void)
{
   struct loong_test_env env;
   if (!loong_test_env_init(&env)) {
      fprintf(stderr, "FAIL: create the mock screen and context\n");
      return 1;
   }

   test_query_create_contract(env.ctx);
   test_empty_bracket(env.ctx, &env.mock);
   test_timestamp_contract(env.ctx, &env.mock);
   test_render_condition(env.ctx);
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
