/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

/* Resource access / transfer subsystem tests (gallium_review_02 Phase 1 items
 * 1 and 3, Phase 3 item 5): the screen-wide BO access tracker (a CPU read of
 * a GPU-read resource does not wait, a CPU write of it does, a CPU read of a
 * GPU-written one does) and the whole-resource discard rename, which swaps the
 * BO/VA pair instead of waiting and keeps the old pair mapped until the
 * submissions that name it retire.  Runs on the mock winsys with an
 * unsignalled fence, which is what makes each wait observable. */

#include "loong_batch.h"
#include "loong_context.h"
#include "loong_context_error.h"
#include "loong_resource.h"
#include "loong_screen.h"
#include "loong_state.h"
#include "loong_transfer.h"
#include "loong_debug.h"
#include "util/u_upload_mgr.h"
#include "loong_test_mock.h"

#include "pipe/p_state.h"
#include "frontend/winsys_handle.h"
#include "util/u_inlines.h"

#include <stdint.h>

#include "util/half_float.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/mman.h>
#include <unistd.h>

struct loong_cpu_lease { struct loong_bo *bo; unsigned access; };
static unsigned cpu_begins, cpu_ends, cpu_last_access;
static int cpu_begin_error;
static int cpu_end_result;
static bool cpu_require_exclusive;
static bool cpu_busy_unsynchronized;
static int test_cpu_begin(struct loong_bo *bo, uint64_t offset, uint64_t size,
                           unsigned access, uint64_t timeout,
                           struct loong_cpu_lease **lease)
{
   (void)timeout;
   cpu_last_access = access;
   *lease = NULL;
   if (cpu_require_exclusive && cpu_begins != cpu_ends) return -EBUSY;
   if (cpu_begin_error) return cpu_begin_error;
   if (cpu_busy_unsynchronized && (access & LOONG_CPU_UNSYNCHRONIZED))
      return -EBUSY;
   CHECK(bo && !offset && size && (access & (LOONG_CPU_READ | LOONG_CPU_WRITE)),
         "CPU access carries its BO, checked range and direction");
   *lease = calloc(1, sizeof(**lease));
   if (!*lease) return -ENOMEM;
   **lease = (struct loong_cpu_lease){.bo = bo, .access = access};
   cpu_begins++;
   return 0;
}
static int test_cpu_end(struct loong_cpu_lease *lease)
{
   CHECK(lease && lease->bo, "CPU end retains the exact access owner");
   free(lease);
   cpu_ends++;
   return cpu_end_result;
}

static void test_transfer_cpu_lease(struct loong_test_env *env)
{
   cpu_begins = cpu_ends = 0;
   cpu_begin_error = cpu_end_result = 0;
   env->mock.base.bo_cpu_access_begin = test_cpu_begin;
   env->mock.base.bo_cpu_access_end = test_cpu_end;
   struct pipe_resource desc = {.target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM, .width0 = 4096, .height0 = 1,
      .depth0 = 1, .array_size = 1, .bind = PIPE_BIND_VERTEX_BUFFER};
   struct pipe_resource *resource = env->screen->resource_create(env->screen, &desc);
   CHECK(resource != NULL, "create CPU lease transfer resource");
   if (!resource) return;
   struct pipe_box box = {.width = 16, .height = 1, .depth = 1};
   struct pipe_transfer *transfer = NULL;
   unsigned maps = env->mock.bo_maps;
   CHECK(!env->ctx->buffer_map(env->ctx, resource, 0,
         PIPE_MAP_WRITE | PIPE_MAP_PERSISTENT | PIPE_MAP_COHERENT,
         &box, &transfer) && !transfer && !cpu_begins && env->mock.bo_maps == maps,
         "unsupported persistent access is refused before any lease or mmap");
   cpu_begin_error = -EBUSY;
   CHECK(!env->ctx->buffer_map(env->ctx, resource, 0, PIPE_MAP_READ, &box, &transfer) &&
         env->mock.bo_maps == maps && !cpu_begins,
         "rejected lease stops before mapping");
   cpu_begin_error = 0;
   env->mock.fail_bo_map = true;
   CHECK(!env->ctx->buffer_map(env->ctx, resource, 0, PIPE_MAP_READ, &box, &transfer) &&
         cpu_begins == 1 && cpu_ends == 1, "map failure releases CPU lease");
   env->mock.fail_bo_map = false;
   void *map = env->ctx->buffer_map(env->ctx, resource, 0, PIPE_MAP_READ, &box, &transfer);
   CHECK(map && transfer && cpu_begins == 2 && cpu_ends == 1,
         "map owns lease through user access");
   if (map && transfer) env->ctx->buffer_unmap(env->ctx, transfer);
   CHECK(cpu_begins == cpu_ends, "unmap ends CPU access once");
   cpu_busy_unsynchronized = true;
   map = env->ctx->buffer_map(env->ctx, resource, 0,
      PIPE_MAP_WRITE | PIPE_MAP_UNSYNCHRONIZED | PIPE_MAP_DONTBLOCK,
      &box, &transfer);
   CHECK(!map && !transfer && cpu_last_access ==
         (LOONG_CPU_WRITE | LOONG_CPU_UNSYNCHRONIZED),
         "nonblocking unsynchronized map retains busy result");
   map = env->ctx->buffer_map(env->ctx, resource, 0,
      PIPE_MAP_WRITE | PIPE_MAP_UNSYNCHRONIZED | PIPE_MAP_DISCARD_RANGE,
      &box, &transfer);
   CHECK(map && transfer && cpu_last_access == LOONG_CPU_WRITE,
         "blocking streaming map drains if whole-BO lease is busy");
   if (map && transfer) env->ctx->buffer_unmap(env->ctx, transfer);
   CHECK(cpu_begins == cpu_ends, "fallback lease ends once");
   cpu_busy_unsynchronized = false;
   cpu_end_result = -EIO;
   map = env->ctx->buffer_map(env->ctx, resource, 0, PIPE_MAP_READ, &box, &transfer);
   if (map && transfer) env->ctx->buffer_unmap(env->ctx, transfer);
   CHECK(loong_context(env->ctx)->lost && cpu_begins == cpu_ends,
         "failed CPU cache end latches context loss and transfers ownership");
   cpu_end_result = 0;
   CHECK(loong_context_error(loong_context(env->ctx)) == -EIO,
         "failed END latches even on direct transfer unmap");
   loong_context(env->ctx)->lost = false; /* fixture submitted no GPU work */
   loong_context(env->ctx)->error = 0;
   pipe_resource_reference(&resource, NULL);
   env->mock.base.bo_cpu_access_begin = NULL;
   env->mock.base.bo_cpu_access_end = NULL;
}

static int unknown_submit(struct loong_cs_context *context,
                           const struct loong_cs_submit *submit,
                           struct loong_fence **fence)
{
   (void)context;
   *fence = NULL;
   CHECK(submit->receipt != NULL, "standalone submit always requests a receipt");
   *submit->receipt = (struct loong_submit_receipt){
      .acceptance = LOONG_SUBMIT_ACCEPTANCE_UNKNOWN, .error = -EFAULT};
   return -EFAULT;
}

static void test_standalone_retention(bool unknown)
{
   struct loong_test_env env;
   CHECK(loong_test_env_init(&env), "create standalone failure fixture");
   if (!env.ctx) return;
   struct loong_context *ctx = loong_context(env.ctx);
   struct pipe_resource desc = {.target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM, .width0 = 4096, .height0 = 1,
      .depth0 = 1, .array_size = 1, .bind = PIPE_BIND_VERTEX_BUFFER};
   struct pipe_resource *resource = env.screen->resource_create(env.screen, &desc);
   CHECK(resource && loong_batch_add_resource(ctx, resource),
         "standalone batch holds the resource before publication");
   if (!resource) { loong_test_env_fini(&env); return; }
   env.mock.fence_signaled = false;
   env.mock.reclaim_safe = false;
   if (unknown) env.mock.base.cs_submit = unknown_submit;
   const uint32_t ib[] = {0xf05};
   const bool accepted = loong_batch_sync_submit(ctx, ib, ARRAY_SIZE(ib));
   struct loong_ib_chunk *chunk = ctx->ib_pool.current;
   CHECK(!accepted && ctx->lost &&
         ctx->batch_resource_count == 1 && resource->reference.count == 2 &&
         chunk && ctx->ib_pool.pages == 1,
         "timeout/unknown acceptance retains resource refs and its IB page");
   const uint32_t before = chunk ? *(uint32_t *)chunk->map : 0;
   const uint64_t pages_before = ctx->ib_pool.pages;
   const uint32_t different[] = {0x12345};
   unsigned creates = env.mock.bo_creates;
   CHECK(before == 0xf05 &&
         !loong_batch_sync_submit(ctx, different, ARRAY_SIZE(different)) &&
         *(uint32_t *)chunk->map == before && env.mock.bo_creates == creates &&
         ctx->ib_pool.pages == pages_before,
         "lost standalone context cannot rewrite or extend its accepted IB");
   if (unknown) {
      CHECK(ctx->acceptance_unknown && !loong_batch_can_reclaim(ctx),
            "unknown acceptance has no reclaim disposition");
   } else {
      env.mock.reset_state = 1;
      uint32_t state, hangs;
      env.mock.base.cs_context_query_reset(ctx->cs, &state, &hangs);
      ctx->reset_observed = true;
      CHECK(!loong_batch_can_reclaim(ctx) && resource->reference.count == 2,
            "reset health without quiescence cannot release the old owners");
      env.mock.reclaim_safe = true;
      CHECK(loong_batch_can_reclaim(ctx), "explicit mock quiescence permits teardown");
   }
   /* Mock fixtures never executed an IB; supply an explicit no-access
    * disposition so test cleanup does not intentionally quarantine storage. */
   ctx->acceptance_unknown = false;
   ctx->lost = false;
   loong_batch_discard(ctx);
   pipe_resource_reference(&resource, NULL);
   loong_test_env_fini(&env);
}

/* Exercise post-admission errors at the frontend boundary. No GPU payload is
 * executed: the callback supplies receipts independently of return status. */
static struct submit_failure_fixture {
   struct loong_test_env *env;
   int (*submit)(struct loong_cs_context *, const struct loong_cs_submit *,
                 struct loong_fence **);
   enum loong_submit_acceptance acceptance;
   int error;
   bool give_fence;
   unsigned calls;
   struct loong_fence *observer;
   uint32_t *map;
   uint8_t bytes[16384];
   size_t size;
   uint32_t dwords, segments;
} submit_failure;

static int receipt_failure_submit(struct loong_cs_context *context,
                                  const struct loong_cs_submit *submit,
                                  struct loong_fence **fence)
{
   struct loong_context *ctx = loong_context(submit_failure.env->ctx);
   submit_failure.calls++;
   submit_failure.map = loong_batch_ib_base_map(ctx);
   submit_failure.size = submit->ib_size;
   CHECK(submit_failure.size <= sizeof(submit_failure.bytes),
         "failure fixture captures the entire submitted IB");
   if (submit_failure.size <= sizeof(submit_failure.bytes))
      memcpy(submit_failure.bytes, submit_failure.map, submit_failure.size);
   submit_failure.dwords = ctx->batch_dwords;
   submit_failure.segments = ctx->batch_segment_count;
   *fence = NULL;
   if (submit_failure.give_fence) {
      int ret = submit_failure.submit(context, submit, fence);
      CHECK(!ret && *fence, "failure fixture creates an exact output observer");
      submit_failure.env->mock.base.fence_reference(&submit_failure.observer, *fence);
   }
   CHECK(submit->receipt, "batched submit requests acceptance receipt");
   *submit->receipt = (struct loong_submit_receipt){
      .acceptance = submit_failure.acceptance, .error = submit_failure.error};
   return submit_failure.error;
}

static void test_batch_failure_receipt(enum loong_submit_acceptance acceptance,
                                       int error, bool give_fence)
{
   struct loong_test_env env;
   CHECK(loong_test_env_init(&env), "create batch acceptance fixture");
   if (!env.ctx) return;
   struct loong_context *ctx = loong_context(env.ctx);
   struct pipe_resource desc = {.target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM, .width0 = 4096, .height0 = 1,
      .depth0 = 1, .array_size = 1, .bind = PIPE_BIND_VERTEX_BUFFER};
   struct pipe_resource *resource = env.screen->resource_create(env.screen, &desc);
   CHECK(resource, "create accepted-batch resource");
   if (!resource) { loong_test_env_fini(&env); return; }
   uint32_t block[LOONG_FULL_STATE_IB_DWORDS] = {0};
   CHECK(loong_batch_add_resource(ctx, resource) &&
         loong_batch_append(ctx, block, ARRAY_SIZE(block), false),
         "prepare batch and argument storage before acceptance injection");
   struct loong_arg_arena *arena = ctx->argument_arena;
   CHECK(arena, "batch has an argument arena");
   if (!arena) goto cleanup;
   uint8_t *arg_bytes = malloc(arena->capacity);
   CHECK(arg_bytes, "capture complete argument arena");
   if (!arg_bytes) goto cleanup;
   memcpy(arg_bytes, arena->map, arena->capacity);
   uint32_t saved_dwords = ctx->batch_dwords;
   uint32_t saved_segments = ctx->batch_segment_count;
   submit_failure = (struct submit_failure_fixture){
      .env = &env, .submit = env.mock.base.cs_submit,
      .acceptance = acceptance, .error = error, .give_fence = give_fence};
   env.mock.base.cs_submit = receipt_failure_submit;
   CHECK(!loong_batch_flush(ctx) && submit_failure.calls == 1,
         "receipt failure returns without a second submission");
   if (acceptance == LOONG_SUBMIT_REJECTED) {
      CHECK(!ctx->lost && !ctx->acceptance_unknown &&
            ctx->batch_dwords == saved_dwords &&
            ctx->batch_segment_count == saved_segments,
            "definite rejection rewinds unpublished cursors and stays retryable");
      env.mock.base.cs_submit = submit_failure.submit;
      CHECK(loong_batch_flush(ctx) && loong_batch_wait_all(ctx),
            "definitely rejected batch retries successfully");
   } else {
      CHECK(ctx->lost && ctx->acceptance_unknown &&
            ctx->batch_dwords == submit_failure.dwords &&
            ctx->batch_segment_count == submit_failure.segments &&
            ctx->batch_resource_count == 1 && resource->reference.count == 2,
            "accepted or uncertain failure retains published cursors and resources");
      unsigned creates = env.mock.bo_creates;
      block[0] = 0x12345;
      CHECK(!loong_batch_append(ctx, block, ARRAY_SIZE(block), false) &&
            !loong_batch_alloc_argument(ctx) && !loong_batch_flush(ctx) &&
            submit_failure.calls == 1 && env.mock.bo_creates == creates,
            "failed accepted batch cannot append, allocate, or resubmit");
      CHECK(!memcmp(submit_failure.bytes, submit_failure.map, submit_failure.size) &&
            !memcmp(arg_bytes, arena->map, arena->capacity) &&
            !loong_batch_can_reclaim(ctx),
            "accepted IB and argument bytes remain immutable without retirement");
   }
   if (submit_failure.observer) {
      CHECK(((struct mock_fence *)submit_failure.observer)->references == 1,
            "error path releases its returned observer without declaring retirement");
      env.mock.base.fence_reference(&submit_failure.observer, NULL);
   }
   free(arg_bytes);
cleanup:
   /* Fixture-only no-access proof: no hardware was submitted. */
   ctx->lost = ctx->acceptance_unknown = false;
   loong_batch_discard(ctx);
   pipe_resource_reference(&resource, NULL);
   loong_test_env_fini(&env);
}

/* Capture actual frontend queue points; the fake GPU never executes bytes.
 * Holding exact observers lets the oracle compare ordering after callbacks
 * have dropped their original references. */
static struct {
   struct mock_winsys *ws;
   int (*submit)(struct loong_cs_context *, const struct loong_cs_submit *,
                 struct loong_fence **);
   unsigned count;
   struct {
      uint64_t bytes;
      unsigned count;
      struct loong_fence *deps[2], *out;
   } records[40];
} server_trace;

static int trace_server_submit(struct loong_cs_context *context,
                                const struct loong_cs_submit *submit,
                                struct loong_fence **out)
{
   CHECK(server_trace.count < ARRAY_SIZE(server_trace.records) &&
         submit->dependency_count <= 2, "server joins have a bounded input vector");
   int ret = server_trace.submit(context, submit, out);
   if (ret) return ret;
   unsigned n = server_trace.count++;
   server_trace.records[n].bytes = submit->ib_size;
   server_trace.records[n].count = submit->dependency_count;
   for (unsigned i = 0; i < submit->dependency_count && i < 2; ++i)
      server_trace.ws->base.fence_reference(&server_trace.records[n].deps[i],
                                            submit->dependencies[i]);
   server_trace.ws->base.fence_reference(&server_trace.records[n].out, *out);
   if (submit->receipt) submit->receipt->acceptance = LOONG_SUBMIT_ACCEPTED;
   return 0;
}

static void server_trace_begin(struct loong_test_env *env)
{
   memset(&server_trace, 0, sizeof(server_trace));
   server_trace.ws = &env->mock;
   server_trace.submit = env->mock.base.cs_submit;
   env->mock.base.cs_submit = trace_server_submit;
}
static void server_trace_end(void)
{
   for (unsigned i = 0; i < server_trace.count; ++i) {
      for (unsigned j = 0; j < 2; ++j)
         server_trace.ws->base.fence_reference(&server_trace.records[i].deps[j], NULL);
      server_trace.ws->base.fence_reference(&server_trace.records[i].out, NULL);
   }
   server_trace.ws->base.cs_submit = server_trace.submit;
}
static struct loong_fence *server_input(struct mock_winsys *ws)
{
   struct mock_fence *f = calloc(1, sizeof(*f));
   CHECK(f, "allocate independent server fence");
   if (f) *f = (struct mock_fence){.ws = ws, .references = 1};
   return (struct loong_fence *)f;
}
static struct pipe_resource *server_resource(struct pipe_screen *screen)
{
   struct pipe_resource desc = {.target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM, .width0 = 4096, .height0 = 1,
      .depth0 = 1, .array_size = 1, .bind = PIPE_BIND_VERTEX_BUFFER};
   return screen->resource_create(screen, &desc);
}

static void test_vertex_snapshot(unsigned fault)
{
   struct loong_test_env env = {0};
   CHECK(loong_test_env_init(&env), "create vertex snapshot fixture");
   if (!env.ctx) return;
   struct loong_context *ctx = loong_context(env.ctx);
   struct pipe_resource *resource = server_resource(env.screen);
   CHECK(resource, "allocate vertex snapshot input");
   if (!resource) { loong_test_env_fini(&env); return; }
   struct loong_resource *res = loong_resource(resource);
   res->offset = 32;
   resource->width0 -= 32; /* a valid subview within the existing allocation */
   uint8_t *data = ((struct mock_bo *)res->bo)->data;
   memset(data, 0x39, res->alloc_size);
   const uint8_t vertices[] = {11,12,13, 21,22,23, 31,32,33};
   memcpy(data + 96, vertices, sizeof(vertices));
   env.mock.base.bo_cpu_access_begin = test_cpu_begin;
   env.mock.base.bo_cpu_access_end = test_cpu_end;
   cpu_begins = cpu_ends = 0; cpu_begin_error = cpu_end_result = 0;
   cpu_require_exclusive = true;
   if (fault == 1) cpu_begin_error = -EBUSY;
   if (fault == 2) env.mock.fail_bo_map = true;
   if (fault == 3) env.mock.null_bo_map = true;
   if (fault == 4) cpu_end_result = -EIO;
   if (fault == 8) res->offset = res->alloc_size;
   struct loong_fence *producer = server_input(&env.mock);
   CHECK(producer, "create vertex producer");
   if (producer) {
      CHECK(loong_screen_bo_access_prepare(loong_screen(env.screen), res->bo, ctx),
            "track vertex producer");
      loong_screen_bo_access_record(loong_screen(env.screen), res->bo, producer, ctx, true);
   }
   env.mock.fence_signal_on_wait = fault != 5;
   const uint32_t indices[] = {0,1,3,UINT32_MAX};
   uint8_t *snapshot = loong_vertex_buffer_snapshot(ctx, res, fault == 6 ? resource->width0 + 1 : 64,
      3, 3, 4, fault == 7 ? UINT64_MAX : 4, indices, -1);
   CHECK(!!snapshot == !fault, "snapshot refuses producer, range, START, map and END errors");
   CHECK(cpu_begins == cpu_ends, "snapshot leaves no lease across the subsequent upload");
   if (snapshot) {
      const uint8_t expected[] = {0,0,0,0, 11,12,13,0, 31,32,33,0, 0,0,0,0};
      CHECK(!memcmp(snapshot, expected, sizeof(expected)) && env.mock.fence_blocking_waits &&
            cpu_last_access == LOONG_CPU_READ, "negative bias and huge index zero-fill without wrapping; padding is zero");
      free(snapshot);
      snapshot = loong_vertex_buffer_snapshot(ctx, res, 64, 0, 3, 4, 2, NULL, 0);
      const uint8_t repeated[] = {11,12,13,0,11,12,13,0};
      CHECK(snapshot && !memcmp(snapshot, repeated, sizeof(repeated)), "zero stride repeats the same element");
      free(snapshot);
      snapshot = loong_vertex_buffer_snapshot(ctx, res, 64, 2, 4, 4, 2, NULL, 0);
      const uint8_t overlapping[] = {11,12,13,21,13,21,22,23};
      CHECK(snapshot && !memcmp(snapshot, overlapping, sizeof(overlapping)),
            "overlapping source elements have separate complete output records");
      free(snapshot);
      snapshot = loong_vertex_buffer_snapshot(ctx, res, resource->width0 - 2, 3, 3, 4, 2, NULL, 0);
      const uint8_t missing[8] = {0};
      CHECK(snapshot && !memcmp(snapshot, missing, sizeof(missing)), "partial final source elements are not read past the resource");
      free(snapshot);
      snapshot = loong_vertex_buffer_snapshot(ctx, res, 64, UINT32_MAX, 3, 4, 4, indices, INT32_MAX);
      const uint8_t oversized_indices[16] = {0};
      CHECK(snapshot && !memcmp(snapshot, oversized_indices, sizeof(oversized_indices)),
            "large positive bias/stride cannot wrap a 64-bit byte offset into the allocation");
      free(snapshot);
      const uint32_t carry_index = UINT32_MAX;
      snapshot = loong_vertex_buffer_snapshot(ctx, res, 64, 3, 3, 4, 1, &carry_index, 1);
      const uint8_t carry_expected[4] = {0};
      CHECK(snapshot && !memcmp(snapshot, carry_expected, sizeof(carry_expected)),
            "positive baseVertex addition preserves carry beyond the 32-bit index");
      free(snapshot);
      bool unchanged = true;
      for (uint64_t i = 0; i < res->alloc_size; i++)
         unchanged &= data[i] == (i >= 96 && i < 105 ? vertices[i-96] : 0x39);
      CHECK(unchanged, "snapshot never alters input or surrounding allocation canaries");
   } else CHECK(ctx->lost || loong_context_failed(ctx), "failed vertex snapshot stops the draw");
   if (producer) ((struct mock_fence *)producer)->signaled = true;
   env.mock.base.fence_reference(&producer, NULL);
   env.mock.fail_bo_map = env.mock.null_bo_map = false;
   cpu_begin_error = cpu_end_result = 0; cpu_require_exclusive = false;
   pipe_resource_reference(&resource, NULL);
   loong_test_env_fini(&env);
}

static void test_vertex_uploader_alias(void)
{
   struct loong_test_env env = {0};
   CHECK(loong_test_env_init(&env), "create uploader/source alias fixture");
   if (!env.ctx) return;
   struct loong_context *ctx = loong_context(env.ctx);
   env.mock.base.bo_cpu_access_begin = test_cpu_begin;
   env.mock.base.bo_cpu_access_end = test_cpu_end;
   cpu_begins = cpu_ends = 0; cpu_begin_error = cpu_end_result = 0;
   cpu_require_exclusive = true;
   const uint8_t data[] = {11,12,13,21,22,23,31,32,33};
   struct pipe_resource *source = NULL, *dest = NULL;
   unsigned src_offset = 0, dst_offset = 0;
   u_upload_data_ref(env.ctx->stream_uploader, 256, sizeof(data), 4, data, &src_offset, &source);
   CHECK(source && cpu_begins == 1 && !cpu_ends, "initial upload holds its write lease");
   if (source) {
      const uint32_t indices[] = {2,0,1};
      uint8_t *snapshot = loong_vertex_buffer_snapshot(ctx, loong_resource(source),
         src_offset, 3, 3, 4, 3, indices, 0);
      const uint8_t expected[] = {31,32,33,0,11,12,13,0,21,22,23,0};
      CHECK(snapshot && !memcmp(snapshot, expected, sizeof(expected)) && cpu_begins == cpu_ends,
            "uploader WRITE ends before source READ, and READ ends before upload resumes");
      if (snapshot) {
         u_upload_data_ref(env.ctx->stream_uploader, 0, sizeof(expected), 4, snapshot, &dst_offset, &dest);
         free(snapshot);
         CHECK(dest == source && !loong_context_failed(ctx) && loong_uploads_end(ctx),
               "source and destination can be disjoint suballocations of the same canonical BO");
         uint8_t *mapped = ((struct mock_bo *)loong_resource(source)->bo)->data;
         CHECK(!memcmp(mapped + src_offset, data, sizeof(data)) &&
               !memcmp(mapped + dst_offset, expected, sizeof(expected)) && cpu_begins == cpu_ends,
               "alias upload retains source bytes and the reordered padded copy");
      }
   }
   pipe_resource_reference(&source, NULL); pipe_resource_reference(&dest, NULL);
   cpu_require_exclusive = false;
   loong_test_env_fini(&env);
}

static void test_constant_debug_tail(void)
{
   struct loong_test_env env = {0};
   CHECK(loong_test_env_init(&env), "create constant diagnostic fixture");
   if (!env.ctx) return;
   size_t page = (size_t)sysconf(_SC_PAGESIZE);
   uint8_t *memory = mmap(NULL, page * 2, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
   CHECK(memory != MAP_FAILED, "allocate diagnostic guard pages");
   if (memory != MAP_FAILED) {
      CHECK(!mprotect(memory + page, page, PROT_NONE), "protect bytes after user constant");
      uint32_t value = 0x17348291;
      memcpy(memory + page - sizeof(value), &value, sizeof(value));
      struct pipe_constant_buffer cb = {.user_buffer = memory + page - sizeof(value),
                                        .buffer_size = sizeof(value)};
      uint64_t flags = loong_dbg.flags;
      loong_dbg.flags |= UINT64_C(1) << LOONG_DBG_DUMP_CONSTS;
      env.ctx->set_constant_buffer(env.ctx, MESA_SHADER_VERTEX, 0, &cb);
      loong_dbg.flags = flags;
      CHECK(loong_context(env.ctx)->constant_data_size[MESA_SHADER_VERTEX] == sizeof(value) &&
            !memcmp(loong_context(env.ctx)->constant_data[MESA_SHADER_VERTEX], &value, sizeof(value)),
            "diagnostic reads exactly one copied word at a protected user-buffer boundary");
      env.ctx->set_constant_buffer(env.ctx, MESA_SHADER_VERTEX, 0, NULL);
      munmap(memory, page * 2);
   }
   loong_test_env_fini(&env);
}

static void test_constant_snapshot(unsigned fault)
{
   struct loong_test_env env = {0};
   CHECK(loong_test_env_init(&env), "create constant snapshot fixture");
   if (!env.ctx) return;
   struct loong_context *ctx = loong_context(env.ctx);
   struct pipe_resource *resource = server_resource(env.screen);
   CHECK(resource, "create resource-backed constants");
   if (!resource) { loong_test_env_fini(&env); return; }
   struct loong_resource *res = loong_resource(resource);
   struct mock_bo *bo = (struct mock_bo *)res->bo;
   res->offset = 32; /* independent resource and binding offsets */
   env.mock.base.bo_cpu_access_begin = test_cpu_begin;
   env.mock.base.bo_cpu_access_end = test_cpu_end;
   cpu_begins = cpu_ends = 0;
   cpu_begin_error = cpu_end_result = 0;
   struct pipe_constant_buffer cb = {.buffer = resource, .buffer_offset = 64,
                                     .buffer_size = 13};
   unsigned maps = env.mock.bo_maps;
   env.ctx->set_constant_buffer(env.ctx, MESA_SHADER_VERTEX, 0, &cb);
   CHECK(!cpu_begins && env.mock.bo_maps == maps && !ctx->constant_data_size[MESA_SHADER_VERTEX],
         "resource binding retains storage without an early CPU snapshot");
   uint8_t expected[13];
   for (unsigned i = 0; i < sizeof(expected); i++) expected[i] = 0x71 + i;
   memcpy(bo->data + 96, expected, sizeof(expected));
   if (fault == 1) cpu_begin_error = -EBUSY;
   if (fault == 2 || fault == 6) env.mock.fail_bo_map = true;
   if (fault == 3 || fault == 6) cpu_end_result = -EIO;
   if (fault == 5) {
      cb.buffer_offset = 4090;
      env.ctx->set_constant_buffer(env.ctx, MESA_SHADER_VERTEX, 0, &cb);
   }
   struct loong_fence *producer = server_input(&env.mock);
   CHECK(producer, "create earlier constant writer");
   if (producer) {
      CHECK(loong_screen_bo_access_prepare(loong_screen(env.screen), res->bo, ctx),
            "prepare constant producer tracking");
      loong_screen_bo_access_record(loong_screen(env.screen), res->bo, producer, ctx, true);
   }
   env.mock.fence_signal_on_wait = fault != 4;
   bool ok = loong_refresh_constant_buffers(ctx);
   CHECK(ok == !fault, "constant snapshot fails on producer, range, START, map or END error");
   CHECK(cpu_begins == cpu_ends, "every successful constant START has an END");
   if (fault == 4 || fault == 5 || fault == 1)
      CHECK(env.mock.bo_maps == maps, "refused constant read never maps bytes");
   if (!fault) {
      CHECK(env.mock.fence_blocking_waits && ctx->constant_data_size[MESA_SHADER_VERTEX] == 13 &&
            !memcmp(ctx->constant_data[MESA_SHADER_VERTEX], expected, sizeof(expected)),
            "snapshot observes producer and both offsets, including a partial last word");
      uint64_t generation = ctx->state_generation;
      CHECK(loong_refresh_constant_buffers(ctx) && ctx->state_generation == generation,
            "unchanged resource snapshot preserves the argument-cache generation");
      expected[12] ^= 0xff;
      bo->data[108] = expected[12];
      CHECK(loong_refresh_constant_buffers(ctx) && ctx->state_generation > generation &&
            !memcmp(ctx->constant_data[MESA_SHADER_VERTEX], expected, sizeof(expected)),
            "resource writes without rebinding refresh bytes and invalidate argument cache");
   } else {
      CHECK(ctx->lost || loong_context_failed(ctx), "failed snapshot cannot be submitted later");
   }
   if (producer) ((struct mock_fence *)producer)->signaled = true;
   env.mock.base.fence_reference(&producer, NULL);
   env.mock.fail_bo_map = false;
   cpu_begin_error = cpu_end_result = 0;
   env.ctx->set_constant_buffer(env.ctx, MESA_SHADER_VERTEX, 0, NULL);
   pipe_resource_reference(&resource, NULL);
   loong_test_env_fini(&env);
}

static void test_restart_cpu_read(unsigned fault)
{
   struct loong_test_env env = {0};
   CHECK(loong_test_env_init(&env), "create restart reader fixture");
   if (!env.ctx) return;
   struct loong_context *ctx = loong_context(env.ctx);
   const struct pipe_rasterizer_state raster = {.point_size = 1, .line_width = 1};
   void *rs = env.ctx->create_rasterizer_state(env.ctx, &raster);
   CHECK(rs, "create restart fixture rasterizer");
   env.ctx->bind_rasterizer_state(env.ctx, rs);
   struct pipe_resource *index = server_resource(env.screen);
   struct pipe_resource desc = {.target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM, .width0 = 1, .height0 = 1,
      .depth0 = 1, .array_size = 1, .bind = PIPE_BIND_RENDER_TARGET};
   struct pipe_resource *target = env.screen->resource_create(env.screen, &desc);
   CHECK(index && target, "create restart inputs");
   if (!index || !target) goto cleanup;
   struct pipe_framebuffer_state fb = {.width = 1, .height = 1, .nr_cbufs = 1,
      .cbufs[0] = {.texture = target, .format = desc.format}};
   env.ctx->set_framebuffer_state(env.ctx, &fb);
   struct loong_resource *res = loong_resource(index);
   const uint16_t values[] = {0, 1, 0xffff, 2, 3};
   memcpy(((struct mock_bo *)res->bo)->data, values, sizeof(values));
   env.mock.base.bo_cpu_access_begin = test_cpu_begin;
   env.mock.base.bo_cpu_access_end = test_cpu_end;
   cpu_begins = cpu_ends = 0; cpu_begin_error = cpu_end_result = 0;
   if (fault == 1) cpu_begin_error = -EBUSY;
   if (fault == 2) cpu_end_result = -EIO;
   struct loong_fence *producer = server_input(&env.mock);
   CHECK(producer, "create index producer");
   if (producer) {
      CHECK(loong_screen_bo_access_prepare(loong_screen(env.screen), res->bo, ctx),
            "prepare index writer tracking");
      loong_screen_bo_access_record(loong_screen(env.screen), res->bo, producer, ctx, true);
   }
   env.mock.fence_signal_on_wait = fault != 3;
   struct pipe_draw_info info = {.mode = MESA_PRIM_POINTS, .index_size = 2,
      .instance_count = 1, .primitive_restart = true, .restart_index = 0xffff,
      .index.resource = index};
   struct pipe_draw_start_count_bias draw = {.count = 5};
   if (fault == 4) draw.start = UINT32_MAX;
   env.ctx->draw_vbo(env.ctx, &info, 0, NULL, &draw, 1);
   CHECK(!env.mock.submits, "reader fixture never submits drawing packets");
   CHECK(cpu_begins == cpu_ends && cpu_begins == (!fault || fault == 2 ? 1 : 0),
         "restart reading owns one lease and refuses producer or range errors before map");
   if (!fault)
      CHECK(env.mock.fence_blocking_waits && ctx->draw_failures == 2,
            "restart reads completed indices and ends access before two shaderless subdraws");
   if (producer) ((struct mock_fence *)producer)->signaled = true;
   env.mock.base.fence_reference(&producer, NULL);
   cpu_begin_error = cpu_end_result = 0;
   env.ctx->set_framebuffer_state(env.ctx, NULL);
cleanup:
   pipe_resource_reference(&index, NULL);
   pipe_resource_reference(&target, NULL);
   env.ctx->bind_rasterizer_state(env.ctx, NULL);
   if (rs) env.ctx->delete_rasterizer_state(env.ctx, rs);
   loong_test_env_fini(&env);
}

static void test_uploader_publish(unsigned fault)
{
   struct loong_test_env env = {0};
   CHECK(loong_test_env_init(&env), "create uploader boundary fixture");
   if (!env.ctx) return;
   struct loong_context *ctx = loong_context(env.ctx);
   env.mock.base.bo_cpu_access_begin = test_cpu_begin;
   env.mock.base.bo_cpu_access_end = test_cpu_end;
   cpu_begins = cpu_ends = 0; cpu_begin_error = cpu_end_result = 0;
   uint32_t data = 0x12569abc;
   struct pipe_resource *upload = NULL;
   unsigned offset;
   u_upload_data_ref(env.ctx->stream_uploader, 0, sizeof(data), 4, &data, &offset, &upload);
   CHECK(upload && cpu_begins == 1 && !cpu_ends, "uploader retains one write lease after copying");
   if (!upload) { loong_test_env_fini(&env); return; }
   uint32_t block[LOONG_FULL_STATE_IB_DWORDS] = {0};
   CHECK(loong_batch_add_resource(ctx, upload) &&
         loong_batch_append(ctx, block, ARRAY_SIZE(block), false), "prepare upload consumer");
   if (fault) cpu_end_result = -EIO;
   CHECK(loong_batch_flush(ctx) == !fault && cpu_ends == 1 &&
         env.mock.submits == (fault ? 0 : 1), "GPU capture follows successful uploader END only");
   if (fault) CHECK(loong_context_failed(ctx) && ctx->lost,
                    "failed uploader END prevents GPU publication");
   else CHECK(loong_batch_wait_all(ctx), "host upload consumer retires");
   cpu_end_result = 0;
   pipe_resource_reference(&upload, NULL);
   loong_test_env_fini(&env);
}

/* The batch must seal upload storage, not merely unmap it: common captures
 * whole BOs until exact retirement, even when a new append range is disjoint. */
static void test_uploader_generations(bool standalone)
{
   struct loong_test_env env = {0};
   CHECK(loong_test_env_init(&env), "create uploader generations fixture");
   if (!env.ctx) return;
   struct loong_context *ctx = loong_context(env.ctx);
   env.mock.base.bo_cpu_access_begin = test_cpu_begin;
   env.mock.base.bo_cpu_access_end = test_cpu_end;
   cpu_begins = cpu_ends = 0; cpu_begin_error = cpu_end_result = 0;
   env.mock.fence_signaled = false;
   env.mock.fence_signal_on_wait = standalone;
   struct pipe_resource *uploads[4] = {0};
   unsigned offsets[4] = {0};
   uint32_t block[LOONG_FULL_STATE_IB_DWORDS] = {0};
   const unsigned waits = env.mock.fence_blocking_waits;
   for (unsigned i = 0; i < 4; ++i) {
      uint32_t data = 0x12569abc + i;
      u_upload_data_ref(env.ctx->stream_uploader, 0, sizeof(data), 4,
                       &data, &offsets[i], &uploads[i]);
      CHECK(uploads[i], "allocate next upload while old submissions remain owned");
      if (!uploads[i]) break;
      for (unsigned j = 0; j < i; ++j)
         CHECK(uploads[i] != uploads[j], "publication forces a distinct upload BO");
      CHECK(loong_batch_add_resource(ctx, uploads[i]), "capture upload resource");
      bool ok = standalone ? loong_batch_sync_submit(ctx, block, ARRAY_SIZE(block)) :
         (loong_batch_append(ctx, block, ARRAY_SIZE(block), false) && loong_batch_flush(ctx));
      CHECK(ok && cpu_begins == cpu_ends, "each submission ends and seals its upload");
   }
   CHECK(env.mock.submits == 4 && !loong_context_failed(ctx), "all four upload consumers submit");
   if (!standalone)
      CHECK(env.mock.fence_blocking_waits == waits,
            "fresh upload allocation never waits for previous pending data users");
   for (unsigned i = 0; i < 4; ++i) {
      if (!uploads[i]) continue;
      struct mock_bo *bo = (void *)loong_resource(uploads[i])->bo;
      uint32_t got = 0;
      memcpy(&got, bo->data + offsets[i], sizeof(got));
      CHECK(got == 0x12569abc + i, "each pending generation retains its exact data");
   }
   env.mock.fence_signal_on_wait = true;
   CHECK(loong_batch_wait_all(ctx), "retire upload generations");
   for (unsigned i = 0; i < 4; ++i) pipe_resource_reference(&uploads[i], NULL);
   loong_test_env_fini(&env);
}

static void test_uploader_replacement_failure(unsigned fault)
{
   struct loong_test_env env = {0};
   CHECK(loong_test_env_init(&env), "create uploader replacement failure fixture");
   if (!env.ctx) return;
   struct u_upload_mgr *upload = u_upload_create_default(env.ctx);
   CHECK(upload, "create isolated upload manager");
   if (!upload) { loong_test_env_fini(&env); return; }
   struct pipe_resource *old = NULL, *borrowed = NULL, *release = NULL;
   uint32_t word = 0x12345678;
   unsigned offset;
   u_upload_data_ref(upload, 0, sizeof(word), 4, &word, &offset, &old);
   CHECK(old, "retain old upload across failed rollover");
   if (old) {
      u_upload_unmap(upload); /* Drop the transfer's separate resource ref. */
      const int refs = old->reference.count;
      u_upload_seal(upload);
      CHECK(old->reference.count == refs, "seal preserves borrowed reference lifetime");
      env.mock.fail_bo_create = fault == 0;
      env.mock.fail_bo_map = fault == 1;
      void *map = (void *)(uintptr_t)1;
      borrowed = old;
      u_upload_alloc(upload, 0, sizeof(word), 4, &offset, &borrowed, &release, &map);
      CHECK(!map && !borrowed && offset == UINT_MAX && release == old,
            "failed replacement clears outputs but returns the old owned reference");
      pipe_resource_reference(&release, NULL);
      CHECK(old->reference.count == refs - 1,
            "caller releases the manager's former reference exactly once");
      env.mock.fail_bo_create = env.mock.fail_bo_map = false;
   }
   /* Map failure must leave no dangling manager buffer to release again. */
   u_upload_destroy(upload);
   pipe_resource_reference(&old, NULL);
   loong_test_env_fini(&env);
}

static void test_context_retirement_destroy(unsigned mode)
{
   struct loong_test_env env = {0};
   CHECK(loong_test_env_init(&env), "create context retirement teardown fixture");
   if (!env.ctx) return;
   struct loong_context *ctx = loong_context(env.ctx);
   CHECK(!ctx->last_fence && !ctx->in_flight_count && !env.mock.submits,
         "fixture has no admitted work");
   ctx->lost = true;
   loong_context_latch_error(ctx, -EIO, "fixture CPU END failure");
   /* The last fence also covers standalone submissions outside in_flight[].
    * Model the observation contract directly; no hardware is submitted. */
   int (*query)(struct loong_fence *, uint64_t, struct loong_result *) =
      env.mock.base.fence_query;
   if (mode >= 2) {
      ctx->last_fence = server_input(&env.mock);
      if (!ctx->last_fence) { loong_test_env_fini(&env); return; }
      ((struct mock_fence *)ctx->last_fence)->signaled = mode != 5;
      if (mode == 2) env.mock.reclaim_safe = false;
      if (mode == 3) env.mock.fence_query_error = -EIO;
      if (mode == 4) env.mock.base.fence_query = NULL;
      if (mode == 6) {
         /* A reset marker cannot replace a reclaim disposition. */
         ctx->reset_observed = true;
         env.mock.reset_epoch = 1;
         env.mock.reclaim_safe = false;
      }
   }
   ctx->acceptance_unknown = mode == 1;
   if (mode) {
      const unsigned destroyed = env.mock.bo_destroys;
      /* The existing cache must survive deferred destroy, including a later
       * destroy attempt after the host-only uncertainty is removed. */
      CHECK(ctx->state_objects, "fresh context owns a state cache");
      void *states = ctx->state_objects;
      env.ctx->destroy(env.ctx);
      CHECK(env.mock.bo_destroys == destroyed && !env.mock.cs_destroys &&
            loong_screen(env.screen)->contexts == ctx && ctx->state_objects == states,
            "unconfirmed ownership retains context, private pools and state objects");
      /* Resolve only the host model's ownership uncertainty. The context
       * remains lost with its original error; no production recovery occurs. */
      ctx->acceptance_unknown = false;
      env.mock.base.fence_query = query;
      env.mock.fence_query_error = 0;
      env.mock.reclaim_safe = true;
      if (ctx->last_fence)
         ((struct mock_fence *)ctx->last_fence)->signaled = true;
   }
   env.ctx->destroy(env.ctx); env.ctx = NULL;
   CHECK(env.mock.bo_creates == env.mock.bo_destroys + 1 &&
         env.mock.va_maps == env.mock.va_unmaps + 1 &&
         env.mock.cs_creates == env.mock.cs_destroys,
         "a lost context with confirmed ownership releases private storage");
   loong_test_env_fini(&env);
}

static void test_subdata_access(unsigned fault)
{
   struct loong_test_env env = {0};
   CHECK(loong_test_env_init(&env), "create subdata lease fixture");
   if (!env.ctx) return;
   struct loong_context *ctx = loong_context(env.ctx);
   struct pipe_resource *resource = server_resource(env.screen);
   CHECK(resource, "create subdata destination");
   if (!resource) { loong_test_env_fini(&env); return; }
   struct loong_resource *res = loong_resource(resource);
   res->offset = 32;
   uint8_t *bytes = ((struct mock_bo *)res->bo)->data;
   memset(bytes, 0x39, res->alloc_size);
   uint8_t payload[13]; memset(payload, 0x91, sizeof(payload));
   env.mock.base.bo_cpu_access_begin = test_cpu_begin;
   env.mock.base.bo_cpu_access_end = test_cpu_end;
   cpu_begins = cpu_ends = 0; cpu_begin_error = cpu_end_result = 0;
   if (fault == 2) cpu_begin_error = -EBUSY;
   if (fault == 3) env.mock.fail_bo_map = true;
   if (fault == 4) cpu_end_result = -EIO;
   if (fault == 6) env.mock.null_bo_map = true;
   struct loong_fence *reader = server_input(&env.mock);
   CHECK(reader, "create prior GPU reader");
   if (reader) {
      CHECK(loong_screen_bo_access_prepare(loong_screen(env.screen), res->bo, ctx),
            "prepare reader tracking");
      loong_screen_bo_access_record(loong_screen(env.screen), res->bo, reader, ctx, false);
   }
   env.mock.fence_signal_on_wait = true;
   env.ctx->buffer_subdata(env.ctx, resource, fault == 1 ? PIPE_MAP_UNSYNCHRONIZED : 0,
                           fault == 5 ? UINT32_MAX : 64, sizeof(payload), payload);
   CHECK(cpu_begins == cpu_ends, "subdata START/END pair on success and map failure");
   bool written = fault == 0 || fault == 1 || fault == 4;
   bool correct = true;
   for (uint64_t i = 0; i < res->alloc_size; i++)
      correct &= bytes[i] == (written && i >= 96 && i < 109 ? 0x91 : 0x39);
   CHECK(correct, "subdata preserves both offsets and all allocation canaries");
   CHECK(!!env.mock.fence_blocking_waits == (fault != 1 && fault != 5),
         "subdata waits prior readers unless API caller requests unsynchronized access");
   if (fault != 5)
      CHECK(cpu_last_access == (LOONG_CPU_WRITE | (fault == 1 ? LOONG_CPU_UNSYNCHRONIZED : 0)),
            "subdata forwards WRITE and explicit caller ordering responsibility");
   CHECK(!!loong_context_failed(ctx) == (fault >= 2),
         "void subdata access failure is sticky");
   if (reader) ((struct mock_fence *)reader)->signaled = true;
   env.mock.base.fence_reference(&reader, NULL);
   env.mock.fail_bo_map = env.mock.null_bo_map = false;
   cpu_begin_error = cpu_end_result = 0;
   pipe_resource_reference(&resource, NULL);
   loong_test_env_fini(&env);
}

static void test_failed_map_end(void)
{
   struct loong_test_env env = {0};
   CHECK(loong_test_env_init(&env), "create failed-map cleanup fixture");
   if (!env.ctx) return;
   struct pipe_resource *resource = server_resource(env.screen);
   CHECK(resource, "create failed-map resource");
   if (resource) {
      env.mock.base.bo_cpu_access_begin = test_cpu_begin;
      env.mock.base.bo_cpu_access_end = test_cpu_end;
      cpu_begins = cpu_ends = 0; cpu_begin_error = 0; cpu_end_result = -EIO;
      env.mock.fail_bo_map = true;
      struct pipe_box box = {.width = 16, .height = 1, .depth = 1};
      struct pipe_transfer *transfer = NULL;
      CHECK(!env.ctx->buffer_map(env.ctx, resource, 0, PIPE_MAP_READ, &box, &transfer) &&
            cpu_begins == 1 && cpu_ends == 1 && loong_context(env.ctx)->lost &&
            loong_context_error(loong_context(env.ctx)) == -EIO,
            "failed END during map error cleanup is sticky, not silently discarded");
      env.mock.fail_bo_map = false; cpu_end_result = 0;
      pipe_resource_reference(&resource, NULL);
   }
   loong_test_env_fini(&env);
}

static void test_server_wait_ordering(void)
{
   struct loong_test_env env;
   CHECK(loong_test_env_init(&env), "create server ordering fixture");
   if (!env.ctx) return;
   struct loong_context *ctx = loong_context(env.ctx);
   struct loong_fence *a = server_input(&env.mock), *b = server_input(&env.mock);
   struct pipe_resource *resource = server_resource(env.screen);
   CHECK(a && b && resource, "create server wait inputs and resource");
   if (!a || !b || !resource) goto cleanup;
   server_trace_begin(&env);
   env.mock.fence_signaled = false;
   uint32_t block[LOONG_FULL_STATE_IB_DWORDS] = {0};
   CHECK(loong_batch_add_resource(ctx, resource) &&
         loong_batch_append(ctx, block, ARRAY_SIZE(block), false), "queue draw before server wait");
   env.ctx->fence_server_sync(env.ctx, (struct pipe_fence_handle *)a, 0);
   CHECK(server_trace.count == 2 && server_trace.records[0].bytes &&
         !server_trace.records[0].count && !server_trace.records[1].bytes &&
         server_trace.records[1].count == 2 &&
         server_trace.records[1].deps[0] == server_trace.records[0].out &&
         server_trace.records[1].deps[1] == a,
         "earlier draw is submitted before wait, never dependent on the later producer");
   for (unsigned i = 0; i < 20; ++i) {
      struct loong_fence *input = i & 1 ? a : b;
      unsigned n = server_trace.count;
      env.ctx->fence_server_sync(env.ctx, (struct pipe_fence_handle *)input, 0);
      CHECK(server_trace.count == n + 1 && !server_trace.records[n].bytes &&
            server_trace.records[n].count == 2 &&
            server_trace.records[n].deps[0] == server_trace.records[n-1].out &&
            server_trace.records[n].deps[1] == input,
            "repeated server waits join the entire prefix and the exact new input");
   }
   CHECK(!env.mock.fence_blocking_waits && !ctx->lost && !loong_context_failed(ctx),
         "pending producers never block server_sync on the CPU");
   struct pipe_fence_handle *flushed = NULL;
   unsigned before = env.mock.submits;
   env.ctx->flush(env.ctx, &flushed, 0);
   CHECK(flushed == (struct pipe_fence_handle *)ctx->last_fence &&
         env.mock.submits == before, "empty flush returns the wait's new queue point");
   env.mock.base.fence_reference((struct loong_fence **)&flushed, NULL);
   struct loong_fence *barrier = ctx->server_fence;
   CHECK(barrier, "server wait has an exact completion observer");
   if (!barrier) { server_trace_end(); goto cleanup; }
   CHECK(loong_batch_add_resource(ctx, resource) &&
         loong_batch_append(ctx, block, ARRAY_SIZE(block), false) && loong_batch_flush(ctx),
         "submit draw after accumulated server waits");
   CHECK(ctx->server_fence == barrier && ctx->last_fence != barrier &&
         server_trace.records[server_trace.count-1].deps[0] == barrier,
         "draw consumes queue order but preserves the CPU wait obligation");
   struct pipe_box box = {.width = 16, .height = 1, .depth = 1};
   struct pipe_transfer *transfer = NULL;
   unsigned maps = env.mock.bo_maps;
   CHECK(!env.ctx->buffer_map(env.ctx, resource, 0, PIPE_MAP_READ | PIPE_MAP_DONTBLOCK,
                              &box, &transfer) && !transfer &&
         env.mock.bo_maps == maps && !ctx->lost && ctx->server_fence == barrier &&
         env.mock.last_fence_timeout == 0,
         "nonblocking CPU map preserves a pending wait without mapping or device loss");
   /* Supply a no-error completion, without conflating it with BO reclamation. */
   ((struct mock_fence *)barrier)->signaled = true;
   env.mock.fence_signal_on_wait = true;
   void *map = env.ctx->buffer_map(env.ctx, resource, 0, PIPE_MAP_READ, &box, &transfer);
   CHECK(map && transfer && !ctx->server_fence,
         "CPU access proceeds only after the explicit wait completes");
   if (transfer) env.ctx->buffer_unmap(env.ctx, transfer);
   CHECK(loong_batch_wait_all(ctx), "retire modeled draw resources");
   server_trace_end();
cleanup:
   env.mock.fence_signal_on_wait = true;
   env.mock.base.fence_reference(&a, NULL); env.mock.base.fence_reference(&b, NULL);
   pipe_resource_reference(&resource, NULL);
   loong_test_env_fini(&env);
}

static int accepted_server_failure(struct loong_cs_context *context,
                                   const struct loong_cs_submit *submit,
                                   struct loong_fence **fence)
{
   (void)context;
   CHECK(!submit->ib_size && !submit->ib_count, "server failure has no payload");
   *fence = NULL;
   *submit->receipt = (struct loong_submit_receipt){.acceptance = LOONG_SUBMIT_ACCEPTED,
                                                   .error = -EIO};
   return -EIO;
}
static int failed_server_query(struct loong_fence *fence, uint64_t timeout,
                               struct loong_result *result)
{
   (void)fence; (void)timeout;
   *result = (struct loong_result){.state = LOONG_RESULT_FAILED, .error = -ECANCELED};
   return 0;
}

static void test_server_wait_errors(void)
{
   for (unsigned mode = 0; mode < 8; ++mode) {
      struct loong_test_env env;
      CHECK(loong_test_env_init(&env), "create server error fixture");
      if (!env.ctx) return;
      struct loong_context *ctx = loong_context(env.ctx);
      struct loong_fence *input = server_input(&env.mock);
      struct pipe_resource *resource = server_resource(env.screen);
      if (!input || !resource) { loong_test_env_fini(&env); return; }
      env.mock.fail_submit = mode == 0;
      if (mode == 4) env.mock.base.cs_submit = unknown_submit;
      if (mode == 5) env.mock.base.cs_submit = accepted_server_failure;
      env.mock.fail_bo_list_create = mode == 6;
      int (*query)(struct loong_fence *, uint64_t, struct loong_result *) = env.mock.base.fence_query;
      env.mock.fence_signaled = false;
      env.ctx->fence_server_sync(env.ctx, (struct pipe_fence_handle *)input, mode == 1 ? 3 : 0);
      if (mode == 2 || mode == 3 || mode == 7) {
         if (mode == 7) env.mock.base.fence_query = failed_server_query;
         env.mock.fence_query_error = mode == 2 ? -EIO : 0;
         CHECK(!loong_batch_wait_server_sync(ctx, 1),
               "failed or timed out server dependency refuses CPU access");
         CHECK(ctx->server_fence && ctx->lost, "failed wait retains its observer and marks loss");
      }
      if (mode == 4 || mode == 5)
         CHECK(ctx->acceptance_unknown, "post-admission wait failure cannot be treated as rejection");
      if (mode == 7) CHECK(ctx->error == -ECANCELED, "preserve failed dependency status");
      CHECK(loong_context_failed(ctx) &&
            env.ctx->get_device_reset_status(env.ctx) == PIPE_UNKNOWN_CONTEXT_RESET,
            "void server wait failure is observable through reset status");
      unsigned before = env.mock.submits;
      env.mock.fail_submit = false;
      struct pipe_fence_handle *out = NULL;
      env.ctx->flush(env.ctx, &out, 0);
      CHECK(!out && before == env.mock.submits,
            "subsequent flush neither retries failed wait nor returns a stale fence");
      /* Explicit fixture cleanup proof: no actual GPU execution took place. */
      ctx->error = 0; ctx->lost = ctx->acceptance_unknown = false;
      env.mock.fence_query_error = 0; env.mock.fence_signal_on_wait = true;
      env.mock.base.fence_query = query; env.mock.fail_bo_list_create = false;
      env.mock.base.fence_reference(&input, NULL);
      pipe_resource_reference(&resource, NULL);
      loong_test_env_fini(&env);
   }
}

static void test_flush_resource_failure(void)
{
   struct loong_test_env env;
   CHECK(loong_test_env_init(&env), "create resource flush fixture");
   if (!env.ctx) return;
   struct loong_context *ctx = loong_context(env.ctx);
   struct pipe_resource *resource = server_resource(env.screen);
   struct pipe_resource *other = server_resource(env.screen);
   uint32_t block[LOONG_FULL_STATE_IB_DWORDS] = {0};
   CHECK(resource && other && loong_batch_add_resource(ctx, resource) &&
         loong_batch_append(ctx, block, ARRAY_SIZE(block), false), "prepare resource-specific flush");
   unsigned before = env.mock.submits;
   env.ctx->flush_resource(env.ctx, other);
   CHECK(env.mock.submits == before && loong_batch_has_pending(ctx),
         "unrelated resource flush does not publish this batch");
   env.mock.fail_submit = true;
   env.ctx->flush_resource(env.ctx, resource);
   CHECK(loong_context_failed(ctx) && loong_batch_has_pending(ctx),
         "resource flush retains rejected batch and latches failure");
   env.mock.fail_submit = false;
   struct pipe_fence_handle *out = NULL;
   env.ctx->flush(env.ctx, &out, 0);
   CHECK(!out && env.mock.submits == before,
         "latched resource flush failure prevents a later accidental retry");
   ctx->error = 0; /* test backend never executed this rejected batch */
   loong_batch_discard(ctx);
   pipe_resource_reference(&resource, NULL); pipe_resource_reference(&other, NULL);
   loong_test_env_fini(&env);
}

static void test_resource_export_ordering(void)
{
   for (unsigned mode = 0; mode < 3; ++mode) {
      struct loong_test_env env;
      CHECK(loong_test_env_init(&env), "create export producer fixture");
      if (!env.ctx) return;
      struct loong_context *ctx = loong_context(env.ctx);
      struct pipe_resource desc = {.target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM, .width0 = 16, .height0 = 16,
         .depth0 = 1, .array_size = 1, .bind = PIPE_BIND_LINEAR | PIPE_BIND_RENDER_TARGET};
      struct pipe_resource *image = env.screen->resource_create(env.screen, &desc);
      struct pipe_resource *other = server_resource(env.screen);
      CHECK(image && other, "create export target and unrelated producer");
      if (!image || !other) goto export_cleanup;
      uint32_t block[LOONG_FULL_STATE_IB_DWORDS] = {0};
      CHECK(loong_batch_add_resource(ctx, other) &&
            loong_batch_append(ctx, block, ARRAY_SIZE(block), false), "queue unrelated export work");
      struct winsys_handle handle = {.type = WINSYS_HANDLE_TYPE_FD, .handle = 0xabcdef};
      unsigned before = env.mock.submits;
      CHECK(env.screen->resource_get_handle(env.screen, env.ctx, image, &handle, 0) &&
            env.mock.submits == before && loong_batch_has_pending(ctx),
            "exporting another BO leaves unrelated pending work alone");
      CHECK(loong_batch_add_resource(ctx, image), "add exported target to queued producer");
      unsigned exports = env.mock.bo_exports;
      handle.handle = 0xabcdef;
      uint64_t value = UINT64_C(0xabcdef);
      env.mock.fail_submit = true;
      CHECK(!env.screen->resource_get_handle(env.screen, env.ctx, image, &handle, 0) &&
            handle.handle == 0xabcdef && env.mock.bo_exports == exports,
            "failed producer prevents FD export and leaves caller output unchanged");
      CHECK(!env.screen->resource_get_param(env.screen, env.ctx, image, 0, 0, 0,
             PIPE_RESOURCE_PARAM_HANDLE_TYPE_FD, 0, &value) &&
            value == UINT64_C(0xabcdef) && env.mock.bo_exports == exports,
            "get_param handle export obeys the same producer failure contract");
      CHECK(env.screen->resource_get_handle(env.screen, env.ctx, image, &handle,
             PIPE_HANDLE_USAGE_EXPLICIT_FLUSH) && env.mock.submits == before,
            "explicit-flush metadata export does not submit queued work");
      CHECK(image->bind & PIPE_BIND_SHARED, "successful handle export records sharing");
      env.mock.fail_submit = false;
      if (mode == 0) {
         env.mock.fence_signaled = false;
         env.mock.fence_signal_on_wait = true;
         CHECK(env.screen->resource_get_handle(env.screen, env.ctx, image, &handle, 0) &&
               env.mock.submits == before + 1 && env.mock.fence_blocking_waits,
               "normal export submits and drains its local producer before publishing FD");
         CHECK(loong_batch_wait_all(ctx), "drain export fixture resources");
      } else {
         if (mode == 1) ctx->error = -EIO;
         else ctx->lost = true;
         exports = env.mock.bo_exports;
         CHECK(!env.screen->resource_get_handle(env.screen, env.ctx, image, &handle,
                PIPE_HANDLE_USAGE_EXPLICIT_FLUSH) && env.mock.bo_exports == exports,
               "context error or loss forbids even explicit-flush export");
         ctx->error = 0; ctx->lost = false;
         loong_batch_discard(ctx); /* no execution in this model */
      }
export_cleanup:
      pipe_resource_reference(&image, NULL); pipe_resource_reference(&other, NULL);
      loong_test_env_fini(&env);
   }
}

static void
test_tracker_writer_and_capacity(struct pipe_screen *screen,
                                 struct mock_winsys *mock)
{
   struct pipe_resource desc = {
      .target = PIPE_BUFFER, .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 4096, .height0 = 1, .depth0 = 1, .array_size = 1,
      .bind = PIPE_BIND_VERTEX_BUFFER,
   };
   struct pipe_resource *resource = screen->resource_create(screen, &desc);
   CHECK(resource != NULL, "create tracker hazard resource");
   if (!resource)
      return;
   struct loong_screen *ls = loong_screen(screen);
   struct loong_bo *bo = loong_resource(resource)->bo;
   struct mock_fence *fences[7] = {0};
   for (unsigned i = 0; i < 7; ++i) {
      fences[i] = calloc(1, sizeof(*fences[i]));
      CHECK(fences[i] != NULL, "allocate tracker fence");
      if (!fences[i])
         goto finish;
      fences[i]->ws = mock;
      fences[i]->references = 1;
   }

   const struct loong_context *owner1 =
      (const struct loong_context *)(uintptr_t)1;
   CHECK(loong_screen_bo_access_prepare(ls, bo, owner1),
         "prepare writer slot before publication");
   loong_screen_bo_access_record(ls, bo, (struct loong_fence *)fences[0],
                                 owner1, true);
   loong_screen_bo_access_record(ls, bo, (struct loong_fence *)fences[1],
                                 owner1, false);
   struct loong_bo_access_result result;
   CHECK(loong_screen_bo_access_wait(ls, bo, NULL, true, 0, &result) == -1 &&
            result.waited == 1 && loong_screen_bo_access_count(ls, bo) == 2,
         "W then R retains unsignalled writer for CPU read");
   fences[0]->signaled = true;
   CHECK(loong_screen_bo_access_wait(ls, bo, NULL, true, 0, &result) == 1 &&
            loong_screen_bo_access_count(ls, bo) == 1,
         "completed writer clears without erasing later reader");

   for (unsigned i = 2; i < 7; ++i) {
      const struct loong_context *owner =
         (const struct loong_context *)(uintptr_t)(i + 1);
      CHECK(loong_screen_bo_access_prepare(ls, bo, owner),
            "prepare an additional context slot");
      loong_screen_bo_access_record(ls, bo, (struct loong_fence *)fences[i],
                                    owner, false);
   }
   CHECK(loong_screen_bo_access_count(ls, bo) == 6,
         "five additional contexts retain all live references");
   CHECK(loong_screen_bo_access_wait(ls, bo, NULL, false, 0, &result) == -1 &&
            loong_screen_bo_access_count(ls, bo) == 6,
         "failed wait does not evict a capacity-overflow dependency");

   uint32_t shared = 0;
   struct loong_bo *alias = NULL;
   uint64_t imported_size = 0;
   CHECK(mock->base.bo_export(bo, LOONG_BO_HANDLE_SHARED, &shared) == 0 &&
            mock->base.bo_import(&mock->base, LOONG_BO_HANDLE_SHARED, shared,
                                 mock->base.bo_get_size(bo),
                                 &alias, &imported_size) == 0 && alias,
         "create a second wrapper for the same backing");
   struct loong_bo *bad_alias = NULL;
   uint64_t bad_size = 0;
   CHECK(mock->base.bo_import(&mock->base, LOONG_BO_HANDLE_SHARED, shared,
                              imported_size - 1, &bad_alias, &bad_size) == -EINVAL &&
            !bad_alias && !bad_size,
         "reject an imported handle whose caller supplied size is not exact");
   if (alias) {
      CHECK(loong_screen_bo_access_count(ls, alias) == 6,
            "alias wrapper finds the canonical BO access record");
      loong_screen_bo_access_forget(ls, bo);
      CHECK(loong_screen_bo_access_count(ls, alias) == 6,
            "forgetting one alias retains another alias's live fences");
      mock->base.bo_destroy(alias);
   }

finish:
   loong_screen_bo_access_forget(ls, bo);
   for (unsigned i = 0; i < 7; ++i) {
      struct loong_fence *f = (struct loong_fence *)fences[i];
      mock->base.fence_reference(&f, NULL);
   }
   pipe_resource_reference(&resource, NULL);
}


/* A 16-bit-per-channel colour format rides the RGBA8 carrier (see
 * loong_packed16_convert): a CPU write through transfer_map must round-trip
 * through that conversion.  This is the shape a PBO upload takes -- st maps the
 * destination and texstores into it -- so a broken conversion here is what
 * makes dEQP's texsubimage2d_pbo / teximage3d_pbo 16-bit cases compare wrong.
 * Runs on the mock winsys, so it needs no GPU. */
static void
test_carrier16_roundtrip(struct pipe_context *ctx, struct pipe_screen *screen)
{
   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R16_FLOAT,
      .width0 = 4,
      .height0 = 4,
      .depth0 = 1,
      .array_size = 1,
      .last_level = 0,
      .nr_samples = 1,
      .usage = PIPE_USAGE_DEFAULT,
      .bind = PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *res = screen->resource_create(screen, &templ);
   CHECK(res, "create an R16F 2D texture on the RGBA8 carrier");
   if (!res)
      return;
   const struct pipe_box box = { .width = 4, .height = 4, .depth = 1 };
   struct pipe_transfer *t = NULL;
   uint16_t *map = ctx->texture_map(ctx, res, 0, PIPE_MAP_WRITE, &box, &t);
   CHECK(map && t, "map R16F for write");
   if (map && t) {
      for (unsigned i = 0; i < 16; i++)
         map[i] = _mesa_float_to_half((float)i / 16.0f);
      ctx->texture_unmap(ctx, t);
   }
   t = NULL;
   const uint16_t *rd = ctx->texture_map(ctx, res, 0, PIPE_MAP_READ, &box, &t);
   CHECK(rd && t, "map R16F for read");
   if (rd && t) {
      unsigned bad = 0;
      for (unsigned i = 0; i < 16; i++) {
         const float want = (float)i / 16.0f;
         const float got = _mesa_half_to_float(rd[i]);
         if (fabsf(got - want) > 1.0f / 255.0f)
            bad++;
      }
      CHECK(bad == 0, "R16F round-trips through the RGBA8 carrier");
      ctx->texture_unmap(ctx, t);
   }
   pipe_resource_reference(&res, NULL);
}


/* glTexSubImage3D on an R16F 3D texture: the client writes only a sub-box, so
 * the map/unmap pair must convert exactly that box and leave the rest of the
 * carrier untouched.  A copy-back that uses the whole level (rather than the
 * box) corrupts the neighbouring texels, which is the shape dEQP's
 * teximage3d_pbo / texsubimage2d_pbo 16-bit cases exercise. */
static void
test_carrier16_subbox(struct pipe_context *ctx, struct pipe_screen *screen)
{
   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_3D,
      .format = PIPE_FORMAT_R16_FLOAT,
      .width0 = 8,
      .height0 = 8,
      .depth0 = 2,
      .array_size = 1,
      .last_level = 0,
      .nr_samples = 1,
      .usage = PIPE_USAGE_DEFAULT,
      .bind = PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *res = screen->resource_create(screen, &templ);
   CHECK(res, "create an R16F 3D texture");
   if (!res)
      return;
   /* Fill the whole texture with 0.5 first. */
   const struct pipe_box full = { .width = 8, .height = 8, .depth = 2 };
   struct pipe_transfer *t = NULL;
   uint16_t *p = ctx->texture_map(ctx, res, 0, PIPE_MAP_WRITE, &full, &t);
   CHECK(p && t, "map the whole R16F 3D texture");
   if (p && t) {
      for (unsigned i = 0; i < 8 * 8 * 2; i++)
         p[i] = _mesa_float_to_half(0.5f);
      ctx->texture_unmap(ctx, t);
   }
   /* Now write a 4x4x1 sub-box at (2,2,1) with 0.25. */
   const struct pipe_box sub = { .x = 2, .y = 2, .z = 1,
                                 .width = 4, .height = 4, .depth = 1 };
   t = NULL;
   p = ctx->texture_map(ctx, res, 0, PIPE_MAP_WRITE, &sub, &t);
   CHECK(p && t, "map an R16F 3D sub-box");
   if (p && t) {
      for (unsigned i = 0; i < 4 * 4; i++)
         p[i] = _mesa_float_to_half(0.25f);
      ctx->texture_unmap(ctx, t);
   }
   /* Read everything back and check the box and its neighbours. */
   t = NULL;
   const uint16_t *rd = ctx->texture_map(ctx, res, 0, PIPE_MAP_READ, &full, &t);
   CHECK(rd && t, "read the R16F 3D texture back");
   if (rd && t) {
      unsigned bad_box = 0, bad_rest = 0;
      for (unsigned z = 0; z < 2; z++)
         for (unsigned y = 0; y < 8; y++)
            for (unsigned x = 0; x < 8; x++) {
               const bool in = z == 1 && x >= 2 && x < 6 && y >= 2 && y < 6;
               const float got = _mesa_half_to_float(rd[(z * 8 + y) * 8 + x]);
               const float want = in ? 0.25f : 0.5f;
               if (fabsf(got - want) > 1.0f / 255.0f)
                  in ? bad_box++ : bad_rest++;
            }
      CHECK(bad_box == 0, "the R16F 3D sub-box holds the written texels");
      CHECK(bad_rest == 0, "the R16F 3D sub-box leaves its neighbours alone");
      ctx->texture_unmap(ctx, t);
   }
   pipe_resource_reference(&res, NULL);
}

static void
test_access_tracker(struct pipe_context *ctx, struct pipe_screen *screen,
                    struct mock_winsys *mock_ptr)
{
/* Phase 1 item 1 (gallium_review_02): the screen-wide resource access
    * tracker.  An exact-shape blit is the cheapest way to queue one submission
    * that both reads (source texture) and writes (render-target destination),
    * and leaving its fence unsignalled lets the two CPU directions be
    * distinguished:
    *   - a CPU read of the source must NOT wait (the GPU only reads it),
    *   - a CPU write of the source must wait (a reader conflicts with a
    *     writer),
    *   - a CPU read of the destination must wait (the GPU writes it). */
   {
      struct pipe_resource access_template = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 4,
         .height0 = 4,
         .depth0 = 1,
         .array_size = 1,
         .last_level = 0,
         .nr_samples = 1,
         .usage = PIPE_USAGE_DEFAULT,
         .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW |
                 PIPE_BIND_LINEAR,
      };
      struct pipe_resource *access_src =
         screen->resource_create(screen, &access_template);
      struct pipe_resource *access_dst =
         screen->resource_create(screen, &access_template);
      CHECK(access_src && access_dst,
            "create the resource-access-tracker blit pair");
      if (access_src && access_dst) {
         const struct pipe_box access_box = { .width = 4, .height = 4,
                                              .depth = 1 };
         struct pipe_blit_info access_blit = {
            .dst = { .resource = access_dst,
                     .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                     .box = { .x = 0, .y = 0, .width = 4, .height = 4,
                              .depth = 1 } },
            .src = { .resource = access_src,
                     .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                     .box = { .x = 0, .y = 0, .width = 4, .height = 4,
                              .depth = 1 } },
            .mask = PIPE_MASK_RGBA,
            .filter = PIPE_TEX_FILTER_NEAREST,
         };
         const uint64_t records_before =
            loong_context(ctx)->stats.bo_access_records;
         mock_ptr->fence_signaled = false;
         mock_ptr->fence_signal_on_wait = true;
         ctx->blit(ctx, &access_blit);
         CHECK(loong_batch_flush(loong_context(ctx)),
               "the tracker probe submission is accepted");
         CHECK(loong_context(ctx)->stats.bo_access_records > records_before,
               "the submission publishes its BO touches to the tracker");

         /* Read of a reader-only BO: no wait, and the skip is counted. */
         const uint64_t map_waits_before =
            loong_context(ctx)->stats.cpu_map_waits;
         const uint64_t skips_before =
            loong_context(ctx)->stats.bo_access_read_skips;
         const unsigned fence_waits_before = mock_ptr->fence_waits;
         const uint64_t map_calls_before =
            loong_context(ctx)->stats.map_calls;
         const uint64_t direct_before =
            loong_context(ctx)->stats.map_path[LOONG_MAP_PATH_DIRECT];
         const uint64_t map_bytes_before =
            loong_context(ctx)->stats.map_bytes;
         const uint64_t map_read_before =
            loong_context(ctx)->stats.map_read;
         const uint64_t map_write_before =
            loong_context(ctx)->stats.map_write;
         struct pipe_transfer *transfer = NULL;
         void *map = ctx->texture_map(ctx, access_src, 0, PIPE_MAP_READ,
                                      &access_box, &transfer);
         CHECK(map && transfer &&
                  loong_context(ctx)->stats.cpu_map_waits == map_waits_before &&
                  loong_context(ctx)->stats.bo_access_read_skips > skips_before,
               "a CPU read of a BO the GPU only read does not wait");
         if (transfer)
            ctx->texture_unmap(ctx, transfer);

         /* Write of the same BO: the GPU reader conflicts, so it waits. */
         transfer = NULL;
         map = ctx->texture_map(ctx, access_src, 0, PIPE_MAP_WRITE,
                                &access_box, &transfer);
         CHECK(map && transfer &&
                  loong_context(ctx)->stats.cpu_map_waits > map_waits_before &&
                  mock_ptr->fence_waits > fence_waits_before,
               "a CPU write of a BO the GPU still reads waits for the reader");
         if (transfer)
            ctx->texture_unmap(ctx, transfer);

         /* Map-path attribution (Phase 1 item 6): the two maps above went
          * through the direct path and their direction is recorded. */
         CHECK(loong_context(ctx)->stats.map_calls == map_calls_before + 2 &&
                  loong_context(ctx)->stats.map_path[LOONG_MAP_PATH_DIRECT] ==
                     direct_before + 2 &&
                  loong_context(ctx)->stats.map_bytes ==
                     map_bytes_before + 2 * 4 * 4 * 4 &&
                  loong_context(ctx)->stats.map_read == map_read_before + 1 &&
                  loong_context(ctx)->stats.map_write == map_write_before + 1,
               "transfer maps are attributed to their path, direction and bytes");
         /* A tiled render target takes the tile-2 CPU decode, which is the
          * CPU conversion the counters have to separate from a direct map.  A
          * single-level colour image is linear now, so the fixture carries a
          * mip chain: the shapes that keep tile-2 are the multi-level, array,
          * cube, MSAA and depth ones. */
         struct pipe_resource tiled_template = access_template;
         tiled_template.bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
         tiled_template.last_level = 1;
         struct pipe_resource *tiled_src =
            screen->resource_create(screen, &tiled_template);
         CHECK(tiled_src != NULL, "create the tile-2 map source");
         if (tiled_src) {
            const uint64_t tile2_before =
               loong_context(ctx)->stats.map_path[LOONG_MAP_PATH_TILE2];
            const uint64_t conv_before =
               loong_context(ctx)->stats.map_conversion_bytes;
            const struct pipe_box tiled_box = { .width = 4, .height = 4,
                                                .depth = 1 };
            struct pipe_transfer *tiled_transfer = NULL;
            void *tiled_map = ctx->texture_map(ctx, tiled_src, 0,
                                               PIPE_MAP_WRITE, &tiled_box,
                                               &tiled_transfer);
            CHECK(tiled_map && tiled_transfer &&
                     loong_context(ctx)->stats.map_path[LOONG_MAP_PATH_TILE2] >
                        tile2_before &&
                     loong_context(ctx)->stats.map_conversion_bytes >
                        conv_before,
                  "a tile-2 map is attributed with its CPU conversion bytes");
            if (tiled_transfer)
               ctx->texture_unmap(ctx, tiled_transfer);
            pipe_resource_reference(&tiled_src, NULL);
         }

         /* Read of the destination: the GPU writes it, so it waits. */
         const uint64_t map_waits_before2 =
            loong_context(ctx)->stats.cpu_map_waits;
         transfer = NULL;
         map = ctx->texture_map(ctx, access_dst, 0, PIPE_MAP_READ,
                                &access_box, &transfer);
         CHECK(map && transfer &&
                  loong_context(ctx)->stats.cpu_map_waits > map_waits_before2,
               "a CPU read of a GPU-written BO waits for the writer");
         if (transfer)
            ctx->texture_unmap(ctx, transfer);

         /* Discard-write half: a write over contents the caller discarded
          * (PIPE_MAP_DISCARD_WHOLE_RESOURCE) still conflicts with a GPU
          * reader, because that reader is consuming those bytes right now:
          * the discard promise is that the *caller* will not read the old
          * contents, not that an in-flight draw may be handed the new ones.
          * piglit spec/arb_map_buffer_range/map_invalidate_range_bit
          * offset=0 (map slot 0 of a VBO with GL_MAP_INVALIDATE_RANGE_BIT and
          * draw from it 700 times) fails on exactly this if readers are
          * skipped.  A second blit re-arms a reader-only touch because the
          * checks above consumed the first. */
         struct pipe_resource *discard_src =
            screen->resource_create(screen, &access_template);
         struct pipe_resource *discard_dst =
            screen->resource_create(screen, &access_template);
         if (discard_src && discard_dst) {
            struct pipe_blit_info discard_blit = access_blit;
            discard_blit.src.resource = discard_src;
            discard_blit.dst.resource = discard_dst;
            ctx->blit(ctx, &discard_blit);
            CHECK(loong_batch_flush(loong_context(ctx)),
                  "the discard-write probe submission is accepted");
            const uint64_t discard_waits =
               loong_context(ctx)->stats.cpu_map_waits;
            const uint64_t discard_skips =
               loong_context(ctx)->stats.bo_access_read_skips;
            struct pipe_transfer *discard_transfer = NULL;
            void *discard_map = ctx->texture_map(
               ctx, discard_src, 0,
               PIPE_MAP_WRITE | PIPE_MAP_DISCARD_WHOLE_RESOURCE, &access_box,
               &discard_transfer);
            CHECK(discard_map && discard_transfer &&
                     loong_context(ctx)->stats.cpu_map_waits ==
                        discard_waits + 1 &&
                     loong_context(ctx)->stats.bo_access_read_skips ==
                        discard_skips,
                  "a discard write of a reader-only BO waits for the reader");
            if (discard_transfer)
               ctx->texture_unmap(ctx, discard_transfer);
         }
         pipe_resource_reference(&discard_dst, NULL);
         pipe_resource_reference(&discard_src, NULL);

         /* The discard map above deliberately did not wait, so its fence is
          * still unsignalled: keep the mock's signal-on-wait in place until the
          * final drain has retired it. */
         pipe_resource_reference(&access_src, NULL);
         pipe_resource_reference(&access_dst, NULL);
         loong_test_flush_batch(ctx);
         mock_ptr->fence_signal_on_wait = false;
      }
   }
}

static void
test_discard_rename(struct pipe_context *ctx, struct pipe_screen *screen,
                    struct mock_winsys *mock_ptr)
{
/* Phase 1 item 3, step 2: a whole-resource discard renames the buffer's
    * BO/VA pair instead of waiting, and the old pair stays mapped until the
    * submissions that name its address retire. */
   {
      struct loong_context *rename_ctx = loong_context(ctx);
      struct loong_screen *rename_screen = loong_screen(screen);
      struct pipe_resource rename_template = {
         .target = PIPE_BUFFER,
         .format = PIPE_FORMAT_R8_UNORM,
         .width0 = 256,
         .height0 = 1,
         .depth0 = 1,
         .array_size = 1,
         .last_level = 0,
         .nr_samples = 1,
         .usage = PIPE_USAGE_DEFAULT,
         .bind = PIPE_BIND_VERTEX_BUFFER,
      };
      struct pipe_resource *renamed =
         screen->resource_create(screen, &rename_template);
      CHECK(renamed != NULL, "create the discard-rename buffer");
      if (renamed) {
         struct loong_resource *lres = loong_resource(renamed);
         const struct loong_bo *old_bo = lres->bo;
         const uint64_t old_address = lres->gpu_address;
         /* Queue a submission that references the buffer. */
         static uint32_t rename_block[LOONG_FULL_STATE_IB_DWORDS];
         memset(rename_block, 0, sizeof(rename_block));
         mock_ptr->fence_signaled = false;
         mock_ptr->fence_signal_on_wait = true;
         CHECK(loong_batch_add_resource(rename_ctx, renamed) &&
                  loong_batch_append(rename_ctx, rename_block,
                                     LOONG_FULL_STATE_IB_DWORDS, false) &&
                  loong_batch_flush(rename_ctx),
               "the rename source is referenced by an in-flight submission");
         CHECK(loong_screen_bo_access_count(rename_screen, lres->bo) > 0,
               "the tracker records the submission's reference");
         const unsigned destroys_before = mock_ptr->bo_destroys;
         CHECK(loong_resource_rename_bo(rename_ctx, lres) &&
                  lres->bo != old_bo &&
                  lres->gpu_address != old_address &&
                  mock_ptr->bo_destroys == destroys_before,
               "a discard rename gives the buffer a fresh BO and pins the old one");
         /* The old pair is released only once the referencing fence retires. */
         loong_resource_retired_drain(rename_screen, lres, false);
         CHECK(lres->retired != NULL,
               "an unsignalled submission keeps the old BO pinned");
         loong_resource_retired_drain(rename_screen, lres, true);
         CHECK(lres->retired == NULL &&
                  mock_ptr->bo_destroys == destroys_before + 1,
               "the old BO is released once its fence retires");
         pipe_resource_reference(&renamed, NULL);
         loong_test_flush_batch(ctx);
      }

      /* The map path itself: with an in-flight reference, a
       * PIPE_MAP_WRITE|DISCARD_WHOLE_RESOURCE buffer map renames the BO and
       * returns without waiting for that reference. */
      struct pipe_resource *mapped =
         screen->resource_create(screen, &rename_template);
      CHECK(mapped != NULL, "create the discard-mapped buffer");
      if (mapped) {
         struct loong_resource *lmap = loong_resource(mapped);
         const struct loong_bo *map_old_bo = lmap->bo;
         static uint32_t map_block[LOONG_FULL_STATE_IB_DWORDS];
         memset(map_block, 0, sizeof(map_block));
         CHECK(loong_batch_add_resource(rename_ctx, mapped) &&
                  loong_batch_append(rename_ctx, map_block,
                                     LOONG_FULL_STATE_IB_DWORDS, false) &&
                  loong_batch_flush(rename_ctx),
               "the discard-mapped buffer is referenced by a submission");
         const uint64_t renames_before = rename_ctx->stats.discard_renames;
         const uint64_t waits_before = rename_ctx->stats.cpu_map_waits;
         const struct pipe_box map_box = { .width = 256, .height = 1,
                                           .depth = 1 };
         struct pipe_transfer *map_transfer = NULL;
         void *discard_map = ctx->buffer_map(
            ctx, mapped, 0, PIPE_MAP_WRITE | PIPE_MAP_DISCARD_WHOLE_RESOURCE,
            &map_box, &map_transfer);
         CHECK(discard_map && map_transfer &&
                  rename_ctx->stats.discard_renames == renames_before + 1 &&
                  lmap->bo != map_old_bo &&
                  rename_ctx->stats.cpu_map_waits == waits_before,
               "a discard-whole buffer map renames instead of waiting");
         if (map_transfer)
            ctx->buffer_unmap(ctx, map_transfer);
         loong_resource_retired_drain(rename_screen, lmap, true);
         CHECK(lmap->retired == NULL,
               "the retired pair is released after its fence retires");
         pipe_resource_reference(&mapped, NULL);
         loong_test_flush_batch(ctx);
      }
      mock_ptr->fence_signal_on_wait = false;
   }
}

int
main(void)
{
   for (unsigned i = 0; i < 9; i++) test_vertex_snapshot(i);
   test_vertex_uploader_alias();
   test_constant_debug_tail();
   for (unsigned i = 0; i < 7; i++) test_constant_snapshot(i);
   for (unsigned i = 0; i < 5; i++) test_restart_cpu_read(i);
   test_uploader_publish(0);
   test_uploader_publish(1);
   test_uploader_generations(false);
   test_uploader_generations(true);
   test_uploader_replacement_failure(0);
   test_uploader_replacement_failure(1);
   for (unsigned mode = 0; mode < 7; ++mode)
      test_context_retirement_destroy(mode);
   test_failed_map_end();
   for (unsigned i = 0; i < 7; i++) test_subdata_access(i);
   test_batch_failure_receipt(LOONG_SUBMIT_REJECTED, -ENOMEM, false);
   test_batch_failure_receipt(LOONG_SUBMIT_ACCEPTED, -EIO, false);
   test_batch_failure_receipt(LOONG_SUBMIT_ACCEPTED, -EIO, true);
   test_batch_failure_receipt(LOONG_SUBMIT_ACCEPTED, 0, false);
   test_batch_failure_receipt(LOONG_SUBMIT_ACCEPTANCE_UNKNOWN, -EFAULT, false);
   test_batch_failure_receipt(LOONG_SUBMIT_ACCEPTANCE_UNKNOWN, -EFAULT, true);
   test_server_wait_ordering();
   test_server_wait_errors();
   test_flush_resource_failure();
   test_resource_export_ordering();
   test_standalone_retention(false);
   test_standalone_retention(true);
   struct loong_test_env env;
   if (!loong_test_env_init(&env)) {
      fprintf(stderr, "FAIL: create the mock screen and context\n");
      return 1;
   }
   /* Acceptance-unknown IB/argument bytes stay immutable, including when a
    * pool still has room. Do not touch cursor state or allocate replacements. */
   struct loong_context *guard_ctx = loong_context(env.ctx);
   const unsigned creates = env.mock.bo_creates;
   const uint32_t words[] = {0};
   guard_ctx->acceptance_unknown = true;
   CHECK(!loong_batch_alloc_argument(guard_ctx) &&
         !loong_batch_append(guard_ctx, words, 1, false) &&
         !loong_batch_sync_submit(guard_ctx, words, 1) &&
         env.mock.bo_creates == creates,
         "unknown acceptance stops private IB/arena mutation before allocation");
   guard_ctx->acceptance_unknown = false; /* Test fixture never submitted work. */
   test_transfer_cpu_lease(&env);
   test_carrier16_roundtrip(env.ctx, env.screen);
   test_carrier16_subbox(env.ctx, env.screen);
   test_access_tracker(env.ctx, env.screen, &env.mock);
   test_tracker_writer_and_capacity(env.screen, &env.mock);
   test_discard_rename(env.ctx, env.screen, &env.mock);
   loong_test_env_fini(&env);
   if (loong_test_failures) {
      fprintf(stderr, "%u loong transfer checks failed\n", loong_test_failures);
      return 1;
   }
   printf("loong transfer checks passed\n");
   return 0;
}
