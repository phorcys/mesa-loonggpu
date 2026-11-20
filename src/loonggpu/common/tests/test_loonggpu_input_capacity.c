/* SPDX-License-Identifier: MIT */
/* Real managed capture/submit/retirement; no kernel/GPU scheduling claim. */
#include <stdlib.h>
static void *capacity_calloc(size_t count, size_t size);
#define calloc capacity_calloc
#define LOONGGPU_TEST_WITH_HAZARD
int submit_fixture_main(void);
#include "test_loonggpu_submit.c"
#undef calloc

static size_t fail_count, fail_size;
static unsigned injected_failures;
static void *capacity_calloc(size_t count, size_t size)
{
   if (count == fail_count && size == fail_size) {
      injected_failures++;
      return NULL;
   }
   return calloc(count, size);
}
static void many_readers(unsigned count, bool unmap)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   ws->info.features |= DRM_LOONGGPU_FEATURE_LARGE_SYNC_INPUTS;
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t va = bind_bo(ws, bo, 0);
   struct loonggpu_resource_view key = view(ws, va);
   struct drm_loonggpu_exec_ib ib = {.addr = va, .size_dw = 8};
   struct loonggpu_job **readers = calloc(count, sizeof(*readers));
   for (unsigned i = 0; i < count; i++) {
      readers[i] = submit_bo_access(ws, va, LOONGGPU_RESOURCE_ACCESS_READ);
      assert(!exec_input_count);
   }
   assert(bo->resource_references == count);
   struct loonggpu_job *consumer = NULL;
   unsigned before = exec_calls, before_binds = native_binds;
   unsigned before_waits = waits;
   if (count == 33) {
      /* Capture/folding storage failure is still pre-admission on an old kernel. */
      ws->info.features &= ~DRM_LOONGGPU_FEATURE_LARGE_SYNC_INPUTS;
      fail_count = 33; fail_size = sizeof(struct drm_loonggpu_sync);
      assert(loonggpu_winsys_submit(ws, 2, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1, NULL, 0, NULL, 0,
                                     &key, 1, &consumer) == -ENOMEM);
      fail_count = fail_size = 0;
      assert(!consumer && exec_calls == before && !ws->error);
      ws->info.features |= DRM_LOONGGPU_FEATURE_LARGE_SYNC_INPUTS;
      const size_t sizes[][2] = {
         {32, sizeof(struct loonggpu_completion *)},
         {64, sizeof(struct loonggpu_completion *)},
         {33, sizeof(struct drm_loonggpu_sync)},
      };
      for (unsigned i = 0; i < 3; i++) {
         fail_count = sizes[i][0]; fail_size = sizes[i][1];
         int ret = unmap ? loonggpu_winsys_bind_submit(ws, NULL, 0, key,
                            NULL, 0, NULL, 0, &consumer) :
                          loonggpu_winsys_submit(ws, 2, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1, NULL, 0, NULL, 0,
                            &key, 1, &consumer);
         assert(ret == -ENOMEM && !consumer && !ws->error);
         assert(exec_calls == before && native_binds == before_binds);
         assert(bo->resource_references == count && !ws->vas->busy && !ws->vas->release_requested);
         fail_count = fail_size = 0;
         for (unsigned j = 0; j < count; j++)
            assert(readers[j]->completion->references == 2);
      }
   }
   if (count == DRM_LOONGGPU_MAX_SYNC_INPUTS) {
      struct drm_loonggpu_sync extra = {.handle = 1};
      fail_count = DRM_LOONGGPU_MAX_SYNC_INPUTS + 1; fail_size = sizeof(struct drm_loonggpu_sync);
      assert(loonggpu_winsys_submit(ws, 2, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1, &extra, 1, NULL, 0,
                                     &key, 1, &consumer) == -ENOMEM);
      fail_count = fail_size = 0;
      assert(!consumer && exec_calls == before && !ws->error);
   }
   if (unmap)
      assert(!loonggpu_winsys_bind_submit(ws, NULL, 0, key, NULL, 0, NULL, 0, &consumer));
   else
      assert(!loonggpu_winsys_submit(ws, 2, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1, NULL, 0, NULL, 0, &key, 1, &consumer));
   assert((unmap ? bind_input_count : exec_input_count) == count);
   struct drm_loonggpu_sync *captured = unmap ? captured_bind_inputs : captured_exec_inputs;
   for (unsigned i = 0; i < count; i++) {
      assert(captured[count - 1 - i].handle == readers[i]->done);
      assert(!captured[i].flags && !captured[i].point);
      assert(readers[i]->completion->references == 2); /* kernel captured inputs */
   }
   assert(wait_result(consumer, 0) == -ETIME && waits == before_waits);
   for (unsigned i = 0; i < count; i++) {
      signal_job(readers[i]->done, 1, 0);
      assert(!wait_retired_result(readers[i], 2000000000));
      loonggpu_job_destroy(readers[i]);
   }
   signal_job(consumer->done, 1, 0);
   assert(!wait_retired_result(consumer, 2000000000));
   loonggpu_job_destroy(consumer);
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_winsys_destroy(ws);
   free(readers);
   printf("PASS: %u exact reader hazards -> %s, no GPU wait, owners retired\n", count, unmap ? "UNMAP" : "EXEC");
}
static void pending_maps(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   ws->info.features |= DRM_LOONGGPU_FEATURE_LARGE_SYNC_INPUTS;
   struct loonggpu_bo *bo[33];
   struct loonggpu_resource_view views[33];
   struct loonggpu_job *maps[33], *exec;
   for (unsigned i = 0; i < 33; i++) {
      bo[i] = loonggpu_winsys_bo_create(ws, 16384, 0);
      uint64_t va = loonggpu_winsys_va_alloc(ws, 1);
      views[i] = view(ws, va);
      maps[i] = bind_submit(ws, bo[i], va);
   }
   struct drm_loonggpu_exec_ib ib = {.addr = views[0].va, .size_dw = 8};
   assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1, NULL, 0, NULL, 0, views, 33, &exec));
   assert(exec_input_count == 33 && !waits);
   for (unsigned i = 0; i < 33; i++) {
      assert(captured_exec_inputs[32 - i].handle == maps[i]->done);
      loonggpu_winsys_bo_destroy(ws, bo[i]);
      signal_job(maps[i]->done, 1, 0);
      assert(!wait_retired_result(maps[i], 2000000000));
      loonggpu_job_destroy(maps[i]);
   }
   signal_job(exec->done, 1, 0);
   assert(!wait_retired_result(exec, 2000000000));
   loonggpu_job_destroy(exec);
   loonggpu_winsys_destroy(ws);
   puts("PASS: 33 pending managed MAPs feed one EXEC and retain released BO/VA owners");
}
static unsigned union_seen[DRM_LOONGGPU_MAX_SYNC_INPUTS], union_frames;
static uint32_t union_done[2], union_prior;
static unsigned union_hazards, union_limit;
static void union_capture(uint32_t queue, uint32_t ibs)
{
   (void)queue; assert(!ibs && union_frames < 2 && exec_input_count <= union_limit);
   union_done[union_frames++] = captured_exec_outputs[exec_output_count - 1].handle;
   for (unsigned i = 0; i < exec_input_count; i++) {
      const struct drm_loonggpu_sync *s = &captured_exec_inputs[i];
      if (s->handle == 9000) {
         assert(s->flags == DRM_LOONGGPU_SYNC_TIMELINE && s->point >= (1ull << 48));
         uint64_t point = s->point - (1ull << 48); assert(point < union_limit);
         union_seen[point]++;
      } else if (s->handle == union_prior) {
         assert(!s->flags && !s->point); union_hazards++;
      }
   }
}
/* Capacity belongs to the union of exact (handle, flags, point) inputs.
 * Exercise both the legacy bound and the negotiated large-input bound. */
static void input_union(unsigned limit, bool unmap, unsigned shape)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   if (limit == DRM_LOONGGPU_MAX_SYNC_INPUTS)
      ws->info.features |= DRM_LOONGGPU_FEATURE_LARGE_SYNC_INPUTS;
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t va = bind_bo(ws, bo, 0);
   struct loonggpu_resource_view key = view(ws, va);
   struct loonggpu_job *prior = submit_bo_access(ws, va, LOONGGPU_RESOURCE_ACCESS_WRITE);
   struct drm_loonggpu_sync *inputs = calloc(limit, sizeof(*inputs));
   assert(inputs);
   for (unsigned i = 0; i < limit; i++) {
      inputs[i].handle = (shape == 1 || shape == 4) ? prior->done : 9000;
      if (shape == 2 || shape == 3) {
         inputs[i].flags = DRM_LOONGGPU_SYNC_TIMELINE;
         inputs[i].point = (1ull << 48) + (shape == 2 ? i % 2 : i);
      }
   }
   if (shape == 4) {
      for (unsigned i = 0; i < limit; i += 2) {
         inputs[i].flags = DRM_LOONGGPU_SYNC_TIMELINE;
         inputs[i].point = 1ull << 48;
      }
   }
   if (shape == 5) {
      for (unsigned i = 0; i < limit; i++)
         inputs[i].handle = 9000 + i % (limit - 1);
   }
   unsigned calls = exec_calls, binds = native_binds, before_waits = waits;
   struct loonggpu_job *consumer = NULL;
   union_frames = union_hazards = 0; union_limit = limit; union_prior = prior->done;
   memset(union_seen, 0, sizeof(union_seen));
   exec_capture_hook = shape == 3 && !unmap ? union_capture : NULL;
   int ret = unmap ? loonggpu_winsys_bind_submit(ws, NULL, 0, key,
      inputs, limit, NULL, 0, &consumer) : loonggpu_winsys_submit(ws, 2, LOONGGPU_SUBMIT_IMPLICIT,
      NULL, 0, inputs, limit, NULL, 0, &key, 1, &consumer);
   exec_capture_hook = NULL;
   if (shape == 3 && !unmap) {
      assert(!ret && consumer && union_frames == 2 && union_hazards == 1);
      for (unsigned i = 0; i < limit; i++) assert(union_seen[i] == 1);
      assert(union_done[1] == consumer->done && wait_result(consumer, 0) == -ETIME);
   } else if (shape == 3) {
      /* Every timeline point is distinct; plus the hazard really overflows. */
      assert(ret == -E2BIG && !consumer && !ws->error);
      assert(exec_calls == calls && native_binds == binds);
      assert(bo->resource_references == 1 && !ws->vas->busy);
      assert(prior->completion->references == 2);
   } else {
      assert(!ret && consumer);
      unsigned count = unmap ? bind_input_count : exec_input_count;
      struct drm_loonggpu_sync *captured = unmap ? captured_bind_inputs : captured_exec_inputs;
      assert(count == (shape == 1 ? 1 : shape == 2 ? 3 : shape == 5 ? limit : 2));
      assert(!memcmp(captured, inputs, (shape == 5 ? limit - 1 : shape == 2 || shape == 4 ? 2 : 1) * sizeof(*inputs)));
      assert(captured[count - 1].handle == prior->done &&
             !captured[count - 1].flags && !captured[count - 1].point);
      assert(wait_result(consumer, 0) == -ETIME);
   }
   assert(waits == before_waits);
   signal_job(prior->done, 1, 0);
   assert(!wait_retired_result(prior, 2000000000));
   loonggpu_job_destroy(prior);
   if (consumer) {
      if (shape == 3 && !unmap) signal_job(union_done[0], 1, 0);
      signal_job(consumer->done, 1, 0);
      assert(!wait_retired_result(consumer, 2000000000));
      loonggpu_job_destroy(consumer);
   }
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_winsys_destroy(ws);
   free(inputs);
   printf("PASS: union limit=%u %s shape=%u; exact inputs and rollback\n",
          limit, unmap ? "UNMAP" : "EXEC", shape);
}
int main(void)
{
   alarm(40);
   for (unsigned shape = 0; shape < 6; shape++)
      for (unsigned unmap = 0; unmap < 2; unmap++) {
         input_union(LOONGGPU_WINSYS_MAX_HAZARD_INPUTS, unmap, shape);
         input_union(DRM_LOONGGPU_MAX_SYNC_INPUTS, unmap, shape);
      }
   many_readers(17, false);
   many_readers(33, false);
   many_readers(33, true);
   many_readers(1024, true);
   many_readers(4096, false);
   pending_maps();
   assert(injected_failures == 9);
   for (uint32_t i = 1001; i <= next_sync; i++) assert(!syncs[i].alive);
   puts("PASS: feature gate, native bound and combined EXEC folding, nine allocation rollbacks and exact handle lifetime");
   return 0;
}
