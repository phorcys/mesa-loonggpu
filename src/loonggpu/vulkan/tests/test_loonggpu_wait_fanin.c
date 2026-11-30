/* SPDX-License-Identifier: MIT */
/* Actual queue/vkcore/common code; modeled published DRM dependencies. */
#define LOONGGPU_TEST_MODEL_INPUTS DRM_LOONGGPU_MAX_SYNC_INPUTS
#include "runtime_sync_fixture.h"

static unsigned observed_limit, observed_max, observed_inputs, failure_cases;
static uint32_t first_input, input_count;
static unsigned seen[DRM_LOONGGPU_MAX_SYNC_INPUTS + 1];
static void capture(uint32_t queue, uint32_t ibs)
{
   model_capture(queue, ibs);
   assert(!ibs && exec_input_count <= observed_limit);
   observed_max = MAX2(observed_max, exec_input_count);
   for (unsigned i=0; i<exec_input_count; i++) {
      const struct drm_loonggpu_sync *s = &captured_exec_inputs[i];
      if (s->handle >= first_input && s->handle - first_input < input_count) {
         unsigned index = s->handle - first_input;
         assert(s->flags == DRM_LOONGGPU_SYNC_TIMELINE);
         assert(s->point == (UINT64_C(1) << 48) + index + 1);
         seen[index]++; observed_inputs++;
      }
   }
}

static void run(unsigned limit, unsigned count, unsigned delayed, unsigned fail, bool prior)
{
   struct runtime_fixture f; runtime_init(&f, false);
   if (limit == 16) f.core.ws->info.features &= ~DRM_LOONGGPU_FEATURE_LARGE_SYNC_INPUTS;
   observed_limit = limit; observed_max = observed_inputs = 0;
   memset(seen, 0, sizeof(seen)); input_count = count;
   struct vk_drm_syncobj *native = calloc(count + 1, sizeof(*native));
   struct vk_sync_wait *waits = calloc(count, sizeof(*waits));
   assert(native && waits);
   pthread_mutex_lock(&model_lock);
   node_count = 3; nodes[1].complete = true; /* node 2 is the one delayed input */
   pthread_mutex_unlock(&model_lock);
   for (unsigned i=0; i<=count; i++) {
      native[i].base.type = &f.physical.drm_sync_type;
      native[i].base.flags = VK_SYNC_IS_TIMELINE;
      assert(!loonggpu_winsys_syncobj_create(f.core.ws, &native[i].syncobj));
      if (!i) first_input = native[i].syncobj;
      if (i == count) continue;
      waits[i] = (struct vk_sync_wait){.sync=&native[i].base,
         .wait_value=(UINT64_C(1) << 48) + i + 1};
      pthread_mutex_lock(&model_lock);
      model_set(native[i].syncobj, waits[i].wait_value, i == delayed ? 2 : 1);
      pthread_mutex_unlock(&model_lock);
   }
   if (prior) {
      f.queues[0].serial_point = 7;
      pthread_mutex_lock(&model_lock);
      model_set(f.queues[0].serial, 7, 3);
      pthread_mutex_unlock(&model_lock);
   }
   const uint64_t initial_serial = f.queues[0].serial_point;
   struct vk_sync_signal output = {.sync=&native[count].base, .signal_value=17};
   struct vk_queue_submit submit = {.waits=waits, .wait_count=count,
      .signals=&output, .signal_count=1};
   exec_capture_hook = capture; model_fail_exec = fail;
   /* The failure kind decides the Vulkan result: -ENOSPC is device space,
    * -EIO is a lost queue.  The fixture default (-ENOMEM) is host OOM, which
    * this case is not modelling. */
   if (fail)
      model_fail_exec_error = fail == 1 ? -ENOSPC : -EIO;
   VkResult result = loonggpu_queue_submit(&f.queues[0].vk, &submit);
   printf("submit limit=%u waits=%u result=%d accepted=%u\n", limit, count, result, model_accepted);
   if (!fail) {
      assert(result == VK_SUCCESS);
      assert(observed_inputs == count);
      for (unsigned i=0; i<count; i++) assert(seen[i] == 1);
      pthread_mutex_lock(&model_lock);
      unsigned out = model_lookup(native[count].syncobj, 17);
      assert(out && !nodes[out].complete && !nodes[2].complete);
      nodes[2].complete = true; model_progress();
      if (prior) {
         assert(!nodes[out].complete);
         nodes[3].complete = true; model_progress();
      }
      assert(nodes[out].complete);
      pthread_mutex_unlock(&model_lock);
      unsigned batches = count >= limit ? (count + limit - 2) / (limit - 1) : 0;
      assert(model_accepted == batches + 1 && f.queues[0].serial_point == initial_serial + batches + 1);
   } else {
      assert(result == (fail == 1 ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_ERROR_DEVICE_LOST));
      assert(f.queues[0].serial_point == initial_serial + fail - 1);
      pthread_mutex_lock(&model_lock);
      assert(!model_lookup(native[count].syncobj, 17));
      nodes[2].complete = true; model_progress();
      pthread_mutex_unlock(&model_lock);
      assert(model_accepted == fail - 1);
      assert(loonggpu_device_is_lost(f.device) == (fail != 1)); failure_cases++;
      /* A failed partial submit leaves admitted jobs behind; teardown drops the
       * frontend observers the same way device destruction does. */
      loonggpu_vk_device_discard_submissions(&f.core);
   }
   for (unsigned i=0; i<=count; i++) loonggpu_winsys_syncobj_destroy(f.core.ws, native[i].syncobj);
   free(native); free(waits); runtime_finish(&f);
   model_fail_exec_error = -ENOMEM;
   next_sync = 1000; /* Each case has closed every handle and joined all services. */
   printf("PASS limit=%u waits=%u delayed=%u fail=%u max-inputs=%u\n",
          limit, count, delayed, fail, observed_max);
}

static uint32_t map_handles[64], map_seen[64];
static unsigned active_maps;

static void combined_map(uint32_t done)
{
   pthread_mutex_lock(&model_lock);
   assert(++node_count < ARRAY_SIZE(nodes));
   nodes[node_count].done = done;
   nodes[node_count].dependencies[0] = 2;
   nodes[node_count].count = 1;
   model_set(done, 0, node_count);
   pthread_mutex_unlock(&model_lock);
}

static void combined_capture(uint32_t queue, uint32_t ibs)
{
   model_capture(queue, ibs);
   assert(!ibs && exec_input_count <= observed_limit);
   observed_max = MAX2(observed_max, exec_input_count);
   for (unsigned i = 0; i < exec_input_count; i++) {
      const struct drm_loonggpu_sync *s = &captured_exec_inputs[i];
      for (unsigned m = 0; m < active_maps; m++)
         if (s->handle == map_handles[m]) {
            assert(!s->flags && !s->point); map_seen[m]++;
         }
      if (s->handle >= first_input && s->handle - first_input < input_count) {
         unsigned index = s->handle - first_input;
         assert(s->flags == DRM_LOONGGPU_SYNC_TIMELINE);
         assert(s->point == (UINT64_C(1) << 48) + index + 1);
         seen[index]++;
      }
   }
}

static void combined(unsigned limit, unsigned waits, unsigned maps, unsigned fail)
{
   struct runtime_fixture f; runtime_init(&f, false);
   struct loonggpu_winsys *ws = f.core.ws;
   if (limit == 16) ws->info.features &= ~DRM_LOONGGPU_FEATURE_LARGE_SYNC_INPUTS;
   observed_limit = limit; observed_max = 0; input_count = waits;
   assert(maps <= ARRAY_SIZE(map_handles)); active_maps = maps;
   memset(map_seen, 0, sizeof(map_seen));
   memset(seen, 0, sizeof(seen));
   node_count = 3; nodes[1].complete = true; /* 2 gates MAPs; 3 gates one app input. */
   struct drm_loonggpu_sync *inputs = calloc(waits, sizeof(*inputs)); assert(inputs);
   for (unsigned i = 0; i < waits; i++) {
      assert(!loonggpu_winsys_syncobj_create(ws, &inputs[i].handle));
      if (!i) first_input = inputs[i].handle;
      inputs[i].flags = DRM_LOONGGPU_SYNC_TIMELINE;
      inputs[i].point = (UINT64_C(1) << 48) + i + 1;
      model_set(inputs[i].handle, inputs[i].point, i == waits - 1 ? 3 : 1);
   }
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0); assert(bo);
   struct loonggpu_resource_view *views = calloc(maps, sizeof(*views)); assert(views);
   struct loonggpu_job **bindings = calloc(maps, sizeof(*bindings)); assert(bindings);
   bind_accepted_hook = combined_map;
   for (unsigned i = 0; i < maps; i++) {
      uint64_t va = loonggpu_winsys_va_alloc(ws, 16384); assert(va);
      views[i] = view(ws, va); views[i].access = LOONGGPU_RESOURCE_ACCESS_READ;
      assert(!loonggpu_winsys_bind_submit(ws, bo, 0, views[i], NULL, 0, NULL, 0, &bindings[i]));
      map_handles[i] = bindings[i]->done;
   }
   bind_accepted_hook = NULL;
   uint32_t output; assert(!loonggpu_winsys_syncobj_create(ws, &output));
   struct drm_loonggpu_sync signal = {.handle = output, .flags = DRM_LOONGGPU_SYNC_TIMELINE, .point = (UINT64_C(1) << 63) + 17};
   model_fail_exec = fail; exec_capture_hook = combined_capture;
   struct loonggpu_job *job = NULL;
   int ret = loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_EXPLICIT,
      NULL, 0, inputs, waits, &signal, 1, views, maps, &job);
   printf("combined limit=%u waits=%u maps=%u fail=%u ret=%d accepted=%u\n", limit, waits, maps, fail, ret, model_accepted);
   if (!fail) {
      assert(!ret && job);
      for (unsigned i = 0; i < waits; i++) assert(seen[i] == 1);
      for (unsigned i = 0; i < maps; i++) assert(map_seen[i] == 1);
      pthread_mutex_lock(&model_lock);
      unsigned out = model_lookup(output, signal.point); assert(out && !nodes[out].complete);
      nodes[3].complete = true; model_progress(); assert(!nodes[out].complete);
      nodes[2].complete = true; model_progress(); assert(nodes[out].complete);
      pthread_mutex_unlock(&model_lock);
      assert(!wait_retired_result(job, 2000000000));
      loonggpu_job_destroy(job);
   } else {
      assert(!job && ret == (fail == 1 ? -ENOMEM : -EIO));
      assert(model_accepted == fail - 1);
      assert(!!loonggpu_winsys_error(ws) == (fail != 1));
      pthread_mutex_lock(&model_lock);
      assert(!model_lookup(output, signal.point));
      nodes[2].complete = nodes[3].complete = true; model_progress();
      pthread_mutex_unlock(&model_lock);
   }
   for (unsigned i = 0; i < maps; i++) loonggpu_job_destroy(bindings[i]);
   for (unsigned i = 0; i < waits; i++) loonggpu_winsys_syncobj_destroy(ws, inputs[i].handle);
   loonggpu_winsys_syncobj_destroy(ws, output);
   loonggpu_winsys_bo_destroy(ws, bo);
   free(inputs); free(bindings); free(views); runtime_finish(&f); next_sync = 1000;
}

int main(int argc, char **argv)
{
   alarm(40); setbuf(stdout, NULL);
   if (argc == 2 && !strcmp(argv[1], "combined")) {
      combined(4096, 4095, 2, 0);
      return 0;
   }
   if (argc == 2) {
      assert(!strcmp(argv[1], "native-overflow"));
      run(4096, 4097, 4096, 0, false);
      return 0;
   }
   assert(argc == 1);
   run(16, 15, 0, 0, false); run(16, 16, 15, 0, false); run(16, 33, 17, 0, false);
   run(4096, 4095, 4094, 0, false); run(4096, 4096, 0, 0, false); run(4096, 4097, 4096, 0, false);
   run(16, 33, 0, 1, false); run(16, 33, 0, 2, false); run(16, 33, 0, 4, false);
   run(16, 33, 0, 0, true); run(4096, 4097, 2000, 0, true);
   combined(16, 15, 1, 0); combined(16, 16, 1, 0);
   combined(16, 1, 17, 0); combined(16, 16, 48, 0);
   combined(4096, 4094, 2, 0); combined(4096, 4095, 2, 0); combined(4096, 4096, 2, 0);
   combined(16, 16, 48, 1); combined(16, 16, 48, 2); combined(16, 16, 48, 5);
   assert(failure_cases == 3);
   puts("PASS: fan-in boundaries, exact high points, delayed input and partial admission failure_cases");
   return 0;
}
