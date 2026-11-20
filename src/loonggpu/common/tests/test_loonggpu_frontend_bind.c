/* SPDX-License-Identifier: MIT */
/* Actual vkcore BO producer and winsys service; DRM/CPU mmap edges modeled. */
#define LOONGGPU_TEST_WITH_HAZARD
int submit_fixture_main(void);
#include "test_loonggpu_submit.c"
#ifdef LOONGGPU_TEST_BO_CALLOC
#define calloc LOONGGPU_TEST_BO_CALLOC
#endif
#include "../../vkcore/loonggpu_vk_bo.c"
#ifdef LOONGGPU_TEST_BO_CALLOC
#undef calloc
#endif

static int cpu_map(uint64_t size, int prot, void **map)
{
   *map = mmap(NULL, size, prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
   return *map == MAP_FAILED ? -errno : 0;
}

static void await_error(struct loonggpu_winsys *ws, int error)
{
   struct timespec deadline;
   assert(!clock_gettime(CLOCK_MONOTONIC, &deadline));
   deadline.tv_sec += 2;
   pthread_mutex_lock(&ws->lock);
   while (!ws->error)
      assert(!pthread_cond_timedwait(&ws->changed, &ws->lock, &deadline));
   assert(ws->error == error);
   pthread_mutex_unlock(&ws->lock);
}

static void frontend_pipeline(bool exec, bool early_complete)
{
   struct loonggpu_vk_device dev = {.ws = make_submit_ws()};
   struct loonggpu_winsys *ws = dev.ws;
   struct loonggpu_vk_bo *bo = NULL;
   gem_mmap_hook = cpu_map;
   inline_complete = early_complete;
   assert(loonggpu_vk_bo_create(&dev, 16384, 0, &bo) == VK_SUCCESS);
   uint32_t done = next_sync;
   uint64_t va = bo->va;
   struct loonggpu_resource_view key = view(ws, va);
   assert(bo->map && !waits);
   /* CPU initialization is independent of GPU page-table installation. */
   memset(bo->map, 0xa7, 16384);
   for (unsigned i = 0; i < 16384; i++)
      assert(((uint8_t *)bo->map)[i] == 0xa7);
   struct loonggpu_job *job = NULL;
   if (!early_complete) {
      pthread_mutex_lock(&ws->lock);
      assert(ws->resources && ws->resources->completion->handle == done);
      assert(bo->bo->resource_references == 1);
      pthread_mutex_unlock(&ws->lock);
      assert(!syncs[done].payload && syncs[done].alive);
   }
   if (exec) {
      inline_complete = false;
      struct drm_loonggpu_exec_ib ib = {.addr = va, .size_dw = 8};
      assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1, NULL, 0, NULL, 0,
                                     &key, 1, &job));
      if (!early_complete)
         assert(exec_input_count == 1 && captured_exec_inputs[0].handle == done);
      assert(wait_result(job, 0) == -ETIME);
   }
   struct loonggpu_bo *canonical = bo->bo;
   void *cpu = bo->map;
   loonggpu_vk_bo_destroy(&dev, bo);
   if (!early_complete || exec) {
      /* Common owners still retain this BO, including its CPU mapping. */
      assert(canonical->map == cpu);
      for (unsigned i = 0; i < 16384; i++)
         assert(((uint8_t *)cpu)[i] == 0xa7);
   }
   if (!early_complete) {
      assert(!closes && !unmaps);
      assert(loonggpu_winsys_va_alloc(ws, 16384) != va);
      signal_job(done, 1, 0);
   }
   await_destroy(done);
   if (exec) {
      assert(!closes && !unmaps);
      signal_job(job->done, 1, 0);
      assert(!wait_retired_result(job, 2000000000));
      loonggpu_job_destroy(job);
   }
   drain_idle_retirement(ws);
   assert(closes == 1 && unmaps == 1 && !ws->resources && !ws->error);
   assert(loonggpu_winsys_va_alloc(ws, 16384) == va);
   loonggpu_winsys_destroy(ws);
}

static void frontend_errors(void)
{
   for (unsigned mode = 0; mode < 6; mode++) {
      struct loonggpu_vk_device dev = {.ws = make_submit_ws()};
      struct loonggpu_winsys *ws = dev.ws;
      struct loonggpu_vk_bo *bo = NULL;
      gem_mmap_hook = mode == 1 ? NULL : cpu_map;
      if (mode == 0) bind_error = -ENOMEM;
      VkResult ret = loonggpu_vk_bo_create(&dev, 16384, 0, &bo);
      uint32_t done = next_sync;
      if (mode < 2) {
         assert(ret == (mode ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_ERROR_OUT_OF_DEVICE_MEMORY) && !bo);
         if (!mode) {
            assert(closes == 1 && !unmaps && !ws->resources && !ws->error);
            assert(!syncs[done].alive);
         } else {
            /* CPU mmap rejection after accepted MAP must defer its cleanup. */
            assert(!closes && !unmaps && ws->resources);
            signal_job(done, 1, 0);
            await_destroy(done);
            assert(closes == 1 && unmaps == 1 && !ws->resources);
         }
      } else {
         assert(ret == VK_SUCCESS);
         struct loonggpu_bo *canonical = bo->bo;
         void *cpu = bo->map;
         loonggpu_vk_bo_destroy(&dev, bo);
         assert(!closes && !unmaps && ws->resources);
         assert(canonical->map == cpu);
         if (mode < 5) {
            int error = mode == 2 ? -ENOENT : mode == 3 ? -ETIME : -EIO;
            if (mode == 4) {
               /* The completion inspection itself failed: this service can
                * never observe that fence, so the sticky state is device-level. */
               signal_job(done, 0, error);
               await_error(ws, error);
               struct loonggpu_vk_bo *rejected = NULL;
               assert(loonggpu_vk_bo_create(&dev, 16384, 0, &rejected) == VK_ERROR_DEVICE_LOST);
               assert(!rejected && !unmaps && ws->resources && syncs[done].alive);
            } else {
               /* Published operation error: the exact status stays in the job,
                * no device loss is published, and the BO producer still admits
                * new work on this winsys. */
               uint32_t fresh_done = next_sync + 1;
               signal_job(done, error, 0);
               await_completion_observed(ws, done);
               assert(!loonggpu_winsys_error(ws));
               struct loonggpu_vk_bo *fresh = NULL;
               assert(loonggpu_vk_bo_create(&dev, 16384, 0, &fresh) == VK_SUCCESS && fresh);
               loonggpu_vk_bo_destroy(&dev, fresh);
               signal_job(fresh_done, 1, 0);
               await_destroy(fresh_done);
            }
         }
         assert(canonical->map == cpu);
         /* Pending close and failed observation keep resources until VM/file
          * teardown. Neither an error nor dropping the caller implies idle. */
      }
      loonggpu_winsys_destroy(ws);
      assert(!syncs[done].alive);
   }
}

static void vm_failure_vk_mapping(void)
{
   static const int32_t reasons[] = {
      DRM_LOONGGPU_VM_DEAD_NONE,
      DRM_LOONGGPU_VM_DEAD_FAULT,
      DRM_LOONGGPU_VM_DEAD_ROLLBACK,
      DRM_LOONGGPU_VM_DEAD_RETIREMENT,
      DRM_LOONGGPU_VM_DEAD_SHUTDOWN,
      DRM_LOONGGPU_VM_DEAD_EXPLICIT,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(reasons); i++) {
      struct loonggpu_vk_device dev = {.ws = make_ws()};
      struct loonggpu_vm_failure failure;

      vm_query_state = DRM_LOONGGPU_VM_STATE_DEAD;
      vm_query_reason = reasons[i];
      vm_query_last_error = -EIO;
      vm_query_last_op_id = 0x100 + i;
      assert(loonggpu_vk_memory_result(&dev, -ENOENT,
                                       VK_ERROR_OUT_OF_HOST_MEMORY) ==
             VK_ERROR_UNKNOWN);
      assert(loonggpu_winsys_vm_failure(dev.ws, &failure));
      assert(loonggpu_vk_vm_failure_result(&failure) == VK_ERROR_UNKNOWN);
      assert(!loonggpu_winsys_error(dev.ws));
      loonggpu_winsys_destroy(dev.ws);
   }

   puts("PASS: every VM dead reason maps to non-sticky VK_ERROR_UNKNOWN");
}

#ifdef LOONGGPU_TEST_WITH_ICD_BIND
int frontend_bind_fixture_main(void);
int frontend_bind_fixture_main(void)
#else
int main(void)
#endif
{
   alarm(30);
   unsetenv("LOONGVK_VA_OFFSET");
   frontend_pipeline(false, false);
   frontend_pipeline(true, false);
   frontend_pipeline(false, true);
   frontend_pipeline(true, true);
   frontend_errors();
   vm_failure_vk_mapping();
   for (uint32_t i = 1001; i <= next_sync; i++)
      assert(!syncs[i].alive);
   puts("PASS: 10 actual vkcore async MAP/CPU-init/EXEC/owner-release/error/close scenarios");
   return 0;
}
