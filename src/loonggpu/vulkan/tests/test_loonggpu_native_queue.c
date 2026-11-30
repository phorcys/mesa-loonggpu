/* SPDX-License-Identifier: MIT */
#include "runtime_sync_fixture.h"
#include "../loonggpu_wsi.c"

static VkResult submit2(struct runtime_fixture *f, unsigned queue,
                        VkSemaphore wait, uint64_t wait_value,
                        VkSemaphore signal, uint64_t signal_value,
                        VkCommandBuffer cmd, VkFence fence)
{
   VkSemaphoreSubmitInfo w = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = wait, .value = wait_value, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
   VkSemaphoreSubmitInfo s = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = signal, .value = signal_value, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
   VkCommandBufferSubmitInfo cb = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cmd};
   VkSubmitInfo2 info = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = wait != VK_NULL_HANDLE, .pWaitSemaphoreInfos = &w,
      .signalSemaphoreInfoCount = signal != VK_NULL_HANDLE, .pSignalSemaphoreInfos = &s,
      .commandBufferInfoCount = cmd != VK_NULL_HANDLE, .pCommandBufferInfos = &cb};
   return f->device->vk.dispatch_table.QueueSubmit2(loonggpu_queue_to_handle(&f->queues[queue]), 1, &info, fence);
}
static void release_completion(void)
{
   pthread_mutex_lock(&model_lock); hold_completion = false; model_progress(); pthread_mutex_unlock(&model_lock);
}
static void cpu_ordering(bool prior_queue)
{
   struct runtime_fixture f; runtime_init(&f, true);
   VkDevice dev = loonggpu_device_to_handle(f.device);
   VkSemaphore sem = runtime_sem(&f, true, 0);
   VkFence fence = runtime_fence(&f);
   VkCommandPool pool; VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
   assert(f.device->vk.dispatch_table.CreateCommandPool(dev, &pci, NULL, &pool) == VK_SUCCESS);
   VkCommandBuffer cmd; VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .commandBufferCount = 1};
   assert(f.device->vk.dispatch_table.AllocateCommandBuffers(dev, &ai, &cmd) == VK_SUCCESS);
   uint32_t pixels[4] = {0}, expected[4] = {0x12345678, 0xabcdef01, 19, 73};
   struct loonggpu_device_memory memory = {.map = pixels, .vk.size = sizeof(pixels),
      .bo = loonggpu_winsys_bo_create(f.core.ws, 16384, 0)};
   assert(memory.bo);
   struct loonggpu_buffer buffer = {.size = sizeof(pixels), .memory = &memory};
   vk_object_base_init(&f.device->vk, &buffer.base, VK_OBJECT_TYPE_BUFFER);
   VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   assert(loonggpu_BeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
   loonggpu_CmdUpdateBuffer(cmd, loonggpu_buffer_to_handle(&buffer), 0, sizeof(expected), expected);
   assert(loonggpu_EndCommandBuffer(cmd) == VK_SUCCESS);
   pthread_mutex_lock(&model_lock); hold_completion = true; pthread_mutex_unlock(&model_lock);
   uint64_t point = (UINT64_C(1) << 48) + 17;
   if (prior_queue) {
      assert(submit2(&f, 0, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, VK_NULL_HANDLE) == VK_SUCCESS);
      await_counter(&model_execs, 1);
   }
   unsigned before = complete_waits;
   assert(submit2(&f, 0, prior_queue ? VK_NULL_HANDLE : sem, point,
                  VK_NULL_HANDLE, 0, cmd, fence) == VK_SUCCESS);
   if (!prior_queue) {
      await_counter(&pending_waits, 1);
      /* The wait-before-signal submission has returned to this application thread. */
      assert(submit2(&f, 1, VK_NULL_HANDLE, 0, sem, point, VK_NULL_HANDLE, VK_NULL_HANDLE) == VK_SUCCESS);
   }
   await_counter(&complete_waits, before + 1);
   /* Mutex handshake with provider wait proves CPU access has not started. */
   pthread_mutex_lock(&model_lock);
   assert(!pixels[0] && !pixels[1] && model_execs == 1);
   pthread_mutex_unlock(&model_lock);
   release_completion();
   assert(loonggpu_WaitForFences(dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
   assert(!memcmp(pixels, expected, sizeof(pixels)));
   assert(!pthread_equal(last_exec_thread, pthread_self()));
   assert(loonggpu_DeviceWaitIdle(dev) == VK_SUCCESS);
   f.device->vk.dispatch_table.DestroyCommandPool(dev, pool, NULL);
   vk_object_base_finish(&buffer.base);
   loonggpu_winsys_bo_destroy(f.core.ws, memory.bo);
   loonggpu_DestroyFence(dev, fence, NULL); loonggpu_DestroySemaphore(dev, sem, NULL);
   runtime_finish(&f);
   printf("PASS runtime CPU ordering: %s\n", prior_queue ? "previous queue job" : "future point on other queue");
}
static void outputs_and_binary_reuse(void)
{
   struct runtime_fixture f; runtime_init(&f, true);
   VkDevice dev = loonggpu_device_to_handle(f.device);
   VkFence fence = runtime_fence(&f);
   VkSemaphoreSubmitInfo signals[40]; VkSemaphore sems[40];
   for (unsigned i = 0; i < 40; i++) {
      sems[i] = runtime_sem(&f, true, 0);
      signals[i] = (VkSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = sems[i], .value = (UINT64_C(1) << 48) + i + 1,
         .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
   }
   VkSubmitInfo2 info = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .signalSemaphoreInfoCount = 40, .pSignalSemaphoreInfos = signals};
   assert(f.device->vk.dispatch_table.QueueSubmit2(loonggpu_queue_to_handle(&f.queues[0]), 1, &info, fence) == VK_SUCCESS);
   assert(loonggpu_WaitForFences(dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
   for (unsigned i = 0; i < 40; i++) {
      uint64_t value = 0; assert(loonggpu_GetSemaphoreCounterValue(dev, sems[i], &value) == VK_SUCCESS);
      assert(value == signals[i].value);
   }
   assert(loonggpu_ResetFences(dev, 1, &fence) == VK_SUCCESS);
   info.signalSemaphoreInfoCount = 0; info.waitSemaphoreInfoCount = 40; info.pWaitSemaphoreInfos = signals;
   assert(f.device->vk.dispatch_table.QueueSubmit2(loonggpu_queue_to_handle(&f.queues[1]), 1, &info, fence) == VK_SUCCESS);
   assert(loonggpu_WaitForFences(dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
   VkSemaphore binary = runtime_sem(&f, false, 0);
   for (unsigned i = 0; i < 2; i++) {
      assert(loonggpu_ResetFences(dev, 1, &fence) == VK_SUCCESS);
      assert(submit2(&f, 0, VK_NULL_HANDLE, 0, binary, 0, VK_NULL_HANDLE, VK_NULL_HANDLE) == VK_SUCCESS);
      uint32_t old_handle = runtime_sem_handle(binary);
      assert(submit2(&f, 1, binary, 0, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, fence) == VK_SUCCESS);
      assert(runtime_sem_handle(binary) != old_handle);
      assert(loonggpu_WaitForFences(dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
      pthread_mutex_lock(&model_lock); assert(!model_lookup(runtime_sem_handle(binary), 0)); pthread_mutex_unlock(&model_lock);
   }
   /* Legacy QueueSubmit and zero-submit fence use the same runtime. */
   assert(loonggpu_ResetFences(dev, 1, &fence) == VK_SUCCESS);
   assert(loonggpu_QueueSubmit(loonggpu_queue_to_handle(&f.queues[0]), 0, NULL, fence) == VK_SUCCESS);
   assert(loonggpu_WaitForFences(dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(dev) == VK_SUCCESS);
   loonggpu_DestroySemaphore(dev, binary, NULL);
   for (unsigned i = 0; i < 40; i++) loonggpu_DestroySemaphore(dev, sems[i], NULL);
   loonggpu_DestroyFence(dev, fence, NULL); runtime_finish(&f);
   puts("PASS runtime: 40 signals/waits, exact high points, binary consume/reuse, zero-submit fence and idle");
}
static void queue_ordering(void)
{
   struct runtime_fixture f; runtime_init(&f, true);
   VkDevice dev = loonggpu_device_to_handle(f.device);
   VkSemaphore sem = runtime_sem(&f, true, 0); VkFence fence = runtime_fence(&f);
   pthread_mutex_lock(&model_lock);
   unsigned pending = ++node_count;
   model_set(runtime_sem_handle(sem), 42, pending);
   pthread_mutex_unlock(&model_lock);
   assert(submit2(&f, 0, sem, 42, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(submit2(&f, 0, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, fence) == VK_SUCCESS);
   await_counter(&model_accepted, 2);
   /* Both frames are published; only the first explicitly waits on sem. */
   assert(loonggpu_WaitForFences(dev, 1, &fence, true, 0) == VK_TIMEOUT);
   pthread_mutex_lock(&model_lock); nodes[pending].complete = true; model_progress(); pthread_mutex_unlock(&model_lock);
   assert(loonggpu_WaitForFences(dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
   loonggpu_DestroySemaphore(dev, sem, NULL); loonggpu_DestroyFence(dev, fence, NULL);
   runtime_finish(&f); puts("PASS runtime: later submit waits for previous pending queue job");
}
static void partial_failure(void)
{
   struct runtime_fixture f; runtime_init(&f, true);
   VkDevice dev = loonggpu_device_to_handle(f.device);
   VkFence fence = runtime_fence(&f); VkSemaphore sems[16]; VkSemaphoreSubmitInfo signals[16];
   for (unsigned i = 0; i < 16; i++) {
      sems[i] = runtime_sem(&f, true, 0);
      signals[i] = (VkSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = sems[i], .value = 1, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
   }
   model_fail_exec = 2;
   VkSubmitInfo2 info = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .signalSemaphoreInfoCount = 16, .pSignalSemaphoreInfos = signals};
   assert(f.device->vk.dispatch_table.QueueSubmit2(loonggpu_queue_to_handle(&f.queues[0]), 1, &info, fence) == VK_SUCCESS);
   assert(loonggpu_WaitForFences(dev, 1, &fence, true, UINT64_MAX) == VK_ERROR_DEVICE_LOST);
   assert(loonggpu_DeviceWaitIdle(dev) == VK_ERROR_DEVICE_LOST);
   pthread_mutex_lock(&model_lock);
   assert(f.queues[0].serial_point == 1);
   for (unsigned i = 0; i < 16; i++) assert((model_lookup(runtime_sem_handle(sems[i]), 1) != 0) == (i < 14));
   pthread_mutex_unlock(&model_lock);
   for (unsigned i = 0; i < 16; i++) loonggpu_DestroySemaphore(dev, sems[i], NULL);
   loonggpu_DestroyFence(dev, fence, NULL); runtime_finish(&f);
   puts("PASS runtime: partial signal failure wakes infinite host wait and preserves publication boundary");
}
static void lost_future_wait(void)
{
   struct runtime_fixture f; runtime_init(&f, true);
   VkDevice dev = loonggpu_device_to_handle(f.device); VkSemaphore sem = runtime_sem(&f, true, 0);
   assert(submit2(&f, 0, sem, 42, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, VK_NULL_HANDLE) == VK_SUCCESS);
   await_counter(&pending_waits, 1);
   assert(vk_device_set_lost(&f.device->vk, "fixture device loss") == VK_ERROR_DEVICE_LOST);
   struct loonggpu_swapchain chains[2] = {{0}};
   VkSwapchainKHR handles[2];
   uint32_t indices[2] = {0, 0};
   VkResult results[2] = {VK_SUCCESS, VK_SUCCESS};
   for (unsigned i = 0; i < 2; i++) {
      chains[i].image_count = 1;
      vk_object_base_init(&f.device->vk, &chains[i].base, VK_OBJECT_TYPE_SWAPCHAIN_KHR);
      handles[i] = loonggpu_swapchain_to_handle(&chains[i]);
   }
   VkPresentInfoKHR present = {
      .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
      .swapchainCount = 2, .pSwapchains = handles,
      .pImageIndices = indices, .pResults = results,
   };
   assert(loonggpu_QueuePresentKHR(loonggpu_queue_to_handle(&f.queues[0]), &present)
          == VK_ERROR_DEVICE_LOST);
   for (unsigned i = 0; i < 2; i++) {
      assert(results[i] == VK_ERROR_DEVICE_LOST);
      vk_object_base_finish(&chains[i].base);
   }
   for (unsigned i = 0; i < 2; i++) {
      vk_queue_finish(&f.queues[i].vk);
      loonggpu_job_destroy(f.queues[i].last_submit);
   }
   /* finish joined the future-publication worker before destroying its payload. */
   loonggpu_DestroySemaphore(dev, sem, NULL);
   loonggpu_vk_device_wait_all(&f.core); assert(!f.core.submissions);
   for (unsigned i = 0; i < 2; i++) loonggpu_winsys_syncobj_destroy(f.core.ws, f.queues[i].serial);
   exec_capture_hook = NULL; exec_accepted_hook = NULL;
   loonggpu_winsys_destroy(f.core.ws); pthread_mutex_destroy(&f.core.submit_lock);
   vk_device_finish(&f.device->vk); free(f.device);
   vk_physical_device_finish(&f.physical.vk); vk_instance_finish(&f.instance.vk);
   for (unsigned i = 1001; i <= next_sync; i++) assert(!syncs[i].alive);
   puts("PASS runtime: unresolved future point is interrupted by device loss and worker joins");
}
static void headless_sync(void)
{
   struct runtime_fixture f; runtime_init(&f, true);
   VkDevice dev = loonggpu_device_to_handle(f.device);
   VkSemaphore sem = runtime_sem(&f, false, 0); VkFence fence = runtime_fence(&f);
   struct loonggpu_swapchain swapchain = {.image_count = 3};
   vk_object_base_init(&f.device->vk, &swapchain.base, VK_OBJECT_TYPE_SWAPCHAIN_KHR);
   uint32_t index = 99;
   assert(loonggpu_AcquireNextImageKHR(dev, loonggpu_swapchain_to_handle(&swapchain), 0, sem, fence, &index) == VK_SUCCESS);
   assert(index == 0 && loonggpu_GetFenceStatus(dev, fence) == VK_SUCCESS);
   VkPresentInfoKHR present = {.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, .waitSemaphoreCount = 1, .pWaitSemaphores = &sem};
   assert(loonggpu_QueuePresentKHR(loonggpu_queue_to_handle(&f.queues[0]), &present) == VK_SUCCESS);
   pthread_mutex_lock(&model_lock); assert(!model_lookup(runtime_sem_handle(sem), 0)); pthread_mutex_unlock(&model_lock);
   struct loonggpu_display output = {0};
   struct loonggpu_surface display = {.display = &output};
   uint32_t fb = 1;
   struct loonggpu_swapchain stale = {
      .surface = &display, .image_count = 1, .fb_ids = &fb,
   };
   vk_object_base_init(&f.device->vk, &stale.base, VK_OBJECT_TYPE_SWAPCHAIN_KHR);
   VkSwapchainKHR handles[] = {loonggpu_swapchain_to_handle(&stale),
                               loonggpu_swapchain_to_handle(&swapchain)};
   present.swapchainCount = 2;
   present.pSwapchains = handles;
   for (unsigned i = 0; i < 2; i++) {
      VkResult results[] = {VK_ERROR_UNKNOWN, VK_ERROR_UNKNOWN};
      present.pResults = results;
      assert(loonggpu_AcquireNextImageKHR(dev, loonggpu_swapchain_to_handle(&swapchain),
                                         0, sem, VK_NULL_HANDLE, &index) == VK_SUCCESS);
      const uint32_t acquired[] = {i ? index : 0, i ? 0 : index};
      present.pImageIndices = acquired;
      assert(loonggpu_QueuePresentKHR(loonggpu_queue_to_handle(&f.queues[0]), &present)
             == VK_ERROR_OUT_OF_DATE_KHR);
      assert(results[i] == VK_ERROR_OUT_OF_DATE_KHR && results[1 - i] == VK_SUCCESS);
      pthread_mutex_lock(&model_lock);
      assert(!model_lookup(runtime_sem_handle(sem), 0));
      pthread_mutex_unlock(&model_lock);
      handles[0] = loonggpu_swapchain_to_handle(&swapchain);
      handles[1] = loonggpu_swapchain_to_handle(&stale);
   }
   vk_object_base_finish(&stale.base);
   vk_object_base_finish(&swapchain.base);
   loonggpu_DestroySemaphore(dev, sem, NULL); loonggpu_DestroyFence(dev, fence, NULL);
   runtime_finish(&f); puts("PASS headless WSI: runtime acquire signal and present binary consumption");
}

static void display_image_completion(void)
{
   struct runtime_fixture f; runtime_init(&f, true);
   VkDevice dev = loonggpu_device_to_handle(f.device);
   VkFence fence = VK_NULL_HANDLE;
   VkFenceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   assert(loonggpu_CreateFence(dev, &ci, NULL, &fence) == VK_SUCCESS);

   struct loonggpu_image image = {.present_fence = fence,
      .present_fence_active = true};
   struct loonggpu_image *images[] = {&image};
   uint32_t fb = 1;
   struct loonggpu_swapchain swapchain = {
      .image_count = 1, .images = images, .fb_ids = &fb,
   };
   vk_object_base_init(&f.device->vk, &swapchain.base,
                       VK_OBJECT_TYPE_SWAPCHAIN_KHR);

   uint32_t index = 99;
   assert(loonggpu_AcquireNextImageKHR(dev,
                                       loonggpu_swapchain_to_handle(&swapchain),
                                       0, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                       &index) == VK_NOT_READY);

   assert(submit2(&f, 0, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, 0,
                  VK_NULL_HANDLE, fence) == VK_SUCCESS);
   assert(loonggpu_WaitForFences(dev, 1, &fence, VK_TRUE,
                                 3000000000ull) == VK_SUCCESS);
   assert(loonggpu_AcquireNextImageKHR(dev,
                                       loonggpu_swapchain_to_handle(&swapchain),
                                       0, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                       &index) == VK_SUCCESS);
   assert(index == 0 && !image.present_fence_active);

   vk_object_base_finish(&swapchain.base);
   loonggpu_DestroyFence(dev, fence, NULL);
   runtime_finish(&f);
   puts("PASS display WSI: per-image completion timeout and acquire reset");
}

static void vkcore_explicit_resource_order(void)
{
   struct runtime_fixture f; runtime_init(&f, true);
   struct loonggpu_winsys *ws = f.core.ws;
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws,32768,0);
   uint64_t a = bind_bo(ws,bo,0), b = bind_bo(ws,bo,16384);
   struct loonggpu_resource_view va = view(ws,a), vb = view(ws,b);
   va.access = vb.access = LOONGGPU_RESOURCE_ACCESS_WRITE;
   uint32_t input;
   assert(!loonggpu_winsys_syncobj_create(ws,&input));
   pthread_mutex_lock(&model_lock);
   unsigned external = ++node_count;
   model_set(input,0,external);
   model_published(input,true);
   pthread_mutex_unlock(&model_lock);
   struct drm_loonggpu_sync in = {.handle=input};
   assert(loonggpu_vk_submit_tracked(&f.core,1,NULL,0,&in,1,NULL,0,&va,1) == VK_SUCCESS);
   struct loonggpu_job *first = f.core.submissions->managed_job;
   assert(loonggpu_vk_submit_tracked(&f.core,2,NULL,0,NULL,0,NULL,0,&vb,1) == VK_SUCCESS);
   struct loonggpu_job *second = f.core.submissions->managed_job;
   /* Actual vkcore selects EXPLICIT; the DRM graph executes B before F. */
   assert(!wait_result(second,2000000000));
   assert(wait_result(first,0) == -ETIME);
   pthread_mutex_lock(&model_lock);
   assert(!nodes[external].complete);
   nodes[external].complete = true; model_progress();
   pthread_mutex_unlock(&model_lock);
   assert(!wait_result(first,2000000000));
   loonggpu_winsys_va_free_token(ws,a,1,va.token);
   loonggpu_winsys_va_free_token(ws,b,1,vb.token);
   loonggpu_winsys_bo_destroy(ws,bo);
   loonggpu_winsys_syncobj_destroy(ws,input);
   runtime_finish(&f);
   puts("PASS vkcore: explicit submission breaks disjoint-BO external-input cycle");
}

static void headless_present_nonblocking(void)
{
   struct runtime_fixture f; runtime_init(&f, true);
   VkDevice dev = loonggpu_device_to_handle(f.device);
   VkSemaphore sem = runtime_sem(&f, false, 0);
   struct loonggpu_swapchain swapchain = {.image_count = 3};
   vk_object_base_init(&f.device->vk, &swapchain.base, VK_OBJECT_TYPE_SWAPCHAIN_KHR);
   /* Produce the dependency first, but hold its completion: the semaphore is
    * not signaled yet, so a present that idled the queue would block here. */
   VkSemaphoreSubmitInfo signal = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = sem, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
   VkSubmitInfo2 produce = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .signalSemaphoreInfoCount = 1, .pSignalSemaphoreInfos = &signal};
   pthread_mutex_lock(&model_lock); hold_completion = true; pthread_mutex_unlock(&model_lock);
   assert(f.device->vk.dispatch_table.QueueSubmit2(loonggpu_queue_to_handle(&f.queues[0]),
                                                    1, &produce, VK_NULL_HANDLE) == VK_SUCCESS);
   await_counter(&model_accepted, 1);
   VkPresentInfoKHR present = {.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
      .waitSemaphoreCount = 1, .pWaitSemaphores = &sem};
   assert(loonggpu_QueuePresentKHR(loonggpu_queue_to_handle(&f.queues[0]), &present) == VK_SUCCESS);
   /* Release the producer; the queue, not the presenting thread, owns the wait. */
   pthread_mutex_lock(&model_lock);
   hold_completion = false; model_progress();
   pthread_mutex_unlock(&model_lock);
   assert(loonggpu_DeviceWaitIdle(dev) == VK_SUCCESS);
   pthread_mutex_lock(&model_lock);
   assert(!model_lookup(runtime_sem_handle(sem), 0));
   pthread_mutex_unlock(&model_lock);
   vk_object_base_finish(&swapchain.base);
   loonggpu_DestroySemaphore(dev, sem, NULL);
   runtime_finish(&f);
   puts("PASS headless WSI: present returns without idling the queue, wait is consumed in queue order");
}

static void vkcore_submit_errno_mapping(void)
{
   /* One-shot admission failure per case.  A retryable code is retried and the
    * submission then succeeds; a terminal code keeps its exact class.  A single
    * -ETIMEDOUT is an operation outcome, not device loss. */
   static const struct {
      int error; VkResult expect; bool lost; bool retried;
   } cases[] = {
      {-ENOMEM, VK_ERROR_OUT_OF_HOST_MEMORY, false, false},
      {-ENOSPC, VK_ERROR_OUT_OF_DEVICE_MEMORY, false, false},
      {-EIO, VK_ERROR_DEVICE_LOST, true, false},
      {-ENODEV, VK_ERROR_DEVICE_LOST, true, false},
      {-ETIMEDOUT, VK_ERROR_UNKNOWN, false, false},
      {-EINVAL, VK_ERROR_UNKNOWN, false, false},
      {-EAGAIN, VK_SUCCESS, false, true},
      {-ESTALE, VK_SUCCESS, false, true},
   };
   for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
      struct runtime_fixture f; runtime_init(&f, true);
      struct loonggpu_winsys *ws = f.core.ws;
      struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
      uint64_t va = bind_bo(ws, bo, 0);
      struct loonggpu_resource_view rv = view(ws, va);
      exec_admission_sequence_count = exec_admission_next = 0;
      if (cases[i].retried) {
         /* Drive the bounded retry path directly: one retry code, then a real
          * admission.  The one-shot model hook would keep failing every call. */
         model_fail_exec = 0;
         exec_admission_sequence[0] = cases[i].error;
         exec_admission_sequence[1] = 0;
         exec_admission_sequence_count = 2;
      } else {
         model_fail_exec = 1;
      }
      model_fail_exec_error = cases[i].error;
      VkResult result = loonggpu_vk_submit_tracked(&f.core, 1, NULL, 0, NULL, 0, NULL, 0, &rv, 1);
      model_fail_exec_error = -ENOMEM;
      printf("submit errno %d -> result %d expected %d lost %u retried %u\n",
             cases[i].error, result, cases[i].expect,
             (unsigned)!!loonggpu_winsys_error(ws), (unsigned)cases[i].retried);
      assert(result == cases[i].expect);
      assert(!!loonggpu_winsys_error(ws) == cases[i].lost);
      if (cases[i].retried) {
         /* The retry produced a real submission and no sticky state. */
         assert(f.core.submissions && model_execs == 2);
         struct loonggpu_job *job = f.core.submissions->managed_job;
         /* model_accept already completed the successful retry. */
         assert(!wait_retired_result(job, 2000000000));
         loonggpu_vk_device_reap(&f.core);
      } else {
         assert(!f.core.submissions);
      }
      loonggpu_winsys_va_free_token(ws, va, 1, rv.token);
      loonggpu_winsys_bo_destroy(ws, bo);
      runtime_finish(&f);
   }
   /* A published -ETIMEDOUT is an operation error: the same producer still
    * admits a new BO, so the VM/device did not become lost. */
   {
      struct runtime_fixture f; runtime_init(&f, true);
      gem_mmap_hook = cpu_map;
      struct loonggpu_winsys *ws = f.core.ws;
      struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
      uint64_t va = bind_bo(ws, bo, 0);
      struct loonggpu_resource_view rv = view(ws, va);
      pthread_mutex_lock(&model_lock);
      hold_completion = true;
      pthread_mutex_unlock(&model_lock);
      assert(!loonggpu_vk_submit_tracked(&f.core, 1, NULL, 0, NULL, 0, NULL, 0, &rv, 1));
      struct loonggpu_job *job = f.core.submissions->managed_job;
      signal_job(job->done, -ETIMEDOUT, 0);
      assert(wait_result(job, 2000000000) == -ETIMEDOUT);
      assert(!loonggpu_winsys_error(ws));
      loonggpu_vk_device_reap(&f.core);
      struct loonggpu_vk_bo *fresh = NULL;
      assert(loonggpu_vk_bo_create(&f.core, 16384, 0, &fresh) == VK_SUCCESS && fresh);
      uint32_t fresh_done = next_sync;
      loonggpu_vk_bo_destroy(&f.core, fresh);
      signal_job(fresh_done, 1, 0);
      await_destroy(fresh_done);
      loonggpu_winsys_va_free_token(ws, va, 1, rv.token);
      loonggpu_winsys_bo_destroy(ws, bo);
      runtime_finish(&f);
   }
   /* VM retired: a stable VM error, never device loss (no sticky state). */
   {
      struct runtime_fixture f; runtime_init(&f, true);
      struct loonggpu_winsys *ws = f.core.ws;
      struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
      uint64_t va = bind_bo(ws, bo, 0);
      struct loonggpu_resource_view rv = view(ws, va);
      model_fail_exec = 1;
      model_fail_exec_error = -EIO;
      vm_query_state = DRM_LOONGGPU_VM_STATE_DEAD;
      vm_query_reason = 2;
      vm_query_last_error = -EIO;
      VkResult result = loonggpu_vk_submit_tracked(&f.core, 1, NULL, 0, NULL, 0, NULL, 0, &rv, 1);
      assert(result == VK_ERROR_UNKNOWN && !loonggpu_winsys_error(ws));
      assert(!f.core.submissions);
      model_fail_exec_error = -ENOMEM;
      loonggpu_winsys_va_free_token(ws, va, 1, rv.token);
      loonggpu_winsys_bo_destroy(ws, bo);
      runtime_finish(&f);
   }
   puts("PASS vkcore submit: bounded retry, host OOM, device space, VM-dead and loss stay distinct");
}

static void failed_fence_payload(void)
{
   struct runtime_fixture f;
   runtime_init(&f, true);
   VkDevice dev = loonggpu_device_to_handle(f.device);
   VkFence fences[] = {runtime_fence(&f), runtime_fence(&f)};
   pthread_mutex_lock(&model_lock);
   unsigned failed = ++node_count;
   nodes[failed].error = -ETIMEDOUT;
   nodes[failed].complete = true;
   model_set(vk_sync_as_drm_syncobj(vk_fence_get_active_sync(
                vk_fence_from_handle(fences[0])))->syncobj, 0, failed);
   pthread_mutex_unlock(&model_lock);
   assert(loonggpu_GetFenceStatus(dev, fences[0]) == VK_ERROR_UNKNOWN);
   assert(loonggpu_WaitForFences(dev, 1, fences, true, 0) == VK_ERROR_UNKNOWN);
   assert(loonggpu_WaitForFences(dev, 2, fences, false, 0) == VK_ERROR_UNKNOWN);
   assert(loonggpu_GetFenceStatus(dev, fences[1]) == VK_NOT_READY);
   assert(submit2(&f, 0, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, 0,
                  VK_NULL_HANDLE, fences[1]) == VK_SUCCESS);
   assert(loonggpu_WaitForFences(dev, 1, fences + 1, true, 3000000000ull) == VK_SUCCESS);
   assert(loonggpu_WaitForFences(dev, 2, fences, false, 0) == VK_SUCCESS);
   assert(loonggpu_WaitForFences(dev, 2, fences, true, 0) == VK_ERROR_UNKNOWN);
   assert(!loonggpu_device_is_lost(f.device));
   for (unsigned i = 0; i < 2; i++)
      loonggpu_DestroyFence(dev, fences[i], NULL);
   runtime_finish(&f);
}

static void queue_idle_failed_tail(void)
{
   struct runtime_fixture f;
   runtime_init(&f, true);
   VkQueue queue = loonggpu_queue_to_handle(&f.queues[0]);
   VkQueue peer = loonggpu_queue_to_handle(&f.queues[1]);
   pthread_mutex_lock(&model_lock);
   hold_completion = true;
   pthread_mutex_unlock(&model_lock);
   /* Submit one empty batch with a fence to force a real queue join. */
   VkFence fence = runtime_fence(&f);
   assert(submit2(&f, 0, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, 0,
                  VK_NULL_HANDLE, fence) == VK_SUCCESS);
   assert(vk_queue_drain(&f.queues[0].vk) == VK_SUCCESS);
   signal_job(f.queues[0].last_submit->done, -ETIMEDOUT, 0);
   unsigned submitted = model_accepted;
   assert(loonggpu_QueueWaitIdle(queue) == VK_ERROR_UNKNOWN);
   assert(loonggpu_QueueWaitIdle(peer) == VK_SUCCESS);
   assert(model_accepted == submitted && !loonggpu_device_is_lost(f.device));
   loonggpu_DestroyFence(loonggpu_device_to_handle(f.device), fence, NULL);
   runtime_finish(&f);
}

int main(void)
{
   alarm(40); setbuf(stdout, NULL);
   cpu_ordering(false); cpu_ordering(true); outputs_and_binary_reuse();
   queue_ordering(); partial_failure(); lost_future_wait(); headless_sync();
   display_image_completion(); vkcore_explicit_resource_order();
   headless_present_nonblocking();
   failed_fence_payload();
   queue_idle_failed_tail();
   vkcore_submit_errno_mapping();
   return 0;
}
