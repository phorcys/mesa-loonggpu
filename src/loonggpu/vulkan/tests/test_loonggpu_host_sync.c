/* SPDX-License-Identifier: MIT */
/* Actual Mesa DRM sync type/runtime objects and ICD error-observation wrappers. */
#include "runtime_sync_fixture.h"

struct host_waiter { VkDevice dev; VkSemaphore sem; uint64_t value; VkResult result; };
static void *wait_thread(void *arg)
{
   struct host_waiter *w = arg;
   VkSemaphoreWaitInfo info = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
      .semaphoreCount = 1, .pSemaphores = &w->sem, .pValues = &w->value};
   w->result = loonggpu_WaitSemaphores(w->dev, &info, UINT64_MAX);
   return NULL;
}
static int join_waiter(pthread_t thread)
{
   struct timespec deadline; assert(!clock_gettime(CLOCK_REALTIME, &deadline));
   deadline.tv_sec += 3;
   return pthread_timedjoin_np(thread, NULL, &deadline);
}
static unsigned live_syncs(void)
{
   unsigned count = 0;
   pthread_mutex_lock(&sync_lock);
   for (unsigned i = 1001; i <= next_sync; i++) count += syncs[i].alive;
   pthread_mutex_unlock(&sync_lock); return count;
}
static void host_sync(void)
{
   struct runtime_fixture f; runtime_init(&f, false);
   VkDevice dev = loonggpu_device_to_handle(f.device);
   VkSemaphore sems[2] = {runtime_sem(&f, true, 0), runtime_sem(&f, true, 9)};
   uint64_t values[2] = {1, 9};
   VkSemaphoreWaitInfo info = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
      .flags = VK_SEMAPHORE_WAIT_ANY_BIT, .semaphoreCount = 2, .pSemaphores = sems, .pValues = values};
   assert(loonggpu_WaitSemaphores(dev, &info, 0) == VK_SUCCESS);
   info.flags = 0;
   uint64_t start = os_time_get_nano();
   assert(loonggpu_WaitSemaphores(dev, &info, 10000000) == VK_TIMEOUT);
   assert(os_time_get_nano() - start < UINT64_C(500000000));
   values[0] = 0;
   assert(loonggpu_WaitSemaphores(dev, &info, 0) == VK_SUCCESS);
   struct host_waiter w[2] = {{dev, sems[0], 17, VK_NOT_READY}, {dev, sems[0], 18, VK_NOT_READY}};
   pthread_t threads[2]; unsigned before = complete_waits;
   for (unsigned i = 0; i < 2; i++) assert(!pthread_create(&threads[i], NULL, wait_thread, &w[i]));
   await_counter(&complete_waits, before + 2);
   VkSemaphoreSignalInfo signal = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, .semaphore = sems[0], .value = 17};
   assert(loonggpu_SignalSemaphore(dev, &signal) == VK_SUCCESS);
   assert(!join_waiter(threads[0]) && w[0].result == VK_SUCCESS);
   uint64_t value = 0;
   assert(loonggpu_GetSemaphoreCounterValue(dev, sems[0], &value) == VK_SUCCESS && value == 17);
   signal.value = (UINT64_C(1) << 48) + 3;
   assert(loonggpu_SignalSemaphore(dev, &signal) == VK_SUCCESS);
   assert(!join_waiter(threads[1]) && w[1].result == VK_SUCCESS);
   assert(loonggpu_GetSemaphoreCounterValue(dev, sems[0], &value) == VK_SUCCESS && value == signal.value);
   value = 91; provider_query_error = EIO;
   assert(loonggpu_GetSemaphoreCounterValue(dev, sems[0], &value) != VK_SUCCESS && value == 91);
   provider_query_error = 0;
   VkFence fence = runtime_fence(&f);
   assert(loonggpu_GetFenceStatus(dev, fence) == VK_NOT_READY);
   struct vk_sync *sync = vk_fence_get_active_sync(vk_fence_from_handle(fence));
   assert(vk_sync_signal(&f.device->vk, sync, 0) == VK_SUCCESS);
   assert(loonggpu_WaitForFences(dev, 1, &fence, true, 0) == VK_SUCCESS);
   provider_reset_error = EIO;
   assert(loonggpu_ResetFences(dev, 1, &fence) != VK_SUCCESS);
   provider_reset_error = 0;
   assert(loonggpu_ResetFences(dev, 1, &fence) == VK_SUCCESS);
   assert(loonggpu_GetFenceStatus(dev, fence) == VK_NOT_READY);
   unsigned live = live_syncs();
   VkSemaphoreTypeCreateInfo type = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE, .initialValue = 2};
   VkSemaphoreCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &type};
   VkSemaphore failed;
   provider_signal_error = EIO;
   assert(loonggpu_CreateSemaphore(dev, &ci, NULL, &failed) != VK_SUCCESS);
   assert(live_syncs() == live);
   provider_signal_error = 0; provider_create_error = ENOMEM;
   assert(loonggpu_CreateSemaphore(dev, &ci, NULL, &failed) == VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(live_syncs() == live); provider_create_error = 0;
   loonggpu_DestroyFence(dev, fence, NULL);
   for (unsigned i = 0; i < 2; i++) loonggpu_DestroySemaphore(dev, sems[i], NULL);
   runtime_finish(&f);
   puts("PASS runtime host sync: ANY/ALL, zero/deadline, concurrent future values, query preservation, fence reset and initial-signal failure cleanup");
}
static void lost_wait(bool common)
{
   struct runtime_fixture f; runtime_init(&f, false);
   VkDevice dev = loonggpu_device_to_handle(f.device); VkSemaphore sem = runtime_sem(&f, true, 0);
   struct host_waiter w = {dev, sem, 42, VK_NOT_READY}; pthread_t thread;
   unsigned before = complete_waits;
   assert(!pthread_create(&thread, NULL, wait_thread, &w));
   await_counter(&complete_waits, before + 1);
   if (common) loonggpu_winsys_set_error(f.core.ws, -EIO);
   else assert(vk_device_set_lost(&f.device->vk, "fixture loss") == VK_ERROR_DEVICE_LOST);
   assert(!join_waiter(thread) && w.result == VK_ERROR_DEVICE_LOST);
   uint64_t value = 91;
   assert(loonggpu_GetSemaphoreCounterValue(dev, sem, &value) == VK_ERROR_DEVICE_LOST && value == 91);
   loonggpu_DestroySemaphore(dev, sem, NULL); runtime_finish(&f);
   printf("PASS infinite host wait interrupted by %s loss\n", common ? "common winsys" : "runtime");
}
int main(void)
{
   alarm(30); setbuf(stdout, NULL);
   host_sync(); lost_wait(false); lost_wait(true); return 0;
}
