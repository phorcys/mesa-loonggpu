/* SPDX-License-Identifier: MIT */
/* Production CPU leases, memory and submit worker. Exporter cache and DRM
 * boundaries are modeled; real FDs, mmap, allocators and threads are used. */
#include <sys/ioctl.h>
#include <stdarg.h>
#include <pthread.h>
static int cache_cond_wait(pthread_cond_t *, pthread_mutex_t *, const struct timespec *);
#define pthread_cond_timedwait cache_cond_wait
static int cache_ioctl(int fd, unsigned long request, ...);
#define ioctl cache_ioctl
#define LOONGGPU_TEST_CPU_ACCESS
#include "test_loonggpu_memory_fd.c"
#undef ioctl
#undef pthread_cond_timedwait

static struct runtime_fixture *active;
#ifndef LOONGGPU_TEST_CACHE_BYTES
#define LOONGGPU_TEST_CACHE_BYTES 65536
#endif
static uint8_t device_bytes[128][LOONGGPU_TEST_CACHE_BYTES];
static atomic_uint starts, ends, local_waits;
static unsigned start_fail, end_fail, interrupt_start, interrupt_end;
static unsigned begin_order[128], end_order[128];
static unsigned expected_access[128], cache_access_sequence[128];
static VkDeviceMemory drop_on_start;
static bool copy_on_start, lose_on_start;

static int cache_cond_wait(pthread_cond_t *cond, pthread_mutex_t *mutex, const struct timespec *deadline)
{
   if (active && cond == &active->core.ws->changed) atomic_fetch_add(&local_waits, 1);
   return pthread_cond_timedwait(cond, mutex, deadline);
}
static void await_local_wait(void)
{
   for (unsigned i = 0; i < 3000 && !atomic_load(&local_waits); i++) usleep(1000);
   assert(atomic_load(&local_waits));
}
static int cache_ioctl(int fd, unsigned long request, ...)
{
   assert(request == DMA_BUF_IOCTL_SYNC && active);
   va_list ap; va_start(ap, request);
   struct dma_buf_sync *sync = va_arg(ap, struct dma_buf_sync *); va_end(ap);
   struct stat st; assert(!fstat(fd, &st)); assert_open(fd);
   unsigned index = 0;
   while (index < backing_count && backing[index].inode != st.st_ino) index++;
   assert(index < backing_count && backing[index].size <= sizeof(device_bytes[index]));
   assert(!(sync->flags & ~(DMA_BUF_SYNC_RW | DMA_BUF_SYNC_END)));
   unsigned ordinal = sync->flags & DMA_BUF_SYNC_END ? ends : starts;
   unsigned expected = cache_access_sequence[ordinal] ? cache_access_sequence[ordinal] : expected_access[index];
   assert((sync->flags & DMA_BUF_SYNC_RW) == expected);
   struct loonggpu_winsys *ws = active->core.ws;
   /* Another completion observer may briefly own the lock. A timed lock
    * detects holding it across this callback without assuming global quiescence. */
   struct timespec lock_deadline;
   assert(!clock_gettime(CLOCK_REALTIME, &lock_deadline)); lock_deadline.tv_sec++;
   assert(!pthread_mutex_timedlock(&ws->lock, &lock_deadline));
   struct loonggpu_bo *bo = ws->bos;
   while (bo && bo->handle != backing[index].handle) bo = bo->next;
   assert(bo && (bo->cpu_write_lease || bo->cpu_read_leases));
   struct loonggpu_resource_view key = {0};
   for (struct loonggpu_va *va = ws->vas; va; va = va->next) {
      if (va->bo != bo || va->release_requested) continue;
      key = (struct loonggpu_resource_view){.va = va->addr, .token = va->token,
         .access = LOONGGPU_RESOURCE_ACCESS_WRITE};
      break;
   }
   pthread_mutex_unlock(&ws->lock);
   if (key.token) {
      struct loonggpu_resources *set = NULL;
      int ret = loonggpu_winsys_resources_acquire(ws, &key, 1, &set);
      assert((ret == -EBUSY || ret == loonggpu_winsys_error(ws)) && ret && !set);
   }
   bool end = sync->flags & DMA_BUF_SYNC_END;
   if (end ? interrupt_end : interrupt_start) {
      if (end) interrupt_end--; else interrupt_start--;
      errno = end ? EAGAIN : EINTR; return -1;
   }
   if (end) {
      end_order[ends++] = index;
      if (ends == end_fail) { errno = EIO; return -1; }
      if (sync->flags & DMA_BUF_SYNC_WRITE)
         memcpy(device_bytes[index], bo->map, backing[index].size);
   } else {
      begin_order[starts++] = index;
      if (starts == start_fail) { errno = ENOMEM; return -1; }
      pthread_mutex_lock(&ws->lock);
      for (struct loonggpu_resources *r = ws->resources; r; r = r->next)
         for (unsigned i = 0; i < r->count; i++)
            if (r->views[i].bo == bo) {
               assert(sync->flags == DMA_BUF_SYNC_READ);
               assert(!r->views[i].binding && r->views[i].access == LOONGGPU_RESOURCE_ACCESS_READ);
            }
      pthread_mutex_unlock(&ws->lock);
      if (copy_on_start && (sync->flags & DMA_BUF_SYNC_READ))
         memcpy(bo->map, device_bytes[index], backing[index].size);
      if (lose_on_start) {
         lose_on_start = false;
         vk_device_set_lost(&active->device->vk, "fixture exporter callback loss");
      }
      if (drop_on_start) {
         loonggpu_FreeMemory(loonggpu_device_to_handle(active->device), drop_on_start, NULL);
         drop_on_start = VK_NULL_HANDLE;
         assert(!bo->references && bo->map && !closed);
      }
   }
   return 0;
}
static VkDevice cache_init(struct runtime_fixture *f)
{
   VkDevice dev = memory_init(f); active = f;
   local_waits = 0;
   starts = ends = start_fail = end_fail = interrupt_start = interrupt_end = 0;
   memset(device_bytes, 0, sizeof(device_bytes));
   memset(expected_access, 0, sizeof(expected_access));
   memset(cache_access_sequence, 0, sizeof(cache_access_sequence));
   drop_on_start = VK_NULL_HANDLE; copy_on_start = true; lose_on_start = false;
   return dev;
}
static VkDeviceMemory cache_memory_fd(struct runtime_fixture *f, VkExternalMemoryHandleTypeFlagBits type)
{
   VkDeviceMemory memory;
   assert(allocate(f, 16384, 1, type, 0, -1, NULL, &memory) == VK_SUCCESS);
   int fd; assert(export_memory(f, memory, type, &fd) == VK_SUCCESS);
   close(fd);
   return memory;
}
static VkDeviceMemory cache_memory(struct runtime_fixture *f)
{
   return cache_memory_fd(f, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);
}
static unsigned cache_index(struct loonggpu_bo *bo)
{
   for (unsigned i = 0; i < backing_count; i++) if (backing[i].handle == bo->handle) return i;
   assert(!"missing backing"); return 0;
}
static void leases(void)
{
   for (unsigned mode = 0; mode < 7; mode++) {
      unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = cache_init(&f);
      VkDeviceMemory memory = cache_memory(&f);
      struct loonggpu_bo *bo = loonggpu_device_memory_from_handle(memory)->bo;
      unsigned access = mode == 0 ? LOONGGPU_CPU_ACCESS_READ : mode == 1 ? LOONGGPU_CPU_ACCESS_WRITE :
         LOONGGPU_CPU_ACCESS_READ | LOONGGPU_CPU_ACCESS_WRITE;
      expected_access[0] = access;
      struct loonggpu_cpu_lease *lease = (void *)(uintptr_t)1;
      assert(loonggpu_winsys_bo_cpu_access_begin(f.core.ws, bo, 0, bo->size, access, 0, &lease) == -EOPNOTSUPP);
      assert(!lease && !starts);
      memset(bo->map, 0x11, 16384); memset(device_bytes[0], 0x73, 16384);
      unsigned live_fds = fd_count();
      if (mode == 3) start_fail = 1;
      if (mode == 4) end_fail = 1;
      if (mode == 5) drop_on_start = memory;
      if (mode == 6) export_error = ENOMEM;
      interrupt_start = interrupt_end = 1;
      int ret = loonggpu_winsys_bo_cpu_access_begin(f.core.ws, bo, 0, bo->size,
         access | LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC, 0, &lease);
      assert(starts == (mode == 6 ? 0 : 1));
      if (mode == 3 || mode == 6) {
         assert(ret == -ENOMEM && !lease && !ends);
         assert(!bo->cpu_read_leases && !bo->cpu_write_lease && fd_count() == live_fds);
      } else {
         assert(!ret && lease && fd_count() == live_fds + 1);
         if (access & LOONGGPU_CPU_ACCESS_READ) assert(((uint8_t *)bo->map)[0] == 0x73);
         if (access & LOONGGPU_CPU_ACCESS_WRITE) ((uint8_t *)bo->map)[12] = 0xab;
         ret = loonggpu_winsys_bo_cpu_access_end(lease);
         assert(ends == 1);
         if (mode == 4) {
            assert(ret == -EIO && bo->cpu_write_lease && f.core.ws->failed_cpu_leases);
            assert(loonggpu_winsys_error(f.core.ws) == -EIO);
            assert(fd_count() == live_fds + 1);
            assert(loonggpu_winsys_bo_cpu_access_begin(f.core.ws, bo, 0, bo->size,
               access | LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC, 0, &lease) == -EIO && !lease);
         } else {
            assert(!ret);
            if (access & LOONGGPU_CPU_ACCESS_WRITE) assert(device_bytes[0][12] == 0xab);
            if (mode == 5) assert(closed == 1 && !f.core.ws->bos);
            else assert(fd_count() == live_fds);
         }
      }
      if (mode != 5) loonggpu_FreeMemory(dev, memory, NULL);
      if (mode == 4) assert(!closed && f.core.ws->bos);
      memory_finish(&f, before); active = NULL;
   }
   puts("PASS foreign leases: explicit opt-in, READ/WRITE/RW, retry, START rollback, END quarantine and last-owner lifetime");
}
static VkBuffer cache_buffer(VkDevice dev, VkDeviceMemory memory)
{
   VkExternalMemoryBufferCreateInfo external = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
      .handleTypes = LOONGGPU_EXTERNAL_MEMORY_FD_TYPES};
   VkBufferCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &external,
      .size = 16384, .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
         VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
         VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
   VkBuffer buffer; assert(loonggpu_CreateBuffer(dev, &ci, NULL, &buffer) == VK_SUCCESS);
   uint32_t done = next_sync + 1;
   /* This helper owns MAP completion. A surrounding graphics fixture may
    * otherwise signal it in its acceptance hook and race the reaper here. */
   void (*saved_bind_hook)(uint32_t) = bind_accepted_hook;
   bind_accepted_hook = NULL;
   assert(loonggpu_BindBufferMemory(dev, buffer, memory, 0) == VK_SUCCESS);
   bind_accepted_hook = saved_bind_hook;
   int status;
   assert(!loonggpu_drm_syncobj_status(-1, done, &status) && !status);
   signal_job(done, 1, 0); await_destroy(done);
   return buffer;
}
static void transfers(unsigned mode)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = cache_init(&f);
   VkDeviceMemory a = cache_memory(&f), b;
   bool alias = mode == 1 || mode == 7;
   if (alias) {
      int fd; assert(export_memory(&f, a, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &fd) == VK_SUCCESS);
      assert(allocate(&f, 16384, 2, 0, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, NULL, &b) == VK_SUCCESS);
   } else b = cache_memory(&f);
   if (mode == 4) { VkDeviceMemory swap = a; a = b; b = swap; }
   VkBuffer src = cache_buffer(dev, a), dst = cache_buffer(dev, b);
   struct loonggpu_bo *src_bo = loonggpu_device_memory_from_handle(a)->bo;
   struct loonggpu_bo *dst_bo = loonggpu_device_memory_from_handle(b)->bo;
   unsigned si = cache_index(src_bo), di = cache_index(dst_bo);
   expected_access[si] = alias ? DMA_BUF_SYNC_RW : DMA_BUF_SYNC_READ;
   expected_access[di] |= DMA_BUF_SYNC_RW;
   memset(src_bo->map, 0, 16384); memset(dst_bo->map, 0, 16384);
   for (unsigned i = 0; i < 64; i++) device_bytes[si][i] = i ^ 0x5a;
   VkCommandPool pool; VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
   assert(f.device->vk.dispatch_table.CreateCommandPool(dev, &pci, NULL, &pool) == VK_SUCCESS);
   VkCommandBuffer cmd; VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .commandBufferCount = 1};
   assert(f.device->vk.dispatch_table.AllocateCommandBuffers(dev, &ai, &cmd) == VK_SUCCESS);
   VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   assert(loonggpu_BeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
   VkBufferCopy copy = {.srcOffset = 0, .dstOffset = 128, .size = 64};
   loonggpu_CmdCopyBuffer(cmd, src, dst, 1, &copy);
   assert(loonggpu_EndCommandBuffer(cmd) == VK_SUCCESS);
   struct loonggpu_resources *local_hold = NULL;
   if (mode == 5 || mode == 6) {
      struct loonggpu_resource_view key = view(f.core.ws, loonggpu_buffer_from_handle(dst)->va);
      key.access = LOONGGPU_RESOURCE_ACCESS_WRITE;
      assert(!loonggpu_winsys_resources_acquire(f.core.ws, &key, 1, &local_hold));
   }
   if (mode == 2) start_fail = 2;
   if (mode == 3) end_fail = 1;
   if (mode == 7) lose_on_start = true;
   VkFence fence = runtime_fence(&f);
   VkSemaphore wait = runtime_sem(&f, true, 0);
   VkCommandBufferSubmitInfo cb = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cmd};
   VkSemaphoreSubmitInfo wi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = wait, .value = 9, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
   unsigned before_complete = complete_waits;
   VkSubmitInfo2 submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1,
      .pCommandBufferInfos = &cb, .waitSemaphoreInfoCount = 1, .pWaitSemaphoreInfos = &wi};
   assert(f.device->vk.dispatch_table.QueueSubmit2(loonggpu_queue_to_handle(&f.queues[0]), 1, &submit, fence) == VK_SUCCESS);
   await_counter(&pending_waits, 1);
   pthread_mutex_lock(&model_lock); assert(!starts && !ends); pthread_mutex_unlock(&model_lock);
   pthread_mutex_lock(&model_lock);
   unsigned pending = ++node_count;
   model_set(runtime_sem_handle(wait), 9, pending);
   pthread_cond_broadcast(&model_changed);
   pthread_mutex_unlock(&model_lock);
   /* Publication alone is not CPU visibility. The real worker must enter a
    * completion wait before START can read the foreign cache contents. */
   await_counter(&complete_waits, before_complete + 1);
   assert(!starts && !ends);
   pthread_mutex_lock(&model_lock);
   nodes[pending].complete = true;
   model_progress(); pthread_cond_broadcast(&model_changed);
   pthread_mutex_unlock(&model_lock);
   if (mode == 5 || mode == 6) {
      await_local_wait();
      if (mode == 5) vk_device_set_lost(&f.device->vk, "fixture CPU wait loss");
      else loonggpu_winsys_set_error(f.core.ws, -EIO);
   }
   VkResult result = loonggpu_WaitForFences(dev, 1, &fence, true, 3000000000);
   if (mode == 2 || mode == 3 || mode >= 5) assert(result == VK_ERROR_DEVICE_LOST);
   else {
      assert(result == VK_SUCCESS);
      assert(loonggpu_DeviceWaitIdle(dev) == VK_SUCCESS);
   }
   /* Join before reading callback counters: a failing worker may still be
    * finishing rollback when device loss becomes visible to host waits. */
   runtime_finish_queues(&f);
   assert(starts == (alias || mode >= 5 ? 1 : 2));
   assert(ends == (mode == 2 || alias || mode >= 5 ? 1 : 2));
   if (!alias && mode < 5) assert(backing[begin_order[0]].handle < backing[begin_order[1]].handle);
   if (local_hold) assert(!loonggpu_winsys_resources_release(local_hold));
   if (mode != 2 && mode < 5) {
      if (mode != 3) {
         for (unsigned i = 0; i < 64; i++) assert(device_bytes[di][128 + i] == (uint8_t)(i ^ 0x5a));
         assert(device_bytes[di][127] == 0 && device_bytes[di][192] == 0);
      } else assert(f.core.ws->failed_cpu_leases && loonggpu_winsys_error(f.core.ws) == -EIO);
   } else {
      for (unsigned i = 0; i < 64; i++) assert(((uint8_t *)dst_bo->map)[128 + i] == 0);
      assert(!src_bo->cpu_read_leases && !dst_bo->cpu_write_lease);
   }
   f.device->vk.dispatch_table.DestroyCommandPool(dev, pool, NULL);
   loonggpu_DestroyFence(dev, fence, NULL); loonggpu_DestroySemaphore(dev, wait, NULL);
   loonggpu_DestroyBuffer(dev, src, NULL); loonggpu_DestroyBuffer(dev, dst, NULL);
   loonggpu_FreeMemory(dev, a, NULL); loonggpu_FreeMemory(dev, b, NULL);
   memory_finish(&f, before); active = NULL;
   printf("PASS submit-worker cache transfer mode %u: explicit wait, canonical leases, cache bytes and failure cleanup\n", mode);
}
static void read_coexistence(void)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = cache_init(&f);
   VkDeviceMemory memory = cache_memory(&f); VkBuffer buffer = cache_buffer(dev, memory);
   struct loonggpu_bo *bo = loonggpu_device_memory_from_handle(memory)->bo;
   expected_access[0] = DMA_BUF_SYNC_READ;
   exec_capture_hook = NULL; exec_accepted_hook = NULL;
   struct loonggpu_resource_view resource = view(f.core.ws, loonggpu_buffer_from_handle(buffer)->va);
   resource.access = LOONGGPU_RESOURCE_ACCESS_READ;
   struct drm_loonggpu_exec_ib ib = {.addr = resource.va, .size_dw = 8};
   struct loonggpu_cpu_lease *lease;
   unsigned read = LOONGGPU_CPU_ACCESS_READ | LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC;
   assert(!loonggpu_winsys_bo_cpu_access_begin(f.core.ws, bo, 0, bo->size, read, 0, &lease));
   struct loonggpu_job *job;
   assert(!loonggpu_winsys_submit(f.core.ws, 1, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1, NULL, 0, NULL, 0, &resource, 1, &job));
   resource.access |= LOONGGPU_RESOURCE_ACCESS_WRITE;
   struct loonggpu_resources *set;
   assert(loonggpu_winsys_resources_acquire(f.core.ws, &resource, 1, &set) == -EBUSY);
   assert(!loonggpu_winsys_bo_cpu_access_end(lease));
   /* Read-only GPU work is still pending, so CPU READ may start but WRITE
    * must not wait for a producer which could depend on this CPU reader. */
   assert(!loonggpu_winsys_bo_cpu_access_begin(f.core.ws, bo, 0, bo->size, read, 0, &lease));
   assert(!loonggpu_winsys_bo_cpu_access_end(lease));
   assert(loonggpu_winsys_bo_cpu_access_begin(f.core.ws, bo, 0, bo->size,
      LOONGGPU_CPU_ACCESS_WRITE | LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC | LOONGGPU_CPU_ACCESS_UNSYNCHRONIZED,
      0, &lease) == -EBUSY && !lease);
   assert(starts == 2 && ends == 2);
   signal_job(job->done, 1, 0); assert(!wait_retired_result(job, 2000000000));
   loonggpu_job_destroy(job);
   loonggpu_DestroyBuffer(dev, buffer, NULL); loonggpu_FreeMemory(dev, memory, NULL);
   memory_finish(&f, before); active = NULL;
   puts("PASS read coexistence: CPU then GPU and GPU then CPU, write exclusion and exact retirement");
}
static VkImage cache_image(VkDevice dev, VkDeviceMemory memory, bool depth)
{
   VkExternalMemoryImageCreateInfo external = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      .handleTypes = loonggpu_device_memory_from_handle(memory)->vk.export_handle_types};
   VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .pNext = &external,
      .imageType = VK_IMAGE_TYPE_2D, .format = depth ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {4, 1, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_LINEAR, .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
         VK_IMAGE_USAGE_SAMPLED_BIT |
         (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)};
   VkImage image; assert(loonggpu_CreateImage(dev, &ci, NULL, &image) == VK_SUCCESS);
   uint32_t done = next_sync + 1;
   assert(loonggpu_BindImageMemory(dev, image, memory, 0) == VK_SUCCESS);
   signal_job(done, 1, 0); await_destroy(done);
   return image;
}
static void transfer_kinds(unsigned kind)
{
   /* Kind 7 clears a depth image.  This case models the DRM lease graph, not
    * rendering, so keep the clear on the host fill instead of letting it
    * record a GPU draw. */
   setenv("LOONVK_DEPTH_CLEAR_GPU", "0", 1);
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = cache_init(&f);
   VkDeviceMemory a = cache_memory(&f);
   VkDeviceMemory b = cache_memory_fd(&f, kind == 7 ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT :
                                                       VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);
   VkBuffer src = cache_buffer(dev, a), dst = cache_buffer(dev, b);
   VkImage src_image = cache_image(dev, a, false), dst_image = cache_image(dev, b, kind == 7);
   uint8_t expected[16];
   for (unsigned i = 0; i < 16; i++) expected[i] = i ^ 0x37;
   memcpy(device_bytes[0], expected, sizeof(expected));
   bool reads = kind >= 2 && kind <= 5;
   expected_access[0] = reads ? DMA_BUF_SYNC_READ : 0; expected_access[1] = DMA_BUF_SYNC_RW;
   VkCommandPool pool; VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
   assert(f.device->vk.dispatch_table.CreateCommandPool(dev, &pci, NULL, &pool) == VK_SUCCESS);
   VkCommandBuffer cmd; VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .commandBufferCount = 1};
   assert(f.device->vk.dispatch_table.AllocateCommandBuffers(dev, &ai, &cmd) == VK_SUCCESS);
   VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   assert(loonggpu_BeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
   VkImageSubresourceLayers layer = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1};
   VkBufferImageCopy copy = {.imageSubresource = layer, .imageExtent = {4, 1, 1}};
   VkImageSubresourceRange range = {.aspectMask = kind == 7 ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT,
      .levelCount = 1, .layerCount = 1};
   switch (kind) {
   case 0:
      loonggpu_CmdUpdateBuffer(cmd, dst, 0, 16, expected); break;
   case 1: {
      uint32_t value = 0x1234abcd;
      for (unsigned i = 0; i < 4; i++) memcpy(expected + i * 4, &value, 4);
      loonggpu_CmdFillBuffer(cmd, dst, 0, 16, value); break;
   }
   case 2: loonggpu_CmdCopyBufferToImage(cmd, src, dst_image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy); break;
   case 3: loonggpu_CmdCopyImageToBuffer(cmd, src_image, VK_IMAGE_LAYOUT_GENERAL, dst, 1, &copy); break;
   case 4: {
      VkImageCopy region = {.srcSubresource = layer, .dstSubresource = layer, .extent = {4, 1, 1}};
      loonggpu_CmdCopyImage(cmd, src_image, VK_IMAGE_LAYOUT_GENERAL, dst_image, VK_IMAGE_LAYOUT_GENERAL, 1, &region); break;
   }
   case 5: {
      VkImageBlit region = {.srcSubresource = layer, .dstSubresource = layer,
         .srcOffsets = {{0,0,0},{4,1,1}}, .dstOffsets = {{0,0,0},{4,1,1}}};
      loonggpu_CmdBlitImage(cmd, src_image, VK_IMAGE_LAYOUT_GENERAL, dst_image, VK_IMAGE_LAYOUT_GENERAL, 1, &region, VK_FILTER_NEAREST); break;
   }
   case 6: {
      VkClearColorValue colour = {.float32 = {1,0,0,1}};
      for (unsigned i = 0; i < 16; i++) expected[i] = i % 4 == 0 || i % 4 == 3 ? 255 : 0;
      loonggpu_CmdClearColorImage(cmd, dst_image, VK_IMAGE_LAYOUT_GENERAL, &colour, 1, &range); break;
   }
   case 7: {
      VkClearDepthStencilValue clear = {.depth = 0.5f};
      for (unsigned i = 0; i < 4; i++) memcpy(expected + i * 4, &clear.depth, 4);
      loonggpu_CmdClearDepthStencilImage(cmd, dst_image, VK_IMAGE_LAYOUT_GENERAL, &clear, 1, &range); break;
   }
   }
   assert(loonggpu_EndCommandBuffer(cmd) == VK_SUCCESS);
   VkFence fence = runtime_fence(&f);
   VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
   assert(loonggpu_QueueSubmit(loonggpu_queue_to_handle(&f.queues[0]), 1, &submit, fence) == VK_SUCCESS);
   assert(loonggpu_WaitForFences(dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(dev) == VK_SUCCESS);
   assert(starts == (reads ? 2 : 1) && ends == starts);
   assert(!memcmp(expected, device_bytes[1], sizeof(expected)) && device_bytes[1][16] == 0);
   f.device->vk.dispatch_table.DestroyCommandPool(dev, pool, NULL); loonggpu_DestroyFence(dev, fence, NULL);
   loonggpu_DestroyBuffer(dev, src, NULL); loonggpu_DestroyBuffer(dev, dst, NULL);
   loonggpu_DestroyImage(dev, src_image, NULL); loonggpu_DestroyImage(dev, dst_image, NULL);
   loonggpu_FreeMemory(dev, a, NULL); loonggpu_FreeMemory(dev, b, NULL);
   memory_finish(&f, before); active = NULL;
   printf("PASS recorded transfer kind %u: actual worker, access directions, cache bytes and canary\n", kind);
}

/*
 * vkCmdResolveImage2 is the 1.3 spelling of vkCmdResolveImage: same region
 * payload with a different struct type.  Record all three steps through the
 * real worker (upload to the source image, resolve, read the destination back)
 * so the translation is checked end to end rather than only compiled.
 */
static void resolve_image2(void)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = cache_init(&f);
   VkDeviceMemory a = cache_memory(&f), b = cache_memory(&f);
   VkBuffer src = cache_buffer(dev, a), dst = cache_buffer(dev, b);
   VkImage src_image = cache_image(dev, a, false), dst_image = cache_image(dev, b, false);
   uint8_t expected[16];
   for (unsigned i = 0; i < 16; i++) expected[i] = i ^ 0x5a;
   memcpy(device_bytes[0], expected, sizeof(expected));
   expected_access[0] = DMA_BUF_SYNC_RW; expected_access[1] = DMA_BUF_SYNC_RW;
   VkCommandPool pool; VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
   assert(f.device->vk.dispatch_table.CreateCommandPool(dev, &pci, NULL, &pool) == VK_SUCCESS);
   VkCommandBuffer cmd; VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .commandBufferCount = 1};
   assert(f.device->vk.dispatch_table.AllocateCommandBuffers(dev, &ai, &cmd) == VK_SUCCESS);
   VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   assert(loonggpu_BeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
   VkImageSubresourceLayers layer = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1};
   VkBufferImageCopy upload = {.imageSubresource = layer, .imageExtent = {4, 1, 1}};
   loonggpu_CmdCopyBufferToImage(cmd, src, src_image, VK_IMAGE_LAYOUT_GENERAL, 1, &upload);
   VkImageResolve2 region = {.sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
      .srcSubresource = layer, .dstSubresource = layer, .extent = {4, 1, 1}};
   VkResolveImageInfo2 info = {.sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_INFO_2,
      .srcImage = src_image, .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .dstImage = dst_image, .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .regionCount = 1, .pRegions = &region};
   loonggpu_CmdResolveImage2(cmd, &info);
   VkBufferImageCopy readback = {.imageSubresource = layer, .imageExtent = {4, 1, 1}};
   loonggpu_CmdCopyImageToBuffer(cmd, dst_image, VK_IMAGE_LAYOUT_GENERAL, dst, 1, &readback);
   assert(loonggpu_EndCommandBuffer(cmd) == VK_SUCCESS);
   VkFence fence = runtime_fence(&f);
   VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
   assert(loonggpu_QueueSubmit(loonggpu_queue_to_handle(&f.queues[0]), 1, &submit, fence) == VK_SUCCESS);
   assert(loonggpu_WaitForFences(dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(dev) == VK_SUCCESS);
   assert(!memcmp(expected, device_bytes[1], sizeof(expected)) && device_bytes[1][16] == 0);
   f.device->vk.dispatch_table.DestroyCommandPool(dev, pool, NULL); loonggpu_DestroyFence(dev, fence, NULL);
   loonggpu_DestroyBuffer(dev, src, NULL); loonggpu_DestroyBuffer(dev, dst, NULL);
   loonggpu_DestroyImage(dev, src_image, NULL); loonggpu_DestroyImage(dev, dst_image, NULL);
   loonggpu_FreeMemory(dev, a, NULL); loonggpu_FreeMemory(dev, b, NULL);
   memory_finish(&f, before); active = NULL;
   puts("PASS vkCmdResolveImage2: 1.3 regions translated onto the 1.0 resolve path, worker bytes and canary");
}

/*
 * vkCmdCopyBufferToImage2 / vkCmdCopyImageToBuffer2 are the 1.3 spellings of the
 * 1.0 copies.  Record upload and readback through the real worker so the region
 * translation is checked end to end, not only compiled.
 */
static void copy_image2(void)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = cache_init(&f);
   VkDeviceMemory a = cache_memory(&f), b = cache_memory(&f);
   VkBuffer src = cache_buffer(dev, a), dst = cache_buffer(dev, b);
   VkImage image = cache_image(dev, a, false);
   uint8_t expected[16];
   for (unsigned i = 0; i < 16; i++) expected[i] = i ^ 0xa5;
   memcpy(device_bytes[0], expected, sizeof(expected));
   expected_access[0] = DMA_BUF_SYNC_RW; expected_access[1] = DMA_BUF_SYNC_RW;
   VkCommandPool pool; VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
   assert(f.device->vk.dispatch_table.CreateCommandPool(dev, &pci, NULL, &pool) == VK_SUCCESS);
   VkCommandBuffer cmd; VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .commandBufferCount = 1};
   assert(f.device->vk.dispatch_table.AllocateCommandBuffers(dev, &ai, &cmd) == VK_SUCCESS);
   VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   assert(loonggpu_BeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
   VkBufferImageCopy2 region = {.sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
      .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1},
      .imageExtent = {4, 1, 1}};
   VkCopyBufferToImageInfo2 to_image = {.sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
      .srcBuffer = src, .dstImage = image, .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .regionCount = 1, .pRegions = &region};
   loonggpu_CmdCopyBufferToImage2(cmd, &to_image);
   VkCopyImageToBufferInfo2 to_buffer = {.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
      .srcImage = image, .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL, .dstBuffer = dst,
      .regionCount = 1, .pRegions = &region};
   loonggpu_CmdCopyImageToBuffer2(cmd, &to_buffer);
   assert(loonggpu_EndCommandBuffer(cmd) == VK_SUCCESS);
   VkFence fence = runtime_fence(&f);
   VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
   assert(loonggpu_QueueSubmit(loonggpu_queue_to_handle(&f.queues[0]), 1, &submit, fence) == VK_SUCCESS);
   assert(loonggpu_WaitForFences(dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(dev) == VK_SUCCESS);
   assert(!memcmp(expected, device_bytes[1], sizeof(expected)) && device_bytes[1][16] == 0);
   f.device->vk.dispatch_table.DestroyCommandPool(dev, pool, NULL); loonggpu_DestroyFence(dev, fence, NULL);
   loonggpu_DestroyBuffer(dev, src, NULL); loonggpu_DestroyBuffer(dev, dst, NULL);
   loonggpu_DestroyImage(dev, image, NULL);
   loonggpu_FreeMemory(dev, a, NULL); loonggpu_FreeMemory(dev, b, NULL);
   memory_finish(&f, before); active = NULL;
   puts("PASS vkCmdCopyBufferToImage2/vkCmdCopyImageToBuffer2: 1.3 regions translated onto the 1.0 copies, worker bytes and canary");
}

/*
 * Consecutive XDMA transfers share one EXEC; a CPU-executed transfer splits
 * the run because the queue has to drain before the host touches the backing.
 * Counting engine starts is the observable: four native transfers around one
 * CPU copy must cost two EXECs, not four.
 */
static void merged_copies(void)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = cache_init(&f);
   VkDeviceMemory a = cache_memory(&f), b = cache_memory(&f);
   VkBuffer src = cache_buffer(dev, a), dst = cache_buffer(dev, b);
   VkImage image = cache_image(dev, b, false);
   static const uint8_t fill_bytes[4] = {0x44, 0x33, 0x22, 0x11};
   struct loonggpu_bo *src_bo = loonggpu_device_memory_from_handle(a)->bo;
   struct loonggpu_bo *dst_bo = loonggpu_device_memory_from_handle(b)->bo;
   unsigned si = cache_index(src_bo), di = cache_index(dst_bo);
   expected_access[si] = DMA_BUF_SYNC_READ; expected_access[di] = DMA_BUF_SYNC_RW;
   memset(src_bo->map, 0, 16384); memset(dst_bo->map, 0, 16384);
   for (unsigned i = 0; i < 64; i++) device_bytes[si][i] = i ^ 0x3c;
   VkCommandPool pool; VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
   assert(f.device->vk.dispatch_table.CreateCommandPool(dev, &pci, NULL, &pool) == VK_SUCCESS);
   VkCommandBuffer cmd; VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .commandBufferCount = 1};
   assert(f.device->vk.dispatch_table.AllocateCommandBuffers(dev, &ai, &cmd) == VK_SUCCESS);
   VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   assert(loonggpu_BeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
   VkBufferCopy copy = {.size = 64};
   loonggpu_CmdCopyBuffer(cmd, src, dst, 1, &copy);
   copy.dstOffset = 128; loonggpu_CmdCopyBuffer(cmd, src, dst, 1, &copy);
   loonggpu_CmdFillBuffer(cmd, dst, 256, 64, 0x11223344);
   VkImageSubresourceLayers layer = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1};
   VkBufferImageCopy image_copy = {.imageSubresource = layer, .imageExtent = {4, 1, 1}};
   loonggpu_CmdCopyBufferToImage(cmd, dst, image, VK_IMAGE_LAYOUT_GENERAL, 1, &image_copy);
   copy.dstOffset = 512; loonggpu_CmdCopyBuffer(cmd, src, dst, 1, &copy);
   assert(loonggpu_EndCommandBuffer(cmd) == VK_SUCCESS);
   VkFence fence = runtime_fence(&f);
   VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
   assert(loonggpu_QueueSubmit(loonggpu_queue_to_handle(&f.queues[0]), 1, &submit, fence) == VK_SUCCESS);
   assert(loonggpu_WaitForFences(dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(dev) == VK_SUCCESS);
   /* Two EXECs: the three leading XDMA transfers, then the trailing one after
    * the CPU copy drained the queue.  Before merging this was four. */
   assert(starts == 2 && ends == 2);
   for (unsigned i = 0; i < 64; i++) {
      assert(device_bytes[di][i] == (uint8_t)(i ^ 0x3c));
      assert(device_bytes[di][128 + i] == (uint8_t)(i ^ 0x3c));
      /* vkCmdFillBuffer writes the 32-bit value little endian. */
      assert(device_bytes[di][256 + i] == fill_bytes[i & 3]);
   }
   for (unsigned i = 0; i < 64; i++)
      assert(device_bytes[di][512 + i] == (uint8_t)(i ^ 0x3c));
   f.device->vk.dispatch_table.DestroyCommandPool(dev, pool, NULL); loonggpu_DestroyFence(dev, fence, NULL);
   loonggpu_DestroyBuffer(dev, src, NULL); loonggpu_DestroyBuffer(dev, dst, NULL);
   loonggpu_DestroyImage(dev, image, NULL);
   loonggpu_FreeMemory(dev, a, NULL); loonggpu_FreeMemory(dev, b, NULL);
   memory_finish(&f, before); active = NULL;
   puts("PASS merged transfers: three consecutive XDMA transfers share one EXEC, CPU copy splits the run, bytes intact");
}

/*
 * The queue keeps its transfer staging BO: a second submission of the same
 * size must not create another GEM object or bind another VA.  The model's GEM
 * create counter is the observable, and both submissions still copy the right
 * bytes.
 */
static void staging_pool(void)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = cache_init(&f);
   VkDeviceMemory a = cache_memory(&f), b = cache_memory(&f);
   VkBuffer src = cache_buffer(dev, a), dst = cache_buffer(dev, b);
   struct loonggpu_bo *src_bo = loonggpu_device_memory_from_handle(a)->bo;
   struct loonggpu_bo *dst_bo = loonggpu_device_memory_from_handle(b)->bo;
   unsigned si = cache_index(src_bo), di = cache_index(dst_bo);
   expected_access[si] = DMA_BUF_SYNC_READ; expected_access[di] = DMA_BUF_SYNC_RW;
   memset(src_bo->map, 0, 16384); memset(dst_bo->map, 0, 16384);
   for (unsigned i = 0; i < 64; i++) device_bytes[si][i] = i ^ 0x77;
   VkCommandPool pool; VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
   assert(f.device->vk.dispatch_table.CreateCommandPool(dev, &pci, NULL, &pool) == VK_SUCCESS);
   VkCommandBuffer cmd; VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .commandBufferCount = 1};
   assert(f.device->vk.dispatch_table.AllocateCommandBuffers(dev, &ai, &cmd) == VK_SUCCESS);
   unsigned created_first = 0;
   for (unsigned round = 0; round < 2; round++) {
      VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
      assert(loonggpu_BeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
      VkBufferCopy copy = {.dstOffset = 64 * round, .size = 64};
      loonggpu_CmdCopyBuffer(cmd, src, dst, 1, &copy);
      assert(loonggpu_EndCommandBuffer(cmd) == VK_SUCCESS);
      VkFence fence = runtime_fence(&f);
      VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
      assert(loonggpu_QueueSubmit(loonggpu_queue_to_handle(&f.queues[0]), 1, &submit, fence) == VK_SUCCESS);
      assert(loonggpu_WaitForFences(dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
      assert(loonggpu_DeviceWaitIdle(dev) == VK_SUCCESS);
      loonggpu_DestroyFence(dev, fence, NULL);
      if (!round)
         created_first = created;
      else
         assert(created == created_first);
   }
   for (unsigned i = 0; i < 64; i++) {
      assert(device_bytes[di][i] == (uint8_t)(i ^ 0x77));
      assert(device_bytes[di][64 + i] == (uint8_t)(i ^ 0x77));
   }
   f.device->vk.dispatch_table.DestroyCommandPool(dev, pool, NULL);
   loonggpu_DestroyBuffer(dev, src, NULL); loonggpu_DestroyBuffer(dev, dst, NULL);
   loonggpu_FreeMemory(dev, a, NULL); loonggpu_FreeMemory(dev, b, NULL);
   memory_finish(&f, before); active = NULL;
   puts("PASS staging pool: the second submission reuses the queue's staging BO (no GEM create, no VM_BIND)");
}
#ifdef LOONGGPU_TEST_MAPPED_MEMORY
int cpu_access_fixture_main(void);
int cpu_access_fixture_main(void)
#else
int main(void)
#endif
{
   alarm(45); setbuf(stdout, NULL);
   leases(); for (unsigned mode = 0; mode < 8; mode++) transfers(mode);
   read_coexistence(); for (unsigned kind = 0; kind < 8; kind++) transfer_kinds(kind);
   resolve_image2(); copy_image2(); merged_copies(); staging_pool();
   return 0;
}
