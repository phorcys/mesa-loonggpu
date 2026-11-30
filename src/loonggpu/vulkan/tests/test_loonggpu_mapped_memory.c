/* SPDX-License-Identifier: MIT */
/* Actual memory/lease/queue producers with distinct application, backing and
 * modeled exporter device bytes. No hardware cache or Vulkan CTS claim. */
#define LOONGGPU_TEST_MAPPED_MEMORY
#include "test_loonggpu_cpu_access.c"

#define ATOM 16384u
static VkDeviceMemory cached_memory(struct runtime_fixture *f, uint64_t size, bool external)
{
   VkDeviceMemory memory;
   assert(allocate(f, size, 2, external ? LOONGGPU_EXTERNAL_MEMORY_FD_TYPES : 0,
                   0, -1, NULL, &memory) == VK_SUCCESS);
   if (external) {
      int fd; assert(export_memory(f, memory, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &fd) == VK_SUCCESS);
      close(fd);
   }
   return memory;
}
static void bytes_are(const void *data, size_t size, uint8_t value)
{
   const uint8_t *bytes = data;
   for (size_t i = 0; i < size; i++) assert(bytes[i] == value);
}
static VkResult cache_range(VkDevice dev, VkDeviceMemory mem, uint64_t offset, uint64_t size, bool flush)
{
   VkMappedMemoryRange range = {.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
      .memory = mem, .offset = offset, .size = size};
   return flush ? loonggpu_FlushMappedMemoryRanges(dev, 1, &range) :
                  loonggpu_InvalidateMappedMemoryRanges(dev, 1, &range);
}
static void mapped_visibility(bool external)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = cache_init(&f);
   const size_t size = ATOM * 2 + 37;
   VkDeviceMemory mem = cached_memory(&f, size, external);
   struct loonggpu_device_memory *m = loonggpu_device_memory_from_handle(mem);
   uint8_t *visible = external ? device_bytes[0] : m->map;
   memset(visible, 0x71, m->bo->size);
   void *ptr = NULL;
   assert(loonggpu_MapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &ptr) == VK_SUCCESS);
   assert(ptr != m->map && !((uintptr_t)ptr % ATOM));
   assert(!m->bo->cpu_read_leases && !m->bo->cpu_write_lease);
   memset(ptr, 0x25, size);
   bytes_are(visible, m->bo->size, 0x71);
   void *unchanged = (void *)(uintptr_t)0x1234;
   assert(loonggpu_MapMemory(dev, mem, 0, ATOM, 0, &unchanged) == VK_ERROR_MEMORY_MAP_FAILED);
   assert(unchanged == (void *)(uintptr_t)0x1234);
   expected_access[0] = DMA_BUF_SYNC_RW;
   const size_t subpage = LOONGGPU_NON_COHERENT_ATOM_SIZE;
   assert(cache_range(dev, mem, subpage, subpage, true) == VK_SUCCESS);
   bytes_are(visible, subpage, 0x71);
   bytes_are(visible + subpage, subpage, 0x25);
   bytes_are(visible + 2 * subpage, ATOM - 2 * subpage, 0x71);
   memset((uint8_t *)ptr + subpage, 0x71, subpage);
   assert(cache_range(dev, mem, subpage, subpage, true) == VK_SUCCESS);
   memset((uint8_t *)ptr + subpage, 0x25, subpage);
   assert(cache_range(dev, mem, ATOM, ATOM, true) == VK_SUCCESS);
   bytes_are(visible, ATOM, 0x71); bytes_are(visible + ATOM, ATOM, 0x25);
   bytes_are(visible + 2 * ATOM, ATOM, 0x71);
   memset(visible, 0x98, ATOM);
   bytes_are(ptr, ATOM, 0x25);
   expected_access[0] = DMA_BUF_SYNC_READ;
   assert(cache_range(dev, mem, 0, ATOM, false) == VK_SUCCESS);
   bytes_are(ptr, ATOM, 0x98); bytes_are((uint8_t *)ptr + ATOM, size - ATOM, 0x25);
   expected_access[0] = DMA_BUF_SYNC_RW;
   assert(cache_range(dev, mem, 2 * ATOM, VK_WHOLE_SIZE, true) == VK_SUCCESS);
   bytes_are(visible + 2 * ATOM, 37, 0x25); bytes_are(visible + size, ATOM - 37, 0x71);
   memset(ptr, 0x33, size);
   unsigned ns = starts, ne = ends;
   loonggpu_UnmapMemory(dev, mem);
   assert(starts == ns && ends == ne);
   bytes_are(visible, ATOM, 0x98); bytes_are(visible + ATOM, ATOM + 37, 0x25);
   assert(cache_range(dev, mem, 0, ATOM, true) == VK_ERROR_UNKNOWN);
   assert(!m->bo->cpu_read_leases && !m->bo->cpu_write_lease);
   loonggpu_FreeMemory(dev, mem, NULL); memory_finish(&f, before); active = NULL;
   printf("PASS %s noncoherent visibility: exact flush/invalidate, tail, canaries, unmap and no persistent lease\n", external ? "exporter" : "native");
}
static void mapped_ranges(void)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = cache_init(&f);
   VkDeviceMemory mem = cached_memory(&f, ATOM * 3, true); void *ptr;
   assert(loonggpu_MapMemory(dev, mem, ATOM, ATOM, 0, &ptr) == VK_SUCCESS);
   memset(ptr, 0x3d, ATOM); memset(device_bytes[0], 0x62, ATOM * 3);
   expected_access[0] = DMA_BUF_SYNC_RW;
   assert(cache_range(dev, mem, ATOM, VK_WHOLE_SIZE, true) == VK_SUCCESS);
   bytes_are(device_bytes[0], ATOM, 0x62); bytes_are(device_bytes[0] + ATOM, ATOM, 0x3d);
   bytes_are(device_bytes[0] + ATOM * 2, ATOM, 0x62);
   expected_access[0] = DMA_BUF_SYNC_READ;
   memset(device_bytes[0] + ATOM, 0x81, ATOM);
   assert(cache_range(dev, mem, ATOM, VK_WHOLE_SIZE, false) == VK_SUCCESS);
   bytes_are(ptr, ATOM, 0x81);
   const uint64_t invalid[][2] = {{0, ATOM}, {ATOM + 1, ATOM - 1}, {ATOM, ATOM - 1},
      {ATOM * 2, 1}, {ATOM, UINT64_MAX - 1}, {UINT64_MAX - 1, ATOM}};
   unsigned ns = starts;
   assert(cache_range(dev, mem, ATOM, 0, true) == VK_SUCCESS);
   assert(cache_range(dev, mem, ATOM, 0, false) == VK_SUCCESS);
   assert(starts == ns);
   for (unsigned i = 0; i < ARRAY_SIZE(invalid); i++) {
      assert(cache_range(dev, mem, invalid[i][0], invalid[i][1], true) == VK_ERROR_UNKNOWN);
      assert(cache_range(dev, mem, invalid[i][0], invalid[i][1], false) == VK_ERROR_UNKNOWN);
   }
   VkMappedMemoryRange ranges[2] = {
      {.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = mem, .offset = ATOM, .size = ATOM},
      {.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = mem, .offset = ATOM + 1, .size = ATOM - 1},
   };
   memset(ptr, 0x16, ATOM);
   assert(loonggpu_FlushMappedMemoryRanges(dev, 2, ranges) == VK_ERROR_UNKNOWN);
   assert(loonggpu_InvalidateMappedMemoryRanges(dev, 2, ranges) == VK_ERROR_UNKNOWN);
   bytes_are(device_bytes[0] + ATOM, ATOM, 0x81); bytes_are(ptr, ATOM, 0x16);
   assert(starts == ns);
   loonggpu_UnmapMemory(dev, mem);
   void *unchanged = (void *)(uintptr_t)0x1234;
   assert(loonggpu_MapMemory(dev, mem, ATOM * 3, 1, 0, &unchanged) == VK_ERROR_MEMORY_MAP_FAILED);
   assert(loonggpu_MapMemory(dev, mem, 0, UINT64_MAX - 1, 0, &unchanged) == VK_ERROR_MEMORY_MAP_FAILED);
   assert(loonggpu_MapMemory(dev, mem, 0, 0, 0, &unchanged) == VK_ERROR_MEMORY_MAP_FAILED);
   assert(loonggpu_MapMemory(dev, mem, 0, ATOM, 1, &unchanged) == VK_ERROR_MEMORY_MAP_FAILED);
   assert(unchanged == (void *)(uintptr_t)0x1234);
   assert(loonggpu_MapMemory(dev, mem, ATOM, ATOM - 1, 0, &ptr) == VK_SUCCESS);
   assert(cache_range(dev, mem, ATOM, VK_WHOLE_SIZE, true) == VK_ERROR_UNKNOWN);
   loonggpu_FreeMemory(dev, mem, NULL); memory_finish(&f, before); active = NULL;
   puts("PASS mapped ranges: partial WHOLE_SIZE, atom rules, overflow, whole-list validation and invalid map preservation");
}
static void mapped_aliases(void)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = cache_init(&f);
   VkDeviceMemory a = cached_memory(&f, ATOM * 2, true), b;
   int fd; assert(export_memory(&f, a, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &fd) == VK_SUCCESS);
   /* Native Vulkan DMA-BUFs can be reimported with the exported type. */
   for (unsigned type = 0; type < 2; type++) {
      VkDeviceMemory source, imported;
      int native_fd;
      assert(allocate(&f, ATOM * 2, type, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                      0, -1, NULL, &source) == VK_SUCCESS);
      assert(export_memory(&f, source, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &native_fd) == VK_SUCCESS);
      assert(allocate(&f, ATOM * 2, type, 0, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                      native_fd, NULL, &imported) == VK_SUCCESS);
      assert_closed(native_fd);
      assert(loonggpu_device_memory_from_handle(source)->bo == loonggpu_device_memory_from_handle(imported)->bo);
      loonggpu_FreeMemory(dev, imported, NULL);
      loonggpu_FreeMemory(dev, source, NULL);
   }
   assert(allocate(&f, ATOM * 2, 2, 0, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, NULL, &b) == VK_SUCCESS);
   assert_closed(fd);
   struct loonggpu_device_memory *ma = loonggpu_device_memory_from_handle(a), *mb = loonggpu_device_memory_from_handle(b);
   assert(ma->bo == mb->bo && ma->map == mb->map);
   void *pa, *pb;
   assert(loonggpu_MapMemory(dev, a, 0, VK_WHOLE_SIZE, 0, &pa) == VK_SUCCESS);
   assert(loonggpu_MapMemory(dev, b, 0, VK_WHOLE_SIZE, 0, &pb) == VK_SUCCESS);
   assert(pa != pb && pa != ma->map && pb != ma->map);
   memset(pa, 0x23, ATOM * 2); memset(pb, 0x45, ATOM * 2);
   expected_access[0] = DMA_BUF_SYNC_RW;
   assert(cache_range(dev, a, 0, ATOM, true) == VK_SUCCESS);
   assert(cache_range(dev, b, ATOM, ATOM, true) == VK_SUCCESS);
   bytes_are(device_bytes[0], ATOM, 0x23); bytes_are(device_bytes[0] + ATOM, ATOM, 0x45);
   bytes_are(pa, ATOM * 2, 0x23); bytes_are(pb, ATOM * 2, 0x45);
   expected_access[0] = DMA_BUF_SYNC_READ;
   assert(cache_range(dev, a, ATOM, ATOM, false) == VK_SUCCESS);
   bytes_are(pa, ATOM, 0x23); bytes_are((uint8_t *)pa + ATOM, ATOM, 0x45);
   loonggpu_FreeMemory(dev, a, NULL);
   assert(cache_range(dev, b, 0, ATOM, false) == VK_SUCCESS);
   bytes_are(pb, ATOM, 0x23);
   loonggpu_FreeMemory(dev, b, NULL); memory_finish(&f, before); active = NULL;
   puts("PASS cached aliases: generic type rejection, FD ownership, independent caches and disjoint publication");
}
static void mapped_allocators(void)
{
   for (unsigned custom = 0; custom < 2; custom++) {
      unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = cache_init(&f);
      struct allocation_owner owner = {0};
      VkAllocationCallbacks cb = {.pUserData = &owner, .pfnAllocation = memory_alloc,
         .pfnReallocation = memory_realloc, .pfnFree = memory_free};
      VkAllocationCallbacks saved = f.device->vk.alloc;
      if (!custom) f.device->vk.alloc = cb;
      VkDeviceMemory mem;
      assert(allocate(&f, ATOM, 2, 0, 0, -1, custom ? &cb : NULL, &mem) == VK_SUCCESS);
      assert(owner.live == 1);
      /* Caller callback storage is not owned by VkDeviceMemory. */
      VkAllocationCallbacks free_cb = cb; cb.pUserData = NULL;
      void *ptr = (void *)(uintptr_t)0x1234;
      owner.fail_at = owner.calls + 1;
      assert(loonggpu_MapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &ptr) == VK_ERROR_OUT_OF_HOST_MEMORY);
      struct loonggpu_device_memory *m = loonggpu_device_memory_from_handle(mem);
      assert(ptr == (void *)(uintptr_t)0x1234 && !m->host_mapped && !m->host_cache && owner.live == 1);
      owner.fail_at = 0;
      assert(loonggpu_MapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &ptr) == VK_SUCCESS);
      assert(owner.live == 2 && !((uintptr_t)ptr % ATOM));
      memset(ptr, 0x6a, ATOM); unsigned calls = owner.calls;
      loonggpu_UnmapMemory(dev, mem);
      assert(loonggpu_MapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &ptr) == VK_SUCCESS);
      assert(owner.calls == calls); bytes_are(ptr, ATOM, 0x6a);
      loonggpu_FreeMemory(dev, mem, custom ? &free_cb : NULL); assert(!owner.live);
      f.device->vk.alloc = saved; memory_finish(&f, before); active = NULL;
   }
   puts("PASS mapped allocators: saved callbacks, page alignment, lazy OOM rollback, reuse and exact final free");
}
static void mapped_failures(unsigned mode, bool flush)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = cache_init(&f);
   VkDeviceMemory mem = cached_memory(&f, ATOM, true); void *ptr;
   struct loonggpu_device_memory *m = loonggpu_device_memory_from_handle(mem);
   assert(loonggpu_MapMemory(dev, mem, 0, ATOM, 0, &ptr) == VK_SUCCESS);
   memset(ptr, 0x12, ATOM); memset(m->map, 0x34, ATOM); memset(device_bytes[0], 0x56, ATOM);
   expected_access[0] = flush ? DMA_BUF_SYNC_RW : DMA_BUF_SYNC_READ;
   if (mode == 0) start_fail = 1;
   if (mode == 1) export_error = ENOMEM;
   if (mode == 2) end_fail = 1;
   if (mode == 3) lose_on_start = true;
   VkResult result = cache_range(dev, mem, 0, ATOM, flush);
   assert(result == (mode < 2 ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_ERROR_UNKNOWN));
   bytes_are(device_bytes[0], ATOM, 0x56);
   if (mode != 2) bytes_are(ptr, ATOM, 0x12);
   else if (!flush) bytes_are(ptr, ATOM, 0x56);
   if (mode < 2) bytes_are(m->map, ATOM, 0x34);
   if (mode == 3) bytes_are(m->map, ATOM, 0x56);
   assert(starts == (mode == 1 ? 0 : 1) && ends == (mode >= 2 ? 1 : 0));
   if (mode == 2) {
      assert(f.core.ws->failed_cpu_leases && loonggpu_winsys_error(f.core.ws));
      assert(cache_range(dev, mem, 0, ATOM, flush) == VK_ERROR_UNKNOWN);
   } else assert(!m->bo->cpu_write_lease && !m->bo->cpu_read_leases);
   loonggpu_FreeMemory(dev, mem, NULL); memory_finish(&f, before); active = NULL;
   printf("PASS %s failure mode %u: result, visibility, lease and FD lifetime\n", flush ? "flush" : "invalidate", mode);
}
struct range_thread { VkDevice dev; VkDeviceMemory mem; VkResult result; };
static void *mapped_wait_thread(void *arg)
{
   struct range_thread *t = arg;
   t->result = cache_range(t->dev, t->mem, 0, ATOM, true); return NULL;
}
static void mapped_wait_loss(bool common)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = cache_init(&f);
   VkDeviceMemory mem = cached_memory(&f, ATOM, true); VkBuffer buf = cache_buffer(dev, mem); void *ptr;
   assert(loonggpu_MapMemory(dev, mem, 0, ATOM, 0, &ptr) == VK_SUCCESS);
   memset(ptr, 0x19, ATOM);
   struct loonggpu_resource_view key = view(f.core.ws, loonggpu_buffer_from_handle(buf)->va);
   key.access = LOONGGPU_RESOURCE_ACCESS_WRITE;
   struct loonggpu_resources *hold;
   assert(!loonggpu_winsys_resources_acquire(f.core.ws, &key, 1, &hold));
   struct range_thread t = {dev, mem, VK_SUCCESS}; pthread_t thread;
   assert(!pthread_create(&thread, NULL, mapped_wait_thread, &t));
   await_local_wait();
   if (common) loonggpu_winsys_set_error(f.core.ws, -EIO);
   else vk_device_set_lost(&f.device->vk, "mapped local wait loss");
   assert(!pthread_join(thread, NULL)); assert(t.result == VK_ERROR_UNKNOWN && !starts && !ends);
   bytes_are(device_bytes[0], ATOM, 0);
   assert(!loonggpu_winsys_resources_release(hold));
   loonggpu_DestroyBuffer(dev, buf, NULL); loonggpu_FreeMemory(dev, mem, NULL);
   memory_finish(&f, before); active = NULL;
   printf("PASS %s loss during local cache wait: bounded polling, no bytes published\n", common ? "common" : "runtime");
}
static void mapped_initial_loss(bool common)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = cache_init(&f);
   VkDeviceMemory mapped_mem = cached_memory(&f, ATOM, true);
   VkDeviceMemory unmapped_mem = cached_memory(&f, ATOM, true);
   void *ptr;
   assert(loonggpu_MapMemory(dev, mapped_mem, 0, ATOM, 0, &ptr) == VK_SUCCESS);
   memset(ptr, 0x29, ATOM);
   if (common) loonggpu_winsys_set_error(f.core.ws, -EIO);
   else vk_device_set_lost(&f.device->vk, "memory API boundary fixture");
   ptr = (void *)(uintptr_t)0x1234;
   assert(loonggpu_MapMemory(dev, unmapped_mem, 0, ATOM, 0, &ptr) == VK_ERROR_UNKNOWN);
   assert(ptr == (void *)(uintptr_t)0x1234);
   assert(!loonggpu_device_memory_from_handle(unmapped_mem)->host_mapped);
   assert(cache_range(dev, mapped_mem, 0, ATOM, true) == VK_ERROR_UNKNOWN);
   assert(cache_range(dev, mapped_mem, 0, ATOM, false) == VK_ERROR_UNKNOWN);
   assert(!starts && !ends);
   bytes_are(loonggpu_device_memory_from_handle(mapped_mem)->host_cache, ATOM, 0x29);
   /* Submission/wait retains its allowed DEVICE_LOST contract. */
   assert(loonggpu_DeviceWaitIdle(dev) == VK_ERROR_DEVICE_LOST);
   loonggpu_FreeMemory(dev, unmapped_mem, NULL);
   loonggpu_FreeMemory(dev, mapped_mem, NULL);
   memory_finish(&f, before); active = NULL;
   printf("PASS initial %s loss: map/cache output unchanged; wait still DEVICE_LOST\n",
          common ? "common" : "runtime");
}
static void mapped_queue(void)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = cache_init(&f);
   VkDeviceMemory mem = cached_memory(&f, ATOM, true); VkBuffer buf = cache_buffer(dev, mem); void *ptr;
   assert(loonggpu_MapMemory(dev, mem, 0, ATOM, 0, &ptr) == VK_SUCCESS);
   memset(ptr, 0x43, ATOM);
   VkCommandPool pool; VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
   assert(f.device->vk.dispatch_table.CreateCommandPool(dev, &pci, NULL, &pool) == VK_SUCCESS);
   VkCommandBuffer cmd; VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .commandBufferCount = 1};
   assert(f.device->vk.dispatch_table.AllocateCommandBuffers(dev, &ai, &cmd) == VK_SUCCESS);
   VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   assert(loonggpu_BeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
   const uint32_t payload[4] = {0x12345678, 0x98765432, 0xabcdef01, 0x10203040};
   loonggpu_CmdUpdateBuffer(cmd, buf, 64, sizeof(payload), payload);
   assert(loonggpu_EndCommandBuffer(cmd) == VK_SUCCESS);
   expected_access[0] = DMA_BUF_SYNC_RW;
   VkFence fence = runtime_fence(&f);
   VkCommandBufferSubmitInfo cb = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cmd};
   VkSubmitInfo2 submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &cb};
   assert(f.device->vk.dispatch_table.QueueSubmit2(loonggpu_queue_to_handle(&f.queues[0]), 1, &submit, fence) == VK_SUCCESS);
   assert(loonggpu_WaitForFences(dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(dev) == VK_SUCCESS);
   assert(!memcmp(device_bytes[0] + 64, payload, sizeof(payload))); bytes_are(ptr, ATOM, 0x43);
   expected_access[0] = DMA_BUF_SYNC_READ;
   assert(cache_range(dev, mem, 0, ATOM, false) == VK_SUCCESS);
   assert(!memcmp((uint8_t *)ptr + 64, payload, sizeof(payload)));
   bytes_are(ptr, 64, 0); bytes_are((uint8_t *)ptr + 80, ATOM - 80, 0);
   assert(starts == 2 && ends == 2);
   f.device->vk.dispatch_table.DestroyCommandPool(dev, pool, NULL); loonggpu_DestroyFence(dev, fence, NULL);
   loonggpu_DestroyBuffer(dev, buf, NULL); loonggpu_FreeMemory(dev, mem, NULL);
   memory_finish(&f, before); active = NULL;
   puts("PASS mapped queued update: persistent map admits real worker transfer, client observes only after invalidate");
}
static void memory_types(void)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = cache_init(&f);
   VkPhysicalDeviceMemoryProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
   loonggpu_GetPhysicalDeviceMemoryProperties2(loonggpu_physical_device_to_handle(&f.physical), &props);
   assert(props.memoryProperties.memoryTypeCount == 3);
   assert(props.memoryProperties.memoryTypes[2].propertyFlags ==
          (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT));
   VkBuffer buf = make_buffer(dev, 0); VkMemoryRequirements req;
   loonggpu_GetBufferMemoryRequirements(dev, buf, &req); assert(req.memoryTypeBits == 7);
   loonggpu_DestroyBuffer(dev, buf, NULL);
   VkDeviceMemory local, coherent;
   assert(allocate(&f, ATOM, 0, 0, 0, -1, NULL, &local) == VK_SUCCESS);
   void *ptr = (void *)(uintptr_t)0x1234;
   assert(loonggpu_MapMemory(dev, local, 0, ATOM, 0, &ptr) == VK_ERROR_MEMORY_MAP_FAILED && ptr == (void *)(uintptr_t)0x1234);
   assert(allocate(&f, ATOM, 1, 0, 0, -1, NULL, &coherent) == VK_SUCCESS);
   assert(loonggpu_MapMemory(dev, coherent, 0, ATOM, 0, &ptr) == VK_SUCCESS);
   assert(ptr == loonggpu_device_memory_from_handle(coherent)->map);
   memset(ptr, 0x21, ATOM);
   assert(cache_range(dev, coherent, 0, ATOM, true) == VK_SUCCESS);
   assert(cache_range(dev, coherent, 0, ATOM, false) == VK_SUCCESS && !starts && !ends);
   loonggpu_FreeMemory(dev, coherent, NULL); loonggpu_FreeMemory(dev, local, NULL);
   memory_finish(&f, before); active = NULL;
   puts("PASS memory properties: noncoherent type/mask, local rejection and coherent direct mapping");
}
int main(void)
{
   alarm(35); setbuf(stdout, NULL);
   memory_types(); mapped_visibility(false); mapped_visibility(true); mapped_ranges(); mapped_aliases(); mapped_allocators();
   for (unsigned mode = 0; mode < 4; mode++) { mapped_failures(mode, true); mapped_failures(mode, false); }
   mapped_wait_loss(false); mapped_wait_loss(true);
   mapped_initial_loss(false); mapped_initial_loss(true); mapped_queue();
   return 0;
}
