/* SPDX-License-Identifier: MIT */
/* Actual Vulkan producers/destructors, common ownership and real pthreads.
 * This is a host fixture; no loader, DRM device or GPU execution is modeled
 * as a hardware acceptance result. */
#define LOONGGPU_TEST_WITH_ICD_BIND
#include "../../common/tests/test_loonggpu_frontend_bind.c"
#include "../loonggpu_buffer.c"
#include "../loonggpu_image.c"
#include "../loonggpu_descriptor.c"
#include "../loonggpu_memory.c"

static void *cpu_observers[2];
static uint64_t cpu_sizes[2];
static unsigned cpu_count;
static int descriptor_map(uint64_t size, int prot, void **map)
{
   assert(cpu_count < 2);
   FILE *backing = tmpfile();
   assert(backing && !ftruncate(fileno(backing), size));
   *map = mmap(NULL, size, prot, MAP_SHARED, fileno(backing), 0);
   cpu_observers[cpu_count] = mmap(NULL, size, PROT_READ, MAP_SHARED, fileno(backing), 0);
   assert(*map != MAP_FAILED && cpu_observers[cpu_count] != MAP_FAILED);
   cpu_sizes[cpu_count++] = size;
   assert(!fclose(backing));
   memset(*map, 0xa5, size);
   return 0;
}

static VkResult
allocate_empty_set(VkDevice device, VkDescriptorPool pool, VkDescriptorSet *set)
{
   VkDescriptorSetLayoutCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
   };
   VkDescriptorSetLayout layout;
   assert(loonggpu_CreateDescriptorSetLayout(device, &ci, NULL, &layout) == VK_SUCCESS);
   VkDescriptorSetAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &layout,
   };
   VkResult result = loonggpu_AllocateDescriptorSets(device, &ai, set);
   loonggpu_DestroyDescriptorSetLayout(device, layout, NULL);
   return result;
}

static void icd_binding(unsigned kind, bool late_error)
{
   struct loonggpu_instance instance = {0};
   instance.vk.alloc = *vk_default_allocator();
   struct loonggpu_physical_device physical = {0};
   physical.vk.instance = &instance.vk;
   struct loonggpu_vk_device core = {.ws = make_submit_ws()};
   struct loonggpu_device *device = calloc(1, sizeof(*device));
   assert(device);
   device->vk.physical = &physical.vk;
   device->vk.alloc = *vk_default_allocator();
   device->core = &core;
   vk_object_base_init(&device->vk, &device->vk.base, VK_OBJECT_TYPE_DEVICE);
   VkDevice handle = loonggpu_device_to_handle(device);
   struct loonggpu_winsys *ws = core.ws;
   ws->va_gpu_base = 0x4000000;
   cpu_count = 0;
   gem_mmap_hook = kind == 2 ? descriptor_map : cpu_map;
   VkBuffer buffer = VK_NULL_HANDLE;
   VkImage image = VK_NULL_HANDLE;
   VkDescriptorPool pool = VK_NULL_HANDLE;
   VkDeviceMemory memory = VK_NULL_HANDLE;
   struct loonggpu_resource_view views[2];
   const unsigned count = 1;
   uint32_t first_done = next_sync + 1;

   if (kind < 2) {
      VkMemoryAllocateInfo alloc = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = 16384, .memoryTypeIndex = 1,
      };
      assert(loonggpu_AllocateMemory(handle, &alloc, NULL, &memory) == VK_SUCCESS);
      if (!kind) {
         VkBufferCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = 16384, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
         };
         assert(loonggpu_CreateBuffer(handle, &info, NULL, &buffer) == VK_SUCCESS);
         assert(loonggpu_BindBufferMemory(handle, buffer, memory, 0) == VK_SUCCESS);
         views[0] = view(ws, loonggpu_buffer_from_handle(buffer)->va);
      } else {
         VkImageCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
            .extent = {1, 1, 1}, .mipLevels = 1, .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_LINEAR,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
         };
         assert(loonggpu_CreateImage(handle, &info, NULL, &image) == VK_SUCCESS);
         assert(loonggpu_BindImageMemory(handle, image, memory, 0) == VK_SUCCESS);
         views[0] = view(ws, loonggpu_image_from_handle(image)->va);
      }
      /* The real AllocateMemory mmap precedes MAP; app initialization may
       * follow Bind*Memory while GPU translation is still pending. */
      void *data = NULL;
      assert(loonggpu_MapMemory(handle, memory, 0, 16384, 0, &data) == VK_SUCCESS);
      memset(data, 0x63, 16384);
   } else {
      VkDescriptorPoolCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1,
      };
      assert(loonggpu_CreateDescriptorPool(handle, &info, NULL, &pool) == VK_SUCCESS);
      struct loonggpu_descriptor_pool *p = loonggpu_descriptor_pool_from_handle(pool);
      VkDescriptorSet set;
      assert(!p->null_page && !cpu_count);
      assert(allocate_empty_set(handle, pool, &set) == VK_SUCCESS);
      assert(p->null_page->gpu_va == loonggpu_winsys_gpu_va(ws, p->null_page->va));
      assert(p->null_page->gpu_va != p->null_page->va);
      views[0] = view(ws, p->null_page->va);
      assert(views[0].token);
      memset(p->table_map, 0x42, LOONG_DESCRIPTOR_SLOT_SIZE * 16);
      /* Common retains the CPU mapping until BO retirement. A pending GPU MAP
       * must not prevent CPU initialization or permit early backing release. */
      assert(p->null_page->map);
      assert(cpu_count == 1);
      for (uint64_t i = 0; i < cpu_sizes[0]; i++)
         assert(((const uint8_t *)cpu_observers[0])[i] == 0);
   }
   assert(!waits && next_sync == first_done + count - 1);
   for (unsigned i = 0; i < count; i++)
      assert(syncs[first_done + i].alive && !syncs[first_done + i].payload);
   struct drm_loonggpu_exec_ib ib = {.addr = views[0].va, .size_dw = 8};
   struct loonggpu_job *exec = NULL;
   assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1, NULL, 0, NULL, 0, views, count, &exec));
   assert(exec_input_count == count && !waits);
   for (unsigned i = 0; i < count; i++)
      assert(captured_exec_inputs[count - 1 - i].handle == first_done + i);

   if (!kind) loonggpu_DestroyBuffer(handle, buffer, NULL);
   else if (kind == 1) loonggpu_DestroyImage(handle, image, NULL);
   else loonggpu_DestroyDescriptorPool(handle, pool, NULL);
   if (memory) loonggpu_FreeMemory(handle, memory, NULL);
   assert(!closes && !unmaps);
   for (unsigned i = 0; i < count; i++)
      signal_job(first_done + i, late_error ? -ECANCELED : 1, 0);
   if (late_error) {
      /* -ECANCELED is a VM-local operation error: each failed bind keeps its
       * exact status and the winsys is not device-lost. */
      for (unsigned i = 0; i < count; i++)
         await_completion_observed(ws, first_done + i);
      assert(!loonggpu_winsys_error(ws));
      signal_job(exec->done, -ECANCELED, 0);
      assert(wait_retired_result(exec, 2000000000) == -ECANCELED);
      assert(!closes && !unmaps && ws->resources);
   } else {
      for (unsigned i = 0; i < count; i++) await_destroy(first_done + i);
      assert(!closes && !unmaps);
      signal_job(exec->done, 1, 0);
      assert(!wait_retired_result(exec, 2000000000));
      assert(closes == count && unmaps == count && !ws->resources);
   }
   loonggpu_job_destroy(exec);
   loonggpu_winsys_destroy(ws);
   for (unsigned i = 0; i < cpu_count; i++)
      assert(!munmap(cpu_observers[i], cpu_sizes[i]));
   vk_object_base_finish(&device->vk.base);
   free(device);
}

#ifdef LOONGGPU_TEST_WITH_COMPUTE
int async_bind_fixture_main(void);
int async_bind_fixture_main(void)
#else
int main(void)
#endif
{
   unsetenv("LOONGGPU_NULL_FILL");
   unsetenv("LOONGGPU_TEX_PITCH");
   assert(!frontend_bind_fixture_main());
   for (unsigned kind = 0; kind < 3; kind++)
      for (unsigned error = 0; error < 2; error++)
         icd_binding(kind, error);
   for (uint32_t i = 1001; i <= next_sync; i++) assert(!syncs[i].alive);
   puts("PASS: 6 actual Vulkan Buffer/Image/Descriptor async initialization, EXEC and destruction scenarios");
   return 0;
}
