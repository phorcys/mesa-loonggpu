/* SPDX-License-Identifier: MIT */
/* Core 1.0 surface that needs no GPU work: instance layer enumeration and
 * buffer views.  Buffers and memory come from the real ICD/DRM-model path. */
#include <stdlib.h>
#define LOONGGPU_TEST_CPU_ACCESS
#include "test_loonggpu_memory_fd.c"

static void sync2_contract(void)
{
   unsigned before = fd_count(); struct runtime_fixture f; memory_init(&f);
   struct loonggpu_physical_device *pdev =
      container_of(f.device->vk.physical, struct loonggpu_physical_device, vk);
   assert(loonggpu_device_extensions.KHR_synchronization2);
   /* The model physical device has no features by default. Exercise both
    * query structures with the supported feature populated as on hardware. */
   pdev->vk.supported_features.synchronization2 = true;
   VkPhysicalDeviceSynchronization2Features sync2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES};
   VkPhysicalDeviceVulkan13Features core13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
   VkPhysicalDeviceFeatures2 info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &sync2};
   loonggpu_GetPhysicalDeviceFeatures2(loonggpu_physical_device_to_handle(pdev), &info);
   info.pNext = &core13;
   loonggpu_GetPhysicalDeviceFeatures2(loonggpu_physical_device_to_handle(pdev), &info);
   assert(core13.synchronization2 && sync2.synchronization2);
   assert(LOONGGPU_MCS_OP_CINV == 0x8bu);
   assert((LOONGGPU_MCS_OP_CINV | (0xfu << 8)) == 0x0f8bu);       /* CINV(0xf, eop=0) */
   assert((LOONGGPU_SPEC_ICMD32_MOP_SYNC | (0xfu << 8)) == 0x0f05u); /* BPIPE reference */
   memory_finish(&f, before);
   puts("PASS synchronization2 extension and core feature queries");
}
int main(void)
{
   alarm(40); setbuf(stdout, NULL);
   unsigned before = fd_count();
   struct runtime_fixture f; memory_init(&f);
   VkDevice dev = loonggpu_device_to_handle(f.device);

   /* This driver ships no layers; the core entrypoint must still answer. */
   uint32_t count = 7;
   assert(loonggpu_EnumerateInstanceLayerProperties(&count, NULL) == VK_SUCCESS && count == 0);
   VkLayerProperties properties;
   count = 1;
   assert(loonggpu_EnumerateInstanceLayerProperties(&count, &properties) == VK_SUCCESS && count == 0);

   VkBuffer buffer;
   VkBufferCreateInfo buffer_info = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 16384, .usage = VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT};
   assert(loonggpu_CreateBuffer(dev, &buffer_info, NULL, &buffer) == VK_SUCCESS);
   VkBufferViewCreateInfo info = {.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
      .buffer = buffer, .format = VK_FORMAT_R8G8B8A8_UNORM, .offset = 0,
      .range = VK_WHOLE_SIZE};
   VkBufferView view = VK_NULL_HANDLE;
   assert(loonggpu_CreateBufferView(dev, &info, NULL, &view) == VK_SUCCESS && view);
   loonggpu_DestroyBufferView(dev, view, NULL);

   /* The high bits of a storage view's count word encode prefix and format. */
   VkBufferCreateInfo storage = buffer_info;
   storage.usage = VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;
   storage.size = ((VkDeviceSize)LOONGGPU_MAX_TEXEL_BUFFER_ELEMENTS + 1) * 4;
   VkBufferViewCreateInfo large = info;
   assert(loonggpu_CreateBuffer(dev, &storage, NULL, &large.buffer) == VK_SUCCESS);
   large.format = VK_FORMAT_B8G8R8A8_UNORM;
   large.range = storage.size - 4;
   assert(loonggpu_CreateBufferView(dev, &large, NULL, &view) == VK_SUCCESS && view);
   loonggpu_DestroyBufferView(dev, view, NULL);
   large.range = storage.size;
   assert(loonggpu_CreateBufferView(dev, &large, NULL, &view) != VK_SUCCESS && !view);
   loonggpu_DestroyBuffer(dev, large.buffer, NULL);

   /* Creation is validated, not clamped, and never returns half an object. */
   info.range = UINT64_MAX - 1;
   view = (VkBufferView)(uintptr_t)1;
   assert(loonggpu_CreateBufferView(dev, &info, NULL, &view) != VK_SUCCESS && !view);
   info.range = VK_WHOLE_SIZE;
   info.buffer = VK_NULL_HANDLE;
   view = (VkBufferView)(uintptr_t)1;
   assert(loonggpu_CreateBufferView(dev, &info, NULL, &view) != VK_SUCCESS && !view);
   info.buffer = buffer;
   info.format = VK_FORMAT_UNDEFINED;
   view = (VkBufferView)(uintptr_t)1;
   assert(loonggpu_CreateBufferView(dev, &info, NULL, &view) != VK_SUCCESS && !view);


   /* Sparse resources are not advertised, so both forms report nothing. */
   uint32_t sparse_count = 5;
   loonggpu_GetImageSparseMemoryRequirements2(dev, NULL, &sparse_count, NULL);
   assert(sparse_count == 0);
   sparse_count = 5;
   loonggpu_GetDeviceImageSparseMemoryRequirements(dev, NULL, &sparse_count, NULL);
   assert(sparse_count == 0);

   /* An ordinary buffer and its memory have no capture token. */
   struct loonggpu_buffer *bo = loonggpu_buffer_from_handle(buffer);
   VkBufferDeviceAddressInfo address_info = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = buffer};
   assert(loonggpu_GetBufferOpaqueCaptureAddress(dev, &address_info) == 0);
   VkDeviceMemoryOpaqueCaptureAddressInfo memory_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO,
      .memory = loonggpu_device_memory_to_handle(bo->memory)};
   assert(loonggpu_GetDeviceMemoryOpaqueCaptureAddress(dev, &memory_info) == 0);

   /* Rebinding without a stride preserves the last dynamic value. */
   VkCommandPool pool; VkCommandPoolCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
   assert(f.device->vk.dispatch_table.CreateCommandPool(dev, &pci, NULL, &pool) == VK_SUCCESS);
   VkCommandBuffer cmd; VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .commandBufferCount = 1};
   assert(f.device->vk.dispatch_table.AllocateCommandBuffers(dev, &ai, &cmd) == VK_SUCCESS);
   VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   VkDeviceSize offset0 = 0, stride = 4;
   assert(loonggpu_BeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
   loonggpu_CmdBindVertexBuffers2(cmd, 0, 1, &buffer, &offset0, NULL, NULL);
   assert(loonggpu_EndCommandBuffer(cmd) == VK_SUCCESS);
   assert(loonggpu_BeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
   VkDeviceSize size = 20;
   loonggpu_CmdBindVertexBuffers2(cmd, 1, 1, &buffer, &offset0, &size, &stride);
   struct loonggpu_cmd_buffer *cb = loonggpu_cmd_buffer_from_handle(cmd);
   assert(cb->vertex_buffers[1].size == size && cb->vertex_buffers[1].stride == stride);
   loonggpu_CmdBindVertexBuffers(cmd, 1, 1, &buffer, &offset0);
   assert(cb->vertex_buffers[1].size == VK_WHOLE_SIZE && cb->vertex_buffers[1].stride == stride);
   assert(loonggpu_EndCommandBuffer(cmd) == VK_SUCCESS);
   assert(loonggpu_BeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
   loonggpu_CmdBindVertexBuffers2(cmd, LOONGGPU_VERTEX_BINDINGS, 1, &buffer, &offset0, NULL, NULL);
   assert(loonggpu_EndCommandBuffer(cmd) == VK_ERROR_UNKNOWN);

   /* A timestamp write requires a query from a timestamp pool. */
   assert(loonggpu_BeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
   loonggpu_CmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               VK_NULL_HANDLE, 0);
   assert(loonggpu_EndCommandBuffer(cmd) == VK_ERROR_FEATURE_NOT_PRESENT);
   f.device->vk.dispatch_table.DestroyCommandPool(dev, pool, NULL);

   memory_finish(&f, before);
   sync2_contract();
   puts("PASS core surface: empty instance layer list, validated buffer view objects");
   return 0;
}
