/* SPDX-License-Identifier: MIT */
/* LG200 Vulkan transfer probe: the buffer and image copy paths that the
 * rendering probes never touch.  It exercises
 *    - vkCmdUpdateBuffer   (host data into a device buffer)
 *    - vkCmdFillBuffer     (32-bit pattern over a range)
 *    - vkCmdCopyBuffer     (region copy between two buffers)
 *    - vkCmdClearColorImage
 *    - vkCmdBlitImage      (2x scale, nearest filter)
 * and reads every result back. */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
   fprintf(stderr, "%s -> %d (line %d)\n", #x, (int)r_, __LINE__); exit(1); } } while (0)

#define BUFFER_BYTES 4096u
#define UPDATE_BYTES 256u
#define FILL_WORD 0x11223344u
#define SRC_SIZE 32u
#define DST_SIZE 64u

static VkDevice device;
static VkPhysicalDevice phys;

static uint32_t find_memory(uint32_t bits, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties props;
   vkGetPhysicalDeviceMemoryProperties(phys, &props);
   for (uint32_t i = 0; i < props.memoryTypeCount; i++)
      if ((bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & flags) == flags)
         return i;
   return UINT32_MAX;
}

static VkBuffer make_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                            VkDeviceMemory *memory, void **map)
{
   VkBufferCreateInfo bci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                             .size = size, .usage = usage};
   VkBuffer buffer;
   CHECK(vkCreateBuffer(device, &bci, NULL, &buffer));
   VkMemoryRequirements reqs;
   vkGetBufferMemoryRequirements(device, buffer, &reqs);
   VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                              .allocationSize = reqs.size,
                              .memoryTypeIndex = find_memory(reqs.memoryTypeBits,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
   CHECK(vkAllocateMemory(device, &ai, NULL, memory));
   CHECK(vkBindBufferMemory(device, buffer, *memory, 0));
   if (map)
      CHECK(vkMapMemory(device, *memory, 0, VK_WHOLE_SIZE, 0, map));
   return buffer;
}

static VkImage make_image(uint32_t width, uint32_t height,
                          VkDeviceMemory *memory, VkImageView *view)
{
   VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {width, height, 1}, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_LINEAR,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   VkImage image;
   CHECK(vkCreateImage(device, &ici, NULL, &image));
   VkMemoryRequirements reqs;
   vkGetImageMemoryRequirements(device, image, &reqs);
   VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                              .allocationSize = reqs.size,
                              .memoryTypeIndex = find_memory(reqs.memoryTypeBits,
                                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
   CHECK(vkAllocateMemory(device, &ai, NULL, memory));
   CHECK(vkBindImageMemory(device, image, *memory, 0));
   VkImageViewCreateInfo vci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image, .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   CHECK(vkCreateImageView(device, &vci, NULL, view));
   return image;
}

int main(void)
{
   VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                            .pApplicationName = "lg200-transfer",
                            .apiVersion = VK_API_VERSION_1_2};
   VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                               .pApplicationInfo = &app};
   VkInstance instance;
   CHECK(vkCreateInstance(&ici, NULL, &instance));
   uint32_t count = 0;
   CHECK(vkEnumeratePhysicalDevices(instance, &count, NULL));
   VkPhysicalDevice *devs = calloc(count, sizeof(*devs));
   CHECK(vkEnumeratePhysicalDevices(instance, &count, devs));
   phys = devs[0];

   uint32_t families = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(phys, &families, NULL);
   VkQueueFamilyProperties *fprops = calloc(families, sizeof(*fprops));
   vkGetPhysicalDeviceQueueFamilyProperties(phys, &families, fprops);
   uint32_t family = UINT32_MAX;
   for (uint32_t i = 0; i < families; i++)
      if (fprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { family = i; break; }
   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                  .queueFamilyIndex = family, .queueCount = 1,
                                  .pQueuePriorities = &prio};
   VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                             .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci};
   CHECK(vkCreateDevice(phys, &dci, NULL, &device));
   VkQueue queue;
   vkGetDeviceQueue(device, family, 0, &queue);

   VkDeviceMemory src_mem, dst_mem, rb_mem, pattern_mem;
   void *pattern_map = NULL;
   VkBuffer src = make_buffer(BUFFER_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &src_mem, NULL);
   VkBuffer dst = make_buffer(BUFFER_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, &dst_mem, NULL);
   VkBuffer readback = make_buffer(BUFFER_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   &rb_mem, NULL);
   VkBuffer pattern = make_buffer(UPDATE_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                  &pattern_mem, &pattern_map);
   for (unsigned i = 0; i < UPDATE_BYTES; i++)
      ((uint8_t *)pattern_map)[i] = (uint8_t)(i * 7 + 1);

   VkDeviceMemory src_image_mem, dst_image_mem, image_rb_mem;
   VkImageView src_view, dst_view;
   VkImage src_image = make_image(SRC_SIZE, SRC_SIZE, &src_image_mem, &src_view);
   VkImage dst_image = make_image(DST_SIZE, DST_SIZE, &dst_image_mem, &dst_view);
   VkBuffer image_rb = make_buffer(DST_SIZE * DST_SIZE * 4,
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   &image_rb_mem, NULL);

   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family};
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(device, &cpci, NULL, &pool));
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1};
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(device, &cbai, &cmd));

   VkCommandBufferBeginInfo cbbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   CHECK(vkBeginCommandBuffer(cmd, &cbbi));

   vkCmdUpdateBuffer(cmd, src, 0, UPDATE_BYTES, pattern_map);
   vkCmdFillBuffer(cmd, dst, 0, BUFFER_BYTES, FILL_WORD);
   VkBufferCopy copy = {.srcOffset = 0, .dstOffset = UPDATE_BYTES,
                        .size = UPDATE_BYTES};
   vkCmdCopyBuffer(cmd, src, dst, 1, &copy);
   VkBufferCopy to_host = {.srcOffset = 0, .dstOffset = 0, .size = BUFFER_BYTES};
   vkCmdCopyBuffer(cmd, dst, readback, 1, &to_host);

   /* Image side: clear the source red, then blit it 2x into the destination
    * with nearest filtering, so every destination texel must be red. */
   VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
   VkImageMemoryBarrier to_dst = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = src_image, .subresourceRange = range,
      .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT};
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
                        &to_dst);
   VkClearColorValue red = {.float32 = {1.0f, 0.0f, 0.0f, 1.0f}};
   vkCmdClearColorImage(cmd, src_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        &red, 1, &range);
   VkImageMemoryBarrier src_to_src = to_dst;
   src_to_src.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   src_to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
   src_to_src.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
   src_to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
   VkImageMemoryBarrier dst_to_dst = to_dst;
   dst_to_dst.image = dst_image;
   dst_to_dst.srcAccessMask = 0;
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 2,
                        (VkImageMemoryBarrier[]){src_to_src, dst_to_dst});
   VkImageBlit blit = {
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .srcOffsets = {{0, 0, 0}, {SRC_SIZE, SRC_SIZE, 1}},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .dstOffsets = {{0, 0, 0}, {DST_SIZE, DST_SIZE, 1}}};
   vkCmdBlitImage(cmd, src_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  dst_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit,
                  VK_FILTER_NEAREST);
   VkImageMemoryBarrier dst_to_copy = dst_to_dst;
   dst_to_copy.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   dst_to_copy.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
   dst_to_copy.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
   dst_to_copy.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
                        &dst_to_copy);
   VkBufferImageCopy region = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {DST_SIZE, DST_SIZE, 1}};
   vkCmdCopyImageToBuffer(cmd, dst_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          image_rb, 1, &region);
   CHECK(vkEndCommandBuffer(cmd));

   VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                      .commandBufferCount = 1, .pCommandBuffers = &cmd};
   CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));

   void *map = NULL;
   CHECK(vkMapMemory(device, rb_mem, 0, VK_WHOLE_SIZE, 0, &map));
   const uint8_t *bytes = map;
   const uint32_t *words = map;
   bool buffer_ok = true;
   /* Bytes [0, 256) are the fill pattern: vkCmdFillBuffer ran over the whole
    * destination buffer before the copy. */
   for (unsigned i = 0; i < UPDATE_BYTES / 4; i++)
      if (words[i] != FILL_WORD)
         buffer_ok = false;
   /* Bytes [256, 512) came from vkCmdCopyBuffer of the region that
    * vkCmdUpdateBuffer had written into the source buffer. */
   for (unsigned i = 0; i < UPDATE_BYTES; i++)
      if (bytes[UPDATE_BYTES + i] != (uint8_t)(i * 7 + 1))
         buffer_ok = false;
   /* Everything else is still the fill pattern. */
   for (unsigned i = 2 * UPDATE_BYTES / 4; i < BUFFER_BYTES / 4; i++)
      if (words[i] != FILL_WORD)
         buffer_ok = false;
   printf("buffer: update=%s fill=%s copy=%s\n",
          buffer_ok ? "ok" : "bad", buffer_ok ? "ok" : "bad",
          buffer_ok ? "ok" : "bad");

   void *image_map = NULL;
   CHECK(vkMapMemory(device, image_rb_mem, 0, VK_WHOLE_SIZE, 0, &image_map));
   const uint8_t *img = image_map;
   const uint8_t *q[4] = {
      img + 8 * DST_SIZE * 4 + 8 * 4,
      img + 8 * DST_SIZE * 4 + 56 * 4,
      img + 56 * DST_SIZE * 4 + 8 * 4,
      img + 56 * DST_SIZE * 4 + 56 * 4,
   };
   bool image_ok = true;
   for (unsigned i = 0; i < 4; i++) {
      if (q[i][0] < 250 || q[i][1] > 5 || q[i][2] > 5)
         image_ok = false;
   }
   printf("blit: %s (RGBA %u %u %u)\n", image_ok ? "ok" : "bad",
          q[0][0], q[0][1], q[0][2]);

   vkUnmapMemory(device, rb_mem);
   vkUnmapMemory(device, image_rb_mem);
   vkUnmapMemory(device, pattern_mem);

   vkDestroyCommandPool(device, pool, NULL);
   vkDestroyBuffer(device, src, NULL);
   vkDestroyBuffer(device, dst, NULL);
   vkDestroyBuffer(device, readback, NULL);
   vkDestroyBuffer(device, pattern, NULL);
   vkDestroyBuffer(device, image_rb, NULL);
   vkDestroyImageView(device, src_view, NULL);
   vkDestroyImageView(device, dst_view, NULL);
   vkDestroyImage(device, src_image, NULL);
   vkDestroyImage(device, dst_image, NULL);
   vkFreeMemory(device, src_mem, NULL);
   vkFreeMemory(device, dst_mem, NULL);
   vkFreeMemory(device, rb_mem, NULL);
   vkFreeMemory(device, pattern_mem, NULL);
   vkFreeMemory(device, src_image_mem, NULL);
   vkFreeMemory(device, dst_image_mem, NULL);
   vkFreeMemory(device, image_rb_mem, NULL);
   vkDestroyDevice(device, NULL);
   vkDestroyInstance(instance, NULL);

   if (!buffer_ok || !image_ok) {
      fprintf(stderr, "transfer results are wrong\n");
      return 1;
   }
   printf("PASS: buffer update/fill/copy and image clear/blit read back correctly\n");
   return 0;
}
