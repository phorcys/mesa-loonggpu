/* SPDX-License-Identifier: MIT */
/* LG200 Vulkan occlusion query probe: query pool lifecycle, a query around a
 * real triangle draw (covered samples must be > 0), an empty query (0), reset
 * and availability semantics, and vkCmdCopyQueryPoolResults. */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "shaders/triangle.vert.h"
#include "shaders/triangle.frag.h"

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
   fprintf(stderr, "%s -> %d (line %d)\n", #x, (int)r_, __LINE__); return 1; } } while (0)

#define WIDTH 64
#define HEIGHT 64

static VkDevice device;

int main(int argc, char **argv)
{
   const int mixed_samples = argc == 2 && strcmp(argv[1], "--mixed-samples") == 0;
   if (argc != 1 && !mixed_samples)
      return 1;
   const VkSampleCountFlagBits samples = mixed_samples ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "lg200-query",
      .apiVersion = VK_API_VERSION_1_0,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&ici, NULL, &instance));
   uint32_t count = 0;
   CHECK(vkEnumeratePhysicalDevices(instance, &count, NULL));
   VkPhysicalDevice *devs = calloc(count, sizeof(*devs));
   CHECK(vkEnumeratePhysicalDevices(instance, &count, devs));
   VkPhysicalDevice phys = devs[0];

   uint32_t families = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(phys, &families, NULL);
   VkQueueFamilyProperties *fprops = calloc(families, sizeof(*fprops));
   vkGetPhysicalDeviceQueueFamilyProperties(phys, &families, fprops);
   uint32_t family = UINT32_MAX;
   for (uint32_t i = 0; i < families; i++)
      if (fprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { family = i; break; }
   if (family == UINT32_MAX) { fprintf(stderr, "no graphics family\n"); return 1; }

   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &prio,
   };
   VkPhysicalDeviceFeatures features = {.occlusionQueryPrecise = mixed_samples};
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci, .pEnabledFeatures = &features,
   };
   CHECK(vkCreateDevice(phys, &dci, NULL, &device));
   VkQueue queue;
   vkGetDeviceQueue(device, family, 0, &queue);

   VkQueryPoolCreateInfo qpci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_OCCLUSION,
      .queryCount = 2,
   };
   VkQueryPool query_pool;
   CHECK(vkCreateQueryPool(device, &qpci, NULL, &query_pool));

   /* Colour attachment, render pass, framebuffer, pipeline (linear tiling). */
   VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .extent = {WIDTH, HEIGHT, 1},
      .mipLevels = 1, .arrayLayers = 1, .samples = samples,
      .tiling = mixed_samples ? VK_IMAGE_TILING_OPTIMAL : VK_IMAGE_TILING_LINEAR,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage image;
   CHECK(vkCreateImage(device, &image_info, NULL, &image));
   VkMemoryRequirements ireqs;
   vkGetImageMemoryRequirements(device, image, &ireqs);
   VkPhysicalDeviceMemoryProperties memprops;
   vkGetPhysicalDeviceMemoryProperties(phys, &memprops);
   uint32_t itype = UINT32_MAX;
   for (uint32_t i = 0; i < memprops.memoryTypeCount; i++)
      if ((ireqs.memoryTypeBits & (1u << i)) &&
          (memprops.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
         itype = i; break;
      }
   VkMemoryAllocateInfo iai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = ireqs.size, .memoryTypeIndex = itype,
   };
   VkDeviceMemory image_memory;
   CHECK(vkAllocateMemory(device, &iai, NULL, &image_memory));
   CHECK(vkBindImageMemory(device, image, image_memory, 0));

   VkImageViewCreateInfo vci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image, .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkImageView view;
   CHECK(vkCreateImageView(device, &vci, NULL, &view));

   VkAttachmentDescription attachment = {
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .samples = samples,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
   };
   VkAttachmentReference color_ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
   VkSubpassDescription subpass = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1, .pColorAttachments = &color_ref,
   };
   VkRenderPassCreateInfo rpci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &attachment,
      .subpassCount = 1, .pSubpasses = &subpass,
   };
   VkRenderPass render_pass;
   CHECK(vkCreateRenderPass(device, &rpci, NULL, &render_pass));
   VkFramebufferCreateInfo fbci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = render_pass, .attachmentCount = 1, .pAttachments = &view,
      .width = WIDTH, .height = HEIGHT, .layers = 1,
   };
   VkFramebuffer framebuffer;
   CHECK(vkCreateFramebuffer(device, &fbci, NULL, &framebuffer));

   VkShaderModuleCreateInfo svs = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(triangle_vert_spv), .pCode = triangle_vert_spv,
   };
   VkShaderModule vs;
   CHECK(vkCreateShaderModule(device, &svs, NULL, &vs));
   VkShaderModuleCreateInfo sfs = svs;
   sfs.codeSize = sizeof(triangle_frag_spv);
   sfs.pCode = triangle_frag_spv;
   VkShaderModule fs;
   CHECK(vkCreateShaderModule(device, &sfs, NULL, &fs));

   VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(device, &plci, NULL, &layout));

   VkPipelineShaderStageCreateInfo stages[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
   };
   VkPipelineVertexInputStateCreateInfo vertex_input = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
   VkViewport viewport = {0, 0, WIDTH, HEIGHT, 0, 1};
   VkRect2D scissor = {{0, 0}, {WIDTH, HEIGHT}};
   /* This scissor is wholly inside the triangle. Every pixel contributes
    * four samples to the ordinary draw and two when sample mask 0xa is set. */
   if (mixed_samples)
      scissor = (VkRect2D){{27, 23}, {9, 7}};
   VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1, .pViewports = &viewport,
      .scissorCount = 1, .pScissors = &scissor};
   VkPipelineRasterizationStateCreateInfo raster = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
      .lineWidth = 1.0f};
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = samples};
   VkPipelineColorBlendAttachmentState ba = {.colorWriteMask = 0xf};
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &ba};
   VkGraphicsPipelineCreateInfo gpci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 2, .pStages = stages,
      .pVertexInputState = &vertex_input, .pInputAssemblyState = &ia,
      .pViewportState = &vp, .pRasterizationState = &raster,
      .pMultisampleState = &ms, .pColorBlendState = &cb,
      .layout = layout, .renderPass = render_pass, .subpass = 0};
   VkPipeline pipeline;
   CHECK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, NULL, &pipeline));

   VkPipeline masked = VK_NULL_HANDLE;
   VkSampleMask mask = 0xa;
   if (mixed_samples) {
      ms.pSampleMask = &mask;
      CHECK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, NULL, &masked));
   }

   /* Results buffer, host visible. */
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 64, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
   VkBuffer results;
   CHECK(vkCreateBuffer(device, &bci, NULL, &results));
   VkMemoryRequirements breqs;
   vkGetBufferMemoryRequirements(device, results, &breqs);
   uint32_t btype = UINT32_MAX;
   for (uint32_t i = 0; i < memprops.memoryTypeCount; i++)
      if ((breqs.memoryTypeBits & (1u << i)) &&
          (memprops.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
         btype = i; break;
      }
   VkMemoryAllocateInfo bai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = breqs.alignment + breqs.size, .memoryTypeIndex = btype};
   VkDeviceMemory results_memory;
   CHECK(vkAllocateMemory(device, &bai, NULL, &results_memory));
   CHECK(vkBindBufferMemory(device, results, results_memory, breqs.alignment));
   void *map;
   CHECK(vkMapMemory(device, results_memory, 0, VK_WHOLE_SIZE, 0, &map));
   memset(map, 0xa5, bai.allocationSize);
   VkMappedMemoryRange range = {.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
      .memory = results_memory, .size = VK_WHOLE_SIZE};
   CHECK(vkFlushMappedMemoryRanges(device, 1, &range));

   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = family};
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
   vkCmdResetQueryPool(cmd, query_pool, 0, 2);
   VkClearValue clear = {.color = {{1.0f, 0.0f, 0.0f, 1.0f}}};
   VkRenderPassBeginInfo rpbi = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = render_pass, .framebuffer = framebuffer,
      .renderArea = {{0, 0}, {WIDTH, HEIGHT}},
      .clearValueCount = 1, .pClearValues = &clear};
   vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   vkCmdBeginQuery(cmd, query_pool, 0, mixed_samples ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
   vkCmdDraw(cmd, 3, 1, 0, 0);
   if (mixed_samples) {
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, masked);
      vkCmdDraw(cmd, 3, 1, 0, 0);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
      vkCmdDraw(cmd, 3, 1, 0, 0);
   }
   vkCmdEndQuery(cmd, query_pool, 0);
   /* Empty query: no draws between begin and end. */
   vkCmdBeginQuery(cmd, query_pool, 1, 0);
   vkCmdEndQuery(cmd, query_pool, 1);
   vkCmdEndRenderPass(cmd);
   vkCmdCopyQueryPoolResults(cmd, query_pool, 0, 2, results, 8, 24,
                             VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT |
                             VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
   VkMemoryBarrier host_read = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                        0, 1, &host_read, 0, NULL, 0, NULL);
   CHECK(vkEndCommandBuffer(cmd));

   VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   VkFence fence;
   CHECK(vkCreateFence(device, &fci, NULL, &fence));
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1, .pCommandBuffers = &cmd};
   CHECK(vkQueueSubmit(queue, 1, &si, fence));
   CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, 10000000000ull));

   uint64_t values[2] = {UINT64_MAX, UINT64_MAX};
   VkResult result = vkGetQueryPoolResults(device, query_pool, 0, 2,
                                           sizeof(values), values,
                                           sizeof(uint64_t),
                                           VK_QUERY_RESULT_64_BIT |
                                           VK_QUERY_RESULT_WAIT_BIT);
   if (result != VK_SUCCESS) {
      fprintf(stderr, "vkGetQueryPoolResults -> %d\n", (int)result);
      return 1;
   }
   printf("occlusion samples: triangle %llu, empty %llu\n",
          (unsigned long long)values[0], (unsigned long long)values[1]);

   CHECK(vkInvalidateMappedMemoryRanges(device, 1, &range));
   uint8_t *expected = malloc(bai.allocationSize);
   if (!expected)
      return 1;
   memset(expected, 0xa5, bai.allocationSize);
   const uint64_t available = 1;
   for (uint32_t i = 0; i < 2; i++) {
      size_t offset = breqs.alignment + 8 + i * 24;
      memcpy(expected + offset, &values[i], sizeof(values[i]));
      memcpy(expected + offset + sizeof(values[i]), &available, sizeof(available));
   }
   int ok = values[0] > 0 && values[1] == 0;
   if (mixed_samples)
      ok = ok && values[0] == 9 * 7 * (4 + 2 + 4);
   for (size_t i = 0; i < bai.allocationSize; i++) {
      if (((uint8_t *)map)[i] != expected[i]) {
         fprintf(stderr, "query copy byte %zu: expected %02x, got %02x (binding %llu)\n",
                 i, expected[i], ((uint8_t *)map)[i], (unsigned long long)breqs.alignment);
         ok = 0;
         break;
      }
   }
   free(expected);
   vkUnmapMemory(device, results_memory);
   CHECK(vkResetCommandBuffer(cmd, 0));
   CHECK(vkResetFences(device, 1, &fence));
   CHECK(vkBeginCommandBuffer(cmd, &cbbi));
   vkCmdResetQueryPool(cmd, query_pool, 0, 1);
   CHECK(vkEndCommandBuffer(cmd));
   VkSubmitInfo si2 = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1, .pCommandBuffers = &cmd};
   CHECK(vkQueueSubmit(queue, 1, &si2, fence));
   CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, 10000000000ull));
   uint64_t after_reset = UINT64_MAX;
   result = vkGetQueryPoolResults(device, query_pool, 0, 1, sizeof(after_reset),
                                  &after_reset, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT);
   printf("after reset: result %d value %llu\n", (int)result,
          (unsigned long long)after_reset);
   ok = ok && result == VK_NOT_READY;

   vkDestroyFence(device, fence, NULL);
   vkDestroyCommandPool(device, pool, NULL);
   vkDestroyBuffer(device, results, NULL);
   vkFreeMemory(device, results_memory, NULL);
   vkDestroyPipeline(device, masked, NULL);
   vkDestroyPipeline(device, pipeline, NULL);
   vkDestroyPipelineLayout(device, layout, NULL);
   vkDestroyShaderModule(device, fs, NULL);
   vkDestroyShaderModule(device, vs, NULL);
   vkDestroyFramebuffer(device, framebuffer, NULL);
   vkDestroyRenderPass(device, render_pass, NULL);
   vkDestroyImageView(device, view, NULL);
   vkDestroyImage(device, image, NULL);
   vkFreeMemory(device, image_memory, NULL);
   vkDestroyQueryPool(device, query_pool, NULL);
   vkDestroyDevice(device, NULL);
   vkDestroyInstance(instance, NULL);

   if (!ok) { fprintf(stderr, "query results are wrong\n"); return 1; }
   printf("PASS: occlusion query around a triangle, empty query, copy and reset\n");
   return 0;
}
