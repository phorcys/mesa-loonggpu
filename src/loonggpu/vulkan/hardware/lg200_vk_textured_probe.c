/* SPDX-License-Identifier: MIT */
/* LG200 Vulkan textured draw probe: linear 2x2 image upload, sampler, combined
 * image-sampler descriptor set, sampled triangle and a readback of the four
 * texel quadrants.  This is the descriptor/image path the solid triangle probe
 * never exercised.
 *
 * The probe is also the regression test for two vertex-stage fixes: the
 * gl_PerVertex block lowering used to export its unwritten members
 * (COL0/COL1/FOGC) and consume varying windows, and the application's store
 * order put the varying window before the position window.  The driver now
 * drops stores the shader never declared written and emits non-position stores
 * after the position store, which makes the four texels read back correctly. */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "shaders/textured.vert.h"
#include "shaders/textured.frag.h"

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
   fprintf(stderr, "%s -> %d (line %d)\n", #x, (int)r_, __LINE__); exit(1); } } while (0)

#define WIDTH 64
#define HEIGHT 64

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

static void make_buffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host,
                        VkBuffer *buffer, VkDeviceMemory *memory, void **map)
{
   VkBufferCreateInfo bci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                             .size = size, .usage = usage};
   CHECK(vkCreateBuffer(device, &bci, NULL, buffer));
   VkMemoryRequirements reqs;
   vkGetBufferMemoryRequirements(device, *buffer, &reqs);
   VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                              .allocationSize = reqs.size,
                              .memoryTypeIndex = find_memory(
                                 reqs.memoryTypeBits,
                                 host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                                      : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
   if (ai.memoryTypeIndex == UINT32_MAX) {
      fprintf(stderr, "no memory type\n");
      exit(1);
   }
   CHECK(vkAllocateMemory(device, &ai, NULL, memory));
   CHECK(vkBindBufferMemory(device, *buffer, *memory, 0));
   if (map)
      CHECK(vkMapMemory(device, *memory, 0, VK_WHOLE_SIZE, 0, map));
}

int main(void)
{
   VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                            .pApplicationName = "lg200-textured",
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

   /* 2x2 sampled image: red, green / blue, white in BGRA memory order. */
   VkImageCreateInfo tci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .extent = {2, 2, 1}, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_LINEAR,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   VkImage texture;
   CHECK(vkCreateImage(device, &tci, NULL, &texture));
   VkMemoryRequirements treqs;
   vkGetImageMemoryRequirements(device, texture, &treqs);
   VkMemoryAllocateInfo tai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                               .allocationSize = treqs.size,
                               .memoryTypeIndex = find_memory(treqs.memoryTypeBits,
                                                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
   VkDeviceMemory texture_memory;
   CHECK(vkAllocateMemory(device, &tai, NULL, &texture_memory));
   CHECK(vkBindImageMemory(device, texture, texture_memory, 0));
   VkImageViewCreateInfo tvi = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = texture, .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkImageView texture_view;
   CHECK(vkCreateImageView(device, &tvi, NULL, &texture_view));

   VkSamplerCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .maxLod = 0.0f,
   };
   VkSampler sampler;
   CHECK(vkCreateSampler(device, &sci, NULL, &sampler));

   /* Upload buffer with the four texels. */
   VkBuffer upload;
   VkDeviceMemory upload_memory;
   void *upload_map = NULL;
   make_buffer(16, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true, &upload,
               &upload_memory, &upload_map);
   const uint32_t texels[4] = {0xffff0000u, 0xff00ff00u, 0xff0000ffu, 0xffffffffu};
   memcpy(upload_map, texels, sizeof(texels));

   /* 64x64 render target. */
   VkImageCreateInfo rci = tci;
   rci.extent = (VkExtent3D){WIDTH, HEIGHT, 1};
   rci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
   VkImage target;
   CHECK(vkCreateImage(device, &rci, NULL, &target));
   VkMemoryRequirements rreqs;
   vkGetImageMemoryRequirements(device, target, &rreqs);
   VkMemoryAllocateInfo rai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                               .allocationSize = rreqs.size,
                               .memoryTypeIndex = find_memory(rreqs.memoryTypeBits,
                                                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
   VkDeviceMemory target_memory;
   CHECK(vkAllocateMemory(device, &rai, NULL, &target_memory));
   CHECK(vkBindImageMemory(device, target, target_memory, 0));
   VkImageViewCreateInfo rvi = tvi;
   rvi.image = target;
   VkImageView target_view;
   CHECK(vkCreateImageView(device, &rvi, NULL, &target_view));

   /* Vertex buffer: x, y, u, v; screen-covering triangle. */
   const float vertices[12] = {
      -1.0f, -1.0f, 0.0f, 0.0f,
       3.0f, -1.0f, 2.0f, 0.0f,
      -1.0f,  3.0f, 0.0f, 2.0f,
   };
   VkBuffer vbuf;
   VkDeviceMemory vbuf_memory;
   void *vbuf_map = NULL;
   make_buffer(sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, true, &vbuf,
               &vbuf_memory, &vbuf_map);
   memcpy(vbuf_map, vertices, sizeof(vertices));

   VkBuffer readback;
   VkDeviceMemory readback_memory;
   void *readback_map = NULL;
   make_buffer(WIDTH * HEIGHT * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true,
               &readback, &readback_memory, &readback_map);

   /* Descriptor set: one combined image sampler. */
   VkDescriptorSetLayoutBinding binding = {
      .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1, .pBindings = &binding};
   VkDescriptorSetLayout set_layout;
   CHECK(vkCreateDescriptorSetLayout(device, &dslci, NULL, &set_layout));
   VkDescriptorPoolSize pool_size = {
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1};
   VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &pool_size};
   VkDescriptorPool desc_pool;
   CHECK(vkCreateDescriptorPool(device, &dpci, NULL, &desc_pool));
   VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = desc_pool, .descriptorSetCount = 1, .pSetLayouts = &set_layout};
   VkDescriptorSet desc_set;
   CHECK(vkAllocateDescriptorSets(device, &dsai, &desc_set));
   VkDescriptorImageInfo image_info = {
      .sampler = sampler, .imageView = texture_view,
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
   VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = desc_set, .dstBinding = 0, .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &image_info};
   vkUpdateDescriptorSets(device, 1, &write, 0, NULL);

   /* Render pass and pipeline. */
   VkAttachmentDescription att = {
      .format = VK_FORMAT_B8G8R8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
   VkAttachmentReference ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
   VkSubpassDescription sub = {.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
                               .colorAttachmentCount = 1, .pColorAttachments = &ref};
   VkRenderPassCreateInfo rpci = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
                                  .attachmentCount = 1, .pAttachments = &att,
                                  .subpassCount = 1, .pSubpasses = &sub};
   VkRenderPass render_pass;
   CHECK(vkCreateRenderPass(device, &rpci, NULL, &render_pass));
   VkFramebufferCreateInfo fbci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = render_pass, .attachmentCount = 1, .pAttachments = &target_view,
      .width = WIDTH, .height = HEIGHT, .layers = 1};
   VkFramebuffer framebuffer;
   CHECK(vkCreateFramebuffer(device, &fbci, NULL, &framebuffer));

   VkShaderModuleCreateInfo vsci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(textured_vert_spv), .pCode = textured_vert_spv};
   VkShaderModule vs;
   CHECK(vkCreateShaderModule(device, &vsci, NULL, &vs));
   VkShaderModuleCreateInfo fsci = vsci;
   fsci.codeSize = sizeof(textured_frag_spv);
   fsci.pCode = textured_frag_spv;
   VkShaderModule fs;
   CHECK(vkCreateShaderModule(device, &fsci, NULL, &fs));

   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &set_layout};
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(device, &plci, NULL, &layout));

   VkPipelineShaderStageCreateInfo stages[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"}};
   VkVertexInputBindingDescription vib = {0, 16, VK_VERTEX_INPUT_RATE_VERTEX};
   VkVertexInputAttributeDescription via[1] = {
      {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0}};
   VkPipelineVertexInputStateCreateInfo vin = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vib,
      .vertexAttributeDescriptionCount = 1, .pVertexAttributeDescriptions = via};
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
   VkViewport viewport = {0, 0, WIDTH, HEIGHT, 0, 1};
   VkRect2D scissor = {{0, 0}, {WIDTH, HEIGHT}};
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
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
   VkPipelineColorBlendAttachmentState ba = {.colorWriteMask = 0xf};
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &ba};
   VkGraphicsPipelineCreateInfo gpci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 2, .pStages = stages,
      .pVertexInputState = &vin, .pInputAssemblyState = &ia,
      .pViewportState = &vp, .pRasterizationState = &raster,
      .pMultisampleState = &ms, .pColorBlendState = &cb,
      .layout = layout, .renderPass = render_pass, .subpass = 0};
   VkPipeline pipeline;
   CHECK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, NULL, &pipeline));

   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family};
   VkCommandPool cmd_pool;
   CHECK(vkCreateCommandPool(device, &cpci, NULL, &cmd_pool));
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cmd_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1};
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(device, &cbai, &cmd));

   VkCommandBufferBeginInfo cbbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   CHECK(vkBeginCommandBuffer(cmd, &cbbi));

   VkImageMemoryBarrier to_dst = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = texture,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT};
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
                        &to_dst);
   VkBufferImageCopy region = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {2, 2, 1}};
   vkCmdCopyBufferToImage(cmd, upload, texture, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          1, &region);
   VkImageMemoryBarrier to_sample = to_dst;
   to_sample.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   to_sample.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
   to_sample.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
   to_sample.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL,
                        1, &to_sample);

   VkClearValue clear = {.color = {{0.0f, 0.0f, 0.0f, 1.0f}}};
   VkRenderPassBeginInfo rpbi = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = render_pass, .framebuffer = framebuffer,
      .renderArea = {{0, 0}, {WIDTH, HEIGHT}},
      .clearValueCount = 1, .pClearValues = &clear};
   vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1,
                           &desc_set, 0, NULL);
   VkBuffer vbufs[1] = {vbuf};
   VkDeviceSize offsets[1] = {0};
   vkCmdBindVertexBuffers(cmd, 0, 1, vbufs, offsets);
   vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdEndRenderPass(cmd);

   VkBufferImageCopy to_readback = region;
   to_readback.imageExtent = (VkExtent3D){WIDTH, HEIGHT, 1};
   vkCmdCopyImageToBuffer(cmd, target, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          readback, 1, &to_readback);
   CHECK(vkEndCommandBuffer(cmd));

   VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                      .commandBufferCount = 1, .pCommandBuffers = &cmd};
   CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));

   const uint8_t *pixels = readback_map;
   const uint8_t *red = pixels + 8 * WIDTH * 4 + 8 * 4;
   const uint8_t *green = pixels + 8 * WIDTH * 4 + 40 * 4;
   const uint8_t *blue = pixels + 40 * WIDTH * 4 + 8 * 4;
   const uint8_t *white = pixels + 40 * WIDTH * 4 + 40 * 4;
   printf("red   bgra %u %u %u %u\n", red[0], red[1], red[2], red[3]);
   printf("green bgra %u %u %u %u\n", green[0], green[1], green[2], green[3]);
   printf("blue  bgra %u %u %u %u\n", blue[0], blue[1], blue[2], blue[3]);
   printf("white bgra %u %u %u %u\n", white[0], white[1], white[2], white[3]);
   bool ok = red[2] >= 250 && red[0] <= 5 && red[1] <= 5 &&
             green[1] >= 250 && green[0] <= 5 && green[2] <= 5 &&
             blue[0] >= 250 && blue[1] <= 5 && blue[2] <= 5 &&
             white[0] >= 250 && white[1] >= 250 && white[2] >= 250;

   vkDestroyCommandPool(device, cmd_pool, NULL);
   vkDestroyPipeline(device, pipeline, NULL);
   vkDestroyPipelineLayout(device, layout, NULL);
   vkDestroyShaderModule(device, fs, NULL);
   vkDestroyShaderModule(device, vs, NULL);
   vkDestroyFramebuffer(device, framebuffer, NULL);
   vkDestroyRenderPass(device, render_pass, NULL);
   vkDestroyDescriptorPool(device, desc_pool, NULL);
   vkDestroyDescriptorSetLayout(device, set_layout, NULL);
   vkDestroyBuffer(device, readback, NULL);
   vkFreeMemory(device, readback_memory, NULL);
   vkDestroyBuffer(device, vbuf, NULL);
   vkFreeMemory(device, vbuf_memory, NULL);
   vkDestroyBuffer(device, upload, NULL);
   vkFreeMemory(device, upload_memory, NULL);
   vkDestroyImage(device, target, NULL);
   vkFreeMemory(device, target_memory, NULL);
   vkDestroyImageView(device, target_view, NULL);
   vkDestroySampler(device, sampler, NULL);
   vkDestroyImageView(device, texture_view, NULL);
   vkDestroyImage(device, texture, NULL);
   vkFreeMemory(device, texture_memory, NULL);
   vkDestroyDevice(device, NULL);
   vkDestroyInstance(instance, NULL);

   if (!ok) {
      fprintf(stderr, "textured pixels are wrong\n");
      return 1;
   }
   printf("PASS: sampled texture through a combined image sampler\n");
   return 0;
}
