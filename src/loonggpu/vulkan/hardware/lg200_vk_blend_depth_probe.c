/* SPDX-License-Identifier: MIT */
/* LG200 Vulkan depth-test and blending probe.  Four draws into one 64x64
 * colour target with a D32_SFLOAT depth attachment:
 *
 *   red    full screen, z = 0.75, depth write on, no blend
 *   green  left half,  z = 0.25  -> wins over red where it covers
 *   blue   right half, z = 0.90  -> must be rejected by the depth test
 *   white  centre quad, z = 0.10, alpha 0.5, srcAlpha/one-minus-srcAlpha blend
 *
 * Checks: left green, right red (blue rejected), centre blended white-over-green. */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "shaders/blend.vert.h"
#include "shaders/blend.frag.h"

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

static VkDeviceMemory alloc_image_memory(VkImage image)
{
   VkMemoryRequirements reqs;
   vkGetImageMemoryRequirements(device, image, &reqs);
   VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                              .allocationSize = reqs.size,
                              .memoryTypeIndex = find_memory(reqs.memoryTypeBits,
                                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
   VkDeviceMemory memory;
   CHECK(vkAllocateMemory(device, &ai, NULL, &memory));
   CHECK(vkBindImageMemory(device, image, memory, 0));
   return memory;
}

int main(void)
{
   VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                            .pApplicationName = "lg200-blend-depth",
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

   VkImageCreateInfo color_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .extent = {WIDTH, HEIGHT, 1}, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_LINEAR,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   VkImage color;
   CHECK(vkCreateImage(device, &color_info, NULL, &color));
   VkDeviceMemory color_memory = alloc_image_memory(color);
   VkImageViewCreateInfo color_view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = color, .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkImageView color_view;
   CHECK(vkCreateImageView(device, &color_view_info, NULL, &color_view));

   VkImageCreateInfo depth_info = color_info;
   depth_info.format = VK_FORMAT_D32_SFLOAT;
   depth_info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   VkImage depth;
   CHECK(vkCreateImage(device, &depth_info, NULL, &depth));
   VkDeviceMemory depth_memory = alloc_image_memory(depth);
   VkImageViewCreateInfo depth_view_info = color_view_info;
   depth_view_info.image = depth;
   depth_view_info.format = VK_FORMAT_D32_SFLOAT;
   depth_view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
   VkImageView depth_view;
   CHECK(vkCreateImageView(device, &depth_view_info, NULL, &depth_view));

   VkAttachmentDescription attachments[2] = {
      {.format = VK_FORMAT_B8G8R8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT,
       .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
       .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
       .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
       .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
       .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
      {.format = VK_FORMAT_D32_SFLOAT, .samples = VK_SAMPLE_COUNT_1_BIT,
       .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
       .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
       .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
       .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
       .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL},
   };
   VkAttachmentReference color_ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
   VkAttachmentReference depth_ref = {1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
   VkSubpassDescription sub = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1, .pColorAttachments = &color_ref,
      .pDepthStencilAttachment = &depth_ref,
   };
   VkRenderPassCreateInfo rpci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 2, .pAttachments = attachments,
      .subpassCount = 1, .pSubpasses = &sub,
   };
   VkRenderPass render_pass;
   CHECK(vkCreateRenderPass(device, &rpci, NULL, &render_pass));
   VkImageView fb_views[2] = {color_view, depth_view};
   VkFramebufferCreateInfo fbci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = render_pass, .attachmentCount = 2, .pAttachments = fb_views,
      .width = WIDTH, .height = HEIGHT, .layers = 1,
   };
   VkFramebuffer framebuffer;
   CHECK(vkCreateFramebuffer(device, &fbci, NULL, &framebuffer));

   /* Vertex data: full-screen triangle, left half quad, right half quad,
    * centre quad, each with its own z. */
   const float vertices[] = {
      /* red full screen, z 0.75 */
      -1, -1, 0.75f,  3, -1, 0.75f,  -1, 3, 0.75f,
      /* green left half, z 0.25 */
      -1, -1, 0.25f,  0, -1, 0.25f,  -1, 1, 0.25f,
      -1,  1, 0.25f,  0,  1, 0.25f,   0, -1, 0.25f,
      /* blue right half, z 0.90 (behind red) */
       0, -1, 0.90f,  1, -1, 0.90f,   1, 1, 0.90f,
       0, -1, 0.90f,  1,  1, 0.90f,   0, 1, 0.90f,
      /* white centre quad, z 0.10, alpha 0.5 */
      -0.5f, -0.5f, 0.10f,  0.5f, -0.5f, 0.10f,  0.5f, 0.5f, 0.10f,
      -0.5f, -0.5f, 0.10f,  0.5f,  0.5f, 0.10f, -0.5f, 0.5f, 0.10f,
   };
   VkBufferCreateInfo vbci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                              .size = sizeof(vertices),
                              .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT};
   VkBuffer vbuf;
   CHECK(vkCreateBuffer(device, &vbci, NULL, &vbuf));
   VkMemoryRequirements vreqs;
   vkGetBufferMemoryRequirements(device, vbuf, &vreqs);
   VkMemoryAllocateInfo vai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                               .allocationSize = vreqs.size,
                               .memoryTypeIndex = find_memory(vreqs.memoryTypeBits,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
   VkDeviceMemory vmem;
   CHECK(vkAllocateMemory(device, &vai, NULL, &vmem));
   CHECK(vkBindBufferMemory(device, vbuf, vmem, 0));
   void *vmap = NULL;
   CHECK(vkMapMemory(device, vmem, 0, VK_WHOLE_SIZE, 0, &vmap));
   memcpy(vmap, vertices, sizeof(vertices));

   VkBufferCreateInfo rbci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                              .size = WIDTH * HEIGHT * 4,
                              .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
   VkBuffer readback;
   CHECK(vkCreateBuffer(device, &rbci, NULL, &readback));
   VkMemoryRequirements rreqs;
   vkGetBufferMemoryRequirements(device, readback, &rreqs);
   VkMemoryAllocateInfo rai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                               .allocationSize = rreqs.size,
                               .memoryTypeIndex = find_memory(rreqs.memoryTypeBits,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
   VkDeviceMemory rmem;
   CHECK(vkAllocateMemory(device, &rai, NULL, &rmem));
   CHECK(vkBindBufferMemory(device, readback, rmem, 0));

   VkShaderModuleCreateInfo vsci = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                    .codeSize = sizeof(blend_vert_spv),
                                    .pCode = blend_vert_spv};
   VkShaderModule vs;
   CHECK(vkCreateShaderModule(device, &vsci, NULL, &vs));
   VkShaderModuleCreateInfo fsci = vsci;
   fsci.codeSize = sizeof(blend_frag_spv);
   fsci.pCode = blend_frag_spv;
   VkShaderModule fs;
   CHECK(vkCreateShaderModule(device, &fsci, NULL, &fs));

   VkPushConstantRange range = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16};
   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &range};
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(device, &plci, NULL, &layout));

   VkPipelineShaderStageCreateInfo stages[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"}};
   VkVertexInputBindingDescription vib = {0, 12, VK_VERTEX_INPUT_RATE_VERTEX};
   VkVertexInputAttributeDescription via = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0};
   VkPipelineVertexInputStateCreateInfo vin = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vib,
      .vertexAttributeDescriptionCount = 1, .pVertexAttributeDescriptions = &via};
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
   VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE,
      .depthCompareOp = VK_COMPARE_OP_LESS,
      .depthBoundsTestEnable = VK_FALSE, .stencilTestEnable = VK_FALSE};

   VkPipelineColorBlendAttachmentState opaque_ba = {.colorWriteMask = 0xf};
   VkPipelineColorBlendAttachmentState blend_ba = {
      .blendEnable = VK_TRUE,
      .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
      .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
      .colorBlendOp = VK_BLEND_OP_ADD,
      .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
      .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
      .alphaBlendOp = VK_BLEND_OP_ADD,
      .colorWriteMask = 0xf};
   VkPipelineColorBlendStateCreateInfo cb_opaque = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &opaque_ba};
   VkPipelineColorBlendStateCreateInfo cb_blend = cb_opaque;
   cb_blend.pAttachments = &blend_ba;

   VkGraphicsPipelineCreateInfo gpci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 2, .pStages = stages,
      .pVertexInputState = &vin, .pInputAssemblyState = &ia,
      .pViewportState = &vp, .pRasterizationState = &raster,
      .pMultisampleState = &ms, .pDepthStencilState = &ds,
      .pColorBlendState = &cb_opaque,
      .layout = layout, .renderPass = render_pass, .subpass = 0};
   VkPipeline opaque_pipeline, blend_pipeline;
   CHECK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, NULL,
                                   &opaque_pipeline));
   gpci.pColorBlendState = &cb_blend;
   CHECK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, NULL,
                                   &blend_pipeline));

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
   VkClearValue clears[2] = {
      {.color = {{0.0f, 0.0f, 0.0f, 1.0f}}},
      {.depthStencil = {1.0f, 0}},
   };
   VkRenderPassBeginInfo rpbi = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = render_pass, .framebuffer = framebuffer,
      .renderArea = {{0, 0}, {WIDTH, HEIGHT}},
      .clearValueCount = 2, .pClearValues = clears};
   vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
   VkBuffer vb[1] = {vbuf};
   VkDeviceSize off[1] = {0};
   vkCmdBindVertexBuffers(cmd, 0, 1, vb, off);

   const float red[4] = {1.0f, 0.0f, 0.0f, 1.0f};
   const float green[4] = {0.0f, 1.0f, 0.0f, 1.0f};
   const float blue[4] = {0.0f, 0.0f, 1.0f, 1.0f};
   const float white_half[4] = {1.0f, 1.0f, 1.0f, 0.5f};
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, opaque_pipeline);
   vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, red);
   vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, green);
   vkCmdDraw(cmd, 6, 1, 3, 0);
   vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, blue);
   vkCmdDraw(cmd, 6, 1, 9, 0);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, blend_pipeline);
   vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16, white_half);
   vkCmdDraw(cmd, 6, 1, 15, 0);
   vkCmdEndRenderPass(cmd);

   VkBufferImageCopy region = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {WIDTH, HEIGHT, 1}};
   vkCmdCopyImageToBuffer(cmd, color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          readback, 1, &region);
   CHECK(vkEndCommandBuffer(cmd));
   VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                      .commandBufferCount = 1, .pCommandBuffers = &cmd};
   CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));

   uint8_t *rmap = NULL;
   CHECK(vkMapMemory(device, rmem, 0, VK_WHOLE_SIZE, 0, (void **)&rmap));
   const uint8_t *pixels = rmap;
   const uint8_t *left = pixels + 32 * WIDTH * 4 + 8 * 4;
   const uint8_t *centre = pixels + 32 * WIDTH * 4 + 32 * 4;
   const uint8_t *right = pixels + 32 * WIDTH * 4 + 56 * 4;
   /* A depth surface the depth unit cannot decode makes the depth test reject
    * the last two texels of every 16-texel group on every other row, so a
    * sample set on even rows and at x%16 in {0, 8} passes while the surface is
    * wrong.  These two samples sit in that stripe: (14, 33) is the green left
    * half and (46, 33) is the blended centre quad, both on an odd row at
    * x%16 = 14. */
   const uint8_t *left_stripe = pixels + 33 * WIDTH * 4 + 14 * 4;
   const uint8_t *centre_stripe = pixels + 33 * WIDTH * 4 + 46 * 4;
   printf("left   bgra %u %u %u %u\n", left[0], left[1], left[2], left[3]);
   printf("centre bgra %u %u %u %u\n", centre[0], centre[1], centre[2], centre[3]);
   printf("right  bgra %u %u %u %u\n", right[0], right[1], right[2], right[3]);
   printf("left_stripe   bgra %u %u %u %u\n", left_stripe[0], left_stripe[1],
          left_stripe[2], left_stripe[3]);
   printf("centre_stripe bgra %u %u %u %u\n", centre_stripe[0],
          centre_stripe[1], centre_stripe[2], centre_stripe[3]);
   /* Centre is half-alpha white over the red right half: RGB (255,128,128),
    * i.e. BGRA (128,128,255).  Right must stay red: the farther blue draw has
    * to be depth-rejected.  The stripe samples carry the same expectations as
    * their even-row twins, which is what a depth surface the depth unit can
    * decode produces. */
   bool ok = left[1] >= 250 && left[0] <= 5 && left[2] <= 5 &&
             right[2] >= 250 && right[0] <= 5 && right[1] <= 5 &&
             centre[2] >= 250 && centre[0] >= 120 && centre[0] <= 135 &&
             centre[1] >= 120 && centre[1] <= 135 &&
             left_stripe[1] >= 250 && left_stripe[0] <= 5 &&
             left_stripe[2] <= 5 &&
             centre_stripe[2] >= 250 && centre_stripe[0] >= 120 &&
             centre_stripe[0] <= 135 && centre_stripe[1] >= 120 &&
             centre_stripe[1] <= 135;
   vkUnmapMemory(device, rmem);

   vkDestroyCommandPool(device, cmd_pool, NULL);
   vkDestroyPipeline(device, blend_pipeline, NULL);
   vkDestroyPipeline(device, opaque_pipeline, NULL);
   vkDestroyPipelineLayout(device, layout, NULL);
   vkDestroyShaderModule(device, fs, NULL);
   vkDestroyShaderModule(device, vs, NULL);
   vkDestroyFramebuffer(device, framebuffer, NULL);
   vkDestroyRenderPass(device, render_pass, NULL);
   vkDestroyBuffer(device, readback, NULL);
   vkFreeMemory(device, rmem, NULL);
   vkDestroyBuffer(device, vbuf, NULL);
   vkFreeMemory(device, vmem, NULL);
   vkDestroyImageView(device, depth_view, NULL);
   vkDestroyImage(device, depth, NULL);
   vkFreeMemory(device, depth_memory, NULL);
   vkDestroyImageView(device, color_view, NULL);
   vkDestroyImage(device, color, NULL);
   vkFreeMemory(device, color_memory, NULL);
   vkDestroyDevice(device, NULL);
   vkDestroyInstance(instance, NULL);

   if (!ok) {
      fprintf(stderr, "depth/blend pixels are wrong\n");
      return 1;
   }
   printf("PASS: depth test rejects a farther draw and blending mixes the near one\n");
   return 0;
}
