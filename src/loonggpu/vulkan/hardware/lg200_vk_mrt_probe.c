/* SPDX-License-Identifier: MIT */
/* LG200 Vulkan multiple-render-target probe: one triangle writes two colour
 * attachments from one fragment shader (location 0 red, location 1 green), and
 * both linear images are copied back and checked.  This exercises the per-RT
 * fragment-export format table and the multi-attachment colour buffer state. */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "shaders/mrt.vert.h"
#include "shaders/mrt.frag.h"

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
   fprintf(stderr, "%s -> %d (line %d)\n", #x, (int)r_, __LINE__); exit(1); } } while (0)

#define WIDTH 64
#define HEIGHT 64
#define ATTACHMENTS 2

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

static void make_image(VkImage *image, VkDeviceMemory *memory, VkImageView *view)
{
   VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .extent = {WIDTH, HEIGHT, 1}, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_LINEAR,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   CHECK(vkCreateImage(device, &ici, NULL, image));
   VkMemoryRequirements reqs;
   vkGetImageMemoryRequirements(device, *image, &reqs);
   VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                              .allocationSize = reqs.size,
                              .memoryTypeIndex = find_memory(reqs.memoryTypeBits,
                                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
   CHECK(vkAllocateMemory(device, &ai, NULL, memory));
   CHECK(vkBindImageMemory(device, *image, *memory, 0));
   VkImageViewCreateInfo vci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = *image, .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   CHECK(vkCreateImageView(device, &vci, NULL, view));
}

int main(void)
{
   VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                            .pApplicationName = "lg200-mrt",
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

   VkImage images[ATTACHMENTS];
   VkDeviceMemory memories[ATTACHMENTS];
   VkImageView views[ATTACHMENTS];
   for (unsigned i = 0; i < ATTACHMENTS; i++)
      make_image(&images[i], &memories[i], &views[i]);

   VkBufferCreateInfo rbci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                              .size = WIDTH * HEIGHT * 4,
                              .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
   VkBuffer readback[ATTACHMENTS];
   VkDeviceMemory rmem[ATTACHMENTS];
   void *rmap[ATTACHMENTS];
   for (unsigned i = 0; i < ATTACHMENTS; i++) {
      CHECK(vkCreateBuffer(device, &rbci, NULL, &readback[i]));
      VkMemoryRequirements reqs;
      vkGetBufferMemoryRequirements(device, readback[i], &reqs);
      VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                 .allocationSize = reqs.size,
                                 .memoryTypeIndex = find_memory(reqs.memoryTypeBits,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
      CHECK(vkAllocateMemory(device, &ai, NULL, &rmem[i]));
      CHECK(vkBindBufferMemory(device, readback[i], rmem[i], 0));
      CHECK(vkMapMemory(device, rmem[i], 0, VK_WHOLE_SIZE, 0, &rmap[i]));
   }

   VkShaderModuleCreateInfo vsci = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                    .codeSize = sizeof(mrt_vert_spv),
                                    .pCode = mrt_vert_spv};
   VkShaderModule vs;
   CHECK(vkCreateShaderModule(device, &vsci, NULL, &vs));
   VkShaderModuleCreateInfo fsci = vsci;
   fsci.codeSize = sizeof(mrt_frag_spv);
   fsci.pCode = mrt_frag_spv;
   VkShaderModule fs;
   CHECK(vkCreateShaderModule(device, &fsci, NULL, &fs));

   VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(device, &plci, NULL, &layout));

   VkPipelineShaderStageCreateInfo stages[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"}};
   VkPipelineVertexInputStateCreateInfo vin = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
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
   VkPipelineColorBlendAttachmentState ba[ATTACHMENTS] = {
      {.colorWriteMask = 0xf}, {.colorWriteMask = 0xf}};
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = ATTACHMENTS, .pAttachments = ba};

   VkAttachmentDescription attachments[ATTACHMENTS];
   VkAttachmentReference refs[ATTACHMENTS];
   for (unsigned i = 0; i < ATTACHMENTS; i++) {
      attachments[i] = (VkAttachmentDescription){
         .format = VK_FORMAT_B8G8R8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
      refs[i] = (VkAttachmentReference){i, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
   }
   VkSubpassDescription sub = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = ATTACHMENTS, .pColorAttachments = refs};
   VkRenderPassCreateInfo rpci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = ATTACHMENTS, .pAttachments = attachments,
      .subpassCount = 1, .pSubpasses = &sub};
   VkRenderPass render_pass;
   CHECK(vkCreateRenderPass(device, &rpci, NULL, &render_pass));
   VkFramebufferCreateInfo fbci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = render_pass, .attachmentCount = ATTACHMENTS,
      .pAttachments = views, .width = WIDTH, .height = HEIGHT, .layers = 1};
   VkFramebuffer framebuffer;
   CHECK(vkCreateFramebuffer(device, &fbci, NULL, &framebuffer));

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
   VkClearValue clears[ATTACHMENTS] = {
      {.color = {{0.0f, 0.0f, 0.0f, 1.0f}}},
      {.color = {{0.0f, 0.0f, 0.0f, 1.0f}}}};
   VkRenderPassBeginInfo rpbi = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = render_pass, .framebuffer = framebuffer,
      .renderArea = {{0, 0}, {WIDTH, HEIGHT}},
      .clearValueCount = ATTACHMENTS, .pClearValues = clears};
   vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdEndRenderPass(cmd);
   for (unsigned i = 0; i < ATTACHMENTS; i++) {
      VkBufferImageCopy region = {
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {WIDTH, HEIGHT, 1}};
      vkCmdCopyImageToBuffer(cmd, images[i], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             readback[i], 1, &region);
   }
   CHECK(vkEndCommandBuffer(cmd));
   VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                      .commandBufferCount = 1, .pCommandBuffers = &cmd};
   CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));

   const uint8_t *rt0 = (const uint8_t *)rmap[0] + 32 * WIDTH * 4 + 32 * 4;
   const uint8_t *rt1 = (const uint8_t *)rmap[1] + 32 * WIDTH * 4 + 32 * 4;
   printf("rt0 centre bgra %u %u %u %u\n", rt0[0], rt0[1], rt0[2], rt0[3]);
   printf("rt1 centre bgra %u %u %u %u\n", rt1[0], rt1[1], rt1[2], rt1[3]);
   /* BGRA memory order: red stores R in byte 2, green G in byte 1. */
   bool ok = rt0[2] >= 250 && rt0[0] <= 5 && rt0[1] <= 5 &&
             rt1[1] >= 250 && rt1[0] <= 5 && rt1[2] <= 5;

   vkDestroyCommandPool(device, cmd_pool, NULL);
   vkDestroyPipeline(device, pipeline, NULL);
   vkDestroyPipelineLayout(device, layout, NULL);
   vkDestroyShaderModule(device, fs, NULL);
   vkDestroyShaderModule(device, vs, NULL);
   vkDestroyFramebuffer(device, framebuffer, NULL);
   vkDestroyRenderPass(device, render_pass, NULL);
   for (unsigned i = 0; i < ATTACHMENTS; i++) {
      vkUnmapMemory(device, rmem[i]);
      vkDestroyBuffer(device, readback[i], NULL);
      vkFreeMemory(device, rmem[i], NULL);
      vkDestroyImageView(device, views[i], NULL);
      vkDestroyImage(device, images[i], NULL);
      vkFreeMemory(device, memories[i], NULL);
   }
   vkDestroyDevice(device, NULL);
   vkDestroyInstance(instance, NULL);

   if (!ok) {
      fprintf(stderr, "MRT pixels are wrong\n");
      return 1;
   }
   printf("PASS: one fragment shader writes two colour attachments\n");
   return 0;
}
