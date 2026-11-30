/* SPDX-License-Identifier: MIT */
/* LG200 Vulkan graphics probe: render pass, pipeline, triangle draw, readback.
 *
 * This is the smallest end-to-end rendering test: the driver must build a real
 * graphics pipeline (shader compile, state block, descriptor roots), run the
 * vertex and fragment stages on the GPU, and leave the expected pixels in the
 * colour attachment.  A wrong pipeline or a faulting command stream shows up as
 * wrong pixels, a lost device or a fence that never signals. */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "shaders/triangle.vert.h"
#ifdef LG200_CROSS_PIPE_PROBE
#include "lg200_cross_pipe_write_frag_spv.h"
#include "lg200_cross_pipe_read_frag_spv.h"
#include "lg200_cross_pipe_spv.h"
#define CROSS_PIPE_READBACK_OFFSET 256u
#define CROSS_PIPE_VALUE 0xeca86420u
#define BUFFER_SIZE (WIDTH * HEIGHT * 4u + CROSS_PIPE_READBACK_OFFSET)
#define BUFFER_USAGE (VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
#else
#include "shaders/triangle.frag.h"
#define BUFFER_SIZE (WIDTH * HEIGHT * 4u)
#define BUFFER_USAGE VK_BUFFER_USAGE_TRANSFER_DST_BIT
#endif

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
   fprintf(stderr, "%s -> %d (line %d)\n", #x, (int)r_, __LINE__); return 1; } } while (0)

#define WIDTH 64
#define HEIGHT 64

static VkDevice device;
static VkPhysicalDevice phys;

static VkShaderModule make_shader(const uint32_t *spv, size_t bytes)
{
   VkShaderModuleCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = bytes,
      .pCode = spv,
   };
   VkShaderModule module = VK_NULL_HANDLE;
   VkResult result = vkCreateShaderModule(device, &info, NULL, &module);
   if (result != VK_SUCCESS)
      fprintf(stderr, "vkCreateShaderModule -> %d\n", (int)result);
   return module;
}

static int find_memory_type(uint32_t bits, VkMemoryPropertyFlags want, uint32_t *out)
{
   VkPhysicalDeviceMemoryProperties props;
   vkGetPhysicalDeviceMemoryProperties(phys, &props);
   for (uint32_t i = 0; i < props.memoryTypeCount; i++)
      if ((bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want) {
         *out = i;
         return 0;
      }
   return 1;
}

int main(void)
{
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "lg200-triangle",
      .apiVersion = VK_API_VERSION_1_2,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&ici, NULL, &instance));

   uint32_t count = 0;
   CHECK(vkEnumeratePhysicalDevices(instance, &count, NULL));
   if (!count) { fprintf(stderr, "no physical device\n"); return 1; }
   VkPhysicalDevice *devs = calloc(count, sizeof(*devs));
   CHECK(vkEnumeratePhysicalDevices(instance, &count, devs));
   phys = devs[0];

   uint32_t families = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(phys, &families, NULL);
   VkQueueFamilyProperties *fprops = calloc(families, sizeof(*fprops));
   vkGetPhysicalDeviceQueueFamilyProperties(phys, &families, fprops);
   VkQueueFlags required_flags = VK_QUEUE_GRAPHICS_BIT;
#ifdef LG200_CROSS_PIPE_PROBE
   required_flags |= VK_QUEUE_COMPUTE_BIT;
#endif
   uint32_t family = UINT32_MAX;
   for (uint32_t i = 0; i < families; i++)
      if ((fprops[i].queueFlags & required_flags) == required_flags &&
          fprops[i].queueCount) {
         family = i;
         break;
      }
   if (family == UINT32_MAX) {
      free(fprops);
      free(devs);
      vkDestroyInstance(instance, NULL);
#ifdef LG200_CROSS_PIPE_PROBE
      fprintf(stderr, "SKIP: no combined graphics and compute queue\n");
      return 77;
#else
      fprintf(stderr, "no graphics queue\n");
      return 1;
#endif
   }

   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
#ifdef LG200_CROSS_PIPE_PROBE
   VkPhysicalDeviceFeatures enabled_features = {
      .fragmentStoresAndAtomics = VK_TRUE,
   };
#endif
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
#ifdef LG200_CROSS_PIPE_PROBE
      .pEnabledFeatures = &enabled_features,
#endif
   };
   CHECK(vkCreateDevice(phys, &dci, NULL, &device));
   VkQueue queue;
   vkGetDeviceQueue(device, family, 0, &queue);

   /* Colour attachment image. */
   VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .extent = {WIDTH, HEIGHT, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      /* The driver only implements linear tiling; the tiled layout needs a
       * verified tiling-index mapping the descriptors cannot describe yet. */
      .tiling = VK_IMAGE_TILING_LINEAR,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage image;
   CHECK(vkCreateImage(device, &image_info, NULL, &image));
   VkMemoryRequirements image_reqs;
   vkGetImageMemoryRequirements(device, image, &image_reqs);
   uint32_t image_type = 0;
   if (find_memory_type(image_reqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &image_type)) {
      fprintf(stderr, "no device-local memory type for image\n");
      return 1;
   }
   VkMemoryAllocateInfo image_ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = image_reqs.size,
      .memoryTypeIndex = image_type,
   };
   VkDeviceMemory image_memory;
   CHECK(vkAllocateMemory(device, &image_ai, NULL, &image_memory));
   CHECK(vkBindImageMemory(device, image, image_memory, 0));

   VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkImageView image_view;
   CHECK(vkCreateImageView(device, &view_info, NULL, &image_view));

   /* Render pass: clear to red, store the triangle. */
   VkAttachmentDescription attachment = {
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
   };
   VkAttachmentReference color_ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
   VkSubpassDescription subpass = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color_ref,
   };
   VkRenderPassCreateInfo rpci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &attachment,
      .subpassCount = 1,
      .pSubpasses = &subpass,
   };
   VkRenderPass render_pass;
   CHECK(vkCreateRenderPass(device, &rpci, NULL, &render_pass));

   VkFramebufferCreateInfo fbci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = render_pass,
      .attachmentCount = 1,
      .pAttachments = &image_view,
      .width = WIDTH,
      .height = HEIGHT,
      .layers = 1,
   };
   VkFramebuffer framebuffer;
   CHECK(vkCreateFramebuffer(device, &fbci, NULL, &framebuffer));

   VkShaderModule vs = make_shader(triangle_vert_spv, sizeof(triangle_vert_spv));
#ifdef LG200_CROSS_PIPE_PROBE
   VkShaderModule fs = make_shader((const uint32_t *)cross_pipe_write_frag_spv,
                                   sizeof(cross_pipe_write_frag_spv));
#else
   VkShaderModule fs = make_shader(triangle_frag_spv, sizeof(triangle_frag_spv));
#endif
   if (!vs || !fs)
      return 1;

   VkPipelineShaderStageCreateInfo stages[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
   };
   VkPipelineVertexInputStateCreateInfo vertex_input = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   VkPipelineInputAssemblyStateCreateInfo input_assembly = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   VkViewport viewport = {0, 0, WIDTH, HEIGHT, 0, 1};
   VkRect2D scissor = {{0, 0}, {WIDTH, HEIGHT}};
   VkPipelineViewportStateCreateInfo viewport_state = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1, .pViewports = &viewport,
      .scissorCount = 1, .pScissors = &scissor,
   };
   VkPipelineRasterizationStateCreateInfo raster = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .lineWidth = 1.0f,
   };
   VkPipelineMultisampleStateCreateInfo multisample = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkPipelineColorBlendAttachmentState blend_attachment = {
      .blendEnable = VK_FALSE,
      .colorWriteMask = 0xf,
   };
   VkPipelineColorBlendStateCreateInfo blend = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend_attachment,
   };
#ifdef LG200_CROSS_PIPE_PROBE
   VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
   VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
   };
   VkDescriptorSetLayoutCreateInfo dsci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   CHECK(vkCreateDescriptorSetLayout(device, &dsci, NULL, &set_layout));
#endif
   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
#ifdef LG200_CROSS_PIPE_PROBE
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
#endif
   };
   VkPipelineLayout pipeline_layout;
   CHECK(vkCreatePipelineLayout(device, &plci, NULL, &pipeline_layout));
   VkGraphicsPipelineCreateInfo gpci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vertex_input,
      .pInputAssemblyState = &input_assembly,
      .pViewportState = &viewport_state,
      .pRasterizationState = &raster,
      .pMultisampleState = &multisample,
      .pColorBlendState = &blend,
      .layout = pipeline_layout,
      .renderPass = render_pass,
      .subpass = 0,
   };
   VkPipeline pipeline;
#ifdef LG200_CROSS_PIPE_PROBE
   VkPipeline consumer_pipeline;
#endif
   CHECK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, NULL, &pipeline));
#ifdef LG200_CROSS_PIPE_PROBE
   stages[1].module = make_shader((const uint32_t *)cross_pipe_read_frag_spv,
                                  sizeof(cross_pipe_read_frag_spv));
   if (!stages[1].module)
      return 1;
   CHECK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gpci, NULL,
                                   &consumer_pipeline));
   VkShaderModule compute_shader = make_shader((const uint32_t *)cross_pipe_spv,
                                                sizeof(cross_pipe_spv));
   if (!compute_shader)
      return 1;
   VkComputePipelineCreateInfo compute_info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = compute_shader,
         .pName = "main",
      },
      .layout = pipeline_layout,
   };
   VkPipeline compute_pipeline;
   CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &compute_info,
                                  NULL, &compute_pipeline));
#endif

   /* Readback buffer. */
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = BUFFER_SIZE,
      .usage = BUFFER_USAGE,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   VkBuffer buffer;
   CHECK(vkCreateBuffer(device, &bci, NULL, &buffer));
   VkMemoryRequirements breqs;
   vkGetBufferMemoryRequirements(device, buffer, &breqs);
   uint32_t buffer_type = 0;
   if (find_memory_type(breqs.memoryTypeBits,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        &buffer_type)) {
      fprintf(stderr, "no host-visible memory type for readback\n");
      return 1;
   }
   VkMemoryAllocateInfo bai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = breqs.size,
      .memoryTypeIndex = buffer_type,
   };
   VkDeviceMemory buffer_memory;
   CHECK(vkAllocateMemory(device, &bai, NULL, &buffer_memory));
   CHECK(vkBindBufferMemory(device, buffer, buffer_memory, 0));
#ifdef LG200_CROSS_PIPE_PROBE
   void *initial_map = NULL;
   CHECK(vkMapMemory(device, buffer_memory, 0, VK_WHOLE_SIZE, 0, &initial_map));
   memset(initial_map, 0xa5, BUFFER_SIZE);
   vkUnmapMemory(device, buffer_memory);

   VkDescriptorPoolSize pool_size = {
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
   };
   VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size,
   };
   VkDescriptorPool descriptor_pool;
   CHECK(vkCreateDescriptorPool(device, &dpci, NULL, &descriptor_pool));
   VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = descriptor_pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   };
   VkDescriptorSet descriptor_set;
   CHECK(vkAllocateDescriptorSets(device, &dsai, &descriptor_set));
   VkDescriptorBufferInfo descriptor_buffer = {
      .buffer = buffer,
      .offset = 0,
      .range = CROSS_PIPE_READBACK_OFFSET,
   };
   VkWriteDescriptorSet descriptor_write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = descriptor_set,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &descriptor_buffer,
   };
   vkUpdateDescriptorSets(device, 1, &descriptor_write, 0, NULL);
#endif

   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = family,
   };
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(device, &cpci, NULL, &pool));
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(device, &cbai, &cmd));

   VkCommandBufferBeginInfo cbbi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(vkBeginCommandBuffer(cmd, &cbbi));

   VkClearValue clear = {.color = {{1.0f, 0.0f, 0.0f, 1.0f}}};
   VkRenderPassBeginInfo rpbi = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = render_pass,
      .framebuffer = framebuffer,
      .renderArea = {{0, 0}, {WIDTH, HEIGHT}},
      .clearValueCount = 1,
      .pClearValues = &clear,
   };
   vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
#ifdef LG200_CROSS_PIPE_PROBE
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                           0, 1, &descriptor_set, 0, NULL);
#endif
   vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdEndRenderPass(cmd);

#ifdef LG200_CROSS_PIPE_PROBE
   VkBufferMemoryBarrier graphics_to_compute = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = buffer,
      .offset = 0,
      .size = sizeof(uint32_t),
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                        0, NULL, 1, &graphics_to_compute, 0, NULL);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compute_pipeline);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                           0, 1, &descriptor_set, 0, NULL);
   vkCmdDispatch(cmd, 1, 1, 1);
   VkBufferMemoryBarrier compute_to_graphics = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = buffer,
      .offset = 0,
      .size = sizeof(uint32_t),
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                        0, NULL, 1, &compute_to_graphics, 0, NULL);
   vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, consumer_pipeline);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                           0, 1, &descriptor_set, 0, NULL);
   vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdEndRenderPass(cmd);
   VkBufferMemoryBarrier compute_to_host = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = buffer,
      .offset = 0,
      .size = sizeof(uint32_t),
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, 0,
                        0, NULL, 1, &compute_to_host, 0, NULL);
#endif

   VkBufferImageCopy region = {
#ifdef LG200_CROSS_PIPE_PROBE
      .bufferOffset = CROSS_PIPE_READBACK_OFFSET,
#endif
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {WIDTH, HEIGHT, 1},
   };
   vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &region);
   CHECK(vkEndCommandBuffer(cmd));

   VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   VkFence fence;
   CHECK(vkCreateFence(device, &fci, NULL, &fence));
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   CHECK(vkQueueSubmit(queue, 1, &si, fence));
   CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, 5000000000ull));

   void *map = NULL;
   CHECK(vkMapMemory(device, buffer_memory, 0, VK_WHOLE_SIZE, 0, &map));
   const uint8_t *pixels = (const uint8_t *)map
#ifdef LG200_CROSS_PIPE_PROBE
                           + CROSS_PIPE_READBACK_OFFSET
#endif
      ;
   uint32_t center = (HEIGHT / 2) * WIDTH + WIDTH / 2;
   uint32_t corner = 2 * WIDTH + 2;
   const uint8_t *c = pixels + center * 4;
   const uint8_t *k = pixels + corner * 4;
   printf("centre bgra %u %u %u %u\n", c[0], c[1], c[2], c[3]);
   printf("corner bgra %u %u %u %u\n", k[0], k[1], k[2], k[3]);
   /* BGRA memory order: the triangle is green (G high) and the clear is red,
    * which stores R in byte 2.  Expecting red in byte 0 is what let the CPU
    * clear's channel swap (now fixed) pass unnoticed. */
   int ok = c[1] > 200 && c[0] < 50 && c[2] < 50 &&
            k[2] > 200 && k[1] < 50 && k[0] < 50;
#ifdef LG200_CROSS_PIPE_PROBE
   const uint32_t storage_value = *(const uint32_t *)map;
   printf("graphics -> compute -> graphics storage value 0x%08x\n", storage_value);
   ok = ok && storage_value == CROSS_PIPE_VALUE;
#endif
   vkUnmapMemory(device, buffer_memory);

   vkDestroyFence(device, fence, NULL);
   vkDestroyCommandPool(device, pool, NULL);
   vkDestroyBuffer(device, buffer, NULL);
   vkFreeMemory(device, buffer_memory, NULL);
   vkDestroyPipeline(device, pipeline, NULL);
#ifdef LG200_CROSS_PIPE_PROBE
   vkDestroyPipeline(device, consumer_pipeline, NULL);
   vkDestroyPipeline(device, compute_pipeline, NULL);
   vkDestroyDescriptorPool(device, descriptor_pool, NULL);
   vkDestroyDescriptorSetLayout(device, set_layout, NULL);
   vkDestroyShaderModule(device, compute_shader, NULL);
   vkDestroyShaderModule(device, stages[1].module, NULL);
#endif
   vkDestroyPipelineLayout(device, pipeline_layout, NULL);
   vkDestroyShaderModule(device, vs, NULL);
   vkDestroyShaderModule(device, fs, NULL);
   vkDestroyFramebuffer(device, framebuffer, NULL);
   vkDestroyRenderPass(device, render_pass, NULL);
   vkDestroyImageView(device, image_view, NULL);
   vkDestroyImage(device, image, NULL);
   vkFreeMemory(device, image_memory, NULL);
   vkDestroyDevice(device, NULL);
   vkDestroyInstance(instance, NULL);

#ifdef LG200_CROSS_PIPE_PROBE
   if (!ok) {
      fprintf(stderr, "cross-pipe storage or rendered-pixel oracle failed\n");
      return 1;
   }
   printf("PASS: fragment SSBO write -> compute transform -> fragment read and pixel check\n");
#else
   if (!ok) { fprintf(stderr, "triangle pixels are wrong\n"); return 1; }
   printf("PASS: render pass, graphics pipeline, triangle draw and readback\n");
#endif
   return 0;
}
