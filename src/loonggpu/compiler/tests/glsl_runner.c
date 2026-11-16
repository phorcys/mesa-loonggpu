/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* A minimal Vulkan runner for GLSL shaders on the LoongGPU driver.
 *
 * Purpose: value-level verification of codegen shapes the CTS does not cover
 * (for example a loop with two per-lane breaks).  It renders a full-screen
 * triangle with a user-supplied fragment shader into an offscreen RGBA8 image,
 * copies the image back to host memory and writes it as a PPM file.  The
 * fragment shader can read gl_FragCoord, so no vertex attributes or push
 * constants are needed and the same runner works for any shader that only
 * needs its pixel coordinates.
 *
 * Build:
 *   cc -O1 -o glsl_runner glsl_runner.c -lvulkan
 * Run:
 *   VK_DRIVER_FILES=<dev icd json> VK_ICD_FILENAMES=<same> \
 *   MESA_SHADER_CACHE_DISABLE=true \
 *   ./glsl_runner frag.spv vert.spv out.ppm [W H]
 *
 * Exit status is 0 when the render and the readback both succeed; it says
 * nothing about the pixel values, which the caller compares with its own
 * model.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define VK_CHECK(call)                                                        \
   do {                                                                       \
      VkResult res_ = (call);                                                 \
      if (res_ != VK_SUCCESS) {                                               \
         fprintf(stderr, "%s:%d: %s -> VkResult %d\n", __FILE__, __LINE__,    \
                 #call, (int)res_);                                           \
         exit(1);                                                             \
      }                                                                       \
   } while (0)

static VkInstance instance;
static VkPhysicalDevice physical;
static VkDevice device;
static VkQueue queue;
static uint32_t queue_family;

static uint8_t *read_file(const char *path, size_t *size)
{
   FILE *f = fopen(path, "rb");
   if (!f) {
      fprintf(stderr, "cannot open %s\n", path);
      exit(1);
   }
   fseek(f, 0, SEEK_END);
   long len = ftell(f);
   fseek(f, 0, SEEK_SET);
   uint8_t *data = malloc((size_t)len);
   if (!data || fread(data, 1, (size_t)len, f) != (size_t)len) {
      fprintf(stderr, "cannot read %s\n", path);
      exit(1);
   }
   fclose(f);
   *size = (size_t)len;
   return data;
}

static void create_instance(void)
{
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "lco glsl runner",
      .apiVersion = VK_API_VERSION_1_1,
   };
   VkInstanceCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VK_CHECK(vkCreateInstance(&info, NULL, &instance));
}

static void pick_device(void)
{
   uint32_t count = 0;
   VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, NULL));
   if (!count) {
      fprintf(stderr, "no Vulkan physical device\n");
      exit(1);
   }
   VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
   VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, devices));
   physical = devices[0];
   for (uint32_t i = 0; i < count; ++i) {
      VkPhysicalDeviceProperties props;
      vkGetPhysicalDeviceProperties(devices[i], &props);
      fprintf(stderr, "device %u: %s\n", i, props.deviceName);
      if (!strstr(props.deviceName, "loong") &&
          !strstr(props.deviceName, "Loong") &&
          i == 0)
         physical = devices[i];
      if (strstr(props.deviceName, "loong") ||
          strstr(props.deviceName, "Loong"))
         physical = devices[i];
   }
   free(devices);

   uint32_t families = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(physical, &families, NULL);
   VkQueueFamilyProperties *props = calloc(families, sizeof(*props));
   vkGetPhysicalDeviceQueueFamilyProperties(physical, &families, props);
   queue_family = UINT32_MAX;
   for (uint32_t i = 0; i < families; ++i)
      if (props[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)
         queue_family = i;
   free(props);
   if (queue_family == UINT32_MAX) {
      fprintf(stderr, "no graphics queue family\n");
      exit(1);
   }
}

static void create_device(void)
{
   float priority = 1.0f;
   VkDeviceQueueCreateInfo qinfo = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = queue_family,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   VkDeviceCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qinfo,
   };
   VK_CHECK(vkCreateDevice(physical, &info, NULL, &device));
   vkGetDeviceQueue(device, queue_family, 0, &queue);
}

static VkShaderModule load_module(const char *path)
{
   size_t size;
   uint8_t *code = read_file(path, &size);
   VkShaderModuleCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = (const uint32_t *)code,
   };
   VkShaderModule module;
   VK_CHECK(vkCreateShaderModule(device, &info, NULL, &module));
   free(code);
   return module;
}

static uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags want)
{
   VkPhysicalDeviceMemoryProperties props;
   vkGetPhysicalDeviceMemoryProperties(physical, &props);
   for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
      if ((bits & (1u << i)) &&
          (props.memoryTypes[i].propertyFlags & want) == want)
         return i;
   fprintf(stderr, "no suitable memory type\n");
   exit(1);
}

/* Compute mode.  Same device setup, a storage buffer instead of the
 * framebuffer.  The shader is a .comp whose local size is 8x8 and which writes
 * one packed pixel per invocation:
 *
 *    layout(local_size_x = 8, local_size_y = 8) in;
 *    layout(std430, set = 0, binding = 0) buffer Out { uint values[]; };
 *    ... values[gl_GlobalInvocationID.y * width + gl_GlobalInvocationID.x]
 *           = r | (g << 8) | (b << 16);
 *
 * The runner dispatches width/8 x height/8 groups and writes the same PPM the
 * fragment mode writes, so the two modes are comparable pixel for pixel.  The
 * shader has to compute the flat index itself because the runner does not hand
 * it the width; the shapes do it from gl_NumWorkGroups.
 */
static int
run_compute(const char *comp_path, const char *out_path, uint32_t width,
            uint32_t height, const char *input)
{
   if (width % 8 || height % 8) {
      fprintf(stderr, "compute mode needs a multiple of 8 in both directions\n");
      return 2;
   }
   create_instance();
   pick_device();
   create_device();

   size_t input_size = 0;
   uint8_t *data = input ? read_file(input, &input_size) : NULL;
   if (input && (!input_size || input_size % 4 || input_size > 65536))
      return 2;
   const VkDeviceSize payload = input ? input_size : (VkDeviceSize)width * height * 4;
   VkPhysicalDeviceProperties properties;
   vkGetPhysicalDeviceProperties(physical, &properties);
   const VkDeviceSize alignment = properties.limits.minStorageBufferOffsetAlignment;
   const VkDeviceSize guard = input ? (alignment > 256 ? alignment : 256) : 0;
   const VkDeviceSize bytes = payload + 2 * guard;
   VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = bytes,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   VkBuffer buffer;
   VK_CHECK(vkCreateBuffer(device, &buffer_info, NULL, &buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(device, buffer, &req);
   VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = memory_type(req.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
   };
   VkDeviceMemory memory;
   VK_CHECK(vkAllocateMemory(device, &alloc, NULL, &memory));
   VK_CHECK(vkBindBufferMemory(device, buffer, memory, 0));

   /* Fill the buffer with a marker no shader produces before the dispatch.
    * Uninitialised memory reads back as 0xffffffff, which is indistinguishable
    * from a shader that stored -1 and looked like a masked-off store; with the
    * marker, "this lane never stored" is visible in the image itself. */
   void *initial = NULL;
   VK_CHECK(vkMapMemory(device, memory, 0, bytes, 0, &initial));
   for (size_t i = 0; i < bytes / 4; ++i)
      ((uint32_t *)initial)[i] = 0xdeadbeefu;
   if (data) {
      memcpy((uint8_t *)initial + guard, data, payload);
      free(data);
   }
   vkUnmapMemory(device, memory);

   VkDescriptorSetLayoutBinding set_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   VkDescriptorSetLayoutCreateInfo set_layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &set_binding,
   };
   VkDescriptorSetLayout set_layout;
   VK_CHECK(vkCreateDescriptorSetLayout(device, &set_layout_info, NULL,
                                        &set_layout));
   VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
   };
   VkPipelineLayout layout;
   VK_CHECK(vkCreatePipelineLayout(device, &layout_info, NULL, &layout));

   VkDescriptorPoolSize pool_size = {
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
   };
   VkDescriptorPoolCreateInfo descriptor_pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size,
   };
   VkDescriptorPool descriptor_pool;
   VK_CHECK(vkCreateDescriptorPool(device, &descriptor_pool_info, NULL,
                                   &descriptor_pool));
   VkDescriptorSetAllocateInfo set_alloc_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = descriptor_pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   };
   VkDescriptorSet set;
   VK_CHECK(vkAllocateDescriptorSets(device, &set_alloc_info, &set));
   VkDescriptorBufferInfo buffer_binding = {buffer, guard, payload};
   VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &buffer_binding,
   };
   vkUpdateDescriptorSets(device, 1, &write, 0, NULL);

   VkShaderModule module = load_module(comp_path);
   VkComputePipelineCreateInfo pipeline_info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = module,
         .pName = "main",
      },
      .layout = layout,
   };
   VkPipeline pipeline;
   VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_info,
                                     NULL, &pipeline));

   VkCommandPoolCreateInfo command_pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = queue_family,
   };
   VkCommandPool command_pool;
   VK_CHECK(vkCreateCommandPool(device, &command_pool_info, NULL,
                                &command_pool));
   VkCommandBufferAllocateInfo command_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = command_pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   VK_CHECK(vkAllocateCommandBuffers(device, &command_info, &cmd));
   VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK_CHECK(vkBeginCommandBuffer(cmd, &begin));
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                           &set, 0, NULL);
   vkCmdDispatch(cmd, width / 8, height / 8, 1);
   const VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, NULL, 0, NULL);
   VK_CHECK(vkEndCommandBuffer(cmd));

   VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   VkFenceCreateInfo fence_info = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   VkFence fence;
   VK_CHECK(vkCreateFence(device, &fence_info, NULL, &fence));
   VK_CHECK(vkQueueSubmit(queue, 1, &submit, fence));
   VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, 5000000000ull));

   void *mapped = NULL;
   VK_CHECK(vkMapMemory(device, memory, 0, bytes, 0, &mapped));
   FILE *out = fopen(out_path, "wb");
   if (!out) {
      fprintf(stderr, "cannot write %s\n", out_path);
      return 1;
   }
   int failed = 0;
   if (input) {
      const uint32_t *words = mapped;
      for (size_t i = 0; i < guard / 4; ++i) {
         if (words[i] != 0xdeadbeef || words[(payload + guard) / 4 + i] != 0xdeadbeef) {
            fprintf(stderr, "SSBO guard changed at word %zu\n", i);
            failed = 1;
            break;
         }
      }
      if (fwrite((const uint8_t *)mapped + guard, 1, payload, out) != payload)
         failed = 1;
   } else {
      fprintf(out, "P6\n%u %u\n255\n", width, height);
      const uint32_t *pixels = mapped;
      for (uint32_t i = 0; i < width * height; ++i) {
         const uint8_t rgb[3] = {(uint8_t)(pixels[i] >> 0),
                                 (uint8_t)(pixels[i] >> 8),
                                 (uint8_t)(pixels[i] >> 16)};
         fwrite(rgb, 1, 3, out);
      }
   }
   if (fclose(out))
      failed = 1;

   vkUnmapMemory(device, memory);
   vkDestroyFence(device, fence, NULL);
   vkDestroyCommandPool(device, command_pool, NULL);
   vkDestroyPipeline(device, pipeline, NULL);
   vkDestroyPipelineLayout(device, layout, NULL);
   vkDestroyDescriptorPool(device, descriptor_pool, NULL);
   vkDestroyDescriptorSetLayout(device, set_layout, NULL);
   vkDestroyShaderModule(device, module, NULL);
   vkDestroyBuffer(device, buffer, NULL);
   vkFreeMemory(device, memory, NULL);
   vkDestroyDevice(device, NULL);
   vkDestroyInstance(instance, NULL);
   return failed;
}

int main(int argc, char **argv)
{
   /* Single dispatch with a full-word input/output SSBO and guarded views.
    * The fixed compute fixtures use either one workgroup or eight in X. */
   if (argc == 6 && !strcmp(argv[1], "--words")) {
      if (strcmp(argv[5], "1") && strcmp(argv[5], "8"))
         return 2;
      return run_compute(argv[2], argv[4], 8 * atoi(argv[5]), 8, argv[3]);
   }
   if (argc >= 2 && !strcmp(argv[1], "--compute")) {
      if (argc < 4) {
         fprintf(stderr, "usage: %s --compute <comp.spv> <out.ppm> [width height]\n",
                 argv[0]);
         return 2;
      }
      return run_compute(argv[2], argv[3], argc > 4 ? (uint32_t)atoi(argv[4]) : 8,
                         argc > 5 ? (uint32_t)atoi(argv[5]) : 8, NULL);
   }
   if (argc < 4) {
      fprintf(stderr,
              "usage: %s <frag.spv> <vert.spv> <out.ppm> [width height]\n",
              argv[0]);
      return 2;
   }
   const char *frag_path = argv[1];
   const char *vert_path = argv[2];
   const char *out_path = argv[3];
   const uint32_t width = argc > 4 ? (uint32_t)atoi(argv[4]) : 8;
   const uint32_t height = argc > 5 ? (uint32_t)atoi(argv[5]) : 8;

   create_instance();
   pick_device();
   create_device();

   VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
   VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {width, height, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage image;
   VK_CHECK(vkCreateImage(device, &image_info, NULL, &image));
   VkMemoryRequirements image_req;
   vkGetImageMemoryRequirements(device, image, &image_req);
   VkMemoryAllocateInfo image_alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = image_req.size,
      .memoryTypeIndex =
         memory_type(image_req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
   };
   VkDeviceMemory image_mem;
   VK_CHECK(vkAllocateMemory(device, &image_alloc, NULL, &image_mem));
   VK_CHECK(vkBindImageMemory(device, image, image_mem, 0));

   VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkImageView view;
   VK_CHECK(vkCreateImageView(device, &view_info, NULL, &view));

   VkAttachmentDescription attachment = {
      .format = format,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
   };
   VkAttachmentReference reference = {
      .attachment = 0,
      .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
   };
   VkSubpassDescription subpass = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1,
      .pColorAttachments = &reference,
   };
   VkRenderPassCreateInfo pass_info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &attachment,
      .subpassCount = 1,
      .pSubpasses = &subpass,
   };
   VkRenderPass pass;
   VK_CHECK(vkCreateRenderPass(device, &pass_info, NULL, &pass));

   VkFramebufferCreateInfo fb_info = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = pass,
      .attachmentCount = 1,
      .pAttachments = &view,
      .width = width,
      .height = height,
      .layers = 1,
   };
   VkFramebuffer framebuffer;
   VK_CHECK(vkCreateFramebuffer(device, &fb_info, NULL, &framebuffer));

   VkShaderModule frag = load_module(frag_path);
   VkShaderModule vert = load_module(vert_path);
   VkPipelineShaderStageCreateInfo stages[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_VERTEX_BIT,
       .module = vert,
       .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
       .module = frag,
       .pName = "main"},
   };
   VkPipelineVertexInputStateCreateInfo vertex_input = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   VkPipelineInputAssemblyStateCreateInfo assembly = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   VkViewport viewport = {0, 0, (float)width, (float)height, 0.0f, 1.0f};
   VkRect2D scissor = {{0, 0}, {width, height}};
   VkPipelineViewportStateCreateInfo viewport_state = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &viewport,
      .scissorCount = 1,
      .pScissors = &scissor,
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
      .colorWriteMask = 0xf,
   };
   VkPipelineColorBlendStateCreateInfo blend = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &blend_attachment,
   };
   VkGraphicsPipelineCreateInfo pipeline_info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vertex_input,
      .pInputAssemblyState = &assembly,
      .pViewportState = &viewport_state,
      .pRasterizationState = &raster,
      .pMultisampleState = &multisample,
      .pColorBlendState = &blend,
      .renderPass = pass,
   };
   VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   };
   VkPipelineLayout layout;
   VK_CHECK(vkCreatePipelineLayout(device, &layout_info, NULL, &layout));
   pipeline_info.layout = layout;
   VkPipeline pipeline;
   VK_CHECK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipeline_info,
                                      NULL, &pipeline));

   /* Host-visible readback buffer. */
   const VkDeviceSize bytes = (VkDeviceSize)width * height * 4;
   VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = bytes,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBuffer buffer;
   VK_CHECK(vkCreateBuffer(device, &buffer_info, NULL, &buffer));
   VkMemoryRequirements buffer_req;
   vkGetBufferMemoryRequirements(device, buffer, &buffer_req);
   VkMemoryAllocateInfo buffer_alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = buffer_req.size,
      .memoryTypeIndex = memory_type(buffer_req.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
   };
   VkDeviceMemory buffer_mem;
   VK_CHECK(vkAllocateMemory(device, &buffer_alloc, NULL, &buffer_mem));
   VK_CHECK(vkBindBufferMemory(device, buffer, buffer_mem, 0));

   VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = queue_family,
   };
   VkCommandPool pool;
   VK_CHECK(vkCreateCommandPool(device, &pool_info, NULL, &pool));
   VkCommandBufferAllocateInfo cmd_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   VK_CHECK(vkAllocateCommandBuffers(device, &cmd_info, &cmd));
   VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK_CHECK(vkBeginCommandBuffer(cmd, &begin));
   VkClearValue clear = {.color = {{0.0f, 0.0f, 0.0f, 0.0f}}};
   VkRenderPassBeginInfo render_begin = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = pass,
      .framebuffer = framebuffer,
      .renderArea = {{0, 0}, {width, height}},
      .clearValueCount = 1,
      .pClearValues = &clear,
   };
   vkCmdBeginRenderPass(cmd, &render_begin, VK_SUBPASS_CONTENTS_INLINE);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdEndRenderPass(cmd);
   VkBufferImageCopy region = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {width, height, 1},
   };
   vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          buffer, 1, &region);
   VK_CHECK(vkEndCommandBuffer(cmd));

   VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   VkFenceCreateInfo fence_info = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   VkFence fence;
   VK_CHECK(vkCreateFence(device, &fence_info, NULL, &fence));
   VK_CHECK(vkQueueSubmit(queue, 1, &submit, fence));
   VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));

   void *mapped = NULL;
   VK_CHECK(vkMapMemory(device, buffer_mem, 0, bytes, 0, &mapped));

   /* PPM: the alpha channel is dropped, so a shader under test only needs
    * to write RGB. */
   FILE *out = fopen(out_path, "wb");
   if (!out) {
      fprintf(stderr, "cannot write %s\n", out_path);
      return 1;
   }
   fprintf(out, "P6\n%u %u\n255\n", width, height);
   const uint8_t *pixels = mapped;
   for (uint32_t i = 0; i < width * height; ++i)
      fwrite(pixels + i * 4, 1, 3, out);
   fclose(out);
   fprintf(stderr, "wrote %s (%ux%u)\n", out_path, width, height);

   vkUnmapMemory(device, buffer_mem);
   vkDestroyFence(device, fence, NULL);
   vkDestroyBuffer(device, buffer, NULL);
   vkFreeMemory(device, buffer_mem, NULL);
   vkDestroyCommandPool(device, pool, NULL);
   vkDestroyPipeline(device, pipeline, NULL);
   vkDestroyPipelineLayout(device, layout, NULL);
   vkDestroyShaderModule(device, frag, NULL);
   vkDestroyShaderModule(device, vert, NULL);
   vkDestroyFramebuffer(device, framebuffer, NULL);
   vkDestroyRenderPass(device, pass, NULL);
   vkDestroyImageView(device, view, NULL);
   vkDestroyImage(device, image, NULL);
   vkFreeMemory(device, image_mem, NULL);
   vkDestroyDevice(device, NULL);
   vkDestroyInstance(instance, NULL);
   return 0;
}
