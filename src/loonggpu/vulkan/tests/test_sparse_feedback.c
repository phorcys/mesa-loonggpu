/* SPDX-License-Identifier: MIT */
/* LG200 hardware test. Compile shaders/sparse_feedback.comp with glslang
 * -V and pass the resulting SPIR-V to this program. Link with libvulkan. */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define CHECK(call) do { VkResult r = (call); if (r != VK_SUCCESS) { \
   fprintf(stderr, "%s returned %d at %d\n", #call, r, __LINE__); abort(); } } while (0)

static VkDevice dev;
static VkPhysicalDevice phys;

static VkDeviceMemory
allocate(VkMemoryRequirements req)
{
   VkPhysicalDeviceMemoryProperties props;
   vkGetPhysicalDeviceMemoryProperties(phys, &props);
   VkMemoryAllocateInfo alloc = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                  .allocationSize = req.size };
   VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   unsigned i;
   for (i = 0; i < props.memoryTypeCount; i++)
      if ((req.memoryTypeBits & (1u << i)) &&
          (props.memoryTypes[i].propertyFlags & flags) == flags)
         break;
   assert(i < props.memoryTypeCount);
   alloc.memoryTypeIndex = i;
   VkDeviceMemory mem;
   CHECK(vkAllocateMemory(dev, &alloc, NULL, &mem));
   return mem;
}

int
main(int argc, char **argv)
{
   if (argc != 2)
      return 2;
   VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                             .apiVersion = VK_API_VERSION_1_3 };
   VkInstance instance;
   CHECK(vkCreateInstance(&(VkInstanceCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
   }, NULL, &instance));
   uint32_t count = 1;
   CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys));
   float priorities[] = {0.5, 0.5};
   VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 2, .pQueuePriorities = priorities };
   CHECK(vkCreateDevice(phys, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
      .pEnabledFeatures = &(VkPhysicalDeviceFeatures) {
         .sparseBinding = 1, .sparseResidencyImage2D = 1, .sparseResidency4Samples = 1,
         .samplerAnisotropy = 1, .shaderResourceResidency = 1, .shaderStorageImageMultisample = 1,
      },
   }, NULL, &dev));
   VkQueue bind_queue, compute;
   vkGetDeviceQueue(dev, 0, 0, &bind_queue);
   vkGetDeviceQueue(dev, 0, 1, &compute);
   VkImage image[3];
   VkImageView view[3];
   VkDeviceMemory backing[3];
   VkSparseImageMemoryBind blocks[3][2] = {0};
   VkSparseImageMemoryBindInfo binds[3];
   VkImageMemoryBarrier barriers[3];
   VkDescriptorSetLayoutBinding bindings[4];
   VkDescriptorPoolSize sizes[4];
   VkWriteDescriptorSet writes[4];
   VkDescriptorImageInfo images[3];
   VkSampler sampler;
   CHECK(vkCreateSampler(dev, &(VkSamplerCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .minFilter = VK_FILTER_LINEAR, .magFilter = VK_FILTER_LINEAR,
   }, NULL, &sampler));
   VkSampler aniso;
   CHECK(vkCreateSampler(dev, &(VkSamplerCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .minFilter = VK_FILTER_LINEAR, .magFilter = VK_FILTER_LINEAR,
      .anisotropyEnable = VK_TRUE, .maxAnisotropy = 8,
   }, NULL, &aniso));
   VkBuffer output;
   CHECK(vkCreateBuffer(dev, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
      .size = 64,
   }, NULL, &output));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, output, &req);
   VkDeviceMemory result = allocate(req);
   CHECK(vkBindBufferMemory(dev, output, result, 0));
   uint32_t *words;
   CHECK(vkMapMemory(dev, result, 0, 64, 0, (void **)&words));
   VkDescriptorBufferInfo buffer = {output, 0, 64};
   for (unsigned i = 0; i < 4; i++) {
      VkDescriptorType type = i == 0 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE :
                              i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER :
                                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      bindings[i] = (VkDescriptorSetLayoutBinding){i, type, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
      sizes[i] = (VkDescriptorPoolSize){type, 1};
      writes[i] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = i, .descriptorType = type, .descriptorCount = 1,
         .pImageInfo = i < 3 ? &images[i] : NULL, .pBufferInfo = &buffer };
      if (i == 3)
         break;
      VkImageCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D, .samples = i ? 1 : 4,
         .flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT,
         .format = i ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_R32_UINT,
         .usage = i ? VK_IMAGE_USAGE_SAMPLED_BIT : VK_IMAGE_USAGE_STORAGE_BIT,
         .arrayLayers = 1, .mipLevels = 1 };
      VkSparseImageFormatProperties props;
      count = 1;
      vkGetPhysicalDeviceSparseImageFormatProperties(phys, ci.format, ci.imageType,
         ci.samples, ci.usage, ci.tiling, &count, &props);
      assert(count == 1);
      ci.extent = props.imageGranularity;
      if (i == 2) {
         ci.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
         ci.arrayLayers = 6;
         ci.extent.height = ci.extent.width;
      } else {
         ci.extent.width *= 2;
      }
      CHECK(vkCreateImage(dev, &ci, NULL, &image[i]));
      vkGetImageMemoryRequirements(dev, image[i], &req);
      assert(i == 2 || req.size == 2 * req.alignment);
      backing[i] = allocate(req);
      for (unsigned j = 0; j < 2; j++) {
         blocks[i][j].extent = props.imageGranularity;
         blocks[i][j].offset.x = j * props.imageGranularity.width;
         blocks[i][j].subresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
         blocks[i][j].memoryOffset = j * req.alignment;
         if (i == 2) {
            blocks[i][j].extent = ci.extent;
            blocks[i][j].offset.x = 0;
            blocks[i][j].subresource.arrayLayer = j * 5;
            blocks[i][j].memoryOffset = j * req.size / 6;
         }
      }
      binds[i] = (VkSparseImageMemoryBindInfo){image[i], 2, blocks[i]};
      VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, ci.arrayLayers};
      CHECK(vkCreateImageView(dev, &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = image[i],
         .format = ci.format, .viewType = i == 2 ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_2D, .subresourceRange = range,
      }, NULL, &view[i]));
      images[i] = (VkDescriptorImageInfo){i == 2 ? sampler : i ? aniso : VK_NULL_HANDLE, view[i], VK_IMAGE_LAYOUT_GENERAL};
      barriers[i] = (VkImageMemoryBarrier) {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL, .image = image[i], .subresourceRange = range,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      };
   }
   VkDescriptorPool pool;
   CHECK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1, .poolSizeCount = 4, .pPoolSizes = sizes,
   }, NULL, &pool));
   VkDescriptorSetLayout layout;
   CHECK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 4, .pBindings = bindings,
   }, NULL, &layout));
   VkDescriptorSet set;
   CHECK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &layout,
   }, &set));
   for (unsigned i = 0; i < 4; i++)
      writes[i].dstSet = set;
   vkUpdateDescriptorSets(dev, 4, writes, 0, NULL);
   VkPipelineLayout pl;
   CHECK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &layout,
   }, NULL, &pl));
   FILE *file = fopen(argv[1], "rb");
   if (!file)
      return 2;
   uint32_t spv[16384];
   size_t bytes = fread(spv, 1, sizeof(spv), file);
   fclose(file);
   VkShaderModule module;
   CHECK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = bytes, .pCode = spv,
   }, NULL, &module));
   VkPipeline pipe;
   CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &(VkComputePipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = pl,
      .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                 .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main" },
   }, NULL, &pipe));
   VkCommandPool commands;
   CHECK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   }, NULL, &commands));
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = commands, .commandBufferCount = 1,
   }, &cmd));
   CHECK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }));
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0, 0, NULL, 0, NULL, 3, barriers);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, NULL);
   vkCmdDispatch(cmd, 2, 1, 1);
   VkMemoryBarrier host = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                        0, 1, &host, 0, NULL, 0, NULL);
   CHECK(vkEndCommandBuffer(cmd));
   VkSemaphore gate;
   CHECK(vkCreateSemaphore(dev, &(VkSemaphoreCreateInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO}, NULL, &gate));
   VkFence fence;
   CHECK(vkCreateFence(dev, &(VkFenceCreateInfo){.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}, NULL, &fence));
   for (unsigned mask = 0; mask < 4; mask++) {
      memset(words, 0xcd, 64);
      for (unsigned i = 0; i < 3; i++)
         for (unsigned j = 0; j < 2; j++)
            blocks[i][j].memory = mask & (1 << j) ? backing[i] : VK_NULL_HANDLE;
      CHECK(vkQueueBindSparse(bind_queue, 1, &(VkBindSparseInfo){
         .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, .imageBindCount = 3, .pImageBinds = binds,
         .signalSemaphoreCount = 1, .pSignalSemaphores = &gate,
      }, VK_NULL_HANDLE));
      VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      CHECK(vkQueueSubmit(compute, 1, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .waitSemaphoreCount = 1, .pWaitSemaphores = &gate, .pWaitDstStageMask = &stage,
         .commandBufferCount = 1, .pCommandBuffers = &cmd,
      }, fence));
      CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 3000000000ull));
      CHECK(vkResetFences(dev, 1, &fence));
      for (unsigned i = 0; i < 16; i++) {
         unsigned expected = i < 8 ? (mask & (1 << (i / 4)) ? 100 + (i / 4) * 10 + i % 4 : 0) :
                             i < 10 ? (mask >> (i - 8)) & 1 : i < 13 ? mask == 3 : 0xcdcdcdcd;
         if (words[i] != expected) {
            fprintf(stderr, "mask %u word %u got %x expected %x\n", mask, i, words[i], expected);
            abort();
         }
      }
   }
   vkDestroySemaphore(dev, gate, NULL);
   vkDestroyFence(dev, fence, NULL);
   vkDestroyCommandPool(dev, commands, NULL);
   vkDestroyPipeline(dev, pipe, NULL);
   vkDestroyPipelineLayout(dev, pl, NULL);
   vkDestroyShaderModule(dev, module, NULL);
   vkDestroyDescriptorPool(dev, pool, NULL);
   vkDestroyDescriptorSetLayout(dev, layout, NULL);
   vkDestroySampler(dev, aniso, NULL);
   vkDestroySampler(dev, sampler, NULL);
   for (unsigned i = 0; i < 3; i++) {
      vkDestroyImageView(dev, view[i], NULL);
      vkDestroyImage(dev, image[i], NULL);
      vkFreeMemory(dev, backing[i], NULL);
   }
   vkUnmapMemory(dev, result);
   vkDestroyBuffer(dev, output, NULL);
   vkFreeMemory(dev, result, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
   puts("Sparse 4x read/write, linear sampling and cross-queue rebind PASS");
}
