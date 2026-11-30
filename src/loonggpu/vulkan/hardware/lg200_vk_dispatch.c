/* SPDX-License-Identifier: MIT */
/* LG200 Vulkan compute dispatch probe: real SPIR-V, pipeline, descriptor,
 * dispatch and readback through the ICD, the kernel UAPI and the GPU. */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef LG200_SUBGROUP_PROBE
#include "lg200_subgroup_dispatch_spv.h"
#define LG200_DISPATCH_SPV lg200_subgroup_dispatch_spv
#define LG200_DISPATCH_SPV_LEN lg200_subgroup_dispatch_spv_len
#define WORDS 74u
#define DISPATCH_GROUPS 2u
#elif defined(LG200_CROSS_ENGINE_PROBE)
#include "lg200_cross_engine_spv.h"
#define LG200_DISPATCH_SPV lg200_cross_engine_spv
#define LG200_DISPATCH_SPV_LEN lg200_cross_engine_spv_len
#define WORDS 64u
#define DISPATCH_GROUPS 2u
#else
#include "lg200_dispatch_spv.h"
#define LG200_DISPATCH_SPV lg200_dispatch_spv
#define LG200_DISPATCH_SPV_LEN lg200_dispatch_spv_len
#define WORDS 64u
#define DISPATCH_GROUPS WORDS
#endif

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
   fprintf(stderr, "%s -> %d (line %d)\n", #x, (int)r_, __LINE__); return 1; } } while (0)

#define GUARD_WORDS 4u
#ifdef LG200_CROSS_ENGINE_PROBE
#define CROSS_ENGINE_REPEATS 4u
#define BUFFER_WORDS ((CROSS_ENGINE_REPEATS + 1u) * WORDS + GUARD_WORDS)
#define XFER_FILL 0x5a5a5a5au
#else
#define BUFFER_WORDS (WORDS + GUARD_WORDS)
#endif
#define BYTES (BUFFER_WORDS * sizeof(uint32_t))
#define FILL 0xa5u

static VkAllocationCallbacks *no_alloc;

int main(void)
{
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "lg200-dispatch-probe",
      .apiVersion = VK_API_VERSION_1_0,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&ici, no_alloc, &instance));

   uint32_t count = 0;
   CHECK(vkEnumeratePhysicalDevices(instance, &count, NULL));
   if (!count) { fprintf(stderr, "no physical device\n"); return 1; }
   VkPhysicalDevice *devs = calloc(count, sizeof(*devs));
   CHECK(vkEnumeratePhysicalDevices(instance, &count, devs));
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(devs[0], &props);
   printf("device: %s\n", props.deviceName);
#ifdef LG200_SUBGROUP_PROBE
   VkPhysicalDeviceFeatures supported_features;
   vkGetPhysicalDeviceFeatures(devs[0], &supported_features);
   if (!supported_features.shaderInt64) {
      fprintf(stderr, "subgroup mask probe requires shaderInt64\n");
      return 1;
   }
#endif

   uint32_t families = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(devs[0], &families, NULL);
   VkQueueFamilyProperties *fprops = calloc(families, sizeof(*fprops));
   vkGetPhysicalDeviceQueueFamilyProperties(devs[0], &families, fprops);
   uint32_t family = UINT32_MAX;
   for (uint32_t i = 0; i < families; i++)
      if ((fprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && fprops[i].queueCount) {
         family = i;
         break;
      }
   if (family == UINT32_MAX) {
      fprintf(stderr, "SKIP: selected Vulkan device has no compute queue\n");
      return 77;
   }

   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
#ifdef LG200_SUBGROUP_PROBE
      .enabledExtensionCount = 2,
      .ppEnabledExtensionNames = (const char *[]){
         VK_EXT_SHADER_SUBGROUP_BALLOT_EXTENSION_NAME,
         VK_EXT_SHADER_SUBGROUP_VOTE_EXTENSION_NAME,
      },
      .pEnabledFeatures = &(VkPhysicalDeviceFeatures){
         .shaderInt64 = VK_TRUE,
      },
#endif
   };
   VkDevice device;
   CHECK(vkCreateDevice(devs[0], &dci, no_alloc, &device));
   VkQueue queue;
   vkGetDeviceQueue(device, family, 0, &queue);

   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = BYTES,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   VkBuffer buffer;
   CHECK(vkCreateBuffer(device, &bci, no_alloc, &buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(device, buffer, &req);
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(devs[0], &mp);
   uint32_t type = UINT32_MAX;
   for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
      if ((req.memoryTypeBits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
          (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
         type = i;
         break;
      }
   if (type == UINT32_MAX) { fprintf(stderr, "no host-visible coherent memory type\n"); return 1; }
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory memory;
   CHECK(vkAllocateMemory(device, &mai, no_alloc, &memory));
   CHECK(vkBindBufferMemory(device, buffer, memory, 0));

   void *map = NULL;
   CHECK(vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &map));
   uint32_t *words = map;
   for (unsigned i = 0; i < BYTES / 4; i++)
      words[i] = FILL;
   vkUnmapMemory(device, memory);

   VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   VkDescriptorSetLayoutCreateInfo dsci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   VkDescriptorSetLayout set_layout;
   CHECK(vkCreateDescriptorSetLayout(device, &dsci, no_alloc, &set_layout));

   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
   };
   VkPipelineLayout pipeline_layout;
   CHECK(vkCreatePipelineLayout(device, &plci, no_alloc, &pipeline_layout));

   VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = LG200_DISPATCH_SPV_LEN,
      .pCode = (const uint32_t *)LG200_DISPATCH_SPV,
   };
   VkShaderModule module;
   CHECK(vkCreateShaderModule(device, &smci, no_alloc, &module));

   VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = module,
         .pName = "main",
      },
      .layout = pipeline_layout,
   };
   VkPipeline pipeline;
   CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, no_alloc, &pipeline));

   VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
   VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &size,
   };
   VkDescriptorPool pool;
   CHECK(vkCreateDescriptorPool(device, &dpci, no_alloc, &pool));
   VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   };
   VkDescriptorSet set;
   CHECK(vkAllocateDescriptorSets(device, &dsai, &set));
   VkDescriptorBufferInfo info = {.buffer = buffer, .offset = 0, .range = WORDS * sizeof(uint32_t)};
   VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &info,
   };
   vkUpdateDescriptorSets(device, 1, &write, 0, NULL);

   VkCommandPoolCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = family,
   };
   VkCommandPool cmd_pool;
   CHECK(vkCreateCommandPool(device, &pci, no_alloc, &cmd_pool));
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cmd_pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(device, &cbai, &cmd));
   VkCommandBufferBeginInfo cbbi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(vkBeginCommandBuffer(cmd, &cbbi));
#ifdef LG200_CROSS_ENGINE_PROBE
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1,
                           &set, 0, NULL);
   for (unsigned iteration = 0; iteration < CROSS_ENGINE_REPEATS; iteration++) {
      const uint32_t fill = XFER_FILL ^ (iteration * 0x01010101u);
      vkCmdFillBuffer(cmd, buffer, 0, WORDS * sizeof(uint32_t), fill);
      VkBufferMemoryBarrier transfer_to_compute = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .buffer = buffer,
         .offset = 0,
         .size = WORDS * sizeof(uint32_t),
      };
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                           0, NULL, 1, &transfer_to_compute, 0, NULL);
      vkCmdDispatch(cmd, DISPATCH_GROUPS, 1, 1);
      VkBufferMemoryBarrier compute_to_transfer = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .buffer = buffer,
         .offset = 0,
         .size = WORDS * sizeof(uint32_t),
      };
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                           0, NULL, 1, &compute_to_transfer, 0, NULL);
      VkBufferCopy copy = {
         .srcOffset = 0,
         .dstOffset = (iteration + 1u) * WORDS * sizeof(uint32_t),
         .size = WORDS * sizeof(uint32_t),
      };
      vkCmdCopyBuffer(cmd, buffer, buffer, 1, &copy);
   }
   VkBufferMemoryBarrier transfer_to_host = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = buffer,
      .offset = WORDS * sizeof(uint32_t),
      .size = CROSS_ENGINE_REPEATS * WORDS * sizeof(uint32_t),
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, 0,
                        0, NULL, 1, &transfer_to_host, 0, NULL);
#else
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1,
                           &set, 0, NULL);
   vkCmdDispatch(cmd, DISPATCH_GROUPS, 1, 1);
   VkBufferMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = buffer,
      .offset = 0,
      .size = VK_WHOLE_SIZE,
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                        0, 0, NULL, 1, &barrier, 0, NULL);
#endif
   CHECK(vkEndCommandBuffer(cmd));

   VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   VkFence fence;
   CHECK(vkCreateFence(device, &fci, no_alloc, &fence));
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   CHECK(vkQueueSubmit(queue, 1, &si, fence));
   CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, 5000000000ull));
   printf("dispatch completed\n");

   CHECK(vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &map));
   words = map;
   unsigned bad = 0;
#ifdef LG200_CROSS_ENGINE_PROBE
   for (unsigned i = 0; i < WORDS; i++) {
      const uint32_t last_fill =
         XFER_FILL ^ ((CROSS_ENGINE_REPEATS - 1u) * 0x01010101u);
      if (words[i] != (last_fill ^ UINT32_MAX))
         bad++;
      for (unsigned iteration = 0; iteration < CROSS_ENGINE_REPEATS; iteration++) {
         const uint32_t fill = XFER_FILL ^ (iteration * 0x01010101u);
         if (words[(iteration + 1u) * WORDS + i] != (fill ^ UINT32_MAX))
            bad++;
      }
   }
   unsigned guard_errors = 0;
   for (unsigned i = (CROSS_ENGINE_REPEATS + 1u) * WORDS; i < BUFFER_WORDS; i++)
      guard_errors += words[i] != FILL;
#else
   for (unsigned i = 0; i < WORDS; i++)
      if (words[i] != 0x12340000u + i) {
         if (!bad)
            printf("first mismatch at %u: 0x%08x (expected 0x%08x)\n", i, words[i],
                   0x12340000u + i);
         bad++;
      }
   unsigned guard_errors = 0;
   for (unsigned i = WORDS; i < WORDS + GUARD_WORDS; i++)
      guard_errors += words[i] != FILL;
#endif
   vkUnmapMemory(device, memory);
#ifdef LG200_CROSS_ENGINE_PROBE
   printf("readback: %u/%u producer and repeated-copy words wrong, %u/%u guard words changed\n",
          bad, (CROSS_ENGINE_REPEATS + 1u) * WORDS, guard_errors, GUARD_WORDS);
#else
   printf("readback: %u/%u words wrong, %u/%u guard words changed\n",
          bad, WORDS, guard_errors, GUARD_WORDS);
#endif

   vkDestroyFence(device, fence, no_alloc);
   vkDestroyCommandPool(device, cmd_pool, no_alloc);
   vkDestroyDescriptorPool(device, pool, no_alloc);
   vkDestroyPipeline(device, pipeline, no_alloc);
   vkDestroyShaderModule(device, module, no_alloc);
   vkDestroyPipelineLayout(device, pipeline_layout, no_alloc);
   vkDestroyDescriptorSetLayout(device, set_layout, no_alloc);
   vkDestroyBuffer(device, buffer, no_alloc);
   vkFreeMemory(device, memory, no_alloc);
   vkDestroyDevice(device, no_alloc);
   vkDestroyInstance(instance, no_alloc);
   free(devs); free(fprops);
   if (bad || guard_errors) { printf("FAIL\n"); return 1; }
#ifdef LG200_CROSS_ENGINE_PROBE
   printf("PASS: XDMA fill -> CPIPE dispatch -> XDMA copy -> host readback\n");
#elif defined(LG200_SUBGROUP_PROBE)
   printf("PASS: CPIPE subgroup ballot, vote, lane masks and gather\n");
#else
   printf("PASS: SPIR-V compute dispatch through the ICD and the GPU\n");
#endif
   return 0;
}
