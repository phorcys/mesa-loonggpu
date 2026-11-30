/* SPDX-License-Identifier: MIT */
/* LG200 pipeline cache probe: create a compute pipeline twice through a
 * VkPipelineCache, export the cache, import it into a fresh cache and create the
 * pipeline again.  Run with LOONGGPU_DEBUG=1 to see hit/miss lines. */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lg200_dispatch_spv.h"

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
   fprintf(stderr, "%s -> %d (line %d)\n", #x, (int)r_, __LINE__); return 1; } } while (0)

static VkDevice device;
static VkComputePipelineCreateInfo make_ci(VkShaderModule module, VkPipelineLayout layout)
{
   VkComputePipelineCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = module,
         .pName = "main",
      },
      .layout = layout,
   };
   return ci;
}

int main(void)
{
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "lg200-cache-probe",
      .apiVersion = VK_API_VERSION_1_3,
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

   uint32_t families = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(devs[0], &families, NULL);
   VkQueueFamilyProperties *fprops = calloc(families, sizeof(*fprops));
   vkGetPhysicalDeviceQueueFamilyProperties(devs[0], &families, fprops);
   uint32_t family = UINT32_MAX;
   for (uint32_t i = 0; i < families; i++)
      if ((fprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && fprops[i].queueCount) {
         family = i;
         break;
      }
   if (family == UINT32_MAX) { fprintf(stderr, "no graphics queue family\n"); return 1; }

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
   };
   CHECK(vkCreateDevice(devs[0], &dci, NULL, &device));

   VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(lg200_dispatch_spv),
      .pCode = (const uint32_t *)lg200_dispatch_spv,
   };
   VkShaderModule module;
   CHECK(vkCreateShaderModule(device, &smci, NULL, &module));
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
   CHECK(vkCreateDescriptorSetLayout(device, &dsci, NULL, &set_layout));
   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &set_layout,
   };
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(device, &plci, NULL, &layout));

   VkPipelineCacheCreateInfo pcci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
   };
   VkPipelineCache cache;
   CHECK(vkCreatePipelineCache(device, &pcci, NULL, &cache));

   VkComputePipelineCreateInfo ci = make_ci(module, layout);
   VkPipeline first = VK_NULL_HANDLE, second = VK_NULL_HANDLE;
   CHECK(vkCreateComputePipelines(device, cache, 1, &ci, NULL, &first));
   CHECK(vkCreateComputePipelines(device, cache, 1, &ci, NULL, &second));

   size_t size = 0;
   CHECK(vkGetPipelineCacheData(device, cache, &size, NULL));
   printf("cache data: %zu bytes\n", size);
   if (size <= 32) { fprintf(stderr, "cache exported nothing\n"); return 1; }
   void *data = malloc(size);
   size_t written = size;
   CHECK(vkGetPipelineCacheData(device, cache, &written, data));
   if (written != size) { fprintf(stderr, "cache size changed\n"); return 1; }

   /* A fresh cache built from the exported data must create the same pipeline. */
   VkPipelineCacheCreateInfo imported = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
      .initialDataSize = written,
      .pInitialData = data,
   };
   VkPipelineCache restored;
   CHECK(vkCreatePipelineCache(device, &imported, NULL, &restored));
   VkPipeline third = VK_NULL_HANDLE;
   CHECK(vkCreateComputePipelines(device, restored, 1, &ci, NULL, &third));

   CHECK(vkMergePipelineCaches(device, cache, 1, &restored));

   vkDestroyPipeline(device, first, NULL);
   vkDestroyPipeline(device, second, NULL);
   vkDestroyPipeline(device, third, NULL);
   vkDestroyPipelineCache(device, restored, NULL);
   vkDestroyPipelineCache(device, cache, NULL);
   vkDestroyPipelineLayout(device, layout, NULL);
   vkDestroyDescriptorSetLayout(device, set_layout, NULL);
   vkDestroyShaderModule(device, module, NULL);
   vkDestroyDevice(device, NULL);
   vkDestroyInstance(instance, NULL);
   free(devs); free(fprops); free(data);
   printf("PASS: pipeline cache create, reuse, export, import and merge\n");
   return 0;
}
