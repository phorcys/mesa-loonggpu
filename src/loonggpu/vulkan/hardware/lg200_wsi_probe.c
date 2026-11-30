/* SPDX-License-Identifier: MIT */
/* LG200 headless WSI probe: surface, swapchain, acquire, present, per image. */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
   fprintf(stderr, "%s -> %d (line %d)\n", #x, (int)r_, __LINE__); return 1; } } while (0)

int main(void)
{
   const char *exts[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME};
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "lg200-wsi-probe",
      .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
      .enabledExtensionCount = 2,
      .ppEnabledExtensionNames = exts,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&ici, NULL, &instance));

   VkHeadlessSurfaceCreateInfoEXT hci = {
      .sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT,
   };
   VkSurfaceKHR surface;
   CHECK(vkCreateHeadlessSurfaceEXT(instance, &hci, NULL, &surface));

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
   for (uint32_t i = 0; i < families; i++) {
      VkBool32 supported = VK_FALSE;
      CHECK(vkGetPhysicalDeviceSurfaceSupportKHR(devs[0], i, surface, &supported));
      if (supported && (fprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
         family = i;
         break;
      }
   }
   if (family == UINT32_MAX) { fprintf(stderr, "no present-capable graphics family\n"); return 1; }
   printf("present family %u\n", family);

   VkSurfaceCapabilitiesKHR caps;
   CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(devs[0], surface, &caps));
   printf("caps: images %u..%u current %ux%u\n", caps.minImageCount,
          caps.maxImageCount, caps.currentExtent.width, caps.currentExtent.height);
   uint32_t formats = 0;
   CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(devs[0], surface, &formats, NULL));
   VkSurfaceFormatKHR *fmts = calloc(formats, sizeof(*fmts));
   CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(devs[0], surface, &formats, fmts));
   printf("formats: %u (first %u/%u)\n", formats, fmts[0].format, fmts[0].colorSpace);

   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   const char *dexts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = 1,
      .ppEnabledExtensionNames = dexts,
   };
   VkDevice device;
   CHECK(vkCreateDevice(devs[0], &dci, NULL, &device));
   VkQueue queue;
   vkGetDeviceQueue(device, family, 0, &queue);

   VkSwapchainCreateInfoKHR sci = {
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
      .surface = surface,
      .minImageCount = caps.minImageCount + 1,
      .imageFormat = fmts[0].format,
      .imageColorSpace = fmts[0].colorSpace,
      .imageExtent = {64, 64},
      .imageArrayLayers = 1,
      .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .preTransform = caps.supportedTransforms ? caps.supportedTransforms : VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
      .presentMode = VK_PRESENT_MODE_FIFO_KHR,
      .clipped = VK_TRUE,
   };
   VkSwapchainKHR swapchain;
   CHECK(vkCreateSwapchainKHR(device, &sci, NULL, &swapchain));
   uint32_t images = 0;
   CHECK(vkGetSwapchainImagesKHR(device, swapchain, &images, NULL));
   VkImage *imgs = calloc(images, sizeof(*imgs));
   CHECK(vkGetSwapchainImagesKHR(device, swapchain, &images, imgs));
   printf("swapchain: %u images\n", images);

   VkSemaphoreCreateInfo semci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
   VkSemaphore acquire_sem, present_sem;
   CHECK(vkCreateSemaphore(device, &semci, NULL, &acquire_sem));
   CHECK(vkCreateSemaphore(device, &semci, NULL, &present_sem));
   VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   VkFence fence;
   CHECK(vkCreateFence(device, &fci, NULL, &fence));

   unsigned presented = 0;
   for (unsigned i = 0; i < images * 2; i++) {
      uint32_t index = UINT32_MAX;
      CHECK(vkAcquireNextImageKHR(device, swapchain, 2000000000ull, acquire_sem,
                                  VK_NULL_HANDLE, &index));
      VkSubmitInfo si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .waitSemaphoreCount = 1,
         .pWaitSemaphores = &acquire_sem,
         .pWaitDstStageMask = (VkPipelineStageFlags[]){VK_PIPELINE_STAGE_TRANSFER_BIT},
         .signalSemaphoreCount = 1,
         .pSignalSemaphores = &present_sem,
      };
      CHECK(vkQueueSubmit(queue, 1, &si, fence));
      CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, 2000000000ull));
      CHECK(vkResetFences(device, 1, &fence));
      VkPresentInfoKHR pi = {
         .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
         .waitSemaphoreCount = 1,
         .pWaitSemaphores = &present_sem,
         .swapchainCount = 1,
         .pSwapchains = &swapchain,
         .pImageIndices = &index,
      };
      CHECK(vkQueuePresentKHR(queue, &pi));
      presented++;
   }
   CHECK(vkDeviceWaitIdle(device));
   printf("presented %u frames\n", presented);

   vkDestroyFence(device, fence, NULL);
   vkDestroySemaphore(device, present_sem, NULL);
   vkDestroySemaphore(device, acquire_sem, NULL);
   vkDestroySwapchainKHR(device, swapchain, NULL);
   vkDestroyDevice(device, NULL);
   vkDestroySurfaceKHR(instance, surface, NULL);
   vkDestroyInstance(instance, NULL);
   free(devs); free(fprops); free(fmts); free(imgs);
   printf("PASS: headless surface, swapchain, acquire and present\n");
   return 0;
}
