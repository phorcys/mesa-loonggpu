/* SPDX-License-Identifier: MIT */
/* LG200 WSI semantics probe: acquire fences/semaphores, present waits and a
 * swapchain recreation, all on a headless surface so the console is untouched. */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
   fprintf(stderr, "%s -> %d (line %d)\n", #x, (int)r_, __LINE__); return 1; } } while (0)

static VkDevice device;
static VkQueue queue;
static VkSurfaceKHR surface;

static int make_instance(VkInstance *instance)
{
   const char *exts[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME};
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "lg200-wsi-semantics",
      .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
      .enabledExtensionCount = 2,
      .ppEnabledExtensionNames = exts,
   };
   CHECK(vkCreateInstance(&ici, NULL, instance));

   VkHeadlessSurfaceCreateInfoEXT hci = {
      .sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT,
   };
   CHECK(vkCreateHeadlessSurfaceEXT(*instance, &hci, NULL, &surface));
   return 0;
}

static int make_device(VkInstance instance, VkPhysicalDevice *phys, uint32_t *family)
{
   uint32_t count = 0;
   CHECK(vkEnumeratePhysicalDevices(instance, &count, NULL));
   if (!count) { fprintf(stderr, "no physical device\n"); return 1; }
   VkPhysicalDevice *devs = calloc(count, sizeof(*devs));
   CHECK(vkEnumeratePhysicalDevices(instance, &count, devs));
   *phys = devs[0];

   uint32_t families = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(devs[0], &families, NULL);
   VkQueueFamilyProperties *fprops = calloc(families, sizeof(*fprops));
   vkGetPhysicalDeviceQueueFamilyProperties(devs[0], &families, fprops);
   *family = UINT32_MAX;
   for (uint32_t i = 0; i < families; i++) {
      VkBool32 supported = VK_FALSE;
      CHECK(vkGetPhysicalDeviceSurfaceSupportKHR(devs[0], i, surface, &supported));
      if (supported && (fprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
         *family = i;
         break;
      }
   }
   if (*family == UINT32_MAX) { fprintf(stderr, "no present-capable graphics family\n"); return 1; }

   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = *family,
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
   CHECK(vkCreateDevice(devs[0], &dci, NULL, &device));
   vkGetDeviceQueue(device, *family, 0, &queue);
   return 0;
}

static int make_swapchain(VkSurfaceCapabilitiesKHR *caps, VkSurfaceFormatKHR *fmt,
                          VkSwapchainKHR old, VkSwapchainKHR *swapchain,
                          uint32_t *image_count, VkImage **images)
{
   VkSwapchainCreateInfoKHR sci = {
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
      .surface = surface,
      .minImageCount = caps->minImageCount + 1,
      .imageFormat = fmt->format,
      .imageColorSpace = fmt->colorSpace,
      .imageExtent = {64, 64},
      .imageArrayLayers = 1,
      .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
      .presentMode = VK_PRESENT_MODE_FIFO_KHR,
      .clipped = VK_TRUE,
      .oldSwapchain = old,
   };
   CHECK(vkCreateSwapchainKHR(device, &sci, NULL, swapchain));
   CHECK(vkGetSwapchainImagesKHR(device, *swapchain, image_count, NULL));
   *images = calloc(*image_count, sizeof(**images));
   CHECK(vkGetSwapchainImagesKHR(device, *swapchain, image_count, *images));
   return 0;
}

/* Render-free submit: consume the acquire semaphore and signal a present one. */
static int submit_wait_signal(VkSemaphore wait, VkSemaphore signal, VkFence fence)
{
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .waitSemaphoreCount = wait ? 1 : 0,
      .pWaitSemaphores = &wait,
      .pWaitDstStageMask = (VkPipelineStageFlags[]){VK_PIPELINE_STAGE_ALL_COMMANDS_BIT},
      .signalSemaphoreCount = signal ? 1 : 0,
      .pSignalSemaphores = &signal,
   };
   CHECK(vkQueueSubmit(queue, 1, &si, fence));
   return 0;
}

int main(void)
{
   VkInstance instance;
   VkPhysicalDevice phys;
   uint32_t family = 0;

   if (make_instance(&instance) || make_device(instance, &phys, &family))
      return 1;

   VkSurfaceCapabilitiesKHR caps;
   CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surface, &caps));
   uint32_t formats = 0;
   CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &formats, NULL));
   VkSurfaceFormatKHR *fmts = calloc(formats, sizeof(*fmts));
   CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &formats, fmts));

   VkSwapchainKHR swapchain;
   uint32_t image_count = 0;
   VkImage *images = NULL;
   if (make_swapchain(&caps, &fmts[0], VK_NULL_HANDLE, &swapchain, &image_count, &images))
      return 1;
   printf("swapchain %u images\n", image_count);

   VkSemaphoreCreateInfo semci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
   VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   VkSemaphore acquire_sem, present_sem;
   VkFence fence;
   CHECK(vkCreateSemaphore(device, &semci, NULL, &acquire_sem));
   CHECK(vkCreateSemaphore(device, &semci, NULL, &present_sem));
   CHECK(vkCreateFence(device, &fci, NULL, &fence));

   /* Acquire with a fence: the image is available immediately. */
   uint32_t index = UINT32_MAX;
   CHECK(vkAcquireNextImageKHR(device, swapchain, 0, VK_NULL_HANDLE, fence, &index));
   CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, 2000000000ull));
   CHECK(vkResetFences(device, 1, &fence));
   if (index >= image_count) { fprintf(stderr, "index %u out of %u\n", index, image_count); return 1; }
   printf("acquire fence: image %u\n", index);

   /* Acquire with a semaphore, consume it in a submit, present with its wait. */
   CHECK(vkAcquireNextImageKHR(device, swapchain, 2000000000ull, acquire_sem,
                               VK_NULL_HANDLE, &index));
   if (submit_wait_signal(acquire_sem, present_sem, fence))
      return 1;
   CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, 2000000000ull));
   CHECK(vkResetFences(device, 1, &fence));

   VkPresentInfoKHR present = {
      .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
      .waitSemaphoreCount = 1,
      .pWaitSemaphores = &present_sem,
      .swapchainCount = 1,
      .pSwapchains = &swapchain,
      .pImageIndices = &index,
   };
   CHECK(vkQueuePresentKHR(queue, &present));
   printf("present with wait semaphore: image %u\n", index);

   /* Recreate with oldSwapchain while the old one is still alive, then destroy
    * it immediately: the spec allows that as soon as creation succeeded. */
   VkSwapchainKHR recreated;
   uint32_t new_count = 0;
   VkImage *new_images = NULL;
   if (make_swapchain(&caps, &fmts[0], swapchain, &recreated, &new_count, &new_images))
      return 1;
   vkDestroySwapchainKHR(device, swapchain, NULL);
   free(images);

   CHECK(vkAcquireNextImageKHR(device, recreated, 0, acquire_sem, VK_NULL_HANDLE, &index));
   if (submit_wait_signal(acquire_sem, present_sem, fence))
      return 1;
   CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, 2000000000ull));
   CHECK(vkResetFences(device, 1, &fence));
   VkPresentInfoKHR present2 = present;
   present2.pSwapchains = &recreated;
   CHECK(vkQueuePresentKHR(queue, &present2));
   CHECK(vkQueueWaitIdle(queue));

   vkDestroySwapchainKHR(device, recreated, NULL);
   free(new_images);
   vkDestroyFence(device, fence, NULL);
   vkDestroySemaphore(device, present_sem, NULL);
   vkDestroySemaphore(device, acquire_sem, NULL);
   vkDestroyDevice(device, NULL);
   vkDestroySurfaceKHR(instance, surface, NULL);
   vkDestroyInstance(instance, NULL);

   printf("PASS: acquire fence, acquire semaphore, present wait and swapchain recreation\n");
   return 0;
}
