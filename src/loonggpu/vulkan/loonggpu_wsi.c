/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Vulkan presentation for Wayland, X11, headless and direct KMS display.
 *
 * Headless presentation has no scanout target and returns successfully once the
 * caller's semaphores are satisfied.  Display presentation owns scanout BOs,
 * creates KMS framebuffers through the primary node, and submits atomic flips
 * for the connector/CRTC selected by VK_KHR_display.
 *
 * The current LG200 contract is intentionally narrow: primary scanout is
 * linear and 1:1 with the cached connector mode, and present waits for the
 * queue-ordered image completion before the atomic flip because this kernel
 * does not expose a plane input-fence property.  Hotplug invalidation remains
 * outside this file's current contract.
 */
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <drm_fourcc.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

#include "loonggpu_private.h"
#include "vk_common_entrypoints.h"

#include "loonggpu_entrypoints.h"
#include "wsi_common_drm.h"
#include "wsi_common_entrypoints.h"
#include "wsi_common_private.h"
#include "util/stack_array.h"

#include "loonggpu_format.h"

#include "util/macros.h"
#include "util/os_time.h"

/* The display engine scans aligned rows: the same stride alignment the kernel's
 * dumb-buffer path applies (LOONGGPU_CRTC_STRIDE_ALIGN). */
#define LOONGGPU_SCANOUT_PITCH_ALIGN 256

#include "vk_alloc.h"
#include "vk_util.h"

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
loonggpu_wsi_proc_addr(VkPhysicalDevice physical, const char *name)
{
   VK_FROM_HANDLE(loonggpu_physical_device, pdev, physical);
   return vk_instance_get_proc_addr_unchecked(pdev->vk.instance, name);
}

static bool
loonggpu_wsi_can_present(VkPhysicalDevice physical, int fd)
{
   VK_FROM_HANDLE(loonggpu_physical_device, pdev, physical);
   return wsi_common_drm_devices_equal(pdev->render_fd, fd);
}

VkResult
loonggpu_wsi_init(struct loonggpu_physical_device *pdev)
{
   VkResult result = wsi_device_init(
      &pdev->wsi, loonggpu_physical_device_to_handle(pdev),
      loonggpu_wsi_proc_addr, &pdev->vk.instance->alloc, -1, NULL,
      &(struct wsi_device_options){0});
   if (result != VK_SUCCESS)
      return result;

   pdev->wsi.supports_modifiers = true;
   /* LG200 DC scans XRGB8888/ARGB8888. Wide SDR swapchains require
    * compositor conversion and bypass the 32-bit BPIPE clear path. */
   pdev->wsi.prefer_bgra8_sdr = true;
   pdev->wsi.force_bgra8_unorm_first = true;
   pdev->wsi.can_present_on_device = loonggpu_wsi_can_present;
   /* Mixed window and local presents share one ordered wait submission. */
   pdev->wsi.order_present_without_waits = true;
   pdev->vk.wsi_device = &pdev->wsi;
   return VK_SUCCESS;
}

bool
loonggpu_window_swapchain(VkSwapchainKHR swapchain)
{
   STATIC_ASSERT(offsetof(struct loonggpu_swapchain, wsi) ==
                 offsetof(struct wsi_swapchain, wsi));
   const struct wsi_device *wsi = NULL;
   if (swapchain)
      memcpy(&wsi, (const char *)(uintptr_t)swapchain + offsetof(struct wsi_swapchain, wsi),
             sizeof(wsi));
   return wsi != NULL;
}

VkResult
loonggpu_create_window_image_alias(VkSwapchainKHR swapchain,
                                  const VkAllocationCallbacks *alloc,
                                  VkImage *image)
{
   VK_FROM_HANDLE(wsi_swapchain, chain, swapchain);
   return loonggpu_CreateImage(chain->device, &chain->image_info.create, alloc, image);
}

static bool loonggpu_swapchain_has_current_mode(
   const struct loonggpu_physical_device *pdev,
   const struct loonggpu_surface *surface);

static VkResult
loonggpu_wait_display_fence(struct loonggpu_device *device, VkFence fence)
{
   VK_FROM_HANDLE(vk_fence, vkfence, fence);
   VkResult status = vk_device_check_status(&device->vk);
   if (status != VK_SUCCESS)
      return status;
   VkResult result = vk_sync_wait(&device->vk,
                                  vk_fence_get_active_sync(vkfence), 0,
                                  VK_SYNC_WAIT_COMPLETE,
                                  os_time_get_absolute_timeout(UINT64_MAX));
   status = vk_device_check_status(&device->vk);
   return status != VK_SUCCESS ? status : result;
}

void
loonggpu_trace_event(const char *format, ...)
{
   static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
   static bool reported_failure;
   const char *path = getenv("LOONGGPU_TRACE");
   va_list args;
   FILE *f;

   if (!path)
      return;

   /*
    * Open per event: the host test truncates the file between runs, and a
    * cached stream with an old offset would append behind stale data.  The
    * mutex keeps concurrent submissions from interleaving one line.
    */
   pthread_mutex_lock(&lock);
   f = fopen(path, "a");
   if (!f) {
      if (!reported_failure) {
         reported_failure = true;
         if (getenv("LOONGGPU_DEBUG"))
            fprintf(stderr, "loonggpu: cannot open trace %s\n", path);
      }
      pthread_mutex_unlock(&lock);
      return;
   }
   va_start(args, format);
   vfprintf(f, format, args);
   va_end(args);
   fputc('\n', f);
   fflush(f);
   fclose(f);
   pthread_mutex_unlock(&lock);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateHeadlessSurfaceEXT(VkInstance _instance,
                                  const VkHeadlessSurfaceCreateInfoEXT *pCreateInfo,
                                  const VkAllocationCallbacks *pAllocator,
                                  VkSurfaceKHR *pSurface)
{
   VK_FROM_HANDLE(loonggpu_instance, instance, _instance);
   struct loonggpu_surface *surface;

   surface = vk_zalloc2(&instance->vk.alloc, pAllocator, sizeof(*surface), 8,
                        VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!surface)
      return vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);

   surface->base.platform = VK_ICD_WSI_PLATFORM_HEADLESS;
   if (getenv("LOONGGPU_DEBUG"))
      fprintf(stderr, "loonggpu: headless surface created %p\n",
              (void *)surface);

   *pSurface = (VkSurfaceKHR)(uintptr_t)surface;

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroySurfaceKHR(VkInstance _instance, VkSurfaceKHR _surface,
                           const VkAllocationCallbacks *pAllocator)
{
   wsi_DestroySurfaceKHR(_instance, _surface, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetPhysicalDeviceSurfaceSupportKHR(VkPhysicalDevice physicalDevice,
                                            uint32_t queueFamilyIndex,
                                            VkSurfaceKHR surface,
                                            VkBool32 *pSupported)
{
   if (loonggpu_window_surface(surface))
      return wsi_GetPhysicalDeviceSurfaceSupportKHR(physicalDevice, queueFamilyIndex,
                                                   surface, pSupported);

   /* The one queue family can present: presentation is a no-op. */
   *pSupported = queueFamilyIndex == 0;

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetPhysicalDeviceSurfaceCapabilitiesKHR(
   VkPhysicalDevice physicalDevice, VkSurfaceKHR _surface,
   VkSurfaceCapabilitiesKHR *pSurfaceCapabilities)
{
   if (loonggpu_window_surface(_surface))
      return wsi_GetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice, _surface,
                                                        pSurfaceCapabilities);

   VK_FROM_HANDLE(loonggpu_surface, surface, _surface);

   *pSurfaceCapabilities = (VkSurfaceCapabilitiesKHR) {
      .minImageCount = 2,
      .maxImageCount = 0,
      /* Whoever consumes the swapchain decides its size. */
      .currentExtent = { UINT32_MAX, UINT32_MAX },
      .minImageExtent = { 1, 1 },
      .maxImageExtent = { 4096, 2160 },
      .maxImageArrayLayers = 1,
      .supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
      .supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   /* LG200 primary scanout is a 1:1 linear plane.  The KMS contract rejects
    * source/destination scaling, so a display swapchain has the connector's
    * mode extent exactly. */
   if (surface->display) {
      pSurfaceCapabilities->currentExtent =
         (VkExtent2D) { surface->width, surface->height };
      pSurfaceCapabilities->minImageExtent = pSurfaceCapabilities->currentExtent;
      pSurfaceCapabilities->maxImageExtent = pSurfaceCapabilities->currentExtent;
      pSurfaceCapabilities->supportedUsageFlags |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetPhysicalDeviceSurfaceFormatsKHR(VkPhysicalDevice physicalDevice,
                                            VkSurfaceKHR surface,
                                            uint32_t *pSurfaceFormatCount,
                                            VkSurfaceFormatKHR *pSurfaceFormats)
{
   if (loonggpu_window_surface(surface))
      return wsi_GetPhysicalDeviceSurfaceFormatsKHR(physicalDevice, surface,
                                                   pSurfaceFormatCount, pSurfaceFormats);

   static const VkSurfaceFormatKHR formats[] = {
      { VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
      { VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
   };

   if (!pSurfaceFormats) {
      *pSurfaceFormatCount = ARRAY_SIZE(formats);
      return VK_SUCCESS;
   }

   uint32_t count = MIN2(*pSurfaceFormatCount, (uint32_t)ARRAY_SIZE(formats));

   memcpy(pSurfaceFormats, formats, count * sizeof(*formats));
   *pSurfaceFormatCount = count;

   return count == ARRAY_SIZE(formats) ? VK_SUCCESS : VK_INCOMPLETE;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetPhysicalDeviceSurfacePresentModesKHR(
   VkPhysicalDevice physicalDevice, VkSurfaceKHR surface,
   uint32_t *pPresentModeCount, VkPresentModeKHR *pPresentModes)
{
   if (loonggpu_window_surface(surface))
      return wsi_GetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface,
                                                        pPresentModeCount, pPresentModes);

   static const VkPresentModeKHR modes[] = {
      VK_PRESENT_MODE_FIFO_KHR,
      VK_PRESENT_MODE_MAILBOX_KHR,
      VK_PRESENT_MODE_IMMEDIATE_KHR,
   };

   if (!pPresentModes) {
      *pPresentModeCount = ARRAY_SIZE(modes);
      return VK_SUCCESS;
   }

   uint32_t count = MIN2(*pPresentModeCount, (uint32_t)ARRAY_SIZE(modes));

   memcpy(pPresentModes, modes, count * sizeof(*modes));
   *pPresentModeCount = count;

   return count == ARRAY_SIZE(modes) ? VK_SUCCESS : VK_INCOMPLETE;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetPhysicalDevicePresentRectanglesKHR(
   VkPhysicalDevice physicalDevice, VkSurfaceKHR surface,
   uint32_t *pRectCount, VkRect2D *pRects)
{
   if (loonggpu_window_surface(surface))
      return wsi_GetPhysicalDevicePresentRectanglesKHR(physicalDevice, surface,
                                                      pRectCount, pRects);

   VkSurfaceCapabilitiesKHR caps;
   VkResult result = loonggpu_GetPhysicalDeviceSurfaceCapabilitiesKHR(
      physicalDevice, surface, &caps);
   if (result != VK_SUCCESS)
      return result;

   VK_OUTARRAY_MAKE_TYPED(VkRect2D, out, pRects, pRectCount);
   vk_outarray_append_typed(VkRect2D, &out, rect) {
      *rect = (VkRect2D){ .offset = { 0, 0 }, .extent = caps.currentExtent };
   }
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetPhysicalDeviceSurfaceCapabilities2KHR(
   VkPhysicalDevice physical, const VkPhysicalDeviceSurfaceInfo2KHR *info,
   VkSurfaceCapabilities2KHR *capabilities)
{
   if (loonggpu_window_surface(info->surface))
      return wsi_GetPhysicalDeviceSurfaceCapabilities2KHR(physical, info, capabilities);

   return loonggpu_GetPhysicalDeviceSurfaceCapabilitiesKHR(
      physical, info->surface, &capabilities->surfaceCapabilities);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetPhysicalDeviceSurfaceFormats2KHR(
   VkPhysicalDevice physical, const VkPhysicalDeviceSurfaceInfo2KHR *info,
   uint32_t *count, VkSurfaceFormat2KHR *formats)
{
   if (loonggpu_window_surface(info->surface))
      return wsi_GetPhysicalDeviceSurfaceFormats2KHR(physical, info, count, formats);

   VkSurfaceFormatKHR local[2];
   uint32_t local_count = ARRAY_SIZE(local);
   VkResult result = loonggpu_GetPhysicalDeviceSurfaceFormatsKHR(
      physical, info->surface, &local_count, local);
   if (result != VK_SUCCESS)
      return result;

   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormat2KHR, out, formats, count);
   for (uint32_t i = 0; i < local_count; ++i) {
      vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, format) {
         format->surfaceFormat = local[i];
      }
   }
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetDeviceGroupPresentCapabilitiesKHR(
   VkDevice device, VkDeviceGroupPresentCapabilitiesKHR *pCapabilities)
{
   memset(pCapabilities->presentMask, 0, sizeof(pCapabilities->presentMask));
   pCapabilities->presentMask[0] = 1;
   pCapabilities->modes = VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetDeviceGroupSurfacePresentModesKHR(
   VkDevice device, VkSurfaceKHR surface, VkDeviceGroupPresentModeFlagsKHR *pModes)
{
   *pModes = VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateSwapchainKHR(VkDevice _device,
                            const VkSwapchainCreateInfoKHR *pCreateInfo,
                            const VkAllocationCallbacks *pAllocator,
                            VkSwapchainKHR *pSwapchain)
{
   if (loonggpu_window_surface(pCreateInfo->surface))
      return wsi_CreateSwapchainKHR(_device, pCreateInfo, pAllocator, pSwapchain);

   VK_FROM_HANDLE(loonggpu_device, device, _device);
   struct loonggpu_swapchain *swapchain;
   struct loonggpu_image_format_info format;
   uint64_t size, pitch;

   /* Keep swapchain creation consistent with the surface contract: formats,
    * present modes, extent bounds and usage are all checked here. */
   if (pCreateInfo->imageFormat != VK_FORMAT_B8G8R8A8_UNORM &&
       pCreateInfo->imageFormat != VK_FORMAT_B8G8R8A8_SRGB)
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "swapchain format %u is not a surface format",
                       pCreateInfo->imageFormat);

   if (!pCreateInfo->imageExtent.width || !pCreateInfo->imageExtent.height ||
       pCreateInfo->imageExtent.width > 4096 ||
       pCreateInfo->imageExtent.height > 2160)
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "swapchain extent %ux%u is outside the surface limits",
                       pCreateInfo->imageExtent.width,
                       pCreateInfo->imageExtent.height);

   const bool display =
      loonggpu_surface_from_handle(pCreateInfo->surface)->display != NULL;
   VkImageUsageFlags allowed_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
   /* A display swapchain's images are also written by the application, and the
    * transfer path is how a client fills them before the flip. */
   if (display)
      allowed_usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   if (pCreateInfo->imageUsage & ~allowed_usage)
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "swapchain usage 0x%x is not supported",
                       pCreateInfo->imageUsage);

   if (pCreateInfo->imageArrayLayers > 1)
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "swapchain array layers %u exceed the surface maximum",
                       pCreateInfo->imageArrayLayers);

   if (pCreateInfo->imageColorSpace != VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "swapchain colour space %u is not a surface colour space",
                       pCreateInfo->imageColorSpace);

   if (pCreateInfo->preTransform != VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR ||
       pCreateInfo->compositeAlpha != VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR ||
       (pCreateInfo->presentMode != VK_PRESENT_MODE_FIFO_KHR &&
        pCreateInfo->presentMode != VK_PRESENT_MODE_MAILBOX_KHR &&
        pCreateInfo->presentMode != VK_PRESENT_MODE_IMMEDIATE_KHR))
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "swapchain transform/alpha/present mode is not supported");

   if (!loonggpu_format_image_info(pCreateInfo->imageFormat, &format))
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "swapchain format %u has no descriptor encoding",
                       pCreateInfo->imageFormat);

   swapchain = vk_zalloc2(&device->vk.alloc, pAllocator, sizeof(*swapchain),
                          8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!swapchain)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_object_base_init(&device->vk, &swapchain->base,
                       VK_OBJECT_TYPE_SWAPCHAIN_KHR);
   swapchain->surface = loonggpu_surface_from_handle(pCreateInfo->surface);
   swapchain->info = *pCreateInfo;
   /* The old swapchain is the application's to destroy; keeping its handle
    * in info would leave a stale name behind. */
   swapchain->info.oldSwapchain = VK_NULL_HANDLE;
   swapchain->image_count = MAX2(pCreateInfo->minImageCount, 2u);
   swapchain->mode_valid = true;

   /* The current DC/KMS contract has no hotplug invalidation path.  Take the
    * one authoritative mode sample while creating the swapchain and keep the
    * frame loop free of GETCRTC ioctls.  A future connector event can clear
    * mode_valid and return OUT_OF_DATE from acquire/present. */
   if (display) {
      struct loonggpu_physical_device *pdev =
         container_of(device->vk.physical, struct loonggpu_physical_device, vk);

      swapchain->mode_valid = loonggpu_swapchain_has_current_mode(
         pdev, swapchain->surface);
      if (!swapchain->mode_valid) {
         vk_object_base_finish(&swapchain->base);
         vk_free2(&device->vk.alloc, pAllocator, swapchain);
         return VK_ERROR_OUT_OF_DATE_KHR;
      }
   }

   swapchain->images = vk_zalloc2(&device->vk.alloc, pAllocator,
                                  swapchain->image_count *
                                     sizeof(*swapchain->images), 8,
                                  VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!swapchain->images) {
      vk_object_base_finish(&swapchain->base);
      vk_free2(&device->vk.alloc, pAllocator, swapchain);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   if (display) {
      swapchain->fb_ids = vk_zalloc2(&device->vk.alloc, pAllocator,
                                     swapchain->image_count *
                                        sizeof(*swapchain->fb_ids), 8,
                                     VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!swapchain->fb_ids) {
         vk_free2(&device->vk.alloc, pAllocator, swapchain->images);
         vk_object_base_finish(&swapchain->base);
         vk_free2(&device->vk.alloc, pAllocator, swapchain);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   pitch = (uint64_t)pCreateInfo->imageExtent.width * format.block_size;
   uint64_t page = loonggpu_winsys_info(device->core->ws)->gpu_page_size;

   pitch = (pitch + page - 1) & ~(page - 1);
   if (display) {
      if (pCreateInfo->imageExtent.width != swapchain->surface->width ||
          pCreateInfo->imageExtent.height != swapchain->surface->height) {
         vk_free2(&device->vk.alloc, pAllocator, swapchain->fb_ids);
         vk_free2(&device->vk.alloc, pAllocator, swapchain->images);
         vk_object_base_finish(&swapchain->base);
         vk_free2(&device->vk.alloc, pAllocator, swapchain);
         return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                          "display swapchain extent %ux%u must match the surface mode %ux%u",
                          pCreateInfo->imageExtent.width,
                          pCreateInfo->imageExtent.height,
                          swapchain->surface->width, swapchain->surface->height);
      }
      /* The display scans rows at the engine's stride alignment; the page
       * rounding above is for GPU-only images and would make the framebuffer
       * pitch disagree with the plane's stride. */
      pitch = (uint64_t)pCreateInfo->imageExtent.width * format.block_size;
      pitch = (pitch + LOONGGPU_SCANOUT_PITCH_ALIGN - 1) &
              ~(uint64_t)(LOONGGPU_SCANOUT_PITCH_ALIGN - 1);
   }
   size = ALIGN_POT(loonggpu_linear_color_target_size(pitch, pCreateInfo->imageExtent.height), page);

   for (uint32_t i = 0; i < swapchain->image_count; i++) {
      struct loonggpu_image *image;
      struct loonggpu_vk_bo *bo;
      VkResult result;

      image = vk_zalloc2(&device->vk.alloc, pAllocator, sizeof(*image), 8,
                         VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!image)
         goto err_images;

      result = loonggpu_vk_bo_create(
         device->core, size,
         display ? DRM_LOONGGPU_GEM_CREATE_SCANOUT
                 : DRM_LOONGGPU_GEM_CREATE_DEVICE_LOCAL,
         &bo);
      if (result != VK_SUCCESS) {
         if (getenv("LOONGGPU_DEBUG"))
            fprintf(stderr, "loonggpu: scanout bo %llu bytes failed: %d (%s)\n",
                    (unsigned long long)size, (int)result, strerror(errno));
         vk_free2(&device->vk.alloc, pAllocator, image);
         goto err_images;
      }

      if (display) {
         /*
          * The winsys BO lives in the render node's handle namespace; the
          * framebuffer has to be created through the primary node.  Export the
          * BO as a dma-buf, import it into the display node and hand that
          * handle to AddFB2.  The framebuffer keeps its own reference, so the
          * imported handle is closed right after.
          */
         struct loonggpu_physical_device *pdev =
            container_of(device->vk.physical, struct loonggpu_physical_device, vk);
         int dmabuf_fd = -1;
         uint32_t card_handle = 0;
         uint32_t handles[4];
         uint32_t pitches[4] = { (uint32_t)pitch, 0, 0, 0 };
         uint32_t offsets[4] = { 0, 0, 0, 0 };
         bool fb_ok = false;

         if (loonggpu_winsys_fd(device->core->ws) >= 0 &&
             !drmPrimeHandleToFD(loonggpu_winsys_fd(device->core->ws),
                                 bo->bo->handle, DRM_CLOEXEC | DRM_RDWR,
                                 &dmabuf_fd)) {
            if (!drmPrimeFDToHandle(pdev->display_fd, dmabuf_fd, &card_handle)) {
               handles[0] = card_handle;
               fb_ok = drmModeAddFB2(pdev->display_fd,
                                     pCreateInfo->imageExtent.width,
                                     pCreateInfo->imageExtent.height,
                                     DRM_FORMAT_XRGB8888, handles, pitches,
                                     offsets, &swapchain->fb_ids[i], 0) == 0;
               struct drm_gem_close close_arg = {.handle = card_handle};

               drmIoctl(pdev->display_fd, DRM_IOCTL_GEM_CLOSE, &close_arg);
            }
            close(dmabuf_fd);
         }
         if (!fb_ok) {
            if (getenv("LOONGGPU_DEBUG"))
               fprintf(stderr, "loonggpu: addfb2 %ux%u pitch %u failed: %s\n",
                       pCreateInfo->imageExtent.width,
                       pCreateInfo->imageExtent.height, (unsigned)pitch,
                       strerror(errno));
            loonggpu_vk_bo_destroy(device->core, bo);
            vk_free2(&device->vk.alloc, pAllocator, image);
            goto err_images;
         }
      }

      VkImageCreateInfo image_info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D, .format = pCreateInfo->imageFormat,
         .extent = {pCreateInfo->imageExtent.width, pCreateInfo->imageExtent.height, 1},
         .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_LINEAR, .usage = pCreateInfo->imageUsage,
         .sharingMode = pCreateInfo->imageSharingMode,
         .queueFamilyIndexCount = pCreateInfo->queueFamilyIndexCount,
         .pQueueFamilyIndices = pCreateInfo->pQueueFamilyIndices,
      };
      vk_image_init(&device->vk, &image->vk, &image_info);
      image->va = bo->va;
      /* The VA token is what resource hazard tracking uses to prove the
       * mapping is still the one the submission saw; a swapchain image without
       * it cannot be named in a GPU submission's view list. */
      image->va_token = loonggpu_winsys_va_token(device->core->ws, bo->va);
      image->gpu_va = bo->gpu_va;
      image->row_pitch = pitch;
      image->level_bytes = pitch * pCreateInfo->imageExtent.height;
      image->allocation_size = bo->size;
      image->owned_bo = bo;

      if (display) {
         VkFenceCreateInfo fence_info = {
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
         };
         result = loonggpu_CreateFence(_device, &fence_info, pAllocator,
                                       &image->present_fence);
         if (result != VK_SUCCESS) {
            vk_image_finish(&image->vk);
            loonggpu_vk_bo_destroy(device->core, bo);
            vk_free2(&device->vk.alloc, pAllocator, image);
            goto err_images;
         }
      }

      list_inithead(&image->views);
      swapchain->images[i] = image;
   }

   *pSwapchain = loonggpu_swapchain_to_handle(swapchain);

   return VK_SUCCESS;

err_images:
   for (uint32_t i = 0; i < swapchain->image_count; i++) {
      if (swapchain->images[i]) {
         loonggpu_image_detach_views(device, swapchain->images[i]);
         if (swapchain->images[i]->present_fence) {
            loonggpu_DestroyFence(_device,
                                  swapchain->images[i]->present_fence,
                                  pAllocator);
         }
         if (swapchain->images[i]->owned_bo)
            loonggpu_vk_bo_destroy(device->core,
                                   swapchain->images[i]->owned_bo);
         if (swapchain->fb_ids && swapchain->fb_ids[i])
            drmModeRmFB(container_of(device->vk.physical,
                                     struct loonggpu_physical_device, vk)->display_fd,
                        swapchain->fb_ids[i]);
         vk_image_finish(&swapchain->images[i]->vk);
         vk_free2(&device->vk.alloc, pAllocator, swapchain->images[i]);
      }
   }
   vk_free2(&device->vk.alloc, pAllocator, swapchain->images);
   vk_free2(&device->vk.alloc, pAllocator, swapchain->fb_ids);
   vk_object_base_finish(&swapchain->base);
   vk_free2(&device->vk.alloc, pAllocator, swapchain);

   return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroySwapchainKHR(VkDevice _device, VkSwapchainKHR _swapchain,
                             const VkAllocationCallbacks *pAllocator)
{
   if (loonggpu_window_swapchain(_swapchain)) {
      wsi_DestroySwapchainKHR(_device, _swapchain, pAllocator);
      return;
   }

   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_swapchain, swapchain, _swapchain);

   if (!swapchain)
      return;

   struct loonggpu_physical_device *pdev =
      container_of(device->vk.physical, struct loonggpu_physical_device, vk);

   for (uint32_t i = 0; i < swapchain->image_count; i++) {
      loonggpu_image_detach_views(device, swapchain->images[i]);
      if (swapchain->images[i]->present_fence) {
         if (swapchain->images[i]->present_fence_active)
            loonggpu_wait_display_fence(
               device, swapchain->images[i]->present_fence);
         loonggpu_DestroyFence(_device,
                               swapchain->images[i]->present_fence,
                               pAllocator);
      }
      if (swapchain->images[i]->owned_bo)
         loonggpu_vk_bo_destroy(device->core, swapchain->images[i]->owned_bo);
      if (swapchain->fb_ids && swapchain->fb_ids[i])
         drmModeRmFB(pdev->display_fd, swapchain->fb_ids[i]);
      vk_image_finish(&swapchain->images[i]->vk);
      vk_free2(&device->vk.alloc, pAllocator, swapchain->images[i]);
   }
   vk_free2(&device->vk.alloc, pAllocator, swapchain->images);
   vk_free2(&device->vk.alloc, pAllocator, swapchain->fb_ids);
   vk_object_base_finish(&swapchain->base);
   vk_free2(&device->vk.alloc, pAllocator, swapchain);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetSwapchainImagesKHR(VkDevice _device, VkSwapchainKHR _swapchain,
                               uint32_t *pSwapchainImageCount,
                               VkImage *pSwapchainImages)
{
   if (loonggpu_window_swapchain(_swapchain))
      return wsi_GetSwapchainImagesKHR(_device, _swapchain, pSwapchainImageCount,
                                      pSwapchainImages);

   VK_FROM_HANDLE(loonggpu_swapchain, swapchain, _swapchain);

   if (!pSwapchainImages) {
      *pSwapchainImageCount = swapchain->image_count;
      return VK_SUCCESS;
   }

   uint32_t count = MIN2(*pSwapchainImageCount, swapchain->image_count);

   for (uint32_t i = 0; i < count; i++)
      pSwapchainImages[i] = loonggpu_image_to_handle(swapchain->images[i]);
   *pSwapchainImageCount = count;

   return count == swapchain->image_count ? VK_SUCCESS : VK_INCOMPLETE;
}

/* A display surface is out of date when its CRTC no longer scans the mode the
 * swapchain was built for (a hotplug event or another client changed it). */
static bool loonggpu_swapchain_has_current_mode(
   const struct loonggpu_physical_device *pdev,
   const struct loonggpu_surface *surface)
{
   if (!surface || !surface->display)
      return true;
   if (pdev->display_fd <= 0)
      return true;
   drmModeCrtc *crtc = drmModeGetCrtc(pdev->display_fd, surface->crtc_id);
   bool current;

   if (!crtc)
      return false;
   current = crtc->mode.hdisplay == surface->width &&
             crtc->mode.vdisplay == surface->height;
   drmModeFreeCrtc(crtc);
   return current;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_AcquireNextImageKHR(VkDevice _device, VkSwapchainKHR _swapchain,
                             uint64_t timeout, VkSemaphore _semaphore,
                             VkFence _fence, uint32_t *pImageIndex)
{
   if (loonggpu_window_swapchain(_swapchain))
      return wsi_AcquireNextImageKHR(_device, _swapchain, timeout, _semaphore,
                                     _fence, pImageIndex);

   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_swapchain, swapchain, _swapchain);

   VkResult result = vk_device_check_status(&device->vk);
   if (getenv("LOONGGPU_DEBUG"))
      fprintf(stderr, "acquire: status=%d next=%u\n", result, swapchain->next_image);
   if (result != VK_SUCCESS)
      return result;
   if (swapchain->surface && swapchain->surface->display && !swapchain->mode_valid)
      return VK_ERROR_OUT_OF_DATE_KHR;

   uint32_t image_index = swapchain->next_image;
   struct loonggpu_image *image = swapchain->fb_ids ?
      swapchain->images[image_index] : NULL;
   if (image && image->present_fence_active) {
      if (!timeout) {
         result = loonggpu_GetFenceStatus(_device, image->present_fence);
         if (result == VK_NOT_READY)
            return VK_NOT_READY;
      } else {
         result = loonggpu_WaitForFences(_device, 1,
                                         &image->present_fence, VK_TRUE,
                                         timeout);
      }
      if (result != VK_SUCCESS)
         return result;
      result = loonggpu_ResetFences(_device, 1, &image->present_fence);
      if (result != VK_SUCCESS)
         return result;
      image->present_fence_active = false;
   }

   if (_semaphore) {
      VK_FROM_HANDLE(vk_semaphore, semaphore, _semaphore);
      result = vk_sync_signal(&device->vk, vk_semaphore_get_active_sync(semaphore), 0);
      if (result != VK_SUCCESS)
         return result;
   }
   if (_fence) {
      VK_FROM_HANDLE(vk_fence, fence, _fence);
      result = vk_sync_signal(&device->vk, vk_fence_get_active_sync(fence), 0);
      if (result != VK_SUCCESS)
         return result;
   }
   *pImageIndex = image_index;
   swapchain->next_image = (image_index + 1) % swapchain->image_count;

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_AcquireNextImage2KHR(VkDevice device,
                             const VkAcquireNextImageInfoKHR *pAcquireInfo,
                             uint32_t *pImageIndex)
{
   if (loonggpu_window_swapchain(pAcquireInfo->swapchain))
      return wsi_AcquireNextImage2KHR(device, pAcquireInfo, pImageIndex);

   return loonggpu_AcquireNextImageKHR(device, pAcquireInfo->swapchain,
                                      pAcquireInfo->timeout, pAcquireInfo->semaphore,
                                      pAcquireInfo->fence, pImageIndex);
}

/*
 * Diagnostic capture of the scanned-out image.  The presentation path is the
 * only place that sees exactly what the display will show, so a PPM written
 * here is ground truth for "is the frame right" questions that no window
 * screenshot can answer on a bare KMS backend.
 */
static void
loonggpu_dump_present_image(struct loonggpu_device *device,
			    struct loonggpu_swapchain *swapchain,
			    uint32_t image_index)
{
   const char *path = getenv("LOONGGPU_DUMP_PRESENT");
   struct loonggpu_image *image;
   void *map = NULL;

   if (!path || image_index >= swapchain->image_count)
      return;
   image = swapchain->images[image_index];
   if (!image->owned_bo ||
       loonggpu_winsys_bo_map(device->core->ws, image->owned_bo->bo, &map) || !map)
      return;

   FILE *file = fopen(path, "wb");
   if (file) {
      const unsigned width = image->vk.extent.width;
      const unsigned height = image->vk.extent.height;

      fprintf(file, "P6\n%u %u\n255\n", width, height);
      for (unsigned y = 0; y < height; y++) {
         const uint8_t *row = (const uint8_t *)map + (size_t)y * image->row_pitch;

         for (unsigned x = 0; x < width; x++) {
            const uint8_t *pixel = row + (size_t)x * 4;
            /* The swapchain format is BGRA8; PPM wants RGB. */
            const uint8_t rgb[3] = { pixel[2], pixel[1], pixel[0] };

            fwrite(rgb, 1, sizeof(rgb), file);
         }
      }
      fclose(file);
   }
}

static bool
loonggpu_display_image_ready(struct loonggpu_swapchain *swapchain,
                             uint32_t index)
{
   return index < swapchain->image_count &&
          (!swapchain->surface || !swapchain->surface->display ||
           swapchain->mode_valid) &&
          !swapchain->images[index]->present_fence_active;
}

static VkResult
loonggpu_submit_present_waits(VkQueue queue, const VkPresentInfoKHR *info,
                              VkFence fence)
{
   STACK_ARRAY(VkSemaphoreSubmitInfo, waits, info->waitSemaphoreCount);
   if (!waits && info->waitSemaphoreCount)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   for (uint32_t i = 0; i < info->waitSemaphoreCount; i++) {
      waits[i] = (VkSemaphoreSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = info->pWaitSemaphores[i],
         .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      };
   }
   const VkSubmitInfo2 submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = info->waitSemaphoreCount,
      .pWaitSemaphoreInfos = waits,
   };
   VkResult result = vk_common_QueueSubmit2(queue, 1, &submit, fence);
   STACK_ARRAY_FINISH(waits);
   return result;
}

static VkResult
loonggpu_present_local(VkQueue _queue, const VkPresentInfoKHR *pPresentInfo)
{
   VK_FROM_HANDLE(loonggpu_queue, queue, _queue);
   struct loonggpu_device *device =
      container_of(queue->vk.base.device, struct loonggpu_device, vk);

   VkResult result;
   uint32_t first_display = UINT32_MAX;
   struct loonggpu_image *display_image = NULL;
   for (uint32_t i = 0; i < pPresentInfo->swapchainCount; i++) {
      VK_FROM_HANDLE(loonggpu_swapchain, swapchain,
                     pPresentInfo->pSwapchains[i]);
      if (!swapchain->fb_ids)
         continue;
      uint32_t image_index = pPresentInfo->pImageIndices[i];
      if (loonggpu_display_image_ready(swapchain, image_index)) {
         first_display = i;
         display_image = swapchain->images[image_index];
         break;
      }
   }

   /* Headless presentation consumes binary waits through the same runtime
    * submission path as rendering, including temporary payload ownership. */
   VkFence completion_fence = display_image ?
      display_image->present_fence : VK_NULL_HANDLE;
   result = vk_device_check_status(&device->vk);
   if (result == VK_SUCCESS)
      result = loonggpu_submit_present_waits(_queue, pPresentInfo, completion_fence);
   /* Present returns once the waits are owned by the queue; it must not idle
    * the queue here.  QueueWaitIdle made every present block on unrelated
    * submissions from other threads, which is the opposite of what a
    * presentation engine does.  The waits are consumed by this submission
    * itself; display image lifetime is tracked by the internal per-image
    * fence, while headless callers retain their normal application contract.
    *
    * A headless swapchain has no scanout target, so "presented" means the
    * waits were consumed in queue order.  A display swapchain then flips the
    * image's framebuffer, below. */
   if (result != VK_SUCCESS)
      goto shared_failure;

   /* All scanout images in this request share the same ordered producer.
    * KMS currently needs a host wait before the first flip. Each additional
    * image can record the result on its own fence after that wait succeeds. */
   if (completion_fence) {
      display_image->present_fence_active = true;
      result = loonggpu_wait_display_fence(device, completion_fence);
      if (result != VK_SUCCESS)
         goto shared_failure;
   }

   VkResult first_error = VK_SUCCESS;
   for (uint32_t i = 0; i < pPresentInfo->swapchainCount; i++) {
      VK_FROM_HANDLE(loonggpu_swapchain, swapchain, pPresentInfo->pSwapchains[i]);
      uint32_t image_index = pPresentInfo->pImageIndices[i];
      VkResult flip;

      if (!swapchain->fb_ids) {
         if (pPresentInfo->pResults)
            pPresentInfo->pResults[i] = VK_SUCCESS;
         continue;
      }
      /* The shared wait above activated the first ready image's fence. */
      if (i != first_display && !loonggpu_display_image_ready(swapchain, image_index)) {
         flip = VK_ERROR_OUT_OF_DATE_KHR;
         goto record_result;
      }
      struct loonggpu_physical_device *pdev =
         container_of(device->vk.physical, struct loonggpu_physical_device, vk);
      struct loonggpu_image *image = swapchain->images[image_index];

      if (image != display_image) {
         VK_FROM_HANDLE(vk_fence, fence, image->present_fence);
         flip = vk_sync_signal(&device->vk, vk_fence_get_active_sync(fence), 0);
         if (flip != VK_SUCCESS)
            goto record_result;
         image->present_fence_active = true;
      }

      if (getenv("LOONGGPU_DEBUG"))
         fprintf(stderr, "present: image=%u fb=%u\n", image_index,
                 swapchain->fb_ids[image_index]);
      loonggpu_dump_present_image(device, swapchain, image_index);
      const bool wait =
         swapchain->info.presentMode == VK_PRESENT_MODE_FIFO_KHR ||
         swapchain->info.presentMode == VK_PRESENT_MODE_FIFO_RELAXED_KHR;
      flip = loonggpu_display_flip(
         pdev->display_fd, swapchain->surface->plane_id,
         swapchain->surface->crtc_id, &swapchain->surface->plane_props,
         swapchain->fb_ids[image_index],
         swapchain->info.imageExtent.width,
         swapchain->info.imageExtent.height,
         swapchain->surface->width, swapchain->surface->height,
         swapchain->info.presentMode == VK_PRESENT_MODE_IMMEDIATE_KHR,
         wait);
record_result:
      if (pPresentInfo->pResults)
         pPresentInfo->pResults[i] = flip;
      if (first_error == VK_SUCCESS)
         first_error = flip;
   }

   return first_error;

shared_failure:
   if (pPresentInfo->pResults) {
      for (uint32_t i = 0; i < pPresentInfo->swapchainCount; i++)
         pPresentInfo->pResults[i] = result;
   }
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR *info)
{
   uint32_t window_count = 0;
   for (uint32_t i = 0; i < info->swapchainCount; i++)
      window_count += loonggpu_window_swapchain(info->pSwapchains[i]);

   if (!window_count)
      return loonggpu_present_local(queue, info);
   if (window_count == info->swapchainCount)
      return wsi_QueuePresentKHR(queue, info);

   /* Both groups follow the same wait submission in queue order. */
   STACK_ARRAY(VkSwapchainKHR, swapchains, info->swapchainCount);
   STACK_ARRAY(uint32_t, indices, info->swapchainCount);
   STACK_ARRAY(VkResult, results, info->swapchainCount);
   VkResult result = VK_ERROR_OUT_OF_HOST_MEMORY;
   if (!swapchains || !indices || !results)
      goto shared_failure;
   if (info->waitSemaphoreCount) {
      result = loonggpu_submit_present_waits(queue, info, VK_NULL_HANDLE);
      if (result != VK_SUCCESS)
         goto shared_failure;
   }
   VkPresentInfoKHR group = *info;
   group.pNext = NULL;
   group.waitSemaphoreCount = 0;
   group.pWaitSemaphores = NULL;
   group.pSwapchains = swapchains;
   group.pImageIndices = indices;
   group.pResults = results;
   result = VK_SUCCESS;

   for (unsigned pass = 0; pass < 2; pass++) {
      group.swapchainCount = 0;
      for (uint32_t i = 0; i < info->swapchainCount; i++) {
         if (loonggpu_window_swapchain(info->pSwapchains[i]) != (pass == 0))
            continue;
         swapchains[group.swapchainCount] = info->pSwapchains[i];
         indices[group.swapchainCount++] = info->pImageIndices[i];
      }

      VkResult group_result = pass == 0 ? wsi_QueuePresentKHR(queue, &group) :
                                         loonggpu_present_local(queue, &group);
      if (result == VK_SUCCESS || (result == VK_SUBOPTIMAL_KHR && group_result < 0))
         result = group_result;
      uint32_t index = 0;
      for (uint32_t i = 0; i < info->swapchainCount; i++) {
         if (loonggpu_window_swapchain(info->pSwapchains[i]) == (pass == 0)) {
            if (info->pResults)
               info->pResults[i] = results[index];
            index++;
         }
      }
   }
   goto finish;

shared_failure:
   if (info->pResults)
      for (uint32_t i = 0; i < info->swapchainCount; i++)
         info->pResults[i] = result;
finish:
   STACK_ARRAY_FINISH(results);
   STACK_ARRAY_FINISH(indices);
   STACK_ARRAY_FINISH(swapchains);
   return result;
}
