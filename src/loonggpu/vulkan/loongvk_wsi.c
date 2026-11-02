/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loongvk_private.h"

#include "wsi_common_drm.h"

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
loongvk_wsi_proc_addr(VkPhysicalDevice physicalDevice, const char *pName)
{
   VK_FROM_HANDLE(loongvk_physical_device, pdev, physicalDevice);
   return vk_instance_get_proc_addr_unchecked(pdev->vk.instance, pName);
}

static bool
loongvk_wsi_can_present_on_device(VkPhysicalDevice physical_device,
                                  int drm_fd)
{
   VK_FROM_HANDLE(loongvk_physical_device, pdev, physical_device);
   return wsi_common_drm_devices_equal(pdev->ws->get_fd(pdev->ws), drm_fd);
}

VkResult
loongvk_wsi_init(struct loongvk_physical_device *pdev)
{
   const struct wsi_device_options options = {
      .sw_device = false,
   };
   VkResult result =
      wsi_device_init(&pdev->wsi, loongvk_physical_device_to_handle(pdev),
                      loongvk_wsi_proc_addr, &pdev->vk.instance->alloc, -1,
                      NULL, &options);
   if (result != VK_SUCCESS)
      return result;

   pdev->wsi.supports_scanout = true;
   /* DRM_FORMAT_MOD_LINEAR is advertised and accepted through
    * VK_EXT_image_drm_format_modifier, so the WSI may negotiate a real
    * modifier from the compositor's dmabuf feedback instead of falling back to
    * DRM_FORMAT_MOD_INVALID. */
   pdev->wsi.supports_modifiers = true;
   pdev->wsi.can_present_on_device = loongvk_wsi_can_present_on_device;
   wsi_device_setup_syncobj_fd(&pdev->wsi, pdev->ws->get_fd(pdev->ws));
   pdev->vk.wsi_device = &pdev->wsi;
   return VK_SUCCESS;
}

void
loongvk_wsi_finish(struct loongvk_physical_device *pdev)
{
   pdev->vk.wsi_device = NULL;
   wsi_device_finish(&pdev->wsi, &pdev->vk.instance->alloc);
}
