/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */
#include <stdio.h>

#include "loonggpu_private.h"

#include "loonggpu_entrypoints.h"

#include "vk_alloc.h"
#include "vk_util.h"

/* Keep the advertised version in sync with both ICD manifests. */
#define LOONGGPU_API_VERSION VK_MAKE_API_VERSION(0, 1, 3, 0)

uint32_t
loonggpu_api_version(void)
{
   const uint32_t override = vk_get_version_override();
   return override ? MIN2(override, LOONGGPU_API_VERSION) : LOONGGPU_API_VERSION;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_EnumerateInstanceVersion(uint32_t *pApiVersion)
{
   *pApiVersion = loonggpu_api_version();
   return VK_SUCCESS;
}

static const struct vk_instance_extension_table instance_extensions = {
   .KHR_device_group_creation = true,
   .KHR_get_physical_device_properties2 = true,
   .KHR_external_fence_capabilities = true,
   .KHR_external_memory_capabilities = true,
   .KHR_external_semaphore_capabilities = true,
   .EXT_debug_report = true,
   .EXT_debug_utils = true,
   .KHR_surface = true,
   .KHR_get_surface_capabilities2 = true,
#ifdef VK_USE_PLATFORM_XCB_KHR
   .KHR_xcb_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XLIB_KHR
   .KHR_xlib_surface = true,
#endif
#ifdef VK_USE_PLATFORM_WAYLAND_KHR
   .KHR_wayland_surface = true,
#endif
   .KHR_display = true,
   .EXT_headless_surface = true,
};

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_EnumerateInstanceExtensionProperties(const char *pLayerName,
                                              uint32_t *pPropertyCount,
                                              VkExtensionProperties *pProperties)
{
   if (pLayerName)
      return vk_error(NULL, VK_ERROR_LAYER_NOT_PRESENT);

   return vk_enumerate_instance_extension_properties(
      &instance_extensions, pPropertyCount, pProperties);
}

/* No layers are shipped with this driver: the loader owns layer discovery and
 * this ICD has none to add.  Report an empty list instead of leaving the core
 * 1.0 entrypoint unimplemented. */
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_EnumerateInstanceLayerProperties(uint32_t *pPropertyCount,
                                          VkLayerProperties *pProperties)
{
   (void)pProperties;
   *pPropertyCount = 0;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateInstance(const VkInstanceCreateInfo *pCreateInfo,
                        const VkAllocationCallbacks *pAllocator,
                        VkInstance *pInstance)
{
   if (!pAllocator)
      pAllocator = vk_default_allocator();

   struct loonggpu_instance *instance =
      vk_zalloc(pAllocator, sizeof(*instance), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!instance)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_instance_dispatch_table dispatch_table;
   vk_instance_dispatch_table_from_entrypoints(
      &dispatch_table, &loonggpu_instance_entrypoints, true);
   vk_instance_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_instance_entrypoints, false);

   VkResult result =
      vk_instance_init(&instance->vk, &instance_extensions, &dispatch_table,
                       pCreateInfo, pAllocator);
   if (result != VK_SUCCESS)
      goto fail_alloc;

   if (getenv("LOONGGPU_DEBUG")) {
      fprintf(stderr, "loonggpu: instance extensions: headless=%d %s\n",
              (int)instance->vk.enabled_extensions.EXT_headless_surface,
              pCreateInfo->enabledExtensionCount > 0 &&
              pCreateInfo->ppEnabledExtensionNames ?
                 pCreateInfo->ppEnabledExtensionNames[0] : "(none)");
   }

   instance->vk.physical_devices.try_create_for_drm =
      loonggpu_create_drm_physical_device;
   instance->vk.physical_devices.destroy = loonggpu_physical_device_destroy;

   *pInstance = loonggpu_instance_to_handle(instance);

   return VK_SUCCESS;

fail_alloc:
   vk_free(pAllocator, instance);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyInstance(VkInstance instance_handle,
                         const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loonggpu_instance, instance, instance_handle);
   if (!instance)
      return;

   vk_instance_finish(&instance->vk);
   vk_free(&instance->vk.alloc, instance);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
loonggpu_GetInstanceProcAddr(VkInstance instance_handle, const char *pName)
{
   VK_FROM_HANDLE(loonggpu_instance, instance, instance_handle);
   return vk_instance_get_proc_addr(&instance->vk,
                                    &loonggpu_instance_entrypoints, pName);
}

PUBLIC VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName)
{
   return loonggpu_GetInstanceProcAddr(instance, pName);
}
