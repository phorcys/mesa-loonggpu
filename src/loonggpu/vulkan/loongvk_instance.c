/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loongvk_private.h"

#include "loongvk_entrypoints.h"

#include "util/build_id.h"
#include "vk_alloc.h"
#include "vk_log.h"

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_EnumerateInstanceVersion(uint32_t *pApiVersion)
{
   uint32_t override = vk_get_version_override();
   *pApiVersion = override ? override : LOONGVK_API_VERSION;
   return VK_SUCCESS;
}

static const struct vk_instance_extension_table instance_extensions = {
   .KHR_device_group_creation = true,
#ifdef LOONGVK_USE_WSI_PLATFORM
   .KHR_get_surface_capabilities2 = true,
   .KHR_surface = true,
#endif
#ifdef VK_USE_PLATFORM_WAYLAND_KHR
   .KHR_wayland_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XCB_KHR
   .KHR_xcb_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XLIB_KHR
   .KHR_xlib_surface = true,
#endif
#ifdef VK_USE_PLATFORM_DISPLAY_KHR
   .KHR_display = true,
   .KHR_get_display_properties2 = true,
#endif
#ifndef VK_USE_PLATFORM_WIN32_KHR
   .EXT_headless_surface = true,
#endif
   .KHR_external_fence_capabilities = true,
   .KHR_external_memory_capabilities = true,
   .KHR_external_semaphore_capabilities = true,
   .KHR_get_physical_device_properties2 = true,
   .EXT_debug_report = true,
   .EXT_debug_utils = true,
};

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_EnumerateInstanceExtensionProperties(
   const char *pLayerName, uint32_t *pPropertyCount,
   VkExtensionProperties *pProperties)
{
   if (pLayerName)
      return vk_error(NULL, VK_ERROR_LAYER_NOT_PRESENT);

   return vk_enumerate_instance_extension_properties(
      &instance_extensions, pPropertyCount, pProperties);
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_CreateInstance(const VkInstanceCreateInfo *pCreateInfo,
                       const VkAllocationCallbacks *pAllocator,
                       VkInstance *pInstance)
{
   if (!pAllocator)
      pAllocator = vk_default_allocator();

   struct loongvk_instance *instance =
      vk_zalloc(pAllocator, sizeof(*instance), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!instance)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_instance_dispatch_table dispatch_table;
   vk_instance_dispatch_table_from_entrypoints(
      &dispatch_table, &loongvk_instance_entrypoints, true);
   vk_instance_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_instance_entrypoints, false);

   VkResult result =
      vk_instance_init(&instance->vk, &instance_extensions, &dispatch_table,
                       pCreateInfo, pAllocator);
   if (result != VK_SUCCESS)
      goto fail_alloc;

   instance->vk.physical_devices.try_create_for_drm =
      loongvk_create_drm_physical_device;
   instance->vk.physical_devices.destroy = loongvk_physical_device_destroy;

   const struct build_id_note *note =
      build_id_find_nhdr_for_addr(loongvk_CreateInstance);
   if (!note || build_id_length(note) < BUILD_ID_EXPECTED_HASH_LENGTH) {
      result = vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                         "loongvk requires a SHA build-id");
      goto fail_instance;
   }
   copy_build_id_to_sha1(instance->driver_build_sha, note);

   *pInstance = loongvk_instance_to_handle(instance);
   return VK_SUCCESS;

fail_instance:
   vk_instance_finish(&instance->vk);
fail_alloc:
   vk_free(pAllocator, instance);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_DestroyInstance(VkInstance instance_handle,
                        const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loongvk_instance, instance, instance_handle);
   if (!instance)
      return;

   vk_instance_finish(&instance->vk);
   vk_free(&instance->vk.alloc, instance);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
loongvk_GetInstanceProcAddr(VkInstance instance_handle, const char *pName)
{
   VK_FROM_HANDLE(loongvk_instance, instance, instance_handle);
   return vk_instance_get_proc_addr(&instance->vk,
                                    &loongvk_instance_entrypoints, pName);
}

PUBLIC VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName)
{
   return loongvk_GetInstanceProcAddr(instance, pName);
}
