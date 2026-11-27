/* SPDX-License-Identifier: MIT */
/* Mesa owns semaphore payloads, temporary imports and binary wait consumption.
 * The DRM sync type adds bounded device-loss observation to runtime waits. */
#include "loonggpu_private.h"
#include "loonggpu_entrypoints.h"
#include "vk_common_entrypoints.h"
#include "util/os_time.h"
#include "util/u_sync_provider.h"

VkResult
loonggpu_device_check_status(struct vk_device *vk)
{
   struct loonggpu_device *device = container_of(vk, struct loonggpu_device, vk);
   if (loonggpu_winsys_error(device->core->ws))
      return vk_device_set_lost(vk, "common winsys reported a device error");
   return VK_SUCCESS;
}

static VkResult
loonggpu_runtime_wait(struct vk_device *vk, uint32_t count,
                      const struct vk_sync_wait *waits,
                      enum vk_sync_wait_flags flags, uint64_t deadline)
{
   struct loonggpu_physical_device *pdev =
      container_of(vk->physical, struct loonggpu_physical_device, vk);
   for (;;) {
      VkResult result = vk_device_check_status(vk);
      if (result != VK_SUCCESS)
         return result;
      uint64_t now = os_time_get_nano();
      uint64_t slice = MIN2(deadline, now + UINT64_C(100000000));
      result = pdev->drm_sync_type_base.wait_many(vk, count, waits, flags, slice);
      VkResult status = vk_device_check_status(vk);
      if (status != VK_SUCCESS)
         return status;
      if (result != VK_TIMEOUT || os_time_get_nano() >= deadline)
         return result;
   }
}

static VkResult
loonggpu_runtime_get_value(struct vk_device *vk, struct vk_sync *sync,
                           uint64_t *value)
{
   struct loonggpu_physical_device *pdev =
      container_of(vk->physical, struct loonggpu_physical_device, vk);
   VkResult result = vk_device_check_status(vk);
   if (result != VK_SUCCESS)
      return result;
   uint64_t completed;
   result = pdev->drm_sync_type_base.get_value(vk, sync, &completed);
   VkResult status = vk_device_check_status(vk);
   if (status != VK_SUCCESS)
      return status;
   if (result == VK_SUCCESS)
      *value = completed;
   return result;
}

VkResult
loonggpu_init_sync_types(struct loonggpu_physical_device *pdev,
                         struct util_sync_provider *provider)
{
   pdev->drm_sync_type_base = vk_drm_syncobj_get_type_from_provider(provider);
   const uint32_t required = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_TIMELINE |
      VK_SYNC_FEATURE_CPU_WAIT | VK_SYNC_FEATURE_WAIT_PENDING;
   if ((pdev->drm_sync_type_base.features & required) != required)
      return VK_ERROR_INITIALIZATION_FAILED;
   pdev->drm_sync_type = pdev->drm_sync_type_base;
   /* Native EXEC captures published fences; runtime resolves future points. */
   pdev->drm_sync_type.features &= ~VK_SYNC_FEATURE_WAIT_BEFORE_SIGNAL;
   pdev->drm_sync_type.wait_many = loonggpu_runtime_wait;
   pdev->drm_sync_type.get_value = loonggpu_runtime_get_value;
   pdev->sync_types[0] = &pdev->drm_sync_type;
   pdev->sync_types[1] = NULL;
   pdev->vk.supported_sync_types = pdev->sync_types;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateSemaphore(VkDevice device, const VkSemaphoreCreateInfo *info,
                         const VkAllocationCallbacks *alloc, VkSemaphore *sem)
{
   VK_FROM_HANDLE(vk_device, vk, device);
   VkResult result = vk_device_check_status(vk);
   return result == VK_SUCCESS ? vk_common_CreateSemaphore(device, info, alloc, sem) : result;
}
VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroySemaphore(VkDevice device, VkSemaphore sem,
                          const VkAllocationCallbacks *alloc)
{
   vk_common_DestroySemaphore(device, sem, alloc);
}
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_SignalSemaphore(VkDevice device, const VkSemaphoreSignalInfo *info)
{
   VK_FROM_HANDLE(vk_device, vk, device);
   VkResult result = vk_device_check_status(vk);
   return result == VK_SUCCESS ? vk_common_SignalSemaphore(device, info) : result;
}
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_WaitSemaphores(VkDevice device, const VkSemaphoreWaitInfo *info, uint64_t timeout)
{
   VK_FROM_HANDLE(vk_device, vk, device);
   VkResult result = vk_device_check_status(vk);
   return result == VK_SUCCESS ? vk_common_WaitSemaphores(device, info, timeout) : result;
}
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetSemaphoreCounterValue(VkDevice device, VkSemaphore sem, uint64_t *value)
{
   return vk_common_GetSemaphoreCounterValue(device, sem, value);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_ImportSemaphoreFdKHR(VkDevice device, const VkImportSemaphoreFdInfoKHR *info)
{
   VK_FROM_HANDLE(vk_device, vk, device);
   /* Check before import: success transfers ownership of the application's FD. */
   VkResult result = vk_device_check_status(vk);
   return result == VK_SUCCESS ? vk_common_ImportSemaphoreFdKHR(device, info) : result;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetSemaphoreFdKHR(VkDevice device, const VkSemaphoreGetFdInfoKHR *info, int *fd)
{
   VK_FROM_HANDLE(vk_device, vk, device);
   VkResult result = vk_device_check_status(vk);
   return result == VK_SUCCESS ? vk_common_GetSemaphoreFdKHR(device, info, fd) : result;
}
