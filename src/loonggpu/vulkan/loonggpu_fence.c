/* SPDX-License-Identifier: MIT */
/* Fence allocation, temporary imports and host waits use Mesa runtime. */
#include "loonggpu_private.h"
#include "loonggpu_entrypoints.h"
#include "vk_common_entrypoints.h"

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateFence(VkDevice device, const VkFenceCreateInfo *info,
                     const VkAllocationCallbacks *alloc, VkFence *fence)
{
   VK_FROM_HANDLE(vk_device, vk, device);
   VkResult result = vk_device_check_status(vk);
   return result == VK_SUCCESS ? vk_common_CreateFence(device, info, alloc, fence) : result;
}
VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyFence(VkDevice device, VkFence fence, const VkAllocationCallbacks *alloc)
{
   vk_common_DestroyFence(device, fence, alloc);
}
/* A DRM syncobj wait reports readiness for failed fences as well. Inspect
 * the active binary payload after readiness, including temporary imports. */
static VkResult
loonggpu_fence_payload_result(struct loonggpu_device *device, VkFence handle)
{
   VK_FROM_HANDLE(vk_fence, fence, handle);
   struct vk_drm_syncobj *sync =
      vk_sync_as_drm_syncobj(vk_fence_get_active_sync(fence));
   if (!sync)
      return VK_SUCCESS;

   struct loonggpu_winsys *ws = device->core->ws;
   int status = 0;
   int ret = loonggpu_drm_syncobj_status(loonggpu_winsys_fd(ws),
                                         sync->syncobj, &status);
   if (!ret && status > 0)
      return VK_SUCCESS;
   int error = loonggpu_winsys_error_status(ws, ret ? ret : status,
      ret ? LOONGGPU_ERROR_ADMISSION_CHANNEL : LOONGGPU_ERROR_COMPLETION_CHANNEL);
   if (loonggpu_winsys_error(ws))
      return vk_device_check_status(&device->vk);
   return error == -ENOMEM ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_ERROR_UNKNOWN;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetFenceStatus(VkDevice device, VkFence fence)
{
   VK_FROM_HANDLE(vk_device, vk, device);
   VkResult result = vk_device_check_status(vk);
   if (result == VK_SUCCESS)
      result = vk_common_GetFenceStatus(device, fence);
   return result == VK_SUCCESS ?
      loonggpu_fence_payload_result(loonggpu_device_from_handle(device), fence) : result;
}
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_ResetFences(VkDevice device, uint32_t count, const VkFence *fences)
{
   VK_FROM_HANDLE(vk_device, vk, device);
   VkResult result = vk_device_check_status(vk);
   return result == VK_SUCCESS ? vk_common_ResetFences(device, count, fences) : result;
}
VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_WaitForFences(VkDevice device, uint32_t count, const VkFence *fences,
                      VkBool32 all, uint64_t timeout)
{
   VK_FROM_HANDLE(vk_device, vk, device);
   VkResult result = vk_device_check_status(vk);
   if (result == VK_SUCCESS)
      result = vk_common_WaitForFences(device, count, fences, all, timeout);
   if (result != VK_SUCCESS)
      return result;
   VkResult first_error = VK_SUCCESS;
   for (uint32_t i = 0; i < count; i++) {
      if (!all && count > 1) {
         result = loonggpu_GetFenceStatus(device, fences[i]);
         if (result == VK_NOT_READY)
            continue;
      } else {
         result = loonggpu_fence_payload_result(loonggpu_device_from_handle(device), fences[i]);
      }
      if (result == VK_ERROR_DEVICE_LOST ||
          (all && result != VK_SUCCESS) || (!all && result == VK_SUCCESS))
         return result;
      if (first_error == VK_SUCCESS)
         first_error = result;
   }
   return first_error;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_ImportFenceFdKHR(VkDevice device, const VkImportFenceFdInfoKHR *info)
{
   VK_FROM_HANDLE(vk_device, vk, device);
   /* Check before import: success transfers ownership of the application's FD. */
   VkResult result = vk_device_check_status(vk);
   return result == VK_SUCCESS ? vk_common_ImportFenceFdKHR(device, info) : result;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetFenceFdKHR(VkDevice device, const VkFenceGetFdInfoKHR *info, int *fd)
{
   VK_FROM_HANDLE(vk_device, vk, device);
   VkResult result = vk_device_check_status(vk);
   return result == VK_SUCCESS ? vk_common_GetFenceFdKHR(device, info, fd) : result;
}
