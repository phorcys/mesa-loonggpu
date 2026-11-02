/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loongvk_private.h"

#include "loongvk_entrypoints.h"

#include "vk_log.h"

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_CreateBufferView(VkDevice device_handle,
                         const VkBufferViewCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkBufferView *pView)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_buffer, buffer, pCreateInfo->buffer);
   uint32_t block_size;
   uint8_t data_format, number_format, swizzle[4];

   if (pCreateInfo->flags || !buffer ||
       !loongvk_get_texel_buffer_info(pCreateInfo->format, &block_size,
                                      &data_format, &number_format, swizzle) ||
       (!(buffer->vk.usage & VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT) &&
        (!(buffer->vk.usage & VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT) ||
         !loongvk_storage_texel_buffer_format(pCreateInfo->format))) ||
       !block_size || pCreateInfo->offset % block_size ||
       pCreateInfo->offset > buffer->vk.size)
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   const uint64_t available = buffer->vk.size - pCreateInfo->offset;
   const uint64_t range = pCreateInfo->range == VK_WHOLE_SIZE
                             ? available : pCreateInfo->range;
   if (!range || range > available || range % block_size)
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   struct loongvk_buffer_view *view =
      vk_buffer_view_create(&device->vk, pCreateInfo, pAllocator,
                            sizeof(*view));
   if (!view)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   view->data_format = data_format;
   view->number_format = number_format;
   memcpy(view->swizzle, swizzle, sizeof(view->swizzle));
   _mesa_set_add(device->live_buffer_views, view);
   *pView = loongvk_buffer_view_to_handle(view);
   return VK_SUCCESS;
}

/* False once the application has destroyed the view.  A descriptor set may
 * still hold the pointer, so callers must check before dereferencing. */
bool
loongvk_buffer_view_is_live(const struct loongvk_device *device,
                            const struct loongvk_buffer_view *view)
{
   if (!device || !view)
      return false;
   return _mesa_set_search(device->live_buffer_views, view) != NULL;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_DestroyBufferView(VkDevice device_handle, VkBufferView view_handle,
                          const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_buffer_view, view, view_handle);
   if (!view)
      return;
   _mesa_set_remove_key(device->live_buffer_views, view);
   vk_buffer_view_destroy(&device->vk, pAllocator, &view->vk);
}
