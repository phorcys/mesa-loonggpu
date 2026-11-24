/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * A buffer view records a byte range and a texel format. The buffer owns
 * the mapped memory used by the descriptor.
 */
#include "loonggpu_private.h"
#include "loonggpu_entrypoints.h"
#include "loonggpu_format.h"

#include "util/format/u_format.h"
#include "vk_alloc.h"
#include "vk_format.h"

bool
loonggpu_texel_buffer_format(VkFormat format,
                             struct loong_buffer_descriptor *descriptor)
{
   if (format == VK_FORMAT_A2B10G10R10_UINT_PACK32 ||
       format == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
      const bool rgb10_uint = format == VK_FORMAT_A2B10G10R10_UINT_PACK32;
      *descriptor = (struct loong_buffer_descriptor){
         .stride = 4,
         .data_format = rgb10_uint ? LG200_BUFFER_DATA_FORMAT_RGB10A2 :
                        LG200_BUFFER_DATA_FORMAT_R11G11B10,
         .number_format = rgb10_uint ? LOONG_BUFFER_NUMBER_FORMAT_UINT :
                          LOONG_BUFFER_NUMBER_FORMAT_FLOAT,
         .swizzle = {LOONG_DESCRIPTOR_CHANNEL_X, LOONG_DESCRIPTOR_CHANNEL_Y,
                     LOONG_DESCRIPTOR_CHANNEL_Z, rgb10_uint ?
                     LOONG_DESCRIPTOR_CHANNEL_W : LOONG_DESCRIPTOR_CHANNEL_ONE},
      };
      return true;
   }

   const enum pipe_format pipe = vk_format_to_pipe_format(format);
   if (!loong_vertex_buffer_descriptor(pipe, descriptor))
      return false;

   const unsigned stride = util_format_get_blocksize(pipe);
   /* The RGB8 and RGB16 vertex formats require padded input. Buffer views
    * use the application's original stride. */
   if (stride == 3 || stride == 6)
      return false;
   descriptor->stride = stride;
   return true;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateBufferView(VkDevice _device,
                          const VkBufferViewCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkBufferView *pView)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_buffer, buffer, pCreateInfo->buffer);
   VkResult result;

   *pView = VK_NULL_HANDLE;
   result = vk_device_check_status(&device->vk);
   if (result != VK_SUCCESS)
      return result;
   if (!buffer || pCreateInfo->flags)
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   unsigned stride = 0;
   struct loong_buffer_descriptor texel;
   if ((buffer->usage & VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT) &&
       loonggpu_texel_buffer_format(pCreateInfo->format, &texel))
      stride = texel.stride;
   if (!stride && (buffer->usage & VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT))
      stride = loonggpu_storage_format_size(pCreateInfo->format);
   if (!stride)
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   const uint64_t offset = pCreateInfo->offset;
   /* Three-component texels may be aligned to the size of one component. */
   const unsigned alignment = MIN2(LOONGGPU_TEXEL_BUFFER_OFFSET_ALIGNMENT,
                                   stride % 3 == 0 ? stride / 3 : stride);
   if (offset >= buffer->size || offset % alignment)
      return vk_error(device, VK_ERROR_UNKNOWN);

   const uint64_t available = buffer->size - offset;
   const uint64_t range = pCreateInfo->range == VK_WHOLE_SIZE ?
      available - available % stride : pCreateInfo->range;
   if (!range || range > available || range % stride ||
       range / stride > LOONGGPU_MAX_TEXEL_BUFFER_ELEMENTS)
      return vk_error(device, VK_ERROR_UNKNOWN);

   struct loonggpu_buffer_view *view =
      vk_zalloc2(&device->vk.alloc, pAllocator, sizeof(*view), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!view)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   view->buffer = buffer;
   view->format = pCreateInfo->format;
   view->offset = offset;
   view->range = range;
   vk_object_base_init(&device->vk, &view->base, VK_OBJECT_TYPE_BUFFER_VIEW);
   *pView = loonggpu_buffer_view_to_handle(view);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyBufferView(VkDevice _device, VkBufferView _view,
                           const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_buffer_view, view, _view);

   if (!view)
      return;
   vk_object_base_finish(&view->base);
   vk_free2(&device->vk.alloc, pAllocator, view);
}
