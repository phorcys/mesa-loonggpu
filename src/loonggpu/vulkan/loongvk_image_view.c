/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loongvk_private.h"

#include "loongvk_entrypoints.h"

#include "vk_format.h"
#include "vk_format_info.h"
#include "vk_log.h"

#include "util/set.h"

/* Return true when an alternate view format may be used on the image.
 *
 * VK_KHR_image_format_list: with VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT the view
 * format must be one of the formats the image was created with (either the
 * explicit VkImageFormatListCreateInfo::pViewFormats or, without one, any
 * format in the image format's compatibility class).  On LG200 the alternate
 * format additionally has to decode from the same fixed carrier (same byte
 * storage and same tile2 image-data class) as the image format - the surface
 * is allocated and addressed with the image format, so a different texel
 * layout or byte size would read garbage.  Depth/stencil and multi-planar
 * images are each only compatible with themselves and stay rejected here. */
bool
loongvk_view_format_compatible(const struct loongvk_image *image,
                               VkFormat view_format)
{
   if (!image)
      return false;

   if (view_format == image->vk.format)
      return true;

   /* A mutable image is required before any alternate format is legal. */
   if (!(image->vk.create_flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT))
      return false;

   /* Depth/stencil formats are only compatible with themselves. */
   struct loongvk_format_info view_info;
   if (vk_format_is_depth_or_stencil(image->vk.format) ||
       vk_format_is_depth_or_stencil(view_format))
      return false;

   /* The view format must be in the image's allowed view-format list.  The
    * list is the explicit pViewFormats when one was given at image creation,
    * otherwise the Mesa default compatibility class of the image format.  A
    * mutable image with an empty (or absent) explicit list allows any format
    * in the image format's compatibility class. */
   if (image->view_formats && image->view_format_count) {
      bool in_list = false;
      for (uint32_t i = 0; i < image->view_format_count; i++) {
         if (image->view_formats[i] == view_format) {
            in_list = true;
            break;
         }
      }
      if (!in_list)
         return false;
   } else {
      const struct vk_format_class_info *image_class =
         vk_format_get_class_info(image->vk.format);
      bool compatible = false;
      for (uint32_t i = 0; i < image_class->format_count; i++) {
         if (image_class->formats[i] == view_format) {
            compatible = true;
            break;
         }
      }
      if (!compatible)
         return false;
   }

   /* The alternate format must decode through the same LG200 carrier as the
    * image format: identical byte storage and identical tile2 image-data
    * class, so the fixed surface address math and texel layout hold. */
   struct loongvk_format_info image_info;
   if (!loongvk_get_format_info(image->vk.format, &image_info) ||
       !loongvk_get_format_info(view_format, &view_info) ||
       image_info.storage_size != view_info.storage_size ||
       image_info.image_data_format != view_info.image_data_format ||
       !view_info.color)
      return false;

   return true;
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_CreateImageView(VkDevice device_handle,
                        const VkImageViewCreateInfo *pCreateInfo,
                        const VkAllocationCallbacks *pAllocator,
                        VkImageView *pView)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_image, image, pCreateInfo->image);
   struct loongvk_format_info format;
   const bool ycbcr = loongvk_ycbcr_format_supported(pCreateInfo->format);
   if (!image || pCreateInfo->flags ||
       !loongvk_view_format_compatible(image, pCreateInfo->format) ||
       (!ycbcr && !loongvk_get_format_info(pCreateInfo->format, &format)))
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   const VkImageAspectFlags aspect = !ycbcr && (format.depth || format.stencil)
      ? (format.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) |
           (format.stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0)
      : VK_IMAGE_ASPECT_COLOR_BIT;
   const VkImageSubresourceRange *range = &pCreateInfo->subresourceRange;
   if (range->baseMipLevel >= image->vk.mip_levels)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
   const uint32_t level_count =
      range->levelCount == VK_REMAINING_MIP_LEVELS
         ? image->vk.mip_levels - range->baseMipLevel : range->levelCount;
   /* A 3D image exposes its depth slices as array layers for the 2D and
    * 2D_ARRAY view types that opt in with either compatibility flag.  The core
    * VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT covers *both* view types despite
    * its name: VUID-VkImageViewCreateInfo-image-02724,
    * -subresourceRange-02725 and -subresourceRange-01483 all say "2D or
    * 2D_ARRAY", and -image-06723/-06727 only forbid those view types when no
    * compatibility flag is set.  VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT is
    * the Vulkan 1.3 route and additionally requires the image2DViewOf3D
    * feature.  A depth/stencil attachment cannot be taken from a 3D image, so
    * dEQP-VK.geometry.layered.3d.* renders through the 2D_ARRAY form; the
    * 2D slice form is what dEQP-VK.pipeline.*.render_to_image.*.3d.* uses. */
   const bool is_3d = image->vk.image_type == VK_IMAGE_TYPE_3D;
   const bool compat_2d_view =
      (image->vk.create_flags & VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT) &&
      device->vk.enabled_features.image2DViewOf3D;
   const bool view_of_3d =
      is_3d &&
      ((image->vk.create_flags & VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT) ||
       compat_2d_view) &&
      (pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D ||
       pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D_ARRAY);
   const bool slice_view =
      view_of_3d && pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D;
   const bool array_view_of_3d =
      view_of_3d && pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D_ARRAY;
   const uint32_t available_layers = view_of_3d
      ? u_minify(image->vk.extent.depth, range->baseMipLevel)
      : image->vk.array_layers;
   const uint32_t layer_count =
      range->layerCount == VK_REMAINING_ARRAY_LAYERS
         ? available_layers - range->baseArrayLayer : range->layerCount;
   if (!range->aspectMask || (range->aspectMask & ~aspect) || !level_count ||
       level_count > image->vk.mip_levels - range->baseMipLevel ||
       !layer_count || range->baseArrayLayer >= available_layers ||
       layer_count > available_layers - range->baseArrayLayer)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   bool valid_type = false;
   switch (image->vk.image_type) {
   case VK_IMAGE_TYPE_1D:
      valid_type =
         (pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_1D &&
          layer_count == 1) ||
         pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_1D_ARRAY;
      break;
   case VK_IMAGE_TYPE_2D:
      valid_type =
         (pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D &&
          layer_count == 1) ||
         pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D_ARRAY ||
         /* A plain cube view only has to span six layers: Vulkan requires a
          * six-aligned base layer for CUBE_ARRAY views, not for CUBE ones
          * (dEQP-VK.image.misaligned_cube.* takes two CUBE views from a 7..11
          * layer image with base layers 1..5). */
         (pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_CUBE &&
          (image->vk.create_flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
          layer_count == 6) ||
         (pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY &&
          device->vk.enabled_features.imageCubeArray &&
          (image->vk.create_flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
          layer_count >= 6 && layer_count % 6 == 0 &&
          !(range->baseArrayLayer % 6));
      break;
   case VK_IMAGE_TYPE_3D:
      valid_type =
         (pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_3D &&
          range->baseArrayLayer == 0 && layer_count == 1) ||
         /* VUID-VkImageViewCreateInfo-image-04970: a 2D or 2D_ARRAY view of
          * a 3D image addresses exactly one mip level. */
         (slice_view && level_count == 1 && layer_count == 1) ||
         (array_view_of_3d && level_count == 1 &&
          layer_count <= available_layers - range->baseArrayLayer);
      break;
   default:
      break;
   }
   if (ycbcr && (pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_2D ||
                 range->baseMipLevel != 0 || level_count != 1 ||
                 range->baseArrayLayer != 0 || layer_count != 1))
      valid_type = false;
   if (!valid_type)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   struct loongvk_image_view *view =
      vk_image_view_create(&device->vk, pCreateInfo, pAllocator,
                           sizeof(*view));
   if (!view)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   _mesa_set_add(device->live_image_views, view);
   *pView = loongvk_image_view_to_handle(view);
   return VK_SUCCESS;
}

/* False once the application has destroyed the view.  A descriptor set may
 * still hold the pointer, so callers must check before dereferencing. */
bool
loongvk_image_view_is_live(const struct loongvk_image_view *view)
{
   if (!view)
      return false;
   const struct loongvk_device *device =
      container_of(view->vk.base.device, struct loongvk_device, vk);
   return _mesa_set_search(device->live_image_views, view) != NULL;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_DestroyImageView(VkDevice device_handle, VkImageView view_handle,
                         const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_image_view, view, view_handle);
   if (!view)
      return;
   _mesa_set_remove_key(device->live_image_views, view);
   vk_image_view_destroy(&device->vk, pAllocator, &view->vk);
}
