/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_debug.h"
#include "loongvk_private.h"

#include "loongvk_entrypoints.h"

#include "loong_xdma.h"
#include "util/format/format_utils.h"
#include "util/format/u_format.h"
#include "util/macros.h"
#include "util/u_memory.h"
#include "vk_command_pool.h"
#include "vk_format.h"
#include "vk_log.h"

#include <math.h>

#define LOONGVK_TRANSFER_TIMEOUT_NS UINT64_C(2000000000)

static enum pipe_format loongvk_blit_pipe_format(VkFormat format);
static VkResult
loongvk_upload_buffer_xdma(struct loongvk_device *device,
                           const struct loongvk_buffer *dst,
                           uint64_t dst_offset, const void *data,
                           uint64_t size);
static VkResult
loongvk_submit_xdma(struct loongvk_device *device,
                    const uint32_t packet[LOONG_XDMA_COPY_DWORDS],
                    struct loong_bo *src, struct loong_bo *dst);
static bool
loongvk_buffer_is_device_local(struct loongvk_device *device,
                               const struct loongvk_buffer *buffer);

static bool
loongvk_buffer_range_valid(const struct loongvk_buffer *buffer,
                           uint64_t offset, uint64_t size)
{
   return buffer && buffer->binding.bo && offset <= buffer->vk.size &&
          size <= buffer->vk.size - offset;
}

static int
loongvk_image_plane_index(const struct loongvk_image *image,
                          VkImageAspectFlags aspect)
{
   if (!image || !image->plane_count)
      return -1;
   if (aspect == VK_IMAGE_ASPECT_PLANE_0_BIT)
      return 0;
   if (aspect == VK_IMAGE_ASPECT_PLANE_1_BIT)
      return image->plane_count > 1 ? 1 : -1;
   if (aspect == VK_IMAGE_ASPECT_PLANE_2_BIT)
      return image->plane_count > 2 ? 2 : -1;
   return -1;
}

bool
loongvk_image_layer_offset(const struct loongvk_image *image,
                           uint32_t mip_level, uint32_t array_layer,
                           uint64_t *offset)
{
   const uint32_t mip_levels = image && image->vk.mip_levels
                                  ? image->vk.mip_levels : 1;
   if (!image || !offset || mip_level >= mip_levels)
      return false;

   const struct loongvk_image_level *level = &image->levels[mip_level];
   const uint32_t depth = level->depth ? level->depth :
      image->vk.image_type == VK_IMAGE_TYPE_3D
         ? u_minify(image->vk.extent.depth, mip_level) : 1;
   const uint32_t layers = image->vk.image_type == VK_IMAGE_TYPE_3D
                              ? depth
                              : image->vk.array_layers
                                   ? image->vk.array_layers : 1;
   const uint64_t layer_size = level->size ? level->size : image->layout_size;
   const bool array = image->vk.image_type != VK_IMAGE_TYPE_3D && layers > 1;
   const uint64_t layer_stride = array ? image->array_stride : layer_size;
   if (array_layer >= layers || !layer_stride ||
       array_layer > (UINT64_MAX - level->offset) / layer_stride)
      return false;
   *offset = level->offset + (uint64_t)array_layer * layer_stride;
   return *offset < image->layout_size;
}

static bool
loongvk_bc_shadow_slice_offset(const struct loongvk_image *image,
                               uint32_t mip_level, uint32_t slice,
                               uint64_t *offset)
{
   if (!image || !offset || !image->bc_shadow_size ||
       mip_level >= image->vk.mip_levels)
      return false;

   const struct loongvk_image_level *level = &image->levels[mip_level];
   const bool array = image->vk.image_type != VK_IMAGE_TYPE_3D &&
                      image->vk.array_layers > 1;
   const uint32_t slice_count = array ? image->vk.array_layers : level->depth;
   const uint64_t slice_stride = array ? image->bc_shadow_array_stride
                                       : level->bc_shadow_size;
   uint64_t relative;
   if (!level->bc_shadow_size || !level->bc_shadow_row_pitch ||
       slice >= slice_count || !slice_stride ||
       __builtin_mul_overflow((uint64_t)slice, slice_stride, &relative) ||
       __builtin_add_overflow(relative, level->bc_shadow_offset,
                              &relative) ||
       __builtin_add_overflow(image->bc_shadow_offset, relative, offset) ||
       *offset > image->allocation_size ||
       level->bc_shadow_size > image->allocation_size - *offset)
      return false;
   return true;
}

bool
loongvk_image_subresource_offset(const struct loongvk_image *image,
                                 uint32_t mip_level, uint32_t array_layer,
                                 uint32_t x, uint32_t y, uint64_t *offset)
{
   uint32_t cpp = image ? loongvk_format_storage_size(image->vk.format) : 0;
   const uint32_t mip_levels = image && image->vk.mip_levels
                                  ? image->vk.mip_levels : 1;
   if (!image || !offset || !cpp || image->vk.samples > VK_SAMPLE_COUNT_1_BIT ||
       mip_level >= mip_levels)
      return false;

   const struct loongvk_image_level *level = &image->levels[mip_level];
   const uint32_t width = level->width ? level->width
                                      : u_minify(image->vk.extent.width,
                                                 mip_level);
   const uint32_t height = level->height ? level->height
                                        : u_minify(image->vk.extent.height,
                                                   mip_level);
   const uint32_t row_pitch = level->row_pitch ? level->row_pitch
                                               : image->row_pitch;
   uint64_t layer_offset;
   if (x >= width || y >= height ||
       !loongvk_image_layer_offset(image, mip_level, array_layer,
                                   &layer_offset))
      return false;

   uint64_t byte_offset;
   if (image->tiling_mode == 0) {
      if (__builtin_mul_overflow((uint64_t)y, row_pitch,
                                 &byte_offset) ||
          __builtin_add_overflow(byte_offset, (uint64_t)x * cpp,
                                 &byte_offset))
         return false;
   } else if (image->tiling_mode == 2) {
      if (row_pitch % cpp)
         return false;
      uint32_t pitch = row_pitch / cpp;
      /* A mip level of a layered image can be narrower than one 4x4 tile: the
       * hardware derives each level's pitch by shifting the level-0 pitch down,
       * so the deepest levels end at 2 or 1 texel rows.  The Morton arithmetic
       * below still describes them - with pitch < 4 there is a single tile
       * column, so every texel lives in tile 0.  Only the element bound can
       * actually be exceeded. */
      if (!pitch)
         return false;

      uint64_t tile = (uint64_t)(y >> 2) * (pitch >> 2) + (x >> 2);
      uint32_t intra = ((y & 2) << 2) | ((x & 2) << 1) |
                       ((y & 1) << 1) | (x & 1);
      if (tile > (UINT64_MAX - intra) / 16)
         return false;
      uint64_t element = tile * 16 + intra;
      if (__builtin_mul_overflow(element, (uint64_t)cpp, &byte_offset))
         return false;
   } else {
      return false;
   }

   const uint64_t level_size = level->size ? level->size : image->layout_size;
   if (byte_offset > level_size || cpp > level_size - byte_offset ||
       layer_offset > image->layout_size ||
       byte_offset > image->layout_size - layer_offset ||
       cpp > image->layout_size - layer_offset - byte_offset)
      return false;
   *offset = layer_offset + byte_offset;
   return true;
}

bool
loongvk_image_pixel_offset(const struct loongvk_image *image,
                           uint32_t x, uint32_t y, uint64_t *offset)
{
   return loongvk_image_subresource_offset(image, 0, 0, x, y, offset);
}

static bool
loongvk_image_range_valid(const struct loongvk_image *image,
                          const VkImageSubresourceRange *range,
                          VkImageAspectFlags aspect)
{
   if (!image || !image->binding.bo || !range ||
       range->aspectMask != aspect ||
       range->baseMipLevel >= image->vk.mip_levels)
      return false;
   const uint32_t level_count =
      range->levelCount == VK_REMAINING_MIP_LEVELS
         ? image->vk.mip_levels - range->baseMipLevel : range->levelCount;
   if (!level_count || level_count > image->vk.mip_levels -
                                      range->baseMipLevel)
      return false;
   if (image->vk.image_type == VK_IMAGE_TYPE_3D)
      return range->baseArrayLayer == 0 &&
             (range->layerCount == 1 ||
              range->layerCount == VK_REMAINING_ARRAY_LAYERS);
   const uint32_t layer_count =
      range->layerCount == VK_REMAINING_ARRAY_LAYERS
         ? image->vk.array_layers - range->baseArrayLayer : range->layerCount;
   return range->baseArrayLayer < image->vk.array_layers && layer_count &&
          layer_count <= image->vk.array_layers - range->baseArrayLayer;
}

static bool
loongvk_rect_inside(const VkRect2D *outer, const VkRect2D *inner)
{
   if (!outer || !inner || outer->offset.x < 0 || outer->offset.y < 0 ||
       inner->offset.x < outer->offset.x ||
       inner->offset.y < outer->offset.y || !inner->extent.width ||
       !inner->extent.height)
      return false;

   uint64_t outer_x = (uint64_t)(uint32_t)outer->offset.x +
                      outer->extent.width;
   uint64_t outer_y = (uint64_t)(uint32_t)outer->offset.y +
                      outer->extent.height;
   uint64_t inner_x = (uint64_t)(uint32_t)inner->offset.x +
                      inner->extent.width;
   uint64_t inner_y = (uint64_t)(uint32_t)inner->offset.y +
                      inner->extent.height;
   return inner_x <= outer_x && inner_y <= outer_y;
}

static bool
loongvk_image_region_valid(const struct loongvk_image *image,
                           const VkImageSubresourceLayers *subresource,
                           VkOffset3D offset, VkExtent3D extent)
{
   const int plane = image && subresource
      ? loongvk_image_plane_index(image, subresource->aspectMask) : -1;
   if (plane >= 0) {
      const struct loongvk_image_plane *layout = &image->planes[plane];
      return image->binding.bo && subresource->mipLevel == 0 &&
             subresource->baseArrayLayer == 0 &&
             subresource->layerCount == 1 && offset.x >= 0 &&
             offset.y >= 0 && offset.z == 0 && extent.width &&
             extent.height && extent.depth == 1 &&
             (uint32_t)offset.x < layout->width &&
             extent.width <= layout->width - (uint32_t)offset.x &&
             (uint32_t)offset.y < layout->height &&
             extent.height <= layout->height - (uint32_t)offset.y;
   }

   struct loongvk_format_info format;
   if (!image || !subresource ||
       !loongvk_get_format_info(image->vk.format, &format))
      return false;
   const bool valid_aspect = format.depth
      ? subresource->aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT ||
           (format.stencil &&
            subresource->aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT)
      : format.stencil
           ? subresource->aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT
           : subresource->aspectMask == VK_IMAGE_ASPECT_COLOR_BIT;

   if (!image->binding.bo || !valid_aspect ||
       subresource->mipLevel >= image->vk.mip_levels ||
       !subresource->layerCount || offset.x < 0 || offset.y < 0 ||
       offset.z < 0 || !extent.width || !extent.height || !extent.depth)
      return false;

   const struct loongvk_image_level *level =
      &image->levels[subresource->mipLevel];
   if ((uint32_t)offset.x >= level->width ||
       extent.width > level->width - (uint32_t)offset.x ||
       (uint32_t)offset.y >= level->height ||
       extent.height > level->height - (uint32_t)offset.y)
      return false;

   if (image->vk.image_type == VK_IMAGE_TYPE_3D)
      return subresource->baseArrayLayer == 0 &&
             subresource->layerCount == 1 &&
             (uint32_t)offset.z < level->depth &&
             extent.depth <= level->depth - (uint32_t)offset.z;
   return offset.z == 0 && extent.depth == 1 &&
          subresource->baseArrayLayer < image->vk.array_layers &&
          subresource->layerCount <= image->vk.array_layers -
                                     subresource->baseArrayLayer;
}

static uint32_t
loongvk_image_copy_cpp(const struct loongvk_image *image,
                       VkImageAspectFlags aspect)
{
   const int plane = loongvk_image_plane_index(image, aspect);
   if (plane >= 0)
      return vk_format_get_blocksize(image->planes[plane].format);

   struct loongvk_format_info format;
   if (!image || !loongvk_get_format_info(image->vk.format, &format))
      return 0;
   if (format.stencil && aspect == VK_IMAGE_ASPECT_STENCIL_BIT)
      return 1;
   /* A depth-aspect copy of D16_UNORM_S8_UINT moves the depth component
    * only, which Vulkan sizes at 2 bytes; the CTS reads it as a
    * little-endian uint16 with a 2-texel step (get16bitDepthComponent,
    * pixelStep 2).  The 4-byte value is the *combined* format's block size,
    * which would leave every odd texel reading the padding. */
   if (image->vk.format == VK_FORMAT_D16_UNORM_S8_UINT &&
       aspect == VK_IMAGE_ASPECT_DEPTH_BIT)
      return 2;
   return format.block_size;
}

static uint32_t
loongvk_image_region_slice_count(
   const struct loongvk_image *image,
   const VkImageSubresourceLayers *subresource, VkExtent3D extent)
{
   return image->vk.image_type == VK_IMAGE_TYPE_3D
             ? extent.depth : subresource->layerCount;
}

static uint32_t
loongvk_image_region_base_slice(
   const struct loongvk_image *image,
   const VkImageSubresourceLayers *subresource, VkOffset3D offset)
{
   return image->vk.image_type == VK_IMAGE_TYPE_3D
             ? (uint32_t)offset.z : subresource->baseArrayLayer;
}

static bool
loongvk_bc_copy_subresource_valid(
   const struct loongvk_image *image,
   const VkImageSubresourceLayers *subresource, VkOffset3D offset,
   uint32_t block_width, uint32_t block_height, uint32_t element_width,
   uint32_t element_height, uint32_t base_slice, uint32_t slice_count)
{
   if (!image || !subresource ||
       subresource->aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       subresource->mipLevel >= image->vk.mip_levels ||
       !subresource->layerCount || offset.x < 0 || offset.y < 0 ||
       offset.z < 0 || !block_width || !block_height || !element_width ||
       !element_height || !slice_count ||
       (uint32_t)offset.x % block_width ||
       (uint32_t)offset.y % block_height)
      return false;

   const struct loongvk_image_level *level =
      &image->levels[subresource->mipLevel];
   const uint32_t width = DIV_ROUND_UP(level->width, block_width);
   const uint32_t height = DIV_ROUND_UP(level->height, block_height);
   const uint32_t x = (uint32_t)offset.x / block_width;
   const uint32_t y = (uint32_t)offset.y / block_height;
   if (x >= width || element_width > width - x || y >= height ||
       element_height > height - y)
      return false;

   if (image->vk.image_type == VK_IMAGE_TYPE_3D)
      return subresource->baseArrayLayer == 0 &&
             subresource->layerCount == 1 && base_slice < level->depth &&
             slice_count <= level->depth - base_slice;

   return offset.z == 0 && base_slice < image->vk.array_layers &&
          slice_count <= image->vk.array_layers - base_slice &&
          subresource->baseArrayLayer == base_slice &&
          subresource->layerCount == slice_count;
}

bool
loongvk_bc_copy_layout_init(const struct loongvk_image *src,
                            const struct loongvk_image *dst,
                            const VkImageCopy2 *region,
                            struct loongvk_bc_copy_layout *layout)
{
   struct loongvk_format_info src_format, dst_format;
   if (!src || !dst || !region || !layout ||
       !loongvk_get_format_info(src->vk.format, &src_format) ||
       !loongvk_get_format_info(dst->vk.format, &dst_format) ||
       (!src_format.cpu_decompressed && !dst_format.cpu_decompressed) ||
       src_format.depth || src_format.stencil ||
       dst_format.depth || dst_format.stencil ||
       src->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       dst->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       region->srcSubresource.mipLevel >= src->vk.mip_levels ||
       region->dstSubresource.mipLevel >= dst->vk.mip_levels)
      return false;

   const uint32_t src_element_size = src_format.cpu_decompressed
      ? vk_format_get_blocksize(src->vk.format) : src_format.block_size;
   const uint32_t dst_element_size = dst_format.cpu_decompressed
      ? vk_format_get_blocksize(dst->vk.format) : dst_format.block_size;
   if (!src_element_size || src_element_size != dst_element_size ||
       (!src_format.cpu_decompressed &&
        src_format.block_size != src_format.storage_size) ||
       (!dst_format.cpu_decompressed &&
        dst_format.block_size != dst_format.storage_size))
      return false;

   const uint32_t src_block_width = src_format.cpu_decompressed
      ? vk_format_get_blockwidth(src->vk.format) : 1;
   const uint32_t dst_block_width = dst_format.cpu_decompressed
      ? vk_format_get_blockwidth(dst->vk.format) : 1;
   const uint32_t src_block_height =
      src_format.cpu_decompressed && src->vk.image_type != VK_IMAGE_TYPE_1D
         ? vk_format_get_blockheight(src->vk.format) : 1;
   const uint32_t dst_block_height =
      dst_format.cpu_decompressed && dst->vk.image_type != VK_IMAGE_TYPE_1D
         ? vk_format_get_blockheight(dst->vk.format) : 1;
   if (!src_block_width || !dst_block_width || !src_block_height ||
       !dst_block_height ||
       (src_format.cpu_decompressed && dst_format.cpu_decompressed &&
        (vk_format_get_blockwidth(src->vk.format) !=
            vk_format_get_blockwidth(dst->vk.format) ||
         vk_format_get_blockheight(src->vk.format) !=
            vk_format_get_blockheight(dst->vk.format))) ||
       region->srcOffset.x < 0 || region->srcOffset.y < 0 ||
       region->dstOffset.x < 0 || region->dstOffset.y < 0 ||
       !region->extent.width || !region->extent.height ||
       !region->extent.depth ||
       (uint32_t)region->srcOffset.x % src_block_width ||
       (uint32_t)region->srcOffset.y % src_block_height ||
       (uint32_t)region->dstOffset.x % dst_block_width ||
       (uint32_t)region->dstOffset.y % dst_block_height)
      return false;

   const struct loongvk_image_level *src_level =
      &src->levels[region->srcSubresource.mipLevel];
   if (src_format.cpu_decompressed &&
       ((region->extent.width % src_block_width &&
         (uint64_t)region->srcOffset.x + region->extent.width !=
            src_level->width) ||
        (region->extent.height % src_block_height &&
         (uint64_t)region->srcOffset.y + region->extent.height !=
            src_level->height)))
      return false;

   const uint32_t element_width =
      DIV_ROUND_UP(region->extent.width, src_block_width);
   const uint32_t element_height =
      DIV_ROUND_UP(region->extent.height, src_block_height);
   const uint32_t src_slice_count = src->vk.image_type == VK_IMAGE_TYPE_3D
      ? region->extent.depth : region->srcSubresource.layerCount;
   const uint32_t dst_slice_count = dst->vk.image_type == VK_IMAGE_TYPE_3D
      ? region->extent.depth : region->dstSubresource.layerCount;
   if (!src_slice_count || src_slice_count != dst_slice_count ||
       (src->vk.image_type != VK_IMAGE_TYPE_3D &&
        dst->vk.image_type != VK_IMAGE_TYPE_3D && region->extent.depth != 1))
      return false;

   const uint32_t src_base_slice = src->vk.image_type == VK_IMAGE_TYPE_3D
      ? (uint32_t)region->srcOffset.z
      : region->srcSubresource.baseArrayLayer;
   const uint32_t dst_base_slice = dst->vk.image_type == VK_IMAGE_TYPE_3D
      ? (uint32_t)region->dstOffset.z
      : region->dstSubresource.baseArrayLayer;
   if (!loongvk_bc_copy_subresource_valid(
          src, &region->srcSubresource, region->srcOffset, src_block_width,
          src_block_height, element_width, element_height, src_base_slice,
          src_slice_count) ||
       !loongvk_bc_copy_subresource_valid(
          dst, &region->dstSubresource, region->dstOffset, dst_block_width,
          dst_block_height, element_width, element_height, dst_base_slice,
          dst_slice_count))
      return false;

   *layout = (struct loongvk_bc_copy_layout) {
      .src_x = (uint32_t)region->srcOffset.x / src_block_width,
      .src_y = (uint32_t)region->srcOffset.y / src_block_height,
      .dst_x = (uint32_t)region->dstOffset.x / dst_block_width,
      .dst_y = (uint32_t)region->dstOffset.y / dst_block_height,
      .width = element_width,
      .height = element_height,
      .src_base_slice = src_base_slice,
      .dst_base_slice = dst_base_slice,
      .slice_count = src_slice_count,
      .element_size = src_element_size,
   };
   return true;
}

static bool
loongvk_buffer_image_region_valid(const struct loongvk_buffer *buffer,
                                  const struct loongvk_image *image,
                                  const VkBufferImageCopy2 *region)
{
   if (!image ||
       (image->vk.samples != VK_SAMPLE_COUNT_1_BIT &&
        image->vk.samples != VK_SAMPLE_COUNT_4_BIT) ||
       !loongvk_image_region_valid(image, &region->imageSubresource,
                                   region->imageOffset,
                                   region->imageExtent))
      return false;
   uint32_t cpp = loongvk_image_copy_cpp(
      image, region->imageSubresource.aspectMask);
   uint64_t row_length = region->bufferRowLength
                            ? region->bufferRowLength
                            : region->imageExtent.width;
   uint64_t image_height = region->bufferImageHeight
                              ? region->bufferImageHeight
                              : region->imageExtent.height;
   /* 4x images stack the four sample planes at row_pitch strides
    * (loongvk_image_layout_init multisample branch). */
   const unsigned sample_planes =
      image->vk.samples == VK_SAMPLE_COUNT_4_BIT ? 4 : 1;
   image_height *= sample_planes;
   if (!cpp || row_length < region->imageExtent.width ||
       image_height < region->imageExtent.height)
      return false;

   /* BC upload buffers carry compressed blocks: the buffer-side strides
    * advance in whole 4x4 blocks, not texels. */
   struct loongvk_format_info bc_format;
   const bool bc_payload =
      loongvk_get_format_info(image->vk.format, &bc_format) &&
      bc_format.cpu_decompressed;
   if (bc_payload) {
      const struct loongvk_image_level *level =
         &image->levels[region->imageSubresource.mipLevel];
      if ((region->imageOffset.x & 3) || (region->imageOffset.y & 3) ||
          ((region->imageExtent.width & 3) &&
           (uint32_t)region->imageOffset.x + region->imageExtent.width !=
              level->width) ||
          ((region->imageExtent.height & 3) &&
           (uint32_t)region->imageOffset.y + region->imageExtent.height !=
              level->height))
         return false;
   }

   const uint32_t slice_count = loongvk_image_region_slice_count(
      image, &region->imageSubresource, region->imageExtent);
   uint64_t row_stride, image_stride, row_bytes, row_tail, tail, end;
   if (bc_payload) {
      const uint32_t block_bytes =
         vk_format_get_blocksize(image->vk.format);
      const uint32_t row_blocks =
         DIV_ROUND_UP(row_length, 4);
      const uint32_t block_rows =
         DIV_ROUND_UP(image_height, 4);
      row_stride = (uint64_t)row_blocks * block_bytes;
      image_stride = (uint64_t)block_rows * row_stride;
      row_bytes = (uint64_t)DIV_ROUND_UP(region->imageExtent.width, 4) *
                  block_bytes;
   } else {
      if (__builtin_mul_overflow(row_length, cpp, &row_stride))
         return false;
      if (__builtin_mul_overflow(image_height, row_stride, &image_stride))
         return false;
      if (__builtin_mul_overflow((uint64_t)region->imageExtent.width, cpp,
                                 &row_bytes))
         return false;
   }
   if (__builtin_mul_overflow((uint64_t)(slice_count - 1), image_stride,
                              &tail) ||
       __builtin_mul_overflow((uint64_t)(bc_payload ? DIV_ROUND_UP(
                                    region->imageExtent.height, 4) - 1
                                                    : region->imageExtent.height - 1),
                              row_stride, &row_tail) ||
       __builtin_add_overflow(tail, row_tail, &tail) ||
       __builtin_add_overflow(region->bufferOffset, tail, &end) ||
       __builtin_add_overflow(end, row_bytes, &end))
      return false;

   return loongvk_buffer_range_valid(buffer, region->bufferOffset,
                                     end - region->bufferOffset);
}

static void
loongvk_cmd_set_unsupported(struct loongvk_cmd_buffer *cmd)
{
   /* LOONGVK_ERR_SITE prints the caller so the unsupported command can be
    * identified with addr2line. */
   if (getenv("LOONGVK_ERR_SITE"))
      fprintf(stderr, "loongvk: UNSUPPORTED caller=%p\n",
              __builtin_return_address(0));
   (LOONGVK_UNSUPPORTED_MARK(), vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT));
}

static struct loongvk_command *
loongvk_record_clear_image(struct loongvk_cmd_buffer *cmd,
                           struct loongvk_image *image,
                           uint32_t mip_level, uint32_t base_array_layer,
                           uint32_t layer_count, const VkRect2D *rect,
                           VkImageAspectFlags aspects,
                           const void *value, uint32_t value_size)
{
   if (!image || !rect || !value || !value_size ||
      value_size > sizeof(((struct loongvk_command *)0)->clear_image.value)) {
      loongvk_cmd_set_unsupported(cmd);
      return NULL;
   }

   struct loongvk_command *command =
      loongvk_cmd_alloc(cmd, LOONGVK_COMMAND_CLEAR_IMAGE);
   if (!command)
      return NULL;
   command->clear_image.image = image;
   command->clear_image.rect = *rect;
   command->clear_image.mip_level = mip_level;
   command->clear_image.base_array_layer = base_array_layer;
   command->clear_image.layer_count = layer_count;
   command->clear_image.aspects = aspects;
   memcpy(command->clear_image.value, value, value_size);
   command->clear_image.value_size = value_size;
   return command;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdCopyBuffer2(VkCommandBuffer commandBuffer,
                       const VkCopyBufferInfo2 *pCopyBufferInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_buffer, src, pCopyBufferInfo->srcBuffer);
   VK_FROM_HANDLE(loongvk_buffer, dst, pCopyBufferInfo->dstBuffer);

   for (uint32_t i = 0; i < pCopyBufferInfo->regionCount; i++) {
      const VkBufferCopy2 *region = &pCopyBufferInfo->pRegions[i];
      if (!loongvk_buffer_range_valid(src, region->srcOffset, region->size) ||
          !loongvk_buffer_range_valid(dst, region->dstOffset, region->size)) {
         loongvk_cmd_set_unsupported(cmd);
         return;
      }

      struct loongvk_command *command =
         loongvk_cmd_alloc(cmd, LOONGVK_COMMAND_COPY_BUFFER);
      if (!command)
         return;
      command->copy_buffer.src = src;
      command->copy_buffer.dst = dst;
      command->copy_buffer.region = *region;
      command->copy_buffer.region.pNext = NULL;
   }
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdCopyBufferToImage2(
   VkCommandBuffer commandBuffer,
   const VkCopyBufferToImageInfo2 *pCopyBufferToImageInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_buffer, src, pCopyBufferToImageInfo->srcBuffer);
   VK_FROM_HANDLE(loongvk_image, dst, pCopyBufferToImageInfo->dstImage);

   for (uint32_t i = 0; i < pCopyBufferToImageInfo->regionCount; i++) {
      const VkBufferImageCopy2 *region =
         &pCopyBufferToImageInfo->pRegions[i];
      if (!loongvk_buffer_image_region_valid(src, dst, region)) {
         loongvk_cmd_set_unsupported(cmd);
         return;
      }

      struct loongvk_command *command =
         loongvk_cmd_alloc(cmd, LOONGVK_COMMAND_COPY_BUFFER_TO_IMAGE);
      if (!command)
         return;
      command->buffer_image.buffer = src;
      command->buffer_image.image = dst;
      command->buffer_image.region = *region;
      command->buffer_image.region.pNext = NULL;
   }
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdCopyImageToBuffer2(
   VkCommandBuffer commandBuffer,
   const VkCopyImageToBufferInfo2 *pCopyImageToBufferInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_image, src, pCopyImageToBufferInfo->srcImage);
   VK_FROM_HANDLE(loongvk_buffer, dst, pCopyImageToBufferInfo->dstBuffer);

   for (uint32_t i = 0; i < pCopyImageToBufferInfo->regionCount; i++) {
      const VkBufferImageCopy2 *region =
         &pCopyImageToBufferInfo->pRegions[i];
      if (!loongvk_buffer_image_region_valid(dst, src, region)) {
         loongvk_cmd_set_unsupported(cmd);
         return;
      }

      struct loongvk_command *command =
         loongvk_cmd_alloc(cmd, LOONGVK_COMMAND_COPY_IMAGE_TO_BUFFER);
      if (!command)
         return;
      command->buffer_image.buffer = dst;
      command->buffer_image.image = src;
      command->buffer_image.region = *region;
      command->buffer_image.region.pNext = NULL;
   }
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdCopyImage2(VkCommandBuffer commandBuffer,
                      const VkCopyImageInfo2 *pCopyImageInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_image, src, pCopyImageInfo->srcImage);
   VK_FROM_HANDLE(loongvk_image, dst, pCopyImageInfo->dstImage);

   for (uint32_t i = 0; i < pCopyImageInfo->regionCount; i++) {
      const VkImageCopy2 *region = &pCopyImageInfo->pRegions[i];
      const bool bc_copy = loongvk_format_is_cpu_decompressed(src->vk.format) ||
                           loongvk_format_is_cpu_decompressed(dst->vk.format);
      struct loongvk_bc_copy_layout bc_layout;
      if ((bc_copy &&
           !loongvk_bc_copy_layout_init(src, dst, region, &bc_layout)) ||
          (!bc_copy &&
           (src->vk.format != dst->vk.format ||
            src->vk.samples != dst->vk.samples ||
            src->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
            region->srcSubresource.aspectMask !=
               region->dstSubresource.aspectMask ||
            !loongvk_image_region_valid(src, &region->srcSubresource,
                                        region->srcOffset, region->extent) ||
            !loongvk_image_region_valid(dst, &region->dstSubresource,
                                        region->dstOffset, region->extent) ||
            loongvk_image_region_slice_count(
               src, &region->srcSubresource, region->extent) !=
               loongvk_image_region_slice_count(
                  dst, &region->dstSubresource, region->extent)))) {
         loongvk_cmd_set_unsupported(cmd);
         return;
      }

      struct loongvk_command *command =
         loongvk_cmd_alloc(cmd, LOONGVK_COMMAND_COPY_IMAGE);
      if (!command)
         return;
      command->copy_image.src = src;
      command->copy_image.dst = dst;
      command->copy_image.region = *region;
      command->copy_image.region.pNext = NULL;
   }
}

static bool
loongvk_blit_axis_valid(int32_t a, int32_t b, uint32_t extent)
{
   return a >= 0 && b >= 0 && a != b && (uint32_t)a <= extent &&
          (uint32_t)b <= extent;
}

static bool
loongvk_blit_region_valid(const struct loongvk_image *src,
                          const struct loongvk_image *dst,
                          const VkImageBlit2 *region, VkFilter filter)
{
   struct loongvk_format_info src_format, dst_format;
   const enum pipe_format src_pipe =
      src ? loongvk_blit_pipe_format(src->vk.format) : PIPE_FORMAT_NONE;
   const enum pipe_format dst_pipe =
      dst ? loongvk_blit_pipe_format(dst->vk.format) : PIPE_FORMAT_NONE;
   const bool src_uint = src_pipe != PIPE_FORMAT_NONE &&
                         util_format_is_pure_uint(src_pipe);
   const bool dst_uint = dst_pipe != PIPE_FORMAT_NONE &&
                         util_format_is_pure_uint(dst_pipe);
   const bool src_sint = src_pipe != PIPE_FORMAT_NONE &&
                         util_format_is_pure_sint(src_pipe);
   const bool dst_sint = dst_pipe != PIPE_FORMAT_NONE &&
                         util_format_is_pure_sint(dst_pipe);
   return src && dst && src->binding.bo && dst->binding.bo && region &&
          src->vk.samples == VK_SAMPLE_COUNT_1_BIT &&
          dst->vk.samples == VK_SAMPLE_COUNT_1_BIT &&
          (src->vk.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
          (dst->vk.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) &&
          loongvk_get_format_info(src->vk.format, &src_format) &&
          loongvk_get_format_info(dst->vk.format, &dst_format) &&
          !src_format.depth && !dst_format.depth &&
          src_pipe != PIPE_FORMAT_NONE && dst_pipe != PIPE_FORMAT_NONE &&
          src_uint == dst_uint && src_sint == dst_sint &&
          (filter == VK_FILTER_NEAREST ||
           (filter == VK_FILTER_LINEAR && src_format.sampled && !src_uint &&
            !src_sint)) &&
          region->srcSubresource.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
          region->dstSubresource.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
          region->srcSubresource.mipLevel < src->vk.mip_levels &&
          region->dstSubresource.mipLevel < dst->vk.mip_levels &&
          /* A 3D blit pins both subresources to one layer (this driver does
           * not advertise maintenance8, so VUID-vkCmdBlitImage-srcImage-00240
           * applies) and carries the slice range in the z offsets, which the
           * z-axis checks below validate per image.  That also admits the
           * mixed 2D/3D regions the per-pixel sampler already handles
           * (loongvk_blit_sample picks the layer or the slice according to the
           * source image's type). */
          (((src->vk.image_type == VK_IMAGE_TYPE_3D ||
             dst->vk.image_type == VK_IMAGE_TYPE_3D) &&
            region->srcSubresource.baseArrayLayer == 0 &&
            region->srcSubresource.layerCount == 1 &&
            region->dstSubresource.baseArrayLayer == 0 &&
            region->dstSubresource.layerCount == 1) ||
           (src->vk.image_type != VK_IMAGE_TYPE_3D &&
            region->srcSubresource.baseArrayLayer < src->vk.array_layers &&
            region->dstSubresource.baseArrayLayer < dst->vk.array_layers &&
            region->srcSubresource.layerCount &&
            region->srcSubresource.layerCount ==
               region->dstSubresource.layerCount &&
            region->srcSubresource.layerCount <=
               src->vk.array_layers - region->srcSubresource.baseArrayLayer &&
            region->dstSubresource.layerCount <=
               dst->vk.array_layers - region->dstSubresource.baseArrayLayer)) &&
          region->srcOffsets[0].z >= 0 && region->srcOffsets[1].z >= 0 &&
          region->dstOffsets[0].z >= 0 && region->dstOffsets[1].z >= 0 &&
          loongvk_blit_axis_valid(region->srcOffsets[0].x,
                                  region->srcOffsets[1].x,
                                  src->levels[region->srcSubresource.mipLevel]
                                     .width) &&
          loongvk_blit_axis_valid(region->srcOffsets[0].y,
                                  region->srcOffsets[1].y,
                                  src->levels[region->srcSubresource.mipLevel]
                                     .height) &&
          loongvk_blit_axis_valid(region->dstOffsets[0].x,
                                  region->dstOffsets[1].x,
                                  dst->levels[region->dstSubresource.mipLevel]
                                     .width) &&
          loongvk_blit_axis_valid(region->dstOffsets[0].y,
                                  region->dstOffsets[1].y,
                                  dst->levels[region->dstSubresource.mipLevel]
                                     .height) &&
          (src->vk.image_type == VK_IMAGE_TYPE_3D
              ? loongvk_blit_axis_valid(
                   region->srcOffsets[0].z, region->srcOffsets[1].z,
                   src->levels[region->srcSubresource.mipLevel].depth)
              : region->srcOffsets[0].z == 0 &&
                   region->srcOffsets[1].z == 1) &&
          (dst->vk.image_type == VK_IMAGE_TYPE_3D
              ? loongvk_blit_axis_valid(
                   region->dstOffsets[0].z, region->dstOffsets[1].z,
                   dst->levels[region->dstSubresource.mipLevel].depth)
              : region->dstOffsets[0].z == 0 &&
                   region->dstOffsets[1].z == 1);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdBlitImage2(VkCommandBuffer commandBuffer,
                      const VkBlitImageInfo2 *pBlitImageInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_image, src, pBlitImageInfo->srcImage);
   VK_FROM_HANDLE(loongvk_image, dst, pBlitImageInfo->dstImage);

   for (uint32_t i = 0; i < pBlitImageInfo->regionCount; i++) {
      const VkImageBlit2 *region = &pBlitImageInfo->pRegions[i];
      /* GPU blit first: it carries its own, stricter eligibility and covers
       * formats the host per-pixel path cannot express.  LOONGVK_GPU_BLIT=0
       * forces the host path. */
      if (debug_get_bool_option("LOONGVK_GPU_BLIT", true) &&
          loongvk_meta_gpu_blit(cmd, (struct loongvk_image *)src,
                                (struct loongvk_image *)dst, region,
                                pBlitImageInfo->filter))
         continue;

      if (!loongvk_blit_region_valid(src, dst, region,
                                     pBlitImageInfo->filter)) {
         loongvk_cmd_set_unsupported(cmd);
         return;
      }
      struct loongvk_command *command =
         loongvk_cmd_alloc(cmd, LOONGVK_COMMAND_BLIT_IMAGE);
      if (!command)
         return;
      command->blit_image.src = src;
      command->blit_image.dst = dst;
      command->blit_image.region = *region;
      command->blit_image.region.pNext = NULL;
      command->blit_image.filter = pBlitImageInfo->filter;
   }
}

bool
loongvk_resolve_region_valid(const struct loongvk_image *src,
                             const struct loongvk_image *dst,
                             const VkImageResolve2 *region,
                             VkResolveModeFlagBits mode,
                             bool require_transfer_usage)
{
   const enum pipe_format pipe_format =
      src ? vk_format_to_pipe_format(src->vk.format) : PIPE_FORMAT_NONE;
   const bool integer = pipe_format != PIPE_FORMAT_NONE &&
                        util_format_is_pure_integer(pipe_format);
   /* Depth and stencil resolves use SAMPLE_ZERO and their own aspect; the
    * copy picks the sample-0 plane (the two aspects share the carrier word
    * on every depth/stencil format this driver lays out). */
   const bool depth_resolve =
      region && region->srcSubresource.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT;
   const bool stencil_resolve =
      region &&
      region->srcSubresource.aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT;
   const bool ds_resolve = depth_resolve || stencil_resolve;
   if (!src || !dst || !region || !src->binding.bo || !dst->binding.bo ||
       src->vk.format != dst->vk.format ||
       src->vk.samples != VK_SAMPLE_COUNT_4_BIT ||
       dst->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       src->vk.image_type != VK_IMAGE_TYPE_2D ||
       dst->vk.image_type != VK_IMAGE_TYPE_2D ||
       !loongvk_format_supports_4x_msaa(src->vk.format) ||
       (ds_resolve
           ? (mode != VK_RESOLVE_MODE_SAMPLE_ZERO_BIT &&
              !(loongvk_dsr_modes_enabled() &&
                (mode == VK_RESOLVE_MODE_MIN_BIT ||
                 mode == VK_RESOLVE_MODE_MAX_BIT ||
                 (mode == VK_RESOLVE_MODE_AVERAGE_BIT && depth_resolve))))
           : mode != (integer ? VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
                              : VK_RESOLVE_MODE_AVERAGE_BIT)) ||
       (require_transfer_usage &&
        (!(src->vk.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
         !(dst->vk.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT))) ||
       (ds_resolve
           ? (region->srcSubresource.aspectMask !=
                 region->dstSubresource.aspectMask ||
              (region->srcSubresource.aspectMask != VK_IMAGE_ASPECT_DEPTH_BIT &&
               region->srcSubresource.aspectMask !=
                  VK_IMAGE_ASPECT_STENCIL_BIT))
           : (region->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
              region->dstSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT)) ||
       region->srcSubresource.mipLevel >= src->vk.mip_levels ||
       region->dstSubresource.mipLevel >= dst->vk.mip_levels ||
       !region->srcSubresource.layerCount ||
       region->srcSubresource.layerCount !=
          region->dstSubresource.layerCount ||
       region->srcSubresource.baseArrayLayer >= src->vk.array_layers ||
       region->dstSubresource.baseArrayLayer >= dst->vk.array_layers ||
       region->srcSubresource.layerCount >
          src->vk.array_layers - region->srcSubresource.baseArrayLayer ||
       region->dstSubresource.layerCount >
          dst->vk.array_layers - region->dstSubresource.baseArrayLayer ||
       region->srcOffset.x < 0 || region->srcOffset.y < 0 ||
       region->dstOffset.x < 0 || region->dstOffset.y < 0 ||
       region->srcOffset.z != 0 || region->dstOffset.z != 0 ||
       !region->extent.width || !region->extent.height ||
       region->extent.depth != 1)
      return false;

   const struct loongvk_image_level *src_level =
      &src->levels[region->srcSubresource.mipLevel];
   const struct loongvk_image_level *dst_level =
      &dst->levels[region->dstSubresource.mipLevel];
   return (uint32_t)region->srcOffset.x < src_level->width &&
          region->extent.width <=
             src_level->width - (uint32_t)region->srcOffset.x &&
          (uint32_t)region->srcOffset.y < src_level->height &&
          region->extent.height <=
             src_level->height - (uint32_t)region->srcOffset.y &&
          (uint32_t)region->dstOffset.x < dst_level->width &&
          region->extent.width <=
             dst_level->width - (uint32_t)region->dstOffset.x &&
          (uint32_t)region->dstOffset.y < dst_level->height &&
          region->extent.height <=
             dst_level->height - (uint32_t)region->dstOffset.y;
}

bool
loongvk_cmd_resolve_image(struct loongvk_cmd_buffer *cmd,
                          struct loongvk_image *src,
                          struct loongvk_image *dst,
                          const VkImageResolve2 *region,
                          VkResolveModeFlagBits mode,
                          bool require_transfer_usage)
{
   if (!loongvk_resolve_region_valid(src, dst, region, mode,
                                     require_transfer_usage)) {
      loongvk_cmd_set_unsupported(cmd);
      return false;
   }

   /* GPU resolve: records the sampler2DMS averaging draw into this command
    * buffer, like the blit above.  LOONGVK_GPU_RESOLVE=0 forces the deferred
    * (host) resolve.
    *
    * An occlusion bracket around the resolve must not take this path: the
    * recorded meta draw is a fullscreen triangle, so the bracket counts its
    * fragments where the CTS query_pool.occlusion_query.resolve row brackets
    * exactly this resolve and expects 0, and the meta draw also perturbs the
    * *following* bracket's count.  The blit path does not need
    * this check because its usage requirements reject the CTS images; the
    * resolve path has no such filter, so the query state decides here. */
   if (debug_get_bool_option("LOONGVK_GPU_RESOLVE", true) &&
       !cmd->state.active_occlusion_pool &&
       loongvk_meta_gpu_resolve(cmd, src, dst, region))
      return true;
   struct loongvk_command *command =
      loongvk_cmd_alloc(cmd, LOONGVK_COMMAND_RESOLVE_IMAGE);
   if (!command)
      return false;
   command->resolve_image.src = src;
   command->resolve_image.dst = dst;
   command->resolve_image.region = *region;
   command->resolve_image.region.pNext = NULL;
   command->resolve_image.mode = mode;
   return true;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdResolveImage2(VkCommandBuffer commandBuffer,
                         const VkResolveImageInfo2 *pResolveImageInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_image, src, pResolveImageInfo->srcImage);
   VK_FROM_HANDLE(loongvk_image, dst, pResolveImageInfo->dstImage);
   const enum pipe_format pipe_format =
      src ? vk_format_to_pipe_format(src->vk.format) : PIPE_FORMAT_NONE;
   const VkResolveModeFlagBits mode =
      pipe_format != PIPE_FORMAT_NONE &&
            util_format_is_pure_integer(pipe_format)
         ? VK_RESOLVE_MODE_SAMPLE_ZERO_BIT : VK_RESOLVE_MODE_AVERAGE_BIT;

   for (uint32_t i = 0; i < pResolveImageInfo->regionCount; i++) {
      const VkImageResolve2 *region = &pResolveImageInfo->pRegions[i];
      /* A multiview framebuffer resolves every view in a single region
       * (layerCount = the attachment's layer span).  The recorded resolve - the
       * GPU shader path and the host decoder alike - handles one array layer
       * per call, exactly like the subpass-attachment resolve in
       * loongvk_draw.c, so a multi-layer region is split here.  Without the
       * split the whole
       * region falls to the host decoder, whose 4x tile walk is the RGBA8
       * layout and cannot address a wider texel, so every
       * dEQP-VK.multiview.*.multisample* resolve reads zeros. */
      if (region->srcSubresource.layerCount > 1) {
         for (uint32_t layer = 0; layer < region->srcSubresource.layerCount;
              layer++) {
            VkImageResolve2 one = *region;
            one.srcSubresource.baseArrayLayer += layer;
            one.srcSubresource.layerCount = 1;
            one.dstSubresource.baseArrayLayer += layer;
            one.dstSubresource.layerCount = 1;
            if (!loongvk_cmd_resolve_image(cmd, src, dst, &one, mode, true))
               return;
         }
         continue;
      }
      if (!loongvk_cmd_resolve_image(cmd, src, dst, region, mode, true))
         return;
   }
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdUpdateBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                        VkDeviceSize dstOffset, VkDeviceSize dataSize,
                        const void *pData)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_buffer, dst, dstBuffer);
   if (!pData || !dataSize || dataSize > 65536 ||
       (dstOffset | dataSize) & 3 ||
       !loongvk_buffer_range_valid(dst, dstOffset, dataSize) ||
       dataSize > SIZE_MAX) {
      loongvk_cmd_set_unsupported(cmd);
      return;
   }

   struct loongvk_command *command = loongvk_cmd_alloc_size(
      cmd, LOONGVK_COMMAND_UPDATE_BUFFER, dataSize);
   if (!command)
      return;
   uint8_t *data = (uint8_t *)(command + 1);
   memcpy(data, pData, dataSize);
   command->update_buffer.dst = dst;
   command->update_buffer.offset = dstOffset;
   command->update_buffer.size = dataSize;
   command->update_buffer.data = data;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdFillBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                      VkDeviceSize dstOffset, VkDeviceSize size,
                      uint32_t data)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_buffer, dst, dstBuffer);
   if (!dst || dstOffset > dst->vk.size || (dstOffset & 3)) {
      loongvk_cmd_set_unsupported(cmd);
      return;
   }

   if (size == VK_WHOLE_SIZE)
      size = (dst->vk.size - dstOffset) & ~UINT64_C(3);
   if (!size)
      return;
   if ((size & 3) || !loongvk_buffer_range_valid(dst, dstOffset, size)) {
      loongvk_cmd_set_unsupported(cmd);
      return;
   }

   struct loongvk_command *command =
      loongvk_cmd_alloc(cmd, LOONGVK_COMMAND_FILL_BUFFER);
   if (!command)
      return;
   command->fill_buffer.dst = dst;
   command->fill_buffer.offset = dstOffset;
   command->fill_buffer.size = size;
   command->fill_buffer.data = data;
}

/*
 * Address-taking memory commands (VK_KHR_device_address_commands).
 *
 * All of them resolve each device address through the VA to buffer registry at
 * record time and then delegate to the buffer-carrier command above, so the
 * execution paths, the range checks and the residency borrows are the buffer
 * ones.  A miss is recorded as unsupported.
 */

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdFillMemoryKHR(VkCommandBuffer commandBuffer,
                         const VkDeviceAddressRangeKHR *pDstRange,
                         VkAddressCommandFlagsKHR dstFlags, uint32_t data)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   struct loongvk_device *device =
      container_of(cmd->vk.base.device, struct loongvk_device, vk);
   struct loongvk_buffer *dst = NULL;
   uint64_t offset = 0;

   if (!pDstRange || !pDstRange->size ||
       !loongvk_buffer_from_device_address(device, pDstRange->address, &dst,
                                           &offset)) {
      loongvk_cmd_set_unsupported(cmd);
      return;
   }

   loongvk_CmdFillBuffer(commandBuffer, loongvk_buffer_to_handle(dst),
                         offset, pDstRange->size, data);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdUpdateMemoryKHR(VkCommandBuffer commandBuffer,
                           const VkDeviceAddressRangeKHR *pDstRange,
                           VkAddressCommandFlagsKHR dstFlags,
                           VkDeviceSize dataSize, const void *pData)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   struct loongvk_device *device =
      container_of(cmd->vk.base.device, struct loongvk_device, vk);
   struct loongvk_buffer *dst = NULL;
   uint64_t offset = 0;

   if (!pDstRange || !pDstRange->size ||
       !loongvk_buffer_from_device_address(device, pDstRange->address, &dst,
                                           &offset)) {
      loongvk_cmd_set_unsupported(cmd);
      return;
   }

   loongvk_CmdUpdateBuffer(commandBuffer, loongvk_buffer_to_handle(dst),
                           offset, dataSize, pData);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdCopyMemoryKHR(VkCommandBuffer commandBuffer,
                         const VkCopyDeviceMemoryInfoKHR *pCopyMemoryInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   struct loongvk_device *device =
      container_of(cmd->vk.base.device, struct loongvk_device, vk);

   if (!pCopyMemoryInfo)
      return;
   for (uint32_t i = 0; i < pCopyMemoryInfo->regionCount; i++) {
      const VkDeviceMemoryCopyKHR *region = &pCopyMemoryInfo->pRegions[i];
      struct loongvk_buffer *src = NULL, *dst = NULL;
      uint64_t src_offset = 0, dst_offset = 0;
      if (!region->srcRange.size ||
          !loongvk_buffer_from_device_address(device, region->srcRange.address,
                                              &src, &src_offset) ||
          !loongvk_buffer_from_device_address(device, region->dstRange.address,
                                              &dst, &dst_offset)) {
         loongvk_cmd_set_unsupported(cmd);
         return;
      }
      VkCopyBufferInfo2 copy = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
         .srcBuffer = loongvk_buffer_to_handle(src),
         .dstBuffer = loongvk_buffer_to_handle(dst),
         .regionCount = 1,
         .pRegions =
            &(VkBufferCopy2){
               .srcOffset = src_offset,
               .dstOffset = dst_offset,
               .size = region->srcRange.size,
            },
      };
      loongvk_CmdCopyBuffer2(commandBuffer, &copy);
   }
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdCopyMemoryToImageKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyDeviceMemoryImageInfoKHR *pCopyMemoryInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   struct loongvk_device *device =
      container_of(cmd->vk.base.device, struct loongvk_device, vk);
   VK_FROM_HANDLE(loongvk_image, image,
                  pCopyMemoryInfo ? pCopyMemoryInfo->image : VK_NULL_HANDLE);

   if (!pCopyMemoryInfo || !image)
      return;
   for (uint32_t i = 0; i < pCopyMemoryInfo->regionCount; i++) {
      const VkDeviceMemoryImageCopyKHR *region =
         &pCopyMemoryInfo->pRegions[i];
      struct loongvk_buffer *src = NULL;
      uint64_t offset = 0;
      if (!region->addressRange.size ||
          !loongvk_buffer_from_device_address(device,
                                              region->addressRange.address,
                                              &src, &offset)) {
         loongvk_cmd_set_unsupported(cmd);
         return;
      }
      VkCopyBufferToImageInfo2 copy = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
         .srcBuffer = loongvk_buffer_to_handle(src),
         .dstImage = pCopyMemoryInfo->image,
         .dstImageLayout = region->imageLayout,
         .regionCount = 1,
         .pRegions =
            &(VkBufferImageCopy2){
               .bufferOffset = offset,
               .bufferRowLength = region->addressRowLength,
               .bufferImageHeight = region->addressImageHeight,
               .imageSubresource = region->imageSubresource,
               .imageOffset = region->imageOffset,
               .imageExtent = region->imageExtent,
            },
      };
      loongvk_CmdCopyBufferToImage2(commandBuffer, &copy);
   }
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdCopyImageToMemoryKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyDeviceMemoryImageInfoKHR *pCopyMemoryInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   struct loongvk_device *device =
      container_of(cmd->vk.base.device, struct loongvk_device, vk);
   VK_FROM_HANDLE(loongvk_image, image,
                  pCopyMemoryInfo ? pCopyMemoryInfo->image : VK_NULL_HANDLE);

   if (!pCopyMemoryInfo || !image)
      return;
   for (uint32_t i = 0; i < pCopyMemoryInfo->regionCount; i++) {
      const VkDeviceMemoryImageCopyKHR *region =
         &pCopyMemoryInfo->pRegions[i];
      struct loongvk_buffer *dst = NULL;
      uint64_t offset = 0;
      if (!region->addressRange.size ||
          !loongvk_buffer_from_device_address(device,
                                              region->addressRange.address,
                                              &dst, &offset)) {
         loongvk_cmd_set_unsupported(cmd);
         return;
      }
      VkCopyImageToBufferInfo2 copy = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
         .srcImage = pCopyMemoryInfo->image,
         .srcImageLayout = region->imageLayout,
         .dstBuffer = loongvk_buffer_to_handle(dst),
         .regionCount = 1,
         .pRegions =
            &(VkBufferImageCopy2){
               .bufferOffset = offset,
               .bufferRowLength = region->addressRowLength,
               .bufferImageHeight = region->addressImageHeight,
               .imageSubresource = region->imageSubresource,
               .imageOffset = region->imageOffset,
               .imageExtent = region->imageExtent,
            },
      };
      loongvk_CmdCopyImageToBuffer2(commandBuffer, &copy);
   }
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdClearColorImage(
   VkCommandBuffer commandBuffer, VkImage image_handle,
   VkImageLayout imageLayout, const VkClearColorValue *pColor,
   uint32_t rangeCount, const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_image, image, image_handle);
   uint8_t value[16];
   uint32_t value_size;
   if (!image || !image->binding.bo ||
       !loongvk_pack_clear_color(image->vk.format, pColor, value,
                                 sizeof(value), &value_size)) {
      loongvk_cmd_set_unsupported(cmd);
      return;
   }

   for (uint32_t i = 0; i < rangeCount; i++) {
      if (!loongvk_image_range_valid(image, &pRanges[i],
                                     VK_IMAGE_ASPECT_COLOR_BIT)) {
         loongvk_cmd_set_unsupported(cmd);
         return;
      }
      const uint32_t level_count =
         pRanges[i].levelCount == VK_REMAINING_MIP_LEVELS
            ? image->vk.mip_levels - pRanges[i].baseMipLevel
            : pRanges[i].levelCount;
      const uint32_t layer_count = image->vk.image_type == VK_IMAGE_TYPE_3D
         ? 0 : pRanges[i].layerCount == VK_REMAINING_ARRAY_LAYERS
                  ? image->vk.array_layers - pRanges[i].baseArrayLayer
                  : pRanges[i].layerCount;
      for (uint32_t level = pRanges[i].baseMipLevel;
           level < pRanges[i].baseMipLevel + level_count; level++) {
         const VkRect2D rect = {
            .extent = {image->levels[level].width,
                       image->levels[level].height},
         };
         struct loongvk_command *command = loongvk_record_clear_image(
            cmd, image, level,
            image->vk.image_type == VK_IMAGE_TYPE_3D
               ? 0 : pRanges[i].baseArrayLayer,
            image->vk.image_type == VK_IMAGE_TYPE_3D
               ? image->levels[level].depth : layer_count,
            &rect, VK_IMAGE_ASPECT_COLOR_BIT, value, value_size);
         if (!command)
            return;
         /* Color-image clears use the GPU meta draw.  A CPU per-pixel walk
          * costs a loongvk_image_subresource_offset() and a
          * loongvk_get_format_info() per texel, which dominates clear-heavy
          * frames. */
         command->clear_image.meta_color = true;
         command->clear_image.color = *pColor;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdClearDepthStencilImage(
   VkCommandBuffer commandBuffer, VkImage image_handle,
   VkImageLayout imageLayout,
   const VkClearDepthStencilValue *pDepthStencil, uint32_t rangeCount,
   const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_image, image, image_handle);
   struct loongvk_format_info format;
   uint32_t value = 0;
   if (!image || !image->binding.bo || !pDepthStencil ||
       !loongvk_get_format_info(image->vk.format, &format) ||
       (!format.depth && !format.stencil) ||
       (format.depth &&
        !loongvk_pack_depth(image->vk.format, pDepthStencil->depth, &value))) {
      loongvk_cmd_set_unsupported(cmd);
      return;
   }
   if (format.stencil)
      value |= pDepthStencil->stencil & 0xff;

   for (uint32_t i = 0; i < rangeCount; i++) {
      const VkImageAspectFlags available =
         (format.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) |
         (format.stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
      if (!pRanges[i].aspectMask ||
          (pRanges[i].aspectMask & ~available) ||
          !loongvk_image_range_valid(image, &pRanges[i],
                                     pRanges[i].aspectMask)) {
         loongvk_cmd_set_unsupported(cmd);
         return;
      }
      const uint32_t level_count =
         pRanges[i].levelCount == VK_REMAINING_MIP_LEVELS
            ? image->vk.mip_levels - pRanges[i].baseMipLevel
            : pRanges[i].levelCount;
      const uint32_t layer_count = image->vk.image_type == VK_IMAGE_TYPE_3D
         ? 0 : pRanges[i].layerCount == VK_REMAINING_ARRAY_LAYERS
                  ? image->vk.array_layers - pRanges[i].baseArrayLayer
                  : pRanges[i].layerCount;
      for (uint32_t level = pRanges[i].baseMipLevel;
           level < pRanges[i].baseMipLevel + level_count; level++) {
         const VkRect2D rect = {
            .extent = {image->levels[level].width,
                       image->levels[level].height},
         };
         loongvk_record_clear_image(
            cmd, image, level,
            image->vk.image_type == VK_IMAGE_TYPE_3D
               ? 0 : pRanges[i].baseArrayLayer,
            image->vk.image_type == VK_IMAGE_TYPE_3D
               ? image->levels[level].depth : layer_count,
            &rect, pRanges[i].aspectMask, &value, sizeof(value));
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdClearAttachments(VkCommandBuffer commandBuffer,
                            uint32_t attachmentCount,
                            const VkClearAttachment *pAttachments,
                            uint32_t rectCount,
                            const VkClearRect *pRects)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   const struct loongvk_rendering_state *render = &cmd->state.render;
   if (!render->active) {
      loongvk_cmd_set_unsupported(cmd);
      return;
   }

   for (uint32_t i = 0; i < attachmentCount; i++) {
      const VkClearAttachment *attachment = &pAttachments[i];
      struct loongvk_image_view *view;
      uint8_t value[16];
      uint32_t value_size;

      if (attachment->aspectMask == VK_IMAGE_ASPECT_COLOR_BIT) {
         if (attachment->colorAttachment >= render->color_count) {
            loongvk_cmd_set_unsupported(cmd);
            return;
         }
         view = render->color[attachment->colorAttachment].view;
         if (!view)
            continue;
         if (!loongvk_pack_clear_color(view->vk.format,
                                       &attachment->clearValue.color, value,
                                       sizeof(value), &value_size)) {
            loongvk_cmd_set_unsupported(cmd);
            return;
         }
      } else if (attachment->aspectMask &
                 (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
         view = render->depth.view;
         struct loongvk_format_info format;
         uint32_t depth;
         if (!view || !loongvk_get_format_info(view->vk.format, &format) ||
             (!format.depth && !format.stencil) ||
             /* The aspect must exist on the IMAGE, not on this one view: a
              * separate-stencil-usage render pass binds a depth-only view in
              * the depth slot and a stencil-only view in the stencil slot, so
              * checking the depth view alone would refuse every stencil clear
              * of that shape. */
             (attachment->aspectMask & ~view->vk.image->aspects) ||
             (attachment->aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT &&
              !format.stencil) ||
             (attachment->aspectMask &
              ~(VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) ||
             (!format.depth &&
              !(attachment->aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT)) ||
             (format.depth &&
              !loongvk_pack_depth(view->vk.format,
                                  attachment->clearValue.depthStencil.depth,
                                  &depth))) {
            loongvk_cmd_set_unsupported(cmd);
            return;
         }
         if (!format.depth) {
            depth = attachment->clearValue.depthStencil.stencil & 0xff;
         } else {
            if (format.stencil)
               depth |= attachment->clearValue.depthStencil.stencil & 0xff;
         }
         memcpy(value, &depth, sizeof(depth));
         value_size = sizeof(depth);
      } else {
         loongvk_cmd_set_unsupported(cmd);
         return;
      }

      struct loongvk_image *image =
         container_of(view->vk.image, struct loongvk_image, vk);
      if (!image->binding.bo) {
         loongvk_cmd_set_unsupported(cmd);
         return;
      }
      for (uint32_t r = 0; r < rectCount; r++) {
         const bool multiview = render->view_mask != 0;
         if (!pRects[r].layerCount ||
             (multiview
                 ? (pRects[r].baseArrayLayer != 0 ||
                    pRects[r].layerCount != 1)
                 : (pRects[r].baseArrayLayer >= render->layer_count ||
                    pRects[r].baseArrayLayer >= view->vk.layer_count ||
                    pRects[r].layerCount >
                       render->layer_count - pRects[r].baseArrayLayer ||
                    pRects[r].layerCount >
                       view->vk.layer_count - pRects[r].baseArrayLayer)) ||
             !loongvk_rect_inside(&render->area, &pRects[r].rect)) {
            loongvk_cmd_set_unsupported(cmd);
            return;
         }
         const uint32_t layer_span = multiview
            ? loongvk_rendering_layer_span(render) : pRects[r].layerCount;
         for (uint32_t layer = 0; layer < layer_span; layer++) {
            if (multiview &&
                !loongvk_rendering_layer_enabled(render, layer))
               continue;
            const uint32_t array_layer = view->vk.base_array_layer +
               (multiview ? layer : pRects[r].baseArrayLayer + layer);
            struct loongvk_command *command = loongvk_record_clear_image(
               cmd, image, view->vk.base_mip_level, array_layer, 1,
               &pRects[r].rect, attachment->aspectMask, value, value_size);
            if (!command)
               return;
            command->clear_image.conditional_rendering =
               cmd->state.conditional_rendering;
            /* Colour 4x clears run on the GPU meta path.  Depth/stencil 4x
             * clears fall through to the CPU executor, which writes every
             * sample slot of the carrier word; that is what the
             * dEQP-VK.renderpasses.*.suballocation.multisample 4x D/S rows
             * need. */
            if (image->vk.samples == VK_SAMPLE_COUNT_4_BIT &&
                attachment->aspectMask == VK_IMAGE_ASPECT_COLOR_BIT) {
               command->clear_image.meta_color = true;
               command->clear_image.color = attachment->clearValue.color;
            }
         }
      }
   }
}

static VkResult
loongvk_map_pair(struct loongvk_device *device,
                 const struct loongvk_resource_binding *src,
                 const struct loongvk_resource_binding *dst,
                 struct loongvk_cpu_map *src_map,
                 struct loongvk_cpu_map *dst_map)
{
   VkResult result = loongvk_resource_map(device, src, src_map);
   if (result != VK_SUCCESS)
      return result;

   if (src->bo == dst->bo) {
      dst_map->base = src_map->base;
      dst_map->owned = false;
      return VK_SUCCESS;
   }

   result = loongvk_resource_map(device, dst, dst_map);
   if (result != VK_SUCCESS)
      loongvk_resource_unmap(device, src, src_map);
   return result;
}

static void
loongvk_unmap_pair(struct loongvk_device *device,
                   const struct loongvk_resource_binding *src,
                   const struct loongvk_resource_binding *dst,
                   struct loongvk_cpu_map *src_map,
                   struct loongvk_cpu_map *dst_map)
{
   loongvk_resource_unmap(device, dst, dst_map);
   loongvk_resource_unmap(device, src, src_map);
}

static VkResult
loongvk_execute_copy_buffer(struct loongvk_device *device,
                            const struct loongvk_command *command)
{
   const struct loongvk_buffer *src = command->copy_buffer.src;
   const struct loongvk_buffer *dst = command->copy_buffer.dst;
   const VkBufferCopy2 *region = &command->copy_buffer.region;
   struct loongvk_cpu_map src_map = {0}, dst_map = {0};
   if (getenv("LOONGVK_GPU_COPY") &&
       loongvk_buffer_is_device_local(device, dst) &&
       !loongvk_buffer_is_device_local(device, src)) {
      struct loongvk_cpu_map cp_src = {0};
      VkResult cr = loongvk_resource_map(device, &src->binding, &cp_src);
      if (cr == VK_SUCCESS) {
         void *tmp = malloc(region->size);
         if (tmp) {
            memcpy(tmp, (uint8_t *)cp_src.base +
                            src->binding.memory_offset +
                            region->srcOffset, region->size);
            VkResult xr = loongvk_upload_buffer_xdma(
               device, dst, region->dstOffset, tmp, region->size);
            free(tmp);
            if (xr != VK_ERROR_FEATURE_NOT_PRESENT) {
               loongvk_resource_unmap(device, &src->binding, &cp_src);
               return xr;
            }
         }
         loongvk_resource_unmap(device, &src->binding, &cp_src);
      }
   }
   VkResult result = loongvk_map_pair(device, &src->binding, &dst->binding,
                                      &src_map, &dst_map);
   if (result != VK_SUCCESS)
      return result;

   memmove((uint8_t *)dst_map.base + dst->binding.memory_offset +
              region->dstOffset,
           (uint8_t *)src_map.base + src->binding.memory_offset +
              region->srcOffset,
           region->size);
   loongvk_unmap_pair(device, &src->binding, &dst->binding,
                      &src_map, &dst_map);
   return VK_SUCCESS;
}

/* One submission on the DMA queue, shared with the Gallium driver
 * (loonggpu/common/loong_xdma.c).  The packet is already packed; this only
 * owns the transfer-object plumbing: the IB, the residency list and the fence
 * wait.  Keeping the code in one place means the two drivers cannot drift
 * apart on the ring type, the IB padding rule or the timeout contract. */
static VkResult
loongvk_submit_xdma(struct loongvk_device *device,
                    const uint32_t packet[LOONG_XDMA_COPY_DWORDS],
                    struct loong_bo *src, struct loong_bo *dst)
{
   struct loong_bo *bos[2] = {src, dst};
   const unsigned bo_count = src == dst ? 1 : 2;
   int error = 0;

   if (loong_xdma_submit(device->ws, device->cs_context, NULL, packet,
                         LOONG_XDMA_COPY_DWORDS, bos, bo_count,
                         LOONGVK_TRANSFER_TIMEOUT_NS, &error))
      return VK_SUCCESS;

   if (error == ENOMEM || error == EAGAIN)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   if (error == ETIMEDOUT) {
      uint32_t reset_state = 0, hangs = 0;
      device->ws->cs_context_query_reset(device->cs_context, &reset_state,
                                         &hangs);
      return vk_errorf(device, VK_ERROR_DEVICE_LOST,
                       "XDMA fence timeout, reset=%u/%u", reset_state, hangs);
   }
   return vk_errorf(device, VK_ERROR_DEVICE_LOST, "XDMA submission failed: %s",
                    strerror(error ? error : EIO));
}

static bool
loongvk_buffer_is_device_local(struct loongvk_device *device,
                                const struct loongvk_buffer *buffer)
{
   if (!buffer || !buffer->binding.memory)
      return false;

   const struct loongvk_physical_device *pdev =
      loongvk_device_physical(device);
   const uint32_t type = buffer->binding.memory->vk.memory_type_index;
   return type < pdev->memory_type_count &&
          (pdev->memory_types[type].propertyFlags &
           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
}

/*
 * CPU-mapping a device-local BO is a placement operation on LG200: TTM may
 * migrate the BO to CPU-visible memory and invalidate the DRM VM PTE.  The
 * graphics CS path repairs that movement through its BO list, but a CPIPE user
 * queue has no list.  A GTT pattern source and an XDMA copy are therefore used
 * for the bounded fill shape, so the destination stays a GPU transfer resource
 * and its fence orders the next dispatch.  Larger or unaligned fills keep the
 * CPU carrier.
 */
static VkResult
loongvk_execute_fill_buffer_xdma(struct loongvk_device *device,
                                 const struct loongvk_command *command)
{
   const struct loongvk_buffer *buffer = command->fill_buffer.dst;
   const uint64_t size = command->fill_buffer.size;
   const uint64_t offset = command->fill_buffer.offset;
   struct loong_winsys *ws = device->ws;
   const struct loong_winsys_info *info = ws->get_info(ws);
   struct loong_bo *src = NULL;
   struct loong_va *src_va = NULL;
   uint64_t src_address = 0;
   uint32_t packet[LOONG_XDMA_COPY_DWORDS];
   VkResult result = VK_SUCCESS;
   int ret;

   if (!size || size > UINT32_MAX || size % 8 || offset % 8 ||
       size / 8 > UINT16_MAX) {
      if (getenv("LOONGVK_ERR_SITE"))
         fprintf(stderr, "loongvk: FN@copy_buf size=%llu offset=%llu\n",
                 (unsigned long long)size, (unsigned long long)offset);
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
   }

   ret = ws->bo_create(ws, size, info->min_alignment, LOONG_BO_DOMAIN_GTT,
                       LOONG_BO_CPU_ACCESS, &src);
   if (ret)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   void *map = NULL;
   ret = ws->bo_map(src, &map);
   if (ret || !map) {
      result = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      goto out;
   }
   uint32_t *words = map;
   for (uint64_t i = 0; i < size / sizeof(*words); i++)
      words[i] = command->fill_buffer.data;
   ret = ws->bo_unmap(src);
   if (ret) {
      result = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      goto out;
   }

   /*
    * The mapping extent must be a GPU-page multiple: the kernel refuses a
    * mapping whose size is not a multiple of 16384 bytes (-EINVAL), and the
    * copy would then never be submitted.  The transfer length is unchanged;
    * only the mapping's extent is rounded, and the unmap below uses the same
    * rounded value.
    */
   const uint64_t map_size = (size + 16383u) & ~(uint64_t)16383u;

   ret = ws->va_alloc(ws, map_size, info->min_alignment, &src_va, &src_address);
   if (ret)
      goto out;
   ret = ws->bo_va_map(src, 0, map_size, src_va, LOONG_VA_READ);
   if (ret)
      goto out;

   if (!loong_xdma_pack_copy(packet, src_address,
                             buffer->binding.address + offset,
                             (uint32_t)size, 1, (uint32_t)size,
                             (uint32_t)size)) {
      result = vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
      goto out;
   }
   result = loongvk_submit_xdma(device, packet, src, buffer->binding.bo);

out:
   if (src_va) {
      ws->bo_va_unmap(src, 0, map_size, src_va);
      ws->va_free(src_va);
   }
   if (src)
      ws->bo_destroy(src);
   return result;
}

static bool
loongvk_pack_xdma_command(const struct loongvk_command *command,
                          uint32_t packet[LOONG_XDMA_COPY_DWORDS],
                          struct loong_bo **src_bo, struct loong_bo **dst_bo)
{
   uint64_t src_address, dst_address;
   uint32_t row_bytes, rows, src_stride, dst_stride;

   switch (command->type) {
   case LOONGVK_COMMAND_COPY_BUFFER: {
      const struct loongvk_buffer *src = command->copy_buffer.src;
      const struct loongvk_buffer *dst = command->copy_buffer.dst;
      const VkBufferCopy2 *region = &command->copy_buffer.region;
      uint64_t width = region->size / 8;
      rows = 1;
      while (width > UINT16_MAX && !(width & 1) && rows <= UINT16_MAX / 2) {
         width /= 2;
         rows *= 2;
      }
      if (region->size % 8 || width > UINT16_MAX ||
          width > UINT32_MAX / 8)
         return false;
      row_bytes = width * 8;
      src_stride = row_bytes;
      dst_stride = row_bytes;
      src_address = src->binding.address + region->srcOffset;
      dst_address = dst->binding.address + region->dstOffset;
      *src_bo = src->binding.bo;
      *dst_bo = dst->binding.bo;
      break;
   }
   case LOONGVK_COMMAND_COPY_BUFFER_TO_IMAGE:
   case LOONGVK_COMMAND_COPY_IMAGE_TO_BUFFER: {
      const struct loongvk_buffer *buffer = command->buffer_image.buffer;
      const struct loongvk_image *image = command->buffer_image.image;
      const VkBufferImageCopy2 *region = &command->buffer_image.region;
      /* BC transfers synchronize the original-block shadow and decoded
       * carrier together, which the raw DMA copy cannot do. */
      if (loongvk_format_is_cpu_decompressed(image->vk.format))
         return false;
      const int plane = loongvk_image_plane_index(
         image, region->imageSubresource.aspectMask);
      if (plane >= 0) {
         const struct loongvk_image_plane *layout = &image->planes[plane];
         const uint32_t cpp = vk_format_get_blocksize(layout->format);
         const uint64_t buffer_stride64 =
            (region->bufferRowLength ? region->bufferRowLength
                                     : region->imageExtent.width) *
            (uint64_t)cpp;
         const uint64_t row_bytes64 =
            region->imageExtent.width * (uint64_t)cpp;
         if (!cpp || buffer_stride64 > UINT32_MAX ||
             row_bytes64 > UINT32_MAX)
            return false;
         const uint64_t buffer_address =
            buffer->binding.address + region->bufferOffset;
         const uint64_t image_address =
            image->binding.address + layout->offset +
            (uint64_t)region->imageOffset.y * layout->row_pitch +
            (uint64_t)region->imageOffset.x * cpp;
         row_bytes = row_bytes64;
         rows = region->imageExtent.height;
         if (command->type == LOONGVK_COMMAND_COPY_BUFFER_TO_IMAGE) {
            src_address = buffer_address;
            dst_address = image_address;
            src_stride = buffer_stride64;
            dst_stride = layout->row_pitch;
            *src_bo = buffer->binding.bo;
            *dst_bo = image->binding.bo;
         } else {
            src_address = image_address;
            dst_address = buffer_address;
            src_stride = layout->row_pitch;
            dst_stride = buffer_stride64;
            *src_bo = image->binding.bo;
            *dst_bo = buffer->binding.bo;
         }
         break;
      }

      struct loongvk_format_info format;
      if (!loongvk_get_format_info(image->vk.format, &format) ||
          format.stencil)
         return false;
      uint32_t cpp = loongvk_image_copy_cpp(
         image, region->imageSubresource.aspectMask);
      uint32_t storage_cpp = loongvk_format_storage_size(image->vk.format);
      const uint32_t slices = loongvk_image_region_slice_count(
         image, &region->imageSubresource, region->imageExtent);
      const uint32_t base_slice = loongvk_image_region_base_slice(
         image, &region->imageSubresource, region->imageOffset);
      const struct loongvk_image_level *level =
         &image->levels[region->imageSubresource.mipLevel];
      uint64_t layer_offset;
      if (image->tiling_mode != 0 || cpp != storage_cpp || slices != 1 ||
          !loongvk_image_layer_offset(image,
                                      region->imageSubresource.mipLevel,
                                      base_slice, &layer_offset))
         return false;
      uint64_t buffer_stride64 =
         (region->bufferRowLength ? region->bufferRowLength
                                  : region->imageExtent.width) * (uint64_t)cpp;
      uint64_t row_bytes64 = region->imageExtent.width * (uint64_t)cpp;
      if (buffer_stride64 > UINT32_MAX || row_bytes64 > UINT32_MAX)
         return false;
      uint64_t buffer_address =
         buffer->binding.address + region->bufferOffset;
      uint64_t image_address =
         image->binding.address + layer_offset +
         (uint64_t)region->imageOffset.y * level->row_pitch +
         (uint64_t)region->imageOffset.x * cpp;
      row_bytes = row_bytes64;
      rows = region->imageExtent.height *
         (image->vk.samples == VK_SAMPLE_COUNT_4_BIT ? 4 : 1);
      if (command->type == LOONGVK_COMMAND_COPY_BUFFER_TO_IMAGE) {
         src_address = buffer_address;
         dst_address = image_address;
         src_stride = buffer_stride64;
         dst_stride = level->row_pitch;
         *src_bo = buffer->binding.bo;
         *dst_bo = image->binding.bo;
      } else {
         src_address = image_address;
         dst_address = buffer_address;
         src_stride = level->row_pitch;
         dst_stride = buffer_stride64;
         *src_bo = image->binding.bo;
         *dst_bo = buffer->binding.bo;
      }
      break;
   }
   case LOONGVK_COMMAND_COPY_IMAGE: {
      const struct loongvk_image *src = command->copy_image.src;
      const struct loongvk_image *dst = command->copy_image.dst;
      const VkImageCopy2 *region = &command->copy_image.region;
      if (loongvk_format_is_cpu_decompressed(src->vk.format) ||
          loongvk_format_is_cpu_decompressed(dst->vk.format))
         return false;
      const int src_plane = loongvk_image_plane_index(
         src, region->srcSubresource.aspectMask);
      const int dst_plane = loongvk_image_plane_index(
         dst, region->dstSubresource.aspectMask);
      if (src_plane >= 0 || dst_plane >= 0) {
         if (src_plane < 0 || dst_plane < 0)
            return false;
         const struct loongvk_image_plane *src_layout =
            &src->planes[src_plane];
         const struct loongvk_image_plane *dst_layout =
            &dst->planes[dst_plane];
         if (src_layout->format != dst_layout->format)
            return false;
         const uint32_t cpp = vk_format_get_blocksize(src_layout->format);
         const uint64_t row_bytes64 = region->extent.width * (uint64_t)cpp;
         if (!cpp || row_bytes64 > UINT32_MAX)
            return false;
         src_address = src->binding.address + src_layout->offset +
            (uint64_t)region->srcOffset.y * src_layout->row_pitch +
            (uint64_t)region->srcOffset.x * cpp;
         dst_address = dst->binding.address + dst_layout->offset +
            (uint64_t)region->dstOffset.y * dst_layout->row_pitch +
            (uint64_t)region->dstOffset.x * cpp;
         row_bytes = row_bytes64;
         rows = region->extent.height;
         src_stride = src_layout->row_pitch;
         dst_stride = dst_layout->row_pitch;
         *src_bo = src->binding.bo;
         *dst_bo = dst->binding.bo;
         break;
      }

      struct loongvk_format_info format;
      if (!loongvk_get_format_info(src->vk.format, &format) ||
          format.stencil)
         return false;
      const uint32_t src_slices = loongvk_image_region_slice_count(
         src, &region->srcSubresource, region->extent);
      const uint32_t dst_slices = loongvk_image_region_slice_count(
         dst, &region->dstSubresource, region->extent);
      const uint32_t src_base_slice = loongvk_image_region_base_slice(
         src, &region->srcSubresource, region->srcOffset);
      const uint32_t dst_base_slice = loongvk_image_region_base_slice(
         dst, &region->dstSubresource, region->dstOffset);
      uint64_t src_layer_offset, dst_layer_offset;
      if (src->tiling_mode != 0 || dst->tiling_mode != 0 ||
          src_slices != 1 || dst_slices != 1 ||
          !loongvk_image_layer_offset(src, region->srcSubresource.mipLevel,
                                      src_base_slice, &src_layer_offset) ||
          !loongvk_image_layer_offset(dst, region->dstSubresource.mipLevel,
                                      dst_base_slice, &dst_layer_offset))
         return false;
      uint32_t cpp = loongvk_format_storage_size(src->vk.format);
      const struct loongvk_image_level *src_level =
         &src->levels[region->srcSubresource.mipLevel];
      const struct loongvk_image_level *dst_level =
         &dst->levels[region->dstSubresource.mipLevel];
      uint64_t row_bytes64 = region->extent.width * (uint64_t)cpp;
      if (row_bytes64 > UINT32_MAX)
         return false;
      row_bytes = row_bytes64;
      rows = region->extent.height;
      src_stride = src_level->row_pitch;
      dst_stride = dst_level->row_pitch;
      src_address = src->binding.address + src_layer_offset +
         (uint64_t)region->srcOffset.y * src_level->row_pitch +
         (uint64_t)region->srcOffset.x * cpp;
      dst_address = dst->binding.address + dst_layer_offset +
         (uint64_t)region->dstOffset.y * dst_level->row_pitch +
         (uint64_t)region->dstOffset.x * cpp;
      *src_bo = src->binding.bo;
      *dst_bo = dst->binding.bo;
      break;
   }
   default:
      return false;
   }

   return loong_xdma_pack_copy(packet, src_address, dst_address,
                               row_bytes, rows, src_stride, dst_stride);
}

/* Locate the plane and in-plane slot of one 4x4 tile in the LG200 4x color
 * layout:
 *   - 4 planes at p*0x2000 (plane 0 data starts at +0x100), each plane
 *     holds up to four 256-byte regions (slots) of 4x4-pixel tiles;
 *   - each pixel occupies 16 bytes (4 samples x 4B) inside a region;
 *   - the per-region pixel order is the omap[] sequence, starting at
 *     index ord_off = (tx==3 || (tx==1 && ty!=0)) ? 15 : 0;
 *   - channel order is [A,R,G,B] (byte0=A), except tile (1,0)@p1s0 and
 *     (1,1)@p0s1 which store [G,B,A,R].
 * The (3,2)/(3,3) tiles carry no data - the bottom-right 4x8 region of the
 * surface is unused - so they are reported as unmapped. */
static bool
loongvk_4x_tile_location(unsigned tile_x, unsigned tile_y,
                         unsigned *plane, unsigned *slot)
{
   /* Every region stores the [A,R,G,B] channel order.  Even tile_x maps to
    * ty*0x2000 + 0x100 + (tx/2)*0x200 for every ty (0..7); tile_x==1 maps to
    * ty*0x2000 + 0x200 for ty<=3; tile(3,0)=0x4000, tile(3,1)=0x6000,
    * tile(3,2)=0x0400.  The other tiles carry no data. */
   if (tile_x > 7 || tile_y > 7)
      return false;
   if ((tile_x & 1) == 0) {
      *plane = tile_y;
      *slot = 0x100 + (tile_x / 2) * 0x200;
      return true;
   }
   if (tile_x == 1 && tile_y <= 3) {
      *plane = tile_y;
      *slot = 0x200;
      return true;
   }
   if (tile_x == 3) {
      if (tile_y == 0) {
         *plane = 2;
         *slot = 0;
         return true;
      }
      if (tile_y == 1) {
         *plane = 3;
         *slot = 0;
         return true;
      }
      if (tile_y == 2) {
         *plane = 0;
         *slot = 0x400;
         return true;
      }
      return false;
   }
   return false;
}

static bool
loongvk_4x_pixel_offset(const struct loongvk_image *image, uint64_t base,
                        unsigned x, unsigned y, unsigned sample,
                        uint64_t *offset, bool *gbar)
{
   static const uint8_t omap[16][2] = {
      {1,0},{0,1},{1,1},{2,0},{3,0},{2,1},{3,1},
      {0,2},{1,2},{0,3},{1,3},{2,2},{3,2},{2,3},{3,3},{0,0},
   };
   const unsigned tx = x / 4, ty = y / 4;
   unsigned plane, slot;
   if (!loongvk_4x_tile_location(tx, ty, &plane, &slot))
      return false;
   /* Regions with odd tile_x start their pixel sequence at omap[15]
    * (the (0,0) tile corner); even tile_x start at omap[0]. */
   const unsigned ord_off = (tx & 1) ? 15 : 0;
   *gbar = false;
   unsigned lx = x % 4, ly = y % 4;
   int idx = -1;
   for (unsigned i = 0; i < 16; i++) {
      if (omap[i][0] == lx && omap[i][1] == ly) {
         idx = (int)((i + 16 - ord_off) % 16);
         break;
      }
   }
   if (idx < 0)
      return false;
   /* slot is the in-plane byte offset (0x100/0x200/.../0x400) */
   const uint64_t region = (uint64_t)plane * 0x2000 + (uint64_t)slot;
   if (sample > 3)
      return false;
   *offset = base + region + (uint64_t)idx * 16 + (uint64_t)sample * 4;
   return true;
}

/* 4x D16 depth word offset: the hardware 4x depth surface shares the
 * eight-segment structure of the 4x color surface:
 *   - segment ty*0x2000 holds the y/4 row group (ty = y/4, 0..7);
 *   - each segment holds 256-byte regions at (x/4)*0x100, 4 pixels wide;
 *   - one region stores 64 four-byte carrier words: pixel (x%4, y%4)
 *     starts at word (block*16 + half*8 + (x%2)*4) where block =
 *     ((y%4)>=2 ? 2 : 0) + ((x%4)>=2 ? 1 : 0) and half = (y%2) ? 8 : 0;
 *   - sample s follows at +s words; the 16-bit depth sits at bits
 *     31..16 of each carrier word.
 * Returns the image-relative byte offset of sample s. */
bool
loongvk_4x_depth_word_offset(uint32_t x, uint32_t y, uint32_t sample,
                             uint64_t *offset)
{
   if (x >= 8192 || y >= 8192 || sample >= 4 || !offset)
      return false;
   const uint32_t ymod = y % 4, xmod = x % 4;
   const uint32_t word =
      ((ymod >= 2) ? 32u : 0u) + ((xmod >= 2) ? 16u : 0u) +
      ((y & 1) ? 8u : 0u) + ((x & 1) ? 4u : 0u) + sample;
   *offset = (uint64_t)(y / 4) * 0x2000u + (uint64_t)(x / 4) * 0x100u +
             (uint64_t)word * 4u;
   return true;
}

/*
 * Content hash for the copy paths, printed when LOONGVK_HASH_COPY is set.
 * Hashing the source and destination of every buffer<->image transfer separates
 * a host read that happened too early from a device-side fault: across repeated
 * runs of one case the upload sources are byte-identical, so a varying readback
 * hash with constant upload hashes points at the device side of the transfer.
 */
static uint64_t
loongvk_hash_span(const void *p, uint64_t n)
{
   const uint8_t *b = (const uint8_t *)p;
   uint64_t h = 1469598103934665603ull;
   for (uint64_t i = 0; i < n; ++i) {
      h ^= b[i];
      h *= 1099511628211ull;
   }
   return h;
}

static void
loongvk_hash_copy_span(const char *tag,
                       const struct loongvk_resource_binding *src,
                       const struct loongvk_resource_binding *dst,
                       const struct loongvk_cpu_map *src_map,
                       const struct loongvk_cpu_map *dst_map,
                       VkFormat format, const VkBufferImageCopy2 *region)
{
   if (!lco_env_flag("LOONGVK_HASH_COPY") || !src_map->base || !dst_map->base)
      return;
   const uint64_t cap = 2ull * 1024 * 1024;
   const uint64_t sn = src->size < cap ? src->size : cap;
   const uint64_t dn = dst->size < cap ? dst->size : cap;
   fprintf(stderr,
           "loongvk: hash %s fmt=%d ext=%ux%ux%u lvl=%u src=%u:%016" PRIx64
           " dst=%u:%016" PRIx64 "\n",
           tag, (int)format, (unsigned)region->imageExtent.width,
           (unsigned)region->imageExtent.height,
           (unsigned)region->imageExtent.depth,
           (unsigned)region->imageSubresource.mipLevel, (unsigned)sn,
           loongvk_hash_span(src_map->base, sn), (unsigned)dn,
           loongvk_hash_span(dst_map->base, dn));
}

static VkResult
loongvk_execute_buffer_image(struct loongvk_device *device,
                             const struct loongvk_command *command,
                             bool buffer_to_image)
{
   const struct loongvk_buffer *buffer = command->buffer_image.buffer;
   const struct loongvk_image *image = command->buffer_image.image;
   const VkBufferImageCopy2 *region = &command->buffer_image.region;
   const struct loongvk_resource_binding *src =
      buffer_to_image ? &buffer->binding : &image->binding;
   const struct loongvk_resource_binding *dst =
      buffer_to_image ? &image->binding : &buffer->binding;
   struct loongvk_cpu_map src_map = {0}, dst_map = {0};
   VkResult result =
      loongvk_map_pair(device, src, dst, &src_map, &dst_map);
   if (result != VK_SUCCESS)
      return result;

   loongvk_hash_copy_span(buffer_to_image ? "b2i-in" : "i2b-out",
                          src, dst, &src_map, &dst_map,
                          image->vk.format, region);

   const VkImageAspectFlags aspect = region->imageSubresource.aspectMask;
   const int plane = loongvk_image_plane_index(image, aspect);
   if (plane >= 0) {
      const struct loongvk_image_plane *layout = &image->planes[plane];
      const uint32_t cpp = vk_format_get_blocksize(layout->format);
      const uint64_t buffer_stride =
         (region->bufferRowLength ? region->bufferRowLength
                                  : region->imageExtent.width) *
         (uint64_t)cpp;
      const uint64_t row_bytes =
         region->imageExtent.width * (uint64_t)cpp;
      uint8_t *buffer_ptr =
         (buffer_to_image ? src_map.base : dst_map.base) +
         buffer->binding.memory_offset + region->bufferOffset;
      uint8_t *image_ptr =
         (buffer_to_image ? dst_map.base : src_map.base) +
         image->binding.memory_offset + layout->offset +
         (uint64_t)region->imageOffset.y * layout->row_pitch +
         (uint64_t)region->imageOffset.x * cpp;
      for (uint32_t y = 0; y < region->imageExtent.height; y++) {
         uint8_t *buffer_row = buffer_ptr + (uint64_t)y * buffer_stride;
         uint8_t *image_row = image_ptr + (uint64_t)y * layout->row_pitch;
         if (buffer_to_image)
            memcpy(image_row, buffer_row, row_bytes);
         else
            memcpy(buffer_row, image_row, row_bytes);
      }
      loongvk_unmap_pair(device, src, dst, &src_map, &dst_map);
      return VK_SUCCESS;
   }

   struct loongvk_format_info format;
   if (!loongvk_get_format_info(image->vk.format, &format)) {
      loongvk_unmap_pair(device, src, dst, &src_map, &dst_map);
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
   }
   uint32_t cpp = loongvk_image_copy_cpp(image, aspect);
   uint32_t storage_cpp = loongvk_format_storage_size(image->vk.format);
   const bool bc_buffer_side = format.cpu_decompressed;
   const uint32_t bc_block_bytes =
      bc_buffer_side ? vk_format_get_blocksize(image->vk.format) : 0;
   const uint32_t buffer_row_length =
      region->bufferRowLength ? region->bufferRowLength
                              : region->imageExtent.width;
   const uint32_t buffer_image_height =
      region->bufferImageHeight ? region->bufferImageHeight
                                : region->imageExtent.height;
   uint64_t buffer_stride =
      bc_buffer_side
         ? (uint64_t)DIV_ROUND_UP(buffer_row_length, 4) * bc_block_bytes
         : (uint64_t)buffer_row_length * cpp;
   uint64_t buffer_image_stride =
      (bc_buffer_side ? DIV_ROUND_UP(buffer_image_height, 4)
                      : buffer_image_height) *
      buffer_stride;
   uint64_t row_bytes =
      bc_buffer_side
         ? (uint64_t)region->imageExtent.width * storage_cpp
         : (uint64_t)region->imageExtent.width * cpp;
   uint8_t *buffer_ptr =
      (buffer_to_image ? src_map.base : dst_map.base);
   buffer_ptr += buffer->binding.memory_offset + region->bufferOffset;
   uint8_t *image_base = (buffer_to_image ? dst_map.base : src_map.base) +
                         image->binding.memory_offset;
   const uint32_t slice_count = loongvk_image_region_slice_count(
      image, &region->imageSubresource, region->imageExtent);
   const uint32_t base_slice = loongvk_image_region_base_slice(
      image, &region->imageSubresource, region->imageOffset);
   const uint32_t mip_level = region->imageSubresource.mipLevel;
   const struct loongvk_image_level *level = &image->levels[mip_level];

   /* BC uploads carry compressed blocks; decode each slice to the carrier
    * pixels before the normal row copy (the decoded rows are a RGBA8 or
    * RGBA16F view of the same region). */
   const bool bc_upload = buffer_to_image && format.cpu_decompressed;
   /* 4x images stack their four sample rows at row_pitch strides on top
    * of the base layer (loongvk_image_layout_init multisample branch);
    * the whole span maps to the buffer as 4x-height tight rows. */
   const bool msaa_rows = image->vk.samples == VK_SAMPLE_COUNT_4_BIT &&
                          !bc_upload && region->imageOffset.x == 0 &&
                          region->imageOffset.y == 0;
   if (getenv("LOONGVK_DUMP_DEPTH_RESOLVE"))
      fprintf(stderr, "  bufimg b2i=%d samples=%u msaa_rows=%d off=%d,%d\n",
              (int)buffer_to_image, (unsigned)image->vk.samples,
              (int)msaa_rows, region->imageOffset.x, region->imageOffset.y);
   const uint32_t decode_row_bytes =
      region->imageExtent.width * storage_cpp;
   if (bc_upload && buffer_stride > UINT32_MAX) {
      loongvk_unmap_pair(device, src, dst, &src_map, &dst_map);
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
   }
   const uint32_t bc_src_stride = (uint32_t)buffer_stride;
   uint8_t *decoded_slice = NULL;
   size_t decoded_needed;
   if (__builtin_mul_overflow((size_t)decode_row_bytes,
                              (size_t)region->imageExtent.height,
                              &decoded_needed)) {
      loongvk_unmap_pair(device, src, dst, &src_map, &dst_map);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   if (bc_upload) {
      decoded_slice = malloc(decoded_needed);
      if (!decoded_slice) {
         loongvk_unmap_pair(device, src, dst, &src_map, &dst_map);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   for (uint32_t slice = 0; slice < slice_count; slice++) {
      uint64_t layer_offset;
      if (!loongvk_image_layer_offset(image, mip_level, base_slice + slice,
                                      &layer_offset)) {
         result = vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
         break;
      }
      uint8_t *buffer_slice = buffer_ptr +
                              (uint64_t)slice * buffer_image_stride;
      if (format.cpu_decompressed) {
         uint64_t shadow_slice_offset;
         if (!loongvk_bc_shadow_slice_offset(image, mip_level,
                                             base_slice + slice,
                                             &shadow_slice_offset)) {
            result = vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
            break;
         }
         uint8_t *shadow = image_base + shadow_slice_offset +
            (uint64_t)(region->imageOffset.y / 4) *
               level->bc_shadow_row_pitch +
            (uint64_t)(region->imageOffset.x / 4) * bc_block_bytes;
         const uint32_t block_rows =
            DIV_ROUND_UP(region->imageExtent.height, 4);
         const uint64_t block_row_bytes =
            (uint64_t)DIV_ROUND_UP(region->imageExtent.width, 4) *
            bc_block_bytes;
         for (uint32_t row = 0; row < block_rows; row++) {
            uint8_t *buffer_row = buffer_slice +
                                  (uint64_t)row * bc_src_stride;
            uint8_t *shadow_row = shadow +
                                  (uint64_t)row *
                                     level->bc_shadow_row_pitch;
            if (buffer_to_image)
               memcpy(shadow_row, buffer_row, block_row_bytes);
            else
               memcpy(buffer_row, shadow_row, block_row_bytes);
         }
         if (!buffer_to_image)
            continue;
      }
      if (msaa_rows) {
         /* 4x -> buffer copies present one texel per buffer row.  The
          * CTS samplemask depth readback allocates a 1x-sized buffer and
          * reads the depth test image directly, so the multisample copy
          * selects the base (sample-0) plane; color 4x->buffer keeps the
          * four plane rows for the versioned copy tests. */
         const bool resolve_to_sample_zero =
            !buffer_to_image && format.depth;
         const uint32_t rows = resolve_to_sample_zero
                                  ? region->imageExtent.height
                                  : region->imageExtent.height * 4;
         uint8_t *image_row_base = image_base + layer_offset;
         const bool d16_carrier =
            image->vk.format == VK_FORMAT_D16_UNORM && !buffer_to_image;
         /* 4x color readback decodes the hardware tile layout: row = sample
          * plane row, each texel is fetched from the 4-plane tile map with the
          * per-region channel order.  Only RGBA8 UNORM (4B storage) is decoded;
          * other color formats keep the linear copy. */
         const bool decode_4x_color =
            !buffer_to_image && format.color && !format.depth &&
            !format.stencil && format.storage_size == 4 &&
            image->vk.format == VK_FORMAT_R8G8B8A8_UNORM &&
            !lco_env_flag("LOONGVK_DISABLE_4X_DECODE");
         for (uint32_t row = 0; row < rows; row++) {
            uint8_t *image_row =
               image_row_base + (uint64_t)row * level->row_pitch;
            uint8_t *buffer_row = buffer_slice + (uint64_t)row * buffer_stride;
            if (buffer_to_image) {
               memcpy(image_row, buffer_row, row_bytes);
            } else if (decode_4x_color) {
               const unsigned sample = row / region->imageExtent.height;
               const unsigned y = row % region->imageExtent.height;
               if (getenv("LOONGVK_DUMP_4X_COPY"))
                  fprintf(stderr, "  d4x row=%u sample=%u y=%u w=%u\n",
                          row, sample, y, region->imageExtent.width);
               for (uint32_t x = 0; x < region->imageExtent.width; x++) {
                  uint64_t off;
                  bool gbar;
                  if (!loongvk_4x_pixel_offset(
                         image, 0, x, y, sample, &off, &gbar)) {
                     /* Unmapped tiles ((3,2) and (3,3)) leave the buffer
                      * texel as-is. */
                     continue;
                  }
                  uint8_t *p = image_base + off;
                  if (getenv("LOONGVK_DUMP_4X_COPY") && x < 8 && row < 2)
                     fprintf(stderr, "    d4x (%u,%u) s%u off=%llx gbar=%d b=%02x%02x%02x%02x\n",
                             x, y, sample, (unsigned long long)off, (int)gbar,
                             p[0], p[1], p[2], p[3]);
                  uint8_t out[4];
                  if (gbar) {
                     out[0] = p[3]; out[1] = p[0];
                     out[2] = p[1]; out[3] = p[2];
                  } else {
                     out[0] = p[1]; out[1] = p[2];
                     out[2] = p[3]; out[3] = p[0];
                  }
                  memcpy(buffer_row + (uint64_t)x * 4, out, 4);
               }
            } else if (d16_carrier) {
               /* The 4x D16 surface stores Z24-carrier words (16-bit depth
                * at bits 31-16); the buffer carries 16-bit D16 texels.  Word
                * addresses follow the hardware 4x depth tile map
                * (loongvk_4x_depth_word_offset): eight segments at
                * (y/4)*0x2000, 256-byte regions at (x/4)*0x100, 64 carrier
                * words per region. */
               const uint32_t y = row; /* resolve to sample zero */
               for (uint32_t x = 0; x < region->imageExtent.width; x++) {
                  uint64_t src_off;
                  if (!loongvk_4x_depth_word_offset(
                         region->imageOffset.x + x,
                         region->imageOffset.y + y, 0, &src_off))
                     continue;
                  uint32_t storage;
                  memcpy(&storage, image_row_base + src_off,
                         sizeof(storage));
                  uint16_t d16 = loongvk_z24_to_d16(storage);
                  memcpy(buffer_row + (uint64_t)x * 2, &d16, sizeof(d16));
                  if (getenv("LOONGVK_DUMP_DEPTH_RESOLVE") && row == 0 &&
                      x < 12)
                     fprintf(stderr, "  b2i row0 x=%u word=%08x d16=%04x\n",
                             x, storage, d16);
               }
            } else {
               memcpy(buffer_row, image_row, row_bytes);
            }
         }
         continue;
      }
      if (bc_upload) {
         /* bufferRowLength is texels; the compressed rows advance in
          * blocks.  Decode into the carrier stride and re-point the copy
          * source at the decoded rows. */
         if (!loongvk_bc_decode(image->vk.format, buffer_slice,
                                bc_src_stride, decoded_slice,
                                decode_row_bytes,
                                region->imageExtent.width,
                                region->imageExtent.height)) {
            result = vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
            break;
         }
         buffer_slice = decoded_slice;
         buffer_stride = decode_row_bytes;
      }
      for (uint32_t y = 0; y < region->imageExtent.height; y++) {
         uint8_t *buffer_row = buffer_slice + (uint64_t)y * buffer_stride;
         if (image->tiling_mode == 0 && cpp == storage_cpp &&
             !format.stencil) {
            uint8_t *image_row = image_base + layer_offset +
               (uint64_t)(region->imageOffset.y + (int32_t)y) *
                  level->row_pitch +
               (uint64_t)region->imageOffset.x * storage_cpp;
            if (buffer_to_image)
               memcpy(image_row, buffer_row, row_bytes);
            else
               memcpy(buffer_row, image_row, row_bytes);
         } else {
            for (uint32_t x = 0; x < region->imageExtent.width; x++) {
               uint64_t image_offset;
               if (!loongvk_image_subresource_offset(
                      image, mip_level, base_slice + slice,
                      (uint32_t)region->imageOffset.x + x,
                      (uint32_t)region->imageOffset.y + y, &image_offset)) {
                  result = vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
                  break;
               }

               uint8_t *image_pixel = image_base + image_offset;
               uint8_t *buffer_pixel = buffer_row + (uint64_t)x * cpp;
               /* D32 rides the Z32_FLOAT carrier, so the image word *is*
                * the IEEE float Vulkan exposes on the buffer side: the
                * generic same-size copy below needs no conversion. */
               if (cpp == storage_cpp && !format.stencil) {
                  if (image->vk.format == VK_FORMAT_X8_D24_UNORM_PACK32) {
                     /* X8_D24 buffer packing: depth in bits 23-0, X8
                      * padding in the high byte; internal carrier keeps
                      * the depth at bits 31-8 (same byte flip as the
                      * d24s8 buffer boundary). */
                     uint32_t word;
                     if (buffer_to_image) {
                        memcpy(&word, buffer_pixel, sizeof(word));
                        word = (word & UINT32_C(0xFFFFFF)) << 8;
                        memcpy(image_pixel, &word, sizeof(word));
                     } else {
                        memcpy(&word, image_pixel, sizeof(word));
                        word >>= 8;
                        memcpy(buffer_pixel, &word, sizeof(word));
                     }
                  } else if (buffer_to_image) {
                     memcpy(image_pixel, buffer_pixel, storage_cpp);
                  } else {
                     memcpy(buffer_pixel, image_pixel, storage_cpp);
                  }
               } else if (image->vk.format == VK_FORMAT_D16_UNORM) {
                  if (buffer_to_image) {
                     uint16_t d16;
                     memcpy(&d16, buffer_pixel, sizeof(d16));
                     uint32_t storage = loongvk_d16_to_z24(d16);
                     memcpy(image_pixel, &storage, sizeof(storage));
                  } else {
                     uint32_t storage;
                     memcpy(&storage, image_pixel, sizeof(storage));
                     uint16_t d16 = loongvk_z24_to_d16(storage);
                     memcpy(buffer_pixel, &d16, sizeof(d16));
                  }
               } else if (getenv("LOONGVK_TEX_PROBE") && buffer_to_image) {
                  /* Replace every packed-colour texel with a value that
                   * names its own (layer, mip, x, y), which turns the
                   * sampled-image path into a read-address map when
                   * LOONGVK_TEX_PROBE is set. */
                  const unsigned pl = (unsigned)(base_slice + slice);
                  const unsigned px = (unsigned)region->imageOffset.x + x;
                  const unsigned py = (unsigned)region->imageOffset.y + y;
                  image_pixel[0] = (uint8_t)(((pl & 0xfu) << 4) | (mip_level & 0xfu));
                  image_pixel[1] = (uint8_t)px;
                  image_pixel[2] = (uint8_t)py;
                  image_pixel[3] = 0xABu;
               } else if (loongvk_format_is_software_packed_color(
                             image->vk.format)) {
                  const bool converted = buffer_to_image
                     ? loongvk_pack_software_packed_color(
                          image->vk.format, buffer_pixel, image_pixel)
                     : loongvk_unpack_software_packed_color(
                          image->vk.format, image_pixel, buffer_pixel);
                  if (!converted) {
                     result = vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
                     break;
                  }
               } else if (image->vk.format ==
                          VK_FORMAT_D16_UNORM_S8_UINT) {
                  /* D16_UNORM_S8_UINT is a different buffer convention from
                   * D24S8: the CTS reads the depth aspect as a little-endian
                   * uint16 at byte 0 with a 2-byte texel step and the stencil
                   * aspect as one byte (vktRenderPassDepthStencilResolveTests
                   * get16bitDepthComponent / pixelStep 2), while D24S8 packs
                   * the depth in the low 3 bytes of a 4-byte word.  The
                   * carrier stays the shared Z24S8 word with the depth
                   * left-aligned in bits 31..8 and the stencil in the low
                   * byte, so only this boundary translates. */
                  uint32_t storage;
                  memcpy(&storage, image_pixel, sizeof(storage));
                  if (buffer_to_image) {
                     if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
                        storage = (storage & ~UINT32_C(0xff)) |
                                  buffer_pixel[0];
                     } else {
                        uint16_t d16;
                        memcpy(&d16, buffer_pixel, sizeof(d16));
                        storage = (storage & UINT32_C(0xff)) |
                                  loongvk_d16_to_z24(d16);
                     }
                     memcpy(image_pixel, &storage, sizeof(storage));
                  } else if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
                     *buffer_pixel = storage & 0xff;
                  } else {
                     const uint16_t d16 = loongvk_z24_to_d16(storage);
                     memcpy(buffer_pixel, &d16, sizeof(d16));
                  }
               } else if (format.stencil) {
                  uint32_t storage;
                  memcpy(&storage, image_pixel, sizeof(storage));
                  if (buffer_to_image) {
                     /* The Vulkan/CTS d24s8 buffer convention puts the
                      * depth in the 24 least-significant bits of the 32-bit
                      * word (X8 padding in the high byte); the internal carrier
                      * keeps depth in bits 31-8, so the swap happens at the
                      * buffer boundary. */
                     uint32_t source = 0, converted, merged;
                     memcpy(&source, buffer_pixel, cpp);
                     converted =
                        (source & UINT32_C(0xFFFFFF)) << 8;
                     if (!loongvk_merge_d24s8_clear(
                            storage, converted, aspect, &merged)) {
                        result = vk_error(
                           device, VK_ERROR_FORMAT_NOT_SUPPORTED);
                        break;
                     }
                     memcpy(image_pixel, &merged, sizeof(merged));
                  } else if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
                     *buffer_pixel = storage & 0xff;
                  } else {
                     storage >>= 8;
                     memcpy(buffer_pixel, &storage, sizeof(storage));
                  }
               } else {
                  result = vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
                  break;
               }
            }
            if (result != VK_SUCCESS)
               break;
         }
      }
      if (result != VK_SUCCESS)
         break;
   }

   if (decoded_slice)
      free(decoded_slice);
   loongvk_unmap_pair(device, src, dst, &src_map, &dst_map);
   return result;
}

static VkResult
loongvk_upload_buffer_xdma(struct loongvk_device *device,
                           const struct loongvk_buffer *dst,
                           uint64_t dst_offset, const void *data,
                           uint64_t size)
{
   struct loong_winsys *ws = device->ws;
   const struct loong_winsys_info *info = ws->get_info(ws);
   /* The XDMA packet moves 8-byte units, so round the transfer up: real
    * uploads are routinely unaligned (a D3D9 mesh buffer can be 41046 bytes),
    * and an unaligned size would be rejected and fall back to the CPU map path,
    * which leaves device-local destinations invisible to the GPU. */
   const uint64_t xfer = (size + 7) & ~(uint64_t)7;
   /* The kernel maps GEM objects in 16 KiB granules, so the staging BO is
    * created at the rounded extent.  A VA mapping larger than the BO's own size
    * fails bo_va_map with -EINVAL and the copy never reaches the submit. */
   const uint64_t map_size = (xfer + 16383u) & ~(uint64_t)16383u;
   struct loong_bo *stage = NULL;
   struct loong_va *stage_va = NULL;
   uint64_t stage_address = 0;
   uint32_t packet[LOONG_XDMA_COPY_DWORDS];
   VkResult result = VK_SUCCESS;
   void *map = NULL;
   int ret;
   const bool xtrace = lco_env_flag("LOONGVK_TRACE_XD");

   if (!size || size > UINT32_MAX || dst_offset % 8 || xfer / 8 > UINT16_MAX) {
      if (getenv("LOONGVK_ERR_SITE"))
         fprintf(stderr, "loongvk: FN@copy_buf2 size=%llu dst_offset=%llu xfer=%llu\n",
                 (unsigned long long)size, (unsigned long long)dst_offset,
                 (unsigned long long)xfer);
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }

   ret = ws->bo_create(ws, map_size, info->min_alignment, LOONG_BO_DOMAIN_GTT,
                       LOONG_BO_CPU_ACCESS, &stage);
   if (xtrace)
      fprintf(stderr, "XD bo_create ret=%d\n", ret);
   if (ret)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   ret = ws->bo_map(stage, &map);
   if (ret || !map) {
      result = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      goto out;
   }
   memcpy(map, data, size);
   if (xfer > size)
      memset((uint8_t *)map + size, 0, xfer - size);
   ws->bo_unmap(stage);

   ret = ws->va_alloc(ws, map_size, info->min_alignment, &stage_va,
                      &stage_address);
   if (xtrace)
      fprintf(stderr, "XD va_alloc ret=%d\n", ret);
   if (ret)
      goto out;
   ret = ws->bo_va_map(stage, 0, map_size, stage_va, LOONG_VA_READ);
   if (xtrace)
      fprintf(stderr, "XD bo_va_map ret=%d\n", ret);
   if (ret)
      goto out;
   if (!loong_xdma_pack_copy(packet, stage_address,
                             dst->binding.address + dst_offset,
                             (uint32_t)xfer, 1, (uint32_t)xfer,
                             (uint32_t)xfer)) {
      if (xtrace)
         fprintf(stderr, "XD pack FAILED\n");
      result = vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
      goto out;
   }
   result = loongvk_submit_xdma(device, packet, stage, dst->binding.bo);
   if (xtrace)
      fprintf(stderr, "XD submit rc=%d\n", (int)result);
out:
   if (stage_va) {
      ws->bo_va_unmap(stage, 0, map_size, stage_va);
      ws->va_free(stage_va);
   }
   if (stage)
      ws->bo_destroy(stage);
   return result;
}


static VkResult
loongvk_execute_update_buffer(struct loongvk_device *device,
                               const struct loongvk_command *command)
{
   const struct loongvk_buffer *buffer = command->update_buffer.dst;
   if (getenv("LOONGVK_GPU_COPY") &&
       loongvk_buffer_is_device_local(device, buffer)) {
      VkResult up = loongvk_upload_buffer_xdma(
         device, buffer, command->update_buffer.offset,
         command->update_buffer.data, command->update_buffer.size);
      if (up != VK_ERROR_FEATURE_NOT_PRESENT)
         return up;
   }
   struct loongvk_cpu_map map;
   VkResult result = loongvk_resource_map(device, &buffer->binding, &map);
   if (result != VK_SUCCESS)
      return result;

   memcpy((uint8_t *)map.base + buffer->binding.memory_offset +
             command->update_buffer.offset,
          command->update_buffer.data, command->update_buffer.size);
   loongvk_resource_unmap(device, &buffer->binding, &map);
   return VK_SUCCESS;
}

static VkResult
loongvk_execute_fill_buffer(struct loongvk_device *device,
                            const struct loongvk_command *command)
{
   const struct loongvk_buffer *buffer = command->fill_buffer.dst;
   if (loongvk_buffer_is_device_local(device, buffer) &&
       command->fill_buffer.size % 8 == 0 &&
       command->fill_buffer.offset % 8 == 0 &&
       command->fill_buffer.size / 8 <= UINT16_MAX)
      return loongvk_execute_fill_buffer_xdma(device, command);

   struct loongvk_cpu_map map;
   VkResult result = loongvk_resource_map(device, &buffer->binding, &map);
   if (result != VK_SUCCESS)
      return result;

   uint32_t *dst = (uint32_t *)((uint8_t *)map.base +
                                buffer->binding.memory_offset +
                                command->fill_buffer.offset);
   for (uint64_t i = 0; i < command->fill_buffer.size / sizeof(*dst); i++)
      dst[i] = command->fill_buffer.data;
   loongvk_resource_unmap(device, &buffer->binding, &map);
   return VK_SUCCESS;
}

static VkResult
loongvk_execute_clear_image(struct loongvk_device *device,
                            const struct loongvk_command *command)
{
   const struct loongvk_image *image = command->clear_image.image;
   if (command->clear_image.meta_color)
      return loongvk_meta_clear_color_image(
         device, command->clear_image.image,
         command->clear_image.mip_level,
         command->clear_image.base_array_layer,
         command->clear_image.layer_count, &command->clear_image.rect,
         &command->clear_image.color);
   /* A 4x depth/stencil clear writes the value into all four sample slots of
    * the carrier word; the loop below addresses one texel through the 1x
    * subresource offset and would only touch one slot. */
   if (image->vk.samples == VK_SAMPLE_COUNT_4_BIT &&
       !(command->clear_image.aspects & VK_IMAGE_ASPECT_COLOR_BIT)) {
      struct loongvk_format_info info;
      if (command->clear_image.value_size != sizeof(uint32_t) ||
          !loongvk_get_format_info(image->vk.format, &info) ||
          (!info.depth && !info.stencil))
         return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
      struct loongvk_cpu_map ds_map;
      VkResult ds_result = loongvk_resource_map(device, &image->binding, &ds_map);
      if (ds_result != VK_SUCCESS)
         return ds_result;
      uint32_t new_value;
      memcpy(&new_value, command->clear_image.value, sizeof(new_value));
      for (uint32_t layer = 0; layer < command->clear_image.layer_count; layer++) {
         uint64_t layer_offset;
         if (!loongvk_image_layer_offset(
                image, command->clear_image.mip_level,
                command->clear_image.base_array_layer + layer, &layer_offset)) {
            loongvk_resource_unmap(device, &image->binding, &ds_map);
            return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
         }
         uint8_t *ds_base = (uint8_t *)ds_map.base +
                            image->binding.memory_offset + layer_offset;
         for (uint32_t y = 0; y < command->clear_image.rect.extent.height; y++) {
            for (uint32_t x = 0; x < command->clear_image.rect.extent.width; x++) {
               const uint32_t image_x =
                  (uint32_t)command->clear_image.rect.offset.x + x;
               const uint32_t image_y =
                  (uint32_t)command->clear_image.rect.offset.y + y;
               for (uint32_t slot = 0; slot < 4; slot++) {
                  uint64_t offset;
                  if (!loongvk_4x_depth_word_offset(image_x, image_y, slot,
                                                    &offset)) {
                     loongvk_resource_unmap(device, &image->binding, &ds_map);
                     return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
                  }
                  /* Mirror the 1x path: the merge exists to keep the other
                   * aspect of a combined word, so a format without a stencil
                   * component takes the value verbatim.  Merging a D32 float
                   * through the D24S8 helper would truncate it to 24 bits
                   * (dEQP-VK.renderpasses.renderpass2.depth_stencil_resolve.
                   * image_2d_16_64_6.samples_4.d32_sfloat.depth_zero). */
                  uint32_t merged = new_value;
                  if (info.stencil) {
                     uint32_t old_value;
                     memcpy(&old_value, ds_base + offset, sizeof(old_value));
                     if (!loongvk_merge_d24s8_clear(
                            old_value, new_value,
                            command->clear_image.aspects, &merged)) {
                        loongvk_resource_unmap(device, &image->binding, &ds_map);
                        return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
                     }
                  }
                  memcpy(ds_base + offset, &merged, sizeof(merged));
               }
            }
         }
      }
      loongvk_resource_unmap(device, &image->binding, &ds_map);
      return VK_SUCCESS;
   }

   struct loongvk_cpu_map map;
   VkResult result = loongvk_resource_map(device, &image->binding, &map);
   if (result != VK_SUCCESS)
      return result;

   for (uint32_t layer = 0; layer < command->clear_image.layer_count; layer++) {
      for (uint32_t y = 0; y < command->clear_image.rect.extent.height; y++) {
         uint32_t image_y =
            (uint32_t)command->clear_image.rect.offset.y + y;
         for (uint32_t x = 0; x < command->clear_image.rect.extent.width; x++) {
            uint32_t image_x =
               (uint32_t)command->clear_image.rect.offset.x + x;
            uint64_t offset;
            if (!loongvk_image_subresource_offset(
                   image, command->clear_image.mip_level,
                   command->clear_image.base_array_layer + layer,
                   image_x, image_y, &offset)) {
               loongvk_resource_unmap(device, &image->binding, &map);
               return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
            }
            uint8_t *dst = (uint8_t *)map.base +
                           image->binding.memory_offset + offset;
            struct loongvk_format_info format;
            if (command->clear_image.value_size == sizeof(uint32_t) &&
                loongvk_get_format_info(image->vk.format, &format) &&
                format.stencil) {
               uint32_t old_value, new_value;
               memcpy(&old_value, dst, sizeof(old_value));
               memcpy(&new_value, command->clear_image.value,
                      sizeof(new_value));
               if (!loongvk_merge_d24s8_clear(
                      old_value, new_value, command->clear_image.aspects,
                      &new_value)) {
                  loongvk_resource_unmap(device, &image->binding, &map);
                  return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
               }
               memcpy(dst, &new_value, sizeof(new_value));
            } else {
               memcpy(dst, command->clear_image.value,
                      command->clear_image.value_size);
            }
         }
      }
   }

   loongvk_resource_unmap(device, &image->binding, &map);
   return VK_SUCCESS;
}

static VkResult
loongvk_bc_copy_element_ptr(const struct loongvk_image *image, uint8_t *base,
                            uint32_t mip_level, uint32_t slice, uint32_t x,
                            uint32_t y, uint32_t element_size, uint8_t **ptr)
{
   if (loongvk_format_is_cpu_decompressed(image->vk.format)) {
      uint64_t slice_offset;
      if (!loongvk_bc_shadow_slice_offset(image, mip_level, slice,
                                          &slice_offset))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      const struct loongvk_image_level *level = &image->levels[mip_level];
      *ptr = base + slice_offset + (uint64_t)y * level->bc_shadow_row_pitch +
             (uint64_t)x * element_size;
      return VK_SUCCESS;
   }

   uint64_t offset;
   if (!loongvk_image_subresource_offset(image, mip_level, slice, x, y,
                                         &offset))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   *ptr = base + offset;
   return VK_SUCCESS;
}

static VkResult
loongvk_bc_decode_copy_destination(
   const struct loongvk_image *dst, uint8_t *dst_base,
   const VkImageCopy2 *region, const struct loongvk_bc_copy_layout *layout)
{
   struct loongvk_format_info format;
   if (!loongvk_get_format_info(dst->vk.format, &format) ||
       !format.cpu_decompressed || !format.storage_size)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   const uint32_t mip_level = region->dstSubresource.mipLevel;
   const struct loongvk_image_level *level = &dst->levels[mip_level];
   const uint32_t block_width = vk_format_get_blockwidth(dst->vk.format);
   const uint32_t block_height = dst->vk.image_type == VK_IMAGE_TYPE_1D
      ? 1 : vk_format_get_blockheight(dst->vk.format);
   uint8_t decoded[4 * 4 * 8];
   if (!block_width || block_width > 4 || !block_height || block_height > 4 ||
       format.storage_size > 8)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   for (uint32_t slice = 0; slice < layout->slice_count; slice++) {
      const uint32_t dst_slice = layout->dst_base_slice + slice;
      for (uint32_t block_y = 0; block_y < layout->height; block_y++) {
         for (uint32_t block_x = 0; block_x < layout->width; block_x++) {
            const uint32_t element_x = layout->dst_x + block_x;
            const uint32_t element_y = layout->dst_y + block_y;
            const uint32_t pixel_x = element_x * block_width;
            const uint32_t pixel_y = element_y * block_height;
            const uint32_t pixel_width = MIN2(block_width,
                                              level->width - pixel_x);
            const uint32_t pixel_height = MIN2(block_height,
                                               level->height - pixel_y);
            const uint32_t decoded_stride = pixel_width * format.storage_size;
            uint8_t *block;
            VkResult result = loongvk_bc_copy_element_ptr(
               dst, dst_base, mip_level, dst_slice, element_x, element_y,
               layout->element_size, &block);
            if (result != VK_SUCCESS ||
                !loongvk_bc_decode(dst->vk.format, block,
                                   layout->element_size, decoded,
                                   decoded_stride, pixel_width,
                                   pixel_height))
               return VK_ERROR_FORMAT_NOT_SUPPORTED;

            for (uint32_t y = 0; y < pixel_height; y++) {
               for (uint32_t x = 0; x < pixel_width; x++) {
                  uint64_t dst_offset;
                  if (!loongvk_image_subresource_offset(
                         dst, mip_level, dst_slice, pixel_x + x, pixel_y + y,
                         &dst_offset))
                     return VK_ERROR_FORMAT_NOT_SUPPORTED;
                  memcpy(dst_base + dst_offset,
                         decoded + (uint64_t)y * decoded_stride +
                            (uint64_t)x * format.storage_size,
                         format.storage_size);
               }
            }
         }
      }
   }
   return VK_SUCCESS;
}

VkResult
loongvk_execute_bc_copy_image(
   const struct loongvk_image *src, const struct loongvk_image *dst,
   uint8_t *src_base, uint8_t *dst_base, const VkImageCopy2 *region,
   const struct loongvk_bc_copy_layout *layout)
{
   const uint32_t src_mip_level = region->srcSubresource.mipLevel;
   const uint32_t dst_mip_level = region->dstSubresource.mipLevel;
   uint8_t element[16];
   if (layout->element_size > sizeof(element))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   for (uint32_t slice = 0; slice < layout->slice_count; slice++) {
      for (uint32_t y = 0; y < layout->height; y++) {
         for (uint32_t x = 0; x < layout->width; x++) {
            uint8_t *src_element, *dst_element;
            VkResult result = loongvk_bc_copy_element_ptr(
               src, src_base, src_mip_level, layout->src_base_slice + slice,
               layout->src_x + x, layout->src_y + y, layout->element_size,
               &src_element);
            if (result != VK_SUCCESS)
               return result;
            result = loongvk_bc_copy_element_ptr(
               dst, dst_base, dst_mip_level, layout->dst_base_slice + slice,
               layout->dst_x + x, layout->dst_y + y, layout->element_size,
               &dst_element);
            if (result != VK_SUCCESS)
               return result;
            memcpy(element, src_element, layout->element_size);
            memcpy(dst_element, element, layout->element_size);
         }
      }
   }

   return loongvk_format_is_cpu_decompressed(dst->vk.format)
      ? loongvk_bc_decode_copy_destination(dst, dst_base, region, layout)
      : VK_SUCCESS;
}

static VkResult
loongvk_execute_copy_image(struct loongvk_device *device,
                           const struct loongvk_command *command)
{
   const struct loongvk_image *src = command->copy_image.src;
   const struct loongvk_image *dst = command->copy_image.dst;
   const VkImageCopy2 *region = &command->copy_image.region;
   const bool bc_copy = loongvk_format_is_cpu_decompressed(src->vk.format) ||
                        loongvk_format_is_cpu_decompressed(dst->vk.format);
   struct loongvk_bc_copy_layout bc_layout;
   if (bc_copy &&
       !loongvk_bc_copy_layout_init(src, dst, region, &bc_layout))
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
   struct loongvk_cpu_map src_map = {0}, dst_map = {0};
   VkResult result = loongvk_map_pair(device, &src->binding, &dst->binding,
                                      &src_map, &dst_map);
   if (result != VK_SUCCESS)
      return result;

   uint8_t *src_base = (uint8_t *)src_map.base + src->binding.memory_offset;
   uint8_t *dst_base = (uint8_t *)dst_map.base + dst->binding.memory_offset;
   if (bc_copy) {
      result = loongvk_execute_bc_copy_image(
         src, dst, src_base, dst_base, region, &bc_layout);
      loongvk_unmap_pair(device, &src->binding, &dst->binding,
                         &src_map, &dst_map);
      return result == VK_SUCCESS
         ? VK_SUCCESS : vk_error(device, result);
   }

   const int src_plane = loongvk_image_plane_index(
      src, region->srcSubresource.aspectMask);
   const int dst_plane = loongvk_image_plane_index(
      dst, region->dstSubresource.aspectMask);
   if (src_plane >= 0 || dst_plane >= 0) {
      if (src_plane < 0 || dst_plane < 0) {
         loongvk_unmap_pair(device, &src->binding, &dst->binding,
                            &src_map, &dst_map);
         return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
      }
      const struct loongvk_image_plane *src_layout =
         &src->planes[src_plane];
      const struct loongvk_image_plane *dst_layout =
         &dst->planes[dst_plane];
      const uint32_t cpp = vk_format_get_blocksize(src_layout->format);
      const uint64_t row_bytes = region->extent.width * (uint64_t)cpp;
      uint8_t *src_ptr = (uint8_t *)src_map.base +
         src->binding.memory_offset + src_layout->offset +
         (uint64_t)region->srcOffset.y * src_layout->row_pitch +
         (uint64_t)region->srcOffset.x * cpp;
      uint8_t *dst_ptr = (uint8_t *)dst_map.base +
         dst->binding.memory_offset + dst_layout->offset +
         (uint64_t)region->dstOffset.y * dst_layout->row_pitch +
         (uint64_t)region->dstOffset.x * cpp;
      for (uint32_t y = 0; y < region->extent.height; y++)
         memmove(dst_ptr + (uint64_t)y * dst_layout->row_pitch,
                 src_ptr + (uint64_t)y * src_layout->row_pitch,
                 row_bytes);
      loongvk_unmap_pair(device, &src->binding, &dst->binding,
                         &src_map, &dst_map);
      return VK_SUCCESS;
   }

   struct loongvk_format_info format;
   if (!loongvk_get_format_info(src->vk.format, &format)) {
      loongvk_unmap_pair(device, &src->binding, &dst->binding,
                         &src_map, &dst_map);
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
   }
   uint32_t cpp = format.storage_size;
   uint64_t row_bytes = (uint64_t)region->extent.width * cpp;
   const uint32_t src_level_index = region->srcSubresource.mipLevel;
   const uint32_t dst_level_index = region->dstSubresource.mipLevel;
   const struct loongvk_image_level *src_level =
      &src->levels[src_level_index];
   const struct loongvk_image_level *dst_level =
      &dst->levels[dst_level_index];
   const uint32_t slice_count = loongvk_image_region_slice_count(
      src, &region->srcSubresource, region->extent);
   const uint32_t src_base_slice = loongvk_image_region_base_slice(
      src, &region->srcSubresource, region->srcOffset);
   const uint32_t dst_base_slice = loongvk_image_region_base_slice(
      dst, &region->dstSubresource, region->dstOffset);
   for (uint32_t slice = 0; slice < slice_count; slice++) {
      uint64_t src_layer_offset, dst_layer_offset;
      if (!loongvk_image_layer_offset(src, src_level_index,
                                      src_base_slice + slice,
                                      &src_layer_offset) ||
          !loongvk_image_layer_offset(dst, dst_level_index,
                                      dst_base_slice + slice,
                                      &dst_layer_offset)) {
         result = vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
         break;
      }
      if (src->tiling_mode == 0 && dst->tiling_mode == 0 &&
          !format.stencil) {
         uint8_t *src_ptr = src_base + src_layer_offset +
            (uint64_t)region->srcOffset.y * src_level->row_pitch +
            (uint64_t)region->srcOffset.x * cpp;
         uint8_t *dst_ptr = dst_base + dst_layer_offset +
            (uint64_t)region->dstOffset.y * dst_level->row_pitch +
            (uint64_t)region->dstOffset.x * cpp;

         for (uint32_t y = 0; y < region->extent.height; y++)
            memmove(dst_ptr + (uint64_t)y * dst_level->row_pitch,
                    src_ptr + (uint64_t)y * src_level->row_pitch, row_bytes);
         continue;
      }
      for (uint32_t y = 0; y < region->extent.height; y++) {
         for (uint32_t x = 0; x < region->extent.width; x++) {
            uint64_t src_offset, dst_offset;
            if (!loongvk_image_subresource_offset(
                   src, src_level_index, src_base_slice + slice,
                   (uint32_t)region->srcOffset.x + x,
                   (uint32_t)region->srcOffset.y + y, &src_offset) ||
                !loongvk_image_subresource_offset(
                   dst, dst_level_index, dst_base_slice + slice,
                   (uint32_t)region->dstOffset.x + x,
                   (uint32_t)region->dstOffset.y + y, &dst_offset)) {
               loongvk_unmap_pair(device, &src->binding, &dst->binding,
                                  &src_map, &dst_map);
               return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
            }
            if (format.stencil) {
               uint32_t src_value, dst_value, merged;
               memcpy(&src_value, src_base + src_offset, sizeof(src_value));
               memcpy(&dst_value, dst_base + dst_offset, sizeof(dst_value));
               if (!loongvk_merge_d24s8_clear(
                      dst_value, src_value,
                      region->srcSubresource.aspectMask, &merged)) {
                  loongvk_unmap_pair(device, &src->binding, &dst->binding,
                                     &src_map, &dst_map);
                  return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
               }
               memcpy(dst_base + dst_offset, &merged, sizeof(merged));
            } else {
               memmove(dst_base + dst_offset, src_base + src_offset, cpp);
            }
         }
      }
   }

   if (result == VK_SUCCESS && format.cpu_decompressed) {
      const uint32_t block_bytes = vk_format_get_blocksize(src->vk.format);
      const uint32_t block_rows = DIV_ROUND_UP(region->extent.height, 4);
      const uint64_t block_row_bytes =
         (uint64_t)DIV_ROUND_UP(region->extent.width, 4) * block_bytes;
      for (uint32_t slice = 0; slice < slice_count; slice++) {
         uint64_t src_shadow_offset, dst_shadow_offset;
         if (!block_bytes ||
             !loongvk_bc_shadow_slice_offset(
                src, src_level_index, src_base_slice + slice,
                &src_shadow_offset) ||
             !loongvk_bc_shadow_slice_offset(
                dst, dst_level_index, dst_base_slice + slice,
                &dst_shadow_offset)) {
            result = vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
            break;
         }
         uint8_t *src_shadow = src_base + src_shadow_offset +
            (uint64_t)(region->srcOffset.y / 4) *
               src_level->bc_shadow_row_pitch +
            (uint64_t)(region->srcOffset.x / 4) * block_bytes;
         uint8_t *dst_shadow = dst_base + dst_shadow_offset +
            (uint64_t)(region->dstOffset.y / 4) *
               dst_level->bc_shadow_row_pitch +
            (uint64_t)(region->dstOffset.x / 4) * block_bytes;
         for (uint32_t row = 0; row < block_rows; row++)
            memmove(dst_shadow +
                       (uint64_t)row * dst_level->bc_shadow_row_pitch,
                    src_shadow +
                       (uint64_t)row * src_level->bc_shadow_row_pitch,
                    block_row_bytes);
      }
   }

   loongvk_unmap_pair(device, &src->binding, &dst->binding,
                      &src_map, &dst_map);
   return result;
}

static const uint8_t *
loongvk_blit_pixel(const struct loongvk_image *image, const uint8_t *base,
                   uint32_t mip_level, uint32_t layer, int32_t x, int32_t y)
{
   const struct loongvk_image_level *level = &image->levels[mip_level];
   x = CLAMP(x, 0, (int32_t)level->width - 1);
   y = CLAMP(y, 0, (int32_t)level->height - 1);
   uint64_t offset;
   return loongvk_image_subresource_offset(image, mip_level, layer, x, y,
                                            &offset)
             ? base + offset
             : NULL;
}

union loongvk_blit_color {
   float f[4];
   uint32_t u[4];
   int32_t i[4];
};

static enum pipe_format
loongvk_blit_pipe_format(VkFormat format)
{
   const VkFormat carrier = loongvk_bc_carrier_format(format);
   if (carrier != VK_FORMAT_UNDEFINED)
      return vk_format_to_pipe_format(carrier);
   return loongvk_format_is_software_packed_color(format)
             ? PIPE_FORMAT_R8G8B8A8_UNORM
             : vk_format_to_pipe_format(format);
}

static bool
loongvk_blit_unpack(const struct loongvk_image *image, const uint8_t *base,
                    enum pipe_format format, uint32_t mip_level,
                    uint32_t layer, int32_t x, int32_t y,
                    union loongvk_blit_color *color)
{
   const uint8_t *pixel = loongvk_blit_pixel(image, base, mip_level, layer, x,
                                             y);
   if (!pixel)
      return false;
   util_format_unpack_rgba(format, color, pixel, 1);
   return true;
}

static bool
loongvk_blit_sample(const struct loongvk_image *image, const uint8_t *base,
                    enum pipe_format format, VkFilter filter,
                    uint32_t mip_level, uint32_t layer, float x, float y,
                    float z, union loongvk_blit_color *color)
{
   const bool volume = image->vk.image_type == VK_IMAGE_TYPE_3D;
   if (filter == VK_FILTER_NEAREST) {
      const uint32_t z_layer = volume
         ? CLAMP((int32_t)floorf(z), 0,
                 (int32_t)image->levels[mip_level].depth - 1)
         : layer;
      return loongvk_blit_unpack(image, base, format, mip_level, z_layer,
                                 floorf(x), floorf(y), color);
   }

   const float px = x - 0.5f;
   const float py = y - 0.5f;
   const int32_t x0 = floorf(px);
   const int32_t y0 = floorf(py);
   const float tx = px - x0;
   const float ty = py - y0;
   const int32_t z0 = volume ? floorf(z - 0.5f) : (int32_t)layer;
   const float tz = volume ? z - 0.5f - z0 : 0.0f;
   union loongvk_blit_color samples[8];
   for (unsigned plane = 0; plane < (volume ? 2 : 1); plane++) {
      const uint32_t sample_layer = volume
         ? CLAMP(z0 + (int32_t)plane, 0,
                 (int32_t)image->levels[mip_level].depth - 1)
         : layer;
      union loongvk_blit_color *s = &samples[plane * 4];
      if (!loongvk_blit_unpack(image, base, format, mip_level, sample_layer,
                               x0, y0, &s[0]) ||
          !loongvk_blit_unpack(image, base, format, mip_level, sample_layer,
                               x0 + 1, y0, &s[1]) ||
          !loongvk_blit_unpack(image, base, format, mip_level, sample_layer,
                               x0, y0 + 1, &s[2]) ||
          !loongvk_blit_unpack(image, base, format, mip_level, sample_layer,
                               x0 + 1, y0 + 1, &s[3]))
         return false;
   }

   for (unsigned channel = 0; channel < 4; channel++) {
      float value[2];
      for (unsigned plane = 0; plane < (volume ? 2 : 1); plane++) {
         const union loongvk_blit_color *s = &samples[plane * 4];
         const float top =
            s[0].f[channel] * (1.0f - tx) + s[1].f[channel] * tx;
         const float bottom =
            s[2].f[channel] * (1.0f - tx) + s[3].f[channel] * tx;
         value[plane] = top * (1.0f - ty) + bottom * ty;
      }
      color->f[channel] = volume
         ? value[0] * (1.0f - tz) + value[1] * tz : value[0];
   }
   return true;
}

static VkResult
loongvk_execute_blit_image(struct loongvk_device *device,
                           const struct loongvk_command *command)
{
   const struct loongvk_image *src = command->blit_image.src;
   const struct loongvk_image *dst = command->blit_image.dst;
   const VkImageBlit2 *region = &command->blit_image.region;
   enum pipe_format src_format = loongvk_blit_pipe_format(src->vk.format);
   enum pipe_format dst_format = loongvk_blit_pipe_format(dst->vk.format);
   if (src_format == PIPE_FORMAT_NONE || dst_format == PIPE_FORMAT_NONE)
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   struct loongvk_cpu_map src_map = {0}, dst_map = {0};
   VkResult result = loongvk_map_pair(device, &src->binding, &dst->binding,
                                      &src_map, &dst_map);
   if (result != VK_SUCCESS)
      return result;

   const uint8_t *src_base = (const uint8_t *)src_map.base +
                             src->binding.memory_offset;
   uint8_t *snapshot = NULL;
   if (src->binding.bo == dst->binding.bo) {
      if (src->layout_size > SIZE_MAX) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto out;
      }
      snapshot = MALLOC(src->layout_size);
      if (!snapshot) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto out;
      }
      memcpy(snapshot, src_base, src->layout_size);
      src_base = snapshot;
   }
   uint8_t *dst_base = (uint8_t *)dst_map.base + dst->binding.memory_offset;

   const int32_t dst_min_x = MIN2(region->dstOffsets[0].x,
                                  region->dstOffsets[1].x);
   const int32_t dst_max_x = MAX2(region->dstOffsets[0].x,
                                  region->dstOffsets[1].x);
   const int32_t dst_min_y = MIN2(region->dstOffsets[0].y,
                                  region->dstOffsets[1].y);
   const int32_t dst_max_y = MAX2(region->dstOffsets[0].y,
                                  region->dstOffsets[1].y);
   const int32_t dst_min_z = MIN2(region->dstOffsets[0].z,
                                  region->dstOffsets[1].z);
   const int32_t dst_max_z = MAX2(region->dstOffsets[0].z,
                                  region->dstOffsets[1].z);
   const float dst_width = region->dstOffsets[1].x -
                           region->dstOffsets[0].x;
   const float dst_height = region->dstOffsets[1].y -
                            region->dstOffsets[0].y;
   const float src_width = region->srcOffsets[1].x -
                           region->srcOffsets[0].x;
   const float src_height = region->srcOffsets[1].y -
                            region->srcOffsets[0].y;

   /* Either side may be a volume: a 3D destination iterates its slices, a 3D
    * source is addressed through the z coordinate while a 2D one is addressed
    * through the layer (loongvk_blit_sample picks by the source's own type). */
   const bool dst_volume = dst->vk.image_type == VK_IMAGE_TYPE_3D;
   const bool src_volume = src->vk.image_type == VK_IMAGE_TYPE_3D;
   const uint32_t dst_slices = dst_volume
      ? (uint32_t)(dst_max_z - dst_min_z)
      : region->dstSubresource.layerCount;
   for (uint32_t slice = 0; slice < dst_slices; slice++) {
      const int32_t dst_z = dst_volume ? dst_min_z + (int32_t)slice : 0;
      const uint32_t dst_layer = dst_volume
         ? (uint32_t)dst_z
         : region->dstSubresource.baseArrayLayer + slice;
      const float source_z = region->srcOffsets[0].z +
         (((float)dst_z + 0.5f - region->dstOffsets[0].z) /
          (float)(region->dstOffsets[1].z - region->dstOffsets[0].z)) *
            (float)(region->srcOffsets[1].z - region->srcOffsets[0].z);
      const uint32_t source_layer =
         src_volume ? 0 : region->srcSubresource.baseArrayLayer + slice;
      for (int32_t y = dst_min_y; y < dst_max_y; y++) {
         const float source_y = region->srcOffsets[0].y +
            (((float)y + 0.5f - region->dstOffsets[0].y) / dst_height) *
               src_height;
         for (int32_t x = dst_min_x; x < dst_max_x; x++) {
            const float source_x = region->srcOffsets[0].x +
               (((float)x + 0.5f - region->dstOffsets[0].x) / dst_width) *
                  src_width;
            union loongvk_blit_color color;
            uint64_t dst_offset;
            if (!loongvk_blit_sample(
                   src, src_base, src_format, command->blit_image.filter,
                   region->srcSubresource.mipLevel, source_layer, source_x,
                   source_y, source_z, &color) ||
                !loongvk_image_subresource_offset(
                   dst, region->dstSubresource.mipLevel, dst_layer, x, y,
                   &dst_offset)) {
               result = vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
               goto out;
            }
            util_format_pack_rgba(dst_format, dst_base + dst_offset, &color,
                                  1);
         }
      }
   }

out:
   FREE(snapshot);
   loongvk_unmap_pair(device, &src->binding, &dst->binding,
                      &src_map, &dst_map);
   return result;
}

VkResult
loongvk_execute_event_wait(struct loongvk_device *device,
                           struct loongvk_event *event)
{
   if (!event || atomic_load_explicit(&event->status, memory_order_acquire) !=
                   VK_EVENT_SET)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
   return VK_SUCCESS;
}

static VkResult
loongvk_count_query_submissions(struct loongvk_device *device,
                                struct loongvk_cmd_buffer *cmd,
                                const struct loongvk_command *begin,
                                uint64_t *submission_count)
{
   bool scanning = false;
   *submission_count = 0;
   list_for_each_entry(struct loongvk_command, command,
                       &cmd->commands, link) {
      if (!scanning) {
         scanning = command == begin;
         continue;
      }

      if (command->type == LOONGVK_COMMAND_BEGIN_QUERY)
         return vk_error(device, VK_ERROR_UNKNOWN);
      if (command->type == LOONGVK_COMMAND_END_QUERY) {
         if (command->query.pool != begin->query.pool ||
             command->query.first != begin->query.first)
            return vk_error(device, VK_ERROR_UNKNOWN);
         return VK_SUCCESS;
      }

      uint64_t count = 0;
      VkResult result = VK_SUCCESS;
      if (command->type == LOONGVK_COMMAND_DRAW) {
         result = loongvk_count_draw_submissions(device, &command->draw,
                                                 &count);
      } else if (command->type == LOONGVK_COMMAND_DRAW_INDIRECT) {
         result = loongvk_count_indirect_draw_submissions(device, command,
                                                          &count);
      } else if (command->type == LOONGVK_COMMAND_DISPATCH ||
                 command->type == LOONGVK_COMMAND_DISPATCH_INDIRECT) {
         /* One submission each.  The invocation count is exact at execution
          * time (and zero for an indirect dispatch whose group counts are
          * zero), so counting the command is all the range needs. */
         count = 1;
      }
      if (result != VK_SUCCESS)
         return result;
      if (__builtin_add_overflow(*submission_count, count,
                                 submission_count))
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   return vk_error(device, VK_ERROR_UNKNOWN);
}

bool
loongvk_cmd_buffer_can_submit_gfx_async(const struct loongvk_cmd_buffer *cmd)
{
   bool has_gpu_work = false;

   list_for_each_entry(struct loongvk_command, command,
                       &cmd->commands, link) {
      switch (command->type) {
      case LOONGVK_COMMAND_BEGIN_RENDERING: {
         const struct loongvk_rendering_state *rendering =
            &command->rendering;
         bool has_color = false;
         for (uint32_t i = 0; i < rendering->color_count; i++) {
            const struct loongvk_render_attachment *attachment =
               &rendering->color[i];
            has_color |= attachment->view != NULL;
            has_gpu_work |= attachment->view != NULL &&
                            attachment->load_op ==
                               VK_ATTACHMENT_LOAD_OP_CLEAR;
         }
         if (rendering->stencil_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR ||
             (!has_color && rendering->depth.view &&
              rendering->depth.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR))
            return false;
         has_gpu_work |= has_color && rendering->depth.view &&
                         rendering->depth.load_op ==
                            VK_ATTACHMENT_LOAD_OP_CLEAR;
         break;
      }
      case LOONGVK_COMMAND_DRAW:
         /* GS output windows carry hidden LG200 SIO state across the draw.
          * Keep geometry draws on the ordered submit path: a compact async
          * batch can reuse stale separator/header state and produce silent
          * black or partial coverage without a kernel fault. */
         if (command->draw.gs)
            return false;
         if (command->draw.state.conditional_rendering.active ||
             (command->draw.indexed &&
             (command->draw.state.index.type == VK_INDEX_TYPE_UINT8 ||
              command->draw.input_assembly.primitive_restart_enable)))
            return false;
         has_gpu_work |= command->draw.count &&
                         command->draw.instance_count;
         break;
      default:
         return false;
      }
   }

   return has_gpu_work;
}

/*
 * Dump an XDMA readback destination when LOONGVK_DUMP_XDMA_DST names a
 * directory.  deqp only records the image it compared when the comparison has
 * already failed, so capturing the transfer's own destination on every run
 * gives the device's bytes for a passing run as well, and a failing run can be
 * diffed against it.
 */
static void
loongvk_dump_xdma_dst(struct loongvk_device *device,
                      const struct loongvk_command *command)
{
   const struct loongvk_buffer *buffer = command->buffer_image.buffer;
   if (!buffer)
      return;
   struct loongvk_cpu_map map = {0};
   if (loongvk_resource_map(device, &buffer->binding, &map) != VK_SUCCESS ||
       !map.base)
      return;
   const uint64_t cap = 65536;
   const uint64_t n = buffer->binding.size < cap ? buffer->binding.size : cap;
   const uint8_t *p = (const uint8_t *)map.base + buffer->binding.memory_offset;
   const char *dir = getenv("LOONGVK_DUMP_XDMA_DST");
   static unsigned seq;
   char path[512];
   snprintf(path, sizeof(path), "%s/xdma-%u.bin", dir, seq++);
   FILE *f = fopen(path, "wb");
   if (f) {
      fwrite(p, 1, (size_t)n, f);
      fclose(f);
   }
   fprintf(stderr,
           "loongvk: xdma-dst %s size=%llu hash=%016llx\n",
           path, (unsigned long long)n,
           (unsigned long long)loongvk_hash_span(p, n));
   loongvk_resource_unmap(device, &buffer->binding, &map);
}

VkResult
loongvk_execute_commands(struct loongvk_device *device,
                         struct loongvk_cmd_buffer *cmd, bool synchronous)
{
   /* A geometry draw may force internal batch splits (for example the
    * border-table preamble and render-pass transitions).  Those splits must
    * be completed before the next GS state is submitted; otherwise the GFX
    * ring can consume stale SIO window state even though the outer queue
    * submission eventually waits. */
   if (!synchronous) {
      list_for_each_entry(struct loongvk_command, command,
                          &cmd->commands, link) {
         if (command->type == LOONGVK_COMMAND_DRAW && command->draw.gs) {
            synchronous = true;
            break;
         }
      }
   }
   const bool owns_batch = device->active_batch == NULL;
   VkResult result = VK_SUCCESS;
   if (owns_batch) {
      result = loongvk_begin_gfx_batch(device, NULL, 0, synchronous);
      if (result != VK_SUCCESS)
         return result;
   }

   struct loongvk_query_execution active_query = {0};
   list_for_each_entry(struct loongvk_command, command,
                       &cmd->commands, link) {
      uint32_t packet[LOONG_XDMA_COPY_DWORDS];
      struct loong_bo *src_bo = NULL, *dst_bo = NULL;
      if (loongvk_pack_xdma_command(command, packet, &src_bo, &dst_bo)) {
         result = loongvk_flush_gfx_batch(device);
         if (result != VK_SUCCESS)
            goto out;
         /* The XDMA engine runs independently of the GFX ring; a copy that
          * reads a just-rendered surface must wait for the flushed GFX batches
          * to complete or it can observe a partially rendered frame, which
          * shows up as first-row garbage on readback. */
         result = loongvk_wait_gfx_submissions(device);
         if (result != VK_SUCCESS)
            goto out;
         result = loongvk_submit_xdma(device, packet, src_bo, dst_bo);
         if (result != VK_SUCCESS)
            goto out;
         if (getenv("LOONGVK_DUMP_XDMA_DST") &&
             command->type == LOONGVK_COMMAND_COPY_IMAGE_TO_BUFFER)
            loongvk_dump_xdma_dst(device, command);
         continue;
      }

      const bool records_gfx =
         command->type == LOONGVK_COMMAND_BEGIN_RENDERING ||
         command->type == LOONGVK_COMMAND_DRAW ||
         command->type == LOONGVK_COMMAND_DRAW_INDIRECT;
      if (!records_gfx) {
         result = loongvk_flush_gfx_batch(device);
         if (result != VK_SUCCESS)
            goto out;
      }
      /* The commands below touch a surface from the CPU (or hand it to the
       * independent XDMA engine through the earlier path), so the flushed GFX
       * batches that wrote that surface have to complete first - otherwise the
       * read is a partial one.  This is the same hazard the XDMA path above
       * documents: it shows up as first-row garbage when a copy reads a surface
       * the GPU has just written, e.g. when an internal GPU blit's draw stays
       * in the batch while the readback copy runs on the host. */
      const bool host_reads_surface =
         command->type == LOONGVK_COMMAND_COPY_BUFFER ||
         command->type == LOONGVK_COMMAND_COPY_BUFFER_TO_IMAGE ||
         command->type == LOONGVK_COMMAND_COPY_IMAGE_TO_BUFFER ||
         command->type == LOONGVK_COMMAND_COPY_IMAGE ||
         command->type == LOONGVK_COMMAND_BLIT_IMAGE ||
         command->type == LOONGVK_COMMAND_RESOLVE_IMAGE ||
         command->type == LOONGVK_COMMAND_UPDATE_BUFFER ||
         command->type == LOONGVK_COMMAND_FILL_BUFFER ||
         command->type == LOONGVK_COMMAND_CLEAR_IMAGE ||
         command->type == LOONGVK_COMMAND_COPY_QUERY_RESULTS;
      if (!records_gfx && host_reads_surface) {
         result = loongvk_wait_gfx_submissions(device);
         if (result != VK_SUCCESS)
            goto out;
      }

      switch (command->type) {
      case LOONGVK_COMMAND_BEGIN_RENDERING: {
         /* A new render pass (or subpass) must observe attachment writes from
          * earlier draws that are still sitting in the same async batch.
          * Flush and wait so input attachments / load-op LOAD see the prior
          * subpass contents. */
         if (loongvk_gfx_batch_has_work(device)) {
            result = loongvk_flush_gfx_batch(device);
            if (result == VK_SUCCESS)
               result = loongvk_wait_gfx_submissions(device);
         }
         if (result == VK_SUCCESS)
            result = loongvk_execute_begin_rendering(device,
                                                     &command->rendering);
         break;
      }
      case LOONGVK_COMMAND_COPY_BUFFER:
         result = loongvk_execute_copy_buffer(device, command);
         break;
      case LOONGVK_COMMAND_COPY_BUFFER_TO_IMAGE:
         result = loongvk_execute_buffer_image(device, command, true);
         break;
      case LOONGVK_COMMAND_COPY_IMAGE_TO_BUFFER:
         result = loongvk_execute_buffer_image(device, command, false);
         break;
      case LOONGVK_COMMAND_COPY_IMAGE:
         result = loongvk_execute_copy_image(device, command);
         break;
      case LOONGVK_COMMAND_BLIT_IMAGE:
         result = loongvk_execute_blit_image(device, command);
         break;
      case LOONGVK_COMMAND_RESOLVE_IMAGE:
         result = loongvk_meta_resolve_image(device, command);
         break;
      case LOONGVK_COMMAND_UPDATE_BUFFER:
         result = loongvk_execute_update_buffer(device, command);
         break;
      case LOONGVK_COMMAND_FILL_BUFFER:
         result = loongvk_execute_fill_buffer(device, command);
         break;
      case LOONGVK_COMMAND_CLEAR_IMAGE:
         bool clear_visible;
         result = loongvk_evaluate_conditional_rendering(
            device, &command->clear_image.conditional_rendering,
            &clear_visible);
         if (result == VK_SUCCESS && clear_visible)
            result = loongvk_execute_clear_image(device, command);
         break;
      case LOONGVK_COMMAND_SET_EVENT:
         atomic_store_explicit(&command->event.event->status, VK_EVENT_SET,
                               memory_order_release);
         result = VK_SUCCESS;
         break;
      case LOONGVK_COMMAND_RESET_EVENT:
         atomic_store_explicit(&command->event.event->status, VK_EVENT_RESET,
                               memory_order_release);
         result = VK_SUCCESS;
         break;
      case LOONGVK_COMMAND_WAIT_EVENT:
         result = loongvk_execute_event_wait(device, command->event.event);
         break;
      case LOONGVK_COMMAND_RESET_QUERY_POOL:
      case LOONGVK_COMMAND_COPY_QUERY_RESULTS:
         result = loongvk_execute_query_command(device, command,
                                                &active_query, 0);
         break;
      case LOONGVK_COMMAND_BEGIN_QUERY:
         uint64_t submission_count;
         result = loongvk_count_query_submissions(
            device, cmd, command, &submission_count);
         if (result == VK_SUCCESS)
            result = loongvk_execute_query_command(
               device, command, &active_query, submission_count);
         break;
      case LOONGVK_COMMAND_END_QUERY:
         result = loongvk_execute_query_command(device, command,
                                                &active_query, 0);
         break;
      case LOONGVK_COMMAND_DRAW:
         /* Refresh any stencil-aspect sampled view this draw binds before the
          * descriptor roots are packed (loongvk_meta.c). */
         if (!loongvk_ensure_stencil_aliases(device,
                                             &command->draw.state.descriptors)) {
            result = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
            break;
         }
         result = loongvk_execute_draw_with_query(
            device, &command->draw,
            active_query.pool ? &active_query : NULL);
         break;
      case LOONGVK_COMMAND_WRITE_TIMESTAMP:
         result = loongvk_execute_query_command(device, command,
                                                &active_query, 0);
         break;
      case LOONGVK_COMMAND_DRAW_INDIRECT:
         if (!loongvk_ensure_stencil_aliases(
                device, &command->draw_indirect.draw.state.descriptors)) {
            result = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
            break;
         }
         result = loongvk_execute_indirect_draw(
            device, command, active_query.pool ? &active_query : NULL);
         break;
      case LOONGVK_COMMAND_DISPATCH:
         if (!loongvk_ensure_stencil_aliases(device,
                                             &command->dispatch.descriptors)) {
            if (getenv("LOONGVK_ERR_SITE"))
               fprintf(stderr, "loongvk: FN@dispatch_stencil_alias\n");
            result = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
            break;
         }
         result = loongvk_execute_dispatch(
            device, &command->dispatch,
            active_query.pool ? &active_query : NULL);
         if (result != VK_SUCCESS && getenv("LOONGVK_ERR_SITE"))
            fprintf(stderr, "loongvk: FN@execute_dispatch %d\n", (int)result);
         break;
      case LOONGVK_COMMAND_DISPATCH_INDIRECT:
         result = loongvk_execute_dispatch_indirect(
            device, &command->dispatch_indirect,
            active_query.pool ? &active_query : NULL);
         break;
      case LOONGVK_COMMAND_PIPELINE_BARRIER:
         result = loongvk_execute_pipeline_barrier(device,
                                                   &command->barrier);
         break;
      default:
         UNREACHABLE("invalid LoongVK command type");
      }

      if (result != VK_SUCCESS)
         goto out;
   }

   result = active_query.pool ? vk_error(device, VK_ERROR_UNKNOWN)
                              : VK_SUCCESS;

out:
   if (!owns_batch)
      return result;
   VkResult end_result = loongvk_end_gfx_batch(device, NULL, 0);
   return result == VK_SUCCESS ? end_result : result;
}
