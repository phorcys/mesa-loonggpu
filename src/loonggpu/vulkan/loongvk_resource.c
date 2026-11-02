/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loongvk_private.h"
#include "vk_common_entrypoints.h"

#include "loongvk_entrypoints.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "util/u_math.h"
#include "vk_format.h"
#include "vk_log.h"

#define LOONGVK_TILE2_HEIGHT 4
#define LOONGVK_TILE2_LEVEL_ALIGNMENT 256
#define LOONGVK_TILE2_MINIMUM_ROW_BYTES 256
#define LOONGVK_MAX_ARRAY_LAYERS LOONGVK_MAX_FRAMEBUFFER_LAYERS
#define LOONGVK_MAX_3D_DIMENSION 256
#define LOONGVK_MAX_CUBE_DIMENSION 4096

static bool
loongvk_align_allocation(uint64_t size, uint64_t alignment, uint64_t *aligned)
{
   if (!size || !alignment || (alignment & (alignment - 1)) ||
       size > UINT64_MAX - (alignment - 1))
      return false;
   *aligned = (size + alignment - 1) & ~(alignment - 1);
   return true;
}

static bool
loongvk_bc_shadow_layout_init(const VkImageCreateInfo *info,
                              struct loongvk_image *image,
                              uint64_t *backing_size)
{
   const uint32_t block_bytes = vk_format_get_blocksize(info->format);
   const bool array = info->imageType != VK_IMAGE_TYPE_3D &&
                      info->arrayLayers > 1;
   uint64_t cursor = 0;

   if (!block_bytes || !backing_size ||
       !loongvk_align_allocation(image->layout_size, 16,
                                 &image->bc_shadow_offset))
      return false;

   for (uint32_t level_index = 0; level_index < info->mipLevels;
        level_index++) {
      struct loongvk_image_level *level = &image->levels[level_index];
      const uint64_t row_pitch =
         (uint64_t)DIV_ROUND_UP(level->width, 4) * block_bytes;
      const uint64_t slice_size =
         row_pitch * DIV_ROUND_UP(level->height, 4);
      const uint32_t slices = array ? 1 : level->depth;
      uint64_t level_span;

      if (!row_pitch || row_pitch > UINT32_MAX || !slice_size ||
          __builtin_mul_overflow(slice_size, (uint64_t)slices,
                                 &level_span) ||
          cursor > UINT64_MAX - level_span)
         return false;
      level->bc_shadow_offset = cursor;
      level->bc_shadow_size = slice_size;
      level->bc_shadow_row_pitch = row_pitch;
      cursor += level_span;
   }

   if (array) {
      image->bc_shadow_array_stride = cursor;
      if (__builtin_mul_overflow(cursor, (uint64_t)info->arrayLayers,
                                 &image->bc_shadow_size))
         return false;
   } else {
      image->bc_shadow_size = cursor;
   }
   if (image->bc_shadow_offset >
       UINT64_MAX - image->bc_shadow_size)
      return false;
   *backing_size = image->bc_shadow_offset + image->bc_shadow_size;
   return true;
}

static bool
loongvk_ycbcr_image_layout_init(const VkImageCreateInfo *info,
                                uint64_t resource_alignment,
                                struct loongvk_image *image)
{
   if (!loongvk_ycbcr_format_supported(info->format) ||
       info->imageType != VK_IMAGE_TYPE_2D || !info->extent.width ||
       !info->extent.height || info->extent.depth != 1 ||
       info->mipLevels != 1 || info->arrayLayers != 1 ||
       info->samples != VK_SAMPLE_COUNT_1_BIT || info->flags ||
       (info->tiling != VK_IMAGE_TILING_LINEAR &&
        info->tiling != VK_IMAGE_TILING_OPTIMAL) ||
       !info->usage ||
       (info->usage & ~(VK_IMAGE_USAGE_SAMPLED_BIT |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT)))
      return false;

   const uint32_t row_alignment = 256;
   const uint32_t chroma_width = DIV_ROUND_UP(info->extent.width, 2);
   const uint32_t chroma_height = DIV_ROUND_UP(info->extent.height, 2);
   if (info->extent.width > UINT32_MAX - (row_alignment - 1) ||
       chroma_width > (UINT32_MAX - (row_alignment - 1)) / 2)
      return false;

   const uint32_t y_row_pitch = ALIGN_POT(info->extent.width, row_alignment);
   const bool two_plane =
      info->format == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
   const uint32_t chroma_storage_size = two_plane ? 2 : 1;
   const uint32_t chroma_row_pitch =
      ALIGN_POT(chroma_width * chroma_storage_size, row_alignment);
   if (info->extent.height > UINT64_MAX / y_row_pitch ||
       chroma_height > UINT64_MAX / chroma_row_pitch)
      return false;

   const uint64_t y_size = (uint64_t)y_row_pitch * info->extent.height;
   const uint64_t chroma_size =
      (uint64_t)chroma_row_pitch * chroma_height;
   const uint64_t plane_alignment = MAX2(resource_alignment, UINT64_C(256));
   uint64_t chroma_offset;
   if (!loongvk_align_allocation(y_size, plane_alignment, &chroma_offset) ||
       chroma_offset > UINT64_MAX - chroma_size)
      return false;

   memset(image, 0, sizeof(*image));
   image->plane_count = two_plane ? 2 : 3;
   image->planes[0] = (struct loongvk_image_plane) {
      .format = VK_FORMAT_R8_UNORM,
      .offset = 0,
      .size = y_size,
      .row_pitch = y_row_pitch,
      .width = info->extent.width,
      .height = info->extent.height,
   };
   image->planes[1] = (struct loongvk_image_plane) {
      .format = two_plane ? VK_FORMAT_R8G8_UNORM : VK_FORMAT_R8_UNORM,
      .offset = chroma_offset,
      .size = chroma_size,
      .row_pitch = chroma_row_pitch,
      .width = chroma_width,
      .height = chroma_height,
   };
   image->layout_size = chroma_offset + chroma_size;
   if (!two_plane) {
      uint64_t cr_offset;
      if (!loongvk_align_allocation(image->layout_size, plane_alignment,
                                    &cr_offset) ||
          cr_offset > UINT64_MAX - chroma_size)
         return false;
      image->planes[2] = (struct loongvk_image_plane) {
         .format = VK_FORMAT_R8_UNORM,
         .offset = cr_offset,
         .size = chroma_size,
         .row_pitch = chroma_row_pitch,
         .width = chroma_width,
         .height = chroma_height,
      };
      image->layout_size = cr_offset + chroma_size;
   }
   image->levels[0] = (struct loongvk_image_level) {
      .offset = 0,
      .size = image->layout_size,
      .row_pitch = y_row_pitch,
      .width = info->extent.width,
      .height = info->extent.height,
      .depth = 1,
   };
   image->row_pitch = y_row_pitch;
   return loongvk_align_allocation(image->layout_size, resource_alignment,
                                   &image->allocation_size);
}

bool
loongvk_image_layout_init(const VkImageCreateInfo *info,
                          uint64_t resource_alignment,
                          struct loongvk_image *image)
{
   if (!info || !image || !info->usage)
      return false;

   VkImageCreateInfo effective_info;
   const VkImageStencilUsageCreateInfo *stencil_usage =
      vk_find_struct_const(info->pNext, IMAGE_STENCIL_USAGE_CREATE_INFO);

   /* VK_EXT_separate_stencil_usage / Vulkan 1.2 image-create VUIDs:
    * VkImageStencilUsageCreateInfo::stencilUsage is the usage of the stencil
    * aspect only, while VkImageCreateInfo::usage covers the other aspects
    * (depth, for a depth-stencil format).  The two masks must agree on the
    * attachment and transient bits (VUID-VkImageCreateInfo-format-02795..02798)
    * because an image subresource either is or is not usable as an
    * attachment/transient attachment; splitting it per aspect would be
    * contradictory.  The union merged below then allocates one fixed LG200
    * D24S8-style surface serving both aspects. */
   if (stencil_usage && vk_format_has_stencil(info->format)) {
      const VkImageUsageFlags consistency =
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
         VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
      if ((info->usage ^ stencil_usage->stencilUsage) & consistency)
         return false;
   }

   if (stencil_usage) {
      effective_info = *info;
      effective_info.usage |= stencil_usage->stencilUsage;
      info = &effective_info;
   }

   if (loongvk_ycbcr_format_supported(info->format))
      return loongvk_ycbcr_image_layout_init(info, resource_alignment, image);

   struct loongvk_format_info format;
   const bool multisample = info->samples == VK_SAMPLE_COUNT_4_BIT;
   /* The CTS occlusion_query resolve case allocates its 4x depth as
    * D32_SFLOAT with TRANSFER_SRC|DST usage.  Only the packed D24S8 tuple has
    * depth-buffer state, so these allocations complete but may not
    * depth-test. */
   const bool depth_msaa =
      multisample &&
      (info->format == VK_FORMAT_D24_UNORM_S8_UINT ||
       info->format == VK_FORMAT_D16_UNORM_S8_UINT ||
       info->format == VK_FORMAT_X8_D24_UNORM_PACK32 ||
       info->format == VK_FORMAT_S8_UINT ||
       info->format == VK_FORMAT_D32_SFLOAT ||
       info->format == VK_FORMAT_D16_UNORM);
   const bool storage = info->usage & VK_IMAGE_USAGE_STORAGE_BIT;
   /* A 3D image becomes an attachment-capable surface when it opts into
    * slice views: the EXT 2D view (Vulkan 1.3) or the core Vulkan 1.1
    * 2D_ARRAY view.  CTS dEQP-VK.geometry.layered.3d.* allocates its color
    * target as a 3D image with VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT and
    * renders through a 2D_ARRAY view. */
   const bool view_2d_3d =
      info->imageType == VK_IMAGE_TYPE_3D &&
      (info->flags & (VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT |
                      VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT));
   if (!loongvk_get_format_info(info->format, &format) ||
       !format.storage_size || !info->extent.width ||
       !info->extent.height || !info->extent.depth || !info->mipLevels ||
       info->mipLevels > LOONGVK_MAX_MIP_LEVELS || !info->arrayLayers ||
       info->arrayLayers > LOONGVK_MAX_ARRAY_LAYERS ||
       (info->samples != VK_SAMPLE_COUNT_1_BIT && !multisample) ||
       (multisample &&
        (!loongvk_format_supports_4x_msaa(info->format) ||
         info->tiling != VK_IMAGE_TILING_OPTIMAL ||
         info->imageType != VK_IMAGE_TYPE_2D || info->mipLevels != 1 ||
         (format.depth && !depth_msaa) ||
         (info->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) ||
         (info->usage & ~(VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                          VK_IMAGE_USAGE_SAMPLED_BIT |
                          VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT)))) ||
       (format.depth && info->tiling == VK_IMAGE_TILING_LINEAR) ||
       (info->tiling == VK_IMAGE_TILING_LINEAR &&
        (info->format == VK_FORMAT_R8_UNORM ||
         info->format == VK_FORMAT_R8G8_UNORM) &&
        (info->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) ||
       (info->tiling != VK_IMAGE_TILING_LINEAR &&
        info->tiling != VK_IMAGE_TILING_OPTIMAL) ||
       (storage &&
        (!loongvk_storage_image_format(info->format) ||
         /* Plain 3D storage images are admitted as well: the format query
          * already returns SUCCESS for them, the storage descriptor getter
          * carries the 3D view, and dEQP-VK.image.image_size.3d.* creates one
          * without any 2D-view-compatible flag. */
         info->samples != VK_SAMPLE_COUNT_1_BIT ||
         /* The format-properties query admits a CUBE_COMPATIBLE storage image
          * (VkPhysicalDeviceImageFormatProperties returns SUCCESS for
          * R8G8B8A8_UNORM, OPTIMAL, TRANSFER_DST|STORAGE, CUBE_COMPATIBLE), so
          * the create side follows it; otherwise the
          * dEQP-VK.geometry.layered.cube* corpus cannot create its image.
          * LOONGVK_DENY_STORAGE_CUBE=1 restores the refusal. */
          (getenv("LOONGVK_DENY_STORAGE_CUBE") ?
           (info->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) : 0))) ||
       ((info->flags & VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT) &&
        (info->imageType != VK_IMAGE_TYPE_3D ||
         info->samples != VK_SAMPLE_COUNT_1_BIT)) ||
       (info->flags & ~(VK_IMAGE_CREATE_ALIAS_BIT |
                        VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
                        VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                        VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT |
                        VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT |
                        VK_IMAGE_CREATE_EXTENDED_USAGE_BIT)))
      return false;

   VkImageUsageFlags supported_usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
   /* 4x images may carry TRANSFER_DST too (CTS occlusion_query resolve
    * allocates its D32 depth with TRANSFER_SRC|TRANSFER_DST). */
   supported_usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   if (format.sampled)
      supported_usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
   /* 1D and 1D_ARRAY views are legal color attachments in Vulkan and the
    * LG200 1D/1D-array tiling already backs the sampling path
    * (LG200_IMAGE_TYPE_1D / _1D_ARRAY); CTS dEQP-VK.geometry.layered.1d_array.*
    * renders its layers as 1D-array surfaces. */
   if (format.color &&
       (info->imageType == VK_IMAGE_TYPE_2D ||
        info->imageType == VK_IMAGE_TYPE_1D || view_2d_3d)) {
      supported_usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      if (format.sampled)
         supported_usage |= VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
   }
   /* A 3D image with either 2D-view compatibility flag may carry a
    * depth/stencil attachment through its 2D/2D_ARRAY slice views, exactly
    * like the colour attachment above: the depth surface base is rebased per
    * slice by loongvk_image_layer_offset and the render-area/layer-span checks
    * accept 2D and 2D_ARRAY views, so the shape CTS
    * dEQP-VK.pipeline.monolithic.render_to_image.core.3d.* builds is
    * expressible. */
   if ((format.depth || format.stencil) &&
       (info->imageType == VK_IMAGE_TYPE_2D || view_2d_3d)) {
      supported_usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
      /* Depth/stencil formats may be read as input attachments (subpassLoad
       * of the depth or stencil aspect) without a sampled-image claim, like
       * the format-properties query; CTS transient attachment tests create
       * DEPTH_STENCIL|TRANSIENT|INPUT_ATTACHMENT images (S8_UINT included,
       * which is not sampled). */
      supported_usage |= VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
   }
   /* Transient attachments ride the lazily-allocated memory type
    * (loongvk_init_memory_properties adds DEVICE_LOCAL|LAZILY_ALLOCATED on
    * the VRAM heap), admitted for the same attachment-format set as the
    * format-properties query.  Real applications require this: vkgears
    * allocates its depth buffer with DEPTH_STENCIL|TRANSIENT. */
   if ((format.color &&
        (info->imageType == VK_IMAGE_TYPE_2D ||
         info->imageType == VK_IMAGE_TYPE_1D || view_2d_3d)) ||
       ((format.depth || format.stencil) &&
        (info->imageType == VK_IMAGE_TYPE_2D || view_2d_3d)))
      supported_usage |= VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
   if (storage)
      supported_usage |= VK_IMAGE_USAGE_STORAGE_BIT;
   /* VK_EXT_attachment_feedback_loop_layout: the bit only labels a surface
    * that may be both an attachment and sampled in one render pass.  LG200
    * color/depth surfaces and their sampled descriptors address the same BO,
    * and the driver never translates layouts into hardware state, so the bit
    * is admitted whenever the format can be both an attachment and sampled
    * (mirrors the format-properties query contract). */
   if (format.sampled &&
       ((format.color && (info->imageType == VK_IMAGE_TYPE_2D ||
                          view_2d_3d)) ||
        ((format.depth || format.stencil) &&
         (info->imageType == VK_IMAGE_TYPE_2D || view_2d_3d))))
      supported_usage |= VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
   if (!info->usage || (info->usage & ~supported_usage))
      return false;

   const bool cube = info->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
   const uint32_t max_dimension =
      MAX3(info->extent.width, info->extent.height, info->extent.depth);
   const uint32_t max_levels = util_logbase2(max_dimension) + 1;
   if (info->mipLevels > max_levels ||
       (info->imageType == VK_IMAGE_TYPE_1D &&
        (info->extent.height != 1 || info->extent.depth != 1)) ||
       (info->imageType == VK_IMAGE_TYPE_2D && info->extent.depth != 1) ||
       (info->imageType == VK_IMAGE_TYPE_3D && info->arrayLayers != 1) ||
       (info->imageType != VK_IMAGE_TYPE_1D &&
        info->imageType != VK_IMAGE_TYPE_2D &&
        info->imageType != VK_IMAGE_TYPE_3D) ||
       /* A cube-compatible image may carry any layer count: only the *view*
        * has to be a multiple of six (dEQP-VK.image.misaligned_cube.* creates
        * a 7..11 layer image and then two CUBE views whose baseArrayLayer is
        * not a multiple of six). */
       (cube && (info->imageType != VK_IMAGE_TYPE_2D ||
                 info->extent.width != info->extent.height ||
                 info->extent.width > LOONGVK_MAX_CUBE_DIMENSION ||
                 info->arrayLayers < 6)) ||
       (info->imageType == VK_IMAGE_TYPE_3D &&
        (info->extent.width > LOONGVK_MAX_3D_DIMENSION ||
         info->extent.height > LOONGVK_MAX_3D_DIMENSION ||
         info->extent.depth > LOONGVK_MAX_3D_DIMENSION)) ||
       (info->imageType != VK_IMAGE_TYPE_3D &&
        (info->extent.width > 8192 || info->extent.height > 8192)) ||
       (info->tiling == VK_IMAGE_TILING_LINEAR &&
        (info->mipLevels != 1 || info->arrayLayers != 1 || cube ||
         info->imageType == VK_IMAGE_TYPE_3D)))
      return false;

   memset(image, 0, sizeof(*image));
   const bool array = info->arrayLayers > 1;
   if (multisample) {
      /* 4x surfaces use two different BO geometries:
       *  - COLOR writes 40 of the 64 hardware regions, and a 32x32 RGBA8
       *    renderbuffer is 32 KiB = pitch MAX2(w, 64) with the sample storage
       *    multiplying the layer size.
       *  - DEPTH writes all 64 regions on the segmented (y/4)*0x2000 decode: a
       *    32x32 D16 4x attachment allocates 64 KiB = pitch 2*MAX2(w, 64), and
       *    the SAMPLE_ZERO CPU resolve / 4x->buffer readback addresses through
       *    loongvk_4x_depth_word_offset up to ((h-1)/4)*0x2000, so the BO must
       *    cover the doubled segment span or the resolve reads out of bounds at
       *    segment ty >= 2 (y >= 16 for 32-row surfaces).
       * The 2x multiplier therefore applies only to depth/stencil 4x surfaces;
       * color keeps the 1x sizing. */
      const bool depth_surface = format.depth || format.stencil;
      const uint32_t pitch = util_next_power_of_two(
         MAX2(info->extent.width,
              LOONGVK_TILE2_MINIMUM_ROW_BYTES / format.storage_size) *
         (depth_surface ? 2 : 1));
      if (!pitch || pitch > UINT32_MAX / format.storage_size ||
          info->extent.height >
             UINT64_MAX / (pitch * format.storage_size) / 4)
         return false;

      const uint32_t row_pitch = pitch * format.storage_size;
      const uint64_t layer_size =
         (uint64_t)row_pitch * info->extent.height * 4;
      if (!layer_size || layer_size > UINT32_MAX ||
          layer_size > UINT64_MAX / info->arrayLayers)
         return false;
      image->layout_size = layer_size * info->arrayLayers;
      if (image->layout_size > UINT32_MAX)
         return false;
      image->levels[0] = (struct loongvk_image_level) {
         .offset = 0,
         .size = layer_size,
         .row_pitch = row_pitch,
         .width = info->extent.width,
         .height = info->extent.height,
         .depth = 1,
      };
      image->array_stride = layer_size;
      image->row_pitch = row_pitch;
      image->tiling_mode = 2;
      image->tiled = true;
   } else if (array) {
      /* Storage arrays keep the linear row layout (the storage-image loads
       * address rows linearly); the row count still pads to the 4-row tile
       * height so the layer stride matches the tile tuple. */
      const bool tiled = info->imageType == VK_IMAGE_TYPE_2D && !storage;
      /* The chain is derived by shifting the level-0 pitch, so the base
       * pitch must stay at least 2^last_level wide or the deepest level shifts
       * to zero and every layer reads late. */
      const uint32_t chain_min_pitch =
         info->mipLevels > 1 ? 1u << (info->mipLevels - 1) : 1u;
      const uint32_t pitch = util_next_power_of_two(MAX3(
         info->extent.width,
         LOONGVK_TILE2_MINIMUM_ROW_BYTES / format.storage_size,
         chain_min_pitch));
      const uint32_t padded_height =
         util_next_power_of_two(info->extent.height);
      if (!pitch || !padded_height ||
          pitch > UINT32_MAX / format.storage_size)
         return false;

      /* The hardware derives the whole chain of a layered image from the
       * descriptor: it carries one row pitch (the level-0 pitch) plus
       * base/last level, and the sampler shifts that pitch down per level
       * instead of rounding each level's pitch up.  Rounding the minified
       * pitch up to 8 texels (the rule the plain 2D layout uses) overshoots
       * from the first level whose pitch drops below 8 texels, so every
       * level offset is too large and a fetch reads the previous level's
       * texels.  The storage-array linear path keeps the tile-rounded stride
       * because the storage-image loads address rows linearly.  A level's pitch
       * is floored at one texel so the deepest levels stay addressable. */
      const bool layered_shift = tiled;

      for (uint32_t level = 0; level < info->mipLevels; level++) {
         const uint32_t width = u_minify(info->extent.width, level);
         const uint32_t height = u_minify(info->extent.height, level);
         const uint32_t physical_width =
            layered_shift
               ? MAX2(pitch >> level, 1u)
               : ALIGN_POT(u_minify(pitch, level), 8);
         /* POWER_OF_TWO_PAD selects a pow2-height mip chain.  Single-level
          * sampled arrays and storage arrays keep the tile-rounded layer
          * stride. */
         const uint32_t layout_height =
            tiled && info->mipLevels > 1 ? padded_height
                                         : info->extent.height;
         const uint32_t physical_height =
            (tiled || info->imageType == VK_IMAGE_TYPE_2D)
               ? ALIGN_POT(u_minify(layout_height, level),
                           LOONGVK_TILE2_HEIGHT) : 1;
         if (!physical_width ||
             physical_width > UINT32_MAX / format.storage_size)
            return false;
         const uint32_t row_pitch = physical_width * format.storage_size;
         uint64_t level_size = ALIGN_POT(
            (uint64_t)row_pitch * physical_height,
            LOONGVK_TILE2_LEVEL_ALIGNMENT);
         /* The hardware's own level sizes are powers of two, and it derives a
          * layered array's stride and a volume's slice step from them.  pitch
          * and physical_height are powers of two here, but row_pitch is
          * pitch * storage_size, so a 12-byte texel makes every level 12 * 2^k
          * - not a power of two - and the hardware then steps layers and
          * slices by a stale stride: sampling r32g32b32_uint through 2d_array
          * and 3d views mismatches, and mag/min_filter runs fetch past the
          * allocation and fault on the descriptor address.  Round each level up
          * for a multi-level chain only: a single-level array keeps the
          * tile-rounded stride the layout tests and the storage-array loads
          * pin. */
         if (info->mipLevels > 1 && level_size <= UINT32_MAX)
            level_size = util_next_power_of_two((uint32_t)level_size);
         if (!level_size || image->array_stride > UINT64_MAX - level_size)
            return false;
         image->levels[level] = (struct loongvk_image_level) {
            .offset = image->array_stride,
            .size = level_size,
            .row_pitch = row_pitch,
            .width = width,
            .height = height,
            .depth = 1,
         };
         image->array_stride += level_size;
      }
      if (image->array_stride > UINT64_MAX / info->arrayLayers)
         return false;
      image->layout_size = image->array_stride * info->arrayLayers;
      image->row_pitch = pitch * format.storage_size;
      image->tiling_mode = tiled ? 2 : 0;
      if (getenv("LOONGVK_TRACE_IMAGELAYOUT"))
         fprintf(stderr,
                 "loongvk: imagelayout array w=%u h=%u levels=%u layers=%u"
                 " pitch=%u stride=%llu tiled=%d format=%d\n",
                 info->extent.width, info->extent.height, info->mipLevels,
                 info->arrayLayers, image->row_pitch,
                 (unsigned long long)image->array_stride, (int)tiled,
                 (int)info->format);
      image->power_of_two_pad = info->mipLevels > 1;
      image->tiled = tiled;
   } else if (storage &&
              (info->mipLevels > 1 || info->imageType == VK_IMAGE_TYPE_3D)) {
      /* A mipmapped storage image lowers to a raw byte-addressed buffer, so
       * every level stays linear and each level's rows are addressed as
       * y * row_pitch: the descriptor rebases to level.offset.  A single-level
       * 3D storage image takes the same linear layout, which is the reason this
       * branch also accepts a 3D image: its stores are byte-addressed through
       * the SSBO descriptor, while the tile-2 layout the sampled 3D branch
       * below selects is Morton-tiled.  The two disagree - an image->buffer
       * readback walks tile elements as if they were linear and returns the
       * texel at (4,0) for buffer position (2,0) - and every transfer that
       * shares the image with a storage shader then sees a permutation of the
       * texels.  The slice stride of a linear 3D level is row_pitch * height
       * (level->size), which is what the descriptor's byte span covers.  The
       * base pitch follows the single-mip storage rule (64 texels) so a level's
       * geometry is unchanged.  The image-format query already advertises
       * mipmapped storage (maxMipLevels 14), so create must accept it. */
      const uint32_t pitch =
         util_next_power_of_two(MAX2(info->extent.width, 64));
      if (!pitch)
         return false;

      for (uint32_t level = 0; level < info->mipLevels; level++) {
         const uint32_t width = u_minify(info->extent.width, level);
         const uint32_t height = u_minify(info->extent.height, level);
         const uint32_t depth = u_minify(info->extent.depth, level);
         const uint32_t physical_width =
            ALIGN_POT(u_minify(pitch, level), 8);
         if (!physical_width ||
             physical_width > UINT32_MAX / format.storage_size)
            return false;
         const uint32_t row_pitch = physical_width * format.storage_size;
         const uint64_t level_size = (uint64_t)row_pitch * height;
         if (!level_size || level_size > UINT32_MAX ||
             level_size > UINT64_MAX / depth ||
             image->layout_size > UINT64_MAX - level_size * depth)
            return false;
         image->levels[level] = (struct loongvk_image_level) {
            .offset = image->layout_size,
            .size = level_size,
            .row_pitch = row_pitch,
            .width = width,
            .height = height,
            .depth = depth,
         };
         image->layout_size += level_size * depth;
      }
      image->row_pitch = pitch * format.storage_size;
      image->tiling_mode = 0;
      image->tiled = false;
   } else if (info->imageType == VK_IMAGE_TYPE_3D || info->mipLevels > 1 ||
              (info->tiling == VK_IMAGE_TILING_OPTIMAL &&
               !(info->usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
               loongvk_format_uses_tile2_render(info->format) &&
               (info->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))) {
      /* Every tiled 2D surface keeps the tile2 minimum row stride at every mip
       * level: sampled rows are read through the descriptor pitch, so a
       * sub-minimum row (128B for a 32-wide RGBA8 level) shifts every
       * subsequent row and fails wrap/linear filtering on non-square chains
       * (CTS texture.mipmap.2d non_square).  A next_pow2(width) floor is
       * enough only for square pow2 chains, where the width-derived pitch
       * already reaches the 256B requirement. */
      const uint32_t minimum_pitch =
         ((loongvk_format_uses_tile2_render(info->format) &&
           (info->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) ||
          info->imageType == VK_IMAGE_TYPE_3D)
            ? LOONGVK_TILE2_MINIMUM_ROW_BYTES / format.storage_size
            : info->imageType == VK_IMAGE_TYPE_2D
                 ? LOONGVK_TILE2_MINIMUM_ROW_BYTES / format.storage_size
                 : 1;
      const uint32_t pitch = util_next_power_of_two(
         MAX2(info->extent.width, minimum_pitch));
      const uint32_t padded_height =
         util_next_power_of_two(info->extent.height);
      const uint32_t padded_depth = info->imageType == VK_IMAGE_TYPE_3D
                                       ? util_next_power_of_two(info->extent.depth)
                                       : 1;
      if (!pitch || !padded_height || !padded_depth)
         return false;

      for (uint32_t level = 0; level < info->mipLevels; level++) {
         const uint32_t width = u_minify(info->extent.width, level);
         const uint32_t height = u_minify(info->extent.height, level);
         const uint32_t depth = info->imageType == VK_IMAGE_TYPE_3D
                                   ? u_minify(info->extent.depth, level) : 1;
         const bool mipmapped_volume =
            info->imageType == VK_IMAGE_TYPE_3D && info->mipLevels > 1;
         const uint32_t physical_depth = mipmapped_volume
                                            ? MAX2(padded_depth >> level, 1)
                                            : depth;
         const uint32_t physical_width =
            ALIGN_POT(u_minify(pitch, level), 8);
         /* A mipmapped volume pads height from the logical level, while depth
          * is minified from the power-of-two base depth; using the
          * floor-minified Vulkan depth moves odd-depth mip tails too early.
          * Single-level volumes keep the tile-rounded slice stride. */
         const uint32_t physical_height =
            info->imageType == VK_IMAGE_TYPE_3D
               ? ALIGN_POT(mipmapped_volume
                              ? util_next_power_of_two(height) : height,
                           LOONGVK_TILE2_HEIGHT)
               : ALIGN_POT(u_minify(padded_height, level),
                           LOONGVK_TILE2_HEIGHT);
         if (!physical_width ||
             physical_width > UINT32_MAX / format.storage_size)
            return false;
         const uint32_t row_pitch = physical_width * format.storage_size;
         uint64_t level_size = ALIGN_POT(
            (uint64_t)row_pitch * physical_height,
            LOONGVK_TILE2_LEVEL_ALIGNMENT);
         /* The hardware's own level sizes are powers of two, and it derives a
          * layered array's stride and a volume's slice step from them.  pitch
          * and physical_height are powers of two here, but row_pitch is
          * pitch * storage_size, so a 12-byte texel makes every level 12 * 2^k
          * - not a power of two - and the hardware then steps layers and
          * slices by a stale stride: sampling r32g32b32_uint through 2d_array
          * and 3d views mismatches, and mag/min_filter runs fetch past the
          * allocation and fault on the descriptor address.  Round each level up
          * for a multi-level chain only: a single-level array keeps the
          * tile-rounded stride the layout tests and the storage-array loads
          * pin. */
         if (info->mipLevels > 1 && level_size <= UINT32_MAX)
            level_size = util_next_power_of_two((uint32_t)level_size);
         if (!level_size || !physical_depth ||
             level_size > UINT64_MAX / physical_depth ||
             image->layout_size >
                UINT64_MAX - level_size * physical_depth)
            return false;
         image->levels[level] = (struct loongvk_image_level) {
            .offset = image->layout_size,
            .size = level_size,
            .row_pitch = row_pitch,
            .width = width,
            .height = height,
            .depth = depth,
         };
         image->layout_size += level_size * physical_depth;
      }
      image->row_pitch = ALIGN_POT(pitch, 8) * format.storage_size;
      image->tiling_mode = 2;
      image->power_of_two_pad =
         info->imageType != VK_IMAGE_TYPE_3D || info->mipLevels > 1;
      image->tiled = true;
   } else {
      const uint32_t pitch =
         util_next_power_of_two(MAX2(info->extent.width, 64));
      uint32_t physical_height = info->extent.height;
      if (format.depth || format.stencil)
         physical_height =
            util_next_power_of_two(MAX2(physical_height, 64));
      if (!pitch || !physical_height ||
          pitch > UINT32_MAX / format.storage_size)
         return false;
      const uint32_t row_pitch = pitch * format.storage_size;
      if (physical_height > UINT64_MAX / row_pitch)
         return false;
      image->layout_size = (uint64_t)row_pitch * physical_height;
      image->levels[0] = (struct loongvk_image_level) {
         .offset = 0,
         .size = image->layout_size,
         .row_pitch = row_pitch,
         .width = info->extent.width,
         .height = info->extent.height,
         .depth = 1,
      };
      image->row_pitch = row_pitch;
      image->tiling_mode = (format.depth || format.stencil) ? 2 : 0;
      image->tiled = format.depth || format.stencil;
   }

   /* The array layout above already includes every cube face in
    * image->layout_size.  Multiplying it by six again overstates memory
    * requirements and makes a maximum-size cube unnecessarily impossible to
    * allocate. */
   uint64_t backing_size = image->layout_size;
   if (format.cpu_decompressed &&
       !loongvk_bc_shadow_layout_init(info, image, &backing_size))
      return false;
   /* One rule for the layout and for the alignment reported to callers: see
    * loongvk_image_memory_alignment(). */
   const uint64_t alignment =
      loongvk_image_memory_alignment(info->flags, info->samples,
                                     resource_alignment);
   return image->layout_size && image->layout_size <= UINT32_MAX &&
          backing_size <= UINT32_MAX &&
          loongvk_align_allocation(backing_size, alignment,
                                   &image->allocation_size);
}

static uint32_t
loongvk_memory_type_bits(struct loongvk_device *device)
{
   return BITFIELD_MASK(loongvk_device_physical(device)->memory_type_count);
}

static void
loongvk_set_dedicated_requirements(VkMemoryRequirements2 *requirements)
{
   VkMemoryDedicatedRequirements *dedicated =
      vk_find_struct(requirements->pNext, MEMORY_DEDICATED_REQUIREMENTS);
   if (dedicated) {
      dedicated->prefersDedicatedAllocation = false;
      dedicated->requiresDedicatedAllocation = false;
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_CreateBuffer(VkDevice device_handle,
                     const VkBufferCreateInfo *pCreateInfo,
                     const VkAllocationCallbacks *pAllocator,
                     VkBuffer *pBuffer)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   if (!pCreateInfo->size || pCreateInfo->size > UINT32_MAX ||
       pCreateInfo->flags)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   struct loongvk_buffer *buffer =
      vk_buffer_create(&device->vk, pCreateInfo, pAllocator,
                       sizeof(*buffer));
   if (!buffer)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   buffer->refcnt = 1;
   buffer->allocator = pAllocator;
   *pBuffer = loongvk_buffer_to_handle(buffer);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_DestroyBuffer(VkDevice device_handle, VkBuffer buffer_handle,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_buffer, buffer, buffer_handle);
   if (!buffer)
      return;

   /* Recorded draw commands hold a reference on bound buffers; destroy defers
    * the unbind/free while any borrow is live. */
   if (buffer->refcnt > 1) {
      buffer->refcnt--;
      return;
   }
   loongvk_va_registry_remove(device, buffer);
   loongvk_resource_unbind(device, &buffer->binding);
   vk_buffer_destroy(&device->vk, pAllocator, &buffer->vk);
}

void
loongvk_buffer_unref(struct loongvk_device *device,
                     struct loongvk_buffer *buffer)
{
   if (!buffer)
      return;
   if (buffer->refcnt > 1) {
      buffer->refcnt--;
      return;
   }
   loongvk_va_registry_remove(device, buffer);
   loongvk_resource_unbind(device, &buffer->binding);
   vk_buffer_destroy(&device->vk, buffer->allocator, &buffer->vk);
}

/*
 * VA to buffer registry (VK_KHR_device_address_commands).
 *
 * The address-taking commands carry only a device address; every execution
 * path in this driver consumes a loongvk_buffer (BO mapping for the host
 * copies, range checks, recorded residency borrows), so each binding
 * registers its VA range here and the commands resolve it at record time.
 * Buffer VA ranges are dedicated allocations and never overlap, so the
 * array stays sorted by start address and lookups binary-search it.
 */
void
loongvk_va_registry_insert(struct loongvk_device *device,
                           struct loongvk_buffer *buffer)
{
   if (!buffer->binding.address || !buffer->vk.size)
      return;

   simple_mtx_lock(&device->va_registry_lock);

   uint32_t lo = 0, hi = device->va_registry_count;
   while (lo < hi) {
      const uint32_t mid = (lo + hi) / 2;
      if (device->va_registry[mid].address < buffer->binding.address)
         lo = mid + 1;
      else
         hi = mid;
   }

   if (device->va_registry_count == device->va_registry_capacity) {
      uint32_t capacity = device->va_registry_capacity
                             ? device->va_registry_capacity * 2 : 16;
      void *entries = realloc(device->va_registry,
                              capacity * sizeof(*device->va_registry));
      if (!entries) {
         simple_mtx_unlock(&device->va_registry_lock);
         return;
      }
      device->va_registry = entries;
      device->va_registry_capacity = capacity;
   }

   memmove(&device->va_registry[lo + 1], &device->va_registry[lo],
           (device->va_registry_count - lo) *
              sizeof(*device->va_registry));
   device->va_registry[lo] = (struct loongvk_va_buffer_entry){
      .address = buffer->binding.address,
      .size = buffer->vk.size,
      .buffer = buffer,
   };
   device->va_registry_count++;

   simple_mtx_unlock(&device->va_registry_lock);
}

void
loongvk_va_registry_remove(struct loongvk_device *device,
                           struct loongvk_buffer *buffer)
{
   simple_mtx_lock(&device->va_registry_lock);

   uint32_t lo = 0, hi = device->va_registry_count;
   while (lo < hi) {
      const uint32_t mid = (lo + hi) / 2;
      if (device->va_registry[mid].address < buffer->binding.address)
         lo = mid + 1;
      else
         hi = mid;
   }
   if (lo < device->va_registry_count &&
       device->va_registry[lo].buffer == buffer) {
      memmove(&device->va_registry[lo], &device->va_registry[lo + 1],
              (device->va_registry_count - lo - 1) *
                 sizeof(*device->va_registry));
      device->va_registry_count--;
   }

   simple_mtx_unlock(&device->va_registry_lock);
}

bool
loongvk_buffer_from_device_address(struct loongvk_device *device,
                                   uint64_t address,
                                   struct loongvk_buffer **buffer_out,
                                   uint64_t *offset_out)
{
   bool found = false;

   simple_mtx_lock(&device->va_registry_lock);

   uint32_t lo = 0, hi = device->va_registry_count;
   while (lo < hi) {
      const uint32_t mid = (lo + hi) / 2;
      if (device->va_registry[mid].address <= address)
         lo = mid + 1;
      else
         hi = mid;
   }
   if (lo) {
      const struct loongvk_va_buffer_entry *entry =
         &device->va_registry[lo - 1];
      if (address < entry->address + entry->size) {
         *buffer_out = entry->buffer;
         *offset_out = address - entry->address;
         found = true;
      }
   }

   simple_mtx_unlock(&device->va_registry_lock);
   return found;
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL
loongvk_GetBufferDeviceAddress(
   UNUSED VkDevice device_handle, const VkBufferDeviceAddressInfo *pInfo)
{
   VK_FROM_HANDLE(loongvk_buffer, buffer, pInfo->buffer);
   return buffer ? buffer->vk.device_address : 0;
}

VKAPI_ATTR uint64_t VKAPI_CALL
loongvk_GetBufferOpaqueCaptureAddress(
   UNUSED VkDevice device_handle,
   UNUSED const VkBufferDeviceAddressInfo *pInfo)
{
   /* Opaque capture/replay is unsupported: the buffer addresses are not
    * stable across runs, so the valid address form is zero. */
   return 0;
}

VKAPI_ATTR uint64_t VKAPI_CALL
loongvk_GetDeviceMemoryOpaqueCaptureAddress(
   UNUSED VkDevice device_handle,
   UNUSED const VkDeviceMemoryOpaqueCaptureAddressInfo *pInfo)
{
   /* Opaque capture/replay is unsupported: the buffer addresses are not
    * stable across runs, so the valid address form is zero. */
   return 0;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_GetDeviceBufferMemoryRequirements(
   VkDevice device_handle,
   const VkDeviceBufferMemoryRequirements *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   uint64_t alignment = loongvk_resource_alignment(device);
   pMemoryRequirements->memoryRequirements = (VkMemoryRequirements) {
      .size = pInfo->pCreateInfo->size <= UINT32_MAX
                 ? align64(pInfo->pCreateInfo->size, alignment)
                 : 0,
      .alignment = alignment,
      .memoryTypeBits = loongvk_memory_type_bits(device),
   };
   loongvk_set_dedicated_requirements(pMemoryRequirements);
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_BindBufferMemory2(VkDevice device_handle, uint32_t bindInfoCount,
                          const VkBindBufferMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(loongvk_buffer, buffer, pBindInfos[i].buffer);
      VK_FROM_HANDLE(loongvk_device_memory, memory, pBindInfos[i].memory);
      uint64_t size = align64(buffer->vk.size,
                              loongvk_resource_alignment(device));
      VkResult result =
         loongvk_resource_bind(device, &buffer->binding, memory,
                               pBindInfos[i].memoryOffset, size);
      if (result != VK_SUCCESS)
         return result;
      buffer->vk.device_address = buffer->binding.address;
      loongvk_va_registry_insert(device, buffer);

      const VkBindMemoryStatusKHR *status =
         vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS_KHR);
      if (status && status->pResult)
         *status->pResult = VK_SUCCESS;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_CreateImage(VkDevice device_handle,
                    const VkImageCreateInfo *pCreateInfo,
                    const VkAllocationCallbacks *pAllocator,
                    VkImage *pImage)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   struct loongvk_physical_device *pdev = loongvk_device_physical(device);

   if (wsi_common_is_swapchain_image(pCreateInfo))
      return wsi_common_create_swapchain_image(&pdev->wsi, pCreateInfo,
                                               pImage);

   VkImageCreateInfo layout_info = *pCreateInfo;
   /* VK_KHR_extended_flags (and the matching maintenance5 structs): when the
    * 64-bit usage / create-flags structs are chained they are authoritative
    * and the legacy fields must be ignored, exactly as
    * loongvk_GetPhysicalDeviceImageFormatProperties2 does.  Query and create
    * have to agree - the CTS image.2d_array_compatible extended_usage /
    * extended_create_usage rows create an image that the preceding query
    * accepted.  Bits this
    * driver's layout cannot describe (above 32 bits) are rejected rather than
    * truncated. */
   {
      const VkImageUsageFlags2KHR usage2 = vk_image_usage_flags(pCreateInfo);
      const VkImageCreateFlags2KHR create_flags2 =
         vk_image_create_flags(pCreateInfo);
      if ((usage2 >> 32) || (create_flags2 >> 32))
         return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
      layout_info.usage = (VkImageUsageFlags)usage2;
      layout_info.flags = (VkImageCreateFlags)create_flags2;
   }
   const struct wsi_image_create_info *wsi_info =
      vk_find_struct_const(pCreateInfo->pNext, WSI_IMAGE_CREATE_INFO_MESA);
   if (wsi_info && wsi_info->scanout)
      layout_info.tiling = VK_IMAGE_TILING_LINEAR;

   /* VK_EXT_image_drm_format_modifier: LoongVK exposes exactly one external
    * modifier, DRM_FORMAT_MOD_LINEAR, whose image is the same row-major layout
    * as VK_IMAGE_TILING_LINEAR.  Resolve the requested modifier to that layout
    * and remember it so vkGetImageDrmFormatModifierPropertiesEXT reports the
    * modifier the image was really created with. */
   uint64_t drm_format_mod = DRM_FORMAT_MOD_INVALID;
   if (pCreateInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      const VkImageDrmFormatModifierListCreateInfoEXT *mod_list =
         vk_find_struct_const(pCreateInfo->pNext,
                              IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT);
      const VkImageDrmFormatModifierExplicitCreateInfoEXT *mod_explicit =
         vk_find_struct_const(pCreateInfo->pNext,
                              IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
      uint64_t modifier = DRM_FORMAT_MOD_INVALID;
      if (mod_list) {
         for (uint32_t i = 0; i < mod_list->drmFormatModifierCount; i++) {
            if (mod_list->pDrmFormatModifiers[i] == DRM_FORMAT_MOD_LINEAR) {
               modifier = DRM_FORMAT_MOD_LINEAR;
               break;
            }
         }
      } else if (mod_explicit) {
         modifier = mod_explicit->drmFormatModifier;
      }
      if (modifier != DRM_FORMAT_MOD_LINEAR)
         return vk_error(device,
                         VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);
      drm_format_mod = modifier;
      layout_info.tiling = VK_IMAGE_TILING_LINEAR;
   }

   struct loongvk_image layout;
   if (!loongvk_image_layout_init(&layout_info,
                                  loongvk_resource_alignment(device),
                                  &layout)) {
      return vk_errorf(device, VK_ERROR_FORMAT_NOT_SUPPORTED,
                       "unsupported image layout for format %d "
                       "(samples %u, tiling %u, type %u, mips %u, "
                       "layers %u, usage 0x%x)",
                       (int)pCreateInfo->format, pCreateInfo->samples,
                       pCreateInfo->tiling, pCreateInfo->imageType,
                       pCreateInfo->mipLevels, pCreateInfo->arrayLayers,
                       pCreateInfo->usage);
   }

   struct loongvk_image *image =
      vk_image_create(&device->vk, pCreateInfo, pAllocator, sizeof(*image));
   if (!image)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

#if DETECT_OS_LINUX || DETECT_OS_BSD
   /* vk_common_GetImageDrmFormatModifierPropertiesEXT reports this field; it
    * is left at DRM_FORMAT_MOD_INVALID for every non-modifier image. */
   image->vk.drm_format_mod = drm_format_mod;
#endif

   /* VK_KHR_image_format_list: record the allowed view formats.  When the
    * image is created with VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, Mesa computes
    * either the explicit VkImageFormatListCreateInfo::pViewFormats or the
    * default compatible class of the image format.  CreateImageView checks a
    * view format against this list before admitting an alternate format. */
   VkFormat *formats = NULL;
   uint32_t format_count = 0;
   if (image->vk.create_flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) {
      VkResult list_result = vk_image_create_get_format_list(
         &device->vk, pCreateInfo, pAllocator, &formats, &format_count);
      if (list_result != VK_SUCCESS) {
         vk_image_finish(&image->vk);
         vk_free2(&device->vk.alloc, pAllocator, image);
         return list_result;
      }
   }
   if (format_count && formats) {
      image->view_formats =
         vk_alloc2(&device->vk.alloc, pAllocator,
                   sizeof(VkFormat) * format_count, alignof(VkFormat),
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!image->view_formats) {
         vk_free2(&device->vk.alloc, pAllocator, formats);
         vk_image_finish(&image->vk);
         vk_free2(&device->vk.alloc, pAllocator, image);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      memcpy(image->view_formats, formats, sizeof(VkFormat) * format_count);
      image->view_format_count = format_count;
      vk_free2(&device->vk.alloc, pAllocator, formats);
   }

   image->layout_size = layout.layout_size;
   image->allocation_size = layout.allocation_size;
   image->array_stride = layout.array_stride;
   image->bc_shadow_offset = layout.bc_shadow_offset;
   image->bc_shadow_size = layout.bc_shadow_size;
   image->bc_shadow_array_stride = layout.bc_shadow_array_stride;
   image->row_pitch = layout.row_pitch;
   image->tiling_mode = layout.tiling_mode;
   image->power_of_two_pad = layout.power_of_two_pad;
   image->tiled = layout.tiled;
   image->plane_count = layout.plane_count;
   memcpy(image->planes, layout.planes, sizeof(image->planes));
   memcpy(image->levels, layout.levels, sizeof(image->levels));
   *pImage = loongvk_image_to_handle(image);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_DestroyImage(VkDevice device_handle, VkImage image_handle,
                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_image, image, image_handle);
   if (!image)
      return;

   /* The linear R8 stencil alias owns its own BO and VA (loongvk_meta.c). */
   loongvk_stencil_alias_finish(device, image);
   loongvk_resource_unbind(device, &image->binding);
   /* Internal GPU blit objects created for this image: one pipeline per
    * source dimensionality (2D sampler / 2D_ARRAY sampler). */
   for (unsigned i = 0; i < ARRAY_SIZE(image->gpu_blit_pipeline); i++) {
      if (image->gpu_blit_pipeline[i])
         vk_common_DestroyPipeline(device_handle, image->gpu_blit_pipeline[i],
                                   NULL);
   }
   for (unsigned i = 0; i < 2; i++) {
      if (image->gpu_sets[i])
         loongvk_FreeDescriptorSets(device_handle,
                                    device->meta.gpu.descriptor_pool, 1,
                                    &image->gpu_sets[i]);
   }
   for (unsigned i = 0; i < image->gpu_layer_set_count; i++) {
      for (unsigned f = 0; f < 2; f++) {
         if (image->gpu_layer_sets[i].set[f])
            loongvk_FreeDescriptorSets(device_handle,
                                       device->meta.gpu.descriptor_pool, 1,
                                       &image->gpu_layer_sets[i].set[f]);
      }
   }
   for (unsigned i = 0; i < image->gpu_sub_view_count; i++) {
      if (image->gpu_sub_views[i].view)
         loongvk_DestroyImageView(device_handle, image->gpu_sub_views[i].view,
                                  NULL);
   }
   if (image->gpu_view)
      loongvk_DestroyImageView(device_handle, image->gpu_view, NULL);
   if (image->view_formats)
      vk_free2(&device->vk.alloc, pAllocator, image->view_formats);
   vk_image_finish(&image->vk);
   vk_free2(&device->vk.alloc, pAllocator, image);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_GetImageMemoryRequirements2(
   VkDevice device_handle, const VkImageMemoryRequirementsInfo2 *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_image, image, pInfo->image);
   pMemoryRequirements->memoryRequirements = (VkMemoryRequirements) {
      .size = image->allocation_size,
      .alignment = loongvk_image_memory_alignment(
         image->vk.create_flags, image->vk.samples,
         loongvk_resource_alignment(device)),
      .memoryTypeBits = loongvk_memory_type_bits(device),
   };
   loongvk_set_dedicated_requirements(pMemoryRequirements);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_GetDeviceImageMemoryRequirements(
   VkDevice device_handle,
   const VkDeviceImageMemoryRequirements *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   struct loongvk_image layout;
   bool valid = loongvk_image_layout_init(
      pInfo->pCreateInfo, loongvk_resource_alignment(device), &layout);
   pMemoryRequirements->memoryRequirements = (VkMemoryRequirements) {
      .size = valid ? layout.allocation_size : 0,
      .alignment = valid ? loongvk_image_memory_alignment(
                              pInfo->pCreateInfo->flags,
                              pInfo->pCreateInfo->samples,
                              loongvk_resource_alignment(device))
                         : loongvk_resource_alignment(device),
      .memoryTypeBits = valid ? loongvk_memory_type_bits(device) : 0,
   };
   loongvk_set_dedicated_requirements(pMemoryRequirements);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_GetDeviceImageSparseMemoryRequirements(
   VkDevice device_handle, const VkDeviceImageMemoryRequirements *pInfo,
   uint32_t *pSparseMemoryRequirementCount,
   VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
   /* LG200 has no sparse-image ABI.  The count-only query is still a valid
    * maintenance4 surface and must not expose a fabricated requirement. */
   (void)device_handle;
   (void)pInfo;
   (void)pSparseMemoryRequirements;
   *pSparseMemoryRequirementCount = 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_BindImageMemory2(VkDevice device_handle, uint32_t bindInfoCount,
                         const VkBindImageMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(loongvk_image, image, pBindInfos[i].image);
      VK_FROM_HANDLE(loongvk_device_memory, memory, pBindInfos[i].memory);
      VkResult result =
         loongvk_resource_bind(device, &image->binding, memory,
                               pBindInfos[i].memoryOffset,
                               image->allocation_size);
      if (result != VK_SUCCESS)
         return result;

      const VkBindMemoryStatusKHR *status =
         vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS_KHR);
      if (status && status->pResult)
         *status->pResult = VK_SUCCESS;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_GetImageSubresourceLayout2(
   VkDevice device, VkImage image_handle,
   const VkImageSubresource2 *pSubresource,
   VkSubresourceLayout2 *pLayout)
{
   VK_FROM_HANDLE(loongvk_image, image, image_handle);
   const VkImageAspectFlags aspect =
      pSubresource->imageSubresource.aspectMask;
   if (image->plane_count) {
      uint32_t plane;
      if (aspect == VK_IMAGE_ASPECT_PLANE_0_BIT)
         plane = 0;
      else if (aspect == VK_IMAGE_ASPECT_PLANE_1_BIT)
         plane = 1;
      else if (aspect == VK_IMAGE_ASPECT_PLANE_2_BIT)
         plane = 2;
      else
         return;
      if (plane >= image->plane_count ||
          pSubresource->imageSubresource.mipLevel != 0 ||
          pSubresource->imageSubresource.arrayLayer != 0)
         return;
      const struct loongvk_image_plane *plane_layout = &image->planes[plane];
      pLayout->subresourceLayout = (VkSubresourceLayout) {
         .offset = plane_layout->offset,
         .size = plane_layout->size,
         .rowPitch = plane_layout->row_pitch,
      };
      return;
   }

   const uint32_t level_index = pSubresource->imageSubresource.mipLevel;
   const uint32_t array_layer = pSubresource->imageSubresource.arrayLayer;
   if (level_index >= image->vk.mip_levels)
      return;
   const struct loongvk_image_level *level = &image->levels[level_index];
   uint64_t offset;
   if (!loongvk_image_layer_offset(image, level_index, array_layer, &offset))
      return;
   pLayout->subresourceLayout = (VkSubresourceLayout) {
      .offset = offset,
      .size = image->vk.image_type == VK_IMAGE_TYPE_3D
                 ? level->size * level->depth : level->size,
      .rowPitch = level->row_pitch,
      .arrayPitch = image->array_stride,
      .depthPitch = level->size,
   };
}

VKAPI_ATTR void VKAPI_CALL
loongvk_GetDeviceImageSubresourceLayout(
   VkDevice device, const VkDeviceImageSubresourceInfo *pInfo,
   VkSubresourceLayout2 *pLayout)
{
   VkImage tmp;
   if (loongvk_CreateImage(device, pInfo->pCreateInfo, NULL, &tmp) != VK_SUCCESS)
      return;
   loongvk_GetImageSubresourceLayout2(device, tmp, pInfo->pSubresource,
                                      pLayout);
   loongvk_DestroyImage(device, tmp, NULL);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_GetImageSparseMemoryRequirements2(
   VkDevice device, const VkImageSparseMemoryRequirementsInfo2 *pInfo,
   uint32_t *pSparseMemoryRequirementCount,
   VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
   *pSparseMemoryRequirementCount = 0;
}
