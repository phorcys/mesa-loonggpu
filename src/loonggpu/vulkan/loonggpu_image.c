/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Images, image views and samplers.
 *
 * Image creation fixes the layout used by transfers, attachment state and
 * texture descriptors.
 */
#include <string.h>

#include <drm_fourcc.h>

#include "loonggpu_private.h"

#include "lg200_cmd_pack.h"
#include "loong_descriptor.h"
#include "loonggpu_cs_kernarg.h"
#include "loonggpu_etc.h"
#include "loonggpu_format.h"
#include "loonggpu_entrypoints.h"

#include "util/u_math.h"

#include "vk_alloc.h"
#include "vk_format.h"
#include "vk_format_info.h"

static uint64_t image_alignment(struct loonggpu_device *device)
{
   uint64_t page = loonggpu_winsys_info(device->core->ws)->gpu_page_size;
   return page ? page : 4096;
}

/* The hardware's tile-2 image-data class for depth.  The depth unit decodes
 * 4x4 Morton tiles even for a single-level 2D surface, so the allocation and
 * the surface descriptor have to describe that shape: the pitch is the next
 * power of two of the width (with the tile2 minimum row), the row count is
 * padded to the 4-row tile height, and the level is rounded to 256 bytes.
 * This is the layout the frozen prototype (loongvk_resource.c, depth branch)
 * and the Gallium driver (loong_resource.c + loong_resource_tile2_offset)
 * both use; a linear depth surface makes the depth test read wrong texels.
 * Colour images keep their dense row layout. */
#define LOONGGPU_TILE2_HEIGHT 4
#define LOONGGPU_TILE2_LEVEL_ALIGNMENT 256
#define LOONGGPU_TILE2_MIN_ROW_TEXELS 64

static bool
linear_image_is_depth(VkFormat format)
{
   return loonggpu_format_depth_info(format, &(uint8_t){ 0 },
                                     &(uint32_t){ 0 });
}

VkExternalMemoryHandleTypeFlags
loonggpu_image_fd_types(VkFormat format, VkImageTiling tiling)
{
   /* LG200 depth attachments use Morton tiles even in the linear path. */
   if (tiling == VK_IMAGE_TILING_LINEAR && linear_image_is_depth(format))
      return VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
   return LOONGGPU_EXTERNAL_MEMORY_FD_TYPES;
}

static bool
image_backing_block_size(VkFormat format, bool packed_color, uint32_t *bytes)
{
   if (packed_color) {
      *bytes = vk_format_get_blocksize(format);
      return *bytes != 0;
   }
   struct loonggpu_image_format_info info;
   if (loonggpu_decoded_format_info(format, &info)) {
      *bytes = info.block_size;
      return true;
   }
   return loonggpu_format_block_size(format, bytes);
}

static bool
image_uses_color_target(const VkImageCreateInfo *info, bool packed_color)
{
   const VkImageUsageFlags2KHR usage = vk_image_usage_flags(info);
   if (loonggpu_format_is_block_decoded(info->format))
      return false;
   /* Resolve uses a color draw even for a transfer-only destination. */
   return (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
          (!packed_color && (usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) &&
           loonggpu_color_msaa_supported(info->format, info->imageType, info->tiling,
                                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT));
}

uint64_t
loonggpu_linear_color_target_size(uint64_t pitch, uint32_t height)
{
   /* The color unit accesses four-row groups even on a linear surface. */
   return pitch * ALIGN_POT((uint64_t)height, LOONGGPU_TILE2_HEIGHT);
}

/* Layout is fixed at image creation and is available before memory binding. */
static uint64_t
linear_image_pitch(struct loonggpu_device *device,
                   const VkImageCreateInfo *info, bool packed_color)
{
   uint32_t block = 4;
   uint8_t depth_format = 0;
   image_backing_block_size(info->format, packed_color, &block);
   uint64_t pitch = (uint64_t)info->extent.width * block;
   struct loonggpu_image_format_info colour;

   if (loonggpu_format_depth_info(info->format, &depth_format, &block))
      return (uint64_t)util_next_power_of_two(
         MAX2(info->extent.width, LOONGGPU_TILE2_MIN_ROW_TEXELS)) * block;

   if (!loonggpu_format_image_info(info->format, &colour) &&
       !loonggpu_format_is_block_decoded(info->format))
      return ALIGN_POT(pitch, image_alignment(device));

   if (image_uses_color_target(info, packed_color))
      pitch = (uint64_t)util_next_power_of_two(MAX2(info->extent.width, 64)) * block;

   /* Capture the diagnostic override once.  It must never truncate a row. */
   const char *env = getenv("LOONGGPU_TEX_PITCH");
   if (env) {
      char *end;
      long texels = strtol(env, &end, 0);
      if (end != env && !*end && texels >= info->extent.width && texels <= 16383)
         pitch = (uint64_t)texels * block;
   }
   return pitch;
}

/* Rows a tile-2 surface's allocation spans; a colour image keeps its extent. */
static uint32_t
linear_image_rows(VkFormat format, uint32_t height)
{
   return linear_image_is_depth(format) ?
      ALIGN_POT(height, LOONGGPU_TILE2_HEIGHT) : height;
}

static uint64_t
linear_image_level_bytes(VkFormat format, uint64_t pitch, uint32_t height)
{
   uint64_t rows = linear_image_rows(format, height);

   return linear_image_is_depth(format) ?
      ALIGN_POT(pitch * rows, LOONGGPU_TILE2_LEVEL_ALIGNMENT) : pitch * rows;
}

static uint64_t
linear_image_allocation_size(struct loonggpu_device *device, VkFormat format,
                             uint64_t pitch, uint32_t height)
{
   uint64_t rows = linear_image_rows(format, height);

   /* Linear sampled images use their packed row pitch. Round the complete
    * allocation to the VM page, as for depth levels. */
   return ALIGN_POT(pitch * rows, image_alignment(device));
}

bool
loonggpu_storage_image_supported(VkFormat format, VkImageType type,
                                 VkImageTiling tiling)
{
   return (type == VK_IMAGE_TYPE_1D || type == VK_IMAGE_TYPE_2D || type == VK_IMAGE_TYPE_3D) &&
          (tiling == VK_IMAGE_TILING_LINEAR || tiling == VK_IMAGE_TILING_OPTIMAL) &&
          loonggpu_format_image_info(format, &(struct loonggpu_image_format_info){0}) &&
          loonggpu_storage_format_size(format) != 0;
}

VkImageUsageFlags2KHR
loonggpu_image_combined_usage(VkFormat format, VkImageUsageFlags2KHR usage,
                              const void *pNext)
{
   if (!vk_format_has_stencil(format))
      return usage;

   const VkImageStencilUsage2CreateInfoKHR *stencil2 =
      vk_find_struct_const(pNext, IMAGE_STENCIL_USAGE_2_CREATE_INFO_KHR);
   const VkImageStencilUsageCreateInfo *stencil =
      vk_find_struct_const(pNext, IMAGE_STENCIL_USAGE_CREATE_INFO);
   const VkImageUsageFlags2KHR stencil_usage =
      stencil2 ? stencil2->stencilUsage : stencil ? stencil->stencilUsage : usage;
   return usage | stencil_usage;
}

VkImageUsageFlags2KHR
loonggpu_image_backing_usage(VkImageUsageFlags2KHR usage)
{
   /* Feedback loops share the regular attachment and sampled backing.
    * The API usage flag remains on the image and its views. */
   if (!(usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT))
      return usage & ~(VkImageUsageFlags2KHR)VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;

   const VkImageUsageFlags2KHR attachments = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
   const VkImageUsageFlags2KHR backing = usage & ~((VkImageUsageFlags2KHR)VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT);

   /* Transient attachments use regular memory and the same attachment layout. */
   return (backing & ~attachments) ? 0 : backing;
}

bool
loonggpu_color_mips_supported(VkFormat format, VkImageTiling tiling,
                              VkImageUsageFlags2KHR usage)
{
   struct loonggpu_image_format_info color;
   VkImageUsageFlags2KHR supported = VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   if (loonggpu_storage_image_supported(format, VK_IMAGE_TYPE_2D, tiling))
      supported |= VK_IMAGE_USAGE_STORAGE_BIT;
   if (loonggpu_format_color_hardware(format, &(uint8_t){0}))
      supported |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
   return tiling == VK_IMAGE_TILING_OPTIMAL && usage && !(usage & ~supported) &&
          (loonggpu_format_image_info(format, &color) || loonggpu_format_is_block_decoded(format));
}

bool
loonggpu_depth_mips_supported(VkFormat format, VkImageType type, VkImageTiling tiling)
{
   return (type == VK_IMAGE_TYPE_1D || type == VK_IMAGE_TYPE_2D) &&
          tiling == VK_IMAGE_TILING_OPTIMAL && linear_image_is_depth(format);
}

bool
loonggpu_color_arrays_supported(VkFormat format, VkImageType type,
                                 VkImageTiling tiling, VkImageUsageFlags2KHR usage)
{
   const VkImageUsageFlags2KHR transfer = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   if (type == VK_IMAGE_TYPE_1D) {
      const VkImageUsageFlags2KHR storage = VK_IMAGE_USAGE_STORAGE_BIT | transfer;
      return loonggpu_color_mips_supported(format, tiling, usage) ||
             ((usage & VK_IMAGE_USAGE_STORAGE_BIT) && !(usage & ~storage) &&
              loonggpu_storage_image_supported(format, type, tiling));
   }
   return type == VK_IMAGE_TYPE_2D &&
          (loonggpu_color_mips_supported(format, tiling, usage) ||
           (tiling == VK_IMAGE_TILING_LINEAR && usage && !(usage & ~transfer) &&
            loonggpu_format_image_info(format, &(struct loonggpu_image_format_info){0})));
}

bool
loonggpu_cube_compatible_supported(VkFormat format, VkImageType type,
                                  VkImageTiling tiling, VkImageUsageFlags2KHR usage)
{
   return type == VK_IMAGE_TYPE_2D && tiling == VK_IMAGE_TILING_OPTIMAL &&
          (loonggpu_depth_mips_supported(format, type, tiling) ||
           loonggpu_color_arrays_supported(format, type, tiling, usage));
}

bool
loonggpu_color_volume_supported(VkFormat format, VkImageTiling tiling,
                                 VkImageUsageFlags2KHR usage)
{
   const VkImageUsageFlags2KHR linear_storage = VK_IMAGE_USAGE_STORAGE_BIT |
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   if (tiling == VK_IMAGE_TILING_LINEAR && (usage & VK_IMAGE_USAGE_STORAGE_BIT))
      return !(usage & ~linear_storage) && loonggpu_storage_image_supported(format, VK_IMAGE_TYPE_3D, tiling);
   return loonggpu_color_arrays_supported(format, VK_IMAGE_TYPE_2D, tiling, usage);
}

static bool
loonggpu_depth_stencil_input_supported(VkFormat format)
{
   return format == VK_FORMAT_D16_UNORM || format == VK_FORMAT_D32_SFLOAT ||
          format == VK_FORMAT_X8_D24_UNORM_PACK32 ||
          format == VK_FORMAT_S8_UINT ||
          format == VK_FORMAT_D16_UNORM_S8_UINT ||
          format == VK_FORMAT_D24_UNORM_S8_UINT ||
          format == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

bool
loonggpu_input_attachment_supported(VkFormat format, VkImageType type, VkImageTiling tiling)
{
   return tiling == VK_IMAGE_TILING_OPTIMAL &&
          (type == VK_IMAGE_TYPE_1D || type == VK_IMAGE_TYPE_2D || type == VK_IMAGE_TYPE_3D) &&
          (loonggpu_format_color_hardware(format, &(uint8_t){0}) ||
           (type != VK_IMAGE_TYPE_3D && loonggpu_depth_stencil_input_supported(format)));
}

static bool
image_formats_share_backing(VkFormat base, VkFormat view, bool packed_color)
{
   if (packed_color) {
      struct loonggpu_image_format_info view_info;
      return vk_format_get_class_info(base) == vk_format_get_class_info(view) &&
             !loonggpu_format_uses_expanded_color(view) &&
             loonggpu_format_image_info(view, &view_info) &&
             view_info.block_size == vk_format_get_blocksize(base);
   }
   if (base == view)
      return true;
   if (vk_format_get_class_info(base) != vk_format_get_class_info(view))
      return false;
   if (loonggpu_format_is_block_decoded(base))
      return loonggpu_format_is_block_decoded(view);
   if (loonggpu_format_uses_expanded_color(base) ||
       loonggpu_format_uses_expanded_color(view))
      return false;

   struct loonggpu_image_format_info base_info, view_info;
   return loonggpu_format_image_info(base, &base_info) &&
          loonggpu_format_image_info(view, &view_info) &&
          base_info.block_size == view_info.block_size;
}

static VkImageUsageFlags2KHR
image_format_usage(VkFormat format, VkImageType type, VkImageTiling tiling)
{
   VkImageUsageFlags2KHR usage = VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   if (loonggpu_format_color_hardware(format, &(uint8_t){0}))
      usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   if (loonggpu_input_attachment_supported(format, type, tiling))
      usage |= VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
   if (loonggpu_storage_image_supported(format, type, tiling))
      usage |= VK_IMAGE_USAGE_STORAGE_BIT;
   if (linear_image_is_depth(format))
      usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   return usage;
}

static bool
image_block_view_compatible(VkFormat base, VkFormat view)
{
   struct loonggpu_image_format_info info;
   return !vk_format_is_compressed(view) &&
          !loonggpu_format_uses_expanded_color(view) &&
          loonggpu_format_image_info(view, &info) &&
          info.block_size == vk_format_get_blocksize(base);
}

static const VkImageUsageFlags2KHR block_view_usage =
   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

bool
loonggpu_image_usage_supported(VkFormat format, VkImageType type,
                               VkImageTiling tiling, VkImageCreateFlags2KHR flags,
                               const VkImageFormatListCreateInfo *view_formats,
                               VkImageUsageFlags2KHR usage,
                               VkImageUsageFlags2KHR *layout_usage,
                               bool *packed_color, VkFormat *shadow_format)
{
   const VkImageUsageFlags2KHR native = image_format_usage(format, type, tiling);
   const VkImageCreateFlags2KHR extended = VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
                                           VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
   *layout_usage = usage;
   *packed_color = false;
   *shadow_format = VK_FORMAT_UNDEFINED;
   if (flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT) {
      if (!(flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) ||
          !loonggpu_format_is_block_decoded(format) ||
          (type != VK_IMAGE_TYPE_2D && type != VK_IMAGE_TYPE_3D) ||
          tiling != VK_IMAGE_TILING_OPTIMAL)
         return false;
   }
   const struct vk_format_class_info *class = vk_format_get_class_info(format);
   const bool mutable_rgba4 = (flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) &&
      tiling == VK_IMAGE_TILING_OPTIMAL &&
      class == vk_format_get_class_info(VK_FORMAT_R4G4B4A4_UNORM_PACK16);
   if ((flags & extended) != extended) {
      if (!usage || (usage & ~native))
         return false;
      if (!mutable_rgba4)
         return true;
   }
   const bool has_list = view_formats && view_formats->viewFormatCount;
   const VkFormat *formats = has_list ? view_formats->pViewFormats : class->formats;
   const uint32_t count = has_list ? view_formats->viewFormatCount : class->format_count;
   /* Transfer commands access the image's own format. View-backed operations
    * may use any compatible format that the image permits. */
   const VkImageUsageFlags2KHR transfer = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                           VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   VkImageUsageFlags2KHR supported = has_list ? native & transfer : native;
   if (flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT) {
      const struct vk_format_class_info *raw_class = vk_format_class_get_info(
         vk_format_get_blocksize(format) == 8 ? MESA_VK_FORMAT_CLASS_64_BIT :
                                               MESA_VK_FORMAT_CLASS_128_BIT);
      const VkFormat *raw_formats = has_list ? formats : raw_class->formats;
      const uint32_t raw_count = has_list ? count : raw_class->format_count;
      for (uint32_t i = 0; i < raw_count; i++)
         if (image_block_view_compatible(format, raw_formats[i]))
            supported |= image_format_usage(raw_formats[i], type, tiling) &
                         block_view_usage;
   }
   VkImageUsageFlags2KHR packed_usage = native & transfer;
   const bool can_pack = tiling == VK_IMAGE_TILING_OPTIMAL &&
                         loonggpu_format_uses_expanded_color(format);
   VkFormat expanded_format = VK_FORMAT_UNDEFINED;
   if (tiling == VK_IMAGE_TILING_OPTIMAL) {
      /* An explicit mutable-format list can request a packed view of
       * native backing. Avoid expanding ordinary images in the same class. */
      const bool packed_view_list =
         has_list && (flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
      if ((usage & VK_IMAGE_USAGE_SAMPLED_BIT) &&
          (format == VK_FORMAT_R4G4_UNORM_PACK8 ||
           (packed_view_list && class == vk_format_get_class_info(VK_FORMAT_R4G4_UNORM_PACK8))))
         expanded_format = VK_FORMAT_R4G4_UNORM_PACK8;
      else if ((usage & block_view_usage) &&
               (loonggpu_format_is_rgba4(format) ||
                (packed_view_list && class == vk_format_get_class_info(VK_FORMAT_R4G4B4A4_UNORM_PACK16))))
         expanded_format = VK_FORMAT_R4G4B4A4_UNORM_PACK16;
   }
   VkImageUsageFlags2KHR expanded_usage = 0;
   bool native_view = false, alternate_expanded_view = false;
   for (uint32_t i = 0; i < count; i++) {
      if (image_formats_share_backing(format, formats[i], false))
         supported |= image_format_usage(formats[i], type, tiling) & ~transfer;
      if (can_pack && image_formats_share_backing(format, formats[i], true))
         packed_usage |= image_format_usage(formats[i], type, tiling) & ~transfer;
      if (expanded_format != VK_FORMAT_UNDEFINED) {
         if (formats[i] == expanded_format ||
             (expanded_format == VK_FORMAT_R4G4B4A4_UNORM_PACK16 && loonggpu_format_is_rgba4(formats[i]))) {
            expanded_usage |= image_format_usage(formats[i], type, tiling) & ~transfer;
            alternate_expanded_view |= formats[i] != format;
         }
         native_view |= image_formats_share_backing(expanded_format, formats[i], true);
      }
   }
   if (can_pack && native_view && !expanded_usage)
      *packed_color = true;
   if ((usage & expanded_usage) && (native_view || alternate_expanded_view)) {
      *shadow_format = expanded_format;
      *packed_color = can_pack;
      supported |= expanded_usage;
      if (*packed_color)
         supported |= packed_usage;
   }
   if (!usage)
      return false;
   if (usage & ~supported) {
      /* Packed backing can serve hardware views in the same format class,
       * provided no requested use needs an expanded view of this image. */
      if (!can_pack || (usage & ~packed_usage) || (usage & supported & ~transfer))
         return false;
      *packed_color = true;
   }

   /* Compatible views share the optimal backing. Query its layout limits
    * without the usage bits supplied by a different view format. */
   if (tiling == VK_IMAGE_TILING_OPTIMAL && (usage & ~native)) {
      *layout_usage = usage & native;
      if (!*layout_usage)
         *layout_usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
   }
   return true;
}

bool
loonggpu_color_msaa_supported(VkFormat format, VkImageType type,
                              VkImageTiling tiling, VkImageUsageFlags2KHR usage)
{
   if (usage & VK_IMAGE_USAGE_STORAGE_BIT)
      return type == VK_IMAGE_TYPE_2D && tiling == VK_IMAGE_TILING_OPTIMAL &&
             loonggpu_storage_image_supported(format, type, tiling) &&
             !(usage & ~image_format_usage(format, type, tiling));
   const VkImageUsageFlags2KHR supported = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
   return type == VK_IMAGE_TYPE_2D && tiling == VK_IMAGE_TILING_OPTIMAL &&
          usage && !(usage & ~supported) &&
          loonggpu_format_color_hardware(format, &(uint8_t){0});
}

bool
loonggpu_depth_msaa_supported(VkFormat format, VkImageType type,
                              VkImageTiling tiling, VkImageUsageFlags2KHR usage)
{
   const VkImageUsageFlags2KHR supported = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
   return type == VK_IMAGE_TYPE_2D && tiling == VK_IMAGE_TILING_OPTIMAL &&
          usage && !(usage & ~supported) && linear_image_is_depth(format);
}

/* Single-level tiled arrays and volumes use a tile-rounded slice height.
 * Array mip heights shift the padded base height. Volume mip heights round
 * the logical level height and their depth shifts the padded base depth. */
static uint64_t
loonggpu_image_layout_layer(struct loonggpu_device *device,
                                  const VkImageCreateInfo *info,
                                  bool packed_color,
                                  struct loonggpu_image_level *levels)
{
   uint32_t block_size;
   if (!image_backing_block_size(info->format, packed_color, &block_size) ||
       !info->extent.width || info->extent.width > 4096 ||
       !info->extent.height || info->extent.height > 4096 ||
       !info->mipLevels || info->mipLevels > LOONGGPU_MAX_IMAGE_MIP_LEVELS)
      return 0;

   if (info->tiling == VK_IMAGE_TILING_LINEAR) {
      if (info->mipLevels != 1)
         return 0;
      const uint64_t pitch = linear_image_pitch(device, info, packed_color);
      const uint64_t size = pitch * info->extent.height;
      if (levels)
         levels[0] = (struct loonggpu_image_level){.row_pitch = pitch, .size = size};
      return size * info->extent.depth;
   }

   if (info->samples == VK_SAMPLE_COUNT_4_BIT) {
      const uint32_t pitch = util_next_power_of_two(
         MAX2(info->extent.width, LOONGGPU_TILE2_LEVEL_ALIGNMENT / block_size));
      const uint64_t row = pitch * block_size;
      const uint64_t size = row * ALIGN_POT(info->extent.height, LOONGGPU_TILE2_HEIGHT) * 4;
      if (levels)
         levels[0] = (struct loonggpu_image_level){.row_pitch = row, .size = size};
      return size;
   }

   const bool array = info->arrayLayers > 1;
   /* Height-one depth targets use the same four-row tiles as 2D depth. */
   const VkImageUsageFlags2KHR usage =
      loonggpu_image_combined_usage(info->format, vk_image_usage_flags(info), info->pNext);
   const bool depth_target = linear_image_is_depth(info->format) &&
      (usage & (VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT));
   const bool linear_array = array && info->imageType == VK_IMAGE_TYPE_1D && !depth_target;
   const bool volume = info->imageType == VK_IMAGE_TYPE_3D;
   const uint32_t min_width = !array && info->imageType == VK_IMAGE_TYPE_1D && !depth_target ?
      1 : LOONGGPU_TILE2_LEVEL_ALIGNMENT / block_size;
   const uint32_t base_height = info->mipLevels > 1 ?
      util_next_power_of_two(info->extent.height) : info->extent.height;
   uint32_t pitch = util_next_power_of_two(MAX2(info->extent.width, min_width));
   if (array && info->mipLevels > 1) {
      /* A shifted array pitch must cover one tile column for levels taller
       * than a tile, even if the image is only one texel wide. */
      const unsigned last = info->mipLevels - 1;
      pitch = MAX3(pitch, 1u << last, base_height / 2);
   }
   const uint32_t base_depth = info->mipLevels > 1 ?
      util_next_power_of_two(info->extent.depth) : info->extent.depth;
   uint64_t offset = 0;
   for (uint32_t i = 0; i < info->mipLevels; i++) {
      const uint32_t width = u_minify(pitch, i);
      /* Volume mip tails and formats with 64- to 128-bit texels have a
       * four-texel row minimum. */
      const uint32_t pitch_texels = array && !linear_array ? width :
         ALIGN_POT(width, volume || block_size >= 8 ? 4 : 8);
      const uint32_t row = pitch_texels * block_size;
      const uint32_t height = volume && info->mipLevels > 1 ?
         util_next_power_of_two(u_minify(info->extent.height, i)) :
         u_minify(base_height, i);
      const uint32_t rows = linear_array ? 1 : ALIGN_POT(height, LOONGGPU_TILE2_HEIGHT);
      /* RGB32 texels occupy 12 bytes within each tile. The sampler
       * advances to the next slice or mip using 16 bytes per texel. */
      const uint64_t slice_row = (uint64_t)pitch_texels * util_next_power_of_two(block_size);
      const uint64_t size = ALIGN_POT(slice_row * rows, LOONGGPU_TILE2_LEVEL_ALIGNMENT);
      if (levels)
         levels[i] = (struct loonggpu_image_level){
            .offset = offset, .row_pitch = row, .size = size,
         };
      offset += size * u_minify(base_depth, i);
   }
   /* A layer containing individually bindable rows must never share
    * its last page with the first row of the following layer. Small
    * layers live together in a single opaque tail. */
   if (array && device->sparse_backend && (vk_image_create_flags(info) & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT)) {
      VkSparseImageFormatProperties props;
      if (device->sparse_backend->format(info->format, info->imageType, info->samples,
                                 info->tiling, &props) &&
          !(info->extent.width % props.imageGranularity.width) &&
          !(info->extent.height % props.imageGranularity.height))
         offset = ALIGN_POT(offset, image_alignment(device));
   }
   return offset;
}

static VkImageAspectFlags linear_image_aspect(VkFormat format)
{
   return loonggpu_format_depth_info(format, &(uint8_t){0}, &(uint32_t){0}) ?
      VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
}

static uint64_t
image_block_allocation_size(struct loonggpu_device *device,
                            const VkImageCreateInfo *create, uint64_t decoded_size,
                            struct loonggpu_image *image)
{
   const VkFormat format = create->format;
   const VkExtent3D extent = create->extent;
   const VkImageCreateFlags2KHR flags = vk_image_create_flags(create);
   unsigned variants = 1;
   if (flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) {
      while (loonggpu_block_variant(format, variants) != VK_FORMAT_UNDEFINED)
         variants++;
   }
   const bool block_view = flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT;
   const bool tiled = block_view && create->imageType == VK_IMAGE_TYPE_3D;
   const bool renderable = block_view &&
      (vk_image_usage_flags(create) & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
   uint64_t raw_offset = decoded_size * variants;
   if (block_view)
      raw_offset = ALIGN_POT(raw_offset, LOONGGPU_TILE2_LEVEL_ALIGNMENT);
   const unsigned block_bytes = vk_format_get_blocksize(format);
   const unsigned block_width = vk_format_get_blockwidth(format);
   const unsigned block_height = vk_format_get_blockheight(format);
   uint64_t layer_stride = 0;
   for (unsigned level = 0; level < create->mipLevels; level++) {
      if (block_view)
         layer_stride = ALIGN_POT(layer_stride, LOONGGPU_TILE2_LEVEL_ALIGNMENT);
      const unsigned width = DIV_ROUND_UP(u_minify(extent.width, level), block_width);
      const unsigned height = DIV_ROUND_UP(u_minify(extent.height, level), block_height);
      const unsigned pitch = tiled ? util_next_power_of_two(MAX2(width, 4)) :
         renderable ? util_next_power_of_two(MAX2(width, 64)) : width;
      const uint64_t row = (uint64_t)pitch * block_bytes;
      const uint64_t slice = tiled ?
         ALIGN_POT(row * ALIGN_POT(height, LOONGGPU_TILE2_HEIGHT), LOONGGPU_TILE2_LEVEL_ALIGNMENT) :
         renderable ? loonggpu_linear_color_target_size(row, height) : row * height;
      if (image)
         image->compressed_levels[level] = (struct loonggpu_image_level) {
            .offset = layer_stride, .row_pitch = row, .size = slice,
         };
      layer_stride += slice * u_minify(extent.depth, level);
   }
   if (block_view)
      layer_stride = ALIGN_POT(layer_stride, LOONGGPU_TILE2_LEVEL_ALIGNMENT);
   if (image) {
      image->compressed_offset = raw_offset;
      image->compressed_layer_stride = layer_stride;
      image->decoded_surface_stride = decoded_size;
      image->decoded_surface_count = variants;
   }
   return ALIGN_POT(raw_offset + layer_stride * create->arrayLayers, image_alignment(device));
}

static uint64_t
image_layout_size(struct loonggpu_device *device, const VkImageCreateInfo *create,
                  bool packed_color, struct loonggpu_image *image)
{
   struct loonggpu_image_level query_levels[LOONGGPU_MAX_IMAGE_MIP_LEVELS];
   struct loonggpu_image_level *levels = image ? image->levels : query_levels;
   const uint32_t height = create->extent.height;
   uint64_t pitch = linear_image_pitch(device, create, packed_color);
   uint64_t level_size = linear_image_level_bytes(create->format, pitch, height);
   uint64_t stride = 0;
   uint64_t size;
   if ((vk_image_create_flags(create) & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT) ||
       create->mipLevels > 1 || create->arrayLayers > 1 ||
       create->imageType == VK_IMAGE_TYPE_3D || create->samples == VK_SAMPLE_COUNT_4_BIT) {
      stride = loonggpu_image_layout_layer(device, create, packed_color, levels);
      if (!stride)
         return 0;
      pitch = levels[0].row_pitch;
      level_size = levels[0].size;
      size = stride * create->arrayLayers;
      /* A 1D array sampler requires tightly packed layers. A 2D color
       * target based at any mip of the final layer needs its entire last
       * row group mapped, including bytes beyond the texture layout. */
      if (create->imageType == VK_IMAGE_TYPE_1D && create->arrayLayers > 1 &&
          image_uses_color_target(create, packed_color)) {
         const uint64_t last_layer = size - stride;
         for (unsigned i = 0; i < create->mipLevels; ++i)
            size = MAX2(size, last_layer + levels[i].offset +
                              loonggpu_linear_color_target_size(levels[i].row_pitch, 1));
      }
   } else {
      size = linear_image_allocation_size(device, create->format, pitch, height);
      if (image_uses_color_target(create, packed_color))
         size = MAX2(size, loonggpu_linear_color_target_size(pitch, height));
   }

   if (image) {
      image->row_pitch = pitch;
      image->level_bytes = level_size;
      image->layer_stride = stride;
   }
   size = ALIGN_POT(size, image_alignment(device));
   if (loonggpu_format_is_block_decoded(create->format))
      return image_block_allocation_size(device, create, size, image);
   return size;
}

static VkImageCreateInfo
packed_view_shadow_info(const VkImageCreateInfo *create, VkFormat format)
{
   VkImageCreateInfo shadow = *create;
   shadow.pNext = NULL;
   shadow.format = format;
   shadow.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
   return shadow;
}

bool
loonggpu_multiplanar_format(VkFormat format)
{
   return vk_format_get_plane_count(format) > 1;
}

/* A single-plane image created to alias a disjoint plane must use the
 * same pitch and memory requirements as that plane. */
bool
loonggpu_plane_alias(VkFormat format, VkImageCreateFlags2KHR flags)
{
   const VkImageCreateFlags2KHR alias = VK_IMAGE_CREATE_DISJOINT_BIT | VK_IMAGE_CREATE_ALIAS_BIT;
   return (flags & alias) == alias && vk_format_get_plane_count(format) == 1 &&
          vk_format_get_blocksize(format) <= 4 &&
          loonggpu_format_image_info(format, &(struct loonggpu_image_format_info){0}) &&
          (!loonggpu_format_uses_expanded_color(format) ||
           format == VK_FORMAT_R4G4_UNORM_PACK8 || loonggpu_format_is_rgba4(format));
}

bool
loonggpu_multiplanar_usage(VkFormat format, VkImageType type, VkImageTiling tiling,
                           VkImageCreateFlags2KHR flags, VkImageUsageFlags2KHR usage,
                           const VkImageFormatListCreateInfo *list)
{
   const VkImageCreateFlags2KHR extended = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                                           VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
   const VkImageCreateFlags2KHR allowed = extended | VK_IMAGE_CREATE_DISJOINT_BIT |
                                          LOONGGPU_IMAGE_SPARSE_FLAGS |
                                          VK_IMAGE_CREATE_ALIAS_BIT;
   VkImageUsageFlags2KHR supported = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   if (type != VK_IMAGE_TYPE_2D || (tiling != VK_IMAGE_TILING_LINEAR &&
       tiling != VK_IMAGE_TILING_OPTIMAL) || !usage || (flags & ~allowed))
      return false;
   const bool alias = loonggpu_plane_alias(format, flags);
   if (alias && tiling == VK_IMAGE_TILING_LINEAR && loonggpu_format_uses_expanded_color(format))
      return false;
   if (loonggpu_multiplanar_format(format) || alias)
      supported |= VK_IMAGE_USAGE_SAMPLED_BIT;
   if (!(usage & ~supported) || (flags & extended) != extended)
      return !(usage & ~supported);

   /* Extended usages come from views of individual planes. Each such view
    * interprets the original plane bytes, including packed component bits. */
   const bool listed = list && list->viewFormatCount;
   for (unsigned i = 0; i < vk_format_get_plane_count(format); i++) {
      const struct vk_format_class_info *class =
         vk_format_get_class_info(vk_format_get_plane_format(format, i));
      const VkFormat *formats = listed ? list->pViewFormats : class->formats;
      const unsigned count = listed ? list->viewFormatCount : class->format_count;
      for (unsigned j = 0; j < count; j++) {
         VkFormat view = formats[j];
         if (vk_format_get_class_info(view) != class ||
             !loonggpu_format_image_info(view, &(struct loonggpu_image_format_info){0}))
            continue;
         if (loonggpu_format_uses_expanded_color(view)) {
            if (tiling == VK_IMAGE_TILING_OPTIMAL) {
               supported |= VK_IMAGE_USAGE_SAMPLED_BIT;
            }
            continue;
         }
         supported |= VK_IMAGE_USAGE_SAMPLED_BIT;
         if (loonggpu_storage_image_supported(view, type, tiling))
            supported |= VK_IMAGE_USAGE_STORAGE_BIT;
      }
   }
   return !(usage & ~supported);
}

static unsigned
image_plane_index(VkImageAspectFlags aspect)
{
   switch (aspect) {
   case VK_IMAGE_ASPECT_PLANE_0_BIT: return 0;
   case VK_IMAGE_ASPECT_PLANE_1_BIT: return 1;
   case VK_IMAGE_ASPECT_PLANE_2_BIT: return 2;
   default: return 3;
   }
}

struct loonggpu_image *
loonggpu_image_plane(struct loonggpu_image *image, VkImageAspectFlags aspect)
{
   if (!image || !image->planes[0])
      return image;
   unsigned plane = image_plane_index(aspect);
   return plane < ARRAY_SIZE(image->planes) ? image->planes[plane] : NULL;
}

struct loonggpu_plane_layout {
   VkImageCreateInfo create;
   VkSubresourceLayout raw;
   VkFormat shadow_format;
   uint64_t shadow_offset, shadow_pitch, allocation_size;
};

static VkFormat
plane_shadow_format(const VkImageCreateInfo *create, VkFormat plane)
{
   const bool alias = vk_image_create_flags(create) & VK_IMAGE_CREATE_ALIAS_BIT;
   if (create->tiling != VK_IMAGE_TILING_OPTIMAL ||
       (!alias && (!(vk_image_usage_flags(create) & VK_IMAGE_USAGE_SAMPLED_BIT) ||
                   !(vk_image_create_flags(create) & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT))))
      return VK_FORMAT_UNDEFINED;

   VkFormat shadow;
   switch (vk_format_get_blocksize(plane)) {
   case 1: shadow = VK_FORMAT_R4G4_UNORM_PACK8; break;
   case 2: shadow = VK_FORMAT_R4G4B4A4_UNORM_PACK16; break;
   default: return VK_FORMAT_UNDEFINED;
   }
   const VkImageFormatListCreateInfo *list =
      vk_find_struct_const(create->pNext, IMAGE_FORMAT_LIST_CREATE_INFO);
   /* Both alias objects update a shared expansion at the same offset, even
    * when their usage or view-format lists differ. */
   if (alias || !list || !list->viewFormatCount)
      return shadow;
   for (unsigned i = 0; i < list->viewFormatCount; i++) {
      const VkFormat format = list->pViewFormats[i];
      if (format == shadow || (loonggpu_format_is_rgba4(shadow) && loonggpu_format_is_rgba4(format)))
         return shadow;
   }
   return VK_FORMAT_UNDEFINED;
}

/* Each plane is a single color surface. A packed 10- or 12-bit component
 * occupies its full 16-bit container when transferred. */
bool
loonggpu_multiplanar_transfer_array(VkImageTiling tiling, VkImageUsageFlags2KHR usage)
{
   return tiling == VK_IMAGE_TILING_OPTIMAL &&
          !(usage & ~(VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT));
}

static VkDeviceSize
multiplanar_layout(struct loonggpu_device *device, const VkImageCreateInfo *create,
                   struct loonggpu_plane_layout layouts[3])
{
   const struct vk_format_ycbcr_info *info = vk_format_get_ycbcr_info(create->format);
   VkDeviceSize size = 0;
   for (unsigned i = 0; i < vk_format_get_plane_count(create->format); i++) {
      VkImageCreateInfo plane = *create;
      plane.pNext = NULL;
      plane.flags = 0;
      plane.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      plane.format = vk_format_get_plane_format(create->format, i);
      switch (plane.format) {
      case VK_FORMAT_R10X6_UNORM_PACK16:
      case VK_FORMAT_R12X4_UNORM_PACK16:
         plane.format = VK_FORMAT_R16_UNORM;
         break;
      case VK_FORMAT_R10X6G10X6_UNORM_2PACK16:
      case VK_FORMAT_R12X4G12X4_UNORM_2PACK16:
         plane.format = VK_FORMAT_R16G16_UNORM;
         break;
      default:
         break;
      }
      if (info) {
         plane.extent.width = DIV_ROUND_UP(create->extent.width, info->planes[i].denominator_scales[0]);
         plane.extent.height = DIV_ROUND_UP(create->extent.height, info->planes[i].denominator_scales[1]);
      }
      const uint64_t pitch = ALIGN_POT((uint64_t)plane.extent.width * vk_format_get_blocksize(plane.format), 64);
      struct loonggpu_plane_layout *layout = &layouts[i];
      *layout = (struct loonggpu_plane_layout){
         .create = plane,
         .raw = {.offset = size, .rowPitch = pitch, .size = pitch * plane.extent.height},
         .shadow_format = plane_shadow_format(create, plane.format),
         .allocation_size = ALIGN_POT(pitch * plane.extent.height, image_alignment(device)),
      };
      if (create->arrayLayers > 1) {
         struct loonggpu_image_level level;
         layout->raw.arrayPitch = loonggpu_image_layout_layer(device, &plane, false, &level);
         layout->raw.rowPitch = level.row_pitch;
         layout->raw.size = level.size;
         layout->allocation_size = ALIGN_POT(layout->raw.arrayPitch * create->arrayLayers,
                                             image_alignment(device));
      }
      if (layout->shadow_format != VK_FORMAT_UNDEFINED) {
         layout->shadow_offset = layout->allocation_size;
         layout->shadow_pitch = ALIGN_POT((uint64_t)plane.extent.width * 4, 64);
         layout->allocation_size += ALIGN_POT(layout->shadow_pitch * plane.extent.height,
                                               image_alignment(device));
      }
      size += layout->allocation_size;
   }
   return size;
}

/* LG200 tile-2 stores four rows of Morton tiles together. Exactly one
 * page of adjacent tiles is independently replaceable, even with padding
 * at the end of a tile row. A square 64 KiB region would share pages with
 * its neighbours. Layout and residency policy are separate capabilities. */
bool
loonggpu_sparse_format(VkFormat format, VkImageType type, VkSampleCountFlagBits samples,
                       VkImageTiling tiling, VkSparseImageFormatProperties *props)
{
   uint32_t bytes;
   if (tiling != VK_IMAGE_TILING_OPTIMAL ||
       (type != VK_IMAGE_TYPE_2D && type != VK_IMAGE_TYPE_3D) ||
       (samples != VK_SAMPLE_COUNT_1_BIT &&
        (samples != VK_SAMPLE_COUNT_4_BIT || type != VK_IMAGE_TYPE_2D)) ||
       loonggpu_multiplanar_format(format) || loonggpu_format_is_block_decoded(format) ||
       !image_backing_block_size(format, false, &bytes) || !util_is_power_of_two_nonzero(bytes))
      return false;
   if (props)
      *props = (VkSparseImageFormatProperties) {
         .aspectMask = vk_format_aspects(format),
         .imageGranularity = {16384 / (4 * bytes * samples), 4, 1},
         .flags = VK_SPARSE_IMAGE_FORMAT_NONSTANDARD_BLOCK_SIZE_BIT |
                  VK_SPARSE_IMAGE_FORMAT_ALIGNED_MIP_SIZE_BIT,
      };
   return true;
}

static void
sparse_image_requirements(struct loonggpu_device *device, struct loonggpu_image *image)
{
   VkSparseImageMemoryRequirements *req = &image->sparse_req;
   device->sparse_backend->format(image->vk.format, image->vk.image_type, image->vk.samples,
                          image->vk.tiling, &req->formatProperties);
   VkExtent3D block = req->formatProperties.imageGranularity;
   /* residencyAlignedMipSize puts the first incomplete band or block
    * and all smaller levels in the opaque tail, possibly starting at LOD 0. */
   uint32_t lod = 0;
   while (lod < image->vk.mip_levels &&
          !(u_minify(image->vk.extent.width, lod) % block.width) &&
          !(u_minify(image->vk.extent.height, lod) % block.height))
      lod++;
   req->imageMipTailFirstLod = lod;
   if (lod == image->vk.mip_levels)
      return;
   req->imageMipTailOffset = image->levels[lod].offset;
   if (image->vk.array_layers == 1 || !(image->layer_stride % 16384)) {
      req->imageMipTailStride = image->vk.array_layers == 1 ?
         image->allocation_size : image->layer_stride;
      req->imageMipTailSize = req->imageMipTailStride - req->imageMipTailOffset;
   } else {
      /* Packed array layers may share a leaf page with the next layer.
       * Keep the shared range indivisible until a page-aligned hardware
       * array pitch is available. */
      req->formatProperties.flags |= VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT;
      req->imageMipTailFirstLod = 0;
      req->imageMipTailOffset = 0;
      req->imageMipTailSize = image->allocation_size;
   }
}

static VkResult
reserve_sparse_image(struct loonggpu_device *device, struct loonggpu_image *image,
                     const VkAllocationCallbacks *alloc)
{
   if (!(image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT))
      return VK_SUCCESS;
   if (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT)
      sparse_image_requirements(device, image);
   VkResult result = loonggpu_sparse_create(device, image->allocation_size, false,
      image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT,
      &image->va, &image->va_token, &image->gpu_va, &image->memory);
   if (result != VK_SUCCESS) {
      loonggpu_DestroyImage(loonggpu_device_to_handle(device),
                            loonggpu_image_to_handle(image), alloc);
      return result;
   }
   if (image->memory->residency) {
      uint32_t *header = image->memory->residency->map;
      STATIC_ASSERT(LOONGGPU_MAX_IMAGE_MIP_LEVELS * 16 <= LOONGGPU_RESIDENCY_HEADER);
      for (unsigned l = 0; l < image->vk.mip_levels; l++) {
         header[l * 4 + 0] = image->levels[l].offset;
         header[l * 4 + 1] = image->levels[l].row_pitch * image->vk.samples;
         header[l * 4 + 2] = loonggpu_image_slice_offset(image, l, 1);
         header[l * 4 + 3] = util_logbase2(4096 / image->sparse_req.formatProperties.imageGranularity.width);
      }
   }
   for (unsigned i = 0; i < ARRAY_SIZE(image->planes) && image->planes[i]; i++) {
      struct loonggpu_image *plane = image->planes[i];
      plane->memory = image->memory;
      plane->offset = image->plane_offsets[i];
      plane->va = image->va;
      plane->va_token = image->va_token;
      plane->gpu_va = image->gpu_va + plane->offset;
      if (plane->packed_view_shadow)
         plane->packed_view_shadow->gpu_va = plane->gpu_va + plane->packed_view_shadow->offset;
   }
   if (image->packed_view_shadow)
      image->packed_view_shadow->gpu_va = image->gpu_va + image->packed_view_shadow->offset;
   return VK_SUCCESS;
}

static VkResult
create_multiplanar_image(struct loonggpu_device *device, const VkImageCreateInfo *create,
                         const VkAllocationCallbacks *alloc, VkImage *out)
{
   const VkImageFormatListCreateInfo *list =
      vk_find_struct_const(create->pNext, IMAGE_FORMAT_LIST_CREATE_INFO);
   const VkExternalMemoryImageCreateInfo *external =
      vk_find_struct_const(create->pNext, EXTERNAL_MEMORY_IMAGE_CREATE_INFO);
   if (!loonggpu_multiplanar_usage(create->format, create->imageType, create->tiling,
                                   vk_image_create_flags(create), vk_image_usage_flags(create), list) ||
       create->mipLevels != 1 || !create->arrayLayers || create->extent.depth != 1 ||
       (create->arrayLayers > 1 && (create->arrayLayers > LOONGGPU_MAX_COLOR_ARRAY_LAYERS ||
        !loonggpu_multiplanar_transfer_array(create->tiling, vk_image_usage_flags(create)))) ||
       !create->extent.width || !create->extent.height || create->extent.width > 4096 ||
       create->extent.height > 4096 || create->samples != VK_SAMPLE_COUNT_1_BIT ||
       (external && external->handleTypes))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   const uint32_t count = list ? list->viewFormatCount : 0;
   struct loonggpu_image *image = vk_image_create(&device->vk, create, alloc,
                                                   sizeof(*image) + count * sizeof(VkFormat));
   if (!image)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   image->view_format_count = count;
   if (count)
      memcpy(image->view_formats, list->pViewFormats, count * sizeof(VkFormat));
   list_inithead(&image->views);
   struct loonggpu_plane_layout layouts[3];
   image->allocation_size = multiplanar_layout(device, create, layouts);
   for (unsigned i = 0; i < vk_format_get_plane_count(create->format); i++) {
      const struct loonggpu_plane_layout *layout = &layouts[i];
      struct loonggpu_image *plane = image;
      if (vk_format_get_plane_count(create->format) > 1) {
         plane = vk_image_create(&device->vk, &layout->create, alloc, sizeof(*plane));
         if (!plane)
            goto fail;
         list_inithead(&plane->views);
         image->plane_offsets[i] = layout->raw.offset;
         image->planes[i] = plane;
      } else {
         plane->packed_color = loonggpu_format_uses_expanded_color(create->format);
      }
      plane->row_pitch = layout->raw.rowPitch;
      plane->level_bytes = layout->raw.size;
      plane->layer_stride = layout->raw.arrayPitch;
      plane->levels[0] = (struct loonggpu_image_level){
         .row_pitch = plane->row_pitch, .size = plane->level_bytes,
      };
      plane->allocation_size = layout->allocation_size;
      plane->alloc_height = layout->create.extent.height;
      if (layout->shadow_format != VK_FORMAT_UNDEFINED) {
         const VkImageCreateInfo info = packed_view_shadow_info(&layout->create, layout->shadow_format);
         struct loonggpu_image *shadow = vk_image_create(&device->vk, &info, alloc, sizeof(*shadow));
         if (!shadow)
            goto fail;
         shadow->row_pitch = layout->shadow_pitch;
         shadow->alloc_height = info.extent.height;
         shadow->level_bytes = layout->shadow_pitch * info.extent.height;
         shadow->offset = layout->shadow_offset;
         shadow->allocation_size = layout->allocation_size - layout->shadow_offset;
         plane->packed_view_shadow = shadow;
      }
   }
   VkResult result = reserve_sparse_image(device, image, alloc);
   if (result != VK_SUCCESS)
      return result;
   *out = loonggpu_image_to_handle(image);
   return VK_SUCCESS;

fail:
   loonggpu_DestroyImage(loonggpu_device_to_handle(device), loonggpu_image_to_handle(image), alloc);
   return VK_ERROR_OUT_OF_HOST_MEMORY;
}

bool
loonggpu_image_resolve_range(const struct vk_image *image,
                             const VkImageSubresourceRange *range,
                             VkImageSubresourceRange *resolved)
{
   if (!range->aspectMask || (range->aspectMask & ~image->aspects) ||
       range->baseMipLevel >= image->mip_levels ||
       range->baseArrayLayer >= image->array_layers)
      return false;
   VkImageSubresourceRange result = *range;
   result.levelCount = vk_image_subresource_level_count(image, range);
   result.layerCount = vk_image_subresource_layer_count(image, range);
   if (!result.levelCount || !result.layerCount ||
       result.levelCount > image->mip_levels - result.baseMipLevel ||
       result.layerCount > image->array_layers - result.baseArrayLayer)
      return false;
   *resolved = result;
   return true;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateImage(VkDevice _device, const VkImageCreateInfo *pCreateInfo,
                     const VkAllocationCallbacks *pAllocator,
                     VkImage *pImage)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   const VkImageSwapchainCreateInfoKHR *wsi =
      vk_find_struct_const(pCreateInfo->pNext, IMAGE_SWAPCHAIN_CREATE_INFO_KHR);
   if (wsi && loonggpu_window_swapchain(wsi->swapchain))
      return loonggpu_create_window_image_alias(wsi->swapchain, pAllocator, pImage);

   const VkImageCreateInfo *original_create = pCreateInfo;
   VkImageCreateInfo modifier_create;
   if (pCreateInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      const VkImageDrmFormatModifierListCreateInfoEXT *modifier_list =
         vk_find_struct_const(pCreateInfo->pNext,
                              IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT);
      const VkImageDrmFormatModifierExplicitCreateInfoEXT *modifier_explicit =
         vk_find_struct_const(pCreateInfo->pNext,
                              IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
      bool linear = false;
      if (modifier_list) {
         for (uint32_t i = 0; i < modifier_list->drmFormatModifierCount; i++)
            linear |= modifier_list->pDrmFormatModifiers[i] == DRM_FORMAT_MOD_LINEAR;
      } else if (modifier_explicit) {
         linear = modifier_explicit->drmFormatModifier == DRM_FORMAT_MOD_LINEAR;
      }
      if (!linear)
         return vk_error(device,
                         VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);
      modifier_create = *pCreateInfo;
      modifier_create.tiling = VK_IMAGE_TILING_LINEAR;
      pCreateInfo = &modifier_create;
   }
   struct loonggpu_image *image;
   const VkImageCreateFlags2KHR flags = vk_image_create_flags(pCreateInfo);
   const bool cube = flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
   if (wsi && wsi->swapchain) {
      const struct loonggpu_swapchain *chain = loonggpu_swapchain_from_handle(wsi->swapchain);
      const struct loonggpu_image *source = chain->images[0];
      image = vk_image_create(&device->vk, pCreateInfo, pAllocator, sizeof(*image));
      if (!image)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      /* All images in a swapchain use the same scanout layout. The actual
       * image index and mapping are selected later by BindImageMemory2. */
      image->row_pitch = source->row_pitch;
      image->level_bytes = source->level_bytes;
      image->allocation_size = source->allocation_size;
      list_inithead(&image->views);
      *pImage = loonggpu_image_to_handle(image);
      return VK_SUCCESS;
   }
   if ((flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT) &&
       (!device->sparse_backend || !device->sparse_backend->format(pCreateInfo->format, pCreateInfo->imageType,
                               pCreateInfo->samples, pCreateInfo->tiling, NULL)))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   const VkImageUsageFlags2KHR usage =
      loonggpu_image_backing_usage(loonggpu_image_combined_usage(
         pCreateInfo->format, vk_image_usage_flags(pCreateInfo), pCreateInfo->pNext));

   if (loonggpu_multiplanar_format(pCreateInfo->format) || loonggpu_plane_alias(pCreateInfo->format, flags))
      return create_multiplanar_image(device, pCreateInfo, pAllocator, pImage);

   if (getenv("LOONGGPU_DEBUG"))
      fprintf(stderr, "create-image: fmt=%u tiling=%u usage=0x%llx flags=0x%llx %ux%ux%u mip=%u layers=%u samples=%u\n",
              pCreateInfo->format, pCreateInfo->tiling,
              (unsigned long long)usage, (unsigned long long)flags,
              pCreateInfo->extent.width, pCreateInfo->extent.height,
              pCreateInfo->extent.depth, pCreateInfo->mipLevels,
              pCreateInfo->arrayLayers, pCreateInfo->samples);

   if (pCreateInfo->tiling != VK_IMAGE_TILING_LINEAR &&
       pCreateInfo->tiling != VK_IMAGE_TILING_OPTIMAL)
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "tiling %u is not supported for format %u",
                       pCreateInfo->tiling, pCreateInfo->format);

   const bool one_dimensional = pCreateInfo->imageType == VK_IMAGE_TYPE_1D;
   const bool volume = pCreateInfo->imageType == VK_IMAGE_TYPE_3D;
   const bool compressed = loonggpu_format_is_block_decoded(pCreateInfo->format);
   if ((pCreateInfo->tiling == VK_IMAGE_TILING_LINEAR &&
        (compressed || loonggpu_format_uses_expanded_color(pCreateInfo->format))) ||
       (compressed && one_dimensional))
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
   if (pCreateInfo->imageType != VK_IMAGE_TYPE_2D && !one_dimensional && !volume)
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "unsupported image type");

   /* Colour formats need a verified descriptor encoding; depth formats are
    * their own table (LG200_DEPTH_HARDWARE_FORMAT) and are accepted below. */
   if (!compressed &&
       !loonggpu_format_image_info(pCreateInfo->format, &(struct loonggpu_image_format_info){ 0 }) &&
       !loonggpu_format_depth_info(pCreateInfo->format, &(uint8_t){ 0 }, &(uint32_t){ 0 }))
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "format %u has no verified image descriptor encoding",
                       pCreateInfo->format);

   if (one_dimensional && linear_image_is_depth(pCreateInfo->format) &&
       pCreateInfo->tiling != VK_IMAGE_TILING_OPTIMAL)
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   const VkImageFormatListCreateInfo *view_formats =
      vk_find_struct_const(pCreateInfo->pNext, IMAGE_FORMAT_LIST_CREATE_INFO);
   VkImageUsageFlags2KHR layout_usage;
   bool packed_color;
   VkFormat shadow_format;
   if (!loonggpu_image_usage_supported(pCreateInfo->format,
          pCreateInfo->imageType, pCreateInfo->tiling, flags, view_formats,
          usage, &layout_usage, &packed_color, &shadow_format))
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "image usage 0x%x is not supported",
                       pCreateInfo->usage);

   const bool multisample = pCreateInfo->samples == VK_SAMPLE_COUNT_4_BIT;
   if ((!multisample && pCreateInfo->samples != VK_SAMPLE_COUNT_1_BIT) ||
       !pCreateInfo->mipLevels || !pCreateInfo->arrayLayers)
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "unsupported sample, mip or layer count");
   if (multisample &&
       ((!loonggpu_color_msaa_supported(pCreateInfo->format, pCreateInfo->imageType,
                                        pCreateInfo->tiling, usage) &&
         !loonggpu_depth_msaa_supported(pCreateInfo->format, pCreateInfo->imageType,
                                        pCreateInfo->tiling, usage)) ||
        pCreateInfo->mipLevels != 1 || cube))
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   if ((flags & ~((VkImageCreateFlags2KHR)LOONGGPU_IMAGE_CREATE_FLAGS)) ||
       ((flags & LOONGGPU_IMAGE_3D_VIEW_FLAGS) && !volume) ||
       (cube && (!loonggpu_cube_compatible_supported(pCreateInfo->format,
                     pCreateInfo->imageType, pCreateInfo->tiling, layout_usage) ||
                  pCreateInfo->extent.width != pCreateInfo->extent.height ||
                  pCreateInfo->arrayLayers < 6)))
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "image create flags are unsupported for this layout");

   const bool array = pCreateInfo->arrayLayers > 1;
   const bool depth_mips = loonggpu_depth_mips_supported(
      pCreateInfo->format, pCreateInfo->imageType, pCreateInfo->tiling);
   if (array &&
       (pCreateInfo->arrayLayers > LOONGGPU_MAX_COLOR_ARRAY_LAYERS ||
        (!depth_mips && !loonggpu_color_arrays_supported(pCreateInfo->format,
           pCreateInfo->imageType, pCreateInfo->tiling, layout_usage))))
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "image format, usage or layout does not support this array size");

   if (volume && !loonggpu_color_volume_supported(pCreateInfo->format,
                                                  pCreateInfo->tiling, layout_usage))
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   if (pCreateInfo->mipLevels > 1 &&
       !depth_mips &&
       !loonggpu_color_mips_supported(pCreateInfo->format, pCreateInfo->tiling,
                                      layout_usage))
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "format and layout do not support mip chains");

   const VkExtent3D extent = pCreateInfo->extent;
   const uint32_t max_dimension = volume ? LOONGGPU_MAX_IMAGE_DIMENSION_3D : 4096;
   if (!extent.width || !extent.height || !extent.depth ||
       MAX3(extent.width, extent.height, extent.depth) > max_dimension ||
       (one_dimensional && pCreateInfo->extent.height != 1) ||
       (!volume && extent.depth != 1))
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "image extent exceeds the supported dimensions");

   if (pCreateInfo->mipLevels >
       1 + util_logbase2(MAX3(extent.width, extent.height, extent.depth)))
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);

   const VkExternalMemoryImageCreateInfo *external =
      vk_find_struct_const(pCreateInfo->pNext, EXTERNAL_MEMORY_IMAGE_CREATE_INFO);
   if (external && external->handleTypes &&
       ((external->handleTypes & ~loonggpu_image_fd_types(pCreateInfo->format, pCreateInfo->tiling)) ||
        loonggpu_format_uses_expanded_color(pCreateInfo->format) || compressed || shadow_format))
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   const uint32_t view_format_count = view_formats ? view_formats->viewFormatCount : 0;
   image = vk_image_create(&device->vk, original_create, pAllocator,
                           sizeof(*image) + view_format_count * sizeof(VkFormat));
   if (!image)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   if (original_create->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT)
      image->vk.drm_format_mod = DRM_FORMAT_MOD_LINEAR;
   image->view_format_count = view_format_count;
   if (view_format_count)
      memcpy(image->view_formats, view_formats->pViewFormats, view_format_count * sizeof(VkFormat));

   image->tile2 = linear_image_is_depth(pCreateInfo->format);
   image->packed_color = packed_color;
   image->alloc_height = linear_image_rows(pCreateInfo->format, extent.height);
   image->allocation_size = image_layout_size(device, pCreateInfo, packed_color, image);
   if (image->allocation_size && shadow_format != VK_FORMAT_UNDEFINED) {
      const VkImageCreateInfo info = packed_view_shadow_info(pCreateInfo, shadow_format);
      struct loonggpu_image *shadow = vk_image_create(&device->vk, &info, pAllocator,
                                                     sizeof(*shadow));
      if (!shadow) {
         vk_image_destroy(&device->vk, pAllocator, &image->vk);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      image->packed_view_shadow = shadow;
      shadow->offset = image->allocation_size;
      shadow->allocation_size = image_layout_size(device, &info, false, shadow);
      image->allocation_size = shadow->allocation_size ?
         image->allocation_size + shadow->allocation_size : 0;
   }
   if (!image->allocation_size || image->allocation_size > LOONGGPU_MAX_IMAGE_RESOURCE_SIZE) {
      if (image->packed_view_shadow)
         vk_image_destroy(&device->vk, pAllocator, &image->packed_view_shadow->vk);
      vk_image_destroy(&device->vk, pAllocator, &image->vk);
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   list_inithead(&image->views);
   VkResult result = reserve_sparse_image(device, image, pAllocator);
   if (result != VK_SUCCESS)
      return result;
   *pImage = loonggpu_image_to_handle(image);

   return VK_SUCCESS;
}

void
loonggpu_image_detach_views(struct loonggpu_device *device, struct loonggpu_image *image)
{
   simple_mtx_lock(&device->descriptor_lock);
   if (image->memory_link.next)
      list_del(&image->memory_link);
   list_for_each_entry_safe(struct loonggpu_image_view, view, &image->views, image_link) {
      list_del(&view->image_link);
      view->image = NULL;
   }
   simple_mtx_unlock(&device->descriptor_lock);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyImage(VkDevice _device, VkImage _image,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_image, image, _image);

   if (!image)
      return;

   for (unsigned i = 0; i < ARRAY_SIZE(image->planes) && image->planes[i]; i++) {
      struct loonggpu_image *plane = image->planes[i];
      if (!(image->vk.create_flags & VK_IMAGE_CREATE_DISJOINT_BIT))
         plane->va_token = 0; /* Only the parent owns this VA. */
      loonggpu_DestroyImage(_device, loonggpu_image_to_handle(plane), pAllocator);
   }
   loonggpu_image_detach_views(device, image);
   if (image->owned_bo) {
      loonggpu_vk_bo_destroy(device->core, image->owned_bo);
   } else if (image->va_token) {
      VkMemoryRequirements requirements;

      loonggpu_GetImageMemoryRequirements(_device, _image, &requirements);
      loonggpu_winsys_va_free_token(device->core->ws, image->va,
                                     requirements.size, image->va_token);
      if (image->memory && image->memory->sparse)
         loonggpu_sparse_destroy(device, image->memory);
   }
   if (image->packed_view_shadow)
      vk_image_destroy(&device->vk, pAllocator, &image->packed_view_shadow->vk);
   vk_image_destroy(&device->vk, pAllocator, &image->vk);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetImageMemoryRequirements(VkDevice _device, VkImage _image,
                                    VkMemoryRequirements *pMemoryRequirements)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_image, image, _image);
   pMemoryRequirements->size = image->allocation_size;
   pMemoryRequirements->alignment = image_alignment(device);
   pMemoryRequirements->memoryTypeBits = LOONGGPU_MEMORY_TYPE_BITS;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetImageMemoryRequirements2(VkDevice _device,
                                     const VkImageMemoryRequirementsInfo2 *pInfo,
                                     VkMemoryRequirements2 *pMemoryRequirements)
{
   struct loonggpu_image *image = loonggpu_image_from_handle(pInfo->image);
   const VkImagePlaneMemoryRequirementsInfo *plane =
      vk_find_struct_const(pInfo->pNext, IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO);
   if (plane)
      image = loonggpu_image_plane(image, plane->planeAspect);
   if (!image)
      return;
   loonggpu_GetImageMemoryRequirements(_device, loonggpu_image_to_handle(image),
                                       &pMemoryRequirements->memoryRequirements);
   VkMemoryDedicatedRequirements *dedicated =
      vk_find_struct(pMemoryRequirements->pNext, MEMORY_DEDICATED_REQUIREMENTS);
   if (dedicated) {
      dedicated->prefersDedicatedAllocation = VK_FALSE;
      dedicated->requiresDedicatedAllocation = VK_FALSE;
   }
}

static bool
image_create_info_uses_packed_color(const VkImageCreateInfo *create, VkFormat *shadow_format)
{
   const VkImageFormatListCreateInfo *view_formats =
      vk_find_struct_const(create->pNext, IMAGE_FORMAT_LIST_CREATE_INFO);
   bool packed_color;
   VkImageUsageFlags2KHR layout_usage;
   return loonggpu_image_usage_supported(create->format, create->imageType,
      create->tiling, vk_image_create_flags(create), view_formats,
      loonggpu_image_backing_usage(vk_image_usage_flags(create)),
      &layout_usage, &packed_color, shadow_format) && packed_color;
}

/*
 * The maintenance4 forms: the same requirements, computed from a create info
 * instead of an object.  The driver's sizes are pure functions of the create
 * info. Both entry points use the same layout rules.
 */
VKAPI_ATTR void VKAPI_CALL
loonggpu_GetDeviceImageMemoryRequirements(VkDevice _device,
                                          const VkDeviceImageMemoryRequirements *pInfo,
                                          VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   const VkImageCreateInfo *create = pInfo ? pInfo->pCreateInfo : NULL;

   if (!create || !pMemoryRequirements)
      return;

   VkDeviceSize size;
   if (loonggpu_multiplanar_format(create->format) ||
       loonggpu_plane_alias(create->format, vk_image_create_flags(create))) {
      struct loonggpu_plane_layout layouts[3];
      size = multiplanar_layout(device, create, layouts);
      if (vk_image_create_flags(create) & VK_IMAGE_CREATE_DISJOINT_BIT) {
         const unsigned plane = vk_format_get_plane_count(create->format) == 1 ? 0 : image_plane_index(pInfo->planeAspect);
         size = plane < vk_format_get_plane_count(create->format) ?
                layouts[plane].allocation_size : 0;
      }
   } else {
      VkFormat shadow_format;
      const bool packed = image_create_info_uses_packed_color(create, &shadow_format);
      size = image_layout_size(device, create, packed, NULL);
      if (shadow_format != VK_FORMAT_UNDEFINED) {
         const VkImageCreateInfo info = packed_view_shadow_info(create, shadow_format);
         size += image_layout_size(device, &info, false, NULL);
      }
   }
   pMemoryRequirements->memoryRequirements.size = size;
   pMemoryRequirements->memoryRequirements.alignment = image_alignment(device);
   pMemoryRequirements->memoryRequirements.memoryTypeBits = LOONGGPU_MEMORY_TYPE_BITS;
   VkMemoryDedicatedRequirements *dedicated =
      vk_find_struct(pMemoryRequirements->pNext, MEMORY_DEDICATED_REQUIREMENTS);
   if (dedicated) {
      dedicated->prefersDedicatedAllocation = VK_FALSE;
      dedicated->requiresDedicatedAllocation = VK_FALSE;
   }
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetImageSubresourceLayout2(VkDevice _device, VkImage _image,
                                    const VkImageSubresource2 *pSubresource,
                                    VkSubresourceLayout2 *pLayout)
{
   if (!pSubresource || !pLayout)
      return;

   loonggpu_GetImageSubresourceLayout(_device, _image,
                                      &pSubresource->imageSubresource,
                                      &pLayout->subresourceLayout);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetDeviceImageSubresourceLayout(VkDevice _device,
                                         const VkDeviceImageSubresourceInfo *pInfo,
                                         VkSubresourceLayout2 *pLayout)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   const VkImageCreateInfo *create = pInfo ? pInfo->pCreateInfo : NULL;

   if (!create || !pInfo->pSubresource || !pLayout)
      return;

   memset(&pLayout->subresourceLayout, 0, sizeof(pLayout->subresourceLayout));

   const VkImageSubresource sub = pInfo->pSubresource->imageSubresource;
   if (loonggpu_multiplanar_format(create->format) ||
       loonggpu_plane_alias(create->format, vk_image_create_flags(create))) {
      struct loonggpu_plane_layout layouts[3];
      const unsigned plane = vk_format_get_plane_count(create->format) == 1 ? 0 : image_plane_index(sub.aspectMask);
      if (sub.mipLevel || sub.arrayLayer >= create->arrayLayers || plane >= vk_format_get_plane_count(create->format))
         return;
      multiplanar_layout(device, create, layouts);
      pLayout->subresourceLayout = layouts[plane].raw;
      if (vk_image_create_flags(create) & VK_IMAGE_CREATE_DISJOINT_BIT)
         pLayout->subresourceLayout.offset = 0;
      pLayout->subresourceLayout.offset += sub.arrayLayer * layouts[plane].raw.arrayPitch;
      return;
   }
   if (sub.aspectMask != linear_image_aspect(create->format) ||
       sub.mipLevel >= create->mipLevels || sub.arrayLayer >= create->arrayLayers)
      return;

   VkSubresourceLayout *layout = &pLayout->subresourceLayout;
   VkFormat shadow_format;
   const bool packed_color = image_create_info_uses_packed_color(create, &shadow_format);
   if ((vk_image_create_flags(create) & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT) ||
       create->mipLevels > 1 || create->arrayLayers > 1 ||
       create->imageType == VK_IMAGE_TYPE_3D || create->samples == VK_SAMPLE_COUNT_4_BIT) {
      struct loonggpu_image_level levels[LOONGGPU_MAX_IMAGE_MIP_LEVELS];
      const uint64_t stride = loonggpu_image_layout_layer(device, create, packed_color, levels);
      if (!stride)
         return;
      const struct loonggpu_image_level *level = &levels[sub.mipLevel];
      layout->offset = level->offset + stride * sub.arrayLayer;
      layout->rowPitch = level->row_pitch;
      layout->size = level->size;
      if (create->arrayLayers > 1)
         layout->arrayPitch = stride;
      if (create->imageType == VK_IMAGE_TYPE_3D) {
         layout->depthPitch = level->size;
         layout->size *= u_minify(create->extent.depth, sub.mipLevel);
      }
   } else {
      layout->rowPitch = linear_image_pitch(device, create, packed_color);
      layout->size = linear_image_level_bytes(create->format, layout->rowPitch,
                                               create->extent.height);
   }
}

static VkResult
bind_image_memory(VkDevice _device, struct loonggpu_image *image, VkImage owner,
                  VkDeviceMemory _memory, VkDeviceSize memoryOffset)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_device_memory, memory, _memory);
   uint64_t align = image_alignment(device);
   VkMemoryRequirements requirements;
   int ret;
   VkResult result = vk_device_check_status(&device->vk);
   if (result != VK_SUCCESS)
      return loonggpu_memory_api_result(result);

   if (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT)
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "sparse images require vkQueueBindSparse");

   if (image->va_token) {
      /* Binding twice would leak the earlier VA allocation and leave the
       * winsys mapping of the old memory behind. */
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "image is already bound to memory");
   }

   if ((memory->vk.import_handle_type &&
        !(memory->vk.import_handle_type & image->vk.external_handle_types)) ||
       (memory->vk.export_handle_types & ~image->vk.external_handle_types) ||
       (memory->dedicated_image &&
        (memory->dedicated_image != owner || memoryOffset)) ||
       memory->dedicated_buffer)
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   if (memoryOffset & (align - 1))
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "image binding offset is not page aligned");

   loonggpu_GetImageMemoryRequirements(_device, loonggpu_image_to_handle(image), &requirements);
   if (memoryOffset > memory->vk.size || requirements.size > memory->vk.size - memoryOffset)
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "image binding exceeds the memory object");

   uint64_t va = loonggpu_winsys_va_alloc(device->core->ws, requirements.size);
   if (va == UINT64_MAX)
      return loonggpu_memory_api_result(
         loonggpu_vk_memory_result(device->core, -errno, VK_ERROR_OUT_OF_HOST_MEMORY));

   ret = loonggpu_winsys_bind_managed(
      device->core->ws, memory->bo, memoryOffset,
      (struct loonggpu_resource_view) {
         .va = va,
         .token = loonggpu_winsys_va_token(device->core->ws, va),
      });
   result = loonggpu_vk_memory_result(device->core, ret, VK_ERROR_OUT_OF_HOST_MEMORY);
   if (result != VK_SUCCESS) {
      if (getenv("LOONGGPU_TRACE_MEMORY"))
         fprintf(stderr, "loonggpu: image bind failed: ret=%d result=%d va=%" PRIx64
                 " size=%" PRIu64 " bo_offset=%" PRIu64 " bo_size=%" PRIu64 "\n",
                 ret, result, va, (uint64_t)requirements.size, (uint64_t)memoryOffset,
                 memory->bo->size);
      loonggpu_winsys_va_free(device->core->ws, va, requirements.size);
      return loonggpu_memory_api_result(result);
   }

   simple_mtx_lock(&device->descriptor_lock);
   list_add(&image->memory_link, &memory->bound_images);
   image->memory = memory;
   image->offset = memoryOffset;
   image->va = va;
   image->va_token = loonggpu_winsys_va_token(device->core->ws, va);
   image->gpu_va = loonggpu_winsys_gpu_va(device->core->ws, va);
   for (unsigned i = 0; i < ARRAY_SIZE(image->planes) && image->planes[i]; i++) {
      struct loonggpu_image *plane = image->planes[i];
      list_add(&plane->memory_link, &memory->bound_images);
      plane->memory = memory;
      plane->offset = memoryOffset + image->plane_offsets[i];
      plane->va = va;
      plane->va_token = image->va_token;
      plane->gpu_va = image->gpu_va + image->plane_offsets[i];
      if (plane->packed_view_shadow)
         plane->packed_view_shadow->gpu_va = plane->gpu_va + plane->packed_view_shadow->offset;
   }
   if (image->packed_view_shadow)
      image->packed_view_shadow->gpu_va = image->gpu_va + image->packed_view_shadow->offset;

   simple_mtx_unlock(&device->descriptor_lock);

   if (getenv("LOONGGPU_DEBUG"))
      fprintf(stderr,
              "loonggpu: image va=0x%llx gpu_va=0x%llx extent=%ux%u format=%u pitch=%llu size=%llu\n",
              (unsigned long long)va,
              (unsigned long long)image->gpu_va,
              image->vk.extent.width, image->vk.extent.height,
              (unsigned)image->vk.format,
              (unsigned long long)image->row_pitch,
              (unsigned long long)requirements.size);

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_BindImageMemory(VkDevice device, VkImage image, VkDeviceMemory memory, VkDeviceSize offset)
{
   return bind_image_memory(device, loonggpu_image_from_handle(image), image, memory, offset);
}

static const struct loonggpu_image *
loonggpu_packed_view_shadow(const struct loonggpu_image *image, VkFormat format)
{
   const struct loonggpu_image *shadow = image->packed_view_shadow;
   if (shadow && (format == shadow->vk.format ||
                   (loonggpu_format_is_rgba4(format) && loonggpu_format_is_rgba4(shadow->vk.format))))
      return shadow;
   return NULL;
}

static bool
image_view_format_compatible(const struct loonggpu_image *image,
                             const struct loonggpu_image *surface, VkFormat format)
{
   if (image->view_format_count) {
      uint32_t i = 0;
      while (i < image->view_format_count && image->view_formats[i] != format)
         i++;
      if (i == image->view_format_count)
         return false;
   }

   if (image != surface)
      return (image->vk.create_flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) &&
             (image_formats_share_backing(surface->vk.format, format, false) ||
              loonggpu_packed_view_shadow(surface, format));

   if (loonggpu_packed_view_shadow(image, format))
      return true;
   if (format == image->vk.format)
      return !image->packed_color;

   if (!(image->vk.create_flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT))
      return false;
   if ((image->vk.create_flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT) &&
       image_block_view_compatible(image->vk.format, format))
      return true;
   return image_formats_share_backing(image->vk.format, format, image->packed_color);
}

void
loonggpu_image_view_attach(struct loonggpu_device *device, struct loonggpu_image_view *view,
                           struct loonggpu_image *image)
{
   view->image = image;
   list_inithead(&view->descriptors);
   simple_mtx_lock(&device->descriptor_lock);
   list_add(&view->image_link, &image->views);
   simple_mtx_unlock(&device->descriptor_lock);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateImageView(VkDevice _device,
                         const VkImageViewCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkImageView *pView)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   struct loonggpu_image *image = loonggpu_image_from_handle(pCreateInfo->image);
   const VkImageSubresourceRange *range = &pCreateInfo->subresourceRange;
   struct loonggpu_image_view *view;

   if (!image)
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "image view has no image");

   const VkImageViewType view_type = image->vk.image_type == VK_IMAGE_TYPE_1D ?
      VK_IMAGE_VIEW_TYPE_1D : image->vk.image_type == VK_IMAGE_TYPE_3D ?
      VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D;
   const bool volume_slice = view_type == VK_IMAGE_VIEW_TYPE_3D &&
      ((pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D &&
        (image->vk.create_flags & LOONGGPU_IMAGE_3D_VIEW_FLAGS)) ||
       (pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D_ARRAY &&
        (image->vk.create_flags & VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT)));
   const bool array_view =
      (pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D_ARRAY &&
       image->vk.image_type == VK_IMAGE_TYPE_2D) ||
      (pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_1D_ARRAY &&
       image->vk.image_type == VK_IMAGE_TYPE_1D);
   const bool cube_array = pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
   const bool cube_view = (pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_CUBE ||
                           cube_array) &&
                          (image->vk.create_flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT);
   if (pCreateInfo->flags ||
       (pCreateInfo->viewType != view_type && !array_view && !cube_view && !volume_slice))
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "view type is incompatible with the image");
   VkImageSubresourceRange resolved;
   const bool combined = image->planes[0] && range->aspectMask == VK_IMAGE_ASPECT_COLOR_BIT;
   VkImageSubresourceRange expanded = *range;
   if (combined)
      expanded.aspectMask = image->vk.aspects;
   if (volume_slice) {
      if (range->aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          range->baseMipLevel >= image->vk.mip_levels ||
          vk_image_subresource_level_count(&image->vk, range) != 1)
         return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
      const uint32_t depth = u_minify(image->vk.extent.depth, range->baseMipLevel);
      if (range->baseArrayLayer >= depth)
         return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
      resolved = *range;
      resolved.levelCount = 1;
      if (resolved.layerCount == VK_REMAINING_ARRAY_LAYERS)
         resolved.layerCount = depth - resolved.baseArrayLayer;
      if (!resolved.layerCount || resolved.layerCount > depth - resolved.baseArrayLayer ||
          (pCreateInfo->viewType == VK_IMAGE_VIEW_TYPE_2D && resolved.layerCount != 1))
         return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   } else if (!loonggpu_image_resolve_range(&image->vk, &expanded, &resolved)) {
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "image view range is outside the image subresource");
   }
   if (!volume_slice && (cube_array ? resolved.layerCount % 6 != 0 :
       !array_view && resolved.layerCount != (cube_view ? 6 : 1)))
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);

   struct loonggpu_image *surface = combined ? image : loonggpu_image_plane(image, resolved.aspectMask);
   if (!surface || !image_view_format_compatible(image, surface, pCreateInfo->format))
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "image view format %u is incompatible with image format %u",
                       pCreateInfo->format, image->vk.format);

   const VkImageViewUsage2CreateInfoKHR *usage2 =
      vk_find_struct_const(pCreateInfo->pNext, IMAGE_VIEW_USAGE_2_CREATE_INFO_KHR);
   const VkImageViewUsageCreateInfo *usage =
      vk_find_struct_const(pCreateInfo->pNext, IMAGE_VIEW_USAGE_CREATE_INFO);
   VkImageUsageFlags2KHR image_usage = vk_image_usage(&image->vk, resolved.aspectMask);
   VkImageUsageFlags2KHR view_usage = usage2 ? usage2->usage : usage ? usage->usage : image_usage;
   if (!view_usage || (view_usage & ~image_usage))
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   const bool block_texel = image->compressed_offset &&
                            !vk_format_is_compressed(pCreateInfo->format);
   if (block_texel &&
       ((pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_2D &&
         pCreateInfo->viewType != VK_IMAGE_VIEW_TYPE_3D) ||
        resolved.levelCount != 1 || resolved.layerCount != 1 ||
        (view_usage & ~(block_view_usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT))))
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
   if ((image->vk.create_flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) &&
       (loonggpu_image_backing_usage(view_usage) &
        ~image_format_usage(pCreateInfo->format, image->vk.image_type, image->vk.tiling)))
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);

   view = vk_image_view_create(&device->vk, pCreateInfo, pAllocator, sizeof(*view));
   if (!view)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   view->block_texel = block_texel;
   if (surface != image)
      view->vk.extent = surface->vk.extent;
   loonggpu_image_view_attach(device, view, surface);

   if (combined) {
      for (unsigned p = 0; p < vk_format_get_plane_count(image->vk.format); p++) {
         struct loonggpu_image *plane = image->planes[p];
         VkImageViewCreateInfo ci = *pCreateInfo;
         ci.pNext = NULL;
         ci.image = loonggpu_image_to_handle(plane);
         ci.format = plane->vk.format;
         ci.components = (VkComponentMapping){0};
         ci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
         VkResult result = loonggpu_CreateImageView(_device, &ci, pAllocator, &view->plane_views[p]);
         if (result != VK_SUCCESS) {
            loonggpu_DestroyImageView(_device, loonggpu_image_view_to_handle(view), pAllocator);
            return result;
         }
      }
   }
   *pView = loonggpu_image_view_to_handle(view);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyImageView(VkDevice _device, VkImageView _view,
                          const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_image_view, view, _view);

   if (!view)
      return;

   for (unsigned p = 0; p < ARRAY_SIZE(view->plane_views) && view->plane_views[p]; p++)
      loonggpu_DestroyImageView(_device, view->plane_views[p], pAllocator);
   simple_mtx_lock(&device->descriptor_lock);
   if (view->image_link.next)
      list_del(&view->image_link);
   list_for_each_entry_safe(struct loonggpu_descriptor_image_write, record,
                            &view->descriptors, view_link) {
      list_del(&record->view_link);
      record->view = NULL;
   }
   simple_mtx_unlock(&device->descriptor_lock);
   vk_image_view_destroy(&device->vk, pAllocator, &view->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateSampler(VkDevice _device,
                       const VkSamplerCreateInfo *pCreateInfo,
                       const VkAllocationCallbacks *pAllocator,
                       VkSampler *pSampler)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   struct loonggpu_sampler *sampler;

   sampler = vk_zalloc2(&device->vk.alloc, pAllocator, sizeof(*sampler), 8,
                        VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!sampler)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_object_base_init(&device->vk, &sampler->base, VK_OBJECT_TYPE_SAMPLER);
   sampler->info = *pCreateInfo;
   sampler->info.pNext = NULL;
   vk_foreach_struct_const(ext, pCreateInfo->pNext) {
      if (ext->sType == VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO)
         sampler->reduction_mode = ((const VkSamplerReductionModeCreateInfo *)ext)->reductionMode;
      else if (ext->sType == VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO) {
         const VkSamplerYcbcrConversionInfo *info = (const void *)ext;
         if (info->conversion)
            sampler->conversion = vk_ycbcr_conversion_from_handle(info->conversion)->state;
      } else
         sampler->unsupported_extension = true;
   }

   *pSampler = loonggpu_sampler_to_handle(sampler);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroySampler(VkDevice _device, VkSampler _sampler,
                        const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_sampler, sampler, _sampler);

   if (!sampler)
      return;

   vk_object_base_finish(&sampler->base);
   vk_free2(&device->vk.alloc, pAllocator, sampler);
}

static bool
loonggpu_sampler_clamp(VkSamplerAddressMode mode, uint8_t *clamp)
{
   switch (mode) {
   case VK_SAMPLER_ADDRESS_MODE_REPEAT:
      *clamp = LOONG_SAMPLER_CLAMP_REPEAT;
      return true;
   case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:
      *clamp = LOONG_SAMPLER_CLAMP_MIRROR_REPEAT;
      return true;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE:
      *clamp = LOONG_SAMPLER_CLAMP_EDGE;
      return true;
   case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE:
      *clamp = LOONG_SAMPLER_CLAMP_MIRROR_EDGE;
      return true;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:
      *clamp = LOONG_SAMPLER_CLAMP_BORDER;
      return true;
   default:
      return false;
   }
}

enum {
   /* Each group has an entry for the six data-format and four number-format
    * bits of the sampled image descriptor. Group zero is transparent black. */
   LOONGGPU_BORDER_OPAQUE_BLACK = 1024,
   LOONGGPU_BORDER_OPAQUE_WHITE = 2048,
};

_Static_assert(LOONG_BORDER_TABLE_SIZE >= 3072 * LOONG_BORDER_TEXEL_SIZE,
               "the border table must fit all three standard colors");

void
loonggpu_border_table_init(void *table)
{
   memset(table, 0, LOONG_BORDER_TABLE_SIZE);
   for (unsigned data = 0; data < 64; data++) {
      for (unsigned number = 0; number < 16; number++) {
         const unsigned format = data | (number << 6);
         for (unsigned white = 0; white < 2; white++) {
            const float color[4] = {white, white, white, 1.0f};
            const unsigned pointer = (white ? LOONGGPU_BORDER_OPAQUE_WHITE :
                                               LOONGGPU_BORDER_OPAQUE_BLACK) | format;
            uint8_t *texel = (uint8_t *)table + pointer * LOONG_BORDER_TEXEL_SIZE;
            loong_pack_border_color_texel(texel, data, number, color);
         }
      }
   }
}

bool
loonggpu_sampler_resolve_border(uint32_t sampler[4], const uint32_t image[8],
                                bool *uses_border_table, bool *fixed_opaque)
{
   struct LG200_SAMPLER_DESCRIPTOR values;
   if (!LG200_SAMPLER_DESCRIPTOR_unpack(sampler, &values))
      return false;
   if (values.clamp_x != LG200_SAMPLER_CLAMP_CLAMP_TO_BORDER &&
       values.clamp_y != LG200_SAMPLER_CLAMP_CLAMP_TO_BORDER &&
       values.clamp_z != LG200_SAMPLER_CLAMP_CLAMP_TO_BORDER)
      return true;

   if (fixed_opaque) {
      *fixed_opaque = values.border_color_pointer != 0;
      if (values.border_color_pointer & LOONGGPU_BORDER_OPAQUE_WHITE)
         values.border_color_type = LG200_SAMPLER_BORDER_COLOR_TYPE_OPAQUE_WHITE;
      else if (*fixed_opaque)
         values.border_color_type = LG200_SAMPLER_BORDER_COLOR_TYPE_OPAQUE_BLACK;
      else
         values.border_color_type = LG200_SAMPLER_BORDER_COLOR_TYPE_TRANSPARENT_BLACK;
      values.border_color_pointer = 0;
      return LG200_SAMPLER_DESCRIPTOR_pack(sampler, &values);
   }

   if (uses_border_table)
      *uses_border_table = true;
   /* Separate samplers acquire the format bits from their paired image at
    * the texture instruction. A combined slot already has both records. */
   if (!values.border_color_pointer || !image)
      return true;

   struct LG200_IMAGE_DESCRIPTOR format;
   if (!LG200_IMAGE_DESCRIPTOR_unpack(image, &format))
      return false;
   values.border_color_pointer |= format.data_format | (format.number_format << 6);
   return LG200_SAMPLER_DESCRIPTOR_pack(sampler, &values);
}

bool
loonggpu_sampler_pack_descriptor(struct loonggpu_sampler *sampler, uint32_t dst[4])
{
   uint8_t clamp[3];

   if (!loonggpu_sampler_clamp(sampler->info.addressModeU, &clamp[0]) ||
       !loonggpu_sampler_clamp(sampler->info.addressModeV, &clamp[1]) ||
       !loonggpu_sampler_clamp(sampler->info.addressModeW, &clamp[2]))
      return false;

   const struct loong_sampler_descriptor values = {
      .clamp = { clamp[0], clamp[1], clamp[2] },
      .border_table_resident = true,
      /* An opaque colour's pointer is resolved against the sampled format. */
      .border_color_pointer = sampler->info.borderColor >= VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE ?
         LOONGGPU_BORDER_OPAQUE_WHITE : sampler->info.borderColor >= VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK ?
         LOONGGPU_BORDER_OPAQUE_BLACK : 0,
      /* VkCompareOp uses the LG200 comparison function order. */
      .compare_function = sampler->info.compareEnable ?
         sampler->info.compareOp : LG200_COMPARE_FUNCTION_NEVER,
      .mip_filter = sampler->info.mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR ?
         LOONG_SAMPLER_MIP_FILTER_LINEAR : LOONG_SAMPLER_MIP_FILTER_NEAREST,
      .min_linear = sampler->info.minFilter == VK_FILTER_LINEAR,
      .mag_linear = sampler->info.magFilter == VK_FILTER_LINEAR,
      .force_unnormalized = sampler->info.unnormalizedCoordinates,
      .filter_mode = sampler->reduction_mode,
      .lod_bias = sampler->info.mipLodBias,
      .min_lod = sampler->info.minLod,
      .max_lod = sampler->info.maxLod,
   };

   return loong_pack_sampler_descriptor(dst, &values);
}

static uint8_t
loonggpu_image_view_channel(VkComponentSwizzle component,
                            const uint8_t swizzle[4], unsigned channel)
{
   switch (component) {
   case VK_COMPONENT_SWIZZLE_IDENTITY:
      return swizzle[channel];
   case VK_COMPONENT_SWIZZLE_ZERO:
      return LOONG_DESCRIPTOR_CHANNEL_ZERO;
   case VK_COMPONENT_SWIZZLE_ONE:
      return LOONG_DESCRIPTOR_CHANNEL_ONE;
   case VK_COMPONENT_SWIZZLE_R:
   case VK_COMPONENT_SWIZZLE_G:
   case VK_COMPONENT_SWIZZLE_B:
   case VK_COMPONENT_SWIZZLE_A:
      return swizzle[component - VK_COMPONENT_SWIZZLE_R];
   default:
      UNREACHABLE("invalid component swizzle");
   }
}

bool
loonggpu_image_pack_descriptor(struct loonggpu_image_view *view,
                               uint32_t dst[8])
{
   const struct loonggpu_image *image = view->image;
   struct loonggpu_image_format_info format;

   if (!image)
      return false;
   const struct loonggpu_image *shadow = loonggpu_packed_view_shadow(image, view->vk.format);
   if (shadow)
      image = shadow;
   if (view->block_texel) {
      const struct loonggpu_image_level *level =
         &image->compressed_levels[view->vk.base_mip_level];
      const bool volume = view->vk.view_type == VK_IMAGE_VIEW_TYPE_3D;
      if (!loonggpu_format_image_info(view->vk.format, &format))
         return false;
      const struct loong_image_descriptor values = {
         .address = image->gpu_va + loonggpu_image_raw_slice_offset(
            image, view->vk.base_mip_level, view->vk.base_array_layer),
         .width = view->vk.extent.width,
         .height = view->vk.extent.height,
         .depth = volume ? view->vk.extent.depth : 1,
         .pitch = level->row_pitch / format.block_size,
         .tiling_index = loonggpu_raw_blocks_tiled(image) ? 2 : 0,
         .type = volume ? LG200_IMAGE_TYPE_3D : LG200_IMAGE_TYPE_2D,
         .data_format = format.data_format,
         .number_format = format.number_format,
         .swizzle = {
            loonggpu_image_view_channel(view->vk.swizzle.r, format.swizzle, 0),
            loonggpu_image_view_channel(view->vk.swizzle.g, format.swizzle, 1),
            loonggpu_image_view_channel(view->vk.swizzle.b, format.swizzle, 2),
            loonggpu_image_view_channel(view->vk.swizzle.a, format.swizzle, 3),
         },
      };
      return loong_pack_image_descriptor(dst, &values);
   }
   const bool depth = view->vk.aspects == VK_IMAGE_ASPECT_DEPTH_BIT &&
                      loonggpu_depth_stencil_input_supported(view->vk.format);
   const bool packed_float_stencil = view->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT;
   const bool z24s8 = view->vk.format == VK_FORMAT_D16_UNORM_S8_UINT ||
                     view->vk.format == VK_FORMAT_D24_UNORM_S8_UINT ||
                     view->vk.format == VK_FORMAT_S8_UINT;
   const bool unorm_depth = z24s8 ||
      view->vk.format == VK_FORMAT_D16_UNORM ||
      view->vk.format == VK_FORMAT_X8_D24_UNORM_PACK32;
   const bool stencil = (z24s8 || packed_float_stencil) &&
                        view->vk.aspects == VK_IMAGE_ASPECT_STENCIL_BIT;
   if (packed_float_stencil && (depth || stencil)) {
      /* The 8-byte element stores float depth followed by stencil in the low
       * byte of the second word. The shader masks that word for stencil. */
      format = (struct loonggpu_image_format_info){
         .block_size = 8,
         .data_format = LG200_IMAGE_DATA_FORMAT_RG32,
         .number_format = stencil ? LG200_IMAGE_NUMBER_FORMAT_UINT : LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .swizzle = {stencil ? LG200_DESCRIPTOR_CHANNEL_Y : LG200_DESCRIPTOR_CHANNEL_X,
                     LG200_DESCRIPTOR_CHANNEL_ZERO, LG200_DESCRIPTOR_CHANNEL_ZERO,
                     LG200_DESCRIPTOR_CHANNEL_ONE},
      };
   } else if (unorm_depth && (depth || stencil)) {
      /* Decode the high 24 bits of Z24 or Z24S8 as UNORM depth.
       * Fetch the low stencil byte through RGBA8_UINT. */
      format = (struct loonggpu_image_format_info){
         .block_size = 4,
         .data_format = stencil ? LG200_IMAGE_DATA_FORMAT_RGBA8 : LG200_IMAGE_DATA_FORMAT_DEPTH,
         .number_format = stencil ? LG200_IMAGE_NUMBER_FORMAT_UINT : LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .swizzle = {LG200_DESCRIPTOR_CHANNEL_X, LG200_DESCRIPTOR_CHANNEL_ZERO,
                     LG200_DESCRIPTOR_CHANNEL_ZERO, LG200_DESCRIPTOR_CHANNEL_ONE},
      };
   } else {
      /* D32 uses the Z32_FLOAT carrier and reads it as R32_FLOAT. */
      if (!loonggpu_decoded_format_info(view->vk.format, &format) &&
          !loonggpu_format_image_info(depth ? VK_FORMAT_R32_SFLOAT : view->vk.format, &format))
         return false;
      if (shadow && loonggpu_format_is_rgba4(view->vk.format)) {
         /* The shadow stores the high nibble in X and the low nibble in W. */
         const struct util_format_description *desc = vk_format_description(view->vk.format);
         for (unsigned c = 0; c < 4; c++)
            format.swizzle[c] = LG200_DESCRIPTOR_CHANNEL_W - desc->swizzle[c];
      }
   }

   /*
    * LOONGGPU_TEX_DESC_PITCH overrides *only* the descriptor's pitch field,
    * leaving the allocation and the upload layout untouched.
    * LOONGGPU_TEX_PITCH changes both, so a run with that one cannot separate
    * "the field is wrong" from "the memory layout is wrong"; this is the
    * single-variable form of the same experiment.
    */
   uint32_t desc_pitch = (uint32_t)((image->row_pitch ? image->row_pitch :
                                     (uint64_t)image->vk.extent.width *
                                        format.block_size) /
                                    format.block_size);
   {
      const char *env = getenv("LOONGGPU_TEX_DESC_PITCH");

      if (env) {
         long texels = strtol(env, NULL, 0);

         if (texels > 0 && texels <= 0x3fff)
            desc_pitch = (uint32_t)texels;
      }
   }

   const unsigned base_level = view->vk.base_mip_level;
   const struct loonggpu_image_level *level = &image->levels[base_level];
   const bool array_1d = view->vk.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY;
   const bool array = array_1d || view->vk.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY ||
                      view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE ||
                      view->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
   const bool layered = array && image->vk.array_layers > 1;
   const bool multisample = image->vk.samples == VK_SAMPLE_COUNT_4_BIT;
   const bool tiled = ((depth || stencil) && loonggpu_depth_layout_tiled(image)) ||
                      loonggpu_color_layout_tiled(image);
   const unsigned descriptor_level = layered ? 0 : base_level;
   if (image->layer_stride)
      desc_pitch = image->levels[descriptor_level].row_pitch / format.block_size;

   uint64_t alternate = 0;
   for (unsigned i = 1; i < image->decoded_surface_count; i++) {
      if (view->vk.format == loonggpu_block_variant(image->vk.format, i))
         alternate = i * image->decoded_surface_stride;
   }
   const struct loong_image_descriptor values = {
      /* The descriptor base is fetched by the hardware: GPU address. */
      .address = image->gpu_va + alternate + (layered ? 0 :
         level->offset + loonggpu_image_slice_offset(image, base_level, view->vk.base_array_layer)),
      .width = u_minify(image->vk.extent.width, descriptor_level),
      .height = u_minify(image->vk.extent.height, descriptor_level),
      .depth = view->vk.extent.depth,
      .pitch = desc_pitch,
      .base_array = array ? view->vk.base_array_layer : 0,
      .last_array = array ? view->vk.base_array_layer + view->vk.layer_count - 1 : 0,
      .data_format = format.data_format,
      .number_format = format.number_format,
      .tiling_index = tiled ? 2 : 0,
      .power_of_two_pad = image->vk.mip_levels > 1,
      .base_level = layered ? base_level : 0,
      .last_level = multisample ? 2 :
         layered ? image->vk.mip_levels - 1 : view->vk.level_count - 1,
      .swizzle = {
         loonggpu_image_view_channel(view->vk.swizzle.r, format.swizzle, 0),
         loonggpu_image_view_channel(view->vk.swizzle.g, format.swizzle, 1),
         loonggpu_image_view_channel(view->vk.swizzle.b, format.swizzle, 2),
         loonggpu_image_view_channel(view->vk.swizzle.a, format.swizzle, 3),
      },
      .type = multisample ? (array ? LG200_IMAGE_TYPE_2D_MULTISAMPLE_ARRAY :
                                    LG200_IMAGE_TYPE_2D_MULTISAMPLE) :
         array_1d ? LG200_IMAGE_TYPE_1D_ARRAY :
         array ? LG200_IMAGE_TYPE_2D_ARRAY : view->vk.view_type == VK_IMAGE_VIEW_TYPE_1D ?
         LG200_IMAGE_TYPE_1D : view->vk.view_type == VK_IMAGE_VIEW_TYPE_3D ?
         LG200_IMAGE_TYPE_3D : LG200_IMAGE_TYPE_2D,
   };

   return loong_pack_image_descriptor(dst, &values);
}


VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_BindImageMemory2(VkDevice device, uint32_t bindInfoCount,
                          const VkBindImageMemoryInfo *pBindInfos)
{
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      const VkBindImageMemoryInfo *bind = &pBindInfos[i];
      struct loonggpu_image *image = loonggpu_image_from_handle(bind->image);
      const VkBindImageMemorySwapchainInfoKHR *wsi =
         vk_find_struct_const(bind->pNext, BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR);
      if (wsi && wsi->swapchain) {
         if (loonggpu_window_swapchain(wsi->swapchain)) {
            uint32_t count = 0;
            loonggpu_GetSwapchainImagesKHR(device, wsi->swapchain, &count, NULL);
            if (wsi->imageIndex >= count)
               return VK_ERROR_INITIALIZATION_FAILED;
            VkDeviceMemory handle = wsi_common_get_memory(wsi->swapchain, wsi->imageIndex);
            if (!handle)
               return VK_ERROR_INITIALIZATION_FAILED;
            struct loonggpu_device_memory *memory = loonggpu_device_memory_from_handle(handle);
            VkResult result = bind_image_memory(device, image, memory->dedicated_image,
                                                handle, 0);
            if (result != VK_SUCCESS)
               return result;
            continue;
         }
         const struct loonggpu_swapchain *chain = loonggpu_swapchain_from_handle(wsi->swapchain);
         if (!image || image->va_token || wsi->imageIndex >= chain->image_count)
            return VK_ERROR_INITIALIZATION_FAILED;
         const struct loonggpu_image *source = chain->images[wsi->imageIndex];
         image->owned_bo = loonggpu_vk_bo_ref(source->owned_bo);
         image->va = source->va;
         image->va_token = source->va_token;
         image->gpu_va = source->gpu_va;
         continue;
      }
      const VkBindImagePlaneMemoryInfo *plane =
         vk_find_struct_const(bind->pNext, BIND_IMAGE_PLANE_MEMORY_INFO);
      if (plane)
         image = loonggpu_image_plane(image, plane->planeAspect);
      if (!image)
         return VK_ERROR_INITIALIZATION_FAILED;
      VkResult result = bind_image_memory(device, image, bind->image, bind->memory, bind->memoryOffset);
      if (result != VK_SUCCESS)
         return result;
   }
   return VK_SUCCESS;
}


/*
 * Invalid usage (pLayout == NULL, an invalid image handle) is not defended:
 * the API returns void, so the caller contract is the only line of defence,
 * exactly as for the other void queries Vulkan defines.
 */
VKAPI_ATTR void VKAPI_CALL
loonggpu_GetImageSubresourceLayout(VkDevice _device, VkImage _image,
                                   const VkImageSubresource *pSubresource,
                                   VkSubresourceLayout *pLayout)
{
   VK_FROM_HANDLE(loonggpu_image, image, _image);

   (void)_device;

   memset(pLayout, 0, sizeof(*pLayout));

   if (image && image->planes[0] && pSubresource) {
      const unsigned i = image_plane_index(pSubresource->aspectMask);
      if (i >= ARRAY_SIZE(image->planes) || !image->planes[i] ||
          pSubresource->mipLevel || pSubresource->arrayLayer >= image->vk.array_layers)
         return;
      const struct loonggpu_image *plane = image->planes[i];
      pLayout->offset = image->vk.create_flags & VK_IMAGE_CREATE_DISJOINT_BIT ? 0 : image->plane_offsets[i];
      pLayout->arrayPitch = plane->layer_stride;
      pLayout->offset += pSubresource->arrayLayer * plane->layer_stride;
      pLayout->rowPitch = plane->row_pitch;
      pLayout->size = plane->level_bytes;
      return;
   }
   /* Offsets are relative to the image, independent of memory binding. */
   if (!image || !pSubresource ||
       pSubresource->mipLevel >= image->vk.mip_levels ||
       pSubresource->arrayLayer >= image->vk.array_layers)
      return;

   const VkImageAspectFlags aspect =
      image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT
         ? VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT
         : linear_image_aspect(image->vk.format);
   if (pSubresource->aspectMask != aspect)
      return;

   if (image->layer_stride) {
      const struct loonggpu_image_level *level = &image->levels[pSubresource->mipLevel];
      pLayout->offset = level->offset + image->layer_stride * pSubresource->arrayLayer;
      pLayout->rowPitch = level->row_pitch;
      pLayout->size = level->size;
      if (image->vk.array_layers > 1)
         pLayout->arrayPitch = image->layer_stride;
      if (image->vk.image_type == VK_IMAGE_TYPE_3D) {
         pLayout->depthPitch = level->size;
         pLayout->size *= u_minify(image->vk.extent.depth, pSubresource->mipLevel);
      }
   } else {
      pLayout->rowPitch = image->row_pitch;
      pLayout->size = image->level_bytes;
   }
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetImageSparseMemoryRequirements2(VkDevice _device,
   const VkImageSparseMemoryRequirementsInfo2 *info, uint32_t *count,
   VkSparseImageMemoryRequirements2 *out)
{
   VK_FROM_HANDLE(loonggpu_image, image, info ? info->image : VK_NULL_HANDLE);
   if (!image || !(image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT)) {
      *count = 0;
      return;
   }
   if (out && !*count)
      return;
   if (out)
      out->memoryRequirements = image->sparse_req;
   *count = 1;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetDeviceImageSparseMemoryRequirements(VkDevice _device,
   const VkDeviceImageMemoryRequirements *info, uint32_t *count,
   VkSparseImageMemoryRequirements2 *out)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   const VkImageCreateInfo *ci = info ? info->pCreateInfo : NULL;
   if (!ci || !(vk_image_create_flags(ci) & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT) ||
       !device->sparse_backend || !device->sparse_backend->format(ci->format, ci->imageType, ci->samples, ci->tiling, NULL)) {
      *count = 0;
      return;
   }
   if (out && !*count)
      return;
   if (out) {
      struct loonggpu_image image = {.vk = {
         .format = ci->format, .image_type = ci->imageType, .extent = ci->extent,
         .tiling = ci->tiling, .mip_levels = ci->mipLevels,
         .array_layers = ci->arrayLayers, .samples = ci->samples,
      }};
      VkFormat shadow;
      bool packed = image_create_info_uses_packed_color(ci, &shadow);
      image.allocation_size = image_layout_size(device, ci, packed, &image);
      if (shadow != VK_FORMAT_UNDEFINED) {
         const VkImageCreateInfo extra = packed_view_shadow_info(ci, shadow);
         image.allocation_size += image_layout_size(device, &extra, false, NULL);
      }
      sparse_image_requirements(device, &image);
      out->memoryRequirements = image.sparse_req;
   }
   *count = 1;
}
