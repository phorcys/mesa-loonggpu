/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loongvk_private.h"

#include "loong_cmd.h"
#include "loongvk_entrypoints.h"

#include "vk_enum_defines.h"
#include "vk_format.h"
#include "vk_log.h"

#include "util/format/format_utils.h"
#include "util/format/u_format.h"

bool
loongvk_ycbcr_format_supported(VkFormat format)
{
   return format == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM ||
          format == VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM;
}

bool
loongvk_format_is_software_packed_color(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
   case VK_FORMAT_A4R4G4B4_UNORM_PACK16:
   case VK_FORMAT_A4B4G4R4_UNORM_PACK16:
   case VK_FORMAT_R5G6B5_UNORM_PACK16:
   case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
      return true;
   default:
      return false;
   }
}

bool
loongvk_pack_software_packed_color(VkFormat format, const void *source,
                                   void *destination)
{
   if (!source || !destination ||
       !loongvk_format_is_software_packed_color(format))
      return false;

   const enum pipe_format pipe_format = vk_format_to_pipe_format(format);
   if (pipe_format == PIPE_FORMAT_NONE)
      return false;

   union pipe_color_union color;
   util_format_unpack_rgba(pipe_format, &color, source, 1);
   util_format_pack_rgba(PIPE_FORMAT_R8G8B8A8_UNORM, destination, &color, 1);
   return true;
}

bool
loongvk_unpack_software_packed_color(VkFormat format, const void *source,
                                     void *destination)
{
   if (!source || !destination ||
       !loongvk_format_is_software_packed_color(format))
      return false;

   const enum pipe_format pipe_format = vk_format_to_pipe_format(format);
   if (pipe_format == PIPE_FORMAT_NONE)
      return false;

   union pipe_color_union color;
   util_format_unpack_rgba(PIPE_FORMAT_R8G8B8A8_UNORM, &color, source, 1);
   util_format_pack_rgba(pipe_format, destination, &color, 1);
   return true;
}

VkFormatFeatureFlags2
loongvk_format_features(VkFormat format, VkImageTiling tiling)
{
   if (loongvk_ycbcr_format_supported(format)) {
      return VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
             VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
             VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT |
             VK_FORMAT_FEATURE_2_COSITED_CHROMA_SAMPLES_BIT |
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT |
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_CHROMA_RECONSTRUCTION_EXPLICIT_BIT |
             /* The FORCEABLE alias must accompany the EXPLICIT bit in the
              * format properties (CTS api.info format_properties checks
              * the pair on the two advertised 4:2:0 formats). */
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_CHROMA_RECONSTRUCTION_EXPLICIT_FORCEABLE_BIT;
   }

   struct loongvk_format_info info;
   if (!loongvk_get_format_info(format, &info) ||
       (info.depth && tiling == VK_IMAGE_TILING_LINEAR))
      return 0;

   /* BC block formats keep the original blocks in a transfer shadow and
    * store CPU-decoded carrier pixels.  Transfers preserve the shadow and
    * compressed destinations refresh their decoded sampling carrier. */
   if (info.cpu_decompressed) {
      VkFormatFeatureFlags2 bc_features =
         VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
         VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
         VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
         VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT;
      const enum pipe_format pipe_format = vk_format_to_pipe_format(format);
      if (pipe_format != PIPE_FORMAT_NONE &&
          !util_format_is_pure_integer(pipe_format))
         bc_features |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
      return bc_features;
   }

   const VkFormatFeatureFlags2 transfer =
      VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
      VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;

   /* Depth images use the tile-2 address mapping of the CPU transfer/clear
    * path, so their optimal layouts support the same basic transfer operations
    * as color images.  Linear depth remains unsupported. */
   VkFormatFeatureFlags2 features = transfer;
   if (!info.depth) {
      features |= VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
                  VK_FORMAT_FEATURE_2_BLIT_DST_BIT;
   } else if (format == VK_FORMAT_D16_UNORM) {
      /* Vulkan 1.0 mandates D16 as a blit source.  No depth format advertises
       * BLIT_DST, so there is no valid depth-blit pair. */
      features |= VK_FORMAT_FEATURE_2_BLIT_SRC_BIT;
   }
   if (info.sampled) {
      features |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT;
      const enum pipe_format pipe_format = vk_format_to_pipe_format(format);
      if (pipe_format != PIPE_FORMAT_NONE &&
          !util_format_is_pure_integer(pipe_format))
         features |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
      if (info.depth)
         features |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
   }
   const bool color = info.color &&
      !(tiling == VK_IMAGE_TILING_LINEAR &&
        (format == VK_FORMAT_R8_UNORM || format == VK_FORMAT_R8G8_UNORM));
   if (color)
      features |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT;
   if (color && info.blendable)
      features |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT;
   if (info.depth || info.stencil)
      features |= VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT;
   if (loongvk_storage_image_format(format))
      features |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT;
   if (format == VK_FORMAT_R32_UINT || format == VK_FORMAT_R32_SINT)
      features |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT;
   return features;
}

static void
loongvk_set_color_info(struct loongvk_format_info *info,
                       uint8_t hardware_format, uint16_t color_swizzle,
                       uint32_t fragment_output_format,
                       enum lco_fragment_export_format fragment_export_format,
                       uint8_t fragment_export_channels, bool blendable)
{
   info->hardware_format = hardware_format;
   info->color_swizzle = color_swizzle;
   info->fragment_output_format = fragment_output_format;
   info->fragment_export_format = fragment_export_format;
   info->fragment_export_channels = fragment_export_channels;
   info->color = true;
   info->blendable = blendable;
}

bool
loongvk_format_uses_tile2_render(VkFormat format)
{
   return format == VK_FORMAT_R8_UNORM || format == VK_FORMAT_R8G8_UNORM ||
          format == VK_FORMAT_R8G8B8A8_UNORM ||
          format == VK_FORMAT_B8G8R8A8_UNORM ||
          loongvk_format_is_software_packed_color(format);
}

bool
loongvk_format_supports_4x_msaa(VkFormat format)
{
   /* Only the packed Z24+S8 tuple is a working LG200 depth attachment.  A
    * D16/X8_D24 allocation may succeed, but no depth-buffer state is emitted
    * for it and depth testing does not run. */
   if (format == VK_FORMAT_D24_UNORM_S8_UINT ||
       format == VK_FORMAT_D16_UNORM_S8_UINT ||
       format == VK_FORMAT_D32_SFLOAT ||
       format == VK_FORMAT_D16_UNORM ||
       /* X8_D24 and S8_UINT are aspect aliases of the same packed Z24+S8 4x
        * carrier (the CTS creates them in the depth_stencil_resolve rows and
        * renderpass2 misc resolve_depth_aspect_that_is_not_present). */
       format == VK_FORMAT_X8_D24_UNORM_PACK32 ||
       format == VK_FORMAT_S8_UINT)
      return true;

   struct loongvk_format_info info;
   const enum pipe_format pipe_format = vk_format_to_pipe_format(format);
   return loongvk_get_format_info(format, &info) && info.color &&
          info.sampled &&
          (format == VK_FORMAT_R8G8B8A8_UNORM ||
           /* BGRA8 shares RGBA8's allocation carrier: the format table maps
            * both to LG200_IMAGE_DATA_FORMAT_RGBA8 and
            * loongvk_format_uses_tile2_render() puts them in the same tile2
            * render family, the byte order lives only in the descriptor
            * swizzle.  The 4x layout is therefore the same tuple the RGBA8
            * rows allocate.  Without this row
            * vkGetPhysicalDeviceImageFormatProperties reports 4x for BGRA8
            * (loongvk_query_supports_4x_msaa) while vkCreateImage rejects it,
            * so an application that honours the query cannot get a
            * multi-sampled BGRA8 backbuffer. */
           format == VK_FORMAT_B8G8R8A8_UNORM ||
           format == VK_FORMAT_B8G8R8A8_SRGB ||
           /* The CTS occlusion_query resolve case allocates its 4x color
            * image as R32G32B32A32_SFLOAT. */
           format == VK_FORMAT_R32G32B32A32_SFLOAT ||
           /* R32G32_SFLOAT is resolved by
            * loongvk_meta_gpu_format_supported(), so the allowlist has to
            * admit it as well. */
           format == VK_FORMAT_R32G32_SFLOAT ||
           /* A2B10G10R10_UNORM_PACK32 is a four-byte texel that
            * loongvk_query_supports_4x_msaa() reports 4x for, so vkCreateImage
            * has to accept it too or an application that honours the query
            * cannot allocate the image
            * (dEQP-VK.image.format_reinterpret.*a2b10g10r10_unorm_pack32
            * .samples_4). */
           format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
           /* A2R10G10B10 shares the RGB10A2 carrier with the row above; only
            * the descriptor swizzle differs, and the 4x readback applies the
            * same swizzle. */
           format == VK_FORMAT_A2R10G10B10_UNORM_PACK32 ||
           /* A8B8G8R8 UNORM/SRGB are the byte-order twins of RGBA8 and
            * share its 4x carrier; the GPU resolve table lists them too. */
           format == VK_FORMAT_A8B8G8R8_UNORM_PACK32 ||
           format == VK_FORMAT_A8B8G8R8_SRGB_PACK32 ||
           /* Formats loongvk_meta_gpu_format_supported() resolves on the
            * GPU.  The query accepts any colour format, so creation has to
            * admit them as well. */
           format == VK_FORMAT_R8G8B8A8_SRGB ||
           format == VK_FORMAT_R8G8_UNORM ||
           format == VK_FORMAT_R8_UNORM ||
           format == VK_FORMAT_R16G16B16A16_UNORM ||
           format == VK_FORMAT_R16G16_UNORM ||
           format == VK_FORMAT_R16_UNORM ||
           format == VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16 ||
           /* The robustness2 bind rows sample 4x R32_SFLOAT views
            * (the sampled_image samples_4 cases). */
           format == VK_FORMAT_R32_SFLOAT);
   /* Pure-integer formats are deliberately NOT admitted: 4x allocation
    * would succeed while the resolve has no path for them
    * (loongvk_meta_gpu_format_supported() lists only UNORM/float, and the
    * meta sampled-view fetch returns zero for a 4x UINT texel), which shows
    * up as wrong pixels instead of VK_ERROR_FORMAT_NOT_SUPPORTED. */
}

/* Image-format-property queries must be consistent with the device
 * framebuffer/sampled sample-count limits: the device advertises 4x for
 * every color/depth/stencil attachment and sampled image, so the query
 * reports 4x for the same family.  This is deliberately separate from
 * loongvk_format_supports_4x_msaa(), which gates actual allocation/layout
 * support: some formats (e.g. X8_D24 and S8_UINT aspect aliases) have no 4x
 * resource layout and must stay closed for creation. */
static bool
loongvk_query_supports_4x_msaa(VkFormat format)
{
   /* The image-format-properties query gates the CTS rows: advertising a
    * sample count the allocator refuses makes a test fail with
    * VK_ERROR_FORMAT_NOT_SUPPORTED from vkCreateImage instead of skipping,
    * and a format with no resolve path cannot be read back correctly even
    * when allocation succeeds.  Report exactly the allocation allowlist
    * instead of accepting every colour format.  This also keeps the
    * pure-integer rows closed: they are not in the allowlist (allocation would
    * succeed but the 4x UINT fetch returns zero). */
   return loongvk_format_supports_4x_msaa(format);
}

bool
loongvk_get_format_info(VkFormat format, struct loongvk_format_info *info)
{
   if (!info)
      return false;

   switch (format) {
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_SRGB: {
      const bool srgb = format == VK_FORMAT_B8G8R8A8_SRGB;
      *info = (struct loongvk_format_info){
         .block_size = 4,
         .storage_size = 4,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
         .image_num_format = srgb ? LG200_IMAGE_NUMBER_FORMAT_SRGB
                                  : LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .sampled_swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_Z,
            LOONG_DESCRIPTOR_CHANNEL_Y,
            LOONG_DESCRIPTOR_CHANNEL_X,
            LOONG_DESCRIPTOR_CHANNEL_W,
         },
         .sampled = true,
      };
      loongvk_set_color_info(
         info, srgb ? LG200_COLOR_HARDWARE_FORMAT_RGBA8_SRGB
                    : LG200_COLOR_HARDWARE_FORMAT_RGBA8,
         0x60a, 0x99, LCO_FRAGMENT_EXPORT_FLOAT16, 2, true);
      return true;
   }
   case VK_FORMAT_D16_UNORM:
      /* The attachment is Z24; this is not a native D16 format. */
      *info = (struct loongvk_format_info){
         .block_size = 2,
         .storage_size = 4,
         .hardware_depth_bits = 24,
         .hardware_format = LG200_DEPTH_HARDWARE_FORMAT_Z24,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_DEPTH,
         .image_num_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .sampled_swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ONE,
         },
         .depth = true,
         .sampled = true,
      };
      return true;
   case VK_FORMAT_X8_D24_UNORM_PACK32:
      *info = (struct loongvk_format_info){
         .block_size = 4,
         .storage_size = 4,
         .hardware_depth_bits = 24,
         .hardware_format = LG200_DEPTH_HARDWARE_FORMAT_Z24,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_DEPTH,
         .image_num_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .sampled_swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ONE,
         },
         .depth = true,
         .sampled = true,
      };
      return true;
   case VK_FORMAT_D32_SFLOAT:
      /* D32 is a floating-point depth format and rides LG200's native
       * 32-bit float depth carrier, exactly as the Gallium loong driver
       * maps PIPE_FORMAT_Z32_FLOAT (loong_resource.c).  The carrier
       * matters for depth *comparison* semantics: the CTS verifier
       * (tcuTexCompareVerifier.cpp execCompare) clamps the compare
       * reference to [0, 1] only for fixed-point depth formats and
       * compares an unclamped reference against floating-point depth.
       * On the Z24/UNORM carrier the hardware applies the fixed-point
       * clamp, so an out-of-range reference (1.1 / -0.1) is compared
       * against a clamped value; the float carrier keeps the unclamped
       * semantics Vulkan requires.
       *
       * Sampling uses R32+FLOAT: the DEPTH image-data format does not
       * decode float words, so the sampled descriptor must read the same
       * 4-byte word through the R32/FLOAT tuple. */
      *info = (struct loongvk_format_info){
         .block_size = 4,
         .storage_size = 4,
         .hardware_depth_bits = 32,
         .hardware_format = LG200_DEPTH_HARDWARE_FORMAT_Z32_FLOAT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R32,
         .image_num_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .sampled_swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ONE,
         },
         .depth = true,
         .sampled = true,
      };
      return true;
   case VK_FORMAT_S8_UINT:
      /* Stencil-only attachment riding the Z24_STENCIL8 carrier: the stencil
       * is the low byte of the 4-byte word. */
      *info = (struct loongvk_format_info){
         .block_size = 1,
         .storage_size = 4,
         .hardware_depth_bits = 24,
         .hardware_format = LG200_DEPTH_HARDWARE_FORMAT_Z24_STENCIL8,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_DEPTH,
         .image_num_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .sampled_swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ONE,
         },
         .stencil = true,
      };
      return true;
   case VK_FORMAT_D16_UNORM_S8_UINT:
      /* D16_UNORM_S8_UINT rides the same Z24+S8 packed carrier as D24S8,
       * exactly as the 1x D16_UNORM rides the wider Z24 backing: the depth
       * is 16-bit UNORM left-aligned in bits 31..8 (loongvk_d16_to_z24) and
       * the stencil is the low byte.  LG200 has no separate Z16S8 surface,
       * and storing the 16-bit depth in the Z24 field keeps the aspect
       * aliasing, the 4x carrier and the stencil descriptors shared with
       * D24S8.  The buffer convention differs and is translated in
       * loongvk_transfer.c: a depth-aspect copy is a 2-byte little-endian
       * uint16, not D24S8's 4-byte word. */
      *info = (struct loongvk_format_info){
         .block_size = 4,
         .storage_size = 4,
         .hardware_depth_bits = 16,
         .hardware_format = LG200_DEPTH_HARDWARE_FORMAT_Z24_STENCIL8,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_DEPTH,
         .image_num_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .sampled_swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ONE,
         },
         .depth = true,
         .stencil = true,
         .sampled = true,
      };
      return true;
   case VK_FORMAT_D24_UNORM_S8_UINT:
      /* LG200 stores Z24 in the high 24 bits and stencil8 in the low byte;
       * this is the same packed surface the Gallium path uses.  Sample-1
       * depth sampling rides the Depth/UNORM descriptor and the compare-first
       * samp_c tuple.  The advertisement matters because DXVK only keeps
       * VK_FORMAT_D24_UNORM_S8_UINT for DXGI_FORMAT_D24_UNORM_S8_UINT when
       * the format has DEPTH_STENCIL_ATTACHMENT|SAMPLED_IMAGE, and otherwise
       * remaps every D3D11/D3D9 depth texture to D32_SFLOAT_S8_UINT, which
       * LG200 does not implement. */
      *info = (struct loongvk_format_info){
         .block_size = 4,
         .storage_size = 4,
         .hardware_depth_bits = 24,
         .hardware_format = LG200_DEPTH_HARDWARE_FORMAT_Z24_STENCIL8,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_DEPTH,
         .image_num_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .sampled_swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ONE,
         },
         .depth = true,
         .stencil = true,
         .sampled = true,
      };
      return true;
   case VK_FORMAT_R5G6B5_UNORM_PACK16:
      /* LG200 has no native 16-bit packed image tuple.  The Vulkan block
       * contract is kept while quantized texels are stored in the RGBA8 tile-2
       * surface, just as D16 uses a wider Z24 backing.
       * R5G6B5 has no alpha channel, so the sampled alpha selector must be
       * ONE (not the backing W): Vulkan border replacement then reads
       * alpha = 1 in CLAMP_TO_BORDER regions exactly as it does for the
       * no-alpha depth formats, without consulting the border table. */
      *info = (struct loongvk_format_info){
         .block_size = 2,
         .storage_size = 4,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
         .image_num_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .sampled_swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X,
            LOONG_DESCRIPTOR_CHANNEL_Y,
            LOONG_DESCRIPTOR_CHANNEL_Z,
            LOONG_DESCRIPTOR_CHANNEL_ONE,
         },
         .sampled = true,
      };
      loongvk_set_color_info(info, LG200_COLOR_HARDWARE_FORMAT_RGBA8, 0x688,
                             0x9, LCO_FRAGMENT_EXPORT_FLOAT16, 2, true);
      return true;
   case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
   case VK_FORMAT_A4R4G4B4_UNORM_PACK16:
   case VK_FORMAT_A4B4G4R4_UNORM_PACK16:
   case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
      /* LG200 has no native 16-bit packed image tuple.  The Vulkan block
       * contract is kept while quantized texels are stored in the RGBA8 tile-2
       * surface, just as D16 uses a wider Z24 backing. */
      *info = (struct loongvk_format_info){
         .block_size = 2,
         .storage_size = 4,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
         .image_num_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .sampled_swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X,
            LOONG_DESCRIPTOR_CHANNEL_Y,
            LOONG_DESCRIPTOR_CHANNEL_Z,
            LOONG_DESCRIPTOR_CHANNEL_W,
         },
         .sampled = true,
      };
      loongvk_set_color_info(info, LG200_COLOR_HARDWARE_FORMAT_RGBA8, 0x688,
                             0x9, LCO_FRAGMENT_EXPORT_FLOAT16, 2, true);
      return true;
   case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
   case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
   case VK_FORMAT_BC2_UNORM_BLOCK:
   case VK_FORMAT_BC3_UNORM_BLOCK:
   case VK_FORMAT_BC7_UNORM_BLOCK:
      *info = (struct loongvk_format_info){
         .block_size = 4,
         .storage_size = 4,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
         .image_num_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .sampled_swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X,
            LOONG_DESCRIPTOR_CHANNEL_Y,
            LOONG_DESCRIPTOR_CHANNEL_Z,
            LOONG_DESCRIPTOR_CHANNEL_W,
         },
         .sampled = true,
         .cpu_decompressed = true,
      };
      return true;
   case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
   case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
   case VK_FORMAT_BC2_SRGB_BLOCK:
   case VK_FORMAT_BC3_SRGB_BLOCK:
   case VK_FORMAT_BC7_SRGB_BLOCK:
      *info = (struct loongvk_format_info){
         .block_size = 4,
         .storage_size = 4,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
         .image_num_format = LG200_IMAGE_NUMBER_FORMAT_SRGB,
         .sampled_swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X,
            LOONG_DESCRIPTOR_CHANNEL_Y,
            LOONG_DESCRIPTOR_CHANNEL_Z,
            LOONG_DESCRIPTOR_CHANNEL_W,
         },
         .sampled = true,
         .cpu_decompressed = true,
      };
      return true;
   case VK_FORMAT_BC4_UNORM_BLOCK:
   case VK_FORMAT_BC4_SNORM_BLOCK:
   case VK_FORMAT_BC5_UNORM_BLOCK:
   case VK_FORMAT_BC5_SNORM_BLOCK:
      /* Decoded single/dual channel onto the RGBA8 carrier. */
      *info = (struct loongvk_format_info){
         .block_size = 4,
         .storage_size = 4,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
         .image_num_format =
            format == VK_FORMAT_BC4_SNORM_BLOCK ||
                  format == VK_FORMAT_BC5_SNORM_BLOCK
               ? LG200_IMAGE_NUMBER_FORMAT_SNORM
               : LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .sampled_swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X,
            format == VK_FORMAT_BC5_UNORM_BLOCK ||
                  format == VK_FORMAT_BC5_SNORM_BLOCK
               ? LOONG_DESCRIPTOR_CHANNEL_Y
               : LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ONE,
         },
         .sampled = true,
         .cpu_decompressed = true,
      };
      return true;
   case VK_FORMAT_BC6H_UFLOAT_BLOCK:
   case VK_FORMAT_BC6H_SFLOAT_BLOCK:
      /* Decoded to an RGBA16F carrier. */
      *info = (struct loongvk_format_info){
         .block_size = 8,
         .storage_size = 8,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA16,
         .image_num_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .sampled_swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X,
            LOONG_DESCRIPTOR_CHANNEL_Y,
            LOONG_DESCRIPTOR_CHANNEL_Z,
            LOONG_DESCRIPTOR_CHANNEL_W,
         },
         .sampled = true,
         .cpu_decompressed = true,
      };
      return true;
   case VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK:
      /* ETC2 is a MANDATORY Vulkan format family, so its sampling rows are
       * not gated by the application: vkGetPhysicalDeviceFormatProperties
       * has to advertise SAMPLED_IMAGE and the pixels have to be right.  The
       * LG200 sampling path is byte-addressed with no compressed-texel
       * decoder, so ETC2 follows the BC contract: the compressed blocks are
       * kept in the image's transfer shadow and the sampleable carrier is
       * CPU-decoded RGBA8 (loongvk_etc.c).  ETC2 blocks are 4x4 like BC, so
       * loongvk_bc_shadow_layout_init and the transfer path need no change. */
      *info = (struct loongvk_format_info){
         .block_size = 4,
         .storage_size = 4,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
         .image_num_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .sampled_swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X,
            LOONG_DESCRIPTOR_CHANNEL_Y,
            LOONG_DESCRIPTOR_CHANNEL_Z,
            LOONG_DESCRIPTOR_CHANNEL_W,
         },
         .sampled = true,
         .cpu_decompressed = true,
      };
      return true;
   case VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK:
      /* sRGB ETC2 decodes to the sRGB carrier, exactly like BC*_SRGB_BLOCK. */
      *info = (struct loongvk_format_info){
         .block_size = 4,
         .storage_size = 4,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
         .image_num_format = LG200_IMAGE_NUMBER_FORMAT_SRGB,
         .sampled_swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X,
            LOONG_DESCRIPTOR_CHANNEL_Y,
            LOONG_DESCRIPTOR_CHANNEL_Z,
            LOONG_DESCRIPTOR_CHANNEL_W,
         },
         .sampled = true,
         .cpu_decompressed = true,
      };
      return true;
   case VK_FORMAT_EAC_R11_UNORM_BLOCK:
   case VK_FORMAT_EAC_R11G11_UNORM_BLOCK:
      /* EAC single/dual channel decodes onto the RGBA8 carrier with the same
       * X[,Y],zero,one swizzle as RGTC1/RGTC2 (BC4/BC5). */
      *info = (struct loongvk_format_info){
         .block_size = 4,
         .storage_size = 4,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
         .image_num_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .sampled_swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X,
            format == VK_FORMAT_EAC_R11G11_UNORM_BLOCK
               ? LOONG_DESCRIPTOR_CHANNEL_Y
               : LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ONE,
         },
         .sampled = true,
         .cpu_decompressed = true,
      };
      return true;
   case VK_FORMAT_EAC_R11_SNORM_BLOCK:
   case VK_FORMAT_EAC_R11G11_SNORM_BLOCK:
      *info = (struct loongvk_format_info){
         .block_size = 4,
         .storage_size = 4,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
         .image_num_format = LG200_IMAGE_NUMBER_FORMAT_SNORM,
         .sampled_swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X,
            format == VK_FORMAT_EAC_R11G11_SNORM_BLOCK
               ? LOONG_DESCRIPTOR_CHANNEL_Y
               : LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ONE,
         },
         .sampled = true,
         .cpu_decompressed = true,
      };
      return true;
   default:
      break;
   }

   uint32_t block_size;
   uint8_t data_format, number_format, swizzle[4];
   if (!loongvk_get_texel_buffer_info(format, &block_size, &data_format,
                                      &number_format, swizzle) ||
       !block_size || block_size > UINT8_MAX)
      return false;
   *info = (struct loongvk_format_info) {
      .block_size = block_size,
      .storage_size = block_size,
      .image_data_format = data_format,
      .image_num_format = number_format,
      .sampled_swizzle = {
         swizzle[0], swizzle[1], swizzle[2], swizzle[3],
      },
      .sampled = true,
   };

   switch (format) {
   case VK_FORMAT_R8_UNORM:
      loongvk_set_color_info(info, LG200_COLOR_HARDWARE_FORMAT_R8, 0xb20,
                             0x9, LCO_FRAGMENT_EXPORT_FLOAT16, 2, true);
      break;
   case VK_FORMAT_R8G8_UNORM:
      loongvk_set_color_info(info, LG200_COLOR_HARDWARE_FORMAT_RG8, 0xb08,
                             0x9, LCO_FRAGMENT_EXPORT_FLOAT16, 2, true);
      break;
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
      loongvk_set_color_info(
         info, (format == VK_FORMAT_R8G8B8A8_SRGB ||
                format == VK_FORMAT_A8B8G8R8_SRGB_PACK32)
                  ? LG200_COLOR_HARDWARE_FORMAT_RGBA8_SRGB
                  : LG200_COLOR_HARDWARE_FORMAT_RGBA8,
         0x688, 0x9, LCO_FRAGMENT_EXPORT_FLOAT16, 2, true);
      break;
   /* The 8- and 16-bit single/double-channel integer formats are sampled and
    * color-attachment formats here; only their *storage image* entry is
    * deliberately absent (loongvk_storage_image_format), because a sub-dword
    * typed load has no lowering in the SSBO path (advertising them as storage
    * images turns NotSupported rows into compile failures). */
   /* SNORM colour attachments.  The hardware has no native SNORM colour
    * format, so the SNORM fragment exports ride the SINT8/SINT16 integer
    * carriers, the same shape the GL driver's loong_color_tile2_render_format
    * and loong_color_blendable_format use.  Blending stays unadvertised for
    * them because it runs on raw integers.  CTS
    * pipeline.monolithic/dynamic_rendering attachment rows gate on
    * VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT here.
    */
   case VK_FORMAT_R8_SNORM:
      loongvk_set_color_info(info, LG200_COLOR_HARDWARE_FORMAT_R8_SINT, 0xb20,
                             0x8, LCO_FRAGMENT_EXPORT_SNORM8, 1, false);
      break;
   case VK_FORMAT_R8G8_SNORM:
      loongvk_set_color_info(info, LG200_COLOR_HARDWARE_FORMAT_RG8_SINT, 0xb08,
                             0x8, LCO_FRAGMENT_EXPORT_SNORM8, 1, false);
      break;
   case VK_FORMAT_R8G8B8A8_SNORM:
   case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
      loongvk_set_color_info(info, LG200_COLOR_HARDWARE_FORMAT_RGBA8_SINT, 0x688,
                             0x8, LCO_FRAGMENT_EXPORT_SNORM8, 1, false);
      break;
   case VK_FORMAT_R16_SNORM:
      loongvk_set_color_info(info, LG200_COLOR_HARDWARE_FORMAT_R16_SINT, 0xb20,
                             0xa, LCO_FRAGMENT_EXPORT_SNORM16, 2, false);
      break;
   case VK_FORMAT_R16G16_SNORM:
      loongvk_set_color_info(info, LG200_COLOR_HARDWARE_FORMAT_RG16_SINT, 0xb08,
                             0xa, LCO_FRAGMENT_EXPORT_SNORM16, 2, false);
      break;
   case VK_FORMAT_R16G16B16A16_SNORM:
      loongvk_set_color_info(info, LG200_COLOR_HARDWARE_FORMAT_RGBA16_SINT, 0x688,
                             0xa, LCO_FRAGMENT_EXPORT_SNORM16, 2, false);
      break;
   case VK_FORMAT_R8_UINT:
   case VK_FORMAT_R8_SINT:
      loongvk_set_color_info(
         info, format == VK_FORMAT_R8_UINT
                  ? LG200_COLOR_HARDWARE_FORMAT_R8_UINT
                  : LG200_COLOR_HARDWARE_FORMAT_R8_SINT,
         0xb20, 0x8,
         format == VK_FORMAT_R8_UINT ? LCO_FRAGMENT_EXPORT_UINT8
                                     : LCO_FRAGMENT_EXPORT_SINT8,
         1, false);
      break;
   case VK_FORMAT_R8G8_UINT:
   case VK_FORMAT_R8G8_SINT:
      loongvk_set_color_info(
         info, format == VK_FORMAT_R8G8_UINT
                  ? LG200_COLOR_HARDWARE_FORMAT_RG8_UINT
                  : LG200_COLOR_HARDWARE_FORMAT_RG8_SINT,
         0xb08, 0x8,
         format == VK_FORMAT_R8G8_UINT ? LCO_FRAGMENT_EXPORT_UINT8
                                       : LCO_FRAGMENT_EXPORT_SINT8,
         1, false);
      break;
   case VK_FORMAT_R8G8B8A8_UINT:
   case VK_FORMAT_A8B8G8R8_UINT_PACK32:
   case VK_FORMAT_R8G8B8A8_SINT:
   case VK_FORMAT_A8B8G8R8_SINT_PACK32:
      loongvk_set_color_info(
         info, format == VK_FORMAT_R8G8B8A8_UINT
                  || format == VK_FORMAT_A8B8G8R8_UINT_PACK32
                  ? LG200_COLOR_HARDWARE_FORMAT_RGBA8_UINT
                  : LG200_COLOR_HARDWARE_FORMAT_RGBA8_SINT,
         0x688, 0x8,
         (format == VK_FORMAT_R8G8B8A8_UINT ||
          format == VK_FORMAT_A8B8G8R8_UINT_PACK32)
            ? LCO_FRAGMENT_EXPORT_UINT8 : LCO_FRAGMENT_EXPORT_SINT8,
         1, false);
      break;
   case VK_FORMAT_R16_UINT:
   case VK_FORMAT_R16_SINT:
      loongvk_set_color_info(
         info, format == VK_FORMAT_R16_UINT
                  ? LG200_COLOR_HARDWARE_FORMAT_R16_UINT
                  : LG200_COLOR_HARDWARE_FORMAT_R16_SINT,
         0xb20, 0xa,
         format == VK_FORMAT_R16_UINT ? LCO_FRAGMENT_EXPORT_UINT16
                                      : LCO_FRAGMENT_EXPORT_SINT16,
         2, false);
      break;
   case VK_FORMAT_R16G16_UINT:
   case VK_FORMAT_R16G16_SINT:
      loongvk_set_color_info(
         info, format == VK_FORMAT_R16G16_UINT
                  ? LG200_COLOR_HARDWARE_FORMAT_RG16_UINT
                  : LG200_COLOR_HARDWARE_FORMAT_RG16_SINT,
         0xb08, 0xa,
         format == VK_FORMAT_R16G16_UINT ? LCO_FRAGMENT_EXPORT_UINT16
                                         : LCO_FRAGMENT_EXPORT_SINT16,
         2, false);
      break;
   case VK_FORMAT_R16G16B16A16_UINT:
   case VK_FORMAT_R16G16B16A16_SINT:
      loongvk_set_color_info(
         info, format == VK_FORMAT_R16G16B16A16_UINT
                  ? LG200_COLOR_HARDWARE_FORMAT_RGBA16_UINT
                  : LG200_COLOR_HARDWARE_FORMAT_RGBA16_SINT,
         0x688, 0xa,
         format == VK_FORMAT_R16G16B16A16_UINT
            ? LCO_FRAGMENT_EXPORT_UINT16 : LCO_FRAGMENT_EXPORT_SINT16,
         2, false);
      break;
   case VK_FORMAT_R32_UINT:
   case VK_FORMAT_R32_SINT:
      loongvk_set_color_info(
         info, format == VK_FORMAT_R32_UINT
                  ? LG200_COLOR_HARDWARE_FORMAT_R32_UINT
                  : LG200_COLOR_HARDWARE_FORMAT_R32_SINT,
         0xb20, 0x2,
         format == VK_FORMAT_R32_UINT ? LCO_FRAGMENT_EXPORT_UINT32
                                      : LCO_FRAGMENT_EXPORT_SINT32,
         1, false);
      break;
   case VK_FORMAT_R32G32_UINT:
   case VK_FORMAT_R32G32_SINT:
      loongvk_set_color_info(
         info, format == VK_FORMAT_R32G32_UINT
                  ? LG200_COLOR_HARDWARE_FORMAT_RG32_UINT
                  : LG200_COLOR_HARDWARE_FORMAT_RG32_SINT,
         0xb08, 0x7,
         format == VK_FORMAT_R32G32_UINT ? LCO_FRAGMENT_EXPORT_UINT32
                                         : LCO_FRAGMENT_EXPORT_SINT32,
         2, false);
      break;
   case VK_FORMAT_R32G32B32A32_UINT:
   case VK_FORMAT_R32G32B32A32_SINT:
      loongvk_set_color_info(
         info, format == VK_FORMAT_R32G32B32A32_UINT
                  ? LG200_COLOR_HARDWARE_FORMAT_RGBA32_UINT
                  : LG200_COLOR_HARDWARE_FORMAT_RGBA32_SINT,
         0x688, 0xc,
         format == VK_FORMAT_R32G32B32A32_UINT
            ? LCO_FRAGMENT_EXPORT_UINT32 : LCO_FRAGMENT_EXPORT_SINT32,
         4, false);
      break;
   case VK_FORMAT_R16_UNORM:
   case VK_FORMAT_R16G16_UNORM:
   case VK_FORMAT_R16G16B16A16_UNORM:
      loongvk_set_color_info(
         info, format == VK_FORMAT_R16_UNORM
                  ? LG200_COLOR_HARDWARE_FORMAT_R16_UINT
                  : format == VK_FORMAT_R16G16_UNORM
                       ? LG200_COLOR_HARDWARE_FORMAT_RG16_UINT
                       : LG200_COLOR_HARDWARE_FORMAT_RGBA16_UINT,
         format == VK_FORMAT_R16_UNORM ? 0xb20
                                       : format == VK_FORMAT_R16G16_UNORM
                                            ? 0xb08 : 0x688,
         0xa, LCO_FRAGMENT_EXPORT_UNORM16, 2, false);
      break;
   case VK_FORMAT_R16_SFLOAT:
   case VK_FORMAT_R16G16_SFLOAT:
   case VK_FORMAT_R16G16B16A16_SFLOAT:
      loongvk_set_color_info(
         info, format == VK_FORMAT_R16_SFLOAT
                  ? LG200_COLOR_HARDWARE_FORMAT_R16_FLOAT
                  : format == VK_FORMAT_R16G16_SFLOAT
                       ? LG200_COLOR_HARDWARE_FORMAT_RG16_FLOAT
                       : LG200_COLOR_HARDWARE_FORMAT_RGBA16_FLOAT,
         format == VK_FORMAT_R16_SFLOAT ? 0xb20
                                        : format == VK_FORMAT_R16G16_SFLOAT
                                             ? 0xb08 : 0x688,
         0x9, LCO_FRAGMENT_EXPORT_FLOAT16, 2, true);
      break;
   case VK_FORMAT_R32_SFLOAT:
   case VK_FORMAT_R32G32_SFLOAT:
   case VK_FORMAT_R32G32B32A32_SFLOAT:
      loongvk_set_color_info(
         info, format == VK_FORMAT_R32_SFLOAT
                  ? LG200_COLOR_HARDWARE_FORMAT_R32_FLOAT
                  : format == VK_FORMAT_R32G32_SFLOAT
                       ? LG200_COLOR_HARDWARE_FORMAT_RG32_FLOAT
                       : LG200_COLOR_HARDWARE_FORMAT_RGBA32_FLOAT,
         format == VK_FORMAT_R32_SFLOAT ? 0xb20
                                        : format == VK_FORMAT_R32G32_SFLOAT
                                             ? 0xb08 : 0x688,
         format == VK_FORMAT_R32_SFLOAT ? 0x1
                                        : format == VK_FORMAT_R32G32_SFLOAT
                                             ? 0x5 : 0xb,
         LCO_FRAGMENT_EXPORT_FLOAT32,
         format == VK_FORMAT_R32_SFLOAT
            ? 1
            : format == VK_FORMAT_R32G32_SFLOAT ? 2 : 4,
         true);
      break;
   case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
      loongvk_set_color_info(
         info, LG200_COLOR_HARDWARE_FORMAT_R11G11B10_FLOAT, 0xa88, 0x9,
         LCO_FRAGMENT_EXPORT_FLOAT32, 4, true);
      break;
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
   case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
   case VK_FORMAT_A2B10G10R10_UINT_PACK32:
      loongvk_set_color_info(
         info, format == VK_FORMAT_A2B10G10R10_UINT_PACK32
                  ? LG200_COLOR_HARDWARE_FORMAT_R32_UINT
                  : LG200_COLOR_HARDWARE_FORMAT_RGB10A2,
         /* A2R10G10B10 stores R in the high bits, exactly like B8G8R8A8, so
          * its colour path needs the same R/B-swapped swizzle.  A2B10G10R10
          * keeps 0x688. */
         format == VK_FORMAT_A2R10G10B10_UNORM_PACK32 ? 0x60a : 0x688,
         format == VK_FORMAT_A2B10G10R10_UINT_PACK32
            ? 0x2 : 0xa,
         format == VK_FORMAT_A2B10G10R10_UINT_PACK32
            ? LCO_FRAGMENT_EXPORT_RGB10A2_UINT
            : LCO_FRAGMENT_EXPORT_RGB10A2,
         format == VK_FORMAT_A2B10G10R10_UINT_PACK32 ? 1 : 2,
         format != VK_FORMAT_A2B10G10R10_UINT_PACK32);
      break;
   default:
      break;
   }
   return true;
}

bool
loongvk_get_texel_buffer_info(VkFormat format, uint32_t *block_size,
                              uint8_t *data_format, uint8_t *number_format,
                              uint8_t swizzle[4])
{
   if (!block_size || !data_format || !number_format || !swizzle)
      return false;

   *block_size = 0;
   *data_format = 0;
   *number_format = 0;
   swizzle[0] = LOONG_DESCRIPTOR_CHANNEL_X;
   swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_ZERO;
   swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_ZERO;
   swizzle[3] = LOONG_DESCRIPTOR_CHANNEL_ONE;

   switch (format) {
   case VK_FORMAT_R8_UNORM:
   case VK_FORMAT_R8_SNORM:
      *block_size = 1;
      *data_format = LG200_IMAGE_DATA_FORMAT_R8;
      *number_format = format == VK_FORMAT_R8_UNORM
                          ? LG200_IMAGE_NUMBER_FORMAT_UNORM
                          : LG200_IMAGE_NUMBER_FORMAT_SNORM;
      return true;
   /* The 8- and 16-bit single/double-channel integer tuples below have their
    * own case labels: the storage-image whitelist is narrower than the sampled,
    * colour-attachment and texel-buffer tables. */
   case VK_FORMAT_R8_UINT:
      *block_size = 1;
      *data_format = LG200_IMAGE_DATA_FORMAT_R8;
      *number_format = LG200_IMAGE_NUMBER_FORMAT_UINT;
      return true;
   case VK_FORMAT_R8_SINT:
      *block_size = 1;
      *data_format = LG200_IMAGE_DATA_FORMAT_R8;
      *number_format = LG200_IMAGE_NUMBER_FORMAT_SINT;
      return true;
   case VK_FORMAT_R8G8_UNORM:
   case VK_FORMAT_R8G8_SNORM:
      *block_size = 2;
      *data_format = LG200_IMAGE_DATA_FORMAT_RG8;
      *number_format = format == VK_FORMAT_R8G8_UNORM
                          ? LG200_IMAGE_NUMBER_FORMAT_UNORM
                          : LG200_IMAGE_NUMBER_FORMAT_SNORM;
      swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      return true;
   case VK_FORMAT_R8G8_UINT:
      *block_size = 2;
      *data_format = LG200_IMAGE_DATA_FORMAT_RG8;
      *number_format = LG200_IMAGE_NUMBER_FORMAT_UINT;
      swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      return true;
   case VK_FORMAT_R8G8_SINT:
      *block_size = 2;
      *data_format = LG200_IMAGE_DATA_FORMAT_RG8;
      *number_format = LG200_IMAGE_NUMBER_FORMAT_SINT;
      swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      return true;
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_SNORM:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
   case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
      *block_size = 4;
      *data_format = LG200_IMAGE_DATA_FORMAT_RGBA8;
      *number_format = format == VK_FORMAT_R8G8B8A8_UNORM ||
                              format == VK_FORMAT_A8B8G8R8_UNORM_PACK32
                          ? LG200_IMAGE_NUMBER_FORMAT_UNORM
                          : LG200_IMAGE_NUMBER_FORMAT_SNORM;
      swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_Z;
      swizzle[3] = LOONG_DESCRIPTOR_CHANNEL_W;
      return true;
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
      *block_size = 4;
      *data_format = LG200_IMAGE_DATA_FORMAT_RGBA8;
      *number_format = LG200_IMAGE_NUMBER_FORMAT_SRGB;
      swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_Z;
      swizzle[3] = LOONG_DESCRIPTOR_CHANNEL_W;
      return true;
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_SRGB:
      *block_size = 4;
      *data_format = LG200_IMAGE_DATA_FORMAT_RGBA8;
      *number_format = format == VK_FORMAT_B8G8R8A8_SRGB
                          ? LG200_IMAGE_NUMBER_FORMAT_SRGB
                          : LG200_IMAGE_NUMBER_FORMAT_UNORM;
      swizzle[0] = LOONG_DESCRIPTOR_CHANNEL_Z;
      swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_X;
      swizzle[3] = LOONG_DESCRIPTOR_CHANNEL_W;
      return true;
   case VK_FORMAT_R8G8B8A8_UINT:
   case VK_FORMAT_A8B8G8R8_UINT_PACK32:
      *block_size = 4;
      *data_format = LG200_IMAGE_DATA_FORMAT_RGBA8;
      *number_format = LG200_IMAGE_NUMBER_FORMAT_UINT;
      swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_Z;
      swizzle[3] = LOONG_DESCRIPTOR_CHANNEL_W;
      return true;
   case VK_FORMAT_R8G8B8A8_SINT:
   case VK_FORMAT_A8B8G8R8_SINT_PACK32:
      *block_size = 4;
      *data_format = LG200_IMAGE_DATA_FORMAT_RGBA8;
      *number_format = LG200_IMAGE_NUMBER_FORMAT_SINT;
      swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_Z;
      swizzle[3] = LOONG_DESCRIPTOR_CHANNEL_W;
      return true;
   case VK_FORMAT_R16_UNORM:
   case VK_FORMAT_R16_SNORM:
   case VK_FORMAT_R16_SFLOAT:
   case VK_FORMAT_R16_UINT:
   case VK_FORMAT_R16_SINT:
      *block_size = 2;
      *data_format = LG200_IMAGE_DATA_FORMAT_R16;
      *number_format = format == VK_FORMAT_R16_UNORM
                          ? LG200_IMAGE_NUMBER_FORMAT_UNORM
                          : format == VK_FORMAT_R16_SNORM
                               ? LG200_IMAGE_NUMBER_FORMAT_SNORM
                          : format == VK_FORMAT_R16_SFLOAT
                               ? LG200_IMAGE_NUMBER_FORMAT_FLOAT
                               : format == VK_FORMAT_R16_UINT
                                    ? LG200_IMAGE_NUMBER_FORMAT_UINT
                                    : LG200_IMAGE_NUMBER_FORMAT_SINT;
      return true;
   case VK_FORMAT_R16G16_UNORM:
   case VK_FORMAT_R16G16_SNORM:
   case VK_FORMAT_R16G16_UINT:
   case VK_FORMAT_R16G16_SINT:
   case VK_FORMAT_R16G16_SFLOAT:
      *block_size = 4;
      *data_format = LG200_IMAGE_DATA_FORMAT_RG16;
      *number_format = format == VK_FORMAT_R16G16_UNORM
                          ? LG200_IMAGE_NUMBER_FORMAT_UNORM
                          : format == VK_FORMAT_R16G16_SNORM
                               ? LG200_IMAGE_NUMBER_FORMAT_SNORM
                          : format == VK_FORMAT_R16G16_SFLOAT
                               ? LG200_IMAGE_NUMBER_FORMAT_FLOAT
                               : format == VK_FORMAT_R16G16_UINT
                                    ? LG200_IMAGE_NUMBER_FORMAT_UINT
                                    : LG200_IMAGE_NUMBER_FORMAT_SINT;
      swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      return true;
   case VK_FORMAT_R16G16B16A16_UNORM:
   case VK_FORMAT_R16G16B16A16_SNORM:
   case VK_FORMAT_R16G16B16A16_UINT:
   case VK_FORMAT_R16G16B16A16_SINT:
   case VK_FORMAT_R16G16B16A16_SFLOAT:
      *block_size = 8;
      *data_format = LG200_IMAGE_DATA_FORMAT_RGBA16;
      *number_format = format == VK_FORMAT_R16G16B16A16_UNORM
                          ? LG200_IMAGE_NUMBER_FORMAT_UNORM
                          : format == VK_FORMAT_R16G16B16A16_SNORM
                               ? LG200_IMAGE_NUMBER_FORMAT_SNORM
                          : format == VK_FORMAT_R16G16B16A16_SFLOAT
                               ? LG200_IMAGE_NUMBER_FORMAT_FLOAT
                               : format == VK_FORMAT_R16G16B16A16_UINT
                                    ? LG200_IMAGE_NUMBER_FORMAT_UINT
                                    : LG200_IMAGE_NUMBER_FORMAT_SINT;
      swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_Z;
      swizzle[3] = LOONG_DESCRIPTOR_CHANNEL_W;
      return true;
   case VK_FORMAT_R32_SFLOAT:
   case VK_FORMAT_R32_UINT:
   case VK_FORMAT_R32_SINT:
      *block_size = 4;
      *data_format = LG200_IMAGE_DATA_FORMAT_R32;
      *number_format = format == VK_FORMAT_R32_SFLOAT
                          ? LG200_IMAGE_NUMBER_FORMAT_FLOAT
                          : format == VK_FORMAT_R32_UINT
                               ? LG200_IMAGE_NUMBER_FORMAT_UINT
                               : LG200_IMAGE_NUMBER_FORMAT_SINT;
      return true;
   case VK_FORMAT_R32G32_SFLOAT:
   case VK_FORMAT_R32G32_UINT:
   case VK_FORMAT_R32G32_SINT:
      *block_size = 8;
      *data_format = LG200_IMAGE_DATA_FORMAT_RG32;
      *number_format = format == VK_FORMAT_R32G32_SFLOAT
                          ? LG200_IMAGE_NUMBER_FORMAT_FLOAT
                          : format == VK_FORMAT_R32G32_UINT
                               ? LG200_IMAGE_NUMBER_FORMAT_UINT
                               : LG200_IMAGE_NUMBER_FORMAT_SINT;
      swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      return true;
   case VK_FORMAT_R32G32B32_SFLOAT:
   case VK_FORMAT_R32G32B32_UINT:
   case VK_FORMAT_R32G32B32_SINT:
      *block_size = 12;
      *data_format = LG200_IMAGE_DATA_FORMAT_RGB32;
      *number_format = format == VK_FORMAT_R32G32B32_SFLOAT
                          ? LG200_IMAGE_NUMBER_FORMAT_FLOAT
                          : format == VK_FORMAT_R32G32B32_UINT
                               ? LG200_IMAGE_NUMBER_FORMAT_UINT
                               : LG200_IMAGE_NUMBER_FORMAT_SINT;
      swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_Z;
      return true;
   case VK_FORMAT_R32G32B32A32_SFLOAT:
   case VK_FORMAT_R32G32B32A32_UINT:
   case VK_FORMAT_R32G32B32A32_SINT:
      *block_size = 16;
      *data_format = LG200_IMAGE_DATA_FORMAT_RGBA32;
      *number_format = format == VK_FORMAT_R32G32B32A32_SFLOAT
                          ? LG200_IMAGE_NUMBER_FORMAT_FLOAT
                          : format == VK_FORMAT_R32G32B32A32_UINT
                               ? LG200_IMAGE_NUMBER_FORMAT_UINT
                               : LG200_IMAGE_NUMBER_FORMAT_SINT;
      swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_Z;
      swizzle[3] = LOONG_DESCRIPTOR_CHANNEL_W;
      return true;
   case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
      *block_size = 4;
      *data_format = LG200_IMAGE_DATA_FORMAT_R11G11B10;
      *number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT;
      swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_Z;
      return true;
   case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
      *block_size = 4;
      *data_format = LG200_IMAGE_DATA_FORMAT_RGB9E5;
      *number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT;
      /* The RGB9E5 word stores R in bits 0-8, G in bits 9-17, B in bits
       * 18-26, with the shared 5-bit exponent in bits 27-31 (standard
       * EXT_texture_shared_exponent layout).  The LG200 X/Y/Z channels read
       * exactly those fields for data format 34, so the identity X,Y,Z swizzle
       * matches Vulkan's E5B9G9R9 component order, same as B10G11R11. */
      swizzle[0] = LOONG_DESCRIPTOR_CHANNEL_X;
      swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_Z;
      return true;
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
   case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
      *block_size = 4;
      *data_format = LG200_IMAGE_DATA_FORMAT_RGB10A2;
      *number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM;
      /* Identity channel order: the descriptor's X/Y/Z/W fields line up with
       * R/G/B/A for the packed 10:10:10:2 tuple. */
      swizzle[0] = LOONG_DESCRIPTOR_CHANNEL_X;
      swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_Z;
      swizzle[3] = LOONG_DESCRIPTOR_CHANNEL_W;
      return true;
   case VK_FORMAT_A2B10G10R10_UINT_PACK32:
      *block_size = 4;
      *data_format = LG200_IMAGE_DATA_FORMAT_RGB10A2;
      *number_format = LG200_IMAGE_NUMBER_FORMAT_UINT;
      /* The integer variant needs the same identity channel order as the
       * UNORM row above, or texelFetch reads the wrong fields (CTS
       * dEQP-VK.texture.texel_buffer.uniform.packed.
       * a2b10g10r10-uint-pack32). */
      swizzle[0] = LOONG_DESCRIPTOR_CHANNEL_X;
      swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_Z;
      swizzle[3] = LOONG_DESCRIPTOR_CHANNEL_W;
      return true;
   default:
      return false;
   }
}

bool
loongvk_get_vertex_format_info(VkFormat format,
                               struct loong_buffer_descriptor *descriptor,
                               uint8_t *component_count)
{
   if (!descriptor || !component_count)
      return false;

   const enum pipe_format pipe_format = vk_format_to_pipe_format(format);
   const unsigned components = pipe_format == PIPE_FORMAT_NONE
                                  ? 0
                                  : util_format_get_nr_components(pipe_format);
   if (!components || components > 4)
      return false;

   const enum lco_vertex_input_packed packed =
      loong_vertex_packed_format(pipe_format);
   if (packed != LCO_VERTEX_INPUT_DEFAULT) {
      *descriptor = (struct loong_buffer_descriptor) {
         .data_format = LOONG_BUFFER_DATA_FORMAT_R32,
         .number_format = LOONG_BUFFER_NUMBER_FORMAT_UINT,
         .swizzle = {
            LOONG_DESCRIPTOR_CHANNEL_X,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ZERO,
            LOONG_DESCRIPTOR_CHANNEL_ONE,
         },
      };
   } else if (!loong_vertex_buffer_descriptor(pipe_format, descriptor)) {
      return false;
   }

   *component_count = components;
   return true;
}

bool
loongvk_storage_texel_buffer_format(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_SNORM:
   case VK_FORMAT_R8G8B8A8_UINT:
   case VK_FORMAT_R8G8B8A8_SINT:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
   case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
   case VK_FORMAT_A8B8G8R8_UINT_PACK32:
   case VK_FORMAT_A8B8G8R8_SINT_PACK32:
   /* The 32-bit packed 10:10:10:2 tuple: Vulkan 1.0 mandates both uniform and
    * storage texel-buffer support for it, and the storage path is the same
    * formatless one the A8B8G8R8 packed entries use. */
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
   case VK_FORMAT_A2B10G10R10_UINT_PACK32:
   case VK_FORMAT_R16G16B16A16_UINT:
   case VK_FORMAT_R16G16B16A16_SINT:
   case VK_FORMAT_R16G16B16A16_SFLOAT:
   /* The normalized 16-bit RGBA texel tuple: not mandatory for storage texel
    * buffers, but it uses the same 8-byte descriptor path as the integer and
    * float rows, which CTS api.buffer_view.access.storage_texel_buffer
    * exercises. */
   case VK_FORMAT_R16G16B16A16_UNORM:
   case VK_FORMAT_R16G16B16A16_SNORM:
   case VK_FORMAT_R32_UINT:
   case VK_FORMAT_R32_SINT:
   case VK_FORMAT_R32_SFLOAT:
   case VK_FORMAT_R32G32_UINT:
   case VK_FORMAT_R32G32_SINT:
   case VK_FORMAT_R32G32_SFLOAT:
   case VK_FORMAT_R32G32B32A32_UINT:
   case VK_FORMAT_R32G32B32A32_SINT:
   case VK_FORMAT_R32G32B32A32_SFLOAT:
      return true;
   default:
      return false;
   }
}

bool
loongvk_storage_image_format(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_SNORM:
   case VK_FORMAT_R8G8B8A8_UINT:
   case VK_FORMAT_R8G8B8A8_SINT:
   case VK_FORMAT_R16G16B16A16_UINT:
   case VK_FORMAT_R16G16B16A16_SINT:
   case VK_FORMAT_R16G16B16A16_SFLOAT:
   case VK_FORMAT_R32_UINT:
   case VK_FORMAT_R32_SINT:
   case VK_FORMAT_R32_SFLOAT:
   case VK_FORMAT_R32G32_UINT:
   case VK_FORMAT_R32G32_SINT:
   case VK_FORMAT_R32G32_SFLOAT:
   case VK_FORMAT_R32G32B32A32_UINT:
   case VK_FORMAT_R32G32B32A32_SINT:
   case VK_FORMAT_R16G16_UINT:
   case VK_FORMAT_R16G16_SINT:
   /* R16G16_SFLOAT is a 4-byte texel, which the SSBO lowering handles; the
    * 2-byte R16_* forms stay unadvertised because the SSBO path rejects
    * sub-dword components, and advertising them turns NotSupported rows into
    * pipeline failures.
    */
   case VK_FORMAT_R16G16_SFLOAT:
   case VK_FORMAT_R32G32B32A32_SFLOAT:
   /* The packed 10:10:10:2 tuple.  Not mandatory for storage images, but the
    * storage machinery is the same one the texel-buffer rows verify and the
    * pipe-format gate already accepts it, so the CTS image.load_store /
    * image.store with_format rows can run instead of reporting NotSupported. */
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
   case VK_FORMAT_A2B10G10R10_UINT_PACK32:
      return true;
   default:
      return false;
   }
}

uint32_t
loongvk_format_size(VkFormat format)
{
   struct loongvk_format_info info;
   return loongvk_get_format_info(format, &info) ? info.block_size : 0;
}

uint32_t
loongvk_format_storage_size(VkFormat format)
{
   struct loongvk_format_info info;
   return loongvk_get_format_info(format, &info) ? info.storage_size : 0;
}

uint32_t
loongvk_d16_to_z24(uint16_t value)
{
   return _mesa_unorm_to_unorm(value, 16, 24) << 8;
}

uint16_t
loongvk_z24_to_d16(uint32_t value)
{
   return _mesa_unorm_to_unorm(value >> 8, 24, 16);
}

/* Combine the four 4x carrier words of one depth/stencil texel for a resolve
 * (VK_KHR_depth_stencil_resolve; loongvk_meta_resolve_depth reads the words and
 * writes the result back through the same carrier).  src[] is in *Vulkan*
 * sample order: src[i] is the carrier of the sample the application calls i,
 * i.e. the hardware slot loongvk_ms_sample_slot(i) (loongvk_private.h).
 *
 * Every depth/stencil surface this driver lays out stores the depth as an
 * N-bit UNORM left-aligned in bits 31..8 (loongvk_d16_to_z24) and the stencil
 * in the low byte, so:
 *   - SAMPLE_ZERO takes src[0];
 *   - MIN/MAX compare the raw words for the depth aspect (valid for the
 *     fixed-point carriers and for non-negative IEEE floats alike) and the low
 *     byte for the stencil aspect, returning the whole winning word;
 *   - AVERAGE decodes the depth field, averages the four samples and
 *     re-encodes it, keeping the sample-0 stencil byte (the two aspects are
 *     resolved as separate operations).  Vulkan forbids AVERAGE for stencil.
 *
 * Returns false when the combination has no supported form. */
bool
loongvk_resolve_combine_words(VkResolveModeFlagBits mode, VkFormat format,
                              bool stencil_aspect, const uint32_t src[4],
                              uint32_t *dst)
{
   if (!src || !dst)
      return false;
   switch (mode) {
   case VK_RESOLVE_MODE_SAMPLE_ZERO_BIT:
      *dst = src[0];
      return true;
   case VK_RESOLVE_MODE_MIN_BIT:
   case VK_RESOLVE_MODE_MAX_BIT: {
      const bool want_max = mode == VK_RESOLVE_MODE_MAX_BIT;
      uint32_t best = src[0];
      for (unsigned i = 1; i < 4; i++) {
         const uint32_t have = stencil_aspect ? (best & 0xffu) : (best >> 8);
         const uint32_t next = stencil_aspect ? (src[i] & 0xffu) : (src[i] >> 8);
         if (want_max ? next > have : next < have)
            best = src[i];
      }
      *dst = best;
      return true;
   }
   case VK_RESOLVE_MODE_AVERAGE_BIT: {
      if (stencil_aspect)
         return false;
      if (format == VK_FORMAT_D32_SFLOAT ||
          format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
         float sum = 0.0f;
         for (unsigned i = 0; i < 4; i++) {
            float value;
            memcpy(&value, &src[i], sizeof(value));
            sum += value;
         }
         sum *= 0.25f;
         uint32_t word;
         memcpy(&word, &sum, sizeof(word));
         *dst = word;
      } else {
         uint64_t sum = 0;
         for (unsigned i = 0; i < 4; i++)
            sum += (uint64_t)(src[i] >> 8);
         const uint32_t average = (uint32_t)((sum + 2u) / 4u);
         *dst = (average << 8) | (src[0] & 0xffu);
      }
      return true;
   }
   default:
      return false;
   }
}

bool
loongvk_pack_clear_color(VkFormat format, const VkClearColorValue *color,
                         void *packed, size_t packed_capacity,
                         uint32_t *packed_size)
{
   struct loongvk_format_info info;
   if (!color || !packed || !packed_size ||
       !loongvk_get_format_info(format, &info) || info.depth ||
       !info.storage_size || info.storage_size > packed_capacity)
      return false;

   enum pipe_format pipe_format = vk_format_to_pipe_format(format);
   if (pipe_format == PIPE_FORMAT_NONE)
      return false;

   if (loongvk_format_is_software_packed_color(format)) {
      uint8_t packed_color[sizeof(uint16_t)] = {0};
      union pipe_color_union quantized;
      util_format_pack_rgba(pipe_format, packed_color, color, 1);
      util_format_unpack_rgba(pipe_format, &quantized, packed_color, 1);
      memset(packed, 0, packed_capacity);
      util_format_pack_rgba(PIPE_FORMAT_R8G8B8A8_UNORM, packed, &quantized,
                            1);
      *packed_size = info.storage_size;
      return true;
   }

   memset(packed, 0, packed_capacity);
   util_format_pack_rgba(pipe_format, packed, color, 1);
   *packed_size = info.storage_size;
   return true;
}

bool
loongvk_pack_color(VkFormat format, const VkClearColorValue *color,
                   uint32_t *packed)
{
   struct loongvk_format_info info;
   uint32_t packed_size;
   return packed && loongvk_get_format_info(format, &info) && info.color &&
          loongvk_pack_clear_color(format, color, packed, sizeof(*packed),
                                   &packed_size) &&
          packed_size == sizeof(*packed);
}

bool
loongvk_pack_depth(VkFormat format, float depth, uint32_t *packed)
{
   if (!packed)
      return false;

   switch (format) {
   case VK_FORMAT_D16_UNORM:
      *packed = loongvk_d16_to_z24(_mesa_float_to_unorm(depth, 16));
      return true;
   case VK_FORMAT_X8_D24_UNORM_PACK32:
      *packed = _mesa_float_to_unorm(depth, 24) << 8;
      return true;
   case VK_FORMAT_D32_SFLOAT:
      /* D32 rides the Z32_FLOAT carrier: the 4-byte word is the IEEE
       * float itself (no UNORM quantisation), matching the Gallium loong
       * driver's bit-cast for PIPE_FORMAT_Z32_FLOAT. */
      memcpy(packed, &depth, sizeof(depth));
      return true;
   case VK_FORMAT_D16_UNORM_S8_UINT:
      *packed = loongvk_d16_to_z24(_mesa_float_to_unorm(depth, 16));
      return true;
   case VK_FORMAT_D24_UNORM_S8_UINT:
      *packed = _mesa_float_to_unorm(depth, 24) << 8;
      return true;
   default:
      return false;
   }
}

bool
loongvk_merge_d24s8_clear(uint32_t old_value, uint32_t clear_value,
                          VkImageAspectFlags aspects, uint32_t *merged)
{
   if (!merged || !aspects ||
       (aspects & ~(VK_IMAGE_ASPECT_DEPTH_BIT |
                    VK_IMAGE_ASPECT_STENCIL_BIT)))
      return false;

   *merged = (aspects & VK_IMAGE_ASPECT_DEPTH_BIT)
                ? clear_value & ~UINT32_C(0xff)
                : old_value & ~UINT32_C(0xff);
   *merged |= (aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
                 ? clear_value & UINT32_C(0xff)
                 : old_value & UINT32_C(0xff);
   return true;
}

static VkFormatFeatureFlags2
loongvk_buffer_format_features(VkFormat format)
{
   VkFormatFeatureFlags2 features = 0;
   uint32_t block_size;
   uint8_t data_format, number_format, swizzle[4];
   if (loongvk_get_texel_buffer_info(format, &block_size, &data_format,
                                     &number_format, swizzle))
      features |= VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT;
   if (loongvk_storage_texel_buffer_format(format))
      features |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT;
   if (format == VK_FORMAT_R32_UINT || format == VK_FORMAT_R32_SINT)
      features |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;
   struct loong_buffer_descriptor vertex = {0};
   uint8_t components = 0;
   if (loongvk_get_vertex_format_info(format, &vertex, &components))
      features |= VK_FORMAT_FEATURE_2_VERTEX_BUFFER_BIT;
   return features;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_GetPhysicalDeviceFormatProperties2(
   VkPhysicalDevice physicalDevice, VkFormat format,
   VkFormatProperties2 *pFormatProperties)
{
   VkFormatFeatureFlags2 linear =
      loongvk_format_features(format, VK_IMAGE_TILING_LINEAR);
   VkFormatFeatureFlags2 optimal =
      loongvk_format_features(format, VK_IMAGE_TILING_OPTIMAL);
   VkFormatFeatureFlags2 buffer = loongvk_buffer_format_features(format);

   /* LOONGVK_HIDE_FP16_RT drops the colour-attachment feature from the 16-bit
    * float formats, so an application that picks its render-target format from
    * CheckDeviceFormat sees them as non-attachment formats.  Unset by
    * default. */
   if (getenv("LOONGVK_HIDE_FP16_RT") &&
       (format == VK_FORMAT_R16G16B16A16_SFLOAT ||
        format == VK_FORMAT_R16G16_SFLOAT)) {
      optimal &= ~(VkFormatFeatureFlags2)VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT;
      linear &= ~(VkFormatFeatureFlags2)VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT;
   }

   pFormatProperties->formatProperties = (VkFormatProperties) {
      .linearTilingFeatures = vk_format_features2_to_features(linear),
      .optimalTilingFeatures = vk_format_features2_to_features(optimal),
      .bufferFeatures = vk_format_features2_to_features(buffer),
   };

   vk_foreach_struct(ext, pFormatProperties->pNext) {
      switch (ext->sType) {
      case VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3: {
         VkFormatProperties3 *properties = (void *)ext;
         properties->linearTilingFeatures = linear;
         properties->optimalTilingFeatures = optimal;
         properties->bufferFeatures = buffer;
         break;
      }
      case VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT: {
         VkDrmFormatModifierPropertiesListEXT *properties = (void *)ext;
         /* LoongVK exposes exactly one external layout: DRM_FORMAT_MOD_LINEAR
          * (the row-major layout the image-layout code already produces for
          * scanout/linear images).  Reporting a real modifier instead of zero
          * is what lets the Wayland WSI negotiate the compositor's dmabuf
          * feedback and take the native, no-blit path; with an empty list the
          * WSI is forced onto the legacy DRM_FORMAT_MOD_INVALID fallback and
          * loses the ability to match the compositor's preferred modifier.
          * Only colour-attachment-capable formats are listed, matching the
          * filter the WSI applies when it builds its format table. */
         uint32_t count = 0;
         if (linear & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT) {
            if (properties->pDrmFormatModifierProperties &&
                properties->drmFormatModifierCount > 0) {
               properties->pDrmFormatModifierProperties[0] =
                  (VkDrmFormatModifierPropertiesEXT) {
                     .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
                     .drmFormatModifierPlaneCount = 1,
                     .drmFormatModifierTilingFeatures =
                        vk_format_features2_to_features(linear),
                  };
            }
            count = 1;
         }
         properties->drmFormatModifierCount = count;
         break;
      }
      case VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT: {
         VkDrmFormatModifierPropertiesList2EXT *properties = (void *)ext;
         uint32_t count = 0;
         if (linear & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT) {
            if (properties->pDrmFormatModifierProperties &&
                properties->drmFormatModifierCount > 0) {
               properties->pDrmFormatModifierProperties[0] =
                  (VkDrmFormatModifierProperties2EXT) {
                     .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
                     .drmFormatModifierPlaneCount = 1,
                     .drmFormatModifierTilingFeatures = linear,
                  };
            }
            count = 1;
         }
         properties->drmFormatModifierCount = count;
         break;
      }
      default:
         vk_debug_ignored_stype(ext->sType);
         break;
      }
   }
}

static VkResult
loongvk_validate_image_format(const VkPhysicalDeviceImageFormatInfo2 *info,
                              VkFormatFeatureFlags2 features)
{
   struct loongvk_format_info format;
   const bool ycbcr = loongvk_ycbcr_format_supported(info->format);
   /* Either compatibility flag lets a 3D image be attached through its
    * 2D/2D_ARRAY slice views: VUID-VkImageViewCreateInfo-image-02724 /
    * -subresourceRange-02725 / -01483 all describe the core
    * VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT as covering both view types, and
    * dEQP-VK.pipeline.monolithic.render_to_image.core.3d.* queries this
    * combination with that flag alone before creating the image. */
   const bool view_2d_3d =
      info->type == VK_IMAGE_TYPE_3D &&
      (info->flags & (VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT |
                      VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT));
   if (!features ||
       (!ycbcr && !loongvk_get_format_info(info->format, &format)) ||
       (info->type != VK_IMAGE_TYPE_1D && info->type != VK_IMAGE_TYPE_2D &&
        info->type != VK_IMAGE_TYPE_3D) ||
       (info->tiling != VK_IMAGE_TILING_LINEAR &&
        info->tiling != VK_IMAGE_TILING_OPTIMAL &&
        info->tiling != VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) ||
       (info->flags & ~(VK_IMAGE_CREATE_ALIAS_BIT |
                        VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
                        VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                        VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT |
                        /* 2D_ARRAY views of a 3D image are supported (and
                         * required for slice-wise attachment use), and
                         * loongvk_CreateImage accepts the flag, so the
                         * format-properties query has to admit it too -
                         * otherwise the query fails and validation reports
                         * VUID-VkImageCreateInfo-imageCreateMaxMipLevels-02251
                         * for every such image. */
                        VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT |
                        VK_IMAGE_CREATE_EXTENDED_USAGE_BIT)) ||
       ((info->flags & VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT) &&
        info->type != VK_IMAGE_TYPE_3D) ||
       (ycbcr && (info->type != VK_IMAGE_TYPE_2D ||
                  (info->flags &
                   ~(VK_IMAGE_CREATE_ALIAS_BIT |
                     VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT)))) ||
       ((info->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
        (info->type != VK_IMAGE_TYPE_2D || !format.sampled)) ||
       (info->tiling == VK_IMAGE_TILING_LINEAR &&
        (info->type == VK_IMAGE_TYPE_3D ||
         (info->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT))))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   VkImageUsageFlags supported = 0;
   if (features & VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT)
      supported |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
   if (features & VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT)
      supported |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   if (features & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT)
      supported |= VK_IMAGE_USAGE_SAMPLED_BIT;
   if (features & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT)
      supported |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   if (features &
       (VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT))
      supported |= VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
   if (features & VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT)
      supported |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   if (features & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT)
      supported |= VK_IMAGE_USAGE_STORAGE_BIT;
   /* VK_EXT_attachment_feedback_loop_layout: an image that can be both an
    * attachment and sampled may carry the feedback-loop usage bit; the
    * layout is a label in LoongVK (see the image-creation contract). */
   if ((features &
        (VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
         VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) &&
       (features &
        (VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
         VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT)))
      supported |= VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
   /* Transient attachments ride a dedicated lazily-allocated memory type
    * (loongvk_init_memory_properties adds DEVICE_LOCAL|LAZILY_ALLOCATED on
    * the VRAM heap), so the usage is admitted for every attachment format.
    * vkCreateImage accepts the bit on the same contract (supported_usage in
    * loongvk_image_layout_init), keeping the query and the create path
    * consistent - real applications require this: vkgears allocates its
    * depth buffer with DEPTH_STENCIL|TRANSIENT, and modern vulkaninfo
    * verifies the pair via FillImageTypeSupport (query then create). */
   if (features &
       (VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT))
      supported |= VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;

   if (info->usage & ~supported)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   if ((info->usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
       !loongvk_storage_image_format(info->format))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   /* Depth/stencil 1D/3D images are not advertised; 1D/3D color
    * attachment queries must still succeed because the per-format
    * optimal features carry COLOR_ATTACHMENT for 2D rendering and CTS
    * treats the 1D/3D optimal COLOR_ATTACHMENT combinations as required. */
   if (info->type != VK_IMAGE_TYPE_2D && !view_2d_3d &&
       (info->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_GetPhysicalDeviceImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceImageFormatInfo2 *pImageFormatInfo,
   VkImageFormatProperties2 *pImageFormatProperties)
{
   VkPhysicalDeviceImageFormatInfo2 effective_info = *pImageFormatInfo;
   const VkImageStencilUsageCreateInfo *stencil_usage =
      vk_find_struct_const(pImageFormatInfo->pNext,
                           IMAGE_STENCIL_USAGE_CREATE_INFO);

   /* VK_KHR_extended_flags: when the 64-bit structs are chained they are
    * authoritative and the legacy 32-bit usage/flags fields of
    * VkPhysicalDeviceImageFormatInfo2 must be ignored.  CTS chains
    * VkImageUsageFlags2CreateInfoKHR (-> VkImageCreateFlags2CreateInfoKHR)
    * and deliberately *swaps* imageFormatInfo.usage and .flags to catch a
    * driver that reads them anyway (vktApiFeatureInfo.cpp:8203), then requires
    * this query to agree with the plain
    * vkGetPhysicalDeviceImageFormatProperties() call.  Usage/flags bits this
    * driver cannot describe (the high 32) are rejected rather than truncated,
    * so an unsupported 64-bit usage cannot silently become a supported
    * 32-bit one. */
   {
      const VkImageUsageFlags2CreateInfoKHR *usage2 =
         vk_find_struct_const(pImageFormatInfo->pNext,
                              IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR);
      const VkImageCreateFlags2CreateInfoKHR *create_flags2 =
         vk_find_struct_const(pImageFormatInfo->pNext,
                              IMAGE_CREATE_FLAGS_2_CREATE_INFO_KHR);

      if (usage2) {
         if (usage2->usage >> 32) {
            pImageFormatProperties->imageFormatProperties =
               (VkImageFormatProperties){0};
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
         }
         effective_info.usage = (VkImageUsageFlags)usage2->usage;
      }
      if (create_flags2) {
         if (create_flags2->flags >> 32) {
            pImageFormatProperties->imageFormatProperties =
               (VkImageFormatProperties){0};
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
         }
         effective_info.flags = (VkImageCreateFlags)create_flags2->flags;
      }
   }

   /* VK_EXT_separate_stencil_usage query path mirrors the image-create
    * contract: the stencil aspect usage is stencilUsage while the other
    * aspects use VkPhysicalDeviceImageFormatInfo2::usage.  The attachment
    * and transient bits must agree between the two (otherwise the queried
    * combination is contradictory and cannot describe any image). */
   if (stencil_usage &&
       vk_format_has_stencil(pImageFormatInfo->format)) {
      const VkImageUsageFlags consistency =
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
         VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
      if ((effective_info.usage ^ stencil_usage->stencilUsage) & consistency)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   if (stencil_usage)
      effective_info.usage |= stencil_usage->stencilUsage;

   /* VK_EXT_image_drm_format_modifier: the only external modifier LoongVK
    * exposes is DRM_FORMAT_MOD_LINEAR, and such an image is allocated with the
    * linear layout.  Resolve the modifier tiling to LINEAR up front so the
    * feature lookup, validation and the reported limits below all describe
    * the same linear image the create path will build.  A request for any
    * other modifier cannot be satisfied, so report it unsupported. */
   if (effective_info.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      const VkPhysicalDeviceImageDrmFormatModifierInfoEXT *mod_info =
         vk_find_struct_const(pImageFormatInfo->pNext,
                              PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT);
      if (!mod_info || mod_info->drmFormatModifier != DRM_FORMAT_MOD_LINEAR) {
         pImageFormatProperties->imageFormatProperties =
            (VkImageFormatProperties){0};
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      }
      effective_info.tiling = VK_IMAGE_TILING_LINEAR;
   }
   const VkPhysicalDeviceImageFormatInfo2 *info = &effective_info;

   VkFormatFeatureFlags2 features = loongvk_format_features(
      info->format, info->tiling);
   VkResult result =
      loongvk_validate_image_format(info, features);
   if (result != VK_SUCCESS) {
      /* The non-2 API wrapper copies this struct even on failure, so leave a
       * well-defined empty result rather than stale stack garbage. */
      pImageFormatProperties->imageFormatProperties =
         (VkImageFormatProperties){0};
      return result;
   }

   const bool linear = info->tiling == VK_IMAGE_TILING_LINEAR;
   const bool cube = info->flags &
                     VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
   const bool ycbcr = loongvk_ycbcr_format_supported(info->format);
   const bool supports_msaa =
      !linear && !cube && info->type == VK_IMAGE_TYPE_2D &&
      !(info->usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
      loongvk_query_supports_4x_msaa(info->format);
   VkExtent3D max_extent;
   uint32_t max_mip_levels, max_array_layers;
   switch (info->type) {
   case VK_IMAGE_TYPE_1D:
      max_extent = (VkExtent3D) {8192, 1, 1};
      max_mip_levels = linear ? 1 : 14;
      max_array_layers = linear ? 1 : 256;
      break;
   case VK_IMAGE_TYPE_2D:
      max_extent = cube ? (VkExtent3D) {4096, 4096, 1}
                        : (VkExtent3D) {8192, 8192, 1};
      max_mip_levels = linear ? 1 : cube ? 13 : 14;
      max_array_layers = linear ? 1 : 256;
      break;
   case VK_IMAGE_TYPE_3D:
      max_extent = (VkExtent3D) {256, 256, 256};
      max_mip_levels = 9;
      max_array_layers = 1;
      break;
   default:
      UNREACHABLE("invalid image type");
   }
   if (ycbcr) {
      max_mip_levels = 1;
      max_array_layers = 1;
   }

   pImageFormatProperties->imageFormatProperties = (VkImageFormatProperties) {
      .maxExtent = max_extent,
      .maxMipLevels = max_mip_levels,
      .maxArrayLayers = max_array_layers,
      .sampleCounts = VK_SAMPLE_COUNT_1_BIT |
                      (supports_msaa ? VK_SAMPLE_COUNT_4_BIT : 0),
      .maxResourceSize = UINT32_MAX,
   };

   VkSamplerYcbcrConversionImageFormatProperties *ycbcr_properties =
      vk_find_struct(pImageFormatProperties->pNext,
                     SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES);
   if (ycbcr_properties)
      ycbcr_properties->combinedImageSamplerDescriptorCount =
         ycbcr ? vk_format_get_plane_count(pImageFormatInfo->format) : 1;

   const VkPhysicalDeviceExternalImageFormatInfo *external_info =
      vk_find_struct_const(pImageFormatInfo->pNext,
                           PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO);
   VkExternalImageFormatProperties *external_properties =
      vk_find_struct(pImageFormatProperties->pNext,
                     EXTERNAL_IMAGE_FORMAT_PROPERTIES);
   if (external_properties) {
      external_properties->externalMemoryProperties =
         (VkExternalMemoryProperties) {0};
   }

   if (external_info && external_info->handleType) {
      if (external_info->handleType !=
             VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT &&
          external_info->handleType !=
             VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;

      if (external_properties) {
         external_properties->externalMemoryProperties =
            (VkExternalMemoryProperties) {
               .externalMemoryFeatures =
                  VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                  VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
               .exportFromImportedHandleTypes =
                  VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT |
                  VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
               .compatibleHandleTypes =
                  VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT |
                  VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            };
      }
      pImageFormatProperties->imageFormatProperties.sampleCounts =
         VK_SAMPLE_COUNT_1_BIT;
   }

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_GetPhysicalDeviceSparseImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceSparseImageFormatInfo2 *pFormatInfo,
   uint32_t *pPropertyCount,
   VkSparseImageFormatProperties2 *pProperties)
{
   *pPropertyCount = 0;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_GetPhysicalDeviceExternalBufferProperties(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceExternalBufferInfo *pExternalBufferInfo,
   VkExternalBufferProperties *pExternalBufferProperties)
{
   VkExternalMemoryHandleTypeFlags supported =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT |
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

   pExternalBufferProperties->externalMemoryProperties =
      (VkExternalMemoryProperties) {0};
   if (pExternalBufferInfo->handleType & supported) {
      pExternalBufferProperties->externalMemoryProperties =
         (VkExternalMemoryProperties) {
            .externalMemoryFeatures =
               VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
               VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
            .exportFromImportedHandleTypes = supported,
            .compatibleHandleTypes = supported,
         };
   }
}
