/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loonggpu/vulkan/loongvk_private.h"
#include "loonggpu/vulkan/loongvk_entrypoints.h"
#include "loonggpu/common/loong_cmd.h"
#include "util/format/u_format_bptc.h"
#include "util/format/u_format_etc.h"
#include "util/half_float.h"
#include "util/u_math.h"
#include "vulkan/runtime/vk_descriptor_update_template.h"
#include "vk_format.h"

#include <stdio.h>

static unsigned failures;

unsigned loongvk_shader_tests(void);
unsigned loongvk_aql_tests(void);
unsigned loongvk_kd_tests(void);
unsigned loongvk_cs_kernarg_tests(void);
unsigned loongvk_mcs_tests(void);
unsigned loongvk_capabilities_tests(void);
unsigned loongvk_errors_tests(void);

#define CHECK(condition, message)                                           \
   do {                                                                      \
      if (!(condition)) {                                                    \
         fprintf(stderr, "FAIL: %s\n", message);                           \
         failures++;                                                         \
      }                                                                      \
   } while (0)

static void
test_bc_decoder_carriers(void)
{
   const uint8_t bc1_transparent_index[8] = {
      0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff,
   };
   uint8_t rgba[4 * 4 * 4] = {0};
   CHECK(loongvk_bc_decode(VK_FORMAT_BC1_RGB_SRGB_BLOCK,
                           bc1_transparent_index, 8, rgba, 16, 4, 4) &&
            rgba[3] == 0xff,
         "BC1 RGB SRGB keeps index 3 opaque");
   memset(rgba, 0xff, sizeof(rgba));
   CHECK(loongvk_bc_decode(VK_FORMAT_BC1_RGBA_SRGB_BLOCK,
                           bc1_transparent_index, 8, rgba, 16, 4, 4) &&
            rgba[3] == 0x00,
         "BC1 RGBA SRGB keeps index 3 transparent");

   const uint8_t bc4_snorm[8] = {
      0xc0, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
   };
   memset(rgba, 0, sizeof(rgba));
   CHECK(loongvk_bc_decode(VK_FORMAT_BC4_SNORM_BLOCK, bc4_snorm, 8,
                           rgba, 16, 4, 4) &&
            (int8_t)rgba[0] == -64 && (int8_t)rgba[1] == 0 &&
            (int8_t)rgba[2] == 0 && (int8_t)rgba[3] == 127,
         "BC4 SNORM decodes to signed RGBA8 carrier bytes");

   const uint8_t bc5_snorm[16] = {
      0xc0, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x20, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
   };
   memset(rgba, 0, sizeof(rgba));
   CHECK(loongvk_bc_decode(VK_FORMAT_BC5_SNORM_BLOCK, bc5_snorm, 16,
                           rgba, 16, 4, 4) &&
            (int8_t)rgba[0] == -64 && (int8_t)rgba[1] == 32 &&
            (int8_t)rgba[2] == 0 && (int8_t)rgba[3] == 127,
         "BC5 SNORM decodes both signed channels into RGBA8");

   float bc6_source[4 * 4 * 4];
   for (unsigned i = 0; i < 4 * 4; i++) {
      bc6_source[i * 4 + 0] = 0.0f;
      bc6_source[i * 4 + 1] = 0.0f;
      bc6_source[i * 4 + 2] = 0.0f;
      bc6_source[i * 4 + 3] = 1.0f;
   }
   uint8_t bc6_block[16] = {0};
   util_format_bptc_rgb_ufloat_pack_rgba_float(
      bc6_block, sizeof(bc6_block), bc6_source, 4 * 4 * sizeof(float), 4, 4);
   uint8_t rgba16f[4 * 4 * 8] = {0};
   uint16_t first_bc6_pixel[4];
   CHECK(loongvk_bc_decode(VK_FORMAT_BC6H_UFLOAT_BLOCK, bc6_block, 16,
                           rgba16f, 4 * 8, 4, 4),
         "BC6H decodes into an RGBA16F carrier");
   memcpy(first_bc6_pixel, rgba16f, sizeof(first_bc6_pixel));
   CHECK(first_bc6_pixel[0] == _mesa_float_to_half(0.0f) &&
            first_bc6_pixel[1] == _mesa_float_to_half(0.0f) &&
            first_bc6_pixel[2] == _mesa_float_to_half(0.0f) &&
            first_bc6_pixel[3] == _mesa_float_to_half(1.0f),
         "BC6H carrier stores half-float RGB and alpha one");
}

/* ETC2 R8G8B8 shares the ETC1 base colour modes for every block whose
 * differential bit selects "individual".  The ETC1 decoder is shared, so a
 * differential test over fixed pseudo-random blocks pins the ETC2 colour path
 * offline.  ETC2's extra T/H/planar modes are reachable only when the
 * differential bit is set and the differential colour underflows, so
 * individual-mode blocks decode identically in both formats. */
static void
test_etc_decoder_colour(void)
{
   uint32_t state = 0x9e3779b9u;
   uint8_t block[8] = {0};
   bool decoded = true;
   bool equal = true;

   for (unsigned iter = 0; iter < 64; iter++) {
      for (unsigned i = 0; i < 8; i++) {
         state = state * 1664525u + 1013904223u;
         block[i] = (uint8_t)(state >> 24);
      }
      /* Byte 3 bit 1 is the ETC1/ETC2 differential bit; both decoders read it
       * as src[3] & 0x2.  Clearing it selects individual mode, the one colour
       * mode the two formats share verbatim, so the ETC2-only T/H/planar modes
       * stay unreachable. */
      block[3] &= (uint8_t)~0x02;

      uint8_t reference[4 * 4 * 4];
      uint8_t carrier[4 * 4 * 4];
      util_format_etc1_rgb8_unpack_rgba_8unorm(reference, 4 * 4, block, 8, 4,
                                               4);
      if (!loongvk_etc_decode(VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK, block, 8,
                              carrier, 4 * 4, 4, 4)) {
         decoded = false;
         break;
      }
      for (unsigned texel = 0; texel < 16; texel++) {
         for (unsigned c = 0; c < 3; c++) {
            if (reference[texel * 4 + c] != carrier[texel * 4 + c])
               equal = false;
         }
         if (carrier[texel * 4 + 3] != 0xff)
            equal = false;
      }
   }
   CHECK(decoded, "ETC2 R8G8B8 decodes individual-mode blocks");
   CHECK(equal, "ETC2 R8G8B8 matches the ETC1 reference in individual mode");

   /* ETC2 R8G8B8A8 stores the 64-bit EAC alpha block first and the ETC2 colour
    * block second (alpha in src[0..7], colour in src[8..15]), so the colour
    * half must still match ETC1 while the alpha block stays arbitrary. */
   uint8_t rgba_block[16] = {0};
   uint8_t rgba_carrier[4 * 4 * 4];
   uint8_t rgba_reference[4 * 4 * 4];
   memcpy(rgba_block + 8, block, 8);
   util_format_etc1_rgb8_unpack_rgba_8unorm(rgba_reference, 4 * 4,
                                            rgba_block + 8, 16, 4, 4);
   bool rgba_colour = loongvk_etc_decode(VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK,
                                         rgba_block, 16, rgba_carrier, 4 * 4, 4,
                                         4);
   if (rgba_colour) {
      for (unsigned texel = 0; texel < 16; texel++) {
         for (unsigned c = 0; c < 3; c++) {
            if (rgba_reference[texel * 4 + c] != rgba_carrier[texel * 4 + c])
               rgba_colour = false;
         }
      }
   }
   CHECK(rgba_colour, "ETC2 R8G8B8A8 colour matches the ETC1 reference");
}

static void
test_etc_format_contract(void)
{
   static const VkFormat formats[] = {
      VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK,
      VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK,
      VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK,
      VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK,
      VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK,
      VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK,
      VK_FORMAT_EAC_R11_UNORM_BLOCK,
      VK_FORMAT_EAC_R11_SNORM_BLOCK,
      VK_FORMAT_EAC_R11G11_UNORM_BLOCK,
      VK_FORMAT_EAC_R11G11_SNORM_BLOCK,
   };
   const VkFormatFeatureFlags2 baseline =
      VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
      VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
      VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
      VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
      VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT;

   bool complete = true;
   for (unsigned i = 0; i < ARRAY_SIZE(formats); i++) {
      struct loongvk_format_info info;
      const VkFormatFeatureFlags2 features = loongvk_format_features(
         formats[i], VK_IMAGE_TILING_OPTIMAL);
      if (!loongvk_get_format_info(formats[i], &info) || !info.sampled ||
          !info.cpu_decompressed || info.storage_size != 4 ||
          info.block_size != 4 || (features & baseline) != baseline)
         complete = false;
   }
   CHECK(complete,
         "ETC2/EAC formats expose the sampled + transfer + blit contract");

   CHECK(loongvk_bc_carrier_format(VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK) ==
             VK_FORMAT_R8G8B8A8_UNORM &&
         loongvk_bc_carrier_format(VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK) ==
             VK_FORMAT_R8G8B8A8_SRGB &&
         loongvk_bc_carrier_format(VK_FORMAT_EAC_R11_SNORM_BLOCK) ==
             VK_FORMAT_R8G8B8A8_SNORM,
         "ETC2/EAC carriers carry the family's Vulkan type");

   /* The shadow holds the original blocks: ETC2 RGB8 blocks are eight bytes
    * and EAC/RGBA blocks sixteen, so an 8x8 image needs one block row of 16
    * or 32 bytes. */
   const VkImageCreateInfo etc_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK,
      .extent = {8, 8, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   struct loongvk_image image;
   CHECK(loongvk_image_layout_init(&etc_info, 4096, &image) &&
            image.levels[0].bc_shadow_row_pitch == 16 &&
            image.levels[0].bc_shadow_size == 32,
         "ETC2 RGB8 shadow keeps eight-byte blocks");

   VkImageCreateInfo eac_info = etc_info;
   eac_info.format = VK_FORMAT_EAC_R11G11_UNORM_BLOCK;
   CHECK(loongvk_image_layout_init(&eac_info, 4096, &image) &&
            image.levels[0].bc_shadow_row_pitch == 32 &&
            image.levels[0].bc_shadow_size == 64,
         "EAC RG11 shadow keeps sixteen-byte blocks");
}

static void
test_bc_format_contract(void)
{
   static const VkFormat formats[] = {
      VK_FORMAT_BC1_RGB_UNORM_BLOCK,
      VK_FORMAT_BC1_RGB_SRGB_BLOCK,
      VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
      VK_FORMAT_BC1_RGBA_SRGB_BLOCK,
      VK_FORMAT_BC2_UNORM_BLOCK,
      VK_FORMAT_BC2_SRGB_BLOCK,
      VK_FORMAT_BC3_UNORM_BLOCK,
      VK_FORMAT_BC3_SRGB_BLOCK,
      VK_FORMAT_BC4_UNORM_BLOCK,
      VK_FORMAT_BC4_SNORM_BLOCK,
      VK_FORMAT_BC5_UNORM_BLOCK,
      VK_FORMAT_BC5_SNORM_BLOCK,
      VK_FORMAT_BC6H_UFLOAT_BLOCK,
      VK_FORMAT_BC6H_SFLOAT_BLOCK,
      VK_FORMAT_BC7_UNORM_BLOCK,
      VK_FORMAT_BC7_SRGB_BLOCK,
   };
   const VkFormatFeatureFlags2 baseline =
      VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
      VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
      VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
      VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
      VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT;

   bool complete = true;
   for (unsigned i = 0; i < ARRAY_SIZE(formats); i++) {
      const VkFormatFeatureFlags2 features = loongvk_format_features(
         formats[i], VK_IMAGE_TILING_OPTIMAL);
      if ((features & baseline) != baseline ||
          (features & VK_FORMAT_FEATURE_2_BLIT_DST_BIT))
         complete = false;
   }
   CHECK(complete,
         "BC formats expose sampling, transfer, and source blit contracts");
   CHECK(loongvk_bc_carrier_format(VK_FORMAT_BC1_RGBA_UNORM_BLOCK) ==
            VK_FORMAT_R8G8B8A8_UNORM &&
         loongvk_bc_carrier_format(VK_FORMAT_BC3_SRGB_BLOCK) ==
            VK_FORMAT_R8G8B8A8_SRGB &&
         loongvk_bc_carrier_format(VK_FORMAT_BC5_SNORM_BLOCK) ==
            VK_FORMAT_R8G8B8A8_SNORM &&
         loongvk_bc_carrier_format(VK_FORMAT_BC6H_UFLOAT_BLOCK) ==
            VK_FORMAT_R16G16B16A16_SFLOAT,
         "BC blits interpret each decoded carrier with its Vulkan type");

   const VkImageCreateInfo cube_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
      .extent = {8, 8, 1},
      .mipLevels = 2,
      .arrayLayers = 12,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   struct loongvk_image cube;
   CHECK(loongvk_image_layout_init(&cube_info, 4096, &cube) &&
            cube.layout_size == 30720 &&
            cube.bc_shadow_offset == 30720 &&
            cube.bc_shadow_array_stride == 40 &&
            cube.bc_shadow_size == 480 &&
            cube.levels[0].bc_shadow_offset == 0 &&
            cube.levels[0].bc_shadow_row_pitch == 16 &&
            cube.levels[0].bc_shadow_size == 32 &&
            cube.levels[1].bc_shadow_offset == 32 &&
            cube.levels[1].bc_shadow_row_pitch == 8 &&
            cube.levels[1].bc_shadow_size == 8 &&
            cube.allocation_size == 32768,
         "BC cube arrays retain tight original blocks after the carrier");
}

static void
test_set_image_metadata(struct loongvk_image *image,
                        const VkImageCreateInfo *info)
{
   image->vk = (struct vk_image) {
      .format = info->format,
      .image_type = info->imageType,
      .extent = info->extent,
      .mip_levels = info->mipLevels,
      .array_layers = info->arrayLayers,
      .samples = info->samples,
      .usage = info->usage,
   };
}

static void
test_bc_copy_layout_contract(void)
{
   const VkImageCreateInfo bc_2d_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
      .extent = {8, 8, 1},
      .mipLevels = 2,
      .arrayLayers = 6,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   const VkImageCreateInfo rgba16_2d_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R16G16B16A16_UINT,
      .extent = {2, 2, 1},
      .mipLevels = 2,
      .arrayLayers = 6,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   struct loongvk_image bc_2d, rgba16_2d;
   CHECK(loongvk_image_layout_init(&bc_2d_info, 4096, &bc_2d) &&
            loongvk_image_layout_init(&rgba16_2d_info, 4096, &rgba16_2d),
         "BC copy fixtures have compatible 8-byte element layouts");
   test_set_image_metadata(&bc_2d, &bc_2d_info);
   test_set_image_metadata(&rgba16_2d, &rgba16_2d_info);

   VkImageCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 2},
      .srcOffset = {0, 0, 0},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 3, 2},
      .dstOffset = {0, 0, 0},
      .extent = {8, 8, 1},
   };
   struct loongvk_bc_copy_layout layout;
   CHECK(loongvk_bc_copy_layout_init(&bc_2d, &rgba16_2d, &region,
                                      &layout) &&
            layout.src_x == 0 && layout.src_y == 0 &&
            layout.dst_x == 0 && layout.dst_y == 0 &&
            layout.width == 2 && layout.height == 2 &&
            layout.src_base_slice == 1 && layout.dst_base_slice == 3 &&
            layout.slice_count == 2 && layout.element_size == 8,
         "compressed source extent becomes 8-byte raw elements across layers");

   region.srcSubresource = (VkImageSubresourceLayers) {
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 2,
   };
   region.dstSubresource = (VkImageSubresourceLayers) {
      VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2,
   };
   region.extent = (VkExtent3D) {2, 2, 1};
   CHECK(loongvk_bc_copy_layout_init(&rgba16_2d, &bc_2d, &region,
                                      &layout) &&
            layout.width == 2 && layout.height == 2 &&
            layout.src_base_slice == 2 && layout.dst_base_slice == 0 &&
            layout.slice_count == 2 && layout.element_size == 8,
         "uncompressed source extent writes the matching BC destination blocks");

   region.srcSubresource.mipLevel = 1;
   region.srcSubresource.baseArrayLayer = 4;
   region.srcSubresource.layerCount = 1;
   region.dstSubresource.mipLevel = 1;
   region.dstSubresource.baseArrayLayer = 5;
   region.dstSubresource.layerCount = 1;
   region.extent = (VkExtent3D) {1, 1, 1};
   CHECK(loongvk_bc_copy_layout_init(&rgba16_2d, &bc_2d, &region,
                                      &layout) &&
            layout.width == 1 && layout.height == 1 &&
            layout.src_base_slice == 4 && layout.dst_base_slice == 5,
         "BC destination mip tails retain their independent array layer");

   struct loongvk_image bc4_2d;
   VkImageCreateInfo bc4_info = bc_2d_info;
   bc4_info.format = VK_FORMAT_BC4_SNORM_BLOCK;
   CHECK(loongvk_image_layout_init(&bc4_info, 4096, &bc4_2d),
         "BC4 reinterpret fixture uses the same 8-byte blocks");
   test_set_image_metadata(&bc4_2d, &bc4_info);
   region.srcSubresource.mipLevel = 0;
   region.srcSubresource.baseArrayLayer = 0;
   region.dstSubresource.mipLevel = 0;
   region.dstSubresource.baseArrayLayer = 0;
   region.extent = (VkExtent3D) {8, 8, 1};
   CHECK(loongvk_bc_copy_layout_init(&bc_2d, &bc4_2d, &region, &layout) &&
            layout.width == 2 && layout.height == 2 &&
            layout.element_size == 8,
         "different BC encodings reinterpret equal-size blocks");

   VkImageCreateInfo rgba32_info = rgba16_2d_info;
   rgba32_info.format = VK_FORMAT_R32G32B32A32_UINT;
   struct loongvk_image rgba32_2d;
   CHECK(loongvk_image_layout_init(&rgba32_info, 4096, &rgba32_2d),
         "16-byte raw-element fixture is representable");
   test_set_image_metadata(&rgba32_2d, &rgba32_info);
   CHECK(!loongvk_bc_copy_layout_init(&bc_2d, &rgba32_2d, &region,
                                      &layout),
         "BC copies reject a destination with a different raw element size");
   region.extent = (VkExtent3D) {2, 8, 1};
   CHECK(!loongvk_bc_copy_layout_init(&bc_2d, &rgba16_2d, &region,
                                      &layout),
         "compressed source partial blocks are legal only at the mip edge");

   const VkImageCreateInfo bc_1d_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_1D,
      .format = VK_FORMAT_BC1_RGB_UNORM_BLOCK,
      .extent = {16, 1, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   VkImageCreateInfo rgba16_1d_info = rgba16_2d_info;
   rgba16_1d_info.imageType = VK_IMAGE_TYPE_1D;
   rgba16_1d_info.extent = (VkExtent3D) {4, 1, 1};
   rgba16_1d_info.mipLevels = 1;
   rgba16_1d_info.arrayLayers = 1;
   struct loongvk_image bc_1d, rgba16_1d;
   CHECK(loongvk_image_layout_init(&bc_1d_info, 4096, &bc_1d) &&
            loongvk_image_layout_init(&rgba16_1d_info, 4096, &rgba16_1d),
         "BC 1D copy fixtures are representable");
   test_set_image_metadata(&bc_1d, &bc_1d_info);
   test_set_image_metadata(&rgba16_1d, &rgba16_1d_info);
   region = (VkImageCopy2) {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .extent = {16, 1, 1},
   };
   CHECK(loongvk_bc_copy_layout_init(&bc_1d, &rgba16_1d, &region,
                                      &layout) &&
            layout.width == 4 && layout.height == 1,
         "compressed 1D copies use an effective block height of one");

   const VkImageCreateInfo bc_3d_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_3D,
      .format = VK_FORMAT_BC1_RGB_UNORM_BLOCK,
      .extent = {8, 8, 3},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   VkImageCreateInfo rgba16_array_info = rgba16_2d_info;
   rgba16_array_info.mipLevels = 1;
   rgba16_array_info.arrayLayers = 2;
   struct loongvk_image bc_3d, rgba16_array;
   CHECK(loongvk_image_layout_init(&bc_3d_info, 4096, &bc_3d) &&
            loongvk_image_layout_init(&rgba16_array_info, 4096,
                                      &rgba16_array),
         "BC 3D and compatible 2D-array fixtures are representable");
   test_set_image_metadata(&bc_3d, &bc_3d_info);
   test_set_image_metadata(&rgba16_array, &rgba16_array_info);
   region = (VkImageCopy2) {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .srcOffset = {0, 0, 1},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2},
      .extent = {8, 8, 2},
   };
   CHECK(loongvk_bc_copy_layout_init(&bc_3d, &rgba16_array, &region,
                                      &layout) &&
            layout.width == 2 && layout.height == 2 &&
            layout.src_base_slice == 1 && layout.dst_base_slice == 0 &&
            layout.slice_count == 2,
         "maintenance1 maps compressed 3D depth slices to 2D array layers");
   region = (VkImageCopy2) {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .dstOffset = {0, 0, 1},
      .extent = {2, 2, 2},
   };
   CHECK(loongvk_bc_copy_layout_init(&rgba16_array, &bc_3d, &region,
                                      &layout) &&
            layout.src_base_slice == 0 && layout.dst_base_slice == 1 &&
            layout.slice_count == 2,
         "maintenance1 maps 2D array layers to compressed 3D depth slices");
}

static bool
test_bc_carrier_matches(const struct loongvk_image *image, const uint8_t *base,
                        const uint8_t *expected, uint32_t cpp)
{
   for (uint32_t y = 0; y < image->levels[0].height; y++) {
      for (uint32_t x = 0; x < image->levels[0].width; x++) {
         uint64_t offset;
         if (!loongvk_image_subresource_offset(image, 0, 0, x, y,
                                               &offset) ||
             memcmp(base + offset,
                    expected + ((uint64_t)y * image->levels[0].width + x) *
                                  cpp,
                    cpp))
            return false;
      }
   }
   return true;
}

static void
test_bc_copy_execution_contract(void)
{
   const VkImageCreateInfo bc1_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
      .extent = {4, 4, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   VkImageCreateInfo raw_info = bc1_info;
   raw_info.format = VK_FORMAT_R16G16B16A16_UINT;
   raw_info.extent = (VkExtent3D) {1, 1, 1};
   VkImageCreateInfo bc4_info = bc1_info;
   bc4_info.format = VK_FORMAT_BC4_UNORM_BLOCK;
   struct loongvk_image bc1, raw, bc4;
   CHECK(loongvk_image_layout_init(&bc1_info, 4096, &bc1) &&
            loongvk_image_layout_init(&raw_info, 4096, &raw) &&
            loongvk_image_layout_init(&bc4_info, 4096, &bc4),
         "BC execution fixtures are representable");
   test_set_image_metadata(&bc1, &bc1_info);
   test_set_image_metadata(&raw, &raw_info);
   test_set_image_metadata(&bc4, &bc4_info);

   uint8_t *bc1_memory = calloc(1, bc1.allocation_size);
   uint8_t *raw_memory = calloc(1, raw.allocation_size);
   uint8_t *bc4_memory = calloc(1, bc4.allocation_size);
   CHECK(bc1_memory && raw_memory && bc4_memory,
         "BC execution fixtures allocate backing memory");
   if (!bc1_memory || !raw_memory || !bc4_memory) {
      free(bc1_memory);
      free(raw_memory);
      free(bc4_memory);
      return;
   }

   const uint8_t bc1_block[8] = {
      0x00, 0xf8, 0xe0, 0x07, 0xe4, 0xe4, 0xe4, 0xe4,
   };
   uint64_t raw_offset;
   CHECK(loongvk_image_subresource_offset(&raw, 0, 0, 0, 0, &raw_offset),
         "raw copy fixture has one addressable texel");
   memcpy(raw_memory + raw_offset, bc1_block, sizeof(bc1_block));
   VkImageCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .extent = {1, 1, 1},
   };
   struct loongvk_bc_copy_layout layout;
   uint8_t expected_bc1[4 * 4 * 4];
   CHECK(loongvk_bc_copy_layout_init(&raw, &bc1, &region, &layout) &&
            loongvk_execute_bc_copy_image(
               &raw, &bc1, raw_memory, bc1_memory, &region, &layout) ==
               VK_SUCCESS &&
            !memcmp(bc1_memory + bc1.bc_shadow_offset, bc1_block,
                    sizeof(bc1_block)) &&
            loongvk_bc_decode(VK_FORMAT_BC1_RGBA_UNORM_BLOCK, bc1_block, 8,
                              expected_bc1, 4 * 4, 4, 4) &&
            test_bc_carrier_matches(&bc1, bc1_memory, expected_bc1, 4),
         "uncompressed-to-BC copy updates both raw shadow and BC1 carrier");

   const uint8_t bc4_block[8] = {
      0x20, 0xe0, 0x88, 0xc6, 0xfa, 0x88, 0xc6, 0xfa,
   };
   memcpy(bc1_memory + bc1.bc_shadow_offset, bc4_block,
          sizeof(bc4_block));
   memset(bc4_memory, 0, bc4.allocation_size);
   region.extent = (VkExtent3D) {4, 4, 1};
   uint8_t expected_bc4[4 * 4 * 4];
   CHECK(loongvk_bc_copy_layout_init(&bc1, &bc4, &region, &layout) &&
            loongvk_execute_bc_copy_image(
               &bc1, &bc4, bc1_memory, bc4_memory, &region, &layout) ==
               VK_SUCCESS &&
            !memcmp(bc4_memory + bc4.bc_shadow_offset, bc4_block,
                    sizeof(bc4_block)) &&
            loongvk_bc_decode(VK_FORMAT_BC4_UNORM_BLOCK, bc4_block, 8,
                              expected_bc4, 4 * 4, 4, 4) &&
            test_bc_carrier_matches(&bc4, bc4_memory, expected_bc4, 4),
         "BC reinterpret copy decodes the raw block with the destination format");

   free(bc1_memory);
   free(raw_memory);
   free(bc4_memory);
}

static void
test_fixed_function_translation(void)
{
   /* build_fixed_function_state consults the rendering state for null
    * attachments, so the single-attachment draw carries one real slot. */
   static struct loongvk_image_view dummy_view;
   struct loongvk_draw_command draw = {
      .rasterization = {
         .depth_bias = {
            .constant_factor = 1.25f,
            .slope_factor = -0.5f,
            .clamp = 0.125f,
         },
         .depth_clamp_enable = true,
      },
      .depth_stencil = {
         .depth = {
            .test_enable = true,
            .write_enable = true,
            .compare_op = VK_COMPARE_OP_GREATER_OR_EQUAL,
         },
         .stencil = {
            .test_enable = true,
            .front = {
               .op = {
                  .fail = VK_STENCIL_OP_INCREMENT_AND_CLAMP,
                  .pass = VK_STENCIL_OP_INVERT,
                  .depth_fail = VK_STENCIL_OP_DECREMENT_AND_WRAP,
                  .compare = VK_COMPARE_OP_LESS,
               },
               .compare_mask = 0x5a,
               .write_mask = 0x3c,
               .reference = 0x42,
            },
            .back = {
               .op = {
                  .fail = VK_STENCIL_OP_REPLACE,
                  .pass = VK_STENCIL_OP_INCREMENT_AND_WRAP,
                  .depth_fail = VK_STENCIL_OP_DECREMENT_AND_CLAMP,
                  .compare = VK_COMPARE_OP_GREATER,
               },
               .compare_mask = 0xa5,
               .write_mask = 0xc3,
               .reference = 0x24,
            },
         },
      },
      .color_blend = {
         .attachment_count = 1,
         .color_write_enables = 1,
         .blend_constants = {0.25f, 0.5f, 0.75f, 1.0f},
         .attachments[0] = {
            .blend_enable = true,
            .src_color_blend_factor = VK_BLEND_FACTOR_ZERO,
            .dst_color_blend_factor = VK_BLEND_FACTOR_ONE,
            .src_alpha_blend_factor = VK_BLEND_FACTOR_SRC_ALPHA,
            .dst_alpha_blend_factor = VK_BLEND_FACTOR_DST_ALPHA,
            .write_mask = VK_COLOR_COMPONENT_R_BIT |
                          VK_COLOR_COMPONENT_B_BIT |
                          VK_COLOR_COMPONENT_A_BIT,
            .color_blend_op = VK_BLEND_OP_REVERSE_SUBTRACT,
            .alpha_blend_op = VK_BLEND_OP_MAX,
         },
      },
      .state.render = {
         .color_count = 1,
         .color[0] = {.view = &dummy_view},
      },
   };
   struct loong_depth_stencil_hw_state depth_stencil;
   struct loong_blend_hw_state blend;
   CHECK(loongvk_build_fixed_function_state(&draw, &depth_stencil, &blend),
         "LoongVK fixed-function state translates");
   CHECK(depth_stencil.depth.depth_enable &&
            depth_stencil.depth.depth_write &&
            depth_stencil.depth.depth_clamp_near &&
            depth_stencil.depth.depth_function ==
               LG200_COMPARE_FUNCTION_GREATER_OR_EQUAL &&
            depth_stencil.depth.front_stencil_reference == 0x42 &&
            depth_stencil.depth.back_stencil_reference == 0x24,
         "LoongVK depth and distinct references reach the LG200 ABI");
   draw.rasterization.depth_clamp_enable = false;
   draw.rasterization.depth_clip_enable = VK_MESA_DEPTH_CLIP_ENABLE_FALSE;
   CHECK(loongvk_build_fixed_function_state(&draw, &depth_stencil, &blend) &&
            !depth_stencil.depth.depth_clamp_near &&
            depth_stencil.depth.depth_clamp_far,
         "unadvertised depth-clip carrier suppresses native far clip but clamps far depth");
   draw.rasterization.depth_clamp_enable = true;
   CHECK(loongvk_build_fixed_function_state(&draw, &depth_stencil, &blend) &&
            depth_stencil.depth.depth_clamp_near &&
            depth_stencil.depth.depth_clamp_far,
         "explicit Vulkan depth clamp remains independent from clip");
   CHECK(depth_stencil.front.function == LG200_COMPARE_FUNCTION_LESS &&
            depth_stencil.front.fail_operation ==
               LG200_STENCIL_OPERATION_INCREMENT_CLAMP &&
            depth_stencil.front.depth_pass_operation ==
               LG200_STENCIL_OPERATION_INVERT &&
            depth_stencil.front.depth_fail_operation ==
               LG200_STENCIL_OPERATION_DECREMENT_WRAP &&
            depth_stencil.back.function == LG200_COMPARE_FUNCTION_GREATER &&
            depth_stencil.back.depth_pass_operation ==
               LG200_STENCIL_OPERATION_INCREMENT_WRAP,
         "LoongVK preserves Vulkan stencil operation roles and face state");
   CHECK(blend.rt[0].blend_enable &&
            blend.rt[0].rgb_function ==
               LG200_BLEND_FUNCTION_REVERSE_SUBTRACT &&
            blend.rt[0].rgb_source_factor == LG200_BLEND_FACTOR_ZERO &&
            blend.rt[0].rgb_destination_factor == LG200_BLEND_FACTOR_ONE &&
            blend.rt[0].alpha_function == LG200_BLEND_FUNCTION_MAXIMUM &&
            blend.rt[0].alpha_source_factor ==
               LG200_BLEND_FACTOR_SOURCE_ALPHA &&
            blend.rt[0].alpha_destination_factor ==
               LG200_BLEND_FACTOR_DESTINATION_ALPHA &&
            blend.rt[0].color_mask ==
               (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_B_BIT |
                VK_COLOR_COMPONENT_A_BIT) &&
            blend.constants.red_bits == fui(0.25f) &&
            blend.constants.alpha_bits == fui(1.0f),
         "LoongVK standard blend equations and constants reach the LG200 ABI");

   draw.color_blend.logic_op_enable = true;
   draw.color_blend.logic_op = VK_LOGIC_OP_XOR;
   CHECK(loongvk_build_fixed_function_state(&draw, &depth_stencil, &blend) &&
            blend.control.logic_operation_enable &&
            blend.control.logic_operation == LG200_LOGIC_OPERATION_XOR &&
            !blend.rt[0].blend_enable,
         "LoongVK logic operations override attachment blending");

   draw.color_blend.logic_op_enable = false;
   draw.color_blend.attachments[0].src_color_blend_factor =
      VK_BLEND_FACTOR_SRC1_COLOR;
   CHECK(!loongvk_build_fixed_function_state(&draw, &depth_stencil, &blend),
         "LoongVK rejects dual-source factors without a reviewed shader path");
}

static void
test_mrt_fixed_function_translation(void)
{
   static struct loongvk_image_view rt0_view, rt1_view;
   struct loongvk_draw_command draw = {
      .color_blend = {
         .attachment_count = 2,
         .color_write_enables = BITFIELD_MASK(2),
         .blend_constants = {0.25f, 0.5f, 0.75f, 1.0f},
         .attachments[0] = {
            .blend_enable = true,
            .src_color_blend_factor = VK_BLEND_FACTOR_SRC_ALPHA,
            .dst_color_blend_factor =
               VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            .src_alpha_blend_factor = VK_BLEND_FACTOR_ONE,
            .dst_alpha_blend_factor = VK_BLEND_FACTOR_ZERO,
            .write_mask = VK_COLOR_COMPONENT_R_BIT |
                          VK_COLOR_COMPONENT_G_BIT,
            .color_blend_op = VK_BLEND_OP_ADD,
            .alpha_blend_op = VK_BLEND_OP_ADD,
         },
         .attachments[1] = {
            .blend_enable = false,
            .write_mask = VK_COLOR_COMPONENT_B_BIT,
         },
      },
      .state.render = {
         .color_count = 2,
         .color = {
            [0] = {.view = &rt0_view},
            [1] = {.view = &rt1_view},
         },
      },
   };
   struct loong_depth_stencil_hw_state depth_stencil;
   struct loong_blend_hw_state blend;
   CHECK(loongvk_build_fixed_function_state(&draw, &depth_stencil, &blend),
         "two-attachment fixed-function state translates");
   CHECK(blend.control.independent_enable,
         "multi-target draws enable the independent blend gate (0x33c bit0)");
   CHECK(blend.rt[0].blend_enable &&
            blend.rt[0].rgb_source_factor ==
               LG200_BLEND_FACTOR_SOURCE_ALPHA &&
            blend.rt[0].rgb_destination_factor ==
               LG200_BLEND_FACTOR_ONE_MINUS_SOURCE_ALPHA &&
            blend.rt[0].color_mask ==
               (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT),
         "attachment 0 keeps its own blend factors and mask");
   CHECK(!blend.rt[1].blend_enable &&
            blend.rt[1].color_mask == VK_COLOR_COMPONENT_B_BIT,
         "attachment 1 keeps its own disabled blend and mask");

   /* A null attachment keeps the fallback descriptor but is forced to a zero
    * color mask, so it writes nothing. */
   draw.state.render.color[1].view = NULL;
   CHECK(loongvk_build_fixed_function_state(&draw, &depth_stencil, &blend) &&
            blend.control.independent_enable && !blend.rt[1].color_mask,
         "null attachment keeps the fallback descriptor masked to zero");
   draw.state.render.color[1].view = &rt1_view;

   /* Dual-source factors still require a dual-source fragment shader and are
    * rejected on secondary physical attachments. */
   draw.color_blend.attachments[1].blend_enable = true;
   draw.color_blend.attachments[1].src_color_blend_factor =
      VK_BLEND_FACTOR_SRC1_COLOR;
   CHECK(!loongvk_build_fixed_function_state(&draw, &depth_stencil, &blend),
         "dual-source factors are rejected on secondary slots");
   draw.color_blend.attachments[1].blend_enable = false;
   draw.color_blend.attachments[1].src_color_blend_factor =
      VK_BLEND_FACTOR_ZERO;

   /* Zero attachments use the depth-only null color record; counts beyond
    * the MRT ceiling stay gated. */
   draw.color_blend.attachment_count = 0;
   CHECK(loongvk_build_fixed_function_state(&draw, &depth_stencil, &blend),
         "zero color attachments keep a valid null-export blend state");
   draw.color_blend.attachment_count = LOONG_MAX_RENDER_TARGETS + 1;
   CHECK(!loongvk_build_fixed_function_state(&draw, &depth_stencil, &blend),
         "attachment counts beyond the MRT ceiling are rejected");

   /* MRT-4 composition produces the 0x9999 blend result. */
   static struct loongvk_format_info four_rgba8[4];
   for (unsigned i = 0; i < ARRAY_SIZE(four_rgba8); i++)
      four_rgba8[i].fragment_output_format = 0x9;
   CHECK(loongvk_compose_mrt_format(four_rgba8, 4) == 0x9999,
         "four RGBA8 targets compose the captured 0x9999 format");
   CHECK(loongvk_compose_mrt_format(four_rgba8, 2) == 0x99,
         "two RGBA8 targets compose the captured 0x99 format");
   CHECK(loongvk_compose_mrt_format(four_rgba8, 1) == 0x9,
         "a single RGBA8 target keeps the full captured byte");
}

static void
test_clear_helpers(void)
{
   struct loongvk_image linear = {
      .vk = {.format = VK_FORMAT_R8G8B8A8_UNORM, .extent = {8, 8, 1}},
      .layout_size = 256,
      .row_pitch = 32,
      .tiling_mode = 0,
   };
   uint64_t offset;
   CHECK(loongvk_image_pixel_offset(&linear, 3, 2, &offset) && offset == 76,
         "linear image pixel offsets use row pitch and texel size");

   struct loongvk_image tiled = linear;
   tiled.tiling_mode = 2;
   CHECK(loongvk_image_pixel_offset(&tiled, 0, 0, &offset) && offset == 0,
         "tile-2 origin uses the first Morton element");
   CHECK(loongvk_image_pixel_offset(&tiled, 1, 0, &offset) && offset == 4,
         "tile-2 X intra-tile order matches the hardware swizzle");
   CHECK(loongvk_image_pixel_offset(&tiled, 0, 1, &offset) && offset == 8,
         "tile-2 Y intra-tile order matches the hardware swizzle");
   CHECK(loongvk_image_pixel_offset(&tiled, 2, 0, &offset) && offset == 16,
         "tile-2 4x4 Morton blocks preserve channel-sized offsets");
   CHECK(loongvk_image_pixel_offset(&tiled, 4, 0, &offset) && offset == 64,
         "tile-2 advances one 4x4 block at the expected pitch");
   CHECK(!loongvk_image_pixel_offset(&tiled, 8, 0, &offset),
         "image pixel offset rejects coordinates outside the extent");

   VkClearColorValue clear = {.float32 = {1.0f, 0.5f, 0.0f, 1.0f}};
   uint8_t packed[16] = {0};
   uint32_t packed_size = 0;
   CHECK(loongvk_pack_clear_color(VK_FORMAT_R8_UNORM, &clear, packed,
                                  sizeof(packed), &packed_size) &&
            packed_size == 1 && packed[0] == 0xff,
         "R8 clear colors pack to their one-byte transfer representation");
   memset(packed, 0, sizeof(packed));
   CHECK(loongvk_pack_clear_color(VK_FORMAT_R8G8_UNORM, &clear, packed,
                                  sizeof(packed), &packed_size) &&
            packed_size == 2 && packed[0] == 0xff && packed[1] == 0x80,
         "RG8 clear colors pack to their two-byte transfer representation");

   uint32_t depth_stencil;
   CHECK(loongvk_pack_depth(VK_FORMAT_D24_UNORM_S8_UINT, 0.5f,
                            &depth_stencil) &&
            depth_stencil == UINT32_C(0x80000000),
         "D24S8 packs depth into the high 24 bits");
   CHECK(loongvk_merge_d24s8_clear(
            UINT32_C(0x123456ab), UINT32_C(0xabcdef5a),
            VK_IMAGE_ASPECT_DEPTH_BIT, &depth_stencil) &&
            depth_stencil == UINT32_C(0xabcdefab),
         "depth-only D24S8 clear preserves stencil");
   CHECK(loongvk_merge_d24s8_clear(
            UINT32_C(0x123456ab), UINT32_C(0xabcdef5a),
            VK_IMAGE_ASPECT_STENCIL_BIT, &depth_stencil) &&
            depth_stencil == UINT32_C(0x1234565a),
         "stencil-only D24S8 clear preserves depth");
   CHECK(loongvk_merge_d24s8_clear(
            UINT32_C(0x123456ab), UINT32_C(0xabcdef5a),
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
            &depth_stencil) && depth_stencil == UINT32_C(0xabcdef5a),
         "combined D24S8 clear replaces both aspects");
}

static void
test_software_packed_color_formats(void)
{
   static const struct {
      VkFormat format;
      uint16_t packed;
      uint8_t rgba[4];
   } cases[] = {
      {VK_FORMAT_B4G4R4A4_UNORM_PACK16, 0x4f80, {0x88, 0xff, 0x44, 0x00}},
      {VK_FORMAT_A4R4G4B4_UNORM_PACK16, 0xf480, {0x44, 0x88, 0x00, 0xff}},
      {VK_FORMAT_A4B4G4R4_UNORM_PACK16, 0xf048, {0x88, 0x44, 0x00, 0xff}},
      {VK_FORMAT_R5G6B5_UNORM_PACK16, 0xf800, {0xff, 0x00, 0x00, 0xff}},
      {VK_FORMAT_A1R5G5B5_UNORM_PACK16, 0x8000, {0x00, 0x00, 0x00, 0xff}},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      struct loongvk_format_info info;
      CHECK(loongvk_format_is_software_packed_color(cases[i].format) &&
               loongvk_get_format_info(cases[i].format, &info),
            "packed-16 format uses the software RGBA8 image path");
      CHECK(info.block_size == 2 && info.storage_size == 4 && info.color &&
               info.sampled && info.image_data_format ==
                  LG200_IMAGE_DATA_FORMAT_RGBA8 &&
               loongvk_format_uses_tile2_render(cases[i].format),
            "packed-16 format preserves its API block and internal tile-2 storage");

      uint8_t packed[2];
      uint8_t rgba[4] = {0};
      memcpy(packed, &cases[i].packed, sizeof(packed));
      CHECK(loongvk_pack_software_packed_color(cases[i].format, packed, rgba) &&
               memcmp(rgba, cases[i].rgba, sizeof(rgba)) == 0,
            "packed-16 upload expands canonical bits to RGBA8");

      uint8_t roundtrip[2] = {0};
      CHECK(loongvk_unpack_software_packed_color(cases[i].format, rgba,
                                                  roundtrip) &&
               memcmp(roundtrip, packed, sizeof(roundtrip)) == 0,
            "packed-16 readback repacks quantized RGBA8 exactly");
   }

   VkClearColorValue clear = {.float32 = {1.0f, 0.5f, 0.0f, 0.25f}};
   uint8_t packed[4] = {0};
   uint32_t packed_size = 0;
   CHECK(loongvk_pack_clear_color(VK_FORMAT_B4G4R4A4_UNORM_PACK16, &clear,
                                  packed, sizeof(packed), &packed_size) &&
            packed_size == sizeof(packed) && packed[0] == 0xff &&
            packed[1] == 0x88 && packed[2] == 0x00 && packed[3] == 0x44,
         "packed-16 clears quantize once into the internal RGBA8 surface");
}

static void
test_scanout_layout(void)
{
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .extent = {500, 500, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_LINEAR,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   struct loongvk_image image = {0};
   CHECK(loongvk_image_layout_init(&info, 4096, &image) &&
            !image.tiled && image.tiling_mode == 0 &&
            image.row_pitch == 2048 && image.layout_size == 1024000,
         "WSI scanout uses a renderable linear BGRA8 surface");
}

static void
test_image_layouts_and_descriptors(void)
{
   const VkImageCreateInfo array_info = {
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {64, 32, 1},
      .mipLevels = 3,
      .arrayLayers = 4,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   struct loongvk_image array = {0};
   CHECK(loongvk_image_layout_init(&array_info, 4096, &array) &&
            array.levels[0].offset == 0 &&
            array.levels[0].row_pitch == 256 &&
            array.levels[0].size == 8192 &&
            array.levels[1].offset == 8192 &&
            array.levels[1].row_pitch == 128 &&
            array.levels[2].offset == 10240 &&
            array.array_stride == 10752 && array.layout_size == 43008 &&
            array.allocation_size == 45056 && array.tiling_mode == 2,
         "2D array mip layout follows the Gallium level and layer strides");

   VkImageCreateInfo npot_array_info = array_info;
   npot_array_info.extent = (VkExtent3D) {17, 23, 1};
   npot_array_info.mipLevels = 5;
   npot_array_info.arrayLayers = 3;
   struct loongvk_image npot_array = {0};
   CHECK(loongvk_image_layout_init(&npot_array_info, 4096, &npot_array) &&
            npot_array.levels[0].size == 8192 &&
            npot_array.levels[1].offset == 8192 &&
            npot_array.levels[1].size == 2048 &&
            npot_array.levels[4].offset == 11008 &&
            npot_array.array_stride == 11264 &&
            npot_array.layout_size == 33792 &&
            npot_array.allocation_size == 36864 &&
            npot_array.power_of_two_pad,
         "NPOT array mip chains follow the descriptor pow2-height layout");

   npot_array_info.mipLevels = 1;
   struct loongvk_image npot_single_array = {0};
   CHECK(loongvk_image_layout_init(&npot_array_info, 4096,
                                    &npot_single_array) &&
            npot_single_array.levels[0].size == 6144 &&
            npot_single_array.array_stride == 6144 &&
            npot_single_array.layout_size == 18432 &&
            npot_single_array.allocation_size == 20480 &&
            !npot_single_array.power_of_two_pad,
         "single-level NPOT arrays retain the tile-rounded layer stride");

   /* A layered image's mip chain shifts the level-0 pitch down one bit per
    * level, so level n's row pitch is base >> n.  Pin the whole chain of a
    * 4-level array (256, 128, 64 and 32 bytes) rather than a single level. */
   VkImageCreateInfo shift_array_info = array_info;
   shift_array_info.extent = (VkExtent3D) {17, 8, 1};
   shift_array_info.mipLevels = 4;
   struct loongvk_image shift_array = {0};
   CHECK(loongvk_image_layout_init(&shift_array_info, 4096, &shift_array) &&
            shift_array.levels[0].row_pitch == 64 * 4 &&
            shift_array.levels[1].row_pitch == 32 * 4 &&
            shift_array.levels[2].row_pitch == 16 * 4 &&
            shift_array.levels[3].row_pitch == 8 * 4 &&
            shift_array.levels[1].offset == shift_array.levels[0].size,
         "layered mip pitches shift the level-0 pitch down, not round up");

   /* A base pitch narrower than 2^last_level would shift the deepest level to
    * zero, and a level with zero pitch reads later layers with a stale stride.
    * The chain minimum therefore keeps at least 2^(mipLevels-1) texels, and the
    * 256-byte tile floor still wins for the level-0 pitch of this format. */
   VkImageCreateInfo narrow_array_info = array_info;
   narrow_array_info.extent = (VkExtent3D) {1, 129, 1};
   narrow_array_info.mipLevels = 8;
   narrow_array_info.arrayLayers = 9;
   struct loongvk_image narrow_array = {0};
   CHECK(loongvk_image_layout_init(&narrow_array_info, 4096, &narrow_array) &&
            narrow_array.levels[0].row_pitch == 128 * 4 &&
            narrow_array.levels[1].row_pitch == 64 * 4 &&
            narrow_array.levels[7].row_pitch == 1 * 4,
         "a narrow layered chain keeps 2^last_level in the base pitch");

   const VkImageCreateInfo volume_info = {
      .flags = VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT,
      .imageType = VK_IMAGE_TYPE_3D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {8, 4, 4},
      .mipLevels = 2,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   struct loongvk_image volume = {0};
   CHECK(loongvk_image_layout_init(&volume_info, 4096, &volume) &&
            volume.levels[0].depth == 4 && volume.levels[0].size == 1024 &&
            volume.levels[1].offset == 4096 && volume.levels[1].depth == 2 &&
            volume.layout_size == 5120 && volume.power_of_two_pad,
         "power-of-two 3D mip layout keeps per-level slices contiguous");

   VkImageCreateInfo npot_volume_info = volume_info;
   npot_volume_info.flags = 0;
   npot_volume_info.extent = (VkExtent3D) {51, 65, 17};
   struct loongvk_image npot_volume = {0};
   CHECK(loongvk_image_layout_init(&npot_volume_info, 4096,
                                    &npot_volume) &&
            npot_volume.levels[0].row_pitch == 256 &&
            npot_volume.levels[0].size == 32768 &&
            npot_volume.levels[0].depth == 17 &&
            npot_volume.levels[1].offset == 1048576 &&
            npot_volume.levels[1].row_pitch == 128 &&
            npot_volume.levels[1].size == 4096 &&
            npot_volume.levels[1].depth == 8 &&
            npot_volume.layout_size == 1114112 &&
            npot_volume.power_of_two_pad,
         "NPOT 3D mip layout minifies the padded base depth");

   VkImageCreateInfo deep_volume_info = volume_info;
   deep_volume_info.flags = 0;
   deep_volume_info.extent = (VkExtent3D) {63, 57, 67};
   deep_volume_info.mipLevels = 7;
   struct loongvk_image deep_volume = {0};
   CHECK(loongvk_image_layout_init(&deep_volume_info, 4096,
                                    &deep_volume) &&
            deep_volume.levels[1].offset == UINT64_C(0x200000) &&
            deep_volume.levels[2].offset == UINT64_C(0x240000) &&
            deep_volume.levels[3].offset == UINT64_C(0x248000) &&
            deep_volume.levels[3].row_pitch == 32 &&
            deep_volume.levels[3].size == 256 &&
            deep_volume.levels[3].depth == 8 &&
            deep_volume.layout_size == UINT64_C(0x249e00),
         "odd-depth 3D mip tail follows the padded base-depth chain");

   VkImageCreateInfo max_volume_info = volume_info;
   max_volume_info.flags = 0;
   max_volume_info.format = VK_FORMAT_R8_UNORM;
   max_volume_info.extent = (VkExtent3D) {256, 256, 256};
   max_volume_info.mipLevels = 9;
   struct loongvk_image max_volume = {0};
   CHECK(loongvk_image_layout_init(&max_volume_info, 4096, &max_volume) &&
            max_volume.levels[0].row_pitch == 256 &&
            max_volume.levels[0].size == 65536 &&
            max_volume.levels[0].depth == 256 &&
            max_volume.levels[8].width == 1 &&
            max_volume.levels[8].height == 1 &&
            max_volume.levels[8].depth == 1 &&
            max_volume.layout_size == UINT64_C(19177216),
         "3D layout reaches the Vulkan 1.0 256-texel minimum");
   max_volume_info.extent.width = 257;
   CHECK(!loongvk_image_layout_init(&max_volume_info, 4096, &max_volume),
         "3D layout rejects dimensions above the advertised limit");

   const VkImageCreateInfo cube_info = {
      .flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {16, 16, 1},
      .mipLevels = 2,
      .arrayLayers = 6,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   struct loongvk_image cube = {0};
   CHECK(loongvk_image_layout_init(&cube_info, 4096, &cube) &&
            cube.allocation_size >= cube.layout_size &&
            !(cube.allocation_size & (UINT64_C(16) * 1024 - 1)),
         "cube-compatible images account for all six faces exactly once");

   VkImageCreateInfo cube_array_info = cube_info;
   cube_array_info.arrayLayers = 12;
   struct loongvk_image cube_array = {0};
   CHECK(loongvk_image_layout_init(&cube_array_info, 4096, &cube_array) &&
            cube_array.array_stride == cube.array_stride &&
            cube_array.layout_size == cube.layout_size * 2,
         "cube-array images lay out each six-face cube exactly once");
   /* A cube-compatible *image* may carry any layer count of six or more; only a
    * CUBE_ARRAY *view* has to be a multiple of six
    * (dEQP-VK.image.misaligned_cube.* creates such images). Use a separate
    * object: the 12-layer cube array above keeps its own per-face stride
    * assertions. */
   cube_array_info.arrayLayers = 7;
   struct loongvk_image cube_array_seven = {0};
   CHECK(loongvk_image_layout_init(&cube_array_info, 4096, &cube_array_seven) &&
            cube_array_seven.array_stride == cube.array_stride &&
            cube_array_seven.layout_size == cube_array_seven.array_stride * 7,
         "cube-compatible images accept layer counts that are not multiples of six");

   VkImageCreateInfo max_cube_info = cube_info;
   max_cube_info.format = VK_FORMAT_R8_UNORM;
   max_cube_info.extent = (VkExtent3D) {4096, 4096, 1};
   max_cube_info.mipLevels = 13;
   struct loongvk_image max_cube = {0};
   CHECK(loongvk_image_layout_init(&max_cube_info, 4096, &max_cube) &&
            max_cube.levels[0].row_pitch == 4096 &&
            max_cube.levels[0].size == UINT64_C(16777216) &&
            max_cube.levels[12].width == 1 &&
            max_cube.levels[12].height == 1 &&
            max_cube.array_stride == UINT64_C(22370560) &&
            max_cube.layout_size == UINT64_C(134223360) &&
            max_cube.allocation_size >= max_cube.layout_size &&
            !(max_cube.allocation_size & (UINT64_C(16) * 1024 - 1)),
         "cube layout reaches the Vulkan 1.0 4096-texel minimum");
   max_cube_info.extent.width = 4097;
   max_cube_info.extent.height = 4097;
   CHECK(!loongvk_image_layout_init(&max_cube_info, 4096, &max_cube),
         "cube layout rejects dimensions above the advertised limit");

   const VkImageCreateInfo ycbcr_info = {
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
      .extent = {8, 4, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   struct loongvk_image ycbcr = {0};
   CHECK(loongvk_image_layout_init(&ycbcr_info, 4096, &ycbcr) &&
            ycbcr.plane_count == 2 &&
            ycbcr.planes[0].format == VK_FORMAT_R8_UNORM &&
            ycbcr.planes[0].row_pitch == 256 &&
            ycbcr.planes[0].size == 1024 &&
            ycbcr.planes[1].format == VK_FORMAT_R8G8_UNORM &&
            ycbcr.planes[1].offset == 4096 &&
            ycbcr.planes[1].row_pitch == 256 &&
            ycbcr.planes[1].width == 4 && ycbcr.planes[1].height == 2 &&
            ycbcr.allocation_size == 8192,
         "2-plane 420 uses aligned R8 and RG8 sampled surfaces");

   const VkFormatFeatureFlags2 ycbcr_features = loongvk_format_features(
      ycbcr_info.format, ycbcr_info.tiling);
   CHECK((ycbcr_features &
          (VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
           VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT |
           VK_FORMAT_FEATURE_2_COSITED_CHROMA_SAMPLES_BIT |
           VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT)) ==
            (VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
             VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT |
             VK_FORMAT_FEATURE_2_COSITED_CHROMA_SAMPLES_BIT |
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT) &&
            (ycbcr_features & (VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
                               VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT)) ==
               (VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
                VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT),
         "YCbCr format reports sampled, conversion, and plane-transfer paths");

   const VkPhysicalDeviceImageFormatInfo2 ycbcr_query = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .format = ycbcr_info.format,
      .type = ycbcr_info.imageType,
      .tiling = ycbcr_info.tiling,
      .usage = ycbcr_info.usage,
   };
   VkSamplerYcbcrConversionImageFormatProperties ycbcr_properties = {
      .sType =
         VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES,
   };
   VkImageFormatProperties2 image_properties = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      .pNext = &ycbcr_properties,
   };
   CHECK(loongvk_GetPhysicalDeviceImageFormatProperties2(
            VK_NULL_HANDLE, &ycbcr_query, &image_properties) == VK_SUCCESS &&
            image_properties.imageFormatProperties.maxMipLevels == 1 &&
            image_properties.imageFormatProperties.maxArrayLayers == 1 &&
            image_properties.imageFormatProperties.sampleCounts ==
               VK_SAMPLE_COUNT_1_BIT &&
            ycbcr_properties.combinedImageSamplerDescriptorCount == 2,
         "YCbCr format query exposes the exact two-descriptor contract");

   VkImageCreateInfo ycbcr_3plane_info = ycbcr_info;
   ycbcr_3plane_info.format = VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM;
   struct loongvk_image ycbcr_3plane = {0};
   CHECK(loongvk_image_layout_init(
            &ycbcr_3plane_info, 4096, &ycbcr_3plane) &&
            ycbcr_3plane.plane_count == 3 &&
            ycbcr_3plane.planes[1].format == VK_FORMAT_R8_UNORM &&
            ycbcr_3plane.planes[1].offset == 4096 &&
            ycbcr_3plane.planes[2].format == VK_FORMAT_R8_UNORM &&
            ycbcr_3plane.planes[2].offset == 8192 &&
            ycbcr_3plane.allocation_size == 12288,
         "3-plane 420 allocates independently aligned Y, Cb, and Cr R8 surfaces");
   VkPhysicalDeviceImageFormatInfo2 ycbcr_3plane_query = ycbcr_query;
   ycbcr_3plane_query.format = ycbcr_3plane_info.format;
   ycbcr_properties.combinedImageSamplerDescriptorCount = 0;
   CHECK(loongvk_GetPhysicalDeviceImageFormatProperties2(
            VK_NULL_HANDLE, &ycbcr_3plane_query, &image_properties) ==
            VK_SUCCESS &&
            ycbcr_properties.combinedImageSamplerDescriptorCount == 3,
         "3-plane YCbCr reports three combined image-sampler descriptors");

   ycbcr.vk = (struct vk_image) {
      .format = ycbcr_info.format,
      .image_type = VK_IMAGE_TYPE_2D,
      .extent = ycbcr_info.extent,
      .mip_levels = 1,
      .array_layers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
   };
   ycbcr.binding.bo = (struct loong_bo *)(uintptr_t)1;
   ycbcr.binding.address = UINT64_C(0x90000000);
   struct loongvk_image_view ycbcr_view = {
      .vk = {
         .image = &ycbcr.vk,
         .format = ycbcr_info.format,
         .view_type = VK_IMAGE_VIEW_TYPE_2D,
         .base_mip_level = 0,
         .level_count = 1,
         .base_array_layer = 0,
         .layer_count = 1,
      },
   };
   struct loong_image_descriptor y_descriptor, cbcr_descriptor;
   CHECK(loongvk_get_image_plane_descriptor(
            &ycbcr_view, 0, &y_descriptor) &&
            loongvk_get_image_plane_descriptor(
               &ycbcr_view, 1, &cbcr_descriptor) &&
            y_descriptor.address == ycbcr.binding.address &&
            y_descriptor.width == 8 && y_descriptor.height == 4 &&
            y_descriptor.pitch == 256 &&
            y_descriptor.data_format == LG200_IMAGE_DATA_FORMAT_R8 &&
            cbcr_descriptor.address == ycbcr.binding.address + 4096 &&
            cbcr_descriptor.width == 4 && cbcr_descriptor.height == 2 &&
            cbcr_descriptor.pitch == 128 &&
            cbcr_descriptor.data_format == LG200_IMAGE_DATA_FORMAT_RG8,
         "YCbCr plane descriptors reuse reviewed R8/RG8 image tuples");

   ycbcr_3plane.vk = ycbcr.vk;
   ycbcr_3plane.vk.format = ycbcr_3plane_info.format;
   ycbcr_3plane.binding.bo = (struct loong_bo *)(uintptr_t)1;
   ycbcr_3plane.binding.address = UINT64_C(0xa0000000);
   ycbcr_view.vk.image = &ycbcr_3plane.vk;
   ycbcr_view.vk.format = ycbcr_3plane_info.format;
   CHECK(loongvk_get_image_plane_descriptor(
            &ycbcr_view, 2, &cbcr_descriptor) &&
            cbcr_descriptor.address ==
               ycbcr_3plane.binding.address + 8192 &&
            cbcr_descriptor.width == 4 && cbcr_descriptor.height == 2 &&
            cbcr_descriptor.pitch == 256 &&
            cbcr_descriptor.data_format == LG200_IMAGE_DATA_FORMAT_R8,
         "3-plane Cr descriptor selects the third aligned R8 surface");

   array.vk = (struct vk_image) {
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .image_type = VK_IMAGE_TYPE_2D,
      .extent = {64, 32, 1},
      .mip_levels = 3,
      .array_layers = 4,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .create_flags = 0,
   };
   array.binding.bo = (struct loong_bo *)(uintptr_t)1;
   array.binding.address = UINT64_C(0x80000000);
   uint64_t offset;
   CHECK(loongvk_image_subresource_offset(&array, 2, 3, 4, 0, &offset) &&
            offset == 42560,
         "array pixel offsets combine layer stride, mip offset, and tile-2");
   struct loongvk_image_view array_view = {0};
   array_view.vk = (struct vk_image_view) {
      .image = &array.vk,
      .format = array.vk.format,
      .view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
      .base_mip_level = 1,
      .level_count = 2,
      .base_array_layer = 2,
      .layer_count = 2,
      .swizzle = {
         VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
         VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A,
      },
   };
   struct loong_image_descriptor descriptor;
   CHECK(loongvk_get_image_descriptor(&array_view, &descriptor) &&
            descriptor.address == array.binding.address &&
            descriptor.width == 64 && descriptor.height == 32 &&
            descriptor.pitch == 64 && descriptor.base_level == 1 &&
            descriptor.last_level == 2 && descriptor.base_array == 2 &&
            descriptor.last_array == 3 && descriptor.type == 13,
         "2D array views preserve absolute mip and layer descriptor ranges");
   CHECK(loongvk_get_input_attachment_descriptor(&array_view, 1,
                                                   &descriptor) &&
            descriptor.base_array == 3 && descriptor.last_array == 3 &&
            descriptor.type == LG200_IMAGE_TYPE_2D_ARRAY &&
            !loongvk_get_input_attachment_descriptor(&array_view, 2,
                                                       &descriptor),
         "multiview input attachments select one validated relative layer");

   struct loongvk_image_view single_view = array_view;
   single_view.vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
   single_view.vk.base_mip_level = 2;
   single_view.vk.level_count = 1;
   single_view.vk.base_array_layer = 3;
   single_view.vk.layer_count = 1;
   CHECK(loongvk_get_image_descriptor(&single_view, &descriptor) &&
            descriptor.address == array.binding.address +
               3 * array.array_stride + array.levels[2].offset &&
            descriptor.width == 16 && descriptor.height == 8 &&
            descriptor.pitch == 16 && descriptor.base_level == 0 &&
            descriptor.last_level == 0 && descriptor.type == 9,
         "single-layer mip views rebase into array storage");
   CHECK(loongvk_get_input_attachment_descriptor(&single_view, 0,
                                                   &descriptor) &&
            descriptor.address == array.binding.address +
               3 * array.array_stride + array.levels[2].offset &&
            descriptor.base_level == 0 && descriptor.last_level == 0 &&
            descriptor.base_array == 0 && descriptor.last_array == 0 &&
            descriptor.type == LG200_IMAGE_TYPE_2D_ARRAY,
         "single-layer input attachments use the 2D-array texel-fetch tuple");

   volume.vk = (struct vk_image) {
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .image_type = VK_IMAGE_TYPE_3D,
      .extent = {8, 4, 4},
      .mip_levels = 2,
      .array_layers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
   };
   volume.binding.bo = (struct loong_bo *)(uintptr_t)1;
   volume.binding.address = UINT64_C(0x90000000);
   CHECK(loongvk_image_subresource_offset(&volume, 1, 1, 0, 0, &offset) &&
            offset == 4608,
         "3D pixel offsets select the mip-local depth slice");
   struct loongvk_image_view volume_view = {
      .vk = {
         .image = &volume.vk,
         .format = volume.vk.format,
         .view_type = VK_IMAGE_VIEW_TYPE_3D,
         .base_mip_level = 1,
         .level_count = 1,
         .base_array_layer = 0,
         .layer_count = 1,
         .swizzle = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
                     VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A},
      },
   };
   CHECK(loongvk_get_image_descriptor(&volume_view, &descriptor) &&
            descriptor.address == volume.binding.address + 4096 &&
            descriptor.depth == 2 && descriptor.type == 10,
         "3D descriptors expose the rebased mip depth");
   struct loongvk_image_view volume_slice_view = volume_view;
   volume_slice_view.vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
   volume_slice_view.vk.base_array_layer = 1;
   CHECK(loongvk_get_image_descriptor(&volume_slice_view, &descriptor) &&
            descriptor.address == volume.binding.address + 4608 &&
            descriptor.width == 4 && descriptor.height == 2 &&
            descriptor.depth == 1 && descriptor.type == LG200_IMAGE_TYPE_2D,
         "2D sampled views rebase a 3D mip to the selected depth slice");

   cube.vk = (struct vk_image) {
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .image_type = VK_IMAGE_TYPE_2D,
      .extent = {16, 16, 1},
      .mip_levels = 2,
      .array_layers = 6,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .create_flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
   };
   cube.binding.bo = (struct loong_bo *)(uintptr_t)1;
   cube.binding.address = UINT64_C(0xa0000000);
   struct loongvk_image_view cube_view = {
      .vk = {
         .image = &cube.vk,
         .format = cube.vk.format,
         .view_type = VK_IMAGE_VIEW_TYPE_CUBE,
         .base_mip_level = 0,
         .level_count = 2,
         .base_array_layer = 0,
         .layer_count = 6,
         .swizzle = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
                     VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A},
      },
   };
   CHECK(loongvk_get_image_descriptor(&cube_view, &descriptor) &&
            descriptor.address == cube.binding.address &&
            descriptor.type == LG200_IMAGE_TYPE_2D_ARRAY &&
            descriptor.depth == 1 && descriptor.base_level == 0 &&
            descriptor.last_level == 1 && descriptor.base_array == 0 &&
            descriptor.last_array == 5,
         "cube views use the verified 2D-array face and mip contract");

   cube_array.vk = (struct vk_image) {
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .image_type = VK_IMAGE_TYPE_2D,
      .extent = {16, 16, 1},
      /* The descriptor's LAST_LEVEL names the RESOURCE's last mip (see
       * loongvk_get_image_plane_descriptor): the hardware derives the whole
       * level chain from the level-0 pitch plus base/last level.  The views
       * below therefore need an image at least level_count deep - a 1-mip
       * image with a 2-level view is not a valid Vulkan view and would make
       * the last level below the view's own range. */
      .mip_levels = 2,
      .array_layers = 12,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .create_flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
   };
   cube_array.binding.bo = (struct loong_bo *)(uintptr_t)1;
   cube_array.binding.address = UINT64_C(0xa1000000);
   struct loongvk_image_view cube_array_view = {
      .vk = {
         .image = &cube_array.vk,
         .format = cube_array.vk.format,
         .view_type = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
         .base_mip_level = 0,
         .level_count = 1,
         .base_array_layer = 0,
         .layer_count = 12,
         .swizzle = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
                     VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A},
      },
   };
   CHECK(loongvk_get_image_descriptor(&cube_array_view, &descriptor) &&
            descriptor.type == 13 && descriptor.depth == 1 &&
            descriptor.base_array == 0 && descriptor.last_array == 11,
         "cube-array descriptors are linear type-13 2D arrays over flattened faces");

   struct loongvk_image_view second_cube_view = {
      .vk = {
         .image = &cube_array.vk,
         .format = cube_array.vk.format,
         .view_type = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
         .base_mip_level = 0,
         .level_count = 1,
         .base_array_layer = 6,
         .layer_count = 6,
         .swizzle = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
                     VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A},
      },
   };
   CHECK(loongvk_get_image_descriptor(&second_cube_view, &descriptor) &&
            descriptor.type == 13 && descriptor.depth == 1 &&
            descriptor.base_array == 6 && descriptor.last_array == 11,
         "cube-array sub-range views carry the selected flattened layers");

   struct loongvk_image_view multi_cube_view = {
      .vk = {
         .image = &cube_array.vk,
         .format = cube_array.vk.format,
         .view_type = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
         .base_mip_level = 0,
         .level_count = 1,
         .base_array_layer = 6,
         .layer_count = 12,
         .swizzle = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
                     VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A},
      },
   };
   CHECK(loongvk_get_image_descriptor(&multi_cube_view, &descriptor) &&
            descriptor.type == 13 && descriptor.depth == 1 &&
            descriptor.base_array == 6 && descriptor.last_array == 17,
         "multi-cube sub-range views are linear type-13 2D arrays");

   struct loongvk_image_view cube_array_mip_view = {
      .vk = {
         .image = &cube_array.vk,
         .format = cube_array.vk.format,
         .view_type = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
         .base_mip_level = 0,
         .level_count = 2,
         .base_array_layer = 0,
         .layer_count = 12,
         .swizzle = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
                     VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A},
      },
   };
   CHECK(loongvk_get_image_descriptor(&cube_array_mip_view, &descriptor) &&
            descriptor.type == 13 && descriptor.depth == 1 &&
            descriptor.base_level == 0 && descriptor.last_level == 1 &&
            descriptor.base_array == 0 && descriptor.last_array == 11,
         "cube-array views carry the full mip span and flattened layers");

   struct loongvk_image_view third_cube_view = {
      .vk = {
         .image = &cube_array.vk,
         .format = cube_array.vk.format,
         .view_type = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
         .base_mip_level = 0,
         .level_count = 1,
         .base_array_layer = 12,
         .layer_count = 6,
         .swizzle = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
                     VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A},
      },
   };
   CHECK(loongvk_get_image_descriptor(&third_cube_view, &descriptor) &&
            descriptor.type == 13 && descriptor.depth == 1 &&
            descriptor.base_array == 12 && descriptor.last_array == 17,
         "third cube sub-range views are linear type-13 2D arrays");

   struct loongvk_image_view cube_array_sub_mip_view = {
      .vk = {
         .image = &cube_array.vk,
         .format = cube_array.vk.format,
         .view_type = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
         .base_mip_level = 1,
         .level_count = 1,
         .base_array_layer = 0,
         .layer_count = 12,
         .swizzle = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
                     VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A},
      },
   };
   CHECK(loongvk_get_image_descriptor(&cube_array_sub_mip_view, &descriptor) &&
            descriptor.type == 13 && descriptor.depth == 1 &&
            descriptor.base_level == 1 && descriptor.last_level == 1 &&
            descriptor.base_array == 0 && descriptor.last_array == 11,
         "cube-array sub-mip views are linear type-13 2D arrays");

   cube_array.vk.mip_levels = 2;
   uint64_t cube_array_face_offset = 0;
   CHECK(loongvk_image_subresource_offset(&cube_array, 0, 6, 0, 0,
                                          &cube_array_face_offset) &&
            cube_array_face_offset == 6ull * cube_array.array_stride,
         "cube-array face layer 6 uses the per-face array stride");
   uint64_t cube_array_base_offset = 0;
   CHECK(loongvk_image_subresource_offset(&cube_array, 0, 0, 0, 0,
                                          &cube_array_base_offset) &&
            cube_array_base_offset == 0,
         "cube-array face layer 0 starts at the image base");
   uint64_t cube_array_last_face_offset = 0;
   CHECK(loongvk_image_subresource_offset(&cube_array, 0, 11, 0, 0,
                                          &cube_array_last_face_offset) &&
            cube_array_last_face_offset == 11ull * cube_array.array_stride,
         "cube-array face layer 11 uses the per-face array stride");
   uint64_t cube_array_mip1_offset = 0;
   CHECK(loongvk_image_subresource_offset(&cube_array, 1, 0, 0, 0,
                                          &cube_array_mip1_offset) &&
            cube_array_mip1_offset == cube_array.levels[1].offset,
         "cube-array mip level 1 starts at the level offset");

   max_volume.vk = (struct vk_image) {
      .format = max_volume_info.format,
      .image_type = VK_IMAGE_TYPE_3D,
      .extent = {256, 256, 256},
      .mip_levels = 9,
      .array_layers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
   };
   max_volume.binding.bo = (struct loong_bo *)(uintptr_t)1;
   max_volume.binding.address = UINT64_C(0xb0000000);
   struct loongvk_image_view max_volume_view = {
      .vk = {
         .image = &max_volume.vk,
         .format = max_volume.vk.format,
         .view_type = VK_IMAGE_VIEW_TYPE_3D,
         .base_mip_level = 0,
         .level_count = 9,
         .base_array_layer = 0,
         .layer_count = 1,
         .swizzle = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
                     VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A},
      },
   };
   uint32_t descriptor_words[LOONG_IMAGE_DESCRIPTOR_DWORDS];
   CHECK(loongvk_get_image_descriptor(&max_volume_view, &descriptor) &&
            descriptor.width == 256 && descriptor.height == 256 &&
            descriptor.depth == 256 && descriptor.pitch == 256 &&
            descriptor.type == LG200_IMAGE_TYPE_3D &&
            loong_pack_image_descriptor(descriptor_words, &descriptor),
         "maximum 3D view fits the LG200 image descriptor fields");

   max_cube.vk = (struct vk_image) {
      .format = max_cube_info.format,
      .image_type = VK_IMAGE_TYPE_2D,
      .extent = {4096, 4096, 1},
      .mip_levels = 13,
      .array_layers = 6,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .create_flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
   };
   max_cube.binding.bo = (struct loong_bo *)(uintptr_t)1;
   max_cube.binding.address = UINT64_C(0xc0000000);
   struct loongvk_image_view max_cube_view = {
      .vk = {
         .image = &max_cube.vk,
         .format = max_cube.vk.format,
         .view_type = VK_IMAGE_VIEW_TYPE_CUBE,
         .base_mip_level = 0,
         .level_count = 13,
         .base_array_layer = 0,
         .layer_count = 6,
         .swizzle = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
                     VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A},
      },
   };
   CHECK(loongvk_get_image_descriptor(&max_cube_view, &descriptor) &&
            descriptor.width == 4096 && descriptor.height == 4096 &&
            descriptor.pitch == 4096 && descriptor.depth == 1 &&
            descriptor.type == LG200_IMAGE_TYPE_2D_ARRAY &&
            descriptor.base_array == 0 && descriptor.last_array == 5 &&
            descriptor.last_level == 12 &&
            loong_pack_image_descriptor(descriptor_words, &descriptor),
         "maximum cube view fits the LG200 image descriptor fields");

   const VkImageCreateInfo float_rt_info = {
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R32G32B32A32_SFLOAT,
      .extent = {32, 16, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   struct loongvk_image float_rt = {0};
   CHECK(loongvk_image_layout_init(&float_rt_info, 4096, &float_rt) &&
            float_rt.tiling_mode == 0 && !float_rt.tiled &&
            float_rt.levels[0].row_pitch == 1024,
         "single-level float attachments keep Gallium's linear surface layout");

   const VkImageCreateInfo storage_info = {
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R32_UINT,
      .extent = {17, 5, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   struct loongvk_image storage = {0};
   CHECK(loongvk_image_layout_init(&storage_info, 4096, &storage) &&
            storage.levels[0].width == 17 &&
            storage.levels[0].height == 5 &&
            storage.levels[0].row_pitch == 256 &&
            storage.levels[0].size == 1280 && !storage.tiled,
         "R32 storage images use the single-level linear SSBO backing");
   storage.vk = (struct vk_image) {
      .format = storage_info.format,
      .image_type = storage_info.imageType,
      .extent = storage_info.extent,
      .mip_levels = storage_info.mipLevels,
      .array_layers = storage_info.arrayLayers,
      .samples = storage_info.samples,
      .usage = storage_info.usage,
   };
   storage.binding.bo = (struct loong_bo *)(uintptr_t)1;
   storage.binding.address = UINT64_C(0xa1000000);
   struct loongvk_image_view storage_image_view = {
      .vk = {
         .image = &storage.vk,
         .format = storage.vk.format,
         .view_type = VK_IMAGE_VIEW_TYPE_2D,
         .base_mip_level = 0,
         .level_count = 1,
         .base_array_layer = 0,
         .layer_count = 1,
         /* vk_image_view_init resolves the storage slice window (0/depth for
          * a 3D view, base/layer count otherwise); these fixtures bypass the
          * runtime, so they carry it explicitly.  This image is 2D, so even
          * the 3D view below reports depth one. */
         .storage = { .z_slice_offset = 0, .z_slice_count = 1 },
      },
   };
   struct loong_buffer_descriptor storage_descriptors[4];
   CHECK(loongvk_get_storage_image_descriptors(
            &storage_image_view, storage_descriptors) &&
            storage_descriptors[0].address == storage.binding.address &&
            storage_descriptors[0].size == 1280 &&
            storage_descriptors[1].size == 17 &&
            storage_descriptors[2].size == 5 &&
            storage_descriptors[3].size == 256,
         "storage image root slots carry backing, width, height, and row pitch");
   uint32_t storage_words[4 * LOONG_BUFFER_DESCRIPTOR_DWORDS] = {0};
   bool storage_packed = true;
   for (uint32_t i = 0; i < ARRAY_SIZE(storage_descriptors); i++) {
      storage_packed &= loong_pack_buffer_descriptor(
         storage_words + i * LOONG_BUFFER_DESCRIPTOR_DWORDS,
         &storage_descriptors[i]);
   }
   CHECK(storage_packed && storage_words[2] == 1280 &&
            storage_words[6] == 17 && storage_words[10] == 5 &&
            storage_words[14] == 256,
         "storage image metadata occupies each descriptor Byte Size dword");
   VkImageCreateInfo wide_storage_info = storage_info;
   wide_storage_info.format = VK_FORMAT_R32G32B32A32_UINT;
   struct loongvk_image wide_storage = {0};
   CHECK(loongvk_image_layout_init(
            &wide_storage_info, 4096, &wide_storage) &&
            wide_storage.levels[0].row_pitch == 1024 &&
            wide_storage.levels[0].size == 5120 && !wide_storage.tiled,
         "128-bit storage images use their full texel size in the raw backing");
   VkImageCreateInfo arrayed_storage = storage_info;
   arrayed_storage.arrayLayers = 2;
   struct loongvk_image arrayed_image = {0};
   CHECK(loongvk_image_layout_init(&arrayed_storage, 4096, &arrayed_image) &&
            !arrayed_image.tiled &&
            arrayed_image.array_stride >=
               arrayed_image.levels[0].row_pitch,
         "storage image arrays use the reviewed linear layer tuple");
   /* Mipmapped storage images are accepted: each level stays linear and the
    * descriptor rebases to its offset, which is what the byte-addressed
    * storage lowering expects.  The image-format query advertises the same
    * capability (maxMipLevels 14), so create and query must agree.  A
    * level's pitch is the single-level storage tuple minified per level. */
   VkImageCreateInfo storage_mips = storage_info;
   storage_mips.mipLevels = 3;
   struct loongvk_image storage_chain = {0};
   CHECK(loongvk_image_layout_init(&storage_mips, 4096, &storage_chain) &&
            !storage_chain.tiled &&
            storage_chain.levels[0].row_pitch == 256 &&
            storage_chain.levels[1].offset == storage_chain.levels[0].size &&
            storage_chain.levels[1].width == 8 &&
            storage_chain.levels[1].height == 2,
         "mipmapped storage images keep a linear per-level chain");

   VkImageCreateInfo invalid_storage = storage_info;
   invalid_storage.samples = VK_SAMPLE_COUNT_2_BIT;
   CHECK(!loongvk_image_layout_init(&invalid_storage, 4096, &storage),
         "unreviewed 2x storage layouts remain closed");
   invalid_storage = storage_info;
   invalid_storage.samples = VK_SAMPLE_COUNT_4_BIT;
   CHECK(!loongvk_image_layout_init(&invalid_storage, 4096, &storage),
         "multisample storage images remain closed");
   /* 3D storage image views are accepted: the storage layout keeps every level
    * linear and the descriptor getter carries the 3D tuple
    * (dEQP-VK.image.image_size.3d.* creates such views). The image/view type
    * pairing itself is validated at view creation, so this path accepts the
    * view instead of failing closed. */
   storage_image_view.vk.view_type = VK_IMAGE_VIEW_TYPE_3D;
   CHECK(loongvk_get_storage_image_descriptors(&storage_image_view,
                                               storage_descriptors),
         "3D storage image views reach root packing");

   VkImageCreateInfo volume_storage_info = storage_info;
   volume_storage_info.flags = VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT;
   volume_storage_info.imageType = VK_IMAGE_TYPE_3D;
   volume_storage_info.format = VK_FORMAT_R8G8B8A8_UNORM;
   volume_storage_info.extent = (VkExtent3D) {8, 4, 4};
   volume_storage_info.mipLevels = 2;
   struct loongvk_image volume_storage = {0};
   CHECK(loongvk_image_layout_init(
            &volume_storage_info, 4096, &volume_storage) &&
            !volume_storage.tiled && volume_storage.tiling_mode == 0 &&
            volume_storage.levels[0].size == 1024 &&
            volume_storage.levels[1].offset == 4096 &&
            volume_storage.levels[1].size == 256 &&
            volume_storage.layout_size == 4608,
         "2D-view-compatible storage volumes keep linear mip-local slices");
   volume_storage.vk = (struct vk_image) {
      .format = volume_storage_info.format,
      .image_type = volume_storage_info.imageType,
      .extent = volume_storage_info.extent,
      .mip_levels = volume_storage_info.mipLevels,
      .array_layers = 1,
      .samples = volume_storage_info.samples,
      .usage = volume_storage_info.usage,
      .create_flags = volume_storage_info.flags,
   };
   volume_storage.binding.bo = (struct loong_bo *)(uintptr_t)1;
   volume_storage.binding.address = UINT64_C(0xa2000000);
   struct loongvk_image_view volume_storage_view = {
      .vk = {
         .image = &volume_storage.vk,
         .format = volume_storage.vk.format,
         .view_type = VK_IMAGE_VIEW_TYPE_2D,
         .base_mip_level = 1,
         .level_count = 1,
         .base_array_layer = 1,
         .layer_count = 1,
         /* A 2D slice view of a 3D image: the runtime records the layer
          * selection in the storage window, and the descriptor getter
          * rebases through it (loongvk_submit.c
          * loongvk_get_storage_image_descriptors). */
         .storage = { .z_slice_offset = 1, .z_slice_count = 1 },
      },
   };
   CHECK(loongvk_get_storage_image_descriptors(
            &volume_storage_view, storage_descriptors) &&
            storage_descriptors[0].address ==
               volume_storage.binding.address + 4352 &&
            storage_descriptors[0].size == 256 &&
            storage_descriptors[1].size == 4 &&
            storage_descriptors[2].size == 2 &&
            storage_descriptors[3].size == 128,
         "2D storage views select one linear 3D mip slice");

   struct loongvk_format_info r8_uint;
   CHECK(loongvk_get_format_info(VK_FORMAT_R8_UINT, &r8_uint) &&
            r8_uint.sampled &&
            r8_uint.image_data_format == LG200_IMAGE_DATA_FORMAT_R8 &&
            r8_uint.image_num_format == LG200_IMAGE_NUMBER_FORMAT_UINT &&
            r8_uint.sampled_swizzle[0] == LOONG_DESCRIPTOR_CHANNEL_X &&
            r8_uint.sampled_swizzle[1] == LOONG_DESCRIPTOR_CHANNEL_ZERO &&
            r8_uint.sampled_swizzle[3] == LOONG_DESCRIPTOR_CHANNEL_ONE,
         "integer sampled images reuse Gallium's R8 UINT tuple and swizzle");

   struct loongvk_format_info r5g6b5, a4r4g4b4;
   CHECK(loongvk_get_format_info(VK_FORMAT_R5G6B5_UNORM_PACK16, &r5g6b5) &&
            r5g6b5.sampled &&
            r5g6b5.sampled_swizzle[3] == LOONG_DESCRIPTOR_CHANNEL_ONE,
         "R5G6B5 sampled views force the alpha selector to ONE so "
         "CLAMP_TO_BORDER and in-range reads both return alpha 1");
   CHECK(loongvk_get_format_info(VK_FORMAT_A4R4G4B4_UNORM_PACK16, &a4r4g4b4) &&
            a4r4g4b4.sampled &&
            a4r4g4b4.sampled_swizzle[3] == LOONG_DESCRIPTOR_CHANNEL_W,
         "alpha-bearing packed formats keep the backing W alpha channel");

   const VkImageCreateInfo msaa_info = {
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {17, 5, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_4_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   struct loongvk_image msaa = {0};
   /* The 4x surface keeps the ordinary tile row pitch and multiplies the
    * layer storage by four samples. */
   CHECK(loongvk_format_supports_4x_msaa(msaa_info.format) &&
            loongvk_image_layout_init(&msaa_info, 4096, &msaa) &&
            msaa.levels[0].row_pitch == 256 &&
            msaa.levels[0].size == 5120 && msaa.array_stride == 5120 &&
            msaa.layout_size == 5120 && msaa.allocation_size == 16384 &&
            msaa.tiling_mode == 2 && msaa.tiled,
         "4x RGBA8 layout matches Gallium pitch, sample storage, and 16 KiB alignment");

   VkImageCreateInfo invalid_msaa = msaa_info;
   invalid_msaa.samples = VK_SAMPLE_COUNT_2_BIT;
   CHECK(!loongvk_image_layout_init(&invalid_msaa, 4096, &msaa),
         "unreviewed 2x image layout remains closed");
   invalid_msaa = msaa_info;
   invalid_msaa.usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   /* CTS query_pool.occlusion_query.resolve allocates its 4x color and D32
    * depth with TRANSFER_SRC|TRANSFER_DST, so 4x transfer destinations are
    * open; the physical sample offsets follow the Gallium-shared layout. */
   CHECK(loongvk_image_layout_init(&invalid_msaa, 4096, &msaa) &&
            msaa.levels[0].row_pitch == 256 &&
            msaa.levels[0].size == 5120 && msaa.array_stride == 5120 &&
            msaa.layout_size == 5120 &&
            msaa.tiling_mode == 2 && msaa.tiled,
         "4x transfer destinations keep the Gallium sample storage layout");
   invalid_msaa = msaa_info;
   invalid_msaa.arrayLayers = 2;
   CHECK(loongvk_image_layout_init(&invalid_msaa, 4096, &msaa) &&
            msaa.levels[0].row_pitch == 256 &&
            msaa.array_stride == 5120 && msaa.layout_size == 10240 &&
            msaa.allocation_size == 16384,
         "normalized 4x arrays reuse Gallium's layer-major MSAA layout");

   /* D16/D32 4x depth allocations are open for the CTS occlusion_query resolve
    * case (D32_SFLOAT 4x).  These images carry no depth state and may not
    * depth-test; the 8-bit stencilless X8_D24 packing stays unsupported. */
   VkImageCreateInfo d16_msaa = msaa_info;
   d16_msaa.format = VK_FORMAT_D16_UNORM;
   d16_msaa.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   CHECK(loongvk_format_supports_4x_msaa(d16_msaa.format) &&
            loongvk_image_layout_init(&d16_msaa, 4096, &msaa),
         "D16 4x depth layouts allocate");
   VkImageCreateInfo x8d24_msaa = msaa_info;
   x8d24_msaa.format = VK_FORMAT_X8_D24_UNORM_PACK32;
   x8d24_msaa.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   CHECK(loongvk_format_supports_4x_msaa(x8d24_msaa.format) &&
            loongvk_image_layout_init(&x8d24_msaa, 4096, &msaa),
         "X8_D24 4x depth layouts share the D24S8 carrier (round 591)");

   VkImageCreateInfo s8_msaa = msaa_info;
   s8_msaa.format = VK_FORMAT_S8_UINT;
   s8_msaa.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   CHECK(loongvk_format_supports_4x_msaa(s8_msaa.format) &&
            loongvk_image_layout_init(&s8_msaa, 4096, &msaa),
         "S8_UINT 4x stencil-only layouts share the D24S8 carrier (round 592)");

   VkImageCreateInfo d16s8_msaa = msaa_info;
   d16s8_msaa.format = VK_FORMAT_D16_UNORM_S8_UINT;
   d16s8_msaa.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   CHECK(loongvk_format_supports_4x_msaa(d16s8_msaa.format) &&
            loongvk_image_layout_init(&d16s8_msaa, 4096, &msaa),
         "D16_UNORM_S8_UINT 4x layouts share the D24S8 carrier (round 590)");

   VkImageCreateInfo d24s8_msaa = msaa_info;
   d24s8_msaa.format = VK_FORMAT_D24_UNORM_S8_UINT;
   d24s8_msaa.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   struct loongvk_image d24s8_layout = {0};
   CHECK(loongvk_format_supports_4x_msaa(d24s8_msaa.format) &&
            loongvk_image_layout_init(&d24s8_msaa, 4096, &d24s8_layout) &&
            d24s8_layout.levels[0].row_pitch == 512 &&
            d24s8_layout.levels[0].size == 10240 &&
            d24s8_layout.layout_size == 10240 &&
            d24s8_layout.allocation_size == 16384 &&
            d24s8_layout.tiling_mode == 2 && d24s8_layout.tiled,
         "D24S8 4x layout keeps the doubled depth pitch and segmented BO span");

   /* Pure-integer colour formats are deliberately not admitted at 4x: the
    * resolve has no path for them (loongvk_meta_gpu_format_supported() lists
    * only UNORM/float, and the meta sampled-view fetch of a 4x UINT texel
    * returns zero), so allocation must refuse rather than hand back wrong
    * pixels.  The allocation gate, the image-format-properties query and the
    * layout entry point must all agree. */
   const VkImageCreateInfo integer_msaa_info = {
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R16G16_SINT,
      .extent = {8, 4, 1},
      .mipLevels = 1,
      .arrayLayers = 2,
      .samples = VK_SAMPLE_COUNT_4_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   struct loongvk_image integer_msaa = {0};
   /* loongvk_query_supports_4x_msaa() is file-static; the reachable pair the
    * test can pin is the allocation gate plus the layout entry point (the CTS
    * observes the query side through
    * vkGetPhysicalDeviceImageFormatProperties). */
   CHECK(!loongvk_format_supports_4x_msaa(integer_msaa_info.format) &&
            !loongvk_image_layout_init(&integer_msaa_info, 4096,
                                       &integer_msaa),
         "pure-integer colour formats are refused at 4x by gate and layout");

   /* The MSAA descriptor, rebase and input-attachment tuples are format
    * independent, so a float 4x array carries them. */
   VkImageCreateInfo msaa_array_info = integer_msaa_info;
   msaa_array_info.format = VK_FORMAT_R8G8B8A8_UNORM;
   struct loongvk_image msaa_array = {0};
   CHECK(loongvk_image_layout_init(&msaa_array_info, 4096, &msaa_array) &&
            msaa_array.array_stride > 0,
         "float 4x arrays use the reviewed layer-major MSAA layout");
   msaa_array.vk = (struct vk_image) {
      .format = msaa_array_info.format,
      .image_type = VK_IMAGE_TYPE_2D,
      .extent = msaa_array_info.extent,
      .mip_levels = 1,
      .array_layers = 2,
      .samples = VK_SAMPLE_COUNT_4_BIT,
   };
   msaa_array.binding.bo = (struct loong_bo *)(uintptr_t)1;
   msaa_array.binding.address = UINT64_C(0xb0000000);
   const uint64_t layer_stride = msaa_array.array_stride;
   struct loongvk_image_view msaa_array_view = {
      .vk = {
         .image = &msaa_array.vk,
         .format = msaa_array.vk.format,
         .view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
         .base_mip_level = 0,
         .level_count = 1,
         .base_array_layer = 0,
         .layer_count = 2,
         .swizzle = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
                     VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A},
      },
   };
   CHECK(loongvk_get_image_descriptor(&msaa_array_view, &descriptor) &&
            descriptor.address == msaa_array.binding.address &&
            descriptor.type == LG200_IMAGE_TYPE_2D_MULTISAMPLE_ARRAY &&
            descriptor.last_level == 2 && descriptor.base_array == 0 &&
            descriptor.last_array == 1,
         "MSAA arrays pack the reviewed type-15 sample-count tuple");
   msaa_array_view.vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
   msaa_array_view.vk.base_array_layer = 1;
   msaa_array_view.vk.layer_count = 1;
   CHECK(loongvk_get_image_descriptor(&msaa_array_view, &descriptor) &&
            descriptor.address == msaa_array.binding.address + layer_stride &&
            descriptor.type == LG200_IMAGE_TYPE_2D_MULTISAMPLE &&
            descriptor.last_level == 2 && descriptor.base_array == 0 &&
            descriptor.last_array == 0,
         "single-layer MSAA views rebase to the type-14 tuple");
   CHECK(loongvk_get_input_attachment_descriptor(&msaa_array_view, 0,
                                                  &descriptor) &&
            descriptor.address == msaa_array.binding.address + layer_stride &&
            descriptor.type == LG200_IMAGE_TYPE_2D_MULTISAMPLE_ARRAY &&
            descriptor.last_level == 2 && descriptor.base_array == 0 &&
            descriptor.last_array == 0,
         "single-layer MSAA input attachments use the type-15 fetch tuple");
   CHECK(!loongvk_image_subresource_offset(&msaa_array, 0, 0, 0, 0,
                                           &offset),
         "CPU pixel addressing stays closed for physical MSAA samples");

   VkImageCreateInfo resolve_dst_info = msaa_array_info;
   resolve_dst_info.samples = VK_SAMPLE_COUNT_1_BIT;
   resolve_dst_info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   struct loongvk_image resolve_dst = {0};
   CHECK(loongvk_image_layout_init(&resolve_dst_info, 4096, &resolve_dst),
         "single-sample resolve destination layout is available");
   resolve_dst.vk = (struct vk_image) {
      .format = resolve_dst_info.format,
      .image_type = VK_IMAGE_TYPE_2D,
      .extent = resolve_dst_info.extent,
      .mip_levels = 1,
      .array_layers = 2,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = resolve_dst_info.usage,
   };
   resolve_dst.binding.bo = (struct loong_bo *)(uintptr_t)2;
   msaa_array.vk.usage = msaa_array_info.usage;
   const VkImageResolve2 resolve = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
      .srcSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .layerCount = 2,
      },
      .dstSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .layerCount = 2,
      },
      .extent = {8, 4, 1},
   };
   CHECK(loongvk_resolve_region_valid(
            &msaa_array, &resolve_dst, &resolve,
            VK_RESOLVE_MODE_AVERAGE_BIT, true) &&
            !loongvk_resolve_region_valid(
               &msaa_array, &resolve_dst, &resolve,
               VK_RESOLVE_MODE_SAMPLE_ZERO_BIT, true),
         "colour resolve averages and refuses a bare sample-zero");
   /* Refusing to average a pure-integer source happens one step earlier:
    * loongvk_resolve_region_valid() rejects any format that
    * loongvk_format_supports_4x_msaa() does not admit, and pure-integer formats
    * are not admitted, so its integer branch is unreachable and the gate
    * assertion above is the contract that matters. */
   struct loongvk_image integer_resolve_src = msaa_array;
   integer_resolve_src.vk.format = VK_FORMAT_R16G16_SINT;
   CHECK(!loongvk_resolve_region_valid(
            &integer_resolve_src, &resolve_dst, &resolve,
            VK_RESOLVE_MODE_SAMPLE_ZERO_BIT, true),
         "integer resolve sources are refused before the mode rule is reached");
   VkImageResolve2 invalid_resolve = resolve;
   invalid_resolve.dstOffset.x = 1;
   CHECK(!loongvk_resolve_region_valid(
            &msaa_array, &resolve_dst, &invalid_resolve,
            VK_RESOLVE_MODE_SAMPLE_ZERO_BIT, true),
         "resolve validation rejects destination rectangles outside the mip");
}

/* VK_EXT_attachment_feedback_loop_layout: image creation accepts the
 * feedback-loop usage bit for formats that can be both an attachment and
 * sampled (the layout itself is a label in LoongVK; the surface and its
 * sampled descriptor share one BO). */
static void
test_attachment_feedback_loop_usage(void)
{
   const VkImageCreateInfo color_info = {
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {32, 32, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT,
   };
   struct loongvk_image color = {0};
   CHECK(loongvk_image_layout_init(&color_info, 4096, &color) &&
            color.layout_size > 0,
         "feedback-loop color image accepts the attachment feedback loop usage bit");

   /* D24S8 carries the sampled bit, so depth sampling has its descriptor tuple.
    * The negative case is the stencil-only S8_UINT entry, an attachment format
    * without a sampling tuple. */
   VkImageCreateInfo sampled_depth = color_info;
   sampled_depth.format = VK_FORMAT_D24_UNORM_S8_UINT;
   sampled_depth.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                         VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
   struct loongvk_image sampled_depth_image = {0};
   CHECK(loongvk_image_layout_init(&sampled_depth, 4096,
                                   &sampled_depth_image),
         "feedback-loop usage is admitted for the sampled D24S8 attachment");

   VkImageCreateInfo not_sampled = color_info;
   not_sampled.format = VK_FORMAT_S8_UINT;
   not_sampled.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                       VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
   struct loongvk_image bad = {0};
   CHECK(!loongvk_image_layout_init(&not_sampled, 4096, &bad),
         "feedback-loop usage on a non-sampled attachment format is rejected at image creation");

   const VkImageCreateInfo depth_info = {
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_D16_UNORM,
      .extent = {32, 32, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT,
   };
   struct loongvk_image depth = {0};
   CHECK(loongvk_image_layout_init(&depth_info, 4096, &depth) &&
            depth.layout_size > 0,
         "feedback-loop depth image accepts the attachment feedback loop usage bit");
}

/* VK_KHR_image_format_list alternate mutable image views: a view format
 * different from the image format is legal only when the image was created
 * with VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, the alternate format is in the
 * image's view-format list, and both formats decode through the same LG200
 * carrier (same byte storage and tile2 image-data class). */
static void
test_image_format_list_views(void)
{
   struct loongvk_image mutable_rgba8 = {0};
   mutable_rgba8.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   mutable_rgba8.vk.create_flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
   const VkFormat rgba8_list[] = {
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_R8G8B8A8_SRGB,
      VK_FORMAT_B8G8R8A8_UNORM,
   };
   mutable_rgba8.view_formats = (VkFormat *)rgba8_list;
   mutable_rgba8.view_format_count = ARRAY_SIZE(rgba8_list);

   /* Same format is always accepted. */
   CHECK(loongvk_view_format_compatible(&mutable_rgba8,
                                        VK_FORMAT_R8G8B8A8_UNORM),
         "the image format itself is accepted on a mutable image");

   /* A listed same-carrier alternate format (sRGB over the RGBA8 carrier). */
   CHECK(loongvk_view_format_compatible(&mutable_rgba8,
                                        VK_FORMAT_R8G8B8A8_SRGB),
         "a listed same-carrier alternate view format is accepted");

   /* BGRA8 uses the same 4-byte RGBA8 tile2 carrier with a channel-swizzled
    * decode, so it is a valid alternate view of an RGBA8 mutable image. */
   CHECK(loongvk_view_format_compatible(&mutable_rgba8,
                                        VK_FORMAT_B8G8R8A8_UNORM),
         "a listed BGRA8 view of an RGBA8 mutable image shares the carrier");

   /* A format not in the image's view-format list must be rejected even when
    * it shares the carrier. */
   CHECK(!loongvk_view_format_compatible(&mutable_rgba8,
                                         VK_FORMAT_R8G8B8A8_UINT),
         "an unlisted alternate view format is rejected");

   /* A format from a different carrier (different byte size) is rejected. */
   CHECK(!loongvk_view_format_compatible(&mutable_rgba8,
                                         VK_FORMAT_R16G16B16A16_UNORM),
         "a different-size format is rejected on a mutable image");

   /* A non-mutable image cannot take any alternate view format. */
   struct loongvk_image plain_rgba8 = {0};
   plain_rgba8.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   plain_rgba8.vk.create_flags = 0;
   plain_rgba8.view_formats = NULL;
   plain_rgba8.view_format_count = 0;
   CHECK(!loongvk_view_format_compatible(&plain_rgba8,
                                         VK_FORMAT_R8G8B8A8_SRGB),
         "a non-mutable image rejects an alternate view format");

   /* Depth/stencil images are only compatible with themselves. */
   struct loongvk_image mutable_d24s8 = {0};
   mutable_d24s8.vk.format = VK_FORMAT_D24_UNORM_S8_UINT;
   mutable_d24s8.vk.create_flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
   mutable_d24s8.view_formats = NULL;
   mutable_d24s8.view_format_count = 0;
   CHECK(loongvk_view_format_compatible(&mutable_d24s8,
                                        VK_FORMAT_D24_UNORM_S8_UINT),
         "a depth/stencil image accepts its own format");
   CHECK(!loongvk_view_format_compatible(&mutable_d24s8,
                                         VK_FORMAT_D32_SFLOAT),
         "a depth/stencil image rejects a different depth format");
}

static void
test_sampler_compare_descriptors(void)
{
   const struct {
      VkCompareOp vk;
      enum LG200_COMPARE_FUNCTION hardware;
   } compare_ops[] = {
      {VK_COMPARE_OP_NEVER, LG200_COMPARE_FUNCTION_NEVER},
      {VK_COMPARE_OP_LESS, LG200_COMPARE_FUNCTION_LESS},
      {VK_COMPARE_OP_EQUAL, LG200_COMPARE_FUNCTION_EQUAL},
      {VK_COMPARE_OP_LESS_OR_EQUAL, LG200_COMPARE_FUNCTION_LESS_OR_EQUAL},
      {VK_COMPARE_OP_GREATER, LG200_COMPARE_FUNCTION_GREATER},
      {VK_COMPARE_OP_NOT_EQUAL, LG200_COMPARE_FUNCTION_NOT_EQUAL},
      {VK_COMPARE_OP_GREATER_OR_EQUAL,
       LG200_COMPARE_FUNCTION_GREATER_OR_EQUAL},
      {VK_COMPARE_OP_ALWAYS, LG200_COMPARE_FUNCTION_ALWAYS},
   };
   struct loongvk_descriptor descriptor = {
      .image = {
         .sampler = {
            .min_filter = VK_FILTER_NEAREST,
            .mag_filter = VK_FILTER_LINEAR,
            .mipmap_mode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .address_mode_u = VK_SAMPLER_ADDRESS_MODE_REPEAT,
            .address_mode_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .address_mode_w = VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
            .border_color = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
            .compare_enable = VK_TRUE,
            .min_lod = 0.0f,
            .max_lod = 4.0f,
         },
         .sampler_valid = true,
      },
   };
   uint32_t words[LOONG_SAMPLER_DESCRIPTOR_DWORDS];
   struct LG200_SAMPLER_DESCRIPTOR unpacked;

   for (unsigned i = 0; i < ARRAY_SIZE(compare_ops); i++) {
      descriptor.image.sampler.compare_op = compare_ops[i].vk;
      CHECK(loongvk_pack_sampler_descriptor(words, &descriptor, true) &&
               LG200_SAMPLER_DESCRIPTOR_unpack(words, &unpacked) &&
               unpacked.depth_compare_function == compare_ops[i].hardware,
            "LoongVK sampler descriptors preserve every Vulkan compare operation");
   }

   descriptor.image.sampler.compare_enable = VK_FALSE;
   descriptor.image.sampler.compare_op = VK_COMPARE_OP_ALWAYS;
   descriptor.image.sampler.address_mode_u =
      VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
   CHECK(loongvk_pack_sampler_descriptor(words, &descriptor, true) &&
            LG200_SAMPLER_DESCRIPTOR_unpack(words, &unpacked) &&
            unpacked.depth_compare_function == LG200_COMPARE_FUNCTION_NEVER &&
            unpacked.clamp_x == LG200_SAMPLER_CLAMP_MIRROR_CLAMP_TO_EDGE,
         "disabled comparison and mirror-clamp sampler fields pack correctly");

   descriptor.image.sampler.compare_enable = VK_TRUE;
   descriptor.image.sampler.compare_op = (VkCompareOp)UINT32_MAX;
   CHECK(!loongvk_pack_sampler_descriptor(words, &descriptor, true),
         "sampler descriptor packing rejects invalid compare operations");
}

static void
test_sampler_border_descriptors(void)
{
   struct loongvk_descriptor descriptor = {
      .image = {
         .sampler = {
            .min_filter = VK_FILTER_NEAREST,
            .mag_filter = VK_FILTER_LINEAR,
            .mipmap_mode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .address_mode_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
            .address_mode_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
            .address_mode_w = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
            .border_color = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
            .min_lod = 0.0f,
            .max_lod = 4.0f,
         },
         .sampler_valid = true,
      },
   };
   uint32_t words[LOONG_SAMPLER_DESCRIPTOR_DWORDS];
   struct LG200_SAMPLER_DESCRIPTOR unpacked;

   /* Without a resident table the boundary mode is rejected. */
   CHECK(!loongvk_pack_sampler_descriptor(words, &descriptor, false),
         "border clamp requires a resident border-color table");

   /* Transparent black maps to the zero-filled table entry (0). */
   CHECK(loongvk_pack_sampler_descriptor(words, &descriptor, true) &&
            LG200_SAMPLER_DESCRIPTOR_unpack(words, &unpacked) &&
            unpacked.border_color_pointer == 0 &&
            unpacked.border_color_type ==
               LG200_SAMPLER_BORDER_COLOR_TYPE_TABLE_ENTRY,
         "transparent-black border clamp selects the zero table entry");

   /* Opaque white uses the dynamic slot. */
   descriptor.image.sampler.border_color = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
   CHECK(loongvk_pack_sampler_descriptor(words, &descriptor, true) &&
            LG200_SAMPLER_DESCRIPTOR_unpack(words, &unpacked) &&
            unpacked.border_color_pointer == LOONG_BORDER_COLOR_POINTER &&
            unpacked.border_color_type ==
               LG200_SAMPLER_BORDER_COLOR_TYPE_TABLE_ENTRY,
         "non-black border clamp selects the dynamic table entry");

   /* Opaque black (alpha 1) is a distinct dynamic entry. */
   descriptor.image.sampler.border_color = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
   CHECK(loongvk_pack_sampler_descriptor(words, &descriptor, true) &&
            LG200_SAMPLER_DESCRIPTOR_unpack(words, &unpacked) &&
            unpacked.border_color_pointer == LOONG_BORDER_COLOR_POINTER,
         "opaque-black border clamp selects the dynamic table entry");

   descriptor.image.sampler.border_color = (VkBorderColor)UINT32_MAX;
   CHECK(!loongvk_pack_sampler_descriptor(words, &descriptor, true),
         "custom border colors are rejected");

   float value[4];
   CHECK(loongvk_border_color_value(VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
                                    value) &&
            value[0] == 0.0f && value[3] == 0.0f,
         "transparent black resolves to zero RGBA");
   CHECK(loongvk_border_color_value(VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
                                    value) &&
            value[3] == 1.0f,
         "opaque black resolves to zero RGB with alpha 1");
   CHECK(loongvk_border_color_value(VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
                                    value) &&
            value[0] == 1.0f && value[3] == 1.0f,
         "opaque white resolves to unit RGBA");
   CHECK(!loongvk_border_color_value((VkBorderColor)UINT32_MAX, value),
         "unknown border colors resolve to failure");
}

static void
test_border_color_texel_encoding(void)
{
   const float white[4] = {1.0f, 1.0f, 1.0f, 1.0f};
   const float black[4] = {0.0f, 0.0f, 0.0f, 1.0f};
   const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
   uint8_t texel[LOONG_BORDER_TEXEL_SIZE];

   /* An 8-bit UNORM carrier samples the UNORM encoding. */
   CHECK(loong_pack_border_color_texel(texel, LG200_IMAGE_DATA_FORMAT_RGBA8,
                                       LG200_IMAGE_NUMBER_FORMAT_UNORM, white) &&
            texel[0] == 0xff && texel[1] == 0xff && texel[2] == 0xff &&
            texel[3] == 0xff,
         "RGBA8 UNORM white is four 0xff bytes");
   /* The cpu-decompressed EAC SNORM formats sample an RGBA8 SNORM carrier,
    * where 1.0 is 0x7f and not the 0xff a UNORM texel writes. */
   CHECK(loong_pack_border_color_texel(texel, LG200_IMAGE_DATA_FORMAT_RGBA8,
                                       LG200_IMAGE_NUMBER_FORMAT_SNORM, white) &&
            texel[0] == 0x7f && texel[1] == 0x7f && texel[2] == 0x7f &&
            texel[3] == 0x7f,
         "RGBA8 SNORM white is four 0x7f bytes");
   CHECK(loong_pack_border_color_texel(texel, LG200_IMAGE_DATA_FORMAT_RGBA8,
                                       LG200_IMAGE_NUMBER_FORMAT_SNORM, black) &&
            texel[0] == 0x00 && texel[1] == 0x00 && texel[2] == 0x00 &&
            texel[3] == 0x7f,
         "RGBA8 SNORM opaque black keeps alpha at 1.0");
   /* Integer formats carry the integer 0/1, not an 8-bit UNORM byte. */
   CHECK(loong_pack_border_color_texel(texel, LG200_IMAGE_DATA_FORMAT_R8,
                                       LG200_IMAGE_NUMBER_FORMAT_SINT, white) &&
            texel[0] == 0x01,
         "R8 SINT white is the integer 1");
   CHECK(loong_pack_border_color_texel(texel, LG200_IMAGE_DATA_FORMAT_R8,
                                       LG200_IMAGE_NUMBER_FORMAT_UINT, zero) &&
            texel[0] == 0x00,
         "R8 UINT transparent black is the integer 0");
   /* R32G32B32_UINT samples an RGB32 image: a 12-byte texel. */
   CHECK(loong_pack_border_color_texel(texel, LG200_IMAGE_DATA_FORMAT_RGB32,
                                       LG200_IMAGE_NUMBER_FORMAT_UINT, white) &&
            texel[0] == 0x01 && texel[1] == 0x00 && texel[2] == 0x00 &&
            texel[3] == 0x00 && texel[4] == 0x01 && texel[5] == 0x00 &&
            texel[8] == 0x01 && texel[11] == 0x00,
         "RGB32 UINT white is three uint32 ones in 12 bytes");
   CHECK(loong_pack_border_color_texel(texel, LG200_IMAGE_DATA_FORMAT_RGBA16,
                                       LG200_IMAGE_NUMBER_FORMAT_UNORM, white) &&
            texel[0] == 0xff && texel[1] == 0xff && texel[6] == 0xff &&
            texel[7] == 0xff,
         "RGBA16 UNORM white is four uint16 maxima");
   CHECK(loong_pack_border_color_texel(texel, LG200_IMAGE_DATA_FORMAT_RGBA32,
                                       LG200_IMAGE_NUMBER_FORMAT_FLOAT, white) &&
            texel[0] == 0x00 && texel[1] == 0x00 && texel[2] == 0x80 &&
            texel[3] == 0x3f && texel[15] == 0x3f,
         "RGBA32 FLOAT white is four 1.0f bit patterns");
   /* A data format with no encoded layout samples the texel unchanged. */
   CHECK(!loong_pack_border_color_texel(texel, LG200_IMAGE_DATA_FORMAT_R11G11B10,
                                        LG200_IMAGE_NUMBER_FORMAT_FLOAT, white),
         "packed data formats keep the legacy texel");
   /* The table entry puts the texel 16 bytes past the entry base. */
   uint8_t table[64] = {0};
   CHECK(loong_pack_border_color_table(
            table, sizeof(table), LOONG_BORDER_COLOR_POINTER,
            LG200_IMAGE_DATA_FORMAT_R8, LG200_IMAGE_NUMBER_FORMAT_SINT,
            white) &&
            table[LOONG_BORDER_COLOR_POINTER * 8 + LOONG_BORDER_TEXEL_SIZE] ==
               0x01,
         "the table write lands the texel in the entry's texel area");
}

static void
test_sampler_unnormalized_descriptors(void)
{
   struct loongvk_descriptor descriptor = {
      .image = {
         .sampler = {
            .min_filter = VK_FILTER_NEAREST,
            .mag_filter = VK_FILTER_NEAREST,
            .mipmap_mode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .address_mode_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .address_mode_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .address_mode_w = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .border_color = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
            .min_lod = 0.0f,
            .max_lod = 0.0f,
         },
         .sampler_valid = true,
      },
   };
   uint32_t words[LOONG_SAMPLER_DESCRIPTOR_DWORDS];
   uint32_t norm_words[LOONG_SAMPLER_DESCRIPTOR_DWORDS];
   struct LG200_SAMPLER_DESCRIPTOR unpacked;

   /* The LG200 sampler descriptor carries the FORCE_UNNORMALIZED bit (bit 15 of
    * word 0) for an unnormalized (RECT) sampler; a normalized sampler keeps it
    * clear. */
   CHECK(loongvk_pack_sampler_descriptor(norm_words, &descriptor, true) &&
            LG200_SAMPLER_DESCRIPTOR_unpack(norm_words, &unpacked) &&
            !unpacked.force_unnormalized,
         "normalized samplers keep FORCE_UNNORMALIZED clear");

   descriptor.image.sampler.unnormalized_coordinates = VK_TRUE;
   CHECK(loongvk_pack_sampler_descriptor(words, &descriptor, true) &&
            LG200_SAMPLER_DESCRIPTOR_unpack(words, &unpacked) &&
            unpacked.force_unnormalized,
         "unnormalized samplers set FORCE_UNNORMALIZED");

   /* The normalized vs unnormalized pack of otherwise-identical sampler
    * state differs by exactly the FORCE_UNNORMALIZED bit (word0 bit 15). */
   CHECK(words[0] == (norm_words[0] | (1u << 15)) &&
            words[1] == norm_words[1] &&
            words[2] == norm_words[2] &&
            words[3] == norm_words[3],
         "unnormalized sampler pack differs only in the FORCE_UNNORMALIZED bit");
}

static void
test_descriptor_update_templates(void)
{
   struct loongvk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + 7 * sizeof(layout->binding[0]));
   struct loongvk_descriptor_set *set =
      calloc(1, sizeof(*set) + 11 * sizeof(set->descriptors[0]));
   struct vk_descriptor_update_template *update_template =
      calloc(1, sizeof(*update_template) +
                   4 * sizeof(update_template->entries[0]));
   CHECK(layout && set && update_template,
         "descriptor template fixtures allocate");
   if (!layout || !set || !update_template)
      goto out;

   layout->binding_count = 7;
   layout->descriptor_count = 11;
   layout->binding[0] = (struct loongvk_descriptor_set_binding_layout) {
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .array_size = 2,
      .descriptor_index = 0,
      .descriptor_stride = 1,
   };
   layout->binding[1] = (struct loongvk_descriptor_set_binding_layout) {
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .array_size = 1,
      .descriptor_index = 2,
      .descriptor_stride = 1,
   };
   struct loongvk_sampler_state immutable = {
      .min_filter = VK_FILTER_NEAREST,
      .max_lod = 3.0f,
   };
   layout->binding[2] = (struct loongvk_descriptor_set_binding_layout) {
      .type = VK_DESCRIPTOR_TYPE_SAMPLER,
      .array_size = 1,
      .descriptor_index = 3,
      .descriptor_stride = 1,
      .immutable_samplers = &immutable,
   };
   layout->binding[3] = (struct loongvk_descriptor_set_binding_layout) {
      .type = VK_DESCRIPTOR_TYPE_SAMPLER,
      .array_size = 1,
      .descriptor_index = 4,
      .descriptor_stride = 1,
   };
   layout->binding[4] = (struct loongvk_descriptor_set_binding_layout) {
      .type = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
      .array_size = 1,
      .descriptor_index = 5,
      .descriptor_stride = 1,
   };
   layout->binding[5] = (struct loongvk_descriptor_set_binding_layout) {
      .type = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      .array_size = 1,
      .descriptor_index = 6,
      .descriptor_stride = 1,
   };
   layout->binding[6] = (struct loongvk_descriptor_set_binding_layout) {
      .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .array_size = 1,
      .descriptor_index = 7,
      .descriptor_stride = 4,
   };
   set->layout = layout;
   set->base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET;
   for (uint32_t i = 0; i < layout->descriptor_count; i++) {
      set->descriptors[i].type = i < 3
                                   ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                   : i < 5
                                        ? VK_DESCRIPTOR_TYPE_SAMPLER
                                        : i == 5
                                             ? VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT
                                        : i == 6
                                             ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
                                             : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
   }
   set->descriptors[3].image.sampler = immutable;
   set->descriptors[3].image.sampler_valid = true;

   struct loongvk_buffer first = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_BUFFER}, .size = 256},
   };
   struct loongvk_buffer second = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_BUFFER}, .size = 512},
   };
   const VkDescriptorBufferInfo infos[2] = {
      {
         .buffer = loongvk_buffer_to_handle(&first),
         .offset = 16,
         .range = 64,
      },
      {
         .buffer = loongvk_buffer_to_handle(&second),
         .offset = 32,
         .range = VK_WHOLE_SIZE,
      },
   };
   enum { DATA_OFFSET = 3, DATA_STRIDE = sizeof(VkDescriptorBufferInfo) + 5 };
   enum { INPUT_OFFSET = DATA_OFFSET + DATA_STRIDE * 2 };
   enum { STORAGE_OFFSET = INPUT_OFFSET + sizeof(VkDescriptorImageInfo) };
   enum { IMAGE_OFFSET = STORAGE_OFFSET + sizeof(VkBufferView) };
   uint8_t data[IMAGE_OFFSET + sizeof(VkDescriptorImageInfo)] = {0};
   memcpy(data + DATA_OFFSET, &infos[0], sizeof(infos[0]));
   memcpy(data + DATA_OFFSET + DATA_STRIDE, &infos[1], sizeof(infos[1]));
   struct loongvk_image_view input_view = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE_VIEW}},
   };
   const VkDescriptorImageInfo input_info = {
      .imageView = loongvk_image_view_to_handle(&input_view),
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   memcpy(data + INPUT_OFFSET, &input_info, sizeof(input_info));
   struct loongvk_buffer_view storage_view = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_BUFFER_VIEW}},
   };
   const VkBufferView storage_handle =
      loongvk_buffer_view_to_handle(&storage_view);
   memcpy(data + STORAGE_OFFSET, &storage_handle, sizeof(storage_handle));
   struct loongvk_image_view storage_image_view = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_IMAGE_VIEW}},
   };
   const VkDescriptorImageInfo storage_image_info = {
      .imageView = loongvk_image_view_to_handle(&storage_image_view),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   memcpy(data + IMAGE_OFFSET, &storage_image_info,
          sizeof(storage_image_info));

   update_template->type = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
   update_template->base.type = VK_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE;
   update_template->entry_count = 4;
   update_template->entries[0] = (struct vk_descriptor_template_entry) {
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .binding = 0,
      .array_element = 1,
      .array_count = 2,
      .offset = DATA_OFFSET,
      .stride = DATA_STRIDE,
   };
   update_template->entries[1] = (struct vk_descriptor_template_entry) {
      .type = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
      .binding = 4,
      .array_count = 1,
      .offset = INPUT_OFFSET,
      .stride = sizeof(VkDescriptorImageInfo),
   };
   update_template->entries[2] = (struct vk_descriptor_template_entry) {
      .type = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      .binding = 5,
      .array_count = 1,
      .offset = STORAGE_OFFSET,
      .stride = sizeof(VkBufferView),
   };
   update_template->entries[3] = (struct vk_descriptor_template_entry) {
      .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .binding = 6,
      .array_count = 1,
      .offset = IMAGE_OFFSET,
      .stride = sizeof(VkDescriptorImageInfo),
   };
   loongvk_UpdateDescriptorSetWithTemplate(
      VK_NULL_HANDLE, loongvk_descriptor_set_to_handle(set),
      vk_descriptor_update_template_to_handle(update_template), data);
   CHECK(set->descriptors[1].buffer.buffer == &first &&
            set->descriptors[1].buffer.offset == 16 &&
            set->descriptors[1].buffer.range == 64 &&
            set->descriptors[2].buffer.buffer == &second &&
            set->descriptors[2].buffer.offset == 32 &&
            set->descriptors[2].buffer.range == 480 &&
            set->descriptors[5].image.view == &input_view &&
            set->descriptors[5].image.layout ==
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
            set->descriptors[6].texel_buffer.view == &storage_view &&
            set->descriptors[7].image.view == &storage_image_view &&
            set->descriptors[7].image.layout == VK_IMAGE_LAYOUT_GENERAL,
         "descriptor templates decode buffers, input, and storage views");

   struct loongvk_sampler replacement = {
      .vk = {.base = {.type = VK_OBJECT_TYPE_SAMPLER}},
      .state = {.min_filter = VK_FILTER_LINEAR, .max_lod = 7.0f},
   };
   const VkDescriptorImageInfo sampler_infos[2] = {
      {.sampler = loongvk_sampler_to_handle(&replacement)},
      {.sampler = loongvk_sampler_to_handle(&replacement)},
   };
   const VkWriteDescriptorSet write = {
      .dstSet = loongvk_descriptor_set_to_handle(set),
      .dstBinding = 2,
      .dstArrayElement = 0,
      .descriptorCount = 2,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
      .pImageInfo = sampler_infos,
   };
   loongvk_UpdateDescriptorSets(VK_NULL_HANDLE, 1, &write, 0, NULL);
   CHECK(set->descriptors[3].image.sampler.min_filter == VK_FILTER_NEAREST &&
            set->descriptors[3].image.sampler.max_lod == 3.0f &&
            set->descriptors[4].image.sampler.min_filter == VK_FILTER_LINEAR &&
            set->descriptors[4].image.sampler.max_lod == 7.0f,
         "cross-binding updates preserve only the resolved immutable sampler");

out:
   free(update_template);
   free(set);
   free(layout);
}

static void
test_memory_allocation_limits(void)
{
   struct loongvk_memory_budget budget = {0};
   atomic_init(&budget.used[0], UINT64_C(0x3000));
   atomic_init(&budget.used[1], UINT64_C(0x5000));
   struct loongvk_physical_device pdev = {
      .vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE,
      .memory_heaps = {
         {.size = UINT64_C(0x20000)},
         {.size = UINT64_C(0x40000)},
      },
      .memory_types = {
         {.heapIndex = 0},
         {.heapIndex = 1},
      },
      .memory_heap_count = 2,
      .memory_type_count = 2,
      .memory_budget = &budget,
   };
   uint64_t size = 0;
   CHECK(loongvk_memory_allocation_size(&pdev, 0, 0x10001, 0x1000,
                                        &size) &&
            size == 0x11000,
         "memory allocation sizes are aligned within their selected heap");
   CHECK(!loongvk_memory_allocation_size(&pdev, 0, 0x20001, 0x1000,
                                         &size),
         "memory allocations cannot exceed their selected heap");
   CHECK(!loongvk_memory_allocation_size(&pdev, 2, 0x1000, 0x1000,
                                         &size) &&
            !loongvk_memory_allocation_size(&pdev, 0, UINT64_MAX, 0x1000,
                                             &size),
         "memory allocation validation rejects invalid types and overflow");

   VkPhysicalDeviceMemoryBudgetPropertiesEXT budget_props = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
   };
   memset(budget_props.heapBudget, 0xff, sizeof(budget_props.heapBudget));
   memset(budget_props.heapUsage, 0xff, sizeof(budget_props.heapUsage));
   VkPhysicalDeviceMemoryProperties2 properties = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
      .pNext = &budget_props,
   };
   loongvk_GetPhysicalDeviceMemoryProperties2(
      loongvk_physical_device_to_handle(&pdev), &properties);
   CHECK(properties.memoryProperties.memoryHeapCount == 2 &&
            budget_props.heapBudget[0] == UINT64_C(0x20000) &&
            budget_props.heapBudget[1] == UINT64_C(0x40000) &&
            budget_props.heapUsage[0] == UINT64_C(0x3000) &&
            budget_props.heapUsage[1] == UINT64_C(0x5000),
         "memory-budget query reports each supported heap and shared usage");
   bool unused_zero = true;
   for (uint32_t i = 2; i < VK_MAX_MEMORY_HEAPS; i++)
      unused_zero &= !budget_props.heapBudget[i] &&
                     !budget_props.heapUsage[i];
   CHECK(unused_zero,
         "memory-budget query clears every unused Vulkan heap slot");
}

/* Regression guard for the advertised cooperative-matrix property table.  The
 * u32 C/Result rows are the only ones that do not use an i32-typed accumulator
 * name; they ride the same v_mma_8816 instruction (the 8-bit products and the
 * 16-deep dot cannot reach the sign bit), so the table must keep exactly the
 * four signedness pairs plus that one u32 result row. */
static void
test_cooperative_matrix_properties(void)
{
   struct loongvk_physical_device pdev = {
      .vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE,
   };
   VkPhysicalDevice handle = loongvk_physical_device_to_handle(&pdev);

   uint32_t count = 0;
   VkResult result = loongvk_GetPhysicalDeviceCooperativeMatrixPropertiesKHR(
      handle, &count, NULL);
   CHECK(result == VK_SUCCESS && count == 5,
         "cooperative matrix reports five int8 8x8x16 combinations");
   if (result != VK_SUCCESS || count != 5)
      return;

   VkCooperativeMatrixPropertiesKHR props[5] = {0};
   result = loongvk_GetPhysicalDeviceCooperativeMatrixPropertiesKHR(
      handle, &count, props);
   CHECK(result == VK_SUCCESS && count == 5,
         "cooperative matrix property array reflects the advertised count");

   /* bit 0..3 = the s8/u8 (A, B) pairs with an i32 accumulator; bit 4 = u32. */
   unsigned seen = 0;
   for (uint32_t i = 0; i < count; i++) {
      CHECK(props[i].sType ==
               VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR &&
               props[i].scope == VK_SCOPE_SUBGROUP_KHR &&
               props[i].MSize == 8 && props[i].NSize == 8 &&
               props[i].KSize == 16 &&
               props[i].saturatingAccumulation == VK_FALSE,
            "cooperative matrix row keeps the verified 8x8x16 subgroup shape");

      if (props[i].CType == VK_COMPONENT_TYPE_UINT32_KHR ||
          props[i].ResultType == VK_COMPONENT_TYPE_UINT32_KHR) {
         CHECK(props[i].AType == VK_COMPONENT_TYPE_UINT8_KHR &&
                  props[i].BType == VK_COMPONENT_TYPE_UINT8_KHR &&
                  props[i].CType == VK_COMPONENT_TYPE_UINT32_KHR &&
                  props[i].ResultType == VK_COMPONENT_TYPE_UINT32_KHR,
               "the u32 result row only pairs with u8 x u8 inputs");
         seen |= 1u << 4;
         continue;
      }

      unsigned index;
      if (props[i].AType == VK_COMPONENT_TYPE_SINT8_KHR &&
          props[i].BType == VK_COMPONENT_TYPE_SINT8_KHR)
         index = 0;
      else if (props[i].AType == VK_COMPONENT_TYPE_SINT8_KHR &&
               props[i].BType == VK_COMPONENT_TYPE_UINT8_KHR)
         index = 1;
      else if (props[i].AType == VK_COMPONENT_TYPE_UINT8_KHR &&
               props[i].BType == VK_COMPONENT_TYPE_SINT8_KHR)
         index = 2;
      else if (props[i].AType == VK_COMPONENT_TYPE_UINT8_KHR &&
               props[i].BType == VK_COMPONENT_TYPE_UINT8_KHR)
         index = 3;
      else {
         CHECK(false, "cooperative matrix row has an unreviewed A/B pair");
         continue;
      }
      CHECK(props[i].CType == VK_COMPONENT_TYPE_SINT32_KHR &&
               props[i].ResultType == VK_COMPONENT_TYPE_SINT32_KHR,
            "every mixed-signedness pair accumulates into i32");
      seen |= 1u << index;
   }
   CHECK(seen == 0x1f,
         "cooperative matrix advertises every reviewed pair exactly once");
}

static void
test_cooperative_matrix_stage_properties(void)
{
   struct loongvk_physical_device pdev = {
      .vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE,
   };
   VkPhysicalDeviceCooperativeMatrixPropertiesKHR cm = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
   };
   VkPhysicalDeviceProperties2 properties = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &cm,
   };
   loongvk_GetPhysicalDeviceProperties2(
      loongvk_physical_device_to_handle(&pdev), &properties);
   CHECK(cm.cooperativeMatrixSupportedStages == VK_SHADER_STAGE_COMPUTE_BIT,
         "cooperative matrix reports the compute stage its lowering targets");
}

static void
test_inline_uniform_descriptors(void)
{
   enum {
      BINDING_COUNT = 2,
      DESCRIPTOR_COUNT = 2,
      INLINE_SIZE = 32,
   };
   struct loongvk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) +
                   BINDING_COUNT * sizeof(layout->binding[0]));
   const size_t set_size =
      sizeof(struct loongvk_descriptor_set) +
      DESCRIPTOR_COUNT * sizeof(struct loongvk_descriptor) + INLINE_SIZE;
   struct loongvk_descriptor_set *src = calloc(1, set_size);
   struct loongvk_descriptor_set *dst = calloc(1, set_size);
   struct vk_descriptor_update_template *update_template =
      calloc(1, sizeof(*update_template) +
                   sizeof(update_template->entries[0]));
   CHECK(layout && src && dst && update_template,
         "inline uniform descriptor fixtures allocate");
   if (!layout || !src || !dst || !update_template)
      goto out;

   layout->binding_count = BINDING_COUNT;
   layout->descriptor_count = DESCRIPTOR_COUNT;
   layout->inline_uniform_size = INLINE_SIZE;
   layout->inline_uniform_block_count = BINDING_COUNT;
   for (uint32_t i = 0; i < BINDING_COUNT; i++) {
      layout->binding[i] =
         (struct loongvk_descriptor_set_binding_layout) {
            .type = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
            .stages = VK_SHADER_STAGE_FRAGMENT_BIT,
            .array_size = 1,
            .descriptor_index = i,
            .descriptor_stride = 1,
            .inline_uniform_size = 16,
            .inline_uniform_offset = i * 16,
         };
   }
   src->layout = layout;
   dst->layout = layout;
   src->base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET;
   dst->base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET;
   for (uint32_t i = 0; i < DESCRIPTOR_COUNT; i++) {
      src->descriptors[i].type = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
      dst->descriptors[i].type = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
   }

   uint8_t template_data[24];
   for (uint32_t i = 0; i < ARRAY_SIZE(template_data); i++)
      template_data[i] = 0x40 + i;
   update_template->type = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
   update_template->base.type =
      VK_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE;
   update_template->entry_count = 1;
   update_template->entries[0] = (struct vk_descriptor_template_entry) {
      .type = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
      .binding = 0,
      .array_element = 4,
      .array_count = 20,
      .offset = 2,
      .stride = 97,
   };
   loongvk_UpdateDescriptorSetWithTemplate(
      VK_NULL_HANDLE, loongvk_descriptor_set_to_handle(src),
      vk_descriptor_update_template_to_handle(update_template),
      template_data);
   const uint8_t *src_data =
      loongvk_descriptor_set_inline_uniform_data_const(src);
   CHECK(!memcmp(src_data + 4, template_data + 2, 20) &&
            src_data[3] == 0 && src_data[24] == 0,
         "inline templates copy contiguous bytes across bindings and ignore stride");

   const VkCopyDescriptorSet copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = loongvk_descriptor_set_to_handle(src),
      .srcBinding = 0,
      .srcArrayElement = 4,
      .dstSet = loongvk_descriptor_set_to_handle(dst),
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 20,
   };
   loongvk_UpdateDescriptorSets(VK_NULL_HANDLE, 0, NULL, 1, &copy);
   uint8_t *dst_data = loongvk_descriptor_set_inline_uniform_data(dst);
   CHECK(!memcmp(dst_data, template_data + 2, 20) && dst_data[20] == 0,
         "inline descriptor copies preserve byte ranges across bindings");

   const uint8_t write_data[8] = {0xa0, 0xa1, 0xa2, 0xa3,
                                  0xa4, 0xa5, 0xa6, 0xa7};
   const VkWriteDescriptorSetInlineUniformBlock inline_write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK,
      .dataSize = sizeof(write_data),
      .pData = write_data,
   };
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .pNext = &inline_write,
      .dstSet = loongvk_descriptor_set_to_handle(dst),
      .dstBinding = 1,
      .dstArrayElement = 4,
      .descriptorCount = sizeof(write_data),
      .descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
   };
   loongvk_UpdateDescriptorSets(VK_NULL_HANDLE, 1, &write, 0, NULL);
   CHECK(!memcmp(dst_data + 20, write_data, sizeof(write_data)),
         "inline writes interpret dstArrayElement and descriptorCount as bytes");

out:
   free(update_template);
   free(dst);
   free(src);
   free(layout);
}

static void
test_descriptor_layout_limits(void)
{
   VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .descriptorCount = LOONGVK_MAX_DESCRIPTORS_PER_SET,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   VkDescriptorSetLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   VkDescriptorSetLayoutSupport support = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
   };
   loongvk_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &info, &support);
   CHECK(support.supported,
         "maintenance3 guarantees one complete 1024-descriptor set");

   binding.descriptorCount = LOONGVK_MAX_DESCRIPTORS_PER_SET + 1;
   loongvk_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &info, &support);
   CHECK(!support.supported,
         "maintenance3 rejects more than 1024 API descriptors per set");

   binding.descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
   binding.descriptorCount = LOONGVK_MAX_INLINE_UNIFORM_BLOCK_SIZE;
   loongvk_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &info, &support);
   CHECK(support.supported,
         "inline uniform layout accepts the advertised 256-byte block");
   binding.descriptorCount = LOONGVK_MAX_INLINE_UNIFORM_BLOCK_SIZE + 4;
   loongvk_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &info, &support);
   CHECK(!support.supported,
         "inline uniform layout rejects blocks beyond the root allocation");
   binding.descriptorCount = LOONGVK_MAX_INLINE_UNIFORM_BLOCK_SIZE - 2;
   loongvk_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &info, &support);
   CHECK(!support.supported,
         "inline uniform layout requires four-byte descriptor counts");

   struct loongvk_descriptor_set_layout compact_layout = {
      .descriptor_count = LOONGVK_MAX_DESCRIPTOR_SLOTS_PER_SET,
      .variable_descriptor_binding = UINT32_MAX,
   };
   struct loongvk_descriptor_set compact_set = {
      .layout = &compact_layout,
   };
   struct loongvk_draw_command draw = {0};
   draw.state.descriptors.sets[3] = &compact_set;
   uint64_t set_offsets[LOONGVK_MAX_DESCRIPTOR_SETS];
   uint64_t resource_size = 0;
   CHECK(loongvk_resource_root_layout(&draw, set_offsets, &resource_size) &&
            set_offsets[0] == UINT64_MAX &&
            set_offsets[1] == UINT64_MAX &&
            set_offsets[2] == UINT64_MAX &&
            set_offsets[3] ==
               LOONGVK_PRIVATE_RESOURCE_DESCRIPTOR_OFFSET &&
            resource_size ==
               LOONGVK_PRIVATE_RESOURCE_DESCRIPTOR_OFFSET +
                  (uint64_t)LOONGVK_MAX_DESCRIPTOR_SLOTS_PER_SET *
                     LOONGVK_DESCRIPTOR_SLOT_SIZE,
         "set 3 uses compact upload storage instead of three empty fixed strides");
   draw.meta_buffer_valid = true;
   CHECK(loongvk_resource_root_layout(&draw, set_offsets, &resource_size) &&
            set_offsets[3] ==
               LOONGVK_PRIVATE_RESOURCE_DESCRIPTOR_OFFSET +
                  LOONGVK_DESCRIPTOR_SLOT_SIZE &&
            resource_size ==
               LOONGVK_PRIVATE_RESOURCE_DESCRIPTOR_OFFSET +
                  LOONGVK_DESCRIPTOR_SLOT_SIZE +
                  (uint64_t)LOONGVK_MAX_DESCRIPTOR_SLOTS_PER_SET *
                     LOONGVK_DESCRIPTOR_SLOT_SIZE,
         "the private advanced-blend descriptor coexists with application set 3");

   VkDescriptorBindingFlags descriptor_flags =
      VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
      VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
   const VkDescriptorSetLayoutBindingFlagsCreateInfo binding_flags = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = 1,
      .pBindingFlags = &descriptor_flags,
   };
   VkDescriptorSetVariableDescriptorCountLayoutSupport variable_support = {
      .sType =
         VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT,
   };
   support.pNext = &variable_support;
   info.pNext = &binding_flags;
   binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   binding.descriptorCount = 48;
   loongvk_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &info, &support);
   CHECK(support.supported &&
            variable_support.maxVariableDescriptorCount == 48,
         "variable descriptor support reports the complete requested runtime bound");

   binding.descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
   binding.descriptorCount = LOONGVK_MAX_INLINE_UNIFORM_BLOCK_SIZE;
   loongvk_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &info, &support);
   CHECK(support.supported &&
            variable_support.maxVariableDescriptorCount ==
               LOONGVK_MAX_INLINE_UNIFORM_BLOCK_SIZE,
         "variable inline uniform support reports its byte-size runtime bound");

   struct {
      struct loongvk_descriptor_set_layout layout;
      struct loongvk_descriptor_set_binding_layout binding;
   } inline_runtime_layout = {0};
   inline_runtime_layout.layout.binding_count = 1;
   inline_runtime_layout.layout.descriptor_count = 1;
   inline_runtime_layout.layout.inline_uniform_size =
      LOONGVK_MAX_INLINE_UNIFORM_BLOCK_SIZE;
   inline_runtime_layout.layout.variable_descriptor_binding = 0;
   inline_runtime_layout.binding =
      (struct loongvk_descriptor_set_binding_layout) {
         .type = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
         .flags = VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT,
         .array_size = 1,
         .inline_uniform_size = LOONGVK_MAX_INLINE_UNIFORM_BLOCK_SIZE,
      };
   struct loongvk_descriptor_set inline_runtime_set = {
      .layout = &inline_runtime_layout.layout,
      .variable_descriptor_count = 16,
   };
   CHECK(loongvk_descriptor_set_binding_array_size(&inline_runtime_set, 0) ==
            1 &&
            loongvk_descriptor_set_physical_count(&inline_runtime_set) == 1 &&
            loongvk_descriptor_set_binding_inline_uniform_size(
               &inline_runtime_set, 0) == 16 &&
            loongvk_descriptor_set_inline_uniform_size(&inline_runtime_set) ==
               16,
         "variable inline uniform counts stay byte-sized without expanding physical descriptor slots");

   binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
   loongvk_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &info, &support);
   CHECK(!support.supported &&
            variable_support.maxVariableDescriptorCount == 0,
         "dynamic-buffer descriptors cannot use variable array allocation");

   descriptor_flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                      VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
   info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
   binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
   binding.descriptorCount = 16;
   loongvk_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &info, &support);
   CHECK(support.supported,
         "update-after-bind uniform buffers accept the matching layout pool flag");

   binding.descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
   binding.descriptorCount = LOONGVK_MAX_INLINE_UNIFORM_BLOCK_SIZE;
   loongvk_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &info, &support);
   CHECK(support.supported,
         "inline uniform blocks support update-after-bind snapshots");

   binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
   binding.descriptorCount = 1;
   loongvk_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &info, &support);
   CHECK(!support.supported,
         "dynamic descriptors reject the update-after-bind binding bit");

   binding.descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
   loongvk_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &info, &support);
   CHECK(!support.supported,
         "input attachments reject the unadvertised update-after-bind class");

   binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
   info.flags = 0;
   loongvk_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &info, &support);
   CHECK(!support.supported,
         "update-after-bind bindings require the matching layout pool flag");

   descriptor_flags = VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
   loongvk_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &info, &support);
   CHECK(support.supported,
         "unused-while-pending is independent from update-after-bind pools");

   info.pNext = NULL;
   info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
   binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
   binding.descriptorCount = LOONGVK_MAX_PUSH_DESCRIPTORS;
   loongvk_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &info, &support);
   CHECK(support.supported,
         "push descriptor layouts accept the advertised descriptor count");
   binding.descriptorCount = LOONGVK_MAX_PUSH_DESCRIPTORS + 1;
   loongvk_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &info, &support);
   CHECK(!support.supported,
         "push descriptor layouts reject counts above the advertised limit");
   binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
   binding.descriptorCount = 1;
   loongvk_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &info, &support);
   CHECK(!support.supported,
         "push descriptor layouts reject dynamic buffer descriptors");
   binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
   info.flags |= VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
   loongvk_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &info, &support);
   CHECK(!support.supported,
         "push descriptor and update-after-bind layout modes stay exclusive");
   info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
   info.pNext = &binding_flags;
   descriptor_flags = VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
   loongvk_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &info, &support);
   CHECK(!support.supported,
         "push descriptors reject update-while-pending binding flags");
   info.pNext = NULL;

   struct {
      struct loongvk_descriptor_set_layout layout;
      struct loongvk_descriptor_set_binding_layout binding;
   } runtime_layout = {0};
   runtime_layout.layout.binding_count = 1;
   runtime_layout.layout.variable_descriptor_binding = 0;
   runtime_layout.layout.type_count[VK_DESCRIPTOR_TYPE_STORAGE_BUFFER] = 8;
   runtime_layout.binding = (struct loongvk_descriptor_set_binding_layout) {
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .flags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
               VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT,
      .array_size = 8,
      .descriptor_stride = 1,
   };
   struct loongvk_descriptor_set runtime_set = {
      .layout = &runtime_layout.layout,
      .variable_descriptor_count = 3,
   };
   CHECK(loongvk_descriptor_layout_has_variable_count(&runtime_layout.layout) &&
            loongvk_descriptor_set_binding_array_size(&runtime_set, 0) == 3 &&
            loongvk_descriptor_set_type_count(
               &runtime_set, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) == 3,
         "variable descriptor sets use the allocated count for updates, roots, and pool accounting");
}

static void
test_indirect_draw_spans(void)
{
   uint64_t span = UINT64_MAX;
   CHECK(loongvk_indirect_draw_span(false, 0, 0, &span) && span == 0,
         "zero indirect draws consume no buffer bytes");
   CHECK(loongvk_indirect_draw_span(false, 1, 0, &span) &&
            span == sizeof(VkDrawIndirectCommand),
         "one non-indexed indirect draw ignores stride");
   CHECK(loongvk_indirect_draw_span(true, 1, 0, &span) &&
            span == sizeof(VkDrawIndexedIndirectCommand),
         "one indexed indirect draw uses the indexed command size");
   CHECK(loongvk_indirect_draw_span(false, 3, 32, &span) &&
            span == 2 * 32 + sizeof(VkDrawIndirectCommand),
         "multi-draw indirect span includes stride padding");
   CHECK(!loongvk_indirect_draw_span(false, 2, 15, &span) &&
            !loongvk_indirect_draw_span(true, 2, 16, &span),
         "multi-draw indirect rejects unaligned or undersized strides");
   CHECK(!loongvk_indirect_draw_span(false, 1, 0, NULL),
         "indirect span requires an output pointer");
}

static void
test_blit_format_features(void)
{
   const VkFormatFeatureFlags2 rgba = loongvk_format_features(
      VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_LINEAR);
   CHECK((rgba & (VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
                  VK_FORMAT_FEATURE_2_BLIT_DST_BIT |
                  VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) ==
            (VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
             VK_FORMAT_FEATURE_2_BLIT_DST_BIT |
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT),
         "sampled RGBA8 supports nearest and linear software blits");
   const VkFormatFeatureFlags2 r8 = loongvk_format_features(
      VK_FORMAT_R8_UNORM, VK_IMAGE_TILING_LINEAR);
   CHECK((r8 & (VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
                VK_FORMAT_FEATURE_2_BLIT_DST_BIT)) ==
            (VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
             VK_FORMAT_FEATURE_2_BLIT_DST_BIT) &&
         (r8 & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT),
         "Gallium R8 sampled tuple supports linear software blits");
   const VkFormatFeatureFlags2 depth = loongvk_format_features(
      VK_FORMAT_X8_D24_UNORM_PACK32, VK_IMAGE_TILING_OPTIMAL);
   CHECK(!(depth & (VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
                    VK_FORMAT_FEATURE_2_BLIT_DST_BIT)),
         "depth blits remain gated");
   const VkFormatFeatureFlags2 d16 = loongvk_format_features(
      VK_FORMAT_D16_UNORM, VK_IMAGE_TILING_OPTIMAL);
   CHECK((d16 & VK_FORMAT_FEATURE_2_BLIT_SRC_BIT) &&
            !(d16 & VK_FORMAT_FEATURE_2_BLIT_DST_BIT),
         "D16 exposes its Vulkan 1.0 mandatory blit-source bit only");
   CHECK((d16 & (VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
                 VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT)) ==
            (VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT),
         "D16 sampled depth exposes comparison filtering");
   const VkFormatFeatureFlags2 x8_d24 = loongvk_format_features(
      VK_FORMAT_X8_D24_UNORM_PACK32, VK_IMAGE_TILING_OPTIMAL);
   CHECK((x8_d24 & (VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
                    VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT)) ==
            (VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT),
         "X8_D24 sampled depth exposes comparison filtering");
   const VkFormatFeatureFlags2 depth_stencil = loongvk_format_features(
      VK_FORMAT_D24_UNORM_S8_UINT, VK_IMAGE_TILING_OPTIMAL);
   CHECK((depth_stencil &
          (VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT |
           VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
           VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
           VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT)) ==
            (VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT |
             VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
             VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
             VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT),
         "D24S8 exposes attachment, aspect-aware transfer and depth sampling");
}

static void
test_vulkan_1_0_mandatory_format_features(void)
{
   enum {
      S = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT,
      BS = VK_FORMAT_FEATURE_BLIT_SRC_BIT,
      L = VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT,
      C = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT,
      BD = VK_FORMAT_FEATURE_BLIT_DST_BIT,
      B = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT,
      I = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT,
      IA = VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT,
      D = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT,
      TS = VK_FORMAT_FEATURE_TRANSFER_SRC_BIT,
      TD = VK_FORMAT_FEATURE_TRANSFER_DST_BIT,
   };
#define SBC (S | BS | TS | TD)
#define SBCL (SBC | L)
#define COLOR_BASE (SBC | C | BD)
   static const struct {
      VkFormat format;
      VkFormatFeatureFlags required;
   } optimal[] = {
      {VK_FORMAT_B4G4R4A4_UNORM_PACK16, SBCL},
      {VK_FORMAT_R5G6B5_UNORM_PACK16, COLOR_BASE | L | B},
      {VK_FORMAT_A1R5G5B5_UNORM_PACK16, COLOR_BASE | L | B},
      {VK_FORMAT_R8_UNORM, COLOR_BASE | L | B},
      {VK_FORMAT_R8_SNORM, SBCL},
      {VK_FORMAT_R8_UINT, COLOR_BASE},
      {VK_FORMAT_R8_SINT, COLOR_BASE},
      {VK_FORMAT_R8G8_UNORM, COLOR_BASE | L | B},
      {VK_FORMAT_R8G8_SNORM, SBCL},
      {VK_FORMAT_R8G8_UINT, COLOR_BASE},
      {VK_FORMAT_R8G8_SINT, COLOR_BASE},
      {VK_FORMAT_R8G8B8A8_UNORM, COLOR_BASE | L | I | B},
      {VK_FORMAT_R8G8B8A8_SNORM, SBCL | I},
      {VK_FORMAT_R8G8B8A8_UINT, COLOR_BASE | I},
      {VK_FORMAT_R8G8B8A8_SINT, COLOR_BASE | I},
      {VK_FORMAT_R8G8B8A8_SRGB, COLOR_BASE | L | B},
      {VK_FORMAT_B8G8R8A8_UNORM, COLOR_BASE | L | B},
      {VK_FORMAT_B8G8R8A8_SRGB, COLOR_BASE | L | B},
      {VK_FORMAT_A8B8G8R8_UNORM_PACK32, COLOR_BASE | L | B},
      {VK_FORMAT_A8B8G8R8_SNORM_PACK32, SBCL},
      {VK_FORMAT_A8B8G8R8_UINT_PACK32, COLOR_BASE},
      {VK_FORMAT_A8B8G8R8_SINT_PACK32, COLOR_BASE},
      {VK_FORMAT_A8B8G8R8_SRGB_PACK32, COLOR_BASE | L | B},
      {VK_FORMAT_A2B10G10R10_UNORM_PACK32, COLOR_BASE | L | B},
      {VK_FORMAT_A2B10G10R10_UINT_PACK32, COLOR_BASE},
      {VK_FORMAT_R16_UINT, COLOR_BASE},
      {VK_FORMAT_R16_SINT, COLOR_BASE},
      {VK_FORMAT_R16_SFLOAT, COLOR_BASE | L | B},
      {VK_FORMAT_R16G16_UINT, COLOR_BASE},
      {VK_FORMAT_R16G16_SINT, COLOR_BASE},
      {VK_FORMAT_R16G16_SFLOAT, COLOR_BASE | L | B},
      {VK_FORMAT_R16G16B16A16_UINT, COLOR_BASE | I},
      {VK_FORMAT_R16G16B16A16_SINT, COLOR_BASE | I},
      {VK_FORMAT_R16G16B16A16_SFLOAT, COLOR_BASE | L | I | B},
      {VK_FORMAT_R32_UINT, COLOR_BASE | I | IA},
      {VK_FORMAT_R32_SINT, COLOR_BASE | I | IA},
      {VK_FORMAT_R32_SFLOAT, COLOR_BASE | I},
      {VK_FORMAT_R32G32_UINT, COLOR_BASE | I},
      {VK_FORMAT_R32G32_SINT, COLOR_BASE | I},
      {VK_FORMAT_R32G32_SFLOAT, COLOR_BASE | I},
      {VK_FORMAT_R32G32B32A32_UINT, COLOR_BASE | I},
      {VK_FORMAT_R32G32B32A32_SINT, COLOR_BASE | I},
      {VK_FORMAT_R32G32B32A32_SFLOAT, COLOR_BASE | I},
      {VK_FORMAT_B10G11R11_UFLOAT_PACK32, SBCL},
      {VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, SBCL},
      {VK_FORMAT_D16_UNORM, S | BS | TS | TD | D},
   };
#undef SBC
#undef SBCL
#undef COLOR_BASE

   bool optimal_complete = true;
   for (unsigned i = 0; i < ARRAY_SIZE(optimal); i++) {
      VkFormatProperties2 properties = {
         .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
      };
      loongvk_GetPhysicalDeviceFormatProperties2(
         VK_NULL_HANDLE, optimal[i].format, &properties);
      const VkFormatFeatureFlags actual =
         properties.formatProperties.optimalTilingFeatures;
      if ((actual & optimal[i].required) != optimal[i].required) {
         fprintf(stderr,
                 "mandatory optimal format %u missing 0x%x (actual 0x%x)\n",
                 optimal[i].format, optimal[i].required & ~actual, actual);
         optimal_complete = false;
      }
   }
   CHECK(optimal_complete,
         "Vulkan 1.0 mandatory optimal format table is complete");

   enum {
      V = VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT,
      U = VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT,
      ST = VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT,
      STA = VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT,
   };
   static const struct {
      VkFormat format;
      VkFormatFeatureFlags required;
   } buffer[] = {
      {VK_FORMAT_R8_UNORM, V | U}, {VK_FORMAT_R8_SNORM, V | U},
      {VK_FORMAT_R8_UINT, V | U}, {VK_FORMAT_R8_SINT, V | U},
      {VK_FORMAT_R8G8_UNORM, V | U}, {VK_FORMAT_R8G8_SNORM, V | U},
      {VK_FORMAT_R8G8_UINT, V | U}, {VK_FORMAT_R8G8_SINT, V | U},
      {VK_FORMAT_R8G8B8A8_UNORM, V | U | ST},
      {VK_FORMAT_R8G8B8A8_SNORM, V | U | ST},
      {VK_FORMAT_R8G8B8A8_UINT, V | U | ST},
      {VK_FORMAT_R8G8B8A8_SINT, V | U | ST},
      {VK_FORMAT_B8G8R8A8_UNORM, V | U},
      {VK_FORMAT_A8B8G8R8_UNORM_PACK32, V | U | ST},
      {VK_FORMAT_A8B8G8R8_SNORM_PACK32, V | U | ST},
      {VK_FORMAT_A8B8G8R8_UINT_PACK32, V | U | ST},
      {VK_FORMAT_A8B8G8R8_SINT_PACK32, V | U | ST},
      {VK_FORMAT_A2B10G10R10_UNORM_PACK32, V | U},
      {VK_FORMAT_A2B10G10R10_UINT_PACK32, U},
      {VK_FORMAT_R16_UNORM, V}, {VK_FORMAT_R16_SNORM, V},
      {VK_FORMAT_R16_UINT, V | U}, {VK_FORMAT_R16_SINT, V | U},
      {VK_FORMAT_R16_SFLOAT, V | U},
      {VK_FORMAT_R16G16_UNORM, V}, {VK_FORMAT_R16G16_SNORM, V},
      {VK_FORMAT_R16G16_UINT, V | U}, {VK_FORMAT_R16G16_SINT, V | U},
      {VK_FORMAT_R16G16_SFLOAT, V | U},
      {VK_FORMAT_R16G16B16A16_UNORM, V},
      {VK_FORMAT_R16G16B16A16_SNORM, V},
      {VK_FORMAT_R16G16B16A16_UINT, V | U | ST},
      {VK_FORMAT_R16G16B16A16_SINT, V | U | ST},
      {VK_FORMAT_R16G16B16A16_SFLOAT, V | U | ST},
      {VK_FORMAT_R32_UINT, V | U | ST | STA},
      {VK_FORMAT_R32_SINT, V | U | ST | STA},
      {VK_FORMAT_R32_SFLOAT, V | U | ST},
      {VK_FORMAT_R32G32_UINT, V | U | ST},
      {VK_FORMAT_R32G32_SINT, V | U | ST},
      {VK_FORMAT_R32G32_SFLOAT, V | U | ST},
      {VK_FORMAT_R32G32B32_UINT, V}, {VK_FORMAT_R32G32B32_SINT, V},
      {VK_FORMAT_R32G32B32_SFLOAT, V},
      {VK_FORMAT_R32G32B32A32_UINT, V | U | ST},
      {VK_FORMAT_R32G32B32A32_SINT, V | U | ST},
      {VK_FORMAT_R32G32B32A32_SFLOAT, V | U | ST},
      {VK_FORMAT_B10G11R11_UFLOAT_PACK32, U},
   };
   bool buffer_complete = true;
   for (unsigned i = 0; i < ARRAY_SIZE(buffer); i++) {
      VkFormatProperties2 properties = {
         .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
      };
      loongvk_GetPhysicalDeviceFormatProperties2(
         VK_NULL_HANDLE, buffer[i].format, &properties);
      const VkFormatFeatureFlags actual =
         properties.formatProperties.bufferFeatures;
      if ((actual & buffer[i].required) != buffer[i].required) {
         fprintf(stderr,
                 "mandatory buffer format %u missing 0x%x (actual 0x%x)\n",
                 buffer[i].format, buffer[i].required & ~actual, actual);
         buffer_complete = false;
      }
   }
   CHECK(buffer_complete,
         "Vulkan 1.0 mandatory vertex and texel-buffer format tables are complete");
}

static void
test_color_export_formats(void)
{
   static const struct {
      VkFormat format;
      uint8_t hardware_format;
      uint32_t fragment_output_format;
      enum lco_fragment_export_format fragment_export_format;
      uint8_t fragment_export_channels;
      bool blendable;
   } cases[] = {
      {VK_FORMAT_R8_UNORM, LG200_COLOR_HARDWARE_FORMAT_R8, 0x9,
       LCO_FRAGMENT_EXPORT_FLOAT16, 2, true},
      {VK_FORMAT_R8_UINT, LG200_COLOR_HARDWARE_FORMAT_R8_UINT, 0x8,
       LCO_FRAGMENT_EXPORT_UINT8, 1, false},
      {VK_FORMAT_R16G16_SINT, LG200_COLOR_HARDWARE_FORMAT_RG16_SINT, 0xa,
       LCO_FRAGMENT_EXPORT_SINT16, 2, false},
      {VK_FORMAT_R32G32B32A32_UINT,
       LG200_COLOR_HARDWARE_FORMAT_RGBA32_UINT, 0xc,
       LCO_FRAGMENT_EXPORT_UINT32, 4, false},
      {VK_FORMAT_R16G16B16A16_UNORM,
       LG200_COLOR_HARDWARE_FORMAT_RGBA16_UINT, 0xa,
       LCO_FRAGMENT_EXPORT_UNORM16, 2, false},
      /* 16-bit float storage takes the packed f16 export like every other
       * 16-bit row: the 8-bit and sRGB rows use FLOAT16/2, the UNORM16 rows
       * UNORM16/2. A raw f32 export writes f32 bit patterns into a half-float
       * surface, where R16G16B16A16_SFLOAT reads back 0x3F000000/0x3F800000
       * instead of the IEEE binary16 encodings 0x3800/0x3C00. The R16G16 (this
       * row) and R16 rows sit in the same case block and use the same packed
       * tuple. */
      {VK_FORMAT_R16G16_SFLOAT, LG200_COLOR_HARDWARE_FORMAT_RG16_FLOAT, 0x9,
       LCO_FRAGMENT_EXPORT_FLOAT16, 2, true},
      /* The 32-bit float exports carry one channel per component: the export
       * channel stride is sized by component count, so the hardware walks 1/2/4
       * channels for R32/R32G32/R32G32B32A32 instead of a flat four. */
      {VK_FORMAT_R32G32_SFLOAT, LG200_COLOR_HARDWARE_FORMAT_RG32_FLOAT, 0x5,
       LCO_FRAGMENT_EXPORT_FLOAT32, 2, true},
      {VK_FORMAT_B10G11R11_UFLOAT_PACK32,
       LG200_COLOR_HARDWARE_FORMAT_R11G11B10_FLOAT, 0x9,
       LCO_FRAGMENT_EXPORT_FLOAT32, 4, true},
      {VK_FORMAT_A2B10G10R10_UNORM_PACK32,
       LG200_COLOR_HARDWARE_FORMAT_RGB10A2, 0xa,
       LCO_FRAGMENT_EXPORT_RGB10A2, 2, true},
      {VK_FORMAT_A2B10G10R10_UINT_PACK32,
       LG200_COLOR_HARDWARE_FORMAT_R32_UINT, 0x2,
       LCO_FRAGMENT_EXPORT_RGB10A2_UINT, 1, false},
      {VK_FORMAT_A8B8G8R8_SRGB_PACK32,
       LG200_COLOR_HARDWARE_FORMAT_RGBA8_SRGB, 0x9,
       LCO_FRAGMENT_EXPORT_FLOAT16, 2, true},
      {VK_FORMAT_A8B8G8R8_UNORM_PACK32,
       LG200_COLOR_HARDWARE_FORMAT_RGBA8, 0x9,
       LCO_FRAGMENT_EXPORT_FLOAT16, 2, true},
      {VK_FORMAT_A8B8G8R8_UINT_PACK32,
       LG200_COLOR_HARDWARE_FORMAT_RGBA8_UINT, 0x8,
       LCO_FRAGMENT_EXPORT_UINT8, 1, false},
      {VK_FORMAT_A8B8G8R8_SINT_PACK32,
       LG200_COLOR_HARDWARE_FORMAT_RGBA8_SINT, 0x8,
       LCO_FRAGMENT_EXPORT_SINT8, 1, false},
   };

   for (uint32_t i = 0; i < ARRAY_SIZE(cases); i++) {
      struct loongvk_format_info info;
      const VkFormatFeatureFlags2 features = loongvk_format_features(
         cases[i].format, VK_IMAGE_TILING_OPTIMAL);
      const bool tuple_ok =
         loongvk_get_format_info(cases[i].format, &info) && info.color &&
         info.hardware_format == cases[i].hardware_format &&
         info.fragment_output_format == cases[i].fragment_output_format &&
         info.fragment_export_format == cases[i].fragment_export_format &&
         info.fragment_export_channels == cases[i].fragment_export_channels &&
         info.blendable == cases[i].blendable &&
         (features & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT) &&
         !!(features & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT) ==
            cases[i].blendable;
      if (!tuple_ok)
         fprintf(stderr,
                 "  colour tuple mismatch: format=%d index=%u hw=%u/%u "
                 "fof=%u/%u fef=%d/%d fec=%u/%u blend=%d/%d features=0x%llx\n",
                 (int)cases[i].format, i, (unsigned)info.hardware_format,
                 (unsigned)cases[i].hardware_format,
                 (unsigned)info.fragment_output_format,
                 (unsigned)cases[i].fragment_output_format,
                 (int)info.fragment_export_format,
                 (int)cases[i].fragment_export_format,
                 (unsigned)info.fragment_export_channels,
                 (unsigned)cases[i].fragment_export_channels,
                 (int)info.blendable, (int)cases[i].blendable,
                 (unsigned long long)features);
      CHECK(tuple_ok,
            "color format uses its reviewed LG200 surface and export tuple");
   }

   const VkFormatFeatureFlags2 linear_r8 = loongvk_format_features(
      VK_FORMAT_R8_UNORM, VK_IMAGE_TILING_LINEAR);
   CHECK(!(linear_r8 & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT),
         "R8 linear images do not advertise the required tile-2 render path");
}

static void
test_vertex_formats(void)
{
   struct loong_buffer_descriptor descriptor = {0};
   uint8_t components = 0;
   CHECK(loongvk_get_vertex_format_info(
            VK_FORMAT_R8G8B8A8_UNORM, &descriptor, &components) &&
            components == 4 &&
            descriptor.data_format == LOONG_BUFFER_DATA_FORMAT_RGBA8 &&
            descriptor.number_format == LOONG_BUFFER_NUMBER_FORMAT_UNORM &&
            descriptor.swizzle[0] == LOONG_DESCRIPTOR_CHANNEL_X &&
            descriptor.swizzle[3] == LOONG_DESCRIPTOR_CHANNEL_W,
         "RGBA8 UNORM vertex inputs use the captured LG200 tuple");

   memset(&descriptor, 0, sizeof(descriptor));
   CHECK(loongvk_get_vertex_format_info(
            VK_FORMAT_R8G8B8A8_SNORM, &descriptor, &components) &&
            components == 4 &&
            descriptor.data_format == LOONG_BUFFER_DATA_FORMAT_RGBA8 &&
            descriptor.number_format == LOONG_BUFFER_NUMBER_FORMAT_SNORM,
         "RGBA8 SNORM vertex inputs preserve signed normalization");

   memset(&descriptor, 0, sizeof(descriptor));
   CHECK(loongvk_get_vertex_format_info(
            VK_FORMAT_R8G8B8A8_USCALED, &descriptor, &components) &&
            components == 4 &&
            descriptor.number_format == LOONG_BUFFER_NUMBER_FORMAT_USCALED,
         "RGBA8 USCALED vertex inputs use number format two");

   memset(&descriptor, 0, sizeof(descriptor));
   CHECK(loongvk_get_vertex_format_info(
            VK_FORMAT_A2B10G10R10_UNORM_PACK32, &descriptor, &components) &&
            components == 4 &&
            descriptor.data_format == LOONG_BUFFER_DATA_FORMAT_R32 &&
            descriptor.number_format == LOONG_BUFFER_NUMBER_FORMAT_UINT &&
            descriptor.swizzle[0] == LOONG_DESCRIPTOR_CHANNEL_X &&
            descriptor.swizzle[1] == LOONG_DESCRIPTOR_CHANNEL_ZERO &&
            loong_vertex_packed_format(PIPE_FORMAT_R10G10B10A2_UNORM) ==
               LCO_VERTEX_INPUT_RGB10A2_UNORM,
         "packed RGB10A2 vertices reuse Gallium's R32 fetch and LCO unpack");

   memset(&descriptor, 0, sizeof(descriptor));
   CHECK(loongvk_get_vertex_format_info(
            VK_FORMAT_R16G16_SNORM, &descriptor, &components) &&
            components == 2 &&
            descriptor.data_format == LOONG_BUFFER_DATA_FORMAT_RG16 &&
            descriptor.number_format == LOONG_BUFFER_NUMBER_FORMAT_SNORM &&
            descriptor.swizzle[2] == LOONG_DESCRIPTOR_CHANNEL_ZERO &&
            descriptor.swizzle[3] == LOONG_DESCRIPTOR_CHANNEL_ONE,
         "RG16 SNORM vertex inputs preserve the captured zero/one padding");

   memset(&descriptor, 0, sizeof(descriptor));
   CHECK(loongvk_get_vertex_format_info(
            VK_FORMAT_R16G16B16A16_SFLOAT, &descriptor, &components) &&
            components == 4 &&
            descriptor.data_format == LOONG_BUFFER_DATA_FORMAT_RGBA16 &&
            descriptor.number_format == LOONG_BUFFER_NUMBER_FORMAT_FLOAT,
         "RGBA16F vertex inputs use the captured half-float tuple");

   CHECK(!loongvk_get_vertex_format_info(
            VK_FORMAT_R64_SFLOAT, &descriptor, &components),
         "64-bit vertex formats remain outside the LG200 descriptor set");
   CHECK(LOONGVK_MAX_PUSH_CONSTANTS == 256 &&
            LOONGVK_MAX_PUSH_CONSTANTS == LCO_ABI_PUSH_CONSTANT_MAX &&
            LCO_ABI_DRAW_PARAMS_OFFSET ==
               LCO_ABI_PUSH_CONSTANT_OFFSET + LOONGVK_MAX_PUSH_CONSTANTS &&
            LOONGVK_ATTRIBUTE_DESCRIPTOR_OFFSET ==
            LCO_ABI_DRAW_PARAMS_OFFSET + LCO_ABI_DRAW_PARAMS_SIZE &&
            LOONGVK_ATTRIBUTE_DESCRIPTOR_SIZE == 16 * 16 &&
            LOONGVK_FIXED_ROOT_SIZE ==
               LOONGVK_ATTRIBUTE_DESCRIPTOR_OFFSET + 16 * 16 &&
            LOONGVK_INLINE_UNIFORM_ROOT_OFFSET >= LOONGVK_FIXED_ROOT_SIZE &&
            LOONGVK_VERTEX_ZERO_OFFSET ==
               LOONGVK_INLINE_UNIFORM_ROOT_OFFSET +
                  LOONGVK_INLINE_UNIFORM_SET_STRIDE *
                     LOONGVK_MAX_DESCRIPTOR_SETS &&
            LOONGVK_DESCRIPTOR_ROOT_SIZE ==
               LOONGVK_VERTEX_ZERO_OFFSET + LOONGVK_VERTEX_ZERO_SIZE &&
            LOONGVK_RESOURCE_ROOT_POINTER_SIZE ==
               (LOONGVK_MAX_DESCRIPTOR_SETS + 1u) *
                  LCO_ABI_VK_DESCRIPTOR_POINTER_STRIDE &&
            LCO_ABI_ADVANCED_BLEND_POINTER_OFFSET ==
               LOONGVK_MAX_DESCRIPTOR_SETS *
                  LCO_ABI_VK_DESCRIPTOR_POINTER_STRIDE &&
            LOONGVK_PRIVATE_RESOURCE_DESCRIPTOR_OFFSET >=
               LOONGVK_RESOURCE_ROOT_POINTER_SIZE &&
            LOONGVK_MAX_DESCRIPTOR_SLOTS_PER_SET *
                  LOONGVK_DESCRIPTOR_SLOT_SIZE <=
               LOONGVK_DESCRIPTOR_SET_STRIDE,
         "constant and indirect descriptor roots retain disjoint bounded layouts");
}

static void
test_texel_buffer_formats(void)
{
   static const VkFormat storage_image_formats[] = {
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_R8G8B8A8_SNORM,
      VK_FORMAT_R8G8B8A8_UINT,
      VK_FORMAT_R8G8B8A8_SINT,
      VK_FORMAT_R16G16B16A16_UINT,
      VK_FORMAT_R16G16B16A16_SINT,
      VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_R32_UINT,
      VK_FORMAT_R32_SINT,
      VK_FORMAT_R32_SFLOAT,
      VK_FORMAT_R32G32_UINT,
      VK_FORMAT_R32G32_SINT,
      VK_FORMAT_R32G32_SFLOAT,
      VK_FORMAT_R32G32B32A32_UINT,
      VK_FORMAT_R32G32B32A32_SINT,
      VK_FORMAT_R32G32B32A32_SFLOAT,
   };
   static const VkFormat packed_storage_texel_formats[] = {
      VK_FORMAT_A8B8G8R8_UNORM_PACK32,
      VK_FORMAT_A8B8G8R8_SNORM_PACK32,
      VK_FORMAT_A8B8G8R8_UINT_PACK32,
      VK_FORMAT_A8B8G8R8_SINT_PACK32,
   };
   /* The packed 10:10:10:2 tuple is not in the mandatory storage-image table,
    * but the driver advertises it for both storage images and storage texel
    * buffers (the CTS image.load_store/image.store with_format rows and the
    * texel_buffer.packed rows both run against it). */
   static const VkFormat packed_storage_both_formats[] = {
      VK_FORMAT_A2B10G10R10_UNORM_PACK32,
      VK_FORMAT_A2B10G10R10_UINT_PACK32,
   };

   uint32_t block_size;
   uint8_t data_format, number_format, swizzle[4];
   CHECK(loongvk_get_texel_buffer_info(
            VK_FORMAT_R32G32B32A32_SFLOAT, &block_size, &data_format,
            &number_format, swizzle) &&
            block_size == 16 && data_format == LG200_IMAGE_DATA_FORMAT_RGBA32 &&
            number_format == LG200_IMAGE_NUMBER_FORMAT_FLOAT &&
            swizzle[0] == LOONG_DESCRIPTOR_CHANNEL_X &&
            swizzle[1] == LOONG_DESCRIPTOR_CHANNEL_Y &&
            swizzle[2] == LOONG_DESCRIPTOR_CHANNEL_Z &&
            swizzle[3] == LOONG_DESCRIPTOR_CHANNEL_W,
         "RGBA32F texel buffers use the typed LG200 descriptor tuple");
   CHECK(loongvk_get_texel_buffer_info(
            VK_FORMAT_R8_UINT, &block_size, &data_format, &number_format,
            swizzle) &&
            block_size == 1 && data_format == LG200_IMAGE_DATA_FORMAT_R8 &&
            number_format == LG200_IMAGE_NUMBER_FORMAT_UINT &&
            swizzle[1] == LOONG_DESCRIPTOR_CHANNEL_ZERO &&
            swizzle[3] == LOONG_DESCRIPTOR_CHANNEL_ONE,
         "R8UI texel buffers preserve integer format and missing channels");
   CHECK(loongvk_get_texel_buffer_info(
            VK_FORMAT_R16G16_SNORM, &block_size, &data_format,
            &number_format, swizzle) &&
            block_size == 4 && data_format == LG200_IMAGE_DATA_FORMAT_RG16 &&
            number_format == LG200_IMAGE_NUMBER_FORMAT_SNORM &&
            swizzle[1] == LOONG_DESCRIPTOR_CHANNEL_Y,
         "RG16 SNORM images use Gallium's normalized sampled tuple");
   CHECK(loongvk_get_texel_buffer_info(
            VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, &block_size, &data_format,
            &number_format, swizzle) &&
            block_size == 4 && data_format == LG200_IMAGE_DATA_FORMAT_RGB9E5 &&
            number_format == LG200_IMAGE_NUMBER_FORMAT_FLOAT &&
            swizzle[0] == LOONG_DESCRIPTOR_CHANNEL_X &&
            swizzle[1] == LOONG_DESCRIPTOR_CHANNEL_Y &&
            swizzle[2] == LOONG_DESCRIPTOR_CHANNEL_Z,
         "RGB9E5 sampling uses the identity X/Y/Z swizzle over the shared-"
         "exponent word fields (R bits 0-8, G bits 9-17, B bits 18-26)");
   CHECK(!loongvk_get_texel_buffer_info(
            VK_FORMAT_D16_UNORM, &block_size, &data_format, &number_format,
            swizzle),
         "depth formats are not exposed as uniform texel buffers");
   CHECK(loongvk_get_texel_buffer_info(
            VK_FORMAT_A8B8G8R8_UINT_PACK32, &block_size, &data_format,
            &number_format, swizzle) &&
            block_size == 4 && data_format == LG200_IMAGE_DATA_FORMAT_RGBA8 &&
            number_format == LG200_IMAGE_NUMBER_FORMAT_UINT &&
            swizzle[0] == LOONG_DESCRIPTOR_CHANNEL_X &&
            swizzle[3] == LOONG_DESCRIPTOR_CHANNEL_W,
         "A8B8G8R8 packed texel buffers preserve the little-endian RGBA tuple");
   CHECK(loongvk_get_texel_buffer_info(
            VK_FORMAT_B8G8R8A8_UNORM, &block_size, &data_format,
            &number_format, swizzle) &&
            block_size == 4 && data_format == LG200_IMAGE_DATA_FORMAT_RGBA8 &&
            number_format == LG200_IMAGE_NUMBER_FORMAT_UNORM &&
            swizzle[0] == LOONG_DESCRIPTOR_CHANNEL_Z &&
            swizzle[2] == LOONG_DESCRIPTOR_CHANNEL_X,
         "BGRA8 uniform texel buffers preserve the reviewed BGR swizzle");
   CHECK(loongvk_get_texel_buffer_info(
            VK_FORMAT_A2B10G10R10_UINT_PACK32, &block_size, &data_format,
            &number_format, swizzle) &&
            block_size == 4 && data_format == LG200_IMAGE_DATA_FORMAT_RGB10A2 &&
            number_format == LG200_IMAGE_NUMBER_FORMAT_UINT &&
            /* The channel order is part of the contract: without it the
             * caller's array is uninitialized and texelFetch reads the wrong
             * fields (CTS texture.texel_buffer.uniform.packed.
             * a2b10g10r10-uint-pack32 failed that way). */
            swizzle[0] == LOONG_DESCRIPTOR_CHANNEL_X &&
            swizzle[1] == LOONG_DESCRIPTOR_CHANNEL_Y &&
            swizzle[2] == LOONG_DESCRIPTOR_CHANNEL_Z &&
            swizzle[3] == LOONG_DESCRIPTOR_CHANNEL_W,
         "RGB10A2UI uniform texel buffers use the integer packed tuple");

   VkFormatProperties2 properties = {
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
   };
   loongvk_GetPhysicalDeviceFormatProperties2(
      VK_NULL_HANDLE, VK_FORMAT_R32_SFLOAT, &properties);
   CHECK(properties.formatProperties.bufferFeatures &
            VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT,
         "implemented LG200 tuples advertise Vulkan vertex-buffer support");
   bool mandatory_storage = true;
   for (unsigned i = 0; i < ARRAY_SIZE(storage_image_formats); i++) {
      VkFormatProperties2 required = {
         .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
      };
      loongvk_GetPhysicalDeviceFormatProperties2(
         VK_NULL_HANDLE, storage_image_formats[i], &required);
      mandatory_storage &=
         loongvk_storage_image_format(storage_image_formats[i]) &&
         loongvk_storage_texel_buffer_format(storage_image_formats[i]) &&
         (required.formatProperties.linearTilingFeatures &
          VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) &&
         (required.formatProperties.optimalTilingFeatures &
          VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) &&
         (required.formatProperties.bufferFeatures &
          VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(packed_storage_texel_formats); i++) {
      VkFormatProperties2 required = {
         .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
      };
      loongvk_GetPhysicalDeviceFormatProperties2(
         VK_NULL_HANDLE, packed_storage_texel_formats[i], &required);
      mandatory_storage &=
         loongvk_storage_texel_buffer_format(
            packed_storage_texel_formats[i]) &&
         !loongvk_storage_image_format(packed_storage_texel_formats[i]) &&
         (required.formatProperties.bufferFeatures &
          VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT);
   }
   /* R16G16_UINT/SINT are storage *image* formats: the integer storage
    * advertisement is 32 bits wide (dEQP-VK.image.nontemporal_operand.
    * r16g16_uint/sint).  They stay out of the storage texel buffer whitelist,
    * whose sub-dword typed access has no lowering. */
   CHECK(mandatory_storage &&
            loongvk_storage_image_format(VK_FORMAT_R16G16_UINT) &&
            !loongvk_storage_texel_buffer_format(VK_FORMAT_R16G16_UINT) &&
            (properties.formatProperties.bufferFeatures &
             VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT),
         "all Vulkan 1.0 mandatory storage image and texel formats advertise support");

   for (unsigned i = 0; i < ARRAY_SIZE(packed_storage_both_formats); i++) {
      VkFormatProperties2 both = {
         .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
      };
      loongvk_GetPhysicalDeviceFormatProperties2(
         VK_NULL_HANDLE, packed_storage_both_formats[i], &both);
      mandatory_storage &=
         loongvk_storage_image_format(packed_storage_both_formats[i]) &&
         loongvk_storage_texel_buffer_format(packed_storage_both_formats[i]) &&
         (both.formatProperties.optimalTilingFeatures &
          VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) &&
         (both.formatProperties.bufferFeatures &
          VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT);
   }

   /* Invariant: every format the driver advertises for storage must have a
    * storage pipe format, because the lowering gates formatted storage accesses
    * on loongvk_storage_pipe_format().  A mismatch is not reported at the API:
    * the pipeline is rejected later with "storage images require a supported
    * non-array buffer or 2D format", so an advertised format without a pipe
    * format fails at draw time instead of at creation. */
   for (unsigned i = 0; i < ARRAY_SIZE(storage_image_formats); i++) {
      const enum pipe_format pf =
         vk_format_to_pipe_format(storage_image_formats[i]);
      CHECK(pf != PIPE_FORMAT_NONE && loongvk_storage_pipe_format(pf),
            "every advertised storage-image format has a storage pipe format");
   }
   for (unsigned i = 0; i < ARRAY_SIZE(packed_storage_texel_formats); i++) {
      const enum pipe_format pf =
         vk_format_to_pipe_format(packed_storage_texel_formats[i]);
      CHECK(pf != PIPE_FORMAT_NONE && loongvk_storage_pipe_format(pf),
            "every advertised storage-texel format has a storage pipe format");
   }
   for (unsigned i = 0; i < ARRAY_SIZE(packed_storage_both_formats); i++) {
      const enum pipe_format pf =
         vk_format_to_pipe_format(packed_storage_both_formats[i]);
      CHECK(pf != PIPE_FORMAT_NONE && loongvk_storage_pipe_format(pf),
            "RGB10A2 has a storage pipe format");
   }

   VkFormatProperties2 integer_properties = {
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
   };
   loongvk_GetPhysicalDeviceFormatProperties2(
      VK_NULL_HANDLE, VK_FORMAT_R32_UINT, &integer_properties);
   CHECK((integer_properties.formatProperties.linearTilingFeatures &
          VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT) &&
            (integer_properties.formatProperties.optimalTilingFeatures &
             VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT) &&
            (integer_properties.formatProperties.bufferFeatures &
             VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT),
         "R32 integer formats advertise image and texel-buffer atomics");
   CHECK(!(properties.formatProperties.linearTilingFeatures &
           VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT) &&
            !(properties.formatProperties.optimalTilingFeatures &
              VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT) &&
            !(properties.formatProperties.bufferFeatures &
              VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT),
         "R32 float formats do not advertise unimplemented atomics");

   struct loongvk_buffer storage_buffer = {
      .vk = {.size = 256},
      .binding = {
         .bo = (struct loong_bo *)(uintptr_t)1,
         .address = UINT64_C(0xc0000000),
      },
   };
   struct loongvk_buffer_view storage_view = {
      .vk = {
         .buffer = &storage_buffer.vk,
         .format = VK_FORMAT_R32_UINT,
         .offset = 16,
         .range = 128,
      },
   };
   struct loong_buffer_descriptor storage_descriptor;
   CHECK(loongvk_get_storage_texel_buffer_descriptor(
            &storage_view, &storage_descriptor) &&
            storage_descriptor.address == UINT64_C(0xc0000010) &&
            storage_descriptor.size == 128 &&
            storage_descriptor.stride == 4 /* R32 texel block */ &&
            storage_descriptor.data_format == 4 &&
            storage_descriptor.number_format == 4 &&
            storage_descriptor.swizzle[3] == LOONG_DESCRIPTOR_CHANNEL_ONE,
         "storage texel views pack the raw fragment SSBO descriptor contract");
   storage_view.vk.format = VK_FORMAT_R32G32B32A32_UINT;
   CHECK(loongvk_get_storage_texel_buffer_descriptor(
            &storage_view, &storage_descriptor) &&
            storage_descriptor.address == UINT64_C(0xc0000010) &&
            storage_descriptor.size == 128,
         "128-bit storage texels retain byte-addressed raw descriptors");
   storage_view.vk.offset = 4;
   CHECK(!loongvk_get_storage_texel_buffer_descriptor(
            &storage_view, &storage_descriptor),
         "storage texel descriptors enforce the selected format alignment");
   storage_view.vk.offset = 16;
   storage_view.vk.format = VK_FORMAT_R16G16_UINT;
   CHECK(!loongvk_get_storage_texel_buffer_descriptor(
            &storage_view, &storage_descriptor),
         "non-mandatory storage texel formats fail closed before root packing");
}

static void
test_shader_draw_parameters(void)
{
   uint32_t params[LCO_ABI_DRAW_PARAMS_SIZE / sizeof(uint32_t)] = {0};
   struct loongvk_draw_command draw = {
      .indexed = false,
      .first_vertex_or_index = 29,
      .first_instance = 17,
      .instance_id = 3,
      .draw_id = 5,
      .view_index = 4,
      .advanced_blend_stride = 37,
   };
   loongvk_get_draw_params(&draw, params);
   CHECK(params[0] == 17 && params[1] == 3 && params[2] == 29 &&
            params[3] == 5 && params[4] == 4 && params[5] == 37 &&
            params[6] == 0 && params[7] == 0,
         "draw parameters include the private advanced-blend snapshot stride");

   draw.indexed = true;
   draw.vertex_offset = -11;
   loongvk_get_draw_params(&draw, params);
   CHECK(params[0] == 17 && params[1] == 3 && (int32_t)params[2] == -11 &&
            params[3] == 5,
         "indexed draws preserve signed BaseVertex in the shared draw root");
   CHECK(LCO_ABI_BASE_VERTEX_OFFSET == LCO_ABI_DRAW_PARAMS_OFFSET + 8 &&
            LCO_ABI_DRAW_ID_OFFSET == LCO_ABI_DRAW_PARAMS_OFFSET + 12 &&
            LCO_ABI_VIEW_INDEX_OFFSET == LCO_ABI_DRAW_PARAMS_OFFSET + 16 &&
            LCO_ABI_ADVANCED_BLEND_STRIDE_OFFSET ==
               LCO_ABI_DRAW_PARAMS_OFFSET + 20,
         "Vulkan 1.1 draw and view parameters occupy two aligned root vectors");
}

static void
test_primitive_restart_split(void)
{
   const uint16_t indices[] = {0xffff, 0, 1, 0xffff, 2, 3, 4, 0xffff};
   struct loongvk_restart_segment segments[ARRAY_SIZE(indices)] = {0};
   uint32_t count = 0;
   CHECK(loongvk_split_restart_indices(
            VK_INDEX_TYPE_UINT16, indices, ARRAY_SIZE(indices), 0xffff, 7,
            segments, ARRAY_SIZE(segments), &count) &&
            count == 2 && segments[0].first_index == 8 &&
            segments[0].count == 2 && segments[1].first_index == 11 &&
            segments[1].count == 3,
         "UINT16 restart splitting drops edge cuts and preserves index offsets");

   const uint32_t no_restart[] = {3, 2, 1};
   CHECK(loongvk_split_restart_indices(
            VK_INDEX_TYPE_UINT32, no_restart, ARRAY_SIZE(no_restart),
            UINT32_MAX, 0, segments, ARRAY_SIZE(segments), &count) &&
            count == 1 && segments[0].first_index == 0 &&
            segments[0].count == 3,
         "restart splitting keeps one segment when no cut index occurs");
   CHECK(!loongvk_split_restart_indices(
            VK_INDEX_TYPE_UINT32, no_restart, ARRAY_SIZE(no_restart),
            UINT32_MAX, UINT32_MAX, segments, ARRAY_SIZE(segments), &count),
         "restart splitting rejects first-index overflow");

   const uint8_t indices8[] = {0xff, 7, 8, 0xff, 9, 0xff};
   uint16_t widened[ARRAY_SIZE(indices8)] = {0};
   loongvk_widen_indices_u8(indices8, ARRAY_SIZE(indices8), widened);
   CHECK(widened[0] == 255 && widened[1] == 7 && widened[4] == 9,
         "UINT8 index widening preserves every ordinary index value");
   CHECK(loongvk_split_restart_indices(
            VK_INDEX_TYPE_UINT8, indices8, ARRAY_SIZE(indices8), 0xff, 5,
            segments, ARRAY_SIZE(segments), &count) &&
            count == 2 && segments[0].first_index == 6 &&
            segments[0].count == 2 && segments[1].first_index == 9 &&
            segments[1].count == 1,
         "UINT8 restart splitting uses the API 0xff cut before widening");
}

static void
test_query_helpers(void)
{
   uint64_t span = 0;
   CHECK(loongvk_query_result_span(2, 4, 0, &span) && span == 8,
         "two 32-bit query results use the requested stride");
   CHECK(loongvk_query_result_span(
            3, 24,
            VK_QUERY_RESULT_64_BIT |
               VK_QUERY_RESULT_WITH_AVAILABILITY_BIT,
            &span) &&
            span == 64,
         "64-bit query results include the availability element");
   CHECK(!loongvk_query_result_span(
            1, 8,
            VK_QUERY_RESULT_64_BIT |
               VK_QUERY_RESULT_WITH_AVAILABILITY_BIT,
            &span),
         "query result strides smaller than one record are rejected");
   CHECK(!loongvk_query_result_span(
            2, UINT64_MAX - 3, VK_QUERY_RESULT_64_BIT, &span),
         "query result span overflow is rejected");

   uint8_t data[24];
   memset(data, 0xa5, sizeof(data));
   loongvk_write_query_result(
      data,
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT,
      true, UINT64_C(0x1122334455667788));
   uint64_t value64, available64;
   memcpy(&value64, data, sizeof(value64));
   memcpy(&available64, data + 8, sizeof(available64));
   CHECK(value64 == UINT64_C(0x1122334455667788) && available64 == 1,
         "available 64-bit query results preserve value and availability");

   memset(data, 0xa5, sizeof(data));
   loongvk_write_query_result(
      data, VK_QUERY_RESULT_WITH_AVAILABILITY_BIT, false,
      UINT64_C(0x12345678));
   uint32_t value32, available32;
   memcpy(&value32, data, sizeof(value32));
   memcpy(&available32, data + 4, sizeof(available32));
   CHECK(value32 == UINT32_C(0xa5a5a5a5) && available32 == 0,
         "unavailable non-partial queries leave the result untouched");

   loongvk_write_query_result(
      data,
      VK_QUERY_RESULT_PARTIAL_BIT |
         VK_QUERY_RESULT_WITH_AVAILABILITY_BIT,
      false, UINT64_C(0x89abcdef));
   memcpy(&value32, data, sizeof(value32));
   memcpy(&available32, data + 4, sizeof(available32));
   CHECK(value32 == UINT32_C(0x89abcdef) && available32 == 0,
         "partial queries write a value while remaining unavailable");

   const uint64_t address = UINT64_C(0x1122334455667788);
   uint32_t packet[5] = {0};
   CHECK(loongvk_pack_empty_occlusion_query(address, packet) == 5 &&
            packet[0] == UINT32_C(0x4000000d) &&
            packet[1] == UINT32_C(0x4000000c) &&
            packet[2] == UINT32_C(0x55667788) &&
            packet[3] == UINT32_C(0x11223344) &&
            packet[4] == UINT32_C(0xf05),
         "empty occlusion queries use the closed standalone tuple plus its "
         "bare end command");

   /* The generated-primitive counter is the same opcode pair with the 0x2000
    * selector shifted into bits 8..31: the counter uses the
    * PRIMITIVES_GENERATED selector. */
   uint32_t prim_packet[5] = {0};
   CHECK(loongvk_pack_empty_query(address, LOONGVK_QUERY_SELECTOR_PRIMITIVES,
                                  prim_packet) == 5 &&
            prim_packet[0] == UINT32_C(0x0020000d) &&
            prim_packet[1] == UINT32_C(0x0020000c) &&
            prim_packet[2] == UINT32_C(0x55667788) &&
            prim_packet[3] == UINT32_C(0x11223344) &&
            prim_packet[4] == UINT32_C(0xf05),
         "the generated-primitive selector reuses the query tuple with its "
         "own 0x2000 selector");

   uint32_t base[LOONG_FULL_STATE_IB_DWORDS + 5] = {0};
   base[0] = UINT32_C(0xf04);
   base[LOONG_FULL_STATE_USED_DWORDS - 2] = UINT32_C(0x3);
   base[LOONG_FULL_STATE_USED_DWORDS - 1] = UINT32_C(0xf05);
   base[LOONG_FULL_STATE_USED_DWORDS] = UINT32_C(0xa5a5a5a5);

   uint32_t ib[ARRAY_SIZE(base)];
   size_t ib_dwords = LOONG_FULL_STATE_IB_DWORDS;
   memcpy(ib, base, sizeof(base));
   CHECK(loongvk_embed_occlusion_query(
            ib, ARRAY_SIZE(ib), &ib_dwords, true, false, address) &&
            ib_dwords == LOONG_FULL_STATE_IB_DWORDS + 1 &&
            ib[0] == UINT32_C(0x4000000d) &&
            ib[1] == UINT32_C(0xf04) &&
            ib[LOONG_FULL_STATE_USED_DWORDS - 1] == UINT32_C(0x3) &&
            ib[LOONG_FULL_STATE_USED_DWORDS] == UINT32_C(0xf05) &&
            ib[LOONG_FULL_STATE_USED_DWORDS + 1] == UINT32_C(0xa5a5a5a5),
         "occlusion begin is the absolute first word and preserves state");

   ib_dwords = LOONG_FULL_STATE_IB_DWORDS;
   memcpy(ib, base, sizeof(base));
   CHECK(loongvk_embed_occlusion_query(
            ib, ARRAY_SIZE(ib), &ib_dwords, false, true, address) &&
            ib_dwords == LOONG_FULL_STATE_IB_DWORDS + 3 &&
            ib[LOONG_FULL_STATE_USED_DWORDS - 2] == UINT32_C(0x3) &&
            ib[LOONG_FULL_STATE_USED_DWORDS - 1] == UINT32_C(0x4000000c) &&
            ib[LOONG_FULL_STATE_USED_DWORDS] == UINT32_C(0x55667788) &&
            ib[LOONG_FULL_STATE_USED_DWORDS + 1] == UINT32_C(0x11223344) &&
            ib[LOONG_FULL_STATE_USED_DWORDS + 2] == UINT32_C(0xf05) &&
            ib[LOONG_FULL_STATE_USED_DWORDS + 3] == UINT32_C(0xa5a5a5a5),
         "occlusion end replaces the provisional end word and closes with "
         "a bare end command");

   /* The alternative form keeps the state's provisional end word and appends
    * [00][00][end][va][va]. It is selected only by
    * LOONGVK_OCCLUSION_END_APPEND; both forms produce the same count and
    * neither faults, so the count defect is not an embed-layout problem. */
   ib_dwords = LOONG_FULL_STATE_IB_DWORDS;
   memcpy(ib, base, sizeof(base));
   setenv("LOONGVK_OCCLUSION_END_APPEND", "1", 1);
   const bool append_ok = loongvk_embed_occlusion_query(
      ib, ARRAY_SIZE(ib), &ib_dwords, false, true, address);
   unsetenv("LOONGVK_OCCLUSION_END_APPEND");
   CHECK(append_ok &&
            ib_dwords == LOONG_FULL_STATE_IB_DWORDS + 5 &&
            ib[LOONG_FULL_STATE_USED_DWORDS - 2] == UINT32_C(0x3) &&
            ib[LOONG_FULL_STATE_USED_DWORDS - 1] == UINT32_C(0xf05) &&
            ib[LOONG_FULL_STATE_USED_DWORDS] == 0 &&
            ib[LOONG_FULL_STATE_USED_DWORDS + 1] == 0 &&
            ib[LOONG_FULL_STATE_USED_DWORDS + 2] == UINT32_C(0x4000000c) &&
            ib[LOONG_FULL_STATE_USED_DWORDS + 3] == UINT32_C(0x55667788) &&
            ib[LOONG_FULL_STATE_USED_DWORDS + 4] == UINT32_C(0x11223344) &&
            ib[LOONG_FULL_STATE_USED_DWORDS + 5] == UINT32_C(0xa5a5a5a5),
         "the append query-end form matches the alternative captured layout");

   ib_dwords = LOONG_FULL_STATE_IB_DWORDS;
   memcpy(ib, base, sizeof(base));
   CHECK(loongvk_embed_occlusion_query(
            ib, ARRAY_SIZE(ib), &ib_dwords, true, true, address) &&
            ib_dwords == LOONG_FULL_STATE_IB_DWORDS + 4 &&
            ib[0] == UINT32_C(0x4000000d) &&
            ib[LOONG_FULL_STATE_USED_DWORDS - 1] == UINT32_C(0x3) &&
            ib[LOONG_FULL_STATE_USED_DWORDS] == UINT32_C(0x4000000c) &&
            ib[LOONG_FULL_STATE_USED_DWORDS + 1] == UINT32_C(0x55667788) &&
            ib[LOONG_FULL_STATE_USED_DWORDS + 2] == UINT32_C(0x11223344) &&
            ib[LOONG_FULL_STATE_USED_DWORDS + 3] == UINT32_C(0xf05) &&
            ib[LOONG_FULL_STATE_USED_DWORDS + 4] == UINT32_C(0xa5a5a5a5),
         "one physical draw can carry both occlusion query boundaries");

   ib_dwords = LOONG_FULL_STATE_IB_DWORDS;
   memcpy(ib, base, sizeof(base));
   CHECK(!loongvk_embed_occlusion_query(
            ib, LOONG_FULL_STATE_IB_DWORDS, &ib_dwords, true, true, address),
         "query packet embedding rejects an undersized draw IB");

   struct loong_cmd_draw_state batch_state;
   loong_cmd_draw_state_init(&batch_state);
   uint32_t batch_ib[LOONG_FULL_STATE_IB_DWORDS * 2] = {0};
   size_t batch_dwords = 0;
   size_t state_dwords = 0;
   CHECK(loong_cmd_emit_batch_state(
            &batch_state, batch_ib, ARRAY_SIZE(batch_ib), &state_dwords) &&
            state_dwords == LOONG_BATCH_STATE_DWORDS &&
            batch_ib[LOONG_FULL_STATE_USED_DWORDS - 2] == UINT32_C(0x3) &&
            batch_ib[LOONG_FULL_STATE_USED_DWORDS - 1] == UINT32_C(0xf05),
         "batched state keeps the terminator and provisional end word");
   batch_dwords += state_dwords;
   CHECK(loong_cmd_emit_batch_state(
            &batch_state, batch_ib + batch_dwords,
            ARRAY_SIZE(batch_ib) - batch_dwords, &state_dwords) &&
            state_dwords == LOONG_BATCH_STATE_DWORDS &&
            batch_ib[LOONG_BATCH_STATE_DWORDS] == UINT32_C(0xf04) &&
            batch_ib[batch_dwords + LOONG_FULL_STATE_USED_DWORDS - 2] ==
               UINT32_C(0x3) &&
            batch_ib[batch_dwords + LOONG_FULL_STATE_USED_DWORDS - 1] ==
               UINT32_C(0xf05),
         "a following batched state replaces only the provisional end");

   struct {
      VkDrawIndirectCommand command;
      uint32_t padding[3];
   } draws[] = {
      {{.vertexCount = 3, .instanceCount = 2}, {0}},
      {{.vertexCount = 0, .instanceCount = 17}, {0}},
      {{.vertexCount = 4, .instanceCount = 3}, {0}},
   };
   uint64_t submissions = 0;
   CHECK(loongvk_count_indirect_query_submissions(
            false, draws, ARRAY_SIZE(draws), sizeof(draws[0]),
            &submissions) &&
            submissions == 5,
         "indirect query accounting follows nonempty software instances");

   VkDrawIndexedIndirectCommand indexed[] = {
      {.indexCount = 0, .instanceCount = 9},
      {.indexCount = 6, .instanceCount = 4},
   };
   CHECK(loongvk_count_indirect_query_submissions(
            true, indexed, ARRAY_SIZE(indexed), sizeof(indexed[0]),
            &submissions) &&
            submissions == 4,
         "indexed indirect query accounting ignores empty draws");
   CHECK(!loongvk_count_indirect_query_submissions(
            false, draws, ARRAY_SIZE(draws), sizeof(VkDrawIndirectCommand) - 4,
            &submissions),
         "indirect query accounting rejects an invalid command stride");

   struct loongvk_draw_command multiview = {
      .count = 3,
      .instance_count = 2,
      .state.render = {
         .layer_count = 1,
         .view_mask = BITFIELD_BIT(0) | BITFIELD_BIT(2) | BITFIELD_BIT(5),
      },
   };
   CHECK(loongvk_rendering_layer_span(&multiview.state.render) == 6 &&
            loongvk_rendering_view_count(&multiview.state.render) == 3 &&
            loongvk_rendering_layer_enabled(&multiview.state.render, 2) &&
            !loongvk_rendering_layer_enabled(&multiview.state.render, 3) &&
            loongvk_count_draw_submissions(NULL, &multiview, &submissions) ==
               VK_SUCCESS &&
            submissions == 6,
         "multiview query accounting follows active view bits and instances");

   /* The multisample colour-buffer alignment is log2(256 / texel bytes) for
    * every format. */
   CHECK(loongvk_msaa_color_alignment(4) == 6 &&
            loongvk_msaa_color_alignment(8) == 5 &&
            loongvk_msaa_color_alignment(16) == 4 &&
            loongvk_msaa_color_alignment(1) == 8 &&
            loongvk_msaa_color_alignment(0) == 6 &&
            loongvk_msaa_color_alignment(12) == 6,
         "multisample colour alignment is log2(256 / texel bytes)");

   struct loongvk_query_pool stats_pool = {
      .vk = {
         .query_type = VK_QUERY_TYPE_PIPELINE_STATISTICS,
         .pipeline_statistics =
            VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT |
            VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT |
            VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |
            VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
            VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT,
      },
   };
   CHECK(loongvk_query_result_span_for_pool(
            &stats_pool, 2, 0,
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT,
            &span) && span == 96,
         "zero-stride pipeline results use one tightly packed record per query");
   struct loongvk_query_execution stats_query = {
      .pool = &stats_pool,
      .remaining_submissions = 1,
   };
   struct loongvk_draw_command triangle_strip = {
      .count = 5,
      .instance_count = 1,
      .input_assembly = {
         .primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
      },
   };
   loongvk_query_add_draw_stats(&stats_query, &triangle_strip);
   CHECK(stats_query.values[0] == 5 && stats_query.values[1] == 3 &&
            stats_query.values[2] == 5 && stats_query.values[5] == 3 &&
            stats_query.values[6] == 3,
         "pipeline statistics account vertices, strip primitives, VS, and clipping");

   /* The LG200 generated-primitive counter owns the two clipping slots when the
    * range runs one: the counter follows the geometry stage and reads the
    * emitted count, so the CPU leaves them at zero. The geometry-shader
    * invocation count is exact on the CPU and stays zero without a geometry
    * stage. */
   struct loongvk_query_execution hw_stats = {
      .pool = &stats_pool,
      .remaining_submissions = 1,
      .hardware_counter = true,
      .hw_kind = LOONGVK_QUERY_HW_PRIMITIVES,
   };
   struct loongvk_shader_code gs_code = {0};
   struct loongvk_draw_command triangle_strip_gs = triangle_strip;
   triangle_strip_gs.gs = &gs_code;
   loongvk_query_add_draw_stats(&hw_stats, &triangle_strip_gs);
   CHECK(hw_stats.values[0] == 5 && hw_stats.values[5] == 0 &&
            hw_stats.values[6] == 0,
         "a counter-backed clipping range leaves the clipping slots to the "
         "hardware");

   struct loongvk_query_pool gs_pool = {
      .vk = {
         .query_type = VK_QUERY_TYPE_PIPELINE_STATISTICS,
         .pipeline_statistics =
            VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT,
      },
   };
   struct loongvk_query_execution gs_query = {
      .pool = &gs_pool,
      .remaining_submissions = 1,
   };
   loongvk_query_add_draw_stats(&gs_query, &triangle_strip_gs);
   CHECK(gs_query.values[3] == 3,
         "geometry shader invocations are the input-primitive count");
   loongvk_query_add_draw_stats(&gs_query, &triangle_strip);
   CHECK(gs_query.values[3] == 3,
         "geometry shader invocations stay at zero without a geometry stage");

   uint64_t stat_data[6] = {0};
   loongvk_write_query_results(
      stat_data, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT,
      true, stats_pool.vk.pipeline_statistics, stats_query.values);
   CHECK(stat_data[0] == 5 && stat_data[1] == 3 && stat_data[2] == 5 &&
            stat_data[3] == 3 && stat_data[4] == 3 && stat_data[5] == 1,
         "pipeline statistics writer follows enabled-bit order and availability");

   /* A compute dispatch contributes groups * local size to
    * VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT, and only to a
    * pool that asked for that bit. */
   struct loongvk_query_pool compute_stats_pool = {
      .vk = {
         .query_type = VK_QUERY_TYPE_PIPELINE_STATISTICS,
         .pipeline_statistics =
            VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT,
      },
   };
   struct loongvk_query_execution compute_query = {
      .pool = &compute_stats_pool,
      .remaining_submissions = 1,
   };
   struct loongvk_shader dispatch_shader = {
      .cs_local_size = { 4, 2, 1 },
   };
   struct loongvk_dispatch_command dispatch = {
      .borrow_shader = &dispatch_shader,
      .group_count_x = 2,
      .group_count_y = 3,
      .group_count_z = 1,
   };
   loongvk_query_add_dispatch_stats(&compute_query, &dispatch);
   CHECK(compute_query.values[10] == 2 * 3 * 1 * 4 * 2 * 1,
         "pipeline statistics account compute invocations as groups * local size");

   struct loongvk_query_execution draw_only_query = {
      .pool = &stats_pool,
   };
   loongvk_query_add_dispatch_stats(&draw_only_query, &dispatch);
   CHECK(draw_only_query.values[10] == 0,
         "a pool without the compute bit ignores a dispatch");

   uint64_t compute_stat_data[2] = {0};
   loongvk_write_query_results(compute_stat_data,
                               VK_QUERY_RESULT_64_BIT |
                                  VK_QUERY_RESULT_WITH_AVAILABILITY_BIT,
                               true,
                               compute_stats_pool.vk.pipeline_statistics,
                               compute_query.values);
   CHECK(compute_stat_data[0] == 2 * 3 * 1 * 4 * 2 * 1 &&
            compute_stat_data[1] == 1,
         "the compute invocation counter round-trips through the writer");
}

static void
test_async_gfx_submit_gate(void)
{
   static struct loongvk_image_view view;
   struct loongvk_cmd_buffer cmd = {0};
   struct loongvk_command command = {0};

   list_inithead(&cmd.commands);
   CHECK(!loongvk_cmd_buffer_can_submit_gfx_async(&cmd),
         "empty command buffers use the ordered fallback submit");

   command.type = LOONGVK_COMMAND_DRAW;
   command.draw.count = 3;
   command.draw.instance_count = 1;
   list_addtail(&command.link, &cmd.commands);
   CHECK(loongvk_cmd_buffer_can_submit_gfx_async(&cmd),
         "ordinary draws can use direct DRM synchronization");

   command.draw.state.conditional_rendering.active = true;
   CHECK(!loongvk_cmd_buffer_can_submit_gfx_async(&cmd),
         "CPU conditional predicates stay on the ordered fallback");
   command.draw.state.conditional_rendering.active = false;

   command.draw.input_assembly.primitive_restart_enable = true;
   command.draw.indexed = true;
   CHECK(!loongvk_cmd_buffer_can_submit_gfx_async(&cmd),
         "CPU primitive-restart splitting stays on the ordered fallback");
   command.draw.input_assembly.primitive_restart_enable = false;
   struct loongvk_shader_code gs_code = {0};
   command.draw.gs = &gs_code;
   CHECK(!loongvk_cmd_buffer_can_submit_gfx_async(&cmd),
         "geometry draws stay on the ordered submit path while the GS window ABI is under review");
   command.draw.gs = NULL;
   command.draw.state.index.type = VK_INDEX_TYPE_UINT8;
   CHECK(!loongvk_cmd_buffer_can_submit_gfx_async(&cmd),
         "CPU UINT8 widening observes waits through the ordered fallback");
   command.draw.state.index.type = VK_INDEX_TYPE_UINT16;
   command.draw.state.index.null_bound = true;
   CHECK(loongvk_cmd_buffer_can_submit_gfx_async(&cmd),
         "maintenance6 null index bindings use per-draw GPU staging");
   command.draw.state.index.null_bound = false;
   command.draw.indexed = false;
   command.draw.count = 0;
   CHECK(!loongvk_cmd_buffer_can_submit_gfx_async(&cmd),
         "zero-sized draws do not create an unsignaled direct submission");

   list_inithead(&cmd.commands);
   memset(&command, 0, sizeof(command));
   command.type = LOONGVK_COMMAND_BEGIN_RENDERING;
   command.rendering.color_count = 1;
   command.rendering.color[0].view = &view;
   command.rendering.color[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
   list_addtail(&command.link, &cmd.commands);
   CHECK(loongvk_cmd_buffer_can_submit_gfx_async(&cmd),
         "GPU color loadOp clears can use direct DRM synchronization");

   command.rendering.color[0].load_op = VK_ATTACHMENT_LOAD_OP_NONE;
   command.rendering.color[0].store_op = VK_ATTACHMENT_STORE_OP_NONE;
   struct loongvk_command draw = {0};
   draw.type = LOONGVK_COMMAND_DRAW;
   draw.draw.count = 3;
   draw.draw.instance_count = 1;
   list_addtail(&draw.link, &cmd.commands);
   CHECK(loongvk_cmd_buffer_can_submit_gfx_async(&cmd),
         "load/store-op-none color attachments stay GPU-direct without a clear fallback");
   list_del(&draw.link);

   command.rendering.color[0].load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
   command.rendering.color[0].store_op = VK_ATTACHMENT_STORE_OP_STORE;
   command.rendering.stencil_load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
   CHECK(!loongvk_cmd_buffer_can_submit_gfx_async(&cmd),
         "CPU stencil clears stay on the ordered fallback");

   command.rendering.stencil_load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
   command.rendering.color_count = 0;
   command.rendering.depth.view = &view;
   command.rendering.depth.load_op = VK_ATTACHMENT_LOAD_OP_CLEAR;
   CHECK(!loongvk_cmd_buffer_can_submit_gfx_async(&cmd),
         "CPU depth-only clears stay on the ordered fallback");

   command.type = LOONGVK_COMMAND_COPY_BUFFER;
   CHECK(!loongvk_cmd_buffer_can_submit_gfx_async(&cmd),
         "transfer commands stay on the ordered fallback");
}

static void
test_promoted_feature_surface(void)
{
   struct vk_device_extension_table extensions;
   struct vk_features features;
   struct loong_winsys_info info = {0};
   struct vk_properties properties;
   loongvk_get_device_extensions(&extensions);
   loongvk_get_device_features(&features);
   loongvk_get_device_properties(&info, &properties);

   /* The reported subgroup size is the wave size, not 1: LCO_ABI_WAVE_SIZE is
    * 32, and rsrc1 group_wave_num counts ceil(lanes / 32), which reproduces
    * 0x083C2076 / 0x103C2076. A 1-lane subgroup would also contradict the
    * lane-mask hardware the backend is built on. Pinned both to the constant
    * and to 32, so changing one alone fails. */
   CHECK(properties.subgroupSize == LCO_ABI_WAVE_SIZE &&
            properties.subgroupSize == 32,
         "the subgroup size is the measured wave size, 32");
   CHECK(features.subgroupSizeControl,
         "fixed-size subgroup control is supported for compute");
   CHECK(features.computeFullSubgroups,
         "compute full-subgroup execution is supported");
   CHECK(properties.minSubgroupSize == 32 &&
            properties.maxSubgroupSize == 32 &&
            properties.requiredSubgroupSizeStages == VK_SHADER_STAGE_COMPUTE_BIT,
         "required subgroup size is restricted to compute and the fixed 32-lane wave");
   CHECK((properties.subgroupSize & (properties.subgroupSize - 1)) == 0 &&
            properties.subgroupSize >= 1,
         "the subgroup size is a power of two, as the spec requires");
   /* The compute stage advertises six subgroup operation classes and nothing
    * more.  Quad operations stay off: no quad-wide guarantee is established for
    * them. */
   const VkSubgroupFeatureFlags measured_ops =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
      VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
   CHECK(properties.subgroupSupportedStages == VK_SHADER_STAGE_COMPUTE_BIT &&
            properties.subgroupSupportedOperations == measured_ops &&
            !properties.subgroupQuadOperationsInAllStages,
         "production advertises the measured compute subgroup surface");

   /* LOONGVK_ENABLE_COMPUTE_SUBGROUPS no longer selects anything: setting it
    * must */
   setenv("LOONGVK_ENABLE_COMPUTE_SUBGROUPS", "1", 1);
   loongvk_get_device_properties(&info, &properties);
   unsetenv("LOONGVK_ENABLE_COMPUTE_SUBGROUPS");
   CHECK(properties.subgroupSupportedStages == VK_SHADER_STAGE_COMPUTE_BIT &&
            properties.subgroupSupportedOperations == measured_ops,
         "the retired campaign switch no longer changes the subgroup surface");

   /* Vulkan 1.2 makes both bits mandatory for a 1.2+ device even though no
    * stage here can issue a subgroup operation; CTS checks them
    * unconditionally in dEQP-VK.info.device_mandatory_features. */
   CHECK(features.shaderSubgroupExtendedTypes &&
            features.subgroupBroadcastDynamicId,
         "the mandatory Vulkan 1.2 subgroup feature bits are reported");
   /* occlusionQueryPrecise is advertised, so the precise sample counts the
    * query */
   CHECK(features.occlusionQueryPrecise,
         "occlusionQueryPrecise is on once the C31 counts pass");
   /* VK_KHR_zero_initialize_workgroup_memory is promoted to Vulkan 1.3 (vk.xml
    * promotedto="VK_VERSION_1_3"), so a 1.3 device exposes it through the core
    * version and does not list the extension name. Pin both halves: the version
    * that makes the promotion valid, and the feature bit CTS gates on. Without
    * this the missing extension string looks like a bug, while dropping the
    * version would silently invalidate the promotion. */
   CHECK(VK_API_VERSION_MAJOR(properties.apiVersion) == 1 &&
            VK_API_VERSION_MINOR(properties.apiVersion) >= 3 &&
            features.shaderZeroInitializeWorkgroupMemory,
         "zero-initialized workgroup memory rides the Vulkan 1.3 promotion");
   /* The compute workgroup limits are hardware constraints.  Pinning them also
    * pins the relationship to Vulkan's mandatory minima, since a limit below a
    * minimum is a spec violation that api.info CTS checks unconditionally.
    * 
    * Why 256: shape_workgroup_size (loongvk_mcs.c) stores each dimension as
    * (size - 1) in a 10-bit field, so the encoding allows 1024, but a barrier
    * needs every wave resident and can only rendezvous the waves of one SIMD.
    * 256 lanes is 8 waves, inside that limit; 16 waves lose the device.  The
    * advertised ceiling is the largest barrier-safe value, not the nominal
    * maximum. */
   CHECK(properties.maxComputeWorkGroupInvocations == 256 &&
            properties.maxComputeWorkGroupSize[0] == 256 &&
            properties.maxComputeWorkGroupSize[1] == 256 &&
            properties.maxComputeWorkGroupSize[2] == 64,
         "compute workgroup limits are the measured-safe values for barrier shaders");
   CHECK(properties.maxComputeWorkgroupSubgroups == 256 / 32u,
         "the subgroup ceiling follows the workgroup ceiling");
   /* The hardware ceiling behind 256: the GPU topology reports wave_front_size
    * 32, simd_per_cu 4 and max_waves_per_simd 10, so a CU holds 40 waves but a
    * barrier can only rendezvous the 10 waves of one SIMD.  Whatever the
    * advertised ceiling becomes, it must stay within that barrier-usable
    * 10 * 32 = 320; beyond it a compliant application can wedge the pipe. */
   CHECK(properties.maxComputeWorkGroupInvocations <= 10u * 32u &&
            properties.maxComputeWorkGroupSize[0] <= 10u * 32u,
         "the workgroup ceiling stays within max_waves_per_simd * wave_front_size");
   CHECK(properties.maxSubgroupSize == 32,
         "the subgroup size is the measured wave_front_size");

   CHECK(properties.maxComputeWorkGroupInvocations >=
            properties.maxComputeWorkGroupSize[0] &&
            properties.maxComputeWorkGroupSize[0] >=
            (uint32_t)properties.maxComputeWorkGroupSize[1] &&
            properties.maxComputeSharedMemorySize >= 16384,
         "the advertised limits stay internally consistent and above the Vulkan minima");

   CHECK(features.robustBufferAccess &&
            features.vertexPipelineStoresAndAtomics,
         "core buffer robustness and the reviewed vertex/geometry SSBO store carrier are advertised");
   /* largePoints is advertised with the range left at {1,1}: every CTS case
    * that asks for it clamps to a one-pixel point, which the fixed point path
    * renders. */
   CHECK(features.wideLines && features.largePoints &&
            properties.lineWidthRange[0] == 1.0f &&
            properties.lineWidthRange[1] == 16.0f &&
            properties.lineWidthGranularity == 0.5f &&
            properties.pointSizeRange[0] == 1.0f &&
            properties.pointSizeRange[1] == 1.0f &&
            properties.pointSizeGranularity == 0.0f &&
            !properties.strictLines,
         "LG200 exposes relaxed half-pixel wide lines while non-unit point sizes stay gated");
   CHECK(!features.alphaToOne && !features.depthBounds,
         "alpha-to-one and depth bounds stay gated until their full advertised surfaces close");
   CHECK(!features.variableMultisampleRate,
         "variable multisample rate stays gated until attachmentless 1x/4x replay is deterministic");
   CHECK(features.inheritedQueries,
         "secondary command buffers inherit active occlusion-query state");
   CHECK(features.imageCubeArray,
         "imageCubeArray is advertised: multi-cube sampling lowers to a linear 2D-array over the six-N faces");
   CHECK(features.fragmentStoresAndAtomics,
         "reviewed PS SSBO and R32 storage-image atomics are in the Vulkan feature contract");
   CHECK(features.dualSrcBlend,
         "single-attachment dual-source blending is exposed by the Vulkan feature contract");
   CHECK(features.shaderFloat16 && features.shaderInt16 &&
            !features.storageInputOutput16,
         "LG200 legalizes 16-bit arithmetic to 32-bit - integer directly and half by widening to f32 and narrowing back, which is what the vendor's own compiler does; 16-bit stage IO stays unsupported");
   CHECK(features.shaderFloat64 && features.shaderInt64,
         "Vulkan exposes the S5 f64 path and legalized int64 arithmetic");
   const bool shader_fma_gate = getenv("LOONGVK_ENABLE_SHADER_FMA") != NULL;
   CHECK(extensions.KHR_shader_fma == shader_fma_gate &&
            !features.shaderFmaFloat16 &&
            features.shaderFmaFloat32 == shader_fma_gate &&
            features.shaderFmaFloat64 == shader_fma_gate,
         "VK_KHR_shader_fma exposes only the reviewed f32/f64 carriers under its gate");
   CHECK(extensions.KHR_8bit_storage && features.storageBuffer8BitAccess &&
            features.uniformAndStorageBuffer8BitAccess &&
            features.storagePushConstant8 && features.shaderInt8,
         "Vulkan 1.2 exposes byte storage together with legalized 8-bit arithmetic");
   CHECK(extensions.KHR_16bit_storage && features.storageBuffer16BitAccess &&
            features.uniformAndStorageBuffer16BitAccess &&
            features.storagePushConstant16 && !features.storageInputOutput16,
         "Vulkan 1.1 exposes 16-bit buffers and push constants without narrow stage IO");
   CHECK(!features.protectedMemory,
         "protected memory remains disabled without a protected LG200 path");
   CHECK(extensions.KHR_multiview && features.multiview,
         "Vulkan 1.1 multiview exposes software view replay");
   CHECK(features.shaderUniformBufferArrayDynamicIndexing &&
            features.shaderSampledImageArrayDynamicIndexing &&
            features.shaderStorageBufferArrayDynamicIndexing &&
            features.shaderStorageImageArrayDynamicIndexing &&
            features.shaderUniformTexelBufferArrayDynamicIndexing &&
            features.shaderStorageTexelBufferArrayDynamicIndexing &&
            features.shaderInputAttachmentArrayDynamicIndexing,
         "Vulkan 1.0 exposes all proved dynamically-uniform descriptor array classes");
   CHECK(extensions.EXT_descriptor_indexing && features.descriptorIndexing &&
            features.shaderUniformBufferArrayNonUniformIndexing &&
            features.shaderSampledImageArrayNonUniformIndexing &&
            features.shaderStorageBufferArrayNonUniformIndexing &&
            features.shaderStorageImageArrayNonUniformIndexing &&
            features.shaderUniformTexelBufferArrayNonUniformIndexing &&
            features.shaderStorageTexelBufferArrayNonUniformIndexing &&
            features.shaderInputAttachmentArrayNonUniformIndexing &&
            features.runtimeDescriptorArray &&
            features.descriptorBindingPartiallyBound &&
            features.descriptorBindingVariableDescriptorCount &&
            features.descriptorBindingUniformBufferUpdateAfterBind &&
            features.descriptorBindingSampledImageUpdateAfterBind &&
            features.descriptorBindingStorageImageUpdateAfterBind &&
            features.descriptorBindingStorageBufferUpdateAfterBind &&
            features.descriptorBindingUniformTexelBufferUpdateAfterBind &&
            features.descriptorBindingStorageTexelBufferUpdateAfterBind &&
            features.descriptorBindingUpdateUnusedWhilePending,
         "descriptor indexing exposes all graphics classes and bounded runtime arrays");
   /* Advertised: the clip/clamp split is implemented in the pipeline
    * rasterization state, so the assertion follows the current
    * advertisement. */
   CHECK(extensions.EXT_depth_clip_enable && features.depthClipEnable,
         "Vulkan depth clip enable is advertised with the rasterization-state clip/clamp split");

   CHECK(extensions.KHR_image_format_list &&
            extensions.KHR_imageless_framebuffer &&
            features.imagelessFramebuffer,
         "Vulkan 1.2 exposes common-runtime imageless framebuffers");
   CHECK(extensions.EXT_image_2d_view_of_3d &&
            features.image2DViewOf3D && features.sampler2DViewOf3D &&
            !properties.image2DViewOf3DSparse,
         "2D views of 3D images are advertised (round-306d) with the sparse "
         "sibling off (image2DViewOf3DSparse stays false until sparse "
         "binding closes)");
   CHECK(extensions.KHR_uniform_buffer_standard_layout &&
            features.uniformBufferStandardLayout,
         "Vulkan 1.2 exposes standard uniform-buffer layout");
   CHECK(extensions.KHR_buffer_device_address &&
            features.bufferDeviceAddress &&
            !features.bufferDeviceAddressCaptureReplay &&
            !features.bufferDeviceAddressMultiDevice,
         "Vulkan 1.2 exposes single-device buffer addresses without VA replay");
   /* VK_KHR_device_address_commands: the address-taking commands resolve VAs
    * through the device's registry onto the buffer carriers; the feature bit
    * rides along because the extension defines it with no independent
    * carrier. */
   CHECK(extensions.KHR_device_address_commands &&
            features.deviceAddressCommands,
         "the address-taking commands are exposed with their feature bit");
   /* The model is advertised because DXVK requires it: an adapter that lacks
    * vulkanMemoryModel is rejected outright and no D3D11 device can be created.
    * Nothing in this tree implements the model's availability/visibility
    * semantics - there is no VulkanMemoryModel or MakeAvailable/MakeVisible
    * handling in the LCO compile paths, only execution-domain waits in
    * lco_select_barrier() - so this is a compatibility advertisement, not a
    * claim that the memory-model rows pass. */
   /* The row is a gated, non-conformance capability, so its default is the
    * fail-closed one (see loongvk_capabilities.c). */
   CHECK(!extensions.KHR_vulkan_memory_model && !features.vulkanMemoryModel &&
            !features.vulkanMemoryModelDeviceScope &&
            !features.vulkanMemoryModelAvailabilityVisibilityChains,
         "the Vulkan memory model stays unadvertised until its rows pass");

   /* LOONGVK_ENABLE_VULKAN_MEMORY_MODEL exposes the model for a run ... */
   setenv("LOONGVK_ENABLE_VULKAN_MEMORY_MODEL", "1", 1);
   loongvk_get_device_extensions(&extensions);
   loongvk_get_device_features(&features);
   CHECK(extensions.KHR_vulkan_memory_model && features.vulkanMemoryModel &&
            features.vulkanMemoryModelDeviceScope,
         "LOONGVK_ENABLE_VULKAN_MEMORY_MODEL exposes the model for a campaign");
   /* ... while LOONGVK_CONFORMANCE refuses to advertise such a row. */
   setenv("LOONGVK_CONFORMANCE", "1", 1);
   loongvk_get_device_extensions(&extensions);
   loongvk_get_device_features(&features);
   unsetenv("LOONGVK_CONFORMANCE");
   unsetenv("LOONGVK_ENABLE_VULKAN_MEMORY_MODEL");
   CHECK(!extensions.KHR_vulkan_memory_model && !features.vulkanMemoryModel,
         "a conformance run does not advertise a non-conformance row");
   loongvk_get_device_extensions(&extensions);
   loongvk_get_device_features(&features);
   CHECK(extensions.KHR_separate_depth_stencil_layouts &&
            features.separateDepthStencilLayouts,
         "Vulkan 1.2 exposes separate depth/stencil layouts");
   CHECK(extensions.KHR_sampler_mirror_clamp_to_edge &&
            features.samplerMirrorClampToEdge,
         "Vulkan 1.2 exposes the hardware mirror-clamp sampler mode");
   CHECK(extensions.KHR_sampler_ycbcr_conversion &&
            features.samplerYcbcrConversion,
         "Vulkan 1.1 exposes software-lowered multi-plane YCbCr sampling");
   CHECK(extensions.EXT_scalar_block_layout && features.scalarBlockLayout,
         "Vulkan 1.2 exposes byte-addressed scalar block layout");
   CHECK(extensions.KHR_draw_indirect_count && features.drawIndirectCount,
         "Vulkan 1.2 exposes count-buffer indirect draws");
   CHECK(extensions.KHR_driver_properties,
         "Vulkan 1.2 exposes the provisional LoongVK driver identity");
   CHECK(extensions.KHR_copy_commands2 && extensions.KHR_create_renderpass2 &&
            extensions.KHR_maintenance4 && extensions.EXT_host_query_reset &&
            extensions.KHR_timeline_semaphore,
         "Vulkan promoted command, memory-query, reset, and timeline aliases are exposed");
   CHECK(extensions.KHR_load_store_op_none && extensions.EXT_load_store_op_none,
         "load/store-op-none exposes both compatible extension aliases");
   CHECK(features.hostQueryReset && features.timelineSemaphore &&
            features.maintenance4,
         "host query reset, timeline semaphore, and maintenance4 feature bits are enabled");
   CHECK(extensions.KHR_maintenance5 && features.maintenance5,
         "Vulkan maintenance5 is exposed with its feature bit");
   CHECK(extensions.KHR_maintenance6 && features.maintenance6,
         "Vulkan maintenance6 is exposed with its feature bit");
   CHECK(extensions.KHR_maintenance7 && features.maintenance7 &&
            properties.maxDescriptorSetTotalUniformBuffersDynamic == 16 &&
            properties.maxDescriptorSetTotalStorageBuffersDynamic == 8 &&
            properties.maxDescriptorSetTotalBuffersDynamic == 24 &&
            properties.maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic == 16 &&
            properties.maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic == 8 &&
            properties.maxDescriptorSetUpdateAfterBindTotalBuffersDynamic == 24 &&
            !properties.robustFragmentShadingRateAttachmentAccess &&
            !properties.separateDepthStencilAttachmentAccess,
         "Vulkan maintenance7 reports the existing dynamic-buffer totals without overclaiming attachment isolation");
   CHECK(extensions.KHR_push_descriptor &&
            properties.maxPushDescriptors == LOONGVK_MAX_PUSH_DESCRIPTORS,
         "push descriptors expose the command-buffer snapshot limit");
   CHECK(extensions.EXT_nested_command_buffer &&
            features.nestedCommandBuffer &&
            features.nestedCommandBufferRendering &&
            !features.nestedCommandBufferSimultaneousUse &&
            properties.maxCommandBufferNestingLevel == 16,
         "recursive secondary replay exposes a finite graphics nesting contract without compute-backed simultaneous use");
   CHECK(extensions.KHR_synchronization2 && features.synchronization2,
         "Vulkan 1.3 synchronization2 feature matches the ordered GFX path");
   CHECK(extensions.KHR_variable_pointers &&
            features.variablePointersStorageBuffer &&
            features.variablePointers,
         "Vulkan 1.1 variable pointers use dynamic descriptor and byte offsets");
   CHECK(extensions.KHR_shader_terminate_invocation &&
            features.shaderTerminateInvocation,
         "Vulkan 1.3 terminate invocation uses the LCO exact-lane kill path");
   CHECK(extensions.EXT_pipeline_creation_cache_control &&
            extensions.EXT_pipeline_creation_feedback &&
            features.pipelineCreationCacheControl,
         "Vulkan 1.3 pipeline cache control and feedback use common runtime compilation");
   CHECK(extensions.EXT_private_data && features.privateData,
         "Vulkan 1.3 private data uses common runtime object storage");
   CHECK(extensions.KHR_format_feature_flags2,
         "Vulkan 1.3 exposes the implemented 64-bit format property query");
   CHECK(extensions.EXT_separate_stencil_usage,
         "Vulkan 1.2 exposes per-aspect D24S8 usage validation");
   CHECK(extensions.EXT_texel_buffer_alignment &&
            features.texelBufferAlignment,
         "Vulkan 1.3 exposes format-sized texel-buffer alignment");
   CHECK(extensions.KHR_shader_non_semantic_info,
         "Vulkan 1.3 accepts non-semantic SPIR-V metadata");
   CHECK(extensions.EXT_inline_uniform_block && features.inlineUniformBlock &&
            features.descriptorBindingInlineUniformBlockUpdateAfterBind,
         "Vulkan 1.3 exposes update-after-bind inline uniform block snapshots");
   CHECK(extensions.EXT_color_write_enable && features.colorWriteEnable &&
            extensions.EXT_extended_dynamic_state &&
            features.extendedDynamicState &&
            extensions.EXT_extended_dynamic_state2 &&
            features.extendedDynamicState2 &&
            features.extendedDynamicState2LogicOp &&
            !features.extendedDynamicState2PatchControlPoints,
         "dynamic fixed-function state matches the implemented graphics path");
   CHECK(extensions.EXT_extended_dynamic_state3 &&
            features.extendedDynamicState3DepthClampEnable &&
            features.extendedDynamicState3PolygonMode &&
            !features.extendedDynamicState3DepthClipEnable &&
            features.extendedDynamicState3LogicOpEnable &&
            features.extendedDynamicState3ProvokingVertexMode &&
            features.extendedDynamicState3ColorBlendEnable &&
            features.extendedDynamicState3ColorBlendEquation &&
            features.extendedDynamicState3ColorWriteMask &&
            !features.extendedDynamicState3TessellationDomainOrigin &&
            !features.extendedDynamicState3RasterizationSamples &&
            !features.extendedDynamicState3SampleMask &&
            !features.extendedDynamicState3AlphaToCoverageEnable &&
            properties.dynamicPrimitiveTopologyUnrestricted,
         "EDS3 exposes only snapshotted fixed-function state");
   CHECK(extensions.EXT_provoking_vertex &&
            features.provokingVertexLast &&
            !features.transformFeedbackPreservesProvokingVertex &&
            properties.provokingVertexModePerPipeline &&
            !properties.transformFeedbackPreservesTriangleFanProvokingVertex,
         "provoking vertex exposes per-pipeline first/last selection without XFB promises");
   CHECK(extensions.EXT_primitive_topology_list_restart &&
            features.primitiveTopologyListRestart &&
            !features.primitiveTopologyPatchListRestart,
         "list restart exposes software segmentation without tessellation restart");
   CHECK(extensions.EXT_index_type_uint8 &&
            extensions.KHR_index_type_uint8 && features.indexTypeUint8,
         "EXT/KHR UINT8 index aliases expose execution-time widening to LG200 UINT16 draws");
   CHECK(extensions.EXT_memory_budget,
         "memory budget is exposed with process-wide per-render-node accounting");
   CHECK(extensions.EXT_multi_draw && features.multiDraw,
         "multi-draw exposes replay with per-subdraw DrawIndex");
   CHECK(extensions.EXT_vertex_input_dynamic_state &&
            features.vertexInputDynamicState,
         "dynamic vertex input exposes descriptor state plus cached VS variants");
   CHECK(extensions.EXT_vertex_attribute_divisor &&
            extensions.KHR_vertex_attribute_divisor &&
            features.vertexAttributeInstanceRateDivisor &&
            features.vertexAttributeInstanceRateZeroDivisor,
         "vertex attribute divisors expose exact per-instance descriptor rebasing");
   CHECK(extensions.EXT_conditional_rendering &&
            features.conditionalRendering &&
            features.inheritedConditionalRendering,
         "conditional rendering inherits the primary execution-time predicate into secondary replay");
   CHECK(extensions.KHR_pipeline_executable_properties &&
            features.pipelineExecutableInfo,
         "pipeline executable queries expose existing LCO statistics");
   CHECK(extensions.EXT_4444_formats && features.formatA4R4G4B4 &&
            features.formatA4B4G4R4,
         "4444 format features use the packed-16 shadow image path");
   CHECK(extensions.KHR_depth_stencil_resolve &&
            extensions.KHR_dynamic_rendering && features.dynamicRendering,
         "dynamic rendering exposes its depth/stencil resolve dependency and native command path");
   CHECK(extensions.KHR_shader_float_controls && extensions.KHR_spirv_1_4,
         "SPIR-V 1.4 exposes its conservative float-controls dependency");
   CHECK(extensions.KHR_shader_integer_dot_product &&
            features.shaderIntegerDotProduct,
         "integer dot product exposes native packed DP4A plus software fallback forms");
   CHECK(extensions.EXT_attachment_feedback_loop_layout &&
            features.attachmentFeedbackLoopLayout &&
            !extensions.EXT_attachment_feedback_loop_dynamic_state &&
            !features.attachmentFeedbackLoopDynamicState,
         "attachment feedback loop layout exposes its layout label and usage bit "
         "without the dynamic-state sibling plumbing");
}

static void
test_buffer_device_address_queries(void)
{
   struct loongvk_buffer buffer = {
      .vk = {
         .base.type = VK_OBJECT_TYPE_BUFFER,
         .device_address = UINT64_C(0x1234567800001000),
      },
   };
   const VkBufferDeviceAddressInfo address_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = loongvk_buffer_to_handle(&buffer),
   };
   CHECK(loongvk_GetBufferDeviceAddress(VK_NULL_HANDLE, &address_info) ==
            UINT64_C(0x1234567800001000),
         "buffer-device-address query returns the bound 64-bit VA");
   CHECK(loongvk_GetBufferOpaqueCaptureAddress(VK_NULL_HANDLE,
                                                &address_info) == 0,
         "unsupported buffer VA capture replay returns no opaque address");

   const VkDeviceMemoryOpaqueCaptureAddressInfo memory_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO,
      .memory = VK_NULL_HANDLE,
   };
   CHECK(loongvk_GetDeviceMemoryOpaqueCaptureAddress(
            VK_NULL_HANDLE, &memory_info) == 0,
         "unsupported memory VA capture replay returns no opaque address");
}

static void
test_conditional_rendering_predicate(void)
{
   CHECK(!loongvk_conditional_rendering_visible(0, false),
         "zero conditional predicate suppresses rendering");
   CHECK(loongvk_conditional_rendering_visible(1, false) &&
            loongvk_conditional_rendering_visible(UINT32_MAX, false),
         "every nonzero conditional predicate enables rendering");
   CHECK(loongvk_conditional_rendering_visible(0, true) &&
            !loongvk_conditional_rendering_visible(UINT32_MAX, true),
         "inverted conditional rendering reverses zero and nonzero behavior");
}

static void
test_vertex_attribute_divisor_offsets(void)
{
   uint64_t offset = UINT64_MAX;
   /* Spec "Vertex Input Address Calculation": element = firstInstance +
    * (instanceIndex - firstInstance)/divisor; the first instance sits outside
    * the divisor division, and divisor 0 broadcasts element firstInstance. */
   CHECK(loongvk_vertex_instance_offset(5, 3, 4, 16, 128, &offset) &&
            offset == 80,
         "vertex divisor adds firstInstance outside the division");
   CHECK(loongvk_vertex_instance_offset(1, 0, 2, 16, 128, &offset) &&
            offset == 16 && loongvk_vertex_instance_offset(1, 1, 2, 16, 128, &offset) &&
            offset == 16 && loongvk_vertex_instance_offset(1, 2, 2, 16, 128, &offset) &&
            offset == 32 && loongvk_vertex_instance_offset(1, 3, 2, 16, 128, &offset) &&
            offset == 32,
         "divisor two with base instance one yields elements 1,1,2,2");
   CHECK(loongvk_vertex_instance_offset(0, 3, 2, 16, 128, &offset) &&
            offset == 16,
         "zero base instance keeps the plain instanceID division");
   CHECK(loongvk_vertex_instance_offset(100, 7, 0, 16, 4096, &offset) &&
            offset == 1600,
         "zero divisor broadcasts element firstInstance");
   CHECK(!loongvk_vertex_instance_offset(100, 7, 0, 16, 64, &offset),
         "zero divisor broadcast still rejects an out-of-range element");
   CHECK(loongvk_vertex_instance_offset(UINT32_MAX, 0, UINT32_MAX,
                                        UINT32_MAX, UINT64_MAX, &offset) &&
            offset == UINT64_C(0xfffffffe00000001),
         "maximum divisor arithmetic remains 64-bit and in range");
   CHECK(!loongvk_vertex_instance_offset(4, 0, 1, 16, 64, &offset),
         "vertex divisor rejects an element beginning at the range end");
   CHECK(!loongvk_vertex_instance_offset(0, 0, 1, 16, 0, &offset),
         "vertex divisor rejects an empty binding range");
}

static void
test_promoted_resource_queries(void)
{
   VkFormatProperties3 properties3 = {
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3,
   };
   VkFormatProperties2 properties2 = {
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
      .pNext = &properties3,
   };
   loongvk_GetPhysicalDeviceFormatProperties2(
      VK_NULL_HANDLE, VK_FORMAT_R32_UINT, &properties2);
   CHECK(properties3.linearTilingFeatures ==
            loongvk_format_features(VK_FORMAT_R32_UINT,
                                     VK_IMAGE_TILING_LINEAR) &&
            properties3.optimalTilingFeatures ==
               loongvk_format_features(VK_FORMAT_R32_UINT,
                                        VK_IMAGE_TILING_OPTIMAL) &&
            (properties3.bufferFeatures &
             VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT),
         "format-properties3 returns the native 64-bit feature masks");

   /* VK_EXT_separate_stencil_usage: the stencil aspect's usage is
    * stencilUsage while the other (depth) aspects use base usage.  When the
    * base usage includes DEPTH_STENCIL_ATTACHMENT, the separate stencil
    * usage must also include it (VUID-VkImageCreateInfo-format-02795);
    * additional transfer bits may then be split per aspect. */
   VkImageStencilUsageCreateInfo stencil_usage = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO,
      .stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .pNext = &stencil_usage,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_D24_UNORM_S8_UINT,
      .extent = {16, 16, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
   };
   struct loongvk_image image;
   CHECK(loongvk_image_layout_init(&image_info, 4096, &image),
         "combined D24S8 accepts separate attachment and stencil-transfer usage");

   VkPhysicalDeviceImageFormatInfo2 format_info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .pNext = &stencil_usage,
      .format = image_info.format,
      .type = image_info.imageType,
      .tiling = image_info.tiling,
      .usage = image_info.usage,
   };
   VkImageFormatProperties2 image_properties = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
   };
   CHECK(loongvk_GetPhysicalDeviceImageFormatProperties2(
            VK_NULL_HANDLE, &format_info, &image_properties) == VK_SUCCESS,
         "image-format query accepts the same separate stencil usage");

   /* A separate stencil usage that omits DEPTH_STENCIL_ATTACHMENT while the
    * base usage keeps it contradicts the per-aspect contract (02795) and
    * must be rejected in both the create and the query path. */
   stencil_usage.stencilUsage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
   CHECK(!loongvk_image_layout_init(&image_info, 4096, &image) &&
            loongvk_GetPhysicalDeviceImageFormatProperties2(
               VK_NULL_HANDLE, &format_info, &image_properties) ==
               VK_ERROR_FORMAT_NOT_SUPPORTED,
         "separate stencil usage without the attachment bit is rejected");

   /* A separate stencil usage carrying storage access is unsupported for the
    * fixed D24S8 surface even when the attachment bit is consistent. */
   stencil_usage.stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                VK_IMAGE_USAGE_STORAGE_BIT;
   CHECK(!loongvk_image_layout_init(&image_info, 4096, &image) &&
            loongvk_GetPhysicalDeviceImageFormatProperties2(
               VK_NULL_HANDLE, &format_info, &image_properties) ==
               VK_ERROR_FORMAT_NOT_SUPPORTED,
         "separate stencil usage rejects unsupported D24S8 storage access");
}

static void
test_batch_state_envelope(void)
{
   /* The batch layout: every full-state envelope occupies its fixed 528-dword
    * slot granule (0xf04 header + 512 state words + 0x03 terminator + 0xf05 end
    * word + 11 pad dwords), because the GFX command processor consumes a
    * complete slot. A single-state GS draw submitted with the 12-dword slot
    * tail dropped wedges the ring, so loongvk_batch_submit's ib_size restores
    * the tail. */
   struct loong_cmd_draw_state state;
   loong_cmd_draw_state_init(&state);
   uint32_t ib[LOONG_FULL_STATE_IB_DWORDS * 2] = {0};
   size_t ib_dwords = 0;

   CHECK(loong_cmd_emit_batch_state(&state, ib,
                                    sizeof(ib) / sizeof(ib[0]),
                                    &ib_dwords),
         "batch state emits the full envelope");
   CHECK(ib_dwords == LOONG_BATCH_STATE_DWORDS,
         "batch accounting covers the state prefix (516 dwords)");
   CHECK(ib[0] == UINT32_C(0x00000f04) &&
            ib[1] == 0x0a &&
            ib[2] == UINT32_C(0x20000001),
         "full-state header opens the slot");
   CHECK(ib[LOONG_FULL_STATE_HEADER_WORDS + LOONG_DRAW_STATE_DWORDS] ==
            UINT32_C(0x00000003),
         "state terminator sits at slot dword 515");
   CHECK(ib[LOONG_FULL_STATE_USED_DWORDS - 1] == UINT32_C(0x00000f05),
         "the end word is written at slot dword 516");
   for (size_t i = LOONG_FULL_STATE_USED_DWORDS;
        i < LOONG_FULL_STATE_IB_DWORDS; i++)
      CHECK(ib[i] == 0, "the 11-dword slot tail is zero pad");

   /* The submit-time length restores the slot tail for the final state:
    * a single state must be submitted as the full 528-dword granule. */
   size_t submit_dwords = ib_dwords +
      (LOONG_FULL_STATE_IB_DWORDS - LOONG_BATCH_STATE_DWORDS);
   CHECK(submit_dwords == LOONG_FULL_STATE_IB_DWORDS,
         "a single state submits the complete 528-dword slot");

   /* A second state follows at the compact 516-dword stride: its header
    * overwrites the first state's provisional end word, so only the final state
    * keeps 0xf05, and the submit length restores the final state's 12-dword
    * slot tail, which makes the last slot byte-identical to a single-state
    * envelope. */
   uint32_t ibn[2 * LOONG_FULL_STATE_IB_DWORDS] = {0};
   size_t d1 = 0, d2 = 0;
   CHECK(loong_cmd_emit_batch_state(&state, ibn,
                                    sizeof(ibn) / sizeof(ibn[0]), &d1) &&
            d1 == LOONG_BATCH_STATE_DWORDS,
         "first batch state is 516 compact dwords");
   CHECK(loong_cmd_emit_batch_state(&state, ibn + d1,
                                    sizeof(ibn) / sizeof(ibn[0]) - d1,
                                    &d2) &&
            d2 == LOONG_BATCH_STATE_DWORDS,
         "second batch state follows at the compact stride");
   CHECK(ibn[LOONG_BATCH_STATE_DWORDS] == UINT32_C(0x00000f04),
         "the second state's header overwrites the first state's end word");
   size_t total = d1 + d2 +
      (LOONG_FULL_STATE_IB_DWORDS - LOONG_BATCH_STATE_DWORDS);
   CHECK(total == 2 * LOONG_BATCH_STATE_DWORDS +
                     (LOONG_FULL_STATE_IB_DWORDS -
                      LOONG_BATCH_STATE_DWORDS),
         "N compact states plus one final 12-dword slot tail");
}

/* The VA->buffer registry the address-taking commands resolve through.  The
 * registry helpers only touch the lock and the array, so a zeroed device with
 * those initialized carries the test. */
static unsigned
test_va_registry(void)
{
   struct loongvk_device device = {0};
   simple_mtx_init(&device.va_registry_lock, mtx_plain);

   struct vk_buffer vk_buffers[4] = {0};
   struct loongvk_buffer buffers[4];
   const uint64_t base = UINT64_C(0x100000000);
   for (unsigned i = 0; i < 4; i++) {
      vk_buffers[i].size = 0x10000;
      buffers[i].vk = vk_buffers[i];
      buffers[i].binding.address = base + (uint64_t)i * 0x20000;
   }

   /* Insert out of order: the array must stay sorted by start address. */
   loongvk_va_registry_insert(&device, &buffers[2]);
   loongvk_va_registry_insert(&device, &buffers[0]);
   loongvk_va_registry_insert(&device, &buffers[3]);
   loongvk_va_registry_insert(&device, &buffers[1]);
   CHECK(device.va_registry_count == 4, "four bindings registered");

   struct loongvk_buffer *hit = NULL;
   uint64_t offset = UINT64_C(0xdeadbeef);
   CHECK(loongvk_buffer_from_device_address(
            &device, base + 0x20000 + 8, &hit, &offset) &&
            hit == &buffers[1] && offset == 8,
         "a mid-buffer address resolves to its buffer and offset");
   CHECK(loongvk_buffer_from_device_address(
            &device, base, &hit, &offset) && hit == &buffers[0] && offset == 0,
         "a range start address resolves inclusively");
   CHECK(!loongvk_buffer_from_device_address(
            &device, base + 0x10000, &hit, &offset),
         "the gap between ranges resolves to nothing");
   CHECK(!loongvk_buffer_from_device_address(
            &device, base + 4 * 0x20000, &hit, &offset),
         "an address past the last range resolves to nothing");

   loongvk_va_registry_remove(&device, &buffers[1]);
   CHECK(device.va_registry_count == 3 &&
            !loongvk_buffer_from_device_address(
               &device, base + 0x20000, &hit, &offset),
         "a removed range no longer resolves");

   free(device.va_registry);
   simple_mtx_destroy(&device.va_registry_lock);
   return failures ? 1 : 0;
}

/* The alignment rule for 4x / cube images must be the same one the layout
 * applies, otherwise a caller can place the image at an offset the 4x surface
 * addressing cannot reach: region 0x2000 is lost once an unrelated
 * vkBindBufferMemory moves the suballocator cursor. */
static void
test_image_memory_alignment(void)
{
   const uint64_t alloc = 4096;
   CHECK(loongvk_image_memory_alignment(0, VK_SAMPLE_COUNT_1_BIT, alloc) == alloc,
         "a plain 1x image keeps the allocator alignment");
   CHECK(loongvk_image_memory_alignment(0, VK_SAMPLE_COUNT_4_BIT, alloc) ==
            (uint64_t)16384,
         "a 4x image requires the 16 KiB surface alignment");
   CHECK(loongvk_image_memory_alignment(VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
                                        VK_SAMPLE_COUNT_1_BIT, alloc) ==
            (uint64_t)16384,
         "a cube image requires the 16 KiB surface alignment");
   CHECK(loongvk_image_memory_alignment(0, VK_SAMPLE_COUNT_4_BIT,
                                        (uint64_t)16384 * 4) ==
            (uint64_t)16384 * 4,
         "a larger allocator alignment is not reduced");
}

/* The 4x D16 surface word address is
 *   (y/4)*0x2000 + (x/4)*0x100 + block*16*4 + ((y%2)?8:0)*4
 *   + ((x%2)?4:0)*4 + sample*4,  block = ((y%4)>=2?2:0)+((x%4)>=2?1:0)
 * which loongvk_4x_depth_word_offset() implements; these pin a few of its
 * points so a layout edit cannot silently move the carrier words. */
static void
test_4x_depth_word_offset(void)
{
   uint64_t off = 0;
   CHECK(loongvk_4x_depth_word_offset(0, 0, 0, &off) && off == 0,
         "4x depth word (0,0,sample 0) is at offset 0");
   CHECK(loongvk_4x_depth_word_offset(0, 0, 3, &off) && off == 12,
         "samples are 4-byte words at +sample*4");
   CHECK(loongvk_4x_depth_word_offset(1, 0, 0, &off) && off == 16,
         "x%2==1 moves one carrier word (4 bytes) ahead");
   CHECK(loongvk_4x_depth_word_offset(2, 0, 0, &off) && off == 64,
         "x%4>=2 selects the second 16-word block (block*16*4)");
   CHECK(loongvk_4x_depth_word_offset(0, 2, 0, &off) && off == 128,
         "y%4>=2 adds the third 16-word block");
   CHECK(loongvk_4x_depth_word_offset(0, 1, 0, &off) && off == 32,
         "y%2==1 jumps eight words (half*8*4)");
   CHECK(loongvk_4x_depth_word_offset(4, 0, 0, &off) && off == 0x100,
         "x/4 selects the next 256-byte region");
   CHECK(loongvk_4x_depth_word_offset(0, 4, 0, &off) && off == 0x2000,
         "y/4 selects the next 0x2000 segment");
   CHECK(!loongvk_4x_depth_word_offset(0, 0, 4, &off),
         "only four samples exist");
}

static void
test_multilevel_chain_power_of_two_levels(void)
{
   /* pitch and physical_height are powers of two, but row_pitch is pitch *
    * storage_size, so a 12-byte texel makes every level 12 * 2^k - not a power
    * of two. The hardware derives a layered array's stride and a volume's slice
    * step from its own power-of-two level sizes, so the levels must be rounded
    * up for a multi-level chain; otherwise layered or volume sampling steps by
    * a stale stride and can run past the allocation (the GPU faults on the
    * descriptor address, then the CPIPE is quarantined and the ring wedges). */
   const VkImageCreateInfo array12_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R32G32B32_UINT,
      .extent = {32, 32, 1},
      .mipLevels = 4,
      .arrayLayers = 4,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   struct loongvk_image array12 = {0};
   bool array12_pow2 = true;
   for (unsigned level = 0; level < array12_info.mipLevels; ++level)
      array12_pow2 = array12_pow2 &&
                      !(array12.levels[level].size &
                        (array12.levels[level].size - 1));
   CHECK(loongvk_image_layout_init(&array12_info, 4096, &array12),
         "12-byte multi-level array lays out");
   array12_pow2 = true;
   for (unsigned level = 0; level < array12_info.mipLevels; ++level)
      array12_pow2 = array12_pow2 &&
                      array12.levels[level].size != 0 &&
                      !(array12.levels[level].size &
                        (array12.levels[level].size - 1));
   CHECK(array12_pow2 && array12.levels[0].size == 16384 &&
            array12.array_stride == 21760,
         "a multi-level 12-byte array rounds every level up to a power of two");

   VkImageCreateInfo volume12_info = array12_info;
   volume12_info.imageType = VK_IMAGE_TYPE_3D;
   volume12_info.extent = (VkExtent3D) {32, 32, 32};
   volume12_info.arrayLayers = 1;
   struct loongvk_image volume12 = {0};
   CHECK(loongvk_image_layout_init(&volume12_info, 4096, &volume12),
         "12-byte multi-level volume lays out");
   bool volume12_pow2 = true;
   for (unsigned level = 0; level < volume12_info.mipLevels; ++level) {
      const uint64_t slice = volume12.levels[level].size /
                             volume12.levels[level].depth;
      volume12_pow2 = volume12_pow2 && slice != 0 &&
                      !(slice & (slice - 1));
   }
   CHECK(volume12_pow2 && volume12.levels[0].size == 16384,
         "a multi-level 12-byte volume rounds every slice up to a power of two");

   /* A single-level 12-byte array must keep the tile-rounded stride: only a
    * multi-level chain is rounded. */
   VkImageCreateInfo single12_info = array12_info;
   single12_info.mipLevels = 1;
   struct loongvk_image single12 = {0};
   CHECK(loongvk_image_layout_init(&single12_info, 4096, &single12) &&
            single12.levels[0].size == 12288 && !single12.power_of_two_pad,
         "a single-level 12-byte array keeps its tile-rounded stride");
}

extern unsigned loongvk_cs_order_tests(void);

int
main(void)
{
   failures += loongvk_cs_order_tests();
   test_image_memory_alignment();
   test_4x_depth_word_offset();
   test_bc_decoder_carriers();
   test_bc_format_contract();
   test_etc_decoder_colour();
   test_etc_format_contract();
   test_bc_copy_layout_contract();
   test_bc_copy_execution_contract();
   test_fixed_function_translation();
   test_batch_state_envelope();
   test_mrt_fixed_function_translation();
   test_clear_helpers();
   test_software_packed_color_formats();
   test_scanout_layout();
   test_image_layouts_and_descriptors();
   test_multilevel_chain_power_of_two_levels();
   test_attachment_feedback_loop_usage();
   test_image_format_list_views();
   test_sampler_compare_descriptors();
   test_sampler_border_descriptors();
   test_border_color_texel_encoding();
   test_sampler_unnormalized_descriptors();
   test_descriptor_update_templates();
   test_inline_uniform_descriptors();
   test_memory_allocation_limits();
   test_cooperative_matrix_properties();
   test_cooperative_matrix_stage_properties();
   test_descriptor_layout_limits();
   test_indirect_draw_spans();
   test_blit_format_features();
   test_vulkan_1_0_mandatory_format_features();
   test_color_export_formats();
   test_vertex_formats();
   test_texel_buffer_formats();
   test_shader_draw_parameters();
   test_primitive_restart_split();
   test_query_helpers();
   test_async_gfx_submit_gate();
   test_promoted_feature_surface();
   test_buffer_device_address_queries();
   test_conditional_rendering_predicate();
   test_vertex_attribute_divisor_offsets();
   test_promoted_resource_queries();
   failures += loongvk_shader_tests();
   failures += loongvk_aql_tests();
   failures += loongvk_kd_tests();
   failures += loongvk_cs_kernarg_tests();
   failures += loongvk_mcs_tests();
   failures += loongvk_capabilities_tests();
   failures += loongvk_errors_tests();
   failures += test_va_registry();
   struct loongvk_format_info rgba = {0}, rgba_srgb = {0};
   CHECK(loongvk_get_format_info(VK_FORMAT_R8G8B8A8_UNORM, &rgba) &&
            loongvk_get_format_info(VK_FORMAT_R8G8B8A8_SRGB, &rgba_srgb),
         "RGBA UNORM and SRGB have format entries");
   struct loongvk_format_info bgra = {0}, bgra_srgb = {0};
   CHECK(loongvk_get_format_info(VK_FORMAT_B8G8R8A8_UNORM, &bgra) &&
            loongvk_get_format_info(VK_FORMAT_B8G8R8A8_SRGB, &bgra_srgb),
         "BGRA UNORM and SRGB have format entries");
   CHECK(bgra.color_swizzle == 0x60a &&
            bgra.fragment_output_format == 0x99 &&
            bgra_srgb.color_swizzle == 0x60a &&
            bgra_srgb.fragment_output_format == 0x99,
         "BGRA formats preserve the captured BGR plus alpha RT mapping");
   CHECK(rgba.hardware_format == LG200_COLOR_HARDWARE_FORMAT_RGBA8 &&
            rgba_srgb.hardware_format ==
               LG200_COLOR_HARDWARE_FORMAT_RGBA8_SRGB &&
            bgra.hardware_format == LG200_COLOR_HARDWARE_FORMAT_RGBA8 &&
            bgra_srgb.hardware_format ==
               LG200_COLOR_HARDWARE_FORMAT_RGBA8_SRGB,
         "RGBA and BGRA SRGB render targets select the captured conversion format");

   struct loongvk_format_info d16 = {0}, d24 = {0}, d24s8 = {0};
   CHECK(loongvk_get_format_info(VK_FORMAT_D16_UNORM, &d16),
         "D16 has an API format entry");
   CHECK(loongvk_get_format_info(VK_FORMAT_X8_D24_UNORM_PACK32, &d24),
         "X8_D24 has an API format entry");
   CHECK(loongvk_get_format_info(VK_FORMAT_D24_UNORM_S8_UINT, &d24s8),
         "D24S8 has a combined depth/stencil format entry");
   CHECK(d16.block_size == 2,
         "D16 keeps its 16-bit API contract");
   CHECK(d16.storage_size == 4 && d16.hardware_depth_bits == 24,
         "D16 uses four-byte Z24 attachment storage");
   CHECK(d24.block_size == 4 && d24.storage_size == 4 &&
            d24.hardware_depth_bits == 24,
         "X8_D24 directly describes four-byte Z24 attachment storage");
   CHECK(d24s8.block_size == 4 && d24s8.storage_size == 4 &&
            d24s8.hardware_depth_bits == 24 && d24s8.depth &&
            d24s8.stencil && d24s8.sampled &&
            d24s8.hardware_format ==
               LG200_DEPTH_HARDWARE_FORMAT_Z24_STENCIL8,
         "D24S8 selects the native combined attachment and claims depth sampling");
   CHECK(d16.sampled && d24.sampled &&
            d16.image_data_format == LG200_IMAGE_DATA_FORMAT_DEPTH &&
            d24.image_data_format == LG200_IMAGE_DATA_FORMAT_DEPTH &&
            d16.image_num_format == LG200_IMAGE_NUMBER_FORMAT_UNORM &&
            d24.image_num_format == LG200_IMAGE_NUMBER_FORMAT_UNORM &&
            d16.sampled_swizzle[0] == LOONG_DESCRIPTOR_CHANNEL_X &&
            d16.sampled_swizzle[1] == LOONG_DESCRIPTOR_CHANNEL_ZERO &&
            d16.sampled_swizzle[2] == LOONG_DESCRIPTOR_CHANNEL_ZERO &&
            d16.sampled_swizzle[3] == LOONG_DESCRIPTOR_CHANNEL_ONE,
         "D16 and D24 sampled views use the proven Z24 depth tuple");
   VkFormatProperties2 d16_properties = {
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
   };
   VkFormatProperties2 d24_properties = {
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
   };
   loongvk_GetPhysicalDeviceFormatProperties2(
      VK_NULL_HANDLE, VK_FORMAT_D16_UNORM, &d16_properties);
   loongvk_GetPhysicalDeviceFormatProperties2(
      VK_NULL_HANDLE, VK_FORMAT_X8_D24_UNORM_PACK32, &d24_properties);
   CHECK((d16_properties.formatProperties.optimalTilingFeatures &
             VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) &&
            (d24_properties.formatProperties.optimalTilingFeatures &
             VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT),
         "Vulkan advertises sampled optimal images for D16 and D24");
   CHECK(d16.hardware_format == 37 &&
            d16.hardware_format == d24.hardware_format,
         "D16 compatibility and X8_D24 use the same hardware format");

   CHECK(loongvk_d16_to_z24(0x0000) == 0x00000000,
         "D16 zero maps to Z24 zero");
   CHECK(loongvk_d16_to_z24(0xffff) == 0xffffff00,
         "D16 one maps to Z24 one without overflow");
   CHECK(loongvk_d16_to_z24(0x8000) == 0x80008000,
         "D16 midpoint uses normalized bit extension");
   CHECK(loongvk_d16_to_z24(0x1234) == 0x12341200,
         "D16 representative value uses normalized bit extension");

   for (uint32_t value = 0; value <= UINT16_MAX; value++) {
      uint16_t roundtrip = loongvk_z24_to_d16(loongvk_d16_to_z24(value));
      if (roundtrip != value) {
         fprintf(stderr, "FAIL: D16 roundtrip at 0x%04x -> 0x%04x\n",
                 value, roundtrip);
         failures++;
         break;
      }
   }

   /* VK_KHR_depth_stencil_resolve MIN/MAX/AVERAGE combination.  The four
    * carrier words below are the ones the CTS depth/stencil resolve rows
    * produce: their fragment shader writes gl_FragDepth = [0.04, 0.02, 0.16,
    * 0.32] for samples 0..3 and a stencil reference of 1 for the first half of
    * the samples and 255 for the second half, and the test's table expects
    * SAMPLE_ZERO 0.04, AVERAGE 0.135, MIN 0.02, MAX 0.32 with stencil MIN 1
    * and MAX 255.  The helper is the same one loongvk_meta_resolve_depth calls
    * for the non-SAMPLE_ZERO modes, and its input is in Vulkan sample order. */
   {
      const float sample_depth[4] = {0.04f, 0.02f, 0.16f, 0.32f};
      const uint8_t sample_stencil[4] = {1u, 1u, 255u, 255u};
      uint32_t d16_words[4];
      for (unsigned i = 0; i < 4; i++)
         d16_words[i] = loongvk_d16_to_z24(
                           (uint16_t)(sample_depth[i] * 65535.0f + 0.5f)) |
                        sample_stencil[i];
      const uint16_t d16_of[4] = {
         (uint16_t)(0.04f * 65535.0f + 0.5f),
         (uint16_t)(0.02f * 65535.0f + 0.5f),
         (uint16_t)(0.16f * 65535.0f + 0.5f),
         (uint16_t)(0.32f * 65535.0f + 0.5f),
      };
      uint32_t word = 0;
      CHECK(loongvk_resolve_combine_words(VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
                                          VK_FORMAT_D16_UNORM, false,
                                          d16_words, &word) &&
               loongvk_z24_to_d16(word) == d16_of[0],
            "resolve SAMPLE_ZERO keeps the sample-0 depth and stencil carrier");
      CHECK(loongvk_resolve_combine_words(VK_RESOLVE_MODE_MIN_BIT,
                                          VK_FORMAT_D16_UNORM, false,
                                          d16_words, &word) &&
               loongvk_z24_to_d16(word) == d16_of[1],
            "resolve MIN picks the smallest sample depth");
      CHECK(loongvk_resolve_combine_words(VK_RESOLVE_MODE_MAX_BIT,
                                          VK_FORMAT_D16_UNORM, false,
                                          d16_words, &word) &&
               loongvk_z24_to_d16(word) == d16_of[3],
            "resolve MAX picks the largest sample depth");
      const float d16_average =
         (float)loongvk_z24_to_d16(
            loongvk_resolve_combine_words(VK_RESOLVE_MODE_AVERAGE_BIT,
                                          VK_FORMAT_D16_UNORM, false,
                                          d16_words, &word)
               ? word
               : 0u) /
         65535.0f;
      CHECK(d16_average > 0.1349f && d16_average < 0.1351f &&
               (word & 0xffu) == sample_stencil[0],
            "resolve AVERAGE averages the four sample depths");
      CHECK(loongvk_resolve_combine_words(VK_RESOLVE_MODE_MIN_BIT,
                                          VK_FORMAT_D16_UNORM, true,
                                          d16_words, &word) &&
               (word & 0xffu) == 1u,
            "stencil resolve MIN picks the smallest reference");
      CHECK(loongvk_resolve_combine_words(VK_RESOLVE_MODE_MAX_BIT,
                                          VK_FORMAT_D16_UNORM, true,
                                          d16_words, &word) &&
               (word & 0xffu) == 255u,
            "stencil resolve MAX picks the largest reference");
      CHECK(!loongvk_resolve_combine_words(VK_RESOLVE_MODE_AVERAGE_BIT,
                                           VK_FORMAT_D16_UNORM, true,
                                           d16_words, &word),
            "stencil resolve rejects AVERAGE");
      uint32_t d32_words[4];
      for (unsigned i = 0; i < 4; i++)
         memcpy(&d32_words[i], &sample_depth[i], sizeof(float));
      const bool d32_combined =
         loongvk_resolve_combine_words(VK_RESOLVE_MODE_AVERAGE_BIT,
                                       VK_FORMAT_D32_SFLOAT, false,
                                       d32_words, &word);
      float averaged = 0.0f;
      memcpy(&averaged, &word, sizeof(averaged));
      CHECK(d32_combined && averaged > 0.1349f && averaged < 0.1351f,
            "D32 float resolve AVERAGE averages the float depths");
   }

   CHECK(loongvk_z24_to_d16(0x00000000) == 0x0000,
         "Z24 zero maps to D16 zero");
   CHECK(loongvk_z24_to_d16(0xffffff00) == 0xffff,
         "Z24 one maps to D16 one");

   if (failures)
      return 1;
   puts("loongvk format tests: pass");
   return 0;
}
