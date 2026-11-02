/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * BC block-format support.  The LG200 texture unit decodes RGTC (and RGB9_E5)
 * natively; S3TC has no hardware format and is CPU-decompressed instead.  BC
 * images therefore upload as compressed blocks and store decoded carrier
 * pixels, RGBA8 or RGBA16F for BC6H.
 */

#include "loongvk_private.h"

#include "util/format/u_format.h"
#include "util/format/u_format_bptc.h"
#include "util/format/u_format_rgtc.h"
#include "util/format/u_format_s3tc.h"
#include "util/format/format_utils.h"
#include "util/half_float.h"

bool
loongvk_format_is_cpu_decompressed(VkFormat format)
{
   struct loongvk_format_info info;
   return loongvk_get_format_info(format, &info) && info.cpu_decompressed;
}

VkFormat
loongvk_bc_carrier_format(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
   case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
   case VK_FORMAT_BC2_SRGB_BLOCK:
   case VK_FORMAT_BC3_SRGB_BLOCK:
   case VK_FORMAT_BC7_SRGB_BLOCK:
      return VK_FORMAT_R8G8B8A8_SRGB;
   case VK_FORMAT_BC4_SNORM_BLOCK:
   case VK_FORMAT_BC5_SNORM_BLOCK:
      return VK_FORMAT_R8G8B8A8_SNORM;
   case VK_FORMAT_BC6H_UFLOAT_BLOCK:
   case VK_FORMAT_BC6H_SFLOAT_BLOCK:
      return VK_FORMAT_R16G16B16A16_SFLOAT;
   /* ETC2/EAC share the RGBA8 carrier; the sRGB and signed EAC families need
    * the matching carrier interpretation so the sampled number format and
    * the decode agree. */
   case VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK:
      return VK_FORMAT_R8G8B8A8_SRGB;
   case VK_FORMAT_EAC_R11_SNORM_BLOCK:
   case VK_FORMAT_EAC_R11G11_SNORM_BLOCK:
      return VK_FORMAT_R8G8B8A8_SNORM;
   default:
      return loongvk_format_is_cpu_decompressed(format)
                ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_UNDEFINED;
   }
}

typedef void (*bc_unpack_fn)(uint8_t *restrict dst_row, unsigned dst_stride,
                             const uint8_t *restrict src_row,
                             unsigned src_stride, unsigned width,
                             unsigned height);

static bc_unpack_fn
loongvk_bc_unpack(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
      return util_format_dxt1_rgb_unpack_rgba_8unorm;
   case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
      return util_format_dxt1_rgba_unpack_rgba_8unorm;
   case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
      return util_format_dxt1_rgb_unpack_rgba_8unorm;
   case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
      return util_format_dxt1_rgba_unpack_rgba_8unorm;
   case VK_FORMAT_BC2_UNORM_BLOCK:
   case VK_FORMAT_BC2_SRGB_BLOCK:
      return util_format_dxt3_rgba_unpack_rgba_8unorm;
   case VK_FORMAT_BC3_UNORM_BLOCK:
   case VK_FORMAT_BC3_SRGB_BLOCK:
      return util_format_dxt5_rgba_unpack_rgba_8unorm;
   case VK_FORMAT_BC4_UNORM_BLOCK:
      return util_format_rgtc1_unorm_unpack_rgba_8unorm;
   case VK_FORMAT_BC5_UNORM_BLOCK:
      return util_format_rgtc2_unorm_unpack_rgba_8unorm;
   case VK_FORMAT_BC7_UNORM_BLOCK:
      return util_format_bptc_rgba_unorm_unpack_rgba_8unorm;
   case VK_FORMAT_BC7_SRGB_BLOCK:
      return util_format_bptc_srgba_unpack_rgba_8unorm;
   default:
      return NULL;
   }
}

typedef void (*bc_float_unpack_fn)(void *restrict dst_row,
                                   unsigned dst_stride,
                                   const uint8_t *restrict src_row,
                                   unsigned src_stride, unsigned width,
                                   unsigned height);

static bool
loongvk_bc_decode_float(VkFormat format, const uint8_t *src,
                        uint32_t src_stride, uint8_t *dst,
                        uint32_t dst_stride_bytes, uint32_t width,
                        uint32_t height)
{
   bc_float_unpack_fn unpack;
   const bool half_carrier = format == VK_FORMAT_BC6H_UFLOAT_BLOCK ||
                             format == VK_FORMAT_BC6H_SFLOAT_BLOCK;
   switch (format) {
   case VK_FORMAT_BC4_SNORM_BLOCK:
      unpack = util_format_rgtc1_snorm_unpack_rgba_float;
      break;
   case VK_FORMAT_BC5_SNORM_BLOCK:
      unpack = util_format_rgtc2_snorm_unpack_rgba_float;
      break;
   case VK_FORMAT_BC6H_UFLOAT_BLOCK:
      unpack = util_format_bptc_rgb_ufloat_unpack_rgba_float;
      break;
   case VK_FORMAT_BC6H_SFLOAT_BLOCK:
      unpack = util_format_bptc_rgb_float_unpack_rgba_float;
      break;
   default:
      return false;
   }

   size_t pixel_count, component_count, float_bytes;
   if (__builtin_mul_overflow((size_t)width, (size_t)height, &pixel_count) ||
       __builtin_mul_overflow(pixel_count, 4u, &component_count) ||
       __builtin_mul_overflow(component_count, sizeof(float), &float_bytes))
      return false;
   float *rgba = malloc(float_bytes);
   if (!rgba)
      return false;
   unpack(rgba, width * 4u * sizeof(float), src, src_stride, width, height);

   for (uint32_t y = 0; y < height; y++) {
      uint8_t *dst_row = dst + (size_t)y * dst_stride_bytes;
      const float *src_row = rgba + (size_t)y * width * 4u;
      for (uint32_t x = 0; x < width; x++) {
         for (unsigned c = 0; c < 4; c++) {
            if (half_carrier) {
               const uint16_t value = _mesa_float_to_half(src_row[x * 4u + c]);
               memcpy(dst_row + (size_t)x * 8u + c * sizeof(value), &value,
                      sizeof(value));
            } else {
               dst_row[x * 4u + c] =
                  (uint8_t)(int8_t)_mesa_float_to_snorm(src_row[x * 4u + c], 8);
            }
         }
      }
   }
   free(rgba);
   return true;
}

bool
loongvk_bc_decode(VkFormat format, const uint8_t *src, uint32_t src_stride,
                  uint8_t *dst, uint32_t dst_stride_bytes,
                  uint32_t width, uint32_t height)
{
   const bc_unpack_fn unpack = loongvk_bc_unpack(format);
   if (!src || !dst || !width || !height)
      return false;
   if (unpack) {
      unpack(dst, dst_stride_bytes, src, src_stride, width, height);
      return true;
   }
   if (loongvk_bc_decode_float(format, src, src_stride, dst, dst_stride_bytes,
                               width, height))
      return true;
   /* ETC2/EAC have no util/format unpack in this tree (u_format_etc.c only
    * exposes ETC1), so they decode through loongvk_etc.c into the same RGBA8
    * carrier the BC formats use. */
   return loongvk_etc_decode(format, src, src_stride, dst, dst_stride_bytes,
                             width, height);
}
