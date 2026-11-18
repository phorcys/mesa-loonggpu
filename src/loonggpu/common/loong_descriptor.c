/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loong_descriptor.h"
#include "lg200_cmd_pack.h"

#include "util/macros.h"
#include "util/format/format_utils.h"
#include "util/half_float.h"
#include "util/u_math.h"

#include <math.h>
#include <string.h>

static bool
loong_vertex_number_format(enum pipe_format format, uint8_t *number_format)
{
   switch (format) {
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_R8_UNORM:
   case PIPE_FORMAT_R8G8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R16_UNORM:
   case PIPE_FORMAT_R16G16_UNORM:
   case PIPE_FORMAT_R16G16B16A16_UNORM:
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_B10G10R10A2_UNORM:
      *number_format = LOONG_BUFFER_NUMBER_FORMAT_UNORM;
      return true;
   case PIPE_FORMAT_R8_SNORM:
   case PIPE_FORMAT_R8G8_SNORM:
   case PIPE_FORMAT_R8G8B8A8_SNORM:
   case PIPE_FORMAT_R16_SNORM:
   case PIPE_FORMAT_R16G16_SNORM:
   case PIPE_FORMAT_R16G16B16A16_SNORM:
      *number_format = LOONG_BUFFER_NUMBER_FORMAT_SNORM;
      return true;
   case PIPE_FORMAT_R8_USCALED:
   case PIPE_FORMAT_R8G8_USCALED:
   case PIPE_FORMAT_R8G8B8A8_USCALED:
   case PIPE_FORMAT_B8G8R8A8_USCALED:
   case PIPE_FORMAT_R16_USCALED:
   case PIPE_FORMAT_R16G16_USCALED:
   case PIPE_FORMAT_R16G16B16A16_USCALED:
      *number_format = LOONG_BUFFER_NUMBER_FORMAT_USCALED;
      return true;
   case PIPE_FORMAT_R8_SSCALED:
   case PIPE_FORMAT_R8G8_SSCALED:
   case PIPE_FORMAT_R8G8B8A8_SSCALED:
   case PIPE_FORMAT_B8G8R8A8_SSCALED:
   case PIPE_FORMAT_R16_SSCALED:
   case PIPE_FORMAT_R16G16_SSCALED:
   case PIPE_FORMAT_R16G16B16A16_SSCALED:
      *number_format = LOONG_BUFFER_NUMBER_FORMAT_SSCALED;
      return true;
   case PIPE_FORMAT_R8_UINT:
   case PIPE_FORMAT_R8G8_UINT:
   case PIPE_FORMAT_R8G8B8_UINT:
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R16_UINT:
   case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16G16B16_UINT:
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32B32_UINT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
      *number_format = LOONG_BUFFER_NUMBER_FORMAT_UINT;
      return true;
   case PIPE_FORMAT_R8_SINT:
   case PIPE_FORMAT_R8G8_SINT:
   case PIPE_FORMAT_R8G8B8_SINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
   case PIPE_FORMAT_R16_SINT:
   case PIPE_FORMAT_R16G16_SINT:
   case PIPE_FORMAT_R16G16B16_SINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
   case PIPE_FORMAT_R32_SINT:
   case PIPE_FORMAT_R32G32_SINT:
   case PIPE_FORMAT_R32G32B32_SINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
      *number_format = LOONG_BUFFER_NUMBER_FORMAT_SINT;
      return true;
   case PIPE_FORMAT_R16_FLOAT:
   case PIPE_FORMAT_R16G16_FLOAT:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32G32_FLOAT:
   case PIPE_FORMAT_R32G32B32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
      *number_format = LOONG_BUFFER_NUMBER_FORMAT_FLOAT;
      return true;
   default:
      return false;
   }
}

enum lco_vertex_input_packed
loong_vertex_packed_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R10G10B10A2_USCALED:
      return LCO_VERTEX_INPUT_RGB10A2_USCALED;
   case PIPE_FORMAT_R10G10B10A2_SSCALED:
      return LCO_VERTEX_INPUT_RGB10A2_SSCALED;
   case PIPE_FORMAT_R10G10B10A2_UNORM:
      return LCO_VERTEX_INPUT_RGB10A2_UNORM;
   case PIPE_FORMAT_R10G10B10A2_SNORM:
      return LCO_VERTEX_INPUT_RGB10A2_SNORM;
   case PIPE_FORMAT_B10G10R10A2_USCALED:
      return LCO_VERTEX_INPUT_BGR10A2_USCALED;
   case PIPE_FORMAT_B10G10R10A2_SSCALED:
      return LCO_VERTEX_INPUT_BGR10A2_SSCALED;
   case PIPE_FORMAT_B10G10R10A2_UNORM:
      return LCO_VERTEX_INPUT_BGR10A2_UNORM;
   case PIPE_FORMAT_B10G10R10A2_SNORM:
      return LCO_VERTEX_INPUT_BGR10A2_SNORM;
   default:
      return LCO_VERTEX_INPUT_DEFAULT;
   }
}

bool
loong_vertex_buffer_descriptor(enum pipe_format format,
                               struct loong_buffer_descriptor *descriptor)
{
   if (!descriptor ||
       !loong_vertex_number_format(format, &descriptor->number_format))
      return false;

   descriptor->swizzle[0] = LOONG_DESCRIPTOR_CHANNEL_X;
   descriptor->swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_ZERO;
   descriptor->swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_ZERO;
   descriptor->swizzle[3] = LOONG_DESCRIPTOR_CHANNEL_ONE;

   switch (format) {
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_B10G10R10A2_UNORM:
      descriptor->data_format = LG200_BUFFER_DATA_FORMAT_RGB10A2;
      descriptor->swizzle[0] = format == PIPE_FORMAT_R10G10B10A2_UNORM ?
         LOONG_DESCRIPTOR_CHANNEL_X : LOONG_DESCRIPTOR_CHANNEL_Z;
      descriptor->swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      descriptor->swizzle[2] = format == PIPE_FORMAT_R10G10B10A2_UNORM ?
         LOONG_DESCRIPTOR_CHANNEL_Z : LOONG_DESCRIPTOR_CHANNEL_X;
      descriptor->swizzle[3] = LOONG_DESCRIPTOR_CHANNEL_W;
      return true;
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_USCALED:
   case PIPE_FORMAT_B8G8R8A8_SSCALED:
      descriptor->data_format = LOONG_BUFFER_DATA_FORMAT_RGBA8;
      descriptor->swizzle[0] = LOONG_DESCRIPTOR_CHANNEL_Z;
      descriptor->swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      descriptor->swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_X;
      descriptor->swizzle[3] = LOONG_DESCRIPTOR_CHANNEL_W;
      return true;
   case PIPE_FORMAT_R8_UNORM:
   case PIPE_FORMAT_R8_SNORM:
   case PIPE_FORMAT_R8_USCALED:
   case PIPE_FORMAT_R8_SSCALED:
   case PIPE_FORMAT_R8_UINT:
   case PIPE_FORMAT_R8_SINT:
      descriptor->data_format = LOONG_BUFFER_DATA_FORMAT_R8;
      return true;
   case PIPE_FORMAT_R8G8_UNORM:
   case PIPE_FORMAT_R8G8_SNORM:
   case PIPE_FORMAT_R8G8_USCALED:
   case PIPE_FORMAT_R8G8_SSCALED:
   case PIPE_FORMAT_R8G8_UINT:
   case PIPE_FORMAT_R8G8_SINT:
      descriptor->data_format = LOONG_BUFFER_DATA_FORMAT_RG8;
      descriptor->swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      return true;
   case PIPE_FORMAT_R8G8B8_UINT:
   case PIPE_FORMAT_R8G8B8_SINT:
      /* LG200 has no RGB8 buffer tuple.  Callers must pad tight three-byte
       * inputs before selecting the RGBA8 descriptor. */
      descriptor->data_format = LOONG_BUFFER_DATA_FORMAT_RGBA8;
      descriptor->swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      descriptor->swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_Z;
      return true;
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_SNORM:
   case PIPE_FORMAT_R8G8B8A8_USCALED:
   case PIPE_FORMAT_R8G8B8A8_SSCALED:
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
      descriptor->data_format = LOONG_BUFFER_DATA_FORMAT_RGBA8;
      descriptor->swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      descriptor->swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_Z;
      descriptor->swizzle[3] = LOONG_DESCRIPTOR_CHANNEL_W;
      return true;
   case PIPE_FORMAT_R16_UNORM:
   case PIPE_FORMAT_R16_SNORM:
   case PIPE_FORMAT_R16_USCALED:
   case PIPE_FORMAT_R16_SSCALED:
   case PIPE_FORMAT_R16_UINT:
   case PIPE_FORMAT_R16_SINT:
   case PIPE_FORMAT_R16_FLOAT:
      descriptor->data_format = LOONG_BUFFER_DATA_FORMAT_R16;
      return true;
   case PIPE_FORMAT_R16G16_UNORM:
   case PIPE_FORMAT_R16G16_SNORM:
   case PIPE_FORMAT_R16G16_USCALED:
   case PIPE_FORMAT_R16G16_SSCALED:
   case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16G16_SINT:
   case PIPE_FORMAT_R16G16_FLOAT:
      descriptor->data_format = LOONG_BUFFER_DATA_FORMAT_RG16;
      descriptor->swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      return true;
   case PIPE_FORMAT_R16G16B16_UINT:
   case PIPE_FORMAT_R16G16B16_SINT:
      /* As with RGB8, tight RGB16 inputs require caller-side padding. */
      descriptor->data_format = LOONG_BUFFER_DATA_FORMAT_RGBA16;
      descriptor->swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      descriptor->swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_Z;
      return true;
   case PIPE_FORMAT_R16G16B16A16_UNORM:
   case PIPE_FORMAT_R16G16B16A16_SNORM:
   case PIPE_FORMAT_R16G16B16A16_USCALED:
   case PIPE_FORMAT_R16G16B16A16_SSCALED:
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
      descriptor->data_format = LOONG_BUFFER_DATA_FORMAT_RGBA16;
      descriptor->swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      descriptor->swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_Z;
      descriptor->swizzle[3] = LOONG_DESCRIPTOR_CHANNEL_W;
      return true;
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT:
      descriptor->data_format = LOONG_BUFFER_DATA_FORMAT_R32;
      return true;
   case PIPE_FORMAT_R32G32_FLOAT:
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32_SINT:
      descriptor->data_format = LOONG_BUFFER_DATA_FORMAT_RG32;
      descriptor->swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      return true;
   case PIPE_FORMAT_R32G32B32_FLOAT:
   case PIPE_FORMAT_R32G32B32_UINT:
   case PIPE_FORMAT_R32G32B32_SINT:
      descriptor->data_format = LOONG_BUFFER_DATA_FORMAT_RGB32;
      descriptor->swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      descriptor->swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_Z;
      return true;
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
      descriptor->data_format = LOONG_BUFFER_DATA_FORMAT_RGBA32;
      descriptor->swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_Y;
      descriptor->swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_Z;
      descriptor->swizzle[3] = LOONG_DESCRIPTOR_CHANNEL_W;
      return true;
   default:
      return false;
   }
}

bool
loong_pack_buffer_descriptor(
   uint32_t dst[LOONG_BUFFER_DESCRIPTOR_DWORDS],
   const struct loong_buffer_descriptor *descriptor)
{
   if (!dst || !descriptor || !descriptor->size)
      return false;
   /* Encoding validates field widths; the resource owner validates mapping. */
   const struct LG200_BUFFER_DESCRIPTOR values = {
      .base_address = descriptor->address,
      .stride = descriptor->stride,
      .byte_size = descriptor->size,
      .destination_select_x = descriptor->swizzle[0],
      .destination_select_y = descriptor->swizzle[1],
      .destination_select_z = descriptor->swizzle[2],
      .destination_select_w = descriptor->swizzle[3],
      .number_format = descriptor->number_format,
      .data_format = descriptor->data_format,
   };
   return LG200_BUFFER_DESCRIPTOR_pack(dst, &values);
}

bool
loong_pack_null_buffer_descriptor(
   uint32_t dst[LOONG_BUFFER_DESCRIPTOR_DWORDS], uint64_t address,
   uint32_t byte_size)
{
   if (!dst || !byte_size)
      return false;

   const struct LG200_BUFFER_DESCRIPTOR values = {
      .base_address = address,
      .byte_size = byte_size,
      .destination_select_x = LOONG_DESCRIPTOR_CHANNEL_X,
      .destination_select_y = LOONG_DESCRIPTOR_CHANNEL_Y,
      .destination_select_z = LOONG_DESCRIPTOR_CHANNEL_Z,
      .destination_select_w = LOONG_DESCRIPTOR_CHANNEL_W,
      .number_format = 7,
      .data_format = 4,
   };
   return LG200_BUFFER_DESCRIPTOR_pack(dst, &values);
}

bool
loong_pack_image_descriptor(
   uint32_t dst[LOONG_IMAGE_DESCRIPTOR_DWORDS],
   const struct loong_image_descriptor *descriptor)
{
   if (!dst || !descriptor || !descriptor->pitch ||
       descriptor->base_level > descriptor->last_level ||
       descriptor->base_array > descriptor->last_array ||
       descriptor->last_array > 0x1fff)
      return false;
   const struct LG200_IMAGE_DESCRIPTOR values = {
      .base_address = descriptor->address,
      .data_format = descriptor->data_format,
      .number_format = descriptor->number_format,
      .width = descriptor->width,
      .height = descriptor->height,
      .performance_mode = 4,
      .destination_select_x = descriptor->swizzle[0],
      .destination_select_y = descriptor->swizzle[1],
      .destination_select_z = descriptor->swizzle[2],
      .destination_select_w = descriptor->swizzle[3],
      .base_level = descriptor->base_level,
      .last_level = descriptor->last_level,
      .tiling_index = descriptor->tiling_index,
      .power_of_two_pad = descriptor->power_of_two_pad,
      .type = descriptor->type ? descriptor->type : LG200_IMAGE_TYPE_2D,
      .depth = descriptor->depth ? descriptor->depth : 1,
      .pitch = descriptor->pitch,
      .base_array = descriptor->base_array,
      .last_array = descriptor->last_array,
   };
   return LG200_IMAGE_DESCRIPTOR_pack(dst, &values);
}

bool
loong_pack_sampler_descriptor(
   uint32_t dst[LOONG_SAMPLER_DESCRIPTOR_DWORDS],
   const struct loong_sampler_descriptor *descriptor)
{
   const bool uses_border =
      descriptor &&
      (descriptor->clamp[0] == LOONG_SAMPLER_CLAMP_BORDER ||
       descriptor->clamp[1] == LOONG_SAMPLER_CLAMP_BORDER ||
       descriptor->clamp[2] == LOONG_SAMPLER_CLAMP_BORDER);
   if (!dst || !descriptor || !isfinite(descriptor->lod_bias) ||
       isnan(descriptor->min_lod) || isnan(descriptor->max_lod) ||
       descriptor->min_lod > descriptor->max_lod ||
       descriptor->compare_function > LG200_COMPARE_FUNCTION_ALWAYS ||
       (uses_border && (!descriptor->border_table_resident ||
                        descriptor->border_color_pointer > 0xfff)) ||
       (descriptor->mip_filter != LOONG_SAMPLER_MIP_FILTER_NONE &&
        descriptor->mip_filter != LOONG_SAMPLER_MIP_FILTER_NEAREST &&
        descriptor->mip_filter != LOONG_SAMPLER_MIP_FILTER_LINEAR))
      return false;

   const int lod_bias = util_signed_fixed(
      CLAMP(descriptor->lod_bias, -16.0f, 15.99609375f), 8);
   const struct LG200_SAMPLER_DESCRIPTOR values = {
      .clamp_x = descriptor->clamp[0],
      .clamp_y = descriptor->clamp[1],
      .clamp_z = descriptor->clamp[2],
      .depth_compare_function = descriptor->compare_function,
      .disable_cube_wrap = !descriptor->seamless_cube_map,
      .filter_mode = descriptor->filter_mode,
      .minimum_lod = util_unsigned_fixed(
         CLAMP(descriptor->min_lod, 0.0f, 15.99609375f), 8),
      .maximum_lod = util_unsigned_fixed(
         CLAMP(descriptor->max_lod, 0.0f, 15.99609375f), 8),
      .lod_bias = lod_bias & BITFIELD_MASK(14),
      .maximum_anisotropy_ratio = descriptor->max_anisotropy_ratio,
      .anisotropy_threshold = descriptor->anisotropy_threshold,
      .anisotropy_bias = descriptor->anisotropy_bias & BITFIELD_MASK(6),
      .anisotropy_override = descriptor->anisotropy_override,
      .magnification_filter = descriptor->mag_linear,
      .minification_filter = descriptor->min_linear,
      .mip_filter = descriptor->mip_filter,
      .force_unnormalized = descriptor->force_unnormalized,
      .border_color_pointer =
         uses_border ? descriptor->border_color_pointer : 0,
      .border_color_type = LG200_SAMPLER_BORDER_COLOR_TYPE_TABLE_ENTRY,
   };
   return LG200_SAMPLER_DESCRIPTOR_pack(dst, &values);
}

/* Component byte width for the image data formats whose packing is
 * unambiguous, plus the channel count.  A zero return means "not encoded
 * here": the caller keeps the 8-bit UNORM texel, which is exact for every
 * all-zero border colour and for any 8-bit UNORM carrier. */
static unsigned
loong_border_component_width(uint8_t data_format, unsigned *channels)
{
   switch (data_format) {
   case LG200_IMAGE_DATA_FORMAT_R8:
      *channels = 1;
      return 1;
   case LG200_IMAGE_DATA_FORMAT_RG8:
      *channels = 2;
      return 1;
   case LG200_IMAGE_DATA_FORMAT_RGBA8:
      *channels = 4;
      return 1;
   case LG200_IMAGE_DATA_FORMAT_R16:
      *channels = 1;
      return 2;
   case LG200_IMAGE_DATA_FORMAT_RG16:
      *channels = 2;
      return 2;
   case LG200_IMAGE_DATA_FORMAT_RGBA16:
      *channels = 4;
      return 2;
   case LG200_IMAGE_DATA_FORMAT_R32:
      *channels = 1;
      return 4;
   case LG200_IMAGE_DATA_FORMAT_RG32:
      *channels = 2;
      return 4;
   case LG200_IMAGE_DATA_FORMAT_RGB32:
      *channels = 3;
      return 4;
   case LG200_IMAGE_DATA_FORMAT_RGBA32:
      *channels = 4;
      return 4;
   default:
      *channels = 0;
      return 0;
   }
}

static void
loong_border_store_le(uint8_t *dst, unsigned width, uint64_t value)
{
   for (unsigned i = 0; i < width; ++i)
      dst[i] = (uint8_t)(value >> (8 * i));
}

bool
loong_pack_border_color_texel(uint8_t texel[LOONG_BORDER_TEXEL_SIZE],
                              uint8_t data_format, uint8_t number_format,
                              const float color[4])
{
   if (!texel || !color)
      return false;

   enum pipe_format packed = PIPE_FORMAT_NONE;
   switch (data_format) {
   case LG200_IMAGE_DATA_FORMAT_B5G6R5:
      if (number_format == LG200_IMAGE_NUMBER_FORMAT_UNORM)
         packed = PIPE_FORMAT_B5G6R5_UNORM;
      break;
   case LG200_IMAGE_DATA_FORMAT_B5G5R5A1:
      if (number_format == LG200_IMAGE_NUMBER_FORMAT_UNORM)
         packed = PIPE_FORMAT_B5G5R5A1_UNORM;
      break;
   case LG200_IMAGE_DATA_FORMAT_A1B5G5R5:
      if (number_format == LG200_IMAGE_NUMBER_FORMAT_UNORM)
         packed = PIPE_FORMAT_A1B5G5R5_UNORM;
      break;
   case LG200_IMAGE_DATA_FORMAT_RGB10A2:
      if (number_format == LG200_IMAGE_NUMBER_FORMAT_UNORM)
         packed = PIPE_FORMAT_R10G10B10A2_UNORM;
      if (number_format == LG200_IMAGE_NUMBER_FORMAT_UINT)
         packed = PIPE_FORMAT_R10G10B10A2_UINT;
      break;
   case LG200_IMAGE_DATA_FORMAT_R11G11B10:
      if (number_format == LG200_IMAGE_NUMBER_FORMAT_FLOAT)
         packed = PIPE_FORMAT_R11G11B10_FLOAT;
      break;
   case LG200_IMAGE_DATA_FORMAT_RGB9E5:
      if (number_format == LG200_IMAGE_NUMBER_FORMAT_FLOAT)
         packed = PIPE_FORMAT_R9G9B9E5_FLOAT;
      break;
   case LG200_IMAGE_DATA_FORMAT_DEPTH:
      if (number_format != LG200_IMAGE_NUMBER_FORMAT_UNORM)
         return false;
      memset(texel, 0, LOONG_BORDER_TEXEL_SIZE);
      loong_border_store_le(texel, 4,
         (uint32_t)(CLAMP(color[0], 0.0f, 1.0f) * 16777215.0) << 8);
      return true;
   default:
      break;
   }

   if (packed != PIPE_FORMAT_NONE) {
      union pipe_color_union border;
      for (unsigned c = 0; c < 4; c++) {
         if (number_format == LG200_IMAGE_NUMBER_FORMAT_UINT)
            border.ui[c] = color[c] >= 0.5f;
         else
            border.f[c] = color[c];
      }
      memset(texel, 0, LOONG_BORDER_TEXEL_SIZE);
      util_format_pack_rgba(packed, texel, &border, 1);
      return true;
   }

   unsigned channels = 0;
   const unsigned width = loong_border_component_width(data_format, &channels);
   if (!width || (size_t)channels * width > LOONG_BORDER_TEXEL_SIZE)
      return false;

   memset(texel, 0, LOONG_BORDER_TEXEL_SIZE);
   for (unsigned c = 0; c < channels; ++c) {
      uint8_t *dst = texel + (size_t)c * width;
      switch (number_format) {
      case LG200_IMAGE_NUMBER_FORMAT_UNORM:
      case LG200_IMAGE_NUMBER_FORMAT_SRGB: {
         /* Border colours only ever carry 0.0/1.0, so the sRGB and UNORM
          * encodings agree and need no gamma step. */
         const double max = width == 1 ? 255.0
                          : width == 2 ? 65535.0
                                       : 4294967295.0;
         loong_border_store_le(
            dst, width,
            (uint64_t)((double)CLAMP(color[c], 0.0f, 1.0f) * max));
         break;
      }
      case LG200_IMAGE_NUMBER_FORMAT_SNORM: {
         const double max = width == 1 ? 127.0
                          : width == 2 ? 32767.0
                                       : 2147483647.0;
         /* Truncate like Mesa's own snorm/unorm packers so the encoding
          * matches the gallium border path. */
         const int64_t value =
            (int64_t)((double)CLAMP(color[c], -1.0f, 1.0f) * max);
         uint64_t bits = (uint64_t)value;
         if (width < 4)
            bits &= (UINT64_C(1) << (8 * width)) - 1;
         loong_border_store_le(dst, width, bits);
         break;
      }
      case LG200_IMAGE_NUMBER_FORMAT_UINT:
      case LG200_IMAGE_NUMBER_FORMAT_SINT:
         /* Vulkan integer border colours are one for opaque white and zero
          * for the black variants. */
         loong_border_store_le(dst, width, color[c] >= 0.5f ? 1u : 0u);
         break;
      case LG200_IMAGE_NUMBER_FORMAT_FLOAT:
         if (width == 4) {
            uint32_t bits;
            memcpy(&bits, &color[c], sizeof(bits));
            loong_border_store_le(dst, width, bits);
         } else if (width == 2) {
            loong_border_store_le(dst, width, _mesa_float_to_half(color[c]));
         } else {
            return false;
         }
         break;
      default:
         return false;
      }
   }
   return true;
}

bool
loong_pack_border_color_table(void *table, size_t table_size,
                              uint16_t pointer, uint8_t data_format,
                              uint8_t number_format, const float color[4])
{
   /* Any entry whose 32-byte span (the float4 plus the texel area at +16)
    * fits the table.  One draw may carry several border colours, so the entry
    * index is a parameter rather than LOONG_BORDER_COLOR_POINTER. */
   const size_t offset = (size_t)pointer * 8;
   if (!table || !color || offset > table_size ||
       LOONG_BORDER_ENTRY_SIZE > table_size - offset)
      return false;
   for (unsigned i = 0; i < 4; ++i) {
      if (!isfinite(color[i]))
         return false;
   }

   uint8_t *entry = (uint8_t *)table + offset;
   /* Bytes 0..15 hold the float4 the hardware does not read. */
   util_memcpy_cpu_to_le32(entry, color, 4 * sizeof(float));
   uint8_t *texel = entry + LOONG_BORDER_TEXEL_SIZE;
   if (!loong_pack_border_color_texel(texel, data_format, number_format,
                                      color)) {
      /* Fallback texel for a data format this driver does not encode: 8-bit
       * UNORM per channel. */
      uint32_t unorm8 = 0;
      for (unsigned i = 0; i < 4; ++i)
         unorm8 |= (uint32_t)(CLAMP(color[i], 0.0f, 1.0f) * 255.0f)
                   << (i * 8);
      memset(texel, 0, LOONG_BORDER_TEXEL_SIZE);
      util_memcpy_cpu_to_le32(texel, &unorm8, sizeof(unorm8));
   }
   return true;
}
