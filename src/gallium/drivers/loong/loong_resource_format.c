/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Format support and image-template ownership: which pipe formats the LG200
 * can render, sample, blend or store on each target, the storage format each
 * pipe format rides, the per-format descriptor facts (block size, tile mode,
 * hardware format word, channel order), the framebuffer export format
 * selection, and the template/level constraints a resource creation is
 * checked against.
 *
 * This is deliberately separate from allocation and transfer: a format
 * question must be answerable without a BO, which is what lets the screen's
 * is_format_supported path answer without a GPU. */

#include "loong_resource_format.h"

#include "loong_debug.h"
#include "loong_resource.h"
#include "loonggpu/common/loong_cmd.h"
#include "loonggpu/common/loong_descriptor.h"
#include "loong_screen.h"
#include "util/format/u_format.h"

#include <string.h>

/* Layer count a template may request (the descriptor field width). */
#define LOONG_MAX_ARRAY_LAYERS 256

bool
loong_array_target(enum pipe_texture_target target)
{
   return target == PIPE_TEXTURE_1D_ARRAY ||
          target == PIPE_TEXTURE_2D_ARRAY;
}

bool
loong_layered_target(enum pipe_texture_target target)
{
   return loong_array_target(target) || target == PIPE_TEXTURE_CUBE;
}

bool
loong_buffer_template_supported(const struct pipe_resource *tmpl)
{
   const unsigned allowed_bind = PIPE_BIND_VERTEX_BUFFER |
                                 PIPE_BIND_INDEX_BUFFER |
                                 PIPE_BIND_STREAM_OUTPUT |
                                 PIPE_BIND_VERTEX_STATE |
                                 PIPE_BIND_CONSTANT_BUFFER |
                                 PIPE_BIND_SHADER_BUFFER |
                                 PIPE_BIND_RENDER_TARGET |
                                 PIPE_BIND_SAMPLER_VIEW |
                                 PIPE_BIND_COMMAND_ARGS_BUFFER |
                                 PIPE_BIND_QUERY_BUFFER |
                                 PIPE_BIND_CUSTOM |
                                 PIPE_BIND_LINEAR;

   return tmpl && tmpl->target == PIPE_BUFFER && tmpl->width0 > 0 &&
          tmpl->format == PIPE_FORMAT_R8_UNORM && tmpl->height0 == 1 &&
          tmpl->depth0 == 1 && tmpl->array_size == 1 &&
          tmpl->last_level == 0 && tmpl->nr_samples <= 1 &&
          tmpl->nr_storage_samples <= 1 && !(tmpl->bind & ~allowed_bind);
}

/* Colour formats a client may hand us as a linear (row-major) dma-buf.
 *
 * The gate must cover the same set that dri_query_dma_buf_formats()
 * advertises through EGL: that list is built from is_format_supported()
 * (the render/sample set), so a narrower import gate makes EGL promise a
 * format it then refuses, and eglCreateImageKHR fails with EGL_BAD_ALLOC
 * (0x3003).  Accept every colour tuple the layout code can describe as a
 * linear image, which is the same predicate the resource template uses; a
 * forced tile-2 layout (tiling_mode != 0) would not match the row-major
 * buffer the client described. */
bool
loong_color_format_supported(enum pipe_format format)
{
   struct loong_format_info info;
   if (!loong_resource_get_format_info(format, &info) || !info.color)
      return false;
   /* The imported buffer is row-major with the texel layout the client
    * described, so only a format whose forced layout is linear (tiling_mode
    * 0) and whose storage carrier is the format itself can be described by
    * it.  A format that rides a different storage carrier (B5G5R5A1 is stored
    * as RGBA8) would make loong_linear_image_layout() compute the wrong block
    * size for the client's buffer. */
   return info.tiling_mode == 0 && loong_storage_format(format) == format;
}

bool
loong_color_tile2_format(enum pipe_format format)
{
   return format == PIPE_FORMAT_R8_UNORM ||
          format == PIPE_FORMAT_R8G8_UNORM;
}

/* RGBA8/BGRA8 render targets also use the tile-2 surface layout: tiling
 * mode 2 with alignment 6.  Sampled-only mip chains keep the tiled layout. */
bool
loong_color_tile2_render_format(enum pipe_format format)
{
   return loong_color_tile2_format(format) ||
          format == PIPE_FORMAT_R8_SNORM ||
          format == PIPE_FORMAT_R8G8_SNORM ||
          format == PIPE_FORMAT_R8G8B8A8_SNORM ||
          format == PIPE_FORMAT_R16_SNORM ||
          format == PIPE_FORMAT_R16G16_SNORM ||
          format == PIPE_FORMAT_R16G16B16A16_SNORM ||
          format == PIPE_FORMAT_A8_UNORM ||
          format == PIPE_FORMAT_L8_UNORM ||
          format == PIPE_FORMAT_I8_UNORM ||
          format == PIPE_FORMAT_L8A8_UNORM ||
          format == PIPE_FORMAT_R8G8B8A8_UNORM ||
          format == PIPE_FORMAT_B5G5R5A1_UNORM ||
          format == PIPE_FORMAT_B8G8R8A8_UNORM ||
          format == PIPE_FORMAT_R8G8B8A8_SRGB ||
          format == PIPE_FORMAT_B8G8R8A8_SRGB ||
          format == PIPE_FORMAT_A8B8G8R8_SRGB;
}

/* The UNORM16 and integer RGB10A2 paths use integer carrier formats, whose
 * hardware blending is not valid.  Normalized RGB10A2 uses native format 44. */
bool
loong_color_blendable_format(enum pipe_format format)
{
   struct loong_format_info info;
   if (!loong_resource_get_format_info(format, &info) || !info.color)
      return false;
   /* SNORM rides the SINT8/SINT16 integer carriers (no native SNORM colour
    * format), whose hardware blend unit works on raw integers rather than
    * normalized values, so blending is not valid - the same reason UNORM16
    * and RGB10A2_UINT are excluded. */
   return info.fragment_export_format != LCO_FRAGMENT_EXPORT_UNORM16 &&
          info.fragment_export_format != LCO_FRAGMENT_EXPORT_RGB10A2_UINT &&
          info.fragment_export_format != LCO_FRAGMENT_EXPORT_SNORM8 &&
          info.fragment_export_format != LCO_FRAGMENT_EXPORT_SNORM16;
}

bool
loong_vertex_format_supported(enum pipe_format format)
{
   struct loong_buffer_descriptor descriptor = {0};
   return loong_vertex_buffer_descriptor(format, &descriptor);
}

bool
loong_vertex_element_format_supported(enum pipe_format format)
{
   return loong_vertex_format_supported(format) ||
          loong_vertex_packed_format(format) != LCO_VERTEX_INPUT_DEFAULT;
}

bool
loong_integer_sampled_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R8_UINT:
   case PIPE_FORMAT_R8_SINT:
   case PIPE_FORMAT_R8G8_UINT:
   case PIPE_FORMAT_R8G8_SINT:
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
   case PIPE_FORMAT_R16_UINT:
   case PIPE_FORMAT_R16_SINT:
   case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16G16_SINT:
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT:
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32_SINT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
   case PIPE_FORMAT_R10G10B10A2_UINT:
      return true;
   default:
      return false;
   }
}

bool
loong_integer_sampled_target(enum pipe_texture_target target)
{
   /* Integer formats are sampled on every target the float formats are,
    * cube included: a cube carries one format per face, so refusing it makes
    * the texture format chooser assert. */
   return target == PIPE_TEXTURE_1D || target == PIPE_TEXTURE_2D ||
          target == PIPE_TEXTURE_RECT ||
          target == PIPE_TEXTURE_1D_ARRAY || target == PIPE_TEXTURE_2D_ARRAY ||
          target == PIPE_TEXTURE_3D || target == PIPE_TEXTURE_CUBE;
}

bool
loong_integer_msaa_sampled_format(enum pipe_format format)
{
   return loong_integer_sampled_format(format);
}

bool
loong_resource_get_format_info(enum pipe_format format,
                               struct loong_format_info *info)
{
   if (!info)
      return false;

   switch (format) {
   case PIPE_FORMAT_B5G5R5A1_UNORM:
      /* GL_RGB5_A1.  No native 16-bit packed image tuple exists on LG200, so
       * the texel rides the RGBA8 carrier with an identity channel order (the
       * packed word is already R,G,B,A in the API order) and
       * loong_storage_format()/loong_carrier_convert() handle the 4-byte
       * storage.  st reports the renderbuffer's component sizes from the pipe
       * format, so the format has to be a row of its own rather than fall
       * back to RGBA8. */
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA8,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .swizzle = 0x688,
         .fragment_output_format = 0x9,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R8G8B8A8_UNORM:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA8,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .swizzle = 0x688,
         .fragment_output_format = 0x9,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R8G8B8A8_SRGB:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA8_SRGB,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_SRGB,
         .swizzle = 0x688,
         .fragment_output_format = 0x9,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_B8G8R8A8_UNORM:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA8,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .swizzle = 0x60a,
         .fragment_output_format = 0x99,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_B8G8R8X8_UNORM:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA8,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .swizzle = 0xa0a,
         .fragment_output_format = 0x99,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   /* The BGRA and A8B8G8R8 sRGB render targets reuse the RGBA8 sRGB hardware
    * carrier with the per-order swizzle. */
   case PIPE_FORMAT_B8G8R8A8_SRGB:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA8_SRGB,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_SRGB,
         .swizzle = 0x60a,
         .fragment_output_format = 0x99,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_A8B8G8R8_SRGB:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA8_SRGB,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_SRGB,
         .swizzle = 0x688,
         .fragment_output_format = 0x9,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R8_UNORM:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_R8,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .swizzle = 0xb20,
         .fragment_output_format = 0x9,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_A8_UNORM:
      /* An ALPHA8 target rides the R8 colour carrier with cbuf swizzle
       * 0x053, i.e. the storage red reads the shader alpha. */
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_R8,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .swizzle = 0x053,
         .fragment_output_format = 0x9,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_A16_FLOAT:
      /* Legacy single-channel float alpha: sampled as an R16 view; the
       * sampler view swizzle replicates the channel. */
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_A32_FLOAT:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R32,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_L16_FLOAT:
   case PIPE_FORMAT_I16_FLOAT:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_L32_FLOAT:
   case PIPE_FORMAT_I32_FLOAT:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R32,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_L16A16_FLOAT:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_L32A32_FLOAT:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG32,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .sampled = true,
      };
      return true;

   case PIPE_FORMAT_L8_UNORM:
      /* Sampled as R8; an LUMINANCE8 target rides the R8 carrier with
       * cbuf swizzle 0xA00 (storage red reads the shader red). */
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_R8,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .swizzle = 0xA00,
         .fragment_output_format = 0x9,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_L8A8_UNORM:
      /* Sampled as RG8; an LUMINANCE8_ALPHA8 target rides the RG8 carrier
       * with cbuf swizzle 0x200. */
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RG8,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .swizzle = 0x200,
         .fragment_output_format = 0x9,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_I8_UNORM:
      /* Sampled as R8; an INTENSITY8 target rides the R8 carrier with cbuf
       * swizzle 0x000. */
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_R8,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .swizzle = 0x000,
         .fragment_output_format = 0x9,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   /* The remaining legacy A/L/I carriers st's format rows ask for once the
    * element is 16-bit or integer.  Without them st falls through to
    * RGBA16_UNORM / DEFAULT_*_FORMATS, whose element stride no longer matches
    * the buffer the application uploaded.  They sample as their R/RG
    * equivalents and the sampler view swizzle supplies the A/L/I channel
    * mapping, exactly like A8/L8 above; none of them is a colour target. */
   case PIPE_FORMAT_A16_UNORM:
   case PIPE_FORMAT_L16_UNORM:
   case PIPE_FORMAT_I16_UNORM:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_A16_SNORM:
   case PIPE_FORMAT_L16_SNORM:
   case PIPE_FORMAT_I16_SNORM:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_SNORM,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_L16A16_UNORM:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_L16A16_SNORM:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_SNORM,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_A8_SNORM:
   case PIPE_FORMAT_L8_SNORM:
   case PIPE_FORMAT_I8_SNORM:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_SNORM,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_L8A8_SNORM:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_SNORM,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_A8_SINT:
   case PIPE_FORMAT_L8_SINT:
   case PIPE_FORMAT_I8_SINT:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_SINT,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_A16_SINT:
   case PIPE_FORMAT_L16_SINT:
   case PIPE_FORMAT_I16_SINT:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_SINT,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_A32_SINT:
   case PIPE_FORMAT_L32_SINT:
   case PIPE_FORMAT_I32_SINT:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R32,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_SINT,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_A8_UINT:
   case PIPE_FORMAT_L8_UINT:
   case PIPE_FORMAT_I8_UINT:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UINT,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_A16_UINT:
   case PIPE_FORMAT_L16_UINT:
   case PIPE_FORMAT_I16_UINT:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UINT,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_A32_UINT:
   case PIPE_FORMAT_L32_UINT:
   case PIPE_FORMAT_I32_UINT:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R32,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UINT,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_L8A8_SINT:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_SINT,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_L16A16_SINT:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_SINT,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_L32A32_SINT:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG32,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_SINT,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_L8A8_UINT:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UINT,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_L16A16_UINT:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UINT,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_L32A32_UINT:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG32,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UINT,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R8G8_UNORM:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RG8,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .swizzle = 0xb08,
         .fragment_output_format = 0x9,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R8_UINT:
   case PIPE_FORMAT_R8_SINT:
      *info = (struct loong_format_info){
         .hardware_format = format == PIPE_FORMAT_R8_UINT
                               ? LG200_COLOR_HARDWARE_FORMAT_R8_UINT
                               : LG200_COLOR_HARDWARE_FORMAT_R8_SINT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R8,
         .image_number_format = format == PIPE_FORMAT_R8_UINT
                                   ? LG200_IMAGE_NUMBER_FORMAT_UINT
                                   : LG200_IMAGE_NUMBER_FORMAT_SINT,
         .swizzle = 0xb20,
         .fragment_output_format = 0x8,
         .fragment_export_format = format == PIPE_FORMAT_R8_UINT
                                      ? LCO_FRAGMENT_EXPORT_UINT8
                                      : LCO_FRAGMENT_EXPORT_SINT8,
         .fragment_export_channels = 1,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R8G8_UINT:
   case PIPE_FORMAT_R8G8_SINT:
      *info = (struct loong_format_info){
         .hardware_format = format == PIPE_FORMAT_R8G8_UINT
                               ? LG200_COLOR_HARDWARE_FORMAT_RG8_UINT
                               : LG200_COLOR_HARDWARE_FORMAT_RG8_SINT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG8,
         .image_number_format = format == PIPE_FORMAT_R8G8_UINT
                                   ? LG200_IMAGE_NUMBER_FORMAT_UINT
                                   : LG200_IMAGE_NUMBER_FORMAT_SINT,
         .swizzle = 0xb08,
         .fragment_output_format = 0x8,
         .fragment_export_format = format == PIPE_FORMAT_R8G8_UINT
                                      ? LCO_FRAGMENT_EXPORT_UINT8
                                      : LCO_FRAGMENT_EXPORT_SINT8,
         .fragment_export_channels = 1,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
      *info = (struct loong_format_info){
         .hardware_format = format == PIPE_FORMAT_R8G8B8A8_UINT
                               ? LG200_COLOR_HARDWARE_FORMAT_RGBA8_UINT
                               : LG200_COLOR_HARDWARE_FORMAT_RGBA8_SINT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
         .image_number_format = format == PIPE_FORMAT_R8G8B8A8_UINT
                                   ? LG200_IMAGE_NUMBER_FORMAT_UINT
                                   : LG200_IMAGE_NUMBER_FORMAT_SINT,
         .swizzle = 0x688,
         .fragment_output_format = 0x8,
         .fragment_export_format = format == PIPE_FORMAT_R8G8B8A8_UINT
                                      ? LCO_FRAGMENT_EXPORT_UINT8
                                      : LCO_FRAGMENT_EXPORT_SINT8,
         .fragment_export_channels = 1,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R16_UINT:
   case PIPE_FORMAT_R16_SINT:
      *info = (struct loong_format_info){
         .hardware_format = format == PIPE_FORMAT_R16_UINT
                               ? LG200_COLOR_HARDWARE_FORMAT_R16_UINT
                               : LG200_COLOR_HARDWARE_FORMAT_R16_SINT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R16,
         .image_number_format = format == PIPE_FORMAT_R16_UINT
                                   ? LG200_IMAGE_NUMBER_FORMAT_UINT
                                   : LG200_IMAGE_NUMBER_FORMAT_SINT,
         .swizzle = 0xb20,
         .fragment_output_format = 0xa,
         .fragment_export_format = format == PIPE_FORMAT_R16_UINT
                                      ? LCO_FRAGMENT_EXPORT_UINT16
                                      : LCO_FRAGMENT_EXPORT_SINT16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16G16_SINT:
      *info = (struct loong_format_info){
         .hardware_format = format == PIPE_FORMAT_R16G16_UINT
                               ? LG200_COLOR_HARDWARE_FORMAT_RG16_UINT
                               : LG200_COLOR_HARDWARE_FORMAT_RG16_SINT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG16,
         .image_number_format = format == PIPE_FORMAT_R16G16_UINT
                                   ? LG200_IMAGE_NUMBER_FORMAT_UINT
                                   : LG200_IMAGE_NUMBER_FORMAT_SINT,
         .swizzle = 0xb08,
         .fragment_output_format = 0xa,
         .fragment_export_format = format == PIPE_FORMAT_R16G16_UINT
                                      ? LCO_FRAGMENT_EXPORT_UINT16
                                      : LCO_FRAGMENT_EXPORT_SINT16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
      *info = (struct loong_format_info){
         .hardware_format = format == PIPE_FORMAT_R16G16B16A16_UINT
                               ? LG200_COLOR_HARDWARE_FORMAT_RGBA16_UINT
                               : LG200_COLOR_HARDWARE_FORMAT_RGBA16_SINT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA16,
         .image_number_format = format == PIPE_FORMAT_R16G16B16A16_UINT
                                   ? LG200_IMAGE_NUMBER_FORMAT_UINT
                                   : LG200_IMAGE_NUMBER_FORMAT_SINT,
         .swizzle = 0x688,
         .fragment_output_format = 0xa,
         .fragment_export_format = format == PIPE_FORMAT_R16G16B16A16_UINT
                                      ? LCO_FRAGMENT_EXPORT_UINT16
                                      : LCO_FRAGMENT_EXPORT_SINT16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT:
      *info = (struct loong_format_info){
         .hardware_format = format == PIPE_FORMAT_R32_UINT
                               ? LG200_COLOR_HARDWARE_FORMAT_R32_UINT
                               : LG200_COLOR_HARDWARE_FORMAT_R32_SINT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R32,
         .image_number_format = format == PIPE_FORMAT_R32_UINT
                                   ? LG200_IMAGE_NUMBER_FORMAT_UINT
                                   : LG200_IMAGE_NUMBER_FORMAT_SINT,
         .swizzle = 0xb20,
         .fragment_output_format = 0x2,
         .fragment_export_format = format == PIPE_FORMAT_R32_UINT
                                      ? LCO_FRAGMENT_EXPORT_UINT32
                                      : LCO_FRAGMENT_EXPORT_SINT32,
         .fragment_export_channels = 1,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32_SINT:
      *info = (struct loong_format_info){
         .hardware_format = format == PIPE_FORMAT_R32G32_UINT
                               ? LG200_COLOR_HARDWARE_FORMAT_RG32_UINT
                               : LG200_COLOR_HARDWARE_FORMAT_RG32_SINT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG32,
         .image_number_format = format == PIPE_FORMAT_R32G32_UINT
                                   ? LG200_IMAGE_NUMBER_FORMAT_UINT
                                   : LG200_IMAGE_NUMBER_FORMAT_SINT,
         .swizzle = 0xb08,
         .fragment_output_format = 0x7,
         .fragment_export_format = format == PIPE_FORMAT_R32G32_UINT
                                      ? LCO_FRAGMENT_EXPORT_UINT32
                                      : LCO_FRAGMENT_EXPORT_SINT32,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
      *info = (struct loong_format_info){
         .hardware_format = format == PIPE_FORMAT_R32G32B32A32_UINT
                               ? LG200_COLOR_HARDWARE_FORMAT_RGBA32_UINT
                               : LG200_COLOR_HARDWARE_FORMAT_RGBA32_SINT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA32,
         .image_number_format = format == PIPE_FORMAT_R32G32B32A32_UINT
                                   ? LG200_IMAGE_NUMBER_FORMAT_UINT
                                   : LG200_IMAGE_NUMBER_FORMAT_SINT,
         .swizzle = 0x688,
         .fragment_output_format = 0xc,
         .fragment_export_format = format == PIPE_FORMAT_R32G32B32A32_UINT
                                      ? LCO_FRAGMENT_EXPORT_UINT32
                                      : LCO_FRAGMENT_EXPORT_SINT32,
         .fragment_export_channels = 4,
         .color = true,
         .sampled = true,
      };
      return true;
   /* The colour export width must cover the attachment pixel exactly:
    * the hardware consumes one 32-bit export word per channel slot and
    * writes it at the surface's pixel stride, so exporting more channels
    * than the pixel holds spills the surplus components into the following
    * pixels, and exporting 32-bit components into a 16-bit attachment
    * stores the raw f32 words (their half pairs) instead of converted
    * values.  Every 16-bit float attachment therefore exports the FLOAT16
    * pair (2 words of packed f16rtz), and the 32-bit float rows export one
    * word per 32-bit pixel component. */
   case PIPE_FORMAT_R16_FLOAT:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_R16_FLOAT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .swizzle = 0xb20,
         .fragment_output_format = 0x9,
         .color = true,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT16,
         .fragment_export_channels = 2,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R16G16_FLOAT:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RG16_FLOAT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .swizzle = 0xb08,
         .fragment_output_format = 0x9,
         .color = true,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT16,
         .fragment_export_channels = 2,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA16_FLOAT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .swizzle = 0x688,
         .fragment_output_format = 0x9,
         .color = true,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT16,
         .fragment_export_channels = 2,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R16G16B16X16_FLOAT:
      /* RGBX packs as the RGBA16 image with alpha ignored. */
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA16_FLOAT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .swizzle = 0x688,
         .fragment_output_format = 0x9,
         .color = true,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT16,
         .fragment_export_channels = 2,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R32_FLOAT:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_R32_FLOAT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R32,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .swizzle = 0xb20,
         .fragment_output_format = 0x1,
         .color = true,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT32,
         .fragment_export_channels = 1,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R32G32_FLOAT:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RG32_FLOAT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG32,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .swizzle = 0xb08,
         .fragment_output_format = 0x5,
         .color = true,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT32,
         .fragment_export_channels = 2,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA32_FLOAT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA32,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .swizzle = 0x688,
         .fragment_output_format = 0xb,
         .color = true,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT32,
         .fragment_export_channels = 4,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R11G11B10_FLOAT:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_R11G11B10_FLOAT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R11G11B10,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .swizzle = 0xa88,
         /* A 32-bit packed-float carrier exports like RGBA32F; the 0x9 slot
          * belongs to the half-float carriers and stores an export the
          * surface never decodes back. */
         .fragment_output_format = 0xb,
         .color = true,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT32,
         .fragment_export_channels = 4,
         .sampled = true,
      };
      return true;
case PIPE_FORMAT_R32G32B32X32_FLOAT:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA32_FLOAT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA32,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .swizzle = 0x688,
         .fragment_output_format = 0xb,
         .color = true,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_FLOAT32,
         .fragment_export_channels = 4,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_X8Z24_UNORM:
      *info = (struct loong_format_info){
         .hardware_format = LG200_DEPTH_HARDWARE_FORMAT_Z24,
         .tiling_mode = 2,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_DEPTH,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .depth = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_Z16_UNORM:
      /* LG200 has no native 16-bit depth carrier; D16 is stored on the
       * 4-byte Z32_FLOAT carrier (X8 ignored), so storage geometry must go
       * through loong_storage_format().  Sampling uses R32+FLOAT: the DEPTH
       * data format only decodes the UNORM fixed-point carriers and returns
       * 0 for float words. */
      *info = (struct loong_format_info){
         .hardware_format = LOONG_DBG_VALUE(z16_hw, -1) >= 0
                               ? (unsigned)LOONG_DBG_VALUE(z16_hw, -1)
                               : LG200_DEPTH_HARDWARE_FORMAT_Z32_FLOAT,
         .tiling_mode = LOONG_DBG_VALUE(z16_tile, -1) >= 0
                           ? LOONG_DBG_VALUE(z16_tile, -1)
                           : 2,
         .image_data_format = LG200_BUFFER_DATA_FORMAT_R32,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .depth = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_S8_UINT_Z24_UNORM:
      *info = (struct loong_format_info){
         .hardware_format = LG200_DEPTH_HARDWARE_FORMAT_Z24_STENCIL8,
         .tiling_mode = 2,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_DEPTH,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .depth = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_Z32_FLOAT:
      /* Sampling uses R32+FLOAT: the DEPTH data format does not decode
       * float words. */
      *info = (struct loong_format_info){
         .hardware_format = LG200_DEPTH_HARDWARE_FORMAT_Z32_FLOAT,
         .tiling_mode = 2,
         .image_data_format = LG200_BUFFER_DATA_FORMAT_R32,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .depth = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
      /* The 8-byte DS texel is { float depth, X24S8 }; sampling rides the
       * RG32 data format so the 8-byte element addressing matches the
       * texel stride and .x returns the depth word (an R32 carrier halves
       * both axes). */
      *info = (struct loong_format_info){
         .hardware_format = LG200_DEPTH_HARDWARE_FORMAT_Z32_FLOAT_STENCIL8,
         .tiling_mode = 2,
         .image_data_format = LG200_BUFFER_DATA_FORMAT_RG32,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .depth = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R8_SNORM:
      /* LG200 has no native SNORM colour format: render through the SINT8
       * carrier and let the compiler quantize (see
       * LCO_FRAGMENT_EXPORT_SNORM8). */
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_R8_SINT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_SNORM,
         .swizzle = 0xb20,
         .fragment_output_format = 0x8,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_SNORM8,
         .fragment_export_channels = 1,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R8G8_SNORM:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RG8_SINT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_SNORM,
         .swizzle = 0xb08,
         .fragment_output_format = 0x8,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_SNORM8,
         .fragment_export_channels = 1,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R8G8B8A8_SNORM:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA8_SINT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_SNORM,
         .swizzle = 0x688,
         .fragment_output_format = 0x8,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_SNORM8,
         .fragment_export_channels = 1,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R16_UNORM:
      /* No native UNORM16 color-buffer format exists; the R16 UINT color
       * path stores the same 16-bit words, and the fragment export
       * quantizes float sources, so one allocation serves both render and
       * UNORM sampling. */
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_R16_UINT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .swizzle = 0xb20,
         .fragment_output_format = 0xa,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_UNORM16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R16_SNORM:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_R16_SINT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_R16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_SNORM,
         .swizzle = 0xb20,
         .fragment_output_format = 0xa,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_SNORM16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R16G16_UNORM:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RG16_UINT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .swizzle = 0xb08,
         .fragment_output_format = 0xa,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_UNORM16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R16G16_SNORM:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RG16_SINT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RG16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_SNORM,
         .swizzle = 0xb08,
         .fragment_output_format = 0xa,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_SNORM16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R16G16B16A16_UNORM:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA16_UINT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .swizzle = 0x688,
         .fragment_output_format = 0xa,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_UNORM16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R16G16B16A16_SNORM:
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA16_SINT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGBA16,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_SNORM,
         .swizzle = 0x688,
         .fragment_output_format = 0xa,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_SNORM16,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R10G10B10A2_UNORM:
      /* Normalized RGB10A2 uses native color format 44, MRT format 0xa, and
       * two v_pack_unorm16_f32 export rows. */
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGB10A2,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGB10A2,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .swizzle = 0x688,
         .fragment_output_format = 0xa,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_RGB10A2,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_B10G10R10A2_UNORM:
      /* GL_BGRA (or a BGRA-ordered packed read) shares the RGB10A2 carrier
       * with GL_RGBA, so the channel rotation lives in the descriptor
       * swizzle exactly like B8G8R8A8_UNORM above: the fragment export is
       * always logical RGBA and destination_select_{x,y,z,w} = {2,1,0,3}
       * (0x60a) redirects R<-storage 2 and B<-storage 0.  The identity
       * 0x688 would store a BGRA request in RGBA order.  The sampler side
       * declares the zyxw rotation through util_format_description(). */
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGB10A2,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGB10A2,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .swizzle = 0x60a,
         .fragment_output_format = 0xa,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_RGB10A2,
         .fragment_export_channels = 2,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R10G10B10A2_UINT:
      /* RGB10_A2UI keeps the same R32_UINT carrier and RGB10A2 image
       * descriptor as the UNORM path; only the fragment packing mode and
       * the integer sampler number format change. */
      *info = (struct loong_format_info){
         .hardware_format = LG200_COLOR_HARDWARE_FORMAT_R32_UINT,
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGB10A2,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_UINT,
         .swizzle = 0x688,
         .fragment_output_format = 0x2,
         .fragment_export_format = LCO_FRAGMENT_EXPORT_RGB10A2_UINT,
         .fragment_export_channels = 1,
         .color = true,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_RGTC1_UNORM:
   case PIPE_FORMAT_RGTC1_SNORM:
   case PIPE_FORMAT_LATC1_UNORM:
   case PIPE_FORMAT_LATC1_SNORM:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGTC1,
         .image_number_format =
            (format == PIPE_FORMAT_RGTC1_SNORM ||
             format == PIPE_FORMAT_LATC1_SNORM)
               ? LG200_IMAGE_NUMBER_FORMAT_SNORM
               : LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_RGTC2_UNORM:
   case PIPE_FORMAT_RGTC2_SNORM:
   case PIPE_FORMAT_LATC2_UNORM:
   case PIPE_FORMAT_LATC2_SNORM:
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGTC2,
         .image_number_format =
            (format == PIPE_FORMAT_RGTC2_SNORM ||
             format == PIPE_FORMAT_LATC2_SNORM)
               ? LG200_IMAGE_NUMBER_FORMAT_SNORM
               : LG200_IMAGE_NUMBER_FORMAT_UNORM,
         .sampled = true,
      };
      return true;
   case PIPE_FORMAT_R9G9B9E5_FLOAT:
      /* Data format 34 decodes the texel in Mesa's R9G9B9E5 channel order,
       * so the sampler view keeps the identity swizzle: a reversed swizzle
       * swaps R and B (a gl_red upload comes back in blue). */
      *info = (struct loong_format_info){
         .image_data_format = LG200_IMAGE_DATA_FORMAT_RGB9E5,
         .image_number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
         .sampled = true,
      };
      return true;
   default:
      return false;
   }
}

bool
loong_resource_get_framebuffer_format_info(enum pipe_format format,
                                           bool mixed_integer_normalized,
                                           struct loong_format_info *info)
{
   if (!loong_resource_get_format_info(format, info))
      return false;
   return true;
}

bool
loong_format_is_r8_storage(enum pipe_format format)
{
   /* Legacy LUMINANCE/INTENSITY/ALPHA surfaces share the one-byte R8
    * storage: the state tracker binds R8 render views over L8/I8/A8
    * resources (and reads them back through legacy views).  The view
    * swizzle alone distinguishes them, so they are mutually compatible. */
   return format == PIPE_FORMAT_R8_UNORM ||
          format == PIPE_FORMAT_L8_UNORM ||
          format == PIPE_FORMAT_I8_UNORM ||
          format == PIPE_FORMAT_A8_UNORM;
}

/* Legacy A/L/I carriers whose only use is a buffer (texel) texture.  st's
 * format rows (st_format.c) list them first for the 16-bit and integer
 * legacy GL formats, and the buffer path only needs an image descriptor.
 * Image targets keep the RGBA16/DEFAULT_* fallback: these formats are
 * sampler-only, so a texture created with one has neither a draw contract
 * nor a colour-target form. */
bool
loong_legacy_buffer_only_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_A16_UNORM:
   case PIPE_FORMAT_L16_UNORM:
   case PIPE_FORMAT_I16_UNORM:
   case PIPE_FORMAT_A16_SNORM:
   case PIPE_FORMAT_L16_SNORM:
   case PIPE_FORMAT_I16_SNORM:
   case PIPE_FORMAT_L16A16_UNORM:
   case PIPE_FORMAT_L16A16_SNORM:
   case PIPE_FORMAT_A8_SNORM:
   case PIPE_FORMAT_L8_SNORM:
   case PIPE_FORMAT_I8_SNORM:
   case PIPE_FORMAT_L8A8_SNORM:
   case PIPE_FORMAT_A8_SINT:
   case PIPE_FORMAT_L8_SINT:
   case PIPE_FORMAT_I8_SINT:
   case PIPE_FORMAT_A16_SINT:
   case PIPE_FORMAT_L16_SINT:
   case PIPE_FORMAT_I16_SINT:
   case PIPE_FORMAT_A32_SINT:
   case PIPE_FORMAT_L32_SINT:
   case PIPE_FORMAT_I32_SINT:
   case PIPE_FORMAT_A8_UINT:
   case PIPE_FORMAT_L8_UINT:
   case PIPE_FORMAT_I8_UINT:
   case PIPE_FORMAT_A16_UINT:
   case PIPE_FORMAT_L16_UINT:
   case PIPE_FORMAT_I16_UINT:
   case PIPE_FORMAT_A32_UINT:
   case PIPE_FORMAT_L32_UINT:
   case PIPE_FORMAT_I32_UINT:
   case PIPE_FORMAT_L8A8_SINT:
   case PIPE_FORMAT_L16A16_SINT:
   case PIPE_FORMAT_L32A32_SINT:
   case PIPE_FORMAT_L8A8_UINT:
   case PIPE_FORMAT_L16A16_UINT:
   case PIPE_FORMAT_L32A32_UINT:
      return true;
   default:
      return false;
   }
}

/* RGTC1 and LATC1 (respectively RGTC2/LATC2) differ only in the channel
 * semantics of the decoded block, not in the stored block, and every one of
 * them takes the same image data format here. */
bool
loong_format_is_rgtc1(enum pipe_format format)
{
   return format == PIPE_FORMAT_RGTC1_UNORM ||
          format == PIPE_FORMAT_RGTC1_SNORM ||
          format == PIPE_FORMAT_LATC1_UNORM ||
          format == PIPE_FORMAT_LATC1_SNORM;
}

bool
loong_format_is_rgtc2(enum pipe_format format)
{
   return format == PIPE_FORMAT_RGTC2_UNORM ||
          format == PIPE_FORMAT_RGTC2_SNORM ||
          format == PIPE_FORMAT_LATC2_UNORM ||
          format == PIPE_FORMAT_LATC2_SNORM;
}

bool
loong_resource_view_format_compatible(enum pipe_format resource_format,
                                      enum pipe_format view_format)
{
   return resource_format == view_format ||
          (resource_format == PIPE_FORMAT_S8_UINT_Z24_UNORM &&
           view_format == PIPE_FORMAT_X8Z24_UNORM) ||
          (resource_format == PIPE_FORMAT_L8A8_UNORM &&
           view_format == PIPE_FORMAT_R8G8_UNORM) ||
          ((resource_format == PIPE_FORMAT_R8G8B8A8_SRGB ||
            resource_format == PIPE_FORMAT_R8G8B8A8_UNORM) &&
           (view_format == PIPE_FORMAT_R8G8B8A8_SRGB ||
            view_format == PIPE_FORMAT_R8G8B8A8_UNORM)) ||
          ((resource_format == PIPE_FORMAT_B8G8R8A8_SRGB ||
            resource_format == PIPE_FORMAT_B8G8R8A8_UNORM) &&
           (view_format == PIPE_FORMAT_B8G8R8A8_SRGB ||
            view_format == PIPE_FORMAT_B8G8R8A8_UNORM)) ||
          ((resource_format == PIPE_FORMAT_A8B8G8R8_SRGB ||
            resource_format == PIPE_FORMAT_A8B8G8R8_UNORM) &&
           (view_format == PIPE_FORMAT_A8B8G8R8_SRGB ||
            view_format == PIPE_FORMAT_A8B8G8R8_UNORM)) ||
          (loong_format_is_r8_storage(resource_format) &&
           loong_format_is_r8_storage(view_format)) ||
          /* LATC1/LATC2 and RGTC1/RGTC2 are the same stored blocks - this
           * driver maps both halves of each pair to one image data format -
           * so a view may cross the pair.  Mesa's LATC readback relies on
           * it: st_GetTexSubImage decompresses an LATC1 texture through an
           * RGTC1 view. */
          (loong_format_is_rgtc1(resource_format) &&
           loong_format_is_rgtc1(view_format)) ||
          (loong_format_is_rgtc2(resource_format) &&
           loong_format_is_rgtc2(view_format));
}


bool
loong_depth_format_supported(enum pipe_format format)
{
   return format == PIPE_FORMAT_X8Z24_UNORM ||
          format == PIPE_FORMAT_Z16_UNORM ||
          format == PIPE_FORMAT_S8_UINT_Z24_UNORM ||
          format == PIPE_FORMAT_Z32_FLOAT ||
          format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
}

/* Depth formats without a native carrier (D16) are stored on the 4-byte
 * Z24 carrier; every storage-geometry computation (strides, tile-2
 * addressing, transfer staging) must use the carrier format, while
 * descriptor packing keeps the exposed format. */
enum pipe_format
loong_storage_format(enum pipe_format format)
{
   /* The depth unit drops writes with the Z24 carriers on D16-carrier
    * surfaces but accepts Z32_FLOAT, so D16 rides the float carrier. */
   if (format == PIPE_FORMAT_Z16_UNORM)
      return PIPE_FORMAT_Z32_FLOAT;
   /* No native 16-bit packed colour tuple: the exposed texel is 16-bit but
    * the storage is the RGBA8 carrier (see loong_packed16_convert). */
   if (format == PIPE_FORMAT_B5G5R5A1_UNORM)
      return PIPE_FORMAT_R8G8B8A8_UNORM;
   return format;
}

bool
loong_image_target_supported(enum pipe_texture_target target)
{
   return target == PIPE_TEXTURE_1D || target == PIPE_TEXTURE_2D ||
          target == PIPE_TEXTURE_3D || target == PIPE_TEXTURE_RECT ||
          target == PIPE_TEXTURE_CUBE || loong_array_target(target);
}

unsigned
loong_resource_level_layers(const struct pipe_resource *resource,
                            unsigned level)
{
   if (resource->target == PIPE_TEXTURE_3D)
      return u_minify(resource->depth0, level);
   return resource->array_size;
}

bool
loong_image_template_supported(const struct pipe_resource *tmpl)
{
   const unsigned base_color_bind =
      PIPE_BIND_RENDER_TARGET | PIPE_BIND_DISPLAY_TARGET |
      PIPE_BIND_SCANOUT | PIPE_BIND_SHARED | PIPE_BIND_LINEAR |
      PIPE_BIND_BLENDABLE;
   const unsigned depth_bind = PIPE_BIND_DEPTH_STENCIL |
                               PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR;

   /* Mirror of the X8Z24 + render-target rule in
    * loong_resource_is_format_supported: the EGL-image depth renderbuffer is a
    * plain 2D level-0 image, and a rule the predicate accepts but this test
    * refuses would surface as a failed creation instead. */
   if (tmpl && tmpl->format == PIPE_FORMAT_X8Z24_UNORM &&
       tmpl->nr_samples == 0 && tmpl->nr_storage_samples == 0 &&
       tmpl->target == PIPE_TEXTURE_2D && tmpl->last_level == 0 &&
       (tmpl->bind & PIPE_BIND_RENDER_TARGET) &&
       !(tmpl->bind & ~(PIPE_BIND_RENDER_TARGET | PIPE_BIND_DEPTH_STENCIL |
                        PIPE_BIND_SAMPLER_VIEW)))
      return tmpl->width0 && tmpl->width0 <= 8192 && tmpl->height0 &&
             tmpl->height0 <= 8192 && tmpl->depth0 == 1 && tmpl->array_size == 1;
   struct loong_format_info format;
   if (!tmpl || !loong_resource_get_format_info(tmpl->format, &format))
      return false;
   if (loong_legacy_buffer_only_format(tmpl->format))
      return false;
   if ((tmpl->bind & PIPE_BIND_BLENDABLE) &&
       !loong_color_blendable_format(tmpl->format))
      return false;
   if (loong_integer_sampled_format(tmpl->format) &&
       tmpl->nr_samples <= 1 && tmpl->nr_storage_samples <= 1 &&
       (!loong_integer_sampled_target(tmpl->target) ||
        !(tmpl->bind & (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW)) ||
        (tmpl->bind & ~(PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW)) ||
        ((tmpl->bind & PIPE_BIND_RENDER_TARGET) &&
         !(tmpl->bind & PIPE_BIND_SAMPLER_VIEW))))
      return false;
   if (tmpl->nr_samples > 1 || tmpl->nr_storage_samples > 1) {
      const unsigned allowed_bind = PIPE_BIND_RENDER_TARGET |
                                    PIPE_BIND_SAMPLER_VIEW |
                                    PIPE_BIND_BLENDABLE;
      /* Keep this list identical to loong_resource_is_format_supported:
       * a format the predicate accepts but the template rejects turns the
       * intended fallback into a failed resource creation.
       *
       * Every sampled colour carrier the descriptor can describe, not just
       * the 8-bit RGBA ones: the hardware takes float, unorm and snorm
       * carriers at 2x/4x on 2D and 2D-array targets, and loong_msaa_layout
       * sizes the sample rows from the storage block size, so it is
       * format-generic.
       *
       * It stays limited to formats the format table calls colour, which is
       * exactly the set st's default_bindings() (st_cb_texture.c:883) can ask
       * for with PIPE_BIND_RENDER_TARGET: st picks the sample count with a
       * SAMPLER_VIEW-only query, but a texture a format cannot bind as a
       * render target ends up without that bit and the framebuffer update
       * asserts in st_update_framebuffer_state.  The whole sampled set would
       * need single-sample render-target support for those formats first. */
      const bool ordinary =
         (tmpl->target == PIPE_TEXTURE_2D ||
          tmpl->target == PIPE_TEXTURE_2D_ARRAY) &&
         format.sampled && format.color && !format.depth &&
         !util_format_is_pure_integer(tmpl->format) &&
         !util_format_is_compressed(tmpl->format) &&
         (tmpl->bind &
          (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW)) &&
         !(tmpl->bind & ~allowed_bind);
      /* Integer multisample targets cover the array target for both the
       * sampled and the render-target-only binding, mirroring
       * loong_resource_is_format_supported. */
      const bool integer_sampled =
         (tmpl->target == PIPE_TEXTURE_2D ||
          tmpl->target == PIPE_TEXTURE_2D_ARRAY) &&
         loong_integer_msaa_sampled_format(tmpl->format) &&
         (tmpl->bind &
          (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW)) &&
         !(tmpl->bind & ~(PIPE_BIND_RENDER_TARGET |
                          PIPE_BIND_SAMPLER_VIEW));
      const bool depth_msaa =
         (tmpl->target == PIPE_TEXTURE_2D ||
          tmpl->target == PIPE_TEXTURE_2D_ARRAY) &&
         loong_depth_format_supported(tmpl->format) &&
         (tmpl->bind & PIPE_BIND_DEPTH_STENCIL) &&
         !(tmpl->bind & ~(PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW |
                          PIPE_BIND_LINEAR));
      return (ordinary || integer_sampled || depth_msaa) &&
             tmpl->width0 && tmpl->width0 <= 8192 &&
             tmpl->height0 && tmpl->height0 <= 8192 && tmpl->depth0 == 1 &&
             tmpl->array_size &&
             tmpl->array_size <= LOONG_MAX_ARRAY_LAYERS &&
             (tmpl->target == PIPE_TEXTURE_2D_ARRAY || tmpl->array_size == 1) &&
             tmpl->last_level == 0 &&
             tmpl->nr_samples == 4 && tmpl->nr_storage_samples == 4;
   }
   unsigned color_bind = base_color_bind;
   if (format.sampled &&
       (tmpl->target == PIPE_TEXTURE_1D ||
        tmpl->target == PIPE_TEXTURE_2D ||
        tmpl->target == PIPE_TEXTURE_RECT))
      color_bind |= PIPE_BIND_SAMPLER_VIEW;

   const bool array = loong_array_target(tmpl->target);
   const bool cube = tmpl->target == PIPE_TEXTURE_CUBE;
   if (!loong_image_target_supported(tmpl->target) || !tmpl->width0 ||
       !tmpl->height0 || !tmpl->depth0 ||
       (tmpl->target != PIPE_TEXTURE_3D && tmpl->depth0 != 1) ||
       (array ? (!tmpl->array_size ||
                 tmpl->array_size > LOONG_MAX_ARRAY_LAYERS)
              : cube ? tmpl->array_size != 6 : tmpl->array_size != 1) ||
       tmpl->last_level >= LOONG_MAX_MIP_LEVELS || tmpl->nr_samples > 1 ||
       tmpl->nr_storage_samples > 1 || !tmpl->bind)
      return false;

   if (cube) {
      const unsigned max_level = util_logbase2(tmpl->width0);
      /* A depth cube face is a plain 2D depth image laid out exactly like an
       * array layer, so the depth-array rule applies here too: depth-stencil
       * and sampler bindings only, never a colour target. */
      const bool depth_cube =
         format.depth &&
         (tmpl->bind & (PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW)) &&
         !(tmpl->bind & ~(PIPE_BIND_DEPTH_STENCIL |
                          PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR));
      /* Legacy luminance/intensity formats have no .color (they sample as
       * R8/RG8 views); cube faces are plain 2D samples per face, so the
       * sampled capability is what matters. */
      /* Cube faces ride the same per-face 2D image layout as array layers,
       * so the face limit is the advertised GL_MAX_CUBE_MAP_TEXTURE_SIZE
       * (2048), which has to stay creatable. */
      return tmpl->width0 == tmpl->height0 && tmpl->width0 <= 2048 &&
             tmpl->last_level <= max_level && format.sampled &&
             (depth_cube ||
              (!format.depth &&
               !(tmpl->bind & ~(PIPE_BIND_SAMPLER_VIEW |
                                PIPE_BIND_RENDER_TARGET |
                                PIPE_BIND_BLENDABLE))));
   }

   if (array) {
      const unsigned max_level =
         util_logbase2(MAX2(tmpl->width0, tmpl->height0));
      /* A 1D array layer is a width x 1 2D image on the same linear chain
       * the plain 1D depth textures use, so depth carriers are legal for
       * both array targets.  Rejecting them here while
       * loong_resource_is_format_supported() accepted them made glTexImage
       * report GL_OUT_OF_MEMORY; refusing them in both left the
       * GL_DEPTH_COMPONENT row of format_map with no supported candidate and
       * tripped _mesa_choose_texture_format's "f != MESA_FORMAT_NONE"
       * assert.  Depth carriers therefore ride the ordinary sampled-colour
       * test below.  Block-compressed array images are accepted here too,
       * matching the predicate's layered arm.
       *
       * Keep this rule identical to loong_resource_is_format_supported:
       * a format the predicate accepts but the template rejects turns the
       * intended fallback into a failed resource creation (GL_OUT_OF_MEMORY
       * on the application side).  Both arms carry every sampled colour
       * format, which keeps the single-candidate rows of the format_map from
       * leaving _mesa_choose_texture_format without any MESA_FORMAT. */
      return tmpl->width0 <= 8192 && tmpl->height0 <= 8192 &&
             (tmpl->target != PIPE_TEXTURE_1D_ARRAY || tmpl->height0 == 1) &&
             tmpl->last_level <= max_level && format.sampled &&
             !(tmpl->bind & ~(PIPE_BIND_SAMPLER_VIEW |
                              PIPE_BIND_RENDER_TARGET |
                              PIPE_BIND_BLENDABLE |
                              PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_LINEAR));
   }

   /* Sampled-only legacy formats (A8/L8/L8A8) ride the same 3D tile-2
    * chain as the R8/RG8 storage they sample as: GL_ALPHA, GL_LUMINANCE and
    * GL_LUMINANCE_ALPHA 3D textures are legal GL 1.2 targets, and Mesa asks
    * for a8_unorm / l8_unorm / l8a8_unorm with a sampler-only binding;
    * glTexImage3D would otherwise report GL_OUT_OF_MEMORY.  Render targets
    * keep requiring a colour format, and block-compressed 3D images stay
    * unsupported (their block geometry does not fit the texel-based 3D
    * layout below). */
   if (tmpl->target == PIPE_TEXTURE_3D)
      return tmpl->width0 <= LOONG_MAX_TEXTURE_3D_SIZE &&
             tmpl->height0 <= LOONG_MAX_TEXTURE_3D_SIZE &&
             tmpl->depth0 <= LOONG_MAX_TEXTURE_3D_SIZE &&
             tmpl->last_level <=
                util_logbase2(MAX3(tmpl->width0, tmpl->height0,
                                   tmpl->depth0)) &&
             format.sampled && !format.depth &&
             !util_format_is_compressed(tmpl->format) &&
             !(tmpl->bind & ~(PIPE_BIND_SAMPLER_VIEW |
                              PIPE_BIND_RENDER_TARGET |
                              PIPE_BIND_BLENDABLE)) &&
             (!(tmpl->bind & PIPE_BIND_RENDER_TARGET) || format.color);

   if (!((format.color && !(tmpl->bind & ~color_bind)) ||
         (format.depth && (tmpl->bind & PIPE_BIND_DEPTH_STENCIL) &&
          !(tmpl->bind & ~depth_bind)) ||
         (format.sampled && !format.color &&
          !(tmpl->bind & ~(PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR))) ||
         /* Block-compressed carriers: mirror
          * loong_resource_is_format_supported (st creates the resource with
          * the compressed format even when it emulates the format). */
         (util_format_is_compressed(tmpl->format) &&
          (tmpl->bind & PIPE_BIND_SAMPLER_VIEW) &&
          !(tmpl->bind & ~(PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR)))))
      return false;

   if (format.color && loong_color_tile2_format(tmpl->format) &&
       (tmpl->bind & PIPE_BIND_RENDER_TARGET) &&
       (tmpl->bind & (PIPE_BIND_DISPLAY_TARGET | PIPE_BIND_SCANOUT |
                      PIPE_BIND_SHARED | PIPE_BIND_LINEAR)))
      return false;

   if (!tmpl->last_level)
      return true;

   const unsigned max_level = util_logbase2(MAX2(tmpl->width0, tmpl->height0));
   return (tmpl->target == PIPE_TEXTURE_1D ||
           tmpl->target == PIPE_TEXTURE_2D) && format.sampled &&
          tmpl->last_level <= max_level &&
          !(tmpl->bind & (PIPE_BIND_DISPLAY_TARGET | PIPE_BIND_SCANOUT |
                          PIPE_BIND_SHARED | PIPE_BIND_LINEAR));
}

bool
loong_resource_is_format_supported(enum pipe_format format,
                                   enum pipe_texture_target target,
                                   unsigned sample_count,
                                   unsigned storage_sample_count,
                                   unsigned bindings)
{
   /* Native block-compressed layers are not laid out correctly: the tile-2
    * layer arm addresses texels rather than 4x4 blocks, so glCopyTexImage2D
    * into a compressed cube/array would write the wrong layer.  Report RGTC
    * unsupported so st/mesa keeps the compressed image and decompresses it
    * in software; the EXT_texture_compression_rgtc extension stays
    * advertised.  LATC stays native because its signed fallback
    * (L8_SNORM/L8A8_SNORM) is buffer-only here. */
   /* glEGLImageTargetRenderbufferStorage on a depth-only EGL image asks
    * is_format_supported(X8Z24_UNORM, ..., PIPE_BIND_RENDER_TARGET) through
    * st_get_egl_image; refusing it surfaces as GL_INVALID_OPERATION at the
    * application.  The acceptance is scoped to this one format and the
    * renderbuffer bind: widening the render-target bit for every depth
    * format changes how st builds the default framebuffer's depth buffer.
    * loong_image_template_supported carries the identical rule (a format
    * accepted here but refused there turns the fallback into a failed
    * resource creation). */
   if (format == PIPE_FORMAT_X8Z24_UNORM && sample_count == 0 &&
       target == PIPE_TEXTURE_2D &&
       (bindings & PIPE_BIND_RENDER_TARGET) &&
       !(bindings & ~(PIPE_BIND_RENDER_TARGET | PIPE_BIND_DEPTH_STENCIL |
                      PIPE_BIND_SAMPLER_VIEW)))
      return true;
   switch (format) {
   case PIPE_FORMAT_RGTC1_UNORM:
   case PIPE_FORMAT_RGTC1_SNORM:
   case PIPE_FORMAT_RGTC2_UNORM:
   case PIPE_FORMAT_RGTC2_SNORM:
      return false;
   default:
      break;
   }
   if (target != PIPE_BUFFER && loong_legacy_buffer_only_format(format))
      return false;
   if (MAX2(sample_count, 1) != MAX2(storage_sample_count, 1))
      return false;
   /* The 16-bit packed colour carrier has no multisample map path, so keep it
    * single-sample only; multisample GL_RGB5_A1 still falls back to RGBA8. */
   if (format == PIPE_FORMAT_B5G5R5A1_UNORM && sample_count > 1)
      return false;
   /* Advertise B5G5R5A1 for render targets only.  As a *sampler* format it
    * becomes st's fallback candidate for the legacy RGB5 and R3_G3_B2 rows
    * (their st_format fallback lists name PIPE_FORMAT_B5G5R5A1_UNORM), which
    * silently changes those textures' quantization.  Renderbuffers ask with
    * PIPE_BIND_RENDER_TARGET alone, so this keeps the renderbuffer path
    * working without disturbing any texture row. */
   if (format == PIPE_FORMAT_B5G5R5A1_UNORM &&
       ((bindings & PIPE_BIND_SAMPLER_VIEW) ||
        !(bindings & PIPE_BIND_RENDER_TARGET)))
      return false;
   if (sample_count > 1) {
      if (sample_count != 4 || storage_sample_count != 4)
         return false;
      /* Mesa's renderbuffer storage search never queries one sample once
       * MaxSamples > 1, so every renderable format must resolve at some
       * multisample count or its renderbuffers end up as
       * MESA_FORMAT_NONE (FRAMEBUFFER_UNSUPPORTED).  The sRGB carriers share
       * the RGBA8 tile-2 storage of the plain form and only differ in the
       * image descriptor's number format. */
      struct loong_format_info msaa_info;
      const bool ordinary =
         (target == PIPE_TEXTURE_2D || target == PIPE_TEXTURE_2D_ARRAY) &&
         loong_resource_get_format_info(format, &msaa_info) &&
         msaa_info.sampled && msaa_info.color && !msaa_info.depth &&
         !util_format_is_pure_integer(format) &&
         !util_format_is_compressed(format) &&
         (bindings & (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW)) &&
         !(bindings & ~(PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW |
                        PIPE_BIND_BLENDABLE));
      /* Integer multisample render targets cover the array target too: a
       * per-sample read of every (layer, sample) has to work.  Restricting
       * this to PIPE_TEXTURE_2D made those draws fail the framebuffer
       * contract before submission ("framebuffer is outside the supported
       * draw contract"), so every sample read back zero. */
      const bool integer_sampled =
         (target == PIPE_TEXTURE_2D || target == PIPE_TEXTURE_2D_ARRAY) &&
         loong_integer_msaa_sampled_format(format) &&
         (bindings & (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW)) &&
         !(bindings & ~(PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW));
      const bool depth_msaa =
         (target == PIPE_TEXTURE_2D || target == PIPE_TEXTURE_2D_ARRAY) &&
         loong_depth_format_supported(format) &&
         (bindings & (PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW)) &&
         !(bindings & ~(PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW |
                        PIPE_BIND_LINEAR));
      if (!ordinary && !integer_sampled && !depth_msaa)
         return false;
      return true;
   }

   if (target == PIPE_BUFFER && (bindings & PIPE_BIND_SAMPLER_VIEW)) {
      /* Texel (buffer) texture: a buffer sampled view of any sampled format
       * (not just integer).  The view reads the buffer through the texel /
       * scalar-buffer descriptor path. */
      struct loong_format_info tb_info;
      if (loong_resource_get_format_info(format, &tb_info) && tb_info.sampled &&
          !(bindings & ~(PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_VERTEX_BUFFER |
                         PIPE_BIND_INDEX_BUFFER | PIPE_BIND_VERTEX_STATE |
                         PIPE_BIND_CONSTANT_BUFFER | PIPE_BIND_SHADER_BUFFER |
                         PIPE_BIND_LINEAR)))
         return true;
   }
   if (target == PIPE_BUFFER && loong_integer_sampled_format(format))
      return bindings == PIPE_BIND_SAMPLER_VIEW;
   if (target == PIPE_BUFFER)
      return bindings &&
                            (format == PIPE_FORMAT_R8_UNORM
                                 ? !(bindings & PIPE_BIND_VERTEX_BUFFER)
                                 : loong_vertex_element_format_supported(format) &&
                                     (bindings & PIPE_BIND_VERTEX_BUFFER)) &&
            !(bindings & ~(PIPE_BIND_VERTEX_BUFFER |
                           PIPE_BIND_INDEX_BUFFER |
                           PIPE_BIND_VERTEX_STATE |
                           PIPE_BIND_CONSTANT_BUFFER |
                           PIPE_BIND_SHADER_BUFFER |
                           PIPE_BIND_RENDER_TARGET |
                            PIPE_BIND_SAMPLER_VIEW |
                            PIPE_BIND_COMMAND_ARGS_BUFFER |
                            PIPE_BIND_QUERY_BUFFER | PIPE_BIND_CUSTOM |
                            PIPE_BIND_LINEAR));

   if (!loong_image_target_supported(target) || !bindings)
      return false;

   /* This predicate decides which format st_choose_format picks out of a
    * format_map row; loong_image_template_supported decides whether the
    * resource is actually created.  Claiming more than the template accepts
    * turns the intended fallback into GL_OUT_OF_MEMORY, so the target arms
    * below mirror the template's.  The 3D arm of the template takes neither
    * depth nor a block-compressed image (their block geometry does not fit
    * the texel 3D layout). */
   if (target == PIPE_TEXTURE_3D) {
      struct loong_format_info tinfo;
      if (!loong_resource_get_format_info(format, &tinfo))
         return false;
      if (tinfo.depth || util_format_is_compressed(format))
         return false;
   }

   const unsigned base_color_bind =
      PIPE_BIND_RENDER_TARGET | PIPE_BIND_DISPLAY_TARGET |
      PIPE_BIND_SCANOUT | PIPE_BIND_SHARED | PIPE_BIND_LINEAR |
      PIPE_BIND_BLENDABLE;
   const unsigned depth_bind = PIPE_BIND_DEPTH_STENCIL |
                               PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR;
   struct loong_format_info info;
   if (!loong_resource_get_format_info(format, &info))
      return false;
   /* A 2-byte 16-bit-component format (R16F, R16I, R16UI) keeps the colour
    * render-target binding.  PBO transfers no longer render into the
    * destination texture (they are a direct buffer-to-image copy,
    * loong_transfer.c), and a draw exports the surface's own format, so the
    * 32-bit export word cannot spill into a neighbouring pixel.  A 16-bit
    * format that rides a wider carrier (B5G5R5A1 on RGBA8) stores four bytes
    * per pixel and keeps the binding for the same reason. */
   if ((bindings & PIPE_BIND_BLENDABLE) &&
       !loong_color_blendable_format(format))
      return false;
   if (loong_integer_sampled_format(format))
      /* Keep the render-target target set identical to
       * loong_image_template_supported: that predicate accepts an integer
       * RECT render target (PIPE_TEXTURE_RECT is in
       * loong_integer_sampled_target) and creates the resource, so denying
       * it here only makes the two disagree - the framebuffer is reported
       * complete and then rejected at draw time ("framebuffer is outside the
       * supported draw contract").
       *
       * 2D-array and 3D integer render targets join the list for the same
       * reason: the template's layered and 3D arms accept every sampled
       * format (the array arm's "format.sampled" test does not exclude
       * pure-integer carriers, and the 3D arm only requires format.color),
       * so glTexImage2DArray/glTexImage3D with an explicit integer internal
       * format creates the resource and st reports the framebuffer complete.
       * Denying the render-target binding here then rejects every draw into
       * it while the identical draw into a 2D integer target works.  The 3D
       * case rides the per-layer tile-2 layout the non-integer 3D render
       * targets use.
       *
       * A cube face is not a layer in that sense: the template's cube arm
       * accepts every sampled non-depth format as a render target, and st
       * stores one face as a plain 2D image (loong_resource_level_layers
       * indexes the face).  Denying CUBE here would make the predicate and
       * the template disagree, and it costs st/mesa the blit path for
       * glCopyTexImage2D() into an integer cube face:
       * st_CopyTexSubImage() picks its software path whenever
       * is_format_supported(dst_format, target, ..., PIPE_BIND_RENDER_TARGET)
       * fails (st_cb_texture.c:3112), and that fallback reads the colour
       * renderbuffer as GL_RGBA/GL_FLOAT and texstores it back.  The
       * intermediate is float-only, so every pure-integer destination loses
       * its value. */
      return loong_integer_sampled_target(target) &&
             (bindings &
              (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW)) &&
             !(bindings & ~(PIPE_BIND_RENDER_TARGET |
                            PIPE_BIND_SAMPLER_VIEW)) &&
             (!(bindings & PIPE_BIND_RENDER_TARGET) ||
              target == PIPE_TEXTURE_2D || target == PIPE_TEXTURE_RECT ||
              target == PIPE_TEXTURE_CUBE ||
              target == PIPE_TEXTURE_2D_ARRAY ||
              target == PIPE_TEXTURE_3D);
   /* Legacy luminance/intensity/alpha formats sample as R8/RG8 views with
    * a replicating swizzle.  The template's generic and 3D arms carry them
    * (a cube face rides the cube arm below), but its array arm does not, so
    * a layered sample stops here and goes through the colour list instead. */
   if (info.sampled && !info.color && !loong_layered_target(target) &&
       !(bindings & ~(PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR)))
      return true;
   if (loong_array_target(target) || target == PIPE_TEXTURE_CUBE) {
      const bool array = loong_array_target(target);
      /* Depth carriers follow the template arms exactly: an array target
       * needs the depth-stencil binding, a cube face takes the plain
       * sampled form as well. */
      const bool depth_array =
         array && info.depth &&
         (bindings & (PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW)) &&
         !(bindings & ~(PIPE_BIND_DEPTH_STENCIL |
                        PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR));
      const bool depth_cube =
         !array && info.depth &&
         (bindings & (PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW)) &&
         !(bindings & ~(PIPE_BIND_DEPTH_STENCIL |
                        PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR));
      const bool depth_carrier = depth_array || depth_cube;
      /* Cube faces and array layers sample as plain 2D images, so any
       * sampled format works for SAMPLER_VIEW; render targets stay on
       * the whitelisted tile-2 color formats.
       *
       * The arm carries every sampled format whose descriptor the format
       * info table can describe, not just the colour ones: several
       * format_map rows hold a single format (GL_RGBA32F, GL_RGBA32I/32UI,
       * GL_RGB9_E5 holds R9G9B9E5_FLOAT, GL_RGBA8_SNORM holds
       * R8G8B8A8_SNORM), so a narrower arm leaves st_ChooseTextureFormat
       * returning MESA_FORMAT_NONE and _mesa_choose_texture_format tripping
       * its "f != MESA_FORMAT_NONE" assert.  st retries the row with
       * PIPE_BIND_SAMPLER_VIEW alone (st_format.c:1456), so a sampled-only
       * arm is enough to keep the row non-empty.
       *
       * st/mesa asks for PIPE_BIND_RENDER_TARGET with every texture, so a
       * render-target-gated arm reaches creation and every such texture ends
       * in GL_OUT_OF_MEMORY instead.
       *
       * The render-target side stays colour-only on purpose, and that
       * asymmetry with the creation predicate is the safe direction: st first
       * asks the row with PIPE_BIND_RENDER_TARGET and only retries with
       * PIPE_BIND_SAMPLER_VIEW when nothing matched, so a non-colour format
       * keeps the row non-empty (no assert) while a layer that must be
       * renderable keeps falling back to a colour format.
       *
       * Block-compressed layers are emulated by st/mesa (it keeps the
       * compressed image and decompresses on upload) but it still creates
       * the resource with the compressed pipe format, so the predicate has
       * to accept it or st_texture_create asserts - the GL_RGTC1/LATC
       * format_map rows carry a single, compressed candidate.  The layered
       * layout below is texel-based, so no other compressed form is
       * accepted. */
      const bool layer_format_ok =
         (info.sampled && !util_format_is_compressed(format) &&
          (info.color || !(bindings & PIPE_BIND_RENDER_TARGET))) ||
         (util_format_is_compressed(format) &&
          (bindings & PIPE_BIND_SAMPLER_VIEW) &&
          !(bindings & ~(PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR))) ||
         depth_carrier;
      return layer_format_ok && info.sampled &&
             !(bindings & ~(PIPE_BIND_SAMPLER_VIEW |
                            PIPE_BIND_RENDER_TARGET |
                            PIPE_BIND_BLENDABLE |
                            PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_LINEAR));
   }
   if (target == PIPE_TEXTURE_3D)
      return info.sampled && info.color && !info.depth &&
             !(bindings & ~(PIPE_BIND_SAMPLER_VIEW |
                            PIPE_BIND_RENDER_TARGET |
                            PIPE_BIND_BLENDABLE)) &&
             (!(bindings & PIPE_BIND_RENDER_TARGET) || info.color);
   unsigned color_bind = base_color_bind;
   if (info.sampled &&
       (target == PIPE_TEXTURE_1D || target == PIPE_TEXTURE_2D ||
        target == PIPE_TEXTURE_RECT))
      color_bind |= PIPE_BIND_SAMPLER_VIEW;
   if (info.color && loong_color_tile2_format(format) &&
       (bindings & PIPE_BIND_RENDER_TARGET) &&
       (bindings & (PIPE_BIND_DISPLAY_TARGET | PIPE_BIND_SCANOUT |
                    PIPE_BIND_SHARED | PIPE_BIND_LINEAR)))
      return false;
   return (info.color && !(bindings & ~color_bind)) ||
          (info.depth && (bindings & PIPE_BIND_DEPTH_STENCIL) &&
           !(bindings & ~depth_bind));
}

