/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_DESCRIPTOR_H
#define LOONG_DESCRIPTOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "lco_compile.h"
#include "util/format/u_formats.h"

enum {
   LOONG_DESCRIPTOR_SLOT_SIZE = 0x40,
   LOONG_DESCRIPTOR_SAMPLER_OFFSET = 0x30,
   LOONG_BUFFER_DESCRIPTOR_DWORDS = 4,
   LOONG_IMAGE_DESCRIPTOR_DWORDS = 8,
   LOONG_SAMPLER_DESCRIPTOR_DWORDS = 4,
};

enum loong_buffer_number_format {
   LOONG_BUFFER_NUMBER_FORMAT_UNORM = 0,
   LOONG_BUFFER_NUMBER_FORMAT_SNORM = 1,
   LOONG_BUFFER_NUMBER_FORMAT_USCALED = 2,
   LOONG_BUFFER_NUMBER_FORMAT_SSCALED = 3,
   LOONG_BUFFER_NUMBER_FORMAT_UINT = 4,
   LOONG_BUFFER_NUMBER_FORMAT_SINT = 5,
   LOONG_BUFFER_NUMBER_FORMAT_FLOAT = 7,
};

enum loong_buffer_data_format {
   LOONG_BUFFER_DATA_FORMAT_R8 = 1,
   LOONG_BUFFER_DATA_FORMAT_R16 = 2,
   LOONG_BUFFER_DATA_FORMAT_RG8 = 3,
   LOONG_BUFFER_DATA_FORMAT_R32 = 4,
   LOONG_BUFFER_DATA_FORMAT_RG16 = 5,
   LOONG_BUFFER_DATA_FORMAT_RGBA8 = 10,
   LOONG_BUFFER_DATA_FORMAT_RG32 = 11,
   LOONG_BUFFER_DATA_FORMAT_RGBA16 = 12,
   LOONG_BUFFER_DATA_FORMAT_RGB32 = 13,
   LOONG_BUFFER_DATA_FORMAT_RGBA32 = 14,
};

enum {
   LOONG_BORDER_TABLE_SIZE = 0x10000,
   LOONG_BORDER_COLOR_POINTER = 2,
   /* Border table entries are addressed at pointer*8; the sampled texel
    * area starts 16 bytes into that entry and is read as one texel of the
    * sampled image format. */
   LOONG_BORDER_ENTRY_TEXEL_OFFSET = 16,
   LOONG_BORDER_ENTRY_TEXEL_BYTES = 16,
};

#define LOONG_BORDER_TABLE_ADDRESS UINT64_C(0x00000008001a8000)

struct loong_buffer_descriptor {
   uint64_t address;
   uint32_t stride;
   uint32_t size;
   uint8_t data_format;
   uint8_t number_format;
   uint8_t swizzle[4];
};

enum loong_descriptor_channel {
   LOONG_DESCRIPTOR_CHANNEL_ZERO = 0,
   LOONG_DESCRIPTOR_CHANNEL_ONE = 1,
   LOONG_DESCRIPTOR_CHANNEL_X = 4,
   LOONG_DESCRIPTOR_CHANNEL_Y = 5,
   LOONG_DESCRIPTOR_CHANNEL_Z = 6,
   LOONG_DESCRIPTOR_CHANNEL_W = 7,
};

enum loong_sampler_clamp {
   LOONG_SAMPLER_CLAMP_REPEAT = 0,
   LOONG_SAMPLER_CLAMP_MIRROR_REPEAT = 1,
   LOONG_SAMPLER_CLAMP_EDGE = 2,
   LOONG_SAMPLER_CLAMP_MIRROR_EDGE = 3,
   LOONG_SAMPLER_CLAMP_BORDER = 6,
};

enum loong_sampler_mip_filter {
   LOONG_SAMPLER_MIP_FILTER_NONE = 0,
   LOONG_SAMPLER_MIP_FILTER_NEAREST = 1,
   LOONG_SAMPLER_MIP_FILTER_LINEAR = 2,
};

struct loong_image_descriptor {
   uint64_t address;
   uint32_t width;
   uint32_t height;
   uint32_t depth;
   uint32_t pitch;
   uint32_t base_array;
   uint32_t last_array;
   uint8_t data_format;
   uint8_t number_format;
   uint8_t tiling_index;
   uint8_t base_level;
   uint8_t last_level;
   uint8_t swizzle[4];
   uint8_t type;
   bool power_of_two_pad;
};

struct loong_sampler_descriptor {
   uint8_t clamp[3];
   uint8_t compare_function;
   uint8_t mip_filter;
   uint16_t border_color_pointer;
   bool border_table_resident;
   bool min_linear;
   bool mag_linear;
   bool force_unnormalized;
   /* GL_ARB_seamless_cube_map: the hardware's cube wrap field selects
    * between per-face filtering and filtering across the cube edges, so the
    * packer derives disable_cube_wrap from this.  False keeps single-face
    * filtering, which is the sampler default. */
   bool seamless_cube_map;
   float lod_bias;
   float min_lod;
   float max_lod;
   /* LG200 anisotropic filtering fields (sampler words): 3-bit ratio (log2),
    * 3-bit threshold, 6-bit bias, and the override enable. */
   uint8_t max_anisotropy_ratio;
   uint8_t anisotropy_threshold;
   uint8_t anisotropy_bias;
   bool anisotropy_override;
};

/* Is this address inside an allocation the winsys currently owns?
 *
 * The address audit can only reject what is *below* the VA base.  An address
 * whose allocation was freed, but whose number is still in range, passes that
 * check and reaches the GPU as a protection fault at an address nothing maps
 * (fault type 4, with a page-table clear as the most recent page-table job). */
bool loong_drm_va_is_live(uint64_t address);

bool loong_pack_buffer_descriptor(
   uint32_t dst[LOONG_BUFFER_DESCRIPTOR_DWORDS],
   const struct loong_buffer_descriptor *descriptor);
/* Null (robustness2) buffer descriptors point at the device null-buffer
 * scratch (mapped memory pre-filled with the OOB sentinel) with a non-zero
 * byte size: the GPU never sees an invalid size-0 descriptor, shader memory
 * operations always hit mapped memory, and the robust LCO mask still
 * suppresses outside lanes. */
bool loong_pack_null_buffer_descriptor(
   uint32_t dst[LOONG_BUFFER_DESCRIPTOR_DWORDS], uint64_t address,
   uint32_t byte_size);
bool loong_vertex_buffer_descriptor(
   enum pipe_format format, struct loong_buffer_descriptor *descriptor);
/* Packed 10_10_10_2 vertex lowering mode, or LCO_VERTEX_INPUT_DEFAULT when
 * the format uses the hardware buffer descriptor conversion. */
enum lco_vertex_input_packed
loong_vertex_packed_format(enum pipe_format format);
bool loong_pack_image_descriptor(
   uint32_t dst[LOONG_IMAGE_DESCRIPTOR_DWORDS],
   const struct loong_image_descriptor *descriptor);
bool loong_pack_sampler_descriptor(
   uint32_t dst[LOONG_SAMPLER_DESCRIPTOR_DWORDS],
   const struct loong_sampler_descriptor *descriptor);
/* A border-table entry is 32 bytes: a float4 in bytes 0..15 that the
 * hardware does not read, and the sampled texel in the image format in bytes
 * 16..31.  The sampler's pointer field is in 8-byte units, which is why the
 * texel is written 16 bytes past the entry base. */
#define LOONG_BORDER_ENTRY_SIZE 32u
#define LOONG_BORDER_TEXEL_SIZE 16u
/* Encode one texel in the LG200 image data/number format the sampler will
 * read.  Returns false for a data format whose packing this driver does not
 * encode (packed 10/11-bit, RGB9E5, depth, RGTC), leaving the caller to fall
 * back to an 8-bit UNORM texel. */
bool loong_pack_border_color_texel(uint8_t texel[LOONG_BORDER_TEXEL_SIZE],
                                   uint8_t data_format, uint8_t number_format,
                                   const float color[4]);
bool loong_pack_border_color_table(void *table, size_t table_size,
                                   uint16_t pointer, uint8_t data_format,
                                   uint8_t number_format,
                                   const float color[4]);

#endif
