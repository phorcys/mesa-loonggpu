/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Vulkan format -> hardware image descriptor fields.
 *
 * The table is transcribed from the prototype Vulkan driver's
 * loongvk_get_format_info() (its image-format arm), which is [CODE] evidence
 * built on the vendor driver.  Only the formats this driver advertises are
 * here: a format with no verified descriptor encoding is rejected instead of
 * being given a guess.
 */
#ifndef LOONGGPU_FORMAT_H
#define LOONGGPU_FORMAT_H

#include <stdbool.h>
#include <stdint.h>

#include "vulkan/vulkan.h"
#include "util/format/u_formats.h"

struct loonggpu_image_format_info {
	uint32_t block_size;	/* backing bytes per pixel/block */
	uint8_t data_format;	/* LG200_IMAGE_DATA_FORMAT_* */
	uint8_t number_format;	/* LG200_IMAGE_NUMBER_FORMAT_* */
	uint8_t swizzle[4];	/* LG200_DESCRIPTOR_CHANNEL_* */
};

/* Single-channel descriptor format for tightly packed integer RGB fetches. */
VkFormat loonggpu_vertex_fetch_format(VkFormat format);

/* Colour-attachment hardware format, from the prototype's colour table. */
bool loonggpu_format_color_hardware(VkFormat format, uint8_t *hardware_format);

/* Colour-buffer channel select: RGBA8 0x688, BGRA8 0x60a, R32F 0xb20. */
bool loonggpu_format_color_swizzle(VkFormat format, uint16_t *swizzle);
bool loonggpu_format_swaps_export_green_blue(VkFormat format);

/* Fragment-export format nibble for the MRT format word (RGBA8 0x9, R32F 0x1). */
bool loonggpu_format_fragment_output(VkFormat format, uint8_t *output_format);
bool loonggpu_format_fragment_export(VkFormat format, uint8_t *export_format,
                                uint8_t *channels);

bool loonggpu_format_image_info(VkFormat format,
				struct loonggpu_image_format_info *info);
VkFormat loonggpu_format_expanded_color(VkFormat format);

static inline bool
loonggpu_format_is_rgba4(VkFormat format)
{
   return format == VK_FORMAT_R4G4B4A4_UNORM_PACK16 ||
          format == VK_FORMAT_B4G4R4A4_UNORM_PACK16 ||
          format == VK_FORMAT_A4R4G4B4_UNORM_PACK16 ||
          format == VK_FORMAT_A4B4G4R4_UNORM_PACK16;
}

static inline bool
loonggpu_format_uses_expanded_color(VkFormat format)
{
   return loonggpu_format_expanded_color(format) != VK_FORMAT_UNDEFINED;
}
enum loonggpu_storage_numeric_type {
   LOONGGPU_STORAGE_FLOAT,
   LOONGGPU_STORAGE_UINT,
   LOONGGPU_STORAGE_SINT,
};
#define LOONGGPU_STORAGE_FORMAT_COUNT 32
extern const enum pipe_format loonggpu_storage_formats[3][LOONGGPU_STORAGE_FORMAT_COUNT];
unsigned loonggpu_storage_format_index(enum pipe_format format);
unsigned loonggpu_storage_image_block_size(enum pipe_format format);

/* Copy-compatible: same texel size and same hardware data format (sRGB and
 * UNORM of one base format are such a pair, as Vulkan allows). */
bool loonggpu_format_copy_compatible(VkFormat src, VkFormat dst);

/* Depth attachment formats, from LG200_DEPTH_HARDWARE_FORMAT (Z24/Z32). */
bool loonggpu_format_depth_info(VkFormat format, uint8_t *hardware_format,
				uint32_t *block_size);

/* Bytes per texel for colour and depth formats alike. */
bool loonggpu_format_block_size(VkFormat format, uint32_t *block_size);

#endif /* LOONGGPU_FORMAT_H */
