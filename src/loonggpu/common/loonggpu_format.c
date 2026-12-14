/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT */
#include <string.h>

#include "lg200_cmd_pack.h"
#include "loong_descriptor.h"

#include "loonggpu_format.h"
#include "util/format/u_format.h"

VkFormat
loonggpu_vertex_fetch_format(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R8G8B8_UNORM: return VK_FORMAT_R8_UNORM;
   case VK_FORMAT_R8G8B8_SNORM: return VK_FORMAT_R8_SNORM;
   case VK_FORMAT_R8G8B8_USCALED: return VK_FORMAT_R8_USCALED;
   case VK_FORMAT_R8G8B8_SSCALED: return VK_FORMAT_R8_SSCALED;
   case VK_FORMAT_R16G16B16_UNORM: return VK_FORMAT_R16_UNORM;
   case VK_FORMAT_R16G16B16_SNORM: return VK_FORMAT_R16_SNORM;
   case VK_FORMAT_R16G16B16_USCALED: return VK_FORMAT_R16_USCALED;
   case VK_FORMAT_R16G16B16_SSCALED: return VK_FORMAT_R16_SSCALED;
   /* The formatted float load misdecodes half subnormals. Load each channel
    * as an unsigned word and widen it in the vertex shader. */
   case VK_FORMAT_R16_SFLOAT:
   case VK_FORMAT_R16G16_SFLOAT:
   case VK_FORMAT_R16G16B16_SFLOAT:
   case VK_FORMAT_R16G16B16A16_SFLOAT:
      return VK_FORMAT_R16_UINT;
   case VK_FORMAT_R8G8B8_UINT: return VK_FORMAT_R8_UINT;
   case VK_FORMAT_R8G8B8_SINT: return VK_FORMAT_R8_SINT;
   case VK_FORMAT_R16G16B16_UINT: return VK_FORMAT_R16_UINT;
   case VK_FORMAT_R16G16B16_SINT: return VK_FORMAT_R16_SINT;
   case VK_FORMAT_R64_UINT:
   case VK_FORMAT_R64_SINT:
   case VK_FORMAT_R64_SFLOAT:
   case VK_FORMAT_R64G64_UINT:
   case VK_FORMAT_R64G64_SINT:
   case VK_FORMAT_R64G64_SFLOAT:
   case VK_FORMAT_R64G64B64_UINT:
   case VK_FORMAT_R64G64B64_SINT:
   case VK_FORMAT_R64G64B64_SFLOAT:
   case VK_FORMAT_R64G64B64A64_UINT:
   case VK_FORMAT_R64G64B64A64_SINT:
   case VK_FORMAT_R64G64B64A64_SFLOAT:
      return VK_FORMAT_R32_UINT;
   default: return format;
   }
}

VkFormat
loonggpu_format_expanded_color(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R4G4_UNORM_PACK8:
   case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
   case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
   case VK_FORMAT_A4R4G4B4_UNORM_PACK16:
   case VK_FORMAT_A4B4G4R4_UNORM_PACK16:
      return VK_FORMAT_R8G8B8A8_UNORM;
   case VK_FORMAT_R8G8B8_UNORM:
      return VK_FORMAT_R8G8B8A8_UNORM;
   case VK_FORMAT_R8G8B8_SNORM:
      return VK_FORMAT_R16G16B16A16_SNORM;
   case VK_FORMAT_R8G8B8_UINT:
      return VK_FORMAT_R8G8B8A8_UINT;
   case VK_FORMAT_R8G8B8_SINT:
      return VK_FORMAT_R8G8B8A8_SINT;
   case VK_FORMAT_R8G8B8_SRGB:
      return VK_FORMAT_R8G8B8A8_SRGB;
   case VK_FORMAT_B8G8R8_UNORM:
      return VK_FORMAT_B8G8R8A8_UNORM;
   case VK_FORMAT_B8G8R8_SNORM:
      return VK_FORMAT_R16G16B16A16_SNORM;
   case VK_FORMAT_B8G8R8_UINT:
      return VK_FORMAT_B8G8R8A8_UINT;
   case VK_FORMAT_B8G8R8_SINT:
      return VK_FORMAT_B8G8R8A8_SINT;
   case VK_FORMAT_B8G8R8_SRGB:
      return VK_FORMAT_B8G8R8A8_SRGB;
   case VK_FORMAT_R16G16B16_UNORM:
      return VK_FORMAT_R16G16B16A16_UNORM;
   case VK_FORMAT_R16G16B16_SNORM:
      return VK_FORMAT_R16G16B16A16_SNORM;
   case VK_FORMAT_R16G16B16_UINT:
      return VK_FORMAT_R16G16B16A16_UINT;
   case VK_FORMAT_R16G16B16_SINT:
      return VK_FORMAT_R16G16B16A16_SINT;
   case VK_FORMAT_R16G16B16_SFLOAT:
      return VK_FORMAT_R16G16B16A16_SFLOAT;
   default:
      return VK_FORMAT_UNDEFINED;
   }
}

/*
 * Depth formats.
 *
 * The hardware encodings are in the generated command header (LG200_DEPTH_
 * HARDWARE_FORMAT): Z24 = 37, Z32_FLOAT = 38, Z24_STENCIL8 = 39,
 * Z32_FLOAT_STENCIL8 = 40. D16_UNORM uses a Z24 surface.
 */
bool loonggpu_format_depth_info(VkFormat format, uint8_t *hardware_format,
				uint32_t *block_size)
{
	switch (format) {
	/* Standalone stencil occupies the low byte of the Z24S8 surface. */
	case VK_FORMAT_S8_UINT:
	case VK_FORMAT_D16_UNORM_S8_UINT:
	case VK_FORMAT_D24_UNORM_S8_UINT:
		*hardware_format = LG200_DEPTH_HARDWARE_FORMAT_Z24_STENCIL8;
		*block_size = 4;
		return true;
	case VK_FORMAT_D16_UNORM:
	case VK_FORMAT_X8_D24_UNORM_PACK32:
		*hardware_format = LG200_DEPTH_HARDWARE_FORMAT_Z24;
		*block_size = 4;
		return true;
	case VK_FORMAT_D32_SFLOAT:
		*hardware_format = LG200_DEPTH_HARDWARE_FORMAT_Z32_FLOAT;
		*block_size = 4;
		return true;
	case VK_FORMAT_D32_SFLOAT_S8_UINT:
		*hardware_format = LG200_DEPTH_HARDWARE_FORMAT_Z32_FLOAT_STENCIL8;
		*block_size = 8;
		return true;
	default:
		return false;
	}
}

/* Bytes per texel for any format this driver can put in memory. */
bool loonggpu_format_block_size(VkFormat format, uint32_t *block_size)
{
	struct loonggpu_image_format_info info;
	uint8_t depth_format;

	if (loonggpu_format_image_info(format, &info)) {
		*block_size = info.block_size;
		return true;
	}
	return loonggpu_format_depth_info(format, &depth_format, block_size);
}

/*
 * Two formats are copy-compatible when they describe the same memory: same
 * texel size and same hardware data format.  VK_FORMAT_R8G8B8A8_SRGB and
 * VK_FORMAT_R8G8B8A8_UNORM are such a pair - Vulkan allows a copy between
 * them, only the interpretation differs - and demanding an exact format match
 * rejected a legal copy.
 */
bool loonggpu_format_copy_compatible(VkFormat src, VkFormat dst)
{
	struct loonggpu_image_format_info a, b;

	if (src == dst)
		return true;
	if (!loonggpu_format_image_info(src, &a) ||
	    !loonggpu_format_image_info(dst, &b))
		return false;

	if (loonggpu_format_uses_expanded_color(src) ||
	    loonggpu_format_uses_expanded_color(dst))
		return false;

	return a.block_size == b.block_size && a.data_format == b.data_format;
}

/*
 * Components a texture format does not carry are (0, 0, 0, 1) when sampled, and
 * the hardware takes that from the descriptor's channel selects - so a
 * one-channel format that leaves them at X/Y/Z/W samples whatever the next
 * channels of memory happen to hold (observed on the device as red in G and a
 * zero alpha).
 */
static void
loonggpu_format_image_swizzle(struct loonggpu_image_format_info *info)
{
	bool bgra = info->swizzle[0] == LG200_DESCRIPTOR_CHANNEL_Z;
	unsigned int channels;

	switch (info->data_format) {
	case LG200_IMAGE_DATA_FORMAT_R8:
	case LG200_IMAGE_DATA_FORMAT_R16:
	case LG200_IMAGE_DATA_FORMAT_R32:
		channels = 1;
		break;
	case LG200_IMAGE_DATA_FORMAT_RG8:
	case LG200_IMAGE_DATA_FORMAT_RG16:
	case LG200_IMAGE_DATA_FORMAT_RG32:
		channels = 2;
		break;
	default:
		return;	/* four channels: XYZW or the BGRA swap, already set */
	}

	info->swizzle[1] = channels >= 2 ? LG200_DESCRIPTOR_CHANNEL_Y
					 : LG200_DESCRIPTOR_CHANNEL_ZERO;
	info->swizzle[2] = channels >= 3 ?
		(bgra ? LG200_DESCRIPTOR_CHANNEL_X : LG200_DESCRIPTOR_CHANNEL_Z) :
		LG200_DESCRIPTOR_CHANNEL_ZERO;
	info->swizzle[3] = channels >= 4 ? LG200_DESCRIPTOR_CHANNEL_W
					 : LG200_DESCRIPTOR_CHANNEL_ONE;
}

static bool loonggpu_format_image_info_table(VkFormat format,
					 struct loonggpu_image_format_info *info)
{
	memset(info, 0, sizeof(*info));
	info->swizzle[0] = LG200_DESCRIPTOR_CHANNEL_X;
	info->swizzle[1] = LG200_DESCRIPTOR_CHANNEL_Y;
	info->swizzle[2] = LG200_DESCRIPTOR_CHANNEL_Z;
	info->swizzle[3] = LG200_DESCRIPTOR_CHANNEL_W;

	if (format >= VK_FORMAT_B8G8R8A8_UNORM && format <= VK_FORMAT_B8G8R8A8_SRGB) {
		info->swizzle[0] = LG200_DESCRIPTOR_CHANNEL_Z;
		info->swizzle[2] = LG200_DESCRIPTOR_CHANNEL_X;
		format = VK_FORMAT_R8G8B8A8_UNORM + (format - VK_FORMAT_B8G8R8A8_UNORM);
	}

	switch (format) {
	case VK_FORMAT_B5G6R5_UNORM_PACK16:
	case VK_FORMAT_R5G6B5_UNORM_PACK16:
		info->block_size = 2;
		info->data_format = LG200_IMAGE_DATA_FORMAT_B5G6R5;
		if (format == VK_FORMAT_B5G6R5_UNORM_PACK16) {
			info->swizzle[0] = LG200_DESCRIPTOR_CHANNEL_Z;
			info->swizzle[2] = LG200_DESCRIPTOR_CHANNEL_X;
		}
		info->number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM;
		info->swizzle[3] = LG200_DESCRIPTOR_CHANNEL_ONE;
		return true;
	case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
		info->block_size = 2;
		info->data_format = LG200_IMAGE_DATA_FORMAT_B5G5R5A1;
		info->number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM;
		info->swizzle[0] = LG200_DESCRIPTOR_CHANNEL_Z;
		info->swizzle[2] = LG200_DESCRIPTOR_CHANNEL_X;
		return true;
	case VK_FORMAT_R5G5B5A1_UNORM_PACK16:
	case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
		info->block_size = 2;
		info->data_format = LG200_IMAGE_DATA_FORMAT_A1B5G5R5;
		info->number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM;
		if (format == VK_FORMAT_B5G5R5A1_UNORM_PACK16) {
			info->swizzle[0] = LG200_DESCRIPTOR_CHANNEL_Z;
			info->swizzle[2] = LG200_DESCRIPTOR_CHANNEL_X;
		}
		return true;
	case VK_FORMAT_R8G8B8A8_UINT:
	case VK_FORMAT_A8B8G8R8_UINT_PACK32:
		info->block_size = 4;
		info->data_format = LG200_IMAGE_DATA_FORMAT_RGBA8;
		info->number_format = LG200_IMAGE_NUMBER_FORMAT_UINT;
		return true;
	case VK_FORMAT_R8G8B8A8_SINT:
	case VK_FORMAT_A8B8G8R8_SINT_PACK32:
		info->block_size = 4;
		info->data_format = LG200_IMAGE_DATA_FORMAT_RGBA8;
		info->number_format = LG200_IMAGE_NUMBER_FORMAT_SINT;
		return true;
	case VK_FORMAT_R8G8B8A8_UNORM:
	case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
		info->block_size = 4;
		info->data_format = LG200_IMAGE_DATA_FORMAT_RGBA8;
		info->number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM;
		return true;
	case VK_FORMAT_R8G8B8A8_SNORM:
	case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
		info->block_size = 4;
		info->data_format = LG200_IMAGE_DATA_FORMAT_RGBA8;
		info->number_format = LG200_IMAGE_NUMBER_FORMAT_SNORM;
		return true;
	case VK_FORMAT_R8G8B8A8_SRGB:
	case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
		info->block_size = 4;
		info->data_format = LG200_IMAGE_DATA_FORMAT_RGBA8;
		info->number_format = LG200_IMAGE_NUMBER_FORMAT_SRGB;
		return true;
	case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
	case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
	case VK_FORMAT_A2B10G10R10_UINT_PACK32:
	case VK_FORMAT_A2R10G10B10_UINT_PACK32:
		info->block_size = 4;
		info->data_format = LG200_IMAGE_DATA_FORMAT_RGB10A2;
		info->number_format = (format == VK_FORMAT_A2B10G10R10_UINT_PACK32 ||
				       format == VK_FORMAT_A2R10G10B10_UINT_PACK32) ?
			LG200_IMAGE_NUMBER_FORMAT_UINT : LG200_IMAGE_NUMBER_FORMAT_UNORM;
		if (format == VK_FORMAT_A2R10G10B10_UNORM_PACK32 ||
		    format == VK_FORMAT_A2R10G10B10_UINT_PACK32) {
			info->swizzle[0] = LG200_DESCRIPTOR_CHANNEL_Z;
			info->swizzle[2] = LG200_DESCRIPTOR_CHANNEL_X;
		}
		return true;
	case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
	case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
		info->block_size = 4;
		info->data_format = format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ?
			LG200_IMAGE_DATA_FORMAT_R11G11B10 : LG200_IMAGE_DATA_FORMAT_RGB9E5;
		info->number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT;
		info->swizzle[3] = LG200_DESCRIPTOR_CHANNEL_ONE;
		return true;
	case VK_FORMAT_R32_SFLOAT:
	case VK_FORMAT_R32_UINT:
	case VK_FORMAT_R32_SINT:
		info->block_size = 4;
		info->data_format = LG200_IMAGE_DATA_FORMAT_R32;
		info->number_format = format == VK_FORMAT_R32_SFLOAT ?
			LG200_IMAGE_NUMBER_FORMAT_FLOAT :
			format == VK_FORMAT_R32_UINT ?
				LG200_IMAGE_NUMBER_FORMAT_UINT :
				LG200_IMAGE_NUMBER_FORMAT_SINT;
		return true;
	case VK_FORMAT_R32G32_SFLOAT:
	case VK_FORMAT_R32G32_UINT:
	case VK_FORMAT_R32G32_SINT:
		info->block_size = 8;
		info->data_format = LG200_IMAGE_DATA_FORMAT_RG32;
		info->number_format = format == VK_FORMAT_R32G32_SFLOAT ?
			LG200_IMAGE_NUMBER_FORMAT_FLOAT :
			format == VK_FORMAT_R32G32_UINT ?
				LG200_IMAGE_NUMBER_FORMAT_UINT :
				LG200_IMAGE_NUMBER_FORMAT_SINT;
		return true;
	case VK_FORMAT_R32G32B32_SFLOAT:
	case VK_FORMAT_R32G32B32_UINT:
	case VK_FORMAT_R32G32B32_SINT:
		info->block_size = 12;
		info->data_format = LG200_IMAGE_DATA_FORMAT_RGB32;
		info->number_format = format == VK_FORMAT_R32G32B32_SFLOAT ?
			LG200_IMAGE_NUMBER_FORMAT_FLOAT :
			format == VK_FORMAT_R32G32B32_UINT ?
				LG200_IMAGE_NUMBER_FORMAT_UINT :
				LG200_IMAGE_NUMBER_FORMAT_SINT;
		info->swizzle[3] = LG200_DESCRIPTOR_CHANNEL_ONE;
		return true;
	case VK_FORMAT_R8_SRGB:
	case VK_FORMAT_R8_UNORM:
		info->block_size = 1;
		info->data_format = LG200_IMAGE_DATA_FORMAT_R8;
		info->number_format = format == VK_FORMAT_R8_SRGB ?
			LG200_IMAGE_NUMBER_FORMAT_SRGB : LG200_IMAGE_NUMBER_FORMAT_UNORM;
		return true;
	case VK_FORMAT_R8_SNORM:
	case VK_FORMAT_R8_UINT:
	case VK_FORMAT_R8_SINT:
		info->block_size = 1;
		info->data_format = LG200_IMAGE_DATA_FORMAT_R8;
		info->number_format = format == VK_FORMAT_R8_SNORM ?
			LG200_IMAGE_NUMBER_FORMAT_SNORM :
			format == VK_FORMAT_R8_UINT ? LG200_IMAGE_NUMBER_FORMAT_UINT :
				LG200_IMAGE_NUMBER_FORMAT_SINT;
		return true;
	case VK_FORMAT_R8G8_SRGB:
	case VK_FORMAT_R8G8_UNORM:
		info->block_size = 2;
		info->data_format = LG200_IMAGE_DATA_FORMAT_RG8;
		info->number_format = format == VK_FORMAT_R8G8_SRGB ?
			LG200_IMAGE_NUMBER_FORMAT_SRGB : LG200_IMAGE_NUMBER_FORMAT_UNORM;
		return true;
	case VK_FORMAT_R8G8_SNORM:
	case VK_FORMAT_R8G8_UINT:
	case VK_FORMAT_R8G8_SINT:
		info->block_size = 2;
		info->data_format = LG200_IMAGE_DATA_FORMAT_RG8;
		info->number_format = format == VK_FORMAT_R8G8_SNORM ?
			LG200_IMAGE_NUMBER_FORMAT_SNORM :
			format == VK_FORMAT_R8G8_UINT ? LG200_IMAGE_NUMBER_FORMAT_UINT :
				LG200_IMAGE_NUMBER_FORMAT_SINT;
		return true;
	case VK_FORMAT_R16_UNORM:
	case VK_FORMAT_R16_SNORM:
		info->block_size = 2;
		info->data_format = LG200_IMAGE_DATA_FORMAT_R16;
		info->number_format = format == VK_FORMAT_R16_SNORM ?
			LG200_IMAGE_NUMBER_FORMAT_SNORM : LG200_IMAGE_NUMBER_FORMAT_UNORM;
		return true;
	case VK_FORMAT_R16_SFLOAT:
		info->block_size = 2;
		info->data_format = LG200_IMAGE_DATA_FORMAT_R16;
		info->number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT;
		return true;
	case VK_FORMAT_R16_UINT:
	case VK_FORMAT_R16_SINT:
		info->block_size = 2;
		info->data_format = LG200_IMAGE_DATA_FORMAT_R16;
		info->number_format = format == VK_FORMAT_R16_UINT ?
			LG200_IMAGE_NUMBER_FORMAT_UINT : LG200_IMAGE_NUMBER_FORMAT_SINT;
		return true;
	case VK_FORMAT_R16G16_UNORM:
	case VK_FORMAT_R16G16_SNORM:
		info->block_size = 4;
		info->data_format = LG200_IMAGE_DATA_FORMAT_RG16;
		info->number_format = format == VK_FORMAT_R16G16_SNORM ?
			LG200_IMAGE_NUMBER_FORMAT_SNORM : LG200_IMAGE_NUMBER_FORMAT_UNORM;
		return true;
	case VK_FORMAT_R16G16_SFLOAT:
		info->block_size = 4;
		info->data_format = LG200_IMAGE_DATA_FORMAT_RG16;
		info->number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT;
		return true;
	case VK_FORMAT_R16G16_UINT:
	case VK_FORMAT_R16G16_SINT:
		info->block_size = 4;
		info->data_format = LG200_IMAGE_DATA_FORMAT_RG16;
		info->number_format = format == VK_FORMAT_R16G16_UINT ?
			LG200_IMAGE_NUMBER_FORMAT_UINT : LG200_IMAGE_NUMBER_FORMAT_SINT;
		return true;
	case VK_FORMAT_R16G16B16A16_UNORM:
	case VK_FORMAT_R16G16B16A16_SNORM:
		info->block_size = 8;
		info->data_format = LG200_IMAGE_DATA_FORMAT_RGBA16;
		info->number_format = format == VK_FORMAT_R16G16B16A16_SNORM ?
			LG200_IMAGE_NUMBER_FORMAT_SNORM : LG200_IMAGE_NUMBER_FORMAT_UNORM;
		return true;
	case VK_FORMAT_R16G16B16A16_SFLOAT:
	case VK_FORMAT_R16G16B16A16_UINT:
	case VK_FORMAT_R16G16B16A16_SINT:
		info->block_size = 8;
		info->data_format = LG200_IMAGE_DATA_FORMAT_RGBA16;
		info->number_format = format == VK_FORMAT_R16G16B16A16_SFLOAT ?
			LG200_IMAGE_NUMBER_FORMAT_FLOAT :
			format == VK_FORMAT_R16G16B16A16_UINT ?
				LG200_IMAGE_NUMBER_FORMAT_UINT :
				LG200_IMAGE_NUMBER_FORMAT_SINT;
		return true;
	case VK_FORMAT_R32G32B32A32_SFLOAT:
		info->block_size = 16;
		info->data_format = LG200_IMAGE_DATA_FORMAT_RGBA32;
		info->number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT;
		return true;
	case VK_FORMAT_R32G32B32A32_UINT:
		info->block_size = 16;
		info->data_format = LG200_IMAGE_DATA_FORMAT_RGBA32;
		info->number_format = LG200_IMAGE_NUMBER_FORMAT_UINT;
		return true;
	case VK_FORMAT_R32G32B32A32_SINT:
		info->block_size = 16;
		info->data_format = LG200_IMAGE_DATA_FORMAT_RGBA32;
		info->number_format = LG200_IMAGE_NUMBER_FORMAT_SINT;
		return true;
	default:
		return false;
	}
}

bool loonggpu_format_image_info(VkFormat format,
				struct loonggpu_image_format_info *info)
{
	const VkFormat expanded = loonggpu_format_expanded_color(format);
	if (!loonggpu_format_image_info_table(expanded ? expanded : format, info))
		return false;
	if (expanded && !loonggpu_format_is_rgba4(format)) {
		info->swizzle[3] = LG200_DESCRIPTOR_CHANNEL_ONE;
		if (format == VK_FORMAT_R4G4_UNORM_PACK8)
			info->swizzle[2] = LG200_DESCRIPTOR_CHANNEL_ZERO;
	}
	loonggpu_format_image_swizzle(info);
	return true;
}

/* A storage descriptor carries the index within the shader's numeric class.
 * Formats are grouped by byte width for shader lowering. Index zero denotes an unbound view. */
const enum pipe_format loonggpu_storage_formats[3][LOONGGPU_STORAGE_FORMAT_COUNT] = {
   [LOONGGPU_STORAGE_FLOAT] = {
      PIPE_FORMAT_NONE,
      PIPE_FORMAT_R8_UNORM,
      PIPE_FORMAT_R8_SNORM,
      PIPE_FORMAT_R8G8_UNORM,
      PIPE_FORMAT_R8G8_SNORM,
      PIPE_FORMAT_R16_UNORM,
      PIPE_FORMAT_R16_SNORM,
      PIPE_FORMAT_R16_FLOAT,
      PIPE_FORMAT_R16G16_UNORM,
      PIPE_FORMAT_R16G16_SNORM,
      PIPE_FORMAT_R16G16_FLOAT,
      PIPE_FORMAT_R10G10B10A2_UNORM,
      PIPE_FORMAT_R11G11B10_FLOAT,
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_B8G8R8A8_UNORM,
      PIPE_FORMAT_R8G8B8A8_SNORM,
      PIPE_FORMAT_R32_FLOAT,
      PIPE_FORMAT_R16G16B16A16_UNORM,
      PIPE_FORMAT_R16G16B16A16_SNORM,
      PIPE_FORMAT_R16G16B16A16_FLOAT,
      PIPE_FORMAT_R32G32_FLOAT,
      PIPE_FORMAT_R32G32B32A32_FLOAT,
   },
   [LOONGGPU_STORAGE_UINT] = {
      PIPE_FORMAT_NONE,
      PIPE_FORMAT_R8_UINT,
      PIPE_FORMAT_R8G8_UINT,
      PIPE_FORMAT_R16_UINT,
      PIPE_FORMAT_R16G16_UINT,
      PIPE_FORMAT_R10G10B10A2_UINT,
      PIPE_FORMAT_R8G8B8A8_UINT,
      PIPE_FORMAT_R32_UINT,
      PIPE_FORMAT_R16G16B16A16_UINT,
      PIPE_FORMAT_R32G32_UINT,
      PIPE_FORMAT_R32G32B32A32_UINT,
   },
   [LOONGGPU_STORAGE_SINT] = {
      PIPE_FORMAT_NONE,
      PIPE_FORMAT_R8_SINT,
      PIPE_FORMAT_R8G8_SINT,
      PIPE_FORMAT_R16_SINT,
      PIPE_FORMAT_R16G16_SINT,
      PIPE_FORMAT_R8G8B8A8_SINT,
      PIPE_FORMAT_R32_SINT,
      PIPE_FORMAT_R16G16B16A16_SINT,
      PIPE_FORMAT_R32G32_SINT,
      PIPE_FORMAT_R32G32B32A32_SINT,
   },
};

unsigned
loonggpu_storage_format_index(enum pipe_format format)
{
   if (format == PIPE_FORMAT_NONE)
      return 0;
   const unsigned type = util_format_is_pure_uint(format) ? LOONGGPU_STORAGE_UINT :
                         util_format_is_pure_sint(format) ? LOONGGPU_STORAGE_SINT :
                                                           LOONGGPU_STORAGE_FLOAT;
   for (unsigned i = 1; i < LOONGGPU_STORAGE_FORMAT_COUNT && loonggpu_storage_formats[type][i]; i++) {
      if (loonggpu_storage_formats[type][i] == format)
         return i;
   }
   return 0;
}

unsigned
loonggpu_storage_image_block_size(enum pipe_format format)
{
   return loonggpu_storage_format_index(format) ? util_format_get_blocksize(format) : 0;
}

bool
loonggpu_format_color_hardware(VkFormat format, uint8_t *hardware_format)
{
	switch (format) {
	case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
	case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGB10A2;
		return true;
	case VK_FORMAT_A2B10G10R10_UINT_PACK32:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_R32_UINT;
		return true;
	case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_R11G11B10_FLOAT;
		return true;
	case VK_FORMAT_R8_UINT:
	case VK_FORMAT_R8_SNORM:
	case VK_FORMAT_R8_SINT:
		*hardware_format = format == VK_FORMAT_R8_UINT ?
			LG200_COLOR_HARDWARE_FORMAT_R8_UINT : LG200_COLOR_HARDWARE_FORMAT_R8_SINT;
		return true;
	case VK_FORMAT_R8G8_UINT:
	case VK_FORMAT_R8G8_SNORM:
	case VK_FORMAT_R8G8_SINT:
		*hardware_format = format == VK_FORMAT_R8G8_UINT ?
			LG200_COLOR_HARDWARE_FORMAT_RG8_UINT : LG200_COLOR_HARDWARE_FORMAT_RG8_SINT;
		return true;
	case VK_FORMAT_R16_UNORM:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_R16_UNORM;
		return true;
	case VK_FORMAT_R16G16_UNORM:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_RG16_UNORM;
		return true;
	case VK_FORMAT_R16G16B16A16_UNORM:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA16_UNORM;
		return true;
	case VK_FORMAT_R16_UINT:
	case VK_FORMAT_R16_SNORM:
	case VK_FORMAT_R16_SINT:
		*hardware_format = format == VK_FORMAT_R16_UINT ?
			LG200_COLOR_HARDWARE_FORMAT_R16_UINT : LG200_COLOR_HARDWARE_FORMAT_R16_SINT;
		return true;
	case VK_FORMAT_R16G16_UINT:
	case VK_FORMAT_R16G16_SNORM:
	case VK_FORMAT_R16G16_SINT:
		*hardware_format = format == VK_FORMAT_R16G16_UINT ?
			LG200_COLOR_HARDWARE_FORMAT_RG16_UINT : LG200_COLOR_HARDWARE_FORMAT_RG16_SINT;
		return true;
	case VK_FORMAT_R16G16B16A16_UINT:
	case VK_FORMAT_R16G16B16A16_SNORM:
	case VK_FORMAT_R16G16B16A16_SINT:
		*hardware_format = format == VK_FORMAT_R16G16B16A16_UINT ?
			LG200_COLOR_HARDWARE_FORMAT_RGBA16_UINT : LG200_COLOR_HARDWARE_FORMAT_RGBA16_SINT;
		return true;
	case VK_FORMAT_R8G8B8A8_UINT:
	case VK_FORMAT_B8G8R8A8_UINT:
	case VK_FORMAT_A8B8G8R8_UINT_PACK32:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA8_UINT;
		return true;
	case VK_FORMAT_R8G8B8A8_SNORM:
	case VK_FORMAT_B8G8R8A8_SNORM:
	case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
	case VK_FORMAT_R8G8B8A8_SINT:
	case VK_FORMAT_B8G8R8A8_SINT:
	case VK_FORMAT_A8B8G8R8_SINT_PACK32:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA8_SINT;
		return true;
	case VK_FORMAT_B5G6R5_UNORM_PACK16:
	case VK_FORMAT_R5G6B5_UNORM_PACK16:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_B5G6R5;
		return true;
	case VK_FORMAT_R5G5B5A1_UNORM_PACK16:
	case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_A1B5G5R5;
		return true;
	case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_B5G5R5A1;
		return true;
	case VK_FORMAT_R8G8B8A8_UNORM:
	case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
	case VK_FORMAT_B8G8R8A8_UNORM:
	case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
	case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
	case VK_FORMAT_A4R4G4B4_UNORM_PACK16:
	case VK_FORMAT_A4B4G4R4_UNORM_PACK16:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA8;
		return true;
	case VK_FORMAT_R8G8B8A8_SRGB:
	case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
	case VK_FORMAT_B8G8R8A8_SRGB:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA8_SRGB;
		return true;
	case VK_FORMAT_R32_SFLOAT:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_R32_FLOAT;
		return true;
	case VK_FORMAT_R32_UINT:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_R32_UINT;
		return true;
	case VK_FORMAT_R32_SINT:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_R32_SINT;
		return true;
	case VK_FORMAT_R32G32_UINT:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_RG32_UINT;
		return true;
	case VK_FORMAT_R32G32_SINT:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_RG32_SINT;
		return true;
	case VK_FORMAT_R32G32B32A32_UINT:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA32_UINT;
		return true;
	case VK_FORMAT_R32G32B32A32_SINT:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA32_SINT;
		return true;
	/*
	 * The render target formats the hardware has encodings for and the image
	 * table already sizes.  They were simply never mapped, so every application
	 * that renders to a float target (post-processing, HDR, G-buffers) found the
	 * format missing although the encoding exists.
	 */
	case VK_FORMAT_R16G16B16A16_SFLOAT:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA16_FLOAT;
		return true;
	case VK_FORMAT_R32G32B32A32_SFLOAT:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_RGBA32_FLOAT;
		return true;
	/*
	 * The narrower float and single/double channel unorm targets the hardware
	 * encodes.  Values follow the reference driver's table.
	 */
	case VK_FORMAT_R16_SFLOAT:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_R16_FLOAT;
		return true;
	case VK_FORMAT_R16G16_SFLOAT:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_RG16_FLOAT;
		return true;
	case VK_FORMAT_R32G32_SFLOAT:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_RG32_FLOAT;
		return true;
	case VK_FORMAT_R8_UNORM:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_R8;
		return true;
	case VK_FORMAT_R8G8_UNORM:
		*hardware_format = LG200_COLOR_HARDWARE_FORMAT_RG8;
		return true;
	default:
		return false;
	}
}

bool
loonggpu_format_swaps_export_green_blue(VkFormat format)
{
	return format == VK_FORMAT_R16G16_SFLOAT ||
	       format == VK_FORMAT_R16G16B16A16_SFLOAT ||
	       format == VK_FORMAT_R32G32B32A32_SFLOAT;
}

bool
loonggpu_format_color_swizzle(VkFormat format, uint16_t *swizzle)
{
	switch (format) {
	case VK_FORMAT_R16G16_SFLOAT:
		/* Exported B supplies the second stored component. */
		*swizzle = 0xa60;
		return true;
	case VK_FORMAT_R16G16B16A16_SFLOAT:
	case VK_FORMAT_R32G32B32A32_SFLOAT:
		*swizzle = 0x650;
		return true;
	case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
		*swizzle = 0xa88;
		return true;
	case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
	case VK_FORMAT_A2B10G10R10_UINT_PACK32:
	case VK_FORMAT_R8G8B8A8_UINT:
	case VK_FORMAT_A8B8G8R8_UINT_PACK32:
	case VK_FORMAT_R8G8B8A8_SNORM:
	case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
	case VK_FORMAT_R8G8B8A8_SINT:
	case VK_FORMAT_A8B8G8R8_SINT_PACK32:
	case VK_FORMAT_R8G8B8A8_UNORM:
	case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
	case VK_FORMAT_R8G8B8A8_SRGB:
	case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
	case VK_FORMAT_R5G6B5_UNORM_PACK16:
	case VK_FORMAT_R5G5B5A1_UNORM_PACK16:
	case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
	case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
	case VK_FORMAT_A4R4G4B4_UNORM_PACK16:
	case VK_FORMAT_A4B4G4R4_UNORM_PACK16:
		*swizzle = 0x688;
		return true;
	case VK_FORMAT_B8G8R8A8_UINT:
	case VK_FORMAT_B8G8R8A8_SNORM:
	case VK_FORMAT_B8G8R8A8_SINT:
	case VK_FORMAT_B8G8R8A8_UNORM:
	case VK_FORMAT_B8G8R8A8_SRGB:
	case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
	case VK_FORMAT_B5G6R5_UNORM_PACK16:
	case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
	case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
		*swizzle = 0x60a;
		return true;
	case VK_FORMAT_R32_SFLOAT:
	case VK_FORMAT_R32_UINT:
	case VK_FORMAT_R32_SINT:
		*swizzle = 0xb20;
		return true;
	/* Same channel order in memory as RGBA8, only the width differs. */
	case VK_FORMAT_R16G16B16A16_UNORM:
	case VK_FORMAT_R16G16B16A16_UINT:
	case VK_FORMAT_R16G16B16A16_SNORM:
	case VK_FORMAT_R16G16B16A16_SINT:
	case VK_FORMAT_R32G32B32A32_UINT:
	case VK_FORMAT_R32G32B32A32_SINT:
		*swizzle = 0x688;
		return true;
	case VK_FORMAT_R16_SFLOAT:
	case VK_FORMAT_R8_UNORM:
	case VK_FORMAT_R8_UINT:
	case VK_FORMAT_R8_SNORM:
	case VK_FORMAT_R8_SINT:
	case VK_FORMAT_R16_UNORM:
	case VK_FORMAT_R16_UINT:
	case VK_FORMAT_R16_SNORM:
	case VK_FORMAT_R16_SINT:
		*swizzle = 0xb20;
		return true;
	case VK_FORMAT_R32G32_SFLOAT:
	case VK_FORMAT_R32G32_UINT:
	case VK_FORMAT_R32G32_SINT:
	case VK_FORMAT_R8G8_UNORM:
	case VK_FORMAT_R8G8_UINT:
	case VK_FORMAT_R8G8_SNORM:
	case VK_FORMAT_R8G8_SINT:
	case VK_FORMAT_R16G16_UNORM:
	case VK_FORMAT_R16G16_UINT:
	case VK_FORMAT_R16G16_SNORM:
	case VK_FORMAT_R16G16_SINT:
		*swizzle = 0xb08;
		return true;
	default:
		return false;
	}
}

/*
 * How the fragment shader must export for this attachment format.  The export
 * width is a property of the target, not of the shader: a 32-bit float target
 * fed half-float exports receives the half pattern (the shader is compiled
 * before any attachment is known, so it has to be told), and a one-channel
 * target takes one channel, not four.
 */
bool
loonggpu_format_fragment_export(VkFormat format, uint8_t *export_format,
                                uint8_t *channels)
{
   switch (format) {
   case VK_FORMAT_A2B10G10R10_UINT_PACK32:
      *export_format = LCO_FRAGMENT_EXPORT_RGB10A2_UINT;
      *channels = 1;
      return true;
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
   case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
      *export_format = LCO_FRAGMENT_EXPORT_RGB10A2;
      *channels = 2;
      return true;
   case VK_FORMAT_R8_UINT:
   case VK_FORMAT_R8G8_UINT:
   case VK_FORMAT_R8G8B8A8_UINT:
   case VK_FORMAT_B8G8R8A8_UINT:
   case VK_FORMAT_A8B8G8R8_UINT_PACK32:
      *export_format = LCO_FRAGMENT_EXPORT_UINT8;
      *channels = 1;
      return true;
   case VK_FORMAT_R8_SNORM:
   case VK_FORMAT_R8G8_SNORM:
   case VK_FORMAT_R8G8B8A8_SNORM:
   case VK_FORMAT_B8G8R8A8_SNORM:
   case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
      *export_format = LCO_FRAGMENT_EXPORT_SNORM8;
      *channels = 1;
      return true;
   case VK_FORMAT_R8_SINT:
   case VK_FORMAT_R8G8_SINT:
   case VK_FORMAT_R8G8B8A8_SINT:
   case VK_FORMAT_B8G8R8A8_SINT:
   case VK_FORMAT_A8B8G8R8_SINT_PACK32:
      *export_format = LCO_FRAGMENT_EXPORT_SINT8;
      *channels = 1;
      return true;
   case VK_FORMAT_R16_SNORM:
   case VK_FORMAT_R16G16_SNORM:
   case VK_FORMAT_R16G16B16A16_SNORM:
      *export_format = LCO_FRAGMENT_EXPORT_SNORM16;
      *channels = 2;
      return true;
   case VK_FORMAT_R16_UNORM:
   case VK_FORMAT_R16G16_UNORM:
   case VK_FORMAT_R16G16B16A16_UNORM:
      *export_format = LCO_FRAGMENT_EXPORT_UNORM16;
      *channels = 2;
      return true;
   case VK_FORMAT_R16_UINT:
   case VK_FORMAT_R16G16_UINT:
   case VK_FORMAT_R16G16B16A16_UINT:
      *export_format = LCO_FRAGMENT_EXPORT_UINT16;
      *channels = 2;
      return true;
   case VK_FORMAT_R16_SINT:
   case VK_FORMAT_R16G16_SINT:
   case VK_FORMAT_R16G16B16A16_SINT:
      *export_format = LCO_FRAGMENT_EXPORT_SINT16;
      *channels = 2;
      return true;
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
   case VK_FORMAT_B8G8R8A8_SRGB:
   case VK_FORMAT_B5G6R5_UNORM_PACK16:
   case VK_FORMAT_R5G6B5_UNORM_PACK16:
   case VK_FORMAT_R5G5B5A1_UNORM_PACK16:
   case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
   case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
   case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
   case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
   case VK_FORMAT_A4R4G4B4_UNORM_PACK16:
   case VK_FORMAT_A4B4G4R4_UNORM_PACK16:
      *export_format = LCO_FRAGMENT_EXPORT_FLOAT16;
      *channels = 4;
      return true;
   /* Let the color target convert from f32. The packed f16 export changes
    * signed zero and subnormal values before writing the attachment. */
   case VK_FORMAT_R16_SFLOAT:
   case VK_FORMAT_R32_SFLOAT:
      *export_format = LCO_FRAGMENT_EXPORT_FLOAT32;
      *channels = 1;
      return true;
   case VK_FORMAT_R32_UINT:
   case VK_FORMAT_R32_SINT:
      *export_format = format == VK_FORMAT_R32_UINT ?
         LCO_FRAGMENT_EXPORT_UINT32 : LCO_FRAGMENT_EXPORT_SINT32;
      *channels = 1;
      return true;
   case VK_FORMAT_R16G16_SFLOAT:
   case VK_FORMAT_R16G16B16A16_SFLOAT:
   case VK_FORMAT_R32G32B32A32_SFLOAT:
   case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
      *export_format = LCO_FRAGMENT_EXPORT_FLOAT32;
      *channels = 4;
      return true;
   case VK_FORMAT_R32G32B32A32_UINT:
   case VK_FORMAT_R32G32B32A32_SINT:
      *export_format = format == VK_FORMAT_R32G32B32A32_UINT ?
         LCO_FRAGMENT_EXPORT_UINT32 : LCO_FRAGMENT_EXPORT_SINT32;
      *channels = 4;
      return true;
   case VK_FORMAT_R8_UNORM:
      *export_format = LCO_FRAGMENT_EXPORT_FLOAT16;
      *channels = 1;
      return true;
   case VK_FORMAT_R8G8_UNORM:
      *export_format = LCO_FRAGMENT_EXPORT_FLOAT16;
      *channels = 2;
      return true;
   case VK_FORMAT_R32G32_SFLOAT:
      *export_format = LCO_FRAGMENT_EXPORT_FLOAT32;
      *channels = 2;
      return true;
   case VK_FORMAT_R32G32_UINT:
   case VK_FORMAT_R32G32_SINT:
      *export_format = format == VK_FORMAT_R32G32_UINT ?
         LCO_FRAGMENT_EXPORT_UINT32 : LCO_FRAGMENT_EXPORT_SINT32;
      *channels = 2;
      return true;
   default:
      return false;
   }
}

bool
loonggpu_format_fragment_output(VkFormat format, uint8_t *output_format)
{
	switch (format) {
	case VK_FORMAT_A2B10G10R10_UINT_PACK32:
		*output_format = 0x2;
		return true;
	case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
	case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
		*output_format = 0xa;
		return true;
	case VK_FORMAT_R8_UINT:
	case VK_FORMAT_R8_SNORM:
	case VK_FORMAT_R8_SINT:
	case VK_FORMAT_R8G8_UINT:
	case VK_FORMAT_R8G8_SNORM:
	case VK_FORMAT_R8G8_SINT:
	case VK_FORMAT_R8G8B8A8_UINT:
	case VK_FORMAT_B8G8R8A8_UINT:
	case VK_FORMAT_A8B8G8R8_UINT_PACK32:
	case VK_FORMAT_R8G8B8A8_SNORM:
	case VK_FORMAT_B8G8R8A8_SNORM:
	case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
	case VK_FORMAT_R8G8B8A8_SINT:
	case VK_FORMAT_B8G8R8A8_SINT:
	case VK_FORMAT_A8B8G8R8_SINT_PACK32:
		*output_format = 0x8;
		return true;
	case VK_FORMAT_R16_UNORM:
	case VK_FORMAT_R16G16_UNORM:
	case VK_FORMAT_R16G16B16A16_UNORM:
	case VK_FORMAT_R16_UINT:
	case VK_FORMAT_R16_SNORM:
	case VK_FORMAT_R16_SINT:
	case VK_FORMAT_R16G16_UINT:
	case VK_FORMAT_R16G16_SNORM:
	case VK_FORMAT_R16G16_SINT:
	case VK_FORMAT_R16G16B16A16_UINT:
	case VK_FORMAT_R16G16B16A16_SNORM:
	case VK_FORMAT_R16G16B16A16_SINT:
		*output_format = 0xa;
		return true;
	case VK_FORMAT_R8G8B8A8_UNORM:
	case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
	case VK_FORMAT_R8G8B8A8_SRGB:
	case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
	case VK_FORMAT_B8G8R8A8_UNORM:
	case VK_FORMAT_B8G8R8A8_SRGB:
	case VK_FORMAT_B5G6R5_UNORM_PACK16:
	case VK_FORMAT_R5G6B5_UNORM_PACK16:
	case VK_FORMAT_R5G5B5A1_UNORM_PACK16:
	case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
	case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
	case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
	case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
	case VK_FORMAT_A4R4G4B4_UNORM_PACK16:
	case VK_FORMAT_A4B4G4R4_UNORM_PACK16:
		*output_format = 0x9;
		return true;
	case VK_FORMAT_R16_SFLOAT:
	case VK_FORMAT_R32_SFLOAT:
		*output_format = 0x1;
		return true;
	case VK_FORMAT_R32_UINT:
	case VK_FORMAT_R32_SINT:
		*output_format = 0x2;
		return true;
	case VK_FORMAT_R8_UNORM:
	case VK_FORMAT_R8G8_UNORM:
		*output_format = 0x9;
		return true;
	case VK_FORMAT_R32G32_SFLOAT:
		*output_format = 0x5;
		return true;
	case VK_FORMAT_R32G32_UINT:
	case VK_FORMAT_R32G32_SINT:
		*output_format = 0x7;
		return true;
	case VK_FORMAT_R16G16_SFLOAT:
	case VK_FORMAT_R16G16B16A16_SFLOAT:
	case VK_FORMAT_R32G32B32A32_SFLOAT:
	case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
		*output_format = 0xb;
		return true;
	case VK_FORMAT_R32G32B32A32_UINT:
	case VK_FORMAT_R32G32B32A32_SINT:
		*output_format = 0xc;
		return true;
	default:
		return false;
	}
}
