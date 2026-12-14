/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Transfer recording and synchronized CPU fallback.
 *
 * Buffer/image operations are recorded in command order. The queue selects
 * native XDMA for admitted linear buffer copy/fill shapes; this file executes
 * the remaining ranges under common CPU access leases. Internal CPU accesses
 * use canonical backing, not the application's separate noncoherent cache.
 * CPU execution does not establish shader/image cache transition semantics.
 */
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "util/format/u_format.h"
#include "vk_format.h"

#include "util/u_math.h"
#include "util/u_pack_color.h"

#include "loonggpu_private.h"

#include "loonggpu_entrypoints.h"
#include "loonggpu_etc.h"
#include "loonggpu_format.h"
#include "loonggpu_xdma.h"

#include "vk_alloc.h"

/* Host pointer for a byte range inside a bound buffer, or NULL when the
 * binding is missing or the range leaves the memory object. */
static void *loonggpu_transfer_buffer_host(const struct loonggpu_buffer *buffer,
					   uint64_t offset, uint64_t size,
					   uint64_t *available)
{
	if (!buffer || !buffer->memory || !buffer->memory->map)
		return NULL;
	if (offset > buffer->size)
		return NULL;
	if (available)
		*available = buffer->size - offset;
	if (size > buffer->size - offset)
		return NULL;
	return (uint8_t *)buffer->memory->map + buffer->offset + offset;
}

/* Host pointer of the first texel of an image subresource, or NULL. */
static void *loonggpu_transfer_image_host(const struct loonggpu_image *image)
{
	if (!image)
		return NULL;
	if (image->memory && image->memory->map)
		return (uint8_t *)image->memory->map + image->offset;
	/* Swapchain images own their BO instead of a bound memory object; the BO is
	 * mapped by the winsys, so the transfer path can address it the same way. */
	if (image->owned_bo && image->owned_bo->map)
		return (uint8_t *)image->owned_bo->map + image->offset;
	return NULL;
}

bool loonggpu_transfer_image_mapped(const struct loonggpu_image *image)
{
   return loonggpu_transfer_image_host(image) != NULL;
}

/* Tile mode 2 addresses 4x4 blocks in Morton order. */
static uint64_t
loonggpu_tile2_offset(uint64_t row_pitch, uint64_t x, uint64_t y, uint32_t bytes)
{
   const uint64_t pitch = row_pitch / bytes;
   const uint64_t tile = (y >> 2) * (pitch >> 2) + (x >> 2);
   const uint64_t intra = ((y & 2) << 2) | ((x & 2) << 1) |
                          ((y & 1) << 1) | (x & 1);
   return (tile * 16 + intra) * bytes;
}

static uint64_t
loonggpu_depth_texel_offset(const struct loonggpu_image *image, unsigned level,
                           uint64_t x, uint64_t y, uint32_t bytes)
{
   if (!loonggpu_depth_layout_tiled(image))
      return image->levels[level].offset + x * bytes;
   if (!image->layer_stride)
      return loonggpu_tile2_offset(image->row_pitch, x, y, bytes);

   const struct loonggpu_image_level *layout = &image->levels[level];
   const unsigned samples = image->vk.samples == VK_SAMPLE_COUNT_4_BIT ? 4 : 1;
   /* The four depth samples are contiguous within each Morton-ordered texel. */
   return layout->offset + samples * loonggpu_tile2_offset(layout->row_pitch, x, y, bytes);
}

static uint64_t
loonggpu_color_texel_offset(const struct loonggpu_image *image, unsigned level,
                            uint64_t x, uint64_t y, uint32_t bytes)
{
   if (!image->layer_stride)
      return y * image->row_pitch + x * bytes;

   const struct loonggpu_image_level *layout = &image->levels[level];
   return layout->offset + (loonggpu_color_layout_tiled(image) ?
      loonggpu_tile2_offset(layout->row_pitch, x, y, bytes) :
      y * layout->row_pitch + x * bytes);
}

static uint8_t *
compressed_slice(const struct loonggpu_image *image, uint8_t *base,
              unsigned level, unsigned slice)
{
   return base + loonggpu_image_raw_slice_offset(image, level, slice);
}

static uint64_t
loonggpu_raw_block_offset(const struct loonggpu_image *image, unsigned level,
                          unsigned x, unsigned y, unsigned bytes)
{
   const uint64_t pitch = image->compressed_levels[level].row_pitch;
   return loonggpu_raw_blocks_tiled(image) ? loonggpu_tile2_offset(pitch, x, y, bytes) :
                                            y * pitch + x * bytes;
}

static void
update_decoded_block(const struct loonggpu_image *image, uint8_t *base,
                 unsigned level, unsigned slice, unsigned block_x, unsigned block_y,
                 const uint8_t *block)
{
   struct loonggpu_image_format_info carrier;
   if (!loonggpu_decoded_format_info(image->vk.format, &carrier))
      return;

   const VkExtent3D extent = vk_image_mip_level_extent(&image->vk, level);
   const unsigned block_width = vk_format_get_blockwidth(image->vk.format);
   const unsigned block_height = vk_format_get_blockheight(image->vk.format);
   const unsigned x = block_x * block_width, y = block_y * block_height;
   const unsigned width = MIN2(block_width, extent.width - x);
   const unsigned height = MIN2(block_height, extent.height - y);
   const unsigned bytes = carrier.block_size;
   uint8_t *decoded = base + loonggpu_image_slice_offset(image, level, slice);

   for (unsigned i = 0; i < image->decoded_surface_count; i++) {
      /* A 12x12 ASTC block decodes to RGBA16F. */
      alignas(8) uint8_t pixels[12][12 * sizeof(uint64_t)];
      uint8_t *surface = decoded + i * image->decoded_surface_stride;
      loonggpu_decode_image_block(loonggpu_block_variant(image->vk.format, i),
                                block, pixels[0], sizeof(pixels[0]));
      for (unsigned j = 0; j < height; j++) {
         for (unsigned k = 0; k < width; k++) {
            const uint64_t offset = loonggpu_color_texel_offset(image, level,
                                                               x + k, y + j, bytes);
            memcpy(surface + offset, pixels[j] + k * bytes, bytes);
         }
      }
   }
}

static uint32_t
loonggpu_transfer_layer_count(const struct loonggpu_image *image,
                              const VkImageSubresourceLayers *sub)
{
   if (sub->baseArrayLayer >= image->vk.array_layers)
      return 0;
   const uint32_t count = vk_image_subresource_layer_count(&image->vk, sub);
   return count <= image->vk.array_layers - sub->baseArrayLayer ? count : 0;
}

static bool
loonggpu_image_copy_box_fits(VkOffset3D offset, VkExtent3D size, VkExtent3D extent)
{
   return offset.x >= 0 && offset.y >= 0 && offset.z >= 0 &&
          (uint64_t)offset.x + size.width <= extent.width &&
          (uint64_t)offset.y + size.height <= extent.height &&
          (uint64_t)offset.z + size.depth <= extent.depth;
}

static bool loonggpu_transfer_texel_bytes(const struct loonggpu_image *image,
                                         uint32_t *bytes)
{
	const VkFormat format = image->vk.format;
	struct loonggpu_image_format_info info;

	if (image->packed_color || loonggpu_format_is_block_decoded(format)) {
		*bytes = vk_format_get_blocksize(format);
		return true;
	}
	if (!loonggpu_format_image_info(format, &info))
		return false;
	*bytes = info.block_size;
	return true;
}

/* RGBA8 can round-trip every component value of the packed 4-bit formats. */
static void
loonggpu_convert_color_texel(enum pipe_format src_format, const void *src,
                            enum pipe_format dst_format, void *dst)
{
   union pipe_color_union color;
   util_format_unpack_rgba(src_format, &color, src, 1);
   util_format_pack_rgba(dst_format, dst, &color, 1);
}

static bool
loonggpu_widens_snorm8(VkFormat format)
{
   return format == VK_FORMAT_R8G8B8_SNORM || format == VK_FORMAT_B8G8R8_SNORM;
}

static void
loonggpu_expand_color_texel(VkFormat format, const void *src, void *dst)
{
   if (loonggpu_widens_snorm8(format)) {
      const int8_t *narrow = src;
      int16_t wide[4] = {0, 0, 0, INT16_MAX};
      const bool bgr = format == VK_FORMAT_B8G8R8_SNORM;
      /* Preserve both byte encodings of -1 for a raw transfer round trip. */
      for (unsigned i = 0; i < 3; ++i) {
         int value = narrow[bgr ? 2 - i : i];
         wide[i] = value == INT8_MIN ? INT16_MIN : value * 258;
      }
      memcpy(dst, wide, sizeof(wide));
      return;
   }

   enum pipe_format pipe = vk_format_to_pipe_format(format);
   enum pipe_format backing = vk_format_to_pipe_format(loonggpu_format_expanded_color(format));
   unsigned bytes = util_format_get_blocksize(pipe);
   if (bytes <= 2) {
      loonggpu_convert_color_texel(pipe, src, backing, dst);
      return;
   }

   /* The remaining RGB texels are a byte prefix of the backing texel.
    * Copy their original bits, including half NaNs and minus zero. */
   unsigned channel_bytes = bytes / 3;
   uint16_t alpha = channel_bytes == 1 ? 0xff : 0xffff;
   if (util_format_is_pure_integer(pipe))
      alpha = 1;
   else if (util_format_is_snorm(pipe))
      alpha >>= 1;
   else if (format == VK_FORMAT_R16G16B16_SFLOAT)
      alpha = 0x3c00;
   memcpy(dst, src, bytes);
   memcpy((uint8_t *)dst + bytes, &alpha, channel_bytes);
}

static void
loonggpu_pack_color_texel(VkFormat format, const void *src, void *dst)
{
   if (loonggpu_widens_snorm8(format)) {
      int16_t wide[4];
      int8_t *narrow = dst;
      const bool bgr = format == VK_FORMAT_B8G8R8_SNORM;
      memcpy(wide, src, sizeof(wide));
      for (unsigned i = 0; i < 3; ++i)
         narrow[bgr ? 2 - i : i] = wide[i] == INT16_MIN ? INT8_MIN : wide[i] / 258;
      return;
   }

   enum pipe_format pipe = vk_format_to_pipe_format(format);
   unsigned bytes = util_format_get_blocksize(pipe);
   if (bytes > 2)
      memcpy(dst, src, bytes);
   else
      loonggpu_convert_color_texel(
         vk_format_to_pipe_format(loonggpu_format_expanded_color(format)), src, pipe, dst);
}

static void
loonggpu_expand_packed_view_rect(const struct loonggpu_image *image, uint8_t *base,
                                 unsigned level, unsigned slice,
                                 unsigned x, unsigned y, unsigned width, unsigned height)
{
   const struct loonggpu_image *shadow = image->packed_view_shadow;
   const unsigned bytes = vk_format_get_blocksize(shadow->vk.format);
   const uint8_t *src = base + loonggpu_image_slice_offset(image, level, slice);
   uint8_t *dst = base + shadow->offset + loonggpu_image_slice_offset(shadow, level, slice);
   for (unsigned row = y; row < y + height; row++) {
      for (unsigned col = x; col < x + width; col++) {
         const uint8_t *packed = src + loonggpu_color_texel_offset(image, level, col, row, bytes);
         uint16_t texel = 0;
         memcpy(&texel, packed, bytes);
         /* R4G4 gets zero/one for B/A, while the RGBA4 shadow uses RGBA order. */
         const uint8_t rgba[] = {
            (texel >> (bytes == 1 ? 4 : 12)) * 17,
            ((texel >> (bytes == 1 ? 0 : 8)) & 15) * 17,
            bytes == 1 ? 0 : ((texel >> 4) & 15) * 17,
            bytes == 1 ? 255 : (texel & 15) * 17,
         };
         memcpy(dst + loonggpu_color_texel_offset(shadow, level, col, row, 4), rgba, sizeof(rgba));
      }
   }
}

/* Each sample of an expanded image has an independent backing texel. */
static uint64_t
loonggpu_copy_sample_group_offset(const struct loonggpu_image *image, unsigned level,
                                  unsigned x, unsigned y, unsigned bytes)
{
   if (image->vk.samples == VK_SAMPLE_COUNT_4_BIT) {
      const struct loonggpu_image_level *layout = &image->levels[level];
      return layout->offset + 4 * loonggpu_tile2_offset(layout->row_pitch, x, y, bytes);
   }
   return loonggpu_color_texel_offset(image, level, x, y, bytes);
}

static enum pipe_format
loonggpu_color_backing_format(const struct loonggpu_image *image)
{
   const VkFormat format = image->vk.format;
   const VkFormat decoded = loonggpu_decoded_format(format);
   if (decoded != VK_FORMAT_UNDEFINED)
      return vk_format_to_pipe_format(decoded);
   return vk_format_to_pipe_format(loonggpu_image_color_is_expanded(image) ?
                                   loonggpu_format_expanded_color(format) : format);
}

static bool
loonggpu_image_copy_supported(const struct loonggpu_image *src,
                              const struct loonggpu_image *dst)
{
   if (src->vk.samples != dst->vk.samples)
      return false;

   const VkFormat src_format = src->vk.format;
   const VkFormat dst_format = dst->vk.format;
   if (src_format == dst_format)
      return true;

   if (src->compressed_offset || dst->compressed_offset)
      return src->vk.samples == VK_SAMPLE_COUNT_1_BIT &&
         !src->tile2 && !dst->tile2 &&
         !loonggpu_image_color_is_expanded(src) &&
         !loonggpu_image_color_is_expanded(dst) &&
         vk_format_get_blocksize(src_format) == vk_format_get_blocksize(dst_format);

   /* The CPU copy uses each image's own pitch and tile layout. For color
    * copies the Vulkan block size determines compatibility, including
    * formats that expand to RGBA8 in backing memory. */
   struct loonggpu_image_format_info src_info, dst_info;
   if (!loonggpu_format_image_info(src_format, &src_info) ||
       !loonggpu_format_image_info(dst_format, &dst_info) ||
       vk_format_is_compressed(src_format) || vk_format_is_compressed(dst_format))
      return false;

   const unsigned block_size = vk_format_get_blocksize(src_format);
   return block_size == vk_format_get_blocksize(dst_format);
}

struct loonggpu_depth_copy_layout {
   uint8_t storage_bytes;
   uint8_t image_offset;
   uint8_t buffer_bytes;
   uint8_t copy_bytes;
};

static struct loonggpu_depth_copy_layout
loonggpu_depth_copy_layout(VkFormat format, VkImageAspectFlags aspect)
{
   switch (format) {
   case VK_FORMAT_D16_UNORM:
      if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT)
         return (struct loonggpu_depth_copy_layout){4, 1, 2, 3};
      break;
   case VK_FORMAT_D32_SFLOAT:
      if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT)
         return (struct loonggpu_depth_copy_layout){4, 0, 4, 4};
      break;
   case VK_FORMAT_X8_D24_UNORM_PACK32:
      if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT)
         return (struct loonggpu_depth_copy_layout){4, 1, 4, 3};
      break;
   case VK_FORMAT_S8_UINT:
      if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT)
         return (struct loonggpu_depth_copy_layout){4, 0, 1, 1};
      break;
   case VK_FORMAT_D16_UNORM_S8_UINT:
   case VK_FORMAT_D24_UNORM_S8_UINT:
      /* Z24S8 stores stencil in byte zero. Depth transfers use a Vulkan
       * D16 or X8_D24 buffer element according to the image format. */
      if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
         const unsigned buffer_bytes = format == VK_FORMAT_D16_UNORM_S8_UINT ? 2 : 4;
         return (struct loonggpu_depth_copy_layout){4, 1, buffer_bytes, 3};
      }
      if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT)
         return (struct loonggpu_depth_copy_layout){4, 0, 1, 1};
      if (aspect == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))
         return (struct loonggpu_depth_copy_layout){4, 0, 0, 4};
      break;
   case VK_FORMAT_D32_SFLOAT_S8_UINT:
      if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT)
         return (struct loonggpu_depth_copy_layout){8, 0, 4, 4};
      if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT)
         return (struct loonggpu_depth_copy_layout){8, 4, 1, 1};
      if (aspect == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))
         return (struct loonggpu_depth_copy_layout){8, 0, 0, 8};
      break;
   default:
      break;
   }

   return (struct loonggpu_depth_copy_layout){0};
}

uint32_t
loonggpu_depth_storage_bytes(VkFormat format, VkImageAspectFlags aspects)
{
   return loonggpu_depth_copy_layout(format, aspects).storage_bytes;
}

/* Pointers address just the selected aspect. D16 and D24 use three
 * stored UNORM bytes, D32 uses float, and stencil uses one byte. */
static void
loonggpu_resolve_depth_stencil_texel(uint8_t *dst, const uint8_t *src,
                                     struct loonggpu_depth_copy_layout layout,
                                     VkResolveModeFlagBits mode, unsigned samples)
{
   if (mode == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT) {
      memcpy(dst, src + lco_vulkan_sample_slot(0) * layout.storage_bytes, layout.copy_bytes);
      return;
   }

   double result = 0.0;
   for (unsigned slot = 0; slot < samples; slot++) {
      uint32_t bits = 0;
      memcpy(&bits, src + slot * layout.storage_bytes, layout.copy_bytes);
      double value = layout.copy_bytes == sizeof(float) ? (double)uif(bits) : (double)bits;
      switch (mode) {
      case VK_RESOLVE_MODE_MIN_BIT: result = slot ? fmin(result, value) : value; break;
      case VK_RESOLVE_MODE_MAX_BIT: result = slot ? fmax(result, value) : value; break;
      case VK_RESOLVE_MODE_AVERAGE_BIT: result += value; break;
      default: UNREACHABLE("unexpected depth/stencil resolve mode");
      }
   }
   if (mode == VK_RESOLVE_MODE_AVERAGE_BIT)
      result /= samples;
   uint32_t bits = layout.copy_bytes == sizeof(float) ? fui((float)result) :
                                                        (uint32_t)(result + 0.5);
   memcpy(dst, &bits, layout.copy_bytes);
}

void
loonggpu_cmd_resolve_depth_stencil(struct loonggpu_cmd_buffer *cmd,
                                   const struct loonggpu_image_view *src,
                                   const struct loonggpu_image_view *dst,
                                   VkImageAspectFlagBits aspect, VkResolveModeFlagBits mode,
                                   VkRect2D area, uint32_t first_layer, uint32_t layer_count)
{
   if (!loonggpu_cmd_buffer_reserve(cmd, 0, layer_count))
      return;

   for (uint32_t i = 0; i < layer_count; i++) {
      cmd->transfers[cmd->transfer_count++] = (struct loonggpu_transfer){
         .kind = LOONGGPU_TRANSFER_RESOLVE_DEPTH_STENCIL,
         .src_image = src->image,
         .image = dst->image,
         .src_level = src->vk.base_mip_level,
         .dst_level = dst->vk.base_mip_level,
         .src_layer = src->vk.base_array_layer + first_layer + i,
         .dst_layer = dst->vk.base_array_layer + first_layer + i,
         .image_x = area.offset.x,
         .image_y = area.offset.y,
         .width = area.extent.width,
         .height = area.extent.height,
         .resolve_mode = mode,
         .aspect = aspect,
      };
   }
}

static struct loonggpu_transfer *
loonggpu_transfer_alloc(struct loonggpu_cmd_buffer *buffer)
{
	struct loonggpu_transfer *transfer;

	if (!loonggpu_cmd_buffer_reserve(buffer, 0, 1))
		return NULL;

	transfer = &buffer->transfers[buffer->transfer_count++];
	memset(transfer, 0, sizeof(*transfer));
	return transfer;
}

/* Each recorded range receives a page-aligned IB in transfer_batch_prepare.
 * Grouping these ranges retains the queue's ordinary dependency and fence. */
static void
loonggpu_record_linear_transfer(struct loonggpu_cmd_buffer *cmd,
                                struct loonggpu_buffer *dst, uint64_t dst_offset,
                                struct loonggpu_buffer *src, uint64_t src_offset,
                                uint64_t bytes, uint32_t fill_value)
{
   /* Four-byte elements produce the most packets for a given byte count. */
   static_assert(LOONGGPU_XDMA_MAX_LINEAR_BYTES <=
                 (DRM_LOONGGPU_LG200_XDMA_MAX_IB_DW / LOONGGPU_XDMA_PACKET_DW) *
                 LOONGGPU_XDMA_ROW_ELEMENTS * 4,
                 "the largest linear XDMA range must fit into one IB");

   while (bytes) {
      struct loonggpu_transfer *transfer = loonggpu_transfer_alloc(cmd);
      if (!transfer)
         return;

      uint64_t size = MIN2(bytes, LOONGGPU_XDMA_MAX_LINEAR_BYTES);
      transfer->kind = src ? LOONGGPU_TRANSFER_BUFFER_COPY : LOONGGPU_TRANSFER_FILL_BUFFER;
      transfer->src_buffer = src;
      transfer->dst_buffer = dst;
      transfer->src_offset = src ? src_offset : 0;
      transfer->dst_offset = dst_offset;
      transfer->byte_count = size;
      transfer->fill_value = fill_value;
      bytes -= size;
      src_offset += size;
      dst_offset += size;
   }
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdCopyBuffer(VkCommandBuffer commandBuffer, VkBuffer srcBuffer,
		       VkBuffer dstBuffer, uint32_t regionCount,
		       const VkBufferCopy *pRegions)
{
	VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, commandBuffer);

	struct loonggpu_buffer *src = loonggpu_buffer_from_handle(srcBuffer);
	struct loonggpu_buffer *dst = loonggpu_buffer_from_handle(dstBuffer);

	if (!regionCount || !pRegions)
		return;

	for (uint32_t i = 0; i < regionCount; i++) {
		const VkBufferCopy *region = &pRegions[i];
		uint64_t src_available, dst_available;

		if (!loonggpu_transfer_buffer_host(src, region->srcOffset, 0,
						   &src_available) ||
		    !loonggpu_transfer_buffer_host(dst, region->dstOffset, 0,
						   &dst_available)) {
			buffer->transfer_conflict = true;
			continue;
		}

		/* Bound the packet to both Vulkan buffers even when the caller
		 * supplies an oversized region within their backing allocations. */
		const uint64_t size = MIN3(region->size, src_available, dst_available);
		loonggpu_record_linear_transfer(buffer, dst, region->dstOffset, src,
					       region->srcOffset, size, 0);
	}
}

/*
 * CmdUpdateBuffer copies host data into a buffer.  The payload is staged now -
 * the specification only promises pData for the duration of the call - and
 * applied at submit in recorded order with every other transfer, so an update
 * recorded after a copy wins, exactly as the command order says.
 */
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdUpdateBuffer(VkCommandBuffer commandBuffer, VkBuffer _dst,
                         VkDeviceSize dstOffset, VkDeviceSize dataSize,
                         const void *pData)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, commandBuffer);
   struct loonggpu_buffer *dst = loonggpu_buffer_from_handle(_dst);
   struct loonggpu_transfer *transfer;
   uint8_t *copy;

   if (!buffer)
      return;

   /* Vulkan's own bounds for this command: 1..65536 bytes, 4-aligned. */
   if (!dataSize || dataSize > 65536 ||
       (dataSize & 3) || (dstOffset & 3) || !pData ||
       !loonggpu_transfer_buffer_host(dst, dstOffset, dataSize, NULL)) {
      buffer->transfer_conflict = true;
      return;
   }

   copy = vk_alloc(&buffer->vk.pool->alloc, dataSize, 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!copy) {
      buffer->transfer_conflict = true;
      vk_command_buffer_set_error(&buffer->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   memcpy(copy, pData, dataSize);

   transfer = loonggpu_transfer_alloc(buffer);
   if (!transfer) {
      vk_free(&buffer->vk.pool->alloc, copy);
      return;
   }

   transfer->kind = LOONGGPU_TRANSFER_UPDATE_BUFFER;
   transfer->dst_buffer = dst;
   transfer->dst_offset = dstOffset;
   transfer->byte_count = dataSize;
   transfer->update_data = copy;
}

/* CPU color blits use Mesa's typed format conversion. Integer channels never
 * pass through float, and sRGB is decoded before filtering and encoded only
 * when writing the destination. This describes transfer support, not sampler
 * filtering, GPU cache visibility, or a hardware blit engine. */
bool
loonggpu_blit_format_supported(VkFormat format)
{
   if (loonggpu_format_depth_info(format, &(uint8_t){0}, &(uint32_t){0}))
      return true;

   struct loonggpu_image_format_info image;
   if (!loonggpu_format_image_info(format, &image))
      return false;
   enum pipe_format pf = vk_format_to_pipe_format(format);
   const struct util_format_unpack_description *unpack = util_format_unpack_description(pf);
   const struct util_format_pack_description *pack = util_format_pack_description(pf);
   return unpack && unpack->unpack_rgba && pack &&
      (util_format_is_pure_uint(pf) ? pack->pack_rgba_uint != NULL :
       util_format_is_pure_sint(pf) ? pack->pack_rgba_sint != NULL :
                                    pack->pack_rgba_float != NULL);
}

static const uint8_t *
blit_source_texel(const struct loonggpu_image *image, const uint8_t *base,
                  unsigned level, uint32_t bytes, int64_t x, int64_t y, int64_t z)
{
   /* Vulkan permits filtering to clamp at the source image boundary. The
    * rectangle determines the transform, not the image's clamp extent. */
   const VkExtent3D extent = vk_image_mip_level_extent(&image->vk, level);
   x = CLAMP(x, 0, (int64_t)extent.width - 1);
   y = CLAMP(y, 0, (int64_t)extent.height - 1);
   z = CLAMP(z, 0, (int64_t)extent.depth - 1);
   return base + loonggpu_image_slice_offset(image, level, z) +
          loonggpu_color_texel_offset(image, level, x, y, bytes);
}

static void
blit_sample_linear_xy(const struct loonggpu_image *src, const uint8_t *base,
                      enum pipe_format format, unsigned level, uint32_t bytes,
                      double sx, double sy, int64_t z, float result[4])
{
   /* The transform produces texel centers. Linear interpolation uses the
    * two surrounding centers on each axis; retain fractional precision for
    * minification, nonzero origins, and independently reversed rectangles. */
   sx -= 0.5;
   sy -= 0.5;
   int64_t x = (int64_t)floor(sx), y = (int64_t)floor(sy);
   float fx = sx - x, fy = sy - y;
   float samples[2][2][4];
   for (unsigned j = 0; j < 2; j++)
      for (unsigned i = 0; i < 2; i++)
         util_format_unpack_rgba(format, samples[j][i],
                                blit_source_texel(src, base, level, bytes, x + i, y + j, z), 1);
   for (unsigned c = 0; c < 4; c++) {
      /* Avoid multiplying an unused infinite neighbor by zero at an exact
       * center (e.g. a 1:1 floating-point blit). */
      float top = fx == 0 ? samples[0][0][c] :
                  samples[0][0][c] * (1 - fx) + samples[0][1][c] * fx;
      float bottom = fx == 0 ? samples[1][0][c] :
                     samples[1][0][c] * (1 - fx) + samples[1][1][c] * fx;
      result[c] = fy == 0 ? top : top * (1 - fy) + bottom * fy;
   }
}

static void
blit_color_texel(const struct loonggpu_image *src, const uint8_t *base,
                 enum pipe_format src_format, enum pipe_format dst_format,
                 unsigned level, uint32_t src_bytes, const struct loonggpu_image *dst_image,
                 uint8_t *dst, double sx, double sy,
                 double sz, bool linear)
{
   uint8_t packed[8];
   uint8_t *const backing = dst;
   const bool expanded = loonggpu_image_color_is_expanded(dst_image);
   if (expanded)
      dst = packed;
   if (!linear) {
      const uint8_t *pixel = blit_source_texel(src, base, level, src_bytes,
                                               floor(sx), floor(sy), floor(sz));
      if (src_format == dst_format) {
         memcpy(dst, pixel, src_bytes);
      } else
         loonggpu_convert_color_texel(src_format, pixel, dst_format, dst);
      if (expanded)
         loonggpu_expand_color_texel(dst_image->vk.format, dst, backing);
      return;
   }

   sz -= 0.5;
   const int64_t z = floor(sz);
   const float fraction = sz - z;
   float result[4];
   blit_sample_linear_xy(src, base, src_format, level, src_bytes, sx, sy, z, result);
   if (fraction != 0) {
      float next[4];
      blit_sample_linear_xy(src, base, src_format, level, src_bytes, sx, sy, z + 1, next);
      for (unsigned c = 0; c < 4; c++)
         result[c] = result[c] * (1 - fraction) + next[c] * fraction;
   }
   util_format_pack_rgba(dst_format, dst, result, 1);
   if (expanded)
      loonggpu_expand_color_texel(dst_image->vk.format, dst, backing);
}

static bool
blit_offsets_valid(const struct loonggpu_image *image, unsigned level,
                   const VkOffset3D offsets[2])
{
   const VkExtent3D extent = vk_image_mip_level_extent(&image->vk, level);
   for (unsigned i = 0; i < 2; i++) {
      if (offsets[i].x < 0 || (uint32_t)offsets[i].x > extent.width ||
          offsets[i].y < 0 || (uint32_t)offsets[i].y > extent.height ||
          offsets[i].z < 0 || (uint32_t)offsets[i].z > extent.depth)
         return false;
   }
   return image->vk.image_type == VK_IMAGE_TYPE_3D ||
          (offsets[0].z == 0 && offsets[1].z == 1);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdBlitImage(VkCommandBuffer commandBuffer, VkImage _src,
                      VkImageLayout srcLayout, VkImage _dst,
                      VkImageLayout dstLayout, uint32_t regionCount,
                      const VkImageBlit *pRegions, VkFilter filter)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, commandBuffer);
   struct loonggpu_image *src = loonggpu_image_from_handle(_src);
   struct loonggpu_image *dst = loonggpu_image_from_handle(_dst);
   uint32_t src_texel = 0, dst_texel = 0;

   (void)srcLayout;
   (void)dstLayout;

   if (!buffer)
      return;

   if (!src || !dst || !pRegions || !regionCount ||
       (filter != VK_FILTER_NEAREST && filter != VK_FILTER_LINEAR) ||
       src->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       dst->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       !(src->compressed_offset ?
         loonggpu_decoded_format_info(src->vk.format,
                                        &(struct loonggpu_image_format_info){0}) :
         (src->tile2 ? loonggpu_format_block_size(src->vk.format, &src_texel) :
                      loonggpu_transfer_texel_bytes(src, &src_texel))) ||
       dst->compressed_offset ||
       !(dst->tile2 ? loonggpu_format_block_size(dst->vk.format, &dst_texel) :
                      loonggpu_transfer_texel_bytes(dst, &dst_texel)) ||
       (!src->compressed_offset && !loonggpu_blit_format_supported(src->vk.format)) ||
       !loonggpu_blit_format_supported(dst->vk.format) ||
       !loonggpu_transfer_image_host(src) ||
       !loonggpu_transfer_image_host(dst)) {
      buffer->transfer_conflict = true;
      vk_command_buffer_set_error(&buffer->vk, VK_ERROR_UNKNOWN);
      return;
   }

   VkFormat src_vk_format = src->compressed_offset ?
      loonggpu_decoded_format(src->vk.format) : src->vk.format;
   if (src->compressed_offset)
      src_texel = vk_format_get_blocksize(src_vk_format);
   enum pipe_format src_format = vk_format_to_pipe_format(src_vk_format);
   enum pipe_format dst_format = vk_format_to_pipe_format(dst->vk.format);
   const bool depth_stencil = src->tile2 || dst->tile2;
   if (util_format_is_pure_uint(src_format) != util_format_is_pure_uint(dst_format) ||
       util_format_is_pure_sint(src_format) != util_format_is_pure_sint(dst_format) ||
       (depth_stencil && (src_format != dst_format || filter != VK_FILTER_NEAREST)) ||
       (filter == VK_FILTER_LINEAR && util_format_is_pure_integer(src_format))) {
      buffer->transfer_conflict = true;
      vk_command_buffer_set_error(&buffer->vk, VK_ERROR_UNKNOWN);
      return;
   }

   for (uint32_t i = 0; i < regionCount; i++) {
      const VkImageBlit *region = &pRegions[i];
      int64_t src_w, src_h, dst_w, dst_h;
      const uint32_t layers = loonggpu_transfer_layer_count(src, &region->srcSubresource);
      const bool dst_volume = dst->vk.image_type == VK_IMAGE_TYPE_3D;

      const VkImageAspectFlags aspect = region->srcSubresource.aspectMask;
      if (aspect != region->dstSubresource.aspectMask ||
          (depth_stencil ? !loonggpu_depth_copy_layout(src->vk.format, aspect).copy_bytes :
                           aspect != VK_IMAGE_ASPECT_COLOR_BIT) ||
          region->srcSubresource.mipLevel >= src->vk.mip_levels ||
          region->dstSubresource.mipLevel >= dst->vk.mip_levels ||
          !layers || layers != loonggpu_transfer_layer_count(dst, &region->dstSubresource) ||
          !blit_offsets_valid(src, region->srcSubresource.mipLevel, region->srcOffsets) ||
          !blit_offsets_valid(dst, region->dstSubresource.mipLevel, region->dstOffsets)) {
         buffer->transfer_conflict = true;
         vk_command_buffer_set_error(&buffer->vk, VK_ERROR_UNKNOWN);
         continue;
      }

      src_w = (int64_t)region->srcOffsets[1].x - region->srcOffsets[0].x;
      src_h = (int64_t)region->srcOffsets[1].y - region->srcOffsets[0].y;
      dst_w = (int64_t)region->dstOffsets[1].x - region->dstOffsets[0].x;
      dst_h = (int64_t)region->dstOffsets[1].y - region->dstOffsets[0].y;
      const int32_t src_d = region->srcOffsets[1].z - region->srcOffsets[0].z;
      const int32_t dst_d = region->dstOffsets[1].z - region->dstOffsets[0].z;

      /* A zero destination dimension covers no texels. Source endpoints
       * may coincide: then every destination center samples that coordinate. */
      if (!dst_w || !dst_h || !dst_d)
         continue;

      const uint32_t slices = dst_volume ? abs(dst_d) : layers;
      const uint32_t dst_first = dst_volume ?
         MIN2(region->dstOffsets[0].z, region->dstOffsets[1].z) :
         region->dstSubresource.baseArrayLayer;
      if (!loonggpu_cmd_buffer_reserve(buffer, 0, slices))
         return;
      for (uint32_t slice = 0; slice < slices; slice++) {
         buffer->transfers[buffer->transfer_count++] = (struct loonggpu_transfer){
            .kind = LOONGGPU_TRANSFER_IMAGE_BLIT,
            .src_image = src,
            .image = dst,
            .aspect = aspect,
            .src_level = region->srcSubresource.mipLevel,
            .dst_level = region->dstSubresource.mipLevel,
            .src_layer = region->srcSubresource.baseArrayLayer + (dst_volume ? 0 : slice),
            .dst_layer = dst_first + slice,
            .src_z = region->srcOffsets[dst_d < 0].z +
               ((dst_volume ? slice : 0) + 0.5) * src_d / dst_d,
            .src_offset = region->srcOffsets[dst_w < 0].x,
            .dst_offset = region->srcOffsets[dst_h < 0].y,
            .image_x = MIN2(region->dstOffsets[0].x, region->dstOffsets[1].x),
            .image_y = MIN2(region->dstOffsets[0].y, region->dstOffsets[1].y),
            .src_width = dst_w < 0 ? -src_w : src_w,
            .src_height = dst_h < 0 ? -src_h : src_h,
            .width = llabs(dst_w),
            .height = llabs(dst_h),
            .texel_bytes = src_texel,
            .filter_linear = filter == VK_FILTER_LINEAR,
         };
      }
   }
}

/* The 1.3 form of BlitImage. */
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdBlitImage2(VkCommandBuffer commandBuffer,
                       const VkBlitImageInfo2 *pBlitImageInfo)
{
   VkImageBlit regions[8];
   uint32_t count = pBlitImageInfo ? pBlitImageInfo->regionCount : 0;
   const VkImageBlit2 *src = pBlitImageInfo ? pBlitImageInfo->pRegions : NULL;

   if (!count || !src)
      return;

   while (count) {
      uint32_t n = count > ARRAY_SIZE(regions) ?
                   (uint32_t)ARRAY_SIZE(regions) : count;

      for (uint32_t i = 0; i < n; i++) {
         regions[i].srcSubresource = src[i].srcSubresource;
         regions[i].dstSubresource = src[i].dstSubresource;
         regions[i].srcOffsets[0] = src[i].srcOffsets[0];
         regions[i].srcOffsets[1] = src[i].srcOffsets[1];
         regions[i].dstOffsets[0] = src[i].dstOffsets[0];
         regions[i].dstOffsets[1] = src[i].dstOffsets[1];
      }

      loonggpu_CmdBlitImage(commandBuffer, pBlitImageInfo->srcImage,
                            pBlitImageInfo->srcImageLayout,
                            pBlitImageInfo->dstImage,
                            pBlitImageInfo->dstImageLayout, n, regions,
                            pBlitImageInfo->filter);
      src += n;
      count -= n;
   }
}

/* A copy preserves texel bits. Each endpoint uses its own row pitch or
 * depth tile offsets, and the queue worker waits for earlier GPU producers. */
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdCopyImage(VkCommandBuffer commandBuffer, VkImage _src,
                      VkImageLayout srcLayout, VkImage _dst,
                      VkImageLayout dstLayout, uint32_t regionCount,
                      const VkImageCopy *pRegions)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, commandBuffer);
   struct loonggpu_image *src_image = loonggpu_image_from_handle(_src);
   struct loonggpu_image *dst_image = loonggpu_image_from_handle(_dst);

   (void)srcLayout;
   (void)dstLayout;

   if (!buffer)
      return;

   if (!src_image || !dst_image || !pRegions || !regionCount) {
      buffer->transfer_conflict = true;
      return;
   }

   for (uint32_t i = 0; i < regionCount; i++) {
      const VkImageCopy *region = &pRegions[i];
      struct loonggpu_image *src = loonggpu_image_plane(src_image, region->srcSubresource.aspectMask);
      struct loonggpu_image *dst = loonggpu_image_plane(dst_image, region->dstSubresource.aspectMask);
      if (!src || !dst || !loonggpu_image_copy_supported(src, dst) ||
          !loonggpu_transfer_image_host(src) || !loonggpu_transfer_image_host(dst)) {
         buffer->transfer_conflict = true;
         continue;
      }
      const VkImageAspectFlags aspect = src != src_image ? VK_IMAGE_ASPECT_COLOR_BIT : region->srcSubresource.aspectMask;
      const VkImageAspectFlags dst_aspect = dst != dst_image ? VK_IMAGE_ASPECT_COLOR_BIT : region->dstSubresource.aspectMask;
      const bool src_volume = src->vk.image_type == VK_IMAGE_TYPE_3D;
      const bool dst_volume = dst->vk.image_type == VK_IMAGE_TYPE_3D;
      const uint32_t src_layers = loonggpu_transfer_layer_count(src, &region->srcSubresource);
      const uint32_t dst_layers = loonggpu_transfer_layer_count(dst, &region->dstSubresource);
      const uint32_t slices = src_volume || dst_volume ? region->extent.depth : src_layers;
      const unsigned src_block_width = src->compressed_offset ?
         vk_format_get_blockwidth(src->vk.format) : 1;
      const unsigned src_block_height = src->compressed_offset ?
         vk_format_get_blockheight(src->vk.format) : 1;
      const unsigned dst_block_width = dst->compressed_offset ?
         vk_format_get_blockwidth(dst->vk.format) : 1;
      const unsigned dst_block_height = dst->compressed_offset ?
         vk_format_get_blockheight(dst->vk.format) : 1;
      const unsigned width = DIV_ROUND_UP(region->extent.width, src_block_width);
      const unsigned height = DIV_ROUND_UP(region->extent.height, src_block_height);
      VkOffset3D src_offset = region->srcOffset;
      VkOffset3D dst_offset = region->dstOffset;
      if (src_offset.x % (int)src_block_width || src_offset.y % (int)src_block_height ||
          dst_offset.x % (int)dst_block_width || dst_offset.y % (int)dst_block_height) {
         buffer->transfer_conflict = true;
         continue;
      }
      src_offset.x /= (int)src_block_width;
      src_offset.y /= (int)src_block_height;
      dst_offset.x /= (int)dst_block_width;
      dst_offset.y /= (int)dst_block_height;
      const VkExtent3D src_size = {
         width, height, src_volume ? region->extent.depth : 1,
      };
      const VkExtent3D dst_size = {
         width, height, dst_volume ? region->extent.depth : 1,
      };
      uint32_t texel_bytes = 0;

      if (src->tile2)
         texel_bytes = loonggpu_depth_copy_layout(src->vk.format, aspect).storage_bytes;
      else if (aspect == VK_IMAGE_ASPECT_COLOR_BIT)
         loonggpu_transfer_texel_bytes(src, &texel_bytes);

      const unsigned src_level = region->srcSubresource.mipLevel;
      const unsigned dst_level = region->dstSubresource.mipLevel;
      if (src_level >= src->vk.mip_levels || dst_level >= dst->vk.mip_levels) {
         buffer->transfer_conflict = true;
         continue;
      }
      VkExtent3D src_extent = vk_image_mip_level_extent(&src->vk, src_level);
      VkExtent3D dst_extent = vk_image_mip_level_extent(&dst->vk, dst_level);
      src_extent.width = DIV_ROUND_UP(src_extent.width, src_block_width);
      src_extent.height = DIV_ROUND_UP(src_extent.height, src_block_height);
      dst_extent.width = DIV_ROUND_UP(dst_extent.width, dst_block_width);
      dst_extent.height = DIV_ROUND_UP(dst_extent.height, dst_block_height);
      if (dst_aspect != aspect || !texel_bytes ||
          !slices || src_layers != (src_volume ? 1 : slices) ||
          dst_layers != (dst_volume ? 1 : slices) ||
          !region->extent.width || !region->extent.height || !region->extent.depth ||
          (!src_volume && !dst_volume && region->extent.depth != 1) ||
          !loonggpu_image_copy_box_fits(src_offset, src_size, src_extent) ||
          !loonggpu_image_copy_box_fits(dst_offset, dst_size, dst_extent)) {
         buffer->transfer_conflict = true;
         continue;
      }

      if (!loonggpu_cmd_buffer_reserve(buffer, 0, slices))
         return;
      const uint32_t src_first = src_volume ? (uint32_t)region->srcOffset.z :
                                             region->srcSubresource.baseArrayLayer;
      const uint32_t dst_first = dst_volume ? (uint32_t)region->dstOffset.z :
                                             region->dstSubresource.baseArrayLayer;
      for (uint32_t slice = 0; slice < slices; slice++) {
         buffer->transfers[buffer->transfer_count++] = (struct loonggpu_transfer){
            .kind = LOONGGPU_TRANSFER_IMAGE_COPY,
            .src_image = src,
            .image = dst,
            .src_level = src_level,
            .dst_level = dst_level,
            .src_layer = src_first + slice,
            .dst_layer = dst_first + slice,
            .image_x = dst_offset.x,
            .image_y = dst_offset.y,
            .src_offset = src_offset.x,
            .dst_offset = src_offset.y,
            .width = width,
            .height = height,
            .aspect = aspect,
            .texel_bytes = texel_bytes,
         };
      }
   }
}

/* The 1.3 form of CopyImage: same regions, newer scaffolding. */
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdCopyImage2(VkCommandBuffer commandBuffer,
                       const VkCopyImageInfo2 *pCopyImageInfo)
{
   VkImageCopy regions[8];
   uint32_t count = pCopyImageInfo ? pCopyImageInfo->regionCount : 0;
   const VkImageCopy2 *src = pCopyImageInfo ? pCopyImageInfo->pRegions : NULL;

   if (!count || !src)
      return;

   while (count) {
      uint32_t n = count > ARRAY_SIZE(regions) ?
                   (uint32_t)ARRAY_SIZE(regions) : count;

      for (uint32_t i = 0; i < n; i++) {
         regions[i].srcSubresource = src[i].srcSubresource;
         regions[i].srcOffset = src[i].srcOffset;
         regions[i].dstSubresource = src[i].dstSubresource;
         regions[i].dstOffset = src[i].dstOffset;
         regions[i].extent = src[i].extent;
      }

      loonggpu_CmdCopyImage(commandBuffer, pCopyImageInfo->srcImage,
                            pCopyImageInfo->srcImageLayout,
                            pCopyImageInfo->dstImage,
                            pCopyImageInfo->dstImageLayout, n, regions);
      src += n;
      count -= n;
   }
}

/*
 * The 1.3 form of CopyBuffer.  The promoted path is a staged transfer with no
 * per-region state of its own, so the *2 form only rewrites the region array;
 * the chunking exists because the promoted call takes a plain array and this
 * one may be handed more regions than fit on the stack.
 */
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdCopyBuffer2(VkCommandBuffer commandBuffer,
                        const VkCopyBufferInfo2 *pCopyBufferInfo)
{
   const VkBufferCopy2 *regions = pCopyBufferInfo->pRegions;
   uint32_t count = pCopyBufferInfo->regionCount;
   uint32_t done = 0;

   if (!count || !regions)
      return;

   while (done < count) {
      VkBufferCopy chunk[8];
      uint32_t n = count - done > ARRAY_SIZE(chunk) ?
                   (uint32_t)ARRAY_SIZE(chunk) : count - done;

      for (uint32_t i = 0; i < n; i++) {
         chunk[i].srcOffset = regions[done + i].srcOffset;
         chunk[i].dstOffset = regions[done + i].dstOffset;
         chunk[i].size = regions[done + i].size;
      }

      loonggpu_CmdCopyBuffer(commandBuffer, pCopyBufferInfo->srcBuffer,
                             pCopyBufferInfo->dstBuffer, n, chunk);
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdFillBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
		       VkDeviceSize dstOffset, VkDeviceSize size,
		       uint32_t data)
{
	VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, commandBuffer);
	struct loonggpu_buffer *dst = loonggpu_buffer_from_handle(dstBuffer);
	uint64_t available = 0;

	if (!dst || !loonggpu_transfer_buffer_host(dst, dstOffset, 0,
						   &available)) {
		buffer->transfer_conflict = true;
		return;
	}

	/* VK_WHOLE_SIZE (and the vkCmdFillBuffer contract) means the rest of the
	 * buffer; a size that is not a multiple of four is rejected by Vulkan,
	 * so the fill is a whole-word pattern. */
	if (size == VK_WHOLE_SIZE)
		size = available & ~(uint64_t)3;

	if (!size || (size & 3) || !loonggpu_transfer_buffer_host(dst, dstOffset,
								  size, NULL)) {
		buffer->transfer_conflict = true;
		return;
	}

	loonggpu_record_linear_transfer(buffer, dst, dstOffset, NULL, 0, size, data);
}

/* Row stride of the buffer side of an image copy, in bytes. */
static uint64_t loonggpu_transfer_buffer_stride(uint32_t bufferRowLength,
						uint32_t width,
						uint32_t texel_bytes)
{
	return bufferRowLength ? (uint64_t)bufferRowLength * texel_bytes :
		(uint64_t)width * texel_bytes;
}

/* Record one buffer/image region.  The two directions share the geometry;
 * @to_image decides which side the buffer is. */
static void loonggpu_transfer_record_image_region(
	struct loonggpu_cmd_buffer *buffer, struct loonggpu_buffer *buf,
	struct loonggpu_image *parent, const VkBufferImageCopy *region,
	bool to_image)
{
	const VkImageSubresourceLayers *sub = &region->imageSubresource;
	struct loonggpu_image *image = loonggpu_image_plane(parent, sub->aspectMask);
	const VkImageAspectFlags aspect = image != parent ? VK_IMAGE_ASPECT_COLOR_BIT : sub->aspectMask;
	uint32_t texel_bytes = 0;
	uint64_t stride, byte_count, layer_stride = 0, span;

	if (!buf || !image || !buf->memory ||
	    !(image->memory || image->owned_bo) ||
	    image->vk.samples > VK_SAMPLE_COUNT_1_BIT ||
	    !loonggpu_transfer_image_host(image)) {
		buffer->transfer_conflict = true;
		return;
	}

	const bool volume = image->vk.image_type == VK_IMAGE_TYPE_3D;
	const uint32_t array_layers = loonggpu_transfer_layer_count(image, sub);
	const uint32_t slices = volume ? region->imageExtent.depth : array_layers;
	if (sub->mipLevel >= image->vk.mip_levels || !array_layers ||
	    !region->imageExtent.width || !region->imageExtent.height ||
	    !region->imageExtent.depth) {
		buffer->transfer_conflict = true;
		return;
	}

	if (image->tile2)
		texel_bytes = loonggpu_depth_copy_layout(image->vk.format,
			aspect).buffer_bytes;
	else if (aspect == VK_IMAGE_ASPECT_COLOR_BIT)
		loonggpu_transfer_texel_bytes(image, &texel_bytes);
	if (texel_bytes && loonggpu_image_color_is_expanded(image))
		texel_bytes = vk_format_get_blocksize(image->vk.format);

	if (!texel_bytes) {
		buffer->transfer_conflict = true;
		return;
	}

	const VkExtent3D extent = vk_image_mip_level_extent(&image->vk, sub->mipLevel);
	if (!loonggpu_image_copy_box_fits(region->imageOffset, region->imageExtent, extent)) {
		buffer->transfer_conflict = true;
		return;
	}

	const unsigned block_width = image->compressed_offset ?
		vk_format_get_blockwidth(image->vk.format) : 1;
	const unsigned block_height = image->compressed_offset ?
		vk_format_get_blockheight(image->vk.format) : 1;
	if (region->imageOffset.x % (int)block_width || region->imageOffset.y % (int)block_height ||
	    region->bufferRowLength % block_width || region->bufferImageHeight % block_height) {
		buffer->transfer_conflict = true;
		return;
	}
	const unsigned width = DIV_ROUND_UP(region->imageExtent.width, block_width);
	const unsigned height = DIV_ROUND_UP(region->imageExtent.height, block_height);
	stride = loonggpu_transfer_buffer_stride(region->bufferRowLength / block_width,
						 width, texel_bytes);
	if (stride < (uint64_t)width * texel_bytes) {
		buffer->transfer_conflict = true;
		return;
	}

	byte_count = stride * (height - 1) + (uint64_t)width * texel_bytes;

	const uint32_t layer_rows = region->bufferImageHeight ?
		region->bufferImageHeight / block_height : height;
	if (layer_rows < height ||
	    (slices > 1 && __builtin_mul_overflow(stride, layer_rows, &layer_stride)) ||
	    __builtin_mul_overflow(layer_stride, slices - 1, &span) ||
	    __builtin_add_overflow(span, byte_count, &span) ||
	    !loonggpu_transfer_buffer_host(buf, region->bufferOffset, span, NULL)) {
		buffer->transfer_conflict = true;
		return;
	}

	const uint64_t pitch = image->compressed_offset ?
		image->compressed_levels[sub->mipLevel].row_pitch : image->layer_stride ?
		image->levels[sub->mipLevel].row_pitch : image->row_pitch;
	if (pitch < (uint64_t)DIV_ROUND_UP(extent.width, block_width) * texel_bytes) {
		buffer->transfer_conflict = true;
		return;
	}

	const uint32_t first_slice = volume ? (uint32_t)region->imageOffset.z : sub->baseArrayLayer;
	if (!loonggpu_cmd_buffer_reserve(buffer, 0, slices))
		return;
	for (uint32_t slice = 0; slice < slices; slice++) {
		buffer->transfers[buffer->transfer_count++] = (struct loonggpu_transfer){
			.kind = to_image ? LOONGGPU_TRANSFER_BUFFER_TO_IMAGE :
					   LOONGGPU_TRANSFER_IMAGE_TO_BUFFER,
			.buffer = buf,
			.buffer_offset = region->bufferOffset + layer_stride * slice,
			.buffer_stride = stride,
			.byte_count = byte_count,
			.image = image,
			.dst_level = sub->mipLevel,
			.dst_layer = first_slice + slice,
			.image_x = region->imageOffset.x / (int)block_width,
			.image_y = region->imageOffset.y / (int)block_height,
			.width = width,
			.height = height,
			.aspect = aspect,
			.texel_bytes = texel_bytes,
		};
	}
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdCopyBufferToImage(VkCommandBuffer commandBuffer,
			      VkBuffer srcBuffer, VkImage dstImage,
			      VkImageLayout dstImageLayout,
			      uint32_t regionCount,
			      const VkBufferImageCopy *pRegions)
{
	VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, commandBuffer);

	if (!regionCount || !pRegions)
		return;

	/* Recorded but not applied to a layout: the driver tracks no image
	 * layouts beyond what vkCmdPipelineBarrier reports. */
	(void)dstImageLayout;

	for (uint32_t i = 0; i < regionCount; i++)
		loonggpu_transfer_record_image_region(
			buffer, loonggpu_buffer_from_handle(srcBuffer),
			loonggpu_image_from_handle(dstImage), &pRegions[i], true);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdCopyImageToBuffer(VkCommandBuffer commandBuffer,
			      VkImage srcImage, VkImageLayout srcImageLayout,
			      VkBuffer dstBuffer, uint32_t regionCount,
			      const VkBufferImageCopy *pRegions)
{
	VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, commandBuffer);

	if (!regionCount || !pRegions)
		return;

	(void)srcImageLayout;

	for (uint32_t i = 0; i < regionCount; i++)
		loonggpu_transfer_record_image_region(
			buffer, loonggpu_buffer_from_handle(dstBuffer),
			loonggpu_image_from_handle(srcImage), &pRegions[i], false);
}

/*
 * vkCmdCopyBufferToImage2 / vkCmdCopyImageToBuffer2: the Vulkan 1.3 spellings.
 * The region payload differs only in the struct type, so translate it and reuse
 * the 1.0 implementation instead of maintaining a second copy of the rules.
 */
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdCopyBufferToImage2(VkCommandBuffer commandBuffer,
                               const VkCopyBufferToImageInfo2 *pCopyBufferToImageInfo)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, commandBuffer);

   if (!buffer || !pCopyBufferToImageInfo)
      return;
   if (!pCopyBufferToImageInfo->regionCount)
      return;

   const uint32_t count = pCopyBufferToImageInfo->regionCount;
   VkBufferImageCopy *regions = malloc((size_t)count * sizeof(*regions));
   if (!regions) {
      vk_command_buffer_set_error(&buffer->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   for (uint32_t i = 0; i < count; i++) {
      const VkBufferImageCopy2 *region = &pCopyBufferToImageInfo->pRegions[i];
      regions[i] = (VkBufferImageCopy){
         .bufferOffset = region->bufferOffset,
         .bufferRowLength = region->bufferRowLength,
         .bufferImageHeight = region->bufferImageHeight,
         .imageSubresource = region->imageSubresource,
         .imageOffset = region->imageOffset,
         .imageExtent = region->imageExtent,
      };
   }

   loonggpu_CmdCopyBufferToImage(commandBuffer,
                                 pCopyBufferToImageInfo->srcBuffer,
                                 pCopyBufferToImageInfo->dstImage,
                                 pCopyBufferToImageInfo->dstImageLayout,
                                 count, regions);
   free(regions);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdCopyImageToBuffer2(VkCommandBuffer commandBuffer,
                               const VkCopyImageToBufferInfo2 *pCopyImageToBufferInfo)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, commandBuffer);

   if (!buffer || !pCopyImageToBufferInfo)
      return;
   if (!pCopyImageToBufferInfo->regionCount)
      return;

   const uint32_t count = pCopyImageToBufferInfo->regionCount;
   VkBufferImageCopy *regions = malloc((size_t)count * sizeof(*regions));
   if (!regions) {
      vk_command_buffer_set_error(&buffer->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   for (uint32_t i = 0; i < count; i++) {
      const VkBufferImageCopy2 *region = &pCopyImageToBufferInfo->pRegions[i];
      regions[i] = (VkBufferImageCopy){
         .bufferOffset = region->bufferOffset,
         .bufferRowLength = region->bufferRowLength,
         .bufferImageHeight = region->bufferImageHeight,
         .imageSubresource = region->imageSubresource,
         .imageOffset = region->imageOffset,
         .imageExtent = region->imageExtent,
      };
   }

   loonggpu_CmdCopyImageToBuffer(commandBuffer,
                                 pCopyImageToBufferInfo->srcImage,
                                 pCopyImageToBufferInfo->srcImageLayout,
                                 pCopyImageToBufferInfo->dstBuffer,
                                 count, regions);
   free(regions);
}

/* Pack one clear value into the 32-bit texel the image format stores. */
static bool
loonggpu_transfer_clear_pattern(const struct loonggpu_image *image, VkFormat format,
                               const VkClearColorValue *color,
                               uint32_t words[4], uint32_t *texel_bytes)
{
   struct loonggpu_image_format_info info;
   if (!loonggpu_format_image_info(format, &info) ||
       !loonggpu_blit_format_supported(format))
      return false;

   const enum pipe_format pipe = vk_format_to_pipe_format(format);
   const bool packed = image->packed_color ||
      (image->packed_view_shadow && loonggpu_format_is_rgba4(format));
   if (!packed && loonggpu_format_uses_expanded_color(format)) {
      uint8_t packed[8];
      util_format_pack_rgba(pipe, packed, color, 1);
      loonggpu_expand_color_texel(format, packed, words);
   } else {
      util_format_pack_rgba(pipe, words, color, 1);
   }
   *texel_bytes = packed ? vk_format_get_blocksize(format) : info.block_size;
   return true;
}

/* Only replace a clear in the open transfer run. Each command (including
 * barriers and predicate changes) pins all transfers preceding it. Do not
 * fold into a rendering scope whose load ops can be discarded at End. */
static void
fold_previous_clear(struct loonggpu_cmd_buffer *buffer)
{
   const unsigned n = buffer->transfer_count;
   if (buffer->rendering_active || n < 2 ||
       (buffer->commands_tail && buffer->commands_tail->transfers_before >= n - 1))
      return;
   struct loonggpu_transfer *prev = &buffer->transfers[n - 2];
   const struct loonggpu_transfer *next = &buffer->transfers[n - 1];
   if (prev->kind != next->kind || prev->image != next->image ||
       prev->dst_level != next->dst_level || prev->dst_layer != next->dst_layer ||
       prev->aspect != next->aspect || prev->texel_bytes != next->texel_bytes ||
       prev->image_x < next->image_x || prev->image_y < next->image_y ||
       (uint64_t)prev->image_x + prev->width > (uint64_t)next->image_x + next->width ||
       (uint64_t)prev->image_y + prev->height > (uint64_t)next->image_y + next->height)
      return;
   *prev = *next;
   buffer->transfer_count--;
}

bool loonggpu_cmd_record_clear(struct loonggpu_cmd_buffer *buffer,
                               const struct loonggpu_image_view *view,
                               uint32_t base_layer, uint32_t layer_count,
                               uint32_t x, uint32_t y, uint32_t width, uint32_t height,
                               const VkClearColorValue *color)
{
   uint32_t texel_bytes = 0, words[4] = { 0, 0, 0, 0 };
   struct loonggpu_image *image = view->image;
   const VkFormat format = view->vk.format;
   const unsigned level = view->vk.base_mip_level;

   if (!buffer || !image || !color || !loonggpu_transfer_image_host(image) ||
       level >= image->vk.mip_levels)
      return false;
   if (base_layer >= view->vk.layer_count || !layer_count ||
       layer_count > view->vk.layer_count - base_layer)
      return false;
   base_layer += view->vk.base_array_layer;
   if (!loonggpu_transfer_clear_pattern(image, format, color, words, &texel_bytes))
      return false;
   const VkExtent3D extent = view->vk.extent;
   if (!width || !height || (uint64_t)x + width > extent.width ||
       (uint64_t)y + height > extent.height)
      return false;

   if (image->vk.samples == VK_SAMPLE_COUNT_4_BIT &&
       (x || y || width != extent.width || height != extent.height)) {
      const VkRect2D rect = {{x, y}, {width, height}};
      for (uint32_t layer = 0; layer < layer_count; layer++) {
         VkResult result = loonggpu_cmd_clear_msaa_color(buffer, image, format, base_layer + layer,
                                                         rect, color);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&buffer->vk, result);
            return false;
         }
      }
      return true;
   }

   if (!loonggpu_cmd_buffer_reserve(buffer, 0, layer_count))
      return false;

   for (uint32_t layer = 0; layer < layer_count; layer++) {
      struct loonggpu_transfer *transfer = &buffer->transfers[buffer->transfer_count++];
      *transfer = (struct loonggpu_transfer){
         .kind = view->block_texel ? LOONGGPU_TRANSFER_CLEAR_BLOCK_VIEW :
                                    LOONGGPU_TRANSFER_CLEAR_COLOR_IMAGE,
         .image = image,
         .dst_level = level,
         .dst_layer = base_layer + layer,
         .image_x = x,
         .image_y = y,
         .width = width,
         .height = height,
         .texel_bytes = texel_bytes,
         .fill_value = words[0],
      };
      memcpy(transfer->fill_words, words, sizeof(transfer->fill_words));
   }

   return true;
}

bool
loonggpu_cmd_record_depth_stencil_clear(struct loonggpu_cmd_buffer *buffer,
                                        struct loonggpu_image *image,
                                        unsigned level, uint32_t base_layer, uint32_t layer_count,
                                        uint32_t x, uint32_t y,
                                        uint32_t width, uint32_t height,
                                        VkImageAspectFlags aspects,
                                        VkClearDepthStencilValue value)
{
   if (!buffer || !image || !loonggpu_transfer_image_host(image) ||
       level >= image->vk.mip_levels || base_layer >= image->vk.array_layers ||
       !layer_count || layer_count > image->vk.array_layers - base_layer)
      return false;
   const VkExtent3D extent = vk_image_mip_level_extent(&image->vk, level);
   if (!width || !height || (uint64_t)x + width > extent.width ||
       (uint64_t)y + height > extent.height)
      return false;

   const struct loonggpu_depth_copy_layout layout =
      loonggpu_depth_copy_layout(image->vk.format, aspects);
   if (!layout.storage_bytes)
      return false;

   uint32_t words[2] = {0};
   if (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
      if (image->vk.format == VK_FORMAT_D24_UNORM_S8_UINT ||
          image->vk.format == VK_FORMAT_D16_UNORM_S8_UINT)
         words[0] = util_pack_z(PIPE_FORMAT_S8_UINT_Z24_UNORM, value.depth);
      else if (image->vk.format == VK_FORMAT_D16_UNORM ||
               image->vk.format == VK_FORMAT_X8_D24_UNORM_PACK32)
         words[0] = util_pack_z(PIPE_FORMAT_X8Z24_UNORM, value.depth);
      else
         memcpy(&words[0], &value.depth, sizeof(value.depth));
   }
   if (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
      const unsigned word = image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT;
      words[word] |= value.stencil & 0xff;
   }

   if (!loonggpu_cmd_buffer_reserve(buffer, 0, layer_count))
      return false;

   for (uint32_t layer = 0; layer < layer_count; layer++) {
      struct loonggpu_transfer *transfer = &buffer->transfers[buffer->transfer_count++];
      *transfer = (struct loonggpu_transfer){
         .kind = LOONGGPU_TRANSFER_CLEAR_DEPTH_IMAGE,
         .image = image,
         .dst_level = level,
         .dst_layer = base_layer + layer,
         .image_x = x,
         .image_y = y,
         .width = width,
         .height = height,
         .texel_bytes = layout.storage_bytes,
         .aspect = aspects,
      };
      memcpy(transfer->fill_words, words, sizeof(words));
      fold_previous_clear(buffer);
   }
   return true;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdClearColorImage(VkCommandBuffer commandBuffer, VkImage image,
			    VkImageLayout imageLayout,
			    const VkClearColorValue *pColor, uint32_t rangeCount,
			    const VkImageSubresourceRange *pRanges)
{
	VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, commandBuffer);
	struct loonggpu_image *target = loonggpu_image_from_handle(image);
	uint32_t texel_bytes, words[4] = {0};

	(void)imageLayout;

	if (!target || !loonggpu_transfer_image_host(target) ||
	    !pColor || !pRanges ||
	    !loonggpu_transfer_clear_pattern(target, target->vk.format, pColor, words, &texel_bytes)) {
		buffer->transfer_conflict = true;
		return;
	}

	for (uint32_t i = 0; i < rangeCount; i++) {
		VkImageSubresourceRange range;

		if (pRanges[i].aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
		    !loonggpu_image_resolve_range(&target->vk, &pRanges[i], &range)) {
			buffer->transfer_conflict = true;
			continue;
		}

		for (uint32_t j = 0; j < range.levelCount; j++) {
			const unsigned level = range.baseMipLevel + j;
			const VkExtent3D extent = vk_image_mip_level_extent(&target->vk, level);
			const uint32_t slices = target->vk.image_type == VK_IMAGE_TYPE_3D ?
				extent.depth : range.layerCount;
			if (!loonggpu_cmd_buffer_reserve(buffer, 0, slices))
				return;
			for (uint32_t layer = 0; layer < slices; layer++) {
				struct loonggpu_transfer *transfer =
					&buffer->transfers[buffer->transfer_count++];
				*transfer = (struct loonggpu_transfer){
					.kind = LOONGGPU_TRANSFER_CLEAR_COLOR_IMAGE,
					.image = target,
					.dst_level = level,
					.dst_layer = range.baseArrayLayer + layer,
					.width = extent.width,
					.height = extent.height,
					.texel_bytes = texel_bytes,
				};
				memcpy(transfer->fill_words, words, sizeof(words));
				fold_previous_clear(buffer);
			}
		}
	}
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdClearDepthStencilImage(VkCommandBuffer commandBuffer, VkImage _image,
                                   VkImageLayout imageLayout,
                                   const VkClearDepthStencilValue *pDepthStencil,
                                   uint32_t rangeCount,
                                   const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, commandBuffer);
   struct loonggpu_image *image = loonggpu_image_from_handle(_image);

   (void)imageLayout;

   if (!buffer)
      return;

   if (!image || !pDepthStencil || !pRanges) {
      buffer->transfer_conflict = true;
      return;
   }

   for (uint32_t i = 0; i < rangeCount; i++) {
      VkImageSubresourceRange range;
      if (!loonggpu_image_resolve_range(&image->vk, &pRanges[i], &range)) {
         buffer->transfer_conflict = true;
         continue;
      }

      for (unsigned mip = 0; mip < range.levelCount; mip++) {
         const unsigned level = range.baseMipLevel + mip;
         const VkExtent3D extent = vk_image_mip_level_extent(&image->vk, level);
         /* The depth unit is the cheap path for every shape the 2D ring
          * cannot fill; the host fill below remains the fallback. */
         const bool on_gpu = loonggpu_cmd_try_depth_stencil_clear_gpu(
                buffer, image, level, range.baseArrayLayer, range.layerCount,
                0, 0, extent.width, extent.height, range.aspectMask, *pDepthStencil, false);
         loonggpu_depth_clear_trace(range.aspectMask, level, extent.width, extent.height, on_gpu);
         if (on_gpu)
            continue;
         if (!loonggpu_cmd_record_depth_stencil_clear(
                buffer, image, level, range.baseArrayLayer, range.layerCount,
                0, 0, extent.width, extent.height, range.aspectMask, *pDepthStencil))
            buffer->transfer_conflict = true;
      }
   }
}

/* Four-sample color resolves use the texture unit to read every sample. */
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdResolveImage(VkCommandBuffer commandBuffer, VkImage _src,
                         VkImageLayout srcLayout, VkImage _dst,
                         VkImageLayout dstLayout, uint32_t regionCount,
                         const VkImageResolve *pRegions)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, commandBuffer);
   struct loonggpu_image *src = loonggpu_image_from_handle(_src);
   struct loonggpu_image *dst = loonggpu_image_from_handle(_dst);
   uint32_t texel_bytes = 0;

   (void)srcLayout;
   (void)dstLayout;

   if (!buffer)
      return;

   if (!src || !dst || !pRegions || !regionCount ||
       !loonggpu_format_copy_compatible(src->vk.format, dst->vk.format) ||
       !loonggpu_transfer_image_host(src) ||
       !loonggpu_transfer_image_host(dst) ||
       !loonggpu_transfer_texel_bytes(src, &texel_bytes)) {
      buffer->transfer_conflict = true;
      return;
   }

   for (uint32_t i = 0; i < regionCount; i++) {
      const VkImageResolve *region = &pRegions[i];
      struct loonggpu_transfer *transfer;
      const unsigned src_level = region->srcSubresource.mipLevel;
      const unsigned dst_level = region->dstSubresource.mipLevel;
      const unsigned layers = loonggpu_transfer_layer_count(src, &region->srcSubresource);

      if (region->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          region->dstSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          src_level >= src->vk.mip_levels || dst_level >= dst->vk.mip_levels ||
          !layers || layers != loonggpu_transfer_layer_count(dst, &region->dstSubresource) ||
          !region->extent.width || !region->extent.height ||
          region->extent.depth != 1 ||
          !loonggpu_image_copy_box_fits(region->srcOffset, region->extent,
                                       vk_image_mip_level_extent(&src->vk, src_level)) ||
          !loonggpu_image_copy_box_fits(region->dstOffset, region->extent,
                                       vk_image_mip_level_extent(&dst->vk, dst_level))) {
         buffer->transfer_conflict = true;
         continue;
      }

      if (src->vk.samples == VK_SAMPLE_COUNT_4_BIT) {
         VkImageResolve resolved = *region;
         resolved.srcSubresource.layerCount = resolved.dstSubresource.layerCount = layers;
         VkResult result = loonggpu_cmd_resolve_color(buffer, src, dst, src->vk.format,
                                                     dst->vk.format, &resolved);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&buffer->vk, result);
            return;
         }
         continue;
      }

      if (!loonggpu_cmd_buffer_reserve(buffer, 0, layers))
         return;

      for (unsigned layer = 0; layer < layers; layer++) {
         transfer = &buffer->transfers[buffer->transfer_count++];
         *transfer = (struct loonggpu_transfer){
            .kind = LOONGGPU_TRANSFER_IMAGE_COPY,
            .src_image = src, .image = dst,
            .src_level = src_level, .dst_level = dst_level,
            .src_layer = region->srcSubresource.baseArrayLayer + layer,
            .dst_layer = region->dstSubresource.baseArrayLayer + layer,
            .image_x = region->dstOffset.x, .image_y = region->dstOffset.y,
            .src_offset = region->srcOffset.x, .dst_offset = region->srcOffset.y,
            .width = region->extent.width, .height = region->extent.height,
            .texel_bytes = texel_bytes,
         };
      }
   }
}

/*
 * vkCmdResolveImage2: Vulkan 1.3 spelling of vkCmdResolveImage.  The region
 * payload differs only in the struct type, so translate it and reuse the 1.0
 * implementation instead of maintaining a second copy of the rules.
 */
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdResolveImage2(VkCommandBuffer commandBuffer,
                          const VkResolveImageInfo2 *pResolveImageInfo)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, commandBuffer);

   if (!buffer || !pResolveImageInfo)
      return;
   if (!pResolveImageInfo->regionCount)
      return;

   const uint32_t count = pResolveImageInfo->regionCount;
   VkImageResolve *regions = malloc((size_t)count * sizeof(*regions));
   if (!regions) {
      vk_command_buffer_set_error(&buffer->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   for (uint32_t i = 0; i < count; i++) {
      const VkImageResolve2 *region = &pResolveImageInfo->pRegions[i];
      regions[i] = (VkImageResolve){
         .srcSubresource = region->srcSubresource,
         .srcOffset = region->srcOffset,
         .dstSubresource = region->dstSubresource,
         .dstOffset = region->dstOffset,
         .extent = region->extent,
      };
   }

   loonggpu_CmdResolveImage(commandBuffer, pResolveImageInfo->srcImage,
                            pResolveImageInfo->srcImageLayout,
                            pResolveImageInfo->dstImage,
                            pResolveImageInfo->dstImageLayout, count, regions);
   free(regions);
}
/*
 * vkCmdClearAttachments: a rect clear of one attachment of the current
 * rendering scope.  It reuses the same host fill the LOAD_OP_CLEAR path uses
 * (loonggpu_cmd_record_clear / loonggpu_cmd_record_depth_stencil_clear) with the
 * caller's origin and extent, which is why those two take a rect.
 *
 * Clears execute at their recorded transfer boundary. A secondary that
 * continues rendering resolves its attachment indices in the primary.
 */
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdClearAttachments(VkCommandBuffer commandBuffer,
                             uint32_t attachmentCount,
                             const VkClearAttachment *pAttachments,
                             uint32_t rectCount, const VkClearRect *pRects)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, commandBuffer);

   if (!buffer)
      return;

   if (!pAttachments || !attachmentCount || !pRects || !rectCount ||
       !buffer->rendering_active) {
      /* The command only exists inside a render pass / rendering scope: with no
       * scope there is no attachment to clear. */
      buffer->draw_conflict = true;
      return;
   }

   if (buffer->inherits_rendering) {
      for (uint32_t a = 0; a < attachmentCount; a++) {
         for (uint32_t r = 0; r < rectCount; r++) {
            struct loonggpu_recorded_command *command =
               loonggpu_cmd_append_query(buffer, LOONGGPU_RECORDED_CLEAR_ATTACHMENTS);
            if (!command)
               return;
            command->clear.attachment = pAttachments[a];
            command->clear.rect = pRects[r];
         }
      }
      return;
   }

   /* A single API clear can emit both transfer records and MSAA draws.
    * Keep these together when a secondary inherits the primary predicate. */
   const bool conditional = buffer->vk.base.device->enabled_features.conditionalRendering;
   if (conditional && !loonggpu_cmd_append_query(buffer, LOONGGPU_RECORDED_BEGIN_CLEAR))
      return;

   for (uint32_t a = 0; a < attachmentCount; a++) {
      const VkClearAttachment *clear = &pAttachments[a];
      VkImageAspectFlags aspects = clear->aspectMask;
      struct loonggpu_image_view *view;
      const bool color = aspects & VK_IMAGE_ASPECT_COLOR_BIT;

      if (color) {
         uint32_t index = clear->colorAttachment;
         if (index >= buffer->color_attachment_count) {
            buffer->draw_conflict = true;
            continue;
         }
         view = buffer->color_attachments[index];
      } else if (aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
         aspects &= buffer->depth_stencil_aspects;
         if (!aspects)
            continue;
         view = buffer->depth_attachment;
      } else {
         buffer->draw_conflict = true;
         continue;
      }

      /* VK_ATTACHMENT_UNUSED has no view in the active subpass. */
      if (!view)
         continue;

      struct loonggpu_image *image = view->image;
      if (color && !loonggpu_transfer_image_host(image)) {
         buffer->draw_conflict = true;
         continue;
      }

      for (uint32_t r = 0; r < rectCount; r++) {
         const VkClearRect *rect = &pRects[r];
         int64_t x0 = rect->rect.offset.x;
         int64_t y0 = rect->rect.offset.y;
         int64_t x1 = x0 + (int64_t)rect->rect.extent.width;
         int64_t y1 = y0 + (int64_t)rect->rect.extent.height;

         if ((!buffer->render_view_mask &&
              (!rect->layerCount || rect->baseArrayLayer >= buffer->render_layer_count ||
               rect->layerCount > buffer->render_layer_count - rect->baseArrayLayer)) ||
             x1 <= x0 || y1 <= y0) {
            buffer->draw_conflict = true;
            continue;
         }

         /* The rect may extend past the attachment; clip it, as the
          * specification says the clear covers only the visible part. */
         if (x0 < 0)
            x0 = 0;
         if (y0 < 0)
            y0 = 0;
         if (x1 > (int64_t)view->vk.extent.width)
            x1 = view->vk.extent.width;
         if (y1 > (int64_t)view->vk.extent.height)
            y1 = view->vk.extent.height;
         if (x1 <= x0 || y1 <= y0)
            continue;

         u_foreach_bit(view_index, buffer->render_view_mask ? buffer->render_view_mask : 1) {
            const uint32_t first = buffer->render_view_mask ? view_index : rect->baseArrayLayer;
            const uint32_t count = buffer->render_view_mask ? 1 : rect->layerCount;
            /* The depth unit takes the depth/stencil shapes the 2D ring
             * cannot fill; colour and the fallback keep the host clear. */
            const bool on_gpu = !color && loonggpu_cmd_try_depth_stencil_clear_gpu(
               buffer, image, view->vk.base_mip_level, view->vk.base_array_layer + first,
               count, x0, y0, x1 - x0, y1 - y0, aspects, clear->clearValue.depthStencil, true);
            if (!color)
               loonggpu_depth_clear_trace(aspects, view->vk.base_mip_level,
                                          x1 - x0, y1 - y0, on_gpu);
            if (on_gpu)
               continue;
            bool ok = color ?
               loonggpu_cmd_record_clear(buffer, view, first, count, x0, y0,
                  x1 - x0, y1 - y0, &clear->clearValue.color) :
               loonggpu_cmd_record_depth_stencil_clear(buffer, image, view->vk.base_mip_level,
                  view->vk.base_array_layer + first, count, x0, y0, x1 - x0, y1 - y0, aspects,
                  clear->clearValue.depthStencil);
            if (!ok)
               buffer->draw_conflict = true;
         }
      }
   }
   if (conditional)
      loonggpu_cmd_append_query(buffer, LOONGGPU_RECORDED_END_CLEAR);
}

/*
 * Execute a contiguous recorded transfer interval at its command-stream
 * position. The queue worker has completed the preceding GPU producers.
 */
/* A scanout-sized clear is 9 MiB of VRAM writes per attachment per frame;
 * one memcpy per texel (the first shape of this loop) measured 1-3 fps with
 * vkcube on a 1920x1200 display.  Fill with the widest aligned store the
 * pattern allows and keep the generic byte path only for odd texel sizes. */
/* Depth surfaces live in the 4x4 Morton (tile-2) layout: even a tiling-0
 * allocation is addressed that way by the depth unit, so a CPU clear must write
 * tiled offsets or the unit later reads padding where it expects texels.  A
 * whole-level clear is layout-agnostic (every byte of the level gets the same
 * value), which is the vkcube path; a sub-rectangle has to map each texel. */
static void
loonggpu_fill_depth_tile2(uint8_t *host, const struct loonggpu_transfer *transfer)
{
   const struct loonggpu_image *image = transfer->image;
   const struct loonggpu_depth_copy_layout layout =
      loonggpu_depth_copy_layout(image->vk.format, transfer->aspect);
   const uint8_t *value = (const uint8_t *)transfer->fill_words + layout.image_offset;
   const unsigned samples = image->vk.samples == VK_SAMPLE_COUNT_4_BIT ? 4 : 1;

   /* A rectangle aligned to the Morton tiles covers contiguous runs of
    * packed Z24S8 words. Write depth bytes in address order and leave
    * stencil untouched, including on write-combined mappings. */
   const uint64_t x0 = transfer->image_x, y0 = transfer->image_y;
   if (samples == 1 && loonggpu_depth_layout_tiled(image) &&
       layout.storage_bytes == 4 && layout.image_offset == 1 && layout.copy_bytes == 3 &&
       !((x0 | y0 | transfer->width | transfer->height) & 3)) {
      const uint8_t low = value[0];
      uint16_t high;
      memcpy(&high, value + 1, sizeof(high));
      const unsigned height = transfer->height;
      const unsigned level = transfer->dst_level;
      const uint64_t row_bytes = (uint64_t)transfer->width * 16;
      for (uint32_t y = 0; y < height; y += 4) {
         uint8_t *texel = host + loonggpu_depth_texel_offset(image, level, x0, y0 + y, 4);
         const uint8_t *end = texel + row_bytes;
         for (; texel != end; texel += 8) {
            texel[1] = low;
            memcpy(texel + 2, &high, sizeof(high));
            texel[5] = low;
            memcpy(texel + 6, &high, sizeof(high));
         }
      }
      return;
   }

   for (uint32_t y = 0; y < transfer->height; y++) {
      for (uint32_t x = 0; x < transfer->width; x++) {
         const uint64_t offset = loonggpu_depth_texel_offset(
            image, transfer->dst_level, transfer->image_x + x, transfer->image_y + y,
            layout.storage_bytes);
         for (unsigned sample = 0; sample < samples; sample++)
            memcpy(host + offset + sample * layout.storage_bytes + layout.image_offset,
                   value, layout.copy_bytes);
      }
   }
}

static void
loonggpu_fill_clear_rect(uint8_t *host, uint64_t pitch, uint32_t x,
			  uint32_t y, uint32_t width, uint32_t height,
			  uint32_t texel_bytes, const uint32_t *words)
{
   const bool full_row = x == 0 && (uint64_t)width * texel_bytes >= pitch;
   const uint64_t row_texels = full_row ? pitch / texel_bytes : width;

   for (uint32_t ry = 0; ry < height; ry++) {
      uint8_t *row = host + (uint64_t)(y + ry) * pitch + (uint64_t)x * texel_bytes;

      switch (texel_bytes) {
      case 1:
         memset(row, words[0] & 0xff, row_texels);
         break;
      case 2: {
         uint16_t *p = (uint16_t *)row;
         const uint16_t value = words[0];
         const uint64_t pattern = UINT64_C(0x0001000100010001) * value;
         uint64_t i = 0;
         if (((uintptr_t)row & 7) == 0) {
            for (; i + 4 <= row_texels; i += 4)
               memcpy(p + i, &pattern, sizeof(pattern));
         }
         for (; i < row_texels; i++)
            p[i] = value;
         break;
      }
      case 4:
         if (((uintptr_t)row & 7) == 0 && row_texels >= 2) {
            uint64_t *p = (uint64_t *)row;
            uint64_t pair = ((uint64_t)words[0] << 32) | words[0];
            uint64_t n = row_texels / 2;
            for (uint64_t i = 0; i < n; i++)
               p[i] = pair;
            if (row_texels & 1)
               ((uint32_t *)row)[row_texels - 1] = words[0];
         } else {
            uint32_t *p = (uint32_t *)row;
            for (uint64_t i = 0; i < row_texels; i++)
               p[i] = words[0];
         }
         break;
      case 8: {
         uint64_t *p = (uint64_t *)row;
         uint64_t word = ((uint64_t)words[1] << 32) | words[0];
         for (uint64_t i = 0; i < row_texels; i++)
            p[i] = word;
         break;
      }
      case 16: {
         uint32_t *p = (uint32_t *)row;
         for (uint64_t i = 0; i < row_texels; i++)
            memcpy(p + i * 4, words, 16);
         break;
      }
      default:
         for (uint64_t i = 0; i < row_texels; i++)
            memcpy(row + i * texel_bytes, words, texel_bytes);
         break;
      }
   }
}

/* Image pointers address the three depth bytes, past any stencil byte. */
static void
loonggpu_copy_d16_buffer_texel(uint8_t *dst, const uint8_t *src,
                              bool buffer_to_image)
{
   if (buffer_to_image) {
      uint16_t value;
      memcpy(&value, src, sizeof(value));
      const uint32_t depth = util_pack_z(PIPE_FORMAT_X8Z24_UNORM,
                                         ushort_to_float(value));
      memcpy(dst, (const uint8_t *)&depth + 1, 3);
   } else {
      uint32_t packed = 0;
      float depth;
      memcpy((uint8_t *)&packed + 1, src, 3);
      util_format_unpack_z_float(PIPE_FORMAT_X8Z24_UNORM, &depth, &packed, 1);
      const uint16_t value = float_to_ushort(depth);
      memcpy(dst, &value, sizeof(value));
   }
}

static void
loonggpu_copy_depth_rect(uint8_t *dst, const struct loonggpu_image *dst_image,
                         uint64_t dst_x, uint64_t dst_y,
                         const uint8_t *src, const struct loonggpu_image *src_image,
                         uint64_t src_x, uint64_t src_y,
                         const struct loonggpu_transfer *transfer)
{
   const VkFormat format = transfer->image->vk.format;
   const struct loonggpu_depth_copy_layout layout =
      loonggpu_depth_copy_layout(format, transfer->aspect);
   const bool convert_d16 = layout.buffer_bytes == 2 && (!dst_image || !src_image);
   const unsigned src_level = dst_image ? transfer->src_level : transfer->dst_level;
   const unsigned samples = transfer->image->vk.samples == VK_SAMPLE_COUNT_4_BIT ? 4 : 1;

   for (uint32_t y = 0; y < transfer->height; y++) {
      for (uint32_t x = 0; x < transfer->width; x++) {
         const uint64_t buffer_offset = y * transfer->buffer_stride +
                                        (uint64_t)x * layout.buffer_bytes;
         const uint64_t dst_offset = dst_image ?
            loonggpu_depth_texel_offset(dst_image, transfer->dst_level,
                                        dst_x + x, dst_y + y, layout.storage_bytes) +
            layout.image_offset :
            buffer_offset;
         const uint64_t src_offset = src_image ?
            loonggpu_depth_texel_offset(src_image, src_level,
                                        src_x + x, src_y + y, layout.storage_bytes) +
            layout.image_offset :
            buffer_offset;
         if (convert_d16) {
            loonggpu_copy_d16_buffer_texel(dst + dst_offset, src + src_offset,
                                           dst_image != NULL);
            continue;
         }

         for (unsigned sample = 0; sample < samples; sample++) {
            const unsigned sample_offset = sample * layout.storage_bytes;
            memcpy(dst + dst_offset + sample_offset, src + src_offset + sample_offset,
                   layout.copy_bytes);
         }
         if (!dst_image && layout.buffer_bytes > layout.copy_bytes)
            dst[dst_offset + layout.copy_bytes] = 0;
      }
   }
}

/* Gather rows into Morton tiles in cached stack memory. Store each tile
 * contiguously so device-local mappings can combine the writes. */
static void
loonggpu_upload_tile2_rgba8(uint8_t *image, const uint8_t *buffer,
                           const struct loonggpu_transfer *transfer)
{
   const uint64_t stride = transfer->buffer_stride;
   const struct loonggpu_image_level *level =
      &transfer->image->levels[transfer->dst_level];
   uint8_t *dst = image + level->offset +
      loonggpu_tile2_offset(level->row_pitch, transfer->image_x, transfer->image_y, 4);
   for (uint32_t y = 0; y < transfer->height; y += 4) {
      const uint8_t *src = buffer + y * stride;
      for (uint32_t x = 0; x < transfer->width; x += 4, src += 16) {
         uint64_t tile[8];
         memcpy(&tile[0], src, 8);
         memcpy(&tile[1], src + stride, 8);
         memcpy(&tile[2], src + 8, 8);
         memcpy(&tile[3], src + stride + 8, 8);
         memcpy(&tile[4], src + 2 * stride, 8);
         memcpy(&tile[5], src + 3 * stride, 8);
         memcpy(&tile[6], src + 2 * stride + 8, 8);
         memcpy(&tile[7], src + 3 * stride + 8, 8);
         memcpy(dst + 16 * x, tile, sizeof(tile));
      }
      dst += 4 * level->row_pitch;
   }
}

static bool loonggpu_execute_transfer_bytes(struct loonggpu_cmd_buffer *buffer,
                                                   uint32_t first, uint32_t end)
{
	if (buffer->transfer_conflict)
		return false;

	for (uint32_t i = first; i < end; i++) {
		const struct loonggpu_transfer *transfer = &buffer->transfers[i];

		/*
		 * LOONGGPU_DUMP_TRANSFERS: what each recorded copy is about to do
		 * and where it is about to do it.  "The copy ran" and "the bytes
		 * arrived" are different claims and this is the only place that
		 * can separate them.
		 */
		if (getenv("LOONGGPU_DUMP_TRANSFERS"))
			fprintf(stderr,
				"loonggpu: transfer %u kind %d w %u h %u texel %u stride %llu buf_off %llu image_host %p buf_host %p\n",
				i, (int)transfer->kind,
				(unsigned)transfer->width,
				(unsigned)transfer->height,
				(unsigned)transfer->texel_bytes,
				(unsigned long long)transfer->buffer_stride,
				(unsigned long long)transfer->buffer_offset,
				(void *)loonggpu_transfer_image_host(transfer->image),
				(void *)loonggpu_transfer_buffer_host(
					transfer->buffer, transfer->buffer_offset,
					transfer->byte_count, NULL));

		switch (transfer->kind) {
		case LOONGGPU_TRANSFER_BUFFER_COPY: {
			void *src = loonggpu_transfer_buffer_host(
				transfer->src_buffer, transfer->src_offset,
				transfer->byte_count, NULL);
			void *dst = loonggpu_transfer_buffer_host(
				transfer->dst_buffer, transfer->dst_offset,
				transfer->byte_count, NULL);

			if (!src || !dst)
				return false;
			memcpy(dst, src, transfer->byte_count);
			break;
		}
		case LOONGGPU_TRANSFER_FILL_BUFFER: {
			void *dst = loonggpu_transfer_buffer_host(
				transfer->dst_buffer, transfer->dst_offset,
				transfer->byte_count, NULL);
			uint64_t words = transfer->byte_count / 4;

			if (!dst)
				return false;
			for (uint64_t w = 0; w < words; w++)
				((uint32_t *)dst)[w] = transfer->fill_value;
			break;
		}
		case LOONGGPU_TRANSFER_BUFFER_TO_IMAGE:
		case LOONGGPU_TRANSFER_IMAGE_TO_BUFFER: {
			uint8_t *buffer_host = loonggpu_transfer_buffer_host(
				transfer->buffer, transfer->buffer_offset,
				transfer->byte_count, NULL);
			uint8_t *image_host = loonggpu_transfer_image_host(
				transfer->image);
			uint64_t row_bytes =
				(uint64_t)transfer->width * transfer->texel_bytes;

			if (!buffer_host || !image_host)
				return false;
			const struct loonggpu_image *image = transfer->image;
			if (image->compressed_offset) {
				const bool to_image = transfer->kind == LOONGGPU_TRANSFER_BUFFER_TO_IMAGE;
				const unsigned level = transfer->dst_level, slice = transfer->dst_layer;
				const uint64_t pitch = image->compressed_levels[level].row_pitch;
				uint8_t *raw = compressed_slice(image, image_host, level, slice);
				if (loonggpu_raw_blocks_tiled(image)) {
					const unsigned bytes = transfer->texel_bytes;
					for (unsigned y = 0; y < transfer->height; y++) {
						for (unsigned x = 0; x < transfer->width; x++) {
							const unsigned bx = transfer->image_x + x, by = transfer->image_y + y;
							uint8_t *block = raw + loonggpu_raw_block_offset(image, level, bx, by, bytes);
							uint8_t *texel = buffer_host + y * transfer->buffer_stride + x * bytes;
							if (to_image) {
								memcpy(block, texel, bytes);
								update_decoded_block(image, image_host, level, slice, bx, by, texel);
							} else {
								memcpy(texel, block, bytes);
							}
						}
					}
					break;
				}
				for (unsigned y = 0; y < transfer->height; y++) {
					uint8_t *blocks = raw + (transfer->image_y + y) * pitch +
						transfer->image_x * transfer->texel_bytes;
					uint8_t *buffer_row = buffer_host + y * transfer->buffer_stride;
					if (to_image) {
						memcpy(blocks, buffer_row, row_bytes);
						for (unsigned x = 0; x < transfer->width; x++)
							update_decoded_block(image, image_host, level, slice,
								transfer->image_x + x, transfer->image_y + y,
								blocks + x * transfer->texel_bytes);
					} else {
						memcpy(buffer_row, blocks, row_bytes);
					}
				}
				break;
			}
			image_host += loonggpu_image_slice_offset(
				transfer->image, transfer->dst_level, transfer->dst_layer);

			if (transfer->image->tile2) {
				if (transfer->kind == LOONGGPU_TRANSFER_BUFFER_TO_IMAGE)
					loonggpu_copy_depth_rect(image_host, transfer->image,
						transfer->image_x, transfer->image_y,
						buffer_host, NULL, 0, 0, transfer);
				else
					loonggpu_copy_depth_rect(buffer_host, NULL, 0, 0,
						image_host, transfer->image, transfer->image_x,
						transfer->image_y, transfer);
				break;
			}

			if (loonggpu_image_color_is_expanded(image)) {
				const VkFormat format = transfer->image->vk.format;
				const unsigned backing_bytes = vk_format_get_blocksize(
					loonggpu_format_expanded_color(format));
				const bool to_image = transfer->kind == LOONGGPU_TRANSFER_BUFFER_TO_IMAGE;
				for (uint32_t y = 0; y < transfer->height; ++y) {
					for (uint32_t x = 0; x < transfer->width; ++x) {
						uint8_t *image_texel = image_host + loonggpu_color_texel_offset(
							transfer->image, transfer->dst_level,
							transfer->image_x + x, transfer->image_y + y, backing_bytes);
						uint8_t *buffer_texel = buffer_host + y * transfer->buffer_stride +
							x * transfer->texel_bytes;
						if (to_image)
							loonggpu_expand_color_texel(format, buffer_texel, image_texel);
						else
							loonggpu_pack_color_texel(format, image_texel, buffer_texel);
					}
				}
				break;
			}

         if (transfer->kind == LOONGGPU_TRANSFER_BUFFER_TO_IMAGE &&
             transfer->texel_bytes == 4 && loonggpu_color_layout_tiled(image) &&
             !((transfer->image_x | transfer->image_y | transfer->width |
                transfer->height) & 3)) {
            loonggpu_upload_tile2_rgba8(image_host, buffer_host, transfer);
            break;
         }

			if (transfer->image->layer_stride) {
				for (uint32_t y = 0; y < transfer->height; y++) {
					for (uint32_t x = 0; x < transfer->width; x++) {
						uint64_t image_offset = loonggpu_color_texel_offset(
							transfer->image, transfer->dst_level,
							transfer->image_x + x, transfer->image_y + y,
							transfer->texel_bytes);
						uint64_t buffer_offset = y * transfer->buffer_stride +
							(uint64_t)x * transfer->texel_bytes;
						if (transfer->kind == LOONGGPU_TRANSFER_BUFFER_TO_IMAGE)
							memcpy(image_host + image_offset,
							       buffer_host + buffer_offset, transfer->texel_bytes);
						else
							memcpy(buffer_host + buffer_offset,
							       image_host + image_offset, transfer->texel_bytes);
					}
				}
				break;
			}

			for (uint32_t y = 0; y < transfer->height; y++) {
				uint8_t *image_row = image_host +
					(uint64_t)(transfer->image_y + y) *
						transfer->image->row_pitch +
					(uint64_t)transfer->image_x *
						transfer->texel_bytes;
				uint8_t *buffer_row = buffer_host +
					(uint64_t)y * transfer->buffer_stride;

				if (transfer->kind ==
				    LOONGGPU_TRANSFER_BUFFER_TO_IMAGE)
					memcpy(image_row, buffer_row, row_bytes);
				else
					memcpy(buffer_row, image_row, row_bytes);
			}
			break;
		}
      case LOONGGPU_TRANSFER_RESOLVE_DEPTH_STENCIL: {
         const struct loonggpu_image *src = transfer->src_image;
         const struct loonggpu_image *dst = transfer->image;
         const struct loonggpu_depth_copy_layout src_layout =
            loonggpu_depth_copy_layout(src->vk.format, transfer->aspect);
         const struct loonggpu_depth_copy_layout dst_layout =
            loonggpu_depth_copy_layout(dst->vk.format, transfer->aspect);
         const uint8_t *src_host = loonggpu_transfer_image_host(src);
         uint8_t *dst_host = loonggpu_transfer_image_host(dst);
         if (!src_host || !dst_host || !src_layout.copy_bytes ||
             src_layout.copy_bytes != dst_layout.copy_bytes)
            return false;
         src_host += loonggpu_image_slice_offset(src, transfer->src_level, transfer->src_layer);
         dst_host += loonggpu_image_slice_offset(dst, transfer->dst_level, transfer->dst_layer);

         for (uint32_t y = 0; y < transfer->height; y++) {
            for (uint32_t x = 0; x < transfer->width; x++) {
               const uint64_t src_offset = loonggpu_depth_texel_offset(
                  src, transfer->src_level, transfer->image_x + x, transfer->image_y + y,
                  src_layout.storage_bytes);
               const uint64_t dst_offset = loonggpu_depth_texel_offset(
                  dst, transfer->dst_level, transfer->image_x + x, transfer->image_y + y,
                  dst_layout.storage_bytes);
               loonggpu_resolve_depth_stencil_texel(dst_host + dst_offset + dst_layout.image_offset,
                                                    src_host + src_offset + src_layout.image_offset,
                                                    src_layout, transfer->resolve_mode, src->vk.samples);
            }
         }
         break;
      }
      case LOONGGPU_TRANSFER_IMAGE_BLIT: {
         const struct loonggpu_image *src = transfer->src_image;
         const struct loonggpu_image *dst = transfer->image;
         const uint8_t *src_host = loonggpu_transfer_image_host(src);
         uint8_t *dst_host = loonggpu_transfer_image_host(dst);
         uint32_t dst_bytes;
         if (!src_host || !dst_host || !transfer->texel_bytes ||
             !(dst->tile2 ? loonggpu_format_block_size(dst->vk.format, &dst_bytes) :
                            loonggpu_transfer_texel_bytes(dst, &dst_bytes)))
            return false;
         src_host += loonggpu_image_slice_offset(src, transfer->src_level, transfer->src_layer);
         dst_host += loonggpu_image_slice_offset(dst, transfer->dst_level, transfer->dst_layer);
         enum pipe_format src_format = loonggpu_color_backing_format(src);
         enum pipe_format dst_format = vk_format_to_pipe_format(dst->vk.format);
         const struct loonggpu_depth_copy_layout depth =
            loonggpu_depth_copy_layout(src->vk.format, transfer->aspect);
         const VkExtent3D src_extent = vk_image_mip_level_extent(&src->vk, transfer->src_level);
         for (uint32_t y = 0; y < transfer->height; y++) {
            double sy = transfer->dst_offset +
               (y + 0.5) * transfer->src_height / transfer->height;
            for (uint32_t x = 0; x < transfer->width; x++) {
               double sx = transfer->src_offset +
                  (x + 0.5) * transfer->src_width / transfer->width;
               if (depth.copy_bytes) {
                  const uint64_t ix = CLAMP((int64_t)floor(sx), 0, (int64_t)src_extent.width - 1);
                  const uint64_t iy = CLAMP((int64_t)floor(sy), 0, (int64_t)src_extent.height - 1);
                  const uint64_t src_offset = loonggpu_depth_texel_offset(
                     src, transfer->src_level, ix, iy, depth.storage_bytes);
                  const uint64_t dst_offset = loonggpu_depth_texel_offset(
                     dst, transfer->dst_level, transfer->image_x + x, transfer->image_y + y,
                     depth.storage_bytes);
                  memcpy(dst_host + dst_offset + depth.image_offset,
                         src_host + src_offset + depth.image_offset,
                         depth.copy_bytes);
                  continue;
               }
               const uint64_t offset = loonggpu_color_texel_offset(
                  dst, transfer->dst_level, transfer->image_x + x,
                  transfer->image_y + y, dst_bytes);
               blit_color_texel(src, src_host, src_format, dst_format,
                                transfer->src_level, transfer->texel_bytes, dst,
                                dst_host + offset, sx, sy, transfer->src_z,
                                transfer->filter_linear);
            }
         }
         break;
      }
		case LOONGGPU_TRANSFER_UPDATE_BUFFER: {
			void *dst = loonggpu_transfer_buffer_host(
				transfer->dst_buffer, transfer->dst_offset,
				transfer->byte_count, NULL);

			if (!dst || !transfer->update_data)
				return false;
			memcpy(dst, transfer->update_data, transfer->byte_count);
			break;
		}
		case LOONGGPU_TRANSFER_IMAGE_COPY: {
			uint8_t *src_host = loonggpu_transfer_image_host(
				transfer->src_image);
			uint8_t *dst_host = loonggpu_transfer_image_host(
				transfer->image);
			uint64_t row_bytes =
				(uint64_t)transfer->width * transfer->texel_bytes;

			if (!src_host || !dst_host)
				return false;
			const struct loonggpu_image *src = transfer->src_image;
			const struct loonggpu_image *dst = transfer->image;
			if (src->compressed_offset || dst->compressed_offset) {
				const unsigned src_level = transfer->src_level, src_slice = transfer->src_layer;
				const unsigned dst_level = transfer->dst_level, dst_slice = transfer->dst_layer;
				const unsigned bytes = transfer->texel_bytes;
				const uint8_t *src_base = src->compressed_offset ?
					compressed_slice(src, src_host, src_level, src_slice) :
					src_host + loonggpu_image_slice_offset(src, src_level, src_slice);
				uint8_t *dst_base = dst->compressed_offset ?
					compressed_slice(dst, dst_host, dst_level, dst_slice) :
					dst_host + loonggpu_image_slice_offset(dst, dst_level, dst_slice);
				for (unsigned y = 0; y < transfer->height; y++) {
					for (unsigned x = 0; x < transfer->width; x++) {
						const unsigned sx = transfer->src_offset + x, sy = transfer->dst_offset + y;
						const unsigned dx = transfer->image_x + x, dy = transfer->image_y + y;
						const uint64_t src_offset = src->compressed_offset ?
							loonggpu_raw_block_offset(src, src_level, sx, sy, bytes) :
							loonggpu_color_texel_offset(src, src_level, sx, sy, bytes);
						const uint64_t dst_offset = dst->compressed_offset ?
							loonggpu_raw_block_offset(dst, dst_level, dx, dy, bytes) :
							loonggpu_color_texel_offset(dst, dst_level, dx, dy, bytes);
						memcpy(dst_base + dst_offset, src_base + src_offset, bytes);
						if (dst->compressed_offset)
							update_decoded_block(dst, dst_host, dst_level, dst_slice, dx, dy,
								dst_base + dst_offset);
					}
				}
				break;
			}
			src_host += loonggpu_image_slice_offset(
				transfer->src_image, transfer->src_level, transfer->src_layer);
			dst_host += loonggpu_image_slice_offset(
				transfer->image, transfer->dst_level, transfer->dst_layer);

			const VkFormat src_format = transfer->src_image->vk.format;
			const VkFormat dst_format = transfer->image->vk.format;
			const VkFormat src_expanded = loonggpu_image_color_is_expanded(transfer->src_image) ?
				loonggpu_format_expanded_color(src_format) : VK_FORMAT_UNDEFINED;
			const VkFormat dst_expanded = loonggpu_image_color_is_expanded(transfer->image) ?
				loonggpu_format_expanded_color(dst_format) : VK_FORMAT_UNDEFINED;
			if ((src_format != dst_format || src_expanded != dst_expanded) &&
			    (src_expanded || dst_expanded)) {
				const unsigned packed_bytes = vk_format_get_blocksize(src_format);
				const unsigned src_bytes = vk_format_get_blocksize(
					src_expanded ? src_expanded : src_format);
				const unsigned dst_bytes = vk_format_get_blocksize(
					dst_expanded ? dst_expanded : dst_format);
				const unsigned samples = transfer->image->vk.samples;
				for (uint32_t y = 0; y < transfer->height; ++y) {
					for (uint32_t x = 0; x < transfer->width; ++x) {
						const uint8_t *src_texel = src_host + loonggpu_copy_sample_group_offset(
							transfer->src_image, transfer->src_level,
							transfer->src_offset + x, transfer->dst_offset + y, src_bytes);
						uint8_t *dst_texel = dst_host + loonggpu_copy_sample_group_offset(
							transfer->image, transfer->dst_level,
							transfer->image_x + x, transfer->image_y + y, dst_bytes);
						for (unsigned sample = 0; sample < samples; sample++) {
							uint8_t packed[8];
							const uint8_t *bits = src_texel;
							if (src_expanded) {
								assert(packed_bytes <= sizeof(packed));
								loonggpu_pack_color_texel(src_format, src_texel, packed);
								bits = packed;
							}
							if (dst_expanded)
								loonggpu_expand_color_texel(dst_format, bits, dst_texel);
							else
								memcpy(dst_texel, bits, packed_bytes);
							src_texel += src_bytes;
							dst_texel += dst_bytes;
						}
					}
				}
				break;
			}

			if (transfer->src_image->vk.samples == VK_SAMPLE_COUNT_4_BIT &&
			    !transfer->image->tile2) {
				const struct loonggpu_image_level *src_level =
					&transfer->src_image->levels[transfer->src_level];
				const struct loonggpu_image_level *dst_level =
					&transfer->image->levels[transfer->dst_level];
				const unsigned bytes = transfer->texel_bytes;
				src_host += src_level->offset;
				dst_host += dst_level->offset;
				if (!transfer->src_offset && !transfer->dst_offset &&
				    !transfer->image_x && !transfer->image_y &&
				    transfer->width * bytes == src_level->row_pitch &&
				    src_level->row_pitch == dst_level->row_pitch &&
				    transfer->height % 4 == 0) {
					memcpy(dst_host, src_host, 4 * src_level->row_pitch * transfer->height);
					break;
				}
				/* All four samples are contiguous per texel in Morton order.
				 * Copy the group verbatim, including floating-point bit patterns. */
				for (uint32_t y = 0; y < transfer->height; y++) {
					for (uint32_t x = 0; x < transfer->width; x++) {
						const uint64_t src_offset =
							4 * loonggpu_tile2_offset(src_level->row_pitch,
								transfer->src_offset + x, transfer->dst_offset + y, bytes);
						const uint64_t dst_offset =
							4 * loonggpu_tile2_offset(dst_level->row_pitch,
								transfer->image_x + x, transfer->image_y + y, bytes);
						memcpy(dst_host + dst_offset, src_host + src_offset, 4 * bytes);
					}
				}
				break;
			}

			if (transfer->image->tile2) {
				loonggpu_copy_depth_rect(dst_host, transfer->image,
					transfer->image_x, transfer->image_y,
					src_host, transfer->src_image, transfer->src_offset,
					transfer->dst_offset, transfer);
				break;
			}


			if (transfer->image->layer_stride || transfer->src_image->layer_stride) {
				for (uint32_t y = 0; y < transfer->height; y++) {
					for (uint32_t x = 0; x < transfer->width; x++) {
						const uint64_t src_offset = loonggpu_color_texel_offset(
							transfer->src_image, transfer->src_level,
							transfer->src_offset + x, transfer->dst_offset + y,
							transfer->texel_bytes);
						const uint64_t dst_offset = loonggpu_color_texel_offset(
							transfer->image, transfer->dst_level,
							transfer->image_x + x, transfer->image_y + y,
							transfer->texel_bytes);
						memcpy(dst_host + dst_offset, src_host + src_offset,
						       transfer->texel_bytes);
					}
				}
				break;
			}

			for (uint32_t y = 0; y < transfer->height; y++) {
				uint8_t *src_row = src_host +
					(uint64_t)(transfer->dst_offset + y) *
						transfer->src_image->row_pitch +
					(uint64_t)transfer->src_offset *
						transfer->texel_bytes;
				uint8_t *dst_row = dst_host +
					(uint64_t)(transfer->image_y + y) *
						transfer->image->row_pitch +
					(uint64_t)transfer->image_x *
						transfer->texel_bytes;

				memcpy(dst_row, src_row, row_bytes);
			}
			break;
		}
	case LOONGGPU_TRANSFER_CLEAR_BLOCK_VIEW: {
		const struct loonggpu_image *image = transfer->image;
		uint8_t *base = loonggpu_transfer_image_host(image);
		if (!base)
			return false;

		const unsigned level = transfer->dst_level, slice = transfer->dst_layer;
		const unsigned bytes = transfer->texel_bytes;
		uint8_t *raw = compressed_slice(image, base, level, slice);
		const uint8_t *value = (const uint8_t *)transfer->fill_words;
		for (unsigned y = transfer->image_y; y < transfer->image_y + transfer->height; y++) {
			for (unsigned x = transfer->image_x; x < transfer->image_x + transfer->width; x++) {
				memcpy(raw + loonggpu_raw_block_offset(image, level, x, y, bytes), value, bytes);
				update_decoded_block(image, base, level, slice, x, y, value);
			}
		}
		break;
	}
	case LOONGGPU_TRANSFER_CLEAR_COLOR_IMAGE:
	case LOONGGPU_TRANSFER_CLEAR_DEPTH_IMAGE: {
		uint8_t *image_host = loonggpu_transfer_image_host(
			transfer->image);

		if (!image_host)
				return false;
		image_host += loonggpu_image_slice_offset(
			transfer->image, transfer->dst_level, transfer->dst_layer);

			/*
			 * Honour the recorded origin: a clear that always started at
			 * (0, 0) could only ever describe a whole-image clear, and the
			 * rect-carrying forms (attachment clears) need the sub-range.
			 */
			if (transfer->kind == LOONGGPU_TRANSFER_CLEAR_DEPTH_IMAGE) {
				const struct loonggpu_image *image = transfer->image;
				const struct loonggpu_image_level *level = &image->levels[transfer->dst_level];
				const VkExtent3D extent = vk_image_mip_level_extent(&image->vk, transfer->dst_level);

				if (!transfer->image_x && !transfer->image_y &&
				    transfer->width == extent.width && transfer->height == extent.height &&
				    transfer->aspect == image->vk.aspects) {
					const uint64_t bytes = image->layer_stride ? level->size : image->level_bytes;
					loonggpu_fill_clear_rect(image_host + level->offset, bytes, 0, 0,
						bytes / transfer->texel_bytes, 1, transfer->texel_bytes,
						transfer->fill_words);
				} else {
					loonggpu_fill_depth_tile2(image_host, transfer);
				}
			} else if (transfer->image->layer_stride) {
				const struct loonggpu_image_level *level =
					&transfer->image->levels[transfer->dst_level];
				const VkExtent3D extent = vk_image_mip_level_extent(
					&transfer->image->vk, transfer->dst_level);
				if (!transfer->image_x && !transfer->image_y &&
				    transfer->width == extent.width &&
				    transfer->height == extent.height) {
					loonggpu_fill_clear_rect(image_host + level->offset,
						level->size, 0, 0, level->size / transfer->texel_bytes,
						1, transfer->texel_bytes, transfer->fill_words);
				} else {
					for (uint32_t y = 0; y < transfer->height; ++y) {
						for (uint32_t x = 0; x < transfer->width; ++x) {
							const uint64_t offset = loonggpu_color_texel_offset(
								transfer->image, transfer->dst_level,
								transfer->image_x + x, transfer->image_y + y,
								transfer->texel_bytes);
							memcpy(image_host + offset, transfer->fill_words,
							       transfer->texel_bytes);
						}
					}
				}
			} else {
				loonggpu_fill_clear_rect((uint8_t *)image_host,
							transfer->image->row_pitch,
							transfer->image_x,
							transfer->image_y,
							transfer->width,
							transfer->height,
							transfer->texel_bytes,
							transfer->fill_words);
			}
			break;
		}
		default:
			return false;
		}
		if (transfer->image && transfer->image->packed_view_shadow &&
		    transfer->kind != LOONGGPU_TRANSFER_IMAGE_TO_BUFFER) {
			loonggpu_expand_packed_view_rect(transfer->image, loonggpu_transfer_image_host(transfer->image),
				transfer->dst_level, transfer->dst_layer, transfer->image_x,
				transfer->image_y, transfer->width, transfer->height);
		}
	}

	/*
	 * LOONGGPU_FLUSH_TRANSFERS: read every byte the transfers just wrote back
	 * through the same mapping.  The writes go through the client's
	 * write-combined mapping into VRAM, and while a sleep does not make them
	 * reach memory, a read from the same range is ordered after them.  If a
	 * draw that samples this data works with this knob on and fails with it
	 * off, the engine started fetching before the CPU's stores had left the
	 * write-combining path.
	 */
	if (getenv("LOONGGPU_FLUSH_TRANSFERS")) {
		volatile uint32_t sink = 0;

		for (uint32_t i = first; i < end; i++) {
			const struct loonggpu_transfer *t = &buffer->transfers[i];
			const uint8_t *p = NULL;
			uint64_t bytes = 0;

			switch (t->kind) {
			case LOONGGPU_TRANSFER_BUFFER_COPY:
			case LOONGGPU_TRANSFER_FILL_BUFFER:
				p = loonggpu_transfer_buffer_host(
					t->dst_buffer, t->dst_offset,
					t->byte_count, NULL);
				bytes = t->byte_count;
				break;
			case LOONGGPU_TRANSFER_BUFFER_TO_IMAGE:
			case LOONGGPU_TRANSFER_CLEAR_BLOCK_VIEW:
			case LOONGGPU_TRANSFER_CLEAR_COLOR_IMAGE:
			case LOONGGPU_TRANSFER_IMAGE_COPY:
			case LOONGGPU_TRANSFER_IMAGE_BLIT:
			case LOONGGPU_TRANSFER_RESOLVE_DEPTH_STENCIL:
			case LOONGGPU_TRANSFER_CLEAR_DEPTH_IMAGE:
				p = loonggpu_transfer_image_host(t->image);
				bytes = t->image->level_bytes;
				if (p && t->image->layer_stride) {
					const struct loonggpu_image_level *level =
						&t->image->levels[t->dst_level];
					p += level->offset +
						loonggpu_image_slice_offset(t->image, t->dst_level, t->dst_layer);
					bytes = level->size;
				}
				break;
			case LOONGGPU_TRANSFER_IMAGE_TO_BUFFER:
				p = loonggpu_transfer_buffer_host(
					t->buffer, t->buffer_offset,
					t->byte_count, NULL);
				bytes = t->byte_count;
				break;
			default:
				break;
			}

			if (!p)
				continue;

			for (uint64_t off = 0; off + 4 <= bytes; off += 4)
				sink += *(const volatile uint32_t *)(p + off);
		}
		__sync_synchronize();

		if (getenv("LOONGGPU_DEBUG"))
			fprintf(stderr,
				"loonggpu: transfers read back (sink=0x%08x)\n",
				(unsigned)sink);
	}

	return true;
}


struct loonggpu_transfer_access {
   struct loonggpu_bo *bo;
   unsigned access;
   struct loonggpu_cpu_lease *lease;
};

static struct loonggpu_bo *
loonggpu_transfer_buffer_bo(const struct loonggpu_buffer *buffer)
{
   return buffer && buffer->memory ? buffer->memory->bo : NULL;
}

static struct loonggpu_bo *
loonggpu_transfer_image_bo(const struct loonggpu_image *image)
{
   if (!image)
      return NULL;
   if (image->memory)
      return image->memory->bo;
   return image->owned_bo ? image->owned_bo->bo : NULL;
}

static int
loonggpu_transfer_lease(struct vk_device *device, struct loonggpu_bo *bo,
                        uint64_t offset, uint64_t size, unsigned access,
                        struct loonggpu_cpu_lease **lease)
{
   int ret;
   do {
      if (vk_device_check_status(device) != VK_SUCCESS)
         return -EIO;
      ret = loonggpu_winsys_bo_cpu_access_begin(bo->ws, bo, offset, size,
                                                access, 100000000, lease);
   } while (ret == -ETIME);
   return ret;
}

bool
loonggpu_refresh_image_view(struct vk_device *device,
                            const struct loonggpu_image_view *view,
                            unsigned base_layer, unsigned layer_count)
{
   const struct loonggpu_image *image = view->image;
   struct loonggpu_bo *bo = loonggpu_transfer_image_bo(image);
   uint8_t *base = loonggpu_transfer_image_host(image);
   struct loonggpu_cpu_lease *lease;
   if (!bo || !base ||
       loonggpu_transfer_lease(device, bo, image->offset, image->allocation_size,
                              LOONGGPU_CPU_ACCESS_READ | LOONGGPU_CPU_ACCESS_WRITE |
                              LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC, &lease))
      return false;

   const unsigned level = view->vk.base_mip_level;
   const unsigned first_slice = view->vk.base_array_layer + base_layer;
   const unsigned depth = view->vk.view_type == VK_IMAGE_VIEW_TYPE_3D ?
      view->vk.extent.depth : layer_count;
   if (image->packed_view_shadow) {
      for (unsigned slice = first_slice; slice < first_slice + depth; slice++)
         loonggpu_expand_packed_view_rect(image, base, level, slice, 0, 0,
                                          view->vk.extent.width, view->vk.extent.height);
      return loonggpu_winsys_bo_cpu_access_end(lease) == 0;
   }
   const unsigned bytes = vk_format_get_blocksize(image->vk.format);
   for (unsigned slice = first_slice; slice < first_slice + depth; slice++) {
      const uint8_t *raw = compressed_slice(image, base, level, slice);
      for (unsigned y = 0; y < view->vk.extent.height; y++)
         for (unsigned x = 0; x < view->vk.extent.width; x++)
            update_decoded_block(image, base, level, slice, x, y,
                                 raw + loonggpu_raw_block_offset(image, level, x, y, bytes));
   }

   return loonggpu_winsys_bo_cpu_access_end(lease) == 0;
}

static bool
loonggpu_compare_depth(VkCompareOp op, float z, float stored)
{
   switch (op) {
   case VK_COMPARE_OP_LESS: return z < stored;
   case VK_COMPARE_OP_EQUAL: return z == stored;
   case VK_COMPARE_OP_LESS_OR_EQUAL: return z <= stored;
   case VK_COMPARE_OP_GREATER: return z > stored;
   case VK_COMPARE_OP_NOT_EQUAL: return z != stored;
   case VK_COMPARE_OP_GREATER_OR_EQUAL: return z >= stored;
   default: return op == VK_COMPARE_OP_ALWAYS;
   }
}

/* Seed or commit the raw attachment texels. Stencil occupies the second
 * word of D32S8 and is independent of a late depth-only write. */
VkResult
loonggpu_stage_depth_attachment(struct loonggpu_device *device,
                                const struct loonggpu_recorded_draw *draw,
                                const struct loonggpu_image_view *view,
                                struct loonggpu_vk_bo **staging,
                                VkRect2D area, const uint8_t *pass_mask)
{
   const bool depth = view == draw->depth;
   const struct loonggpu_image *image = view->image;
   const struct loonggpu_image_level *level = loonggpu_color_view_level(view);
   const uint64_t offset = loonggpu_color_view_offset(view, draw->layer);
   const uint64_t size = level ? level->size : image->level_bytes;
   const uint64_t pitch = level ? level->row_pitch : image->row_pitch;
   const unsigned samples = image->vk.samples == VK_SAMPLE_COUNT_4_BIT ? 4 : 1;
   const bool tiled = depth || loonggpu_color_view_tiled(view);
   struct loonggpu_image_format_info format;
   unsigned bytes;
   if (depth)
      bytes = view->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT ? 8 : 4;
   else if (!loonggpu_format_image_info(view->vk.format, &format))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   else
      bytes = image->packed_view_shadow && loonggpu_format_is_rgba4(view->vk.format) ? 2 : format.block_size;

   const bool floating = depth && vk_format_has_float_depth(view->vk.format);
   const unsigned stencil_offset = floating ? 4 : 0;
   const bool tag_stencil = depth && (draw->signed_depth_samples || draw->outline_occurrence);
   const bool add_stencil = tag_stencil && view->vk.format == VK_FORMAT_D32_SFLOAT;
   const uint64_t scratch_size = add_stencil ? size * 2 : size;
   uint8_t *base = loonggpu_transfer_image_host(image);
   struct loonggpu_bo *bo = loonggpu_transfer_image_bo(image);
   if (!base || !bo || offset > image->allocation_size || size > image->allocation_size - offset)
      return VK_ERROR_UNKNOWN;
   if (!*staging) {
      uint64_t allocation = tiled ? scratch_size : MAX2(size, loonggpu_linear_color_target_size(pitch, view->vk.extent.height));
      VkResult result = loonggpu_vk_bo_create(device->core, allocation, 0, staging);
      if (result != VK_SUCCESS)
         return result;
   }
   struct loonggpu_cpu_lease *attachment, *scratch;
   const unsigned read = LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC | LOONGGPU_CPU_ACCESS_READ;
   const unsigned write = LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC | LOONGGPU_CPU_ACCESS_WRITE;
   if (loonggpu_transfer_lease(&device->vk, bo, image->offset + offset, size, pass_mask ? read | write : read, &attachment))
      return vk_device_set_lost(&device->vk, "signed depth attachment mapping failed");
   bool ok = !loonggpu_transfer_lease(&device->vk, (*staging)->bo, 0, scratch_size, pass_mask ? read : write, &scratch);
   if (ok && depth && draw->outline_export && !pass_mask) {
      struct loonggpu_cpu_lease *export;
      ok = !loonggpu_transfer_lease(&device->vk, draw->outline_export->bo, 0, draw->outline_export->size, write, &export);
      if (ok) {
         memset(draw->outline_export->map, 0, draw->outline_export->size);
         ok = !loonggpu_winsys_bo_cpu_access_end(export);
      }
      if (!ok)
         loonggpu_winsys_bo_cpu_access_end(scratch);
   }
   if (ok) {
      for (unsigned y = 0; y < area.extent.height; y++) {
         for (unsigned x = 0; x < area.extent.width; x++) {
            unsigned px = area.offset.x + x, py = area.offset.y + y;
            if (px >= view->vk.extent.width || py >= view->vk.extent.height)
               continue;
            /* Four physical samples are contiguous in each Morton texel. */
            uint64_t pos = tiled || samples == 4 ?
               samples * loonggpu_tile2_offset(pitch, px, py, bytes) : py * pitch + (uint64_t)px * bytes;
            if (pos + samples * bytes > size) {
               ok = false;
               break;
            }
            uint8_t *real = base + offset + pos;
            uint8_t *copy = (uint8_t *)(*staging)->map + (add_stencil ? pos * 2 : pos);
            if (!pass_mask && tag_stencil) {
               for (unsigned sample = 0; sample < samples; sample++) {
                  uint8_t *dst = copy + sample * (add_stencil ? 8 : bytes);
                  memcpy(dst, real + sample * bytes, bytes);
                  if (draw->outline_occurrence)
                     dst[stencil_offset] = LOONGGPU_OUTLINE_STENCIL_REF + 1 - draw->outline_occurrence;
                  else if (!vk_format_has_stencil(view->vk.format))
                     dst[stencil_offset] = 0;
               }
            } else if (!pass_mask)
               memcpy(copy, real, samples * bytes);
            else {
               const uint8_t mask = pass_mask[(size_t)y * area.extent.width + x];
               for (unsigned sample = 0; sample < samples; sample++) {
                  if (mask & BITFIELD_BIT(sample)) {
                     const unsigned first = depth && !floating ? 1 : 0;
                     memcpy(real + sample * bytes + first, copy + sample * (add_stencil ? 8 : bytes) + first,
                            depth ? 4 - first : bytes);
                  }
               }
            }
         }
      }
      ok = loonggpu_winsys_bo_cpu_access_end(scratch) == 0 && ok;
   }
   if (loonggpu_winsys_bo_cpu_access_end(attachment) || !ok)
      return vk_device_set_lost(&device->vk, "signed depth attachment copy failed");
   return VK_SUCCESS;
}

static uint8_t
loonggpu_stencil_result(const struct vk_stencil_test_face_state *face,
                        VkStencilOp op, uint8_t stored)
{
   unsigned value;
   switch (op) {
   case VK_STENCIL_OP_KEEP: return stored;
   case VK_STENCIL_OP_ZERO: value = 0; break;
   case VK_STENCIL_OP_REPLACE: value = face->reference; break;
   case VK_STENCIL_OP_INCREMENT_AND_CLAMP: value = MIN2(stored + 1, UINT8_MAX); break;
   case VK_STENCIL_OP_DECREMENT_AND_CLAMP: value = MAX2(stored - 1, 0); break;
   case VK_STENCIL_OP_INVERT: value = ~stored; break;
   case VK_STENCIL_OP_INCREMENT_AND_WRAP: value = stored + 1; break;
   case VK_STENCIL_OP_DECREMENT_AND_WRAP: value = stored - 1; break;
   default: UNREACHABLE("invalid stencil operation");
   }
   return (value & face->write_mask) | (stored & ~face->write_mask);
}

VkResult
loonggpu_signed_depth_mask(struct loonggpu_device *device,
                           const struct loonggpu_recorded_draw *draw,
                           const struct loonggpu_vk_bo *candidate,
                           VkRect2D area, uint8_t *mask)
{
   const struct loonggpu_image_view *view = draw->depth;
   const struct loonggpu_image *image = view->image;
   const unsigned samples = image->vk.samples == VK_SAMPLE_COUNT_4_BIT ? 4 : 1;
   const unsigned level = view->vk.base_mip_level;
   const uint64_t level_offset = image->levels[level].offset;
   const uint64_t slice = loonggpu_image_slice_offset(image, level,
                                                      view->vk.base_array_layer + draw->layer);
   const uint64_t size = image->layer_stride ? image->levels[level].size : image->level_bytes;
   const unsigned bytes = view->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT ? 8 : 4;
   const bool floating = vk_format_has_float_depth(view->vk.format);
   const unsigned stencil_offset = floating ? 4 : 0;
   const unsigned capture_bytes = floating && (draw->signed_depth_samples || draw->outline_occurrence) ? 8 : bytes;
   const uint64_t capture_size = size / bytes * capture_bytes;
   unsigned active = BITFIELD_MASK(samples);
   if (draw->pipeline && draw->pipeline->depth_only_fs) {
      const uint32_t mask = draw->pipeline->reads_sample_mask ? draw->sample_mask : draw->pipeline->static_sample_mask;
      active = 0;
      for (unsigned i = 0; i < samples; i++)
         if (mask & BITFIELD_BIT(i))
            active |= BITFIELD_BIT(samples == 4 ? lco_vulkan_sample_slot(i) : i);
   }
   uint8_t *base = loonggpu_transfer_image_host(image);
   struct loonggpu_bo *bo = loonggpu_transfer_image_bo(image);
   if (!base || !bo || slice > image->allocation_size ||
       level_offset > image->allocation_size - slice ||
       size > image->allocation_size - slice - level_offset || capture_size > candidate->size)
      return VK_ERROR_UNKNOWN;

   struct loonggpu_cpu_lease *attachment, *scratch;
   const unsigned access = LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC | LOONGGPU_CPU_ACCESS_READ;
   if (loonggpu_transfer_lease(&device->vk, bo, image->offset + slice + level_offset,
                               size, access | (draw->stencil_test_enable ? LOONGGPU_CPU_ACCESS_WRITE : 0), &attachment))
      return vk_device_set_lost(&device->vk, "signed depth attachment read failed");
   bool ok = !loonggpu_transfer_lease(&device->vk, candidate->bo, 0, capture_size,
      access | (draw->outline_export ? LOONGGPU_CPU_ACCESS_WRITE : 0), &scratch);
   struct loonggpu_cpu_lease *output = NULL;
   if (ok && draw->outline_export &&
       loonggpu_transfer_lease(&device->vk, draw->outline_export->bo, 0, draw->outline_export->size, access, &output)) {
      loonggpu_winsys_bo_cpu_access_end(scratch);
      ok = false;
   }
   if (ok) {
      for (uint32_t y = 0; ok && y < area.extent.height; y++) {
         for (uint32_t x = 0; x < area.extent.width; x++) {
            uint64_t offset = loonggpu_depth_texel_offset(image, level, area.offset.x + x,
                                                           area.offset.y + y, bytes);
            if (offset < level_offset || size < samples * bytes || offset - level_offset > size - samples * bytes) {
               ok = false;
               break;
            }
            uint8_t passing = 0;
            for (unsigned sample = 0; sample < samples; sample++, offset += bytes) {
               if (!(active & BITFIELD_BIT(sample)))
                  continue;
               float z, stored;
               const uint8_t *captured = (const uint8_t *)candidate->map +
                  (offset - level_offset) / bytes * capture_bytes;
               if (draw->outline_export) {
                  uint32_t bits;
                  if (draw->pipeline->storage_depth_export) {
                     size_t pixel = (size_t)(area.offset.y + y) * view->vk.extent.width + area.offset.x + x;
                     const struct lco_outline_depth_record *records = draw->outline_export->map;
                     const struct lco_outline_depth_record *record = &records[pixel * samples + sample];
                     /* SIO alpha-to-coverage rounds alpha * samples to nearest even
                      * and enables that many consecutive physical slots. */
                     float alpha = record->coverage_alpha;
                     float threshold = (sample + 0.5f) / samples;
                     if (!(alpha > threshold || ((sample & 1) && alpha == threshold)))
                        continue;
                     bits = record->depth_bits;
                  } else {
                     const float *record = (const float *)draw->outline_export->map + (offset - level_offset) / bytes * 4;
                     if (!record[1])
                        continue;
                     bits = ((uint32_t)(record[1] - 1.0f) << 16) | (uint32_t)record[0];
                  }
                  if (draw->pipeline->fs_binary.info.writes_depth) {
                     float exported = uif(bits);
                     if (draw->depth_clamp_enable) {
                        float low = draw->user_depth_clamp_range ? draw->depth_clamp_range.minDepthClamp :
                           MIN2(draw->viewport.minDepth, draw->viewport.maxDepth);
                        float high = draw->user_depth_clamp_range ? draw->depth_clamp_range.maxDepthClamp :
                           MAX2(draw->viewport.minDepth, draw->viewport.maxDepth);
                        exported = CLAMP(exported, low, high);
                     }
                     if (floating) {
                        memcpy((uint8_t *)captured, &exported, sizeof(exported));
                     } else {
                        uint32_t packed = util_pack_z(PIPE_FORMAT_X8Z24_UNORM, SATURATE(exported));
                        memcpy((uint8_t *)captured + 1, (uint8_t *)&packed + 1, 3);
                     }
                  }
               }
               if (floating) {
                  memcpy(&z, captured, sizeof(z));
                  memcpy(&stored, base + slice + offset, sizeof(stored));
               } else {
                  uint32_t incoming, original;
                  memcpy(&incoming, captured, sizeof(incoming));
                  memcpy(&original, base + slice + offset, sizeof(original));
                  z = (incoming >> 8) / 16777215.0f;
                  stored = (original >> 8) / 16777215.0f;
               }
               if (draw->depth_bounds_test_enable &&
                   !(draw->depth_bounds_min <= stored && stored <= draw->depth_bounds_max))
                  continue;
               bool pass = !draw->depth_test_enable || loonggpu_compare_depth(draw->depth_compare_op, z, stored);
               bool front = true;
               if (draw->outline_occurrence) {
                  const uint8_t tag = captured[stencil_offset];
                  front = tag <= 2;
                  if (!front && tag < (UINT8_MAX ^ LOONGGPU_OUTLINE_STENCIL_REF))
                     continue;
               } else if (draw->stencil_test_enable || draw->signed_depth_samples) {
                  const uint8_t initial = vk_format_has_stencil(view->vk.format) ? base[slice + offset + stencil_offset] : 0;
                  if (captured[stencil_offset] == initial)
                     continue;
                  front = captured[stencil_offset] == (uint8_t)(initial + 1);
               }
               if (draw->stencil_test_enable) {
                  uint8_t *stencil = base + slice + offset + stencil_offset;
                  const struct vk_stencil_test_face_state *face = front ? &draw->stencil_front : &draw->stencil_back;
                  const bool stencil_pass = loonggpu_compare_depth(face->op.compare,
                     face->reference & face->compare_mask, *stencil & face->compare_mask);
                  VkStencilOp op = !stencil_pass ? face->op.fail : pass ? face->op.pass : face->op.depth_fail;
                  *stencil = loonggpu_stencil_result(face, op, *stencil);
                  pass &= stencil_pass;
               }
               if (pass)
                  passing |= BITFIELD_BIT(sample);
            }
            if (draw->signed_depth_samples)
               *draw->signed_depth_samples += util_bitcount(passing);
            *mask++ = passing;
         }
      }
      ok = loonggpu_winsys_bo_cpu_access_end(scratch) == 0 && ok;
   }
   if (output)
      ok = !loonggpu_winsys_bo_cpu_access_end(output) && ok;
   if (loonggpu_winsys_bo_cpu_access_end(attachment) || !ok)
      return vk_device_set_lost(&device->vk, "signed depth readback failed");
   return VK_SUCCESS;
}

/* Match the attachment pitch in texels. Each physical sample gets a
 * private stencil byte in the combined Z24S8 or D32S8 surface. */
VkResult
loonggpu_create_stencil_gate(struct loonggpu_device *device,
                             const struct loonggpu_image_view *depth, VkRect2D area,
                             const uint8_t *mask, unsigned occurrence, struct loonggpu_vk_bo **gate)
{
   const struct loonggpu_image_level *level = loonggpu_color_view_level(depth);
   const unsigned bytes = depth->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT ? 8 : 4;
   const unsigned gate_bytes = vk_format_has_float_depth(depth->vk.format) ? 8 : 4;
   const unsigned samples = depth->image->vk.samples;
   const unsigned stencil_offset = gate_bytes == 8 ? 4 : 0;
   const uint64_t size = (level ? level->size : depth->image->level_bytes) / bytes * gate_bytes;
   const uint64_t pitch = (level ? level->row_pitch : depth->image->row_pitch) / bytes * gate_bytes;
   VkResult result = loonggpu_vk_bo_create(device->core, size, 0, gate);
   if (result != VK_SUCCESS)
      return result;
   struct loonggpu_cpu_lease *lease;
   if (loonggpu_transfer_lease(&device->vk, (*gate)->bo, 0, size,
       LOONGGPU_CPU_ACCESS_WRITE | LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC, &lease))
      return vk_device_set_lost(&device->vk, "early stencil gate mapping failed");
   const uint8_t seed = occurrence ? LOONGGPU_OUTLINE_STENCIL_REF + 1 - occurrence : 1;
   bool valid = true;
   for (unsigned y = 0; valid && y < area.extent.height; y++) {
      for (unsigned x = 0; x < area.extent.width; x++) {
         uint64_t pos = samples * loonggpu_tile2_offset(pitch, area.offset.x + x, area.offset.y + y, gate_bytes);
         if (pos + samples * gate_bytes > size) {
            valid = false;
            break;
         }
         for (unsigned sample = 0; sample < samples; sample++)
            ((uint8_t *)(*gate)->map)[pos + sample * gate_bytes + stencil_offset] = (*mask & BITFIELD_BIT(sample)) ? seed : 0;
         mask++;
      }
   }
   if (loonggpu_winsys_bo_cpu_access_end(lease) || !valid)
      return vk_device_set_lost(&device->vk, "early stencil gate upload failed");
   return VK_SUCCESS;
}

bool
loonggpu_copy_sample_pass_depth(struct loonggpu_device *device,
                                const struct loonggpu_image_view *view,
                                uint32_t layer,
                                const struct loonggpu_vk_bo *copy)
{
   const struct loonggpu_image *image = view->image;
   const unsigned level = view->vk.base_mip_level;
   const uint64_t offset = image->levels[level].offset +
      loonggpu_image_slice_offset(image, level, view->vk.base_array_layer + layer);
   const uint64_t size = image->levels[level].size;
   const uint8_t *base = loonggpu_transfer_image_host(image);
   struct loonggpu_bo *bo = loonggpu_transfer_image_bo(image);
   if (!base || !bo || !size || size > copy->size ||
       offset > image->allocation_size || size > image->allocation_size - offset)
      return false;

   struct loonggpu_cpu_lease *read;
   const unsigned access = LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC;
   if (loonggpu_transfer_lease(&device->vk, bo, image->offset + offset, size,
                               access | LOONGGPU_CPU_ACCESS_READ, &read))
      return false;

   struct loonggpu_cpu_lease *write;
   bool ok = !loonggpu_transfer_lease(&device->vk, copy->bo, 0, size,
                                      access | LOONGGPU_CPU_ACCESS_WRITE, &write);
   if (ok) {
      memcpy(copy->map, base + offset, size);
      ok = loonggpu_winsys_bo_cpu_access_end(write) == 0;
   }
   return loonggpu_winsys_bo_cpu_access_end(read) == 0 && ok;
}

bool
loonggpu_restore_logic_float(struct loonggpu_device *device,
                             const struct loonggpu_image_view *view,
                             uint32_t layer,
                             const struct loonggpu_vk_bo *aux, struct loonggpu_vk_bo *deferred)
{
   const struct loonggpu_image *image = view->image;
   const struct loonggpu_image_level *level = loonggpu_color_view_level(view);
   uint64_t offset = loonggpu_color_view_offset(view, layer);
   uint64_t size = level ? level->size : image->level_bytes;
   uint8_t *base = deferred ? deferred->map : loonggpu_transfer_image_host(image);
   struct loonggpu_bo *bo = deferred ? deferred->bo : loonggpu_transfer_image_bo(image);
   if (deferred)
      offset = 0;
   if (!base || !bo || size > aux->size)
      return false;

   struct loonggpu_cpu_lease *read, *write;
   const unsigned access = LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC | LOONGGPU_CPU_ACCESS_READ;
   if (loonggpu_transfer_lease(&device->vk, aux->bo, 0, size, access, &read))
      return false;
   bool ok = !loonggpu_transfer_lease(&device->vk, bo, deferred ? 0 : image->offset + offset, size,
                                       access | LOONGGPU_CPU_ACCESS_WRITE, &write);
   if (ok) {
      uint32_t *dst = (uint32_t *)(base + offset);
      const uint32_t *src = aux->map;
      for (uint64_t i = 0; i < size / sizeof(*src); ++i) {
         unsigned exponent = (src[i] >> 23) & 0xff;
         if (exponent == 128 || exponent == 127)
            dst[i] = src[i] ^ 0x40000000u;
      }
      ok = loonggpu_winsys_bo_cpu_access_end(write) == 0;
   }
   return loonggpu_winsys_bo_cpu_access_end(read) == 0 && ok;
}

static bool
loonggpu_transfer_add_access(struct loonggpu_transfer_access *entries,
                             size_t *count, struct loonggpu_bo *bo,
                             unsigned access)
{
   if (!bo)
      return false;
   entries[(*count)++] = (struct loonggpu_transfer_access){.bo = bo, .access = access};
   return true;
}

static int
loonggpu_transfer_access_compare(const void *a, const void *b)
{
   const struct loonggpu_transfer_access *x = a, *y = b;
   /* Virtual reservations have no GEM handle. Order them consistently too. */
   if (x->bo->handle == y->bo->handle)
      return ((uintptr_t)x->bo > (uintptr_t)y->bo) - ((uintptr_t)x->bo < (uintptr_t)y->bo);
   return (x->bo->handle > y->bo->handle) - (x->bo->handle < y->bo->handle);
}

bool loonggpu_cmd_buffer_execute_transfer_range(struct loonggpu_cmd_buffer *buffer,
                                                 uint32_t first, uint32_t end)
{
   if (buffer->transfer_conflict || buffer->transfer_count > buffer->transfer_capacity ||
       first > end || end > buffer->transfer_count)
      return false;
   if (first == end)
      return true;
   /* Each transfer names at most a source and destination. Prepare all host
    * metadata before acquiring any lease or changing a byte. */
   if ((uint64_t)(end - first) > SIZE_MAX / (2 * sizeof(struct loonggpu_transfer_access)))
      return false;
   const VkAllocationCallbacks *alloc = &buffer->vk.base.device->alloc;
   struct loonggpu_transfer_access *entries = vk_alloc(alloc,
      (size_t)(end - first) * 2 * sizeof(*entries), 8, VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!entries)
      return false;
   size_t count = 0, acquired = 0;
   bool ok = false;
   for (unsigned i = first; i < end; i++) {
      const struct loonggpu_transfer *t = &buffer->transfers[i];
      struct loonggpu_bo *src = NULL, *dst = NULL;
      switch (t->kind) {
      case LOONGGPU_TRANSFER_BUFFER_COPY:
         src = loonggpu_transfer_buffer_bo(t->src_buffer);
         dst = loonggpu_transfer_buffer_bo(t->dst_buffer);
         break;
      case LOONGGPU_TRANSFER_FILL_BUFFER:
      case LOONGGPU_TRANSFER_UPDATE_BUFFER:
         dst = loonggpu_transfer_buffer_bo(t->dst_buffer);
         break;
      case LOONGGPU_TRANSFER_BUFFER_TO_IMAGE:
         src = loonggpu_transfer_buffer_bo(t->buffer);
         dst = loonggpu_transfer_image_bo(t->image);
         break;
      case LOONGGPU_TRANSFER_IMAGE_TO_BUFFER:
         src = loonggpu_transfer_image_bo(t->image);
         dst = loonggpu_transfer_buffer_bo(t->buffer);
         break;
      case LOONGGPU_TRANSFER_IMAGE_COPY:
      case LOONGGPU_TRANSFER_IMAGE_BLIT:
      case LOONGGPU_TRANSFER_RESOLVE_DEPTH_STENCIL:
         src = loonggpu_transfer_image_bo(t->src_image);
         dst = loonggpu_transfer_image_bo(t->image);
         break;
      case LOONGGPU_TRANSFER_CLEAR_COLOR_IMAGE:
      case LOONGGPU_TRANSFER_CLEAR_BLOCK_VIEW:
      case LOONGGPU_TRANSFER_CLEAR_DEPTH_IMAGE:
         dst = loonggpu_transfer_image_bo(t->image);
         break;
      default:
         goto out;
      }
      bool has_source = t->kind == LOONGGPU_TRANSFER_BUFFER_COPY ||
         t->kind == LOONGGPU_TRANSFER_BUFFER_TO_IMAGE ||
         t->kind == LOONGGPU_TRANSFER_IMAGE_TO_BUFFER ||
         t->kind == LOONGGPU_TRANSFER_RESOLVE_DEPTH_STENCIL ||
         t->kind == LOONGGPU_TRANSFER_IMAGE_COPY || t->kind == LOONGGPU_TRANSFER_IMAGE_BLIT;
      if ((has_source && !loonggpu_transfer_add_access(entries, &count, src, LOONGGPU_CPU_ACCESS_READ)) ||
          !loonggpu_transfer_add_access(entries, &count, dst,
              LOONGGPU_CPU_ACCESS_READ | LOONGGPU_CPU_ACCESS_WRITE))
         goto out;
   }
   /* Destination accesses include READ: partial writes must preserve backing
    * outside the transfer when exporter maintenance covers the whole BO. */
   /* Canonical handles are unique within one winsys. A common order avoids
    * opposite source/destination acquisitions deadlocking two CPU workers. */
   qsort(entries, count, sizeof(*entries), loonggpu_transfer_access_compare);
   size_t unique = 0;
   for (size_t i = 0; i < count; i++) {
      if (unique && entries[unique - 1].bo == entries[i].bo)
         entries[unique - 1].access |= entries[i].access;
      else
         entries[unique++] = entries[i];
   }
   count = unique;
   ok = true;
   for (; acquired < count; acquired++) {
      struct loonggpu_transfer_access *entry = &entries[acquired];
      unsigned access = entry->access | LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC;
      if (getenv("LOONGGPU_FLUSH_TRANSFERS"))
         access |= LOONGGPU_CPU_ACCESS_READ;
      /* queue_wait_cpu has completed the explicit application/queue inputs.
       * Common retains the canonical BO and excludes local managed captures;
       * external exclusion remains the Vulkan application's contract. */
      int ret = loonggpu_transfer_lease(buffer->vk.base.device, entry->bo, 0,
                                        entry->bo->size, access, &entry->lease);
      if (ret) {
         ok = false;
         break;
      }
   }
   if (ok)
      ok = vk_device_check_status(buffer->vk.base.device) == VK_SUCCESS &&
           loonggpu_execute_transfer_bytes(buffer, first, end);
   while (acquired) {
      if (loonggpu_winsys_bo_cpu_access_end(entries[--acquired].lease))
         ok = false;
   }
out:
   vk_free(alloc, entries);
   return ok;
}


bool loonggpu_cmd_buffer_execute_transfers(struct loonggpu_cmd_buffer *buffer)
{
   return loonggpu_cmd_buffer_execute_transfer_range(buffer, 0, buffer->transfer_count);
}
