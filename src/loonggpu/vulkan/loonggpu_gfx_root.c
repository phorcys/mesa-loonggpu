/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT */
#include <string.h>

#include "loonggpu_gfx_root.h"
#include "loonggpu_private.h"

#include "loong_descriptor.h"
#include "loonggpu_format.h"
#include "vk_format.h"

void
loonggpu_get_draw_params(const struct loonggpu_cmd_buffer *cmd,
			 const struct loonggpu_recorded_draw *draw,
			 uint32_t params[LCO_ABI_DRAW_PARAMS_SIZE / sizeof(uint32_t)])
{
	float width = draw->viewport.width != 0.0f ? draw->viewport.width : 1.0f;
	float height = draw->viewport.height != 0.0f ? draw->viewport.height : 1.0f;
	float x_scale = width != 0.0f ? 1.0f / width : 1.0f;
	float y_scale = height != 0.0f ? 1.0f / height : 1.0f;
	float min_lod = -1000.0f, max_lod = 1000.0f;

	memset(params, 0, LCO_ABI_DRAW_PARAMS_SIZE);

	/* Dword order is the lco_abi.h one; see the header comment. */
	params[0] = draw->first_instance;	/* base_instance */
	params[1] = draw->first_instance + draw->split_instance;	/* instance_id */
	params[2] = draw->indexed ? (uint32_t)draw->vertex_offset : draw->first_vertex;		/* base_vertex */
	params[3] = draw->draw_id;				/* draw_id */
	params[4] = draw->pipeline->view_index_from_device_index ? 0 : draw->view_index;		/* view_index */
	params[5] = 0;				/* advanced-blend stride */

	memcpy(&params[6], &x_scale, sizeof(uint32_t));	/* viewport scale x */
	memcpy(&params[7], &y_scale, sizeof(uint32_t));	/* viewport scale y */
	/* Dword 8 is the cube filter flags: no cube sampler bound, so zero. */
	memcpy(&params[9], &min_lod, sizeof(uint32_t));	/* cube LOD clamp lo */
	memcpy(&params[10], &max_lod, sizeof(uint32_t)); /* cube LOD clamp hi */
	params[(LCO_ABI_LAYER_FILTER_OFFSET - LCO_ABI_DRAW_PARAMS_OFFSET) / sizeof(uint32_t)] =
		draw->layer;
	memcpy((uint8_t *)params + (LCO_ABI_BLEND_CONSTANT_ALPHA_OFFSET - LCO_ABI_DRAW_PARAMS_OFFSET),
	       &draw->blend_constants[3], sizeof(float));
	if (draw->pipeline->dynamic_a2_equation && draw->pipeline->rounded_blend_alpha) {
		const struct loong_blend_rt_abi *rt = &draw->dynamic_equations[0];
		params[(LCO_ABI_A2_BLEND_FACTORS_OFFSET - LCO_ABI_DRAW_PARAMS_OFFSET) / 4] =
			util_blendfactor_to_alpha(rt->alpha_source_factor) |
			(util_blendfactor_to_alpha(rt->alpha_destination_factor) << 8);
	}
}

bool
loonggpu_gfx_root_pack_attributes(const struct loonggpu_recorded_draw *draw,
				  const struct loonggpu_pipeline *pipeline,
				  uint8_t *root, uint64_t root_va,
				  uint32_t first_instance)
{
	for (uint32_t i = 0; i < pipeline->attribute_count; i++) {
		const VkVertexInputAttributeDescription *attr =
			&pipeline->attributes[i];
		uint32_t binding = attr->binding;
		const struct loonggpu_buffer *buffer;
		struct loong_buffer_descriptor descriptor;
		uint32_t dst[LOONG_BUFFER_DESCRIPTOR_DWORDS];
		uint8_t *slot;

		if (attr->location >= LOONGGPU_ATTRIBUTE_SLOTS ||
		    binding >= LOONGGPU_VERTEX_BINDINGS)
			return false;

		const struct loonggpu_vertex_binding *bound = &draw->vertex_buffers[binding];
		buffer = bound->buffer;
		if (!buffer) {
			/* Declared but unbound: read zeros, never fault. */
			descriptor.address = root_va + LOONGGPU_VERTEX_ZERO_OFFSET;
			descriptor.stride = 0;
			descriptor.size = LOONGGPU_VERTEX_ZERO_BYTES;
			descriptor.data_format = LOONG_BUFFER_DATA_FORMAT_RGBA8;
			descriptor.number_format = LOONG_BUFFER_NUMBER_FORMAT_UNORM;
			descriptor.swizzle[0] = LOONG_DESCRIPTOR_CHANNEL_ZERO;
			descriptor.swizzle[1] = LOONG_DESCRIPTOR_CHANNEL_ZERO;
			descriptor.swizzle[2] = LOONG_DESCRIPTOR_CHANNEL_ZERO;
			descriptor.swizzle[3] = LOONG_DESCRIPTOR_CHANNEL_ONE;

			if (!loong_pack_buffer_descriptor(dst, &descriptor))
				return false;
			memcpy(root + LOONGGPU_ATTRIBUTE_TABLE_OFFSET +
				  attr->location * LOONGGPU_ATTRIBUTE_SLOT_BYTES,
			       dst, sizeof(dst));
			continue;
		}

		if (!loong_vertex_buffer_descriptor(
			       vk_format_to_pipe_format(loonggpu_vertex_fetch_format(attr->format)),
		       &descriptor))
			return false;

		const uint64_t binding_offset = bound->offset;
		const uint64_t available = buffer->size - MIN2(buffer->size, binding_offset);
		const uint64_t binding_size = MIN2(bound->size, available);
		const uint32_t binding_stride = pipeline->dynamic_vertex_stride ?
		   bound->stride : pipeline->vertex_bindings[binding].stride;
		const uint32_t element_bytes = vk_format_get_blocksize(attr->format);
		uint64_t attribute_offset = attr->offset;
		/* The hardware counter is relative to the draw. Advance the base
		 * by firstInstance before the shader applies the divisor. */
		if (pipeline->vertex_bindings[binding].input_rate == VK_VERTEX_INPUT_RATE_INSTANCE) {
			uint64_t element = first_instance;
			const uint32_t divisor = pipeline->vertex_bindings[binding].divisor;
			if (draw->split_instance && divisor)
				element += draw->split_instance / divisor;
			attribute_offset += element * binding_stride;
		}
		if (attribute_offset >= binding_size ||
		    element_bytes > binding_size - attribute_offset) {
			/* Out-of-range attribute: same zero window as unbound. */
			descriptor.address = root_va + LOONGGPU_VERTEX_ZERO_OFFSET;
			descriptor.stride = 0;
			descriptor.size = LOONGGPU_VERTEX_ZERO_BYTES;
		} else {
			const uint64_t offset = binding_offset + attribute_offset;
			descriptor.address = buffer->gpu_va + offset;
			/* Zero-stride bindings use index zero in the vertex shader. */
			descriptor.stride = !pipeline->dynamic_vertex_stride && !binding_stride ?
			   element_bytes : binding_stride;
			descriptor.size = (uint32_t)MIN2(binding_size - attribute_offset, UINT32_MAX);
			const uint32_t count = binding_stride ?
			   1 + (descriptor.size - element_bytes) / binding_stride : 1;
			memcpy(root + LOONGGPU_ATTRIBUTE_COUNT_OFFSET +
			       attr->location * sizeof(count), &count, sizeof(count));
		}

		if (!loong_pack_buffer_descriptor(dst, &descriptor))
			return false;

		slot = root + LOONGGPU_ATTRIBUTE_TABLE_OFFSET +
		       attr->location * LOONGGPU_ATTRIBUTE_SLOT_BYTES;
		memcpy(slot, dst, sizeof(dst));
	}

	return true;
}
