/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Compute pipeline: executable code uploaded once, at a VM address the
 * dispatch stream names as its entry point.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "loonggpu_vk_device.h"
#include "loong_shader_upload.h"
#include "loonggpu_cs_limits.h"
#include "util/u_math.h"

static VkResult
loonggpu_vk_program_create(struct loonggpu_vk_device *dev,
				    const void *code, size_t code_size,
				    const void *constants, uint32_t constant_size,
				    const uint32_t local_size[3],
				    uint32_t num_sgprs, uint32_t num_vgprs,
				    uint32_t shared_size, uint32_t scratch_size,
				    struct loonggpu_vk_compute_pipeline **out)
{
	struct loonggpu_vk_compute_pipeline *pipeline;
	VkResult result;

	pipeline = calloc(1, sizeof(*pipeline));
	if (!pipeline)
		return VK_ERROR_OUT_OF_HOST_MEMORY;

	/*
	 * The LG200 front-end streams instructions ahead of the program counter and
	 * does not stop at the end of the code image, so a mapping that ends at the
	 * image makes the fetch read the page past it.  Every shader upload gets
	 * whole zeroed alignment pages after the code (the winsys shader-upload
	 * helper does the same); allocating exactly code_size here left the fetch
	 * reading an unmapped page, and the draw produced nothing.
	 */
	{
		const struct loonggpu_drm_info *info = loonggpu_winsys_info(dev->ws);
		uint64_t align = info->gpu_page_size ? info->gpu_page_size : 4096;
		uint64_t tail = (uint64_t)LOONG_SHADER_FETCH_TAIL_PAGES * align;
		if (code_size > UINT64_MAX - tail - (align - 1)) {
			free(pipeline);
			return VK_ERROR_OUT_OF_DEVICE_MEMORY;
		}
		const uint64_t code_allocation = ALIGN_POT((uint64_t)code_size, align) + tail;
		uint64_t alloc;
		if (__builtin_add_overflow(code_allocation, constant_size, &alloc)) {
			free(pipeline);
			return VK_ERROR_OUT_OF_DEVICE_MEMORY;
		}

		result = loonggpu_vk_bo_create(dev, alloc,
					       DRM_LOONGGPU_GEM_CREATE_DEVICE_LOCAL,
					       &pipeline->code);
		if (result != VK_SUCCESS) {
			free(pipeline);
			return result;
		}
		/* vk_bo_create maps and zeroes the whole buffer. */
		memcpy(pipeline->code->map, code, code_size);
		if (constant_size) {
			memcpy((uint8_t *)pipeline->code->map + code_allocation,
			       constants, constant_size);
			pipeline->constants = pipeline->code->gpu_va + code_allocation;
			pipeline->constant_size = constant_size;
		}

		if (getenv("LOONGGPU_DEBUG")) {
			const uint32_t *w = pipeline->code->map;

			fprintf(stderr,
				"loonggpu: shader upload size=%zu alloc=%llu va=0x%llx code=%08x %08x %08x %08x\n",
				code_size, (unsigned long long)alloc,
				(unsigned long long)pipeline->code->gpu_va,
				w[0], w[1], w[2], w[3]);
		}
	}
	/* The dispatch's entry point is fetched by the hardware: GPU address. */
	pipeline->entry = pipeline->code->gpu_va;
	pipeline->local_size[0] = local_size[0];
	pipeline->local_size[1] = local_size[1];
	pipeline->local_size[2] = local_size[2];
	pipeline->num_sgprs = num_sgprs;
	pipeline->num_vgprs = num_vgprs;
	pipeline->shared_size = shared_size;
	pipeline->scratch_size = scratch_size;

	*out = pipeline;

	return VK_SUCCESS;
}

VkResult
loonggpu_vk_compute_pipeline_create(struct loonggpu_vk_device *dev,
				    const void *code, size_t code_size,
				    const uint32_t local_size[3],
				    uint32_t num_sgprs, uint32_t num_vgprs,
				    uint32_t shared_size, uint32_t scratch_size,
				    struct loonggpu_vk_compute_pipeline **out)
{
	*out = NULL;
	const uint32_t max_invocations =
		loonggpu_compute_max_invocations(loonggpu_winsys_info(dev->ws)->features);
	if (!loonggpu_compute_launch_valid(local_size, shared_size, max_invocations) ||
	    !loonggpu_kd_register_counts_valid(num_sgprs, num_vgprs))
		return VK_ERROR_INITIALIZATION_FAILED;

	return loonggpu_vk_program_create(dev, code, code_size, NULL, 0, local_size,
					  num_sgprs, num_vgprs, shared_size, scratch_size, out);
}

void
loonggpu_vk_compute_pipeline_destroy(struct loonggpu_vk_device *dev,
				     struct loonggpu_vk_compute_pipeline *pipeline)
{
	if (!pipeline)
		return;

	loonggpu_vk_bo_destroy(dev, pipeline->code);
	free(pipeline);
}

VkResult
loonggpu_vk_shader_program_create(struct loonggpu_vk_device *dev,
				  const void *code, size_t code_size,
				  const void *constants, uint32_t constant_size,
				  struct loonggpu_vk_compute_pipeline **out)
{
	const uint32_t no_local_size[3] = { 0, 0, 0 };

	return loonggpu_vk_program_create(dev, code, code_size, constants, constant_size,
					  no_local_size, 0, 0, 0, 0, out);
}
