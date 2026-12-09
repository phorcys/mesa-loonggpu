/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */
#include <errno.h>
#include <pthread.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "util/macros.h"

#include "loonggpu/compiler/lco_abi.h"
#include "loonggpu_mcs.h"
#include "loonggpu_cs_kernarg.h"
#include "loonggpu_winsys.h"
#include "loonggpu_sync.h"
#include "loonggpu_vk_device.h"

VkResult loonggpu_vk_compute_submit(struct loonggpu_vk_device *dev,
				    const void *kd,
				    size_t kd_size,
				    const struct loonggpu_mcs_dispatch *dispatch,
				    const struct drm_loonggpu_sync *in_syncs, uint32_t in_count,
				    const struct drm_loonggpu_sync *out_syncs, uint32_t out_count,
				    const struct loonggpu_vk_dispatch_state *state)
{
	struct loonggpu_vk_bo *arena = NULL;
	uint8_t *root, *kernel, *stream;
	struct loonggpu_resource_view *views = NULL;
	struct loonggpu_mcs_dispatch d;
	struct drm_loonggpu_exec_ib ib = { 0 };
	uint32_t view_count;
	size_t len = 0;
	int ret;
	/* LOONG_VK_TIME_DISPATCH: what one dispatch costs the CPU.  A compute
	 * command buffer executes one submission per recorded dispatch, so this
	 * is the floor under every dispatch in the stream: measured 0.35-0.5 ms
	 * on the reference part, of which 0.25-0.4 ms is the arena GEM create
	 * that replaces a busy pool entry.  A dispatch-heavy workload (600+
	 * dispatches per token) therefore spends about a third of its wall time
	 * here, which no amount of shader tuning reaches. */
	const bool timed = getenv("LOONG_VK_TIME_DISPATCH") != NULL;
	struct timespec tt0, tt1, tt2;
	if (timed)
		clock_gettime(CLOCK_MONOTONIC, &tt0);

	/* A logical device can compile pipelines and submit graphics without
	 * occupying the VM's firmware process slot. Serialize first dispatch
	 * from different Vulkan queues on this device. */
	pthread_mutex_lock(&dev->submit_lock);
	if (!dev->compute_queue) {
		if (!(loonggpu_winsys_info(dev->ws)->features & DRM_LOONGGPU_FEATURE_COMPUTE_QUEUE)) {
			pthread_mutex_unlock(&dev->submit_lock);
			return VK_ERROR_FEATURE_NOT_PRESENT;
		}
		ret = loonggpu_winsys_queue_create(dev->ws, DRM_LOONGGPU_QUEUE_COMPUTE_NATIVE,
						  dev->queue_priority, &dev->compute_queue);
		if (ret) {
			pthread_mutex_unlock(&dev->submit_lock);
			return loonggpu_vk_memory_result(dev, ret, VK_ERROR_OUT_OF_DEVICE_MEMORY);
		}
	}
	pthread_mutex_unlock(&dev->submit_lock);
	if (!kd || !kd_size || kd_size > 4096 || !dispatch || !state ||
	    !state->code || state->set_count > LOONGGPU_VK_DESCRIPTOR_SETS ||
	    (state->descriptor_bytes && !state->descriptor_tables) ||
	    (state->descriptor_set_mask & ~((1u << state->set_count) - 1)) ||
	    state->push_constant_size > LCO_ABI_PUSH_CONSTANT_MAX ||
	    (state->push_constant_size && !state->push_constants) ||
	    (state->resource_view_count && !state->resource_views) ||
	    state->resource_view_count > UINT32_MAX - 2 ||
	    (in_count && !in_syncs) || (out_count && !out_syncs))
		return VK_ERROR_INITIALIZATION_FAILED;
	if (in_count > DRM_LOONGGPU_MAX_SYNC_INPUTS || out_count > 15)
		return VK_ERROR_INITIALIZATION_FAILED;

	/* One owner for all address-bearing dispatch state. The stream is page
	 * aligned for EXEC; KD/root/tables keep their existing GPU alignment.
	 * The optional flat scratch region is GPU-written. */
	const uint64_t page = loonggpu_winsys_info(dev->ws)->gpu_page_size;
	if (!page || (page & (page - 1)))
		return VK_ERROR_INITIALIZATION_FAILED;
	const uint64_t kernel_offset = 4096;
	const uint64_t stream_offset = ALIGN_POT(12288ull, page);
	const uint64_t tables_offset = stream_offset + 4096;
	/* The block is the packed per-layout tables the caller handed over; the
	 * offsets are 64-byte aligned by construction and never exceed it. */
	const uint64_t tables_size = state->descriptor_bytes;
	if (tables_size > SIZE_MAX - tables_offset)
		return VK_ERROR_OUT_OF_HOST_MEMORY;
	for (uint32_t i = 0; i < state->set_count; i++) {
		if ((state->descriptor_offsets[i] & 63) ||
		    state->descriptor_offsets[i] > tables_size)
			return VK_ERROR_INITIALIZATION_FAILED;
	}
	uint64_t arena_bytes = tables_offset + tables_size;
	uint64_t scratch_offset = 0;
	uint32_t scratch_origin = 0;
	if (state->scratch_size) {
		/* Back the interval reached by this hardware dispatch. The shader
		 * subtracts the first group's byte offset before adding the base. */
		uint64_t first_group = 0, last_group = 0;
		uint64_t bytes = state->scratch_size;
		for (int i = 2; i >= 0; i--) {
			if (state->global_offset[i] < 0 || state->global_offset[i] > UINT32_MAX ||
			    !state->block_count[i] || !state->group_size[i] ||
			    dispatch->grid_size[i] % state->group_size[i])
				return VK_ERROR_INITIALIZATION_FAILED;
			const uint32_t tile_groups = dispatch->grid_size[i] / state->group_size[i];
			if (!tile_groups || tile_groups > state->block_count[i])
				return VK_ERROR_INITIALIZATION_FAILED;
			const uint64_t first = state->global_offset[i];
			const uint64_t last = first + tile_groups - 1;
			if (last > UINT32_MAX)
				return VK_ERROR_INITIALIZATION_FAILED;
			if (__builtin_mul_overflow(first_group, state->block_count[i], &first_group) ||
			    __builtin_add_overflow(first_group, first, &first_group) ||
			    __builtin_mul_overflow(last_group, state->block_count[i], &last_group) ||
			    __builtin_add_overflow(last_group, last, &last_group) ||
			    __builtin_mul_overflow(bytes, state->group_size[i], &bytes))
				return VK_ERROR_OUT_OF_DEVICE_MEMORY;
		}
		const uint64_t span = last_group - first_group + 1;
		/* The shader uses modulo-32-bit arithmetic before adding the
		 * 64-bit base. Only the distance from the origin must fit. */
		if (!span || bytes > (1ull << 32) / span)
			return VK_ERROR_OUT_OF_DEVICE_MEMORY;
		scratch_offset = ALIGN_POT(arena_bytes, 64ull);
		scratch_origin = (uint32_t)first_group * (uint32_t)bytes;
		if (__builtin_add_overflow(scratch_offset, span * bytes, &arena_bytes))
			return VK_ERROR_OUT_OF_DEVICE_MEMORY;
	}
	/* Reuse the caller's private arena when it is big enough and no submission
	 * still owns it: same mapping, same VA, no GEM create and no VM_BIND for a
	 * repeated dispatch shape.  A busy arena is left alone and this dispatch
	 * borrows a temporary one, so reuse never rewrites state an in-flight
	 * dispatch is reading.  The pool pointer is the caller's, so a frontend
	 * that does not want reuse passes NULL and keeps its old ownership. */
	struct loonggpu_vk_bo **pool = state->arena_pool;
	bool owns_arena = false;
	if (pool) {
		pthread_mutex_lock(&dev->submit_lock);
		for (unsigned i = 0; i < LOONGGPU_COMPUTE_ARENA_SLOTS; i++) {
			if (!pool[i] || !loonggpu_vk_bo_idle(pool[i]))
				continue;
			if (pool[i]->size >= arena_bytes) {
				arena = pool[i];
				break;
			}
			/* Idle but too small for this shape: hand the slot back. */
			loonggpu_vk_bo_destroy(dev, pool[i]);
			pool[i] = NULL;
		}
		pthread_mutex_unlock(&dev->submit_lock);
	}
	if (!arena) {
		ret = loonggpu_vk_bo_create(dev, arena_bytes,
					    DRM_LOONGGPU_GEM_CREATE_DEVICE_LOCAL, &arena);
		if (ret != VK_SUCCESS)
			return ret;
		if (pool) {
			pthread_mutex_lock(&dev->submit_lock);
			if (*pool)
				owns_arena = true;
			else
				*pool = arena;
			pthread_mutex_unlock(&dev->submit_lock);
		} else {
			owns_arena = true;
		}
	}
	if (timed)
		fprintf(stderr, "dispatch: block=%ux%ux%u group=%ux%ux%u sets=%u push=%u scratch=%u\n",
			state->block_count[0], state->block_count[1], state->block_count[2],
			state->group_size[0], state->group_size[1], state->group_size[2],
			state->set_count, state->push_constant_size, state->scratch_size);
	if (timed)
		clock_gettime(CLOCK_MONOTONIC, &tt1);
	memset(arena->map, 0, tables_offset);
	root = arena->map;
	kernel = root + kernel_offset;
	stream = root + stream_offset;
	memcpy(kernel, kd, kd_size);
	if (tables_size)
		memcpy(root + tables_offset, state->descriptor_tables, tables_size);
	d = *dispatch;
	d.drm_features = loonggpu_winsys_info(dev->ws)->features;
	d.kernel_object = arena->gpu_va + kernel_offset;
	if (scratch_offset) {
		uint64_t address = arena->gpu_va + scratch_offset;
		memcpy(root + LOONGGPU_CS_PUSH_CONSTANT_OFFSET + LCO_ABI_CS_HIDDEN_OFFSET,
		       &address, sizeof(address));
		memcpy(root + LOONGGPU_CS_PUSH_CONSTANT_OFFSET + LCO_ABI_CS_SCRATCH_ORIGIN_OFFSET,
		       &scratch_origin, sizeof(scratch_origin));
	}

	for (uint32_t i = 0; i < state->set_count; i++) {
		uint64_t va = (state->descriptor_set_mask & (1u << i)) ?
			arena->gpu_va + tables_offset + state->descriptor_offsets[i] : 0;
		memcpy(root + i * LOONGGPU_CS_ROOT_POINTER_STRIDE, &va, sizeof(va));
	}

	const struct loonggpu_cs_kernarg args = {
		.block_count = {
			state->block_count[0], state->block_count[1],
			state->block_count[2],
		},
		.group_size = {
			state->group_size[0], state->group_size[1],
			state->group_size[2],
		},
		.global_offset = {
			state->global_offset[0], state->global_offset[1],
			state->global_offset[2],
		},
	};

	if (!loonggpu_cs_kernarg_build(root +
				       LOONGGPU_CS_IMPLICIT_ARG_OFFSET,
				       LOONGGPU_CS_KERNARG_SIZE, &args)) {
		ret = VK_ERROR_INITIALIZATION_FAILED;
		goto out;
	}

	if (state->push_constant_size) {
		memcpy(root +
		       LOONGGPU_CS_PUSH_CONSTANT_OFFSET,
		       state->push_constants, state->push_constant_size);
	}

	/* Patch only after every embedded GPU address is known. */
	d.kernarg_address = arena->gpu_va;
	/* Native EXEC installs and arms the dispatch completion signal. */
	d.completion_signal = 0;
	if (!loonggpu_mcs_patch_kd(kernel, 4096, &d) ||
	    !loonggpu_mcs_build_dispatch(stream, 4096, &d, &len)) {
		ret = VK_ERROR_INITIALIZATION_FAILED;
		goto out;
	}

	if (getenv("LOONGGPU_DEBUG")) {
		const uint32_t *s = (const uint32_t *)stream;

		fprintf(stderr, "loonggpu: compute stream len=%zu dwords\n", len / 4);
		for (size_t i = 0; i < len / 4; i++)
			fprintf(stderr, "loonggpu:   stream[%zu] = 0x%08x\n", i, s[i]);
	}

	/* Capture every address embedded in the stream/root, as well as the IB.
	 * All resource and observer allocation must
	 * precede EXEC. No fallible operation may reject an accepted job. */
	views = calloc((size_t)state->resource_view_count + 2, sizeof(*views));
	if (!views) {
		ret = VK_ERROR_OUT_OF_HOST_MEMORY;
		goto out;
	}
	view_count = state->resource_view_count;
	if (view_count)
		memcpy(views, state->resource_views, view_count * sizeof(*views));
	struct loonggpu_vk_bo *bos[] = {
		arena, state->code,
	};
	for (unsigned i = 0; i < ARRAY_SIZE(bos); i++) {
		if (!bos[i])
			continue;
		views[view_count++] = (struct loonggpu_resource_view) {
			.va = bos[i]->va,
			.token = loonggpu_winsys_va_token(dev->ws, bos[i]->va),
			.access = i == 0 ? (LOONGGPU_RESOURCE_ACCESS_READ | LOONGGPU_RESOURCE_ACCESS_WRITE) :
				LOONGGPU_RESOURCE_ACCESS_READ,
		};
	}
	/* The kernel names IBs by client VA; embedded pointers use GPU VA. */
	ib.addr = arena->va + stream_offset;
	ib.size_dw = (uint32_t)((len + 3) / 4);
	ret = loonggpu_vk_submit_tracked(dev, dev->compute_queue, &ib, 1,
					in_syncs, in_count, out_syncs, out_count,
					views, view_count);
	free(views);
	if (timed) {
		clock_gettime(CLOCK_MONOTONIC, &tt2);
		const double a_ms = (tt1.tv_sec - tt0.tv_sec) * 1e3 + (tt1.tv_nsec - tt0.tv_nsec) / 1e6;
		const double b_ms = (tt2.tv_sec - tt1.tv_sec) * 1e3 + (tt2.tv_nsec - tt1.tv_nsec) / 1e6;
		fprintf(stderr, "dispatch: arena+bo=%.3f ms fill+submit=%.3f ms\n", a_ms, b_ms);
	}

out:
	/* Accepted or failed DMA remains with the existing common resource owner;
	 * this drops only our private wrapper. Rejection has no success-only
	 * caller ownership transfer to unwind.  An accepted arena joins the pool:
	 * the captured reference is what makes the next dispatch see it busy. */
	if (ret == VK_SUCCESS && pool && owns_arena) {
		pthread_mutex_lock(&dev->submit_lock);
		for (unsigned i = 0; i < LOONGGPU_COMPUTE_ARENA_SLOTS && owns_arena; i++) {
			if (!pool[i]) {
				pool[i] = arena;
				owns_arena = false;
			}
		}
		pthread_mutex_unlock(&dev->submit_lock);
	}
	if (owns_arena)
		loonggpu_vk_bo_destroy(dev, arena);
	return ret;
}

static void
loonggpu_vk_device_sweep(struct loonggpu_vk_device *dev)
{
	struct loonggpu_vk_submission **link;

	link = &dev->submissions;
	while (*link) {
		struct loonggpu_vk_submission *submission = *link;

		int status;
		/* Completion may precede resource retirement. Keep the job visible
		 * to WaitIdle until its exact retirement result is available. */
		if (loonggpu_job_wait_retired(submission->managed_job, 0, &status) != 0) {
			link = &submission->next;
			continue;
		}
		*link = submission->next;
		loonggpu_job_destroy(submission->managed_job);
		free(submission);
	}
}

void loonggpu_vk_device_reap(struct loonggpu_vk_device *dev)
{
	pthread_mutex_lock(&dev->submit_lock);
	loonggpu_vk_device_sweep(dev);
	pthread_mutex_unlock(&dev->submit_lock);
}

void
loonggpu_vk_device_wait_all(struct loonggpu_vk_device *dev)
{
	/* Keep the list stable while waiting.  The common managed job object
	 * has an independent service reference. */
	pthread_mutex_lock(&dev->submit_lock);
	for (struct loonggpu_vk_submission *submission = dev->submissions;
	     submission; submission = submission->next) {
		int status = 0;
		loonggpu_job_wait_retired(submission->managed_job, 10000000000ull, &status);
	}
	loonggpu_vk_device_sweep(dev);
	pthread_mutex_unlock(&dev->submit_lock);
}

/* Device teardown only, after submitters stop.
 * Drop frontend observers without pretending unfinished GPU work completed.
 * Common winsys retains the resource owner until retirement or VM teardown. */
void loonggpu_vk_device_discard_submissions(struct loonggpu_vk_device *dev)
{
	pthread_mutex_lock(&dev->submit_lock);
	while (dev->submissions) {
		struct loonggpu_vk_submission *submission = dev->submissions;
		dev->submissions = submission->next;
		loonggpu_job_destroy(submission->managed_job);
		free(submission);
	}
	pthread_mutex_unlock(&dev->submit_lock);
}

static VkResult loonggpu_vk_submit_tracked_job(struct loonggpu_vk_device *dev,
				    uint32_t queue_id,
				    const struct drm_loonggpu_exec_ib *ibs,
				    uint32_t ib_count,
				    const struct drm_loonggpu_sync *in_syncs, uint32_t in_count,
				    const struct drm_loonggpu_sync *out_syncs, uint32_t out_count,
				    const struct loonggpu_resource_view *resource_views,
				    uint32_t resource_view_count, struct loonggpu_job **out_job)
{
	struct loonggpu_vk_submission *submission;
	struct loonggpu_job *job = NULL;
	int ret;

	/* An empty IB list is a real submission: a command buffer with only
	 * transfers (or nothing at all) still has fences and semaphores to signal.
	 * The kernel emits the flush and the fence for a frame with no indirect
	 * buffer. */
	if ((!ibs && ib_count) || in_count > DRM_LOONGGPU_MAX_SYNC_INPUTS || out_count > 15 ||
	    (in_count && !in_syncs) || (out_count && !out_syncs) ||
	    (resource_view_count && !resource_views))
		return VK_ERROR_INITIALIZATION_FAILED;

	submission = calloc(1, sizeof(*submission));
	if (!submission)
		return VK_ERROR_OUT_OF_HOST_MEMORY;

	if (getenv("LOONGGPU_DEBUG")) {
		for (uint32_t i = 0; i < ib_count; i++)
			fprintf(stderr,
				"loonggpu: exec ib%u addr=0x%llx size_dw=%u\n", i,
				(unsigned long long)ibs[i].addr, ibs[i].size_dw);
	}

	ret = loonggpu_winsys_submit_explicit(dev->ws, queue_id, ibs, ib_count,
					    in_syncs, in_count, out_syncs, out_count,
					    resource_views, resource_view_count, &job);
	if (ret != 0) {
		if (getenv("LOONGGPU_DEBUG"))
			fprintf(stderr,
				"loonggpu: EXEC failed: %s (%d), ibs=%u queue=%u"
				" in=%u out=%u\n",
				strerror(-ret), ret, ib_count, queue_id,
				in_count, out_count + 1);

		free(submission);
		/* Classify every winsys errno the same way as the allocation paths:
		 * -ENOMEM is host memory for the request, -ENOSPC is device/VMID space,
		 * and anything else is a loss that must stick so later submissions and
		 * queries agree with this one (kernel/UAPI contract in
		 * include/uapi/drm/loonggpu_drm.h). */
		return loonggpu_vk_memory_result(dev, ret, VK_ERROR_OUT_OF_HOST_MEMORY);
	}

	pthread_mutex_lock(&dev->submit_lock);
	if (out_job) {
		loonggpu_job_get(job);
		*out_job = job;
	}
	submission->managed_job = job;
	submission->next = dev->submissions;
	dev->submissions = submission;
	pthread_mutex_unlock(&dev->submit_lock);

	return VK_SUCCESS;
}

VkResult loonggpu_vk_submit_tracked(struct loonggpu_vk_device *dev,
				    uint32_t queue_id,
				    const struct drm_loonggpu_exec_ib *ibs,
				    uint32_t ib_count,
				    const struct drm_loonggpu_sync *in_syncs, uint32_t in_count,
				    const struct drm_loonggpu_sync *out_syncs, uint32_t out_count,
				    const struct loonggpu_resource_view *resource_views,
				    uint32_t resource_view_count)
{
	return loonggpu_vk_submit_tracked_job(dev, queue_id, ibs, ib_count,
		in_syncs, in_count, out_syncs, out_count, resource_views,
		resource_view_count, NULL);
}

VkResult loonggpu_vk_submit_queue_tail(struct loonggpu_vk_device *dev,
                                       uint32_t queue_id,
				       const struct drm_loonggpu_sync *inputs, uint32_t input_count,
				       const struct drm_loonggpu_sync *outputs, uint32_t output_count,
				       struct loonggpu_job **job)
{
	return loonggpu_vk_submit_tracked_job(dev, queue_id, NULL, 0,
		inputs, input_count, outputs, output_count, NULL, 0, job);
}
