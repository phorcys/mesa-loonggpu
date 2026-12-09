/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Vulkan-facing device object: the winsys plus the queue handles the driver
 * will submit to.  This layer knows about Vulkan types and the winsys; it does
 * not know about the ICD entrypoint table, so it can be unit-tested and reused
 * by any frontend.
 */
#ifndef LOONGGPU_VK_DEVICE_H
#define LOONGGPU_VK_DEVICE_H

#define LOONGGPU_VERTEX_BINDINGS 32
/* Depth of the per-queue compute arena ring.  One slot is not enough: the
 * next dispatch is recorded while the previous one is still in flight, and a
 * busy slot forces a fresh GEM create + VM_BIND for that dispatch.  Four is
 * not enough either: once the record thread runs ahead of the GPU all four
 * slots stay busy, and the bench measures the per-dispatch arena cost jumping
 * from 0.01 ms to 0.21 ms, i.e. a GEM create for every dispatch.  The arena is
 * sixteen kilobytes per slot, so a deeper ring costs nothing worth counting. */
#define LOONGGPU_COMPUTE_ARENA_SLOTS 32

#include <vulkan/vulkan.h>

#include "loonggpu_winsys.h"

struct loonggpu_vk_bo {
	int refcount;
	struct loonggpu_bo *bo;
	/* Client VA: what VM_BIND and EXEC name. */
	uint64_t va;
	/* GPU address the hardware must see for @va (identity window base + va
	 * on the v2 kernel). */
	uint64_t gpu_va;
	uint64_t size;
	uint64_t memory_report_id;
	void *map;
};

/* A BO the caller owns, with no submission, CPU lease or retirement still
 * referencing it, may be reused in place: mapping and VA stay valid, so reuse
 * costs neither a GEM create nor a VM_BIND. */
bool loonggpu_vk_bo_idle(struct loonggpu_vk_bo *bo);

/* The ICD's four-set limit; the state struct only needs the array bound. */
#define LOONGGPU_VK_DESCRIPTOR_SETS 4

struct loonggpu_vk_dispatch_state {
	/* Borrowed until admission. Includes all resources referenced by descriptor
	 * tables; code and the internal arena are added by vkcore. */
	struct loonggpu_vk_bo *code;
	const struct loonggpu_resource_view *resource_views;
	uint32_t resource_view_count;
	/* Borrowed CPU tables, copied into the private arena before admission.
	 * The block is laid out in set order and each set's table is sized from
	 * its own layout: descriptor_offsets[s] is that table's byte offset and
	 * descriptor_bytes is the whole block, so an empty or absent set adds no
	 * bytes and only a bound set publishes a root pointer. */
	const void *descriptor_tables;
	uint32_t descriptor_offsets[LOONGGPU_VK_DESCRIPTOR_SETS];
	uint32_t descriptor_bytes;
	uint32_t descriptor_set_mask;
	uint32_t set_count;
	const void *push_constants;
	uint32_t push_constant_size;
	uint32_t scratch_size; /* Bytes per invocation in the flat scratch segment. */
	uint32_t block_count[3];
	uint32_t group_size[3];
	/* vkCmdDispatchBase first group, written into the implicit block. */
	int64_t global_offset[3];
	/* Optional ring: the caller's private arenas, reused across dispatches
	 * when big enough and idle.  It is host-written, so a returned one can back
	 * the next dispatch unchanged; a busy or undersized one is replaced and
	 * that dispatch uses a temporary.  NULL disables reuse. */
	struct loonggpu_vk_bo **arena_pool;
};

struct loonggpu_vk_submission {
	/* Both graphics and compute use the common managed resource owner. */
	struct loonggpu_job *managed_job;
	struct loonggpu_vk_submission *next;
};

struct loonggpu_vk_device {
	struct loonggpu_winsys *ws;
	uint32_t queue_priority;
	uint32_t gfx_queue;
	uint32_t compute_queue;
	/* Zero when native XDMA is not admitted by DEVICE_QUERY. */
	uint32_t xdma_queue;
	/* LG200 2D ring: solid fills and blits (experimental BPIPE EXEC). */
	uint32_t bpipe_queue;
	/* Submissions whose BOs the GPU may still be reading. */
	pthread_mutex_t submit_lock;
	struct loonggpu_vk_submission *submissions;

	void (*report_memory)(void *data, VkDeviceMemoryReportEventTypeEXT type,
			      uint64_t id, uint64_t size, uint32_t heap);
	void *memory_report_data;
};

uint64_t loonggpu_vk_memory_report_next_id(void);

/* Translate allocation-stage errors; ENOMEM's meaning is supplied by that
 * stage, ENOSPC is device/VA capacity, and other failures poison the winsys. */
VkResult loonggpu_vk_memory_result(struct loonggpu_vk_device *dev, int error,
                                 VkResult out_of_memory);
/* Vulkan has no VM-local error enum.  Every terminal VM reason therefore
 * maps to VK_ERROR_UNKNOWN, while the winsys snapshot remains available for
 * diagnostics and never poisons the device. */
VkResult loonggpu_vk_vm_failure_result(
   const struct loonggpu_vm_failure *failure);
VkResult loonggpu_vk_bo_create(struct loonggpu_vk_device *dev, uint64_t size,
				   uint64_t flags, struct loonggpu_vk_bo **out);
struct loonggpu_vk_bo *loonggpu_vk_bo_ref(struct loonggpu_vk_bo *bo);
void loonggpu_vk_bo_destroy(struct loonggpu_vk_device *dev,
			    struct loonggpu_vk_bo *bo);

struct loonggpu_vk_compute_pipeline {
	struct loonggpu_vk_bo *code;
	uint64_t entry;
	uint64_t constants;
	uint32_t constant_size;
	uint32_t local_size[3];
	uint32_t num_sgprs;
	uint32_t num_vgprs;
	uint32_t shared_size;
	uint32_t scratch_size;
};

VkResult loonggpu_vk_compute_pipeline_create(struct loonggpu_vk_device *dev,
					     const void *code, size_t code_size,
					     const uint32_t local_size[3],
					     uint32_t num_sgprs,
					     uint32_t num_vgprs,
					     uint32_t shared_size, uint32_t scratch_size,
					     struct loonggpu_vk_compute_pipeline **out);
void loonggpu_vk_compute_pipeline_destroy(struct loonggpu_vk_device *dev,
					  struct loonggpu_vk_compute_pipeline *pipeline);

/* Upload one stage's code into an executable BO (used by graphics stages). */
VkResult loonggpu_vk_shader_program_create(struct loonggpu_vk_device *dev,
					   const void *code, size_t code_size,
					   const void *constants, uint32_t constant_size,
					   struct loonggpu_vk_compute_pipeline **out);

/* Submit an already-built IB list through the common managed EXEC owner.
 * Resource views are captured before admission and remain owned until exact
 * job retirement. */
VkResult loonggpu_vk_submit_tracked(struct loonggpu_vk_device *dev,
				    uint32_t queue_id,
				    const struct drm_loonggpu_exec_ib *ibs,
				    uint32_t ib_count,
				    const struct drm_loonggpu_sync *in_syncs, uint32_t in_count,
				    const struct drm_loonggpu_sync *out_syncs, uint32_t out_count,
				    const struct loonggpu_resource_view *resource_views,
				    uint32_t resource_view_count);

/* Return a caller-owned reference to the final queue join on success. */
VkResult loonggpu_vk_submit_queue_tail(struct loonggpu_vk_device *dev,
                                       uint32_t queue_id,
				       const struct drm_loonggpu_sync *inputs, uint32_t input_count,
				       const struct drm_loonggpu_sync *outputs, uint32_t output_count,
				       struct loonggpu_job **job);

/* Build one KD/root/stream/signal/descriptor arena and admit a managed EXEC.
 * State and CPU descriptor bytes are borrowed only for this call. All fallible
 * bookkeeping precedes admission. Common owns accepted GPU resources through
 * exact completion and safe retirement, including retained failed DMA. */
struct loonggpu_mcs_dispatch;
VkResult loonggpu_vk_compute_submit(struct loonggpu_vk_device *dev,
				    const void *kd,
				    size_t kd_size,
				    const struct loonggpu_mcs_dispatch *dispatch,
				    const struct drm_loonggpu_sync *in_syncs, uint32_t in_count,
				    const struct drm_loonggpu_sync *out_syncs, uint32_t out_count,
				    const struct loonggpu_vk_dispatch_state *state);

/* Free frontend observers only after exact common-job retirement. */
void loonggpu_vk_device_reap(struct loonggpu_vk_device *dev);

/* Wait for every tracked submission, then reap. */
void loonggpu_vk_device_wait_all(struct loonggpu_vk_device *dev);
/* Teardown only: stop submitters first. Does not signal work. */
void loonggpu_vk_device_discard_submissions(struct loonggpu_vk_device *dev);


VkResult loonggpu_vk_device_create(struct loonggpu_winsys *ws,
				   uint32_t queue_priority,
				   struct loonggpu_vk_device **out);
void loonggpu_vk_device_destroy(struct loonggpu_vk_device *dev);

/* Wait for managed submissions and report unresolved retirement or a sticky
 * winsys/device error to Vulkan. */
VkResult loonggpu_vk_device_wait_idle(struct loonggpu_vk_device *dev);

/*
 * Advertise what DEVICE_QUERY reported; every value here is derived from the
 * kernel's answer, never from a table in mesa.  A part with different CU
 * counts or page size changes these numbers without a driver change.
 */
void loonggpu_vk_fill_properties(const struct loonggpu_drm_info *info,
				 VkPhysicalDeviceProperties *props);
void loonggpu_vk_fill_compute_limits(const struct loonggpu_drm_info *info,
				     VkPhysicalDeviceLimits *limits);

#endif /* LOONGGPU_VK_DEVICE_H */
