/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Thin libdrm layer for the LoongGPU UAPI: one function per ioctl, no
 * policy, no caching.  The winsys and the Vulkan driver own all decisions
 * (when to bind, what to keep resident, which queue to use).
 */
#ifndef LOONGGPU_IOCTL_H
#define LOONGGPU_IOCTL_H

#include <stdbool.h>
#include <stdint.h>

#include "drm-uapi/loonggpu_drm.h"

struct loonggpu_drm_info {
	uint64_t family;
	bool has_target;
	uint64_t chip_id, core_gen, command_abi, shader_abi;
	uint64_t pci_location; /* packed domain, bus, device and function */
	uint32_t num_cu;
	uint32_t va_bits;
	uint32_t gpu_page_size;
	uint64_t vram_size;
	uint64_t gtt_size;
	uint64_t features;
	uint32_t max_queues;
	/* Device-wide configured admission bound, not free slots. Zero means
	 * unknown on kernels predating the optional MAX_VMS query. */
	uint64_t max_vms;
	uint64_t compute_max_processes;
	uint64_t compute_max_queues_per_vm;
};

/* One ioctl per call; all return 0 or a negative errno. */
int loonggpu_drm_query(int fd, struct loonggpu_drm_info *info);
int loonggpu_drm_query_param(int fd, uint64_t param, uint64_t *value);
int loonggpu_drm_query_timestamp(int fd, uint64_t *ticks);

int loonggpu_drm_gem_create(int fd, uint64_t size, uint64_t flags,
			    uint32_t region_mask, uint32_t preferred_region,
			    uint64_t alignment, uint32_t *handle);
int loonggpu_drm_gem_close(int fd, uint32_t handle);
int loonggpu_drm_gem_mmap(int fd, uint32_t handle, uint64_t size, int prot,
			  void **map);
int loonggpu_drm_gem_mmap_at(int fd, uint32_t handle, uint64_t size, int prot,
			     void *address, void **map);

/*
 * Creates a VM.  On success @va_gpu_base and @va_size are the bring-up address
 * contract the kernel reports: a client VA v < @va_size is the GPU address
 * @va_gpu_base + v (identity mode; VM_BIND and EXEC both resolve client VAs
 * this way).  A kernel that does not expose the contract returns a zero
 * @va_size.
 */
int loonggpu_drm_vm_create(int fd, uint64_t flags, uint32_t *vm_id,
			   uint64_t *va_gpu_base, uint64_t *va_size);
int loonggpu_drm_vm_destroy(int fd, uint32_t vm_id);

/* Read-only VM lifecycle snapshot (DRM_LOONGGPU_VM_QUERY, 0x09).  @vm_id is
 * the caller's VM; @state is DRM_LOONGGPU_VM_STATE_*, @reason is the kernel's
 * LOONGGPU_VM_DEAD_* value, @last_error is 0 or a negative errno.  Returns the
 * ioctl errno; a kernel predating VM_QUERY returns -EINVAL/-ENOTTY and the
 * caller must treat the state as unknown. */
struct loonggpu_drm_vm_status {
	uint32_t state;
	int32_t reason;
	int32_t last_error;
	uint64_t last_op_id;
};
int loonggpu_drm_vm_query(int fd, uint32_t vm_id,
			  struct loonggpu_drm_vm_status *status);

/* @flags is the request-level field of struct drm_loonggpu_vm_bind (for
 * example DRM_LOONGGPU_VM_BIND_ASYNC); it is the caller's choice and is never
 * inferred here.  The sync-array format bit belongs to this layer, not to
 * @flags: these two wrappers are the only places that choose between legacy
 * handle arrays and drm_loonggpu_sync descriptors. */
int loonggpu_drm_vm_bind(int fd, uint32_t vm_id, uint32_t flags,
			 const struct drm_loonggpu_vm_bind_op *ops,
			 uint32_t op_count,
			 const uint32_t *in_syncobjs, uint32_t in_count,
			 const uint32_t *out_syncobjs, uint32_t out_count);

/* Async VM_BIND variant. On success @op_id names the request until its
 * PTE-write completion boundary. A zero result means the request used the
 * synchronous or fallback path. */
int loonggpu_drm_vm_bind_async(int fd, uint32_t vm_id, uint32_t flags,
			       const struct drm_loonggpu_vm_bind_op *ops,
			       uint32_t op_count,
			       const uint32_t *in_syncobjs, uint32_t in_count,
			       const uint32_t *out_syncobjs, uint32_t out_count,
			       uint64_t *op_id);
int loonggpu_drm_vm_bind_cancel(int fd, uint32_t vm_id, uint64_t op_id);

int loonggpu_drm_queue_create(int fd, uint32_t vm_id, uint32_t type,
			      uint32_t priority, uint32_t *queue_id);
int loonggpu_drm_queue_destroy(int fd, uint32_t queue_id);
int loonggpu_drm_exec(int fd, uint32_t queue_id,
		      const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
		      const uint32_t *in_syncobjs, uint32_t in_count,
		      const uint32_t *out_syncobjs, uint32_t out_count);
int loonggpu_drm_exec_scoped(int fd, uint32_t queue_id,
			     const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
			     const uint32_t *in_syncobjs, uint32_t in_count,
			     const uint32_t *out_syncobjs, uint32_t out_count,
			     const struct drm_loonggpu_exec_range *ranges,
			     uint32_t range_count);

/* Native binary/timeline descriptors. Counts are bounded by the kernel ABI;
 * callers must query LARGE_SYNC_INPUTS before using more than 16 inputs.
 * timeline inputs must already have been published. Caller serializes signals
 * to each timeline and uses increasing points. No WAIT_FOR_SUBMIT is implied. */
int loonggpu_drm_syncs_validate(const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                              const struct drm_loonggpu_sync *outputs, uint32_t out_count);
int loonggpu_drm_vm_bind_syncs(int fd, uint32_t vm_id, uint32_t flags,
                             const struct drm_loonggpu_vm_bind_op *ops, uint32_t op_count,
                             const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                             const struct drm_loonggpu_sync *outputs, uint32_t out_count);
int loonggpu_drm_exec_syncs(int fd, uint32_t queue_id, uint32_t exec_flags,
                          const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
                          const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                          const struct drm_loonggpu_sync *outputs, uint32_t out_count);
int loonggpu_drm_exec_syncs_scoped(int fd, uint32_t queue_id, uint32_t exec_flags,
				   const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
				   const struct drm_loonggpu_sync *inputs, uint32_t in_count,
				   const struct drm_loonggpu_sync *outputs, uint32_t out_count,
				   const struct drm_loonggpu_exec_range *ranges,
				   uint32_t range_count);

/*
 * One conversion point for every syncobj wait in the driver.
 *
 * The kernel's `drm_syncobj_wait.timeout_nsec` is an absolute
 * CLOCK_MONOTONIC deadline (include/uapi/drm/drm.h: "absolute timeout";
 * drm_timeout_abs_to_jiffies() in drivers/gpu/drm/drm_syncobj.c treats 0 or
 * a past absolute time as "poll" and clamps huge values).  libdrm passes the
 * field through unchanged, so callers keep giving a *relative* timeout in
 * nanoseconds and this helper turns it into the absolute form; passing the
 * relative value through directly made every wait expire immediately with
 * ETIME on LG200 hardware (HW-BRINGUP-LOG.md).
 *
 *   0          -> 0 (poll; the kernel's explicit non-blocking form)
 *   UINT64_MAX -> INT64_MAX (no timeout; the kernel clamps the jiffies)
 *   other      -> CLOCK_MONOTONIC now + timeout, clamped to INT64_MAX
 * A clock_gettime() failure degrades to a poll instead of blocking forever.
 */
int64_t loonggpu_drm_timeout_to_abs(uint64_t timeout_nsec);

/* syncobj helpers, so callers do not include xf86drm.h for the common cases */
int loonggpu_drm_syncobj_create(int fd, uint32_t *handle);
int loonggpu_drm_syncobj_destroy(int fd, uint32_t handle);
/* @timeout_nsec is relative; see loonggpu_drm_timeout_to_abs(). */
int loonggpu_drm_syncobj_wait(int fd, uint32_t handle, uint64_t timeout_nsec,
			      bool wait_all);

/* Wait and inspect the exact binary payload error, not just signaled status. */
int loonggpu_drm_syncobj_wait_checked(int fd, uint32_t handle, uint64_t timeout_nsec,
				      bool *terminal);
/* Nonblocking observation: function result is inspection errno; *status is
 * zero pending, positive success, negative payload error. Never conflate them. */
int loonggpu_drm_syncobj_status(int fd, uint32_t handle, int *status);
/* Register before publication on a fresh binary syncobj. flags=0 waits for
 * completion, not merely availability. The eventfd is owned by the caller. */
int loonggpu_drm_syncobj_eventfd(int fd, uint32_t handle, int event_fd);

#endif /* LOONGGPU_IOCTL_H */
