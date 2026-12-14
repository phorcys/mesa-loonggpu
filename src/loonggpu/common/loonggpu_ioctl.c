/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */
#include <errno.h>
#include <linux/sync_file.h>
#include <sys/ioctl.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <xf86drm.h>

#include "loonggpu_ioctl.h"

#ifdef HAVE_LIBDRM_LOONGGPU_V2
#include <loonggpu_v2.h>
#define v2_ioctl(fd, name, command, args) loonggpu_v2_##name(fd, args)
#else
static int loonggpu_v2_ioctl(int fd, unsigned long request, void *args)
{
	int ret;

	do {
		ret = ioctl(fd, request, args);
	} while (ret == -1 && errno == EINTR);
	return ret ? -errno : 0;
}
#define v2_ioctl(fd, name, command, args) loonggpu_v2_ioctl(fd, command, args)
#endif

static int loonggpu_ioctl(int fd, unsigned long request, void *arg)
{
	if (drmIoctl(fd, request, arg))
		return -errno;

	return 0;
}

int loonggpu_drm_query_param(int fd, uint64_t param, uint64_t *value)
{
	struct drm_loonggpu_device_query args = {
		.param = param,
	};
	int ret;

	ret = v2_ioctl(fd, device_query, DRM_IOCTL_LOONGGPU_DEVICE_QUERY, &args);
	if (ret)
		return ret;

	*value = args.value;

	return 0;
}

int loonggpu_drm_query(int fd, struct loonggpu_drm_info *info)
{
	struct loonggpu_drm_info result = {0};
	uint64_t value;
	int ret;

	ret = loonggpu_drm_query_param(fd, DRM_LOONGGPU_PARAM_FAMILY, &result.family);
	if (ret)
		return ret;
	ret = loonggpu_drm_query_param(fd, DRM_LOONGGPU_PARAM_NUM_CU, &value);
	if (ret)
		return ret;
	if (value > UINT32_MAX)
		return -EOVERFLOW;
	result.num_cu = (uint32_t)value;
	ret = loonggpu_drm_query_param(fd, DRM_LOONGGPU_PARAM_VA_BITS, &value);
	if (ret)
		return ret;
	if (value > UINT32_MAX)
		return -EOVERFLOW;
	result.va_bits = (uint32_t)value;
	ret = loonggpu_drm_query_param(fd, DRM_LOONGGPU_PARAM_GPU_PAGE_SIZE, &value);
	if (ret)
		return ret;
	if (value > UINT32_MAX)
		return -EOVERFLOW;
	result.gpu_page_size = (uint32_t)value;
	ret = loonggpu_drm_query_param(fd, DRM_LOONGGPU_PARAM_VRAM_SIZE, &result.vram_size);
	if (ret)
		return ret;
	ret = loonggpu_drm_query_param(fd, DRM_LOONGGPU_PARAM_GTT_SIZE, &result.gtt_size);
	if (ret)
		return ret;
	ret = loonggpu_drm_query_param(fd, DRM_LOONGGPU_PARAM_MAX_QUEUES, &value);
	if (ret)
		return ret;
	if (value > UINT32_MAX)
		return -EOVERFLOW;
	result.max_queues = (uint32_t)value;
	ret = loonggpu_drm_query_param(fd, DRM_LOONGGPU_PARAM_FEATURES, &result.features);
	if (ret)
		return ret;

	/* Only an unknown optional parameter is an old-kernel fallback. Preserve
	 * access, device-loss and allocation errors instead of hiding them. */
	ret = loonggpu_drm_query_param(fd, DRM_LOONGGPU_PARAM_MAX_VMS, &result.max_vms);
	if (ret && ret != -EINVAL)
		return ret;

	if (result.features & DRM_LOONGGPU_FEATURE_COMPUTE_QUEUE) {
		ret = loonggpu_drm_query_param(fd, DRM_LOONGGPU_PARAM_COMPUTE_MAX_PROCESSES,
					 &result.compute_max_processes);
		if (ret)
			return ret;
		ret = loonggpu_drm_query_param(fd, DRM_LOONGGPU_PARAM_COMPUTE_MAX_QUEUES_PER_VM,
					 &result.compute_max_queues_per_vm);
		if (ret)
			return ret;
		if (!result.compute_max_processes || !result.compute_max_queues_per_vm)
			return -EINVAL;
	}

	/* Only failure of the first query with EINVAL identifies a pre-target
	 * kernel. Never combine a partial new profile with legacy defaults.
	 */
	ret = loonggpu_drm_query_param(fd, DRM_LOONGGPU_PARAM_CHIP_ID, &result.chip_id);
	if (!ret) {
		result.has_target = true;
		ret = loonggpu_drm_query_param(fd, DRM_LOONGGPU_PARAM_CORE_GEN,
					       &result.core_gen);
		if (ret)
			return ret;
		ret = loonggpu_drm_query_param(fd, DRM_LOONGGPU_PARAM_COMMAND_ABI,
					       &result.command_abi);
		if (ret)
			return ret;
		ret = loonggpu_drm_query_param(fd, DRM_LOONGGPU_PARAM_SHADER_ABI,
					       &result.shader_abi);
		if (ret)
			return ret;
	} else if (ret == -EINVAL && result.family == DRM_LOONGGPU_FAMILY_LG200) {
		result.chip_id = DRM_LOONGGPU_CHIP_LG200;
		result.core_gen = DRM_LOONGGPU_CORE_LG200;
		result.command_abi = DRM_LOONGGPU_COMMAND_ABI_LG200_V1;
		result.shader_abi = DRM_LOONGGPU_SHADER_ABI_LG200_V1;
	} else if (ret != -EINVAL) {
		return ret;
	}

	*info = result;
	return 0;
}

int loonggpu_drm_query_timestamp(int fd, uint64_t *ticks)
{
	return loonggpu_drm_query_param(fd, DRM_LOONGGPU_PARAM_GPU_TIMESTAMP, ticks);
}

int loonggpu_drm_gem_create(int fd, uint64_t size, uint64_t flags,
			    uint32_t region_mask, uint32_t preferred_region,
			    uint64_t alignment, uint32_t *handle)
{
	struct drm_loonggpu_gem_create args = {
		.size = size,
		.alignment = alignment,
		.flags = flags,
		.region_mask = region_mask,
		.preferred_region = preferred_region,
	};
	int ret;

	ret = loonggpu_ioctl(fd, DRM_IOCTL_LOONGGPU_GEM_CREATE, &args);
	if (ret)
		return ret;

	*handle = args.handle;

	return 0;
}

int loonggpu_drm_gem_mmap_at(int fd, uint32_t handle, uint64_t size, int prot,
			     void *address, void **map)
{
	struct drm_loonggpu_gem_mmap args = {
		.handle = handle,
	};
	void *ptr;
	int ret;

	ret = loonggpu_ioctl(fd, DRM_IOCTL_LOONGGPU_GEM_MMAP, &args);
	if (ret)
		return ret;

	ptr = mmap(address, size, prot, MAP_SHARED | (address ? MAP_FIXED : 0),
		   fd, (off_t)args.offset);
	if (ptr == MAP_FAILED)
		return -errno;

	*map = ptr;

	return 0;
}

int loonggpu_drm_gem_mmap(int fd, uint32_t handle, uint64_t size, int prot,
			  void **map)
{
	return loonggpu_drm_gem_mmap_at(fd, handle, size, prot, NULL, map);
}

int loonggpu_drm_gem_close(int fd, uint32_t handle)
{
	struct drm_gem_close args = {
		.handle = handle,
	};

	return loonggpu_ioctl(fd, DRM_IOCTL_GEM_CLOSE, &args);
}

int loonggpu_drm_vm_create(int fd, uint64_t flags, uint32_t *vm_id,
			   uint64_t *va_gpu_base, uint64_t *va_size)
{
	struct drm_loonggpu_vm_create args = {
		.flags = flags,
	};
	int ret;

	ret = v2_ioctl(fd, vm_create, DRM_IOCTL_LOONGGPU_VM_CREATE, &args);
	if (ret)
		return ret;

	*vm_id = args.vm_id;
	*va_gpu_base = args.va_gpu_base;
	*va_size = args.va_size;

	return 0;
}

int loonggpu_drm_vm_destroy(int fd, uint32_t vm_id)
{
	struct drm_loonggpu_vm_destroy args = {
		.vm_id = vm_id,
	};

	return v2_ioctl(fd, vm_destroy, DRM_IOCTL_LOONGGPU_VM_DESTROY, &args);
}

int loonggpu_drm_vm_query(int fd, uint32_t vm_id,
			  struct loonggpu_drm_vm_status *status)
{
	struct drm_loonggpu_vm_query args = {
		.vm_id = vm_id,
	};
	int ret;

	if (!status)
		return -EINVAL;
	ret = v2_ioctl(fd, vm_query, DRM_IOCTL_LOONGGPU_VM_QUERY, &args);
	if (ret)
		return ret;
	*status = (struct loonggpu_drm_vm_status){
		.state = args.state,
		.reason = args.reason,
		.last_error = args.last_error,
		.last_op_id = args.last_op_id,
	};
	return 0;
}

/*
 * One conversion point for a VM_BIND request: the two sync-array flavours differ
 * only in the DRM_LOONGGPU_SUBMIT_SYNCS bit and in what the two pointers
 * address.  Request-level @flags stay the caller's, so an asynchronous request
 * is a per-request decision and never a mode this layer selects.
 */
static int loonggpu_drm_vm_bind_ioctl(int fd, uint32_t vm_id, uint32_t flags,
                                      bool descriptors,
                                      const struct drm_loonggpu_vm_bind_op *ops,
                                      uint32_t op_count,
                                      uint64_t in_syncobjs, uint32_t in_count,
	uint64_t out_syncobjs, uint32_t out_count)
{
	struct drm_loonggpu_vm_bind args = {
		.vm_id = vm_id,
		.flags = flags |
			(descriptors ? (uint32_t)DRM_LOONGGPU_SUBMIT_SYNCS : 0u),
		.ops = (uint64_t)(uintptr_t)ops,
		.op_count = op_count,
		.in_syncobjs = in_syncobjs,
		.in_syncobj_count = in_count,
		.out_syncobjs = out_syncobjs,
		.out_syncobj_count = out_count,
	};

	if (op_count && !ops)
		return -EINVAL;
	return v2_ioctl(fd, vm_bind, DRM_IOCTL_LOONGGPU_VM_BIND, &args);
}

int loonggpu_drm_vm_bind(int fd, uint32_t vm_id, uint32_t flags,
			 const struct drm_loonggpu_vm_bind_op *ops,
			 uint32_t op_count,
			 const uint32_t *in_syncobjs, uint32_t in_count,
			 const uint32_t *out_syncobjs, uint32_t out_count)
{
	return loonggpu_drm_vm_bind_ioctl(fd, vm_id, flags, false, ops, op_count,
	                                  (uint64_t)(uintptr_t)in_syncobjs, in_count,
	                                  (uint64_t)(uintptr_t)out_syncobjs, out_count);
}

int loonggpu_drm_vm_bind_async(int fd, uint32_t vm_id, uint32_t flags,
			       const struct drm_loonggpu_vm_bind_op *ops,
			       uint32_t op_count,
			       const uint32_t *in_syncobjs, uint32_t in_count,
			       const uint32_t *out_syncobjs, uint32_t out_count,
			       uint64_t *op_id)
{
	struct drm_loonggpu_vm_bind2 args = {
		.vm_id = vm_id,
		.flags = flags | DRM_LOONGGPU_VM_BIND_ASYNC,
		.ops = (uint64_t)(uintptr_t)ops,
		.op_count = op_count,
		.in_syncobjs = (uint64_t)(uintptr_t)in_syncobjs,
		.in_syncobj_count = in_count,
		.out_syncobj_count = out_count,
		.out_syncobjs = (uint64_t)(uintptr_t)out_syncobjs,
	};

	if (op_count && !ops)
		return -EINVAL;
	int ret = v2_ioctl(fd, vm_bind2, DRM_IOCTL_LOONGGPU_VM_BIND2, &args);
	if (!ret && op_id)
		*op_id = args.op_id;
	return ret;
}

int loonggpu_drm_vm_bind_cancel(int fd, uint32_t vm_id, uint64_t op_id)
{
	struct drm_loonggpu_vm_bind_cancel args = {
		.vm_id = vm_id,
		.op_id = op_id,
	};

	return v2_ioctl(fd, vm_bind_cancel, DRM_IOCTL_LOONGGPU_VM_BIND_CANCEL, &args);
}

int loonggpu_drm_queue_create(int fd, uint32_t vm_id, uint32_t type,
			      uint32_t priority, uint32_t *queue_id)
{
	struct drm_loonggpu_queue_create args = {
		.vm_id = vm_id,
		.type = type,
		.priority = priority,
	};
	int ret;

	ret = loonggpu_ioctl(fd, DRM_IOCTL_LOONGGPU_QUEUE_CREATE, &args);
	if (ret)
		return ret;

	*queue_id = args.queue_id;

	return 0;
}

int loonggpu_drm_queue_destroy(int fd, uint32_t queue_id)
{
	struct drm_loonggpu_queue_destroy args = {
		.queue_id = queue_id,
	};

	return loonggpu_ioctl(fd, DRM_IOCTL_LOONGGPU_QUEUE_DESTROY, &args);
}

/* The EXEC counterpart of loonggpu_drm_vm_bind_ioctl(): one place that turns a
 * sync set into either the legacy handle arrays or drm_loonggpu_sync
 * descriptors and request flags. */
static int loonggpu_drm_exec_ioctl(int fd, uint32_t queue_id, uint32_t flags,
                                   const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
                                   uint64_t in_syncobjs, uint32_t in_count,
                                   uint64_t out_syncobjs, uint32_t out_count,
                                   const struct drm_loonggpu_exec_range *ranges,
                                   uint32_t range_count)
{
	struct drm_loonggpu_exec_va_scope scope = {
		.base = { .name = DRM_LOONGGPU_EXEC_EXT_VA_SCOPE },
		.ranges = (uint64_t)(uintptr_t)ranges,
		.range_count = range_count,
	};
	struct drm_loonggpu_exec args = {
		.queue_id = queue_id,
		.flags = flags,
		.ibs = (uint64_t)(uintptr_t)ibs,
		.ib_count = ib_count,
		.in_syncobjs = in_syncobjs,
		.in_syncobj_count = in_count,
		.out_syncobjs = out_syncobjs,
		.out_syncobj_count = out_count,
		.extensions = ranges ? (uint64_t)(uintptr_t)&scope : 0,
	};

	if ((ib_count && !ibs) || (range_count && !ranges) ||
	    range_count > DRM_LOONGGPU_EXEC_SCOPE_MAX_RANGES)
		return -EINVAL;
	/*
	 * Order CPU stores to command/descriptor storage before handing the work
	 * to the kernel. This CPU barrier is not a portable cache-clean primitive
	 * or a GPU cache dependency. KMD DMA handoff and foreign exporter START/END
	 * remain separate obligations; successful fence observation alone cannot
	 * replace those operations.
	 */
	__sync_synchronize();

	return v2_ioctl(fd, exec, DRM_IOCTL_LOONGGPU_EXEC, &args);
}

int loonggpu_drm_exec(int fd, uint32_t queue_id,
		      const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
		      const uint32_t *in_syncobjs, uint32_t in_count,
		      const uint32_t *out_syncobjs, uint32_t out_count)
{
	return loonggpu_drm_exec_ioctl(fd, queue_id, 0, ibs, ib_count,
	                               (uint64_t)(uintptr_t)in_syncobjs, in_count,
                               (uint64_t)(uintptr_t)out_syncobjs, out_count,
                               NULL, 0);
}

int loonggpu_drm_exec_scoped(int fd, uint32_t queue_id,
			     const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
			     const uint32_t *in_syncobjs, uint32_t in_count,
			     const uint32_t *out_syncobjs, uint32_t out_count,
			     const struct drm_loonggpu_exec_range *ranges,
			     uint32_t range_count)
{
	if (!ranges || !range_count || range_count > DRM_LOONGGPU_EXEC_SCOPE_MAX_RANGES)
		return -EINVAL;
	return loonggpu_drm_exec_ioctl(fd, queue_id, 0, ibs, ib_count,
	                               (uint64_t)(uintptr_t)in_syncobjs, in_count,
	                               (uint64_t)(uintptr_t)out_syncobjs, out_count,
	                               ranges, range_count);
}

int loonggpu_drm_syncs_validate(const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                              const struct drm_loonggpu_sync *outputs, uint32_t out_count)
{
	if (in_count > DRM_LOONGGPU_MAX_SYNC_INPUTS || out_count > 16 ||
	    (in_count && !inputs) || (out_count && !outputs))
		return -EINVAL;
	for (unsigned set = 0; set < 2; set++) {
		const struct drm_loonggpu_sync *syncs = set ? outputs : inputs;
		uint32_t count = set ? out_count : in_count;

		for (uint32_t i = 0; i < count; i++) {
			if (!syncs[i].handle ||
			    (syncs[i].flags & ~DRM_LOONGGPU_SYNC_TIMELINE) ||
			    (!!syncs[i].point != !!(syncs[i].flags & DRM_LOONGGPU_SYNC_TIMELINE)))
				return -EINVAL;
			/* Distinct handles aliasing one syncobj are checked by the kernel. */
			for (uint32_t j = 0; set && j < i; j++)
				if (syncs[i].handle == syncs[j].handle)
					return -EINVAL;
		}
	}
	return 0;
}

int loonggpu_drm_vm_bind_syncs(int fd, uint32_t vm_id, uint32_t flags,
                             const struct drm_loonggpu_vm_bind_op *ops, uint32_t op_count,
                             const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                             const struct drm_loonggpu_sync *outputs, uint32_t out_count)
{
	int ret = loonggpu_drm_syncs_validate(inputs, in_count, outputs, out_count);

	if (ret)
		return ret;
	return loonggpu_drm_vm_bind_ioctl(fd, vm_id, flags, true, ops, op_count,
	                                  (uint64_t)(uintptr_t)inputs, in_count,
	                                  (uint64_t)(uintptr_t)outputs, out_count);
}

int loonggpu_drm_exec_syncs(int fd, uint32_t queue_id, uint32_t exec_flags,
                          const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
                          const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                          const struct drm_loonggpu_sync *outputs, uint32_t out_count)
{
	int ret = loonggpu_drm_syncs_validate(inputs, in_count, outputs, out_count);

	if (ret)
		return ret;
	uint32_t flags = DRM_LOONGGPU_SUBMIT_SYNCS | exec_flags;
	return loonggpu_drm_exec_ioctl(fd, queue_id, flags, ibs, ib_count,
	                               (uint64_t)(uintptr_t)inputs, in_count,
                               (uint64_t)(uintptr_t)outputs, out_count,
                               NULL, 0);
}

int loonggpu_drm_exec_syncs_scoped(int fd, uint32_t queue_id, uint32_t exec_flags,
				   const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
				   const struct drm_loonggpu_sync *inputs, uint32_t in_count,
				   const struct drm_loonggpu_sync *outputs, uint32_t out_count,
				   const struct drm_loonggpu_exec_range *ranges,
				   uint32_t range_count)
{
	int ret;

	if (!ranges || !range_count || range_count > DRM_LOONGGPU_EXEC_SCOPE_MAX_RANGES)
		return -EINVAL;
	ret = loonggpu_drm_syncs_validate(inputs, in_count, outputs, out_count);
	if (ret || (ib_count && !ibs))
		return ret ? ret : -EINVAL;
	uint32_t flags = DRM_LOONGGPU_SUBMIT_SYNCS | exec_flags;
	return loonggpu_drm_exec_ioctl(fd, queue_id, flags, ibs, ib_count,
	                               (uint64_t)(uintptr_t)inputs, in_count,
                               (uint64_t)(uintptr_t)outputs, out_count,
                               ranges, range_count);
}

int loonggpu_drm_syncobj_create(int fd, uint32_t *handle)
{
	if (drmSyncobjCreate(fd, 0, handle))
		return -errno;

	return 0;
}

int loonggpu_drm_syncobj_destroy(int fd, uint32_t handle)
{
	if (drmSyncobjDestroy(fd, handle))
		return -errno;

	return 0;
}

/*
 * The kernel reads drm_syncobj_wait.timeout_nsec as an absolute CLOCK_MONOTONIC
 * deadline ("absolute timeout" in include/uapi/drm/drm.h;
 * drm_timeout_abs_to_jiffies() in drivers/gpu/drm/drm_syncobj.c treats 0 or any
 * absolute time not in the future as "poll" and clamps very large values).
 * libdrm's drmSyncobjWait() passes the field through unchanged, so the
 * relative timeout the driver API takes must be converted here - otherwise
 * every wait looks like an expired deadline and returns ETIME immediately
 * (measured on LG200; see analysis/lg200-joint-refactor/HW-BRINGUP-LOG.md).
 */
int64_t loonggpu_drm_timeout_to_abs(uint64_t timeout_nsec)
{
	struct timespec now;
	uint64_t now_nsec, deadline;

	/* Relative 0 means "check once", not "the deadline is the epoch". */
	if (timeout_nsec == 0)
		return 0;

	/* No timeout: the kernel clamps the resulting jiffies to a finite wait. */
	if (timeout_nsec == UINT64_MAX)
		return INT64_MAX;

	if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
		return 0;

	now_nsec = (uint64_t)now.tv_sec * 1000000000ull +
		   (uint64_t)now.tv_nsec;
	if (now_nsec > (uint64_t)INT64_MAX ||
	    timeout_nsec > (uint64_t)INT64_MAX - now_nsec)
		return INT64_MAX;

	deadline = now_nsec + timeout_nsec;
	/* A deadline at or before now has already expired: poll. */
	if (deadline <= now_nsec)
		return 0;

	return (int64_t)deadline;
}

int loonggpu_drm_syncobj_wait(int fd, uint32_t handle, uint64_t timeout_nsec,
			      bool wait_all)
{
	uint32_t first_signaled;
	unsigned flags = wait_all ? DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL : 0;

	if (drmSyncobjWait(fd, &handle, 1,
			   loonggpu_drm_timeout_to_abs(timeout_nsec), flags,
			   &first_signaled))
		return -errno;

	return 0;
}

/* A signaled syncobj can carry an error; SYNC_IOC_FILE_INFO exposes that payload. */
int loonggpu_drm_syncobj_status(int fd, uint32_t handle, int *status)
{
#ifdef HAVE_LIBDRM_LOONGGPU_V2
	return loonggpu_v2_syncobj_status(fd, handle, status);
#else
	struct sync_file_info info = {0};
	int sync_fd, ret;

	if (!status)
		return -EINVAL;
	if (drmSyncobjExportSyncFile(fd, handle, &sync_fd))
		return -errno;
	ret = ioctl(sync_fd, SYNC_IOC_FILE_INFO, &info) ? -errno : 0;
	if (!ret)
		*status = info.status;
	close(sync_fd);
	return ret;
#endif
}

int loonggpu_drm_syncobj_wait_checked(int fd, uint32_t handle, uint64_t timeout_nsec,
				      bool *terminal)
{
	int status, ret = loonggpu_drm_syncobj_wait(fd, handle, timeout_nsec, true);

	if (terminal)
		*terminal = false;
	if (ret)
		return ret;
	ret = loonggpu_drm_syncobj_status(fd, handle, &status);
	if (!ret && terminal)
		*terminal = status != 0;
	return ret ? ret : status > 0 ? 0 : status < 0 ? status : -EAGAIN;
}

int loonggpu_drm_syncobj_eventfd(int fd, uint32_t handle, int event_fd)
{
	struct drm_syncobj_eventfd args = {.handle = handle, .fd = event_fd};

	return loonggpu_ioctl(fd, DRM_IOCTL_SYNCOBJ_EVENTFD, &args);
}
