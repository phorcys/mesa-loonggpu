/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * GPU buffers for the Vulkan stack: one winsys BO, one VM address, one CPU
 * mapping.  The address comes from the winsys reservation allocator, so no two
 * allocations in a VM can collide.
 */
#include <errno.h>
#include <inttypes.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "loonggpu_vk_device.h"
#include "util/u_atomic.h"

uint64_t loonggpu_vk_memory_report_next_id(void)
{
	static uint64_t id;

	/* Odd IDs are reserved for Linux dma-buf inodes. */
	return p_atomic_add_return(&id, 2);
}

/* This is allocation/operation policy, not a generic errno table.  The common
 * winsys already separates admission errors, a dead VM and device loss; this
 * boundary only chooses the Vulkan result:
 *
 *  - a sticky device loss wins even if the latest allocation returned ENOMEM;
 *  - ENOMEM/ENOSPC keep their caller-supplied host/device meaning;
 *  - device-level I/O failure is the only class that becomes DEVICE_LOST;
 *  - a dead VM is a stable VM error: VK_ERROR_UNKNOWN, no sticky loss, so
 *    later BO allocation does not turn a VM failure into a lost device;
 *  - -ETIMEDOUT from a single ioctl is an operation/admission outcome, not a
 *    device wedge (the kernel owns TDR/health).
 */
VkResult loonggpu_vk_vm_failure_result(
	const struct loonggpu_vm_failure *failure)
{
	if (!failure)
		return VK_ERROR_UNKNOWN;

	/* A VM-local terminal state is deliberately distinct from device loss.
	 * Keep the switch exhaustive so a new kernel reason cannot silently gain a
	 * different Vulkan meaning without changing this contract. */
	switch (failure->reason) {
	case DRM_LOONGGPU_VM_DEAD_NONE:
	case DRM_LOONGGPU_VM_DEAD_FAULT:
	case DRM_LOONGGPU_VM_DEAD_ROLLBACK:
	case DRM_LOONGGPU_VM_DEAD_RETIREMENT:
	case DRM_LOONGGPU_VM_DEAD_SHUTDOWN:
	case DRM_LOONGGPU_VM_DEAD_EXPLICIT:
	default:
		return VK_ERROR_UNKNOWN;
	}
}

VkResult loonggpu_vk_memory_result(struct loonggpu_vk_device *dev, int error,
                                  VkResult out_of_memory)
{
	enum loonggpu_error_class error_class;

	if (loonggpu_winsys_error(dev->ws))
		return VK_ERROR_DEVICE_LOST;
	if (!error)
		return VK_SUCCESS;
	if (error == -ENOMEM)
		return out_of_memory;
	if (error == -ENOSPC)
		return VK_ERROR_OUT_OF_DEVICE_MEMORY;
	error_class = loonggpu_winsys_classify_error(
		dev->ws, error, LOONGGPU_ERROR_ADMISSION_CHANNEL);
	switch (error_class) {
	case LOONGGPU_ERROR_CLASS_DEVICE_LOST:
		loonggpu_winsys_set_error(dev->ws, error);
		return VK_ERROR_DEVICE_LOST;
	case LOONGGPU_ERROR_CLASS_VM_DEAD: {
		struct loonggpu_vm_failure failure;
		VkResult result = VK_ERROR_UNKNOWN;

		/* Classification already performed the VM_QUERY outside ws->lock.  The
		 * accessor only copies the first snapshot, so this boundary can consume
		 * it without issuing another ioctl or taking a job lock. */
		if (loonggpu_winsys_vm_failure(dev->ws, &failure)) {
			result = loonggpu_vk_vm_failure_result(&failure);
			if (getenv("LOONGGPU_DEBUG")) {
				fprintf(stderr,
					"loonggpu: Vulkan VM failure state=%u reason=%d "
					"error=%d op=%" PRIu64 " -> VkResult=%d\n",
					failure.state, failure.reason, failure.last_error,
					failure.last_op_id, result);
			}
		}
		return result;
	}
	case LOONGGPU_ERROR_CLASS_RETRY:
	default:
		/* Admission, operation and exhausted-retry statuses are exact
		 * errors for this call; none of them is device loss. */
		return VK_ERROR_UNKNOWN;
	}
}

VkResult loonggpu_vk_bo_create(struct loonggpu_vk_device *dev, uint64_t size,
			       uint64_t flags, struct loonggpu_vk_bo **out)
{
	struct loonggpu_vk_bo *bo;
	int ret = 0;
	const char *operation = "allocate host wrapper";
	VkResult result;

	*out = NULL;
	result = loonggpu_vk_memory_result(dev, 0, VK_ERROR_OUT_OF_HOST_MEMORY);
	if (result != VK_SUCCESS)
		goto err_report;
	bo = calloc(1, sizeof(*bo));
	if (!bo) {
		result = loonggpu_vk_memory_result(dev, -ENOMEM, VK_ERROR_OUT_OF_HOST_MEMORY);
		goto err_report;
	}

	bo->refcount = 1;
	bo->va = UINT64_MAX;
	bo->size = size;
	operation = "create GEM";
	bo->bo = loonggpu_winsys_bo_create(dev->ws, size, flags);
	if (!bo->bo) {
		ret = -errno;
		result = loonggpu_vk_memory_result(dev, ret, VK_ERROR_OUT_OF_HOST_MEMORY);
		goto err_free;
	}

	operation = "allocate VA";
	bo->va = loonggpu_winsys_va_alloc(dev->ws, size);
	if (bo->va == UINT64_MAX) {
		ret = -errno;
		result = loonggpu_vk_memory_result(dev, ret, VK_ERROR_OUT_OF_HOST_MEMORY);
		goto err_bo;
	}

	operation = "bind VA";
	ret = loonggpu_winsys_bind_managed(
		dev->ws, bo->bo, 0,
		(struct loonggpu_resource_view) {
			.va = bo->va,
			.token = loonggpu_winsys_va_token(dev->ws, bo->va),
		});
	result = loonggpu_vk_memory_result(dev, ret, VK_ERROR_OUT_OF_HOST_MEMORY);
	if (result != VK_SUCCESS)
		goto err_bo;

	operation = "map GEM";
	ret = loonggpu_winsys_bo_map(dev->ws, bo->bo, &bo->map);
	result = loonggpu_vk_memory_result(dev, ret, VK_ERROR_OUT_OF_HOST_MEMORY);
	if (result != VK_SUCCESS)
		goto err_bo;

	/*
	 * Descriptor bases, kernel entries and kernarg pointers must be the GPU
	 * address, not the client VA: the v2 kernel translates client VA v to
	 * va_gpu_base + v, so a descriptor built from @va would point at an
	 * unmapped address (the real-mode symptom was base 0x0).  EXEC's IB
	 * address deliberately stays the client VA: the kernel adds the base.
	 */
	bo->gpu_va = loonggpu_winsys_gpu_va(dev->ws, bo->va);

	*out = bo;
	if (dev->report_memory) {
		bo->memory_report_id = loonggpu_vk_memory_report_next_id();
		dev->report_memory(dev->memory_report_data,
				   VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_ALLOCATE_EXT,
				   bo->memory_report_id, bo->bo->allocated_size,
				   bo->bo->heap);
	}

	return VK_SUCCESS;

err_bo:
	if (bo->va != UINT64_MAX)
		loonggpu_winsys_va_free(dev->ws, bo->va, size);
	loonggpu_winsys_bo_destroy(dev->ws, bo->bo);
err_free:
	free(bo);

err_report:
	if (getenv("LOONGGPU_DEBUG"))
		fprintf(stderr, "loonggpu: BO %s size=%" PRIu64 ": errno=%d result=%d\n",
		        operation, size, ret, result);
	if (dev->report_memory) {
		const uint32_t heap =
			flags & (DRM_LOONGGPU_GEM_CREATE_DEVICE_LOCAL |
			         DRM_LOONGGPU_GEM_CREATE_SCANOUT) ?
			LOONGGPU_HEAP_VRAM : LOONGGPU_HEAP_GTT;
		dev->report_memory(dev->memory_report_data,
				   VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_ALLOCATION_FAILED_EXT,
				   0, size, heap);
	}

	/* Cleanup may discover a failed MAP/UNMAP. Never hide it behind OOM. */
	return loonggpu_winsys_error(dev->ws) ? VK_ERROR_DEVICE_LOST : result;
}


/* True when no submission, CPU lease or retirement still owns @bo: the caller
 * may reuse its mapping and VA without a new BO or VM_BIND.  The check runs
 * under the winsys lock because submission owners mutate those counters there. */
bool loonggpu_vk_bo_idle(struct loonggpu_vk_bo *bo)
{
	return bo && bo->bo && loonggpu_winsys_bo_idle(bo->bo);
}

struct loonggpu_vk_bo *loonggpu_vk_bo_ref(struct loonggpu_vk_bo *bo)
{
	p_atomic_inc(&bo->refcount);
	return bo;
}

void loonggpu_vk_bo_destroy(struct loonggpu_vk_device *dev,
			    struct loonggpu_vk_bo *bo)
{
	if (!bo || !p_atomic_dec_zero(&bo->refcount))
		return;

	if (bo->memory_report_id)
		dev->report_memory(dev->memory_report_data,
				   VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_FREE_EXT,
				   bo->memory_report_id, 0, 0);

	loonggpu_winsys_bo_destroy(dev->ws, bo->bo);
	free(bo);
}
