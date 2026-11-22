/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */
#include <stdio.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "loonggpu_vk_device.h"

#define LOONGGPU_PCI_VENDOR_ID	0x0014

VkResult loonggpu_vk_device_create(struct loonggpu_winsys *ws,
				   uint32_t queue_priority,
				   struct loonggpu_vk_device **out)
{
	struct loonggpu_vk_device *dev;
	VkResult result;
	int ret;
	*out = NULL;

	dev = calloc(1, sizeof(*dev));
	if (!dev)
		return VK_ERROR_OUT_OF_HOST_MEMORY;

	dev->ws = ws;
	dev->queue_priority = queue_priority;
	pthread_mutex_init(&dev->submit_lock, NULL);
	dev->submissions = NULL;

	ret = loonggpu_winsys_queue_create(ws, DRM_LOONGGPU_QUEUE_GFX,
						       queue_priority, &dev->gfx_queue);
	if (ret)
		goto err_free;

	if (loonggpu_winsys_info(ws)->features & DRM_LOONGGPU_FEATURE_XDMA_QUEUE) {
		ret = loonggpu_winsys_queue_create(ws, DRM_LOONGGPU_QUEUE_XDMA,
		                                  queue_priority, &dev->xdma_queue);
		if (ret)
			goto err_gfx;
	}
	/* The 2D ring fills scanout-sized attachments at engine speed; without it
	 * the CPU path stays as the fallback. */
	if (loonggpu_winsys_info(ws)->features & DRM_LOONGGPU_FEATURE_BPIPE_QUEUE) {
		ret = loonggpu_winsys_queue_create(ws, DRM_LOONGGPU_QUEUE_BPIPE,
		                                  queue_priority, &dev->bpipe_queue);
		if (ret)
			goto err_xdma;
	}

	*out = dev;

	return VK_SUCCESS;

err_xdma:
	if (dev->xdma_queue)
		loonggpu_winsys_queue_destroy(ws, dev->xdma_queue);
err_gfx:
	loonggpu_winsys_queue_destroy(ws, dev->gfx_queue);
err_free:
	result = loonggpu_vk_memory_result(dev, ret, VK_ERROR_OUT_OF_DEVICE_MEMORY);
	pthread_mutex_destroy(&dev->submit_lock);
	free(dev);

	return result;
}

void loonggpu_vk_device_destroy(struct loonggpu_vk_device *dev)
{
	if (!dev)
		return;

	/* Nothing may still reference a queue when the device goes away. */
	loonggpu_vk_device_wait_all(dev);
	loonggpu_vk_device_discard_submissions(dev);

	if (dev->bpipe_queue)
		loonggpu_winsys_queue_destroy(dev->ws, dev->bpipe_queue);
	if (dev->xdma_queue)
		loonggpu_winsys_queue_destroy(dev->ws, dev->xdma_queue);
	if (dev->compute_queue)
		loonggpu_winsys_queue_destroy(dev->ws, dev->compute_queue);
	loonggpu_winsys_queue_destroy(dev->ws, dev->gfx_queue);
	pthread_mutex_destroy(&dev->submit_lock);
	free(dev);
}

void loonggpu_vk_fill_properties(const struct loonggpu_drm_info *info,
				 VkPhysicalDeviceProperties *props)
{
	uint32_t api = VK_MAKE_API_VERSION(0, 1, 3, 0);

	memset(props, 0, sizeof(*props));
	props->apiVersion = api;
	props->driverVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
	props->vendorID = LOONGGPU_PCI_VENDOR_ID;
	props->deviceID = 0x7a35;
	props->deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
	snprintf(props->deviceName, sizeof(props->deviceName),
		 "LoongGPU LG200 (%u CU)", info->num_cu);
	/* Same derivation as the ICD: an identity, not a zeroed placeholder. */
	loonggpu_winsys_uuid(props->pipelineCacheUUID, "loonggpu-pipeline-cache",
			     info);

	loonggpu_vk_fill_compute_limits(info, &props->limits);

	/* What the vertex path can actually encode: 32 attribute locations, 8
	 * vertex streams, 14-bit stride/offset fields.  Reporting zero here (the
	 * memset above) tells applications they may not use attributes at all. */
	props->limits.maxVertexInputAttributes = 32;
	props->limits.maxVertexInputBindings = LOONGGPU_VERTEX_BINDINGS;
	props->limits.maxVertexInputBindingStride = 2047;
	props->limits.maxVertexInputAttributeOffset = 2047;
	props->limits.maxComputeWorkGroupCount[0] = 65535;
	props->limits.maxComputeWorkGroupCount[1] = 65535;
	props->limits.maxComputeWorkGroupCount[2] = 65535;
	props->limits.maxComputeWorkGroupInvocations = 1024;
	props->limits.maxComputeWorkGroupSize[0] = 1024;
	props->limits.maxComputeWorkGroupSize[1] = 1024;
	props->limits.maxComputeWorkGroupSize[2] = 64;
	props->limits.maxPerStageDescriptorStorageBuffers = 64;
	props->limits.maxPerStageResources = 128;
	props->limits.maxStorageBufferRange = 1u << 30;
	props->limits.minStorageBufferOffsetAlignment = info->gpu_page_size;
	props->limits.minUniformBufferOffsetAlignment = 64;
}

void loonggpu_vk_fill_compute_limits(const struct loonggpu_drm_info *info,
				     VkPhysicalDeviceLimits *limits)
{
	/* The page size is the only alignment the hardware enforces; the rest is
	 * what this driver can back today. */
	limits->minMemoryMapAlignment = info->gpu_page_size;
	limits->minTexelBufferOffsetAlignment = info->gpu_page_size;
	limits->maxMemoryAllocationCount = 4096;
	limits->bufferImageGranularity = info->gpu_page_size;
	limits->maxStorageBufferRange = 1u << 30;
}

VkResult loonggpu_vk_device_wait_idle(struct loonggpu_vk_device *dev)
{
	loonggpu_vk_device_wait_all(dev);

	/* A bounded retirement wait can leave a tracked job behind.  Returning
	 * success in that case would report an idle device while its managed owner
	 * still holds GPU-visible resources. */
	pthread_mutex_lock(&dev->submit_lock);
	bool pending = dev->submissions != NULL;
	pthread_mutex_unlock(&dev->submit_lock);
	if (pending)
		return VK_TIMEOUT;
	if (loonggpu_winsys_error(dev->ws))
		return VK_ERROR_DEVICE_LOST;

	return VK_SUCCESS;
}
