/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Buffers.  A buffer is a size, a usage mask and a memory binding; the GPU
 * address is the memory's VM address plus the binding offset.  The kernel
 * requires page-aligned bindings, which is what the memory requirements
 * advertise.
 */
#include "loonggpu_private.h"

#include "loonggpu_entrypoints.h"

#include "vk_alloc.h"
#include "vk_buffer.h"
#include "vk_util.h"

static uint64_t buffer_alignment(struct loonggpu_device *device)
{
   return loonggpu_winsys_info(device->core->ws)->gpu_page_size;
}

/* Call after explicit application and queue waits. The lease handles local
 * BO hazards and imported memory cache maintenance. */
VkResult
loonggpu_buffer_cpu_begin(struct loonggpu_device *device,
                          const struct loonggpu_buffer *buffer, uint64_t offset,
                          uint64_t size, unsigned access, uint8_t **map,
                          struct loonggpu_cpu_lease **lease)
{
   struct loonggpu_device_memory *memory = buffer ? buffer->memory : NULL;
   if (!memory || !memory->bo || !memory->map || offset > buffer->size ||
       size > buffer->size - offset || buffer->offset > memory->vk.size ||
       offset > memory->vk.size - buffer->offset ||
       size > memory->vk.size - buffer->offset - offset)
      return vk_error(device, VK_ERROR_UNKNOWN);
   int ret;
   VkResult result;
   do {
      result = vk_device_check_status(&device->vk);
      if (result != VK_SUCCESS)
         return result;
      ret = loonggpu_winsys_bo_cpu_access_begin(device->core->ws, memory->bo,
         buffer->offset + offset, size,
         access | LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC,
         100000000, lease);
   } while (ret == -ETIME);
   if (ret) {
      result = vk_device_check_status(&device->vk);
      if (result != VK_SUCCESS)
         return result;
      return vk_error(device, ret == -ENOMEM ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_ERROR_UNKNOWN);
   }
   *map = (uint8_t *)memory->map + buffer->offset + offset;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateBuffer(VkDevice _device,
                      const VkBufferCreateInfo *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkBuffer *pBuffer)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   struct loonggpu_buffer *buffer;

   *pBuffer = VK_NULL_HANDLE;
   if (!pCreateInfo->size)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   if (device->vk.enabled_features.maintenance4 && pCreateInfo->size > LOONGGPU_MAX_BUFFER_SIZE)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   const VkExternalMemoryBufferCreateInfo *external =
      vk_find_struct_const(pCreateInfo->pNext, EXTERNAL_MEMORY_BUFFER_CREATE_INFO);
   if (external && (external->handleTypes & ~LOONGGPU_EXTERNAL_MEMORY_FD_TYPES))
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   buffer = vk_zalloc2(&device->vk.alloc, pAllocator, sizeof(*buffer), 8,
                       VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!buffer)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (pCreateInfo->flags & VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT) {
      const VkBufferOpaqueCaptureAddressCreateInfo *capture =
         vk_find_struct_const(pCreateInfo->pNext, BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO);
      uint64_t address = capture ? capture->opaqueCaptureAddress : 0;
      struct loonggpu_winsys *ws = device->core->ws;
      uint64_t va = loonggpu_winsys_va_alloc_replay(ws, pCreateInfo->size, address);
      if (va == UINT64_MAX) {
         const int error = errno;
         vk_free2(&device->vk.alloc, pAllocator, buffer);
         if (address && (error == EINVAL || error == ENOSPC))
            return vk_error(device, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
         return loonggpu_memory_api_result(
            loonggpu_vk_memory_result(device->core, -error, VK_ERROR_OUT_OF_DEVICE_MEMORY));
      }
      buffer->va = va;
      buffer->va_token = loonggpu_winsys_va_token(ws, va);
      buffer->capture_address = loonggpu_winsys_gpu_va(ws, va);
   }

   vk_object_base_init(&device->vk, &buffer->base, VK_OBJECT_TYPE_BUFFER);
   buffer->size = pCreateInfo->size;
   buffer->usage = vk_buffer_usage_flags(pCreateInfo);
   buffer->external_types = external ? external->handleTypes : 0;

   if (pCreateInfo->flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) {
      bool addressable = device->vk.enabled_features.bufferDeviceAddress &&
                         (buffer->usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
      VkResult result = loonggpu_sparse_create(device, buffer->size, addressable,
         pCreateInfo->flags & VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT,
         &buffer->va, &buffer->va_token, &buffer->gpu_va, &buffer->memory);
      if (result != VK_SUCCESS) {
         loonggpu_DestroyBuffer(_device, loonggpu_buffer_to_handle(buffer), pAllocator);
         return result;
      }
      buffer->sparse = true;
      if (addressable) {
         buffer->has_device_address = true;
         mtx_lock(&device->address_buffers_lock);
         list_addtail(&buffer->address_buffer_link, &device->address_buffers);
         mtx_unlock(&device->address_buffers_lock);
      }
   }
   *pBuffer = loonggpu_buffer_to_handle(buffer);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyBuffer(VkDevice _device, VkBuffer _buffer,
                       const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_buffer, buffer, _buffer);

   if (!buffer)
      return;

   if (buffer->has_device_address) {
      mtx_lock(&device->address_buffers_lock);
      list_del(&buffer->address_buffer_link);
      mtx_unlock(&device->address_buffers_lock);
   }

   if (buffer->va_token)
      loonggpu_winsys_va_free_token(device->core->ws, buffer->va,
                                     buffer->size, buffer->va_token);
   if (buffer->sparse)
      loonggpu_sparse_destroy(device, buffer->memory);
   vk_object_base_finish(&buffer->base);
   vk_free2(&device->vk.alloc, pAllocator, buffer);
}

static void
buffer_memory_requirements(struct loonggpu_device *device, VkDeviceSize size,
                           VkMemoryRequirements *requirements)
{
   *requirements = (VkMemoryRequirements) {
      .size = size,
      .alignment = buffer_alignment(device),
      .memoryTypeBits = LOONGGPU_MEMORY_TYPE_BITS,
   };
}

static void
buffer_memory_requirements2(struct loonggpu_device *device, VkDeviceSize size,
                            VkMemoryRequirements2 *requirements)
{
   buffer_memory_requirements(device, size, &requirements->memoryRequirements);
   VkMemoryDedicatedRequirements *dedicated =
      vk_find_struct(requirements->pNext, MEMORY_DEDICATED_REQUIREMENTS);
   if (dedicated) {
      dedicated->prefersDedicatedAllocation = VK_FALSE;
      dedicated->requiresDedicatedAllocation = VK_FALSE;
   }
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetBufferMemoryRequirements(VkDevice _device, VkBuffer _buffer,
                                     VkMemoryRequirements *pMemoryRequirements)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_buffer, buffer, _buffer);
   buffer_memory_requirements(device, buffer->sparse ? buffer->memory->vk.size : buffer->size,
                              pMemoryRequirements);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetDeviceBufferMemoryRequirements(VkDevice _device,
                                           const VkDeviceBufferMemoryRequirements *pInfo,
                                           VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   const VkBufferCreateInfo *create = pInfo ? pInfo->pCreateInfo : NULL;

   if (!create || !pMemoryRequirements)
      return;

   uint64_t size = create->size;
   if (create->flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT)
      size = ALIGN_POT(size, buffer_alignment(device));
   buffer_memory_requirements2(device, size, pMemoryRequirements);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetBufferMemoryRequirements2(VkDevice _device,
                                      const VkBufferMemoryRequirementsInfo2 *pInfo,
                                      VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_buffer, buffer, pInfo->buffer);
   buffer_memory_requirements2(device, buffer->sparse ? buffer->memory->vk.size : buffer->size,
                              pMemoryRequirements);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_BindBufferMemory(VkDevice _device, VkBuffer _buffer,
                          VkDeviceMemory _memory, VkDeviceSize memoryOffset)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_buffer, buffer, _buffer);
   VK_FROM_HANDLE(loonggpu_device_memory, memory, _memory);
   uint64_t align = buffer_alignment(device);
   int ret;
   VkResult result = vk_device_check_status(&device->vk);
   if (result != VK_SUCCESS)
      return loonggpu_memory_api_result(result);

   if (buffer->sparse)
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "sparse buffers require vkQueueBindSparse");

   if (buffer->memory) {
      /* Binding twice would leak the earlier VA allocation and leave the
       * winsys mapping of the old memory behind. */
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "buffer is already bound to memory");
   }

   if ((memory->vk.import_handle_type &&
        !(memory->vk.import_handle_type & buffer->external_types)) ||
       (memory->vk.export_handle_types & ~buffer->external_types) ||
       (memory->dedicated_buffer &&
        (memory->dedicated_buffer != _buffer || memoryOffset)) ||
       memory->dedicated_image)
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   if (memoryOffset & (align - 1))
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "binding offset 0x%llx is not page aligned",
                       (unsigned long long)memoryOffset);

   if (memoryOffset > memory->vk.size || buffer->size > memory->vk.size - memoryOffset)
      return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                       "binding exceeds the memory object");

   const bool has_device_address = device->vk.enabled_features.bufferDeviceAddress &&
      (buffer->usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) &&
      (memory->vk.alloc_flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT);
   struct loonggpu_winsys *ws = device->core->ws;
   uint64_t va = buffer->va;
   if (!buffer->va_token)
      va = has_device_address ?
         loonggpu_winsys_va_alloc_shader_address(ws, buffer->size) :
         loonggpu_winsys_va_alloc(ws, buffer->size);
   if (va == UINT64_MAX)
      return loonggpu_memory_api_result(
         loonggpu_vk_memory_result(device->core, -errno, VK_ERROR_OUT_OF_HOST_MEMORY));

   ret = loonggpu_winsys_bind_managed(
      device->core->ws, memory->bo, memoryOffset,
      (struct loonggpu_resource_view) {
         .va = va,
         .token = loonggpu_winsys_va_token(device->core->ws, va),
      });
   result = loonggpu_vk_memory_result(device->core, ret, VK_ERROR_OUT_OF_HOST_MEMORY);
   if (result != VK_SUCCESS) {
      /* Keep the Vulkan object unbound and release the caller reservation.
       * The winsys retains uncertain kernel failures until VM teardown. */
      if (!buffer->va_token)
         loonggpu_winsys_va_free(ws, va, buffer->size);
      return loonggpu_memory_api_result(result);
   }

   buffer->memory = memory;
   buffer->offset = memoryOffset;
   buffer->va = va;
   buffer->va_token = loonggpu_winsys_va_token(device->core->ws, va);
   buffer->gpu_va = loonggpu_winsys_gpu_va(device->core->ws, va);

   if (has_device_address) {
      buffer->has_device_address = true;
      mtx_lock(&device->address_buffers_lock);
      list_addtail(&buffer->address_buffer_link, &device->address_buffers);
      mtx_unlock(&device->address_buffers_lock);
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL
loonggpu_GetBufferDeviceAddress(UNUSED VkDevice _device, const VkBufferDeviceAddressInfo *pInfo)
{
   VK_FROM_HANDLE(loonggpu_buffer, buffer, pInfo->buffer);
   return buffer->has_device_address ? buffer->gpu_va : 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_BindBufferMemory2(VkDevice device, uint32_t bindInfoCount,
                           const VkBindBufferMemoryInfo *pBindInfos)
{
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      /* LG200's sole memory instance is device zero, including when an
       * explicit VkBindBufferMemoryDeviceGroupInfo selects it. */
      VkResult result = loonggpu_BindBufferMemory(
         device, pBindInfos[i].buffer, pBindInfos[i].memory,
         pBindInfos[i].memoryOffset);
      if (result != VK_SUCCESS)
         return result;
   }
   return VK_SUCCESS;
}
