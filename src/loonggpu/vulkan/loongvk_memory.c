/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loongvk_private.h"

#include "loongvk_entrypoints.h"

#include "util/os_time.h"
#include "util/u_math.h"
#include "vk_debug_utils.h"
#include "vk_log.h"

#include <inttypes.h>
#include <stdlib.h>
#include <unistd.h>

static void
loongvk_device_memory_emit_report(struct loongvk_device *device,
                                  struct loongvk_device_memory *memory,
                                  VkDeviceMemoryReportEventTypeEXT type)
{
   if (!device->vk.memory_reports)
      return;
   /* The underlying loonggpu BO object id is the stable memoryObjectId:
    * imports of the same dma-buf share one id (the library caches the BO
    * per GEM handle), which the CTS requires for ALLOCATE/IMPORT pairing.
    * Failed allocations may not have a BO. */
   const uint64_t id =
      memory->bo ? device->ws->bo_get_id(memory->bo) : 0;
   vk_emit_device_memory_report(&device->vk, type, id, memory->bo_size,
                                VK_OBJECT_TYPE_DEVICE_MEMORY,
                                (uint64_t)(uintptr_t)memory,
                                memory->heap_index);
}

static void
loongvk_device_memory_finish(struct loongvk_device *device,
                             struct loongvk_device_memory *memory,
                             const VkAllocationCallbacks *allocator)
{
   if (device->vk.memory_reports)
      loongvk_device_memory_emit_report(
         device, memory,
         memory->is_imported
            ? VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_UNIMPORT_EXT
            : VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_FREE_EXT);
   if (memory->map)
      device->ws->bo_unmap(memory->bo);
   device->ws->bo_destroy(memory->bo);

   if (memory->budget) {
      uint64_t old = atomic_fetch_sub_explicit(
         &memory->budget->used[memory->heap_index], memory->budget_size,
         memory_order_relaxed);
      assert(old >= memory->budget_size);
   }
   vk_device_memory_destroy(&device->vk, allocator, &memory->vk);
}

uint64_t
loongvk_resource_alignment(struct loongvk_device *device)
{
   const struct loong_winsys_info *info = device->ws->get_info(device->ws);
   uint64_t alignment = MAX2(info->min_alignment, UINT64_C(4096));
   return util_is_power_of_two_or_zero64(alignment) ? alignment : 4096;
}

bool
loongvk_memory_allocation_size(const struct loongvk_physical_device *pdev,
                               uint32_t memory_type_index,
                               uint64_t requested_size, uint64_t alignment,
                               uint64_t *allocation_size)
{
   if (!pdev || !allocation_size ||
       memory_type_index >= pdev->memory_type_count || !requested_size ||
       !alignment || (alignment & (alignment - 1)) ||
       requested_size > UINT64_MAX - (alignment - 1))
      return false;

   const uint32_t heap_index = pdev->memory_types[memory_type_index].heapIndex;
   if (heap_index >= pdev->memory_heap_count)
      return false;

   const uint64_t aligned_size =
      (requested_size + alignment - 1) & ~(alignment - 1);
   if (!aligned_size || aligned_size > pdev->memory_heaps[heap_index].size)
      return false;

   *allocation_size = aligned_size;
   return true;
}

VkResult
loongvk_resource_bind(struct loongvk_device *device,
                      struct loongvk_resource_binding *binding,
                      struct loongvk_device_memory *memory,
                      uint64_t memory_offset, uint64_t size)
{
   if (binding->va || !memory || memory_offset > memory->bo_size ||
       size > memory->bo_size - memory_offset)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   uint64_t alignment = loongvk_resource_alignment(device);
   int ret = device->ws->va_alloc(device->ws, size, alignment,
                                  &binding->va, &binding->address);
   if (ret)
      return vk_errorf(device, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "VA allocation failed: %s", strerror(-ret));

   ret = device->ws->bo_va_map(memory->bo, memory_offset, size,
                               binding->va,
                               LOONG_VA_READ | LOONG_VA_WRITE);
   if (ret) {
      device->ws->va_free(binding->va);
      memset(binding, 0, sizeof(*binding));
      return vk_errorf(device, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "BO mapping failed: %s", strerror(-ret));
   }

   binding->bo = memory->bo;
   binding->memory = memory;
   binding->memory_offset = memory_offset;
   binding->size = size;
   return VK_SUCCESS;
}

void
loongvk_resource_unbind(struct loongvk_device *device,
                        struct loongvk_resource_binding *binding)
{
   if (!binding->va)
      return;

   device->ws->bo_va_unmap(binding->bo, binding->memory_offset,
                           binding->size, binding->va);
   device->ws->va_free(binding->va);
   memset(binding, 0, sizeof(*binding));
}

VkResult
loongvk_resource_map(struct loongvk_device *device,
                     const struct loongvk_resource_binding *binding,
                     struct loongvk_cpu_map *map)
{
   if (!binding || !binding->bo || !map)
      return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);

   memset(map, 0, sizeof(*map));
   if (binding->memory && binding->memory->map) {
      map->base = binding->memory->map;
      return VK_SUCCESS;
   }

   int ret = device->ws->bo_map(binding->bo, &map->base);
   if (ret || !map->base) {
      map->base = NULL;
      return vk_errorf(device, VK_ERROR_DEVICE_LOST,
                       "internal resource map failed: %s",
                       strerror(ret ? -ret : EIO));
   }
   map->owned = true;
   return VK_SUCCESS;
}

void
loongvk_resource_unmap(struct loongvk_device *device,
                       const struct loongvk_resource_binding *binding,
                       struct loongvk_cpu_map *map)
{
   if (map && map->owned)
      device->ws->bo_unmap(binding->bo);
   if (map)
      memset(map, 0, sizeof(*map));
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_AllocateMemory(VkDevice device_handle,
                       const VkMemoryAllocateInfo *pAllocateInfo,
                       const VkAllocationCallbacks *pAllocator,
                       VkDeviceMemory *pMemory)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   struct loongvk_physical_device *pdev = loongvk_device_physical(device);
   if (pAllocateInfo->memoryTypeIndex >= pdev->memory_type_count)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   const VkMemoryAllocateFlagsInfo *flags_info =
      vk_find_struct_const(pAllocateInfo->pNext, MEMORY_ALLOCATE_FLAGS_INFO);
   const VkMemoryAllocateFlags allowed_flags =
      VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT |
      VK_MEMORY_ALLOCATE_DEVICE_MASK_BIT;
   if (flags_info &&
       ((flags_info->flags & ~allowed_flags) ||
        ((flags_info->flags & VK_MEMORY_ALLOCATE_DEVICE_MASK_BIT) &&
         flags_info->deviceMask != 1))) {
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
   }
   const VkMemoryOpaqueCaptureAddressAllocateInfo *capture_info =
      vk_find_struct_const(pAllocateInfo->pNext,
                           MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO);
   if (capture_info && capture_info->opaqueCaptureAddress)
      return vk_error(device, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);

   uint64_t alignment = loongvk_resource_alignment(device);
   uint64_t allocation_size;
   if (!loongvk_memory_allocation_size(
          pdev, pAllocateInfo->memoryTypeIndex, pAllocateInfo->allocationSize,
          alignment, &allocation_size))
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   struct loongvk_device_memory *memory =
      vk_device_memory_create(&device->vk, pAllocateInfo, pAllocator,
                              sizeof(*memory));
   if (!memory)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   memory->refcnt = 1;
   memory->allocator = pAllocator;
   memory->heap_index =
      pdev->memory_types[pAllocateInfo->memoryTypeIndex].heapIndex;

   const VkMemoryPriorityAllocateInfoEXT *priority_info =
      vk_find_struct_const(pAllocateInfo->pNext,
                           MEMORY_PRIORITY_ALLOCATE_INFO_EXT);
   if (priority_info)
      memory->priority = priority_info->priority;

   const VkImportMemoryFdInfoKHR *import_info =
      vk_find_struct_const(pAllocateInfo->pNext, IMPORT_MEMORY_FD_INFO_KHR);
   int ret;
   const bool importing = import_info && import_info->handleType;
   memory->is_imported = importing;

   if (importing) {
      if ((import_info->handleType !=
              VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT &&
           import_info->handleType !=
              VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT) ||
          import_info->fd < 0) {
         ret = -EINVAL;
         goto fail_memory;
      }

      ret = device->ws->bo_import(device->ws, LOONG_BO_HANDLE_FD,
                                  import_info->fd, &memory->bo,
                                  &memory->bo_size);
      if (!ret && memory->bo_size < pAllocateInfo->allocationSize) {
         device->ws->bo_destroy(memory->bo);
         memory->bo = NULL;
         ret = -EINVAL;
      }
   } else {
      const VkMemoryType *type =
         &pdev->memory_types[pAllocateInfo->memoryTypeIndex];
      enum loong_bo_domain domain =
         type->propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            ? LOONG_BO_DOMAIN_VRAM
            : LOONG_BO_DOMAIN_GTT;
      /* The initial transfer backend maps BOs internally at queue execution.
       * This does not make a non-host-visible Vulkan memory type mappable by
       * the application.
       */
      unsigned flags = LOONG_BO_CPU_ACCESS;
      /* loonggpu_gem_prime_export() rejects a LOONGGPU_GEM_CREATE_VM_ALWAYS_VALID
       * BO with -EPERM, so device-local memory the application asks to export
       * must be created without the flag.  The WSI swapchain images, and the
       * WSI's own dmabuf export, carry VkExportMemoryAllocateInfo.  The pinning
       * exists for compute user queues, whose allocations do not request
       * export; shared BOs travel through the graphics/command processor path,
       * which validates them through the IB list. */
      const VkExportMemoryAllocateInfo *export_info =
         vk_find_struct_const(pAllocateInfo->pNext,
                              EXPORT_MEMORY_ALLOCATE_INFO);
      const bool exportable = export_info && export_info->handleTypes != 0;
      if (domain == LOONG_BO_DOMAIN_VRAM && !exportable)
         flags |= LOONG_BO_VM_ALWAYS_VALID;
      /*
       * A host-visible type is only usable if the platform profile can keep
       * it.  A type that is not coherent would need symmetric
       * flush/invalidate, which this driver does not implement, so allocating
       * one is refused rather than returning memory whose writes the device
       * may never see.
       */
      if ((type->propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
          !loongvk_memory_profile_is_coherent(pdev->memory_profile)) {
         ret = VK_ERROR_FEATURE_NOT_PRESENT;
         goto fail_memory;
      }
      /* The write-combined request only makes sense for host-visible,
       * non-device-local memory: it is about the CPU mapping, and asking for
       * it on VRAM would change nothing this driver relies on. */
      if (loongvk_memory_alloc_flags(pdev->memory_profile,
                                     type->propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                     domain == LOONG_BO_DOMAIN_VRAM) &
          LOONGVK_MEMORY_ALLOC_USWC)
         flags |= LOONG_BO_USWC;
      ret = device->ws->bo_create(device->ws, allocation_size, alignment,
                                  domain, flags, &memory->bo);
      if (!ret)
         memory->bo_size = device->ws->bo_get_size(memory->bo);
   }

   if (ret || !memory->bo || memory->bo_size < pAllocateInfo->allocationSize) {
      if (memory->bo) {
         device->ws->bo_destroy(memory->bo);
         memory->bo = NULL;
      }
      ret = ret ? ret : -EIO;
      goto fail_memory;
   }

   memory->budget = pdev->memory_budget;
   memory->budget_size = memory->bo_size;
   const uint64_t heap_size = pdev->memory_heaps[memory->heap_index].size;
   uint64_t used = atomic_fetch_add_explicit(
      &memory->budget->used[memory->heap_index], memory->budget_size,
      memory_order_relaxed) + memory->budget_size;
   if (used < memory->budget_size || used > heap_size) {
      atomic_fetch_sub_explicit(
         &memory->budget->used[memory->heap_index], memory->budget_size,
         memory_order_relaxed);
      memory->budget = NULL;
      device->ws->bo_destroy(memory->bo);
      memory->bo = NULL;
      ret = -ENOMEM;
      goto fail_memory;
   }

   if (importing)
      close(import_info->fd);

   if (device->vk.memory_reports)
      loongvk_device_memory_emit_report(
         device, memory, importing
            ? VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_IMPORT_EXT
            : VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_ALLOCATE_EXT);

   *pMemory = loongvk_device_memory_to_handle(memory);
   return VK_SUCCESS;

fail_memory:
   if (device->vk.memory_reports)
      loongvk_device_memory_emit_report(device, memory,
         VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_ALLOCATION_FAILED_EXT);
   vk_device_memory_destroy(&device->vk, pAllocator, &memory->vk);
   return vk_errorf(device, importing ? VK_ERROR_INVALID_EXTERNAL_HANDLE
                                      : VK_ERROR_OUT_OF_DEVICE_MEMORY,
                    "memory allocation failed: %s", strerror(-ret));
}

VKAPI_ATTR void VKAPI_CALL
loongvk_FreeMemory(VkDevice device_handle, VkDeviceMemory memory_handle,
                   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_device_memory, memory, memory_handle);
   if (!memory)
      return;

   /* A recorded draw holds one reference on its bound buffers, which hold one
    * on their memory; freeing the memory while a borrow is live defers the BO
    * teardown so the pending draw keeps its device address. */
   if (memory->refcnt > 1) {
      memory->refcnt--;
      return;
   }
   loongvk_device_memory_finish(device, memory, pAllocator);
}

/* VK_EXT_memory_priority: priority is a hint the driver records but cannot act
 * on, because the LG200 heaps have no pageable/eviction differentiation.  The
 * value is also accepted at allocation time through
 * VkMemoryPriorityAllocateInfoEXT. */
VKAPI_ATTR void VKAPI_CALL
loongvk_SetDeviceMemoryPriorityEXT(VkDevice device_handle,
                                   VkDeviceMemory memory_handle,
                                   float priority)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_device_memory, memory, memory_handle);
   if (!memory)
      return;
   memory->priority = priority;
}

void
loongvk_memory_unref(struct loongvk_device *device,
                     struct loongvk_device_memory *memory)
{
   if (!memory)
      return;
   if (memory->refcnt > 1) {
      memory->refcnt--;
      return;
   }
   loongvk_device_memory_finish(device, memory, memory->allocator);
}

/*
 * GPU -> host visibility.
 *
 * The winsys documents bo_wait_idle (DRM_LOONGGPU_GEM_WAIT_IDLE) as required
 * before the CPU reads hardware-written memory, and the winsys vtable has no
 * CPU cache maintenance entry point.  Every path that lets the host observe
 * device memory therefore funnels through this wait: the host mapping and
 * vkFlushMappedMemoryRanges/vkInvalidateMappedMemoryRanges.  It is what backs
 * the advertised VK_MEMORY_PROPERTY_HOST_COHERENT_BIT on the GTT type.
 *
 * Bounded so a wedged queue cannot hang the caller.
 */
static void
loongvk_memory_wait_gpu(struct loongvk_device *device,
                        struct loongvk_device_memory *memory)
{
   if (!memory || !memory->bo)
      return;
   /*
    * Diagnostic delay, never set in normal use: hold the host for
    * LOONGVK_READBACK_DELAY_MS milliseconds here, at the last point before the
    * device->host observation.
    */
   const char *delay_ms = getenv("LOONGVK_READBACK_DELAY_MS");
   if (delay_ms && delay_ms[0]) {
      long ms = strtol(delay_ms, NULL, 10);
      if (ms > 0)
         os_time_sleep((int64_t)ms * 1000);
   }
   bool busy = false;
   (void)device->ws->bo_wait_idle(memory->bo, 5ull * 1000 * 1000 * 1000,
                                  &busy);
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_MapMemory2KHR(VkDevice device_handle,
                      const VkMemoryMapInfoKHR *pMemoryMapInfo,
                      void **ppData)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_device_memory, memory,
                  pMemoryMapInfo->memory);
   if (!memory) {
      *ppData = NULL;
      return VK_SUCCESS;
   }
   if (memory->map)
      return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);

   struct loongvk_physical_device *pdev = loongvk_device_physical(device);
   VkMemoryPropertyFlags flags =
      pdev->memory_types[memory->vk.memory_type_index].propertyFlags;
   if (!(flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
      return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);

   uint64_t size = vk_device_memory_range(&memory->vk,
                                          pMemoryMapInfo->offset,
                                          pMemoryMapInfo->size);
   if (!size || pMemoryMapInfo->offset > memory->bo_size ||
       size > memory->bo_size - pMemoryMapInfo->offset)
      return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);

   loongvk_memory_wait_gpu(device, memory);
   int ret = device->ws->bo_map(memory->bo, &memory->map);
   if (ret || !memory->map) {
      memory->map = NULL;
      return vk_errorf(device, VK_ERROR_MEMORY_MAP_FAILED,
                       "BO map failed: %s", strerror(ret ? -ret : EIO));
   }

   *ppData = (uint8_t *)memory->map + pMemoryMapInfo->offset;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_UnmapMemory2KHR(VkDevice device_handle,
                        const VkMemoryUnmapInfoKHR *pMemoryUnmapInfo)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_device_memory, memory,
                  pMemoryUnmapInfo->memory);
   if (!memory || !memory->map)
      return VK_SUCCESS;

   int ret = device->ws->bo_unmap(memory->bo);
   if (ret)
      return vk_errorf(device, VK_ERROR_MEMORY_MAP_FAILED,
                       "BO unmap failed: %s", strerror(-ret));
   memory->map = NULL;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_FlushMappedMemoryRanges(VkDevice device_handle,
                                uint32_t memoryRangeCount,
                                const VkMappedMemoryRange *pMemoryRanges)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   for (uint32_t i = 0; i < memoryRangeCount; i++) {
      VK_FROM_HANDLE(loongvk_device_memory, memory,
                     pMemoryRanges[i].memory);
      if (!memory)
         continue;
      /* Host writes -> GPU reads.  The GPU-side L2 flush is carried by the
       * dispatch stream tail (SYNC(flush_l2) + CINV + WBDBAR), and the
       * winsys exposes no CPU cache-maintenance call, so the ordering this
       * entry point can add is to let any in-flight GPU use of the BO
       * retire first.  subresource/offset validation is the caller's VUID. */
      loongvk_memory_wait_gpu(device, memory);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_InvalidateMappedMemoryRanges(
   VkDevice device_handle, uint32_t memoryRangeCount,
   const VkMappedMemoryRange *pMemoryRanges)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   for (uint32_t i = 0; i < memoryRangeCount; i++) {
      VK_FROM_HANDLE(loongvk_device_memory, memory,
                     pMemoryRanges[i].memory);
      if (!memory)
         continue;
      /* GPU writes -> host reads: the documented requirement is exactly the
       * GEM_WAIT_IDLE this performs, so an explicit invalidate is honoured
       * even if the memory type ever stops advertising HOST_COHERENT. */
      loongvk_memory_wait_gpu(device, memory);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_GetDeviceMemoryCommitment(VkDevice device,
                                  VkDeviceMemory memory_handle,
                                  VkDeviceSize *pCommittedMemoryInBytes)
{
   VK_FROM_HANDLE(loongvk_device_memory, memory, memory_handle);
   *pCommittedMemoryInBytes = memory ? memory->bo_size : 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_GetMemoryFdKHR(VkDevice device_handle,
                       const VkMemoryGetFdInfoKHR *pGetFdInfo, int *pFD)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_device_memory, memory, pGetFdInfo->memory);
   if (!memory ||
       (pGetFdInfo->handleType !=
           VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT &&
        pGetFdInfo->handleType !=
           VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT))
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   uint32_t fd = 0;
   int ret = device->ws->bo_export(memory->bo, LOONG_BO_HANDLE_FD, &fd);
   if (ret)
      return vk_errorf(device, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "BO export failed: %s", strerror(-ret));
   *pFD = fd;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_GetMemoryFdPropertiesKHR(
   VkDevice device_handle, VkExternalMemoryHandleTypeFlagBits handleType,
   int fd, VkMemoryFdPropertiesKHR *pMemoryFdProperties)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   struct loongvk_physical_device *pdev = loongvk_device_physical(device);
   if (handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT)
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   struct loong_bo *bo = NULL;
   uint64_t size = 0;
   int ret = device->ws->bo_import(device->ws, LOONG_BO_HANDLE_FD, fd,
                                   &bo, &size);
   if (ret || !bo)
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   device->ws->bo_destroy(bo);

   pMemoryFdProperties->memoryTypeBits =
      BITFIELD_MASK(pdev->memory_type_count);
   return VK_SUCCESS;
}
