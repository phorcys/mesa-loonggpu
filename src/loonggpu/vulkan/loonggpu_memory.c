/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Runtime memory metadata describes the Vulkan allocation.  Common winsys
 * owns the page-sized BO, canonical PRIME aliases, mapping and job retirement.
 */
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <xf86drm.h>
#include "loonggpu_private.h"
#include "loonggpu_entrypoints.h"
#include "vk_alloc.h"
#include "vk_debug_utils.h"
#include "vk_util.h"
#include "vulkan/wsi/wsi_common.h"

static bool
loonggpu_memory_fd_type(VkExternalMemoryHandleTypeFlags type)
{
   return type == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT ||
          type == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
}

/* FD operations do not allocate Vulkan device-memory capacity. In particular,
 * ENOSPC from an exporter is not evidence of VRAM exhaustion, and a live CPU
 * lease is not an invalid FD. Only export's FD-table exhaustion is TOO_MANY.
 * These two FD commands cannot return DEVICE_LOST (see vk.xml). Preserve
 * terminal I/O loss internally, but return UNKNOWN here and at the
 * AllocateMemory boundary, which also does not permit DEVICE_LOST.
 */
static VkResult
loonggpu_memory_fd_result(struct loonggpu_device *device, int error, bool exporting)
{
   if (loonggpu_winsys_error(device->core->ws))
      return vk_error(device, VK_ERROR_UNKNOWN);
   switch (error) {
   case -ENOMEM:
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   case -EMFILE:
   case -ENFILE:
      return vk_error(device, exporting ? VK_ERROR_TOO_MANY_OBJECTS : VK_ERROR_UNKNOWN);
   case -EBADF:
   case -EINVAL:
   case -ENOTTY:
   case -ENXIO:
   case -EOPNOTSUPP:
   case -EACCES:
      return vk_error(device, exporting ? VK_ERROR_UNKNOWN : VK_ERROR_INVALID_EXTERNAL_HANDLE);
   case -EIO:
   case -ENODEV:
   case -ETIMEDOUT:
      loonggpu_winsys_set_error(device->core->ws, error);
      return vk_error(device, VK_ERROR_UNKNOWN);
   default:
      return vk_error(device, VK_ERROR_UNKNOWN);
   }
}

static VkResult
loonggpu_import_memory_bo(struct loonggpu_device *device, int fd,
                          uint64_t minimum_size, struct loonggpu_bo **bo,
                          uint64_t *report_id)
{
   struct stat st;
   /* dma_buf_export sets inode->i_size.  fstat does not change the shared
    * open-file offset; a successful PRIME import validates the FD type. */
   if (fd < 0 || fstat(fd, &st) || st.st_size <= 0 ||
       (uint64_t)st.st_size < minimum_size)
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   *bo = loonggpu_winsys_bo_import_memory(device->core->ws, fd, st.st_size);
   if (!*bo)
      return loonggpu_memory_fd_result(device, -errno, false);
   if (report_id)
      *report_id = ((uint64_t)st.st_ino << 1) | 1;
   return VK_SUCCESS;
}

static VkResult
loonggpu_export_memory_report_id(struct loonggpu_device *device,
                                 struct loonggpu_device_memory *memory)
{
   int fd;
   /* GEM caches the dma-buf while the handle is live. Obtain its inode
    * without marking the BO externally shared before handing out an FD. */
   if (drmPrimeHandleToFD(loonggpu_winsys_fd(device->core->ws),
                          memory->bo->handle, DRM_CLOEXEC | DRM_RDWR, &fd)) {
      int error = errno;
      if (error == EMFILE || error == ENFILE)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      return loonggpu_memory_fd_result(device, -error, false);
   }

   struct stat st;
   int ret = fstat(fd, &st);
   int error = errno;
   close(fd);
   if (ret)
      return loonggpu_memory_fd_result(device, -error, false);
   memory->memory_report_id = ((uint64_t)st.st_ino << 1) | 1;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_AllocateMemory(VkDevice _device, const VkMemoryAllocateInfo *info,
                        const VkAllocationCallbacks *alloc, VkDeviceMemory *out)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   *out = VK_NULL_HANDLE;
   const bool report = device->vk.memory_report_count != 0;
   const uint32_t heap = info->memoryTypeIndex == LOONGGPU_MEMORY_LOCAL ?
                         LOONGGPU_HEAP_VRAM : LOONGGPU_HEAP_GTT;
   VkResult result = vk_device_check_status(&device->vk);
   if (result != VK_SUCCESS)
      goto fail_report;

   const VkImportMemoryFdInfoKHR *import =
      vk_find_struct_const(info->pNext, IMPORT_MEMORY_FD_INFO_KHR);
   const VkExportMemoryAllocateInfo *export =
      vk_find_struct_const(info->pNext, EXPORT_MEMORY_ALLOCATE_INFO);
   const VkMemoryDedicatedAllocateInfo *dedicated =
      vk_find_struct_const(info->pNext, MEMORY_DEDICATED_ALLOCATE_INFO);
   const struct wsi_memory_allocate_info *wsi =
      vk_find_struct_const(info->pNext, WSI_MEMORY_ALLOCATE_INFO_MESA);
   bool importing = import && import->handleType;

   if ((importing && !loonggpu_memory_fd_type(import->handleType)) ||
       (export && (export->handleTypes & ~LOONGGPU_EXTERNAL_MEMORY_FD_TYPES))) {
      result = vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      goto fail_report;
   }
   /* WSI must use its explicit dma-buf sync-file bridge.  BOOKKEEP completion
    * alone cannot implement implicit foreign READ/WRITE dependencies. */
   if (wsi && wsi->implicit_sync) {
      result = vk_error(device, VK_ERROR_UNKNOWN);
      goto fail_report;
   }
   /* Foreign producers use a type from GetMemoryFdPropertiesKHR. A DMA-BUF
    * exported by Vulkan can also be reimported with its native memory type. */
   if (info->memoryTypeIndex >= LOONGGPU_MEMORY_TYPE_COUNT || !info->allocationSize) {
      result = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      goto fail_report;
   }

   uint64_t page = loonggpu_winsys_info(device->core->ws)->gpu_page_size;
   if (!page) page = 4096;
   if ((page & (page - 1)) || info->allocationSize > UINT64_MAX - (page - 1)) {
      result = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      goto fail_report;
   }
   uint64_t object_size = ALIGN_POT(info->allocationSize, page);

   if (dedicated && (dedicated->image || dedicated->buffer)) {
      if (dedicated->image && dedicated->buffer) {
         result = vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
         goto fail_report;
      }
      VkMemoryRequirements req;
      if (dedicated->image)
         loonggpu_GetImageMemoryRequirements(_device, dedicated->image, &req);
      else
         loonggpu_GetBufferMemoryRequirements(_device, dedicated->buffer, &req);
      if (info->allocationSize < req.size ||
          !(req.memoryTypeBits & BITFIELD_BIT(info->memoryTypeIndex))) {
         result = vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
         goto fail_report;
      }
   }

   struct loonggpu_device_memory *memory =
      vk_device_memory_create(&device->vk, info, alloc, sizeof(*memory));
   if (!memory) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto fail_report;
   }
   list_inithead(&memory->bound_images);
   memory->alloc = alloc ? *alloc : device->vk.alloc;
   if (dedicated) {
      memory->dedicated_image = dedicated->image;
      memory->dedicated_buffer = dedicated->buffer;
   }

   if (importing) {
      result = loonggpu_import_memory_bo(device, import->fd, object_size,
                                         &memory->bo,
                                         report ? &memory->memory_report_id : NULL);
      if (result != VK_SUCCESS)
         goto fail;
   } else {
      /* A compositor must be able to attach the dma-buf after the image has
       * been bound. PRIME cannot migrate an already pinned VRAM object. */
      uint64_t flags = info->memoryTypeIndex == LOONGGPU_MEMORY_LOCAL && !wsi
         ? DRM_LOONGGPU_GEM_CREATE_DEVICE_LOCAL : 0;
      memory->bo = loonggpu_winsys_bo_create(device->core->ws, object_size, flags);
      if (!memory->bo) {
         if (getenv("LOONGGPU_TRACE_MEMORY"))
            fprintf(stderr, "loonggpu: BO create size=%" PRIu64 " type=%u errno=%d\n",
                    (uint64_t)object_size, info->memoryTypeIndex, errno);
         result = loonggpu_vk_memory_result(device->core, -errno, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto fail;
      }
   }

   /* CPU transfer lowering currently requires a backing mapping for every
    * memory type.  Import retains the exporter's mmap/cache policy through GEM. */
   int map_result = loonggpu_winsys_bo_map(device->core->ws, memory->bo, &memory->map);
   if (map_result) {
      if (getenv("LOONGGPU_TRACE_MEMORY"))
         fprintf(stderr, "loonggpu: BO map size=%" PRIu64 " type=%u result=%d\n",
                 (uint64_t)object_size, info->memoryTypeIndex, map_result);
      /* The imported mapping belongs to the exporter. Its errors do not
       * establish local device-memory exhaustion. */
      if (importing)
         result = loonggpu_memory_fd_result(device, map_result, false);
      else
         result = loonggpu_vk_memory_result(device->core, map_result,
                                            VK_ERROR_OUT_OF_HOST_MEMORY);
      goto fail;
   }

   if (report && !importing) {
      if (memory->vk.export_handle_types) {
         result = loonggpu_export_memory_report_id(device, memory);
         if (result != VK_SUCCESS)
            goto fail;
      } else {
         memory->memory_report_id = loonggpu_vk_memory_report_next_id();
      }
   }

   result = vk_device_check_status(&device->vk);
   if (result != VK_SUCCESS)
      goto fail;

   /* This is the last fallible operation: success consumes the application's
    * FD, failure leaves it with the caller.  Common import itself borrows it. */
   if (importing)
      close(import->fd);
   *out = loonggpu_device_memory_to_handle(memory);
   if (report)
      vk_emit_device_memory_report(&device->vk, importing ?
                                   VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_IMPORT_EXT :
                                   VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_ALLOCATE_EXT,
                                   memory->memory_report_id, memory->bo->size,
                                   VK_OBJECT_TYPE_DEVICE_MEMORY,
                                   vk_object_to_u64_handle(&memory->vk.base),
                                   memory->bo->heap);
   return VK_SUCCESS;

fail:
   loonggpu_winsys_bo_destroy(device->core->ws, memory->bo);
   vk_device_memory_destroy(&device->vk, alloc, &memory->vk);
   if (loonggpu_device_is_lost(device))
      result = VK_ERROR_DEVICE_LOST;
fail_report:
   if (report)
      vk_emit_device_memory_report(&device->vk,
                                   VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_ALLOCATION_FAILED_EXT,
                                   0, info->allocationSize,
                                   VK_OBJECT_TYPE_DEVICE_MEMORY, 0, heap);
   return loonggpu_memory_api_result(result);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_FreeMemory(VkDevice _device, VkDeviceMemory _memory,
                    const VkAllocationCallbacks *alloc)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_device_memory, memory, _memory);
   if (!memory)
      return;
   simple_mtx_lock(&device->descriptor_lock);
   list_for_each_entry_safe(struct loonggpu_image, image, &memory->bound_images, memory_link) {
      list_del(&image->memory_link);
      image->memory = NULL;
   }
   simple_mtx_unlock(&device->descriptor_lock);
   if (memory->memory_report_id)
      vk_emit_device_memory_report(&device->vk, memory->vk.import_handle_type ?
                                   VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_UNIMPORT_EXT :
                                   VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_FREE_EXT,
                                   memory->memory_report_id, 0, VK_OBJECT_TYPE_DEVICE_MEMORY,
                                   vk_object_to_u64_handle(&memory->vk.base), 0);
   vk_free(&memory->alloc, memory->host_cache_alloc);
   if (memory->host_alias)
      munmap(memory->host_alias, memory->host_alias_size);
   /* A canonical BO/map may be shared by several VkDeviceMemory objects and
    * pending managed jobs.  Only common's final retirement unmaps it. */
   loonggpu_winsys_bo_destroy(device->core->ws, memory->bo);
   vk_device_memory_destroy(&device->vk, alloc, &memory->vk);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_SetDeviceMemoryPriorityEXT(VkDevice _device, VkDeviceMemory _memory,
                                    float priority)
{
   VK_FROM_HANDLE(loonggpu_device_memory, memory, _memory);
   if (!memory)
      return;
   memory->priority = priority;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetMemoryFdKHR(VkDevice _device, const VkMemoryGetFdInfoKHR *info, int *out)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_device_memory, memory, info->memory);
   VkResult result = vk_device_check_status(&device->vk);
   if (result != VK_SUCCESS)
      return vk_error(device, VK_ERROR_UNKNOWN);
   if (!loonggpu_memory_fd_type(info->handleType) ||
       !(memory->vk.export_handle_types & info->handleType))
      return vk_error(device, VK_ERROR_UNKNOWN);
   int fd = -1;
   int ret = loonggpu_winsys_bo_export(device->core->ws, memory->bo, &fd);
   if (ret)
      return loonggpu_memory_fd_result(device, ret, true);
   *out = fd;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetMemoryFdPropertiesKHR(VkDevice _device,
                                 VkExternalMemoryHandleTypeFlagBits type, int fd,
                                 VkMemoryFdPropertiesKHR *out)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VkResult result = vk_device_check_status(&device->vk);
   if (result != VK_SUCCESS)
      return vk_error(device, VK_ERROR_UNKNOWN);
   /* OPAQUE_FD imports use the original allocation's memory type. */
   if (type != VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT)
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   struct loonggpu_bo *bo = NULL;
   result = loonggpu_import_memory_bo(device, fd, 0, &bo, NULL);
   if (result != VK_SUCCESS)
      return result;
   void *map;
   int ret = loonggpu_winsys_bo_map(device->core->ws, bo, &map);
   loonggpu_winsys_bo_destroy(device->core->ws, bo);
   if (ret)
      return loonggpu_memory_fd_result(device, ret, false);
   /* Foreign exporters own their mmap cache policy. The cached memory type
    * brackets copies to/from that mapping with DMA_BUF_IOCTL_SYNC. */
   out->memoryTypeBits = BITFIELD_BIT(LOONGGPU_MEMORY_CACHED);
   return VK_SUCCESS;
}

static VkResult
loonggpu_map_memory(VkDevice _device, VkDeviceMemory _memory, VkDeviceSize offset,
                    VkDeviceSize size, VkMemoryMapFlags flags,
                    const VkMemoryMapPlacedInfoEXT *placed, void **out)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_device_memory, memory, _memory);
   VkResult result = vk_device_check_status(&device->vk);
   if (result != VK_SUCCESS)
      return loonggpu_memory_api_result(result);
   if ((flags & ~VK_MEMORY_MAP_PLACED_BIT_EXT) ||
       memory->vk.memory_type_index == LOONGGPU_MEMORY_LOCAL ||
       memory->host_mapped || !memory->map ||
       offset >= memory->vk.size || !size ||
       (size != VK_WHOLE_SIZE && size > memory->vk.size - offset))
      return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);
   const bool cached = memory->vk.memory_type_index == LOONGGPU_MEMORY_CACHED;
   void *address = NULL;
   if (flags & VK_MEMORY_MAP_PLACED_BIT_EXT) {
      const size_t alignment = device->vk.physical->properties.minPlacedMemoryMapAlignment;
      if (!device->vk.enabled_features.memoryMapPlaced || !placed ||
          !placed->pPlacedAddress || !alignment ||
          (uintptr_t)placed->pPlacedAddress % alignment ||
          offset || (size != VK_WHOLE_SIZE && size != memory->vk.size) ||
          (size != VK_WHOLE_SIZE && size % alignment) ||
          memory->vk.size > UINTPTR_MAX - (uintptr_t)placed->pPlacedAddress)
         return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);
      address = placed->pPlacedAddress;
   }
   void *base = memory->map;
   if (address || device->vk.enabled_features.memoryUnmapReserve) {
      /* Leave the canonical mapping available to internal transfers and
       * other imports. A cached client view still needs explicit flush and
       * invalidate, so it uses anonymous pages even at a placed address. */
      if (cached) {
         base = mmap(address, memory->vk.size, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | (address ? MAP_FIXED : 0),
                     -1, 0);
         if (base == MAP_FAILED)
            return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);
      } else if (loonggpu_winsys_bo_map_alias(device->core->ws, memory->bo,
                                              memory->vk.size, address, &base)) {
         return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);
      }
      memory->host_alias = base;
      memory->host_alias_size = memory->vk.size;
   } else if (cached) {
      if (!memory->host_cache) {
         uint64_t align = loonggpu_winsys_info(device->core->ws)->gpu_page_size;
         if (!align) align = 4096;
         if (align > SIZE_MAX || memory->vk.size > SIZE_MAX - (align - 1))
            return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);
         /* Mesa's default allocator accepts only natural alignments. Keep
          * the callback's original pointer while aligning the client view. */
         memory->host_cache_alloc = vk_alloc(&memory->alloc,
            memory->vk.size + align - 1, 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
         if (!memory->host_cache_alloc)
            return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         memory->host_cache = (void *)ALIGN_POT((uintptr_t)memory->host_cache_alloc, align);
      }
      base = memory->host_cache;
   }
   memory->mapped_offset = offset;
   memory->mapped_size = size == VK_WHOLE_SIZE ? memory->vk.size - offset : size;
   memory->host_mapped = true;
   *out = (uint8_t *)base + offset;
   return VK_SUCCESS;
}

static VkResult
loonggpu_unmap_memory(struct loonggpu_device *device,
                      struct loonggpu_device_memory *memory,
                      VkMemoryUnmapFlags flags)
{
   if (!memory)
      return VK_SUCCESS;
   if (flags == VK_MEMORY_UNMAP_RESERVE_BIT_EXT) {
      if (!device->vk.enabled_features.memoryUnmapReserve ||
          !memory->host_alias ||
          mmap(memory->host_alias, memory->host_alias_size, PROT_NONE,
               MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) == MAP_FAILED)
         return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);
   } else if (flags || (memory->host_alias &&
              munmap(memory->host_alias, memory->host_alias_size))) {
      return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);
   }
   memory->host_alias = NULL;
   memory->host_alias_size = 0;
   memory->host_mapped = false;
   memory->mapped_offset = memory->mapped_size = 0;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_MapMemory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset,
                   VkDeviceSize size, VkMemoryMapFlags flags, void **out)
{
   return loonggpu_map_memory(device, memory, offset, size, flags, NULL, out);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_UnmapMemory(VkDevice _device, VkDeviceMemory _memory)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_device_memory, memory, _memory);
   loonggpu_unmap_memory(device, memory, 0);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_MapMemory2(VkDevice device, const VkMemoryMapInfo *info, void **out)
{
   return loonggpu_map_memory(device, info->memory, info->offset, info->size,
                              info->flags,
                              vk_find_struct_const(info->pNext, MEMORY_MAP_PLACED_INFO_EXT),
                              out);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_UnmapMemory2(VkDevice _device, const VkMemoryUnmapInfo *info)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_device_memory, memory, info->memory);
   return loonggpu_unmap_memory(device, memory, info->flags);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetDeviceMemoryCommitment(VkDevice device, VkDeviceMemory _memory,
                                   VkDeviceSize *out)
{
   VK_FROM_HANDLE(loonggpu_device_memory, memory, _memory);
   (void)device;
   *out = memory->vk.size;
}

/* VK_WHOLE_SIZE ends at the current mapping. */
static bool
loonggpu_mapped_range(const VkMappedMemoryRange *range, VkDeviceSize *size)
{
   VK_FROM_HANDLE(loonggpu_device_memory, memory, range->memory);
   if (!memory || !memory->host_mapped || range->offset < memory->mapped_offset)
      return false;
   uint64_t relative = range->offset - memory->mapped_offset;
   if (relative > memory->mapped_size)
      return false;
   *size = range->size == VK_WHOLE_SIZE ? memory->mapped_size - relative : range->size;
   if (*size > memory->mapped_size - relative)
      return false;
   /* Coherent mappings already expose the application bytes directly. */
   if (memory->vk.memory_type_index == LOONGGPU_MEMORY_COHERENT)
      return true;
   const uint64_t atom = LOONGGPU_NON_COHERENT_ATOM_SIZE;
   return !(range->offset % atom) &&
          (!(*size % atom) || *size == memory->vk.size - range->offset);
}

static VkResult
loonggpu_sync_mapped_ranges(VkDevice _device, uint32_t count,
                            const VkMappedMemoryRange *ranges, bool flush)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VkResult result = vk_device_check_status(&device->vk);
   if (result != VK_SUCCESS)
      return result;
   /* Validate the complete list before publishing any bytes. Operational
    * failures later may still leave preceding valid ranges synchronized. */
   for (uint32_t i = 0; i < count; i++) {
      VkDeviceSize size;
      if (!ranges || !loonggpu_mapped_range(&ranges[i], &size))
         return vk_errorf(device, VK_ERROR_UNKNOWN, "range is outside the current mapping or noncoherent atom contract");
   }
   for (uint32_t i = 0; i < count; i++) {
      VK_FROM_HANDLE(loonggpu_device_memory, memory, ranges[i].memory);
      if (memory->vk.memory_type_index != LOONGGPU_MEMORY_CACHED)
         continue;
      VkDeviceSize size;
      ASSERTED bool valid = loonggpu_mapped_range(&ranges[i], &size);
      assert(valid);
      if (!size)
         continue;
      struct loonggpu_cpu_lease *lease = NULL;
      /* Flush preserves backing bytes outside the range even when exporter
       * cache operations cover the entire BO, so acquire READ|WRITE. */
      unsigned access = LOONGGPU_CPU_ACCESS_READ | LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC;
      if (flush) access |= LOONGGPU_CPU_ACCESS_WRITE;
      int ret;
      do {
         result = vk_device_check_status(&device->vk);
         if (result != VK_SUCCESS)
            return result;
         ret = loonggpu_winsys_bo_cpu_access_begin(device->core->ws, memory->bo,
                  ranges[i].offset, size, access, 100000000, &lease);
      } while (ret == -ETIME);
      if (ret) {
         result = vk_device_check_status(&device->vk);
         if (result != VK_SUCCESS)
            return result;
         return vk_error(device, ret == -ENOMEM ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_ERROR_UNKNOWN);
      }
      result = vk_device_check_status(&device->vk);
      if (result == VK_SUCCESS) {
         void *backing = (uint8_t *)memory->map + ranges[i].offset;
         uint8_t *base = memory->host_alias ? memory->host_alias : memory->host_cache;
         void *client = base + ranges[i].offset;
         if (flush) memcpy(backing, client, size);
         else memcpy(client, backing, size);
      }
      ret = loonggpu_winsys_bo_cpu_access_end(lease);
      if (ret)
         return vk_device_set_lost(&device->vk, "mapped memory cache END failed: %d", ret);
      if (result != VK_SUCCESS)
         return result;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_FlushMappedMemoryRanges(VkDevice device, uint32_t count,
                                 const VkMappedMemoryRange *ranges)
{
   return loonggpu_memory_api_result(
      loonggpu_sync_mapped_ranges(device, count, ranges, true));
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_InvalidateMappedMemoryRanges(VkDevice device, uint32_t count,
                                      const VkMappedMemoryRange *ranges)
{
   return loonggpu_memory_api_result(
      loonggpu_sync_mapped_ranges(device, count, ranges, false));
}
