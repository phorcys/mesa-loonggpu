/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Logical device, queues and the submission entry points.
 *
 * Runtime resolves semaphore publication and owns the submit workers. Common
 * winsys owns MAP/EXEC dependencies, exact completion and resource retirement.
 */
#include "loonggpu_private.h"

#include "loonggpu_entrypoints.h"

#include "loonggpu_kd.h"
#include "loonggpu_sync.h"
#include "loong_bpipe.h"
#include "loong_cmd.h"
#include "loonggpu_xdma.h"
#include "loong_descriptor.h"

#include "loonggpu_gfx_root.h"

#include "lco_abi.h"
#include "lco_debug.h"

#include "vk_alloc.h"
#include "vk_debug_utils.h"
#include "vk_util.h"
#include "vk_common_entrypoints.h"
#include "vk_pipeline_cache.h"
#include "util/os_time.h"
#include "util/u_debug.h"

#include <stdio.h>
#include <unistd.h>
#include <sys/stat.h>

/* Temporary capture metadata only; common owns accepted BO/VA references. */
struct loonggpu_submit_views {
   const VkAllocationCallbacks *alloc;
   struct loonggpu_resource_view *data;
   uint32_t count, capacity;
   VkResult error;
};

static void
loonggpu_submit_views_finish(struct loonggpu_submit_views *views)
{
   vk_free(views->alloc, views->data);
   views->data = NULL;
   views->count = views->capacity = 0;
}

static VkResult
loonggpu_submit_views_error(const struct loonggpu_submit_views *views)
{
   return views->error != VK_SUCCESS ? views->error : VK_ERROR_UNKNOWN;
}

static bool
loonggpu_submit_add_view_range_token(struct loonggpu_submit_views *views,
                                     uint64_t va, uint64_t token,
                                     uint64_t offset, uint64_t size,
                                     uint32_t access, bool allow_destroyed)
{
   /* Zero is the sentinel used for an unbound descriptor set. */
   if (!va)
      return true;
   if (!token)
      return false;
   if (views->count == views->capacity) {
      const uint64_t max_count = MIN2((uint64_t)UINT32_MAX,
                                      SIZE_MAX / sizeof(*views->data));
      if (views->count == max_count) {
         views->error = VK_ERROR_OUT_OF_HOST_MEMORY;
         return false;
      }
      uint32_t capacity = MIN2(max_count, MAX2(32ull, (uint64_t)views->capacity * 2));
      struct loonggpu_resource_view *data = vk_alloc(views->alloc,
         (size_t)capacity * sizeof(*data), 8, VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
      if (!data) {
         views->error = VK_ERROR_OUT_OF_HOST_MEMORY;
         return false;
      }
      if (views->count)
         memcpy(data, views->data, (size_t)views->count * sizeof(*data));
      vk_free(views->alloc, views->data);
      views->data = data;
      views->capacity = capacity;
   }
   views->data[views->count++] = (struct loonggpu_resource_view) {
      .va = va, .token = token, .offset = offset, .size = size, .access = access, .allow_destroyed = allow_destroyed,
   };
   return true;
}

static bool
loonggpu_submit_add_view_range(struct loonggpu_winsys *ws,
                               struct loonggpu_submit_views *views, uint64_t va,
                               uint64_t offset, uint64_t size, uint32_t access)
{
   return loonggpu_submit_add_view_range_token(views, va,
                                                loonggpu_winsys_va_token(ws, va),
                                                offset, size, access, false);
}

static bool
loonggpu_submit_add_view(struct loonggpu_winsys *ws,
                         struct loonggpu_submit_views *views, uint64_t va, uint32_t access)
{
   return loonggpu_submit_add_view_range(ws, views, va, 0, 0, access);
}

static bool
loonggpu_submit_add_bo(struct loonggpu_winsys *ws,
                       struct loonggpu_submit_views *views, const struct loonggpu_vk_bo *bo,
                       uint32_t access)
{
   return bo && loonggpu_submit_add_view(ws, views, bo->va, access);
}

static bool
loonggpu_submit_add_buffer_range(struct loonggpu_winsys *ws,
                                 struct loonggpu_submit_views *views,
                                 const struct loonggpu_buffer *buffer,
                                 uint64_t offset, uint64_t size, uint32_t access)
{
   return buffer && loonggpu_submit_add_view_range_token(views, buffer->va,
                                                         buffer->va_token ?
                                                         buffer->va_token :
                                                         loonggpu_winsys_va_token(ws, buffer->va),
                                                         offset, size, access, false);
}

static bool
loonggpu_submit_add_buffer(struct loonggpu_winsys *ws,
                           struct loonggpu_submit_views *views, const struct loonggpu_buffer *buffer,
                           uint32_t access)
{
   return loonggpu_submit_add_buffer_range(ws, views, buffer, 0, 0, access);
}

/* Physical addresses can arrive through memory, outside the bound descriptors.
 * The caller holds address_buffers_lock until the submission captures them. */
static bool
loonggpu_submit_add_address_buffers(struct loonggpu_device *device,
                                     struct loonggpu_submit_views *views)
{
   list_for_each_entry(struct loonggpu_buffer, buffer, &device->address_buffers,
                       address_buffer_link) {
      if (!loonggpu_submit_add_buffer(device->core->ws, views, buffer,
                                       LOONGGPU_RESOURCE_ACCESS_READ |
                                       LOONGGPU_RESOURCE_ACCESS_WRITE))
         return false;
   }
   return true;
}

static bool
loonggpu_submit_add_image(struct loonggpu_winsys *ws,
                          struct loonggpu_submit_views *views, const struct loonggpu_image *image,
                          uint32_t access)
{
   return image && loonggpu_submit_add_view_range_token(views, image->va,
                                                        image->va_token ? image->va_token :
                                                        loonggpu_winsys_va_token(ws, image->va),
                                                        0, 0,
                                                        access, false);
}

static bool
loonggpu_submit_add_set_payloads(struct loonggpu_winsys *ws, struct loonggpu_descriptor_set *set,
                                 struct loonggpu_submit_views *views)
{
   for (uint32_t b = 0; b < set->write_count; b++) {
      struct loonggpu_descriptor_write *write = &set->writes[b];

      for (uint32_t e = 0; e < write->count; e++) {
         const struct loonggpu_descriptor_buffer *buffer = &write->element_buffers[e];
         uint32_t access = LOONGGPU_RESOURCE_ACCESS_READ;
         uint64_t offset = 0, size = 0;
         if (write->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
             write->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC ||
             write->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER)
            access |= LOONGGPU_RESOURCE_ACCESS_WRITE;
         /*
          * A static descriptor names the bytes the shader may touch.  A
          * dynamic offset moves that window again at draw time, so those
          * keep the whole mapping instead of a range that can drift.
          */
         if (!write->dynamic && write->element_offsets && write->element_ranges) {
            offset = write->element_offsets[e];
            size = write->element_ranges[e];
            if (size == UINT64_MAX)
               size = 0;
         }
         if (buffer->residency_token &&
             !loonggpu_submit_add_view_range_token(views, buffer->residency_va,
                buffer->residency_token, 0, 0, LOONGGPU_RESOURCE_ACCESS_READ,
                write->partially_bound || write->update_unused))
            return false;
         if (!loonggpu_submit_add_view_range_token(views, buffer->va, buffer->token,
                                                   offset, size, access, write->partially_bound || write->update_unused))
            return false;
      }
   }
   for (uint32_t i = 0; i < set->slot_count; i++) {
      const struct loonggpu_descriptor_image_write *write = &set->image_writes[i];
      const struct loonggpu_image *image = write->view ? write->view->image : NULL;
      if (!image || !(image->memory || image->owned_bo))
         continue;
      uint32_t access = LOONGGPU_RESOURCE_ACCESS_READ;
      if (write->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
         access |= LOONGGPU_RESOURCE_ACCESS_WRITE;
      if (image->memory && image->memory->residency &&
          !loonggpu_submit_add_bo(ws, views, image->memory->residency, LOONGGPU_RESOURCE_ACCESS_READ))
         return false;
      uint64_t token = image->va_token ? image->va_token : loonggpu_winsys_va_token(ws, image->va);
      if (!loonggpu_submit_add_view_range_token(views, image->va, token, 0, 0,
                                                access, write->partially_bound || write->update_unused)) {
         return false;
      }
   }
   return true;
}

static bool
loonggpu_submit_add_descriptor_resources(struct loonggpu_winsys *ws,
                                         const struct loonggpu_descriptor_state *state,
                                         struct loonggpu_submit_views *views)
{
   if (state->count > LOONGGPU_DESCRIPTOR_SETS)
      return false;
   for (uint32_t s = 0; s < state->count; s++) {
      if (!state->sets[s])
         continue;
      if (!loonggpu_descriptor_state_valid(state, s))
         return false;
      struct loonggpu_descriptor_set *set = state->sets[s];
      struct loonggpu_descriptor_pool *pool = state->pools[s];

      /* GPU reads the private table already captured with this draw/dispatch.
       * Only the pool's null backing and referenced payloads remain shared. */
      if (!loonggpu_submit_add_bo(ws, views, pool->null_page,
                                    LOONGGPU_RESOURCE_ACCESS_READ))
         return false;
      if (set->inline_data && !loonggpu_submit_add_bo(ws, views, set->inline_data,
                                                         LOONGGPU_RESOURCE_ACCESS_READ))
         return false;
      simple_mtx_t *lock = loonggpu_set_descriptor_lock(set);
      simple_mtx_lock(lock);
      bool valid = loonggpu_submit_add_set_payloads(ws, set, views);
      simple_mtx_unlock(lock);
      if (!valid)
         return false;
   }
   return true;
}

static bool
loonggpu_submit_add_draw_resources(struct loonggpu_winsys *ws,
                                   struct loonggpu_cmd_buffer *cmd,
                                   const struct loonggpu_recorded_draw *draw,
                                   bool capture_descriptors,
                                   struct loonggpu_submit_views *views)
{
   if (draw->outline_export && !loonggpu_submit_add_bo(ws, views, draw->outline_export,
                                                      LOONGGPU_RESOURCE_ACCESS_WRITE))
      return false;
   if (draw->sample_pass_depth) {
      if (!loonggpu_submit_add_bo(ws, views, draw->sample_pass_depth,
                                  LOONGGPU_RESOURCE_ACCESS_WRITE))
         return false;
   } else if (draw->depth && !loonggpu_submit_add_image(ws, views,
                  draw->depth->image, LOONGGPU_RESOURCE_ACCESS_WRITE)) {
      return false;
   }
   for (uint32_t i = 0; i < draw->color_count && i < 8; i++) {
      if (draw->deferred_colors && draw->deferred_colors[i]) {
         if (!loonggpu_submit_add_bo(ws, views, draw->deferred_colors[i],
                                     LOONGGPU_RESOURCE_ACCESS_READ | LOONGGPU_RESOURCE_ACCESS_WRITE))
            return false;
      } else if (draw->colors[i] &&
          !loonggpu_submit_add_image(ws, views, draw->colors[i]->image,
                                     LOONGGPU_RESOURCE_ACCESS_WRITE))
         return false;
   }
   u_foreach_bit(rt, draw->pipeline->logic_float_targets) {
      if (draw->logic_float_bo[rt] &&
          !loonggpu_submit_add_bo(ws, views, draw->logic_float_bo[rt], LOONGGPU_RESOURCE_ACCESS_WRITE))
         return false;
   }
   for (uint32_t i = 0; i < draw->vertex_buffer_count && i < LOONGGPU_VERTEX_BINDINGS; i++)
      if (draw->vertex_buffers[i].buffer &&
          !loonggpu_submit_add_buffer(ws, views, draw->vertex_buffers[i].buffer,
                                    LOONGGPU_RESOURCE_ACCESS_READ))
         return false;
   if (draw->indexed && !loonggpu_submit_add_buffer(
          ws, views, draw->index_buffer,
          LOONGGPU_RESOURCE_ACCESS_READ))
      return false;
   if (draw->indirect && !loonggpu_submit_add_buffer(
          ws, views, draw->indirect_buffer,
          LOONGGPU_RESOURCE_ACCESS_READ))
      return false;
   if (draw->count_buffer && !loonggpu_submit_add_buffer(
          ws, views, draw->count_buffer, LOONGGPU_RESOURCE_ACCESS_READ))
      return false;
   const struct loonggpu_vk_compute_pipeline *vs = draw->pipeline ? loonggpu_draw_vs(draw) : NULL;
   if (vs && !loonggpu_submit_add_bo(ws, views, vs->code,
                               LOONGGPU_RESOURCE_ACCESS_READ))
      return false;
   if (draw->geometry &&
       !loonggpu_submit_add_bo(ws, views, draw->geometry->shader->code,
                               LOONGGPU_RESOURCE_ACCESS_READ))
      return false;
   if (draw->clip_records && !loonggpu_submit_add_bo(ws, views, draw->clip_records,
         LOONGGPU_RESOURCE_ACCESS_READ | LOONGGPU_RESOURCE_ACCESS_WRITE))
      return false;
   if (draw->layer_records && !loonggpu_submit_add_bo(ws, views, draw->layer_records,
         LOONGGPU_RESOURCE_ACCESS_READ | LOONGGPU_RESOURCE_ACCESS_WRITE))
      return false;
   if (draw->query_counter_bo &&
       !loonggpu_submit_add_bo(ws, views, draw->query_counter_bo,
                               LOONGGPU_RESOURCE_ACCESS_WRITE))
      return false;
   if (draw->pipeline) {
      struct loonggpu_vk_compute_pipeline *fs = loonggpu_draw_fs(draw);
      if (fs && !loonggpu_submit_add_bo(ws, views, fs->code, LOONGGPU_RESOURCE_ACCESS_READ))
         return false;
   }

   return !capture_descriptors ||
      loonggpu_submit_add_descriptor_resources(ws, &draw->descriptors, views);
}

static struct loonggpu_device *
loonggpu_device_from_vk_queue(struct vk_queue *queue)
{
   return container_of(queue->base.device, struct loonggpu_device, vk);
}

static VkResult
loonggpu_queue_submit(struct vk_queue *vk, struct vk_queue_submit *submit);

static uint32_t
loonggpu_queue_gfx_id(const struct loonggpu_device *device,
                      const struct loonggpu_queue *queue)
{
   return queue->normal_priority ? device->normal_gfx_queue : device->core->gfx_queue;
}

static VkResult
loonggpu_create_queues(struct loonggpu_device *device,
                       const VkDeviceCreateInfo *pCreateInfo)
{
   VkResult result;
   const bool global_priority_enabled = device->vk.enabled_extensions.KHR_global_priority ||
                                        device->vk.enabled_extensions.EXT_global_priority;

   for (uint32_t i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
      const VkDeviceQueueCreateInfo *qci = &pCreateInfo->pQueueCreateInfos[i];

      if (qci->queueFamilyIndex != 0)
         return vk_errorf(device->vk.physical,
                          VK_ERROR_INITIALIZATION_FAILED,
                          "queue family %u does not exist",
                          qci->queueFamilyIndex);

      for (uint32_t j = 0; j < qci->queueCount; j++) {
         struct loonggpu_queue *queue = &device->queues[device->queue_count];
         /* KMD's existing GFX queue uses scheduler priority 1 (HIGH).
          * Vulkan priorities below the midpoint use priority 2 (NORMAL). */
         queue->normal_priority = !global_priority_enabled && qci->pQueuePriorities &&
                                  qci->pQueuePriorities[j] < 0.5f;
         if (queue->normal_priority && !device->normal_gfx_queue) {
            const int ret = loonggpu_winsys_queue_create(device->core->ws,
               DRM_LOONGGPU_QUEUE_GFX, DRM_LOONGGPU_QUEUE_PRIORITY_NORMAL,
               &device->normal_gfx_queue);
            if (ret)
               return loonggpu_vk_memory_result(device->core, ret, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         }

         result = vk_queue_init(&queue->vk, &device->vk, qci, j);
         if (result != VK_SUCCESS)
            return result;

         if (loonggpu_winsys_syncobj_create(device->core->ws, &queue->serial)) {
            vk_queue_finish(&queue->vk);
            return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         queue->vk.driver_submit = loonggpu_queue_submit;
         queue->vk.driver_submit_enqueued = loonggpu_query_submit_enqueued;
         result = vk_queue_enable_submit_thread(&queue->vk);
         if (result != VK_SUCCESS) {
            loonggpu_winsys_syncobj_destroy(device->core->ws, queue->serial);
            vk_queue_finish(&queue->vk);
            return result;
         }
         device->queue_count++;
      }
   }

   return VK_SUCCESS;
}

static VkResult
loonggpu_get_timestamp(struct vk_device *vk, uint64_t *ticks)
{
   struct loonggpu_device *device = container_of(vk, struct loonggpu_device, vk);
   int ret = loonggpu_drm_query_timestamp(loonggpu_winsys_fd(device->core->ws), ticks);
   if (ret)
      return vk_device_set_lost(vk, "reading the GPU timestamp failed (%d)", ret);
   return VK_SUCCESS;
}

static void
loonggpu_report_internal_memory(void *data, VkDeviceMemoryReportEventTypeEXT type,
                                uint64_t id, uint64_t size, uint32_t heap)
{
   struct vk_device *device = data;
   vk_emit_device_memory_report(device, type, id, size, VK_OBJECT_TYPE_DEVICE,
                                vk_object_to_u64_handle(&device->base), heap);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateDevice(VkPhysicalDevice physicalDevice,
                      const VkDeviceCreateInfo *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkDevice *pDevice)
{
   VK_FROM_HANDLE(loonggpu_physical_device, pdev, physicalDevice);
   struct loonggpu_instance *instance = loonggpu_physical_device_instance(pdev);
   VkResult result;

   if (pCreateInfo->queueCreateInfoCount > 1)
      return vk_errorf(pdev, VK_ERROR_INITIALIZATION_FAILED,
                       "one queue family only");

   uint32_t total_queues = 0;
   for (uint32_t i = 0; i < pCreateInfo->queueCreateInfoCount; i++)
      total_queues += pCreateInfo->pQueueCreateInfos[i].queueCount;
   if (total_queues == 0 || total_queues > pdev->queue_family.queueCount)
      return vk_errorf(pdev, VK_ERROR_INITIALIZATION_FAILED,
                       "1 to %u queues, got %u", pdev->queue_family.queueCount, total_queues);

   const VkDeviceQueueGlobalPriorityCreateInfoKHR *global =
      vk_find_struct_const(pCreateInfo->pQueueCreateInfos[0].pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR);
   uint32_t queue_priority = DRM_LOONGGPU_QUEUE_PRIORITY_HIGH;
   if (global) {
      const bool priority_supported =
         pdev->info.features & DRM_LOONGGPU_FEATURE_QUEUE_PRIORITY;
      switch (global->globalPriority) {
      case VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR:
         if (!priority_supported)
            return vk_error(pdev, VK_ERROR_INITIALIZATION_FAILED);
         queue_priority = DRM_LOONGGPU_QUEUE_PRIORITY_LOW;
         break;
      case VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR:
         queue_priority = DRM_LOONGGPU_QUEUE_PRIORITY_NORMAL;
         break;
      case VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR:
         break;
      case VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR:
         return vk_error(pdev, VK_ERROR_NOT_PERMITTED_KHR);
      default:
         return vk_error(pdev, VK_ERROR_INITIALIZATION_FAILED);
      }
   }

   struct loonggpu_device *device =
      vk_zalloc2(&instance->vk.alloc, pAllocator, sizeof(*device), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!device)
      return vk_error(pdev, VK_ERROR_OUT_OF_HOST_MEMORY);

   device->queues = vk_zalloc2(&instance->vk.alloc, pAllocator,
                               total_queues * sizeof(*device->queues), 8,
                               VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!device->queues) {
      vk_free2(&instance->vk.alloc, pAllocator, device);
      return vk_error(pdev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   struct vk_device_dispatch_table dispatch_table;
   vk_device_dispatch_table_from_entrypoints(
      &dispatch_table, &loonggpu_device_entrypoints, true);

   if (mtx_init(&device->address_buffers_lock, mtx_plain) != thrd_success) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_alloc;
   }
   simple_mtx_init(&device->descriptor_lock, mtx_plain);
   device->sparse_backend = pdev->sparse;
   simple_mtx_init(&device->sparse_lock, mtx_plain);
   simple_mtx_init(&device->depth_clear_lock, mtx_plain);
   list_inithead(&device->address_buffers);
   result = vk_device_init(&device->vk, &pdev->vk, &dispatch_table,
                           pCreateInfo, pAllocator);
   if (result != VK_SUCCESS)
      goto fail_address_buffers;

   if (!global && (device->vk.enabled_extensions.KHR_global_priority ||
                   device->vk.enabled_extensions.EXT_global_priority))
      queue_priority = DRM_LOONGGPU_QUEUE_PRIORITY_NORMAL;

   const bool capture_replay = device->vk.enabled_features.bufferDeviceAddressCaptureReplay;
   struct loonggpu_winsys *ws = loonggpu_winsys_acquire_shared(pdev->render_fd, capture_replay);
   if (!ws) {
      result = errno == ENOMEM ? VK_ERROR_OUT_OF_HOST_MEMORY :
               errno == ENOSPC ? VK_ERROR_TOO_MANY_OBJECTS : VK_ERROR_INITIALIZATION_FAILED;
   } else {
      result = loonggpu_vk_device_create(ws, queue_priority, &device->core);
   }
   if (result != VK_SUCCESS)
      goto fail_ws;

   if (device->vk.memory_report_count) {
      device->core->report_memory = loonggpu_report_internal_memory;
      device->core->memory_report_data = &device->vk;
   }

   device->vk.command_buffer_ops = &loonggpu_cmd_buffer_ops;
   vk_device_set_drm_fd(&device->vk, loonggpu_winsys_fd(ws));
   /* Empty unordered WSI submits only forward semaphore payloads. */
   device->vk.copy_sync_payloads = vk_drm_syncobj_copy_payloads;
   if (!device->vk.sync) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_device;
   }
   device->vk.check_status = loonggpu_device_check_status;
   device->vk.get_timestamp = loonggpu_get_timestamp;
   vk_device_enable_threaded_submit(&device->vk);

   result = loonggpu_create_queues(device, pCreateInfo);
   if (result != VK_SUCCESS)
      goto fail_device;

   result = loonggpu_vk_bo_create(device->core,
      LOONG_BORDER_TABLE_SIZE + LOONG_BORDER_TABLE_PREAMBLE_DWORDS * sizeof(uint32_t),
      0, &device->border_table);
   if (result != VK_SUCCESS)
      goto fail_device;
   loonggpu_border_table_init(device->border_table->map);
   loong_cmd_emit_border_table_preamble(
      (uint32_t *)((uint8_t *)device->border_table->map + LOONG_BORDER_TABLE_SIZE),
      device->border_table->gpu_va);

   /* Each resolve layer gets its own pipeline state but can reuse the
    * format-specific program on this device. */
   const struct vk_pipeline_cache_create_info cache_info = {.skip_disk_cache = true};
   device->resolve_cache = vk_pipeline_cache_create(&device->vk, &cache_info, NULL);
   *pDevice = loonggpu_device_to_handle(device);

   return VK_SUCCESS;

fail_device:
   for (uint32_t i = 0; i < device->queue_count; i++) {
      vk_queue_finish(&device->queues[i].vk);
      loonggpu_winsys_syncobj_destroy(device->core->ws, device->queues[i].serial);
   }
   if (device->normal_gfx_queue)
      loonggpu_winsys_queue_destroy(ws, device->normal_gfx_queue);
   loonggpu_vk_bo_destroy(device->core, device->border_table);
   loonggpu_vk_device_destroy(device->core);
fail_ws:
   vk_device_finish(&device->vk);
   loonggpu_winsys_release_shared(ws, capture_replay);
fail_address_buffers:
   if (device->sparse_holes)
      loonggpu_winsys_bo_destroy(device->core->ws, device->sparse_holes);
   loonggpu_depth_clear_finish(device);
   simple_mtx_destroy(&device->sparse_lock);
   simple_mtx_destroy(&device->descriptor_lock);
   mtx_destroy(&device->address_buffers_lock);
fail_alloc:
   vk_free2(&instance->vk.alloc, pAllocator, device->queues);
   vk_free2(&instance->vk.alloc, pAllocator, device);

   return result;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyDevice(VkDevice _device,
                       const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   if (!device)
      return;

   struct loonggpu_instance *instance =
      container_of(device->vk.physical->instance, struct loonggpu_instance, vk);

   for (uint32_t i = 0; i < device->queue_count; i++)
      vk_queue_finish(&device->queues[i].vk);

   loonggpu_vk_device_wait_idle(device->core);
   for (uint32_t i = 0; i < device->queue_count; i++) {
      struct loonggpu_queue *queue = &device->queues[i];
      loonggpu_job_destroy(queue->last_submit);
      for (unsigned a = 0; a < ARRAY_SIZE(queue->transfer_staging); a++)
         loonggpu_vk_bo_destroy(device->core, queue->transfer_staging[a]);
      for (unsigned a = 0; a < LOONGGPU_GFX_ARENA_SLOTS; a++)
         loonggpu_vk_bo_destroy(device->core, queue->gfx_arenas[a]);
      for (unsigned a = 0; a < LOONGGPU_COMPUTE_ARENA_SLOTS; ++a) {
         loonggpu_vk_bo_destroy(device->core, queue->compute_arena[a]);
         queue->compute_arena[a] = NULL;
      }
      loonggpu_winsys_syncobj_destroy(device->core->ws, queue->serial);
   }

   loonggpu_depth_clear_finish(device);
   if (device->resolve_cache)
      vk_pipeline_cache_destroy(device->resolve_cache, NULL);
   loonggpu_vk_bo_destroy(device->core, device->border_table);
   if (device->normal_gfx_queue)
      loonggpu_winsys_queue_destroy(device->core->ws, device->normal_gfx_queue);
   struct loonggpu_winsys *ws = device->core->ws;
   loonggpu_vk_device_destroy(device->core);
   const bool capture_replay = device->vk.enabled_features.bufferDeviceAddressCaptureReplay;
   vk_device_finish(&device->vk);
   simple_mtx_destroy(&device->sparse_lock);
   simple_mtx_destroy(&device->descriptor_lock);
   mtx_destroy(&device->address_buffers_lock);
   loonggpu_winsys_release_shared(ws, capture_replay);
   vk_free2(&instance->vk.alloc, pAllocator, device->queues);
   vk_free2(&instance->vk.alloc, pAllocator, device);
}

/* Application signals belong to the entire submit. Publish them once, after
 * the queue tail, including for zero-command-buffer submissions. One output
 * slot is the queue timeline; common winsys reserves its own exact completion.
 * Larger signal sets are split into ordered native zero-IB frames. */
static VkResult
loonggpu_queue_signal(struct loonggpu_queue *queue,
                      struct drm_loonggpu_sync *inputs, uint32_t wait_count,
                      const struct drm_loonggpu_sync *signals, uint32_t signal_count)
{
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(&queue->vk);
   struct drm_loonggpu_sync outputs[15];
   if (!queue->serial)
      return VK_ERROR_INITIALIZATION_FAILED;
   uint32_t offset = 0;
   do {
      if (queue->serial_point == UINT64_MAX)
         return VK_ERROR_DEVICE_LOST;
      uint32_t in_count = wait_count;
      if (queue->serial_point)
         inputs[in_count++] = (struct drm_loonggpu_sync){
            .handle = queue->serial, .flags = DRM_LOONGGPU_SYNC_TIMELINE,
            .point = queue->serial_point};
      uint32_t n = MIN2(signal_count - offset, 14);
      if (n) memcpy(outputs, signals + offset, n * sizeof(*outputs));
      outputs[n] = (struct drm_loonggpu_sync){.handle = queue->serial,
         .flags = DRM_LOONGGPU_SYNC_TIMELINE, .point = queue->serial_point + 1};
      struct loonggpu_job *job;
      VkResult result = loonggpu_vk_submit_queue_tail(device->core,
                                                     loonggpu_queue_gfx_id(device, queue),
                                                     inputs, in_count,
                                                     outputs, n + 1, &job);
      if (result != VK_SUCCESS)
         return result;
      loonggpu_job_destroy(queue->last_submit);
      queue->last_submit = job;
      queue->serial_point++;
      offset += n;
   } while (offset < signal_count);
   return VK_SUCCESS;
}

static VkResult
loonggpu_queue_wait_serial(struct loonggpu_queue *queue)
{
   if (!queue->serial_point)
      return VK_SUCCESS;
   struct vk_device *vk = queue->vk.base.device;
   struct loonggpu_physical_device *pdev =
      container_of(vk->physical, struct loonggpu_physical_device, vk);
   struct vk_drm_syncobj serial = {
      .base = {.type = &pdev->drm_sync_type, .flags = VK_SYNC_IS_TIMELINE},
      .syncobj = queue->serial,
   };
   return vk_sync_wait(vk, &serial.base, queue->serial_point,
                       VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
}

/* CPU transfer commands run on the submit worker, after application waits and
 * this queue's previous GPU work. No device-wide mutex is held while waiting. */
static VkResult
loonggpu_queue_wait_cpu(struct loonggpu_queue *queue,
                        struct vk_queue_submit *submit)
{
   VkResult result = vk_sync_wait_many(queue->vk.base.device, submit->wait_count,
                                       submit->waits, VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
   return result == VK_SUCCESS ? loonggpu_queue_wait_serial(queue) : result;
}

static bool
loonggpu_native_sync(struct vk_sync *sync, uint64_t value,
                     struct drm_loonggpu_sync *native)
{
   struct vk_drm_syncobj *drm = vk_sync_as_drm_syncobj(sync);
   if (!drm)
      return false;
   bool timeline = sync->flags & VK_SYNC_IS_TIMELINE;
   *native = (struct drm_loonggpu_sync){.handle = drm->syncobj,
      .flags = timeline ? DRM_LOONGGPU_SYNC_TIMELINE : 0,
      .point = timeline ? value : 0};
   return true;
}

static bool
loonggpu_view_needs_refresh(const struct loonggpu_image_view *view)
{
   return view && (view->block_texel || view->image->packed_view_shadow);
}

/* With no device this only checks whether the queue needs a CPU wait.
 * Revisit the live slots after the wait, keeping each view and its backing
 * valid through the CPU refresh. */
static bool
loonggpu_refresh_storage_views(const struct loonggpu_descriptor_state *state,
                               struct vk_device *device, bool *needed)
{
   *needed = false;
   for (uint32_t s = 0; s < MIN2(state->count, LOONGGPU_DESCRIPTOR_SETS); s++) {
      if (!state->sets[s] || !loonggpu_descriptor_state_valid(state, s))
         continue;
      const struct loonggpu_descriptor_set *set = state->sets[s];
      simple_mtx_t *lock = loonggpu_set_descriptor_lock(set);
      simple_mtx_lock(lock);
      for (uint32_t i = 0; i < set->slot_count; i++) {
         const struct loonggpu_descriptor_image_write *write = &set->image_writes[i];
         const struct loonggpu_image_view *view = write->view;
         if (write->type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || !view || !view->image ||
             !(view->image->memory || view->image->owned_bo) || !loonggpu_view_needs_refresh(view))
            continue;
         *needed = true;
         if (!device) {
            simple_mtx_unlock(lock);
            return true;
         }
         if (!loonggpu_refresh_image_view(device, view, 0, view->vk.layer_count)) {
            simple_mtx_unlock(lock);
            return false;
         }
      }
      simple_mtx_unlock(lock);
   }
   return true;
}

static bool
loonggpu_draw_needs_refresh(const struct loonggpu_recorded_draw *draw)
{
   for (unsigned i = 0; i < draw->color_count; i++)
      if (loonggpu_view_needs_refresh(draw->colors[i]))
         return true;

   bool needed;
   loonggpu_refresh_storage_views(&draw->descriptors, NULL, &needed);
   return needed;
}

static uint32_t loonggpu_draw_layer_pass_count(const struct loonggpu_recorded_draw *draw);

static VkResult
loonggpu_queue_refresh_image_views(struct loonggpu_queue *queue,
                                   struct vk_queue_submit *submit,
                                   const struct loonggpu_descriptor_state *state,
                                   const struct loonggpu_recorded_draw *draw)
{
   bool needed;
   if (!draw) {
      loonggpu_refresh_storage_views(state, NULL, &needed);
      if (!needed)
         return VK_SUCCESS;
   }

   VkResult result = loonggpu_queue_wait_cpu(queue, submit);
   if (result != VK_SUCCESS)
      return result;

   /* Update the derived sampling surface before later work can read it. */
   if (draw) {
      for (unsigned i = 0; i < draw->color_count; i++) {
         const struct loonggpu_image_view *color = draw->colors[i];
         if (!loonggpu_view_needs_refresh(color))
            continue;
         if (draw->view_mask) {
            u_foreach_bit(layer, draw->view_mask) {
               if (!loonggpu_refresh_image_view(queue->vk.base.device, color, layer, 1))
                  return VK_ERROR_DEVICE_LOST;
            }
         } else {
            const unsigned layers = loonggpu_draw_layer_pass_count(draw);
            const unsigned first = layers > 1 ? 0 : draw->layer;
            if (!loonggpu_refresh_image_view(queue->vk.base.device, color, first, layers))
               return VK_ERROR_DEVICE_LOST;
         }
      }
   }
   return loonggpu_refresh_storage_views(state, queue->vk.base.device, &needed) ?
      VK_SUCCESS : VK_ERROR_DEVICE_LOST;
}

/* Vulkan has no semaphore-wait limit corresponding to a single EXEC ioctl.
 * Fold oversized wait sets into the existing queue timeline, without waiting
 * on the CPU or publishing application signals early. Each frame reserves one
 * input for its predecessor; its successful admission advances serial_point,
 * so the caller's partial-submission error handling also covers this preamble.
 * inputs has one spare entry. Consume from the end so appending the serial
 * dependency cannot overwrite an input that has not been captured yet. */
static VkResult
loonggpu_queue_fold_waits(struct loonggpu_queue *queue,
                         struct drm_loonggpu_sync *inputs, uint32_t *wait_count)
{
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(&queue->vk);
   const struct loonggpu_drm_info *info = loonggpu_winsys_info(device->core->ws);
   const uint32_t limit = (info->features & DRM_LOONGGPU_FEATURE_LARGE_SYNC_INPUTS) ?
      DRM_LOONGGPU_MAX_SYNC_INPUTS : 16;
   if (*wait_count < limit)
      return VK_SUCCESS;
   if (!queue->serial)
      return VK_ERROR_INITIALIZATION_FAILED;

   while (*wait_count) {
      if (queue->serial_point == UINT64_MAX)
         return VK_ERROR_DEVICE_LOST;
      const uint32_t n = MIN2(*wait_count, limit - 1);
      struct drm_loonggpu_sync *batch = inputs + *wait_count - n;
      uint32_t in_count = n;
      if (queue->serial_point)
         batch[in_count++] = (struct drm_loonggpu_sync){
            .handle = queue->serial, .flags = DRM_LOONGGPU_SYNC_TIMELINE,
            .point = queue->serial_point};
      struct drm_loonggpu_sync output = {
         .handle = queue->serial, .flags = DRM_LOONGGPU_SYNC_TIMELINE,
         .point = queue->serial_point + 1};
      VkResult result = loonggpu_vk_submit_tracked(device->core,
         loonggpu_queue_gfx_id(device, queue), NULL, 0, batch, in_count, &output, 1, NULL, 0);
      if (result != VK_SUCCESS)
         return result;
      queue->serial_point++;
      *wait_count -= n;
   }
   return VK_SUCCESS;
}

/* Each batch owns immutable state in one backing allocation. The slices are
 * borrowed CPU/GPU views, never separate BO owners. Common captures the backing
 * VA/token once and retains it through exact completion and safe retirement. */
struct loonggpu_gfx_batch {
   struct loonggpu_vk_bo *storage;
   /* False when the queue's pool owns the storage: a pooled batch is not
    * destroyed by the submit that borrowed it. */
   bool owns_storage;
   struct loonggpu_vk_bo **replacement;
   /* One page-aligned slot per draw, with space for its private root and
    * for a resource table only if it owns the descriptor snapshot. */
   uint64_t draw_offset[LOONGGPU_GFX_BATCH_DRAWS];
   uint32_t resource_owner[LOONGGPU_GFX_BATCH_DRAWS];
   struct loonggpu_vk_bo roots[LOONGGPU_GFX_BATCH_DRAWS];
   struct loonggpu_vk_bo resources[LOONGGPU_GFX_BATCH_DRAWS];
   struct loonggpu_vk_bo ibs[LOONGGPU_GFX_BATCH_DRAWS];
};

static struct loonggpu_vk_bo
loonggpu_gfx_slice(const struct loonggpu_vk_bo *storage, uint64_t offset,
                    uint64_t size)
{
   assert(offset <= storage->size && size <= storage->size - offset);
   return (struct loonggpu_vk_bo) {
      .bo = storage->bo, .va = storage->va + offset,
      .gpu_va = storage->gpu_va + offset, .size = size,
      .map = (uint8_t *)storage->map + offset,
   };
}

/* Ordinary bindings are immutable while a submit can access them. Bindings
 * that allow updates during execution retain the per-draw packing path. */
static bool
loonggpu_gfx_same_descriptors(const struct loonggpu_recorded_draw *a,
                              const struct loonggpu_recorded_draw *b)
{
   const struct loonggpu_descriptor_state *x = &a->descriptors;
   const struct loonggpu_descriptor_state *y = &b->descriptors;
   if (x->count != y->count || x->count > LOONGGPU_DESCRIPTOR_SETS ||
       a->view_index != b->view_index)
      return false;

   for (uint32_t s = 0; s < x->count; s++) {
      if (x->sets[s] != y->sets[s])
         return false;
      if (!x->sets[s])
         continue;
      if (x->pools[s] != y->pools[s] || x->generations[s] != y->generations[s] ||
          x->serials[s] != y->serials[s] || x->slots[s] != y->slots[s] ||
          !loonggpu_descriptor_state_valid(x, s) ||
          (x->pools[s]->flags & VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT) ||
          x->dynamic_counts[s] != y->dynamic_counts[s] ||
          x->dynamic_counts[s] > LOONGGPU_DYNAMIC_DESCRIPTORS ||
          memcmp(x->dynamic_offsets[s], y->dynamic_offsets[s],
                 x->dynamic_counts[s] * sizeof(x->dynamic_offsets[s][0])))
         return false;
      for (uint32_t w = 0; w < x->sets[s]->layout->binding_count; w++) {
         if (x->sets[s]->layout->bindings[w].flags &
             VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT)
            return false;
      }
   }
   return true;
}

static VkResult
loonggpu_gfx_batch_prepare(struct loonggpu_vk_device *core,
                            struct loonggpu_queue *queue, uint32_t count,
                            const struct loonggpu_recorded_draw *draws,
                            struct loonggpu_gfx_batch *batch)
{
   if (!count)
      return VK_SUCCESS;
   const uint64_t page = loonggpu_winsys_info(core->ws)->gpu_page_size;
   if (!page || (page & (page - 1)) || count > LOONGGPU_GFX_BATCH_DRAWS)
      return VK_ERROR_UNKNOWN;
   const uint64_t root_offset = 4096;
   uint64_t root_sizes[LOONGGPU_GFX_BATCH_DRAWS];
   uint64_t resource_offsets[LOONGGPU_GFX_BATCH_DRAWS];
   uint64_t resource_sizes[LOONGGPU_GFX_BATCH_DRAWS];
   /* Every IB starts at a GPU page boundary, including later draws. Root and
    * resource pointers preserve their existing 256-byte hardware alignment. */
   uint64_t bytes = 0;
   for (uint32_t i = 0; i < count; i++) {
      uint32_t owner = 0;
      for (; owner < i; owner++) {
         if (batch->resource_owner[owner] == owner &&
             loonggpu_gfx_same_descriptors(&draws[owner], &draws[i]))
            break;
      }
      batch->resource_owner[i] = owner;
      resource_sizes[i] = owner == i ? LOONGGPU_GRAPHICS_TABLE_OFFSET +
         loonggpu_descriptor_state_table_bytes(&draws[i].descriptors) : 0;
      root_sizes[i] = draws[i].geometry ? LOONGGPU_GFX_ROOT_SIZE_WITH_GEOMETRY :
                                             LOONGGPU_GFX_ROOT_SIZE;
      resource_offsets[i] = root_offset + ALIGN_POT(root_sizes[i], 256);
      const uint64_t stride = ALIGN_POT(resource_offsets[i] + resource_sizes[i], page);
      if (stride > SIZE_MAX - bytes)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      batch->draw_offset[i] = bytes;
      bytes += stride;
   }
   /* Pick the smallest idle arena that fits. If none fits, stage a new
    * allocation and replace an idle undersized slot only after acceptance.
    * Leave busy arenas for retirement, even when the pool is full. */
   const unsigned slots = lco_env_flag("LOONGGPU_GFX_SINGLE_ARENA") ?
      1 : ARRAY_SIZE(queue->gfx_arenas);
   struct loonggpu_vk_bo **empty = NULL, **undersized = NULL;
   for (unsigned i = 0; i < slots; i++) {
      struct loonggpu_vk_bo **slot = &queue->gfx_arenas[i];
      struct loonggpu_vk_bo *arena = *slot;
      if (!arena) {
         if (!empty)
            empty = slot;
         continue;
      }
      if (!loonggpu_vk_bo_idle(arena))
         continue;
      if (arena->size >= bytes) {
         if (!batch->storage || arena->size < batch->storage->size)
            batch->storage = arena;
      } else if (!undersized || arena->size < (*undersized)->size) {
         undersized = slot;
      }
   }
   if (!batch->storage) {
      batch->replacement = empty ? empty : undersized;
      /* The CPU fills the arena before each EXEC. On LG200, GTT keeps
       * these writes off the device-local mapping. */
      uint32_t domain = debug_get_bool_option("LOONGGPU_GFX_BO_GTT", true) ? 0 :
         DRM_LOONGGPU_GEM_CREATE_DEVICE_LOCAL;
      VkResult result = loonggpu_vk_bo_create(core, bytes, domain, &batch->storage);
      if (result != VK_SUCCESS)
         return result;
      /* The submit that created it owns it until the GPU has accepted the
       * batch; only then does it become the pool's, so a rejected submission
       * leaves no new reference behind. */
      batch->owns_storage = true;
   }
   for (uint32_t i = 0; i < count; i++) {
      uint64_t base = batch->draw_offset[i];
      batch->ibs[i] = loonggpu_gfx_slice(batch->storage, base, 4096);
      batch->roots[i] = loonggpu_gfx_slice(batch->storage, base + root_offset,
                                         root_sizes[i]);
      const uint32_t owner = batch->resource_owner[i];
      batch->resources[i] = loonggpu_gfx_slice(batch->storage,
         batch->draw_offset[owner] + resource_offsets[owner], resource_sizes[owner]);
   }
   return VK_SUCCESS;
}

static VkResult
loonggpu_queue_draw_batch(struct loonggpu_queue *queue, struct vk_queue_submit *submit,
                          struct loonggpu_cmd_buffer *cmd,
                          const struct loonggpu_recorded_draw *draws, uint32_t draw_count,
                          struct drm_loonggpu_sync *inputs, uint32_t wait_count,
                          struct loonggpu_query_pool *query_pool,
                          int32_t query_begin, int32_t query_end)
{
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(&queue->vk);
   if (!queue->serial || queue->serial_point == UINT64_MAX)
      return VK_ERROR_DEVICE_LOST;
   uint32_t input_count = wait_count;
   if (queue->serial_point)
      inputs[input_count++] = (struct drm_loonggpu_sync){.handle = queue->serial,
         .flags = DRM_LOONGGPU_SYNC_TIMELINE, .point = queue->serial_point};
   struct drm_loonggpu_sync serial = {.handle = queue->serial,
      .flags = DRM_LOONGGPU_SYNC_TIMELINE, .point = queue->serial_point + 1};
   VkResult result;
   /* Zeroed: only addr/size_dw are filled per draw, and the kernel
    * rejects nonzero flags/pad - an uninitialized array handed it
    * stack garbage (real-mode EXEC returned -EINVAL). */
   struct drm_loonggpu_exec_ib ibs[LOONGGPU_GFX_BATCH_DRAWS] = { 0 };
   struct loonggpu_submit_views submit_views = {.alloc = &device->vk.alloc};
   bool build_failed = false;
   bool uses_border_table = false;
   VkResult build_result = VK_ERROR_UNKNOWN;
   struct loonggpu_draw_manifest draw_info[LOONGGPU_GFX_BATCH_DRAWS] = { 0 };
   char error[192] = "";

   /* Each physical draw has its own 4 KiB IB slice. Its last 64-bit word
    * is outside the submitted packet span and can receive one counter. */
   const size_t counter_offset = 4096 - sizeof(uint64_t);
   uint32_t measured = 0, vertex_draws = 0, fragment_draws = 0;
   for (unsigned i = 0; i < draw_count; i++) {
      if (draws[i].gs_primitives && !draws[i].replay_layer_records)
         measured |= BITFIELD_BIT(i);
      if (draws[i].fs_invocations)
         fragment_draws |= BITFIELD_BIT(i);
      if (loonggpu_draw_counts_vertices(&draws[i]))
         vertex_draws |= BITFIELD_BIT(i);
   }
   const unsigned access = LOONGGPU_RESOURCE_ACCESS_READ |
                           ((measured || vertex_draws || fragment_draws) ? LOONGGPU_RESOURCE_ACCESS_WRITE : 0);
   struct loonggpu_gfx_batch batch = {0};
   build_result = loonggpu_gfx_batch_prepare(device->core, queue, draw_count,
                                             draws, &batch);
   if (build_result != VK_SUCCESS) {
      build_failed = true;
      snprintf(error, sizeof(error), "graphics state allocation or layout failed");
   } else if (batch.storage &&
              !loonggpu_submit_add_bo(device->core->ws, &submit_views, batch.storage, access)) {
      build_failed = true;
      build_result = loonggpu_submit_views_error(&submit_views);
      snprintf(error, sizeof(error), "graphics state capture failed");
   }

   const char *dump_dir = getenv("LOONGGPU_DUMP_DIR");
   const bool compact = draw_count > 1 && !query_pool && !measured &&
      !vertex_draws && !fragment_draws && !dump_dir &&
      !lco_env_flag("LOONG_FULL_STATE");
   uint32_t envelopes[2][LOONG_FULL_STATE_IB_DWORDS];
   uint32_t ib_count = 0;
   uint32_t *active_ib = NULL;

   for (uint32_t draw = 0;
        !build_failed && draw < draw_count; draw++) {
      struct loonggpu_vk_bo *root_bo = NULL, *resource_bo = NULL;
      struct loonggpu_vk_bo *ib_bo = NULL;
      struct loonggpu_draw_manifest manifest_info = { 0 };
      size_t ib_dwords = 0;

      ib_bo = &batch.ibs[draw];

      const uint32_t owner = batch.resource_owner[draw];
      uint32_t *envelope = compact ? envelopes[draw % 2] : ib_bo->map;
      build_result = loonggpu_draw_build_and_emit(
             device, cmd, &draws[draw], &manifest_info,
             envelope, compact ? ARRAY_SIZE(envelopes[0]) : 1024, &ib_dwords,
             &root_bo, &resource_bo,
             &batch.roots[draw], &batch.resources[draw],
             owner != draw ? &draw_info[owner].uses_border_table : NULL,
             error, sizeof(error));
      if (build_result != VK_SUCCESS) {
         build_failed = true;
         break;
      }
      assert(root_bo == &batch.roots[draw] && resource_bo == &batch.resources[draw]);

      /* The query packets ride in the draw's own state record: a standalone
       * begin does not restart the counter, an embedded one does. */
      struct loong_draw_query counters[2];
      unsigned counter_count = 0;
      if (query_pool) {
         const bool begin = draw == 0 && query_begin >= 0;
         const bool end = draw + 1 == draw_count && query_end >= 0;
         uint64_t address = 0;

         if (begin || end)
            address = query_pool->bo->gpu_va +
                      (uint64_t)(begin ? query_begin : query_end) *
                         sizeof(uint64_t);
         if (begin || end)
            counters[counter_count++] = (struct loong_draw_query){
               .selector = loonggpu_query_pool_selector(), .address = address, .begin = begin, .end = end,
            };
      }
      if (measured & BITFIELD_BIT(draw)) {
         counters[counter_count++] = (struct loong_draw_query){
            .selector = 0x2000, .address = ib_bo->gpu_va + counter_offset, .begin = true, .end = true,
         };
      }
      if (!loong_cmd_embed_queries(ib_bo->map, counter_offset / sizeof(uint32_t), &ib_dwords,
                                   counters, counter_count)) {
         build_failed = true;
         build_result = VK_ERROR_UNKNOWN;
         snprintf(error, sizeof(error), "query packets did not fit the draw IB");
         break;
      }

      bool appended = false;
      if (compact && active_ib) {
         size_t active_dwords = ibs[ib_count - 1].size_dw;
         appended = loong_cmd_append_draw(active_ib, ib_bo->size / sizeof(uint32_t),
                                          &active_dwords, envelopes[(draw - 1) % 2],
                                          envelope);
         ibs[ib_count - 1].size_dw = active_dwords;
      }
      if (!appended) {
         active_ib = ib_bo->map;
         if (compact)
            memcpy(active_ib, envelope, ib_dwords * sizeof(*envelope));
         ibs[ib_count++] = (struct drm_loonggpu_exec_ib) {
            .addr = ib_bo->va, .size_dw = ib_dwords,
         };
      }
      if (!loonggpu_submit_add_draw_resources(
             device->core->ws, cmd, &draws[draw], owner == draw, &submit_views)) {
         build_failed = true;
         build_result = loonggpu_submit_views_error(&submit_views);
         snprintf(error, sizeof(error), "submission resource allocation or stale view");
         break;
      }
      draw_info[draw] = manifest_info;
      uses_border_table |= manifest_info.uses_border_table;
   }

   if (!build_failed && query_end >= 0 &&
       !loonggpu_submit_add_bo(device->core->ws, &submit_views,
                               query_pool->bo, LOONGGPU_RESOURCE_ACCESS_WRITE)) {
      build_failed = true;
      build_result = loonggpu_submit_views_error(&submit_views);
      snprintf(error, sizeof(error), "query writeback capture failed");
   }

   if (!build_failed && uses_border_table &&
       !loonggpu_submit_add_bo(device->core->ws, &submit_views,
                               device->border_table, LOONGGPU_RESOURCE_ACCESS_READ)) {
      build_failed = true;
      build_result = loonggpu_submit_views_error(&submit_views);
      snprintf(error, sizeof(error), "border table capture failed");
   }

   if (build_failed) {
      loonggpu_submit_views_finish(&submit_views);
      if (getenv("LOONGGPU_DEBUG"))
         fprintf(stderr, "loonggpu: graphics submit: %s\n", error);
      if (batch.owns_storage)
         loonggpu_vk_bo_destroy(device->core, batch.storage);
      /* The queue caller promotes recoverable resource failures after any
       * accepted frame or CPU side effect to device loss. A failure to build
       * valid recorded work is not an allocation
       * rejection, and must leave the Vulkan device persistently lost. */
      if (build_result == VK_ERROR_OUT_OF_HOST_MEMORY ||
          build_result == VK_ERROR_OUT_OF_DEVICE_MEMORY)
         return vk_errorf(device, build_result, "graphics submit: %s", error);
      return vk_device_set_lost(&device->vk, "graphics submit: %s", error);
   }

   if (dump_dir) {
      /* Real-mode debugging: the IB bytes are the only record of what
       * the pipe was handed, so dump them when a dump dir is set.
       * The submit counter keeps every submission's copy: comparing
       * two submissions of the same recorded buffer is how a
       * "first one works, later ones do not" difference is localised
       * to the client or the engine. */
      static uint32_t real_submit;

      for (uint32_t draw = 0; draw < draw_count; draw++) {
         char path[512], name[96];

         snprintf(name, sizeof(name), "submit%u_draw%u.ib",
                  real_submit, draw);
         snprintf(path, sizeof(path), "%s/%s", dump_dir, name);
         {
            FILE *ib = fopen(path, "wb");

            if (ib) {
               fwrite(batch.ibs[draw].map, 1,
                      (size_t)ibs[draw].size_dw * 4, ib);
               fclose(ib);
            }
         }

         snprintf(name, sizeof(name), "submit%u_draw%u.root",
                  real_submit, draw);
         snprintf(path, sizeof(path), "%s/%s", dump_dir, name);
         {
            FILE *root = fopen(path, "wb");

            if (root) {
               fwrite(batch.roots[draw].map, 1,
                      batch.roots[draw].size, root);
               fclose(root);
            }
         }
      }

      /* The same diagnostic record is useful for real submissions:
       * it lets a readback runner match the recorded draw with the
       * root/IB bytes captured above without a simulated device. */
      {
         char manifest_path[512];
         FILE *manifest;

         snprintf(manifest_path, sizeof(manifest_path), "%s/manifest.txt",
                  dump_dir);
         manifest = fopen(manifest_path, "a");
         if (manifest) {
            fprintf(manifest, "submit %u draws %u\n", real_submit,
                    draw_count);
            for (uint32_t draw = 0; draw < draw_count; draw++) {
               const struct loonggpu_draw_manifest *info = &draw_info[draw];

               fprintf(manifest,
                       "draw %u submit %u root submit%u_draw%u.root "
                       "push_off %u pc_size %u\n",
                       draw, real_submit, real_submit, draw,
                       (unsigned)LCO_ABI_PUSH_CONSTANT_OFFSET,
                       draws[draw].push[LOONGGPU_PUSH_VERTEX].size);
               fprintf(manifest,
                       "pushstage %u submit %u stage fragment push_off %u pc_size %u\n",
                       draw, real_submit,
                       (unsigned)(LOONGGPU_GFX_FRAGMENT_ROOT_OFFSET + LCO_ABI_PUSH_CONSTANT_OFFSET),
                       draws[draw].push[LOONGGPU_PUSH_FRAGMENT].size);
               fprintf(manifest,
                       "drawinfo %u submit %u count %u instances %u "
                       "index_size %u index_gpu_va %llu "
                       "index_client_va %llu restart %u colors %u "
                       "depth %u dwrite %u dfmt %u dcmp %u\n",
                       draw, real_submit, info->count,
                       info->instance_count, info->index_size,
                       (unsigned long long)info->index_gpu_va,
                       (unsigned long long)info->index_client_va,
                       info->restart ? 1u : 0u, info->color_count,
                       info->depth_enable ? 1u : 0u,
                       info->depth_write ? 1u : 0u,
                       info->depth_format, info->depth_compare);
            }
            fclose(manifest);
         }
      }
      real_submit++;
   }

   if (dump_dir) {
      /*
       * Dump the packed descriptor tables the draw reads.  This used to
       * live in the graphics diagnostics because GPU-visible memory
       * is not otherwise observable from the harness; the pool's table
       * is a host mapping on the device as well, so the same dump answers the same
       * question there - and on the device it is the only way to see
       * what a draw actually receives, which is how a descriptor that
       * was correct at update time and cleared before the draw was
       * eventually found.
       */
      static uint32_t sets_submit;
      char sets_path[512];
      FILE *sets;

      snprintf(sets_path, sizeof(sets_path), "%s/sets.txt", dump_dir);
      sets = fopen(sets_path, "a");
      if (sets) {
         for (uint32_t d = 0; d < draw_count; d++) {
            uint32_t table_offsets[LOONGGPU_DESCRIPTOR_SETS];
            loonggpu_descriptor_state_table_offsets(&draws[d].descriptors,
                                                    table_offsets);
            for (uint32_t s = 0; s < draws[d].descriptors.count; s++) {
               if (!draws[d].descriptors.sets[s])
                  continue;
               const uint32_t set_bytes =
                  loonggpu_descriptor_set_table_bytes(draws[d].descriptors.sets[s]);
               uint64_t offset = LOONGGPU_GRAPHICS_TABLE_OFFSET + table_offsets[s];
               const uint32_t *table = (const uint32_t *)((const uint8_t *)batch.resources[d].map + offset);
               fprintf(sets, "set %u draw %u submit %u va %llu", s, d, sets_submit,
                       (unsigned long long)(batch.resources[d].va + offset));
               for (uint32_t i = 0; i < set_bytes / 4; i++)
                  fprintf(sets, " %08x", table[i]);
               fprintf(sets, "\n");
            }
         }
         fclose(sets);
      }
      sets_submit++;
   }


   const bool buffer_device_address = device->vk.enabled_features.bufferDeviceAddress;
   if (buffer_device_address)
      mtx_lock(&device->address_buffers_lock);
   if (!buffer_device_address || loonggpu_submit_add_address_buffers(device, &submit_views)) {
      result = loonggpu_vk_submit_tracked(device->core,
                                          loonggpu_queue_gfx_id(device, queue),
                                          ibs, ib_count,
                                          inputs, input_count, &serial, 1,
                                          submit_views.data, submit_views.count);
   } else {
      result = loonggpu_submit_views_error(&submit_views);
   }
   if (buffer_device_address)
      mtx_unlock(&device->address_buffers_lock);
   loonggpu_submit_views_finish(&submit_views);
   /* Admission has captured backing ownership. Rejection releases only this
    * private batch; accepted or uncertain DMA retains its common owners.  A
    * batch the GPU accepted becomes the queue's pool BO: the captured
    * reference is what makes the next submit see it busy instead of rewriting
    * live state. */
   if (batch.owns_storage && result == VK_SUCCESS && batch.replacement) {
      loonggpu_vk_bo_destroy(device->core, *batch.replacement);
      *batch.replacement = batch.storage;
      batch.owns_storage = false;
   }
   if (result == VK_SUCCESS) {
      queue->serial_point++;
      if (measured || vertex_draws || fragment_draws)
         result = loonggpu_queue_wait_cpu(queue, submit);
      if (result == VK_SUCCESS) {
         u_foreach_bit(i, fragment_draws) {
            const uint8_t *root = batch.roots[i].map;
            const uint64_t *slot = (const uint64_t *)(root + LOONGGPU_GFX_FRAGMENT_ROOT_OFFSET +
                                                       LOONGGPU_FS_QUERY_RESULT_OFFSET);
            *draws[i].fs_invocations += __atomic_load_n(slot, __ATOMIC_ACQUIRE);
         }
         u_foreach_bit(i, vertex_draws) {
            const uint8_t *root = batch.roots[i].map;
            const uint64_t *slot = (const uint64_t *)(root + LOONGGPU_VS_QUERY_RESULT_OFFSET);
            *draws[i].vs_invocations += __atomic_load_n(slot, __ATOMIC_ACQUIRE);
         }
         u_foreach_bit(i, measured) {
            const uint64_t *slot = (const uint64_t *)((uint8_t *)batch.ibs[i].map + counter_offset);
            uint64_t generated = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
            /* Replay runs one internal GS per candidate, including empty
             * records. Layer priming is charged to those physical inputs. */
            if (draws[i].strip_replay)
               generated -= (uint64_t)draws[i].vertex_count * draws[i].geometry->binary.info.gs_prefix_primitives;
            *draws[i].gs_primitives += generated;
         }
      }
   }
   if (batch.owns_storage)
      loonggpu_vk_bo_destroy(device->core, batch.storage);
   return result;
}

static uint32_t
loonggpu_ia_primitive_count(VkPrimitiveTopology topology, uint32_t vertices)
{
   const uint32_t min_vertices = mesa_vertices_per_prim(vk_topology_to_mesa(topology));
   if (vertices < min_vertices)
      return 0;

   switch (topology) {
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
      return 1 + (vertices - min_vertices);
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
      return 1 + (vertices - min_vertices) / 2;
   default:
      return vertices / min_vertices;
   }
}

static VkResult
loonggpu_read_buffer(struct loonggpu_device *device, struct loonggpu_buffer *buffer,
                     uint64_t offset, void *out, uint64_t size)
{
   uint8_t *map;
   struct loonggpu_cpu_lease *lease;
   VkResult result = loonggpu_buffer_cpu_begin(device, buffer, offset, size,
                                               LOONGGPU_CPU_ACCESS_READ, &map, &lease);
   if (result != VK_SUCCESS)
      return result;
   result = vk_device_check_status(&device->vk);
   if (result == VK_SUCCESS)
      memcpy(out, map, size);
   int ret = loonggpu_winsys_bo_cpu_access_end(lease);
   if (ret)
      return vk_device_set_lost(&device->vk, "buffer read cache END failed: %d", ret);
   return result;
}

static VkResult
loonggpu_queue_clip_draw(struct loonggpu_queue *queue, struct vk_queue_submit *submit,
                         struct loonggpu_cmd_buffer *cmd,
                         const struct loonggpu_recorded_draw *draw,
                         struct drm_loonggpu_sync *inputs, uint32_t wait_count,
                         struct loonggpu_query_pool *pool, int32_t begin, int32_t end)
{
   const uint32_t elements = draw->indexed ? draw->index_count : draw->vertex_count;
   const uint64_t primitives = loonggpu_ia_primitive_count(draw->topology, elements);
   if (!draw->clipped_primitives || draw->replay_layer_records || draw->rasterizer_discard ||
       !primitives || !draw->instance_count)
      return loonggpu_queue_draw_batch(queue, submit, cmd, draw, 1, inputs, wait_count, pool, begin, end);

   const bool gs = draw->geometry != NULL;
   const struct loonggpu_geometry_stage *producer = gs ? draw->geometry : &draw->pipeline->geometry;
   if (!producer->clip_shader)
      return VK_ERROR_FEATURE_NOT_PRESENT;
   struct loonggpu_geometry_stage stage = {
      .shader = producer->clip_shader, .binary = producer->clip_binary,
      .broadcast_flat_outputs = producer->broadcast_flat_outputs,
   };
   const struct lco_shader_info *info = &stage.binary.info;
   const unsigned width = mesa_vertices_per_prim(vk_topology_to_mesa(draw->topology));
   /* A vertex shared by assembled primitives may run more than once.
    * Include incomplete input segments separated by primitive restart. */
   const uint64_t per_instance = gs ? primitives * info->gs_invocations :
                                      (uint64_t)elements * width;
   const uint64_t stride = ((gs ? 5 : 6) + info->clip_record_planes +
                            info->clip_record_cull_planes) * sizeof(uint32_t);
   const uint64_t per_block = stride * info->clip_record_vertices;
   if (!per_block || !per_instance ||
       per_instance > (UINT32_MAX - 8) / per_block / draw->instance_count)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   const uint32_t capacity = per_instance * draw->instance_count;
   const uint64_t bytes = 8 + per_block * capacity;
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(&queue->vk);
   struct loonggpu_recorded_draw part = *draw;
   void *indices = NULL;
   VkResult result;
   if (!gs && draw->indexed) {
      const unsigned index_size = draw->index_type == VK_INDEX_TYPE_UINT16 ? 2 : 4;
      const uint64_t index_bytes = (uint64_t)elements * index_size;
      uint64_t offset;
      if (__builtin_add_overflow(draw->index_offset, (uint64_t)draw->first_index * index_size, &offset))
         return VK_ERROR_UNKNOWN;
      indices = malloc(index_bytes);
      if (!indices)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      result = loonggpu_queue_wait_cpu(queue, submit);
      if (result == VK_SUCCESS)
         result = loonggpu_read_buffer(device, draw->index_buffer, offset, indices, index_bytes);
      if (result != VK_SUCCESS)
         goto out;
   }
   result = loonggpu_vk_bo_create(device->core, bytes, 0, &part.clip_records);
   if (result != VK_SUCCESS)
      goto out;
   memset(part.clip_records->map, 0, bytes);
   ((uint32_t *)part.clip_records->map)[1] = capacity - 1;
   if (gs)
      part.geometry = &stage;
   else
      part.vs_invocations = NULL; /* The capture header counts these invocations. */
   result = loonggpu_queue_draw_batch(queue, submit, cmd, &part, 1, inputs, wait_count, pool, begin, end);
   if (result == VK_SUCCESS)
      result = loonggpu_queue_wait_cpu(queue, submit);
   if (result == VK_SUCCESS) {
      const uint32_t *stream = part.clip_records->map;
      if (stream[0] > capacity)
         result = vk_device_set_lost(&device->vk, "clip query exceeded invocation capacity");
      else if (gs)
         *draw->clipped_primitives += loonggpu_count_gs_clip_records(stream, stream[0], info,
                                                                    draw->pipeline->depth_clip_disable,
                                                                    draw->pipeline->negative_one_to_one);
      else {
         result = loonggpu_count_vs_clip_records(stream, indices, draw, info);
         if (result == VK_SUCCESS && draw->vs_invocations)
            *draw->vs_invocations += stream[0];
      }
   }
   loonggpu_vk_bo_destroy(device->core, part.clip_records);
out:
   free(indices);
   return result;
}

static bool
loonggpu_draw_needs_logic_float(const struct loonggpu_recorded_draw *draw)
{
   return draw->pipeline->logic_float_targets && draw->logic_op != VK_LOGIC_OP_COPY &&
          draw->logic_op != VK_LOGIC_OP_NO_OP;
}

/* A private float MRT carries the same samples and write mask as the
 * application's float attachment. Its exponent has one bit complemented,
 * so values lost in the blend unit can be recovered after the draw. */
static VkResult
loonggpu_queue_logic_draw(struct loonggpu_queue *queue, struct vk_queue_submit *submit,
                          struct loonggpu_cmd_buffer *cmd,
                          const struct loonggpu_recorded_draw *record,
                          struct drm_loonggpu_sync *inputs, uint32_t wait_count,
                          struct loonggpu_query_pool *query_pool,
                          int32_t query_begin, int32_t query_end)
{
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(&queue->vk);
   struct loonggpu_recorded_draw draw = *record;
   VkResult result = VK_SUCCESS;
   u_foreach_bit(rt, draw.pipeline->logic_float_targets) {
      const struct loonggpu_image_view *view = draw.colors[rt];
      if (!view || (draw.disabled_color_targets & BITFIELD_BIT(rt)))
         continue;
      const struct loonggpu_image *image = view->image;
      const struct loonggpu_image_level *level = loonggpu_color_view_level(view);
      uint64_t size = level ? level->size : image->level_bytes;
      if (!loonggpu_color_view_tiled(view))
         size = MAX2(size, loonggpu_linear_color_target_size(
            level ? level->row_pitch : image->row_pitch, view->vk.extent.height));
      result = loonggpu_vk_bo_create(device->core, size, 0, &draw.logic_float_bo[rt]);
      if (result != VK_SUCCESS)
         goto out;
      memset(draw.logic_float_bo[rt]->map, 0, size);
   }
   result = loonggpu_queue_clip_draw(queue, submit, cmd, &draw, inputs, wait_count,
                                      query_pool, query_begin, query_end);
   if (result != VK_SUCCESS)
      goto out;
   result = loonggpu_queue_wait_cpu(queue, submit);
   if (result != VK_SUCCESS)
      goto out;
   u_foreach_bit(rt, draw.pipeline->logic_float_targets) {
      if (draw.logic_float_bo[rt] &&
          !loonggpu_restore_logic_float(device, draw.colors[rt], draw.layer, draw.logic_float_bo[rt],
                                        draw.deferred_colors ? draw.deferred_colors[rt] : NULL)) {
         result = vk_device_set_lost(&device->vk, "logic operation color writeback failed");
         break;
      }
   }
out:
   u_foreach_bit(rt, draw.pipeline->logic_float_targets)
      if (draw.logic_float_bo[rt])
         loonggpu_vk_bo_destroy(device->core, draw.logic_float_bo[rt]);
   return result;
}

static uint32_t
loonggpu_split_point_count(const struct loonggpu_recorded_draw *draw)
{
   const struct loonggpu_pipeline *pipeline = draw->pipeline;
   if (!pipeline || draw->strip_replay || draw->topology != VK_PRIMITIVE_TOPOLOGY_POINT_LIST ||
       draw->rasterizer_discard ||
       (!pipeline->vs_binary.info.writes_point_size &&
        !(pipeline->fs_binary.info.varying_inputs.slots & VARYING_BIT_PNTC)))
      return 0;

   const uint32_t points = draw->indexed ? draw->index_count : draw->vertex_count;
   return points > 1 || draw->instance_count > 1 ? points : 0;
}

static uint32_t
loonggpu_draw_layer_pass_count(const struct loonggpu_recorded_draw *draw)
{
   /* Refresh derived views for every potential layer of a captured draw.
    * The replay GS itself has no layer output: its draw selects one slice. */
   if (!draw->strip_replay && draw->geometry && draw->geometry->clip_layout &&
       draw->geometry->clip_layout->flat[VARYING_SLOT_LAYER] && !draw->rasterizer_discard)
      return MAX2(draw->layer_count, 1);
   if (draw->geometry && !draw->rasterizer_discard &&
       draw->geometry->binary.info.writes_layer && !draw->geometry->binary.info.layer_is_constant)
      return MAX2(draw->layer_count, 1);
   return 1;
}

/* Before a late shader with observable memory access, early stencil can
 * select the invocation if its candidate depth and coverage are already
 * known. The signed application test still follows that invocation. */
static bool
loonggpu_outline_can_gate_shader(const struct loonggpu_recorded_draw *draw)
{
   const struct lco_shader_info *fs = &draw->pipeline->fs_binary.info;
   return !fs->writes_depth && !fs->uses_discard && !fs->exports_coverage &&
          !draw->sample_pass_mask && draw->depth->image->vk.samples == VK_SAMPLE_COUNT_1_BIT;
}

/* Filled primitives yield one candidate per sample. A captured triangle
 * outline can yield one candidate from each of its three edges or points. */
static unsigned
loonggpu_signed_depth_primitive(const struct loonggpu_device *device,
                                const struct loonggpu_recorded_draw *draw)
{
   if (draw->internal_draw || !draw->depth || draw->rasterizer_discard || draw->query_counter_bo ||
       draw->color_count > LOONGGPU_MAX_COLOR_ATTACHMENTS || !vk_format_has_depth(draw->depth->vk.format))
      return 0;

   if (!draw->depth_bounds_test_enable) {
      if (!device->vk.enabled_extensions.EXT_depth_range_unrestricted || !draw->depth_test_enable ||
          !vk_format_has_float_depth(draw->depth->vk.format) || draw->depth_compare_op == VK_COMPARE_OP_NEVER)
         return 0;
      /* At 1x, coincident polygon points can mix the two source colors
       * even under ALWAYS. Select each occurrence before blending. */
      if (draw->depth_compare_op == VK_COMPARE_OP_ALWAYS &&
          !(draw->fill_mode == LG200_FILL_MODE_POINT && draw->pipeline->dual_source_color &&
            draw->depth->image->vk.samples == VK_SAMPLE_COUNT_1_BIT && draw->pipeline->outline_fs))
         return 0;
   }

   const struct lco_shader_info *fs = &draw->pipeline->fs_binary.info;
   if (fs->early_fragment_tests && (!draw->pipeline->depth_only_fs || draw->sample_pass_mask))
      return 0;

   if (draw->fill_mode != LG200_FILL_MODE_FILL) {
      if (!draw->geometry || !draw->geometry->clip_layout)
         return 0;
      if (draw->geometry->clip_layout->vertices == 3 && !fs->early_fragment_tests &&
          (fs->uses_ssbo || fs->uses_texture) && !loonggpu_outline_can_gate_shader(draw) &&
          (!draw->pipeline->outline_fs || draw->sample_pass_mask))
         return 0;
   }

   /* Each point sent to the replay GS addresses one independent primitive.
    * All application VS/GS effects have already run in the capture draw. */
   if (draw->geometry && draw->geometry->strip_capture && draw->geometry->clip_layout)
      return 1;
   if (draw->primitive_restart || draw->vs_invocations || draw->clipped_primitives || draw->layer_records)
      return 0;
   if (draw->geometry) {
      const struct lco_shader_info *gs = &draw->geometry->binary.info;
      if (draw->geometry->strip_capture || draw->strip_replay || gs->gs_emit_primitives != 1 ||
          draw->pipeline->api_gs_invocations > 1 || gs->writes_layer || gs->uses_primitive_id ||
          gs->uses_ssbo || gs->uses_texture || gs->uses_xfb)
         return 0;
   }
   const struct lco_shader_info *vs = &draw->pipeline->vs_binary.info;
   if (vs->uses_ssbo || vs->uses_texture || vs->uses_xfb ||
       (draw->instance_count > 1 && vs->uses_instance_id && draw->topology != VK_PRIMITIVE_TOPOLOGY_POINT_LIST) ||
       fs->uses_primitive_id)
      return 0;

   switch (draw->topology) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: return 1;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST: return 2;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST: return 3;
   default: return 0;
   }
}

static struct vk_stencil_test_face_state
loonggpu_outline_stencil(bool front)
{
   return (struct vk_stencil_test_face_state){
      .op = {.compare = VK_COMPARE_OP_EQUAL, .fail = VK_STENCIL_OP_INCREMENT_AND_CLAMP,
             .pass = front ? VK_STENCIL_OP_ZERO : VK_STENCIL_OP_INVERT},
      .reference = LOONGGPU_OUTLINE_STENCIL_REF, .compare_mask = UINT8_MAX, .write_mask = UINT8_MAX,
   };
}

static VkResult
loonggpu_queue_depth_pass(struct loonggpu_queue *queue, struct vk_queue_submit *submit,
                          struct loonggpu_cmd_buffer *cmd, struct loonggpu_recorded_draw *draw,
                          struct drm_loonggpu_sync *inputs, uint32_t wait_count)
{
   if (!draw->capture_early_depth && loonggpu_draw_needs_logic_float(draw))
      return loonggpu_queue_logic_draw(queue, submit, cmd, draw, inputs, wait_count, NULL, -1, -1);
   return loonggpu_queue_draw_batch(queue, submit, cmd, draw, 1, inputs, wait_count, NULL, -1, -1);
}

/* Capture interpolated depth before an early-test shader runs. For late
 * tests capture application colors and FragDepth together so shader stores
 * and atomics, including ones producing FragDepth, execute only once. */
static VkResult
loonggpu_queue_signed_depth_primitive(struct loonggpu_queue *queue, struct vk_queue_submit *submit,
                                    struct loonggpu_cmd_buffer *cmd,
                                    const struct loonggpu_recorded_draw *draw,
                                    struct loonggpu_vk_bo *candidate, VkRect2D area, uint8_t *mask,
                                    struct drm_loonggpu_sync *inputs, uint32_t wait_count)
{
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(&queue->vk);
   struct loonggpu_vk_bo *colors[LOONGGPU_MAX_COLOR_ATTACHMENTS] = {0};
   struct loonggpu_recorded_draw part = *draw;
   part.scissor = area;
   part.depth_test_enable = true;
   part.depth_bounds_test_enable = false;
   part.depth_compare_op = VK_COMPARE_OP_ALWAYS;
   part.depth_write_enable = true;
   part.sample_pass_depth = candidate;
   part.deferred_colors = colors;
   part.capture_early_depth = draw->pipeline->depth_only_fs != NULL;
   if (part.capture_early_depth) {
      part.fs_invocations = NULL;
      part.color_count = 0;
      part.disabled_color_targets = UINT8_MAX;
   }
   part.signed_depth_stencil_gate = draw->signed_depth_samples || draw->outline_occurrence;
   if (draw->outline_occurrence) {
      part.stencil_test_enable = true;
      part.outline_early_stencil = draw->outline_export ||
                                  (!part.capture_early_depth && loonggpu_outline_can_gate_shader(draw));
      /* Late, side-effect-free shading can repeat, including discard and
       * FragDepth. Count its invocations on the first occurrence pass. */
      if (!part.capture_early_depth && !part.outline_early_stencil && draw->outline_occurrence > 1)
         part.fs_invocations = NULL;
      part.stencil_front = loonggpu_outline_stencil(true);
      part.stencil_back = loonggpu_outline_stencil(false);
   } else if (draw->stencil_test_enable || draw->signed_depth_samples) {
      part.stencil_test_enable = true;
      /* Tag a covered sample with its facing even when the application's
       * stencil test would fail. An untouched sample retains its old byte. */
      part.stencil_front = (struct vk_stencil_test_face_state){
         .op = {.compare = VK_COMPARE_OP_ALWAYS, .pass = VK_STENCIL_OP_INCREMENT_AND_WRAP},
         .compare_mask = UINT8_MAX, .write_mask = UINT8_MAX,
      };
      part.stencil_back = part.stencil_front;
      part.stencil_back.op.pass = VK_STENCIL_OP_DECREMENT_AND_WRAP;
   }
   VkResult result = loonggpu_queue_wait_cpu(queue, submit);
   if (result == VK_SUCCESS)
      result = loonggpu_stage_depth_attachment(device, draw, draw->depth, &candidate, area, NULL);
   for (unsigned i = 0; result == VK_SUCCESS && i < part.color_count; i++) {
      if (draw->colors[i] && !(part.disabled_color_targets & BITFIELD_BIT(i)) && draw->color_write_mask[i])
         result = loonggpu_stage_depth_attachment(device, draw, draw->colors[i], &colors[i], area, NULL);
   }
   if (result == VK_SUCCESS)
      result = loonggpu_queue_depth_pass(queue, submit, cmd, &part, inputs, wait_count);
   if (result == VK_SUCCESS)
      result = loonggpu_queue_wait_cpu(queue, submit);
   if (result == VK_SUCCESS)
      result = loonggpu_signed_depth_mask(device, draw, candidate, area, mask);
   if (result == VK_SUCCESS && draw->depth_test_enable && draw->depth_write_enable)
      result = loonggpu_stage_depth_attachment(device, draw, draw->depth, &candidate, area, mask);
   for (unsigned i = 0; i < draw->color_count; i++) {
      if (!colors[i])
         continue;
      if (result == VK_SUCCESS)
         result = loonggpu_stage_depth_attachment(device, draw, draw->colors[i], &colors[i], area, mask);
      loonggpu_vk_bo_destroy(device->core, colors[i]);
   }
   if (part.capture_early_depth && result == VK_SUCCESS) {
      /* Depth/stencil effects precede the application shader, including
       * discard. Each surviving pixel enters that shader exactly once. */
      part = *draw;
      part.depth_test_enable = part.stencil_test_enable = false;
      if (draw->outline_occurrence || draw->depth->image->vk.samples == VK_SAMPLE_COUNT_4_BIT) {
         struct loonggpu_vk_bo *gate = NULL;
         result = loonggpu_create_stencil_gate(device, draw->depth, area, mask, draw->outline_occurrence, &gate);
         if (result == VK_SUCCESS) {
            part.scissor = area;
            part.sample_pass_depth = gate;
            part.signed_depth_stencil_gate = true;
            part.stencil_test_enable = true;
            part.stencil_front = (struct vk_stencil_test_face_state){
               .op = {.compare = VK_COMPARE_OP_EQUAL}, .compare_mask = 1, .reference = 1,
            };
            if (draw->outline_occurrence)
               part.stencil_front = loonggpu_outline_stencil(true);
            part.stencil_back = part.stencil_front;
            result = loonggpu_queue_depth_pass(queue, submit, cmd, &part, inputs, wait_count);
         }
         if (gate)
            loonggpu_vk_bo_destroy(device->core, gate);
         return result;
      }
      const unsigned w = area.extent.width;
      for (unsigned y = 0; result == VK_SUCCESS && y < area.extent.height;) {
         const uint8_t *row = mask + (size_t)y * w;
         unsigned bottom = y + 1;
         while (bottom < area.extent.height && !memcmp(row, mask + (size_t)bottom * w, w))
            bottom++;
         for (unsigned x = 0; result == VK_SUCCESS && x < w;) {
            unsigned right = x + 1;
            while (right < w && row[right] == row[x])
               right++;
            if (row[x]) {
               part.scissor = (VkRect2D){{area.offset.x + x, area.offset.y + y}, {right - x, bottom - y}};
               result = loonggpu_queue_depth_pass(queue, submit, cmd, &part, inputs, wait_count);
            }
            x = right;
         }
         y = bottom;
      }
   }
   return result;
}

static VkResult
loonggpu_queue_signed_depth_draw(struct loonggpu_queue *queue, struct vk_queue_submit *submit,
                                 struct loonggpu_cmd_buffer *cmd,
                                 const struct loonggpu_recorded_draw *draw, unsigned vertices,
                                 struct drm_loonggpu_sync *inputs, uint32_t wait_count)
{
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(&queue->vk);
   const uint32_t count = draw->indexed ? draw->index_count : draw->vertex_count;
   const VkRect2D scissor = draw->scissor, render = draw->render_area;
   const int64_t left = MAX2(scissor.offset.x, render.offset.x);
   const int64_t top = MAX2(scissor.offset.y, render.offset.y);
   const int64_t right = MIN3((int64_t)scissor.offset.x + scissor.extent.width,
                              (int64_t)render.offset.x + render.extent.width,
                              draw->depth->vk.extent.width);
   const int64_t bottom = MIN3((int64_t)scissor.offset.y + scissor.extent.height,
                               (int64_t)render.offset.y + render.extent.height,
                               draw->depth->vk.extent.height);
   if (right <= left || bottom <= top)
      return VK_SUCCESS;
   const VkRect2D area = {{left, top}, {right - left, bottom - top}};
   const unsigned w = area.extent.width, h = area.extent.height;
   if (!draw->instance_count || count < vertices)
      return VK_SUCCESS;
   uint8_t *mask = malloc((size_t)w * h);
   if (!mask)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   const struct loonggpu_image *image = draw->depth->image;
   const uint64_t size = image->layer_stride ? image->levels[draw->depth->vk.base_mip_level].size : image->level_bytes;
   struct loonggpu_vk_bo *candidate = NULL;
   const bool outline = draw->fill_mode != LG200_FILL_MODE_FILL && draw->geometry->clip_layout->vertices == 3;
   const bool add_stencil = (draw->signed_depth_samples || outline) && draw->depth->vk.format == VK_FORMAT_D32_SFLOAT;
   const uint64_t capture_size = add_stencil ? 2 * size : size;
   VkResult result = loonggpu_vk_bo_create(device->core, capture_size, 0, &candidate);
   struct loonggpu_recorded_draw part = *draw;
   if (result == VK_SUCCESS && draw->pipeline->outline_fs &&
       ((outline && !loonggpu_outline_can_gate_shader(draw)) || image->vk.samples == VK_SAMPLE_COUNT_4_BIT)) {
      const uint64_t export_size = draw->pipeline->storage_depth_export ?
         (uint64_t)draw->depth->vk.extent.width * draw->depth->vk.extent.height *
         image->vk.samples * sizeof(struct lco_outline_depth_record) :
         (size / (draw->depth->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT ? 8 : 4)) * 16;
      result = loonggpu_vk_bo_create(device->core, export_size, 0, &part.outline_export);
   }
   part.instance_count = 1;
   if (part.indexed)
      part.index_count = vertices;
   else
      part.vertex_count = vertices;
   for (uint32_t instance = 0; result == VK_SUCCESS && instance < draw->instance_count; instance++) {
      part.split_instance = draw->split_instance + instance;
      for (uint32_t p = 0; result == VK_SUCCESS && p < count / vertices; p++) {
         if (part.strip_replay)
            part.layer_record_base = draw->layer_record_base + p;
         else if (part.indexed)
            part.first_index = draw->first_index + p * vertices;
         else
            part.first_vertex = draw->first_vertex + p * vertices;
         for (unsigned k = 0; result == VK_SUCCESS && k < (outline ? 3 : 1); k++) {
            part.outline_occurrence = outline ? k + 1 : 0;
            result = loonggpu_queue_signed_depth_primitive(queue, submit, cmd, &part, candidate,
                                                           area, mask, inputs, wait_count);
         }
      }
   }
   if (part.outline_export)
      loonggpu_vk_bo_destroy(device->core, part.outline_export);
   if (candidate)
      loonggpu_vk_bo_destroy(device->core, candidate);
   free(mask);
   return result;
}

static VkResult
loonggpu_queue_draw_range(struct loonggpu_queue *queue, struct vk_queue_submit *submit,
                     struct loonggpu_cmd_buffer *cmd,
                     const struct loonggpu_recorded_draw *draws, uint32_t draw_count,
                     struct drm_loonggpu_sync *inputs, uint32_t wait_count,
                     struct loonggpu_query_pool *query_pool,
                     int32_t query_begin, int32_t query_end)
{
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(&queue->vk);
   /* LG200 loses programmable points both within a draw and when several
    * point draws share an EXEC. Preserve instance-major primitive order and
    * keep the query around the full draw. */
   uint32_t index = 0;
   while (index < draw_count) {
      const struct loonggpu_recorded_draw *draw = &draws[index];
      unsigned vertices = query_pool ? 0 : loonggpu_signed_depth_primitive(device, draw);
      if (vertices) {
         VkResult result = loonggpu_queue_signed_depth_draw(queue, submit, cmd, draw, vertices, inputs, wait_count);
         if (result != VK_SUCCESS)
            return result;
         index++;
         continue;
      }
      const uint32_t layers = loonggpu_draw_layer_pass_count(draw);
      if (layers > 1) {
         /* Layer is relative to each attachment view and is also the
          * shader's layer-filter input. Keep query packets around the draw. */
         struct loonggpu_recorded_draw part = *draw;
         for (part.layer = 0; part.layer < layers; part.layer++) {
            part.replay_layer_records = draw->replay_layer_records || part.layer != 0;
            const bool last = index + 1 == draw_count && part.layer + 1 == layers;
            VkResult result = loonggpu_draw_needs_logic_float(&part) ?
               loonggpu_queue_logic_draw(queue, submit, cmd, &part, inputs,
                  wait_count, query_pool, query_begin, last ? query_end : -1) :
               loonggpu_queue_clip_draw(queue, submit, cmd, &part, inputs,
                  wait_count, query_pool, query_begin, last ? query_end : -1);
            if (result != VK_SUCCESS)
               return result;
            query_begin = -1;
         }
         index++;
         continue;
      }
      const uint32_t points = loonggpu_split_point_count(draw);
      bool logic_float = loonggpu_draw_needs_logic_float(draw);
      if (!points && (logic_float || draw->clipped_primitives)) {
         const int32_t end = index + 1 == draw_count ? query_end : -1;
         VkResult result = logic_float ?
            loonggpu_queue_logic_draw(queue, submit, cmd, draw, inputs, wait_count,
                                      query_pool, query_begin, end) :
            loonggpu_queue_clip_draw(queue, submit, cmd, draw, inputs, wait_count,
                                     query_pool, query_begin, end);
         if (result != VK_SUCCESS)
            return result;
         query_begin = -1;
         index++;
         continue;
      }
      if (!points) {
         uint32_t end = index + 1;
         while (end < draw_count && (query_pool || !loonggpu_signed_depth_primitive(device, &draws[end])) &&
                !draws[end].clipped_primitives && !loonggpu_draw_needs_logic_float(&draws[end]) &&
                loonggpu_draw_layer_pass_count(&draws[end]) == 1 &&
                !loonggpu_split_point_count(&draws[end]))
            end++;
         VkResult result = loonggpu_queue_draw_batch(queue, submit, cmd, draw, end - index,
            inputs, wait_count, query_pool, query_begin, end == draw_count ? query_end : -1);
         if (result != VK_SUCCESS)
            return result;
         query_begin = -1;
         index = end;
         continue;
      }

      const uint64_t total = (uint64_t)points * draw->instance_count;
      for (uint64_t point = 0; point < total; point++) {
         struct loonggpu_recorded_draw part = *draw;
         part.instance_count = 1;
         part.split_instance = point / points;
         part.primitive_id_base += point % points;
         if (draw->layer_records)
            part.layer_record_base = point;
         if (draw->indexed) {
            part.index_count = 1;
            part.first_index += point % points;
         } else {
            part.vertex_count = 1;
            part.first_vertex += point % points;
         }
         const bool last = index + 1 == draw_count && point + 1 == total;
         VkResult result = logic_float ?
            loonggpu_queue_logic_draw(queue, submit, cmd, &part, inputs, wait_count,
                                      query_pool, query_begin, last ? query_end : -1) :
            loonggpu_queue_clip_draw(queue, submit, cmd, &part,
            inputs, wait_count, query_pool, query_begin, last ? query_end : -1);
         if (result != VK_SUCCESS)
            return result;
         query_begin = -1;
      }
      index++;
   }
   return VK_SUCCESS;
}

static bool
loonggpu_texture_overlaps_attachment(const struct loonggpu_image *image,
                                     const struct loonggpu_image_view *attachment)
{
   if (!attachment)
      return false;

   const struct loonggpu_image *other = attachment->image;
   return image == other ||
          (image->memory && image->memory == other->memory &&
           image->offset < other->offset + other->allocation_size &&
           other->offset < image->offset + image->allocation_size);
}

static bool
loonggpu_draw_can_replay_samples(const struct loonggpu_recorded_draw *draw)
{
   if (draw->internal_draw || draw->rasterizer_discard || !draw->depth || !draw->pipeline ||
       !draw->pipeline->sample_fs)
      return false;
   if (!draw->pipeline->fs_binary.info.uses_texture)
      return true;

   /* Attachment reads must remain in the original draw order. Inspect the
    * live descriptor sets, including push descriptors and aliased images. */
   const struct loonggpu_descriptor_state *state = &draw->descriptors;
   if (state->count > LOONGGPU_DESCRIPTOR_SETS)
      return false;
   for (unsigned s = 0; s < state->count; ++s) {
      const struct loonggpu_descriptor_set *set = state->sets[s];
      if (!set)
         continue;
      if (!loonggpu_descriptor_state_valid(state, s))
         return false;
      simple_mtx_t *lock = loonggpu_set_descriptor_lock(set);
      simple_mtx_lock(lock);
      bool overlap = false;
      for (unsigned i = 0; i < set->slot_count && !overlap; ++i) {
         const struct loonggpu_descriptor_image_write *write = &set->image_writes[i];
         const struct loonggpu_image *image = write->view ? write->view->image : NULL;
         if (!image || !(image->memory || image->owned_bo))
            continue;
         overlap = write->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                   loonggpu_texture_overlaps_attachment(image, draw->depth);
         for (unsigned rt = 0; rt < draw->color_count && !overlap; ++rt)
            overlap = loonggpu_texture_overlaps_attachment(image, draw->colors[rt]);
      }
      simple_mtx_unlock(lock);
      if (overlap)
         return false;
   }
   return true;
}

/* An early test can update every covered sample before the shader selects
 * its output sample. Restore the original contents for each scratch pass.
 * When scratch is needed, the last pass commits the depth/stencil writes. */
static VkResult
loonggpu_queue_sample_passes(struct loonggpu_queue *queue, struct vk_queue_submit *submit,
                             struct loonggpu_cmd_buffer *cmd,
                             const struct loonggpu_recorded_draw *draw,
                             struct drm_loonggpu_sync *inputs, uint32_t wait_count,
                             struct loonggpu_query_pool *query_pool,
                             int32_t query_begin, int32_t query_end)
{
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(&queue->vk);
   const struct loonggpu_pipeline *pipeline = draw->pipeline;
   const bool independent_depth = pipeline->fs_binary.info.early_fragment_tests &&
      (draw->stencil_test_enable ||
       (draw->depth_test_enable && draw->depth_write_enable &&
        draw->depth_compare_op != VK_COMPARE_OP_ALWAYS));
   struct loonggpu_vk_bo *scratch = NULL;
   if (independent_depth) {
      const uint64_t size = draw->depth->image->levels[draw->depth->vk.base_mip_level].size;
      VkResult result = loonggpu_vk_bo_create(device->core, size, 0, &scratch);
      if (result != VK_SUCCESS)
         return result;
   }

   VkResult result = VK_SUCCESS;
   struct loonggpu_recorded_draw part = *draw;
   for (unsigned sample = 0; sample < 4; sample++) {
      const bool last = sample == 3;
      part.sample_pass_mask = BITFIELD_BIT(sample);
      part.replay_layer_records = sample != 0;
      part.sample_pass_depth = last ? NULL : scratch;
      if (part.sample_pass_depth) {
         result = loonggpu_queue_wait_cpu(queue, submit);
         if (result != VK_SUCCESS)
            break;
         if (!loonggpu_copy_sample_pass_depth(device, draw->depth, draw->layer, scratch)) {
            result = vk_device_set_lost(&device->vk, "could not copy early depth/stencil");
            break;
         }
      }

      /* The first pass counts the whole incoming coverage mask. */
      if (sample && !pipeline->sample_shading)
         part.fs_invocations = NULL;
      if (sample)
         part.query_counter_bo = NULL;
      result = loonggpu_queue_draw_range(queue, submit, cmd, &part, 1, inputs,
         wait_count, query_pool, query_begin, last ? query_end : -1);
      if (result != VK_SUCCESS)
         break;
      query_begin = -1;
   }

   if (scratch)
      loonggpu_vk_bo_destroy(device->core, scratch);
   return result;
}

/* Depth and color samples are independent for this shader variant. Each
 * pass keeps primitive and instance order for its own sample. The native
 * query stays open across the whole sequence, including neighboring draws. */
static VkResult
loonggpu_queue_draws_with_samples(struct loonggpu_queue *queue, struct vk_queue_submit *submit,
                     struct loonggpu_cmd_buffer *cmd,
                     const struct loonggpu_recorded_draw *draws, uint32_t count,
                     struct drm_loonggpu_sync *inputs, uint32_t wait_count,
                     struct loonggpu_query_pool *query_pool, int32_t query_begin, int32_t query_end)
{
   uint32_t first = 0;
   for (uint32_t i = 0; i < count; i++) {
      const struct loonggpu_recorded_draw *draw = &draws[i];
      if (!loonggpu_draw_can_replay_samples(draw) ||
          (!query_pool && draw->pipeline->depth_only_fs && loonggpu_signed_depth_primitive(
              loonggpu_device_from_vk_queue(&queue->vk), draw)) ||
          (draw->query_counter_bo && !draw->pipeline->fs_binary.info.early_fragment_tests) ||
          (draw->pipeline->fs_binary.info.early_fragment_tests && query_pool) ||
          (!query_pool && !draw->pipeline->sample_shading && !draw->stencil_test_enable &&
           !draw->pipeline->fs_binary.info.writes_depth))
         continue;

      if (first < i) {
         VkResult result = loonggpu_queue_draw_range(queue, submit, cmd, draws + first, i - first,
            inputs, wait_count, query_pool, query_begin, -1);
         if (result != VK_SUCCESS)
            return result;
         query_begin = -1;
      }
      VkResult result = loonggpu_queue_sample_passes(queue, submit, cmd, draw,
         inputs, wait_count, query_pool, query_begin, i + 1 == count ? query_end : -1);
      if (result != VK_SUCCESS)
         return result;
      query_begin = -1;
      first = i + 1;
   }
   if (first == count)
      return VK_SUCCESS;
   return loonggpu_queue_draw_range(queue, submit, cmd, draws + first, count - first,
                                    inputs, wait_count, query_pool, query_begin, query_end);
}

/* Size the replay BO from the actual clipped polygons. Keep a single
 * empty record when the last primitive disappears so the queue can still
 * attach the end of an occlusion query to that draw. */
static VkResult
loonggpu_prepare_clipped_strip(struct loonggpu_device *device,
                               const struct loonggpu_recorded_draw *draw,
                               struct loonggpu_vk_bo **records, uint32_t *candidates)
{
   const struct loonggpu_geometry_stage *gs = draw->geometry;
   uint64_t generated = 0, clipped = 0;
   uint64_t count = loonggpu_clip_strip_records(draw, (*records)->map, *candidates,
                                               NULL, &generated, &clipped);
   if (count > UINT32_MAX / gs->strip_stride)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   struct loonggpu_vk_bo *replay;
   VkResult result = loonggpu_vk_bo_create(device->core, MAX2(count, 1) * gs->strip_stride, 0, &replay);
   if (result != VK_SUCCESS)
      return result;
   if (count)
      loonggpu_clip_strip_records(draw, (*records)->map, *candidates, replay->map, NULL, NULL);
   else
      ((uint32_t *)replay->map)[0] = 0;

   if (draw->gs_primitives)
      *draw->gs_primitives += generated;
   if (draw->clipped_primitives && !draw->rasterizer_discard)
      *draw->clipped_primitives += clipped;
   *candidates = MAX2(count / gs->clip_layout->vertices, 1);
   loonggpu_vk_bo_destroy(device->core, *records);
   *records = replay;
   return VK_SUCCESS;
}

static void
loonggpu_set_primitive_depth_bias(struct loonggpu_recorded_draw *part,
                                 const struct loonggpu_recorded_draw *draw,
                                 const uint32_t *vertices)
{
   const struct loonggpu_geometry_stage *gs = draw->geometry;
   const VkViewport *vp = &draw->viewport;
   const float scale = (vp->maxDepth - vp->minDepth) * (draw->pipeline->negative_one_to_one ? 0.5f : 1.0f);
   const float origin = vp->minDepth + (draw->pipeline->negative_one_to_one ? scale : 0.0f);
   double x[3], y[3], z[3];
   float largest = 0;
   for (unsigned i = 0; i < 3; i++) {
      const uint32_t *p = vertices + i * (gs->strip_stride / 4) + gs->clip_layout->position;
      const float w = uif(p[3]);
      x[i] = ((double)uif(p[0]) / w) * (0.5 * vp->width);
      y[i] = ((double)uif(p[1]) / w) * (0.5 * vp->height);
      z[i] = fmaf(uif(p[2]) / w, scale, origin);
      largest = fmaxf(largest, fabs(z[i]));
   }

   const int shift = loonggpu_fixed_bias_shift(draw->depth->vk.format, draw->depth_bias_representation);
   const double constant = ldexp((double)draw->depth_bias_constant_factor, shift - 24);
   int exponent;
   frexpf(largest, &exponent);
   const double units = ldexp(constant, 24 - exponent);
   part->depth_bias_representation = VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
   part->depth_bias_enable = true;
   part->depth_bias_translation = 0;
   if (vk_format_has_float_depth(draw->depth->vk.format) &&
       largest >= 0x1p-103f && fabs(units) <= FLT_MAX) {
      /* The native constant term counts ULPs of the greatest window depth. */
      part->depth_bias_constant_factor = units;
      return;
   }

   /* The native ULP can underflow on D32, and the scaled constant can
    * overflow on either format. Translate window depth after clipping. */
   const double dx1 = x[1] - x[0], dx2 = x[2] - x[0];
   const double dy1 = y[1] - y[0], dy2 = y[2] - y[0];
   const double dz1 = z[1] - z[0], dz2 = z[2] - z[0];
   const double area = dx1 * dy2 - dy1 * dx2;
   const double slope = area == 0 ? 0 :
      fmax(fabs(dz1 * dy2 - dy1 * dz2), fabs(dx1 * dz2 - dz1 * dx2)) / fabs(area);
   double bias = constant + slope * draw->depth_bias_slope_factor;
   if (draw->depth_bias_clamp > 0)
      bias = fmin(bias, draw->depth_bias_clamp);
   else if (draw->depth_bias_clamp < 0)
      bias = fmax(bias, draw->depth_bias_clamp);
   part->depth_bias_enable = false;
   part->depth_bias_translation = bias;
}

/* Count complete primitives before mapping any destination. A short buffer
 * stops the whole stream at the same primitive, including sibling buffers. */
static VkResult
loonggpu_write_xfb_records(struct loonggpu_device *device, const struct loonggpu_recorded_draw *draw,
                           const uint32_t *records, unsigned count, uint64_t *generated)
{
   const struct loonggpu_xfb_layout *layout = draw->geometry->xfb;
   const unsigned width = draw->geometry->clip_layout->vertices;
   const unsigned words = draw->geometry->strip_stride / 4;
   struct loonggpu_xfb_state *state = draw->xfb;
   if (!state && !generated)
      return VK_SUCCESS;
   unsigned primitives = 0;
   for (unsigned i = width - 1; i < count; i++)
      primitives += records[(size_t)i * words] >= width;
   if (generated)
      *generated += primitives;
   if (!state)
      return VK_SUCCESS;
   unsigned fits = primitives;
   for (unsigned b = 0; b < ARRAY_SIZE(state->buffers); b++) {
      const struct loonggpu_xfb_binding *binding = &state->buffers[b];
      if (!binding->buffer || !layout->stride[b])
         continue;
      uint64_t limit = MIN2(binding->size, UINT32_MAX);
      uint64_t remaining = limit - MIN2(state->cursor[b], limit);
      fits = MIN2(fits, remaining / (width * layout->stride[b]));
   }
   for (unsigned b = 0; fits && b < ARRAY_SIZE(state->buffers); b++) {
      const struct loonggpu_xfb_binding *binding = &state->buffers[b];
      unsigned stride = layout->stride[b];
      if (!binding->buffer || !stride)
         continue;
      uint32_t bytes = fits * width * stride;
      uint8_t *map;
      struct loonggpu_cpu_lease *lease;
      VkResult result = loonggpu_buffer_cpu_begin(device, binding->buffer,
         binding->offset + state->cursor[b], bytes, LOONGGPU_CPU_ACCESS_READ | LOONGGPU_CPU_ACCESS_WRITE,
         &map, &lease);
      if (result != VK_SUCCESS)
         return result;
      unsigned written = 0;
      for (unsigned i = width - 1; i < count && written < fits; i++) {
         const uint32_t *end = records + (size_t)i * words;
         if (end[0] < width)
            continue;
         for (unsigned v = 0; v < width; v++) {
            unsigned index = v;
            if (width == 3 && !(end[0] & 1) && v < 2)
               index = 1 - v;
            const uint32_t *src = end - (width - 1 - index) * words;
            for (unsigned j = 0; j < layout->count; j++)
               if (layout->components[j].buffer == b)
                  memcpy(map + layout->components[j].offset, src + layout->components[j].source_word, 4);
            map += stride;
         }
         written++;
      }
      int ret = loonggpu_winsys_bo_cpu_access_end(lease);
      if (ret)
         return vk_device_set_lost(&device->vk, "transform feedback cache END failed: %d", ret);
      state->cursor[b] += bytes;
   }
   state->primitives_written += fits;
   state->primitives_needed += primitives;
   return VK_SUCCESS;
}

/* Capture each application instance once. Within it the GS addresses records
 * by input primitive, invocation and emitted vertex. Consecutive point inputs
 * to the replay GS visit those records in API order, including empty slots. */
static VkResult
loonggpu_queue_strip_draw(struct loonggpu_queue *queue, struct vk_queue_submit *submit,
                          struct loonggpu_cmd_buffer *cmd, const struct loonggpu_recorded_draw *draw,
                          struct drm_loonggpu_sync *inputs, uint32_t wait_count,
                          struct loonggpu_query_pool *pool, int32_t begin, int32_t end)
{
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(&queue->vk);
   const struct loonggpu_geometry_stage *gs = draw->geometry;
   struct loonggpu_geometry_stage save = {
      .shader = gs->strip_capture, .binary = gs->strip_capture_binary,
   };
   uint32_t count = draw->indexed ? draw->index_count : draw->vertex_count;
   uint64_t primitives = loonggpu_ia_primitive_count(draw->topology, count);
   uint64_t vertices = primitives * MAX2(1, draw->pipeline->api_gs_invocations) * gs->strip_vertices;
   if (vertices > UINT32_MAX / gs->strip_stride)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   uint64_t bytes = MAX2(vertices, 1) * gs->strip_stride;
   unsigned attrs = MAX2(1, gs->binary.info.gs_record.attribute_count);
   /* Each candidate issues at most three point vertices. Keep their padded
    * varying rows inside the range validated for one point draw. */
   unsigned batch = MAX2(1, 128 / (3 * util_next_power_of_two(attrs)));
   for (uint32_t instance = 0; instance < MAX2(draw->instance_count, 1); instance++) {
      struct loonggpu_recorded_draw part = *draw;
      VkResult result = loonggpu_vk_bo_create(device->core, bytes, 0, &part.layer_records);
      if (result != VK_SUCCESS)
         return result;
      memset(part.layer_records->map, 0, bytes);
      struct loonggpu_vk_bo *records = part.layer_records;
      part.geometry = &save;
      part.layer_record_base = primitives ? primitives - 1 : 0;
      part.instance_count = MIN2(draw->instance_count, 1);
      part.split_instance = instance;
      part.rasterizer_discard = true;
      part.fs_invocations = part.gs_primitives = part.clipped_primitives = NULL;
      part.query_counter_bo = NULL;
      uint32_t candidates = draw->instance_count ? vertices : 0;
      result = loonggpu_queue_draw_batch(queue, submit, cmd, &part, 1, inputs, wait_count,
         pool, begin, (!candidates || (draw->rasterizer_discard && gs->xfb)) &&
                      instance + 1 >= draw->instance_count ? end : -1);
      begin = -1;
      if (result == VK_SUCCESS && gs->clip_layout && candidates) {
         result = loonggpu_queue_wait_cpu(queue, submit);
         if (result == VK_SUCCESS && gs->xfb) {
            result = loonggpu_write_xfb_records(device, draw, records->map, candidates,
                                                 draw->rasterizer_discard ? draw->gs_primitives : NULL);
            if (draw->rasterizer_discard)
               candidates = 0;
         }
         if (result == VK_SUCCESS && candidates)
            result = loonggpu_prepare_clipped_strip(device, draw, &records, &candidates);
      }
      part = *draw;
      if (gs->clip_layout)
         part.gs_primitives = part.clipped_primitives = NULL;
      part.strip_replay = gs;
      part.layer_records = records;
      part.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      part.indexed = part.indirect = part.primitive_restart = false;
      part.first_vertex = part.first_instance = part.primitive_id_base = 0;
      part.instance_count = 1;
      part.vs_invocations = NULL;
      for (uint32_t start = 0; result == VK_SUCCESS && start < candidates; start += part.vertex_count) {
         part.layer_record_base = start;
         part.vertex_count = MIN2(batch, candidates - start);
         if (gs->clip_layout) {
            const uint32_t *data = records->map;
            const size_t words = gs->clip_layout->vertices * (gs->strip_stride / 4);
            const uint32_t *first = data + start * words;
            if (first[0]) {
               const bool layered = gs->clip_layout->flat[VARYING_SLOT_LAYER] != 0;
               const unsigned slot = gs->clip_layout->offsets[VARYING_SLOT_LAYER];
               if (layered)
                  part.layer = first[slot] < draw->layer_count ? first[slot] : 0;
               /* Several clipped point polygons in one draw can disturb
                * coverage in the next context. Batch intact faces by layer. */
               unsigned run = 1;
               if (gs->clip_layout->vertices == 3 && draw->depth_bias_enable && draw->depth &&
                   loonggpu_needs_primitive_bias(draw->depth->vk.format, draw->depth_bias_representation,
                                                 draw->depth_bias_constant_factor)) {
                  loonggpu_set_primitive_depth_bias(&part, draw, first);
               } else if (!(first[0] & LOONGGPU_CLIPPED_POINT_POLYGON)) {
                  while (run < part.vertex_count) {
                     const uint32_t *next = first + run * words;
                     if ((next[0] & LOONGGPU_CLIPPED_POINT_POLYGON) || (layered && next[slot] != first[slot]))
                        break;
                     run++;
                  }
               }
               part.vertex_count = run;
            }
         }
         bool last = start + part.vertex_count == candidates && instance + 1 == draw->instance_count;
         result = loonggpu_queue_draws_with_samples(queue, submit, cmd, &part, 1, inputs, wait_count,
                                                     pool, -1, last ? end : -1);
      }
      loonggpu_vk_bo_destroy(device->core, records);
      if (result != VK_SUCCESS)
         return result;
   }
   return VK_SUCCESS;
}

static VkResult
loonggpu_queue_draws_single_view(struct loonggpu_queue *queue, struct vk_queue_submit *submit,
                                 struct loonggpu_cmd_buffer *cmd, const struct loonggpu_recorded_draw *draws,
                                 uint32_t count, struct drm_loonggpu_sync *inputs, uint32_t wait_count,
                                 struct loonggpu_query_pool *pool, int32_t begin, int32_t end)
{
   for (uint32_t first = 0; first < count;) {
      uint32_t next = first;
      while (next < count && !(draws[next].geometry && draws[next].geometry->strip_capture))
         next++;
      VkResult result;
      if (next == first) {
         next++;
         result = loonggpu_queue_strip_draw(queue, submit, cmd, &draws[first], inputs, wait_count,
                                            pool, begin, next == count ? end : -1);
      } else {
         result = loonggpu_queue_draws_with_samples(queue, submit, cmd, draws + first, next - first,
                                                    inputs, wait_count, pool, begin, next == count ? end : -1);
      }
      if (result != VK_SUCCESS)
         return result;
      begin = -1;
      first = next;
   }
   return VK_SUCCESS;
}

static uint32_t
loonggpu_layer_record_bytes(const struct loonggpu_recorded_draw *draw)
{
   return draw->geometry ? draw->geometry->binary.info.layer_record_bytes : 0;
}

/* One allocation covers all layers and sample passes of this draw. The input
 * element count bounds the number of assembled primitives, including strips
 * with restart. Each EXEC retains the allocation until its fence retires. */
static VkResult
loonggpu_draw_with_layer_records(struct loonggpu_queue *queue, struct vk_queue_submit *submit,
                                 struct loonggpu_cmd_buffer *cmd,
                                 const struct loonggpu_recorded_draw *draw,
                                 struct drm_loonggpu_sync *inputs, uint32_t wait_count,
                                 struct loonggpu_query_pool *pool, int32_t begin, int32_t end)
{
   const uint64_t count = draw->indexed ? draw->index_count : draw->vertex_count;
   const uint32_t stride = loonggpu_layer_record_bytes(draw);
   const uint64_t records = count * draw->instance_count;
   if (records > UINT32_MAX / stride)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(&queue->vk);
   struct loonggpu_recorded_draw part = *draw;
   VkResult result = loonggpu_vk_bo_create(device->core, MAX2(records, 1) * stride, 0,
                                           &part.layer_records);
   if (result == VK_SUCCESS) {
      result = loonggpu_queue_draws_single_view(queue, submit, cmd, &part, 1,
                                                inputs, wait_count, pool, begin, end);
      loonggpu_vk_bo_destroy(device->core, part.layer_records);
   }
   return result;
}

struct loonggpu_pipeline_statistics {
   uint64_t *generated_query;
   VkQueryPipelineStatisticFlags mask;
   uint64_t vertices;
   uint64_t primitives;
   uint64_t primitives_without_gs;
   uint64_t vertex_invocations;
   uint64_t fragment_invocations;
   uint64_t geometry_invocations;
   uint64_t geometry_primitives;
   uint64_t prefix_primitives;
   uint64_t compute_invocations;
   uint64_t clipped_primitives;
};

static uint64_t
loonggpu_primitives_generated(const struct loonggpu_pipeline_statistics *statistics)
{
   return statistics->primitives_without_gs + statistics->geometry_primitives - statistics->prefix_primitives;
}

static VkResult
loonggpu_count_input_assembly(struct loonggpu_queue *queue, struct vk_queue_submit *submit,
                              const struct loonggpu_recorded_draw *draw,
                              struct loonggpu_pipeline_statistics *statistics)
{
   if (draw->internal_draw ||
       (!statistics->generated_query &&
        !(statistics->mask & (LOONGGPU_IA_STATISTICS | VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT)) &&
        !draw->pipeline->api_gs_invocations))
      return VK_SUCCESS;

   uint32_t vertices = draw->indexed ? draw->index_count : draw->vertex_count;
   uint32_t primitives = 0;
   if (draw->indexed && draw->primitive_restart && vertices) {
      struct loonggpu_device *device = loonggpu_device_from_vk_queue(&queue->vk);
      const uint32_t width = draw->index_type == VK_INDEX_TYPE_UINT16 ? 2 : 4;
      uint64_t offset;
      if (__builtin_add_overflow(draw->index_offset, (uint64_t)draw->first_index * width, &offset))
         return VK_ERROR_UNKNOWN;
      VkResult result = loonggpu_queue_wait_cpu(queue, submit);
      if (result != VK_SUCCESS)
         return result;
      uint8_t *map;
      struct loonggpu_cpu_lease *lease;
      result = loonggpu_buffer_cpu_begin(device, draw->index_buffer, offset,
                                         (uint64_t)vertices * width, LOONGGPU_CPU_ACCESS_READ,
                                         &map, &lease);
      if (result != VK_SUCCESS)
         return result;

      uint32_t run = 0;
      for (uint32_t i = 0; i < draw->index_count; i++) {
         const uint32_t index = width == 2 ? ((const uint16_t *)map)[i] :
                                             ((const uint32_t *)map)[i];
         if (index == draw->restart_index) {
            primitives += loonggpu_ia_primitive_count(draw->topology, run);
            vertices--;
            run = 0;
         } else {
            run++;
         }
      }
      primitives += loonggpu_ia_primitive_count(draw->topology, run);
      int ret = loonggpu_winsys_bo_cpu_access_end(lease);
      if (ret)
         return vk_device_set_lost(&device->vk, "index statistics cache END failed: %d", ret);
   } else {
      primitives = loonggpu_ia_primitive_count(draw->topology, vertices);
   }

   const uint64_t copies = (uint64_t)draw->instance_count * MAX2(util_bitcount(draw->view_mask), 1);
   statistics->vertices += copies * vertices;
   const uint64_t assembled = copies * primitives;
   statistics->primitives += assembled;
   if (!draw->pipeline->api_gs_invocations)
      statistics->primitives_without_gs += assembled;
   statistics->geometry_invocations += assembled * draw->pipeline->api_gs_invocations;
   if (draw->gs_primitives && !draw->geometry->strip_capture) {
      const struct lco_shader_info *gs = draw->clipped_primitives && !draw->rasterizer_discard ?
         &draw->geometry->clip_binary.info : &draw->geometry->binary.info;
      statistics->prefix_primitives += assembled * gs->gs_invocations * gs->gs_prefix_primitives;
   }
   return VK_SUCCESS;
}

static VkResult
loonggpu_queue_draws_prepared(struct loonggpu_queue *queue, struct vk_queue_submit *submit,
                              struct loonggpu_cmd_buffer *cmd,
                              const struct loonggpu_recorded_draw *draws, uint32_t count,
                              struct drm_loonggpu_sync *inputs, uint32_t wait_count,
                              struct loonggpu_query_pool *query_pool, int32_t query_begin, int32_t query_end,
                              struct loonggpu_pipeline_statistics *statistics)
{
   /* A pipeline statistics query can begin or end inside a generated query.
    * Charge this batch's shared measurements once to each active interval. */
   const uint64_t generated_before = loonggpu_primitives_generated(statistics);
   for (uint32_t i = 0; i < count; i++) {
      const struct loonggpu_recorded_draw *draw = &draws[i];
      if (statistics->generated_query ||
          (statistics->mask & (LOONGGPU_ASSEMBLY_STATISTICS | VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT)) ||
          (draw->gs_primitives && (draw->geometry->binary.info.gs_prefix_primitives ||
                                    (draw->clipped_primitives && draw->geometry->clip_binary.info.gs_prefix_primitives)))) {
         VkResult result = loonggpu_count_input_assembly(queue, submit, draw, statistics);
         if (result != VK_SUCCESS)
            return result;
      }
   }

   for (uint32_t first = 0; first < count;) {
      const struct loonggpu_recorded_draw *draw = &draws[first];
      uint32_t end = first + 1;
      VkResult result;
      if (loonggpu_layer_record_bytes(draw)) {
         /* Vulkan excludes Layer from a multiview pipeline interface. */
         if (draw->view_mask)
            return VK_ERROR_UNKNOWN;
         result = loonggpu_draw_with_layer_records(queue, submit, cmd, draw, inputs, wait_count,
                                                   query_pool, query_begin, end == count ? query_end : -1);
         if (result != VK_SUCCESS)
            return result;
         query_begin = -1;
      } else if (draw->view_mask) {
         struct loonggpu_recorded_draw view = *draw;
         uint32_t views = draw->view_mask;
         while (views) {
            view.view_index = u_bit_scan(&views);
            view.layer = view.view_index;
            result = loonggpu_queue_draws_single_view(queue, submit, cmd, &view, 1,
               inputs, wait_count, query_pool, query_begin,
               end == count && !views ? query_end : -1);
            if (result != VK_SUCCESS)
               return result;
            query_begin = -1;
         }
      } else {
         while (end < count && !draws[end].view_mask && !loonggpu_layer_record_bytes(&draws[end]))
            end++;
         result = loonggpu_queue_draws_single_view(queue, submit, cmd, draw, end - first,
            inputs, wait_count, query_pool, query_begin, end == count ? query_end : -1);
         if (result != VK_SUCCESS)
            return result;
         query_begin = -1;
      }
      first = end;
   }
   if (statistics->generated_query)
      *statistics->generated_query += loonggpu_primitives_generated(statistics) - generated_before;
   return VK_SUCCESS;
}

static bool
loonggpu_draw_needs_index_upload(const struct loonggpu_recorded_draw *draw)
{
   return draw->indexed && draw->index_type == VK_INDEX_TYPE_UINT8;
}

static VkResult
loonggpu_queue_draws(struct loonggpu_queue *queue, struct vk_queue_submit *submit,
                     struct loonggpu_cmd_buffer *cmd,
                     const struct loonggpu_recorded_draw *draws, uint32_t count,
                     struct drm_loonggpu_sync *inputs, uint32_t wait_count,
                     struct loonggpu_query_pool *query_pool, int32_t query_begin, int32_t query_end,
                     struct loonggpu_pipeline_statistics *statistics)
{
   if (!loonggpu_draw_needs_index_upload(draws))
      return loonggpu_queue_draws_prepared(queue, submit, cmd, draws, count, inputs, wait_count,
                                          query_pool, query_begin, query_end, statistics);

   /* The command walker isolates these draws so staging sees earlier GPU writes.
    * Use the same widened stream for statistics, clipping and physical draws. */
   assert(count == 1);
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(&queue->vk);
   const uint64_t bytes = (uint64_t)draws->index_count * sizeof(uint16_t);
   uint64_t source_offset;
   if (__builtin_add_overflow(draws->index_offset, draws->first_index, &source_offset))
      return VK_ERROR_UNKNOWN;

   VkResult result = loonggpu_queue_wait_cpu(queue, submit);
   if (result != VK_SUCCESS)
      return result;

   struct loonggpu_vk_bo *upload;
   result = loonggpu_vk_bo_create(device->core, bytes, 0, &upload);
   if (result != VK_SUCCESS)
      return result;

   uint8_t *source;
   struct loonggpu_cpu_lease *lease;
   result = loonggpu_buffer_cpu_begin(device, draws->index_buffer, source_offset,
                                      draws->index_count, LOONGGPU_CPU_ACCESS_READ,
                                      &source, &lease);
   if (result == VK_SUCCESS) {
      uint16_t *indices = upload->map;
      for (uint32_t i = 0; i < draws->index_count; i++)
         indices[i] = source[i];

      int ret = loonggpu_winsys_bo_cpu_access_end(lease);
      if (ret)
         result = vk_device_set_lost(&device->vk, "index upload cache END failed: %d", ret);
   }

   if (result == VK_SUCCESS) {
      struct loonggpu_device_memory memory = {
         .vk.size = bytes,
         .bo = upload->bo,
         .map = upload->map,
      };
      struct loonggpu_buffer index = {
         .size = bytes,
         .usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
         .memory = &memory,
         .va = upload->va,
         .gpu_va = upload->gpu_va,
      };
      struct loonggpu_recorded_draw draw = *draws;
      draw.index_buffer = &index;
      draw.index_type = VK_INDEX_TYPE_UINT16;
      draw.first_index = 0;
      draw.index_offset = 0;
      result = loonggpu_queue_draws_prepared(queue, submit, cmd, &draw, 1, inputs, wait_count,
                                            query_pool, query_begin, query_end, statistics);
   }

   /* The accepted jobs own the BO until their DMA retires. */
   loonggpu_vk_bo_destroy(device->core, upload);
   return result;
}

/* One immutable staging BO for all native transfers in this vk_queue_submit.
 * Prepare every MAP before accepting any EXEC from this call: default KMD
 * VM_BIND may wait for earlier work. A fresh MAP can still wait on work from
 * a previous call (R05/residency); this is not an asynchronous VM_BIND fix. */
struct loonggpu_transfer_batch {
   struct loonggpu_vk_bo *storage;
   struct drm_loonggpu_exec_ib *ibs; /* one slot per recorded transfer */
   /* Transfers that the 2D ring can handle. A non-zero size_dw means the slot is a
    * BPIPE packet and goes to core->bpipe_queue instead of the copy engine. */
   struct drm_loonggpu_exec_ib *bpipe_ibs;
   bool owns_storage; /* temporary BO: destroyed after the submission */
};

/* A clear is a solid fill on the 2D ring when the whole surface is a linear
 * 32-bit rectangle.  Depth surfaces are tile-2: only a whole-level clear is
 * layout independent, so partial depth clears keep the CPU path. */
static bool
loonggpu_transfer_bpipe_fill(const struct loonggpu_transfer *t,
				struct loong_bpipe_fill *fill)
{
   const struct loonggpu_image *image = t->image;
   const bool depth = t->kind == LOONGGPU_TRANSFER_CLEAR_DEPTH_IMAGE;
   const bool pair = !depth && t->texel_bytes == 2;

   if (!image || !image->gpu_va || image->layer_stride || image->packed_view_shadow ||
       (t->texel_bytes != 4 && !pair) ||
       (t->kind != LOONGGPU_TRANSFER_CLEAR_COLOR_IMAGE && !depth))
      return false;
   const uint64_t pitch = image->row_pitch / 4;
   if (!pitch || pitch > 65535)
      return false;

   if (depth) {
      if (!image->tile2 || t->aspect != image->vk.aspects ||
          t->image_x || t->image_y ||
          t->width != image->vk.extent.width ||
          t->height != image->vk.extent.height || !image->level_bytes ||
          !image->alloc_height)
         return false;
      /* Each tile row stores four scanlines as consecutive 4x4 Morton
       * blocks. Skip only whole padding tiles, retaining the edge tiles. */
      if (image->vk.samples == VK_SAMPLE_COUNT_1_BIT &&
          image->vk.format == VK_FORMAT_D32_SFLOAT &&
          pitch <= UINT16_MAX / 4 && !(image->alloc_height & 3) &&
          align(t->width, 4) < pitch) {
         *fill = (struct loong_bpipe_fill) {
            .dst = { .addr = image->gpu_va, .size = image->level_bytes,
                     .width = pitch * 4, .height = image->alloc_height / 4,
                     .pitch = pitch * 4 },
            .width = align(t->width, 4) * 4, .height = image->alloc_height / 4,
            .pixel = t->fill_words[0],
         };
         return true;
      }
      *fill = (struct loong_bpipe_fill) {
         .dst = { .addr = image->gpu_va, .size = image->level_bytes,
                  .width = (uint32_t)pitch, .height = image->alloc_height,
                  .pitch = (uint32_t)pitch },
         .x = 0, .y = 0, .width = (uint32_t)pitch,
         .height = image->alloc_height, .pixel = t->fill_words[0],
      };
      return true;
   }

   /* The tested color-target layout uses power-of-two rows of at least 64
    * texels. Dense transfer-only images can have shorter rows, including a
    * one-texel pitch that BPIPE does not fill correctly. */
   if (pitch < 64 || !util_is_power_of_two_nonzero(pitch))
      return false;

   if (t->width > image->vk.extent.width ||
       t->height > image->vk.extent.height ||
       (uint64_t)t->image_x + t->width > image->vk.extent.width ||
       (uint64_t)t->image_y + t->height > image->vk.extent.height)
      return false;
   /* For aligned RGB565 clears each BPIPE word covers two texels. */
   if (pair &&
       ((image->vk.format != VK_FORMAT_R5G6B5_UNORM_PACK16 &&
         image->vk.format != VK_FORMAT_B5G6R5_UNORM_PACK16) ||
        ((t->image_x | t->width) & 1) || image->row_pitch % 4))
      return false;
   const uint32_t pixel = t->fill_words[0] & 0xffffu;
   *fill = (struct loong_bpipe_fill) {
      .dst = { .addr = image->gpu_va,
               .size = image->row_pitch * image->vk.extent.height,
               .width = image->vk.extent.width >> pair,
               .height = image->vk.extent.height,
               .pitch = (uint32_t)pitch },
      .x = t->image_x >> pair, .y = t->image_y, .width = t->width >> pair,
      .height = t->height, .pixel = pair ? pixel | (pixel << 16) : t->fill_words[0],
   };
   return true;
}

/* The GPU clear path must leave every shape the 2D ring already fills alone:
 * that fill is one packet (about 1.5 ms here) and a draw would be slower.
 * Answer the same question the submit-time packer asks, including whether
 * this device has a 2D ring at all. */
bool
loonggpu_transfer_depth_fill_supported(const struct loonggpu_device *device,
                                       const struct loonggpu_image *image,
                                       VkImageAspectFlags aspects, unsigned level,
                                       uint32_t x, uint32_t y,
                                       uint32_t width, uint32_t height)
{
   if (!device->core || !device->core->bpipe_queue || !image)
      return false;

   const struct loonggpu_transfer transfer = {
      .kind = LOONGGPU_TRANSFER_CLEAR_DEPTH_IMAGE,
      .image = (struct loonggpu_image *)image,
      .dst_level = level,
      .image_x = x,
      .image_y = y,
      .width = width,
      .height = height,
      .texel_bytes = loonggpu_depth_storage_bytes(image->vk.format, aspects),
      .aspect = aspects,
   };
   struct loong_bpipe_fill fill;

   return loonggpu_transfer_bpipe_fill(&transfer, &fill);
}


static bool
loonggpu_transfer_bpipe_copy_surface(const struct loonggpu_image *image,
                                     struct loong_bpipe_surface *surface)
{
   if (!image || !image->va_token || !image->gpu_va ||
       image->vk.image_type != VK_IMAGE_TYPE_2D || image->layer_stride ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       image->packed_view_shadow || image->compressed_offset ||
       (image->vk.format != VK_FORMAT_B8G8R8A8_UNORM &&
        image->vk.format != VK_FORMAT_R8G8B8A8_UNORM))
      return false;

   const uint64_t pitch = image->row_pitch / 4;
   if (pitch < 64 || pitch > UINT16_MAX || !util_is_power_of_two_nonzero(pitch))
      return false;
   *surface = (struct loong_bpipe_surface){
      .addr = image->gpu_va,
      .size = image->row_pitch * image->vk.extent.height,
      .width = image->vk.extent.width,
      .height = image->vk.extent.height,
      .pitch = pitch,
   };
   return surface->size <= image->allocation_size;
}

/* With a null output only check eligibility, before allocating IB storage. */
static uint32_t
loonggpu_transfer_bpipe_pack(const struct loonggpu_transfer *t, uint32_t *ib)
{
   if (t->kind != LOONGGPU_TRANSFER_IMAGE_COPY) {
      struct loong_bpipe_fill fill;
      if (!loonggpu_transfer_bpipe_fill(t, &fill))
         return 0;
      return ib ? loong_bpipe_fill_pack(ib, LOON_BPIPE_FILL_DW, &fill) :
                  LOON_BPIPE_FILL_DW;
   }

   struct loong_bpipe_copy copy = {
      .src_x = t->src_offset, .src_y = t->dst_offset,
      .dst_x = t->image_x, .dst_y = t->image_y,
      .width = t->width, .height = t->height,
   };
   const struct loonggpu_image *src = t->src_image, *dst = t->image;
   if (t->aspect != VK_IMAGE_ASPECT_COLOR_BIT || t->texel_bytes != 4 ||
       t->src_level || t->dst_level || t->src_layer || t->dst_layer ||
       !loonggpu_transfer_bpipe_copy_surface(src, &copy.src) ||
       !loonggpu_transfer_bpipe_copy_surface(dst, &copy.dst) ||
       src->vk.format != dst->vk.format)
      return 0;

   const struct loonggpu_bo *src_bo = src->memory ? src->memory->bo :
                                      src->owned_bo ? src->owned_bo->bo : NULL;
   const struct loonggpu_bo *dst_bo = dst->memory ? dst->memory->bo :
                                      dst->owned_bo ? dst->owned_bo->bo : NULL;
   if (!src_bo || !dst_bo ||
       (src_bo == dst_bo &&
        (src->offset <= dst->offset ? dst->offset - src->offset < copy.src.size :
                                      src->offset - dst->offset < copy.dst.size)))
      return 0;

   return loong_bpipe_copy_pack(ib, LOON_BPIPE_FILL_DW, &copy);
}

static uint32_t
loonggpu_transfer_native_size(const struct loonggpu_transfer *t)
{
   bool fill = t->kind == LOONGGPU_TRANSFER_FILL_BUFFER;
   if (!fill && t->kind != LOONGGPU_TRANSFER_BUFFER_COPY)
      return 0;
   const struct loonggpu_buffer *dst = t->dst_buffer, *src = t->src_buffer;
   if (!dst || !dst->memory || !dst->memory->bo || !dst->va_token ||
       t->dst_offset > dst->size || t->byte_count > dst->size - t->dst_offset ||
       t->dst_offset > UINT64_MAX - dst->gpu_va)
      return 0;
   if (!fill) {
      if (!src || !src->memory || !src->memory->bo || !src->va_token ||
          t->src_offset > src->size || t->byte_count > src->size - t->src_offset ||
          t->src_offset > UINT64_MAX - src->gpu_va)
         return 0;
      /* Vulkan forbids overlapping copy regions even through alias VAs.
       * Never select the non-overlap engine on an overlapping BO interval. */
      if (src->memory->bo == dst->memory->bo) {
         if (src->offset > UINT64_MAX - t->src_offset ||
             dst->offset > UINT64_MAX - t->dst_offset)
            return 0;
         uint64_t a = src->offset + t->src_offset, b = dst->offset + t->dst_offset;
         if ((a <= b ? b - a : a - b) < t->byte_count)
            return 0;
      }
   }
   return loonggpu_xdma_linear_size(fill ? 0 : src->gpu_va + t->src_offset,
                                    dst->gpu_va + t->dst_offset, t->byte_count, fill);
}

static VkResult
loonggpu_transfer_batch_prepare(struct loonggpu_vk_device *core,
                                struct loonggpu_queue *queue,
                                struct vk_queue_submit *submit,
                                struct loonggpu_transfer_batch *batch)
{
   if (!core->xdma_queue && !core->bpipe_queue)
      return VK_SUCCESS;
   const uint64_t page_dw = loonggpu_winsys_info(core->ws)->gpu_page_size / 4;
   if (!page_dw || (page_dw & (page_dw - 1)))
      return VK_ERROR_DEVICE_LOST;
   uint64_t total_dw = 0;
   size_t count = 0;
   for (uint32_t j = 0; j < submit->command_buffer_count; j++) {
      struct loonggpu_cmd_buffer *cmd =
         container_of(submit->command_buffers[j], struct loonggpu_cmd_buffer, vk);
      if (cmd->vk.record_result != VK_SUCCESS)
         return cmd->vk.record_result;
      if (cmd->transfer_count > cmd->transfer_capacity || cmd->transfer_conflict)
         return VK_ERROR_UNKNOWN;
      if (cmd->transfer_count > SIZE_MAX / sizeof(*batch->ibs) - count)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      count += cmd->transfer_count;
      for (uint32_t i = 0; i < cmd->transfer_count; i++) {
         const struct loonggpu_transfer *t = &cmd->transfers[i];
         uint64_t dw = core->bpipe_queue ? loonggpu_transfer_bpipe_pack(t, NULL) : 0;
         if (!dw && core->xdma_queue)
            dw = loonggpu_transfer_native_size(t);
         /* EXEC requires every IB start, not just the enclosing BO, to be
          * page aligned. Round each allocation, retaining its exact IB size. */
         dw = ALIGN_POT(dw, page_dw);
         if (dw > SIZE_MAX / sizeof(uint32_t) - total_dw)
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         total_dw += dw;
      }
   }
   if (!total_dw)
      return VK_SUCCESS;
   batch->ibs = calloc(count, sizeof(*batch->ibs));
   batch->bpipe_ibs = calloc(count, sizeof(*batch->bpipe_ibs));
   if (!batch->ibs || !batch->bpipe_ibs) {
      free(batch->ibs);
      free(batch->bpipe_ibs);
      batch->ibs = NULL;
      batch->bpipe_ibs = NULL;
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   const uint64_t bytes = total_dw * sizeof(uint32_t);
   /* Present can overlap the preceding transfer. Only recycle idle slots,
    * and keep large one-off uploads out of the additional slots. */
   struct loonggpu_vk_bo **replace = NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(queue->transfer_staging); i++) {
      struct loonggpu_vk_bo **slot = &queue->transfer_staging[i];
      if (*slot && !loonggpu_vk_bo_idle(*slot))
         continue;
      if (*slot && (*slot)->size >= bytes) {
         batch->storage = *slot;
         break;
      }
      if (!replace && (!i || bytes <= 256 * 1024))
         replace = slot;
   }
   if (!batch->storage) {
      VkResult created = loonggpu_vk_bo_create(core, bytes,
         DRM_LOONGGPU_GEM_CREATE_DEVICE_LOCAL, &batch->storage);
      if (created != VK_SUCCESS) {
         free(batch->ibs);
         free(batch->bpipe_ibs);
         batch->ibs = NULL;
         batch->bpipe_ibs = NULL;
         return created;
      }
      if (replace) {
         loonggpu_vk_bo_destroy(core, *replace);
         *replace = batch->storage;
      } else {
         batch->owns_storage = true;
      }
   }
   size_t slot = 0;
   uint64_t offset_dw = 0;
   for (uint32_t j = 0; j < submit->command_buffer_count; j++) {
      struct loonggpu_cmd_buffer *cmd =
         container_of(submit->command_buffers[j], struct loonggpu_cmd_buffer, vk);
      for (uint32_t i = 0; i < cmd->transfer_count; i++, slot++) {
         const struct loonggpu_transfer *t = &cmd->transfers[i];
         if (core->bpipe_queue &&
             loonggpu_transfer_bpipe_pack(t, NULL)) {
            uint32_t dw = loonggpu_transfer_bpipe_pack(
               t, (uint32_t *)batch->storage->map + offset_dw);
            if (!dw)
               return VK_ERROR_UNKNOWN;
            batch->bpipe_ibs[slot] = (struct drm_loonggpu_exec_ib) {
               .addr = batch->storage->va + offset_dw * sizeof(uint32_t),
               .size_dw = dw,
            };
            offset_dw += ALIGN_POT((uint64_t)dw, page_dw);
            continue;
         }
         uint32_t dw = core->xdma_queue ? loonggpu_transfer_native_size(t) : 0;
         if (!dw)
            continue;
         bool fill = t->kind == LOONGGPU_TRANSFER_FILL_BUFFER;
         if (!loonggpu_xdma_linear_pack((uint32_t *)batch->storage->map + offset_dw,
                dw, fill ? 0 : t->src_buffer->gpu_va + t->src_offset,
                t->dst_buffer->gpu_va + t->dst_offset, t->byte_count,
                t->fill_value, fill))
            return VK_ERROR_UNKNOWN;
         batch->ibs[slot] = (struct drm_loonggpu_exec_ib) {
            .addr = batch->storage->va + offset_dw * sizeof(uint32_t), .size_dw = dw,
         };
         offset_dw += ALIGN_POT((uint64_t)dw, page_dw);
      }
   }
   return VK_SUCCESS;
}

static const struct drm_loonggpu_exec_ib *
loonggpu_batch_bpipe_ibs(const struct loonggpu_transfer_batch *batch,
                         const struct drm_loonggpu_exec_ib *ibs)
{
   if (!batch->bpipe_ibs || !ibs)
      return NULL;
   return batch->bpipe_ibs + (ibs - batch->ibs);
}

/* IBs are packed in recording order into one staging allocation. The span
 * includes any alignment padding between the first and last packet. */
static struct loonggpu_resource_view
loonggpu_transfer_ib_view(struct loonggpu_winsys *ws,
                          const struct loonggpu_vk_bo *storage,
                          const struct drm_loonggpu_exec_ib *ibs,
                          uint32_t first, uint32_t end)
{
   const struct drm_loonggpu_exec_ib *last = &ibs[end - 1];
   return (struct loonggpu_resource_view){
      .va = storage->va,
      .token = loonggpu_winsys_va_token(ws, storage->va),
      .offset = ibs[first].addr - storage->va,
      .size = last->addr - ibs[first].addr + (uint64_t)last->size_dw * 4,
      .access = LOONGGPU_RESOURCE_ACCESS_READ,
   };
}

static VkResult
loonggpu_queue_transfer_range(struct loonggpu_queue *queue, struct vk_queue_submit *submit,
                              struct loonggpu_cmd_buffer *cmd, uint32_t first,
                              uint32_t end, bool *cpu_effects,
                              struct drm_loonggpu_sync *inputs, uint32_t wait_count,
                              const struct loonggpu_transfer_batch *batch,
                              const struct drm_loonggpu_exec_ib *ibs,
                              const struct drm_loonggpu_exec_ib *bpipe_ibs)
{
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(&queue->vk);
   struct loonggpu_vk_device *core = device->core;
   if (first > end || end > cmd->transfer_count)
      return VK_ERROR_UNKNOWN;
   while (first < end) {
      if (bpipe_ibs && bpipe_ibs[first].size_dw) {
         /* Issue consecutive 2D transfers in one EXEC. */
         if (!queue->serial || queue->serial_point == UINT64_MAX)
            return VK_ERROR_DEVICE_LOST;
         uint32_t group_end = first + 1;
         while (group_end < end && group_end - first < LOONGGPU_TRANSFER_GROUP_MAX &&
                bpipe_ibs[group_end].size_dw)
            group_end++;
         struct loonggpu_resource_view views[1 + 2 * LOONGGPU_TRANSFER_GROUP_MAX];
         uint32_t view_count = 1;
         views[0] = loonggpu_transfer_ib_view(core->ws, batch->storage, bpipe_ibs, first, group_end);
         for (uint32_t i = first; i < group_end; i++) {
            const struct loonggpu_transfer *t = &cmd->transfers[i];
            const struct loonggpu_image *image = t->image;

            if (!image || !image->va)
               return VK_ERROR_DEVICE_LOST;
            views[view_count++] = (struct loonggpu_resource_view){
               .va = image->va, .token = image->va_token,
               .size = image->tile2 ? image->level_bytes :
                      image->row_pitch * image->vk.extent.height,
               .access = LOONGGPU_RESOURCE_ACCESS_WRITE};
            if (t->kind == LOONGGPU_TRANSFER_IMAGE_COPY) {
               const struct loonggpu_image *src = t->src_image;
               views[view_count++] = (struct loonggpu_resource_view){
                  .va = src->va, .token = src->va_token,
                  .size = src->row_pitch * src->vk.extent.height,
                  .access = LOONGGPU_RESOURCE_ACCESS_READ};
            }
         }
         uint32_t input_count = wait_count;
         if (queue->serial_point)
            inputs[input_count++] = (struct drm_loonggpu_sync){
               .handle = queue->serial,
               .flags = DRM_LOONGGPU_SYNC_TIMELINE,
               .point = queue->serial_point};
         struct drm_loonggpu_sync serial = {
            .handle = queue->serial,
            .flags = DRM_LOONGGPU_SYNC_TIMELINE,
            .point = queue->serial_point + 1};
         VkResult result = loonggpu_vk_submit_tracked(core, core->bpipe_queue,
            &bpipe_ibs[first], group_end - first, inputs, input_count, &serial, 1,
            views, view_count);
         if (result != VK_SUCCESS)
            return result;
         queue->serial_point++;
         if (getenv("LOONGGPU_DEBUG"))
            fprintf(stderr, "loonggpu: transfer bpipe count=%u point=%llu\n",
                    group_end - first, (unsigned long long)queue->serial_point);
         first = group_end;
         continue;
      }
      if (!ibs || !ibs[first].size_dw) {
         uint32_t next = first + 1;
         while (next < end && (!ibs || !ibs[next].size_dw) &&
                (!bpipe_ibs || !bpipe_ibs[next].size_dw))
            next++;
         VkResult result = loonggpu_queue_wait_cpu(queue, submit);
         if (result != VK_SUCCESS)
            return result;
         *cpu_effects = true;
         if (!loonggpu_cmd_buffer_execute_transfer_range(cmd, first, next))
            return VK_ERROR_DEVICE_LOST;
         if (getenv("LOONGGPU_DEBUG"))
            fprintf(stderr, "loonggpu: transfer cpu range=%u..%u\n", first, next);
         first = next;
         continue;
      }
      if (!queue->serial || queue->serial_point == UINT64_MAX)
         return VK_ERROR_DEVICE_LOST;
      /* Consecutive XDMA transfers share one EXEC: the engine walks the IB
       * list in order, so a submission per transfer would only add serial
       * points, resource sets and completion watches.  The winsys coalesces
       * duplicate views while keeping the strongest access, so a buffer that
       * is both source and destination needs no special case here. */
      uint32_t group_end = first + 1;
      while (group_end < end && group_end - first < LOONGGPU_TRANSFER_GROUP_MAX &&
             ibs[group_end].size_dw)
         group_end++;
      struct loonggpu_resource_view views[1 + 2 * LOONGGPU_TRANSFER_GROUP_MAX];
      uint32_t view_count = 1;
      views[0] = loonggpu_transfer_ib_view(core->ws, batch->storage, ibs, first, group_end);
      for (uint32_t i = first; i < group_end; i++) {
         const struct loonggpu_transfer *transfer = &cmd->transfers[i];
         views[view_count++] = (struct loonggpu_resource_view){
            .va = transfer->dst_buffer->va,
            .token = transfer->dst_buffer->va_token,
            .offset = transfer->dst_offset,
            .size = transfer->byte_count,
            .access = LOONGGPU_RESOURCE_ACCESS_WRITE};
         if (transfer->kind != LOONGGPU_TRANSFER_FILL_BUFFER)
            views[view_count++] = (struct loonggpu_resource_view){
               .va = transfer->src_buffer->va,
               .token = transfer->src_buffer->va_token,
               .offset = transfer->src_offset,
               .size = transfer->byte_count,
               .access = LOONGGPU_RESOURCE_ACCESS_READ};
      }
      uint32_t input_count = wait_count;
      if (queue->serial_point)
         inputs[input_count++] = (struct drm_loonggpu_sync){.handle = queue->serial,
            .flags = DRM_LOONGGPU_SYNC_TIMELINE, .point = queue->serial_point};
      struct drm_loonggpu_sync serial = {.handle = queue->serial,
         .flags = DRM_LOONGGPU_SYNC_TIMELINE, .point = queue->serial_point + 1};
      VkResult result = loonggpu_vk_submit_tracked(core, core->xdma_queue,
         &ibs[first], group_end - first, inputs, input_count, &serial, 1,
         views, view_count);
      if (result != VK_SUCCESS)
         return result;
      queue->serial_point++;
      if (getenv("LOONGGPU_DEBUG"))
         fprintf(stderr, "loonggpu: transfer xdma %u ibs point=%llu\n",
                 group_end - first, (unsigned long long)queue->serial_point);
      first = group_end;
   }
   return VK_SUCCESS;
}

/* The texture unit returns zero for fixed opaque borders until a GPIPE
 * border-table preamble has executed after reset. Fixed colors themselves
 * are still encoded in the sampler, so CPIPE does not fetch the table. */
static VkResult
loonggpu_queue_compute_border(struct loonggpu_queue *queue,
                              struct drm_loonggpu_sync *inputs, uint32_t input_count,
                              const struct drm_loonggpu_sync *signal)
{
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(&queue->vk);
   struct loonggpu_vk_bo *table = device->border_table;
   const struct drm_loonggpu_exec_ib ib = {
      .addr = table->va + LOONG_BORDER_TABLE_SIZE,
      .size_dw = LOONG_BORDER_TABLE_PREAMBLE_DWORDS,
   };
   const struct loonggpu_resource_view view = {
      .va = table->va,
      .token = loonggpu_winsys_va_token(device->core->ws, table->va),
      .access = LOONGGPU_RESOURCE_ACCESS_READ,
   };
   return loonggpu_vk_submit_tracked(device->core, loonggpu_queue_gfx_id(device, queue),
      &ib, 1, inputs, input_count, signal, 1, &view, 1);
}

#define LOONGGPU_SCRATCH_DISPATCH_GROUP_LIMIT 64u

static VkResult
loonggpu_queue_compute_tiles(struct loonggpu_queue *queue,
                            const uint8_t kd[LOONGGPU_KD_SIZE],
                            const struct loonggpu_mcs_dispatch *dispatch,
                            struct loonggpu_vk_dispatch_state *state,
                            struct drm_loonggpu_sync *inputs, uint32_t wait_count,
                            bool split)
{
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(&queue->vk);
   const uint32_t *groups = state->block_count;
   const int64_t base[3] = {
      state->global_offset[0], state->global_offset[1], state->global_offset[2],
   };
   uint32_t tile_size[3];
   if (!split) {
      memcpy(tile_size, groups, sizeof(tile_size));
   } else {
      uint32_t group_limit = LOONGGPU_SCRATCH_DISPATCH_GROUP_LIMIT;
      for (unsigned i = 0; i < 3; i++) {
         tile_size[i] = MIN2(groups[i], group_limit);
         group_limit /= tile_size[i];
      }
   }
   struct loonggpu_mcs_dispatch tile = *dispatch;
   for (uint32_t z = 0; z < groups[2]; z += MIN2(tile_size[2], groups[2] - z)) {
      for (uint32_t y = 0; y < groups[1]; y += MIN2(tile_size[1], groups[1] - y)) {
         for (uint32_t x = 0; x < groups[0]; x += MIN2(tile_size[0], groups[0] - x)) {
            const uint32_t first[3] = {x, y, z};
            for (unsigned i = 0; i < 3; i++) {
               tile.grid_size[i] = MIN2(tile_size[i], groups[i] - first[i]) *
                                   tile.group_size[i];
               state->global_offset[i] = base[i] + first[i];
            }
            if (queue->serial_point == UINT64_MAX)
               return VK_ERROR_DEVICE_LOST;
            uint32_t input_count = wait_count;
            struct drm_loonggpu_sync serial = {
               .handle = queue->serial, .flags = DRM_LOONGGPU_SYNC_TIMELINE,
               .point = queue->serial_point,
            };
            if (serial.point)
               inputs[input_count++] = serial;
            serial.point++;
            VkResult result = loonggpu_vk_compute_submit(device->core, kd,
               LOONGGPU_KD_SIZE, &tile, inputs, input_count, &serial, 1, state);
            if (result != VK_SUCCESS) {
               if (getenv("LOONGGPU_DEBUG"))
                  fprintf(stderr, "loonggpu: compute tile %u,%u,%u of %u,%u,%u: %d\n",
                          x, y, z, groups[0], groups[1], groups[2], result);
               return result;
            }
            queue->serial_point = serial.point;
            /* VM_BIND can wait for an active CPIPE dispatch on this VM.
             * Wait for this dispatch before binding the next arena. */
            if (split) {
               result = loonggpu_queue_wait_serial(queue);
               if (result != VK_SUCCESS)
                  return result;
            }
         }
      }
   }
   return VK_SUCCESS;
}

static VkResult
loonggpu_queue_compute(struct loonggpu_queue *queue, struct vk_queue_submit *submit,
                       const struct loonggpu_recorded_dispatch *record,
                       struct drm_loonggpu_sync *inputs, uint32_t wait_count,
                       uint64_t *invocations)
{
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(&queue->vk);
   struct loonggpu_vk_compute_pipeline *pipeline = record->pipeline;
   uint32_t count[3];
   memcpy(count, record->group_count, sizeof(count));
   VkResult result;
   if (record->indirect_buffer) {
      result = loonggpu_queue_wait_cpu(queue, submit);
      if (result != VK_SUCCESS)
         return result;
      result = loonggpu_read_buffer(device, record->indirect_buffer,
                                      record->indirect_offset, count, sizeof(count));
      if (result != VK_SUCCESS)
         return result;
   }
   if (!count[0] || !count[1] || !count[2])
      return VK_SUCCESS;
   if (!pipeline || !queue->serial || queue->serial_point == UINT64_MAX)
      return VK_ERROR_DEVICE_LOST;

   /* Bound each CPIPE watchdog interval and scratch arena for dispatches
    * whose private arrays or spills require per-invocation memory traffic. */
   const bool split = pipeline->scratch_size &&
      (uint64_t)count[0] * count[1] * count[2] > LOONGGPU_SCRATCH_DISPATCH_GROUP_LIMIT;
   if (split) {
      result = loonggpu_queue_wait_cpu(queue, submit);
      if (result != VK_SUCCESS)
         return result;
   }

   struct loonggpu_mcs_dispatch dispatch = {
      .kd_flags = 0x0fac, .entry = pipeline->entry,
      .num_sgprs = pipeline->num_sgprs, .num_vgprs = pipeline->num_vgprs,
      .shared_segment_size = pipeline->shared_size,
      .group_aperture_hi = LOONGGPU_LDS_APERTURE_HI,
      .private_aperture_hi = LOONGGPU_SCRATCH_APERTURE_HI,
      .float_mode = LOONGGPU_KD_FLOAT_MODE_UNSET,
   };
   for (uint32_t i = 0; i < 3; i++) {
      uint64_t grid = (uint64_t)count[i] * record->local_size[i];
      if (!record->local_size[i] || record->local_size[i] > UINT16_MAX || grid > UINT32_MAX)
         return vk_error(device, VK_ERROR_UNKNOWN);
      dispatch.group_size[i] = record->local_size[i];
      dispatch.grid_size[i] = grid;
   }
   struct loonggpu_kd kd = {
      .num_sgprs = pipeline->num_sgprs, .num_vgprs = pipeline->num_vgprs,
      .shared_segment_size = pipeline->shared_size, .entry = pipeline->entry,
   };
   uint8_t kd_bytes[LOONGGPU_KD_SIZE];
   if (!loonggpu_kd_build(kd_bytes, sizeof(kd_bytes), &kd))
      return vk_error(device, VK_ERROR_UNKNOWN);

   struct loonggpu_submit_views views = {.alloc = &device->vk.alloc};
   void *tables = NULL;
   bool uses_opaque_border = false;
   const struct loonggpu_descriptor_state *descriptors = &record->descriptors;
   if (!loonggpu_submit_add_descriptor_resources(device->core->ws, descriptors,
                                                &views)) {
      result = loonggpu_submit_views_error(&views);
      goto out;
   }
   uint32_t table_offsets[LOONGGPU_DESCRIPTOR_SETS] = {0};
   const uint32_t table_bytes =
      loonggpu_descriptor_state_table_offsets(descriptors, table_offsets);
   struct loonggpu_vk_dispatch_state state = {
      .code = pipeline->code,
      .set_count = descriptors->count, .descriptor_bytes = table_bytes,
      .scratch_size = pipeline->scratch_size,
      .push_constants = record->push.data, .push_constant_size = record->push.size,
      .arena_pool = queue->compute_arena,
   };
   memcpy(state.descriptor_offsets, table_offsets, sizeof(table_offsets));
   memcpy(state.block_count, count, sizeof(count));
   memcpy(state.group_size, record->local_size, sizeof(record->local_size));
   for (uint32_t i = 0; i < 3; i++)
      state.global_offset[i] = (int64_t)record->base_group[i];
   if (descriptors->count) {
      if (table_bytes) {
         tables = vk_alloc(&device->vk.alloc, table_bytes, 8,
            VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
         if (!tables) {
            result = VK_ERROR_OUT_OF_HOST_MEMORY;
            goto out;
         }
         if (!loonggpu_descriptor_state_pack(descriptors, tables, table_bytes,
                                             &uses_opaque_border)) {
            result = VK_ERROR_UNKNOWN;
            goto out;
         }
      }
      for (uint32_t set = 0; set < descriptors->count; set++)
         if (descriptors->sets[set])
            state.descriptor_set_mask |= 1u << set;
      state.descriptor_tables = tables;
      if (getenv("LOONGGPU_DUMP_DESC")) {
         fprintf(stderr, "loonggpu: descriptor sets=%u mask=0x%x bytes=%u\n",
                 descriptors->count, state.descriptor_set_mask, table_bytes);
         for (uint32_t s = 0; s < descriptors->count && s < LOONGGPU_DESCRIPTOR_SETS; s++) {
            const struct loonggpu_descriptor_set *set = descriptors->sets[s];
            if (!set) { fprintf(stderr, "loonggpu:   set%u = none\n", s); continue; }
            const uint32_t *t = (const uint32_t *)((const uint8_t *)tables + table_offsets[s]);
            fprintf(stderr, "loonggpu:   set%u off=%u writes=%u slots=%u t0=%08x %08x %08x %08x\n",
                    s, table_offsets[s], set->write_count, set->slot_count,
                    t[0], t[1], t[2], t[3]);
         }
      }
   }
   if (uses_opaque_border) {
      if (queue->serial_point >= UINT64_MAX - 1) {
         result = VK_ERROR_DEVICE_LOST;
         goto out;
      }
      struct drm_loonggpu_sync serial = {
         .handle = queue->serial, .flags = DRM_LOONGGPU_SYNC_TIMELINE,
         .point = queue->serial_point,
      };
      uint32_t input_count = wait_count;
      if (serial.point)
         inputs[input_count++] = serial;
      serial.point++;
      result = loonggpu_queue_compute_border(queue, inputs, input_count, &serial);
      if (result != VK_SUCCESS)
         goto out;
      queue->serial_point = serial.point;
   }
   const bool buffer_device_address = device->vk.enabled_features.bufferDeviceAddress;
   if (buffer_device_address)
      mtx_lock(&device->address_buffers_lock);
   if (!buffer_device_address || loonggpu_submit_add_address_buffers(device, &views)) {
      state.resource_views = views.data;
      state.resource_view_count = views.count;
      result = loonggpu_queue_compute_tiles(queue, kd_bytes, &dispatch, &state,
                                           inputs, wait_count, split);
   } else {
      result = loonggpu_submit_views_error(&views);
   }
   if (buffer_device_address)
      mtx_unlock(&device->address_buffers_lock);
out:
   vk_free(&device->vk.alloc, tables);
   loonggpu_submit_views_finish(&views);
   if (result == VK_SUCCESS) {
      if (invocations)
         *invocations += (uint64_t)count[0] * count[1] * count[2] *
                         record->api_workgroup_invocations;
      result = loonggpu_queue_refresh_image_views(queue, submit, &record->descriptors, NULL);
   }
   return result;
}

static VkResult
loonggpu_queue_end_query(struct loonggpu_queue *queue,
                         struct loonggpu_query_pool *pool, uint32_t index, bool empty,
                         struct drm_loonggpu_sync *inputs, uint32_t wait_count)
{
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(&queue->vk);
   struct loonggpu_winsys *ws = device->core->ws;
   struct loonggpu_vk_bo *packet = NULL;
   VkResult result;
   uint32_t input_count = wait_count;

   if (!queue->serial || queue->serial_point == UINT64_MAX)
      return VK_ERROR_DEVICE_LOST;
   if (index >= pool->query_count)
      return VK_ERROR_UNKNOWN;
   result = loonggpu_vk_bo_create(device->core, 32, 0, &packet);
   if (result != VK_SUCCESS)
      return result;

   const uint32_t selector = loonggpu_query_pool_selector();
   const uint64_t address = pool->bo->gpu_va + (uint64_t)index * sizeof(uint64_t);
   uint32_t *ib = packet->map;
   unsigned dwords = 0;
   if (empty)
      ib[dwords++] = (selector << 8) | UINT32_C(0x0d);
   ib[dwords++] = (selector << 8) | UINT32_C(0x0c);
   ib[dwords++] = (uint32_t)address;
   ib[dwords++] = (uint32_t)(address >> 32);
   ib[dwords++] = UINT32_C(0x00000f05);

   struct drm_loonggpu_exec_ib ibs[1] = {{.addr = packet->va, .size_dw = dwords}};
   struct loonggpu_resource_view views[2] = {
      {.va = packet->va,
       .token = loonggpu_winsys_va_token(ws, packet->va),
       .access = LOONGGPU_RESOURCE_ACCESS_READ},
      {.va = pool->bo->va,
       .token = loonggpu_winsys_va_token(ws, pool->bo->va),
       .access = LOONGGPU_RESOURCE_ACCESS_WRITE},
   };
   if (queue->serial_point)
      inputs[input_count++] = (struct drm_loonggpu_sync){.handle = queue->serial,
         .flags = DRM_LOONGGPU_SYNC_TIMELINE, .point = queue->serial_point};
   struct drm_loonggpu_sync serial = {.handle = queue->serial,
      .flags = DRM_LOONGGPU_SYNC_TIMELINE, .point = queue->serial_point + 1};
   result = loonggpu_vk_submit_tracked(device->core, loonggpu_queue_gfx_id(device, queue),
                                       ibs, 1, inputs, input_count, &serial, 1,
                                       views, 2);
   loonggpu_vk_bo_destroy(device->core, packet);
   if (result == VK_SUCCESS)
      queue->serial_point++;
   return result;
}

/* Internal draws and draws counted by the fragment shader end the native
 * segment. Keep its result until the next native segment reuses the slot. */
struct loonggpu_occlusion_query {
   struct loonggpu_query_pool *pool;
   uint32_t index;
   uint64_t previous_samples;
   bool counting;
   bool saved_segment;
};

static bool
loonggpu_shader_counts_query(const struct loonggpu_recorded_draw *draw)
{
   const struct loonggpu_pipeline *pipeline = draw->pipeline;
   if (draw->internal_draw || draw->rasterizer_discard || !pipeline || !pipeline->query_fs)
      return false;

   const struct lco_shader_info *fs = &pipeline->fs_binary.info;
   if (pipeline->samples == VK_SAMPLE_COUNT_1_BIT)
      return loonggpu_layer_record_bytes(draw) && loonggpu_draw_has_inert_depth_stencil(draw);
   if (fs->early_fragment_tests)
      return loonggpu_draw_can_replay_samples(draw);
   const bool changes_coverage = fs->uses_discard || fs->exports_coverage;
   if (loonggpu_draw_has_inert_depth_stencil(draw))
      return changes_coverage;

   /* A read-only depth test can supply its surviving samples to the FS.
    * With writes enabled, a late shader mask must reach the depth unit.
    * In that case only ALWAYS makes its final count available in the FS. */
   return loonggpu_draw_has_pixel_depth_test(draw) &&
          (!draw->depth_write_enable || !changes_coverage ||
           draw->depth_compare_op == VK_COMPARE_OP_ALWAYS);
}

static VkResult
loonggpu_query_begin_draw(struct loonggpu_queue *queue, struct vk_queue_submit *submit,
                          struct loonggpu_occlusion_query *query, int32_t *begin)
{
   *begin = -1;
   if (!query->pool || query->counting)
      return VK_SUCCESS;
   if (query->saved_segment) {
      VkResult result = loonggpu_queue_wait_cpu(queue, submit);
      if (result != VK_SUCCESS)
         return result;
      query->previous_samples += __atomic_load_n(&query->pool->slots[query->index],
                                                 __ATOMIC_ACQUIRE);
      query->saved_segment = false;
   }
   *begin = query->index;
   query->counting = true;
   return VK_SUCCESS;
}

static VkResult
loonggpu_xfb_counters(struct loonggpu_device *device, const struct loonggpu_recorded_command *node,
                      struct loonggpu_xfb_state *xfb, bool *cpu_effects)
{
   xfb->active = node->kind == LOONGGPU_RECORDED_BEGIN_XFB;
   if (xfb->active)
      memset(xfb->cursor, 0, sizeof(xfb->cursor));
   for (unsigned i = 0; i < node->xfb.count; i++) {
      const struct loonggpu_xfb_binding *counter = &node->xfb.buffers[i];
      if (!counter->buffer)
         continue;
      uint32_t *cursor = &xfb->cursor[node->xfb.first + i];
      if (xfb->active) {
         VkResult result = loonggpu_read_buffer(device, counter->buffer, counter->offset, cursor, sizeof(*cursor));
         if (result != VK_SUCCESS)
            return result;
      } else {
         uint8_t *map;
         struct loonggpu_cpu_lease *lease;
         VkResult result = loonggpu_buffer_cpu_begin(device, counter->buffer, counter->offset, sizeof(*cursor),
            LOONGGPU_CPU_ACCESS_READ | LOONGGPU_CPU_ACCESS_WRITE, &map, &lease);
         if (result != VK_SUCCESS)
            return result;
         memcpy(map, cursor, sizeof(*cursor));
         *cpu_effects = true;
         int ret = loonggpu_winsys_bo_cpu_access_end(lease);
         if (ret)
            return vk_device_set_lost(&device->vk, "transform feedback counter cache END failed: %d", ret);
      }
   }
   return VK_SUCCESS;
}

static VkResult
loonggpu_queue_commands(struct loonggpu_queue *queue, struct vk_queue_submit *submit,
                        struct loonggpu_cmd_buffer *cmd, struct drm_loonggpu_sync *inputs,
                        uint32_t wait_count, bool *cpu_effects,
                        const struct loonggpu_transfer_batch *batch,
                        const struct drm_loonggpu_exec_ib *transfer_ibs)
{
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(&queue->vk);
   if (cmd->draw_count > cmd->draw_capacity ||
       cmd->transfer_count > cmd->transfer_capacity || cmd->transfer_conflict)
      return VK_ERROR_UNKNOWN;
   /* Query setup and sample replay both inspect pipelines before encoding draws. */
   for (uint32_t i = 0; i < cmd->draw_count; i++) {
      if (!cmd->draws[i].pipeline)
         return vk_device_set_lost(&device->vk, "graphics submit: draw has no pipeline");
   }

   uint32_t transfer_cursor = 0;
   bool discard = false;
   struct loonggpu_xfb_state xfb = {0};
   struct loonggpu_occlusion_query query = {0};
   struct loonggpu_pipeline_statistics statistics = {0};
   uint64_t generated = 0;
   for (const struct loonggpu_recorded_command *node = cmd->commands; node;) {
      VkResult result = loonggpu_queue_transfer_range(queue, submit, cmd, transfer_cursor,
                                                      node->transfers_before, cpu_effects,
                                                      inputs, wait_count, batch, transfer_ibs,
                                                      loonggpu_batch_bpipe_ibs(batch, transfer_ibs));
      if (result != VK_SUCCESS)
         return result;
      transfer_cursor = node->transfers_before;
      if (node->kind == LOONGGPU_RECORDED_BIND_XFB) {
         memcpy(xfb.buffers + node->xfb.first, node->xfb.buffers, node->xfb.count * sizeof(xfb.buffers[0]));
         node = node->next;
         continue;
      }
      if (node->kind == LOONGGPU_RECORDED_BEGIN_XFB || node->kind == LOONGGPU_RECORDED_END_XFB) {
         result = loonggpu_queue_wait_cpu(queue, submit);
         if (result == VK_SUCCESS)
            result = loonggpu_xfb_counters(device, node, &xfb, cpu_effects);
         if (result != VK_SUCCESS)
            return result;
         node = node->next;
         continue;
      }
      if (node->kind == LOONGGPU_RECORDED_BEGIN_CONDITION) {
         /* Latch the predicate once per execution, after GPU producers and
          * incoming semaphore waits. Flattened secondaries share this scope. */
         uint32_t predicate;
         result = loonggpu_queue_wait_cpu(queue, submit);
         if (result == VK_SUCCESS)
            result = loonggpu_read_buffer(device, node->condition.buffer, node->condition.offset,
                                          &predicate, sizeof(predicate));
         if (result != VK_SUCCESS)
            return result;
         discard = (predicate == 0) != node->condition.inverted;
         node = node->next;
         continue;
      }
      if (node->kind == LOONGGPU_RECORDED_END_CONDITION) {
         discard = false;
         node = node->next;
         continue;
      }
      if (node->kind == LOONGGPU_RECORDED_BEGIN_CLEAR && discard) {
         while (node && node->kind != LOONGGPU_RECORDED_END_CLEAR)
            node = node->next;
         if (!node)
            return VK_ERROR_UNKNOWN;
         transfer_cursor = node->transfers_before;
      }
      if (node->kind == LOONGGPU_RECORDED_BEGIN_CLEAR || node->kind == LOONGGPU_RECORDED_END_CLEAR ||
          (discard && node->kind == LOONGGPU_RECORDED_DISPATCH)) {
         node = node->next;
         continue;
      }
      if (node->kind == LOONGGPU_RECORDED_DISPATCH) {
         result = loonggpu_queue_compute(queue, submit, &node->dispatch, inputs, wait_count,
                                         (statistics.mask & VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT) ?
                                         &statistics.compute_invocations : NULL);
         if (result != VK_SUCCESS && getenv("LOONGGPU_DEBUG") && node->dispatch.pipeline)
            fprintf(stderr, "loonggpu: pid=%d dispatch failed (%d) entry=%#llx\n",
                    getpid(), result, (unsigned long long)node->dispatch.pipeline->entry);
         if (result != VK_SUCCESS)
            return result;
         node = node->next;
         continue;
      }
      if (node->kind == LOONGGPU_RECORDED_BARRIER ||
          node->kind == LOONGGPU_RECORDED_SET_EVENT ||
          node->kind == LOONGGPU_RECORDED_RESET_EVENT ||
          node->kind == LOONGGPU_RECORDED_WAIT_EVENT) {
         /* A trailing barrier has no local consumer. Image layouts are fixed,
          * and the queue join already waits for the serial and input fences
          * before publishing signals. Keep host waits for events and copies. */
         if (node->kind == LOONGGPU_RECORDED_BARRIER && !node->next &&
             transfer_cursor == cmd->transfer_count &&
             submit->command_buffers[submit->command_buffer_count - 1] == &cmd->vk)
            break;
         /* Split the batch at the dependency. Wait for the incoming
          * semaphores and the completion sequence of every preceding engine
          * job on this queue before starting the consumer. */
         result = loonggpu_queue_wait_cpu(queue, submit);
         if (result != VK_SUCCESS)
            return result;
         result = vk_device_check_status(&device->vk);
         if (result != VK_SUCCESS)
            return result;
         if (node->kind == LOONGGPU_RECORDED_WAIT_EVENT) {
            result = loonggpu_event_wait(&device->vk, node->event);
         } else if (node->kind != LOONGGPU_RECORDED_BARRIER) {
            result = loonggpu_event_write(&device->vk, node->event,
                                          node->kind == LOONGGPU_RECORDED_SET_EVENT);
            if (result == VK_SUCCESS)
               *cpu_effects = true;
         }
         if (result != VK_SUCCESS)
            return result;
         node = node->next;
         continue;
      }
      if (node->kind == LOONGGPU_RECORDED_BEGIN_QUERY) {
         if (node->query.pool->query_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT) {
            generated = 0;
            statistics.generated_query = &generated;
            node = node->next;
            continue;
         }
         if (node->query.pool->query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) {
            xfb.primitives_written = xfb.primitives_needed = 0;
            node = node->next;
            continue;
         }
         if (node->query.pool->query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
            statistics = (struct loonggpu_pipeline_statistics){
               .mask = node->query.pool->statistics,
               .generated_query = statistics.generated_query,
            };
            node = node->next;
            continue;
         }
         query = (struct loonggpu_occlusion_query){
            .pool = node->query.pool, .index = node->query.first,
         };
         node = node->next;
         continue;
      }
      if (node->kind == LOONGGPU_RECORDED_END_QUERY) {
         if (node->query.pool->query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT ||
             node->query.pool->query_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT) {
            result = loonggpu_queue_wait_cpu(queue, submit);
            if (result != VK_SUCCESS)
               return result;
            struct loonggpu_query_values values = {0};
            if (node->query.pool->query_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT) {
               values.data[0] = generated;
               statistics.generated_query = NULL;
            } else {
               values.data[0] = xfb.primitives_written;
               values.data[1] = xfb.primitives_needed;
            }
            loonggpu_query_pool_publish_values(node->query.pool, node->query.first, node->query.count, &values);
            *cpu_effects = true;
            node = node->next;
            continue;
         }
         if (node->query.pool->query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
            result = loonggpu_queue_wait_cpu(queue, submit);
            if (result != VK_SUCCESS)
               return result;
            struct loonggpu_query_values values = {0};
            unsigned n = 0;
            if (statistics.mask & VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT)
               values.data[n++] = statistics.vertices;
            if (statistics.mask & VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT)
               values.data[n++] = statistics.primitives;
            if (statistics.mask & VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT)
               values.data[n++] = statistics.vertex_invocations;
            if (statistics.mask & VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT)
               values.data[n++] = statistics.geometry_invocations;
            const uint64_t gs_output = statistics.geometry_primitives - statistics.prefix_primitives;
            if (statistics.mask & VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT)
               values.data[n++] = gs_output;
            /* LG200 counts generated primitives even with rasterizer discard. */
            if (statistics.mask & VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT)
               values.data[n++] = loonggpu_primitives_generated(&statistics);
            if (statistics.mask & VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT)
               values.data[n++] = statistics.clipped_primitives;
            if (statistics.mask & VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT)
               values.data[n++] = statistics.fragment_invocations;
            /* Each requested statistic occupies a word. LG200 currently
             * exposes no tessellation stages, so neither stage executes. */
            if (statistics.mask & VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_CONTROL_SHADER_PATCHES_BIT)
               values.data[n++] = 0;
            if (statistics.mask & VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT)
               values.data[n++] = 0;
            if (statistics.mask & VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT)
               values.data[n++] = statistics.compute_invocations;
            assert(n == node->query.pool->result_count);
            loonggpu_query_pool_publish_values(node->query.pool, node->query.first,
                                              node->query.count, &values);
            statistics.mask = 0;
            *cpu_effects = true;
            node = node->next;
            continue;
         }
         assert(query.pool == node->query.pool && query.index == node->query.first);
         if (!query.saved_segment)
            result = loonggpu_queue_end_query(queue, query.pool, query.index,
                                              !query.counting, inputs, wait_count);
         if (result != VK_SUCCESS)
            return result;
         loonggpu_query_pool_publish(query.pool, query.index, node->query.count, query.previous_samples,
                                     queue->serial, queue->serial_point);
         query = (struct loonggpu_occlusion_query){0};
         node = node->next;
         continue;
      }
      if (node->kind == LOONGGPU_RECORDED_WRITE_TIMESTAMP) {
         result = loonggpu_queue_wait_cpu(queue, submit);
         if (result != VK_SUCCESS)
            return result;
         result = vk_device_check_status(&device->vk);
         if (result != VK_SUCCESS)
            return result;
         uint64_t ticks;
         result = loonggpu_get_timestamp(&device->vk, &ticks);
         if (result != VK_SUCCESS)
            return result;
         const struct loonggpu_query_values values = {.data = {ticks}};
         loonggpu_query_pool_publish_values(node->query.pool, node->query.first,
                                           node->query.count, &values);
         *cpu_effects = true;
         node = node->next;
         continue;
      }
      if (node->kind == LOONGGPU_RECORDED_RESET_QUERY) {
         /* The reset must not overtake GPU writes the pool still sees. */
         result = loonggpu_queue_wait_cpu(queue, submit);
         if (result != VK_SUCCESS)
            return result;
         loonggpu_query_pool_reset_range(node->query.pool, node->query.first,
                                         node->query.count);
         node = node->next;
         continue;
      }
      if (node->kind == LOONGGPU_RECORDED_COPY_QUERY_RESULTS) {
         result = loonggpu_queue_wait_cpu(queue, submit);
         if (result != VK_SUCCESS)
            return result;
         result = loonggpu_query_pool_copy_results(node->query.pool,
                                                   node->query.first,
                                                   node->query.count, node->query.dst,
                                                   node->query.dst_offset,
                                                   node->query.stride,
                                                   node->query.flags);
         if (result != VK_SUCCESS)
            return result;
         *cpu_effects = true;
         node = node->next;
         continue;
      }
      if (node->kind != LOONGGPU_RECORDED_DRAW || node->draw_index >= cmd->draw_count)
         return VK_ERROR_UNKNOWN;
      const struct loonggpu_recorded_draw *record = &cmd->draws[node->draw_index];
      /* A false conditional-rendering predicate skips application draws and
       * clear draws.  Resolve draws still run: they belong to the rendering
       * scope that produced them, not to the skipped command. */
      if (discard && (!record->internal_draw || record->clear_draw)) {
         node = node->next;
         continue;
      }
      const bool captured = record->geometry && record->geometry->strip_capture && record->geometry->clip_layout;
      const bool signed_count = query.pool && (captured || (!statistics.mask && !record->indirect)) &&
                                loonggpu_signed_depth_primitive(device, record);
      const bool shader_count = query.pool && !signed_count && loonggpu_shader_counts_query(record);
      const bool native_draw = !record->internal_draw && !shader_count && !signed_count;
      if (!native_draw && query.counting) {
         result = loonggpu_queue_end_query(queue, query.pool, query.index,
                                              false, inputs, wait_count);
         if (result != VK_SUCCESS)
            return result;
         query.counting = false;
         query.saved_segment = true;
      }
      struct loonggpu_recorded_draw shader_draw;
      const bool gs_query = statistics.generated_query || (statistics.mask & LOONGGPU_GENERATED_STATISTICS);
      const bool vs_query = statistics.mask & VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT;
      const bool fs_query = statistics.mask & VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
      const bool clip_query = statistics.mask & VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT;
      if (xfb.active || signed_count || shader_count || gs_query || vs_query || fs_query || clip_query) {
         shader_draw = *record;
         shader_draw.xfb = xfb.active && !record->internal_draw ? &xfb : NULL;
         record = &shader_draw;
      }
      if (clip_query && !record->internal_draw)
         shader_draw.clipped_primitives = &statistics.clipped_primitives;
      if (fs_query && !record->internal_draw && !record->rasterizer_discard &&
          record->pipeline->counted_fs[LOONGGPU_FS_NORMAL])
         shader_draw.fs_invocations = &statistics.fragment_invocations;
      if (vs_query && !record->internal_draw)
         shader_draw.vs_invocations = &statistics.vertex_invocations;
      if (gs_query && !record->internal_draw && record->pipeline->api_gs_invocations)
         shader_draw.gs_primitives = &statistics.geometry_primitives;
      if (signed_count) {
         shader_draw.signed_depth_samples = &query.previous_samples;
         shader_draw.occlusion_query_active = false;
      }
      if (shader_count) {
         shader_draw.query_counter_bo = query.pool->bo;
         shader_draw.query_counter_va = query.pool->bo->gpu_va +
            ((uint64_t)query.pool->query_count + query.index) * sizeof(uint64_t);
      }
      if (!record->indirect) {
         uint32_t count = 1;
         const bool refresh_images = loonggpu_draw_needs_refresh(record);
         const bool index_upload = loonggpu_draw_needs_index_upload(record);
         const struct loonggpu_recorded_command *next = node->next;
         /* Both restart scans and byte-index uploads read at the draw boundary. */
         while (!xfb.active && !refresh_images && !index_upload && !signed_count && !shader_count && !gs_query && !vs_query && !fs_query && !clip_query &&
                count < LOONGGPU_GFX_BATCH_DRAWS &&
                next && next->kind == LOONGGPU_RECORDED_DRAW &&
                next->draw_index == node->draw_index + count && next->draw_index < cmd->draw_count &&
                (!discard || (cmd->draws[next->draw_index].internal_draw &&
                              !cmd->draws[next->draw_index].clear_draw)) &&
                !cmd->draws[next->draw_index].indirect && next->transfers_before == transfer_cursor &&
                !loonggpu_draw_needs_index_upload(&cmd->draws[next->draw_index]) &&
                !((statistics.mask & LOONGGPU_ASSEMBLY_STATISTICS) && cmd->draws[next->draw_index].indexed &&
                  cmd->draws[next->draw_index].primitive_restart) &&
                !loonggpu_draw_needs_refresh(&cmd->draws[next->draw_index]) &&
                (!query.pool || (record->internal_draw == cmd->draws[next->draw_index].internal_draw &&
                                  !loonggpu_shader_counts_query(&cmd->draws[next->draw_index]) &&
                                  !loonggpu_signed_depth_primitive(device, &cmd->draws[next->draw_index])))) {
            count++;
            next = next->next;
         }
         int32_t query_begin = -1;
         if (native_draw) {
            result = loonggpu_query_begin_draw(queue, submit, &query, &query_begin);
            if (result != VK_SUCCESS)
               return result;
         }
         const bool end = query.counting && next && next->kind == LOONGGPU_RECORDED_END_QUERY &&
                          next->query.pool == query.pool && next->transfers_before == transfer_cursor;
         result = loonggpu_queue_draws(queue, submit, cmd, record, count, inputs, wait_count,
                                       query.counting ? query.pool : NULL, query_begin,
                                       end ? (int32_t)query.index : -1, &statistics);
         if (result != VK_SUCCESS && getenv("LOONGGPU_DEBUG")) {
            for (uint32_t i = 0; i < count && i < 8; i++)
               fprintf(stderr, "loonggpu: pid=%d draw %u failed batch (%d) pipeline=%p\n",
                       getpid(), node->draw_index + i, result, (void *)record[i].pipeline);
         }
         if (result == VK_SUCCESS && refresh_images)
            result = loonggpu_queue_refresh_image_views(queue, submit, &record->descriptors, record);
         if (result != VK_SUCCESS)
            return result;
         if (end) {
            loonggpu_query_pool_publish(query.pool, query.index, next->query.count, query.previous_samples,
                                        queue->serial, queue->serial_point);
            query = (struct loonggpu_occlusion_query){0};
            next = next->next;
         }
         node = next;
         continue;
      }
      /* A previous draw may write either parameter or count data. Resolve at
       * this command boundary, after preceding GPU and CPU producers, not at
       * recording or once at the beginning of the entire submission. */
      result = loonggpu_queue_wait_cpu(queue, submit);
      if (result != VK_SUCCESS)
         return result;
      uint32_t count = record->indirect_count;
      if (record->count_buffer) {
         uint32_t actual;
         result = loonggpu_read_buffer(device, record->count_buffer, record->count_offset,
                                         &actual, sizeof(actual));
         if (result != VK_SUCCESS)
            return result;
         count = MIN2(count, actual);
      }
      for (uint32_t i = 0; i < count; i++) {
         struct loonggpu_recorded_draw draw = *record;
         uint64_t offset = record->indirect_offset + (uint64_t)i * record->indirect_stride;
         if (draw.byte_count_vertex_stride) {
            uint32_t bytes;
            result = loonggpu_read_buffer(device, draw.indirect_buffer, offset, &bytes, sizeof(bytes));
            if (result != VK_SUCCESS)
               return result;
            draw.vertex_count = bytes > draw.byte_count_bias ?
               (bytes - draw.byte_count_bias) / draw.byte_count_vertex_stride : 0;
         } else if (draw.indexed) {
            VkDrawIndexedIndirectCommand args;
            result = loonggpu_read_buffer(device, record->indirect_buffer, offset,
                                            &args, sizeof(args));
            if (result != VK_SUCCESS)
               return result;
            draw.index_count = args.indexCount;
            draw.instance_count = args.instanceCount;
            draw.first_index = args.firstIndex;
            draw.vertex_offset = args.vertexOffset;
            draw.first_instance = args.firstInstance;
         } else {
            VkDrawIndirectCommand args;
            result = loonggpu_read_buffer(device, record->indirect_buffer, offset,
                                            &args, sizeof(args));
            if (result != VK_SUCCESS)
               return result;
            draw.vertex_count = args.vertexCount;
            draw.instance_count = args.instanceCount;
            draw.first_vertex = args.firstVertex;
            draw.first_instance = args.firstInstance;
         }
         if (!draw.instance_count || !(draw.indexed ? draw.index_count : draw.vertex_count))
            continue;
         draw.draw_id = i;
         int32_t query_begin = -1;
         if (native_draw) {
            result = loonggpu_query_begin_draw(queue, submit, &query, &query_begin);
            if (result != VK_SUCCESS)
               return result;
         }
         result = loonggpu_queue_draws(queue, submit, cmd, &draw, 1, inputs,
                                       wait_count, query.counting ? query.pool : NULL,
                                       query_begin, -1, &statistics);
         if (result == VK_SUCCESS && loonggpu_draw_needs_refresh(&draw))
            result = loonggpu_queue_refresh_image_views(queue, submit, &draw.descriptors, &draw);
         if (result != VK_SUCCESS)
            return result;
      }
      node = node->next;
   }
   return loonggpu_queue_transfer_range(queue, submit, cmd, transfer_cursor,
                                        cmd->transfer_count, cpu_effects,
                                        inputs, wait_count, batch, transfer_ibs,
                                        loonggpu_batch_bpipe_ibs(batch, transfer_ibs));
}


static VkResult
loonggpu_queue_submit(struct vk_queue *vk, struct vk_queue_submit *submit)
{
   struct loonggpu_queue *queue = container_of(vk, struct loonggpu_queue, vk);
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(vk);
   VkResult result;
   struct drm_loonggpu_sync local_inputs[8], local_signals[8];
   struct drm_loonggpu_sync *inputs = local_inputs, *signals = local_signals;
   struct loonggpu_transfer_batch batch = {0};
   size_t transfer_offset = 0;
   uint32_t wait_count = 0;
   const uint64_t call_start = queue->serial_point;
   bool cpu_effects = false;
#define LOONGGPU_SUBMIT_RETURN(r) \
   do { \
      VkResult result_ = (r); \
      if (getenv("LOONGGPU_DEBUG") && result_ != VK_SUCCESS) \
         fprintf(stderr, "submit: fail result=%d line=%d\n", result_, __LINE__); \
      if (inputs != local_inputs) free(inputs); \
      if (signals != local_signals) free(signals); \
      free(batch.ibs); free(batch.bpipe_ibs); \
      if (batch.owns_storage) \
         loonggpu_vk_bo_destroy(device->core, batch.storage); \
      if (result_ != VK_SUCCESS && (cpu_effects || queue->serial_point != call_start)) { \
         if (getenv("LOONGGPU_DEBUG")) \
            fprintf(stderr, "submit: partial -> device lost\n"); \
         return vk_device_set_lost(&device->vk, "partial queue submission failed"); \
      } \
      return result_; \
   } while (0)

   if (getenv("LOONGGPU_DEBUG"))
      fprintf(stderr, "submit: cls=%u waits=%u signals=%u serial=%llu\n",
              submit->command_buffer_count, submit->wait_count, submit->signal_count,
              (unsigned long long)queue->serial_point);
   if (loonggpu_device_is_lost(device))
      LOONGGPU_SUBMIT_RETURN(VK_ERROR_DEVICE_LOST);
   if (submit->is_protected)
      LOONGGPU_SUBMIT_RETURN(VK_ERROR_FEATURE_NOT_PRESENT);
   if ((uint64_t)submit->wait_count + 1 > SIZE_MAX / sizeof(*inputs))
      LOONGGPU_SUBMIT_RETURN(VK_ERROR_OUT_OF_HOST_MEMORY);
   if (submit->wait_count >= ARRAY_SIZE(local_inputs))
      inputs = calloc((size_t)submit->wait_count + 1, sizeof(*inputs));
   if (submit->signal_count > ARRAY_SIZE(local_signals))
      signals = calloc(submit->signal_count, sizeof(*signals));
   if (!inputs || (submit->signal_count && !signals))
      LOONGGPU_SUBMIT_RETURN(VK_ERROR_OUT_OF_HOST_MEMORY);
   for (uint32_t i = 0; i < submit->wait_count; i++) {
      if ((submit->waits[i].sync->flags & VK_SYNC_IS_TIMELINE) &&
          !submit->waits[i].wait_value)
         continue;
      if (!loonggpu_native_sync(submit->waits[i].sync, submit->waits[i].wait_value,
                                &inputs[wait_count++]))
         LOONGGPU_SUBMIT_RETURN(VK_ERROR_FEATURE_NOT_PRESENT);
   }
   for (uint32_t i = 0; i < submit->signal_count; i++) {
      if (!loonggpu_native_sync(submit->signals[i].sync, submit->signals[i].signal_value,
                                &signals[i]))
         LOONGGPU_SUBMIT_RETURN(VK_ERROR_FEATURE_NOT_PRESENT);
   }
   loonggpu_vk_device_reap(device->core);
   if (vk_queue_submit_has_bind(submit)) {
      /* The queue worker can wait for future points without blocking the
       * submitting thread. No VM or resource lock is held across waits. */
      result = loonggpu_queue_wait_cpu(queue, submit);
      if (result == VK_SUCCESS)
         result = loonggpu_sparse_submit(device, submit);
      /* A synchronous bind has completed all GPUVA, CPU alias and feedback
       * updates here. The worker orders subsequent submits and QueueWaitIdle
       * drains it. Only a fence or semaphore needs a new tail job. */
      if (result == VK_SUCCESS && submit->signal_count) {
         cpu_effects = true;
         result = loonggpu_queue_signal(queue, inputs, 0, signals, submit->signal_count);
      }
      LOONGGPU_SUBMIT_RETURN(result);
   }
   result = loonggpu_transfer_batch_prepare(device->core, queue, submit, &batch);
   if (result != VK_SUCCESS)
      LOONGGPU_SUBMIT_RETURN(result);
   result = loonggpu_queue_fold_waits(queue, inputs, &wait_count);
   if (result != VK_SUCCESS)
      LOONGGPU_SUBMIT_RETURN(result);
   for (uint32_t j = 0; j < submit->command_buffer_count; j++) {
      struct loonggpu_cmd_buffer *cmd =
         container_of(submit->command_buffers[j], struct loonggpu_cmd_buffer, vk);
      if (!queue->serial || queue->serial_point == UINT64_MAX)
         LOONGGPU_SUBMIT_RETURN(VK_ERROR_DEVICE_LOST);

      if (cmd->descriptor_conflict)
         LOONGGPU_SUBMIT_RETURN(
            vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                      "a bound descriptor set holds a binding this driver cannot encode (image pitch or sampler field out of range)"));

      if (cmd->draw_conflict)
         LOONGGPU_SUBMIT_RETURN(
            vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                      "command buffer draw state cannot be submitted (draw outside a scope or missing state)"));

      if (cmd->vk.record_result != VK_SUCCESS)
         LOONGGPU_SUBMIT_RETURN(cmd->vk.record_result);
      result = loonggpu_queue_commands(queue, submit, cmd, inputs, wait_count, &cpu_effects,
         &batch, batch.ibs ? batch.ibs + transfer_offset : NULL);
      transfer_offset += cmd->transfer_count;
      if (result != VK_SUCCESS)
         LOONGGPU_SUBMIT_RETURN(result);

      /* Final queue_signal joins the current serial, including transfer-only
       * and empty command buffers. Never publish a pre-transfer serial. */
   }

   result = loonggpu_queue_signal(queue, inputs, wait_count, signals, submit->signal_count);
   if (getenv("LOONGGPU_DEBUG"))
      fprintf(stderr, "submit: done result=%d serial=%llu\n", result,
              (unsigned long long)queue->serial_point);
   LOONGGPU_SUBMIT_RETURN(result);
#undef LOONGGPU_SUBMIT_RETURN
}


VKAPI_ATTR uint64_t VKAPI_CALL
loonggpu_GetBufferOpaqueCaptureAddress(VkDevice _device,
                                       const VkBufferDeviceAddressInfo *pInfo)
{
   (void)_device;
   VK_FROM_HANDLE(loonggpu_buffer, buffer, pInfo->buffer);
   return buffer->capture_address;
}

VKAPI_ATTR uint64_t VKAPI_CALL
loonggpu_GetDeviceMemoryOpaqueCaptureAddress(VkDevice _device,
   const VkDeviceMemoryOpaqueCaptureAddressInfo *pInfo)
{
   /* Each buffer owns its VA reservation independently of its backing BO. */
   (void)_device;
   (void)pInfo;
   return 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_QueueSubmit(VkQueue queue, uint32_t count, const VkSubmitInfo *submits, VkFence fence)
{
   return vk_common_QueueSubmit(queue, count, submits, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_QueueWaitIdle(VkQueue queue)
{
   VK_FROM_HANDLE(loonggpu_queue, q, queue);
   struct loonggpu_device *device = loonggpu_device_from_vk_queue(&q->vk);
   VkResult result = vk_device_check_status(&device->vk);
   if (result == VK_SUCCESS && q->vk.submit.mode == VK_QUEUE_SUBMIT_MODE_THREADED)
      result = vk_queue_drain(&q->vk);
   if (result != VK_SUCCESS || !q->last_submit)
      return result;

   /* The worker has completed any synchronous binds without signals. The
    * last GPU join retains the result even after the timeline advances. */
   int status;
   int ret;
   do {
      ret = loonggpu_job_wait(q->last_submit, 100000000, &status);
      result = vk_device_check_status(&device->vk);
      if (result != VK_SUCCESS)
         return result;
   } while (ret == -ETIME);
   return loonggpu_vk_memory_result(device->core, ret ? ret : status,
                                    VK_ERROR_OUT_OF_HOST_MEMORY);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_DeviceWaitIdle(VkDevice device)
{
   return vk_common_DeviceWaitIdle(device);
}
