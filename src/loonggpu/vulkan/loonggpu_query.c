/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Occlusion, timestamp and pipeline statistics query pools.
 *
 * The GPIPE understands a begin/end packet pair that counts covered samples
 * into a 64-bit address (prototype opcodes: begin (selector << 8) | 0x0d, end
 * (selector << 8) | 0x0c, selector 0x400000 = covered samples).  The pool owns
 * one native and one fragment-shader counter per query. The packet that ends a query
 * is submitted by the command-stream executor, which publishes the query with
 * the serial of that submission.  Results read the slot after that serial has
 * retired, so an unavailable query reports VK_NOT_READY instead of a stale or
 * guessed count.
 *
 * Timestamp queries sample the device counter after the submit worker drains
 * preceding queue work. The worker publishes an already available value.
 */
#include <errno.h>
#include <string.h>

#include "loonggpu_entrypoints.h"
#include "loonggpu_private.h"

#include "util/os_time.h"
#include "util/timespec.h"
#include "vk_alloc.h"

#define LOONGGPU_QUERY_SELECTOR_SAMPLES UINT32_C(0x400000)

bool loonggpu_query_pool_range_valid(const struct loonggpu_query_pool *pool,
                                     uint32_t first, uint32_t count)
{
   return pool && first <= pool->query_count &&
          count <= pool->query_count - first;
}

static void
loonggpu_write_query_result(uint8_t *dst, VkQueryResultFlags flags, bool available,
                            const struct loonggpu_query_values *values, uint32_t count)
{
   const bool result64 = flags & VK_QUERY_RESULT_64_BIT;
   const uint32_t width = result64 ? sizeof(uint64_t) : sizeof(uint32_t);
   const uint32_t words = count + !!(flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
   const uint32_t first = available || (flags & VK_QUERY_RESULT_PARTIAL_BIT) ? 0 : count;
   for (uint32_t i = first; i < words; i++) {
      const uint64_t value = i == count ? available : values->data[i];
      if (result64) {
         memcpy(dst + i * width, &value, width);
      } else {
         const uint32_t low = (uint32_t)value;
         memcpy(dst + i * width, &low, width);
      }
   }
}

static uint64_t
loonggpu_query_element_size(const struct loonggpu_query_pool *pool, VkQueryResultFlags flags)
{
   const unsigned words = pool->result_count + !!(flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
   return words * ((flags & VK_QUERY_RESULT_64_BIT) ? sizeof(uint64_t) : sizeof(uint32_t));
}

static bool loonggpu_query_result_span(const struct loonggpu_query_pool *pool,
                                       uint32_t count, uint64_t stride,
                                       VkQueryResultFlags flags,
                                       uint64_t *span)
{
   if (!span || !count) {
      if (span)
         *span = 0;
      return true;
   }
   const uint64_t element = loonggpu_query_element_size(pool, flags);
   if (!element || (element & 3))
      return false;
   if (count == 1 || !stride)
      stride = element;
   if ((stride & 3) || stride < element)
      return false;
   uint64_t tail, total;
   return !__builtin_mul_overflow((uint64_t)(count - 1), stride, &tail) &&
          !__builtin_add_overflow(tail, element, &total) && (*span = total, true);
}

void loonggpu_query_pool_reset_range(struct loonggpu_query_pool *pool,
                                     uint32_t first, uint32_t count)
{
   if (!loonggpu_query_pool_range_valid(pool, first, count))
      return;
   pthread_mutex_lock(&pool->lock);
   for (uint32_t i = 0; i < count; i++) {
      struct loonggpu_query_state *query = &pool->queries[first + i];
      *query = (struct loonggpu_query_state){.pending_ends = query->pending_ends};
      if (pool->slots) {
         pool->slots[first + i] = 0;
         pool->shader_samples[first + i] = 0;
      }
   }
   pthread_mutex_unlock(&pool->lock);
}

void
loonggpu_query_submit_enqueued(struct vk_queue *queue,
                              const struct vk_queue_submit *submit)
{
   (void)queue;
   for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
      const struct loonggpu_cmd_buffer *cmd =
         container_of(submit->command_buffers[i], struct loonggpu_cmd_buffer, vk);
      if (!cmd->has_query_ends)
         continue;
      for (const struct loonggpu_recorded_command *node = cmd->commands; node; node = node->next) {
         if (node->kind != LOONGGPU_RECORDED_END_QUERY &&
             node->kind != LOONGGPU_RECORDED_WRITE_TIMESTAMP)
            continue;
         struct loonggpu_query_pool *pool = node->query.pool;
         pthread_mutex_lock(&pool->lock);
         for (uint32_t q = 0; q < node->query.count; q++)
            pool->queries[node->query.first + q].pending_ends++;
         pthread_mutex_unlock(&pool->lock);
      }
   }
}

void loonggpu_query_pool_publish(struct loonggpu_query_pool *pool,
                                 uint32_t index, uint32_t count, uint64_t previous_samples,
                                 uint32_t serial_handle, uint64_t serial_point)
{
   assert(loonggpu_query_pool_range_valid(pool, index, count));
   pthread_mutex_lock(&pool->lock);
   /* The first index holds the sum across views. The others become available
    * at the same fence and contribute zero. */
   for (uint32_t q = 0; q < count; q++) {
      struct loonggpu_query_state *query = &pool->queries[index + q];
      assert(query->pending_ends > 0);
      query->pending_ends--;
      query->read_samples = q == 0;
      query->values.data[0] = q == 0 ? previous_samples : 0;
      query->serial_handle = serial_handle;
      query->serial_point = serial_point;
   }
   pthread_cond_broadcast(&pool->cond);
   pthread_mutex_unlock(&pool->lock);
}

void
loonggpu_query_pool_publish_values(struct loonggpu_query_pool *pool,
                                   uint32_t index, uint32_t count,
                                   const struct loonggpu_query_values *values)
{
   pthread_mutex_lock(&pool->lock);
   for (uint32_t q = 0; q < count; q++) {
      struct loonggpu_query_state *query = &pool->queries[index + q];
      assert(query->pending_ends > 0);
      query->pending_ends--;
      query->values = q == 0 ? *values : (struct loonggpu_query_values){0};
      query->available = true;
   }
   pthread_cond_broadcast(&pool->cond);
   pthread_mutex_unlock(&pool->lock);
}

static bool
loonggpu_query_pool_result(struct loonggpu_query_pool *pool, uint32_t index,
                           bool wait, bool wait_for_submit, struct loonggpu_query_values *values)
{
   struct vk_device *device = pool->base.device;
   pthread_mutex_lock(&pool->lock);
   struct loonggpu_query_state *query = &pool->queries[index];
   while (!query->available && !vk_device_is_lost_no_report(device)) {
      if (query->serial_handle) {
         uint32_t handle = query->serial_handle;
         uint64_t point = query->serial_point;
         const uint64_t deadline = wait ? os_time_get_absolute_timeout(100000000) : 0;
         pthread_mutex_unlock(&pool->lock);
         const int ret = drmSyncobjTimelineWait(pool->fd, &handle, &point, 1,
                                               deadline, 0, NULL);
         pthread_mutex_lock(&pool->lock);
         /* Another reader can publish this slot while the fence wait runs. */
         if (query->available || handle != query->serial_handle || point != query->serial_point)
            continue;
         if (ret == 0) {
            if (query->read_samples) {
               query->values.data[0] += __atomic_load_n(&pool->slots[index], __ATOMIC_ACQUIRE);
               query->values.data[0] += __atomic_load_n(&pool->shader_samples[index], __ATOMIC_ACQUIRE);
            }
            query->available = true;
         } else if (!wait || (ret != -ETIME && ret != -EINTR)) {
            break;
         }
         continue;
      }
      /* Only host readers can wait for an END_QUERY that the worker has
       * yet to submit. A copy on that worker cannot wait for its own queue. */
      if (!wait || !wait_for_submit || !query->pending_ends)
         break;

      struct timespec until;
      timespec_get(&until, TIME_UTC);
      timespec_add_msec(&until, &until, 100);
      int ret = pthread_cond_timedwait(&pool->cond, &pool->lock, &until);
      if (ret && ret != ETIMEDOUT)
         break;
   }
   const bool available = query->available;
   *values = query->values;
   pthread_mutex_unlock(&pool->lock);
   return available;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateQueryPool(VkDevice _device, const VkQueryPoolCreateInfo *info,
                         const VkAllocationCallbacks *alloc,
                         VkQueryPool *pQueryPool)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   struct loonggpu_query_pool *pool;

   if (!info || !pQueryPool)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   const struct loonggpu_drm_info *drm = loonggpu_winsys_info(device->core->ws);
   const bool timestamps = drm->features & DRM_LOONGGPU_FEATURE_GPU_TIMESTAMP;
   const bool statistics = info->queryType == VK_QUERY_TYPE_PIPELINE_STATISTICS &&
      device->vk.enabled_features.pipelineStatisticsQuery &&
      info->pipelineStatistics && !(info->pipelineStatistics & ~LOONGGPU_SUPPORTED_STATISTICS);
   const bool xfb = info->queryType == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT &&
      device->vk.enabled_extensions.EXT_transform_feedback;
   const bool generated = info->queryType == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT &&
      device->vk.enabled_features.primitivesGeneratedQuery;
   if (!info->queryCount || info->flags ||
       (info->queryType != VK_QUERY_TYPE_OCCLUSION &&
        !(info->queryType == VK_QUERY_TYPE_TIMESTAMP && timestamps) && !statistics && !xfb && !generated))
      return vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT,
                       "query pool type or flags are unsupported");
   pool = vk_zalloc2(&device->vk.alloc, alloc, sizeof(*pool), 8,
                     VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!pool)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   vk_object_base_init(&device->vk, &pool->base, VK_OBJECT_TYPE_QUERY_POOL);
   pool->query_type = info->queryType;
   pool->statistics = statistics ? info->pipelineStatistics : 0;
   pool->result_count = statistics ? util_bitcount(pool->statistics) : (xfb ? 2 : 1);
   assert(pool->result_count <= ARRAY_SIZE(pool->queries[0].values.data));
   pool->query_count = info->queryCount;
   pool->fd = loonggpu_winsys_fd(device->core->ws);
   pool->queries = calloc(info->queryCount, sizeof(*pool->queries));
   if (!pool->queries) {
      vk_object_base_finish(&pool->base);
      vk_free2(&device->vk.alloc, alloc, pool);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   if (pthread_mutex_init(&pool->lock, NULL) != 0) {
      free(pool->queries);
      vk_object_base_finish(&pool->base);
      vk_free2(&device->vk.alloc, alloc, pool);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   if (pthread_cond_init(&pool->cond, NULL) != 0) {
      pthread_mutex_destroy(&pool->lock);
      free(pool->queries);
      vk_object_base_finish(&pool->base);
      vk_free2(&device->vk.alloc, alloc, pool);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   *pQueryPool = loonggpu_query_pool_to_handle(pool);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyQueryPool(VkDevice _device, VkQueryPool _pool,
                          const VkAllocationCallbacks *alloc)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_query_pool, pool, _pool);
   if (!pool)
      return;
   loonggpu_vk_bo_destroy(device->core, pool->bo);
   pthread_cond_destroy(&pool->cond);
   pthread_mutex_destroy(&pool->lock);
   free(pool->queries);
   vk_object_base_finish(&pool->base);
   vk_free2(&device->vk.alloc, alloc, pool);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_ResetQueryPool(VkDevice _device, VkQueryPool _pool, uint32_t firstQuery,
                        uint32_t queryCount)
{
   VK_FROM_HANDLE(loonggpu_query_pool, pool, _pool);
   (void)_device;
   loonggpu_query_pool_reset_range(pool, firstQuery, queryCount);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetQueryPoolResults(VkDevice _device, VkQueryPool _pool,
                             uint32_t firstQuery, uint32_t queryCount,
                             size_t dataSize, void *pData, VkDeviceSize stride,
                             VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_query_pool, pool, _pool);
   uint64_t span;
   VkResult status = VK_SUCCESS;

   if (!loonggpu_query_pool_range_valid(pool, firstQuery, queryCount) ||
       !loonggpu_query_result_span(pool, queryCount, stride, flags, &span) ||
       span > dataSize || (queryCount && !pData))
      return vk_error(device, VK_ERROR_UNKNOWN);
   if (!queryCount)
      return VK_SUCCESS;
   if (!stride)
      stride = loonggpu_query_element_size(pool, flags);

   const bool wait = flags & VK_QUERY_RESULT_WAIT_BIT;
   for (uint32_t i = 0; i < queryCount; i++) {
      struct loonggpu_query_values values;
      const bool available = loonggpu_query_pool_result(pool, firstQuery + i,
                                                        wait, true, &values);
      VkResult result = vk_device_check_status(&device->vk);
      if (result != VK_SUCCESS)
         return result;
      loonggpu_write_query_result((uint8_t *)pData + (uint64_t)i * stride,
                                  flags, available, &values, pool->result_count);
      if (!available && !(flags & VK_QUERY_RESULT_PARTIAL_BIT))
         status = VK_NOT_READY;
   }
   return status;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdResetQueryPool(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                           uint32_t firstQuery, uint32_t queryCount)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loonggpu_query_pool, pool, queryPool);
   struct loonggpu_recorded_command *node;

   if (!loonggpu_query_pool_range_valid(pool, firstQuery, queryCount)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (!queryCount)
      return;
   node = loonggpu_cmd_append_query(cmd, LOONGGPU_RECORDED_RESET_QUERY);
   if (!node)
      return;
   node->query.pool = pool;
   node->query.first = firstQuery;
   node->query.count = queryCount;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdCopyQueryPoolResults(VkCommandBuffer commandBuffer,
                                 VkQueryPool queryPool, uint32_t firstQuery,
                                 uint32_t queryCount, VkBuffer dstBuffer,
                                 VkDeviceSize dstOffset, VkDeviceSize stride,
                                 VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loonggpu_query_pool, pool, queryPool);
   struct loonggpu_buffer *dst = loonggpu_buffer_from_handle(dstBuffer);
   struct loonggpu_recorded_command *node;
   uint64_t span;

   if (!dst || !loonggpu_query_pool_range_valid(pool, firstQuery, queryCount) ||
       !loonggpu_query_result_span(pool, queryCount, stride, flags, &span) ||
       dstOffset > dst->size || span > dst->size - dstOffset) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (!queryCount)
      return;
   node = loonggpu_cmd_append_query(cmd, LOONGGPU_RECORDED_COPY_QUERY_RESULTS);
   if (!node)
      return;
   node->query.pool = pool;
   node->query.first = firstQuery;
   node->query.count = queryCount;
   node->query.dst = dst;
   node->query.dst_offset = dstOffset;
   node->query.stride = stride;
   node->query.flags = flags;
}

/* Only occlusion packets need a GPU address. Create the backing once, when
 * the first begin is recorded, even if multiple threads record for the pool. */
static VkResult
loonggpu_query_pool_ensure_slots(struct loonggpu_query_pool *pool)
{
   struct loonggpu_device *device =
      container_of(pool->base.device, struct loonggpu_device, vk);
   VkResult result = VK_SUCCESS;

   pthread_mutex_lock(&pool->lock);
   if (!pool->bo) {
      uint64_t page = loonggpu_winsys_info(device->core->ws)->gpu_page_size;
      uint64_t bytes = (uint64_t)pool->query_count * 2 * sizeof(*pool->slots);
      result = loonggpu_vk_bo_create(device->core, align64(bytes, page ? page : 4096),
                                     0, &pool->bo);
      if (result == VK_SUCCESS) {
         pool->slots = pool->bo->map;
         pool->shader_samples = pool->slots + pool->query_count;
         memset(pool->slots, 0, bytes);
      }
   }
   pthread_mutex_unlock(&pool->lock);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdBeginQuery(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                       uint32_t query, VkQueryControlFlags flags)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loonggpu_query_pool, pool, queryPool);
   struct loonggpu_recorded_command *node;
   const uint32_t count = MAX2(util_bitcount(cmd->render_view_mask), 1);

   if (!loonggpu_query_pool_range_valid(pool, query, count) ||
       (pool->query_type != VK_QUERY_TYPE_OCCLUSION &&
        pool->query_type != VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT &&
        pool->query_type != VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT &&
        pool->query_type != VK_QUERY_TYPE_PIPELINE_STATISTICS) ||
       (flags & ~VK_QUERY_CONTROL_PRECISE_BIT)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (pool->query_type == VK_QUERY_TYPE_OCCLUSION) {
      VkResult result = loonggpu_query_pool_ensure_slots(pool);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }
   }
   node = loonggpu_cmd_append_query(cmd, LOONGGPU_RECORDED_BEGIN_QUERY);
   if (!node)
      return;
   node->query.pool = pool;
   node->query.first = query;
   node->query.count = count;
   if (pool->query_type == VK_QUERY_TYPE_OCCLUSION)
      cmd->occlusion_query_active = true;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdEndQuery(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                     uint32_t query)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loonggpu_query_pool, pool, queryPool);
   struct loonggpu_recorded_command *node;
   const uint32_t count = MAX2(util_bitcount(cmd->render_view_mask), 1);

   if (!loonggpu_query_pool_range_valid(pool, query, count) ||
       (pool->query_type != VK_QUERY_TYPE_OCCLUSION &&
        pool->query_type != VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT &&
        pool->query_type != VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT &&
        pool->query_type != VK_QUERY_TYPE_PIPELINE_STATISTICS)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   node = loonggpu_cmd_append_query(cmd, LOONGGPU_RECORDED_END_QUERY);
   if (!node)
      return;
   cmd->has_query_ends = true;
   if (pool->query_type == VK_QUERY_TYPE_OCCLUSION)
      cmd->occlusion_query_active = false;
   node->query.pool = pool;
   node->query.first = query;
   node->query.count = count;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdBeginQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                                 uint32_t query, VkQueryControlFlags flags, uint32_t index)
{
   /* LG200 captures geometry stream zero. */
   if (index == 0)
      loonggpu_CmdBeginQuery(commandBuffer, queryPool, query, flags);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdEndQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                               uint32_t query, uint32_t index)
{
   if (index == 0)
      loonggpu_CmdEndQuery(commandBuffer, queryPool, query);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdWriteTimestamp2(VkCommandBuffer commandBuffer,
                            VkPipelineStageFlags2 stage,
                            VkQueryPool queryPool, uint32_t query)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loonggpu_query_pool, pool, queryPool);
   if (!cmd)
      return;
   const uint32_t count = MAX2(util_bitcount(cmd->render_view_mask), 1);
   if (!loonggpu_query_pool_range_valid(pool, query, count) ||
       pool->query_type != VK_QUERY_TYPE_TIMESTAMP) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   /* Vulkan permits a timestamp at a logically later pipeline stage. */
   (void)stage;
   struct loonggpu_recorded_command *node =
      loonggpu_cmd_append_query(cmd, LOONGGPU_RECORDED_WRITE_TIMESTAMP);
   if (!node)
      return;
   cmd->has_query_ends = true;
   node->query.pool = pool;
   node->query.first = query;
   node->query.count = count;
}

uint32_t loonggpu_query_pool_selector(void)
{
   return LOONGGPU_QUERY_SELECTOR_SAMPLES;
}

VkResult
loonggpu_query_pool_copy_results(struct loonggpu_query_pool *pool,
                                 uint32_t first, uint32_t count,
                                 struct loonggpu_buffer *dst, uint64_t dst_offset,
                                 uint64_t stride, VkQueryResultFlags flags)
{
   struct loonggpu_device *device = container_of(pool->base.device, struct loonggpu_device, vk);
   uint64_t span;
   if (!loonggpu_query_result_span(pool, count, stride, flags, &span))
      return vk_error(device, VK_ERROR_UNKNOWN);

   /* Preserve the other bytes in the allocation if the exporter synchronizes
    * its entire mapping, including stride padding and unavailable results. */
   uint8_t *map;
   struct loonggpu_cpu_lease *lease;
   VkResult result = loonggpu_buffer_cpu_begin(device, dst, dst_offset, span,
      LOONGGPU_CPU_ACCESS_READ | LOONGGPU_CPU_ACCESS_WRITE, &map, &lease);
   if (result != VK_SUCCESS)
      return result;

   if (!stride)
      stride = loonggpu_query_element_size(pool, flags);
   for (uint32_t i = 0; i < count; i++) {
      struct loonggpu_query_values values;
      bool available = loonggpu_query_pool_result(pool, first + i,
         flags & VK_QUERY_RESULT_WAIT_BIT, false, &values);
      result = vk_device_check_status(&device->vk);
      if (result != VK_SUCCESS)
         break;
      loonggpu_write_query_result(map + i * stride, flags, available, &values, pool->result_count);
   }
   int ret = loonggpu_winsys_bo_cpu_access_end(lease);
   if (ret)
      return vk_device_set_lost(&device->vk, "query copy cache END failed: %d", ret);
   return result;
}
