/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loongvk_private.h"

#include "loong_cmd.h"
#include "loongvk_entrypoints.h"

#include "util/u_math.h"
#include "util/os_time.h"
#include "vk_log.h"
#include "vk_util.h"

#include <errno.h>

#define LOONGVK_QUERY_STAT_COUNT 11
#define LOONGVK_QUERY_STAT_MASK \
   (VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT | \
    VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT | \
    VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT | \
    VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT | \
    VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT | \
    VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT | \
    VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT | \
    VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT | \
    VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_CONTROL_SHADER_PATCHES_BIT | \
    VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT | \
    VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT)

#define LOONGVK_QUERY_RESULT_FLAGS                                            \
   (VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT |                       \
    VK_QUERY_RESULT_WITH_AVAILABILITY_BIT | VK_QUERY_RESULT_PARTIAL_BIT)

static bool
loongvk_query_result_span_for_elements(uint32_t query_count, uint64_t stride,
                                       VkQueryResultFlags flags,
                                       uint32_t element_count, uint64_t *span)
{
   if (!span || (flags & ~LOONGVK_QUERY_RESULT_FLAGS))
      return false;
   if (!query_count) {
      *span = 0;
      return true;
   }

   const uint64_t element_size =
      flags & VK_QUERY_RESULT_64_BIT ? sizeof(uint64_t) : sizeof(uint32_t);
   uint64_t result_size;
   if (__builtin_mul_overflow(element_size, (uint64_t)element_count,
                              &result_size))
      return false;
   if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) {
      if (__builtin_add_overflow(result_size, element_size, &result_size))
         return false;
   }
   /* A stride of zero means tight packing; treat it as result_size. */
   if (!stride)
      stride = result_size;
   if ((stride & 3) || stride < result_size)
      return false;

   uint64_t tail;
   return !__builtin_mul_overflow((uint64_t)(query_count - 1), stride, &tail) &&
          !__builtin_add_overflow(tail, result_size, span);
}

bool
loongvk_query_result_span(uint32_t query_count, uint64_t stride,
                          VkQueryResultFlags flags, uint64_t *span)
{
   return loongvk_query_result_span_for_elements(query_count, stride, flags,
                                                 1, span);
}

bool
loongvk_query_result_span_for_pool(const struct loongvk_query_pool *pool,
                                   uint32_t query_count, uint64_t stride,
                                   VkQueryResultFlags flags, uint64_t *span)
{
   if (!pool)
      return false;
   const uint32_t elements =
      pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS
         ? __builtin_popcount(pool->vk.pipeline_statistics) : 1;
   return elements &&
          loongvk_query_result_span_for_elements(query_count, stride, flags,
                                                 elements, span);
}

void
loongvk_write_query_result(void *dst, VkQueryResultFlags flags,
                           bool available, uint64_t value)
{
   const bool write_result =
      available || (flags & VK_QUERY_RESULT_PARTIAL_BIT);
   if (flags & VK_QUERY_RESULT_64_BIT) {
      if (write_result)
         memcpy(dst, &value, sizeof(value));
      if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) {
         const uint64_t availability = available;
         memcpy((uint8_t *)dst + sizeof(value), &availability,
                sizeof(availability));
      }
   } else {
      if (write_result) {
         const uint32_t result = value;
         memcpy(dst, &result, sizeof(result));
      }
      if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) {
         const uint32_t availability = available;
         memcpy((uint8_t *)dst + sizeof(uint32_t), &availability,
                sizeof(availability));
      }
   }
}

void
loongvk_write_query_results(void *dst, VkQueryResultFlags flags,
                            bool available,
                            VkQueryPipelineStatisticFlags statistics,
                            const uint64_t values[LOONGVK_QUERY_STAT_COUNT])
{
   const bool write_result =
      available || (flags & VK_QUERY_RESULT_PARTIAL_BIT);
   const bool result64 = flags & VK_QUERY_RESULT_64_BIT;
   uint8_t *out = dst;

   for (uint32_t bit = 0; bit < LOONGVK_QUERY_STAT_COUNT; bit++) {
      if (!(statistics & (1u << bit)))
         continue;
      if (write_result) {
         if (result64) {
            const uint64_t value = values[bit];
            memcpy(out, &value, sizeof(value));
         } else {
            const uint32_t value = values[bit];
            memcpy(out, &value, sizeof(value));
         }
      }
      out += result64 ? sizeof(uint64_t) : sizeof(uint32_t);
   }

   if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) {
      if (result64) {
         const uint64_t value = available;
         memcpy(out, &value, sizeof(value));
      } else {
         const uint32_t value = available;
         memcpy(out, &value, sizeof(value));
      }
   }
}

static void
loongvk_query_add_counter(uint64_t *value, uint64_t amount)
{
   if (UINT64_MAX - *value < amount)
      *value = UINT64_MAX;
   else
      *value += amount;
}

void
loongvk_query_add_draw_stats(struct loongvk_query_execution *query,
                             const struct loongvk_draw_command *draw)
{
   if (!query || !draw || !query->pool ||
       query->pool->vk.query_type != VK_QUERY_TYPE_PIPELINE_STATISTICS)
      return;

   const enum mesa_prim primitive = vk_topology_to_mesa(
      (VkPrimitiveTopology)draw->input_assembly.primitive_topology);
   const uint64_t vertices = draw->count;
   const uint64_t primitives = u_decomposed_prims_for_vertices(
      primitive, draw->count);
   const VkQueryPipelineStatisticFlags statistics =
      query->pool->vk.pipeline_statistics;

   if (statistics & VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT)
      loongvk_query_add_counter(&query->values[0], vertices);
   if (statistics & VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT)
      loongvk_query_add_counter(&query->values[1], primitives);
   if (statistics & VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT)
      loongvk_query_add_counter(&query->values[2], vertices);
   /* A geometry shader runs once per input primitive, so its invocation count
    * is exact on the CPU.  Its emitted-primitive count and the two clipping
    * counters are backed by the LG200 generated-primitive counter
    * (LOONGVK_QUERY_HW_PRIMITIVES), which follows the geometry stage; those
    * slots must not be counted here when the range runs that counter.  A range
    * that never does (a pool that asks only for CPU-backed statistics) keeps
    * the input-primitive fallback below. */
   const bool software_clipping =
      query->hw_kind != LOONGVK_QUERY_HW_PRIMITIVES;
   if (statistics & VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT)
      loongvk_query_add_counter(&query->values[3],
                                draw->gs ? primitives : 0);
   if (software_clipping &&
       (statistics & VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT))
      loongvk_query_add_counter(&query->values[5], primitives);
   if (software_clipping &&
       (statistics & VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT))
      loongvk_query_add_counter(&query->values[6], primitives);
}

void
loongvk_query_add_dispatch_stats(struct loongvk_query_execution *query,
                                 const struct loongvk_dispatch_command *dispatch)
{
   if (!query || !dispatch || !query->pool ||
       query->pool->vk.query_type != VK_QUERY_TYPE_PIPELINE_STATISTICS)
      return;

   const VkQueryPipelineStatisticFlags statistics =
      query->pool->vk.pipeline_statistics;
   if (!(statistics &
         VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT))
      return;

   /* The count is exact for a compute dispatch: every workgroup the launch
    * geometry names runs every invocation of the pipeline's local size. */
   const struct loongvk_shader *shader = dispatch->borrow_shader;
   if (!shader)
      return;

   const uint64_t invocations =
      (uint64_t)dispatch->group_count_x * dispatch->group_count_y *
      dispatch->group_count_z * shader->cs_local_size[0] *
      shader->cs_local_size[1] * shader->cs_local_size[2];
   /* Index 10 is VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT:
    * the values array is indexed by statistic bit. */
   loongvk_query_add_counter(&query->values[10], invocations);
}

/* Occlusion queries use the begin/end opcodes 0x4000000d / 0x4000000c and
 * write the result to a 64-bit address.  The control bit that selects precise
 * sample counting is not decoded, so the conservative packet form is always
 * emitted. */
bool
loongvk_embed_query(uint32_t *ib, size_t capacity, size_t *ib_dwords,
                    bool begin, bool end, uint64_t address,
                    uint32_t selector)
{
   const size_t prefix = begin ? 1 : 0;
   /* Two end forms exist.  The replacement form overwrites the state block's
    * provisional End Command and closes with a fresh bare 0xf05; the append
    * form keeps that word and appends [00][00][query end][va][va]
    * (LOONGVK_OCCLUSION_END_APPEND). */
   const bool append_end = end && getenv("LOONGVK_OCCLUSION_END_APPEND");
   const size_t suffix = end ? (append_end ? 5 : 4) : 0;
   if (!begin && !end)
      return true;
   if (!ib || !ib_dwords || *ib_dwords != LOONG_FULL_STATE_IB_DWORDS ||
       capacity < *ib_dwords + prefix + suffix ||
       ib[LOONG_FULL_STATE_USED_DWORDS - 2] != UINT32_C(0x3) ||
       ib[LOONG_FULL_STATE_USED_DWORDS - 1] != UINT32_C(0xf05))
      return false;

   if (begin) {
      memmove(ib + 1, ib, *ib_dwords * sizeof(*ib));
      /* The selector occupies bits 8..31 and the opcode the low byte:
       * 0x400000 << 8 | 0x0d is the occlusion begin. */
      ib[0] = (selector << 8) | UINT32_C(0x0d);
      (*ib_dwords)++;
   }

   if (end) {
      /* A query end is always the four-dword tuple
       * [QueryEnd][va_lo][va_hi][0xf05]: the standalone empty packet is
       * exactly that (with the begin in front), and a draw-wrapped end
       * replaces the state block's provisional End Command and closes the
       * stream with a fresh bare one.  A query command carries no state
       * header, so a stray 0x3 before the end command misaligns the command
       * parser and faults the following draws on unmapped VAs. */
      if (append_end) {
         const size_t tail = prefix + LOONG_FULL_STATE_USED_DWORDS;
         memmove(ib + tail + 5, ib + tail, (*ib_dwords - tail) * sizeof(*ib));
         ib[tail] = 0;
         ib[tail + 1] = 0;
         ib[tail + 2] = (selector << 8) | UINT32_C(0x0c);
         ib[tail + 3] = (uint32_t)address;
         ib[tail + 4] = (uint32_t)(address >> 32);
         *ib_dwords += 5;
      } else {
         const size_t tail = prefix + LOONG_FULL_STATE_USED_DWORDS - 1;
         memmove(ib + tail + 4, ib + tail + 1,
                 (*ib_dwords - (tail + 1)) * sizeof(*ib));
         ib[tail] = (selector << 8) | UINT32_C(0x0c);
         ib[tail + 1] = (uint32_t)address;
         ib[tail + 2] = (uint32_t)(address >> 32);
         ib[tail + 3] = UINT32_C(0x00000f05);
         *ib_dwords += 3;
      }
   }

   return true;
}

uint32_t
loongvk_pack_empty_query(uint64_t address, uint32_t selector,
                         uint32_t packet[5])
{
   packet[0] = (selector << 8) | UINT32_C(0x0d);
   packet[1] = (selector << 8) | UINT32_C(0x0c);
   packet[2] = (uint32_t)address;
   packet[3] = (uint32_t)(address >> 32);
   /* A standalone query submission must end with one bare End Command
    * (0xf05) or the command parser never retires the packets and the fence
    * never signals.  The standalone form is [begin][end][va_lo][va_hi][0xf05]
    * in a single IB.  The 0x3 in the draw-embedded form belongs to the
    * 528-dword state block, not to the query command, so a standalone packet
    * carries no state header. */
   packet[4] = UINT32_C(0x00000f05);
   return 5;
}

static bool
loongvk_query_range_valid(const struct loongvk_query_pool *pool,
                          uint32_t first, uint32_t count)
{
   return pool && first <= pool->vk.query_count &&
          count <= pool->vk.query_count - first;
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_CreateQueryPool(VkDevice device_handle,
                        const VkQueryPoolCreateInfo *pCreateInfo,
                        const VkAllocationCallbacks *pAllocator,
                        VkQueryPool *pQueryPool)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   if (pCreateInfo->flags || !pCreateInfo->queryCount ||
       (pCreateInfo->queryType != VK_QUERY_TYPE_OCCLUSION &&
        pCreateInfo->queryType != VK_QUERY_TYPE_PIPELINE_STATISTICS &&
        pCreateInfo->queryType != VK_QUERY_TYPE_TIMESTAMP) ||
       (pCreateInfo->queryType == VK_QUERY_TYPE_PIPELINE_STATISTICS &&
        (!pCreateInfo->pipelineStatistics ||
         (pCreateInfo->pipelineStatistics & ~LOONGVK_QUERY_STAT_MASK))))
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
   if (pCreateInfo->queryCount >
       (SIZE_MAX - sizeof(struct loongvk_query_pool)) /
          sizeof(struct loongvk_query_state))
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   const size_t object_size = sizeof(struct loongvk_query_pool) +
      pCreateInfo->queryCount * sizeof(struct loongvk_query_state);
   struct loongvk_query_pool *pool =
      vk_query_pool_create(&device->vk, pCreateInfo, pAllocator, object_size);
   if (!pool)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (mtx_init(&pool->mutex, mtx_plain) != thrd_success) {
      vk_query_pool_destroy(&device->vk, pAllocator, &pool->vk);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   if (cnd_init(&pool->condition) != thrd_success) {
      mtx_destroy(&pool->mutex);
      vk_query_pool_destroy(&device->vk, pAllocator, &pool->vk);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   struct loong_winsys *ws = device->ws;
   const uint64_t alignment = loongvk_resource_alignment(device);
   pool->bo_size = align64((uint64_t)pCreateInfo->queryCount * sizeof(uint64_t),
                           alignment);
   int ret = ws->bo_create(ws, pool->bo_size, alignment, LOONG_BO_DOMAIN_GTT,
                           LOONG_BO_CPU_ACCESS, &pool->bo);
   if (ret)
      goto fail_sync;
   ret = ws->va_alloc(ws, pool->bo_size, alignment, &pool->va, &pool->address);
   if (ret)
      goto fail_bo;
   ret = ws->bo_va_map(pool->bo, 0, pool->bo_size, pool->va,
                       LOONG_VA_READ | LOONG_VA_WRITE | LOONG_VA_EXECUTE);
   if (ret)
      goto fail_va;

   void *map = NULL;
   ret = ws->bo_map(pool->bo, &map);
   if (ret || !map) {
      ret = ret ? ret : -EIO;
      goto fail_map;
   }
   memset(map, 0, pool->bo_size);
   ret = ws->bo_unmap(pool->bo);
   if (ret)
      goto fail_map;

   *pQueryPool = loongvk_query_pool_to_handle(pool);
   return VK_SUCCESS;

fail_map:
   ws->bo_va_unmap(pool->bo, 0, pool->bo_size, pool->va);
fail_va:
   ws->va_free(pool->va);
fail_bo:
   ws->bo_destroy(pool->bo);
fail_sync:
   cnd_destroy(&pool->condition);
   mtx_destroy(&pool->mutex);
   vk_query_pool_destroy(&device->vk, pAllocator, &pool->vk);
   return vk_errorf(device,
                    ret == -ENOMEM ? VK_ERROR_OUT_OF_HOST_MEMORY
                                   : VK_ERROR_OUT_OF_DEVICE_MEMORY,
                    "query pool allocation failed: %s",
                    strerror(-ret));
}

VKAPI_ATTR void VKAPI_CALL
loongvk_DestroyQueryPool(VkDevice device_handle, VkQueryPool query_pool_handle,
                         const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_query_pool, pool, query_pool_handle);
   if (!pool)
      return;

   device->ws->bo_va_unmap(pool->bo, 0, pool->bo_size, pool->va);
   device->ws->va_free(pool->va);
   device->ws->bo_destroy(pool->bo);
   cnd_destroy(&pool->condition);
   mtx_destroy(&pool->mutex);
   vk_query_pool_destroy(&device->vk, pAllocator, &pool->vk);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_ResetQueryPool(VkDevice device_handle, VkQueryPool query_pool_handle,
                       uint32_t firstQuery, uint32_t queryCount)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_query_pool, pool, query_pool_handle);
   if (!loongvk_query_range_valid(pool, firstQuery, queryCount))
      return;

   /* Host query reset is synchronous and shares the same state lock as
    * GetQueryPoolResults and command-buffer query execution. */
   mtx_lock(&pool->mutex);
   for (uint32_t i = 0; i < queryCount; i++)
      pool->queries[firstQuery + i] = (struct loongvk_query_state){0};
   mtx_unlock(&pool->mutex);
   (void)device;
}

static VkResult
loongvk_copy_query_states(struct loongvk_device *device,
                          struct loongvk_query_pool *pool, uint32_t first,
                          uint32_t count, void *data, uint64_t stride,
                          VkQueryResultFlags flags)
{
   VkResult status = VK_SUCCESS;
   if (!stride) {
      uint64_t result_size;
      if (!loongvk_query_result_span_for_pool(pool, 1, 0, flags,
                                              &result_size))
         return vk_error(device, VK_ERROR_UNKNOWN);
      stride = result_size;
   }
   mtx_lock(&pool->mutex);
   for (uint32_t i = 0; i < count; i++) {
      struct loongvk_query_state *query = &pool->queries[first + i];
      while (!query->available && (flags & VK_QUERY_RESULT_WAIT_BIT)) {
         if (cnd_wait(&pool->condition, &pool->mutex) != thrd_success) {
            mtx_unlock(&pool->mutex);
            return vk_error(device, VK_ERROR_DEVICE_LOST);
         }
      }

      if (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
         loongvk_write_query_results(
            (uint8_t *)data + i * stride, flags, query->available,
            pool->vk.pipeline_statistics, query->values);
      } else {
         loongvk_write_query_result((uint8_t *)data + i * stride, flags,
                                    query->available, query->values[0]);
      }
      if (!query->available && !(flags & VK_QUERY_RESULT_PARTIAL_BIT))
         status = VK_NOT_READY;
   }
   mtx_unlock(&pool->mutex);
   return status;
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_GetQueryPoolResults(VkDevice device_handle,
                            VkQueryPool query_pool_handle,
                            uint32_t firstQuery, uint32_t queryCount,
                            size_t dataSize, void *pData, VkDeviceSize stride,
                            VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_query_pool, pool, query_pool_handle);
   uint64_t span;
   if (!loongvk_query_range_valid(pool, firstQuery, queryCount) ||
       !loongvk_query_result_span_for_pool(pool, queryCount, stride, flags,
                                           &span) ||
       span > dataSize || (queryCount && !pData))
      return vk_error(device, VK_ERROR_UNKNOWN);
   if (!queryCount)
      return VK_SUCCESS;

   return loongvk_copy_query_states(device, pool, firstQuery, queryCount,
                                    pData, stride, flags);
}

static bool
loongvk_record_query_range(struct loongvk_cmd_buffer *cmd,
                           struct loongvk_query_pool *pool, uint32_t first,
                           uint32_t count, enum loongvk_command_type type)
{
   if (!loongvk_query_range_valid(pool, first, count)) {
      (LOONGVK_UNSUPPORTED_MARK(), vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT));
      return false;
   }
   if (!count)
      return false;

   struct loongvk_command *command = loongvk_cmd_alloc(cmd, type);
   if (!command)
      return false;
   command->query.pool = pool;
   command->query.first = first;
   command->query.count = count;
   return true;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdResetQueryPool(VkCommandBuffer commandBuffer,
                          VkQueryPool queryPool, uint32_t firstQuery,
                          uint32_t queryCount)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_query_pool, pool, queryPool);
   if (cmd->state.render.active) {
      (LOONGVK_UNSUPPORTED_MARK(), vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT));
      return;
   }
   loongvk_record_query_range(cmd, pool, firstQuery, queryCount,
                              LOONGVK_COMMAND_RESET_QUERY_POOL);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdBeginQuery(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                      uint32_t query, VkQueryControlFlags flags)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_query_pool, pool, queryPool);
   const struct loongvk_device *device =
      container_of(cmd->vk.base.device, struct loongvk_device, vk);
   const VkQueryControlFlags allowed_flags =
      pool && pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION &&
      device->vk.enabled_features.occlusionQueryPrecise
         ? VK_QUERY_CONTROL_PRECISE_BIT
         : 0;
   /* Begin/end query may be recorded outside a render pass instance (a blit
    * runs between them); the submit side scopes draws into the query from the
    * command stream, so only the single-active-query bookkeeping is required
    * here. */
   if ((flags & ~allowed_flags) || cmd->state.active_occlusion_pool ||
       !loongvk_record_query_range(cmd, pool, query, 1,
                                   LOONGVK_COMMAND_BEGIN_QUERY)) {
      (LOONGVK_UNSUPPORTED_MARK(), vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT));
      return;
   }
   list_last_entry(&cmd->commands, struct loongvk_command, link)
      ->query.control_flags = flags;
   cmd->state.active_occlusion_pool = pool;
   cmd->state.active_occlusion_query = query;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdEndQuery(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                    uint32_t query)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_query_pool, pool, queryPool);
   if (cmd->state.active_occlusion_pool != pool ||
       cmd->state.active_occlusion_query != query ||
       !loongvk_record_query_range(cmd, pool, query, 1,
                                   LOONGVK_COMMAND_END_QUERY)) {
      (LOONGVK_UNSUPPORTED_MARK(), vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT));
      return;
   }
   cmd->state.active_occlusion_pool = NULL;
   cmd->state.active_occlusion_query = 0;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdWriteTimestamp(VkCommandBuffer commandBuffer,
                          VkPipelineStageFlags stage, VkQueryPool queryPool,
                          uint32_t query)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_query_pool, pool, queryPool);
   if (pool->vk.query_type != VK_QUERY_TYPE_TIMESTAMP) {
      (LOONGVK_UNSUPPORTED_MARK(), vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT));
      return;
   }
   /* The stage is an execution label only: the timestamp is taken from the
    * host clock when the command executes.  LG200 has no native timestamp
    * carrier, so the value is not GPU-timed. */
   loongvk_record_query_range(cmd, pool, query, 1,
                              LOONGVK_COMMAND_WRITE_TIMESTAMP);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdCopyQueryPoolResults(VkCommandBuffer commandBuffer,
                                VkQueryPool queryPool, uint32_t firstQuery,
                                uint32_t queryCount, VkBuffer dstBuffer,
                                VkDeviceSize dstOffset, VkDeviceSize stride,
                                VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_query_pool, pool, queryPool);
   VK_FROM_HANDLE(loongvk_buffer, dst, dstBuffer);
   uint64_t span;
   if (cmd->state.render.active || !dst || !dst->binding.bo ||
       !(dst->vk.usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT) || (dstOffset & 3) ||
       !loongvk_query_result_span_for_pool(pool, queryCount, stride, flags,
                                           &span) ||
       dstOffset > dst->vk.size || span > dst->vk.size - dstOffset ||
       !loongvk_record_query_range(cmd, pool, firstQuery, queryCount,
                                   LOONGVK_COMMAND_COPY_QUERY_RESULTS)) {
      if (queryCount)
         (LOONGVK_UNSUPPORTED_MARK(), vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT));
      return;
   }

   struct loongvk_command *command =
      list_last_entry(&cmd->commands, struct loongvk_command, link);
   command->query.dst = dst;
   command->query.dst_offset = dstOffset;
   command->query.stride = stride;
   command->query.result_flags = flags;
}

/* The address form of the copy above.  The strided range resolves through the
 * VA->buffer registry at record time and the rest of the contract (transfer
 * usage, alignment, span, the recorded query range) is re-checked by the
 * delegated buffer-form command. */
VKAPI_ATTR void VKAPI_CALL
loongvk_CmdCopyQueryPoolResultsToMemoryKHR(
   VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t firstQuery,
   uint32_t queryCount, const VkStridedDeviceAddressRangeKHR *pDstRange,
   VkAddressCommandFlagsKHR dstFlags, VkQueryResultFlags queryResultFlags)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   struct loongvk_device *device =
      container_of(cmd->vk.base.device, struct loongvk_device, vk);
   struct loongvk_buffer *dst = NULL;
   uint64_t offset = 0;

   if (!pDstRange ||
       !loongvk_buffer_from_device_address(device, pDstRange->address, &dst,
                                           &offset)) {
      if (queryCount)
         (LOONGVK_UNSUPPORTED_MARK(), vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT));
      return;
   }

   loongvk_CmdCopyQueryPoolResults(commandBuffer, queryPool, firstQuery,
                                   queryCount, loongvk_buffer_to_handle(dst),
                                   offset, pDstRange->stride,
                                   queryResultFlags);
}

static VkResult
loongvk_execute_query_reset(struct loongvk_query_pool *pool, uint32_t first,
                            uint32_t count)
{
   mtx_lock(&pool->mutex);
   for (uint32_t i = 0; i < count; i++)
      pool->queries[first + i] = (struct loongvk_query_state){0};
   mtx_unlock(&pool->mutex);
   return VK_SUCCESS;
}

static VkResult
loongvk_execute_query_begin(struct loongvk_device *device,
                            struct loongvk_query_pool *pool, uint32_t query,
                            uint64_t submission_count,
                            struct loongvk_query_execution *execution)
{
   if (!execution || execution->pool)
      return vk_error(device, VK_ERROR_UNKNOWN);

   mtx_lock(&pool->mutex);
   if (pool->queries[query].active) {
      mtx_unlock(&pool->mutex);
      return vk_error(device, VK_ERROR_UNKNOWN);
   }
   pool->queries[query] = (struct loongvk_query_state) {
      .active = true,
   };
   mtx_unlock(&pool->mutex);

   uint32_t hw_kind = LOONGVK_QUERY_HW_NONE;
   if (pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION)
      hw_kind = LOONGVK_QUERY_HW_SAMPLES;
   else if (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS &&
            (pool->vk.pipeline_statistics &
             VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT))
      hw_kind = LOONGVK_QUERY_HW_FS_INVOCATIONS;
   else if (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS &&
            (pool->vk.pipeline_statistics &
             (VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
              VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT)))
      hw_kind = LOONGVK_QUERY_HW_PRIMITIVES;

   *execution = (struct loongvk_query_execution) {
      .pool = pool,
      .query = query,
      .remaining_submissions = submission_count,
      .hardware_counter = hw_kind != LOONGVK_QUERY_HW_NONE,
      .hw_kind = hw_kind,
      .any_ds_attachment = false,
   };
   return VK_SUCCESS;
}

static VkResult
loongvk_execute_query_end(struct loongvk_device *device,
                          struct loongvk_query_pool *pool, uint32_t query,
                          struct loongvk_query_execution *execution)
{
   if (!execution || execution->pool != pool || execution->query != query ||
       execution->remaining_submissions)
      return vk_error(device, VK_ERROR_UNKNOWN);

   const uint64_t result_address = pool->address + query * sizeof(uint64_t);
   if (!execution->began && execution->hardware_counter) {
      uint32_t packet[5];
      const uint32_t selector =
         execution->hw_kind == LOONGVK_QUERY_HW_PRIMITIVES
            ? LOONGVK_QUERY_SELECTOR_PRIMITIVES
            : LOONGVK_QUERY_SELECTOR_SAMPLES;
      const uint32_t packet_size =
         loongvk_pack_empty_query(result_address, selector, packet);
      if (getenv("LOONGVK_DUMP_QUERY")) {
         fprintf(stderr,
                 "loongvk: empty query packet=%08x %08x %08x %08x %08x\n",
                 packet[0], packet[1], packet[2], packet[3], packet[4]);
      }
      struct loong_bo *bos[] = {pool->bo};
      VkResult result = loongvk_submit_gfx_words(
         device, packet, packet_size, bos, ARRAY_SIZE(bos));
      if (result != VK_SUCCESS)
         return result;
   }

   uint64_t value = 0;
   if (execution->hardware_counter) {
      void *map = NULL;
      int ret = device->ws->bo_map(pool->bo, &map);
      if (ret || !map)
         return vk_errorf(device, VK_ERROR_DEVICE_LOST,
                          "query result map failed: %s",
                          strerror(ret ? -ret : EIO));
      memcpy(&value, (uint8_t *)map + query * sizeof(value), sizeof(value));
      /* The raw value and the attachment state are logged together. */
      if (getenv("LOONGVK_DUMP_QUERY"))
         fprintf(stderr, "loongvk: query raw=%llu ds=%u\n",
                 (unsigned long long)value,
                 (unsigned)execution->any_ds_attachment);
      /* The counter counts one stamp per covered sample, so the raw value is
       * the sample count and needs no scaling; any_ds_attachment is tracked
       * for the diagnostic log only. */
      ret = device->ws->bo_unmap(pool->bo);
      if (ret)
         return vk_errorf(device, VK_ERROR_DEVICE_LOST,
                          "query result unmap failed: %s", strerror(-ret));
   }

   mtx_lock(&pool->mutex);
   struct loongvk_query_state state = { .available = true };
   if (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
      memcpy(state.values, execution->values, sizeof(state.values));
      if (execution->hw_kind == LOONGVK_QUERY_HW_FS_INVOCATIONS)
         state.values[7] = value;
      /* One generated-primitive counter serves both clipping statistics: the
       * hardware exposes only the pre-clip count, so a range whose primitives
       * are all inside the frustum reads the same value for both.  Geometry
       * that is actually clipped over-reports CLIPPING_PRIMITIVES. */
      if (execution->hw_kind == LOONGVK_QUERY_HW_PRIMITIVES) {
         state.values[5] = value;
         state.values[6] = value;
      }
   } else {
      state.values[0] = value;
   }
   pool->queries[query] = state;
   cnd_broadcast(&pool->condition);
   mtx_unlock(&pool->mutex);
   if (getenv("LOONGVK_DUMP_QUERY"))
      fprintf(stderr, "loongvk: query result=%llu\n",
              (unsigned long long)value);
   memset(execution, 0, sizeof(*execution));
   return VK_SUCCESS;
}

static VkResult
loongvk_execute_write_timestamp(struct loongvk_device *device,
                                struct loongvk_query_pool *pool,
                                uint32_t query)
{
   /* LG200 has no exposed native timestamp register, so the host clock is the
    * carrier.  The value is written into the pool BO so GPU-side copies
    * (CmdCopyQueryPoolResults) and CPU reads see the same 64-bit value. */
   const uint64_t value = os_time_get_nano();

   void *map = NULL;
   int ret = device->ws->bo_map(pool->bo, &map);
   if (ret || !map)
      return vk_errorf(device, VK_ERROR_DEVICE_LOST,
                       "timestamp map failed: %s",
                       strerror(ret ? -ret : EIO));
   memcpy((uint8_t *)map + query * sizeof(uint64_t), &value, sizeof(value));
   ret = device->ws->bo_unmap(pool->bo);
   if (ret)
      return vk_errorf(device, VK_ERROR_DEVICE_LOST,
                       "timestamp unmap failed: %s", strerror(-ret));

   mtx_lock(&pool->mutex);
   struct loongvk_query_state state = { .available = true };
   state.values[0] = value;
   pool->queries[query] = state;
   cnd_broadcast(&pool->condition);
   mtx_unlock(&pool->mutex);
   return VK_SUCCESS;
}

static VkResult
loongvk_execute_query_copy(struct loongvk_device *device,
                           const struct loongvk_command *command)
{
   struct loongvk_buffer *dst = command->query.dst;
   uint64_t span;
   if (!dst || !dst->binding.bo ||
       !loongvk_query_result_span_for_pool(
          command->query.pool, command->query.count, command->query.stride,
          command->query.result_flags, &span) ||
       command->query.dst_offset > dst->vk.size ||
       span > dst->vk.size - command->query.dst_offset)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   struct loongvk_cpu_map map;
   VkResult result = loongvk_resource_map(device, &dst->binding, &map);
   if (result != VK_SUCCESS)
      return result;
   void *data = (uint8_t *)map.base + dst->binding.memory_offset +
                command->query.dst_offset;
   result = loongvk_copy_query_states(
      device, command->query.pool, command->query.first, command->query.count,
      data, command->query.stride, command->query.result_flags);
   loongvk_resource_unmap(device, &dst->binding, &map);
   return result == VK_NOT_READY ? VK_SUCCESS : result;
}

VkResult
loongvk_execute_query_command(struct loongvk_device *device,
                              const struct loongvk_command *command,
                              struct loongvk_query_execution *query,
                              uint64_t submission_count)
{
   switch (command->type) {
   case LOONGVK_COMMAND_RESET_QUERY_POOL:
      return loongvk_execute_query_reset(command->query.pool,
                                         command->query.first,
                                         command->query.count);
   case LOONGVK_COMMAND_BEGIN_QUERY:
      return loongvk_execute_query_begin(device, command->query.pool,
                                         command->query.first,
                                         submission_count, query);
   case LOONGVK_COMMAND_END_QUERY:
      return loongvk_execute_query_end(device, command->query.pool,
                                       command->query.first, query);
   case LOONGVK_COMMAND_WRITE_TIMESTAMP:
      return loongvk_execute_write_timestamp(device, command->query.pool,
                                             command->query.first);
   case LOONGVK_COMMAND_COPY_QUERY_RESULTS:
      return loongvk_execute_query_copy(device, command);
   default:
      UNREACHABLE("not a query command");
   }
}
