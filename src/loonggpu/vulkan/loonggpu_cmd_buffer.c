/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Mesa runtime owns command pools and buffer lifecycle. Driver recording
 * stores ordered graphics/compute snapshots and host transfer boundaries.
 */
#include <stdio.h>
#include <stdlib.h>

#include "loonggpu_private.h"
#include "loonggpu_blend.h"
#include "vk_descriptor_update_template.h"

#include "vk_alloc.h"
#include "vk_common_entrypoints.h"

#include <string.h>

#include "loonggpu_entrypoints.h"

#include "util/list.h"

/* The runtime owns pools, allocation rollback, recycling and object lifetime.
 * Driver recording storage always uses the allocator captured by that pool. */
static bool
loonggpu_cmd_array_reserve(struct loonggpu_cmd_buffer *buffer, void *old,
                           uint32_t count, uint32_t extra, uint32_t *capacity,
                           size_t element_size, void **result)
{
   if (extra > UINT32_MAX - count)
      goto oom;
   uint32_t required = count + extra;
   if (required <= *capacity) {
      *result = old;
      return true;
   }
   uint32_t grown = *capacity ? *capacity : 8;
   while (grown < required) {
      if (grown > UINT32_MAX / 2) {
         grown = required;
         break;
      }
      grown *= 2;
   }
   if (grown > SIZE_MAX / element_size)
      goto oom;
   void *data = vk_zalloc(&buffer->vk.pool->alloc, (size_t)grown * element_size, 8,
                         VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!data)
      goto oom;
   if (count)
      memcpy(data, old, (size_t)count * element_size);
   vk_free(&buffer->vk.pool->alloc, old);
   *result = data;
   *capacity = grown;
   return true;
oom:
   vk_command_buffer_set_error(&buffer->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
   return false;
}

bool
loonggpu_cmd_buffer_reserve(struct loonggpu_cmd_buffer *buffer,
                            uint32_t draws, uint32_t transfers)
{
   if (buffer->vk.record_result != VK_SUCCESS)
      return false;
   void *data;
   if (!loonggpu_cmd_array_reserve(buffer, buffer->draws, buffer->draw_count,
                                  draws, &buffer->draw_capacity,
                                  sizeof(*buffer->draws), &data))
      return false;
   buffer->draws = data;
   if (!loonggpu_cmd_array_reserve(buffer, buffer->transfers, buffer->transfer_count,
                                  transfers, &buffer->transfer_capacity,
                                  sizeof(*buffer->transfers), &data))
      return false;
   buffer->transfers = data;
   return true;
}

static void
loonggpu_cmd_buffer_reset_state(struct loonggpu_cmd_buffer *buffer)
{
   loonggpu_cmd_reset_resolves(buffer);
   loonggpu_cmd_reset_depth_clear_views(buffer);
   while (buffer->push_pool) {
      struct loonggpu_descriptor_pool *pool = buffer->push_pool;
      buffer->push_pool = pool->next_push_pool;
      loonggpu_DestroyDescriptorPool(vk_device_to_handle(buffer->vk.base.device),
                                     loonggpu_descriptor_pool_to_handle(pool), &buffer->vk.pool->alloc);
   }
   while (buffer->commands) {
      struct loonggpu_recorded_command *next = buffer->commands->next;
      vk_free(&buffer->vk.pool->alloc, buffer->commands);
      buffer->commands = next;
   }
   for (uint32_t i = 0; i < buffer->transfer_count; i++)
      vk_free(&buffer->vk.pool->alloc, buffer->transfers[i].update_data);
   vk_free(&buffer->vk.pool->alloc, buffer->transfers);
   vk_free(&buffer->vk.pool->alloc, buffer->draws);

   /* Clear all driver state without overwriting the runtime object or links.
    * This includes dynamic values and pointers from the previous recording. */
   const size_t offset = offsetof(struct loonggpu_cmd_buffer, commands);
   memset((char *)buffer + offset, 0, sizeof(*buffer) - offset);
   buffer->line_width = 1.0f;
   buffer->depth_bounds_max = 1.0f;
}

static VkResult
loonggpu_cmd_buffer_create(struct vk_command_pool *pool,
                           VkCommandBufferLevel level,
                           struct vk_command_buffer **out)
{
   struct loonggpu_cmd_buffer *buffer =
      vk_zalloc(&pool->alloc, sizeof(*buffer), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!buffer)
      return vk_error(pool->base.device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = vk_command_buffer_init(pool, &buffer->vk,
                                            &loonggpu_cmd_buffer_ops, level);
   if (result != VK_SUCCESS) {
      vk_free(&pool->alloc, buffer);
      return result;
   }
   loonggpu_cmd_buffer_reset_state(buffer);
   *out = &buffer->vk;
   return VK_SUCCESS;
}

static void
loonggpu_cmd_buffer_reset(struct vk_command_buffer *vk,
                          VkCommandBufferResetFlags flags)
{
   struct loonggpu_cmd_buffer *buffer =
      container_of(vk, struct loonggpu_cmd_buffer, vk);
   loonggpu_cmd_buffer_reset_state(buffer);
   vk_command_buffer_reset(vk);
}

static void
loonggpu_cmd_buffer_destroy(struct vk_command_buffer *vk)
{
   struct loonggpu_cmd_buffer *buffer =
      container_of(vk, struct loonggpu_cmd_buffer, vk);
   const VkAllocationCallbacks *alloc = &vk->pool->alloc;
   loonggpu_cmd_buffer_reset_state(buffer);
   vk_command_buffer_finish(vk);
   vk_free(alloc, buffer);
}

const struct vk_command_buffer_ops loonggpu_cmd_buffer_ops = {
   .create = loonggpu_cmd_buffer_create,
   .reset = loonggpu_cmd_buffer_reset,
   .destroy = loonggpu_cmd_buffer_destroy,
};

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_BeginCommandBuffer(VkCommandBuffer _buffer,
                            const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, _buffer);

   if (buffer->vk.state == MESA_VK_COMMAND_BUFFER_STATE_RECORDING)
      return VK_ERROR_INITIALIZATION_FAILED;

   const bool secondary = buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY;
   const VkCommandBufferInheritanceInfo *inheritance =
      secondary ? pBeginInfo->pInheritanceInfo : NULL;
   if (secondary && !inheritance)
      return VK_ERROR_INITIALIZATION_FAILED;

   vk_command_buffer_begin(&buffer->vk, pBeginInfo);

   if (secondary && (pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT)) {
      buffer->rendering_active = true;
      buffer->inherits_rendering = true;
      buffer->inherits_render_pass = inheritance->renderPass != VK_NULL_HANDLE;
      buffer->inherited_subpass = buffer->inherits_render_pass ? inheritance->subpass : 0;
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_EndCommandBuffer(VkCommandBuffer _buffer)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, _buffer);

   if (buffer->vk.state != MESA_VK_COMMAND_BUFFER_STATE_RECORDING)
      return VK_ERROR_INITIALIZATION_FAILED;

   return vk_command_buffer_end(&buffer->vk);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdBindPipeline(VkCommandBuffer _buffer,
                         VkPipelineBindPoint pipelineBindPoint,
                         VkPipeline _pipeline)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, _buffer);
   VK_FROM_HANDLE(loonggpu_pipeline, pipeline, _pipeline);

   /*
    * Both pipeline kinds read the same per-set descriptor tables: compute
    * passes them through the kernarg root, graphics through the resource root.
    * A graphics bind used to be dropped here, which left every textured draw
    * with an empty set-pointer table.
    */
   if (pipelineBindPoint != VK_PIPELINE_BIND_POINT_COMPUTE &&
       pipelineBindPoint != VK_PIPELINE_BIND_POINT_GRAPHICS)
      return;
   buffer->bound_pipeline[pipelineBindPoint] = pipeline;
   if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      if (!pipeline->dynamic_viewport)
         buffer->has_viewport = false;
      if (!pipeline->dynamic_scissor)
         buffer->has_scissor = false;
   }
}

static bool
loonggpu_layout_compatible(const struct loonggpu_layout_key *a,
                          const struct loonggpu_layout_key *b, uint32_t set)
{
   return set < a->set_count && set < b->set_count &&
      !memcmp(a->prefixes[set], b->prefixes[set], sizeof(blake3_hash));
}

static void
loonggpu_descriptor_disturb(struct loonggpu_descriptor_state *state,
                           uint32_t set, const struct loonggpu_layout_key *key)
{
   state->sets[set] = NULL;
   state->pools[set] = NULL;
   state->generations[set] = 0;
   state->serials[set] = 0;
   state->slots[set] = 0;
   state->dynamic_counts[set] = 0;
   memset(state->dynamic_offsets[set], 0, sizeof(state->dynamic_offsets[set]));
   /* Undefined descriptors are considered bound with the disturbing layout. */
   state->layouts[set] = *key;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdBindDescriptorSets(VkCommandBuffer _buffer,
                               VkPipelineBindPoint pipelineBindPoint,
                               VkPipelineLayout _layout, uint32_t firstSet,
                               uint32_t descriptorSetCount,
                               const VkDescriptorSet *pDescriptorSets,
                               uint32_t dynamicOffsetCount,
                               const uint32_t *pDynamicOffsets)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, _buffer);
   VK_FROM_HANDLE(loonggpu_pipeline_layout, layout, _layout);
   if (pipelineBindPoint != VK_PIPELINE_BIND_POINT_COMPUTE &&
       pipelineBindPoint != VK_PIPELINE_BIND_POINT_GRAPHICS)
      return;

   if (!layout || firstSet > layout->key.set_count ||
       descriptorSetCount > layout->key.set_count - firstSet) {
      vk_command_buffer_set_error(&buffer->vk, VK_ERROR_UNKNOWN);
      return;
   }
   /* Validate the complete bind before changing any recorded state. */
   uint32_t total = 0;
   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      VK_FROM_HANDLE(loonggpu_descriptor_set, set, pDescriptorSets[i]);
      if (!set || !set->layout ||
          memcmp(set->layout->vk.blake3, layout->vk.set_layouts[firstSet + i]->blake3,
                 sizeof(blake3_hash)) ||
          set->layout->vk.dynamic_descriptor_count > LOONGGPU_DYNAMIC_DESCRIPTORS) {
         vk_command_buffer_set_error(&buffer->vk, VK_ERROR_UNKNOWN);
         return;
      }
      total += set->layout->vk.dynamic_descriptor_count;
   }
   if (total != dynamicOffsetCount) {
      vk_command_buffer_set_error(&buffer->vk, VK_ERROR_UNKNOWN);
      return;
   }

   struct loonggpu_descriptor_state *state = &buffer->descriptors[pipelineBindPoint];
   uint32_t offset_index = 0;
   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      VK_FROM_HANDLE(loonggpu_descriptor_set, set, pDescriptorSets[i]);
      uint32_t index = firstSet + i;
      uint32_t count = set->layout->vk.dynamic_descriptor_count;
      for (uint32_t j = 0; j < index; j++)
         if (state->layouts[j].set_count &&
             !loonggpu_layout_compatible(&state->layouts[j], &layout->key, j))
            loonggpu_descriptor_disturb(state, j, &layout->key);
      if (state->layouts[index].set_count &&
          !loonggpu_layout_compatible(&state->layouts[index], &layout->key, index))
         for (uint32_t j = index + 1; j < LOONGGPU_DESCRIPTOR_SETS; j++)
            loonggpu_descriptor_disturb(state, j, &layout->key);

      state->layouts[index] = layout->key;
      state->sets[index] = set;
      state->pools[index] = set->pool;
      state->generations[index] = set->pool->generation;
      state->serials[index] = set->serial;
      state->slots[index] = set->table_slot;
      state->dynamic_counts[index] = count;
      memset(state->dynamic_offsets[index], 0, sizeof(state->dynamic_offsets[index]));
      if (count)
         memcpy(state->dynamic_offsets[index], pDynamicOffsets + offset_index,
                count * sizeof(uint32_t));
      offset_index += count;
   }
   state->count = MAX2(state->count, firstSet + descriptorSetCount);
}

static VkDescriptorSet
loonggpu_cmd_push_set(struct loonggpu_cmd_buffer *cmd, VkPipelineBindPoint point,
                      VkPipelineLayout layout_handle, uint32_t index)
{
   VK_FROM_HANDLE(loonggpu_pipeline_layout, layout, layout_handle);
   if (!layout || index >= layout->vk.set_count || index >= LOONGGPU_DESCRIPTOR_SETS ||
       !layout->vk.set_layouts[index] ||
       !(layout->vk.set_layouts[index]->flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return VK_NULL_HANDLE;
   }
   struct loonggpu_descriptor_state *state = &cmd->descriptors[point];
   VkDescriptorSet snapshot;
   VkResult result = loonggpu_allocate_push_set(cmd,
      vk_descriptor_set_layout_to_handle(layout->vk.set_layouts[index]), &snapshot);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return VK_NULL_HANDLE;
   }

   if (loonggpu_layout_compatible(&state->layouts[index], &layout->key, index) &&
       loonggpu_descriptor_state_valid(state, index)) {
      const struct loonggpu_descriptor_set *previous = state->sets[index];
      for (uint32_t b = 0; b < previous->layout->binding_count; b++) {
         const struct loonggpu_descriptor_binding *binding = &previous->layout->bindings[b];
         if (!binding->count)
            continue;
         const VkCopyDescriptorSet copy = {
            .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
            .srcSet = loonggpu_descriptor_set_to_handle(state->sets[index]), .dstSet = snapshot,
            .srcBinding = binding->binding, .dstBinding = binding->binding, .descriptorCount = binding->count,
         };
         loonggpu_UpdateDescriptorSets(vk_device_to_handle(cmd->vk.base.device), 0, NULL, 1, &copy);
      }
   }
   loonggpu_CmdBindDescriptorSets(loonggpu_cmd_buffer_to_handle(cmd), point, layout_handle,
                                  index, 1, &snapshot, 0, NULL);
   return snapshot;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdBindDescriptorSets2KHR(VkCommandBuffer commandBuffer,
                                   const VkBindDescriptorSetsInfoKHR *info)
{
   if (info->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS)
      loonggpu_CmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
         info->layout, info->firstSet, info->descriptorSetCount,
         info->pDescriptorSets, info->dynamicOffsetCount, info->pDynamicOffsets);
   if (info->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      loonggpu_CmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
         info->layout, info->firstSet, info->descriptorSetCount,
         info->pDescriptorSets, info->dynamicOffsetCount, info->pDynamicOffsets);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdPushConstants2KHR(VkCommandBuffer commandBuffer,
                              const VkPushConstantsInfoKHR *info)
{
   loonggpu_CmdPushConstants(commandBuffer, info->layout, info->stageFlags,
                             info->offset, info->size, info->pValues);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdPushDescriptorSet2KHR(VkCommandBuffer commandBuffer, const VkPushDescriptorSetInfoKHR *info)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, cmd, commandBuffer);
   for (unsigned point = 0; point < ARRAY_SIZE(cmd->descriptors); point++) {
      VkShaderStageFlags stages = point == VK_PIPELINE_BIND_POINT_GRAPHICS ?
         VK_SHADER_STAGE_ALL_GRAPHICS : VK_SHADER_STAGE_COMPUTE_BIT;
      if (!(info->stageFlags & stages))
         continue;
      VkDescriptorSet set = loonggpu_cmd_push_set(cmd, point, info->layout, info->set);
      if (!set)
         return;
      for (uint32_t i = 0; i < info->descriptorWriteCount; i++) {
         VkWriteDescriptorSet write = info->pDescriptorWrites[i];
         write.dstSet = set;
         loonggpu_UpdateDescriptorSets(vk_device_to_handle(cmd->vk.base.device), 1, &write, 0, NULL);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdPushDescriptorSetWithTemplate2KHR(VkCommandBuffer commandBuffer,
                                               const VkPushDescriptorSetWithTemplateInfoKHR *info)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_descriptor_update_template, templ, info->descriptorUpdateTemplate);
   if (templ->bind_point != VK_PIPELINE_BIND_POINT_GRAPHICS && templ->bind_point != VK_PIPELINE_BIND_POINT_COMPUTE) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return;
   }
   VkDescriptorSet set = loonggpu_cmd_push_set(cmd, templ->bind_point, info->layout, info->set);
   if (set)
      loonggpu_UpdateDescriptorSetWithTemplate(vk_device_to_handle(cmd->vk.base.device), set,
                                                info->descriptorUpdateTemplate, info->pData);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdPushConstants(VkCommandBuffer _buffer, VkPipelineLayout _layout,
                          VkShaderStageFlags stageFlags, uint32_t offset,
                          uint32_t size, const void *pValues)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, _buffer);

   VK_FROM_HANDLE(loonggpu_pipeline_layout, layout, _layout);
   if (!layout || !stageFlags || !size || (offset | size) % 4 ||
       offset > LOONGGPU_MAX_PUSH_CONSTANTS ||
       size > LOONGGPU_MAX_PUSH_CONSTANTS - offset) {
      vk_command_buffer_set_error(&buffer->vk, VK_ERROR_UNKNOWN);
      return;
   }
   /* Vulkan requires every updated byte to be declared for every requested
    * stage, and all stages in overlapping ranges to be included. Check the
    * whole update before changing any stage. Layouts are only borrowed here. */
   for (uint32_t word = offset; word < offset + size; word += 4) {
      VkShaderStageFlags covered = 0;
      for (uint32_t r = 0; r < layout->vk.push_range_count; r++) {
         const VkPushConstantRange *range = &layout->vk.push_ranges[r];
         if (word >= range->offset && word - range->offset < range->size)
            covered |= range->stageFlags;
      }
      if (covered != stageFlags) {
         vk_command_buffer_set_error(&buffer->vk, VK_ERROR_UNKNOWN);
         return;
      }
   }
   static const VkShaderStageFlagBits stages[LOONGGPU_PUSH_STAGE_COUNT] = {
      VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT,
      VK_SHADER_STAGE_GEOMETRY_BIT, VK_SHADER_STAGE_COMPUTE_BIT,
   };
   for (uint32_t i = 0; i < LOONGGPU_PUSH_STAGE_COUNT; i++) {
      if (!(stageFlags & stages[i]))
         continue;
      memcpy(buffer->push[i].data + offset, pValues, size);
      buffer->push[i].size = MAX2(buffer->push[i].size, offset + size);
   }
}

static struct loonggpu_recorded_command *
loonggpu_cmd_append_barriers(struct loonggpu_cmd_buffer *buffer, uint64_t count)
{
   if (buffer->vk.record_result != VK_SUCCESS)
      return NULL;
   if (count > UINT32_MAX || count >
       (SIZE_MAX - sizeof(struct loonggpu_recorded_command)) /
          sizeof(struct loonggpu_recorded_barrier)) {
      vk_command_buffer_set_error(&buffer->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return NULL;
   }
   struct loonggpu_recorded_command *record =
      vk_zalloc(&buffer->vk.pool->alloc,
                sizeof(*record) + count * sizeof(record->barriers[0]), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!record) {
      vk_command_buffer_set_error(&buffer->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return NULL;
   }
   record->barrier_count = count;
   record->transfers_before = buffer->transfer_count;
   if (buffer->commands_tail)
      buffer->commands_tail->next = record;
   else
      buffer->commands = record;
   buffer->commands_tail = record;
   return record;
}

static struct loonggpu_recorded_command *
loonggpu_cmd_append(struct loonggpu_cmd_buffer *buffer)
{
   return loonggpu_cmd_append_barriers(buffer, 0);
}

struct loonggpu_recorded_command *
loonggpu_cmd_append_query(struct loonggpu_cmd_buffer *buffer,
                          enum loonggpu_recorded_command_kind kind)
{
   struct loonggpu_recorded_command *node = loonggpu_cmd_append(buffer);
   if (node)
      node->kind = kind;
   return node;
}

static void
loonggpu_record_xfb(VkCommandBuffer handle, enum loonggpu_recorded_command_kind kind,
                    uint32_t first, uint32_t count, const VkBuffer *buffers,
                    const VkDeviceSize *offsets, const VkDeviceSize *sizes)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, cmd, handle);
   struct loonggpu_recorded_command *node = loonggpu_cmd_append_query(cmd, kind);
   if (!node)
      return;
   if (first > ARRAY_SIZE(node->xfb.buffers) || count > ARRAY_SIZE(node->xfb.buffers) - first) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return;
   }
   node->xfb.first = first;
   node->xfb.count = count;
   for (unsigned i = 0; buffers && i < count; i++) {
      struct loonggpu_buffer *buffer = loonggpu_buffer_from_handle(buffers[i]);
      if (!buffer)
         continue;
      uint64_t offset = offsets ? offsets[i] : 0;
      uint64_t size = kind == LOONGGPU_RECORDED_BIND_XFB ?
         (sizes ? sizes[i] : VK_WHOLE_SIZE) : sizeof(uint32_t);
      if (offset > buffer->size || (size != VK_WHOLE_SIZE && size > buffer->size - offset)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
         return;
      }
      node->xfb.buffers[i] = (struct loonggpu_xfb_binding){
         buffer, offset, size == VK_WHOLE_SIZE ? buffer->size - offset : size,
      };
   }
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdBindTransformFeedbackBuffersEXT(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                                             const VkBuffer *buffers, const VkDeviceSize *offsets,
                                             const VkDeviceSize *sizes)
{
   loonggpu_record_xfb(cmd, LOONGGPU_RECORDED_BIND_XFB, first, count, buffers, offsets, sizes);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdBeginTransformFeedbackEXT(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                                      const VkBuffer *buffers, const VkDeviceSize *offsets)
{
   loonggpu_record_xfb(cmd, LOONGGPU_RECORDED_BEGIN_XFB, first, count, buffers, offsets, NULL);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdEndTransformFeedbackEXT(VkCommandBuffer cmd, uint32_t first, uint32_t count,
                                    const VkBuffer *buffers, const VkDeviceSize *offsets)
{
   loonggpu_record_xfb(cmd, LOONGGPU_RECORDED_END_XFB, first, count, buffers, offsets, NULL);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdBeginConditionalRenderingEXT(VkCommandBuffer commandBuffer,
                                         const VkConditionalRenderingBeginInfoEXT *info)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, cmd, commandBuffer);
   struct loonggpu_recorded_command *node =
      loonggpu_cmd_append_query(cmd, LOONGGPU_RECORDED_BEGIN_CONDITION);
   if (node) {
      node->condition.buffer = loonggpu_buffer_from_handle(info->buffer);
      node->condition.offset = info->offset;
      node->condition.inverted = (info->flags & VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT) != 0;
   }
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdEndConditionalRenderingEXT(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, cmd, commandBuffer);
   loonggpu_cmd_append_query(cmd, LOONGGPU_RECORDED_END_CONDITION);
}

static void
loonggpu_record_dispatch(struct loonggpu_cmd_buffer *buffer,
                         const uint32_t count[3], const uint32_t base[3],
                         struct loonggpu_buffer *indirect, VkDeviceSize offset)
{
   struct loonggpu_pipeline *pipeline = buffer->bound_pipeline[VK_PIPELINE_BIND_POINT_COMPUTE];
   if (!pipeline || !pipeline->compute || buffer->rendering_active) {
      vk_command_buffer_set_error(&buffer->vk, VK_ERROR_UNKNOWN);
      return;
   }
   for (uint32_t i = 0; i < 3; i++) {
      if (!pipeline->local_size[i] || pipeline->local_size[i] > UINT16_MAX ||
          (!indirect && (uint64_t)count[i] * pipeline->local_size[i] > UINT32_MAX)) {
         vk_command_buffer_set_error(&buffer->vk, VK_ERROR_UNKNOWN);
         return;
      }
   }
   struct loonggpu_recorded_command *record = loonggpu_cmd_append(buffer);
   if (!record)
      return;
   record->kind = LOONGGPU_RECORDED_DISPATCH;
   record->dispatch = (struct loonggpu_recorded_dispatch) {
      .pipeline = pipeline->compute,
      .api_workgroup_invocations = pipeline->api_workgroup_invocations,
      .descriptors = buffer->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE],
      .push = buffer->push[LOONGGPU_PUSH_COMPUTE],
      .indirect_buffer = indirect,
      .indirect_offset = offset,
   };
   memcpy(record->dispatch.local_size, pipeline->local_size, sizeof(record->dispatch.local_size));
   record->dispatch.descriptors.unsampled_slots = ~pipeline->sampled_slots;
   if (count)
      memcpy(record->dispatch.group_count, count, sizeof(record->dispatch.group_count));
   if (base && (base[0] || base[1] || base[2])) {
      memcpy(record->dispatch.base_group, base, sizeof(record->dispatch.base_group));
      for (uint32_t i = 0; i < 3; i++)
         if ((uint64_t)base[i] + (count ? count[i] : 0) > UINT32_MAX) {
            vk_command_buffer_set_error(&buffer->vk, VK_ERROR_UNKNOWN);
            return;
         }
   }
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdDispatch(VkCommandBuffer _buffer, uint32_t groupCountX,
                     uint32_t groupCountY, uint32_t groupCountZ)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, _buffer);
   if (!groupCountX || !groupCountY || !groupCountZ)
      return;
   const uint32_t count[] = {groupCountX, groupCountY, groupCountZ};
   loonggpu_record_dispatch(buffer, count, NULL, NULL, 0);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdDispatchBase(VkCommandBuffer _buffer, uint32_t baseGroupX,
                          uint32_t baseGroupY, uint32_t baseGroupZ,
                          uint32_t groupCountX, uint32_t groupCountY,
                          uint32_t groupCountZ)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, _buffer);
   if (!groupCountX || !groupCountY || !groupCountZ)
      return;
   const uint32_t count[] = {groupCountX, groupCountY, groupCountZ};
   const uint32_t base[] = {baseGroupX, baseGroupY, baseGroupZ};
   loonggpu_record_dispatch(buffer, count, base, NULL, 0);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdDispatchIndirect(VkCommandBuffer _buffer, VkBuffer _indirect,
                             VkDeviceSize offset)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, _buffer);
   VK_FROM_HANDLE(loonggpu_buffer, indirect, _indirect);
   if (!indirect || (offset & 3) || offset > indirect->size ||
       sizeof(VkDispatchIndirectCommand) > indirect->size - offset) {
      vk_command_buffer_set_error(&buffer->vk, VK_ERROR_UNKNOWN);
      return;
   }
   /* Do not read the argument BO until preceding queue work has completed. */
   loonggpu_record_dispatch(buffer, NULL, NULL, indirect, offset);
}

static void
loonggpu_record_dependency(struct loonggpu_cmd_buffer *buffer,
                           enum loonggpu_recorded_command_kind kind,
                           struct loonggpu_event *event,
                           const VkDependencyInfo *info)
{
   uint64_t count = (uint64_t)info->memoryBarrierCount +
                    info->bufferMemoryBarrierCount + info->imageMemoryBarrierCount;
   struct loonggpu_recorded_command *record = loonggpu_cmd_append_barriers(buffer, count);
   if (!record)
      return;
   record->kind = kind;
   record->event = event;
   record->dependency_flags = info->dependencyFlags;
   uint32_t n = 0;
   for (uint32_t i = 0; i < info->memoryBarrierCount; i++) {
      record->barriers[n].memory = info->pMemoryBarriers[i];
      record->barriers[n++].memory.pNext = NULL;
   }
   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; i++) {
      record->barriers[n].buffer = info->pBufferMemoryBarriers[i];
      record->barriers[n++].buffer.pNext = NULL;
   }
   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier2 *barrier = &info->pImageMemoryBarriers[i];
      record->barriers[n].image = *barrier;
      record->barriers[n++].image.pNext = NULL;
      VK_FROM_HANDLE(loonggpu_image, image, barrier->image);
      VkImageSubresourceRange *range = &record->barriers[n - 1].image.subresourceRange;
      /* The render-pass runtime describes a whole 3D mip by its slice count.
       * Record it as the single Vulkan array layer of the 3D image. */
      if (image && buffer->vk.runtime_rp_barrier && image->vk.image_type == VK_IMAGE_TYPE_3D &&
          !range->baseArrayLayer && range->baseMipLevel < image->vk.mip_levels &&
          range->layerCount == u_minify(image->vk.extent.depth, range->baseMipLevel))
         range->layerCount = 1;
      if (image && image->planes[0] && range->aspectMask == VK_IMAGE_ASPECT_COLOR_BIT)
         range->aspectMask = vk_image_expand_aspect_mask(&image->vk, range->aspectMask);
      if (!image || !loonggpu_image_resolve_range(&image->vk, range, range)) {
         vk_command_buffer_set_error(&buffer->vk, VK_ERROR_UNKNOWN);
         return;
      }
      /* Layouts belong to the ordered dependency, not a command-buffer-local
       * current-layout map. Other command buffers and secondaries can change
       * them; applications provide old/new layouts and retain image lifetime.
       * The backing layout is fixed for the lifetime of the image. */
   }
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                             const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, commandBuffer);
   loonggpu_record_dependency(buffer, LOONGGPU_RECORDED_BARRIER, NULL, pDependencyInfo);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdPipelineBarrier(VkCommandBuffer commandBuffer,
                            VkPipelineStageFlags srcStageMask,
                            VkPipelineStageFlags dstStageMask,
                            VkDependencyFlags dependencyFlags,
                            uint32_t memoryBarrierCount,
                            const VkMemoryBarrier *pMemoryBarriers,
                            uint32_t bufferMemoryBarrierCount,
                            const VkBufferMemoryBarrier *pBufferMemoryBarriers,
                            uint32_t imageMemoryBarrierCount,
                            const VkImageMemoryBarrier *pImageMemoryBarriers)
{
   vk_common_CmdPipelineBarrier(commandBuffer, srcStageMask, dstStageMask, dependencyFlags,
      memoryBarrierCount, pMemoryBarriers, bufferMemoryBarrierCount, pBufferMemoryBarriers,
      imageMemoryBarrierCount, pImageMemoryBarriers);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdBindVertexBuffers(VkCommandBuffer _buffer, uint32_t firstBinding,
                              uint32_t bindingCount, const VkBuffer *pBuffers,
                              const VkDeviceSize *pOffsets)
{
   loonggpu_CmdBindVertexBuffers2(_buffer, firstBinding, bindingCount,
                                  pBuffers, pOffsets, NULL, NULL);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdBindVertexBuffers2(VkCommandBuffer commandBuffer, uint32_t firstBinding,
                               uint32_t bindingCount, const VkBuffer *pBuffers,
                               const VkDeviceSize *pOffsets,
                               const VkDeviceSize *pSizes,
                               const VkDeviceSize *pStrides)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, cmd, commandBuffer);
   if (firstBinding > LOONGGPU_VERTEX_BINDINGS ||
       bindingCount > LOONGGPU_VERTEX_BINDINGS - firstBinding) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
      return;
   }
   for (uint32_t i = 0; i < bindingCount; ++i) {
      struct loonggpu_vertex_binding *binding = &cmd->vertex_buffers[firstBinding + i];
      binding->buffer = loonggpu_buffer_from_handle(pBuffers[i]);
      binding->offset = pOffsets[i];
      binding->size = pSizes ? pSizes[i] : VK_WHOLE_SIZE;
      if (pStrides)
         binding->stride = pStrides[i];
   }
   if (bindingCount)
      cmd->vertex_buffer_count = MAX2(cmd->vertex_buffer_count, firstBinding + bindingCount);
}

/* Record locations and immutable graphics state only. Parameter/count bytes
 * are read by the submit worker at this command's execution boundary. */
static bool
loonggpu_indirect_range_ok(const struct loonggpu_buffer *buffer, uint64_t offset,
                           uint32_t count, uint32_t stride, uint32_t param_size)
{
   if (!buffer || !buffer->memory || !count || (offset & 3) ||
       offset > buffer->size || param_size > buffer->size - offset)
      return false;
   /* The non-count variants ignore stride when drawCount is one. */
   return count == 1 || (!(stride & 3) && stride >= param_size &&
      (uint64_t)(count - 1) <= (buffer->size - offset - param_size) / stride);
}

static void
loonggpu_record_indirect(VkCommandBuffer handle, VkBuffer _bo, VkDeviceSize offset,
                         uint32_t count, uint32_t stride, bool indexed,
                         VkBuffer _count_bo, VkDeviceSize count_offset)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, handle);
   VK_FROM_HANDLE(loonggpu_buffer, bo, _bo);
   VK_FROM_HANDLE(loonggpu_buffer, count_bo, _count_bo);
   if (!count)
      return;
   uint32_t size = indexed ? sizeof(VkDrawIndexedIndirectCommand) : sizeof(VkDrawIndirectCommand);
   if (!loonggpu_indirect_range_ok(bo, offset, count, stride, size) ||
       (count_bo && !loonggpu_indirect_range_ok(count_bo, count_offset, 1, 0, 4))) {
      buffer->draw_conflict = true;
      return;
   }
   uint32_t before = buffer->draw_count;
   /* Use the direct recorder to snapshot state, without consulting BO bytes.
    * The placeholder counts are replaced in a private execution copy. */
   if (indexed)
      loonggpu_CmdDrawIndexed(handle, 1, 1, 0, 0, 0);
   else
      loonggpu_CmdDraw(handle, 1, 1, 0, 0);
   if (buffer->draw_conflict || buffer->draw_count != before + 1)
      return;
   struct loonggpu_recorded_draw *draw = &buffer->draws[before];
   draw->indirect = true;
   draw->indirect_buffer = bo;
   draw->indirect_offset = offset;
   draw->indirect_count = count;
   draw->indirect_stride = stride;
   draw->count_buffer = count_bo;
   draw->count_offset = count_offset;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdDrawIndirectByteCountEXT(VkCommandBuffer handle, uint32_t instanceCount,
                                     uint32_t firstInstance, VkBuffer counterBuffer,
                                     VkDeviceSize counterBufferOffset, uint32_t counterOffset,
                                     uint32_t vertexStride)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, cmd, handle);
   VK_FROM_HANDLE(loonggpu_buffer, counter, counterBuffer);
   if (!instanceCount)
      return;
   if (!vertexStride || !loonggpu_indirect_range_ok(counter, counterBufferOffset, 1, 0, sizeof(uint32_t))) {
      cmd->draw_conflict = true;
      return;
   }
   uint32_t before = cmd->draw_count;
   loonggpu_CmdDraw(handle, 1, instanceCount, 0, firstInstance);
   if (cmd->draw_count != before + 1)
      return;
   struct loonggpu_recorded_draw *draw = &cmd->draws[before];
   draw->indirect = true;
   draw->indirect_count = 1;
   draw->indirect_buffer = counter;
   draw->indirect_offset = counterBufferOffset;
   draw->byte_count_bias = counterOffset;
   draw->byte_count_vertex_stride = vertexStride;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdDrawIndirect(VkCommandBuffer cmd, VkBuffer bo, VkDeviceSize offset,
                         uint32_t count, uint32_t stride)
{
   loonggpu_record_indirect(cmd, bo, offset, count, stride, false, VK_NULL_HANDLE, 0);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdDrawIndexedIndirect(VkCommandBuffer cmd, VkBuffer bo, VkDeviceSize offset,
                                uint32_t count, uint32_t stride)
{
   loonggpu_record_indirect(cmd, bo, offset, count, stride, true, VK_NULL_HANDLE, 0);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdDrawIndirectCount(VkCommandBuffer cmd, VkBuffer bo, VkDeviceSize offset,
                              VkBuffer count_bo, VkDeviceSize count_offset,
                              uint32_t max_count, uint32_t stride)
{
   loonggpu_record_indirect(cmd, bo, offset, max_count, stride, false, count_bo, count_offset);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdDrawIndexedIndirectCount(VkCommandBuffer cmd, VkBuffer bo, VkDeviceSize offset,
                                     VkBuffer count_bo, VkDeviceSize count_offset,
                                     uint32_t max_count, uint32_t stride)
{
   loonggpu_record_indirect(cmd, bo, offset, max_count, stride, true, count_bo, count_offset);
}

static bool
loonggpu_draw_matches_render_pass(const struct loonggpu_cmd_buffer *buffer,
                                  const struct loonggpu_pipeline *pipeline)
{
   const bool render_pass = buffer->inherits_rendering ?
      buffer->inherits_render_pass : buffer->vk.render_pass != NULL;
   const uint32_t subpass = buffer->inherits_rendering ?
      buffer->inherited_subpass : buffer->vk.subpass_idx;
   return pipeline && pipeline->uses_render_pass == render_pass &&
          (!render_pass || pipeline->subpass == subpass);
}

static void
loonggpu_draw_set_attachments(struct loonggpu_recorded_draw *draw,
                              const struct loonggpu_cmd_buffer *buffer)
{
   draw->color_count = buffer->color_attachment_count;
   for (uint32_t i = 0; i < draw->color_count; i++) {
      draw->colors[i] = buffer->color_attachments[i];
      draw->color_layouts[i] = buffer->color_attachment_layouts[i];
   }
   draw->depth = buffer->depth_attachment;
   /* Inherited draws get their actual aspect bindings in the primary. */
   if (!buffer->inherits_rendering) {
      if (!(buffer->depth_stencil_aspects & VK_IMAGE_ASPECT_DEPTH_BIT)) {
         draw->depth_test_enable = false;
         draw->depth_bounds_test_enable = false;
      }
      if (!(buffer->depth_stencil_aspects & VK_IMAGE_ASPECT_STENCIL_BIT))
         draw->stencil_test_enable = false;
   }
   draw->render_area = buffer->render_area;
   draw->layer_count = buffer->render_layer_count;
   draw->layer = 0;
   draw->view_mask = buffer->render_view_mask;
   const struct lco_shader_info *producer = draw->geometry ?
      &draw->geometry->binary.info : &draw->pipeline->vs_binary.info;
   if (producer->layer_is_constant && producer->layer_constant < draw->layer_count)
      draw->layer = producer->layer_constant;
}

static struct vk_stencil_test_face_state
loonggpu_draw_stencil_face(const struct loonggpu_pipeline *pipeline,
                           const struct vk_stencil_test_face_state *state,
                           const struct vk_stencil_test_face_state *dynamic)
{
   return (struct vk_stencil_test_face_state) {
      .op = pipeline->dynamic_stencil_op ? dynamic->op : state->op,
      .compare_mask = pipeline->dynamic_stencil_compare_mask ? dynamic->compare_mask : state->compare_mask,
      .write_mask = pipeline->dynamic_stencil_write_mask ? dynamic->write_mask : state->write_mask,
      .reference = pipeline->dynamic_stencil_reference ? dynamic->reference : state->reference,
   };
}

static bool
loonggpu_rasterizer_discard(const struct loonggpu_pipeline *pipeline,
                           const struct loonggpu_cmd_buffer *buffer)
{
   return pipeline->dynamic_rasterizer_discard ?
      buffer->vk.dynamic_graphics_state.rs.rasterizer_discard_enable : pipeline->rasterizer_discard;
}

static void
loonggpu_record_draw_state(struct loonggpu_recorded_draw *draw,
                          const struct loonggpu_cmd_buffer *buffer)
{
   const struct loonggpu_pipeline *pipeline = draw->pipeline;
   const struct vk_dynamic_graphics_state *dyn = &buffer->vk.dynamic_graphics_state;
   draw->topology = pipeline->dynamic_topology ? dyn->ia.primitive_topology : pipeline->topology;
   draw->rasterizer_discard = loonggpu_rasterizer_discard(pipeline, buffer);
   draw->disabled_color_targets = pipeline->dynamic_color_write_enable ?
      ~dyn->cb.color_write_enables : 0;
   for (unsigned r = 0; r < pipeline->blend_rt_count; r++) {
      draw->color_write_mask[r] = pipeline->blend_color_mask[r];
      if (pipeline->dynamic_color_write_mask)
         draw->color_write_mask[r] &= dyn->cb.attachments[r].write_mask;
   }
   draw->logic_op = draw->logic_op_enabled ?
      (pipeline->dynamic_logic_op ? dyn->cb.logic_op : pipeline->logic_op) : VK_LOGIC_OP_COPY;
   draw->restart_index = dyn->ia.primitive_restart_index;
   draw->primitive_restart = pipeline->dynamic_primitive_restart ?
      dyn->ia.primitive_restart_enable : pipeline->primitive_restart;
   draw->geometry = pipeline->geometry.shader ? &pipeline->geometry : NULL;
   if (pipeline->alternate_geometry.shader &&
       loonggpu_topology_has_adjacency(draw->topology) != loonggpu_topology_has_adjacency(pipeline->topology))
      draw->geometry = &pipeline->alternate_geometry;
   draw->depth_test_enable = pipeline->dynamic_depth_test ?
      dyn->ds.depth.test_enable : pipeline->depth_test_enable;
   draw->depth_write_enable = pipeline->dynamic_depth_write ?
      dyn->ds.depth.write_enable : pipeline->depth_write_enable;
   draw->depth_compare_op = pipeline->dynamic_depth_compare ?
      dyn->ds.depth.compare_op : pipeline->depth_compare_op;
   draw->depth_bounds_test_enable = pipeline->dynamic_depth_bounds_test ?
      dyn->ds.depth.bounds_test.enable : pipeline->depth_bounds_test_enable;
   draw->depth_bounds_min = pipeline->dynamic_depth_bounds ? buffer->depth_bounds_min : pipeline->depth_bounds_min;
   draw->depth_bounds_max = pipeline->dynamic_depth_bounds ? buffer->depth_bounds_max : pipeline->depth_bounds_max;
   draw->stencil_test_enable = pipeline->dynamic_stencil_test ?
      dyn->ds.stencil.test_enable : pipeline->stencil_test_enable;
   draw->viewport = pipeline->dynamic_viewport ? buffer->viewport :
      pipeline->static_viewport;
   draw->scissor = pipeline->dynamic_scissor ? buffer->scissor :
      pipeline->static_scissor;
   memcpy(draw->blend_constants, pipeline->dynamic_blend_constants ?
          buffer->blend_constants : pipeline->blend_constants,
          sizeof(draw->blend_constants));
   draw->cull_mode = dyn->rs.cull_mode;
   draw->front_face = dyn->rs.front_face;
   draw->line_width = pipeline->dynamic_line_width ? buffer->line_width :
      pipeline->line_width;
   draw->depth_bias_clamp = pipeline->dynamic_depth_bias ? dyn->rs.depth_bias.clamp : pipeline->depth_bias_clamp;
   draw->depth_bias_slope_factor = pipeline->dynamic_depth_bias ? dyn->rs.depth_bias.slope_factor : pipeline->depth_bias_slope_factor;
   draw->stencil_front = loonggpu_draw_stencil_face(pipeline, &pipeline->stencil_front,
                                                  &dyn->ds.stencil.front);
   draw->stencil_back = loonggpu_draw_stencil_face(pipeline, &pipeline->stencil_back,
                                                 &dyn->ds.stencil.back);
}

static void
loonggpu_record_draw(struct loonggpu_cmd_buffer *buffer, bool indexed,
                     uint32_t count, uint32_t instance_count, uint32_t first,
                     int32_t vertex_offset, uint32_t first_instance, uint32_t draw_id)
{
   if (!buffer->rendering_active ||
       (indexed && (!buffer->has_index_buffer || !buffer->index_buffer.buffer))) {
      buffer->draw_conflict = true;
      return;
   }

   if (!indexed && (!count || !instance_count))
      return;

   if (indexed && ((uint64_t)first + count) *
          vk_index_type_to_bytes(buffer->index_buffer.type) >
          buffer->index_buffer.size) {
      buffer->draw_conflict = true;
      return;
   }

   struct loonggpu_pipeline *pipeline = buffer->bound_pipeline[VK_PIPELINE_BIND_POINT_GRAPHICS];
   if (!loonggpu_draw_matches_render_pass(buffer, pipeline)) {
      buffer->draw_conflict = true;
      return;
   }

   bool has_viewport = pipeline->dynamic_viewport ? buffer->has_viewport :
      pipeline->has_static_viewport;
   bool has_scissor = pipeline->dynamic_scissor ? buffer->has_scissor :
      pipeline->has_static_scissor;
   if (!loonggpu_rasterizer_discard(pipeline, buffer) && (!has_viewport || !has_scissor)) {
      buffer->draw_conflict = true;
      return;
   }

   if (!count || !instance_count || !loonggpu_cmd_buffer_reserve(buffer, 1, 0))
      return;
   struct loonggpu_recorded_command *record = loonggpu_cmd_append(buffer);
   if (!record)
      return;
   record->kind = LOONGGPU_RECORDED_DRAW;
   record->draw_index = buffer->draw_count;
   struct loonggpu_recorded_draw *draw = &buffer->draws[buffer->draw_count++];
   const struct vk_color_blend_state *cb = &buffer->vk.dynamic_graphics_state.cb;
   draw->logic_op_enabled = pipeline->dynamic_logic_op_enable ? cb->logic_op_enable : pipeline->logic_op_enable;
   draw->blend_enables = pipeline->blend_enables;
   if (pipeline->dynamic_blend_enable) {
      for (unsigned r = 0; r < pipeline->blend_rt_count; r++) {
         if (!cb->attachments[r].blend_enable)
            draw->blend_enables &= ~BITFIELD_BIT(r);
      }
   }
   if (draw->logic_op_enabled)
      draw->blend_enables = 0;
   if (pipeline->dynamic_blend_equation) {
      for (unsigned r = 0; r < pipeline->blend_rt_count; r++) {
         if (!(draw->blend_enables & BITFIELD_BIT(r)))
            continue;
         const struct vk_color_blend_attachment_state *att = &cb->attachments[r];
         draw->dynamic_equations[r] = loonggpu_blend_equation((VkColorBlendEquationEXT) {
            .colorBlendOp = att->color_blend_op, .alphaBlendOp = att->alpha_blend_op,
            .srcColorBlendFactor = att->src_color_blend_factor, .dstColorBlendFactor = att->dst_color_blend_factor,
            .srcAlphaBlendFactor = att->src_alpha_blend_factor, .dstAlphaBlendFactor = att->dst_alpha_blend_factor,
         });
      }
   }
   const struct vk_dynamic_graphics_state *dyn = &buffer->vk.dynamic_graphics_state;
   draw->depth_clamp_enable = pipeline->dynamic_depth_clamp ? dyn->rs.depth_clamp_enable : pipeline->depth_clamp_enable;
   draw->user_depth_clamp_range = pipeline->dynamic_depth_clamp_range ?
      dyn->vp.depth_clamp_mode == VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT : pipeline->user_depth_clamp_range;
   if (draw->user_depth_clamp_range)
      draw->depth_clamp_range = pipeline->dynamic_depth_clamp_range ? dyn->vp.depth_clamp_range : pipeline->depth_clamp_range;
   const bool disable_depth_clip = pipeline->dynamic_depth_clip ?
      dyn->rs.depth_clip_enable == VK_MESA_DEPTH_CLIP_ENABLE_FALSE : draw->depth_clamp_enable;
   draw->depth_bias_enable = pipeline->dynamic_depth_bias_enable ?
      dyn->rs.depth_bias.enable : pipeline->depth_bias_enable;
   draw->depth_bias_representation = pipeline->dynamic_depth_bias ?
      dyn->rs.depth_bias.representation : pipeline->depth_bias_representation;
   draw->depth_bias_constant_factor = pipeline->dynamic_depth_bias ?
      dyn->rs.depth_bias.constant_factor : pipeline->depth_bias_constant_factor;
   unsigned program_state = (dyn->ms.alpha_to_coverage_enable ? LOONGGPU_ALPHA_TO_COVERAGE : 0) |
                            (dyn->ms.alpha_to_one_enable ? LOONGGPU_ALPHA_TO_ONE : 0) |
                            (disable_depth_clip ? LOONGGPU_DEPTH_CLIP_DISABLE : 0) |
                            (dyn->vp.depth_clip_negative_one_to_one ? LOONGGPU_NEGATIVE_ONE_TO_ONE : 0) |
                            (dyn->ms.rasterization_samples == VK_SAMPLE_COUNT_4_BIT ? LOONGGPU_FOUR_SAMPLES : 0);
   if (draw->depth_bias_enable && !loonggpu_rasterizer_discard(pipeline, buffer) &&
       loonggpu_needs_primitive_bias(pipeline->depth_bias_format, draw->depth_bias_representation,
                                     draw->depth_bias_constant_factor))
      program_state |= LOONGGPU_PRIMITIVE_DEPTH_BIAS;
   if (pipeline->dynamic_program_mask & LOONGGPU_PARTIAL_SAMPLE_MASK) {
      const unsigned samples = pipeline->dynamic_program_mask & LOONGGPU_FOUR_SAMPLES ?
         dyn->ms.rasterization_samples : pipeline->samples;
      const unsigned full_mask = BITFIELD_MASK(samples);
      draw->sample_mask = dyn->ms.sample_mask & full_mask;
      if (draw->sample_mask != full_mask)
         program_state |= LOONGGPU_PARTIAL_SAMPLE_MASK;
   }
   program_state &= pipeline->dynamic_program_mask;
   if (program_state)
      pipeline = pipeline->program_variants[program_state];
   unsigned color_variant = draw->logic_op_enabled ? LOONGGPU_LOGIC_VARIANT :
      draw->blend_enables & pipeline->blend_variant_mask;
   if (color_variant == 1 && pipeline->dynamic_a2_equation &&
       !loonggpu_can_round_blend_alpha(&draw->dynamic_equations[0]))
      color_variant = 0;
   if (pipeline->color_variants[color_variant])
      pipeline = pipeline->color_variants[color_variant];
   draw->fill_mode = pipeline->dynamic_polygon_mode ?
      loonggpu_polygon_mode(buffer->vk.dynamic_graphics_state.rs.polygon_mode) : pipeline->fill_mode;
   draw->provoking_vertex_last = pipeline->dynamic_provoking_vertex ?
      dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT : pipeline->provoking_vertex_last;
   struct loonggpu_pipeline *point = pipeline->point_variants[draw->provoking_vertex_last];
   draw->pipeline = draw->fill_mode == LG200_FILL_MODE_POINT && point ? point : pipeline;
   draw->occlusion_query_active = buffer->occlusion_query_active;
   loonggpu_record_draw_state(draw, buffer);
   loonggpu_draw_set_attachments(draw, buffer);
   draw->draw_id = draw_id;
   draw->instance_count = instance_count;
   draw->first_instance = first_instance;
   if (indexed) {
      draw->indexed = true;
      draw->index_buffer = buffer->index_buffer.buffer;
      draw->index_offset = buffer->index_buffer.offset;
      draw->index_type = buffer->index_buffer.type;
      draw->index_count = count;
      draw->first_index = first;
      draw->vertex_offset = vertex_offset;
   } else {
      draw->vertex_count = count;
      draw->first_vertex = first;
   }

   draw->descriptors = buffer->descriptors[VK_PIPELINE_BIND_POINT_GRAPHICS];
   draw->vertex_buffer_count = buffer->vertex_buffer_count;
   memcpy(draw->vertex_buffers, buffer->vertex_buffers,
          draw->vertex_buffer_count * sizeof(draw->vertex_buffers[0]));
   memcpy(draw->push, buffer->push, sizeof(draw->push));
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdDraw(VkCommandBuffer _buffer, uint32_t vertexCount,
                 uint32_t instanceCount, uint32_t firstVertex,
                 uint32_t firstInstance)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, _buffer);
   loonggpu_record_draw(buffer, false, vertexCount, instanceCount, firstVertex,
                        0, firstInstance, 0);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdDrawMultiEXT(VkCommandBuffer _buffer, uint32_t drawCount,
                         const VkMultiDrawInfoEXT *pVertexInfo, uint32_t instanceCount,
                         uint32_t firstInstance, uint32_t stride)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, _buffer);
   uint32_t i = 0;
   vk_foreach_multi_draw(info, i, pVertexInfo, drawCount, stride) {
      loonggpu_record_draw(buffer, false, info->vertexCount, instanceCount,
                           info->firstVertex, 0, firstInstance, i);
   }
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdBindIndexBuffer2KHR(VkCommandBuffer _buffer, VkBuffer buffer,
                                VkDeviceSize offset, VkDeviceSize size,
                                VkIndexType indexType)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, cmd, _buffer);
   VK_FROM_HANDLE(loonggpu_buffer, index, buffer);

   if (indexType != VK_INDEX_TYPE_UINT16 && indexType != VK_INDEX_TYPE_UINT32 &&
       (indexType != VK_INDEX_TYPE_UINT8 || !cmd->vk.base.device->enabled_features.indexTypeUint8)) {
      cmd->draw_conflict = true;
      return;
   }

   const uint32_t stride = vk_index_type_to_bytes(indexType);

   if (offset % stride ||
       (index && (offset > index->size ||
                  (size != VK_WHOLE_SIZE && size > index->size - offset))) ||
       (!index && (!cmd->vk.base.device->enabled_features.maintenance6 ||
                   offset || size != VK_WHOLE_SIZE))) {
      cmd->draw_conflict = true;
      return;
   }

   cmd->index_buffer.buffer = index;
   cmd->index_buffer.offset = offset;
   cmd->index_buffer.size = !index ? 0 :
      size == VK_WHOLE_SIZE ? index->size - offset : size;
   cmd->index_buffer.type = indexType;
   vk_cmd_set_index_buffer_type(&cmd->vk, indexType);
   cmd->has_index_buffer = true;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdBindIndexBuffer(VkCommandBuffer commandBuffer, VkBuffer buffer,
                            VkDeviceSize offset, VkIndexType indexType)
{
   loonggpu_CmdBindIndexBuffer2KHR(commandBuffer, buffer, offset,
                                  VK_WHOLE_SIZE, indexType);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdDrawIndexed(VkCommandBuffer _buffer, uint32_t indexCount,
                        uint32_t instanceCount, uint32_t firstIndex,
                        int32_t vertexOffset, uint32_t firstInstance)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, _buffer);
   loonggpu_record_draw(buffer, true, indexCount, instanceCount, firstIndex,
                        vertexOffset, firstInstance, 0);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdDrawMultiIndexedEXT(VkCommandBuffer _buffer, uint32_t drawCount,
                                const VkMultiDrawIndexedInfoEXT *pIndexInfo,
                                uint32_t instanceCount, uint32_t firstInstance,
                                uint32_t stride, const int32_t *pVertexOffset)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, _buffer);
   uint32_t i = 0;
   vk_foreach_multi_draw_indexed(info, i, pIndexInfo, drawCount, stride) {
      int32_t offset = pVertexOffset ? *pVertexOffset : info->vertexOffset;
      loonggpu_record_draw(buffer, true, info->indexCount, instanceCount,
                           info->firstIndex, offset, firstInstance, i);
   }
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdSetEvent2(VkCommandBuffer commandBuffer, VkEvent _event,
                      const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, commandBuffer);
   VK_FROM_HANDLE(loonggpu_event, event, _event);
   loonggpu_record_dependency(buffer, LOONGGPU_RECORDED_SET_EVENT, event, pDependencyInfo);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdResetEvent2(VkCommandBuffer commandBuffer, VkEvent _event,
                        VkPipelineStageFlags2 stageMask)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, commandBuffer);
   VK_FROM_HANDLE(loonggpu_event, event, _event);
   struct loonggpu_recorded_command *record = loonggpu_cmd_append(buffer);
   if (!record)
      return;
   record->kind = LOONGGPU_RECORDED_RESET_EVENT;
   record->event = event;
   record->reset_stage_mask = stageMask;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdWaitEvents2(VkCommandBuffer commandBuffer, uint32_t eventCount,
                        const VkEvent *pEvents, const VkDependencyInfo *pDependencyInfos)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, commandBuffer);
   for (uint32_t i = 0; i < eventCount && buffer->vk.record_result == VK_SUCCESS; i++) {
      VK_FROM_HANDLE(loonggpu_event, event, pEvents[i]);
      loonggpu_record_dependency(buffer, LOONGGPU_RECORDED_WAIT_EVENT, event,
                                 &pDependencyInfos[i]);
   }
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdSetEvent(VkCommandBuffer commandBuffer, VkEvent event,
                     VkPipelineStageFlags stageMask)
{
   vk_common_CmdSetEvent(commandBuffer, event, stageMask);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdResetEvent(VkCommandBuffer commandBuffer, VkEvent event,
                       VkPipelineStageFlags stageMask)
{
   vk_common_CmdResetEvent(commandBuffer, event, stageMask);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdWaitEvents(VkCommandBuffer commandBuffer, uint32_t eventCount,
                       const VkEvent *pEvents,
                       VkPipelineStageFlags srcStageMask,
                       VkPipelineStageFlags dstStageMask,
                       uint32_t memoryBarrierCount,
                       const VkMemoryBarrier *pMemoryBarriers,
                       uint32_t bufferMemoryBarrierCount,
                       const VkBufferMemoryBarrier *pBufferMemoryBarriers,
                       uint32_t imageMemoryBarrierCount,
                       const VkImageMemoryBarrier *pImageMemoryBarriers)
{
   vk_common_CmdWaitEvents(commandBuffer, eventCount, pEvents, srcStageMask, dstStageMask,
      memoryBarrierCount, pMemoryBarriers, bufferMemoryBarrierCount, pBufferMemoryBarriers,
      imageMemoryBarrierCount, pImageMemoryBarriers);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdExecuteCommands(VkCommandBuffer _buffer, uint32_t commandBufferCount,
                            const VkCommandBuffer *pCommandBuffers)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, parent, _buffer);
   const bool nested = parent->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY;
   const struct vk_features *features = &parent->vk.base.device->enabled_features;
   if (nested && (!features->nestedCommandBuffer ||
                  (parent->inherits_rendering && !features->nestedCommandBufferRendering))) {
      parent->draw_conflict = true;
      return;
   }

   for (uint32_t i = 0; i < commandBufferCount; i++) {
      VK_FROM_HANDLE(loonggpu_cmd_buffer, secondary,
                     pCommandBuffers[i]);

      if (!secondary ||
          secondary->vk.level != VK_COMMAND_BUFFER_LEVEL_SECONDARY ||
          secondary->vk.state != MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE ||
          (nested && secondary->nesting_level >= LOONGGPU_MAX_COMMAND_BUFFER_NESTING_LEVEL)) {
         /* Executing anything but a complete secondary would read state the
          * application may still change. */
         parent->draw_conflict = true;
         return;
      }

      if (secondary->draw_conflict) {
         parent->draw_conflict = true;
         return;
      }

      if (secondary->transfer_conflict || secondary->descriptor_conflict ||
          (secondary->inherits_rendering && secondary->transfer_count)) {
         parent->transfer_conflict = true;
         return;
      }
      const bool render_pass = parent->inherits_rendering ?
         parent->inherits_render_pass : parent->vk.render_pass != NULL;
      const uint32_t subpass = parent->inherits_rendering ?
         parent->inherited_subpass : parent->vk.subpass_idx;
      if (secondary->inherits_rendering &&
          (!parent->rendering_active ||
           secondary->inherits_render_pass != render_pass ||
           (render_pass && secondary->inherited_subpass != subpass))) {
         parent->draw_conflict = true;
         return;
      }
      if (!loonggpu_cmd_buffer_reserve(parent, secondary->draw_count,
                                       secondary->transfer_count))
         return;
      const uint32_t transfer_base = parent->transfer_count;
      const uint32_t draw_base = parent->draw_count;
      for (uint32_t t = 0; t < secondary->transfer_count; t++) {
         struct loonggpu_transfer copy = secondary->transfers[t];
         if (copy.update_data) {
            copy.update_data = vk_alloc(&parent->vk.pool->alloc, copy.byte_count, 8,
                                       VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
            if (!copy.update_data) {
               vk_command_buffer_set_error(&parent->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
               return;
            }
            memcpy(copy.update_data, secondary->transfers[t].update_data, copy.byte_count);
         }
         parent->transfers[parent->transfer_count++] = copy;
      }
      for (uint32_t d = 0; d < secondary->draw_count; d++) {
         struct loonggpu_recorded_draw *draw = &parent->draws[parent->draw_count++];
         *draw = secondary->draws[d];
         draw->occlusion_query_active |= parent->occlusion_query_active;
         if (secondary->inherits_rendering && !parent->inherits_rendering)
            loonggpu_draw_set_attachments(draw, parent);
      }

      /* Attachment clears in a render-pass continuation become transfers or
       * draws here, at their original position relative to secondary draws. */
      for (const struct loonggpu_recorded_command *record = secondary->commands;
           record; record = record->next) {
         if (record->kind == LOONGGPU_RECORDED_CLEAR_ATTACHMENTS) {
            loonggpu_CmdClearAttachments(_buffer, 1, &record->clear.attachment,
                                          1, &record->clear.rect);
            continue;
         }
         const uint32_t transfers_before = secondary->inherits_rendering ?
            parent->transfer_count : transfer_base + record->transfers_before;
         struct loonggpu_recorded_command *copy =
            loonggpu_cmd_append_barriers(parent, record->barrier_count);
         if (!copy)
            return;
         memcpy(copy, record, sizeof(*record) +
                (size_t)record->barrier_count * sizeof(record->barriers[0]));
         copy->next = NULL;
         copy->transfers_before = transfers_before;
         if (copy->kind == LOONGGPU_RECORDED_DRAW)
            copy->draw_index += draw_base;
         if (secondary->inherits_rendering && !parent->inherits_rendering &&
             (copy->kind == LOONGGPU_RECORDED_BEGIN_QUERY ||
              copy->kind == LOONGGPU_RECORDED_END_QUERY ||
              copy->kind == LOONGGPU_RECORDED_WRITE_TIMESTAMP))
            copy->query.count = MAX2(util_bitcount(parent->render_view_mask), 1);
      }
      parent->has_query_ends |= secondary->has_query_ends;
      parent->nesting_level = MAX2(parent->nesting_level, secondary->nesting_level + 1);
   }
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdSetViewportWithCount(VkCommandBuffer commandBuffer,
                                 uint32_t viewportCount,
                                 const VkViewport *pViewports)
{
   loonggpu_CmdSetViewport(commandBuffer, 0, viewportCount, pViewports);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdSetScissorWithCount(VkCommandBuffer commandBuffer,
                                uint32_t scissorCount,
                                const VkRect2D *pScissors)
{
   loonggpu_CmdSetScissor(commandBuffer, 0, scissorCount, pScissors);
}

static const VkImageAspectFlagBits rendering_depth_stencil_aspects[] = {
   VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT,
};

static VkRect2D
loonggpu_device_render_area(const void *next, VkRect2D render_area)
{
   const VkDeviceGroupRenderPassBeginInfo *group =
      vk_find_struct_const(next, DEVICE_GROUP_RENDER_PASS_BEGIN_INFO);
   return group && group->deviceRenderAreaCount ? group->pDeviceRenderAreas[0] : render_area;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdBeginRenderPass2(VkCommandBuffer commandBuffer, const VkRenderPassBeginInfo *pRenderPassBegin,
                             const VkSubpassBeginInfo *pSubpassBeginInfo)
{
   VkRenderPassBeginInfo begin = *pRenderPassBegin;
   begin.renderArea = loonggpu_device_render_area(begin.pNext, begin.renderArea);
   vk_common_CmdBeginRenderPass2(commandBuffer, &begin, pSubpassBeginInfo);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdBeginRendering(VkCommandBuffer _buffer,
                           const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, _buffer);

   if (buffer->rendering_active) {
      /* Beginning a second scope without closing the first would silently
       * move the recorded draws to other attachments. */
      buffer->draw_conflict = true;
      return;
   }

   if (pRenderingInfo->colorAttachmentCount > LOONGGPU_MAX_COLOR_ATTACHMENTS) {
      buffer->draw_conflict = true;
      return;
   }

   if (getenv("LOONGVK_TRACE_ABI"))
      fprintf(stderr, "begin-rendering: colors=%u pColor=%p\n",
              pRenderingInfo->colorAttachmentCount,
              (const void *)pRenderingInfo->pColorAttachments);
   buffer->rendering_active = true;
   buffer->rendering_suspending = (pRenderingInfo->flags & VK_RENDERING_SUSPENDING_BIT) != 0;
   const bool resuming = (pRenderingInfo->flags & VK_RENDERING_RESUMING_BIT) != 0;
   buffer->render_area = loonggpu_device_render_area(pRenderingInfo->pNext, pRenderingInfo->renderArea);
   buffer->render_layer_count = pRenderingInfo->layerCount;
   buffer->render_view_mask = pRenderingInfo->viewMask;
   buffer->color_attachment_count = 0;
   buffer->load_clears.eligible = !resuming && !buffer->rendering_suspending &&
      buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   buffer->load_clears.before = buffer->commands_tail;
   buffer->load_clears.draws_before = buffer->draw_count;
   buffer->load_clears.transfers_before = buffer->transfer_count;

   for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount && i < 8; i++) {
      const VkRenderingAttachmentInfo *attachment =
         &pRenderingInfo->pColorAttachments[i];

      /* A clear-only attachment may leave imageView null once the unused
       * attachment feature is enabled; never dereference it blind. */
      buffer->color_attachments[i] = attachment->imageView ?
         loonggpu_image_view_from_handle(attachment->imageView) : NULL;
      buffer->color_attachment_layouts[i] = attachment->imageLayout;
      buffer->color_resolves[i] = attachment->resolveMode != VK_RESOLVE_MODE_NONE ?
         loonggpu_image_view_from_handle(attachment->resolveImageView) : NULL;

      buffer->color_attachment_count = i + 1;
   }

   /* Host clears are recorded at this scope boundary. The queue splits the
    * draw stream here and completes prior GPU work before taking CPU leases. */
   for (uint32_t i = 0; i < buffer->color_attachment_count; i++) {
      const VkRenderingAttachmentInfo *attachment =
         &pRenderingInfo->pColorAttachments[i];
      const struct loonggpu_image_view *view = buffer->color_attachments[i];
      struct loonggpu_image *image;

      if (resuming || attachment->loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR || !view)
         continue;

      if (attachment->storeOp != VK_ATTACHMENT_STORE_OP_DONT_CARE ||
          attachment->resolveMode != VK_RESOLVE_MODE_NONE)
         buffer->load_clears.eligible = false;
      image = view->image;

      /*
       * Images without a host mapping cannot take the CPU clear fallback.  A
       * swapchain image owns its BO instead of a bound memory object, so the
       * gate has to ask the transfer path (which knows both shapes); asking
       * only about memory->map silently skipped the clear and the scanout kept
       * whatever the allocation held.
       */
      if (!image || !loonggpu_transfer_image_mapped(image))
         continue;

      if (getenv("LOONGVK_TRACE_ABI"))
         fprintf(stderr, "begin-rendering: clear image=%p map=%p\n",
                 (void *)image, image->memory ? image->memory->map : NULL);
      u_foreach_bit(layer, buffer->render_view_mask ? buffer->render_view_mask : 1) {
         if (!loonggpu_cmd_record_clear(buffer, view, layer,
                                       buffer->render_view_mask ? 1 : buffer->render_layer_count,
                                       buffer->render_area.offset.x, buffer->render_area.offset.y,
                                       buffer->render_area.extent.width, buffer->render_area.extent.height,
                                       &attachment->clearValue.color))
            buffer->draw_conflict = true;
      }
   }

   const VkRenderingAttachmentInfo *depth_stencil[] = {
      pRenderingInfo->pDepthAttachment, pRenderingInfo->pStencilAttachment,
   };
   buffer->depth_attachment = NULL;
   buffer->depth_stencil_aspects = 0;
   VkImageAspectFlags clear_aspects = 0, discard_aspects = 0;
   VkClearDepthStencilValue clear = {0};

   for (unsigned i = 0; i < ARRAY_SIZE(depth_stencil); i++) {
      const VkRenderingAttachmentInfo *attachment = depth_stencil[i];
      const VkImageAspectFlagBits aspect = rendering_depth_stencil_aspects[i];
      buffer->depth_stencil_resolves[i].view = NULL;
      if (!attachment || !attachment->imageView)
         continue;

      /* Vulkan requires both aspects to use the same view when both are bound. */
      struct loonggpu_image_view *view =
         loonggpu_image_view_from_handle(attachment->imageView);
      buffer->depth_attachment = view;
      buffer->depth_stencil_aspects |= aspect;
      if (attachment->resolveMode != VK_RESOLVE_MODE_NONE) {
         buffer->depth_stencil_resolves[i].view =
            loonggpu_image_view_from_handle(attachment->resolveImageView);
         buffer->depth_stencil_resolves[i].mode = attachment->resolveMode;
      }
      if (attachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         if (attachment->storeOp != VK_ATTACHMENT_STORE_OP_DONT_CARE ||
             attachment->resolveMode != VK_RESOLVE_MODE_NONE)
            buffer->load_clears.eligible = false;
         clear_aspects |= aspect;
         if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT)
            clear.depth = attachment->clearValue.depthStencil.depth;
         else
            clear.stencil = attachment->clearValue.depthStencil.stencil;
      } else if (attachment->loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
         discard_aspects |= aspect;
      }
   }

   struct loonggpu_image_view *view = buffer->depth_attachment;
   if (resuming || !clear_aspects) {
      buffer->load_clears.after = buffer->commands_tail;
      buffer->load_clears.transfers_after = buffer->transfer_count;
      return;
   }

   /* Clearing both packed aspects together lets the transfer path fill a
    * whole depth surface without preserving any bytes from the old one; the
    * depth unit takes the shapes it cannot, including unmapped surfaces. */
   const VkRect2D area = buffer->render_area;
   const uint32_t layers = buffer->render_view_mask ? 1 : buffer->render_layer_count;
   u_foreach_bit(layer, buffer->render_view_mask ? buffer->render_view_mask : 1) {
      const bool on_gpu = loonggpu_cmd_try_depth_stencil_clear_gpu(
             buffer, view->image, view->vk.base_mip_level, view->vk.base_array_layer + layer,
             layers, area.offset.x, area.offset.y, area.extent.width, area.extent.height,
             clear_aspects | discard_aspects, clear, false);
      loonggpu_depth_clear_trace(clear_aspects | discard_aspects, view->vk.base_mip_level,
                                 area.extent.width, area.extent.height, on_gpu);
      if (on_gpu)
         continue;
      /* A surface without a host mapping has no fallback, as before. */
      if (!loonggpu_transfer_image_mapped(view->image))
         continue;
      if (!loonggpu_cmd_record_depth_stencil_clear(
             buffer, view->image, view->vk.base_mip_level, view->vk.base_array_layer + layer,
             layers, area.offset.x, area.offset.y, area.extent.width, area.extent.height,
             clear_aspects | discard_aspects, clear))
         buffer->draw_conflict = true;
   }
   buffer->load_clears.after = buffer->commands_tail;
   buffer->load_clears.transfers_after = buffer->transfer_count;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdEndRendering(VkCommandBuffer _buffer)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, _buffer);

   /* With no intervening command, the only writes here are the initial
    * clears. Their views remain owned by the command buffer until reset. */
   if (buffer->load_clears.eligible &&
       buffer->commands_tail == buffer->load_clears.after &&
       buffer->transfer_count == buffer->load_clears.transfers_after) {
      struct loonggpu_recorded_command *tail = buffer->load_clears.before;
      struct loonggpu_recorded_command **link = tail ? &tail->next : &buffer->commands;
      while (*link) {
         struct loonggpu_recorded_command *record = *link;
         *link = record->next;
         vk_free(&buffer->vk.pool->alloc, record);
      }
      buffer->commands_tail = tail;
      buffer->draw_count = buffer->load_clears.draws_before;
      buffer->transfer_count = buffer->load_clears.transfers_before;
   }
   buffer->load_clears.eligible = false;
   /*
    * Each draw snapshots the scope's state when it is recorded, so closing the
    * scope may clear it; a following begin starts a new one.
    */
   buffer->rendering_active = false;
   const bool resolves = !buffer->rendering_suspending;
   buffer->rendering_suspending = false;
   for (uint32_t i = 0; resolves && i < buffer->color_attachment_count; i++) {
      const struct loonggpu_image_view *src = buffer->color_attachments[i];
      const struct loonggpu_image_view *dst = buffer->color_resolves[i];
      if (!src || !dst)
         continue;
      if (!loonggpu_cmd_append_query(buffer, LOONGGPU_RECORDED_BARRIER))
         break;
      const VkRect2D area = buffer->render_area;
      const uint32_t layers = buffer->render_view_mask ? 1 : buffer->render_layer_count;
      u_foreach_bit(layer, buffer->render_view_mask ? buffer->render_view_mask : 1) {
         const VkImageResolve region = {
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, src->vk.base_mip_level,
                               src->vk.base_array_layer + layer, layers},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst->vk.base_mip_level,
                               dst->vk.base_array_layer + layer, layers},
            .srcOffset = {area.offset.x, area.offset.y, 0},
            .dstOffset = {area.offset.x, area.offset.y, 0},
            .extent = {area.extent.width, area.extent.height, 1},
         };
         VkResult result = loonggpu_cmd_resolve_color(buffer, src->image, dst->image,
                                                     src->vk.format, dst->vk.format, &region);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&buffer->vk, result);
            break;
         }
      }
   }
   const uint32_t layers = buffer->render_view_mask ? 1 : buffer->render_layer_count;
   for (unsigned i = 0; resolves && i < ARRAY_SIZE(buffer->depth_stencil_resolves); i++) {
      const struct loonggpu_image_view *dst = buffer->depth_stencil_resolves[i].view;
      if (!dst)
         continue;
      if (!loonggpu_cmd_append_query(buffer, LOONGGPU_RECORDED_BARRIER))
         break;
      u_foreach_bit(layer, buffer->render_view_mask ? buffer->render_view_mask : 1) {
         loonggpu_cmd_resolve_depth_stencil(buffer, buffer->depth_attachment, dst,
                                           rendering_depth_stencil_aspects[i],
                                           buffer->depth_stencil_resolves[i].mode,
                                           buffer->render_area, layer, layers);
      }
   }
   buffer->color_attachment_count = 0;
   buffer->depth_attachment = NULL;
   buffer->depth_stencil_aspects = 0;
   buffer->render_layer_count = 0;
   buffer->render_view_mask = 0;
}

/* Each draw snapshots the current dynamic state for queue submission. */
VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdSetBlendConstants(VkCommandBuffer _buffer, const float blendConstants[4])
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, _buffer);

   if (!buffer || !blendConstants)
      return;

   memcpy(buffer->blend_constants, blendConstants,
          sizeof(buffer->blend_constants));
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdSetLineWidth(VkCommandBuffer _buffer, float lineWidth)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, _buffer);

   if (!buffer)
      return;

   buffer->line_width = lineWidth;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdSetDepthBounds(VkCommandBuffer _buffer, float minDepthBounds,
                           float maxDepthBounds)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, _buffer);

   if (!buffer)
      return;

   buffer->depth_bounds_min = minDepthBounds;
   buffer->depth_bounds_max = maxDepthBounds;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdSetViewport(VkCommandBuffer _buffer, uint32_t firstViewport,
                        uint32_t viewportCount, const VkViewport *pViewports)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, _buffer);

   if (!viewportCount)
      return;

   if (firstViewport || viewportCount > 1) {
      /* The state block carries one viewport; taking the first of several
       * would silently render into part of the frame. */
      buffer->draw_conflict = true;
      return;
   }

   buffer->viewport = pViewports[0];
   buffer->has_viewport = true;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_CmdSetScissor(VkCommandBuffer _buffer, uint32_t firstScissor,
                       uint32_t scissorCount, const VkRect2D *pScissors)
{
   VK_FROM_HANDLE(loonggpu_cmd_buffer, buffer, _buffer);

   if (!scissorCount)
      return;

   if (firstScissor || scissorCount > 1) {
      buffer->draw_conflict = true;
      return;
   }

   buffer->scissor = pScissors[0];
   buffer->has_scissor = true;
}
