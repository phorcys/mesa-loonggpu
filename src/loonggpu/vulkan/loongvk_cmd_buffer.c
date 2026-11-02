/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loongvk_private.h"

#include "loongvk_entrypoints.h"

#include "vk_command_pool.h"
#include "vk_common_entrypoints.h"

struct loongvk_command *
loongvk_cmd_alloc_size(struct loongvk_cmd_buffer *cmd,
                       enum loongvk_command_type type, size_t extra_size)
{
   if (extra_size > SIZE_MAX - sizeof(struct loongvk_command)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return NULL;
   }

   struct loongvk_command *command =
      vk_zalloc(&cmd->vk.pool->alloc, sizeof(*command) + extra_size, 8,
                VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!command) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return NULL;
   }

   command->type = type;
   list_addtail(&command->link, &cmd->commands);
   return command;
}

struct loongvk_command *
loongvk_cmd_alloc(struct loongvk_cmd_buffer *cmd,
                  enum loongvk_command_type type)
{
   return loongvk_cmd_alloc_size(cmd, type, 0);
}

/* Release the object borrows a recorded draw command holds (pipeline
 * shaders, bound vertex/index/conditional buffers, indirect buffers and count
 * buffers).  Must pair one-for-one with loongvk_draw_borrow. */
static void
loongvk_cmd_buffer_release_draw(struct loongvk_device *device,
                                struct loongvk_draw_command *draw)
{
   for (unsigned i = 0; i < 3; i++) {
      if (draw->borrow_shaders[i])
         loongvk_shader_unref(device, draw->borrow_shaders[i]);
   }
   for (uint32_t i = 0; i < draw->borrow_buffer_count; i++) {
      struct loongvk_buffer *buffer = draw->borrow_buffers[i];
      if (buffer && buffer->binding.memory)
         loongvk_memory_unref(device, buffer->binding.memory);
      loongvk_buffer_unref(device, buffer);
   }
}

static void
loongvk_cmd_buffer_free_commands(struct loongvk_cmd_buffer *cmd)
{
   struct loongvk_device *device = container_of(
      cmd->vk.base.device, struct loongvk_device, vk);
   list_for_each_entry_safe(struct loongvk_command, command,
                            &cmd->commands, link) {
      if (command->type == LOONGVK_COMMAND_DRAW)
         loongvk_cmd_buffer_release_draw(device, &command->draw);
      else if (command->type == LOONGVK_COMMAND_DRAW_INDIRECT)
         loongvk_cmd_buffer_release_draw(device,
                                         &command->draw_indirect.draw);
      else if (command->type == LOONGVK_COMMAND_DISPATCH) {
         /* Release the borrowed compute shader so destroying the pipeline
          * after recording cannot leak it. */
         if (command->dispatch.borrow_shader)
            loongvk_shader_unref(device, command->dispatch.borrow_shader);
      } else if (command->type == LOONGVK_COMMAND_DISPATCH_INDIRECT) {
         if (command->dispatch_indirect.borrow_shader)
            loongvk_shader_unref(device,
                                 command->dispatch_indirect.borrow_shader);
         /* Release the borrowed indirect buffer (and its memory) so destroying
          * the VkBuffer between record and submit cannot leak it; pairs with
          * the refs loongvk_indirect_dispatch_resolve takes. */
         if (command->dispatch_indirect.borrow_buffer) {
            if (command->dispatch_indirect.borrow_buffer->binding.memory)
               loongvk_memory_unref(
                  device,
                  command->dispatch_indirect.borrow_buffer->binding.memory);
            loongvk_buffer_unref(device,
                                 command->dispatch_indirect.borrow_buffer);
         }
      }
      list_del(&command->link);
      vk_free(&cmd->vk.pool->alloc, command);
   }
   /* The snapshot uploads the recorded draws borrowed: one per source code
    * object, owned here so the borrow never has to guess when the shader
    * object dies. */
   for (unsigned i = 0; i < cmd->shader_upload_count; i++) {
      if (cmd->shader_uploads[i].valid)
         loong_shader_upload_destroy(device->ws, &cmd->shader_uploads[i].upload);
      memset(&cmd->shader_uploads[i], 0, sizeof(cmd->shader_uploads[i]));
   }
   cmd->shader_upload_count = 0;
}

static void
loongvk_cmd_buffer_destroy(struct vk_command_buffer *vk_cmd)
{
   struct loongvk_cmd_buffer *cmd =
      container_of(vk_cmd, struct loongvk_cmd_buffer, vk);
   loongvk_cmd_buffer_free_commands(cmd);
   loongvk_cmd_buffer_free_push_descriptors(cmd);
   vk_command_buffer_finish(vk_cmd);
   vk_free(&vk_cmd->pool->alloc, cmd);
}

static VkResult
loongvk_cmd_buffer_create(struct vk_command_pool *pool,
                          VkCommandBufferLevel level,
                          struct vk_command_buffer **cmd_out)
{
   struct loongvk_device *device =
      container_of(pool->base.device, struct loongvk_device, vk);
   struct loongvk_cmd_buffer *cmd =
      vk_zalloc(&pool->alloc, sizeof(*cmd), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!cmd)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = vk_command_buffer_init_with_params(
      &cmd->vk,
      &(struct vk_command_buffer_init_params) {
         .pool = pool,
         .ops = &loongvk_cmd_buffer_ops,
         .level = level,
         .needs_cmd_queue = level == VK_COMMAND_BUFFER_LEVEL_SECONDARY,
      });
   if (result != VK_SUCCESS) {
      vk_free(&pool->alloc, cmd);
      return result;
   }

   list_inithead(&cmd->commands);
   list_inithead(&cmd->push_descriptor_sets);
   cmd->vk.dynamic_graphics_state.vi = &cmd->dynamic_vi;
   cmd->vk.dynamic_graphics_state.ms.sample_locations =
      &cmd->dynamic_sample_locations;

   *cmd_out = &cmd->vk;
   return VK_SUCCESS;
}

static void
loongvk_cmd_buffer_reset(struct vk_command_buffer *vk_cmd,
                         VkCommandBufferResetFlags flags)
{
   struct loongvk_cmd_buffer *cmd =
      container_of(vk_cmd, struct loongvk_cmd_buffer, vk);
   loongvk_cmd_buffer_free_commands(cmd);
   loongvk_cmd_buffer_free_push_descriptors(cmd);
   memset(cmd->shaders, 0, sizeof(cmd->shaders));
   memset(&cmd->state, 0, sizeof(cmd->state));
   vk_command_buffer_reset(vk_cmd);
}

const struct vk_command_buffer_ops loongvk_cmd_buffer_ops = {
   .create = loongvk_cmd_buffer_create,
   .reset = loongvk_cmd_buffer_reset,
   .destroy = loongvk_cmd_buffer_destroy,
};

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_CreateCommandPool(VkDevice device_handle,
                          const VkCommandPoolCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkCommandPool *pCommandPool)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   if (pCreateInfo->flags & VK_COMMAND_POOL_CREATE_PROTECTED_BIT) {
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
   }

   return vk_common_CreateCommandPool(device_handle, pCreateInfo, pAllocator,
                                      pCommandPool);
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                           const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   vk_command_buffer_begin(&cmd->vk, pBeginInfo);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   return vk_command_buffer_end(&cmd->vk);
}

static void
loongvk_cmd_pipeline_barrier2(VkCommandBuffer commandBuffer,
                              const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   if (!pDependencyInfo) {
      (LOONGVK_UNSUPPORTED_MARK(), vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT));
      return;
   }

   /*
    * The barrier is recorded but emits nothing: its executor,
    * cs_emit_barrier_locked() (loongvk_compute.c), returns VK_SUCCESS without
    * writing a stream.  Visibility across submissions comes from the
    * CINV(0xf)+WBDBAR tail that every dispatch stream ends with; per-scope
    * barriers are not implemented.
    */
   struct loongvk_command *command =
      loongvk_cmd_alloc(cmd, LOONGVK_COMMAND_PIPELINE_BARRIER);
   if (!command)
      return;

   command->barrier.memory =
      pDependencyInfo->memoryBarrierCount > 0 ||
      pDependencyInfo->bufferMemoryBarrierCount > 0 ||
      pDependencyInfo->imageMemoryBarrierCount > 0;
   /* The stage masks live in the individual barriers rather than at the
    * dependency level, so take the first one present purely for diagnosis. */
   const bool has_memory_barrier = pDependencyInfo->memoryBarrierCount > 0 &&
                                  pDependencyInfo->pMemoryBarriers != NULL;
   command->barrier.src_stage_mask =
      has_memory_barrier ? pDependencyInfo->pMemoryBarriers[0].srcStageMask : 0;
   command->barrier.dst_stage_mask =
      has_memory_barrier ? pDependencyInfo->pMemoryBarriers[0].dstStageMask : 0;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdPipelineBarrier(
   VkCommandBuffer commandBuffer, VkPipelineStageFlags srcStageMask,
   VkPipelineStageFlags dstStageMask, VkDependencyFlags dependencyFlags,
   uint32_t memoryBarrierCount, const VkMemoryBarrier *pMemoryBarriers,
   uint32_t bufferMemoryBarrierCount,
   const VkBufferMemoryBarrier *pBufferMemoryBarriers,
   uint32_t imageMemoryBarrierCount,
   const VkImageMemoryBarrier *pImageMemoryBarriers)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);

   /* The Vulkan 1.0 entry point records the same command as the 2 form but
    * must convert the barriers rather than reinterpret them: VkMemoryBarrier
    * carries access masks only (the stages come from the call) and is not the
    * same size as VkMemoryBarrier2, and the buffer and image arrays carry
    * layout transitions the conversion has to preserve.  A NULL array with a
    * non-zero count drops that one list instead of failing the command
    * buffer. */
   if (memoryBarrierCount && !pMemoryBarriers)
      memoryBarrierCount = 0;
   if (bufferMemoryBarrierCount && !pBufferMemoryBarriers)
      bufferMemoryBarrierCount = 0;
   if (imageMemoryBarrierCount && !pImageMemoryBarriers)
      imageMemoryBarrierCount = 0;

   VkMemoryBarrier2 *memory = NULL;
   VkBufferMemoryBarrier2 *buffer = NULL;
   VkImageMemoryBarrier2 *image = NULL;

   if (memoryBarrierCount) {
      memory = calloc(memoryBarrierCount, sizeof(*memory));
      if (!memory) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
      for (uint32_t i = 0; i < memoryBarrierCount; ++i) {
         memory[i] = (VkMemoryBarrier2) {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = (VkPipelineStageFlags2)srcStageMask,
            .srcAccessMask = (VkAccessFlags2)pMemoryBarriers[i].srcAccessMask,
            .dstStageMask = (VkPipelineStageFlags2)dstStageMask,
            .dstAccessMask = (VkAccessFlags2)pMemoryBarriers[i].dstAccessMask,
         };
      }
   }
   if (bufferMemoryBarrierCount) {
      buffer = calloc(bufferMemoryBarrierCount, sizeof(*buffer));
      if (!buffer) {
         free(memory);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
      for (uint32_t i = 0; i < bufferMemoryBarrierCount; ++i) {
         const VkBufferMemoryBarrier *in = &pBufferMemoryBarriers[i];
         buffer[i] = (VkBufferMemoryBarrier2) {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = (VkPipelineStageFlags2)srcStageMask,
            .srcAccessMask = (VkAccessFlags2)in->srcAccessMask,
            .dstStageMask = (VkPipelineStageFlags2)dstStageMask,
            .dstAccessMask = (VkAccessFlags2)in->dstAccessMask,
            .srcQueueFamilyIndex = in->srcQueueFamilyIndex,
            .dstQueueFamilyIndex = in->dstQueueFamilyIndex,
            .buffer = in->buffer,
            .offset = in->offset,
            .size = in->size,
         };
      }
   }
   if (imageMemoryBarrierCount) {
      image = calloc(imageMemoryBarrierCount, sizeof(*image));
      if (!image) {
         free(memory);
         free(buffer);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
      for (uint32_t i = 0; i < imageMemoryBarrierCount; ++i) {
         const VkImageMemoryBarrier *in = &pImageMemoryBarriers[i];
         image[i] = (VkImageMemoryBarrier2) {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = (VkPipelineStageFlags2)srcStageMask,
            .srcAccessMask = (VkAccessFlags2)in->srcAccessMask,
            .dstStageMask = (VkPipelineStageFlags2)dstStageMask,
            .dstAccessMask = (VkAccessFlags2)in->dstAccessMask,
            .oldLayout = in->oldLayout,
            .newLayout = in->newLayout,
            .srcQueueFamilyIndex = in->srcQueueFamilyIndex,
            .dstQueueFamilyIndex = in->dstQueueFamilyIndex,
            .image = in->image,
            .subresourceRange = in->subresourceRange,
         };
      }
   }

   if (getenv("LOONGVK_LOG_DRAWS")) {
      /* Print-only: one line per barrier, for pairing with the draw trace. */
      fprintf(stderr,
              "BARRIER srcStage=0x%llx dstStage=0x%llx flags=0x%x mem=%u buf=%u"
              " img=%u",
              (unsigned long long)srcStageMask,
              (unsigned long long)dstStageMask,
              (unsigned)dependencyFlags, memoryBarrierCount,
              bufferMemoryBarrierCount, imageMemoryBarrierCount);
      for (uint32_t i = 0; i < imageMemoryBarrierCount; ++i)
         fprintf(stderr,
                 " [img%u %d->%d srcAcc=0x%llx dstAcc=0x%llx aspect=0x%x"
                 " baseLayer=%u layers=%u]",
                 i, (int)pImageMemoryBarriers[i].oldLayout,
                 (int)pImageMemoryBarriers[i].newLayout,
                 (unsigned long long)pImageMemoryBarriers[i].srcAccessMask,
                 (unsigned long long)pImageMemoryBarriers[i].dstAccessMask,
                 (unsigned)pImageMemoryBarriers[i].subresourceRange.aspectMask,
                 pImageMemoryBarriers[i].subresourceRange.baseArrayLayer,
                 pImageMemoryBarriers[i].subresourceRange.layerCount);
      fprintf(stderr, "\n");
      fflush(stderr);
   }

   const VkDependencyInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = dependencyFlags,
      .memoryBarrierCount = memoryBarrierCount,
      .pMemoryBarriers = memory,
      .bufferMemoryBarrierCount = bufferMemoryBarrierCount,
      .pBufferMemoryBarriers = buffer,
      .imageMemoryBarrierCount = imageMemoryBarrierCount,
      .pImageMemoryBarriers = image,
   };
   loongvk_cmd_pipeline_barrier2(commandBuffer, &info);

   free(memory);
   free(buffer);
   free(image);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdPipelineBarrier2KHR(VkCommandBuffer commandBuffer,
                               const VkDependencyInfo *pDependencyInfo)
{
   loongvk_cmd_pipeline_barrier2(commandBuffer, pDependencyInfo);
}
