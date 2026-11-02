/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loongvk_private.h"

#include "loongvk_entrypoints.h"

#include "vk_log.h"

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_CreateEvent(VkDevice device_handle,
                    const VkEventCreateInfo *pCreateInfo,
                    const VkAllocationCallbacks *pAllocator,
                    VkEvent *pEvent)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   if (pCreateInfo->flags)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   struct loongvk_event *event =
      vk_object_zalloc(&device->vk, pAllocator, sizeof(*event),
                       VK_OBJECT_TYPE_EVENT);
   if (!event)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   atomic_init(&event->status, VK_EVENT_RESET);
   *pEvent = loongvk_event_to_handle(event);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_DestroyEvent(VkDevice device_handle, VkEvent event_handle,
                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_event, event, event_handle);
   if (event)
      vk_object_free(&device->vk, pAllocator, event);
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_GetEventStatus(VkDevice device_handle, VkEvent event_handle)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_event, event, event_handle);
   if (!event)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   return atomic_load_explicit(&event->status, memory_order_acquire);
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_SetEvent(VkDevice device_handle, VkEvent event_handle)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_event, event, event_handle);
   if (!event)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   atomic_store_explicit(&event->status, VK_EVENT_SET, memory_order_release);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_ResetEvent(VkDevice device_handle, VkEvent event_handle)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_event, event, event_handle);
   if (!event)
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   atomic_store_explicit(&event->status, VK_EVENT_RESET, memory_order_release);
   return VK_SUCCESS;
}

static bool
loongvk_event_command_valid(struct loongvk_cmd_buffer *cmd,
                            struct loongvk_event *event)
{
   if (cmd->state.render.active || !event) {
      (LOONGVK_UNSUPPORTED_MARK(), vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT));
      return false;
   }
   return true;
}

static void
loongvk_record_event_command(VkCommandBuffer commandBuffer, VkEvent event_handle,
                             enum loongvk_command_type type)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_event, event, event_handle);
   if (!loongvk_event_command_valid(cmd, event))
      return;

   struct loongvk_command *command = loongvk_cmd_alloc(cmd, type);
   if (!command)
      return;
   command->event.event = event;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdSetEvent(VkCommandBuffer commandBuffer, VkEvent event,
                    VkPipelineStageFlags stageMask)
{
   (void)stageMask;
   loongvk_record_event_command(commandBuffer, event,
                                LOONGVK_COMMAND_SET_EVENT);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdResetEvent(VkCommandBuffer commandBuffer, VkEvent event,
                      VkPipelineStageFlags stageMask)
{
   (void)stageMask;
   loongvk_record_event_command(commandBuffer, event,
                                LOONGVK_COMMAND_RESET_EVENT);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdWaitEvents(
   VkCommandBuffer commandBuffer, uint32_t eventCount, const VkEvent *pEvents,
   VkPipelineStageFlags srcStageMask, VkPipelineStageFlags dstStageMask,
   uint32_t memoryBarrierCount, const VkMemoryBarrier *pMemoryBarriers,
   uint32_t bufferMemoryBarrierCount,
   const VkBufferMemoryBarrier *pBufferMemoryBarriers,
   uint32_t imageMemoryBarrierCount,
   const VkImageMemoryBarrier *pImageMemoryBarriers)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   if ((eventCount && !pEvents) ||
       (memoryBarrierCount && !pMemoryBarriers) ||
       (bufferMemoryBarrierCount && !pBufferMemoryBarriers) ||
       (imageMemoryBarrierCount && !pImageMemoryBarriers)) {
      (LOONGVK_UNSUPPORTED_MARK(), vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT));
      return;
   }
   (void)srcStageMask;
   (void)dstStageMask;
   for (uint32_t i = 0; i < eventCount; i++) {
      VK_FROM_HANDLE(loongvk_event, event, pEvents[i]);
      if (!loongvk_event_command_valid(cmd, event))
         return;
      struct loongvk_command *command =
         loongvk_cmd_alloc(cmd, LOONGVK_COMMAND_WAIT_EVENT);
      if (!command)
         return;
      command->event.event = event;
   }
}

static void
loongvk_cmd_set_event2(VkCommandBuffer commandBuffer, VkEvent event,
                       const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   if (!pDependencyInfo) {
      (LOONGVK_UNSUPPORTED_MARK(), vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT));
      return;
   }
   loongvk_record_event_command(commandBuffer, event, LOONGVK_COMMAND_SET_EVENT);
}

static void
loongvk_cmd_reset_event2(VkCommandBuffer commandBuffer, VkEvent event,
                         VkPipelineStageFlags2 stageMask)
{
   loongvk_record_event_command(commandBuffer, event,
                                 LOONGVK_COMMAND_RESET_EVENT);
}

static void
loongvk_cmd_wait_events2(VkCommandBuffer commandBuffer, uint32_t eventCount,
                         const VkEvent *pEvents,
                         const VkDependencyInfo *pDependencyInfos)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   if (cmd->state.render.active || (eventCount && (!pEvents || !pDependencyInfos))) {
      (LOONGVK_UNSUPPORTED_MARK(), vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT));
      return;
   }

   for (uint32_t i = 0; i < eventCount; i++) {
      VK_FROM_HANDLE(loongvk_event, event, pEvents[i]);
      if (!loongvk_event_command_valid(cmd, event))
         return;
      struct loongvk_command *command =
         loongvk_cmd_alloc(cmd, LOONGVK_COMMAND_WAIT_EVENT);
      if (!command)
         return;
      command->event.event = event;
   }
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdSetEvent2KHR(VkCommandBuffer commandBuffer, VkEvent event,
                        const VkDependencyInfo *pDependencyInfo)
{
   loongvk_cmd_set_event2(commandBuffer, event, pDependencyInfo);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdResetEvent2KHR(VkCommandBuffer commandBuffer, VkEvent event,
                          VkPipelineStageFlags2 stageMask)
{
   loongvk_cmd_reset_event2(commandBuffer, event, stageMask);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdWaitEvents2KHR(VkCommandBuffer commandBuffer, uint32_t eventCount,
                          const VkEvent *pEvents,
                          const VkDependencyInfo *pDependencyInfos)
{
   loongvk_cmd_wait_events2(commandBuffer, eventCount, pEvents,
                            pDependencyInfos);
}
