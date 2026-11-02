/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_debug.h"
#include "loongvk_private.h"
#include "loonggpu/vulkan/loongvk_errors.h"
#include "util/os_time.h"

#include "loongvk_entrypoints.h"

#include "vk_cmd_enqueue_entrypoints.h"
#include "vk_common_entrypoints.h"
#include "vk_drm_syncobj.h"
#include "vk_log.h"
#include "vk_sync_dummy.h"

#include "util/set.h"
#include "util/stack_array.h"

#include <errno.h>
#include <string.h>

/* LOONGVK_TRACE_SUBMIT diagnostic: dump the sync lists a vkQueueSubmit hands
 * to the driver, together with the path the submit takes.  Both the async and
 * the synchronous path must end up signaling exactly these syncs; the trace is
 * what makes a lost signal (semaphore waits forever) visible without a
 * debugger. */
static void
loongvk_trace_submit_syncs(const char *path,
                           const struct vk_queue_submit *submit)
{
   if (!lco_env_flag("LOONGVK_TRACE_SUBMIT"))
      return;

   fprintf(stderr, "loongvk[submit]: %s wait=%u signal=%u cbs=%u\n", path,
           submit->wait_count, submit->signal_count,
           submit->command_buffer_count);

   for (uint32_t i = 0; i < submit->wait_count; i++) {
      const struct vk_sync *sync = submit->waits[i].sync;
      struct vk_drm_syncobj *sobj = vk_sync_as_drm_syncobj(sync);
      fprintf(stderr,
              "loongvk[submit]:   wait[%u] type=%s handle=%u point=%llu\n", i,
              (sync->flags & VK_SYNC_IS_TIMELINE) ? "timeline" : "binary",
              sobj ? sobj->syncobj : 0,
              (unsigned long long)submit->waits[i].wait_value);
   }
   for (uint32_t i = 0; i < submit->signal_count; i++) {
      const struct vk_sync *sync = submit->signals[i].sync;
      struct vk_drm_syncobj *sobj = vk_sync_as_drm_syncobj(sync);
      fprintf(stderr,
              "loongvk[submit]:   signal[%u] type=%s handle=%u point=%llu\n", i,
              (sync->flags & VK_SYNC_IS_TIMELINE) ? "timeline" : "binary",
              sobj ? sobj->syncobj : 0,
              (unsigned long long)submit->signals[i].signal_value);
   }
}

static bool
loongvk_syncs_are_direct_drm(uint32_t wait_count,
                             const struct vk_sync_wait *waits,
                             uint32_t signal_count,
                             const struct vk_sync_signal *signals)
{
   for (uint32_t i = 0; i < wait_count; i++) {
      if (!vk_sync_type_is_dummy(waits[i].sync->type) &&
          !vk_sync_as_drm_syncobj(waits[i].sync))
         return false;
   }
   for (uint32_t i = 0; i < signal_count; i++) {
      if (!vk_sync_type_is_dummy(signals[i].sync->type) &&
          !vk_sync_as_drm_syncobj(signals[i].sync))
         return false;
   }
   return true;
}

static void
loongvk_install_extension_aliases(struct loongvk_device *device)
{
   struct vk_device_dispatch_table *public_dispatch =
      &device->vk.dispatch_table;
   struct vk_device_dispatch_table *command_dispatch = &device->cmd_dispatch;

   /* The generated common table's weak extension aliases are stubs on ELF.
    * Bind each enabled promoted alias after vk_device_init has merged the
    * common core implementation, without changing global runtime policy. */
   public_dispatch->CreateRenderPass2KHR = public_dispatch->CreateRenderPass2;
   public_dispatch->CmdBeginRenderPass2KHR = public_dispatch->CmdBeginRenderPass2;
   public_dispatch->CmdNextSubpass2KHR = public_dispatch->CmdNextSubpass2;
   public_dispatch->CmdEndRenderPass2KHR = public_dispatch->CmdEndRenderPass2;
   public_dispatch->GetSemaphoreCounterValueKHR =
      public_dispatch->GetSemaphoreCounterValue;
   public_dispatch->WaitSemaphoresKHR = public_dispatch->WaitSemaphores;
   public_dispatch->SignalSemaphoreKHR = public_dispatch->SignalSemaphore;
   public_dispatch->ResetQueryPoolEXT = public_dispatch->ResetQueryPool;
   public_dispatch->GetDeviceBufferMemoryRequirementsKHR =
      public_dispatch->GetDeviceBufferMemoryRequirements;
   public_dispatch->GetDeviceImageMemoryRequirementsKHR =
      public_dispatch->GetDeviceImageMemoryRequirements;
   public_dispatch->GetDeviceImageSparseMemoryRequirementsKHR =
      public_dispatch->GetDeviceImageSparseMemoryRequirements;
   public_dispatch->TrimCommandPoolKHR = public_dispatch->TrimCommandPool;
   public_dispatch->BindBufferMemory2KHR = public_dispatch->BindBufferMemory2;
   public_dispatch->BindImageMemory2KHR = public_dispatch->BindImageMemory2;
   public_dispatch->CreateDescriptorUpdateTemplateKHR =
      public_dispatch->CreateDescriptorUpdateTemplate;
   public_dispatch->DestroyDescriptorUpdateTemplateKHR =
      public_dispatch->DestroyDescriptorUpdateTemplate;
   public_dispatch->UpdateDescriptorSetWithTemplateKHR =
      public_dispatch->UpdateDescriptorSetWithTemplate;
   public_dispatch->GetBufferMemoryRequirements2KHR =
      public_dispatch->GetBufferMemoryRequirements2;
   public_dispatch->GetImageMemoryRequirements2KHR =
      public_dispatch->GetImageMemoryRequirements2;
   public_dispatch->GetImageSparseMemoryRequirements2KHR =
      public_dispatch->GetImageSparseMemoryRequirements2;
   public_dispatch->GetDescriptorSetLayoutSupportKHR =
      public_dispatch->GetDescriptorSetLayoutSupport;
   public_dispatch->GetBufferDeviceAddressKHR =
      public_dispatch->GetBufferDeviceAddress;
   public_dispatch->GetImageSubresourceLayout2KHR =
      public_dispatch->GetImageSubresourceLayout2;
   public_dispatch->GetImageSubresourceLayout2EXT =
      public_dispatch->GetImageSubresourceLayout2;
   public_dispatch->GetDeviceImageSubresourceLayoutKHR =
      public_dispatch->GetDeviceImageSubresourceLayout;
   public_dispatch->GetBufferOpaqueCaptureAddressKHR =
      public_dispatch->GetBufferOpaqueCaptureAddress;
   public_dispatch->GetDeviceMemoryOpaqueCaptureAddressKHR =
      public_dispatch->GetDeviceMemoryOpaqueCaptureAddress;
   public_dispatch->GetDeviceGroupPeerMemoryFeaturesKHR =
      public_dispatch->GetDeviceGroupPeerMemoryFeatures;
   public_dispatch->CmdSetDeviceMaskKHR = public_dispatch->CmdSetDeviceMask;
   public_dispatch->CmdDispatchBaseKHR = public_dispatch->CmdDispatchBase;
   public_dispatch->CreateSamplerYcbcrConversionKHR =
      public_dispatch->CreateSamplerYcbcrConversion;
   public_dispatch->DestroySamplerYcbcrConversionKHR =
      public_dispatch->DestroySamplerYcbcrConversion;
   public_dispatch->CmdDrawIndirectCountKHR =
      public_dispatch->CmdDrawIndirectCount;
   public_dispatch->CmdDrawIndexedIndirectCountKHR =
      public_dispatch->CmdDrawIndexedIndirectCount;
   public_dispatch->CmdSetCullModeEXT = public_dispatch->CmdSetCullMode;
   public_dispatch->CmdSetFrontFaceEXT = public_dispatch->CmdSetFrontFace;
   public_dispatch->CmdSetPrimitiveTopologyEXT =
      public_dispatch->CmdSetPrimitiveTopology;
   public_dispatch->CmdSetViewportWithCountEXT =
      public_dispatch->CmdSetViewportWithCount;
   public_dispatch->CmdSetScissorWithCountEXT =
      public_dispatch->CmdSetScissorWithCount;
   public_dispatch->CmdSetDepthTestEnableEXT =
      public_dispatch->CmdSetDepthTestEnable;
   public_dispatch->CmdSetDepthWriteEnableEXT =
      public_dispatch->CmdSetDepthWriteEnable;
   public_dispatch->CmdSetDepthCompareOpEXT =
      public_dispatch->CmdSetDepthCompareOp;
   public_dispatch->CmdSetDepthBoundsTestEnableEXT =
      public_dispatch->CmdSetDepthBoundsTestEnable;
   public_dispatch->CmdSetStencilTestEnableEXT =
      public_dispatch->CmdSetStencilTestEnable;
   public_dispatch->CmdSetStencilOpEXT = public_dispatch->CmdSetStencilOp;
   public_dispatch->CmdSetRasterizerDiscardEnableEXT =
      public_dispatch->CmdSetRasterizerDiscardEnable;
   public_dispatch->CmdSetDepthBiasEnableEXT =
      public_dispatch->CmdSetDepthBiasEnable;
   public_dispatch->CmdSetDepthClipEnableEXT =
      vk_cmd_enqueue_unless_primary_CmdSetDepthClipEnableEXT;
   public_dispatch->CmdSetPrimitiveRestartEnableEXT =
      public_dispatch->CmdSetPrimitiveRestartEnable;
   public_dispatch->CmdBindVertexBuffers2EXT =
      public_dispatch->CmdBindVertexBuffers2;
   public_dispatch->CmdCopyBuffer2KHR = public_dispatch->CmdCopyBuffer2;
   public_dispatch->CmdCopyBufferToImage2KHR =
      public_dispatch->CmdCopyBufferToImage2;
   public_dispatch->CmdCopyImageToBuffer2KHR =
      public_dispatch->CmdCopyImageToBuffer2;
   public_dispatch->CmdCopyImage2KHR = public_dispatch->CmdCopyImage2;
   public_dispatch->CmdBlitImage2KHR = public_dispatch->CmdBlitImage2;
   public_dispatch->CmdResolveImage2KHR = public_dispatch->CmdResolveImage2;
   public_dispatch->CmdBeginRenderingKHR = public_dispatch->CmdBeginRendering;
   public_dispatch->CmdEndRenderingKHR = public_dispatch->CmdEndRendering;

   command_dispatch->CmdBeginRenderPass2KHR = command_dispatch->CmdBeginRenderPass2;
   command_dispatch->CmdNextSubpass2KHR = command_dispatch->CmdNextSubpass2;
   command_dispatch->CmdEndRenderPass2KHR = command_dispatch->CmdEndRenderPass2;
   command_dispatch->CmdSetDeviceMaskKHR = command_dispatch->CmdSetDeviceMask;
   command_dispatch->CmdDispatchBaseKHR = command_dispatch->CmdDispatchBase;
   command_dispatch->CmdDrawIndirectCountKHR =
      command_dispatch->CmdDrawIndirectCount;
   command_dispatch->CmdDrawIndexedIndirectCountKHR =
      command_dispatch->CmdDrawIndexedIndirectCount;
   command_dispatch->CmdCopyBuffer2KHR = command_dispatch->CmdCopyBuffer2;
   command_dispatch->CmdCopyBufferToImage2KHR =
      command_dispatch->CmdCopyBufferToImage2;
   command_dispatch->CmdCopyImageToBuffer2KHR =
      command_dispatch->CmdCopyImageToBuffer2;
   command_dispatch->CmdCopyImage2KHR = command_dispatch->CmdCopyImage2;
   command_dispatch->CmdBlitImage2KHR = command_dispatch->CmdBlitImage2;
   command_dispatch->CmdResolveImage2KHR = command_dispatch->CmdResolveImage2;
   command_dispatch->CmdBeginRenderingKHR = command_dispatch->CmdBeginRendering;
   command_dispatch->CmdEndRenderingKHR = command_dispatch->CmdEndRendering;
   command_dispatch->CmdSetCullModeEXT = command_dispatch->CmdSetCullMode;
   command_dispatch->CmdSetFrontFaceEXT = command_dispatch->CmdSetFrontFace;
   command_dispatch->CmdSetPrimitiveTopologyEXT =
      command_dispatch->CmdSetPrimitiveTopology;
   command_dispatch->CmdSetViewportWithCountEXT =
      command_dispatch->CmdSetViewportWithCount;
   command_dispatch->CmdSetScissorWithCountEXT =
      command_dispatch->CmdSetScissorWithCount;
   command_dispatch->CmdSetDepthTestEnableEXT =
      command_dispatch->CmdSetDepthTestEnable;
   command_dispatch->CmdSetDepthWriteEnableEXT =
      command_dispatch->CmdSetDepthWriteEnable;
   command_dispatch->CmdSetDepthCompareOpEXT =
      command_dispatch->CmdSetDepthCompareOp;
   command_dispatch->CmdSetDepthBoundsTestEnableEXT =
      command_dispatch->CmdSetDepthBoundsTestEnable;
   command_dispatch->CmdSetStencilTestEnableEXT =
      command_dispatch->CmdSetStencilTestEnable;
   command_dispatch->CmdSetStencilOpEXT = command_dispatch->CmdSetStencilOp;
   command_dispatch->CmdSetRasterizerDiscardEnableEXT =
      command_dispatch->CmdSetRasterizerDiscardEnable;
   command_dispatch->CmdSetDepthBiasEnableEXT =
      command_dispatch->CmdSetDepthBiasEnable;
   command_dispatch->CmdSetDepthClipEnableEXT =
      vk_common_CmdSetDepthClipEnableEXT;
   command_dispatch->CmdSetPrimitiveRestartEnableEXT =
      command_dispatch->CmdSetPrimitiveRestartEnable;
   command_dispatch->CmdBindVertexBuffers2EXT = loongvk_CmdBindVertexBuffers2;
   command_dispatch->CmdSetLogicOpEXT = vk_common_CmdSetLogicOpEXT;
   command_dispatch->CmdSetColorWriteEnableEXT =
      vk_common_CmdSetColorWriteEnableEXT;
}

static uint32_t
loongvk_pack_wait_syncobjs(uint32_t count, const struct vk_sync_wait *syncs,
                           struct loong_cs_syncobj *packed)
{
   uint32_t packed_count = 0;
   for (uint32_t i = 0; i < count; i++) {
      if (vk_sync_type_is_dummy(syncs[i].sync->type))
         continue;
      struct vk_drm_syncobj *syncobj =
         vk_sync_as_drm_syncobj(syncs[i].sync);
      assert(syncobj);
      packed[packed_count++] = (struct loong_cs_syncobj) {
         .handle = syncobj->syncobj,
         .point = syncs[i].wait_value,
      };
   }
   return packed_count;
}

static uint32_t
loongvk_pack_signal_syncobjs(uint32_t count,
                             const struct vk_sync_signal *syncs,
                             struct loong_cs_syncobj *packed)
{
   uint32_t packed_count = 0;
   for (uint32_t i = 0; i < count; i++) {
      if (vk_sync_type_is_dummy(syncs[i].sync->type))
         continue;
      struct vk_drm_syncobj *syncobj =
         vk_sync_as_drm_syncobj(syncs[i].sync);
      assert(syncobj);
      packed[packed_count++] = (struct loong_cs_syncobj) {
         .handle = syncobj->syncobj,
         .point = syncs[i].signal_value,
      };
   }
   return packed_count;
}

static bool
loongvk_submit_can_run_async_gfx(const struct vk_queue_submit *submit)
{
   /* LOONGVK_DISABLE_ASYNC_GFX forces the synchronous path: one GPU wait per
    * batch. */
   if (getenv("LOONGVK_DISABLE_ASYNC_GFX"))
      return false;
   if (!submit->command_buffer_count ||
       !loongvk_syncs_are_direct_drm(submit->wait_count, submit->waits,
                                     submit->signal_count,
                                     submit->signals))
      return false;

   for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
      const struct loongvk_cmd_buffer *cmd =
         container_of(submit->command_buffers[i],
                      struct loongvk_cmd_buffer, vk);
      if (!loongvk_cmd_buffer_can_submit_gfx_async(cmd))
         return false;
   }
   return true;
}

static VkResult
loongvk_queue_submit_async_gfx(struct loongvk_device *device,
                               struct vk_queue_submit *submit)
{
   STACK_ARRAY(struct loong_cs_syncobj, waits, submit->wait_count);
   STACK_ARRAY(struct loong_cs_syncobj, signals, submit->signal_count);
   if (!waits || !signals) {
      STACK_ARRAY_FINISH(waits);
      STACK_ARRAY_FINISH(signals);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   const uint32_t wait_count = loongvk_pack_wait_syncobjs(
      submit->wait_count, submit->waits, waits);
   const uint32_t signal_count = loongvk_pack_signal_syncobjs(
      submit->signal_count, submit->signals, signals);
   VkResult result =
      loongvk_begin_gfx_batch(device, waits, wait_count, false);
   if (result == VK_SUCCESS) {
      for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
         struct loongvk_cmd_buffer *cmd =
            container_of(submit->command_buffers[i],
                         struct loongvk_cmd_buffer, vk);
         result = loongvk_execute_commands(device, cmd, false);
         if (result != VK_SUCCESS)
            break;
      }

      if (result != VK_SUCCESS) {
         loongvk_end_gfx_batch(device, NULL, 0);
      } else if (loongvk_gfx_batch_has_pending_work(device)) {
         /* The usual case: the rest of this submission's work goes to the
          * kernel together with its signal syncobjs. */
         result = loongvk_end_gfx_batch(device, signals, signal_count);
      } else {
         /* loongvk_execute_commands flushes the batch on every non-GFX
          * command, so a submission can end with an empty batch and nothing
          * left to attach the signals to.  Dropping them there leaves the
          * application's semaphore unsignaled forever; wine/DXVK submits a
          * frame that way and then blocks in vkQueuePresentKHR.  Fall back to
          * the synchronous contract: wait for this submission and for the
          * already flushed GPU work, then signal on the CPU.  Batches of one
          * submission run in order on the same ring. */
         result = loongvk_end_gfx_batch(device, NULL, 0);
         if (result == VK_SUCCESS)
            result = vk_sync_wait_many(&device->vk, submit->wait_count,
                                       submit->waits, VK_SYNC_WAIT_COMPLETE,
                                       UINT64_MAX);
         if (result == VK_SUCCESS)
            result = loongvk_wait_gfx_submissions(device);
         if (result == VK_SUCCESS && submit->signal_count)
            result = vk_sync_signal_many(&device->vk, submit->signal_count,
                                         submit->signals);
         if (getenv("LOONGVK_TRACE_SUBMIT"))
            fprintf(stderr,
                    "loongvk[submit]: signal delivery fell back to CPU "
                    "(wait=%u signal=%u) result=%d\n",
                    submit->wait_count, submit->signal_count, result);
      }
   }

   STACK_ARRAY_FINISH(waits);
   STACK_ARRAY_FINISH(signals);
   return result;
}

static VkResult
loongvk_queue_submit_internal(struct vk_queue *vk_queue,
                              struct vk_queue_submit *submit)
{
   struct loongvk_queue *queue =
      container_of(vk_queue, struct loongvk_queue, vk);
   struct loongvk_device *device =
      container_of(queue->vk.base.device, struct loongvk_device, vk);

   if (submit->is_protected) {
      if (getenv("LOONGVK_ERR_SITE"))
         fprintf(stderr, "loongvk: FN@protected submit\n");
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
   }

   /* The authority is the runtime's lost state - set through the thread-safe
    * interface by loongvk_device_lost() - so a loss recorded by a wait or a
    * query is visible here without keeping two flags in step. */
   if (vk_device_is_lost(&device->vk))
      return vk_error(device, VK_ERROR_DEVICE_LOST);

   if (loongvk_submit_can_run_async_gfx(submit)) {
      loongvk_trace_submit_syncs("async", submit);
      return loongvk_queue_submit_async_gfx(device, submit);
   }

   loongvk_trace_submit_syncs("sync", submit);

   if (submit->command_buffer_count) {
      VkResult result =
         vk_sync_wait_many(&device->vk, submit->wait_count, submit->waits,
                           VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
      if (result != VK_SUCCESS) {
         if (getenv("LOONGVK_ERR_SITE"))
            fprintf(stderr, "loongvk: FN@sync_wait_many %d\n", (int)result);
         return result;
      }

      result = loongvk_wait_gfx_submissions(device);
      if (result != VK_SUCCESS) {
         if (getenv("LOONGVK_ERR_SITE"))
            fprintf(stderr, "loongvk: FN@wait_gfx_pre %d\n", (int)result);
         return result;
      }

      for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
         struct loongvk_cmd_buffer *cmd =
            container_of(submit->command_buffers[i],
                         struct loongvk_cmd_buffer, vk);
         result = loongvk_execute_commands(device, cmd, false);
         if (result != VK_SUCCESS) {
            if (getenv("LOONGVK_ERR_SITE"))
               fprintf(stderr, "loongvk: FN@execute_commands %d\n", (int)result);
            return result;
         }
      }

      /* The submitted batches ran asynchronously; wait for the GPU to
       * finish before signaling the submission semaphores (RADV-style
       * one wait per submit, not per batch). */
      result = loongvk_wait_gfx_submissions(device);
      if (result != VK_SUCCESS) {
         if (getenv("LOONGVK_ERR_SITE"))
            fprintf(stderr, "loongvk: FN@wait_gfx_post %d\n", (int)result);
         return result;
      }
      result = vk_sync_signal_many(&device->vk, submit->signal_count,
                                   submit->signals);
      if (result != VK_SUCCESS && getenv("LOONGVK_ERR_SITE"))
         fprintf(stderr, "loongvk: FN@signal_many %d\n", (int)result);
      return result;
   }

   VkResult result = loongvk_wait_gfx_submissions(device);
   if (result != VK_SUCCESS)
      return result;
   return vk_drm_syncobj_copy_payloads(
      &device->vk, submit->wait_count, submit->waits,
      submit->signal_count, submit->signals);
}

static VkResult
loongvk_queue_submit(struct vk_queue *vk_queue,
                     struct vk_queue_submit *submit)
{
   struct loongvk_queue *queue =
      container_of(vk_queue, struct loongvk_queue, vk);
   struct loongvk_device *device =
      container_of(queue->vk.base.device, struct loongvk_device, vk);
   VkResult result = loongvk_queue_submit_internal(vk_queue, submit);
   /* Diagnostic: name the path that returned the error. */
   if (getenv("LOONGVK_ERR_SITE") && result != VK_SUCCESS)
      fprintf(stderr,
              "loongvk: submit hook -> %d protected=%d cbs=%u async=%d\n",
              (int)result, submit->is_protected, submit->command_buffer_count,
              loongvk_submit_can_run_async_gfx(submit) ? 1 : 0);
   if (result == VK_SUCCESS)
      return VK_SUCCESS;

   /* Hardware faults surface as VK_ERROR_DEVICE_LOST from the submit
    * internals and must lose the device.  Driver-side rejections (e.g.
    * VK_ERROR_FEATURE_NOT_PRESENT from an unimplemented path) must not
    * destroy the device, otherwise one unsupported case aborts an entire
    * CTS run. */
   if (result != VK_ERROR_DEVICE_LOST)
      return result;

   return loongvk_device_lost(device, 0,
                              "vkQueueSubmit() reported a lost device");
}

static VkResult
loongvk_queue_init(struct loongvk_device *device,
                   const VkDeviceQueueCreateInfo *create_info,
                   uint32_t index_in_family)
{
   struct loongvk_queue *queue =
      vk_zalloc(&device->vk.alloc, sizeof(*queue), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!queue)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   VkResult result =
      vk_queue_init(&queue->vk, &device->vk, create_info, index_in_family);
   if (result != VK_SUCCESS) {
      vk_free(&device->vk.alloc, queue);
      return result;
   }
   queue->vk.driver_submit = loongvk_queue_submit;
   return VK_SUCCESS;
}

static void
loongvk_finish_queues(struct loongvk_device *device)
{
   list_for_each_entry_safe(struct vk_queue, queue, &device->vk.queues, link) {
      struct loongvk_queue *loong_queue =
         container_of(queue, struct loongvk_queue, vk);
      vk_queue_finish(queue);
      vk_free(&device->vk.alloc, loong_queue);
   }
}

/* LG200 border-color table, shared per physical device (per DRM file, hence
 * per kernel VM).  All logical devices on one physical device share the fixed
 * border-table VA (LOONG_BORDER_TABLE_ADDRESS): the kernel rejects a second
 * mapping of the same address inside one VM, and the 0xa1 registration
 * preamble the texture unit consumes only accepts that fixed address; a
 * dynamically allocated VA hangs the GFX ring.  The table is ref-counted: the
 * first device creates and maps it, the last destroy unmaps and frees it.
 * When it cannot be created devices still work, but CLAMP_TO_BORDER samplers
 * are rejected at descriptor packing.  The dynamic (non-black) color slot
 * lives at LOONG_BORDER_COLOR_POINTER and is written before submission under
 * pdev->border_lock (last wins). */

static void
loongvk_border_table_destroy(struct loongvk_physical_device *pdev)
{
   if (!pdev->border_bo)
      return;
   if (pdev->border_shared) {
      /* Borrowed from the winsys' per-VM registry: drop the reference and
       * let the last user of the VM destroy the BO and its mapping. */
      pdev->ws->fixed_bo_put(pdev->ws, LOONG_BORDER_TABLE_ADDRESS);
      pdev->border_bo = NULL;
      pdev->border_va = NULL;
      pdev->border_address = 0;
      pdev->border_shared = false;
      return;
   }
   if (pdev->border_address) {
      if (pdev->border_va) {
         /* Unmap must precede va_free (va_free refuses mapped VAs). */
         pdev->ws->bo_va_unmap(pdev->border_bo, 0,
                               LOONG_BORDER_TABLE_SIZE, pdev->border_va);
         pdev->ws->va_free(pdev->border_va);
         pdev->border_va = NULL;
      }
      pdev->border_address = 0;
   }
   pdev->ws->bo_destroy(pdev->border_bo);
   pdev->border_bo = NULL;
}

bool
loongvk_border_table_init(struct loongvk_device *device)
{
   struct loongvk_physical_device *pdev = loongvk_device_physical(device);

   simple_mtx_lock(&pdev->border_lock);
   if (pdev->border_bo) {
      pdev->border_ref_count++;
      simple_mtx_unlock(&pdev->border_lock);
      return true;
   }

   /* Every winsys created from one DRM file shares its kernel VM, and a VM
    * holds at most one mapping of a fixed address, while the 0xa1 preamble
    * only accepts LOONG_BORDER_TABLE_ADDRESS.  Take the per-VM shared table
    * when the winsys provides one; only its creator initialises it. */
   if (pdev->ws->fixed_bo_get) {
      bool created = false;
      /* The winsys also hands back the shared object's own lock, which every
       * user of that fixed address must hold while mutating it or while a
       * submission that reads it runs.  This path serializes border-table
       * access with the per-device border_lock instead, so the returned lock
       * is unused here. */
      simple_mtx_t *shared_lock = NULL;
      int ret = pdev->ws->fixed_bo_get(pdev->ws, LOONG_BORDER_TABLE_ADDRESS,
                                       LOONG_BORDER_TABLE_SIZE, 4096,
                                       &pdev->border_bo, &pdev->border_va,
                                       &shared_lock, &created);
      if (ret) {
         if (pdev->border_bo)
            pdev->ws->fixed_bo_put(pdev->ws, LOONG_BORDER_TABLE_ADDRESS);
         pdev->border_bo = NULL;
         pdev->border_va = NULL;
         fprintf(stderr,
                 "loongvk: border-color table unavailable ret=%d"
                 " (border samplers rejected)\n",
                 ret);
         simple_mtx_unlock(&pdev->border_lock);
         return false;
      }
      pdev->border_shared = true;
      pdev->border_address = LOONG_BORDER_TABLE_ADDRESS;
      pdev->border_ref_count = 1;
      simple_mtx_unlock(&pdev->border_lock);
      return true;
   }

   struct loong_va *va = NULL;
   void *map = NULL;
   bool va_mapped = false;
   int ret = pdev->ws->bo_create(pdev->ws, LOONG_BORDER_TABLE_SIZE,
                                 4096, LOONG_BO_DOMAIN_GTT,
                                 LOONG_BO_CPU_ACCESS, &pdev->border_bo);
   if (!ret)
      ret = pdev->ws->va_alloc_fixed(pdev->ws, LOONG_BORDER_TABLE_SIZE,
                                     4096, LOONG_BORDER_TABLE_ADDRESS,
                                     &va);
   if (!ret)
      ret = pdev->ws->bo_va_map(pdev->border_bo, 0,
                                LOONG_BORDER_TABLE_SIZE, va,
                                LOONG_VA_READ | LOONG_VA_WRITE |
                                LOONG_VA_EXECUTE);
   va_mapped = ret == 0;
   if (!ret)
      ret = pdev->ws->bo_map(pdev->border_bo, &map);
   if (ret || !map) {
      if (!ret)
         ret = -EIO;
      if (map)
         pdev->ws->bo_unmap(pdev->border_bo);
      if (va_mapped)
         pdev->ws->bo_va_unmap(pdev->border_bo, 0,
                               LOONG_BORDER_TABLE_SIZE, va);
      if (va)
         pdev->ws->va_free(va);
      pdev->ws->bo_destroy(pdev->border_bo);
      pdev->border_bo = NULL;
      fprintf(stderr,
              "loongvk: border-color table unavailable ret=%d"
              " (border samplers rejected)\n",
              ret);
      simple_mtx_unlock(&pdev->border_lock);
      return false;
   }
   memset(map, 0, LOONG_BORDER_TABLE_SIZE);
   ret = pdev->ws->bo_unmap(pdev->border_bo);
   if (ret) {
      pdev->ws->bo_va_unmap(pdev->border_bo, 0,
                            LOONG_BORDER_TABLE_SIZE, va);
      pdev->ws->va_free(va);
      pdev->ws->bo_destroy(pdev->border_bo);
      pdev->border_bo = NULL;
      fprintf(stderr,
              "loongvk: border-color table unavailable ret=%d"
              " (border samplers rejected)\n",
              ret);
      simple_mtx_unlock(&pdev->border_lock);
      return false;
   }
   pdev->border_va = va;
   pdev->border_address = LOONG_BORDER_TABLE_ADDRESS;
   pdev->border_ref_count = 1;
   simple_mtx_unlock(&pdev->border_lock);
   return true;
}

void
loongvk_border_table_release(struct loongvk_device *device)
{
   struct loongvk_physical_device *pdev = loongvk_device_physical(device);
   simple_mtx_lock(&pdev->border_lock);
   if (!pdev->border_bo) {
      simple_mtx_unlock(&pdev->border_lock);
      return;
   }
   if (pdev->border_ref_count > 1) {
      pdev->border_ref_count--;
      simple_mtx_unlock(&pdev->border_lock);
      return;
   }
   pdev->border_ref_count = 0;
   loongvk_border_table_destroy(pdev);
   simple_mtx_unlock(&pdev->border_lock);
}

void
loongvk_border_table_write_color(struct loongvk_device *device,
                                 uint8_t data_format, uint8_t number_format,
                                 const float color[4])
{
   if (!device || !color)
      return;
   struct loongvk_physical_device *pdev = loongvk_device_physical(device);
   void *map = NULL;
   simple_mtx_lock(&pdev->border_lock);
   if (pdev->border_bo &&
       !pdev->ws->bo_map(pdev->border_bo, &map) && map) {
      loong_pack_border_color_table(map, LOONG_BORDER_TABLE_SIZE,
                                    LOONG_BORDER_COLOR_POINTER, data_format,
                                    number_format, color);
      pdev->ws->bo_unmap(pdev->border_bo);
   }
   simple_mtx_unlock(&pdev->border_lock);
}
VKAPI_ATTR VkResult VKAPI_CALL
loongvk_CreateDevice(VkPhysicalDevice physicalDevice,
                     const VkDeviceCreateInfo *pCreateInfo,
                     const VkAllocationCallbacks *pAllocator,
                     VkDevice *pDevice)
{
   VK_FROM_HANDLE(loongvk_physical_device, pdev, physicalDevice);
   struct loongvk_instance *instance = loongvk_physical_device_instance(pdev);
   bool border_table_acquired = false;

   for (uint32_t i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
      if (pCreateInfo->pQueueCreateInfos[i].flags &
          VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT)
         return vk_error(pdev, VK_ERROR_FEATURE_NOT_PRESENT);
   }

   struct loongvk_device *device =
      vk_zalloc2(&instance->vk.alloc, pAllocator, sizeof(*device), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!device)
      return vk_error(pdev, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_device_dispatch_table dispatch_table;

   /* Secondary command buffers are recorded by the common command queue.
    * Keep enqueue wrappers in the public table and retain a real table for
    * replay into a primary command buffer. */
   vk_device_dispatch_table_from_entrypoints(
      &dispatch_table, &vk_cmd_enqueue_unless_primary_device_entrypoints,
      true);
   vk_device_dispatch_table_from_entrypoints(
      &dispatch_table, &loongvk_device_entrypoints, false);
   vk_device_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_device_entrypoints, false);

   vk_device_dispatch_table_from_entrypoints(
      &device->cmd_dispatch, &loongvk_device_entrypoints, true);
   vk_device_dispatch_table_from_entrypoints(
      &device->cmd_dispatch, &wsi_device_entrypoints, false);
   vk_device_dispatch_table_from_entrypoints(
      &device->cmd_dispatch, &vk_common_device_entrypoints, false);

   /* The enqueue table supplies non-NULL weak slots for promoted core
    * commands.  That prevents the later common-table merge from filling
    * GetDeviceQueue2, even though the implementation is available and the
    * application may legitimately request a 1.1 instance API. */
   dispatch_table.GetDeviceQueue2 = vk_common_GetDeviceQueue2;

   /* Serializes the compute-dispatch path: one user queue, one ring and one
    * staging buffer per device are shared by the unified family and the
    * compute-only family, and applications submit from several threads.  See
    * the field comment in loongvk_private.h for the race this prevents. */

   simple_mtx_init(&device->va_registry_lock, mtx_plain);

   VkResult result =
      vk_device_init(&device->vk, &pdev->vk, &dispatch_table, pCreateInfo,
                     pAllocator);
   if (result != VK_SUCCESS)
      goto fail_alloc;

   device->live_image_views =
      _mesa_pointer_set_create(ralloc_context(NULL));
   device->live_buffer_views =
      _mesa_pointer_set_create(ralloc_context(NULL));
   if (!device->live_image_views || !device->live_buffer_views) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto fail_device;
   }

   loongvk_install_extension_aliases(device);

   device->vk.copy_sync_payloads = vk_drm_syncobj_copy_payloads;
   device->vk.command_buffer_ops = &loongvk_cmd_buffer_ops;
   device->vk.command_dispatch_table = &device->cmd_dispatch;
   device->vk.shader_ops = &loongvk_device_shader_ops;
   device->ws = loong_drm_winsys_create(pdev->ws->get_fd(pdev->ws));
   if (!device->ws) {
      result = vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                         "failed to initialize device winsys");
      goto fail_device;
   }
   vk_device_set_drm_fd(&device->vk, device->ws->get_fd(device->ws));

   int ret = device->ws->cs_context_create(device->ws, &device->cs_context);
   if (ret) {
      result = vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                         "failed to create graphics context: %s",
                         strerror(-ret));
      goto fail_ws;
   }

   /* Robustness2 null-buffer scratch: 16 KiB of mapped GTT memory.  Null
    * buffer descriptors point here with a non-zero byte size so the GPU never
    * sees an invalid size-0 descriptor and no shader memory operation can
    * reach unmapped addresses. */
   {
      const uint64_t scratch_size = 16u * 1024u;
      struct loong_va *va = NULL;
      void *map = NULL;
      bool va_mapped = false;
      int scratch_ret = device->ws->bo_create(
         device->ws, scratch_size, 4096, LOONG_BO_DOMAIN_GTT,
         LOONG_BO_CPU_ACCESS, &device->null_scratch_bo);
      if (!scratch_ret)
         scratch_ret = device->ws->va_alloc(
            device->ws, scratch_size, 4096, &va,
            &device->null_scratch_address);
      if (!scratch_ret)
         scratch_ret = device->ws->bo_va_map(
            device->null_scratch_bo, 0, scratch_size, va,
            LOONG_VA_READ | LOONG_VA_WRITE);
      va_mapped = scratch_ret == 0;
      if (!scratch_ret)
         scratch_ret = device->ws->bo_map(device->null_scratch_bo, &map);
      if (scratch_ret || !map) {
         if (!scratch_ret)
            scratch_ret = -EIO;
         if (map)
            device->ws->bo_unmap(device->null_scratch_bo);
         if (va_mapped)
            device->ws->bo_va_unmap(device->null_scratch_bo, 0, scratch_size,
                                    va);
         if (va)
            device->ws->va_free(va);
         if (device->null_scratch_bo)
            device->ws->bo_destroy(device->null_scratch_bo);
         device->null_scratch_bo = NULL;
         result = vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                            "failed to allocate the null-buffer scratch: %s",
                            strerror(-scratch_ret));
         goto fail_context;
      }
      /* Zeroed fill: a null descriptor fetch that lands on the scratch must
       * read 0.0 for the CTS robustness2 normalization; the LCO robust mask
       * still steers OOB lanes to the missing value. */
      memset(map, 0, (size_t)scratch_size);
      scratch_ret = device->ws->bo_unmap(device->null_scratch_bo);
      if (scratch_ret) {
         device->ws->bo_va_unmap(device->null_scratch_bo, 0, scratch_size,
                                 va);
         device->ws->va_free(va);
         device->ws->bo_destroy(device->null_scratch_bo);
         device->null_scratch_bo = NULL;
         result = vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                            "failed to initialize the null-buffer scratch: %s",
                            strerror(-scratch_ret));
         goto fail_context;
      }
      device->null_scratch_va = va;
      device->null_scratch_size = scratch_size;
   }


   border_table_acquired = loongvk_border_table_init(device);

   result = loongvk_meta_init(device);
   if (result != VK_SUCCESS)
      goto fail_context;

   for (uint32_t i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
      const VkDeviceQueueCreateInfo *queue_info =
         &pCreateInfo->pQueueCreateInfos[i];
      for (uint32_t q = 0; q < queue_info->queueCount; q++) {
         result = loongvk_queue_init(device, queue_info, q);
         if (result != VK_SUCCESS)
            goto fail_context;
      }
   }

   /* Eager point-meta creation: compile the meta GS at device time instead of
    * on the first point draw. */
   if (getenv("LOONGVK_EAGER_META_GS")) {
      struct loongvk_shader_code *eager_gs = NULL;
      if (loongvk_meta_get_point_gs_shader(device, false, &eager_gs) !=
          VK_SUCCESS)
         fprintf(stderr, "loongvk: eager meta GS failed\n");
   }

   *pDevice = loongvk_device_to_handle(device);
   return VK_SUCCESS;

fail_context:
   loongvk_finish_queues(device);
   loongvk_meta_finish(device);
   if (border_table_acquired)
      loongvk_border_table_release(device);
   if (device->null_scratch_bo) {
      if (device->null_scratch_va)
         device->ws->bo_va_unmap(device->null_scratch_bo, 0,
                                 device->null_scratch_size,
                                 device->null_scratch_va);
      if (device->null_scratch_va)
         device->ws->va_free(device->null_scratch_va);
      device->ws->bo_destroy(device->null_scratch_bo);
      device->null_scratch_bo = NULL;
      device->null_scratch_va = NULL;
   }
   device->ws->cs_context_destroy(device->cs_context);
fail_ws:
   device->ws->destroy(device->ws);
fail_device:
   vk_device_finish(&device->vk);
fail_alloc:
   vk_free2(&instance->vk.alloc, pAllocator, device);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_DestroyDevice(VkDevice device_handle,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   if (!device)
      return;

   if (!loongvk_submit_finish_device(device)) {
      vk_loge(VK_LOG_OBJS(device),
              "retaining a timed-out GFX context because reset was not observed");
      return;
   }

   if (!loongvk_cs_queue_finish(device)) {
      vk_loge(VK_LOG_OBJS(device),
              "retaining the device because compute queue teardown failed");
      return;
   }

   if (!loongvk_cs_scratch_finish(device)) {
      vk_loge(VK_LOG_OBJS(device),
              "retaining the device because private memory teardown failed");
      return;
   }

   loongvk_finish_queues(device);
   /* Held by no one here: every dispatch releases it before returning, and the
    * device is quiesced before teardown begins. */

   /* The registry drains with the device; entries borrow their buffer
    * pointers from the application's own object lifetime, so there is
    * nothing to unref here. */
   simple_mtx_lock(&device->va_registry_lock);
   free(device->va_registry);
   device->va_registry = NULL;
   device->va_registry_count = device->va_registry_capacity = 0;
   simple_mtx_unlock(&device->va_registry_lock);
   simple_mtx_destroy(&device->va_registry_lock);
   loongvk_meta_finish(device);
   loongvk_border_table_release(device);
   if (device->live_image_views) {
      ralloc_free(device->live_image_views);
      device->live_image_views = NULL;
   }
   if (device->live_buffer_views) {
      ralloc_free(device->live_buffer_views);
      device->live_buffer_views = NULL;
   }

   if (device->null_scratch_bo) {
      if (device->null_scratch_va)
         device->ws->bo_va_unmap(device->null_scratch_bo, 0,
                                 device->null_scratch_size,
                                 device->null_scratch_va);
      if (device->null_scratch_va)
         device->ws->va_free(device->null_scratch_va);
      device->ws->bo_destroy(device->null_scratch_bo);
   }
   device->ws->cs_context_destroy(device->cs_context);
   device->ws->destroy(device->ws);
   vk_device_finish(&device->vk);
   vk_free2(&device->vk.alloc, pAllocator, device);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
loongvk_GetDeviceProcAddr(VkDevice device_handle, const char *pName)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   /* The generated registry maps this command's shared name to the
    * EXT_extended_dynamic_state3 command bucket even though the command is
    * also required by VK_EXT_depth_clip_enable.  Do not advertise EDS3 just
    * to satisfy that generated predicate; return the already-installed
    * LoongVK alias when the actual extension is enabled. */
   if (device && pName &&
       !strcmp(pName, "vkCmdSetDepthClipEnableEXT") &&
       device->vk.enabled_extensions.EXT_depth_clip_enable)
      return (PFN_vkVoidFunction)device->vk.dispatch_table.CmdSetDepthClipEnableEXT;
   return vk_device_get_proc_addr(&device->vk, pName);
}
