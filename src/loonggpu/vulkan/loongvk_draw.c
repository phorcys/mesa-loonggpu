/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loongvk_private.h"

#include "loongvk_entrypoints.h"

#include "vk_log.h"

#define loongvk_cmd_error(cmd, error)                                          \
   do {                                                                        \
      if (getenv("LOONGVK_ERR_LINE"))                                          \
         fprintf(stderr, "loongvk: cmd error %d at line %d\n",                 \
                 (int)(error), __LINE__);                                      \
      vk_command_buffer_set_error(&(cmd)->vk, (error));                        \
   } while (0)

static bool
loongvk_finalize_direct_uint_resolve(struct loongvk_cmd_buffer *cmd);

static VkAttachmentLoadOp
loongvk_normalize_load_op(VkAttachmentLoadOp op)
{
   return op == VK_ATTACHMENT_LOAD_OP_NONE ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : op;
}

static VkAttachmentStoreOp
loongvk_normalize_store_op(VkAttachmentStoreOp op)
{
   return op == VK_ATTACHMENT_STORE_OP_NONE ? VK_ATTACHMENT_STORE_OP_DONT_CARE : op;
}

static struct loongvk_image_view *
loongvk_render_view(VkImageView handle)
{
   return handle == VK_NULL_HANDLE ? NULL :
          loongvk_image_view_from_handle(handle);
}

/* Which depth/stencil resolve modes the CPU resolve can serve.  SAMPLE_ZERO is
 * the default; MIN/MAX (both aspects) and AVERAGE (depth only, as Vulkan
 * requires) are enabled only through LOONGVK_DSR_MODES, which also gates their
 * advertisement. */
static bool
loongvk_resolve_mode_supported(VkResolveModeFlagBits mode, bool stencil_aspect)
{
   if (mode == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT)
      return true;
   if (!loongvk_dsr_modes_enabled())
      return false;
   if (mode == VK_RESOLVE_MODE_MIN_BIT || mode == VK_RESOLVE_MODE_MAX_BIT)
      return true;
   return mode == VK_RESOLVE_MODE_AVERAGE_BIT && !stencil_aspect;
}

static void
loongvk_set_render_attachment(struct loongvk_render_attachment *dst,
                              const VkRenderingAttachmentInfo *src)
{
   memset(dst, 0, sizeof(*dst));
   if (!src)
      return;

   dst->view = loongvk_render_view(src->imageView);
   dst->layout = src->imageLayout;
   dst->load_op = loongvk_normalize_load_op(src->loadOp);
   dst->store_op = loongvk_normalize_store_op(src->storeOp);
   dst->clear_value = src->clearValue;
   dst->resolve_view = loongvk_render_view(src->resolveImageView);
   dst->resolve_layout = src->resolveImageLayout;
   dst->resolve_mode = src->resolveMode;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdBeginRendering(VkCommandBuffer commandBuffer,
                          const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   struct loongvk_rendering_state *render = &cmd->state.render;

   const VkRenderingAttachmentInfo *depth = pRenderingInfo->pDepthAttachment;
   const VkRenderingAttachmentInfo *stencil =
      pRenderingInfo->pStencilAttachment;
   struct loongvk_image_view *depth_view =
      depth ? loongvk_render_view(depth->imageView) : NULL;
   struct loongvk_image_view *stencil_view =
      stencil ? loongvk_render_view(stencil->imageView) : NULL;
   const uint32_t view_mask = pRenderingInfo->viewMask;
   const uint32_t layer_span = view_mask
      ? 32u - (uint32_t)__builtin_clz(view_mask)
      : pRenderingInfo->layerCount;
   /* A multiview pass (viewMask != 0) is replayed one view at a time; the
    * per-view span is derived from viewMask below, so VkRenderingInfo::
    * layerCount only needs to be nonzero and within the framebuffer-layer
    * bound.  An application may record a layerCount equal to its number of
    * views (e.g. 2 with viewMask 0x3) over a 2-layer array view; only the
    * attachment-image-view span VUIDs 12403..12405 apply, which the per-view
    * attachment validation below enforces. */
   if (render->active ||
       pRenderingInfo->colorAttachmentCount > LOONG_MAX_RENDER_TARGETS ||
       !pRenderingInfo->layerCount ||
       pRenderingInfo->layerCount > LOONGVK_MAX_FRAMEBUFFER_LAYERS ||
       (view_mask &&
        (view_mask >> LOONGVK_MAX_MULTIVIEW_VIEWS)) ||
       (depth_view &&
        !(depth_view->vk.aspects & VK_IMAGE_ASPECT_DEPTH_BIT) &&
        /* A stencil-only (S8) attachment surfaces in both the depth and
         * stencil slots through the legacy renderpass lowering; when the
         * two slots name the same stencil-only view the depth slot is not
         * a real depth attachment. */
        !(stencil_view == depth_view &&
          (depth_view->vk.aspects & VK_IMAGE_ASPECT_STENCIL_BIT))) ||
        /* A stencil slot whose view has no stencil aspect is not a stencil
         * attachment.  An application may bind the depth slot's own depth-only
         * view in both slots; programming the stencil load/store/resolve state
         * from a view with no stencil plane faults the GPU, so that state is
         * taken only when the aspect exists (see below). */
       (stencil_view && stencil_view != depth_view &&
        !(stencil_view->vk.aspects & VK_IMAGE_ASPECT_STENCIL_BIT)) ||
       (stencil && stencil->imageView != VK_NULL_HANDLE && depth &&
        depth->imageView != VK_NULL_HANDLE &&
        (stencil->imageView != depth->imageView ||
          /* The stencil slot resolves its own aspect, so it takes exactly the
           * rule the depth slot below takes: a requested resolve must be
           * supported and carry a resolve image view.  A VK_RESOLVE_MODE_NONE
           * with a leftover resolve image view is legal (the spec only requires
           * the view when the mode is not NONE, the resolve simply does not
           * run). */
         (stencil->resolveMode != VK_RESOLVE_MODE_NONE &&
           /* Ask the mode helper instead of hard-coding SAMPLE_ZERO, so a
            * stencil MIN/MAX resolve is accepted when LOONGVK_DSR_MODES enables
            * it.  AVERAGE stays invalid for stencil and the helper enforces
            * that. */
          (!loongvk_resolve_mode_supported(stencil->resolveMode, true) ||
           stencil->resolveImageView == VK_NULL_HANDLE))))) {
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   memset(render, 0, sizeof(*render));
   cmd->direct_resolve_candidate = NULL;
   cmd->direct_resolve_candidate_count = 0;
   cmd->direct_resolve_disqualified = false;
   render->active = true;
   if (getenv("LOONGVK_ERR_LINE"))
      fprintf(stderr, "begin: set active\n");
   render->flags = pRenderingInfo->flags;
   render->area = pRenderingInfo->renderArea;
   render->layer_count = pRenderingInfo->layerCount;
   render->view_mask = view_mask;
   render->color_count = pRenderingInfo->colorAttachmentCount;
   for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; i++)
      loongvk_set_render_attachment(&render->color[i],
                                    &pRenderingInfo->pColorAttachments[i]);
   /* The depth slot carries the combined/stencil surface unless its view
    * is stencil-only (S8 in both slots through the legacy lowering); a
    * stencil-only view in the depth slot is not a depth attachment. */
   const bool depth_slot_real_depth =
      depth && depth->imageView != VK_NULL_HANDLE &&
      (!depth_view ||
       (depth_view->vk.aspects & VK_IMAGE_ASPECT_DEPTH_BIT));
   loongvk_set_render_attachment(&render->depth,
                                 depth_slot_real_depth ? depth : stencil);
   for (uint32_t i = 0; i < render->color_count; i++) {
      if (render->color[i].view &&
          (render->color[i].view->vk.layer_count < layer_span ||
           (render->color[i].resolve_view &&
            render->color[i].resolve_view->vk.layer_count <
               layer_span))) {
         render->active = false;
         loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
   }
   if (render->depth.view &&
       render->depth.view->vk.layer_count < layer_span) {
      render->active = false;
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if ((!depth || depth->imageView == VK_NULL_HANDLE) && render->depth.view)
      render->depth.load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
   /* The stencil slot is only a stencil attachment when its view carries the
    * stencil aspect.  A view that does not (the depth-only view the
    * shaderrender depth cases bind in both slots) has no stencil plane, so
    * its load/store/resolve state must not be programmed: programming it is
    * what faulted the GPU before this guard existed. */
   const bool stencil_slot_has_aspect =
      stencil_view &&
      (stencil_view->vk.aspects & VK_IMAGE_ASPECT_STENCIL_BIT);
   if (stencil && stencil->imageView != VK_NULL_HANDLE &&
       stencil_slot_has_aspect) {
      render->stencil_layout = stencil->imageLayout;
      render->stencil_load_op = loongvk_normalize_load_op(stencil->loadOp);
      render->stencil_store_op = loongvk_normalize_store_op(stencil->storeOp);
      render->stencil_clear_value =
         stencil->clearValue.depthStencil.stencil & 0xff;
      render->depth.clear_value.depthStencil.stencil =
         stencil->clearValue.depthStencil.stencil;
      render->stencil_resolve_mode = stencil->resolveMode;
      render->stencil_resolve_view =
         loongvk_render_view(stencil->resolveImageView);
   }

   for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; i++) {
      const VkRenderingAttachmentInfo *attachment =
         &pRenderingInfo->pColorAttachments[i];
      if ((attachment->resolveMode == VK_RESOLVE_MODE_NONE) !=
             (attachment->resolveImageView == VK_NULL_HANDLE) ||
          (attachment->resolveMode != VK_RESOLVE_MODE_NONE &&
           attachment->imageView == VK_NULL_HANDLE)) {
         render->active = false;
         loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
   }
   if (pRenderingInfo->pDepthAttachment &&
       pRenderingInfo->pDepthAttachment->resolveMode !=
           VK_RESOLVE_MODE_NONE &&
       (!loongvk_resolve_mode_supported(
           pRenderingInfo->pDepthAttachment->resolveMode, false) ||
        pRenderingInfo->pDepthAttachment->resolveImageView ==
           VK_NULL_HANDLE)) {
      render->active = false;
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   /* The stencil slot's resolve takes the same shape the depth gate above
    * accepts (minus AVERAGE, which Vulkan forbids for stencil).  A NONE mode
    * with a leftover resolve image view stays legal. */
   if (stencil && stencil->resolveMode != VK_RESOLVE_MODE_NONE &&
       (!loongvk_resolve_mode_supported(stencil->resolveMode, true) ||
        stencil->resolveImageView == VK_NULL_HANDLE)) {
      render->active = false;
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   struct loongvk_command *command =
      loongvk_cmd_alloc(cmd, LOONGVK_COMMAND_BEGIN_RENDERING);
   if (command)
      command->rendering = *render;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdEndRendering(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   /* An occlusion query may legitimately span render pass boundaries (begin
    * query, draw inside a pass, end pass, end query); the submit side scopes
    * draws into the open query from the command stream, so no active-query
    * check belongs here. */
   if (!cmd->state.render.active) {
      loongvk_cmd_error(cmd, VK_ERROR_UNKNOWN);
      return;
   }
   struct loongvk_rendering_state *render = &cmd->state.render;
   if (render->flags & VK_RENDERING_SUSPENDING_BIT) {
      cmd->direct_resolve_candidate = NULL;
      cmd->direct_resolve_candidate_count = 0;
      cmd->direct_resolve_disqualified = false;
      render->active = false;
      return;
   }
   const bool direct_uint_resolve =
      loongvk_finalize_direct_uint_resolve(cmd);
   cmd->direct_resolve_candidate = NULL;
   cmd->direct_resolve_candidate_count = 0;
   cmd->direct_resolve_disqualified = false;
   /* The attachment resolves below are ordinary GPU work recorded into this
    * same command buffer, and the meta resolve path opens a rendering scope of
    * its own.  A command buffer can only be inside one scope at a time -
    * loongvk_CmdBeginRendering rejects a nested begin with
    * VK_ERROR_FEATURE_NOT_PRESENT - so the application's scope is closed here
    * and the loop below runs from a snapshot, because opening the meta scope
    * memsets cmd->state.render.
    *
    * Leaving the scope open makes the meta begin fail, the meta's own
    * loongvk_CmdEndRendering resolves the outer attachment a second time, and
    * the two functions recurse until the stack overflows. */
   struct loongvk_rendering_state resolve_state = *render;
   render->active = false;
   for (uint32_t i = 0; i < resolve_state.color_count; i++) {
      const struct loongvk_render_attachment *attachment =
         &resolve_state.color[i];
      if (attachment->resolve_mode == VK_RESOLVE_MODE_NONE)
         continue;
      if (direct_uint_resolve && i == 0)
         continue;

      struct loongvk_image *src = container_of(
         attachment->view->vk.image, struct loongvk_image, vk);
      struct loongvk_image *dst = container_of(
         attachment->resolve_view->vk.image, struct loongvk_image, vk);
      const uint32_t layer_span = loongvk_rendering_layer_span(&resolve_state);
      for (uint32_t layer = 0; layer < layer_span; layer++) {
         if (resolve_state.view_mask &&
             !(resolve_state.view_mask & BITFIELD_BIT(layer)))
            continue;
         const VkImageResolve2 region = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
            .srcSubresource = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .mipLevel = attachment->view->vk.base_mip_level,
               .baseArrayLayer =
                  attachment->view->vk.base_array_layer + layer,
               .layerCount = 1,
            },
            .srcOffset = {resolve_state.area.offset.x, resolve_state.area.offset.y, 0},
            .dstSubresource = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .mipLevel = attachment->resolve_view->vk.base_mip_level,
               .baseArrayLayer =
                  attachment->resolve_view->vk.base_array_layer + layer,
               .layerCount = 1,
            },
            .dstOffset = {resolve_state.area.offset.x, resolve_state.area.offset.y, 0},
            .extent = {resolve_state.area.extent.width,
                       resolve_state.area.extent.height, 1},
         };
         if (!loongvk_cmd_resolve_image(cmd, src, dst, &region,
                                        attachment->resolve_mode, false)) {
            return;
         }
      }
   }
   /* Depth resolve: the CPU open-carrier resolve serves SAMPLE_ZERO always and
    * MIN/MAX/AVERAGE once LOONGVK_DSR_MODES enables them (loongvk_meta.c
    * combines the four carrier words; the advertisement in
    * loongvk_physical_device.c follows the same knob). */
   if (loongvk_resolve_mode_supported(resolve_state.depth.resolve_mode,
                                      false) &&
       resolve_state.depth.resolve_view) {
      struct loongvk_image *dsrc = container_of(
         resolve_state.depth.view->vk.image, struct loongvk_image, vk);
      struct loongvk_image *ddst = container_of(
         resolve_state.depth.resolve_view->vk.image, struct loongvk_image, vk);
      const uint32_t layer_span = loongvk_rendering_layer_span(&resolve_state);
      for (uint32_t layer = 0; layer < layer_span; layer++) {
         if (resolve_state.view_mask &&
             !(resolve_state.view_mask & BITFIELD_BIT(layer)))
            continue;
         const VkImageResolve2 region = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
            .srcSubresource = {
               .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
               .mipLevel = resolve_state.depth.view->vk.base_mip_level,
               .baseArrayLayer =
                  resolve_state.depth.view->vk.base_array_layer + layer,
               .layerCount = 1,
            },
            .srcOffset = {resolve_state.area.offset.x, resolve_state.area.offset.y, 0},
            .dstSubresource = {
               .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
               .mipLevel =
                  resolve_state.depth.resolve_view->vk.base_mip_level,
               .baseArrayLayer =
                  resolve_state.depth.resolve_view->vk.base_array_layer + layer,
               .layerCount = 1,
            },
            .dstOffset = {resolve_state.area.offset.x, resolve_state.area.offset.y, 0},
            .extent = {resolve_state.area.extent.width,
                       resolve_state.area.extent.height, 1},
         };
         if (!loongvk_cmd_resolve_image(cmd, dsrc, ddst, &region,
                                        resolve_state.depth.resolve_mode,
                                        false)) {
            return;
         }
      }
   }
   /* Stencil resolve (SAMPLE_ZERO only, accepted at BeginRendering): the
    * stencil sample-0 bits live in the same carrier word as depth on every
    * 4x depth/stencil surface this driver lays out (the copy above reads
    * exactly that word), so the stencil aspect reuses the depth resolve.
    * The source view is the one the depth slot holds: for a combined D24S8
    * attachment that is the combined view, and for a stencil-only (S8)
    * attachment the legacy lowering puts the stencil view in both slots. */
   if (loongvk_resolve_mode_supported(resolve_state.stencil_resolve_mode,
                                      true) &&
       resolve_state.stencil_resolve_view &&
       resolve_state.depth.view) {
      struct loongvk_image *ssrc = container_of(
         resolve_state.depth.view->vk.image, struct loongvk_image, vk);
      struct loongvk_image *sdst = container_of(
         resolve_state.stencil_resolve_view->vk.image, struct loongvk_image,
         vk);
      const uint32_t layer_span = loongvk_rendering_layer_span(&resolve_state);
      for (uint32_t layer = 0; layer < layer_span; layer++) {
         if (resolve_state.view_mask &&
             !(resolve_state.view_mask & BITFIELD_BIT(layer)))
            continue;
         const VkImageResolve2 region = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
            .srcSubresource = {
               .aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT,
               .mipLevel = resolve_state.depth.view->vk.base_mip_level,
               .baseArrayLayer =
                  resolve_state.depth.view->vk.base_array_layer + layer,
               .layerCount = 1,
            },
            .srcOffset = {resolve_state.area.offset.x, resolve_state.area.offset.y, 0},
            .dstSubresource = {
               .aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT,
               .mipLevel =
                  resolve_state.stencil_resolve_view->vk.base_mip_level,
               .baseArrayLayer =
                  resolve_state.stencil_resolve_view->vk.base_array_layer +
                  layer,
               .layerCount = 1,
            },
            .dstOffset = {resolve_state.area.offset.x, resolve_state.area.offset.y, 0},
            .extent = {resolve_state.area.extent.width,
                       resolve_state.area.extent.height, 1},
         };
         if (!loongvk_cmd_resolve_image(cmd, ssrc, sdst, &region,
                                        resolve_state.stencil_resolve_mode,
                                        false)) {
            return;
         }
      }
   }
   render->active = false;
}

static void
loongvk_bind_vertex_buffers(struct loongvk_cmd_buffer *cmd,
                            uint32_t first_binding, uint32_t binding_count,
                            const VkBuffer *buffers,
                            const VkDeviceSize *offsets,
                            const VkDeviceSize *sizes,
                            const VkDeviceSize *strides)
{
   if (first_binding > LOONGVK_MAX_VERTEX_BINDINGS ||
       binding_count > LOONGVK_MAX_VERTEX_BINDINGS - first_binding) {
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   for (uint32_t i = 0; i < binding_count; i++) {
      const uint32_t binding = first_binding + i;
      struct loongvk_bound_vertex_buffer *bound =
         &cmd->state.vertex_buffers[binding];
      memset(bound, 0, sizeof(*bound));
      if (buffers[i] == VK_NULL_HANDLE)
         continue;

      struct loongvk_buffer *buffer =
         loongvk_buffer_from_handle(buffers[i]);
      const uint64_t offset = offsets[i];
      if (!buffer->binding.bo || offset > buffer->vk.size) {
         loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }

      uint64_t size = sizes && sizes[i] != VK_WHOLE_SIZE
                         ? sizes[i] : buffer->vk.size - offset;
      if (size > buffer->vk.size - offset ||
          (strides && strides[i] > UINT32_MAX)) {
         loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }

      bound->buffer = buffer;
      bound->address = buffer->binding.address + offset;
      bound->size = size;
      bound->offset = offset;
      if (strides)
         bound->stride = strides[i];
   }

   if (strides)
      vk_cmd_set_vertex_binding_strides(&cmd->vk, first_binding,
                                        binding_count, strides);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdBindVertexBuffers(VkCommandBuffer commandBuffer,
                             uint32_t firstBinding, uint32_t bindingCount,
                             const VkBuffer *pBuffers,
                             const VkDeviceSize *pOffsets)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   loongvk_bind_vertex_buffers(cmd, firstBinding, bindingCount, pBuffers,
                               pOffsets, NULL, NULL);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdBindVertexBuffers2(VkCommandBuffer commandBuffer,
                              uint32_t firstBinding, uint32_t bindingCount,
                              const VkBuffer *pBuffers,
                              const VkDeviceSize *pOffsets,
                              const VkDeviceSize *pSizes,
                              const VkDeviceSize *pStrides)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   loongvk_bind_vertex_buffers(cmd, firstBinding, bindingCount, pBuffers,
                               pOffsets, pSizes, pStrides);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdBindVertexBuffers3KHR(
   VkCommandBuffer commandBuffer, uint32_t firstBinding,
   uint32_t bindingCount, const VkBindVertexBuffer3InfoKHR *pBindingInfos)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   if (firstBinding > LOONGVK_MAX_VERTEX_BINDINGS ||
       bindingCount > LOONGVK_MAX_VERTEX_BINDINGS - firstBinding) {
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   struct loongvk_device *device =
      container_of(cmd->vk.base.device, struct loongvk_device, vk);
   for (uint32_t i = 0; i < bindingCount; i++) {
      struct loongvk_bound_vertex_buffer *bound =
         &cmd->state.vertex_buffers[firstBinding + i];
      const VkStridedDeviceAddressRangeKHR range =
         pBindingInfos[i].addressRange;
      struct loongvk_buffer *buffer = NULL;
      uint64_t offset = 0;
      /* Resolve the address through the VA->buffer registry and take the same
       * path as the buffer-form bind (validation included). */
      if (!range.address ||
          !loongvk_buffer_from_device_address(device, range.address, &buffer,
                                              &offset)) {
         loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      VkBuffer handle = loongvk_buffer_to_handle(buffer);
      loongvk_bind_vertex_buffers(cmd, firstBinding + i, 1, &handle, &offset,
                                  &range.size,
                                  pBindingInfos[i].setStride ? &range.stride
                                                             : NULL);
   }
   vk_cmd_set_vertex_binding_strides2(&cmd->vk, firstBinding, bindingCount,
                                      pBindingInfos);
}

static void
loongvk_bind_index_buffer(struct loongvk_cmd_buffer *cmd,
                          struct loongvk_buffer *buffer, uint64_t offset,
                          uint64_t size, VkIndexType type)
{
   memset(&cmd->state.index, 0, sizeof(cmd->state.index));
   if (type != VK_INDEX_TYPE_UINT8 && type != VK_INDEX_TYPE_UINT16 &&
       type != VK_INDEX_TYPE_UINT32) {
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (!buffer) {
      const struct vk_device *device = cmd->vk.base.device;
      if (device->enabled_features.maintenance6 && !offset && !size) {
         cmd->state.index.type = type;
         cmd->state.index.null_bound = true;
         vk_cmd_set_index_buffer_type(&cmd->vk, type);
      }
      return;
   }
   if (!buffer->binding.bo || offset > buffer->vk.size ||
       size > buffer->vk.size - offset) {
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   cmd->state.index = (struct loongvk_bound_index_buffer) {
      .buffer = buffer,
      .address = buffer->binding.address + offset,
      .size = size,
      .offset = offset,
      .type = type,
   };
   vk_cmd_set_index_buffer_type(&cmd->vk, type);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdBindIndexBuffer(VkCommandBuffer commandBuffer, VkBuffer buffer,
                           VkDeviceSize offset, VkIndexType indexType)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_buffer, index, buffer);
   const uint64_t size = index ? index->vk.size - MIN2(offset, index->vk.size)
                               : 0;
   loongvk_bind_index_buffer(cmd, index, offset, size, indexType);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdBindIndexBuffer2(VkCommandBuffer commandBuffer, VkBuffer buffer,
                            VkDeviceSize offset, VkDeviceSize size,
                            VkIndexType indexType)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_buffer, index, buffer);
   if (index && size == VK_WHOLE_SIZE)
      size = index->vk.size - MIN2(offset, index->vk.size);
   loongvk_bind_index_buffer(cmd, index, offset, size, indexType);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdBindIndexBuffer3KHR(VkCommandBuffer commandBuffer,
                               const VkBindIndexBuffer3InfoKHR *pInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   struct loongvk_device *device =
      container_of(cmd->vk.base.device, struct loongvk_device, vk);
   struct loongvk_buffer *buffer = NULL;
   uint64_t offset = 0;
   /* Resolve through the VA->buffer registry; the delegated bind re-checks the
    * type, the range and the BO. */
   if (!pInfo || !pInfo->addressRange.address ||
       !loongvk_buffer_from_device_address(device,
                                           pInfo->addressRange.address,
                                           &buffer, &offset)) {
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   loongvk_bind_index_buffer(cmd, buffer, offset, pInfo->addressRange.size,
                             pInfo->indexType);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdBindDescriptorSets2KHR(
   VkCommandBuffer commandBuffer,
   const VkBindDescriptorSetsInfo *pBindDescriptorSetsInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   /* Compute binds with VK_SHADER_STAGE_COMPUTE_BIT, not an ALL_GRAPHICS bit;
    * see the note in loongvk_CmdPushDescriptorSet2KHR. */
   if (!(pBindDescriptorSetsInfo->stageFlags &
         (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT)) ||
       pBindDescriptorSetsInfo->firstSet > LOONGVK_MAX_DESCRIPTOR_SETS ||
       pBindDescriptorSetsInfo->descriptorSetCount >
          LOONGVK_MAX_DESCRIPTOR_SETS - pBindDescriptorSetsInfo->firstSet) {
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   uint32_t next_dynamic = 0;
   for (uint32_t i = 0; i < pBindDescriptorSetsInfo->descriptorSetCount; i++) {
      const uint32_t index = pBindDescriptorSetsInfo->firstSet + i;
      struct loongvk_descriptor_set *set = loongvk_descriptor_set_from_handle(
         pBindDescriptorSetsInfo->pDescriptorSets[i]);
      const uint32_t count = set->layout->vk.dynamic_descriptor_count;
      if (count > LOONGVK_MAX_DYNAMIC_OFFSETS ||
          count > pBindDescriptorSetsInfo->dynamicOffsetCount -
                     MIN2(next_dynamic,
                          pBindDescriptorSetsInfo->dynamicOffsetCount)) {
         loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      cmd->state.descriptors.sets[index] = set;
      cmd->state.descriptors.dynamic_offset_count[index] = count;
      memcpy(cmd->state.descriptors.dynamic_offsets[index],
             &pBindDescriptorSetsInfo->pDynamicOffsets[next_dynamic],
             count * sizeof(uint32_t));
      next_dynamic += count;
   }
   if (next_dynamic != pBindDescriptorSetsInfo->dynamicOffsetCount)
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdBindDescriptorSets(VkCommandBuffer commandBuffer,
                              VkPipelineBindPoint pipelineBindPoint,
                              VkPipelineLayout layout, uint32_t firstSet,
                              uint32_t descriptorSetCount,
                              const VkDescriptorSet *pDescriptorSets,
                              uint32_t dynamicOffsetCount,
                              const uint32_t *pDynamicOffsets)
{
   const VkBindDescriptorSetsInfo info = {
      .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
      .stageFlags = pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS
                       ? VK_SHADER_STAGE_ALL_GRAPHICS
                       : (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE
                             ? VK_SHADER_STAGE_COMPUTE_BIT
                             : 0),
      .layout = layout,
      .firstSet = firstSet,
      .descriptorSetCount = descriptorSetCount,
      .pDescriptorSets = pDescriptorSets,
      .dynamicOffsetCount = dynamicOffsetCount,
      .pDynamicOffsets = pDynamicOffsets,
   };
   loongvk_CmdBindDescriptorSets2KHR(commandBuffer, &info);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdPushConstants2KHR(
   VkCommandBuffer commandBuffer,
   const VkPushConstantsInfo *pPushConstantsInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   /* Push constants are stage-agnostic here: the driver stages one window and
    * the compute path uses it too, so accept a compute-only stage flag. */
   if (!(pPushConstantsInfo->stageFlags &
         (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT)) ||
       pPushConstantsInfo->offset > LOONGVK_MAX_PUSH_CONSTANTS ||
       pPushConstantsInfo->size >
          LOONGVK_MAX_PUSH_CONSTANTS - pPushConstantsInfo->offset) {
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   memcpy(&cmd->state.push_constants[pPushConstantsInfo->offset],
          pPushConstantsInfo->pValues, pPushConstantsInfo->size);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdPushConstants(VkCommandBuffer commandBuffer,
                         VkPipelineLayout layout,
                         VkShaderStageFlags stageFlags, uint32_t offset,
                         uint32_t size, const void *pValues)
{
   const VkPushConstantsInfo info = {
      .sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
      .layout = layout,
      .stageFlags = stageFlags,
      .offset = offset,
      .size = size,
      .pValues = pValues,
   };
   loongvk_CmdPushConstants2KHR(commandBuffer, &info);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdBeginConditionalRenderingEXT(
   VkCommandBuffer commandBuffer,
   const VkConditionalRenderingBeginInfoEXT *pConditionalRenderingBegin)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_buffer, buffer,
                  pConditionalRenderingBegin->buffer);
   const uint64_t offset = pConditionalRenderingBegin->offset;

   if (cmd->state.conditional_rendering.active || !buffer ||
       !buffer->binding.bo ||
       !(buffer->vk.usage & VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT) ||
       (offset & 3) || offset > buffer->vk.size ||
       sizeof(uint32_t) > buffer->vk.size - offset ||
       (pConditionalRenderingBegin->flags &
        ~VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT)) {
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   cmd->state.conditional_rendering =
      (struct loongvk_conditional_rendering_state) {
         .buffer = buffer,
         .offset = offset,
         .active = true,
         .inverted = pConditionalRenderingBegin->flags &
                     VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT,
      };
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdEndConditionalRenderingEXT(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   if (!cmd->state.conditional_rendering.active) {
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   memset(&cmd->state.conditional_rendering, 0,
          sizeof(cmd->state.conditional_rendering));
}

static bool
loongvk_capture_draw_state(struct loongvk_cmd_buffer *cmd, bool indexed,
                           struct loongvk_draw_command *draw)
{
   if (getenv("LOONGVK_ERR_LINE"))
      fprintf(stderr, "capture: active=%d vs=%p fs=%p indexed=%d\n",
              (int)cmd->state.render.active,
              (void *)cmd->shaders[MESA_SHADER_VERTEX],
              (void *)cmd->shaders[MESA_SHADER_FRAGMENT], indexed);
   if (!cmd->state.render.active ||
       !cmd->shaders[MESA_SHADER_VERTEX] ||
       (indexed && !cmd->state.index.buffer &&
        !cmd->state.index.null_bound)) {
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }

   struct loongvk_shader_code *gs_code =
      cmd->shaders[MESA_SHADER_GEOMETRY]
         ? &cmd->shaders[MESA_SHADER_GEOMETRY]->code
         : NULL;
   /* A graphics pipeline may omit the fragment stage: Vulkan then skips the
    * fragment shader but still runs the depth/stencil tests.  Both the ABI and
    * loongvk_draw_state_valid need a fragment stage, so any pipeline without
    * one - geometry-only or depth-only - gets the driver-baked empty FS, the
    * same device-resident substitution the point-passthrough meta GS uses. */
   struct loongvk_shader_code *fs_code =
      cmd->shaders[MESA_SHADER_FRAGMENT]
         ? &cmd->shaders[MESA_SHADER_FRAGMENT]->code
         : NULL;
   if (!fs_code) {
      struct loongvk_device *device = container_of(
         cmd->vk.base.device, struct loongvk_device, vk);
      VkResult result = loongvk_meta_get_empty_fs_shader(
         device, cmd->vk.dynamic_graphics_state.ms.rasterization_samples,
         &fs_code);
      if (result != VK_SUCCESS) {
         loongvk_cmd_error(cmd, result);
         return false;
      }
   }
   /* The LG200 plain point-list path never rasterizes, so install the
    * pass-through point GS for POINT_LIST pipelines without a user geometry
    * shader.  The meta consumes its position through the VAR1 mirror slot, so
    * the pipeline's generic outputs must stay inside {VAR0}; wider pipelines
    * keep the plain (blank) point path. */
   bool meta_gs = false;
   if (cmd->shaders[MESA_SHADER_FRAGMENT] && !gs_code &&
       cmd->vk.dynamic_graphics_state.ia.primitive_topology ==
             MESA_PRIM_POINTS) {
      struct loongvk_device *device = container_of(
         cmd->vk.base.device, struct loongvk_device, vk);
      const uint64_t vs_slots =
         cmd->shaders[MESA_SHADER_VERTEX]->code.binary.info.varying_outputs.slots;
      const uint64_t generic_mask = ~(uint64_t)0 << VARYING_SLOT_VAR0;
      /* The passthrough GS must drop points with NDC z < 0 when the pipeline
       * clips at the near plane: the hardware has no native near clip and the
       * GS loses the VS's synthetic clip channel. */
      const bool clip_near =
         loongvk_depth_clip_active(&cmd->vk.dynamic_graphics_state.rs);
      if (!(vs_slots & generic_mask & ~VARYING_BIT_VAR(0)) &&
          loongvk_meta_get_point_gs_shader(device, clip_near,
                                           &gs_code) == VK_SUCCESS)
         meta_gs = gs_code != NULL;
      else
         gs_code = NULL;
   }
   *draw = (struct loongvk_draw_command) {
      .indexed = indexed,
      .gs = gs_code,
      /* Layer staged for the shader; the per-draw execution path
       * (loongvk_execute_draw_with_query) overwrites it with the array layer
       * each submission renders into. */
      .layer_filter = 0,
      .fs = fs_code,
      .state = cmd->state,
      .vertex_input = *cmd->vk.dynamic_graphics_state.vi,
      .input_assembly = cmd->vk.dynamic_graphics_state.ia,
      .viewport = cmd->vk.dynamic_graphics_state.vp,
      .rasterization = cmd->vk.dynamic_graphics_state.rs,
      .depth_stencil = cmd->vk.dynamic_graphics_state.ds,
      .color_blend = cmd->vk.dynamic_graphics_state.cb,
      .rasterization_samples =
         cmd->vk.dynamic_graphics_state.ms.rasterization_samples,
      .sample_mask = cmd->vk.dynamic_graphics_state.ms.sample_mask,
      .alpha_to_coverage =
         cmd->vk.dynamic_graphics_state.ms.alpha_to_coverage_enable,
      .sample_shading_enable =
         cmd->vk.dynamic_graphics_state.ms.sample_shading_enable,
   };
   /* When blend enable, equation, write mask, and advanced blend are all
    * dynamic, Vulkan ignores the pipeline color-blend attachmentCount.  The
    * common runtime keeps all attachment slots live in that case; use the
    * active rendering contract as the effective count consumed by LG200. */
   draw->color_blend.attachment_count = draw->state.render.color_count;
   memcpy(draw->color_map, cmd->vk.dynamic_graphics_state.cal.color_map,
          MIN2(sizeof(draw->color_map),
               sizeof(cmd->vk.dynamic_graphics_state.cal.color_map)));
   memcpy(draw->vi_binding_strides,
          cmd->vk.dynamic_graphics_state.vi_binding_strides,
          sizeof(draw->vi_binding_strides));
   /* The runtime may leave the extended rasterization fields (conservative mode
    * etc.) uninitialized when the pipeline is static and the feature is off;
    * normalize to the disabled values the validator expects. */
   if (draw->rasterization.conservative_mode !=
          VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT &&
       draw->rasterization.conservative_mode !=
          VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT &&
       draw->rasterization.conservative_mode !=
          VK_CONSERVATIVE_RASTERIZATION_MODE_UNDERESTIMATE_EXT)
      draw->rasterization.conservative_mode =
         VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
   if (draw->color_blend.attachment_count == 1 &&
       draw->color_blend.attachments[0].blend_enable &&
       draw->color_blend.attachments[0].color_blend_op >=
          VK_BLEND_OP_ZERO_EXT) {
      /* The advanced-blend shader variant receives a driver-owned linear
       * snapshot at execution time.  Keep capture independent of the target
       * image so the shader never samples an active color attachment. */
      if (draw->state.render.color_count != 1 ||
          !draw->state.render.color[0].view) {
         loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
         return false;
      }
      draw->advanced_blend = true;
   }
   struct loongvk_device *device = container_of(
      cmd->vk.base.device, struct loongvk_device, vk);
   /* The hardware carries sixteen vertex fetch slots; drop the declarations
    * above the window that this vertex stage never reads (DXVK's
    * fixed-function vertex shader declares all eighteen possible inputs).
    * Every consumer of the draw's vertex input - the variant cache key, the
    * variant compile and the descriptor packing - then sees the same, usable
    * set. */
   if (cmd->shaders[MESA_SHADER_VERTEX])
      draw->vertex_input.attributes_valid = loongvk_filter_vertex_attributes(
         cmd->shaders[MESA_SHADER_VERTEX]->vertex_nir,
         draw->vertex_input.attributes_valid);
   /* The vertex variant must honor the geometry-pipeline DS-ring output
    * contract for every draw that carries a geometry stage: the meta point GS
    * and any user geometry shader.  Keying the variant on meta_gs alone makes a
    * static-VI user-GS pipeline compile with the plain vertex contract, and the
    * GS then reads an unpopulated DS ring. */
   const bool geometry_pipeline = meta_gs || gs_code != NULL;
   VkResult result = loongvk_shader_get_vertex_variant(
      device, cmd->shaders[MESA_SHADER_VERTEX], &draw->vertex_input,
      draw->vi_binding_strides, draw->state.vertex_buffers, geometry_pipeline,
      meta_gs, &draw->vs);
   if (result != VK_SUCCESS) {
      loongvk_cmd_error(cmd, result);
      return false;
   }
   return true;
}

static bool
loongvk_direct_uint_resolve_candidate(
   const struct loongvk_cmd_buffer *cmd,
   const struct loongvk_draw_command *draw)
{
   const struct loongvk_rendering_state *render = &draw->state.render;
   const struct loongvk_render_attachment *attachment = &render->color[0];
   const struct loongvk_shader *shader =
      cmd->shaders[MESA_SHADER_FRAGMENT];
   const struct loongvk_image *src = attachment->view
      ? container_of(attachment->view->vk.image, struct loongvk_image, vk)
      : NULL;
   const struct loongvk_image *dst = attachment->resolve_view
      ? container_of(attachment->resolve_view->vk.image,
                     struct loongvk_image, vk)
      : NULL;

   return shader && shader->direct_resolve_code.binary.code &&
          !(render->flags &
            (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)) &&
          render->color_count == 1 &&
          render->layer_count == 1 && render->view_mask == 0 &&
          attachment->view && attachment->resolve_view && src && dst &&
          attachment->view->vk.format == VK_FORMAT_R8G8B8A8_UINT &&
          attachment->resolve_view->vk.format == VK_FORMAT_R8G8B8A8_UINT &&
          src->vk.samples == VK_SAMPLE_COUNT_4_BIT &&
          dst->vk.samples == VK_SAMPLE_COUNT_1_BIT &&
          attachment->resolve_mode == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT &&
          attachment->load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE &&
          attachment->store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE &&
          draw->rasterization_samples == VK_SAMPLE_COUNT_4_BIT &&
          (draw->sample_mask & 0xf) == 0xf &&
          !draw->alpha_to_coverage && !draw->sample_shading_enable &&
          !draw->fs->binary.info.uses_sample_mask &&
          draw->fs->binary.info.fragment_output_slots == 1 &&
          !render->depth.view &&
          draw->color_blend.attachment_count == 1 &&
          !draw->color_blend.logic_op_enable &&
          !draw->color_blend.attachments[0].blend_enable &&
          (draw->color_blend.color_write_enables & 1) &&
          draw->color_blend.attachments[0].write_mask == 0xf;
}

/* Deep-copy one compiled shader code (binary + upload) so the recorded draw
 * survives every pipeline/module/cache teardown. */
static bool
loongvk_draw_snapshot_code(struct loongvk_device *device,
                           const struct loongvk_shader_code *src,
                           struct loongvk_shader_code *dst)
{
   if (!src || !dst)
      return false;
   memset(dst, 0, sizeof(*dst));
   if (!src->binary.code || !src->binary.code_size)
      return false;
   uint32_t *code = malloc(src->binary.code_size);
   if (!code)
      return false;
   memcpy(code, src->binary.code, src->binary.code_size);
   dst->binary = src->binary;
   dst->binary.code = code;
   dst->color_attachment_count = src->color_attachment_count;
   memcpy(dst->color_attachment_formats, src->color_attachment_formats,
          sizeof(dst->color_attachment_formats));
   dst->rasterization_samples = src->rasterization_samples;
   dst->sample_mask = src->sample_mask;
   dst->alpha_to_coverage = src->alpha_to_coverage;
   dst->cube_sampler_set = src->cube_sampler_set;
   dst->cube_sampler_binding = src->cube_sampler_binding;
   memset(&dst->upload, 0, sizeof(dst->upload));
   return true;
}

static bool
loongvk_finalize_direct_uint_resolve(struct loongvk_cmd_buffer *cmd)
{
   if (!cmd->direct_resolve_candidate ||
       !cmd->direct_resolve_candidate_count ||
       cmd->direct_resolve_disqualified)
      return false;

   struct direct_replacement {
      struct loongvk_draw_command *draw;
      struct loongvk_shader_code snapshot;
   };
   struct direct_replacement *replacements = calloc(
      cmd->direct_resolve_candidate_count, sizeof(*replacements));
   if (!replacements)
      return false;

   struct loongvk_device *device = container_of(
      cmd->vk.base.device, struct loongvk_device, vk);
   struct loongvk_draw_command *draw = cmd->direct_resolve_candidate;
   uint32_t prepared = 0;
   while (draw && prepared < cmd->direct_resolve_candidate_count) {
      if (!draw->borrow_shaders[1] ||
          !loongvk_draw_snapshot_code(
             device, &draw->borrow_shaders[1]->direct_resolve_code,
             &replacements[prepared].snapshot))
         break;
      replacements[prepared].draw = draw;
      prepared++;
      draw = draw->next_direct_resolve_candidate;
   }
   if (prepared != cmd->direct_resolve_candidate_count || draw) {
      for (uint32_t i = 0; i < prepared; i++)
         free(replacements[i].snapshot.binary.code);
      free(replacements);
      return false;
   }

   for (uint32_t i = 0; i < prepared; i++) {
      draw = replacements[i].draw;
      if (draw->snapshot_valid[2]) {
         if (draw->snapshot[2].upload.bo)
            loong_shader_upload_destroy(device->ws,
                                        &draw->snapshot[2].upload);
         free(draw->snapshot[2].binary.code);
      }
      draw->snapshot[2] = replacements[i].snapshot;
      draw->snapshot_valid[2] = true;
      draw->fs = &draw->borrow_shaders[1]->direct_resolve_code;
      draw->direct_uint_resolve = true;
   }
   free(replacements);
   return true;
}

static void
loongvk_draw_free_snapshot(struct loongvk_device *device,
                           struct loongvk_draw_command *draw)
{
   for (unsigned i = 0; i < 3; i++) {
      if (!draw->snapshot_valid[i])
         continue;
      if (draw->snapshot[i].upload.bo && !draw->snapshot[i].upload_is_shared)
         loong_shader_upload_destroy(device->ws, &draw->snapshot[i].upload);
      free(draw->snapshot[i].binary.code);
      memset(&draw->snapshot[i], 0, sizeof(draw->snapshot[i]));
      draw->snapshot_valid[i] = false;
   }
}

/* Hold one reference on every object the recorded draw's submission path
 * dereferences (pipeline shaders and bound buffers).  Released in
 * loongvk_cmd_buffer_free_commands. */
static void
loongvk_draw_borrow(struct loongvk_device *device,
                    struct loongvk_cmd_buffer *cmd,
                    struct loongvk_draw_command *draw)
{
   draw->borrow_shaders[0] = cmd->shaders[MESA_SHADER_VERTEX];
   draw->borrow_shaders[1] = cmd->shaders[MESA_SHADER_FRAGMENT];
   /* The point meta GS is device-resident; only a user GS is borrowed. */
   draw->borrow_shaders[2] = cmd->shaders[MESA_SHADER_GEOMETRY];
   for (unsigned i = 0; i < 3; i++) {
      if (draw->borrow_shaders[i])
         draw->borrow_shaders[i]->refcnt++;
   }
   /* Snapshot the shader codes that are actually referenced by this draw.  The
    * point meta GS is device-resident (never torn down), and its pointer
    * identity is what loongvk_draw_state_valid uses to pick the skip-bases link
    * check; snapshotting it would break that identity. */
   const struct loongvk_shader_code *sources[3] = {
      draw->vs, draw->gs, draw->fs,
   };
   const bool meta_point_gs =
      (device->meta.point_gs_shader &&
       draw->gs == &device->meta.point_gs_shader->code) ||
      (device->meta.point_gs_cull_shader &&
       draw->gs == &device->meta.point_gs_cull_shader->code);
   for (unsigned i = 0; i < 3; i++) {
      draw->snapshot_valid[i] =
         sources[i] && !(i == 1 && meta_point_gs) &&
         loongvk_draw_snapshot_code(device, sources[i],
                                    &draw->snapshot[i]);
      if (!draw->snapshot_valid[i])
         continue;
      /* One upload per source code object per command buffer: the binary is
       * identical for every draw that snapshots the same shader, and the
       * upload only has to outlive this command buffer. */
      struct loongvk_shader_upload_entry *entry = NULL;
      for (unsigned u = 0; u < cmd->shader_upload_count; u++) {
         if (cmd->shader_uploads[u].src == sources[i]) {
            entry = &cmd->shader_uploads[u];
            break;
         }
      }
      if (entry == NULL && cmd->shader_upload_count <
                             ARRAY_SIZE(cmd->shader_uploads)) {
         entry = &cmd->shader_uploads[cmd->shader_upload_count];
         char error[160] = {0};
         if (loong_shader_upload_create(device->ws, &sources[i]->binary,
                                        &entry->upload, error,
                                        sizeof(error))) {
            entry = NULL;
         } else {
            entry->src = sources[i];
            entry->valid = true;
            cmd->shader_upload_count++;
         }
      }
      if (entry != NULL && entry->valid) {
         draw->snapshot[i].upload = entry->upload;
         draw->snapshot[i].upload_is_shared = true;
      } else {
         /* Out of upload slots or out of memory: fall back to the source
          * shader, which the borrow refcount above keeps alive. */
         draw->snapshot_valid[i] = false;
      }
   }
   draw->borrow_buffer_count = 0;
#define LOONGVK_BORROW_BUFFER(BUF)                                            \
   do {                                                                       \
      struct loongvk_buffer *b = (BUF);                                      \
      if (b) {                                                                \
         if (b->binding.memory)                                               \
            b->binding.memory->refcnt++;                                      \
         b->refcnt++;                                                         \
         draw->borrow_buffers[draw->borrow_buffer_count++] = b;               \
      }                                                                        \
   } while (0)
   for (uint32_t i = 0; i < LOONGVK_MAX_VERTEX_BINDINGS; i++)
      LOONGVK_BORROW_BUFFER(draw->state.vertex_buffers[i].buffer);
   LOONGVK_BORROW_BUFFER(draw->state.index.buffer);
   if (draw->state.conditional_rendering.active)
      LOONGVK_BORROW_BUFFER(draw->state.conditional_rendering.buffer);
#undef LOONGVK_BORROW_BUFFER
}

static void
loongvk_record_draw(struct loongvk_cmd_buffer *cmd, bool indexed,
                    uint32_t count, uint32_t instance_count,
                    uint32_t first_vertex_or_index, int32_t vertex_offset,
                    uint32_t first_instance, uint32_t draw_id)
{
   if (!count || !instance_count)
      return;

   /* The geometry stage's SIO1 ring holds only a few dozen emitted vertices, so
    * a draw whose input primitive count exceeds that capacity corrupts the
    * tail: the position stays correct while the varyings of the remaining
    * primitives are corrupted.  Split the draw into batches that fit, which is
    * exact for the list topologies where a batch boundary never spans a
    * primitive. */
   const unsigned topology =
      (unsigned)cmd->vk.dynamic_graphics_state.ia.primitive_topology;
   /* This field is the Vulkan enum, not mesa_prim: the previous comparison
    * against MESA_PRIM_* only matched where the two coincide (POINTS is 0 in
    * both), so a triangle list never took the split path. */
   const uint32_t split_limit = loongvk_draw_split_limit(
      topology, cmd->shaders[MESA_SHADER_GEOMETRY] != NULL, instance_count,
      indexed);
   if (getenv("LOONGVK_TRACE_CALL") && count > 256)
      fprintf(stderr,
              "loongvk: record count=%u topo=%u limit=%u indexed=%d\n",
              count, topology, split_limit, (int)indexed);
   if (split_limit && count > split_limit) {
      for (uint32_t off = 0; off < count; off += split_limit) {
         loongvk_record_draw(cmd, indexed, MIN2(split_limit, count - off),
                             instance_count, first_vertex_or_index + off,
                             vertex_offset, first_instance, draw_id);
      }
      return;
   }

   struct loongvk_draw_command draw;
   if (!loongvk_capture_draw_state(cmd, indexed, &draw)) {
      return;
   }
   if (draw.rasterization.rasterizer_discard_enable)
      return;
   /* A static GS with no EmitVertex produces no primitives.  A loop-carried
    * emitter also has zero static sites, but its runtime template dispatch
    * owns the actual emission count and must still reach the hardware. */
   if (draw.gs && draw.gs->binary.info.gs_emit_sites == 0 &&
       !draw.gs->binary.info.gs_dynamic_emit)
      return;

   struct loongvk_command *command =
      loongvk_cmd_alloc(cmd, LOONGVK_COMMAND_DRAW);
   if (!command)
      return;

   draw.count = count;
   draw.instance_count = instance_count;
   draw.first_vertex_or_index = first_vertex_or_index;
   draw.vertex_offset = vertex_offset;
   draw.first_instance = first_instance;
   draw.draw_id = draw_id;
   command->draw = draw;
   struct loongvk_device *device = container_of(
      cmd->vk.base.device, struct loongvk_device, vk);
   loongvk_draw_borrow(device, cmd, &command->draw);
   if (loongvk_direct_uint_resolve_candidate(cmd, &command->draw) &&
       !cmd->direct_resolve_disqualified) {
      command->draw.next_direct_resolve_candidate =
         cmd->direct_resolve_candidate;
      cmd->direct_resolve_candidate = &command->draw;
      cmd->direct_resolve_candidate_count++;
   } else {
      cmd->direct_resolve_disqualified = true;
   }
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdDraw(VkCommandBuffer commandBuffer, uint32_t vertexCount,
                uint32_t instanceCount, uint32_t firstVertex,
                uint32_t firstInstance)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   loongvk_record_draw(cmd, false, vertexCount, instanceCount, firstVertex,
                       0, firstInstance, 0);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdDrawIndexed(VkCommandBuffer commandBuffer, uint32_t indexCount,
                       uint32_t instanceCount, uint32_t firstIndex,
                       int32_t vertexOffset, uint32_t firstInstance)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   loongvk_record_draw(cmd, true, indexCount, instanceCount, firstIndex,
                       vertexOffset, firstInstance, 0);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdDrawMultiEXT(VkCommandBuffer commandBuffer, uint32_t drawCount,
                        const VkMultiDrawInfoEXT *pVertexInfo,
                        uint32_t instanceCount, uint32_t firstInstance,
                        uint32_t stride)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   for (uint32_t i = 0; i < drawCount; i++) {
      const VkMultiDrawInfoEXT *draw =
         (const VkMultiDrawInfoEXT *)((const uint8_t *)pVertexInfo +
                                      (uint64_t)i * stride);
      loongvk_record_draw(cmd, false, draw->vertexCount, instanceCount,
                          draw->firstVertex, 0, firstInstance, i);
   }
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdDrawMultiIndexedEXT(
   VkCommandBuffer commandBuffer, uint32_t drawCount,
   const VkMultiDrawIndexedInfoEXT *pIndexInfo, uint32_t instanceCount,
   uint32_t firstInstance, uint32_t stride, const int32_t *pVertexOffset)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   for (uint32_t i = 0; i < drawCount; i++) {
      const VkMultiDrawIndexedInfoEXT *draw =
         (const VkMultiDrawIndexedInfoEXT *)((const uint8_t *)pIndexInfo +
                                             (uint64_t)i * stride);
      loongvk_record_draw(cmd, true, draw->indexCount, instanceCount,
                          draw->firstIndex,
                          pVertexOffset ? *pVertexOffset : draw->vertexOffset,
                          firstInstance, i);
   }
}

bool
loongvk_indirect_draw_span(bool indexed, uint32_t draw_count,
                           uint32_t stride, uint64_t *span)
{
   if (!span)
      return false;
   if (!draw_count) {
      *span = 0;
      return true;
   }

   const uint64_t command_size = indexed ? sizeof(VkDrawIndexedIndirectCommand)
                                         : sizeof(VkDrawIndirectCommand);
   if (draw_count > 1 && ((stride & 3) || stride < command_size))
      return false;

   const uint64_t effective_stride = draw_count > 1 ? stride : command_size;
   uint64_t tail;
   if (__builtin_mul_overflow((uint64_t)(draw_count - 1), effective_stride,
                              &tail) ||
       __builtin_add_overflow(tail, command_size, span))
      return false;
   return true;
}

static void
loongvk_record_indirect_draw(struct loongvk_cmd_buffer *cmd,
                             struct loongvk_buffer *buffer, uint64_t offset,
                             uint32_t draw_count, uint32_t stride,
                             bool indexed)
{
   if (!draw_count)
      return;

   uint64_t span;
   if (!buffer || !buffer->binding.bo ||
       !(buffer->vk.usage & VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT) ||
       (offset & 3) ||
       !loongvk_indirect_draw_span(indexed, draw_count, stride, &span) ||
       offset > buffer->vk.size || span > buffer->vk.size - offset) {
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   struct loongvk_draw_command draw;
   if (!loongvk_capture_draw_state(cmd, indexed, &draw))
      return;
   if (draw.rasterization.rasterizer_discard_enable)
      return;

   struct loongvk_command *command =
      loongvk_cmd_alloc(cmd, LOONGVK_COMMAND_DRAW_INDIRECT);
   if (!command)
      return;
   command->draw_indirect.buffer = buffer;
   command->draw_indirect.offset = offset;
   command->draw_indirect.draw_count = draw_count;
   command->draw_indirect.stride =
      draw_count > 1 ? stride
                     : indexed ? sizeof(VkDrawIndexedIndirectCommand)
                               : sizeof(VkDrawIndirectCommand);
   command->draw_indirect.draw = draw;
   struct loongvk_device *device = container_of(
      cmd->vk.base.device, struct loongvk_device, vk);
   loongvk_draw_borrow(device, cmd, &command->draw_indirect.draw);
   cmd->direct_resolve_disqualified = true;
   command->draw_indirect.draw
      .borrow_buffers[command->draw_indirect.draw.borrow_buffer_count++] =
      buffer;
   if (buffer->binding.memory)
      buffer->binding.memory->refcnt++;
   buffer->refcnt++;
}

static void
loongvk_record_indirect_draw_count(struct loongvk_cmd_buffer *cmd,
                                   struct loongvk_buffer *buffer,
                                   uint64_t offset,
                                   struct loongvk_buffer *count_buffer,
                                   uint64_t count_offset,
                                   uint32_t max_draw_count, uint32_t stride,
                                   bool indexed)
{
   if (!max_draw_count)
      return;

   uint64_t span;
   if (!buffer || !buffer->binding.bo ||
       !(buffer->vk.usage & VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT) ||
       !count_buffer || !count_buffer->binding.bo ||
       !(count_buffer->vk.usage & VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT) ||
       (offset & 3) || (count_offset & 3) ||
       count_buffer->vk.size < sizeof(uint32_t) ||
       count_offset > count_buffer->vk.size - sizeof(uint32_t) ||
       !loongvk_indirect_draw_span(indexed, max_draw_count, stride, &span) ||
       offset > buffer->vk.size || span > buffer->vk.size - offset) {
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   struct loongvk_draw_command draw;
   if (!loongvk_capture_draw_state(cmd, indexed, &draw))
      return;
   if (draw.rasterization.rasterizer_discard_enable)
      return;

   struct loongvk_command *command =
      loongvk_cmd_alloc(cmd, LOONGVK_COMMAND_DRAW_INDIRECT);
   if (!command)
      return;
   command->draw_indirect.buffer = buffer;
   command->draw_indirect.offset = offset;
   command->draw_indirect.draw_count = max_draw_count;
   command->draw_indirect.stride =
      max_draw_count > 1 ? stride
                         : indexed ? sizeof(VkDrawIndexedIndirectCommand)
                                   : sizeof(VkDrawIndirectCommand);
   command->draw_indirect.count_buffer = count_buffer;
   command->draw_indirect.count_offset = count_offset;
   command->draw_indirect.draw = draw;
   struct loongvk_device *device = container_of(
      cmd->vk.base.device, struct loongvk_device, vk);
   loongvk_draw_borrow(device, cmd, &command->draw_indirect.draw);
   cmd->direct_resolve_disqualified = true;
   struct loongvk_buffer **borrowed =
      command->draw_indirect.draw.borrow_buffers +
      command->draw_indirect.draw.borrow_buffer_count;
   borrowed[0] = buffer;
   borrowed[1] = count_buffer;
   if (buffer->binding.memory)
      buffer->binding.memory->refcnt++;
   buffer->refcnt++;
   if (count_buffer->binding.memory)
      count_buffer->binding.memory->refcnt++;
   count_buffer->refcnt++;
   command->draw_indirect.draw.borrow_buffer_count += 2;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdDrawIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer_handle,
                        VkDeviceSize offset, uint32_t drawCount,
                        uint32_t stride)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_buffer, buffer, buffer_handle);
   loongvk_record_indirect_draw(cmd, buffer, offset, drawCount, stride, false);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdDrawIndexedIndirect(VkCommandBuffer commandBuffer,
                               VkBuffer buffer_handle, VkDeviceSize offset,
                               uint32_t drawCount, uint32_t stride)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_buffer, buffer, buffer_handle);
   loongvk_record_indirect_draw(cmd, buffer, offset, drawCount, stride, true);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdDrawIndirectCount(VkCommandBuffer commandBuffer,
                             VkBuffer buffer_handle, VkDeviceSize offset,
                             VkBuffer count_buffer_handle,
                             VkDeviceSize count_buffer_offset,
                             uint32_t max_draw_count, uint32_t stride)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_buffer, buffer, buffer_handle);
   VK_FROM_HANDLE(loongvk_buffer, count_buffer, count_buffer_handle);
   loongvk_record_indirect_draw_count(cmd, buffer, offset, count_buffer,
                                      count_buffer_offset, max_draw_count,
                                      stride, false);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdDrawIndexedIndirectCount(
   VkCommandBuffer commandBuffer, VkBuffer buffer_handle, VkDeviceSize offset,
   VkBuffer count_buffer_handle, VkDeviceSize count_buffer_offset,
   uint32_t max_draw_count, uint32_t stride)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(loongvk_buffer, buffer, buffer_handle);
   VK_FROM_HANDLE(loongvk_buffer, count_buffer, count_buffer_handle);
   loongvk_record_indirect_draw_count(cmd, buffer, offset, count_buffer,
                                      count_buffer_offset, max_draw_count,
                                      stride, true);
}

/*
 * Address forms of the indirect draws above: the strided range resolves through
 * the VA->buffer registry at record time and the delegated buffer form
 * re-checks everything (alignment, stride, counts, the recorded borrow).  The
 * count range of the Count forms resolves the same way. */
VKAPI_ATTR void VKAPI_CALL
loongvk_CmdDrawIndirect2KHR(VkCommandBuffer commandBuffer,
                            const VkDrawIndirect2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   struct loongvk_device *device =
      container_of(cmd->vk.base.device, struct loongvk_device, vk);
   struct loongvk_buffer *buffer = NULL;
   uint64_t offset = 0;

   if (!pInfo ||
       !loongvk_buffer_from_device_address(device,
                                           pInfo->addressRange.address,
                                           &buffer, &offset)) {
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   loongvk_CmdDrawIndirect(commandBuffer, loongvk_buffer_to_handle(buffer),
                           offset, pInfo->drawCount,
                           (uint32_t)pInfo->addressRange.stride);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdDrawIndexedIndirect2KHR(VkCommandBuffer commandBuffer,
                                   const VkDrawIndirect2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   struct loongvk_device *device =
      container_of(cmd->vk.base.device, struct loongvk_device, vk);
   struct loongvk_buffer *buffer = NULL;
   uint64_t offset = 0;

   if (!pInfo ||
       !loongvk_buffer_from_device_address(device,
                                           pInfo->addressRange.address,
                                           &buffer, &offset)) {
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   loongvk_CmdDrawIndexedIndirect(commandBuffer,
                                  loongvk_buffer_to_handle(buffer), offset,
                                  pInfo->drawCount,
                                  (uint32_t)pInfo->addressRange.stride);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdDrawIndirectCount2KHR(VkCommandBuffer commandBuffer,
                                 const VkDrawIndirectCount2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   struct loongvk_device *device =
      container_of(cmd->vk.base.device, struct loongvk_device, vk);
   struct loongvk_buffer *buffer = NULL, *count_buffer = NULL;
   uint64_t offset = 0, count_offset = 0;

   if (!pInfo ||
       !loongvk_buffer_from_device_address(device,
                                           pInfo->addressRange.address,
                                           &buffer, &offset) ||
       !loongvk_buffer_from_device_address(device,
                                           pInfo->countAddressRange.address,
                                           &count_buffer, &count_offset)) {
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   loongvk_CmdDrawIndirectCount(commandBuffer,
                                loongvk_buffer_to_handle(buffer), offset,
                                loongvk_buffer_to_handle(count_buffer),
                                count_offset, pInfo->maxDrawCount,
                                (uint32_t)pInfo->addressRange.stride);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdDrawIndexedIndirectCount2KHR(
   VkCommandBuffer commandBuffer, const VkDrawIndirectCount2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   struct loongvk_device *device =
      container_of(cmd->vk.base.device, struct loongvk_device, vk);
   struct loongvk_buffer *buffer = NULL, *count_buffer = NULL;
   uint64_t offset = 0, count_offset = 0;

   if (!pInfo ||
       !loongvk_buffer_from_device_address(device,
                                           pInfo->addressRange.address,
                                           &buffer, &offset) ||
       !loongvk_buffer_from_device_address(device,
                                           pInfo->countAddressRange.address,
                                           &count_buffer, &count_offset)) {
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   loongvk_CmdDrawIndexedIndirectCount(
      commandBuffer, loongvk_buffer_to_handle(buffer), offset,
      loongvk_buffer_to_handle(count_buffer), count_offset,
      pInfo->maxDrawCount, (uint32_t)pInfo->addressRange.stride);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdBeginConditionalRendering2EXT(
   VkCommandBuffer commandBuffer,
   const VkConditionalRenderingBeginInfo2EXT *pConditionalRenderingBegin)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   struct loongvk_device *device =
      container_of(cmd->vk.base.device, struct loongvk_device, vk);
   struct loongvk_buffer *buffer = NULL;
   uint64_t offset = 0;

   if (!pConditionalRenderingBegin ||
       !loongvk_buffer_from_device_address(
          device, pConditionalRenderingBegin->addressRange.address, &buffer,
          &offset)) {
      loongvk_cmd_error(cmd, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   VkConditionalRenderingBeginInfoEXT begin = {
      .sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
      .buffer = loongvk_buffer_to_handle(buffer),
      .offset = offset,
      .flags = pConditionalRenderingBegin->flags,
   };
   loongvk_CmdBeginConditionalRenderingEXT(commandBuffer, &begin);
}
