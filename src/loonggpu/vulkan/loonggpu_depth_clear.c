/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * vkCmdClearDepthStencilImage and the depth/stencil LOAD_OP_CLEAR /
 * vkCmdClearAttachments paths fill a depth surface on the host.  For a
 * whole-level clear of every aspect of a single layer the 2D ring (BPIPE)
 * already does that in one packet; every other shape - one aspect of a
 * packed surface, a sub-rectangle, several layers, a multisampled surface -
 * falls through to the per-texel host fill, which costs 40-100 ms on a
 * COD4-sized surface.  The depth unit can write the same value from a
 * full-screen triangle instead.
 *
 * The draw recorded here is the shape validated on hardware:
 *   - viewport depth range collapsed to [value, value], depth clamp on,
 *   - depth test ALWAYS with writes on (depth clear) or off (stencil clear),
 *   - the other aspect's test on with KEEP ops and write mask zero, so it
 *     preserves the bytes it must not touch,
 *   - an empty fragment shader with early_fragment_tests,
 *   - no colour attachments.
 * A stencil clear inverts the masks: depth writes off, stencil REPLACE with
 * a full write mask and the clear value as the reference.
 */
#include "loonggpu_private.h"
#include "loonggpu_entrypoints.h"
#include "loonggpu_depth_clear_shaders.h"
#include "vk_alloc.h"
#include "vk_format.h"
#include "vk_pipeline_cache.h"

/* Views live until the recording is reset, like the resolve views: the
 * recorded draw addresses the surface through them. */
struct loonggpu_depth_clear_view {
   struct loonggpu_depth_clear_view *next;
   VkImageView view;
};

void
loonggpu_cmd_reset_depth_clear_views(struct loonggpu_cmd_buffer *cmd)
{
   VkDevice dev = vk_device_to_handle(cmd->vk.base.device);

   while (cmd->depth_clear_views) {
      struct loonggpu_depth_clear_view *entry = cmd->depth_clear_views;
      cmd->depth_clear_views = entry->next;
      loonggpu_DestroyImageView(dev, entry->view, NULL);
      vk_free(&cmd->vk.pool->alloc, entry);
   }
}

/* The draw is the default now that it is measured and bitexact against the
 * host fill on hardware; LOONVK_DEPTH_CLEAR_GPU=0 selects the host fill and
 * =1 stays the spelling the measurement scripts and tests use. */
bool
loonggpu_depth_clear_gpu_enabled(void)
{
   const char *value = getenv("LOONVK_DEPTH_CLEAR_GPU");

   return !value || strcmp(value, "0") != 0;
}

/* A view over the cleared subresource.  The draw addresses the surface
 * through the view's base layer and format, so one view covers every layer
 * of the clear. */
static VkResult
create_depth_clear_view(struct vk_device *device, struct loonggpu_cmd_buffer *cmd,
                        struct loonggpu_image *image, VkImageAspectFlags aspect,
                        unsigned level, uint32_t base_layer, uint32_t layer_count,
                        VkImageView *view)
{
   const VkImageViewUsageCreateInfo usage = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
      .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
   };
   const VkImageViewCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = &usage,
      .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
      .image = loonggpu_image_to_handle(image),
      .viewType = layer_count > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
      .format = image->vk.format,
      .subresourceRange = {aspect, level, 1, base_layer, layer_count},
   };
   struct loonggpu_image_view *internal =
      vk_image_view_create(device, &info, NULL, sizeof(*internal));

   if (!internal)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   loonggpu_image_view_attach(container_of(device, struct loonggpu_device, vk),
                              internal, image);

   struct loonggpu_depth_clear_view *entry =
      vk_zalloc(&cmd->vk.pool->alloc, sizeof(*entry), 8, VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!entry) {
      loonggpu_DestroyImageView(vk_device_to_handle(device),
                                loonggpu_image_view_to_handle(internal), NULL);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   entry->view = loonggpu_image_view_to_handle(internal);
   entry->next = cmd->depth_clear_views;
   cmd->depth_clear_views = entry;
   *view = entry->view;
   return VK_SUCCESS;
}

static VkResult
create_depth_clear_pipeline(struct loonggpu_device *device, VkFormat format,
                            VkSampleCountFlagBits samples, VkPipeline *pipeline_out)
{
   struct vk_device *vk = &device->vk;
   VkDevice dev = vk_device_to_handle(vk);
   VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
   VkRenderPass pass = VK_NULL_HANDLE;
   VkPipeline pipeline = VK_NULL_HANDLE;
   VkShaderModuleCreateInfo shader = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(depth_clear_vs), .pCode = depth_clear_vs,
   };
   VkResult result = loonggpu_CreateShaderModule(dev, &shader, NULL, &vs);

   if (result != VK_SUCCESS)
      goto out;
   shader.codeSize = sizeof(depth_clear_fs);
   shader.pCode = depth_clear_fs;
   result = loonggpu_CreateShaderModule(dev, &shader, NULL, &fs);
   if (result != VK_SUCCESS)
      goto out;

   /* The pipeline needs the attachment format for its depth/stencil state,
    * but the recorded draw supplies the per-clear state itself, so a render
    * pass with no colour attachment and a single depth/stencil attachment is
    * enough and avoids depending on dynamic rendering being enabled. */
   const VkAttachmentDescription attachment = {
      .format = format, .samples = samples,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE,
      .initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
   };
   const VkAttachmentReference depth_reference = {
      0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
   };
   const VkSubpassDescription subpass = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .pDepthStencilAttachment = &depth_reference,
   };
   const VkRenderPassCreateInfo pass_info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &attachment,
      .subpassCount = 1, .pSubpasses = &subpass,
   };
   result = vk->dispatch_table.CreateRenderPass(dev, &pass_info, NULL, &pass);
   if (result != VK_SUCCESS)
      goto out;

   const VkPipelineShaderStageCreateInfo stages[] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main"},
   };
   const VkPipelineVertexInputStateCreateInfo vertex = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   const VkPipelineInputAssemblyStateCreateInfo assembly = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   const VkPipelineViewportStateCreateInfo viewport = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1, .scissorCount = 1,
   };
   /* No culling: the full-screen triangle winds either way after the
    * viewport transform.  Depth clamp is what keeps a collapsed depth range
    * from rejecting the fragment. */
   const VkPipelineRasterizationStateCreateInfo raster = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .depthClampEnable = VK_TRUE,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo multisample = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = samples,
   };
   const VkStencilOpState stencil = {
      .failOp = VK_STENCIL_OP_KEEP, .passOp = VK_STENCIL_OP_KEEP,
      .depthFailOp = VK_STENCIL_OP_KEEP, .compareOp = VK_COMPARE_OP_ALWAYS,
      .compareMask = 0xff, .writeMask = 0,
   };
   const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS,
      .stencilTestEnable = VK_TRUE, .front = stencil, .back = stencil,
   };
   const VkPipelineColorBlendStateCreateInfo blend = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
   };
   const VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
   const VkPipelineDynamicStateCreateInfo dynamic = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = ARRAY_SIZE(states), .pDynamicStates = states,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = ARRAY_SIZE(stages), .pStages = stages,
      .pVertexInputState = &vertex, .pInputAssemblyState = &assembly,
      .pViewportState = &viewport, .pRasterizationState = &raster,
      .pMultisampleState = &multisample, .pDepthStencilState = &depth_stencil,
      .pColorBlendState = &blend, .pDynamicState = &dynamic,
      .layout = device->depth_clear_layout, .renderPass = pass, .subpass = 0,
   };

   result = loonggpu_CreateGraphicsPipelines(dev,
      device->resolve_cache ? vk_pipeline_cache_to_handle(device->resolve_cache) : VK_NULL_HANDLE,
      1, &info, NULL, &pipeline);
out:
   if (pass)
      vk->dispatch_table.DestroyRenderPass(dev, pass, NULL);
   loonggpu_DestroyShaderModule(dev, fs, NULL);
   loonggpu_DestroyShaderModule(dev, vs, NULL);
   if (result != VK_SUCCESS)
      return result;
   *pipeline_out = pipeline;
   return VK_SUCCESS;
}

/* The program is compiled once per pipeline cache, but the pipeline object
 * itself is only worth building once per format and sample count. */
static VkPipeline
loonggpu_depth_clear_pipeline(struct loonggpu_device *device, VkFormat format,
                              VkSampleCountFlagBits samples)
{
   VkPipeline pipeline = VK_NULL_HANDLE;

   simple_mtx_lock(&device->depth_clear_lock);
   for (unsigned i = 0; i < device->depth_clear_pipeline_count; i++) {
      if (device->depth_clear_pipelines[i].format == format &&
          device->depth_clear_pipelines[i].samples == samples) {
         pipeline = device->depth_clear_pipelines[i].pipeline;
         goto out;
      }
   }
   if (device->depth_clear_pipeline_count == ARRAY_SIZE(device->depth_clear_pipelines))
      goto out;

   VkDevice dev = vk_device_to_handle(&device->vk);
   VkResult result = VK_SUCCESS;
   if (!device->depth_clear_layout) {
      const VkPipelineLayoutCreateInfo layout_info = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      };
      result = loonggpu_CreatePipelineLayout(dev, &layout_info, NULL,
                                             &device->depth_clear_layout);
   }
   if (result == VK_SUCCESS)
      result = create_depth_clear_pipeline(device, format, samples, &pipeline);
   if (result != VK_SUCCESS)
      pipeline = VK_NULL_HANDLE;

   /* A failed shape is remembered as a null pipeline so a clear cannot retry
    * a hopeless compile on every frame; the caller keeps the CPU path. */
   struct loonggpu_depth_clear_pipeline *entry =
      &device->depth_clear_pipelines[device->depth_clear_pipeline_count++];
   *entry = (struct loonggpu_depth_clear_pipeline){
      .format = format, .samples = samples, .pipeline = pipeline,
   };
out:
   simple_mtx_unlock(&device->depth_clear_lock);
   return pipeline;
}

/* One internal draw per cleared layer.  The builder takes the depth and
 * stencil state from these fields, not from the pipeline. */
static bool
record_depth_clear_draw(struct loonggpu_cmd_buffer *cmd, VkImageView view, uint32_t layer,
                        VkRect2D rect, VkClearDepthStencilValue value,
                        VkImageAspectFlags aspects, VkPipeline pipeline, bool has_stencil,
                        bool conditional)
{
   if (!loonggpu_cmd_buffer_reserve(cmd, 1, 0))
      return false;
   struct loonggpu_recorded_command *record =
      loonggpu_cmd_append_query(cmd, LOONGGPU_RECORDED_DRAW);
   if (!record)
      return false;
   record->draw_index = cmd->draw_count;

   VK_FROM_HANDLE(loonggpu_image_view, depth_view, view);
   VK_FROM_HANDLE(loonggpu_pipeline, recorded_pipeline, pipeline);
   const bool writes_depth = aspects & VK_IMAGE_ASPECT_DEPTH_BIT;
   const bool writes_stencil = aspects & VK_IMAGE_ASPECT_STENCIL_BIT;
   struct vk_stencil_test_face_state face = {
      .op = {
         .fail = writes_stencil ? VK_STENCIL_OP_REPLACE : VK_STENCIL_OP_KEEP,
         .pass = writes_stencil ? VK_STENCIL_OP_REPLACE : VK_STENCIL_OP_KEEP,
         .depth_fail = writes_stencil ? VK_STENCIL_OP_REPLACE : VK_STENCIL_OP_KEEP,
         .compare = VK_COMPARE_OP_ALWAYS,
      },
      .compare_mask = 0xff,
      .write_mask = writes_stencil ? 0xff : 0,
      .reference = (uint8_t)value.stencil,
   };
   struct loonggpu_recorded_draw *draw = &cmd->draws[cmd->draw_count++];
   *draw = (struct loonggpu_recorded_draw){
      .pipeline = recorded_pipeline, .topology = recorded_pipeline->topology,
      .color_count = 0,
      .internal_draw = true, .clear_draw = conditional,
      .depth = depth_view,
      /* The view spans the whole cleared range, so the draw selects its
       * slice; one draw per layer writes every one of them. */
      .layer = layer,
      .layer_count = 1,
      .render_area = rect, .scissor = rect,
      /* A stencil clear does not read the depth value, and the application
       * may leave it outside [0,1]; keep the fragment depth in range so the
       * (always-passing, non-writing) depth test cannot reject it. */
      .viewport = {
         .x = rect.offset.x, .y = rect.offset.y,
         .width = rect.extent.width, .height = rect.extent.height,
         .minDepth = writes_depth ? value.depth : 0.5f,
         .maxDepth = writes_depth ? value.depth : 0.5f,
      },
      .vertex_count = 3, .instance_count = 1, .line_width = 1.0f,
      .fill_mode = LG200_FILL_MODE_FILL,
      .depth_clamp_enable = true,
      /* A depth clear writes depth and holds stencil; a stencil clear holds
       * depth and writes stencil.  ALWAYS on both tests keeps the fragment
       * alive without making the held aspect's result depend on its bytes. */
      .depth_test_enable = true,
      .depth_write_enable = writes_depth,
      .depth_compare_op = VK_COMPARE_OP_ALWAYS,
      .stencil_test_enable = has_stencil,
      .stencil_front = face, .stencil_back = face,
   };
   return true;
}

/* Which path did a clear take, and of what shape?  A frame-level answer is
 * the only way to know whether a real title reaches the GPU path, and the
 * shape explains a fallback.  Bounded so a per-frame clear cannot flood the
 * log. */
void
loonggpu_depth_clear_trace(VkImageAspectFlags aspects, unsigned level,
                           uint32_t width, uint32_t height, bool gpu)
{
   static unsigned shown[2];
   const unsigned slot = gpu ? 1 : 0;

   if (!getenv("LOONVK_DEPTH_CLEAR_TRACE") || __atomic_fetch_add(&shown[slot], 1, __ATOMIC_RELAXED) >= 8)
      return;
   fprintf(stderr, "depth_clear: %s level=%u %s %ux%u\n",
           gpu ? "gpu-draw" : "not-a-draw", level,
           aspects == VK_IMAGE_ASPECT_DEPTH_BIT ? "depth" :
           aspects == VK_IMAGE_ASPECT_STENCIL_BIT ? "stencil" : "both",
           width, height);
}

bool
loonggpu_cmd_try_depth_stencil_clear_gpu(struct loonggpu_cmd_buffer *cmd,
                                         struct loonggpu_image *image,
                                         unsigned level, uint32_t base_layer,
                                         uint32_t layer_count, uint32_t x, uint32_t y,
                                         uint32_t width, uint32_t height,
                                         VkImageAspectFlags aspects,
                                         VkClearDepthStencilValue value, bool conditional)
{
   if (!loonggpu_depth_clear_gpu_enabled())
      return false;
   if (!cmd || !image || cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      return false;
   /* The depth unit addresses the surface, so the image has to be resident
    * at a GPU address with the plain 2D layout the draw builder describes. */
   if (image->vk.image_type != VK_IMAGE_TYPE_2D)
      return false;
   if (!image->gpu_va || image->packed_view_shadow || image->planes[0] ||
       image->planes[1] || image->planes[2] || image->compressed_offset)
      return false;
   if (!((image->vk.usage | image->vk.stencil_usage) &
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
      return false;
   /* Multisampled surfaces stay on the host fill: the transfer path refuses to
    * read a 4x depth surface back, so the draw cannot be shown bitexact and an
    * unverified multisample clear is not worth the speed. */
   if (image->vk.samples != VK_SAMPLE_COUNT_1_BIT)
      return false;

   if (!loonggpu_format_depth_info(image->vk.format, &(uint8_t){0}, &(uint32_t){0}))
      return false;
   const VkImageAspectFlags supported = vk_format_aspects(image->vk.format);
   if (!aspects || (aspects & ~(VK_IMAGE_ASPECT_DEPTH_BIT |
                                 VK_IMAGE_ASPECT_STENCIL_BIT)) ||
       (aspects & ~supported))
      return false;

   /* The draw transforms depth through the viewport. Preserve the exact
    * CPU fill for unrestricted values and the negative zero bit pattern. */
   if ((aspects & VK_IMAGE_ASPECT_DEPTH_BIT) &&
       (!(value.depth >= 0.0f && value.depth <= 1.0f) || signbit(value.depth)))
      return false;

   if (level >= image->vk.mip_levels || base_layer >= image->vk.array_layers ||
       !layer_count || layer_count > image->vk.array_layers - base_layer)
      return false;
   const VkExtent3D extent = vk_image_mip_level_extent(&image->vk, level);
   if (!width || !height || (uint64_t)x + width > extent.width ||
       (uint64_t)y + height > extent.height)
      return false;

   struct loonggpu_device *device =
      container_of(cmd->vk.base.device, struct loonggpu_device, vk);
   /* A whole-level clear of every aspect of one layer is already a single
    * 2D-ring packet; recording a draw for it would make that shape slower. */
   if (loonggpu_transfer_depth_fill_supported(device, image, aspects, level,
                                              x, y, width, height))
      return false;

   VkPipeline pipeline = loonggpu_depth_clear_pipeline(device, image->vk.format,
                                                       image->vk.samples);
   if (!pipeline)
      return false;

   const bool has_stencil = vk_format_has_stencil(image->vk.format);
   const VkRect2D rect = {
      .offset = {(int32_t)x, (int32_t)y}, .extent = {width, height},
   };
   VkImageView view = VK_NULL_HANDLE;
   VkResult result = create_depth_clear_view(cmd->vk.base.device, cmd, image, supported,
                                             level, base_layer, layer_count, &view);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return true;
   }
   for (uint32_t layer = 0; layer < layer_count; layer++) {
      if (!record_depth_clear_draw(cmd, view, layer, rect, value, aspects, pipeline,
                                   has_stencil, conditional))
         return true;
   }
   return true;
}

void
loonggpu_depth_clear_finish(struct loonggpu_device *device)
{
   VkDevice dev = vk_device_to_handle(&device->vk);

   for (unsigned i = 0; i < device->depth_clear_pipeline_count; i++) {
      if (device->depth_clear_pipelines[i].pipeline)
         loonggpu_DestroyPipeline(dev, device->depth_clear_pipelines[i].pipeline, NULL);
   }
   device->depth_clear_pipeline_count = 0;
   if (device->depth_clear_layout) {
      loonggpu_DestroyPipelineLayout(dev, device->depth_clear_layout, NULL);
      device->depth_clear_layout = VK_NULL_HANDLE;
   }
   simple_mtx_destroy(&device->depth_clear_lock);
}
