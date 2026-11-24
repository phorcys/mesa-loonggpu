/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */
#include "loonggpu_private.h"
#include "loonggpu_entrypoints.h"
#include "loonggpu_resolve_shaders.h"
#include "vk_alloc.h"
#include "vk_format.h"
#include "vk_pipeline_cache.h"

struct loonggpu_resolve_resources {
   struct loonggpu_resolve_resources *next;
   VkPipeline pipeline;
   VkDescriptorPool pool;
   VkImageView src, dst;
   VkImage scratch;
   VkDeviceMemory scratch_memory;
};

static void
destroy_resolve_resources(struct loonggpu_cmd_buffer *cmd,
                         struct loonggpu_resolve_resources *resources)
{
   VkDevice device = vk_device_to_handle(cmd->vk.base.device);
   loonggpu_DestroyPipeline(device, resources->pipeline, NULL);
   loonggpu_DestroyDescriptorPool(device, resources->pool, NULL);
   loonggpu_DestroyImageView(device, resources->dst, NULL);
   loonggpu_DestroyImageView(device, resources->src, NULL);
   loonggpu_DestroyImage(device, resources->scratch, NULL);
   loonggpu_FreeMemory(device, resources->scratch_memory, NULL);
   vk_free(&cmd->vk.pool->alloc, resources);
}

void
loonggpu_cmd_reset_resolves(struct loonggpu_cmd_buffer *cmd)
{
   while (cmd->resolve_resources) {
      struct loonggpu_resolve_resources *resources = cmd->resolve_resources;
      cmd->resolve_resources = resources->next;
      destroy_resolve_resources(cmd, resources);
   }
}

static VkResult
create_resolve_view(struct vk_device *device, struct loonggpu_image *image,
                    VkFormat format, VkImageSubresourceLayers layers,
                    VkImageUsageFlags usage, VkImageView *view)
{
   /* Resolve samples the source even when the application only requested
    * transfer or attachment usage. The caller supplies the format to resolve. */
   const VkImageViewUsageCreateInfo view_usage = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, .usage = usage,
   };
   const VkImageViewCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = &view_usage, .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
      .image = loonggpu_image_to_handle(image),
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {
         VK_IMAGE_ASPECT_COLOR_BIT, layers.mipLevel, 1, layers.baseArrayLayer, 1,
      },
   };
   struct loonggpu_image_view *internal = vk_image_view_create(device, &info, NULL,
                                                              sizeof(*internal));
   if (!internal)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   loonggpu_image_view_attach(container_of(device, struct loonggpu_device, vk), internal, image);
   *view = loonggpu_image_view_to_handle(internal);
   return VK_SUCCESS;
}

static VkResult
create_resolve_scratch(VkDevice device, VkFormat format, VkExtent3D extent,
                       struct loonggpu_resolve_resources *resources)
{
   const VkImageCreateInfo image = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D, .format = format, .extent = extent,
      .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   VkResult result = loonggpu_CreateImage(device, &image, NULL, &resources->scratch);
   if (result != VK_SUCCESS)
      return result;

   VkMemoryRequirements requirements;
   loonggpu_GetImageMemoryRequirements(device, resources->scratch, &requirements);
   const VkMemoryAllocateInfo allocation = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = requirements.size, .memoryTypeIndex = LOONGGPU_MEMORY_COHERENT,
   };
   result = loonggpu_AllocateMemory(device, &allocation, NULL, &resources->scratch_memory);
   if (result != VK_SUCCESS)
      return result;

   return loonggpu_BindImageMemory(device, resources->scratch, resources->scratch_memory, 0);
}

static VkResult
create_resolve_pipeline(struct vk_device *vk, VkPipelineLayout layout,
                        VkFormat format, VkSampleCountFlagBits sample_count,
                        bool clear, VkPipeline *pipeline)
{
   VkDevice device = vk_device_to_handle(vk);
   VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
   VkRenderPass pass = VK_NULL_HANDLE;
   VkShaderModuleCreateInfo shader = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(resolve_vs), .pCode = resolve_vs,
   };
   VkResult result = loonggpu_CreateShaderModule(device, &shader, NULL, &vs);
   if (result != VK_SUCCESS)
      goto out;
   if (vk_format_is_sint(format)) {
      shader.codeSize = clear ? sizeof(clear_sint_fs) : sizeof(resolve_sint_fs);
      shader.pCode = clear ? clear_sint_fs : resolve_sint_fs;
   } else if (vk_format_is_uint(format)) {
      shader.codeSize = clear ? sizeof(clear_uint_fs) : sizeof(resolve_uint_fs);
      shader.pCode = clear ? clear_uint_fs : resolve_uint_fs;
   } else if (!clear && (format == VK_FORMAT_R32_SFLOAT || format == VK_FORMAT_R32G32_SFLOAT ||
                         format == VK_FORMAT_R32G32B32A32_SFLOAT)) {
      shader.codeSize = sizeof(resolve_fp32_fs);
      shader.pCode = resolve_fp32_fs;
   } else {
      shader.codeSize = clear ? sizeof(clear_fs) : sizeof(resolve_fs);
      shader.pCode = clear ? clear_fs : resolve_fs;
   }
   result = loonggpu_CreateShaderModule(device, &shader, NULL, &fs);
   if (result != VK_SUCCESS)
      goto out;

   const VkAttachmentDescription attachment = {
      .format = format, .samples = sample_count,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
   };
   const VkAttachmentReference reference = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
   const VkSubpassDescription subpass = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1, .pColorAttachments = &reference,
   };
   const VkRenderPassCreateInfo pass_info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &attachment,
      .subpassCount = 1, .pSubpasses = &subpass,
   };
   result = vk->dispatch_table.CreateRenderPass(device, &pass_info, NULL, &pass);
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
   const VkPipelineRasterizationStateCreateInfo raster = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL, .lineWidth = 1.0f,
   };
   const VkPipelineMultisampleStateCreateInfo samples = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = sample_count,
   };
   const VkPipelineColorBlendAttachmentState store = {.colorWriteMask = 0xf};
   const VkPipelineColorBlendStateCreateInfo blend = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &store,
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
      .pMultisampleState = &samples, .pColorBlendState = &blend, .pDynamicState = &dynamic,
      .layout = layout, .renderPass = pass,
   };
   const struct loonggpu_device *dev = container_of(vk, struct loonggpu_device, vk);
   result = loonggpu_CreateGraphicsPipelines(device, vk_pipeline_cache_to_handle(dev->resolve_cache),
                                             1, &info, NULL, pipeline);

out:
   if (pass)
      vk->dispatch_table.DestroyRenderPass(device, pass, NULL);
   loonggpu_DestroyShaderModule(device, fs, NULL);
   loonggpu_DestroyShaderModule(device, vs, NULL);
   return result;
}

static VkResult
record_msaa_draw(struct loonggpu_cmd_buffer *cmd,
                 struct loonggpu_resolve_resources *resources,
                 struct loonggpu_descriptor_set *set, VkRect2D rect,
                 const void *params, uint32_t param_size)
{
   if (!loonggpu_cmd_buffer_reserve(cmd, 1, 0))
      return cmd->vk.record_result;
   struct loonggpu_recorded_command *record =
      loonggpu_cmd_append_query(cmd, LOONGGPU_RECORDED_DRAW);
   if (!record)
      return cmd->vk.record_result;
   record->draw_index = cmd->draw_count;
   VK_FROM_HANDLE(loonggpu_pipeline, pipeline, resources->pipeline);
   VK_FROM_HANDLE(loonggpu_image_view, dst_view, resources->dst);
   struct loonggpu_recorded_draw *draw = &cmd->draws[cmd->draw_count++];
   *draw = (struct loonggpu_recorded_draw){
      .pipeline = pipeline, .topology = pipeline->topology, .colors = {dst_view}, .color_count = 1,
      .internal_draw = true,
      .color_write_mask = {pipeline->blend_color_mask[0]},
      .color_layouts = {VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
      .render_area = rect, .scissor = rect,
      .viewport = {0, 0, dst_view->vk.extent.width, dst_view->vk.extent.height, 0, 1},
      .vertex_count = 3, .instance_count = 1, .line_width = 1.0f,
   };
   if (set) {
      draw->descriptors = (struct loonggpu_descriptor_state){
         .count = 1, .layouts = {pipeline->layout_key},
         .sets = {set}, .pools = {set->pool}, .generations = {set->pool->generation},
         .serials = {set->serial}, .slots = {set->table_slot},
      };
   }
   memcpy(draw->push[LOONGGPU_PUSH_FRAGMENT].data, params, param_size);
   draw->push[LOONGGPU_PUSH_FRAGMENT].size = param_size;
   resources->next = cmd->resolve_resources;
   cmd->resolve_resources = resources;
   return VK_SUCCESS;
}

static VkResult
resolve_color_layer(struct loonggpu_cmd_buffer *cmd,
                    struct loonggpu_image *src, struct loonggpu_image *dst,
                    VkFormat src_format, VkFormat dst_format, const VkImageResolve *region)
{
   struct vk_device *vk = cmd->vk.base.device;
   VkDevice device = vk_device_to_handle(vk);
   VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
   VkPipelineLayout layout = VK_NULL_HANDLE;
   struct loonggpu_resolve_resources *resources =
      vk_zalloc(&cmd->vk.pool->alloc, sizeof(*resources), 8, VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!resources)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   VkResult result = create_resolve_view(vk, src, src_format, region->srcSubresource,
                                        VK_IMAGE_USAGE_SAMPLED_BIT, &resources->src);
   if (result != VK_SUCCESS)
      goto out;

   struct loonggpu_image *target = dst;
   VkImageSubresourceLayers target_subresource = region->dstSubresource;
   VkOffset3D target_offset = region->dstOffset;
   /* The resolve draw uses a 2D attachment. Stage volume slices, dense
    * linear rows and packed backing, then copy into the destination box. */
   if (dst->packed_color || dst->vk.image_type == VK_IMAGE_TYPE_3D ||
       (dst->vk.tiling == VK_IMAGE_TILING_LINEAR &&
        !(dst->vk.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))) {
      result = create_resolve_scratch(device, dst_format, region->extent, resources);
      if (result != VK_SUCCESS)
         goto out;
      target = loonggpu_image_from_handle(resources->scratch);
      target_subresource = (VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      target_offset = (VkOffset3D){0};
   }
   result = create_resolve_view(vk, target, dst_format, target_subresource,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, &resources->dst);
   if (result != VK_SUCCESS)
      goto out;

   const VkDescriptorSetLayoutBinding binding = {
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1, .pBindings = &binding,
   };
   result = loonggpu_CreateDescriptorSetLayout(device, &set_info, NULL, &set_layout);
   if (result != VK_SUCCESS)
      goto out;
   /* Interpolate pixel coordinates using the destination view's extent. */
   const int32_t params[] = {
      region->srcOffset.x - target_offset.x, region->srcOffset.y - target_offset.y,
      u_minify(target->vk.extent.width, target_subresource.mipLevel),
      u_minify(target->vk.extent.height, target_subresource.mipLevel),
   };
   const VkPushConstantRange range = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(params)};
   const VkPipelineLayoutCreateInfo layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &set_layout,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &range,
   };
   result = loonggpu_CreatePipelineLayout(device, &layout_info, NULL, &layout);
   if (result != VK_SUCCESS)
      goto out;
   result = create_resolve_pipeline(vk, layout, dst_format, dst->vk.samples,
                                     false, &resources->pipeline);
   if (result != VK_SUCCESS)
      goto out;

   const VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1};
   const VkDescriptorPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &pool_size,
   };
   result = loonggpu_CreateDescriptorPool(device, &pool_info, NULL, &resources->pool);
   if (result != VK_SUCCESS)
      goto out;
   const VkDescriptorSetAllocateInfo set_alloc = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = resources->pool, .descriptorSetCount = 1, .pSetLayouts = &set_layout,
   };
   VkDescriptorSet set_handle;
   result = loonggpu_AllocateDescriptorSets(device, &set_alloc, &set_handle);
   if (result != VK_SUCCESS)
      goto out;
   const VkDescriptorImageInfo image = {
      .imageView = resources->src, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set_handle, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .descriptorCount = 1, .pImageInfo = &image,
   };
   loonggpu_UpdateDescriptorSets(device, 1, &write, 0, NULL);
   VK_FROM_HANDLE(loonggpu_descriptor_set, set, set_handle);
   if (set->pack_failed) {
      result = VK_ERROR_FORMAT_NOT_SUPPORTED;
      goto out;
   }

   const VkRect2D rect = {
      .offset = {target_offset.x, target_offset.y},
      .extent = {region->extent.width, region->extent.height},
   };
   result = record_msaa_draw(cmd, resources, set, rect, params, sizeof(params));
   if (result == VK_SUCCESS) {
      if (resources->scratch) {
         VkImageCopy copy = {
            .srcSubresource = target_subresource,
            .dstSubresource = region->dstSubresource, .dstOffset = region->dstOffset,
            .extent = region->extent,
         };
         if (dst->vk.image_type == VK_IMAGE_TYPE_3D) {
            copy.dstOffset.z += copy.dstSubresource.baseArrayLayer;
            copy.dstSubresource.baseArrayLayer = 0;
         }
         loonggpu_CmdCopyImage(loonggpu_cmd_buffer_to_handle(cmd), resources->scratch,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, loonggpu_image_to_handle(dst),
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
         result = cmd->vk.record_result;
      }
      resources = NULL;
   }

out:
   loonggpu_DestroyPipelineLayout(device, layout, NULL);
   loonggpu_DestroyDescriptorSetLayout(device, set_layout, NULL);
   if (resources)
      destroy_resolve_resources(cmd, resources);
   return result;
}

VkResult
loonggpu_cmd_resolve_color(struct loonggpu_cmd_buffer *cmd,
                          struct loonggpu_image *src, struct loonggpu_image *dst,
                          VkFormat src_format, VkFormat dst_format, const VkImageResolve *region)
{
   VkImageResolve slice = *region;
   slice.srcSubresource.layerCount = slice.dstSubresource.layerCount = 1;
   for (unsigned layer = 0; layer < region->srcSubresource.layerCount; layer++) {
      slice.srcSubresource.baseArrayLayer = region->srcSubresource.baseArrayLayer + layer;
      slice.dstSubresource.baseArrayLayer = region->dstSubresource.baseArrayLayer + layer;
      VkResult result = resolve_color_layer(cmd, src, dst, src_format, dst_format, &slice);
      if (result != VK_SUCCESS)
         return result;
   }
   return VK_SUCCESS;
}

VkResult
loonggpu_cmd_clear_msaa_color(struct loonggpu_cmd_buffer *cmd,
                               struct loonggpu_image *image, VkFormat format, unsigned layer,
                               VkRect2D rect, const VkClearColorValue *color)
{
   struct vk_device *vk = cmd->vk.base.device;
   VkDevice device = vk_device_to_handle(vk);
   VkPipelineLayout layout = VK_NULL_HANDLE;
   struct loonggpu_resolve_resources *resources =
      vk_zalloc(&cmd->vk.pool->alloc, sizeof(*resources), 8, VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!resources)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   const VkImageSubresourceLayers subresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, layer, 1};
   VkResult result = create_resolve_view(vk, image, format, subresource,
                                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, &resources->dst);
   if (result != VK_SUCCESS)
      goto out;

   const VkPushConstantRange range = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(color->float32)};
   const VkPipelineLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &range,
   };
   result = loonggpu_CreatePipelineLayout(device, &info, NULL, &layout);
   if (result != VK_SUCCESS)
      goto out;
   result = create_resolve_pipeline(vk, layout, format, image->vk.samples,
                                     true, &resources->pipeline);
   if (result != VK_SUCCESS)
      goto out;
   result = record_msaa_draw(cmd, resources, NULL, rect, color->float32, sizeof(color->float32));
   if (result == VK_SUCCESS)
      resources = NULL;

out:
   loonggpu_DestroyPipelineLayout(device, layout, NULL);
   if (resources)
      destroy_resolve_resources(cmd, resources);
   return result;
}
