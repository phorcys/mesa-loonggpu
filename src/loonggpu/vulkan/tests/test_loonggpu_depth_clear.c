/* SPDX-License-Identifier: MIT */
/* The depth/stencil clear records an internal GPU draw only for the shapes
 * the 2D-ring fill cannot cover, so the recorded command stream is the
 * contract this test checks: one draw per cleared layer, no depth
 * clear transfer, and the CPU transfer retained for the shapes the ring
 * fills.  DRM completion stays modeled; nothing here claims GPU execution. */
#define LOONGGPU_TEST_MAPPED_MEMORY
#include "test_loonggpu_cpu_access.c"

static VkImage depth_image(VkDevice dev, VkDeviceMemory memory, uint32_t layers,
                           VkSampleCountFlagBits samples)
{
   VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_D24_UNORM_S8_UINT,
      .extent = {8, 8, 1}, .mipLevels = 1, .arrayLayers = layers,
      .samples = samples, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT};
   VkImage image;
   assert(loonggpu_CreateImage(dev, &ci, NULL, &image) == VK_SUCCESS);
   assert(loonggpu_BindImageMemory(dev, image, memory, 0) == VK_SUCCESS);
   return image;
}

struct clear_check {
   const char *what;
   VkImage image;
   VkImageAspectFlags aspects;
   uint32_t base_layer, layer_count;
   bool gpu;
   uint32_t draws, transfers;
};

static void run_clear(struct runtime_fixture *f, VkCommandPool pool,
                      const struct clear_check *check)
{
   setenv("LOONVK_DEPTH_CLEAR_GPU", check->gpu ? "1" : "0", 1);
   VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .commandBufferCount = 1};
   VkCommandBuffer cb;
   VkDevice dev = loonggpu_device_to_handle(f->device);
   assert(f->device->vk.dispatch_table.AllocateCommandBuffers(dev, &ai, &cb) == VK_SUCCESS);
   VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   assert(loonggpu_BeginCommandBuffer(cb, &bi) == VK_SUCCESS);

   const VkClearDepthStencilValue value = {.depth = 0.5f, .stencil = 0x5a};
   const VkImageSubresourceRange range = {check->aspects, 0, 1, check->base_layer,
                                           check->layer_count};
   loonggpu_CmdClearDepthStencilImage(cb, check->image,
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &value, 1, &range);

   struct loonggpu_cmd_buffer *cmd = loonggpu_cmd_buffer_from_handle(cb);
   assert(cmd->draw_count == check->draws);
   assert(cmd->transfer_count == check->transfers);
   for (uint32_t d = 0; d < check->draws; d++) {
      const struct loonggpu_recorded_draw *draw = &cmd->draws[d];
      assert(draw->internal_draw && !draw->clear_draw && draw->color_count == 0);
      assert(draw->pipeline && draw->pipeline->is_graphics && draw->depth);
      assert(draw->vertex_count == 3 && draw->instance_count == 1);
      assert(draw->viewport.minDepth == value.depth &&
             draw->viewport.maxDepth == value.depth);
      /* The layer is selected through the draw, never through the command. */
      assert(draw->layer == d && draw->depth->vk.base_array_layer == check->base_layer);
   }
   if (check->draws) {
      const struct loonggpu_recorded_draw *depth_draw = &cmd->draws[0];
      if (depth_draw->depth->image->vk.samples == VK_SAMPLE_COUNT_4_BIT)
         assert(depth_draw->depth_test_enable ==
                !!(check->aspects & VK_IMAGE_ASPECT_DEPTH_BIT));
      if (!(check->aspects & VK_IMAGE_ASPECT_STENCIL_BIT)) {
         assert(depth_draw->depth_write_enable);
         assert(depth_draw->stencil_front.write_mask == 0);
         assert(depth_draw->stencil_front.op.pass == VK_STENCIL_OP_KEEP);
      } else {
         assert(depth_draw->depth_write_enable == !!(check->aspects & VK_IMAGE_ASPECT_DEPTH_BIT));
         assert(depth_draw->stencil_front.write_mask == 0xff);
         assert(depth_draw->stencil_front.op.pass == VK_STENCIL_OP_REPLACE);
         assert(depth_draw->stencil_front.reference == 0x5a);
      }
   }
   assert(loonggpu_EndCommandBuffer(cb) == VK_SUCCESS);
   f->device->vk.dispatch_table.FreeCommandBuffers(dev, pool, 1, &cb);
   printf("PASS %s: %u internal draw(s), %u depth-clear transfer(s)\n",
          check->what, check->draws, check->transfers);
}

/* Count only graphics-engine execs: the fill buffer that keeps this
 * submission non-empty goes to the copy path instead. */
static unsigned graphics_execs;
static void capture_graphics_exec(uint32_t queue, uint32_t ibs)
{
   /* A draw submission carries a command stream; the queue barrier that the
    * host-transfer path posts carries none. */
   if (queue == 1 && ibs)
      graphics_execs++;
   model_capture(queue, ibs);
}

static void complete_bind(uint32_t done)
{
   signal_job(done, 1, 0);
   pthread_mutex_lock(&model_lock);
   assert(++node_count < ARRAY_SIZE(nodes)); nodes[node_count].complete = true;
   model_set(done, 0, node_count);
   pthread_mutex_unlock(&model_lock);
}

/* Conditional rendering applies to CmdClearAttachments. The image clear
 * and attachment load operation must execute even when the predicate is false. */
static void conditional_clear(struct runtime_fixture *f, VkImage image)
{
   setenv("LOONVK_DEPTH_CLEAR_GPU", "1", 1);
   VkDevice dev = loonggpu_device_to_handle(f->device);
   VkDeviceMemory pred_mem, fill_mem;
   assert(allocate(f, 16384, 1, 0, 0, -1, NULL, &pred_mem) == VK_SUCCESS);
   assert(allocate(f, 16384, 1, 0, 0, -1, NULL, &fill_mem) == VK_SUCCESS);
   VkBuffer predicate = cache_buffer(dev, pred_mem);
   VkBuffer filler = cache_buffer(dev, fill_mem);
   void *pred = NULL;
   assert(loonggpu_MapMemory(dev, pred_mem, 0, VK_WHOLE_SIZE, 0, &pred) == VK_SUCCESS);
   memset(pred, 0, 4);
   loonggpu_UnmapMemory(dev, pred_mem);

   VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
   VkCommandPool local;
   assert(f->device->vk.dispatch_table.CreateCommandPool(dev, &pci, NULL, &local) == VK_SUCCESS);
   VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = local, .commandBufferCount = 1};
   VkCommandBuffer cb;
   assert(f->device->vk.dispatch_table.AllocateCommandBuffers(dev, &ai, &cb) == VK_SUCCESS);
   const VkClearDepthStencilValue value = {.depth = 0.5f};
   const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
   VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   VkFence fence = runtime_fence(f);
   VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1, .pCommandBuffers = &cb};

   assert(loonggpu_BeginCommandBuffer(cb, &bi) == VK_SUCCESS);
   loonggpu_CmdFillBuffer(cb, filler, 0, 4, 0);
   const VkConditionalRenderingBeginInfoEXT cond = {
      .sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
      .buffer = predicate, .offset = 0,
   };
   loonggpu_CmdBeginConditionalRenderingEXT(cb, &cond);
   loonggpu_CmdClearDepthStencilImage(cb, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                      &value, 1, &range);
   const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image, .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_D24_UNORM_S8_UINT, .subresourceRange = range,
   };
   VkImageView view;
   assert(loonggpu_CreateImageView(dev, &view_info, NULL, &view) == VK_SUCCESS);
   const VkRenderingAttachmentInfo depth = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view, .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue.depthStencil = value,
   };
   const VkRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea.extent = {8, 8},
      .layerCount = 1, .pDepthAttachment = &depth,
   };
   const VkClearAttachment attachment = {
      .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT, .clearValue.depthStencil = value,
   };
   const VkClearRect rect = {.rect.extent = {8, 8}, .layerCount = 1};
   loonggpu_CmdBeginRendering(cb, &rendering);
   loonggpu_CmdClearAttachments(cb, 1, &attachment, 1, &rect);
   loonggpu_CmdEndRendering(cb);
   loonggpu_CmdEndConditionalRenderingEXT(cb);
   assert(loonggpu_EndCommandBuffer(cb) == VK_SUCCESS);

   struct loonggpu_cmd_buffer *recorded = loonggpu_cmd_buffer_from_handle(cb);
   assert(recorded->draw_count == 3);
   assert(!recorded->draws[0].clear_draw && !recorded->draws[1].clear_draw);
   assert(recorded->draws[2].clear_draw);
   graphics_execs = 0;
   exec_capture_hook = capture_graphics_exec;
   assert(loonggpu_QueueSubmit(loonggpu_queue_to_handle(&f->queues[0]), 1, &submit, fence) == VK_SUCCESS);
   assert(loonggpu_WaitForFences(dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(dev) == VK_SUCCESS);
   exec_capture_hook = model_capture;
   /* The two unconditional draws can share a graphics submit. */
   assert(graphics_execs > 0);
   puts("PASS conditional rendering distinguishes image, load-op and attachment clears");

   f->device->vk.dispatch_table.DestroyCommandPool(dev, local, NULL);
   loonggpu_DestroyImageView(dev, view, NULL);
   loonggpu_DestroyFence(dev, fence, NULL);
   loonggpu_DestroyBuffer(dev, predicate, NULL);
   loonggpu_DestroyBuffer(dev, filler, NULL);
   loonggpu_FreeMemory(dev, pred_mem, NULL);
   loonggpu_FreeMemory(dev, fill_mem, NULL);
}

static void
test_clear_elision(struct runtime_fixture *f, VkCommandPool pool, VkImage packed)
{
   VkDevice dev = loonggpu_device_to_handle(f->device);
   VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .commandBufferCount = 1};
   VkCommandBuffer cb;
   assert(f->device->vk.dispatch_table.AllocateCommandBuffers(dev, &ai, &cb) == VK_SUCCESS);
   VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   assert(loonggpu_BeginCommandBuffer(cb, &begin) == VK_SUCCESS);
   struct loonggpu_cmd_buffer *cmd = loonggpu_cmd_buffer_from_handle(cb);
   VkImageSubresourceRange range = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
   VkClearDepthStencilValue value = {.depth = 0.25f};
   setenv("LOONVK_DEPTH_CLEAR_GPU", "0", 1);
   loonggpu_CmdClearDepthStencilImage(cb, packed, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
   value.depth = 1.0f;
   loonggpu_CmdClearDepthStencilImage(cb, packed, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
   assert(cmd->transfer_count == 1 && cmd->transfers[0].fill_words[0] == 0xffffff00u);
   range.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
   loonggpu_CmdClearDepthStencilImage(cb, packed, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
   assert(cmd->transfer_count == 2);
   VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
   loonggpu_CmdPipelineBarrier2(cb, &dep);
   loonggpu_CmdClearDepthStencilImage(cb, packed, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
   assert(cmd->transfer_count == 3);

   setenv("LOONVK_DEPTH_CLEAR_GPU", "1", 1);
   VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_D32_SFLOAT,
      .extent = {1024, 1024, 1}, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
   VkDeviceMemory mem;
   assert(allocate(f, 4194304, 1, 0, 0, -1, NULL, &mem) == VK_SUCCESS);
   VkImage image;
   assert(loonggpu_CreateImage(dev, &ci, NULL, &image) == VK_SUCCESS);
   assert(loonggpu_BindImageMemory(dev, image, mem, 0) == VK_SUCCESS);
   range.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
   loonggpu_CmdClearDepthStencilImage(cb, image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
   value.depth = 0.75f;
   loonggpu_CmdClearDepthStencilImage(cb, image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
   assert(cmd->draw_count == 1 && cmd->draws[0].viewport.minDepth == 0.75f);
   loonggpu_CmdPipelineBarrier2(cb, &dep);
   loonggpu_CmdClearDepthStencilImage(cb, image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
   assert(cmd->draw_count == 2);
   VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = ci.format,
      .subresourceRange = range};
   VkImageView view;
   assert(loonggpu_CreateImageView(dev, &vi, NULL, &view) == VK_SUCCESS);
   VkRenderingAttachmentInfo depth = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE};
   VkRenderingInfo info = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {1024, 1024}, .layerCount = 1, .pDepthAttachment = &depth};
   struct loonggpu_recorded_command *tail = cmd->commands_tail;
   loonggpu_CmdBeginRendering(cb, &info);
   assert(cmd->draw_count == 3);
   loonggpu_CmdEndRendering(cb);
   assert(cmd->draw_count == 2 && cmd->commands_tail == tail && !tail->next);
   depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
   loonggpu_CmdBeginRendering(cb, &info);
   loonggpu_CmdEndRendering(cb);
   assert(cmd->draw_count == 3 && tail->next);
   assert(loonggpu_EndCommandBuffer(cb) == VK_SUCCESS);
   VkFence fence = runtime_fence(f);
   const VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1, .pCommandBuffers = &cb};
   assert(loonggpu_QueueSubmit(loonggpu_queue_to_handle(&f->queues[0]),
                              1, &submit, fence) == VK_SUCCESS);
   assert(loonggpu_WaitForFences(dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
   loonggpu_DestroyFence(dev, fence, NULL);
   /* Begin implicitly resets the executable recording, including the last
    * draw considered for consecutive clear elimination. */
   assert(loonggpu_BeginCommandBuffer(cb, &begin) == VK_SUCCESS);
   assert(!cmd->commands && !cmd->commands_tail && !cmd->draw_count &&
          !cmd->transfer_count);
   value.depth = 0.125f;
   loonggpu_CmdClearDepthStencilImage(cb, image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
   assert(cmd->draw_count == 1 && cmd->commands && cmd->commands_tail == cmd->commands &&
          cmd->draws[0].viewport.minDepth == value.depth);
   ci.format = VK_FORMAT_D24_UNORM_S8_UINT;
   VkImage packed_large;
   assert(loonggpu_CreateImage(dev, &ci, NULL, &packed_large) == VK_SUCCESS);
   assert(loonggpu_BindImageMemory(dev, packed_large, mem, 0) == VK_SUCCESS);
   range.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
   value = (VkClearDepthStencilValue){0.5f, 0x15a};
   loonggpu_CmdClearDepthStencilImage(cb, packed_large, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
   assert(cmd->draw_count == 2 && !cmd->transfer_count);
   const struct loonggpu_recorded_draw *draw = &cmd->draws[1];
   assert(draw->internal_draw && !draw->depth && draw->color_count == 1 &&
          draw->colors[0]->image == loonggpu_image_from_handle(packed_large) &&
          draw->colors[0]->vk.format == VK_FORMAT_R8G8B8A8_UNORM &&
          loonggpu_color_view_tiled(draw->colors[0]) && draw->color_write_mask[0] == 15);
   float channels[4];
   assert(draw->push[LOONGGPU_PUSH_FRAGMENT].size == sizeof(channels));
   memcpy(channels, draw->push[LOONGGPU_PUSH_FRAGMENT].data, sizeof(channels));
   assert(lrintf(channels[0] * 255) == 0x5a && !channels[1] && !channels[2] &&
          lrintf(channels[3] * 255) == 0x80);
   range.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
   loonggpu_CmdClearDepthStencilImage(cb, packed_large, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
   assert(cmd->draw_count == 3 && cmd->draws[2].depth && !cmd->draws[2].color_count);
   assert(loonggpu_EndCommandBuffer(cb) == VK_SUCCESS);
   f->device->vk.dispatch_table.FreeCommandBuffers(dev, pool, 1, &cb);
   loonggpu_DestroyImage(dev, packed_large, NULL);
   loonggpu_DestroyImageView(dev, view, NULL);
   loonggpu_DestroyImage(dev, image, NULL);
   loonggpu_FreeMemory(dev, mem, NULL);
   puts("PASS adjacent clears, barrier, packed aspects and empty rendering scopes");
}

int main(void)
{
   alarm(45); setbuf(stdout, NULL);
   unsigned before = fd_count();
   struct runtime_fixture f;
   VkDevice dev = cache_init(&f);
   f.core.ws->va_gpu_base = UINT64_C(0x100000000);
   /* The eligibility question is "can the 2D ring take this shape?", so give
    * the modeled device a ring id; the fill itself is not exercised here. */
   f.core.bpipe_queue = 1;
   /* Every bind from here on completes through the model, so the draw the
    * conditional test submits has all of its dependencies published. */
   bind_accepted_hook = complete_bind;

   VkDeviceMemory one_mem, two_mem;
   assert(allocate(&f, 16384, 1, 0, 0, -1, NULL, &one_mem) == VK_SUCCESS);
   assert(allocate(&f, 16384, 1, 0, 0, -1, NULL, &two_mem) == VK_SUCCESS);
   VkImage one = depth_image(dev, one_mem, 1, VK_SAMPLE_COUNT_1_BIT);
   VkImage two = depth_image(dev, two_mem, 2, VK_SAMPLE_COUNT_1_BIT);
   VkDeviceMemory ms_mem;
   assert(allocate(&f, 16384, 1, 0, 0, -1, NULL, &ms_mem) == VK_SUCCESS);
   VkImage ms = depth_image(dev, ms_mem, 1, VK_SAMPLE_COUNT_4_BIT);
   VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
   VkCommandPool pool;
   assert(f.device->vk.dispatch_table.CreateCommandPool(dev, &pci, NULL, &pool) == VK_SUCCESS);

   const struct clear_check checks[] = {
      {"4x depth", ms, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, true, 1, 0},
      {"4x stencil", ms, VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, true, 1, 0},
      {"4x both", ms, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
       0, 1, true, 1, 0},
      {"knob off, depth aspect", one, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, false, 0, 1},
      {"knob on, depth aspect", one, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, true, 1, 0},
      {"knob on, stencil aspect", one, VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, true, 1, 0},
      {"knob on, two layers", two, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 2, true, 2, 0},
      {"knob on, second layer only", two, VK_IMAGE_ASPECT_DEPTH_BIT, 1, 1, true, 1, 0},
      /* Whole level, both aspects, one layer: the ring already fills this. */
      {"knob on, both aspects", one, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
       0, 1, true, 0, 1},
      {"knob on, both aspects and layers", two,
       VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 2, true, 2, 0},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(checks); i++)
      run_clear(&f, pool, &checks[i]);
   conditional_clear(&f, one);
   test_clear_elision(&f, pool, one);
   bind_accepted_hook = NULL;

   f.device->vk.dispatch_table.DestroyCommandPool(dev, pool, NULL);
   loonggpu_DestroyImage(dev, one, NULL);
   loonggpu_DestroyImage(dev, two, NULL);
   loonggpu_DestroyImage(dev, ms, NULL);
   loonggpu_FreeMemory(dev, ms_mem, NULL);
   loonggpu_FreeMemory(dev, one_mem, NULL);
   loonggpu_FreeMemory(dev, two_mem, NULL);
   memory_finish(&f, before);
   active = NULL;
   return 0;
}
