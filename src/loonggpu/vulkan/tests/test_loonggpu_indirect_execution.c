/* SPDX-License-Identifier: MIT */
/* Real recorders, draw builder, roots, common leases and threaded runtime.
 * The DRM completion graph and exporter device bytes are host models. */
#define loonggpu_draw_build_and_emit indirect_build
#define LOONGGPU_TEST_MAPPED_MEMORY
#include "test_loonggpu_cpu_access.c"
#undef loonggpu_draw_build_and_emit
#include "../loonggpu_gfx_root.h"
extern __typeof__(indirect_build) loonggpu_draw_build_and_emit;

static struct loonggpu_recorded_draw built_draws[64];
static struct loonggpu_draw_manifest built_manifests[64];
static uint32_t built_roots[64][4];
static atomic_uint built_count;
VkResult indirect_build(struct loonggpu_device *device, struct loonggpu_cmd_buffer *cmd,
   const struct loonggpu_recorded_draw *draw, struct loonggpu_draw_manifest *manifest,
   uint32_t *ib, size_t capacity, size_t *dwords,
   struct loonggpu_vk_bo **root, struct loonggpu_vk_bo **resources,
   struct loonggpu_vk_bo *root_reuse, struct loonggpu_vk_bo *resource_reuse,
   const bool *packed_border_table, char *error, size_t error_size)
{
   VkResult result = loonggpu_draw_build_and_emit(device, cmd, draw, manifest, ib, capacity,
      dwords, root, resources, root_reuse, resource_reuse, packed_border_table, error, error_size);
   if (result != VK_SUCCESS) { fprintf(stderr, "actual draw builder: %s\n", error); return result; }
   unsigned i = built_count;
   assert(i < ARRAY_SIZE(built_draws) && *dwords);
   built_draws[i] = *draw; built_manifests[i] = *manifest;
   memcpy(built_roots[i], (uint8_t *)(*root)->map + LCO_ABI_DRAW_PARAMS_OFFSET, sizeof(built_roots[i]));
#ifdef LOONGGPU_TEST_DRAW_OBSERVER
   LOONGGPU_TEST_DRAW_OBSERVER(*resources);
#endif
#ifdef LOONGGPU_TEST_IB_OBSERVER
   LOONGGPU_TEST_IB_OBSERVER(ib, *dwords);
#endif
#ifdef LOONGGPU_TEST_ROOT_OBSERVER
   LOONGGPU_TEST_ROOT_OBSERVER(*root, ib, *dwords);
#endif
   built_count++;
   return VK_SUCCESS;
}
static void complete_bind(uint32_t done)
{
   signal_job(done, 1, 0);
   pthread_mutex_lock(&model_lock);
   assert(++node_count < ARRAY_SIZE(nodes)); nodes[node_count].complete = true;
   model_set(done, 0, node_count);
   pthread_mutex_unlock(&model_lock);
}
struct draw_fixture {
   struct runtime_fixture runtime;
   VkDevice dev;
   VkCommandPool pool;
   VkCommandBuffer cmd;
   VkDeviceMemory args_mem, color_mem;
   VkBuffer args, index;
   VkImage image;
   struct loonggpu_image_view color;
   struct loonggpu_pipeline pipeline;
   struct loonggpu_vk_compute_pipeline vs, fs;
};
static void begin_scope(struct draw_fixture *f, VkCommandBuffer handle, bool clear)
{
   VkRenderingAttachmentInfo color = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = loonggpu_image_view_to_handle(&f->color),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .clearValue.color.float32 = {1, 0, 0, 1}};
   VkRenderingInfo info = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea.extent = {4, 1}, .layerCount = 1, .colorAttachmentCount = 1, .pColorAttachments = &color};
   loonggpu_CmdBeginRendering(handle, &info);
}
static void draw_init(struct draw_fixture *f)
{
   memset(f, 0, sizeof(*f));
   f->dev = cache_init(&f->runtime); built_count = 0;
   f->runtime.core.ws->va_gpu_base = UINT64_C(0x100000000);
   f->args_mem = cache_memory(&f->runtime);
   f->args = cache_buffer(f->dev, f->args_mem);
   f->index = cache_buffer(f->dev, f->args_mem);
   assert(allocate(&f->runtime, 16384, 1, 0, 0, -1, NULL, &f->color_mem) == VK_SUCCESS);
   f->image = cache_image(f->dev, f->color_mem, false);
   VkImageViewCreateInfo view_info = {.sType=VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image=f->image, .viewType=VK_IMAGE_VIEW_TYPE_2D, .format=VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1}};
   vk_image_view_init(&f->runtime.device->vk, &f->color.vk, &view_info);
   list_inithead(&f->color.descriptors);
   f->color.image = loonggpu_image_from_handle(f->image);
   bind_accepted_hook = complete_bind;
   assert(loonggpu_vk_bo_create(&f->runtime.core, 16384, 0, &f->vs.code) == VK_SUCCESS);
   assert(loonggpu_vk_bo_create(&f->runtime.core, 16384, 0, &f->fs.code) == VK_SUCCESS);
   f->vs.entry = f->vs.code->gpu_va; f->fs.entry = f->fs.code->gpu_va;
   f->pipeline.is_graphics = true; f->pipeline.vs = &f->vs; f->pipeline.fs = &f->fs;
   f->pipeline.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   f->pipeline.dynamic_viewport = true;
   f->pipeline.dynamic_scissor = true;
   f->pipeline.vs_binary.status = f->pipeline.fs_binary.status = LCO_SUCCESS;
   f->pipeline.vs_binary.info.stage = MESA_SHADER_VERTEX;
   f->pipeline.fs_binary.info.stage = MESA_SHADER_FRAGMENT;
   f->pipeline.vs_info.writes_position = true;
   f->pipeline.vs_binary.info.writes_position = true;
   f->pipeline.vs_info.stage = MESA_SHADER_VERTEX; f->pipeline.fs_info.stage = MESA_SHADER_FRAGMENT;
   VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
   assert(f->runtime.device->vk.dispatch_table.CreateCommandPool(f->dev, &pci, NULL, &f->pool) == VK_SUCCESS);
   VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = f->pool, .commandBufferCount = 1};
   assert(f->runtime.device->vk.dispatch_table.AllocateCommandBuffers(f->dev, &ai, &f->cmd) == VK_SUCCESS);
   VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT};
   assert(loonggpu_BeginCommandBuffer(f->cmd, &bi) == VK_SUCCESS);
   struct loonggpu_cmd_buffer *cmd = loonggpu_cmd_buffer_from_handle(f->cmd);
   cmd->bound_pipeline[VK_PIPELINE_BIND_POINT_GRAPHICS] = &f->pipeline;
   cmd->has_viewport = cmd->has_scissor = true;
   cmd->viewport = (VkViewport){.width = 4, .height = 1, .maxDepth = 1};
   cmd->scissor = (VkRect2D){.extent = {4,1}}; cmd->render_area = cmd->scissor;
   cmd->color_attachment_count = 1; cmd->color_attachments[0] = &f->color;
   cmd->color_attachment_layouts[0] = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   begin_scope(f, f->cmd, false);
   loonggpu_CmdBindIndexBuffer(f->cmd, f->index, 1024, VK_INDEX_TYPE_UINT16);
   expected_access[0] = DMA_BUF_SYNC_READ;
}
static void draw_finish(struct draw_fixture *f, unsigned before)
{
   runtime_finish_queues(&f->runtime);
   f->runtime.device->vk.dispatch_table.DestroyCommandPool(f->dev, f->pool, NULL);
   loonggpu_DestroyBuffer(f->dev, f->args, NULL); loonggpu_DestroyBuffer(f->dev, f->index, NULL);
   vk_image_view_finish(&f->color.vk);
   loonggpu_DestroyImage(f->dev, f->image, NULL);
   loonggpu_FreeMemory(f->dev, f->args_mem, NULL); loonggpu_FreeMemory(f->dev, f->color_mem, NULL);
   loonggpu_vk_bo_destroy(&f->runtime.core, f->vs.code); loonggpu_vk_bo_destroy(&f->runtime.core, f->fs.code);
   memory_finish(&f->runtime, before); active = NULL; bind_accepted_hook = NULL;
}
static VkFence draw_submit(struct draw_fixture *f, VkSemaphore wait)
{
   VkFence fence = runtime_fence(&f->runtime);
   VkCommandBufferSubmitInfo cb = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = f->cmd};
   VkSemaphoreSubmitInfo wi = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = wait, .value = 9, .stageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT};
   VkSubmitInfo2 submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &cb,
      .waitSemaphoreInfoCount = wait ? 1 : 0, .pWaitSemaphoreInfos = &wi};
   assert(f->runtime.device->vk.dispatch_table.QueueSubmit2(loonggpu_queue_to_handle(&f->runtime.queues[0]),
      1, &submit, fence) == VK_SUCCESS);
   return fence;
}
static void check_draw(unsigned output, bool indexed, unsigned id, uint32_t count, uint32_t first, int32_t vertex, uint32_t instance)
{
   assert(output < built_count);
   const struct loonggpu_recorded_draw *d = &built_draws[output];
   assert(d->indexed == indexed && d->draw_id == id && d->instance_count == 2 && d->first_instance == instance);
   assert(built_manifests[output].count == count && built_manifests[output].instance_count == 2);
   assert(built_roots[output][0] == instance && built_roots[output][1] == instance);
   assert(built_roots[output][2] == (indexed ? (uint32_t)vertex : first) && built_roots[output][3] == id);
   if (indexed) assert(d->index_count == count && d->first_index == first && d->vertex_offset == vertex);
   else assert(d->vertex_count == count && d->first_vertex == first);
}
static void late_parameters(bool indexed, bool counted)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   if (counted) {
      /* The sync2 generic layout uses the same color attachment state. */
      loonggpu_cmd_buffer_from_handle(f.cmd)->color_attachment_layouts[0] =
         VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL;
      if (indexed) loonggpu_CmdDrawIndexedIndirectCount(f.cmd, f.args, 64, f.args, 512, 3, 32);
      else loonggpu_CmdDrawIndirectCount(f.cmd, f.args, 64, f.args, 512, 3, 32);
   } else {
      if (indexed) loonggpu_CmdDrawIndexedIndirect(f.cmd, f.args, 64, 3, 32);
      else loonggpu_CmdDrawIndirect(f.cmd, f.args, 64, 3, 32);
   }
   struct loonggpu_cmd_buffer *cmd = loonggpu_cmd_buffer_from_handle(f.cmd);
   assert(!cmd->draw_conflict && cmd->draw_count == 1 && cmd->draws[0].indirect && !starts);
   if (loonggpu_cmd_buffer_from_handle(f.cmd)->rendering_active) loonggpu_CmdEndRendering(f.cmd);
   assert(loonggpu_EndCommandBuffer(f.cmd) == VK_SUCCESS);
   VkSemaphore wait = runtime_sem(&f.runtime, true, 0);
   unsigned pending_base = pending_waits, complete_base = complete_waits;
   VkFence fence = draw_submit(&f, wait);
   await_counter(&pending_waits, pending_base + 1); assert(!starts && !built_count);
   pthread_mutex_lock(&model_lock);
   unsigned pending = ++node_count; model_set(runtime_sem_handle(wait), 9, pending);
   pthread_cond_broadcast(&model_changed); pthread_mutex_unlock(&model_lock);
   await_counter(&complete_waits, complete_base + 1); assert(!starts && !built_count);
   for (unsigned i = 0; i < 3; i++) {
      if (indexed) {
         VkDrawIndexedIndirectCommand args = {7 + i, i == 1 ? 0 : 2, 3 + i, -5, 11 + i};
         memcpy(device_bytes[0] + 64 + i * 32, &args, sizeof(args));
      } else {
         VkDrawIndirectCommand args = {7 + i, i == 1 ? 0 : 2, 3 + i, 11 + i};
         memcpy(device_bytes[0] + 64 + i * 32, &args, sizeof(args));
      }
   }
   uint32_t count = 99; memcpy(device_bytes[0] + 512, &count, 4);
   pthread_mutex_lock(&model_lock); nodes[pending].complete = true;
   model_progress(); pthread_mutex_unlock(&model_lock);
   VkResult done = loonggpu_WaitForFences(f.dev, 1, &fence, true, 3000000000);
   if (done != VK_SUCCESS) fprintf(stderr, "wait=%d built=%u starts=%u ends=%u execs=%u local=%u ws=%d\n", done, built_count, starts, ends, model_execs, local_waits, loonggpu_winsys_error(f.runtime.core.ws));
   assert(done == VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(f.dev) == VK_SUCCESS && built_count == 2);
   check_draw(0, indexed, 0, 7, 3, -5, 11); check_draw(1, indexed, 2, 9, 5, -5, 13);
   assert(starts == 3 + counted && ends == starts);
   assert(cmd->draws[0].instance_count == 1 && !cmd->draws[0].draw_id);
   loonggpu_DestroyFence(f.dev, fence, NULL); loonggpu_DestroySemaphore(f.dev, wait, NULL);
   draw_finish(&f, before);
   printf("PASS late %s %s: waits complete before cache read, clamp, zero instance, actual DRAW_INFO/root and immutable record\n",
      indexed ? "indexed" : "nonindexed", counted ? "counted" : "fixed");
}
static void previous_gpu_producer(void)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   struct loonggpu_cmd_buffer *cmd = loonggpu_cmd_buffer_from_handle(f.cmd);
   bind_accepted_hook = NULL;
   VkImage alias_image = cache_image(f.dev, f.args_mem, false);
   bind_accepted_hook = complete_bind;
   struct loonggpu_image_view alias_view = f.color;
   alias_view.image = loonggpu_image_from_handle(alias_image);
   cmd->color_attachments[0] = &alias_view;
   loonggpu_CmdDraw(f.cmd, 3, 1, 0, 0);
   cmd->color_attachments[0] = &f.color;
   loonggpu_CmdDrawIndirectCount(f.cmd, f.args, 0, f.args, 512, 1, 16);
   if (loonggpu_cmd_buffer_from_handle(f.cmd)->rendering_active) loonggpu_CmdEndRendering(f.cmd);
   assert(loonggpu_EndCommandBuffer(f.cmd) == VK_SUCCESS);
   pthread_mutex_lock(&model_lock); hold_completion = true; pthread_mutex_unlock(&model_lock);
   unsigned complete_base = complete_waits;
   VkFence fence = draw_submit(&f, VK_NULL_HANDLE);
   await_counter(&model_accepted, 1);
   await_counter(&complete_waits, complete_base + 1);
   assert(built_count == 1 && !starts && !ends);
   /* Model a preceding graphics write only when its completion is released.
    * The same canonical BO was captured writable as the earlier attachment. */
   VkDrawIndirectCommand args = {17, 2, 4, 19}; uint32_t count = 1;
   memcpy(device_bytes[0], &args, sizeof(args)); memcpy(device_bytes[0] + 512, &count, 4);
   pthread_mutex_lock(&model_lock); hold_completion = false; model_progress(); pthread_mutex_unlock(&model_lock);
   assert(loonggpu_WaitForFences(f.dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(f.dev) == VK_SUCCESS && built_count == 2);
   check_draw(1, false, 0, 17, 4, 0, 19); assert(starts == 2 && ends == 2);
   loonggpu_DestroyFence(f.dev, fence, NULL); loonggpu_DestroyImage(f.dev, alias_image, NULL);
   draw_finish(&f, before);
   puts("PASS same-command GPU producer: pending writable alias completes before count/parameter read");
}
static void ordered_updates(bool secondary)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   VkCommandBuffer target = f.cmd, child = VK_NULL_HANDLE;
   if (secondary) {
      VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = f.pool, .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY, .commandBufferCount = 1};
      assert(f.runtime.device->vk.dispatch_table.AllocateCommandBuffers(f.dev, &ai, &child) == VK_SUCCESS);
      VkCommandBufferInheritanceInfo inheritance = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
      VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .pInheritanceInfo = &inheritance};
      assert(loonggpu_BeginCommandBuffer(child, &bi) == VK_SUCCESS);
      struct loonggpu_cmd_buffer *p = loonggpu_cmd_buffer_from_handle(f.cmd), *c = loonggpu_cmd_buffer_from_handle(child);
      size_t offset = offsetof(struct loonggpu_cmd_buffer, commands);
      memcpy((char *)c + offset, (char *)p + offset, sizeof(*c) - offset);
      target = child;
   }
   loonggpu_CmdEndRendering(target);
   VkDrawIndirectCommand a = {6, 2, 3, 9}, b = {12, 2, 5, 13}; uint32_t tail = 0x1234abcd;
   loonggpu_CmdUpdateBuffer(target, f.args, 64, sizeof(a), &a);
   begin_scope(&f, target, false);
   loonggpu_CmdDrawIndirect(target, f.args, 64, 1, 0);
   loonggpu_CmdEndRendering(target);
   loonggpu_CmdUpdateBuffer(target, f.args, 64, sizeof(b), &b);
   begin_scope(&f, target, false);
   loonggpu_CmdDrawIndirect(target, f.args, 64, 1, 0);
   loonggpu_CmdEndRendering(target);
   loonggpu_CmdUpdateBuffer(target, f.args, 400, sizeof(tail), &tail);
   if (secondary) {
      assert(loonggpu_EndCommandBuffer(child) == VK_SUCCESS);
      loonggpu_CmdEndRendering(f.cmd);
      loonggpu_CmdExecuteCommands(f.cmd, 1, &child);
      struct loonggpu_cmd_buffer *p = loonggpu_cmd_buffer_from_handle(f.cmd), *c = loonggpu_cmd_buffer_from_handle(child);
      assert(p->transfer_count == 3 && p->draw_count == 2);
      assert(p->transfers[0].update_data != c->transfers[0].update_data);
      /* Free/reset of the secondary invalidates a pending primary in Vulkan;
       * leave both intact and inspect independent payload ownership instead. */
   }
   if (loonggpu_cmd_buffer_from_handle(f.cmd)->rendering_active) loonggpu_CmdEndRendering(f.cmd);
   assert(loonggpu_EndCommandBuffer(f.cmd) == VK_SUCCESS);
   memset(device_bytes[0], 0x72, 16384);
   const unsigned sequence[] = {DMA_BUF_SYNC_RW, DMA_BUF_SYNC_READ, DMA_BUF_SYNC_RW, DMA_BUF_SYNC_READ, DMA_BUF_SYNC_RW};
   memcpy(cache_access_sequence, sequence, sizeof(sequence));
   VkFence fence = draw_submit(&f, VK_NULL_HANDLE);
   assert(loonggpu_WaitForFences(f.dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(f.dev) == VK_SUCCESS && built_count == 2);
   check_draw(0, false, 0, 6, 3, 0, 9); check_draw(1, false, 0, 12, 5, 0, 13);
   assert(starts == 5 && ends == 5);
   assert(!memcmp(device_bytes[0] + 64, &b, sizeof(b)) && !memcmp(device_bytes[0] + 400, &tail, sizeof(tail)));
   for (unsigned i = 0; i < 16384; i++)
      if (!(i >= 64 && i < 80) && !(i >= 400 && i < 404)) assert(device_bytes[0][i] == 0x72);
   loonggpu_DestroyFence(f.dev, fence, NULL); draw_finish(&f, before);
   printf("PASS %s ordered transfer/draw: update A, indirect A, update B, indirect B, trailing update and full canary\n", secondary ? "secondary" : "primary");
}
static void repeated_and_many(void)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   loonggpu_CmdDrawIndirectCount(f.cmd, f.args, 0, f.args, 1024, 12, 32);
   if (loonggpu_cmd_buffer_from_handle(f.cmd)->rendering_active) loonggpu_CmdEndRendering(f.cmd);
   assert(loonggpu_EndCommandBuffer(f.cmd) == VK_SUCCESS);
   struct loonggpu_cmd_buffer *cmd = loonggpu_cmd_buffer_from_handle(f.cmd);
   assert(cmd->draw_count == 1 && !cmd->draw_conflict);
   for (unsigned pass = 0; pass < 3; pass++) {
      uint32_t count = pass == 0 ? 0 : pass == 1 ? 12 : 1;
      memcpy(device_bytes[0] + 1024, &count, 4);
      for (unsigned i = 0; i < 12; i++) {
         VkDrawIndirectCommand args = {pass == 2 ? 21 : 3 + i, 2, 2 + i, 10 + i};
         memcpy(device_bytes[0] + i * 32, &args, sizeof(args));
      }
      unsigned previous = built_count;
      VkFence fence = draw_submit(&f, VK_NULL_HANDLE);
      assert(loonggpu_WaitForFences(f.dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
      assert(loonggpu_DeviceWaitIdle(f.dev) == VK_SUCCESS && built_count == previous + count);
      for (unsigned i = 0; i < count; i++) check_draw(previous + i, false, i, pass == 2 ? 21 : 3 + i, 2 + i, 0, 10 + i);
      loonggpu_DestroyFence(f.dev, fence, NULL);
   }
   assert(cmd->draw_count == 1 && cmd->draws[0].indirect && cmd->draws[0].instance_count == 1);
   draw_finish(&f, before);
   puts("PASS resubmission: zero count then 12 draws through slot reuse then changed data, one immutable record");
}
static void indirect_failures(unsigned mode)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   loonggpu_CmdDrawIndirect(f.cmd, f.args, 0, 2, 32);
   if (loonggpu_cmd_buffer_from_handle(f.cmd)->rendering_active) loonggpu_CmdEndRendering(f.cmd);
   assert(loonggpu_EndCommandBuffer(f.cmd) == VK_SUCCESS);
   VkDrawIndirectCommand args = {3, 2, 0, 0};
   memcpy(device_bytes[0], &args, sizeof(args)); memcpy(device_bytes[0] + 32, &args, sizeof(args));
   if (mode == 0) export_error = ENOMEM;
   if (mode == 1) start_fail = 1;
   if (mode == 2) end_fail = 1;
   if (mode == 3) lose_on_start = true;
   if (mode == 4) start_fail = 2;
   VkFence fence = draw_submit(&f, VK_NULL_HANDLE);
   assert(loonggpu_WaitForFences(f.dev, 1, &fence, true, 3000000000) == VK_ERROR_DEVICE_LOST);
   runtime_finish_queues(&f.runtime);
   assert(built_count == (mode == 4 ? 1 : 0));
   if (mode == 2) assert(f.runtime.core.ws->failed_cpu_leases && loonggpu_winsys_error(f.runtime.core.ws));
   loonggpu_DestroyFence(f.dev, fence, NULL); draw_finish(&f, before);
   printf("PASS indirect failure %u: no stale draw, partial admission loss and lease/FD cleanup\n", mode);
}
static void indirect_byte_count(void)
{
   unsigned before = fd_count();
   struct draw_fixture f;
   draw_init(&f);
   const VkDeviceSize offset = loonggpu_buffer_from_handle(f.args)->size - sizeof(uint32_t);
   loonggpu_CmdDrawIndirectByteCountEXT(f.cmd, 2, 17, f.args, offset, 32, 12);
   loonggpu_CmdEndRendering(f.cmd);
   assert(loonggpu_EndCommandBuffer(f.cmd) == VK_SUCCESS);
   const uint32_t bytes[] = {0, 31, 32, 43, 104, 105};
   const unsigned expected[] = {0, 0, 0, 0, 6, 6};
   for (unsigned i = 0; i < ARRAY_SIZE(bytes); i++) {
      memcpy(device_bytes[0] + offset, &bytes[i], sizeof(bytes[i]));
      unsigned previous = built_count;
      VkFence fence = draw_submit(&f, VK_NULL_HANDLE);
      assert(loonggpu_WaitForFences(f.dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
      assert(built_count == previous + !!expected[i]);
      if (expected[i])
         check_draw(previous, false, 0, expected[i], 0, 0, 17);
      loonggpu_DestroyFence(f.dev, fence, NULL);
   }
   draw_finish(&f, before);
}

static void indirect_bounds(void)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   struct loonggpu_cmd_buffer *cmd = loonggpu_cmd_buffer_from_handle(f.cmd);
   loonggpu_CmdDrawIndirect(f.cmd, f.args, UINT64_MAX - 3, 2, 16);
   assert(cmd->draw_conflict && !starts && !cmd->draw_count);
   cmd->draw_conflict = false;
   loonggpu_CmdDrawIndirect(f.cmd, f.args, 0, 2, 0);
   assert(cmd->draw_conflict && !cmd->draw_count);
   cmd->draw_conflict = false;
   loonggpu_CmdDrawIndirectCount(f.cmd, f.args, 0, f.args, 16384, 1, 16);
   assert(cmd->draw_conflict && !cmd->draw_count);
   cmd->draw_conflict = false;
   loonggpu_CmdDrawIndirectCount(f.cmd, f.args, 0, f.args, 0, 0, 16);
   assert(!cmd->draw_conflict && !cmd->draw_count && !starts);
   loonggpu_CmdDrawIndirect(f.cmd, f.args, 16384 - 16, 1, 0);
   assert(!cmd->draw_conflict && cmd->draw_count == 1 && !starts);
   draw_finish(&f, before);
   puts("PASS recording bounds: wrapping offset, multi stride, count tail, zero maximum and ignored single stride");
}

static void ordered_clear(bool load_op)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   loonggpu_CmdDraw(f.cmd, 3, 1, 0, 0);
   if (load_op) {
      loonggpu_CmdEndRendering(f.cmd); begin_scope(&f, f.cmd, true);
   } else {
      VkClearAttachment clear = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .clearValue.color.float32 = {1, 0, 0, 1}};
      VkClearRect rect = {.rect.extent = {4, 1}, .layerCount = 1};
      loonggpu_CmdClearAttachments(f.cmd, 1, &clear, 1, &rect);
   }
   loonggpu_CmdDraw(f.cmd, 3, 1, 0, 0); loonggpu_CmdEndRendering(f.cmd);
   assert(loonggpu_EndCommandBuffer(f.cmd) == VK_SUCCESS);
   struct loonggpu_cmd_buffer *cmd = loonggpu_cmd_buffer_from_handle(f.cmd);
   assert(!cmd->draw_conflict && cmd->transfer_count == 1 && cmd->commands_tail->transfers_before == 1);
   pthread_mutex_lock(&model_lock); hold_completion = true; pthread_mutex_unlock(&model_lock);
   unsigned complete_base = complete_waits;
   VkFence fence = draw_submit(&f, VK_NULL_HANDLE);
   await_counter(&model_accepted, 1); await_counter(&complete_waits, complete_base + 1);
   assert(built_count == 1);
   void *map = loonggpu_device_memory_from_handle(f.color_mem)->map;
   memset(map, 0x5d, 16384);
   pthread_mutex_lock(&model_lock); hold_completion = false; model_progress(); pthread_mutex_unlock(&model_lock);
   assert(loonggpu_WaitForFences(f.dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(f.dev) == VK_SUCCESS && built_count == 2);
   uint8_t *bytes = map;
   for (unsigned i = 0; i < 16; i++) assert(bytes[i] == (i % 4 == 0 || i % 4 == 3 ? 255 : 0));
   for (unsigned i = 16; i < 16384; i++) assert(bytes[i] == 0x5d);
   loonggpu_DestroyFence(f.dev, fence, NULL); draw_finish(&f, before);
   printf("PASS ordered %s: preceding GPU completion, exact clear then following draw and padding canary\n",
          load_op ? "LOAD_OP_CLEAR" : "ClearAttachments");
}
#if !defined(LOONGGPU_TEST_DRAW_OBSERVER) && !defined(LOONGGPU_TEST_ROOT_OBSERVER)
static void dynamic_topology_geometry(void)
{
   unsigned before = fd_count();
   struct draw_fixture f;
   draw_init(&f);
   struct loonggpu_vk_compute_pipeline regular = {0}, adjacent = {0};
   f.pipeline.dynamic_topology = true;
   f.pipeline.geometry.shader = &regular;
   f.pipeline.alternate_geometry.shader = &adjacent;

   vk_common_CmdSetPrimitiveTopology(f.cmd, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY);
   loonggpu_CmdDrawIndirect(f.cmd, f.args, 0, 1, 0);
   vk_common_CmdSetPrimitiveTopology(f.cmd, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP);
   loonggpu_CmdDrawIndexed(f.cmd, 3, 1, 0, 0, 0);
   struct loonggpu_cmd_buffer *cmd = loonggpu_cmd_buffer_from_handle(f.cmd);
   assert(!cmd->draw_conflict && cmd->draw_count == 2);
   assert(cmd->draws[0].geometry->shader == &adjacent);
   assert(cmd->draws[1].geometry->shader == &regular);
   draw_finish(&f, before);
}

int main(void)
{
   alarm(35); setbuf(stdout, NULL);
   for (unsigned indexed = 0; indexed < 2; indexed++)
      for (unsigned counted = 0; counted < 2; counted++) late_parameters(indexed, counted);
   previous_gpu_producer(); ordered_updates(false); ordered_updates(true); repeated_and_many();
   for (unsigned mode = 0; mode < 5; mode++) indirect_failures(mode);
   indirect_byte_count(); indirect_bounds(); ordered_clear(false); ordered_clear(true);
   dynamic_topology_geometry();
   return 0;
}

#endif
