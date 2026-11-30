/* SPDX-License-Identifier: MIT */
/* Actual recorder and Mesa runtime lifecycle. No DRM/GPU execution. */
#include "../loonggpu_cmd_buffer.c"
#include "../loonggpu_transfer.c"
#include "../hardware/shaders/textured.vert.h"
#include "vk_common_entrypoints.h"
#include <assert.h>

struct allocation { void *ptr; size_t size; };
struct allocator {
   struct allocation entries[256];
   unsigned live, calls, fail_at;
};
static void *VKAPI_PTR allocate(void *data, size_t size, size_t alignment,
                                VkSystemAllocationScope scope)
{
   (void)scope;
   struct allocator *a = data;
   if (++a->calls == a->fail_at) return NULL;
   void *p = NULL;
   assert(!posix_memalign(&p, MAX2(alignment, sizeof(void *)), size));
   for (unsigned i = 0; i < ARRAY_SIZE(a->entries); i++) {
      if (!a->entries[i].ptr) {
         a->entries[i] = (struct allocation){p, size};
         a->live++;
         return p;
      }
   }
   abort();
}
static void VKAPI_PTR release(void *data, void *p)
{
   struct allocator *a = data;
   if (!p) return;
   for (unsigned i = 0; i < ARRAY_SIZE(a->entries); i++) {
      if (a->entries[i].ptr == p) {
         a->entries[i].ptr = NULL;
         a->live--;
         free(p);
         return;
      }
   }
   assert(!"wrong allocator, double free or untracked pointer");
}
static void *VKAPI_PTR reallocate(void *data, void *p, size_t size,
                                  size_t alignment, VkSystemAllocationScope scope)
{
   if (!p) return allocate(data, size, alignment, scope);
   if (!size) { release(data, p); return NULL; }
   struct allocator *a = data;
   for (unsigned i = 0; i < ARRAY_SIZE(a->entries); i++) {
      if (a->entries[i].ptr == p) {
         size_t old_size = a->entries[i].size;
         void *next = allocate(data, size, alignment, scope);
         if (!next) return NULL;
         memcpy(next, p, MIN2(size, old_size));
         release(data, p);
         return next;
      }
   }
   abort();
}
static VkAllocationCallbacks callbacks(struct allocator *a)
{
   return (VkAllocationCallbacks){.pUserData = a, .pfnAllocation = allocate,
      .pfnReallocation = reallocate, .pfnFree = release};
}
static struct allocator instance_alloc, device_alloc, pool_alloc;
static struct loonggpu_device *device;
static VkDevice dev;
static VkCommandPool pool;
static const struct vk_device_dispatch_table *disp;

static void shader_allocator_fallback(void)
{
   VkShaderModuleCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(textured_vert_spv),
      .pCode = textured_vert_spv,
   };
   VkShaderModule module;
   VkAllocationCallbacks explicit = callbacks(&pool_alloc);
   unsigned instance_calls = instance_alloc.calls;

   /* Fail the SPIR-V copy after allocating the shader object. */
   device_alloc.fail_at = device_alloc.calls + 2;
   assert(loonggpu_CreateShaderModule(dev, &info, NULL, &module) == VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(device_alloc.live == 0);
   device_alloc.fail_at = device_alloc.calls + 1;
   assert(loonggpu_CreateShaderModule(dev, &info, &explicit, &module) == VK_SUCCESS);
   loonggpu_DestroyShaderModule(dev, module, &explicit);
   assert(pool_alloc.live == 0);
   assert(loonggpu_CreateShaderModule(dev, &info, NULL, &module) == VK_ERROR_OUT_OF_HOST_MEMORY);
   device_alloc.fail_at = 0;
   assert(loonggpu_CreateShaderModule(dev, &info, NULL, &module) == VK_SUCCESS);
   loonggpu_DestroyShaderModule(dev, module, NULL);
   assert(device_alloc.live == 0 && instance_alloc.calls == instance_calls);
}

static VkCommandBuffer allocate_one(VkCommandBufferLevel level)
{
   VkCommandBufferAllocateInfo info = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .level = level, .commandBufferCount = 1};
   VkCommandBuffer cmd;
   assert(disp->AllocateCommandBuffers(dev, &info, &cmd) == VK_SUCCESS);
   struct loonggpu_cmd_buffer *c = loonggpu_cmd_buffer_from_handle(cmd);
   struct vk_command_buffer *v = vk_command_buffer_from_handle(cmd);
   assert(v == &c->vk && v->pool == vk_command_pool_from_handle(pool));
   assert(v->state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL && v->level == level);
   assert(v->ops == &loonggpu_cmd_buffer_ops && v->record_result == VK_SUCCESS);
   assert(c->line_width == 1 && c->depth_bounds_max == 1);
   return cmd;
}
static void begin(VkCommandBuffer cmd)
{
   VkCommandBufferInheritanceInfo inherit = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
   VkCommandBufferBeginInfo info = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .pInheritanceInfo = &inherit};
   assert(disp->BeginCommandBuffer(cmd, &info) == VK_SUCCESS);
   assert(vk_command_buffer_from_handle(cmd)->state == MESA_VK_COMMAND_BUFFER_STATE_RECORDING);
}
static void stage_update(VkCommandBuffer cmd)
{
   struct loonggpu_cmd_buffer *c = loonggpu_cmd_buffer_from_handle(cmd);
   uint32_t index = c->transfer_count;
   uint32_t backing[4] = {0}, input[4] = {1, 2, 3, 4};
   struct loonggpu_device_memory mem = {.map = backing};
   struct loonggpu_buffer buffer = {.memory = &mem, .size = sizeof(backing)};
   vk_object_base_init(&device->vk, &buffer.base, VK_OBJECT_TYPE_BUFFER);
   disp->CmdUpdateBuffer(cmd, loonggpu_buffer_to_handle(&buffer), 0, sizeof(input), input);
   assert(c->transfer_count == index + 1 && c->transfers[index].update_data);
   memset(input, 0, sizeof(input));
   const uint32_t *saved = (const uint32_t *)c->transfers[index].update_data;
   assert(saved[0] == 1 && saved[3] == 4 && !backing[0]);
   /* This fixture tests recording ownership only, so the buffer won't be used
    * at submission after this local backing object expires. */
   c->transfers[index].dst_buffer = NULL;
   vk_object_base_finish(&buffer.base);
}
static void clean_recording(struct loonggpu_cmd_buffer *c)
{
   assert(!c->transfer_count && !c->draw_count && !c->commands && !c->commands_tail);
   assert(!c->draws && !c->transfers && !c->draw_capacity && !c->transfer_capacity);
   assert(!c->bound_pipeline[VK_PIPELINE_BIND_POINT_GRAPHICS] && !c->color_attachments[0] && !c->vertex_buffers[0].buffer);
   assert(!c->blend_constants[0] && !c->vk.dynamic_graphics_state.rs.depth_bias.clamp &&
          !c->vk.dynamic_graphics_state.ds.stencil.front.reference);
   assert(c->line_width == 1 && c->depth_bounds_min == 0 && c->depth_bounds_max == 1);
   assert(!c->vk.labels.size && c->vk.record_result == VK_SUCCESS);
}
static void lifecycle(void)
{
   for (unsigned action = 0; action < 4; action++) {
      VkCommandBuffer cmd = allocate_one(VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      struct loonggpu_cmd_buffer *c = loonggpu_cmd_buffer_from_handle(cmd);
      begin(cmd);
      stage_update(cmd);
      c->blend_constants[0] = 99;
      VkDepthBiasRepresentationInfoEXT repr = {
         .sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT, .depthBiasExact = true,
      };
      VkDepthBiasInfoEXT bias = {
         .sType = VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT, .pNext = &repr, .depthBiasClamp = 7,
      };
      disp->CmdSetDepthBias2EXT(cmd, &bias);
      assert(c->vk.dynamic_graphics_state.rs.depth_bias.exact);
      disp->CmdSetDepthBias(cmd, -2, 5, 3);
      assert(!c->vk.dynamic_graphics_state.rs.depth_bias.exact);
      assert(c->vk.dynamic_graphics_state.rs.depth_bias.clamp == 5);
      c->line_width = 8;
      disp->CmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_BIT, 0x77);
      c->color_attachments[0] = (void *)1; c->vertex_buffers[0].buffer = (void *)1;
      c->bound_pipeline[VK_PIPELINE_BIND_POINT_GRAPHICS] = (void *)1; c->rendering_active = true;
      VkDebugUtilsLabelEXT label = {.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT,
         .pLabelName = "owned label"};
      disp->CmdBeginDebugUtilsLabelEXT(cmd, &label);
      unsigned device_live = device_alloc.live;
      assert(c->vk.labels.size && device_live);
      assert(disp->EndCommandBuffer(cmd) == VK_SUCCESS);
      assert(c->vk.state == MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE);
      unsigned pool_live = pool_alloc.live;
      if (action == 0) assert(disp->ResetCommandBuffer(cmd, 0) == VK_SUCCESS);
      if (action == 1) begin(cmd); /* Implicit reset of executable recording. */
      if (action == 2) assert(disp->ResetCommandPool(dev, pool, VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT) == VK_SUCCESS);
      if (action == 3) disp->FreeCommandBuffers(dev, pool, 1, &cmd);
      clean_recording(c);
      assert(pool_alloc.live == pool_live - 2 && device_alloc.live == device_live - 1);
      if (action != 3) disp->FreeCommandBuffers(dev, pool, 1, &cmd);
      assert(c->vk.state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL);
      unsigned calls = pool_alloc.calls;
      VkCommandBuffer reused = allocate_one(VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      assert(reused == cmd && pool_alloc.calls == calls);
      disp->FreeCommandBuffers(dev, pool, 1, &reused);
      disp->TrimCommandPool(dev, pool, 0);
      assert(pool_alloc.live == 1);
   }
   puts("PASS runtime lifecycle: explicit/implicit/pool reset, free/recycle/trim, staged payload, labels, complete driver state and allocator ownership");
}
static void failures(void)
{
   struct vk_command_pool *p = vk_command_pool_from_handle(pool);
   for (unsigned fail = 1; fail <= 3; fail++) {
      pool_alloc.calls = 0; pool_alloc.fail_at = fail;
      VkCommandBuffer cmds[3] = {(void *)1, (void *)1, (void *)1};
      VkCommandBufferAllocateInfo info = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 3};
      assert(disp->AllocateCommandBuffers(dev, &info, cmds) == VK_ERROR_OUT_OF_HOST_MEMORY);
      for (unsigned i = 0; i < 3; i++) assert(cmds[i] == VK_NULL_HANDLE);
      assert(list_is_empty(&p->command_buffers));
      assert(pool_alloc.live == fail); /* Pool plus recycled earlier successes. */
      pool_alloc.fail_at = 0;
      disp->TrimCommandPool(dev, pool, 0);
      assert(pool_alloc.live == 1);
   }
   VkCommandBuffer cmd = allocate_one(VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   begin(cmd);
   uint32_t bytes = 55;
   struct loonggpu_device_memory mem = {.map = &bytes};
   struct loonggpu_buffer buffer = {.memory = &mem, .size = sizeof(bytes)};
   vk_object_base_init(&device->vk, &buffer.base, VK_OBJECT_TYPE_BUFFER);
   pool_alloc.fail_at = pool_alloc.calls + 1;
   disp->CmdUpdateBuffer(cmd, loonggpu_buffer_to_handle(&buffer), 0, sizeof(bytes), &bytes);
   pool_alloc.fail_at = 0;
   assert(disp->EndCommandBuffer(cmd) == VK_ERROR_OUT_OF_HOST_MEMORY);
   struct loonggpu_cmd_buffer *c = loonggpu_cmd_buffer_from_handle(cmd);
   assert(c->vk.state == MESA_VK_COMMAND_BUFFER_STATE_INVALID && !c->transfer_count);
   begin(cmd);
   clean_recording(c);
   assert(disp->EndCommandBuffer(cmd) == VK_SUCCESS);
   vk_object_base_finish(&buffer.base);
   disp->FreeCommandBuffers(dev, pool, 1, &cmd);
   disp->TrimCommandPool(dev, pool, 0);
   assert(pool_alloc.live == 1);
   puts("PASS failure ownership: each batch allocation position, cleared outputs/active list, trim cleanup, recording OOM and recovery");
}
static void secondary_copy_failures(void)
{
   /* First/second allocation failure, then successful ownership transfer.
    * A pre-existing primary payload must survive every outcome. */
   for (unsigned fail = 1; fail <= 3; fail++) {
      VkCommandBuffer primary = allocate_one(VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      VkCommandBuffer secondary = allocate_one(VK_COMMAND_BUFFER_LEVEL_SECONDARY);
      struct loonggpu_cmd_buffer *p = loonggpu_cmd_buffer_from_handle(primary);
      struct loonggpu_cmd_buffer *s = loonggpu_cmd_buffer_from_handle(secondary);
      begin(secondary);
      stage_update(secondary);
      stage_update(secondary);
      assert(disp->EndCommandBuffer(secondary) == VK_SUCCESS);
      begin(primary);
      stage_update(primary);
      void *original = p->transfers[0].update_data;
      unsigned live = pool_alloc.live;
      pool_alloc.fail_at = fail < 3 ? pool_alloc.calls + fail : 0;
      disp->CmdExecuteCommands(primary, 1, &secondary);
      pool_alloc.fail_at = 0;
      unsigned copied = fail < 3 ? fail - 1 : 2;
      assert(p->transfer_count == 1 + copied);
      assert(pool_alloc.live == live + copied);
      assert(p->transfers[0].update_data == original);
      assert(s->transfer_count == 2 && s->vk.record_result == VK_SUCCESS);
      assert(disp->EndCommandBuffer(primary) ==
             (fail < 3 ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_SUCCESS));
      assert(p->vk.state == (fail < 3 ? MESA_VK_COMMAND_BUFFER_STATE_INVALID :
                                      MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE));
      for (unsigned i = 0; i < copied; i++) {
         assert(p->transfers[i + 1].update_data != s->transfers[i].update_data);
         memset(s->transfers[i].update_data, 0xff, s->transfers[i].byte_count);
      }
      assert(disp->ResetCommandBuffer(secondary, 0) == VK_SUCCESS);
      assert(pool_alloc.live == live + copied - 3);
      for (unsigned i = 0; i < 1 + copied; i++) {
         const uint32_t *data = (const uint32_t *)p->transfers[i].update_data;
         assert(data[0] == 1 && data[3] == 4);
      }
      assert(disp->ResetCommandBuffer(primary, 0) == VK_SUCCESS);
      clean_recording(p);
      assert(pool_alloc.live == live - 5);
      VkCommandBuffer cmds[] = {primary, secondary};
      disp->FreeCommandBuffers(dev, pool, 2, cmds);
      disp->TrimCommandPool(dev, pool, 0);
      assert(pool_alloc.live == 1);
   }
   puts("PASS secondary payload ownership: first/second copy OOM, preserved prefix, independent copies, EndCommandBuffer error and exact reset/free cleanup");
}
static struct vk_command_buffer *submitted;
static unsigned submissions;
static VkResult submit(struct vk_queue *queue, struct vk_queue_submit *s)
{
   assert(s->command_buffer_count == 1 && s->command_buffers[0] == submitted);
   assert(submitted->pool->queue_family_index == queue->queue_family_index);
   assert(submitted->state == MESA_VK_COMMAND_BUFFER_STATE_PENDING);
   submissions++;
   return VK_SUCCESS;
}
static void runtime_queue(void)
{
   VkCommandBuffer primary = allocate_one(VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   VkCommandBuffer secondary = allocate_one(VK_COMMAND_BUFFER_LEVEL_SECONDARY);
   struct loonggpu_cmd_buffer *s = loonggpu_cmd_buffer_from_handle(secondary);
   assert(primary != secondary);
   begin(secondary);
   assert(disp->EndCommandBuffer(secondary) == VK_SUCCESS);
   begin(primary);
   disp->CmdExecuteCommands(primary, 1, &secondary);
   assert(!loonggpu_cmd_buffer_from_handle(primary)->draw_conflict);
   assert(s->vk.state == MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE);
   assert(disp->EndCommandBuffer(primary) == VK_SUCCESS);
   VkDeviceQueueCreateInfo info = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1};
   struct vk_queue queue;
   assert(vk_queue_init(&queue, &device->vk, &info, 0) == VK_SUCCESS);
   queue.driver_submit = submit;
   submitted = vk_command_buffer_from_handle(primary);
   VkCommandBufferSubmitInfo ci = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = primary};
   VkSubmitInfo2 si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .commandBufferInfoCount = 1, .pCommandBufferInfos = &ci};
   assert(vk_common_QueueSubmit2(vk_queue_to_handle(&queue), 1, &si, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(submissions == 1);
   vk_queue_finish(&queue);
   VkCommandBuffer cmds[] = {primary, secondary};
   disp->FreeCommandBuffers(dev, pool, 2, cmds);
   /* Reuse is level-specific. */
   assert(allocate_one(VK_COMMAND_BUFFER_LEVEL_SECONDARY) == secondary);
   assert(allocate_one(VK_COMMAND_BUFFER_LEVEL_PRIMARY) == primary);
   begin(primary); stage_update(primary);
   begin(secondary); stage_update(secondary);
   puts("PASS runtime QueueSubmit2: real command-buffer conversion/state/pool checks, secondary level separation, active staged destruction prepared");
}
int main(void)
{
   struct loonggpu_instance instance;
   VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
   struct vk_instance_extension_table exts = {0};
   struct vk_instance_dispatch_table idisp = {0};
   VkAllocationCallbacks ia = callbacks(&instance_alloc), da = callbacks(&device_alloc), pa = callbacks(&pool_alloc);
   assert(vk_instance_init(&instance.vk, &exts, &idisp, &ici, &ia) == VK_SUCCESS);
   struct loonggpu_physical_device physical;
   struct vk_physical_device_dispatch_table pdisp = {0};
   assert(vk_physical_device_init(&physical.vk, &instance.vk, NULL, NULL, NULL, &pdisp) == VK_SUCCESS);
   device = calloc(1, sizeof(*device));
   struct vk_device_dispatch_table d;
   vk_device_dispatch_table_from_entrypoints(&d, &loonggpu_device_entrypoints, true);
   assert(!d.CreateCommandPool && !d.AllocateCommandBuffers && !d.ResetCommandBuffer);
   assert(d.BeginCommandBuffer == loonggpu_BeginCommandBuffer);
   assert(d.EndCommandBuffer == loonggpu_EndCommandBuffer);
   assert(d.CmdUpdateBuffer == loonggpu_CmdUpdateBuffer);
   VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
   assert(vk_device_init(&device->vk, &physical.vk, &d, &dci, &da) == VK_SUCCESS);
   device->vk.command_buffer_ops = &loonggpu_cmd_buffer_ops;
   disp = &device->vk.dispatch_table;
   assert(disp->CreateCommandPool == vk_common_CreateCommandPool);
   assert(disp->AllocateCommandBuffers == vk_common_AllocateCommandBuffers);
   assert(disp->ResetCommandBuffer == vk_common_ResetCommandBuffer);
   dev = loonggpu_device_to_handle(device);
   shader_allocator_fallback();
   VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
   assert(disp->CreateCommandPool(dev, &pci, &pa, &pool) == VK_SUCCESS);
   assert(vk_command_pool_from_handle(pool)->recycle_command_buffers);
   assert(vk_command_pool_from_handle(pool)->flags == pci.flags && pool_alloc.live == 1);
   lifecycle(); failures(); secondary_copy_failures(); runtime_queue();
   disp->DestroyCommandPool(dev, pool, &pa);
   assert(!pool_alloc.live && !device_alloc.live);
   /* A pool without explicit callbacks inherits the DEVICE allocator. */
   assert(disp->CreateCommandPool(dev, &pci, NULL, &pool) == VK_SUCCESS);
   (void)allocate_one(VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   assert(device_alloc.live == 2);
   disp->DestroyCommandPool(dev, pool, NULL);
   assert(!device_alloc.live);
   vk_device_finish(&device->vk);
   free(device);
   vk_physical_device_finish(&physical.vk);
   vk_instance_finish(&instance.vk);
   assert(!instance_alloc.live && !device_alloc.live && !pool_alloc.live);
   puts("PASS exact final cleanup: active/recycled primary+secondary buffers and device allocator fallback");
   return 0;
}
