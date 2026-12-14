/* SPDX-License-Identifier: MIT */
/* Actual bind/draw/descriptor producers and worker, modeled DRM completion. */
struct loonggpu_vk_bo;
static void descriptor_observe(struct loonggpu_vk_bo *resources);
#define LOONGGPU_TEST_DRAW_OBSERVER descriptor_observe
#include "test_loonggpu_indirect_execution.c"
#include "lco_flags.h"
#include "lco_alloc.h"
#include "util/blob.h"
#include "util/os_file.h"
#include "vk_pipeline_cache.h"
#include "vk_common_entrypoints.h"

static uint64_t observed_address[ARRAY_SIZE(built_draws)][4][LOONGGPU_DESCRIPTOR_SLOTS], observed_table[ARRAY_SIZE(built_draws)][4];
static uint32_t observed_range[ARRAY_SIZE(built_draws)][4][LOONGGPU_DESCRIPTOR_SLOTS];
static void descriptor_observe(struct loonggpu_vk_bo *resources)
{
   unsigned d = built_count;
   assert(d < ARRAY_SIZE(observed_address));
   for (unsigned s = 0; s < 4; s++) {
      uint64_t pointer;
      memcpy(&pointer, (uint8_t *)resources->map + s * LCO_ABI_VK_DESCRIPTOR_POINTER_STRIDE, 8);
      observed_table[d][s] = pointer;
      if (!pointer) continue;
      assert(pointer >= resources->gpu_va &&
             pointer - resources->gpu_va < resources->size);
      const uint8_t *table = (uint8_t *)resources->map + pointer - resources->gpu_va;
      /* A private table is only as wide as its layout's slot span; tables are
       * packed back to back, so the readable bound is the end of the root. */
      const uint64_t table_bytes = resources->size - (pointer - resources->gpu_va);
      const unsigned slots = (unsigned)MIN2(table_bytes / LOONG_DESCRIPTOR_SLOT_SIZE,
                                            (uint64_t)LOONGGPU_DESCRIPTOR_SLOTS);
      for (unsigned slot = 0; slot < slots; slot++) {
         struct LG200_BUFFER_DESCRIPTOR decoded;
         assert(LG200_BUFFER_DESCRIPTOR_unpack((const uint32_t *)(table + slot * 64), &decoded));
         observed_address[d][s][slot] = decoded.base_address;
         observed_range[d][s][slot] = decoded.byte_size;
      }
   }
}
struct descriptor_fixture {
   struct draw_fixture draw;
   VkDescriptorPool pool;
   VkDescriptorSetLayout layout;
   VkPipelineLayout pipeline_layout;
   VkDescriptorSet sets[6];
   VkDeviceMemory memories[3];
   VkBuffer buffers[3];
};
static void descriptors_init(struct descriptor_fixture *f)
{
   memset(f, 0, sizeof(*f)); draw_init(&f->draw);
   memset(observed_address, 0, sizeof(observed_address));
   memset(observed_range, 0, sizeof(observed_range));
   vk_object_base_init(&f->draw.runtime.device->vk, &f->draw.pipeline.base, VK_OBJECT_TYPE_PIPELINE);
   VkDevice dev = f->draw.dev;
   for (unsigned i = 0; i < 3; i++) {
      assert(allocate(&f->draw.runtime, 16384, 1, 0, 0, -1, NULL, &f->memories[i]) == VK_SUCCESS);
      /* This helper completes its MAP explicitly. */
      bind_accepted_hook = NULL;
      f->buffers[i] = cache_buffer(dev, f->memories[i]);
      bind_accepted_hook = complete_bind;
   }
   VkDescriptorSetLayoutBinding bindings[] = {
      {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
       .descriptorCount = 2, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT},
      {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
       .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT},
   };
   VkDescriptorSetLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 2, .pBindings = bindings};
   assert(loonggpu_CreateDescriptorSetLayout(dev, &li, NULL, &f->layout) == VK_SUCCESS);
   VkDescriptorSetLayout layouts[4] = {f->layout, f->layout, f->layout, f->layout};
   VkPipelineLayoutCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 4, .pSetLayouts = layouts};
   assert(loonggpu_CreatePipelineLayout(dev, &pi, NULL, &f->pipeline_layout) == VK_SUCCESS);
   VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 6},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 12}};
   VkDescriptorPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
      .maxSets = 6, .poolSizeCount = 2, .pPoolSizes = sizes};
   assert(loonggpu_CreateDescriptorPool(dev, &pci, NULL, &f->pool) == VK_SUCCESS);
   for (unsigned i = 0; i < 6; i++) {
      VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = f->pool, .descriptorSetCount = 1, .pSetLayouts = &f->layout};
      assert(loonggpu_AllocateDescriptorSets(dev, &ai, &f->sets[i]) == VK_SUCCESS);
      VkDescriptorBufferInfo bi[] = {{f->buffers[i % 3], 0, 256},
         {f->buffers[i % 3], 256, 512}, {f->buffers[i % 3], 768, 256}};
      VkWriteDescriptorSet writes[] = {
         {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = f->sets[i],
          .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = bi},
         {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = f->sets[i],
          .dstBinding = 3, .descriptorCount = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, .pBufferInfo = bi + 1},
      };
      loonggpu_UpdateDescriptorSets(dev, 2, writes, 0, NULL);
   }
}
static void descriptors_finish(struct descriptor_fixture *f, unsigned before)
{
   runtime_finish_queues(&f->draw.runtime);
   loonggpu_DestroyDescriptorPool(f->draw.dev, f->pool, NULL);
   loonggpu_DestroyPipelineLayout(f->draw.dev, f->pipeline_layout, NULL);
   loonggpu_DestroyDescriptorSetLayout(f->draw.dev, f->layout, NULL);
   for (unsigned i = 0; i < 3; i++) {
      loonggpu_DestroyBuffer(f->draw.dev, f->buffers[i], NULL);
      loonggpu_FreeMemory(f->draw.dev, f->memories[i], NULL);
   }
   vk_object_base_finish(&f->draw.pipeline.base);
   draw_finish(&f->draw, before);
}
static void bind_set(struct descriptor_fixture *f, VkCommandBuffer cmd,
                     VkPipelineBindPoint point, unsigned index, unsigned set,
                     uint32_t a, uint32_t b, uint32_t c)
{
   uint32_t offsets[] = {a,b,c};
   loonggpu_CmdBindDescriptorSets(cmd, point, f->pipeline_layout, index, 1,
      &f->sets[set], 3, offsets);
}
static void check_table(unsigned draw, unsigned index, uint64_t base,
                        unsigned a, unsigned b, unsigned c)
{
   assert(observed_table[draw][index]);
   assert(observed_address[draw][index][0] == base + a);
   assert(observed_address[draw][index][1] == base + 256 + b);
   assert(observed_address[draw][index][2] == base + 768 + c);
   assert(observed_range[draw][index][0] == 256);
   assert(observed_range[draw][index][1] == 512);
   assert(observed_range[draw][index][2] == 256);
}
static void graphics_bindings(bool secondary)
{
   unsigned before = fd_count(); struct descriptor_fixture f; descriptors_init(&f);
   VkCommandBuffer cmd = f.draw.cmd, original = cmd;
   struct loonggpu_cmd_buffer *primary = loonggpu_cmd_buffer_from_handle(original);
   if (secondary) {
      VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = f.draw.pool, .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY, .commandBufferCount = 1};
      assert(f.draw.runtime.device->vk.dispatch_table.AllocateCommandBuffers(f.draw.dev, &ai, &cmd) == VK_SUCCESS);
      VkCommandBufferInheritanceInfo ii = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
      VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .pInheritanceInfo = &ii};
      assert(loonggpu_BeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
      struct loonggpu_cmd_buffer *s = loonggpu_cmd_buffer_from_handle(cmd);
      s->has_viewport = s->has_scissor = true; s->viewport = primary->viewport; s->scissor = primary->scissor;
      loonggpu_CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, loonggpu_pipeline_to_handle(&f.draw.pipeline));
      begin_scope(&f.draw, cmd, false);
      loonggpu_CmdBindIndexBuffer(cmd, f.draw.index, 1024, VK_INDEX_TYPE_UINT16);
   }
   struct loonggpu_pipeline compute_pipeline = {0};
   vk_object_base_init(&f.draw.runtime.device->vk, &compute_pipeline.base, VK_OBJECT_TYPE_PIPELINE);
   loonggpu_CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, loonggpu_pipeline_to_handle(&compute_pipeline));
   bind_set(&f, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, 0, 2, 256,512,768);
   bind_set(&f, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, 3, 256,512,768);
   bind_set(&f, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, 1, 3, 512,768,1024);
   bind_set(&f, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, 3, 3, 0,256,512);
   loonggpu_CmdDraw(cmd, 3, 1, 0, 0);
   bind_set(&f, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, 0, 2, 768,1024,1280);
   bind_set(&f, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, 1, 4, 1024,1280,1536);
   loonggpu_CmdDrawIndexed(cmd, 3, 1, 0, 0, 0);
   bind_set(&f, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, 3, 1536,1792,2048);
   loonggpu_CmdDraw(cmd, 3, 1, 0, 0);
   /* Last bound sets must not replace earlier draws' resource owners. */
   bind_set(&f, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, 5, 0,0,0);
   bind_set(&f, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, 1, 5, 0,0,0);
   loonggpu_CmdEndRendering(cmd);
   assert(loonggpu_EndCommandBuffer(cmd) == VK_SUCCESS);
   if (secondary) {
      loonggpu_CmdEndRendering(original);
      loonggpu_CmdExecuteCommands(original, 1, &cmd);
      assert(loonggpu_EndCommandBuffer(original) == VK_SUCCESS);
   }
   /* Layout handles may be destroyed while sets and executable commands
    * still need their definitions. Exercise a later update and copy too. */
   struct loonggpu_descriptor_set_layout *retained =
      loonggpu_descriptor_set_layout_from_handle(f.layout);
   assert(retained->vk.ref_cnt == 11);
   loonggpu_DestroyPipelineLayout(f.draw.dev, f.pipeline_layout, NULL);
   f.pipeline_layout = VK_NULL_HANDLE;
   loonggpu_DestroyDescriptorSetLayout(f.draw.dev, f.layout, NULL);
   f.layout = VK_NULL_HANDLE;
   assert(retained->vk.ref_cnt == 6);
   VkDescriptorBufferInfo update_info = {f.buffers[2], 0, 256};
   VkWriteDescriptorSet update = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = f.sets[5], .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &update_info};
   loonggpu_UpdateDescriptorSets(f.draw.dev, 1, &update, 0, NULL);
   VkCopyDescriptorSet copy = {.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = f.sets[5], .dstSet = f.sets[2], .descriptorCount = 1};
   loonggpu_UpdateDescriptorSets(f.draw.dev, 0, NULL, 1, &copy);
   struct loonggpu_descriptor_pool *pool = loonggpu_descriptor_pool_from_handle(f.pool);
   unsigned slot = loonggpu_descriptor_set_from_handle(f.sets[3])->table_slot;
   assert(loonggpu_FreeDescriptorSets(f.draw.dev, f.pool, 1, &f.sets[0]) == VK_SUCCESS);
   f.sets[0] = VK_NULL_HANDLE;
   assert(loonggpu_descriptor_set_from_handle(f.sets[3])->table_slot == slot);
   uint8_t table_before[6 * LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES]; memcpy(table_before, pool->table_map, sizeof(table_before));
   pthread_mutex_lock(&model_lock); hold_completion = true; pthread_mutex_unlock(&model_lock);
   VkFence fence = draw_submit(&f.draw, VK_NULL_HANDLE);
   await_counter(&model_accepted, 1);
   assert(built_count == 3);
   uint64_t a = loonggpu_buffer_from_handle(f.buffers[0])->gpu_va;
   uint64_t b = loonggpu_buffer_from_handle(f.buffers[1])->gpu_va;
   check_table(0,0,a,256,512,768); check_table(0,1,a,512,768,1024);
   check_table(1,0,a,256,512,768); check_table(1,1,b,1024,1280,1536);
   check_table(2,0,a,1536,1792,2048); check_table(2,1,b,1024,1280,1536);
   for (unsigned d = 0; d < 3; d++) {
      check_table(d,3,a,0,256,512); assert(!observed_table[d][2]);
      assert(built_draws[d].pipeline == &f.draw.pipeline);
   }
   assert(observed_table[0][0] != observed_table[1][0]);
   assert(!memcmp(table_before, pool->table_map, sizeof(table_before)));
   unsigned access[3] = {0};
   struct loonggpu_winsys *ws = f.draw.runtime.core.ws;
   pthread_mutex_lock(&ws->lock);
   for (struct loonggpu_resources *r = ws->resources; r; r = r->next)
      for (unsigned i = 0; i < r->count; i++)
         if (!r->views[i].binding)
            for (unsigned b = 0; b < 3; b++)
               if (r->views[i].bo == loonggpu_device_memory_from_handle(f.memories[b])->bo)
                  access[b] |= r->views[i].access;
   pthread_mutex_unlock(&ws->lock);
   assert(access[0] == (LOONGGPU_RESOURCE_ACCESS_READ | LOONGGPU_RESOURCE_ACCESS_WRITE));
   assert(access[1] == access[0] && !access[2]);
   pthread_mutex_lock(&model_lock); hold_completion = false; model_progress(); pthread_mutex_unlock(&model_lock);
   assert(loonggpu_WaitForFences(f.draw.dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(f.draw.dev) == VK_SUCCESS);
   loonggpu_DestroyFence(f.draw.dev, fence, NULL);
   vk_object_base_finish(&compute_pipeline.base);
   descriptors_finish(&f, before);
   printf("PASS %s graphics descriptor snapshots: bind-point isolation, partial rebind, sorted dynamic arrays, fourth set, private tables, stable pool slots and exact pending owners\n", secondary ? "secondary" : "primary");
}
static void stale_and_bounds(void)
{
   unsigned before = fd_count(); struct descriptor_fixture f; descriptors_init(&f);
   bind_set(&f, f.draw.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, 3, 0,256,512);
   struct loonggpu_descriptor_state saved = loonggpu_cmd_buffer_from_handle(f.draw.cmd)->descriptors[0];
   uint8_t tables[LOONGGPU_DESCRIPTOR_SETS * LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES];
   assert(loonggpu_descriptor_state_pack(&saved,tables,sizeof(tables), NULL));
   saved.dynamic_offsets[0][0] = 16384;
   assert(!loonggpu_descriptor_state_pack(&saved,tables,sizeof(tables), NULL));
   saved.dynamic_offsets[0][0] = 0;
   saved.serials[0]--;
   assert(!loonggpu_descriptor_state_pack(&saved,tables,sizeof(tables), NULL));
   saved.serials[0]++;
   assert(loonggpu_FreeDescriptorSets(f.draw.dev, f.pool, 1, &f.sets[3]) == VK_SUCCESS);
   f.sets[3] = VK_NULL_HANDLE;
   assert(!loonggpu_descriptor_state_pack(&saved,tables,sizeof(tables), NULL));
   VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = f.pool, .descriptorSetCount = 1, .pSetLayouts = &f.layout};
   assert(loonggpu_AllocateDescriptorSets(f.draw.dev, &ai, &f.sets[3]) == VK_SUCCESS);
   struct loonggpu_descriptor_set *replacement = loonggpu_descriptor_set_from_handle(f.sets[3]);
   assert(replacement->table_slot == saved.slots[0] && replacement->serial > saved.serials[0]);
   assert(!loonggpu_descriptor_state_pack(&saved,tables,sizeof(tables), NULL));
   saved.sets[0] = (void *)(uintptr_t)1;
   assert(!loonggpu_descriptor_state_pack(&saved,tables,sizeof(tables), NULL));
   uint32_t offsets[3] = {0};
   loonggpu_CmdBindDescriptorSets(f.draw.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
      f.pipeline_layout, 0, 1, &f.sets[1], 2, offsets);
   loonggpu_CmdEndRendering(f.draw.cmd);
   assert(loonggpu_EndCommandBuffer(f.draw.cmd) != VK_SUCCESS);
   uint64_t serial = replacement->serial;
   assert(loonggpu_ResetDescriptorPool(f.draw.dev, f.pool, 0) == VK_SUCCESS);
   struct loonggpu_descriptor_pool *pool = loonggpu_descriptor_pool_from_handle(f.pool);
   assert(!pool->set_count);
   for (unsigned i = 0; i < pool->max_sets; i++) assert(!pool->sets[i]);
   assert(!loonggpu_descriptor_state_pack(&saved,tables,sizeof(tables), NULL));
   assert(loonggpu_AllocateDescriptorSets(f.draw.dev, &ai, &f.sets[0]) == VK_SUCCESS);
   replacement = loonggpu_descriptor_set_from_handle(f.sets[0]);
   assert(!replacement->table_slot && replacement->serial > serial);
   descriptors_finish(&f, before);
   puts("PASS descriptor rejection: dynamic range/count, stale serial, freed/reused slots and pool reset checked before dereferencing a set");
}
static void private_image_and_reuse(void)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   VkDescriptorSetLayout layout;
   VkDescriptorSetLayoutBinding binding = {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT};
   VkDescriptorSetLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1, .pBindings = &binding};
   assert(loonggpu_CreateDescriptorSetLayout(f.dev, &li, NULL, &layout) == VK_SUCCESS);
   VkDescriptorPool pool_handle;
   VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1};
   VkDescriptorPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &size};
   assert(loonggpu_CreateDescriptorPool(f.dev, &pci, NULL, &pool_handle) == VK_SUCCESS);
   VkPipelineLayout pipeline_layout;
   VkPipelineLayoutCreateInfo pli = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &layout};
   assert(loonggpu_CreatePipelineLayout(f.dev, &pli, NULL, &pipeline_layout) == VK_SUCCESS);
   VkDescriptorSet set_handle;
   VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool_handle, .descriptorSetCount = 1, .pSetLayouts = &layout};
   assert(loonggpu_AllocateDescriptorSets(f.dev, &ai, &set_handle) == VK_SUCCESS);
   f.color.vk.layer_count = f.color.vk.level_count = 1;
   VkDescriptorImageInfo image_info = {.imageView = loonggpu_image_view_to_handle(&f.color),
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
   VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set_handle, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = &image_info};
   loonggpu_UpdateDescriptorSets(f.dev, 1, &write, 0, NULL);
   struct loonggpu_descriptor_set *set = loonggpu_descriptor_set_from_handle(set_handle);
   assert(!set->pack_failed);
   uint8_t expected[LOONG_DESCRIPTOR_SLOT_SIZE], shared[LOONG_DESCRIPTOR_SLOT_SIZE];
   memcpy(expected, set->pool->table_map, sizeof(expected));
   /* Fault injection: stale table contents must be rebuilt privately from the
    * current image record, without mutating the shared pool during recording. */
   memset(set->pool->table_map, 0x5a, sizeof(shared));
   memcpy(shared, set->pool->table_map, sizeof(shared));
   loonggpu_CmdBindDescriptorSets(f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
      pipeline_layout, 0, 1, &set_handle, 0, NULL);
   loonggpu_CmdDraw(f.cmd, 3, 1, 0, 0);
   assert(!memcmp(shared, set->pool->table_map, sizeof(shared)));
   struct loonggpu_cmd_buffer *cmd = loonggpu_cmd_buffer_from_handle(f.cmd);
   struct loonggpu_vk_bo *root = NULL, *resources = NULL, *out_root = NULL, *out_resources = NULL;
   uint32_t ib[1024]; size_t words; char error[192];
   assert(loonggpu_draw_build_and_emit(f.runtime.device, cmd, &cmd->draws[0], NULL,
      ib, 1024, &words, &root, &resources, NULL, NULL, NULL, error, sizeof(error)) == VK_SUCCESS);
   assert(!memcmp((uint8_t *)resources->map + LOONGGPU_GRAPHICS_TABLE_OFFSET, expected, sizeof(expected)));
   assert(!memcmp(shared, set->pool->table_map, sizeof(shared)));
   struct loonggpu_device_memory *memory = f.color.image->memory;
   f.color.image->memory = NULL;
   assert(loonggpu_draw_build_and_emit(f.runtime.device, cmd, &cmd->draws[0], NULL,
      ib, 1024, &words, &out_root, &out_resources, root, resources, NULL, error, sizeof(error)) != VK_SUCCESS);
   assert(!out_root && !out_resources);
   f.color.image->memory = memory;
   assert(loonggpu_draw_build_and_emit(f.runtime.device, cmd, &cmd->draws[0], NULL,
      ib, 1024, &words, &out_root, &out_resources, root, resources, NULL, error, sizeof(error)) == VK_SUCCESS);
   assert(out_root == root && out_resources == resources);
   loonggpu_vk_bo_destroy(&f.runtime.core, root); loonggpu_vk_bo_destroy(&f.runtime.core, resources);
   loonggpu_DestroyDescriptorPool(f.dev, pool_handle, NULL);
   loonggpu_DestroyPipelineLayout(f.dev, pipeline_layout, NULL);
   loonggpu_DestroyDescriptorSetLayout(f.dev, layout, NULL);
   draw_finish(&f, before);
   puts("PASS private image descriptors: recording leaves shared bytes untouched, actual builder repacks image, rejected rebuild preserves reusable BO ownership");
}
static VkDescriptorSetLayout clone_layout(struct descriptor_fixture *f, bool reverse, bool different)
{
   struct loonggpu_descriptor_set_layout *original = loonggpu_descriptor_set_layout_from_handle(f->layout);
   VkDescriptorSetLayoutBinding bindings[2];
   for (unsigned i = 0; i < 2; i++) {
      const struct loonggpu_descriptor_binding *b = &original->bindings[reverse ? 1 - i : i];
      bindings[i] = (VkDescriptorSetLayoutBinding){.binding = b->binding,
         .descriptorType = b->type, .descriptorCount = b->count, .stageFlags = b->stages};
      if (different && b->binding == 3) bindings[i].stageFlags |= VK_SHADER_STAGE_VERTEX_BIT;
   }
   VkDescriptorSetLayoutCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 2, .pBindings = bindings};
   VkDescriptorSetLayout layout;
   assert(loonggpu_CreateDescriptorSetLayout(f->draw.dev, &ci, NULL, &layout) == VK_SUCCESS);
   return layout;
}
static VkPipelineLayout make_layout(struct descriptor_fixture *f, unsigned count,
                                    const VkDescriptorSetLayout *sets, unsigned ranges,
                                    const VkPushConstantRange *push)
{
   VkPipelineLayoutCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = count, .pSetLayouts = sets, .pushConstantRangeCount = ranges, .pPushConstantRanges = push};
   VkPipelineLayout layout;
   assert(loonggpu_CreatePipelineLayout(f->draw.dev, &ci, NULL, &layout) == VK_SUCCESS);
   return layout;
}
static void bind_layout(struct descriptor_fixture *f, VkPipelineLayout layout, unsigned index, unsigned count)
{
   const uint32_t offsets[12] = {0};
   loonggpu_CmdBindDescriptorSets(f->draw.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
      layout, index, count, &f->sets[index], count * 3, offsets);
}
static void layout_compatibility(void)
{
   unsigned before = fd_count(); struct descriptor_fixture f; descriptors_init(&f);
   VkDescriptorSetLayout same = clone_layout(&f, true, false), different = clone_layout(&f, false, true);
   assert(!memcmp(loonggpu_descriptor_set_layout_from_handle(same)->vk.blake3,
                  loonggpu_descriptor_set_layout_from_handle(f.layout)->vk.blake3, sizeof(blake3_hash)));
   assert(memcmp(loonggpu_descriptor_set_layout_from_handle(different)->vk.blake3,
                 loonggpu_descriptor_set_layout_from_handle(f.layout)->vk.blake3, sizeof(blake3_hash)));
   VkDescriptorSetLayout sets[4] = {same,same,same,same};
   VkPipelineLayout equal = make_layout(&f, 4, sets, 0, NULL);
   VkPipelineLayout short_layout = make_layout(&f, 1, sets, 0, NULL);
   VkPushConstantRange ranges[2] = {{VK_SHADER_STAGE_VERTEX_BIT,0,16}, {VK_SHADER_STAGE_FRAGMENT_BIT,16,16}};
   VkPipelineLayout push_a = make_layout(&f, 4, sets, 2, ranges);
   VkPushConstantRange reversed[2] = {ranges[1], ranges[0]};
   VkPipelineLayout push_b = make_layout(&f, 4, sets, 2, reversed);
   assert(!memcmp(&loonggpu_pipeline_layout_from_handle(push_a)->key,
                  &loonggpu_pipeline_layout_from_handle(push_b)->key, sizeof(struct loonggpu_layout_key)));
   sets[1] = different;
   VkPipelineLayout changed = make_layout(&f, 4, sets, 0, NULL);
   struct loonggpu_cmd_buffer *cmd = loonggpu_cmd_buffer_from_handle(f.draw.cmd);
   struct loonggpu_descriptor_state *state = &cmd->descriptors[0];
   bind_layout(&f, f.pipeline_layout, 0, 4);
   bind_set(&f, f.draw.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, 1, 1, 256,512,768);
   bind_set(&f, f.draw.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, 0, 4, 0,0,0);
   struct loonggpu_descriptor_state compute = cmd->descriptors[1];
   struct loonggpu_descriptor_state saved = *state;
   bind_layout(&f, equal, 2, 1);
   assert(!memcmp(state, &saved, sizeof(saved)));
   bind_layout(&f, short_layout, 0, 1);
   for (unsigned i = 0; i < 4; i++) assert(state->sets[i]);
   /* Set 0 is compatible. Set 1 differs. Rebinding set 2 also invalidates
    * higher set 3 because the old set-2 prefix differs. */
   bind_layout(&f, changed, 2, 1);
   assert(state->sets[0] && !state->sets[1] && state->sets[2] && !state->sets[3]);
   assert(!state->dynamic_counts[1] && !state->pools[1] && !state->serials[1]);
   assert(!state->dynamic_offsets[1][0] && !state->dynamic_offsets[1][1]);
   assert(!memcmp(&compute, &cmd->descriptors[1], sizeof(compute)));
   /* A disturbed slot retains the disturbing layout identity. */
   bind_layout(&f, equal, 1, 1);
   assert(state->sets[0] && state->sets[1] && !state->sets[2]);
   bind_layout(&f, push_a, 0, 4);
   saved = *state;
   bind_layout(&f, push_b, 2, 1);
   assert(!memcmp(state, &saved, sizeof(saved)));
   /* Pipeline binds themselves do not disturb descriptors. */
   f.draw.pipeline.layout_key = loonggpu_pipeline_layout_from_handle(changed)->key;
   loonggpu_CmdBindPipeline(f.draw.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                           loonggpu_pipeline_to_handle(&f.draw.pipeline));
   assert(!memcmp(state, &saved, sizeof(saved)));
   bind_layout(&f, equal, 2, 1);
   assert(!state->sets[0] && !state->sets[1] && state->sets[2] && !state->sets[3]);
   loonggpu_CmdDraw(f.draw.cmd, 3, 1, 0, 0);
   saved = cmd->draws[0].descriptors;
   struct loonggpu_descriptor_state before_invalid = *state;
   bind_layout(&f, changed, 1, 1);
   assert(cmd->vk.record_result != VK_SUCCESS);
   assert(!memcmp(&before_invalid, state, sizeof(before_invalid)));
   loonggpu_DestroyPipelineLayout(f.draw.dev, equal, NULL);
   loonggpu_DestroyPipelineLayout(f.draw.dev, short_layout, NULL);
   loonggpu_DestroyPipelineLayout(f.draw.dev, changed, NULL);
   loonggpu_DestroyPipelineLayout(f.draw.dev, push_a, NULL);
   loonggpu_DestroyPipelineLayout(f.draw.dev, push_b, NULL);
   loonggpu_DestroyDescriptorSetLayout(f.draw.dev, same, NULL);
   loonggpu_DestroyDescriptorSetLayout(f.draw.dev, different, NULL);
   assert(!memcmp(&saved, &cmd->draws[0].descriptors, sizeof(saved)));
   bind_layout(&f, f.pipeline_layout, 3, 1);
   assert(!state->sets[0] && !state->sets[1] && state->sets[2] && state->sets[3]);
   loonggpu_CmdEndRendering(f.draw.cmd);
   assert(loonggpu_EndCommandBuffer(f.draw.cmd) != VK_SUCCESS);
   descriptors_finish(&f, before);
   puts("PASS layout compatibility: canonical binding/range order, exact prefixes, shorter layouts, lower/higher disturbance, disturbed identity, bind-point isolation, mismatched-set rejection and handle-independent snapshots");
}

struct layout_allocator {
   VkAllocationCallbacks parent;
   VkSystemAllocationScope expected_scope;
   void *live[16];
   unsigned count, freed;
   unsigned allocations_until_failure;
   bool fail;
};
static void *VKAPI_PTR layout_alloc(void *data, size_t size, size_t align, VkSystemAllocationScope scope)
{
   struct layout_allocator *a = data;
   assert(scope == a->expected_scope);
   if (a->fail ||
       (a->allocations_until_failure && --a->allocations_until_failure == 0))
      return NULL;
   void *p = a->parent.pfnAllocation(a->parent.pUserData, size, align, scope);
   assert(p && a->count < ARRAY_SIZE(a->live));
   a->live[a->count++] = p;
   return p;
}
static void VKAPI_PTR layout_free(void *data, void *p)
{
   if (!p) return;
   struct layout_allocator *a = data;
   unsigned i;
   for (i = 0; i < a->count; i++) if (a->live[i] == p) break;
   assert(i < a->count);
   a->live[i] = a->live[--a->count]; a->freed++;
   a->parent.pfnFree(a->parent.pUserData, p);
}
static void layout_lifetime_oom(void)
{
   unsigned before = fd_count(); struct descriptor_fixture f; descriptors_init(&f);
   struct layout_allocator a = {
      .parent = f.draw.runtime.device->vk.alloc,
      .expected_scope = VK_SYSTEM_ALLOCATION_SCOPE_DEVICE,
   };
   VkAllocationCallbacks callbacks = {.pUserData = &a, .pfnAllocation = layout_alloc, .pfnFree = layout_free};
   f.draw.runtime.device->vk.alloc = callbacks;
   VkDescriptorSetLayoutCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
   VkDescriptorSetLayout layout = VK_NULL_HANDLE;
   a.fail = true;
   assert(loonggpu_CreateDescriptorSetLayout(f.draw.dev, &ci, NULL, &layout) == VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(!layout && !a.count);
   a.fail = false;
   assert(loonggpu_CreateDescriptorSetLayout(f.draw.dev, &ci, NULL, &layout) == VK_SUCCESS);
   struct loonggpu_descriptor_set_layout *retained = loonggpu_descriptor_set_layout_from_handle(layout);
   VkPipelineLayoutCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &layout};
   VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
   a.fail = true;
   assert(loonggpu_CreatePipelineLayout(f.draw.dev, &pi, NULL, &pipeline_layout) == VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(!pipeline_layout && retained->vk.ref_cnt == 1 && a.count == 1);
   a.fail = false;
   pipeline_layout = make_layout(&f, 1, &layout, 0, NULL);
   assert(a.count == 2 && retained->vk.ref_cnt == 2);
   loonggpu_DestroyDescriptorSetLayout(f.draw.dev, layout, NULL);
   assert(a.count == 2 && retained->vk.ref_cnt == 1);
   loonggpu_DestroyPipelineLayout(f.draw.dev, pipeline_layout, NULL);
   assert(!a.count && a.freed == 2);
   VkPushConstantRange overflow = {VK_SHADER_STAGE_VERTEX_BIT, UINT32_MAX - 3, 8};
   pi.setLayoutCount = 0; pi.pushConstantRangeCount = 1; pi.pPushConstantRanges = &overflow;
   pipeline_layout = VK_NULL_HANDLE;
   assert(loonggpu_CreatePipelineLayout(f.draw.dev, &pi, NULL, &pipeline_layout) == VK_ERROR_INITIALIZATION_FAILED);
   assert(!pipeline_layout && !a.count);
   VkSamplerCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .flags = VK_SAMPLER_CREATE_SUBSAMPLED_BIT_EXT};
   VkSampler sampler;
   a.expected_scope = VK_SYSTEM_ALLOCATION_SCOPE_OBJECT;
   assert(loonggpu_CreateSampler(f.draw.dev, &sci, NULL, &sampler) == VK_SUCCESS);
   a.expected_scope = VK_SYSTEM_ALLOCATION_SCOPE_DEVICE;
   VkDescriptorSetLayoutBinding binding = {.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .pImmutableSamplers = &sampler};
   ci.bindingCount = 1; ci.pBindings = &binding;
   layout = VK_NULL_HANDLE;
   assert(loonggpu_CreateDescriptorSetLayout(f.draw.dev, &ci, NULL, &layout) == VK_ERROR_FEATURE_NOT_PRESENT);
   assert(!layout && a.count == 1 && a.freed == 2);
   loonggpu_DestroySampler(f.draw.dev, sampler, NULL);
   assert(!a.count && a.freed == 3);
   f.draw.runtime.device->vk.alloc = a.parent;
   descriptors_finish(&f, before);
   puts("PASS runtime layout ownership: device-scope allocator, OOM without leaked references, retained child definitions, range overflow, unsupported immutable cleanup and exact final frees");
}

static VkDescriptorSetLayout immutable_layout(struct draw_fixture *f, VkDescriptorType type,
                                               const VkSampler *sampler)
{
   VkDescriptorSetLayoutBinding b = {.binding = 0, .descriptorType = type,
      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .pImmutableSamplers = sampler};
   VkDescriptorSetLayoutCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1, .pBindings = &b};
   VkDescriptorSetLayout layout;
   assert(loonggpu_CreateDescriptorSetLayout(f->dev, &ci, NULL, &layout) == VK_SUCCESS);
   return layout;
}
static void immutable_conversion_arrays(void)
{
   unsigned before = fd_count();
   struct draw_fixture f;
   draw_init(&f);
   const VkFormat formats[] = {VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
                               VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM};
   VkSampler samplers[2];
   VkDescriptorSetLayout layouts[3];
   for (unsigned pass = 0; pass < 3; pass++) {
      for (unsigned i = 0; i < 2; i++) {
         VkSamplerYcbcrConversionCreateInfo ci = {
            .sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO,
            .format = formats[i], .chromaFilter = VK_FILTER_NEAREST,
            .ycbcrModel = pass == 2 && i == 1 ? VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709 :
                                                  VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY,
         };
         VkSamplerYcbcrConversion conversion;
         assert(vk_common_CreateSamplerYcbcrConversion(f.dev, &ci, NULL, &conversion) == VK_SUCCESS);
         VkSamplerYcbcrConversionInfo info = {
            .sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO, .conversion = conversion,
         };
         VkSamplerCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .pNext = &info, .minFilter = VK_FILTER_LINEAR, .magFilter = VK_FILTER_LINEAR,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
         assert(loonggpu_CreateSampler(f.dev, &sci, NULL, &samplers[i]) == VK_SUCCESS);
         vk_common_DestroySamplerYcbcrConversion(f.dev, conversion, NULL);
      }
      VkDescriptorSetLayoutBinding binding = {.binding = 7,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 2,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .pImmutableSamplers = samplers};
      VkDescriptorSetLayoutCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1, .pBindings = &binding};
      assert(loonggpu_CreateDescriptorSetLayout(f.dev, &ci, NULL, &layouts[pass]) == VK_SUCCESS);
      for (unsigned i = 0; i < 2; i++)
         loonggpu_DestroySampler(f.dev, samplers[i], NULL);
   }
   struct loonggpu_descriptor_set_layout *layout = loonggpu_descriptor_set_layout_from_handle(layouts[0]);
   assert(layout->slot_count == 6 && layout->bindings[0].extra_planes == 2);
   assert(!memcmp(layout->vk.blake3, loonggpu_descriptor_set_layout_from_handle(layouts[1])->vk.blake3,
                  sizeof(blake3_hash)));
   assert(memcmp(layout->vk.blake3, loonggpu_descriptor_set_layout_from_handle(layouts[2])->vk.blake3,
                 sizeof(blake3_hash)));
   VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 12};
   VkDescriptorPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .poolSizeCount = 1, .pPoolSizes = &size, .maxSets = 2};
   VkDescriptorPool pool;
   assert(loonggpu_CreateDescriptorPool(f.dev, &pci, NULL, &pool) == VK_SUCCESS);
   VkDescriptorSet sets[2];
   VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool, .descriptorSetCount = 2, .pSetLayouts = layouts};
   assert(loonggpu_AllocateDescriptorSets(f.dev, &ai, sets) == VK_SUCCESS);
   VkImageView plane = loonggpu_image_view_to_handle(&f.color);
   struct loonggpu_image_view whole[2] = {0};
   VkDescriptorImageInfo images[2];
   for (unsigned i = 0; i < 2; i++) {
      vk_object_base_init(&f.runtime.device->vk, &whole[i].vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
      for (unsigned p = 0; p < 2 + i; p++)
         whole[i].plane_views[p] = plane;
      images[i] = (VkDescriptorImageInfo){.imageView = loonggpu_image_view_to_handle(&whole[i]),
                                          .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
   }
   VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = sets[0], .dstBinding = 7, .descriptorType = size.type,
      .descriptorCount = 2, .pImageInfo = images};
   VkCopyDescriptorSet copy = {.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = sets[0], .srcBinding = 7, .dstSet = sets[1], .dstBinding = 7, .descriptorCount = 2};
   loonggpu_UpdateDescriptorSets(f.dev, 1, &write, 1, &copy);
   for (unsigned i = 0; i < 2; i++) {
      struct loonggpu_descriptor_set *set = loonggpu_descriptor_set_from_handle(sets[i]);
      assert(set->slot_count == 6 && set->writes[0].count == 2);
      for (unsigned slot = 0; slot < 6; slot++) {
         assert(set->image_writes[slot].view == (slot == 2 ? NULL : &f.color));
         if (slot != 2)
            assert(!memcmp(set->image_writes[slot].sampler.words, layout->immutable_samplers[slot].words, 16));
      }
      assert(memcmp(set->image_writes[0].sampler.words, set->image_writes[1].sampler.words, 16));
   }
   loonggpu_DestroyDescriptorPool(f.dev, pool, NULL);
   for (unsigned i = 0; i < 2; i++)
      vk_object_base_finish(&whole[i].vk.base);
   for (unsigned i = 0; i < 3; i++)
      loonggpu_DestroyDescriptorSetLayout(f.dev, layouts[i], NULL);
   draw_finish(&f, before);
}

static void immutable_samplers(void)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   VkSamplerCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_NEAREST,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST, .maxLod = 4};
   VkSampler samplers[3]; uint32_t expected[2][4];
   for (unsigned i = 0; i < 3; i++) {
      ci.flags = i == 2 ? 0 : VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT;
      ci.anisotropyEnable = VK_TRUE;
      ci.maxAnisotropy = i == 2 ? 9.0f : 2.25f;
      if (i == 2) ci.minFilter = VK_FILTER_LINEAR;
      assert(loonggpu_CreateSampler(f.dev, &ci, NULL, &samplers[i]) == VK_SUCCESS);
      if (i != 1) assert(loonggpu_sampler_pack_descriptor(loonggpu_sampler_from_handle(samplers[i]), expected[i / 2]));
   }
   VkDescriptorSetLayout layouts[5] = {
      immutable_layout(&f, VK_DESCRIPTOR_TYPE_SAMPLER, &samplers[0]),
      immutable_layout(&f, VK_DESCRIPTOR_TYPE_SAMPLER, &samplers[1]),
      immutable_layout(&f, VK_DESCRIPTOR_TYPE_SAMPLER, &samplers[2]),
      immutable_layout(&f, VK_DESCRIPTOR_TYPE_SAMPLER, NULL),
      immutable_layout(&f, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &samplers[0]),
   };
   assert(!memcmp(loonggpu_descriptor_set_layout_from_handle(layouts[0])->vk.blake3,
                  loonggpu_descriptor_set_layout_from_handle(layouts[1])->vk.blake3, sizeof(blake3_hash)));
   assert(memcmp(loonggpu_descriptor_set_layout_from_handle(layouts[0])->vk.blake3,
                 loonggpu_descriptor_set_layout_from_handle(layouts[2])->vk.blake3, sizeof(blake3_hash)));
   for (unsigned i = 0; i < 3; i++) loonggpu_DestroySampler(f.dev, samplers[i], NULL);
   VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_SAMPLER,4}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1}};
   VkDescriptorPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 5, .poolSizeCount = 2, .pPoolSizes = sizes};
   VkDescriptorPool pool;
   assert(loonggpu_CreateDescriptorPool(f.dev, &pci, NULL, &pool) == VK_SUCCESS);
   VkDescriptorSet sets[5];
   VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool, .descriptorSetCount = 5, .pSetLayouts = layouts};
   assert(loonggpu_AllocateDescriptorSets(f.dev, &ai, sets) == VK_SUCCESS);
   for (unsigned i = 0; i < 5; i++) loonggpu_DestroyDescriptorSetLayout(f.dev, layouts[i], NULL);
   /* Immutable destinations ignore the supplied sampler, including invalid
    * handle bits; it must never be dereferenced. */
   f.color.vk.layer_count = f.color.vk.level_count = 1;
   VkDescriptorImageInfo image = {.sampler = (VkSampler)(uintptr_t)1,
      .imageView = loonggpu_image_view_to_handle(&f.color), .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
   VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = sets[4], .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .descriptorCount = 1, .pImageInfo = &image};
   loonggpu_UpdateDescriptorSets(f.dev, 1, &write, 0, NULL);
   VkCopyDescriptorSet copies[2] = {
      {.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET, .srcSet = sets[0], .dstSet = sets[3], .descriptorCount = 1},
      {.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET, .srcSet = sets[0], .dstSet = sets[2], .descriptorCount = 1},
   };
   loonggpu_UpdateDescriptorSets(f.dev, 0, NULL, 2, copies);
   struct loonggpu_descriptor_pool *p = loonggpu_descriptor_pool_from_handle(pool);
   for (unsigned i = 0; i < 5; i++) {
      struct loonggpu_descriptor_set *set = loonggpu_descriptor_set_from_handle(sets[i]);
      assert(!set->pack_failed);
      const uint8_t *table = (const uint8_t *)p->table_map + set->table_slot * LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES;
      assert(!memcmp(table + LOONG_DESCRIPTOR_SAMPLER_OFFSET, expected[i == 2], 16));
      const uint32_t *metadata = (const uint32_t *)(table + LOONGGPU_TEXTURE_MASK_OFFSET);
      unsigned taps = (metadata[1] >> LCO_ABI_VK_SAMPLER_ANISO_SHIFT) &
                      BITFIELD_MASK(LCO_ABI_VK_SAMPLER_ANISO_BITS);
      assert(taps == (i == 2 ? 9 : 3));
      assert(!!(metadata[1] & LCO_ABI_VK_SAMPLER_NON_SEAMLESS_CUBE) == (i != 2));
   }
   /* Repack into private execution storage after all source handles died. */
   struct loonggpu_descriptor_set *set = loonggpu_descriptor_set_from_handle(sets[4]);
   struct loonggpu_descriptor_state state = {.count = 1};
   state.sets[0] = set; state.pools[0] = p; state.generations[0] = p->generation;
   state.serials[0] = set->serial; state.slots[0] = set->table_slot;
   uint8_t tables[LOONGGPU_DESCRIPTOR_SETS * LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES];
   assert(loonggpu_descriptor_state_pack(&state, tables, sizeof(tables), NULL));
   assert(!memcmp(tables + LOONG_DESCRIPTOR_SAMPLER_OFFSET, expected[0], 16));
   loonggpu_DestroyDescriptorPool(f.dev, pool, NULL);
   draw_finish(&f, before);
   puts("PASS immutable sampler ownership: semantic identity, destroyed handles, allocation-time sampler, ignored update sampler, copies to mutable/immutable destinations and private combined-image table");
}

static VkDescriptorSetLayout array_layout(VkDevice dev, uint32_t count,
                                          const VkDescriptorSetLayoutBinding *bindings)
{
   VkDescriptorSetLayoutCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = count, .pBindings = bindings};
   VkDescriptorSetLayoutSupport support = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT};
   loonggpu_GetDescriptorSetLayoutSupport(dev, &ci, &support);
   assert(support.supported);
   VkDescriptorSetLayout result = VK_NULL_HANDLE;
   assert(loonggpu_CreateDescriptorSetLayout(dev, &ci, NULL, &result) == VK_SUCCESS);
   return result;
}

static void inline_uniform_template(void)
{
   unsigned before = fd_count();
   struct draw_fixture f;
   draw_init(&f);
   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 8, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
      {1, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 8, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
   };
   VkDescriptorSetLayout layout = array_layout(f.dev, ARRAY_SIZE(bindings), bindings);
   VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 32};
   VkDescriptorPoolInlineUniformBlockCreateInfo inline_pool = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_INLINE_UNIFORM_BLOCK_CREATE_INFO,
      .maxInlineUniformBlockBindings = 2,
   };
   VkDescriptorPoolCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .pNext = &inline_pool,
      .maxSets = 2, .poolSizeCount = 1, .pPoolSizes = &size,
   };
   VkDescriptorPool pool;
   assert(loonggpu_CreateDescriptorPool(f.dev, &pci, NULL, &pool) == VK_SUCCESS);
   VkDescriptorSetAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &layout,
   };
   VkDescriptorSet set, rejected;
   assert(loonggpu_AllocateDescriptorSets(f.dev, &ai, &set) == VK_SUCCESS);
   assert(loonggpu_AllocateDescriptorSets(f.dev, &ai, &rejected) == VK_ERROR_OUT_OF_POOL_MEMORY);
   assert(rejected == VK_NULL_HANDLE);
   const VkDescriptorUpdateTemplateEntry entry = {
      .dstBinding = 0, .dstArrayElement = 4, .descriptorCount = 8,
      .descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, .offset = 4,
   };
   const VkDescriptorUpdateTemplateCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
      .descriptorUpdateEntryCount = 1, .pDescriptorUpdateEntries = &entry,
      .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
      .descriptorSetLayout = layout,
   };
   struct vk_device_dispatch_table *dispatch = &f.runtime.device->vk.dispatch_table;
   VkDescriptorUpdateTemplate templ;
   assert(dispatch->CreateDescriptorUpdateTemplate(f.dev, &ci, NULL, &templ) == VK_SUCCESS);
   const uint32_t data[] = {0, 0xabcdef12, 0x34567890};
   struct loonggpu_descriptor_set *obj = loonggpu_descriptor_set_from_handle(set);
   memset(obj->inline_data->map, 0xa5, 16);
   loonggpu_UpdateDescriptorSetWithTemplate(f.dev, set, templ, data);
   const uint32_t expected[] = {0xa5a5a5a5, data[1], data[2], 0xa5a5a5a5};
   assert(!memcmp(obj->inline_data->map, expected, sizeof(expected)));
   dispatch->DestroyDescriptorUpdateTemplate(f.dev, templ, NULL);
   assert(loonggpu_ResetDescriptorPool(f.dev, pool, 0) == VK_SUCCESS);
   assert(loonggpu_AllocateDescriptorSets(f.dev, &ai, &set) == VK_SUCCESS);
   loonggpu_DestroyDescriptorPool(f.dev, pool, NULL);
   loonggpu_DestroyDescriptorSetLayout(f.dev, layout, NULL);
   draw_finish(&f, before);
}

static void array_updates(bool use_template)
{
   unsigned before = fd_count(); struct descriptor_fixture f; descriptors_init(&f);
   /* Deliberately shuffled, adjacent API bindings, sparse/high binding and a
    * zero-count entry whose otherwise ignored type/stage do not match. */
   VkDescriptorSetLayoutBinding bs[] = {
      {900, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
      {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 0, VK_SHADER_STAGE_VERTEX_BIT, NULL},
      {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
   };
   VkDescriptorSetLayout layouts[] = {array_layout(f.draw.dev, 4, bs), VK_NULL_HANDLE};
   VkDescriptorSetLayoutBinding dst[] = {
      {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
      {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
   };
   layouts[1] = array_layout(f.draw.dev, 2, dst);
   VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 12};
   VkDescriptorPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
      .maxSets = 2, .poolSizeCount = 1, .pPoolSizes = &size};
   VkDescriptorPool pool;
   assert(loonggpu_CreateDescriptorPool(f.draw.dev, &pci, NULL, &pool) == VK_SUCCESS);
   VkDescriptorSet sets[2];
   VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool, .descriptorSetCount = 2, .pSetLayouts = layouts};
   assert(loonggpu_AllocateDescriptorSets(f.draw.dev, &ai, sets) == VK_SUCCESS);
   for (unsigned i = 0; i < ARRAY_SIZE(sets); i++) {
      struct loonggpu_descriptor_set *set = loonggpu_descriptor_set_from_handle(sets[i]);
      uint8_t *table = loonggpu_descriptor_slot(set, 0);
      uint32_t bytes = loonggpu_descriptor_set_table_bytes(set);
      memset(table + bytes, 0xa5, LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES - bytes);
   }
   VkDescriptorBufferInfo info[6];
   for (unsigned i = 0; i < 6; i++) info[i] = (VkDescriptorBufferInfo){f.buffers[i % 3], i * 256, 128};
   VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = sets[0], .dstBinding = 0, .dstArrayElement = 1,
      .descriptorCount = 5, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = info + 1};
   if (use_template) {
      struct {
         VkDescriptorBufferInfo buffer;
         uint64_t padding;
      } data[6] = {0};
      for (unsigned i = 0; i < ARRAY_SIZE(data); i++)
         data[i].buffer = info[i];
      VkDescriptorUpdateTemplateEntry entry = {
         .dstBinding = write.dstBinding, .dstArrayElement = write.dstArrayElement,
         .descriptorCount = write.descriptorCount, .descriptorType = write.descriptorType,
         .offset = sizeof(data[0]), .stride = sizeof(data[0]),
      };
      VkDescriptorUpdateTemplateCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
         .descriptorUpdateEntryCount = 1, .pDescriptorUpdateEntries = &entry,
         .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
         .descriptorSetLayout = layouts[0],
      };
      struct vk_device_dispatch_table *dispatch = &f.draw.runtime.device->vk.dispatch_table;
      VkDescriptorUpdateTemplate templ;
      assert(dispatch->CreateDescriptorUpdateTemplate(f.draw.dev, &ci, NULL, &templ) == VK_SUCCESS);
      loonggpu_UpdateDescriptorSetWithTemplate(f.draw.dev, sets[0], templ, data);
      dispatch->DestroyDescriptorUpdateTemplate(f.draw.dev, templ, NULL);
   } else {
      loonggpu_UpdateDescriptorSets(f.draw.dev, 1, &write, 0, NULL);
   }
   write.dstArrayElement = 0; write.descriptorCount = 1; write.pBufferInfo = info;
   loonggpu_UpdateDescriptorSets(f.draw.dev, 1, &write, 0, NULL);
   VkCopyDescriptorSet copy = {.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = sets[0], .srcBinding = 0, .srcArrayElement = 1,
      .dstSet = sets[1], .dstBinding = 5, .descriptorCount = 5};
   loonggpu_UpdateDescriptorSets(f.draw.dev, 0, NULL, 1, &copy);
   for (unsigned s = 0; s < 2; s++) {
      struct loonggpu_descriptor_set *set = loonggpu_descriptor_set_from_handle(sets[s]);
      const uint8_t *table = (uint8_t *)set->pool->table_map + set->table_slot * LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES;
      for (unsigned i = 0; i < (s ? 5 : 6); i++) {
         unsigned n = i + s;
         struct LG200_BUFFER_DESCRIPTOR decoded;
         assert(LG200_BUFFER_DESCRIPTOR_unpack((const uint32_t *)(table + i * 64), &decoded));
         assert(decoded.base_address == loonggpu_buffer_from_handle(info[n].buffer)->gpu_va + info[n].offset);
         assert(decoded.byte_size == 128);
      }
      /* Unwritten slots stay zero and the guard beyond the layout is intact. */
      for (unsigned i = s ? 5 : 6; i < LOONGGPU_DESCRIPTOR_SLOTS; i++)
         for (unsigned j = 0; j < 64; j++)
            assert(table[i * 64 + j] == (i < set->layout->slot_count ? 0 : 0xa5));
   }
   struct loonggpu_descriptor_set *target = loonggpu_descriptor_set_from_handle(sets[1]);
   assert(target->writes[1].element_buffers[3].token == loonggpu_buffer_from_handle(info[5].buffer)->va_token);
   assert(target->writes[1].element_offsets[3] == info[5].offset);
   uint8_t saved[2 * LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES];
   struct loonggpu_descriptor_pool *p = loonggpu_descriptor_pool_from_handle(pool);
   memcpy(saved, p->table_map, sizeof(saved));
   write.dstArrayElement = 1; write.descriptorCount = 6;
   loonggpu_UpdateDescriptorSets(f.draw.dev, 1, &write, 0, NULL);
   assert(!memcmp(saved, p->table_map, sizeof(saved)));
   copy.descriptorCount = 7;
   loonggpu_UpdateDescriptorSets(f.draw.dev, 0, NULL, 1, &copy);
   assert(!memcmp(saved, p->table_map, sizeof(saved)));
   /* Support and create reject aggregate overflow and duplicate bindings. */
   VkDescriptorSetLayoutCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 4, .pBindings = bs};
   for (unsigned kind = 0; kind < 2; kind++) {
      if (!kind) bs[0].descriptorCount = LOONGGPU_DESCRIPTOR_SLOTS;
      else { bs[0].descriptorCount = 2; bs[0].binding = 0; }
      VkDescriptorSetLayoutSupport support = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT};
      loonggpu_GetDescriptorSetLayoutSupport(f.draw.dev, &ci, &support);
      assert(!support.supported);
      VkDescriptorSetLayout invalid = VK_NULL_HANDLE;
      assert(loonggpu_CreateDescriptorSetLayout(f.draw.dev, &ci, NULL, &invalid) == VK_ERROR_FEATURE_NOT_PRESENT);
      assert(!invalid);
   }
   for (unsigned i = 0; i < 2; i++) loonggpu_DestroyDescriptorSetLayout(f.draw.dev, layouts[i], NULL);
   loonggpu_DestroyDescriptorPool(f.draw.dev, pool, NULL);
   /* A zero-count dynamic binding following a full table owns no slot or
    * dynamic offset, even though its packed base is the end of the table. */
   VkDescriptorSetLayoutBinding full[] = {
      {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, LOONGGPU_DESCRIPTOR_SLOTS, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
      {900, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 0, VK_SHADER_STAGE_VERTEX_BIT, NULL},
   };
   VkDescriptorSetLayout full_layout = array_layout(f.draw.dev, 2, full);
   size.descriptorCount = LOONGGPU_DESCRIPTOR_SLOTS; pci.maxSets = 1;
   assert(loonggpu_CreateDescriptorPool(f.draw.dev, &pci, NULL, &pool) == VK_SUCCESS);
   ai.descriptorPool = pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &full_layout;
   assert(loonggpu_AllocateDescriptorSets(f.draw.dev, &ai, sets) == VK_SUCCESS);
   struct loonggpu_descriptor_set *full_set = loonggpu_descriptor_set_from_handle(sets[0]);
   struct loonggpu_descriptor_state full_state = {.count = 1};
   full_state.sets[0] = full_set; full_state.pools[0] = full_set->pool;
   full_state.slots[0] = full_set->table_slot; full_state.serials[0] = full_set->serial;
   full_state.generations[0] = full_set->pool->generation;
   uint8_t full_table[LOONGGPU_DESCRIPTOR_SETS * LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES]; assert(loonggpu_descriptor_state_pack(&full_state, full_table, sizeof(full_table), NULL));
   assert(!full_set->layout->vk.dynamic_descriptor_count);
   loonggpu_DestroyDescriptorSetLayout(f.draw.dev, full_layout, NULL);
   loonggpu_DestroyDescriptorPool(f.draw.dev, pool, NULL);
   descriptors_finish(&f, before);
   puts("PASS descriptor arrays: adjacent/sparse bindings, nonzero element, rollover over zero entries, different-layout copy, exact decoded bytes, untouched tails and complete-span rejection");
}

static void sampler_arrays(bool border)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   f.color.vk.layer_count = f.color.vk.level_count = 1;
   f.color.image->vk.mip_levels = 1;
   const VkBorderColor colors[] = {VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
      VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE};
   const enum LG200_SAMPLER_BORDER_COLOR_TYPE fixed_colors[] = {
      LG200_SAMPLER_BORDER_COLOR_TYPE_TRANSPARENT_BLACK,
      LG200_SAMPLER_BORDER_COLOR_TYPE_OPAQUE_BLACK,
      LG200_SAMPLER_BORDER_COLOR_TYPE_OPAQUE_WHITE,
   };
   VkSampler samplers[3]; uint32_t words[3][4];
   for (unsigned i = 0; i < 3; i++) {
      VkSamplerCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
         .addressModeU = border ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER : VK_SAMPLER_ADDRESS_MODE_REPEAT,
         .borderColor = colors[i],
         .magFilter = i == 1 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
         .minFilter = i == 2 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST, .maxLod = 4};
      assert(loonggpu_CreateSampler(f.dev, &ci, NULL, &samplers[i]) == VK_SUCCESS);
      assert(loonggpu_sampler_pack_descriptor(loonggpu_sampler_from_handle(samplers[i]), words[i]));
   }
   VkDescriptorSetLayoutBinding bindings[] = {
      {1,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,1,VK_SHADER_STAGE_VERTEX_BIT,NULL},
      {900,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,3,VK_SHADER_STAGE_FRAGMENT_BIT,samplers},
   };
   VkDescriptorSetLayout layouts[2];
   layouts[0] = array_layout(f.dev, 2, bindings);
   bindings[1].pImmutableSamplers = NULL;
   layouts[1] = array_layout(f.dev, 2, bindings);
   VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,2}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,6}};
   VkDescriptorPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 2, .poolSizeCount = 2, .pPoolSizes = sizes};
   VkDescriptorPool pool; VkDescriptorSet sets[2];
   assert(loonggpu_CreateDescriptorPool(f.dev, &pci, NULL, &pool) == VK_SUCCESS);
   VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool, .descriptorSetCount = 2, .pSetLayouts = layouts};
   assert(loonggpu_AllocateDescriptorSets(f.dev, &ai, sets) == VK_SUCCESS);
   for (unsigned i = 0; i < 2; i++) loonggpu_DestroyDescriptorSetLayout(f.dev, layouts[i], NULL);
   VkDescriptorImageInfo info[] = {
      {(VkSampler)(uintptr_t)1,loonggpu_image_view_to_handle(&f.color),VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {(VkSampler)(uintptr_t)1,loonggpu_image_view_to_handle(&f.color),VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {(VkSampler)(uintptr_t)1,loonggpu_image_view_to_handle(&f.color),VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
   };
   VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = sets[0], .dstBinding = 900, .dstArrayElement = 1,
      .descriptorCount = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = info + 1};
   loonggpu_UpdateDescriptorSets(f.dev, 1, &w, 0, NULL);
   w.dstArrayElement = 0; w.descriptorCount = 1; w.pImageInfo = info;
   loonggpu_UpdateDescriptorSets(f.dev, 1, &w, 0, NULL);
   w.dstSet = sets[1];
   w.descriptorCount = 3;
   for (unsigned i = 0; i < 3; i++)
      info[i].sampler = samplers[i];
   loonggpu_UpdateDescriptorSets(f.dev, 1, &w, 0, NULL);
   for (unsigned i = 0; i < 3; i++)
      loonggpu_DestroySampler(f.dev, samplers[i], NULL);
   VkCopyDescriptorSet copies[] = {
      {.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET, .srcSet = sets[1], .srcBinding = 900,
       .dstSet = sets[0], .dstBinding = 900, .dstArrayElement = 1, .descriptorCount = 2},
   };
   loonggpu_UpdateDescriptorSets(f.dev, 0, NULL, ARRAY_SIZE(copies), copies);
   for (unsigned i = 0; i < 2; i++) {
      struct loonggpu_descriptor_set *set = loonggpu_descriptor_set_from_handle(sets[i]);
      struct loonggpu_descriptor_state state = {.count = 1};
      state.sets[0] = set; state.pools[0] = set->pool; state.slots[0] = set->table_slot;
      state.generations[0] = set->pool->generation; state.serials[0] = set->serial;
      uint8_t table[LOONGGPU_DESCRIPTOR_SETS * LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES];
      bool uses_opaque_border = false;
      assert(loonggpu_descriptor_state_pack(&state, table, sizeof(table), &uses_opaque_border));
      assert(uses_opaque_border == border);
      uint32_t image[8]; assert(loonggpu_image_pack_descriptor(&f.color, image));
      for (unsigned n = 0; n < 3; n++) {
         assert(!memcmp(table + (n + 1) * 64, image, sizeof(image)));
         const uint32_t *metadata = (const uint32_t *)(table + (n + 1) * 64 +
                                                      LOONGGPU_TEXTURE_MASK_OFFSET);
         assert(!!(metadata[1] & LCO_ABI_VK_SAMPLER_FIXED_LEVEL) == (n == 0));
         uint32_t expected[4];
         memcpy(expected, words[n], sizeof(expected));
         if (border) {
            struct LG200_SAMPLER_DESCRIPTOR desc;
            assert(LG200_SAMPLER_DESCRIPTOR_unpack(expected, &desc));
            desc.border_color_type = fixed_colors[n];
            desc.border_color_pointer = 0;
            assert(LG200_SAMPLER_DESCRIPTOR_pack(expected, &desc));
         }
         assert(!memcmp(table + (n + 1) * 64 + LOONG_DESCRIPTOR_SAMPLER_OFFSET, expected, sizeof(expected)));
      }
      for (unsigned n = 0; n < 64; n++) assert(!table[n]);
      if (border) {
         VkFormat format = f.color.vk.format;
         f.color.vk.format = VK_FORMAT_R8G8B8A8_SNORM;
         assert(!loonggpu_descriptor_state_pack(&state, table, sizeof(table), NULL));
         state.unsampled_slots = BITFIELD64_RANGE(1, 3);
         assert(loonggpu_descriptor_state_pack(&state, table, sizeof(table), NULL));
         state.unsampled_slots = BITFIELD64_BIT(1);
         assert(!loonggpu_descriptor_state_pack(&state, table, sizeof(table), NULL));
         state.unsampled_slots = 0;
         bool uses_table = false;
         assert(loonggpu_descriptor_state_pack_graphics(&state, table, sizeof(table), &uses_table, 0));
         assert(uses_table);
         f.color.vk.format = format;
      }
   }
   loonggpu_DestroyDescriptorPool(f.dev, pool, NULL); draw_finish(&f, before);
   puts("PASS image/sampler arrays: sparse physical slots, nonzero update element, destroyed immutable handles, mutable copy, immutable destination element and private execution bytes");
}

struct pool_allocator {
   VkAllocationCallbacks parent;
   void *live[32];
   unsigned count, calls, fail_at;
};
static void *VKAPI_PTR pool_alloc(void *data, size_t size, size_t align, VkSystemAllocationScope scope)
{
   struct pool_allocator *a = data;
   assert(scope == VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (++a->calls == a->fail_at) return NULL;
   void *p = a->parent.pfnAllocation(a->parent.pUserData, size, align, scope);
   assert(p && a->count < ARRAY_SIZE(a->live));
   a->live[a->count++] = p;
   return p;
}
static void VKAPI_PTR pool_free(void *data, void *p)
{
   if (!p) return;
   struct pool_allocator *a = data;
   unsigned i;
   for (i = 0; i < a->count; i++) if (a->live[i] == p) break;
   assert(i < a->count);
   a->live[i] = a->live[--a->count];
   a->parent.pfnFree(a->parent.pUserData, p);
}
static void pool_quotas_oom(void)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   struct pool_allocator a = {.parent = f.runtime.device->vk.alloc};
   VkAllocationCallbacks cb = {.pUserData = &a, .pfnAllocation = pool_alloc, .pfnFree = pool_free};
   VkDescriptorSetLayoutBinding binding = {100, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2, VK_SHADER_STAGE_VERTEX_BIT, NULL};
   VkDescriptorSetLayout layout = array_layout(f.dev, 1, &binding), layouts[3] = {layout, layout, layout};
   struct loonggpu_descriptor_set_layout *l = loonggpu_descriptor_set_layout_from_handle(layout);
   VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 3}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 5},
                                  {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
   VkDescriptorPoolCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
      .maxSets = 6, .poolSizeCount = 3, .pPoolSizes = sizes};
   VkDescriptorPool pool = VK_NULL_HANDLE;
   for (unsigned fail = 1; fail <= 3; fail++) {
      a.calls = 0; a.fail_at = fail;
      assert(loonggpu_CreateDescriptorPool(f.dev, &ci, &cb, &pool) == VK_ERROR_OUT_OF_HOST_MEMORY);
      assert(!pool && !a.count);
   }
   a.calls = a.fail_at = 0;
   assert(loonggpu_CreateDescriptorPool(f.dev, &ci, &cb, &pool) == VK_SUCCESS);
   struct loonggpu_descriptor_pool *p = loonggpu_descriptor_pool_from_handle(pool);
   VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &layout};
   VkDescriptorSet keep;
   assert(loonggpu_AllocateDescriptorSets(f.dev, &ai, &keep) == VK_SUCCESS);
   const unsigned baseline = a.count;
   struct loonggpu_descriptor_set *kept = loonggpu_descriptor_set_from_handle(keep);
   uint8_t old_table[LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES]; memcpy(old_table, p->table_map, sizeof(old_table));
   for (unsigned fail = 1; fail <= 6; fail++) {
      a.calls = 0; a.fail_at = fail;
      VkDescriptorSet sets[3] = {keep, keep, keep};
      ai.descriptorSetCount = 3; ai.pSetLayouts = layouts;
      assert(loonggpu_AllocateDescriptorSets(f.dev, &ai, sets) == VK_ERROR_OUT_OF_HOST_MEMORY);
      for (unsigned i = 0; i < 3; i++) assert(!sets[i]);
      assert(a.count == baseline && l->vk.ref_cnt == 2);
      assert(p->set_count == 1 && p->sets[0] == kept);
      assert(p->used[VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER] == 2);
      for (unsigned i = 1; i < p->max_sets; i++) assert(!p->sets[i]);
      assert(!memcmp(old_table, p->table_map, sizeof(old_table)));
   }
   a.calls = a.fail_at = 0;
   VkDescriptorSet sets[3];
   assert(loonggpu_AllocateDescriptorSets(f.dev, &ai, sets) == VK_SUCCESS);
   assert(p->used[VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER] == 8 && l->vk.ref_cnt == 5);
   ai.descriptorSetCount = 1;
   VkDescriptorSet rejected = keep;
   assert(loonggpu_AllocateDescriptorSets(f.dev, &ai, &rejected) == VK_ERROR_OUT_OF_POOL_MEMORY);
   assert(!rejected && p->set_count == 4); /* maxSets is not exhausted. */
   binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   VkDescriptorSetLayout storage = array_layout(f.dev, 1, &binding);
   ai.pSetLayouts = &storage;
   assert(loonggpu_AllocateDescriptorSets(f.dev, &ai, &rejected) == VK_ERROR_OUT_OF_POOL_MEMORY);
   assert(!rejected && !p->used[VK_DESCRIPTOR_TYPE_STORAGE_BUFFER]);
   loonggpu_DestroyDescriptorSetLayout(f.dev, storage, NULL);
   assert(loonggpu_FreeDescriptorSets(f.dev, pool, 3, sets) == VK_SUCCESS);
   assert(p->used[VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER] == 2 && a.count == baseline);
   assert(loonggpu_ResetDescriptorPool(f.dev, pool, 0) == VK_SUCCESS);
   assert(!p->set_count && !p->used[VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER] && l->vk.ref_cnt == 1);
   ai.pSetLayouts = &layout;
   assert(loonggpu_AllocateDescriptorSets(f.dev, &ai, &keep) == VK_SUCCESS);
   loonggpu_DestroyDescriptorSetLayout(f.dev, layout, NULL);
   loonggpu_DestroyDescriptorPool(f.dev, pool, &cb);
   assert(!a.count);
   draw_finish(&f, before);
   puts("PASS descriptor pool: duplicate per-type budgets, exhaustion before maxSets, allocator ownership, all six batch allocation failures, prior-set isolation, quota/ref rollback, free/reset reuse and destruction");
}

#include "compiler/nir/nir_builder.h"
#include "../../compiler/lco_compile.h"
#include "compiler/spirv/spirv.h"
#include "shaders/descriptor-array.h"

static void descriptor_nir(unsigned base)
{
   glsl_type_singleton_init_or_ref();
   struct loonggpu_descriptor_binding bindings[] = {
      {.binding = 800, .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .count = 6, .slot = base},
      {.binding = 900, .type = VK_DESCRIPTOR_TYPE_SAMPLER, .count = 2, .slot = MIN2(base + 6, LOONGGPU_DESCRIPTOR_SLOTS - 2)},
   };
   struct loonggpu_shader_layout layout = {.set_count = 4, .binding_count = {0,0,0,2}, .bindings = {NULL,NULL,NULL,bindings}};
   for (unsigned kind = 0; kind < 5; kind++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, lco_get_nir_options(MESA_SHADER_FRAGMENT), "descriptor arrays");
      nir_variable *v = nir_variable_create(b.shader, nir_var_uniform,
         glsl_array_type(glsl_array_type(glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT), 3, 0), 2, 0), "images");
      v->data.descriptor_set = 3; v->data.binding = kind == 3 ? 799 : 800;
      nir_deref_instr *d = nir_build_deref_var(&b, v);
      nir_def *outer = kind == 2 ? nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4) : nir_imm_int(&b, 1);
      d = nir_build_deref_array(&b, d, outer);
      d = nir_build_deref_array(&b, d, nir_imm_int(&b, kind == 1 ? 3 : 2));
      nir_variable *s = nir_variable_create(b.shader, nir_var_uniform,
         glsl_array_type(glsl_bare_sampler_type(), 2, 0), "samplers");
      s->data.descriptor_set = 3; s->data.binding = 900;
      nir_deref_instr *sampler = nir_build_deref_array_imm(&b, nir_build_deref_var(&b, s), 1);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->op = nir_texop_txl; tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2; tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &d->def);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &sampler->def);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(&b, 0.25f, 0.75f));
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0));
      nir_def_init(&tex->instr, &tex->def, 4, 32); nir_builder_instr_insert(&b, &tex->instr);
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0), .write_mask = 15,
         .src_type = nir_type_float32, .io_semantics.location = FRAG_RESULT_COLOR);
      if (kind == 4) bindings[0].count = 5;
      assert(loonggpu_shader_lower_descriptors(b.shader, &layout) == (kind == 0 || kind == 2));
      if (kind == 0 || kind == 2) {
         int ti = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
         int si = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
         assert(ti >= 0 && si >= 0);
         if (kind == 0)
            assert(nir_src_as_uint(tex->src[ti].src) == (3u << LCO_ABI_VK_DESCRIPTOR_SET_SHIFT) + (base + 5) * 64);
         else
            assert(!nir_src_is_const(tex->src[ti].src));
         assert(nir_src_as_uint(tex->src[si].src) == (3u << LCO_ABI_VK_DESCRIPTOR_SET_SHIFT) + (bindings[1].slot + 1) * 64);
         assert(nir_tex_instr_src_index(tex, nir_tex_src_texture_deref) < 0);
      }
      ralloc_free(b.shader);
   }
   bindings[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   bindings[0].count = 2;
   bindings[0].slot = base == 1018 ? 1022 : base;
   for (unsigned kind = 0; kind < 5; kind++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
         lco_get_nir_options(MESA_SHADER_VERTEX), "buffer descriptor index");
      nir_def *element = kind == 2 ? nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4) :
         nir_imm_int(&b, kind == 1 ? 2 : 1);
      if (kind == 4) bindings[0].slot = LOONGGPU_UPDATE_AFTER_BIND_SLOTS - 1;
      nir_def *index = nir_vulkan_resource_index(&b, 2, 32, element,
         .desc_set = 3, .binding = kind == 3 ? 799 : 800,
         .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
      nir_intrinsic_instr *store = nir_store_output(&b, index, nir_imm_int(&b, 0), .write_mask = 3,
         .src_type = nir_type_uint32, .io_semantics.location = VARYING_SLOT_VAR0);
      assert(loonggpu_shader_lower_descriptors(b.shader, &layout) == (kind == 0 || kind == 2));
      if (!kind) {
         const nir_const_value *value = nir_src_as_const_value(store->src[0]);
         assert(value && value[0].u32 == (3u << LCO_ABI_VK_DESCRIPTOR_SET_SHIFT) + (bindings[0].slot + 1) * 64);
         assert(value[1].u32 == 0);
      } else if (kind == 2) {
         assert(!nir_src_is_const(store->src[0]));
      }
      ralloc_free(b.shader);
   }
   glsl_type_singleton_decref();
   puts("PASS descriptor NIR: fourth set, independent sampler, flattened multidimensional indices, dynamic buffer indexing, and descriptor bounds");
}

/* Equivalent densely named SPIR-V is an independent address-map control.
 * Only OpDecorate Binding literals change; shader operations remain identical. */
static uint32_t *dense_spirv(const uint32_t *source, size_t bytes, uint32_t high)
{
   uint32_t *result = malloc(bytes); assert(result); memcpy(result, source, bytes);
   for (unsigned i = 5; i < bytes / 4;) {
      unsigned len = result[i] >> 16; assert(len);
      if ((result[i] & 0xffff) == SpvOpDecorate && result[i + 2] == SpvDecorationBinding) {
         if (result[i + 3] == 900) result[i + 3] = high;
         else if (result[i + 3] == 1) result[i + 3] = 0;
      }
      i += len;
   }
   return result;
}

static VKAPI_ATTR void VKAPI_CALL
cache_test_properties(VkPhysicalDevice device, VkPhysicalDeviceProperties *properties)
{
   *properties = (VkPhysicalDeviceProperties){.vendorID = 1, .deviceID = 200};
}

static VkResult
create_oom_test_pipeline(VkDevice dev, VkPipelineCache cache,
                         const VkComputePipelineCreateInfo *cs,
                         const VkGraphicsPipelineCreateInfo *gfx,
                         bool lookup, VkPipeline *pipeline)
{
   VkPipelineCreateFlags flags = lookup ? VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT : 0;
   if (cs) {
      VkComputePipelineCreateInfo ci = *cs;
      ci.flags |= flags;
      return loonggpu_CreateComputePipelines(dev, cache, 1, &ci, NULL, pipeline);
   }
   VkGraphicsPipelineCreateInfo ci = *gfx;
   ci.flags |= flags;
   return loonggpu_CreateGraphicsPipelines(dev, cache, 1, &ci, NULL, pipeline);
}

/* Count the LCO allocations on this request after warming its process-wide
 * state. Optional optimizations can recover from allocation failure. Locate
 * the first mandatory allocation and the last (the joined code/constants). */
static void
pipeline_host_oom(struct draw_fixture *f, const VkComputePipelineCreateInfo *cs,
                  const VkGraphicsPipelineCreateInfo *gfx)
{
   f->runtime.physical.vk.dispatch_table.GetPhysicalDeviceProperties = cache_test_properties;
   VkPipelineCacheCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
   VkPipelineCache cache;
   VkPipeline pipeline;
   unsigned allocations = 0;
   uint8_t *reference = NULL;
   size_t ref_size = 0;
   unsigned first_required = 0;
   for (unsigned run = 0; run < 3; ++run) {
      assert(loonggpu_CreatePipelineCache(f->dev, &ci, NULL, &cache) == VK_SUCCESS);
      if (run > 0) {
         if (run == 1) {
            for (unsigned nth = 1; nth < allocations; ++nth) {
               lco_alloc_fail_after(nth);
               VkResult res = create_oom_test_pipeline(f->dev, VK_NULL_HANDLE, cs, gfx, false, &pipeline);
               lco_alloc_fail_after(0);
               if (res == VK_ERROR_OUT_OF_HOST_MEMORY) {
                  assert(pipeline == VK_NULL_HANDLE);
                  first_required = nth;
                  break;
               }
               assert(res == VK_SUCCESS);
               loonggpu_DestroyPipeline(f->dev, pipeline, NULL);
            }
            assert(first_required);
         }
         lco_alloc_fail_after(run == 1 ? first_required : allocations);
         VkResult result = create_oom_test_pipeline(f->dev, cache, cs, gfx, false, &pipeline);
         lco_alloc_fail_after(0);
         assert(result == VK_ERROR_OUT_OF_HOST_MEMORY && pipeline == VK_NULL_HANDLE);
         assert(create_oom_test_pipeline(f->dev, cache, cs, gfx, true, &pipeline) ==
                VK_PIPELINE_COMPILE_REQUIRED && pipeline == VK_NULL_HANDLE);
      }
      lco_alloc_fail_after(UINT_MAX);
      assert(create_oom_test_pipeline(f->dev, cache, cs, gfx, false, &pipeline) == VK_SUCCESS);
      allocations = UINT_MAX - lco_alloc_fail_after(0);
      assert(allocations > 1);
      loonggpu_DestroyPipeline(f->dev, pipeline, NULL);
      size_t size = 0;
      assert(loonggpu_GetPipelineCacheData(f->dev, cache, &size, NULL) == VK_SUCCESS);
      uint8_t *data = malloc(size);
      assert(data && loonggpu_GetPipelineCacheData(f->dev, cache, &size, data) == VK_SUCCESS);
      if (run == 0) {
         reference = data;
         ref_size = size;
      } else {
         assert(size == ref_size && memcmp(reference, data, size) == 0);
         free(data);
      }
      loonggpu_DestroyPipelineCache(f->dev, cache, NULL);
   }
   free(reference);
}

/* Poison every result before each batch. The last item has a pointer but
 * requests zero stages, so even its first sentinel must survive. */
struct batch_feedback {
   VkPipelineCreationFeedbackCreateInfo info;
   VkPipelineCreationFeedback pipeline;
   VkPipelineCreationFeedback stages[3];
};

static void
prepare_batch_feedback(struct batch_feedback *item, const void *next, unsigned count)
{
   memset(item, 0xff, sizeof(*item));
   item->info = (VkPipelineCreationFeedbackCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO,
      .pNext = next, .pPipelineCreationFeedback = &item->pipeline,
      .pipelineStageCreationFeedbackCount = count,
      .pPipelineStageCreationFeedbacks = item->stages,
   };
}

static void
check_batch_feedback(const struct batch_feedback *item, bool created)
{
   const VkPipelineCreationFeedbackFlags flags = created ? VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT : 0;
   assert(item->pipeline.flags == flags);
   uint64_t sum = 0;
   for (unsigned i = 0; i < item->info.pipelineStageCreationFeedbackCount; i++) {
      assert(item->stages[i].flags == flags);
      sum += item->stages[i].duration;
   }
   if (created)
      assert(item->pipeline.duration >= sum);
   assert(item->stages[item->info.pipelineStageCreationFeedbackCount].flags == UINT32_MAX);
}

static void
compute_batch_oom(struct draw_fixture *f, const VkComputePipelineCreateInfo *ci)
{
   struct layout_allocator allocator = {
      .parent = f->runtime.device->vk.alloc,
      .expected_scope = VK_SYSTEM_ALLOCATION_SCOPE_OBJECT,
   };
   const VkAllocationCallbacks callbacks = {
      .pUserData = &allocator,
      .pfnAllocation = layout_alloc,
      .pfnFree = layout_free,
   };
   VkComputePipelineCreateInfo batch[] = {*ci, *ci, *ci};

   for (unsigned early_return = 0; early_return <= 1; ++early_return) {
      if (early_return)
         batch[1].flags |= VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT;

      struct batch_feedback feedback[ARRAY_SIZE(batch)];
      for (unsigned i = 0; i < ARRAY_SIZE(batch); i++) {
         prepare_batch_feedback(&feedback[i], ci->pNext, i == 2 ? 0 : 1);
         batch[i].pNext = &feedback[i].info;
      }
      allocator.allocations_until_failure = 2;
      VkPipeline pipelines[ARRAY_SIZE(batch)];
      assert(loonggpu_CreateComputePipelines(f->dev, VK_NULL_HANDLE,
             ARRAY_SIZE(batch), batch, &callbacks, pipelines) ==
             VK_ERROR_OUT_OF_HOST_MEMORY);
      assert(pipelines[0] && !pipelines[1]);
      assert(!!pipelines[2] == !early_return);
      assert(allocator.count == 2 - early_return);

      for (unsigned i = 0; i < ARRAY_SIZE(pipelines); ++i) {
         check_batch_feedback(&feedback[i], pipelines[i] != VK_NULL_HANDLE);
         loonggpu_DestroyPipeline(f->dev, pipelines[i], &callbacks);
      }
      assert(!allocator.count);
   }
}

static void
compute_cache_target(struct draw_fixture *f, const VkComputePipelineCreateInfo *ci)
{
   f->runtime.physical.vk.dispatch_table.GetPhysicalDeviceProperties = cache_test_properties;
   VkPipelineCacheCreateInfo create = {.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
   VkPipelineCache cache;
   VkPipeline pipeline;
   assert(loonggpu_CreatePipelineCache(f->dev, &create, NULL, &cache) == VK_SUCCESS);
   assert(loonggpu_CreateComputePipelines(f->dev, cache, 1, ci, NULL, &pipeline) == VK_SUCCESS);
   loonggpu_DestroyPipeline(f->dev, pipeline, NULL);
   size_t size = 0;
   assert(loonggpu_GetPipelineCacheData(f->dev, cache, &size, NULL) == VK_SUCCESS);
   uint8_t *data = malloc(size);
   assert(data && loonggpu_GetPipelineCacheData(f->dev, cache, &size, data) == VK_SUCCESS);
   loonggpu_DestroyPipelineCache(f->dev, cache, NULL);

   /* Read the exported object's envelope. Its payload starts with the
    * target profile, independent of the launch metadata after it. */
   struct blob_reader blob;
   blob_reader_init(&blob, data, size);
   blob_read_bytes(&blob, sizeof(struct vk_pipeline_cache_header));
   assert(blob_read_uint32(&blob) == 1);
   blob_read_uint32(&blob); /* object type */
   uint32_t key_size = blob_read_uint32(&blob);
   uint32_t payload_size = blob_read_uint32(&blob);
   blob_read_bytes(&blob, key_size);
   blob_reader_align(&blob, VK_PIPELINE_CACHE_BLOB_ALIGN);
   const uint32_t profile[] = LCO_LG200_TARGET_INIT;
   assert(!blob.overrun && payload_size >= sizeof(profile));
   uint8_t *target = data + (blob.current - blob.data);
   blob_read_bytes(&blob, payload_size);
   assert(!blob.overrun && blob.current == blob.end);
   assert(!memcmp(target, profile, sizeof(profile)));
   create.pInitialData = data;
   create.initialDataSize = size;
   /* An all-zero compile request selects the default. The serialized result
    * always carries the explicit identity, even for that default. */
   for (unsigned i = 0; i < ARRAY_SIZE(profile) + 2; ++i) {
      const bool valid = i == ARRAY_SIZE(profile) + 1;
      memcpy(target, profile, sizeof(profile));
      if (i == 3) {
         /* Force a v1 payload behind a current key and cache UUID. */
         const uint32_t old_abi = 1;
         memcpy(target + offsetof(struct lco_target_id, abi_version), &old_abi, sizeof(old_abi));
      } else if (i < ARRAY_SIZE(profile))
         target[i * sizeof(uint32_t)] ^= 1;
      else if (!valid)
         memset(target, 0, sizeof(profile));
      assert(loonggpu_CreatePipelineCache(f->dev, &create, NULL, &cache) == VK_SUCCESS);
      VkComputePipelineCreateInfo lookup = *ci;
      lookup.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
      VkResult result = loonggpu_CreateComputePipelines(f->dev, cache, 1, &lookup, NULL, &pipeline);
      if (valid) {
         assert(result == VK_SUCCESS);
      } else {
         assert(result == VK_PIPELINE_COMPILE_REQUIRED && pipeline == VK_NULL_HANDLE);
         assert(loonggpu_CreateComputePipelines(f->dev, cache, 1, ci, NULL, &pipeline) == VK_SUCCESS);
      }
      loonggpu_DestroyPipeline(f->dev, pipeline, NULL);
      loonggpu_DestroyPipelineCache(f->dev, cache, NULL);
   }
   free(data);
}

static void
set_compiler_option(const char *name, const char *value)
{
   if (value)
      assert(setenv(name, value, 1) == 0);
   else
      assert(unsetenv(name) == 0);
   lco_codegen_fingerprint_relatch();
}

struct compiler_policy {
   const char *rounds, *check_domain, *attempts, *no_hoist;
};

static void
set_cache_policy(struct compiler_policy policy)
{
   set_compiler_option("LCO_RA_SPILL_ROUNDS", policy.rounds);
   set_compiler_option("LOONG_CHECK_DOMAIN", policy.check_domain);
   set_compiler_option("LCO_RA_RETRY_ATTEMPTS", policy.attempts);
   set_compiler_option("LCO_NO_HOIST_LOADS", policy.no_hoist);
}

/* Serialize the actual program returned by the API, including code and launch
 * metadata. A cache-only replay and a cold compile must agree on both. */
static struct blob
compute_pipeline_payload(VkDevice dev, VkPipelineCache cache,
                         const VkComputePipelineCreateInfo *ci)
{
   VkPipeline handle;
   assert(loonggpu_CreateComputePipelines(dev, cache, 1, ci, NULL, &handle) == VK_SUCCESS);
   VK_FROM_HANDLE(loonggpu_pipeline, pipeline, handle);
   struct blob payload;
   blob_init(&payload);
   assert(pipeline->program->ops->serialize(pipeline->program, &payload));
   assert(payload.size && !payload.out_of_memory);
   loonggpu_DestroyPipeline(dev, handle, NULL);
   return payload;
}

static void
compute_cache_robustness(struct draw_fixture *f, const VkComputePipelineCreateInfo *ci)
{
   struct vk_features *features = &f->runtime.device->vk.enabled_features;
   assert(!features->robustBufferAccess);

   VkPipelineCacheCreateInfo create = {.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
   VkPipelineCache cache;
   assert(loonggpu_CreatePipelineCache(f->dev, &create, NULL, &cache) == VK_SUCCESS);
   struct blob ordinary = compute_pipeline_payload(f->dev, cache, ci);

   features->robustBufferAccess = true;
   VkComputePipelineCreateInfo lookup = *ci;
   lookup.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
   VkPipeline handle;
   assert(loonggpu_CreateComputePipelines(f->dev, cache, 1, &lookup, NULL, &handle) ==
          VK_PIPELINE_COMPILE_REQUIRED && handle == VK_NULL_HANDLE);
   struct blob robust = compute_pipeline_payload(f->dev, cache, ci);
   struct blob warm = compute_pipeline_payload(f->dev, cache, &lookup);
   assert(ordinary.size != robust.size || memcmp(ordinary.data, robust.data, robust.size));
   assert(warm.size == robust.size && !memcmp(warm.data, robust.data, warm.size));

   features->robustBufferAccess = false;
   blob_finish(&warm);
   blob_finish(&robust);
   blob_finish(&ordinary);
   loonggpu_DestroyPipelineCache(f->dev, cache, NULL);
}

static void
compute_cache_alternate(struct draw_fixture *f, const VkComputePipelineCreateInfo *ci)
{
   const char *dump = getenv("LCO_DUMP");
   char *saved_dump = dump ? strdup(dump) : NULL;
   assert(!dump || saved_dump);
   set_compiler_option("LCO_DUMP", NULL);
   VkPipelineCacheCreateInfo create = {.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
   VkPipelineCache cache;
   assert(loonggpu_CreatePipelineCache(f->dev, &create, NULL, &cache) == VK_SUCCESS);
   VkComputePipelineCreateInfo lookup = *ci;
   lookup.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
   const struct compiler_policy policies[] = {{0}, {.rounds = "0"}};
   /* Old tuning requests and new ones produce the same effective key.
    * An explicit canonical value also wins over an inherited alias. */
   const char *old_name = "LCO_RA_CONVEX_SPILL_ROUNDS";
   const char *new_name = "LCO_RA_SPILL_ROUNDS";
   char *old_value = getenv(old_name) ? strdup(getenv(old_name)) : NULL;
   char *new_value = getenv(new_name) ? strdup(getenv(new_name)) : NULL;
   assert((!getenv(old_name) || old_value) && (!getenv(new_name) || new_value));
   set_compiler_option(new_name, NULL);
   set_compiler_option(old_name, "1");
   uint32_t alias_key = lco_codegen_fingerprint();
   set_compiler_option(new_name, "1");
   set_compiler_option(old_name, "3");
   assert(lco_codegen_fingerprint() == alias_key);
   set_compiler_option(new_name, NULL);
   assert(lco_codegen_fingerprint() != alias_key);
   set_compiler_option(old_name, old_value);
   set_compiler_option(new_name, new_value);
   free(old_value);
   free(new_value);

   static const char *const retired[] = {
#define LCO_RETIRED(name) #name,
#include "../../compiler/lco_retired_flags.def"
#undef LCO_RETIRED
   };
   const uint32_t fingerprint = lco_codegen_fingerprint();
   for (unsigned i = 0; i < ARRAY_SIZE(retired); ++i) {
      const char *value = getenv(retired[i]);
      char *saved = value ? strdup(value) : NULL;
      assert(!value || saved);
      set_compiler_option(retired[i], "retired-option-probe");
      assert(lco_codegen_fingerprint() == fingerprint);
      set_compiler_option(retired[i], saved);
      free(saved);
   }
   struct blob expected[ARRAY_SIZE(policies)];
   for (unsigned i = 0; i < ARRAY_SIZE(policies); ++i) {
      set_cache_policy(policies[i]);
      VkPipeline handle;
      assert(loonggpu_CreateComputePipelines(f->dev, cache, 1, &lookup, NULL, &handle) ==
             VK_PIPELINE_COMPILE_REQUIRED && handle == VK_NULL_HANDLE);
      expected[i] = compute_pipeline_payload(f->dev, cache, ci);
   }
   /* Both policies may choose identical registers. The required cold miss
    * above tests key separation, and each hit below has its own cold oracle. */
   set_compiler_option("LCO_DUMP", "cfg");
   for (unsigned i = 0; i < ARRAY_SIZE(policies); ++i) {
      set_cache_policy(policies[i]);
      struct blob hit = compute_pipeline_payload(f->dev, cache, &lookup);
      struct blob cold = compute_pipeline_payload(f->dev, VK_NULL_HANDLE, ci);
      assert(hit.size == expected[i].size && !memcmp(hit.data, expected[i].data, hit.size));
      assert(cold.size == hit.size && !memcmp(cold.data, hit.data, hit.size));
      blob_finish(&cold);
      blob_finish(&hit);
      blob_finish(&expected[i]);
   }
   loonggpu_DestroyPipelineCache(f->dev, cache, NULL);
   set_compiler_option("LCO_DUMP", saved_dump);
   free(saved_dump);
}

static void
compute_cache_policy(struct draw_fixture *f, const VkComputePipelineCreateInfo *ci)
{
   const struct {
      struct compiler_policy fill, hit, miss;
   } cases[] = {
      {{0}, {.attempts = "invalid"}, {.attempts = "1"}},
      {{.attempts = "2"}, {.attempts = "0x2"}, {.attempts = "3"}},
      {{.no_hoist = ""}, {.no_hoist = "0"}, {0}},
      {{0}, {.rounds = "999"}, {.rounds = "0"}},
      {{.rounds = "1"}, {.rounds = "01"}, {.rounds = "2"}},
      {{0}, {.check_domain = "0x1f"}, {.check_domain = "3"}},
      {{.check_domain = "3"}, {.check_domain = "023"}, {.check_domain = "4"}},
   };
   const char *names[] = {"LCO_RA_SPILL_ROUNDS", "LOONG_CHECK_DOMAIN",
                          "LCO_RA_RETRY_ATTEMPTS", "LCO_NO_HOIST_LOADS"};
   char *saved[ARRAY_SIZE(names)];
   for (unsigned i = 0; i < ARRAY_SIZE(names); ++i) {
      const char *previous = getenv(names[i]);
      saved[i] = previous ? strdup(previous) : NULL;
      assert(!previous || saved[i]);
   }

   VkPipelineCacheCreateInfo create = {.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
   VkComputePipelineCreateInfo lookup = *ci;
   lookup.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      VkPipelineCache cache;
      VkPipeline pipeline;
      set_cache_policy(cases[i].fill);
      assert(loonggpu_CreatePipelineCache(f->dev, &create, NULL, &cache) == VK_SUCCESS);
      assert(loonggpu_CreateComputePipelines(f->dev, cache, 1, ci, NULL, &pipeline) == VK_SUCCESS);
      loonggpu_DestroyPipeline(f->dev, pipeline, NULL);
      set_cache_policy(cases[i].hit);
      assert(loonggpu_CreateComputePipelines(f->dev, cache, 1, &lookup, NULL, &pipeline) == VK_SUCCESS);
      loonggpu_DestroyPipeline(f->dev, pipeline, NULL);
      set_cache_policy(cases[i].miss);
      assert(loonggpu_CreateComputePipelines(f->dev, cache, 1, &lookup, NULL, &pipeline) ==
             VK_PIPELINE_COMPILE_REQUIRED && pipeline == VK_NULL_HANDLE);
      loonggpu_DestroyPipelineCache(f->dev, cache, NULL);
   }
   compute_cache_alternate(f, ci);
   for (unsigned i = 0; i < ARRAY_SIZE(names); ++i) {
      set_compiler_option(names[i], saved[i]);
      free(saved[i]);
   }
}

struct retry_observer {
   unsigned calls, limit, first_units;
   bool cancel;
   enum lco_failure_reason failure[2];
};

static struct retry_observer *observe_retry;

#ifndef LOONGGPU_TEST_DISPATCH_ORDER
enum lco_status __wrap_lco_compile_shader_nir_with_budget(
   nir_shader *nir, struct lco_work_budget *work, struct lco_binary *out);
enum lco_status __real_lco_compile_shader_nir_with_budget(
   nir_shader *nir, struct lco_work_budget *work, struct lco_binary *out);

static bool
cancel_graphics_retry(void *data)
{
   const struct retry_observer *observer = data;
   return observer->cancel && observer->calls == 2;
}

/* The public Vulkan API has no compile-work limit or cancellation callback.
 * Supply them at the request boundary while running the driver's real retry,
 * status mapping, cache lookup and publication. */
enum lco_status
__wrap_lco_compile_shader_nir_with_budget(nir_shader *nir, struct lco_work_budget *work,
                                          struct lco_binary *out)
{
   if (!observe_retry || nir->info.stage != MESA_SHADER_FRAGMENT)
      return __real_lco_compile_shader_nir_with_budget(nir, work, out);
   struct retry_observer *observer = observe_retry;
   unsigned i = observer->calls++;
   assert(i < ARRAY_SIZE(observer->failure));
   if (i)
      assert(work->used == observer->first_units);
   const struct lco_compile_options *saved = work->options;
   struct lco_compile_options options = *saved;
   options.attempt_limit = observer->limit;
   options.is_cancelled = cancel_graphics_retry;
   options.cancel_data = observer;
   work->options = &options;
   enum lco_status status = __real_lco_compile_shader_nir_with_budget(nir, work, out);
   work->options = saved;
   observer->failure[i] = out->failure;
   if (!i)
      observer->first_units = work->used;
   return status;
}
#endif

static void
graphics_retry_cache(VkDevice dev, VkGraphicsPipelineCreateInfo ci,
                     VkPipelineShaderStageCreateInfo stages[2], const char *path)
{
   size_t size = 0;
   void *spirv = os_read_file(path, &size);
   assert(spirv && size && size % 4 == 0);
   VkShaderModuleCreateInfo module = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size, .pCode = spirv};
   VkShaderModule fs;
   assert(loonggpu_CreateShaderModule(dev, &module, NULL, &fs) == VK_SUCCESS);
   free(spirv);
   VkPipelineShaderStageCreateInfo retry_stages[] = {stages[0], stages[1]};
   retry_stages[1].module = fs;
   ci.pStages = retry_stages;

   VkPipeline control;
   struct retry_observer baseline = {0};
   observe_retry = &baseline;
   assert(loonggpu_CreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &control) == VK_SUCCESS);
   observe_retry = NULL;
   assert(baseline.calls == 2 && baseline.first_units &&
          baseline.failure[0] == LCO_FAILURE_SHADER_CODE_SIZE && baseline.failure[1] == LCO_FAILURE_NONE);
   VK_FROM_HANDLE(loonggpu_pipeline, reference, control);
   assert(reference->fs->constant_size && reference->fs_binary.code_size);
   VkPipelineCacheCreateInfo create = {.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
   VkPipelineCache cache;
   assert(loonggpu_CreatePipelineCache(dev, &create, NULL, &cache) == VK_SUCCESS);
   VkGraphicsPipelineCreateInfo lookup = ci;
   lookup.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
   VkPipeline pipe;
   for (unsigned i = 0; i < 2; ++i) {
      struct retry_observer failure = {.limit = i ? 0 : baseline.first_units, .cancel = i == 1};
      observe_retry = &failure;
      assert(loonggpu_CreateGraphicsPipelines(dev, cache, 1, &ci, NULL, &pipe) == VK_ERROR_UNKNOWN);
      observe_retry = NULL;
      assert(failure.calls == 2 && failure.failure[0] == LCO_FAILURE_SHADER_CODE_SIZE);
      assert(failure.failure[1] == (i ? LCO_FAILURE_CANCELLED : LCO_FAILURE_ATTEMPT_LIMIT));
      assert(pipe == VK_NULL_HANDLE);
      assert(loonggpu_CreateGraphicsPipelines(dev, cache, 1, &lookup, NULL, &pipe) ==
             VK_PIPELINE_COMPILE_REQUIRED && pipe == VK_NULL_HANDLE);
   }
   assert(loonggpu_CreateGraphicsPipelines(dev, cache, 1, &ci, NULL, &pipe) == VK_SUCCESS);
   loonggpu_DestroyPipeline(dev, pipe, NULL);
   assert(loonggpu_CreateGraphicsPipelines(dev, cache, 1, &lookup, NULL, &pipe) == VK_SUCCESS);
   VK_FROM_HANDLE(loonggpu_pipeline, hit, pipe);
   assert(hit->fs_binary.code_size == reference->fs_binary.code_size &&
          hit->fs->constant_size == reference->fs->constant_size);
   assert(!memcmp(hit->fs_binary.code, reference->fs_binary.code,
                  hit->fs_binary.code_size + hit->fs->constant_size));
   loonggpu_DestroyPipeline(dev, pipe, NULL);
   fprintf(stdout, "PASS compact retry cache: first compile %u work units, %zu code bytes, "
                   "%u constant bytes, budget/cancel misses and byte-identical replay\n",
           baseline.first_units, reference->fs_binary.code_size, reference->fs->constant_size);
   loonggpu_DestroyPipeline(dev, control, NULL);
   loonggpu_DestroyPipelineCache(dev, cache, NULL);
   loonggpu_DestroyShaderModule(dev, fs, NULL);
}

static void
graphics_batch_oom(struct draw_fixture *f, const VkGraphicsPipelineCreateInfo *ci)
{
   struct layout_allocator allocator = {
      .parent = f->runtime.device->vk.alloc,
      .expected_scope = VK_SYSTEM_ALLOCATION_SCOPE_OBJECT,
   };
   const VkAllocationCallbacks callbacks = {
      .pUserData = &allocator,
      .pfnAllocation = layout_alloc,
      .pfnFree = layout_free,
   };
   VkGraphicsPipelineCreateInfo batch[] = {*ci, *ci, *ci};

   for (unsigned early_return = 0; early_return <= 1; ++early_return) {
      if (early_return)
         batch[1].flags |= VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT;

      struct batch_feedback feedback[ARRAY_SIZE(batch)];
      for (unsigned i = 0; i < ARRAY_SIZE(batch); i++) {
         prepare_batch_feedback(&feedback[i], ci->pNext, i == 2 ? 0 : ci->stageCount);
         batch[i].pNext = &feedback[i].info;
      }
      allocator.allocations_until_failure = 2;
      VkPipeline pipelines[ARRAY_SIZE(batch)];
      assert(loonggpu_CreateGraphicsPipelines(f->dev, VK_NULL_HANDLE,
             ARRAY_SIZE(batch), batch, &callbacks, pipelines) ==
             VK_ERROR_OUT_OF_HOST_MEMORY);
      assert(pipelines[0] && !pipelines[1]);
      assert(!!pipelines[2] == !early_return);
      assert(allocator.count == 2 - early_return);

      for (unsigned i = 0; i < ARRAY_SIZE(pipelines); ++i) {
         check_batch_feedback(&feedback[i], pipelines[i] != VK_NULL_HANDLE);
         loonggpu_DestroyPipeline(f->dev, pipelines[i], &callbacks);
      }
      assert(!allocator.count);
   }
}

static void
vertex_rgb_cache(VkDevice dev, VkGraphicsPipelineCreateInfo ci, const char *path)
{
   size_t size;
   void *spirv = os_read_file(path, &size);
   assert(spirv && size && size % 4 == 0);
   VkShaderModuleCreateInfo module = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size, .pCode = spirv};
   VkPipelineShaderStageCreateInfo stage = ci.pStages[0];
   assert(loonggpu_CreateShaderModule(dev, &module, NULL, &stage.module) == VK_SUCCESS);
   free(spirv);
   ci.stageCount = 1;
   ci.pStages = &stage;
   VkPipelineRasterizationStateCreateInfo raster = *ci.pRasterizationState;
   raster.rasterizerDiscardEnable = true;
   ci.pRasterizationState = &raster;
   VkVertexInputBindingDescription binding = {0, 8, VK_VERTEX_INPUT_RATE_VERTEX};
   VkVertexInputAttributeDescription attr = {.location = 7};
   VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &binding,
      .vertexAttributeDescriptionCount = 1, .pVertexAttributeDescriptions = &attr,
   };
   ci.pVertexInputState = &vi;

   const VkFormat formats[] = {VK_FORMAT_R8G8B8_UINT, VK_FORMAT_R16G16B16_UINT,
                               VK_FORMAT_R8G8B8A8_UINT};
   VkPipelineCacheCreateInfo create = {.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
   VkPipelineCache cache;
   assert(loonggpu_CreatePipelineCache(dev, &create, NULL, &cache) == VK_SUCCESS);
   VkPipeline cold[ARRAY_SIZE(formats)];
   for (unsigned i = 0; i < ARRAY_SIZE(formats); ++i) {
      attr.format = formats[i];
      VkPipeline pipe;
      ci.flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
      assert(loonggpu_CreateGraphicsPipelines(dev, cache, 1, &ci, NULL, &pipe) ==
             VK_PIPELINE_COMPILE_REQUIRED && pipe == VK_NULL_HANDLE);
      ci.flags = 0;
      assert(loonggpu_CreateGraphicsPipelines(dev, cache, 1, &ci, NULL, &pipe) == VK_SUCCESS);
      loonggpu_DestroyPipeline(dev, pipe, NULL);
      assert(loonggpu_CreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &cold[i]) ==
             VK_SUCCESS);
      const struct lco_binary *current = &loonggpu_pipeline_from_handle(cold[i])->vs_binary;
      for (unsigned j = 0; j < i; ++j) {
         const struct lco_binary *other = &loonggpu_pipeline_from_handle(cold[j])->vs_binary;
         assert(current->code_size != other->code_size ||
                memcmp(current->code, other->code, current->code_size));
      }
   }
   const unsigned replay[] = {0, 1, 0, 2, 0};
   ci.flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
   for (unsigned i = 0; i < ARRAY_SIZE(replay); ++i) {
      const unsigned variant = replay[i];
      attr.format = formats[variant];
      VkPipeline pipe;
      assert(loonggpu_CreateGraphicsPipelines(dev, cache, 1, &ci, NULL, &pipe) == VK_SUCCESS);
      const struct loonggpu_pipeline *hit = loonggpu_pipeline_from_handle(pipe);
      const struct loonggpu_pipeline *ref = loonggpu_pipeline_from_handle(cold[variant]);
      assert(hit->vs_binary.code_size == ref->vs_binary.code_size &&
             hit->vs->constant_size == ref->vs->constant_size);
      assert(!memcmp(hit->vs_binary.code, ref->vs_binary.code,
                     ref->vs_binary.code_size + ref->vs->constant_size));
      loonggpu_DestroyPipeline(dev, pipe, NULL);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(formats); ++i)
      loonggpu_DestroyPipeline(dev, cold[i], NULL);
   loonggpu_DestroyPipelineCache(dev, cache, NULL);
   loonggpu_DestroyShaderModule(dev, stage.module, NULL);
   puts("PASS integer RGB8, RGB16 and RGBA8 cache-only replay matches cold vertex binaries");
}

static void compute_workgroup_shape(const struct loonggpu_shader_layout *layout)
{
   uint32_t spirv[ARRAY_SIZE(descriptor_comp)];
   memcpy(spirv, descriptor_comp, sizeof(spirv));
   uint32_t *local_size = NULL;
   for (unsigned i = 5; i < ARRAY_SIZE(spirv); i += spirv[i] >> 16) {
      const uint16_t op = spirv[i];
      if (op == SpvOpExecutionMode && spirv[i + 2] == SpvExecutionModeLocalSize)
         local_size = spirv + i + 3;
      if (op == SpvOpDecorate && spirv[i + 2] == SpvDecorationBuiltIn &&
          spirv[i + 3] == SpvBuiltInWorkgroupSize) {
         /* Use the execution mode as the only source of the workgroup size. */
         for (unsigned j = 1; j < 4; j++)
            spirv[i + j] = (1u << 16) | SpvOpNop;
         spirv[i] = (1u << 16) | SpvOpNop;
      }
   }
   assert(local_size);
   struct loonggpu_shader_layout lowered = *layout;
   lowered.lower_wide_workgroups = true;
   struct loonggpu_shader_binary shader;

   static const struct {
      uint32_t api, physical;
   } sizes[] = {
      {256, 256}, {257, 160}, {288, 160}, {289, 160},
      {320, 160}, {321, 192}, {511, 256}, {512, 256},
      {513, 192}, {552, 192}, {972, 256}, {1024, 256},
   };
   local_size[1] = local_size[2] = 1;
   for (unsigned i = 0; i < ARRAY_SIZE(sizes); i++) {
      local_size[0] = sizes[i].api;
      assert(loonggpu_shader_compile(MESA_SHADER_COMPUTE, spirv, ARRAY_SIZE(spirv),
                                     "main", NULL, false, false, &lowered,
                                     &shader).status == LCO_SUCCESS);
      assert(shader.local_size[0] == sizes[i].physical && shader.local_size[1] == 1 &&
             shader.local_size[2] == 1 && shader.api_workgroup_invocations == sizes[i].api);
      free(shader.code);
   }

   local_size[0] = 8;
   local_size[2] = 64;
   assert(loonggpu_shader_compile(MESA_SHADER_COMPUTE, spirv, ARRAY_SIZE(spirv),
                                  "main", NULL, false, false, &lowered,
                                  &shader).status == LCO_SUCCESS);
   assert(shader.local_size[0] == 256 && shader.local_size[1] == 1 &&
          shader.local_size[2] == 1 && shader.api_workgroup_invocations == 512);
   free(shader.code);

   /* The product still fits, but flattening must not hide an illegal Z. */
   local_size[0] = 4;
   local_size[2] = 65;
   assert(loonggpu_shader_compile(MESA_SHADER_COMPUTE, spirv, ARRAY_SIZE(spirv),
                                  "main", NULL, false, false, &lowered,
                                  &shader).status == LCO_ERROR_INVALID_IR);

   lowered.lower_wide_workgroups = false;
   local_size[0] = 16;
   local_size[2] = 64;
   assert(loonggpu_shader_compile(MESA_SHADER_COMPUTE, spirv, ARRAY_SIZE(spirv),
                                  "main", NULL, false, false, &lowered,
                                  &shader).status == LCO_SUCCESS);
   assert(shader.local_size[0] == 512 && shader.local_size[1] == 1 &&
          shader.local_size[2] == 1 && shader.api_workgroup_invocations == 1024);
   free(shader.code);

   local_size[0] = 205;
   local_size[2] = 5;
   assert(loonggpu_shader_compile(MESA_SHADER_COMPUTE, spirv, ARRAY_SIZE(spirv),
                                  "main", NULL, false, false, &lowered,
                                  &shader).status == LCO_ERROR_INVALID_IR);
}

static void descriptor_compilation(const char *retry_shader, const char *rgb_shader)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   VkDescriptorSetLayoutBinding cb[] = {
      {1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,2,VK_SHADER_STAGE_COMPUTE_BIT,NULL},
      {900,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,2,VK_SHADER_STAGE_COMPUTE_BIT,NULL},
   };
   VkDescriptorSetLayout set_layout = array_layout(f.dev, 2, cb);
   struct loonggpu_descriptor_set_layout *sl = loonggpu_descriptor_set_layout_from_handle(set_layout);
   struct loonggpu_shader_layout sparse = {.set_count = 1, .binding_count = {2}, .bindings = {sl->bindings}};
   compute_workgroup_shape(&sparse);
   struct loonggpu_descriptor_binding dense_bindings[2]; memcpy(dense_bindings, sl->bindings, sizeof(dense_bindings));
   dense_bindings[0].binding = 0; dense_bindings[1].binding = 2;
   struct loonggpu_shader_layout dense = {.set_count = 1, .binding_count = {2}, .bindings = {dense_bindings}};
   uint32_t *control = dense_spirv(descriptor_comp, sizeof(descriptor_comp), 2);
   struct loonggpu_shader_binary a = {0}, b = {0};
   assert(loonggpu_shader_compile(MESA_SHADER_COMPUTE, descriptor_comp, ARRAY_SIZE(descriptor_comp), "main", NULL, false, false, &sparse, &a).status == LCO_SUCCESS);
   assert(loonggpu_shader_compile(MESA_SHADER_COMPUTE, control, ARRAY_SIZE(descriptor_comp), "main", NULL, false, false, &dense, &b).status == LCO_SUCCESS);
   assert(a.code_size && a.code_size == b.code_size && !memcmp(a.code, b.code, a.code_size));
   free(a.code); free(b.code); free(control);
   VkPipelineLayoutCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &set_layout};
   VkPipelineLayout pipeline_layout;
   assert(loonggpu_CreatePipelineLayout(f.dev, &pi, NULL, &pipeline_layout) == VK_SUCCESS);
   VkShaderModuleCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(descriptor_comp), .pCode = descriptor_comp};
   VkShaderModule module;
   assert(loonggpu_CreateShaderModule(f.dev, &si, NULL, &module) == VK_SUCCESS);
   VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main"}, .layout = pipeline_layout};
   VkPipeline pipeline;
   pipeline_host_oom(&f, &ci, NULL);
   compute_batch_oom(&f, &ci);
   compute_cache_target(&f, &ci);
   compute_cache_policy(&f, &ci);
   compute_cache_robustness(&f, &ci);
   assert(loonggpu_CreateComputePipelines(f.dev, VK_NULL_HANDLE, 1, &ci, NULL, &pipeline) == VK_SUCCESS);
   loonggpu_DestroyPipeline(f.dev, pipeline, NULL);
   loonggpu_DestroyShaderModule(f.dev, module, NULL);
   loonggpu_DestroyPipelineLayout(f.dev, pipeline_layout, NULL);
   loonggpu_DestroyDescriptorSetLayout(f.dev, set_layout, NULL);
   cb[0] = (VkDescriptorSetLayoutBinding){1,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,1,VK_SHADER_STAGE_FRAGMENT_BIT,NULL};
   cb[1] = (VkDescriptorSetLayoutBinding){900,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,2,VK_SHADER_STAGE_FRAGMENT_BIT,NULL};
   set_layout = array_layout(f.dev, 2, cb);
   sl = loonggpu_descriptor_set_layout_from_handle(set_layout); sparse.bindings[0] = sl->bindings;
   memcpy(dense_bindings, sl->bindings, sizeof(dense_bindings));
   dense_bindings[0].binding = 0; dense_bindings[1].binding = 1;
   control = dense_spirv(descriptor_frag, sizeof(descriptor_frag), 1);
   struct loonggpu_shader_binary va = {0}, vb = {0};
   VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
   const struct loonggpu_graphics_stage vertex = {
      .spirv = descriptor_vert, .word_count = ARRAY_SIZE(descriptor_vert), .entrypoint = "main",
   };
   const struct loonggpu_graphics_stage fragment = {
      .spirv = descriptor_frag, .word_count = ARRAY_SIZE(descriptor_frag), .entrypoint = "main",
   };
   const struct loonggpu_graphics_stage control_fragment = {
      .spirv = control, .word_count = ARRAY_SIZE(descriptor_frag), .entrypoint = "main",
   };
   assert(loonggpu_shader_link_compile(&vertex, &fragment, NULL, &format, 1, NULL, false, true, false, false,
                                      LOONGGPU_DEPTH_QUERY_NONE, MESA_PRIM_TRIANGLES, false, false,
      &sparse, NULL, 0, 0, &va, &a, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL).status == LCO_SUCCESS);
   assert(loonggpu_shader_link_compile(&vertex, &control_fragment, NULL, &format, 1, NULL, false, true, false, false,
                                      LOONGGPU_DEPTH_QUERY_NONE, MESA_PRIM_TRIANGLES, false, false,
      &dense, NULL, 0, 0, &vb, &b, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL).status == LCO_SUCCESS);
   assert(a.code_size && a.code_size == b.code_size && !memcmp(a.code, b.code, a.code_size));
   assert(va.code_size && va.code_size == vb.code_size && !memcmp(va.code, vb.code, va.code_size));
   free(a.code); free(b.code); free(va.code); free(vb.code); free(control);
   assert(loonggpu_CreatePipelineLayout(f.dev, &pi, NULL, &pipeline_layout) == VK_SUCCESS);
   VkShaderModule stages[2];
   si.codeSize = sizeof(descriptor_vert); si.pCode = descriptor_vert;
   assert(loonggpu_CreateShaderModule(f.dev, &si, NULL, &stages[0]) == VK_SUCCESS);
   si.codeSize = sizeof(descriptor_frag); si.pCode = descriptor_frag;
   assert(loonggpu_CreateShaderModule(f.dev, &si, NULL, &stages[1]) == VK_SUCCESS);
   VkPipelineShaderStageCreateInfo shader_stages[2] = {
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = stages[0], .pName = "main"},
      {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
       .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = stages[1], .pName = "main"},
   };
   VkPipelineRenderingCreateInfo rendering = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1, .pColorAttachmentFormats = &format};
   VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
   VkPipelineInputAssemblyStateCreateInfo assembly = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
   VkViewport vp = {0,0,4,1,0,1}; VkRect2D sc = {{0,0},{4,1}};
   VkPipelineViewportStateCreateInfo viewport = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc};
   VkPipelineRasterizationStateCreateInfo raster = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL, .lineWidth = 1};
   VkPipelineMultisampleStateCreateInfo ms = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
   VkPipelineColorBlendAttachmentState ba = {.colorWriteMask = 15};
   VkPipelineColorBlendStateCreateInfo blend = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &ba};
   VkGraphicsPipelineCreateInfo graphics = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering, .stageCount = 2, .pStages = shader_stages, .layout = pipeline_layout,
      .pVertexInputState = &vi, .pInputAssemblyState = &assembly, .pViewportState = &viewport,
      .pRasterizationState = &raster, .pMultisampleState = &ms, .pColorBlendState = &blend};
   f.runtime.device->vk.enabled_features.dynamicRendering = true;
   assembly.topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
   assert(loonggpu_CreateGraphicsPipelines(f.dev, VK_NULL_HANDLE, 1, &graphics, NULL, &pipeline) ==
          VK_ERROR_FEATURE_NOT_PRESENT);
   assert(pipeline == VK_NULL_HANDLE);
   assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   assert(loonggpu_CreateGraphicsPipelines(f.dev, VK_NULL_HANDLE, 1, &graphics, NULL, &pipeline) == VK_SUCCESS);
   loonggpu_DestroyPipeline(f.dev, pipeline, NULL);
   graphics_batch_oom(&f, &graphics);
   pipeline_host_oom(&f, NULL, &graphics);
   if (rgb_shader)
      vertex_rgb_cache(f.dev, graphics, rgb_shader);
   if (retry_shader)
      graphics_retry_cache(f.dev, graphics, shader_stages, retry_shader);
   for (unsigned i = 0; i < 2; i++) loonggpu_DestroyShaderModule(f.dev, stages[i], NULL);
   loonggpu_DestroyPipelineLayout(f.dev, pipeline_layout, NULL);
   loonggpu_DestroyDescriptorSetLayout(f.dev, set_layout, NULL);
   draw_finish(&f, before);
   puts("PASS descriptor compilation: actual sparse SSBO/texture-array SPIR-V compiles identically to dense controls, linked VS/FS and actual compute/graphics pipeline entrypoints consume retained slot layouts");
}

/* Layout support is independent of whether all descriptors can be used by
 * one pipeline's per-type/per-stage limits. Exercise the advertised 1024
 * layout bound here without constructing such an oversized pipeline. */
static void high_slot_compilation(void)
{
   glsl_type_singleton_init_or_ref();
   struct loonggpu_descriptor_binding sparse_bindings[] = {
      {.binding = 1, .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .count = 2, .slot = 30},
      {.binding = 900, .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .count = 2, .slot = 1022},
   };
   struct loonggpu_descriptor_binding dense_bindings[2];
   memcpy(dense_bindings, sparse_bindings, sizeof(dense_bindings));
   dense_bindings[0].binding = 0; dense_bindings[1].binding = 2;
   struct loonggpu_shader_layout sparse = {.set_count = 1, .binding_count = {2}, .bindings = {sparse_bindings}};
   struct loonggpu_shader_layout dense = {.set_count = 1, .binding_count = {2}, .bindings = {dense_bindings}};
   uint32_t *control = dense_spirv(descriptor_comp, sizeof(descriptor_comp), 2);
   struct loonggpu_shader_binary a = {0}, b = {0};
   assert(loonggpu_shader_compile(MESA_SHADER_COMPUTE, descriptor_comp, ARRAY_SIZE(descriptor_comp), "main", NULL, false, false, &sparse, &a).status == LCO_SUCCESS);
   assert(loonggpu_shader_compile(MESA_SHADER_COMPUTE, control, ARRAY_SIZE(descriptor_comp), "main", NULL, false, false, &dense, &b).status == LCO_SUCCESS);
   assert(a.code_size && a.code_size == b.code_size && !memcmp(a.code, b.code, a.code_size));
   free(a.code); free(b.code); free(control);
   sparse_bindings[0].count = dense_bindings[0].count = 1;
   sparse_bindings[0].type = dense_bindings[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
   sparse_bindings[1].type = dense_bindings[1].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
   dense_bindings[1].binding = 1;
   control = dense_spirv(descriptor_frag, sizeof(descriptor_frag), 1);
   struct loonggpu_shader_binary va = {0}, vb = {0};
   VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
   const struct loonggpu_graphics_stage vertex = {
      .spirv = descriptor_vert, .word_count = ARRAY_SIZE(descriptor_vert), .entrypoint = "main",
   };
   const struct loonggpu_graphics_stage fragment = {
      .spirv = descriptor_frag, .word_count = ARRAY_SIZE(descriptor_frag), .entrypoint = "main",
   };
   const struct loonggpu_graphics_stage control_fragment = {
      .spirv = control, .word_count = ARRAY_SIZE(descriptor_frag), .entrypoint = "main",
   };
   assert(loonggpu_shader_link_compile(&vertex, &fragment, NULL, &format, 1, NULL, false, true, false, false,
                                      LOONGGPU_DEPTH_QUERY_NONE, MESA_PRIM_TRIANGLES, false, false,
      &sparse, NULL, 0, 0, &va, &a, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL).status == LCO_SUCCESS);
   assert(loonggpu_shader_link_compile(&vertex, &control_fragment, NULL, &format, 1, NULL, false, true, false, false,
                                      LOONGGPU_DEPTH_QUERY_NONE, MESA_PRIM_TRIANGLES, false, false,
      &dense, NULL, 0, 0, &vb, &b, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL).status == LCO_SUCCESS);
   assert(a.code_size && a.code_size == b.code_size && !memcmp(a.code, b.code, a.code_size));
   assert(va.code_size && va.code_size == vb.code_size && !memcmp(va.code, vb.code, va.code_size));
   free(a.code); free(b.code); free(va.code); free(vb.code); free(control);
   glsl_type_singleton_decref();
   puts("PASS high-slot compiler interface: actual SPIR-V compute and linked VS/FS compile slot 1023; sparse/dense binding controls produce identical binaries (host only)");
}

static void large_descriptor_tables(void)
{
   unsigned before = fd_count(); struct descriptor_fixture f; descriptors_init(&f);
   const unsigned n = LOONGGPU_DESCRIPTOR_SLOTS;
   VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 31, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 33, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
      {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, n - 64, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
   };
   VkDescriptorSetLayout layouts[2];
   layouts[0] = array_layout(f.draw.dev, ARRAY_SIZE(bindings), bindings);
   bindings[0].descriptorCount = 63; bindings[2].descriptorCount = 1;
   layouts[1] = array_layout(f.draw.dev, ARRAY_SIZE(bindings), bindings);
   VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * n};
   VkDescriptorPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 2, .poolSizeCount = 1, .pPoolSizes = &size};
   VkDescriptorPool pool; VkDescriptorSet handles[2];
   assert(loonggpu_CreateDescriptorPool(f.draw.dev, &pi, NULL, &pool) == VK_SUCCESS);
   VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool, .descriptorSetCount = 2, .pSetLayouts = layouts};
   assert(loonggpu_AllocateDescriptorSets(f.draw.dev, &ai, handles) == VK_SUCCESS);
   VkDescriptorBufferInfo info[LOONGGPU_DESCRIPTOR_SLOTS];
   for (unsigned i = 0; i < n; i++)
      info[i] = (VkDescriptorBufferInfo){f.buffers[i % 3], (i % 32) * 256, 128};
   VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = handles[0], .dstBinding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = n, .pBufferInfo = info};
   loonggpu_UpdateDescriptorSets(f.draw.dev, 1, &w, 0, NULL);
   VkCopyDescriptorSet copy = {.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = handles[0], .srcBinding = 0, .dstSet = handles[1], .dstBinding = 0,
      .descriptorCount = n};
   loonggpu_UpdateDescriptorSets(f.draw.dev, 0, NULL, 1, &copy);
   uint8_t *snapshot = malloc(2 * LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES); assert(snapshot);
   struct loonggpu_descriptor_state state = {.count = 2};
   for (unsigned s = 0; s < 2; s++) {
      struct loonggpu_descriptor_set *set = loonggpu_descriptor_set_from_handle(handles[s]);
      state.sets[s] = set; state.pools[s] = set->pool;
      state.slots[s] = set->table_slot; state.serials[s] = set->serial;
      state.generations[s] = set->pool->generation;
      unsigned idx = 0;
      for (unsigned b = 0; b < set->write_count; b++)
         for (unsigned e = 0; e < set->writes[b].count; e++, idx++) {
            assert(set->writes[b].element_buffers[e].token == loonggpu_buffer_from_handle(info[idx].buffer)->va_token);
            assert(set->writes[b].element_offsets[e] == info[idx].offset);
            assert(set->writes[b].element_ranges[e] == info[idx].range);
         }
      assert(idx == n);
   }
   assert(loonggpu_descriptor_state_pack(&state, snapshot, 2 * LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES, NULL));
   for (unsigned s = 0; s < 2; s++)
      for (unsigned i = 0; i < n; i++) {
         struct LG200_BUFFER_DESCRIPTOR decoded;
         const uint8_t *bytes = snapshot + s * LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES + i * 64;
         assert(LG200_BUFFER_DESCRIPTOR_unpack((const uint32_t *)bytes, &decoded));
         assert(decoded.base_address == loonggpu_buffer_from_handle(info[i].buffer)->gpu_va + info[i].offset);
         assert(decoded.byte_size == info[i].range);
         for (unsigned j = 16; j < 64; j++) assert(!bytes[j]);
      }
   /* Invalid complete span must change no bytes in either table. */
   w.descriptorCount = n + 1;
   loonggpu_UpdateDescriptorSets(f.draw.dev, 1, &w, 0, NULL);
   copy.descriptorCount = n + 1;
   loonggpu_UpdateDescriptorSets(f.draw.dev, 0, NULL, 1, &copy);
   struct loonggpu_descriptor_pool *p = loonggpu_descriptor_pool_from_handle(pool);
   assert(!memcmp(snapshot, p->table_map, 2 * LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES));
   /* A nonoverlapping same-set copy can stream without a temporary table. */
   copy.srcSet = handles[1]; copy.srcBinding = 3; copy.srcArrayElement = n - 65;
   copy.descriptorCount = 1;
   loonggpu_UpdateDescriptorSets(f.draw.dev, 0, NULL, 1, &copy);
   assert(state.sets[1]->writes[0].element_buffers[0].token == loonggpu_buffer_from_handle(info[n - 1].buffer)->va_token);
   assert(state.sets[1]->writes[0].element_offsets[0] == info[n - 1].offset);
   free(snapshot);
   for (unsigned i = 0; i < 2; i++) loonggpu_DestroyDescriptorSetLayout(f.draw.dev, layouts[i], NULL);
   loonggpu_DestroyDescriptorPool(f.draw.dev, pool, NULL);
   descriptors_finish(&f, before);
   puts("PASS descriptor capacity: 1024 elements, zero-binding rollover, differently segmented copy, exact two-table bytes/metadata, overflow no-mutation and same-set nonoverlapping copy");
}

static void large_immutable_tables(void)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   VkSampler sampler;
   VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .minFilter = VK_FILTER_LINEAR, .magFilter = VK_FILTER_NEAREST, .maxLod = 4};
   assert(loonggpu_CreateSampler(f.dev, &si, NULL, &sampler) == VK_SUCCESS);
   uint32_t words[4]; assert(loonggpu_sampler_pack_descriptor(loonggpu_sampler_from_handle(sampler), words));
   VkSampler immutable[LOONGGPU_DESCRIPTOR_SLOTS];
   for (unsigned i = 0; i < ARRAY_SIZE(immutable); i++) immutable[i] = sampler;
   VkDescriptorSetLayoutBinding b = {0, VK_DESCRIPTOR_TYPE_SAMPLER,
      LOONGGPU_DESCRIPTOR_SLOTS, VK_SHADER_STAGE_FRAGMENT_BIT, immutable};
   VkDescriptorSetLayout layouts[2] = {array_layout(f.dev, 1, &b)};
   b.pImmutableSamplers = NULL; layouts[1] = array_layout(f.dev, 1, &b);
   VkDescriptorPoolSize size = {VK_DESCRIPTOR_TYPE_SAMPLER, 2 * LOONGGPU_DESCRIPTOR_SLOTS};
   VkDescriptorPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 2, .poolSizeCount = 1, .pPoolSizes = &size};
   VkDescriptorPool pool; VkDescriptorSet sets[2];
   assert(loonggpu_CreateDescriptorPool(f.dev, &pi, NULL, &pool) == VK_SUCCESS);
   VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool, .descriptorSetCount = 2, .pSetLayouts = layouts};
   assert(loonggpu_AllocateDescriptorSets(f.dev, &ai, sets) == VK_SUCCESS);
   loonggpu_DestroySampler(f.dev, sampler, NULL);
   for (unsigned i = 0; i < 2; i++) loonggpu_DestroyDescriptorSetLayout(f.dev, layouts[i], NULL);
   VkCopyDescriptorSet c = {.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = sets[0], .dstSet = sets[1], .descriptorCount = LOONGGPU_DESCRIPTOR_SLOTS};
   loonggpu_UpdateDescriptorSets(f.dev, 0, NULL, 1, &c);
   for (unsigned s = 0; s < 2; s++) {
      struct loonggpu_descriptor_set *set = loonggpu_descriptor_set_from_handle(sets[s]);
      for (unsigned i = 0; i < LOONGGPU_DESCRIPTOR_SLOTS; i++) {
         assert(!!BITSET_TEST(set->layout->immutable_mask, i) == (s == 0));
         assert(set->image_writes[i].sampler_state == LOONGGPU_SAMPLER_PACKED);
         assert(!memcmp(set->image_writes[i].sampler.words, words, sizeof(words)));
         assert(!memcmp(loonggpu_descriptor_slot(set, i) + LOONG_DESCRIPTOR_SAMPLER_OFFSET, words, sizeof(words)));
      }
   }
   loonggpu_DestroyDescriptorPool(f.dev, pool, NULL); draw_finish(&f, before);
   puts("PASS immutable capacity: 1024 bits/records, destroyed sampler/layout handles, full immutable-to-mutable copy and packed sampler bytes");
}

static void mixed_capacity_resources(void)
{
   unsigned before = fd_count(); struct descriptor_fixture f; descriptors_init(&f);
   VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
      {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 16, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
   };
   const VkDescriptorBindingFlags binding_flags[] = {0, VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT};
   const VkDescriptorSetLayoutBindingFlagsCreateInfo flags = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = 2, .pBindingFlags = binding_flags,
   };
   const VkDescriptorSetLayoutCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &flags, .bindingCount = 2, .pBindings = bindings};
   VkDescriptorSetLayout layout;
   assert(loonggpu_CreateDescriptorSetLayout(f.draw.dev, &ci, NULL, &layout) == VK_SUCCESS);
   VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 16}};
   VkDescriptorPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = sizes};
   VkDescriptorPool pool; VkDescriptorSet handle;
   assert(loonggpu_CreateDescriptorPool(f.draw.dev, &pi, NULL, &pool) == VK_SUCCESS);
   VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &layout};
   assert(loonggpu_AllocateDescriptorSets(f.draw.dev, &ai, &handle) == VK_SUCCESS);
   VkDescriptorBufferInfo buffers[16]; VkDescriptorImageInfo images[16];
   for (unsigned i = 0; i < 16; i++) {
      buffers[i] = (VkDescriptorBufferInfo){f.buffers[i % 3], i * 256, 128};
      images[i] = (VkDescriptorImageInfo){VK_NULL_HANDLE, loonggpu_image_view_to_handle(&f.draw.color), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
   }
   VkWriteDescriptorSet writes[] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = handle, .dstBinding = 0,
       .descriptorCount = 16, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = buffers},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = handle, .dstBinding = 1,
       .descriptorCount = 16, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = images},
   };
   loonggpu_UpdateDescriptorSets(f.draw.dev, 2, writes, 0, NULL);
   struct loonggpu_descriptor_set *set = loonggpu_descriptor_set_from_handle(handle);
   struct loonggpu_descriptor_state state = {.count = 1};
   state.sets[0] = set; state.pools[0] = set->pool; state.serials[0] = set->serial;
   state.slots[0] = set->table_slot; state.generations[0] = set->pool->generation;
   uint8_t snapshot[LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES];
   assert(loonggpu_descriptor_state_pack(&state, snapshot, sizeof(snapshot), NULL));
   uint32_t image[8]; assert(loonggpu_image_pack_descriptor(&f.draw.color, image));
   for (unsigned i = 0; i < 16; i++) {
      struct LG200_BUFFER_DESCRIPTOR value;
      assert(LG200_BUFFER_DESCRIPTOR_unpack((uint32_t *)(snapshot + i * 64), &value));
      assert(value.base_address == loonggpu_buffer_from_handle(buffers[i].buffer)->gpu_va + buffers[i].offset);
      assert(value.byte_size == 128);
      assert(!memcmp(snapshot + (16 + i) * 64, image, sizeof(image)));
   }
   struct loonggpu_submit_views views = {.alloc = &f.draw.runtime.device->vk.alloc};
   assert(loonggpu_submit_add_descriptor_resources(f.draw.runtime.core.ws, &state, &views));
   assert(views.count == 33);
   for (unsigned i = 0; i < 16; i++) {
      assert(views.data[1 + i].va == loonggpu_buffer_from_handle(buffers[i].buffer)->va);
      assert(views.data[17 + i].va == f.draw.color.image->va);
      assert(views.data[1 + i].access == LOONGGPU_RESOURCE_ACCESS_READ);
      assert(views.data[17 + i].access == LOONGGPU_RESOURCE_ACCESS_READ);
   }
   loonggpu_submit_views_finish(&views);
   /* Overwrite and copy two partially bound slots. Losing either the view,
    * the image or its memory must retire both slots and preserve the others. */
   const uint8_t empty_slot[LOONG_DESCRIPTOR_SLOT_SIZE] = {0};
   for (unsigned lifetime = 0; lifetime < 3; lifetime++) {
      VkDeviceMemory memory;
      assert(allocate(&f.draw.runtime, 16384, 1, 0, 0, -1, NULL, &memory) == VK_SUCCESS);
      VkImage resource;
      const VkImageCreateInfo image_info = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
         .extent = {4, 1, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_LINEAR, .usage = VK_IMAGE_USAGE_SAMPLED_BIT};
      assert(loonggpu_CreateImage(f.draw.dev, &image_info, NULL, &resource) == VK_SUCCESS);
      const VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = resource, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = image_info.format,
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      VkImageView view;
      assert(loonggpu_CreateImageView(f.draw.dev, &vi, NULL, &view) == VK_SUCCESS);
      images[0].imageView = view;
      writes[1].descriptorCount = 1;
      loonggpu_UpdateDescriptorSets(f.draw.dev, 1, &writes[1], 0, NULL);
      VkCopyDescriptorSet copy = {.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = handle, .dstSet = handle, .srcBinding = 1, .dstBinding = 1,
         .dstArrayElement = 1, .descriptorCount = 1};
      loonggpu_UpdateDescriptorSets(f.draw.dev, 0, NULL, 1, &copy);
      assert(loonggpu_BindImageMemory(f.draw.dev, resource, memory, 0) == VK_SUCCESS);
      assert(loonggpu_descriptor_state_pack(&state, snapshot, sizeof(snapshot), NULL));
      uint32_t bound[8];
      assert(loonggpu_image_pack_descriptor(loonggpu_image_view_from_handle(view), bound));
      for (unsigned i = 16; i < 18; i++)
         assert(!memcmp(snapshot + i * 64, bound, sizeof(bound)));

      if (lifetime == 0) loonggpu_DestroyImageView(f.draw.dev, view, NULL);
      if (lifetime == 1) loonggpu_DestroyImage(f.draw.dev, resource, NULL);
      if (lifetime == 2) loonggpu_FreeMemory(f.draw.dev, memory, NULL);
      assert(loonggpu_descriptor_state_pack(&state, snapshot, sizeof(snapshot), NULL));
      for (unsigned i = 16; i < 18; i++)
         assert(!memcmp(snapshot + i * 64, empty_slot, sizeof(empty_slot)));
      for (unsigned i = 18; i < 32; i++)
         assert(!memcmp(snapshot + i * 64, image, sizeof(image)));
      views = (struct loonggpu_submit_views){.alloc = &f.draw.runtime.device->vk.alloc};
      assert(loonggpu_submit_add_descriptor_resources(f.draw.runtime.core.ws, &state, &views));
      assert(views.count == 31);
      loonggpu_submit_views_finish(&views);
      if (lifetime != 0) loonggpu_DestroyImageView(f.draw.dev, view, NULL);
      if (lifetime != 1) loonggpu_DestroyImage(f.draw.dev, resource, NULL);
      if (lifetime != 2) loonggpu_FreeMemory(f.draw.dev, memory, NULL);
   }
   loonggpu_DestroyDescriptorSetLayout(f.draw.dev, layout, NULL);
   loonggpu_DestroyDescriptorPool(f.draw.dev, pool, NULL);
   descriptors_finish(&f, before);
   puts("PASS legal mixed layout: create/allocate/update/private snapshot and complete UBO/image resource capture for 16+16 slots");
}

static void mixed_capacity_support(void)
{
   VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
      {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 16, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
   };
   VkDescriptorSetLayoutCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 2, .pBindings = bindings,
   };
   VkDescriptorSetLayoutSupport support = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
   };
   loonggpu_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &ci, &support);
   printf("mixed 16 UBO + 16 sampled image supported=%u\n", support.supported);
   assert(support.supported);
   ci.bindingCount = 1;
   bindings[0].descriptorCount = LOONGGPU_DESCRIPTOR_SLOTS;
   loonggpu_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &ci, &support);
   assert(support.supported);
   bindings[0].descriptorCount++;
   loonggpu_GetDescriptorSetLayoutSupport(VK_NULL_HANDLE, &ci, &support);
   assert(!support.supported);
}

#ifndef LOONGGPU_TEST_DISPATCH_ORDER

/*
 * A template describes where in the caller's payload each descriptor lives.
 * Updating through it must produce exactly the state the equivalent
 * vkUpdateDescriptorSets writes produce: same elements, buffers, offsets and
 * ranges, with the packed table bytes implied by them.
 */
static void template_update(void)
{
   unsigned before = fd_count(); struct descriptor_fixture f; descriptors_init(&f);
   VkDevice dev = f.draw.dev;
   struct loonggpu_device *device = loonggpu_device_from_handle(dev);
   VkDescriptorBufferInfo infos[3] = {
      {.buffer = f.buffers[0], .offset = 0, .range = 256},
      {.buffer = f.buffers[1], .offset = 0, .range = 512},
      {.buffer = f.buffers[2], .offset = 64, .range = 128},
   };
   VkWriteDescriptorSet plain[2] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = f.sets[0],
       .dstBinding = 0, .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
       .pBufferInfo = &infos[0]},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = f.sets[0],
       .dstBinding = 3, .descriptorCount = 2,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
       .pBufferInfo = &infos[1]},
   };
   loonggpu_UpdateDescriptorSets(dev, 2, plain, 0, NULL);

   VkDescriptorUpdateTemplateEntry entries[2] = {
      {.dstBinding = 0, .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
       .offset = 0, .stride = 0},
      {.dstBinding = 3, .dstArrayElement = 0, .descriptorCount = 2,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
       .offset = sizeof(VkDescriptorBufferInfo),
       .stride = sizeof(VkDescriptorBufferInfo)},
   };
   VkDescriptorUpdateTemplateCreateInfo tci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
      .descriptorUpdateEntryCount = 2, .pDescriptorUpdateEntries = entries,
      .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
      .descriptorSetLayout = f.layout,
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS};
   VkDescriptorUpdateTemplate templ = VK_NULL_HANDLE;
   assert(device->vk.dispatch_table.CreateDescriptorUpdateTemplate(dev, &tci, NULL,
                                                                  &templ) == VK_SUCCESS);
   struct {
      VkDescriptorBufferInfo ubo;
      VkDescriptorBufferInfo ssbo[2];
   } data = {.ubo = infos[0], .ssbo = {infos[1], infos[2]}};
   loonggpu_UpdateDescriptorSetWithTemplate(dev, f.sets[1], templ, &data);

   struct loonggpu_descriptor_set *a = loonggpu_descriptor_set_from_handle(f.sets[0]);
   struct loonggpu_descriptor_set *b = loonggpu_descriptor_set_from_handle(f.sets[1]);
   assert(a->write_count == b->write_count);
   for (unsigned w = 0; w < a->write_count; w++) {
      const struct loonggpu_descriptor_write *x = &a->writes[w];
      const struct loonggpu_descriptor_write *y = &b->writes[w];
      assert(x->binding == y->binding && x->type == y->type && x->count == y->count &&
             x->dynamic == y->dynamic);
      for (unsigned e = 0; e < x->count; e++) {
         assert(!memcmp(&x->element_buffers[e], &y->element_buffers[e], sizeof(x->element_buffers[e])));
         assert(x->element_offsets[e] == y->element_offsets[e]);
         assert(x->element_ranges[e] == y->element_ranges[e]);
         assert(!memcmp(&x->elements[e], &y->elements[e], sizeof(x->elements[e])));
      }
   }
   assert(!b->pack_failed);
   device->vk.dispatch_table.DestroyDescriptorUpdateTemplate(dev, templ, NULL);
   descriptors_finish(&f, before);
   puts("PASS descriptor update template: payload addressing matches the plain write path element for element");
}
static void vertex_attribute_bounds(void)
{
   const uint64_t root_va = UINT64_C(0x20000);
   struct loonggpu_buffer buffer = { .size = 71, .gpu_va = 0x30000 };
   struct loonggpu_pipeline pipeline = {
      .attribute_count = 4,
      .attributes = {
         { .location = 0, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT },
         { .location = 1, .binding = 1, .format = VK_FORMAT_R32G32B32A32_SFLOAT },
         { .location = 30, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT, .offset = 32 },
         { .location = 31, .binding = 1, .format = VK_FORMAT_R32_SFLOAT, .offset = 12 },
      },
      .vertex_bindings = {
         { .stride = 16, .input_rate = VK_VERTEX_INPUT_RATE_INSTANCE },
         { .stride = 0, .input_rate = VK_VERTEX_INPUT_RATE_VERTEX },
      },
   };
   struct loonggpu_recorded_draw draw = {
      .vertex_buffers = {
         { .buffer = &buffer, .offset = 4, .size = VK_WHOLE_SIZE },
         { .buffer = &buffer, .offset = 20, .size = VK_WHOLE_SIZE },
      },
   };
   uint32_t root[DIV_ROUND_UP(LOONGGPU_GFX_STAGE_ROOT_SIZE, sizeof(uint32_t))] = {0};
   assert(loonggpu_gfx_root_pack_attributes(&draw, &pipeline, (uint8_t *)root,
                                            root_va, 2));

   const uint32_t *counts = root + LOONGGPU_ATTRIBUTE_COUNT_OFFSET / sizeof(uint32_t);
   assert(counts[0] == 2 && counts[30] == 0);
   assert(counts[1] == 1 && counts[31] == 1);
   const uint32_t *table = root + LOONGGPU_ATTRIBUTE_TABLE_OFFSET / sizeof(uint32_t);
   const unsigned stride = LOONGGPU_ATTRIBUTE_SLOT_BYTES / sizeof(uint32_t);
   struct LG200_BUFFER_DESCRIPTOR decoded;
   assert(LG200_BUFFER_DESCRIPTOR_unpack(table, &decoded));
   assert(decoded.base_address == buffer.gpu_va + 36 && decoded.byte_size == 35);
   assert(LG200_BUFFER_DESCRIPTOR_unpack(table + 30 * stride, &decoded));
   assert(decoded.base_address == root_va + LOONGGPU_VERTEX_ZERO_OFFSET);
   assert(LG200_BUFFER_DESCRIPTOR_unpack(table + 31 * stride, &decoded));
   assert(decoded.base_address == buffer.gpu_va + 32 && decoded.stride == 4);

   const VkFormat rgb[] = {VK_FORMAT_R8G8B8_UINT, VK_FORMAT_R8G8B8_SINT,
                           VK_FORMAT_R16G16B16_UINT, VK_FORMAT_R16G16B16_SINT};
   pipeline.attribute_count = 1;
   draw.vertex_buffers[0].offset = 0;
   pipeline.vertex_bindings[0].input_rate = VK_VERTEX_INPUT_RATE_VERTEX;
   for (unsigned i = 0; i < ARRAY_SIZE(rgb); ++i) {
      const unsigned bytes = i < 2 ? 1 : 2;
      pipeline.attributes[0].format = rgb[i];
      pipeline.vertex_bindings[0].stride = 3 * bytes;
      buffer.size = 9 * bytes;
      assert(loonggpu_gfx_root_pack_attributes(&draw, &pipeline, (uint8_t *)root, root_va, 0));
      assert(LG200_BUFFER_DESCRIPTOR_unpack(table, &decoded));
      assert(counts[0] == 3 && decoded.byte_size == buffer.size &&
             decoded.stride == 3 * bytes && decoded.base_address == buffer.gpu_va);
      assert(decoded.data_format == (bytes == 1 ? LG200_BUFFER_DATA_FORMAT_R8 :
                                                   LG200_BUFFER_DATA_FORMAT_R16));
      assert(decoded.number_format == (i % 2 ? LG200_BUFFER_NUMBER_FORMAT_SINT :
                                                LG200_BUFFER_NUMBER_FORMAT_UINT));
   }

   pipeline.dynamic_vertex_stride = true;
   pipeline.attributes[0].format = VK_FORMAT_R32_UINT;
   draw.vertex_buffers[0] = (struct loonggpu_vertex_binding){
      .buffer = &buffer, .offset = 4, .size = 12, .stride = 8,
   };
   assert(loonggpu_gfx_root_pack_attributes(&draw, &pipeline, (uint8_t *)root, root_va, 0));
   assert(LG200_BUFFER_DESCRIPTOR_unpack(table, &decoded));
   assert(counts[0] == 2 && decoded.stride == 8 && decoded.byte_size == 12);
   draw.vertex_buffers[0].size--;
   assert(loonggpu_gfx_root_pack_attributes(&draw, &pipeline, (uint8_t *)root, root_va, 0));
   assert(counts[0] == 1);
   draw.vertex_buffers[0].stride = 0;
   assert(loonggpu_gfx_root_pack_attributes(&draw, &pipeline, (uint8_t *)root, root_va, 0));
   assert(LG200_BUFFER_DESCRIPTOR_unpack(table, &decoded));
   assert(counts[0] == 1 && decoded.stride == 0 && decoded.base_address == buffer.gpu_va + 4);
}

/* Give the ready-NIR compiler and the driver the same stage input. The driver
 * must publish the launch and the constant section belonging to these bytes. */
static void
prepared_stage_products(void)
{
   const mesa_shader_stage stages[] = {MESA_SHADER_COMPUTE, MESA_SHADER_FRAGMENT};
   glsl_type_singleton_init_or_ref();
   for (unsigned stage = 0; stage < ARRAY_SIZE(stages); ++stage) {
      nir_builder b = nir_builder_init_simple_shader(stages[stage], lco_get_nir_options(stages[stage]),
                                                     "driver stage product");
      struct lco_compile_options options = {
         .validate_ir = true, .target = LCO_LG200_TARGET_INIT,
         .frontend.vulkan_descriptor_handles_are_indirect = true,
      };
      if (stages[stage] == MESA_SHADER_COMPUTE) {
         b.shader->info.workgroup_size[0] = 4;
         b.shader->info.workgroup_size[1] = 2;
         b.shader->info.workgroup_size[2] = 1;
         nir_def *lane = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
         nir_def *offset = nir_imul_imm(&b, lane, sizeof(uint32_t));
         nir_store_shared(&b, lane, offset, .align_mul = 4);
         b.shader->info.shared_size = 4 * sizeof(uint32_t);
      } else {
         const float values[] = {0.5f, 1.0f, 2.0f, 3.0f};
         b.shader->constant_data = ralloc_memdup(b.shader, values, sizeof(values));
         b.shader->constant_data_size = sizeof(values);
         nir_def *x = nir_f2u32(&b, nir_channel(&b, nir_load_frag_coord(&b), 0));
         nir_def *offset = nir_imul_imm(&b, nir_iand_imm(&b, x, ARRAY_SIZE(values) - 1), sizeof(values[0]));
         nir_def *value = nir_load_constant(&b, 1, 32, offset,
                                            .align_mul = 4, .range = sizeof(values));
         nir_store_output(&b, nir_replicate(&b, value, 4), nir_imm_int(&b, 0), .write_mask = 15,
                          .src_type = nir_type_float32, .io_semantics.location = FRAG_RESULT_COLOR);
      }
      assert(lco_preprocess_vulkan_nir(b.shader, false));
      nir_shader *copy = nir_shader_clone(NULL, b.shader);
      struct lco_binary direct = {0};
      struct loonggpu_shader_binary driver = {0};
      assert(lco_compile_shader_nir(copy, &options, &direct) == LCO_SUCCESS);
      assert(loonggpu_compile_nir(b.shader, &options, &driver).status == LCO_SUCCESS);
      assert(driver.code_size == direct.code_size && driver.code_size &&
             !memcmp(driver.code, direct.code, direct.code_size));
      assert(driver.num_sgprs == direct.info.num_sgprs && driver.num_vgprs == direct.info.num_vgprs &&
             driver.shared_size == direct.info.shared_size && driver.info.scratch_size == direct.info.scratch_size &&
             lco_target_is_lg200(driver.info.target));
      if (stages[stage] == MESA_SHADER_COMPUTE) {
         for (unsigned dim = 0; dim < 3; ++dim)
            assert(driver.local_size[dim] == copy->info.workgroup_size[dim]);
      } else {
         assert(driver.constant_size == copy->constant_data_size && driver.constant_size &&
                !memcmp((uint8_t *)driver.code + driver.code_size, copy->constant_data, driver.constant_size));
      }
      free(driver.code);
      lco_binary_finish(&direct);
      ralloc_free(copy);
      ralloc_free(b.shader);
   }
   glsl_type_singleton_decref();
}

int main(int argc, char **argv)
{
   if (argc == 3 && !strcmp(argv[1], "--rgb-cache")) {
      alarm(35);
      descriptor_compilation(NULL, argv[2]);
      return 0;
   }
   if (argc == 2) {
      alarm(90);
      descriptor_compilation(argv[1], NULL);
      return 0;
   }
   assert(argc == 1);
   alarm(35); setbuf(stdout, NULL);
   prepared_stage_products();
   vertex_attribute_bounds();
   mixed_capacity_support(); high_slot_compilation(); large_descriptor_tables(); large_immutable_tables(); mixed_capacity_resources();
   graphics_bindings(false); graphics_bindings(true); stale_and_bounds(); private_image_and_reuse();
   layout_compatibility(); layout_lifetime_oom(); immutable_conversion_arrays(); immutable_samplers(); template_update();
   inline_uniform_template();
   array_updates(false); array_updates(true);
   sampler_arrays(false); sampler_arrays(true); pool_quotas_oom(); descriptor_compilation(NULL, NULL);
   const unsigned bases[] = {2, 26, 27, 58, 59, 1018};
   for (unsigned i = 0; i < ARRAY_SIZE(bases); i++) descriptor_nir(bases[i]);
   return 0;
}

#endif
