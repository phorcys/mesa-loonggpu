/* SPDX-License-Identifier: MIT */
/* Actual command recorders, draw state encoder and managed roots; no shader execution. */
#include <stdint.h>
#include <stddef.h>
struct loonggpu_vk_bo;
static void push_observe(struct loonggpu_vk_bo *, const uint32_t *, size_t);
#define LOONGGPU_TEST_ROOT_OBSERVER push_observe
#include "test_loonggpu_indirect_execution.c"

static uint8_t observed_push[8][2][128];
static void push_observe(struct loonggpu_vk_bo *root, const uint32_t *ib, size_t size)
{
   assert(built_count < ARRAY_SIZE(observed_push));
   uint32_t state[LOONG_DRAW_STATE_DWORDS] = {0}; size_t consumed;
   assert(loong_cmd_replay_state(ib, size, state, &consumed));
   const enum loong_shader_slot slots[] = {LOONG_SHADER_SLOT_DS, LOONG_SHADER_SLOT_PS};
   for (unsigned i = 0; i < 2; i++) {
      struct LG200_SHADER_INFO info;
      unsigned offset = LOONG_DRAW_STATE_VS_SHADER_INFO_OFFSET + slots[i] * LOONG_DRAW_STATE_SHADER_INFO_STRIDE;
      assert(LG200_SHADER_INFO_unpack(state + offset / 4, &info));
      uint64_t expected = root->gpu_va + (i ? LOONGGPU_GFX_FRAGMENT_ROOT_OFFSET : 0);
      assert(info.constant == expected && info.const_buffer == expected && info.rw_buffer == expected);
      assert(expected - root->gpu_va <= root->size - LOONGGPU_GFX_STAGE_ROOT_SIZE);
      uint8_t *bytes = (uint8_t *)root->map + info.constant - root->gpu_va;
      memcpy(observed_push[built_count][i], bytes + LCO_ABI_PUSH_CONSTANT_OFFSET, 128);
      uint32_t params[LCO_ABI_DRAW_PARAMS_SIZE / 4];
      loonggpu_get_draw_params(NULL, &built_draws[built_count], params);
      assert(!memcmp(bytes + LCO_ABI_DRAW_PARAMS_OFFSET, params, sizeof(params)));
   }
}
static VkPipelineLayout push_layout(struct draw_fixture *f, VkShaderStageFlags stages, unsigned offset, unsigned size)
{
   VkPushConstantRange range = {stages,offset,size};
   VkPipelineLayoutCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &range};
   VkPipelineLayout layout;
   assert(loonggpu_CreatePipelineLayout(f->dev, &ci, NULL, &layout) == VK_SUCCESS);
   return layout;
}
static void check_push(unsigned draw, unsigned stage, const uint32_t expected[4])
{
   assert(!memcmp(observed_push[draw][stage], expected, 16));
   for (unsigned i = 16; i < 128; i++) assert(!observed_push[draw][stage][i]);
}
static void graphics_push(bool secondary)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   VkPipelineLayout layouts[] = {
      push_layout(&f,VK_SHADER_STAGE_VERTEX_BIT,0,128),
      push_layout(&f,VK_SHADER_STAGE_FRAGMENT_BIT,0,128),
      push_layout(&f,VK_SHADER_STAGE_COMPUTE_BIT,0,128),
      push_layout(&f,VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,0,128),
   };
   VkCommandBuffer cmd = f.cmd;
   struct loonggpu_cmd_buffer *primary = loonggpu_cmd_buffer_from_handle(f.cmd);
   if (secondary) {
      VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = f.pool, .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY, .commandBufferCount = 1};
      assert(f.runtime.device->vk.dispatch_table.AllocateCommandBuffers(f.dev, &ai, &cmd) == VK_SUCCESS);
      VkCommandBufferInheritanceInfo ii = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
      VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .pInheritanceInfo = &ii};
      assert(loonggpu_BeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
      struct loonggpu_cmd_buffer *s = loonggpu_cmd_buffer_from_handle(cmd);
      s->bound_pipeline[0] = &f.pipeline;
      s->has_viewport = s->has_scissor = true; s->viewport = primary->viewport; s->scissor = primary->scissor;
      begin_scope(&f,cmd,false);
      loonggpu_CmdBindIndexBuffer(cmd,f.index,1024,VK_INDEX_TYPE_UINT16);
   }
   const uint32_t vertex[4] = {11,12,13,14}, fragment[4] = {21,22,23,24};
   const uint32_t compute[4] = {31,32,33,34}, shared[4] = {41,42,43,44}, late[4] = {51,52,53,54};
   loonggpu_CmdPushConstants(cmd,layouts[0],VK_SHADER_STAGE_VERTEX_BIT,0,16,vertex);
   loonggpu_CmdPushConstants(cmd,layouts[1],VK_SHADER_STAGE_FRAGMENT_BIT,0,16,fragment);
   loonggpu_CmdPushConstants(cmd,layouts[2],VK_SHADER_STAGE_COMPUTE_BIT,0,16,compute);
   loonggpu_CmdDraw(cmd,3,1,0,0);
   uint32_t modified[4]; memcpy(modified,vertex,16); modified[1] = 99;
   loonggpu_CmdPushConstants(cmd,layouts[0],VK_SHADER_STAGE_VERTEX_BIT,4,4,&modified[1]);
   loonggpu_CmdDrawIndexed(cmd,3,1,0,-2,5);
   loonggpu_CmdPushConstants(cmd,layouts[3],VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,0,16,shared);
   VkDrawIndirectCommand args = {3,1,0,7}; memcpy(device_bytes[0]+64,&args,sizeof(args));
   loonggpu_CmdDrawIndirect(cmd,f.args,64,1,0);
   loonggpu_CmdPushConstants(cmd,layouts[0],VK_SHADER_STAGE_VERTEX_BIT,0,16,late);
   uint32_t tail = 0x7461696c;
   loonggpu_CmdPushConstants(cmd,layouts[1],VK_SHADER_STAGE_FRAGMENT_BIT,124,4,&tail);
   loonggpu_CmdDraw(cmd,3,1,4,8);
   loonggpu_CmdPushConstants(cmd,layouts[3],VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,0,16,compute);
   loonggpu_CmdEndRendering(cmd);
   assert(loonggpu_EndCommandBuffer(cmd) == VK_SUCCESS);
   if (secondary) {
      loonggpu_CmdPushConstants(f.cmd,layouts[3],VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,0,16,late);
      loonggpu_CmdEndRendering(f.cmd);
      loonggpu_CmdExecuteCommands(f.cmd,1,&cmd);
      assert(loonggpu_EndCommandBuffer(f.cmd) == VK_SUCCESS);
   }
   for (unsigned i = 0; i < 4; i++) loonggpu_DestroyPipelineLayout(f.dev,layouts[i],NULL);
   VkFence fence = draw_submit(&f,VK_NULL_HANDLE);
   assert(loonggpu_WaitForFences(f.dev,1,&fence,true,3000000000) == VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(f.dev) == VK_SUCCESS && built_count == 4);
   check_push(0,0,vertex); check_push(0,1,fragment);
   check_push(1,0,modified); check_push(1,1,fragment);
   check_push(2,0,shared); check_push(2,1,shared);
   check_push(3,0,late);
   uint8_t expected_tail[128] = {0}; memcpy(expected_tail,shared,16); memcpy(expected_tail+124,&tail,4);
   assert(!memcmp(observed_push[3][1],expected_tail,sizeof(expected_tail)));
   loonggpu_DestroyFence(f.dev,fence,NULL);
   draw_finish(&f,before);
   printf("PASS %s push snapshots: VS/FS/CS separation, partial updates, multi-stage update, direct/indexed/indirect, destroyed layout handles, decoded stage roots and hidden draw parameters\n",secondary ? "secondary" : "primary");
}
static void push_ranges(void)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   VkPipelineLayout full = push_layout(&f,VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,0,128);
   VkPipelineLayout partial = push_layout(&f,VK_SHADER_STAGE_VERTEX_BIT,16,16);
   struct loonggpu_cmd_buffer *cmd = loonggpu_cmd_buffer_from_handle(f.cmd);
   uint32_t value = 0x12345678;
   loonggpu_CmdPushConstants(f.cmd,full,VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,124,4,&value);
   assert(cmd->push[0].size == 128 && cmd->push[1].size == 128 && !cmd->push[2].size);
   struct loonggpu_push_constants saved[LOONGGPU_PUSH_STAGE_COUNT]; memcpy(saved,cmd->push,sizeof(saved));
   struct { VkPipelineLayout layout; VkShaderStageFlags stages; uint32_t offset,size; } bad[] = {
      {full,VK_SHADER_STAGE_VERTEX_BIT,0,4},
      {full,VK_SHADER_STAGE_COMPUTE_BIT,0,4},
      {full,0,0,4}, {full,VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,0,0},
      {full,VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,UINT32_MAX-3,8},
      {full,VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,128,4},
      {full,VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,1,4},
      {full,VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,0,3},
      {partial,VK_SHADER_STAGE_VERTEX_BIT,12,8}, {partial,VK_SHADER_STAGE_VERTEX_BIT,28,8},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bad); i++) {
      /* Isolate each invalid command's error propagation without copying
       * payload outside the complete range preflight. */
      cmd->vk.record_result = VK_SUCCESS;
      loonggpu_CmdPushConstants(f.cmd,bad[i].layout,bad[i].stages,bad[i].offset,bad[i].size,&value);
      assert(cmd->vk.record_result != VK_SUCCESS && !memcmp(saved,cmd->push,sizeof(saved)));
   }
   loonggpu_CmdEndRendering(f.cmd);
   assert(loonggpu_EndCommandBuffer(f.cmd) != VK_SUCCESS);
   VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   assert(loonggpu_BeginCommandBuffer(f.cmd,&begin) == VK_SUCCESS);
   for (unsigned i = 0; i < LOONGGPU_PUSH_STAGE_COUNT; i++) {
      assert(!cmd->push[i].size);
      for (unsigned b = 0; b < 128; b++) assert(!cmd->push[i].data[b]);
   }
   assert(!cmd->commands && !cmd->commands_tail);
   loonggpu_DestroyPipelineLayout(f.dev,full,NULL); loonggpu_DestroyPipelineLayout(f.dev,partial,NULL);
   draw_finish(&f,before);
   puts("PASS push range preflight: aligned tail, complete stage coverage, overlapping range stage requirements, overflow, atomic rejection/EndCommandBuffer and reset");
}
int main(void)
{
   alarm(35); setbuf(stdout,NULL);
   graphics_push(false); graphics_push(true); push_ranges();
   return 0;
}
