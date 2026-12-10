/* SPDX-License-Identifier: MIT */
/* Actual graphics builder and queue; only DRM/memory edges are modeled. */
#include <stddef.h>
static void *reject_host_allocation(size_t n, size_t size);
#define LOONGGPU_TEST_BO_CALLOC reject_host_allocation
struct loonggpu_vk_bo;
static void ignore_resources(struct loonggpu_vk_bo *bo);
#define LOONGGPU_TEST_DRAW_OBSERVER ignore_resources
#include <stdint.h>
static void capture_arena_draw(const uint32_t *ib, size_t dwords);
#define LOONGGPU_TEST_IB_OBSERVER capture_arena_draw
#include "test_loonggpu_indirect_execution.c"
static void ignore_resources(struct loonggpu_vk_bo *bo) { (void)bo; }

static unsigned allocation_call, allocation_fail;
static bool host_failure;
static void *reject_host_allocation(size_t n, size_t size)
{
   if (host_failure && ++allocation_call == allocation_fail) return NULL;
   return calloc(n, size);
}
static int reject_allocation(uint64_t size, uint64_t flags, uint32_t *handle)
{
   if (++allocation_call == allocation_fail) return -ENOMEM;
   return model_create(size, flags, handle);
}
static void allocation_case(unsigned fail, bool prior, bool cpu, bool host)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   if (cpu) {
      loonggpu_CmdEndRendering(f.cmd);
      begin_scope(&f, f.cmd, true);
   }
   for (unsigned i = 0; i < (prior ? LOONGGPU_GFX_BATCH_DRAWS + 1 : 1); i++)
      loonggpu_CmdDraw(f.cmd, 3, 1, 0, 0);
   loonggpu_CmdEndRendering(f.cmd);
   assert(loonggpu_EndCommandBuffer(f.cmd) == VK_SUCCESS);
   struct vk_command_buffer *cmd = &loonggpu_cmd_buffer_from_handle(f.cmd)->vk;
   struct vk_queue_submit submit = {.command_buffers = &cmd, .command_buffer_count = 1};
   allocation_call = 0; allocation_fail = fail + (prior ? 1 : 0);
   host_failure = host;
   gem_create_hook = host ? model_create : reject_allocation;
   /* Keep the first batch busy in the partial-submit case. Otherwise the
    * queue may legitimately recycle its pooled BO before the next batch,
    * making the requested second allocation disappear and turning this
    * failure injection into a timing test. */
   pthread_mutex_lock(&model_lock);
   hold_completion = prior;
   pthread_mutex_unlock(&model_lock);
   VkResult result = loonggpu_queue_submit(&f.runtime.queues[0].vk, &submit);
   pthread_mutex_lock(&model_lock);
   hold_completion = false;
   model_progress();
   pthread_mutex_unlock(&model_lock);
   host_failure = false;
   gem_create_hook = model_create;
   printf("graphics allocation=%u prior=%u cpu=%u host=%u result=%d accepted=%u\n",
          fail, prior, cpu, host, result, model_accepted);
   assert(allocation_call == allocation_fail);
   assert(result == (prior || cpu ? VK_ERROR_DEVICE_LOST :
                     host ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_ERROR_OUT_OF_DEVICE_MEMORY));
   assert(model_accepted == (prior ? 1 : 0));
   assert(f.runtime.queues[0].serial_point == (prior ? 1 : 0));
   assert(loonggpu_device_is_lost(f.runtime.device) == (prior || cpu));
   if (cpu) {
      const uint8_t *pixels = loonggpu_device_memory_from_handle(f.color_mem)->map;
      for (unsigned i = 0; i < 16; i++) assert(pixels[i] == (i % 4 == 0 || i % 4 == 3 ? 255 : 0));
   }
   if (!prior && !cpu) {
      /* A rejected first frame leaves the queue usable. */
      assert(loonggpu_queue_submit(&f.runtime.queues[0].vk, &submit) == VK_SUCCESS);
      assert(model_accepted == 2 && f.runtime.queues[0].serial_point == 2);
   } else {
      assert(loonggpu_queue_submit(&f.runtime.queues[0].vk, &submit) == VK_ERROR_DEVICE_LOST);
      assert(model_accepted == (prior ? 1 : 0));
   }
   draw_finish(&f, before);
}
static void capture_oom(bool prior, bool cpu)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   if (cpu) { loonggpu_CmdEndRendering(f.cmd); begin_scope(&f, f.cmd, true); }
   if (prior) {
      loonggpu_CmdDraw(f.cmd, 3, 1, 0, 0);
      loonggpu_CmdEndRendering(f.cmd);
      /* Begin a new batch so the second allocation belongs to a submission
       * after the first frame, regardless of the capture array capacity. */
      const VkDependencyInfo dependency = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      loonggpu_CmdPipelineBarrier2(f.cmd, &dependency);
      begin_scope(&f, f.cmd, false);
   }
   loonggpu_CmdDraw(f.cmd, 3, 1, 0, 0);
   loonggpu_CmdEndRendering(f.cmd);
   assert(loonggpu_EndCommandBuffer(f.cmd) == VK_SUCCESS);
   struct vk_command_buffer *cmd = &loonggpu_cmd_buffer_from_handle(f.cmd)->vk;
   struct vk_queue_submit submit = {.command_buffers = &cmd, .command_buffer_count = 1};
   struct capture_allocator a = {.parent = f.runtime.device->vk.alloc, .fail_at = prior ? 2 : 1};
   f.runtime.device->vk.alloc.pUserData = &a;
   f.runtime.device->vk.alloc.pfnAllocation = capture_alloc;
   f.runtime.device->vk.alloc.pfnFree = capture_free;
   VkResult result = loonggpu_queue_submit(&f.runtime.queues[0].vk, &submit);
   f.runtime.device->vk.alloc = a.parent;
   assert(a.calls == a.fail_at && !a.count);
   assert(result == (prior || cpu ? VK_ERROR_DEVICE_LOST : VK_ERROR_OUT_OF_HOST_MEMORY));
   assert(model_accepted == (prior ? 1 : 0) && f.runtime.queues[0].serial_point == (prior ? 1 : 0));
   assert(loonggpu_device_is_lost(f.runtime.device) == (prior || cpu));
   if (!prior && !cpu)
      assert(loonggpu_queue_submit(&f.runtime.queues[0].vk, &submit) == VK_SUCCESS);
   draw_finish(&f, before);
   printf("PASS capture OOM prior=%u cpu=%u: precise error, no metadata leak, exact accepted prefix\n", prior, cpu);
}

static void invalid_draw_failure(unsigned draw, unsigned kind)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   loonggpu_CmdDraw(f.cmd, 3, 1, 0, 0);
   loonggpu_CmdDraw(f.cmd, 3, 1, 0, 0);
   loonggpu_CmdEndRendering(f.cmd);
   assert(loonggpu_EndCommandBuffer(f.cmd) == VK_SUCCESS);
   struct loonggpu_cmd_buffer *cmd = loonggpu_cmd_buffer_from_handle(f.cmd);
   struct vk_command_buffer *vkcmd = &cmd->vk;
   struct vk_queue_submit submit = {.command_buffers = &vkcmd, .command_buffer_count = 1};
   struct loonggpu_recorded_draw *bad = &cmd->draws[draw];
   if (kind == 0) bad->pipeline = NULL;
   if (kind == 1) bad->color_layouts[0] = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
   if (kind == 2) { bad->indexed = true; bad->index_buffer = NULL; }
   VkResult result = loonggpu_queue_submit(&f.runtime.queues[0].vk, &submit);
   assert(result == VK_ERROR_DEVICE_LOST && loonggpu_device_is_lost(f.runtime.device));
   assert(!model_accepted && !f.runtime.queues[0].serial_point);
   assert(loonggpu_queue_submit(&f.runtime.queues[0].vk, &submit) == VK_ERROR_DEVICE_LOST);
   draw_finish(&f, before);
   printf("PASS invalid draw=%u kind=%u: persistent loss, no accepted frame, private arena released\n", draw, kind);
}

static void worker_failure(unsigned fail, bool host)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   loonggpu_CmdDraw(f.cmd, 3, 1, 0, 0);
   loonggpu_CmdEndRendering(f.cmd);
   assert(loonggpu_EndCommandBuffer(f.cmd) == VK_SUCCESS);
   allocation_call = 0; allocation_fail = fail; host_failure = host;
   gem_create_hook = host ? model_create : reject_allocation;
   /* Public threaded submission may already have returned success before
    * allocation fails. The runtime must report permanent loss to waiters. */
   VkFence fence = draw_submit(&f, VK_NULL_HANDLE);
   assert(loonggpu_WaitForFences(f.dev, 1, &fence, true, 3000000000) == VK_ERROR_DEVICE_LOST);
   assert(loonggpu_DeviceWaitIdle(f.dev) == VK_ERROR_DEVICE_LOST);
   runtime_finish_queues(&f.runtime);
   gem_create_hook = model_create; host_failure = false;
   assert(allocation_call == allocation_fail && !model_accepted);
   assert(loonggpu_device_is_lost(f.runtime.device));
   loonggpu_DestroyFence(f.dev, fence, NULL);
   draw_finish(&f, before);
   printf("PASS threaded allocation=%u host=%u: accepted API call followed by persistent worker loss\n", fail, host);
}

static struct loonggpu_winsys *arena_ws;
static struct { struct loonggpu_bo *bo; void *bytes; uint64_t size; uint32_t handle; } pending_arenas[4];
static unsigned arena_count, arena_draws;
static uint64_t arena_stride;

static uint32_t arena_expected[LOONGGPU_GFX_BATCH_DRAWS][LOONG_DRAW_STATE_DWORDS];
static unsigned arena_expected_count;

static void capture_arena_draw(const uint32_t *ib, size_t dwords)
{
   if (!exec_ib_capture_hook)
      return;
   assert(arena_expected_count < ARRAY_SIZE(arena_expected));
   size_t consumed = 0;
   assert(loong_cmd_replay_state(ib, dwords, arena_expected[arena_expected_count++],
                                 &consumed));
   assert(ib[consumed] == LOONG_STATE_RECORD_END_COMMAND);
}

static void capture_arena(const struct drm_loonggpu_exec_ib *ibs, uint32_t count)
{
   if (!count) return;
   assert(count == 1 && arena_count < ARRAY_SIZE(pending_arenas));
   assert(arena_expected_count == arena_draws);
   pthread_mutex_lock(&arena_ws->lock);
   struct loonggpu_va *va = arena_ws->vas;
   while (va && va->addr != ibs[0].addr) va = va->next;
   assert(va && va->bo && va->references && va->bo->resource_references);
   struct loonggpu_bo *bo = va->bo;
   for (unsigned i = 0; i < arena_count; i++) {
      assert(pending_arenas[i].bo != bo);
      assert(!memcmp(pending_arenas[i].bo->map, pending_arenas[i].bytes, pending_arenas[i].size));
   }
   uint64_t stride = bo->size / arena_draws;
   arena_stride = stride;
   assert(!(stride % arena_ws->info.gpu_page_size));
   assert(ibs[0].size_dw && ibs[0].size_dw <= 1024 && !ibs[0].flags && !ibs[0].pad);
   const uint32_t *stream = bo->map;
   uint32_t replayed[LOONG_DRAW_STATE_DWORDS] = {0};
   size_t used = LOONG_BATCH_STATE_DWORDS;
   assert(stream[1] == LOONG_STATE_RECORD_FULL_MODE);
   assert(loong_cmd_replay_state(stream, used, replayed, NULL));
   assert(!memcmp(replayed, arena_expected[0], sizeof(replayed)));
   for (unsigned i = 1; i < arena_draws; i++) {
      const size_t start = used;
      assert(stream[used++] == LOONG_STATE_RECORD_OPCODE);
      while (used < ibs[0].size_dw && stream[used] != LOONG_STATE_RECORD_TERMINATOR)
         used += 1 + (stream[used] >> LOONG_STATE_WINDOW_LENGTH_SHIFT);
      assert(used < ibs[0].size_dw);
      used++;
      assert(loong_cmd_replay_state(stream + start, used - start, replayed, NULL));
      assert(!memcmp(replayed, arena_expected[i], sizeof(replayed)));
   }
   assert(stream[used] == LOONG_STATE_RECORD_END_COMMAND);
   arena_expected_count = 0;
   for (unsigned i = 0; i < arena_draws; i++) {
      /* A draw pays only for the set tables it binds: the old fixed
       * four-set root is now an upper bound rather than the layout. */
      /* Upper bound: the four-set maximum the old fixed root reserved. */
      const uint64_t full_resource = LOONGGPU_GRAPHICS_TABLE_OFFSET +
         (uint64_t)LOONGGPU_DESCRIPTOR_SETS * LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES;
      const uint64_t old_full = ALIGN_POT(4096 + ALIGN_POT(LOONGGPU_GFX_ROOT_SIZE, 256) +
         full_resource, arena_ws->info.gpu_page_size);
      assert(stride <= old_full &&
             stride >= 4096 + LOONGGPU_GFX_ROOT_SIZE + LOONGGPU_GRAPHICS_TABLE_OFFSET);
      /* This test records distinguishable firstVertex values in one batch. */
      uint32_t params[4];
      memcpy(params, (uint8_t *)bo->map + stride * i + 4096 + LCO_ABI_DRAW_PARAMS_OFFSET, sizeof(params));
      assert(params[0] == 0 && params[1] == 0 && params[2] == i + 3 && params[3] == 0);
   }
   pending_arenas[arena_count].bo = bo;
   pending_arenas[arena_count].handle = bo->handle;
   pending_arenas[arena_count].size = bo->size;
   pending_arenas[arena_count].bytes = malloc(bo->size);
   assert(pending_arenas[arena_count].bytes);
   memcpy(pending_arenas[arena_count].bytes, bo->map, bo->size);
   arena_count++;
   pthread_mutex_unlock(&arena_ws->lock);
}

static void pending_graphics_batches(unsigned draws)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   for (unsigned i = 0; i < draws; i++) loonggpu_CmdDraw(f.cmd, 3, 1, i + 3, 0);
   loonggpu_CmdEndRendering(f.cmd);
   assert(loonggpu_EndCommandBuffer(f.cmd) == VK_SUCCESS);
   arena_ws = f.runtime.core.ws; arena_count = 0; arena_draws = draws;
   memset(pending_arenas, 0, sizeof(pending_arenas));
   exec_ib_capture_hook = capture_arena;
   pthread_mutex_lock(&model_lock); hold_completion = true; pthread_mutex_unlock(&model_lock);
   VkFence fences[4];
   for (unsigned i = 0; i < ARRAY_SIZE(fences); i++) fences[i] = draw_submit(&f, VK_NULL_HANDLE);
   await_counter(&model_accepted, 8);
   assert(built_count == 4 * draws && arena_count == 4);
   /* All four batches remain intact after Vulkan has dropped CPU ownership. */
   pthread_mutex_lock(&arena_ws->lock);
   for (unsigned i = 0; i < arena_count; i++) {
      /* A batch the GPU accepted may also belong to the queue's pool, so at
       * most one wrapper reference remains; the pending submission is what
       * keeps the resource references alive. */
      assert(pending_arenas[i].bo->references <= 1 &&
             pending_arenas[i].bo->resource_references);
      assert(!memcmp(pending_arenas[i].bo->map, pending_arenas[i].bytes, pending_arenas[i].size));
   }
   pthread_mutex_unlock(&arena_ws->lock);
   pthread_mutex_lock(&model_lock); hold_completion = false; model_progress(); pthread_mutex_unlock(&model_lock);
   assert(loonggpu_WaitForFences(f.dev, 4, fences, true, 3000000000) == VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(f.dev) == VK_SUCCESS);
   loonggpu_vk_device_wait_all(&f.runtime.core);
   for (unsigned i = 0; i < arena_count; i++) {
      assert(loonggpu_vk_bo_idle(f.runtime.device->queues[0].gfx_arenas[i]));
      assert(f.runtime.device->queues[0].gfx_arenas[i]->bo == pending_arenas[i].bo);
      free(pending_arenas[i].bytes);
   }
   exec_ib_capture_hook = NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(fences); i++) loonggpu_DestroyFence(f.dev, fences[i], NULL);
   draw_finish(&f, before);
   printf("PASS: four pending graphics arenas with %u draws each; %llu B per draw (old %.0f B); aligned slices, immutable bytes, retained backing and exact retirement\n",
          draws, (unsigned long long)arena_stride,
          (double)ALIGN_POT(4096 + ALIGN_POT(LOONGGPU_GFX_ROOT_SIZE, 256) +
                            LOONGGPU_GRAPHICS_TABLE_OFFSET +
                            (uint64_t)LOONGGPU_DESCRIPTOR_SETS *
                               LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES, 4096));
}

static void arena_execution_failure(bool late)
{
   unsigned before = fd_count(); struct draw_fixture f; draw_init(&f);
   loonggpu_CmdDraw(f.cmd, 3, 1, 3, 0);
   loonggpu_CmdEndRendering(f.cmd);
   assert(loonggpu_EndCommandBuffer(f.cmd) == VK_SUCCESS);
   struct loonggpu_cmd_buffer *cmd = loonggpu_cmd_buffer_from_handle(f.cmd);
   arena_ws = f.runtime.core.ws; arena_count = 0; arena_draws = 1;
   memset(pending_arenas, 0, sizeof(pending_arenas));
   exec_ib_capture_hook = capture_arena;
   hold_completion = true;
   admission_error = late ? 0 : -ENOMEM;
   struct drm_loonggpu_sync inputs[1];
   VkResult result = loonggpu_queue_draw_batch(&f.runtime.queues[0], NULL, cmd,
                                              cmd->draws, 1, inputs, 0, NULL, -1, -1);
   assert(arena_count == 1 && model_accepted == (unsigned)late);
   assert(f.runtime.queues[0].serial_point == (unsigned)late);
   if (late) {
      assert(result == VK_SUCCESS && f.runtime.core.submissions);
      struct loonggpu_job *job = f.runtime.core.submissions->managed_job;
      signal_job(job->done, -EIO, 0);
      assert(wait_retired_result(job, 2000000000) == -EIO);
      loonggpu_vk_device_reap(&f.runtime.core);
      assert(!f.runtime.core.submissions && loonggpu_winsys_error(arena_ws) == -EIO);
      /* Error completion is not DMA drain. The same common owner keeps the
       * immutable backing even after both caller and vkcore release it, and an
       * accepted batch also belongs to the queue's pool, so at most one wrapper
       * reference remains. */
      pthread_mutex_lock(&arena_ws->lock);
      assert(pending_arenas[0].bo->references <= 1 &&
             pending_arenas[0].bo->resource_references);
      assert(!memcmp(pending_arenas[0].bo->map, pending_arenas[0].bytes, pending_arenas[0].size));
      pthread_mutex_unlock(&arena_ws->lock);
   } else {
      assert(result != VK_SUCCESS && !f.runtime.core.submissions);
   }
   exec_ib_capture_hook = NULL; admission_error = 0;
   free(pending_arenas[0].bytes);
   draw_finish(&f, before);
   printf("PASS graphics arena %s: ownership and final model teardown\n",
          late ? "late error retains backing" : "EXEC rejection releases backing");
}

int main(int argc, char **argv)
{
   alarm(35); setbuf(stdout, NULL); (void)argv;
   if (argc == 2) { pending_graphics_batches(1); return 0; }
   for (unsigned host = 0; host < 2; host++)
   for (unsigned fail = 1; fail <= 1; fail++) {
      allocation_case(fail, false, false, host);
      allocation_case(fail, true, false, host);
      allocation_case(fail, false, true, host);
   }
   for (unsigned draw = 0; draw < 2; draw++)
      for (unsigned kind = 0; kind < 3; kind++) invalid_draw_failure(draw, kind);
   for (unsigned host = 0; host < 2; host++)
      for (unsigned fail = 1; fail <= 1; fail++) worker_failure(fail, host);
   capture_oom(false, false); capture_oom(true, false); capture_oom(false, true);
   pending_graphics_batches(1); pending_graphics_batches(3); pending_graphics_batches(8);
   arena_execution_failure(false); arena_execution_failure(true);
   puts("PASS 14 graphics error cases: arena allocation, partial work, invalid draws and public threaded propagation");
   return 0;
}
