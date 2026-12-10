/* SPDX-License-Identifier: MIT */
/* Actual Vulkan queue, transfer selection/encoder and common owners. DRM
 * completion is modeled; packet checks do not claim GPU execution. */
#define LOONGGPU_TEST_NATIVE_QUEUE
#include "test_loonggpu_compute_submit.c"

static unsigned queue_attempt, queue_fail, queue_destroyed;
static uint32_t queue_types[4], created_ids[4];
static int transfer_create_queue(struct loonggpu_winsys *ws, uint32_t type,
                                 uint32_t priority, uint32_t *id)
{
   unsigned n = queue_attempt++;
   assert(n < 4); queue_types[n] = type;
   if (queue_attempt == queue_fail) return -ENOMEM;
   int ret = loonggpu_winsys_queue_create(ws, type, priority, id);
   if (!ret) created_ids[n] = *id;
   return ret;
}
static int transfer_destroy_queue(struct loonggpu_winsys *ws, uint32_t id)
{
   unsigned successful = queue_attempt - !!queue_fail;
   assert(id == created_ids[successful - ++queue_destroyed]);
   return loonggpu_winsys_queue_destroy(ws, id);
}
#define loonggpu_winsys_queue_create transfer_create_queue
#define loonggpu_winsys_queue_destroy transfer_destroy_queue
#include "../../vkcore/loonggpu_vk_device.c"
#undef loonggpu_winsys_queue_create
#undef loonggpu_winsys_queue_destroy

static void queue_creation(void)
{
   for (unsigned mask = 0; mask < 8; mask++) {
      uint64_t features = 0;
      uint32_t types[4] = { DRM_LOONGGPU_QUEUE_GFX };
      unsigned count = 1;
      if (mask & 1)
         features |= DRM_LOONGGPU_FEATURE_COMPUTE_QUEUE;
      if (mask & 2) {
         features |= DRM_LOONGGPU_FEATURE_XDMA_QUEUE;
         types[count++] = DRM_LOONGGPU_QUEUE_XDMA;
      }
      if (mask & 4) {
         features |= DRM_LOONGGPU_FEATURE_BPIPE_QUEUE;
         types[count++] = DRM_LOONGGPU_QUEUE_BPIPE;
      }
      for (queue_fail = 0; queue_fail <= count; queue_fail++) {
         struct loonggpu_winsys *ws = make_submit_ws();
         ws->info.features |= features;
         queue_attempt = queue_destroyed = 0;
         struct loonggpu_vk_device *core = NULL;
         VkResult result = loonggpu_vk_device_create(ws, DRM_LOONGGPU_QUEUE_PRIORITY_HIGH, &core);
         if (queue_fail) {
            assert(result == VK_ERROR_OUT_OF_DEVICE_MEMORY && !core);
            assert(queue_attempt == queue_fail && queue_destroyed == queue_fail - 1);
         } else {
            assert(result == VK_SUCCESS && queue_attempt == count);
            assert(!core->compute_queue);
            assert(!!core->xdma_queue == !!(mask & 2));
            assert(!!core->bpipe_queue == !!(mask & 4));
            loonggpu_vk_device_destroy(core);
            assert(queue_destroyed == count);
         }
         assert(!memcmp(queue_types, types, queue_attempt * sizeof(*types)));
         loonggpu_winsys_destroy(ws);
      }
   }
   puts("PASS native queue capability, creation and unwind cases");
}

static struct loonggpu_queue *transfer_queue;
static struct loonggpu_winsys *transfer_ws;
static unsigned transfer_attempts, reject_attempt, native_attempts;
static uint32_t first_exec_done;
static uint64_t initial_serial, data_addresses[2];
static struct loonggpu_bo *staging;

static void capture_transfer(uint32_t queue, uint32_t ib_count)
{
   unsigned n = transfer_attempts++;
   if (!n) first_exec_done = captured_exec_outputs[exec_output_count - 1].handle;
   assert(captured_exec_outputs[0].handle == transfer_queue->serial);
   assert(captured_exec_outputs[0].point == initial_serial + n + 1);
   bool predecessor = !initial_serial && !n;
   for (unsigned i = 0; i < exec_input_count; i++)
      predecessor |= captured_exec_inputs[i].handle == transfer_queue->serial &&
                     captured_exec_inputs[i].point == initial_serial + n;
   assert(predecessor);
   if (ib_count) {
      native_attempts++;
      /* MR-041 submits every consecutive XDMA transfer of a command buffer as
       * one EXEC, so the first attempt carries the command buffer's three IBs. */
      assert(queue == 7 && ib_count == 3);
      pthread_mutex_lock(&transfer_ws->lock);
      for (struct loonggpu_bo *bo = transfer_ws->bos; bo; bo = bo->next) {
         if (!bo->map || ((uint32_t *)bo->map)[0] != 0x00800001) continue;
         if (staging) assert(staging == bo);
         staging = bo;
         assert(bo->resource_references);
         /* Both copies of this command buffer were staged before EXEC. */
         const uint32_t *p = bo->map;
         assert(((uint64_t)p[6] << 32 | p[5]) == data_addresses[0] + 16);
         assert(((uint64_t)p[4096+4] << 32 | p[4096+3]) == data_addresses[0] + 16);
         assert(((uint64_t)p[4096+6] << 32 | p[4096+5]) == data_addresses[1] + 256);
         assert(p[3] == 0x72663531 && p[8192+3] == 0x78342211);
         assert(p[1] == 0x700 && p[4096+1] == 0x101 && p[8192+1] == 0x700);
         assert(!memcmp(p, p + 3*4096, 3*16384));
         for (unsigned row = 0; row < 6; row++)
            for (unsigned pad = 10; pad < 16; pad++) assert(!p[row * 4096 + pad]);
      }
      pthread_mutex_unlock(&transfer_ws->lock);
      assert(staging);
   } else {
      assert(queue == 1 && n == 2);
   }
   /* Device space, not host memory: the rejection is about the ring/VM
    * resource the EXEC needs, and -ENOSPC is what maps to
    * VK_ERROR_OUT_OF_DEVICE_MEMORY (see the errno classification test). */
   if (reject_attempt == n + 1) admission_error = -ENOSPC;
}

static void capture_transfer_ib(const struct drm_loonggpu_exec_ib *ibs, uint32_t count)
{
   for (unsigned i = 0; i < count; i++) {
      assert(!(ibs[i].addr & (transfer_ws->info.gpu_page_size - 1)));
      assert(ibs[i].size_dw == 16);
   }
}

static int fail_staging(uint64_t size, uint64_t flags, uint32_t *handle)
{ (void)size; (void)flags; (void)handle; return -ENOMEM; }

static void transfer_case(unsigned mode)
{
   struct loonggpu_instance instance = {0};
   VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
   struct vk_instance_extension_table exts = {0};
   struct vk_instance_dispatch_table dispatch = {0};
   assert(vk_instance_init(&instance.vk, &exts, &dispatch, &ici, vk_default_allocator()) == VK_SUCCESS);
   (void)vk_instance_to_handle(&instance.vk);
   struct loonggpu_physical_device physical = {0}; physical.vk.instance = &instance.vk;
   struct loonggpu_vk_device core = {.ws = make_submit_ws(), .gfx_queue = 1, .xdma_queue = 7};
   core.ws->va_gpu_base = UINT64_C(0x100000000);
   assert(!pthread_mutex_init(&core.submit_lock, NULL));
   struct loonggpu_device *device = calloc(1, sizeof(*device)); assert(device);
   device->vk.physical = &physical.vk; device->core = &core;
   device->vk.alloc = instance.vk.alloc;
   device->vk.command_buffer_ops = &loonggpu_cmd_buffer_ops;
   vk_object_base_init(&device->vk, &device->vk.base, VK_OBJECT_TYPE_DEVICE);
   (void)loonggpu_device_to_handle(device);
   struct loonggpu_queue queue = {0};
   vk_object_base_init(&device->vk, &queue.vk.base, VK_OBJECT_TYPE_QUEUE);
   assert(!loonggpu_winsys_syncobj_create(core.ws, &queue.serial));
   /* Nonzero previous serial is a published, pending dependency, not a CPU
    * wait. All native transfers plus the final GFX join must preserve it. */
   initial_serial = mode == 1 ? (UINT64_C(1) << 63) + 17 : 0;
   queue.serial_point = initial_serial;
   syncs[queue.serial].published = !!initial_serial;
   gem_mmap_hook = cpu_map;
   uint32_t first_map = next_sync + 1;
   struct loonggpu_vk_bo *bos[2];
   struct loonggpu_device_memory memory[2] = {0};
   struct loonggpu_buffer buffers[2] = {0};
   const uint64_t max_bytes = LOONGGPU_XDMA_MAX_LINEAR_BYTES;
   const uint64_t buffer_size = mode == 0 ? max_bytes + 16 : 16384;
   for (unsigned i = 0; i < 2; i++) {
      assert(loonggpu_vk_bo_create(&core, buffer_size, 0, &bos[i]) == VK_SUCCESS);
      memset(bos[i]->map, 0xa5, 16384);
      data_addresses[i] = bos[i]->gpu_va;
      memory[i].bo = bos[i]->bo; memory[i].map = bos[i]->map; memory[i].vk.size = buffer_size;
      buffers[i] = (struct loonggpu_buffer){.memory = &memory[i], .size = buffer_size,
         .va = bos[i]->va, .gpu_va = bos[i]->gpu_va,
         .va_token = loonggpu_winsys_va_token(core.ws, bos[i]->va)};
      vk_object_base_init(&device->vk, &buffers[i].base, VK_OBJECT_TYPE_BUFFER);
   }
   struct vk_command_pool pool;
   VkCommandPoolCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
   assert(vk_command_pool_init(&device->vk, &pool, &ci, NULL) == VK_SUCCESS);
   struct vk_command_buffer *vk_cmd;
   assert(loonggpu_cmd_buffer_ops.create(&pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, &vk_cmd) == VK_SUCCESS);
   struct loonggpu_cmd_buffer *cmd = container_of(vk_cmd, struct loonggpu_cmd_buffer, vk);
   VkCommandBuffer handle = loonggpu_cmd_buffer_to_handle(cmd);
   VkBuffer a = loonggpu_buffer_to_handle(&buffers[0]), b = loonggpu_buffer_to_handle(&buffers[1]);
   loonggpu_CmdFillBuffer(handle, a, 16, 128, 0x72663531);
   VkBufferCopy region = {.srcOffset = 16, .dstOffset = 256, .size = 128};
   loonggpu_CmdCopyBuffer(handle, a, b, 1, &region);
   loonggpu_CmdFillBuffer(handle, b, 512, 4, 0x78342211);
   assert(cmd->transfer_count == 3 && !cmd->transfer_conflict);
   struct vk_command_buffer *commands[] = {vk_cmd, vk_cmd};
   struct vk_queue_submit submit = {.command_buffer_count = 2, .command_buffers = commands};
   transfer_queue = &queue; transfer_ws = core.ws;
   transfer_attempts = native_attempts = 0; staging = NULL;
   reject_attempt = mode == 2 ? 1 : mode == 3 ? 2 : 0;
   first_exec_done = 0;
   exec_capture_hook = capture_transfer; exec_ib_capture_hook = capture_transfer_ib;
   if (mode == 5) gem_create_hook = fail_staging;
   VkResult result = loonggpu_queue_submit(&queue.vk, &submit);
   gem_create_hook = NULL; exec_capture_hook = NULL; exec_ib_capture_hook = NULL; admission_error = 0;
   assert(result == (mode == 2 || mode == 5 ? VK_ERROR_OUT_OF_DEVICE_MEMORY :
                     mode == 3 ? VK_ERROR_DEVICE_LOST : VK_SUCCESS));
   /* Two command buffers, each a single merged XDMA batch, plus the GFX join:
    * three EXECs where the per-transfer form had seven. */
   unsigned accepted = mode == 5 || mode == 2 ? 0 : mode == 3 ? 1 : 3;
   assert(transfer_attempts == (mode == 5 ? 0 : mode == 2 ? 1 : mode == 3 ? 2 : 3));
   assert(native_attempts == (mode == 5 ? 0 : mode == 2 ? 1 : mode == 3 ? 2 : 2));
   assert(queue.serial_point == initial_serial + accepted && !waits);
   assert(loonggpu_device_is_lost(device) == (mode == 3));
   unsigned ordinal = accepted;
   for (struct loonggpu_vk_submission *s = core.submissions; s; s = s->next) {
      assert(ordinal); unsigned n = --ordinal;
      /* Each merged batch names its staging BO, buffer a's shared fill/copy
       * range (one entry) and buffer b's two write ranges, which stay apart
       * because the hazard scan is byte-range aware; the GFX join carries no
       * resource. */
      assert(s->managed_job->resources->count == (n == 2 ? 0 : 4));
   }
   assert(!ordinal);

   if (mode == 0) {
      loonggpu_CmdFillBuffer(handle, b, 4, max_bytes + 4, 0x72344516);
      VkBufferCopy large_copy = {.srcOffset = 4, .dstOffset = 8, .size = max_bytes + 8};
      loonggpu_CmdCopyBuffer(handle, a, b, 1, &large_copy);
      assert(cmd->transfer_count == 7 && !cmd->transfer_conflict);
      const struct loonggpu_transfer *fill = &cmd->transfers[3];
      assert(fill[0].byte_count == max_bytes && fill[1].byte_count == 4);
      assert(fill[0].dst_offset == 4 && fill[1].dst_offset == max_bytes + 4);
      assert(fill[0].fill_value == 0x72344516 && fill[1].fill_value == fill[0].fill_value);
      const struct loonggpu_transfer *copy = &cmd->transfers[5];
      assert(copy[0].byte_count == max_bytes && copy[1].byte_count == 8);
      assert(copy[0].src_offset == 4 && copy[1].src_offset == max_bytes + 4);
      assert(copy[0].dst_offset == 8 && copy[1].dst_offset == max_bytes + 8);
   }

   for (unsigned i = 0; i < 2; i++) {
      /* CPU did not implement the requested operation behind the GPU test. */
      for (unsigned j = 0; j < 16384; j++) assert(((uint8_t *)bos[i]->map)[j] == 0xa5);
      loonggpu_vk_bo_destroy(&core, bos[i]);
   }
   for (uint32_t h = first_map; h <= next_sync; h++) {
      pthread_mutex_lock(&sync_lock);
      bool live = syncs[h].alive && syncs[h].published;
      pthread_mutex_unlock(&sync_lock);
      if (live && (!first_exec_done || h < first_exec_done)) {
         signal_job(h, 1, 0);
         await_destroy(h);
      }
   }
   if (accepted) {
      assert(staging && staging->map);
      for (struct loonggpu_vk_submission *s = core.submissions; s; s = s->next)
         signal_job(s->managed_job->done, mode == 4 ? -EIO : 1, 0);
      if (mode == 4) {
         await_error(core.ws, -EIO);
         for (struct loonggpu_vk_submission *s = core.submissions; s; s = s->next)
            assert(wait_retired_result(s->managed_job, 2000000000) == -EIO);
         assert(staging->map && core.ws->resources && !closes && !unmaps);
         loonggpu_vk_device_discard_submissions(&core);
      } else {
         loonggpu_vk_device_wait_all(&core);
         assert(!core.submissions);
      }
   }
   drain_idle_retirement(core.ws);
   drain_idle_retirement(core.ws);
   /* The queue pools its transfer staging BO across submissions; drop it so the
    * close count measures this submission's whole teardown. */
   loonggpu_vk_bo_destroy(&core, queue.transfer_staging);
   queue.transfer_staging = NULL;
   loonggpu_vk_bo_destroy(&core, queue.transfer_staging);
   queue.transfer_staging = NULL;
   drain_idle_retirement(core.ws);
   if (mode != 4) {
      if (core.ws->resources || closes != (mode == 5 ? 2 : 3))
         fprintf(stderr, "TE3 mode=%u closes=%u res=%d|", mode, closes,
                 core.ws->resources != NULL);
      assert(!core.ws->resources && closes == (mode == 5 ? 2 : 3));
   }
   loonggpu_winsys_syncobj_destroy(core.ws, queue.serial);
   loonggpu_winsys_destroy(core.ws);
   for (unsigned i = 0; i < 2; i++) vk_object_base_finish(&buffers[i].base);
   loonggpu_cmd_buffer_ops.destroy(vk_cmd); vk_command_pool_finish(&pool);
   vk_object_base_finish(&queue.vk.base); vk_object_base_finish(&device->vk.base);
   pthread_mutex_destroy(&core.submit_lock); free(device);
   vk_instance_finish(&instance.vk);
   printf("PASS native transfer queue mode=%u accepted=%u\n", mode, accepted);
}

static void selection(void)
{
   struct loonggpu_bo bo = {0}, other = {0};
   struct loonggpu_device_memory memory = {.bo = &bo}, distinct = {.bo = &other};
   struct loonggpu_buffer a = {.memory = &memory, .size = 16384, .gpu_va = 0x100000, .va_token = 1};
   struct loonggpu_buffer b = a; b.gpu_va = 0x200000; b.offset = 16384;
   struct loonggpu_transfer t = {.kind = LOONGGPU_TRANSFER_BUFFER_COPY,
      .src_buffer = &a, .dst_buffer = &b, .byte_count = 128};
   assert(loonggpu_transfer_native_size(&t) == 16); /* same BO, disjoint */
   b.offset = 0; assert(!loonggpu_transfer_native_size(&t)); /* alias overlap */
   b.memory = &distinct; assert(loonggpu_transfer_native_size(&t) == 16);
   /* A 4-byte-aligned pair is native now: the encoder picks the 4-byte element
    * when the addresses are not 8-aligned (MR-039), so only a 2-byte-aligned
    * address keeps the copy on the CPU. */
   t.byte_count = 4; assert(loonggpu_transfer_native_size(&t) == 16);
   t.kind = LOONGGPU_TRANSFER_FILL_BUFFER; assert(loonggpu_transfer_native_size(&t) == 16);
   t.kind = LOONGGPU_TRANSFER_BUFFER_COPY; t.byte_count = 128; t.src_offset = 4;
   assert(loonggpu_transfer_native_size(&t) == 16);
   t.src_offset = 2; assert(!loonggpu_transfer_native_size(&t));
   t.src_offset = 0;
   t.src_offset = 0; t.dst_offset = UINT64_MAX; assert(!loonggpu_transfer_native_size(&t));
   t.dst_offset = 0; b.gpu_va = UINT64_MAX - 7; assert(!loonggpu_transfer_native_size(&t));
   b.gpu_va = 0x200000; b.va_token = 0; assert(!loonggpu_transfer_native_size(&t));
   puts("PASS alias/backing, offset, alignment and mapping admission");
}

static void image_copy_selection(void)
{
   struct loonggpu_bo bo = {0};
   struct loonggpu_device_memory memory = {.bo = &bo};
   struct loonggpu_image src = {
      .vk = {
         .image_type = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_B8G8R8A8_UNORM,
         .extent = {64, 16, 1}, .samples = VK_SAMPLE_COUNT_1_BIT,
      },
      .memory = &memory, .gpu_va = 0x100000, .va_token = 1,
      .row_pitch = 256, .allocation_size = 4096,
   };
   struct loonggpu_image dst = src;
   dst.gpu_va = 0x200000;
   dst.offset = src.allocation_size;
   struct loonggpu_transfer t = {
      .kind = LOONGGPU_TRANSFER_IMAGE_COPY, .src_image = &src, .image = &dst,
      .width = 12, .height = 7, .src_offset = 5, .dst_offset = 3,
      .image_x = 21, .image_y = 2, .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
      .texel_bytes = 4,
   };

   uint32_t ib[LOON_BPIPE_FILL_DW];
   assert(loonggpu_transfer_bpipe_pack(&t, NULL) == ARRAY_SIZE(ib));
   assert(loonggpu_transfer_bpipe_pack(&t, ib) == ARRAY_SIZE(ib));
   assert(ib[2 + 0x08 / 4] == (21u | (2u << 16)));
   assert(ib[2 + 0x10 / 4] == 5u << 15);
   assert(ib[2 + 0x14 / 4] == 3u << 15);
   assert(ib[2 + 0x20 / 4] == src.gpu_va);
   assert(ib[2 + 0x30 / 4] == dst.gpu_va);

   dst.offset = src.offset;
   assert(!loonggpu_transfer_bpipe_pack(&t, NULL));
   dst.offset = src.allocation_size;
   dst.layer_stride = src.allocation_size;
   assert(!loonggpu_transfer_bpipe_pack(&t, NULL));
   dst.layer_stride = 0;
   dst.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   assert(!loonggpu_transfer_bpipe_pack(&t, NULL));
   puts("PASS BPIPE image copy encoding and fallback selection");
}

int main(void)
{
   setbuf(stdout, NULL); alarm(40); unsetenv("LOONGVK_VA_OFFSET");
   selection(); image_copy_selection(); queue_creation();
   for (unsigned i = 0; i < 6; i++) transfer_case(i);
   for (uint32_t h = 1001; h <= next_sync; h++) assert(!syncs[h].alive);
   return 0;
}
