/* SPDX-License-Identifier: MIT */
/* Actual compute producer, MCS builder, ICD resource capture and winsys.
 * Host ownership/ordering evidence; no firmware or shader execution claim. */
#define LOONGGPU_TEST_WITH_COMPUTE
#include "test_loonggpu_async_bind.c"

static bool audit_allocations;
static unsigned alloc_index, fail_alloc, before_execs;
static void *compute_calloc(size_t n, size_t size)
{
   if (audit_allocations) {
      assert(exec_calls + native_execs == before_execs);
      if (++alloc_index == fail_alloc) return NULL;
   }
   return calloc(n, size);
}
static void *compute_malloc(size_t size)
{
   return compute_calloc(1, size);
}
#define calloc compute_calloc
#define malloc compute_malloc
#include "../../vkcore/loonggpu_vk_submit.c"
#undef malloc
#undef calloc
#include "../loonggpu_device.c"

static void drain_maps(uint32_t first, uint32_t last)
{
   for (uint32_t h = first; h <= last; h++) {
      pthread_mutex_lock(&sync_lock);
      bool live = syncs[h].alive && syncs[h].published;
      pthread_mutex_unlock(&sync_lock);
      if (live) signal_job(h, 1, 0);
   }
   for (uint32_t h = first; h <= last; h++) await_destroy(h);
}

static int reject_arena_create(uint64_t size, uint64_t flags, uint32_t *handle)
{
   (void)size; (void)flags; (void)handle;
   return -ENOMEM;
}

static void compute_case(unsigned failure, bool tables, bool late_error)
{
   struct loonggpu_vk_device dev = {.ws = make_submit_ws(), .compute_queue = 1};
   struct loonggpu_winsys *ws = dev.ws;
   assert(!pthread_mutex_init(&dev.submit_lock, NULL));
   gem_mmap_hook = cpu_map;
   ws->va_gpu_base = 0x4000000;
   struct loonggpu_vk_bo *code, *data;
   uint8_t table[256]; memset(table, 0x67, sizeof(table));
   uint32_t first = next_sync + 1;
   assert(loonggpu_vk_bo_create(&dev, 16384, 0, &code) == VK_SUCCESS);
   assert(loonggpu_vk_bo_create(&dev, 16384, 0, &data) == VK_SUCCESS);
   uint64_t data_va = data->va;
   struct loonggpu_resource_view external = view(ws, data->va);
   external.access = LOONGGPU_RESOURCE_ACCESS_READ | LOONGGPU_RESOURCE_ACCESS_WRITE;
   uint8_t kd[LOONGGPU_KD_SIZE] = {0};
   struct loonggpu_mcs_dispatch dispatch = {
      .entry = code->gpu_va, .num_sgprs = 32, .num_vgprs = 4,
      .group_size = {1, 1, 1}, .grid_size = {1, 1, 1},
   };
   struct loonggpu_vk_dispatch_state state = {
      .code = code, .resource_views = &external, .resource_view_count = 1,
      .block_count = {1, 1, 1}, .group_size = {1, 1, 1},
      .descriptor_tables = tables ? table : NULL,
      .descriptor_offsets = {0}, .descriptor_bytes = tables ? sizeof(table) : 0,
      .set_count = tables ? 1 : 0, .descriptor_set_mask = tables ? 1 : 0,
   };
   if (failure == 4) external.token++;
   if (failure == 5) admission_error = -ENOMEM;
   if (failure == 6) dispatch.group_size[0] = 0;
   if (failure == 7) state.set_count = 5;
   if (failure == 8) state.descriptor_set_mask = 1u << state.set_count;
   /* Table offsets must keep the 64-byte descriptor granularity. */
   if (failure == 9) { state.set_count = 1; state.descriptor_tables = table;
                       state.descriptor_offsets[0] = 1; state.descriptor_bytes = sizeof(table); }
   if (failure == 10) { state.set_count = 1; state.descriptor_tables = NULL;
                        state.descriptor_bytes = sizeof(table); }
   if (failure == 11) state.push_constant_size = 1;
   if (failure == 12) ws->info.gpu_page_size = 0;
   if (failure == 13) ws->info.gpu_page_size = 3;
   if (failure == 14) { state.push_constants = table; state.push_constant_size = LCO_ABI_PUSH_CONSTANT_MAX + 1; }
   if (failure == 15) gem_create_hook = reject_arena_create;
   if (failure == 16) bind_error = -ENOMEM;
   if (failure == 17) gem_mmap_hook = NULL;
   if (failure == 18) dev.compute_queue = 0;
   unsigned before_maps = maps;
   before_execs = exec_calls + native_execs;
   alloc_index = 0; fail_alloc = failure <= 2 ? failure : 0;
   audit_allocations = true;
   VkResult result = loonggpu_vk_compute_submit(&dev, kd, sizeof(kd), &dispatch,
      NULL, failure == 3 ? 1 : 0, NULL, 0, &state);
   audit_allocations = false;
   gem_create_hook = NULL; bind_error = 0; gem_mmap_hook = cpu_map;
   if (failure == 15 || failure == 16) assert(result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   if (failure == 17) assert(result == VK_ERROR_OUT_OF_HOST_MEMORY);
   if (failure == 18) assert(result == VK_ERROR_FEATURE_NOT_PRESENT && before_maps == maps);
   ws->info.gpu_page_size = 16384;
   unsigned calls = exec_calls + native_execs - before_execs;
   if (failure) {
      assert(result != VK_SUCCESS && !dev.submissions);
      assert(calls == (failure == 5));
      if (failure <= 2) assert(alloc_index == failure);
      for (unsigned i = 0; i < sizeof(table); i++) assert(table[i] == 0x67);
   } else {
      assert(result == VK_SUCCESS && calls == 1 && dev.submissions);
      struct loonggpu_job *job = dev.submissions->managed_job;
      assert(job && job->resources->count == 3);
      struct loonggpu_bo *arena = NULL;
      struct loonggpu_va *arena_va = NULL;
      for (unsigned i = 0; i < job->resources->count; i++) {
         struct loonggpu_bo *bo = job->resources->views[i].bo;
         if (bo == code->bo || bo == data->bo) continue;
         assert(!arena); arena = bo;
         assert(job->resources->views[i].access ==
                (LOONGGPU_RESOURCE_ACCESS_READ | LOONGGPU_RESOURCE_ACCESS_WRITE));
      }
      for (struct loonggpu_va *va = ws->vas; va; va = va->next)
         if (va->bo == arena) { assert(!arena_va); arena_va = va; }
      assert(arena && arena_va && !arena->references && arena->resource_references);
      uint64_t gpu = loonggpu_winsys_gpu_va(ws, arena_va->addr), address;
      memcpy(&address, (uint8_t *)arena->map + 4096 + LOONGGPU_KD_OFF_KERNARG, 8);
      assert(address == gpu);
      memcpy(&address, (uint8_t *)arena->map + 4096 + LOONGGPU_KD_OFF_ENTRY, 8);
      assert(address == code->gpu_va);
      memcpy(&address, arena->map, 8);
      assert(address == (tables ? gpu + 20480 : 0));
      if (tables) {
         assert(!memcmp((uint8_t *)arena->map + 20480, table, sizeof(table)));
         memset(table, 0x89, sizeof(table));
         for (unsigned i = 0; i < sizeof(table); i++)
            assert(((uint8_t *)arena->map)[20480 + i] == 0x67);
      }
      for (unsigned i = 0; i < 4096; i++) assert(!((uint8_t *)arena->map)[8192 + i]);
      assert(exec_input_count == 3);
      for (unsigned i = 0; i < exec_input_count; i++) {
         bool found = false;
         for (unsigned j = 0; j < exec_input_count; j++)
            found |= captured_exec_inputs[j].handle == first + i;
         assert(found);
      }
      /* A competing reader must wait for compute's writable SSBO view. */
      /* The compute submission above is EXPLICIT, and a winsys keeps one
       * contract: on that path the caller names its dependencies, so the
       * reader waits on the compute job explicitly instead of relying on the
       * implicit hazard scan. */
      struct loonggpu_job *reader = submit_bo_access_explicit_wait(
         ws, data_va, LOONGGPU_RESOURCE_ACCESS_READ, job->done);
      bool has_compute = false;
      for (unsigned i = 0; i < exec_input_count; i++)
         has_compute |= captured_exec_inputs[i].handle == job->done;
      assert(has_compute && wait_result(job, 0) == -ETIME && !waits);
      loonggpu_vk_bo_destroy(&dev, data); data = NULL;
      loonggpu_vk_bo_destroy(&dev, code); code = NULL;
      assert(!closes && !unmaps);
      drain_maps(first, job->done - 1);
      assert(!closes && !unmaps);
      signal_job(job->done, late_error ? -EIO : 1, 0);
      assert(wait_retired_result(job, 2000000000) == (late_error ? -EIO : 0));
      loonggpu_vk_device_reap(&dev);
      assert(!dev.submissions);
      if (late_error) assert(ws->resources && !closes && !unmaps);
      signal_job(reader->done, late_error ? -EIO : 1, 0);
      assert(wait_retired_result(reader, 2000000000) == (late_error ? -EIO : 0));
      loonggpu_job_destroy(reader);
      if (!late_error) assert(!ws->resources && closes == 3);
   }
   if (data) loonggpu_vk_bo_destroy(&dev, data);
   if (code) loonggpu_vk_bo_destroy(&dev, code);
   if (failure) drain_maps(first, next_sync);
   loonggpu_winsys_destroy(ws);
   assert(!pthread_mutex_destroy(&dev.submit_lock));
}

/* Four dispatches coexist with every MAP and EXEC still pending. Inspect
 * each captured backing after the borrowed CPU inputs have been overwritten. */
static struct drm_loonggpu_exec_ib compute_ib;
static void capture_compute_ib(const struct drm_loonggpu_exec_ib *ibs, uint32_t count)
{
   assert(count == 1);
   compute_ib = ibs[0];
}

static void pending_compute_arenas(uint32_t page)
{
   struct loonggpu_vk_device dev = {.ws = make_submit_ws(), .compute_queue = 1};
   struct loonggpu_winsys *ws = dev.ws;
   assert(!pthread_mutex_init(&dev.submit_lock, NULL));
   ws->info.gpu_page_size = page; ws->va_gpu_base = 0x4000000;
   gem_mmap_hook = cpu_map;
   const uint32_t first = next_sync + 1;
   struct loonggpu_vk_bo *code;
   assert(loonggpu_vk_bo_create(&dev, page, 0, &code) == VK_SUCCESS);
   struct loonggpu_job *jobs[4];
   struct loonggpu_bo *arenas[4];
   void *snapshots[4];
   const uint32_t masks[4] = {0, 5, 15, 10};
   uint8_t kd[LOONGGPU_KD_SIZE] = {0}, table[4][256], push[LCO_ABI_PUSH_CONSTANT_MAX];
   const uint64_t stream_offset = ((12288ull + page - 1) / page) * page;
   const uint64_t tables_offset = stream_offset + 4096;
   struct loonggpu_mcs_dispatch dispatch = {
      .entry = code->gpu_va, .num_sgprs = 32, .num_vgprs = 4,
      .group_size = {1, 1, 1}, .grid_size = {1, 1, 1},
   };
   exec_ib_capture_hook = capture_compute_ib;
   for (unsigned n = 0; n < 4; n++) {
      for (unsigned set = 0; set < 4; set++) memset(table[set], 0x20 + n * 4 + set, 256);
      memset(push, 0x80 + n, sizeof(push));
      struct loonggpu_vk_dispatch_state state = {
         .code = code, .descriptor_tables = table,
         .descriptor_offsets = {0, 256, 512, 768}, .descriptor_bytes = sizeof(table),
         .set_count = 4, .descriptor_set_mask = masks[n],
         .push_constants = push, .push_constant_size = sizeof(push),
         .block_count = {1, 1, 1}, .group_size = {1, 1, 1},
      };
      /* This 2x2 dispatch-base tile crosses the 4 GiB boundary of the
       * absolute scratch offset and leaves a gap between its rows. */
      if (n == 3) {
         state.scratch_size = 128;
         memcpy(state.block_count, (uint32_t[]){256, 16, 1}, sizeof(state.block_count));
         memcpy(state.global_offset, (int64_t[]){3, 15, 8191}, sizeof(state.global_offset));
         dispatch.grid_size[0] = dispatch.grid_size[1] = 2;
      }
      unsigned old_maps = maps, old_id = next_id;
      assert(loonggpu_vk_compute_submit(&dev, kd, sizeof(kd), &dispatch,
                                       NULL, 0, NULL, 0, &state) == VK_SUCCESS);
      assert(maps == old_maps + 1 && next_id == old_id + 1 && !waits);
      jobs[n] = dev.submissions->managed_job;
      assert(jobs[n]->resources->count == 2);
      arenas[n] = NULL;
      for (unsigned v = 0; v < 2; v++) {
         struct loonggpu_bo *bo = jobs[n]->resources->views[v].bo;
         if (bo != code->bo) arenas[n] = bo;
      }
      struct loonggpu_bo *arena = arenas[n];
      assert(arena && !arena->references && arena->resource_references);
      uint64_t va = 0;
      for (struct loonggpu_va *v = ws->vas; v; v = v->next)
         if (v->bo == arena) va = v->addr;
      assert(va && compute_ib.addr == va + stream_offset && !(compute_ib.addr % page));
      assert(compute_ib.size_dw && compute_ib.size_dw * 4 <= 4096);
      for (unsigned set = 0; set < 4; set++) {
         uint64_t address;
         memcpy(&address, (uint8_t *)arena->map + set * LOONGGPU_CS_ROOT_POINTER_STRIDE, 8);
         assert(address == ((masks[n] & (1u << set)) ?
                loonggpu_winsys_gpu_va(ws, va) + tables_offset + set * 256 : 0));
      }
      assert(!memcmp((uint8_t *)arena->map + tables_offset, table, sizeof(table)));
      assert(!memcmp((uint8_t *)arena->map + LOONGGPU_CS_PUSH_CONSTANT_OFFSET, push, sizeof(push)));
      if (n == 3) {
         const uint64_t scratch_offset = tables_offset + sizeof(table);
         const uint64_t first_group = (8191 * 16 + 15) * 256 + 3;
         const uint64_t last_group = (8191 * 16 + 16) * 256 + 4;
         const uint8_t *root = arena->map;
         const uint8_t *kernarg = root + LOONGGPU_CS_IMPLICIT_ARG_OFFSET;
         uint64_t scratch_base;
         memcpy(&scratch_base, root + LOONGGPU_CS_PUSH_CONSTANT_OFFSET +
                LCO_ABI_CS_HIDDEN_OFFSET, sizeof(scratch_base));
         assert(scratch_base == loonggpu_winsys_gpu_va(ws, va) + scratch_offset);
         uint32_t scratch_origin;
         memcpy(&scratch_origin, root + LOONGGPU_CS_PUSH_CONSTANT_OFFSET +
                LCO_ABI_CS_SCRATCH_ORIGIN_OFFSET, sizeof(scratch_origin));
         assert(scratch_origin == first_group * 128);
         assert(last_group * 128 > UINT32_MAX);
         const uint32_t last_byte_offset = (uint32_t)(last_group * 128) - scratch_origin;
         assert(last_byte_offset == (last_group - first_group) * 128);
         assert(arena->size == scratch_offset + (last_group - first_group + 1) * 128);
         assert(!memcmp(kernarg + LOONGGPU_CS_KERNARG_OFF_BLOCK_COUNT,
                        state.block_count, sizeof(state.block_count)));
         assert(!memcmp(kernarg + LOONGGPU_CS_KERNARG_OFF_GLOBAL_OFFSET,
                        state.global_offset, sizeof(state.global_offset)));
      }
      snapshots[n] = malloc(arena->size); assert(snapshots[n]);
      memcpy(snapshots[n], arena->map, arena->size);
      memset(table, 0xfd, sizeof(table)); memset(push, 0xfe, sizeof(push));
      for (unsigned i = 0; i <= n; i++) {
         if (i < n) assert(arenas[i] != arena);
         assert(!memcmp(snapshots[i], arenas[i]->map, arenas[i]->size));
         assert(wait_result(jobs[i], 0) == -ETIME);
      }
   }
   exec_ib_capture_hook = NULL;
   loonggpu_vk_bo_destroy(&dev, code);
   assert(!closes && !unmaps);
   /* Complete just the MAPs first; none may release an EXEC's backing. */
   for (uint32_t h = first; h <= next_sync; h++) {
      bool exec = false;
      for (unsigned n = 0; n < 4; n++) exec |= jobs[n]->done == h;
      if (!exec) { signal_job(h, 1, 0); await_destroy(h); }
   }
   assert(!closes && !unmaps);
   for (unsigned n = 0; n < 4; n++) {
      assert(!memcmp(snapshots[n], arenas[n]->map, arenas[n]->size));
      free(snapshots[n]);
      signal_job(jobs[n]->done, 1, 0);
      assert(!wait_retired_result(jobs[n], 2000000000));
   }
   loonggpu_vk_device_reap(&dev);
   assert(!dev.submissions && !ws->resources && closes == 5);
   loonggpu_winsys_destroy(ws);
   assert(!pthread_mutex_destroy(&dev.submit_lock));
}

static void descriptor_capture(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   /* Non-identity translation distinguishes client tokens from GPU pointers. */
   ws->va_gpu_base = 0x4000000;
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 65536, 0);
   uint64_t va = bind_bo(ws, bo, 0);
   struct loonggpu_vk_bo page = {.va = va, .gpu_va = loonggpu_winsys_gpu_va(ws, va)};
   struct loonggpu_device device = {.descriptor_lock = SIMPLE_MTX_INITIALIZER};
   struct loonggpu_descriptor_pool pool = {.base.device = &device.vk, .null_page = &page, .generation = 3};
   struct loonggpu_descriptor_buffer buffer = {.va = va, .token = loonggpu_winsys_va_token(ws, va)};
   struct loonggpu_descriptor_write write = {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .count = 1, .element_buffers = &buffer};
   /* This resource-capture fixture declares no image slots. */
   struct loonggpu_descriptor_set_layout set_layout = {0};
   struct loonggpu_descriptor_set set = {.layout = &set_layout, .pool = &pool,
      .writes = &write, .write_count = 1};
   struct loonggpu_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(cmd);
   cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE].sets[0] = &set; cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE].pools[0] = &pool;
   cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE].generations[0] = 3;
   cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE].count = 1;
   pool.max_sets = 1; pool.sets = &cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE].sets[0];
   struct loonggpu_submit_views views = {.alloc = vk_default_allocator()};
   assert(loonggpu_submit_add_descriptor_resources(ws, &cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE], &views));
   assert(views.count == 2 && views.data[0].va == va && views.data[0].token);
   assert(views.data[1].access == (LOONGGPU_RESOURCE_ACCESS_READ | LOONGGPU_RESOURCE_ACCESS_WRITE));
   write.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
   views.count = 0;
   assert(loonggpu_submit_add_descriptor_resources(ws, &cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE], &views));
   assert(views.data[1].access == LOONGGPU_RESOURCE_ACCESS_READ);
   struct loonggpu_descriptor_buffer high_buffers[LOONGGPU_DESCRIPTOR_SLOTS] = {0};
   high_buffers[LOONGGPU_DESCRIPTOR_SLOTS - 1] = buffer;
   write.element_buffers = high_buffers; write.count = LOONGGPU_DESCRIPTOR_SLOTS;
   views.count = 0;
   assert(loonggpu_submit_add_descriptor_resources(ws, &cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE], &views));
   assert(views.count == 2 && views.data[1].va == va && views.data[1].access == LOONGGPU_RESOURCE_ACCESS_READ);
   cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE].generations[0] = 2;
   cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE].sets[0] = (void *)(uintptr_t)1; /* stale set must not be dereferenced */
   views.count = 0;
   assert(!loonggpu_submit_add_descriptor_resources(ws, &cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE], &views) && !views.count);
   loonggpu_submit_views_finish(&views);
   free(cmd);
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_winsys_destroy(ws);
}

/* Only capture-vector allocations use this geometric count/stride shape.
 * Other allocations keep their original allocator and are not fault targets. */
struct capture_allocator {
   VkAllocationCallbacks parent;
   unsigned calls, fail_at, count;
   void *live[4];
};
static void *VKAPI_PTR capture_alloc(void *data, size_t size, size_t align,
                                     VkSystemAllocationScope scope)
{
   struct capture_allocator *a = data;
   bool capture = scope == VK_SYSTEM_ALLOCATION_SCOPE_COMMAND &&
      size >= 32 * sizeof(struct loonggpu_resource_view) &&
      size % sizeof(struct loonggpu_resource_view) == 0;
   if (capture && ++a->calls == a->fail_at) return NULL;
   void *p = vk_alloc(&a->parent, size, align, scope);
   if (capture && p) {
      assert(a->count < ARRAY_SIZE(a->live)); a->live[a->count++] = p;
   }
   return p;
}
static void VKAPI_PTR capture_free(void *data, void *p)
{
   struct capture_allocator *a = data;
   for (unsigned i = 0; i < a->count; i++)
      if (a->live[i] == p) { a->live[i] = a->live[--a->count]; break; }
   vk_free(&a->parent, p);
}

static void capture_growth(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t va = bind_bo(ws, bo, 0);
   struct loonggpu_descriptor_buffer buffer = {.va = va, .token = loonggpu_winsys_va_token(ws, va)};
   struct loonggpu_descriptor_buffer handles[LOONGGPU_DESCRIPTOR_SLOTS];
   for (unsigned i = 0; i < ARRAY_SIZE(handles); i++) handles[i] = buffer;
   struct loonggpu_descriptor_write write = {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .count = ARRAY_SIZE(handles), .element_buffers = handles};
   struct loonggpu_vk_bo page = {.va = va};
   struct loonggpu_device device = {.descriptor_lock = SIMPLE_MTX_INITIALIZER};
   struct loonggpu_descriptor_pool pool = {.base.device = &device.vk, .null_page = &page, .generation = 1, .max_sets = 1};
   /* This resource-capture fixture declares no image slots. */
   struct loonggpu_descriptor_set_layout set_layout = {0};
   struct loonggpu_descriptor_set set = {.layout = &set_layout, .pool = &pool,
      .writes = &write, .write_count = 1};
   struct loonggpu_descriptor_set *live_set = &set; pool.sets = &live_set;
   struct loonggpu_descriptor_state state = {.count = 4};
   for (unsigned i = 0; i < 4; i++) {
      state.sets[i] = &set; state.pools[i] = &pool; state.generations[i] = 1;
   }
   /* Capture's storage envelope, not permission to exceed per-stage/pipeline
    * descriptor limits. This helper never builds a shader or GPU dispatch. */
   for (unsigned fail = 0; fail <= 12; fail++) {
      struct capture_allocator a = {.parent = *vk_default_allocator(), .fail_at = fail};
      VkAllocationCallbacks alloc = {.pUserData = &a, .pfnAllocation = capture_alloc, .pfnFree = capture_free};
      struct loonggpu_submit_views views = {.alloc = &alloc};
      bool ok = true;
      for (unsigned draw = 0; draw < 8 && ok; draw++)
         ok = loonggpu_submit_add_descriptor_resources(ws, &state, &views);
      assert(ok == (fail == 0));
      if (fail) {
         assert(a.calls == fail && views.count == (fail == 1 ? 0 : (32u << (fail - 2))));
         assert(loonggpu_submit_views_error(&views) == VK_ERROR_OUT_OF_HOST_MEMORY);
         assert(a.count == (fail != 1));
      } else {
         assert(views.count == 8 * 4 * (LOONGGPU_DESCRIPTOR_SLOTS + 1));
         assert(a.calls == 12 && a.count == 1);
      }
      for (unsigned i = 0; i < views.count; i++) {
         assert(views.data[i].va == va && views.data[i].token == loonggpu_winsys_va_token(ws, va));
         assert(views.data[i].access == (LOONGGPU_RESOURCE_ACCESS_READ |
            (i % (LOONGGPU_DESCRIPTOR_SLOTS + 1) ? LOONGGPU_RESOURCE_ACCESS_WRITE : 0)));
      }
      if (!fail) {
         struct loonggpu_resources *owned = NULL;
         assert(!loonggpu_winsys_resources_acquire(ws, views.data, views.count, &owned));
         assert(owned->count == 1 && owned->views[0].bo == bo &&
                owned->views[0].access == (LOONGGPU_RESOURCE_ACCESS_READ | LOONGGPU_RESOURCE_ACCESS_WRITE));
         loonggpu_submit_views_finish(&views);
         assert(!a.count && owned->views[0].bo == bo);
         assert(!loonggpu_winsys_resources_release(owned));
      } else {
         loonggpu_submit_views_finish(&views); assert(!a.count);
      }
   }
   /* Reject count/byte-size exhaustion without touching or replacing storage. */
   struct loonggpu_submit_views full = {.alloc = vk_default_allocator(), .count = UINT32_MAX, .capacity = UINT32_MAX};
   assert(!loonggpu_submit_add_view(ws, &full, va, LOONGGPU_RESOURCE_ACCESS_READ));
   assert(full.error == VK_ERROR_OUT_OF_HOST_MEMORY && !full.data);
   loonggpu_winsys_bo_destroy(ws, bo); loonggpu_winsys_destroy(ws);
   puts("PASS capture growth: 32800 entries, exact prefixes at 12 OOM boundaries, count overflow, common dedup/access and separate metadata lifetime");
}

static void assert_compute_payloads_live(struct loonggpu_winsys *ws, const uint32_t handles[3])
{
   pthread_mutex_lock(&ws->lock);
   for (unsigned i = 0; i < 3; i++) {
      struct loonggpu_bo *bo = ws->bos;
      while (bo && bo->handle != handles[i]) bo = bo->next;
      assert(bo);
      bool captured = false;
      for (struct loonggpu_resources *r = ws->resources; r; r = r->next)
         for (unsigned v = 0; v < r->count; v++)
            captured |= r->views[v].bo == bo && !r->views[v].binding;
      assert(captured);
   }
   pthread_mutex_unlock(&ws->lock);
}

static struct loonggpu_winsys *push_observe_ws;
static const uint32_t recorded_compute_push[4] = {0x72656331, 0x72656332, 0x72656333, 0x72656334};
static unsigned push_observed;
static void observe_compute_push(uint32_t queue, uint32_t ib_count)
{
   if (!ib_count) return;
   assert(queue == 2 && ib_count == 1 && push_observe_ws);
   unsigned found = 0;
   pthread_mutex_lock(&push_observe_ws->lock);
   for (struct loonggpu_bo *bo = push_observe_ws->bos; bo; bo = bo->next) {
      if (!bo->map || bo->size < LOONGGPU_CS_PUSH_CONSTANT_OFFSET + 128)
         continue;
      const uint8_t *push = (const uint8_t *)bo->map + LOONGGPU_CS_PUSH_CONSTANT_OFFSET;
      if (memcmp(push, recorded_compute_push, sizeof(recorded_compute_push)))
         continue;
      for (unsigned i = sizeof(recorded_compute_push); i < 128; i++) assert(!push[i]);
      bool captured = false;
      for (struct loonggpu_resources *r = push_observe_ws->resources; r; r = r->next)
         for (unsigned i = 0; i < r->count; i++)
            captured |= r->views[i].bo == bo && !r->views[i].binding;
      assert(captured); found++;
   }
   pthread_mutex_unlock(&push_observe_ws->lock);
   assert(found == 1); push_observed++;
}

static void *VKAPI_PTR reject_cpu_tables(void *data, size_t size, size_t align,
                                         VkSystemAllocationScope scope)
{
   (void)data;
   assert(align == 8 && scope == VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   /* The CPU-side packed table block of this fixture is one slot wide, and it
    * is the first allocation the compute submit path makes for it. */
   if (size == LOONG_DESCRIPTOR_SLOT_SIZE)
      return NULL;
   return vk_alloc(vk_default_allocator(), size, align, scope);
}

static void queue_compute(unsigned mode)
{
   bool dynamic = mode == 1;
   struct loonggpu_instance instance = {0};
   VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
   struct vk_instance_extension_table exts = {0};
   struct vk_instance_dispatch_table idisp = {0};
   assert(vk_instance_init(&instance.vk, &exts, &idisp, &ici, vk_default_allocator()) == VK_SUCCESS);
   (void)vk_instance_to_handle(&instance.vk);
   struct loonggpu_physical_device physical = {0};
   physical.vk.instance = &instance.vk;
   struct loonggpu_vk_device core = {.ws = make_submit_ws(), .compute_queue = 2};
   assert(!pthread_mutex_init(&core.submit_lock, NULL));
   struct loonggpu_device *device = calloc(1, sizeof(*device));
   assert(device);
   device->vk.physical = &physical.vk; device->core = &core;
   device->vk.alloc = instance.vk.alloc;
   device->vk.command_buffer_ops = &loonggpu_cmd_buffer_ops;
   vk_object_base_init(&device->vk, &device->vk.base, VK_OBJECT_TYPE_DEVICE);
   struct vk_command_pool command_pool;
   VkCommandPoolCreateInfo command_pool_info = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
   assert(vk_command_pool_init(&device->vk, &command_pool, &command_pool_info, NULL) == VK_SUCCESS);
   struct vk_command_buffer *vk_cmd;
   assert(loonggpu_cmd_buffer_ops.create(&command_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, &vk_cmd) == VK_SUCCESS);
   struct loonggpu_cmd_buffer *cmd = container_of(vk_cmd, struct loonggpu_cmd_buffer, vk);
   struct loonggpu_queue queue = {0};
   vk_object_base_init(&device->vk, &queue.vk.base, VK_OBJECT_TYPE_QUEUE);
   assert(!loonggpu_winsys_syncobj_create(core.ws, &queue.serial));
   struct loonggpu_winsys *ws = core.ws;
   ws->va_gpu_base = 0x4000000;
   gem_mmap_hook = cpu_map;
   uint32_t first = next_sync + 1;
   struct loonggpu_vk_bo *code, *data;
   assert(loonggpu_vk_bo_create(&core, 16384, 0, &code) == VK_SUCCESS);
   assert(loonggpu_vk_bo_create(&core, 16384, 0, &data) == VK_SUCCESS);
   VkDevice handle = loonggpu_device_to_handle(device);
   VkDescriptorPool pool_handle;
   VkDescriptorPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1,
      .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
   };
   assert(loonggpu_CreateDescriptorPool(handle, &pool_info, NULL, &pool_handle) == VK_SUCCESS);
   struct loonggpu_descriptor_pool *pool = loonggpu_descriptor_pool_from_handle(pool_handle);
   VkDescriptorSet empty;
   assert(allocate_empty_set(handle, pool_handle, &empty) == VK_SUCCESS);
   assert(loonggpu_FreeDescriptorSets(handle, pool_handle, 1, &empty) == VK_SUCCESS);
   struct loonggpu_descriptor_buffer buffer = {
      .va = data->va, .token = loonggpu_winsys_va_token(ws, data->va), .size = data->size,
   };
   struct loonggpu_descriptor_write write = {
      .type = dynamic ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .dynamic = dynamic, .count = 1,
      .element_buffers = &buffer,
      .elements = (struct loong_buffer_descriptor[]){{.address = data->gpu_va, .size = 256, .stride = 4}},
      .element_offsets = (uint64_t[]){0},
      .element_ranges = (uint64_t[]){256},
   };
   struct loonggpu_descriptor_set_layout set_layout = {.slot_count = 1};
   struct loonggpu_descriptor_image_write image_writes[1] = {0};
   struct loonggpu_descriptor_set set = {.layout = &set_layout, .pool = pool, .table = pool->table_map, .writes = &write,
      .write_count = 1, .slot_count = 1, .image_writes = image_writes};
   struct loonggpu_vk_compute_pipeline compute = {
      .code = code, .entry = code->gpu_va, .num_sgprs = 32, .num_vgprs = 4,
   };
   struct loonggpu_pipeline pipeline = {.compute = &compute};
   pool->sets[0] = &set;
   cmd->bound_pipeline[VK_PIPELINE_BIND_POINT_COMPUTE] = &pipeline;
   pipeline.local_size[0] = pipeline.local_size[1] = pipeline.local_size[2] = 1;
   VkPushConstantRange ranges[] = {{VK_SHADER_STAGE_COMPUTE_BIT,0,16},
      {VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,0,16}};
   VkPipelineLayout layouts[2];
   for (unsigned i = 0; i < 2; i++) {
      VkPipelineLayoutCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .pushConstantRangeCount = 1, .pPushConstantRanges = &ranges[i]};
      assert(loonggpu_CreatePipelineLayout(handle, &ci, NULL, &layouts[i]) == VK_SUCCESS);
   }
   VkCommandBuffer command = loonggpu_cmd_buffer_to_handle(cmd);
   loonggpu_CmdPushConstants(command, layouts[0], VK_SHADER_STAGE_COMPUTE_BIT,
                             0, sizeof(recorded_compute_push), recorded_compute_push);
   cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE].count = 1; cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE].sets[0] = &set;
   cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE].pools[0] = pool; cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE].generations[0] = pool->generation;
   cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE].dynamic_counts[0] = dynamic;
   cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE].dynamic_offsets[0][0] = 4;
   loonggpu_CmdDispatch(command, 1, 1, 1);
   const uint32_t later[4] = {0x6c617465, 2, 3, 4};
   loonggpu_CmdPushConstants(command, layouts[0], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(later), later);
   loonggpu_CmdPushConstants(command, layouts[1], ranges[1].stageFlags, 0, sizeof(later), later);
   for (unsigned i = 0; i < 2; i++) loonggpu_DestroyPipelineLayout(handle, layouts[i], NULL);
   struct vk_queue_submit info = {.command_buffer_count = 1, .command_buffers = &vk_cmd};
   /* Fail the new CPU packing allocation before any MAP/EXEC or serial
    * publication, then retry the same immutable dispatch normally. */
   const VkAllocationCallbacks saved_alloc = device->vk.alloc;
   unsigned saved_execs = exec_calls, saved_maps = maps, saved_ids = next_id;
   uint64_t invocations = 17;
   device->vk.alloc.pfnAllocation = reject_cpu_tables;
   struct drm_loonggpu_sync inputs[DRM_LOONGGPU_MAX_SYNC_INPUTS];
   assert(loonggpu_queue_compute(&queue, &info, &cmd->commands->dispatch, inputs, 0, &invocations) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(invocations == 17);
   assert(!core.submissions && !queue.serial_point && exec_calls == saved_execs &&
          maps == saved_maps && next_id == saved_ids);
   device->vk.alloc = saved_alloc;
   struct capture_allocator capture = {.parent = saved_alloc, .fail_at = 1};
   device->vk.alloc.pUserData = &capture;
   device->vk.alloc.pfnAllocation = capture_alloc; device->vk.alloc.pfnFree = capture_free;
   assert(loonggpu_queue_compute(&queue, &info, &cmd->commands->dispatch, inputs, 0, &invocations) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(invocations == 17);
   assert(capture.calls == 1 && !capture.count && !core.submissions && !queue.serial_point &&
          exec_calls == saved_execs && maps == saved_maps && next_id == saved_ids);
   device->vk.alloc = saved_alloc;
   push_observe_ws = ws; push_observed = 0; exec_capture_hook = observe_compute_push;
   assert(loonggpu_queue_submit(&queue.vk, &info) == VK_SUCCESS);
   exec_capture_hook = NULL; push_observe_ws = NULL; assert(push_observed == 1);
   struct loonggpu_job *join = core.submissions->managed_job;
   struct loonggpu_job *job = core.submissions->next->managed_job;
   assert(job && job->resources->count == 4);
   uint32_t payload_handles[] = {code->bo->handle, data->bo->handle, pool->null_page->bo->handle};
   bool writable = false;
   for (unsigned i = 0; i < job->resources->count; i++)
      if (job->resources->views[i].bo == data->bo)
         writable = job->resources->views[i].access & LOONGGPU_RESOURCE_ACCESS_WRITE;
   assert(writable && exec_input_count == 1 && !waits);
   assert(captured_exec_inputs[0].handle == queue.serial &&
          captured_exec_inputs[0].point == 1 && queue.serial_point == 2);
   loonggpu_vk_bo_destroy(&core, code);
   loonggpu_vk_bo_destroy(&core, data);
   pool->sets[0] = NULL;
   loonggpu_DestroyDescriptorPool(handle, pool_handle, NULL);
   drain_maps(first, job->done - 1);
   /* Source table is CPU-only now and may retire; all GPU-read payloads
    * must remain captured and owned until the exact EXEC retires. */
   assert(!closes && !unmaps);
   assert_compute_payloads_live(ws, payload_handles);
   if (mode == 3) {
      loonggpu_vk_device_discard_submissions(&core);
      assert(!core.submissions && ws->resources && !closes && !unmaps);
      assert_compute_payloads_live(ws, payload_handles);
   } else {
      if (mode == 2) {
         pthread_mutex_lock(&gate);
         hold_wait = true; wait_entered = false;
         pthread_mutex_unlock(&gate);
      }
      signal_job(job->done, 1, 0);
      signal_job(join->done, 1, 0);
      if (mode == 2) {
         struct timespec deadline;
         assert(!clock_gettime(CLOCK_REALTIME, &deadline)); deadline.tv_sec += 2;
         pthread_mutex_lock(&gate);
         while (!wait_entered)
            assert(!pthread_cond_timedwait(&changed, &gate, &deadline));
         pthread_mutex_unlock(&gate);
         loonggpu_vk_device_reap(&core);
         bool tracked = false;
         for (struct loonggpu_vk_submission *s = core.submissions; s; s = s->next)
            tracked |= s->managed_job == job;
         assert(tracked);
         assert(wait_retired_result(job, 0) == -ETIME);
         pthread_mutex_lock(&gate);
         hold_wait = false; pthread_cond_broadcast(&changed);
         pthread_mutex_unlock(&gate);
      }
      assert(!wait_retired_result(job, 2000000000));
      loonggpu_vk_device_wait_all(&core);
      /* The accepted dispatch left its arena pooled on the queue. */
      for (unsigned a = 0; a < LOONGGPU_COMPUTE_ARENA_SLOTS; ++a) {
         loonggpu_vk_bo_destroy(&core, queue.compute_arena[a]);
         queue.compute_arena[a] = NULL;
      }
      /* The idle worker closes the code, data, null page and dispatch arena. */
      drain_idle_retirement(ws);
      assert(!core.submissions && !ws->resources && closes == 4);
   }
   loonggpu_winsys_syncobj_destroy(ws, queue.serial);
   loonggpu_winsys_destroy(ws);
   vk_object_base_finish(&queue.vk.base);
   loonggpu_cmd_buffer_ops.destroy(&cmd->vk);
   vk_command_pool_finish(&command_pool);
   vk_object_base_finish(&device->vk.base);
   assert(!pthread_mutex_destroy(&core.submit_lock));
   free(device);
   vk_instance_finish(&instance.vk);
}

#ifdef LOONGGPU_TEST_NATIVE_QUEUE
int compute_fixture_main(void);
int compute_fixture_main(void)
#else
int main(void)
#endif
{
   alarm(40);
   unsetenv("LOONGVK_VA_OFFSET");
   for (unsigned tables = 0; tables < 2; tables++) {
      for (unsigned failure = 0; failure < 19; failure++)
         compute_case(failure, tables, false);
      compute_case(0, tables, true);
   }
   pending_compute_arenas(16384);
   pending_compute_arenas(65536);
   descriptor_capture();
   capture_growth();
   for (unsigned mode = 0; mode < 4; mode++) queue_compute(mode);
   for (uint32_t h = 1001; h <= next_sync; h++) assert(!syncs[h].alive);
   puts("PASS: 40 managed compute lifecycle/layout cases, two four-pending arena/page-size matrices, descriptor capture and 4 actual driver-submit/retirement/teardown cases");
   return 0;
}
