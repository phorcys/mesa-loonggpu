/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Mock winsys callbacks (see loong_test_mock.h for the contract). */

#include "loong_test_mock.h"

#include "loong_batch.h"
#include "loong_context.h"
#include "loong_shader_cache.h"
#include "loong_screen.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

unsigned loong_test_failures;

/* Deny-all cache ops: a test binary that installs these on the screen runs
 * with the persistent variant cache disabled, so its counters never depend on
 * whatever is in the developer's ~/.cache/mesa_shader_cache. */
static void *
mock_cache_deny_get(void *data, const uint8_t *key, size_t *size)
{
   (void)data;
   (void)key;
   (void)size;
   return NULL;
}

static void
mock_cache_deny_put(void *data, const uint8_t *key, const void *blob,
                    size_t size)
{
   (void)data;
   (void)key;
   (void)blob;
   (void)size;
}

const struct loong_shader_cache_ops loong_test_deny_cache_ops = {
   .data = NULL,
   .get = mock_cache_deny_get,
   .put = mock_cache_deny_put,
};

/* Screen + context on top of the mock, for a test binary that needs the
 * context-driven path but not the monolith. */
/* Flush the accumulated batch and wait for it: the state a test wants before
 * asserting on counters, with the mock's fence signalling the submission. */
void
loong_test_flush_batch(struct pipe_context *ctx)
{
   ctx->flush(ctx, NULL, 0);
   loong_batch_wait_all(loong_context(ctx));
}

bool
loong_test_env_init(struct loong_test_env *env)
{
   mock_winsys_init(&env->mock);
   env->screen = loong_screen_create(&env->mock.base);
   if (!env->screen)
      return false;
   env->ctx = env->screen->context_create(env->screen, NULL, 0);
   return env->ctx != NULL;
}

void
loong_test_env_fini(struct loong_test_env *env)
{
   if (env->ctx) {
      env->ctx->destroy(env->ctx);
      env->ctx = NULL;
   }
   if (env->screen) {
      env->screen->destroy(env->screen);
      env->screen = NULL;
   }
}

int
mock_fixed_bo_get(struct loong_winsys *ws_base, uint64_t address,
                  uint64_t size, uint64_t alignment,
                  struct loong_bo **out_bo, struct loong_va **out_va,
                  simple_mtx_t **out_lock, bool *created)
{
   struct mock_winsys *ws = (struct mock_winsys *)ws_base;
   if (out_bo)
      *out_bo = NULL;
   if (out_va)
      *out_va = NULL;
   if (out_lock)
      *out_lock = NULL;
   if (created)
      *created = false;
   if (!ws || !ws->fixed_registry || !out_bo || !out_va)
      return -EINVAL;

   struct mock_fixed_registry *reg = ws->fixed_registry;
   simple_mtx_lock(&reg->lock);
   for (struct mock_fixed *e = reg->list; e; e = e->next) {
      if (e->address != address || e->size < size)
         continue;
      e->refs++;
      *out_bo = (struct loong_bo *)e->bo;
      *out_va = (struct loong_va *)e->va;
      if (out_lock)
         *out_lock = &e->lock;
      simple_mtx_unlock(&reg->lock);
      return 0;
   }
   simple_mtx_unlock(&reg->lock);

   struct mock_fixed *e = calloc(1, sizeof(*e));
   struct loong_bo *bo = NULL;
   struct loong_va *va = NULL;
   if (!e)
      return -ENOMEM;
   if (ws->base.bo_create(ws_base, size, alignment, LOONG_BO_DOMAIN_GTT,
                          LOONG_BO_CPU_ACCESS, &bo) ||
       ws->base.va_alloc_fixed(ws_base, size, alignment, address, &va) ||
       ws->base.bo_va_map(bo, 0, size, va,
                          LOONG_VA_READ | LOONG_VA_WRITE | LOONG_VA_EXECUTE)) {
      if (va)
         ws->base.va_free(va);
      if (bo)
         ws->base.bo_destroy(bo);
      free(e);
      return -ENOMEM;
   }
   simple_mtx_init(&e->lock, mtx_plain);
   e->address = address;
   e->size = size;
   e->bo = (struct mock_bo *)bo;
   e->va = (struct mock_va *)va;
   e->refs = 1;
   simple_mtx_lock(&reg->lock);
   for (struct mock_fixed *o = reg->list; o; o = o->next) {
      if (o->address != address || o->size < size)
         continue;
      o->refs++;
      *out_bo = (struct loong_bo *)o->bo;
      *out_va = (struct loong_va *)o->va;
      if (out_lock)
         *out_lock = &o->lock;
      simple_mtx_unlock(&reg->lock);
      ws->base.bo_va_unmap(bo, 0, size, va);
      ws->base.va_free(va);
      ws->base.bo_destroy(bo);
      simple_mtx_destroy(&e->lock);
      free(e);
      return 0;
   }
   e->next = reg->list;
   reg->list = e;
   simple_mtx_unlock(&reg->lock);

   *out_bo = bo;
   *out_va = va;
   if (out_lock)
      *out_lock = &e->lock;
   if (created)
      *created = true;
   return 0;
}

void
mock_fixed_bo_put(struct loong_winsys *ws_base, uint64_t address)
{
   struct mock_winsys *ws = (struct mock_winsys *)ws_base;
   if (!ws || !ws->fixed_registry)
      return;
   struct mock_fixed_registry *reg = ws->fixed_registry;
   struct mock_fixed **link = &reg->list;
   struct mock_fixed *e = NULL;
   simple_mtx_lock(&reg->lock);
   for (; *link; link = &(*link)->next) {
      if ((*link)->address == address) {
         e = *link;
         break;
      }
   }
   if (!e || --e->refs) {
      simple_mtx_unlock(&reg->lock);
      return;
   }
   *link = e->next;
   simple_mtx_unlock(&reg->lock);
   ws->base.bo_va_unmap((struct loong_bo *)e->bo, 0, e->size,
                        (struct loong_va *)e->va);
   ws->base.va_free((struct loong_va *)e->va);
   ws->base.bo_destroy((struct loong_bo *)e->bo);
   simple_mtx_destroy(&e->lock);
   free(e);
}

static void
mock_winsys_destroy(struct loong_winsys *ws)
{
   ((struct mock_winsys *)ws)->destroys++;
}

static int
mock_winsys_get_fd(struct loong_winsys *ws)
{
   return -1;
}

static const struct loong_winsys_info *
mock_winsys_get_info(struct loong_winsys *ws)
{
   return &((struct mock_winsys *)ws)->info;
}

static int
mock_bo_create(struct loong_winsys *ws_base, uint64_t size,
               uint64_t alignment, enum loong_bo_domain domain,
               unsigned flags, struct loong_bo **out)
{
   struct mock_winsys *ws = (struct mock_winsys *)ws_base;
   *out = NULL;
   if (ws->fail_bo_create)
      return -ENOMEM;

   struct mock_bo *bo = calloc(1, sizeof(*bo));
   if (!bo)
      return -ENOMEM;
   struct mock_bo_storage *storage = calloc(1, sizeof(*storage));
   if (!storage) {
      free(bo);
      return -ENOMEM;
   }
   storage->bo = bo;
   storage->data = calloc(1, size);
   if (!storage->data) {
      free(storage);
      free(bo);
      return -ENOMEM;
   }
   storage->size = size;
   storage->references = 1;
   storage->handle = ++ws->next_bo_handle;
   storage->next = ws->storages;
   ws->storages = storage;
   bo->ws = ws;
   bo->storage = storage;
   bo->size = size;
   bo->alignment = alignment;
   bo->data = storage->data;
   ws->bo_creates++;
   ws->bo_alignment = alignment;
   ws->bo_domain = domain;
   ws->bo_flags = flags;
   *out = (struct loong_bo *)bo;
   return 0;
}

struct mock_bo_storage *
mock_find_storage(struct mock_winsys *ws, uint32_t handle)
{
   for (struct mock_bo_storage *storage = ws->storages; storage;
        storage = storage->next) {
      if (storage->handle == handle)
         return storage;
   }
   return NULL;
}

static int
mock_bo_import(struct loong_winsys *ws_base,
               enum loong_bo_handle_type type, uint32_t handle,
               struct loong_bo **out, uint64_t *size)
{
   struct mock_winsys *ws = (struct mock_winsys *)ws_base;
   if (!out || (type != LOONG_BO_HANDLE_SHARED &&
                type != LOONG_BO_HANDLE_FD))
      return -EINVAL;
   *out = NULL;
   if (size)
      *size = 0;
   if (ws->fail_bo_import)
      return -EIO;
   struct mock_bo_storage *storage = mock_find_storage(ws, handle);
   if (!storage)
      return -ENOENT;

   struct mock_bo *bo = calloc(1, sizeof(*bo));
   if (!bo)
      return -ENOMEM;
   storage->references++;
   bo->ws = ws;
   bo->storage = storage;
   bo->size = storage->size;
   bo->data = storage->data;
   ws->bo_creates++;
   ws->bo_imports++;
   *out = (struct loong_bo *)bo;
   if (size)
      *size = bo->size;
   return 0;
}

static int
mock_bo_export(struct loong_bo *bo_base, enum loong_bo_handle_type type,
               uint32_t *handle)
{
   if (!bo_base || !handle ||
       (type != LOONG_BO_HANDLE_SHARED && type != LOONG_BO_HANDLE_FD))
      return -EINVAL;
   struct mock_bo *bo = (struct mock_bo *)bo_base;
   *handle = 0;
   if (bo->ws->fail_bo_export)
      return -EIO;
   bo->ws->bo_exports++;
   *handle = bo->storage->handle;
   return 0;
}

static int
mock_bo_map(struct loong_bo *bo_base, void **map)
{
   struct mock_bo *bo = (struct mock_bo *)bo_base;
   *map = NULL;
   if (bo->ws->fail_bo_map)
      return -EIO;
   bo->map_count++;
   bo->ws->bo_maps++;
   if (bo->ws->null_bo_map)
      return 0;
   *map = bo->data;
   return 0;
}

static int
mock_bo_unmap(struct loong_bo *bo_base)
{
   struct mock_bo *bo = (struct mock_bo *)bo_base;
   if (!bo->map_count)
      return -1;
   bo->map_count--;
   bo->ws->bo_unmaps++;
   return 0;
}

static uint64_t
mock_bo_get_size(struct loong_bo *bo)
{
   return ((struct mock_bo *)bo)->size;
}

static uint64_t
mock_bo_get_id(struct loong_bo *bo)
{
   return (uint64_t)(uintptr_t)((struct mock_bo *)bo)->storage;
}

static void
mock_bo_destroy(struct loong_bo *bo_base)
{
   struct mock_bo *bo = (struct mock_bo *)bo_base;
   if (bo->map_count)
      fprintf(stderr, "DBG destroy mapped bo=%p size=%zu maps=%u\n",
              (void*)bo, (size_t)bo->size, bo->map_count);
   CHECK(bo->map_count == 0, "destroy only unmapped BOs");
   bo->ws->bo_destroys++;
   struct mock_bo_storage *storage = bo->storage;
   if (!--storage->references) {
      struct mock_bo_storage **link = &bo->ws->storages;
      while (*link != storage)
         link = &(*link)->next;
      *link = storage->next;
      free(storage->data);
      free(storage);
   }
   free(bo);
}

static int
mock_va_alloc(struct loong_winsys *ws_base, uint64_t size,
              uint64_t alignment, struct loong_va **out, uint64_t *address)
{
   struct mock_winsys *ws = (struct mock_winsys *)ws_base;
   *out = NULL;
   *address = 0;
   if (ws->fail_va_alloc)
      return -ENOMEM;

   struct mock_va *va = calloc(1, sizeof(*va));
   if (!va)
      return -ENOMEM;
   va->ws = ws;
   va->size = size;
   va->alignment = alignment;
   va->address = (ws->next_gpu_va + alignment - 1) & ~(alignment - 1);
   ws->next_gpu_va = va->address + size;
   ws->va_allocs++;
   *address = va->address;
   *out = (struct loong_va *)va;
   return 0;
}

static int
mock_va_alloc_fixed(struct loong_winsys *ws_base, uint64_t size,
                    uint64_t alignment, uint64_t address,
                    struct loong_va **out)
{
   struct mock_winsys *ws = (struct mock_winsys *)ws_base;
   *out = NULL;
   if (ws->fail_va_alloc)
      return -ENOMEM;
   if (!size || !alignment || (alignment & (alignment - 1)) ||
       (address & (alignment - 1)))
      return -EINVAL;

   struct mock_va *va = calloc(1, sizeof(*va));
   if (!va)
      return -ENOMEM;
   va->ws = ws;
   va->size = size;
   va->alignment = alignment;
   va->address = address;
   ws->last_fixed_va = address;
   ws->va_allocs++;
   ws->va_fixed_allocs++;
   *out = (struct loong_va *)va;
   return 0;
}

static int
mock_va_free(struct loong_va *va_base)
{
   struct mock_va *va = (struct mock_va *)va_base;
   if (!va || va->mapped_bo)
      return -EBUSY;
   va->ws->va_frees++;
   free(va);
   return 0;
}

static int
mock_bo_va_map(struct loong_bo *bo_base, uint64_t offset, uint64_t size,
               struct loong_va *va_base, unsigned access)
{
   struct mock_bo *bo = (struct mock_bo *)bo_base;
   struct mock_va *va = (struct mock_va *)va_base;
   if (bo->ws->fail_va_map)
      return -EIO;
   if (!va || bo->ws != va->ws || va->mapped_bo || offset > bo->size ||
       size > bo->size - offset || size > va->size)
      return -EINVAL;

   va->mapped_bo = bo;
   bo->gpu_address = va->address;
   bo->ws->va_maps++;
   bo->ws->va_access = access;
   return 0;
}

static int
mock_bo_va_unmap(struct loong_bo *bo_base, uint64_t offset, uint64_t size,
                 struct loong_va *va_base)
{
   struct mock_bo *bo = (struct mock_bo *)bo_base;
   struct mock_va *va = (struct mock_va *)va_base;
   if (!va || va->mapped_bo != bo || offset != 0 || size != va->size)
      return -EINVAL;

   va->mapped_bo = NULL;
   bo->gpu_address = 0;
   bo->ws->va_unmaps++;
   return 0;
}

static int
mock_cs_context_create(struct loong_winsys *ws_base,
                       struct loong_cs_context **out)
{
   struct mock_winsys *ws = (struct mock_winsys *)ws_base;
   *out = NULL;
   if (ws->fail_cs_create)
      return -ENOMEM;

   struct mock_cs_context *context = calloc(1, sizeof(*context));
   if (!context)
      return -ENOMEM;
   context->ws = ws;
   context->epoch = ws->reset_epoch;
   ws->cs_creates++;
   *out = (struct loong_cs_context *)context;
   return 0;
}

static int
mock_cs_context_destroy(struct loong_cs_context *context_base)
{
   struct mock_cs_context *context = (struct mock_cs_context *)context_base;
   if (!context)
      return -EINVAL;
   context->ws->cs_destroys++;
   free(context);
   return 0;
}

static int
mock_cs_context_query_reset(struct loong_cs_context *context_base,
                            uint32_t *state, uint32_t *hangs)
{
   if (state)
      *state = 0;
   if (hangs)
      *hangs = 0;
   struct mock_cs_context *context = (struct mock_cs_context *)context_base;
   if (!context)
      return -EINVAL;
   context->ws->reset_queries++;
   if (context->ws->fail_reset_query)
      return -EIO;
   if (state)
      *state = context->ws->reset_state;
   if (hangs)
      *hangs = context->ws->reset_hangs;
   if (context->ws->reset_state || context->ws->reset_hangs)
      context->ws->reset_epoch++;
   context->ws->reset_state = 0;
   context->ws->reset_hangs = 0;
   return 0;
}

static int
mock_cs_submit(struct loong_cs_context *context_base,
               const struct loong_cs_submit *submit,
               struct loong_fence **out)
{
   struct mock_cs_context *context = (struct mock_cs_context *)context_base;
   if (out)
      *out = NULL;
   if (!context || !submit || !out || !submit->resources)
      return -EINVAL;
   if (context->ws->fail_submit)
      return -EIO;
   struct mock_fence *fence = calloc(1, sizeof(*fence));
   if (!fence)
      return -ENOMEM;
   fence->ws = context->ws;
   fence->epoch = context->epoch;
   fence->references = 1;
   fence->signaled = context->ws->fence_signaled;
   context->ws->submits++;
   context->ws->last_ib_address = submit->ib_address;
   context->ws->last_ib_size = submit->ib_size;
   struct mock_bo_list *resources = (struct mock_bo_list *)submit->resources;
   context->ws->last_residency_count = resources->count;
   context->ws->last_resident_bo =
      resources->count ? resources->bos[resources->count - 1] : NULL;
   /* Capture the bytes the command processor was told to fetch.  The IB is an
    * address and a length into some BO, and it does not have to start at that
    * BO's base: the driver's command memory is a bump arena, so a submission
    * may begin anywhere inside a chunk.  Resolving the address to the BO that
    * contains it is what the kernel does with a page table; the mock does it
    * with a range scan. */
   for (struct mock_bo_storage *st = context->ws->storages; st;
        st = st->next) {
      if (!st->bo || submit->ib_address < st->bo->gpu_address)
         continue;
      const uint64_t offset = submit->ib_address - st->bo->gpu_address;
      if (offset + submit->ib_size > st->size)
         continue;
      if (submit->ib_size <= sizeof(context->ws->last_ib))
         memcpy(context->ws->last_ib, st->bo->data + offset, submit->ib_size);
      break;
   }
   *out = (struct loong_fence *)fence;
   return 0;
}

static void
mock_fence_reference(struct loong_fence **dst_base,
                     struct loong_fence *src_base)
{
   struct mock_fence *dst = (struct mock_fence *)*dst_base;
   struct mock_fence *src = (struct mock_fence *)src_base;
   if (dst == src)
      return;
   if (src)
      src->references++;
   if (dst && !--dst->references)
      free(dst);
   *dst_base = src_base;
}

static int
mock_fence_wait(struct loong_fence *fence_base, uint64_t timeout_ns,
                bool *signaled)
{
   struct mock_fence *fence = (struct mock_fence *)fence_base;
   if (!fence || !signaled)
      return -EINVAL;
   fence->ws->fence_waits++;
   if (timeout_ns)
      fence->ws->fence_blocking_waits++;
   fence->ws->last_fence_timeout = timeout_ns;
   if (!fence->signaled && timeout_ns && fence->ws->fence_signal_on_wait)
      fence->signaled = true;
   *signaled = fence->signaled;
   return 0;
}

static int
mock_fence_query(struct loong_fence *fence_base, uint64_t timeout_ns,
                  struct loong_result *result)
{
   if (!fence_base || !result) return -EINVAL;
   struct mock_fence *fence = (struct mock_fence *)fence_base;
   bool done = false;
   int ret = mock_fence_wait(fence_base, timeout_ns, &done);
   *result = (struct loong_result){.state = LOONG_RESULT_PENDING};
   if (ret) return ret;
   if (fence->epoch < fence->ws->reset_epoch) {
      result->state = LOONG_RESULT_FAILED;
      result->error = -ECANCELED;
      result->reclaim_safe = fence->ws->reclaim_safe;
   } else if (done) {
      result->state = LOONG_RESULT_SUCCESS;
      result->reclaim_safe = fence->ws->reclaim_safe;
   }
   return 0;
}

static int
mock_fence_export_fd(struct loong_fence *fence,
                     enum loong_fence_fd_type type, int *fd)
{
   if (fd)
      *fd = -1;
   return -ENOTSUP;
}

static int
mock_fence_import_fd(struct loong_winsys *ws, int fd,
                     enum loong_fence_fd_type type,
                     struct loong_fence **fence)
{
   if (fence)
      *fence = NULL;
   return -ENOTSUP;
}

static int
mock_bo_list_create(struct loong_winsys *ws_base, uint32_t count,
                    struct loong_bo *const *bos,
                    const uint8_t *priorities,
                    struct loong_bo_list **out)
{
   struct mock_winsys *ws = (struct mock_winsys *)ws_base;
   (void)priorities;
   *out = NULL;
   if (ws->fail_bo_list_create)
      return -EIO;
   if (!count || count > ARRAY_SIZE(((struct mock_bo_list *)0)->bos) ||
       !bos)
      return -EINVAL;
   for (uint32_t i = 0; i < count; i++) {
      if (!bos[i])
         return -EINVAL;
   }

   struct mock_bo_list *list = calloc(1, sizeof(*list));
   if (!list)
      return -ENOMEM;
   list->ws = ws;
   list->count = count;
   for (uint32_t i = 0; i < count; i++)
      list->bos[i] = (struct mock_bo *)bos[i];
   ws->bo_list_creates++;
   *out = (struct loong_bo_list *)list;
   return 0;
}

static int
mock_bo_list_destroy(struct loong_bo_list *list_base)
{
   struct mock_bo_list *list = (struct mock_bo_list *)list_base;
   if (!list)
      return -EINVAL;
   list->ws->bo_list_destroys++;
   free(list);
   return 0;
}

static int
mock_bo_list_update(struct loong_bo_list *list_base, uint32_t count,
                    struct loong_bo *const *bos, const uint8_t *priorities)
{
   struct mock_bo_list *list = (struct mock_bo_list *)list_base;
   if (!list || !count || !bos)
      return -EINVAL;
   (void)priorities;
   if (count > ARRAY_SIZE(list->bos))
      return -EINVAL;
   for (uint32_t i = 0; i < count; i++) {
      if (!bos[i])
         return -EINVAL;
      list->bos[i] = (struct mock_bo *)bos[i];
   }
   list->count = count;
   list->ws->bo_list_updates++;
   return 0;
}

void
mock_winsys_init(struct mock_winsys *ws)
{
   *ws = (struct mock_winsys){
      .base = {
         .destroy = mock_winsys_destroy,
         .get_fd = mock_winsys_get_fd,
         .get_info = mock_winsys_get_info,
         .bo_create = mock_bo_create,
         .bo_import = mock_bo_import,
         .bo_export = mock_bo_export,
         .bo_map = mock_bo_map,
         .bo_unmap = mock_bo_unmap,
         .bo_get_size = mock_bo_get_size,
         .bo_get_id = mock_bo_get_id,
         .bo_destroy = mock_bo_destroy,
         .va_alloc = mock_va_alloc,
         .va_alloc_fixed = mock_va_alloc_fixed,
         .va_free = mock_va_free,
         .bo_va_map = mock_bo_va_map,
         .bo_va_unmap = mock_bo_va_unmap,
         .cs_context_create = mock_cs_context_create,
         .cs_context_destroy = mock_cs_context_destroy,
         .cs_context_query_reset = mock_cs_context_query_reset,
         .cs_submit = mock_cs_submit,
         .bo_list_create = mock_bo_list_create,
         .bo_list_update = mock_bo_list_update,
         .bo_list_destroy = mock_bo_list_destroy,
         .fence_reference = mock_fence_reference,
         .fence_wait = mock_fence_wait,
         .fence_query = mock_fence_query,
         .fence_export_fd = mock_fence_export_fd,
         .fence_import_fd = mock_fence_import_fd,
      },
      .info = {
         .name = "LG200 mock winsys",
         .device_id = 0x7a35,
         .min_alignment = 4096,
      },
      .next_gpu_va = UINT64_C(0x100000000),
      .fence_signaled = true,
      .reclaim_safe = true, /* no hardware exists in this winsys */
   };
}

/* Replay a submitted indirect buffer: see the contract in loong_test_mock.h.
 * The parser itself is the driver's (loong_cmd_replay_state), so a test and
 * the LOONG_VERIFY_STATE validator cannot disagree about the grammar. */
bool
loong_test_replay_state(const uint32_t *ib, size_t ib_dwords,
                        uint32_t state[LOONG_DRAW_STATE_DWORDS],
                        size_t *consumed)
{
   if (!ib || !state)
      return false;
   memset(state, 0, LOONG_DRAW_STATE_DWORDS * sizeof(*state));
   return loong_cmd_replay_state(ib, ib_dwords, state, consumed);
}
