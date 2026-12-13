/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Gallium metadata only. Common owns GEM, VM_BIND, accepted jobs and failed
 * DMA retention. Only private binary output syncobjs are recycled here.
 */
#include "loong_drm_public.h"
#include "loonggpu/common/loong_winsys.h"
#include "loonggpu/common/loonggpu_winsys.h"
#include "loonggpu/common/loonggpu_sync.h"

#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <xf86drm.h>

struct loong_drm_winsys {
   struct loong_winsys base;
   struct loonggpu_winsys *common;
   struct loong_winsys_info info;
   atomic_uint references;
   pthread_mutex_t lock; /* frontend BO/VA/list metadata; not a GPUVM lock */
   atomic_uint spare_output;
   struct loong_bo *bos;
   struct loong_va *vas;
};
struct loong_bo {
   struct loong_drm_winsys *ws;
   struct loonggpu_bo *common;
   struct loong_bo *next;
   unsigned references; /* protected by ws->lock */
   bool external;
   /* Scratch state for adapter_submit, protected by ws->lock. */
   bool in_submit;
   bool submit_mapped;
};
struct loong_va {
   struct loong_drm_winsys *ws;
   struct loong_va *next;
   uint64_t client, gpu, size, token, offset;
   struct loong_bo *bo;
   unsigned access;
};
struct loong_bo_list {
   struct loong_drm_winsys *ws;
   struct loong_bo **bos;
   uint32_t count;
};
struct loong_fence {
   struct loong_drm_winsys *ws;
   atomic_uint references;
   struct loonggpu_job *job;
   uint32_t sync;
};
struct loong_cs_context {
   struct loong_drm_winsys *ws;
   pthread_mutex_t lock; /* ordered publication on this queue */
   uint32_t queue;
   uint32_t bpipe_queue;
   struct loong_fence *last;
};
struct loong_cpu_lease {
   struct loong_drm_winsys *ws;
   struct loonggpu_cpu_lease *common;
};

static struct loong_drm_winsys *drm_ws(struct loong_winsys *ws)
{ return (struct loong_drm_winsys *)ws; }
static void ws_ref(struct loong_drm_winsys *ws)
{ atomic_fetch_add_explicit(&ws->references, 1, memory_order_relaxed); }
static void ws_put(struct loong_drm_winsys *ws)
{
   if (atomic_fetch_sub_explicit(&ws->references, 1, memory_order_acq_rel) != 1)
      return;
   unsigned spare = atomic_load_explicit(&ws->spare_output, memory_order_relaxed);
   if (spare)
      loonggpu_winsys_syncobj_destroy(ws->common, spare);
   loonggpu_winsys_destroy(ws->common);
   pthread_mutex_destroy(&ws->lock);
   free(ws);
}
static void adapter_destroy(struct loong_winsys *ws) { ws_put(drm_ws(ws)); }
static bool adapter_address_contains(void *data, uint64_t address, uint64_t size)
{
   struct loong_drm_winsys *ws = data;
   return loonggpu_winsys_address_contains(ws->common, address, size);
}
static int adapter_fd(struct loong_winsys *ws)
{ return loonggpu_winsys_fd(drm_ws(ws)->common); }
static const struct loong_winsys_info *adapter_info(struct loong_winsys *ws)
{ return &drm_ws(ws)->info; }

/* Called with metadata lock held. Each wrapper owns one common caller ref. */
static struct loong_bo *wrap_bo(struct loong_drm_winsys *ws,
                                struct loonggpu_bo *common, bool external)
{
   for (struct loong_bo *bo = ws->bos; bo; bo = bo->next) {
      if (bo->common != common) continue;
      if (bo->references == UINT_MAX) { errno = EOVERFLOW; return NULL; }
      bo->references++;
      bo->external |= external;
      loonggpu_winsys_bo_destroy(ws->common, common);
      return bo;
   }
   struct loong_bo *bo = calloc(1, sizeof(*bo));
   if (!bo) return NULL;
   *bo = (struct loong_bo){.ws = ws, .common = common, .references = 1,
                           .external = external, .next = ws->bos};
   ws_ref(ws);
   ws->bos = bo;
   return bo;
}
static void bo_put_locked(struct loong_bo *bo)
{
   if (--bo->references) return;
   struct loong_drm_winsys *ws = bo->ws;
   struct loong_bo **link = &ws->bos;
   while (*link != bo) link = &(*link)->next;
   *link = bo->next;
   loonggpu_winsys_bo_destroy(ws->common, bo->common);
   free(bo);
   /* The caller owns another ws ref while it holds this mutex. */
   ws_put(ws);
}
static void adapter_bo_destroy(struct loong_bo *bo)
{
   if (!bo) return;
   struct loong_drm_winsys *ws = bo->ws;
   ws_ref(ws);
   pthread_mutex_lock(&ws->lock);
   bo_put_locked(bo);
   pthread_mutex_unlock(&ws->lock);
   ws_put(ws);
}
static int adapter_bo_create(struct loong_winsys *base, uint64_t size,
                             uint64_t alignment, enum loong_bo_domain domain,
                             unsigned flags, struct loong_bo **out)
{
   if (!out) return -EINVAL;
   *out = NULL;
   struct loong_drm_winsys *ws = drm_ws(base);
   if (!size || !alignment || (alignment & (alignment - 1)) ||
       alignment > ws->info.min_alignment ||
       (domain != LOONG_BO_DOMAIN_GTT && domain != LOONG_BO_DOMAIN_VRAM) ||
       (flags & ~(LOONG_BO_CPU_ACCESS | LOONG_BO_USWC))) return -EINVAL;
   uint64_t page = ws->info.min_alignment;
   if (size > UINT64_MAX - (page - 1)) return -EOVERFLOW;
   size = (size + page - 1) & ~(page - 1);
   uint64_t native_flags = domain == LOONG_BO_DOMAIN_VRAM
      ? DRM_LOONGGPU_GEM_CREATE_DEVICE_LOCAL : 0;
   /* v2's default CPU mapping is uncached/WC; vendor USWC bits are not UAPI. */
   if (!(flags & LOONG_BO_CPU_ACCESS)) native_flags |= DRM_LOONGGPU_GEM_CREATE_NO_CPU_MAP;
   struct loonggpu_bo *common = loonggpu_winsys_bo_create(ws->common, size, native_flags);
   if (!common) return -errno;
   pthread_mutex_lock(&ws->lock);
   *out = wrap_bo(ws, common, false);
   int ret = *out ? 0 : -errno;
   pthread_mutex_unlock(&ws->lock);
   if (ret) loonggpu_winsys_bo_destroy(ws->common, common);
   return ret;
}
static int adapter_bo_import(struct loong_winsys *base, enum loong_bo_handle_type type,
                             uint32_t handle, uint64_t size, struct loong_bo **out,
                             uint64_t *actual)
{
   if (!out || !actual) return -EINVAL;
   *out = NULL; *actual = 0;
   struct loong_drm_winsys *ws = drm_ws(base);
   struct loonggpu_bo *common;
   if (type == LOONG_BO_HANDLE_FD) {
      /* winsys_handle.size is an export output, not an import requirement.
       * Linux dma_buf_export supplies inode size; fstat leaves the shared
       * file offset unchanged. PRIME import below validates the FD type.
       * Always use the whole object, never an image's layout or size hint. */
      struct stat st;
      if (handle > INT_MAX) return -EBADF;
      if (fstat((int)handle, &st)) return -errno;
      if (st.st_size <= 0) return -EINVAL;
      common = loonggpu_winsys_bo_import(ws->common, (int)handle, st.st_size);
   } else if (type == LOONG_BO_HANDLE_KMS) {
      if (!size) return -EINVAL; /* Same-file handle requires exact size. */
      common = loonggpu_winsys_bo_import_handle(ws->common, handle, size);
   } else return -EOPNOTSUPP;
   if (!common) return -errno;
   pthread_mutex_lock(&ws->lock);
   *out = wrap_bo(ws, common, true);
   int ret = *out ? 0 : -errno;
   if (!ret) *actual = common->size;
   pthread_mutex_unlock(&ws->lock);
   if (ret) loonggpu_winsys_bo_destroy(ws->common, common);
   return ret;
}
static int adapter_bo_export(struct loong_bo *bo, enum loong_bo_handle_type type,
                             uint32_t *handle)
{
   if (!bo || !handle) return -EINVAL;
   if (type != LOONG_BO_HANDLE_FD && type != LOONG_BO_HANDLE_KMS) return -EOPNOTSUPP;
   struct loong_drm_winsys *ws = bo->ws;

   /* A KMS handle is already in this DRM file's namespace.  It is a
    * framebuffer reference, not a dma-buf handoff: do not wait for the
    * persistent VM_BIND mapping to disappear and do not mark the BO as an
    * externally-owned object.  drm_gem_plane_helper_prepare_fb() supplies
    * the atomic reservation/fence handoff on the display fd. */
   if (type == LOONG_BO_HANDLE_KMS) {
      pthread_mutex_lock(&ws->lock);
      *handle = bo->common->handle;
      pthread_mutex_unlock(&ws->lock);
      return 0;
   }

   pthread_mutex_lock(&ws->lock);
   /* Until the frontend has a reservation-handoff exclusion contract, never
    * export an in-flight private object without publishing its producer. */
   bool busy;
   const bool implicit = loonggpu_winsys_info(ws->common)->features &
                         DRM_LOONGGPU_FEATURE_EXEC_IMPLICIT_SYNC;
   int ret = bo->external || implicit ? 0 :
      loonggpu_winsys_bo_wait_idle(ws->common, bo->common, 0, &busy);
   int fd = -1;
   if (!ret) ret = loonggpu_winsys_bo_export(ws->common, bo->common, &fd);
   if (!ret) {
      bo->external = true;
      *handle = type == LOONG_BO_HANDLE_FD ? (uint32_t)fd : bo->common->handle;
      if (type == LOONG_BO_HANDLE_KMS) close(fd);
   }
   pthread_mutex_unlock(&ws->lock);
   return ret;
}
static int adapter_bo_map(struct loong_bo *bo, void **map)
{ return loonggpu_winsys_bo_map(bo->ws->common, bo->common, map); }
static int adapter_bo_unmap(struct loong_bo *bo)
{ return bo ? 0 : -EINVAL; } /* canonical mmap lives with common BO */
static uint64_t adapter_bo_size(struct loong_bo *bo) { return bo->common->size; }
static uint64_t adapter_bo_id(struct loong_bo *bo) { return (uintptr_t)bo->common; }
static int adapter_bo_idle(struct loong_bo *bo, uint64_t timeout, bool *busy)
{ return loonggpu_winsys_bo_wait_idle(bo->ws->common, bo->common, timeout, busy); }
static int adapter_cpu_begin(struct loong_bo *bo, uint64_t offset, uint64_t size,
                              unsigned access, uint64_t timeout,
                              struct loong_cpu_lease **out)
{
   if (!out || !bo || (access & ~(LOONG_CPU_READ | LOONG_CPU_WRITE |
                                  LOONG_CPU_UNSYNCHRONIZED |
                                  LOONG_CPU_EXTERNAL_SYNC))) return -EINVAL;
   *out = NULL;
   struct loong_cpu_lease *lease = calloc(1, sizeof(*lease));
   if (!lease) return -ENOMEM;
   unsigned native = (access & LOONG_CPU_READ ? LOONGGPU_CPU_ACCESS_READ : 0) |
      (access & LOONG_CPU_WRITE ? LOONGGPU_CPU_ACCESS_WRITE : 0) |
      (access & LOONG_CPU_UNSYNCHRONIZED ? LOONGGPU_CPU_ACCESS_UNSYNCHRONIZED : 0) |
      (access & LOONG_CPU_EXTERNAL_SYNC ? LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC : 0);
   /* Gallium's shared images use the dma-buf reservation and the display
    * protocol's ownership of the image during CPU access. */
   if (loonggpu_winsys_info(bo->ws->common)->features &
       DRM_LOONGGPU_FEATURE_EXEC_IMPLICIT_SYNC)
      native |= LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC;
   int ret = loonggpu_winsys_bo_cpu_access_begin(bo->ws->common, bo->common,
                           offset, size, native, timeout, &lease->common);
   if (ret) { free(lease); return ret; }
   lease->ws = bo->ws; ws_ref(lease->ws); *out = lease;
   return 0;
}
static int adapter_cpu_end(struct loong_cpu_lease *lease)
{
   if (!lease) return -EINVAL;
   int ret = loonggpu_winsys_bo_cpu_access_end(lease->common);
   ws_put(lease->ws); free(lease); return ret;
}

static int alloc_va(struct loong_drm_winsys *ws, uint64_t size, uint64_t align,
                     bool fixed, uint64_t gpu, struct loong_va **out)
{
   if (!out) return -EINVAL;
   *out = NULL;
   uint64_t base = loonggpu_winsys_gpu_va(ws->common, 0);
   uint64_t page = ws->info.min_alignment;
   if (!size || size > UINT64_MAX - (page - 1) || !align || (align & (align - 1)) ||
       (fixed && gpu < base)) return -EINVAL;
   struct loong_va *va = calloc(1, sizeof(*va));
   if (!va) return -ENOMEM;
   va->size = (size + page - 1) & ~(page - 1);
   if (align < page) align = page;
   va->client = fixed ? loonggpu_winsys_va_alloc_fixed(ws->common, va->size, align, gpu - base)
      : loonggpu_winsys_va_alloc_aligned(ws->common, va->size, align);
   if (va->client == UINT64_MAX) { int ret = -errno; free(va); return ret; }
   va->token = loonggpu_winsys_va_token(ws->common, va->client);
   va->gpu = loonggpu_winsys_gpu_va(ws->common, va->client);
   va->ws = ws; ws_ref(ws);
   pthread_mutex_lock(&ws->lock);
   va->next = ws->vas; ws->vas = va;
   pthread_mutex_unlock(&ws->lock);
   *out = va;
   return 0;
}
static int adapter_va_alloc(struct loong_winsys *base, uint64_t size, uint64_t align,
                             struct loong_va **out, uint64_t *address)
{
   if (!address) return -EINVAL;
   *address = 0;
   int ret = alloc_va(drm_ws(base), size, align, false, 0, out);
   if (!ret) *address = (*out)->gpu;
   return ret;
}
static int adapter_va_fixed(struct loong_winsys *base, uint64_t size, uint64_t align,
                             uint64_t address, struct loong_va **out)
{ return alloc_va(drm_ws(base), size, align, true, address, out); }
static int adapter_va_free(struct loong_va *va)
{
   if (!va) return -EINVAL;
   struct loong_drm_winsys *ws = va->ws;
   pthread_mutex_lock(&ws->lock);
   struct loong_va **link = &ws->vas;
   while (*link != va) link = &(*link)->next;
   *link = va->next;
   loonggpu_winsys_va_free_token(ws->common, va->client, va->size, va->token);
   if (va->bo) bo_put_locked(va->bo);
   pthread_mutex_unlock(&ws->lock);
   free(va); ws_put(ws); return 0;
}
static int adapter_va_map(struct loong_bo *bo, uint64_t offset, uint64_t size,
                           struct loong_va *va, unsigned access)
{
   if (!bo || !va || bo->ws != va->ws || !size || size > va->size ||
       size <= va->size - va->ws->info.min_alignment ||
       !access || (access & ~(LOONG_VA_READ | LOONG_VA_WRITE | LOONG_VA_EXECUTE)))
      return -EINVAL;
   struct loong_drm_winsys *ws = va->ws;
   pthread_mutex_lock(&ws->lock);
   int ret = va->bo ? -EBUSY : bo->references == UINT_MAX ? -EOVERFLOW : 0;
   if (!ret) ret = loonggpu_winsys_bind_managed(ws->common, bo->common, offset,
      (struct loonggpu_resource_view){va->client, va->token,
          LOONGGPU_RESOURCE_ACCESS_READ | LOONGGPU_RESOURCE_ACCESS_WRITE});
   if (!ret) { bo->references++; va->bo = bo; va->offset = offset; va->access = access; }
   pthread_mutex_unlock(&ws->lock);
   return ret;
}
static int adapter_va_unmap(struct loong_bo *bo, uint64_t offset, uint64_t size,
                             struct loong_va *va)
{
   if (!bo || !va || bo->ws != va->ws || !size || size > va->size ||
       size <= va->size - va->ws->info.min_alignment) return -EINVAL;
   struct loong_drm_winsys *ws = va->ws;
   pthread_mutex_lock(&ws->lock);
   struct loonggpu_job *job = NULL;
   int ret = va->bo != bo || va->offset != offset ? -EINVAL :
      loonggpu_winsys_bind_submit(ws->common, NULL, 0,
         (struct loonggpu_resource_view){va->client, va->token, 0},
         NULL, 0, NULL, 0, &job);
   /* Drop only the observer: common retains the old mapping through UNMAP
    * completion, including late errors after admission has succeeded. */
   loonggpu_job_destroy(job);
   if (!ret) { va->bo = NULL; va->access = 0; bo_put_locked(bo); }
   pthread_mutex_unlock(&ws->lock);
   return ret;
}

static int adapter_list_update(struct loong_bo_list *list, uint32_t count,
                                struct loong_bo *const *bos, const uint8_t *priorities)
{
   (void)priorities; /* scheduling hints, not access permissions */
   if (!list || (count && !bos) || count > SIZE_MAX / sizeof(*bos)) return -EINVAL;
   struct loong_bo **copy = count ? calloc(count, sizeof(*copy)) : NULL;
   if (count && !copy) return -ENOMEM;
   struct loong_drm_winsys *ws = list->ws;
   pthread_mutex_lock(&ws->lock);
   uint32_t i = 0;
   int ret = 0;
   for (; i < count; ++i) {
      if (!bos[i] || bos[i]->ws != ws) { ret = -EINVAL; break; }
      if (bos[i]->references == UINT_MAX) { ret = -EOVERFLOW; break; }
      copy[i] = bos[i]; copy[i]->references++;
   }
   if (ret) { while (i) bo_put_locked(copy[--i]); }
   else {
      for (i = 0; i < list->count; ++i) bo_put_locked(list->bos[i]);
      free(list->bos); list->bos = copy; list->count = count; copy = NULL;
   }
   pthread_mutex_unlock(&ws->lock);
   free(copy); return ret;
}
static int adapter_list_create(struct loong_winsys *base, uint32_t count,
                                struct loong_bo *const *bos, const uint8_t *priorities,
                                struct loong_bo_list **out)
{
   if (!out) return -EINVAL;
   *out = NULL;
   struct loong_bo_list *list = calloc(1, sizeof(*list));
   if (!list) return -ENOMEM;
   list->ws = drm_ws(base); ws_ref(list->ws);
   int ret = adapter_list_update(list, count, bos, priorities);
   if (ret) { ws_put(list->ws); free(list); return ret; }
   *out = list; return 0;
}
static int adapter_list_destroy(struct loong_bo_list *list)
{
   if (!list) return -EINVAL;
   adapter_list_update(list, 0, NULL, NULL);
   ws_put(list->ws); free(list); return 0;
}
static void adapter_fence_reference(struct loong_fence **dst, struct loong_fence *src)
{
   if (src) atomic_fetch_add_explicit(&src->references, 1, memory_order_relaxed);
   struct loong_fence *old = *dst; *dst = src;
   if (!old || atomic_fetch_sub_explicit(&old->references, 1, memory_order_acq_rel) != 1)
      return;
   /* EXEC replaces a binary output atomically. Inputs and exported
    * sync_files hold snapshots. Never recycle imports or exported handles. */
   unsigned empty = 0;
   if (!old->job ||
       !atomic_compare_exchange_strong(&old->ws->spare_output, &empty, old->sync))
      loonggpu_winsys_syncobj_destroy(old->ws->common, old->sync);
   loonggpu_job_destroy(old->job);
   ws_put(old->ws); free(old);
}
static struct loong_fence *new_fence(struct loong_drm_winsys *ws, bool output)
{
   struct loong_fence *f = calloc(1, sizeof(*f));
   if (!f) return NULL;
   if (output)
      f->sync = atomic_exchange(&ws->spare_output, 0);
   int ret = f->sync ? 0 : loonggpu_winsys_syncobj_create(ws->common, &f->sync);
   if (ret) { free(f); errno = -ret; return NULL; }
   f->ws = ws; ws_ref(ws); atomic_init(&f->references, 1); return f;
}
static int adapter_fence_query(struct loong_fence *f, uint64_t timeout,
                                struct loong_result *result)
{
   if (!f || !result) return -EINVAL;
   *result = (struct loong_result){.state = LOONG_RESULT_PENDING};
   int status = 0, ret;
   if (f->job) ret = loonggpu_job_wait_retired(f->job, timeout, &status);
   else {
      int fd = loonggpu_winsys_fd(f->ws->common), payload = 0;
      ret = loonggpu_drm_syncobj_status(fd, f->sync, &payload);
      if (ret) return ret;
      if (!payload && timeout) {
         ret = loonggpu_drm_syncobj_wait_checked(fd, f->sync, timeout, NULL);
         int inspect = loonggpu_drm_syncobj_status(fd, f->sync, &payload);
         if (inspect) return inspect;
      }
      if (!payload) return ret == -ETIME || ret == -ETIMEDOUT ? 0 : ret;
      status = payload < 0 ? payload : 0;
      ret = 0;
   }
   if (ret == -ETIME || ret == -ETIMEDOUT) return 0;
   if (ret) return ret;
   result->error = status;
   result->state = status ? LOONG_RESULT_FAILED : f->job ? LOONG_RESULT_SUCCESS : LOONG_RESULT_EXTERNAL_DONE;
   result->reclaim_safe = f->job && !status;
   return 0;
}
static int adapter_fence_wait(struct loong_fence *f, uint64_t timeout, bool *signaled)
{
   if (!signaled) return -EINVAL;
   *signaled = false;
   struct loong_result r;
   int ret = adapter_fence_query(f, timeout, &r);
   if (ret) return ret;
   *signaled = r.state != LOONG_RESULT_PENDING;
   return r.state == LOONG_RESULT_FAILED ? r.error : 0;
}
static int adapter_fence_export(struct loong_fence *f, enum loong_fence_fd_type type, int *out)
{
   if (!f || !out) return -EINVAL;
   *out = -1;
   struct loonggpu_sync sync = {.handle = f->sync};
   int fd = -1;
   int ret = loonggpu_sync_export_sync_file(f->ws->common, &sync, 0, &fd);
   if (ret) return ret;
   if (type == LOONG_FENCE_FD_SYNC_FILE) { *out = fd; return 0; }
   if (type != LOONG_FENCE_FD_SYNCOBJ) { close(fd); return -EINVAL; }
   /* Export a snapshot object: the receiver must not reset our queue-order fence. */
   struct loong_fence *snapshot = new_fence(f->ws, false);
   if (!snapshot) { close(fd); return -errno; }
   sync.handle = snapshot->sync;
   ret = loonggpu_sync_import_sync_file(f->ws->common, &sync, 0, fd);
   close(fd);
   if (!ret && drmSyncobjHandleToFD(loonggpu_winsys_fd(f->ws->common), snapshot->sync, out)) ret = -errno;
   adapter_fence_reference(&snapshot, NULL); return ret;
}
static int adapter_fence_import(struct loong_winsys *base, int fd,
                                 enum loong_fence_fd_type type, struct loong_fence **out)
{
   if (!out || fd < 0) return -EINVAL;
   *out = NULL;
   struct loong_drm_winsys *ws = drm_ws(base);
   int snapshot_fd = fd, ret = 0;
   if (type == LOONG_FENCE_FD_SYNCOBJ) {
      uint32_t handle;
      if (drmSyncobjFDToHandle(loonggpu_winsys_fd(ws->common), fd, &handle)) return -errno;
      struct loonggpu_sync imported = {.handle = handle};
      ret = loonggpu_sync_export_sync_file(ws->common, &imported, 0, &snapshot_fd);
      loonggpu_winsys_syncobj_destroy(ws->common, handle);
      if (ret) return ret;
   } else if (type != LOONG_FENCE_FD_SYNC_FILE) return -EINVAL;
   struct loong_fence *f = new_fence(ws, false);
   if (!f) ret = -errno;
   else {
      struct loonggpu_sync sync = {.handle = f->sync};
      ret = loonggpu_sync_import_sync_file(ws->common, &sync, 0, snapshot_fd);
      if (ret) adapter_fence_reference(&f, NULL);
      else *out = f;
   }
   if (type == LOONG_FENCE_FD_SYNCOBJ) close(snapshot_fd);
   return ret;
}
static int adapter_context_create(struct loong_winsys *base, struct loong_cs_context **out)
{
   if (!out) return -EINVAL;
   *out = NULL;
   struct loong_cs_context *ctx = calloc(1, sizeof(*ctx));
   if (!ctx) return -ENOMEM;
   ctx->ws = drm_ws(base);
   int ret = pthread_mutex_init(&ctx->lock, NULL);
   if (ret) { free(ctx); return -ret; }
   ret = loonggpu_winsys_queue_create(ctx->ws->common, DRM_LOONGGPU_QUEUE_GFX, 0, &ctx->queue);
   if (ret) { pthread_mutex_destroy(&ctx->lock); free(ctx); return ret; }
   ws_ref(ctx->ws); *out = ctx; return 0;
}
static int adapter_context_destroy(struct loong_cs_context *ctx)
{
   if (!ctx) return -EINVAL;
   int ret = loonggpu_winsys_queue_destroy(ctx->ws->common, ctx->queue);
   if (ctx->bpipe_queue) {
      int err = loonggpu_winsys_queue_destroy(ctx->ws->common, ctx->bpipe_queue);
      if (!ret)
         ret = err;
   }
   if (ret) loonggpu_winsys_set_error(ctx->ws->common, ret);
   adapter_fence_reference(&ctx->last, NULL);
   pthread_mutex_destroy(&ctx->lock); ws_put(ctx->ws); free(ctx); return ret;
}
static int adapter_context_reset(struct loong_cs_context *ctx, uint32_t *state, uint32_t *hangs)
{
   if (!ctx || !state || !hangs) return -EINVAL;
   *hangs = 0; *state = LOONG_RESET_UNKNOWN;
   /* v2 reports sticky loss, not guilty/innocent per-context reset counters. */
   return -EOPNOTSUPP;
}
static int adapter_submit(struct loong_cs_context *ctx,
                           const struct loong_cs_submit *s, struct loong_fence **out)
{
   if (out) *out = NULL;
   if (s && s->receipt) *s->receipt = (struct loong_submit_receipt){.acceptance = LOONG_SUBMIT_REJECTED};
   int ret = -EINVAL;
   if (!ctx || !s || !out || !s->resources || s->resources->ws != ctx->ws ||
       (s->dependency_count && !s->dependencies) ||
       (s->wait_syncobj_count && !s->wait_syncobjs) ||
       (s->signal_syncobj_count && !s->signal_syncobjs) ||
       (s->ib_count && !s->ibs)) goto finish;
   const bool bpipe = s->ip_type == LOONG_CS_IP_BPIPE;
   if ((!bpipe && s->ip_type != LOONG_CS_IP_GFX) || s->ip_instance || s->ring) {
      ret = -EOPNOTSUPP;
      goto finish;
   }
   uint32_t count = s->ib_count ? s->ib_count : s->ib_size ? 1 : 0;
   if (count > LOONG_CS_MAX_IB || s->signal_syncobj_count > 14) { ret = -E2BIG; goto finish; }
   uint32_t capacity;
   if (__builtin_add_overflow(s->dependency_count, s->wait_syncobj_count, &capacity) ||
       __builtin_add_overflow(capacity, 1u, &capacity)) { ret = -EOVERFLOW; goto finish; }
   const struct loonggpu_drm_info *info = loonggpu_winsys_info(ctx->ws->common);
   const bool implicit = info->features & DRM_LOONGGPU_FEATURE_EXEC_IMPLICIT_SYNC;
   uint32_t max_inputs = info->features & DRM_LOONGGPU_FEATURE_LARGE_SYNC_INPUTS ? DRM_LOONGGPU_MAX_SYNC_INPUTS : 16;
   if (capacity > max_inputs + 1) { ret = -E2BIG; goto finish; }
   /* The submit call consumes both arrays before returning. */
   struct drm_loonggpu_sync local_inputs[4];
   struct loonggpu_resource_view local_views[16];
   struct drm_loonggpu_sync *inputs = capacity <= ARRAY_SIZE(local_inputs) ?
      local_inputs : calloc(capacity, sizeof(*inputs));
   struct loonggpu_resource_view *views = NULL;
   struct loong_fence *f = NULL;
   if (!inputs) { ret = -ENOMEM; goto finish; }
   f = new_fence(ctx->ws, true);
   if (!f) { ret = -errno; goto free_inputs; }
   struct drm_loonggpu_exec_ib ibs[LOONG_CS_MAX_IB] = {0};
   struct drm_loonggpu_sync outputs[15] = {{.handle = f->sync}};
   uint32_t ni = 0, nv = 0;
   pthread_mutex_lock(&ctx->lock);
   pthread_mutex_lock(&ctx->ws->lock);
   for (uint32_t i = 0; i < s->resources->count; ++i) {
      struct loong_bo *bo = s->resources->bos[i];
      if (bo->external && !implicit) { ret = -EOPNOTSUPP; goto unlock; }
      bo->in_submit = true;
      bo->submit_mapped = false;
   }
   for (struct loong_va *va = ctx->ws->vas; va; va = va->next) {
      if (!va->bo || !va->bo->in_submit) continue;
      va->bo->submit_mapped = true;
      nv++;
   }
   for (uint32_t i = 0; i < s->resources->count; ++i)
      if (!s->resources->bos[i]->submit_mapped) goto invalid;
   if (nv)
      views = nv <= ARRAY_SIZE(local_views) ? local_views : calloc(nv, sizeof(*views));
   if (nv && !views) { ret = -ENOMEM; goto unlock; }
   nv = 0;
   for (struct loong_va *va = ctx->ws->vas; va; va = va->next) {
      if (!va->bo || !va->bo->in_submit) continue;
      views[nv++] = (struct loonggpu_resource_view){
         .va = va->client, .token = va->token,
         .access = LOONGGPU_RESOURCE_ACCESS_READ | LOONGGPU_RESOURCE_ACCESS_WRITE,
      };
   }
   for (uint32_t i = 0; i < count; ++i) {
      struct loong_cs_ib ib = s->ib_count ? s->ibs[i] :
         (struct loong_cs_ib){s->ib_address, s->ib_size, s->ib_flags};
      bool found = false;
      if (!ib.size || ib.size % 4 || ib.size / 4 > 1048576 || ib.flags) goto invalid;
      for (struct loong_va *va = ctx->ws->vas; va; va = va->next) {
         if (!va->bo || !(va->access & LOONG_VA_EXECUTE) || !va->bo->in_submit ||
             ib.address < va->gpu || ib.address - va->gpu > va->size ||
             ib.size > va->size - (ib.address - va->gpu)) continue;
         uint64_t client = va->client + ib.address - va->gpu;
         if (client % ctx->ws->info.min_alignment) goto invalid;
         ibs[i] = (struct drm_loonggpu_exec_ib){.addr = client, .size_dw = ib.size / 4};
         found = true; break;
      }
      if (!found) goto invalid;
   }
   if (ctx->last) inputs[ni++] = (struct drm_loonggpu_sync){.handle = ctx->last->sync};
   uint32_t local_count = ni;
   for (uint32_t i = 0; i < s->dependency_count; ++i) {
      struct loong_fence *dep = s->dependencies[i];
      if (!dep || dep->ws != ctx->ws) goto invalid;
      if (dep == ctx->last) continue;
      if (dep->job) {
         if (local_count < ni) inputs[ni] = inputs[local_count];
         inputs[local_count++] = (struct drm_loonggpu_sync){.handle = dep->sync};
      } else {
         inputs[ni] = (struct drm_loonggpu_sync){.handle = dep->sync};
      }
      ni++;
   }
   for (uint32_t i = 0; i < s->wait_syncobj_count; ++i)
      inputs[ni++] = (struct drm_loonggpu_sync){.handle = s->wait_syncobjs[i].handle,
         .point = s->wait_syncobjs[i].point,
         .flags = s->wait_syncobjs[i].point ? DRM_LOONGGPU_SYNC_TIMELINE : 0};
   for (uint32_t i = 0; i < s->signal_syncobj_count; ++i)
      outputs[i+1] = (struct drm_loonggpu_sync){.handle = s->signal_syncobjs[i].handle,
         .point = s->signal_syncobjs[i].point,
         .flags = s->signal_syncobjs[i].point ? DRM_LOONGGPU_SYNC_TIMELINE : 0};
   if (ni > max_inputs) { ret = -E2BIG; goto unlock; }
   /* Both queues consume ctx->last, including engine transitions. */
   if (bpipe && !ctx->bpipe_queue) {
      if (!(info->features & DRM_LOONGGPU_FEATURE_BPIPE_QUEUE)) {
         ret = -EOPNOTSUPP;
         goto unlock;
      }
      ret = loonggpu_winsys_queue_create(ctx->ws->common, DRM_LOONGGPU_QUEUE_BPIPE,
                                          0, &ctx->bpipe_queue);
      if (ret)
         goto unlock;
   }
   uint32_t queue = bpipe ? ctx->bpipe_queue : ctx->queue;
   ret = loonggpu_winsys_submit_ordered(ctx->ws->common, queue, local_count,
             ibs, count, inputs, ni, outputs, s->signal_syncobj_count + 1, views, nv, &f->job);
   if (!ret) {
      adapter_fence_reference(&ctx->last, f);
      *out = f; f = NULL;
      if (s->receipt) s->receipt->acceptance = LOONG_SUBMIT_ACCEPTED;
   }
   goto unlock;
invalid:
   ret = -EINVAL;
unlock:
   for (uint32_t i = 0; i < s->resources->count; ++i)
      s->resources->bos[i]->in_submit = false;
   pthread_mutex_unlock(&ctx->ws->lock);
   pthread_mutex_unlock(&ctx->lock);
   if (views != local_views)
      free(views);
   adapter_fence_reference(&f, NULL);
free_inputs:
   if (inputs != local_inputs)
      free(inputs);
finish:
   if (s && s->receipt) s->receipt->error = ret;
   return ret;
}

struct loong_winsys *loong_drm_winsys_create(int fd)
{
   struct loonggpu_winsys *common = loonggpu_winsys_create(fd);
   if (!common) return NULL;
   const struct loonggpu_drm_info *info = loonggpu_winsys_info(common);
   if (!(info->features & DRM_LOONGGPU_FEATURE_TIMELINE_SYNCS) ||
       !info->gpu_page_size || (info->gpu_page_size & (info->gpu_page_size - 1))) {
      loonggpu_winsys_destroy(common); errno = EOPNOTSUPP; return NULL;
   }
   struct loong_drm_winsys *ws = calloc(1, sizeof(*ws));
   if (!ws) { loonggpu_winsys_destroy(common); return NULL; }
   int ret = pthread_mutex_init(&ws->lock, NULL);
   if (ret) { free(ws); loonggpu_winsys_destroy(common); errno = ret; return NULL; }
   atomic_init(&ws->spare_output, 0);
   ws->common = common; atomic_init(&ws->references, 1);
   ws->info = (struct loong_winsys_info){.family_id = info->family,
      .vram_size = info->vram_size, .gtt_size = info->gtt_size,
      .min_alignment = info->gpu_page_size, .max_ibs = LOONG_CS_MAX_IB,
      .has_syncobj = true, .has_timeline_syncobj = true};
   ws->info.has_bpipe_queue = (info->features & DRM_LOONGGPU_FEATURE_BPIPE_QUEUE) != 0;
   memcpy(ws->info.name, "LoongGPU v2", sizeof("LoongGPU v2"));
   ws->base = (struct loong_winsys){
      .address_space = {adapter_address_contains, ws},
      .destroy = adapter_destroy, .get_fd = adapter_fd, .get_info = adapter_info,
      .bo_create = adapter_bo_create, .bo_import = adapter_bo_import, .bo_export = adapter_bo_export,
      .bo_map = adapter_bo_map, .bo_unmap = adapter_bo_unmap, .bo_get_size = adapter_bo_size,
      .bo_get_id = adapter_bo_id, .bo_destroy = adapter_bo_destroy, .bo_wait_idle = adapter_bo_idle,
      .bo_cpu_access_begin = adapter_cpu_begin, .bo_cpu_access_end = adapter_cpu_end,
      .va_alloc = adapter_va_alloc, .va_alloc_fixed = adapter_va_fixed, .va_free = adapter_va_free,
      .bo_va_map = adapter_va_map, .bo_va_unmap = adapter_va_unmap,
      .bo_list_create = adapter_list_create, .bo_list_update = adapter_list_update,
      .bo_list_destroy = adapter_list_destroy,
      .cs_context_create = adapter_context_create, .cs_context_destroy = adapter_context_destroy,
      .cs_context_query_reset = adapter_context_reset, .cs_submit = adapter_submit,
      .fence_reference = adapter_fence_reference, .fence_query = adapter_fence_query,
      .fence_wait = adapter_fence_wait, .fence_export_fd = adapter_fence_export,
      .fence_import_fd = adapter_fence_import,
   };
   return &ws->base;
}
