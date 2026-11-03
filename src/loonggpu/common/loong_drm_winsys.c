/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_debug.h"
#include "loong_drm_winsys.h"
#include "loong_descriptor.h"
#include "loong_winsys.h"
#include "util/os_file.h"
#include "util/os_time.h"
#include "util/simple_mtx.h"
#include "util/u_thread.h"
#include "util/u_memory.h"

#include <loonggpu.h>
#include <loonggpu_drm.h>
#include <xf86drm.h>

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <sys/ioctl.h>
#ifdef __linux__
#include <linux/dma-buf.h>
#endif

/* Freed BOs kept for reuse.  Creating a BO is the most expensive thing this
 * winsys does: GEM_CREATE runs ttm_bo_init_reserved -> ttm_tt_populate, and
 * populating a fresh BO makes TTM walk its LRU and try to evict.  Keep the
 * handle of a retired BO and hand it to the next request of the same size,
 * flags and heap: a recycled BO has its pages already populated, so the
 * kernel walks nothing.
 *
 * The cache is keyed on (size, flags, domain) exactly, so a hit can never
 * change a BO's mapping attributes.  Bounded in both entries and bytes: a
 * workload with a few large sizes keeps a few, and nothing else grows.
 * Contents are undefined, which is the same contract as a fresh BO. */
#define LOONG_DRM_BO_CACHE_ENTRIES 32
#define LOONG_DRM_BO_CACHE_BYTES (64ull << 20)
/* The private reuse cache keys sharing on the canonical BO: a BO that has ever
 * been imported, exported or handed to KMS is never cached, so "idle here"
 * cannot hand another process's storage to a new resource.
 * LOONG_NO_BO_CACHE=1 is the runtime kill switch and needs no rebuild. */
static bool
loong_drm_bo_cache_enabled(bool no_cache)
{
   static int enabled = -1;
   if (no_cache)
      return false;
   if (enabled < 0)
      enabled = getenv("LOONG_NO_BO_CACHE") == NULL;
   return enabled;
}

struct loong_drm_bo_cache_entry {
   loonggpu_bo_handle handle;
   uint32_t gem_handle;
   uint64_t size;
   uint64_t alignment;
   unsigned flags;
   enum loong_bo_domain domain;
};

struct loong_drm_bo;
struct loong_drm_fence;

struct loong_drm_winsys {
   struct loong_winsys base;
   _Atomic uint32_t refs;
   _Atomic uint32_t clients;
   uint64_t session_id;
   _Atomic uint64_t next_queue_id;
   _Atomic uint64_t next_submit_id;
   struct loong_drm_winsys *session_next;
   int fd;
   loonggpu_device_handle device;
   struct loong_winsys_info info;
   /* Retired BOs kept for reuse (loong_drm_bo_destroy pushes, create pops). */
   simple_mtx_t bo_cache_lock;
   /* Serializes the BO <-> VA graph, including canonical import aliases.
    * Fence/idle waits must run before acquiring this session lock. */
   simple_mtx_t binding_lock;
   struct loong_drm_bo *canonical_bos;
   struct loong_drm_bo_cache_entry bo_cache[LOONG_DRM_BO_CACHE_ENTRIES];
   unsigned bo_cache_count;
   uint64_t bo_cache_bytes;
   uint64_t bo_cache_hits;
   uint64_t bo_cache_misses;
   /* Test seam: offline tests that count GEM closes opt out of reuse, so a
    * cached handle cannot mask a missing close.  Production never sets it. */
   bool no_bo_cache;
   pthread_mutex_t cleanup_lock;
   struct loong_drm_bo *cleanup_bos;
   struct loong_drm_fence *pending_results;
   struct loong_cpu_lease *pending_cpu;
   unsigned pending_result_count; /* includes pre-ioctl reservations */
   pthread_cond_t cleanup_cond;
   bool cleanup_worker_active;
   /* Set once by the library shutdown hook: the cleanup worker must
    * leave the deferred work queued and exit, because the loader is about to
    * unmap the text it is executing. */
   bool cleanup_stop;
};

/* A session can drop its final reference before the cleanup thread returns.
 * Keep join handles independently of the weak session registry so dlclose can
 * wait for that return path too. ws is cleared under cleanup_threads_lock
 * before the worker drops its session reference; NULL marks a joinable tail.
 */
struct loong_drm_cleanup_thread {
   pthread_t thread;
   struct loong_drm_winsys *ws;
   struct loong_drm_cleanup_thread *next;
};

static pthread_mutex_t cleanup_threads_lock = PTHREAD_MUTEX_INITIALIZER;
static struct loong_drm_cleanup_thread *cleanup_threads;

/* How many VAs one BO may be mapped into at once.  The driver's own users map
 * a BO once; the array exists so that "a BO outlived its mapping" is a
 * detectable, repairable state rather than a dangling pointer. */
#define LOONG_BO_MAX_MAPPINGS 4

/* Every live wrapper carries this word.  A wrapper whose word is gone was
 * already freed, and a binding that still names it must not touch its handle:
 * the libdrm handle may be freed while a VA binding still names the wrapper,
 * and waiting on it then reads a garbage dev pointer. */
#define LOONG_BO_MAGIC 0x4c4f4f42u /* LOOB */

struct loong_drm_bo {
   struct loong_drm_winsys *ws;
   uint32_t magic;
   unsigned refs; /* canonical_bos/bo_cache_lock */
   bool retiring;
   struct loong_drm_bo *canonical_next;
   loonggpu_bo_handle handle;
   uint32_t gem_handle;
   uint64_t size;
   uint64_t alignment;
   /* The request the BO was created for: a recycled BO may only be handed to
    * a request of the same shape. */
   unsigned flags;
   enum loong_bo_domain domain;
   /*
    * The VAs this BO is currently mapped into.
    *
    * Destroying a BO while a VA still named it leaves the VA's mapped_bo
    * dangling, and a cached handle makes the kernel keep the old PTE, so the
    * same GEM object can be handed to the next BO of the same shape while an
    * address still translates to it.  Recording the mappings makes the
    * teardown order the winsys' own business instead of a convention its
    * callers must keep.
    */
   struct loong_drm_va *mappings[LOONG_BO_MAX_MAPPINGS];
   unsigned mapping_count;
   unsigned submit_leases; /* binding_lock; pins edges during acceptance */
   uint64_t access_generation;
   unsigned cpu_readers; /* binding_lock; whole-BO synchronized leases */
   bool cpu_writer;
   unsigned cpu_cleanup_pending;
   struct loong_drm_bo *cleanup_next;
   /* Sharing state, monotonic for the object's lifetime.  A backing
    * that has ever been imported, exported or handed to KMS keeps its identity
    * even when it is idle here, so it must never enter the private reuse cache:
    * recycling it would hand another process's storage to a new resource. */
   bool imported;
   bool exported;
   bool scanout;
};

struct loong_drm_va {
   struct loong_drm_winsys *ws;
   loonggpu_va_handle handle;
   struct loong_drm_bo *mapped_bo;
   /* Membership survives successful UNMAP followed by failed VA release. */
   struct loong_drm_bo *owner_bo;
   uint64_t address;
   uint64_t size;
   uint64_t mapped_offset;
   uint64_t mapped_size;
   unsigned mapped_access;
   bool release_requested;
};

struct loong_cpu_lease {
   struct loong_cpu_lease *next;
   struct loong_drm_bo *bo;
   unsigned access;
   int dma_buf_fd;
   bool cleanup_pending;
};

/* Syncobj pool: cs_submit creates one syncobj per submission and its fence
 * destroy destroys it, two kernel round trips per submit.  The pool recycles
 * *signaled* syncobjs instead: a signal on the next CS overwrites the syncobj
 * state, so a reset ioctl before reuse restores the unsignaled precondition
 * (DRM_SYNCOBJ_CREATE without the signalled flag would wait forever). */
#define LOONG_DRM_SYNCOBJ_POOL_SIZE 64

struct loong_drm_queue {
   struct loong_drm_queue *next;
   simple_mtx_t submit_lock;
   uint64_t id;
   uint64_t point;
   uint32_t timeline;
   unsigned pending_results; /* session cleanup_lock */
   uint32_t ip_type, ip_instance, ring;
};

struct loong_drm_cs_context {
   _Atomic uint32_t reference;
   struct loong_drm_winsys *ws;
   loonggpu_context_handle handle;
   struct loong_drm_bo *fence_bo;
   volatile uint64_t *fence_map;
   simple_mtx_t lock;
   bool lost;
   unsigned health_version; /* 0 unknown, 1 legacy, 2 STATE2, 3 STATE3 */
   bool epoch_initialized;
   uint64_t reset_epoch;
   uint64_t admission_epoch;
   struct loong_drm_queue *queues;
   /* Signaled-syncobj recycle ring (lock protects). */
   simple_mtx_t pool_lock;
   uint32_t pool[LOONG_DRM_SYNCOBJ_POOL_SIZE];
   unsigned pool_count;
};

struct loong_drm_bo_list {
   struct loong_drm_winsys *ws;
   loonggpu_bo_list_handle handle;
   simple_mtx_t lock;
   struct loong_drm_bo **bos;
   uint32_t count;
};

struct loong_drm_fence {
   _Atomic uint32_t reference;
   struct loong_drm_winsys *ws;
   struct loong_drm_cs_context *context;
   uint32_t syncobj;
   uint32_t ip_type;
   uint32_t ip_instance;
   uint32_t ring;
   uint64_t sequence;
   simple_mtx_t lock;
   bool submitted;
   bool signaled;
   enum loong_result_state result;
   int error;
   bool reclaim_safe;
   /* One diagnostic line per fence that never signalled: the mapped user fence
    * word is the only bracket that says where the command processor stopped.
    * A hint, never a completion fact. */
   bool wait_logged;
   bool exported_syncobj;
   bool token_valid;
   bool shared_timeline;
   uint64_t timeline_point;
   struct loong_submit_token token;
   struct loong_drm_fence *result_next;
   struct loong_drm_queue *queue;
};

/* Bound retained result records before crossing ioctl acceptance. A full
 * queue applies retryable backpressure; it never drops a result that has not
 * been reported yet. */
#define LOONG_DRM_QUEUE_RESULT_BUDGET 16

static int loong_drm_result_poll(struct loong_drm_fence *fence);
static int loong_drm_fence_refresh(struct loong_drm_fence *fence);
static void loong_drm_fence_destroy(struct loong_drm_fence *fence);
static void loong_drm_fence_reference(struct loong_fence **dst,
                                     struct loong_fence *src);
static void loong_drm_bo_destroy(struct loong_bo *bo);
static bool loong_drm_cpu_access_finish(struct loong_cpu_lease *lease);

#define LOONG_DRM_DEFAULT_GRAPHICS_VA UINT64_C(0x100000000)

/* GPU virtual addresses are shared by all winsys/device handles for a DRM
 * device.  Keep one process-wide monotonic allocator so multiple Vulkan
 * logical devices cannot hand the kernel overlapping ranges.  Ranges are not
 * recycled here: a submission may still reference a range after the owning
 * object starts teardown. */
static simple_mtx_t loong_drm_global_va_lock = SIMPLE_MTX_INITIALIZER;
/* LOONG_DUMP_VAMAP latched once: va_map runs per BO/VA, so the environment is
 * read once instead of once per map. */
static int loong_drm_dump_vamap = -1;
static uint64_t loong_drm_next_graphics_va;
static bool loong_drm_global_va_initialized;

void
loong_bo_alloc_trace(const char *tag, uint64_t size, const void *bo)
{
   loong_bo_alloc_trace_used(tag, size, size, bo);
}

/* Allocation events go to the same file, with the same leading fields, as
 * loong_drm_dump_va_event, so a BO can be joined to the VA range it is later
 * mapped at through its pointer. */
void
loong_bo_alloc_trace_used(const char *tag, uint64_t used, uint64_t size,
                          const void *bo)
{
   const char *path = getenv("LOONG_DUMP_VAMAP_FILE");
   if (!lco_env_flag("LOONG_DUMP_VAMAP") && !(path && *path))
      return;
   if (path && *path) {
      FILE *file = fopen(path, "a");
      if (file) {
         fprintf(file,
                 "t=%llu pid=%d event=alloc tag=%s used=%llu size=%llu bo=%p\n",
                 (unsigned long long)os_time_get_nano(), (int)getpid(), tag,
                 (unsigned long long)used, (unsigned long long)size,
                 (const void *)bo);
         fclose(file);
      }
   }
   fprintf(stderr, "loong: alloc tag=%s used=%llu size=%llu bo=%p\n", tag,
           (unsigned long long)used, (unsigned long long)size, (const void *)bo);
}

static void
loong_drm_dump_va_event(const char *event, const struct loong_drm_bo *bo,
                        const struct loong_drm_va *va, uint64_t offset,
                        uint64_t size, unsigned access, int ret)
{
   if (loong_drm_dump_vamap < 0)
      loong_drm_dump_vamap = lco_env_flag("LOONG_DUMP_VAMAP") ||
                             lco_env_flag("LOONG_DUMP_VAMAP_FILE");
   if (!loong_drm_dump_vamap)
      return;

   const char *path = getenv("LOONG_DUMP_VAMAP_FILE");
   if (path && *path) {
      FILE *file = fopen(path, "a");
      if (file) {
         fprintf(file,
                 "t=%llu pid=%d event=%s bo=%p gem=%u va=%llx offset=%llu size=%llu "
                 "access=%x ret=%d\n",
                 (unsigned long long)os_time_get_nano(),
                 (int)getpid(), event, (const void *)bo,
                 bo ? bo->gem_handle : 0, va ? (unsigned long long)va->address : 0,
                 (unsigned long long)offset, (unsigned long long)size,
                 access, ret);
         fclose(file);
      }
   }
}

static uint64_t
loong_drm_graphics_va_start(void)
{
   const char *value = getenv("LOONG_PROBE_GRAPHICS_VA_START");
   if (!value || !*value)
      return LOONG_DRM_DEFAULT_GRAPHICS_VA;

   char *end = NULL;
   const uint64_t address = strtoull(value, &end, 0);
   if (end == value || *end || address < LOONG_DRM_DEFAULT_GRAPHICS_VA) {
      fprintf(stderr,
              "loong: ignoring invalid probe graphics VA start '%s'\n",
              value);
      return LOONG_DRM_DEFAULT_GRAPHICS_VA;
   }

   fprintf(stderr, "loong: probe graphics VA start=0x%016" PRIx64 "\n",
           address);
   return address;
}

static struct loong_drm_winsys *
loong_drm_winsys(struct loong_winsys *ws)
{
   return (struct loong_drm_winsys *)ws;
}

/* The registry is weak: child objects/workers own lifetime refs; clients
 * have a separate count so closing one frontend cannot drain another's state.
 * The last unref removes the entry under the same lock used by interning. */
static simple_mtx_t loong_drm_session_lock = SIMPLE_MTX_INITIALIZER;
static struct loong_drm_winsys *loong_drm_sessions;
static uint64_t loong_drm_session_next_id = 1;

static int
loong_drm_next_id(_Atomic uint64_t *counter, uint64_t *id)
{
   uint64_t last = atomic_load_explicit(counter, memory_order_relaxed);
   do {
      if (last == UINT64_MAX) return -EOVERFLOW;
   } while (!atomic_compare_exchange_weak_explicit(counter, &last, last + 1,
                           memory_order_relaxed, memory_order_relaxed));
   *id = last + 1;
   return 0;
}

static void
loong_drm_ws_ref(struct loong_drm_winsys *ws)
{
   atomic_fetch_add_explicit(&ws->refs, 1, memory_order_relaxed);
}

static void
loong_drm_ws_unref(struct loong_drm_winsys *ws)
{
   simple_mtx_lock(&loong_drm_session_lock);
   if (atomic_fetch_sub_explicit(&ws->refs, 1, memory_order_acq_rel) != 1) {
      simple_mtx_unlock(&loong_drm_session_lock);
      return;
   }
   struct loong_drm_winsys **link = &loong_drm_sessions;
   while (*link && *link != ws) link = &(*link)->session_next;
   if (*link) *link = ws->session_next;
   simple_mtx_unlock(&loong_drm_session_lock);
   assert(!ws->canonical_bos && !ws->cleanup_bos &&
          !ws->pending_results && !ws->pending_result_count && !ws->pending_cpu);
   /* A BO handed to cleanup, an unfreed VA, a fence, and a CS context each
    * hold their own ref.  Reaching zero therefore means no deferred ioctl
    * can touch this device or its file description. */
   pthread_mutex_destroy(&ws->cleanup_lock);
   pthread_cond_destroy(&ws->cleanup_cond);
   simple_mtx_destroy(&ws->binding_lock);
   simple_mtx_destroy(&ws->bo_cache_lock);
   loonggpu_device_deinitialize(ws->device);
   close(ws->fd);
   FREE(ws);
}

/* Intern only fully initialized candidates; duplicate initialization does
 * read-only queries, never BO mapping or submissions under the registry lock. */
static struct loong_drm_winsys *
loong_drm_session_intern(struct loong_drm_winsys *candidate)
{
   simple_mtx_lock(&loong_drm_session_lock);
   for (struct loong_drm_winsys *ws = loong_drm_sessions; ws; ws = ws->session_next) {
      if (ws->device != candidate->device) continue;
      loong_drm_ws_ref(ws);
      atomic_fetch_add_explicit(&ws->clients, 1, memory_order_relaxed);
      simple_mtx_unlock(&loong_drm_session_lock);
      loong_drm_ws_unref(candidate);
      return ws;
   }
   candidate->session_id = loong_drm_session_next_id++;
   candidate->session_next = loong_drm_sessions;
   loong_drm_sessions = candidate;
   simple_mtx_unlock(&loong_drm_session_lock);
   return candidate;
}

static void
loong_drm_destroy(struct loong_winsys *ws_base)
{
   struct loong_drm_winsys *ws = loong_drm_winsys(ws_base);
   if (atomic_fetch_sub_explicit(&ws->clients, 1, memory_order_acq_rel) == 1) {
      loonggpu_bo_handle handles[LOONG_DRM_BO_CACHE_ENTRIES];
      simple_mtx_lock(&ws->bo_cache_lock);
      unsigned count = ws->bo_cache_count;
      for (unsigned i = 0; i < count; ++i) handles[i] = ws->bo_cache[i].handle;
      ws->bo_cache_count = 0;
      ws->bo_cache_bytes = 0;
      simple_mtx_unlock(&ws->bo_cache_lock);
      for (unsigned i = 0; i < count; ++i) loonggpu_bo_free(handles[i]);
   }
   loong_drm_ws_unref(ws);
}

/* Every successfully returned BO owns exactly one registry membership and a
 * session ref. A retiring wrapper remains visible so imports cannot build a
 * competing mapping graph while cleanup is pending. */
static void
loong_drm_bo_register(struct loong_drm_bo *bo)
{
   bo->refs = 1;
   bo->magic = LOONG_BO_MAGIC;
   simple_mtx_lock(&bo->ws->bo_cache_lock);
   bo->canonical_next = bo->ws->canonical_bos;
   bo->ws->canonical_bos = bo;
   simple_mtx_unlock(&bo->ws->bo_cache_lock);
}

static void
loong_drm_bo_unregister(struct loong_drm_bo *bo)
{
   simple_mtx_lock(&bo->ws->bo_cache_lock);
   struct loong_drm_bo **link = &bo->ws->canonical_bos;
   while (*link && *link != bo) link = &(*link)->canonical_next;
   if (*link) *link = bo->canonical_next;
   simple_mtx_unlock(&bo->ws->bo_cache_lock);
}

static int
loong_drm_get_fd(struct loong_winsys *ws)
{
   return loong_drm_winsys(ws)->fd;
}

static const struct loong_winsys_info *
loong_drm_get_info(struct loong_winsys *ws)
{
   return &loong_drm_winsys(ws)->info;
}

static uint64_t
loong_drm_query_timestamp(struct loong_winsys *ws)
{
   uint64_t ticks = 0;
   /* loonggpu_query_info returns 0 on success (it forwards the DRM
    * ioctl's return), so a failure is the non-zero branch; the inverted
    * test dropped every timestamp and left GL_TIMESTAMP at zero. */
   if (loonggpu_query_info(loong_drm_winsys(ws)->device,
                           LOONGGPU_INFO_TIMESTAMP, sizeof(ticks), &ticks) != 0)
      return 0;
   return ticks;
}

static int
loong_drm_bo_create(struct loong_winsys *ws_base, uint64_t size,
                    uint64_t alignment, enum loong_bo_domain domain,
                    unsigned flags, struct loong_bo **out)
{
   if (out)
      *out = NULL;
   if (!out || !size || !alignment || (alignment & (alignment - 1)) ||
       (domain != LOONG_BO_DOMAIN_GTT && domain != LOONG_BO_DOMAIN_VRAM) ||
       (flags & ~(LOONG_BO_CPU_ACCESS | LOONG_BO_USWC |
                  LOONG_BO_VM_ALWAYS_VALID)))
      return -EINVAL;

   struct loong_drm_winsys *ws = loong_drm_winsys(ws_base);
   struct loong_drm_bo *bo = CALLOC_STRUCT(loong_drm_bo);
   if (!bo)
      return -ENOMEM;

   /* A recycled BO of exactly this shape: its pages are already populated,
    * so this skips GEM_CREATE and everything the kernel does behind it. */
   const bool cache_ok = loong_drm_bo_cache_enabled(ws->no_bo_cache);
   simple_mtx_lock(&ws->bo_cache_lock);
   for (unsigned i = 0; cache_ok && i < ws->bo_cache_count; ++i) {
      struct loong_drm_bo_cache_entry *entry = &ws->bo_cache[i];
      if (entry->size != size || entry->alignment != alignment ||
          entry->flags != flags ||
          entry->domain != domain)
         continue;
      bo->handle = entry->handle;
      bo->gem_handle = entry->gem_handle;
      bo->size = entry->size;
      bo->alignment = entry->alignment;
      bo->flags = flags;
      bo->domain = domain;
      bo->ws = ws;
      loong_drm_ws_ref(ws);
      ws->bo_cache_bytes -= entry->size;
      ws->bo_cache[i] = ws->bo_cache[--ws->bo_cache_count];
      ws->bo_cache_hits++;
      simple_mtx_unlock(&ws->bo_cache_lock);
      loong_drm_bo_register(bo);
      *out = (struct loong_bo *)bo;
      return 0;
   }
   ws->bo_cache_misses++;
   simple_mtx_unlock(&ws->bo_cache_lock);

   struct loonggpu_bo_alloc_request request = {
      .alloc_size = size,
      .phys_alignment = alignment,
      .preferred_heap = domain == LOONG_BO_DOMAIN_VRAM
                           ? LOONGGPU_GEM_DOMAIN_VRAM
                           : LOONGGPU_GEM_DOMAIN_GTT,
      .flags =
         (flags & LOONG_BO_CPU_ACCESS
             ? LOONGGPU_GEM_CREATE_CPU_ACCESS_REQUIRED
             : 0) |
         /* Compute user queues have no CS BO validation list.  Keep Vulkan
          * device-local mappings under the DRM VM root reservation so the
          * user-queue doorbell can refresh them after a TTM move. */
         (flags & LOONG_BO_VM_ALWAYS_VALID
             ? LOONGGPU_GEM_CREATE_VM_ALWAYS_VALID
             : 0) |
         (flags & LOONG_BO_USWC ? LOONGGPU_GEM_CREATE_CPU_GTT_USWC : 0),
   };
   int ret = loonggpu_bo_alloc(ws->device, &request, &bo->handle);
   if (ret) {
      FREE(bo);
      return ret;
   }

   bo->size = size;
   bo->alignment = alignment;
   bo->flags = flags;
   bo->domain = domain;
   bo->ws = ws;
   bo->gem_handle = loonggpu_bo_gem_handle(bo->handle);
   if (!bo->gem_handle) {
      loonggpu_bo_free(bo->handle);
      FREE(bo);
      return -EIO;
   }
   loong_drm_bo_register(bo);
   *out = (struct loong_bo *)bo;
   loong_drm_ws_ref(ws);
   return 0;
}

static uint64_t
loong_drm_bo_get_id(struct loong_bo *bo)
{
   struct loong_drm_bo *drm_bo = (struct loong_drm_bo *)bo;
   return (uint64_t)(uintptr_t)drm_bo->handle;
}

static int
loong_drm_bo_import(struct loong_winsys *ws_base,
                    enum loong_bo_handle_type type, uint32_t handle,
                    struct loong_bo **out, uint64_t *size)
{
   if (out)
      *out = NULL;
   if (size)
      *size = 0;
   if (!out || (type != LOONG_BO_HANDLE_SHARED &&
                type != LOONG_BO_HANDLE_FD &&
                type != LOONG_BO_HANDLE_KMS))
      return -EINVAL;

   struct loong_drm_winsys *ws = loong_drm_winsys(ws_base);
   struct loong_drm_bo *bo = CALLOC_STRUCT(loong_drm_bo);
   if (!bo)
      return -ENOMEM;

   struct loonggpu_bo_import_result result = {0};
   enum loonggpu_bo_handle_type drm_type =
      type == LOONG_BO_HANDLE_FD ? loonggpu_bo_handle_type_dma_buf_fd
      : type == LOONG_BO_HANDLE_KMS ? loonggpu_bo_handle_type_kms
                                    : loonggpu_bo_handle_type_gem_flink_name;
   int ret = loonggpu_bo_import(ws->device, drm_type, handle, &result);
   if (ret || !result.buf_handle) {
      FREE(bo);
      return ret ? ret : -EIO;
   }

   simple_mtx_lock(&ws->bo_cache_lock);
   for (struct loong_drm_bo *existing = ws->canonical_bos; existing;
        existing = existing->canonical_next) {
      if (existing->handle != result.buf_handle) continue;
      int error = existing->retiring ? -EAGAIN : 0;
      if (!error) {
         /* An imported alias makes the canonical backing shared for good. */
         existing->imported = true;
         existing->refs++;
         *out = (struct loong_bo *)existing;
         if (size) *size = existing->size;
      }
      simple_mtx_unlock(&ws->bo_cache_lock);
      loonggpu_bo_free(result.buf_handle); /* drop the import's extra ref */
      FREE(bo);
      return error;
   }
   bo->handle = result.buf_handle;
   bo->gem_handle = loonggpu_bo_gem_handle(bo->handle);
   if (!bo->gem_handle) {
      simple_mtx_unlock(&ws->bo_cache_lock);
      loonggpu_bo_free(bo->handle);
      FREE(bo);
      return -EIO;
   }
   bo->size = result.alloc_size;
   bo->ws = ws;
   bo->refs = 1;
   bo->imported = true;
   bo->scanout = type == LOONG_BO_HANDLE_KMS;
   bo->canonical_next = ws->canonical_bos;
   ws->canonical_bos = bo;
   loong_drm_ws_ref(ws);
   simple_mtx_unlock(&ws->bo_cache_lock);
   *out = (struct loong_bo *)bo;
   if (size) *size = bo->size;
   return 0;
}

static int
loong_drm_bo_export(struct loong_bo *bo_base,
                    enum loong_bo_handle_type type, uint32_t *handle)
{
   if (handle)
      *handle = 0;
   if (!bo_base || !handle ||
       (type != LOONG_BO_HANDLE_SHARED && type != LOONG_BO_HANDLE_FD &&
        type != LOONG_BO_HANDLE_KMS))
      return -EINVAL;

   struct loong_drm_bo *bo = (struct loong_drm_bo *)bo_base;
   if (type == LOONG_BO_HANDLE_KMS) {
      /* The per-fd GEM handle recorded at BO creation time; valid for
       * ioctls on the same drm file (the local card fd), which is the
       * only place a KMS handle is meaningful.  A KMS handle means the
       * BO may be scanned out, so it leaves the private reuse set. */
      __atomic_store_n(&bo->scanout, true, __ATOMIC_RELEASE);
      return loonggpu_bo_export(bo->handle, loonggpu_bo_handle_type_kms,
                                handle);
   }
   /* Set before any public fd/handle leaves the library; an ioctl failure
    * leaves it set, which is the conservative direction. */
   __atomic_store_n(&bo->exported, true, __ATOMIC_RELEASE);
   enum loonggpu_bo_handle_type drm_type =
      type == LOONG_BO_HANDLE_FD ? loonggpu_bo_handle_type_dma_buf_fd
                                 : loonggpu_bo_handle_type_gem_flink_name;

   return loonggpu_bo_export(bo->handle, drm_type, handle);
}

static int
loong_drm_bo_map(struct loong_bo *bo, void **map)
{
   if (map)
      *map = NULL;
   if (!bo || !map)
      return -EINVAL;
   /* errno is not part of the libdrm contract, so it is only a hint; the
    * return value is authoritative.  Gated by the same LOONGVK_ERR_SITE switch
    * the rest of the submit diagnostics use. */
   errno = 0;
   const int ret = loonggpu_bo_cpu_map(((struct loong_drm_bo *)bo)->handle, map);
   if (ret && getenv("LOONGVK_ERR_SITE"))
      fprintf(stderr,
              "loongvk: FN@bo_cpu_map ret=%d errno=%d (%s) size=%llu map=%p\n",
              ret, errno, strerror(errno),
              (unsigned long long)((struct loong_drm_bo *)bo)->size, map ? *map : NULL);
   return ret;
}

static int
loong_drm_bo_wait_idle(struct loong_bo *bo, uint64_t timeout_ns, bool *busy)
{
   if (!bo)
      return -EINVAL;
   return loonggpu_bo_wait_for_idle(((struct loong_drm_bo *)bo)->handle,
                                    timeout_ns, busy);
}

static int
loong_drm_cpu_access_sync(struct loong_cpu_lease *lease, bool start)
{
   if (lease->dma_buf_fd < 0) return 0;
#ifdef __linux__
   struct dma_buf_sync sync = {
      .flags = (start ? DMA_BUF_SYNC_START : DMA_BUF_SYNC_END) |
         (lease->access & LOONG_CPU_READ ? DMA_BUF_SYNC_READ : 0) |
         (lease->access & LOONG_CPU_WRITE ? DMA_BUF_SYNC_WRITE : 0),
   };
   int ret;
   do {
      ret = ioctl(lease->dma_buf_fd, DMA_BUF_IOCTL_SYNC, &sync);
   } while (ret < 0 && errno == EINTR);
   return ret < 0 ? -errno : 0;
#else
   return -ENOTSUP;
#endif
}

static void
loong_drm_cpu_access_drop(struct loong_cpu_lease *lease)
{
   struct loong_drm_bo *bo = lease->bo;
   if (lease->dma_buf_fd >= 0) close(lease->dma_buf_fd);
   simple_mtx_lock(&bo->ws->binding_lock);
   if (lease->cleanup_pending) {
      assert(bo->cpu_cleanup_pending);
      bo->cpu_cleanup_pending--;
   }
   if (!(lease->access & LOONG_CPU_UNSYNCHRONIZED)) {
      if (lease->access & LOONG_CPU_WRITE) {
         assert(bo->cpu_writer);
         bo->cpu_writer = false;
      } else {
         assert(bo->cpu_readers);
         bo->cpu_readers--;
      }
   }
   simple_mtx_unlock(&bo->ws->binding_lock);
   FREE(lease);
   loong_drm_bo_destroy((struct loong_bo *)bo);
}

static bool
loong_drm_cpu_access_finish(struct loong_cpu_lease *lease)
{
   if (loong_drm_cpu_access_sync(lease, false)) return false;
   loong_drm_cpu_access_drop(lease);
   return true;
}

static int
loong_drm_bo_cpu_access_begin(struct loong_bo *bo_base, uint64_t offset,
                               uint64_t size, unsigned access,
                               uint64_t timeout_ns, struct loong_cpu_lease **out)
{
   if (out) *out = NULL;
   if (!bo_base || !out || !size || !(access & (LOONG_CPU_READ | LOONG_CPU_WRITE)) ||
       (access & ~(LOONG_CPU_READ | LOONG_CPU_WRITE | LOONG_CPU_UNSYNCHRONIZED)))
      return -EINVAL;
   struct loong_drm_bo *bo = (struct loong_drm_bo *)bo_base;
   if (offset > bo->size || size > bo->size - offset) return -EINVAL;
   struct loong_cpu_lease *lease = CALLOC_STRUCT(loong_cpu_lease);
   if (!lease) return -ENOMEM;
   *lease = (struct loong_cpu_lease){.bo = bo, .access = access, .dma_buf_fd = -1};
   simple_mtx_lock(&bo->ws->bo_cache_lock);
   int ret = bo->retiring || !bo->refs ? -EAGAIN :
      bo->refs == UINT_MAX ? -EOVERFLOW : 0;
   if (!ret) bo->refs++;
   simple_mtx_unlock(&bo->ws->bo_cache_lock);
   if (ret) { FREE(lease); return ret; }
   simple_mtx_lock(&bo->ws->binding_lock);
   if (bo->cpu_cleanup_pending) ret = -EBUSY;
   else if (!(access & LOONG_CPU_UNSYNCHRONIZED)) {
      if (bo->submit_leases || bo->cpu_writer ||
          ((access & LOONG_CPU_WRITE) && bo->cpu_readers)) ret = -EBUSY;
      else if (!(access & LOONG_CPU_WRITE) && bo->cpu_readers == UINT_MAX)
         ret = -EOVERFLOW;
      else if (access & LOONG_CPU_WRITE) bo->cpu_writer = true;
      else bo->cpu_readers++;
   }
   simple_mtx_unlock(&bo->ws->binding_lock);
   if (ret) {
      FREE(lease);
      loong_drm_bo_destroy(bo_base);
      return ret;
   }
   if (!(access & LOONG_CPU_UNSYNCHRONIZED)) {
      bool busy = true;
      ret = loonggpu_bo_wait_for_idle(bo->handle, timeout_ns, &busy);
      if (!ret && busy) ret = -ETIME;
   }
   /* Local use tracking is not a cross-process cache coherency protocol.
    * Shared storage participates in dma-buf START/END CPU access as well. */
   if (!ret && loonggpu_bo_is_shared(bo->handle)) {
      uint32_t fd = 0;
      ret = loonggpu_bo_export(bo->handle, loonggpu_bo_handle_type_dma_buf_fd, &fd);
      if (!ret) {
         lease->dma_buf_fd = (int)fd;
         ret = loong_drm_cpu_access_sync(lease, true);
      }
   }
   if (ret) {
      loong_drm_cpu_access_drop(lease);
      return ret;
   }
   atomic_thread_fence(memory_order_seq_cst);
   *out = lease;
   return 0;
}

/* Longest this file waits for the GPU to retire a BO before it tears the BO's
 * VA mapping down.  Bounded on purpose: a wedged device already fails the
 * wait fast (the kernel retires the ring's fences with -ECANCELED), and an
 * unbounded wait would turn a broken GPU into an unkillable process. */
#define LOONG_DRM_RETIRE_TIMEOUT_NS (5ull * 1000 * 1000 * 1000)

/* Wait for the GPU to retire its use of @bo.
 *
 * Tearing a VA mapping down (LOONGGPU_VA_OP_UNMAP) or closing a GEM handle
 * (which makes the kernel clear the BO's PTEs in
 * loonggpu_gem_object_close()) while the GPU can still read that VA clears
 * the PTE for a VA that is still referenced; the engine walks it a moment
 * later and raises VM_CONTEXT1_PROTECTION_FAULT, and because a reported fault
 * leaves the engine waiting for the host, the ring only recovers through its
 * job timeout.  Ordering the teardown after the BO's fences removes the
 * window; poll first so the uncontended case (the BO is already idle) costs
 * one ioctl and no wait.
 *
 * A failure to retire transfers the BO and every remaining VA edge to the
 * winsys cleanup worker.  An error fence is not evidence that DMA stopped.
 */
static bool
loong_drm_bo_wait_retired(struct loong_drm_bo *bo)
{
   bool busy = false;
   int ret;

   if (!bo || !bo->handle)
      return true;

   /*
    * "Could not ask" is not "idle".
    *
    * An -EINTR (the kernel's wait is interruptible) or a timeout must not fall
    * through to closing the handle or caching it for reuse: that clears the
    * BO's page-table entries or hands the same memory to another buffer while
    * the GPU may still be reading it, and the result is a translation that no
    * longer exists, reported after a page-table clear.  Reporting "not retired"
    * costs a leaked handle in the rare failing case, which is far cheaper than
    * a wedged ring.
    */
   ret = loonggpu_bo_wait_for_idle(bo->handle, 0, &busy);
   if (!ret && !busy)
      return true;
   if (ret) {
      fprintf(stderr,
              "loong: cannot tell whether BO %p is idle (%d); keeping its "
              "mapping and its handle\n",
              (void *)bo->handle, ret);
      return false;
   }

   ret = loonggpu_bo_wait_for_idle(bo->handle, LOONG_DRM_RETIRE_TIMEOUT_NS,
                                   &busy);
   if (!ret && !busy)
      return true;
   fprintf(stderr,
           "loong: BO %p still in use before unmap/close (%d, busy=%d); "
           "leaving the mapping to the kernel\n",
           (void *)bo->handle, ret, busy);
   return false;
}

static int
loong_drm_bo_unmap(struct loong_bo *bo)
{
   if (!bo)
      return -EINVAL;
   errno = 0;
   const int ret = loonggpu_bo_cpu_unmap(((struct loong_drm_bo *)bo)->handle);
   if (ret && getenv("LOONGVK_ERR_SITE"))
      fprintf(stderr,
              "loongvk: FN@bo_cpu_unmap ret=%d errno=%d (%s) size=%llu\n", ret,
              errno, strerror(errno),
              (unsigned long long)((struct loong_drm_bo *)bo)->size);
   return ret;
}

static uint64_t
loong_drm_bo_get_size(struct loong_bo *bo)
{
   return bo ? ((struct loong_drm_bo *)bo)->size : 0;
}

static void loong_va_live_remove(uint64_t start, uint64_t end);

/* Only mutate the local ownership graph after the kernel accepted UNMAP.
 * A failed ioctl leaves the BO, VA and mapping array intact for retry. */
static bool
loong_drm_bo_unmap_remaining_locked(struct loong_drm_bo *bo)
{
   if (bo->submit_leases || bo->cpu_readers || bo->cpu_writer ||
       bo->cpu_cleanup_pending) return false;
   while (bo->mapping_count) {
      struct loong_drm_va *va = bo->mappings[bo->mapping_count - 1];
      if (va->mapped_bo == bo) {
         int ret = loonggpu_bo_va_op(bo->handle, va->mapped_offset,
                                    va->mapped_size, va->address, 0,
                                    LOONGGPU_VA_OP_UNMAP);
         loong_drm_dump_va_event("unmap", bo, va, va->mapped_offset,
                                 va->mapped_size, 0, ret);
         if (ret)
            return false;
         va->mapped_bo = NULL;
         va->mapped_offset = 0;
         va->mapped_size = 0;
         va->mapped_access = 0;
      } else if (va->mapped_bo || !va->release_requested) {
         /* Only a failed VA allocator release may leave an unmapped VA in
          * this list.  Do not silently forget any other inconsistent edge. */
         return false;
      }
      if (va->release_requested) {
         if (loonggpu_va_range_free(va->handle))
            return false;
         loong_va_live_remove(va->address, va->address + va->size);
         struct loong_drm_winsys *ws = va->ws;
         FREE(va);
         loong_drm_ws_unref(ws);
      } else {
         va->owner_bo = NULL;
      }
      bo->mappings[--bo->mapping_count] = NULL;
   }
   return true;
}

static bool
loong_drm_bo_unmap_remaining(struct loong_drm_bo *bo)
{
   simple_mtx_lock(&bo->ws->binding_lock);
   bool released = loong_drm_bo_unmap_remaining_locked(bo);
   simple_mtx_unlock(&bo->ws->binding_lock);
   return released;
}

/* LOONG_BO_TRACE=1: name every wrapper lifetime event with the wrapper, its
 * handle, its refcount and the caller tag.  The interesting case is a release
 * that frees the handle while a binding still names the wrapper. */
static void
loong_drm_bo_trace(const struct loong_drm_bo *bo, const char *event)
{
   if (!lco_env_flag("LOONG_BO_TRACE"))
      return;
   fprintf(stderr,
           "botrace %-14s bo=%p handle=%p refs=%u retiring=%d mappings=%u\n",
           event, (const void *)bo, (void *)bo->handle, bo->refs,
           (int)bo->retiring, bo->mapping_count);
}


static bool
loong_drm_bo_try_release(struct loong_drm_bo *bo)
{
   bool busy = true;
   if (loonggpu_bo_wait_for_idle(bo->handle, 0, &busy) || busy)
      return false;
   if (!loong_drm_bo_unmap_remaining(bo))
      return false;
   struct loong_drm_winsys *ws = bo->ws;
   loong_drm_bo_unregister(bo);
   /* Keep the handle for a private, never-shared BO of the same shape; the
    * kernel already reports it idle, so the pages are safe to hand out again
    * and skipping GEM_CREATE is what makes the hand-out cheap.  A shared
    * backing is closed here instead: its identity belongs to whoever imported
    * or exported it, and local idleness says nothing about that. */
   simple_mtx_lock(&ws->bo_cache_lock);
   bool cacheable =
      loong_drm_bo_cache_enabled(ws->no_bo_cache) && !bo->imported &&
      !__atomic_load_n(&bo->exported, __ATOMIC_ACQUIRE) &&
      !__atomic_load_n(&bo->scanout, __ATOMIC_ACQUIRE) &&
      /* No client left to hand it to, and a real shape to key on. */
      atomic_load_explicit(&ws->clients, memory_order_relaxed) > 0 &&
      bo->size && bo->alignment &&
      ws->bo_cache_count < LOONG_DRM_BO_CACHE_ENTRIES &&
      ws->bo_cache_bytes + bo->size <= LOONG_DRM_BO_CACHE_BYTES;
   if (cacheable) {
      struct loong_drm_bo_cache_entry *entry =
         &ws->bo_cache[ws->bo_cache_count++];
      entry->handle = bo->handle;
      entry->gem_handle = bo->gem_handle;
      entry->size = bo->size;
      entry->alignment = bo->alignment;
      entry->flags = bo->flags;
      entry->domain = bo->domain;
      ws->bo_cache_bytes += bo->size;
   }
   simple_mtx_unlock(&ws->bo_cache_lock);
   if (!cacheable)
      loonggpu_bo_free(bo->handle);
   FREE(bo);
   loong_drm_ws_unref(ws);
   return true;
}

static void *
loong_drm_cleanup_worker(void *opaque)
{
   struct loong_drm_cleanup_thread *worker = opaque;
   struct loong_drm_winsys *ws = worker->ws;
   for (;;) {
      pthread_mutex_lock(&ws->cleanup_lock);
      /* Unknown execution outcomes do not permit reclaiming deferred BOs.
       * Leave them owned by the session when unload stops polling.
       */
      if (ws->cleanup_stop) {
         ws->cleanup_worker_active = false;
         pthread_cond_broadcast(&ws->cleanup_cond);
         pthread_mutex_unlock(&ws->cleanup_lock);
         break;
      }
      struct loong_drm_bo *bo = ws->cleanup_bos;
      struct loong_drm_fence *fence = ws->pending_results;
      struct loong_cpu_lease *cpu = ws->pending_cpu;
      if (!bo && !fence && !cpu && !ws->pending_result_count) {
         ws->cleanup_worker_active = false;
         pthread_cond_broadcast(&ws->cleanup_cond);
         pthread_mutex_unlock(&ws->cleanup_lock);
         break;
      }
      if (bo) {
         ws->cleanup_bos = bo->cleanup_next;
         bo->cleanup_next = NULL;
      }
      if (fence) {
         ws->pending_results = fence->result_next;
         fence->result_next = NULL;
      }
      if (cpu) {
         ws->pending_cpu = cpu->next;
         cpu->next = NULL;
      }
      pthread_mutex_unlock(&ws->cleanup_lock);

      bool result_done = fence && loong_drm_result_poll(fence);
      bool bo_done = bo && loong_drm_bo_try_release(bo);
      bool cpu_done = cpu && loong_drm_cpu_access_finish(cpu);

      pthread_mutex_lock(&ws->cleanup_lock);
      if (bo && !bo_done) {
         struct loong_drm_bo **tail = &ws->cleanup_bos;
         while (*tail) tail = &(*tail)->cleanup_next;
         *tail = bo;
      }
      if (fence) {
         if (result_done) {
            assert(ws->pending_result_count && fence->queue->pending_results);
            ws->pending_result_count--;
            fence->queue->pending_results--;
         } else {
            struct loong_drm_fence **tail = &ws->pending_results;
            while (*tail) tail = &(*tail)->result_next;
            *tail = fence;
         }
      }
      if (cpu && !cpu_done) {
         struct loong_cpu_lease **tail = &ws->pending_cpu;
         while (*tail) tail = &(*tail)->next;
         *tail = cpu;
      }
      if ((bo && !bo_done) || (fence && !result_done) ||
          (cpu && !cpu_done) ||
          (!bo && !fence && ws->pending_result_count)) {
         struct timespec deadline;
         clock_gettime(CLOCK_REALTIME, &deadline);
         deadline.tv_nsec += 10000000;
         if (deadline.tv_nsec >= 1000000000) {
            deadline.tv_sec++;
            deadline.tv_nsec -= 1000000000;
         }
         /* Poll cadence only; no timeout establishes execution outcome. */
         pthread_cond_timedwait(&ws->cleanup_cond, &ws->cleanup_lock, &deadline);
      }
      pthread_mutex_unlock(&ws->cleanup_lock);
      if (result_done) {
         struct loong_fence *ref = (struct loong_fence *)fence;
         loong_drm_fence_reference(&ref, NULL);
      }
   }
   pthread_mutex_lock(&cleanup_threads_lock);
   worker->ws = NULL;
   pthread_mutex_unlock(&cleanup_threads_lock);
   loong_drm_ws_unref(ws);
   return NULL;
}

/* Join outside the registry lock: the return path can still be clearing ws.
 * An entry with ws == NULL no longer acquires any session's cleanup_lock.
 */
static void
loong_drm_cleanup_reap(void)
{
   for (;;) {
      pthread_mutex_lock(&cleanup_threads_lock);
      struct loong_drm_cleanup_thread **link = &cleanup_threads;
      while (*link && (*link)->ws)
         link = &(*link)->next;
      struct loong_drm_cleanup_thread *worker = *link;
      if (worker)
         *link = worker->next;
      pthread_mutex_unlock(&cleanup_threads_lock);
      if (!worker)
         return;
      pthread_join(worker->thread, NULL);
      FREE(worker);
   }
}

/* cleanup_lock held. Starting before ioctl makes thread creation failure a
 * definite rejection. The reservation keeps the worker alive until publish. */
static int
loong_drm_cleanup_start_locked(struct loong_drm_winsys *ws)
{
   if (ws->cleanup_stop)
      return -ECANCELED;
   if (ws->cleanup_worker_active) return 0;
   loong_drm_cleanup_reap();
   struct loong_drm_cleanup_thread *worker = CALLOC_STRUCT(loong_drm_cleanup_thread);
   if (!worker)
      return -ENOMEM;
   worker->ws = ws;
   loong_drm_ws_ref(ws);
   /* The worker first acquires cleanup_lock, still held by this caller, so its
    * registry entry and active flag are published before it can finish.
    */
   pthread_mutex_lock(&cleanup_threads_lock);
   int error = pthread_create(&worker->thread, NULL, loong_drm_cleanup_worker,
                              worker);
   if (!error) {
      worker->next = cleanup_threads;
      cleanup_threads = worker;
      ws->cleanup_worker_active = true;
   }
   pthread_mutex_unlock(&cleanup_threads_lock);
   if (error) {
      loong_drm_ws_unref(ws);
      FREE(worker);
      return -error;
   }
   return 0;
}

/* Stop polling; the caller joins the independent thread handle. */
static void
loong_drm_cleanup_stop_session(struct loong_drm_winsys *ws)
{
   pthread_mutex_lock(&ws->cleanup_lock);
   ws->cleanup_stop = true;
   pthread_cond_broadcast(&ws->cleanup_cond);
   pthread_mutex_unlock(&ws->cleanup_lock);
}


/* dlclose can run while the process continues. Neither an idle flag nor a
 * timed wait establishes that a thread has left the driver's executable text.
 * Join every worker, including tails whose sessions have already been freed.
 */
__attribute__((destructor)) static void
loong_drm_winsys_shutdown(void)
{
   for (;;) {
      pthread_mutex_lock(&cleanup_threads_lock);
      struct loong_drm_cleanup_thread *worker = cleanup_threads;
      struct loong_drm_winsys *ws = worker ? worker->ws : NULL;
      if (worker)
         cleanup_threads = worker->next;
      if (ws)
         loong_drm_ws_ref(ws);
      pthread_mutex_unlock(&cleanup_threads_lock);
      if (!worker)
         break;
      if (ws)
         loong_drm_cleanup_stop_session(ws);
      pthread_join(worker->thread, NULL);
      FREE(worker);
      if (ws)
         loong_drm_ws_unref(ws);
   }
}


static void
loong_drm_bo_defer(struct loong_drm_bo *bo)
{
   struct loong_drm_winsys *ws = bo->ws;
   pthread_mutex_lock(&ws->cleanup_lock);
   bo->cleanup_next = ws->cleanup_bos;
   ws->cleanup_bos = bo;
   if (loong_drm_cleanup_start_locked(ws))
      fprintf(stderr, "loong: cleanup worker unavailable; retaining BO and VA\n");
   pthread_cond_signal(&ws->cleanup_cond);
   pthread_mutex_unlock(&ws->cleanup_lock);
}

static int
loong_drm_bo_cpu_access_end(struct loong_cpu_lease *lease)
{
   if (!lease) return 0;
   atomic_thread_fence(memory_order_seq_cst);
   struct loong_drm_winsys *ws = lease->bo->ws;
   int ret = loong_drm_cpu_access_sync(lease, false);
   if (!ret) {
      loong_drm_cpu_access_drop(lease);
      return 0;
   }
   /* END failure keeps the mapping/cache ownership and exclusion intact. No
    * caller-side allocation is needed to transfer it to deferred cleanup. */
   simple_mtx_lock(&ws->binding_lock);
   lease->cleanup_pending = true;
   lease->bo->cpu_cleanup_pending++;
   simple_mtx_unlock(&ws->binding_lock);
   pthread_mutex_lock(&ws->cleanup_lock);
   struct loong_cpu_lease **cpu_tail = &ws->pending_cpu;
   while (*cpu_tail) cpu_tail = &(*cpu_tail)->next;
   *cpu_tail = lease;
   if (loong_drm_cleanup_start_locked(ws))
      fprintf(stderr, "loong: retaining failed CPU access cleanup\n");
   pthread_cond_signal(&ws->cleanup_cond);
   pthread_mutex_unlock(&ws->cleanup_lock);
   return ret;
}

static void
loong_drm_bo_destroy(struct loong_bo *bo_base)
{
   if (!bo_base) return;
   struct loong_drm_bo *bo = (struct loong_drm_bo *)bo_base;
   loong_drm_bo_trace(bo, "destroy");
   simple_mtx_lock(&bo->ws->bo_cache_lock);
   assert(bo->refs && !bo->retiring);
   bool release = --bo->refs == 0;
   if (release) bo->retiring = true;
   simple_mtx_unlock(&bo->ws->bo_cache_lock);
   if (!release) return;
   /* Destruction can run inside the shared result worker. A five-second BO
    * wait here would stall unrelated queue result caching and final-frame
    * cleanup. The worker owns non-idle objects and only polls retirement. */
   if (!loong_drm_bo_try_release(bo)) loong_drm_bo_defer(bo);
}

/*
 * The live-VA registry.
 *
 * Every address the driver hands the GPU has to be inside one of these ranges;
 * an address that is merely *in range* but no longer owned is exactly what the
 * kernel reports as a fault at an unmapped address.  The registry is
 * process-global because the VA space is, and a
 * linear scan over a few hundred live ranges costs less than the submission it
 * guards.
 */
#define LOONG_VA_LIVE_MAX 8192
static struct {
   uint64_t start, end;
} loong_va_live[LOONG_VA_LIVE_MAX];
static unsigned loong_va_live_count;

static bool
loong_va_live_add(uint64_t start, uint64_t end)
{
   simple_mtx_lock(&loong_drm_global_va_lock);
   if (loong_va_live_count >= LOONG_VA_LIVE_MAX) {
      simple_mtx_unlock(&loong_drm_global_va_lock);
      return false;
   }
   loong_va_live[loong_va_live_count].start = start;
   loong_va_live[loong_va_live_count].end = end;
   loong_va_live_count++;
   simple_mtx_unlock(&loong_drm_global_va_lock);
   return true;
}

static void
loong_va_live_remove(uint64_t start, uint64_t end)
{
   simple_mtx_lock(&loong_drm_global_va_lock);
   for (unsigned i = 0; i < loong_va_live_count; ++i) {
      if (loong_va_live[i].start == start && loong_va_live[i].end == end) {
         loong_va_live[i] = loong_va_live[--loong_va_live_count];
         break;
      }
   }
   simple_mtx_unlock(&loong_drm_global_va_lock);
}

bool
loong_drm_va_is_live(uint64_t address)
{
   if (!address)
      return false;
   simple_mtx_lock(&loong_drm_global_va_lock);
   bool live = false;
   for (unsigned i = 0; i < loong_va_live_count; ++i)
      if (address >= loong_va_live[i].start && address < loong_va_live[i].end)
         live = true;
   simple_mtx_unlock(&loong_drm_global_va_lock);
   return live;
}

static int
loong_drm_va_alloc(struct loong_winsys *ws_base, uint64_t size,
                   uint64_t alignment, struct loong_va **out,
                   uint64_t *address)
{
   if (out)
      *out = NULL;
   if (address)
      *address = 0;
   if (!ws_base || !out || !address || !size || !alignment ||
       (alignment & (alignment - 1)))
      return -EINVAL;

   struct loong_drm_winsys *ws = loong_drm_winsys(ws_base);
   struct loong_drm_va *va = CALLOC_STRUCT(loong_drm_va);
   if (!va)
      return -ENOMEM;

   simple_mtx_lock(&loong_drm_global_va_lock);
   if (!loong_drm_global_va_initialized) {
      loong_drm_next_graphics_va = loong_drm_graphics_va_start();
      loong_drm_global_va_initialized = true;
   }
   if (loong_drm_next_graphics_va > UINT64_MAX - (alignment - 1)) {
      simple_mtx_unlock(&loong_drm_global_va_lock);
      FREE(va);
      return -ERANGE;
   }
   uint64_t required = (loong_drm_next_graphics_va + alignment - 1) &
                       ~(alignment - 1);
   if (required > UINT64_MAX - size) {
      simple_mtx_unlock(&loong_drm_global_va_lock);
      FREE(va);
      return -ERANGE;
   }
   int ret = loonggpu_va_range_alloc(
      ws->device, loonggpu_gpu_va_range_general, size, alignment, required,
      &va->address, &va->handle, 0);
   if (!ret) {
      /* Never move the process-global bump backwards.  The range manager is
       * free to satisfy the hint at a *different* address (it owns the VA
       * space and may return a lower one), and assigning that address
       * directly re-issues every VA between it and the previous bump - two
       * live BOs then hold the same address, the second GEM_VA MAP is
       * rejected by the kernel's per-VM tree ("bo ... va ... conflict with
       * ..." in dmesg) and the BO the driver believes is mapped is not, so
       * the GPU faults on an unmapped range.  Monotonic is the only safe
       * rule for an allocator that never recycles. */
      const uint64_t end = va->address + size;
      if (end > loong_drm_next_graphics_va)
         loong_drm_next_graphics_va = end;
   }
   simple_mtx_unlock(&loong_drm_global_va_lock);
   if (ret || !va->handle) {
      FREE(va);
      return ret ? ret : -EIO;
   }
   if (va->address > UINT64_MAX - size) {
      loonggpu_va_range_free(va->handle);
      FREE(va);
      return -ERANGE;
   }
   /*
    * The whole submission path assumes no allocation is ever mapped at or
    * below the graphics VA base: every descriptor check, the address audit and
    * the kernel's own "zero page-directory base" guard are written on that
    * assumption.  The range manager owns the space and is free to satisfy the
    * hint elsewhere, so verify the answer instead of trusting it - an address
    * below the base would map a buffer the client VM cannot reach, and the
    * first surface at VA 0 shows up later as a protection fault at address 0.
    */
   if (va->address < LOONG_DRM_DEFAULT_GRAPHICS_VA) {
      static unsigned reported;

      if (reported++ < 8)
         fprintf(stderr,
                 "loong: VA range manager returned 0x%016" PRIx64
                 " for a %" PRIu64 "-byte allocation, below the 0x%016" PRIx64
                 " graphics VA base; refusing the allocation\n",
                 va->address, size, LOONG_DRM_DEFAULT_GRAPHICS_VA);
      loonggpu_va_range_free(va->handle);
      FREE(va);
      return -EIO;
   }

   va->ws = ws;
   va->size = size;
   if (!loong_va_live_add(va->address, va->address + size)) {
      loonggpu_va_range_free(va->handle);
      FREE(va);
      return -ENOSPC;
   }
   *address = va->address;
   *out = (struct loong_va *)va;
   loong_drm_ws_ref(ws);
   return 0;
}

static int
loong_drm_va_alloc_fixed(struct loong_winsys *ws_base, uint64_t size,
                         uint64_t alignment, uint64_t address,
                         struct loong_va **out)
{
   if (out)
      *out = NULL;
   if (!ws_base || !out || !size || !alignment ||
       (alignment & (alignment - 1)) || (address & (alignment - 1)))
      return -EINVAL;

   struct loong_drm_winsys *ws = loong_drm_winsys(ws_base);
   struct loong_drm_va *va = CALLOC_STRUCT(loong_drm_va);
   if (!va)
      return -ENOMEM;

   uint64_t allocated = 0;
   simple_mtx_lock(&loong_drm_global_va_lock);
   int ret = loonggpu_va_range_alloc(
      ws->device, loonggpu_gpu_va_range_general, size, alignment, address,
      &allocated, &va->handle, 0);
   simple_mtx_unlock(&loong_drm_global_va_lock);
   if (ret || !va->handle || allocated != address) {
      if (va->handle)
         loonggpu_va_range_free(va->handle);
      FREE(va);
      return ret ? ret : -ERANGE;
   }
   if (allocated > UINT64_MAX - size) {
      loonggpu_va_range_free(va->handle);
      FREE(va);
      return -ERANGE;
   }

   va->ws = ws;
   va->address = allocated;
   va->size = size;
   if (!loong_va_live_add(va->address, va->address + size)) {
      loonggpu_va_range_free(va->handle);
      FREE(va);
      return -ENOSPC;
   }
   *out = (struct loong_va *)va;
   loong_drm_ws_ref(ws);
   return 0;
}

static int
loong_drm_va_free(struct loong_va *va_base)
{
   if (!va_base)
      return -EINVAL;

   struct loong_drm_va *va = (struct loong_drm_va *)va_base;
   struct loong_drm_winsys *ws = va->ws;
   simple_mtx_lock(&ws->binding_lock);
   if (va->owner_bo || va->mapped_bo) {
      /* A void BO destroy may still need to retry UNMAP.  Transfer the VA's
       * final release to that BO instead of letting a caller discard the
       * pointer while a kernel mapping still exists. */
      va->release_requested = true;
      simple_mtx_unlock(&ws->binding_lock);
      return 0;
   }

   int ret = loonggpu_va_range_free(va->handle);
   if (!ret) {
      loong_va_live_remove(va->address, va->address + va->size);
      FREE(va);
   }
   simple_mtx_unlock(&ws->binding_lock);
   if (!ret) loong_drm_ws_unref(ws);
   return ret;
}

static bool
loong_drm_binding_valid(struct loong_drm_bo *bo, struct loong_drm_va *va,
                        uint64_t offset, uint64_t size)
{
   return bo && va && bo->ws == va->ws && size && offset <= bo->size &&
          size <= bo->size - offset && size <= va->size;
}

static int
loong_drm_bo_va_map_locked(struct loong_bo *bo_base, uint64_t offset, uint64_t size,
                    struct loong_va *va_base, unsigned access)
{
   struct loong_drm_bo *bo = (struct loong_drm_bo *)bo_base;
   struct loong_drm_va *va = (struct loong_drm_va *)va_base;
   const unsigned valid_access =
      LOONG_VA_READ | LOONG_VA_WRITE | LOONG_VA_EXECUTE;
   if (!loong_drm_binding_valid(bo, va, offset, size) || !access ||
       (access & ~valid_access) || va->owner_bo || va->mapped_bo ||
       va->release_requested)
      return -EINVAL;

   /* Do not send a fifth MAP to the kernel when its ownership cannot be
    * recorded locally.  Otherwise VA teardown dereferences a BO which has
    * already been destroyed through another mapping. */
   if (bo->mapping_count == LOONG_BO_MAX_MAPPINGS)
      return -ENOSPC;

   uint64_t flags = 0;
   if (access & LOONG_VA_READ)
      flags |= LOONGGPU_VM_PAGE_READABLE;
   if (access & LOONG_VA_WRITE)
      flags |= LOONGGPU_VM_PAGE_WRITEABLE;
   if (access & LOONG_VA_EXECUTE)
      flags |= LOONGGPU_VM_PAGE_EXECUTABLE;

   int ret = loonggpu_bo_va_op(bo->handle, offset, size, va->address, flags,
                               LOONGGPU_VA_OP_MAP);
   loong_drm_dump_va_event("map", bo, va, offset, size, access, ret);
   if (loong_drm_dump_vamap)
      fprintf(stderr, "loong: vamap size=%llu flags=%llx addr=%llx ret=%d\n",
              (unsigned long long)size, (unsigned long long)flags,
              (unsigned long long)va->address, ret);
   if (ret)
      return ret;

   va->mapped_bo = bo;
   va->owner_bo = bo;
   va->mapped_offset = offset;
   va->mapped_size = size;
   va->mapped_access = access;
   bo->mappings[bo->mapping_count++] = va;
   return 0;
}

static int
loong_drm_bo_va_map(struct loong_bo *bo_base, uint64_t offset, uint64_t size,
                    struct loong_va *va_base, unsigned access)
{
   if (!bo_base) return -EINVAL;
   struct loong_drm_bo *bo = (struct loong_drm_bo *)bo_base;
   simple_mtx_lock(&bo->ws->binding_lock);
   int ret = loong_drm_bo_va_map_locked(bo_base, offset, size, va_base, access);
   simple_mtx_unlock(&bo->ws->binding_lock);
   return ret;
}

static int
loong_drm_bo_va_unmap_locked(struct loong_bo *bo_base, uint64_t offset,
                      uint64_t size, struct loong_va *va_base)
{
   struct loong_drm_bo *bo = (struct loong_drm_bo *)bo_base;
   struct loong_drm_va *va = (struct loong_drm_va *)va_base;
   if (!loong_drm_binding_valid(bo, va, offset, size) ||
       va->mapped_bo != bo || va->mapped_offset != offset ||
       va->mapped_size != size)
      return -EINVAL;
   if (bo->submit_leases || bo->cpu_readers || bo->cpu_writer ||
       bo->cpu_cleanup_pending) return -EBUSY;

   int ret;
   ret = loonggpu_bo_va_op(bo->handle, offset, size, va->address, 0,
                           LOONGGPU_VA_OP_UNMAP);
   loong_drm_dump_va_event("unmap", bo, va, offset, size, 0, ret);
   if (ret)
      return ret;

   va->mapped_bo = NULL;
   va->mapped_offset = 0;
   va->mapped_size = 0;
   va->mapped_access = 0;
   if (va->release_requested) {
      ret = loonggpu_va_range_free(va->handle);
      /* Preserve the unmapped edge for the cleanup worker on failure. */
      if (ret) return ret;
   }
   va->owner_bo = NULL;
   for (unsigned i = 0; i < bo->mapping_count; ++i) {
      if (bo->mappings[i] == va) {
         bo->mappings[i] = bo->mappings[--bo->mapping_count];
         bo->mappings[bo->mapping_count] = NULL;
         break;
      }
   }
   if (va->release_requested) {
      loong_va_live_remove(va->address, va->address + va->size);
      struct loong_drm_winsys *ws = va->ws;
      FREE(va);
      loong_drm_ws_unref(ws);
   }
   return ret;
}

static int
loong_drm_bo_va_unmap(struct loong_bo *bo_base, uint64_t offset,
                      uint64_t size, struct loong_va *va_base)
{
   struct loong_drm_va *va = (struct loong_drm_va *)va_base;
   /* Ask the VA first, because the wrapper may already be gone: a client can
    * free the memory before it destroys the buffers bound to it, and
    * loong_drm_bo_try_release has then already unmapped every remaining edge
    * and freed the handle.  The VA outlives the wrapper on this path - the same
    * unbind frees it right after - so it answers the question safely. */
   if (!va || va->mapped_bo != (struct loong_drm_bo *)bo_base ||
       !va->mapped_size)
      return -EINVAL;
   struct loong_drm_bo *bo = (struct loong_drm_bo *)bo_base;
   loong_drm_bo_trace(bo, "va_unmap");
   if (!loong_drm_binding_valid(bo, va, offset, size))
      return -EINVAL;
   if (bo->magic != LOONG_BO_MAGIC || !bo->handle) {
      fprintf(stderr, "loong: va_unmap on a dead BO wrapper (bo=%p magic=0x%08x "
                      "refs=%u retiring=%d); dropping the edge\n",
              (void *)bo, bo->magic, bo->refs, (int)bo->retiring);
      return -EINVAL;
   }
   simple_mtx_lock(&bo->ws->binding_lock);
   uint64_t generation = bo->access_generation;
   bool preparing = bo->submit_leases != 0;
   simple_mtx_unlock(&bo->ws->binding_lock);
   if (preparing) return -EBUSY;
   /* Never wait for GPU progress under the graph lock. A submission which
    * starts and finishes acceptance during the wait invalidates this check,
    * even after its provisional lease has been removed. */
   if (!loong_drm_bo_wait_retired(bo)) return -EBUSY;
   simple_mtx_lock(&bo->ws->binding_lock);
   int ret = bo->access_generation != generation ? -EAGAIN :
      loong_drm_bo_va_unmap_locked(bo_base, offset, size, va_base);
   simple_mtx_unlock(&bo->ws->binding_lock);
   return ret;
}

/* Fixed-address objects are a per-kernel-VM resource.  DRM gives every
 * open() its own VM, but loong_drm_winsys_create() dups the caller's fd, so
 * every winsys built from one fd shares a single VM; the kernel's per-VM
 * mapping tree rejects a second mapping of an address, and the texture unit
 * only accepts the border-colour table at the fixed
 * LOONG_BORDER_TABLE_ADDRESS.  Without a singleton the second screen
 * created from one fd maps that address again, the MAP is rejected ("bo ...
 * va ... conflict with ..." in dmesg), its border table cannot be set up and
 * loong_screen_create() returns NULL.  The canonical libdrm device identifies
 * the VM; its BO/VA
 * children retain the session until the last fixed-object user drops it. */
struct loong_drm_fixed {
   struct loong_drm_fixed *next;
   loonggpu_device_handle device;
   uint64_t address;
   uint64_t size;
   struct loong_drm_bo *bo;
   struct loong_drm_va *va;
   unsigned refs;
   enum {
      LOONG_DRM_FIXED_INITIALIZING,
      LOONG_DRM_FIXED_READY,
      LOONG_DRM_FIXED_FAILED,
   } state;
   int init_error;
   unsigned waiters;
   util_semaphore ready;
   /* Serializes table writes and the submissions that consume them across
    * every winsys sharing this VM. */
   simple_mtx_t lock;
};

static struct loong_drm_fixed *loong_drm_fixed_list;
static simple_mtx_t loong_drm_fixed_lock = SIMPLE_MTX_INITIALIZER;

static void
loong_drm_fixed_release(struct loong_drm_fixed *fixed)
{
   util_semaphore_destroy(&fixed->ready);
   simple_mtx_destroy(&fixed->lock);
   /* Transfer the complete VA edge to BO teardown. Failed UNMAP/free must
    * remain owned by the cleanup worker rather than losing the pointer. */
   if (fixed->va) {
      if (loong_drm_va_free((struct loong_va *)fixed->va)) {
         simple_mtx_lock(&fixed->bo->ws->binding_lock);
         fixed->va->release_requested = true;
         fixed->va->owner_bo = fixed->bo;
         assert(fixed->bo && fixed->bo->mapping_count < LOONG_BO_MAX_MAPPINGS);
         fixed->bo->mappings[fixed->bo->mapping_count++] = fixed->va;
         simple_mtx_unlock(&fixed->bo->ws->binding_lock);
      }
   }
   if (fixed->bo)
      loong_drm_bo_destroy((struct loong_bo *)fixed->bo);
   FREE(fixed);
}

/* Caller holds the registry lock; libdrm's canonical device identifies the
 * open file description without kcmp/ioctl while this lock is held. */
static struct loong_drm_fixed *
loong_drm_fixed_find(struct loong_drm_winsys *ws, uint64_t address)
{
   for (struct loong_drm_fixed *e = loong_drm_fixed_list; e; e = e->next)
      if (e->device == ws->device && e->address == address)
         return e;
   return NULL;
}

static bool
loong_drm_fixed_drop_locked(struct loong_drm_fixed *e)
{
   assert(e->refs);
   if (--e->refs)
      return false;
   struct loong_drm_fixed **link = &loong_drm_fixed_list;
   while (*link && *link != e)
      link = &(*link)->next;
   assert(*link == e);
   *link = e->next;
   return true;
}

static int
loong_drm_fixed_bo_get(struct loong_winsys *ws_base, uint64_t address,
                       uint64_t size, uint64_t alignment,
                       struct loong_bo **out_bo, struct loong_va **out_va,
                       simple_mtx_t **out_lock, bool *created)
{
   if (out_bo) *out_bo = NULL;
   if (out_va) *out_va = NULL;
   if (out_lock) *out_lock = NULL;
   if (created) *created = false;
   if (!ws_base || !out_bo || !out_va || !size || size > SIZE_MAX ||
       !alignment || (alignment & (alignment - 1)) ||
       (address & (alignment - 1)))
      return -EINVAL;
   struct loong_drm_winsys *ws = loong_drm_winsys(ws_base);
   struct loong_drm_fixed *candidate = NULL;
   struct loong_drm_fixed *e;

retry:
   simple_mtx_lock(&loong_drm_fixed_lock);
   e = loong_drm_fixed_find(ws, address);
   if (e) {
      if (e->size < size) {
         simple_mtx_unlock(&loong_drm_fixed_lock);
         if (candidate) loong_drm_fixed_release(candidate);
         return -EINVAL; /* Never publish a second mapping at this address. */
      }
      e->refs++;
      if (e->state == LOONG_DRM_FIXED_INITIALIZING) {
         e->waiters++;
         simple_mtx_unlock(&loong_drm_fixed_lock);
         if (candidate) loong_drm_fixed_release(candidate);
         util_semaphore_wait(&e->ready);
         simple_mtx_lock(&loong_drm_fixed_lock);
      } else if (candidate) {
         /* Candidate owns no BO/VA, so no blocking cleanup is necessary. */
         simple_mtx_unlock(&loong_drm_fixed_lock);
         loong_drm_fixed_release(candidate);
         simple_mtx_lock(&loong_drm_fixed_lock);
      }
      int ret = e->state == LOONG_DRM_FIXED_READY ? 0 : e->init_error;
      if (ret) {
         bool release = loong_drm_fixed_drop_locked(e);
         simple_mtx_unlock(&loong_drm_fixed_lock);
         if (release) loong_drm_fixed_release(e);
         return ret;
      }
      *out_bo = (struct loong_bo *)e->bo;
      *out_va = (struct loong_va *)e->va;
      if (out_lock) *out_lock = &e->lock;
      simple_mtx_unlock(&loong_drm_fixed_lock);
      return 0;
   }
   if (!candidate) {
      simple_mtx_unlock(&loong_drm_fixed_lock);
      candidate = CALLOC_STRUCT(loong_drm_fixed);
      if (!candidate) return -ENOMEM;
      candidate->device = ws->device;
      candidate->address = address;
      candidate->size = size;
      candidate->state = LOONG_DRM_FIXED_INITIALIZING;
      candidate->refs = 1;
      util_semaphore_init(&candidate->ready, 0);
      simple_mtx_init(&candidate->lock, mtx_plain);
      goto retry; /* Recheck atomically with placeholder publication. */
   }
   e = candidate;
   e->next = loong_drm_fixed_list;
   loong_drm_fixed_list = e;
   simple_mtx_unlock(&loong_drm_fixed_lock);

   int ret = loong_drm_bo_create(ws_base, size, alignment, LOONG_BO_DOMAIN_GTT,
                                 LOONG_BO_CPU_ACCESS,
                                 (struct loong_bo **)&e->bo);
   void *map = NULL;
   if (!ret) ret = loong_drm_bo_map((struct loong_bo *)e->bo, &map);
   if (!ret) {
      if (!map) ret = -EIO;
      else memset(map, 0, size);
      int unmap_ret = loong_drm_bo_unmap((struct loong_bo *)e->bo);
      if (!ret) ret = unmap_ret;
   }
   if (!ret)
      ret = loong_drm_va_alloc_fixed(ws_base, size, alignment, address,
                                     (struct loong_va **)&e->va);
   if (!ret)
      ret = loong_drm_bo_va_map((struct loong_bo *)e->bo, 0, size,
                                (struct loong_va *)e->va,
                                LOONG_VA_READ | LOONG_VA_WRITE | LOONG_VA_EXECUTE);

   simple_mtx_lock(&loong_drm_fixed_lock);
   e->init_error = ret;
   e->state = ret ? LOONG_DRM_FIXED_FAILED : LOONG_DRM_FIXED_READY;
   unsigned waiters = e->waiters;
   e->waiters = 0;
   simple_mtx_unlock(&loong_drm_fixed_lock);
   /* Creator keeps its reference throughout the broadcast. The last waiter
    * cannot destroy the semaphore underneath a still-running signal. */
   while (waiters--) util_semaphore_signal(&e->ready);
   if (ret) {
      simple_mtx_lock(&loong_drm_fixed_lock);
      bool release = loong_drm_fixed_drop_locked(e);
      simple_mtx_unlock(&loong_drm_fixed_lock);
      if (release) loong_drm_fixed_release(e);
      return ret;
   }
   *out_bo = (struct loong_bo *)e->bo;
   *out_va = (struct loong_va *)e->va;
   if (out_lock) *out_lock = &e->lock;
   if (created) *created = true;
   return 0;
}

static void
loong_drm_fixed_bo_put(struct loong_winsys *ws_base, uint64_t address)
{
   if (!ws_base)
      return;

   struct loong_drm_winsys *ws = loong_drm_winsys(ws_base);
   struct loong_drm_fixed **link = &loong_drm_fixed_list;
   struct loong_drm_fixed *e = NULL;

   simple_mtx_lock(&loong_drm_fixed_lock);
   for (; *link; link = &(*link)->next) {
      if ((*link)->device == ws->device && (*link)->address == address) {
         e = *link;
         break;
      }
   }
   if (!e || --e->refs) {
      simple_mtx_unlock(&loong_drm_fixed_lock);
      return;
   }
   *link = e->next;
   simple_mtx_unlock(&loong_drm_fixed_lock);
   loong_drm_fixed_release(e);
}

static int
loong_drm_cs_context_create(struct loong_winsys *ws_base,
                            struct loong_cs_context **out)
{
   if (out)
      *out = NULL;
   if (!ws_base || !out)
      return -EINVAL;

   struct loong_drm_winsys *ws = loong_drm_winsys(ws_base);
   struct loong_drm_cs_context *context =
      CALLOC_STRUCT(loong_drm_cs_context);
   if (!context)
      return -ENOMEM;
   simple_mtx_init(&context->pool_lock, mtx_plain);
   context->pool_count = 0;

   int ret = loonggpu_cs_ctx_create(ws->device, &context->handle);
   if (ret || !context->handle) {
      simple_mtx_destroy(&context->pool_lock);
      FREE(context);
      return ret ? ret : -EIO;
   }

   long page_size = sysconf(_SC_PAGESIZE);
   if (page_size <= 0 || (page_size & (page_size - 1))) {
      ret = -EINVAL;
      goto fail_context;
   }

   ret = loong_drm_bo_create(ws_base, page_size, page_size,
                             LOONG_BO_DOMAIN_GTT, LOONG_BO_CPU_ACCESS,
                             (struct loong_bo **)&context->fence_bo);
   if (ret)
      goto fail_context;

   void *map = NULL;
   ret = loong_drm_bo_map((struct loong_bo *)context->fence_bo, &map);
   if (ret || !map) {
      ret = ret ? ret : -EIO;
      goto fail_fence_bo;
   }
   memset(map, 0, page_size);

   atomic_init(&context->reference, 1);
   context->ws = ws;
   context->fence_map = map;
   simple_mtx_init(&context->lock, mtx_plain);
   *out = (struct loong_cs_context *)context;
   loong_drm_ws_ref(ws);
   return 0;

fail_fence_bo:
   loong_drm_bo_destroy((struct loong_bo *)context->fence_bo);
fail_context:
   loonggpu_cs_ctx_free(context->handle);
   simple_mtx_destroy(&context->pool_lock);
   FREE(context);
   return ret;
}

static void
loong_drm_cs_context_add_reference(struct loong_drm_cs_context *context)
{
   atomic_fetch_add_explicit(&context->reference, 1, memory_order_relaxed);
}

static void
loong_drm_queues_destroy(struct loong_drm_cs_context *context)
{
   while (context->queues) {
      struct loong_drm_queue *q = context->queues;
      context->queues = q->next;
      if (q->timeline)
         loonggpu_cs_destroy_syncobj(context->ws->device, q->timeline);
      simple_mtx_destroy(&q->submit_lock);
      FREE(q);
   }
}

static int
loong_drm_cs_context_destroy(struct loong_cs_context *context_base)
{
   if (!context_base)
      return -EINVAL;

   struct loong_drm_cs_context *context =
      (struct loong_drm_cs_context *)context_base;
   if (atomic_fetch_sub_explicit(&context->reference, 1,
                                 memory_order_acq_rel) != 1)
      return 0;

   int ret = loonggpu_cs_ctx_free(context->handle);
   loong_drm_queues_destroy(context);
   int unmap_ret = loong_drm_bo_unmap((struct loong_bo *)context->fence_bo);
   if (!ret)
      ret = unmap_ret;
   loong_drm_bo_destroy((struct loong_bo *)context->fence_bo);
   /* Pooled syncobjs were never re-submitted: destroy them now. */
   for (unsigned i = 0; i < context->pool_count; ++i)
      loonggpu_cs_destroy_syncobj(context->ws->device, context->pool[i]);
   simple_mtx_destroy(&context->pool_lock);
   simple_mtx_destroy(&context->lock);
   struct loong_drm_winsys *ws = context->ws;
   FREE(context);
   loong_drm_ws_unref(ws);
   return ret;
}

static int loong_drm_context_check_health(struct loong_drm_cs_context *context);

/*
 * One place marks a context lost.
 *
 * The flag is read under context->lock by the submit and fence paths, and it is
 * permanent - a lost context is never revived, because the private IB bytes of
 * an unknown-acceptance submission must never be re-sent.  Keeping the write in
 * one function is what lets the -EAGAIN case below stay out of it.
 */
static void
loong_drm_context_mark_lost_locked(struct loong_drm_cs_context *context, int err,
                                   const char *what)
{
   if (!context || context->lost)
      return;
   context->lost = true;
   fprintf(stderr, "loong: %s reports the context lost (%d: %s)\n",
           what ? what : "submission", err, strerror(err < 0 ? -err : err));
}

/* Same, for the callers that do not already hold context->lock. */
static void
loong_drm_context_set_lost(struct loong_drm_cs_context *context, int err,
                           const char *what)
{
   if (!context)
      return;
   simple_mtx_lock(&context->lock);
   loong_drm_context_mark_lost_locked(context, err, what);
   simple_mtx_unlock(&context->lock);
}

static int
loong_drm_cs_context_query_reset(struct loong_cs_context *context_base,
                                 uint32_t *state, uint32_t *hangs)
{
   if (state)
      *state = 0;
   if (hangs)
      *hangs = 0;
   if (!context_base)
      return -EINVAL;

   struct loong_drm_cs_context *context =
      (struct loong_drm_cs_context *)context_base;
   int ret = loong_drm_context_check_health(context);
   if (ret == -ECANCELED) {
      if (state)
         *state = LOONGGPU_CTX_UNKNOWN_RESET;
      return 0;
   }
   return ret;
}

/* STATE3 supplies epoch identity, STATE2 is sticky for the context lifetime.
 * The old query consumes
 * its reset indication, so serialize that fallback with every fence query and
 * latch failure locally.  A WAIT_CS history miss must not turn a reset into a
 * successful old sequence. */
static int
loong_drm_context_check_health(struct loong_drm_cs_context *context)
{
   simple_mtx_lock(&context->lock);
   if (context->lost) {
      simple_mtx_unlock(&context->lock);
      return -ECANCELED;
   }
   uint32_t flags = 0;
   int ret = 0;
   if (!context->health_version || context->health_version == 3) {
      struct drm_loonggpu_ctx_state3 state = {0};
      ret = loonggpu_cs_query_state3(context->handle, &state);
      if (!ret) {
         context->health_version = 3;
         flags = state.flags;
         if (context->epoch_initialized && context->reset_epoch != state.reset_epoch)
            flags |= LOONGGPU_CTX_QUERY2_FLAGS_RESET;
         context->epoch_initialized = true;
         context->reset_epoch = state.reset_epoch;
         context->admission_epoch = state.admission_epoch;
         if (state.admission_state == LOONGGPU_CTX_STATE3_ADMISSION_OFFLINE)
            flags |= LOONGGPU_CTX_QUERY2_FLAGS_DEVICE_LOST;
         else if (state.admission_state != LOONGGPU_CTX_STATE3_ADMISSION_OPEN)
            flags |= LOONGGPU_CTX_QUERY2_FLAGS_RECOVERY_PENDING;
      } else if (ret == -EINVAL || ret == -ENOTTY || ret == -EOPNOTSUPP) {
         context->health_version = 2;
      } else {
         simple_mtx_unlock(&context->lock);
         return ret; /* Transient query failure does not negotiate down. */
      }
   }
   if (context->health_version == 2) {
      ret = loonggpu_cs_query_reset_state2(context->handle, &flags, NULL);
      if (ret == -EINVAL || ret == -ENOTTY || ret == -EOPNOTSUPP)
         context->health_version = 1;
   }
   if (context->health_version == 1) {
      uint32_t state = LOONGGPU_CTX_NO_RESET;
      ret = loonggpu_cs_query_reset_state(context->handle, &state, NULL);
      if (!ret && state != LOONGGPU_CTX_NO_RESET)
         flags = LOONGGPU_CTX_QUERY2_FLAGS_RESET;
   }
   const uint32_t fatal = LOONGGPU_CTX_QUERY2_FLAGS_RESET |
                          LOONGGPU_CTX_QUERY2_FLAGS_VRAMLOST |
                          LOONGGPU_CTX_QUERY2_FLAGS_GUILTY |
                          LOONGGPU_CTX_QUERY2_FLAGS_DEVICE_LOST;
   if (!ret && (flags & fatal)) {
      /* context->lock is held here. */
      loong_drm_context_mark_lost_locked(context, -ECANCELED, "fence retirement");
      ret = -ECANCELED;
   } else if (!ret && (flags & LOONGGPU_CTX_QUERY2_FLAGS_RECOVERY_PENDING)) {
      ret = -EAGAIN;
   }
   simple_mtx_unlock(&context->lock);
   return ret;
}

static void
loong_drm_fence_destroy(struct loong_drm_fence *fence)
{
   if (fence->syncobj && !fence->shared_timeline) {
      bool recycled = false;
      /* One authorisation rule, not a hand-rolled copy of its two fields. */
      if (loong_result_fields_may_reclaim(fence->result, fence->reclaim_safe) &&
          fence->context && !fence->exported_syncobj) {
         simple_mtx_lock(&fence->context->pool_lock);
         if (fence->context->pool_count <
                LOONG_DRM_SYNCOBJ_POOL_SIZE) {
            fence->context->pool[fence->context->pool_count++] =
               fence->syncobj;
            recycled = true;
         }
         simple_mtx_unlock(&fence->context->pool_lock);
      }
      if (!recycled)
         loonggpu_cs_destroy_syncobj(fence->ws->device, fence->syncobj);
   }
   if (fence->context)
      loong_drm_cs_context_destroy((struct loong_cs_context *)fence->context);
   simple_mtx_destroy(&fence->lock);
   struct loong_drm_winsys *ws = fence->ws;
   FREE(fence);
   loong_drm_ws_unref(ws);
}

static void
loong_drm_fence_reference(struct loong_fence **dst_base,
                          struct loong_fence *src_base)
{
   if (!dst_base)
      return;

   struct loong_drm_fence *dst = (struct loong_drm_fence *)*dst_base;
   struct loong_drm_fence *src = (struct loong_drm_fence *)src_base;

   if (src)
      atomic_fetch_add_explicit(&src->reference, 1, memory_order_relaxed);
   if (dst && atomic_fetch_sub_explicit(&dst->reference, 1,
                                        memory_order_acq_rel) == 1)
      loong_drm_fence_destroy(dst);
   *dst_base = src_base;
}

static struct loong_drm_fence *
loong_drm_fence_alloc(struct loong_drm_winsys *ws,
                      struct loong_drm_cs_context *context)
{
   struct loong_drm_fence *fence = CALLOC_STRUCT(loong_drm_fence);
   if (!fence)
      return NULL;

   atomic_init(&fence->reference, 1);
   simple_mtx_init(&fence->lock, mtx_plain);
   fence->ws = ws;
   loong_drm_ws_ref(ws);
   fence->context = context;
   fence->result = LOONG_RESULT_PENDING;
   fence->error = 0;
   fence->reclaim_safe = false;
   if (context)
      loong_drm_cs_context_add_reference(context);
   return fence;
}

/*
 * Ask the kernel what it knows about this submission's retirement.
 *
 * The kernel owns that fact: it signals a per-job access fence only when the
 * engine finished the submission cleanly, and it reports the reset epoch the
 * answer belongs to. Userspace must not re-derive it from a writeback word or
 * a submission count, so every reuse decision ends here.
 *
 * Only RETIRED authorises reuse and only ERROR vetoes it. The epoch and VRAM
 * bits describe the data, not the engine: a caller that treated them as a
 * reuse gate would block forever after a reset.
 *
 * RETIRED has two sources and the kernel decides both: the submission's own
 * completion was reported, or a *later* completion on the same ring proves it
 * drained (completions are in order, and this hardware can lose end-of-pipe
 * interrupts, so "my interrupt never arrived" must not mean "my memory can
 * never be reused").  Userspace reads the bit, never the reasoning:
 * res.confirmed is published for diagnostics, and re-deriving a reuse decision
 * from it here would be a second source of truth for the one fact that must
 * have exactly one.  A client-side cache of it is worse than useless - a
 * failure latched below the watermark would be reported as a success, because
 * the number says "drained", not "and nothing in between failed".
 *
 * Returns 0 when the kernel answered, or a negative errno. -ENOTTY means the
 * kernel predates the command, and the caller must keep reclaim_safe false -
 * a slower path, never a wrong one.
 */
static int
loong_drm_fence_refresh(struct loong_drm_fence *fence)
{
   struct loonggpu_cs_fence raw = {
      .context = fence->context->handle,
      .ip_type = fence->ip_type,
      .ip_instance = fence->ip_instance,
      .ring = fence->ring,
      .fence = fence->sequence,
   };
   struct loonggpu_cs_fence_result res;
   int ret = loonggpu_cs_query_fence_result(&raw, &res);

   if (ret) {
      /* No answer: withhold the capability without discarding what an
       * earlier call legitimately learned. */
      fence->reclaim_safe = false;
      return ret;
   }

   fence->reclaim_safe = (res.flags & LOONGGPU_FENCE_RETIRED) &&
                         !(res.flags & LOONGGPU_FENCE_ERROR);
   /* LOONG_FENCE_TRACE=1 prints a handful - enough to prove the chain
    * (kernel retirement -> libdrm -> this decision) is live instead of silently
    * degrading to "no information".  LOONG_FENCE_TRACE=<n> prints n, which is
    * what catching a timer-completed-and-later-confirmed answer needs: it is
    * rare by construction, and it is the one arm that proves the confirmation
    * watermark is doing work rather than decorating the answer. */
   static unsigned traced = UINT_MAX;
   static unsigned trace_limit;
   if (traced == UINT_MAX) {
      const char *trace = getenv("LOONG_FENCE_TRACE");
      traced = 0;
      trace_limit = trace ? 8 : 0;
      if (trace && *trace) {
         unsigned n = (unsigned)strtoul(trace, NULL, 0);
         if (n)
            trace_limit = n;
      }
   }
   if (traced < trace_limit) {
      traced++;
      fprintf(stderr, "loong: fence %llu result flags=0x%x error=%d "
              "epoch=%llu/%llu confirmed=%llu reclaim_safe=%d" "\n",
              (unsigned long long)fence->sequence, res.flags, res.error,
              (unsigned long long)res.seq_epoch,
              (unsigned long long)res.current_epoch,
              (unsigned long long)res.confirmed, fence->reclaim_safe);
   }
   if (res.flags & LOONGGPU_FENCE_ERROR) {
      fence->signaled = true;
      fence->result = LOONG_RESULT_FAILED;
      fence->error = res.error ? res.error : -EIO;
   } else if (res.flags & LOONGGPU_FENCE_RETIRED) {
      fence->signaled = true;
      fence->result = LOONG_RESULT_SUCCESS;
      fence->error = 0;
   }
   return 0;
}

static int
loong_drm_fence_wait(struct loong_fence *fence_base, uint64_t timeout_ns,
                     bool *signaled)
{
   if (signaled)
      *signaled = false;
   if (!fence_base || !signaled)
      return -EINVAL;

   struct loong_drm_fence *fence = (struct loong_drm_fence *)fence_base;
   simple_mtx_lock(&fence->lock);
   /* Job outcome is immutable once decided. A later reset affects pending
    * tokens and context health, not a previously completed submission. */
   if (fence->result == LOONG_RESULT_FAILED) {
      int error = fence->error;
      simple_mtx_unlock(&fence->lock);
      return error;
   }
   if (fence->signaled) {
      *signaled = true;
      simple_mtx_unlock(&fence->lock);
      return 0;
   }
   if (fence->submitted && fence->context) {
      int health = loong_drm_context_check_health(fence->context);
      if (health) {
         if (health == -ECANCELED || health == -EIO) {
            fence->result = LOONG_RESULT_FAILED;
            fence->error = health;
         }
         simple_mtx_unlock(&fence->lock);
         return health; /* Query errors do not manufacture a job failure. */
      }
   }

   int ret = -ENOTSUP;
   if (fence->submitted && fence->context) {
      /* The mapped user fence has only one slot for independent ring
       * sequences.  WAIT_CS includes the queue identity and execution error. */
      struct loonggpu_cs_fence raw = {
         .context = fence->context->handle,
         .ip_type = fence->ip_type,
         .ip_instance = fence->ip_instance,
         .ring = fence->ring,
         .fence = fence->sequence,
      };
      uint32_t completed = 0;
      ret = loonggpu_cs_query_fence_status(&raw, timeout_ns, 0, &completed);
      if (ret == -ECANCELED || ret == -EIO) {
         loong_drm_context_set_lost(fence->context, ret, "fence wait");
         fence->result = LOONG_RESULT_FAILED;
         fence->error = ret;
      }
      if (!ret && completed) {
         ret = loong_drm_context_check_health(fence->context);
         if (!ret) {
            fence->signaled = true;
            fence->result = LOONG_RESULT_SUCCESS;
            /* Conservative defaults first, then ask the kernel: WAIT_CS says
             * the job ended, the retirement query says whether the engine is
             * also finished with its memory. Only the second authorises
             * reuse, and a kernel that cannot answer keeps it false. */
            fence->reclaim_safe = false;
            (void)loong_drm_fence_refresh(fence);
            *signaled = true;
            ret = 0;
         } else if (ret == -ECANCELED || ret == -EIO) {
            fence->result = LOONG_RESULT_FAILED;
            fence->error = ret;
         }
      } else if (!ret && !completed && timeout_ns && !fence->wait_logged) {
         /*
          * The wait timed out and the kernel says the job is still pending.
          * The user fence writeback is the only cheap bracket left: the
          * kernel emits it in the same frame, just before the kernel fence
          * frame, and stamps it with this submission's own sequence.  So
          *   word == sequence  the command processor reached the user
          *                     writeback and stopped inside the kernel fence
          *                     frame (VMID/DBAR/WB32/INTR) - a protocol bug;
          *   word <  sequence  it stopped earlier, in the client's IB - a
          *                     producer bug.
          * Diagnostic only: the value is never used as a completion fact.
          */
         uint64_t word = 0;

         fence->wait_logged = true;
         if (fence->context && fence->context->fence_map)
            word = __atomic_load_n(fence->context->fence_map,
                                   __ATOMIC_ACQUIRE) & 0xffffffffu;
         fprintf(stderr,
                 "loong: fence %llu did not signal; user fence word=%llu "
                 "(equal => stalled in the kernel fence frame, smaller => "
                 "stalled in the client IB) ret=%d\n",
                 (unsigned long long)fence->sequence,
                 (unsigned long long)word, ret);
      }
   } else if (fence->syncobj) {
      /* An imported syncobj has no context or user fence.  Poll it even
       * when the caller's budget is zero. */
      uint64_t absolute = os_time_get_absolute_timeout(timeout_ns);
      int64_t deadline =
         absolute == OS_TIMEOUT_INFINITE ? INT64_MAX : (int64_t)absolute;
      uint32_t handle = fence->syncobj;
      ret = loonggpu_cs_syncobj_wait(
         fence->ws->device, &handle, 1, deadline,
         DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
      if (!ret) {
         fence->signaled = true;
         fence->result = LOONG_RESULT_EXTERNAL_DONE;
         fence->reclaim_safe = false;
         *signaled = true;
      } /* External ioctl errors say nothing about the producer's outcome. */
   }

   simple_mtx_unlock(&fence->lock);
   return ret == -ETIME ? 0 : ret;
}

static int
loong_drm_fence_query(struct loong_fence *fence_base, uint64_t timeout_ns,
                       struct loong_result *result)
{
   if (!result) return -EINVAL;
   *result = (struct loong_result){.state = LOONG_RESULT_PENDING};
   if (!fence_base) return -EINVAL;
   struct loong_drm_fence *fence = (struct loong_drm_fence *)fence_base;
   bool polled = false;
   int ret = 0;

   simple_mtx_lock(&fence->lock);
   /* A zero timeout is a question, not a wait. When the kernel owns the
    * answer, ask it directly: the retirement query returns both halves (did
    * it end, may the memory be reassigned) in the one ioctl WAIT_CS would
    * have cost, without a sleeping wait on the reclaim path. Fences whose
    * answer comes from elsewhere - an imported syncobj, a submission that
    * never reached the kernel - keep the old path. */
   /*
    * A successful result may be cached, but "may the memory be reused" is an
    * independent open question: a query that failed once (an -EAGAIN while a
    * reset was pending, a timeout) leaves it unanswered, and stopping there
    * because the result is no longer PENDING would turn one transient failure
    * into a permanent hold.  Ask again while the result is terminal-successful
    * but unauthorised; the kernel is the only source that can answer it, so
    * re-asking can only add information.
    */
   if (!timeout_ns && fence->submitted && fence->context && !fence->syncobj &&
       (fence->result == LOONG_RESULT_PENDING ||
        (fence->result == LOONG_RESULT_SUCCESS && !fence->reclaim_safe))) {
      /** Context health still applies on the non-blocking path: a device
       * that is resetting must not answer with a stale success just because
       * nobody waited. -EAGAIN (recovery pending) stays PENDING and is
       * reported; a reset or lost device is a failed result. */
      int health = loong_drm_context_check_health(fence->context);

      polled = true;
      if (health) {
         if (health == -ECANCELED || health == -EIO) {
            fence->result = LOONG_RESULT_FAILED;
            fence->error = health;
         }
         ret = health;
      } else {
         /* Whether the kernel answered or not, this stays a question: a
          * failed query is "no information", so the fence stays PENDING and
          * reclaim_safe stays false. Turning a query error into a reported
          * fence error would let an old kernel change what the caller
          * believes about the submission itself. */
         (void)loong_drm_fence_refresh(fence);
      }
   }
   simple_mtx_unlock(&fence->lock);

   if (!polled) {
      bool done;
      ret = loong_drm_fence_wait(fence_base, timeout_ns, &done);
   }

   simple_mtx_lock(&fence->lock);
   *result = (struct loong_result){fence->result, fence->error,
                                   fence->reclaim_safe};
   if (result->state != LOONG_RESULT_PENDING) ret = 0;
   simple_mtx_unlock(&fence->lock);
   return ret;
}

static int
loong_drm_result_poll(struct loong_drm_fence *fence)
{
   struct loong_result result;
   int ret = loong_drm_fence_query((struct loong_fence *)fence, 0, &result);
   return !ret && result.state != LOONG_RESULT_PENDING;
}

static int
loong_drm_result_reserve(struct loong_drm_fence *fence,
                         struct loong_drm_queue *queue)
{
   struct loong_drm_winsys *ws = fence->ws;
   pthread_mutex_lock(&ws->cleanup_lock);
   int ret = 0;
   if (queue->pending_results >= LOONG_DRM_QUEUE_RESULT_BUDGET ||
       ws->pending_result_count == UINT_MAX) {
      ret = -EAGAIN;
   } else {
      ws->pending_result_count++;
      queue->pending_results++;
      ret = loong_drm_cleanup_start_locked(ws);
      if (ret) {
         ws->pending_result_count--;
         queue->pending_results--;
      } else {
         fence->queue = queue;
      }
   }
   pthread_mutex_unlock(&ws->cleanup_lock);
   return ret;
}

static void
loong_drm_result_publish(struct loong_drm_fence *fence)
{
   struct loong_drm_winsys *ws = fence->ws;
   pthread_mutex_lock(&ws->cleanup_lock);
   assert(fence->queue);
   /* Transfer the preallocated fence's initial reference to the worker. */
   struct loong_drm_fence **tail = &ws->pending_results;
   while (*tail) tail = &(*tail)->result_next;
   *tail = fence;
   /* Publish FIFO: continuous newer submissions must not starve an older
    * result until its finite kernel history entry is gone. */
   pthread_cond_signal(&ws->cleanup_cond);
   pthread_mutex_unlock(&ws->cleanup_lock);
}

static int
loong_drm_fence_get_token(struct loong_fence *fence_base,
                          struct loong_submit_token *token)
{
   if (!token) return -EINVAL;
   *token = (struct loong_submit_token){0};
   if (!fence_base) return -EINVAL;
   struct loong_drm_fence *fence = (struct loong_drm_fence *)fence_base;
   if (!fence->token_valid) return -ENODATA;
   *token = fence->token;
   return 0;
}

static int
loong_drm_fence_export_fd(struct loong_fence *fence_base,
                          enum loong_fence_fd_type type, int *fd)
{
   if (fd)
      *fd = -1;
   if (!fence_base || !fd)
      return -EINVAL;

   struct loong_drm_fence *fence = (struct loong_drm_fence *)fence_base;
   if (!fence->syncobj)
      return -ENOTSUP;
   if (fence->token_valid && fence->submitted && !fence->sequence &&
       fence->reclaim_safe)
      return -ENOTSUP; /* LOONG_NO_SUBMIT has no kernel completion to export. */
   if (fence->shared_timeline) {
      /* Never export the queue's mutable timeline container. Transfer this
       * exact point into a new binary snapshot before giving anyone an FD. */
      if (type == LOONG_FENCE_FD_SYNC_FILE)
         return loonggpu_cs_syncobj_export_sync_file2(fence->ws->device,
                    fence->syncobj, fence->timeline_point, 0, fd);
      if (type != LOONG_FENCE_FD_SYNCOBJ) return -EINVAL;
      uint32_t snapshot = 0;
      int ret = loonggpu_cs_create_syncobj(fence->ws->device, &snapshot);
      if (!ret) ret = loonggpu_cs_syncobj_transfer(fence->ws->device,
                     snapshot, 0, fence->syncobj, fence->timeline_point, 0);
      if (!ret) ret = loonggpu_cs_export_syncobj(fence->ws->device, snapshot, fd);
      if (snapshot) loonggpu_cs_destroy_syncobj(fence->ws->device, snapshot);
      return ret;
   }
   if (type == LOONG_FENCE_FD_SYNC_FILE)
      return loonggpu_cs_syncobj_export_sync_file(fence->ws->device,
                                                   fence->syncobj, fd);
   if (type == LOONG_FENCE_FD_SYNCOBJ) {
      simple_mtx_lock(&fence->lock);
      /* The external FD still names this mutable syncobj after the last fence
       * reference is gone.  Never reset it in the private pool. */
      fence->exported_syncobj = true;
      int ret = loonggpu_cs_export_syncobj(fence->ws->device,
                                           fence->syncobj, fd);
      simple_mtx_unlock(&fence->lock);
      return ret;
   }
   return -EINVAL;
}

static int
loong_drm_fence_import_fd(struct loong_winsys *ws_base, int fd,
                          enum loong_fence_fd_type type,
                          struct loong_fence **out)
{
   if (out)
      *out = NULL;
   if (!ws_base || fd < 0 || !out)
      return -EINVAL;

   struct loong_drm_winsys *ws = loong_drm_winsys(ws_base);
   if (!ws->info.has_syncobj)
      return -ENOTSUP;
   struct loong_drm_fence *fence = loong_drm_fence_alloc(ws, NULL);
   if (!fence)
      return -ENOMEM;

   int ret;
   if (type == LOONG_FENCE_FD_SYNC_FILE) {
      ret = loonggpu_cs_create_syncobj(ws->device, &fence->syncobj);
      if (!ret)
         ret = loonggpu_cs_syncobj_import_sync_file(ws->device,
                                                     fence->syncobj, fd);
   } else if (type == LOONG_FENCE_FD_SYNCOBJ) {
      ret = loonggpu_cs_import_syncobj(ws->device, fd, &fence->syncobj);
   } else {
      ret = -EINVAL;
   }

   if (ret) {
      loong_drm_fence_destroy(fence);
      return ret;
   }
   *out = (struct loong_fence *)fence;
   return 0;
}

/* Caller owns list->lock. The graph lock protects only preparation and the
 * provisional edge pins, never ioctl waits. The kernel's access fence takes
 * over before an accepted ioctl returns and these pins are removed. */
static int
loong_drm_submit_prepare(struct loong_drm_bo_list *list,
                         const struct loong_cs_submit *submit)
{
   unsigned ib_count = submit->ib_count ? submit->ib_count : 1;
   if (ib_count > LOONG_CS_MAX_IB || (submit->ib_count && !submit->ibs))
      return -EINVAL;
   struct loong_drm_winsys *ws = list->ws;
   simple_mtx_lock(&ws->binding_lock);
   int ret = 0;
   for (unsigned i = 0; i < ib_count && !ret; ++i) {
      uint64_t address = submit->ib_count ? submit->ibs[i].address : submit->ib_address;
      uint32_t size = submit->ib_count ? submit->ibs[i].size : submit->ib_size;
      if (!address || !size || (address & 3) || (size & 3) || address > UINT64_MAX - size) {
         ret = -EINVAL;
         break;
      }
      bool owned = false;
      for (unsigned b = 0; b < list->count && !owned; ++b) {
         struct loong_drm_bo *bo = list->bos[b];
         for (unsigned m = 0; m < bo->mapping_count; ++m) {
            struct loong_drm_va *va = bo->mappings[m];
            const unsigned required = LOONG_VA_READ | LOONG_VA_EXECUTE;
            if (va->mapped_bo == bo && !va->release_requested &&
                (va->mapped_access & required) == required &&
                address >= va->address && address - va->address <= va->mapped_size &&
                size <= va->mapped_size - (address - va->address)) {
               owned = true;
               break;
            }
         }
      }
      if (!owned) ret = -EFAULT;
   }
   unsigned acquired = 0;
   if (!ret) {
      for (; acquired < list->count; ++acquired) {
         struct loong_drm_bo *bo = list->bos[acquired];
         if (bo->cpu_readers || bo->cpu_writer || bo->cpu_cleanup_pending) {
            ret = -EBUSY;
            break;
         }
         if (bo->submit_leases == UINT_MAX || bo->access_generation == UINT64_MAX) {
            ret = -EOVERFLOW;
            break;
         }
         bo->submit_leases++;
         bo->access_generation++;
      }
      if (ret) while (acquired) list->bos[--acquired]->submit_leases--;
   }
   simple_mtx_unlock(&ws->binding_lock);
   return ret;
}

static void
loong_drm_submit_publish_end(struct loong_drm_bo_list *list)
{
   simple_mtx_lock(&list->ws->binding_lock);
   for (unsigned i = 0; i < list->count; ++i) {
      assert(list->bos[i]->submit_leases);
      list->bos[i]->submit_leases--;
   }
   simple_mtx_unlock(&list->ws->binding_lock);
}

static int
loong_drm_queue_get(struct loong_drm_cs_context *context,
                     const struct loong_cs_submit *submit,
                     struct loong_drm_queue **out)
{
   simple_mtx_lock(&context->lock);
   for (struct loong_drm_queue *q = context->queues; q; q = q->next) {
      if (q->ip_type == submit->ip_type && q->ip_instance == submit->ip_instance &&
          q->ring == submit->ring) {
         *out = q;
         simple_mtx_unlock(&context->lock);
         return 0;
      }
   }
   struct loong_drm_queue *q = CALLOC_STRUCT(loong_drm_queue);
   if (!q) { simple_mtx_unlock(&context->lock); return -ENOMEM; }
   int ret = loong_drm_next_id(&context->ws->next_queue_id, &q->id);
   if (ret) { FREE(q); simple_mtx_unlock(&context->lock); return ret; }
   q->ip_type = submit->ip_type;
   q->ip_instance = submit->ip_instance;
   q->ring = submit->ring;
   simple_mtx_init(&q->submit_lock, mtx_plain);
   q->next = context->queues;
   context->queues = q;
   *out = q;
   simple_mtx_unlock(&context->lock);
   return 0;
}

/* Caller holds the exact queue's submit lock through acceptance. Rejected
 * points remain holes; later points can never be published ahead of an
 * earlier still-preparing submission in this queue. */
static int
loong_drm_queue_reserve(struct loong_drm_cs_context *context,
                         struct loong_drm_queue *queue,
                         struct loong_submit_token *token)
{
   if (queue->point == UINT64_MAX) return -EOVERFLOW;
   simple_mtx_lock(&context->lock);
   if (context->lost) { simple_mtx_unlock(&context->lock); return -ECANCELED; }
   uint64_t submit_id;
   int ret = loong_drm_next_id(&context->ws->next_submit_id, &submit_id);
   if (!ret) *token = (struct loong_submit_token){
      .session_id = context->ws->session_id, .queue_id = queue->id,
      .epoch = context->reset_epoch, .point = ++queue->point,
      .submit_id = submit_id, .epoch_known = context->epoch_initialized,
   };
   simple_mtx_unlock(&context->lock);
   return ret;
}

static int
loong_drm_queue_get_timeline(struct loong_drm_cs_context *context,
                             struct loong_drm_queue *queue, uint32_t *handle)
{
   simple_mtx_lock(&queue->submit_lock);
   int ret = 0;
   if (!queue->timeline)
      ret = loonggpu_cs_create_syncobj(context->ws->device, &queue->timeline);
   if (!ret && !queue->timeline) ret = -EIO;
   *handle = queue->timeline;
   simple_mtx_unlock(&queue->submit_lock);
   return ret;
}

static int
loong_drm_cs_submit_impl(struct loong_cs_context *context_base,
                    const struct loong_cs_submit *submit,
                    struct loong_fence **out)
{
   if (out)
      *out = NULL;
   if (!context_base || !submit || !submit->resources ||
       (!submit->ib_count && (!submit->ib_address || !submit->ib_size ||
                             (submit->ib_size & 3))) ||
       (submit->ib_count && (!submit->ibs || submit->ib_count > LOONG_CS_MAX_IB)) ||
       (!out && !submit->signal_syncobj_count) ||
       (submit->dependency_count && !submit->dependencies) ||
       (submit->wait_syncobj_count && !submit->wait_syncobjs) ||
       (submit->signal_syncobj_count && !submit->signal_syncobjs))
      return -EINVAL;
   if (submit->dependency_count > UINT32_MAX - submit->wait_syncobj_count ||
       submit->signal_syncobj_count == UINT32_MAX)
      return -EOVERFLOW;

   struct loong_drm_cs_context *context =
      (struct loong_drm_cs_context *)context_base;
   struct loong_drm_bo_list *resources =
      (struct loong_drm_bo_list *)submit->resources;
   if (resources->ws != context->ws)
      return -EINVAL;

   int health = loong_drm_context_check_health(context);
   if (health) return health;
   struct loong_drm_queue *queue = NULL;
   int queue_ret = loong_drm_queue_get(context, submit, &queue);
   if (queue_ret) return queue_ret;

   /* Even signal-only callers need an immutable result record. Allocate it
    * before ioctl; the session worker observes the last submission as well. */
   struct loong_drm_fence *fence = loong_drm_fence_alloc(context->ws, context);
   if (!fence) return -ENOMEM;
   fence->ip_type = submit->ip_type;
   fence->ip_instance = submit->ip_instance;
   fence->ring = submit->ring;

   int ret = 0;
   if (fence && context->ws->info.has_timeline_syncobj) {
      fence->shared_timeline = true;
      ret = loong_drm_queue_get_timeline(context, queue, &fence->syncobj);
      if (ret) goto fail;
   } else if (fence && context->ws->info.has_syncobj) {
      /* Recycle a signaled syncobj from the pool (reset restores the
       * unsignaled state) instead of creating a fresh one: saves two
       * kernel round trips per submit (create here + destroy on fence
       * free).  The reset ioctl is skipped for taken entries whose signal is
       * already visible through the fence map. */
      uint32_t pooled = 0;
      simple_mtx_lock(&context->pool_lock);
      if (context->pool_count) {
         pooled = context->pool[--context->pool_count];
      }
      simple_mtx_unlock(&context->pool_lock);
      if (pooled) {
         ret = loonggpu_cs_syncobj_reset(context->ws->device, &pooled, 1);
         if (ret) {
            loonggpu_cs_destroy_syncobj(context->ws->device, pooled);
            ret = loonggpu_cs_create_syncobj(context->ws->device,
                                             &fence->syncobj);
            if (ret)
               goto fail;
         } else {
            fence->syncobj = pooled;
         }
      } else {
         ret = loonggpu_cs_create_syncobj(context->ws->device,
                                          &fence->syncobj);
         if (ret)
            goto fail;
      }
   }

   /* One submission may chain several indirect buffers: the kernel turns
    * each chunk into its own ring packet and executes them in chunk order
    * behind a single fence, which is the in-stream way to make the command
    * processor re-read the descriptor roots (a border-table preamble has to
    * lead a buffer).  The single-buffer form stays the default. */
   struct drm_loonggpu_cs_chunk_ib ibs[LOONG_CS_MAX_IB];
   const uint32_t ib_count = submit->ib_count ? submit->ib_count : 1;
   if (ib_count > LOONG_CS_MAX_IB) {
      ret = -EINVAL;
      goto fail;
   }
   for (uint32_t i = 0; i < ib_count; i++) {
      const struct loong_cs_ib *src = submit->ib_count ? &submit->ibs[i] : NULL;
      ibs[i] = (struct drm_loonggpu_cs_chunk_ib) {
         .flags = src ? src->flags : submit->ib_flags,
         .va_start = src ? src->address : submit->ib_address,
         .ib_bytes = src ? src->size : submit->ib_size,
         .ip_type = submit->ip_type,
         .ip_instance = submit->ip_instance,
         .ring = submit->ring,
      };
   }
   struct drm_loonggpu_cs_chunk_fence user_fence = {
      .handle = context->fence_bo ? context->fence_bo->gem_handle : 0,
      .offset = 0,
   };
   const uint32_t wait_count =
      submit->dependency_count + submit->wait_syncobj_count;
   const uint32_t signal_count =
      submit->signal_syncobj_count + (fence && fence->syncobj ? 1 : 0);
   const bool timeline = context->ws->info.has_timeline_syncobj;
   const unsigned sync_dw = timeline
      ? sizeof(struct drm_loonggpu_cs_chunk_syncobj) / 4
      : sizeof(struct drm_loonggpu_cs_chunk_sem) / 4;
   if (wait_count > UINT32_MAX / sync_dw || signal_count > UINT32_MAX / sync_dw) {
      ret = -EOVERFLOW;
      goto fail;
   }
   void *waits = NULL;
   void *signals = NULL;
   if (wait_count) {
      size_t wait_size = timeline
                            ? sizeof(struct drm_loonggpu_cs_chunk_syncobj)
                            : sizeof(struct drm_loonggpu_cs_chunk_sem);
      waits = CALLOC(wait_count, wait_size);
      if (!waits) {
         ret = -ENOMEM;
         goto fail;
      }
      for (uint32_t i = 0; i < submit->dependency_count; i++) {
         struct loong_drm_fence *dependency =
            (struct loong_drm_fence *)submit->dependencies[i];
         if (!dependency || dependency->ws != context->ws ||
             !dependency->syncobj) {
            ret = -EINVAL;
            goto fail_waits;
         }
         if (timeline) {
            struct drm_loonggpu_cs_chunk_syncobj *timeline_waits = waits;
            timeline_waits[i].handle = dependency->syncobj;
            timeline_waits[i].point = dependency->timeline_point;
         } else {
            struct drm_loonggpu_cs_chunk_sem *binary_waits = waits;
            binary_waits[i].handle = dependency->syncobj;
         }
      }
      for (uint32_t i = 0; i < submit->wait_syncobj_count; i++) {
         const struct loong_cs_syncobj *sync = &submit->wait_syncobjs[i];
         if (!sync->handle || (!timeline && sync->point)) {
            ret = -EINVAL;
            goto fail_waits;
         }
         uint32_t index = submit->dependency_count + i;
         if (timeline) {
            struct drm_loonggpu_cs_chunk_syncobj *timeline_waits = waits;
            timeline_waits[index] = (struct drm_loonggpu_cs_chunk_syncobj) {
               .handle = sync->handle,
               .flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
               .point = sync->point,
            };
         } else {
            struct drm_loonggpu_cs_chunk_sem *binary_waits = waits;
            binary_waits[index].handle = sync->handle;
         }
      }
   }

   if (signal_count) {
      size_t signal_size = timeline
                              ? sizeof(struct drm_loonggpu_cs_chunk_syncobj)
                              : sizeof(struct drm_loonggpu_cs_chunk_sem);
      signals = CALLOC(signal_count, signal_size);
      if (!signals) {
         ret = -ENOMEM;
         goto fail_waits;
      }
      for (uint32_t i = 0; i < submit->signal_syncobj_count; i++) {
         const struct loong_cs_syncobj *sync = &submit->signal_syncobjs[i];
         if (!sync->handle || (!timeline && sync->point)) {
            ret = -EINVAL;
            goto fail_signals;
         }
         if (timeline) {
            struct drm_loonggpu_cs_chunk_syncobj *timeline_signals = signals;
            timeline_signals[i] = (struct drm_loonggpu_cs_chunk_syncobj) {
               .handle = sync->handle,
               .point = sync->point,
            };
         } else {
            struct drm_loonggpu_cs_chunk_sem *binary_signals = signals;
            binary_signals[i].handle = sync->handle;
         }
      }
      if (fence && fence->syncobj) {
         uint32_t index = submit->signal_syncobj_count;
         if (timeline) {
            struct drm_loonggpu_cs_chunk_syncobj *timeline_signals = signals;
            timeline_signals[index].handle = fence->syncobj;
         } else {
            struct drm_loonggpu_cs_chunk_sem *binary_signals = signals;
            binary_signals[index].handle = fence->syncobj;
         }
      }
   }

   struct drm_loonggpu_cs_chunk chunks[LOONG_CS_MAX_IB + 3];
   unsigned chunk_count = 0;
   for (uint32_t i = 0; i < ib_count; i++) {
      chunks[chunk_count++] = (struct drm_loonggpu_cs_chunk) {
         .chunk_id = LOONGGPU_CHUNK_ID_IB,
         .length_dw = sizeof(ibs[i]) / 4,
         .chunk_data = (uintptr_t)&ibs[i],
      };
   }
   chunks[chunk_count++] = (struct drm_loonggpu_cs_chunk) {
      .chunk_id = LOONGGPU_CHUNK_ID_FENCE,
      .length_dw = sizeof(user_fence) / 4,
      .chunk_data = (uintptr_t)&user_fence,
   };
   if (wait_count) {
      chunks[chunk_count++] = (struct drm_loonggpu_cs_chunk) {
         .chunk_id = timeline ? LOONGGPU_CHUNK_ID_SYNCOBJ_TIMELINE_WAIT
                              : LOONGGPU_CHUNK_ID_SYNCOBJ_IN,
         .length_dw = timeline
                         ? wait_count * sizeof(struct drm_loonggpu_cs_chunk_syncobj) / 4
                         : wait_count * sizeof(struct drm_loonggpu_cs_chunk_sem) / 4,
         .chunk_data = (uintptr_t)waits,
      };
   }
   if (signal_count) {
      chunks[chunk_count++] = (struct drm_loonggpu_cs_chunk) {
         .chunk_id = timeline ? LOONGGPU_CHUNK_ID_SYNCOBJ_TIMELINE_SIGNAL
                              : LOONGGPU_CHUNK_ID_SYNCOBJ_OUT,
         .length_dw = timeline
                         ? signal_count * sizeof(struct drm_loonggpu_cs_chunk_syncobj) / 4
                         : signal_count * sizeof(struct drm_loonggpu_cs_chunk_sem) / 4,
         .chunk_data = (uintptr_t)signals,
      };
   }

   /* Diagnostic safety belt (read unconditionally, NOT behind LOONG_DBG, so
    * it also works in a build whose diagnostics are compiled out): with
    * LOONG_NO_SUBMIT set, every submission becomes a no-op and its fence is
    * reported already signalled.  A caller can then build IBs, descriptors and
    * resource state without executing anything on the GPU - the only way to
    * inspect this driver's address arithmetic without risking an unresolvable
    * graphics fault (which this kernel answers by quarantining CPIPE and
    * parking every ring, killing the device until reboot).  This is the single
    * choke point every submit path funnels through. */
   {
      static int no_submit = -1;
      if (no_submit < 0)
         no_submit = lco_env_flag("LOONG_NO_SUBMIT");
      if (no_submit) {
         struct loong_submit_token token;
         simple_mtx_lock(&queue->submit_lock);
         ret = loong_drm_queue_reserve(context, queue, &token);
         simple_mtx_unlock(&queue->submit_lock);
         if (ret) goto fail_signals;
         if (submit->receipt) *submit->receipt = (struct loong_submit_receipt){
            .acceptance = LOONG_SUBMIT_ACCEPTED, .token = token,
         };
         if (fence) {
            fence->token = token;
            fence->token_valid = true;
            fence->submitted = true;
            fence->signaled = true;
            fence->result = LOONG_RESULT_SUCCESS;
            fence->reclaim_safe = true;
         }
         FREE(signals);
         FREE(waits);
         if (out) *out = (struct loong_fence *)fence;
         else loong_drm_fence_destroy(fence);
         return 0;
      }
   }

   uint64_t sequence = 0;
   struct loong_submit_token token;
   simple_mtx_lock(&queue->submit_lock);
   ret = loong_drm_queue_reserve(context, queue, &token);
   if (ret) {
      simple_mtx_unlock(&queue->submit_lock);
      goto fail_signals;
   }
   if (fence && fence->shared_timeline) {
      fence->timeline_point = token.point;
      struct drm_loonggpu_cs_chunk_syncobj *timeline_signals = signals;
      timeline_signals[signal_count - 1].point = token.point;
   }
   simple_mtx_lock(&resources->lock);
   ret = loong_drm_submit_prepare(resources, submit);
   if (!ret) {
      ret = loong_drm_result_reserve(fence, queue);
      if (ret) loong_drm_submit_publish_end(resources);
   }
   if (!ret) {
      if (submit->receipt) *submit->receipt = (struct loong_submit_receipt){
         .acceptance = LOONG_SUBMIT_ACCEPTANCE_UNKNOWN, .token = token,
      };
      ret = loonggpu_cs_submit_raw(context->ws->device, context->handle,
                                   resources->handle, chunk_count, chunks,
                                   &sequence);
      if (ret) {
         /* -EAGAIN is the kernel's *pre-publication* refusal - the admission
          * gate answered before anything was queued - so this submission never
          * left the CPU and the same bytes may be re-issued.  Treating it as a
          * lost context turns a recoverable refusal into a dead device.
          *
          * Every other error keeps the conservative treatment: without a
          * returned kernel_seq publication cannot be ruled out (a copy_to_user
          * fault after acceptance looks identical to a rejection), so the
          * context dies and its private IB bytes are never re-sent. */
         if (ret == -EAGAIN) {
            if (submit->receipt)
               submit->receipt->acceptance = LOONG_SUBMIT_REJECTED;
         } else {
            loong_drm_context_set_lost(context, ret, "cs_submit");
         }
      } else if (submit->receipt) {
         submit->receipt->acceptance = LOONG_SUBMIT_ACCEPTED;
      }
      fence->token = token;
      fence->token_valid = true;
      fence->sequence = sequence;
      fence->submitted = true;
      if (ret) {
         fence->result = LOONG_RESULT_FAILED;
         fence->error = ret;
      }
      /* Establish caller ownership before the worker can consume its ref. */
      if (!ret && out)
         loong_drm_fence_reference(out, (struct loong_fence *)fence);
      loong_drm_result_publish(fence);
      fence = NULL; /* initial reference belongs to the result worker */
      loong_drm_submit_publish_end(resources);
   }
   simple_mtx_unlock(&resources->lock);
   simple_mtx_unlock(&queue->submit_lock);
   if (ret)
      goto fail_signals;

   FREE(signals);
   FREE(waits);
   return 0;

fail_signals:
   FREE(signals);
fail_waits:
   FREE(waits);
fail:
   if (ret == -ECANCELED || ret == -EIO)
      loong_drm_context_set_lost(context, ret, "cs_submit");
   if (fence)
      loong_drm_fence_destroy(fence);
   return ret;
}

static int
loong_drm_cs_submit(struct loong_cs_context *context,
                    const struct loong_cs_submit *submit,
                    struct loong_fence **out)
{
   if (submit && submit->receipt)
      *submit->receipt = (struct loong_submit_receipt){.acceptance = LOONG_SUBMIT_REJECTED};
   int ret = loong_drm_cs_submit_impl(context, submit, out);
   if (submit && submit->receipt) submit->receipt->error = ret;
   return ret;
}

/* Acquire wrapper references as well as libdrm's handle references. Otherwise
 * destroying the frontend BO could UNMAP bytes still named by a BO list. */
static int
loong_drm_bo_list_prepare(struct loong_drm_winsys *ws, uint32_t count,
                          struct loong_bo *const *bos,
                          struct loong_drm_bo ***owned,
                          loonggpu_bo_handle **handles)
{
   *owned = CALLOC(count, sizeof(**owned));
   *handles = CALLOC(count, sizeof(**handles));
   int ret = 0;
   uint32_t acquired = 0;
   if (!*owned || !*handles) { ret = -ENOMEM; goto fail; }
   for (; acquired < count; ++acquired) {
      struct loong_drm_bo *bo = (struct loong_drm_bo *)bos[acquired];
      if (!bo || bo->ws != ws) { ret = -EINVAL; goto fail; }
      simple_mtx_lock(&ws->bo_cache_lock);
      if (bo->retiring) ret = -EAGAIN;
      else bo->refs++;
      simple_mtx_unlock(&ws->bo_cache_lock);
      if (ret) goto fail;
      (*owned)[acquired] = bo;
      (*handles)[acquired] = bo->handle;
   }
   return 0;
fail:
   while (acquired) loong_drm_bo_destroy((struct loong_bo *)(*owned)[--acquired]);
   FREE(*handles);
   FREE(*owned);
   *handles = NULL;
   *owned = NULL;
   return ret;
}

static void
loong_drm_bo_list_release(struct loong_drm_bo **bos, uint32_t count)
{
   for (uint32_t i = 0; i < count; ++i)
      loong_drm_bo_destroy((struct loong_bo *)bos[i]);
   FREE(bos);
}

static int
loong_drm_bo_list_create(struct loong_winsys *ws_base, uint32_t count,
                         struct loong_bo *const *bos,
                         const uint8_t *priorities,
                         struct loong_bo_list **out)
{
   if (out) *out = NULL;
   if (!ws_base || !out || !count || !bos) return -EINVAL;
   struct loong_drm_winsys *ws = loong_drm_winsys(ws_base);
   struct loong_drm_bo_list *list = CALLOC_STRUCT(loong_drm_bo_list);
   if (!list) return -ENOMEM;
   loonggpu_bo_handle *handles = NULL;
   int ret = loong_drm_bo_list_prepare(ws, count, bos, &list->bos, &handles);
   if (ret) { FREE(list); return ret; }
   ret = loonggpu_bo_list_create(ws->device, count, handles,
                                 (uint8_t *)priorities, &list->handle);
   FREE(handles);
   if (ret || !list->handle) {
      loong_drm_bo_list_release(list->bos, count);
      FREE(list);
      return ret ? ret : -EIO;
   }
   list->count = count;
   list->ws = ws;
   simple_mtx_init(&list->lock, mtx_plain);
   loong_drm_ws_ref(ws);
   *out = (struct loong_bo_list *)list;
   return 0;
}

static int
loong_drm_bo_list_destroy(struct loong_bo_list *list_base)
{
   if (!list_base) return -EINVAL;
   struct loong_drm_bo_list *list = (struct loong_drm_bo_list *)list_base;
   int ret = loonggpu_bo_list_destroy(list->handle);
   if (ret) return ret; /* Failed destroy leaves the complete owner intact. */
   loong_drm_bo_list_release(list->bos, list->count);
   struct loong_drm_winsys *ws = list->ws;
   simple_mtx_destroy(&list->lock);
   FREE(list);
   loong_drm_ws_unref(ws);
   return 0;
}

static int
loong_drm_bo_list_update(struct loong_bo_list *list_base, uint32_t count,
                         struct loong_bo *const *bos,
                         const uint8_t *priorities)
{
   if (!list_base || !count || !bos) return -EINVAL;
   struct loong_drm_bo_list *list = (struct loong_drm_bo_list *)list_base;
   struct loong_drm_bo **owned = NULL;
   loonggpu_bo_handle *handles = NULL;
   int ret = loong_drm_bo_list_prepare(list->ws, count, bos, &owned, &handles);
   if (ret) return ret;
   simple_mtx_lock(&list->lock);
   ret = loonggpu_bo_list_update(list->handle, count, handles,
                                 (uint8_t *)priorities);
   if (!ret) {
      struct loong_drm_bo **old = list->bos;
      uint32_t old_count = list->count;
      list->bos = owned;
      list->count = count;
      owned = old;
      count = old_count;
   }
   simple_mtx_unlock(&list->lock);
   FREE(handles);
   loong_drm_bo_list_release(owned, count);
   return ret;
}

/*
 * CPIPE user compute queues (DRM_IOCTL_LOONGGPU_USERQ).
 *
 * LG200 compute is a user-queue engine: the kernel maps the MQD and presses the
 * doorbell; userspace owns the AQL ring.  libdrm owns the ioctl shape, so these
 * adapt the winsys signature onto the loonggpu_userq_* helpers and keep the
 * error convention (negative errno) the winsys uses.
 *
 * Why the compute path needs these at all: the graphics path submits indirect
 * buffers through cs_submit.  A compute submission is not that - it is a
 * userspace ring plus a doorbell - so the two must not be conflated.
 */
static int
loong_drm_userq_create(struct loong_winsys *ws_base, uint32_t ip_type,
                       uint64_t queue_va, uint64_t queue_size,
                       uint32_t *queue_id)
{
   struct loong_drm_winsys *ws = loong_drm_winsys(ws_base);

   if (!ws || !queue_id)
      return -EINVAL;
   errno = 0;
   const int ret = loonggpu_userq_create(ws->device, ip_type, queue_va,
                                         queue_size, queue_id);
   if (ret && getenv("LOONGVK_ERR_SITE"))
      fprintf(stderr,
              "loongvk: FN@userq_create_lib ret=%d errno=%d (%s) ip=%u"
              " va=0x%llx size=0x%llx\n",
              ret, errno, strerror(errno), (unsigned)ip_type,
              (unsigned long long)queue_va, (unsigned long long)queue_size);
   return ret;
}

static int
loong_drm_userq_free(struct loong_winsys *ws_base, uint32_t queue_id)
{
   struct loong_drm_winsys *ws = loong_drm_winsys(ws_base);

   if (!ws)
      return -EINVAL;
   errno = 0;
   const int ret = loonggpu_userq_free(ws->device, queue_id);
   if (getenv("LOONGVK_ERR_SITE"))
      fprintf(stderr, "loongvk: FN@userq_free id=%u ret=%d errno=%d (%s)\n",
              (unsigned)queue_id, ret, errno, strerror(errno));
   return ret;
}

static int
loong_drm_userq_doorbell(struct loong_winsys *ws_base, uint32_t queue_id,
                         uint64_t wptr)
{
   struct loong_drm_winsys *ws = loong_drm_winsys(ws_base);

   if (!ws)
      return -EINVAL;
   return loonggpu_userq_doorbell(ws->device, queue_id, wptr);
}

struct loong_winsys *
loong_drm_winsys_create(int fd)
{
   struct loong_drm_winsys *ws = CALLOC_STRUCT(loong_drm_winsys);
   if (!ws)
      return NULL;
   atomic_init(&ws->refs, 1);
   atomic_init(&ws->clients, 1);
   simple_mtx_init(&ws->bo_cache_lock, mtx_plain);
   simple_mtx_init(&ws->binding_lock, mtx_plain);
   pthread_mutex_init(&ws->cleanup_lock, NULL);
   pthread_cond_init(&ws->cleanup_cond, NULL);

   ws->fd = os_dupfd_cloexec(fd);
   if (ws->fd < 0)
      goto fail;

   uint32_t major = 0, minor = 0;
   int ret = loonggpu_device_initialize(ws->fd, &major, &minor, &ws->device);
   if (ret)
      goto fail_fd;

   struct loonggpu_gpu_info gpu = {0};
   struct loonggpu_heap_info vram = {0}, gtt = {0};
   struct loonggpu_buffer_size_alignments alignment = {0};
   ret = loonggpu_query_gpu_info(ws->device, &gpu);
   if (ret)
      goto fail_device;
   ret = loonggpu_query_heap_info(ws->device, LOONGGPU_GEM_DOMAIN_VRAM, 0,
                                  &vram);
   if (ret)
      goto fail_device;
   ret = loonggpu_query_heap_info(ws->device, LOONGGPU_GEM_DOMAIN_GTT, 0,
                                  &gtt);
   if (ret)
      goto fail_device;
   ret = loonggpu_query_buffer_size_alignment(ws->device, &alignment);
   if (ret)
      goto fail_device;
   bool compute_available = false;
   ret = loonggpu_query_hw_ip_available(ws->device, LOONGGPU_HW_IP_COMPUTE,
                                        &compute_available);
   if (ret)
      goto fail_device;

   const char *name = loonggpu_get_marketing_name(ws->device);
   snprintf(ws->info.name, sizeof(ws->info.name), "%s",
            name ? name : "LoongGPU (open libdrm)");
   ws->info.drm_major = major;
   ws->info.drm_minor = minor;
   ws->info.device_id = gpu.asic_id;
   ws->info.family_id = gpu.family_id;
   ws->info.chip_rev = gpu.chip_rev;
   ws->info.vram_size = vram.usable_heap_size;
   ws->info.gtt_size = gtt.usable_heap_size;
   ws->info.min_alignment = alignment.size_local > alignment.size_remote
                               ? alignment.size_local
                               : alignment.size_remote;
   uint64_t cap = 0;
   ws->info.has_syncobj =
      drmGetCap(ws->fd, DRM_CAP_SYNCOBJ, &cap) == 0 && cap;
   cap = 0;
   ws->info.has_timeline_syncobj =
      ws->info.has_syncobj &&
      drmGetCap(ws->fd, DRM_CAP_SYNCOBJ_TIMELINE, &cap) == 0 && cap;
   ws->info.has_drm_compute_queue = compute_available;

   /* How many indirect buffers the kernel can put in one submission.  The
    * GFX ring is GFX_RING_BUF_DWS (256) dwords and every chained buffer costs
    * one five-dword ring packet, so the ceiling is around forty; a
    * submission over it makes loonggpu_ring_alloc() fail, the submit returns
    * an error and the draws are silently dropped.  Ask the kernel instead of
    * guessing, and let the batch chain up to that. */
   {
      uint32_t max_ibs[LOONGGPU_HW_IP_NUM] = {0};
      if (loonggpu_query_info(ws->device, LOONGGPU_INFO_MAX_IBS,
                              sizeof(max_ibs), max_ibs) == 0)
         ws->info.max_ibs = max_ibs[LOONGGPU_HW_IP_GFX];
   }

   ws->base.destroy = loong_drm_destroy;
   ws->base.get_fd = loong_drm_get_fd;
   ws->base.get_info = loong_drm_get_info;
   ws->base.query_timestamp = loong_drm_query_timestamp;
   ws->base.bo_create = loong_drm_bo_create;
   ws->base.bo_import = loong_drm_bo_import;
   ws->base.bo_export = loong_drm_bo_export;
   ws->base.bo_map = loong_drm_bo_map;
   ws->base.bo_wait_idle = loong_drm_bo_wait_idle;
   ws->base.bo_cpu_access_begin = loong_drm_bo_cpu_access_begin;
   ws->base.bo_cpu_access_end = loong_drm_bo_cpu_access_end;
   ws->base.bo_unmap = loong_drm_bo_unmap;
   ws->base.bo_get_size = loong_drm_bo_get_size;
   ws->base.bo_get_id = loong_drm_bo_get_id;
   ws->base.bo_destroy = loong_drm_bo_destroy;
   ws->base.va_alloc = loong_drm_va_alloc;
   ws->base.va_alloc_fixed = loong_drm_va_alloc_fixed;
   ws->base.va_free = loong_drm_va_free;
   ws->base.bo_va_map = loong_drm_bo_va_map;
   ws->base.bo_va_unmap = loong_drm_bo_va_unmap;
   ws->base.fixed_bo_get = loong_drm_fixed_bo_get;
   ws->base.fixed_bo_put = loong_drm_fixed_bo_put;
   ws->base.cs_context_create = loong_drm_cs_context_create;
   ws->base.cs_context_destroy = loong_drm_cs_context_destroy;
   ws->base.cs_context_query_reset = loong_drm_cs_context_query_reset;
   ws->base.cs_submit = loong_drm_cs_submit;
   if (ws->info.has_drm_compute_queue) {
      /* Only wired where the kernel reports usable CPIPE queues; elsewhere the
       * pointers stay NULL so a caller cannot reach the ioctl by accident. */
      ws->base.userq_create = loong_drm_userq_create;
      ws->base.userq_free = loong_drm_userq_free;
      ws->base.userq_doorbell = loong_drm_userq_doorbell;
   }
   ws->base.bo_list_create = loong_drm_bo_list_create;
   ws->base.bo_list_update = loong_drm_bo_list_update;
   ws->base.bo_list_destroy = loong_drm_bo_list_destroy;
   ws->base.fence_reference = loong_drm_fence_reference;
   ws->base.fence_wait = loong_drm_fence_wait;
   ws->base.fence_query = loong_drm_fence_query;
   ws->base.fence_get_token = loong_drm_fence_get_token;
   ws->base.fence_export_fd = loong_drm_fence_export_fd;
   ws->base.fence_import_fd = loong_drm_fence_import_fd;
   return &loong_drm_session_intern(ws)->base;

fail_device:
   loonggpu_device_deinitialize(ws->device);
fail_fd:
   close(ws->fd);
fail:
   pthread_mutex_destroy(&ws->cleanup_lock);
   pthread_cond_destroy(&ws->cleanup_cond);
   simple_mtx_destroy(&ws->binding_lock);
   simple_mtx_destroy(&ws->bo_cache_lock);
   FREE(ws);
   return NULL;
}
