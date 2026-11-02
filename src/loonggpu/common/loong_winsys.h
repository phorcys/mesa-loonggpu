/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_WINSYS_H
#define LOONG_WINSYS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "util/simple_mtx.h"

struct loong_bo;
struct loong_bo_list;
struct loong_cs_context;
struct loong_fence;
struct loong_va;
struct loong_winsys;
struct loong_cpu_lease;

/* Diagnostic only: record the purpose of a freshly created BO.  When
 * LOONG_DUMP_VAMAP / LOONG_DUMP_VAMAP_FILE is set the winsys logs every
 * va map with the BO pointer, size and address; this call logs the same BO
 * pointer with a purpose string so a fault address can be attributed to an
 * allocation site. */
void loong_bo_alloc_trace(const char *tag, uint64_t size, const void *bo);
/* Same, but also records the payload the caller stored (@used), which differs
 * from the mapped @size whenever the allocation carries a fetch-unit tail
 * guard.  The two numbers must be distinguishable in the trace, because a
 * fault past the payload is only a fault past the mapping when the payload
 * ends inside the last fetch unit of it. */
void loong_bo_alloc_trace_used(const char *tag, uint64_t used, uint64_t size,
                               const void *bo);

enum loong_bo_domain {
   LOONG_BO_DOMAIN_GTT,
   LOONG_BO_DOMAIN_VRAM,
};

enum loong_bo_flags {
   LOONG_BO_CPU_ACCESS = 1u << 0,
   /* Allocate the BO with a write-combined CPU mapping
    * (LOONGGPU_GEM_CREATE_CPU_GTT_USWC): CPU writes reach memory without
    * cache-writeback timing and CPU reads always fetch memory, which is
    * what makes the CPU MSAA resolve / transfer paths coherent with GPU
    * access on this non-snooping platform. */
   LOONG_BO_USWC = 1u << 1,
   /* Keep the BO in the DRM VM's root reservation so a user queue can
    * refresh its mapping when TTM moves it.  This is a Vulkan compute
    * contract; Gallium/KWin allocations must not opt into it implicitly. */
   LOONG_BO_VM_ALWAYS_VALID = 1u << 2,
};

enum loong_bo_handle_type {
   LOONG_BO_HANDLE_SHARED,
   LOONG_BO_HANDLE_FD,
   /* Per-fd GEM handle (DRM_IOCTL_GEM_OPEN/GEM_FLINK-free).  Valid only
    * when the importing fd is the same device the BO belongs to; this is
    * what __DRIimage ATTRIB_HANDLE and gbm_bo_get_handle hand to the
    * local X server, which always shares the card fd. */
   LOONG_BO_HANDLE_KMS,
};

enum loong_va_access {
   LOONG_VA_READ = 1u << 0,
   LOONG_VA_WRITE = 1u << 1,
   LOONG_VA_EXECUTE = 1u << 2,
};

enum loong_cpu_access_flags {
   LOONG_CPU_READ = 1u << 0,
   LOONG_CPU_WRITE = 1u << 1,
   /* API caller supplies hazard ordering; ownership/cache hooks still apply. */
   LOONG_CPU_UNSYNCHRONIZED = 1u << 2,
};

enum loong_cs_ip_type {
   LOONG_CS_IP_GFX = 0,
   LOONG_CS_IP_COMPUTE = 1,
   LOONG_CS_IP_DMA = 2,
};

enum loong_fence_fd_type {
   LOONG_FENCE_FD_SYNC_FILE,
   LOONG_FENCE_FD_SYNCOBJ,
};

enum loong_result_state {
   LOONG_RESULT_PENDING,
   LOONG_RESULT_SUCCESS,
   LOONG_RESULT_FAILED,
   LOONG_RESULT_EXTERNAL_DONE,
};

struct loong_result {
   enum loong_result_state state;
   int error;
   /* True only for a proven no-access/retirement contract. A signaled error
    * or an imported syncobj alone does not authorize backing reuse. */
   bool reclaim_safe;
};

/* The one place that answers "may the memory this submission used be
 * handed to someone else".
 *
 * Terminal success is necessary and not sufficient.  A submission can succeed -
 * the fence signalled, the command processor finished - while the contract that
 * proves nothing will read or write the backing store any more has not been
 * obtained: an imported syncobj says a point was reached in another driver's
 * timeline, a kernel older than the retirement query cannot answer at all, and a
 * query that failed is "no information" rather than "safe".  Every release or
 * reuse decision therefore goes through this function, not through its two
 * fields - a second hand-rolled copy of the pair is how one release path ends up
 * authorising what another refuses.
 */
static inline bool
loong_result_fields_may_reclaim(enum loong_result_state state, bool reclaim_safe)
{
   return state == LOONG_RESULT_SUCCESS && reclaim_safe;
}

static inline bool
loong_result_may_reclaim(const struct loong_result *result)
{
   return result && loong_result_fields_may_reclaim(result->state,
                                                   result->reclaim_safe);
}

/* Terminal, but not authorised: the result is decided and the memory must still
 * be kept.  This is the state a caller reports rather than retries, and the one
 * that must never be cached as reusable. */
static inline bool
loong_result_terminal_unsafe(const struct loong_result *result)
{
   return result && result->state != LOONG_RESULT_PENDING &&
          !loong_result_may_reclaim(result);
}

/* Logical queue identity, deliberately separate from kernel_seq.  A point
 * orders only this queue in this session/epoch, never other rings.  The
 * binary backend issues immutable tokens; timeline is optional. */
struct loong_submit_token {
   uint64_t session_id;
   uint64_t queue_id;
   uint64_t epoch;
   uint64_t point;
   uint64_t submit_id;
   bool epoch_known;
};

enum loong_submit_acceptance {
   LOONG_SUBMIT_REJECTED,
   LOONG_SUBMIT_ACCEPTED,
   LOONG_SUBMIT_ACCEPTANCE_UNKNOWN,
};

struct loong_submit_receipt {
   enum loong_submit_acceptance acceptance;
   int error;
   struct loong_submit_token token;
};

struct loong_cs_syncobj {
   uint32_t handle;
   uint64_t point;
};

/* One indirect buffer inside a submission. */
struct loong_cs_ib {
   uint64_t address;
   uint32_t size;
   uint32_t flags;
};

/* The most indirect buffers one submission may chain.  A submission emits
 * one ring packet per buffer and the kernel allocates one job entry per
 * buffer, so the cap is a host choice; it is the number of buffers the batch
 * builder can open inside one submission (loong_batch_segment_begin()). */
#define LOONG_CS_MAX_IB 64

struct loong_cs_submit {
   /* Optional output, initialized even on validation failure. An errno
    * alone cannot prove that the ioctl never published a hardware job. */
   struct loong_submit_receipt *receipt;
   /* Single-buffer form.  Kept as the primary spelling because most
    * submissions carry one buffer, and because the mock winsys and the
    * stand-alone (query, blit, transfer) paths use it. */
   uint64_t ib_address;
   uint32_t ib_size;
   uint32_t ib_flags;
   /* Multi-buffer form: when ib_count is non-zero the winsys emits one IB
    * chunk per entry, in submission order, instead of the single buffer
    * above.  Every entry must name the same ring - the kernel rejects a
    * submission whose chunks map to different rings.  Chaining is what lets
    * the batch re-read the descriptor roots (a border-table preamble has to
    * lead a buffer) without ending the submission: the command processor
    * executes the buffers back to back with one fence behind them all. */
   const struct loong_cs_ib *ibs;
   uint32_t ib_count;
   uint32_t ip_type;
   uint32_t ip_instance;
   uint32_t ring;
   struct loong_bo_list *resources;
   struct loong_fence *const *dependencies;
   uint32_t dependency_count;
   const struct loong_cs_syncobj *wait_syncobjs;
   uint32_t wait_syncobj_count;
   const struct loong_cs_syncobj *signal_syncobjs;
   uint32_t signal_syncobj_count;
};

struct loong_winsys_info {
   char name[64];
   uint32_t drm_major;
   uint32_t drm_minor;
   uint32_t device_id;
   uint32_t family_id;
   uint32_t chip_rev;
   uint64_t vram_size;
   uint64_t gtt_size;
   uint64_t min_alignment;
   /* Indirect buffers one submission may chain (LOONGGPU_INFO_MAX_IBS for the
    * graphics ring).  Zero when the query is unavailable. */
   uint32_t max_ibs;
   bool has_syncobj;
   bool has_timeline_syncobj;
   bool has_drm_compute_queue;
};

struct loong_winsys {
   void (*destroy)(struct loong_winsys *ws);
   int (*get_fd)(struct loong_winsys *ws);
   const struct loong_winsys_info *(*get_info)(struct loong_winsys *ws);
   /* Kernel-side GPU timestamp counter in raw ticks (0 when unavailable).
    * This is the canonical GL_TIMESTAMP source; standalone 0x13 packets do
    * not retire without a pipeline submission. */
   uint64_t (*query_timestamp)(struct loong_winsys *ws);

   int (*bo_create)(struct loong_winsys *ws, uint64_t size,
                    uint64_t alignment, enum loong_bo_domain domain,
                    unsigned flags, struct loong_bo **out);
   int (*bo_import)(struct loong_winsys *ws,
                    enum loong_bo_handle_type type, uint32_t handle,
                    struct loong_bo **out, uint64_t *size);
   int (*bo_export)(struct loong_bo *bo, enum loong_bo_handle_type type,
                    uint32_t *handle);
   int (*bo_map)(struct loong_bo *bo, void **map);
   int (*bo_unmap)(struct loong_bo *bo);
   /* Wait for the GPU to retire all usage of this BO (DRM_LOONGGPU_GEM_WAIT_IDLE);
    * required before CPU reads of hardware-written memory. */
   int (*bo_wait_idle)(struct loong_bo *bo, uint64_t timeout_ns, bool *busy);
   /* A temporary access interval, independent of the persistent mmap. Begin
    * pins ownership before waiting; submit cannot cross a synchronized lease.
    * End transfers failed cache cleanup to the session worker. */
   int (*bo_cpu_access_begin)(struct loong_bo *bo, uint64_t offset, uint64_t size,
                               unsigned access, uint64_t timeout_ns,
                               struct loong_cpu_lease **lease);
   int (*bo_cpu_access_end)(struct loong_cpu_lease *lease);
   uint64_t (*bo_get_size)(struct loong_bo *bo);
   /* Stable per-BO identifier: the underlying loonggpu BO object, which the
    * library caches per GEM handle.  Imports of the same dma-buf therefore
    * share one id, matching the device-memory-report memoryObjectId contract. */
   uint64_t (*bo_get_id)(struct loong_bo *bo);
   void (*bo_destroy)(struct loong_bo *bo);

   int (*va_alloc)(struct loong_winsys *ws, uint64_t size,
                   uint64_t alignment, struct loong_va **out,
                   uint64_t *address);
   int (*va_alloc_fixed)(struct loong_winsys *ws, uint64_t size,
                         uint64_t alignment, uint64_t address,
                         struct loong_va **out);
   /* Success relinquishes the VA even if an UNMAP must be retried during
    * BO teardown.  Callers must not touch it again after a zero return. */
   int (*va_free)(struct loong_va *va);
   int (*bo_va_map)(struct loong_bo *bo, uint64_t offset, uint64_t size,
                    struct loong_va *va, unsigned access);
   int (*bo_va_unmap)(struct loong_bo *bo, uint64_t offset, uint64_t size,
                      struct loong_va *va);

   /* Per-kernel-VM fixed-address objects.  Every winsys created from one
    * DRM file shares a single VM (loong_drm_winsys_create() dups the
    * caller's fd), and a VM holds at most one mapping per address, while
    * the hardware only accepts the border-colour table at the fixed
    * LOONG_BORDER_TABLE_ADDRESS.  fixed_bo_get() therefore hands out one
    * refcounted BO+VA per (file, address) and fixed_bo_put() drops the
    * reference; the winsys zero-initialises the complete object before
    * publishing it. *created reports whether this call built the object;
    * callers must not clear its contents after publication.  A
    * winsys that leaves these NULL keeps the per-client path (the
    * unit-test mock does).
    *
    * *lock returns the object's own mutex, which every user of that object
    * holds while it mutates the contents and while a submission that reads
    * them runs: the lock has to live with the shared object, because two
    * screens created from one VM have two different winsys instances (and
    * therefore two different per-screen mutexes) but write the same fixed
    * address.  The pointer stays valid while the caller keeps its
    * fixed_bo_get() reference. */
   int (*fixed_bo_get)(struct loong_winsys *ws, uint64_t address,
                       uint64_t size, uint64_t alignment,
                       struct loong_bo **bo, struct loong_va **va,
                       simple_mtx_t **lock, bool *created);
   void (*fixed_bo_put)(struct loong_winsys *ws, uint64_t address);

   int (*cs_context_create)(struct loong_winsys *ws,
                            struct loong_cs_context **out);
   int (*cs_context_destroy)(struct loong_cs_context *context);
   int (*cs_context_query_reset)(struct loong_cs_context *context,
                                 uint32_t *state, uint32_t *hangs);
   int (*cs_submit)(struct loong_cs_context *context,
                    const struct loong_cs_submit *submit,
                    struct loong_fence **fence);

   /*
    * CPIPE user compute queues.
    *
    * LG200 compute is a user-queue engine: userspace owns a ring of MCS command
    * streams and rings a doorbell; the kernel maps the MQD and presses it.
    * These wrap DRM_IOCTL_LOONGGPU_USERQ and exist only where the
    * kernel reports usable compute queues (info.has_drm_compute_queue).
    *
    * userq_create takes a GPU virtual address of a ring already mapped into
    * the device VM; userq_doorbell publishes a byte write pointer into it.
    * Returns 0 or a negative errno.
    */
   int (*userq_create)(struct loong_winsys *ws, uint32_t ip_type,
                       uint64_t queue_va, uint64_t queue_size,
                       uint32_t *queue_id);
   int (*userq_free)(struct loong_winsys *ws, uint32_t queue_id);
   int (*userq_doorbell)(struct loong_winsys *ws, uint32_t queue_id,
                         uint64_t wptr);

   int (*bo_list_create)(struct loong_winsys *ws, uint32_t count,
                         struct loong_bo *const *bos,
                         const uint8_t *priorities,
                         struct loong_bo_list **out);
   int (*bo_list_update)(struct loong_bo_list *list, uint32_t count,
                         struct loong_bo *const *bos,
                         const uint8_t *priorities);
   int (*bo_list_destroy)(struct loong_bo_list *list);

   void (*fence_reference)(struct loong_fence **dst,
                           struct loong_fence *src);
   int (*fence_wait)(struct loong_fence *fence, uint64_t timeout_ns,
                     bool *signaled);
   /* Operation errno is separate from execution result. Poll/timeout is
    * 0 + PENDING; a reported execution error is 0 + FAILED(error). */
   int (*fence_query)(struct loong_fence *fence, uint64_t timeout_ns,
                      struct loong_result *result);
   int (*fence_get_token)(struct loong_fence *fence,
                          struct loong_submit_token *token);
   int (*fence_export_fd)(struct loong_fence *fence,
                          enum loong_fence_fd_type type, int *fd);
   int (*fence_import_fd)(struct loong_winsys *ws, int fd,
                          enum loong_fence_fd_type type,
                          struct loong_fence **fence);
};

#endif
