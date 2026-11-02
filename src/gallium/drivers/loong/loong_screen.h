/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_SCREEN_H
#define LOONG_SCREEN_H

#include "loonggpu/common/loong_winsys.h"
#include "pipe/p_screen.h"
#include "util/simple_mtx.h"

struct loong_shader_cache_ops;

/* A BO/VA pair whose owner is gone but whose last submission may still name
 * it.  The query object is the case: its BO rides the draw's residency list and
 * the begin/end packets name its VA, so freeing it with the query - or right
 * after its fence signals, which the command processor can do four to five
 * submissions before the graphics pipe retires the work - leaves the GPU
 * reading a freed VA and a dangling pointer in ctx->batch_bos.  Parked pairs
 * are released by loong_screen_drain_pending_destroy() on the same retirement
 * clock as a parked resource. */
struct loong_parked_alloc {
   struct loong_bo *bo;
   struct loong_va *va;
   uint64_t size;
   bool mapped;
   uint64_t park_seq;
   struct loong_parked_alloc *next;
};

/* Resource access tracker.  Every submission records, per touched BO, the
 * fences of the submissions that still touch it and whether each one may write
 * it.  A CPU access then waits exactly the fences it conflicts with instead of
 * the whole context queue.
 *
 * The record is keyed by winsys BO identity (pointer fallback for mocks) and
 * lives on the screen, so a BO shared between two contexts - the case the
 * per-context in-flight scan cannot see - is tracked the same way as a private
 * one.  Each entry keeps a last-use fence and a separate last-writer fence per
 * context.  Slots are preallocated before submit; no live dependency is evicted
 * merely because a fifth context touches the BO. */
#define LOONG_BO_ACCESS_BUCKETS 64
struct loong_bo_access_slot {
   const struct loong_context *owner;
   struct loong_fence *last_use;
   struct loong_fence *last_writer;
   struct loong_bo_access_slot *next;
};

struct loong_bo_access {
   struct loong_bo *bo;
   uint64_t id;
   struct loong_bo_access_slot *slots;
   unsigned count;
   struct loong_bo_access *next;
};

struct loong_screen {
   struct pipe_screen base;
   struct loong_winsys *ws;
   struct loong_bo *border_color_bo;
   struct loong_va *border_color_va;
   /* LOONG_ZERO_PAGE: a page mapped at VA 0 in this screen's VM, so an
    * address-0 fault can be told apart from a hardware report that carries no
    * address (see loong_screen_map_zero_page). */
   struct loong_bo *zero_page_bo;
   struct loong_va *zero_page_va;
   /* Serializes border-table writes against the draws that consume them.
    * When the table is the per-VM shared one, this points at the lock that
    * lives with that shared object (fixed_bo_get), so two screens created from
    * one VM - which have two different winsys instances - take the *same* lock;
    * per-screen mutexes cannot express that, and screen A could rewrite the
    * entry screen B's GPU is sampling.  On the private path it points at
    * border_color_lock_storage. */
   simple_mtx_t *border_color_lock;
   simple_mtx_t border_color_lock_storage;
   /* The table is the per-VM shared one (winsys fixed_bo_get): the BO and
    * VA are borrowed, so the screen must not destroy them. */
   bool border_color_shared;
   bool no_submit;
   /* Resources whose destroy was deferred: an application may delete a
    * buffer while a draw that fetches it is still queued or executing.
    *
    * submit_seq counts every submission on this screen (any context) and
    * retired_seq the highest one whose fence has signalled.  A parked resource
    * is released only once retired_seq has passed its park point by the
    * fence-to-pipe lag, because a signalled CP fence does not mean the graphics
    * pipe stopped reading: the same fact the arena pool encodes as
    * LOONG_ARG_GRACE (loong_screen_drain_pending_destroy). */
   struct loong_resource *pending_destroy;
   simple_mtx_t pending_destroy_lock;
   uint64_t submit_seq;
   uint64_t retired_seq;
   /* os_time_get_nano() of the last submission.  The pending-destroy grace is
    * counted in submissions because a signalled fence leads the graphics pipe,
    * so a resource is only released after a few more submissions retire.  A
    * client that goes idle never makes them: the X server imports one window
    * pixmap per test, destroys it when the client exits, and then sits idle, so
    * those resources stay parked for the life of the process.  Imported
    * (dma-buf) resources are therefore released on a drained screen: every
    * in-flight fence signalled and no submission for LOONG_DRAIN_QUIET_NS.
    * Driver-owned resources keep the submission grace, because the fault it
    * prevents is a long draw still reading its own BO - which a quiet-time rule
    * alone does not cover. */
   uint64_t last_submit_ns;
   /* BO/VA pairs waiting for the retirement grace (see struct
    * loong_parked_alloc and loong_screen_park_alloc). */
   struct loong_parked_alloc *parked_allocs;
   simple_mtx_t parked_alloc_lock;
   /* Set while loong_resource_destroy() flushes the batches that name a dying
    * resource: that flush ends in the parked-list drain, which takes
    * context_lock - already held there - and simple_mtx is not recursive. */
   bool drain_suppressed;
   /* Live contexts on this screen.  The parked-resource list is screen-wide
    * (loong_resource_destroy() is handed the screen, not a context) while
    * "nothing can reference this BO any more" is a per-context condition, so
    * the drain has to be able to see every context that could still have
    * queued work. */
   struct loong_context *contexts;
   simple_mtx_t context_lock;
   /* GL_ARB_get_program_binary is gated on the screen handing out a disk
    * shader cache (st_extensions.c sets NumProgramBinaryFormats = 1 only
    * when get_disk_shader_cache() returns non-NULL), so the cache object
    * must exist even when MESA_SHADER_CACHE_DISABLE leaves its path unset. */
   struct disk_cache *disk_shader_cache;
   /* Test/embedding hook for the persistent LCO variant cache
    * (loong_shader_cache.h): when set, it replaces disk_shader_cache for the
    * driver's own get/put, so the hit path can be driven without touching the
    * filesystem.  NULL in every real screen. */
   const struct loong_shader_cache_ops *shader_cache_ops;
   /* Resource access tracker (see struct loong_bo_access). */
   simple_mtx_t bo_access_lock;
   struct loong_bo_access *bo_access[LOONG_BO_ACCESS_BUCKETS];
};

static inline struct loong_screen *
loong_screen(struct pipe_screen *screen)
{
   return (struct loong_screen *)screen;
}

/* Takes ownership of ws on success. */
struct pipe_screen *loong_screen_create(struct loong_winsys *ws);
/* Does any live context on this screen still have work the GPU can run
 * (an unsubmitted batch or an unsignalled submission)?  The screen-wide
 * parked-resource drain must not free anything while that is true. */
bool loong_screen_has_queued_work(struct loong_screen *screen);
/* Record that a submission owned by @owner still touches @bo and may write it
 * (when @writer).  Takes a fence reference; called once per touched BO from
 * the submit path, after cs_submit() succeeded. */
bool loong_screen_bo_access_prepare(struct loong_screen *screen,
                                    struct loong_bo *bo,
                                    const struct loong_context *owner);
void loong_screen_bo_access_record(struct loong_screen *screen,
                                   struct loong_bo *bo,
                                   struct loong_fence *fence,
                                   const struct loong_context *owner,
                                   bool writer);
struct loong_bo_access_result {
   unsigned waited;        /* fences this access waited for */
   unsigned cross_context; /* ... of which another context submitted */
   unsigned read_skips;    /* reader-only fences a read access skipped */
};
/* Wait for the recorded submissions that conflict with a CPU access.
 * @writers_only selects the read and discard-write cases (only GPU writers
 * conflict); false waits every recorded reference, which is what a plain CPU
 * write needs.  Returns 0 if nothing had to be waited, 1 if every conflicting
 * fence signalled, -1 if a wait failed or timed out (the caller marks the
 * context lost). */
int loong_screen_bo_access_wait(struct loong_screen *screen,
                                struct loong_bo *bo, const void *requester,
                                bool writers_only, uint64_t timeout_ns,
                                struct loong_bo_access_result *result);
/* Number of submissions the record still holds for the BO (0 = nothing in
 * flight references it).  Used to keep a discard map from renaming - or
 * waiting - when there is nothing to protect against. */
unsigned loong_screen_bo_access_count(struct loong_screen *screen,
                                      struct loong_bo *bo);
/* Copy one reference to every fence the BO's record still holds (readers and
 * writers), for a caller that must keep the BO alive past its own use of it -
 * the write-discard rename pins the old BO/VA pair this way.  Returns the
 * number of fences required (may exceed @max; caller must then release the
 * first @max refs and refuse the operation). */
unsigned loong_screen_bo_access_retain(struct loong_screen *screen,
                                       struct loong_bo *bo,
                                       struct loong_fence **out_fences,
                                       unsigned max);
/* Drop the record of a BO that is being destroyed. */
void loong_screen_bo_access_forget(struct loong_screen *screen,
                                   struct loong_bo *bo);
/* Release every record (screen destroy). */
void loong_screen_bo_access_fini(struct loong_screen *screen);

/* Program the border table entry's texel area with raw bytes packed for the
 * sampled view's format (see loong_state.c loong_pack_border_entry()). */
bool loong_screen_write_border_entry(struct loong_screen *screen,
                                     unsigned entry, const void *bytes,
                                     unsigned size);

#endif
