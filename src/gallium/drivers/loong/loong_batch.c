/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Asynchronous batch submission for the loong (LG200) Gallium driver.
 *
 * Draws append self-contained full-state command blocks into a shared,
 * persistently mapped IB BO.  A batch flush submits the accumulated IB
 * with one cs_submit and returns without waiting; the submission is
 * reaped (IB slot freed, argument arenas handed back to the pool) only after
 * the kernel confirms that its memory is reclaimable. Fence completion alone
 * does not authorise reuse. Several IB BOs rotate so the CPU builds the next
 * batch while the GPU executes the previous one.
 *
 * Argument memory is a pool of arenas.  Every submission fills its own arena
 * BO append-only and the pool hands an arena out again only after the
 * submission that filled it retired.  LOONG_ARG_GRACE (default 0) is a
 * diagnostic margin on top of that, not a correctness parameter.  The pool
 * grows instead of waiting or dropping a draw, and it never rewrites a block
 * it has handed out.
 */

#include "loong_batch.h"
#include "loong_transfer.h"

#include "loonggpu/common/loong_cmd.h"
#include "loonggpu/common/loong_descriptor.h"
#include "loong_context.h"
#include "loong_context_error.h"
#include "loong_debug.h"
#include "loong_resource.h"
#include "loong_screen.h"
#include "pipe/p_state.h"
#include "util/os_time.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_memory.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>

/* How long one submission may take before the driver calls it lost.  Heavy
 * legitimate work can outlast half a second - rendering into a 1 GB 4x MSAA
 * RGBA32F target is still running when a shorter wait expires, and a spurious
 * timeout marks the context lost and zeroes every later readback.  The
 * kernel's own lockup timeout (gfx_lockup_timeout, 2000 ms) fires first for a
 * real hang and turns the wait into an error, so a longer userspace wait does
 * not delay hang detection. */
#define LOONG_BATCH_TIMEOUT_NS UINT64_C(5000000000)

/* One submission: the IB slot it used and the argument arenas its draws
 * filled.  Freed once the fence signals; the arenas go back to the pool only
 * after the reuse grace has run. */
struct loong_pending_submission {
   struct loong_fence *fence;
   /* The argument arenas this submission filled (usually one), and the pool
    * ordinal the submission was published under - the number the reuse rule
    * counts grace from. */
   struct loong_arg_arena *arenas[LOONG_ARG_MAX_BATCH_ARENAS];
   unsigned arena_count;
   uint64_t arg_seq;
   /* The last block the submission filled, kept for the LOONG_POISON_ARG
    * check: it is the block a still-running wave is most likely to read after
    * the fence, so poisoning exactly that one keeps the window to a single
    * block. */
   struct loong_arg_arena *probe_arena;
   uint64_t probe_offset;
   uint64_t probe_size;
   /* Snapshot of the raw residency entries.  Long-lived entries such as
    * shader uploads are owned by their state object, so the batch cannot
    * take a generic reference; the snapshot lets teardown wait for exactly
    * the submissions that still mention one of them. */
   struct loong_bo *bos[LOONG_BATCH_MAX_BOS];
   unsigned bo_count;
   /* Batch-held pipe_resource references transferred from the context
    * batch at submit time: the GPU may still be reading the BOs while
    * the application unbinds or deletes the resources, so the reference
    * keeps them alive until this submission's fence signals. */
   struct pipe_resource **resources;
   unsigned resource_count;
   /* Timeline ordinal of this submission (loong_timeline_publish), 0 if the
    * submission was never published.  The retire stamp is looked up by it. */
   uint64_t timeline_seq;
   /* Screen-wide submission ordinal (loong_screen.submit_seq).  A parked
    * resource is released only once loong_screen.retired_seq has moved past
    * this submission's ordinal by the same lag the arena pool encodes as
    * LOONG_ARG_GRACE. */
   uint64_t screen_seq;
};

static void loong_timeline_retire(uint64_t seq);

static struct loong_screen *
loong_batch_screen(struct loong_context *ctx)
{
   return loong_screen(ctx->base.screen);
}

static struct loong_winsys *
loong_batch_ws(struct loong_context *ctx)
{
   return loong_batch_screen(ctx)->ws;
}

/* ---- the argument arena pool -------------------------------------------
 *
 * The reuse distance that matters is not the number of submissions still in
 * the driver's in-flight ring: a submission leaves that ring when its fence
 * signals while the graphics pipe keeps running past that point.  The pool
 * therefore counts *submissions* (pool.retired vs arena.seq + pool.grace) and
 * nothing else.
 */

/* "Owned by the batch being built": an arena that has no submission ordinal yet
 * but must not be recycled.  Any value outside the ordinal range would do; this
 * one is also the "not a real submission" marker. */
#define LOONG_ARG_SEQ_FILLING UINT64_MAX

static uint64_t
loong_arg_align(uint64_t bytes)
{
   return align64(bytes, LOONG_ARG_BLOCK_ALIGN);
}

/* Bytes one draw's block can occupy: the whole argument layout when a geometry
 * stage is bound, the end of the vertex storage table otherwise.
 *
 * The smaller figure is not a guess about what a draw "usually" writes - it is
 * the highest offset the argument writer can reach without a geometry variant.
 * Every GS-owned table (storage, resources, uniform blocks), the GS constant
 * window and the GS-safe vertex constant window are written only by a draw that
 * has a geometry variant; see loong_state_write_draw_arguments, which also gates
 * the one unconditional zero of the GS-safe window on the same condition. */
uint64_t
loong_arg_block_extent(bool gs_bound)
{
   return gs_bound ? (uint64_t)LOONG_ARGUMENT_REQUIRED_SIZE
                   : (uint64_t)LOONG_ARGUMENT_GS_SSBO_DESCRIPTOR_OFFSET;
}

/* The counters are the interface: printed every 1024 recycles when
 * LOONG_STAT_ARENA is set, and on demand from the draw summary. */
void
loong_arg_pool_report(struct loong_context *ctx, const char *why)
{
   struct loong_arg_pool *pool = &ctx->arg_pool;

   unsigned filling = 0, virgin = 0, waiting = 0, stale = 0;

   if (!pool->count)
      return;
   for (unsigned i = 0; i < pool->count; ++i) {
      const struct loong_arg_arena *a = pool->arenas[i];

      if (a->on_free_list)
         continue;
      if (a == pool->current || a->seq == LOONG_ARG_SEQ_FILLING)
         filling++;
      else if (a->seq == 0)
         virgin++;
      else if (a->seq + pool->grace > pool->retired)
         waiting++;
      else
         stale++;
   }
   fprintf(stderr,
           "loong: argument arenas (%s): %u arenas (%u filling, %u virgin, "
           "%u in grace, %u recyclable-but-not), %u free, %llu KiB each, "
           "%llu KiB resident (high %llu KiB), %llu reused, %llu grown, "
           "%llu destroyed, %llu retained, %llu multi-arena submissions, "
           "grace %u, retired %llu/%llu\n",
           why ? why : "stats", pool->count, filling, virgin, waiting, stale,
           pool->free_count,
           (unsigned long long)(pool->arena_capacity / 1024),
           (unsigned long long)(pool->bytes_resident / 1024),
           (unsigned long long)(pool->bytes_high / 1024),
           (unsigned long long)pool->reused, (unsigned long long)pool->grown,
           (unsigned long long)ctx->stats.arena_destroyed,
           (unsigned long long)pool->retained,
           (unsigned long long)pool->multi_arena, pool->grace,
           (unsigned long long)pool->retired,
           (unsigned long long)pool->sequence);
}

/* Is @arena still one of the pool's arenas?
 *
 * A pointer recorded for later (the fault dump's arena, the poison check's) is
 * not a reference: a trim can destroy a free arena in between, so every
 * consumer of such a pointer asks here first instead of reading freed memory.
 */
bool
loong_arg_pool_owns(const struct loong_context *ctx,
                    const struct loong_arg_arena *arena)
{
   if (!arena)
      return false;
   for (unsigned i = 0; i < ctx->arg_pool.count; ++i) {
      if (ctx->arg_pool.arenas[i] == arena)
         return true;
   }
   return false;
}
/* Make one arena the draw path's current view.  Every consumer of
 * ctx->argument_bo/argument_address/argument_map reads that view, so this is the
 * only place the five fields move together. */
static void
loong_arg_use_arena(struct loong_context *ctx, struct loong_arg_arena *arena)
{
   /* An arena switch can occur between identical draws in one submission.
    * The cached residency list covers the previous arena, so the next draw
    * must register this BO even when its bound resources did not change.
    */
   ctx->residency_signature_valid = false;
   ctx->argument_arena = arena;
   ctx->argument_bo = arena->bo;
   ctx->argument_va = arena->va;
   ctx->argument_address = arena->address;
   ctx->argument_map = arena->map;
   ctx->argument_size = arena->capacity;
}

/* Fill an arena's reachable descriptor slots with the null-buffer descriptor.
 *
 * A slot the hardware can reach that no draw packed must name a mapped page: a
 * zero descriptor is a fetch at VA 0, which is the fault this padding exists to
 * prevent (loong_draw_init documents the shape).  With one arena per submission
 * every arena needs the padding, and a freshly zeroed arena is exactly the
 * hazard - the first arena is padded by draw_init once the null buffer exists,
 * later ones here. */
void
loong_arg_fill_padding(struct loong_context *ctx, struct loong_arg_arena *arena)
{
   uint32_t descriptor[LOONG_BUFFER_DESCRIPTOR_DWORDS] = {0};
   uint8_t template[4096];

   if (!arena || !arena->map || !ctx->null_buffer_address ||
       !ctx->null_buffer_size)
      return;
   if (!loong_pack_null_buffer_descriptor(descriptor, ctx->null_buffer_address,
                                          ctx->null_buffer_size))
      return;
   memset(template, 0, sizeof(template));
   for (size_t off = 0; off + sizeof(descriptor) <= sizeof(template);
        off += (size_t)LOONG_DESCRIPTOR_SLOT_SIZE)
      memcpy(template + off, descriptor, sizeof(descriptor));
   for (uint64_t off = 0; off < arena->capacity; off += sizeof(template)) {
      const size_t chunk =
         (size_t)MIN2(sizeof(template), arena->capacity - off);

      memcpy(arena->map + off, template, chunk);
   }
}
/* Create one arena.  @answering_empty is true when the pool is growing
 * because the free list was empty, a path that must never block. */
static struct loong_arg_arena *
loong_arg_create(struct loong_context *ctx, bool answering_empty)
{
   struct loong_winsys *ws = loong_batch_ws(ctx);
   const struct loong_winsys_info *info = ws->get_info(ws);
   struct loong_arg_pool *pool = &ctx->arg_pool;
   const uint64_t capacity = pool->arena_capacity;
   struct loong_arg_arena *arena;
   struct loong_bo *bo = NULL;
   struct loong_va *va = NULL;
   uint64_t address = 0;
   void *map = NULL;
   int ret;

   /* The pool never waits: it grows, and loong_arg_take() has already reaped
    * and retried the free list before asking for a new arena.  Reaching the
    * debug ceiling here therefore means "nothing recyclable", which the caller
    * reports as a real OOM rather than as a stall. */
   if (pool->limit && pool->count >= pool->limit)
      return NULL;
   /* Grow the pointer array before anything is allocated: a failure past this
    * point only has to undo the BO/VA pair, never the array. */
   if (pool->count == pool->capacity) {
      const unsigned next = pool->capacity ? pool->capacity * 2 : 8;
      struct loong_arg_arena **grown =
         realloc(pool->arenas, next * sizeof(*grown));

      if (!grown)
         return NULL;
      pool->arenas = grown;
      pool->capacity = next;
   }

   arena = calloc(1, sizeof(*arena));
   if (!arena)
      return NULL;
   ret = ws->bo_create(ws, capacity, info->min_alignment, LOONG_BO_DOMAIN_GTT,
                       LOONG_BO_CPU_ACCESS, &bo);
   if (ret == -ENOSPC)
      ret = ws->bo_create(ws, capacity, info->min_alignment, LOONG_BO_DOMAIN_VRAM,
                          LOONG_BO_CPU_ACCESS, &bo);
   if (ret)
      goto fail;
   loong_bo_alloc_trace("args", capacity, bo);
   ret = ws->bo_map(bo, &map);
   if (ret || !map) {
      ret = ret ? ret : -EIO;
      goto fail_bo;
   }
   ret = ws->va_alloc(ws, capacity, info->min_alignment, &va, &address);
   if (ret)
      goto fail_map;
   ret = ws->bo_va_map(bo, 0, capacity, va, LOONG_VA_READ | LOONG_VA_WRITE);
   if (ret)
      goto fail_va;
   /* Zero once, at creation.  An all-zero descriptor is a fetch from VA 0, so
    * the bytes a draw does not write have to read as a well formed "absent"
    * record rather than as whatever the BO contained; and this is the only
    * whole-arena memset an arena ever gets - the per-draw path never clears a
    * block (see loong_state_write_draw_arguments, which zeroes the specific
    * windows a draw can leave unwritten).  loong_arg_fill_padding() writes
    * every 4 KiB chunk of the arena afterwards, so the zero fill is needed
    * only for the first arena, created before the null buffer exists. */
   if (!ctx->null_buffer_address)
      memset(map, 0, capacity);
   arena->map = map;
   arena->capacity = capacity;
   loong_arg_fill_padding(ctx, arena);

   arena->bo = bo;
   arena->va = va;
   arena->address = address;
   arena->map = map;
   arena->capacity = capacity;
   arena->used = 0;
   arena->seq = LOONG_ARG_SEQ_FILLING;
   arena->id = pool->count;
   arena->on_free_list = false;
   pool->arenas[pool->count++] = arena;
   pool->created++;
   if (answering_empty)
      pool->grown++;
   pool->bytes_resident += capacity;
   pool->bytes_high = MAX2(pool->bytes_high, pool->bytes_resident);
   pool->high_water = MAX2(pool->high_water, pool->count);
   ctx->stats.arena_created = pool->created;
   ctx->stats.arena_grown = pool->grown;
   ctx->stats.arena_reused = pool->reused;
   ctx->stats.arena_high_water = pool->high_water;
   ctx->stats.arena_bytes = pool->bytes_resident;
   if (pool->stat) {
      fprintf(stderr, "loong: arena %u created (in flight %u, retired %llu of "
                      "%llu)\n", arena->id, ctx->in_flight_count,
              (unsigned long long)pool->retired,
              (unsigned long long)pool->sequence);
      loong_arg_pool_report(ctx, "grow");
   } else if (LOONG_DBG(LOONG_DBG_STAT_DRAW)) {
      fprintf(stderr,
              "loong: argument arena %u created (%llu KiB, %u arenas, "
              "%llu KiB resident, in flight %u, retired %llu of %llu, %u free)\n",
              arena->id, (unsigned long long)(capacity / 1024), pool->count,
              (unsigned long long)(pool->bytes_resident / 1024),
              ctx->in_flight_count, (unsigned long long)pool->retired,
              (unsigned long long)pool->sequence, pool->free_count);
   }
   return arena;

fail_va:
   fprintf(stderr, "loong: argument arena VA map failed (%d, %llu bytes)\n",
           ret, (unsigned long long)capacity);
   ws->va_free(va);
fail_map:
   ws->bo_unmap(bo);
fail_bo:
   ws->bo_destroy(bo);
fail:
   free(arena);
   return NULL;
}



/* Destroy one arena.  Only reachable for an arena on the free list: a destructor
 * that could race a submission is the one thing this model must not have. */
static void
loong_arg_destroy(struct loong_context *ctx, struct loong_arg_arena *arena)
{
   struct loong_winsys *ws = loong_batch_ws(ctx);
   struct loong_arg_pool *pool = &ctx->arg_pool;

   for (unsigned i = 0; i < pool->count; ++i) {
      if (pool->arenas[i] != arena)
         continue;
      pool->count--;
      pool->arenas[i] = pool->arenas[pool->count];
      pool->arenas[pool->count] = NULL;
      break;
   }
   if (ctx->argument_arena == arena) {
      /* The draw path's view names the arena it last wrote.  Nothing may keep a
       * dangling BO here: the next allocation refreshes the view. */
      ctx->argument_arena = NULL;
      ctx->argument_bo = NULL;
      ctx->argument_va = NULL;
      ctx->argument_address = 0;
      ctx->argument_map = NULL;
      ctx->argument_size = 0;
   }
   /* LOONG_ARG_LEAK_ARENAS=1 retires the arena but keeps its BO, its VA and the
    * mapping alive.  The switch exists to separate the two readings of a fault on
    * a retired arena's base: a GPU still executing work that names the block (the
    * access then succeeds with the mapping left in place, and whatever is wrong
    * stays wrong), versus an address that is wrong on the CPU side (the fault
    * moves or persists at a different VA).  It leaks by construction. */
   static int leak_arenas = -1;

   if (leak_arenas < 0)
      leak_arenas = getenv("LOONG_ARG_LEAK_ARENAS") != NULL;
   if (!leak_arenas) {
      if (arena->map)
         ws->bo_unmap(arena->bo);
      if (arena->va) {
         ws->bo_va_unmap(arena->bo, 0, arena->capacity, arena->va);
         ws->va_free(arena->va);
      }
      ws->bo_destroy(arena->bo);
   } else {
      ctx->stats.arena_retained++;
   }
   pool->bytes_resident -= arena->capacity;
   ctx->stats.arena_bytes = pool->bytes_resident;
   ctx->stats.arena_destroyed++;
   free(arena);
}

/* Take an already-recyclable arena and give it a fresh filling marker. */
static struct loong_arg_arena *
loong_arg_take_free(struct loong_context *ctx)
{
   struct loong_arg_pool *pool = &ctx->arg_pool;
   struct loong_arg_arena *arena = NULL;

   for (unsigned i = 0; i < pool->count; ++i) {
      if (pool->arenas[i]->on_free_list) {
         arena = pool->arenas[i];
         break;
      }
   }
   if (!arena)
      return NULL;

   arena->on_free_list = false;
   arena->used = 0;
   arena->seq = LOONG_ARG_SEQ_FILLING;
   pool->free_count--;
   pool->reused++;
   ctx->stats.arena_reused = pool->reused;
   if (pool->stat && (pool->reused & 1023) == 0)
      loong_arg_pool_report(ctx, "reuse");
   return arena;
}

/* Take an arena out of the free list, or grow the pool. */
static struct loong_arg_arena *
loong_arg_take(struct loong_context *ctx)
{
   struct loong_arg_pool *pool = &ctx->arg_pool;
   struct loong_arg_arena *arena = loong_arg_take_free(ctx);

   if (arena)
      return arena;
   arena = loong_arg_create(ctx, true);
   if (arena || !pool->limit)
      return arena;
   /* The ceiling is a memory bound, not a reason to drop a draw.  An arena
    * whose submission has retired is already recyclable; it just has not been
    * reaped yet, and reaping happens on the submit path - a context that only
    * now reached the ceiling may not have submitted since.  Reap, then try the
    * free list once more; only a pool with nothing recyclable is a real OOM. */
   loong_arg_pool_reap(ctx);
   arena = loong_arg_take_free(ctx);
   if (arena)
      return arena;
   fprintf(stderr,
           "loong: argument arena pool is at its LOONG_ARG_ARENAS ceiling "
           "(%u arenas) with nothing recyclable; the draw is abandoned "
           "instead of being made to wait\n",
           pool->limit);
   return NULL;
}

/* The whole reuse rule, in one place: an arena may be filled again when the
 * submission that filled it has retired (the kernel fence), plus the optional
 * diagnostic margin pool.grace.  Never rewrite a block that is still owned,
 * and recycle whole arenas, never bytes. */
void
loong_arg_pool_reap(struct loong_context *ctx)
{
   struct loong_arg_pool *pool = &ctx->arg_pool;

   if (!pool->count)
      return;
   if (ctx->lost) {
      /* A submission that never retired may still be reading its arena.
       * Keep every one of them - the pool stops recycling entirely. */
      if (!pool->retained) {
         pool->retained = pool->count;
         ctx->stats.arena_retained = pool->retained;
         loong_arg_pool_report(ctx, "lost: arenas retained");
      }
      return;
   }
   for (unsigned i = 0; i < pool->count; ++i) {
      struct loong_arg_arena *arena = pool->arenas[i];

      if (arena->on_free_list || arena == pool->current || arena->pinned)
         continue;
      if (arena->seq == 0 || arena->seq == LOONG_ARG_SEQ_FILLING)
         continue;
      if (arena->seq + pool->grace > pool->retired)
         continue;
      arena->on_free_list = true;
      arena->used = 0;
      pool->free_count++;
   }
   /* Hand the slack back, but not on every reap.
    *
    * Trimming to LOONG_ARG_FREE_TARGET every time makes the free list fight
    * the workload: it destroys an arena the next submission would have taken,
    * so the pool then has to create one.  Trimming once per
    * LOONG_ARG_TRIM_INTERVAL retired submissions keeps the memory bound and
    * costs one destroy per interval.
    *
    * Trim on whichever comes first: the periodic interval, or a free list
    * deeper than LOONG_ARG_FREE_TARGET + LOONG_ARG_FREE_SLACK.  The second
    * trigger is what bounds the *residency*; the minimum interval keeps a
    * burst from trimming on every single reap.
    *
    * Freeing an arena is safe here and only here: it is on the free list, so
    * retired >= seq + grace already holds for it. */
   if (pool->retired >= pool->last_trim + LOONG_ARG_TRIM_INTERVAL ||
       (pool->free_count > LOONG_ARG_FREE_TARGET + loong_dbg.arg_slack &&
        pool->retired >= pool->last_trim + LOONG_ARG_TRIM_MIN_INTERVAL)) {
      /* Halve the slack rather than dropping it to the floor: the workload's own
       * equilibrium is what the free list should settle at, and halving walks
       * towards it from above without ever destroying an arena the next
       * submission would have taken. */
      const unsigned target = MAX2(LOONG_ARG_FREE_TARGET, pool->free_count / 2);

      pool->last_trim = pool->retired;
      while (pool->free_count > target) {
         struct loong_arg_arena *victim = NULL;

         for (unsigned i = 0; i < pool->count; ++i) {
            if (pool->arenas[i]->on_free_list) {
               victim = pool->arenas[i];
               break;
            }
         }
         if (!victim)
            break;
         pool->free_count--;
         loong_arg_destroy(ctx, victim);
      }
      if (pool->stat)
         loong_arg_pool_report(ctx, "trim");
   }
   if (pool->stat && (pool->retired & 8191) == 0)
      loong_arg_pool_report(ctx, "reap");
   if (pool->stat &&
       pool->count > ctx->in_flight_count + pool->grace + 4) {
      static unsigned warned;

      if (warned < 8) {
         warned++;
         loong_arg_pool_report(ctx, "over the working set");
      }
   }
}

/* Record that a submission with ordinal @seq retired.  Called from the reap path
 * and from the synchronous submit; nothing else moves pool.retired. */
void
loong_arg_pool_retired(struct loong_context *ctx, uint64_t seq)
{
   struct loong_arg_pool *pool = &ctx->arg_pool;

   if (!seq)
      return;
   pool->retired = MAX2(pool->retired, seq);
   loong_arg_pool_reap(ctx);
}

static void loong_ib_pool_reap(struct loong_context *ctx);
static struct loong_ib_chunk *loong_ib_pool_take(struct loong_context *ctx);
static void loong_ib_chunk_seal(struct loong_context *ctx,
                                struct loong_ib_chunk *chunk, uint64_t seq);

/* One submission retired: advance the pool's clock and let every consumer of
 * it act.  Every retirement site goes through here rather than calling the
 * arena pool directly, because forgetting one of the two pools is silent - it
 * shows up as memory the driver never gets back, not as a wrong frame. */
static void
loong_batch_submission_retired(struct loong_context *ctx, uint64_t seq)
{
   loong_arg_pool_retired(ctx, seq);
   loong_ib_pool_reap(ctx);
}

/* Publish the pending submission: every arena the batch filled takes the new
 * ordinal, and the next draw starts a new arena.  Returns the ordinal, which the
 * pending submission keeps so its retirement can advance pool.retired. */
uint64_t
loong_arg_pool_publish(struct loong_context *ctx)
{
   struct loong_arg_pool *pool = &ctx->arg_pool;
   const uint64_t seq = ++pool->sequence;
   bool current_registered = false;

   for (unsigned i = 0; i < ctx->batch_arena_count; ++i) {
      struct loong_arg_arena *arena = ctx->batch_arenas[i];

      /* Always the newest ordinal.  An arena can serve two consecutive
       * submissions (a block reserved before the batch was cut), and the later
       * ordinal is the one that protects both blocks - stamping only the FILLING
       * marker left the second block one submission short of the grace. */
      arena->seq = seq;
      if (arena == pool->current)
         current_registered = true;
   }
   /* Keep filling the current arena when this submission holds none of its
    * blocks; otherwise the next draw would start an arena of its own while this
    * one still had room. */
   if (!pool->current || current_registered)
      pool->current = NULL;
   if (ctx->batch_arena_count > 1) {
      pool->multi_arena++;
      if (pool->stat && pool->multi_arena < 6) {
         fprintf(stderr,
                 "loong: submission spans %u arenas (%u draws, %llu dwords):",
                 ctx->batch_arena_count, ctx->batch_draw_count,
                 (unsigned long long)ctx->batch_dwords);
         for (unsigned i = 0; i < ctx->batch_arena_count; ++i)
            fprintf(stderr, " [%u used %llu/%llu]",
                    ctx->batch_arenas[i]->id,
                    (unsigned long long)ctx->batch_arenas[i]->used,
                    (unsigned long long)ctx->batch_arenas[i]->capacity);
         fprintf(stderr, "\n");
      }
   }
   return seq;
}

/* The batch is gone without having been submitted (discard / refused submit /
 * context teardown): its arenas are exactly as free as they were before the
 * first draw, and this is the only place a bump cursor is ever rewound.  Safe
 * precisely because nothing referencing them reached the GPU. */
static void
loong_arg_release_batch(struct loong_context *ctx)
{
   struct loong_arg_pool *pool = &ctx->arg_pool;

   for (unsigned i = 0; i < ctx->batch_arena_count; ++i) {
      struct loong_arg_arena *arena = ctx->batch_arenas[i];

      if (arena->pinned) {
         /* A pinned arena is one whose block could not be recorded on the
          * submission that references it (the arena list was full).  Rewinding
          * its cursor or putting it on the free list would hand live bytes to the
          * next draw - the one thing the whole model exists to prevent. */
         continue;
      }
      arena->used = 0;
      if (arena == pool->current) {
         /* Still the arena being filled: keep the FILLING marker so publishing
          * stamps it. */
         arena->seq = LOONG_ARG_SEQ_FILLING;
         continue;
      }
      arena->seq = 0;
      if (!arena->on_free_list) {
         arena->on_free_list = true;
         pool->free_count++;
      }
   }
   ctx->batch_arena_count = 0;
   ctx->batch_argument_first_offset = 0;
}

bool
loong_arg_pool_init(struct loong_context *ctx)
{
   struct loong_arg_pool *pool = &ctx->arg_pool;
   struct loong_winsys *ws = loong_batch_ws(ctx);
   const struct loong_winsys_info *info = ws->get_info(ws);
   const unsigned cap = loong_batch_draws_cap(LOONG_BATCH_DRAW_CAPACITY);
   const uint64_t alignment = info->min_alignment ? info->min_alignment : 1;

   memset(pool, 0, sizeof(*pool));
   /* How big one arena is.
    *
    * It has to hold a full-depth batch of the *common* block kind, which is a
    * draw with no geometry stage: every block but the last is paid for at the
    * common extent, and the last carries the full reservation, because a block
    * is always *reserved* at the largest layout and only shrunk after the draw
    * wrote it.  A geometry batch is the exception: it does not fit, so such a
    * submission continues in a second arena - which is exactly what the arena
    * list on the submission is for - and the common case stays small.
    *
    * The size is rounded to the winsys alignment, not to the block alignment:
    * bo_create()/va_alloc()/bo_va_map() all take the same size, and a size that
    * is not a multiple of min_alignment makes the VA mapping fail. */
   const uint64_t blocks = cap ? cap - 1 : 0;

   pool->arena_capacity =
      align64(loong_arg_align(blocks * loong_arg_align(
                                 LOONG_ARGUMENT_GS_SSBO_DESCRIPTOR_OFFSET) +
                              loong_arg_align(LOONG_ARGUMENT_REQUIRED_SIZE)),
              alignment);
   pool->grace = loong_dbg.arg_grace;
   pool->limit = loong_dbg.arg_arenas;
   pool->stat = LOONG_DBG(LOONG_DBG_STAT_ARENA);
   /* Every block is reserved at the *common* layout and adjusted to what the
    * draw actually wrote once its arguments exist (loong_batch_argument_used);
    * the geometry extent is charged only to the draws that have a geometry stage,
    * because the variant of this draw is resolved after the block is reserved
    * (loong_draw_build_state runs behind loong_batch_alloc_argument). */
   ctx->argument_extent = loong_arg_align(loong_arg_block_extent(false));
   if (!loong_arg_create(ctx, false)) {
      fprintf(stderr, "loong: cannot create the first argument arena\n");
      return false;
   }
   loong_arg_use_arena(ctx, pool->arenas[0]);
   /* The first arena is the one being filled: without this every context would
    * create a second arena on its first draw and leave the first one orphaned
    * (seq 0, never on the free list, never recyclable).  Its seq is the FILLING
    * marker loong_arg_create() already set, which is what makes publishing stamp
    * it with the submission's ordinal. */
   pool->current = pool->arenas[0];
   if (pool->stat || LOONG_DBG(LOONG_DBG_STAT_DRAW))
      fprintf(stderr,
              "loong: argument arenas: %llu KiB each, block %llu/%llu bytes, "
              "grace %u (LOONG_ARG_GRACE)%s\n",
              (unsigned long long)(pool->arena_capacity / 1024),
              (unsigned long long)loong_arg_block_extent(false),
              (unsigned long long)LOONG_ARGUMENT_REQUIRED_SIZE,
              pool->grace,
              pool->limit ? " with a LOONG_ARG_ARENAS ceiling" : "");
   return true;
}

void
loong_arg_pool_fini(struct loong_context *ctx)
{
   struct loong_winsys *ws = loong_batch_ws(ctx);
   struct loong_arg_pool *pool = &ctx->arg_pool;

   /* Loss alone does not say whether these arenas reached the GPU. Keep them
    * whenever accepted-work ownership is unresolved, as for the IB pool. */
   if (ctx->lost && !loong_batch_can_reclaim(ctx))
      return;
   for (unsigned i = 0; i < pool->count; ++i) {
      struct loong_arg_arena *arena = pool->arenas[i];

      if (arena->map)
         ws->bo_unmap(arena->bo);
      if (arena->va) {
         ws->bo_va_unmap(arena->bo, 0, arena->capacity, arena->va);
         ws->va_free(arena->va);
      }
      ws->bo_destroy(arena->bo);
      free(arena);
   }
   free(pool->arenas);
   memset(pool, 0, sizeof(*pool));
   ctx->argument_arena = NULL;
   ctx->argument_bo = NULL;
   ctx->argument_va = NULL;
   ctx->argument_address = 0;
   ctx->argument_map = NULL;
   ctx->argument_size = 0;
}


static void
loong_pending_free(struct loong_context *ctx,
                   struct loong_pending_submission *pending)
{
   struct loong_winsys *ws = loong_batch_ws(ctx);
   /* The argument arenas need nothing here: they belong to the pool, and the
    * pooling decision is pool.retired vs arena.seq + grace, which the caller
    * advances through loong_arg_pool_retired() with this submission's ordinal. */
   ws->fence_reference(&pending->fence, NULL);
   for (unsigned i = 0; i < pending->resource_count; ++i)
      pipe_resource_reference(&pending->resources[i], NULL);
   FREE(pending->resources);
   FREE(pending);
}

/* Dump the submissions the GPU was running (loong_batch.c, later in this
 * file).  Forward-declared because the fence-timeout path needs it and that
 * path is above the definition. */
static void loong_batch_dump_interrupted(struct loong_context *ctx, int ret);

/* Is the engine done with this submission - provably, without waiting?
 *
 * The kernel's retirement answer, which is not the same question as "did the
 * fence signal": a fence the fallback timer ends says "finished", and only
 * retirement says "and the pipe may not still be reading these bytes".  Asking
 * costs one ioctl; waiting costs a stall until the GPU catches up, and on a
 * four-deep IB ring that is every fourth submission.
 *
 * An unconfirmed result stays in flight. Blocking callers use the same
 * retirement requirement before releasing resources or allowing CPU access.
 */
static bool
loong_pending_retired(struct loong_context *ctx,
                      struct loong_pending_submission *pending)
{
   struct loong_winsys *ws = loong_batch_ws(ctx);
   struct loong_result result;

   if (!ws->fence_query || !pending->fence)
      return false;
   ctx->stats.reclaim_polls++;
   if (ws->fence_query(pending->fence, 0, &result))
      return false;
   if (result.state != LOONG_RESULT_SUCCESS || !result.reclaim_safe)
      return false;
   ctx->stats.reclaim_retired++;
   return true;
}

/* A timer-completed fence can precede hardware retirement. Keep the original
 * wait budget while polling that independent result; a transient query error
 * must neither authorise reuse nor turn into an unbounded wait.
 */
static int
loong_batch_wait_reclaim(struct loong_context *ctx, struct loong_fence *fence,
                          bool *signaled)
{
   struct loong_winsys *ws = loong_batch_ws(ctx);
   *signaled = false;
   if (!ws->fence_query)
      return -ENOTSUP;

   const int64_t deadline = os_time_get_nano() + LOONG_BATCH_TIMEOUT_NS;
   int ret = ws->fence_wait(fence, LOONG_BATCH_TIMEOUT_NS, signaled);
   if (ret || !*signaled)
      return ret ? ret : -ETIMEDOUT;

   for (;;) {
      struct loong_result result = {0};
      ret = ws->fence_query(fence, 0, &result);
      if (!ret) {
         if (result.state == LOONG_RESULT_FAILED)
            return result.error ? result.error : -EIO;
         if (result.state == LOONG_RESULT_SUCCESS && result.reclaim_safe)
            return 0;
      } else if (ret != -EAGAIN && ret != -EINTR) {
         return ret;
      }
      const int64_t remaining = deadline - os_time_get_nano();
      if (remaining <= 0)
         return -ETIMEDOUT;
      os_time_sleep(MIN2(DIV_ROUND_UP(remaining, 1000), 1000));
   }
}

/* Wait for a submission's memory to become reclaimable. A failed wait marks
 * the context lost and leaves the submission's references intact.
 */
static bool
loong_pending_wait(struct loong_context *ctx,
                   struct loong_pending_submission *pending)
{
   struct loong_winsys *ws = loong_batch_ws(ctx);
   bool signaled = false;
   int ret = loong_batch_wait_reclaim(ctx, pending->fence, &signaled);
   if (ret) {
      uint32_t reset_state = 0, hangs = 0;
      ctx->lost = true;
      const int qret = ws->cs_context_query_reset(ctx->cs, &reset_state, &hangs);
      if (!qret && (reset_state || hangs))
         ctx->reset_observed = true;
      /* The query return code is part of the record: reset=0/0 is printed both
       * when the device really was not reset and when the query itself failed,
       * and those two need opposite responses (drop the submission / wait).
       * The ioctl is DRM_LOONGGPU_CTX with LOONGGPU_CTX_OP_QUERY_STATE, whose
       * kernel side compares adev->gpu_reset_counter against the context's
       * cached value, so a working query is the only way user space can learn
       * that the recovery path ran. */
      loong_loge("batch fence failed (%d, signaled=%d, reset=%u/%u, query=%d)",
                 ret, signaled, reset_state, hangs, qret);
      /* Where the command processor stopped, in draw ordinals, without needing
       * a dump file: (submission mod 256) << 24 | draw ordinal, written by the
       * last draw that actually executed. */
      if (ctx->marker_map) {
         const uint32_t live = *(volatile const uint32_t *)ctx->marker_map;

         loong_loge("draw marker %08x: submission %u (mod 256) reached draw %u"
                    " of %u in the last marked batch; this submission carried %u",
                    live, live >> 24, live & 0xfffff,
                    ctx->batch_draw_count ? ctx->batch_draw_count : 0,
                    ctx->batch_draw_count);
      }
      /* The submission that faulted is the one that never signals, so a fence
       * timeout is the only user-space observation of the fault itself (the
       * kernel answers a protection fault with a reset, and the killed
       * submission's fence is the one left unsignaled).  Dump the recent
       * submissions' bytes here: without this the IB that made the GPU ask for
       * an unmapped address is gone by the time anyone looks. */
      loong_batch_dump_interrupted(ctx, ret);
      return false;
   }
   loong_timeline_retire(pending->timeline_seq);
   return true;
}

/* LOONG_POISON_ARG (loong_debug.h): the original bytes of the one block that
 * was poisoned, so a poison that found nothing can be taken back without
 * guessing what was there.  One block at a time on purpose - the window in
 * which the poison is live is the only thing the knob shows, and a second
 * armed block would blur when a fault happened.
 *
 * The block is named by (arena, offset) rather than by a ring region: an
 * arena can be recycled while a poison is armed only when the grace is
 * overridden to a value that is wrong on purpose (LOONG_ARG_GRACE=0), and the
 * arm records the submission ordinal so the restore is skipped in exactly
 * that case instead of writing stale bytes into an arena that is back in
 * service. */
static uint8_t *argument_poison_backup;
static struct loong_arg_arena *argument_poison_arena;
static uint64_t argument_poison_offset;
static uint64_t argument_poison_size;
static uint64_t argument_poison_seq;
static bool argument_poison_live;

static void
loong_poison_argument_restore(struct loong_context *ctx)
{
   if (!argument_poison_live)
      return;
   argument_poison_live = false;
   if (!argument_poison_arena || !argument_poison_backup)
      return;
   if (!loong_arg_pool_owns(ctx, argument_poison_arena)) {
      /* A trim destroyed it: there is nothing to put back. */
      argument_poison_arena = NULL;
      return;
   }
   if (argument_poison_arena->seq != argument_poison_seq) {
      fprintf(stderr,
              "loong: argument poison dropped: arena %u was recycled "
              "(was submission %llu, now %llu)\n",
              argument_poison_arena->id,
              (unsigned long long)argument_poison_seq,
              (unsigned long long)argument_poison_arena->seq);
      return;
   }
   memcpy(argument_poison_arena->map + argument_poison_offset,
          argument_poison_backup, argument_poison_size);
   fprintf(stderr, "loong: argument poison cleared (arena %u +0x%llx)\n",
           argument_poison_arena->id,
           (unsigned long long)argument_poison_offset);
}

static void
loong_poison_argument(struct loong_arg_arena *arena, uint64_t offset,
                      uint64_t size)
{
   if (!arena || !arena->map || !size || size > LOONG_ARGUMENT_REQUIRED_SIZE)
      return;
   if (!argument_poison_backup)
      argument_poison_backup = malloc(LOONG_ARGUMENT_REQUIRED_SIZE);
   if (!argument_poison_backup)
      return;
   memcpy(argument_poison_backup, arena->map + offset, size);
   loong_state_poison_addresses(arena->map + offset, loong_dbg.poison_arg_addr);
   argument_poison_arena = arena;
   argument_poison_offset = offset;
   argument_poison_size = size;
   argument_poison_seq = arena->seq;
   argument_poison_live = true;
   fprintf(stderr,
           "loong: argument poison armed: arena %u +0x%llx (%llu bytes) "
           "value 0x%llx, submission %llu\n",
           arena->id, (unsigned long long)offset, (unsigned long long)size,
           (unsigned long long)loong_dbg.poison_arg_addr,
           (unsigned long long)argument_poison_seq);
}

static void
loong_batch_pop_in_flight(struct loong_context *ctx)
{
   struct loong_screen *screen = loong_batch_screen(ctx);
   simple_mtx_lock(&screen->context_lock);
   ctx->in_flight[ctx->in_flight_head] = NULL;
   ctx->in_flight_head = (ctx->in_flight_head + 1) % LOONG_MAX_IN_FLIGHT;
   ctx->in_flight_count--;
   simple_mtx_unlock(&screen->context_lock);
}

void
loong_batch_reap(struct loong_context *ctx)
{
   bool reaped = false;
   struct loong_arg_arena *probe_arena = NULL;
   uint64_t probe_offset = 0, probe_size = 0;
   while (ctx->in_flight_count) {
      struct loong_pending_submission *pending =
         ctx->in_flight[ctx->in_flight_head];
      if (!loong_pending_retired(ctx, pending))
         break;
      loong_batch_pop_in_flight(ctx);
      loong_timeline_retire(pending->timeline_seq);
      if (loong_dbg.poison_arg_addr && pending->probe_arena && !reaped) {
         /* The *last* block of the submission: the draw most likely to still
          * have waves running when the fence signalled, and therefore the
          * block whose late read this check is looking for. */
         probe_arena = pending->probe_arena;
         probe_offset = pending->probe_offset;
         probe_size = pending->probe_size;
      }
      /* The ordinal this submission was published under is what the arena
       * reuse rule counts grace from, and what the pending-destroy grace
       * counts from as well. */
      loong_batch_submission_retired(ctx, pending->arg_seq);
      simple_mtx_lock(&loong_batch_screen(ctx)->context_lock);
      loong_batch_screen(ctx)->retired_seq =
         MAX2(loong_batch_screen(ctx)->retired_seq, pending->screen_seq);
      simple_mtx_unlock(&loong_batch_screen(ctx)->context_lock);
      loong_pending_free(ctx, pending);
      reaped = true;
   }
   /* A fence retired, so the resources it was protecting may be free now.
    * This is the right place for the drain: a parked resource is released
    * only after some submission has actually retired, and reaping happens on
    * every submit (loong_batch_submit_current calls it first), so the parked
    * list cannot grow while a workload keeps drawing.  Draining per BO rather
    * than per screen is what makes the list drainable at all - a continuous
    * workload never leaves the whole screen quiet (see
    * loong_screen_drain_pending_destroy). */
   if (reaped)
      loong_screen_drain_pending_destroy(loong_screen(ctx->base.screen));
   if (loong_dbg.poison_arg_addr && !loong_dbg.poison_arg_before_fence) {
      loong_poison_argument_restore(ctx);
      if (probe_arena)
         loong_poison_argument(probe_arena, probe_offset, probe_size);
   }
}


/* Longest the pipe can still be reading an imported buffer after the last
 * submission on this screen: a signalled CP fence leads the graphics pipe, so a
 * screen only counts as drained once nothing has been submitted for this long
 * on top of every in-flight fence having signalled. */
#define LOONG_DRAIN_QUIET_NS (200ull * 1000 * 1000)

/* True when nothing this screen submitted can still be executing.
 *
 * Only imported (dma-buf) resources are released on this predicate: an idle
 * client parks an imported window pixmap and never submits again, so the
 * submission-count grace can never run out for it, while the fault that grace
 * prevents is a long draw still reading a BO the driver owns.  The fences are
 * polled here, not reaped: reaping frees the pending records and their
 * resources, which re-enters loong_screen_drain_pending_destroy() and
 * deadlocks when the drain holds context_lock. */
bool
loong_batch_screen_drained(struct loong_screen *screen)
{
   if (!screen || !screen->submit_seq || !screen->last_submit_ns)
      return false;
   if (os_time_get_nano() - (int64_t)screen->last_submit_ns <=
       (int64_t)LOONG_DRAIN_QUIET_NS)
      return false;

   bool drained = true;
   simple_mtx_lock(&screen->context_lock);
   for (struct loong_context *ctx = screen->contexts; ctx && drained;
        ctx = ctx->next_context) {
      for (unsigned i = 0; i < ctx->in_flight_count && drained; ++i) {
         struct loong_pending_submission *pending =
            ctx->in_flight[(ctx->in_flight_head + i) % LOONG_MAX_IN_FLIGHT];
         if (!pending)
            continue;
         struct loong_result result = {0};
         if (!screen->ws->fence_query || !pending->fence ||
             screen->ws->fence_query(pending->fence, 0, &result) ||
             result.state != LOONG_RESULT_SUCCESS || !result.reclaim_safe)
            drained = false;
      }
   }
   simple_mtx_unlock(&screen->context_lock);
   return drained;
}

/* Attach the block the draw just wrote to the submission being built.
 *
 * Called when the block's IB is actually appended, not when the block is
 * reserved: a draw that fills the batch reserves its block *before* the cut,
 * and those bytes then belong to the next submission.  Registering at
 * reservation time would leave them protected by the older ordinal - one
 * submission short of the grace, which is exactly the margin the model exists
 * for.
 *
 * The check is against the last entry because blocks are appended to the arena
 * that is current, so a batch that stays in one arena (the normal case) pays one
 * pointer compare per draw. */
void
loong_arg_register_block(struct loong_context *ctx)
{
   struct loong_arg_pool *pool = &ctx->arg_pool;
   struct loong_arg_arena *arena = ctx->argument_arena;

   if (!arena)
      return;
   if (ctx->batch_arena_count &&
       ctx->batch_arenas[ctx->batch_arena_count - 1] == arena)
      return;
   if (ctx->batch_arena_count >= LOONG_ARG_MAX_BATCH_ARENAS) {
      /* Out of slots.  Cannot happen with an arena sized for a full-depth batch,
       * so treat it as a bug and fail safe: pin the arena instead of leaving it
       * recyclable while this submission's IB references it. */
      arena->pinned = true;
      ctx->stats.arena_overflow++;
      fprintf(stderr,
              "loong: submission needs more than %u argument arenas; arena %u "
              "is pinned and will never be recycled\n",
              LOONG_ARG_MAX_BATCH_ARENAS, arena->id);
      return;
   }
   if (ctx->batch_arena_count == 0)
      ctx->batch_argument_first_offset = arena->last_offset;
   ctx->batch_arenas[ctx->batch_arena_count++] = arena;
   (void)pool;
}
/* Reserve this draw's argument block.
 *
 * No wait, no owner check, no cursor arithmetic: the arena handed out here is
 * provably not referenced by any submission (it was either never submitted, or
 * recycled only after retired >= seq + grace), so the only failure modes are
 * resource exhaustion and the LOONG_ARG_ARENAS debugging ceiling: an empty
 * free list grows the pool, it does not block and it does not drop the
 * draw. */
bool
loong_batch_alloc_argument(struct loong_context *ctx)
{
   if (ctx->acceptance_unknown || loong_context_failed(ctx)) return false;
   struct loong_arg_pool *pool = &ctx->arg_pool;
   const uint64_t size = loong_arg_align(ctx->argument_extent);
   struct loong_arg_arena *arena = pool->current;

   /* The fit test uses the *largest* layout, the advance uses the common one:
    * a block is reserved at the no-geometry extent and grown to the geometry
    * extent by loong_batch_argument_used() when the draw turns out to have
    * one.  Both bounds have to hold - the write must fit in the arena (else
    * the writer runs off the end of the BO) and the common case must not pay
    * for the geometry size. */
   if (arena && arena->used + LOONG_ARGUMENT_REQUIRED_SIZE > arena->capacity)
      arena = NULL; /* full: this submission continues in another arena */
   if (!arena) {
      arena = loong_arg_take(ctx);
      if (!arena)
         return false;
      loong_arg_use_arena(ctx, arena);
      pool->current = arena;
   }

   ctx->current_argument_offset = arena->used;
   arena->used += size;
   arena->last_offset = ctx->current_argument_offset;
   arena->last_size = size;
   ctx->argument_base = arena->address + ctx->current_argument_offset;
   return true;
}

/* The draw's arguments are written: give back the part of the reservation it
 * did not need, so the next draw's block starts right behind the bytes this
 * one actually wrote.  Without the geometry stage that is the smaller extent,
 * which is why a block is not a fixed stride.
 *
 * Only the newest reservation may be shrunk (the bump cursor is the only
 * writer, so shrinking anything else would create a hole), and only
 * downwards. */
void
loong_batch_argument_used(struct loong_context *ctx, uint64_t bytes)
{
   struct loong_arg_arena *arena = ctx->argument_arena;
   const uint64_t reserved =
      ctx->current_argument_offset + loong_arg_align(ctx->argument_extent);
   const uint64_t used = ctx->current_argument_offset + loong_arg_align(bytes);

   if (!arena || bytes > LOONG_ARGUMENT_REQUIRED_SIZE)
      return;
   /* Only the newest reservation may be adjusted: the bump cursor is the only
    * writer, so adjusting an older block would either create a hole or overlap
    * the block behind it. */
   if (arena->used != reserved)
      return;
   /* The reservation is the no-geometry extent; a draw with a geometry stage
    * wrote further, and the fit test in loong_batch_alloc_argument() reserved
    * room for that. */
   if (used > arena->capacity)
      return;
   arena->used = used;
   arena->last_offset = ctx->current_argument_offset;
   arena->last_size = loong_arg_align(bytes);
}

/* The CPU mapping at the submission's base page.  Every cursor in the batch
 * (batch_dwords, batch_segment_start) is relative to that base, so this is the
 * pointer they are added to; NULL when no submission is open. */
uint32_t *
loong_batch_ib_base_map(struct loong_context *ctx)
{
   struct loong_ib_chunk *chunk = ctx->ib_pool.current;

   return chunk ? chunk->map + ctx->batch_ib_base : NULL;
}

/* Open a chunk for the submission about to be built, if none is open.  The
 * submission starts at the chunk's bump cursor, which is how a page that an
 * in-flight submission names is never rewritten: the cursor only ever moves
 * forward, and only at submit. */
static bool
loong_batch_ib_begin(struct loong_context *ctx)
{
   struct loong_ib_pool *pool = &ctx->ib_pool;
   struct loong_ib_chunk *chunk;

   if (!ctx->batch_dwords && !ctx->batch_segment_count && pool->current) {
      /* A new submission starts where the previous one's pages ended; the
       * cursors themselves stay 0-based, which is why batch_dwords == 0 and
       * segment_count == 0 is exactly "this submission has not begun yet".
       *
       * The chunk must have a free page for this submission's first buffer.  A
       * submit seals the chunk when it cannot hold another one, so normally it
       * does - but a batch that was discarded instead of submitted leaves a
       * chunk with no room and no submission to seal it, and then every append
       * would be refused and the flush it provokes would have nothing to
       * submit: the draws would be dropped forever.  Sealing here closes that
       * hole; the seal's ordinal is the newest published one, so it is never
       * weaker than the writes the chunk holds. */
      struct loong_ib_chunk *chunk = pool->current;

      /* Keep the whole chain in this chunk when it fits one submission. */
      unsigned pages = ctx->mipmap_levels;
      if (!pages || pages > ctx->batch_segment_limit)
         pages = 1;
      if (chunk->capacity - chunk->used < pages * LOONG_BATCH_SEGMENT_DWORDS) {
         loong_ib_chunk_seal(ctx, chunk, ctx->arg_pool.sequence);
         pool->current = NULL;
      } else {
         ctx->batch_ib_base = chunk->used;
         return true;
      }
   } else if (pool->current) {
      return true;
   }
   chunk = loong_ib_pool_take(ctx);
   if (!chunk)
      return false;
   pool->current = chunk;
   ctx->batch_ib_base = chunk->used;
   ctx->batch_dwords = 0;
   ctx->batch_segment_start = 0;
   return true;
}

/* The device address of the submission's base page. */
static uint64_t
loong_batch_ib_address(struct loong_context *ctx)
{
   struct loong_ib_chunk *chunk = ctx->ib_pool.current;

   return chunk ? chunk->address + (uint64_t)ctx->batch_ib_base * sizeof(uint32_t)
                : 0;
}

/* The per-draw progress marker (loong_debug.h, LOONG_DRAW_MARK).
 *
 * A fault reports an address and nothing else: "addr 0x0" is computed by
 * whatever record the command processor ran last, and no dump the driver owns
 * can say which one that was.  One writeback packet behind every state record
 * turns that into a number: the command processor stores the draw's ordinal,
 * and the word is still there after the fault because a protection fault
 * stalls the pipeline instead of rewinding it.
 *
 * The packet is LG2XX_SCMD32_OP_WB32 (0x10) - address low, address high, value
 * - the form the kernel itself puts *inside* an indirect buffer in
 * loonggpu_pipe_ring_test_ibs() (loonggpu_pipe.c), so it is a legal IB packet
 * on this hardware.  The value packs
 * (submissions & 0xff) << 24 | draw ordinal: 8 bits of submission identify the
 * batch the marker came from, 20 bits name the draw inside it. */
#define LOONG_MARK_OPCODE UINT32_C(0x10) /* LG2XX_SCMD32_OP_WB32 */
#define LOONG_MARK_DWORDS 4
#define LOONG_MARK_NONE UINT32_C(0xffffffff)
/* Draw ordinal that only the end-of-buffer packet writes: "the command
 * processor consumed this buffer's tail".  Without it a marker equal to the
 * last draw's ordinal cannot be told from "the processor stopped at the last
 * draw and never fetched the end command", and that difference decides whether
 * the fault is in the stream the driver wrote or in the work the stream
 * issued. */
#define LOONG_MARK_BATCH_END 0xfffff

static bool
loong_batch_marking(struct loong_context *ctx)
{
   return loong_dbg.draw_mark && ctx->marker_address != 0;
}

/* Dwords the marker costs in this context's stream right now (0 when off), so
 * the capacity checks and the append agree on the same number. */
static uint32_t
loong_batch_mark_dwords(struct loong_context *ctx)
{
   return loong_batch_marking(ctx) ? LOONG_MARK_DWORDS : 0;
}

/* Emit the marker for draw @draw at @at; returns the dwords it used. */
static uint32_t
loong_batch_emit_marker(struct loong_context *ctx, uint32_t *at, unsigned draw)
{
   if (!loong_batch_marking(ctx))
      return 0;
   const uint32_t value =
      ((uint32_t)(ctx->stats.submissions & 0xff) << 24) | (draw & 0xfffff);

   at[0] = LOONG_MARK_OPCODE;
   at[1] = (uint32_t)ctx->marker_address;
   at[2] = (uint32_t)(ctx->marker_address >> 32);
   at[3] = value;
   ctx->marker_last = value;
   return LOONG_MARK_DWORDS;
}

bool
loong_batch_has_pending(struct loong_context *ctx)
{
   return ctx->batch_dwords != 0;
}

/* Empty the batch's BO list.
 *
 * The residency signature (loong_draw.c) describes one session of appends:
 * it says which BOs a draw put in the list, not that nothing has emptied it
 * since.  Every reset therefore publishes itself through the epoch, so the
 * draw's block runs again instead of trusting a list that a flush, a discard
 * or a lost context has already dropped.
 */
static void
loong_batch_bo_list_clear(struct loong_context *ctx)
{
   simple_mtx_lock(&loong_batch_screen(ctx)->context_lock);
   ctx->batch_bo_count = 0;
   ctx->batch_bo_epoch++;
   simple_mtx_unlock(&loong_batch_screen(ctx)->context_lock);
}

/* Report why a submission was refused.
 *
 * Every reason below makes loong_batch_submit_current() return false, and its
 * callers can only report "the batch could not be submitted": a CPU map drains
 * the batch, so a refusal there surfaces as GL_OUT_OF_MEMORY from an operation
 * that has nothing to do with the real cause.  Name the reason, once per site.
 */
static bool
loong_batch_submit_refused(struct loong_context *ctx, const char *reason)
{
   static unsigned reported;

   if (reported++ < 8)
      fprintf(stderr,
              "loong: submission refused (%s): %u buffers, %u draws, site %d\n",
              reason, ctx->batch_bo_count, ctx->batch_draw_count,
              (int)ctx->flush_site);
   return false;
}

/* Caller owns context_lock while adding a published residency entry. */
static bool
loong_batch_add_bo_locked(struct loong_context *ctx, struct loong_bo *bo)
{
   ctx->stats.residency_candidates++;
   for (unsigned i = 0; i < ctx->batch_bo_count; ++i) {
      ctx->stats.residency_compares++;
      if (ctx->batch_bos[i] == bo) {
         ctx->stats.residency_hits++;
         return true;
      }
   }
   if (ctx->batch_bo_count >= LOONG_BATCH_MAX_BOS) {
      ctx->stats.residency_rejects++;
      return false;
   }
   ctx->batch_bos[ctx->batch_bo_count++] = bo;
   ctx->batch_bo_epoch++;
   ctx->stats.residency_unique++;
   if (ctx->batch_bo_count > ctx->stats.batch_bo_highwater)
      ctx->stats.batch_bo_highwater = ctx->batch_bo_count;
   return true;
}

bool
loong_batch_add_bo(struct loong_context *ctx, struct loong_bo *bo)
{
   if (!bo)
      return false;
   simple_mtx_lock(&loong_batch_screen(ctx)->context_lock);
   bool ok = loong_batch_add_bo_locked(ctx, bo);
   simple_mtx_unlock(&loong_batch_screen(ctx)->context_lock);
   return ok;
}

bool
loong_batch_add_resource(struct loong_context *ctx, struct pipe_resource *res)
{
   if (!res || !loong_resource(res)->bo)
      return false;
   /* Different resource views may share a BO but own distinct VA mappings.
    * Keep each resource alive, deduplicating BO residency independently. */
   bool retained = false;
   for (unsigned i = 0; i < ctx->batch_resource_count; ++i)
      retained |= ctx->batch_resources[i] == res;
   if (!retained && ctx->batch_resource_count >= LOONG_BATCH_MAX_BOS) {
      ctx->stats.residency_rejects++;
      return false;
   }
   simple_mtx_lock(&loong_batch_screen(ctx)->context_lock);
   bool ok = loong_batch_add_bo_locked(ctx, loong_resource(res)->bo);
   if (ok && !retained) {
      pipe_resource_reference(&ctx->batch_resources[ctx->batch_resource_count],
                              res);
      ctx->batch_resource_count++;
   }
   simple_mtx_unlock(&loong_batch_screen(ctx)->context_lock);
   return ok;
}

/* Mark a resource as potentially written by a shader in this batch (SSBO /
 * atomics) for the resource access tracker.  The BO itself is already
 * resident; this only records the write classification. */
bool
loong_batch_add_shader_write(struct loong_context *ctx,
                             struct pipe_resource *res)
{
   if (!ctx || !res)
      return false;
   for (unsigned i = 0; i < ctx->batch_shader_write_count; ++i) {
      if (ctx->batch_shader_writes[i] == res)
         return true;
   }
   if (ctx->batch_shader_write_count >= LOONG_BATCH_MAX_BOS)
      return false;
   pipe_resource_reference(
      &ctx->batch_shader_writes[ctx->batch_shader_write_count], res);
   ctx->batch_shader_write_count++;
   return true;
}

_Static_assert(LOONG_BATCH_SEGMENT_MAX <= LOONG_CS_MAX_IB,
               "the winsys must be able to chain every segment");

/* ---- command-processor memory: the bump arena ---------------------------
 *
 * The memory an indirect buffer lives in is read by the command processor
 * itself, and the end-of-pipe writeback the fence is derived from is ordered
 * after the processor has parsed every packet of that buffer.  So the
 * submission's own fence is a sufficient reuse authority here, where the
 * argument blocks - which a wave launched before the fence may still read -
 * need the kernel's retirement answer.
 *
 * The arena allocates forward and never rewrites a page an in-flight
 * submission names, so nothing has to be asked at submit time: the CPU runs
 * ahead until the in-flight bound stops it, and the pages are simply new.
 * The shape matches drm_suballoc: the kernel is told (va_start, ib_bytes) and
 * never tracks the range, so the driver binds the release to the submission's
 * fence instead of recycling memory it cannot ask about.
 */

/* Bytes of one chunk page: the segment page, widened when the winsys needs a
 * coarser alignment than 16 KiB. */
static uint64_t
loong_batch_ib_page(const struct loong_winsys_info *info)
{
   return MAX2(info->min_alignment, (uint64_t)16384);
}

static uint64_t
loong_batch_ib_chunk_bytes(const struct loong_winsys_info *info)
{
   const uint64_t page = loong_batch_ib_page(info);
   /* One page per buffer a submission may chain, plus one page that is mapped
    * and never allocated: the command processor fetches past the end of a
    * declared buffer, and the last page of a chunk must not be the last page
    * of the mapping (the same fetch-ahead guard the stand-alone IB carries,
    * see loong_shader_upload.c). */
   const uint64_t bytes = (uint64_t)(LOONG_IB_CHUNK_PAGES + 1) * page;
   return align64(bytes, page);
}

/* Is @map still one of the pool's chunks?  Recorded pointers (the fault dump's)
 * are identifiers, not references: a trim can destroy a chunk in between. */
static struct loong_ib_chunk *
loong_ib_pool_find_map(struct loong_context *ctx, const uint32_t *map)
{
   struct loong_ib_pool *pool = &ctx->ib_pool;

   if (!map)
      return NULL;
   for (unsigned i = 0; i < pool->count; ++i) {
      if (pool->chunks[i]->map == map)
         return pool->chunks[i];
   }
   return NULL;
}

static void
loong_ib_pool_report(struct loong_context *ctx, const char *why)
{
   struct loong_ib_pool *pool = &ctx->ib_pool;

   if (!pool->count)
      return;
   fprintf(stderr,
           "loong: IB chunks (%s): %u chunks (%u KiB each, %u free), "
           "%llu KiB resident (high %llu KiB), %llu reused, %llu grown, "
           "%llu sealed, %llu trimmed, %llu pages bump-allocated, "
           "%llu extents, grace %u, retired %llu/%llu\n",
           why ? why : "stats", pool->count,
           (unsigned)((pool->chunk_dwords + LOONG_BATCH_SEGMENT_DWORDS) / 256),
           pool->free_count,
           (unsigned long long)(pool->bytes_resident / 1024),
           (unsigned long long)(pool->bytes_high / 1024),
           (unsigned long long)pool->reused, (unsigned long long)pool->grown,
           (unsigned long long)pool->sealed, (unsigned long long)pool->trimmed,
           (unsigned long long)pool->pages, (unsigned long long)pool->extents,
           pool->grace, (unsigned long long)ctx->arg_pool.retired,
           (unsigned long long)ctx->arg_pool.sequence);
}

static void
loong_ib_chunk_destroy(struct loong_context *ctx, struct loong_ib_chunk *chunk)
{
   struct loong_winsys *ws = loong_batch_ws(ctx);
   struct loong_ib_pool *pool = &ctx->ib_pool;
   const uint64_t bytes = (uint64_t)chunk->capacity * sizeof(uint32_t) +
                          loong_batch_ib_page(ws->get_info(ws));

   for (unsigned i = 0; i < pool->count; ++i) {
      if (pool->chunks[i] != chunk)
         continue;
      pool->count--;
      pool->chunks[i] = pool->chunks[pool->count];
      pool->chunks[pool->count] = NULL;
      break;
   }
   if (pool->current == chunk)
      pool->current = NULL;
   if (chunk->map)
      ws->bo_unmap(chunk->bo);
   if (chunk->va) {
      ws->bo_va_unmap(chunk->bo, 0, bytes, chunk->va);
      ws->va_free(chunk->va);
   }
   ws->bo_destroy(chunk->bo);
   pool->bytes_resident -= bytes;
   free(chunk);
}

/* One more chunk.  Nothing is cleared: every byte the command processor reads is
 * written by the submission that names it, and the tail writer fills the end
 * command and its pad. */
static struct loong_ib_chunk *
loong_ib_chunk_create(struct loong_context *ctx, bool answering_empty)
{
   struct loong_winsys *ws = loong_batch_ws(ctx);
   const struct loong_winsys_info *info = ws->get_info(ws);
   struct loong_ib_pool *pool = &ctx->ib_pool;
   const uint64_t bytes = loong_batch_ib_chunk_bytes(info);
   struct loong_ib_chunk *chunk;
   struct loong_bo *bo = NULL;
   struct loong_va *va = NULL;
   uint64_t address = 0;
   void *map = NULL;
   int ret;

   if (pool->limit && pool->count >= pool->limit)
      return NULL;
   if (pool->count == pool->capacity) {
      const unsigned next = pool->capacity ? pool->capacity * 2 : 8;
      struct loong_ib_chunk **grown =
         realloc(pool->chunks, next * sizeof(*grown));

      if (!grown)
         return NULL;
      pool->chunks = grown;
      pool->capacity = next;
   }
   chunk = calloc(1, sizeof(*chunk));
   if (!chunk)
      return NULL;
   ret = ws->bo_create(ws, bytes, info->min_alignment, LOONG_BO_DOMAIN_GTT,
                       LOONG_BO_CPU_ACCESS, &bo);
   if (ret)
      goto fail;
   loong_bo_alloc_trace("ib-chunk", bytes, bo);
   ret = ws->va_alloc(ws, bytes, info->min_alignment, &va, &address);
   if (ret)
      goto fail_bo;
   ret = ws->bo_va_map(bo, 0, bytes, va, LOONG_VA_READ | LOONG_VA_EXECUTE);
   if (ret)
      goto fail_va;
   ret = ws->bo_map(bo, &map);
   if (ret || !map) {
      ret = ret ? ret : -EIO;
      goto fail_map;
   }
   chunk->bo = bo;
   chunk->va = va;
   chunk->address = address;
   chunk->map = map;
   /* One page stays unmapped-to-the-arena: see loong_batch_ib_chunk_bytes. */
   chunk->capacity = (uint32_t)(bytes / sizeof(uint32_t)) -
                     LOONG_BATCH_SEGMENT_DWORDS;
   chunk->used = 0;
   chunk->seal_seq = 0;
   chunk->id = pool->count;
   chunk->on_free_list = false;
   pool->chunks[pool->count++] = chunk;
   pool->created++;
   if (answering_empty)
      pool->grown++;
   pool->bytes_resident += bytes;
   pool->bytes_high = MAX2(pool->bytes_high, pool->bytes_resident);
   pool->high_water = MAX2(pool->high_water, pool->count);
   if (pool->stat) {
      fprintf(stderr, "loong: IB chunk %u created (%llu KiB, %u chunks, "
                      "retired %llu of %llu)\n",
              chunk->id, (unsigned long long)(bytes / 1024), pool->count,
              (unsigned long long)ctx->arg_pool.retired,
              (unsigned long long)ctx->arg_pool.sequence);
   }
   return chunk;

fail_map:
   ws->bo_va_unmap(bo, 0, bytes, va);
fail_va:
   ws->va_free(va);
fail_bo:
   ws->bo_destroy(bo);
fail:
   free(chunk);
   return NULL;
}

/* Take a chunk that may be filled from its first page.  Growth answers the empty
 * case, never a wait. */
static struct loong_ib_chunk *
loong_ib_pool_take(struct loong_context *ctx)
{
   struct loong_ib_pool *pool = &ctx->ib_pool;

   for (unsigned i = 0; i < pool->count; ++i) {
      struct loong_ib_chunk *chunk = pool->chunks[i];

      if (!chunk->on_free_list)
         continue;
      chunk->on_free_list = false;
      chunk->used = 0;
      chunk->seal_seq = 0;
      pool->free_count--;
      pool->reused++;
      return chunk;
   }
   return loong_ib_chunk_create(ctx, true);
}

/* Seal @chunk with the ordinal of the submission that filled it last, so the
 * pool may recycle it once that submission retired. */
static void
loong_ib_chunk_seal(struct loong_context *ctx, struct loong_ib_chunk *chunk,
                    uint64_t seq)
{
   struct loong_ib_pool *pool = &ctx->ib_pool;

   chunk->seal_seq = seq ? seq : 1;
   chunk->used = chunk->capacity;
   pool->sealed++;
   if (pool->current == chunk)
      pool->current = NULL;
}

/* Recycle every sealed chunk the pool's clock has reached, then give memory back
 * if the free list is longer than the target.  Called from every retirement site
 * through loong_batch_submission_retired(); never waits. */
static void
loong_ib_pool_reap(struct loong_context *ctx)
{
   struct loong_ib_pool *pool = &ctx->ib_pool;
   const uint64_t retired = ctx->arg_pool.retired;

   if (!pool->count)
      return;

   /* A sealed chunk the clock has reached is fillable again from its first page.
    * The chunk being filled is open (seal_seq == 0), so it can never be recycled
    * here - which is the whole reason the seal is taken at submit time. */
   for (unsigned i = 0; i < pool->count; ++i) {
      struct loong_ib_chunk *chunk = pool->chunks[i];

      if (!chunk->seal_seq || chunk->on_free_list)
         continue;
      if (chunk->seal_seq + pool->grace > retired)
         continue;
      chunk->seal_seq = 0;
      chunk->used = 0;
      chunk->on_free_list = true;
      pool->free_count++;
   }

   /* Give memory back when a burst left more chunks than the target, on the
    * same schedule as the arena pool's trim: a trim on every reap fights the
    * workload's own equilibrium.  The last_trim == 0 arm is the first trim of
    * the run. */
   if (pool->free_count <= LOONG_IB_FREE_TARGET)
      return;
   if (retired - pool->last_trim < LOONG_IB_TRIM_INTERVAL)
      return;
   pool->last_trim = retired;
   for (unsigned i = 0; i < pool->count && pool->free_count > LOONG_IB_FREE_TARGET;) {
      struct loong_ib_chunk *chunk = pool->chunks[i];

      if (!chunk->on_free_list) {
         ++i;
         continue;
      }
      pool->free_count--;
      pool->trimmed++;
      loong_ib_chunk_destroy(ctx, chunk);
   }
}

bool
loong_batch_init(struct loong_context *ctx)
{
   /* The first chunk is created on demand: a context that never draws must not
    * pay a 1 MiB BO, a VA and a mapping for command memory. */
   {
      struct loong_winsys *ws = loong_batch_ws(ctx);
      const struct loong_winsys_info *info = ws->get_info(ws);
      const char *limit = getenv("LOONG_IB_CHUNKS");

      ctx->ib_pool.chunk_dwords =
         (uint32_t)(loong_batch_ib_chunk_bytes(info) / sizeof(uint32_t)) -
         LOONG_BATCH_SEGMENT_DWORDS;
      ctx->ib_pool.current = NULL;
      ctx->ib_pool.limit = limit && *limit ? (unsigned)strtoul(limit, NULL, 0) : 0;
      ctx->ib_pool.stat = getenv("LOONG_STAT_IB") != NULL;
      /* Diagnostic only: zero is correct because the command processor has read
       * everything before the fence signals. */
      {
         const char *grace = getenv("LOONG_IB_GRACE");

         ctx->ib_pool.grace =
            grace && *grace ? (unsigned)strtoul(grace, NULL, 0) : 0;
      }
   }
   ctx->batch_ib_base = 0;
   ctx->batch_dwords = 0;
   /* Chain at most what the ring can carry: every chained buffer costs one
    * five-dword ring packet, and a submission that does not fit makes the
    * kernel's ring allocation fail - the submit then returns an error and the
    * draws are dropped.  A winsys that cannot answer keeps the array bound. */
   {
      struct loong_winsys *ws = loong_batch_ws(ctx);
      const struct loong_winsys_info *info = ws->get_info(ws);
      /* Without an answer from the kernel stay at 32 buffers: over-chaining
       * is not a performance problem, it silently drops the submission (see
       * above). */
      const unsigned limit = info && info->max_ibs ? info->max_ibs : 32;
      ctx->batch_segment_limit = MIN2(limit, (unsigned)LOONG_BATCH_SEGMENT_MAX);
   }
   ctx->batch_segment_count = 0;
   ctx->batch_segment_start = 0;
   ctx->batch_segment_preamble = false;
   ctx->batch_draw_count = 0;
   loong_batch_bo_list_clear(ctx);
   ctx->batch_border_preamble = false;
   ctx->batch_texture_binding_matches = true;
   return true;
}

static void
loong_ib_pool_fini(struct loong_context *ctx)
{
   struct loong_ib_pool *pool = &ctx->ib_pool;

   if (pool->stat)
      loong_ib_pool_report(ctx, "fini");
   while (pool->count)
      loong_ib_chunk_destroy(ctx, pool->chunks[pool->count - 1]);
   free(pool->chunks);
   pool->chunks = NULL;
   pool->capacity = 0;
   pool->free_count = 0;
   pool->current = NULL;
}

/* The reclaim numbers, on request (LOONG_SYNC_STATS=1).
 *
 * The protocol's acceptance criterion is a ratio, not a boolean: the blocking
 * wait should be what remains after the fact said no, not the default path.
 * Without this line the difference is invisible - both paths complete. */
static void
loong_batch_sync_report(struct loong_context *ctx)
{
   static int enabled = -1;

   if (enabled < 0)
      enabled = getenv("LOONG_SYNC_STATS") ? 1 : 0;
   if (!enabled)
      return;
   fprintf(stderr,
           "loong: reclaim: %llu retirement polls, %llu retired; "
           "in-flight high %llu\n",
           (unsigned long long)ctx->stats.reclaim_polls,
           (unsigned long long)ctx->stats.reclaim_retired,
           (unsigned long long)ctx->stats.in_flight_high);
   loong_ib_pool_report(ctx, "sync");
}

void
loong_batch_fini(struct loong_context *ctx)
{
   struct loong_winsys *ws = loong_batch_ws(ctx);

   loong_batch_sync_report(ctx);
   /* Keep IB storage and captured resources when loss leaves accepted work
    * without a reclaim disposition. A CPU-only error before any submission
    * does not require retaining unrelated private pools. Common and KMD keep
    * failed DMA owners independently; file/process exit is not a drain proof. */
   if (ctx->lost && !loong_batch_can_reclaim(ctx)) {
      ctx->batch_dwords = 0;
      ctx->batch_draw_count = 0;
      loong_batch_bo_list_clear(ctx);
      ctx->batch_resource_count = 0;
      return;
   }
   /* Wait for every in-flight submission, then release the IB ring. */
   while (ctx->in_flight_count) {
      struct loong_pending_submission *pending =
         ctx->in_flight[ctx->in_flight_head];
      if (!loong_pending_wait(ctx, pending))
         return; /* Lost without reset: keep the submission and everything it references. */
      loong_batch_pop_in_flight(ctx);
      loong_batch_submission_retired(ctx, pending->arg_seq);
      loong_pending_free(ctx, pending);
   }
   /* Every submission retired above, so no chunk can still be read by the command
    * processor and the pool may release all of them. */
   loong_ib_pool_fini(ctx);
   /* The batch is gone; release the signature's view references too. */
   loong_batch_clear_texture_binding(ctx);
   ctx->batch_ib_base = 0;
   ctx->batch_dwords = 0;
   ctx->batch_segment_count = 0;
   ctx->batch_segment_start = 0;
   ctx->batch_segment_preamble = false;
   ctx->batch_draw_count = 0;
   loong_batch_bo_list_clear(ctx);
   for (unsigned i = 0; i < ctx->batch_resource_count; ++i)
      pipe_resource_reference(&ctx->batch_resources[i], NULL);
   ctx->batch_resource_count = 0;
   if (ctx->batch_bo_list) {
      ws->bo_list_destroy(ctx->batch_bo_list);
      ctx->batch_bo_list = NULL;
   }
}

void
loong_batch_discard(struct loong_context *ctx)
{
   ctx->batch_bpipe = false;
   loong_cmd_state_unsync(&ctx->draw_state);
   ctx->batch_dwords = 0;
   ctx->batch_segment_count = 0;
   ctx->batch_segment_start = 0;
   ctx->batch_segment_preamble = false;
   ctx->batch_draw_count = 0;
   loong_batch_bo_list_clear(ctx);
   ctx->batch_border_preamble = false;
   ctx->batch_texture_binding_matches = true;
   for (unsigned i = 0; i < ctx->batch_resource_count; ++i)
      pipe_resource_reference(&ctx->batch_resources[i], NULL);
   ctx->batch_resource_count = 0;
   for (unsigned i = 0; i < ctx->batch_render_target_count; ++i)
      pipe_resource_reference(&ctx->batch_render_targets[i], NULL);
   ctx->batch_render_target_count = 0;
   for (unsigned i = 0; i < ctx->batch_shader_write_count; ++i)
      pipe_resource_reference(&ctx->batch_shader_writes[i], NULL);
   ctx->batch_shader_write_count = 0;
   loong_batch_clear_texture_binding(ctx);
   /* The discarded draws never reached the GPU, so their blocks are dead
    * bytes: hand the arenas back with their cursors reset instead of leaking
    * them (they are not "unused regions" any more - an arena that is never
    * returned is memory the pool has to grow by). */
   loong_arg_release_batch(ctx);
}

bool
loong_batch_flush_render_dependency(struct loong_context *ctx,
                                    struct pipe_resource *resource,
                                    enum loong_flush_site site)
{
   if (!resource || !ctx->batch_dwords || !ctx->batch_render_target_count)
      return true;
   struct loong_bo *bo = loong_resource(resource)->bo;
   if (!bo)
      return true;
   for (unsigned i = 0; i < ctx->batch_render_target_count; ++i) {
      if (loong_resource(ctx->batch_render_targets[i])->bo != bo)
         continue;
      /* An IB head reloads descriptors but does not complete rendering.
       * Split the producer and consumer into separate submissions so the
       * kernel's BO access dependency orders them. Independent resources
       * remain batched, and the CPU need not wait for the producer.
       */
      ctx->stats.batch_hazard_flush++;
      return loong_batch_flush_site(ctx, site);
   }
   return true;
}

/* Whether the accumulated batch or any in-flight submission still
 * references this BO - i.e. whether a draw the GPU has not finished yet
 * (or the CPU has not even submitted yet) can read its contents. */
bool
loong_batch_bo_referenced(struct loong_context *ctx, struct loong_bo *bo)
{
   if (!bo)
      return false;
   for (unsigned i = 0; i < ctx->batch_bo_count; ++i) {
      if (ctx->batch_bos[i] == bo)
         return true;
   }
   for (unsigned i = 0; i < ctx->in_flight_count; ++i) {
      const struct loong_pending_submission *pending =
         ctx->in_flight[(ctx->in_flight_head + i) % LOONG_MAX_IN_FLIGHT];
      for (unsigned j = 0; j < pending->bo_count; ++j) {
         if (pending->bos[j] == bo)
            return true;
      }
   }
   return false;
}

bool
loong_batch_flush_read_dependency(struct loong_context *ctx,
                                  struct pipe_resource *resource,
                                  enum loong_flush_site site)
{
   if (!resource)
      return true;
   if (!loong_batch_bo_referenced(ctx, loong_resource(resource)->bo))
      return true;
   /* Draws already accumulated (or still executing) fetch this storage.
    * The caller is about to overwrite it, so the readers must drain
    * first: submit the pending batch and wait for every submission that
    * may still be reading the BO.  Without this the deferred draw reads
    * whatever the application wrote afterwards. */
   if (loong_batch_has_pending(ctx) && !loong_batch_flush_site(ctx, site))
      return false;
   return loong_batch_wait_all(ctx);
}

void
loong_batch_drop_in_flight(struct loong_context *ctx)
{
   if (!loong_batch_can_reclaim(ctx)) return;
   while (ctx->in_flight_count) {
      struct loong_pending_submission *p =
         ctx->in_flight[ctx->in_flight_head];
      loong_batch_pop_in_flight(ctx);
      loong_pending_free(ctx, p);
   }
   loong_arg_pool_reap(ctx);
}

bool
loong_batch_can_reclaim(struct loong_context *ctx)
{
   struct loong_winsys *ws = loong_batch_ws(ctx);
   if (ctx->acceptance_unknown) return false;
   if (!ctx->last_fence && !ctx->in_flight_count) return true;
   if (!ws->fence_query) return false;
   struct loong_result result;
   if (ctx->last_fence &&
       (ws->fence_query(ctx->last_fence, 0, &result) || !result.reclaim_safe))
      return false;
   for (unsigned i = 0; i < ctx->in_flight_count; ++i) {
      struct loong_pending_submission *pending =
         ctx->in_flight[(ctx->in_flight_head + i) % LOONG_MAX_IN_FLIGHT];
      if (ws->fence_query(pending->fence, 0, &result) || !result.reclaim_safe)
         return false;
   }
   return true;
}

/* How far the cursor moves for a record of @ib_dwords: the full envelope
 * advances by LOONG_BATCH_STATE_DWORDS (its own end command is what the next
 * record's header overwrites), a window record by its whole length. */
static uint64_t
loong_batch_record_need(size_t ib_dwords)
{
   return ib_dwords == LOONG_FULL_STATE_IB_DWORDS ? LOONG_BATCH_STATE_DWORDS
                                                  : ib_dwords;
}

/* Dwords a submitted buffer covers behind its last record: the end command the
 * cursor overwrote plus the pad the submitted length has to include
 * (LOONG_BATCH_TAIL_DWORDS - a length that stops at the cursor wedges the GFX
 * ring), plus LOONG_IB_PAD.
 *
 * The command processor stops at the end command, so the added dwords are
 * fetched but never executed: this knob changes how many bytes a submission
 * hands the ring and nothing else.  It exists to separate the length of a
 * submission from the number of submissions and the draws in it, which a
 * change to the record shape cannot do on its own. */
static uint32_t
loong_batch_tail_dwords(void)
{
   /* Leave one full record's worth of room in a 16 KiB segment, so a pad can
    * never turn a legal record into a capacity cut (that would add
    * submissions, the variable the pad is meant to hold still). */
   const uint32_t max_pad = LOONG_BATCH_SEGMENT_DWORDS -
                            LOONG_BATCH_STATE_DWORDS - LOONG_BATCH_TAIL_DWORDS;
   const uint32_t pad = loong_dbg.ib_pad;
   return LOONG_BATCH_TAIL_DWORDS + MIN2(pad, max_pad);
}

/* Everything a segment has to keep free behind its last record: the tail above
 * plus the writeback packets - one per draw (reserved by the append that emits
 * it) and the end-of-buffer marker finish_segments() writes. */
static uint32_t
loong_batch_reserve(struct loong_context *ctx)
{
   return loong_batch_tail_dwords() + 2 * loong_batch_mark_dwords(ctx);
}

/* Append one state record.  Two shapes reach here (loong_cmd.h):
 *   full    0xf04 10 0x20000001 <512> 0x03 0xf05 = 528 dwords.  First record
 *           of a batch: the command processor has no state block yet, so the
 *           record has to establish all 512 dwords, and the 0xf05 end word
 *           has to be there because the preamble's slot arithmetic and the
 *           synchronous path both use this envelope.
 *   record  0xf04 <window>... 0x03 = 2..516 dwords.  Every following record
 *           of the batch: only the dwords that changed are written.
 * The cursor advances by the record length minus its last dword (the
 * terminator of the previous record is what the next record's header
 * overwrites), and loong_batch_write_tail() restores the final record's end
 * command plus the 11 pad dwords the submitted length must cover: a length
 * without that 12-dword tail wedges the GFX ring.
 * The border-table preamble, when the context's first draw is this block, is
 * already inside ib[0..5] (the draw path prepends it); it contributes 6
 * dwords to the cursor advance and sits before the first envelope. */
bool
loong_batch_append(struct loong_context *ctx, const uint32_t *ib,
                   size_t ib_dwords, bool ib_has_border_preamble)
{
   if (ctx->lost || ctx->acceptance_unknown || loong_context_failed(ctx) || !ib || !ib_dwords ||
       ib_dwords > UINT32_MAX / sizeof(uint32_t)) return false;
   /* The dword budget is per indirect buffer, not per submission: a record
    * that does not fit opens another buffer (loong_batch_segment_begin), so
    * the depth of a state-heavy batch is bounded by LOONG_BATCH_SEGMENT_MAX
    * buffers rather than by one buffer's page. */
   /*
    * Optional audit of the record as emitted: this is the only view that has
    * the addresses the argument-base patch writes (the CPU mirror keeps the
    * pre-patch value) and the only one that covers a delta, which names just
    * the dwords it changed.  It runs per record, not per context: a fault
    * often arrives from a later submission than the first one a context makes,
    * so a once-per-context audit is structurally blind to it.  The check
    * rebuilds each record from the bytes actually queued and rejects addresses
    * below the GPU VA base, which is what "the client computed an address no
    * VM maps" looks like at emission time.  Off unless LOONG_AUDIT_ADDR is
    * set.
    */
   if (loong_dbg.audit_sample) {
      static unsigned reported;
      unsigned bad = loong_cmd_audit_record(ib, ib_dwords,
                                            ctx->draw_state.words, loong_batch_ws(ctx)->address_space);

      if (bad && reported++ < 64)
         fprintf(stderr,
                 "loong: emitted record carries %u invalid GPU addresses "
                 "(%u dwords, %u draws, site %d)\n",
                 bad, (unsigned)ib_dwords, ctx->batch_draw_count,
                 (int)ctx->flush_site);
   }

   /*
    * LOONG_IB_DUMP=<path>: append this record to a dump file.
    *
    * The kernel's fault report can say which indirect buffer faulted, but by
    * then the slot has been rewritten.  Writing the bytes on the way in leaves
    * a copy that can be decoded offline next to the fault record - the
    * difference between "the client built a bad address" and "the GPU ran
    * something the client never built".
    */
   if (loong_dbg.ib_dump) {
      static unsigned long seq;
      FILE *f = fopen(loong_dbg.ib_dump, "a");

      if (f) {
         /* The timestamp is what lets a fault be matched to the submission
          * that was executing when it happened: the dumps are otherwise in
          * program order only, and with a full block per submission the record
          * nearest a given moment cannot be identified after the fact. */
         struct timespec now;

         clock_gettime(CLOCK_MONOTONIC, &now);
         fprintf(f,
                 "# submit %lu ib 0x%llx draws %u record %zu dwords t=%lld.%06ld\n",
                 seq++,
                 (unsigned long long)loong_batch_ib_address(ctx),
                 ctx->batch_draw_count, ib_dwords,
                 (long long)now.tv_sec, now.tv_nsec / 1000);
         for (size_t w = 0; w < ib_dwords; ++w)
            fprintf(f, "%08x%s", ib[w], ((w + 1) % 8) ? " " : "\n");
         fprintf(f, "\n");
         fclose(f);
      }
   }

   const size_t max_record_dwords =
      LOONG_BATCH_STATE_DWORDS +
      (ib_has_border_preamble ? LOONG_BORDER_TABLE_PREAMBLE_DWORDS : 0);
   if (!ib || ib_dwords == 0 ||
       (ib_dwords != LOONG_FULL_STATE_IB_DWORDS && ib_dwords > max_record_dwords)) {
      ctx->stats.batch_cut[LOONG_CUT_VARIABLE_IB]++;
      return false;
   }
   /* Draw cap, independent of the record size.  The cap is no longer a
    * correctness bound: an argument arena holds a full-depth batch of
    * worst-case blocks and a deeper batch continues in a second arena
    * (loong_batch_alloc_argument).  It is a cost bound - the point where the
    * CPU cost of appending state stops amortizing against the per-submission
    * kernel round trips.  A delta record costs ~2% of a full block, so this cap
    * - not the dword budget - is what bounds a state-light batch. */
   if (ctx->batch_draw_count >= loong_batch_draws_cap(LOONG_BATCH_DRAW_CAPACITY)) {
      ctx->stats.batch_cut[LOONG_CUT_DEPTH]++;
      return false;
   }

   /* Nothing is allocated per submission here: the pages come from a chunk that
    * is bump-filled, and the chunk only has to exist. */
   if (!loong_batch_ib_begin(ctx)) {
      ctx->stats.batch_cut[LOONG_CUT_CAPACITY]++;
      return false;
   }
   uint32_t *map = loong_batch_ib_base_map(ctx);

   /* The hardware does not rehydrate changed texture bindings between
    * consecutive state records of one batch, so a draw that samples a
    * different texture set than the batch's accumulated draws needs the
    * descriptor roots re-read.  The border-table preamble is the only
    * mechanism for that, and the stream contract allows it ONLY as the first
    * block of an indirect buffer: the preamble is emitted once per command
    * context, and it cannot follow other state blocks.
    *
    * A preamble inserted in the MIDDLE of a batch makes the hardware re-parse
    * the stream as if a new indirect buffer started there, and it then walks
    * off into an unmapped address.  The caller therefore has exactly two
    * answers to a mid-batch binding change: re-read by a preamble at the start
    * of a buffer, or flush.  Both stay with the caller: it opens another
    * indirect buffer in the same submission (loong_batch_segment_begin) and
    * re-appends this draw as that buffer's first block, which may carry the
    * preamble; only when the submission is out of buffers does it end the
    * batch instead. */
   const uint32_t segment_used = ctx->batch_dwords - ctx->batch_segment_start;
   if (segment_used && ib_dwords && !ctx->batch_texture_binding_matches) {
      if (!LOONG_DBG(LOONG_DBG_NO_TEXSIG_FLUSH)) {
         /* The caller opens a new buffer for this draw
          * (loong_batch_segment_begin), which makes the preamble legal and
          * re-reads the descriptor roots without ending the submission.  A
          * caller that did not means the submission ran out of buffers: that
          * is a real cut, counted by segment_begin. */
         ctx->stats.batch_cut[LOONG_CUT_TEXTURE_SIG]++;
         return false;
      }
   }

   /* XFB draws own per-draw descriptors (the target table, the record count
    * and the record base) that the hardware does not rehydrate for a second
    * XFB state record of the same submission: the second XFB-active draw of
    * one batch loses every record store - its shader keeps the first draw's
    * base/count and the store guard masks the whole wave.  Same hardware
    * cause as the texture-binding rule above, so end the batch: the caller
    * flushes and re-appends this draw as the first block of its own
    * submission. */
   if (segment_used && ctx->so_target_count) {
      ctx->stats.batch_cut[LOONG_CUT_XFB_ACTIVE]++;
      return false; /* caller flushes and re-appends */
   }

   /* How far the cursor moves.  The 528-dword envelope's record is 517 dwords
    * long and its last dword is the end command (0xf05), which is not part of
    * the record: the batch writes one end command for its last record, so the
    * cursor lands on that dword and the next record's header overwrites it -
    * hence 516.  A window record ends on its own 0x03 terminator, which every
    * record keeps (that is what makes the writes the draw's state), so the
    * cursor lands one past it and the record advances by its full length. */
   const size_t used_dwords = ib_dwords == LOONG_FULL_STATE_IB_DWORDS
                                 ? LOONG_FULL_STATE_USED_DWORDS
                                 : ib_dwords;
   uint64_t need = loong_batch_record_need(ib_dwords);
   if (ib_has_border_preamble) {
      /* The preamble leads an indirect buffer: it must be the first block of
       * the buffer.  Here that is any segment, not only the submission's
       * first: the block's bytes already carry it at ib[0..5], so a non-empty
       * segment would mis-advance the cursor - refuse. */
      if (segment_used) {
         ctx->stats.batch_cut[LOONG_CUT_PREAMBLE]++;
         return false;
      }
      ctx->batch_border_preamble = true;
      ctx->batch_segment_preamble = true;
      need += LOONG_BORDER_TABLE_PREAMBLE_DWORDS;
   }
   /* The submitted length will cover the segment's last record's end command
    * and LOONG_BATCH_TAIL_DWORDS pad dwords, so the budget has to hold them
    * too - otherwise the tail lands past the segment's page and the command
    * processor fetches whatever the next buffer holds. */
   if (segment_used + need + loong_batch_reserve(ctx) >
       LOONG_BATCH_SEGMENT_DWORDS) {
      ctx->stats.batch_cut[LOONG_CUT_CAPACITY]++;
      return false;
   }

   /* The preamble is part of the buffer handed in (ib[0..5]) but not of the
    * record, so it is copied on top of the record's own dwords.  Missing it
    * would drop the record's terminator, because the preamble shifts the
    * record six dwords past the copy window. */
   const size_t copy_dwords =
      used_dwords +
      (ib_has_border_preamble ? LOONG_BORDER_TABLE_PREAMBLE_DWORDS : 0);
   memcpy(map + ctx->batch_dwords, ib, copy_dwords * sizeof(uint32_t));
   ctx->batch_dwords += need;
   /* Behind this record and in front of the next one: the marker packet lands
    * where the next record's header goes, exactly like the end command it
    * displaces, so the batch's last record still gets its 0xf05 from
    * loong_batch_finish_segments(). */
   ctx->batch_dwords += loong_batch_emit_marker(ctx, map + ctx->batch_dwords,
                                                ctx->batch_draw_count);
   ctx->batch_draw_count++;
   ctx->stats.ib_append_dwords += ib_dwords;
   /* Now - and only now - does this draw's argument block belong to the
    * submission being built (see loong_arg_register_block). */
   loong_arg_register_block(ctx);
   return true;
}

/* Keep each complete BPIPE packet in its own aligned IB. */
bool
loong_batch_bpipe(struct loong_context *ctx, struct pipe_resource *dst,
                  struct pipe_resource *src, const uint32_t *packet,
                  unsigned dwords)
{
   if (ctx->lost || ctx->acceptance_unknown || loong_context_failed(ctx) ||
       dwords + loong_batch_reserve(ctx) > LOONG_BATCH_SEGMENT_DWORDS)
      return false;

   if (ctx->batch_dwords &&
       (!ctx->batch_bpipe || ctx->batch_bo_count + 4 > LOONG_BATCH_MAX_BOS ||
        ctx->batch_resource_count + 2 > LOONG_BATCH_MAX_BOS ||
        !loong_batch_segment_begin(ctx)) && !loong_batch_flush(ctx))
      return false;

   if (!loong_batch_ib_begin(ctx) || !loong_batch_add_resource(ctx, dst) ||
       (src && !loong_batch_add_resource(ctx, src)) ||
       !loong_batch_add_shader_write(ctx, dst))
      return false;

   memcpy(loong_batch_ib_base_map(ctx) + ctx->batch_dwords, packet,
          dwords * sizeof(*packet));
   ctx->batch_dwords += dwords;
   ctx->batch_draw_count++;
   ctx->batch_bpipe = true;
   return true;
}

/* Whether a record of @ib_dwords still fits in the buffer being filled.  The
 * caller asks before it builds the record, so a full buffer opens another one
 * (loong_batch_segment_begin) instead of ending the submission. */
bool
loong_batch_segment_fits(struct loong_context *ctx, size_t ib_dwords,
                         bool has_preamble)
{
   if (!ctx->batch_dwords)
      return true;
   const uint32_t used = ctx->batch_dwords - ctx->batch_segment_start;
   if (has_preamble)
      return used == 0; /* a preamble can only lead an empty buffer */
   return used + loong_batch_record_need(ib_dwords) +
             loong_batch_reserve(ctx) <= LOONG_BATCH_SEGMENT_DWORDS;
}

/* Open a new indirect buffer inside the pending submission and return true,
 * or return false when the submission cannot chain another one (the caller
 * then ends the submission as before).
 *
 * This is the in-stream answer to "a state record cannot carry a changed
 * texture binding": the border-table preamble re-reads the descriptor roots,
 * and the stream contract only lets it lead a buffer.  Ending the submission
 * was the only way to lead a buffer before; chaining one more IB chunk into
 * the same submission leads one without a submission boundary, without a new
 * fence and without giving up the batch's residency list.  The kernel emits
 * every chunk as its own ring packet and executes them in order behind the
 * submission's single fence, so ordering between the buffers is the ring's
 * own ordering, not a CPU round trip.
 *
 * The new buffer starts on the next LOONG_BATCH_SEGMENT_DWORDS page, which
 * leaves the previous buffer's restored end command and pad dwords alone. */
bool
loong_batch_segment_begin(struct loong_context *ctx)
{
   const uint32_t used = ctx->batch_dwords - ctx->batch_segment_start;
   if (!used)
      return true; /* the segment being filled is already empty */
   /* One slot stays reserved for the segment being filled, so
    * loong_batch_finish_segments() can always publish it. */
   if (ctx->batch_segment_count + 1 >= ctx->batch_segment_limit)
      return false;
   struct loong_batch_segment *seg =
      &ctx->batch_segments[ctx->batch_segment_count];
   seg->start = ctx->batch_segment_start;
   seg->dwords = used;
   seg->preamble = ctx->batch_segment_preamble;
   seg->bpipe = ctx->batch_bpipe;
   const uint32_t advanced = align(used + loong_batch_reserve(ctx),
                                   LOONG_BATCH_SEGMENT_DWORDS);
   /* A chunk holds a fixed number of pages.  A submission that would need one
    * past the end ends instead of spilling into the guard page - the caller
    * then flushes and re-appends the draw as the first block of its own
    * submission, which is the same thing it does when the kernel's buffer
    * count is reached.  The cost is a boundary every LOONG_IB_CHUNK_PAGES
    * pages, and no wait. */
   if (ctx->batch_ib_base + ctx->batch_segment_start + advanced +
          LOONG_BATCH_SEGMENT_DWORDS > ctx->ib_pool.chunk_dwords) {
      ctx->stats.batch_cut[LOONG_CUT_CAPACITY]++;
      return false;
   }
   ctx->batch_segment_count++;
   ctx->batch_segment_start += advanced;
   ctx->batch_dwords = ctx->batch_segment_start;
   ctx->batch_segment_preamble = false;
   ctx->stats.batch_segments++;
   return true;
}

/* Close the segment being filled (if any) and restore on every chained
 * buffer the end command the cursor overwrote plus the pad the submitted
 * length covers (LOONG_BATCH_TAIL_DWORDS: a length that stops at the cursor
 * wedges the GFX ring).  Called once, right before the batch is submitted. */
static void
loong_batch_finish_segments(struct loong_context *ctx)
{
   const uint32_t used = ctx->batch_dwords - ctx->batch_segment_start;
   if (used && ctx->batch_segment_count < ctx->batch_segment_limit) {
      struct loong_batch_segment *seg =
         &ctx->batch_segments[ctx->batch_segment_count];
      seg->start = ctx->batch_segment_start;
      seg->dwords = used;
      seg->preamble = ctx->batch_segment_preamble;
      seg->bpipe = ctx->batch_bpipe;
      ctx->batch_segment_count++;
   }
   if (ctx->batch_bpipe)
      return;
   uint32_t *map = loong_batch_ib_base_map(ctx);
   if (!map)
      return;
   for (unsigned i = 0; i < ctx->batch_segment_count; ++i) {
      struct loong_batch_segment *seg = &ctx->batch_segments[i];
      /* In the buffer that ends the submission, in front of its end command:
       * the marker only the processor's own progress can write. */
      if (i + 1 == ctx->batch_segment_count &&
          loong_batch_emit_marker(ctx, map + seg->start + seg->dwords,
                                  LOONG_MARK_BATCH_END))
         seg->dwords += LOONG_MARK_DWORDS;
      map[seg->start + seg->dwords] = LOONG_STATE_RECORD_END_COMMAND;
      memset(&map[seg->start + seg->dwords + 1], 0,
             (loong_batch_tail_dwords() - 1) * sizeof(uint32_t));
   }
}

/* Length in dwords of one chained buffer as submitted.  The preamble's six
 * dwords sit before the first record and are not part of the tail, so the
 * declaration is six dwords shorter - the same arithmetic the single-buffer
 * path uses. */
static uint32_t
loong_batch_segment_length(const struct loong_batch_segment *seg)
{
   if (seg->bpipe)
      return seg->dwords;
   return seg->dwords + loong_batch_tail_dwords() -
          (seg->preamble ? LOONG_BORDER_TABLE_PREAMBLE_DWORDS : 0);
}

/* Whether the accumulated (unsubmitted) batch may write @bo.  A CPU read only
 * has to drain work that writes the storage; a CPU write has to drain every
 * reference.  The writer classification mirrors loong_batch_record_access():
 * render targets / depth-stencil / streamout, shader storage buffers and the
 * geometry statistics counter. */
bool
loong_batch_pending_writes_bo(struct loong_context *ctx, struct loong_bo *bo)
{
   if (!ctx || !bo)
      return false;
   for (unsigned i = 0; i < ctx->batch_render_target_count; ++i) {
      if (loong_resource(ctx->batch_render_targets[i])->bo == bo)
         return true;
   }
   for (unsigned i = 0; i < ctx->batch_shader_write_count; ++i) {
      if (loong_resource(ctx->batch_shader_writes[i])->bo == bo)
         return true;
   }
   return ctx->gs_stats_bo == bo;
}

/* Record every BO this submission still touches in the screen-wide access
 * tracker, flagged as written when it may be.  Called after cs_submit()
 * succeeded, while the batch's writer lists are still intact. */
static void
loong_batch_record_access(struct loong_context *ctx,
                          struct loong_pending_submission *pending)
{
   struct loong_screen *screen = loong_screen(ctx->base.screen);
   for (unsigned i = 0; i < pending->resource_count; ++i) {
      struct loong_bo *bo = loong_resource(pending->resources[i])->bo;
      if (!bo)
         continue;
      bool writer = loong_batch_pending_writes_bo(ctx, bo);
      loong_screen_bo_access_record(screen, bo, pending->fence, ctx, writer);
      ctx->stats.bo_access_records++;
   }
}

/* The submission that was running when a fault was reported.
 *
 * A fault costs the client its VM context: the next cs_submit() comes back
 * -ECANCELED, and the kernel log names the ring, the pasid and the in-flight IB
 * addresses but not the bytes.  By then the batch that faulted is still in its
 * IB slot - the slot cannot be reused while a submission that reads it is in
 * flight, and a killed submission never signals - so the bytes are still
 * readable.  Keeping the segment table of the last submitted batch and dumping
 * those bytes on the first failure turns "some submission over the last second
 * faulted" into "these dwords were executed when the GPU touched address 0",
 * which is the producer evidence the fault has never had.
 *
 * Static rather than per-context on purpose: a fault report arrives
 * microseconds after the submission that caused it, so the most recently
 * submitted batch is the one to look at even when the process runs several
 * contexts; per-context copies would only multiply the files.
 */
struct loong_last_submit {
   bool valid;
   /* The command memory this submission ran from.  @chunk_map is the chunk's
    * mapping as it was at submit time - an identifier, not a reference, because a
    * later trim may recycle the chunk; the dump asks the pool whether it is still
    * one of its chunks before reading a byte out of it. */
   uint32_t *chunk_map;
   uint32_t ib_base;
   uint64_t ib_address;
   unsigned segment_count;
   unsigned draws;
   struct timespec when;
   struct loong_batch_segment segments[LOONG_BATCH_SEGMENT_MAX];
   /* Checksum of each segment's bytes as they were handed to the kernel.
    *
    * The dump reads the bytes back out of the IB later, and the slot can have
    * been rewritten by then: the ring has four slots, a killed submission never
    * signals, and the driver keeps submitting after a refused one.  A dump
    * whose bytes no longer match the submission it claims to describe is worse
    * than no dump - the printer would glue two different submissions into one
    * "stream that is cut in the middle". */
   uint32_t crc[LOONG_BATCH_SEGMENT_MAX];
   /* The submitted bytes themselves, copied out of the IB slot at submit
    * time.
    *
    * The CRC above proves the slot was rewritten, and a dump that says STALE
    * is worthless.  Four slots of IB are reused within a few submissions of
    * the fault, so the bytes have to be taken when they are still the bytes
    * that were submitted.  Only allocated when LOONG_IB_FAULT_DUMP is set. */
   uint32_t *snapshot;
   uint32_t snapshot_dwords;
   /* The argument blocks this submission's draws use.  A submission fills one
    * arena; the descriptor tables inside it are the last content the GPU reads
    * that no audit looks at on a fault.  The dump prints [start, end) of that
    * arena, which is every block the submission wrote there (blocks are
    * contiguous because the cursor only ever moves forward). */
   struct loong_arg_arena *argument_arena;
   uint64_t argument_start;
   uint64_t argument_end;
   /* The value the progress marker BO holds once this submission's last draw
    * has executed (LOONG_DRAW_MARK).  Comparing it with the live word after a
    * fault separates "the whole batch ran and the fault is later" from "the
    * fault is inside this batch, after draw N" - the attribution no other
    * dump can make. */
   uint32_t marker_last;
};

/* FNV-1a over the dwords of one submitted buffer. */
static uint32_t
loong_batch_seg_crc(const uint32_t *p, uint32_t dwords)
{
   uint32_t h = 2166136261u;

   for (uint32_t i = 0; i < dwords; ++i) {
      h ^= p[i];
      h *= 16777619u;
   }
   return h;
}
/* Four submissions, not one: the fault is reported microseconds after the work
 * that caused it, so between the submission that touched address 0 and the one
 * that comes back -ECANCELED there can be several that submitted happily.
 * Keeping the last four (and dumping all of them) means the faulting batch is in
 * the dump even when the failure arrives a couple of submissions late; each
 * entry carries its own slot, so every byte comes from the right buffer. */
#define LOONG_RECENT_SUBMITS 4
static struct loong_last_submit recent[LOONG_RECENT_SUBMITS];
static unsigned recent_next;
static unsigned interrupted_dumps;

/* Submission timeline: when this client handed each batch to the kernel, and
 * when its fence was seen to have retired.
 *
 * A fault is reported against a VMID whose work may not have been submitted
 * for tens of milliseconds, so attributing it needs "how long before the fault
 * did this client's last submission retire, and was anything of its still in
 * flight at that moment".  The client knows both times: it stamps every
 * submission when it hands the IB over, and it polls the fence of every
 * in-flight submission on every submit.  Recording them here answers the
 * question inside the process that faulted, without cross-clock alignment
 * against dmesg.
 *
 * The retire stamp is an observation time, not a completion time: fences are
 * polled, so it is never earlier than the real retirement.  Every interval
 * derived from it is therefore a lower bound on the true one - "the work had
 * retired at least N us before the fault" - which is the safe direction.
 *
 * CLOCK_MONOTONIC is used because it is the only clock that can be compared
 * with the kernel's own retirement accounting; the file header records a
 * realtime anchor so a wall-clock dmesg line can be placed on the same axis.
 */
#define LOONG_TIMELINE_ENTRIES 256

struct loong_timeline_entry {
   uint64_t seq;
   int64_t submit_ns;
   int64_t retire_ns; /* 0: not observed retired yet */
   uint64_t dwords;
   unsigned draws;
};

static struct loong_timeline_entry timeline[LOONG_TIMELINE_ENTRIES];
static _Atomic uint64_t timeline_next;
static _Atomic uint64_t timeline_serial;
static bool timeline_exit_hooked;

static int64_t
loong_now_ns(void)
{
   struct timespec ts;

   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static void loong_timeline_dump_file(void);

static uint64_t
loong_timeline_publish(uint64_t dwords, unsigned draws)
{
   const uint64_t seq =
      atomic_fetch_add_explicit(&timeline_serial, 1, memory_order_relaxed) + 1;
   const uint64_t slot =
      atomic_fetch_add_explicit(&timeline_next, 1, memory_order_relaxed) %
      LOONG_TIMELINE_ENTRIES;

   timeline[slot].seq = seq;
   timeline[slot].submit_ns = loong_now_ns();
   timeline[slot].retire_ns = 0;
   timeline[slot].dwords = dwords;
   timeline[slot].draws = draws;
   if (loong_dbg.submit_timeline && !timeline_exit_hooked) {
      timeline_exit_hooked = true;
      atexit(loong_timeline_dump_file);
   }
   return seq;
}

static void
loong_timeline_retire(uint64_t seq)
{
   if (!seq)
      return;
   for (unsigned i = 0; i < LOONG_TIMELINE_ENTRIES; ++i) {
      if (timeline[i].seq != seq)
         continue;
      if (!timeline[i].retire_ns)
         timeline[i].retire_ns = loong_now_ns();
      return;
   }
}

/* Written once at exit when LOONG_SUBMIT_TIMELINE names a path.  The header
 * carries both clocks so a wall-clock line from dmesg can be converted onto
 * the CLOCK_MONOTONIC axis the table uses. */
static void
loong_timeline_dump_file(void)
{
   struct timespec mono, real;
   FILE *f = fopen(loong_dbg.submit_timeline, "a");

   if (!f)
      return;
   clock_gettime(CLOCK_MONOTONIC, &mono);
   clock_gettime(CLOCK_REALTIME, &real);
   fprintf(f, "# timeline clock mono=%lld.%09ld realtime=%lld.%09ld\n",
           (long long)mono.tv_sec, mono.tv_nsec,
           (long long)real.tv_sec, real.tv_nsec);
   fprintf(f, "# seq submit_ns retire_ns dwords draws pid=%d\n", (int)getpid());
   for (unsigned i = 0; i < LOONG_TIMELINE_ENTRIES; ++i) {
      const uint64_t slot = (atomic_load_explicit(&timeline_next,
                                                  memory_order_relaxed) + i) %
                            LOONG_TIMELINE_ENTRIES;
      const struct loong_timeline_entry *e = &timeline[slot];

      if (!e->seq)
         continue;
      fprintf(f, "%llu %lld %lld %llu %u\n", (unsigned long long)e->seq,
              (long long)e->submit_ns, (long long)e->retire_ns,
              (unsigned long long)e->dwords, e->draws);
   }
   fclose(f);
}

/* The timing the kernel would have had to report, taken at the failure itself
 * so it needs no clock alignment at all.  A fault costs the client its VM
 * context and the next cs_submit() comes back refused; at that instant the
 * timeline says whether the client had anything running. */
static void
loong_timeline_report_fault(int ret)
{
   const int64_t now = loong_now_ns();
   int newest_any = -1, newest_retired = -1;
   unsigned in_flight = 0;

   for (unsigned i = 0; i < LOONG_TIMELINE_ENTRIES; ++i) {
      if (!timeline[i].seq)
         continue;
      if (newest_any < 0 || timeline[i].seq > timeline[newest_any].seq)
         newest_any = (int)i;
      if (!timeline[i].retire_ns) {
         in_flight++;
         continue;
      }
      if (newest_retired < 0 ||
          timeline[i].seq > timeline[newest_retired].seq)
         newest_retired = (int)i;
   }
   if (newest_any < 0)
      return;
   fprintf(stderr,
           "loong: fault-timeline: cs_submit refused (%d); %u of %llu "
           "published submission(s) still in flight\n",
           ret, in_flight,
           (unsigned long long)atomic_load_explicit(&timeline_serial,
                                                    memory_order_relaxed));
   fprintf(stderr,
           "loong: fault-timeline: newest submission #%llu submitted %lld us "
           "before the failure (%u draws, %llu dwords)\n",
           (unsigned long long)timeline[newest_any].seq,
           (long long)(now - timeline[newest_any].submit_ns) / 1000,
           timeline[newest_any].draws,
           (unsigned long long)timeline[newest_any].dwords);
   if (newest_retired >= 0)
      fprintf(stderr,
              "loong: fault-timeline: newest retired submission #%llu retired "
              ">= %lld us before the failure (polled stamp, so the true gap is "
              "at least this)\n",
              (unsigned long long)timeline[newest_retired].seq,
              (long long)(now - timeline[newest_retired].retire_ns) / 1000);
   {
      const uint64_t newest = timeline[newest_any].seq;
      const uint64_t first = newest > 8 ? newest - 7 : 1;

      for (uint64_t want = first; want <= newest; ++want) {
         for (unsigned i = 0; i < LOONG_TIMELINE_ENTRIES; ++i) {
            if (timeline[i].seq != want)
               continue;
            fprintf(stderr,
                    "loong: fault-timeline:   #%llu submit -%lld us retire %s "
                    "-%lld us %u draws %llu dwords\n",
                    (unsigned long long)timeline[i].seq,
                    (long long)(now - timeline[i].submit_ns) / 1000,
                    timeline[i].retire_ns ? "" : "NOT-RETIRED ",
                    timeline[i].retire_ns
                       ? (long long)(now - timeline[i].retire_ns) / 1000
                       : 0,
                    timeline[i].draws,
                    (unsigned long long)timeline[i].dwords);
         }
      }
   }
}

/* What a submission carries, accumulated for LOONG_STAT_BATCHSIZE.  Reported
 * periodically and once at exit: a 45 s client can make fewer than a thousand
 * submissions, so a periodic-only report can miss the run entirely - which is
 * how the first attempt at this measurement came back with zeros. */
static _Atomic uint64_t stat_n_sub;
static _Atomic uint64_t stat_sum_dw;
static _Atomic uint64_t stat_sum_draws;
static _Atomic uint64_t stat_max_dw;
static bool stat_exit_hooked;

static void
loong_batch_stats_report(const char *tag)
{
   const uint64_t n = atomic_load_explicit(&stat_n_sub, memory_order_relaxed);
   const uint64_t d = atomic_load_explicit(&stat_sum_dw, memory_order_relaxed);
   const uint64_t k = atomic_load_explicit(&stat_sum_draws, memory_order_relaxed);

   if (!n)
      return;
   fprintf(stderr,
           "loong: batchsize-%s n=%llu dwords/sub=%llu draws/sub=%llu "
           "max=%llu drawsum=%llu\n",
           tag, (unsigned long long)n, (unsigned long long)(d / n),
           (unsigned long long)(k / n),
           (unsigned long long)atomic_load_explicit(&stat_max_dw,
                                                    memory_order_relaxed),
           (unsigned long long)k);
}

static void
loong_batch_stats_at_exit(void)
{
   loong_batch_stats_report("total");
}

static void loong_batch_dump_argument(FILE *f,
                                      const struct loong_arg_arena *arena,
                                      uint64_t offset);

static void
loong_batch_dump_interrupted(struct loong_context *ctx, int ret)
{
   char path[512];
   FILE *f;

   if (interrupted_dumps >= 4 || !loong_dbg.ib_fault_dump)
      return;
   /* One file per process: three clients faulting at once would otherwise
    * interleave their dumps into the same file and no block would be
    * attributable to the submission that made the GPU fault. */
   snprintf(path, sizeof(path), "%s.%ld", loong_dbg.ib_fault_dump,
            (long)getpid());
   f = fopen(path, "a");
   if (!f)
      return;
   interrupted_dumps++;
   /* The progress marker first: it is the only datum in this dump that says
    * *where* the command processor stopped, and every byte below is only
    * useful once that is known.  Read the live word once - the BO is the same
    * for every submission of this context - and decode it per submission. */
   if (ctx->marker_map) {
      const uint32_t live = *(volatile const uint32_t *)ctx->marker_map;

      fprintf(f,
              "# draw marker: live %08x (submission %u mod 256, draw %u)%s\n",
              live, live >> 24, live & 0xfffff,
              live == LOONG_MARK_NONE ? " - nothing written: no marked draw ran"
                                      : "");
   }
   for (unsigned r = 0; r < LOONG_RECENT_SUBMITS; ++r) {
      const struct loong_last_submit *sub =
         &recent[(recent_next + r) % LOONG_RECENT_SUBMITS];

      if (!sub->valid)
         continue;
      fprintf(f,
              "# interrupted submit: cs_submit returned %d; batch t=%lld.%06ld"
              " base %u segments %u draws %u\n",
              ret, (long long)sub->when.tv_sec, sub->when.tv_nsec / 1000,
              sub->ib_base, sub->segment_count, sub->draws);
      if (ctx->marker_map) {
         const uint32_t live = *(volatile const uint32_t *)ctx->marker_map;
         const uint32_t want = sub->marker_last;
         const char *verdict;

         if (live == want)
            verdict = "every draw AND the end-of-buffer marker ran: the "
                      "processor left this buffer";
         else if ((live >> 24) == (want >> 24) &&
                  (live & 0xfffff) == LOONG_MARK_BATCH_END)
            verdict = "the end-of-buffer marker ran: the buffer was consumed";
         else if ((live >> 24) == (want >> 24))
            verdict = "THE PROCESSOR STOPPED IN THIS BATCH after that draw";
         else if (live == LOONG_MARK_NONE)
            verdict = "no marked draw ran at all";
         else
            verdict = "the marker is older: this batch had not started";
         fprintf(f,
                 "# marker expected %08x (draw %u of %u), live %08x: %s\n",
                 want, want & 0xfffff, sub->draws, live, verdict);
      }
      for (unsigned i = 0; i < sub->segment_count; ++i) {
         const struct loong_batch_segment *seg = &sub->segments[i];
         /* Prefer the copy taken at submit time: the slot's own bytes may
          * have been rewritten since (that is what the CRC below detects), and
          * a stale dump misrepresents the submission it claims to describe. */
         const bool have_snapshot =
            sub->snapshot && seg->start + loong_batch_segment_length(seg) <=
                                sub->snapshot_dwords;
         struct loong_ib_chunk *chunk =
            loong_ib_pool_find_map(ctx, sub->chunk_map);
         const uint32_t *live_map =
            chunk ? chunk->map + sub->ib_base : NULL;
         const uint32_t *map = have_snapshot ? sub->snapshot : live_map;
         const uint64_t addr = sub->ib_address +
                               (uint64_t)seg->start * sizeof(uint32_t);
         const uint32_t dwords = loong_batch_segment_length(seg);

         if (!map) {
            /* The chunk was recycled and no snapshot was taken: the bytes this
             * submission ran are gone.  Saying so is the only honest answer. */
            fprintf(f,
                    "# seg %u start %u addr 0x%llx dwords %u preamble %d\n"
                       "# bytes unavailable: the chunk was recycled\n",
                    i, seg->start, (unsigned long long)addr, dwords,
                    seg->preamble ? 1 : 0);
            continue;
         }

         fprintf(f,
                 "# seg %u start %u addr 0x%llx dwords %u preamble %d\n", i,
                 seg->start, (unsigned long long)addr, dwords,
                 seg->preamble ? 1 : 0);
         {
            const uint32_t crc = loong_batch_seg_crc(map + seg->start, dwords);
            /* The chunk may have been recycled since the snapshot was taken;
             * then there is no live copy to compare against. */
            const uint32_t live =
               live_map ? loong_batch_seg_crc(live_map + seg->start, dwords) : 0;

            fprintf(f, "# crc %08x %s%s\n", crc,
                    have_snapshot ? "(copied at submit)"
                                  : "(read back from the chunk)",
                    crc == sub->crc[i] ? ""
                                       : " STALE - these are not the bytes this "
                                         "submission submitted");
            if (have_snapshot && live_map)
               fprintf(f, "# slot now %08x (%s)\n", live,
                       live == crc ? "unchanged" : "REUSED - snapshot kept");
         }
         for (uint32_t w = 0; w < dwords; ++w)
            fprintf(f, "%08x%s", map[seg->start + w],
                    ((w + 1) % 16) ? " " : "\n");
         fprintf(f, "\n");
      }
      /* The recorded arena is an identifier, not a reference: a trim may have
       * destroyed it between the submission and this dump. */
      if (sub->argument_arena &&
          loong_arg_pool_owns(ctx, sub->argument_arena) &&
          sub->argument_end > sub->argument_start) {
         fprintf(f, "# argument arena %u blocks [0x%llx, 0x%llx)\n",
                 sub->argument_arena->id,
                 (unsigned long long)sub->argument_start,
                 (unsigned long long)sub->argument_end);
         for (uint64_t off = sub->argument_start; off < sub->argument_end;
              off += loong_arg_align(LOONG_ARGUMENT_REQUIRED_SIZE))
            loong_batch_dump_argument(f, sub->argument_arena, off);
      }
   }
   fclose(f);
}

/* Tables inside one argument block that carry GPU addresses.  A buffer
 * descriptor holds a 48-bit base in bits 0..47 (dword 0 and the low half of
 * dword 1), a 32-bit byte size at bits 64..95, and the stride packed above the
 * base. */
static const struct {
   const char *name;
   unsigned offset;
   unsigned slots;
} loong_arg_tables[] = {
   { "fs-resource", LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_OFFSET,
     LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_SLOTS },
   { "vs-resource", LOONG_ARGUMENT_VS_RESOURCE_DESCRIPTOR_OFFSET,
     LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_SLOTS },
   { "gs-resource", LOONG_ARGUMENT_GS_RESOURCE_DESCRIPTOR_OFFSET,
     LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_SLOTS },
   { "fs-constant", LOONG_ARGUMENT_FS_CONSTANT_DESCRIPTOR_OFFSET, 1 },
   { "vs-constant", LOONG_ARGUMENT_VS_CONSTANT_DESCRIPTOR_OFFSET, 1 },
   /* The attribute table at 0x1ba0 is *not* a buffer table: its slots are
    * vertex-attribute formats, so reading a "base" out of them reports float
    * bit patterns as zero addresses.  Left out on purpose. */
};

/* Report the descriptor slots of one argument block whose base is zero while
 * the descriptor is otherwise formed.
 *
 * The driver refuses to pack such a descriptor (loong_pack_buffer_descriptor
 * names it) and points an absent binding at the null buffer, so a zero base in
 * an argument block means something wrote over a table - a block rewritten while
 * a submission still reads it, or an overlap between two of the layout's
 * windows.  Either way the shader's first fetch through it lands at VA 0, which
 * is the fault's signature, and the slot index names the field.
 */
static void
loong_batch_dump_argument(FILE *f, const struct loong_arg_arena *arena,
                          uint64_t offset)
{
   const uint8_t *base;

   if (!arena || !arena->map || offset + LOONG_ARGUMENT_REQUIRED_SIZE > arena->capacity)
      return;
   base = arena->map + offset;
   for (unsigned t = 0; t < ARRAY_SIZE(loong_arg_tables); ++t) {
      unsigned zero_base = 0;
      unsigned formed = 0;

      for (unsigned s = 0; s < loong_arg_tables[t].slots; ++s) {
         const uint32_t *d = (const uint32_t *)(base +
                              loong_arg_tables[t].offset +
                              s * LOONG_DESCRIPTOR_SLOT_SIZE);
         const uint64_t addr = (uint64_t)d[0] | ((uint64_t)(d[1] & 0xffff) << 32);
         const uint32_t size = d[2];
         bool any = false;

         for (unsigned w = 0; w < LOONG_DESCRIPTOR_SLOT_SIZE / 4; ++w)
            any |= d[w] != 0;
         if (!any)
            continue;
         formed++;
         /* A descriptor with no size is never dereferenced, so it is not a
          * fault candidate; the dangerous shape is a formed, sized descriptor
          * whose base is zero - a shader store or load through it lands at
          * VA 0. */
         if (addr || !size)
            continue;
         zero_base++;
         fprintf(f, "# arg arena %u +0x%llx %s slot %u: base 0, size %u "
                    "stride %u: "
                    "%08x %08x %08x %08x %08x %08x %08x %08x "
                    "%08x %08x %08x %08x %08x %08x %08x %08x\n",
                 arena->id, (unsigned long long)offset,
                 loong_arg_tables[t].name, s, size,
                 (d[1] >> 16) & 0x3fff, d[0], d[1], d[2], d[3], d[4], d[5], d[6],
                 d[7], d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15]);
      }
      if (zero_base)
         fprintf(f, "# arg arena %u +0x%llx %s: %u of %u formed slots have "
                    "base 0\n",
                 arena->id, (unsigned long long)offset,
                 loong_arg_tables[t].name, zero_base, formed);
   }
}

/* Submit the current batch.  When wait is true the caller blocks on the
 * fence (used by the synchronous single-draw path); otherwise the
 * submission is tracked in-flight and reaped when its fence signals. */
static bool
loong_batch_submit_current(struct loong_context *ctx, bool wait)
{
   if (ctx->acceptance_unknown || loong_context_failed(ctx))
      return loong_batch_submit_refused(ctx, "acceptance unknown");
   struct loong_winsys *ws = loong_batch_ws(ctx);
   if (!ctx->batch_dwords)
      return true;

   if (!loong_uploads_seal(ctx))
      return loong_batch_submit_refused(ctx, "uploader access end");

   /* LOONG_TRACE_SUBMIT=1: name every submission in the application's
    * stderr, in order, so a kernel GPU fault can be attributed to the exact
    * submission that preceded it (the c023 fault needed exactly this: the
    * driver trace and dmesg had no shared clock). */
   if (getenv("LOONG_TRACE_SUBMIT")) {
      static unsigned submit_seq;
      fprintf(stderr, "SUBMIT %u site=%d draws=%u dwords=%u wait=%d\n",
              ++submit_seq, (int)ctx->flush_site, ctx->batch_draw_count,
              (unsigned)ctx->batch_dwords, (int)wait);
      fflush(stderr);
   }
   /* The cursor this attempt starts from.  A refused submit has to rewind to
    * it: finish_segments() writes the end command at the cursor, and anything
    * appended behind those bytes would leave an end command inside the stream
    * (see the failure path below). */
   const uint32_t saved_dwords = ctx->batch_dwords;
   const unsigned saved_segments = ctx->batch_segment_count;

   /* Close the segment being filled and restore every chained buffer's end
    * command and pad, then describe the buffers to the winsys. */
   loong_batch_finish_segments(ctx);
   /*
    * Invariant: a submitted buffer carries exactly one end command, and it is
    * the last thing in the buffer.
    *
    * The command processor stops at the end command, so an end command in the
    * middle does two bad things at once: it cuts the batch short (the draws
    * behind it never run) and, if the processor keeps parsing instead, every
    * dword after it is read as a packet - and a state dword whose low byte is
    * 0x80 is the indirect-buffer opcode, which makes the next two dwords an
    * address.  That is a way to read address 0 out of a stream whose fields are
    * all valid.
    *
    * The writer is loong_batch_finish_segments(): it restores the end command
    * at each segment's *recorded* length, so a second submit of the same batch
    * (which is what a refused submit leaves behind - the cursors are kept so
    * the draws are not lost) writes the tail of the first attempt into the
    * middle of what the batch has appended since.  This check names it: it
    * prints the offset of every end command that is not the last dword, with
    * the batch's draw count, so the producer is a line number instead of a
    * theory.
    *
    * Off unless LOONG_IB_TAIL_CHECK is set.
    */
   if (!ctx->batch_bpipe && loong_dbg.check_ib_tail) {
      const uint32_t *map = loong_batch_ib_base_map(ctx);
      static unsigned reported;

      if (!map)
         return false;

      /* A border-table preamble is an address the command processor fetches a
       * descriptor table from: a zero there is a fetch at VA 0 with no state
       * block involved, so it is checked wherever it appears. */
      for (unsigned i = 0; i < ctx->batch_segment_count; ++i) {
         const struct loong_batch_segment *seg = &ctx->batch_segments[i];
         const uint32_t *p = map + seg->start;

         if (seg->dwords < 6 || p[0] != UINT32_C(0x000000a1))
            continue;
         if ((uint64_t)p[1] | ((uint64_t)p[2] << 32))
            continue;
         if (reported++ < 8)
            loong_loge("IB preamble: segment %u leads with a border-table "
                       "address of 0 - the command processor would fetch the "
                       "descriptor table at VA 0", i);
      }

      for (unsigned i = 0; i < ctx->batch_segment_count; ++i) {
         const struct loong_batch_segment *seg = &ctx->batch_segments[i];
         uint32_t state[LOONG_DRAW_STATE_DWORDS];
         size_t consumed = 0;
         const bool ok =
            loong_cmd_replay_state(map + seg->start, seg->dwords, state,
                                   &consumed);

         if (ok && consumed == seg->dwords)
            continue;
         if (reported++ < 8) {
            const size_t at = MIN2(consumed, (size_t)seg->dwords);

            loong_loge("IB chain check: segment %u declares %u dwords, the "
                       "record chain accounts for %zu (%s); at the break "
                       "%08x %08x %08x %08x, %u draws in this batch, %llu "
                       "failed submissions so far",
                       i, seg->dwords, consumed,
                       ok ? "parsed" : "malformed",
                       map[seg->start + at], map[seg->start + at + 1],
                       map[seg->start + at + 2], map[seg->start + at + 3],
                       ctx->batch_draw_count,
                       (unsigned long long)ctx->stats.submit_failures);
         }
      }
   }
   /* The chunk this submission's buffers live in.  Nothing here asks whether
    * some earlier submission is done with it: every page this submission names
    * is past the chunk's bump cursor, so no in-flight submission can be reading
    * it.  That question moved to the seal, which is answered from the retire
    * path (loong_ib_pool_reap). */
   struct loong_ib_chunk *chunk = ctx->ib_pool.current;
   if (!chunk)
      return loong_batch_submit_refused(ctx, "no command memory");

   struct loong_cs_ib ibs[LOONG_BATCH_SEGMENT_MAX];
   uint64_t submit_dwords = 0;
   for (unsigned i = 0; i < ctx->batch_segment_count; ++i) {
      const uint32_t dwords = loong_batch_segment_length(&ctx->batch_segments[i]);
      ibs[i].address = loong_batch_ib_address(ctx) +
                       (uint64_t)ctx->batch_segments[i].start * sizeof(uint32_t);
      ibs[i].size = dwords * sizeof(uint32_t);
      ibs[i].flags = 0;
      submit_dwords += dwords;
   }

   /* Residency list: batch BOs + the command memory's BO.  The BO has to be in
    * it on every submission, not only on the one that created it: the kernel
    * installs the access gate on the BOs of *this* submission's list, and that
    * gate is what orders GEM close and the page-table teardown after the
    * command processor's last fetch (loonggpu_job.c, loonggpu_gem.c). */
   if (!loong_batch_add_bo(ctx, chunk->bo)) {
      /* Too many BOs: submit in smaller pieces is not supported; report
       * failure (the caller will drop the batch). */
      return loong_batch_submit_refused(ctx, "residency list full");
   }
   /* The marker BO is written by the command processor, so it belongs in the
    * residency list like any other buffer the stream touches. */
   if (ctx->marker_bo && !loong_batch_add_bo(ctx, ctx->marker_bo))
      return loong_batch_submit_refused(ctx, "residency list full");


   /* The residency list lives across submissions: update its entries
    * (one kernel round trip) instead of creating and destroying a list
    * per submit (two round trips).  The in-flight submission references
    * the list contents by handle only, so an update between submissions
    * cannot affect a submission the kernel already parsed. */
   struct loong_bo_list *resources = ctx->batch_bo_list;
   int ret = 0;
   if (resources) {
      ret = ws->bo_list_update(resources, ctx->batch_bo_count,
                               ctx->batch_bos, NULL);
      if (ret)
         return loong_batch_submit_refused(ctx, "bo list update");
   } else {
      ret = ws->bo_list_create(ws, ctx->batch_bo_count, ctx->batch_bos,
                               NULL, &ctx->batch_bo_list);
      if (ret || !ctx->batch_bo_list)
         return loong_batch_submit_refused(ctx, "bo list create");
      resources = ctx->batch_bo_list;
   }

   /* Diagnostic (LOONG_TRACE_SUBMIT=1): the exact BO set this submission
    * hands the kernel.  Cross-referenced with the LOONG_DUMP_VAMAP log (which
    * prints every map/unmap with the BO pointer, VA and size) this answers
    * whether the BO the GPU faults on was ever part of a submission's
    * residency list.  Read unconditionally so it also works in a release
    * build. */
   if (loong_dbg.trace_submit) {
      {
         fprintf(stderr,
                 "loong: SUBMIT chunk=%u base=%u dwords=%llu bo_count=%u:",
                 chunk->id, ctx->batch_ib_base,
                 (unsigned long long)submit_dwords, ctx->batch_bo_count);
         for (unsigned i = 0; i < ctx->batch_bo_count; ++i)
            fprintf(stderr, " %p", (void *)ctx->batch_bos[i]);
         fprintf(stderr, "\n");
      }
   }

   if (LOONG_DBG(LOONG_DBG_DUMP_IB)) {
      FILE *f = fopen(loong_dbg.dump_ib_path, "ab");
      if (f) {
         /* One concatenated stream: every chained buffer in execution order,
          * each starting with its own record header. */
         for (unsigned i = 0; i < ctx->batch_segment_count; ++i)
            fwrite(loong_batch_ib_base_map(ctx) + ctx->batch_segments[i].start,
                   sizeof(uint32_t), ctx->batch_segments[i].dwords, f);
         fclose(f);
      }
   }

   /* Chain every submission to the previous one.  The per-context ring FIFO
    * orders execution, but a write in one submission is only guaranteed
    * visible to a read in the next through this dependency (render-to-texture
    * feedback across batch flushes). Server waits are ordered zero-IB jobs
    * already represented by last_fence; they never replace the queue chain. */
   struct loong_fence *dependency = ctx->last_fence;
   struct loong_submit_receipt receipt = {0};
   const struct loong_cs_submit submit = {
      .receipt = &receipt,
      /* The single-buffer spelling stays filled so the mock winsys and the
       * trace keep reporting the submission's first buffer at the BO base. */
      .ib_address = loong_batch_ib_address(ctx),
      .ib_size = ibs[0].size,
      .ibs = ibs,
      .ib_count = ctx->batch_segment_count,
      .ip_type = ctx->batch_bpipe ? LOONG_CS_IP_BPIPE : LOONG_CS_IP_GFX,
      .resources = resources,
      .dependencies = dependency ? &dependency : NULL,
      .dependency_count = dependency ? 1 : 0,
   };
   if (loong_dbg.stat_batchsize) {
      /* What one submission carries, which is the independent variable of the
       * fault-rate arms: draws/sub separates "more submissions" from "longer"
       * ones, dwords/sub is the state-record size plus the tail the submitted
       * length covers plus LOONG_IB_PAD.
       *
       * The submitted length, not the batch cursor: the pad lives behind each
       * segment's end command, so a metric built from batch_dwords reports the
       * same number with and without it and would "prove" that a knob which
       * changes every submission byte does nothing. */
      uint64_t n = atomic_fetch_add_explicit(&stat_n_sub, 1,
                                             memory_order_relaxed) + 1;
      uint64_t m = atomic_load_explicit(&stat_max_dw, memory_order_relaxed);

      atomic_fetch_add_explicit(&stat_sum_dw, submit_dwords,
                                memory_order_relaxed);
      atomic_fetch_add_explicit(&stat_sum_draws, ctx->batch_draw_count,
                                memory_order_relaxed);
      while (submit_dwords > m &&
             !atomic_compare_exchange_weak_explicit(
                &stat_max_dw, &m, submit_dwords, memory_order_relaxed,
                memory_order_relaxed))
         ;
      if (!stat_exit_hooked) {
         stat_exit_hooked = true;
         atexit(loong_batch_stats_at_exit);
      }
      /* Every 16 submissions, not every 256: a 15 s client is killed by its
       * timeout before atexit runs and may never reach a coarser cadence, and a
       * measurement that silently prints nothing looks exactly like a knob that
       * does nothing. */
      if ((n & 0xf) == 0)
         loong_batch_stats_report("live");
   }

   struct loong_fence *fence = NULL;
   /*
    * Drain this batch's CPU stores before the GPU is told to read them.
    *
    * Every buffer the command stream points at is written through a
    * user-space mapping that TTM installs write-combined
    * (drm_gem_ttm_mmap -> ttm_bo_mmap_obj enforces WC), so the IB, the
    * argument regions, texture uploads and vertex data can still be sitting in
    * the CPU store / write-combine buffers when cs_submit hands the IB address
    * to the kernel.  Without a barrier the GPU intermittently reads the tail
    * of the previous contents - a single-texel mismatch in a readback, or one
    * wrong transform-feedback record - with no GPU fault to show for it.
    */
   /* Allocate the in-flight tracking record BEFORE submitting.  cs_submit()
    * hands the IB to the kernel, so once it returns the work is running;
    * allocating afterwards turned an OOM into an untracked in-flight
    * submission - no fence owner, no transferred resource references, and
    * the batch cursors left unreset, so a later flush could resubmit the
    * same IB.  Allocating first makes OOM a pre-submit failure that leaves the
    * pending batch intact and retryable. */
   struct loong_pending_submission *pending =
      CALLOC_STRUCT(loong_pending_submission);
   if (!pending)
      return false;
   if (ctx->batch_resource_count) {
      pending->resources = CALLOC(ctx->batch_resource_count,
                                  sizeof(struct pipe_resource *));
      if (!pending->resources) {
         FREE(pending);
         return false;
      }
   }

   /* Reserve a free in-flight ring slot BEFORE cs_submit(): once the kernel
    * owns the IB, every remaining step of the ownership transfer has to be
    * infallible.  Submitting first and only then noticing the ring was full
    * would drop the fence reference and every pipe_resource reference of a
    * submission the GPU was already executing, and leave the batch cursors
    * unadvanced so the next flush resubmits the same IB.  Reaping, and if
    * necessary waiting for the oldest submission, before the submit turns
    * that into a pre-submit failure: the pending batch stays intact, unsent
    * and retryable, and no untracked submission can exist.  With
    * LOONG_MAX_IN_FLIGHT well above the ring depth this arm is headroom only,
    * but the ordering it enforces is what makes the transfer atomic. */
   loong_batch_reap(ctx);
   if (ctx->in_flight_count == LOONG_MAX_IN_FLIGHT) {
      struct loong_pending_submission *oldest =
         ctx->in_flight[ctx->in_flight_head];
      if (!loong_pending_wait(ctx, oldest)) {
         loong_pending_free(ctx, pending);
         return false;
      }
      loong_batch_pop_in_flight(ctx);
      /* Same rule as every other retirement path: the submission's ordinal is
       * what the arena reuse distance counts from. */
      loong_batch_submission_retired(ctx, oldest->arg_seq);
      simple_mtx_lock(&loong_batch_screen(ctx)->context_lock);
      loong_batch_screen(ctx)->retired_seq =
         MAX2(loong_batch_screen(ctx)->retired_seq, oldest->screen_seq);
      simple_mtx_unlock(&loong_batch_screen(ctx)->context_lock);
      loong_pending_free(ctx, oldest);
   }

   /*
    * Optional last look at the block the GPU is about to receive.  The
    * per-emitter and argument-region checks run where a value is packed; this
    * one runs on the state the command processor will actually hold, which is
    * the only place an adopted cache block or an under-specified delta shows
    * up.  Off by default: it is a net for a known fault signature, not a
    * per-frame tax.
    */
   /*
    * The audit's negative control: once per process, replace one argument site
    * with an unmapped address in the block the GPU is about to receive, and
    * require the audit
    * to see it.  A clean audit is only evidence if it can catch something.
    */
   if (loong_dbg.audit_selftest && !ctx->stats.audit_selftest_done) {
      const unsigned site = 0x18c;
      const uint32_t saved[] = {ctx->draw_state.words[site],
                                ctx->draw_state.words[site + 1]};
      unsigned found;

      ctx->stats.audit_selftest_done = true;
      ctx->draw_state.words[site] = UINT32_MAX;
      ctx->draw_state.words[site + 1] = UINT32_MAX;
      found = loong_cmd_audit_addresses(&ctx->draw_state, ws->address_space);
      ctx->draw_state.words[site] = saved[0];
      ctx->draw_state.words[site + 1] = saved[1];
      fprintf(stderr, "loong: audit self-test %s (found %u, site 0x%x)\n",
              found ? "PASS" : "FAIL", found, site);
      if (!found) {
         /* Do not submit what the net could not see. */
         ctx->stats.submit_failures++;
         return false;
      }
   }

   if (loong_dbg.audit_sample) {
      static unsigned reported;
      unsigned bad = loong_cmd_audit_addresses(&ctx->draw_state, ws->address_space);

      if (bad && reported++ < 16)
         fprintf(stderr,
                 "loong: submission %llu carries %u invalid GPU addresses "
                 "(%u draws, %llu dwords, site %d)\n",
                 (unsigned long long)ctx->stats.submissions, bad,
                 ctx->batch_draw_count,
                 (unsigned long long)submit_dwords, (int)ctx->flush_site);
   }

   /* One line per submission: what it carries and which operation forced it.
    * A fault arrives in a submission whose shape (draw count, dwords, flush
    * site) names the producer - and a submission that is refused before it
    * returns leaves nothing else behind to identify it. */
   if (LOONG_DBG(LOONG_DBG_DUMP_XFER))
      fprintf(stderr,
              "loong: submit #%llu site=%d draws=%u dwords=%llu bufs=%u t=%lld.%06ld\n",
              (unsigned long long)ctx->stats.submissions + 1,
              (int)ctx->flush_site, ctx->batch_draw_count,
              (unsigned long long)submit_dwords, ctx->batch_segment_count,
      (long long)(os_time_get_nano() / 1000000000LL),
      (long)((os_time_get_nano() / 1000LL) % 1000000LL));

   /* LOONG_POISON_WHEN=submit: poison the block this submission is about to
    * reference.  The detector's self-check - if this does not fault, the arm
    * that poisons after the fence proves nothing. */
   if (loong_dbg.poison_arg_addr && loong_dbg.poison_arg_before_fence &&
       ctx->argument_arena) {
      loong_poison_argument_restore(ctx);
      loong_poison_argument(ctx->argument_arena, ctx->argument_arena->last_offset,
                            ctx->argument_arena->last_size);
   }

   /* Reserve every access slot before the kernel can accept this batch.
    * Record/commit below then only swaps fence refs and cannot fail with
    * ENOMEM after the GPU has started using the BO. */
   for (unsigned i = 0; i < ctx->batch_resource_count; ++i) {
      struct loong_bo *bo = loong_resource(ctx->batch_resources[i])->bo;
      if (bo && !loong_screen_bo_access_prepare(
                   loong_screen(ctx->base.screen), bo, ctx)) {
         ctx->stats.submit_failures++;
         loong_pending_free(ctx, pending);
         ctx->batch_dwords = saved_dwords;
         ctx->batch_segment_count = saved_segments;
         return false;
      }
   }

   __sync_synchronize();
   ret = ws->cs_submit(ctx->cs, &submit, &fence);
   if (ret || !fence) {
      /* A refused submission drops one draw while the batch cursors stay put,
       * so the next draw is refused for the same reason and the only trace is
       * in the kernel log.  A submission that does not fit the ring (too many
       * chained buffers), exceeds the residency ceiling or names a buffer the
       * kernel refuses looks exactly like a driver that renders nothing.
       * Count every one and say it once per 1024 so a storm cannot flood the
       * log. */
      ctx->stats.submit_failures++;
      /* The first failure after a fault is the only one whose bytes are still
       * the ones the GPU executed: dump them before the storm overwrites the
       * picture. */
      loong_batch_dump_interrupted(ctx, ret);
      /* A refused submission is the first instant this process hears about a
       * fault, so report the timeline here: no clock alignment, no kernel
       * change, and the answer is the same one the module would print. */
      if (ctx->stats.submit_failures <= 16)
         loong_timeline_report_fault(ret);
      if ((ctx->stats.submit_failures & 1023) == 1)
         loong_loge("submission failed (%d, acceptance %d): %u buffers, %llu dwords, %u draws,"
                   " site %d",
                   ret, receipt.acceptance, ctx->batch_segment_count,
                   (unsigned long long)submit_dwords, ctx->batch_draw_count,
                   (int)ctx->flush_site);
      loong_pending_free(ctx, pending);
      /*
       * Rewind the buffer, do not drop the batch.
       *
       * A refused submission leaves the buffer in a state no later submission
       * can inherit: loong_batch_finish_segments() has already written this
       * attempt's end command and its pad dwords at the cursor, and pushed the
       * segment with that length.  The next draw appends *after* those bytes, so
       * the following submit writes the tail at the old length - in the middle
       * of the stream - and the command processor reads everything past the end
       * command as packets.  A state dword whose low byte is 0x80 is the
       * indirect-buffer opcode, which makes the next two dwords an address: that
       * is how a stream whose every field is valid still produces a fetch at
       * VA 0.
       *
       * Rewinding to the cursor the attempt started at makes the next append
       * overwrite those tail bytes instead of landing behind them.
       *
       * Rewinding rather than discarding is deliberate: the batch's draws were
       * never submitted, and a caller that could not drain (a CPU clear)
       * depends on them still being there.
       */
      if (receipt.acceptance != LOONG_SUBMIT_REJECTED) {
         /* A post-admission publication error (or missing observer) is not
          * a rejection. Keep accepted-or-unknown bytes immutable. The
          * acceptance_unknown latch also covers known acceptance without a
          * tracked retirement; reset health alone cannot release it. */
         ctx->lost = true;
         ctx->acceptance_unknown = true;
         loong_arg_pool_publish(ctx);
         ctx->batch_arena_count = 0;
         ctx->batch_argument_first_offset = 0;
      } else {
         ctx->batch_dwords = saved_dwords;
         ctx->batch_segment_count = saved_segments;
      }
      /* Dropping this caller observer does not retire accepted DMA. Its
       * common job/resource owner and the frozen frontend storage remain. */
      ws->fence_reference(&fence, NULL);
      return false;
   }

   /* Remember what the GPU is about to run, so the batch a fault interrupts
    * can still be dumped after the fact (loong_batch_dump_interrupted). */
   {
      struct loong_last_submit *rec = &recent[recent_next];

      rec->valid = true;
      rec->chunk_map = chunk->map;
      rec->ib_base = ctx->batch_ib_base;
      rec->ib_address = loong_batch_ib_address(ctx);
      rec->segment_count = ctx->batch_segment_count;
      rec->draws = ctx->batch_draw_count;
      /* The bytes the fault dump prints: every block this submission filled in
       * its first arena. */
      rec->argument_arena = ctx->batch_arena_count ? ctx->batch_arenas[0] : NULL;
      rec->argument_start = ctx->batch_argument_first_offset;
      rec->argument_end = ctx->batch_arena_count ? ctx->batch_arenas[0]->used : 0;
      rec->marker_last = ctx->marker_last;
      clock_gettime(CLOCK_MONOTONIC, &rec->when);
      memcpy(rec->segments, ctx->batch_segments,
             ctx->batch_segment_count * sizeof(rec->segments[0]));
      if (loong_dbg.ib_fault_dump) {
         uint32_t span = 0;

         for (unsigned i = 0; i < rec->segment_count; ++i)
            rec->crc[i] = loong_batch_seg_crc(
               loong_batch_ib_base_map(ctx) + rec->segments[i].start,
               loong_batch_segment_length(&rec->segments[i]));
         for (unsigned i = 0; i < rec->segment_count; ++i) {
            const uint32_t end = rec->segments[i].start +
                                 loong_batch_segment_length(&rec->segments[i]);
            span = MAX2(span, end);
         }
         if (span && span <= LOONG_BATCH_SEGMENT_DWORDS *
                                LOONG_BATCH_SEGMENT_MAX) {
            uint32_t *copy = realloc(rec->snapshot,
                                     (size_t)span * sizeof(uint32_t));
            if (copy) {
               memcpy(copy, loong_batch_ib_base_map(ctx),
                      (size_t)span * sizeof(uint32_t));
               rec->snapshot = copy;
               rec->snapshot_dwords = span;
            }
         }
      }
      recent_next = (recent_next + 1) % LOONG_RECENT_SUBMITS;
   }
   pending->timeline_seq =
      loong_timeline_publish(submit_dwords, ctx->batch_draw_count);

   ws->fence_reference(&ctx->last_fence, fence);

   /* Track the submission.  The arena(s) this batch's draws filled are handed
    * to the pending submission together with the ordinal they are published
    * under - that ordinal plus LOONG_ARG_GRACE is when the pool may recycle
    * them, and nothing else may. */
   /* pending->fence takes its own reference: ctx->last_fence is
    * overwritten by the next submit and must not be the fence's only
    * owner while the submission is still in flight. */
   ws->fence_reference(&pending->fence, fence);
   ws->fence_reference(&fence, NULL);
   pending->bo_count = ctx->batch_bo_count;
   memcpy(pending->bos, ctx->batch_bos,
          pending->bo_count * sizeof(pending->bos[0]));
   pending->arg_seq = loong_arg_pool_publish(ctx);
   /* Publish the screen-wide ordinal this submission retires under; the
    * pending-destroy grace is counted from it (see
    * loong_screen_drain_pending_destroy). */
   pending->screen_seq = ++loong_batch_screen(ctx)->submit_seq;
   loong_batch_screen(ctx)->last_submit_ns = os_time_get_nano();
   for (unsigned i = 0; i < ctx->batch_arena_count; ++i)
      pending->arenas[i] = ctx->batch_arenas[i];
   pending->arena_count = ctx->batch_arena_count;
   if (ctx->batch_arena_count) {
      struct loong_arg_arena *last = ctx->batch_arenas[ctx->batch_arena_count - 1];

      pending->probe_arena = last;
      pending->probe_offset = last->last_offset;
      pending->probe_size = last->last_size;
   }
   ctx->batch_arena_count = 0;
   ctx->batch_argument_first_offset = 0;
   /* Transfer the batch-held resource references to the submission:
    * they are released only when the fence signals, so GPU reads of the
    * BOs stay valid while the application can unbind/delete resources.
    * The array is heap-owned by the submission: the context batch array
    * is reused by the next batch. */
   if (ctx->batch_resource_count) {
      for (unsigned i = 0; i < ctx->batch_resource_count; ++i) {
         pending->resources[i] = ctx->batch_resources[i];
         ctx->batch_resources[i] = NULL;
      }
      pending->resource_count = ctx->batch_resource_count;
      ctx->batch_resource_count = 0;
   }

   /* Publish this submission's touches before the batch writer lists are
    * reset: a CPU access on this - or another - context must be able to see
    * them from now until the fence signals. */
   loong_batch_record_access(ctx, pending);

   /* Register the submission.  The ring slot was reserved before cs_submit()
    * (see above), so nothing from here on can fail and the ownership transfer
    * is atomic with respect to the kernel already owning the IB. */
   simple_mtx_lock(&loong_batch_screen(ctx)->context_lock);
   ctx->in_flight[(ctx->in_flight_head + ctx->in_flight_count) %
                  LOONG_MAX_IN_FLIGHT] = pending;
   ctx->in_flight_count++;
   simple_mtx_unlock(&loong_batch_screen(ctx)->context_lock);
   /* No ownership table any more: the arena's own ordinal (assigned by
    * loong_arg_pool_publish above) is the whole claim, and the pool will not
    * hand that arena out again until retired >= seq + grace. */
   if (ctx->in_flight_count > ctx->stats.in_flight_high)
      ctx->stats.in_flight_high = ctx->in_flight_count;
   /* The command memory this submission occupied is behind the bump cursor now,
    * so the next submission's pages are new ones and no question has to be asked
    * at submit time.  When the chunk has no room for another page it is sealed
    * with this submission's ordinal: the retire path (loong_ib_pool_reap) is what
    * may then hand it out again, and it does so without waiting. */
   /* MIN2, not a bare add: the segment openers already refuse to place a page
    * past the end, so the sum cannot exceed the capacity - and if it ever did,
    * clamping is the fail-closed direction, because the seal below then treats
    * the chunk as full instead of handing the next submission an offset outside
    * the mapping. */
   chunk->used =
      MIN2((uint32_t)ctx->batch_ib_base +
              align((uint32_t)ctx->batch_dwords + loong_batch_reserve(ctx),
                    LOONG_BATCH_SEGMENT_DWORDS),
           chunk->capacity);
   ctx->ib_pool.pages +=
      (chunk->used - ctx->batch_ib_base) / LOONG_BATCH_SEGMENT_DWORDS;
   ctx->ib_pool.extents += ctx->batch_segment_count;
   if (chunk->capacity - chunk->used < LOONG_BATCH_SEGMENT_DWORDS)
      loong_ib_chunk_seal(ctx, chunk, pending->arg_seq);
   /* The next batch gets audited again: it starts with a full record, and the
    * block it establishes is what every later delta in that batch relies on. */
   ctx->stats.audit_batch_done = false;
   ctx->stats.submissions++;
   /* Positive control for the marker: a writeback packet that the command
    * processor ignores looks exactly like one it executed, and only the value
    * read back tells them apart.  One line per 1024 submissions is enough to
    * see it advance (and to see it stand still when the pipeline stalls). */
   if (loong_batch_marking(ctx) && (ctx->stats.submissions & 0x3ff) == 0)
      fprintf(stderr,
              "loong: draw marker %08x after %llu submissions"
              " (last batch: %u draws)\n",
              *(volatile const uint32_t *)ctx->marker_map,
              (unsigned long long)ctx->stats.submissions,
              ctx->batch_draw_count);
   /* Release the resources whose last reference just became the submission
    * being handed to the kernel.  Their fence is what protects them now,
    * so a parked resource that this submission does not name is free - and
    * draining here, once per submission, is what keeps the parked list from
    * holding the upload ring's buffers for the whole run (see
    * loong_screen_drain_pending_destroy). */
   loong_screen_drain_pending_destroy(loong_screen(ctx->base.screen));
   if ((unsigned)ctx->flush_site < LOONG_FLUSH_SITE_COUNT)
      ctx->stats.flush_site[ctx->flush_site]++;
   if (ctx->batch_draw_count > ctx->stats.batch_draws_max)
      ctx->stats.batch_draws_max = ctx->batch_draw_count;
   /* The submission takes the batch's records with it, so the next record
    * cannot be a delta: nothing in the command processor is known any more
    * (loong_cmd.h, "synced"). */
   loong_cmd_state_unsync(&ctx->draw_state);
   ctx->batch_bpipe = false;
   ctx->batch_dwords = 0;
   ctx->batch_segment_count = 0;
   ctx->batch_segment_start = 0;
   ctx->batch_segment_preamble = false;
   ctx->batch_draw_count = 0;
   loong_batch_bo_list_clear(ctx);
   ctx->batch_border_preamble = false;
   ctx->batch_texture_binding_matches = true;
   for (unsigned i = 0; i < ctx->batch_render_target_count; ++i)
      pipe_resource_reference(&ctx->batch_render_targets[i], NULL);
   ctx->batch_render_target_count = 0;
   for (unsigned i = 0; i < ctx->batch_shader_write_count; ++i)
      pipe_resource_reference(&ctx->batch_shader_writes[i], NULL);
   ctx->batch_shader_write_count = 0;
   loong_batch_clear_texture_binding(ctx);
   if (wait) {
      if (!loong_pending_wait(ctx, pending)) {
         /* Leave it in flight; recovery handles it. */
         return false;
      }
      /* The submission was waited on synchronously: remove it from the
       * in-flight ring now (its IB slot is free and its arenas have retired). */
      simple_mtx_lock(&loong_batch_screen(ctx)->context_lock);
      for (unsigned i = 0; i < ctx->in_flight_count; ++i) {
         if (ctx->in_flight[(ctx->in_flight_head + i) %
                            LOONG_MAX_IN_FLIGHT] == pending) {
            ctx->in_flight[(ctx->in_flight_head + i) %
                           LOONG_MAX_IN_FLIGHT] = NULL;
            for (unsigned j = i + 1; j < ctx->in_flight_count; ++j) {
               ctx->in_flight[(ctx->in_flight_head + j - 1) %
                              LOONG_MAX_IN_FLIGHT] =
                  ctx->in_flight[(ctx->in_flight_head + j) %
                                 LOONG_MAX_IN_FLIGHT];
            }
            ctx->in_flight_count--;
            break;
         }
      }
      simple_mtx_unlock(&loong_batch_screen(ctx)->context_lock);
      loong_batch_submission_retired(ctx, pending->arg_seq);
      loong_pending_free(ctx, pending);
   }
   loong_batch_reap(ctx);
   return true;
}

bool
loong_batch_flush(struct loong_context *ctx)
{
   return loong_batch_flush_site(ctx, LOONG_FLUSH_SITE_OTHER);
}

bool
loong_batch_submit_empty(struct loong_context *ctx)
{
   /* The end command alone is a complete command stream: the processor parses
    * it and stops, so the submission has no side effects beyond producing the
    * fence the caller asked for. */
   static const uint32_t empty_ib[] = { UINT32_C(0xf05) };
   return loong_batch_sync_submit(ctx, empty_ib, ARRAY_SIZE(empty_ib));
}

bool
loong_batch_flush_site(struct loong_context *ctx, enum loong_flush_site site)
{
   ctx->flush_site = site;
   return loong_batch_submit_current(ctx, false);
}

bool
loong_batch_flush_sync(struct loong_context *ctx)
{
   return loong_batch_submit_current(ctx, true);
}

bool
loong_batch_wait_all(struct loong_context *ctx)
{
   while (ctx->in_flight_count) {
      struct loong_pending_submission *pending =
         ctx->in_flight[ctx->in_flight_head];
      if (!loong_pending_wait(ctx, pending))
         return false;
      loong_batch_pop_in_flight(ctx);
      loong_batch_submission_retired(ctx, pending->arg_seq);
      loong_pending_free(ctx, pending);
   }
   /* Nothing is executing any more; if the pending batch is also empty then
    * no draw can still reference a buffer the application deleted, so the
    * resources parked by loong_resource_destroy() can be freed now. */
   if (!loong_batch_has_pending(ctx))
      loong_screen_drain_pending_destroy(loong_screen(ctx->base.screen));
   return true;
}

bool
loong_batch_wait_bo(struct loong_context *ctx, struct loong_bo *bo)
{
   if (!ctx || !bo)
      return true;

   /* Wait for the NEWEST in-flight submission that references the BO, not
    * the oldest: submissions on this context are chained in submission order,
    * so the newest one's fence subsumes every older reference while later
    * submissions that do not touch the BO stay asynchronous.  Waiting for the
    * oldest and returning leaves a newer reader free to touch the BO while
    * the caller has been told it is idle. */
   struct loong_pending_submission *newest = NULL;
   for (unsigned i = 0; i < ctx->in_flight_count; ++i) {
      struct loong_pending_submission *pending =
         ctx->in_flight[(ctx->in_flight_head + i) % LOONG_MAX_IN_FLIGHT];
      for (unsigned j = 0; j < pending->bo_count; ++j) {
         if (pending->bos[j] == bo) {
            newest = pending;
            break;
         }
      }
   }
   if (!newest)
      return true;
   if (!loong_pending_wait(ctx, newest))
      return false;
   /* The ordered prefix up to and including `newest` is now reclaimable. */
   loong_batch_reap(ctx);
   return true;
}

/* Does the accumulated (not yet submitted) batch reference this BO?  The
 * batch's BO list already covers every resource a batched draw reads or
 * writes (render targets, depth, vertex/index, textures, UBO/SSBO), so one
 * scan answers both "would this draw see the CPU write" and "could this
 * draw's write be seen by a CPU read".
 *
 * The list is a flat array: its scan depth is bounded by LOONG_BATCH_MAX_BOS
 * and the dedup at insertion keeps it short, so a hash would have to preserve
 * both the insertion order of ctx->batch_bos[] (the kernel's BO list bytes)
 * and the fail-closed insert, for no gain. */
bool
loong_batch_pending_references_bo(struct loong_context *ctx, struct loong_bo *bo)
{
   if (!ctx || !bo)
      return false;
   for (unsigned i = 0; i < ctx->batch_bo_count; ++i) {
      if (ctx->batch_bos[i] == bo)
         return true;
   }
   for (unsigned i = 0; i < ctx->batch_resource_count; ++i) {
      if (loong_resource(ctx->batch_resources[i])->bo == bo)
         return true;
   }
   for (unsigned i = 0; i < ctx->batch_render_target_count; ++i) {
      if (loong_resource(ctx->batch_render_targets[i])->bo == bo)
         return true;
   }
   return false;
}

/* Insert the wait at its API position. A private zero-IB job has no command
 * storage to recycle, and common retains all exact input/completion objects.
 * Each wait joins the previous queue point and one external fence, so repeated
 * waits do not overwrite one another or require an unbounded frontend list. */
bool
loong_batch_server_sync(struct loong_context *ctx, struct loong_fence *input)
{
   if (!ctx || !input || ctx->lost || ctx->acceptance_unknown ||
       loong_context_failed(ctx)) return false;
   if (loong_batch_has_pending(ctx) && !loong_batch_flush(ctx)) return false;
   struct loong_winsys *ws = loong_batch_ws(ctx);
   struct loong_bo_list *empty = NULL;
   int ret = ws->bo_list_create(ws, 0, NULL, NULL, &empty);
   if (ret || !empty) return false;
   struct loong_fence *dependencies[2];
   unsigned count = 0;
   if (ctx->last_fence) dependencies[count++] = ctx->last_fence;
   dependencies[count++] = input;
   struct loong_submit_receipt receipt = {0};
   struct loong_cs_submit submit = {
      .receipt = &receipt, .ip_type = LOONG_CS_IP_GFX, .resources = empty,
      .dependencies = dependencies, .dependency_count = count,
   };
   struct loong_fence *fence = NULL;
   ret = ws->cs_submit(ctx->cs, &submit, &fence);
   ws->bo_list_destroy(empty);
   if (ret || !fence) {
      if (receipt.acceptance != LOONG_SUBMIT_REJECTED) {
         ctx->lost = true;
         ctx->acceptance_unknown = true;
      }
      ws->fence_reference(&fence, NULL);
      return false;
   }
   ws->fence_reference(&ctx->last_fence, fence);
   /* Keep the last wait independently of later draws: a CPU operation on an
    * unrelated BO must also respect this API ordering point. */
   ws->fence_reference(&ctx->server_fence, fence);
   ws->fence_reference(&fence, NULL);
   return true;
}

bool
loong_batch_wait_server_sync(struct loong_context *ctx, uint64_t timeout_ns)
{
   if (!ctx || ctx->lost || ctx->acceptance_unknown || loong_context_failed(ctx))
      return false;
   if (!ctx->server_fence) return true;
   struct loong_winsys *ws = loong_batch_ws(ctx);
   struct loong_result result = {0};
   int ret = ws->fence_query(ctx->server_fence, timeout_ns, &result);
   if (!ret && !result.error &&
       (result.state == LOONG_RESULT_SUCCESS || result.state == LOONG_RESULT_EXTERNAL_DONE)) {
      /* Dependency satisfaction does not reclaim a submitted BO. Those
       * owners still require their own exact retirement proof. */
      ws->fence_reference(&ctx->server_fence, NULL);
      return true;
   }
   if ((!ret && result.state == LOONG_RESULT_PENDING) ||
       ret == -ETIME || ret == -ETIMEDOUT) {
      if (!timeout_ns) return false;
      ret = -ETIMEDOUT;
   }
   ctx->lost = true;
   loong_context_latch_error(ctx, ret ? ret : result.error ? result.error : -EIO,
                             "CPU access: server wait");
   return false;
}

/* Bring the GPU work that can touch this BO to completion before the CPU
 * accesses its storage.  Only the accumulated batch that references the BO is
 * submitted, and only the in-flight submissions that reference it are waited
 * for - not the whole context queue.  Returns false when that cannot be made
 * safe (submit failure or a fence that did not retire); callers must then
 * refuse the CPU access. */
bool
loong_batch_sync_bo_for_cpu_access(struct loong_context *ctx, struct loong_bo *bo,
                                   enum loong_cpu_access access)
{
   if (!ctx || !bo)
      return true;
   if (!loong_batch_wait_server_sync(ctx, LOONG_BATCH_TIMEOUT_NS))
      return false;

   /* A CPU read only has to drain queued work that may write the storage: a
    * GPU reader leaves the bytes it wants intact.  A CPU write - including a
    * write over discarded contents - conflicts with every queued reference.
    * Discarding (PIPE_MAP_DISCARD_RANGE / GL_MAP_INVALIDATE_*) is the
    * caller's promise not to *read* the old bytes, so it removes the
    * read-back of those bytes, not the ordering: a draw that is still reading
    * the same range must finish before the CPU overwrites it, otherwise that
    * draw consumes the new data.  A VBO slot remapped with
    * GL_MAP_INVALIDATE_RANGE_BIT and drawn from repeatedly is exactly that
    * shape: with readers skipped, the draws read the next iteration's
    * vertices. */
   const bool writers_only = access == LOONG_CPU_ACCESS_READ;
   {
      /* LOONG_DBG_BOSYNC=1: why a CPU access did or did not drain.  A read
       * that skips the pending batch because nobody is recorded as *writing*
       * the BO reads uninitialised memory. */
      static int trace = -1;

      if (trace < 0)
         trace = getenv("LOONG_DBG_BOSYNC") != NULL;
      if (trace && writers_only) {
         const bool pending = loong_batch_has_pending(ctx);

         fprintf(stderr,
                 "loong: bosync bo=%p read pending=%d writes=%d refs=%d\n",
                 (void *)bo, pending ? 1 : 0,
                 (pending && loong_batch_pending_writes_bo(ctx, bo)) ? 1 : 0,
                 (pending && loong_batch_pending_references_bo(ctx, bo)) ? 1 : 0);
      }
   }
   if (loong_batch_has_pending(ctx)) {
      const bool drain =
         writers_only ? loong_batch_pending_writes_bo(ctx, bo)
                      : loong_batch_pending_references_bo(ctx, bo);
      if (drain && !loong_batch_flush(ctx))
         return false;
   }

   struct loong_bo_access_result result;
   int ret = loong_screen_bo_access_wait(loong_screen(ctx->base.screen), bo,
                                         ctx, writers_only,
                                         LOONG_BATCH_TIMEOUT_NS, &result);
   /* Account the attempt whether or not it succeeded: the counter answers
    * "did this access have to drain GPU work", not "did the GPU answer". */
   if (result.waited)
      ctx->stats.cpu_map_waits++;
   else
      ctx->stats.cpu_map_unrelated++;
   ctx->stats.bo_access_cross_ctx += result.cross_context;
   ctx->stats.bo_access_read_skips += result.read_skips;
   if (ret < 0) {
      /* Same quarantine contract as a failed submission fence: the storage is
       * still GPU-owned, so the caller must not hand it to the CPU. */
      ctx->lost = true;
      loong_loge("BO access fence failed (%d waited, %u cross-context)",
                 ret, result.cross_context);
      return false;
   }
   return true;
}

/* Take @pages contiguous pages of command memory and report where they are.
 *
 * The stand-alone path needs this because its buffer is not a segment: its
 * length is whatever the query/xfb packets made it, so it takes as many pages
 * as it covers.  A chunk that cannot hold them is sealed with the newest
 * published ordinal - every submission that wrote into it is at or before that
 * one, so the seal is exactly as strong as the writes it protects - and
 * another chunk answers.
 *
 * Nothing here waits: the pages are bump-allocated and never rewritten.
 *
 * Returns NULL only when no chunk could be made available. */
static uint32_t *
loong_ib_take_pages(struct loong_context *ctx, uint32_t pages, uint64_t *address)
{
   struct loong_ib_pool *pool = &ctx->ib_pool;
   struct loong_ib_chunk *chunk = pool->current;
   const uint32_t span = pages * LOONG_BATCH_SEGMENT_DWORDS;

   if (chunk && chunk->used + span > chunk->capacity) {
      loong_ib_chunk_seal(ctx, chunk, ctx->arg_pool.sequence);
      chunk = NULL;
   }
   if (!chunk) {
      chunk = loong_ib_pool_take(ctx);
      if (!chunk)
         return NULL;
      pool->current = chunk;
   }
   uint32_t *map = chunk->map + chunk->used;
   *address = chunk->address + (uint64_t)chunk->used * sizeof(uint32_t);
   chunk->used += span;
   pool->pages += pages;
   return map;
}

/* Submit a variable-length IB (query/xfb packets extend the state block
 * past the 528-dword envelope, so it cannot join the compact batch) as
 * its own submission and wait for the fence.  The caller's batch cursors
 * are untouched: the argument block was allocated by loong_batch_alloc_argument
 * before the IB was built, and the synchronous path publishes the batch's arenas
 * exactly like the async path, so nothing is recycled before the grace has run.
 * The buffer itself comes from the same bump arena the batch uses and is never
 * rewritten, so it needs no cache and no ownership test. */
static bool
loong_batch_sync_submit_common(struct loong_context *ctx, const uint32_t *ib,
                               size_t ib_dwords, bool drain_first)
{
   if (ctx->lost || ctx->acceptance_unknown || loong_context_failed(ctx) || !ib || !ib_dwords ||
       ib_dwords > UINT32_MAX / sizeof(uint32_t)) return false;
   if (!loong_uploads_seal(ctx)) return false;
   struct loong_winsys *ws = loong_batch_ws(ctx);

   /* This is a submission of its own, so anything the caller accumulated goes
    * first: submitting the standalone buffer ahead of the batch's draws would
    * reorder the caller's work. */
   if (ctx->batch_dwords &&
       !loong_batch_flush_site(ctx, LOONG_FLUSH_SITE_DRAW_SYNC))
      return false;

   /* drain_first: the buffer about to be submitted contains an occlusion
    * counter reset (0x0d) and the counter is an asynchronous, device-global
    * accumulator.  Ring ordering places the reset packet after the earlier
    * submissions, but not after their fragments have reached the counter's
    * pipeline stage: fragments still in flight from a submission queued before
    * this one retire *after* the reset and are added to the bracket that was
    * just opened.  A clear submitted a couple of submissions earlier therefore
    * lands inside the bracket and makes the predicate report a target that was
    * entirely scissored away.  Retiring the earlier submissions before the
    * reset is what makes the count exact. */
   if (drain_first && getenv("LOONG_DUMP_QUERY"))
      fprintf(stderr, "loong: query reset drain: in_flight=%u pending=%d\n",
              ctx->in_flight_count, ctx->batch_dwords ? 1 : 0);
   if (drain_first && !loong_batch_wait_all(ctx))
      return false;

   /* The command processor fetches past the declared end of a buffer, and the
    * page behind this one must be mapped (see loong_shader_upload.c).  A page
    * boundary is therefore the allocation unit, and the chunk always keeps one
    * spare page behind its last usable one. */
   const uint32_t pages = (uint32_t)((ib_dwords + LOONG_BATCH_SEGMENT_DWORDS - 1) /
                                     LOONG_BATCH_SEGMENT_DWORDS);
   if (pages > LOONG_IB_CHUNK_PAGES)
      return false;
   uint64_t ib_address = 0;
   uint32_t *ib_map = loong_ib_take_pages(ctx, pages, &ib_address);
   if (!ib_map)
      return false;
   struct loong_ib_chunk *chunk = ctx->ib_pool.current;
   ctx->stats.standalone_ib_allocs++;
   loong_bo_alloc_trace_used("ib-sync", (uint64_t)ib_dwords * sizeof(uint32_t),
                             (uint64_t)pages * LOONG_BATCH_SEGMENT_DWORDS * 4,
                             chunk->bo);

   /* The buffer goes straight into the pages just taken: nothing rewrites them,
    * and the submission below is the only thing that reads them. */
   struct loong_bo *ib_bo = chunk->bo;
   int ret = 0;
   memcpy(ib_map, ib, ib_dwords * sizeof(uint32_t));

   /* The residency list is the batch's (draw resources were added before
    * the synchronous branch); append the chunk's BO - the kernel installs the
    * access gate on the BOs of this submission's list, and that gate is what
    * orders the GEM close and the page-table teardown after the command
    * processor's last fetch. */
   if (!loong_batch_add_bo(ctx, ib_bo)) {
      ret = -ENOSPC;
      goto fail;
   }
   /* Same persistent-list reuse as the async path. */
   struct loong_bo_list *resources = ctx->batch_bo_list;
   if (resources) {
      ret = ws->bo_list_update(resources, ctx->batch_bo_count,
                               ctx->batch_bos, NULL);
      if (ret) {
         ret = ret ? ret : -EIO;
         goto fail;
      }
   } else {
      ret = ws->bo_list_create(ws, ctx->batch_bo_count, ctx->batch_bos,
                               NULL, &ctx->batch_bo_list);
      if (ret || !ctx->batch_bo_list) {
         ret = ret ? ret : -EIO;
         goto fail;
      }
      resources = ctx->batch_bo_list;
   }
   struct loong_fence *dependency = ctx->last_fence;
   struct loong_fence *fence = NULL;
   struct loong_submit_receipt receipt = {0};
   const struct loong_cs_submit submit = {
      .receipt = &receipt,
      .ib_address = ib_address,
      .ib_size = ib_dwords * sizeof(uint32_t),
      .ip_type = LOONG_CS_IP_GFX,
      .resources = resources,
      .dependencies = dependency ? &dependency : NULL,
      .dependency_count = dependency ? 1 : 0,
   };
   /* Same diagnostic as the batched submit above: the exact BO set this
    * standalone submission hands the kernel, so the one question a fault
    * raises - "was the BO the GPU faulted on ever part of a submission's
    * residency list?" - is answerable for the synchronous path too (it is
    * the path every tight-stride expansion and query/xfb draw takes). */
   if (loong_dbg.trace_submit) {
      {
         fprintf(stderr,
                 "loong: SUBMIT standalone ib=%llx dwords=%llu bo_count=%u:",
                 (unsigned long long)ib_address,
                 (unsigned long long)ib_dwords, ctx->batch_bo_count);
         for (unsigned i = 0; i < ctx->batch_bo_count; ++i)
            fprintf(stderr, " %p", (void *)ctx->batch_bos[i]);
         fprintf(stderr, "\n");
      }
   }

   /* Same ordering requirement as the batched submit above: the standalone
    * IB and the argument block were written through a WC mapping. */
   __sync_synchronize();
   ret = ws->cs_submit(ctx->cs, &submit, &fence);
   if (ret || !fence) {
      if (receipt.acceptance != LOONG_SUBMIT_REJECTED) {
         ctx->lost = true;
         ctx->acceptance_unknown = true;
         /* Preserve every reference and the exact bytes. A reset flag does
          * not resolve an ioctl whose acceptance is unknown. */
         loong_arg_pool_publish(ctx);
         ws->fence_reference(&fence, NULL);
         return false;
      }
      ret = ret ? ret : -EIO;
      /* A definite prepare rejection can unwind unpublished storage. */
      goto fail;
   }
   /* The arenas this submission filled are published now - not when its fence
    * signals - so the grace counts from the same ordinal the submission got.
    * The standalone IB is not built by loong_batch_append(), so the block the
    * caller wrote is registered here. */
   loong_arg_register_block(ctx);
   const uint64_t arg_seq = loong_arg_pool_publish(ctx);
   ctx->batch_arena_count = 0;
   ctx->batch_argument_first_offset = 0;
   ws->fence_reference(&ctx->last_fence, fence);

   bool signaled = false;
   ret = loong_batch_wait_reclaim(ctx, fence, &signaled);
   ws->fence_reference(&fence, NULL);
   ctx->stats.submissions++;
   if (ret) {
      uint32_t reset_state = 0, hangs = 0;
      /* The fence did not retire, so the GPU may still be executing the IB.
       * Nothing is unmapped or destroyed here: the pages this buffer took stay
       * behind the chunk's bump cursor and the chunk itself is only released by
       * loong_batch_fini(), whose lost-context arm leaks it on purpose.  A
       * cleared translation under a command stream the engine may still be
       * walking would kill the device. */
      ctx->lost = true;
      if (!ws->cs_context_query_reset(ctx->cs, &reset_state, &hangs) &&
          (reset_state || hangs))
         ctx->reset_observed = true;
      loong_loge("standalone fence failed (%d, signaled=%d, reset=%u/%u)",
                 ret, signaled, reset_state, hangs);
      return false;
   }
   /* The standalone submission consumed the residency list; the next batch
    * must start fresh.  It carries the caller's variable-length IB instead of
    * a batch block, so only the submission count moves: the average
    * draws/submit stays derived from the appended blocks over all
    * submissions. */
   ctx->batch_draw_count = 0;
   loong_batch_bo_list_clear(ctx);
   ctx->batch_border_preamble = false;
   ctx->batch_texture_binding_matches = true;
   for (unsigned i = 0; i < ctx->batch_resource_count; ++i)
      pipe_resource_reference(&ctx->batch_resources[i], NULL);
   ctx->batch_resource_count = 0;
   for (unsigned i = 0; i < ctx->batch_render_target_count; ++i)
      pipe_resource_reference(&ctx->batch_render_targets[i], NULL);
   ctx->batch_render_target_count = 0;
   for (unsigned i = 0; i < ctx->batch_shader_write_count; ++i)
      pipe_resource_reference(&ctx->batch_shader_writes[i], NULL);
   ctx->batch_shader_write_count = 0;
   loong_batch_clear_texture_binding(ctx);
   /* The pages this buffer took are behind the arena's cursor, so the next
    * submission - batched or stand-alone - starts behind them.  If that leaves
    * less than a page in the chunk, the chunk is sealed here, now that the
    * ordinal this submission was published under is known. */
   if (chunk->capacity - chunk->used < LOONG_BATCH_SEGMENT_DWORDS)
      loong_ib_chunk_seal(ctx, chunk, arg_seq);
   /* The fence signaled, so the argument arenas are one retirement further on;
    * the chunk's recycle is decided by the same ordinal. */
   loong_batch_submission_retired(ctx, arg_seq);
   loong_batch_reap(ctx);
   return true;

fail:
   /* Nothing was submitted: the blocks the batch built are dead bytes. */
   loong_arg_release_batch(ctx);
   loong_batch_bo_list_clear(ctx);
   ctx->batch_border_preamble = false;
   ctx->batch_texture_binding_matches = true;
   for (unsigned i = 0; i < ctx->batch_resource_count; ++i)
      pipe_resource_reference(&ctx->batch_resources[i], NULL);
   ctx->batch_resource_count = 0;
   for (unsigned i = 0; i < ctx->batch_render_target_count; ++i)
      pipe_resource_reference(&ctx->batch_render_targets[i], NULL);
   ctx->batch_render_target_count = 0;
   for (unsigned i = 0; i < ctx->batch_shader_write_count; ++i)
      pipe_resource_reference(&ctx->batch_shader_writes[i], NULL);
   ctx->batch_shader_write_count = 0;
   loong_batch_clear_texture_binding(ctx);
   return false;
}

bool
loong_batch_sync_submit(struct loong_context *ctx, const uint32_t *ib,
                        size_t ib_dwords)
{
   return loong_batch_sync_submit_common(ctx, ib, ib_dwords, false);
}

bool
loong_batch_sync_submit_reset(struct loong_context *ctx, const uint32_t *ib,
                              size_t ib_dwords)
{
   return loong_batch_sync_submit_common(ctx, ib, ib_dwords, true);
}
