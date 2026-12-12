/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_BATCH_H
#define LOONG_BATCH_H

/* enum loong_flush_site lives with the context: every flush path names
 * itself so a submission can be attributed to the call site that caused it. */
#include "loong_context.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct loong_context;
struct loong_screen;
struct pipe_context;
struct pipe_resource;
struct loong_bo;

/* Batch command submission.
 *
 * Draws append full-state command blocks into a shared, persistently
 * mapped IB BO.  A batch flush submits the accumulated IB as one
 * cs_submit and returns without waiting for the GPU; the submission is
 * reaped (its IB slot freed, its argument regions released) only after
 * its fence signals.  Several IB BOs rotate so the CPU can build the
 * next batch while the GPU executes the previous one.
 *
 * Draws that require synchronous completion (queries, transform
 * feedback, user uploads) call loong_batch_flush_sync: the accumulated
 * batch is submitted, a standalone single-draw submission is made, and
 * the driver waits on it before returning.
 */

bool loong_batch_init(struct loong_context *ctx);
void loong_batch_fini(struct loong_context *ctx);

/* Argument arenas.  The pool is created once per context and owns every
 * arena BO; it decides when one may be filled again (retired + LOONG_ARG_GRACE
 * submissions, never a byte or draw count) and grows instead of waiting when
 * it has none free. */

/* How many free arenas the pool keeps.  More than one so that a submission
 * boundary does not immediately have to create an arena (a create is a BO, a
 * VA, a map and a clear), few enough that a burst's slack does not stay
 * resident: the pool is grow-only while the workload needs it, and this is
 * what gives the memory back when it does not. */
#define LOONG_ARG_FREE_TARGET 2
/* Retired submissions between two free-list trims.  Trimming on every reap
 * would create and destroy an arena per submission. */
#define LOONG_ARG_TRIM_INTERVAL 512
/* How much slack above the target the free list may hold before it is trimmed
 * as well, and the minimum distance between two such trims.  Without the
 * ceiling the free list grows to whatever the last burst left behind between
 * two periodic trims; without the minimum a busy scene trims on nearly every
 * reap. */
#define LOONG_ARG_FREE_SLACK 2
#define LOONG_ARG_TRIM_MIN_INTERVAL 64
bool loong_arg_pool_init(struct loong_context *ctx);
void loong_arg_pool_fini(struct loong_context *ctx);
/* Bytes one draw's block can occupy for the given stage mix: the whole layout
 * with a geometry stage, the end of the vertex storage table without one. */
uint64_t loong_arg_block_extent(bool gs_bound);
/* Publish the pending submission: its arenas take the new ordinal and the next
 * draw starts a new arena.  Returns that ordinal. */
uint64_t loong_arg_pool_publish(struct loong_context *ctx);
/* Record that submission @seq retired, then recycle every arena whose grace has
 * run.  The only writer of the pool's clock. */
void loong_arg_pool_retired(struct loong_context *ctx, uint64_t seq);
/* Recycle what the grace allows (called from the reap path; idempotent). */
void loong_arg_pool_reap(struct loong_context *ctx);
/* Print the pool's counters. */
void loong_arg_pool_report(struct loong_context *ctx, const char *why);

/* Reserve the current draw's argument block.  Its offset inside the current
 * arena lands in ctx->current_argument_offset and its device address in
 * ctx->argument_base.  Returns false only when the pool cannot provide an arena
 * (allocation failure, or the LOONG_ARG_ARENAS debugging ceiling): the caller
 * must abandon the draw.  There is no wait path - an arena handed out here is
 * provably unreferenced by any submission. */
bool loong_batch_alloc_argument(struct loong_context *ctx);

/* Tell the pool how much of the reservation the draw actually wrote, so the
 * next block starts right behind it.  Call once, after the arguments are
 * written. */
void loong_batch_argument_used(struct loong_context *ctx, uint64_t bytes);

/* Attach the block the draw wrote to the submission being built.  Called when
 * the block's IB is appended (loong_batch_append) or when the synchronous path
 * takes it (loong_batch_sync_submit), never at reservation time: a draw that
 * fills the batch reserves its block before the cut, and those bytes belong to
 * the next submission. */
void loong_arg_register_block(struct loong_context *ctx);

/* Fill one arena's reachable descriptor slots with the null-buffer
 * descriptor so a slot no draw packed names a mapped page instead of VA 0.
 * Called when an arena is created (a later arena) and from loong_draw_init
 * (the first one, once the null buffer exists). */
void loong_arg_fill_padding(struct loong_context *ctx,
                            struct loong_arg_arena *arena);

/* Whether the pool still owns @arena.  Recorded arena pointers are
 * identifiers, not references: a trim can destroy a free arena in between, so
 * every consumer asks here before dereferencing one. */
bool loong_arg_pool_owns(const struct loong_context *ctx,
                         const struct loong_arg_arena *arena);

/* Append one already-built full-state IB (ib[0..ib_dwords)) to the batch.
 * The IB must be a complete self-contained 528-dword state block; it may
 * carry the 6-dword border-table preamble when ib_has_border_preamble is
 * true (only the first block of the context's first batch can).  Returns
 * false when the batch cannot hold the block (caller must flush first).
 *
 * Block geometry: every block is written as its full 528-dword envelope at
 * the compact cursor, but the cursor advances only
 * LOONG_BATCH_STATE_DWORDS (516) per state, so the next block's header
 * overwrites this block's 0xf05 end word.  The final block's end word plus
 * 11 pad dwords are restored by loong_batch_flush's ib_size; a length
 * without the restored tail wedges the GFX ring. */
bool loong_batch_append(struct loong_context *ctx, const uint32_t *ib,
                        size_t ib_dwords, bool ib_has_border_preamble);

/* The CPU mapping at the pending submission's base page, NULL when no
 * submission is open.  Every offset the batch records (segment starts, the open
 * cursor) is relative to it: the command memory comes from a bump arena, so a
 * submission may start anywhere inside a chunk. */
uint32_t *loong_batch_ib_base_map(struct loong_context *ctx);

/* Add a BO to the batch residency list (long-lived BOs only: the command memory
 * chunk, argument BO, border table, shader uploads).  The batch does not take a
 * reference; the owner must outlive the batch. */
bool loong_batch_add_bo(struct loong_context *ctx, struct loong_bo *bo);

/* Add a pipe resource's BO to the batch residency list, taking a
 * pipe_resource reference so the resource (and its BO) survives until
 * the batch is submitted.  One reference per distinct resource. */
bool loong_batch_add_resource(struct loong_context *ctx,
                              struct pipe_resource *res);
/* Mark a resource as potentially written by a shader in this batch (storage
 * buffers / atomics) for the resource access tracker. */
bool loong_batch_add_shader_write(struct loong_context *ctx,
                                  struct pipe_resource *res);

/* Whether the pending batch or an in-flight submission still references this
 * BO.  loong_resource_destroy() uses it to submit a batch that still points at
 * a resource the application is dropping. */
bool loong_batch_bo_referenced(struct loong_context *ctx, struct loong_bo *bo);

/* Submit the accumulated batch without waiting (async). */
bool loong_batch_flush(struct loong_context *ctx);
bool loong_batch_bpipe(struct loong_context *ctx, struct pipe_resource *dst,
                       struct pipe_resource *src, const uint32_t *packet,
                       unsigned dwords);
/* Flush and record why, so loong_batch_stats can attribute every submission
 * to the call site that caused it. */
bool loong_batch_flush_site(struct loong_context *ctx,
                            enum loong_flush_site site);

/* Submit the accumulated batch and wait for its fence (sync). */
bool loong_batch_flush_sync(struct loong_context *ctx);

/* Ordered server wait: no payload and no CPU wait. The exact barrier is
 * retained for subsequent CPU operations even after a draw consumes it. */
bool loong_batch_server_sync(struct loong_context *ctx, struct loong_fence *input);
/* A zero timeout is a nonblocking probe; pending is not context loss. */
bool loong_batch_wait_server_sync(struct loong_context *ctx, uint64_t timeout_ns);

/* Submit a one-end-command IB so the caller gets a real, already signalled
 * fence.  A flush with nothing accumulated has no submission to return, and
 * pipe_context::flush must still hand a fence back: EGL's dri_create_fence
 * turns a NULL fence into EGL_BAD_ALLOC. */
bool loong_batch_submit_empty(struct loong_context *ctx);

/* Submit a variable-length IB (its state block extended by query/xfb
 * packets, so it cannot join the compact batch) standalone and wait. */
bool loong_batch_sync_submit(struct loong_context *ctx, const uint32_t *ib,
                             size_t ib_dwords);

/* Same submission, but the earlier work is retired before the buffer is
 * handed to the kernel.  Required whenever the buffer carries a query reset
 * packet (0x0d): the occlusion counter is an asynchronous device-global
 * accumulator, so fragments from a submission that is still in flight land
 * after the reset and are counted into the bracket it just opened. */
bool loong_batch_sync_submit_reset(struct loong_context *ctx, const uint32_t *ib,
                                   size_t ib_dwords);

/* Wait for all in-flight submissions (glFinish / context destroy). */
bool loong_batch_wait_all(struct loong_context *ctx);

/* Wait for the newest in-flight submission that references @bo.  Submission
 * fences are chained in order, so that wait subsumes every older reference
 * while later unrelated submissions stay asynchronous. */
bool loong_batch_wait_bo(struct loong_context *ctx, struct loong_bo *bo);

/* Does the accumulated (unsubmitted) batch reference this BO? */
bool loong_batch_pending_references_bo(struct loong_context *ctx,
                                       struct loong_bo *bo);

/* Direction of the CPU access a drain is being prepared for.  A read only
 * conflicts with GPU writers.  A write conflicts with readers too: the CPU
 * would tear data the GPU is still consuming.  Discarding
 * (PIPE_MAP_DISCARD_WHOLE_RESOURCE / DISCARD_RANGE / GL_MAP_INVALIDATE_*) is
 * the caller's promise not to read the old contents, so it removes the
 * read-back of those bytes from the map path - it does not remove the
 * ordering.  A pending GPU reader of the range still has to finish before the
 * CPU overwrites it, and a pending GPU writer still races the CPU, so a
 * discard write drains exactly like a plain write.  The stall-free discard is
 * the whole-resource rename below (a fresh BO for the CPU while in-flight
 * commands keep the old one). */
enum loong_cpu_access {
   LOONG_CPU_ACCESS_READ = 0,
   LOONG_CPU_ACCESS_WRITE,
   LOONG_CPU_ACCESS_DISCARD_WRITE,
};

/* Make the storage of @bo safe for CPU access: submit the accumulated batch
 * when it conflicts with the access, then wait for the submissions - on this
 * or any other context of the screen - that conflict with it, instead of the
 * whole context queue.  The wait set comes from the screen-wide access tracker
 * (loong_screen_bo_access_wait): a read waits GPU writers only, a write waits
 * every recorded reference.  Returns false when that cannot be made safe
 * (submit failure or a fence that did not retire), in which case the caller
 * must refuse the CPU access. */
bool loong_batch_sync_bo_for_cpu_access(struct loong_context *ctx,
                                        struct loong_bo *bo,
                                        enum loong_cpu_access access);
/* Whether the accumulated batch may write @bo (see
 * loong_batch_record_access). */
bool loong_batch_pending_writes_bo(struct loong_context *ctx,
                                   struct loong_bo *bo);

/* Reap in-flight submissions whose fence has signaled (call frequently
 * from draw_vbo; never blocks). */
void loong_batch_reap(struct loong_context *ctx);

/* Whether nothing this screen submitted can still be executing: every in-flight
 * fence has signalled and the last submission is older than the quiet period.
 * The parked-import release uses it because an idle client cannot count
 * submissions (see loong_screen.last_submit_ns). */
bool loong_batch_screen_drained(struct loong_screen *screen);

/* Drop the current (unsubmitted) batch contents. */
void loong_batch_discard(struct loong_context *ctx);

/* Split queued attachment writes from a dependent draw reading the same BO,
 * allowing the kernel's inter-submission BO dependency to order the accesses.
 */
bool loong_batch_flush_render_dependency(struct loong_context *ctx,
                                         struct pipe_resource *resource,
                                         enum loong_flush_site site);

/* Flush (and drain) the accumulated work when the caller is about to
 * overwrite storage that a deferred draw still reads.  A batched draw
 * fetches its vertex/index/constant/texture data at execution time, so a
 * CPU write into the same BO - or a GPU copy into it - must not land
 * under it.  Returns false when the drain failed. */
bool loong_batch_flush_read_dependency(struct loong_context *ctx,
                                       struct pipe_resource *resource,
                                       enum loong_flush_site site);

/* Open a new indirect buffer inside the pending submission so the next state
 * record becomes the head of a buffer: that is where a border-table preamble
 * is legal, and re-reading the descriptor roots is what a changed texture
 * binding needs.  Returns false when the submission cannot chain another
 * buffer; the caller must then end the submission as it did before. */
bool loong_batch_segment_begin(struct loong_context *ctx);

/* Whether a record of @ib_dwords (led by the preamble when @has_preamble)
 * still fits in the indirect buffer being filled. */
bool loong_batch_segment_fits(struct loong_context *ctx, size_t ib_dwords,
                              bool has_preamble);

/* Texture-binding signature of the draws accumulated in the current
 * batch: the hardware does not rehydrate a changed texture binding
 * between consecutive state records, so a draw sampling a different
 * texture set must re-read the descriptor roots - by opening a new buffer
 * (loong_batch_segment_begin) or, when that is not possible, by ending the
 * batch (same binding stays batched). */
bool loong_batch_texture_binding_matches(struct loong_context *ctx);
void loong_batch_record_texture_binding(struct loong_context *ctx);

/* Forget the recorded texture binding: every slot and the slot mask.
 * Required whenever the batch is discarded, submitted or reset, so the next
 * draw cannot compare itself against a signature from a finished batch. */
void loong_batch_clear_texture_binding(struct loong_context *ctx);

/* Reset notification alone cannot authorize old storage reuse. */
bool loong_batch_can_reclaim(struct loong_context *ctx);
/* Drop in-flight owners only after every result has a reclaim contract. */
void loong_batch_drop_in_flight(struct loong_context *ctx);

bool loong_batch_has_pending(struct loong_context *ctx);

#endif
