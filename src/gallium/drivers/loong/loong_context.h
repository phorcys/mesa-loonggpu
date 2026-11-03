/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_CONTEXT_H
#define LOONG_CONTEXT_H

#include "pipe/p_context.h"
#include "pipe/p_state.h"
#include "loong_state.h"
#include "loong_query.h"
#include "loonggpu/common/loong_cmd.h"
#include "loonggpu/common/loong_xdma.h"

#include <stdbool.h>

struct loong_shader_state;
struct loong_shader_variant;
struct loong_prepared_pair_cache;
struct loong_pending_submission;
struct blitter_context;

/* Asynchronous submission / batching (the radv command-stream model):
 *
 * - Draws accumulate full-state blocks into command-processor memory instead of
 *   creating a BO per draw.  A batch flush submits the accumulated indirect
 *   buffers as one cs_submit and returns without waiting; the submission (its
 *   IB extents + argument regions) is reaped only after its fence signals.
 * - The indirect-buffer memory is a *bump arena*: a chunk holds several
 *   submissions' buffers, a submission takes the pages it needs and nothing is
 *   ever rewritten while the GPU may read it.  A chunk that has no room for
 *   another buffer is sealed with the ordinal of the submission that filled it
 *   and recycled when that submission retires - the only bookkeeping the IB
 *   needs, and the same "the object class decides the lifetime rule" split the
 *   argument arena uses.
 * - The command processor reads this memory itself and the end-of-pipe
 *   writeback is ordered after it has parsed every packet, so the submission's
 *   own fence is the reuse authority here; the argument arenas, which a wave
 *   launched before the fence may still read, need the kernel's retirement
 *   answer.
 * - Draws that need synchronous completion (queries, xfb, conditional
 *   render predicates) flush the batch first and submit standalone, taking
 *   their buffer from the same arena.
 *
 * The batch depth target.  The cap is not a hardware property: it is where the
 * CPU cost of building blocks stops amortizing against the per-submission
 * kernel round trips, and the arena model imposes no depth bound of its own (an
 * arena is sized for this many draws and a deeper batch continues in a second
 * arena).
 * The kernel's per-submission limits are elsewhere: 160 resident buffers
 * (LOONG_BATCH_MAX_BOS) and the ring's indirect-buffer count
 * (LOONGGPU_INFO_MAX_IBS). */
#define LOONG_BATCH_DRAW_CAPACITY 80
/* Command-processor memory: one chunk is LOONG_BATCH_SEGMENT_MAX pages, which
 * is the largest submission the batch builder can chain, so a submission
 * always fits a fresh chunk.  Nothing else about the size matters - a chunk is
 * filled by bump allocation over several submissions, and the number of live
 * chunks is decided by how far ahead the CPU runs, not by a ring depth.  No
 * page is ever rewritten while a submission that names it is in flight, so the
 * pool never has to ask whether a rewrite is allowed. */
#define LOONG_IB_CHUNK_PAGES LOONG_BATCH_SEGMENT_MAX
/* Free chunks kept for the next submission.  More than one so that a submit
 * boundary does not have to create one; fewer than a burst leaves behind. */
#define LOONG_IB_FREE_TARGET 2
/* Retired submissions between two free-list trims: trimming on every reap
 * fought the workload's equilibrium. */
#define LOONG_IB_TRIM_INTERVAL 512
#define LOONG_BATCH_MAX_BOS 160
/* Argument memory: one arena BO per submission, no ring.
 *
 * Every draw writes a block of constants, descriptor roots and resource
 * tables; those blocks are read by the shader the submission launches, so they
 * must not be rewritten while any pipe may still be reading them - and "while"
 * is not "until the fence signals": the LG200 fence is a command-processor
 * fence that leads the graphics pipe by about 4-5 submissions.
 *
 * So an arena is filled append-only by ONE submission and handed out again
 * only after that submission retired *and* LOONG_ARG_GRACE further submissions
 * retired.  The correctness argument is a count of submissions, not a ratio of
 * "ring depth / draws per submission" that every change to the batch depth
 * would have to re-establish.  The pool grows when it has to (never blocks,
 * never drops a draw); its size is a performance parameter. */
#define LOONG_ARG_BLOCK_ALIGN 256
/* A submission normally fits one arena (its capacity is the draw cap times a
 * full argument layout).  The list exists so a submission that carries more
 * draws than that - LOONG_BATCH_DRAWS can raise the cap - continues in a second
 * arena instead of wrapping into the first one. */
#define LOONG_ARG_MAX_BATCH_ARENAS 4
/* Dwords the submitted IB length must cover past the batch cursor: the last
 * record's end command plus pad.  The capacity check, the tail writer and the
 * submit length all use this one number; a length that stops at the cursor
 * wedges the GFX ring. */
#define LOONG_BATCH_TAIL_DWORDS 12
/* A submission may chain several indirect buffers instead of ending: the
 * kernel turns every IB chunk into its own ring packet and executes them in
 * chunk order behind one fence.  Each chained buffer here is a
 * LOONG_BATCH_SEGMENT_DWORDS-aligned range of the submission's IB BO, so
 * chaining costs only padding and the submission still owns one BO, one
 * residency list and one fence.  Opening a new buffer mid-batch is how a
 * texture-binding change and a render-target-then-sample hazard are carried
 * without a submission boundary: the border-table preamble may lead any buffer,
 * and leading a buffer is exactly what makes the command processor re-read the
 * descriptor roots (the ISA's ordering rule: the descriptor root must be
 * re-read, either by emitting the border preamble again or by flushing).  A
 * segment is one preamble-led full-state block (528 dwords) plus the deltas
 * that follow it.
 *
 * 4096 dwords holds a whole batch of sparse delta records plus one full block,
 * so the full block is paid once per submission instead of once per page.  A
 * chunk of command memory is 65 pages (64 usable, plus one page that is mapped
 * and never allocated as the fetch-ahead guard), i.e. 1040 KiB; a single
 * chained buffer stays far below the packet's 20-bit dword size. */
#define LOONG_BATCH_SEGMENT_DWORDS 4096
#define LOONG_BATCH_SEGMENT_MAX 64

/* One chained indirect buffer of the pending submission. */
struct loong_batch_segment {
   uint32_t start;    /* dword offset inside the submission's IB BO */
   uint32_t dwords;   /* cursor length, before the restored tail */
   bool preamble;     /* the border-table preamble leads this buffer */
};

/* The winsys maps every BO at or above this address
 * (LOONG_DRM_DEFAULT_GRAPHICS_VA in loong_drm_winsys.c).  A GPU address below
 * it is not a resource address at all: it is a torn or freed resource field,
 * and the hardware faults on the first page-table walk - a graphics fault on
 * a client VM cannot be resolved, so it quarantines the CPIPE and costs a
 * reboot.  Used by the descriptor address audit in loong_state.c. */
#define LOONG_VA_BASE UINT64_C(0x100000000)
/* Submissions this context may have in flight.  It is a bound on how far the
 * CPU may run ahead, not a correctness parameter: the kernel keeps the last
 * loonggpu_sched_jobs (32) fences of a context, queues beyond its two hardware
 * slots, and the composed memory a submission owns is released by the pools, so
 * nothing here can be rewritten early.  Eight is where the reap latency stops
 * paying for itself. */
#define LOONG_MAX_IN_FLIGHT 8

/* The descriptor-relevant fields of a sampler view, copied at record time.
 * Comparing these instead of the view pointer means a view that was
 * destroyed and whose address was reused cannot be mistaken for the recorded
 * one, and a view re-created from the same template (which packs to the same
 * descriptor) does not cut the batch.  The fields are exactly the ones
 * loong_pack_bound_texture() reads. */
struct loong_texture_view_key {
   struct pipe_resource *texture;
   enum pipe_format format;
   enum pipe_texture_target target;
   unsigned astc_decode_format;
   bool is_tex2d_from_buf;
   unsigned swizzle_r, swizzle_g, swizzle_b, swizzle_a;
   unsigned first_layer, last_layer, first_level, last_level;
   float min_lod_clamp;
   unsigned buffer_offset, buffer_size;
   struct pipe_tex2d_from_buf tex2d_from_buf;
};

/* Why a batch was submitted.  The cut reasons above only describe the
 * refusals inside loong_batch_append(); the submissions that actually cost a
 * workload its depth come from the flushes elsewhere - a draw that samples what
 * the batch renders, a transfer map, a framebuffer change.  Every flush path
 * names itself here, so the depth question is answered by a counter instead of
 * by reading call sites. */
enum loong_flush_site {
   LOONG_FLUSH_SITE_OTHER = 0,
   LOONG_FLUSH_SITE_DRAW_SAMPLED_TEXTURE,
   LOONG_FLUSH_SITE_DRAW_SSBO,
   LOONG_FLUSH_SITE_DRAW_UBO,
   LOONG_FLUSH_SITE_DRAW_VERTEX,
   LOONG_FLUSH_SITE_DRAW_INDEX,
   LOONG_FLUSH_SITE_DRAW_XFB,
   LOONG_FLUSH_SITE_DRAW_CAPACITY,
   LOONG_FLUSH_SITE_DRAW_RESIDENCY,
   LOONG_FLUSH_SITE_DRAW_SYNC,
   LOONG_FLUSH_SITE_TRANSFER_MAP,
   LOONG_FLUSH_SITE_TRANSFER_UNMAP,
   LOONG_FLUSH_SITE_QUERY,
   LOONG_FLUSH_SITE_RESOURCE,
   LOONG_FLUSH_SITE_STATE,
   LOONG_FLUSH_SITE_PROGRAM,
   LOONG_FLUSH_SITE_COUNT
};

/* Sixteen entries is ~40 KB, so the ring lives on the heap rather than inside
 * the context.  A collision between two keys just costs a rebuild. */
#define LOONG_STATE_OBJECT_SLOTS 16

/* Room for the site words (64) plus the roots the builder pins (8). */
#define LOONG_STATE_OBJECT_MAX_OVERRIDES 72

/* One cached 512-dword state block.  A key is a fingerprint of everything the
 * block is a function of, so two draws that would build the same block land on
 * the same entry even when other state changed in between.  An entry stores the
 * block, the argument base it was built against, and the words that hold that
 * base, so a hit is a copy plus an add.
 *
 * Invariants:
 *  - only a full rebuild publishes; a patched block is never stored;
 *  - publish and adopt resolve the slot once and use that pointer for both;
 *  - the frozen vertex record is neither a site nor adopted;
 *  - LOONG_VERIFY_STATE rebuilds into a zeroed block and compares the words the
 *    patch does not own. */
struct loong_state_object_entry {
   uint64_t key;
   uint64_t base;
   uint32_t words[LOONG_DRAW_STATE_DWORDS];
   uint16_t sites[64];
   unsigned site_count;
   bool valid;
   /* Which words of this block are non-zero, so the adopt path only has to look
    * at the bits that are set here or in live_block. */
   uint64_t live[LOONG_DRAW_STATE_DWORDS / 64];
};

/* One argument arena: a GTT BO with a persistent CPU mapping and a stable VA,
 * filled append-only by exactly one submission at a time.
 *
 * 'seq' is the ordinal of the submission that filled it last (0 = never used).
 * The arena goes back on the free list only when the pool's newest retired
 * ordinal reaches seq + grace; nothing else may recycle it.  'used' is the bump
 * cursor: a block is reserved at the largest layout size and shrunk to what the
 * draw wrote, so blocks of different sizes pack without a fixed stride. */
struct loong_arg_arena {
   struct loong_bo *bo;
   struct loong_va *va;
   uint64_t address;
   uint8_t *map;
   uint64_t capacity;
   uint64_t used;
   /* The newest reservation in this arena, after the shrink: the block
    * LOONG_POISON_ARG aims at (see loong_batch.c). */
   uint64_t last_offset;
   uint64_t last_size;
   uint64_t seq;
   unsigned id;
   bool on_free_list;
   /* Never recyclable: set when a submission could not record the arena (the
    * arena list was full).  Leaking one arena is the correct response - the
    * alternative is recycling memory an IB still reads. */
   bool pinned;
};

/* The argument arena pool of one context.
 *
 * Grow-only: an empty free list is answered by creating another arena, never
 * by blocking, wrapping or dropping a draw. 'retired' is the ordinal of the
 * newest submission whose fence signalled, and it is the *only* clock the
 * reuse rule reads - not a byte count, not a draw count, not the number of
 * arenas. */
struct loong_arg_pool {
   struct loong_arg_arena **arenas; /* grow-only array of pointers */
   uint64_t arena_capacity;         /* bytes per arena */
   unsigned count;
   unsigned capacity;
   unsigned free_count;
   struct loong_arg_arena *current; /* arena being filled, NULL between batches */
   uint64_t sequence;               /* submissions published through this pool */
   uint64_t retired;                /* ordinal of the newest retired submission */
   unsigned grace;                  /* LOONG_ARG_GRACE, default 5 */
   unsigned limit;                  /* LOONG_ARG_ARENAS, 0 = unlimited */
   /* Observability: every arena the pool creates, recycles, grows for or has to
    * keep is counted.  A silent recycle would be a defect, so the counters are
    * the interface, not a debug print. */
   uint64_t created;
   uint64_t reused;
   uint64_t grown;                  /* creations that answered an empty free list */
   uint64_t retained;               /* arenas a lost context could not recycle */
   uint64_t high_water;             /* max count */
   uint64_t bytes_resident;
   uint64_t bytes_high;
   uint64_t last_trim;              /* ordinal of the last free-list trim */
   /* Submissions that did not fit one arena and continued in a second one.  The
    * arena is sized so this is a geometry-stage-only event; a nonzero count on
    * a workload without a GS is the signal that the sizing is too small. */
   uint64_t multi_arena;
   bool stat;                       /* LOONG_STAT_ARENA */
};

/* Command-processor memory: the object class decides the lifetime rule.
 *
 * One chunk is a BO, a VA and a persistent CPU mapping.  Submissions take
 * LOONG_BATCH_SEGMENT_DWORDS pages from it by bump allocation and never
 * rewrite a page that any in-flight submission names, so the only question the
 * pool ever asks is "is the submission that filled this chunk done".
 *
 * That question has a cheaper answer than the argument arena's, and the reason
 * is the consumer: a wave the submission launched may still read an argument
 * block after the fence signals, while the command processor has necessarily
 * parsed every packet of an indirect buffer before it writes the end-of-pipe
 * word.  A chunk's therefore needs no grace and no retirement query - the
 * submission ordinal is enough, and it is the same ordinal the arena pool
 * already keeps.
 *
 * Sealing: a chunk holds several submissions, so it is filled until it has no
 * room for another page; then it is sealed with the ordinal of the submission
 * that filled it last and the next submission starts a fresh one.  A sealed
 * chunk returns to the free list once pool.retired reaches that ordinal, i.e.
 * in the reap path, without waiting. */
struct loong_ib_chunk {
   struct loong_bo *bo;
   struct loong_va *va;
   uint64_t address;
   uint32_t *map;
   uint32_t capacity;               /* dwords */
   uint32_t used;                   /* bump cursor; capacity when sealed */
   /* Submission ordinal of the last submission that wrote into this chunk, 0
    * while it is the open one.  Reusable when the pool's clock reaches it. */
   uint64_t seal_seq;
   unsigned id;
   bool on_free_list;
};

struct loong_ib_pool {
   struct loong_ib_chunk **chunks;  /* grow-only array of pointers */
   unsigned count;
   unsigned capacity;
   unsigned free_count;
   struct loong_ib_chunk *current;  /* chunk being filled, NULL between batches */
   uint32_t chunk_dwords;           /* capacity of a chunk, in dwords */
   /* Observability: the counters are the interface.  A silent recycle would be
    * a defect, so every create, reuse, trim and page taken is counted. */
   uint64_t created;
   uint64_t reused;
   uint64_t grown;                  /* creations that answered an empty free list */
   uint64_t trimmed;                /* chunks destroyed to give memory back */
   uint64_t sealed;                 /* chunks sealed because they were full */
   uint64_t pages;                  /* pages bump-allocated, all submissions */
   uint64_t extents;                /* indirect buffers described to the kernel */
   uint64_t high_water;             /* max live chunks */
   uint64_t bytes_resident;
   uint64_t bytes_high;
   uint64_t last_trim;              /* retired ordinal of the last trim */
   /* LOONG_IB_CHUNKS: debug ceiling on live chunks, 0 = unlimited. */
   unsigned limit;
   /* Diagnostic only, default 0: LOONG_IB_GRACE.  Zero is correct - see above -
    * and a nonzero value can only delay a recycle. */
   unsigned grace;
   bool stat;                       /* LOONG_STAT_IB */
};

struct loong_context {
   struct pipe_context base;
   struct pipe_framebuffer_state framebuffer;
   /* The state tracker passes PIPE_CONTEXT_NO_LOD_BIAS exactly for a
    * GLES context (st_manager.c: is_gles = profile == API_OPENGLES2).
    * OpenGL ES 2.0 sec. 3.8.8 (and ES 3.0 sec. 3.8.10) define the
    * magnification constant c = 0.5 for TEXTURE_MAG_FILTER LINEAR with
    * TEXTURE_MIN_FILTER NEAREST_MIPMAP_NEAREST/LINEAR, whereas desktop
    * OpenGL uses c = 0.  The LG200 sampler only classifies on lambda <= 0,
    * so the shader lowering needs this API distinction to emulate the ES
    * band. */
   bool is_gles;
   struct loong_cs_context *cs;
   /* Reusable indirect buffer for copy-engine submissions.  Every DMA copy is
    * fence-waited before it returns, so one buffer serves them all; creating a
    * BO plus a VA mapping per copy instead turns a copy-heavy client into a
    * stream of page-table updates (see loong_xdma_ib). */
   struct loong_xdma_ib xdma_ib;
   bool xdma_ib_valid;
   /* The attempt is recorded so a context that cannot get one does not retry
    * (and does not log) on every copy. */
   bool xdma_ib_tried;
   /* The current draw's argument arena (see struct loong_arg_pool).  These
    * five fields are a view of ctx->argument_arena, refreshed by
    * loong_arg_use_arena() whenever the draw path starts a new block. */
   struct loong_bo *argument_bo;
   /* GS stats counter: a loop-carried (counter-keyed) geometry shader
    * atomically adds its executed vertex count here at exit; the query
    * flush reads it back after the fence so PRIMITIVES_GENERATED/WRITTEN
    * need no declared max_vertices bound. */
   struct loong_bo *gs_stats_bo;
   struct loong_va *gs_stats_va;
   uint64_t gs_stats_address;
   uint64_t gs_stats_size;
   uint64_t gs_stats_capacity;
   bool gs_stats_pending;
   /* The counter is read once per window (PRIMITIVES_GENERATED and
    * PRIMITIVES_EMITTED share it) and zeroed for the next window. */
   bool gs_stats_read;
   uint64_t gs_stats_generated;
   uint64_t gs_stats_written;
   unsigned gs_stats_vpp;
   struct loong_va *argument_va;
   /* Per-draw progress marker (LOONG_DRAW_MARK): a GTT BO the command
    * processor writes with a 0x10 writeback packet behind every draw's state
    * record.  The value is (submissions mod 256) << 24 | draw ordinal, so the
    * word left in the BO after a fault names the last draw the pipeline
    * completed - the one thing no state, argument or IB dump can say.  GTT so
    * the CPU mapping stays valid across a GPU reset. */
   struct loong_bo *marker_bo;
   struct loong_va *marker_va;
   uint64_t marker_address;
   uint64_t marker_size;
   void *marker_map;
   /* Last value written into the marker BO by this context, kept so the dump
    * can tell "the marker never moved" from "it moved but cannot be read". */
   uint32_t marker_last;
   /* The current arena's stable device address and capacity. */
   uint64_t argument_address;
   uint64_t argument_size;
   /* Persistent CPU mapping of argument_bo.  Every arena is mapped once when
    * it is created and never unmapped while it lives: a draw cannot afford one
    * GEM_MMAP ioctl plus mmap/munmap syscalls, and a GTT mapping survives a
    * GPU reset. */
   void *argument_map;
   /* Zeroed scratch range for the descriptors of absent resources.  The
    * hardware dereferences a buffer descriptor's base address even when the
    * binding is empty, and the ISA states the contract ("Buffer descriptor"):
    * "A descriptor for an absent resource still has to be well formed: keep
    * the same shape and point the base at a zeroed range large enough for any
    * access the shader can make." An all-zero descriptor therefore makes the
    * shader access GPU address 0, which is an unresolvable protection fault.
    * UBO and SSBO slots without a binding point here instead: reads return
    * zero, a discarded write lands in the scratch, and the range is re-zeroed
    * before it is handed out again. */
   struct loong_bo *null_buffer_bo;
   struct loong_va *null_buffer_va;
   uint64_t null_buffer_address;
   uint64_t null_buffer_size;
   void *null_buffer_map;
   bool null_buffer_dirty;
   /* Packed image of the absent-slot buffer descriptor.  The scratch BO and its
    * VA are context-constant, so every absent UBO/SSBO slot of every draw wants
    * the same 16 bytes: pack them once and copy, instead of running the
    * descriptor packer over 12 UBO + 16 SSBO slots of three stages on every
    * draw. */
   uint32_t null_descriptor[4];
   bool null_descriptor_valid;
   /* Vertex-stage scratch (lco_abi.h LCO_ABI_VS_SCRATCH_*): a spilling vertex
    * shader addresses its spill slots by vertex id, so every draw needs a
    * region of its own - two draws sharing one would overwrite each other's
    * slots while both are in flight.  Regions are bump-allocated from an arena
    * BO; a draw that does not fit starts a new arena and the old one is
    * *retired*, never freed, because a queued submission may still reference
    * it.  Retired arenas go at context teardown.  Nothing on the GL path
    * spills, so this stays empty. */
   struct loong_scratch_arena scratch_arena;
   struct loong_scratch_arena scratch_retired[LOONG_SCRATCH_MAX_ARENAS];
   unsigned scratch_retired_count;
   /* Argument arenas.  The pool owns every arena BO and is the only place that
    * decides when one may be filled again; argument_arena is the arena the draw
    * being built writes into, and
    * argument_bo/argument_va/argument_address/argument_map/argument_size are
    * that arena's view (loong_arg_use_arena()). */
   struct loong_arg_pool arg_pool;
   struct loong_arg_arena *argument_arena;
   /* Largest number of bytes one draw's block can occupy: the whole argument
    * layout when a geometry stage is bound (LOONG_ARGUMENT_REQUIRED_SIZE), the
    * end of the vertex storage table otherwise.  A block is reserved at this
    * size and shrunk to what the draw actually used once its arguments are
    * written (loong_batch_argument_used), so one batch mixes both sizes.
    * Reserve-then-shrink is safe because the bump cursor is the only writer of
    * the arena and the tail past the shrink point is never written again. */
   uint64_t argument_extent;
   uint64_t current_argument_offset;
   /* argument_address + current_argument_offset: the base address of the
    * current draw's block inside the current arena.  Every per-draw
    * descriptor root in the built IB references block-relative offsets
    * on top of this base, so consecutive state blocks in one batch use
    * distinct blocks (the hardware does not reliably rehydrate a
    * changed constant root between consecutive state records). */
   uint64_t argument_base;
   /* Command-processor memory of the batch being built.  The cursors are dword
    * offsets *inside* ib_pool.current, whose bump cursor was their value when
    * this submission's first record was appended; a submitted batch advances
    * the chunk's cursor past its last page, so the next submission starts
    * behind it and nothing is ever rewritten. */
   struct loong_ib_pool ib_pool;
   uint32_t batch_ib_base;
   uint64_t batch_dwords;
   /* The indirect buffers the pending submission chains.  Segment k covers
    * [start, start + dwords) of the IB BO and is submitted as the k-th IB
    * chunk, in order; the segment being filled is
    * [batch_segment_start, batch_dwords) and joins the list when the next
    * segment opens or when the batch is submitted. */
   struct loong_batch_segment batch_segments[LOONG_BATCH_SEGMENT_MAX];
   unsigned batch_segment_count;
   uint32_t batch_segment_start;
   bool batch_segment_preamble;
   /* How many buffers one submission may chain here: the kernel's per-ring
    * limit, clamped to the size of batch_segments[]. */
   unsigned batch_segment_limit;
   /* A barrier already opened a buffer for the draw being appended
    * (loong_batch_flush_render_dependency): the draw must lead it with the
    * preamble and a full state block, and the texture-signature path must not
    * open a second one. */
   bool batch_resync_pending;
   /* Full-state blocks currently accumulated in this batch, for the
    * draws/submit and batch-depth counters; reset by each submit. */
   unsigned batch_draw_count;
   /* The 512-dword state block: the driver's shadow of what the command
    * processor holds, and the source of every state record.  Writes go
    * through loong_cmd_copy_region(), which logs the dwords it actually
    * changed, so a record is that log - there is no second copy of the state
    * and no diff between two blocks.  `synced` is cleared whenever the batch
    * empties, so the first record of an indirect buffer always re-establishes
    * all 512 dwords (loong_cmd_state_unsync). */
   struct loong_cmd_draw_state draw_state;
   /* The site of the submission being built (loong_flush_site). */
   enum loong_flush_site flush_site;
   struct loong_bo *batch_bos[LOONG_BATCH_MAX_BOS];
   unsigned batch_bo_count;

   /* Identity of the residency inputs the last draw added (attachments, vertex
    * buffers, streamout targets, the upload BOs).  Adding the same BO twice is
    * a no-op, so a draw whose inputs did not change can skip the whole block -
    * but only while the batch still holds exactly the list that block built.
    * residency_epoch is batch_bo_epoch as it stood when the block completed: an
    * append from any other path (the command memory and the marker at submit, a
    * query begin, the surfaces a blit binds) or a reset of the list moves it,
    * and the block has to run again.  The signature alone cannot tell "nothing
    * changed" from "something else refilled the list after a flush". */
   uint64_t residency_signature;
   uint64_t residency_epoch;
   bool residency_signature_valid;
   /* Bumped by every append to the batch's BO list and by every reset of it. */
   uint64_t batch_bo_epoch;
   /* Batch-held pipe_resource references: a resource can be destroyed
    * while its BO is still referenced by the accumulated batch (e.g. a
    * readback staging texture, or an application texture unbound before
    * the batch flushes).  The interface holds one pipe_resource_reference
    * per batch entry until the batch is submitted/reaped, paralleling
    * batch_bos[i] == loong_resource(batch_resources[i])->bo. */
   struct pipe_resource *batch_resources[LOONG_BATCH_MAX_BOS];
   unsigned batch_resource_count;
   /* Persistent kernel bo list: created on the first flush, its entries
    * are updated in place per submit (one ioctl instead of a
    * create+destroy pair). */
   struct loong_bo_list *batch_bo_list;
   bool batch_border_preamble;
   /* Cached result of loong_batch_texture_binding_matches() for the draw
    * currently being appended (set by draw_vbo before batch_append). */
   bool batch_texture_binding_matches;
   /* The arenas the pending submission has filled, in fill order.  A
    * submission normally uses one (the arena capacity is the draw cap times a
    * full argument layout); the list exists so a deeper submission continues
    * in a second arena instead of wrapping into the first one.  The list is
    * transferred to the pending submission at submit time. */
   struct loong_arg_arena *batch_arenas[LOONG_ARG_MAX_BATCH_ARENAS];
   unsigned batch_arena_count;
   /* Offset of the batch's first block inside batch_arenas[0], for the fault
    * dump only. */
   uint64_t batch_argument_first_offset;
   /* Resources written as render targets by the draws accumulated in the
    * current batch.  A later draw that samples one of these would read its own
    * submission's write: submissions are only implicitly synchronised between
    * each other, so sampling an in-batch render target requires flushing the
    * batch first (render-to-texture feedback). */
   struct pipe_resource *batch_render_targets[LOONG_BATCH_MAX_BOS];
   unsigned batch_render_target_count;
   /* Resources a shader in the accumulated batch may write through a storage
    * buffer or atomics (consumed by the resource access tracker).  Kept
    * separate from batch_render_targets on purpose: that list also
    * forces a flush when a later draw fetches one of its entries (the
    * feedback barrier), and treating every bound SSBO as a barrier would cut
    * the batch for every SSBO-reading draw.  For the tracker the cost of
    * over-classifying a read-only SSBO as writable is only a wait. */
   struct pipe_resource *batch_shader_writes[LOONG_BATCH_MAX_BOS];
   unsigned batch_shader_write_count;
   /* Texture binding signature of the texture-sampling draws already
    * accumulated in the current batch (view/sampler pointers).  The
    * hardware does not rehydrate a changed texture binding between
    * consecutive state records of one batch, so a draw with a different
    * binding must start a fresh batch; repeated draws of the same
    * binding stay batched. */
   struct loong_texture_view_key batch_texture_views[LOONG_MAX_TEXTURE_BINDINGS];
   struct pipe_sampler_state batch_texture_samplers[LOONG_MAX_TEXTURE_BINDINGS];
   unsigned batch_texture_slot_mask;
   /* Set when a draw the signature cannot describe was appended to the batch -
    * a blitter (meta) draw binds its own source and destination surfaces, and
    * a blit-clear rebinds the target.  The hardware keeps those descriptor
    * roots, so the next client draw has to start a new indirect buffer (its
    * preamble re-reads the roots) instead of riding behind them as a delta.  It
    * is not the same question as "is the batch empty": a batch holding only
    * meta draws has no recorded signature yet, and "nothing to rehydrate"
    * would let a client draw sample the blit's own surface. */
   bool batch_texture_binding_dirty;
   /* In-flight submissions (batch IBs already submitted, waiting for
    * their fences). */
   struct loong_pending_submission *in_flight[LOONG_MAX_IN_FLIGHT];
   unsigned in_flight_head;
   unsigned in_flight_count;
   struct loong_fence *last_fence;
   struct loong_fence *server_fence;
   struct loong_pending_submission *pending;
   /* Screen-wide live-context list (see loong_screen::contexts). */
   struct loong_context *next_context;
   struct blitter_context *blitter;
   void *meta_copy_vs;
   void *meta_copy_fs;
   void *meta_copy_sampler;
   struct loong_shader_state *vs;
   struct loong_shader_state *fs;
   struct loong_shader_state *gs;
   const struct loong_shader_variant *prepared_vs;
   const struct loong_shader_variant *prepared_fs;
   const struct loong_shader_variant *prepared_gs;
   struct pipe_blend_state *blend;
   struct pipe_rasterizer_state *rasterizer;
   struct pipe_depth_stencil_alpha_state *depth_stencil;
   struct pipe_sampler_state *fs_samplers[LOONG_MAX_TEXTURE_SAMPLERS];
   struct pipe_sampler_view *fs_sampler_views[LOONG_MAX_TEXTURE_SAMPLERS];
   struct pipe_sampler_state *vs_samplers[LOONG_MAX_TEXTURE_SAMPLERS];
   struct pipe_sampler_view *vs_sampler_views[LOONG_MAX_TEXTURE_SAMPLERS];
   struct pipe_sampler_state *gs_samplers[LOONG_MAX_TEXTURE_SAMPLERS];
   struct pipe_sampler_view *gs_sampler_views[LOONG_MAX_TEXTURE_SAMPLERS];
   unsigned fs_sampler_count;
   unsigned vs_sampler_count;
   unsigned gs_sampler_count;
   unsigned fs_sampler_view_count;
   unsigned gs_sampler_view_count;
   struct pipe_resource *polygon_stipple_texture;
   struct pipe_sampler_view *polygon_stipple_view;
   void *polygon_stipple_sampler;
   struct pipe_blend_color blend_color;
   struct pipe_stencil_ref stencil_ref;
   struct pipe_poly_stipple polygon_stipple;
   struct loong_vertex_elements *vertex_elements;
   struct pipe_vertex_buffer vertex_buffers[LOONG_MAX_VERTEX_BUFFERS];
   unsigned vertex_buffer_count;
   struct pipe_viewport_state viewport;
   struct pipe_scissor_state scissor;
   uint8_t constant_data[MESA_SHADER_STAGES][LOONG_MAX_CONSTANT_DATA];
   unsigned constant_data_size[MESA_SHADER_STAGES];
   /* Bound Gallium constant buffers per stage (slot 0 is the inline
    * constant store; 1..12 are resource-backed UBOs).  The blitter's
    * clear pass rebinds its own slot-0 color constant and restores the
    * application's after (svga/r600 pattern). */
   struct pipe_constant_buffer
      constant_buffers[MESA_SHADER_STAGES][LOONG_MAX_UBO_BINDINGS + 1];
   /* Resource-backed UBO bindings (Gallium constant buffer indices 1..12);
    * descriptors are packed into the per-stage argument-BO tables. */
   struct loong_ubo_binding ubo_bindings[MESA_SHADER_STAGES]
                                         [LOONG_MAX_UBO_BINDINGS];
   /* Fragment SSBO slots are packed into the const-root table immediately
    * after the UBO descriptors. */
   struct loong_ubo_binding ssbo_bindings[MESA_SHADER_STAGES]
                                           [LOONG_MAX_SHADER_BUFFERS];
   unsigned sample_mask;
   bool viewport_valid;
   bool scissor_valid;
   bool framebuffer_supported;
   bool border_color_lock_held;
   bool border_table_preamble_emitted;
   /* Border table texel for the current draw.  The hardware samples the
    * border entry as a whole texel of the view's format (starting at the
    * entry's +16 texel area), so the bytes are keyed by the first
    * border-using sampler view of the draw, packed by
    * loong_screen_write_border_entry(). */
   uint8_t border_entry[16];
   unsigned border_entry_size;
   bool border_entry_set;
   /* True while a util_blitter clear meta-draw is being drawn.  The depth and
    * stencil clears export through LCO's null fragment export, so consecutive
    * clear records batch correctly; the flag marks the meta-draw for the
    * bookkeeping that keys on it. */
   bool blit_clear_active;
   /* Depth of the driver's own util_blitter work (blit, mipmap generation,
    * meta copy, clear).  Those meta-draws are not application draws and must
    * not be discarded by an active render condition: the GL/NV list of
    * conditionally-discarded commands does not include CopyTexSubImage or
    * GenerateMipmap, and both are lowered to blitter draws here.  The API entry
    * points apply the condition themselves before they reach the blitter. */
   unsigned meta_draw_depth;
   /* State generation: every pipe_context state setter bumps it, so any
    * product that depends only on the bound state can be reused while the
    * counter is unchanged.  The prepared shader
    * pair is the first consumer (loong_prepared_pair_cache in loong_program.h):
    * it stores the draw keys it resolved plus this counter, so a draw that
    * repeats the same keys under an unchanged generation returns the pair
    * without walking the variant lists again.  State that changed outside a
    * setter would make a cached product stale, which is why the setters are
    * the only writers of this counter. */
   uint64_t state_generation;
   /* state_generation minus the constant-buffer binds: what the 512-word draw
    * state object is a function of. */
   uint64_t draw_state_generation;
   /* The per-draw inputs that go into the three shader keys on top of the bound
    * state, plus the generation they were built under.  A draw whose tuple
    * repeats the previous draw's skips the key construction and the variant
    * resolution outright (see loong_draw_build_state). */
   uint64_t draw_keys_generation;
   unsigned draw_keys_primitive;
   unsigned draw_keys_mode;
   bool draw_keys_xfb_index;
   bool draw_keys_measure;
   bool draw_keys_valid;
   /* Content-keyed ring of built state objects.  See struct
    * loong_state_object_entry above for the invariants. */
   struct loong_state_object_entry *state_objects;
   /* Non-zero words of the live block.  Rewritten exactly at each publish (a
    * 512-word scan, but publishes are the rare path) and at each adopt (from
    * the entry plus the words the adopt itself writes), so it never
    * accumulates. */
   uint64_t live_block[LOONG_DRAW_STATE_DWORDS / 64];
   /* Digest of the four bound state objects' contents, recomputed by the
    * setters when one is bound.  The draw path mixes this in instead of
    * re-hashing ~600 bytes of CSO per draw; a CSO is immutable once created,
    * so a digest taken at bind time is the digest the draw would compute. */
   uint64_t cso_digest;

   /* Packed texture descriptor per (stage, slot).  Its inputs are all immutable
    * objects (a sampler view, a sampler state, the resource it names), so a
    * descriptor can be reused while those stay put and the packing contributed
    * no border-table entry (that entry is a side effect and has to be
    * re-established, so such slots always repack). */
   struct loong_texture_desc_cache {
      const void *view;
      const void *sampler;
      uint64_t address;
      uint64_t hash;
      /* One 0x40-byte slot: the 8-dword image descriptor at +0x00 and the
       * 4-dword sampler at +0x30, plus the gap the zero-window pass clears. */
      uint32_t words[16];
   } tex_desc[MESA_SHADER_STAGES][LOONG_MAX_TEXTURE_BINDINGS];
   uint64_t state_object_hits;
   uint64_t state_object_misses;
   struct loong_prepared_pair_cache *prepared_cache;
   uint64_t variant_cache_hits;
   uint64_t variant_cache_misses;
   /* Post-clip vertex count of the current xfb draw: the compiled VS-direct
    * store guard reads it from the argument BO (const root + 0x30) to redirect
    * the padded wave's out-of-range lanes to a safe address. */
   uint32_t xfb_record_count;
   /* How many of those records the bound target can still hold: the compiled
    * store guard reads this one (const root + 0x160) to bound the stores,
    * while xfb_record_count above travels in the SS kernel's control dwords
    * and gates the vertex fetch.  One field cannot do both - see loong_draw.c's
    * VS arm. */
   uint32_t xfb_store_budget;
   uint64_t draw_failures;
   /* Successful application draws since context creation.  Empty query
    * brackets are completed CPU-side without a bare GPU submission. */
   uint64_t draw_count;
   /* The conditions that force a draw onto the standalone submit + fence
    * wait path, named so the per-reason counters below can be read by reason
    * instead of by source line.  Every one of them exists for a reason; the
    * counters show which one is worth attacking next. */
   enum loong_sync_reason {
      /* LOONG_DBG_SYNC_ALL forced the path (diagnostics only). */
      LOONG_SYNC_DEBUG_ALL = 0,
      /* util_blitter clear meta-draw: batching the clear record with the
       * bracketing query packets faulted the GPU (VM_CONTEXT1_PROTECTION_
       * FAULT + ring timeout + reset). */
      LOONG_SYNC_BLIT_CLEAR,
      /* A query bracket was suspended/resumed and the caller asked for the
       * pending packets to be drained before this draw. */
      LOONG_SYNC_QUERY_FLUSH,
      /* User-index buffer still needs util_upload_index_buffer().  This is
       * expected to stay zero: the entry point uploads and recurses with
       * has_user_indices cleared before the predicate below is reached, and
       * the guard is kept so a future caller that skips the upload still
       * fails closed. */
      LOONG_SYNC_USER_INDEX,
      /* Border-colour table write while a lock is held: the write must be
       * consumed by the GPU before the lock is released. */
      LOONG_SYNC_BORDER_LOCK,
      /* Begin/end query packets make the IB longer than the 528-dword
       * envelope, so the compact batch cannot hold this state block. */
      LOONG_SYNC_QUERY_PACKET,
      LOONG_SYNC_REASON_COUNT
   };
   /* Why a batch ended, per reason.  Refusals are counted where
    * loong_batch_append() refuses (the caller then flushes and re-appends).
    * Every submission after the first is preceded by exactly one of these, so
    * forced cuts + 1 (the first batch) accounts for the submissions that
    * carried draw blocks. */
   enum loong_batch_cut {
      LOONG_CUT_TEXTURE_SIG = 0, /* binding changed; roots need a preamble */
      LOONG_CUT_XFB_ACTIVE,      /* second XFB block would inherit base/count */
      LOONG_CUT_CAPACITY,        /* batch IB BO full */
      LOONG_CUT_PREAMBLE,        /* preamble requested for a non-empty batch */
      LOONG_CUT_VARIABLE_IB,     /* IB length != the 528-dword envelope */
      LOONG_CUT_SYNC_DRAW,       /* a synchronous draw drains the batch first */
      LOONG_CUT_DEPTH,           /* batch depth cap (argument-ring half) */
      LOONG_CUT_REASON_COUNT
   };

   /* Aggregated CPU-cost counters.  They attribute the per-draw cost, so they
    * are plain per-context counters (a context is driven from one thread) and
    * cost one increment per event - no timers, no I/O, and the dump that reads
    * them is gated on LOONG_STAT_DRAW.
    *
    * CPU transfer-map path attribution: map usage/layout, direct-vs-staging,
    * mapped bytes, CPU conversion bytes and wait time. */
   enum loong_map_path {
      LOONG_MAP_PATH_DIRECT = 0,  /* buffer/linear resource mapped as-is */
      LOONG_MAP_PATH_TILE2,       /* Morton tile-2 CPU decode/encode */
      LOONG_MAP_PATH_STAGED,      /* GPU-staged linear copy (tiled mip) */
      LOONG_MAP_PATH_MSAA,        /* 4x depth/stencil compose/decompose */
      LOONG_MAP_PATH_COUNT,
   };
   /* CPU-transform paths a blit/clear/copy can fall back to.  Each kind carries
    * its own call count, work units (pixels for the per-pixel loops, bytes for
    * the row copies) and ns, so the reason, the work and the time stay
    * separated from any staging pool or GPU copy route. */
   enum loong_fallback_kind {
      LOONG_FALLBACK_ARRAY_BLIT,  /* loong_cpu_array_blit(): per-pixel blit */
      LOONG_FALLBACK_COPY_REGION, /* loong_cpu_copy_region(): mapped row copy */
      LOONG_FALLBACK_CLEAR,       /* loong_clear_cpu(): per-pixel fill */
      LOONG_FALLBACK_KIND_COUNT,
   };
   /* Why loong_clear() took the CPU fill instead of the blitter's meta draw:
    * the trigger has to be attributable, because a total cannot separate a
    * scissored clear from an integer attachment.  The first gate that fails
    * wins, in the order the routing tests them. */
   enum loong_clear_cpu_reason {
      LOONG_CLEAR_CPU_SCISSOR = 0, /* scissored clear held on the CPU by
                                    * LOONG_SCISSOR_GPU_CLEAR=0; the default
                                    * routes it through the blitter's
                                    * scissor-enabled meta draw */
      LOONG_CLEAR_CPU_INTEGER,     /* pure-integer attachment: the meta FS
                                    * writes float constants */
      LOONG_CLEAR_CPU_COLOR_MASK,  /* partial colour mask */
      LOONG_CLEAR_CPU_DEPTH_SHAPE, /* layered or mipmapped depth attachment */
      LOONG_CLEAR_CPU_BLITTER_REJECTED, /* gates passed, loong_blitter_clear()
                                         * still refused the shape */
      LOONG_CLEAR_CPU_REASON_COUNT,
   };
   /* Per-draw stage timing: the draw's fixed cost split into validate/key,
    * variant lookup, argument packing, state packing, residency collection and
    * the submission boundary.  A flat profile only says which functions are
    * hot, not which stage of the draw they belong to.  The timers are gated on
    * LOONG_STAT_DRAW and compile out with diagnostics. */
   enum loong_draw_phase {
      LOONG_DRAW_PHASE_VALIDATE = 0, /* draw/fixed-function/key building */
      LOONG_DRAW_PHASE_VARIANT,      /* shader variant lookup/prepare */
      LOONG_DRAW_PHASE_ARGUMENTS,    /* descriptor/constant packing */
      LOONG_DRAW_PHASE_STATE,        /* 528-dword state build + emit */
      LOONG_DRAW_PHASE_PACK_VALUES,  /* state groups with no GPU address */
      LOONG_DRAW_PHASE_PACK_ADDRESS, /* state groups that embed addresses */
      LOONG_DRAW_PHASE_SETUP,        /* sub-state: descriptor/address setup */
      LOONG_DRAW_PHASE_ABI,          /* sub-state: shader ABI build+validate */
      LOONG_DRAW_PHASE_XFB,          /* xfb/tight-vertex expansion */
      LOONG_DRAW_PHASE_RESIDENCY,    /* BO residency collection */
      LOONG_DRAW_PHASE_SUBMIT,       /* batch append + submit boundary */
      LOONG_DRAW_PHASE_COUNT,
   };
   struct loong_stats {
      uint64_t draws_async;         /* draws appended to the batch */
      uint64_t draws_sync;          /* draws that went standalone + wait */
      uint64_t draw_phase_ns[LOONG_DRAW_PHASE_COUNT];
      uint64_t ib_append_dwords;    /* dwords copied into the batch IB */
      uint64_t batch_bo_highwater;  /* max batch residency entries seen */
      uint64_t residency_candidates;/* BO/resource add attempts */
      uint64_t residency_compares;  /* linear-scan comparisons they cost */
      uint64_t residency_unique;    /* candidates that were actually added */
      uint64_t residency_hits;      /* candidates already resident (deduped) */
      uint64_t residency_rejects;   /* candidates refused: the list is full */
      uint64_t cpu_map_waits;       /* CPU maps/clears that had to wait */
      uint64_t cpu_map_unrelated;   /* ... served without waiting (no ref) */
      uint64_t cpu_map_unsynchronized; /* ... served under UNSYNCHRONIZED */
      /* Resource access tracker: touches published to the screen-wide table,
       * waits that came from another context's submission, and reader-only
       * touches a CPU read skipped. */
      uint64_t map_calls;
      uint64_t map_path[LOONG_MAP_PATH_COUNT];
      uint64_t map_refused;
      uint64_t map_read;
      uint64_t map_write;
      uint64_t map_read_write;
      uint64_t map_unsynchronized;
      /* Discard flags are the decision inputs for the write-discard rename
       * (item 3): a discard map's previous contents are undefined, so the CPU
       * write does not have to wait for GPU readers once the backing store can
       * be renamed.  Counted separately to measure how much that saves. */
      uint64_t map_discard_whole;
      uint64_t map_discard_range;
      /* Write-discard renames that replaced the BO/VA pair instead of
       * waiting, and the bytes they re-backed. */
      uint64_t discard_renames;
      uint64_t discard_rename_bytes;
      uint64_t map_bytes;            /* bytes the caller asked to map */
      uint64_t map_conversion_bytes; /* ... of which the CPU decoded/encoded */
      uint64_t map_drain_ns;         /* time spent in the drain (sync helper) */
      /* Time spent allocating CPU-side temporaries: a map's staging buffer and
       * the CPU copy scratch.  They are the input to any transfer/scratch pool
       * decision, so the allocation cost stays visible on its own. */
      uint64_t scratch_alloc_ns;
      uint64_t bo_access_records;
      uint64_t bo_access_cross_ctx;
      uint64_t bo_access_read_skips;
      /* Argument arenas.  A pool that has to wait or steal is a bug by
       * construction, while "grew" is the normal answer to an empty free list.
       * Printed by LOONG_STAT_ARENA and in the draw summary. */
      uint64_t arena_created;
      uint64_t arena_reused;
      uint64_t arena_grown;
      uint64_t arena_retained;
      uint64_t arena_high_water;
      /* A draw needed more arenas than LOONG_ARG_MAX_BATCH_ARENAS (only with a
       * raised LOONG_BATCH_DRAWS) and was abandoned instead of wrapping. */
      uint64_t arena_overflow;
      /* Arenas destroyed to give a burst's slack back (the pool is grow-only
       * while the workload needs it, not for the context's lifetime). */
      uint64_t arena_destroyed;
      uint64_t arena_bytes;         /* resident bytes of argument arenas */
      /* High-water mark of ctx->in_flight_count. */
      uint64_t in_flight_high;
      /* Reclaim decisions: what authorised the reuse of an IB slot or an
       * in-flight record.  "Retired" means the kernel answered "the engine is
       * done with it" and nothing waited; a poll that does not retire falls
       * back to the blocking wait, which is the number this is meant to make
       * disappear. */
      uint64_t reclaim_polls;       /* non-blocking retirement queries */
      uint64_t reclaim_retired;     /* ... answered "retired" */

      uint64_t standalone_ib_allocs;/* one-off IB BO/VA allocations */
      /* Why a draw had to go standalone + wait.  One draw can trip several
       * conditions, so each condition it tripped is counted once and the
       * columns do not sum to draws_sync; with the fence wait per draw, the
       * frequent and expensive reasons stand out first. */
      uint64_t sync_reason[LOONG_SYNC_REASON_COUNT];
      uint64_t sync_wait_count;     /* synchronous waits that were timed */
      uint64_t sync_wait_ns;        /* total time inside those waits */
      uint64_t sync_wait_max_ns;    /* longest single wait */
      /* Batch-cut attribution: per-reason cut counts, the number of
       * submissions that carried blocks, and the deepest batch seen.  The
       * average draws/submit is ib_append_dwords divided by
       * LOONG_FULL_STATE_IB_DWORDS and by the submission count, and the depth
       * denominator is submissions rather than forced cuts + 1 because the
       * final flush submits the tail batch. */
      uint64_t batch_cut[LOONG_CUT_REASON_COUNT];
      uint64_t flush_site[LOONG_FLUSH_SITE_COUNT];
      uint64_t submissions;
      /* Submissions the kernel refused (ring full, residency, ...).  Every one
       * of them drops the draw that triggered it, so a nonzero count is a
       * bug report, not a statistic to average away. */
      uint64_t submit_failures;
   /* Drives the address audit (loong_debug_flags.audit_sample): the three check
    * sites run once per submission, not once per draw.  The state block is
    * built once per batch and reused, so auditing it per draw would cost
    * microseconds per draw for identical bytes; once per submission costs
    * nothing measurable and still covers every address the GPU receives. */
   unsigned audit_counter;
   bool audit_batch_done;
   /* The audit's own negative control has run (LOONG_AUDIT_SELFTEST). */
   bool audit_selftest_done;
      uint64_t batch_draws_max;
      /* Why the render-target-then-sample hazard resolved the way it did: an
       * in-stream segment (the intended path), a state that a segment already
       * covers, or a submission flush because no segment slot was left. */
      uint64_t batch_hazard_segment;
      uint64_t batch_hazard_covered;
      uint64_t batch_hazard_flush;
      /* Indirect buffers opened inside a submission instead of ending it
       * (loong_batch_segment_begin).  Read with submissions and flush_site: a
       * cut that became a segment does not appear as a submission. */
      uint64_t batch_segments;
      /* State-record form: records written as a sparse delta instead of a full
       * 512-dword block, the windows those deltas needed, and the dwords they
       * cost.  delta_dwords versus (full_records + delta_records) *
       * LOONG_BATCH_STATE_DWORDS is what the batch would have paid without the
       * delta form. */
      uint64_t full_records;
      uint64_t delta_records;
      uint64_t delta_dwords;
      uint64_t delta_windows;
      uint64_t delta_window_max;
      /* Border-table traffic: how many draws hold the per-VM table lock across
       * their submission, and how many entries they write.  A border sampler
       * forces the stand-alone submit + fence wait, so these decide whether an
       * immutable-entry protocol is worth building. */
      uint64_t border_draws;
      uint64_t border_entry_writes;
      /* Bytes written by the null_buffer re-zero.  The scratch is shared by
       * every absent UBO/SSBO slot and is only re-zeroed when a stage of the
       * draw can actually store into it, so this counter shows whether the
       * common no-SSBO draw pays the memset at all. */
      uint64_t null_buffer_zero_bytes;
      uint64_t null_buffer_zero_count;
      /* Fallback attribution, indexed by enum loong_fallback_kind. */
      uint64_t fallback_calls[LOONG_FALLBACK_KIND_COUNT];
      uint64_t fallback_work[LOONG_FALLBACK_KIND_COUNT];
      uint64_t fallback_ns[LOONG_FALLBACK_KIND_COUNT];
      /* ... and, for LOONG_FALLBACK_CLEAR, why the CPU fill was taken,
       * indexed by enum loong_clear_cpu_reason. */
      uint64_t clear_cpu_reason[LOONG_CLEAR_CPU_REASON_COUNT];
   } stats;
   bool lost;
   /* The first error a void-returning entry point (flush, transfer_unmap) hit.
    * Zero while the context is healthy; the flush refuses to hand out a fence
    * once it is set, so a client cannot see stale success.  See
    * loong_context_error.h. */
   int error;
   bool acceptance_unknown;
   bool query_flush;
   bool reset_observed;
   /* Query packets ride the next draw submission: begins are prepended, ends
    * appended.  The draw path sizes its IB for the worst case these lists can
    * carry, so the bound is named once instead of appearing as a bare 8 in two
    * places. */
#define LOONG_QUERY_LIST_MAX 8
   struct loong_query *pending_begin[LOONG_QUERY_LIST_MAX];
   unsigned pending_begin_count;
   struct loong_query *pending_end[LOONG_QUERY_LIST_MAX];
   unsigned pending_end_count;
   /* Queries between begin and end, for the blitter's
    * set_active_query_state suspension; the pre-suspension count is
    * sampled into the query's second slot and re-begun on resume. */
   struct loong_query *active_queries[LOONG_QUERY_LIST_MAX];
   unsigned active_query_count;
   struct loong_query *pending_partial[LOONG_QUERY_LIST_MAX];
   unsigned pending_partial_count;
   bool query_suspended;
   /* The stipple pattern texture content is stale; the upload is
    * deferred until POLYGON_STIPPLE is actually enabled (see
    * loong_stipple_update). */
   bool stipple_dirty;
   /* Conditional render (NV_conditional_render): evaluated CPU-side, so the
    * query bracket and the predicate draws are submitted separately. */
   struct pipe_query *cond_query;
   bool cond_invert;
   unsigned cond_mode;
   /* Streamout state: the bound transform-feedback targets (the first feeds the
    * slot-2 xfb descriptor at argument +0x20 and the SS kernel's store). */
   struct pipe_stream_output_target *so_targets[PIPE_MAX_SO_BUFFERS];
   unsigned so_target_count;
   /* Internal pass that captures vertex window positions through transform
    * feedback (line stipple path lengths). */
   bool stipple_measure_pass;
   bool stipple_measured;
   /* The GL_POINT/GL_POINT polygon mode workaround submits one draw twice with
    * complementary face culling: the rasterizer drops back-facing polygons of
    * a mixed-facing draw.  The flag stops the recursive submissions from
    * splitting again, the mask carries the extra cull the current pass adds to
    * the application's own. */
   bool polygon_point_split_active;
   unsigned polygon_point_extra_cull;
   /* Transform feedback records a quad as two triangles while a LINE/POINT
    * polygon mode rasterizes the native four-edge outline.  A single
    * expanded draw cannot do both (the triangle list adds the internal
    * diagonal to a line raster), so the draw is split: the native raster
    * pass runs with xfb_native_raster_pass set and no feedback target, then
    * the expanded record pass runs with xfb_record_pass set so its color
    * and depth writes are suppressed.  xfb_native_raster_pass also keeps
    * the raster pass out of the application's primitive queries. */
   bool xfb_native_raster_pass;
   bool xfb_record_pass;
   /* Phase already consumed before the segment currently being drawn: the
    * injected segment start is shifted backwards along the segment by it. */
   float stipple_offset[2];
   uint8_t stipple_major;
   bool so_dirty;
   /* Indexed xfb draws expand the vertex elements into invocation order
    * (the per-lane v0 carries the index value otherwise, which misplaces
    * the records).  The expansion stashes the per-element upload-buffer
    * descriptors here for the draw-argument packer and the residency
    * list; cleared after the draw submits. */
   struct pipe_resource *
      xfb_expand_resources[LOONG_MAX_VERTEX_ELEMENTS];
   uint64_t xfb_expand_addresses[LOONG_MAX_VERTEX_ELEMENTS];
   uint64_t xfb_expand_sizes[LOONG_MAX_VERTEX_ELEMENTS];
   unsigned xfb_expand_count;
   /* Original index upload for an indexed XFB draw rewritten to
    * non-indexed: the vertex stage reads gl_VertexID from it. */
   struct pipe_resource *xfb_index_resource;
   uint64_t xfb_index_address;
   uint64_t xfb_index_size;
   bool xfb_index_active;
   uint32_t xfb_record_base;
   uint32_t primitive_id_fixup;
   /* Tight-stride RGB8/RGB16 integer elements expanded to a padded
    * stride for the draw (the hardware mis-fetches 3-byte strides). */
   struct pipe_resource *
      tight_expand_resources[LOONG_MAX_VERTEX_ELEMENTS];
   uint64_t tight_expand_addresses[LOONG_MAX_VERTEX_ELEMENTS];
   uint64_t tight_expand_sizes[LOONG_MAX_VERTEX_ELEMENTS];
   unsigned tight_expand_strides[LOONG_MAX_VERTEX_ELEMENTS];
   unsigned tight_expand_count;
   /* Upload buffers retired mid-draw by the allocator while the current
    * expansion still references them; released after the draw's fence. */
   struct pipe_resource *
      xfb_expand_releases[LOONG_MAX_VERTEX_ELEMENTS];
   unsigned xfb_expand_release_count;
   struct pipe_resource *
      tight_expand_releases[LOONG_MAX_VERTEX_ELEMENTS];
   unsigned tight_expand_release_count;
};

static inline struct loong_context *
loong_context(struct pipe_context *pctx)
{
   return (struct loong_context *)pctx;
}

/* Bump the state generation.  Called by every pipe_context state setter; a
 * missed bump would let a cached per-state product go stale, so the setters
 * are the only writers. */
static inline void
loong_state_generation_bump(struct loong_context *ctx)
{
   ctx->state_generation++;
   ctx->draw_state_generation++;
}

/* For a setter that changes what the GPU reads through the argument region but
 * not a single word of the draw state object.  A constant-buffer bind only
 * moves the uniform data, and the descriptor roots in the state object already
 * point at that data, so keying the state-object cache on the full
 * state_generation would keep it from ever hitting in a scene that updates
 * uniforms per object. */
static inline void
loong_state_generation_bump_constants(struct loong_context *ctx)
{
   ctx->state_generation++;
}

struct pipe_context *loong_context_create(struct pipe_screen *screen,
                                          void *priv, unsigned flags);
void loong_context_clear_shader_pair(struct loong_context *ctx);
int loong_context_query_reset(struct pipe_context *pctx, uint32_t *state,
                              uint32_t *hangs);

#endif
