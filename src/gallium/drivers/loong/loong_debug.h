/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_DEBUG_H
#define LOONG_DEBUG_H

#include "util/log.h"

#include <stdbool.h>
#include <stdint.h>

/* Driver options are split into two classes.  Class R (runtime) is honored
 * in every build: only behaviour meant to be tunable in the field belongs
 * there (today the draw batch depth).  Class D (diagnostics) holds the
 * dump/stat knobs, is latched into a bit set and compiles away under NDEBUG:
 * LOONG_DBG() folds to a constant false, so the guarded blocks, their format
 * strings and the environment reads all leave a release binary.
 *
 * Every option is read exactly once, by loong_debug_init(), before any
 * capability or draw path: getenv() walks the whole environment and must not
 * run per draw.  One bit set keeps the diagnostic state in a single word and
 * makes a combined test one AND. */

enum loong_dbg_flag {
   LOONG_DBG_DUMP_IB = 0,      /* LOONG_DUMP_IB=<path> */
   LOONG_DBG_DUMP_BO,          /* LOONG_DUMP_BO=<path> */
   LOONG_DBG_DUMP_VB,          /* LOONG_DUMP_VB */
   LOONG_DBG_DUMP_CB,          /* LOONG_DUMP_CB */
   LOONG_DBG_DUMP_VP,          /* LOONG_DUMP_VP */
   LOONG_DBG_DUMP_FB,          /* LOONG_DUMP_FB */
   LOONG_DBG_DUMP_BLIT,        /* LOONG_DUMP_BLIT */
   LOONG_DBG_DUMP_QUERY,       /* LOONG_DUMP_QUERY */
   LOONG_DBG_DUMP_XFB,         /* LOONG_DUMP_XFB */
   LOONG_DBG_DUMP_XFER,        /* LOONG_DUMP_XFER */
   LOONG_DBG_DUMP_ASM,         /* LOONG_DUMP_ASM */
   LOONG_DBG_DUMP_CONSTS,      /* LOONG_DUMP_CONSTS */
   LOONG_DBG_DUMP_CLEAR,       /* LOONG_DUMP_CLEAR: trace clear/buffer setup */
   LOONG_DBG_STAT_DRAW,        /* LOONG_STAT_DRAW */
   LOONG_DBG_STAT_TEXSIG,      /* LOONG_STAT_TEXSIG */
   LOONG_DBG_STAT_BATCHSIZE,   /* LOONG_STAT_BATCHSIZE */
   LOONG_DBG_STAT_ARENA,       /* LOONG_STAT_ARENA: argument arena pool */
   LOONG_DBG_DEBUG_FORMAT,     /* LOONG_DEBUG_FORMAT */
   LOONG_DBG_SYNC_ALL,         /* LOONG_SYNC_ALL */
   LOONG_DBG_FLUSH_EVERY,      /* LOONG_FLUSH_EVERY */
   LOONG_DBG_NO_TEXSIG_FLUSH,  /* LOONG_NO_TEXSIG_FLUSH: may corrupt */
   LOONG_DBG_STIPPLE_CONST,    /* LOONG_STIPPLE_CONST: pin stipple phase */
   LOONG_DBG_NO_USWC,          /* LOONG_NO_USWC: disable WC MSAA mappings */
   LOONG_DBG_NO_SUBMIT,        /* LOONG_NO_SUBMIT: build IBs, never submit */
   LOONG_DBG_DUMP_ARGS,        /* LOONG_DUMP_ARGS: per-draw argument region */
   LOONG_DBG_KEY_TRACE,        /* LOONG_KEY_TRACE: variant-key/sampler dumps */
   LOONG_DBG_NIR_DUMP,         /* LOONG_NIR_DUMP=<path> */
   LOONG_DBG_DUMP_STATE,       /* LOONG_GL_DUMP_STATE=<path> */
   LOONG_DBG_BORDER_NO_SYNC,   /* LOONG_BORDER_NO_SYNC: no border wait */
   LOONG_DBG_VERIFY_ARGS,      /* LOONG_VERIFY_ARGS: per-draw argument audit */
   LOONG_DBG_VERIFY_STATE,     /* LOONG_VERIFY_STATE: replay the batch and
                                * compare with the built state block; a
                                * mismatch refuses the draw */
   LOONG_DBG_VA0_DESCRIPTOR,   /* LOONG_VA0: report descriptors whose GPU
                                * address is 0 - the MMU faults at VA 0 for
                                * every thread that reads one */
   LOONG_DBG_DUMP_SCRATCH,     /* LOONG_DUMP_SCRATCH: vertex scratch staging -
                                * the vertex id range a draw sizes its region
                                * by, and why a draw was refused */
   LOONG_DBG_FLAG_COUNT,
};

/* Runtime messages.  Errors and warnings every build must be able to report go
 * through Mesa's log (tag "loong"), so MESA_LOG_LEVEL can silence them and the
 * prefix is uniform; dump/stat output stays on LOONG_DBG() and is compiled out
 * of release builds.  MESA_LOG_PREFIX selects whether the level
 * word is printed ("loong: error: ..." by default, "loong: ..." with
 * MESA_LOG_PREFIX=tag). */
#define LOONG_LOG_TAG "loong"
#define loong_loge(fmt, ...) \
   mesa_log(MESA_LOG_ERROR, LOONG_LOG_TAG, fmt, ##__VA_ARGS__)
#define loong_logw(fmt, ...) \
   mesa_log(MESA_LOG_WARN, LOONG_LOG_TAG, fmt, ##__VA_ARGS__)
#define loong_logi(fmt, ...) \
   mesa_log(MESA_LOG_INFO, LOONG_LOG_TAG, fmt, ##__VA_ARGS__)

#ifdef NDEBUG
/* Diagnostics are compiled out of release builds: every bit test is a
 * constant false and every value override folds to its native default, so the
 * guarded bodies dead-strip together with their format strings. */
#define LOONG_DBG(flag) (false)
#define LOONG_DBG_VALUE(field, dflt) (dflt)
#else
#define LOONG_DBG(flag) \
   ((loong_dbg.flags & (UINT64_C(1) << (uint32_t)(flag))) != 0)
#define LOONG_DBG_VALUE(field, dflt) (loong_dbg.field)
#endif

struct loong_debug_flags {
   /* Class R: always compiled in, always honored. */
   /* LOONG_BATCH_DRAWS: draws a single submission may carry.  0 (the default)
    * means "as many as the ring allows", i.e. LOONG_BATCH_DRAW_CAPACITY.  Read
    * through loong_batch_draws_cap() by both cut sites so they cannot drift
    * apart.  It is the only knob that changes how many submissions a frame
    * makes without changing what they contain. */
   unsigned batch_draws;
   /* LOONG_ARG_GRACE: submissions that must retire after the one that filled an
    * arena before the pool may recycle it.  The only knob that touches the
    * reuse distance, expressed in submissions because the fence leads the
    * graphics pipe by that much: a block is still read one submission after
    * the fence that names it, so the margin is a correctness parameter.
    * Default 5.  0 recycles on the submission's own fence. */
   unsigned arg_grace;
   /* LOONG_ARG_ARENAS: debugging ceiling on the arena pool.  0 (the default)
    * means unlimited growth.  A value makes the pool report and abandon the
    * draw at the ceiling instead of growing - a way to expose a missing growth
    * path, never a way to make the driver wait. */
   unsigned arg_arenas;
   /* LOONG_ARG_SLACK: how many free arenas above LOONG_ARG_FREE_TARGET the pool
    * may keep before the trim fires early (the size trigger).  It is the
    * memory/churn trade-off: a larger slack keeps the pool bigger and creates
    * fewer arenas.  Default LOONG_ARG_FREE_SLACK (2). */
   unsigned arg_slack;
   /* LOONG_IB_PAD: idle dwords appended behind every submitted buffer's end
    * command.
    *
    * The command processor stops at the end command, so those dwords are never
    * executed: the pad changes how many bytes a submission hands the ring and
    * nothing else.  Padding holds the draws, the batch depth and the state
    * constant and varies only the length, which separates a bad field the
    * driver writes from a ring or command-processor limit.  Clamped to leave a
    * full record's room in a segment (loong_batch_tail_dwords). */
   unsigned ib_pad;
   /* LOONG_STAT_BATCHSIZE: print one line per 1024 submissions with the count,
    * the average and the deepest batch, in dwords.
    *
    * Class R on purpose: a release build compiles every LOONG_DBG() statistic
    * out, and what a submission carries is a fact about the submission, not a
    * diagnostic for a human. */
   bool stat_batchsize;
   /* LOONG_DRAW_MARK: append a writeback packet behind every draw's state
    * record that stores that draw's ordinal in a small per-context BO.
    *
    * A fault record names an address and nothing that says which record the
    * command processor ran last.  A writeback packet is the one shape that
    * answers it, and the BO keeps the value across a fault because a
    * protection fault stalls the pipeline instead of unwinding it.
    *
    * Class R: it changes what a submission contains, so it must not be
    * compiled out.  Cost: four dwords per draw on a ~25-dword record. */
   bool draw_mark;
   /* LOONG_CUBE_FACE_RANGE: how a cube sampler view is described to the
    * sampler.  0 = native CUBE descriptor with base/last_array 0/0, 1 = native
    * CUBE with the view's face range, 2 = the 2D array over the six faces.
    *
    * Default 0: with the native CUBE type the sampler keeps the face out of
    * the coordinate derivative, while binding the cube as a 6-layer array makes
    * a quad that straddles a face boundary differentiate the layer and lift the
    * LOD to the top of the view window.  Arm 2 is what the compiler's cube
    * projection addresses: cube samples are rewritten into 2D-array fetches
    * whose third coordinate is the projected face, and that layer needs the
    * array descriptor.  Release visible. */
   unsigned cube_face_range;
   /* LOONG_DUMP_TEXDESC: print one line per bound texture descriptor (slot,
    * target, address, extent, pitch, base/last array, level range, type).
    * Release visible: whether the descriptor the sampler reads is the one this
    * packer built cannot be answered from a debug build alone. */
   bool dump_texdesc;
   /* LOONG_CUBE_FACE_DEPTH: describe a cube's six layers in the descriptor's
    * depth field instead of the 1 a cube resource reports for depth0.  depth is
    * the field that can clamp a per-face index: with depth 1 the hardware sees
    * a one-layer image, which is what "every face reads layer 0" looks like.  A
    * separate arm so depth and the array range are not confounded. */
   bool cube_face_depth;
   /* LOONG_TRACE_FROM_HANDLE: name the gate that refused a winsys handle
    * import.  eglCreateImageKHR only reports EGL_BAD_ALLOC, so without this
    * a rejected dma-buf format is indistinguishable from a rejected layout. */
   bool trace_from_handle;
   /* LOONG_IB_FAULT_DUMP=<path>: on the first submission failure after a fault,
    * append the batch that was executing - its segment table and every dword of
    * every segment - to that path.
    *
    * Separate from LOONG_IB_DUMP on purpose: the append-time dump writes every
    * record of every submission and that much I/O can change whether the fault
    * happens at all, while this one costs nothing until a submission fails,
    * which is when the bytes are the only evidence.  Release-visible. */
   const char *ib_fault_dump;
   /* LOONG_IB_TAIL_CHECK: verify every submitted buffer carries exactly one
    * end command and that it is the last dword.  A stray one means the stream
    * is cut in the middle - either the draws behind it never ran, or the
    * command processor read the dwords after it as packets, and a state dword
    * whose low byte is 0x80 is the indirect-buffer opcode.  Class R. */
   bool check_ib_tail;
   /* LOONG_PROBE_FAULT=fetch:<hex> | data:<hex>: hand exactly one draw of this
    * process an address nothing maps, of a named kind, and then never again.
    *
    * The fault status word only separates an instruction fetch from a data
    * access when the cause is known, and a natural fault does not say which it
    * is.  A fault whose cause the driver chose does: one draw whose fragment
    * entry names an unmapped address is an instruction fetch by construction,
    * one whose constant-descriptor root names the same address is a data
    * access.  Same address, two causes, one variable.
    *
    * 0 = off.  Class R. */
   unsigned fault_probe_mode; /* 0 off, 1 instruction fetch, 2 data */
   uint64_t fault_probe_addr;
   /* LOONG_POISON_ARG=<hex> (LOONG_POISON_WHEN=retire|submit): overwrite every
    * address field of one argument region with an unmapped address, so that a
    * device read of that region after this point becomes a protection fault at
    * the value this driver chose.
    *
    * It answers one question directly: after a submission's fence has
    * signalled, does the device still read the memory that submission used?
    * "retire" (default) poisons the region of a submission that has just
    * retired and leaves it until the next one retires, so the poison is live
    * exactly in the window where a late read would land; "submit" poisons the
    * region being handed to the kernel, which must fault - the detector's
    * self-check.  0 = off. */
   uint64_t poison_arg_addr;
   bool poison_arg_before_fence;
   /* LOONG_PARK_UNUSED_SLOTS=0|1|2: what a stage slot this draw does not run
    * is left holding.
    *
    * 0 = an all-zero Shader Info record.  That record's kernel_entry is 0, so a
    * hardware prefetch (or the slot-launch race documented for the VS slot in
    * loong_shader_abi.c) that takes it fetches instructions at VA 0 - the one
    * address a client VM never maps - and the kernel's only answer is a
    * quarantine and a reset.  The record audit cannot see it: the exempt
    * records are exactly the zero ones.  1 = park the geometric slots (GS, SS)
    * on the vertex program's own record, the shape the VS slot carries.  2 =
    * also write the HS slot.  Class R. */
   unsigned park_unused_slots;
   /* File the per-submission submit/retire timeline is appended to at exit
    * (LOONG_SUBMIT_TIMELINE).  The client measures both timestamps itself, so
    * a fault can be attributed to "in flight at that instant" or to "retired
    * at least N us earlier" without kernel instrumentation. */
   const char *submit_timeline;
   /* LOONG_AUDIT_ADDR: check every GPU address a submission hands the hardware
    * (state block, emitted record, argument-region tables) and name the field
    * when one of them is an address nothing maps.
    *
    * 0 = off, N = audit one draw in N, 1 = audit every draw.  The default is a
    * sampled net rather than off: a fault that appears once per boot is only
    * seen by a net that is always armed, and at one draw in 64 the cost does
    * not measure.  Latched once - the check sites run per draw. */
   unsigned audit_sample;
   /* LOONG_IB_DUMP=<path>: append every submission's command stream to that
    * file, one header per submission.  A fault kills the GPU inside a
    * submission and the slot is rewritten afterwards, so a copy written on the
    * way in is the only record of what the command processor was given. */
   const char *ib_dump;
   /* LOONG_AUDIT_SELFTEST: prove the address audit is not blind.  The first
    * submission of a process drops one argument site's high word, runs the
    * audit over that block, prints PASS/FAIL and refuses to submit it: a net
    * whose silence is treated as evidence has to be tested against a fault it
    * is supposed to catch. */
   bool audit_selftest;
   /* LOONG_DUMP_ARGS=<path>: append the argument region (resource descriptor
    * table) of every submission into a pre-mapped ring file, so the tables a
    * shader indexes can be inspected at the moment a fault is reported. */
   const char *dump_args;
   /* LOONG_DUMP_IMPORTED: describe every imported colour target once - the one
    * surface no audit covers - so its descriptor can be compared with the range
    * the import actually mapped. */
   bool dump_imported;
   /* LOONG_TRACE_SUBMIT: print the exact BO set every submission hands the
    * kernel.  Unconditional (not LOONG_DBG) because the question it answers -
    * "was the BO the GPU faulted on ever in a residency list?" - must be
    * answerable in a release build too. */
   bool trace_submit;
   /* LOONG_TRACE_MASK: print the texture mask each stage consumes, i.e. the
    * textures a submission can sample while holding no pipe_resource
    * reference. */
   bool trace_mask;
   /* LOONG_ASM_BIN=<prefix>: write each compiled stage's machine code to
    * <prefix>.stage<N>.  Deliberately release-build visible: a release build
    * has no LOONG_DBG() instrumentation, and this is how a compiled stage is
    * inspected offline. */
   const char *asm_bin_prefix;

   /* The dump writers read their path directly.  Under NDEBUG the init
    * leaves both NULL, LOONG_DBG(LOONG_DBG_DUMP_IB/BO) folds to false, and
    * the compiler drops the whole guarded block. */
   const char *dump_ib_path;
   const char *dump_bo_path;
   /* LOONG_NIR_DUMP and LOONG_GL_DUMP_STATE carry a path too, latched here
    * like every other option so they are read exactly once. */
   const char *nir_dump_path;
   const char *dump_state_path;

#ifndef NDEBUG
   /* Class D state.  Absent from a release build; LOONG_DBG_VALUE() then
    * yields the native default and nothing here is ever written. */
   uint64_t flags;          /* bit set of enum loong_dbg_flag */
   unsigned glsl_level;     /* LOONG_GLSL_LEVEL, default 330 */
   unsigned rt_depth;       /* LOONG_RT_DEPTH attachment depth, default 1 */
   int gs_layer_en;         /* LOONG_GS_LAYER_EN, default 1 */
   int gs_pipe_layer;       /* LOONG_GS_PIPE_LAYER, default -1 (unset) */
   int z16_hw;              /* LOONG_Z16_HW, default -1 (native carrier) */
   int z16_tile;            /* LOONG_Z16_TILE, default -1 (tiling 2) */
   /* LOONG_LINEAR_2D, default 1.  Lay single-level colour 2D images out
    * linearly instead of in Morton tile-2 (loong_linear_2d_layout).  The
    * sampler and the render target both take the tiling index from the
    * resource, and linear is the only layout the copy engine can express, so
    * this is what turns a pixel-buffer-object transfer into a DMA copy.  0
    * restores the tile-2 layout.  Diagnostics class: a release build keeps
    * the linear default. */
   int linear_2d;
   /* LOONG_XDMA_COPY, default 1.  0 keeps every buffer and image copy on the
    * CPU path: the control for anything that only happens with the copy engine
    * in the stream. */
   int xdma_copy;
   /* LOONG_CLIP_PLANES, default 0.  Override for the advertised
    * GL_MAX_CLIP_DISTANCES, so the geometry path's clip handling can be
    * reached in GL.  Diagnostics class: a release build always advertises 0,
    * which is the value this driver supports. */
   unsigned clip_planes;
   /* LOONG_MIPMAP_BLIT, default 0.  0 keeps the util_blitter mipmap path
    * off, so the state tracker generates those levels with
    * _mesa_generate_mipmap; 1 enables it (see loong_generate_mipmap).  A
    * diagnostic: a release build always compiles in the default. */
   int mipmap_blit;
   /* LOONG_SCISSOR_GPU_CLEAR, default 1.  1 routes a scissored pipe->clear
    * through the blitter's scissor-enabled meta draw
    * (util_blitter_clear_scissor); 0 keeps the CPU per-pixel fill.  A
    * diagnostic rather than a product option: the CPU fill is the reference for
    * the scissored clear, so one build can compare the GPU rectangle against
    * loong_clear_cpu's pixel writes without patching the driver. */
   int scissor_gpu_clear;
   /* LOONG_BLIT_GPU_COPY, default 1.  1 runs an exact 1:1 same-format RGBA8
    * blit as a sampled GPU blit (util_blitter_blit); 0 forces the
    * transfer/meta copy path, which detiles both sides through CPU mappings
    * on every call.  A diagnostic: the copy path is the bit-exactness
    * reference for the sampled route, and a release build compiles in the
    * sampled default. */
   int blit_gpu_copy;
   /* LOONG_PAIR_CACHE, default 1.  1 lets a draw that repeats its shader keys
    * under an unchanged state generation reuse the prepared shader pair
    * (loong_prepared_pair_cache); 0 bypasses the cache and resolves the pair
    * from the variant lists.  A diagnostic, not a product option: the slow path
    * stays correct on its own. */
   int pair_cache;
   /* LOONG_TEX_DESC_CACHE, default 1.  Reuse the packed texture descriptor
    * while its view, sampler and resource address are unchanged; 0 repacks
    * every slot. */
   int tex_desc_cache;
   /* LOONG_TILING_MODE, default 0.  The colour-buffer descriptor has a 4-bit
    * tiling field; only MSAA attachments are known to set it (tiling=2 with 4x
    * backing), and what a single-sample surface should carry is not
    * established, so this overrides the field for one run.  Not a product
    * option. */
   int tiling_mode;
   /* LOONG_TILE2_SAMPLED, default 0.  The tile2 layout is only chosen for
    * render targets, so a texture that is only ever sampled is linear - and a
    * bilinear tap on a linear surface touches one cache line per row.  1 also
    * takes the tiled layout for sampler-visible 2D resources. */
   int tile2_sampled;
   /* LOONG_CLEAR_ASYNC, default 1.  The blitter clear meta-draws join the
    * async batch.  A clear record batched together with the occlusion-query
    * packets that bracket it raised VM_CONTEXT1_PROTECTION_FAULT and a ring
    * timeout while the query draw carried no sync reason of its own; the
    * query-packet draw now carries one (sync_query_packet), so a clear can no
    * longer share a submission with a packet-carrying draw.  0 restores the
    * synchronous path. */
   int clear_async;
   /* LOONG_BORDER_NO_SYNC: when set, a draw that holds the border-table lock
    * no longer forces the stand-alone submit and fence wait, while the lock
    * itself is still taken.  It asks whether a CPU rewrite of the table for the
    * next draw can corrupt one that is still sampling its entries. */
   bool border_no_sync;
#endif
};

/* Default when LOONG_BATCH_DRAWS is unset: 0 means "let the ring decide", i.e.
 * LOONG_BATCH_DRAW_CAPACITY. */
#define LOONG_BATCH_DRAW_DEFAULT 0

/* Hardest ceiling on the draws one submission may carry.  It is no longer an
 * argument-memory bound: an arena is sized for a full-depth batch and a deeper
 * one continues in a second arena, so this is only a guard against a knob value
 * that would make a single submission absurdly large. */
#define LOONG_BATCH_DRAW_LIMIT 128

extern struct loong_debug_flags loong_dbg;

/* Draws one submission may carry.  Unset: the caller's capacity bound, which is
 * the operating point.  Set: exactly what the knob asks for, up to
 * LOONG_BATCH_DRAW_LIMIT draws.  Both places that end a batch consult this -
 * loong_batch_append()'s capacity check and the draw path's segment decision -
 * because a batch cut in one and not the other gives two different depths for
 * one configuration.  The knob can both lower and raise the cap, so an arm can
 * vary the record count independently of the bytes they cost. */
static inline unsigned
loong_batch_draws_cap(unsigned capacity)
{
   const unsigned limit = LOONG_BATCH_DRAW_LIMIT;

   if (!loong_dbg.batch_draws)
      return capacity;
   return MIN2(loong_dbg.batch_draws, limit);
}

/* Latches every option exactly once.  Called by the screen create before any
 * capability or draw path runs; the process environment is never re-scanned
 * afterwards. */
void loong_debug_init(void);

#endif
