/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loong_debug.h"

#include <stdio.h>
#include <string.h>

#include "util/u_debug.h"

#include <stdlib.h>
#include <string.h>

struct loong_debug_flags loong_dbg;

#ifndef NDEBUG

/* Every helper below runs only from loong_debug_init(), i.e. exactly once
 * per screen creation.  Under NDEBUG the whole block disappears, so no
 * environment lookup is left in a release binary. */

static void
loong_debug_latch_bool(enum loong_dbg_flag flag, const char *name)
{
   if (debug_get_bool_option(name, false))
      loong_dbg.flags |= UINT64_C(1) << (uint32_t)flag;
}

/* The dump switches carry a path in their value, so presence is what
 * matters; the path is kept for the writer. */
static void
loong_debug_latch_path(enum loong_dbg_flag flag, const char *name,
                       const char **out_path)
{
   const char *value = debug_get_option(name, NULL);
   if (value) {
      loong_dbg.flags |= UINT64_C(1) << (uint32_t)flag;
      *out_path = value;
   }
}

/* Integer options keep an "unset" sentinel (-1) so the consumer can tell an
 * override from the native path; no separate bit is needed because the
 * sentinel is the set/unset state. */
static void
loong_debug_latch_int(const char *name, int unset, int *out)
{
   int64_t value = debug_get_num_option(name, unset);
   if (value != unset)
      *out = (int)value;
}

#endif /* !NDEBUG */

void
loong_debug_init(void)
{
   /* Class R: the only option honored in every build. */
   loong_dbg.batch_draws =
      (unsigned)debug_get_num_option("LOONG_BATCH_DRAWS",
                                     LOONG_BATCH_DRAW_DEFAULT);
   /* Argument arena reuse distance, in submissions.
    *
    * 0 = recycle an arena as soon as the submission that carried it retired
    * (the kernel fence, WAIT_CS - never the mapped word).  A vertex stage still
    * reads its block exactly one submission after the fence that names it, so
    * the margin is a correctness parameter: five is the shipped value and the
    * pool's reclaim rule documents the same number. */
   loong_dbg.arg_grace =
      (unsigned)debug_get_num_option("LOONG_ARG_GRACE", 5);
   loong_dbg.arg_arenas =
      (unsigned)debug_get_num_option("LOONG_ARG_ARENAS", 0);
   /* How much slack the free list may hold before the trim also fires on the
    * size trigger.  Larger keeps the pool bigger and creates fewer arenas.
    * The default is LOONG_ARG_FREE_SLACK (loong_batch.h); this file does not
    * include the pool header just for a constant, so the number is repeated
    * here and the header stays the one place the policy is described. */
   loong_dbg.arg_slack =
      (unsigned)debug_get_num_option("LOONG_ARG_SLACK", 2);
   loong_dbg.ib_pad = (unsigned)debug_get_num_option("LOONG_IB_PAD", 0);
   loong_dbg.stat_batchsize = debug_get_bool_option("LOONG_STAT_BATCHSIZE", false);
   loong_dbg.draw_mark = debug_get_bool_option("LOONG_DRAW_MARK", false);
   /* LOONG_CUBE_FACE_RANGE, default 0: the native CUBE descriptor (image type
    * 11), whose sampler keeps the face out of the coordinate derivative.
    * Binding the cube as a 6-layer 2D array instead makes a quad that straddles
    * a face boundary differentiate the layer, which lifts the LOD to the top of
    * the view window.  Arm 1 puts the face range in base/last_array, arm 2 is
    * the 2D_ARRAY descriptor the compiler's cube projection addresses.  See
    * loong_debug.h. */
   loong_dbg.cube_face_range =
      (unsigned)debug_get_num_option("LOONG_CUBE_FACE_RANGE", 0);
   if (loong_dbg.cube_face_range)
      fprintf(stderr,
              "loong: cube views as %s, face range %s base/last_array\n",
              loong_dbg.cube_face_range >= 2 ? "2D_ARRAY" : "CUBE",
              loong_dbg.cube_face_range >= 2 ? "with" : "only in");
   loong_dbg.dump_texdesc =
      debug_get_bool_option("LOONG_DUMP_TEXDESC", false);
   loong_dbg.trace_from_handle =
      debug_get_bool_option("LOONG_TRACE_FROM_HANDLE", false);
   loong_dbg.cube_face_depth =
      debug_get_bool_option("LOONG_CUBE_FACE_DEPTH", false);
   if (loong_dbg.cube_face_depth)
      fprintf(stderr, "loong: cube descriptors carry six layers in depth\n");
   if (loong_dbg.draw_mark)
      fprintf(stderr,
              "loong: per-draw progress marker armed (0x10 writeback per draw)\n");
   loong_dbg.ib_fault_dump = debug_get_option("LOONG_IB_FAULT_DUMP", NULL);
   loong_dbg.check_ib_tail = debug_get_bool_option("LOONG_IB_TAIL_CHECK", false);
   loong_dbg.park_unused_slots =
      (unsigned)debug_get_num_option("LOONG_PARK_UNUSED_SLOTS", 0);
   if (loong_dbg.park_unused_slots)
      fprintf(stderr,
              "loong: unused stage slots parked on the vertex record (mode %u)\n",
              loong_dbg.park_unused_slots);
   /* See loong_debug.h: a fault whose cause the driver picked, so the status
    * word is read against a known access type. */
   {
      const char *probe = debug_get_option("LOONG_PROBE_FAULT", NULL);
      const char *colon = probe ? strchr(probe, ':') : NULL;

      if (probe && colon) {
         char *end = NULL;
         const uint64_t addr = strtoull(colon + 1, &end, 16);

         if (end && end != colon + 1) {
            if (!strncmp(probe, "fetch:", 6))
               loong_dbg.fault_probe_mode = 1;
            else if (!strncmp(probe, "data:", 5))
               loong_dbg.fault_probe_mode = 2;
            else if (!strncmp(probe, "write:", 6))
               loong_dbg.fault_probe_mode = 3;
            if (loong_dbg.fault_probe_mode)
               loong_dbg.fault_probe_addr = addr;
         }
      }
      if (loong_dbg.fault_probe_mode)
         fprintf(stderr,
                 "loong: fault probe armed: %s at 0x%llx, exactly one draw\n",
                 loong_dbg.fault_probe_mode == 1 ? "instruction fetch"
                 : loong_dbg.fault_probe_mode == 2 ? "data (constant read)"
                 : "write (colour-buffer base)",
                 (unsigned long long)loong_dbg.fault_probe_addr);
   }
   /* See loong_debug.h: the poison asks the hardware, not the driver, whether
    * a retired submission's argument region is still read. */
   {
      const char *poison = debug_get_option("LOONG_POISON_ARG", NULL);

      if (poison && *poison) {
         char *end = NULL;
         const uint64_t addr = strtoull(poison, &end, 16);

         if (end && end != poison) {
            const char *when = debug_get_option("LOONG_POISON_WHEN", "retire");

            loong_dbg.poison_arg_addr = addr;
            loong_dbg.poison_arg_before_fence = when && !strcmp(when, "submit");
            fprintf(stderr,
                    "loong: argument poison armed at 0x%llx, %s the fence\n",
                    (unsigned long long)addr,
                    loong_dbg.poison_arg_before_fence ? "before" : "after");
         }
      }
   }
   loong_dbg.submit_timeline = debug_get_option("LOONG_SUBMIT_TIMELINE", NULL);
   loong_dbg.audit_sample =
      (unsigned)debug_get_num_option("LOONG_AUDIT_ADDR", 64);
   /* Say so once: the silence of a net is only evidence if the net is armed,
    * and a build that lost the check looks exactly like a build that found
    * nothing. */
   if (loong_dbg.audit_sample)
      fprintf(stderr,
              "loong: address audit armed (every submission, %s build)\n",
#ifdef NDEBUG
              "release"
#else
              "assert"
#endif
      );
   loong_dbg.ib_dump = debug_get_option("LOONG_IB_DUMP", NULL);
   loong_dbg.dump_args = debug_get_option("LOONG_DUMP_ARGS", NULL);
   loong_dbg.dump_imported =
      debug_get_bool_option("LOONG_DUMP_IMPORTED", false);
   loong_dbg.audit_selftest =
      debug_get_bool_option("LOONG_AUDIT_SELFTEST", false);
   loong_dbg.trace_submit = debug_get_bool_option("LOONG_TRACE_SUBMIT", false);
   loong_dbg.trace_mask = debug_get_bool_option("LOONG_TRACE_MASK", false);
   loong_dbg.asm_bin_prefix = debug_get_option("LOONG_ASM_BIN", NULL);

#ifndef NDEBUG
   /* The Class D defaults double as the "option not set" state: the int
    * options keep their sentinel and LOONG_DBG_VALUE() falls back to the
    * same number a release build compiles in. */
   STATIC_ASSERT(LOONG_DBG_FLAG_COUNT <= 64);
   loong_dbg.flags = 0;
   loong_dbg.dump_ib_path = NULL;
   loong_dbg.dump_bo_path = NULL;
   loong_dbg.nir_dump_path = NULL;
   loong_dbg.dump_state_path = NULL;
   loong_dbg.glsl_level = 330;
   loong_dbg.rt_depth = 1;
   loong_dbg.gs_layer_en = 1;
   loong_dbg.gs_pipe_layer = -1;
   loong_dbg.z16_hw = -1;
   loong_dbg.z16_tile = -1;
   loong_dbg.linear_2d = -1;
   loong_dbg.xdma_copy = 1;
   loong_dbg.clip_planes = 0;
   loong_dbg.mipmap_blit = 0;
   loong_dbg.scissor_gpu_clear = 1;
   loong_dbg.blit_gpu_copy = 1;
   loong_dbg.pair_cache = 1;
   loong_dbg.tex_desc_cache = 1;
   loong_dbg.tiling_mode = 0;
   loong_dbg.tile2_sampled = 0;
   loong_dbg.clear_async = 1;
   loong_dbg.border_no_sync = false;

   loong_debug_latch_path(LOONG_DBG_DUMP_IB, "LOONG_DUMP_IB",
                          &loong_dbg.dump_ib_path);
   loong_debug_latch_path(LOONG_DBG_DUMP_BO, "LOONG_DUMP_BO",
                          &loong_dbg.dump_bo_path);
   loong_debug_latch_bool(LOONG_DBG_DUMP_VB, "LOONG_DUMP_VB");
   loong_debug_latch_bool(LOONG_DBG_DUMP_CB, "LOONG_DUMP_CB");
   loong_debug_latch_bool(LOONG_DBG_DUMP_VP, "LOONG_DUMP_VP");
   loong_debug_latch_bool(LOONG_DBG_DUMP_FB, "LOONG_DUMP_FB");
   loong_debug_latch_bool(LOONG_DBG_DUMP_BLIT, "LOONG_DUMP_BLIT");
   loong_debug_latch_bool(LOONG_DBG_DUMP_QUERY, "LOONG_DUMP_QUERY");
   loong_debug_latch_bool(LOONG_DBG_DUMP_XFB, "LOONG_DUMP_XFB");
   loong_debug_latch_bool(LOONG_DBG_DUMP_XFER, "LOONG_DUMP_XFER");
   loong_debug_latch_bool(LOONG_DBG_DUMP_ASM, "LOONG_DUMP_ASM");
   loong_debug_latch_bool(LOONG_DBG_DUMP_CONSTS, "LOONG_DUMP_CONSTS");
   loong_debug_latch_bool(LOONG_DBG_DUMP_CLEAR, "LOONG_DUMP_CLEAR");
   loong_debug_latch_bool(LOONG_DBG_STAT_DRAW, "LOONG_STAT_DRAW");
   loong_debug_latch_bool(LOONG_DBG_STAT_TEXSIG, "LOONG_STAT_TEXSIG");
   loong_debug_latch_bool(LOONG_DBG_STAT_BATCHSIZE, "LOONG_STAT_BATCHSIZE");
   loong_debug_latch_bool(LOONG_DBG_STAT_ARENA, "LOONG_STAT_ARENA");
   /* The per-draw argument-region audit is a guard against a driver bug that
    * would wedge the device, not a product check: it walks every descriptor
    * slot of the region.  The unit tests call
    * loong_state_verify_argument_region() directly, so enabling it here only
    * re-runs it on every draw. */
   loong_debug_latch_bool(LOONG_DBG_VERIFY_ARGS, "LOONG_VERIFY_ARGS");
   loong_debug_latch_bool(LOONG_DBG_DEBUG_FORMAT, "LOONG_DEBUG_FORMAT");
   loong_debug_latch_bool(LOONG_DBG_SYNC_ALL, "LOONG_SYNC_ALL");
   loong_debug_latch_bool(LOONG_DBG_FLUSH_EVERY, "LOONG_FLUSH_EVERY");
   loong_debug_latch_bool(LOONG_DBG_NO_TEXSIG_FLUSH, "LOONG_NO_TEXSIG_FLUSH");
   loong_debug_latch_bool(LOONG_DBG_STIPPLE_CONST, "LOONG_STIPPLE_CONST");
   loong_debug_latch_bool(LOONG_DBG_NO_USWC, "LOONG_NO_USWC");
   loong_debug_latch_bool(LOONG_DBG_NO_SUBMIT, "LOONG_NO_SUBMIT");
   loong_debug_latch_bool(LOONG_DBG_DUMP_ARGS, "LOONG_DUMP_ARGS");
   loong_debug_latch_bool(LOONG_DBG_KEY_TRACE, "LOONG_KEY_TRACE");
   loong_debug_latch_bool(LOONG_DBG_BORDER_NO_SYNC, "LOONG_BORDER_NO_SYNC");
   loong_debug_latch_bool(LOONG_DBG_VERIFY_STATE, "LOONG_VERIFY_STATE");
   loong_debug_latch_bool(LOONG_DBG_VA0_DESCRIPTOR, "LOONG_VA0");
   loong_debug_latch_bool(LOONG_DBG_DUMP_SCRATCH, "LOONG_DUMP_SCRATCH");
   /* Both of these are nets whose *silence* is the result, so a run has to say
    * whether the net was armed at all.  LOONG_VERIFY_STATE rebuilds every
    * adopted state block and compares it word for word; LOONG_VERIFY_ARGS
    * re-packs and audits the whole argument region on every draw.  Neither
    * prints anything when it passes, so a mis-spelled flag would otherwise look
    * like a clean run. */
   if (LOONG_DBG(LOONG_DBG_VERIFY_STATE))
      fprintf(stderr,
              "loong: state-object self-check armed (every adopted draw is "
              "rebuilt and compared)\n");
   if (LOONG_DBG(LOONG_DBG_VERIFY_ARGS))
      fprintf(stderr,
              "loong: argument-region audit armed (every draw re-packs and "
              "audits the region)\n");
   loong_dbg.border_no_sync = LOONG_DBG(LOONG_DBG_BORDER_NO_SYNC);
   loong_debug_latch_path(LOONG_DBG_NIR_DUMP, "LOONG_NIR_DUMP",
                          &loong_dbg.nir_dump_path);
   loong_debug_latch_path(LOONG_DBG_DUMP_STATE, "LOONG_GL_DUMP_STATE",
                          &loong_dbg.dump_state_path);

   loong_debug_latch_int("LOONG_GLSL_LEVEL", 330, &loong_dbg.glsl_level);
   loong_debug_latch_int("LOONG_RT_DEPTH", 1, &loong_dbg.rt_depth);
   loong_debug_latch_int("LOONG_GS_LAYER_EN", 1, &loong_dbg.gs_layer_en);
   loong_debug_latch_int("LOONG_GS_PIPE_LAYER", -1, &loong_dbg.gs_pipe_layer);
   loong_debug_latch_int("LOONG_Z16_HW", -1, &loong_dbg.z16_hw);
   loong_debug_latch_int("LOONG_Z16_TILE", -1, &loong_dbg.z16_tile);
   loong_debug_latch_int("LOONG_LINEAR_2D", -1, &loong_dbg.linear_2d);
   loong_debug_latch_int("LOONG_XDMA_COPY", 1, &loong_dbg.xdma_copy);
   loong_debug_latch_int("LOONG_CLIP_PLANES", 0, &loong_dbg.clip_planes);
   loong_debug_latch_int("LOONG_MIPMAP_BLIT", 0, &loong_dbg.mipmap_blit);
   loong_debug_latch_int("LOONG_SCISSOR_GPU_CLEAR", -1,
                         &loong_dbg.scissor_gpu_clear);
   loong_debug_latch_int("LOONG_BLIT_GPU_COPY", -1,
                         &loong_dbg.blit_gpu_copy);
   loong_debug_latch_int("LOONG_PAIR_CACHE", -1, &loong_dbg.pair_cache);
   loong_debug_latch_int("LOONG_TEX_DESC_CACHE", -1, &loong_dbg.tex_desc_cache);
   loong_debug_latch_int("LOONG_TILING_MODE", -1, &loong_dbg.tiling_mode);
   loong_debug_latch_int("LOONG_TILE2_SAMPLED", -1, &loong_dbg.tile2_sampled);
   loong_debug_latch_int("LOONG_CLEAR_ASYNC", -1, &loong_dbg.clear_async);
#endif
}
