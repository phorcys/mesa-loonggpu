/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Loop selection tests. */

#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_compiler.h"
#include "lco_eval.h"
#include "lco_gather.h"
#include "lco_isel.h"
#include "lco_nir_internal.h"
#include "lco_pack.h"
#include "lco_passes.h"
#include "lco_streamout.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

#include <stdio.h>
#include <stdlib.h>
#include "lco_test_util.h"
#include "lco_test_shared.h"

/* Each invocation writes its own word once per trip. The invocation with a
 * zero bound must leave the original word alone. */
void
test_mirrored_loop_stores(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "mirrored loop exit");
   b.shader->info.workgroup_size[0] = LCO_EVAL_LANES;
   nir_def *lane = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *address = nir_ishl_imm(&b, lane, 2);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_block *entry = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_cursor_current_block(b.cursor);
   nir_phi_instr *trip = nir_phi_instr_create(b.shader);
   nir_def_init(&trip->instr, &trip->def, 1, 32);
   nir_phi_instr_add_src(trip, entry, zero);
   nir_if *live = nir_push_if(&b, nir_ult(&b, &trip->def, lane));
   nir_store_ssbo(&b, &trip->def, zero, address, .align_mul = 4, .write_mask = 1);
   nir_push_else(&b, live);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, live);
   nir_def *next = nir_iadd_imm(&b, &trip->def, 1);
   nir_phi_instr_add_src(trip, nir_cursor_current_block(b.cursor), next);
   nir_instr_insert(nir_before_block(header), &trip->instr);
   nir_pop_loop(&b, loop);
   nir_validate_shader(b.shader, "mirrored loop input");

   char error[192] = {0};
   struct lco_cf_canon_stats stats;
   nir_shader *probe = nir_shader_clone(NULL, b.shader);
   expect(lco_nir_canonicalize_cf(probe, &stats, error, sizeof(error)), error);
   expect(stats.repairs == 1, "the mirrored terminator requires one repair");
   ralloc_free(probe);

   for (unsigned mode = 0; mode < 2; ++mode) {
      nir_shader *shader = nir_shader_clone(NULL, b.shader);
      if (mode)
         setenv("LCO_CF_CANON", "1", 1);
      else
         unsetenv("LCO_CF_CANON");
      struct lco_binary from_nir = {0};
      expect(lco_compile_shader_nir(shader, NULL, &from_nir) == LCO_SUCCESS,
             from_nir.error);
      nir_validate_shader(shader, "after normalizing the mirrored loop");
      struct lco_program program = {0};
      struct lco_binary binary = {0};
      expect(lco_select_program(shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS, error);
      expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
      expect(binary.code_size == from_nir.code_size &&
             !memcmp(binary.code, from_nir.code, binary.code_size),
             "evaluated program reproduces the selected compiler policy");
      struct lco_eval state;
      lco_eval_init(&state, 0);
      for (unsigned i = 0; i < LCO_EVAL_LANES; ++i) {
         state.vgpr[0][i] = i;
         state.memory[i] = UINT32_MAX;
      }
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned i = 0; i < LCO_EVAL_LANES; ++i)
         expect(state.memory[i] == (i ? i - 1 : UINT32_MAX),
                "each invocation leaves the value from its last iteration");
      lco_binary_finish(&from_nir);
      lco_binary_finish(&binary);
      lco_program_finish(&program);
      ralloc_free(shader);
   }
   /* Keep the predecessor sets and the two arms intact. Only the order of
    * the executable successors disagrees with the structured if. */
   nir_block *then_arm = nir_if_first_then_block(live);
   nir_block *else_arm = nir_if_first_else_block(live);
   header->successors[0] = else_arm;
   header->successors[1] = then_arm;
   expect(!lco_nir_canonicalize_cf(b.shader, &stats, error, sizeof(error)) &&
          strstr(error, "successors") && stats.repairs == 0,
          "the canonicalizer detects a swapped input edge before repairing the if");
   ralloc_free(b.shader);
}

/* The lane-mask spill slot reuse rule compares linear (layout) intervals and
 * then looks for a backward successor only INSIDE the two values' span.  A path
 * that leaves the span and comes back through a later block is invisible to
 * it - reuse there overwrites a saved mask before its reload reads it.  The full CFG exposes the path to that reader.
 *
 *   b0: cb -> b3 (fallthrough b1)      b4: b 2   (back into the span)
 *   b1: b 4        b2: b 4        b3: b 4
 */
void
test_spill_slot_reuse_blind_spot(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *b0 = lco_program_create_block(&program);
   struct lco_block *b1 = lco_program_create_block(&program);
   struct lco_block *b2 = lco_program_create_block(&program);
   struct lco_block *b3 = lco_program_create_block(&program);
   struct lco_block *b4 = lco_program_create_block(&program);
   expect(b0 && b1 && b2 && b3 && b4,
          "create the slot-reuse reachability fixture");

   struct lco_builder builder = lco_builder_init(&program, b0);
   expect(lco_build_cb(&builder, lco_fixed(LCO_REG_SGPR, 0), lco_constant(3)),
          "branch to the later save block");
   builder = lco_builder_init(&program, b1);
   expect(lco_build_b(&builder, lco_constant(4)), "b1 leaves the span");
   builder = lco_builder_init(&program, b2);
   expect(lco_build_b(&builder, lco_constant(4)), "b2 leaves the span");
   builder = lco_builder_init(&program, b3);
   expect(lco_build_b(&builder, lco_constant(4)), "b3 leaves the span");
   builder = lco_builder_init(&program, b4);
   expect(lco_build_b(&builder, lco_constant(2)),
          "b4 jumps back into the earlier interval");

   expect(lco_spill_block_reaches_range(&program, 3, 1, 2),
          "a save in bb3 does reach the earlier interval through bb4");
   expect(lco_spill_block_reaches_range(&program, 2, 1, 2),
          "a block inside the interval counts as reaching it");
   expect(lco_spill_block_reaches_range(&program, 1, 4, 4),
          "reachability also answers the forward case");
   expect(!lco_spill_block_reaches_range(&program, 3, 0, 0),
          "an unreachable entry block stays unreachable");
   lco_program_finish(&program);
}
