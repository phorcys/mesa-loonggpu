/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Loop selection tests. */

#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_compiler.h"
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

void
test_loop_live_lane_masks_grow_spill_slots(void)
{
   char error[160];
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *header = lco_program_create_block(&program);
   struct lco_block *body = lco_program_create_block(&program);
   struct lco_block *exit = lco_program_create_block(&program);
   expect(header && body && exit, "create the loop spill-slot fixture");

   enum { LIVE_MASKS = 22 };
   struct lco_index masks[LIVE_MASKS];
   struct lco_builder builder = lco_builder_init(&program, header);
   for (unsigned i = 0; i < LIVE_MASKS; ++i) {
      masks[i] = lco_temp(&program, LCO_REG_LANE_MASK);
      expect(lco_build_v_add_i32(&builder, lco_temp(&program, LCO_REG_VGPR),
                                 masks[i], lco_fixed(LCO_REG_VGPR, 0),
                                 lco_fixed(LCO_REG_VGPR, 1)),
             "define a mask that stays live through the loop body");
   }
   expect(lco_build_b(&builder, lco_constant(1)),
          "enter the loop body after defining the masks");

   builder = lco_builder_init(&program, body);
   for (unsigned i = 0; i < LIVE_MASKS; ++i)
      expect(lco_build_v_add_i32(&builder, lco_temp(&program, LCO_REG_VGPR),
                                 lco_temp(&program, LCO_REG_LANE_MASK), masks[i],
                                 lco_fixed(LCO_REG_VGPR, 2)),
             "consume a loop-carried mask");
   expect(lco_build_cb(&builder, lco_fixed(LCO_REG_SGPR, 0),
                       lco_constant(0)),
          "loop back after the final mask use");

   builder = lco_builder_init(&program, exit);
   expect(lco_build_exit(&builder), "terminate the loop spill-slot fixture");
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate the loop spill-slot fixture");
   expect(lco_spill_lane_masks(&program, error, sizeof(error)),
          "spill the loop-carried mask pressure");

   const struct lco_spill_slot_stats stats = count_spill_slots(&program);
   expect(stats.saves > 16 && stats.slots > 16,
          "loop-carried masks grow beyond the inline spill-slot table");
   lco_program_finish(&program);
}

void
test_loop_phi_copy_contract(void)
{
   /* A loop induction phi has one copy per predecessor: the preheader copy
    * and the back-edge copy live in a later block while the loop header
    * reads the temporary earlier.  Copy propagation must not fold the
    * initial copy's value into the header (the iteration variable would
    * degenerate to a constant) and DCE must not remove the back-edge copy
    * even though its uses precede it in linear order. */
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);

   /* BB0: preheader. */
   struct lco_block *preheader = lco_program_create_block(&program);
   expect(preheader != NULL, "create loop preheader");
   struct lco_builder builder = lco_builder_init(&program, preheader);
   struct lco_index induction = lco_temp(&program, LCO_REG_SGPR);
   struct lco_index iters = lco_temp(&program, LCO_REG_SGPR);
   struct lco_instr *init_copy =
      append_copy(&builder, induction, lco_constant(0));
   append_copy(&builder, iters, lco_constant(3));
   expect(lco_build_b(&builder, lco_constant(1)), "preheader branch");

   /* BB1: loop header; the condition consumes the induction phi. */
   struct lco_block *header = lco_program_create_block(&program);
   expect(header != NULL, "create loop header");
   builder = lco_builder_init(&program, header);
   struct lco_index iters_alias = lco_temp(&program, LCO_REG_SGPR);
   append_copy(&builder, iters_alias, iters);
   struct lco_index cond = lco_temp(&program, LCO_REG_SGPR);
   struct lco_instr *condition =
      lco_build_s_cmp_ge_i32(&builder, cond, induction, iters_alias);
   expect(condition != NULL, "loop condition compare");
   expect(lco_build_cb(&builder, cond, lco_constant(2)), "loop condition branch");

   /* BB2: loop body back edge; increment and write the induction phi. */
   struct lco_block *back_edge = lco_program_create_block(&program);
   expect(back_edge != NULL, "create loop back edge");
   builder = lco_builder_init(&program, back_edge);
   struct lco_index next = lco_temp(&program, LCO_REG_SGPR);
   struct lco_instr *increment =
      lco_build_s_add_imm_i32(&builder, next, induction, lco_constant(1));
   expect(increment != NULL, "loop induction increment");
   struct lco_instr *back_copy = append_copy(&builder, induction, next);
   expect(lco_build_b(&builder, lco_constant(1)), "loop back-edge branch");

   char error[160];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate loop fixture");
   expect(lco_optimize_program(&program) == LCO_SUCCESS,
          "optimize loop fixture");
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate optimized loop fixture");

   /* The back-edge phi copy survives the linear DCE walk. */
   expect(back_edge->instruction_count == 3 &&
             back_edge->instructions[1] == back_copy &&
             back_copy->defs[0].value == induction.value,
          "loop back-edge phi copy survives DCE");
   /* Copy propagation leaves the induction source of the condition alone. */
   expect(condition->srcs[0].kind == LCO_INDEX_TEMP &&
             condition->srcs[0].value == induction.value,
          "loop condition keeps the induction phi source");
   expect(increment->srcs[0].kind == LCO_INDEX_TEMP &&
             increment->srcs[0].value == induction.value,
          "induction increment keeps the induction phi source");
   /* The singly-defined iters alias still folds into the condition. */
   expect(condition->srcs[1].kind == LCO_INDEX_CONSTANT &&
             condition->srcs[1].value == 3,
          "single-definition copy chains fold into the condition");
   expect(header->instruction_count == 2 &&
             header->instructions[0] == condition,
          "folded alias copy is dead-code-eliminated");
   expect(preheader->instruction_count == 2 &&
             preheader->instructions[0] == init_copy &&
             preheader->instructions[1]->opcode == LCO_OPCODE_B,
          "preheader phi copy and branch survive");

   lco_program_finish(&program);
}

void
test_loop_load_hoist_contract(void)
{
   /* LG200 wedges the gfx ring when a loop re-enters scalar flat/buffer
    * loads; the optimizer must hoist the invariant loads (with their wait
    * checks) out of the loop header. */
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);

   /* BB0: preheader with the induction phi's initial copy. */
   struct lco_block *preheader = lco_program_create_block(&program);
   expect(preheader != NULL, "create hoist preheader");
   struct lco_builder builder = lco_builder_init(&program, preheader);
   struct lco_index induction = lco_temp(&program, LCO_REG_SGPR);
   struct lco_instr *init_copy =
      append_copy(&builder, induction, lco_constant(0));

   /* BB1: loop header; the flat/buffer loads feed the condition. */
   struct lco_block *header = lco_program_create_block(&program);
   expect(header != NULL, "create hoist header");
   builder = lco_builder_init(&program, header);
   struct lco_index flat[4];
   for (unsigned i = 0; i < 4; ++i)
      flat[i] = lco_temp(&program, LCO_REG_SGPR);
   struct lco_instr *flat_load =
      lco_build_load_s_flat_w4(&builder, flat[0], flat[1], flat[2], flat[3],
                               lco_fixed(LCO_REG_SGPR, 4),
                               lco_fixed(LCO_REG_SGPR, 5),
                               lco_constant(0));
   expect(flat_load != NULL && lco_build_check(&builder),
          "header flat load with wait");
   struct lco_index bound = lco_temp(&program, LCO_REG_SGPR);
   struct lco_instr *buff_load =
      lco_build_load_s_buff_w1(&builder, bound, flat[0], flat[1], flat[2],
                               flat[3], lco_constant(0));
   expect(buff_load != NULL && lco_build_check(&builder),
          "header buffer load with wait");
   struct lco_index cond = lco_temp(&program, LCO_REG_SGPR);
   struct lco_instr *condition =
      lco_build_s_cmp_ge_i32(&builder, cond, induction, bound);
   expect(condition != NULL, "hoist loop condition");
   expect(lco_build_cb(&builder, cond, lco_constant(3)), "hoist loop condition branch");

   /* BB2: break block. */
   struct lco_block *brk = lco_program_create_block(&program);
   expect(brk != NULL, "create hoist break block");
   builder = lco_builder_init(&program, brk);
   expect(lco_build_b(&builder, lco_constant(5)), "hoist break branch");

   /* BB3: else block. */
   struct lco_block *else_block = lco_program_create_block(&program);
   expect(else_block != NULL, "create hoist else block");
   builder = lco_builder_init(&program, else_block);

   /* BB4: back edge. */
   struct lco_block *back_edge = lco_program_create_block(&program);
   expect(back_edge != NULL, "create hoist back edge");
   builder = lco_builder_init(&program, back_edge);
   struct lco_index next = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_build_s_add_imm_i32(&builder, next, induction, lco_constant(1)),
          "hoist induction increment");
   append_copy(&builder, induction, next);
   expect(lco_build_b(&builder, lco_constant(1)), "hoist back-edge branch");

   /* BB5: exit block; its export must not count as a loop store. */
   struct lco_block *exit_block = lco_program_create_block(&program);
   expect(exit_block != NULL, "create hoist exit block");
   builder = lco_builder_init(&program, exit_block);
   expect(lco_build_sioexport(&builder, lco_constant(1), lco_constant(2)) &&
             lco_build_check(&builder) && lco_build_exit(&builder),
          "hoist exit block export");

   char error[160];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate hoist fixture");
   expect(lco_optimize_program(&program) == LCO_SUCCESS,
          "optimize hoist fixture");

   expect(preheader->instruction_count == 5 &&
             preheader->instructions[0] == flat_load &&
             preheader->instructions[1]->opcode == LCO_OPCODE_CHECK &&
             preheader->instructions[2] == buff_load &&
             preheader->instructions[3]->opcode == LCO_OPCODE_CHECK &&
             preheader->instructions[4] == init_copy,
          "loop-invariant scalar loads hoist ahead of the phi copies");
   expect(header->instruction_count == 2 &&
             header->instructions[0] == condition &&
             header->instructions[1]->opcode == LCO_OPCODE_CB,
          "loop header keeps only the condition and branch");

   struct lco_binary binary;
   const struct lco_compile_options options = {.validate_ir = true};
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS,
          "hoisted loop compiles and packs");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
}

/* The lane-mask spill slot reuse rule compares linear (layout) intervals and
 * then looks for a backward successor only INSIDE the two values' span.  A path
 * that leaves the span and comes back through a later block is invisible to
 * it - reuse there overwrites a saved mask before its reload reads it.  Pin the
 * shape, so the exact reachability helper cannot silently regress and
 * LCO_SPILL_SLOT_CHECK=warn has a known disagreement to report.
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

   /* The shipped rule's blind spot, stated as the property it relies on: no
    * block inside [1,2] has a successor inside [1,2]. */
   bool span_has_backward_successor = false;
   for (size_t b = 1; b <= 2; ++b) {
      uint32_t successors[2] = { UINT32_MAX, UINT32_MAX };
      expect(lco_block_successors(&program, b, successors),
             "the span block has decodable successors");
      for (unsigned s = 0; s < 2; ++s)
         if (successors[s] != UINT32_MAX && successors[s] <= 2)
            span_has_backward_successor = true;
   }
   expect(!span_has_backward_successor,
          "the span-only rule sees no backward successor");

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

/* Count the spill slots a fixed mask-pressure fixture produces under one
 * LCO_SPILL_SLOT_CHECK setting.  Mirrors
 * test_loop_live_lane_masks_grow_spill_slots: 22 lane masks defined in the
 * header and consumed in the loop body, which is more pressure than the
 * four-register mask file can hold, so the spiller has to assign slots and
 * faces the reuse decision under test. */
static struct lco_spill_slot_stats
spill_slots_for_check_mode(const char *mode, bool *ok)
{
   char error[160];
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *header = lco_program_create_block(&program);
   struct lco_block *body = lco_program_create_block(&program);
   struct lco_block *exit = lco_program_create_block(&program);
   bool built = header && body && exit;
   enum { LIVE_MASKS = 22 };
   struct lco_index masks[LIVE_MASKS];
   if (built) {
      struct lco_builder builder = lco_builder_init(&program, header);
      for (unsigned i = 0; i < LIVE_MASKS; ++i) {
         masks[i] = lco_temp(&program, LCO_REG_LANE_MASK);
         built = lco_build_v_add_i32(&builder, lco_temp(&program, LCO_REG_VGPR),
                                     masks[i], lco_fixed(LCO_REG_VGPR, 0),
                                     lco_fixed(LCO_REG_VGPR, 1));
      }
      built = built && lco_build_b(&builder, lco_constant(1));
   }
   if (built) {
      struct lco_builder builder = lco_builder_init(&program, body);
      for (unsigned i = 0; i < LIVE_MASKS; ++i)
         built = lco_build_v_add_i32(&builder, lco_temp(&program, LCO_REG_VGPR),
                                     lco_temp(&program, LCO_REG_LANE_MASK),
                                     masks[i], lco_fixed(LCO_REG_VGPR, 2));
      built = built && lco_build_cb(&builder, lco_fixed(LCO_REG_SGPR, 0),
                                    lco_constant(0));
   }
   if (built) {
      struct lco_builder builder = lco_builder_init(&program, exit);
      built = lco_build_exit(&builder);
   }
   if (mode)
      setenv("LCO_SPILL_SLOT_CHECK", mode, 1);
   else
      unsetenv("LCO_SPILL_SLOT_CHECK");
   struct lco_spill_slot_stats stats = { 0 };
   *ok = built && lco_validate_program(&program, false, error, sizeof(error)) &&
         lco_spill_lane_masks(&program, error, sizeof(error));
   if (*ok)
      stats = count_spill_slots(&program);
   unsetenv("LCO_SPILL_SLOT_CHECK");
   lco_program_finish(&program);
   return stats;
}

void
test_spill_slot_reuse_exact_never_shrinks(void)
{
   bool ok_default = false, ok_exact = false, ok_warn = false;
   const struct lco_spill_slot_stats by_default =
      spill_slots_for_check_mode(NULL, &ok_default);
   const struct lco_spill_slot_stats by_warn =
      spill_slots_for_check_mode("warn", &ok_warn);
   const struct lco_spill_slot_stats by_exact =
      spill_slots_for_check_mode("exact", &ok_exact);
   expect(ok_default && ok_warn && ok_exact,
          "the mask-pressure fixture spills under all three slot-check modes");
   expect(by_warn.slots == by_default.slots && by_warn.saves == by_default.saves,
          "warn mode keeps the shipped slot decision");
   /* The exact check can only refuse a reuse the layout rule approved, so it
    * can never need fewer slots than the default. */
   expect(by_exact.saves >= by_default.saves && by_exact.slots >= by_default.slots,
          "exact mode only ever adds slots");
}

/* Boundary behaviour of the reuse reachability query: a null program, an
 * out-of-range block and an inverted range must answer "no" instead of indexing
 * the block array, and a range past the end clamps to the last block. */
void
test_spill_slot_reuse_reachability_bounds(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *b0 = lco_program_create_block(&program);
   struct lco_block *b1 = lco_program_create_block(&program);
   expect(b0 && b1, "create the reachability boundary fixture");
   struct lco_builder builder = lco_builder_init(&program, b0);
   expect(lco_build_b(&builder, lco_constant(1)), "b0 branches to b1");
   builder = lco_builder_init(&program, b1);
   expect(lco_build_b(&builder, lco_constant(1)), "b1 self-loops");

   expect(!lco_spill_block_reaches_range(NULL, 0, 0, 0),
          "a null program answers no");
   expect(!lco_spill_block_reaches_range(&program, 2, 0, 1),
          "a from-block past the end answers no");
   expect(!lco_spill_block_reaches_range(&program, 0, 1, 0),
          "an inverted range answers no");
   expect(lco_spill_block_reaches_range(&program, 0, 1, 99),
          "a range past the end clamps and still finds b1");
   lco_program_finish(&program);
}
