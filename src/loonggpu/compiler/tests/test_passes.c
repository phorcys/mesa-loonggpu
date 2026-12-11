/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

/* Per-pass harness for LCO.
 *
 * The full-suite tests in test_lco.c exercise the compiler end to end.  This
 * program exercises the pass framework itself: it runs single named passes against hand-built IR through the same runner the
 * pipeline uses, so a new pass has an entry point that does not require
 * reproducing the whole pipeline.  Phase 1 (explicit phi, liveness, spiller)
 * grows its unit tests here. */

/* The number of invocations the result-level simulator models (see sim_state).
 * Fixtures that are compared after compilation set local_size[0] to it, so the
 * compiled spill's LDS stride matches the lanes the simulator runs. */
#define SIM_LANES 4

enum sim_stage { SIM_IR, SIM_ALLOCATED };

#include "lco_abi.h"
#include "lco_alloc.h"
#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_resource_ssa.h"
#include "lco_compiler.h"
#include "lco_compile.h"
#include "lco_dag.h"
#include "lco_debug.h"
#include "lco_flags.h"
#include "lco_liveness.h"
#include "lco_wait_model.h"
#include "lco_passes.h"
#include "lco_pack.h"
#include "lco_schedule_post_ra.h"
#include "lco_stats.h"
#include "lco_post_ra.h"
#include "lco_ra_place.h"
#include "lco_spill_slots.h"
#include "lco_ra_internal.h"
#include "lco_ra_intervals.h"
#include "lco_effects.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static const char *current_test_name = "<startup>";

static void
expect(bool condition, const char *message)
{
   if (!condition) {
      fprintf(stderr, "FAIL: %s [%s]\n", message, current_test_name);
      exit(1);
   }
}

static void
test_optimize_rejects_invalid_index(void)
{
   struct lco_program program;
   char error[160] = {0};
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_p_copy(&builder, value, lco_constant(1)) &&
             lco_build_exit(&builder),
          "build a program for the index check");
   /* An out-of-range definition is invalid IR; the pass must refuse it rather
    * than walk it. */
   block->instructions[0]->defs[0].value = program.next_temp + 5;
   expect(lco_pipeline_run_pass(&program, NULL, "optimize", error,
                                sizeof(error)) == LCO_ERROR_INVALID_IR,
          "optimize refuses a program with an invalid temporary index");
   lco_program_finish(&program);
}

/* Same shape as test_lco.c's VGPR pressure fixture: N independent definitions,
 * all live until one trailing reduction. */
static void
append_live_vgpr_pressure(struct lco_program *program, struct lco_block *block,
                          unsigned count)
{
   struct lco_builder builder = lco_builder_init(program, block);
   struct lco_index *values = calloc(count, sizeof(*values));
   expect(values != NULL, "allocate the VGPR pressure fixture");
   for (unsigned i = 0; i < count; ++i) {
      values[i] = lco_temp(program, LCO_REG_VGPR);
      const struct lco_index dead = lco_temp(program, LCO_REG_LANE_MASK);
      expect(lco_build_v_add_i32(&builder, values[i], dead,
                                 lco_fixed(LCO_REG_VGPR, 0),
                                 lco_fixed(LCO_REG_VGPR, 1)),
             "append a live VGPR under pressure");
   }
   struct lco_index acc = lco_temp(program, LCO_REG_VGPR);
   expect(lco_build_v_add_i32(&builder, acc,
                              lco_temp(program, LCO_REG_LANE_MASK),
                              lco_fixed(LCO_REG_VGPR, 2), values[0]),
          "start the pressure reduction");
   for (unsigned i = 1; i < count; ++i) {
      const struct lco_index next = lco_temp(program, LCO_REG_VGPR);
      expect(lco_build_v_add_i32(&builder, next,
                                 lco_temp(program, LCO_REG_LANE_MASK), acc,
                                 values[i]),
             "extend the pressure reduction");
      acc = next;
   }
   expect(lco_build_exit(&builder), "terminate the pressure fixture");
   free(values);
}

/* Scalar pressure: nothing on this ISA stores an SGPR to memory, so the rescue
 * uses a scalar-to-vector transfer.  N independent scalar
 * definitions, all live until one trailing reduction. */
static void
append_live_sgpr_pressure(struct lco_program *program, struct lco_block *block,
                          unsigned count)
{
   struct lco_builder builder = lco_builder_init(program, block);
   struct lco_index *values = calloc(count, sizeof(*values));
   expect(values != NULL, "allocate the SGPR pressure fixture");
   for (unsigned i = 0; i < count; ++i) {
      values[i] = lco_temp(program, LCO_REG_SGPR);
      expect(lco_build_s_add_i32(&builder, values[i], lco_constant(i),
                                 lco_constant(1)),
             "append a live SGPR under pressure");
   }
   struct lco_index acc = lco_temp(program, LCO_REG_SGPR);
   expect(lco_build_s_add_i32(&builder, acc, values[0], values[1]),
          "start the scalar reduction");
   for (unsigned i = 2; i < count; ++i) {
      const struct lco_index next = lco_temp(program, LCO_REG_SGPR);
      expect(lco_build_s_add_i32(&builder, next, acc, values[i]),
             "extend the scalar reduction");
      acc = next;
   }
   /* Keep the result alive: an unused tail would let the allocator drop the
    * whole chain. */
   expect(lco_build_s_add_i32(&builder, lco_fixed(LCO_REG_SGPR, 30), acc,
                              values[0]) &&
             lco_build_exit(&builder),
          "consume the scalar reduction");
   free(values);
}

static void
test_scalar_demotion_rescues_sgpr_pressure(void)
{
   struct lco_program program;
   char error[192] = {0};
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   append_live_sgpr_pressure(&program, block,
                             LCO_ABI_ORDINARY_SGPR_COUNT + 8);

   unsigned sgprs = 0, vgprs = 0;
   struct lco_scalar_plan *plan = NULL;
   expect(!lco_ra_place_with_scalar_plan(&program, &sgprs, &vgprs, &plan, error,
                                sizeof(error)) &&
             program.ra.demand.valid &&
             program.ra.demand.reg_class == LCO_REG_SGPR,
          "the scalar file refuses and says which file it was");
   expect(program.ra.conflicts.file == LCO_REG_SGPR && program.ra.conflicts.count == program.ra.demand.live &&
          program.ra.conflicts.count > 0, "return all single-word blockers from the refused scalar pool");
   for (unsigned i = 1; i < program.ra.conflicts.count; ++i)
      expect(program.ra.conflicts.temps[i - 1] < program.ra.conflicts.temps[i], "spill membership is sorted and unique");
   bool placed = false;
   for (unsigned i = 0; i < 8 && !placed; ++i) {
      bool changed = false;
      expect(plan && lco_apply_scalar_splits(&program, plan, &changed, error, sizeof(error)) && changed,
             "apply the scalar transfers selected at the reported conflict");
      placed = lco_ra_place_with_scalar_plan(&program, &sgprs, &vgprs, &plan, error, sizeof(error));
   }
   lco_scalar_plan_destroy(plan);
   expect(placed, "the demoted program allocates");
   expect(sgprs <= LCO_ABI_ORDINARY_SGPR_COUNT,
          "the allocation fits the scalar register file");
   lco_program_finish(&program);
}

static void
test_regalloc_reports_pressure(void)
{
   struct lco_program program;
   char error[160] = {0};
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   append_live_vgpr_pressure(&program, block,
                             LCO_ABI_VISIBLE_VGPR_COUNT + 4);
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "the pressure fixture is valid IR");
   expect(lco_pipeline_run_pass(&program, NULL, "regalloc", error,
                                sizeof(error)) == LCO_ERROR_INVALID_IR &&
             program.failure == LCO_FAILURE_VGPR_EXHAUSTED,
          "a single regalloc pass reports VGPR exhaustion structurally");
   expect(program.ra.demand.valid &&
             program.ra.demand.reg_class == LCO_REG_VGPR &&
             program.ra.demand.available == LCO_ABI_VISIBLE_VGPR_COUNT &&
             program.ra.demand.required > program.ra.demand.available &&
             program.ra.demand.live > 0 &&
             program.ra.demand.pressure_block == 0,
          "the exhausted file reports what the failing request needed and "
          "where");
   lco_program_finish(&program);
}

/* OPT-006: the two register counts are what the driver sizes the wave with, so
 * they have to cover every register the emitted code names.  They come from
 * the allocator's peak, and everything after allocation only takes registers
 * away - except the parallel-copy scratch, which claims one past the peak.
 * Re-reporting the footprint keeps the contract true in both directions; the
 * corpus turns out to be tight already, so this pins the direction that must
 * never regress: the code may not name a register the report does not cover.
 */
static unsigned
scan_register_high_water(const struct lco_program *program,
                         enum lco_reg_class cls)
{
   unsigned high = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d)
            if (instr->defs[d].kind == LCO_INDEX_FIXED &&
                instr->defs[d].reg_class == cls &&
                (unsigned)instr->defs[d].value + 1 > high)
               high = (unsigned)instr->defs[d].value + 1;
         for (unsigned s = 0; s < instr->num_srcs; ++s)
            if (instr->srcs[s].kind == LCO_INDEX_FIXED &&
                instr->srcs[s].reg_class == cls &&
                (unsigned)instr->srcs[s].value + 1 > high)
               high = (unsigned)instr->srcs[s].value + 1;
      }
   }
   return high;
}

static void
test_reported_registers_cover_the_emitted_code(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index v = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index s = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_build_s_mov_b32(&builder, s, lco_constant(3)) &&
             lco_build_v_mov_b32(&builder, v, s) &&
             lco_build_v_add_f32(&builder, v, v, v) &&
             lco_build_exit(&builder),
          "build a program that uses both register files");
   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS,
          "the two-file program compiles");
   const unsigned vgprs = scan_register_high_water(&program, LCO_REG_VGPR);
   const unsigned sgprs = scan_register_high_water(&program, LCO_REG_SGPR);
   expect(binary.info.num_vgprs >= vgprs,
          "the reported VGPR count covers every VGPR the code names");
   expect(binary.info.num_sgprs >= sgprs,
          "the reported SGPR count covers every SGPR the code names");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
}

/* ---- CFG liveness (Phase 1) ---------------------------------------------- */

static void
test_liveness_linear(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *first = lco_program_create_block(&program);
   struct lco_builder b0 = lco_builder_init(&program, first);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&b0, value, lco_fixed(LCO_REG_VGPR, 0)),
          "define a value in the first block");

   struct lco_block *second = lco_program_create_block(&program);
   struct lco_builder b1 = lco_builder_init(&program, second);
   const struct lco_index consumed = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&b1, consumed, value) &&
             lco_build_exit(&b1),
          "consume the value in the second block");

   struct lco_liveness live;
   expect(lco_liveness_build(&program, &live) && live.resolvable,
          "liveness solves the straight-line CFG");
   expect(lco_liveness_live_out(&live, 0, value.value) &&
             lco_liveness_live_in(&live, 1, value.value),
          "a value defined in one block and used in its successor is live "
          "across the edge");
   expect(!lco_liveness_live_in(&live, 0, value.value),
          "a value produced in a block is not live on entry to it");
   expect(!lco_liveness_gen(&live, 0, value.value) &&
             lco_liveness_kill(&live, 0, value.value),
          "a definition with no earlier read kills the incoming value");
   expect(lco_liveness_gen(&live, 1, value.value) &&
             !lco_liveness_kill(&live, 1, value.value),
          "a block that only reads the value generates it and kills nothing");
   expect(live.temp_class[value.value] == LCO_REG_VGPR,
          "liveness records the temporary class");
   lco_liveness_finish(&live);
   lco_program_finish(&program);
}

static void
test_liveness_diamond(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   const struct lco_index shared = lco_temp(&program, LCO_REG_VGPR);

   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_builder b0 = lco_builder_init(&program, entry);
   expect(lco_build_cb(&b0, lco_fixed(LCO_REG_SGPR, 0), lco_constant(2)),
          "branch to the second arm");

   struct lco_block *left = lco_program_create_block(&program);
   struct lco_builder bl = lco_builder_init(&program, left);
   expect(lco_build_v_mov_b32(&bl, shared, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_b(&bl, lco_constant(3)),
          "define the value on the left arm and join");

   struct lco_block *right = lco_program_create_block(&program);
   struct lco_builder br = lco_builder_init(&program, right);
   expect(lco_build_v_mov_b32(&br, shared, lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_build_b(&br, lco_constant(3)),
          "define the value on the right arm and join");

   struct lco_block *join = lco_program_create_block(&program);
   struct lco_builder bj = lco_builder_init(&program, join);
   const struct lco_index out = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&bj, out, shared) && lco_build_exit(&bj),
          "use the value after the join");

   struct lco_liveness live;
   expect(lco_liveness_build(&program, &live) && live.resolvable,
          "liveness solves the diamond");
   expect(lco_liveness_live_in(&live, 3, shared.value),
          "the join reads a value each arm defines");
   expect(lco_liveness_live_out(&live, 1, shared.value) &&
             lco_liveness_live_out(&live, 2, shared.value),
          "the value is live out of both arms");
   expect(!lco_liveness_live_in(&live, 1, shared.value) &&
             !lco_liveness_live_in(&live, 2, shared.value) &&
             !lco_liveness_live_out(&live, 0, shared.value),
          "a value defined in every arm is not live into the entry or the "
          "arms");
   lco_liveness_finish(&live);
   lco_program_finish(&program);
}

static void
test_phi_edge_uses(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder entry = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_builder left = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_builder right = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_builder join = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index args[] = {lco_temp(&program, LCO_REG_SGPR), lco_temp(&program, LCO_REG_SGPR)};
   struct lco_index result = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_build_cb(&entry, lco_predicate(0), lco_constant(2)) &&
          lco_build_p_copy(&left, args[0], lco_constant(11)) &&
          lco_build_b(&left, lco_constant(3)) &&
          lco_build_p_copy(&right, args[1], lco_constant(22)), "build distinct phi arms");
   struct lco_instr *phi = lco_builder_insert_at(&join, 0, LCO_OPCODE_P_PHI, 1, &result, 2, args);
   expect(phi && lco_build_p_copy(&join, lco_fixed(LCO_REG_SGPR, 10), result) &&
          lco_build_exit(&join), "use the phi result");
   char error[160] = {0};
   expect(lco_validate_program(&program, false, error, sizeof(error)) &&
          lco_validate_dominance(&program, NULL, error, sizeof(error)), error);
   struct lco_liveness live;
   expect(lco_liveness_build(&program, &live) && live.resolvable, "solve phi edges");
   for (unsigned a = 0; a < 2; ++a) {
      expect(lco_liveness_live_out(&live, 1 + a, args[a].value) &&
             !lco_liveness_live_out(&live, 2 - a, args[a].value) &&
             !lco_liveness_live_in(&live, 3, args[a].value), "argument is live only on its edge");
   }
   lco_liveness_finish(&live);
   struct lco_live_intervals intervals;
   struct lco_live_ranges ranges;
   expect(lco_live_intervals_build(&program, &intervals) &&
          lco_live_ranges_build(&program, &ranges) && ranges.resolvable, "index phi inputs");
   for (unsigned a = 0; a < 2; ++a) {
      uint32_t t = args[a].value;
      size_t pred = 1 + a, tail = program.blocks[pred]->instruction_count;
      const struct lco_live_range *range = &ranges.ranges[ranges.start[t]];
      expect(intervals.use_count[t] == 1 && intervals.last_use_block[t] == pred &&
             intervals.last_use_instr[t] == tail && range->use_count == 1 &&
             range->last_use_block == pred && range->last_use_instr == tail &&
             range->end_block == pred && range->end_instr == tail - 1,
             "fallthrough edge consumes even a value produced by its last instruction");
   }
   lco_live_intervals_finish(&intervals);
   lco_live_ranges_finish(&ranges);
   expect(lco_dce_liveness_program(&program) && left.block->instruction_count == 2 &&
          right.block->instruction_count == 1, "DCE retains both edge producers");
   phi->srcs[0] = args[1];
   expect(!lco_validate_dominance(&program, NULL, error, sizeof(error)) &&
          !lco_validate_program(&program, false, error, sizeof(error)), "reject input from sibling arm");
   phi->num_srcs = 1;
   expect(!lco_validate_program_fast(&program, false, error, sizeof(error)), "reject missing edge input");
   lco_program_finish(&program);
}

/* The first arm has another value live across its argument definition.
 * The second arm has the whole scalar file free. Following the phi web
 * here removes both edge transfers. */
static void
test_phi_web_allocation(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder entry = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_builder left = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_builder right = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_builder join = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index scratch = lco_temp(&program, LCO_REG_SGPR);
   struct lco_index args[] = {lco_temp(&program, LCO_REG_SGPR), lco_temp(&program, LCO_REG_SGPR)};
   struct lco_index result = lco_temp(&program, LCO_REG_SGPR);
   struct lco_index sink = lco_fixed(LCO_REG_SGPR, 32);
   expect(lco_build_cb(&entry, lco_predicate(0), lco_constant(2)) &&
          lco_build_p_copy(&left, scratch, lco_constant(3)) &&
          lco_build_p_copy(&left, args[0], lco_constant(7)) &&
          lco_build_p_copy(&left, sink, scratch) && lco_build_b(&left, lco_constant(3)) &&
          lco_build_p_copy(&right, args[1], lco_constant(9)) &&
          lco_builder_insert_at(&join, 0, LCO_OPCODE_P_PHI, 1, &result, 2, args) &&
          lco_build_p_copy(&join, sink, result) && lco_build_exit(&join),
          "build a phi with asymmetric pressure in its arms");
   char error[192] = {0};
   unsigned scalar, vector;
   expect(lco_ra_place_intervals(&program, &scalar, &vector, error, sizeof(error)), error);
   const struct lco_instr *phi = program.blocks[3]->instructions[0];
   expect(phi->defs[0].value == phi->srcs[0].value && phi->defs[0].value == phi->srcs[1].value,
          "both incoming words take the same location as the block parameter");
   expect(lco_lower_physical_phis(&program) &&
          program.blocks[1]->instruction_count == 4 && program.blocks[2]->instruction_count == 1,
          "physical lowering emits zero moves on either edge");
   lco_program_finish(&program);
}

static void
test_edge_copy_scratch(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
   for (unsigned i = 0; i < LCO_ABI_VISIBLE_VGPR_COUNT; ++i)
      expect(lco_build_v_mov_imm_b32(&b, lco_fixed(LCO_REG_VGPR, i), lco_constant(i)),
             "use the entire physical file before the swap");
   const size_t at = b.block->instruction_count;
   struct lco_index a = lco_fixed(LCO_REG_VGPR, 5), c = lco_fixed(LCO_REG_VGPR, 6);
   struct lco_phi_transfer moves[] = {
      {.words = 1, .dst = {a}, .src = {c}},
      {.words = 1, .dst = {c}, .src = {a}},
   };
   /* v3 is live through the edge, v4 is dead. v0..v2 are compute ABI. */
   struct lco_instr *partial = lco_build_p_copy(&b, lco_fixed(LCO_REG_VGPR, 3), a);
   expect(partial && lco_build_v_mov_b32(&b, a, lco_fixed(LCO_REG_VGPR, 3)) && lco_build_exit(&b),
          "keep v3 live on the lanes excluded by the subsequent copy");
   partial->gate = lco_predicate(1);
   expect(lco_emit_physical_transfers(&b, at, moves, 2, lco_predicate(0), true) &&
          b.block->instructions[at]->defs[0].value == 4 &&
          b.block->instructions[at + 2]->srcs[0].value == 4,
          "open and close the cycle with the first edge-dead scratch");
   lco_program_finish(&program);
}

static void
test_scalar_phi_live_scc(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder blocks[5];
   for (unsigned b = 0; b < ARRAY_SIZE(blocks); ++b)
      blocks[b] = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index arg[] = {lco_constant(11), lco_constant(12)};
   struct lco_index result = lco_temp(&program, LCO_REG_SGPR);
   struct lco_index s8 = lco_fixed(LCO_REG_SGPR, 8), s9 = lco_fixed(LCO_REG_SGPR, 9);
   struct lco_index payload = lco_fixed(LCO_REG_VGPR, 5);
   expect(lco_build_s_cmp_ne_u32(&blocks[0], lco_scc(), s8, s9) &&
          lco_build_cb(&blocks[0], s8, lco_constant(2)) &&
          lco_build_b(&blocks[1], lco_constant(2)) &&
          lco_builder_insert_at(&blocks[2], 0, LCO_OPCODE_P_PHI, 1, &result, 2, arg) &&
          lco_build_v_mov_b32(&blocks[2], payload, result) &&
          lco_build_cb(&blocks[2], lco_scc(), lco_constant(4)) &&
          lco_build_store_sm_b32(&blocks[3], payload, lco_fixed(LCO_REG_VGPR, 1)) &&
          lco_build_exit(&blocks[4]), "keep the condition live across both scalar edge transfers");
   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
   unsigned saved_edges = 0;
   for (size_t b = 0; b < program.block_count; ++b) {
      const struct lco_block *block = program.blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         if (!block->instructions[i]->is_phi_transfer)
            continue;
         expect(i && i + 1 < block->instruction_count, "scalar edge has a protected transfer");
         const struct lco_instr *save = block->instructions[i - 1], *restore = block->instructions[i + 1];
         expect(save->opcode == LCO_OPCODE_S_SELECT_B32 && save->srcs[2].reg_class == LCO_REG_SCC &&
                restore->opcode == LCO_OPCODE_S_CMP_IMM_NE_U32 &&
                restore->srcs[0].value == save->defs[0].value &&
                restore->defs[0].reg_class == LCO_REG_SCC, "restore the reaching condition before the branch");
         ++saved_edges;
      }
   }
   expect(saved_edges == 2, "both incoming edges preserve SCC");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
}

static void
test_phi_narrowing_on_edge(void)
{
   for (unsigned uniform = 0; uniform <= 1; ++uniform) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_builder pred = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_builder join = lco_builder_init(&program, lco_program_create_block(&program));
      const struct lco_index src = lco_fixed(LCO_REG_VGPR, 4), dst = lco_fixed(LCO_REG_SGPR, 12);
      struct lco_instr *def = uniform ? lco_build_v_mov_imm_b32(&pred, src, lco_constant(17)) :
                                       lco_build_v_threadid_u32(&pred, src);
      expect(def && lco_build_b(&pred, lco_constant(1)) &&
             lco_builder_insert_at(&join, 0, LCO_OPCODE_P_PHI, 1, &dst, 1, &src) &&
             lco_build_exit(&join), "build scalar phi with a vector argument");
      pred.block->exit_gate = def->gate = lco_predicate(1);
      char error[192] = {0};
      expect(lco_eliminate_ssa(&program, error, sizeof(error)) == (bool)uniform &&
             (uniform || strstr(error, "proven uniform")), "check equality on the incoming edge");
      if (uniform)
         expect(pred.block->instructions[1]->opcode == LCO_OPCODE_V_FIRSTV2S_B32 &&
                lco_gate_selector(pred.block->instructions[1]) == 1, "read the proven predicate");
      lco_program_finish(&program);
   }
}

/* The twelve-bit displacement of a buffer access and the address add that
 * fed it say the same thing.  The fold is a rewrite of one access, so the
 * cases here are the three the pass has to tell apart: the shape it folds,
 * a shared address (two readers) and a displacement that does not fit. */
static void
test_buffer_displacement_fold(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder b =
      lco_builder_init(&program, lco_program_create_block(&program));
   const struct lco_index desc = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index base = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index addr = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index data = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *add =
      lco_build_v_add_imm_u32(&b, addr, base, lco_constant(16));
   struct lco_instr *load =
      lco_build_load_v_buff_b32(&b, data, addr, desc, lco_constant(0));
   expect(add && load && lco_build_exit(&b), "build a folded buffer access");
   expect(lco_fold_buffer_displacements(&program), "fold the displacement");
   expect(load->srcs[load->num_srcs - 3].kind == LCO_INDEX_TEMP &&
          load->srcs[load->num_srcs - 3].value == base.value,
          "the access reads the base register");
   expect(load->srcs[load->num_srcs - 1].kind == LCO_INDEX_CONSTANT &&
          load->srcs[load->num_srcs - 1].value == 16,
          "the addend moves into the displacement");
   lco_program_finish(&program);

   /* A second reader keeps the add alive, and rewriting one of the two would
    * leave the other reading a register that no longer holds the address. */
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   b = lco_builder_init(&program, lco_program_create_block(&program));
   const struct lco_index shared = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index shared_base = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index shared_desc = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index first = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index second = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_add_imm_u32(&b, shared, shared_base, lco_constant(4)) &&
          lco_build_load_v_buff_b32(&b, first, shared, shared_desc,
                                    lco_constant(0)) &&
          lco_build_load_v_buff_b32(&b, second, shared, shared_desc,
                                    lco_constant(0)) &&
          lco_build_exit(&b), "build a shared address");
   expect(lco_fold_buffer_displacements(&program), "leave the shared address");
   expect(program.blocks[0]->instructions[1]->srcs[0].kind == LCO_INDEX_TEMP &&
          program.blocks[0]->instructions[1]->srcs[0].value == shared.value,
          "the shared address is not rewritten");
   lco_program_finish(&program);

   /* Outside UO12 the fold would need a second add, so it declines. */
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   b = lco_builder_init(&program, lco_program_create_block(&program));
   const struct lco_index far = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index far_base = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index far_desc = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index far_data = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_add_imm_u32(&b, far, far_base, lco_constant(0x1000)) &&
          lco_build_load_v_buff_b32(&b, far_data, far, far_desc,
                                    lco_constant(0)) &&
          lco_build_exit(&b), "build an oversized displacement");
   expect(lco_fold_buffer_displacements(&program), "decline the oversized fold");
   expect(program.blocks[0]->instructions[1]->srcs[0].value == far.value,
          "the oversized address is left alone");
   lco_program_finish(&program);
}static void
test_physical_move_cleanup(void)
{
   const struct lco_index v = lco_fixed(LCO_REG_VGPR, 5);
   for (unsigned split = 0; split < 2; ++split) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      expect(lco_build_prefix_tp4(&b, lco_constant(0x1fe55)), "start a quad permutation");
      if (split)
         b = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_instr *shuffle = lco_build_v_mov_b32(&b, v, v);
      expect(shuffle && lco_build_store_sm_b32(&b, v, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_exit(&b), "use the in-place permutation");
      char error[160] = {0};
      expect(lco_post_ra_simplify(&program, true, error, sizeof(error)) &&
             lco_layout_program(&program, error, sizeof(error)), error);
      expect(b.block->instructions[split ? 0 : 1] == shuffle, "preserve the TP4 consumer");
      lco_program_finish(&program);
   }

   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
   const struct lco_index s = lco_fixed(LCO_REG_SGPR, 8);
   struct lco_instr *condition = lco_build_s_mov_b32(&b, s, s);
   expect(condition && lco_build_s_select_b32(&b, s, lco_constant(1), lco_constant(0), lco_scc()) &&
          lco_build_v_mov_b32(&b, v, s) && lco_build_store_sm_b32(&b, v, v) &&
          lco_build_exit(&b), "consume the condition produced by a scalar self-move");
   char error[160] = {0};
   expect(lco_post_ra_simplify(&program, true, error, sizeof(error)), error);
   expect(b.block->instructions[0] == condition, "retain the reaching SCC definition");
   lco_program_finish(&program);
}

static void
test_tp4_load_hoist(void)
{
   const struct lco_index a = lco_fixed(LCO_REG_VGPR, 5);
   const struct lco_index c = lco_fixed(LCO_REG_VGPR, 6);
   for (unsigned split = 0; split < 2; ++split) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      expect(lco_build_load_sm_b32(&b, a, c) && lco_build_prefix_tp4(&b, lco_constant(0x1fe55)),
             "build the outstanding input and quad prefix");
      if (split)
         b = lco_builder_init(&program, lco_program_create_block(&program));
      expect(lco_build_v_mov_b32(&b, c, a) &&
             lco_build_load_sm_b32(&b, lco_fixed(LCO_REG_VGPR, 8), lco_fixed(LCO_REG_VGPR, 7)) &&
             lco_build_exit(&b), "place an independent load after the quad move");
      char error[192] = {0};
      expect(lco_schedule_post_ra(&program, error, sizeof(error)) &&
             lco_place_physical_waits(&program, error, sizeof(error)) &&
             lco_layout_program(&program, error, sizeof(error)) &&
             lco_verify_hazard_waits(&program, error, sizeof(error)), error);
      lco_program_finish(&program);
   }
}

static void
test_post_ra_chain_schedule(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index cheap = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index expensive = lco_fixed(LCO_REG_VGPR, 3);
   const struct lco_index result = lco_fixed(LCO_REG_VGPR, 5);
   expect(lco_build_v_add_f32(&builder, cheap,
                              lco_fixed(LCO_REG_VGPR, 1),
                              lco_fixed(LCO_REG_VGPR, 2)) &&
             lco_build_v_sin_f32(&builder, expensive,
                                 lco_fixed(LCO_REG_VGPR, 4)) &&
             lco_build_v_add_f32(&builder, result, cheap, expensive) &&
             lco_build_exit(&builder),
          "build independent measured chains with a shared consumer");

   char error[192] = {0};
   expect(lco_schedule_post_ra(&program, error, sizeof(error)), error);
   expect(block->instructions[0]->opcode == LCO_OPCODE_V_SIN_F32 &&
             block->instructions[1]->opcode == LCO_OPCODE_V_ADD_F32 &&
             block->instructions[2]->defs[0].value == result.value,
          "post-RA scheduling uses measured chain cost without crossing the consumer");
   lco_program_finish(&program);
}

static void
test_spill_loop_phi_input(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder pre = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_builder header = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_builder latch = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_builder exit = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index carried = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index next = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index args[] = {lco_constant(9), next};
   expect(lco_build_b(&pre, lco_constant(1)) &&
          lco_builder_insert_at(&header, 0, LCO_OPCODE_P_PHI, 1, &carried, 2, args) &&
          lco_build_czb(&header, lco_predicate(0), lco_constant(3)) &&
          lco_build_v_add_f32(&latch, next, carried, carried) &&
          lco_build_b(&latch, lco_constant(1)) &&
          lco_build_exit(&exit), "build a loop with a latch-only phi input");
   latch.block->instructions[0]->gate = lco_predicate(1);
   latch.block->exit_gate = lco_predicate(1);
   char error[192] = {0};
   expect(lco_prepare_phi_edges(&program), "prepare the loop transfers");
   bool changed = false;
   expect(lco_ir_spill_program_victims(&program, LCO_REG_VGPR, &next.value, 1, 4,
                                       0, NULL, &changed, error, sizeof(error)) && changed,
          error);
   bool reloaded = false, gate = false;
   for (size_t i = 0; i < latch.block->instruction_count; ++i) {
      const struct lco_instr *ins = latch.block->instructions[i];
      if (ins->is_spill_access && ins->opcode == LCO_OPCODE_LOAD_SM_B32)
         reloaded = true;
      if (ins->is_spill_access)
         expect(lco_gate_selector(ins) == 1,
                "a loop phi spill access keeps its edge execution mask");
      if (ins->opcode == LCO_OPCODE_P_PHI_GATE) {
         expect(reloaded, "reload the latch argument before its physical transfer");
         gate = true;
      }
   }
   expect(gate && lco_validate_dominance(&program, NULL, error, sizeof(error)),
          "the other incoming edge does not read the spill slot");
   for (size_t i = 0; i < header.block->instruction_count; ++i)
      expect(!header.block->instructions[i]->is_spill_access, "no reload in the header");
   lco_program_finish(&program);
}

static void
test_liveness_loop(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   const struct lco_index carried = lco_temp(&program, LCO_REG_VGPR);

   struct lco_block *preheader = lco_program_create_block(&program);
   struct lco_builder b0 = lco_builder_init(&program, preheader);
   expect(lco_build_b(&b0, lco_constant(1)), "enter the loop");

   struct lco_block *header = lco_program_create_block(&program);
   struct lco_builder bh = lco_builder_init(&program, header);
   const struct lco_index sum = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index carry = lco_temp(&program, LCO_REG_LANE_MASK);
   expect(lco_build_v_add_i32(&bh, sum, carry, carried,
                              lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_build_v_mov_b32(&bh, carried, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_czb(&bh, lco_fixed(LCO_REG_SGPR, 1), lco_constant(1)),
          "read the carried value before redefining it, then branch back");

   struct lco_block *exit_block = lco_program_create_block(&program);
   struct lco_builder be = lco_builder_init(&program, exit_block);
   expect(lco_build_exit(&be), "leave the loop");

   struct lco_liveness live;
   expect(lco_liveness_build(&program, &live) && live.resolvable,
          "liveness solves the loop");
   expect(lco_liveness_live_in(&live, 1, carried.value) &&
             lco_liveness_live_out(&live, 1, carried.value),
          "a loop-carried value read before its in-block definition is live "
          "across the back edge");
   expect(lco_liveness_gen(&live, 1, carried.value) &&
             !lco_liveness_kill(&live, 1, carried.value),
          "the header generates the old value and does not kill it");
   lco_liveness_finish(&live);
   lco_program_finish(&program);
}

static void
test_liveness_empty(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_exit(&builder), "build a program with no temporaries");

   struct lco_liveness live;
   expect(lco_liveness_build(&program, &live) && live.temp_count == 0 &&
             live.words == 0,
          "liveness handles a program with no temporaries");
   expect(!lco_liveness_live_in(&live, 0, 0) &&
             !lco_liveness_live_out(&live, 0, 0),
          "an empty liveness result answers false rather than crashing");
   lco_liveness_finish(&live);
   lco_program_finish(&program);
}

static void
test_validation_fast_and_full(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   const struct lco_index undefined = lco_temp(&program, LCO_REG_VGPR);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index out = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&builder, out, undefined) &&
             lco_build_exit(&builder),
          "build a use with no reaching definition");

   char fast_error[160] = {0};
   char full_error[160] = {0};
   expect(lco_validate_program_fast(&program, false, fast_error,
                                    sizeof(fast_error)),
          "the structural tier accepts an undefined use (it does not build a "
          "CFG or run the must-def dataflow)");
   expect(!lco_validate_program(&program, false, full_error,
                                sizeof(full_error)) &&
             full_error[0] != '\0',
          "the full tier rejects the undefined use");

   /* A structural violation is still caught by the fast tier. */
   block->instructions[0]->srcs[0].value = program.next_temp + 1;
   fast_error[0] = '\0';
   expect(!lco_validate_program_fast(&program, false, fast_error,
                                     sizeof(fast_error)) &&
             fast_error[0] != '\0',
          "the structural tier rejects an out-of-range temporary");
   lco_program_finish(&program);
}

/* Allocation rewrites the operands in place. The next pass must not see the
 * ranges of temporaries from before the assignment. */
static void
test_live_ranges_after_allocation(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder b =
      lco_builder_init(&program, lco_program_create_block(&program));
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index address = lco_fixed(LCO_REG_VGPR, 0);
   expect(lco_build_v_mov_imm_b32(&b, value, lco_constant(7)) &&
             lco_build_store_sm_b32(&b, value, address) && lco_build_exit(&b),
          "store a virtual register's value");
   const struct lco_live_ranges *before = lco_program_live_ranges(&program);
   expect(before && before->count[value.value], "the stored value has a live range");

   char error[192] = {0};
   expect(lco_pipeline_run_pass(&program, NULL, "regalloc", error,
                                sizeof(error)) == LCO_SUCCESS, error);
   const struct lco_live_ranges *after = lco_program_live_ranges(&program);
   expect(after && !after->count[value.value],
          "the assigned value no longer occupies a virtual live range");
   lco_program_finish(&program);
}

/* A common expression can acquire a later reader during value numbering.
 * Check the ranges seen by the next pass against the actual reads. */
static void
test_live_ranges_after_value_numbering(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder b = lco_builder_init(&program, block);
   struct lco_index x = lco_fixed(LCO_REG_VGPR, 1);
   struct lco_index y = lco_fixed(LCO_REG_VGPR, 2);
   struct lco_index sums[3];
   struct lco_instr *stores[3];
   for (unsigned i = 0; i < ARRAY_SIZE(sums); ++i) {
      sums[i] = lco_temp(&program, LCO_REG_VGPR);
      expect(lco_build_v_add_f32(&b, sums[i], x, y), "compute a repeated sum");
   }
   /* Interleaved shared stores can clobber predicates and prevent a fold. */
   for (unsigned i = 0; i < ARRAY_SIZE(stores); ++i) {
      stores[i] = lco_build_store_sm_b32(&b, sums[i], x);
      expect(stores[i], "store each computed sum");
   }
   expect(lco_build_exit(&b), "terminate the program");
   const struct lco_live_ranges *before = lco_program_live_ranges(&program);
   expect(before && lco_vn_program_with_liveness(&program, before),
          "number the values using the initial live ranges");
   for (unsigned i = 0; i < ARRAY_SIZE(stores); ++i)
      expect(stores[i]->srcs[0].value == sums[0].value,
             "the three distinct readers now use the first sum");
   const struct lco_live_ranges *after = lco_program_live_ranges(&program);
   struct lco_live_ranges cold;
   expect(after && after->resolvable && lco_live_ranges_build(&program, &cold) &&
          cold.resolvable, "query the next pass's ranges and rebuild them independently");
   for (unsigned i = 0; i < ARRAY_SIZE(sums); ++i) {
      uint32_t t = sums[i].value;
      expect(after->count[t] == 1 && cold.count[t] == 1, "one range per definition");
      const struct lco_live_range *cached = &after->ranges[after->start[t]];
      const struct lco_live_range *fresh = &cold.ranges[cold.start[t]];
      expect(cached->def_instr == i && cached->use_count == (i ? 0 : 3) &&
             cached->def_instr == fresh->def_instr && cached->use_count == fresh->use_count &&
             cached->has_use == fresh->has_use && cached->start_instr == fresh->start_instr &&
             cached->last_use_instr == fresh->last_use_instr && cached->end_instr == fresh->end_instr,
             "cached and cold intervals describe all rewrites and dead duplicates");
      if (i == 0)
         expect(cached->has_use && cached->last_use_instr == 5 && cached->end_instr == 5,
                "the representative stays live through the third store");
   }
   lco_live_ranges_finish(&cold);

   /* The duplicate definitions still match, but have no readers to redirect. */
   expect(lco_vn_program_with_liveness(&program, after) && program.live_ranges == after,
          "a second numbering with no use replacements retains the analysis");
   lco_program_finish(&program);
}

/* Deterministic random DAG cross-check for the per-definition ranges.  The
 * oracle is an independent forward reaching-definitions pass over the same
 * blocks: a use belongs to every definition that reaches it, a definition
 * replaces the previous definitions of its temporary, and edges only go to
 * higher block indices, so one pass over the blocks is enough.  The DFS in
 * lco_live_ranges must produce the same first/last use, count, and
 * start/end for every definition. */
struct range_ref_def {
   uint8_t temp;
   uint32_t block;
   uint32_t instr;
   uint32_t use_count;
   uint32_t first_pos;
   uint32_t last_pos;
   bool has_use;
};

static void
test_live_ranges_random_dag(void)
{
   for (unsigned seed = 1; seed <= 8; ++seed) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      enum { blocks = 8, temps = 4, max_defs = 32 };
      struct lco_block *block[blocks];
      struct lco_index temp[temps];
      for (unsigned t = 0; t < temps; ++t)
         temp[t] = lco_temp(&program, LCO_REG_VGPR);
      for (unsigned b = 0; b < blocks; ++b)
         block[b] = lco_program_create_block(&program);

      uint32_t state = seed * 2654435761u;
      unsigned pred_mask[blocks] = {0};
      struct range_ref_def defs[max_defs];
      unsigned def_count = 0;
      for (unsigned b = 0; b < blocks; ++b) {
         struct lco_builder builder = lco_builder_init(&program, block[b]);
         /* Force two definitions in every block so the cross-check cannot
          * pass vacuously: temp[0] is multi-defined and read by temp[1]. */
         expect(lco_build_v_mov_imm_b32(&builder, temp[0],
                                        lco_constant(b)),
                "seed the random DAG with a definition");
         const struct lco_instr *seed_def =
            block[b]->instructions[block[b]->instruction_count - 1];
         defs[def_count++] = (struct range_ref_def){
            .temp = (uint8_t)seed_def->defs[0].value,
            .block = b,
            .instr = (uint32_t)(block[b]->instruction_count - 1),
            .first_pos = UINT32_MAX,
         };
         expect(lco_build_v_mov_b32(&builder, temp[1], temp[0]),
                "seed the random DAG with a use");
         seed_def = block[b]->instructions[block[b]->instruction_count - 1];
         defs[def_count++] = (struct range_ref_def){
            .temp = (uint8_t)seed_def->defs[0].value,
            .block = b,
            .instr = (uint32_t)(block[b]->instruction_count - 1),
            .first_pos = UINT32_MAX,
         };
         const unsigned count = 1 + (state = state * 1664525u + 1013904223u, state % 2);
         for (unsigned k = 0; k < count; ++k) {
            const unsigned t = (state = state * 1664525u + 1013904223u) % temps;
            const unsigned kind = (state = state * 1664525u + 1013904223u) % 2;
            bool built;
            if (kind) {
               built = lco_build_v_mov_imm_b32(&builder, temp[t],
                                                lco_constant(k));
            } else {
               const unsigned s = (state = state * 1664525u + 1013904223u) % temps;
               built = lco_build_v_mov_b32(&builder, temp[t], temp[s]);
            }
            expect(built, "build a random DAG instruction");
            const struct lco_instr *instr =
               block[b]->instructions[block[b]->instruction_count - 1];
            for (unsigned d = 0; d < instr->num_defs; ++d) {
               if (instr->defs[d].kind != LCO_INDEX_TEMP)
                  continue;
               expect(def_count < max_defs, "the random DAG stays in its def budget");
               defs[def_count++] = (struct range_ref_def){
                  .temp = (uint8_t)instr->defs[d].value,
                  .block = b,
                  .instr = (uint32_t)(block[b]->instruction_count - 1),
                  .first_pos = UINT32_MAX,
               };
            }
         }
         if (b + 1 == blocks) {
            expect(lco_build_exit(&builder), "end the random DAG");
         } else {
            const unsigned target =
               b + 2 + ((state = state * 1664525u + 1013904223u) % 2);
            const unsigned clamped = target < blocks ? target : blocks - 1;
            /* Conditional branch: the fall-through b+1 is always reachable,
             * so every block is reachable and the oracle and the DFS start
             * from the same set. */
            expect(lco_build_czb(&builder, lco_fixed(LCO_REG_SGPR, 0),
                                  lco_constant(clamped)),
                   "branch forward in the random DAG");
            pred_mask[b + 1] |= 1u << b;
            pred_mask[clamped] |= 1u << b;
         }
      }

      /* Independent reaching-definitions oracle. */
      uint64_t out[blocks] = {0};
      for (unsigned b = 0; b < blocks; ++b) {
         uint64_t reach = 0;
         for (unsigned p = 0; p < b; ++p)
            if (pred_mask[b] & (1u << p))
               reach |= out[p];
         const struct lco_block *instrs = block[b];
         for (size_t i = 0; i < instrs->instruction_count; ++i) {
            const struct lco_instr *instr = instrs->instructions[i];
            const uint32_t pos = b * 1024u + (uint32_t)i;
            for (unsigned s = 0; s < instr->num_srcs; ++s) {
               const struct lco_index src = instr->srcs[s];
               if (src.kind != LCO_INDEX_TEMP)
                  continue;
               uint64_t bits = reach;
               while (bits) {
                  const unsigned id = __builtin_ctzll(bits);
                  bits &= bits - 1;
                  if (defs[id].temp != src.value)
                     continue;
                  ++defs[id].use_count;
                  defs[id].has_use = true;
                  if (pos < defs[id].first_pos)
                     defs[id].first_pos = pos;
                  if (pos > defs[id].last_pos)
                     defs[id].last_pos = pos;
               }
            }
            uint64_t next = reach;
            for (unsigned d = 0; d < instr->num_defs; ++d) {
               const struct lco_index def = instr->defs[d];
               if (def.kind != LCO_INDEX_TEMP)
                  continue;
               for (unsigned id = 0; id < def_count; ++id)
                  if (defs[id].temp == def.value)
                     next &= ~(UINT64_C(1) << id);
            }
            for (unsigned id = 0; id < def_count; ++id) {
               if (defs[id].block != b ||
                   defs[id].instr != (uint32_t)i)
                  continue;
               next |= UINT64_C(1) << id;
            }
            reach = next;
         }
         out[b] = reach;
      }

      struct lco_live_ranges ranges;
      expect(lco_live_ranges_build(&program, &ranges) && ranges.resolvable,
             "build ranges for the random DAG");
      unsigned multi_def = 0, used_ranges = 0;
      for (unsigned t = 0; t < temps; ++t) {
         if (ranges.count[temp[t].value] > 1)
            ++multi_def;
         for (uint32_t r = ranges.start[temp[t].value];
              r < ranges.start[temp[t].value + 1]; ++r)
            used_ranges += ranges.ranges[r].has_use;
      }
      expect(multi_def != 0 && used_ranges != 0,
             "the random DAG exercises multi-definition and used ranges");
      uint32_t cursor[temps];
      for (unsigned t = 0; t < temps; ++t)
         cursor[t] = ranges.start[temp[t].value];
      for (unsigned id = 0; id < def_count; ++id) {
         const struct range_ref_def *ref = &defs[id];
         const struct lco_live_range *range =
            &ranges.ranges[cursor[ref->temp]++];
         const uint32_t def_pos = ref->block * 1024u + ref->instr;
         const uint32_t first_pos =
            ref->has_use ? ref->first_pos : def_pos;
         const uint32_t start_pos =
            ref->has_use && first_pos < def_pos ? first_pos : def_pos;
         const uint32_t last_pos =
            ref->has_use ? ref->last_pos : def_pos;
         expect(range->def_block == ref->block &&
                   range->def_instr == ref->instr &&
                   range->has_use == ref->has_use &&
                   range->use_count == ref->use_count &&
                   range->start_block == start_pos / 1024u &&
                   range->start_instr == start_pos % 1024u &&
                   range->last_use_block == last_pos / 1024u &&
                   range->last_use_instr == last_pos % 1024u &&
                   range->end_block == MAX2(range->def_block,
                                            last_pos / 1024u) &&
                   !range->wraps,
                "the random DAG range matches the reaching-definition oracle");
      }
      lco_live_ranges_finish(&ranges);
      lco_program_finish(&program);
   }
}

/* Deterministic random loop cross-check.  Same generator as the DAG test but
 * the last block branches back to block 0, so the reaching-definitions oracle
 * has to iterate to a fixed point instead of one forward pass.  Wrapped ranges
 * are compared on the use count only: the DFS reports the loop boundary for
 * start/end, which is a different (and separately tested) view. */
static void
test_live_ranges_random_loop(void)
{
   for (unsigned seed = 1; seed <= 6; ++seed) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      enum { blocks = 6, temps = 4, max_defs = 48 };
      struct lco_block *block[blocks];
      struct lco_index temp[temps];
      for (unsigned t = 0; t < temps; ++t)
         temp[t] = lco_temp(&program, LCO_REG_VGPR);
      const struct lco_index carried = lco_temp(&program, LCO_REG_VGPR);
      for (unsigned b = 0; b < blocks; ++b)
         block[b] = lco_program_create_block(&program);

      uint32_t state = seed * 2654435761u;
      unsigned pred_mask[blocks] = {0};
      struct range_ref_def defs[max_defs];
      unsigned def_count = 0;
      for (unsigned b = 0; b < blocks; ++b) {
         struct lco_builder builder = lco_builder_init(&program, block[b]);
         if (b == 0) {
            /* Read a value that only the latch defines: the back edge makes
             * this range wrap. */
            expect(lco_build_v_mov_b32(&builder, temp[2], carried),
                   "read the loop-carried value in the header");
            const struct lco_instr *carry_use =
               block[0]->instructions[block[0]->instruction_count - 1];
            for (unsigned d = 0; d < carry_use->num_defs; ++d)
               if (carry_use->defs[d].kind == LCO_INDEX_TEMP)
                  defs[def_count++] = (struct range_ref_def){
                     .temp = (uint8_t)carry_use->defs[d].value,
                     .block = 0,
                     .instr = (uint32_t)(block[0]->instruction_count - 1),
                     .first_pos = UINT32_MAX,
                  };
         }
         expect(lco_build_v_mov_imm_b32(&builder, temp[0], lco_constant(b)),
                "seed the random loop with a definition");
         const struct lco_instr *seed_def =
            block[b]->instructions[block[b]->instruction_count - 1];
         defs[def_count++] = (struct range_ref_def){
            .temp = (uint8_t)seed_def->defs[0].value,
            .block = b,
            .instr = (uint32_t)(block[b]->instruction_count - 1),
            .first_pos = UINT32_MAX,
         };
         expect(lco_build_v_mov_b32(&builder, temp[1], temp[0]),
                "seed the random loop with a use");
         seed_def = block[b]->instructions[block[b]->instruction_count - 1];
         defs[def_count++] = (struct range_ref_def){
            .temp = (uint8_t)seed_def->defs[0].value,
            .block = b,
            .instr = (uint32_t)(block[b]->instruction_count - 1),
            .first_pos = UINT32_MAX,
         };
         const unsigned count = (state = state * 1664525u + 1013904223u) % 2;
         for (unsigned k = 0; k < count; ++k) {
            const unsigned t = (state = state * 1664525u + 1013904223u) % temps;
            const bool imm = (state = state * 1664525u + 1013904223u) % 2;
            bool built;
            if (imm) {
               built = lco_build_v_mov_imm_b32(&builder, temp[t],
                                                lco_constant(k));
            } else {
               const unsigned s =
                  (state = state * 1664525u + 1013904223u) % temps;
               built = lco_build_v_mov_b32(&builder, temp[t], temp[s]);
            }
            expect(built, "build a random loop instruction");
            const struct lco_instr *instr =
               block[b]->instructions[block[b]->instruction_count - 1];
            for (unsigned d = 0; d < instr->num_defs; ++d)
               if (instr->defs[d].kind == LCO_INDEX_TEMP) {
                  expect(def_count < max_defs,
                         "the random loop stays in its def budget");
                  defs[def_count++] = (struct range_ref_def){
                     .temp = (uint8_t)instr->defs[d].value,
                     .block = b,
                     .instr = (uint32_t)(block[b]->instruction_count - 1),
                     .first_pos = UINT32_MAX,
                  };
               }
         }
         if (b + 1 == blocks) {
            expect(lco_build_v_mov_b32(&builder, carried, temp[1]),
                   "define the loop-carried value in the latch");
            const struct lco_instr *carry_def =
               block[b]->instructions[block[b]->instruction_count - 1];
            for (unsigned d = 0; d < carry_def->num_defs; ++d)
               if (carry_def->defs[d].kind == LCO_INDEX_TEMP)
                  defs[def_count++] = (struct range_ref_def){
                     .temp = (uint8_t)carry_def->defs[d].value,
                     .block = b,
                     .instr = (uint32_t)(block[b]->instruction_count - 1),
                     .first_pos = UINT32_MAX,
                  };
            expect(lco_build_b(&builder, lco_constant(0)),
                   "jump back to the loop header");
            pred_mask[0] |= 1u << b;
         } else {
            const unsigned clamped = MIN2(b + 2, blocks - 1);
            expect(lco_build_czb(&builder, lco_fixed(LCO_REG_SGPR, 0),
                                  lco_constant(clamped)),
                   "branch forward inside the loop");
            pred_mask[b + 1] |= 1u << b;
            pred_mask[clamped] |= 1u << b;
         }
      }

      /* Fixed-point reaching definitions: only the exit sets matter here. */
      uint64_t out[blocks] = {0};
      for (unsigned iter = 0; iter < blocks * 4; ++iter) {
         uint64_t next[blocks];
         for (unsigned b = 0; b < blocks; ++b) {
            uint64_t reach = 0;
            for (unsigned p = 0; p < blocks; ++p)
               if (pred_mask[b] & (1u << p))
                  reach |= out[p];
            const struct lco_block *instrs = block[b];
            for (size_t i = 0; i < instrs->instruction_count; ++i) {
               const struct lco_instr *instr = instrs->instructions[i];
               for (unsigned d = 0; d < instr->num_defs; ++d) {
                  const struct lco_index def = instr->defs[d];
                  if (def.kind != LCO_INDEX_TEMP)
                     continue;
                  for (unsigned id = 0; id < def_count; ++id)
                     if (defs[id].temp == def.value)
                        reach &= ~(UINT64_C(1) << id);
               }
               for (unsigned id = 0; id < def_count; ++id)
                  if (defs[id].block == b && defs[id].instr == (uint32_t)i)
                     reach |= UINT64_C(1) << id;
            }
            next[b] = reach;
         }
         const bool same = memcmp(next, out, sizeof(out)) == 0;
         memcpy(out, next, sizeof(out));
         if (same)
            break;
      }

      /* One final pass with the converged exit sets for the use positions. */
      for (unsigned b = 0; b < blocks; ++b) {
         uint64_t reach = 0;
         for (unsigned p = 0; p < blocks; ++p)
            if (pred_mask[b] & (1u << p))
               reach |= out[p];
         const struct lco_block *instrs = block[b];
         for (size_t i = 0; i < instrs->instruction_count; ++i) {
            const struct lco_instr *instr = instrs->instructions[i];
            const uint32_t pos = b * 1024u + (uint32_t)i;
            for (unsigned s = 0; s < instr->num_srcs; ++s) {
               const struct lco_index src = instr->srcs[s];
               if (src.kind != LCO_INDEX_TEMP)
                  continue;
               uint64_t bits = reach;
               while (bits) {
                  const unsigned id = __builtin_ctzll(bits);
                  bits &= bits - 1;
                  if (defs[id].temp != src.value)
                     continue;
                  ++defs[id].use_count;
                  defs[id].has_use = true;
                  if (pos < defs[id].first_pos)
                     defs[id].first_pos = pos;
                  if (pos > defs[id].last_pos)
                     defs[id].last_pos = pos;
               }
            }
            for (unsigned d = 0; d < instr->num_defs; ++d) {
               const struct lco_index def = instr->defs[d];
               if (def.kind != LCO_INDEX_TEMP)
                  continue;
               for (unsigned id = 0; id < def_count; ++id)
                  if (defs[id].temp == def.value)
                     reach &= ~(UINT64_C(1) << id);
            }
            for (unsigned id = 0; id < def_count; ++id)
               if (defs[id].block == b && defs[id].instr == (uint32_t)i)
                  reach |= UINT64_C(1) << id;
         }
      }

      struct lco_live_ranges ranges;
      expect(lco_live_ranges_build(&program, &ranges) && ranges.resolvable,
             "build ranges for the random loop");
      /* The loop-carried temporary is a fifth temp, so the per-temp tables
       * must cover temps + 1 entries. */
      uint32_t cursor[temps + 1];
      for (unsigned t = 0; t < temps; ++t)
         cursor[temp[t].value] = ranges.start[temp[t].value];
      cursor[carried.value] = ranges.start[carried.value];
      unsigned oracle_defs[temps + 1] = {0};
      for (unsigned id = 0; id < def_count; ++id)
         if (defs[id].temp <= temps)
            ++oracle_defs[defs[id].temp];
      for (unsigned t = 0; t <= temps; ++t) {
         const uint32_t id = t < temps ? temp[t].value : carried.value;
         if (oracle_defs[id] != ranges.count[id])
            fprintf(stderr,
                    "loop liveness: temp %u has %u oracle defs but %u ranges\n",
                    id, oracle_defs[id], ranges.count[id]);
      }
      unsigned wrapped = 0;
      for (unsigned id = 0; id < def_count; ++id) {
         const struct range_ref_def *ref = &defs[id];
         expect(cursor[ref->temp] < ranges.start[ref->temp + 1],
                "the random loop range list has an entry for every oracle "
                "definition");
         const struct lco_live_range *range =
            &ranges.ranges[cursor[ref->temp]++];
         wrapped += range->wraps;
         expect(range->def_block == ref->block &&
                   range->def_instr == ref->instr,
                "the random loop range starts at the oracle definition");
         if (range->use_count != ref->use_count)
            fprintf(stderr,
                    "loop liveness mismatch: temp %u def b%u/i%u uses %u vs %u "
                    "wraps %d\n",
                    ref->temp, ref->block, ref->instr, ref->use_count,
                    range->use_count, (int)range->wraps);
         expect(range->has_use == ref->has_use &&
                   range->use_count == ref->use_count,
                "the random loop range use count matches the fixed point");
         if (range->wraps)
            continue;
         const uint32_t def_pos = ref->block * 1024u + ref->instr;
         const uint32_t last_pos = ref->has_use ? ref->last_pos : def_pos;
         expect(range->last_use_block == last_pos / 1024u &&
                   range->last_use_instr == last_pos % 1024u &&
                   range->end_block == MAX2(range->def_block,
                                            last_pos / 1024u),
                "a non-wrapped loop range keeps the forward position view");
      }
      expect(wrapped != 0,
             "the random loop produces at least one wrapped range");
      lco_live_ranges_finish(&ranges);
      lco_program_finish(&program);
   }
}

/* P2-5 first slice: pressure-driven rematerialization.
 *
 * The fixture is three blocks.  The entry defines 300 vector constants, the
 * middle block makes them live across a block boundary, and the tail reads all
 * of them.  Linear RA holds every definition until its last use, so the
 * 256-register file cannot hold the 300 constants: the allocator refuses with
 * VGPR exhaustion.  Rebuilding each immediate at its use makes the original
 * definition dead (the allocator releases a zero-use definition where it is
 * defined), and the same program fits.  The pressure service is the same-build
 * measurement: its peak in the tail block must fall from >= 256 to below the
 * limit.
 *
 * The pass is opt-in (LCO_REMAT_PRESSURE=1), so the control run without the
 * variable must leave the program untouched. */
static void
build_remat_pressure_fixture(struct lco_program *program, bool copies,
                             struct lco_index *values, unsigned count)
{
   lco_program_init(program, MESA_SHADER_FRAGMENT);
   struct lco_block *entry = lco_program_create_block(program);
   struct lco_block *middle = lco_program_create_block(program);
   struct lco_block *tail = lco_program_create_block(program);
   expect(entry && middle && tail, "create the pressure-remat blocks");

   struct lco_builder b = lco_builder_init(program, entry);
   if (copies) {
      /* The other measured form: a vector copy of a scalar (78 of the 244
       * pinned vectors in the geometry shader that motivated the pass).  The
       * scalar source has one definition, so rebuilding the copy at the use
       * cannot read a clobbered value. */
      const struct lco_index source = lco_temp(program, LCO_REG_SGPR);
      expect(lco_build_s_mov_imm_b32(&b, source, lco_constant(7)),
             "define the copied scalar");
      for (unsigned i = 0; i < count; ++i) {
         values[i] = lco_temp(program, LCO_REG_VGPR);
         expect(lco_build_v_mov_b32(&b, values[i], source),
                "build a long-lived copy");
      }
   } else {
      for (unsigned i = 0; i < count; ++i) {
         values[i] = lco_temp(program, LCO_REG_VGPR);
         expect(lco_build_v_mov_imm_b32(&b, values[i], lco_constant(i)),
                "build a long-lived constant");
      }
   }
   expect(lco_build_b(&b, lco_constant(1)), "enter the pressure block");

   b = lco_builder_init(program, middle);
   expect(lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 7),
                              lco_fixed(LCO_REG_VGPR, 6)) &&
             lco_build_b(&b, lco_constant(2)),
          "build the middle block");

   b = lco_builder_init(program, tail);
   for (unsigned i = 0; i < count; ++i)
      expect(lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 7), values[i]),
             "read a long-lived constant");
   expect(lco_build_check(&b) && lco_build_exit(&b),
          "terminate the pressure-remat fixture");
}

/* The driver can retry an allocation failure during quad lowering. */
static void
test_lower_oom_is_classified(void)
{
   for (unsigned nth = 1; ; ++nth) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, block);
      expect(lco_build_p_quad_perm(&b, lco_fixed(LCO_REG_VGPR, 1),
                                        lco_fixed(LCO_REG_VGPR, 2),
                                        lco_constant(0)) &&
                 lco_build_exit(&b),
             "build the quad-broadcast lowering fixture");
      char error[160] = {0};
      const size_t failures_before = lco_alloc_failure_count();
      lco_alloc_fail_after(nth);
      const bool ok = lco_lower_program(&program, error, sizeof(error));
      const bool injected = lco_alloc_failure_count() != failures_before;
      lco_alloc_fail_after(0);
      if (!ok) {
         expect(program.failure == LCO_FAILURE_OUT_OF_MEMORY,
                "a failed lowering reports out of memory");
         expect(error[0] != 0, "a failed lowering carries a diagnostic");
      } else {
         expect(!injected,
                "the lowering does not swallow an injected allocation failure");
         expect(program.failure == LCO_FAILURE_NONE,
                "a successful lowering leaves the failure reason clear");
      }
      lco_program_finish(&program);
      if (ok)
         break;
   }
}

/* Graphics Shader Info has a 16-bit byte-size field; compute dispatches carry
 * only an entry address through MCS and retain the full uploaded binary size. */
static void
test_code_size_limit_is_graphics_only(void)
{
   const unsigned adds = 8300;
   const mesa_shader_stage stages[] = {MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE};
   for (unsigned s = 0; s < ARRAY_SIZE(stages); ++s) {
      struct lco_program program;
      lco_program_init(&program, stages[s]);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, block);
      struct lco_index value = lco_fixed(LCO_REG_VGPR, 0);
      bool built = true;
      for (unsigned i = 0; built && i < adds; ++i) {
         const struct lco_index next = lco_temp(&program, LCO_REG_VGPR);
         built = lco_build_v_add_f32(&b, next, value,
                                     lco_constant(0x3f800000));
         if (built)
            value = next;
      }
      if (built)
         built = lco_build_v_add_f32(&b, lco_fixed(LCO_REG_VGPR, 1), value,
                                     lco_constant(0x3f800000));
      if (built)
         built = lco_build_exit(&b);
      expect(built, "build the oversized fixture");
      struct lco_compile_options options = {0};
      struct lco_binary binary = {0};
      const enum lco_status status =
         lco_compile_program(&program, &options, &binary);
      if (stages[s] == MESA_SHADER_COMPUTE) {
         expect(status == LCO_SUCCESS,
                "compute binaries may exceed the graphics size field");
         expect(binary.code_size > UINT16_MAX &&
                   binary.info.binary_size == binary.code_size,
                "compute keeps its full binary size for MCS upload");
      } else {
         expect(status != LCO_SUCCESS,
                "oversized graphics binaries are refused");
         expect(binary.failure == LCO_FAILURE_SHADER_CODE_SIZE,
                "oversized graphics reports the shader code size failure");
      }
      lco_binary_finish(&binary);
      lco_program_finish(&program);
   }
}

static void
test_remat_pressure_pipeline(void)
{
   enum { constants = 300 };
   struct lco_index values[constants];
   struct lco_compile_options options = {0};
   struct lco_binary binary = {0};

   struct lco_program program;
   build_remat_pressure_fixture(&program, false, values, constants);
   const enum lco_status refused =
      lco_compile_program(&program, &options, &binary);
   expect(refused != LCO_SUCCESS &&
             binary.failure == LCO_FAILURE_VGPR_EXHAUSTED,
          "the pipeline refuses the fixture without pressure remat");
   lco_binary_finish(&binary);
   lco_program_finish(&program);

   build_remat_pressure_fixture(&program, false, values, constants);
   options.enable_pressure_remat = true;
   const enum lco_status status =
      lco_compile_program(&program, &options, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "remat pipeline status %d: %s\n", (int)status,
              binary.error);
   expect(status == LCO_SUCCESS,
          "the pipeline compiles the fixture with pressure remat");
   expect(binary.code && binary.code_size,
          "the pressure-remat pipeline emits a binary");
   expect(binary.info.num_vgprs <= LCO_ABI_VISIBLE_VGPR_COUNT,
          "the pressure-remat pipeline binary fits the VGPR file");
   if (getenv("LCO_REMAT_REPORT"))
      fprintf(stderr,
              "remat pipeline: %zu instructions, %u SGPR, %u VGPR\n",
              (size_t)binary.instruction_count, (unsigned)binary.info.num_sgprs,
              (unsigned)binary.info.num_vgprs);
   lco_binary_finish(&binary);
   lco_program_finish(&program);
}

/* Deterministic random-CFG fuzz over the allocator (AGENTS.md section 5 fuzz
 * stage).  Off by default; run with LCO_IR_FUZZ=<iterations>.  Each iteration
 * builds a small random CFG with back edges, cross-block uses, two-address
 * v_mac and mixed classes, then runs lco_assign_registers.  Allocation may
 * legitimately fail on register pressure, so only a crash, an out-of-range
 * register count or a validation failure after a successful allocation is a
 * bug.  The seed is fixed, so a failing iteration is reproducible. */
static uint32_t fuzz_state;

static uint32_t
fuzz_step(void)
{
   uint32_t x = fuzz_state;
   x ^= x << 13;
   x ^= x >> 17;
   x ^= x << 5;
   fuzz_state = x;
   return x;
}

static uint32_t
fuzz_below(uint32_t limit)
{
   return limit ? fuzz_step() % limit : 0;
}

static void
test_ir_fuzz(void)
{
   const char *env = getenv("LCO_IR_FUZZ");
   if (!env)
      return;
   const unsigned iterations = (unsigned)strtoul(env, NULL, 10);
   fuzz_state = 0x5eed1234u;
   unsigned allocated = 0, refused = 0;
   unsigned with_mac = 0, with_back_edge = 0, materialized = 0;

   for (unsigned it = 0; it < iterations; ++it) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      const unsigned block_count = 1 + fuzz_below(7);
      struct lco_index vgprs[128], sgprs[128];
      unsigned vgpr_count = 0, sgpr_count = 0;
      bool built = true;
      bool had_mac = false, had_back_edge = false;

      for (unsigned b = 0; b < block_count && built; ++b) {
         struct lco_block *block = lco_program_create_block(&program);
         struct lco_builder builder = lco_builder_init(&program, block);
         const unsigned instruction_count = fuzz_below(14);
         for (unsigned i = 0; i < instruction_count && built; ++i) {
            const bool use_vgpr = fuzz_below(4) != 0;
            const enum lco_reg_class reg_class =
               use_vgpr ? LCO_REG_VGPR : LCO_REG_SGPR;
            struct lco_index *pool = use_vgpr ? vgprs : sgprs;
            const unsigned pool_count = use_vgpr ? vgpr_count : sgpr_count;
            const struct lco_index def = lco_temp(&program, reg_class);
            /* Bias the sources towards the earliest temporaries so values
             * stay live across blocks and the pin rule is exercised. */
            const unsigned first =
               pool_count ? fuzz_below(pool_count / 4 + 1) : 0;
            const struct lco_index src0 =
               pool_count ? pool[fuzz_below(2) ? fuzz_below(pool_count) : first]
                          : lco_constant(fuzz_below(64));
            const struct lco_index src1 =
               pool_count ? pool[fuzz_below(2) ? fuzz_below(pool_count) : first]
                          : lco_constant(fuzz_below(64));

            if (use_vgpr && fuzz_below(4) == 0 && vgpr_count) {
               /* Manual two-address v_mac: srcs[2] is the tied addend. */
               struct lco_instr *mac =
                  lco_instr_create(LCO_OPCODE_V_MAC_F32);
               built = mac && lco_instr_set_def(mac, 0, def) &&
                       lco_instr_set_src(mac, 0, src0) &&
                       lco_instr_set_src(mac, 1, src1) &&
                       lco_instr_set_src(mac, 2,
                                         vgprs[fuzz_below(vgpr_count)]) &&
                       lco_block_add_instr(block, mac);
               if (!built)
                  free(mac);
               else
                  had_mac = true;
            } else {
               const unsigned choice = fuzz_below(use_vgpr ? 4 : 3);
               if (use_vgpr && choice == 0)
                  built = lco_build_p_copy(&builder, def, src0) != NULL;
               else if (use_vgpr && choice == 1)
                  built = lco_build_v_mov_b32(&builder, def, src0) != NULL;
               else if (use_vgpr && choice == 2)
                  built = lco_build_v_mul_f32(&builder, def, src0, src1) != NULL;
               else if (use_vgpr)
                  built = lco_build_v_mov_imm_b32(&builder, def,
                                                  lco_constant(fuzz_below(64))) !=
                          NULL;
               else if (choice == 0)
                  built = lco_build_p_copy(&builder, def, src0) != NULL;
               else
                  built = lco_build_s_add_i32(&builder, def, src0, src1) != NULL;
            }
            if (!built)
               break;
            if (use_vgpr)
               vgprs[vgpr_count++] = def;
            else
               sgprs[sgpr_count++] = def;
         }
         if (!built)
            break;
         /* Branch backwards (or to self) so every program has a loop and the
          * loop-carried pin path runs. */
         if (b + 1 < block_count) {
            built = lco_build_b(&builder, lco_constant(fuzz_below(b + 1))) !=
                    NULL;
            had_back_edge = true;
         }
         else
            built = lco_build_exit(&builder) != NULL;
      }

      size_t before = 0;
      for (size_t b = 0; b < program.block_count; ++b)
         before += program.blocks[b]->instruction_count;

      if (built) {
         char error[192] = {0};
         unsigned num_sgprs = 0, num_vgprs = 0;
         if (lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                  sizeof(error))) {
            ++allocated;
            if (had_mac)
               ++with_mac;
            if (had_back_edge)
               ++with_back_edge;
            size_t after = 0;
            for (size_t b = 0; b < program.block_count; ++b)
               after += program.blocks[b]->instruction_count;
            if (after > before)
               ++materialized;
            expect(lco_validate_program(&program, true, error,
                                        sizeof(error)),
                   error);
            expect(num_sgprs <= LCO_ABI_ORDINARY_SGPR_COUNT &&
                      num_vgprs <= LCO_ABI_VISIBLE_VGPR_COUNT,
                   "RA reports register counts within the file");
         } else {
            ++refused;
         }
      }
      lco_program_finish(&program);
   }
   fprintf(stderr,
           "ir-fuzz iterations=%u allocated=%u refused=%u mac=%u back_edge=%u "
           "materialized=%u\n",
           iterations, allocated, refused, with_mac, with_back_edge,
           materialized);
}


/* ---- natural loops (Phase 1 CFG) ----------------------------------------- */

static void
test_cfg_no_loops(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_builder b0 = lco_builder_init(&program, entry);
   expect(lco_build_cb(&b0, lco_fixed(LCO_REG_SGPR, 0), lco_constant(2)),
          "branch to the second arm");
   struct lco_block *left = lco_program_create_block(&program);
   struct lco_builder bl = lco_builder_init(&program, left);
   expect(lco_build_b(&bl, lco_constant(3)), "join from the left arm");
   struct lco_block *right = lco_program_create_block(&program);
   struct lco_builder br = lco_builder_init(&program, right);
   expect(lco_build_b(&br, lco_constant(3)), "join from the right arm");
   struct lco_block *join = lco_program_create_block(&program);
   struct lco_builder bj = lco_builder_init(&program, join);
   expect(lco_build_exit(&bj), "leave the diamond");

   struct lco_cfg cfg;
   uint32_t header[4] = {0};
   expect(lco_cfg_build(&program, &cfg) && cfg.resolvable &&
             lco_cfg_compute_loops(&cfg, header, NULL),
          "loop discovery solves an acyclic CFG");
   for (unsigned i = 0; i < 4; ++i)
      expect(header[i] == UINT32_MAX, "an acyclic block is in no loop");
   lco_cfg_finish(&cfg);
   lco_program_finish(&program);
}

static void
test_cfg_single_loop(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *preheader = lco_program_create_block(&program);
   struct lco_builder b0 = lco_builder_init(&program, preheader);
   expect(lco_build_b(&b0, lco_constant(1)), "enter the loop");
   struct lco_block *header_block = lco_program_create_block(&program);
   struct lco_builder bh = lco_builder_init(&program, header_block);
   expect(lco_build_czb(&bh, lco_fixed(LCO_REG_SGPR, 1), lco_constant(1)),
          "branch back to the header");
   struct lco_block *exit_block = lco_program_create_block(&program);
   struct lco_builder be = lco_builder_init(&program, exit_block);
   expect(lco_build_exit(&be), "leave the loop");

   struct lco_cfg cfg;
   uint32_t header[3] = {0};
   expect(lco_cfg_build(&program, &cfg) && cfg.resolvable &&
             lco_cfg_compute_loops(&cfg, header, NULL),
          "loop discovery solves a single loop");
   expect(header[1] == 1,
          "the loop header is the innermost header of its own block");
   expect(header[0] == UINT32_MAX && header[2] == UINT32_MAX,
          "the preheader and the exit stay outside the loop");
   lco_cfg_finish(&cfg);
   lco_program_finish(&program);
}

static void
test_cfg_nested_loops(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *preheader = lco_program_create_block(&program);
   struct lco_builder b0 = lco_builder_init(&program, preheader);
   expect(lco_build_b(&b0, lco_constant(1)), "enter the outer loop");
   struct lco_block *outer = lco_program_create_block(&program);
   struct lco_builder bo = lco_builder_init(&program, outer);
   expect(lco_build_b(&bo, lco_constant(2)), "enter the inner loop");
   struct lco_block *inner = lco_program_create_block(&program);
   struct lco_builder bi = lco_builder_init(&program, inner);
   expect(lco_build_czb(&bi, lco_fixed(LCO_REG_SGPR, 0), lco_constant(2)),
          "branch back to the inner header");
   struct lco_block *outer_latch = lco_program_create_block(&program);
   struct lco_builder bl = lco_builder_init(&program, outer_latch);
   expect(lco_build_czb(&bl, lco_fixed(LCO_REG_SGPR, 1), lco_constant(1)),
          "branch back to the outer header");
   struct lco_block *exit_block = lco_program_create_block(&program);
   struct lco_builder be = lco_builder_init(&program, exit_block);
   expect(lco_build_exit(&be), "leave the nest");

   struct lco_cfg cfg;
   uint32_t header[5] = {0};
   uint32_t parent[5] = {0};
   expect(lco_cfg_build(&program, &cfg) && cfg.resolvable &&
             lco_cfg_compute_loops(&cfg, header, parent),
          "loop discovery solves nested loops");
   expect(header[1] == 1 && header[3] == 1,
          "the outer header and its latch belong to the outer loop");
   expect(header[2] == 2,
          "the inner header keeps the innermost header");
   expect(header[0] == UINT32_MAX && header[4] == UINT32_MAX,
          "the preheader and the exit are in no loop");
   expect(parent[2] == 1 && parent[1] == UINT32_MAX,
          "the inner header names the outer one as its parent");
   lco_cfg_finish(&cfg);
   lco_program_finish(&program);
}


/* ---- post-dominators (Phase 1 CFG) --------------------------------------- */


static void
test_cfg_edge_kinds_and_layout(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);

   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_builder b0 = lco_builder_init(&program, entry);
   expect(lco_build_cb(&b0, lco_fixed(LCO_REG_SGPR, 0), lco_constant(2)),
          "branch to the diamond's right arm");

   struct lco_block *left = lco_program_create_block(&program);
   struct lco_builder bl = lco_builder_init(&program, left);
   expect(lco_build_b(&bl, lco_constant(3)), "left arm joins");

   struct lco_block *right = lco_program_create_block(&program);
   struct lco_builder br = lco_builder_init(&program, right);
   expect(lco_build_b(&br, lco_constant(3)), "right arm joins");

   struct lco_block *join = lco_program_create_block(&program);
   struct lco_builder bj = lco_builder_init(&program, join);
   expect(lco_build_exit(&bj), "the join exits");

   struct lco_block *unreachable = lco_program_create_block(&program);
   struct lco_builder bu = lco_builder_init(&program, unreachable);
   expect(lco_build_exit(&bu), "append an unreachable block");

   struct lco_cfg cfg;
   expect(lco_cfg_build(&program, &cfg) && cfg.resolvable,
          "build the diamond CFG");
   expect(lco_cfg_edge_kind(&cfg, 0, 0) == LCO_CFG_EDGE_BRANCH &&
             lco_cfg_edge_kind(&cfg, 0, 1) == LCO_CFG_EDGE_FALLTHROUGH &&
             lco_cfg_edge_kind(&cfg, 1, 0) == LCO_CFG_EDGE_BRANCH &&
             lco_cfg_edge_kind(&cfg, 2, 0) == LCO_CFG_EDGE_BRANCH &&
             lco_cfg_edge_kind(&cfg, 3, 0) == LCO_CFG_EDGE_NONE &&
             lco_cfg_edge_kind(&cfg, 4, 0) == LCO_CFG_EDGE_NONE &&
             lco_cfg_edge_kind(&cfg, 9, 0) == LCO_CFG_EDGE_NONE,
          "conditional branches expose branch and fall-through kinds, and "
          "an absent successor has no kind");
   expect(lco_cfg_compute_layout(&cfg) && cfg.layout_valid,
          "compute a layout order independent of block index");
   bool seen[5] = {0};
   for (unsigned i = 0; i < 5; ++i) {
      expect(cfg.layout_order[i] < 5 && !seen[cfg.layout_order[i]] &&
                cfg.layout_index[cfg.layout_order[i]] == i,
             "the layout order is a permutation and its index is its inverse");
      seen[cfg.layout_order[i]] = true;
   }
   expect(cfg.layout_index[0] == 0 &&
             cfg.layout_index[1] < cfg.layout_index[3] &&
             cfg.layout_index[2] < cfg.layout_index[3] &&
             cfg.layout_index[4] == 4,
          "reverse postorder places predecessors before successors and "
          "appends unreachable blocks");
   lco_cfg_finish(&cfg);
   lco_program_finish(&program);
}

static void
test_cfg_layout_loop_back_edge(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);

   struct lco_block *preheader = lco_program_create_block(&program);
   struct lco_builder b0 = lco_builder_init(&program, preheader);
   expect(lco_build_b(&b0, lco_constant(1)), "enter the layout loop");

   struct lco_block *header = lco_program_create_block(&program);
   struct lco_builder bh = lco_builder_init(&program, header);
   expect(lco_build_czb(&bh, lco_fixed(LCO_REG_SGPR, 0), lco_constant(3)),
          "leave or fall through to the loop body");

   struct lco_block *body = lco_program_create_block(&program);
   struct lco_builder bb = lco_builder_init(&program, body);
   expect(lco_build_b(&bb, lco_constant(1)), "back edge to the header");

   struct lco_block *exit_block = lco_program_create_block(&program);
   struct lco_builder be = lco_builder_init(&program, exit_block);
   expect(lco_build_exit(&be), "leave the layout loop");

   struct lco_cfg cfg;
   expect(lco_cfg_build(&program, &cfg) && cfg.resolvable &&
             lco_cfg_compute_layout(&cfg),
          "compute the loop layout");
   expect(lco_cfg_edge_kind(&cfg, 1, 0) == LCO_CFG_EDGE_BRANCH &&
             lco_cfg_edge_kind(&cfg, 1, 1) == LCO_CFG_EDGE_FALLTHROUGH &&
             lco_cfg_edge_kind(&cfg, 2, 0) == LCO_CFG_EDGE_BRANCH,
          "a CZB has a taken and a fall-through edge");
   expect(cfg.layout_index[0] < cfg.layout_index[1] &&
             cfg.layout_index[1] < cfg.layout_index[2] &&
             cfg.layout_index[2] > cfg.layout_index[1],
          "reverse postorder places the header before the body and the back "
          "edge goes to an earlier position");
   lco_cfg_finish(&cfg);
   lco_program_finish(&program);
}

static void
test_cfg_postdom_diamond(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_builder b0 = lco_builder_init(&program, entry);
   expect(lco_build_cb(&b0, lco_fixed(LCO_REG_SGPR, 0), lco_constant(2)),
          "branch to the second arm");
   struct lco_block *left = lco_program_create_block(&program);
   struct lco_builder bl = lco_builder_init(&program, left);
   expect(lco_build_b(&bl, lco_constant(3)), "join from the left arm");
   struct lco_block *right = lco_program_create_block(&program);
   struct lco_builder br = lco_builder_init(&program, right);
   expect(lco_build_b(&br, lco_constant(3)), "join from the right arm");
   struct lco_block *join = lco_program_create_block(&program);
   struct lco_builder bj = lco_builder_init(&program, join);
   expect(lco_build_exit(&bj), "leave the diamond");

   struct lco_cfg cfg;
   expect(lco_cfg_build(&program, &cfg) && cfg.resolvable &&
             lco_cfg_compute_postdom(&cfg),
          "post-dominators solve a diamond");
   expect(lco_cfg_postdominates(&cfg, 3, 3) &&
             lco_cfg_postdominates(&cfg, 3, 0) &&
             lco_cfg_postdominates(&cfg, 3, 1) &&
             lco_cfg_postdominates(&cfg, 3, 2),
          "the join post-dominates the whole diamond");
   expect(!lco_cfg_postdominates(&cfg, 1, 0) &&
             !lco_cfg_postdominates(&cfg, 0, 3),
          "one arm does not post-dominate the entry, and the entry does not "
          "post-dominate the join");
   expect(lco_cfg_postdominates(&cfg, cfg.block_count, 0) &&
             lco_cfg_postdominates(&cfg, cfg.block_count, 3),
          "the virtual exit post-dominates every block that reaches it");
   lco_cfg_finish(&cfg);
   lco_program_finish(&program);
}

static void
test_cfg_postdom_loop(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *preheader = lco_program_create_block(&program);
   struct lco_builder b0 = lco_builder_init(&program, preheader);
   expect(lco_build_b(&b0, lco_constant(1)), "enter the loop");
   struct lco_block *header = lco_program_create_block(&program);
   struct lco_builder bh = lco_builder_init(&program, header);
   expect(lco_build_czb(&bh, lco_fixed(LCO_REG_SGPR, 1), lco_constant(1)),
          "branch back to the header");
   struct lco_block *exit_block = lco_program_create_block(&program);
   struct lco_builder be = lco_builder_init(&program, exit_block);
   expect(lco_build_exit(&be), "leave the loop");

   struct lco_cfg cfg;
   expect(lco_cfg_build(&program, &cfg) && cfg.resolvable &&
             lco_cfg_compute_postdom(&cfg),
          "post-dominators solve a loop");
   expect(lco_cfg_postdominates(&cfg, 1, 0),
          "the header post-dominates the preheader");
   expect(lco_cfg_postdominates(&cfg, 2, 1) &&
             lco_cfg_postdominates(&cfg, 2, 0),
          "the exit post-dominates the loop");
   expect(!lco_cfg_postdominates(&cfg, 1, 2),
          "the header does not post-dominate the exit");
   lco_cfg_finish(&cfg);
   lco_program_finish(&program);
}


/* The wait model is the second line of defence: a permute whose consumer runs
 * without an intervening check is a stale read and must be rejected. */
static void
test_wait_model_rejects_unchecked_sm_perm(void)
{
   const enum lco_opcode permutations[] = {
      LCO_OPCODE_V_BPERM_SM_B32, LCO_OPCODE_V_PERM_SM_B32,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(permutations); ++i) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder builder = lco_builder_init(&program, block);
      const struct lco_index result = lco_temp(&program, LCO_REG_VGPR);
      const struct lco_index sources[] = {
         lco_fixed(LCO_REG_VGPR, 2), lco_fixed(LCO_REG_VGPR, 3),
      };
      expect(lco_builder_insert(&builder, permutations[i], 1, &result, 2, sources),
             "permute a value through shared memory");
      struct lco_instr *wait = lco_build_check(&builder);
      expect(wait && lco_build_v_mov_b32(&builder, lco_temp(&program, LCO_REG_VGPR),
                                         result), "read the permuted value after the wait");
      char error[160] = {0};
      /* LG200 check domain bits distinguish a vector load from an LDS wait. */
      wait->check_domain = 0x2;
      expect(!lco_wait_model_validate_block(&program, 0, error, sizeof(error)),
             "a vector load wait leaves the permute result pending");
      wait->check_domain = 0x8;
      expect(lco_wait_model_validate_block(&program, 0, error, sizeof(error)),
             "an LDS wait drains the permute before its consumer");
      lco_program_finish(&program);
   }
}

/* P2-16: the lane-mask spiller has to predict exactly the answer the allocator
 * gives, so both now call lco_cfg_use_is_loop_carried().  Pin the rule on a
 * two-block loop: the definition sits in the preheader and the body reads it,
 * redefines it and reads it again. */
static void
test_cfg_loop_carried_use(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *preheader = lco_program_create_block(&program);
   struct lco_block *header_block = lco_program_create_block(&program);
   struct lco_block *exit_block = lco_program_create_block(&program);
   struct lco_block *body = lco_program_create_block(&program);

   const struct lco_index carried = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index first_use = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index second_use = lco_temp(&program, LCO_REG_VGPR);

   struct lco_builder b = lco_builder_init(&program, preheader);
   expect(lco_build_p_copy(&b, carried, lco_constant(7)) &&
             lco_build_b(&b, lco_constant(1)),
          "the preheader defines the value and enters the loop");

   /* The header falls through to the exit, so only the taken edge enters the
    * body; the body then branches back to the header. */
   b = lco_builder_init(&program, header_block);
   expect(lco_build_cb(&b, lco_fixed(LCO_REG_SGPR, 1), lco_constant(3)),
          "the header enters the body or falls through to the exit");

   b = lco_builder_init(&program, exit_block);
   expect(lco_build_exit(&b), "the exit terminates");

   b = lco_builder_init(&program, body);
   expect(lco_build_p_copy(&b, first_use, carried) &&
             lco_build_p_copy(&b, carried, lco_constant(9)) &&
             lco_build_p_copy(&b, second_use, carried) &&
             lco_build_b(&b, lco_constant(1)),
          "the body reads, redefines and reads the value again");

   struct lco_cfg cfg = {0};
   expect(lco_cfg_build(&program, &cfg) && lco_cfg_compute_idom(&cfg),
          "the loop CFG resolves");

   expect(lco_cfg_use_is_loop_carried(&program, &cfg, carried, 0, 3, 0),
          "a read the header dominates, of a value defined outside the loop, "
          "is loop carried");
   expect(!lco_cfg_use_is_loop_carried(&program, &cfg, carried, 0, 3, 2),
          "a redefinition earlier in the same block stops it being carried");
   expect(!lco_cfg_use_is_loop_carried(&program, &cfg, carried, 3, 3, 0),
          "a definition inside the loop is not carried");
   expect(!lco_cfg_use_is_loop_carried(&program, &cfg, carried, SIZE_MAX, 3, 0),
          "an unknown definition is never carried");
   /* The exit block is only reachable through the header, so the header
    * dominates it and the rule counts it as inside the loop (this is the
    * pre-existing meaning of "the loop body is what the header dominates").
    * The preheader is the block the header cannot dominate. */
   expect(!lco_cfg_use_is_loop_carried(&program, &cfg, carried, 0, 0, 0),
          "a read the header does not dominate is not carried");

   lco_cfg_finish(&cfg);
   lco_program_finish(&program);
}


static void
test_failure_reason_is_recorded(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_instr *bad = lco_instr_create(LCO_OPCODE_EXIT);
   expect(bad && lco_block_add_instr(block, bad), "build a one-block program");
   /* Corrupt the opcode: the index check rejects it before any pass runs. */
   bad->opcode = LCO_OPCODE_COUNT;

   struct lco_binary out = {0};
   expect(lco_compile_program(&program, NULL, &out) == LCO_ERROR_INVALID_IR &&
             out.failure == LCO_FAILURE_INVALID_IR,
          "an invalid program records a structured failure reason");
   lco_binary_finish(&out);
   lco_program_finish(&program);
}

/* UBSan caught the CFG builder reading one entry past lco_opcode_infos on the
 * program above: the comment claimed the index check runs before any pass, but
 * validation built the CFG first and the successor decoder indexed the table
 * with LCO_OPCODE_COUNT.  The validator now rejects the opcode before decoding
 * edges, and the decoder itself reports "unresolvable" instead of indexing. */
static void
test_invalid_opcode_is_fail_closed(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_instr *bad = lco_instr_create(LCO_OPCODE_CB);
   expect(bad && lco_block_add_instr(block, bad),
          "build a block with a branch terminator");
   bad->opcode = LCO_OPCODE_COUNT;

   uint32_t successors[2] = {7u, 7u};
   expect(!lco_block_successors(&program, 0, successors) &&
             successors[0] == UINT32_MAX && successors[1] == UINT32_MAX,
          "an out-of-table opcode decodes to no successors");

   char error[160] = {0};
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "validation rejects an out-of-table opcode before building the CFG");

   /* The fast tier takes the CFG-less path, which used to reach the table
    * through the redefinition scan before the per-instruction check, and the
    * mixed-definition scan indexes the table for every instruction. */
   error[0] = '\0';
   expect(!lco_validate_program_fast(&program, false, error, sizeof(error)),
          "the fast validation tier rejects the opcode too");
   setenv("LCO_ALLOW_MIXED_DEFS", "1", 1);
   error[0] = '\0';
   const bool mixed_rejected =
      !lco_validate_program(&program, false, error, sizeof(error));
   unsetenv("LCO_ALLOW_MIXED_DEFS");
   expect(mixed_rejected,
          "the mixed-definition scan cannot index the table either");

   struct lco_binary out = {0};
   expect(lco_compile_program(&program, NULL, &out) == LCO_ERROR_INVALID_IR &&
             out.failure == LCO_FAILURE_INVALID_IR && out.error[0] != 0,
          "the compile path reports the invalid opcode with a diagnostic");
   lco_binary_finish(&out);
   lco_program_finish(&program);
}

/* Out-of-memory cleanup.  The allocation hook fails one allocation at a time
 * and the test checks that the pass reports a resource failure and releases
 * its working allocations.  Before this test the cfg/schedule/RA cleanup paths were
 * only reviewed, not exercised. */

static void
build_oom_hoist_program(struct lco_program *program)
{
   lco_program_init(program, MESA_SHADER_FRAGMENT);

   /* BB0: preheader, falls through to the loop header. */
   struct lco_block *preheader = lco_program_create_block(program);
   struct lco_builder builder = lco_builder_init(program, preheader);
   const struct lco_index seed = lco_temp(program, LCO_REG_SGPR);
   expect(lco_build_p_copy(&builder, seed, lco_constant(0)),
          "build the OOM hoist preheader");

   /* Exceed the batch capacity so the allocation sweep also covers growth
    * after loads have been removed from the header. */
   struct lco_block *header = lco_program_create_block(program);
   builder = lco_builder_init(program, header);
   for (unsigned i = 0; i < 9; ++i) {
      const struct lco_index dst = lco_temp(program, LCO_REG_SGPR);
      expect(lco_build_load_s_buff_w1(
                &builder, dst, lco_fixed(LCO_REG_SGPR, 4),
                lco_fixed(LCO_REG_SGPR, 5), lco_fixed(LCO_REG_SGPR, 6),
                lco_fixed(LCO_REG_SGPR, 7), lco_constant(0)),
             "build an invariant load in the OOM hoist header");
   }

   /* BB2: back edge to the header. */
   struct lco_block *back = lco_program_create_block(program);
   builder = lco_builder_init(program, back);
   expect(lco_build_b(&builder, lco_constant(1)),
          "build the OOM hoist back edge");
}

static void
test_hoist_at_loop_entry(void)
{
   for (unsigned bypass = 0; bypass < 2; ++bypass) {
      struct lco_program program;
      build_oom_hoist_program(&program);
      struct lco_builder b = lco_builder_init(&program, program.blocks[0]);
      struct lco_instr *acquire = lco_build_check(&b);
      expect(acquire, "acquire before entering the loop");
      acquire->is_memory_fence = true;
      if (bypass) {
         struct lco_block *exit = lco_program_create_block(&program);
         expect(exit && lco_build_cb(&b, lco_fixed(LCO_REG_SGPR, 3), lco_constant(exit->index)),
                "allow the preheader to bypass the load");
         struct lco_builder end = lco_builder_init(&program, exit);
         expect(lco_build_exit(&end), "terminate the bypass");
      }
      expect(lco_hoist_loop_loads(&program), "schedule invariant loads");
      expect(program.blocks[0]->instructions[1] == acquire, "keep the acquire before the loads");
      expect(program.blocks[1]->instruction_count == (bypass ? 9 : 0),
             "hoist only on an edge that enters the loop unconditionally");
      lco_program_finish(&program);
   }
}

static void
test_hoist_sampler_address_pair(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *preheader = lco_program_create_block(&program);
   struct lco_block *header = lco_program_create_block(&program);
   struct lco_builder b = lco_builder_init(&program, header);
   const struct lco_index lo = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index hi = lco_temp(&program, LCO_REG_SGPR);
   struct lco_instr *copy = lco_build_p_parallelcopy_s2(
      &b, lo, hi, lco_fixed(LCO_REG_SGPR, 6), lco_fixed(LCO_REG_SGPR, 7));
   struct lco_index words[4];
   for (unsigned i = 0; i < ARRAY_SIZE(words); ++i)
      words[i] = lco_temp(&program, LCO_REG_SGPR);
   struct lco_instr *load = lco_build_load_s_flat_w4(
      &b, words[0], words[1], words[2], words[3], lo, hi, lco_constant(0x30));
   expect(copy && load, "construct a sampler descriptor read in the loop header");
   load->is_invariant_load = true;
   expect(lco_build_b(&b, lco_constant(header->index)), "close the loop");
   expect(lco_hoist_loop_loads(&program), "hoist descriptor address and load");
   expect(preheader->instruction_count == 2 &&
             preheader->instructions[0] == copy && preheader->instructions[1] == load &&
             header->instruction_count == 1,
          "move the invariant address pair ahead of its load in the preheader");
   lco_program_finish(&program);
}

static void
test_post_ra_two_address_alias(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_v_mac_f32(&builder, lco_fixed(LCO_REG_VGPR, 10),
                              lco_fixed(LCO_REG_VGPR, 0),
                              lco_fixed(LCO_REG_VGPR, 1),
                              lco_fixed(LCO_REG_VGPR, 11)) &&
             lco_build_exit(&builder),
          "build a tied source outside its destination");
   char error[160] = {0};
   expect(!lco_validate_program(&program, true, error, sizeof(error)),
          "the post-RA validator rejects a tied source in another register");
   lco_program_finish(&program);

   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   builder = lco_builder_init(&program, block);
   expect(lco_build_v_mac_f32(&builder, lco_fixed(LCO_REG_VGPR, 10),
                              lco_fixed(LCO_REG_VGPR, 0),
                              lco_fixed(LCO_REG_VGPR, 1),
                              lco_fixed(LCO_REG_VGPR, 10)) &&
             lco_build_exit(&builder),
          "build an aliased tied source");
   expect(lco_validate_program(&program, true, error, sizeof(error)),
          "the post-RA validator accepts an aliased tied source");
   lco_program_finish(&program);
}

/* P3-4: a marked capture that no longer leads the entry block is rejected
 * after allocation - the shape a scheduling or spilling pass could produce,
 * which the pre-RA check cannot see because it runs before the passes.
 *
 * What has to lead is a *write* to the register the capture reads: that is what
 * can make it record something other than the launch mask.  Reading a
 * lane-mask register first is harmless (the four registers are ordinary scalar
 * state, design notes section 17), and so is writing another one, so the rule
 * is about the write and not about "any lane-mask traffic". */
static void
test_post_ra_capture_must_lead(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_s_and_b32(&builder, lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                              lco_fixed(LCO_REG_SGPR, 9),
                              lco_fixed(LCO_REG_SGPR, 9)),
          "build a mask write before the capture");
   struct lco_instr *capture =
      lco_build_s_mov_b32(&builder, lco_fixed(LCO_REG_SGPR, 8),
                          lco_fixed(LCO_REG_LANE_MASK, 0x7c));
   expect(capture, "build the marked capture");
   capture->is_entry_capture = true;
   expect(lco_build_exit(&builder), "build the exit");
   char error[160] = {0};
   expect(!lco_validate_program(&program, true, error, sizeof(error)),
          "the after-RA validator rejects a capture that does not lead");
   struct lco_instr *save = block->instructions[0];
   block->instructions[0] = block->instructions[1];
   block->instructions[1] = save;
   expect(lco_validate_program(&program, true, error, sizeof(error)),
          "the after-RA validator accepts a capture that leads");

   lco_program_finish(&program);

   /* A read of the mask before the capture is not a write: it cannot change
    * what the capture records, so it is accepted. */
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   block = lco_program_create_block(&program);
   builder = lco_builder_init(&program, block);
   expect(lco_build_s_mov_b32(&builder, lco_fixed(LCO_REG_SGPR, 9),
                              lco_fixed(LCO_REG_LANE_MASK, 0x7c)) != NULL,
          "build a mask read before the capture");
   capture = lco_build_s_mov_b32(&builder, lco_fixed(LCO_REG_SGPR, 8),
                                 lco_fixed(LCO_REG_LANE_MASK, 0x7c));
   expect(capture, "build the marked capture");
   capture->is_entry_capture = true;
   expect(lco_build_exit(&builder), "build the exit");
   expect(lco_validate_program(&program, true, error, sizeof(error)),
          "reading a mask register before the capture does not disturb it");
   lco_program_finish(&program);
}

static void
test_wait_model_consumer(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index vd = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index vi = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index desc = lco_temp(&program, LCO_REG_SGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_load_v_buff_b32(&builder, vd, vi, desc, lco_constant(0)) &&
             lco_build_v_mov_b32(&builder, vi, vd),
          "build an unchecked vector consumer");
   char error[160] = {0};
   expect(!lco_wait_model_validate_block(&program, 0, error, sizeof(error)),
          "the consumer check rejects a read before the wait");
   lco_program_finish(&program);

   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   const struct lco_index vd2 = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index vi2 = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index desc2 = lco_temp(&program, LCO_REG_SGPR);
   builder = lco_builder_init(&program, block);
   expect(lco_build_load_v_buff_b32(&builder, vd2, vi2, desc2,
                                    lco_constant(0)) &&
             lco_build_check(&builder) &&
             lco_build_v_mov_b32(&builder, vi2, vd2),
          "build a checked vector consumer");
   expect(lco_wait_model_validate_block(&program, 0, error, sizeof(error)),
          "the consumer check accepts a read after the wait");
   lco_program_finish(&program);
}
static void
test_wait_with_empty_mask(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder b = lco_builder_init(&program, block);
   const struct lco_index mask = lco_fixed(LCO_REG_LANE_MASK, LCO_EXEC_MASK_REGISTER);
   const struct lco_index value = lco_fixed(LCO_REG_SGPR, 16);
   expect(lco_build_load_s_buff_w1(&b, value, lco_fixed(LCO_REG_SGPR, 4),
                                   lco_fixed(LCO_REG_SGPR, 5),
                                   lco_fixed(LCO_REG_SGPR, 6),
                                   lco_fixed(LCO_REG_SGPR, 7), lco_constant(0)) &&
          lco_build_s_mov_imm_b32(&b, mask, lco_constant(0)),
          "issue a scalar load and then empty p0");
   struct lco_instr *check = lco_build_check(&b);
   expect(check && lco_build_s_mov_b32(&b, lco_fixed(LCO_REG_SGPR, 17), value) &&
          lco_build_exit(&b), "wait and use the scalar result with no active lanes");
   char error[192] = {0};
   if (check) {
      check->check_domain = 1;
      expect(lco_validate_program(&program, true, error, sizeof(error)) &&
             lco_verify_hazard_waits(&program, error, sizeof(error)), error);
      check->gate = mask;
      expect(!lco_validate_program(&program, true, error, sizeof(error)) &&
             strstr(error, "invalid gate operand"), "CHECK must execute independently of p0");
      lco_block_remove_instr_at(block, 2);
      free(check);
      expect(!lco_verify_hazard_waits(&program, error, sizeof(error)),
             "emptying p0 does not retire earlier scalar loads");
   }
   lco_program_finish(&program);
}

static void
test_wait_model_cfg_union(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *b0 = lco_program_create_block(&program);
   struct lco_block *b1 = lco_program_create_block(&program);
   struct lco_block *b2 = lco_program_create_block(&program);
   struct lco_block *b3 = lco_program_create_block(&program);
   const struct lco_index cond = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index sdef = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index s0 = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index s1 = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index s2 = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index s3 = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index vdef = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index v0 = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(&program, b0);
   expect(lco_build_load_s_buff_w1(&builder, sdef, s0, s1, s2, s3,
                                   lco_constant(0)) &&
             lco_build_cb(&builder, cond, lco_constant(2)),
          "build the scalar producer and branch");
   builder = lco_builder_init(&program, b1);
   expect(lco_build_load_v_buff_b32(&builder, vdef, v0, s0, lco_constant(0)) &&
             lco_build_b(&builder, lco_constant(3)),
          "build the vector producer arm");
   builder = lco_builder_init(&program, b2);
   expect(lco_build_check(&builder) && lco_build_b(&builder, lco_constant(3)),
          "build the scalar-drain arm");
   b2->instructions[0]->check_domain = 0x1;
   builder = lco_builder_init(&program, b3);
   expect(lco_build_exit(&builder), "build the merge exit");
   struct lco_block_wait_state *pending = NULL;
   expect(lco_wait_model_compute_cfg(&program, LCO_PENDING_ALL, &pending),
          "compute the cross-block dirty classes");
   expect(pending[0].in == 0 && pending[1].in == 0x1 && pending[2].in == 0x1 &&
             pending[3].in == 0x3,
          "the merge unions the vector arm with the scalar arm state");
   lco_free(pending);
   lco_program_finish(&program);
}
/* A long linear chain exercises the per-block dataflow at scale and pins
 * the cross-block rule on a value produced 200 blocks earlier: with every
 * block checking, the next block may read the previous result; dropping the
 * check in one block must be reported at the consumer that follows it. */
static void
test_wait_model_long_chain(void)
{
   enum { chain_blocks = 200, missing_check = 100 };
   struct lco_program program;
   struct lco_block *blocks[chain_blocks];
   struct lco_index sdefs[chain_blocks];
   for (unsigned pass = 0; pass < 2; ++pass) {
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      for (unsigned k = 0; k < chain_blocks; ++k) {
         blocks[k] = lco_program_create_block(&program);
         sdefs[k] = lco_temp(&program, LCO_REG_SGPR);
      }
      const struct lco_index s0 = lco_temp(&program, LCO_REG_SGPR);
      const struct lco_index s1 = lco_temp(&program, LCO_REG_SGPR);
      const struct lco_index s2 = lco_temp(&program, LCO_REG_SGPR);
      const struct lco_index s3 = lco_temp(&program, LCO_REG_SGPR);
      for (unsigned k = 0; k < chain_blocks; ++k) {
         struct lco_builder builder = lco_builder_init(&program, blocks[k]);
         const struct lco_index addr = k ? sdefs[k - 1] : s0;
         const bool checked = pass == 0 || k != missing_check;
         expect(lco_build_load_s_buff_w1(&builder, sdefs[k], addr, s1, s2, s3,
                                         lco_constant(k)) &&
                   (!checked || lco_build_check(&builder)) &&
                   (k + 1 < chain_blocks
                       ? lco_build_b(&builder, lco_constant(k + 1))
                       : lco_build_exit(&builder)),
                "build the long wait-model chain");
      }
      char error[160] = {0};
      const bool valid =
         lco_wait_model_validate_program(&program, NULL, error, sizeof(error));
      if (pass == 0) {
         expect(valid, "the long chain validates when every block checks");
      } else {
         expect(!valid,
                "the missing check is reported at the following consumer");
      }
      lco_program_finish(&program);
   }
}

static void
test_wait_model_cross_block_consumer(void)
{
   /* Producer in one arm, check in the other, consumer in the merge: the
    * merge's entry state unions the dirty class with the drained path, so the
    * consumer is only safe if the merge itself drains it. */
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *b0 = lco_program_create_block(&program);
   struct lco_block *b1 = lco_program_create_block(&program);
   struct lco_block *b2 = lco_program_create_block(&program);
   struct lco_block *b3 = lco_program_create_block(&program);
   const struct lco_index cond = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index vd = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index vi = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index desc = lco_temp(&program, LCO_REG_SGPR);
   struct lco_builder builder = lco_builder_init(&program, b0);
   expect(lco_build_cb(&builder, cond, lco_constant(2)),
          "branch to the draining arm and fall through to the producer");
   builder = lco_builder_init(&program, b1);
   expect(lco_build_load_v_buff_b32(&builder, vd, vi, desc, lco_constant(0)) &&
             lco_build_b(&builder, lco_constant(3)),
          "build the producer arm");
   builder = lco_builder_init(&program, b2);
   expect(lco_build_check(&builder) && lco_build_b(&builder, lco_constant(3)),
          "build the draining arm");
   builder = lco_builder_init(&program, b3);
   expect(lco_build_v_mov_b32(&builder, vi, vd) && lco_build_exit(&builder),
          "read the producer value at the merge");
   char error[160] = {0};
   expect(!lco_wait_model_validate_program(&program, NULL, error, sizeof(error)),
          "the cross-block consumer check sees the predecessor's dirty class");
   lco_program_finish(&program);

   /* Control: a check in the merge drains the class first. */
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   b0 = lco_program_create_block(&program);
   b1 = lco_program_create_block(&program);
   b2 = lco_program_create_block(&program);
   b3 = lco_program_create_block(&program);
   const struct lco_index cond2 = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index vd2 = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index vi2 = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index desc2 = lco_temp(&program, LCO_REG_SGPR);
   builder = lco_builder_init(&program, b0);
   expect(lco_build_cb(&builder, cond2, lco_constant(2)),
          "branch to the draining arm again");
   builder = lco_builder_init(&program, b1);
   expect(lco_build_load_v_buff_b32(&builder, vd2, vi2, desc2, lco_constant(0)) &&
             lco_build_b(&builder, lco_constant(3)),
          "build the producer arm again");
   builder = lco_builder_init(&program, b2);
   expect(lco_build_check(&builder) && lco_build_b(&builder, lco_constant(3)),
          "build the draining arm again");
   builder = lco_builder_init(&program, b3);
   expect(lco_build_check(&builder) &&
             lco_build_v_mov_b32(&builder, vi2, vd2) && lco_build_exit(&builder),
          "drain the class at the merge");
   expect(lco_wait_model_validate_program(&program, NULL, error, sizeof(error)),
          "a check in the merge clears the predecessor's class");
   lco_program_finish(&program);
}

static void
test_wait_model_drains_one_class(void)
{
   struct lco_wait_model model;
   lco_wait_model_init(&model);
   lco_wait_model_producer_format(&model, LCO_FORMAT_LOAD_S_BUFF);
   lco_wait_model_producer_format(&model, LCO_FORMAT_LOAD_V_BUFF);
   expect(lco_wait_model_pending(&model) == 0x3,
          "scalar and vector producers mark both classes dirty");
   lco_wait_model_check(&model, 0x1);
   expect(lco_wait_model_pending(&model) == 0x2 &&
             lco_wait_model_consumer_ready(&model, 0x1) &&
             !lco_wait_model_consumer_ready(&model, 0x2),
          "a scalar-domain check drains only scalar and leaves vector dirty");
   lco_wait_model_check(&model, 0x2);
   expect(lco_wait_model_pending(&model) == 0 &&
             lco_wait_model_consumer_ready(&model, 0x2),
          "the later vector-domain check drains the remaining class");
}
static void
build_oom_sink_program(struct lco_program *program)
{
   lco_program_init(program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(program);
   struct lco_builder builder = lco_builder_init(program, block);
   const struct lco_index loaded = lco_temp(program, LCO_REG_SGPR);
   const struct lco_index copied = lco_temp(program, LCO_REG_VGPR);
   expect(lco_build_load_s_buff_w1(&builder, loaded,
                                    lco_fixed(LCO_REG_SGPR, 4),
                                    lco_fixed(LCO_REG_SGPR, 5),
                                    lco_fixed(LCO_REG_SGPR, 6),
                                    lco_fixed(LCO_REG_SGPR, 7),
                                    lco_constant(0)) &&
             lco_build_check(&builder) &&
             lco_build_v_mov_b32(&builder, copied, lco_constant(1)) &&
             lco_build_v_mov_b32(&builder, copied, loaded) &&
             lco_build_exit(&builder),
          "build the OOM sink fixture");
}

static void
test_oom_cleanup_sink(void)
{
   lco_alloc_accounting(true);
   lco_alloc_accounting_reset();
   for (unsigned nth = 1; ; ++nth) {
      struct lco_program program;
      build_oom_sink_program(&program);
      const size_t before = lco_alloc_failure_count();
      lco_alloc_fail_after(nth);
      const bool scheduled = lco_sink_loads(&program);
      lco_alloc_fail_after(0);
      const bool injected = lco_alloc_failure_count() != before;
      if (!scheduled)
         expect(injected && program.failure == LCO_FAILURE_OUT_OF_MEMORY,
                "a failed scalar-load sink reports the allocation failure");
      char error[160] = {0};
      expect(lco_wait_model_validate_program(&program, NULL, error, sizeof(error)), error);
      lco_program_finish(&program);
      expect(lco_alloc_live_blocks() == 0, "release the sink program and working arrays");
      if (!injected)
         break;
   }
   lco_alloc_accounting(false);
}

static void
test_oom_sink_shared_wait(void)
{
   lco_alloc_accounting(true);
   lco_alloc_accounting_reset();
   for (unsigned nth = 1; ; ++nth) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder builder = lco_builder_init(&program, block);
      const struct lco_index early = lco_temp(&program, LCO_REG_SGPR);
      const struct lco_index late = lco_temp(&program, LCO_REG_SGPR);
      const struct lco_index out = lco_temp(&program, LCO_REG_VGPR);
      expect(lco_build_load_s_buff_w1(
                &builder, early, lco_fixed(LCO_REG_SGPR, 4),
                lco_fixed(LCO_REG_SGPR, 5), lco_fixed(LCO_REG_SGPR, 6),
                lco_fixed(LCO_REG_SGPR, 7), lco_constant(0)) &&
                lco_build_load_s_buff_w1(
                   &builder, late, lco_fixed(LCO_REG_SGPR, 4),
                   lco_fixed(LCO_REG_SGPR, 5), lco_fixed(LCO_REG_SGPR, 6),
                   lco_fixed(LCO_REG_SGPR, 7), lco_constant(4)) &&
                lco_build_check(&builder) &&
                lco_build_v_mov_b32(&builder, out, early) &&
                lco_build_v_mov_b32(&builder, out, late),
             "build the shared-wait allocation fixture");
      const size_t count = block->instruction_count;
      const uint64_t original = lco_pass_instruction_multiset(&program);
      const size_t before = lco_alloc_failure_count();
      lco_alloc_fail_after(nth);
      const bool ok = lco_sink_loads(&program);
      lco_alloc_fail_after(0);
      const bool injected = lco_alloc_failure_count() != before;
      expect(ok || (injected && program.failure == LCO_FAILURE_OUT_OF_MEMORY),
             "report an allocation failure in the sink");
      expect(block->instruction_count == count && lco_pass_instruction_multiset(&program) == original &&
             block->instructions[2]->opcode == LCO_OPCODE_CHECK,
             "sinking preserves the explicit wait between both loads and their consumers");
      char error[256] = {0};
      expect(lco_wait_model_validate_program(&program, NULL, error, sizeof(error)),
             "allocation failure leaves both consumers correctly drained");
      lco_program_finish(&program);
      expect(lco_alloc_live_blocks() == 0,
             "the shared-wait sink releases all allocations");
      if (!injected)
         break;
   }
   lco_alloc_accounting(false);
}
static void
test_oom_cleanup(void)
{
   lco_alloc_accounting(true);
   lco_alloc_accounting_reset();

   /* Freeing a pointer this unit did not allocate (a mixed allocator TU can do
    * that) must not decrement the live count. */
   void *external = malloc(8);
   lco_free(external);
   expect(lco_alloc_live_blocks() == 0,
          "an untracked free does not underflow the live block count");

   /* lco_cfg_build: every partial build must finish to an empty cfg. */
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_p_copy(&builder, value, lco_constant(1)) &&
             lco_build_exit(&builder),
          "build the OOM cfg fixture");
   bool saw_failure = false, saw_success = false;
   const size_t cfg_base = lco_alloc_live_blocks();
   for (unsigned nth = 1; nth < 32; ++nth) {
      struct lco_cfg cfg;
      lco_alloc_fail_after(nth);
      const bool built = lco_cfg_build(&program, &cfg);
      lco_alloc_fail_after(0);
      lco_cfg_finish(&cfg);
      expect(lco_alloc_live_blocks() == cfg_base,
             "a failed cfg build releases every array it allocated");
      if (built) {
         saw_success = true;
         break;
      }
      saw_failure = true;
   }
   expect(saw_failure && saw_success,
          "the cfg allocation hook fails at least one build and then lets a "
          "clean build through");
   lco_program_finish(&program);

   /* lco_hoist_loop_loads: a failed reservation must put the instructions
    * already taken out of the header back before returning. */
   saw_failure = false;
   saw_success = false;
   for (unsigned nth = 1; nth < 128; ++nth) {
      build_oom_hoist_program(&program);
      const size_t base = lco_alloc_live_blocks();
      lco_alloc_fail_after(nth);
      const bool hoisted = lco_hoist_loop_loads(&program);
      lco_alloc_fail_after(0);
      expect(lco_alloc_live_blocks() == base,
             "a failed loop-load hoist releases its working arrays");
      if (hoisted) {
         saw_success = true;
         lco_program_finish(&program);
         break;
      }
      saw_failure = true;
      expect(program.failure == LCO_FAILURE_OUT_OF_MEMORY,
             "a failed loop-load hoist reports out of memory");
      lco_program_finish(&program);
   }
   expect(saw_failure && saw_success,
          "the hoist allocation hook fails at least one run and then lets a "
          "clean run through");

   /* Register allocation: the state tables and wait_hold used to leak (or
    * crash) on an allocation failure. */
   saw_failure = false;
   saw_success = false;
   for (unsigned nth = 1; nth < 256; ++nth) {
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      block = lco_program_create_block(&program);
      builder = lco_builder_init(&program, block);
      const struct lco_index temp = lco_temp(&program, LCO_REG_VGPR);
      expect(lco_build_p_copy(&builder, temp, lco_constant(7)) &&
                lco_build_exit(&builder),
             "build the OOM RA fixture");
      const size_t base = lco_alloc_live_blocks();
      char error[160] = {0};
      unsigned num_sgprs = 0, num_vgprs = 0;
      lco_alloc_fail_after(nth);
      const bool assigned = lco_assign_registers(
         &program, &num_sgprs, &num_vgprs, error, sizeof(error));
      lco_alloc_fail_after(0);
      expect(lco_alloc_live_blocks() == base + (program.values != NULL),
             "RA releases working tables and retains only the program-owned value table");
      if (assigned) {
         saw_success = true;
         lco_program_finish(&program);
         break;
      }
      saw_failure = true;
      expect(error[0] != '\0',
             "a failed register allocation reports a diagnostic");
      lco_program_finish(&program);
   }
   expect(saw_failure && saw_success,
          "the RA allocation hook fails at least one run and then lets a "
          "clean run through");

   lco_alloc_accounting(false);
}

/* ---- P2-1 linear interval allocator ------------------------------------ */

static void
test_interval_alloc_sequential_reuse(void)
{
   const struct lco_ra_interval intervals[3] = {
      {.id = 0, .start = 0, .end = 1, .reg_class = LCO_REG_VGPR, .size = 1,
       .alignment = 1},
      {.id = 1, .start = 2, .end = 3, .reg_class = LCO_REG_VGPR, .size = 1,
       .alignment = 1},
      {.id = 2, .start = 4, .end = 5, .reg_class = LCO_REG_VGPR, .size = 1,
       .alignment = 1},
   };
   struct lco_ra_pool pools[LCO_REG_CLASS_COUNT] = {0};
   pools[LCO_REG_VGPR] = (struct lco_ra_pool){.base = 0, .limit = 1};
   struct lco_ra_interval_assignment out[3];
   struct lco_ra_interval_failure failure;
   expect(lco_ra_allocate_intervals(intervals, 3, pools, out, &failure),
          "three disjoint intervals fit one slot");
   expect(out[0].assigned && out[0].reg == 0 && out[1].reg == 0 &&
             out[2].reg == 0,
          "a slot is reused after the previous interval expires");
}

static void
test_interval_alloc_fragmentation_failure(void)
{
   const bool reserved[4] = {false, true, false, true};
   const struct lco_ra_interval interval = {
      .id = 0, .start = 0, .end = 1, .reg_class = LCO_REG_VGPR, .size = 2,
      .alignment = 2,
   };
   struct lco_ra_pool pools[LCO_REG_CLASS_COUNT] = {0};
   pools[LCO_REG_VGPR] =
      (struct lco_ra_pool){.base = 0, .limit = 4, .reserved = reserved};
   struct lco_ra_interval_assignment out[1];
   struct lco_ra_interval_failure failure;
   expect(!lco_ra_allocate_intervals(&interval, 1, pools, out, &failure),
          "a two-slot aligned tuple cannot fit a fragmented pool");
   expect(failure.valid && failure.required == 2 && failure.available == 2 &&
             failure.largest_run == 1,
          "the failure reports required, free and largest aligned run");
   expect(!out[0].assigned, "a failed allocation leaves no assignment");

   const struct lco_ra_segment arms[] = {{0, 0}, {6, 6}};
   const struct lco_ra_interval ranges[] = {
      {.start = 0, .end = 6, .reg_class = LCO_REG_VGPR, .size = 1, .alignment = 1,
       .segments = arms, .segment_count = ARRAY_SIZE(arms)},
      {.start = 1, .end = 4, .reg_class = LCO_REG_VGPR, .size = 1, .alignment = 1},
      {.start = 1, .end = 4, .reg_class = LCO_REG_SGPR, .size = 1, .alignment = 1},
      {.start = 2, .end = 3, .reg_class = LCO_REG_VGPR, .size = 2, .alignment = 2},
   };
   pools[LCO_REG_VGPR] = (struct lco_ra_pool){.limit = 2};
   pools[LCO_REG_SGPR] = (struct lco_ra_pool){.limit = 1};
   struct lco_ra_interval_assignment homes[ARRAY_SIZE(ranges)];
   expect(!lco_ra_allocate_intervals(ranges, ARRAY_SIZE(ranges), pools, homes, &failure) &&
          failure.valid && failure.interval == 3 && failure.live_words == 1 &&
          !homes[0].conflicts && homes[1].conflicts && !homes[2].conflicts && !homes[3].conflicts,
          "only assigned words in the same file with intersecting live segments block the tuple");
}

static void
test_interval_alloc_rejects_invalid(void)
{
   const struct lco_ra_interval bad[3] = {
      {.id = 0, .start = 5, .end = 4, .reg_class = LCO_REG_VGPR, .size = 1,
       .alignment = 1},
      {.id = 1, .start = 0, .end = 1, .reg_class = LCO_REG_VGPR, .size = 0,
       .alignment = 1},
      {.id = 2, .start = 0, .end = 1, .reg_class = LCO_REG_VGPR, .size = 1,
       .alignment = 3},
   };
   struct lco_ra_pool pools[LCO_REG_CLASS_COUNT] = {0};
   pools[LCO_REG_VGPR] = (struct lco_ra_pool){.base = 0, .limit = 8};
   struct lco_ra_interval_assignment out[3];
   struct lco_ra_interval_failure failure;
   for (unsigned i = 0; i < 3; ++i) {
      expect(!lco_ra_allocate_intervals(&bad[i], 1, pools, out, &failure) &&
                 !failure.valid,
             "an invalid interval is rejected without touching the pool");
   }
}

static void
test_interval_alloc_keeps_tuple_in_one_hole(void)
{
   /* Holes [1, 5) and [6, 10) have the same width. A tuple at register 4
    * would span both holes and clobber reserved register 5. */
   const bool reserved[17] = {[0] = true, [5] = true, [10] = true,
                              [11] = true};
   struct lco_ra_pool pools[LCO_REG_CLASS_COUNT] = {0};
   pools[LCO_REG_VGPR] = (struct lco_ra_pool){
      .limit = ARRAY_SIZE(reserved), .reserved = reserved,
   };
   const struct lco_ra_interval quartet = {
      .start = 0, .end = 1, .reg_class = LCO_REG_VGPR, .size = 4, .alignment = 4,
   };
   struct lco_ra_interval_assignment out;
   expect(lco_ra_allocate_intervals(&quartet, 1, pools, &out, NULL),
          "the quartet fits in the final free run");
   expect(out.reg == 12, "the quartet stays within one free run");
}

/* What a failed request says about itself.  "The file is full" and "the file has
 * room but not in one aligned run" need opposite reactions - spilling fixes the
 * first and cannot touch the second - so the structured reason has to tell them
 * apart, not just the message. */
static void
test_interval_alloc_reports_fragmentation(void)
{
   struct lco_ra_pool pools[LCO_REG_CLASS_COUNT] = {0};
   struct lco_ra_interval_assignment out[1];
   struct lco_ra_interval_failure failure;

   /* Fragmented: four free slots, no two adjacent. */
   const bool split[8] = {true, false, true, false, true, false, true, false};
   pools[LCO_REG_VGPR] =
      (struct lco_ra_pool){.base = 0, .limit = 8, .reserved = split};
   const struct lco_ra_interval pair = {
      .id = 0, .start = 0, .end = 1, .reg_class = LCO_REG_VGPR, .size = 2,
      .alignment = 2,
   };
   expect(!lco_ra_allocate_intervals(&pair, 1, pools, out, &failure),
          "an aligned pair cannot use alternating single slots");
   expect(lco_ra_failure_is_fragmented(&failure),
          "the failure is reported as fragmentation");
   /* Four free slots and not one of them can start an aligned pair: the run
    * that starts at an even register is zero wide. */
   expect(failure.available == 4 && failure.largest_run == 0 &&
             failure.required == 2,
          "the report carries the free count, the largest run and the request");

   /* Exhausted: fewer free slots than the request needs. */
   const bool full[8] = {true, true, true, true, true, true, true, false};
   pools[LCO_REG_VGPR] =
      (struct lco_ra_pool){.base = 0, .limit = 8, .reserved = full};
   expect(!lco_ra_allocate_intervals(&pair, 1, pools, out, &failure),
          "one free slot cannot hold an aligned pair");
   expect(!lco_ra_failure_is_fragmented(&failure),
          "the same request on a full file is a capacity failure, not layout");
   expect(failure.available == 1 && failure.largest_run == 0,
          "the capacity report names the one free slot it could not use");
}
static uint32_t
test_interval_rng(uint32_t *state)
{
   *state = *state * 1664525u + 1013904223u;
   return *state;
}

static void
test_interval_alloc_random(void)
{
   enum { COUNT = 300 };
   struct lco_ra_interval intervals[COUNT];
   struct lco_ra_interval_assignment out[COUNT];
   struct lco_ra_pool pools[LCO_REG_CLASS_COUNT] = {0};
   pools[LCO_REG_VGPR] = (struct lco_ra_pool){.base = 0, .limit = 64};

   for (uint32_t seed = 1; seed <= 8; ++seed) {
      uint32_t state = seed;
      for (unsigned i = 0; i < COUNT; ++i) {
         const uint32_t start = test_interval_rng(&state) % 500;
         const uint32_t length = test_interval_rng(&state) % 20;
         const uint32_t size = 1 + test_interval_rng(&state) % 4;
         intervals[i] = (struct lco_ra_interval){
            .id = i,
            .start = start,
            .end = start + length,
            .reg_class = LCO_REG_VGPR,
            .size = size,
            /* 3 is not a power of two; keep every generated interval valid so
             * the test exercises allocation, not input rejection. */
            .alignment = size == 3 ? 1 : size,
         };
      }

      struct lco_ra_interval_failure failure;
      const bool ok =
         lco_ra_allocate_intervals(intervals, COUNT, pools, out, &failure);
      expect(ok || failure.valid,
             "a random interval set either allocates or fails structurally");
      if (!ok) {
         expect(failure.interval < COUNT && failure.required >= 1,
                "the random failure names an interval and its size");
         continue;
      }
      /* No two assignments may overlap when their positions do.  This is the
       * oracle the linear scan has to satisfy for every input. */
      for (unsigned i = 0; i < COUNT; ++i) {
         expect(out[i].assigned, "every interval is assigned on success");
         for (unsigned j = i + 1; j < COUNT; ++j) {
            const bool position_overlap =
               intervals[i].start <= intervals[j].end &&
               intervals[j].start <= intervals[i].end;
            const bool register_overlap =
               out[i].reg < out[j].reg + intervals[j].size &&
               out[j].reg < out[i].reg + intervals[i].size;
            if (position_overlap)
               expect(!register_overlap,
                      "overlapping intervals never share a register");
         }
      }
      /* Determinism: the same input must produce the same assignment. */
      struct lco_ra_interval_assignment again[COUNT];
      expect(lco_ra_allocate_intervals(intervals, COUNT, pools, again,
                                       &failure),
             "the same random input allocates twice");
      for (unsigned i = 0; i < COUNT; ++i)
         expect(again[i].reg == out[i].reg,
                "the allocator is deterministic on equal input");
   }
}

static void
test_interval_alloc_oom_cleanup(void)
{
   const struct lco_ra_interval intervals[2] = {
      {.id = 0, .start = 0, .end = 3, .reg_class = LCO_REG_VGPR, .size = 1,
       .alignment = 1},
      {.id = 1, .start = 1, .end = 4, .reg_class = LCO_REG_VGPR, .size = 1,
       .alignment = 1},
   };
   struct lco_ra_pool pools[LCO_REG_CLASS_COUNT] = {0};
   pools[LCO_REG_VGPR] = (struct lco_ra_pool){.base = 0, .limit = 8};
   lco_alloc_accounting(true);
   bool saw_failure = false, saw_success = false;
   for (unsigned nth = 1; nth < 16; ++nth) {
      struct lco_ra_interval_assignment out[2];
      struct lco_ra_interval_failure failure;
      lco_alloc_accounting_reset();
      lco_alloc_fail_after(nth);
      const bool ok =
         lco_ra_allocate_intervals(intervals, 2, pools, out, &failure);
      lco_alloc_fail_after(0);
      expect(lco_alloc_live_blocks() == 0,
             "the interval allocator releases every block on both paths");
      if (ok) {
         saw_success = true;
         break;
      }
      expect(failure.out_of_memory, "the injected failure is reported as OOM");
      saw_failure = true;
   }
   expect(saw_failure && saw_success,
          "the OOM hook fails at least once and then lets a clean run through");
   lco_alloc_accounting(false);
}

/* Lane masks use their own window; the interval bridge must not drop them. */
static void
test_interval_lane_mask(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index mask = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   expect(block != NULL &&
             lco_build_v_mov_b32(&builder, mask, lco_constant(0)) &&
             lco_build_v_mov_b32(&builder, sink, mask) &&
             lco_build_exit(&builder),
          "build the lane-mask fixture");

   struct lco_live_ranges ranges;
   expect(lco_live_ranges_build(&program, &ranges),
          "build lane-mask ranges");
   uint8_t *classes = calloc(program.next_temp, sizeof(*classes));
   expect(classes != NULL, "allocate the lane-mask class map");
   for (uint32_t t = 0; t < program.next_temp; ++t)
      classes[t] = LCO_REG_VGPR;
   classes[mask.value] = LCO_REG_LANE_MASK;
   struct lco_ra_interval *intervals = NULL;
   size_t count = 0;
   expect(lco_ra_intervals_from_ranges(&program, classes, &ranges, NULL,
                                       &intervals, &count),
          "convert lane-mask ranges");
   bool saw_mask = false, saw_gate = false;
   for (size_t i = 0; i < count; ++i)
      if (intervals[i].predicate_resident) {
         saw_gate |= intervals[i].fixed && intervals[i].fixed_reg == LCO_PREDICATE_BASE &&
                     intervals[i].start == 0 && intervals[i].end == 2;
      } else if (intervals[i].reg_class == LCO_REG_LANE_MASK) {
         saw_mask = true;
      }
   expect(saw_gate, "both vector reads reserve the implicit p0 gate");
   expect(saw_mask, "the bridge keeps the lane-mask interval");

   /* A lane-mask interval is allocated from the *scalar* pool: the value is an
    * ordinary scalar register, and only the install into p0-p3 is special (P4).
    * A program that sets no scalar pool therefore cannot hold one. */
   struct lco_ra_pool pools[LCO_REG_CLASS_COUNT] = {0};
   pools[LCO_REG_LANE_MASK] = (struct lco_ra_pool){LCO_PREDICATE_BASE, LCO_PREDICATE_END, NULL};
   pools[LCO_REG_SGPR] = (struct lco_ra_pool){.base = 0, .limit = 4};
   struct lco_ra_interval_assignment *out =
      calloc(count ? count : 1, sizeof(*out));
   struct lco_ra_interval_failure failure;
   expect(out && lco_ra_allocate_intervals(intervals, count, pools, out,
                                           &failure),
          "the lane mask is allocated from the scalar file");
   for (size_t i = 0; i < count; ++i)
      if (intervals[i].reg_class == LCO_REG_LANE_MASK && !intervals[i].predicate_resident)
         expect(out[i].assigned && out[i].reg < 4,
                "the mask value took a slot of the scalar pool");

   /* Reuse the physical gate immediately after its last read. Offer only
    * p0 so an instruction-wide reservation cannot pass by choosing p1. */
   struct lco_ra_interval reuse[2] = {
      { .start = 3, .end = 3, .size = 1, .alignment = 1,
        .reg_class = LCO_REG_LANE_MASK, .predicate_resident = true },
   };
   for (size_t i = 0; i < count; ++i)
      if (intervals[i].predicate_resident)
         reuse[1] = intervals[i];
   pools[LCO_REG_LANE_MASK].limit = LCO_PREDICATE_BASE + 1;
   struct lco_ra_interval_assignment shared[2];
   expect(lco_ra_allocate_intervals(reuse, 2, pools, shared, &failure) &&
          shared[0].reg == shared[1].reg, "reuse p0 in the write phase");
   reuse[0].start = 2;
   expect(!lco_ra_allocate_intervals(reuse, 2, pools, shared, &failure) && failure.valid,
          "protect p0 through the consumer's read phase");

   /* A bitmap in an SGPR competes with precoloured scalar ABI words. */
   struct lco_ra_interval overlap[] = {
      {.reg_class = LCO_REG_SGPR, .size = 1, .alignment = 1, .start = 1, .end = 4,
       .fixed = true, .fixed_reg = 0},
      {.reg_class = LCO_REG_LANE_MASK, .size = 1, .alignment = 1, .start = 0, .end = 2,
       .has_prefer = true, .prefer_reg = 0},
   };
   struct lco_ra_interval_assignment placed[2];
   expect(lco_ra_allocate_intervals(overlap, 2, pools, placed, &failure) &&
          placed[1].reg != 0, "mask home avoids overlapping fixed scalar");
   overlap[1].start = overlap[1].end = 5;
   expect(lco_ra_allocate_intervals(overlap, 2, pools, placed, &failure) &&
          placed[1].reg == 0, "mask home can reuse an expired fixed scalar");
   /* Over the same lifetime a parked bitmap competes with s0, a
    * PJ2-resident bitmap with p0, and a condition with another condition. */
   struct lco_ra_interval simultaneous[] = {
      overlap[0], overlap[1], overlap[1], overlap[1], overlap[1], overlap[1],
   };
   for (unsigned i = 0; i < ARRAY_SIZE(simultaneous); ++i) {
      simultaneous[i].start = 0;
      simultaneous[i].end = 1;
   }
   simultaneous[2].predicate_resident = true;
   simultaneous[2].fixed = true;
   simultaneous[2].fixed_reg = LCO_PREDICATE_BASE;
   simultaneous[3].predicate_resident = true;
   simultaneous[4].reg_class = simultaneous[5].reg_class = LCO_REG_SCC;
   struct lco_ra_interval_assignment homes[ARRAY_SIZE(simultaneous)];
   lco_ra_init_interval_pools(&program, NULL, NULL, pools);
   expect(lco_ra_allocate_intervals(simultaneous, 5, pools, homes, &failure) &&
          homes[1].reg == 1 && homes[3].reg == LCO_PREDICATE_BASE + 1 &&
          homes[4].reg == LCO_SCC_REGISTER, "place bitmap homes and a condition simultaneously");
   expect(!lco_ra_allocate_intervals(simultaneous, 6, pools, homes, &failure) &&
          failure.valid && failure.available == 0, "a second live condition exhausts SCC");
   free(out);
   free(intervals);
   free(classes);
   lco_live_ranges_finish(&ranges);
   lco_program_finish(&program);
}
static void
test_mask_backing_capacity(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
   unsigned free_words = LCO_ABI_ORDINARY_SGPR_COUNT - 2 - LCO_ABI_CS_GROUP_ID_COUNT;
   expect(lco_lane_mask_capacity(&program) == free_words, "exclude compute ABI words");
   const struct lco_index result = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_build_load_s_buff_w1(&b, result, lco_fixed(LCO_REG_SGPR, 4),
                                   lco_fixed(LCO_REG_SGPR, 5), lco_fixed(LCO_REG_SGPR, 6),
                                   lco_fixed(LCO_REG_SGPR, 7), lco_constant(0)) &&
          lco_lane_mask_capacity(&program) == free_words - 2,
          "count descriptor words overlapping the kernarg pair only once");
   program.spill_prologue.mask_window_shrink = 3;
   expect(lco_lane_mask_capacity(&program) == free_words - 5, "tighten the available backing budget");
   for (unsigned r = 0; r < LCO_ABI_ORDINARY_SGPR_COUNT; ++r)
      expect(lco_build_s_mov_imm_b32(&b, lco_fixed(LCO_REG_SGPR, r), lco_constant(0)),
             "pin the scalar file");
   expect(!lco_lane_mask_capacity(&program), "a fully pinned file has no backing space");
   lco_program_finish(&program);
}

/* A fixed ABI operand occupies its physical register only at its own
 * instruction; a normal interval may reuse that register outside the span. */
static void
test_bitmap_gate_read_phase(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder entry = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_builder tail = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_instr *gate = lco_build_v_cmp_lt_i32(&tail, lco_predicate(3), lco_fixed(LCO_REG_VGPR, 3), lco_constant(1));
   expect(gate && lco_build_s_and_b32(&entry, mask, lco_predicate(0), lco_fixed(LCO_REG_SGPR, 8)) &&
          lco_build_b(&entry, lco_constant(tail.block->index)) && lco_build_exit(&tail),
          "define a bitmap read only by the next block's gate");
   gate->gate = mask;
   struct lco_cfg cfg = {0};
   uint8_t occupancy[4];
   expect(lco_cfg_build(&program, &cfg) && lco_predicate_occupancy(&program, &cfg, occupancy),
          "collect fixed predicate read and write phases");
   expect((occupancy[2] & 0x88) == 0x80, "p3 is free for the gate read before compare writeback");
   lco_cfg_finish(&cfg);
   struct lco_live_ranges ranges = {0};
   expect(lco_live_ranges_build(&program, &ranges), "build gate-only reaching definitions");
   const uint8_t classes[] = {LCO_REG_LANE_MASK};
   for (unsigned pinned = 0; pinned < 2; ++pinned) {
      struct lco_ra_interval *intervals = NULL;
      size_t count = 0;
      const uint32_t pins[] = {pinned ? tail.block->index : UINT32_MAX};
      expect(lco_ra_intervals_from_ranges_convex(&program, classes, &ranges, pins, NULL,
                                                 &intervals, &count),
             "construct predicate and scalar placement constraints");
      bool found = false;
      for (size_t i = 0; i < count; ++i) {
         const struct lco_ra_interval *r = &intervals[i];
         if (!r->fixed && r->id == mask.value)
            found = r->start == 1 && r->end == (pinned ? 7 : 4);
      }
      expect(found, "release after the gate read or retain through the pinned block");
      lco_free(intervals);
   }
   lco_live_ranges_finish(&ranges);
   char error[160] = {0};
   unsigned sgprs = 0, vgprs = 0;
   struct lco_program prepared;
   expect(lco_program_clone(&program, &prepared), "copy the cross-block gate program");
   /* The selector also supplies scalar bitmap definitions. All references
    * retain their logical word when the gate requests the predicate file. */
   prepared.blocks[0]->instructions[0]->defs[0].reg_class = LCO_REG_SGPR;
   prepared.blocks[1]->instructions[0]->gate.reg_class = LCO_REG_SGPR;
   expect(lco_prepare_instruction_gates(&prepared, NULL, error, sizeof(error)), error);
   expect(prepared.blocks[1]->instructions[0]->gate.kind == LCO_INDEX_TEMP &&
          prepared.blocks[0]->instructions[0]->defs[0].reg_class == LCO_REG_LANE_MASK &&
          prepared.gate_stats.fills == 0, "preserve a directly allocatable PJ2 operand for final RA");
   lco_program_finish(&prepared);
   expect(lco_assign_registers(&program, &sgprs, &vgprs, error, sizeof(error)), error);
   struct lco_index placed = entry.block->instructions[0]->defs[0];
   expect(lco_fixed_predicate_bit(placed) && gate->gate.kind == LCO_INDEX_FIXED &&
          gate->gate.value == placed.value && gate->gate.value_id == placed.value_id &&
          placed.value_id, "write the assigned predicate and logical identity into the gate");
   lco_program_finish(&program);
}

static void
test_interleaved_descriptor_intervals(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
   uint8_t classes[5];
   struct lco_index word[5];
   for (unsigned i = 0; i < ARRAY_SIZE(word); ++i) {
      classes[i] = LCO_REG_SGPR;
      word[i] = lco_temp(&program, LCO_REG_SGPR);
   }
   const struct lco_index addr = lco_fixed(LCO_REG_SGPR, 6);
   expect(lco_build_load_s_flat_w4(&b, word[0], word[2], word[3], word[4],
                                   addr, lco_fixed(LCO_REG_SGPR, 7), lco_constant(0)) &&
          lco_build_s_mov_imm_b32(&b, word[1], lco_constant(1)) &&
          lco_build_load_v_buff_b32(&b, lco_fixed(LCO_REG_VGPR, 3), lco_fixed(LCO_REG_VGPR, 2),
                                    word[0], lco_constant(0)) &&
          lco_build_s_mov_b32(&b, addr, word[1]) && lco_build_exit(&b),
          "build a four-word descriptor with a scalar between its temporary IDs");
   struct lco_ra_group_member groups[5];
   uint32_t parent[5], offset[5];
   struct lco_ra_interval *intervals = NULL;
   size_t count = 0;
   struct lco_live_ranges ranges = {0};
   expect(lco_ra_build_groups(&program, classes, parent, offset, groups, NULL, 0) &&
          lco_live_ranges_build(&program, &ranges) &&
          lco_ra_intervals_from_ranges_convex(&program, classes, &ranges, NULL, groups,
                                              &intervals, &count),
          "build the descriptor and scalar pressure intervals");
   bool quartet = false, scalar = false;
   for (size_t i = 0; i < count; ++i) {
      const struct lco_ra_interval *r = &intervals[i];
      if (r->fixed)
         continue;
      quartet |= r->id == word[0].value && r->size == 4 && r->alignment == 4;
      scalar |= r->id == word[1].value && r->size == 1;
   }
   expect(quartet && scalar, "preserve both the descriptor quartet and the intervening scalar");
   lco_free(intervals);
   lco_live_ranges_finish(&ranges);
   lco_program_finish(&program);
}

static void
test_interval_alloc_fixed(void)
{
   struct lco_ra_interval intervals[2] = {
      {.id = 0, .start = 0, .end = 10, .reg_class = LCO_REG_VGPR,
       .size = 1, .alignment = 1},
      {.id = 1, .start = 5, .end = 5, .reg_class = LCO_REG_VGPR,
       .size = 1, .alignment = 1, .fixed = true, .fixed_reg = 0},
   };
   struct lco_ra_interval_assignment out[2];
   struct lco_ra_interval_failure failure;
   struct lco_ra_pool pools[LCO_REG_CLASS_COUNT] = {0};
   pools[LCO_REG_VGPR] = (struct lco_ra_pool){.base = 0, .limit = 2};
   expect(lco_ra_allocate_intervals(intervals, 2, pools, out, &failure),
          "the overlapping normal interval avoids the fixed register");
   expect(out[0].reg == 1 && out[1].reg == 0,
          "the normal interval uses the non-fixed register");

   intervals[0].end = 2;
   pools[LCO_REG_VGPR].limit = 1;
   expect(lco_ra_allocate_intervals(intervals, 2, pools, out, &failure),
          "a disjoint normal interval may use the fixed register");
   expect(out[0].reg == 0 && out[1].reg == 0,
          "the fixed register is reusable outside its span");

   intervals[0].end = 10;
   expect(!lco_ra_allocate_intervals(intervals, 2, pools, out, &failure),
          "a single-register pool cannot hold the overlap");
   expect(failure.valid && !failure.out_of_memory,
          "the failure is a placement failure, not OOM");

   /* P2-1④: a pin at a high VGPR index (the real pool is 252 wide) is kept for
    * its whole span, the overlapping interval stays below it, and the peak of
    * the assignment is the pin's high water. */
   intervals[0] = (struct lco_ra_interval){
      .id = 0, .start = 0, .end = 10, .reg_class = LCO_REG_VGPR, .size = 1,
      .alignment = 1};
   intervals[1] = (struct lco_ra_interval){
      .id = 1, .start = 0, .end = 10, .reg_class = LCO_REG_VGPR, .size = 1,
      .alignment = 1, .fixed = true, .fixed_reg = 200};
   pools[LCO_REG_VGPR] = (struct lco_ra_pool){.base = 0, .limit = 252};
   expect(lco_ra_allocate_intervals(intervals, 2, pools, out, &failure),
          "a high fixed pin and an overlapping interval fit");
   expect(out[1].reg == 200 && out[0].reg != 200 && out[0].reg < 252,
          "the high pin is kept and the normal interval avoids it");

   /* An ABI word splits the scalar file into a quartet and a singleton.
    * Keeping a parked mask in the singleton leaves the aligned tuple legal. */
   struct lco_ra_interval mixed[] = {
      {.start = 0, .end = 5, .reg_class = LCO_REG_LANE_MASK, .size = 1, .alignment = 1},
      {.start = 1, .end = 5, .reg_class = LCO_REG_SGPR, .size = 4, .alignment = 4},
      {.start = 2, .end = 3, .reg_class = LCO_REG_SGPR, .size = 1, .alignment = 1,
       .fixed = true, .fixed_reg = 4},
   };
   struct lco_ra_interval_assignment placed[3];
   pools[LCO_REG_SGPR] = (struct lco_ra_pool){.limit = 6};
   expect(lco_ra_allocate_intervals(mixed, ARRAY_SIZE(mixed), pools, placed, &failure) &&
          placed[0].reg == 5 && placed[1].reg == 0 && placed[2].reg == 4,
          "a parked mask preserves a quartet around a future ABI use");

   placed[0].reg = 2;
   expect(!lco_ra_verify_interval_homes(mixed, ARRAY_SIZE(mixed), 0, pools, placed, &failure) &&
          failure.invalid_home && !failure.valid,
          "replay rejects a parked mask sharing a live tuple word");
   placed[0].reg = 5;
   placed[2].reg = 6;
   expect(!lco_ra_verify_interval_homes(mixed, ARRAY_SIZE(mixed), 0, pools, placed, &failure) &&
          failure.invalid_home && failure.interval == 2,
          "replay rejects an ABI word moved outside its pool");

   for (unsigned parked = 0; parked < 2; ++parked) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_builder builder = lco_builder_init(&program, lco_program_create_block(&program));
      uint8_t classes[] = {parked ? LCO_REG_LANE_MASK : LCO_REG_SGPR,
                           parked ? LCO_REG_SGPR : LCO_REG_LANE_MASK};
      struct lco_index outer = lco_temp(&program, classes[0]);
      struct lco_index inner = lco_temp(&program, classes[1]);
      struct lco_index output = lco_fixed(LCO_REG_SGPR, 1);
      struct lco_builder middle = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_builder last = lco_builder_init(&program, lco_program_create_block(&program));
      expect(lco_build_s_mov_imm_b32(&builder, outer, lco_constant(3)) &&
             lco_build_s_mov_b32(&builder, output, outer) &&
             lco_build_b(&builder, lco_constant(middle.block->index)) &&
             lco_build_s_mov_imm_b32(&middle, inner, lco_constant(7)) &&
             lco_build_s_mov_b32(&middle, output, inner) &&
             lco_build_b(&middle, lco_constant(last.block->index)) &&
             lco_build_s_mov_imm_b32(&last, outer, lco_constant(5)) &&
             lco_build_s_mov_b32(&last, output, outer) && lco_build_exit(&last),
             "build two scalar-file homes with disjoint segments");
      struct lco_live_ranges ranges = {0};
      struct lco_ra_interval *from_ir = NULL;
      size_t count = 0;
      expect(lco_live_ranges_build(&program, &ranges) &&
             lco_ra_intervals_from_ranges_convex(&program, classes, &ranges, NULL, NULL, &from_ir, &count),
             "build production intervals for the scalar and bitmap");
      struct lco_ra_interval_assignment *homes = calloc(count, sizeof(*homes));
      pools[LCO_REG_SGPR].limit = 2;
      expect(homes && lco_ra_allocate_intervals(from_ir, count, pools, homes, &failure),
             "reserve the fixed output at each read");
      unsigned reused = 0;
      for (size_t i = 0; i < count; ++i)
         if (!from_ir[i].fixed && homes[i].reg == 0)
            ++reused;
      expect(reused == 2, "the inner value occupies s0 between definitions of the outer value");
      free(homes);
      free(from_ir);
      /* Loop pinning extends the first definition across the middle block. */
      const uint32_t pin_end[] = {last.block->index, UINT32_MAX};
      expect(lco_ra_intervals_from_ranges_convex(&program, classes, &ranges, pin_end, NULL, &from_ir, &count),
             "rebuild the ranges with a loop-carried scalar");
      homes = calloc(count, sizeof(*homes));
      expect(homes && !lco_ra_allocate_intervals(from_ir, count, pools, homes, &failure) && failure.valid,
             "the inner value cannot occupy a loop-carried home");
      free(homes);
      free(from_ir);
      lco_live_ranges_finish(&ranges);
      lco_program_finish(&program);
   }
}
/* A load's destination stays busy until its wait, even when the value is
 * dead: two memory operations that write one register cannot both be in
 * flight, so reusing the quad costs a drain.  The convex allocator used to hand
 * s20..s23 to three consecutive load_s_flat_w4 in shared.comp (the last two
 * dead) and force two drains there and on basic.comp - exactly its code-size
 * deficit against the walk (168 vs 152, 216 vs 200 bytes, checks 6 vs 4).  The
 * two quads below are that shape and must not overlap. */
static void
test_wait_at_dead_load_destination_reuse(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index addr0 = lco_fixed(LCO_REG_SGPR, 6);
   const struct lco_index addr1 = lco_fixed(LCO_REG_SGPR, 7);
   struct lco_index dead[4], used[4];
   for (unsigned i = 0; i < 4; ++i) {
      dead[i] = lco_temp(&program, LCO_REG_SGPR);
      used[i] = lco_temp(&program, LCO_REG_SGPR);
   }
   const bool built =
      /* The first quad is never read, so only the wait between the two loads
       * can make its registers free again. */
      lco_build_load_s_flat_w4(&builder, dead[0], dead[1], dead[2], dead[3],
                               addr0, addr1, lco_constant(0x50)) &&
      lco_build_load_s_flat_w4(&builder, used[0], used[1], used[2], used[3],
                               addr0, addr1, lco_constant(0x60)) &&
      lco_build_check(&builder) &&
      lco_build_s_and_b32(&builder, lco_temp(&program, LCO_REG_SGPR), used[0],
                          used[1]) &&
      lco_build_exit(&builder);
   expect(built, "build the dead-load destination fixture");
   char error[160] = {0};
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_ra_place_intervals(&program, &num_sgprs, &num_vgprs, error,
                                      sizeof(error)),
          "the convex allocator accepts a dead load before a live one");
   uint32_t bases[2] = {UINT32_MAX, UINT32_MAX};
   unsigned loads = 0;
   for (size_t i = 0; i < block->instruction_count && loads < 2; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      if (instr->opcode != LCO_OPCODE_LOAD_S_FLAT_W4)
         continue;
      expect(instr->defs[0].kind == LCO_INDEX_FIXED,
             "the load destination is allocated");
      bases[loads++] = instr->defs[0].value;
   }
   expect(loads == 2, "both loads survive allocation");
   const bool disjoint = bases[0] + 4 <= bases[1] || bases[1] + 4 <= bases[0];
   expect(lco_place_physical_waits(&program, error, sizeof(error)), error);
   expect(disjoint || (block->instructions[1]->opcode == LCO_OPCODE_CHECK &&
                       block->instructions[1]->check_domain == 1),
          "reusing an outstanding scalar destination drains the first load before the second");
   lco_program_finish(&program);
}
/* A tied addend can have one textual read and still be live on the next loop
 * iteration. A later straight-line read must preserve it for the same reason. */
static void
test_convex_allocator_preserves_tied_source(void)
{
   for (unsigned loop = 0; loop < 2; ++loop) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_GEOMETRY);
      struct lco_block *entry = lco_program_create_block(&program);
      struct lco_block *body = loop ? lco_program_create_block(&program) : entry;
      struct lco_block *latch = loop ? lco_program_create_block(&program) : NULL;
      struct lco_block *exit = loop ? lco_program_create_block(&program) : entry;
      const struct lco_index addend = lco_temp(&program, LCO_REG_VGPR);
      const struct lco_index result = lco_temp(&program, LCO_REG_VGPR);
      struct lco_builder b = lco_builder_init(&program, entry);
      struct lco_instr *producer =
         lco_build_v_mov_b32(&b, addend, lco_constant(0x3f800000));
      expect(producer != NULL, "build the shared addend");
      if (loop)
         expect(lco_build_b(&b, lco_constant(body->index)), "enter the loop");
      b = lco_builder_init(&program, body);
      struct lco_instr *mac = lco_build_v_mac_f32(
         &b, result, lco_fixed(LCO_REG_VGPR, 0),
         lco_fixed(LCO_REG_VGPR, 1), addend);
      expect(mac && lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 2), result),
             "build the destructive multiply-accumulate and its consumer");
      if (loop) {
         expect(lco_build_czb(&b, lco_fixed(LCO_REG_SGPR, 0),
                               lco_constant(exit->index)), "build the loop exit");
         b = lco_builder_init(&program, latch);
         expect(lco_build_b(&b, lco_constant(body->index)), "build the back edge");
      } else {
         expect(lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 3), addend),
                "read the original addend after the tied write");
      }
      b = lco_builder_init(&program, exit);
      expect(lco_build_exit(&b), "finish the tied-source fixture");

      char error[160] = {0};
      unsigned sgprs, vgprs;
      expect(lco_ra_place_intervals(&program, &sgprs, &vgprs,
                                         error, sizeof(error)),
             "allocate the live tied-source fixture");
      expect(mac->defs[0].value != producer->defs[0].value,
             "a destructive tied write preserves the still-live addend");
      expect(mac->defs[0].value == mac->srcs[2].value,
             "the multiply-accumulate still satisfies its hardware tie");
      lco_program_finish(&program);
   }
}

/* Phi edge copies reuse the parallel-copy opcodes, but their destinations are
 * independent SSA values. With only scattered registers available, placement
 * must assign those values separately and SSA destruction
 * must lower the resulting non-contiguous copy. */
static void
test_phi_parallel_copy_does_not_require_contiguous_registers(void)
{
   static const unsigned holes[] = {4, 31, 63, 95, 127, 159, 191, 223, 255};
   const char *const modes[] = {"allocate with recovery", "place intervals directly"};
   for (unsigned mode = 0; mode < ARRAY_SIZE(modes); ++mode) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder builder = lco_builder_init(&program, block);
      struct lco_index values[ARRAY_SIZE(holes)];
      bool built = block != NULL;

      for (unsigned reg = 0; built && reg < LCO_ABI_VISIBLE_VGPR_COUNT;
           ++reg) {
         bool available = false;
         for (unsigned i = 0; i < ARRAY_SIZE(holes); ++i)
            available |= holes[i] == reg;
         if (!available)
            built = lco_build_v_mov_b32(
               &builder, lco_fixed(LCO_REG_VGPR, reg),
               lco_fixed(LCO_REG_VGPR, reg)) != NULL;
      }

      struct lco_block *join = lco_program_create_block(&program);
      built = built && join && lco_build_b(&builder, lco_constant(1));
      builder = lco_builder_init(&program, join);
      for (unsigned i = 0; built && i < ARRAY_SIZE(holes); ++i) {
         values[i] = lco_temp(&program, LCO_REG_VGPR);
         struct lco_index src = lco_constant(i + 1);
         built = lco_builder_insert_at(&builder, i, LCO_OPCODE_P_PHI,
                                       1, &values[i], 1, &src) != NULL;
      }
      for (unsigned i = 0; built && i < ARRAY_SIZE(holes); ++i)
         built = lco_build_v_add_f32(
            &builder, lco_fixed(LCO_REG_VGPR, 0), values[i],
            lco_constant(0x3f000000)) != NULL;
      built = built && lco_build_exit(&builder);
      expect(built, "build the fragmented phi-copy fixture");

      char error[160] = {0};
      unsigned num_sgprs = 0, num_vgprs = 0;
      bool allocated;
      if (mode == 0) {
         allocated = lco_assign_registers(&program, &num_sgprs, &num_vgprs,
                                          error, sizeof(error));
      } else {
         allocated = lco_ra_place_intervals(
            &program, &num_sgprs, &num_vgprs, error, sizeof(error));
      }
      expect(allocated, modes[mode]);

      expect(lco_validate_program(&program, true, error, sizeof(error)),
             "the non-contiguous phi copy validates after allocation");
      expect(lco_eliminate_ssa(&program, error, sizeof(error)),
             "SSA destruction lowers a non-contiguous phi copy");
      expect(lco_validate_program(&program, true, error, sizeof(error)),
             "the lowered non-contiguous phi copy validates");
      lco_program_finish(&program);
   }
}

/* The interpreter's masked-select path.  A lane-mask compare feeds v_select,
 * and the same program is run before and after allocation so the staged
 * condition, the mask word and the select's operand order are all checked by
 * result rather than by shape.  The arm is per lane (lane 2 alone takes the
 * second operand), so a mis-read predicate changes a word the comparison
 * sees. */
static void
build_masked_select_fixture(struct lco_program *program)
{
   lco_program_init(program, MESA_SHADER_COMPUTE);
   /* v0 is the lane id, so the workgroup has to be one wave wide for the
    * lanes to differ; otherwise every lane compares the same value. */
   program->local_size[0] = SIM_LANES;
   struct lco_block *block = lco_program_create_block(program);
   struct lco_builder builder = lco_builder_init(program, block);
   const struct lco_index mask = lco_temp(program, LCO_REG_LANE_MASK);
   const struct lco_index selected = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index address = lco_temp(program, LCO_REG_VGPR);
   bool built =
      lco_build_v_cmp_lg_i32(&builder, mask, lco_fixed(LCO_REG_VGPR, 0),
                             lco_constant(2)) &&
      lco_build_v_select_b32(&builder, selected, lco_constant(10),
                             lco_constant(20), mask) &&
      lco_build_v_mov_imm_b32(&builder, address, lco_constant(2)) &&
      lco_build_v_sll_b32(&builder, address, lco_fixed(LCO_REG_VGPR, 0),
                          address) &&
      lco_build_store_sm_b32(&builder, selected, address) &&
      lco_build_exit(&builder);
   expect(built, "build the masked-select fixture");
}


/* Build the same small program for each injection point: register
 * allocation rewrites operands, so a retry needs a fresh program. */
static bool
build_convex_oom_fixture(struct lco_program *program)
{
   lco_program_init(program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(program);
   const struct lco_index a = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index b = lco_temp(program, LCO_REG_SGPR);
   const struct lco_index c = lco_temp(program, LCO_REG_SGPR);
   const struct lco_index d = lco_temp(program, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(program, block);
   return lco_build_v_mov_b32(&builder, a, lco_constant(1)) &&
          lco_build_s_mov_b32(&builder, b, lco_constant(2)) &&
          lco_build_s_mov_b32(&builder, c, b) &&
          lco_build_v_mov_b32(&builder, d, a) &&
          lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 0), d) &&
          lco_build_s_mov_b32(&builder, lco_fixed(LCO_REG_SGPR, 0), c) &&
          lco_build_exit(&builder);
}

/* Every allocation the convex allocator makes must be released when it fails.
 * The interval arrays are allocated by the interval bridge and released here,
 * so a missing allocator override in either translation unit shows up as a
 * phantom live block for every compile (the phi OOM sweep found exactly one
 * 544-byte block per compilation). */
static void
test_convex_allocator_oom_cleanup(void)
{
   struct lco_program program;
   char error[160] = {0};
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(build_convex_oom_fixture(&program),
          "build the convex OOM fixture");
   expect(lco_ra_place_intervals(&program, &num_sgprs, &num_vgprs, error,
                                      sizeof(error)),
          "the fixture allocates without an injected failure");
   lco_program_finish(&program);
   const size_t baseline = lco_alloc_live_blocks();

   bool saw_failure = false, saw_success = false;
   for (unsigned nth = 1; nth < 256; ++nth) {
      if (!build_convex_oom_fixture(&program)) {
         lco_program_finish(&program);
         break;
      }
      const size_t program_live = lco_alloc_live_blocks();
      lco_alloc_fail_after(nth);
      const bool ok = lco_ra_place_intervals(
         &program, &num_sgprs, &num_vgprs, error, sizeof(error));
      lco_alloc_fail_after(0);
      if (ok) {
         saw_success = true;
         lco_program_finish(&program);
         break;
      }
      saw_failure = true;
      expect(error[0] != 0,
             "a failed convex allocation always reports a reason");
      if (lco_alloc_live_blocks() != program_live) {
         fprintf(stderr, "convex oom residual nth=%u live=%zu base=%zu\n",
                 nth, lco_alloc_live_blocks(), program_live);
         lco_alloc_dump_since(0, stderr);
      }
      expect(lco_alloc_live_blocks() == program_live,
             "a failed convex allocation releases everything it allocated");
      lco_program_finish(&program);
      expect(lco_alloc_live_blocks() == baseline,
             "finishing the program after a failed allocation is clean");
   }
   expect(saw_failure && saw_success,
          "the convex allocator fails at least one injected allocation and "
          "then succeeds");
}
/* Randomized counter-example net for the convex allocator: build acyclic
 * programs from a small opcode set, allocate them, and check the invariant the
 * allocator exists to uphold - two values whose live ranges overlap never share
 * a physical register.  The ranges come from lco_live_ranges (per definition,
 * before the rewrite renames the operands). */
struct convex_random_range {
   uint32_t start;
   uint32_t end;
   bool valid;
};

static uint32_t
convex_random_next(uint32_t *state)
{
   *state = *state * 1664525u + 1013904223u;
   return *state >> 9;
}

static uint32_t
convex_position(uint32_t block, uint32_t instr)
{
   return (block << 16) | instr;
}

static void
test_convex_allocator_random_programs(void)
{
   const size_t baseline = lco_alloc_live_blocks();
   uint32_t seed = 0x5eed1234u;
   unsigned allocated = 0;
   for (unsigned program_index = 0; program_index < 24; ++program_index) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      const unsigned blocks = 1 + convex_random_next(&seed) % 4;
      struct lco_block *built[4] = {0};
      for (unsigned b = 0; b < blocks; ++b)
         built[b] = lco_program_create_block(&program);
      struct lco_index pool[24] = {{0}};
      unsigned pool_count = 0;
      bool built_ok = true;
      for (unsigned b = 0; b < blocks && built_ok; ++b) {
         struct lco_builder builder = lco_builder_init(&program, built[b]);
         const unsigned body = 1 + convex_random_next(&seed) % 4;
         for (unsigned i = 0; i < body && built_ok; ++i) {
            const bool vector = (convex_random_next(&seed) & 1) != 0;
            const enum lco_reg_class cls = vector ? LCO_REG_VGPR : LCO_REG_SGPR;
            struct lco_index def = lco_temp(&program, cls);
            struct lco_index src;
            if (pool_count && (convex_random_next(&seed) % 3) != 0) {
               const unsigned pick = convex_random_next(&seed) % pool_count;
               src = pool[pick];
               if (src.reg_class != cls)
                  src = lco_constant((int)convex_random_next(&seed));
            } else {
               src = lco_constant((int)convex_random_next(&seed));
            }
            built_ok = vector ? lco_build_v_mov_b32(&builder, def, src) != NULL
                              : lco_build_s_mov_b32(&builder, def, src) != NULL;
            if (built_ok && pool_count < ARRAY_SIZE(pool))
               pool[pool_count++] = def;
            /* Every fourth instruction, a 2-wide parallel copy: its
             * destinations are a tuple group and must land on a
             * consecutive, even run. */
            if (built_ok && (convex_random_next(&seed) & 3) == 0) {
               struct lco_index vsrc[2];
               unsigned vfound = 0;
               for (unsigned s = 0; s < pool_count && vfound < 2; ++s)
                  if (pool[s].reg_class == LCO_REG_VGPR)
                     vsrc[vfound++] = pool[s];
               if (vfound == 2) {
                  const struct lco_index d0 = lco_temp(&program, LCO_REG_VGPR);
                  const struct lco_index d1 = lco_temp(&program, LCO_REG_VGPR);
                  built_ok = lco_build_p_parallelcopy2(&builder, d0, d1, vsrc[0],
                                                      vsrc[1]) != NULL;
                  if (built_ok && pool_count + 2 <= ARRAY_SIZE(pool)) {
                     pool[pool_count++] = d0;
                     pool[pool_count++] = d1;
                  }
               }
            }
         }
         if (!built_ok)
            break;
         if (b + 1 == blocks) {
            built_ok = lco_build_exit(&builder) != NULL;
         } else if ((convex_random_next(&seed) & 1) != 0) {
            const unsigned target = b + 1 + convex_random_next(&seed) %
                                                (blocks - b - 1);
            built_ok = lco_build_b(&builder, lco_constant((int)target)) != NULL;
         } else {
            const unsigned target = b + 1 + convex_random_next(&seed) %
                                                (blocks - b - 1);
            struct lco_index condition = lco_temp(&program, LCO_REG_SGPR);
            built_ok = lco_build_s_mov_b32(&builder, condition,
                                           lco_constant(0)) &&
                       lco_build_czb(&builder, condition,
                                     lco_constant((int)target)) != NULL;
         }
      }
      expect(built_ok, "build a random program for the convex allocator");

      /* Record where each temporary first appears: allocation overwrites the
       * operand with a fixed register, so the register of a temporary can only
       * be read back at a position recorded before the rewrite. */
      const uint32_t temp_count = program.next_temp ? program.next_temp : 1;
      uint32_t *site_block = calloc(temp_count, sizeof(*site_block));
      uint32_t *site_instr = calloc(temp_count, sizeof(*site_instr));
      uint8_t *site_operand = calloc(temp_count, 1);
      uint8_t *site_kind = calloc(temp_count, 1);
      uint8_t *site_class = calloc(temp_count, 1);
      expect(site_block && site_instr && site_operand && site_kind &&
                site_class,
             "allocate the operand-site map");
      for (size_t b = 0; b < program.block_count; ++b)
         for (size_t i = 0; i < program.blocks[b]->instruction_count; ++i) {
            const struct lco_instr *instr = program.blocks[b]->instructions[i];
            for (unsigned d = 0; d < instr->num_defs; ++d) {
               const struct lco_index index = instr->defs[d];
               if (index.kind != LCO_INDEX_TEMP || index.value >= temp_count ||
                   site_kind[index.value])
                  continue;
               site_block[index.value] = (uint32_t)b;
               site_instr[index.value] = (uint32_t)i;
               site_operand[index.value] = (uint8_t)d;
               site_kind[index.value] = 1;
               site_class[index.value] = (uint8_t)index.reg_class;
            }
            for (unsigned s = 0; s < instr->num_srcs; ++s) {
               const struct lco_index index = instr->srcs[s];
               if (index.kind != LCO_INDEX_TEMP || index.value >= temp_count ||
                   site_kind[index.value])
                  continue;
               site_block[index.value] = (uint32_t)b;
               site_instr[index.value] = (uint32_t)i;
               site_operand[index.value] = (uint8_t)s;
               site_kind[index.value] = 2;
               site_class[index.value] = (uint8_t)index.reg_class;
            }
         }

      struct lco_live_ranges ranges;
      expect(lco_live_ranges_build(&program, &ranges),
             "the random program has live ranges");
      struct convex_random_range *span =
         calloc(program.next_temp ? program.next_temp : 1, sizeof(*span));
      expect(span != NULL, "allocate the range summary");
      for (uint32_t t = 0; t < program.next_temp; ++t) {
         span[t].start = UINT32_MAX;
         for (uint32_t r = 0; r < ranges.count[t]; ++r) {
            const struct lco_live_range *range = &ranges.ranges[ranges.start[t] + r];
            if (range->wraps) {
               span[t].valid = false;
               span[t].start = 0;
               span[t].end = UINT32_MAX;
               break;
            }
            span[t].valid = true;
            const uint32_t start =
               convex_position(range->start_block, range->start_instr);
            const uint32_t end =
               convex_position(range->end_block, range->end_instr);
            if (start < span[t].start)
               span[t].start = start;
            if (end > span[t].end)
               span[t].end = end;
         }
      }

      char error[160] = {0};
      unsigned num_sgprs = 0, num_vgprs = 0;
      const bool ok = lco_ra_place_intervals(
         &program, &num_sgprs, &num_vgprs, error, sizeof(error));
      if (ok) {
         ++allocated;
         uint32_t *reg = calloc(temp_count, sizeof(*reg));
         expect(reg != NULL, "allocate the register map");
         for (uint32_t t = 0; t < temp_count; ++t)
            reg[t] = UINT32_MAX;
         for (uint32_t t = 0; t < temp_count; ++t) {
            if (!site_kind[t])
               continue;
            const struct lco_instr *instr =
               program.blocks[site_block[t]]->instructions[site_instr[t]];
            const struct lco_index index =
               site_kind[t] == 1 ? instr->defs[site_operand[t]]
                                 : instr->srcs[site_operand[t]];
            if (index.kind == LCO_INDEX_FIXED)
               reg[t] = index.value;
         }
         /* The allocator's contract: two values whose live ranges overlap
          * never share a physical register of the same class. */
         bool conflict = false;
         for (uint32_t a = 0; a < temp_count && !conflict; ++a) {
            if (reg[a] == UINT32_MAX || !span[a].valid)
               continue;
            for (uint32_t b = a + 1; b < temp_count && !conflict; ++b) {
               if (reg[b] != reg[a] || !span[b].valid ||
                   site_class[b] != site_class[a])
                  continue;
               if (span[a].end < span[b].start || span[b].end < span[a].start)
                  continue;
               /* Touching ranges are the copy case: the value that dies at
                * the position and the one defined there may share a register
                * when the instruction reads the dying value and writes the
                * new one.  Anything wider is a real overlap. */
               uint32_t pos = UINT32_MAX;
               uint32_t dying = a, born = b;
               if (span[a].end == span[b].start) {
                  pos = span[a].end;
               } else if (span[b].end == span[a].start) {
                  pos = span[b].end;
                  dying = b;
                  born = a;
               }
               bool legal_copy = false;
               if (pos != UINT32_MAX) {
                  const unsigned pos_block = pos >> 16;
                  const unsigned pos_instr = pos & 0xffffu;
                  if (pos_block < program.block_count &&
                      pos_instr < program.blocks[pos_block]->instruction_count) {
                     const struct lco_instr *instr =
                        program.blocks[pos_block]->instructions[pos_instr];
                     bool reads_dying = false, writes_born = false;
                     for (unsigned s = 0; s < instr->num_srcs; ++s)
                        if (instr->srcs[s].kind == LCO_INDEX_FIXED &&
                            instr->srcs[s].value == reg[dying] &&
                            (uint8_t)instr->srcs[s].reg_class == site_class[dying])
                           reads_dying = true;
                     for (unsigned d = 0; d < instr->num_defs; ++d)
                        if (instr->defs[d].kind == LCO_INDEX_FIXED &&
                            instr->defs[d].value == reg[born] &&
                            (uint8_t)instr->defs[d].reg_class == site_class[born])
                           writes_born = true;
                     legal_copy = reads_dying && writes_born;
                  }
               }
               if (legal_copy)
                  continue;
               conflict = true;
               if (getenv("LCO_DEBUG_CONVEX_GROUPS"))
                  fprintf(stderr,
                          "convex random conflict: program %u t%u [%u,%u] and "
                          "t%u [%u,%u] both use register %u\n",
                          program_index, a, span[a].start, span[a].end, b,
                          span[b].start, span[b].end, reg[a]);
            }
         }
         expect(!conflict,
                "overlapping live ranges never share a register");
         free(reg);
      }
      free(site_block);
      free(site_instr);
      free(site_operand);
      free(site_kind);
      free(site_class);
      free(span);
      lco_live_ranges_finish(&ranges);
      lco_program_finish(&program);
      expect(lco_alloc_live_blocks() == baseline,
             "a random convex compilation leaves the accounting clean");
   }
   expect(allocated > 0,
          "the convex allocator accepts at least one random program");
}
/* The dependency graph must order the instructions whose operands do not
 * express the dependency: the conditional branch consumes SCC implicitly and a
 * lane-mask clobber rewrites the mask without naming it. */
/* The range schedule reorders a straight-line run by latency-weighted height.
 * A taller independent chain that appears later must be started first, and the
 * result must still be a topological order of the run. */
/* A resource failure inside the validator is not invalid IR.  The full tier
 * allocates the CFG, the flow cache and the redefinition table before it looks
 * at a single instruction, so an injected failure there must come back through
 * the classified entry point as a resource failure with an out-of-memory
 * diagnostic. */
static void
test_validation_oom_is_classified(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_v_mov_b32(&builder, value, lco_constant(1)) &&
             lco_build_exit(&builder),
          "build the validator fixture");

   char error[192];
   bool resource = false;
   lco_alloc_fail_after(1);
   const bool ok = lco_validate_program_classified(&program, false, &resource,
                                                   error, sizeof(error));
   lco_alloc_fail_after(0);
   expect(!ok && resource,
          "the first allocation failure is reported as a resource failure");

   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "the fixture validates once allocations succeed");

   /* Every injected failure the validator can hit must be classified: none of
    * them is a verdict about the program. */
   bool unclassified = false;
   for (unsigned nth = 1; nth < 96; ++nth) {
      resource = false;
      lco_alloc_fail_after(nth);
      const bool valid = lco_validate_program_classified(
         &program, false, &resource, error, sizeof(error));
      lco_alloc_fail_after(0);
      if (!valid && !resource)
         unclassified = true;
   }
   expect(!unclassified,
          "no validator allocation failure is reported as invalid IR");

   /* The structural tier (LCO_VALIDATE_FAST pass boundaries) allocates its own
    * state map and aliasing tables, so it needs the same report. */
   bool fast_unclassified = false;
   for (unsigned nth = 1; nth < 48; ++nth) {
      resource = false;
      lco_alloc_fail_after(nth);
      const bool valid = lco_validate_program_fast_classified(
         &program, false, &resource, error, sizeof(error));
      lco_alloc_fail_after(0);
      if (!valid && !resource)
         fast_unclassified = true;
   }
   expect(!fast_unclassified,
          "no structural-tier allocation failure is reported as invalid IR");
   lco_program_finish(&program);
}
static void
test_dag_compute_costs(void)
{
   const struct lco_instr mul = {.opcode = LCO_OPCODE_V_MUL_F32};
   const struct lco_instr move = {.opcode = LCO_OPCODE_V_MOV_B32};
   /* Keep this assertion tied to an opcode that is deliberately outside the
    * measured top-100 table.  v_xor_imm_b32 used to be unmeasured, but it is
    * now one of the calibrated rows and therefore no longer exercises the
    * UNKNOWN-cost path. */
   const struct lco_instr imm = {.opcode = LCO_OPCODE_S_BCNT_0_B32};
   expect(lco_dag_instruction_latency(&mul) == 9 &&
             lco_opcode_infos[mul.opcode].issue_ticks == 3 &&
             lco_opcode_infos[mul.opcode].cost_kind == LCO_SCHEDULE_COST_CHAIN,
          "v_mul_f32 uses the measured dependency and throughput windows");
   expect(lco_dag_instruction_latency(&move) == 2 &&
             lco_opcode_infos[move.opcode].cost_kind == LCO_SCHEDULE_COST_WINDOW,
          "v_mov_b32 uses the compute window bound");
   expect(lco_opcode_infos[imm.opcode].cost_kind == LCO_SCHEDULE_COST_UNKNOWN &&
             lco_dag_instruction_latency(&imm) == 0,
          "an unmeasured opcode carries no invented scheduling weight");
}

static void
test_dag_schedule_range(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_index chain[6];
   struct lco_builder builder = lco_builder_init(&program, block);
   bool built = true;
   for (unsigned i = 0; i < 2 && built; ++i) {
      chain[i] = lco_temp(&program, LCO_REG_VGPR);
      built = lco_build_v_mov_b32(&builder, chain[i],
                                  i ? chain[i - 1] : lco_constant(1)) != NULL;
   }
   for (unsigned i = 2; i < 6 && built; ++i) {
      chain[i] = lco_temp(&program, LCO_REG_VGPR);
      built = lco_build_v_mov_b32(
                 &builder, chain[i],
                 i == 2 ? lco_constant(2) : chain[i - 1]) != NULL;
   }
   expect(built, "build the two chains");

   struct lco_dependency_dag dag;
   expect(lco_dependency_dag_build(&program, 0, &dag),
          "build the chain dependency graph");
   uint32_t latency[6], order[6];
   for (unsigned i = 0; i < 6; ++i)
      latency[i] = lco_dag_instruction_latency(block->instructions[i]);
   expect(lco_dependency_dag_schedule_range(&dag, latency, NULL, 0, 6, order),
          "schedule the whole run");
   bool respected = true;
   uint32_t position[6];
   for (unsigned i = 0; i < 6; ++i)
      position[order[i]] = i;
   for (unsigned i = 0; i < 6; ++i)
      for (unsigned j = i + 1; j < 6; ++j)
         if (lco_dependency_dag_has_edge(&dag, i, j) && position[i] > position[j])
            respected = false;
   expect(respected, "the scheduled order respects every dependency");
   expect(lco_dependency_dag_apply_order_range(&program, 0, 0, 6, order),
          "apply the range order");
   lco_dependency_dag_finish(&dag);
   lco_program_finish(&program);
}
static void
test_carry_register_effects(void)
{
   const struct lco_index mask = lco_fixed(LCO_REG_LANE_MASK, 19);
   const struct lco_index v0 = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index v1 = lco_fixed(LCO_REG_VGPR, 1);
   const struct lco_index s19 = lco_fixed(LCO_REG_SGPR, 19);
   for (unsigned sub = 0; sub <= 1; ++sub) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, block);
      expect(lco_build_load_s_buff_w1(&b, s19, lco_fixed(LCO_REG_SGPR, 4),
                lco_fixed(LCO_REG_SGPR, 5), lco_fixed(LCO_REG_SGPR, 6),
                lco_fixed(LCO_REG_SGPR, 7), lco_constant(0)), "load scalar carry input");
      struct lco_instr *carry = sub ? lco_build_v_subb_u32(&b, v1, v0, v0, mask)
                                    : lco_build_v_addc_u32(&b, v1, v0, v0, mask);
      expect(carry && lco_build_s_mov_b32(&b, lco_fixed(LCO_REG_SGPR, 31), s19) &&
             lco_build_s_mov_b32(&b, lco_fixed(LCO_REG_SGPR, 30), lco_fixed(LCO_REG_SGPR, 20)) &&
             lco_build_exit(&b), "read the carry output and an adjacent scalar register");
      struct lco_dependency_dag dag;
      expect(lco_dependency_dag_build(&program, 0, &dag), "build carry dependencies");
      expect(lco_dependency_dag_has_edge(&dag, 1, 2) &&
             !lco_dependency_dag_has_edge(&dag, 1, 3),
             "RD8 writes only its selected scalar word");
      lco_dependency_dag_finish(&dag);
      char error[160];
      expect(!lco_verify_hazard_waits(&program, error, sizeof(error)), "carry reads pending s19");
      expect(lco_place_physical_waits(&program, error, sizeof(error)), "insert a drain before updating s19");
      expect(lco_verify_hazard_waits(&program, error, sizeof(error)), error);
      expect(block->instructions[1]->opcode == LCO_OPCODE_CHECK &&
             block->instructions[1]->check_domain == 1 && block->instructions[2] == carry,
             "the scalar load completes before carry reads and overwrites its result");
      lco_program_finish(&program);
   }
}

/* The implicit result alone is observable. With no reader either result
 * can be discarded. Across an update, two reads of s19 see different words. */
static void
test_carry_optimizer(void)
{
   struct lco_index s19 = lco_fixed(LCO_REG_SGPR, 19);
   for (unsigned legacy = 0; legacy <= 1; ++legacy) {
      for (unsigned live = 0; live <= 1; ++live) {
         struct lco_program program;
         lco_program_init(&program, MESA_SHADER_COMPUTE);
         struct lco_block *block = lco_program_create_block(&program);
         struct lco_builder b = lco_builder_init(&program, block);
         struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
         expect(lco_build_v_cmp_eq_u32(&b, mask, lco_fixed(LCO_REG_VGPR, 0), lco_constant(0)),
                "define the input carry");
         struct lco_instr *add = lco_build_v_addc_u32(
            &b, lco_temp(&program, LCO_REG_VGPR), lco_constant(1), lco_constant(2), mask);
         expect(add && (!live || lco_build_s_mov_b32(&b, s19, mask)) && lco_build_exit(&b),
                "use only the output carry");
         expect(legacy ? lco_dce_program(&program) : lco_dce_liveness_program(&program),
                "run DCE on the carry chain");
         unsigned remaining = 0;
         for (unsigned i = 0; i < block->instruction_count; ++i)
            remaining += block->instructions[i]->opcode == LCO_OPCODE_V_ADDC_U32;
         expect(remaining == live, "retain exactly the observed scalar result");
         lco_program_finish(&program);
      }
   }

   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index before = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index after = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_and_b32(&b, before, s19, lco_constant(1)),
          "read the old word");
   expect(lco_build_v_addc_u32(&b, lco_temp(&program, LCO_REG_VGPR), lco_constant(0),
                               lco_constant(0), lco_fixed(LCO_REG_LANE_MASK, 19)),
          "replace the scalar word in RD8");
   expect(lco_build_v_and_b32(&b, after, s19, lco_constant(1)),
          "read the new word");
   struct lco_instr *use = lco_build_store_sm_b32(&b, after, before);
   expect(use && lco_build_exit(&b) && lco_vn_program(&program), "number both expressions");
   expect(use->srcs[0].value == after.value && use->srcs[1].value == before.value,
          "reads across RD8 writeback have distinct values");
   lco_program_finish(&program);
}

static void
test_absdiff_results(void)
{
   const struct {
      enum lco_opcode reg, imm;
   } rows[] = {
      {LCO_OPCODE_V_ABSDIFF_I32, LCO_OPCODE_V_ABSDIFF_IMM_I32},
      {LCO_OPCODE_V_ABSDIFF_U32, LCO_OPCODE_V_ABSDIFF_IMM_U32},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(rows); ++i) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      const struct lco_index live = lco_temp(&program, LCO_REG_SGPR);
      const struct lco_index s0 = lco_fixed(LCO_REG_SGPR, 0);
      const struct lco_index srcs[] = {lco_fixed(LCO_REG_VGPR, 3), lco_fixed(LCO_REG_VGPR, 6)};
      const struct lco_index defs[] = {lco_fixed(LCO_REG_VGPR, 8),
                                       lco_temp(&program, LCO_REG_LANE_MASK)};
      struct lco_instr *save = lco_build_s_mov_b32(&b, live, s0);
      struct lco_instr *diff = lco_builder_insert(&b, rows[i].reg, 2, defs, 2, srcs);
      struct lco_instr *read = lco_build_s_and_b32(&b, lco_fixed(LCO_REG_SGPR, 20), live, s0);
      expect(save && diff && read && lco_build_exit(&b), "build absdiff across two live scalars");

      char error[160];
      diff->num_defs = 1;
      expect(!lco_validate_program(&program, false, error, sizeof(error)) &&
             strstr(error, "expects 2 defs"), "reject absdiff missing its scalar write");
      diff->num_defs = 2;
      expect(lco_validate_program(&program, false, error, sizeof(error)), error);
      unsigned sgprs, vgprs;
      expect(lco_assign_registers(&program, &sgprs, &vgprs, error, sizeof(error)), error);
      expect(lco_validate_program(&program, true, error, sizeof(error)), error);

      struct lg200_instruction word;
      expect(lco_pack_instruction(diff, &word, error, sizeof(error)), error);
      unsigned rd8 = (word.inst_lo >> 16) & 0xff;
      expect(rd8 == diff->defs[1].value && rd8 < sgprs &&
             rd8 != read->srcs[0].value && rd8 != read->srcs[1].value &&
             read->srcs[0].value == save->defs[0].value && read->srcs[1].value == 0,
             "the encoded RD8 preserves the allocated scalar and s0");
      diff->num_defs = 1;
      expect(!lco_pack_instruction(diff, &word, error, sizeof(error)),
             "standalone pack rejects the old single-result register form");

      struct lco_instr imm = {.opcode = rows[i].imm, .num_defs = 1, .num_srcs = 2,
                              .defs = {defs[0]}, .srcs = {srcs[0], lco_constant(0x12345678)}};
      expect(lco_pack_instruction(&imm, &word, error, sizeof(error)) &&
             word.inst_lo == 0x12345678, "immediate absdiff has a full literal word");
      lco_program_finish(&program);
   }
}

/* The two layouts have identical PCs. Only the block boundary moves past
 * the final shared load, which determines whether its gap can be sampled. */
static void
test_check_domain_statistics(void)
{
   for (unsigned split = 0; split < 2; ++split) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      const struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
      const struct lco_index data = lco_fixed(LCO_REG_VGPR, 3);
      const struct lco_index desc = lco_fixed(LCO_REG_SGPR, 16);
      const struct lco_index zero = lco_constant(0);
      expect(lco_build_load_v_buff_b32(&b, data, addr, desc, zero) &&
             lco_build_load_s_buff_w1(&b, lco_fixed(LCO_REG_SGPR, 4), desc,
                                      lco_fixed(LCO_REG_SGPR, 17), lco_fixed(LCO_REG_SGPR, 18),
                                      lco_fixed(LCO_REG_SGPR, 19), zero) &&
             lco_build_load_v_buff_b32(&b, data, addr, desc, zero), "emit PCs 0..2");
      struct lco_instr *vm = lco_build_check(&b);
      expect(vm && lco_build_store_v_buff_b32(&b, data, addr, desc, zero) &&
             lco_build_store_sm_b32(&b, data, addr), "emit PCs 3..5");
      vm->check_domain = 2;
      struct lco_instr *combined = lco_build_check(&b);
      expect(combined, "emit PC 6");
      combined->check_domain = 13;
      if (!split)
         b = lco_builder_init(&program, lco_program_create_block(&program));
      expect(lco_build_load_sm_b32(&b, data, addr), "emit PC 7");
      if (split)
         b = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_instr *shared = lco_build_check(&b);
      struct lco_instr *unused = lco_build_check(&b);
      expect(shared && unused && lco_build_exit(&b), "emit PCs 8..10");
      shared->check_domain = 8;
      unused->check_domain = 10;

      struct lco_packed_stats stats;
      lco_measure_packed_program(&program, &stats);
      expect(stats.checks == 4 && stats.wait_gap_samples == 5 - split &&
             stats.wait_gap_instructions == 10 - split, "match the block-local PC distances");
      for (unsigned mask = 0; mask < ARRAY_SIZE(stats.checks_by_domain); ++mask)
         expect(stats.checks_by_domain[mask] == (mask == 2 || mask == 8 || mask == 10 || mask == 13),
                "each CHECK contributes to its encoded mask exactly once");
      const unsigned gaps[] = {5, 1, 2, 2 - split};
      const unsigned samples[] = {1, 1, 1, 2 - split};
      for (unsigned bit = 0; bit < ARRAY_SIZE(gaps); ++bit)
         expect(stats.gap_instructions_by_class[bit] == gaps[bit] &&
                stats.gap_samples_by_class[bit] == samples[bit], "match each class separately");
      lco_program_finish(&program);
   }
}

/* Replay just the SGPR move and the four-word buffer descriptor read in
 * this physical fixture. The expected words are independent of the DAG and
 * its access-range model. */
static bool
descriptor_matches(const struct lco_block *block, const uint32_t expected[4])
{
   uint32_t scalar[32] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(scalar); ++i)
      scalar[i] = 0x100 + i;
   for (unsigned i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      if (instr->opcode == LCO_OPCODE_S_MOV_B32) {
         scalar[instr->defs[0].value] = scalar[instr->srcs[0].value];
      } else if (instr->opcode == LCO_OPCODE_LOAD_V_BUFF_B32) {
         return !memcmp(&scalar[instr->srcs[1].value], expected, 4 * sizeof(uint32_t));
      }
   }
   return false;
}

static void
test_descriptor_tail_schedule(void)
{
   for (unsigned reg = 19; reg <= 20; ++reg) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, block);
      struct lco_instr *writer = lco_build_s_mov_b32(
         &b, lco_fixed(LCO_REG_SGPR, reg), lco_fixed(LCO_REG_SGPR, 25));
      struct lco_instr *load = lco_build_load_v_buff_b32(
         &b, lco_fixed(LCO_REG_VGPR, 2), lco_fixed(LCO_REG_VGPR, 0),
         lco_fixed(LCO_REG_SGPR, 16), lco_constant(0));
      expect(writer && load && lco_build_check(&b) && lco_build_exit(&b),
             "build a buffer read through s16..s19");
      struct lco_dependency_dag dag;
      expect(lco_dependency_dag_build(&program, 0, &dag), "build descriptor dependencies");
      expect(lco_dependency_dag_has_edge(&dag, 0, 1) == (reg == 19),
             "only the descriptor tail write must precede the load");
      lco_dependency_dag_finish(&dag);
      char error[160];
      expect(lco_schedule_post_ra(&program, error, sizeof(error)), error);
      expect(block->instructions[0] == (reg == 19 ? writer : load),
             "the actual hoist preserves the reaching descriptor word");
      const uint32_t expected[] = {0x110, 0x111, 0x112, reg == 19 ? 0x119 : 0x113};
      expect(descriptor_matches(block, expected), "load reads all four expected descriptor words");
      block->instructions[0] = load;
      block->instructions[1] = writer;
      expect(descriptor_matches(block, expected) == (reg == 20),
             "hoisting the load changes the descriptor only across a write to its last word");
      lco_program_finish(&program);
   }
}

/* VK8 reads a register containing the SIO record descriptor. X2_12 in
 * the immediate form can have the same numeric value without that read. */
static void
test_sio_descriptor_hazards(void)
{
   for (unsigned immediate = 0; immediate < 2; ++immediate) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_GEOMETRY);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, block);
      const struct lco_index slot = lco_constant(2);
      const struct lco_index descriptor = lco_fixed(LCO_REG_VGPR, 2);
      const struct lco_index payload = lco_fixed(LCO_REG_VGPR, 0);
      expect(lco_build_load_v_buff_b32(&b, descriptor, lco_fixed(LCO_REG_VGPR, 1),
                                       lco_fixed(LCO_REG_SGPR, 16), lco_constant(0)),
             "load the record descriptor into v2");
      expect(immediate ? lco_build_siowrrot_imm(&b, payload, lco_constant(1), lco_constant(4),
                                                lco_constant(0), slot)
                       : lco_build_siowrrot(&b, payload, lco_constant(1), lco_constant(4),
                                            lco_constant(0), slot),
             "write the channel using the selected addressing form");
      expect(lco_build_check(&b) && lco_build_p_copy(&b, descriptor, lco_constant(3)) && lco_build_exit(&b),
             "drain the descriptor load before reusing its destination");
      char error[160] = {0};
      expect(lco_verify_hazard_waits(&program, error, sizeof(error)) == (bool)immediate,
             "only the register-addressed write waits for the outstanding descriptor");
      struct lco_dependency_dag dag;
      expect(lco_dependency_dag_build(&program, 0, &dag), "build the SIO dependencies");
      expect(lco_dependency_dag_has_edge(&dag, 1, 3) == !immediate,
             "a following writer can cross only the immediate channel write");
      lco_dependency_dag_finish(&dag);
      lco_program_finish(&program);
   }
}

static void
test_dag_implicit_dependencies(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index data = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index result = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index other = lco_temp(&program, LCO_REG_SGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_s_mov_b32(&builder, data, lco_constant(1)) &&
             lco_build_s_mov_b32(&builder, other, data),
          "build the plain moves of the fixture");
   /* A memory access does not write a mask (lco_effects.c), so it creates no
    * predicate edge; only an instruction that names a mask does. */
   struct lco_instr *access = lco_instr_create(LCO_OPCODE_SAMP);
   expect(access && lco_block_add_instr(block, access),
          "append the memory access");
   expect(lco_build_s_mov_b32(&builder, result,
                               lco_fixed(LCO_REG_LANE_MASK, 0x7c)),
          "read the execution mask explicitly");
   expect(lco_build_s_mov_b32(&builder, other,
                               lco_fixed(LCO_REG_LANE_MASK, 0x7c)),
          "read it again, from a real writer's value");

   struct lco_dependency_dag dag;
   expect(lco_dependency_dag_build(&program, 0, &dag),
          "build the dependency graph");
   expect(!lco_dependency_dag_has_edge(&dag, 2, 3),
          "a plain access does not order a mask reader");
   expect(!lco_dependency_dag_has_edge(&dag, 1, 2),
          "unrelated instructions stay unordered");
   lco_dependency_dag_finish(&dag);
   lco_program_finish(&program);
}
static void
test_convex_allocator_overlapping_conflict(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index address = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index lo = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index hi = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_v_mov_b32(&builder, address, lco_constant(0)) &&
             lco_build_load_sm_b64(&builder, lo, hi, address) &&
             lco_build_load_sm_b64(&builder, hi, lo, address) &&
             lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 0), lo) &&
             lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 1), hi) &&
             lco_build_exit(&builder),
          "build reversed tuple groups");
   char error[160] = {0};
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(!lco_ra_place_intervals(&program, &num_sgprs, &num_vgprs,
                                       error, sizeof(error)),
          "inconsistent overlapping tuple groups are rejected");
   lco_program_finish(&program);
}
static void
test_convex_allocator_descriptor_window(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index base = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index tail1 = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index tail2 = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index tail3 = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index value = lco_temp(&program, LCO_REG_SGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_s_mov_b32(&builder, base, lco_constant(0)) &&
             lco_build_s_mov_b32(&builder, tail1, lco_constant(0)) &&
             lco_build_s_mov_b32(&builder, tail2, lco_constant(0)) &&
             lco_build_s_mov_b32(&builder, tail3, lco_constant(0)),
          "define the descriptor window");
   struct lco_instr *load = lco_instr_create(LCO_OPCODE_LOAD_S_BUFF_W1);
   expect(load != NULL, "create the descriptor load");
   load->num_defs = 1;
   load->defs[0] = value;
   load->num_srcs = 5;
   load->srcs[0] = base;
   load->srcs[1] = tail1;
   load->srcs[2] = tail2;
   load->srcs[3] = tail3;
   load->srcs[4] = lco_constant(0);
   expect(lco_block_insert_instr_at(block, block->instruction_count, load),
          "insert the descriptor load");
   builder = lco_builder_init(&program, block);
   expect(lco_build_s_mov_b32(&builder, lco_fixed(LCO_REG_SGPR, 9), value) &&
             lco_build_exit(&builder),
          "build the descriptor-window fixture");
   char error[160] = {0};
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_ra_place_intervals(&program, &num_sgprs, &num_vgprs,
                                      error, sizeof(error)),
          "the convex allocator accepts a four-register descriptor window");
   expect(load->srcs[0].kind == LCO_INDEX_FIXED &&
             load->srcs[1].kind == LCO_INDEX_FIXED &&
             load->srcs[2].kind == LCO_INDEX_FIXED &&
             load->srcs[3].kind == LCO_INDEX_FIXED &&
             load->srcs[1].value == load->srcs[0].value + 1 &&
             load->srcs[2].value == load->srcs[0].value + 2 &&
             load->srcs[3].value == load->srcs[0].value + 3,
          "the descriptor base and explicit tails form one contiguous run");
   lco_program_finish(&program);
}
static void
test_convex_allocator_overlapping_groups(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index address = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index lo = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index hi = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_v_mov_b32(&builder, address, lco_constant(0)) &&
             lco_build_load_sm_b64(&builder, lo, hi, address) &&
             lco_build_load_sm_b64(&builder, lo, hi, address) &&
             lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 0), lo) &&
             lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 1), hi) &&
             lco_build_exit(&builder),
          "build two uses of the same tuple group");
   char error[160] = {0};
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_ra_place_intervals(&program, &num_sgprs, &num_vgprs,
                                      error, sizeof(error)),
          "consistent overlapping tuple groups share one interval");
   lco_program_finish(&program);
}
/* ---- P3-1: structured exec-mask stack plan ------------------------------ */

/* The selector's cross-join block is the else arm entry: it opens with
 * `p124 = s_mov_b32 %3:p` and is entered both from the branch (no lane took the
 * then arm) and as the then arm's fall-through.  Because the first instruction
 * writes the exec mask, the block redefines the mask, so its stack is the
 * branch's entry plus that arm's frame no matter how many edges reach it - the
 * plan builds with no rewrite at all.  This is tests/corpus/shared.comp reduced
 * to its control flow. */
enum mask_join_case {
   /* The mask write is the first instruction: an arm entry. */
   MASK_JOIN_ARM_ENTRY,
   /* A value-producing instruction precedes it, so the block is still entered
    * under the predecessor's mask and is not an arm entry. */
   MASK_JOIN_NOT_FIRST,
};

/* P2-5.1: the slot capacity comes from the workgroup size, and a wave of one
 * lane makes it 4092 slots - enough for the loop to iterate for minutes when
 * the peak barely moves (measured: a 90-second timeout).  The pass clamps the
 * capacity, and this test runs the shape that used to hang: local_size 1 with
 * real pressure. */
static void
test_ir_spill_terminates_with_one_lane(void)
{
   enum { VALUES = 300 };
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   struct lco_index *values = calloc(VALUES, sizeof(*values));
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   expect(values != NULL, "allocate the value list");
   bool built = lco_build_v_mov_imm_b32(&builder, sink, lco_constant(0));
   for (unsigned i = 0; i < VALUES && built; ++i) {
      values[i] = lco_temp(&program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&builder, values[i], lco_constant(i));
   }
   for (unsigned i = 0; i < VALUES && built; ++i)
      built = lco_build_v_add_f32(&builder, sink, values[i], values[i]);
   expect(built && lco_build_exit(&builder), "build the one-lane fixture");
   free(values);
   bool changed = false;
   char error[192] = {0};
   expect(lco_ir_spill_program(&program, 8, 1, UINT32_MAX, UINT32_MAX, 0, 0,
                               &changed, error, sizeof(error)),
          "the one-lane spill terminates");
   expect(changed, "the one-lane spill changes the program");
   lco_program_finish(&program);
}

static void
test_ir_spill_reloads_lane_mask_gate_uses(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   program.local_size[0] = 32;
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
   const struct lco_index sink = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index vector = lco_temp(&program, LCO_REG_VGPR);
   bool built = lco_build_v_cmp_eq_u32(
      &builder, mask, lco_fixed(LCO_REG_VGPR, 0), lco_constant(0));
   built = built && lco_build_s_mov_b32(&builder, sink, mask) &&
           lco_build_v_add_f32(&builder, vector,
                               lco_fixed(LCO_REG_VGPR, 0),
                               lco_fixed(LCO_REG_VGPR, 0));
   if (built)
      block->instructions[block->instruction_count - 1]->gate = mask;
   expect(built && lco_build_exit(&builder),
          "build a lane mask with both a source and execution-domain use");

   bool changed = false;
   char error[192] = {0};
   expect(lco_ir_spill_lane_masks(&program, 0, 32, false, &changed, error,
                                  sizeof(error)),
          error[0] ? error : "reject an unsafe lane-mask spill candidate");
   expect(changed && program.shared_size,
          "a spill reloads the mask for both the scalar read and the gated write");
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *use = block->instructions[i];
      if (use->opcode == LCO_OPCODE_V_ADD_F32)
         expect(use->gate.kind == LCO_INDEX_TEMP && use->gate.value != mask.value,
                "the gated write reads the reconstructed value");
   }
   lco_program_finish(&program);
}

/* The linear spill scan releases the masks at their last textual use in block
 * 1.  Block 2 is not a natural loop, but branches back to block 1, so RA keeps
 * the two incoming masks pinned through block 2 because that is their live-out
 * point.  Three local masks fit the scan's model (3 < 4) but overflow RA when
 * combined with those two pins. */
static void
test_lane_mask_spill_accounts_for_nonloop_liveout_pin(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_block *body = lco_program_create_block(&program);
   struct lco_block *later = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, entry);
   const struct lco_index incoming[2] = {
      lco_temp(&program, LCO_REG_LANE_MASK),
      lco_temp(&program, LCO_REG_LANE_MASK),
   };
   bool built = true;
   for (unsigned i = 0; i < ARRAY_SIZE(incoming) && built; ++i)
      built = lco_build_p_copy(&builder, incoming[i],
                               lco_fixed(LCO_REG_LANE_MASK, 0x7c));
   built = built &&
           lco_build_cb(&builder, lco_fixed(LCO_REG_SGPR, 20),
                        lco_constant(body->index));
   expect(built, "define two masks and branch to either layout path");

   builder = lco_builder_init(&program, body);
   for (unsigned i = 0; i < ARRAY_SIZE(incoming); ++i) {
      const struct lco_index sink = lco_temp(&program, LCO_REG_SGPR);
      expect(lco_build_s_mov_b32(&builder, sink, incoming[i]),
             "consume the incoming mask");
   }
   expect(lco_build_exit(&builder), "terminate the body path");

   builder = lco_builder_init(&program, later);
   struct lco_index local[3];
   for (unsigned i = 0; i < ARRAY_SIZE(local); ++i) {
      local[i] = lco_temp(&program, LCO_REG_LANE_MASK);
      expect(lco_build_p_copy(&builder, local[i],
                              lco_fixed(LCO_REG_LANE_MASK, 0x7c)),
             "define a local mask under pressure");
   }
   for (unsigned i = 0; i < ARRAY_SIZE(local); ++i) {
      const struct lco_index sink = lco_temp(&program, LCO_REG_SGPR);
      expect(lco_build_s_mov_b32(&builder, sink, local[i]),
             "keep every local mask live through the pressure point");
   }
   expect(lco_build_b(&builder, lco_constant(body->index)),
          "branch backward to the earlier use block");

   char error[192] = {0};
   expect(lco_spill_lane_masks(&program, error, sizeof(error)),
          error[0] ? error : "spill lane masks retained by CFG live-out");
   unsigned sgprs = 0, vgprs = 0;
   expect(lco_assign_registers(&program, &sgprs, &vgprs, error,
                               sizeof(error)),
          error[0] ? error : "RA agrees with lane-mask spill prediction");
   lco_program_finish(&program);
}

/* P2-5.1: the spill must not break the waits it passes.  Its reloads and
 * stores are inserted into the middle of the program; when the sequence order
 * was reversed the check preceded its load, and when the store was placed at
 * def + 1 it landed between a load and its wait.  Both bugs were invisible to
 * the peak measurement and only showed up as an A5 hazard, so the hazard
 * verifier is the assertion here. */
static void
test_ir_spill_physical_waits(void)
{
   enum { VALUES = 300 };
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   program.uses_shared = true;
   program.shared_size = 16;
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   struct lco_index *values = calloc(VALUES, sizeof(*values));
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
   expect(values != NULL, "allocate the value list");
   bool built = lco_build_v_mov_imm_b32(&builder, sink, lco_constant(0));
   for (unsigned i = 0; i < VALUES && built; ++i) {
      values[i] = lco_temp(&program, LCO_REG_VGPR);
      built = lco_build_load_sm_b32(&builder, values[i], addr);
      struct lco_instr *wait = lco_instr_create(LCO_OPCODE_CHECK);
      built = built && wait != NULL && lco_block_add_instr(block, wait);
   }
   for (unsigned i = 0; i < VALUES && built; ++i)
      built = lco_build_v_add_f32(&builder, sink, values[i], values[i]);
   built = built && lco_build_store_sm_b32(&builder, sink, addr) &&
           lco_build_exit(&builder);
   expect(built, "build the pressure program");
   free(values);
   char error[192] = {0};
   expect(!lco_verify_hazard_waits(&program, error, sizeof(error)) && strstr(error, "exit"),
          "the undrained final store must be diagnosed at exit");
   bool changed = false;
   expect(lco_ir_spill_program(&program, 8, 32, UINT32_MAX, UINT32_MAX, 0, 0,
                               &changed, error, sizeof(error)),
          "spill the pressure program");
   expect(changed, "the spill changes something");
   error[0] = 0;
   unsigned sgprs, vgprs;
   expect(lco_assign_registers(&program, &sgprs, &vgprs, error, sizeof(error)), error);
   expect(lco_place_physical_waits(&program, error, sizeof(error)), error);
   expect(lco_verify_hazard_waits(&program, error, sizeof(error)), error);
   lco_program_finish(&program);
}

/* Read the invocation ID into every summand before reusing its source
 * register as the zero accumulator. All sums are exact in binary32. */
static uint32_t sim_bits(float value);
static void check_pressure_sum(const struct lco_program *program, unsigned count,
                               enum sim_stage stage);

static void
append_pressure_sum(struct lco_builder *b, unsigned count, struct lco_block *readers)
{
   const struct lco_index acc = lco_fixed(LCO_REG_VGPR, 3);
   struct lco_index *values = calloc(count, sizeof(*values));
   expect(values != NULL, "allocate the summands");
   expect(lco_build_v_fcvt_f32_i32(b, acc, lco_fixed(LCO_REG_VGPR, 0)),
          "read the local invocation ID");
   for (unsigned i = 0; i < count; ++i) {
      values[i] = lco_temp(b->program, LCO_REG_VGPR);
      expect(lco_build_v_add_imm_f32(b, values[i], acc, lco_constant(sim_bits(i + 1))),
             "form a lane-dependent summand");
   }
   if (readers) {
      expect(lco_build_b(b, lco_constant(readers->index)), "branch to the summands' uses");
      *b = lco_builder_init(b->program, readers);
   }
   expect(lco_build_v_mov_imm_b32(b, acc, lco_constant(0)), "initialize the sum");
   for (unsigned i = 0; i < count; ++i)
      expect(lco_build_v_add_f32(b, acc, acc, values[i]), "consume each summand");
   free(values);
}

static void
build_single_block_pressure(struct lco_program *program, unsigned count)
{
   lco_program_init(program, MESA_SHADER_COMPUTE);
   program->local_size[0] = 32;
   struct lco_block *block = lco_program_create_block(program);
   struct lco_builder b = lco_builder_init(program, block);
   append_pressure_sum(&b, count, NULL);
   expect(lco_build_exit(&b), "finish the register pressure fixture");
}

static void
test_ir_spill_pipeline_rescues_pressure(void)
{
   const struct lco_compile_options options = {
      .test_options = &(const struct lco_test_options){
         .disable_optimize = true,
      },
      .validate_ir = true,
   };
   struct lco_program program;
   char error[192] = {0};
   build_single_block_pressure(&program, 300);
   /* The spill lays out one LDS word per invocation and refuses to guess the
    * workgroup size, so the fixture has to name one, as a real compute shader
    * does. */
   program.local_size[0] = 32;
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "the hand-built pressure program is valid IR");
   /* The spill is on by default; this half pins what happens without it. */
   setenv("LCO_RA_IR_SPILL", "0", 1);
   struct lco_binary refused = {0};
   const enum lco_status without_spill =
      lco_compile_program(&program, &options, &refused);
   unsetenv("LCO_RA_IR_SPILL");
   if (without_spill == LCO_SUCCESS)
      check_pressure_sum(&program, 300, SIM_ALLOCATED);
   else
      expect(refused.failure == LCO_FAILURE_VGPR_EXHAUSTED,
             "report VGPR exhaustion when the unspilled program does not fit");
   lco_binary_finish(&refused);
   lco_program_finish(&program);

   /* A failed compile rewrites the program in place (the allocator renames its
    * temporaries), so the retry needs a fresh fixture; the same program must
    * never be compiled twice. */
   build_single_block_pressure(&program, 300);
   program.local_size[0] = 32;
   struct lco_binary retried = {0};
   setenv("LCO_RA_IR_SPILL", "1", 1);
   const enum lco_status status =
      lco_compile_program(&program, &options, &retried);
   unsetenv("LCO_RA_IR_SPILL");
   expect(status == LCO_SUCCESS, retried.error);
   check_pressure_sum(&program, 300, SIM_ALLOCATED);
   expect(!retried.ra_demand.valid,
          "a rescued compile leaves no unsatisfied demand behind");
   lco_binary_finish(&retried);
   lco_program_finish(&program);
}

/* P2-5.1: the spill retry needs the program as it was before allocation
 * rewrote its temporary indices, so cloning has to be a real deep copy. */
static void
test_program_clone(void)
{
   struct lco_program original;
   lco_program_init(&original, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&original);
   const struct lco_index a = lco_temp(&original, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(&original, block);
   expect(lco_build_v_mov_imm_b32(&builder, a, lco_constant(5)) &&
             lco_build_exit(&builder),
          "build a program to clone");
   struct lco_program copy;
   expect(lco_program_clone(&original, &copy),
          "clone the program");
   lco_program_finish(&copy);
   /* Every allocation failure in a clone must leave its source intact.
    * Exercise both the ordinary path above and the optional spill table. */
   original.spill_prologue.slots = lco_calloc(1, sizeof(*original.spill_prologue.slots));
   expect(original.spill_prologue.slots != NULL, "allocate source spill slot table");
   original.spill_prologue.slots->slot_read_count[0] = 2;
   original.spill_prologue.slots->slot_read_use[0][0] = block->instructions[0];
   bool complete = false;
   lco_alloc_accounting(true);
   for (unsigned nth = 1; !complete; ++nth) {
      lco_alloc_fail_after(nth);
      complete = lco_program_clone(&original, &copy);
      lco_alloc_fail_after(0);
      if (complete)
         expect(copy.spill_prologue.slots != original.spill_prologue.slots &&
                   copy.spill_prologue.slots->slot_read_count[0] == 2 &&
                   copy.spill_prologue.slots->slot_read_use[0][0] == NULL,
                "the successful clone owns a copy of the spill facts");
      lco_program_finish(&copy);
      expect(lco_alloc_live_blocks() == 0 &&
                original.spill_prologue.slots->slot_read_count[0] == 2 &&
                original.blocks[0]->instructions[0]->srcs[0].value == 5,
             "partial clones release their own allocations");
   }
   lco_alloc_accounting(false);
   expect(complete, "swept every allocation through the first successful clone");
   lco_program_finish(&original);
}

/* P2-6: the pressure the spill relieves is the VGPR file's.  Scalars used to be
 * counted against the same limit, so a scalar-heavy shader looked over the
 * vector limit and the spill searched for a VGPR victim that would not have
 * helped.  The model now ignores non-VGPR definitions. */
static void
test_ir_spill_ignores_scalar_pressure(void)
{
   enum { VALUES = 300 };
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   struct lco_index *values = calloc(VALUES, sizeof(*values));
   expect(values != NULL, "allocate the scalar list");
   bool built = true;
   for (unsigned i = 0; i < VALUES && built; ++i) {
      values[i] = lco_temp(&program, LCO_REG_SGPR);
      built = lco_build_s_mov_b32(&builder, values[i], lco_constant(i));
   }
   const struct lco_index acc = lco_temp(&program, LCO_REG_SGPR);
   built = built && lco_build_s_mov_b32(&builder, acc, lco_constant(0));
   for (unsigned i = 0; i < VALUES && built; ++i)
      built = lco_build_s_add_i32(&builder, acc, acc, values[i]);
   expect(built && lco_build_exit(&builder),
          "build 300 overlapping live scalars");
   struct lco_live_ranges ranges = {0};
   expect(lco_live_ranges_build(&program, &ranges),
          "measure the scalar program");
   unsigned peak = UINT32_MAX;
   expect(lco_ir_spill_pressure(&program, &ranges, &peak, NULL, NULL) &&
             peak == 0,
          "scalars do not count against the VGPR file");
   lco_live_ranges_finish(&ranges);
   bool changed = true;
   char error[192] = {0};
   expect(lco_ir_spill_program(&program, 8, 32, UINT32_MAX, UINT32_MAX, 0, 0,
                               &changed, error, sizeof(error)) &&
             !changed,
          "a scalar-only shader is not spilled");
   free(values);
   lco_program_finish(&program);
}

/* P2-5①: a loop body is where compute pressure usually lives.  Header, body and
 * exit as a three-block loop; the body holds `values` overlapping live values
 * and branches back to the header. */
static void
build_loop_pressure(struct lco_program *program, unsigned values)
{
   lco_program_init(program, MESA_SHADER_COMPUTE);
   /* A compute fixture has a workgroup; the spill refuses to guess one. */
   program->local_size[0] = 32;
   struct lco_block *header = lco_program_create_block(program);
   struct lco_block *body = lco_program_create_block(program);
   struct lco_block *exit_block = lco_program_create_block(program);
   struct lco_builder hb = lco_builder_init(program, header);
   /* Branch to the exit for the matching lanes, fall through into the body. */
   expect(lco_build_cb(&hb, lco_fixed(LCO_REG_SGPR, 0), lco_constant(2)),
          "the loop header exits or falls into the body");
   struct lco_builder builder = lco_builder_init(program, body);
   struct lco_index *list = calloc(values, sizeof(*list));
   expect(list != NULL, "allocate the value list");
   bool built = true;
   for (unsigned i = 0; i < values && built; ++i) {
      list[i] = lco_temp(program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&builder, list[i], lco_constant(i));
   }
   const struct lco_index sink = lco_temp(program, LCO_REG_VGPR);
   for (unsigned i = 0; i < values && built; ++i)
      built = lco_build_v_add_f32(&builder, sink, list[i],
                                  lco_fixed(LCO_REG_VGPR, 0));
   expect(built && lco_build_b(&builder, lco_constant(0)),
          "the body holds the pressure and loops back to the header");
   struct lco_builder xb = lco_builder_init(program, exit_block);
   expect(lco_build_exit(&xb), "the loop exits");
   free(list);
}

/* P2-5①: the rewrite inserts loads, stores and waits into several blocks, and a
 * random straight-line DAG is the cheapest way to reach the corner cases the
 * fixed fixtures miss (a value read in a block the definition dominates, an
 * empty block, a two-way branch between them).  Every spilled program must
 * still describe itself as valid IR and keep every wait next to its load. */
static void
build_random_spill_program(struct lco_program *program, uint32_t *state,
                           unsigned blocks_wanted, struct lco_index *sink_out)
{
   lco_program_init(program, MESA_SHADER_COMPUTE);
   /* The last block writes its sink to shared memory at word 0, so the same
    * fixture can be compared by result after compilation as well as before
    * (the reserved word keeps the spill region behind it). */
   program->shared_size = 64;
   program->uses_shared = true;
   /* A 2x2 workgroup: SIM_LANES invocations in a multidimensional shape, so
    * the compiled spill's account of the workgroup is exercised here and not
    * only in the unit test that pins the region size. */
   program->local_size[0] = 2;
   program->local_size[1] = 2;
   program->local_size[2] = 1;
   struct lco_block *blocks[4];
   for (unsigned i = 0; i < blocks_wanted; ++i)
      blocks[i] = lco_program_create_block(program);
   /* One value defined in the first block and read in the last: the shape that
    * forces a reload in another block. */
   const struct lco_index across = lco_temp(program, LCO_REG_VGPR);
   struct lco_builder first = lco_builder_init(program, blocks[0]);
   expect(lco_build_v_mov_imm_b32(&first, across, lco_constant(3)),
          "the random program defines the cross-block value");
   for (unsigned b = 0; b < blocks_wanted; ++b) {
      struct lco_builder builder = lco_builder_init(program, blocks[b]);
      /* The last block carries the pressure; the others are small so the
       * cross-block value stays live across the spill point.  Definitions come
       * first and uses after, otherwise each value dies immediately and the
       * block has no pressure to relieve. */
      const unsigned count = b + 1 == blocks_wanted
                                ? 300
                                : 1 + test_interval_rng(state) % 20;
      struct lco_index *list = calloc(count, sizeof(*list));
      expect(list != NULL, "allocate the random block's values");
      bool built = true;
      for (unsigned i = 0; i < count && built; ++i) {
         list[i] = lco_temp(program, LCO_REG_VGPR);
         built = lco_build_v_mov_imm_b32(&builder, list[i],
                                         lco_constant((*state) & 0xff));
      }
      const struct lco_index sink = lco_temp(program, LCO_REG_VGPR);
      for (unsigned i = 0; i < count && built; ++i)
         built = lco_build_v_add_f32(&builder, sink, list[i],
                                     lco_fixed(LCO_REG_VGPR, 0));
      free(list);
      expect(built, "the random block builds");
      if (b + 1 == blocks_wanted) {
         const struct lco_index out_addr = lco_temp(program, LCO_REG_VGPR);
         expect(lco_build_v_add_f32(&builder, sink, across,
                                    lco_fixed(LCO_REG_VGPR, 0)) &&
                   lco_build_v_mov_imm_b32(&builder, out_addr,
                                           lco_constant(0)) &&
                   lco_build_store_sm_b32(&builder, sink, out_addr) &&
                   lco_build_exit(&builder),
                "the last random block reads the value and exits");
         if (sink_out)
            *sink_out = sink;
         break;
      }
      if (test_interval_rng(state) & 1)
         expect(lco_build_cb(&builder, lco_fixed(LCO_REG_SGPR, 0),
                             lco_constant(b + 1)),
                "the random block branches to the next");
      else
         expect(lco_build_b(&builder, lco_constant(b + 1)),
                "the random block jumps to the next");
   }
}

/* The other half: a value the loop can be entered without defining.  The entry
 * edge is false, so the header is false and the whole cycle stays false - the
 * first iteration would read a slot no store has written.  This is what the
 * greatest fixed point must not swallow. */
static void
test_ir_spill_refuses_a_loop_value_the_entry_never_defines(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_block *body = lco_program_create_block(&program);
   struct lco_block *latch = lco_program_create_block(&program);
   struct lco_builder eb = lco_builder_init(&program, entry);
   const struct lco_index carried = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   bool built = lco_build_b(&eb, lco_constant(1));
   struct lco_builder builder = lco_builder_init(&program, body);
   built = built &&
           lco_build_v_add_f32(&builder, sink, carried,
                               lco_fixed(LCO_REG_VGPR, 0)) != NULL &&
           lco_build_b(&builder, lco_constant(2)) != NULL;
   struct lco_builder lb = lco_builder_init(&program, latch);
   built = built &&
           lco_build_v_mov_imm_b32(&lb, carried, lco_constant(1)) != NULL &&
           lco_build_v_mov_imm_b32(&lb, carried, lco_constant(2)) != NULL &&
           lco_build_b(&lb, lco_constant(1)) != NULL;
   expect(built, "the loop reads a value only the latch ever defines");
   bool changed = false;
   char error[192] = {0};
   expect(!lco_ir_spill_program_victims(&program, LCO_REG_VGPR, &carried.value,
                                        1, SIM_LANES, 0, NULL, &changed,
                                        error, sizeof(error)) && !changed,
          "refuse a reload that has no reaching spill store at loop entry");
   lco_program_finish(&program);
}


/* Four-invocation interpreter for spill and pass fixtures. Shared memory and
 * vector writes preserve excluded lanes. Before allocation the governing mask
 * can be an IR value. Allocated instructions execute under their physical PJ2.
 * The wider predication and carry fixtures live in lco_tests. */
#define SIM_TEMPS 1024
#define SIM_VGPRS 256
#define SIM_SGPRS 256
#define SIM_LDS_WORDS (131072 / sizeof(uint32_t))
#define SIM_MAX_STEPS 100000

struct sim_state {
   uint32_t temps[SIM_TEMPS][SIM_LANES];
   /* Physical registers, for programs the allocator has already rewritten.
    * v0 starts at the lane id, which is what the spill's LDS address is built
    * from in either form. */
   uint32_t vgpr[SIM_LANES][SIM_VGPRS];
   uint32_t sgprs[SIM_SGPRS];
   uint32_t lds[SIM_LDS_WORDS];
   /* The lanes the instruction being executed may write: all of them unless it
    * carries an execution domain, in which case it is that mask's word. */
   uint32_t lane_enable;
   /* The scalar condition register.  A predicate operand names either an SCC
    * or a lane-mask word, and the two are read differently. */
   bool scc;
   bool ran;
};

static uint32_t
sim_bits(float value)
{
   uint32_t bits = 0;
   memcpy(&bits, &value, sizeof(bits));
   return bits;
}

static float
sim_float(uint32_t bits)
{
   float value = 0.0f;
   memcpy(&value, &bits, sizeof(value));
   return value;
}

static uint32_t
sim_operand(const struct sim_state *sim, const struct lco_index index,
            unsigned lane)
{
   switch (index.kind) {
   case LCO_INDEX_TEMP:
      return index.value < SIM_TEMPS ? sim->temps[index.value][lane] : 0;
   case LCO_INDEX_FIXED:
      if (index.reg_class == LCO_REG_VGPR)
         return index.value < SIM_VGPRS ? sim->vgpr[lane][index.value] : 0;
      if ((index.reg_class == LCO_REG_SGPR ||
           index.reg_class == LCO_REG_LANE_MASK) &&
          index.value < SIM_SGPRS)
         return sim->sgprs[index.value];
      if (index.reg_class == LCO_REG_SCC)
         return sim->scc ? 1u : 0u;
      return 0;
   case LCO_INDEX_CONSTANT:
      return index.value;
   default:
      return 0;
   }
}

/* A write to the lane file is gated by the instruction's execution domain, and a
 * write to a scalar or mask register is not: those are one word the whole wave
 * shares, so they are written whatever mask the instruction runs under (the
 * same rule lco_eval states). */
static void
sim_set(struct sim_state *sim, const struct lco_index index, unsigned lane,
        uint32_t value)
{
   if (index.kind == LCO_INDEX_TEMP && index.value < SIM_TEMPS) {
      if (((sim->lane_enable >> lane) & 1u) == 0u)
         return;
      sim->temps[index.value][lane] = value;
   } else if (index.kind == LCO_INDEX_FIXED &&
              index.reg_class == LCO_REG_VGPR && index.value < SIM_VGPRS) {
      if (((sim->lane_enable >> lane) & 1u) == 0u)
         return;
      sim->vgpr[lane][index.value] = value;
   }
   else if (index.kind == LCO_INDEX_FIXED &&
            (index.reg_class == LCO_REG_SGPR ||
             index.reg_class == LCO_REG_LANE_MASK) &&
            index.value < SIM_SGPRS)
      sim->sgprs[index.value] = value;
   else if (index.kind == LCO_INDEX_FIXED && index.reg_class == LCO_REG_SCC)
      sim->scc = value != 0;
}


/* True when the operand names a lane mask, in either representation: a fixed
 * predicate register, or a temporary of the mask file.  The distinction matters
 * to the spill's save sequence, which shifts the mask *word* right by the
 * invocation's id - see sim_mask_word. */
static bool
sim_is_mask_value(const struct lco_index index)
{
   return index.reg_class == LCO_REG_LANE_MASK &&
          (index.kind == LCO_INDEX_FIXED || index.kind == LCO_INDEX_TEMP);
}

/* A lane mask is one word per wave, not one value per lane: the LDS spill saves
 * it by shifting that word right by the invocation's id and taking bit 0, so a
 * source that names a mask has to be read as the packed word.  A mask
 * *temporary* is modelled per lane as the staged 0xffff/0 the selects want, so
 * the word is rebuilt from those bits - both readings describe the same mask,
 * and the save is the place where the difference is observable. */
static uint32_t
sim_mask_word(const struct sim_state *sim, const struct lco_index index)
{
   if (index.kind == LCO_INDEX_FIXED && index.value < SIM_SGPRS)
      return sim->sgprs[index.value];
   if (index.kind == LCO_INDEX_TEMP && index.value < SIM_TEMPS) {
      uint32_t word = 0;
      for (unsigned lane = 0; lane < SIM_LANES; ++lane)
         if (sim->temps[index.value][lane] != 0)
            word |= 1u << lane;
      return word;
   }
   return sim_operand(sim, index, 0);
}

/* A staged predicate is read as its low 16 bits: 0 selects the false operand
 * and 0xffff the true one (u-l-i-g code/lg200/ops/oracle.cpp,
 * oracle_select_b32).  A lane-mask operand contributes one bit per lane and an
 * SCC contributes its flag; both reach the select as that same 16-bit value. */
static uint32_t
sim_predicate(const struct sim_state *sim, const struct lco_index index,
              unsigned lane)
{
   if (index.kind == LCO_INDEX_FIXED &&
       index.reg_class == LCO_REG_LANE_MASK && index.value < SIM_SGPRS)
      return ((sim->sgprs[index.value] >> lane) & 1u) ? 0xffffu : 0u;
   if (index.kind == LCO_INDEX_FIXED && index.reg_class == LCO_REG_SCC)
      return sim->scc ? 0xffffu : 0u;
   return sim_operand(sim, index, lane) & 0xffffu;
}


/* Run the program until it exits, or - for a loop, which the fixtures never
 * leave - until \p stop_value has been defined \p stop_count times, so two runs
 * with different instruction counts still stop at the same point of the
 * computation.  \p stop_value is a temporary id, or UINT32_MAX for "run to the
 * exit". */
static bool
sim_execute(const struct lco_program *program, struct sim_state *sim,
            enum sim_stage stage, uint32_t stop_value, unsigned stop_count,
            unsigned stop_after_stores)
{
   unsigned defined = 0;
   unsigned stores = 0;
   /* p0 contains the launched lanes at entry. Fixtures may seed the other
    * predicates, data registers and user LDS before execution. */
   sim->sgprs[LCO_PREDICATE_BASE] =
      SIM_LANES >= 32 ? ~0u : ((1u << SIM_LANES) - 1u);
   sim->lane_enable = sim->sgprs[LCO_PREDICATE_BASE];
   /* The ABI hands the shader the local invocation id as v0/v1/v2 = x/y/z
    * (lco_abi.h), so the model splits the lane index the same way the hardware
    * does; the spill's address flattens those three back into one index. */
   {
      const unsigned lx = program->local_size[0] ? program->local_size[0] : 1u;
      const unsigned ly = program->local_size[1] ? program->local_size[1] : 1u;
      for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
         sim->vgpr[lane][0] = lane % lx;
         sim->vgpr[lane][1] = (lane / lx) % ly;
         sim->vgpr[lane][2] = lane / (lx * ly);
      }
   }
   size_t block = 0;
   size_t at = 0;
   for (unsigned step = 0; step < SIM_MAX_STEPS; ++step) {
      if (block >= program->block_count)
         return false;
      const struct lco_block *blk = program->blocks[block];
      if (at >= blk->instruction_count) {
         /* Reaching the end of a block falls through into the next one: the
          * layout pass removes a branch whose target is already next. */
         ++block;
         at = 0;
         continue;
      }
      const struct lco_instr *instr = blk->instructions[at];
      if (stage == SIM_IR && sim_is_mask_value(instr->gate))
         sim->lane_enable = sim_mask_word(sim, instr->gate);
      else if (lco_gate_selector(instr) < LCO_PREDICATE_COUNT)
         sim->lane_enable = sim->sgprs[LCO_PREDICATE_BASE + lco_gate_selector(instr)];
      else
         return false;
      bool advance = true;
      switch (instr->opcode) {
      case LCO_OPCODE_V_MOV_IMM_B32:
      case LCO_OPCODE_S_MOV_B32:
         for (unsigned lane = 0; lane < SIM_LANES; ++lane)
            sim_set(sim, instr->defs[0], lane,
                    sim_operand(sim, instr->srcs[0], lane));
         break;
      case LCO_OPCODE_V_MOV_B32:
      case LCO_OPCODE_P_COPY:
         for (unsigned lane = 0; lane < SIM_LANES; ++lane)
            sim_set(sim, instr->defs[0], lane,
                    sim_operand(sim, instr->srcs[0], lane));
         break;
      case LCO_OPCODE_V_THREADID_U32:
         /* The invocation's flat id inside the workgroup, which v0 already
          * holds: the lane-mask spill selects a saved bit with it. */
         for (unsigned lane = 0; lane < SIM_LANES; ++lane)
            sim_set(sim, instr->defs[0], lane, lane);
         break;
      case LCO_OPCODE_V_SRL_B32:
         for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
            const uint32_t source = sim_is_mask_value(instr->srcs[0])
                                       ? sim_mask_word(sim, instr->srcs[0])
                                       : sim_operand(sim, instr->srcs[0], lane);
            sim_set(sim, instr->defs[0], lane,
                    source >> (sim_operand(sim, instr->srcs[1], lane) & 31u));
         }
         break;
      case LCO_OPCODE_P_PARALLELCOPY2:
         for (unsigned d = 0; d < 2 && d < instr->num_defs; ++d)
            for (unsigned lane = 0; lane < SIM_LANES; ++lane)
               sim_set(sim, instr->defs[d], lane,
                       sim_operand(sim, instr->srcs[d], lane));
         break;
      case LCO_OPCODE_V_ADD_IMM_F32:
      case LCO_OPCODE_V_ADD_F32:
         for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
            const float lhs = sim_float(sim_operand(sim, instr->srcs[0], lane));
            const float rhs = sim_float(sim_operand(sim, instr->srcs[1], lane));
            sim_set(sim, instr->defs[0], lane, sim_bits(lhs + rhs));
         }
         break;
      case LCO_OPCODE_V_MUL_F32:
         for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
            const float lhs = sim_float(sim_operand(sim, instr->srcs[0], lane));
            const float rhs = sim_float(sim_operand(sim, instr->srcs[1], lane));
            sim_set(sim, instr->defs[0], lane, sim_bits(lhs * rhs));
         }
         break;
      case LCO_OPCODE_V_FMA_F32:
         for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
            const float x = sim_float(sim_operand(sim, instr->srcs[0], lane));
            const float y = sim_float(sim_operand(sim, instr->srcs[1], lane));
            const float z = sim_float(sim_operand(sim, instr->srcs[2], lane));
            sim_set(sim, instr->defs[0], lane, sim_bits(x * y + z));
         }
         break;
      case LCO_OPCODE_V_FCVT_F32_I32:
         for (unsigned lane = 0; lane < SIM_LANES; ++lane)
            sim_set(sim, instr->defs[0], lane,
                    sim_bits((float)(int32_t)sim_operand(sim, instr->srcs[0],
                                                         lane)));
         break;
      case LCO_OPCODE_V_FCVT_I32_F32:
         for (unsigned lane = 0; lane < SIM_LANES; ++lane)
            sim_set(sim, instr->defs[0], lane,
                    (uint32_t)(int32_t)sim_float(
                       sim_operand(sim, instr->srcs[0], lane)));
         break;
      case LCO_OPCODE_S_ANDN2_B32:
         sim_set(sim, instr->defs[0], 0,
                 sim_operand(sim, instr->srcs[0], 0) &
                    ~sim_operand(sim, instr->srcs[1], 0));
         break;
      case LCO_OPCODE_V_AND_B32:
         for (unsigned lane = 0; lane < SIM_LANES; ++lane)
            sim_set(sim, instr->defs[0], lane,
                    sim_operand(sim, instr->srcs[0], lane) &
                       sim_operand(sim, instr->srcs[1], lane));
         break;
      case LCO_OPCODE_V_OR_B32:
         for (unsigned lane = 0; lane < SIM_LANES; ++lane)
            sim_set(sim, instr->defs[0], lane,
                    sim_operand(sim, instr->srcs[0], lane) |
                       sim_operand(sim, instr->srcs[1], lane));
         break;
      case LCO_OPCODE_V_SLL_B32:
         for (unsigned lane = 0; lane < SIM_LANES; ++lane)
            sim_set(sim, instr->defs[0], lane,
                    sim_operand(sim, instr->srcs[0], lane)
                       << sim_operand(sim, instr->srcs[1], lane));
         break;
      case LCO_OPCODE_V_ADD_U32:
      case LCO_OPCODE_V_ADD_I32: {
         /* Two defs: the sum per lane and the carry-out as a lane mask. */
         uint32_t carry_mask = 0;
         for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
            const uint32_t lhs = sim_operand(sim, instr->srcs[0], lane);
            const uint32_t rhs = sim_operand(sim, instr->srcs[1], lane);
            const uint32_t sum = lhs + rhs;
            sim_set(sim, instr->defs[0], lane, sum);
            if (sum < lhs)
               carry_mask |= 1u << lane;
         }
         if (instr->num_defs > 1) {
            if (instr->defs[1].kind == LCO_INDEX_FIXED &&
                (instr->defs[1].reg_class == LCO_REG_LANE_MASK ||
                 instr->defs[1].reg_class == LCO_REG_SGPR))
               sim_set(sim, instr->defs[1], 0, carry_mask);
            else
               for (unsigned lane = 0; lane < SIM_LANES; ++lane)
                  sim_set(sim, instr->defs[1], lane,
                          ((carry_mask >> lane) & 1u) ? 0xffffu : 0u);
         }
         break;
      }
      case LCO_OPCODE_V_ADD_IMM_U32:
         for (unsigned lane = 0; lane < SIM_LANES; ++lane)
            sim_set(sim, instr->defs[0], lane,
                    sim_operand(sim, instr->srcs[0], lane) +
                       sim_operand(sim, instr->srcs[1], lane));
         break;
      case LCO_OPCODE_V_SELECT_B32:
         /* d = c ? src0 : src1 with the staged condition read as 16 bits. */
         for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
            const uint32_t condition =
               sim_predicate(sim, instr->srcs[2], lane);
            sim_set(sim, instr->defs[0], lane,
                    condition == 0 ? sim_operand(sim, instr->srcs[1], lane)
                                   : sim_operand(sim, instr->srcs[0], lane));
         }
         break;
      case LCO_OPCODE_V_CMP_EQ_I32:
      case LCO_OPCODE_V_CMP_LG_I32:
      case LCO_OPCODE_V_CMP_LG_U32:
      case LCO_OPCODE_V_CMP_LT_U32: {
         uint32_t mask = 0;
         for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
            const uint32_t lhs = sim_operand(sim, instr->srcs[0], lane);
            const uint32_t rhs = sim_operand(sim, instr->srcs[1], lane);
            /* "not equal" is the same comparison in the signed and the
             * unsigned row; the lane-mask spill rebuilds a saved mask with the
             * unsigned one. */
            const bool taken =
               instr->opcode == LCO_OPCODE_V_CMP_EQ_I32 ? lhs == rhs
               : (instr->opcode == LCO_OPCODE_V_CMP_LG_I32 ||
                  instr->opcode == LCO_OPCODE_V_CMP_LG_U32)
                  ? lhs != rhs
                  : lhs < rhs;
            if (taken)
               mask |= 1u << lane;
         }
         /* A mask temp is modelled per lane as the staged 0xffff/0 value; a
          * fixed mask register holds the wave's word. */
         if (instr->defs[0].kind == LCO_INDEX_FIXED &&
             (instr->defs[0].reg_class == LCO_REG_LANE_MASK ||
              instr->defs[0].reg_class == LCO_REG_SGPR))
            sim_set(sim, instr->defs[0], 0, mask);
         else
            for (unsigned lane = 0; lane < SIM_LANES; ++lane)
               sim_set(sim, instr->defs[0], lane,
                       ((mask >> lane) & 1u) ? 0xffffu : 0u);
         break;
      }
      case LCO_OPCODE_S_AND_B32:
      case LCO_OPCODE_S_AND_IMM_B32:
         sim_set(sim, instr->defs[0], 0,
                 sim_operand(sim, instr->srcs[0], 0) &
                    sim_operand(sim, instr->srcs[1], 0));
         break;
      case LCO_OPCODE_S_CMP_IMM_NE_I32:
      case LCO_OPCODE_S_CMP_IMM_EQ_I32:
         sim->scc = instr->opcode == LCO_OPCODE_S_CMP_IMM_NE_I32
                       ? sim_operand(sim, instr->srcs[0], 0) !=
                            sim_operand(sim, instr->srcs[1], 0)
                       : sim_operand(sim, instr->srcs[0], 0) ==
                            sim_operand(sim, instr->srcs[1], 0);
         break;
      case LCO_OPCODE_S_SELECT_B32:
         sim_set(sim, instr->defs[0], 0,
                 sim->scc ? sim_operand(sim, instr->srcs[0], 0)
                          : sim_operand(sim, instr->srcs[1], 0));
         break;
      case LCO_OPCODE_V_MAD_U32:
         for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
            const uint32_t a = sim_operand(sim, instr->srcs[0], lane);
            const uint32_t b = sim_operand(sim, instr->srcs[1], lane);
            const uint32_t c = sim_operand(sim, instr->srcs[2], lane);
            sim_set(sim, instr->defs[0], lane, a * b + c);
         }
         break;
      case LCO_OPCODE_LOAD_SM_B32:
         for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
            const uint32_t addr = sim_operand(sim, instr->srcs[0], lane) / 4;
            sim_set(sim, instr->defs[0], lane,
                    addr < SIM_LDS_WORDS ? sim->lds[addr] : 0);
         }
         break;
      case LCO_OPCODE_STORE_SM_B32:
         for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
            if (!(sim->lane_enable & (1u << lane)))
               continue;
            const uint32_t addr = sim_operand(sim, instr->srcs[1], lane) / 4;
            if (addr < SIM_LDS_WORDS)
               sim->lds[addr] = sim_operand(sim, instr->srcs[0], lane);
         }
         break;
      /* The 64-bit forms move a pair: two consecutive LDS words, and two
       * registers the allocator keeps adjacent.  They are the shape a group
       * spill has to be able to park member by member and re-assemble, so the
       * model has to be able to run them. */
      case LCO_OPCODE_LOAD_SM_B64:
         for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
            const uint32_t addr = sim_operand(sim, instr->srcs[0], lane) / 4;
            sim_set(sim, instr->defs[0], lane,
                    addr < SIM_LDS_WORDS ? sim->lds[addr] : 0);
            sim_set(sim, instr->defs[1], lane,
                    addr + 1 < SIM_LDS_WORDS ? sim->lds[addr + 1] : 0);
         }
         break;
      case LCO_OPCODE_STORE_SM_B64:
         for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
            if (!(sim->lane_enable & (1u << lane)))
               continue;
            const uint32_t addr = sim_operand(sim, instr->srcs[2], lane) / 4;
            if (addr < SIM_LDS_WORDS)
               sim->lds[addr] = sim_operand(sim, instr->srcs[0], lane);
            if (addr + 1 < SIM_LDS_WORDS)
               sim->lds[addr + 1] = sim_operand(sim, instr->srcs[1], lane);
         }
         break;
      /* p_parallelcopy2 is handled with the single copies above; the wider
       * forms are what a re-assembled group comes back as. */
      case LCO_OPCODE_P_PARALLELCOPY3:
      case LCO_OPCODE_P_PARALLELCOPY4: {
         for (unsigned k = 0; k < instr->num_defs; ++k)
            for (unsigned lane = 0; lane < SIM_LANES; ++lane)
               sim_set(sim, instr->defs[k], lane,
                       sim_operand(sim, instr->srcs[k], lane));
         break;
      }
      /* The lane-mask carrier is one byte per invocation, so the save and the
       * reload address LDS by byte rather than by word. */
      case LCO_OPCODE_STORE_SM_B8:
         for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
            if (!(sim->lane_enable & (1u << lane)))
               continue;
            const uint32_t addr = sim_operand(sim, instr->srcs[1], lane);
            if (addr < SIM_LDS_WORDS * sizeof(uint32_t))
               ((uint8_t *)sim->lds)[addr] =
                  (uint8_t)sim_operand(sim, instr->srcs[0], lane);
         }
         break;
      case LCO_OPCODE_LOAD_SM_U8:
         for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
            const uint32_t addr = sim_operand(sim, instr->srcs[0], lane);
            sim_set(sim, instr->defs[0], lane,
                    addr < SIM_LDS_WORDS * sizeof(uint32_t)
                       ? ((const uint8_t *)sim->lds)[addr]
                       : 0);
         }
         break;
      case LCO_OPCODE_CHECK:
         break;
      case LCO_OPCODE_B: {
         const uint32_t value = sim_operand(sim, instr->srcs[0], 0);
         block = value;
         at = 0;
         advance = false;
         break;
      }
      case LCO_OPCODE_CB:
      case LCO_OPCODE_CZB: {
         /* cb branches when the condition is non-zero, czb when it is zero.  A
          * condition that still differs per lane is control flow this model
          * does not cover: the mask emission makes every branch condition a
          * wave-wide word before the spill sees it, so a divergent one here is a
          * shape the fixtures do not build, and saying so beats picking a path. */
         bool any_zero = false, any_nonzero = false;
         for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
            if (sim_operand(sim, instr->srcs[0], lane) == 0)
               any_zero = true;
            else
               any_nonzero = true;
         }
         if (any_zero && any_nonzero)
            return false;
         const bool taken =
            instr->opcode == LCO_OPCODE_CB ? any_nonzero : any_zero;
         if (!taken) {
            block += 1;
            at = 0;
            advance = false;
            break;
         }
         const uint32_t value = instr->srcs[1].value;
         block = value;
         at = 0;
         advance = false;
         break;
      }
      case LCO_OPCODE_EXIT:
         sim->ran = true;
         return true;
      default:
         return false;
      }
      if (advance)
         ++at;
      if (stop_after_stores) {
         /* A loop never leaves through its exit in these fixtures, so the two
          * runs are stopped by the number of shared-memory stores they made:
          * each iteration stores once, in the source IR and after allocation
          * alike, so both stop at the same point of the computation. */
         /* Only the fixture's own output store counts (its address is word
          * zero); the spill's stores go to the region past the reserved word,
          * and counting those would stop the two runs at different points. */
         if (instr->opcode == LCO_OPCODE_STORE_SM_B32 &&
             sim_operand(sim, instr->srcs[1], 0) == 0)
            ++stores;
         if (stores >= stop_after_stores) {
            sim->ran = true;
            return true;
         }
      }
      if (stop_value != UINT32_MAX) {
         for (unsigned d = 0; d < instr->num_defs; ++d)
            if (instr->defs[d].kind == LCO_INDEX_TEMP &&
                instr->defs[d].value == stop_value)
               ++defined;
         if (defined >= stop_count) {
            sim->ran = true;
            return true;
         }
      }
   }
   return false;
}

static bool
sim_run(const struct lco_program *program, struct sim_state *sim,
        enum sim_stage stage, uint32_t stop_value, unsigned stop_count,
        unsigned stop_after_stores)
{
   memset(sim, 0, sizeof(*sim));
   return sim_execute(program, sim, stage, stop_value, stop_count, stop_after_stores);
}

static void
test_interpreter_predicated_lds_store(void)
{
   const unsigned sizes[] = {1, 4, 8};
   const uint32_t sentinel = UINT32_C(0xdeadbeef);
   for (unsigned i = 0; i < ARRAY_SIZE(sizes); ++i) {
      const unsigned bytes = sizes[i];
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      program.local_size[0] = SIM_LANES;
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      const struct lco_index lo = lco_fixed(LCO_REG_VGPR, 4);
      const struct lco_index hi = lco_fixed(LCO_REG_VGPR, 5);
      const struct lco_index addr = lco_fixed(LCO_REG_VGPR, 6);
      const struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
      struct lco_instr *store;
      switch (bytes) {
      case 1: store = lco_build_store_sm_b8(&b, lo, addr); break;
      case 4: store = lco_build_store_sm_b32(&b, lo, addr); break;
      default: store = lco_build_store_sm_b64(&b, lo, hi, addr); break;
      }
      expect(store && lco_build_exit(&b), "build a single LDS store");
      /* p1 selects even lanes, p2 selects odd lanes. The logical identity
       * stays the same as we change only the encoded selector. */
      for (enum sim_stage stage = SIM_IR; stage <= SIM_ALLOCATED; ++stage) {
         store->gate = stage == SIM_IR ? mask :
            lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE + 1);
         for (unsigned pj2 = 1; pj2 <= 2; ++pj2) {
            struct sim_state sim = {0};
            sim.sgprs[LCO_PREDICATE_BASE + 1] = 0x5;
            sim.sgprs[LCO_PREDICATE_BASE + 2] = 0xa;
            if (stage == SIM_ALLOCATED)
               store->gate = lco_predicate(pj2);
            for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
               sim.temps[mask.value][lane] = (lane % 2 == 0) ? 0xffff : 0;
               sim.vgpr[lane][lo.value] = 0x12345610 + lane;
               sim.vgpr[lane][hi.value] = 0xabcdef20 + lane;
               sim.vgpr[lane][addr.value] = (2 * lane + 1) * 4;
            }
            for (unsigned w = 0; w < 2 * SIM_LANES + 2; ++w)
               sim.lds[w] = sentinel;
            expect(sim_execute(&program, &sim, stage, UINT32_MAX, 0, 0),
                   "execute the predicated LDS store");
            expect(sim.lds[0] == sentinel && sim.lds[2 * SIM_LANES + 1] == sentinel,
                   "preserve both boundary words");
            for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
               const bool odd = stage == SIM_ALLOCATED && pj2 == 2;
               const bool active = (lane % 2 != 0) == odd;
               const uint32_t low = bytes == 1 ? 0xdeadbe10 + lane : 0x12345610 + lane;
               expect(sim.lds[2 * lane + 1] == (active ? low : sentinel),
                      "write only active lanes and preserve adjacent bytes");
               expect(sim.lds[2 * lane + 2] ==
                         (active && bytes == 8 ? 0xabcdef20 + lane : sentinel),
                      "write the second word only for an active pair");
            }
         }
      }
      lco_program_finish(&program);
   }
}

static void
test_interpreter_masked_select(void)
{
   static struct sim_state *source_sim = NULL;
   static struct sim_state *compiled_sim = NULL;
   if (!source_sim)
      source_sim = calloc(1, sizeof(*source_sim));
   if (!compiled_sim)
      compiled_sim = calloc(1, sizeof(*compiled_sim));
   expect(source_sim != NULL && compiled_sim != NULL,
          "allocate the masked-select simulators");

   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   struct lco_program program;
   build_masked_select_fixture(&program);
   expect(sim_run(&program, source_sim, SIM_IR, UINT32_MAX, 0, 0) && source_sim->ran,
          "the masked-select source fixture runs");
   for (unsigned lane = 0; lane < SIM_LANES; ++lane)
      expect(source_sim->lds[lane] == (lane == 2 ? 20u : 10u),
             "the source interpreter selects per lane under the mask");

   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS,
          "the masked-select fixture compiles");
   expect(sim_run(&program, compiled_sim, SIM_ALLOCATED, UINT32_MAX, 0, 0) &&
             compiled_sim->ran,
          "the compiled masked-select fixture runs");
   expect(memcmp(source_sim->lds, compiled_sim->lds,
                 SIM_LANES * sizeof(uint32_t)) == 0,
          "the compiled select writes the same per-lane words");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
}


/* The pair-copy coalescing, checked by result.  A 64-bit address is built the
 * way nir_lower_int64 builds one (add, carry select, add) and then copied into
 * the aligned pair the flat store requires; after SSA destruction those copies
 * are real moves, and the post-RA pass rewrites the producers to write the pair
 * directly.  Both programs are run through the same interpreter, so a producer
 * retargeted onto the wrong register shows up as a different stored word. */
static void
build_pair_coalescing_fixture(struct lco_program *program)
{
   lco_program_init(program, MESA_SHADER_COMPUTE);
   program->local_size[0] = SIM_LANES;
   struct lco_block *block = lco_program_create_block(program);
   struct lco_builder builder = lco_builder_init(program, block);
   const struct lco_index sum = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index carry = lco_temp(program, LCO_REG_LANE_MASK);
   const struct lco_index carry_value = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index high = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index unused = lco_temp(program, LCO_REG_LANE_MASK);
   const struct lco_index pair_lo = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index pair_hi = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index address = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index data = lco_temp(program, LCO_REG_VGPR);
   bool built =
      /* v0 is the lane id; adding a nearly-maximal offset makes lanes 2 and 3
       * wrap, while lanes 0 and 1 retain their high word, so the carry word is not constant. */
      lco_build_v_add_u32(&builder, sum, carry, lco_fixed(LCO_REG_VGPR, 0),
                          lco_constant(UINT32_C(0xfffffffe))) &&
      lco_build_v_select_b32(&builder, carry_value, lco_constant(1),
                             lco_constant(0), carry) &&
      lco_build_v_add_u32(&builder, high, unused, lco_constant(1),
                          carry_value) &&
      lco_build_p_parallelcopy2(&builder, pair_lo, pair_hi, sum, high) &&
      /* Both halves of the pair stay live: the low half is the address and
       * the high half the data, exactly the shape the pair copy exists for.
       * The address is masked into the first words so the store stays in the
       * simulator's shared-memory window. */
      lco_build_v_add_imm_u32(&builder, address, pair_lo,
                              lco_constant(2)) &&
      lco_build_v_sll_b32(&builder, address, address, lco_constant(2)) &&
      lco_build_v_mov_b32(&builder, data, pair_hi) &&
      lco_build_store_sm_b32(&builder, data, address) &&
      lco_build_exit(&builder);
   expect(built, "build the pair-coalescing fixture");
}

static void
test_interpreter_pair_coalescing(void)
{
   static struct sim_state *source_sim = NULL;
   static struct sim_state *compiled_sim = NULL;
   if (!source_sim)
      source_sim = calloc(1, sizeof(*source_sim));
   if (!compiled_sim)
      compiled_sim = calloc(1, sizeof(*compiled_sim));
   expect(source_sim != NULL && compiled_sim != NULL,
          "allocate the pair-coalescing simulators");

   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   struct lco_program program;
   build_pair_coalescing_fixture(&program);
   expect(sim_run(&program, source_sim, SIM_IR, UINT32_MAX, 0, 0) && source_sim->ran,
          "the pair-coalescing source fixture runs");
   for (unsigned lane = 0; lane < SIM_LANES; ++lane)
      expect(source_sim->lds[lane] == 1u + (lane >= 2),
             "the high word includes the carry from the low word");

   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS,
          "the pair-coalescing fixture compiles");
   expect(sim_run(&program, compiled_sim, SIM_ALLOCATED, UINT32_MAX, 0, 0) &&
             compiled_sim->ran,
          "the compiled pair-coalescing fixture runs");
   expect(memcmp(source_sim->lds, compiled_sim->lds,
                 256 * sizeof(uint32_t)) == 0,
          "coalescing the pair copies preserves the stored words");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
}

static void
check_pressure_sum(const struct lco_program *program, unsigned count, enum sim_stage stage)
{
   struct sim_state sim;
   expect(sim_run(program, &sim, stage, UINT32_MAX, 0, 0) && sim.ran,
          "execute the register pressure fixture");
   for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
      unsigned expected = count * (count + 1) / 2 + count * lane;
      expect(sim.vgpr[lane][3] == sim_bits(expected),
             "the sum includes every lane-local value across the spill");
   }
}

static void
test_ir_spill_preserves_results(void)
{
   enum { VALUES = 300 };
   struct lco_program program;
   build_single_block_pressure(&program, VALUES);
   check_pressure_sum(&program, VALUES, SIM_IR);
   bool changed = false;
   char error[192] = {0};
   expect(lco_ir_spill_program(&program, 8, 32, UINT32_MAX, UINT32_MAX, 0, 0,
                               &changed, error, sizeof(error)) && changed,
          "spill the overlapping values into LDS");
   check_pressure_sum(&program, VALUES, SIM_IR);
   lco_program_finish(&program);
}

/* Lane-mask pressure whose result depends on every mask.  Twelve masks are live
 * at once - each compares the invocation's id against a different bound, so
 * every mask has different bits - and the second half of the body uses all of
 * them.  Nine mask registers are available, so three have to go to LDS.
 *
 * The observable is the sum, written to the shader's own LDS window: mask i
 * takes for lane L while L < i + 1, so the sum is (MASKS - L) and it moves for
 * every lane if one mask comes back with the wrong bits. */
static struct lco_index
build_lane_mask_pressure(struct lco_program *program, bool loop)
{
   enum { MASKS = 12, LOCAL_SIZE = 512, SHARED = 2048 };
   lco_program_init(program, MESA_SHADER_COMPUTE);
   program->local_size[0] = LOCAL_SIZE;
   program->shared_size = SHARED;
   program->uses_shared = true;
   struct lco_block *block = lco_program_create_block(program);
   struct lco_builder builder = lco_builder_init(program, block);
   struct lco_index masks[MASKS];
   const struct lco_index sink = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index address = lco_temp(program, LCO_REG_VGPR);
   bool built = lco_build_v_mov_imm_b32(&builder, sink, lco_constant(0));
   for (unsigned i = 0; i < MASKS && built; ++i) {
      masks[i] = lco_temp(program, LCO_REG_LANE_MASK);
      built = lco_build_v_cmp_lt_u32(&builder, masks[i],
                                     lco_fixed(LCO_REG_VGPR, 0),
                                     lco_constant(i + 1));
   }
   for (unsigned i = 0; i < MASKS && built; ++i) {
      const struct lco_index bit = lco_temp(program, LCO_REG_VGPR);
      const struct lco_index carry = lco_temp(program, LCO_REG_LANE_MASK);
      built = lco_build_v_select_b32(&builder, bit, lco_constant(1),
                                     lco_constant(0), masks[i]) &&
              lco_build_v_add_u32(&builder, sink, carry, sink, bit);
   }
   built = built &&
           lco_build_v_mov_b32(&builder, address,
                               lco_fixed(LCO_REG_VGPR, 0)) &&
           lco_build_v_sll_b32(&builder, address, address, lco_constant(2)) &&
           lco_build_store_sm_b32(&builder, sink, address) &&
           (loop ? lco_build_b(&builder, lco_constant(block->index))
                 : lco_build_exit(&builder));
   expect(built, "build the lane-mask pressure fixture");
   return sink;
}

/* The runtime half of the lane-mask spill: the masks have to come back with the
 * same bits.
 *
 * matmul_q8_0_q8_1_s spills its lane masks before anything else
 * ('ir-spill: enter blocks=140 class=2'), and the lane-mask carrier is the one
 * spill whose failure is not a wrong number: the reloaded mask gates a branch,
 * so a mask that returns with the wrong bits runs the wrong arm - the reported
 * symptom was a dispatch that never completed, not one that computed garbage.
 * The shape checks elsewhere say "the save and the reload are there"; this runs
 * the program before and after the rewrite and compares every lane's result. */
static void
test_ir_spill_lane_masks_preserve_results(void)
{
   enum { AVAILABLE = 9, LOCAL_SIZE = 512 };
   static struct sim_state *sim = NULL;
   static struct sim_state *spilled_sim = NULL;
   if (!sim)
      sim = calloc(1, sizeof(*sim));
   if (!spilled_sim)
      spilled_sim = calloc(1, sizeof(*spilled_sim));
   expect(sim != NULL && spilled_sim != NULL,
          "allocate the lane-mask simulators");

   struct lco_program program;
   (void)build_lane_mask_pressure(&program, false);
   expect(sim_run(&program, sim, SIM_IR, UINT32_MAX, 0, 0) && sim->ran,
          "the unspilled lane-mask fixture runs to its exit");
   uint32_t expected[SIM_LANES];
   memcpy(expected, sim->lds, sizeof(expected));
   /* Non-vacuous: mask i takes while L < i + 1, so lane L accumulates
    * MASKS - L.  Without this the comparison below would also pass if both runs
    * computed nothing. */
   for (unsigned lane = 0; lane < SIM_LANES; ++lane)
      expect(expected[lane] == 12u - lane,
             "the fixture accumulates one per mask the lane is inside");
   lco_program_finish(&program);

   (void)build_lane_mask_pressure(&program, false);
   bool changed = false;
   char error[192] = {0};
   expect(lco_ir_spill_lane_masks(&program, AVAILABLE, LOCAL_SIZE, false, &changed,
                                  error, sizeof(error)) &&
             changed,
          error[0] ? error : "the lane masks are spilled into LDS");
   expect(sim_run(&program, spilled_sim, SIM_IR, UINT32_MAX, 0, 0) &&
             spilled_sim->ran,
          "the spilled lane-mask fixture runs to its exit");
   for (unsigned lane = 0; lane < SIM_LANES; ++lane)
      expect(spilled_sim->lds[lane] == expected[lane],
             "the spilled lane masks keep every lane's bits");
   lco_program_finish(&program);
}

/* A crowded mask file requests an early LDS spill. A declined optional
 * spill must leave a usable program, including when an allocation fails
 * during the rewrite. */
static void
test_ir_spill_mask_failure(void)
{
   struct lco_program input;
   static struct sim_state sim;
   build_lane_mask_pressure(&input, false);
   input.spill_prologue.mask_window_shrink = lco_lane_mask_capacity(&input) - 8;
   expect(sim_run(&input, &sim, SIM_IR, UINT32_MAX, 0, 0) && sim.ran,
          "execute the mask-pressure input");
   static uint32_t expected[SIM_LDS_WORDS];
   memcpy(expected, sim.lds, sizeof(expected));

   for (unsigned full = 0; full <= 1; ++full) {
      if (full)
         input.shared_size = LCO_ABI_COMPUTE_LDS_BYTES;
      lco_alloc_accounting(true);
      for (unsigned nth = 1; ; ++nth) {
         struct lco_program program;
         expect(lco_program_clone(&input, &program), "clone the mask-pressure input");
         char error[192] = {0};
         const size_t before = lco_alloc_failure_count();
         if (!full)
            lco_alloc_fail_after(nth);
         bool changed = false;
         bool ok = lco_ir_spill_lane_masks(&program, 4, input.local_size[0], true,
                                           &changed, error, sizeof(error));
         lco_alloc_fail_after(0);
         const bool injected = lco_alloc_failure_count() != before;
         if (ok) {
            expect(program.failure == LCO_FAILURE_NONE &&
                      sim_run(&program, &sim, SIM_IR, UINT32_MAX, 0, 0) && sim.ran &&
                      !memcmp(sim.lds, expected, input.shared_size),
                   "a successful spill preserves every lane and has no pending failure");
         } else {
            if (!injected || program.failure != LCO_FAILURE_OUT_OF_MEMORY)
               fprintf(stderr, "mask spill, allocation %u, full LDS %u: %s (reason %u)\n",
                       nth, full, error, program.failure);
            expect(injected && program.failure == LCO_FAILURE_OUT_OF_MEMORY,
                   "report the failed allocation to the caller");
         }
         lco_program_finish(&program);
         expect(!lco_alloc_live_blocks(), "release the failed mask spill");
         if (!injected)
            break;
      }
      lco_alloc_accounting(false);
   }
   lco_program_finish(&input);
}

/* The same differential check for a lane-mask spill whose slot lifetimes cross a
 * back edge.
 *
 * The body redefines and reuses all twelve masks every iteration, so a slot the
 * spiller reuses for a second mask has to be ordered against the iteration that
 * stored the first one: the failing symptom is a mask from the previous round
 * gating the current branch.  The sink accumulates twelve times per iteration,
 * which is the stop condition both runs share. */
static void
test_ir_spill_lane_masks_preserve_loop_results(void)
{
   enum { AVAILABLE = 9, LOCAL_SIZE = 512, ROUNDS = 3 };
   static struct sim_state *sim = NULL;
   static struct sim_state *spilled_sim = NULL;
   if (!sim)
      sim = calloc(1, sizeof(*sim));
   if (!spilled_sim)
      spilled_sim = calloc(1, sizeof(*spilled_sim));
   expect(sim != NULL && spilled_sim != NULL,
          "allocate the lane-mask loop simulators");

   struct lco_program program;
   (void)build_lane_mask_pressure(&program, true);
   /* The loop never leaves through its exit, so the two runs are stopped by the
    * fixture's own output stores: one per round in the source IR and after the
    * rewrite alike, because the spill's stores go to the region past it. */
   expect(sim_run(&program, sim, SIM_IR, UINT32_MAX, 0, ROUNDS) && sim->ran,
          "the unspilled lane-mask loop runs its rounds");
   uint32_t expected[SIM_LANES];
   memcpy(expected, sim->lds, sizeof(expected));
   /* The body re-initialises the sink every round, so the stored word is one
    * round's accumulation; the rounds still matter, because the stop point is
    * the third of three stores and the masks are redefined and re-saved in
    * every one of them. */
   for (unsigned lane = 0; lane < SIM_LANES; ++lane)
      expect(expected[lane] == (uint32_t)(12 - (int)lane),
             "a round accumulates one per mask the lane is inside");
   lco_program_finish(&program);

   (void)build_lane_mask_pressure(&program, true);
   bool changed = false;
   char error[192] = {0};
   expect(lco_ir_spill_lane_masks(&program, AVAILABLE, LOCAL_SIZE, false, &changed,
                                  error, sizeof(error)) &&
             changed,
          error[0] ? error : "the looping lane masks are spilled into LDS");
   expect(sim_run(&program, spilled_sim, SIM_IR, UINT32_MAX, 0, ROUNDS) &&
             spilled_sim->ran,
          "the spilled lane-mask loop runs its rounds");
   for (unsigned lane = 0; lane < SIM_LANES; ++lane)
      expect(spilled_sim->lds[lane] == expected[lane],
             "the spilled lane masks keep every lane's bits across the back edge");
   lco_program_finish(&program);
}

/* A mask-gated instruction, with the gating mask spilled to LDS.
 *
 * The spill's rewrite of a *gated* use goes through its own path
 * (lco_ir_spill_reload_uses, the domain_hit case): rebuilding the mask into a
 * temporary would leave the instruction selecting the old predicate slot, so the
 * reload has to write the slot the instruction's domain names.  Get that wrong
 * and the instruction runs under a stale mask - which is not a wrong number but
 * a wrong set of active lanes, and the mask spill's own comment records that
 * reading a mask outside its region "returns an empty mask and whole divergent
 * arms are skipped".
 *
 * The fixture writes one value under the gate and leaves a sentinel everywhere
 * else, so the two arms are distinguishable per lane: lanes inside the mask hold
 * 100 + lane, the rest hold 7. */
static void
build_gated_pressure(struct lco_program *program, unsigned masks_wanted)
{
   enum { MASKS = 12, LOCAL_SIZE = 512, SHARED = 2048 };
   lco_program_init(program, MESA_SHADER_COMPUTE);
   program->local_size[0] = LOCAL_SIZE;
   program->shared_size = SHARED;
   program->uses_shared = true;
   struct lco_block *block = lco_program_create_block(program);
   struct lco_builder builder = lco_builder_init(program, block);
   struct lco_index masks[MASKS];
   bool built = true;
   for (unsigned i = 0; i < MASKS && built; ++i) {
      masks[i] = lco_temp(program, LCO_REG_LANE_MASK);
      built = lco_build_v_cmp_lt_u32(&builder, masks[i],
                                     lco_fixed(LCO_REG_VGPR, 0),
                                     lco_constant(i + 1));
   }
   /* The gated write: every lane starts at 7, and the lanes the mask selects
    * take 100 + lane instead. */
   const struct lco_index gated = lco_temp(program, LCO_REG_VGPR);
   built = built && lco_build_v_mov_imm_b32(&builder, gated, lco_constant(7));
   if (built) {
      struct lco_instr *instr = lco_build_v_add_imm_u32(
         &builder, gated, lco_fixed(LCO_REG_VGPR, 0), lco_constant(100));
      built = instr != NULL;
      if (built) {
         /* Gated by masks[0] as a *value*: pj2 is where the allocator will put
          * it, and the model reads the value. */
         instr->gate = masks[0];
      }
   }
   /* Keep every mask live past the gate, so the spiller has to choose. */
   const struct lco_index sink = lco_temp(program, LCO_REG_VGPR);
   built = built && lco_build_v_mov_imm_b32(&builder, sink, lco_constant(0));
   for (unsigned i = 0; i < MASKS && built; ++i) {
      const struct lco_index bit = lco_temp(program, LCO_REG_VGPR);
      const struct lco_index carry = lco_temp(program, LCO_REG_LANE_MASK);
      built = lco_build_v_select_b32(&builder, bit, lco_constant(1),
                                     lco_constant(0), masks[i]) &&
              lco_build_v_add_u32(&builder, sink, carry, sink, bit);
   }
   const struct lco_index address = lco_temp(program, LCO_REG_VGPR);
   built = built &&
           lco_build_v_mov_b32(&builder, address,
                               lco_fixed(LCO_REG_VGPR, 0)) &&
           lco_build_v_sll_b32(&builder, address, address, lco_constant(2)) &&
           /* The gated value in word 0 and the mask sum past it. */
           lco_build_store_sm_b32(&builder, gated, address) &&
           lco_build_v_add_imm_u32(&builder, address, address,
                                   lco_constant(64)) &&
           lco_build_store_sm_b32(&builder, sink, address) &&
           lco_build_exit(&builder);
   expect(built, "build the gated-mask fixture");
   (void)masks_wanted;
}

/* Under a preserve-excluded-lanes execution model the first definition can
 * still supply the final store. The optimization must also preserve the
 * predicate when its only consumer is the execution domain. */
static void
test_dce_lane_updates(void)
{
   for (unsigned legacy = 0; legacy <= 1; ++legacy) {
      for (unsigned split = 0; split <= 1; ++split) {
         struct lco_program program;
         lco_program_init(&program, MESA_SHADER_COMPUTE);
         program.local_size[0] = SIM_LANES;
         program.shared_size = SIM_LANES * sizeof(uint32_t);
         program.uses_shared = true;
         struct lco_block *entry = lco_program_create_block(&program);
         struct lco_builder b = lco_builder_init(&program, entry);
         const struct lco_index lane = lco_fixed(LCO_REG_VGPR, 0);
         const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
         const struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
         const struct lco_index address = lco_temp(&program, LCO_REG_VGPR);
         expect(lco_build_v_add_imm_u32(&b, value, lane, lco_constant(1)),
                "initialize every lane");
         if (split) {
            struct lco_block *body = lco_program_create_block(&program);
            expect(lco_build_b(&b, lco_constant(body->index)), "reach the masked update");
            b = lco_builder_init(&program, body);
         }
         expect(lco_build_v_cmp_lt_u32(&b, mask, lane, lco_constant(1)),
                "select the first lane");
         struct lco_instr *update = lco_build_v_mov_imm_b32(&b, value, lco_constant(99));
         expect(update, "write the selected result");
         update->gate = mask;

         expect(lco_build_v_sll_b32(&b, address, lane, lco_constant(2)) &&
                   lco_build_store_sm_b32(&b, value, address) && lco_build_exit(&b),
                "store each lane at its own address");

         struct sim_state sim;
         expect(sim_run(&program, &sim, SIM_IR, UINT32_MAX, 0, 0) && sim.ran,
                "execute the original shader");
         for (unsigned i = 0; i < SIM_LANES; ++i)
            expect(sim.lds[i] == (i == 0 ? 99 : i + 1),
                   "initialize the original lane results");

         expect(legacy ? lco_dce_program(&program) : lco_dce_liveness_program(&program),
                "eliminate unused definitions");
         expect(sim_run(&program, &sim, SIM_IR, UINT32_MAX, 0, 0) && sim.ran,
                "execute the optimized shader");
         for (unsigned i = 0; i < SIM_LANES; ++i)
            expect(sim.lds[i] == (i == 0 ? 99 : i + 1),
                   "preserve both the selected update and other lanes' incoming values");
         lco_program_finish(&program);
      }
   }
}

/* The differential half of the gated shape. */
static void
test_ir_spill_preserves_gated_results(void)
{
   enum { AVAILABLE = 9, LOCAL_SIZE = 512 };
   static struct sim_state *sim = NULL;
   static struct sim_state *spilled_sim = NULL;
   if (!sim)
      sim = calloc(1, sizeof(*sim));
   if (!spilled_sim)
      spilled_sim = calloc(1, sizeof(*spilled_sim));
   expect(sim != NULL && spilled_sim != NULL,
          "allocate the gated-mask simulators");

   struct lco_program program;
   build_gated_pressure(&program, 12);
   expect(sim_run(&program, sim, SIM_IR, UINT32_MAX, 0, 0) && sim->ran,
          "the unspilled gated fixture runs to its exit");
   uint32_t expected[SIM_LANES];
   memcpy(expected, sim->lds, sizeof(expected));
   /* Non-vacuous: masks[0] compares against 1, so only lane 0 is inside the
    * gate and every other lane keeps the sentinel.  One lane is the sharpest
    * case - a mask that comes back all-ones or all-zeros moves exactly this
    * word. */
   expect(expected[0] == 100u,
          "the lane inside the gate takes the gated value");
   for (unsigned lane = 1; lane < SIM_LANES; ++lane)
      expect(expected[lane] == 7u,
             "the lanes outside the gate keep the sentinel");
   lco_program_finish(&program);

   build_gated_pressure(&program, 12);
   bool changed = false;
   char error[192] = {0};
   expect(lco_ir_spill_lane_masks(&program, AVAILABLE, LOCAL_SIZE, false, &changed,
                                  error, sizeof(error)) &&
             changed,
          error[0] ? error : "the gating masks are spilled into LDS");
   expect(sim_run(&program, spilled_sim, SIM_IR, UINT32_MAX, 0, 0) && spilled_sim->ran,
          "the spilled gated fixture runs to its exit");
   for (unsigned lane = 0; lane < SIM_LANES; ++lane)
      expect(spilled_sim->lds[lane] == expected[lane],
             "the spilled gating mask still selects the same lanes");
   lco_program_finish(&program);
}


/* The retry rounds, not one spill call, are what rescue a refused allocation.
 *
 * LCO_IR_SPILL_FORCE pins how many values one round parks, which is exactly the
 * "the round stopped short" case the retry exists for.  The test proves both
 * halves: one forced round on its own leaves the allocation refused, and the
 * compiler's rounds still reach a binary. */
static void
test_ir_spill_retry_rounds_rescue_the_allocation(void)
{
   enum { FORCED = 8, VALUES = 300 };
   char error[192] = {0};
   bool changed = false;
   /* Both halves run with the same cap, so the only difference between them is
    * the retry loop. */
   char force[16];
   snprintf(force, sizeof(force), "%d", FORCED);
   setenv("LCO_IR_SPILL_FORCE", force, 1);
   /* Exercise the outer retry alone. Direct assignment can also park
    * conflicts internally and would otherwise run several more batches. */
   setenv("LCO_RA_SPILL_ROUNDS", "0", 1);
   struct lco_program alone;
   build_single_block_pressure(&alone, VALUES);
   alone.local_size[0] = 32;
   expect(lco_ir_spill_program(&alone, 8, 32, UINT32_MAX, UINT32_MAX, 0, 0,
                               &changed, error, sizeof(error)) &&
             changed,
          "one forced round runs");
   unsigned sgprs = 0, vgprs = 0;
   expect(!lco_assign_registers(&alone, &sgprs, &vgprs, error, sizeof(error)),
          "one forced round on its own leaves the allocation refused");
   lco_program_finish(&alone);

   const struct lco_compile_options options = {
      .test_options = &(const struct lco_test_options){
         .disable_optimize = true,
      },
      .validate_ir = true,
   };
   struct lco_program program;
   build_single_block_pressure(&program, VALUES);
   program.local_size[0] = 32;
   struct lco_binary binary = {0};
   /* WP-10: this case pins the *reach* of the retry loop, not its production
    * default.  LCO_IR_SPILL_FORCE above caps every round at eight parked
    * values, so 300 live values need dozens of rounds - far more than the
    * driver-facing default of 4 attempts (lco_flags.c), which exists to bound
    * pipeline-creation time and is exercised by every other case here.  Set the
    * bound this shape actually needs, then clear it again so the rest of the
    * suite runs with the production default. */
   setenv("LCO_RA_RETRY_ATTEMPTS", "64", 1);
   const enum lco_status status =
      lco_compile_program(&program, &options, &binary);
   unsetenv("LCO_RA_RETRY_ATTEMPTS");
   unsetenv("LCO_RA_SPILL_ROUNDS");
   unsetenv("LCO_IR_SPILL_FORCE");
   expect(status == LCO_SUCCESS,
          "the compiler's retry rounds reach a binary from a round that stopped short");
   check_pressure_sum(&program, VALUES, SIM_ALLOCATED);
   lco_binary_finish(&binary);
   lco_program_finish(&program);
}

/* Drive the mask carrier's retry rounds.
 *
 * The retry (lco_compile.c "mask-retry[%u]") runs only when the allocator refused
 * for *scalar pressure*, so the fixture has to fill the scalar file with both
 * channels at once: enough lane masks that the mask spill has work to do, plus
 * enough ordinary scalars that the file is genuinely short.  A program with only
 * masks compiles on the first attempt (48 of them do) - that shape never reaches
 * the loop.
 */
static void
build_scalar_pressure_with_masks(struct lco_program *program, unsigned masks,
                                 unsigned scalars)
{
   enum { LOCAL_SIZE = 512, SHARED = 2048 };
   lco_program_init(program, MESA_SHADER_COMPUTE);
   program->local_size[0] = LOCAL_SIZE;
   program->shared_size = SHARED;
   program->uses_shared = true;
   struct lco_block *block = lco_program_create_block(program);
   struct lco_builder builder = lco_builder_init(program, block);
   struct lco_index *mask_list = calloc(masks ? masks : 1, sizeof(*mask_list));
   struct lco_index *scalar_list =
      calloc(scalars ? scalars : 1, sizeof(*scalar_list));
   expect(mask_list != NULL && scalar_list != NULL,
          "allocate the mask pressure fixture");
   /* The scalars are defined first so that the pressure peak - which is where the
    * masks have all piled up - has both channels live.  Defining the masks first
    * puts the peak inside the mask run, where no scalar is live yet and the
    * demotion channel reports "nothing left to park". */
   bool built = true;
   for (unsigned i = 0; i < scalars && built; ++i) {
      scalar_list[i] = lco_temp(program, LCO_REG_SGPR);
      built = lco_build_s_mov_imm_b32(&builder, scalar_list[i], lco_constant(i + 1));
   }
   struct lco_index far[4];
   for (unsigned i = 0; i < 4 && built; ++i) {
      far[i] = lco_temp(program, LCO_REG_SGPR);
      built = lco_build_s_mov_imm_b32(&builder, far[i], lco_constant(i + 10));
   }
   for (unsigned i = 0; i < masks && built; ++i) {
      mask_list[i] = lco_temp(program, LCO_REG_LANE_MASK);
      built = lco_build_v_cmp_imm_lt_u32(&builder, mask_list[i],
                                     lco_fixed(LCO_REG_VGPR, 0),
                                     lco_constant(i + 1));
   }
   /* Read every value once, at the end, so all of them are live together. */
   const struct lco_index sink = lco_temp(program, LCO_REG_VGPR);
   built = built && lco_build_v_mov_imm_b32(&builder, sink, lco_constant(0));
   for (unsigned i = 0; i < masks && built; ++i) {
      const struct lco_index bit = lco_temp(program, LCO_REG_VGPR);
      const struct lco_index carry = lco_temp(program, LCO_REG_LANE_MASK);
      built = lco_build_v_select_b32(&builder, bit, lco_constant(1),
                                     lco_constant(0), mask_list[i]) &&
              lco_build_v_add_u32(&builder, sink, carry, sink, bit);
   }
   struct lco_index scalar_acc = lco_temp(program, LCO_REG_SGPR);
   built = built && lco_build_s_add_i32(&builder, scalar_acc, scalar_list[0],
                                        scalar_list[1]);
   for (unsigned i = 2; i < scalars && built; ++i) {
      const struct lco_index next = lco_temp(program, LCO_REG_SGPR);
      built = lco_build_s_add_i32(&builder, next, scalar_acc, scalar_list[i]);
      scalar_acc = next;
   }
   /* Four scalars defined at the top and read only here: long spans that the
    * demotion channel can park, which is what a one-slot demand needs. */
   for (unsigned i = 0; i < 4 && built; ++i)
      built = lco_build_s_add_i32(&builder, scalar_acc, scalar_acc, far[i]);
   /* The two channels are consumed separately: the scalar chain ends in a scalar
    * register (that is how the allocator sees the pressure) and the mask
    * reduction is stored through LDS. */
   built = built && lco_build_s_add_i32(&builder, lco_fixed(LCO_REG_SGPR, 30),
                                        scalar_acc, scalar_list[0]);
   const struct lco_index address = lco_temp(program, LCO_REG_VGPR);
   built = built &&
           lco_build_v_mov_b32(&builder, address,
                               lco_fixed(LCO_REG_VGPR, 0)) &&
           lco_build_v_sll_b32(&builder, address, address, lco_constant(2)) &&
           lco_build_store_sm_b32(&builder, sink, address) &&
           lco_build_exit(&builder);
   expect(built, "build the mask pressure fixture");
   free(mask_list);
   free(scalar_list);
}

/* Masks and scalars together still reach a binary. */
static void
test_ir_spill_mask_retry_rounds_reach_a_binary(void)
{
   const struct lco_compile_options options = {
      .test_options = &(const struct lco_test_options){
         .disable_optimize = true,
      },
      .validate_ir = true,
   };
   struct lco_program program;
   build_scalar_pressure_with_masks(&program, 40, 80);
   struct lco_binary binary = {0};
   const enum lco_status status =
      lco_compile_program(&program, &options, &binary);
   expect(status == LCO_SUCCESS && binary.code_size && binary.code, binary.error);
   lco_binary_finish(&binary);
   lco_program_finish(&program);
}

/* Print a fuzz program's blocks.  Used through LCO_FUZZ_DUMP so a failing seed
 * can be read without a debugger: the operands are temps, not registers, which
 * is what makes a store/reload mismatch visible. */
static void
fuzz_dump(const struct lco_program *program, const char *label, uint32_t seed)
{
   if (!getenv("LCO_FUZZ_DUMP"))
      return;
   fprintf(stderr, "== %s seed=%u\n", label, seed);
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *blk = program->blocks[b];
      fprintf(stderr, "  BB%zu:\n", b);
      for (size_t i = 0; i < blk->instruction_count; ++i) {
         const struct lco_instr *in = blk->instructions[i];
         fprintf(stderr, "   %3zu: %-22s", i, lco_opcode_infos[in->opcode].name);
         for (unsigned d = 0; d < in->num_defs; ++d)
            fprintf(stderr, " t%u", in->defs[d].value);
         fprintf(stderr, " =");
         for (unsigned s = 0; s < in->num_srcs; ++s)
            fprintf(stderr, " %s%u", in->srcs[s].kind == LCO_INDEX_TEMP ? "t" : "f",
                    in->srcs[s].value);
         fprintf(stderr, "\n");
      }
   }
}

/* A deterministic generator for the spill's differential fuzz.
 *
 * The fixtures elsewhere pin one shape each.  This one walks a seed through a
 * small instruction pool instead, so a rewrite that is wrong for a combination
 * nobody thought to write down shows up as a wrong LDS word rather than on a
 * device that is out of service.  The seed is part of the test name and of every
 * failure message, so a failure is a reproducer.
 */
struct fuzz_rng {
   uint32_t state;
};

static uint32_t
fuzz_lcg(struct fuzz_rng *rng, uint32_t bound)
{
   rng->state = rng->state * 1664525u + 1013904223u;
   return bound ? (rng->state >> 16) % bound : 0;
}

/* Build one program.  Straight line, a handful of live values, a few LDS words
 * written at the end so there is something to compare. */
static bool
build_fuzz_program(struct lco_program *program, uint32_t seed,
                   unsigned values)
{
   struct fuzz_rng rng = {.state = seed * 2654435761u + 1u};
   lco_program_init(program, MESA_SHADER_COMPUTE);
   program->local_size[0] = SIM_LANES;
   struct lco_block *block = lco_program_create_block(program);
   struct lco_builder builder = lco_builder_init(program, block);
   struct lco_index pool[24];
   if (values > ARRAY_SIZE(pool))
      values = ARRAY_SIZE(pool);
   bool built = true;
   for (unsigned i = 0; i < values && built; ++i) {
      pool[i] = lco_temp(program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&builder, pool[i],
                                      lco_constant(fuzz_lcg(&rng, 1000) + 1));
   }
   /* A few operations, each reading two live values and writing a third: this is
    * the shape that exercises reload placement and the group rules. */
   const unsigned ops = 3 + fuzz_lcg(&rng, 6);
   for (unsigned o = 0; o < ops && built; ++o) {
      const unsigned dst = fuzz_lcg(&rng, values);
      const unsigned a = fuzz_lcg(&rng, values);
      const unsigned b = fuzz_lcg(&rng, values);
      switch (fuzz_lcg(&rng, 5)) {
      case 0: {
         const struct lco_index carry =
            lco_temp(program, LCO_REG_LANE_MASK);
         built = lco_build_v_add_u32(&builder, pool[dst], carry, pool[a],
                                     pool[b]);
         break;
      }
      case 1: {
         const struct lco_index mul = lco_temp(program, LCO_REG_VGPR);
         built = lco_build_v_mul_f32(&builder, mul, pool[a], pool[b]);
         if (built)
            built = lco_build_v_add_f32(&builder, pool[dst], pool[dst], mul);
         break;
      }
      case 2:
         built = lco_build_v_sll_b32(&builder, pool[dst], pool[a],
                                     lco_constant(1 + fuzz_lcg(&rng, 4)));
         break;
      case 3: {
         const struct lco_index mask =
            lco_temp(program, LCO_REG_LANE_MASK);
         built = lco_build_v_cmp_lt_u32(&builder, mask, pool[a],
                                        lco_constant(1 + fuzz_lcg(&rng, 64)));
         if (built)
            built = lco_build_v_select_b32(&builder, pool[dst], pool[a],
                                           pool[b], mask);
         break;
      }
      default:
         built = lco_build_v_add_imm_u32(&builder, pool[dst], pool[a],
                                         lco_constant(1 + fuzz_lcg(&rng, 32)));
         break;
      }
   }
   for (unsigned o = 0; o < 2 && built; ++o) {
      const struct lco_index mask2 = lco_temp(program, LCO_REG_LANE_MASK);
      built = lco_build_v_cmp_lt_u32(&builder, mask2,
                                     pool[fuzz_lcg(&rng, values)],
                                     lco_constant(1 + fuzz_lcg(&rng, 64)));
   }
   /* The program uses LDS for its own output, so it has to declare it: the spill
    * places its slots after program->shared_size, and a program that writes LDS
    * without declaring it hands the spill the very words it later compares
    * (measured: seed 3 read t4's value where t7 belonged, because the slot and
    * the program's own store shared one address). */
   /* Store every value once, at a distinct word: the whole pool is compared. */
   const unsigned dest_word = 8u + fuzz_lcg(&rng, 8) * values;
   /* Aligned like a driver allocation: the spill lays its region out at the top
    * of the shader's shared window, and an unaligned window let the region start
    * *inside* the program's own words (measured: window 92 B, region base 80 B,
    * so the slot overwrote the word the program had just written). */
   /* Every lane gets its own range of words: with a per-lane offset of four bytes,
    * lane 1 writes the words lane 0 compares, and the answer depends on which
    * lane wrote last (measured: diamond seed 9 read 76 where 429 belonged). */
   program->shared_size = ((dest_word + 16u * SIM_LANES) * 4u + 127u) & ~127u;
   /* What makes the comparison meaningful: every lane writes its own words, and
    * all of them are inside the declared window.  Both were wrong once and the
    * spill got the blame (WORKLOG 2026-11-07). */
   expect(values <= 16u, "the fixture gives every lane a word of its own");
   expect((dest_word + 16u * SIM_LANES) * 4u <= program->shared_size,
          "the fixture writes inside the window it declares");
   program->uses_shared = true;
   const struct lco_index address = lco_temp(program, LCO_REG_VGPR);
   built = built &&
           lco_build_v_mov_b32(&builder, address, lco_fixed(LCO_REG_VGPR, 0)) &&
           lco_build_v_sll_b32(&builder, address, address,
                               lco_constant(6)) &&  /* 64 B = 16 words per lane */
           lco_build_v_add_imm_u32(&builder, address, address,
                                   lco_constant(dest_word * 4u));
   for (unsigned i = 0; i < values && built; ++i) {
      const struct lco_index here = lco_temp(program, LCO_REG_VGPR);
      built = lco_build_v_add_imm_u32(&builder, here, address,
                                      lco_constant(i * 4u)) &&
              lco_build_store_sm_b32(&builder, pool[i], here);
   }
   built = built && lco_build_exit(&builder);
   return built;
}

/* The spill's region may never start inside the shader's own shared window.
 *
 * A shader that uses LDS and leaves no room for a region must be refused, not
 * given slots that overlap its own words: the fuzz found the overlap case
 * (window 92 B, region base 80 B) through a wrong result, which is the worst way
 * to find it. */
static void
test_ir_spill_never_places_its_region_inside_the_shader_window(void)
{
   enum { VALUES = 40 };
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   program.local_size[0] = 32;
   /* Nearly the whole window is the shader's own: a region cannot fit. */
   program.shared_size = LCO_ABI_COMPUTE_LDS_BYTES - 8u;
   program.uses_shared = true;
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   struct lco_index *list = calloc(VALUES, sizeof(*list));
   expect(list != NULL, "allocate the window fixture");
   bool built = true;
   for (unsigned i = 0; i < VALUES && built; ++i) {
      list[i] = lco_temp(&program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&builder, list[i], lco_constant(i + 1));
   }
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   built = built && lco_build_v_mov_imm_b32(&builder, sink, lco_constant(0));
   for (unsigned i = 0; i < VALUES && built; ++i)
      built = lco_build_v_add_f32(&builder, sink, list[i], sink);
   const struct lco_index address = lco_temp(&program, LCO_REG_VGPR);
   built = built &&
           lco_build_v_mov_b32(&builder, address, lco_fixed(LCO_REG_VGPR, 0)) &&
           lco_build_v_sll_b32(&builder, address, address, lco_constant(2)) &&
           lco_build_store_sm_b32(&builder, sink, address) &&
           lco_build_exit(&builder);
   expect(built, "build the window fixture");
   free(list);

   /* A single spill word for each of 32 lanes needs 128 bytes.
    * Grow only the user's allocation by one word for the refusal. */
   for (unsigned extra = 0; extra <= 4; extra += 4) {
      struct lco_program trial;
      expect(lco_program_clone(&program, &trial), "clone the same spill request");
      const unsigned base = LCO_ABI_COMPUTE_LDS_BYTES - 32u * sizeof(uint32_t);
      trial.shared_size = base + extra;
      bool parked = false;
      char message[192] = {0};
      const bool fits = lco_ir_spill_program(&trial, LCO_ABI_COMPUTE_VGPR_COUNT - VALUES, 32,
                                             UINT32_MAX, UINT32_MAX, 1, 0,
                                             &parked, message, sizeof(message));
      if (!extra) {
         expect(fits && parked && trial.shared_size == LCO_ABI_COMPUTE_LDS_BYTES &&
                trial.spill_prologue.lds_base[LCO_REG_VGPR] == base,
                "one slot occupies the final 128 bytes of the launch");
         unsigned accesses = 0;
         for (size_t i = 0; i < trial.blocks[0]->instruction_count; ++i) {
            const struct lco_instr *instr = trial.blocks[0]->instructions[i];
            if (instr->is_spill_access) {
               expect(instr->lds_offset == base && instr->lds_bytes == 128,
                      "the pending access covers every invocation in the allocated slot");
               ++accesses;
            }
         }
         expect(accesses >= 2, "check both store and reload bounds");
      } else {
         expect(!fits && !parked && trial.failure == LCO_FAILURE_SPILL_LDS_CAPACITY &&
                trial.shared_size == base + extra, "one more application word excludes the slot");
      }
      lco_program_finish(&trial);
   }

   bool changed = false;
   char error[192] = {0};
   const bool ok = lco_ir_spill_program(&program, 8, 32, UINT32_MAX, UINT32_MAX, 0,
                                        0, &changed, error, sizeof(error));
   /* Either it failed closed or it parked nothing; what it must not do is park
    * into the window the shader already wrote. */
   if (ok && changed) {
      for (size_t b = 0; b < program.block_count; ++b) {
         const struct lco_block *blk = program.blocks[b];
         for (size_t i = 0; i < blk->instruction_count; ++i) {
            const struct lco_instr *in = blk->instructions[i];
            if (!in->is_spill_access || in->opcode != LCO_OPCODE_STORE_SM_B32)
               continue;
            expect(false,
                   "a spill store never lands inside the shader's own window");
         }
      }
   }
   lco_program_finish(&program);
}

/* The same pool, but through a diamond: the values are defined before the
 * branch and read after the merge, so the spill has to prove the store dominates
 * both paths (lco_ir_spill_multi_def_reason's must-defined case) and the reload
 * in the merge block reads what one of two paths wrote. */
static bool
build_fuzz_diamond_program(struct lco_program *program, uint32_t seed,
                   unsigned values)
{
   struct fuzz_rng rng = {.state = seed * 40503u + 7u};
   lco_program_init(program, MESA_SHADER_COMPUTE);
   program->local_size[0] = SIM_LANES;
   struct lco_block *entry = lco_program_create_block(program);
   struct lco_block *left = lco_program_create_block(program);
   struct lco_block *right = lco_program_create_block(program);
   struct lco_block *join = lco_program_create_block(program);
   struct lco_builder be = lco_builder_init(program, entry);
   struct lco_index pool[16];
   if (values > ARRAY_SIZE(pool))
      values = ARRAY_SIZE(pool);
   bool built = true;
   for (unsigned i = 0; i < values && built; ++i) {
      pool[i] = lco_temp(program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&be, pool[i],
                                      lco_constant(fuzz_lcg(&rng, 500) + 1));
   }
   const struct lco_index flag = lco_temp(program, LCO_REG_SGPR);
   built = built &&
           lco_build_s_mov_b32(&be, flag, lco_constant(1)) &&
           lco_build_cb(&be, flag, lco_constant(1));
   const unsigned ops = 2 + fuzz_lcg(&rng, 3);
   struct lco_builder bl = lco_builder_init(program, left);
   for (unsigned o = 0; o < ops && built; ++o) {
      const unsigned dst = fuzz_lcg(&rng, values);
      const unsigned a = fuzz_lcg(&rng, values);
      built = lco_build_v_add_imm_u32(&bl, pool[dst], pool[a],
                                      lco_constant(1 + fuzz_lcg(&rng, 16)));
   }
   built = built && lco_build_b(&bl, lco_constant(3));
   struct lco_builder br = lco_builder_init(program, right);
   for (unsigned o = 0; o < ops && built; ++o) {
      const unsigned dst = fuzz_lcg(&rng, values);
      const unsigned a = fuzz_lcg(&rng, values);
      built = lco_build_v_add_imm_u32(&br, pool[dst], pool[a],
                                      lco_constant(1 + fuzz_lcg(&rng, 16)));
   }
   built = built && lco_build_b(&br, lco_constant(3));
   struct lco_builder bj = lco_builder_init(program, join);
   const unsigned dest_word = 8u + fuzz_lcg(&rng, 4) * values;
   /* Every lane gets its own range of words: with a per-lane offset of four bytes,
    * lane 1 writes the words lane 0 compares, and the answer depends on which
    * lane wrote last (measured: diamond seed 9 read 76 where 429 belonged). */
   program->shared_size = ((dest_word + 16u * SIM_LANES) * 4u + 127u) & ~127u;
   /* What makes the comparison meaningful: every lane writes its own words, and
    * all of them are inside the declared window.  Both were wrong once and the
    * spill got the blame (WORKLOG 2026-11-07). */
   expect(values <= 16u, "the fixture gives every lane a word of its own");
   expect((dest_word + 16u * SIM_LANES) * 4u <= program->shared_size,
          "the fixture writes inside the window it declares");
   program->uses_shared = true;
   const struct lco_index address = lco_temp(program, LCO_REG_VGPR);
   built = built &&
           lco_build_v_mov_b32(&bj, address, lco_fixed(LCO_REG_VGPR, 0)) &&
           lco_build_v_sll_b32(&bj, address, address, lco_constant(2)) &&
           lco_build_v_add_imm_u32(&bj, address, address,
                                   lco_constant(dest_word * 4u));
   for (unsigned i = 0; i < values && built; ++i) {
      const struct lco_index here = lco_temp(program, LCO_REG_VGPR);
      built = lco_build_v_add_imm_u32(&bj, here, address,
                                      lco_constant(i * 4u)) &&
              lco_build_store_sm_b32(&bj, pool[i], here);
   }
   built = built && lco_build_exit(&bj);
   return built;
}

/* The same pool through a loop: the back edge makes every value the header reads
 * loop-carried, which is the shape that produces wrapped live ranges and the
 * spill's victim_wraps path.  The loop body runs once (czb with a non-zero
 * condition falls through), so the simulator can replay it, while the CFG keeps
 * the back edge the analysis cares about. */
static bool
build_fuzz_loop_program(struct lco_program *program, uint32_t seed,
                   unsigned values)
{
   struct fuzz_rng rng = {.state = seed * 2246822519u + 3u};
   lco_program_init(program, MESA_SHADER_COMPUTE);
   program->local_size[0] = SIM_LANES;
   struct lco_block *entry = lco_program_create_block(program);
   struct lco_block *header = lco_program_create_block(program);
   struct lco_block *latch = lco_program_create_block(program);
   struct lco_block *exit_block = lco_program_create_block(program);
   struct lco_builder be = lco_builder_init(program, entry);
   struct lco_index pool[16];
   if (values > ARRAY_SIZE(pool))
      values = ARRAY_SIZE(pool);
   bool built = true;
   for (unsigned i = 0; i < values && built; ++i) {
      pool[i] = lco_temp(program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&be, pool[i],
                                      lco_constant(fuzz_lcg(&rng, 400) + 1));
   }
   built = built && lco_build_b(&be, lco_constant(1));
   struct lco_builder bh = lco_builder_init(program, header);
   const unsigned ops = 2 + fuzz_lcg(&rng, 3);
   for (unsigned o = 0; o < ops && built; ++o) {
      const unsigned dst = fuzz_lcg(&rng, values);
      const unsigned a = fuzz_lcg(&rng, values);
      /* Read first, write after, in the header itself: that is what makes the
       * value loop-carried and its live range wrap (the spill has a separate
       * path for it, victim_wraps).  Reading and writing in one instruction does
       * not wrap - the definition and the use are the same position. */
      const struct lco_index carry = lco_temp(program, LCO_REG_LANE_MASK);
      const struct lco_index step = lco_temp(program, LCO_REG_VGPR);
      built = lco_build_v_add_u32(&bh, step, carry, pool[a], pool[dst]) &&
              lco_build_v_add_imm_u32(&bh, pool[a], step,
                                      lco_constant(1 + fuzz_lcg(&rng, 16)));
   }
   built = built && lco_build_b(&bh, lco_constant(2));
   struct lco_builder bl = lco_builder_init(program, latch);
   const struct lco_index cond = lco_temp(program, LCO_REG_SGPR);
   built = built && lco_build_s_mov_b32(&bl, cond, lco_constant(1)) &&
           lco_build_czb(&bl, cond, lco_constant(1));
   struct lco_builder bx = lco_builder_init(program, exit_block);
   const unsigned dest_word = 8u + fuzz_lcg(&rng, 4) * values;
   program->shared_size = ((dest_word + 16u * SIM_LANES) * 4u + 127u) & ~127u;
   expect(values <= 16u, "the loop fixture gives every lane a word of its own");
   expect((dest_word + 16u * SIM_LANES) * 4u <= program->shared_size,
          "the loop fixture writes inside the window it declares");
   program->uses_shared = true;
   const struct lco_index address = lco_temp(program, LCO_REG_VGPR);
   built = built &&
           lco_build_v_mov_b32(&bx, address, lco_fixed(LCO_REG_VGPR, 0)) &&
           lco_build_v_sll_b32(&bx, address, address, lco_constant(6)) &&
           lco_build_v_add_imm_u32(&bx, address, address,
                                   lco_constant(dest_word * 4u));
   for (unsigned i = 0; i < values && built; ++i) {
      const struct lco_index here = lco_temp(program, LCO_REG_VGPR);
      built = lco_build_v_add_imm_u32(&bx, here, address,
                                      lco_constant(i * 4u)) &&
              lco_build_store_sm_b32(&bx, pool[i], here);
   }
   built = built && lco_build_exit(&bx);
   return built;
}

static void
check_spill_result(struct lco_program *program, const char *shape,
                   uint32_t seed, unsigned force)
{
   static struct sim_state plain, spilled;
   const size_t user_bytes = program->shared_size;
   expect(user_bytes <= sizeof(plain.lds), "user LDS fits the interpreter");
   memset(&plain, 0, sizeof(plain));
   memset(&spilled, 0, sizeof(spilled));
   for (size_t i = 0; i < user_bytes / sizeof(uint32_t); ++i)
      plain.lds[i] = spilled.lds[i] = ~((uint32_t)i + seed);

   expect(sim_execute(program, &plain, SIM_IR, UINT32_MAX, 0, 0) && plain.ran,
          "run the source program");
   char force_text[16];
   snprintf(force_text, sizeof(force_text), "%u", force);
   setenv("LCO_IR_SPILL_FORCE", force_text, 1);
   bool changed = false;
   char error[192] = {0};
   const bool ok = lco_ir_spill_program(program, 8, SIM_LANES, UINT32_MAX,
                                        UINT32_MAX, 0, 0, &changed, error, sizeof(error));
   unsetenv("LCO_IR_SPILL_FORCE");
   expect(ok, error);
   if (!sim_execute(program, &spilled, SIM_IR, UINT32_MAX, 0, 0) || !spilled.ran) {
      fprintf(stderr, "spill differential: %s seed %u force %u changed %d\n",
              shape, seed, force, changed);
      fuzz_dump(program, shape, seed);
      expect(false, "execute the rewritten program");
   }
   for (size_t i = 0; i < user_bytes / sizeof(uint32_t); ++i) {
      if (spilled.lds[i] != plain.lds[i]) {
         fprintf(stderr, "%s seed %u LDS[%zu]: expected %08x, got %08x\n",
                 shape, seed, i, plain.lds[i], spilled.lds[i]);
         expect(false, "spilling preserves every lane's output and surrounding user LDS");
      }
   }
}

static void
test_ir_spill_fuzz_matches_the_unspilled_program(void)
{
   for (unsigned seed = 1; seed <= 80; ++seed) {
      struct lco_program program;
      expect(build_fuzz_program(&program, seed, 6 + (seed % 4) * 3),
             "build the straight-line spill input");
      check_spill_result(&program, "straight", seed, 1 + seed % 5);
      lco_program_finish(&program);
   }
   for (unsigned seed = 1; seed <= 24; ++seed) {
      struct lco_program program;
      expect(build_fuzz_diamond_program(&program, seed, 4 + (seed % 4) * 2),
             "build the diamond spill input");
      check_spill_result(&program, "diamond", seed, 1 + seed % 4);
      lco_program_finish(&program);
   }
   for (unsigned seed = 1; seed <= 16; ++seed) {
      struct lco_program program;
      const unsigned values = 5 + (seed % 4) * 3;
      expect(build_fuzz_loop_program(&program, seed, values),
             "build the loop spill input");
      check_spill_result(&program, "loop", seed, values);
      lco_program_finish(&program);
   }
}

/* A two-way fan-out that merges again, with the pressure carried across it.
 *
 * The differential spill tests covered a straight line, a self-loop, a
 * straight-line chain of blocks and the allocated form, but none of them had a
 * *branch*: the shape every real compute shader has, and the one that makes the
 * spill reason about which block dominates which reader.  Two things are only
 * reachable here:
 *
 *   - a value defined on both arms (the post-phi-lowering shape) has to be
 *     parked on *every* path that reaches the merge, or one arm merges a value
 *     the slot never received;
 *   - a value defined before the fan-out has to survive it, so its store sits
 *     in the entry block and its reload in the merge.
 *
 * The merge reads the phi at both ends of its chain, so its live range spans
 * the whole block and the spiller has a reason to pick it. */
static void
build_fanout_pressure(struct lco_program *program, unsigned values,
                      uint32_t condition_value, struct lco_index *phi,
                      struct lco_index *sink)
{
   lco_program_init(program, MESA_SHADER_COMPUTE);
   program->local_size[0] = 32;
   struct lco_block *entry = lco_program_create_block(program);
   struct lco_block *left = lco_program_create_block(program);
   struct lco_block *right = lco_program_create_block(program);
   struct lco_block *merge = lco_program_create_block(program);
   const struct lco_index condition = lco_temp(program, LCO_REG_SGPR);
   struct lco_builder eb = lco_builder_init(program, entry);
   /* A non-zero condition falls through into the left arm, zero takes the czb
    * into the right one; the fixture is built both ways so each arm's own
    * reload path is executed at least once. */
   expect(lco_build_s_mov_b32(&eb, condition, lco_constant(condition_value)),
          "the fan-out fixture sets the branch condition");
   struct lco_index *list = calloc(values, sizeof(*list));
   expect(list != NULL, "allocate the fan-out value list");
   bool built = true;
   for (unsigned i = 0; i < values && built; ++i) {
      list[i] = lco_temp(program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&eb, list[i], lco_constant(i));
   }
   /* One terminator per block: the czb takes the right arm and the left arm is
    * its fall-through, which is why the blocks are created in this order. */
   built = built && lco_build_czb(&eb, condition, lco_constant(2));
   expect(built, "the fan-out fixture branches over its values");

   *phi = lco_temp(program, LCO_REG_VGPR);
   struct lco_builder lb = lco_builder_init(program, left);
   expect(lco_build_v_mov_b32(&lb, *phi, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_b(&lb, lco_constant(3)),
          "the left arm defines the first phi copy");
   struct lco_builder rb = lco_builder_init(program, right);
   expect(lco_build_v_add_imm_u32(&rb, *phi, lco_fixed(LCO_REG_VGPR, 0),
                                  lco_constant(1)) &&
             lco_build_b(&rb, lco_constant(3)),
          "the right arm defines the second one");

   struct lco_builder mb = lco_builder_init(program, merge);
   const struct lco_index address = lco_temp(program, LCO_REG_VGPR);
   *sink = lco_temp(program, LCO_REG_VGPR);
   built = lco_build_v_add_f32(&mb, *sink, *phi, lco_fixed(LCO_REG_VGPR, 0));
   for (unsigned i = 0; i < values && built; ++i)
      built = lco_build_v_add_f32(&mb, *sink, list[i], *sink);
   /* Read the phi again behind the whole chain: that is what makes its live
    * range span the merge block instead of ending at its first use. */
   built = built && lco_build_v_add_f32(&mb, *sink, *phi, *sink) &&
           lco_build_v_mov_b32(&mb, address, lco_fixed(LCO_REG_VGPR, 0)) &&
           lco_build_v_sll_b32(&mb, address, address, lco_constant(2)) &&
           lco_build_store_sm_b32(&mb, *sink, address) &&
           lco_build_exit(&mb);
   expect(built, "the merge accumulates every parked value");
   free(list);
}

/* The differential half of the fan-out shape. */
static void
test_ir_spill_preserves_fanout_results(void)
{
   enum { VALUES = 300 };
   static struct sim_state *sim = NULL;
   static struct sim_state *spilled_sim = NULL;
   if (!sim)
      sim = calloc(1, sizeof(*sim));
   if (!spilled_sim)
      spilled_sim = calloc(1, sizeof(*spilled_sim));
   expect(sim != NULL && spilled_sim != NULL,
          "allocate the fan-out simulators");

   /* Both arms: a non-zero condition falls through into the left one, zero
    * takes the czb into the right one. */
   for (unsigned variant = 0; variant < 2; ++variant) {
   const uint32_t condition = variant;
   struct lco_program program;
   struct lco_index phi, sink;
   build_fanout_pressure(&program, VALUES, condition, &phi, &sink);
   expect(sim_run(&program, sim, SIM_IR, UINT32_MAX, 0, 0) && sim->ran,
          "the unspilled fan-out fixture runs to its exit");
   uint32_t expected[SIM_LANES];
   memcpy(expected, sim->lds, sizeof(expected));
   /* Non-vacuous: the left arm copies v0 (the lane id) into the phi, so the
    * stored word is the lane id plus VALUES copies of it, i.e. (VALUES + 1) * L
    * - except that the merge adds the same value one more time. */
   expect(expected[1] != expected[0],
          "the fan-out fixture computes a per-lane result");
   lco_program_finish(&program);

   build_fanout_pressure(&program, VALUES, condition, &phi, &sink);
   bool changed = false;
   char error[192] = {0};
   expect(lco_ir_spill_program(&program, 8, 32, UINT32_MAX, UINT32_MAX, 0, 0,
                               &changed, error, sizeof(error)) &&
             changed,
          error[0] ? error : "the fan-out fixture is spilled");
   expect(sim_run(&program, spilled_sim, SIM_IR, UINT32_MAX, 0, 0) && spilled_sim->ran,
          "the spilled fan-out fixture runs to its exit");
   for (unsigned lane = 0; lane < SIM_LANES; ++lane)
      expect(spilled_sim->lds[lane] == expected[lane],
             "the spilled fan-out computes the same per-lane result");
   lco_program_finish(&program);
   }
}

/* P2-5①: the same differential check for a loop body.  The fixtures never leave
 * the loop (the header branches on s0, which stays zero), so both runs stop
 * after the sink has been accumulated 350 times: 300 values in the first
 * iteration and 50 into the second, which means the spilled program has to
 * reload across the back edge the values the previous iteration stored. */
static void
test_ir_spill_preserves_loop_results(void)
{
   enum { VALUES = 300, ACCUMULATIONS = 350 };
   static struct sim_state *sim = NULL;
   static struct sim_state *spilled_sim = NULL;
   if (!sim)
      sim = calloc(1, sizeof(*sim));
   if (!spilled_sim)
      spilled_sim = calloc(1, sizeof(*spilled_sim));
   expect(sim != NULL && spilled_sim != NULL, "allocate the loop simulators");

   struct lco_program program;
   build_loop_pressure(&program, VALUES);
   const struct lco_block *body = program.blocks[1];
   const struct lco_instr *accumulate = NULL;
   for (size_t i = 0; i < body->instruction_count; ++i) {
      const struct lco_instr *instr = body->instructions[i];
      if (instr->opcode == LCO_OPCODE_V_ADD_F32)
         accumulate = instr;
   }
   expect(accumulate != NULL && accumulate->num_defs == 1,
          "the loop body accumulates into the sink");
   const struct lco_index sink = accumulate->defs[0];
   expect(sim_run(&program, sim, SIM_IR, sink.value, ACCUMULATIONS, 0) && sim->ran,
          "the unspilled loop runs its accumulations");
   uint32_t expected[SIM_LANES];
   memcpy(expected, sim->temps[sink.value], sizeof(expected));
   lco_program_finish(&program);

   build_loop_pressure(&program, VALUES);
   bool changed = false;
   char error[192] = {0};
   expect(lco_ir_spill_program(&program, 8, 32, UINT32_MAX, UINT32_MAX, 0, 0,
                               &changed, error, sizeof(error)) &&
             changed,
          "the loop fixture is spilled");
   expect(sim_run(&program, spilled_sim, SIM_IR, sink.value, ACCUMULATIONS, 0) &&
             spilled_sim->ran,
          "the spilled loop runs its accumulations");
   for (unsigned lane = 0; lane < SIM_LANES; ++lane)
      expect(spilled_sim->temps[sink.value][lane] == expected[lane],
             "the spilled loop computes the same per-lane sink value");
   lco_program_finish(&program);
}


/* P2-5①: cross-block pressure fixture.  Block 0 defines the value, block 1 holds
 * 300 overlapping live values (so the spill point sits there), block 2 reads the
 * value and accumulates it into the sink before exiting. */
static void
build_cross_block_pressure(struct lco_program *program, unsigned values,
                           struct lco_index *across, struct lco_index *sink)
{
   lco_program_init(program, MESA_SHADER_COMPUTE);
   struct lco_block *entry = lco_program_create_block(program);
   struct lco_block *body = lco_program_create_block(program);
   struct lco_block *tail = lco_program_create_block(program);
   *across = lco_temp(program, LCO_REG_VGPR);
   struct lco_builder eb = lco_builder_init(program, entry);
   expect(lco_build_v_mov_imm_b32(&eb, *across, lco_constant(7)) &&
             lco_build_b(&eb, lco_constant(1)),
          "the cross-block fixture defines the value and jumps to the body");
   struct lco_builder builder = lco_builder_init(program, body);
   struct lco_index *list = calloc(values, sizeof(*list));
   expect(list != NULL, "allocate the cross-block value list");
   bool built = true;
   for (unsigned i = 0; i < values && built; ++i) {
      list[i] = lco_temp(program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&builder, list[i], lco_constant(i));
   }
   *sink = lco_temp(program, LCO_REG_VGPR);
   for (unsigned i = 0; i < values && built; ++i)
      built = lco_build_v_add_f32(&builder, *sink, list[i],
                                  lco_fixed(LCO_REG_VGPR, 0));
   built = built && lco_build_b(&builder, lco_constant(2));
   expect(built, "the cross-block fixture holds the pressure and jumps to the tail");
   free(list);
   struct lco_builder tb = lco_builder_init(program, tail);
   expect(lco_build_v_add_f32(&tb, *sink, *across,
                              lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_exit(&tb),
          "the tail reads the parked value and exits");
}


/* P2-5①: the cross-block reload, checked by result.  The value is defined in the
 * first block, the pressure sits in the second, and the third reads the value
 * after the spill has parked it - so this only computes the same sink if the
 * reload was inserted in the reading block with the right slot. */
static void
test_ir_spill_preserves_cross_block_results(void)
{
   enum { VALUES = 300 };
   static struct sim_state *sim = NULL;
   static struct sim_state *spilled_sim = NULL;
   if (!sim)
      sim = calloc(1, sizeof(*sim));
   if (!spilled_sim)
      spilled_sim = calloc(1, sizeof(*spilled_sim));
   expect(sim != NULL && spilled_sim != NULL, "allocate the cross simulators");

   struct lco_program program;
   struct lco_index across = {0};
   struct lco_index sink = {0};
   build_cross_block_pressure(&program, VALUES, &across, &sink);
   expect(sim_run(&program, sim, SIM_IR, UINT32_MAX, 0, 0) && sim->ran,
          "the unspilled cross-block fixture runs to its exit");
   uint32_t expected[SIM_LANES];
   memcpy(expected, sim->temps[sink.value], sizeof(expected));
   lco_program_finish(&program);

   build_cross_block_pressure(&program, VALUES, &across, &sink);
   bool changed = false;
   char error[192] = {0};
   expect(lco_ir_spill_program(&program, 8, 32, UINT32_MAX, UINT32_MAX, 0, 0,
                               &changed, error, sizeof(error)) &&
             changed,
          "the cross-block fixture is spilled");
   expect(sim_run(&program, spilled_sim, SIM_IR, UINT32_MAX, 0, 0) && spilled_sim->ran,
          "the spilled cross-block fixture runs to its exit");
   for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
      expect(spilled_sim->temps[sink.value][lane] == expected[lane],
             "the cross-block reload computes the same per-lane sink value");
   }
   lco_program_finish(&program);
}


/* Read a VGPR on both sides of an edge. The second block either inherits the
 * entry value or overwrites it before exporting to a different LDS word. */
static void
store_spill_fixture(struct lco_program *program, struct lco_index *value_out,
                    bool redefine)
{
   lco_program_init(program, MESA_SHADER_COMPUTE);
   program->shared_size = 64;
   program->uses_shared = true;
   program->local_size[0] = SIM_LANES;
   struct lco_block *block = lco_program_create_block(program);
   struct lco_builder builder = lco_builder_init(program, block);
   const struct lco_index value = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index addr = lco_temp(program, LCO_REG_VGPR);
   struct lco_block *tail = lco_program_create_block(program);
   expect(lco_build_v_mov_imm_b32(&builder, value, lco_constant(11)) &&
             lco_build_v_mov_imm_b32(&builder, addr, lco_constant(0)) &&
             lco_build_store_sm_b32(&builder, value, addr) &&
             lco_build_b(&builder, lco_constant(tail->index)),
          "write the entry value");
   builder = lco_builder_init(program, tail);
   if (redefine)
      expect(lco_build_v_mov_imm_b32(&builder, value, lco_constant(22)),
             "redefine the carried VGPR");
   for (unsigned word = 1; word <= 3; ++word)
      expect(lco_build_v_mov_imm_b32(&builder, addr, lco_constant(word * 4)) &&
             lco_build_store_sm_b32(&builder, value, addr), "write each successor word");
   expect(lco_build_exit(&builder), "finish the successor");
   *value_out = value;
}

static void
check_spill_reaching_values(bool redefine)
{
   static struct sim_state sim;
   struct lco_program input;
   struct lco_index value;
   store_spill_fixture(&input, &value, redefine);
   expect(sim_run(&input, &sim, SIM_IR, UINT32_MAX, 0, 0) && sim.ran &&
             sim.lds[0] == 11 && sim.lds[1] == (redefine ? 22 : 11) &&
             sim.lds[2] == sim.lds[1] && sim.lds[3] == sim.lds[1],
          "read each reaching definition before spilling");
   uint32_t expected[16];
   memcpy(expected, sim.lds, sizeof(expected));

   lco_alloc_accounting(true);
   for (unsigned nth = 1; ; ++nth) {
      struct lco_program program;
      expect(lco_program_clone(&input, &program), "clone the two-definition shader");
      const size_t before = lco_alloc_failure_count();
      char error[192] = {0};
      bool changed;
      lco_alloc_fail_after(nth);
      const bool parked = lco_ir_spill_program_victims(
         &program, LCO_REG_VGPR, &value.value, 1, SIM_LANES, 0,
         NULL, &changed, error, sizeof(error));
      lco_alloc_fail_after(0);
      const bool injected = lco_alloc_failure_count() != before;
      if (parked) {
         if (changed && !redefine) {
            struct lco_liveness live;
            expect(lco_liveness_build(&program, &live), "measure the spill across the edge");
            expect(!lco_liveness_live_in(&live, 1, value.value),
                   "parking the value releases its register before the successor");
            lco_liveness_finish(&live);
         }
         expect(sim_run(&program, &sim, SIM_IR, UINT32_MAX, 0, 0) && sim.ran &&
                   !memcmp(sim.lds, expected, sizeof(expected)),
                "a recovered spill preserves both writes and the unused LDS");
      } else {
         if (!injected || program.failure != LCO_FAILURE_OUT_OF_MEMORY)
            fprintf(stderr, "spill at allocation %u refused: %s (reason %u)\n",
                    nth, error, program.failure);
         expect(injected && program.failure == LCO_FAILURE_OUT_OF_MEMORY,
                "report a spill allocation failure");
      }
      lco_program_finish(&program);
      if (lco_alloc_live_blocks()) {
         fprintf(stderr, "spill at allocation %u left live objects\n", nth);
         lco_alloc_dump_live(stderr);
      }
      expect(!lco_alloc_live_blocks(), "release the partial spill");
      if (!injected)
         break;
   }
   lco_alloc_accounting(false);
   lco_program_finish(&input);
}

static void
test_regalloc_spill_cleanup(void)
{
   struct lco_program program;
   struct lco_index value;
   lco_alloc_accounting(true);
   store_spill_fixture(&program, &value, false);
   char error[192] = {0};
   setenv("LCO_IR_SPILL_FORCE", "1", 1);
   expect(lco_pipeline_run_pass(&program, NULL, "regalloc", error,
                                sizeof(error)) == LCO_SUCCESS, error);
   unsetenv("LCO_IR_SPILL_FORCE");
   lco_program_finish(&program);
   expect(!lco_alloc_live_blocks(), "release the allocation and spill snapshots");
   lco_alloc_accounting(false);
}

static void
test_ir_spill_handles_a_redefined_value(void)
{
   check_spill_reaching_values(false);
   check_spill_reaching_values(true);
}

static void
test_ir_spill_random_results(void)
{
   static struct sim_state *plain = NULL;
   static struct sim_state *spilled = NULL;
   if (!plain)
      plain = calloc(1, sizeof(*plain));
   if (!spilled)
      spilled = calloc(1, sizeof(*spilled));
   expect(plain != NULL && spilled != NULL, "allocate the result simulators");
   uint32_t state = 0x51a7;
   unsigned compared = 0;
   for (unsigned seed = 0; seed < 6; ++seed) {
      struct lco_index plain_sink = {0};
      struct lco_index spilled_sink = {0};
      uint32_t expected[SIM_LANES];
      const uint32_t saved_state = state;
      struct lco_program program;
      build_random_spill_program(&program, &state, 2 + seed % 3, &plain_sink);
      expect(sim_run(&program, plain, SIM_IR, UINT32_MAX, 0, 0) && plain->ran,
             "a random program runs before the spill");
      memcpy(expected, plain->temps[plain_sink.value], sizeof(expected));
      lco_program_finish(&program);

      state = saved_state;
      build_random_spill_program(&program, &state, 2 + seed % 3,
                                 &spilled_sink);
      bool changed = false;
      char error[192] = {0};
      expect(lco_ir_spill_program(&program, 8, 32, UINT32_MAX, UINT32_MAX, 0, 0,
                                  &changed, error, sizeof(error)),
             "the spill accepts the random program");
      if (changed) {
         expect(sim_run(&program, spilled, SIM_IR, UINT32_MAX, 0, 0) && spilled->ran,
                "a spilled random program runs to its exit");
         for (unsigned lane = 0; lane < SIM_LANES; ++lane)
            expect(spilled->temps[spilled_sink.value][lane] == expected[lane],
                   "a spilled random program computes the same result");
         ++compared;
      }
      lco_program_finish(&program);
   }
   expect(compared > 0, "at least one random program is compared by result");
}


/* Keep each invocation's output address live across the pressure block. The
 * 2x1x2 group exercises the Z contribution to the spill's LDS address. */
static void
test_ir_spill_compiled_cross_block_results(void)
{
   enum { USER_WORDS = 16 };
   const struct {
      bool pre_spill;
      unsigned values;
   } cases[] = {
      {true, 300},
      {false, LCO_ABI_COMPUTE_VGPR_COUNT + 1},
   };
   const struct lco_compile_options options = {
      .test_options = &(const struct lco_test_options){
         .disable_optimize = true,
      },
      .validate_ir = true,
   };
   for (unsigned m = 0; m < ARRAY_SIZE(cases); ++m) {
      const unsigned values = cases[m].values;
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      program.uses_shared = true;
      program.shared_size = USER_WORDS * 4;
      program.local_size[0] = 2;
      program.local_size[1] = 1;
      program.local_size[2] = 2;
      struct lco_block *entry = lco_program_create_block(&program);
      struct lco_block *body = lco_program_create_block(&program);
      struct lco_block *tail = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, entry);
      const struct lco_index linear = lco_temp(&program, LCO_REG_VGPR);
      const struct lco_index addr = lco_temp(&program, LCO_REG_VGPR);
      expect(lco_build_v_mad_u32(&b, linear, lco_fixed(LCO_REG_VGPR, 2),
                                 lco_constant(2), lco_fixed(LCO_REG_VGPR, 0)) &&
                lco_build_v_sll_b32(&b, addr, linear, lco_constant(2)) &&
                lco_build_b(&b, lco_constant(body->index)), "form the lane address");
      b = lco_builder_init(&program, body);
      append_pressure_sum(&b, values, cases[m].pre_spill ? NULL : tail);
      if (cases[m].pre_spill)
         expect(lco_build_b(&b, lco_constant(tail->index)), "reach the output block");
      b = lco_builder_init(&program, tail);
      expect(lco_build_store_sm_b32(&b, lco_fixed(LCO_REG_VGPR, 3), addr) &&
                lco_build_exit(&b), "store the sum at its original lane address");

      struct lco_binary binary = {0};
      setenv("LCO_RA_IR_SPILL", "1", 1);
      if (cases[m].pre_spill) {
         expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS, binary.error);
      } else {
         /* Enter RA directly so its own victim picker sees all cross-block
          * uses before any earlier pressure pass can park the values. */
         unsigned sgprs, vgprs;
         char error[192] = {0};
         for (unsigned unknown_size = 0; unknown_size <= 1; ++unknown_size) {
            struct lco_program limited;
            expect(lco_program_clone(&program, &limited), "copy the pressured shader");
            if (unknown_size)
               memset(limited.local_size, 0, sizeof(limited.local_size));
            else
               setenv("LCO_RA_SPILL_ROUNDS", "0", 1);
            expect(!lco_assign_registers(&limited, &sgprs, &vgprs, error, sizeof(error)) &&
                      limited.failure == LCO_FAILURE_VGPR_EXHAUSTED,
                   "refuse excess live vectors when the spill cannot run");
            expect(limited.ra.demand.valid && limited.blocks[0]->instructions[0]->defs[0].kind == LCO_INDEX_TEMP &&
                   lco_validate_program(&limited, false, error, sizeof(error)),
                   "the refusal leaves the virtual operands available for another placement");
            expect(limited.shared_size == program.shared_size &&
                      !limited.spill_prologue.slot_count,
                   "a refused spill consumes no user or compiler LDS");
            unsetenv("LCO_RA_SPILL_ROUNDS");
            lco_program_finish(&limited);
         }
         expect(lco_ra_place_prepared(&program, &sgprs, &vgprs, error, sizeof(error)), error);
         expect(program.spill_prologue.slot_count, "placement used the parked virtual values");
         expect(lco_validate_program(&program, true, error, sizeof(error)), error);
         expect(program.shared_size > USER_WORDS * 4, "reserve LDS for cross-block spills");
      }
      struct sim_state sim;
      expect(sim_run(&program, &sim, SIM_ALLOCATED, UINT32_MAX, 0, 0) && sim.ran,
             "execute the allocated cross-block shader");
      for (unsigned i = 0; i < USER_WORDS; ++i) {
         const uint32_t expected = i < SIM_LANES
            ? sim_bits(values * (values + 1) / 2 + values * (i % 2)) : 0;
         expect(sim.lds[i] == expected, "preserve every user LDS word across the spill");
      }
      lco_binary_finish(&binary);
      lco_program_finish(&program);
   }
   unsetenv("LCO_RA_IR_SPILL");
}

/* P2-5①: the compiled-vs-source comparison over random shapes.  The generator
 * ends every program with a shared-memory store of its sink, so after
 * compilation the simulator can compare what it wrote with what the source IR
 * computes - including the cross-block reload, which only shows up once the
 * reader is in its own block. */
static void
test_ir_spill_compiled_random_results(void)
{
   static struct lco_program spilled = {0};
   static struct sim_state *source_sim = NULL;
   static struct sim_state *compiled_sim = NULL;
   if (!source_sim)
      source_sim = calloc(1, sizeof(*source_sim));
   if (!compiled_sim)
      compiled_sim = calloc(1, sizeof(*compiled_sim));
   expect(source_sim != NULL && compiled_sim != NULL,
          "allocate the compiled random simulators");
   const struct lco_compile_options options = {
      .test_options = &(const struct lco_test_options){
         .disable_optimize = true,
      },
      .validate_ir = true,
   };
   uint32_t state = 0x51a7;
   unsigned compared = 0;
   unsigned non_zero_outputs = 0;
   for (unsigned seed = 0; seed < 6; ++seed) {
      const unsigned blocks = 2 + seed % 3;
      uint32_t expected[SIM_LANES] = {0};
      struct lco_program program;
      const uint32_t saved_state = state;
      build_random_spill_program(&program, &state, blocks, NULL);
      expect(sim_run(&program, source_sim, SIM_IR, UINT32_MAX, 0, 0) && source_sim->ran,
             "the random source program runs");
      memcpy(expected, source_sim->lds, sizeof(expected));
      for (unsigned lane = 0; lane < SIM_LANES; ++lane)
         non_zero_outputs += expected[lane] != 0;
      lco_program_finish(&program);

      state = saved_state;
      build_random_spill_program(&spilled, &state, blocks, NULL);
      setenv("LCO_RA_IR_SPILL", "1", 1);
      struct lco_binary binary = {0};
      const enum lco_status status =
         lco_compile_program(&spilled, &options, &binary);
      unsetenv("LCO_RA_IR_SPILL");
      expect(status == LCO_SUCCESS, "a random program compiles with the spill");
      expect(sim_run(&spilled, compiled_sim, SIM_ALLOCATED, UINT32_MAX, 0, 0) &&
                 compiled_sim->ran,
             "the compiled random program runs");
      for (unsigned lane = 0; lane < SIM_LANES; ++lane)
         expect(compiled_sim->lds[lane] == expected[lane],
                "the compiled random program writes the same output");
      ++compared;
      lco_binary_finish(&binary);
      lco_program_finish(&spilled);
   }
   expect(compared == 6, "every random program is compared by compiled result");
   /* A comparison of two empty outputs proves nothing: the fixtures must have
    * written something to compare. */
   expect(non_zero_outputs > 0, "the random fixtures write a non-zero output");
}


/* P2-5①: the compiled-vs-source comparison for a loop.  The body holds the
 * pressure, stores its sink to shared memory every iteration and branches back,
 * so both runs are stopped after three stores and compared on what the last
 * iteration wrote - which only matches if the reload sequence survives being
 * placed inside the loop and re-executed on the back edge. */
static void
store_loop_fixture(struct lco_program *program, unsigned values)
{
   lco_program_init(program, MESA_SHADER_COMPUTE);
   program->shared_size = 64;
   program->uses_shared = true;
   /* A 2x2 workgroup: SIM_LANES invocations in a multidimensional shape, so
    * the compiled spill's account of the workgroup is exercised here and not
    * only in the unit test that pins the region size. */
   program->local_size[0] = 2;
   program->local_size[1] = 2;
   program->local_size[2] = 1;
   struct lco_block *header = lco_program_create_block(program);
   struct lco_block *body = lco_program_create_block(program);
   struct lco_block *exit_block = lco_program_create_block(program);
   struct lco_builder hb = lco_builder_init(program, header);
   expect(lco_build_cb(&hb, lco_fixed(LCO_REG_SGPR, 0), lco_constant(2)),
          "the loop header exits or falls into the body");
   struct lco_builder builder = lco_builder_init(program, body);
   struct lco_index *list = calloc(values, sizeof(*list));
   expect(list != NULL, "allocate the loop values");
   const struct lco_index lane = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index addr = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index lane_f32 = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index previous = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index sink = lco_temp(program, LCO_REG_VGPR);
   bool built = lco_build_v_mad_u32(&builder, lane, lco_fixed(LCO_REG_VGPR, 1),
                                    lco_constant(2), lco_fixed(LCO_REG_VGPR, 0)) &&
                lco_build_v_sll_b32(&builder, addr, lane, lco_constant(2)) &&
                lco_build_v_fcvt_f32_i32(&builder, lane_f32, lane);
   for (unsigned i = 0; i < values && built; ++i) {
      list[i] = lco_temp(program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&builder, list[i], lco_constant(sim_bits(i + 1)));
   }
   built = built && lco_build_load_sm_b32(&builder, previous, addr) &&
           lco_build_check(&builder) &&
           lco_build_v_add_f32(&builder, sink, previous, lane_f32);
   for (unsigned i = 0; i < values && built; ++i)
      built = lco_build_v_add_f32(&builder, sink, sink, list[i]);
   built = built &&
           lco_build_store_sm_b32(&builder, sink, addr) &&
           lco_build_b(&builder, lco_constant(0));
   expect(built, "the loop body stores its sink and branches back");
   free(list);
   struct lco_builder xb = lco_builder_init(program, exit_block);
   expect(lco_build_exit(&xb), "the loop exits");
}

static void
test_ir_spill_compiled_loop_results(void)
{
   enum { VALUES = 300, STORES = 3 };
   static struct lco_program spilled = {0};
   static struct sim_state *source_sim = NULL;
   static struct sim_state *compiled_sim = NULL;
   if (!source_sim)
      source_sim = calloc(1, sizeof(*source_sim));
   if (!compiled_sim)
      compiled_sim = calloc(1, sizeof(*compiled_sim));
   expect(source_sim != NULL && compiled_sim != NULL,
          "allocate the loop simulators");
   const struct lco_compile_options options = {
      .test_options = &(const struct lco_test_options){
         .disable_optimize = true,
      },
      .validate_ir = true,
   };
   struct lco_program program;
   store_loop_fixture(&program, VALUES);
   expect(sim_run(&program, source_sim, SIM_IR, UINT32_MAX, 0, STORES) &&
             source_sim->ran,
          "the loop source fixture runs its iterations");
   uint32_t expected[SIM_LANES];
   for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
      /* All intermediate integers fit exactly in binary32. */
      expected[lane] = sim_bits(STORES * (VALUES * (VALUES + 1) / 2 + lane));
      expect(source_sim->lds[lane] == expected[lane],
             "each lane accumulates every summand on every trip");
   }
   lco_program_finish(&program);

   store_loop_fixture(&spilled, VALUES);
   const unsigned user_bytes = spilled.shared_size;
   setenv("LCO_RA_IR_SPILL", "1", 1);
   struct lco_binary binary = {0};
   const enum lco_status status =
      lco_compile_program(&spilled, &options, &binary);
   unsetenv("LCO_RA_IR_SPILL");
   expect(status == LCO_SUCCESS, binary.error);
   expect(spilled.shared_size > user_bytes, "the loop actually needs spill slots");
   expect(sim_run(&spilled, compiled_sim, SIM_ALLOCATED, UINT32_MAX, 0, STORES) &&
             compiled_sim->ran,
          "the compiled loop fixture runs its iterations");
   for (unsigned lane = 0; lane < SIM_LANES; ++lane)
      expect(compiled_sim->lds[lane] == expected[lane],
             "the compiled loop program writes the same output");
   lco_binary_finish(&binary);
   lco_program_finish(&spilled);
}


/* P2-5①: an unknown workgroup size cannot be laid out - a slot is one word per
 * invocation, and guessing one invocation puts every invocation of a real
 * workgroup into the same word.  dEQP-VK.compute.pipeline.basic.
 * copy_ssbo_to_image_large takes its local size as a specialization constant,
 * so nir->info.workgroup_size is still zero when the shader is compiled; the
 * forced spill must refuse instead of corrupting the reloads. */
static void
test_ir_spill_refuses_an_unknown_workgroup(void)
{
   struct lco_program program;
   build_single_block_pressure(&program, 64);
   program.local_size[0] = 0;
   bool changed = false;
   char error[192] = {0};
   expect(lco_ir_spill_program(&program, 8, 0, UINT32_MAX, UINT32_MAX, 0, 0,
                               &changed, error, sizeof(error)),
          "the spill reports success without touching an unknown geometry");
   expect(!changed, "no spill step runs without a workgroup size");
   expect(program.shared_size == 0,
          "no LDS region is reserved without a workgroup size");
   lco_program_finish(&program);
}

static void
test_hazard_verifier_reads_fixed_registers(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder b = lco_builder_init(&program, block);
   const struct lco_index loaded = lco_fixed(LCO_REG_VGPR, 2);
   expect(lco_build_load_sm_b32(&b, loaded, lco_fixed(LCO_REG_VGPR, 0)),
          "issue the LDS load");
   struct lco_instr *wait = lco_build_check(&b);
   expect(wait && lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 3), loaded) &&
          lco_build_check(&b) && lco_build_exit(&b), "consume its physical destination");
   char error[192];
   wait->check_domain = 2;
   expect(!lco_verify_hazard_waits(&program, error, sizeof(error)),
          "a vector-memory wait leaves the LDS destination pending");
   wait->check_domain = 8;
   expect(lco_verify_hazard_waits(&program, error, sizeof(error)),
          "an LDS wait makes the physical value available");
   wait->check_domain = 2;
   struct lco_instr *overwrite = lco_instr_create(LCO_OPCODE_V_MOV_IMM_B32);
   expect(overwrite && lco_instr_set_def(overwrite, 0, loaded) &&
          lco_instr_set_src(overwrite, 0, lco_constant(7)) &&
          lco_block_insert_instr_at(block, 2, overwrite), "replace the loaded value");
   expect(!lco_verify_hazard_waits(&program, error, sizeof(error)) && strstr(error, "overwrites pending v2"),
          "the asynchronous writeback can still overwrite the replacement value");
   overwrite->gate = lco_predicate(1);
   expect(!lco_verify_hazard_waits(&program, error, sizeof(error)),
          "writing only p1 lanes cannot replace the pending value in all p0 lanes");
   overwrite->gate = lco_predicate(0);
   struct lco_instr *prefix = lco_instr_create(LCO_OPCODE_PREFIX_TP4);
   expect(prefix && lco_instr_set_src(prefix, 0, lco_constant(0x0001fe55)) &&
          lco_block_insert_instr_at(block, 3, prefix), "read a different quad lane");
   expect(!lco_verify_hazard_waits(&program, error, sizeof(error)),
          "a TP4 move can read a lane outside the overwrite's predicate");
   wait->check_domain = 8;
   expect(lco_verify_hazard_waits(&program, error, sizeof(error)),
          "draining the LDS load also covers a cross-lane read");
   lco_program_finish(&program);
}

static void
test_async_source_overwrite(void)
{
   const struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index base = lco_fixed(LCO_REG_SGPR, 16);
   const struct lco_index targets[] = {addr, lco_fixed(LCO_REG_SGPR, 19),
                                       lco_predicate(1), lco_predicate(2),
                                       lco_fixed(LCO_REG_SGPR, 20)};
   char error[192] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(targets); ++i) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      expect(lco_build_s_mov_b32(&b, lco_predicate(1), lco_predicate(0)), "initialize the load gate");
      struct lco_instr *load = lco_build_load_v_buff_b32(&b, lco_fixed(LCO_REG_VGPR, 3), addr,
                                                        base, lco_constant(0));
      expect(load, "issue a buffer load through s16..s19 under p1");
      load->gate = lco_predicate(1);
      b = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_instr *writer = targets[i].reg_class == LCO_REG_VGPR
         ? lco_build_v_mov_imm_b32(&b, targets[i], lco_constant(1))
         : lco_build_s_mov_b32(&b, targets[i], lco_constant(1));
      expect(writer && lco_build_check(&b) && lco_build_exit(&b), "reuse one physical word");
      expect(lco_verify_hazard_waits(&program, error, sizeof(error)) == (i >= 3),
             "only the address, descriptor tail and active gate are pending reads");
      expect(lco_place_physical_waits(&program, error, sizeof(error)) &&
             lco_verify_hazard_waits(&program, error, sizeof(error)), error);
      if (i < 3)
         expect(b.block->instructions[0]->opcode == LCO_OPCODE_CHECK &&
                b.block->instructions[0]->check_domain == 2, "drain VM before overwriting its input");
      lco_program_finish(&program);
   }

   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_instr *wait = lco_build_check(&b);
   expect(wait && lco_build_exit(&b), "build a CHECK without outstanding work");
   wait->gate = lco_predicate(0);
   expect(!lco_verify_hazard_waits(&program, error, sizeof(error)), "a CHECK always has no PJ2");
   lco_program_finish(&program);
}

static void
test_bounded_shared_waits(void)
{
   const struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index value = lco_fixed(LCO_REG_VGPR, 1);
   const struct {
      unsigned offset, bytes;
      bool wait;
      uint16_t byte_mask;
   } cases[] = {
      {32, 4, false}, {28, 4, true}, {16, 4, true}, {0, 0, true}, {UINT32_MAX, 4, true},
      {16, 128, false, 0x00f0}, {16, 128, true, 0x000f},
   };
   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      program.shared_size = 256;
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_instr *store = lco_build_store_sm_b32(&b, value, addr);
      expect(store, "issue a bounded shared store");
      store->lds_offset = 16;
      store->lds_bytes = 16;
      if (cases[c].byte_mask)
         store->lds_byte_mask = 0x000f;
      b = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_instr *load = lco_build_load_sm_b32(&b, lco_fixed(LCO_REG_VGPR, 3),
                                                     lco_fixed(LCO_REG_VGPR, 2));
      expect(load && lco_build_check(&b) && lco_build_exit(&b), "load after crossing a CFG edge");
      load->lds_offset = cases[c].offset;
      load->lds_bytes = cases[c].bytes;
      load->lds_byte_mask = cases[c].byte_mask;
      char error[192] = {0};
      expect(lco_verify_hazard_waits(&program, error, sizeof(error)) == !cases[c].wait,
             "a pending store must cover every possibly overlapping load");
      expect(lco_place_physical_waits(&program, error, sizeof(error)) &&
             lco_verify_hazard_waits(&program, error, sizeof(error)), error);
      expect((b.block->instructions[0]->opcode == LCO_OPCODE_CHECK) == cases[c].wait,
             "an adjacent range can issue before the shared drain");
      lco_program_finish(&program);
   }
}

static void
test_adjacent_wait_domains(void)
{
   const struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index sm = lco_fixed(LCO_REG_VGPR, 2);
   const struct lco_index vm = lco_fixed(LCO_REG_VGPR, 3);
   const struct lco_index dest = lco_fixed(LCO_REG_VGPR, 4);
   for (unsigned reissue = 0; reissue <= 1; ++reissue) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      expect(lco_build_load_sm_b32(&b, sm, addr) &&
             lco_build_load_v_buff_b32(&b, vm, addr, lco_fixed(LCO_REG_SGPR, 16), lco_constant(0)),
             "issue loads in the shared and vector domains");
      b = lco_builder_init(&program, lco_program_create_block(&program));
      if (reissue)
         expect(lco_build_load_v_buff_b32(&b, dest, sm, lco_fixed(LCO_REG_SGPR, 16), lco_constant(0)),
                "issue a new vector load after its shared address arrives");
      else
         expect(lco_build_v_mov_b32(&b, dest, sm), "consume the shared result");
      expect(lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 5), reissue ? dest : vm) &&
             lco_build_exit(&b), "consume the vector result immediately afterwards");

      char error[192] = {0};
      expect(lco_place_physical_waits(&program, error, sizeof(error)) &&
             lco_verify_hazard_waits(&program, error, sizeof(error)), error);
      expect(b.block->instructions[0]->opcode == LCO_OPCODE_CHECK &&
             b.block->instructions[0]->check_domain == (reissue ? 8 : 10),
             "only requests already issued at the first wait can share its drain");
      expect((b.block->instructions[2]->opcode == LCO_OPCODE_CHECK) == !!reissue,
             "a later producer in the same domain requires its own wait");
      lco_program_finish(&program);
   }
}

static void
test_private_record_waits(void)
{
   for (unsigned mode = 0; mode < 3; ++mode) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      const struct lco_index s = lco_fixed(LCO_REG_SGPR, 8);
      struct lco_instr *load = lco_build_load_s_flat_w4(&b, s, lco_fixed(LCO_REG_SGPR, 9),
                                lco_fixed(LCO_REG_SGPR, 10), lco_fixed(LCO_REG_SGPR, 11),
                                lco_fixed(LCO_REG_SGPR, 16), lco_fixed(LCO_REG_SGPR, 17), lco_constant(0));
      expect(load, "issue a scalar flat record load");
      load->is_invariant_load = mode != 0;
      b = lco_builder_init(&program, lco_program_create_block(&program));
      expect(lco_build_store_v_buff_b32(&b, lco_fixed(LCO_REG_VGPR, 0), lco_fixed(LCO_REG_VGPR, 1),
                                       mode == 2 ? s : lco_fixed(LCO_REG_SGPR, 20), lco_constant(0)) &&
             lco_build_check(&b) && lco_build_exit(&b), "store through an application descriptor");
      char error[192] = {0};
      expect(lco_verify_hazard_waits(&program, error, sizeof(error)) == (mode == 1),
             "private records are disjoint from stores but their register results are pending");
      expect(lco_place_physical_waits(&program, error, sizeof(error)) &&
             lco_verify_hazard_waits(&program, error, sizeof(error)), error);
      expect((b.block->instructions[0]->opcode == LCO_OPCODE_CHECK) == (mode != 1),
             "drain only the unknown address or the consumed descriptor");
      lco_program_finish(&program);
   }
}

static void
test_repeated_check_after_shared_store(void)
{
   for (unsigned intervening = 0; intervening < 2; ++intervening) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, block);
      const struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
      const struct lco_index value = lco_fixed(LCO_REG_VGPR, 1);
      expect(lco_build_store_sm_b32(&b, value, addr), "store the first shared word");
      struct lco_instr *first = lco_build_check(&b);
      expect(first, "drain the first store");
      first->check_domain = 8;
      if (intervening)
         expect(lco_build_store_sm_b32(&b, value, addr), "issue another store to the same address");
      size_t index = block->instruction_count;
      struct lco_instr *second = lco_build_check(&b);
      expect(second && lco_build_load_sm_b32(&b, value, addr) &&
             lco_build_check(&b) && lco_build_exit(&b), "read the stored word after the second wait");
      second->check_domain = 8;
      char error[192] = {0};
      expect(lco_verify_hazard_waits(&program, error, sizeof(error)), error);

      memmove(&block->instructions[index], &block->instructions[index + 1],
              (block->instruction_count - index - 1) * sizeof(*block->instructions));
      --block->instruction_count;
      expect(lco_verify_hazard_waits(&program, error, sizeof(error)) == !intervening,
             "removing the second wait is legal only without the intervening store");
      lco_free(second);
      expect(lco_place_physical_waits(&program, error, sizeof(error)), "repair the final wait sequence");
      expect(lco_verify_hazard_waits(&program, error, sizeof(error)), error);
      unsigned waits_before_load = 0;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->opcode == LCO_OPCODE_LOAD_SM_B32)
            break;
         if (instr->opcode == LCO_OPCODE_CHECK && (instr->check_domain & 8))
            ++waits_before_load;
      }
      expect(waits_before_load == 1 + intervening, "each outstanding store interval keeps its drain");
      lco_program_finish(&program);
   }
}

static void
test_hazard_verifier_rejects_a_load_behind_a_store(void)
{
   const struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index high = lco_fixed(LCO_REG_VGPR, 1);
   const struct lco_index value = lco_fixed(LCO_REG_VGPR, 2);
   const struct lco_index s0 = lco_fixed(LCO_REG_SGPR, 0);
   const struct lco_index s1 = lco_fixed(LCO_REG_SGPR, 1);
   for (unsigned shared = 0; shared <= 1; ++shared) {
      for (unsigned split = 0; split <= 1; ++split) {
         struct lco_program program;
         lco_program_init(&program, MESA_SHADER_COMPUTE);
         struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
         expect(shared ? lco_build_store_sm_b32(&b, value, addr) :
                         lco_build_store_v_flat_b32(&b, value, addr, high, s0, s1),
                "store to the reload address");
         if (split)
            b = lco_builder_init(&program, lco_program_create_block(&program));
         struct lco_instr *wait = lco_build_check(&b);
         expect(wait && (shared ? lco_build_load_sm_b32(&b, value, addr) :
                                  lco_build_load_v_flat_b32(&b, value, addr, high, s0, s1)) &&
                lco_build_check(&b) && lco_build_exit(&b), "reload the stored word");
         char error[192];
         wait->check_domain = 2;
         expect(!lco_verify_hazard_waits(&program, error, sizeof(error)),
                "waiting for vector loads leaves the store outstanding");
         wait->check_domain = shared ? 8 : 4;
         expect(lco_verify_hazard_waits(&program, error, sizeof(error)),
                "a wait for the actual store domain permits the reload");
         lco_program_finish(&program);
      }
   }
}

/* The interpreter models the float and mask ALU the mask paths emit, so a
 * fixture can be checked against values instead of shapes: a mask path that
 * computes its predicate with float compares (the divergent-if conditions do)
 * is only testable here if mul/fma/cvt and the mask bit ops are modelled. */

/* A mask-path value test: the lane mask a compare produces must drive
 * v_select_b32 per lane.  The interpreter models a mask temporary as 0xffff
 * per matching lane and 0 elsewhere, and sim_predicate() reads it back as the
 * staged select condition, so this fixture checks the whole round trip rather
 * than the instruction's shape. */
static void
test_interp_masked_select(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   program.local_size[0] = SIM_LANES;
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index lane = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index bound = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_index selected = lco_temp(&program, LCO_REG_VGPR);
   const bool built =
      lco_build_v_mov_imm_b32(&builder, bound, lco_constant(2)) &&
      lco_build_v_cmp_lt_u32(&builder, mask, lane, bound) &&
      lco_build_v_select_b32(&builder, selected, lco_constant(7),
                             lco_constant(9), mask) &&
      lco_build_exit(&builder);
   expect(built, "build the masked-select fixture");
   static struct sim_state *sim = NULL;
   if (!sim)
      sim = calloc(1, sizeof(*sim));
   expect(sim != NULL, "allocate the masked-select simulator");
   expect(sim_run(&program, sim, SIM_IR, UINT32_MAX, 0, 0) && sim->ran,
          "the masked-select fixture runs to its exit");
   for (unsigned l = 0; l < SIM_LANES; ++l)
      expect(sim->temps[selected.value][l] == (l < 2 ? 7u : 9u),
             "the compare's lane mask selects per lane");
   lco_program_finish(&program);
}

static void
test_interp_float_and_mask_alu(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index a = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index b = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index c = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index m = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index n = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index m_s = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index n_s = lco_temp(&program, LCO_REG_SGPR);
   struct lco_index mul = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index fma = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index f2i = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index i2f = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index andn2 = lco_temp(&program, LCO_REG_SGPR);
   struct lco_index or_value = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index and_value = lco_temp(&program, LCO_REG_VGPR);
   const bool built =
      lco_build_v_mov_imm_b32(&builder, a, lco_constant(0x40000000)) &&
      lco_build_v_mov_imm_b32(&builder, b, lco_constant(0x40400000)) &&
      lco_build_v_mov_imm_b32(&builder, c, lco_constant(0x3f800000)) &&
      lco_build_v_mov_imm_b32(&builder, m, lco_constant(0x0f0f)) &&
      lco_build_v_mov_imm_b32(&builder, n, lco_constant(0x00ff)) &&
      lco_build_s_mov_b32(&builder, m_s, lco_constant(0x0f0f)) &&
      lco_build_s_mov_b32(&builder, n_s, lco_constant(0x00ff)) &&
      lco_build_v_mul_f32(&builder, mul, a, b) &&
      lco_build_v_fma_f32(&builder, fma, a, b, c) &&
      lco_build_v_fcvt_i32_f32(&builder, f2i, fma) &&
      lco_build_v_fcvt_f32_i32(&builder, i2f, f2i) &&
      lco_build_s_andn2_b32(&builder, andn2, m_s, n_s) &&
      lco_build_v_or_b32(&builder, or_value, m, n) &&
      lco_build_v_and_b32(&builder, and_value, m, n) &&
      lco_build_exit(&builder);
   expect(built, "build the float and mask ALU fixture");
   static struct sim_state *sim = NULL;
   if (!sim)
      sim = calloc(1, sizeof(*sim));
   expect(sim != NULL, "allocate the float and mask ALU simulator");
   expect(sim_run(&program, sim, SIM_IR, UINT32_MAX, 0, 0) && sim->ran,
          "the float and mask ALU fixture runs to its exit");
   for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
      expect(sim->temps[mul.value][lane] == 0x40c00000,
             "v_mul_f32 multiplies IEEE floats");
      expect(sim->temps[fma.value][lane] == 0x40e00000,
             "v_fma_f32 computes x * y + z");
      expect(sim->temps[f2i.value][lane] == 7u,
             "v_fcvt_i32_f32 truncates toward zero");
      expect(sim->temps[i2f.value][lane] == 0x40e00000,
             "v_fcvt_f32_i32 converts the other way");
      /* A scalar temporary is modelled in lane 0, like every other scalar op. */
      expect(sim->temps[andn2.value][0] == 0x0f00u,
             "s_andn2_b32 is src0 & ~src1");
      expect(sim->temps[or_value.value][lane] == 0x0fffu,
             "v_or_b32 ORs the mask bits");
      expect(sim->temps[and_value.value][lane] == 0x000fu,
             "v_and_b32 ANDs the mask bits");
   }
   lco_program_finish(&program);
}

#define RUN_TEST(fn) \
   do { \
      if (!filter || strcmp(filter, #fn) == 0) { \
         current_test_name = #fn; \
         fn; \
         ++ran; \
      } \
   } while (0)

int
main(int argc, char **argv)
{
   if (argc > 2)
      return 2;
   const char *filter = argc == 2 ? argv[1] : NULL;
   unsigned ran = 0;
   RUN_TEST(test_program_clone());
   RUN_TEST(test_ir_spill_terminates_with_one_lane());
   RUN_TEST(test_ir_spill_reloads_lane_mask_gate_uses());
   RUN_TEST(test_lane_mask_spill_accounts_for_nonloop_liveout_pin());
   RUN_TEST(test_ir_spill_physical_waits());
   RUN_TEST(test_ir_spill_ignores_scalar_pressure());
   RUN_TEST(test_ir_spill_pipeline_rescues_pressure());
   RUN_TEST(test_ir_spill_refuses_a_loop_value_the_entry_never_defines());
   RUN_TEST(test_ir_spill_preserves_results());
   RUN_TEST(test_ir_spill_lane_masks_preserve_results());
   RUN_TEST(test_ir_spill_mask_failure());
   RUN_TEST(test_ir_spill_lane_masks_preserve_loop_results());
   RUN_TEST(test_ir_spill_retry_rounds_rescue_the_allocation());
   RUN_TEST(test_ir_spill_mask_retry_rounds_reach_a_binary());
   RUN_TEST(test_ir_spill_fuzz_matches_the_unspilled_program());
   RUN_TEST(test_ir_spill_never_places_its_region_inside_the_shader_window());
   RUN_TEST(test_ir_spill_preserves_fanout_results());
   RUN_TEST(test_dce_lane_updates());
   RUN_TEST(test_ir_spill_preserves_gated_results());
   RUN_TEST(test_ir_spill_preserves_loop_results());
   RUN_TEST(test_ir_spill_preserves_cross_block_results());
   RUN_TEST(test_ir_spill_handles_a_redefined_value());
   RUN_TEST(test_regalloc_spill_cleanup());
   RUN_TEST(test_ir_spill_random_results());
   RUN_TEST(test_ir_spill_compiled_cross_block_results());
   RUN_TEST(test_ir_spill_compiled_random_results());
   RUN_TEST(test_ir_spill_compiled_loop_results());
   RUN_TEST(test_ir_spill_refuses_an_unknown_workgroup());
   RUN_TEST(test_hazard_verifier_reads_fixed_registers());
   RUN_TEST(test_async_source_overwrite());
   RUN_TEST(test_bounded_shared_waits());
   RUN_TEST(test_private_record_waits());
   RUN_TEST(test_adjacent_wait_domains());
   RUN_TEST(test_hazard_verifier_rejects_a_load_behind_a_store());
   RUN_TEST(test_repeated_check_after_shared_store());
   RUN_TEST(test_interval_alloc_sequential_reuse());
   RUN_TEST(test_interval_alloc_fragmentation_failure());
   RUN_TEST(test_interval_alloc_keeps_tuple_in_one_hole());
   RUN_TEST(test_interval_alloc_reports_fragmentation());
   RUN_TEST(test_interval_alloc_rejects_invalid());
   RUN_TEST(test_interval_alloc_random());
   RUN_TEST(test_interval_alloc_oom_cleanup());
   RUN_TEST(test_post_ra_two_address_alias());
   RUN_TEST(test_post_ra_capture_must_lead());
   RUN_TEST(test_wait_model_consumer());
   RUN_TEST(test_wait_with_empty_mask());
   RUN_TEST(test_wait_model_cfg_union());
   RUN_TEST(test_wait_model_cross_block_consumer());
   RUN_TEST(test_wait_model_long_chain());
   RUN_TEST(test_wait_model_drains_one_class());
   RUN_TEST(test_interval_lane_mask());
   RUN_TEST(test_mask_backing_capacity());
   RUN_TEST(test_bitmap_gate_read_phase());
   RUN_TEST(test_interleaved_descriptor_intervals());
   RUN_TEST(test_interval_alloc_fixed());
   RUN_TEST(test_wait_at_dead_load_destination_reuse());
   RUN_TEST(test_convex_allocator_preserves_tied_source());
   RUN_TEST(test_phi_parallel_copy_does_not_require_contiguous_registers());
   RUN_TEST(test_convex_allocator_oom_cleanup());
   RUN_TEST(test_convex_allocator_random_programs());
   RUN_TEST(test_dag_implicit_dependencies());
   RUN_TEST(test_sio_descriptor_hazards());
   RUN_TEST(test_carry_register_effects());
   RUN_TEST(test_carry_optimizer());
   RUN_TEST(test_absdiff_results());
   RUN_TEST(test_check_domain_statistics());
   RUN_TEST(test_descriptor_tail_schedule());
   RUN_TEST(test_dag_compute_costs());
   RUN_TEST(test_dag_schedule_range());
   RUN_TEST(test_validation_oom_is_classified());
   RUN_TEST(test_convex_allocator_overlapping_conflict());
   RUN_TEST(test_convex_allocator_descriptor_window());
   RUN_TEST(test_convex_allocator_overlapping_groups());
   RUN_TEST(test_validation_fast_and_full());
   RUN_TEST(test_optimize_rejects_invalid_index());
   RUN_TEST(test_regalloc_reports_pressure());
   RUN_TEST(test_scalar_demotion_rescues_sgpr_pressure());
   RUN_TEST(test_reported_registers_cover_the_emitted_code());
   RUN_TEST(test_liveness_linear());
   RUN_TEST(test_liveness_diamond());
   RUN_TEST(test_phi_edge_uses());
   RUN_TEST(test_phi_web_allocation());
   RUN_TEST(test_edge_copy_scratch());
   RUN_TEST(test_scalar_phi_live_scc());
   RUN_TEST(test_phi_narrowing_on_edge());
   RUN_TEST(test_tp4_load_hoist());
   RUN_TEST(test_post_ra_chain_schedule());
   RUN_TEST(test_buffer_displacement_fold());
   RUN_TEST(test_physical_move_cleanup());
   RUN_TEST(test_spill_loop_phi_input());
   RUN_TEST(test_liveness_loop());
   RUN_TEST(test_liveness_empty());
   RUN_TEST(test_live_ranges_after_value_numbering());
   RUN_TEST(test_live_ranges_after_allocation());
   RUN_TEST(test_live_ranges_random_dag());
   RUN_TEST(test_live_ranges_random_loop());
   RUN_TEST(test_remat_pressure_pipeline());
   RUN_TEST(test_oom_cleanup());
   RUN_TEST(test_lower_oom_is_classified());
   RUN_TEST(test_code_size_limit_is_graphics_only());
   RUN_TEST(test_oom_cleanup_sink());
   RUN_TEST(test_oom_sink_shared_wait());
   RUN_TEST(test_hoist_at_loop_entry());
   RUN_TEST(test_hoist_sampler_address_pair());
   RUN_TEST(test_ir_fuzz());
   RUN_TEST(test_cfg_edge_kinds_and_layout());
   RUN_TEST(test_cfg_layout_loop_back_edge());
   RUN_TEST(test_cfg_no_loops());
   RUN_TEST(test_cfg_single_loop());
   RUN_TEST(test_cfg_nested_loops());
   RUN_TEST(test_cfg_postdom_diamond());
   RUN_TEST(test_cfg_postdom_loop());
   RUN_TEST(test_cfg_loop_carried_use());
   RUN_TEST(test_wait_model_rejects_unchecked_sm_perm());
   RUN_TEST(test_failure_reason_is_recorded());
   RUN_TEST(test_invalid_opcode_is_fail_closed());
   RUN_TEST(test_interpreter_predicated_lds_store());
   RUN_TEST(test_interpreter_masked_select());
   RUN_TEST(test_interpreter_pair_coalescing());
   RUN_TEST(test_interp_masked_select());
   RUN_TEST(test_interp_float_and_mask_alu());
   printf("lco_pipeline_tests: ok\n");
   return ran ? 0 : 2;
}
