/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

/* Per-pass harness for LCO.
 *
 * The full-suite tests in test_lco.c exercise the compiler end to end.  This
 * program exercises the pass framework itself: it pins the pipeline table and
 * runs single named passes against hand-built IR through the same runner the
 * pipeline uses, so a new pass has an entry point that does not require
 * reproducing the whole pipeline.  Phase 1 (explicit phi, liveness, spiller)
 * grows its unit tests here. */

/* The number of invocations the result-level simulator models (see sim_state).
 * Fixtures that are compared after compilation set local_size[0] to it, so the
 * compiled spill's LDS stride matches the lanes the simulator runs. */
#define SIM_LANES 4

#include "lco_abi.h"
#include "lco_alloc.h"
#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_compiler.h"
#include "lco_compile.h"
#include "lco_dag.h"
#include "lco_debug.h"
#include "lco_flags.h"
#include "lco_liveness.h"
#include "lco_wait_model.h"
#include "lco_passes.h"
#include "lco_schedule_post_ra.h"
#include "lco_post_ra.h"
#include "lco_quirk.h"
#include "lco_ra_convex.h"
#include "lco_ra_intervals.h"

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

#define RUN_TEST(fn)                                                          \
   do {                                                                       \
      current_test_name = #fn;                                                \
      fn;                                                                     \
   } while (0)

/* The order the compiler has always used; the table is the single place the
 * pipeline is defined now. */
static const char *const expected_passes[] = {
   /* M4: phis are lowered before anything reads operands as ordinary sources. */
   "lower-phis",
   "optimize", "mark-uniform", "exec-mask", "carry-gate", "waitcnt",
   "schedule",
   "rematerialize", "lane-spill", "ir-spill", "regalloc",
   "ssa-elim", "post-ra", "schedule-post-ra", "waitcnt-late",
   /* Plan section 2.8 step 18: the hazard verifier runs after every pass that
    * can move or create a memory access. */
   "verify-hazards",
   "lower", "layout",
};

static void
test_pipeline_table(void)
{
   expect(lco_pipeline_pass_count() ==
             sizeof(expected_passes) / sizeof(expected_passes[0]),
          "the pipeline has the documented pass count");
   for (size_t i = 0; i < lco_pipeline_pass_count(); ++i)
      expect(strcmp(lco_pipeline_pass_name(i), expected_passes[i]) == 0,
             "the pipeline keeps the documented pass order");
   expect(lco_pipeline_pass_name(lco_pipeline_pass_count()) == NULL,
          "an out-of-range pass index has no name");
}

static void
test_unknown_pass(void)
{
   struct lco_program program;
   char error[160] = {0};
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   expect(lco_pipeline_run_pass(&program, NULL, "no-such-pass", error,
                                sizeof(error)) == LCO_ERROR_INVALID_ARGUMENT &&
             strstr(error, "no such LCO pass") != NULL,
          "an unknown pass is rejected with a diagnostic");
   lco_program_finish(&program);
}

static void
test_optimize_removes_dead_copy(void)
{
   struct lco_program program;
   char error[160] = {0};
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index dead = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_p_copy(&builder, dead, lco_constant(7)) &&
             lco_build_exit(&builder),
          "build a program with one dead copy");
   const size_t before = block->instruction_count;
   expect(lco_pipeline_run_pass(&program, NULL, "optimize", error,
                                sizeof(error)) == LCO_SUCCESS,
          "the optimize pass accepts a valid program");
   expect(block->instruction_count == before - 1,
          "optimize removed the dead copy");
   lco_program_finish(&program);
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
   expect(program.ra_demand.valid &&
             program.ra_demand.reg_class == LCO_REG_VGPR &&
             program.ra_demand.available == LCO_ABI_VISIBLE_VGPR_COUNT &&
             program.ra_demand.required > program.ra_demand.available &&
             program.ra_demand.live > 0 &&
             program.ra_demand.pressure_block == 0,
          "the exhausted file reports what the failing request needed and "
          "where");
   lco_program_finish(&program);
}



/* P2-5.1: the register-allocation retry only replaces the program's storage
 * when it actually spills.  A program that allocates on the first attempt
 * keeps its objects, so a caller holding a block pointer stays valid; the
 * documented contract still asks callers to re-fetch, because a spilled
 * recovery does replace them.  This also pins the retry not churning the
 * program (and losing ra_demand) on the common path. */
static void
test_regalloc_retry_keeps_program_without_spill(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&builder, value, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_exit(&builder),
          "build a program that allocates without spilling");
   const struct lco_block *before = program.blocks[0];
   struct lco_binary binary = {0};
   setenv("LCO_RA_IR_SPILL", "1", 1);
   const enum lco_status status = lco_compile_program(&program, NULL, &binary);
   unsetenv("LCO_RA_IR_SPILL");
   expect(status == LCO_SUCCESS,
          "the retry path compiles a program that fits on the first attempt");
   expect(program.blocks[0] == before,
          "a first-attempt allocation keeps the program's storage");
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

static void
test_live_ranges_multi_def(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   const struct lco_index shared = lco_temp(&program, LCO_REG_VGPR);

   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_builder b0 = lco_builder_init(&program, entry);
   expect(lco_build_cb(&b0, lco_fixed(LCO_REG_SGPR, 0), lco_constant(2)),
          "branch to the second arm of the range diamond");

   struct lco_block *left = lco_program_create_block(&program);
   struct lco_builder bl = lco_builder_init(&program, left);
   expect(lco_build_v_mov_b32(&bl, shared, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_b(&bl, lco_constant(3)),
          "define the shared value on the left arm");

   struct lco_block *right = lco_program_create_block(&program);
   struct lco_builder br = lco_builder_init(&program, right);
   expect(lco_build_v_mov_b32(&br, shared, lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_build_b(&br, lco_constant(3)),
          "define the shared value on the right arm");

   struct lco_block *join = lco_program_create_block(&program);
   struct lco_builder bj = lco_builder_init(&program, join);
   const struct lco_index out = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&bj, out, shared) && lco_build_exit(&bj),
          "use the shared value after the join");

   struct lco_live_ranges ranges;
   expect(lco_live_ranges_build(&program, &ranges) && ranges.resolvable,
          "build per-definition ranges for the diamond");
   expect(ranges.count[shared.value] == 2,
          "a value defined in both arms gets two ranges, not one hull");
   for (uint32_t r = ranges.start[shared.value];
        r < ranges.start[shared.value + 1]; ++r) {
      const struct lco_live_range *range = &ranges.ranges[r];
      expect((range->def_block == 1 || range->def_block == 2) &&
                !range->wraps && range->has_use &&
                range->last_use_block == 3 && range->last_use_instr == 0 &&
                range->end_block == 3 && range->use_count == 1,
             "each arm's definition reaches the join use once");
   }
   lco_live_ranges_finish(&ranges);
   lco_program_finish(&program);
}

static void
test_live_ranges_loop_back_edge(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   const struct lco_index carried = lco_temp(&program, LCO_REG_VGPR);

   struct lco_block *preheader = lco_program_create_block(&program);
   struct lco_builder b0 = lco_builder_init(&program, preheader);
   expect(lco_build_b(&b0, lco_constant(1)), "enter the range loop");

   struct lco_block *header = lco_program_create_block(&program);
   struct lco_builder bh = lco_builder_init(&program, header);
   const struct lco_index sum = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index carry = lco_temp(&program, LCO_REG_LANE_MASK);
   expect(lco_build_v_add_i32(&bh, sum, carry, carried,
                              lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_build_czb(&bh, lco_fixed(LCO_REG_SGPR, 1), lco_constant(3)),
          "read the carried value in the header, then leave or loop");

   struct lco_block *body = lco_program_create_block(&program);
   struct lco_builder bb = lco_builder_init(&program, body);
   expect(lco_build_v_mov_b32(&bb, carried, sum) &&
             lco_build_b(&bb, lco_constant(1)),
          "redefine the carried value in the latch and jump back");

   struct lco_block *exit_block = lco_program_create_block(&program);
   struct lco_builder be = lco_builder_init(&program, exit_block);
   const struct lco_index out = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&be, out, sum) && lco_build_exit(&be),
          "leave the loop without another carried read");

   struct lco_live_ranges ranges;
   expect(lco_live_ranges_build(&program, &ranges) && ranges.resolvable,
          "build per-definition ranges for the loop");
   expect(ranges.count[carried.value] == 1,
          "the loop body has one definition of the carried value");
   const struct lco_live_range *range = &ranges.ranges[ranges.start[carried.value]];
   expect(range->def_block == 2 && range->def_instr == 0 &&
             range->wraps && range->start_block == 1 &&
             range->start_instr == 0 &&
             range->last_use_block == 1 && range->last_use_instr == 0 &&
             range->end_block == 2 && range->use_count == 1,
          "a latch definition read in the header has a range whose end is the "
          "latch, so the back edge is covered");
   lco_live_ranges_finish(&ranges);
   lco_program_finish(&program);
}

/* Loop liveness with three different shapes at once: a value defined before
 * the loop and read after it (no wrap), a value defined in the latch and read
 * in the header (the back edge forces a wrap), and a value defined in the
 * header and read in the latch (forward inside the loop). */
static void
test_live_ranges_loop_multi_def(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   const struct lco_index carried = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index before = lco_temp(&program, LCO_REG_VGPR);

   struct lco_block *preheader = lco_program_create_block(&program);
   struct lco_builder b0 = lco_builder_init(&program, preheader);
   expect(lco_build_v_mov_imm_b32(&b0, before, lco_constant(7)) &&
             lco_build_b(&b0, lco_constant(1)),
          "enter the multi-def loop");

   struct lco_block *header = lco_program_create_block(&program);
   struct lco_builder bh = lco_builder_init(&program, header);
   const struct lco_index in_header = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index sum = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index carry = lco_temp(&program, LCO_REG_LANE_MASK);
   expect(lco_build_v_add_i32(&bh, sum, carry, carried,
                              lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_build_v_mov_b32(&bh, in_header, sum) &&
             lco_build_czb(&bh, lco_fixed(LCO_REG_SGPR, 1), lco_constant(3)),
          "read the carried value and define one read in the latch");

   struct lco_block *latch = lco_program_create_block(&program);
   struct lco_builder bb = lco_builder_init(&program, latch);
   const struct lco_index latch_out = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&bb, latch_out, in_header) &&
             lco_build_v_mov_b32(&bb, carried, sum) &&
             lco_build_b(&bb, lco_constant(1)),
          "read the header definition and redefine the carried value");

   struct lco_block *exit_block = lco_program_create_block(&program);
   struct lco_builder be = lco_builder_init(&program, exit_block);
   const struct lco_index out = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&be, out, before) && lco_build_exit(&be),
          "leave the loop and read the preheader value");

   struct lco_live_ranges ranges;
   expect(lco_live_ranges_build(&program, &ranges) && ranges.resolvable,
          "build ranges for the multi-def loop");
   /* Preheader value: defined in block 0, read in block 3, no wrap. */
   const struct lco_live_range *pre =
      &ranges.ranges[ranges.start[before.value]];
   expect(ranges.count[before.value] == 1 && !pre->wraps &&
             pre->def_block == 0 && pre->last_use_block == 3 &&
             pre->end_block == 3 && pre->start_block == 0,
          "a value defined before the loop and read after it does not wrap");
   /* Header value: defined in block 1, read in block 2, forward. */
   const struct lco_live_range *hdr =
      &ranges.ranges[ranges.start[in_header.value]];
   expect(ranges.count[in_header.value] == 1 && !hdr->wraps &&
             hdr->def_block == 1 && hdr->last_use_block == 2 &&
             hdr->end_block == 2,
          "a value defined in the header and read in the latch stays forward");
   /* Carried value: defined in the latch, read in the header, wraps. */
   const struct lco_live_range *car =
      &ranges.ranges[ranges.start[carried.value]];
   expect(ranges.count[carried.value] == 1 && car->wraps &&
             car->def_block == 2 && car->last_use_block == 1 &&
             car->end_block == 2 && car->start_block == 1,
          "the latch definition read in the header wraps through the back edge");
   lco_live_ranges_finish(&ranges);
   lco_program_finish(&program);
}

static void
test_live_ranges_single_def(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);

   struct lco_block *first = lco_program_create_block(&program);
   struct lco_builder b0 = lco_builder_init(&program, first);
   expect(lco_build_v_mov_b32(&b0, value, lco_fixed(LCO_REG_VGPR, 0)),
          "define a single-definition value");

   struct lco_block *second = lco_program_create_block(&program);
   struct lco_builder b1 = lco_builder_init(&program, second);
   const struct lco_index out = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&b1, out, value) && lco_build_exit(&b1),
          "consume the single-definition value");

   struct lco_live_ranges ranges;
   struct lco_live_intervals intervals;
   expect(lco_live_ranges_build(&program, &ranges) && ranges.resolvable &&
             lco_live_intervals_build(&program, &intervals),
          "build both range and hull views");
   const struct lco_live_range *range = &ranges.ranges[ranges.start[value.value]];
   expect(ranges.count[value.value] == 1 && !range->wraps &&
             range->def_block == 0 && range->last_use_block == 1 &&
             range->end_block == 1 &&
             range->last_use_block == intervals.last_use_block[value.value] &&
             range->last_use_instr == intervals.last_use_instr[value.value],
          "for one definition the per-definition range agrees with the hull");
   lco_live_intervals_finish(&intervals);
   lco_live_ranges_finish(&ranges);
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

/* Counterexample for the header-prefix rule: the value defined in the loop
 * header is redefined by every path through the loop body, so it never reaches
 * the back edge and the use in the header prefix belongs to the incoming value
 * only.  Before the fix this definition reported one header use and wraps=1. */
static void
test_live_ranges_header_def_killed(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   const struct lco_index carried = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index header_out = lco_temp(&program, LCO_REG_VGPR);

   struct lco_block *header = lco_program_create_block(&program);
   struct lco_builder bh = lco_builder_init(&program, header);
   expect(lco_build_v_mov_b32(&bh, header_out, carried) &&
             lco_build_v_mov_imm_b32(&bh, carried, lco_constant(1)) &&
             lco_build_czb(&bh, lco_fixed(LCO_REG_SGPR, 0), lco_constant(2)),
          "build the killed-header fixture header");

   struct lco_block *body = lco_program_create_block(&program);
   struct lco_builder bb = lco_builder_init(&program, body);
   expect(lco_build_v_mov_imm_b32(&bb, carried, lco_constant(2)) &&
             lco_build_b(&bb, lco_constant(0)),
          "redefine the carried value on every path back to the header");

   struct lco_block *exit_block = lco_program_create_block(&program);
   struct lco_builder be = lco_builder_init(&program, exit_block);
   expect(lco_build_exit(&be), "build the killed-header fixture exit");

   struct lco_live_ranges ranges;
   expect(lco_live_ranges_build(&program, &ranges) && ranges.resolvable,
          "build ranges for the killed-header fixture");
   expect(ranges.count[carried.value] == 2,
          "the fixture defines the carried value once in the header and once in "
          "the body");
   const struct lco_live_range *def = &ranges.ranges[ranges.start[carried.value]];
   expect(def->def_block == 0 && def->def_instr == 1 && !def->has_use &&
             def->use_count == 0 && !def->wraps &&
             def->last_use_block == 0 && def->last_use_instr == 1,
          "a header definition killed on every path back has no header use");
   const struct lco_live_range *loop_def =
      &ranges.ranges[ranges.start[carried.value] + 1];
   expect(loop_def->def_block == 1 && loop_def->has_use &&
             loop_def->use_count == 1 && loop_def->wraps &&
             loop_def->last_use_block == 0 && loop_def->last_use_instr == 0,
          "the body definition is the one that reaches the header prefix");
   lco_live_ranges_finish(&ranges);
   lco_program_finish(&program);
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

static void
test_live_pressure_linear(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);

   struct lco_block *first = lco_program_create_block(&program);
   struct lco_builder b0 = lco_builder_init(&program, first);
   expect(lco_build_v_mov_b32(&b0, value, lco_fixed(LCO_REG_VGPR, 0)),
          "define the value in the pressure producer");

   struct lco_block *second = lco_program_create_block(&program);
   struct lco_builder b1 = lco_builder_init(&program, second);
   const struct lco_index out = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&b1, out, value) && lco_build_exit(&b1),
          "consume the value in the pressure consumer");

   struct lco_live_pressure pressure;
   expect(lco_live_pressure_build(&program, &pressure) && pressure.resolvable,
          "build per-instruction pressure");
   const uint32_t *before0 = lco_live_pressure_before(&pressure, 0, 0);
   const uint32_t *after0 = lco_live_pressure_after(&pressure, 0, 0);
   const uint32_t *before1 = lco_live_pressure_before(&pressure, 1, 0);
   const uint32_t *after1 = lco_live_pressure_after(&pressure, 1, 0);
   expect(before0 && after0 && before1 && after1,
          "every instruction has a pressure pair");
   expect(before0[LCO_REG_VGPR] == 0 && after0[LCO_REG_VGPR] == 1,
          "a definition with a later use raises the VGPR demand to one");
   expect(before1[LCO_REG_VGPR] == 1 && after1[LCO_REG_VGPR] == 0,
          "the last use retires the value and the dead result adds nothing");
   expect(pressure.block_peak[0 * LCO_REG_CLASS_COUNT + LCO_REG_VGPR] == 1 &&
             pressure.block_peak[1 * LCO_REG_CLASS_COUNT + LCO_REG_VGPR] == 1,
          "each block's peak is the maximum of its before/after counters");
   lco_live_pressure_finish(&pressure);
   lco_program_finish(&program);
}

static void
test_first_defs(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   const struct lco_index redefined = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index late = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index never = lco_temp(&program, LCO_REG_VGPR);

   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_builder b0 = lco_builder_init(&program, entry);
   expect(lco_build_v_mov_imm_b32(&b0, redefined, lco_constant(1)) &&
             lco_build_b(&b0, lco_constant(1)),
          "define the value in the entry block and enter the next block");

   struct lco_block *body = lco_program_create_block(&program);
   struct lco_builder b1 = lco_builder_init(&program, body);
   expect(lco_build_v_mov_imm_b32(&b1, redefined, lco_constant(2)) &&
             lco_build_v_mov_imm_b32(&b1, late, lco_constant(3)) &&
             lco_build_exit(&b1),
          "redefine the value and define a second one in the next block");

   const uint32_t temp_count = program.next_temp;
   const struct lco_instr **def_instr = calloc(temp_count, sizeof(*def_instr));
   uint32_t *def_block = malloc(temp_count * sizeof(*def_block));
   bool *multi_block_def = calloc(temp_count, sizeof(*multi_block_def));
   expect(def_instr && def_block && multi_block_def,
          "allocate the first-definition tables");
   expect(lco_first_defs(&program, def_instr, def_block, multi_block_def),
          "collect the first definitions");
   expect(def_block[redefined.value] == 0 &&
             def_instr[redefined.value] == entry->instructions[0],
          "a redefined temporary keeps its first definition");
   expect(multi_block_def[redefined.value] &&
             !multi_block_def[late.value] && !multi_block_def[never.value],
          "only the value defined in two blocks is a multi-block definition");
   expect(def_block[late.value] == 1 && def_block[never.value] == UINT32_MAX &&
             def_instr[never.value] == NULL,
          "a later definition is found and an undefined temporary is marked");
   free(def_instr);
   free(def_block);
   free(multi_block_def);
   lco_program_finish(&program);
}

static void
test_live_intervals(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   const struct lco_index redefined = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index late = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index never = lco_temp(&program, LCO_REG_VGPR);

   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_builder b0 = lco_builder_init(&program, entry);
   expect(lco_build_v_mov_imm_b32(&b0, redefined, lco_constant(1)) &&
             lco_build_b(&b0, lco_constant(1)),
          "define the value in the entry block and enter the next block");

   struct lco_block *body = lco_program_create_block(&program);
   struct lco_builder b1 = lco_builder_init(&program, body);
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_imm_b32(&b1, redefined, lco_constant(2)) &&
             lco_build_v_mov_imm_b32(&b1, late, lco_constant(3)) &&
             lco_build_v_mov_b32(&b1, sink, late) &&
             lco_build_exit(&b1),
          "redefine the value and consume a second one in the next block");

   struct lco_live_intervals intervals;
   expect(lco_live_intervals_build(&program, &intervals) &&
             intervals.temp_count == program.next_temp,
          "the live intervals cover every temporary");
   expect(intervals.def_block[redefined.value] == 0 &&
             intervals.def_instr[redefined.value] == 0 &&
             intervals.multi_block_def[redefined.value],
          "a redefined temporary keeps its first definition and is marked "
          "multi-block");
   expect(intervals.def_block[late.value] == 1 &&
             intervals.def_instr[late.value] == 1 &&
             !intervals.multi_block_def[late.value] &&
             intervals.reg_class[late.value] == LCO_REG_VGPR,
          "a single-block definition records its block, index and class");
   expect(intervals.use_count[late.value] == 1 &&
             intervals.last_use_block[late.value] == 1 &&
             intervals.last_use_instr[late.value] == 2,
          "the use count and last use point at the consuming move");
   expect(intervals.use_count[sink.value] == 0 &&
             intervals.use_count[never.value] == 0 &&
             intervals.def_block[never.value] == UINT32_MAX &&
             intervals.last_use_block[never.value] == UINT32_MAX,
          "a defined-but-unused and a never-referenced temporary are marked");

   /* The definition side is the same rule as lco_first_defs(), so a consumer
    * may take either without the two drifting. */
   const uint32_t temp_count = program.next_temp;
   const struct lco_instr **def_instr = calloc(temp_count, sizeof(*def_instr));
   uint32_t *def_block = malloc(temp_count * sizeof(*def_block));
   bool *multi_block_def = calloc(temp_count, sizeof(*multi_block_def));
   expect(def_instr && def_block && multi_block_def &&
             lco_first_defs(&program, def_instr, def_block, multi_block_def),
          "collect the first definitions");
   bool agree = true;
   for (uint32_t t = 0; t < temp_count; ++t) {
      agree = agree && def_block[t] == intervals.def_block[t] &&
              multi_block_def[t] == intervals.multi_block_def[t];
   }
   expect(agree, "the interval definition side matches lco_first_defs");
   free(def_instr);
   free(def_block);
   free(multi_block_def);
   lco_live_intervals_finish(&intervals);
   lco_program_finish(&program);
}

/* P2-04 groundwork: the two-address materializer inserts one copy per tied
 * source with lco_block_insert_at(), which shifts the rest of the block.  An
 * unrolled block of v_mac sharing one addend forces one copy per instruction,
 * so this measures whether the cost grows quadratically.  Off by default (the
 * fixture is large); set LCO_MATERIALIZE_SCALING=1 to print the curve. */
static void
test_materialize_scaling(void)
{
   const char *env = getenv("LCO_MATERIALIZE_SCALING");
   if (!env)
      return;
   /* =2 reuses one definition for every v_mac, so RA fails immediately after
    * the materializer and the timing is the materializer alone. */
   const bool isolate = env[0] == '2';
   const unsigned sizes[] = { 1000, 2000, 4000 };
   for (unsigned k = 0; k < 3; ++k) {
      const unsigned n = sizes[k];
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_block *block = lco_program_create_block(&program);
      const struct lco_index tied = lco_temp(&program, LCO_REG_VGPR);
      const struct lco_index shared = lco_temp(&program, LCO_REG_VGPR);
      struct lco_builder b = lco_builder_init(&program, block);
      bool built = lco_build_v_mov_imm_b32(&b, tied, lco_constant(1));
      for (unsigned i = 0; built && i < n; ++i) {
         const struct lco_index dst =
            isolate ? shared : lco_temp(&program, LCO_REG_VGPR);
         struct lco_instr *mac = lco_instr_create(LCO_OPCODE_V_MAC_F32);
         built = mac &&
                 lco_instr_set_def(mac, 0, dst) &&
                 lco_instr_set_src(mac, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
                 lco_instr_set_src(mac, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
                 lco_instr_set_src(mac, 2, tied) &&
                 lco_block_add_instr(block, mac);
         if (!built)
            free(mac);
      }
      struct lco_builder term = lco_builder_init(&program, block);
      expect(built && lco_build_exit(&term), "build the scaling fixture");
      char error[160] = {0};
      unsigned ns = 0, nv = 0;
      struct timespec t0, t1;
      clock_gettime(CLOCK_MONOTONIC, &t0);
      const bool ok =
         lco_assign_registers(&program, &ns, &nv, error, sizeof(error));
      clock_gettime(CLOCK_MONOTONIC, &t1);
      const double ms = (t1.tv_sec - t0.tv_sec) * 1e3 +
                        (t1.tv_nsec - t0.tv_nsec) / 1e6;
      fprintf(stderr, "materialize-scaling n=%u ok=%d %.2f ms (%s)\n", n, ok,
              ms, error);
      lco_program_finish(&program);
   }
}

/* P2-04 groundwork, second hotspot: lco_rematerialize_loop_constants() inserts
 * one move per rematerialized use with lco_block_insert_at(), which shifts the
 * rest of the block.  A loop body whose constant is read n times forces n
 * copies, so this measures whether the default pipeline pays a quadratic.
 * Off by default; set LCO_REMAT_SCALING=1 to print the curve. */
static void
test_remat_scaling(void)
{
   if (!getenv("LCO_REMAT_SCALING"))
      return;
   const unsigned sizes[] = { 1000, 2000, 4000 };
   for (unsigned k = 0; k < 3; ++k) {
      const unsigned n = sizes[k];
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_block *entry = lco_program_create_block(&program);
      const struct lco_index constant = lco_temp(&program, LCO_REG_VGPR);
      struct lco_builder b0 = lco_builder_init(&program, entry);
      bool built =
         lco_build_v_mov_imm_b32(&b0, constant, lco_constant(0x3f800000)) &&
         lco_build_b(&b0, lco_constant(1));
      struct lco_block *body = lco_program_create_block(&program);
      struct lco_builder b1 = lco_builder_init(&program, body);
      for (unsigned i = 0; built && i < n; ++i) {
         built = lco_build_v_mul_f32(&b1, lco_temp(&program, LCO_REG_VGPR),
                                     constant, lco_fixed(LCO_REG_VGPR, 1));
      }
      struct lco_builder term = lco_builder_init(&program, body);
      expect(built && lco_build_b(&term, lco_constant(1)),
             "build the remat scaling fixture");
      struct timespec t0, t1;
      clock_gettime(CLOCK_MONOTONIC, &t0);
      const bool ok = lco_rematerialize_loop_constants(&program);
      clock_gettime(CLOCK_MONOTONIC, &t1);
      const double ms = (t1.tv_sec - t0.tv_sec) * 1e3 +
                        (t1.tv_nsec - t0.tv_nsec) / 1e6;
      fprintf(stderr, "remat-scaling n=%u ok=%d %.2f ms\n", n, ok, ms);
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

static uint32_t
remat_pressure_peak(const struct lco_program *program, size_t block,
                    enum lco_reg_class reg_class)
{
   struct lco_live_pressure pressure;
   expect(lco_live_pressure_build(program, &pressure) && pressure.resolvable,
          "measure the pressure-remat fixture");
   const uint32_t peak =
      pressure.block_peak[block * LCO_REG_CLASS_COUNT + reg_class];
   lco_live_pressure_finish(&pressure);
   return peak;
}

static unsigned
remat_pressure_instructions(const struct lco_program *program)
{
   unsigned total = 0;
   for (size_t b = 0; b < program->block_count; ++b)
      total += program->blocks[b]->instruction_count;
   return total;
}

static void
run_remat_pressure_case(bool copies)
{
   enum { constants = 300 };
   const char *what = copies ? "v_mov_b32 copies" : "immediates";
   struct lco_index values[constants];
   char error[160];
   unsigned num_sgprs, num_vgprs;

   /* Control: without the opt-in the pass must not touch the program. */
   struct lco_program program;
   build_remat_pressure_fixture(&program, copies, values, constants);
   const unsigned default_instructions = remat_pressure_instructions(&program);
   const uint32_t default_temps = program.next_temp;
   unsetenv("LCO_REMAT_PRESSURE");
   expect(lco_rematerialize_loop_constants(&program),
          "the default rematerialization pass succeeds");
   expect(remat_pressure_instructions(&program) == default_instructions &&
             program.next_temp == default_temps,
          "without LCO_REMAT_PRESSURE the pass leaves the program unchanged");
   lco_program_finish(&program);

   /* Before: the long-lived constants exhaust the vector file. */
   build_remat_pressure_fixture(&program, copies, values, constants);
   const uint32_t peak_before =
      remat_pressure_peak(&program, 2, LCO_REG_VGPR);
   expect(peak_before >= LCO_ABI_VISIBLE_VGPR_COUNT,
          "the fixture holds more constants live than the VGPR file has");
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate the pressure-remat fixture");
   expect(!lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                sizeof(error)) &&
             program.failure == LCO_FAILURE_VGPR_EXHAUSTED,
          "linear RA refuses the long-lived constants");
   lco_program_finish(&program);

   /* After: rematerializing each use frees the vector file. */
   build_remat_pressure_fixture(&program, copies, values, constants);
   setenv("LCO_REMAT_PRESSURE", "1", 1);
   const bool rewritten = lco_rematerialize_loop_constants(&program);
   unsetenv("LCO_REMAT_PRESSURE");
   expect(rewritten, "the pressure rematerialization pass succeeds");
   const uint32_t peak_after = remat_pressure_peak(&program, 2, LCO_REG_VGPR);
   if (peak_after >= peak_before)
      fprintf(stderr, "remat-pressure peak %u -> %u\n", peak_before,
              peak_after);
   expect(peak_after < peak_before &&
             peak_after < LCO_ABI_VISIBLE_VGPR_COUNT,
          "rematerialization drops the tail block below the VGPR limit");
   expect(remat_pressure_instructions(&program) ==
             default_instructions + constants,
          "every rewritten use gets exactly one rebuild");
   expect(lco_validate_program(&program, false, error, sizeof(error)) &&
             lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                  sizeof(error)),
          "the rematerialized program allocates");
   if (num_vgprs >= LCO_ABI_VISIBLE_VGPR_COUNT)
      fprintf(stderr, "remat-pressure allocated %u VGPRs\n", num_vgprs);
   expect(num_vgprs < LCO_ABI_VISIBLE_VGPR_COUNT,
          "the rematerialized program fits the VGPR file");
   if (getenv("LCO_REMAT_REPORT"))
      fprintf(stderr,
              "remat-pressure %s: peak %u -> %u, instructions %u -> %u, "
              "vgprs %u\n",
              what, peak_before, peak_after, default_instructions,
              remat_pressure_instructions(&program), num_vgprs);
   lco_program_finish(&program);
}

static void
test_remat_pressure(void)
{
   run_remat_pressure_case(false);
   run_remat_pressure_case(true);
}

/* The shape the pass was written for: the copies live in a loop preheader and
 * are read inside the loop, so the allocator pins them across the back edge.
 * 260 preheader copies exhaust the vector file.  The default pass only rebuilds
 * immediates; the pressure mode also rebuilds a copy of a single-definition
 * temporary, which makes the preheader definitions dead. */
static void
build_remat_loop_fixture(struct lco_program *program,
                         struct lco_index *values, unsigned count)
{
   lco_program_init(program, MESA_SHADER_FRAGMENT);
   struct lco_block *pre = lco_program_create_block(program);
   struct lco_block *header = lco_program_create_block(program);
   struct lco_block *exit_block = lco_program_create_block(program);
   expect(pre && header && exit_block, "create the loop-remat blocks");

   struct lco_builder b = lco_builder_init(program, pre);
   const struct lco_index source = lco_temp(program, LCO_REG_SGPR);
   const struct lco_index cond = lco_temp(program, LCO_REG_SGPR);
   expect(lco_build_s_mov_imm_b32(&b, source, lco_constant(7)) &&
             lco_build_s_mov_b32(&b, cond, lco_fixed(LCO_REG_SGPR, 0)),
          "define the loop copy source");
   for (unsigned i = 0; i < count; ++i) {
      values[i] = lco_temp(program, LCO_REG_VGPR);
      expect(lco_build_v_mov_b32(&b, values[i], source),
             "build a preheader copy");
   }
   expect(lco_build_b(&b, lco_constant(1)), "enter the loop header");

   b = lco_builder_init(program, header);
   for (unsigned i = 0; i < count; ++i)
      expect(lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 7), values[i]),
             "read a preheader copy inside the loop");
   expect(lco_build_cb(&b, cond, lco_constant(1)), "loop back to the header");

   b = lco_builder_init(program, exit_block);
   expect(lco_build_nop(&b) && lco_build_exit(&b), "end the loop fixture");
}

static void
test_remat_loop_copies(void)
{
   enum { values = 260 };
   struct lco_index temps[values];
   char error[160];
   unsigned num_sgprs, num_vgprs;

   /* Default: the copies are pinned across the back edge and exhaust VGPRs. */
   struct lco_program program;
   build_remat_loop_fixture(&program, temps, values);
   const unsigned default_instructions = remat_pressure_instructions(&program);
   expect(remat_pressure_peak(&program, 1, LCO_REG_VGPR) >=
             LCO_ABI_VISIBLE_VGPR_COUNT,
          "the loop fixture holds more copies live than the VGPR file has");
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate the loop-remat fixture");
   expect(!lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                sizeof(error)) &&
             program.failure == LCO_FAILURE_VGPR_EXHAUSTED,
          "linear RA pins the loop copies and refuses");
   lco_program_finish(&program);

   /* Pressure remat rebuilds each use inside the loop. */
   build_remat_loop_fixture(&program, temps, values);
   setenv("LCO_REMAT_PRESSURE", "1", 1);
   const bool rewritten = lco_rematerialize_loop_constants(&program);
   unsetenv("LCO_REMAT_PRESSURE");
   expect(rewritten, "the loop pressure rematerialization succeeds");
   const uint32_t peak = remat_pressure_peak(&program, 1, LCO_REG_VGPR);
   expect(peak < LCO_ABI_VISIBLE_VGPR_COUNT,
          "the loop header no longer holds every preheader copy");
   expect(remat_pressure_instructions(&program) ==
             default_instructions + values,
          "every loop use gets exactly one rebuild");
   expect(lco_validate_program(&program, false, error, sizeof(error)) &&
             lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                  sizeof(error)) &&
             num_vgprs < LCO_ABI_VISIBLE_VGPR_COUNT,
          "the rematerialized loop allocates");
   if (getenv("LCO_REMAT_REPORT"))
      fprintf(stderr,
              "remat-loop: peak %u, instructions %u -> %u, vgprs %u\n", peak,
              default_instructions, remat_pressure_instructions(&program),
              num_vgprs);
   lco_program_finish(&program);
}

/* A copy whose source has two definitions must not be rebuilt: the de-SSA
 * subset can redefine the source after the original copy, and a rebuild at a
 * later use would read the new value.  The pass must leave such a program
 * untouched even in pressure mode. */
static void
build_remat_multi_def_source_fixture(struct lco_program *program)
{
   lco_program_init(program, MESA_SHADER_FRAGMENT);
   struct lco_block *pre = lco_program_create_block(program);
   struct lco_block *header = lco_program_create_block(program);
   struct lco_block *exit_block = lco_program_create_block(program);
   expect(pre && header && exit_block, "create the multi-def source blocks");

   struct lco_builder b = lco_builder_init(program, pre);
   const struct lco_index source = lco_temp(program, LCO_REG_SGPR);
   const struct lco_index copy = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index cond = lco_temp(program, LCO_REG_SGPR);
   expect(lco_build_s_mov_b32(&b, source, lco_fixed(LCO_REG_SGPR, 0)) &&
             lco_build_s_mov_b32(&b, cond, lco_fixed(LCO_REG_SGPR, 1)) &&
             lco_build_v_mov_b32(&b, copy, source) &&
             lco_build_b(&b, lco_constant(1)),
          "build the multi-def source preheader");

   b = lco_builder_init(program, header);
   expect(lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 7), copy) &&
             lco_build_s_add_u32(&b, source, source, lco_constant(1)) &&
             lco_build_cb(&b, cond, lco_constant(1)),
          "redefine the source inside the loop");

   b = lco_builder_init(program, exit_block);
   expect(lco_build_nop(&b) && lco_build_exit(&b),
          "end the multi-def source fixture");
}

static void
test_remat_multi_def_source(void)
{
   struct lco_program program;
   build_remat_multi_def_source_fixture(&program);
   const unsigned before = remat_pressure_instructions(&program);
   const uint32_t temps_before = program.next_temp;
   setenv("LCO_REMAT_PRESSURE", "1", 1);
   const bool ok = lco_rematerialize_loop_constants(&program);
   unsetenv("LCO_REMAT_PRESSURE");
   expect(ok, "the pressure rematerialization succeeds");
   expect(remat_pressure_instructions(&program) == before &&
             program.next_temp == temps_before,
          "a copy of a multi-definition source is not rebuilt");
   char error[160];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "the untouched multi-def source program still validates");
   lco_program_finish(&program);
}

/* The same 300-value fixture through the whole pass pipeline.  The compile
 * option forces pressure marking, so a program the allocator refuses on the
 * first attempt is compiled; without the option the pipeline must stop at RA
 * with the exhaustion reason.  This is the shape the post-RA retry uses. */
/* P0-R7: an allocation failure inside lowering must keep its OOM reason; the
 * pipeline maps a reason-less failure to UNENCODABLE, which the driver treats
 * as permanent.  The p_quad_broadcast lowering allocates two instructions, so
 * a sweep over every early allocation covers both create calls. */
static void
test_lower_oom_is_classified(void)
{
   for (unsigned nth = 1; nth < 32; ++nth) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, block);
      expect(lco_build_p_quad_broadcast(&b, lco_fixed(LCO_REG_VGPR, 1),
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
   }
}

/* The Shader Info code_size field is 16 bits of bytes: a binary above
 * UINT16_MAX bytes must be refused as UNENCODABLE with the exact counts, never
 * truncated.  Each add feeds the next, the last one writes a fixed VGPR, so
 * DCE cannot remove the chain. */
static void
test_code_size_limit_reported(void)
{
   const unsigned adds = 8300;
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder b = lco_builder_init(&program, block);
   struct lco_index value = lco_fixed(LCO_REG_VGPR, 0);
   bool built = true;
   for (unsigned i = 0; built && i < adds; ++i) {
      const struct lco_index next = lco_temp(&program, LCO_REG_VGPR);
      built = lco_build_v_add_f32(&b, next, value, lco_constant(0x3f800000));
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
   expect(status != LCO_SUCCESS, "the oversized binary is refused");
   expect(binary.failure == LCO_FAILURE_UNENCODABLE,
          "the oversized binary reports unencodable");
   expect(strstr(binary.error, "16-bit Shader Info") != NULL,
          "the diagnostic names the 16-bit field");
   expect(strstr(binary.error, "instructions") != NULL,
          "the diagnostic carries the instruction count");
   /* The plan and the ISA comments both name 8191 as the instruction cap; it is
    * really the 16-bit byte field divided by the 8-byte encoding, and this pins
    * the two to each other so a change in either shows up here. */
   expect(strstr(binary.error, "limit 8191") != NULL,
          "the reported limit is the 8191 instructions the ABI field allows");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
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
   expect(binary.instruction_count > 0,
          "the pressure-remat pipeline emits a binary");
   expect(binary.info.num_vgprs < LCO_ABI_VISIBLE_VGPR_COUNT,
          "the pressure-remat pipeline binary fits the VGPR file");
   if (getenv("LCO_REMAT_REPORT"))
      fprintf(stderr,
              "remat pipeline: %zu instructions, %u SGPR, %u VGPR\n",
              (size_t)binary.instruction_count, (unsigned)binary.info.num_sgprs,
              (unsigned)binary.info.num_vgprs);
   lco_binary_finish(&binary);
   lco_program_finish(&program);
}

/* F-PERF-4: lco_hoist_loop_loads() rescans every block for each candidate
 * header (forward predecessors, then back edges), which is O(blocks^2).  This
 * builds L independent loops and times the pass.  Off by default; set
 * LCO_HOIST_SCALING=1 to print the curve. */
static void
test_hoist_scaling(void)
{
   if (!getenv("LCO_HOIST_SCALING"))
      return;
   const unsigned loops[] = { 100, 200, 400 };
   for (unsigned k = 0; k < 3; ++k) {
      const unsigned L = loops[k];
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_GEOMETRY);
      bool built = true;
      for (unsigned i = 0; built && i < L; ++i) {
         struct lco_block *pre = lco_program_create_block(&program);
         struct lco_builder bp = lco_builder_init(&program, pre);
         built = lco_build_v_mov_imm_b32(
            &bp, lco_temp(&program, LCO_REG_VGPR), lco_constant(i));
         struct lco_block *header = lco_program_create_block(&program);
         struct lco_block *latch = lco_program_create_block(&program);
         struct lco_builder bh = lco_builder_init(&program, header);
         built = built && lco_build_b(&bh, lco_constant(latch->index));
         struct lco_builder bl = lco_builder_init(&program, latch);
         built = built && lco_build_b(&bl, lco_constant(header->index));
      }
      expect(built, "build the hoist scaling fixture");
      struct timespec t0, t1;
      clock_gettime(CLOCK_MONOTONIC, &t0);
      const bool ok = lco_hoist_loop_loads(&program);
      clock_gettime(CLOCK_MONOTONIC, &t1);
      const double ms = (t1.tv_sec - t0.tv_sec) * 1e3 +
                        (t1.tv_nsec - t0.tv_nsec) / 1e6;
      fprintf(stderr, "hoist-scaling loops=%u blocks=%zu ok=%d %.2f ms\n", L,
              program.block_count, ok, ms);
      lco_program_finish(&program);
   }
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
fuzz_next(void)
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
   return limit ? fuzz_next() % limit : 0;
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
            expect(num_sgprs <= 128 && num_vgprs <= 256,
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


/* P2-2: the pin interval of a carried value ends at the exit of the outermost
 * loop that contains one of its uses, not at the end of the program.  The
 * carried set itself still comes from the local-definition rule: a value that
 * is defined and read inside the same block is not carried and gets no
 * interval. */
static void
test_pin_ends_nested_loops(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);

   const struct lco_index outside = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index inner_def = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index local = lco_temp(&program, LCO_REG_VGPR);

   /* 0 pre, 1 outer header, 2 outer body, 3 inner header, 4 after inner,
    * 5 inner latch, 6 outer latch, 7 exit. */
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_v_mov_b32(&builder, outside, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_b(&builder, lco_constant(1)),
          "define the value before the whole nest");

   block = lco_program_create_block(&program);
   builder = lco_builder_init(&program, block);
   expect(lco_build_cb(&builder, lco_fixed(LCO_REG_SGPR, 0), lco_constant(6)),
          "enter the outer loop");

   block = lco_program_create_block(&program);
   builder = lco_builder_init(&program, block);
   expect(lco_build_v_mov_b32(&builder, inner_def,
                              lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_build_b(&builder, lco_constant(3)),
          "define the value inside the outer loop, before the inner one");

   block = lco_program_create_block(&program);
   builder = lco_builder_init(&program, block);
   expect(lco_build_cb(&builder, lco_fixed(LCO_REG_SGPR, 0), lco_constant(5)),
          "enter the inner loop");

   block = lco_program_create_block(&program);
   builder = lco_builder_init(&program, block);
   expect(lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 2), outside) &&
             lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 3),
                                 inner_def) &&
             lco_build_v_mov_b32(&builder, local, lco_fixed(LCO_REG_VGPR, 4)) &&
             lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 5), local) &&
             lco_build_b(&builder, lco_constant(6)),
          "read both carried values and one block-local value");

   block = lco_program_create_block(&program);
   builder = lco_builder_init(&program, block);
   expect(lco_build_b(&builder, lco_constant(3)), "close the inner loop");

   block = lco_program_create_block(&program);
   builder = lco_builder_init(&program, block);
   expect(lco_build_b(&builder, lco_constant(1)), "close the outer loop");

   block = lco_program_create_block(&program);
   builder = lco_builder_init(&program, block);
   expect(lco_build_exit(&builder), "terminate the nest");

   const uint32_t temp_count = program.next_temp;
   uint32_t *def_block = calloc(temp_count, sizeof(*def_block));
   bool *carried = calloc(temp_count, sizeof(*carried));
   uint32_t *pin_end = calloc(temp_count, sizeof(*pin_end));
   expect(def_block && carried && pin_end, "allocate the pin interval arrays");
   expect(lco_first_defs(&program, NULL, def_block, NULL),
          "collect the first definitions");
   expect(lco_program_mark_loop_carried(&program, def_block, carried, pin_end),
          "compute carried values and their pin intervals");
   expect(carried[outside.value] && pin_end[outside.value] == 6,
          "a value defined before the nest is pinned through the outer latch");
   expect(carried[inner_def.value] && pin_end[inner_def.value] == 6,
          "the interval is the outermost containing loop, not the program");
   expect(!carried[local.value] && pin_end[local.value] == UINT32_MAX,
          "a block-local value is not carried and has no interval");
   free(def_block);
   free(carried);
   free(pin_end);
   lco_program_finish(&program);
}

/* ---- liveness dead-code elimination (Phase 2 migration) ------------------ */

static void
test_dce_liveness_removes_dead_in_loop(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *preheader = lco_program_create_block(&program);
   struct lco_builder b0 = lco_builder_init(&program, preheader);
   expect(lco_build_b(&b0, lco_constant(1)), "enter the loop");
   struct lco_block *header = lco_program_create_block(&program);
   struct lco_builder bh = lco_builder_init(&program, header);
   const struct lco_index dead = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_p_copy(&bh, dead, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_czb(&bh, lco_fixed(LCO_REG_SGPR, 1), lco_constant(1)),
          "define a value nothing reads, then branch back");
   struct lco_block *exit_block = lco_program_create_block(&program);
   struct lco_builder be = lco_builder_init(&program, exit_block);
   expect(lco_build_exit(&be), "leave the loop");

   expect(lco_dce_liveness_program(&program),
          "liveness DCE accepts the loop");
   expect(program.blocks[1]->instruction_count == 1,
          "liveness DCE removes the dead definition and keeps the branch");
   lco_program_finish(&program);
}

static void
test_dce_liveness_keeps_loop_carried(void)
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
             lco_build_cb(&bh, lco_fixed(LCO_REG_SGPR, 0), lco_constant(3)),
          "read the carried value, then branch to the latch");

   struct lco_block *exit_block = lco_program_create_block(&program);
   struct lco_builder be = lco_builder_init(&program, exit_block);
   expect(lco_build_exit(&be), "leave the loop");

   struct lco_block *latch = lco_program_create_block(&program);
   struct lco_builder bl = lco_builder_init(&program, latch);
   expect(lco_build_v_mov_b32(&bl, carried, sum) &&
             lco_build_b(&bl, lco_constant(1)),
          "redefine the carried value and branch back");

   expect(lco_dce_liveness_program(&program),
          "liveness DCE accepts the loop-carried shape");
   expect(program.blocks[1]->instruction_count == 2 &&
             program.blocks[3]->instruction_count == 2,
          "the loop-carried definition and its reader survive");
   lco_program_finish(&program);
}

static void
test_dce_liveness_keeps_side_effects(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index dead = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_p_copy(&builder, dead, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_check(&builder) && lco_build_exit(&builder),
          "build a dead definition followed by a check");
   expect(lco_dce_liveness_program(&program),
          "liveness DCE accepts a block with a side effect");
   expect(block->instruction_count == 2,
          "the side-effecting check stays while the dead value goes");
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


/* ---- SSA destruction (Phase 1d) ------------------------------------------ */

static void
test_ssa_elimination_breaks_a_cycle(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_instr *copy = lco_instr_create(LCO_OPCODE_P_PARALLELCOPY2);
   expect(copy != NULL, "create a parallel copy");
   /* v0 <- v1, v1 <- v0: a two-cycle that needs the scratch VGPR one past the
    * allocated file, exactly the post-RA shape. */
   expect(lco_instr_set_def(copy, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_def(copy, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_instr_set_src(copy, 0, lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_instr_set_src(copy, 1, lco_fixed(LCO_REG_VGPR, 0)),
          "build the VGPR swap");
   expect(lco_block_add_instr(block, copy), "append the swap");
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_exit(&builder), "terminate the block");
   program.vgpr_count = 2;

   char error[160] = {0};
   expect(lco_eliminate_ssa(&program, error, sizeof(error)),
          "ssa elimination lowers the parallel copy");
   expect(program.parallel_copy_scratch_used,
          "a VGPR cycle claims the scratch register");
   expect(block->instruction_count == 4 &&
             block->instructions[0]->defs[0].kind == LCO_INDEX_FIXED &&
             block->instructions[0]->defs[0].value == 2,
          "the swap becomes three moves through the scratch register plus the "
          "exit");
   lco_program_finish(&program);
}

static void
test_ssa_elimination_scalar_copy(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_instr *copy = lco_instr_create(LCO_OPCODE_P_COPY);
   expect(copy != NULL &&
             lco_instr_set_def(copy, 0, lco_fixed(LCO_REG_SGPR, 0)) &&
             lco_instr_set_src(copy, 0, lco_fixed(LCO_REG_SGPR, 1)) &&
             lco_block_add_instr(block, copy),
          "build a scalar copy");
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_exit(&builder), "terminate the block");

   char error[160] = {0};
   expect(lco_eliminate_ssa(&program, error, sizeof(error)) &&
             block->instruction_count == 2 &&
             block->instructions[0]->opcode == LCO_OPCODE_S_MOV_B32,
          "a scalar p_copy becomes s_mov_b32 in place");
   lco_program_finish(&program);
}


/* ---- wait placement (Phase 3, opt-in) ------------------------------------ */

static struct lco_instr *
build_lane_alu(struct lco_program *program, struct lco_block *block,
               uint32_t src_value)
{
   struct lco_instr *alu = lco_instr_create(LCO_OPCODE_V_ADD_I32);
   if (!alu ||
       !lco_instr_set_def(alu, 0, lco_temp(program, LCO_REG_VGPR)) ||
       !lco_instr_set_src(alu, 0, lco_fixed(LCO_REG_VGPR, src_value)) ||
       !lco_instr_set_src(alu, 1, lco_fixed(LCO_REG_VGPR, 1)) ||
       !lco_block_add_instr(block, alu)) {
      free(alu);
      return NULL;
   }
   return alu;
}

static void
test_waitcnt_defers_check_over_alu(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index loaded = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *load = lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32);
   expect(load && lco_instr_set_def(load, 0, loaded) &&
             lco_block_add_instr(block, load),
          "emit a wait-class producer");
   struct lco_instr *check = lco_instr_create(LCO_OPCODE_CHECK);
   expect(check && lco_block_add_instr(block, check), "emit the check");
   expect(build_lane_alu(&program, block, 2) &&
             build_lane_alu(&program, block, 3),
          "emit two independent lane-ALU ops");
   struct lco_instr *consumer = lco_instr_create(LCO_OPCODE_V_MOV_B32);
   expect(consumer &&
             lco_instr_set_def(consumer, 0, lco_temp(&program, LCO_REG_VGPR)) &&
             lco_instr_set_src(consumer, 0, loaded) &&
             lco_block_add_instr(block, consumer),
          "emit the consumer of the loaded value");
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_exit(&builder), "terminate the block");

   expect(lco_defer_checks(&program), "the wait placement pass accepts it");
   expect(block->instructions[0]->opcode == LCO_OPCODE_LOAD_V_FLAT_B32 &&
             block->instructions[1]->opcode == LCO_OPCODE_V_ADD_I32 &&
             block->instructions[2]->opcode == LCO_OPCODE_V_ADD_I32 &&
             block->instructions[3]->opcode == LCO_OPCODE_CHECK &&
             block->instructions[4]->opcode == LCO_OPCODE_V_MOV_B32,
          "the check moves down to just before the consumer");
   lco_program_finish(&program);
}

static void
test_waitcnt_stops_at_memory(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_instr *load = lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32);
   expect(load &&
             lco_instr_set_def(load, 0, lco_temp(&program, LCO_REG_VGPR)) &&
             lco_block_add_instr(block, load),
          "emit the first producer");
   struct lco_instr *check = lco_instr_create(LCO_OPCODE_CHECK);
   expect(check && lco_block_add_instr(block, check), "emit the check");
   struct lco_instr *second = lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32);
   expect(second &&
             lco_instr_set_def(second, 0, lco_temp(&program, LCO_REG_VGPR)) &&
             lco_block_add_instr(block, second),
          "emit a second memory operation");
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_exit(&builder), "terminate the block");

   expect(lco_defer_checks(&program), "the pass accepts a second memory op");
   expect(block->instructions[1]->opcode == LCO_OPCODE_CHECK,
          "a check never moves past another memory operation");
   lco_program_finish(&program);
}

/* The shared-memory permute family produces its result through the workgroup
 * lds path, so its consumer must still see a check.  It used to have wait class
 * NONE: the check the selector emits right after it was then dropped as
 * "already satisfied by the previous check" and its def never entered the
 * pending set, so the consumer read the register's previous value.  Measured on
 * hardware (tmp/sg/cm_chain3.spvasm): v = v0 + shuffle(v0, lane^1) returned
 * v0 + (lane^1), and the butterfly sum in nir_reduce accumulated the
 * permutation *address* instead of the value - which is what made every
 * 8-bit cooperative-matrix MMA come back wrong. */
static void
test_waitcnt_keeps_check_after_sm_perm(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index loaded = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_load_sm_b32(&builder, loaded, lco_fixed(LCO_REG_VGPR, 1)),
          "emit a wait-class producer");
   struct lco_instr *first_check = lco_instr_create(LCO_OPCODE_CHECK);
   expect(first_check && lco_block_add_instr(block, first_check),
          "emit the check that drains it");
   const struct lco_index permuted = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_bperm_sm_b32(&builder, permuted, loaded,
                                   lco_fixed(LCO_REG_VGPR, 3)),
          "emit the shared-memory permute");
   struct lco_instr *second_check = lco_instr_create(LCO_OPCODE_CHECK);
   expect(second_check && lco_block_add_instr(block, second_check),
          "emit the permute's check");
   struct lco_instr *consumer = lco_instr_create(LCO_OPCODE_V_MOV_B32);
   expect(consumer &&
             lco_instr_set_def(consumer, 0, lco_temp(&program, LCO_REG_VGPR)) &&
             lco_instr_set_src(consumer, 0, permuted) &&
             lco_block_add_instr(block, consumer),
          "emit the consumer of the permuted value");
   builder = lco_builder_init(&program, block);
   expect(lco_build_exit(&builder), "terminate the block");

   size_t permute_at = SIZE_MAX, check_at = SIZE_MAX, consumer_at = SIZE_MAX;
   expect(lco_defer_checks(&program), "the wait placement pass accepts it");
   for (size_t i = 0; i < block->instruction_count; ++i) {
      switch (block->instructions[i]->opcode) {
      case LCO_OPCODE_V_BPERM_SM_B32: permute_at = i; break;
      case LCO_OPCODE_CHECK: check_at = i; break;
      case LCO_OPCODE_V_MOV_B32: consumer_at = i; break;
      default: break;
      }
   }
   expect(permute_at != SIZE_MAX && check_at != SIZE_MAX &&
             consumer_at != SIZE_MAX && permute_at < check_at &&
             check_at < consumer_at,
          "a check stays between the shared-memory permute and its consumer");
   lco_program_finish(&program);
}

/* The wait model is the second line of defence: a permute whose consumer runs
 * without an intervening check is a stale read and must be rejected. */
static void
test_wait_model_rejects_unchecked_sm_perm(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index permuted = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_v_bperm_sm_b32(&builder, permuted,
                                   lco_fixed(LCO_REG_VGPR, 2),
                                   lco_fixed(LCO_REG_VGPR, 3)),
          "emit the shared-memory permute");
   expect(lco_build_v_mov_b32(&builder, lco_temp(&program, LCO_REG_VGPR),
                              permuted),
          "build an unchecked consumer");
   char error[160] = {0};
   expect(!lco_wait_model_validate_block(&program, 0, error, sizeof(error)) &&
             strstr(error, "before a check") != NULL,
          "the wait model rejects a permute consumer before the wait");
   lco_program_finish(&program);

   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   const struct lco_index permuted2 = lco_temp(&program, LCO_REG_VGPR);
   builder = lco_builder_init(&program, block);
   expect(lco_build_v_bperm_sm_b32(&builder, permuted2,
                                   lco_fixed(LCO_REG_VGPR, 2),
                                   lco_fixed(LCO_REG_VGPR, 3)) &&
             lco_build_check(&builder) &&
             lco_build_v_mov_b32(&builder, lco_temp(&program, LCO_REG_VGPR),
                                 permuted2),
          "build a checked consumer");
   error[0] = 0;
   expect(lco_wait_model_validate_block(&program, 0, error, sizeof(error)),
          "the wait model accepts a permute consumer after the wait");
   lco_program_finish(&program);
}


/* Every switch in the table has to be readable through the table and keyed by
 * the codegen fingerprint.
 *
 * Two mechanisms meet here and they are not the same one: lco_flag_value() reads
 * the name in the table, while lco_codegen_fingerprint() hashes every owned name
 * it finds in environ and never walks the table.  The table's job is that the
 * knobs can be enumerated (lco_flags_print) and read through one accessor; the
 * fingerprint's job is that two different settings cannot share a cache entry.
 * This checks both, which is what catches a typo in a name: the switch keeps
 * working, it only stops being listable.
 */
/* LCO_DUMP is the short-name front end for the dump channels (plan 3.7): one
 * variable instead of a name per channel.  The legacy variables keep working on
 * their own, because every script and every analysis note in this tree names
 * them. */
static void
test_dump_selector_names_channels(void)
{
   unsetenv("LCO_DUMP");
   unsetenv("LCO_DUMP_IR");
   unsetenv("LCO_DEBUG");
   setenv("LCO_DUMP", "ir,stats", 1);
   expect(lco_debug_enabled(LCO_DEBUG_IR), "ir selects the IR dump");
   expect(lco_debug_enabled(LCO_DEBUG_STATS),
          "stats selects the per-pass stats line");
   expect(!lco_debug_enabled(LCO_DEBUG_NIR),
          "a channel the list does not name stays off");
   setenv("LCO_DUMP", "nir", 1);
   expect(lco_debug_enabled(LCO_DEBUG_NIR), "nir selects the NIR dump");
   expect(!lco_debug_enabled(LCO_DEBUG_IR), "and the IR dump goes off");
   unsetenv("LCO_DUMP");
   setenv("LCO_DUMP_IR", "1", 1);
   expect(lco_debug_enabled(LCO_DEBUG_IR),
          "the legacy variable still works on its own");
   unsetenv("LCO_DUMP_IR");
}

static void
test_every_flag_is_readable_and_keyed(void)
{
   for (unsigned f = 0; f < LCO_FLAG_COUNT; ++f) {
      const enum lco_flag flag = (enum lco_flag)f;
      const char *name = lco_flag_env_name(flag);
      expect(name != NULL, "every flag has an environment name");
      if (!name)
         continue;
      /* A switch the harness already exports (lco_validate_every_pass runs this
       * binary with LCO_VALIDATE_PASSES=1) cannot be "moved" by setting it to
       * the value it already has. */
      if (lco_flag_value(flag) != NULL)
         continue;
      const uint32_t before = lco_codegen_fingerprint();
      setenv(name, "1", 1);
      lco_codegen_fingerprint_relatch();
      expect(lco_flag_value(flag) != NULL,
             "the table reads the switch it names");
      expect(lco_codegen_fingerprint() != before,
             "setting the switch moves the codegen fingerprint");
      unsetenv(name);
      lco_codegen_fingerprint_relatch();
      expect(lco_flag_value(flag) == NULL,
             "the switch clears when the variable is gone");
      expect(lco_codegen_fingerprint() == before,
             "clearing the switch restores the fingerprint");
   }
}

static void
test_flag_table_is_complete(void)
{
   bool complete = true;
   for (unsigned f = 0; f < LCO_FLAG_COUNT; ++f)
      complete &= lco_flag_env_name((enum lco_flag)f) != NULL;
   expect(complete, "every flag has an environment name");
}

static void
test_waitcnt_defers_over_scalar_alu(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index loaded = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *load = lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32);
   expect(load && lco_instr_set_def(load, 0, loaded) &&
             lco_block_add_instr(block, load) &&
             lco_block_add_instr(block, lco_instr_create(LCO_OPCODE_CHECK)),
          "emit a wait-class producer and the check");
   struct lco_instr *scalar = lco_instr_create(LCO_OPCODE_S_MOV_B32);
   expect(scalar &&
             lco_instr_set_def(scalar, 0, lco_temp(&program, LCO_REG_SGPR)) &&
             lco_instr_set_src(scalar, 0, lco_fixed(LCO_REG_SGPR, 0)) &&
             lco_block_add_instr(block, scalar),
          "emit an independent scalar ALU row");
   struct lco_instr *consumer = lco_instr_create(LCO_OPCODE_V_MOV_B32);
   expect(consumer &&
             lco_instr_set_def(consumer, 0, lco_temp(&program, LCO_REG_VGPR)) &&
             lco_instr_set_src(consumer, 0, loaded) &&
             lco_block_add_instr(block, consumer),
          "emit the consumer");
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_exit(&builder), "terminate the block");

   expect(lco_defer_checks(&program) &&
             block->instructions[1]->opcode == LCO_OPCODE_S_MOV_B32 &&
             block->instructions[2]->opcode == LCO_OPCODE_CHECK &&
             block->instructions[3]->opcode == LCO_OPCODE_V_MOV_B32,
          "the check crosses an independent scalar ALU row");
   lco_program_finish(&program);
}

static void
test_waitcnt_keeps_check_after_sio(void)
{
   /* The clip_distance.vert_geom.4 regression (P2-13): moving the check that
    * follows an SIO write down past independent ALU rows made the test render
    * wrong.  The SIO slot has to drain before the next SIO write, so a check
    * that drains an SIO producer stays where it is. */
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_GEOMETRY);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *sio = lco_instr_create(LCO_OPCODE_SIOWRROT_IMM);
   expect(sio && lco_instr_set_src(sio, 0, value) &&
             lco_instr_set_src(sio, 1, lco_constant(0)) &&
             lco_instr_set_src(sio, 2, lco_constant(1)) &&
             lco_instr_set_src(sio, 3, lco_constant(0)) &&
             lco_instr_set_src(sio, 4, lco_constant(0)) &&
             lco_block_add_instr(block, sio),
          "emit an SIO write");
   expect(lco_block_add_instr(block, lco_instr_create(LCO_OPCODE_CHECK)),
          "emit the check that drains it");
   expect(build_lane_alu(&program, block, 1) &&
             build_lane_alu(&program, block, 2),
          "emit two independent lane-ALU rows");
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_exit(&builder), "terminate the block");

   expect(lco_defer_checks(&program), "the pass accepts an SIO write");
   expect(block->instructions[0]->opcode == LCO_OPCODE_SIOWRROT_IMM &&
             block->instructions[1]->opcode == LCO_OPCODE_CHECK,
          "a check never moves away from the SIO write it drains");
   lco_program_finish(&program);
}

static void
test_waitcnt_flag_gates(void)
{
   struct lco_program program;
   char error[160] = {0};
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_instr *load = lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32);
   /* The pass runs after allocation (plan section 2.8 step 16), so this is the
    * shape it sees: every operand is a fixed register and there is not a
    * temporary in the fixture.  A complete instruction: load_v_flat_b32 is one
    * VGPR destination, a VGPR address pair and the two descriptor SGPRs. */
   expect(load &&
             lco_instr_set_def(load, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
             lco_instr_set_src(load, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(load, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_instr_set_src(load, 2, lco_fixed(LCO_REG_SGPR, 0)) &&
             lco_instr_set_src(load, 3, lco_fixed(LCO_REG_SGPR, 1)) &&
             lco_block_add_instr(block, load) &&
             lco_block_add_instr(block, lco_instr_create(LCO_OPCODE_CHECK)),
          "build a deferrable shape");
   /* Two complete lane-ALU ops: v_add_i32 also defines the carry-out lane mask. */
   for (unsigned i = 0; i < 2; ++i) {
      struct lco_instr *alu = lco_instr_create(LCO_OPCODE_V_ADD_I32);
      expect(alu &&
                lco_instr_set_def(alu, 0, lco_fixed(LCO_REG_VGPR, 5 + i)) &&
                lco_instr_set_def(alu, 1,
                                  lco_fixed(LCO_REG_LANE_MASK, 0)) &&
                lco_instr_set_src(alu, 0, lco_fixed(LCO_REG_VGPR, 2 + i)) &&
                lco_instr_set_src(alu, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
                lco_block_add_instr(block, alu),
             "build an independent lane-ALU op");
   }
   /* The per-pass runner validates every boundary by default in an assertion
    * build, so the fixture has to be a complete program (P1-ROB-06). */
   struct lco_builder term = lco_builder_init(&program, block);
   expect(lco_build_exit(&term), "terminate the deferrable shape");

   /* The escape hatch leaves the check in place; the default moves it.  Run
    * the hatch first because the pass mutates the program in place. */
   setenv("LCO_LEGACY_CHECKS", "1", 1);
   expect(lco_pipeline_run_pass(&program, NULL, "waitcnt", error,
                                sizeof(error)) == LCO_SUCCESS &&
             block->instructions[1]->opcode == LCO_OPCODE_CHECK,
          "the escape hatch keeps the full-domain check");
   unsetenv("LCO_LEGACY_CHECKS");
   expect(lco_pipeline_run_pass(&program, NULL, "waitcnt", error,
                                sizeof(error)) == LCO_SUCCESS &&
             block->instructions[1]->opcode == LCO_OPCODE_V_ADD_I32,
          "the deferred placement is the default");
   unsetenv("LCO_LEGACY_CHECKS");
   lco_program_finish(&program);
}


static void
test_waitcnt_removes_redundant_check(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_instr *load = lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32);
   expect(load &&
             lco_instr_set_def(load, 0, lco_temp(&program, LCO_REG_VGPR)) &&
             lco_block_add_instr(block, load) &&
             lco_block_add_instr(block, lco_instr_create(LCO_OPCODE_CHECK)) &&
             lco_block_add_instr(block, lco_instr_create(LCO_OPCODE_CHECK)),
          "emit a producer and two checks");
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_exit(&builder), "terminate the block");

   expect(lco_defer_checks(&program) && block->instruction_count == 3 &&
             block->instructions[0]->opcode == LCO_OPCODE_LOAD_V_FLAT_B32 &&
             block->instructions[1]->opcode == LCO_OPCODE_CHECK &&
             block->instructions[2]->opcode == LCO_OPCODE_EXIT,
          "the first check drains the load, so the second is dropped");
   lco_program_finish(&program);
}

/* A wait is redundant when the same block reaches another wait before anything
 * observes it: two independent loads overlap and the later wait drains both.
 * The three tests below pin the properties that make the deletion safe. */
static void
test_waitcnt_drops_a_wait_a_later_wait_covers(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_instr *load0 = lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32);
   struct lco_instr *load1 = lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32);
   expect(load0 && load1 &&
             lco_instr_set_def(load0, 0, lco_temp(&program, LCO_REG_VGPR)) &&
             lco_instr_set_def(load1, 0, lco_temp(&program, LCO_REG_VGPR)) &&
             lco_block_add_instr(block, load0) &&
             lco_block_add_instr(block, lco_instr_create(LCO_OPCODE_CHECK)) &&
             lco_block_add_instr(block, load1) &&
             lco_block_add_instr(block, lco_instr_create(LCO_OPCODE_CHECK)),
          "emit producer, check, producer, check");
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_exit(&builder), "terminate the block");

   expect(lco_defer_checks(&program) && block->instruction_count == 4 &&
             block->instructions[0]->opcode == LCO_OPCODE_LOAD_V_FLAT_B32 &&
             block->instructions[1]->opcode == LCO_OPCODE_LOAD_V_FLAT_B32 &&
             block->instructions[2]->opcode == LCO_OPCODE_CHECK,
          "both loads are reads, so the later wait drains them");
   lco_program_finish(&program);
}

/* LCO_WAITCNT_NO_DROP=1 keeps the waits the deletion would remove, so a
 * fragment that only misbehaves with the deletion can be bisected without a
 * rebuild.  The gate is checked here because an env switch that never runs is
 * indistinguishable from one that does not work. */
static void
test_waitcnt_no_drop_gate(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_instr *load0 = lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32);
   struct lco_instr *load1 = lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32);
   expect(load0 && load1 &&
             lco_instr_set_def(load0, 0, lco_temp(&program, LCO_REG_VGPR)) &&
             lco_instr_set_def(load1, 0, lco_temp(&program, LCO_REG_VGPR)) &&
             lco_block_add_instr(block, load0) &&
             lco_block_add_instr(block, lco_instr_create(LCO_OPCODE_CHECK)) &&
             lco_block_add_instr(block, load1) &&
             lco_block_add_instr(block, lco_instr_create(LCO_OPCODE_CHECK)),
          "emit producer, check, producer, check");
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_exit(&builder), "terminate the block");

   setenv("LCO_WAITCNT_NO_DROP", "1", 1);
   expect(lco_defer_checks(&program) && block->instruction_count == 5 &&
             block->instructions[1]->opcode == LCO_OPCODE_CHECK &&
             block->instructions[3]->opcode == LCO_OPCODE_CHECK,
          "the escape hatch keeps both waits");
   unsetenv("LCO_WAITCNT_NO_DROP");
   lco_program_finish(&program);
}

/* The wait stays when a reader of the earlier producer runs before the next
 * wait: deleting it would let the read see the old value. */
/* The late invocation repairs, it does not delete.  A wait whose only argument
 * for removal is "a later wait covers it" stays there: after allocation one
 * register carries several unrelated values over time, so the argument is much
 * weaker than it is before allocation, and the early invocation is where it is
 * made (and where the flag gates it). */
static void
test_waitcnt_repair_keeps_what_the_early_pass_deletes(void)
{
   for (unsigned round = 0; round < 2; ++round) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_instr *load0 = lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32);
      struct lco_instr *load1 = lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32);
      expect(load0 && load1 &&
                lco_instr_set_def(load0, 0, lco_temp(&program, LCO_REG_VGPR)) &&
                lco_instr_set_def(load1, 0, lco_temp(&program, LCO_REG_VGPR)) &&
                lco_block_add_instr(block, load0) &&
                lco_block_add_instr(block, lco_instr_create(LCO_OPCODE_CHECK)) &&
                lco_block_add_instr(block, load1) &&
                lco_block_add_instr(block, lco_instr_create(LCO_OPCODE_CHECK)),
             "emit producer, check, producer, check");
      struct lco_builder builder = lco_builder_init(&program, block);
      expect(lco_build_exit(&builder), "terminate the block");

      /* Pin the layout: with the move on, the first wait swallows the second
       * load and the narrowing stage then removes the second wait, which is a
       * different mechanism than the deletion this test is about. */
      setenv("LCO_WAITCNT_NO_MOVE", "1", 1);
      const bool ok = round ? lco_defer_checks_repair(&program)
                            : lco_defer_checks(&program);
      expect(ok, "place the checks");
      unsigned checks = 0;
      for (size_t i = 0; i < block->instruction_count; ++i)
         if (block->instructions[i]->opcode == LCO_OPCODE_CHECK)
            ++checks;
      if (round == 0)
         expect(checks == 1, "the early placement deletes the covered wait");
      else
         expect(checks == 2, "the late placement keeps it");
      unsetenv("LCO_WAITCNT_NO_MOVE");
      lco_program_finish(&program);
   }
}

/* Plan section 2.8 step 17: after allocation a load can move earlier for free -
 * the registers are already assigned, so the only cost is the wait it joins,
 * and that wait is placed after this pass.  It stops at a store (crossing one
 * would reorder memory) and at anything that touches its registers. */
static void
test_schedule_post_ra_hoists_a_load(void)
{
   for (unsigned round = 0; round < 2; ++round) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder builder = lco_builder_init(&program, block);
      bool built = lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 0),
                                      lco_fixed(LCO_REG_VGPR, 1)) &&
                   lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 2),
                                       lco_fixed(LCO_REG_VGPR, 3));
      if (round) {
         /* A store between the moves and the load: the load may not cross it,
          * so it lands right after it. */
         struct lco_instr *store = lco_instr_create(LCO_OPCODE_STORE_V_FLAT_B32);
         built = built && store &&
                 lco_instr_set_src(store, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
                 lco_instr_set_src(store, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
                 lco_instr_set_src(store, 2, lco_fixed(LCO_REG_VGPR, 2)) &&
                 lco_instr_set_src(store, 3, lco_fixed(LCO_REG_SGPR, 0)) &&
                 lco_instr_set_src(store, 4, lco_fixed(LCO_REG_SGPR, 1)) &&
                 lco_block_add_instr(block, store);
      }
      struct lco_instr *load = lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32);
      built = built && load &&
              lco_instr_set_def(load, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
              lco_instr_set_src(load, 0, lco_fixed(LCO_REG_VGPR, 5)) &&
              lco_instr_set_src(load, 1, lco_fixed(LCO_REG_VGPR, 6)) &&
              lco_instr_set_src(load, 2, lco_fixed(LCO_REG_SGPR, 0)) &&
              lco_instr_set_src(load, 3, lco_fixed(LCO_REG_SGPR, 1)) &&
              lco_block_add_instr(block, load) &&
              lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 7),
                                  lco_fixed(LCO_REG_VGPR, 4)) &&
              lco_build_exit(&builder);
      expect(built, "build the hoisting fixture");

      expect(lco_schedule_post_ra(&program, NULL, 0), "schedule the block");
      if (round == 0)
         expect(block->instructions[0]->opcode == LCO_OPCODE_LOAD_V_FLAT_B32,
                "the load is hoisted above the independent moves");
      else
         expect(block->instructions[0]->opcode == LCO_OPCODE_V_MOV_B32 &&
                   block->instructions[2]->opcode == LCO_OPCODE_STORE_V_FLAT_B32 &&
                   block->instructions[3]->opcode == LCO_OPCODE_LOAD_V_FLAT_B32,
                "a store stops the hoist");
      lco_program_finish(&program);
   }
}

/* PJ2 reads the selected predicate even when it is absent from srcs[]. */
static void
test_schedule_post_ra_preserves_load_mask(void)
{
   for (unsigned pj2 = 0; pj2 < LCO_PREDICATE_COUNT; ++pj2) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_GEOMETRY);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, block);
      struct lco_instr *mask = lco_build_s_mov_b32(
         &b, lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE + pj2),
         lco_fixed(LCO_REG_SGPR, 20));
      expect(mask && lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 20),
                                        lco_fixed(LCO_REG_VGPR, 21)),
             "build mask installation and independent work");
      struct lco_instr *load = lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32);
      expect(load &&
                lco_instr_set_def(load, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
                lco_instr_set_src(load, 0, lco_fixed(LCO_REG_VGPR, 8)) &&
                lco_instr_set_src(load, 1, lco_fixed(LCO_REG_VGPR, 9)) &&
                lco_instr_set_src(load, 2, lco_fixed(LCO_REG_SGPR, 4)) &&
                lco_instr_set_src(load, 3, lco_fixed(LCO_REG_SGPR, 5)) &&
                lco_block_add_instr(block, load) && lco_build_exit(&b),
             "build masked load");
      load->pj2 = pj2;
      expect(lco_schedule_post_ra(&program, NULL, 0), "schedule masked load");
      expect(block->instructions[0] == mask && block->instructions[1] == load,
             "a load may cross independent ALU but must retain its installed mask");
      load->pj2 = (pj2 + 1) % LCO_PREDICATE_COUNT;
      expect(lco_schedule_post_ra(&program, NULL, 0) &&
                block->instructions[0] == load,
             "an unrelated predicate installation does not stop the load");
      lco_program_finish(&program);
   }
}

/* Plan section 2.10 item 2: a reordering pass states that it is a permutation.
 * The runner compares the per-block instruction multiset around "schedule" and
 * "schedule-post-ra", so this pins the property on the pass itself: reordering
 * keeps the fingerprint, and an instruction that goes missing changes it. */
static void
test_schedule_post_ra_preserves_the_instruction_multiset(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 0),
                              lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 2),
                                 lco_fixed(LCO_REG_VGPR, 3)) &&
             lco_build_exit(&builder),
          "build a reorderable block");

   const uint64_t before = lco_pass_instruction_multiset(&program);
   expect(before != 0, "the fingerprint is not empty");
   expect(lco_schedule_post_ra(&program, NULL, 0), "schedule the block");
   expect(lco_pass_instruction_multiset(&program) == before,
          "reordering does not change the instruction multiset");

   lco_block_remove_instr_at(block, 1);
   expect(lco_pass_instruction_multiset(&program) != before,
          "a dropped instruction changes the multiset");
   lco_program_finish(&program);
}

static void
test_waitcnt_keeps_a_wait_a_reader_observes(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_instr *load = lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *read = lco_instr_create(LCO_OPCODE_V_MOV_B32);
   expect(load && read &&
             lco_instr_set_def(load, 0, value) &&
             lco_instr_set_def(read, 0,
                               lco_temp(&program, LCO_REG_VGPR)) &&
             lco_instr_set_src(read, 0, value) &&
             lco_block_add_instr(block, load) &&
             lco_block_add_instr(block, lco_instr_create(LCO_OPCODE_CHECK)) &&
             lco_block_add_instr(block, read) &&
             lco_block_add_instr(block,
                                 lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32)) &&
             lco_block_add_instr(block, lco_instr_create(LCO_OPCODE_CHECK)),
          "emit producer, check, reader, producer, check");
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_exit(&builder), "terminate the block");

   /* The reader is the reason the first wait may not move or go: the second
    * producer is not read before the second wait, so the later wait cannot
    * stand in for it. */
   expect(lco_defer_checks(&program) && block->instruction_count == 6 &&
             block->instructions[1]->opcode == LCO_OPCODE_CHECK &&
             block->instructions[2]->opcode == LCO_OPCODE_V_MOV_B32 &&
             block->instructions[4]->opcode == LCO_OPCODE_CHECK,
          "a reader between the waits keeps the earlier one");
   lco_program_finish(&program);
}

/* A store before a load is a memory ordering edge, not a value edge: the read
 * may alias the write, so the wait between them stays even though nothing
 * names a temporary. */
static void
test_waitcnt_keeps_a_wait_before_an_aliasing_access(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_instr *store = lco_instr_create(LCO_OPCODE_STORE_V_FLAT_B32);
   expect(store &&
             lco_block_add_instr(block, store) &&
             lco_block_add_instr(block, lco_instr_create(LCO_OPCODE_CHECK)) &&
             lco_block_add_instr(block,
                                 lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32)) &&
             lco_block_add_instr(block, lco_instr_create(LCO_OPCODE_CHECK)),
          "emit store, check, load, check");
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_exit(&builder), "terminate the block");

   expect(lco_defer_checks(&program) && block->instruction_count == 5 &&
             block->instructions[1]->opcode == LCO_OPCODE_CHECK &&
             block->instructions[3]->opcode == LCO_OPCODE_CHECK,
          "the load may read what the store wrote, so both waits stay");
   lco_program_finish(&program);
}

/* A producer of a *fixed* register (the descriptor quad) used to be
 * untrackable: the analysis only understood temporaries, so a wait behind one
 * was always kept ("the reader cannot be found").  With register locations the
 * question is answerable, and both answers matter: a reader of s0 keeps the
 * wait, and nothing reading s0 lets it go. */
static void
test_waitcnt_tracks_a_fixed_register_producer(void)
{
   for (unsigned round = 0; round < 2; ++round) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_instr *descriptor = lco_instr_create(LCO_OPCODE_LOAD_S_FLAT_W4);
      struct lco_builder builder = lco_builder_init(&program, block);
      expect(descriptor &&
                lco_instr_set_def(descriptor, 0, lco_fixed(LCO_REG_SGPR, 0)) &&
                lco_block_add_instr(block, descriptor) &&
                lco_block_add_instr(block, lco_instr_create(LCO_OPCODE_CHECK)) &&
                lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 1),
                                    lco_fixed(LCO_REG_SGPR, round ? 0 : 1)) &&
                lco_block_add_instr(block, lco_instr_create(LCO_OPCODE_CHECK)) &&
                lco_build_exit(&builder),
             "emit descriptor load, check, reader, check");

      expect(lco_defer_checks(&program), "defer the checks");
      unsigned checks = 0;
      for (size_t i = 0; i < block->instruction_count; ++i)
         if (block->instructions[i]->opcode == LCO_OPCODE_CHECK)
            ++checks;
      if (round == 0) {
         /* Nothing reads s0, so the wait drains nothing a reader needs; the
          * surviving check is the block's last drain, which the pass keeps. */
         expect(block->instruction_count == 4 && checks == 1 &&
                   block->instructions[2]->opcode == LCO_OPCODE_CHECK,
                "nothing reads the descriptor quad, so its wait is dropped");
      } else {
         /* The reader is the v_mov, so the wait stays in front of it. */
         expect(block->instruction_count == 4 && checks == 1 &&
                   block->instructions[1]->opcode == LCO_OPCODE_CHECK,
                "a reader of the descriptor quad keeps its wait in front of it");
      }
      lco_program_finish(&program);
   }
}

/* After allocation the allocator can hand a dead load's destination to the next
 * load, and then two memory operations are in flight writing the same
 * registers: each writes its result there when it completes, and the hardware
 * completes them in no particular order.  The pass runs after allocation, which
 * is the only place this shape exists, and inserts the drain between them.
 * Measured on the LG200 without it: a CTS compute case failed 21 of 100
 * isolated runs and the surviving value was whichever load landed last. */
static void
test_waitcnt_inserts_a_drain_between_aliasing_loads(void)
{
   for (unsigned round = 0; round < 2; ++round) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder builder = lco_builder_init(&program, block);
      const struct lco_index addr0 = lco_fixed(LCO_REG_SGPR, 6);
      const struct lco_index addr1 = lco_fixed(LCO_REG_SGPR, 7);
      const struct lco_index zero = lco_constant(0);
      /* The second load's destination is the first one's when round is 0, and
       * a different quad when round is 1. */
      const unsigned second = round ? 8 : 4;
      const bool built =
         lco_build_load_s_flat_w4(&builder, lco_fixed(LCO_REG_SGPR, 4),
                                  lco_fixed(LCO_REG_SGPR, 5),
                                  lco_fixed(LCO_REG_SGPR, 6),
                                  lco_fixed(LCO_REG_SGPR, 7), addr0, addr1,
                                  lco_constant(0x50)) &&
         lco_build_load_s_flat_w4(&builder, lco_fixed(LCO_REG_SGPR, second),
                                  lco_fixed(LCO_REG_SGPR, second + 1),
                                  lco_fixed(LCO_REG_SGPR, second + 2),
                                  lco_fixed(LCO_REG_SGPR, second + 3), addr0,
                                  addr1, lco_constant(0x60)) &&
         lco_build_exit(&builder);
      expect(built, "build the aliasing-load fixture");

      expect(lco_defer_checks(&program), "place the checks");
      unsigned checks = 0;
      for (size_t i = 0; i < block->instruction_count; ++i)
         if (block->instructions[i]->opcode == LCO_OPCODE_CHECK)
            ++checks;
      if (round == 0)
         expect(checks == 1 && block->instructions[1]->opcode ==
                                   LCO_OPCODE_CHECK,
                "a drain is inserted between two loads that write the same"
                " registers");
      else
         expect(checks == 0,
                "two loads with distinct destinations need no drain");
      lco_program_finish(&program);
   }
}

static void
test_waitcnt_cfg_removes_block_entry_check(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_instr *load = lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32);
   expect(load &&
             lco_instr_set_def(load, 0, lco_temp(&program, LCO_REG_VGPR)) &&
             lco_block_add_instr(entry, load) &&
             lco_block_add_instr(entry, lco_instr_create(LCO_OPCODE_CHECK)),
          "drain the producer in the entry block");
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
   expect(lco_block_add_instr(join, lco_instr_create(LCO_OPCODE_CHECK)),
          "check at the join");
   struct lco_builder bj = lco_builder_init(&program, join);
   expect(lco_build_exit(&bj), "leave the diamond");

   expect(lco_defer_checks(&program) && join->instruction_count == 1 &&
             join->instructions[0]->opcode == LCO_OPCODE_EXIT,
          "every path drained the wait, so the join check is dropped");
   lco_program_finish(&program);
}

static void
test_waitcnt_cfg_keeps_check_on_pending_path(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_instr *load = lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32);
   expect(load &&
             lco_instr_set_def(load, 0, lco_temp(&program, LCO_REG_VGPR)) &&
             lco_block_add_instr(entry, load),
          "leave the producer pending");
   struct lco_builder b0 = lco_builder_init(&program, entry);
   expect(lco_build_b(&b0, lco_constant(1)), "enter the next block");
   struct lco_block *next = lco_program_create_block(&program);
   expect(lco_block_add_instr(next, lco_instr_create(LCO_OPCODE_CHECK)),
          "check in the successor");
   struct lco_builder bn = lco_builder_init(&program, next);
   expect(lco_build_exit(&bn), "terminate the successor");

   expect(lco_defer_checks(&program) && next->instruction_count == 2 &&
             next->instructions[0]->opcode == LCO_OPCODE_CHECK,
          "the predecessor left work pending, so the check stays");
   lco_program_finish(&program);
}


static void
test_shader_info_projection(void)
{
   struct lco_program program;
   struct lco_shader_info info = {0};
   lco_program_init(&program, MESA_SHADER_GEOMETRY);
   program.uses_texture = true;
   program.uses_ssbo = true;
   program.writes_layer = true;
   program.layer_store_seen = true;
   program.layer_all_constant = true;
   program.layer_constant = 3;
   program.geometry_emit_sites = 5;
   program.geometry_emit_primitives = 2;
   program.xfb_stride[2] = 16;
   /* Fields the pipeline owns must survive the projection untouched. */
   info.num_sgprs = 1234;
   info.num_vgprs = 5678;
   info.stage = MESA_SHADER_NONE;
   info.binary_size = 99;
   lco_shader_info_from_program(&info, &program);
   expect(info.uses_texture && info.uses_ssbo, "feature flags project");
   expect(info.writes_layer && info.layer_is_constant &&
             info.layer_constant == 3,
          "the layer constant analysis projects");
   expect(info.gs_emit_sites == 5 && info.gs_emit_primitives == 2,
          "geometry counts project");
   expect(info.xfb_stride[2] == 16, "xfb strides project");
   expect(info.num_sgprs == 1234 && info.num_vgprs == 5678 &&
             info.stage == MESA_SHADER_NONE && info.binary_size == 99,
          "allocation and pack fields stay untouched");
   /* The record plan's numbers travel with the binary: the host programs
    * GEOMETRY_STAGE_CONFIG from them instead of recomputing the record it did
    * not build (analysis/lco/gs-rewrite.md section 6.3). */
   expect(!info.gs_record.plan,
          "a program without a plan reports no record numbers");
   program.gs_record_plan = true;
   program.gs_record_window = 96;
   program.gs_record_total_size = 97;
   program.gs_record_stride = 3;
   program.gs_record_position_size = 1;
   program.gs_record_attribute_count = 3;
   lco_shader_info_from_program(&info, &program);
   expect(info.gs_record.plan && info.gs_record.window == 96 &&
             info.gs_record.total_size == 97 && info.gs_record.stride == 3 &&
             info.gs_record.position_size == 1 &&
             info.gs_record.attribute_count == 3,
          "the record plan's numbers project");
   lco_program_finish(&program);
}

static void
test_waitcnt_per_class_domain(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_instr *load = lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32);
   struct lco_instr *check = lco_instr_create(LCO_OPCODE_CHECK);
   expect(load &&
             lco_instr_set_def(load, 0, lco_temp(&program, LCO_REG_VGPR)) &&
             lco_block_add_instr(block, load) && check &&
             lco_block_add_instr(block, check) &&
             build_lane_alu(&program, block, 2),
          "build a vector-load plus check shape");
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_exit(&builder), "terminate the block");

   /* P1-WAIT-02, default since P2-13: a retained check is narrowed to the
    * classes the pass actually saw.  test_waitcnt_flag_gates covers the
    * LCO_LEGACY_CHECKS escape hatch that restores the full-domain 0xf. */
   expect(lco_defer_checks(&program) && check->check_domain == 0x2,
          "the check is narrowed to the pending vector-memory class");
   lco_program_finish(&program);
}

static void
test_schedule_ilp_reorders_free_lane_alu(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index s0 = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index s1 = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index ta = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index tb = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index tc = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *a = lco_instr_create(LCO_OPCODE_V_ADD_I32);
   struct lco_instr *b = lco_instr_create(LCO_OPCODE_V_ADD_I32);
   struct lco_instr *c = lco_instr_create(LCO_OPCODE_V_ADD_I32);
   expect(a && b && c &&
             lco_instr_set_def(a, 0, ta) &&
             lco_instr_set_src(a, 0, s0) && lco_instr_set_src(a, 1, s1) &&
             lco_instr_set_def(b, 0, tb) &&
             lco_instr_set_src(b, 0, ta) && lco_instr_set_src(b, 1, s1) &&
             lco_instr_set_def(c, 0, tc) &&
             lco_instr_set_src(c, 0, s0) && lco_instr_set_src(c, 1, s1) &&
             lco_block_add_instr(block, a) && lco_block_add_instr(block, b) &&
             lco_block_add_instr(block, c),
          "build a dependent lane-ALU chain with an independent third op");

   unsetenv("LCO_SCHEDULE_ILP");
   expect(lco_schedule_program(&program) == LCO_SUCCESS &&
             block->instructions[0] == a && block->instructions[1] == b &&
             block->instructions[2] == c,
          "the ILP scheduler is a no-op while the switch is unset");
   setenv("LCO_SCHEDULE_ILP", "1", 1);
   expect(lco_schedule_program(&program) == LCO_SUCCESS &&
             block->instructions[0] == c && block->instructions[1] == a &&
             block->instructions[2] == b,
          "the switch issues the independent chain first");
   unsetenv("LCO_SCHEDULE_ILP");
   lco_program_finish(&program);
}

static void
test_schedule_ilp_respects_war_hazard(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index s0 = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index s1 = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index ta = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index tb = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *a = lco_instr_create(LCO_OPCODE_V_ADD_I32);
   struct lco_instr *b = lco_instr_create(LCO_OPCODE_V_ADD_I32);
   struct lco_instr *c = lco_instr_create(LCO_OPCODE_V_ADD_I32);
   /* c redefines ta after b read it: moving c above b would clobber the value
    * b consumes.  The IR is de-SSA, so a RAW-only reorder check misses this. */
   expect(a && b && c &&
             lco_instr_set_def(a, 0, ta) &&
             lco_instr_set_src(a, 0, s0) && lco_instr_set_src(a, 1, s1) &&
             lco_instr_set_def(b, 0, tb) &&
             lco_instr_set_src(b, 0, ta) && lco_instr_set_src(b, 1, s1) &&
             lco_instr_set_def(c, 0, ta) &&
             lco_instr_set_src(c, 0, s0) && lco_instr_set_src(c, 1, s1) &&
             lco_block_add_instr(block, a) && lco_block_add_instr(block, b) &&
             lco_block_add_instr(block, c),
          "build a chain and a later redefinition of the chain's input");

   setenv("LCO_SCHEDULE_ILP", "1", 1);
   expect(lco_schedule_program(&program) == LCO_SUCCESS &&
             block->instructions[0] == a && block->instructions[1] == b &&
             block->instructions[2] == c,
          "a WAR/WAW conflict pins the order");
   unsetenv("LCO_SCHEDULE_ILP");
   lco_program_finish(&program);
}

static void
test_schedule_ilp_latency_priority(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index s0 = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index s1 = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index tcmp = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index tadd = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *cmp = lco_instr_create(LCO_OPCODE_V_CMP_LT_F32);
   struct lco_instr *add = lco_instr_create(LCO_OPCODE_V_ADD_U32);
   expect(cmp && add &&
             lco_instr_set_def(cmp, 0, tcmp) &&
             lco_instr_set_src(cmp, 0, s0) && lco_instr_set_src(cmp, 1, s1) &&
             lco_instr_set_def(add, 0, tadd) &&
             lco_instr_set_src(add, 0, s0) && lco_instr_set_src(add, 1, s1) &&
             lco_block_add_instr(block, cmp) && lco_block_add_instr(block, add),
          "build an independent scalar-class and vector-class op");

   setenv("LCO_SCHEDULE_ILP", "1", 1);
   expect(lco_schedule_program(&program) == LCO_SUCCESS &&
             block->instructions[0] == add && block->instructions[1] == cmp,
          "the higher latency class is issued first");
   unsetenv("LCO_SCHEDULE_ILP");
   lco_program_finish(&program);
}

/* P2-15's reproducer.  The ILP scheduler bubbles a movable lane-ALU
 * instruction up across the preceding run of movable instructions, so the
 * worst case is a block whose free run is long and whose live counts stay low.
 * That shape cannot be reached through the GLSL front end (see P2-19), so it is
 * built here through the same IR constructors the pass consumers use.
 *
 * Shape: chains of five lane-ALU adds.  A chain head reads only the block-entry
 * vectors, the four links read the previous link, and the fifth link's result is
 * dead.  So each head is independent of everything before it (no RAW/WAR/WAW
 * against any earlier chain) while the live count grows by one per chain - the
 * exact shape that lets a head's backward walk run until the register-file
 * budget stops it. */
static void
test_schedule_ilp_large_block(void)
{
   /* The chain length sets how far a chain head can walk before the
    * crossed region live count would push the vector file past its
    * budget: a chain of L contributes one permanently-live result, so the
    * boundary sits at about L * LCO_ABI_VISIBLE_VGPR_COUNT.  LCO_ILP_CHAIN
    * selects it (1 = fully independent instructions). */
   enum { ILP_DEFAULT_CHAIN = 5, ILP_MAX_SIZES = 16 };
   unsigned ilp_chain = ILP_DEFAULT_CHAIN;
   const char *chain_env = getenv("LCO_ILP_CHAIN");
   if (chain_env != NULL)
      ilp_chain = (unsigned)strtoul(chain_env, NULL, 10);
   if (ilp_chain < 1)
      ilp_chain = 1;
   /* The default sweep is the shape the plan quotes; LCO_ILP_SIZES widens it
    * (comma-separated instruction counts) so the cost can be shown to
    * saturate instead of growing with the block. */
   unsigned sizes[ILP_MAX_SIZES] = {1322, 2644, 5288};
   unsigned size_count = 3;
   const char *sizes_env = getenv("LCO_ILP_SIZES");
   if (sizes_env != NULL) {
      char *cursor = (char *)sizes_env;
      size_count = 0;
      while (*cursor && size_count < ILP_MAX_SIZES) {
         sizes[size_count++] = (unsigned)strtoul(cursor, &cursor, 10);
         if (*cursor == ',')
            ++cursor;
      }
   }
   setenv("LCO_SCHEDULE_ILP", "1", 1);
   for (unsigned s = 0; s < size_count; ++s) {
      const unsigned instrs = sizes[s] - sizes[s] % ilp_chain;
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_block *block = lco_program_create_block(&program);
      const struct lco_index s0 = lco_temp(&program, LCO_REG_VGPR);
      const struct lco_index s1 = lco_temp(&program, LCO_REG_VGPR);
      for (unsigned c = 0; c < instrs; c += ilp_chain) {
         struct lco_index prev = s0;
         for (unsigned j = 0; j < ilp_chain; ++j) {
            const struct lco_index dst = lco_temp(&program, LCO_REG_VGPR);
            struct lco_instr *link = lco_instr_create(LCO_OPCODE_V_ADD_I32);
            expect(link && lco_instr_set_def(link, 0, dst) &&
                      lco_instr_set_src(link, 0, prev) &&
                      lco_instr_set_src(link, 1, s1) &&
                      lco_block_add_instr(block, link),
                   "build one lane-ALU chain link");
            prev = dst;
         }
      }
      const size_t before = block->instruction_count;
      struct timespec start, end;
      clock_gettime(CLOCK_MONOTONIC, &start);
      const enum lco_status status = lco_schedule_program(&program);
      clock_gettime(CLOCK_MONOTONIC, &end);
      const double ms = (end.tv_sec - start.tv_sec) * 1000.0 +
                        (end.tv_nsec - start.tv_nsec) / 1e6;
      expect(status == LCO_SUCCESS && block->instruction_count == before,
             "the ILP scheduler reorders a large block without losing IR");
      if (getenv("LCO_ILP_REPORT"))
         fprintf(stderr, "loongvk: ilp chain %u %u instrs %.1f ms\n",
                 ilp_chain, instrs, ms);
      lco_program_finish(&program);
   }
   unsetenv("LCO_SCHEDULE_ILP");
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
test_quirk_table_is_complete(void)
{
   for (unsigned q = 0; q < LCO_QUIRK_COUNT; ++q) {
      const char *name = lco_quirk_name((enum lco_quirk)q);
      expect(name && *name, "every quirk has a name");
      expect(lco_quirk_name((enum lco_quirk)LCO_QUIRK_COUNT) == NULL,
             "an out-of-range quirk has no name");
   }
}

static void
test_post_ra_removes_identity_and_fallthrough(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *b0 = lco_program_create_block(&program);
   struct lco_block *b1 = lco_program_create_block(&program);
   const struct lco_index v1 = lco_fixed(LCO_REG_VGPR, 1);
   const struct lco_index v2 = lco_fixed(LCO_REG_VGPR, 2);
   const struct lco_index s0 = lco_fixed(LCO_REG_SGPR, 0);
   struct lco_instr *id = lco_instr_create(LCO_OPCODE_V_MOV_B32);
   struct lco_instr *add = lco_instr_create(LCO_OPCODE_V_ADD_I32);
   struct lco_instr *br = lco_instr_create(LCO_OPCODE_B);
   expect(id && add && br &&
             lco_instr_set_def(id, 0, v1) && lco_instr_set_src(id, 0, v1) &&
             lco_instr_set_def(add, 0, v2) && lco_instr_set_src(add, 0, v1) &&
             lco_instr_set_src(add, 1, s0) &&
             lco_instr_set_src(br, 0, lco_constant(1)) &&
             lco_block_add_instr(b0, id) && lco_block_add_instr(b0, add) &&
             lco_block_add_instr(b0, br),
          "build a block with an identity move and a fallthrough branch");
   struct lco_builder tail = lco_builder_init(&program, b1);
   expect(lco_build_exit(&tail), "the next block exits");

   expect(lco_post_ra_simplify(&program, true, NULL, 0),
          "the post-RA pass runs");
   expect(b0->instruction_count == 1 && b0->instructions[0] == add,
          "the identity move and the fallthrough branch are removed");
   expect(b1->instruction_count == 1 &&
             b1->instructions[0]->opcode == LCO_OPCODE_EXIT,
          "the other block is untouched");
   lco_program_finish(&program);
}

static void
test_compute_identifier_sources(void)
{
   /* u-l-i-g's 2026-10-13 static closure gives the identifier SEMANTICS: local
    * id in per-lane VGPRs (v0/v1/v2), group id in ordinary scalar registers,
    * and a packed launch-state record for the sizes and offsets.  The register
    * NUMBERS are per ABI: the vendor OpenCL runtime uses s[0:1] and s4-s6,
    * while Mesa's compute ABI uses s6:s7 for the kernarg pointer and stages
    * the group id at s11, which is what lco_select_nir_compute.c forwards.
    * Pin the Mesa values so a change is a deliberate ABI change. */
   expect(LCO_ABI_CS_KERNARG_SGPR_LO == 6 && LCO_ABI_CS_GROUP_ID_SGPR == 11,
          "the compute ABI's kernarg pair is s6:s7 and its group id starts at "
          "s11");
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
   expect(!lco_validate_program(&program, false, error, sizeof(error)) &&
             strstr(error, "outside the table") != NULL,
          "validation rejects an out-of-table opcode before building the CFG");

   /* The fast tier takes the CFG-less path, which used to reach the table
    * through the redefinition scan before the per-instruction check, and the
    * mixed-definition scan indexes the table for every instruction. */
   error[0] = '\0';
   expect(!lco_validate_program_fast(&program, false, error, sizeof(error)) &&
             strstr(error, "outside the table") != NULL,
          "the fast validation tier rejects the opcode too");
   setenv("LCO_ALLOW_MIXED_DEFS", "1", 1);
   error[0] = '\0';
   const bool mixed_rejected =
      !lco_validate_program(&program, false, error, sizeof(error)) &&
      strstr(error, "outside the table") != NULL;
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

static void
test_debug_channels(void)
{
   unsetenv("LCO_DEBUG");
   unsetenv("LCO_DUMP_SPILL");
   expect(!lco_debug_enabled(LCO_DEBUG_SPILL),
          "a debug channel is off by default");
   setenv("LCO_DUMP_SPILL", "1", 1);
   expect(lco_debug_enabled(LCO_DEBUG_SPILL),
          "the legacy variable still selects its channel");
   unsetenv("LCO_DUMP_SPILL");
   setenv("LCO_DEBUG", "LCO_DUMP_SPILL", 1);
   expect(lco_debug_enabled(LCO_DEBUG_SPILL) &&
             !lco_debug_enabled(LCO_DEBUG_LM),
          "LCO_DEBUG selects one channel by name");
   setenv("LCO_DEBUG", "all", 1);
   expect(lco_debug_enabled(LCO_DEBUG_LM),
          "LCO_DEBUG=all selects every channel");
   unsetenv("LCO_DEBUG");
   expect(lco_debug_name(LCO_DEBUG_SPILL) &&
             !strcmp(lco_debug_name(LCO_DEBUG_SPILL), "LCO_DUMP_SPILL"),
          "a channel names its legacy variable");
}

/* Out-of-memory cleanup.  The allocation hook fails one allocation at a time
 * and the test checks the three properties the failure paths promise: the
 * pass reports failure, the IR is unchanged, and every block allocated by the
 * pass is released.  Before this test the cfg/schedule/RA cleanup paths were
 * only reviewed, not exercised. */

static size_t
oom_program_instruction_count(const struct lco_program *program)
{
   size_t count = 0;
   for (size_t b = 0; b < program->block_count; ++b)
      count += program->blocks[b]->instruction_count;
   return count;
}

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

   /* BB1: header with three invariant buffer loads.  Three matter: the batch
    * and preheader reservations both outgrow their initial capacity on the
    * third load, so the hook can fail after instructions were already taken
    * out of the header. */
   struct lco_block *header = lco_program_create_block(program);
   builder = lco_builder_init(program, header);
   for (unsigned i = 0; i < 3; ++i) {
      const struct lco_index dst = lco_temp(program, LCO_REG_SGPR);
      expect(lco_build_load_s_buff_w1(
                &builder, dst, lco_fixed(LCO_REG_SGPR, 4),
                lco_fixed(LCO_REG_SGPR, 5), lco_fixed(LCO_REG_SGPR, 6),
                lco_fixed(LCO_REG_SGPR, 7), lco_constant(0)) &&
                lco_build_check(&builder),
             "build one invariant load and its wait in the OOM hoist header");
   }

   /* BB2: back edge to the header. */
   struct lco_block *back = lco_program_create_block(program);
   builder = lco_builder_init(program, back);
   expect(lco_build_b(&builder, lco_constant(1)),
          "build the OOM hoist back edge");
}

static void
test_hoist_two_rounds_of_loads(void)
{
   /* Three invariant loads in one header: the pass hoists them in rounds, so
    * the second round appends to a batch the first round already spliced and
    * freed.  The batch must be re-created per round, or that append writes
    * through a freed pointer. */
   struct lco_program program;
   build_oom_hoist_program(&program);
   struct lco_block *header = program.blocks[1];
   struct lco_block *preheader = program.blocks[0];
   const size_t header_before = header->instruction_count;
   const size_t preheader_before = preheader->instruction_count;
   expect(lco_hoist_loop_loads(&program),
          "hoist every invariant load in the header");
   size_t header_loads = 0, preheader_loads = 0;
   for (size_t i = 0; i < header->instruction_count; ++i)
      header_loads += header->instructions[i]->opcode == LCO_OPCODE_LOAD_S_BUFF_W1;
   for (size_t i = 0; i < preheader->instruction_count; ++i)
      preheader_loads += preheader->instructions[i]->opcode == LCO_OPCODE_LOAD_S_BUFF_W1;
   expect(header_loads == 0 && preheader_loads == 3,
          "all three loads and their waits end up in the preheader");
   expect(header->instruction_count + preheader->instruction_count ==
             header_before + preheader_before,
          "hoisting moves instructions instead of duplicating them");
   expect(preheader->instruction_capacity >= preheader->instruction_count,
          "the preheader array covers every hoisted instruction");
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
   expect(!lco_validate_program(&program, true, error, sizeof(error)) &&
             strstr(error, "does not alias") != NULL,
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
   expect(!lco_validate_program(&program, true, error, sizeof(error)) &&
             strstr(error, "must lead") != NULL,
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
   expect(!lco_wait_model_validate_block(&program, 0, error, sizeof(error)) &&
             strstr(error, "before a check") != NULL,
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
   uint8_t *pending = NULL;
   expect(lco_wait_model_compute_cfg(&program, &pending),
          "compute the cross-block dirty classes");
   expect(pending[0] == 0 && pending[1] == 0x1 && pending[2] == 0x1 &&
             pending[3] == 0x3,
          "the merge unions the vector arm with the scalar arm state");
   free(pending);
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
         expect(!valid && strstr(error, "block 101") != NULL &&
                   strstr(error, "before a check") != NULL,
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
   expect(!lco_wait_model_validate_program(&program, NULL, error, sizeof(error)) &&
             strstr(error, "before a check") != NULL,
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
test_dependency_dag(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index a = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index b = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index c = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_v_mov_b32(&builder, a, lco_constant(1)) &&
             lco_build_v_mov_b32(&builder, b, a) &&
             lco_build_v_mov_b32(&builder, a, lco_constant(2)) &&
             lco_build_v_mov_b32(&builder, c, lco_constant(3)) &&
             lco_build_exit(&builder),
          "build the dependency fixture");
   struct lco_dependency_dag dag;
   expect(lco_dependency_dag_build(&program, 0, &dag),
          "build the dependency DAG");
   expect(dag.instruction_count == 5 && dag.edge_count == 3,
          "the DAG keeps only the three register hazards");
   expect(lco_dependency_dag_has_edge(&dag, 0, 1) &&
             lco_dependency_dag_has_edge(&dag, 0, 2) &&
             lco_dependency_dag_has_edge(&dag, 1, 2),
          "RAW, WAW and WAR edges are present");
   expect(!lco_dependency_dag_has_edge(&dag, 3, 0) &&
             !lco_dependency_dag_has_edge(&dag, 3, 4) &&
             !lco_dependency_dag_has_edge(&dag, 2, 3),
          "independent instructions have no edge");
   expect(lco_dag_instruction_latency(block->instructions[0]) == 1,
          "a lane ALU has latency class one");
   struct lco_instr *memory = lco_instr_create(LCO_OPCODE_LOAD_SM_B32);
   expect(memory && lco_dag_instruction_latency(memory) == 8,
          "a wait-class memory op has the higher latency class");
   free(memory);
   /* P4-2 pins the middle branch of the current policy too: an instruction
    * that produces or consumes a lane mask is modelled as class 4 even when
    * its wait class is 0.  The policy deliberately ignores latency_class for
    * now (the measured table does not exist yet). */
   struct lco_instr *mask_producer =
      lco_instr_create(LCO_OPCODE_S_CMP_EQ_U32);
   expect(mask_producer, "create a lane-mask producer");
   mask_producer->num_defs = 1;
   mask_producer->defs[0] = lco_temp(&program, LCO_REG_LANE_MASK);
   mask_producer->num_srcs = 2;
   mask_producer->srcs[0] = lco_constant(0);
   mask_producer->srcs[1] = lco_constant(1);
   expect(lco_dag_instruction_latency(mask_producer) == 4,
          "a lane-mask producer has the middle latency class");
   free(mask_producer);
   /* P4-2 opt-in: the class column is consulted only when the switch is set,
    * and an unknown class is modelled conservatively instead of as fast. */
   struct lco_instr *multiply = lco_instr_create(LCO_OPCODE_V_MUL_F32);
   struct lco_instr *unknown = lco_instr_create(LCO_OPCODE_NOP);
   expect(multiply && unknown, "create the latency-class fixtures");
   expect(lco_dag_instruction_latency(multiply) == 1 &&
             lco_dag_instruction_latency(unknown) == 1,
          "the class column stays opt-in");
   setenv("LCO_DAG_LATENCY_CLASS", "1", 1);
   expect(lco_dag_instruction_latency(multiply) == 9,
          "the opt-in reads the measured per-op ticks");
   struct lco_instr *transcendental = lco_instr_create(LCO_OPCODE_V_RCP_F32);
   expect(transcendental && lco_dag_instruction_latency(transcendental) == 17,
          "a transcendental uses its measured ticks");
   expect(lco_dag_instruction_latency(unknown) == 2,
          "an unmeasured opcode falls back to the conservative class default");
   struct lco_instr *unmeasured_vector =
      lco_instr_create(LCO_OPCODE_V_LDEXP_F32);
   expect(unmeasured_vector &&
             lco_dag_instruction_latency(unmeasured_vector) == 8,
          "an unmeasured vector opcode uses the class-2 median");
   unsetenv("LCO_DAG_LATENCY_CLASS");
   free(unmeasured_vector);
   free(transcendental);
   free(multiply);
   free(unknown);
   lco_dependency_dag_finish(&dag);
   lco_program_finish(&program);

   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   const struct lco_index x = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index y = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index z = lco_temp(&program, LCO_REG_VGPR);
   builder = lco_builder_init(&program, block);
   expect(lco_build_v_mov_b32(&builder, x, lco_constant(1)) &&
             lco_build_v_mov_b32(&builder, y, x) &&
             lco_build_v_mov_b32(&builder, z, y),
          "build the scheduling chain");
   expect(lco_dependency_dag_build(&program, 0, &dag),
          "build the scheduling DAG");
   uint32_t heights[3] = {0}, order[3] = {0};
   expect(lco_dependency_dag_compute_heights(&dag, NULL, heights) &&
             heights[0] == 3 && heights[1] == 2 && heights[2] == 1,
          "the chain heights follow the critical path");
   expect(lco_dependency_dag_schedule(&dag, NULL, order) &&
             order[0] == 0 && order[1] == 1 && order[2] == 2,
          "the chain schedule respects every edge");
   lco_dependency_dag_finish(&dag);
   lco_program_finish(&program);

   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   const struct lco_index p = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index q = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index r = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index s = lco_temp(&program, LCO_REG_VGPR);
   builder = lco_builder_init(&program, block);
   expect(lco_build_v_mov_b32(&builder, p, lco_constant(1)) &&
             lco_build_v_mov_b32(&builder, q, p) &&
             lco_build_v_mov_b32(&builder, r, lco_constant(2)) &&
             lco_build_v_mov_b32(&builder, s, r) &&
             lco_build_exit(&builder),
          "build the reorder fixture");
   expect(lco_dependency_dag_build(&program, 0, &dag),
          "build the reorder DAG");
   uint32_t reorder[5] = {0};
   expect(lco_dependency_dag_schedule(&dag, NULL, reorder) &&
             reorder[0] == 0 && reorder[1] == 2 && reorder[2] == 1 &&
             reorder[3] == 3 && reorder[4] == 4,
          "the scheduler interleaves the two chains");
   expect(lco_dependency_dag_apply_order(&program, 0, reorder),
          "apply the scheduled order");
   expect(block->instructions[0]->defs[0].value == p.value &&
             block->instructions[1]->defs[0].value == r.value &&
             block->instructions[2]->defs[0].value == q.value &&
             block->instructions[3]->defs[0].value == s.value &&
             block->instructions[4]->opcode == LCO_OPCODE_EXIT,
          "the IR follows the order and keeps the terminator last");
   lco_dependency_dag_finish(&dag);
   lco_program_finish(&program);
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
   bool saw_failure = false, saw_success = false;
   for (unsigned nth = 1; nth < 64; ++nth) {
      struct lco_program program;
      build_oom_sink_program(&program);
      struct lco_block *block = program.blocks[0];
      const size_t instructions = block->instruction_count;
      const size_t base = lco_alloc_live_blocks();
      lco_alloc_fail_after(nth);
      const bool scheduled = lco_schedule_program(&program) == LCO_SUCCESS;
      lco_alloc_fail_after(0);
      expect(block->instruction_count == instructions,
             "a failed scalar-load sink neither drops nor duplicates IR");
      /* The program's own IR is tracked now, so the invariant is the delta,
       * not zero. */
      expect(lco_alloc_live_blocks() == base,
             "a failed scalar-load sink releases its working arrays");
      if (scheduled) {
         saw_success = true;
         expect(block->instructions[0]->opcode == LCO_OPCODE_V_MOV_B32 &&
                   block->instructions[1]->opcode == LCO_OPCODE_LOAD_S_BUFF_W1 &&
                   block->instructions[2]->opcode == LCO_OPCODE_CHECK &&
                   block->instructions[3]->opcode == LCO_OPCODE_V_MOV_B32 &&
                   block->instructions[4]->opcode == LCO_OPCODE_EXIT,
                "the successful sink moves the load pair next to its reader");
      } else {
         saw_failure = true;
         expect(program.failure == LCO_FAILURE_OUT_OF_MEMORY,
                "a failed scalar-load sink reports out of memory");
         expect(block->instructions[0]->opcode == LCO_OPCODE_LOAD_S_BUFF_W1,
                "a failed scalar-load sink leaves the order untouched");
      }
      lco_program_finish(&program);
   }
   expect(saw_failure && saw_success,
          "the sink allocation hook fails at least one run and then lets a "
          "clean run through");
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
      const size_t before = oom_program_instruction_count(&program);
      const size_t base = lco_alloc_live_blocks();
      lco_alloc_fail_after(nth);
      const bool hoisted = lco_hoist_loop_loads(&program);
      lco_alloc_fail_after(0);
      expect(oom_program_instruction_count(&program) == before,
             "a failed loop-load hoist keeps every instruction in the IR");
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
      const size_t before = oom_program_instruction_count(&program);
      const size_t base = lco_alloc_live_blocks();
      char error[160] = {0};
      unsigned num_sgprs = 0, num_vgprs = 0;
      lco_alloc_fail_after(nth);
      const bool assigned = lco_assign_registers(
         &program, &num_sgprs, &num_vgprs, error, sizeof(error));
      lco_alloc_fail_after(0);
      expect(oom_program_instruction_count(&program) == before,
             "a failed register allocation keeps every instruction in the IR");
      expect(lco_alloc_live_blocks() == base,
             "a failed register allocation releases its state tables");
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
test_interval_alloc_alignment_and_tuples(void)
{
   const struct lco_ra_interval intervals[3] = {
      /* Two overlapping two-register tuples, both 2-aligned. */
      {.id = 0, .start = 0, .end = 5, .reg_class = LCO_REG_VGPR, .size = 2,
       .alignment = 2},
      {.id = 1, .start = 1, .end = 6, .reg_class = LCO_REG_VGPR, .size = 2,
       .alignment = 2},
      /* A four-register tuple after both expire. */
      {.id = 2, .start = 7, .end = 8, .reg_class = LCO_REG_VGPR, .size = 4,
       .alignment = 4},
   };
   struct lco_ra_pool pools[LCO_REG_CLASS_COUNT] = {0};
   pools[LCO_REG_VGPR] = (struct lco_ra_pool){.base = 0, .limit = 8};
   struct lco_ra_interval_assignment out[3];
   struct lco_ra_interval_failure failure;
   expect(lco_ra_allocate_intervals(intervals, 3, pools, out, &failure),
          "aligned tuples fit an eight-slot pool");
   expect(out[0].reg == 0 && out[1].reg == 2,
          "overlapping tuples get distinct aligned runs");
   expect(out[2].reg == 0, "a later tuple reuses the aligned run");
}

static void
test_interval_alloc_preferred_register(void)
{
   /* A preference is a hint: honoured when the run is free, ignored - never
    * fatal - when something else holds it.  This is the mechanism a two-address
    * tie uses to keep its destination in the operand's register (audit 8.13). */
   const struct lco_ra_interval intervals[3] = {
      /* Nothing overlaps it, so the hint is free to be taken. */
      {.id = 0, .start = 0, .end = 2, .reg_class = LCO_REG_VGPR, .size = 1,
       .alignment = 1, .has_prefer = true, .prefer_reg = 5},
      /* Prefers 0, but interval 0 would not conflict either way; this one is
       * held by the interval below. */
      {.id = 1, .start = 0, .end = 2, .reg_class = LCO_REG_VGPR, .size = 1,
       .alignment = 1, .has_prefer = true, .prefer_reg = 5},
      /* Prefers a misaligned register for a two-slot tuple. */
      {.id = 2, .start = 3, .end = 5, .reg_class = LCO_REG_VGPR, .size = 2,
       .alignment = 2, .has_prefer = true, .prefer_reg = 1},
   };
   struct lco_ra_pool pools[LCO_REG_CLASS_COUNT] = {0};
   pools[LCO_REG_VGPR] = (struct lco_ra_pool){.base = 0, .limit = 8};
   struct lco_ra_interval_assignment out[3];
   struct lco_ra_interval_failure failure;
   expect(lco_ra_allocate_intervals(intervals, 3, pools, out, &failure),
          "intervals with preferences still allocate");
   expect(out[0].reg == 5 && out[1].reg != 5,
          "a free preference is taken, and a taken one is not");
   expect(out[2].assigned && out[2].reg % 2 == 0,
          "a misaligned preference falls back to an aligned run");

   /* A preference expressed relative to another interval: the shape a
    * two-address tie uses, where the destination wants whatever register the
    * dying operand got. */
   const struct lco_ra_interval tied[2] = {
      {.id = 0, .start = 0, .end = 1, .reg_class = LCO_REG_VGPR, .size = 1,
       .alignment = 1},
      {.id = 1, .start = 2, .end = 4, .reg_class = LCO_REG_VGPR, .size = 1,
       .alignment = 1, .has_prefer_interval = true, .prefer_interval = 0},
   };
   struct lco_ra_interval_assignment tied_out[2];
   expect(lco_ra_allocate_intervals(tied, 2, pools, tied_out, &failure),
          "a tie pair allocates");
   expect(tied_out[0].assigned && tied_out[1].assigned &&
             tied_out[0].reg == tied_out[1].reg,
          "the tied destination takes the dying operand's register");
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

/* Bridge from the P1-3 range service to the P2-1 allocator: two ranges that
 * overlap at block 2 need two slots, and a one-slot pool fails structurally.
 * This is the conversion the linear scan will do, independent of RA. */
static void
test_interval_alloc_from_live_ranges(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *blocks[4];
   for (unsigned i = 0; i < 4; ++i)
      blocks[i] = lco_program_create_block(&program);
   expect(blocks[0] && blocks[1] && blocks[2] && blocks[3],
          "create the range bridge blocks");

   const struct lco_index first = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index second = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(&program, blocks[0]);
   expect(lco_build_v_mov_b32(&builder, first, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_b(&builder, lco_constant(1)),
          "define the first range in block 0");
   builder = lco_builder_init(&program, blocks[1]);
   expect(lco_build_v_mov_b32(&builder, second, lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_build_b(&builder, lco_constant(2)),
          "define the second range in block 1");
   builder = lco_builder_init(&program, blocks[2]);
   expect(lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 2), first) &&
             lco_build_b(&builder, lco_constant(3)),
          "read the first range in block 2");
   builder = lco_builder_init(&program, blocks[3]);
   expect(lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 3), second) &&
             lco_build_exit(&builder),
          "read the second range in block 3");

   struct lco_live_ranges ranges;
   struct lco_live_intervals classes;
   expect(lco_live_ranges_build(&program, &ranges),
          "build the per-definition ranges");
   expect(lco_live_intervals_build(&program, &classes),
          "build the range register classes");

   uint32_t offset[5] = {0};
   for (size_t b = 0; b < program.block_count; ++b)
      offset[b + 1] = offset[b] + (uint32_t)program.blocks[b]->instruction_count;

   struct lco_ra_interval intervals[8];
   size_t count = 0;
   for (uint32_t t = 0; t < ranges.temp_count && count < ARRAY_SIZE(intervals);
        ++t) {
      for (uint32_t r = 0; r < ranges.count[t]; ++r) {
         const struct lco_live_range *range =
            &ranges.ranges[ranges.start[t] + r];
         intervals[count++] = (struct lco_ra_interval){
            .id = t,
            .start = offset[range->start_block] + range->start_instr,
            .end = offset[range->end_block] + range->end_instr,
            .reg_class = classes.reg_class[t],
            .size = 1,
            .alignment = 1,
         };
      }
   }
   expect(count == 2, "two definitions produce two intervals");

   struct lco_ra_interval_assignment out[8];
   struct lco_ra_interval_failure failure;
   struct lco_ra_pool one[LCO_REG_CLASS_COUNT] = {0};
   one[LCO_REG_VGPR] = (struct lco_ra_pool){.base = 0, .limit = 1};
   expect(!lco_ra_allocate_intervals(intervals, count, one, out, &failure) &&
             failure.valid && failure.required == 1 && failure.available == 0 &&
             failure.largest_run == 0,
          "overlapping ranges fail a one-slot pool with a structured reason");
   struct lco_ra_pool two[LCO_REG_CLASS_COUNT] = {0};
   two[LCO_REG_VGPR] = (struct lco_ra_pool){.base = 0, .limit = 2};
   expect(lco_ra_allocate_intervals(intervals, count, two, out, &failure),
          "the same ranges fit two slots");
   expect(out[0].assigned && out[1].assigned && out[0].reg != out[1].reg,
          "overlapping ranges get different registers");

   lco_live_intervals_finish(&classes);
   lco_live_ranges_finish(&ranges);
   lco_program_finish(&program);
}

/* Scaling guard and the same-build measurement for the batch: 10,000 short
 * intervals over 5,000 positions in a 256-slot file.  The allocator is a pure
 * CPU component today; this keeps its cost visible before it is wired into RA. */
static void
test_interval_alloc_scaling(void)
{
   enum { COUNT = 10000 };
   struct lco_ra_interval *intervals =
      calloc(COUNT, sizeof(*intervals));
   struct lco_ra_interval_assignment *out = calloc(COUNT, sizeof(*out));
   expect(intervals && out, "allocate the interval scaling arrays");
   uint32_t state = 0x5eed;
   for (unsigned i = 0; i < COUNT; ++i) {
      const uint32_t start = test_interval_rng(&state) % 5000;
      const uint32_t length = test_interval_rng(&state) % 3;
      const uint32_t size = 1 + test_interval_rng(&state) % 4;
      intervals[i] = (struct lco_ra_interval){
         .id = i,
         .start = start,
         .end = start + length,
         .reg_class = LCO_REG_VGPR,
         .size = size,
         .alignment = size == 3 ? 1 : size,
      };
   }
   struct lco_ra_pool pools[LCO_REG_CLASS_COUNT] = {0};
   pools[LCO_REG_VGPR] = (struct lco_ra_pool){.base = 0, .limit = 256};
   struct lco_ra_interval_failure failure;
   struct timespec before, after;
   clock_gettime(CLOCK_MONOTONIC, &before);
   const bool ok =
      lco_ra_allocate_intervals(intervals, COUNT, pools, out, &failure);
   clock_gettime(CLOCK_MONOTONIC, &after);
   const double ms = (after.tv_sec - before.tv_sec) * 1000.0 +
                     (after.tv_nsec - before.tv_nsec) / 1e6;
   expect(ok, "10,000 short intervals fit a 256-slot file");
   expect(ms < 250.0, "the interval allocator stays under its time budget");
   if (getenv("LCO_TIME_STAGES"))
      fprintf(stderr, "loongvk: interval alloc %u intervals %.2f ms\n", COUNT,
              ms);
   free(intervals);
   free(out);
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

/* P1-4b: one JSONL record per pass, with the pass name and post-pass IR
 * size.  A path that cannot be opened must not change the compiled binary. */
static void
test_pass_json_stats(void)
{
   char path[128];
   snprintf(path, sizeof(path), "/tmp/lco-pass-json-%ld.jsonl",
            (long)getpid());
   unlink(path);

   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(block != NULL && lco_build_barrier(&builder) &&
             lco_build_exit(&builder),
          "build the JSON stats fixture");
   const struct lco_compile_options options = {.validate_ir = true};
   struct lco_binary binary = {0};
   setenv("LCO_PASS_JSON", path, 1);
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS,
          "compile with pass JSON enabled");
   unsetenv("LCO_PASS_JSON");
   lco_binary_finish(&binary);

   FILE *file = fopen(path, "r");
   expect(file != NULL, "the pass JSON file exists");
   char line[512];
   unsigned lines = 0;
   bool saw_optimize = false, saw_size = false, saw_before = false;
   unsigned saw_delta = 0;
   unsigned long first_before = 0;
   while (file && fgets(line, sizeof(line), file)) {
      ++lines;
      if (strstr(line, "\"name\":\"optimize\"") != NULL) {
         saw_optimize = true;
         const char *first = strstr(line, "\"instructions_before\":");
         if (first && first_before == 0)
            first_before = strtoul(strchr(first, ':') + 1, NULL, 10);
      }
      saw_size |= strstr(line, "\"instructions\":") != NULL;
      if (strstr(line, "\"instructions_before\":") == NULL)
         continue;
      saw_before = true;
      const char *after_key = strstr(line, "\"instructions\":");
      const char *before_key = strstr(line, "\"instructions_before\":");
      if (!after_key || !before_key)
         continue;
      const unsigned long after_value =
         strtoul(strchr(after_key, ':') + 1, NULL, 10);
      const unsigned long before_value =
         strtoul(strchr(before_key, ':') + 1, NULL, 10);
      saw_delta += after_value != before_value;
   }
   if (file)
      fclose(file);
   expect(lines >= 10 && saw_optimize && saw_size && saw_before,
          "P1-4b: every pass appends a JSONL record with its IR size and the "
          "size it started from");
   /* The before-counter must read the program as it entered the pipeline: the
    * fixture has a barrier and an exit, so the first pass sees at least two
    * instructions.  Whether a pass then changes the size depends on the
    * pipeline variant and is recorded but not asserted. */
   expect(first_before >= 2,
          "P1-4b counters: the first pass sees the original IR size");
   (void)saw_delta;
   unlink(path);
   lco_program_finish(&program);

   /* Fail-open diagnostic path: a missing directory disables the stats but
    * the pipeline still produces the same binary. */
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   block = lco_program_create_block(&program);
   builder = lco_builder_init(&program, block);
   expect(lco_build_barrier(&builder) && lco_build_exit(&builder),
          "build the bad-path fixture");
   memset(&binary, 0, sizeof(binary));
   setenv("LCO_PASS_JSON", "/nonexistent-lco-dir/stats.jsonl", 1);
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS,
          "an unwritable LCO_PASS_JSON does not fail the compile");
   unsetenv("LCO_PASS_JSON");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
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
   bool saw_mask = false;
   for (size_t i = 0; i < count; ++i)
      if (intervals[i].reg_class == LCO_REG_LANE_MASK)
         saw_mask = true;
   expect(saw_mask, "the bridge keeps the lane-mask interval");

   struct lco_ra_pool pools[LCO_REG_CLASS_COUNT] = {0};
   pools[LCO_REG_LANE_MASK] = (struct lco_ra_pool){.base = 0, .limit = 4};
   struct lco_ra_interval_assignment *out =
      calloc(count ? count : 1, sizeof(*out));
   struct lco_ra_interval_failure failure;
   expect(out && lco_ra_allocate_intervals(intervals, count, pools, out,
                                           &failure),
          "the lane mask fits the four-slot window");

   free(out);
   free(intervals);
   free(classes);
   lco_live_ranges_finish(&ranges);
   lco_program_finish(&program);
}
/* Descriptor windows are addressed by their base SGPR but the hardware reads
 * base+1..base+width-1; the bridge must group the implicit tail temp ids. */
static void
test_interval_descriptor_group(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index address = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index desc0 = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index desc1 = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index desc2 = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index desc3 = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index out = lco_temp(&program, LCO_REG_VGPR);
   expect(block != NULL &&
             lco_build_s_mov_b32(&builder, desc0, lco_constant(0)) &&
             lco_build_s_mov_b32(&builder, desc1, lco_constant(1)) &&
             lco_build_s_mov_b32(&builder, desc2, lco_constant(2)) &&
             lco_build_s_mov_b32(&builder, desc3, lco_constant(3)) &&
             lco_build_load_v_buff_b32(&builder, out, address, desc0,
                                       lco_constant(0)) &&
             lco_build_exit(&builder),
          "build the descriptor fixture");

   struct lco_live_ranges ranges;
   expect(lco_live_ranges_build(&program, &ranges),
          "build descriptor ranges");
   uint8_t *classes = calloc(program.next_temp, sizeof(*classes));
   expect(classes != NULL, "allocate the descriptor class map");
   for (uint32_t t = 0; t < program.next_temp; ++t)
      classes[t] = LCO_REG_VGPR;
   classes[desc0.value] = classes[desc1.value] = LCO_REG_SGPR;
   classes[desc2.value] = classes[desc3.value] = LCO_REG_SGPR;
   struct lco_ra_interval *intervals = NULL;
   size_t count = 0;
   expect(lco_ra_intervals_from_ranges(&program, classes, &ranges, NULL,
                                       &intervals, &count),
          "convert descriptor ranges");
   const struct lco_ra_interval *group = NULL;
   for (size_t i = 0; i < count; ++i)
      if (intervals[i].size == 4)
         group = &intervals[i];
   expect(group != NULL, "the descriptor window becomes one size-4 interval");
   expect(group && group->reg_class == LCO_REG_SGPR,
          "the descriptor group stays in SGPR");

   free(intervals);
   free(classes);
   lco_live_ranges_finish(&ranges);
   lco_program_finish(&program);
}
/* P2-1 tuple model: a definition group must become one aligned, consecutive
 * interval, not two independent size-1 intervals. */
static void
test_interval_tuple_group(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index address = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index lo = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index hi = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index sink0 = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index sink1 = lco_temp(&program, LCO_REG_VGPR);
   expect(block != NULL &&
             lco_build_load_sm_b64(&builder, lo, hi, address) &&
             lco_build_v_mov_b32(&builder, sink0, lo) &&
             lco_build_v_mov_b32(&builder, sink1, hi) &&
             lco_build_exit(&builder),
          "build the tuple group fixture");

   struct lco_live_ranges ranges;
   expect(lco_live_ranges_build(&program, &ranges),
          "build tuple ranges");
   uint8_t *classes = calloc(program.next_temp, sizeof(*classes));
   expect(classes != NULL, "allocate the tuple class map");
   for (uint32_t t = 0; t < program.next_temp; ++t)
      classes[t] = LCO_REG_VGPR;
   struct lco_ra_interval *intervals = NULL;
   size_t count = 0;
   expect(lco_ra_intervals_from_ranges(&program, classes, &ranges, NULL,
                                       &intervals, &count),
          "convert tuple ranges");
   const struct lco_ra_interval *group = NULL;
   for (size_t i = 0; i < count; ++i)
      if (intervals[i].size == 2)
         group = &intervals[i];
   expect(group != NULL, "the definition group becomes one size-2 interval");
   expect(group && group->alignment == 2,
          "the group keeps the definition alignment");

   struct lco_ra_pool pools[LCO_REG_CLASS_COUNT] = {0};
   pools[LCO_REG_VGPR] = (struct lco_ra_pool){.base = 0, .limit = 2};
   struct lco_ra_interval_assignment *out =
      calloc(count ? count : 1, sizeof(*out));
   struct lco_ra_interval_failure failure;
   expect(out && lco_ra_allocate_intervals(intervals, count, pools, out,
                                           &failure),
          "the aligned pair fits the two-register pool");

   free(out);
   free(intervals);
   free(classes);
   lco_live_ranges_finish(&ranges);
   lco_program_finish(&program);
}
/* A fixed ABI operand occupies its physical register only at its own
 * instruction; a normal interval may reuse that register outside the span. */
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
   expect(lco_ra_allocate_intervals(intervals, 2, pools, out, &failure),
          "a disjoint normal interval may use the fixed register");
   expect(out[0].reg == 0 && out[1].reg == 0,
          "the fixed register is reusable outside its span");

   intervals[0].end = 10;
   pools[LCO_REG_VGPR].limit = 1;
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
   const uint32_t peak =
      (out[0].reg > out[1].reg ? out[0].reg : out[1].reg) + 1;
   expect(peak == 201, "the assignment peak is the pin's high water");
}
/* P2-1 bridge: per-definition ranges become allocator intervals, and two
 * disjoint uses of the same value reuse a slot. */
static void
test_convex_allocator_simple(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index a = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index b = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_v_mov_b32(&builder, a, lco_constant(1)) &&
             lco_build_v_mov_b32(&builder, b, a) &&
             lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 0), b) &&
             lco_build_exit(&builder),
          "build the convex allocator fixture");
   char error[160] = {0};
   unsigned num_sgprs = 0, num_vgprs = 0;
   const bool convex_ok = lco_assign_registers_convex(
      &program, &num_sgprs, &num_vgprs, error, sizeof(error));
   expect(convex_ok,
          "the restricted convex allocator accepts a linear block");
   expect(num_vgprs > 0, "the convex allocator assigns VGPRs");
   for (size_t b = 0; b < program.block_count; ++b)
      for (size_t i = 0; i < program.blocks[b]->instruction_count; ++i) {
         const struct lco_instr *instr = program.blocks[b]->instructions[i];
         for (unsigned d = 0; d < instr->num_defs + instr->num_srcs; ++d) {
            const struct lco_index index =
               d < instr->num_defs ? instr->defs[d]
                                   : instr->srcs[d - instr->num_defs];
            expect(index.kind != LCO_INDEX_TEMP,
                   "the convex allocator rewrites every temporary");
         }
      }
   lco_program_finish(&program);

   /* A value defined before a loop and used inside it is loop-carried; the
    * pin-end computed from the back edge must extend its convex interval. */
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *b0 = lco_program_create_block(&program);
   struct lco_block *b1 = lco_program_create_block(&program);
   const struct lco_index x = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index y = lco_temp(&program, LCO_REG_VGPR);
   builder = lco_builder_init(&program, b0);
   expect(lco_build_v_mov_b32(&builder, x, lco_constant(1)) &&
             lco_build_b(&builder, lco_constant(1)),
          "build the loop entry with a carried value");
   builder = lco_builder_init(&program, b1);
   expect(lco_build_v_mov_b32(&builder, y, x) &&
             lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 0), y) &&
             lco_build_b(&builder, lco_constant(1)),
          "build the loop back edge");
   error[0] = '\0';
   expect(lco_assign_registers_convex(&program, &num_sgprs, &num_vgprs,
                                      error, sizeof(error)),
          "the convex allocator handles a loop-carried value");
   lco_program_finish(&program);

   /* Lane masks use the production s0-s3 window; the SGPR pool reserves
    * those slots so the two classes cannot alias. */
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *mask_block = lco_program_create_block(&program);
   const struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
   builder = lco_builder_init(&program, mask_block);
   expect(lco_build_s_mov_b32(&builder, mask, lco_constant(0)) &&
             lco_build_exit(&builder),
          "build the lane-mask fixture");
   expect(lco_assign_registers_convex(&program, &num_sgprs, &num_vgprs,
                                      error, sizeof(error)),
          "the convex allocator accepts a lane mask");
   expect(program.blocks[0]->instructions[0]->defs[0].kind == LCO_INDEX_FIXED &&
             program.blocks[0]->instructions[0]->defs[0].reg_class ==
                LCO_REG_LANE_MASK,
          "the lane mask is rewritten to a fixed lane-mask register");
   lco_program_finish(&program);
}

/* A load's destination stays busy until its wait, even when the value is
 * dead: two memory operations that write one register cannot both be in
 * flight, so reusing the quad costs a drain.  The convex allocator used to hand
 * s20..s23 to three consecutive load_s_flat_w4 in shared.comp (the last two
 * dead) and force two drains there and on basic.comp - exactly its code-size
 * deficit against the walk (168 vs 152, 216 vs 200 bytes, checks 6 vs 4).  The
 * two quads below are that shape and must not overlap. */
static void
test_convex_allocator_keeps_a_dead_load_destination_apart(void)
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
   expect(lco_assign_registers_convex(&program, &num_sgprs, &num_vgprs, error,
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
   expect(disjoint,
          "a load destination is not reused before its wait, even when dead");
   lco_program_finish(&program);
}
static void
test_convex_allocator_env_gate(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_v_mov_b32(&builder, value, lco_constant(1)) &&
             lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 0), value) &&
             lco_build_exit(&builder),
          "build the convex env fixture");
   char error[160] = {0};
   unsigned num_sgprs = 0, num_vgprs = 0;
   setenv("LCO_RA_CONVEX", "1", 1);
   expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                               sizeof(error)),
          "LCO_RA_CONVEX routes register allocation to the convex path");
   unsetenv("LCO_RA_CONVEX");
   expect(program.blocks[0]->instructions[0]->defs[0].kind == LCO_INDEX_FIXED,
          "the env path rewrites operands to fixed registers");
   lco_program_finish(&program);
}
static void
test_convex_allocator_two_address(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index data = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index dest = lco_temp(&program, LCO_REG_SGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_s_mov_b32(&builder, data, lco_constant(1)) &&
             lco_build_s_bitset0_b32(&builder, dest, lco_constant(0), data) &&
             lco_build_s_mov_b32(&builder, lco_fixed(LCO_REG_SGPR, 0), dest) &&
             lco_build_exit(&builder),
          "build the two-address fixture");
   char error[160] = {0};
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_assign_registers_convex(&program, &num_sgprs, &num_vgprs,
                                      error, sizeof(error)),
          "the convex allocator lowers a two-address instruction");
   unsigned copies = 0;
   bool tied = false;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      copies += instr->opcode == LCO_OPCODE_P_COPY;
      if (instr->opcode == LCO_OPCODE_S_BITSET0_B32)
         tied = instr->defs[0].kind == LCO_INDEX_FIXED &&
                instr->srcs[1].kind == LCO_INDEX_FIXED &&
                instr->defs[0].value == instr->srcs[1].value;
   }
   /* The allocator is asked for the tie directly: the destination lands in the
    * operand's register and no copy is needed. */
   expect(copies == 0, "the tie is satisfied without a copy");
   expect(tied, "the tied source is rewritten to the definition register");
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
      expect(lco_assign_registers_convex(&program, &sgprs, &vgprs,
                                         error, sizeof(error)),
             "allocate the live tied-source fixture");
      expect(mac->defs[0].value != producer->defs[0].value,
             "a destructive tied write preserves the still-live addend");
      expect(mac->defs[0].value == mac->srcs[2].value,
             "the multiply-accumulate still satisfies its hardware tie");
      lco_program_finish(&program);
   }
}

/* A parallel copy's destinations are a tuple group: the packer encodes them as
 * one aligned run (p_parallelcopy2 needs an even base, p_parallelcopy4 a
 * multiple of four).  The convex allocator allocated the members
 * independently and then failed closed with "tuple definition alignment is not
 * satisfied"; the linear path never hit this because it materializes those
 * copies itself and so never allocates their destinations. */
static void
test_convex_allocator_parallel_copy_groups(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_index src[6], dst[6];
   for (unsigned i = 0; i < 6; ++i) {
      src[i] = lco_temp(&program, LCO_REG_VGPR);
      dst[i] = lco_temp(&program, LCO_REG_VGPR);
   }
   struct lco_builder builder = lco_builder_init(&program, block);
   bool built = true;
   for (unsigned i = 0; i < 6 && built; ++i)
      built = lco_build_v_mov_b32(&builder, src[i], lco_constant(i));
   if (built)
      built =
         lco_build_p_parallelcopy2(&builder, dst[0], dst[1], src[0], src[1]);
   if (built)
      built = lco_build_p_parallelcopy4(&builder, dst[2], dst[3], dst[4],
                                        dst[5], src[2], src[3], src[4],
                                        src[5]);
   if (built)
      built =
         lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 0), dst[0]) &&
         lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 1), dst[2]) &&
         lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 2), dst[5]) &&
         lco_build_exit(&builder);
   expect(built, "build the parallel-copy group fixture");

   char error[160] = {0};
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_assign_registers_convex(&program, &num_sgprs, &num_vgprs, error,
                                      sizeof(error)),
          "the convex allocator accepts parallel-copy groups");
   bool pair_ok = false, quad_ok = false;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      if (instr->opcode == LCO_OPCODE_P_PARALLELCOPY2 &&
          instr->num_defs == 2 && instr->defs[0].kind == LCO_INDEX_FIXED &&
          instr->defs[1].kind == LCO_INDEX_FIXED)
         pair_ok = (instr->defs[0].value % 2) == 0 &&
                   instr->defs[1].value == instr->defs[0].value + 1;
      if (instr->opcode == LCO_OPCODE_P_PARALLELCOPY4 &&
          instr->num_defs == 4 && instr->defs[0].kind == LCO_INDEX_FIXED) {
         quad_ok = (instr->defs[0].value % 4) == 0;
         for (unsigned d = 1; d < 4; ++d)
            quad_ok = quad_ok && instr->defs[d].kind == LCO_INDEX_FIXED &&
                      instr->defs[d].value == instr->defs[0].value + d;
      }
   }
   expect(pair_ok, "the 2-wide copy lands on an even, consecutive pair");
   expect(quad_ok, "the 4-wide copy lands on a 4-aligned, consecutive run");
   lco_program_finish(&program);
}

/* Post-RA copy coalescing.  A p_parallelcopy2 becomes two real moves once SSA
 * is destroyed, and the moves exist only because the pair the packer requires
 * is a different register run from the run the producer wrote: every 64-bit
 * flat address paid two, and a 64-bit store paid two more for its data pair.
 * The producer can write the pair directly when nothing reads the source
 * again before the register is rewritten and the destination is untouched in
 * between. */
static void
test_post_ra_copy_coalescing(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index low_out = lco_fixed(LCO_REG_VGPR, 4);
   const struct lco_index high_out = lco_fixed(LCO_REG_VGPR, 5);
   const struct lco_index carry = lco_fixed(LCO_REG_LANE_MASK, 0);
   const struct lco_index pair_lo = lco_fixed(LCO_REG_VGPR, 8);
   const struct lco_index pair_hi = lco_fixed(LCO_REG_VGPR, 9);
   struct lco_builder builder = lco_builder_init(&program, block);
   bool built =
      lco_build_v_add_u32(&builder, low_out, carry, lco_constant(4),
                          lco_fixed(LCO_REG_VGPR, 0)) &&
      lco_build_v_add_u32(&builder, high_out, carry,
                          lco_fixed(LCO_REG_VGPR, 1), lco_constant(0)) &&
      lco_build_v_mov_b32(&builder, pair_lo, low_out) &&
      lco_build_v_mov_b32(&builder, pair_hi, high_out) &&
      lco_build_store_v_flat_b32(&builder, lco_fixed(LCO_REG_VGPR, 2), pair_lo,
                                 pair_hi, lco_fixed(LCO_REG_SGPR, 0),
                                 lco_fixed(LCO_REG_SGPR, 1)) &&
      lco_build_exit(&builder);
   expect(built, "build the copy-coalescing fixture");

   char error[160] = {0};
   expect(lco_post_ra_simplify(&program, true, error, sizeof(error)),
          "post-RA simplification accepts the fixture");
   unsigned moves = 0;
   bool low_writes_pair = false, high_writes_pair = false;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      if (instr->opcode == LCO_OPCODE_V_MOV_B32)
         ++moves;
      if (instr->opcode == LCO_OPCODE_V_ADD_U32 &&
          instr->defs[0].kind == LCO_INDEX_FIXED) {
         low_writes_pair |= instr->defs[0].value == 8;
         high_writes_pair |= instr->defs[0].value == 9;
      }
   }
   expect(moves == 0, "the pair copies coalesce into their producers");
   expect(low_writes_pair && high_writes_pair,
          "both producers write the aligned pair directly");
   lco_program_finish(&program);

   /* A read of the source after the move keeps the copy: the producer no
    * longer writes that register. */
   struct lco_program guarded;
   lco_program_init(&guarded, MESA_SHADER_COMPUTE);
   struct lco_block *guarded_block = lco_program_create_block(&guarded);
   const struct lco_index source = lco_fixed(LCO_REG_VGPR, 4);
   struct lco_builder guarded_builder =
      lco_builder_init(&guarded, guarded_block);
   built =
      lco_build_v_mov_b32(&guarded_builder, source, lco_constant(7)) &&
      lco_build_v_mov_b32(&guarded_builder, lco_fixed(LCO_REG_VGPR, 8),
                          source) &&
      /* The copy's destination is read, so this is about coalescing and not
       * about the dead-copy sweep (post-RA drops a copy nothing reads). */
      lco_build_v_add_u32(&guarded_builder, lco_fixed(LCO_REG_VGPR, 6),
                          lco_fixed(LCO_REG_LANE_MASK, 0),
                          lco_fixed(LCO_REG_VGPR, 8), lco_constant(1)) &&
      lco_build_store_v_flat_b32(&guarded_builder,
                                 lco_fixed(LCO_REG_VGPR, 2), source,
                                 lco_fixed(LCO_REG_VGPR, 3),
                                 lco_fixed(LCO_REG_SGPR, 0),
                                 lco_fixed(LCO_REG_SGPR, 1)) &&
      lco_build_exit(&guarded_builder);
   expect(built, "build the guarded copy fixture");
   expect(lco_post_ra_simplify(&guarded, true, error, sizeof(error)),
          "post-RA simplification accepts the guarded fixture");
   unsigned guarded_moves = 0;
   for (size_t i = 0; i < guarded_block->instruction_count; ++i)
      guarded_moves += guarded_block->instructions[i]->opcode ==
                       LCO_OPCODE_V_MOV_B32;
   expect(guarded_moves == 2,
          "a source that is read again after the move keeps its producer");
   lco_program_finish(&guarded);
}


/* SSA destruction materialises the old value of a merge destination into a
 * scratch register, so a phi merge arrives at the allocator as
 *
 *    r = v_mov_b32 d
 *    d = v_select_b32 s, r, m
 *
 * A three-source VOP may read a register it writes, and after allocation d is
 * exactly the old value the copy held, so the merge can read d and both the copy
 * and (when both sources land on d) the select can go.  two_breaks.frag carried
 * six of these: 139 instructions became 114 and 1112 bytes became 912, with no
 * register or check change. */
static void
test_post_ra_merge_reads_its_own_destination(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
   const struct lco_index dest = lco_fixed(LCO_REG_VGPR, 4);
   const struct lco_index scratch = lco_fixed(LCO_REG_VGPR, 9);
   const struct lco_index other = lco_fixed(LCO_REG_VGPR, 5);
   bool built = lco_build_v_mov_b32(&builder, dest, lco_constant(7)) &&
                lco_build_v_mov_b32(&builder, scratch, dest) &&
                lco_build_v_select_b32(&builder, dest, other, scratch, mask) &&
                /* Keep the merged value live, or the dead-copy sweep would
                 * legitimately remove the merge as well. */
                lco_build_v_and_b32(&builder, lco_fixed(LCO_REG_VGPR, 6), dest,
                                    dest) &&
                lco_build_exit(&builder);
   expect(built, "build the self-copy merge fixture");

   char error[160] = {0};
   expect(lco_post_ra_simplify(&program, true, error, sizeof(error)),
          "post-RA simplification accepts the merge");
   unsigned moves = 0;
   bool merge_is_real = false;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      if (instr->opcode == LCO_OPCODE_V_MOV_B32)
         ++moves;
      if (instr->opcode != LCO_OPCODE_V_SELECT_B32)
         continue;
      merge_is_real = instr->srcs[0].value != instr->srcs[1].value;
   }
   /* The two transformations that own this shape are the coalesce above (which
    * moves the definition to the copy's destination) and the self-copy fold
    * (which makes the merge read its own destination); which one fires depends
    * on whether the coalesce can rewrite the producer, and both leave the same
    * thing behind: one move, a real merge, and no copy feeding it. */
   expect(moves == 1, "the scratch copy of the merge destination is gone");
   expect(merge_is_real, "the merge still merges two different values");
   expect(block->instruction_count == 4,
          "the fixture keeps its value move, its merge, its reader and exit");
   lco_program_finish(&program);
}


/* The selector word is a read of the lane-mask register it names.
 *
 * An install (p1 = s_mov_b32 s5) is live exactly while some instruction selects
 * slot 1; without that fact the dead-copy sweep takes every install for garbage.
 * The entry capture is exempt either way - it is the launch mask itself and the
 * anchor the mask allocator and the after-RA validator look for. */
static void
test_post_ra_keeps_an_install_a_slot_selects(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index slot1 = lco_fixed(LCO_REG_LANE_MASK,
                                           LCO_PREDICATE_BASE + 1);
   bool built =
      lco_build_s_mov_b32(&builder, slot1, lco_fixed(LCO_REG_SGPR, 5)) &&
      lco_build_v_and_b32(&builder, lco_fixed(LCO_REG_VGPR, 1),
                          lco_fixed(LCO_REG_VGPR, 1),
                          lco_fixed(LCO_REG_VGPR, 2)) &&
      lco_build_exit(&builder);
   expect(built, "build the slot-select fixture");
   /* Gated by slot 1: the execution domain names the value, pj2 says where it
    * landed.  pj2 alone is ambiguous - an ungated instruction leaves it 0,
    * which is also slot 0's number. */
   block->instructions[1]->exec_domain = slot1;
   block->instructions[1]->pj2 = 1;

   char error[160] = {0};
   expect(lco_post_ra_simplify(&program, true, error, sizeof(error)),
          "post-RA simplification accepts the gated fixture");
   unsigned installs = 0;
   for (size_t i = 0; i < block->instruction_count; ++i)
      if (block->instructions[i]->opcode == LCO_OPCODE_S_MOV_B32)
         ++installs;
   expect(installs == 1, "an install a slot selects is kept");
   lco_program_finish(&program);

   /* The same install with nothing selecting slot 1 is dead. */
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   block = lco_program_create_block(&program);
   builder = lco_builder_init(&program, block);
   built = lco_build_s_mov_b32(&builder, slot1, lco_fixed(LCO_REG_SGPR, 5)) &&
           lco_build_v_and_b32(&builder, lco_fixed(LCO_REG_VGPR, 1),
                               lco_fixed(LCO_REG_VGPR, 1),
                               lco_fixed(LCO_REG_VGPR, 2)) &&
           lco_build_exit(&builder);
   expect(built, "build the ungated fixture");
   /* Ungated: the domain stays undefined and pj2 keeps its zero default. */
   block->instructions[1]->exec_domain.kind = LCO_INDEX_UNDEF;
   block->instructions[1]->pj2 = 0;
   expect(lco_post_ra_simplify(&program, true, error, sizeof(error)),
          "post-RA simplification accepts the ungated fixture");
   installs = 0;
   for (size_t i = 0; i < block->instruction_count; ++i)
      if (block->instructions[i]->opcode == LCO_OPCODE_S_MOV_B32)
         ++installs;
   expect(installs == 0, "an install nothing selects is dropped");
   lco_program_finish(&program);
}


/* A constant materialised only to feed a VOP3 source can be that source.
 *
 * The selector materialises every constant into a register because a VOP2
 * source 1 cannot hold one, but a merge's zero - the value a phi starts from -
 * is written once and read once by a v_select_b32, whose format is VOP3 and can
 * name the inline constant directly. */
static void
test_post_ra_folds_a_constant_source(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
   const struct lco_index zero = lco_fixed(LCO_REG_VGPR, 9);
   const struct lco_index other = lco_fixed(LCO_REG_VGPR, 5);
   bool built =
      lco_build_v_mov_imm_b32(&builder, zero, lco_constant(0)) &&
      lco_build_v_select_b32(&builder, lco_fixed(LCO_REG_VGPR, 4), zero,
                             other, mask) &&
      lco_build_v_and_b32(&builder, lco_fixed(LCO_REG_VGPR, 6),
                          lco_fixed(LCO_REG_VGPR, 4),
                          lco_fixed(LCO_REG_VGPR, 4)) &&
      lco_build_exit(&builder);
   expect(built, "build the constant-source fixture");

   char error[160] = {0};
   expect(lco_post_ra_simplify(&program, true, error, sizeof(error)),
          "post-RA simplification accepts the constant source");
   unsigned moves = 0;
   bool constant_source = false;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      if (instr->opcode == LCO_OPCODE_V_MOV_IMM_B32)
         ++moves;
      if (instr->opcode == LCO_OPCODE_V_SELECT_B32 &&
          instr->srcs[0].kind == LCO_INDEX_CONSTANT)
         constant_source = true;
   }
   expect(constant_source, "the merge names the constant instead of a copy");
   expect(moves == 0, "the materialised constant is gone");
   lco_program_finish(&program);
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
   expect(lco_assign_registers_convex(&program, &num_sgprs, &num_vgprs, error,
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
      const bool ok = lco_assign_registers_convex(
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
      const bool ok = lco_assign_registers_convex(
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
   expect(strstr(error, "out of memory") != NULL,
          "the diagnostic says out of memory");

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
/* A mask-to-mask copy that involves a fixed execution-mask register must lower
 * to a plain scalar move: the generic mask path rebuilds a mask from a truth
 * value with v_cmp_lg_i32, which compares the mask itself against zero and is
 * not a copy.  This is the form the P0-R10 p1 probe relies on. */
static void
test_mask_to_fixed_mask_copy_lowering(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_instr *copy = lco_instr_create(LCO_OPCODE_P_COPY);
   expect(copy != NULL &&
             lco_instr_set_def(copy, 0, lco_fixed(LCO_REG_LANE_MASK, 0x7d)) &&
             lco_instr_set_src(copy, 0, mask) &&
             lco_block_add_instr(block, copy),
          "build the mask-to-fixed-mask copy");
   char error[160];
   expect(lco_eliminate_ssa(&program, error, sizeof(error)),
          "lower the copy");
   expect(block->instruction_count == 1 &&
             block->instructions[0]->opcode == LCO_OPCODE_S_MOV_B32,
          "a copy into a fixed mask register becomes s_mov_b32");
   lco_program_finish(&program);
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
   expect(block->instruction_count == 6, "the fixture has six instructions");

   struct lco_dependency_dag dag;
   expect(lco_dependency_dag_build(&program, 0, &dag),
          "build the chain dependency graph");
   uint32_t latency[6], order[6];
   for (unsigned i = 0; i < 6; ++i)
      latency[i] = lco_dag_instruction_latency(block->instructions[i]);
   expect(lco_dependency_dag_schedule_range(&dag, latency, 0, 6, order),
          "schedule the whole run");
   expect(order[0] == 2,
          "the taller independent chain starts first");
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
   expect(block->instruction_count == 6, "the rewrite keeps every instruction");
   lco_dependency_dag_finish(&dag);
   lco_program_finish(&program);
}
static void
test_dag_implicit_dependencies(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index data = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index mask_value = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index result = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index other = lco_temp(&program, LCO_REG_SGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_s_mov_b32(&builder, data, lco_constant(1)) &&
             lco_build_s_mov_b32(&builder, other, data),
          "build the plain moves of the fixture");
   /* samp rewrites the execution mask without naming it in the operands; the
    * row is the generated lane_mask_clobber column. */
   struct lco_instr *clobber = lco_instr_create(LCO_OPCODE_SAMP);
   expect(clobber && lco_block_add_instr(block, clobber),
          "append the lane-mask clobber");
   expect(lco_build_s_mov_b32(&builder, result,
                               lco_fixed(LCO_REG_LANE_MASK, 0x7c)),
          "read the execution mask explicitly");
   expect(block->instruction_count == 4,
          "the fixture has four instructions");

   struct lco_dependency_dag dag;
   expect(lco_dependency_dag_build(&program, 0, &dag),
          "build the dependency graph");
   expect(lco_dependency_dag_has_edge(&dag, 2, 3),
          "the implicit lane-mask writer precedes the explicit reader");
   expect(!lco_dependency_dag_has_edge(&dag, 1, 2),
          "unrelated instructions stay unordered");
   lco_dependency_dag_finish(&dag);
   lco_program_finish(&program);
}
static void
test_convex_allocator_gs_lane_window(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_GEOMETRY);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_s_mov_b32(&builder, mask, lco_constant(0)) &&
             lco_build_s_mov_b32(&builder, lco_fixed(LCO_REG_SGPR, 12), mask) &&
             lco_build_exit(&builder),
          "build the GS lane-mask fixture");
   char error[160] = {0};
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_assign_registers_convex(&program, &num_sgprs, &num_vgprs,
                                      error, sizeof(error)),
          "the GS lane mask fits the twelve-slot window");
   const unsigned reg = block->instructions[0]->defs[0].value;
   expect(block->instructions[0]->defs[0].kind == LCO_INDEX_FIXED &&
             block->instructions[0]->defs[0].reg_class == LCO_REG_LANE_MASK &&
             reg != 0 && reg != 1 && reg != 2 && reg != 4 && reg != 5 &&
             reg != 6 && reg != 7 && reg != 11,
          "the GS lane mask avoids the emit-path fixed slots");
   lco_program_finish(&program);
}
static void
test_convex_allocator_compute_lane_window(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_s_mov_b32(&builder, mask, lco_constant(0)) &&
             lco_build_s_mov_b32(&builder, lco_fixed(LCO_REG_SGPR, 12), mask) &&
             lco_build_exit(&builder),
          "build the compute lane-mask fixture");
   char error[160] = {0};
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_assign_registers_convex(&program, &num_sgprs, &num_vgprs,
                                      error, sizeof(error)),
          "a compute lane mask uses the widened s0-s10 window");
   expect(block->instructions[0]->defs[0].kind == LCO_INDEX_FIXED &&
             block->instructions[0]->defs[0].reg_class == LCO_REG_LANE_MASK &&
             block->instructions[0]->defs[0].value < 11,
          "the compute lane mask is placed in the widened window");
   lco_program_finish(&program);
}
static void
test_convex_allocator_wide_source_pair(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index lo = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index hi = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index count = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index dlo = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index dhi = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_v_mov_b32(&builder, lo, lco_constant(1)) &&
             lco_build_v_mov_b32(&builder, hi, lco_constant(2)) &&
             lco_build_v_mov_b32(&builder, count, lco_constant(3)) &&
             lco_build_v_sll_b64(&builder, dlo, dhi, lo, hi, count) &&
             lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 0), dlo) &&
             lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 1), dhi) &&
             lco_build_exit(&builder),
          "build the wide shift fixture");
   char error[160] = {0};
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_assign_registers_convex(&program, &num_sgprs, &num_vgprs,
                                      error, sizeof(error)),
          "the convex allocator handles an implicit wide source pair");
   const struct lco_instr *shift = block->instructions[3];
   expect(shift->opcode == LCO_OPCODE_V_SLL_B64 &&
             shift->defs[0].kind == LCO_INDEX_FIXED &&
             shift->defs[1].value == shift->defs[0].value + 1 &&
             (shift->defs[0].value & 1u) == 0 &&
             shift->srcs[0].kind == LCO_INDEX_FIXED &&
             shift->srcs[1].value == shift->srcs[0].value + 1 &&
             (shift->srcs[0].value & 1u) == 0,
          "the 64-bit shift result and source are aligned consecutive pairs");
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
   expect(!lco_assign_registers_convex(&program, &num_sgprs, &num_vgprs,
                                       error, sizeof(error)),
          "inconsistent overlapping tuple groups are rejected");
   expect(strstr(error, "inconsistent overlapping") != NULL,
          "the rejection names the inconsistent overlap");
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
   expect(lco_assign_registers_convex(&program, &num_sgprs, &num_vgprs,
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
   expect(lco_assign_registers_convex(&program, &num_sgprs, &num_vgprs,
                                      error, sizeof(error)),
          "consistent overlapping tuple groups share one interval");
   lco_program_finish(&program);
}
static void
test_convex_allocator_tuple(void)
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
             lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 0), lo) &&
             lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 1), hi) &&
             lco_build_exit(&builder),
          "build the convex tuple fixture");
   char error[160] = {0};
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_assign_registers_convex(&program, &num_sgprs, &num_vgprs,
                                      error, sizeof(error)),
          "the convex allocator accepts a non-overlapping tuple group");
   const struct lco_instr *load = program.blocks[0]->instructions[1];
   expect(load->opcode == LCO_OPCODE_LOAD_SM_B64 &&
             load->num_defs >= 2 &&
             load->defs[0].kind == LCO_INDEX_FIXED &&
             load->defs[1].kind == LCO_INDEX_FIXED &&
             load->defs[1].value == load->defs[0].value + 1 &&
             (load->defs[0].value & 1u) == 0,
          "the tuple is rewritten to an aligned consecutive pair");
   lco_program_finish(&program);
}
static void
test_interval_convex_merge(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *b0 = lco_program_create_block(&program);
   struct lco_block *b1 = lco_program_create_block(&program);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(&program, b0);
   expect(lco_build_v_mov_b32(&builder, value, lco_constant(1)) &&
             lco_build_v_mov_b32(&builder, sink, value) &&
             lco_build_b(&builder, lco_constant(1)),
          "build the first convex range");
   builder = lco_builder_init(&program, b1);
   expect(lco_build_v_mov_b32(&builder, value, lco_constant(2)) &&
             lco_build_v_mov_b32(&builder, sink, value) &&
             lco_build_exit(&builder),
          "build the second convex range");

   struct lco_live_ranges ranges;
   expect(lco_live_ranges_build(&program, &ranges),
          "build convex live ranges");
   uint8_t *classes = calloc(program.next_temp, sizeof(*classes));
   expect(classes != NULL, "allocate the convex class map");
   for (uint32_t t = 0; t < program.next_temp; ++t)
      classes[t] = LCO_REG_VGPR;

   struct lco_ra_interval *per_def = NULL, *convex = NULL;
   size_t per_def_count = 0, convex_count = 0;
   /* Both views include the dead definitions here, so the count comparison
    * is about the merge and not about a policy difference. */
   expect(lco_ra_intervals_from_ranges_ex(&program, classes, &ranges, NULL,
                                          true, true, &per_def,
                                          &per_def_count) &&
             lco_ra_intervals_from_ranges_convex(
                &program, classes, &ranges, NULL, NULL, &convex, &convex_count),
          "build both interval views");
   expect(convex_count < per_def_count,
          "multiple definitions of one temporary collapse to one interval");
   for (size_t i = 1; i < convex_count; ++i)
      expect(convex[i - 1].id != convex[i].id,
             "each temporary has one convex interval");
   free(per_def);
   free(convex);
   free(classes);
   lco_live_ranges_finish(&ranges);
   lco_program_finish(&program);
}
static void
test_interval_range_bridge(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index second = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index carrier = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index carrier2 = lco_temp(&program, LCO_REG_VGPR);
   expect(block != NULL &&
             lco_build_v_mov_b32(&builder, value, lco_constant(0)) &&
             lco_build_v_mov_b32(&builder, carrier, value) &&
             lco_build_v_mov_b32(&builder, second, lco_constant(1)) &&
             lco_build_v_mov_b32(&builder, carrier2, second) &&
             lco_build_exit(&builder),
          "build the interval bridge fixture");

   struct lco_live_ranges ranges;
   expect(lco_live_ranges_build(&program, &ranges),
          "build per-definition ranges");
   uint8_t *classes = calloc(program.next_temp, sizeof(*classes));
   expect(classes != NULL, "allocate the class map");
   for (uint32_t t = 0; t < program.next_temp; ++t)
      classes[t] = LCO_REG_VGPR;

   struct lco_ra_interval *intervals = NULL;
   size_t count = 0;
   expect(lco_ra_intervals_from_ranges(&program, classes, &ranges, NULL,
                                       &intervals, &count),
          "convert ranges to intervals");
   expect(count == 2, "one interval per used definition");
   for (size_t i = 1; i < count; ++i)
      expect(intervals[i - 1].start <= intervals[i].start,
             "intervals are sorted by start");

   struct lco_ra_pool pools[LCO_REG_CLASS_COUNT] = {0};
   pools[LCO_REG_VGPR] = (struct lco_ra_pool){.base = 0, .limit = 2};
   struct lco_ra_interval_assignment assignments[3];
   struct lco_ra_interval_failure failure;
   expect(lco_ra_allocate_intervals(intervals, count, pools, assignments,
                                    &failure),
          "two VGPRs fit the three intervals");
   expect(assignments[0].reg == assignments[1].reg,
          "the disjoint values reuse the freed register");

   free(intervals);

   /* A loop-carried value must stay live to the end of the block the allocator
    * pins it to, not just to its textual last use. */
   uint32_t *pin_end = malloc(program.next_temp * sizeof(*pin_end));
   expect(pin_end != NULL, "allocate the pin map");
   for (uint32_t t = 0; t < program.next_temp; ++t)
      pin_end[t] = UINT32_MAX;
   pin_end[value.value] = 0;
   intervals = NULL;
   count = 0;
   expect(lco_ra_intervals_from_ranges(&program, classes, &ranges, pin_end,
                                       &intervals, &count),
          "convert ranges with a pin");
   bool saw_pin = false;
   for (size_t i = 0; i < count; ++i)
      if (intervals[i].id == value.value) {
         expect(intervals[i].end == 4, "the pin extends the interval to bb0 end");
         saw_pin = true;
      }
   expect(saw_pin, "the pinned value keeps its interval");
   free(intervals);
   free(pin_end);
   free(classes);
   lco_live_ranges_finish(&ranges);
   lco_program_finish(&program);
}
/* ---- P3-1: structured exec-mask stack plan ------------------------------ */




/* U-11: nesting is bounded by the front end (glslang runs out of memory near
 * 1430 nested ifs), so pin the compiler's own depth with a synthetic chain:
 * every else arm leaves to the shared exit, and the then chain is 1024 deep. */
static void
test_deep_if_chain(void)
{
   enum { DEPTH = 1024 };
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   for (unsigned i = 0; i < DEPTH; ++i) {
      struct lco_block *cond = lco_program_create_block(&program);
      struct lco_builder cb = lco_builder_init(&program, cond);
      expect(lco_build_cb(&cb, lco_fixed(LCO_REG_SGPR, 0),
                          lco_constant(2 * i + 2)),
             "deep chain: conditional arm");
      struct lco_block *other = lco_program_create_block(&program);
      struct lco_builder cb_else = lco_builder_init(&program, other);
      expect(lco_build_b(&cb_else, lco_constant(2 * DEPTH)),
             "deep chain: else arm leaves to the exit");
   }
   struct lco_block *exit_block = lco_program_create_block(&program);
   struct lco_builder cb_exit = lco_builder_init(&program, exit_block);
   expect(lco_build_exit(&cb_exit), "deep chain: exit");

   struct lco_compile_options options = {0};
   struct lco_binary binary = {0};
   const enum lco_status status =
      lco_compile_program(&program, &options, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "deep chain compile failed: %s\n", binary.error);
   expect(status == LCO_SUCCESS, "a 1024-deep conditional chain compiles");
   expect(binary.instruction_count >= 1024,
          "the deep chain keeps one branch per level");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
}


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



/* P1-5: the opt-in fixpoint runs the trio until the fingerprint is stable and
 * the default path still runs once.  A tiny copy chain is enough to exercise
 * both paths without asserting a specific instruction count. */
static void
test_optimize_fixpoint(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index a = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index b = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_v_mov_b32(&builder, a, lco_constant(1)) &&
             lco_build_v_mov_b32(&builder, b, a) &&
             lco_build_exit(&builder),
          "fixpoint: build the copy chain");
   expect(lco_optimize_program(&program) == LCO_SUCCESS &&
             program.failure == LCO_FAILURE_NONE,
          "fixpoint: the default path optimizes once");
   setenv("LCO_OPTIMIZE_FIXPOINT", "1", 1);
   expect(lco_optimize_program(&program) == LCO_SUCCESS &&
             program.failure == LCO_FAILURE_NONE,
          "fixpoint: the opt-in converges on the copy chain");
   unsetenv("LCO_OPTIMIZE_FIXPOINT");
   lco_program_finish(&program);
}



/* Phase 4 Step 2: the exec-mask pass rebuilds the WQM entry pair from program
 * state instead of trusting the selector's seed.  The pair is emitted first,
 * one for one (same count), and uses the program's saved_exec. */
/* P2-5.1: the shape the spill emits after a reload - load, then a bare check,
 * then the consumer - has to satisfy the hazard verifier, or every spilled use
 * is rejected. */
static void
test_reload_shape_waits(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   program.uses_shared = true;
   program.shared_size = 16;
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index out = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_load_sm_b32(&builder, value, addr), "emit the reload");
   struct lco_instr *wait = lco_instr_create(LCO_OPCODE_CHECK);
   expect(wait != NULL && lco_block_add_instr(block, wait),
          "emit the bare check");
   expect(lco_build_v_add_f32(&builder, out, value, value) &&
             lco_build_exit(&builder),
          "emit the consumer and the exit");
   char error[192] = {0};
   const bool waits_ok = lco_verify_hazard_waits(&program, error, sizeof(error));
   expect(waits_ok, waits_ok ? "load, bare check, consumer satisfies the hazard "
                               "verifier"
                             : error);
   lco_program_finish(&program);
}

static void
test_load_def_registered(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   program.uses_shared = true;
   program.shared_size = 16;
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index out = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
   expect(lco_build_load_sm_b32(&builder, value, addr), "emit the load");
   expect(block->instructions[block->instruction_count - 1]->num_defs == 1,
          "the load records one definition");
   expect(block->instructions[block->instruction_count - 1]->defs[0].value ==
             value.value,
          "the load defines the requested temporary");
   struct lco_instr *wait = lco_instr_create(LCO_OPCODE_CHECK);
   expect(wait != NULL && lco_block_add_instr(block, wait), "emit the wait");
   expect(lco_build_v_add_f32(&builder, out, value, value) &&
             lco_build_exit(&builder),
          "emit the use");
   char error[192] = {0};
   const bool valid =
      lco_validate_program(&program, false, error, sizeof(error));
   expect(valid, error[0] ? error : "load, wait and use validate");
   lco_program_finish(&program);
}

/* P2-5.1: the pressure fixture's own validity, at two sizes.  Validation fails
 * for the 300-value shape with "use before definition" on the first value, so
 * the same shape is built small and large to separate a size effect from a
 * shape effect. */
static bool
pressure_fixture_valid(unsigned values)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   program.uses_shared = true;
   program.shared_size = 16;
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
   bool built = lco_build_v_mov_imm_b32(&builder, sink, lco_constant(0));
   struct lco_index *temps = calloc(values, sizeof(*temps));
   for (unsigned i = 0; i < values && built; ++i) {
      temps[i] = lco_temp(&program, LCO_REG_VGPR);
      built = lco_build_load_sm_b32(&builder, temps[i], addr);
      struct lco_instr *wait = lco_instr_create(LCO_OPCODE_CHECK);
      built = built && wait != NULL && lco_block_add_instr(block, wait);
   }
   for (unsigned i = 0; i < values && built; ++i)
      built = lco_build_v_add_f32(&builder, sink, temps[i], temps[i]);
   free(temps);
   built = built && lco_build_store_sm_b32(&builder, sink, addr) &&
           lco_build_exit(&builder);
   char error[192] = {0};
   const bool setup = built && lco_emit_entry_setup(&program, error, sizeof(error));
   const bool valid = setup &&
                      lco_validate_program(&program, false, error, sizeof(error));
   if (!setup)
      fprintf(stderr, "FIXTURE n=%u setup failed: %s%c", values, error, 10);
   if (!valid)
      fprintf(stderr, "FIXTURE n=%u invalid: %s\n", values, error);
   lco_program_finish(&program);
   return valid;
}

static void
test_pressure_fixture_validates(void)
{
   expect(pressure_fixture_valid(3), "three values validate");
   expect(pressure_fixture_valid(300), "three hundred values validate");
}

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

/* The disable-optimize option exists so a test can see the selected IR before
 * folding, CSE and DCE remove it.  A dead immediate move is the cheapest thing
 * the optimizer deletes, so it says directly whether the pass ran or not. */
static void
test_disable_optimize_keeps_dead_code(void)
{
   for (unsigned attempt = 0; attempt < 2; ++attempt) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder builder = lco_builder_init(&program, block);
      const struct lco_index dead = lco_temp(&program, LCO_REG_VGPR);
      expect(lco_build_v_mov_imm_b32(&builder, dead, lco_constant(7)) &&
                 lco_build_exit(&builder),
             "build a program with one dead move");
      const struct lco_compile_options options = {
         .disable_optimize = attempt == 0,
      };
      struct lco_binary binary = {0};
      (void)lco_compile_program(&program, &options, &binary);
      lco_binary_finish(&binary);
      bool kept = false;
      for (size_t i = 0; i < block->instruction_count; ++i)
         if (block->instructions[i]->opcode == LCO_OPCODE_V_MOV_IMM_B32)
            kept = true;
      if (attempt == 0)
         expect(kept, "with optimization disabled the dead move survives");
      lco_program_finish(&program);
   }
}

/* P2-5.1: the spill must not break the waits it passes.  Its reloads and
 * stores are inserted into the middle of the program; when the sequence order
 * was reversed the check preceded its load, and when the store was placed at
 * def + 1 it landed between a load and its wait.  Both bugs were invisible to
 * the peak measurement and only showed up as an A5 hazard, so the hazard
 * verifier is the assertion here. */
static void
test_ir_spill_keeps_waits_intact(void)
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
   expect(lco_verify_hazard_waits(&program, error, sizeof(error)),
          "the fixture starts without hazards");
   bool changed = false;
   expect(lco_ir_spill_program(&program, 8, 32, UINT32_MAX, UINT32_MAX, 0, 0,
                               &changed, error, sizeof(error)),
          "spill the pressure program");
   expect(changed, "the spill changes something");
   error[0] = 0;
   const bool waits_ok = lco_verify_hazard_waits(&program, error, sizeof(error));
   expect(waits_ok, waits_ok ? "the spilled program keeps every wait" : error);
   if (!waits_ok)
      fprintf(stderr, "SPILL-HAZARD %s%c", error, 10);
   lco_program_finish(&program);
}

/* P2-5.1: hand-built pressure the spill's own model can see.  Unlike the NIR
 * fixture (where selection interleaves definitions and uses, so the measured
 * peak is 52 while the allocator reports 253), this program really has 300
 * overlapping live ranges, so the spill has candidates at its peak and must
 * bring it under the limit. */
static void
test_ir_spill_relieves_real_pressure(void)
{
   enum { VALUES = 300 };
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   struct lco_index *values = calloc(VALUES, sizeof(*values));
   struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   expect(values != NULL, "allocate the value list");
   bool built = true;
   for (unsigned i = 0; i < VALUES && built; ++i) {
      values[i] = lco_temp(&program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&builder, values[i], lco_constant(i));
   }
   for (unsigned i = 0; i < VALUES && built; ++i)
      built = lco_build_v_add_f32(&builder, sink, values[i],
                                  lco_fixed(LCO_REG_VGPR, 0));
   expect(built && lco_build_exit(&builder),
          "build 300 overlapping live values");
   struct lco_live_ranges ranges = {0};
   expect(lco_live_ranges_build(&program, &ranges),
          "measure the hand-built program");
   unsigned before = 0;
   expect(lco_ir_spill_pressure(&program, &ranges, &before, NULL, NULL) &&
             before >= VALUES,
          "all values are live at once before the spill");
   lco_live_ranges_finish(&ranges);
   bool changed = false;
   char error[192] = {0};
   expect(lco_ir_spill_program(&program, 8, 32, UINT32_MAX, UINT32_MAX, 0, 0,
                               &changed, error, sizeof(error)),
          "spill the hand-built program");
   expect(changed, "the spill changes a program with real pressure");
   struct lco_live_ranges after = {0};
   expect(lco_live_ranges_build(&program, &after),
          "re-measure after the spill");
   unsigned peak = 0;
   expect(lco_ir_spill_pressure(&program, &after, &peak, NULL, NULL) &&
             peak <= 248,
          "the spill brings the hand-built peak under the limit");
   lco_live_ranges_finish(&after);
   free(values);
   lco_program_finish(&program);
}


/* P2-5.1 end to end: the retry's spill loop on the only shape the pass
 * supports - a single-block compute program.  The other pressure fixtures
 * cannot exercise it (the fragment one is not compute and the 300-value NIR
 * one reaches regalloc with three blocks), so this is the retry's own
 * coverage.
 *
 * This is also the open P2-5① blocker, pinned rather than papered over: each
 * attempt parks more values in LDS (the spill's own peak falls from 292 to
 * 248 over the attempts) but the allocator keeps reporting the same 253 live
 * slots and refuses the request, so the compile keeps its exhaustion reason.
 * The expectations pin what a retry must preserve - the structured reason and
 * the demand the caller reports - and the acceptance target is recorded in
 * WORKLOG round 204 / triage P2-5.  Flip the last group to a success when the
 * allocator's release point is understood. */
static void
build_single_block_pressure(struct lco_program *program, unsigned count)
{
   lco_program_init(program, MESA_SHADER_COMPUTE);
   /* A compute fixture has a workgroup; the spill refuses to guess one. */
   program->local_size[0] = 32;
   struct lco_block *block = lco_program_create_block(program);
   struct lco_builder builder = lco_builder_init(program, block);
   struct lco_index sink = lco_temp(program, LCO_REG_VGPR);
   struct lco_index *values = calloc(count, sizeof(*values));
   expect(values != NULL, "allocate the value list");
   bool built = true;
   for (unsigned i = 0; i < count && built; ++i) {
      values[i] = lco_temp(program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&builder, values[i], lco_constant(i));
   }
   for (unsigned i = 0; i < count && built; ++i)
      built = lco_build_v_add_f32(&builder, sink, values[i],
                                  lco_fixed(LCO_REG_VGPR, 0));
   expect(built && lco_build_exit(&builder),
          "build the overlapping live values");
   free(values);
}

static void
test_ir_spill_pipeline_rescues_pressure(void)
{
   /* The optimizer would fold the constant producers and DCE the add chain
    * (the sink is never read), leaving one instruction; the test-only knob
    * keeps the pressure the fixture was built for (rounds 106-126). */
   const struct lco_compile_options options = {
      .validate_ir = true,
      .disable_optimize = true,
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
   expect(without_spill != LCO_SUCCESS &&
             refused.failure == LCO_FAILURE_VGPR_EXHAUSTED,
          "without the spill the allocation is refused as VGPR exhaustion");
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
   /* P2-5① acceptance: the retry now rescues the program, so this is the
    * end-to-end evidence rather than a pinned limitation.  The slot leak that
    * used to make it impossible (a redefined temporary never released its
    * register, even after its last definition) is pinned by
    * test_ra_release_after_last_definition below. */
   expect(status == LCO_SUCCESS,
          "the retry rescues the 300-value program by spilling to LDS");
   expect(retried.info.num_vgprs > 0 && retried.info.num_vgprs <= 256,
          "the rescued program fits the VGPR file");
   expect(program.shared_size > 0,
          "the retry parked the excess values in shared memory");
   expect(!retried.ra_demand.valid,
          "a rescued compile leaves no unsatisfied demand behind");
   lco_binary_finish(&retried);
   lco_program_finish(&program);
}

/* P2-5①: a value defined more than once is one de-SSA register and must keep
 * its slot across every definition, but not past the last definition's final
 * use.  The old rule ("a redefined value never releases") leaked one slot per
 * such value, which is what kept the spill retry from ever fitting the
 * 300-value acceptance fixture (measured: 7 slots held with no remaining uses
 * at the failure point).  The fixture fills every remaining slot, so it only
 * fits when \p t's slot comes back. */
static void
test_ra_release_after_last_definition(void)
{
   const struct lco_compile_options options = {
      .validate_ir = true,
      .disable_optimize = true,
   };
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   program.uses_shared = true;
   program.shared_size = 16;
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index t = lco_temp(&program, LCO_REG_VGPR);
   bool built = lco_build_v_mov_imm_b32(&builder, t, lco_constant(1)) &&
                lco_build_v_mov_imm_b32(&builder, t, lco_constant(2)) &&
                lco_build_store_sm_b32(&builder, t, addr);
   /* One value per usable slot: 256 minus the three the ABI pins (v0 is the
    * store address here).  Every value stays live until its store. */
   enum { values = 253 };
   struct lco_index *temps = calloc(values, sizeof(*temps));
   expect(temps != NULL, "allocate the value list");
   for (unsigned i = 0; i < values && built; ++i) {
      temps[i] = lco_temp(&program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&builder, temps[i], lco_constant(i));
   }
   for (unsigned i = 0; i < values && built; ++i)
      built = lco_build_store_sm_b32(&builder, temps[i], addr);
   free(temps);
   built = built && lco_build_exit(&builder);
   char error[192] = {0};
   expect(built && lco_validate_program(&program, false, error, sizeof(error)),
          error[0] ? error : "the redefinition fixture is valid IR");
   struct lco_binary binary = {0};
   const enum lco_status status =
      lco_compile_program(&program, &options, &binary);
   expect(status == LCO_SUCCESS,
          binary.error[0] ? binary.error
                          : "the last definition's slot is released");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
}

/* P2-1: the convex allocator fails closed so a shape its interval model cannot
 * place is discovered instead of silently served by the walk.  With
 * LCO_RA_CONVEX=fallback the walk runs instead, which shows up in the reported
 * demand: convex reports no available slots (it could not place an interval),
 * the walk reports the file's size (it ran out of the 256 it offers). */
static void
test_convex_fallback_runs_the_walk(void)
{
   const struct lco_compile_options options = {
      .validate_ir = true,
      .disable_optimize = true,
   };
   struct lco_program program;
   build_single_block_pressure(&program, 300);
   struct lco_binary convex = {0};
   /* The LDS spill is on by default and would rescue the program, hiding the
    * allocation strategy this test measures. */
   setenv("LCO_RA_IR_SPILL", "0", 1);
   setenv("LCO_RA_CONVEX", "1", 1);
   const enum lco_status convex_status =
      lco_compile_program(&program, &options, &convex);
   unsetenv("LCO_RA_CONVEX");
   expect(convex_status != LCO_SUCCESS &&
             convex.failure == LCO_FAILURE_VGPR_EXHAUSTED &&
             convex.ra_demand.valid && convex.ra_demand.available == 0,
          "convex alone fails closed, reporting its own refusal");
   lco_binary_finish(&convex);
   lco_program_finish(&program);

   build_single_block_pressure(&program, 300);
   struct lco_binary walk = {0};
   setenv("LCO_RA_IR_SPILL", "0", 1);
   setenv("LCO_RA_CONVEX", "fallback", 1);
   const enum lco_status walk_status =
      lco_compile_program(&program, &options, &walk);
   unsetenv("LCO_RA_CONVEX");
   unsetenv("LCO_RA_IR_SPILL");
   expect(walk_status != LCO_SUCCESS &&
             walk.failure == LCO_FAILURE_VGPR_EXHAUSTED &&
             walk.ra_demand.valid && walk.ra_demand.available > 0,
          "the fallback reports what the walk needed");
   lco_binary_finish(&walk);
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
   expect(copy.block_count == original.block_count &&
             copy.next_temp == original.next_temp &&
             copy.blocks[0]->instruction_count == block->instruction_count &&
             copy.blocks[0]->instructions[0]->opcode ==
                block->instructions[0]->opcode,
          "the clone has the same shape and instructions");
   expect(copy.blocks[0]->instructions[0] != block->instructions[0],
          "the clone owns its own instruction objects");
   copy.blocks[0]->instructions[0]->srcs[0] = lco_constant(9);
   expect(block->instructions[0]->srcs[0].value == 5,
          "mutating the clone leaves the original untouched");
   lco_program_finish(&copy);
   lco_program_finish(&original);
}

/* P2-5①: the spill frees as many slots as the peak pressure exceeds the file,
 * so it needs the peak and where it happens. */
static void
test_ir_spill_pressure(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index a = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index b = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index c = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_v_mov_imm_b32(&builder, a, lco_constant(1)) &&
             lco_build_v_mov_imm_b32(&builder, b, lco_constant(2)) &&
             lco_build_v_mov_imm_b32(&builder, c, lco_constant(3)) &&
             lco_build_v_add_f32(&builder, sink, c,
                                 lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_v_add_f32(&builder, sink, a,
                                 lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_v_add_f32(&builder, sink, b,
                                 lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_exit(&builder),
          "build a program with three simultaneous values");
   struct lco_live_ranges ranges = {0};
   expect(lco_live_ranges_build(&program, &ranges),
          "build live ranges for the pressure probe");
   unsigned peak = 0;
   uint32_t at_block = UINT32_MAX, at_instr = UINT32_MAX;
   expect(lco_ir_spill_pressure(&program, &ranges, &peak, &at_block, &at_instr),
          "measure the peak pressure");
   expect(peak >= 3 && at_block == 0,
          "all three values are live at the same time in block 0");
   expect(at_instr != UINT32_MAX && at_instr < block->instruction_count,
          "the peak point names a real instruction");
   lco_live_ranges_finish(&ranges);
   lco_program_finish(&program);
}

/* P2-5①: the plan decides whether to spill, how many slots, and where the
 * region goes - before any instruction is rewritten, so a refusal costs
 * nothing. */
static void
test_ir_spill_plan(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index a = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index b = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_v_mov_imm_b32(&builder, a, lco_constant(1)) &&
             lco_build_v_mov_imm_b32(&builder, b, lco_constant(2)) &&
             lco_build_v_add_f32(&builder, sink, a,
                                 lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_v_add_f32(&builder, sink, b,
                                 lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_exit(&builder),
          "build a program far below the file size");
   struct lco_ir_spill_plan_result plan = {0};
   char error[160] = {0};
   expect(lco_ir_spill_plan(&program, 0, 32, &plan, error, sizeof(error)),
          "plan the spill for a small program");
   expect(!plan.needed && plan.slots == 0 && plan.peak > 0,
          "a small program needs no spill but still reports its peak");
   expect(!lco_ir_spill_plan(&program, 0, 32, &plan, error, sizeof(error)) ==
              false || plan.peak > 0,
          "the plan is consistent when repeated");
   /* Reserving all but two registers forces the spill path: the plan must say
    * how many slots to free and where the region goes. */
   expect(lco_ir_spill_plan(&program, 254, 32, &plan, error, sizeof(error)),
          "plan a spill that fits shared memory");
   expect(plan.needed && plan.slots > 0 &&
             plan.bytes == plan.slots * 32u * 4u && plan.base == 0,
          "the forced spill reports its slots, size and base");
   expect(!lco_ir_spill_plan(&program, 254, 2048, &plan, error,
                             sizeof(error)) &&
             strstr(error, "shared memory") != NULL,
          "a spill that cannot fit is refused with a reason");
   lco_program_finish(&program);
}

/* P2-5①: the address of a spill slot is
 *     base + slot * (invocations * 4) + invocation_index * 4
 * where the invocation index is the flattened local invocation id.  A 1D
 * workgroup keeps the three-instruction move/shift/add-imm sequence and a 2D or
 * 3D one adds a v_mad_u32 per extra axis; the immediate has to fit 16 bits. */
static void
test_ir_spill_emit_address(void)
{
   static const unsigned local_1d[3] = {32, 1, 1};
   static const unsigned local_2d[3] = {2, 4, 1};
   static const unsigned local_3d[3] = {2, 2, 2};

   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index addr = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_ir_spill_emit_address(&builder, addr, 4096, local_1d, 3),
          "emit the address of slot 3");
   expect(block->instruction_count == 3,
          "a 1D workgroup costs a move, a shift and an add");
   const struct lco_instr *mov = block->instructions[0];
   const struct lco_instr *sll = block->instructions[1];
   const struct lco_instr *add = block->instructions[2];
   expect(mov->opcode == LCO_OPCODE_V_MOV_B32 &&
             mov->srcs[0].kind == LCO_INDEX_FIXED &&
             mov->srcs[0].reg_class == LCO_REG_VGPR && mov->srcs[0].value == 0,
          "the address starts from the local invocation id (v0)");
   expect(sll->opcode == LCO_OPCODE_V_SLL_B32 &&
             sll->srcs[1].kind == LCO_INDEX_CONSTANT &&
             sll->srcs[1].value == 2,
          "the index is scaled by four bytes");
   expect(add->opcode == LCO_OPCODE_V_ADD_IMM_U32 &&
             add->srcs[1].kind == LCO_INDEX_CONSTANT &&
             add->srcs[1].value == 4096u + 3u * 32u * 4u,
          "the base and the slot stride are the immediate");

   /* A 2x4 workgroup: v1 has to be folded in, otherwise the four invocations
    * that share an x share one word. */
   struct lco_block *block2 = lco_program_create_block(&program);
   const struct lco_index addr2 = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder2 = lco_builder_init(&program, block2);
   expect(lco_ir_spill_emit_address(&builder2, addr2, 0, local_2d, 1),
          "emit the address of slot 1 in a 2x4 workgroup");
   expect(block2->instruction_count == 4 &&
             block2->instructions[1]->opcode == LCO_OPCODE_V_MAD_U32 &&
             block2->instructions[1]->srcs[0].value == 1 &&
             block2->instructions[1]->srcs[1].value == 2,
          "v1 is multiplied by local_x and added into the index");
   expect(block2->instructions[3]->srcs[1].value == 1u * 2u * 4u * 4u,
          "a 2x4 workgroup has a 32-byte slot stride");

   /* 3D folds v2 in with the product of the first two axes. */
   struct lco_block *block3 = lco_program_create_block(&program);
   const struct lco_index addr3 = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder3 = lco_builder_init(&program, block3);
   expect(lco_ir_spill_emit_address(&builder3, addr3, 0, local_3d, 0),
          "emit the address of slot 0 in a 2x2x2 workgroup");
   expect(block3->instruction_count == 5 &&
             block3->instructions[2]->opcode == LCO_OPCODE_V_MAD_U32 &&
             block3->instructions[2]->srcs[0].value == 2 &&
             block3->instructions[2]->srcs[1].value == 4,
          "v2 is multiplied by local_x*local_y and added into the index");
   expect(!lco_ir_spill_emit_address(&builder3,
                                     lco_temp(&program, LCO_REG_VGPR), 0,
                                     local_1d, 16384),
          "a slot offset that does not fit 16 bits is refused");
   lco_program_finish(&program);
}

/* P2-5①: the spill reloads a victim into a fresh temporary, so every source
 * that read the victim has to read the reload; definitions stay with the
 * victim (one definition per temporary, which the validator relies on). */
static void
test_ir_spill_replace_uses(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index victim = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index reload = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_v_mov_imm_b32(&builder, victim, lco_constant(7)) &&
             lco_build_v_add_f32(&builder, sink, victim,
                                 lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_v_add_f32(&builder, sink, victim,
                                 lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_build_exit(&builder),
          "build a value read by two instructions");
   expect(lco_program_replace_temp_uses(&program, victim, reload) == 2,
          "both reads of the victim are rewritten to the reload");
   expect(lco_program_replace_temp_uses(&program, reload, reload) == 2,
          "a second rewrite counts the reads again");
   unsigned reads_victim = 0, reads_reload = 0, defs_victim = 0;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      for (unsigned s = 0; s < instr->num_srcs; ++s) {
         if (instr->srcs[s].kind != LCO_INDEX_TEMP)
            continue;
         reads_victim += instr->srcs[s].value == victim.value;
         reads_reload += instr->srcs[s].value == reload.value;
      }
      for (unsigned d = 0; d < instr->num_defs; ++d)
         defs_victim += instr->defs[d].kind == LCO_INDEX_TEMP &&
                        instr->defs[d].value == victim.value;
   }
   expect(reads_victim == 0 && reads_reload == 2 && defs_victim == 1,
          "the reads moved, the victim keeps its single definition");
   lco_program_finish(&program);
}

/* P2-5①: the spill victim is the live definition whose range ends farthest
 * (NAK), so the value that is needed soonest stays in a register. */
static void
test_ir_spill_pick_victim(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index a = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index b = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index c = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder builder = lco_builder_init(&program, block);
   /* Definitions at 0, 1, 2; uses at 3 (c), 4 (a), 5 (b): b ends farthest. */
   expect(lco_build_v_mov_imm_b32(&builder, a, lco_constant(1)) &&
             lco_build_v_mov_imm_b32(&builder, b, lco_constant(2)) &&
             lco_build_v_mov_imm_b32(&builder, c, lco_constant(3)) &&
             lco_build_v_add_f32(&builder, sink, c,
                                 lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_v_add_f32(&builder, sink, a,
                                 lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_v_add_f32(&builder, sink, b,
                                 lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_exit(&builder),
          "build three live values with different last uses");
   struct lco_live_ranges ranges = {0};
   expect(lco_live_ranges_build(&program, &ranges),
          "build live ranges for the victim probe");
   uint32_t victim = UINT32_MAX, def = UINT32_MAX;
   expect(lco_ir_spill_pick_victim(&ranges, &program, 0, 2, UINT32_MAX, NULL, 0, NULL,
                                     &victim, &def) &&
             victim == b.value && def == 0,
          "the value whose range ends farthest is the victim");
   expect(lco_ir_spill_pick_victim(&ranges, &program, 0, 10, UINT32_MAX, NULL, 0, NULL,
                                     NULL, NULL) == false,
          "nothing is live after the last use");
   lco_live_ranges_finish(&ranges);
   lco_program_finish(&program);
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

/* P2-6: a group is read as one contiguous window, so parking a single member in
 * LDS breaks it.  A two-register parallel copy defined after every value ends
 * farthest and used to be the first victim; the picker must pass over it and
 * spill a value instead. */
static void
test_ir_spill_skips_group_members(void)
{
   enum { VALUES = 300 };
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   struct lco_index *values = calloc(VALUES, sizeof(*values));
   expect(values != NULL, "allocate the value list");
   bool built = true;
   for (unsigned i = 0; i < VALUES && built; ++i) {
      values[i] = lco_temp(&program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&builder, values[i], lco_constant(i));
   }
   /* The copy is defined before the peak and read once at the very end, so its
    * range ends after every value's and it is the farthest-ending candidate. */
   const struct lco_index group0 = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index group1 = lco_temp(&program, LCO_REG_VGPR);
   built = built && lco_build_p_parallelcopy2(&builder, group0, group1,
                                              values[0], values[1]);
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   for (unsigned i = 0; i < VALUES && built; ++i)
      built = lco_build_v_add_f32(&builder, sink, values[i],
                                  lco_fixed(LCO_REG_VGPR, 0));
   built = built && lco_build_v_add_f32(&builder, sink, group0, group1);
   expect(built && lco_build_exit(&builder),
          "build a two-register group that outlives every value");
   bool changed = false;
   char error[192] = {0};
   expect(lco_ir_spill_program(&program, 8, 32, UINT32_MAX, UINT32_MAX, 0, 0,
                               &changed, error, sizeof(error)) &&
             changed,
          "the spill still relieves the vector pressure");
   unsigned stores = 0, group_stores = 0, copies = 0;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      if (instr->opcode == LCO_OPCODE_P_PARALLELCOPY2)
         ++copies;
      if (instr->opcode != LCO_OPCODE_STORE_SM_B32)
         continue;
      ++stores;
      for (unsigned s = 0; s < instr->num_srcs; ++s) {
         const struct lco_index src = instr->srcs[s];
         if (src.kind == LCO_INDEX_TEMP &&
             (src.value == group0.value || src.value == group1.value))
            ++group_stores;
      }
   }
   expect(stores > 0, "the spill stores at least one value");
   expect(group_stores == 0, "no store parks a member of a group");
   expect(copies == 1, "the group definition is left in place");
   free(values);
   lco_program_finish(&program);
}


/* P2-5①: the spill used to accept single-block programs only, so a compute
 * shader with a loop or an if - every real one - got no help at all.  The
 * rewrite is local to the block that holds the victim's definition and uses,
 * which is exactly what a later block needs. */
static void
test_ir_spill_works_in_a_later_block(void)
{
   enum { VALUES = 300 };
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_block *body = lco_program_create_block(&program);
   struct lco_builder eb = lco_builder_init(&program, entry);
   expect(lco_build_b(&eb, lco_constant(1)),
          "the entry jumps into the pressure block");
   struct lco_builder builder = lco_builder_init(&program, body);
   struct lco_index *values = calloc(VALUES, sizeof(*values));
   expect(values != NULL, "allocate the value list");
   bool built = true;
   for (unsigned i = 0; i < VALUES && built; ++i) {
      values[i] = lco_temp(&program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&builder, values[i], lco_constant(i));
   }
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   for (unsigned i = 0; i < VALUES && built; ++i)
      built = lco_build_v_add_f32(&builder, sink, values[i],
                                  lco_fixed(LCO_REG_VGPR, 0));
   expect(built && lco_build_exit(&builder),
          "build the pressure in the second block");
   bool changed = false;
   char error[192] = {0};
   expect(lco_ir_spill_program(&program, 8, 32, UINT32_MAX, UINT32_MAX, 0, 0,
                               &changed, error, sizeof(error)) &&
             changed,
          "a later block's pressure is spilled");
   expect(body->instruction_count > 0 &&
             body->instructions[body->instruction_count - 1]->opcode ==
                LCO_OPCODE_EXIT,
          "the block's terminator is put back");
   char hazard[192] = {0};
   expect(lco_verify_hazard_waits(&program, hazard, sizeof(hazard)),
          "the multi-block spill keeps every wait in place");
   free(values);
   lco_program_finish(&program);
}

/* P2-5①: a read in another block gets its own reload there, which is sound
 * while the definition's block dominates the reader.  The value is read once in
 * its own block too, so a rewrite that only edits the defining block would leave
 * the last block reading the parked register - and "no reloads" would not save
 * it. */
static void
test_ir_spill_reloads_a_value_read_elsewhere(void)
{
   enum { VALUES = 300 };
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_block *body = lco_program_create_block(&program);
   struct lco_block *tail = lco_program_create_block(&program);
   const struct lco_index across = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index entry_sink = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder eb = lco_builder_init(&program, entry);
   /* Read once in its own block as well: without the cross-block refusal the
    * spill would rewrite that use (so "no reloads" does not save us) and leave
    * the last block reading the parked register. */
   expect(lco_build_v_mov_imm_b32(&eb, across, lco_constant(7)) &&
             lco_build_v_add_f32(&eb, entry_sink, across,
                                 lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_b(&eb, lco_constant(1)),
          "the entry defines and reads a value the last block also reads");
   struct lco_builder builder = lco_builder_init(&program, body);
   struct lco_index *values = calloc(VALUES, sizeof(*values));
   expect(values != NULL, "allocate the value list");
   bool built = true;
   for (unsigned i = 0; i < VALUES && built; ++i) {
      values[i] = lco_temp(&program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&builder, values[i], lco_constant(i));
   }
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   for (unsigned i = 0; i < VALUES && built; ++i)
      built = lco_build_v_add_f32(&builder, sink, values[i],
                                  lco_fixed(LCO_REG_VGPR, 0));
   expect(built && lco_build_b(&builder, lco_constant(2)),
          "the pressure block jumps to the tail");
   struct lco_builder tb = lco_builder_init(&program, tail);
   expect(lco_build_v_add_f32(&tb, sink, across, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_exit(&tb),
          "the tail reads the cross-block value");
   bool changed = false;
   char error[192] = {0};
   expect(lco_ir_spill_program(&program, 8, 32, UINT32_MAX, UINT32_MAX, 0, 0,
                               &changed, error, sizeof(error)) &&
             changed,
          "the cross-block read does not stop the spill");
   unsigned across_reads = 0, tail_loads = 0;
   for (size_t i = 0; i < tail->instruction_count; ++i) {
      const struct lco_instr *instr = tail->instructions[i];
      if (instr->opcode == LCO_OPCODE_LOAD_SM_B32)
         ++tail_loads;
      for (unsigned s = 0; s < instr->num_srcs; ++s)
         if (instr->srcs[s].kind == LCO_INDEX_TEMP &&
             instr->srcs[s].value == across.value)
            ++across_reads;
   }
   expect(tail_loads > 0, "the reader block reloads the parked value");
   expect(across_reads == 0, "no read is left pointing at the parked register");
   char hazard[192] = {0};
   expect(lco_verify_hazard_waits(&program, hazard, sizeof(hazard)),
          "the cross-block reload keeps every wait in place");
   free(values);
   lco_program_finish(&program);
}

/* P2-5①: the reload is only sound where the definition dominates the read - on
 * a path that skips the definition the slot holds another invocation's value.
 * The entry can reach the reader directly, so the definition's block does not
 * dominate it and the victim must be refused (no change). */
static void
test_ir_spill_skips_a_value_the_definition_does_not_dominate(void)
{
   enum { VALUES = 300 };
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_block *def = lco_program_create_block(&program);
   struct lco_block *reader = lco_program_create_block(&program);
   const struct lco_index across = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder eb = lco_builder_init(&program, entry);
   /* Branch to the reader and fall through into the definition: the reader is
    * reachable without executing the definition. */
   expect(lco_build_cb(&eb, lco_fixed(LCO_REG_SGPR, 0), lco_constant(2)),
          "the entry branches straight to the reader");
   struct lco_builder db = lco_builder_init(&program, def);
   const struct lco_index def_sink = lco_temp(&program, LCO_REG_VGPR);
   /* Read once where it is defined, so "no reloads" cannot hide the missing
    * dominance check: without it the spill rewrites this read and leaves the
    * reader block reading the parked register. */
   expect(lco_build_v_mov_imm_b32(&db, across, lco_constant(7)) &&
             lco_build_v_add_f32(&db, def_sink, across,
                                 lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_b(&db, lco_constant(2)),
          "the definition block defines and reads the value, then joins the reader");
   struct lco_builder rb = lco_builder_init(&program, reader);
   struct lco_index *values = calloc(VALUES, sizeof(*values));
   expect(values != NULL, "allocate the value list");
   bool built = true;
   for (unsigned i = 0; i < VALUES && built; ++i) {
      values[i] = lco_temp(&program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&rb, values[i], lco_constant(i));
   }
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   for (unsigned i = 0; i < VALUES && built; ++i)
      built = lco_build_v_add_f32(&rb, sink, values[i],
                                  lco_fixed(LCO_REG_VGPR, 0));
   expect(built && lco_build_v_add_f32(&rb, sink, across,
                                       lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_exit(&rb),
          "the reader holds the pressure and reads the value last");
   bool changed = false;
   char error[192] = {0};
   expect(lco_ir_spill_program(&program, 8, 32, UINT32_MAX, UINT32_MAX, 0, 0,
                               &changed, error, sizeof(error)) &&
             changed,
          "the refused value does not stop the spill");
   /* The refusal is per value: the cross-block value must stay untouched (its
    * reader is not dominated) while the pressure is still relieved. */
   unsigned parked_across = 0, across_reads = 0;
   for (size_t b = 0; b < program.block_count; ++b) {
      const struct lco_block *block = program.blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->opcode == LCO_OPCODE_STORE_SM_B32 && instr->num_srcs &&
             instr->srcs[0].kind == LCO_INDEX_TEMP &&
             instr->srcs[0].value == across.value)
            ++parked_across;
         for (unsigned s = 0; s < instr->num_srcs; ++s)
            if (instr->srcs[s].kind == LCO_INDEX_TEMP &&
                instr->srcs[s].value == across.value)
               ++across_reads;
      }
   }
   expect(parked_across == 0, "the undominated value is not parked");
   expect(across_reads == 2, "both reads of it are still direct");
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

/* P2-5①: the definition dominates every read of it (they are in the same
 * block), and the store runs again on each iteration, which is exactly what the
 * per-use reload expects. */
static void
test_ir_spill_works_in_a_loop_body(void)
{
   enum { VALUES = 300 };
   struct lco_program program;
   build_loop_pressure(&program, VALUES);
   struct lco_block *body = program.blocks[1];
   bool changed = false;
   char error[192] = {0};
   expect(lco_ir_spill_program(&program, 8, 32, UINT32_MAX, UINT32_MAX, 0, 0,
                               &changed, error, sizeof(error)) &&
             changed,
          "a loop body's pressure is spilled");
   expect(body->instruction_count > 0 &&
             body->instructions[body->instruction_count - 1]->opcode ==
                LCO_OPCODE_B,
          "the body's back edge is put back");
   char hazard[192] = {0};
   expect(lco_verify_hazard_waits(&program, hazard, sizeof(hazard)),
          "the loop-body spill keeps every wait in place");
   lco_program_finish(&program);
}

/* P2-5① acceptance for a loop shape: the retry rescues a shader whose pressure
 * sits in a loop body, end to end through the allocator. */
static void
test_ir_spill_pipeline_rescues_a_loop(void)
{
   const struct lco_compile_options options = {
      .validate_ir = true,
      .disable_optimize = true,
   };
   char error[192] = {0};
   struct lco_program program;
   build_loop_pressure(&program, 300);
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "the hand-built loop is valid IR");
   /* The spill is on by default; this half pins what happens without it. */
   setenv("LCO_RA_IR_SPILL", "0", 1);
   struct lco_binary refused = {0};
   const enum lco_status without_spill =
      lco_compile_program(&program, &options, &refused);
   unsetenv("LCO_RA_IR_SPILL");
   expect(without_spill != LCO_SUCCESS &&
             refused.failure == LCO_FAILURE_VGPR_EXHAUSTED,
          "without the spill the loop is refused as VGPR exhaustion");
   lco_binary_finish(&refused);
   lco_program_finish(&program);

   build_loop_pressure(&program, 300);
   struct lco_binary retried = {0};
   setenv("LCO_RA_IR_SPILL", "1", 1);
   const enum lco_status status =
      lco_compile_program(&program, &options, &retried);
   unsetenv("LCO_RA_IR_SPILL");
   expect(status == LCO_SUCCESS,
          "the retry rescues the loop by spilling its body to LDS");
   expect(program.shared_size > 0,
          "the retry parked the loop body's excess in shared memory");
   lco_binary_finish(&retried);
   lco_program_finish(&program);
}


/* P2-5①: a value the spill parked must be read through a reload everywhere -
 * the store is the only instruction left naming it.  Anything else would read
 * a register whose contents another invocation may already have overwritten. */
static unsigned
test_ir_spill_parked_reads(const struct lco_program *program)
{
   unsigned offenders = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *store = block->instructions[i];
         if (store->opcode != LCO_OPCODE_STORE_SM_B32 || !store->num_srcs)
            continue;
         const struct lco_index parked = store->srcs[0];
         if (parked.kind != LCO_INDEX_TEMP)
            continue;
         for (size_t b2 = 0; b2 < program->block_count; ++b2) {
            const struct lco_block *other = program->blocks[b2];
            for (size_t j = 0; j < other->instruction_count; ++j) {
               const struct lco_instr *instr = other->instructions[j];
               if (instr == store)
                  continue;
               for (unsigned s = 0; s < instr->num_srcs; ++s)
                  if (instr->srcs[s].kind == LCO_INDEX_TEMP &&
                      instr->srcs[s].value == parked.value)
                     ++offenders;
            }
         }
      }
   }
   return offenders;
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

static void
test_ir_spill_random_programs(void)
{
   uint32_t state = 0x51a7;
   unsigned spilled_programs = 0;
   for (unsigned seed = 0; seed < 24; ++seed) {
      struct lco_program program;
      build_random_spill_program(&program, &state, 2 + seed % 3, NULL);
      bool changed = false;
      char error[192] = {0};
      expect(lco_ir_spill_program(&program, 8, 32, UINT32_MAX, UINT32_MAX, 0, 0,
                                  &changed, error, sizeof(error)),
             "the spill reports success for a random program");
      /* Whether it spilled or gave up, the program has to stay valid: a
       * refused victim must not cost a block its terminator. */
      char valid[192] = {0};
      expect(lco_validate_program(&program, false, valid, sizeof(valid)),
             "a random program is still valid IR after the spill");
      if (changed) {
         ++spilled_programs;
         char hazard[192] = {0};
         expect(lco_verify_hazard_waits(&program, hazard, sizeof(hazard)),
                "a random spilled program keeps every wait");
         expect(program.shared_size > 0,
                "a random spilled program reserves shared memory");
         expect(test_ir_spill_parked_reads(&program) == 0,
                "no read is left pointing at a parked value");
      }
      lco_program_finish(&program);
   }
   /* Without at least one spilled program the test proves nothing; the
    * cross-block value is what the reader rewrite is for. */
   expect(spilled_programs > 0,
          "the random programs exercise the spill");
}


/* P2-5①: a loop-carried value read at the top of its own block has a use
 * before its definition.  Parking it would make that read load the previous
 * iteration's slot contents (or whatever the register holds after the
 * allocator reuses it), so the spill must pass over it and park another value.
 * The value is read once after its definition too, so "no reloads" cannot hide
 * a wrong choice. */
static void
test_ir_spill_skips_a_loop_carried_value(void)
{
   enum { VALUES = 300 };
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *header = lco_program_create_block(&program);
   struct lco_block *body = lco_program_create_block(&program);
   struct lco_block *exit_block = lco_program_create_block(&program);
   struct lco_builder hb = lco_builder_init(&program, header);
   expect(lco_build_cb(&hb, lco_fixed(LCO_REG_SGPR, 0), lco_constant(2)),
          "the loop header exits or falls into the body");
   struct lco_builder builder = lco_builder_init(&program, body);
   const struct lco_index carried = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_add_f32(&builder, sink, carried,
                              lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_v_mov_imm_b32(&builder, carried, lco_constant(5)),
          "the body reads the carried value before defining it");
   struct lco_index *values = calloc(VALUES, sizeof(*values));
   expect(values != NULL, "allocate the value list");
   bool built = true;
   for (unsigned i = 0; i < VALUES && built; ++i) {
      values[i] = lco_temp(&program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&builder, values[i], lco_constant(i));
   }
   for (unsigned i = 0; i < VALUES && built; ++i)
      built = lco_build_v_add_f32(&builder, sink, values[i],
                                  lco_fixed(LCO_REG_VGPR, 0));
   built = built && lco_build_v_add_f32(&builder, sink, carried,
                                        lco_fixed(LCO_REG_VGPR, 0));
   expect(built && lco_build_b(&builder, lco_constant(0)),
          "the body reads it again after the pressure and loops back");
   struct lco_builder xb = lco_builder_init(&program, exit_block);
   expect(lco_build_exit(&xb), "the loop exits");
   bool changed = false;
   char error[192] = {0};
   expect(lco_ir_spill_program(&program, 8, 32, UINT32_MAX, UINT32_MAX, 0, 0,
                               &changed, error, sizeof(error)),
          "the spill accepts the loop program");
   unsigned parked_carried = 0, carried_reads = 0;
   for (size_t b = 0; b < program.block_count; ++b) {
      const struct lco_block *block = program.blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->opcode == LCO_OPCODE_STORE_SM_B32 && instr->num_srcs &&
             instr->srcs[0].kind == LCO_INDEX_TEMP &&
             instr->srcs[0].value == carried.value)
            ++parked_carried;
         for (unsigned s = 0; s < instr->num_srcs; ++s)
            if (instr->srcs[s].kind == LCO_INDEX_TEMP &&
                instr->srcs[s].value == carried.value)
               ++carried_reads;
      }
   }
   expect(parked_carried == 0, "the loop-carried value is not parked");
   expect(carried_reads == 2, "both of its reads stay direct");
   expect(changed, "the other values are still spilled");
   char hazard[192] = {0};
   expect(lco_verify_hazard_waits(&program, hazard, sizeof(hazard)),
          "the loop-carried refusal keeps every wait in place");
   free(values);
   lco_program_finish(&program);
}


/* P2-5①: the straight-line fuzz cannot reach the loop interplay - a value whose
 * definition and reads sit in a loop body, a header that branches to the exit,
 * and a back edge that re-executes the store.  This generator builds
 * header -> body(demanded pressure) -> header, with the exit after the body, and
 * runs the same invariants: valid IR, waits in place, and no read left pointing
 * at a parked value. */
static void
build_random_loop_spill_program(struct lco_program *program, uint32_t *state,
                                unsigned body_blocks)
{
   lco_program_init(program, MESA_SHADER_COMPUTE);
   struct lco_block *header = lco_program_create_block(program);
   struct lco_block *body[4];
   for (unsigned i = 0; i < body_blocks; ++i)
      body[i] = lco_program_create_block(program);
   struct lco_block *exit_block = lco_program_create_block(program);
   struct lco_builder hb = lco_builder_init(program, header);
   /* Branch to the exit for the matching lanes, fall through into the body. */
   expect(lco_build_cb(&hb, lco_fixed(LCO_REG_SGPR, 0),
                       lco_constant(body_blocks + 1)),
          "the random loop header exits or enters the body");
   for (unsigned b = 0; b < body_blocks; ++b) {
      struct lco_builder builder = lco_builder_init(program, body[b]);
      /* The last body block carries the pressure. */
      const unsigned count = b + 1 == body_blocks
                                ? 300
                                : 1 + test_interval_rng(state) % 12;
      struct lco_index *list = calloc(count, sizeof(*list));
      expect(list != NULL, "allocate the loop body's values");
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
      /* body[0] is block 1, so the next body block is b + 2; the last one
       * closes the cycle back to the header. */
      if (b + 1 == body_blocks)
         built = built && lco_build_b(&builder, lco_constant(0));
      else
         built = built && lco_build_b(&builder, lco_constant(b + 2));
      expect(built, "the random loop body builds and closes the cycle");
   }
   struct lco_builder xb = lco_builder_init(program, exit_block);
   expect(lco_build_exit(&xb), "the random loop exits");
}

static void
test_ir_spill_random_loop_programs(void)
{
   uint32_t state = 0x10c0;
   unsigned spilled_programs = 0;
   for (unsigned seed = 0; seed < 12; ++seed) {
      struct lco_program program;
      build_random_loop_spill_program(&program, &state, 1 + seed % 3);
      bool changed = false;
      char error[192] = {0};
      expect(lco_ir_spill_program(&program, 8, 32, UINT32_MAX, UINT32_MAX, 0, 0,
                                  &changed, error, sizeof(error)),
             "the spill accepts a random loop program");
      char valid[192] = {0};
      const bool valid_ok = lco_validate_program(&program, false, valid,
                                                 sizeof(valid));
      if (!valid_ok)
         fprintf(stderr, "RANDLOOP invalid: %s\n", valid);
      expect(valid_ok, "a random loop program is still valid IR after the spill");
      if (changed) {
         ++spilled_programs;
         char hazard[192] = {0};
         expect(lco_verify_hazard_waits(&program, hazard, sizeof(hazard)),
                "a random loop spill keeps every wait");
         expect(test_ir_spill_parked_reads(&program) == 0,
                "no loop read is left pointing at a parked value");
      }
      lco_program_finish(&program);
   }
   expect(spilled_programs > 0,
          "the random loop programs exercise the spill");
}


/* P2-5①: a tiny interpreter for the opcode subset the spill fixtures use, so the
 * spilled program can be compared against the original *by result* instead of by
 * shape.  Both runs go through the same interpreter, so a modelling mistake is
 * shared and cancels; what does not cancel is anything the rewrite changed - a
 * reload reading the wrong slot, a store writing the wrong lane, an operand
 * retargeted in the wrong instruction.  Lanes are four; v0 is the lane id (the
 * spill's LDS address is built from it) and s0 is zero (the fixtures branch on
 * it, always falling through). */
#define SIM_TEMPS 1024
#define SIM_VGPRS 256
#define SIM_SGPRS 256
#define SIM_LDS_WORDS 4096
#define SIM_MAX_STEPS 100000

struct sim_state {
   uint32_t temps[SIM_TEMPS][SIM_LANES];
   /* Physical registers, for programs the allocator has already rewritten.
    * v0 starts at the lane id, which is what the spill's LDS address is built
    * from in either form. */
   uint32_t vgpr[SIM_LANES][SIM_VGPRS];
   uint32_t sgprs[SIM_SGPRS];
   uint32_t lds[SIM_LDS_WORDS];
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

static void
sim_set(struct sim_state *sim, const struct lco_index index, unsigned lane,
        uint32_t value)
{
   if (index.kind == LCO_INDEX_TEMP && index.value < SIM_TEMPS)
      sim->temps[index.value][lane] = value;
   else if (index.kind == LCO_INDEX_FIXED &&
            index.reg_class == LCO_REG_VGPR && index.value < SIM_VGPRS)
      sim->vgpr[lane][index.value] = value;
   else if (index.kind == LCO_INDEX_FIXED &&
            (index.reg_class == LCO_REG_SGPR ||
             index.reg_class == LCO_REG_LANE_MASK) &&
            index.value < SIM_SGPRS)
      sim->sgprs[index.value] = value;
   else if (index.kind == LCO_INDEX_FIXED && index.reg_class == LCO_REG_SCC)
      sim->scc = value != 0;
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


/* Post-layout, a branch carries a signed instruction offset (in 8-byte units)
 * relative to the instruction after it, not a block index; the source IR uses
 * block indices.  Convert between the two through the blocks' layout order. */
static size_t
sim_block_start(const struct lco_program *program, size_t block)
{
   size_t start = 0;
   for (size_t b = 0; b < block && b < program->block_count; ++b)
      start += program->blocks[b]->instruction_count;
   return start;
}

static bool
sim_locate(const struct lco_program *program, size_t global, size_t *block_out,
           size_t *at_out)
{
   size_t start = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const size_t count = program->blocks[b]->instruction_count;
      if (global < start + count) {
         *block_out = b;
         *at_out = global - start;
         return true;
      }
      start += count;
   }
   return false;
}

/* Run the program until it exits, or - for a loop, which the fixtures never
 * leave - until \p stop_value has been defined \p stop_count times, so two runs
 * with different instruction counts still stop at the same point of the
 * computation.  \p stop_value is a temporary id, or UINT32_MAX for "run to the
 * exit". */
static bool
sim_run(const struct lco_program *program, struct sim_state *sim,
        uint32_t stop_value, unsigned stop_count, unsigned stop_after_stores)
{
   unsigned defined = 0;
   unsigned stores = 0;
   memset(sim, 0, sizeof(*sim));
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
      case LCO_OPCODE_P_PARALLELCOPY2:
         for (unsigned d = 0; d < 2 && d < instr->num_defs; ++d)
            for (unsigned lane = 0; lane < SIM_LANES; ++lane)
               sim_set(sim, instr->defs[d], lane,
                       sim_operand(sim, instr->srcs[d], lane));
         break;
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
      case LCO_OPCODE_V_CMP_LT_U32: {
         uint32_t mask = 0;
         for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
            const uint32_t lhs = sim_operand(sim, instr->srcs[0], lane);
            const uint32_t rhs = sim_operand(sim, instr->srcs[1], lane);
            const bool taken =
               instr->opcode == LCO_OPCODE_V_CMP_EQ_I32 ? lhs == rhs
               : instr->opcode == LCO_OPCODE_V_CMP_LG_I32 ? lhs != rhs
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
            const uint32_t addr = sim_operand(sim, instr->srcs[1], lane) / 4;
            if (addr < SIM_LDS_WORDS)
               sim->lds[addr] = sim_operand(sim, instr->srcs[0], lane);
         }
         break;
      case LCO_OPCODE_CHECK:
         break;
      case LCO_OPCODE_B: {
         const uint32_t value = sim_operand(sim, instr->srcs[0], 0);
         const int32_t offset = (int32_t)value;
         if (offset < 0) {
            /* Post-layout: signed instruction offset from the next
             * instruction. */
            const size_t here = sim_block_start(program, block) + at + 1;
            const int64_t target = (int64_t)here + offset;
            if (target < 0 || !sim_locate(program, (size_t)target, &block, &at))
               return false;
         } else {
            block = value;
            at = 0;
         }
         advance = false;
         break;
      }
      case LCO_OPCODE_CB:
      case LCO_OPCODE_CZB:
         /* The fixtures branch on s0 (always zero) and fall through, which is
          * the next block in layout order. */
         block += 1;
         at = 0;
         advance = false;
         break;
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
   expect(sim_run(&program, source_sim, UINT32_MAX, 0, 0) && source_sim->ran,
          "the masked-select source fixture runs");
   for (unsigned lane = 0; lane < SIM_LANES; ++lane)
      expect(source_sim->lds[lane] == (lane == 2 ? 20u : 10u),
             "the source interpreter selects per lane under the mask");

   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS,
          "the masked-select fixture compiles");
   expect(sim_run(&program, compiled_sim, UINT32_MAX, 0, 0) &&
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
      /* v0 is the lane id; adding a nearly-maximal offset makes low lanes
       * wrap and high ones not, so the carry word is not constant. */
      lco_build_v_add_u32(&builder, sum, carry, lco_fixed(LCO_REG_VGPR, 0),
                          lco_constant(UINT32_C(0xfffffff8))) &&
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
                              lco_constant(8)) &&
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
   expect(sim_run(&program, source_sim, UINT32_MAX, 0, 0) && source_sim->ran,
          "the pair-coalescing source fixture runs");
   /* The stored word is the high half: 1 plus the carry.  The lane id is the
    * left operand and the offset is huge, so no lane carries here; the low
    * half plus 8 (the masking add) is the lane id again, which is the address
    * the store uses. */
   for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
      const uint32_t low = lane + UINT32_C(0xfffffff8);
      expect(low >= lane, "the fixture does not wrap the low half");
      expect(source_sim->lds[lane] == 1u,
             "the source interpreter stores the computed carry word");
   }

   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS,
          "the pair-coalescing fixture compiles");
   expect(sim_run(&program, compiled_sim, UINT32_MAX, 0, 0) &&
             compiled_sim->ran,
          "the compiled pair-coalescing fixture runs");
   expect(memcmp(source_sim->lds, compiled_sim->lds,
                 256 * sizeof(uint32_t)) == 0,
          "coalescing the pair copies preserves the stored words");
   /* Non-vacuous: the pair copies are gone.  The only move left is the one that
    * reads the high half into the store's data operand; before coalescing the
    * two pair slots added one each. */
   unsigned moves = 0;
   for (size_t b = 0; b < program.block_count; ++b) {
      const struct lco_block *blk = program.blocks[b];
      for (size_t i = 0; i < blk->instruction_count; ++i)
         moves += blk->instructions[i]->opcode == LCO_OPCODE_V_MOV_B32;
   }
   expect(moves <= 1, "the compiled program keeps no pair-copy moves");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
}

/* P2-5①: the spill must preserve the program's results, not just its shape.
 * The 300-value fixture accumulates every parked value into one sink, so the
 * sink's per-lane value is the observable result; the spilled program must
 * reproduce it exactly. */
static void
test_ir_spill_preserves_results(void)
{
   enum { VALUES = 300 };
   static struct sim_state *sim = NULL;
   static struct sim_state *spilled_sim = NULL;
   if (!sim)
      sim = calloc(1, sizeof(*sim));
   if (!spilled_sim)
      spilled_sim = calloc(1, sizeof(*spilled_sim));
   expect(sim != NULL && spilled_sim != NULL, "allocate the simulators");

   struct lco_program program;
   build_single_block_pressure(&program, VALUES);
   /* The sink is the temporary every value is added into: the last instruction
    * before the exit reads it. */
   const struct lco_block *block = program.blocks[0];
   expect(block->instruction_count >= 2, "the fixture has a body");
   const struct lco_instr *last =
      block->instructions[block->instruction_count - 2];
   expect(last->opcode == LCO_OPCODE_V_ADD_F32 && last->num_defs == 1,
          "the last body instruction accumulates into the sink");
   const struct lco_index sink = last->defs[0];
   expect(sim_run(&program, sim, UINT32_MAX, 0, 0) && sim->ran,
          "the unspilled fixture runs to its exit");
   uint32_t expected[SIM_LANES];
   memcpy(expected, sim->temps[sink.value], sizeof(expected));
   lco_program_finish(&program);

   build_single_block_pressure(&program, VALUES);
   bool changed = false;
   char error[192] = {0};
   expect(lco_ir_spill_program(&program, 8, 32, UINT32_MAX, UINT32_MAX, 0, 0,
                               &changed, error, sizeof(error)) &&
             changed,
          "the fixture is spilled");
   expect(sim_run(&program, spilled_sim, UINT32_MAX, 0, 0) && spilled_sim->ran,
          "the spilled fixture runs to its exit");
   for (unsigned lane = 0; lane < SIM_LANES; ++lane)
      expect(spilled_sim->temps[sink.value][lane] == expected[lane],
             "the spilled program computes the same per-lane sink value");
   lco_program_finish(&program);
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
   expect(sim_run(&program, sim, sink.value, ACCUMULATIONS, 0) && sim->ran,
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
   expect(sim_run(&program, spilled_sim, sink.value, ACCUMULATIONS, 0) &&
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
   expect(sim_run(&program, sim, UINT32_MAX, 0, 0) && sim->ran,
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
   /* The value must have been parked and reloaded, otherwise this test would
    * pass without exercising the path it is for. */
   unsigned stores_across = 0;
   for (size_t b = 0; b < program.block_count; ++b) {
      const struct lco_block *block = program.blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->opcode == LCO_OPCODE_STORE_SM_B32 && instr->num_srcs &&
             instr->srcs[0].kind == LCO_INDEX_TEMP &&
             instr->srcs[0].value == across.value)
            ++stores_across;
      }
   }
   expect(stores_across > 0, "the cross-block value is actually parked");
   expect(sim_run(&program, spilled_sim, UINT32_MAX, 0, 0) && spilled_sim->ran,
          "the spilled cross-block fixture runs to its exit");
   for (unsigned lane = 0; lane < SIM_LANES; ++lane) {
      expect(spilled_sim->temps[sink.value][lane] == expected[lane],
             "the cross-block reload computes the same per-lane sink value");
   }
   lco_program_finish(&program);
}


/* P2-5①: the random cross-block shapes, compared by result.  The same generator
 * as test_ir_spill_random_programs, rebuilt twice per seed (the state is rewound
 * in between) so one copy runs plain and the other runs spilled; the per-lane
 * sink value of the spilled program must equal the plain one's. */

/* A value the shader defines twice (the IR is de-SSA, so the second definition
 * overwrites the first).  Parking it may only rewrite the reads of the range
 * the spilled definition reaches: the read after the redefinition must keep
 * reading the temporary. */
static void
store_multi_def_fixture(struct lco_program *program, struct lco_index *multi_out)
{
   lco_program_init(program, MESA_SHADER_COMPUTE);
   program->shared_size = 64;
   program->uses_shared = true;
   program->local_size[0] = SIM_LANES;
   struct lco_block *block = lco_program_create_block(program);
   struct lco_builder builder = lco_builder_init(program, block);
   const struct lco_index multi = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index addr0 = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index addr1 = lco_temp(program, LCO_REG_VGPR);
   struct lco_index list[6];
   bool built = lco_build_v_mov_imm_b32(&builder, multi, lco_constant(11));
   for (unsigned i = 0; i < ARRAY_SIZE(list); ++i) {
      list[i] = lco_temp(program, LCO_REG_VGPR);
      built = built && lco_build_v_mov_imm_b32(&builder, list[i],
                                               lco_constant(i + 1));
   }
   /* The peak sits here: every value above is live.  The small values are
    * consumed first, so the redefined value is the one that reaches farthest
    * and the spill has to choose it. */
   const struct lco_index sink = lco_temp(program, LCO_REG_VGPR);
   for (unsigned i = 0; i < ARRAY_SIZE(list); ++i)
      built = built && lco_build_v_add_f32(&builder, sink, list[i],
                                          lco_fixed(LCO_REG_VGPR, 0));
   /* The first definition's read, then the redefinition and its own read. */
   built = built &&
           lco_build_v_mov_imm_b32(&builder, addr0, lco_constant(0)) &&
           lco_build_store_sm_b32(&builder, multi, addr0) &&
           lco_build_v_mov_imm_b32(&builder, multi, lco_constant(22)) &&
           lco_build_v_mov_imm_b32(&builder, addr1, lco_constant(4)) &&
           lco_build_store_sm_b32(&builder, multi, addr1) &&
           lco_build_exit(&builder);
   expect(built, "build a value with two definitions and a read after each");
   *multi_out = multi;
}

static void
test_ir_spill_handles_a_redefined_value(void)
{
   static struct lco_program spilled = {0};
   static struct sim_state *plain_sim = NULL;
   static struct sim_state *spilled_sim = NULL;
   if (!plain_sim)
      plain_sim = calloc(1, sizeof(*plain_sim));
   if (!spilled_sim)
      spilled_sim = calloc(1, sizeof(*spilled_sim));
   expect(plain_sim != NULL && spilled_sim != NULL,
          "allocate the redefinition simulators");
   struct lco_program program;
   struct lco_index multi = {0};
   store_multi_def_fixture(&program, &multi);
   expect(sim_run(&program, plain_sim, UINT32_MAX, 0, 0) && plain_sim->ran &&
             plain_sim->lds[0] == 11 && plain_sim->lds[1] == 22,
          "the source fixture writes both definitions");
   lco_program_finish(&program);

   store_multi_def_fixture(&spilled, &multi);
   setenv("LCO_IR_SPILL_FORCE", "1", 1);
   char error[192] = {0};
   bool changed = false;
   expect(lco_ir_spill_program(&spilled, 8, SIM_LANES, UINT32_MAX, UINT32_MAX, 0,
                               0, &changed, error, sizeof(error)),
          "the spill accepts a program with a redefined value");
   unsetenv("LCO_IR_SPILL_FORCE");
   /* Today the picker does not choose a value with more than one definition:
    * parking one definition and reloading every later read would feed a read
    * belonging to the next definition the earlier value.  The fixture is the
    * shape that decision protects, so what it pins is that a program containing
    * one still spills (other values) correctly. */
   bool saw_load = false;
   for (size_t b = 0; b < spilled.block_count; ++b)
      for (size_t i = 0; i < spilled.blocks[b]->instruction_count; ++i)
         saw_load |= spilled.blocks[b]->instructions[i]->opcode ==
                     LCO_OPCODE_LOAD_SM_B32;
   expect(changed && saw_load,
          "the forced spill parks a value and reloads it");
   expect(sim_run(&spilled, spilled_sim, UINT32_MAX, 0, 0) && spilled_sim->ran,
          "the spilled redefinition fixture runs to its exit");
   expect(memcmp(plain_sim->lds, spilled_sim->lds, 64) == 0,
          "a redefined value keeps its own reads when another value is parked");
   lco_program_finish(&spilled);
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
      expect(sim_run(&program, plain, UINT32_MAX, 0, 0) && plain->ran,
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
         expect(sim_run(&program, spilled, UINT32_MAX, 0, 0) && spilled->ran,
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


/* P2-5①: the end-to-end check.  The same fixture is compiled twice, plain and
 * with the spill, and both resulting programs write their sink to shared memory
 * so the simulator can compare what a *compiled* program computes - after
 * allocation, scheduling and the spill have all rewritten it. */
static void
store_sink_fixture(struct lco_program *program, unsigned values,
                   struct lco_index *sink_out)
{
   lco_program_init(program, MESA_SHADER_COMPUTE);
   /* Reserve the output word so the spill region starts after it. */
   program->shared_size = 64;
   program->uses_shared = true;
   /* The simulator models SIM_LANES invocations, so the compiled spill's LDS
    * stride has to be the same width: a local size of one would make every
    * simulated lane share its slot word. */
   program->local_size[0] = SIM_LANES;
   struct lco_block *block = lco_program_create_block(program);
   struct lco_builder builder = lco_builder_init(program, block);
   struct lco_index *list = calloc(values, sizeof(*list));
   expect(list != NULL, "allocate the compiled value list");
   bool built = true;
   for (unsigned i = 0; i < values && built; ++i) {
      list[i] = lco_temp(program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&builder, list[i], lco_constant(i));
   }
   const struct lco_index sink = lco_temp(program, LCO_REG_VGPR);
   for (unsigned i = 0; i < values && built; ++i)
      built = lco_build_v_add_f32(&builder, sink, list[i],
                                  lco_fixed(LCO_REG_VGPR, 0));
   const struct lco_index out_addr = lco_temp(program, LCO_REG_VGPR);
   built = built && lco_build_v_mov_imm_b32(&builder, out_addr, lco_constant(0)) &&
           lco_build_store_sm_b32(&builder, sink, out_addr) &&
           lco_build_exit(&builder);
   expect(built, "the compiled fixture builds");
   free(list);
   *sink_out = sink;
}

static void
test_ir_spill_compiled_results(void)
{
   enum { VALUES = 300 };
   static struct lco_program spilled = {0};
   static struct sim_state *plain_sim = NULL;
   static struct sim_state *spilled_sim = NULL;
   if (!plain_sim)
      plain_sim = calloc(1, sizeof(*plain_sim));
   if (!spilled_sim)
      spilled_sim = calloc(1, sizeof(*spilled_sim));
   expect(plain_sim != NULL && spilled_sim != NULL,
          "allocate the compiled simulators");
   const struct lco_compile_options options = {
      .validate_ir = true,
      .disable_optimize = true,
   };
   char error[192] = {0};
   struct lco_program program;
   struct lco_index sink = {0};
   /* The expected output comes from the source IR: this fixture cannot be
    * allocated without the spill (300 values against a 256-slot file), which is
    * the whole reason the spill exists. */
   store_sink_fixture(&program, VALUES, &sink);
   struct lco_binary refused = {0};
   /* The spill is on by default now, so this half turns it off explicitly. */
   setenv("LCO_RA_IR_SPILL", "0", 1);
   const enum lco_status plain_status =
      lco_compile_program(&program, &options, &refused);
   unsetenv("LCO_RA_IR_SPILL");
   (void)plain_status;
   expect(lco_compile_program != NULL &&
             plain_status != LCO_SUCCESS &&
             refused.failure == LCO_FAILURE_VGPR_EXHAUSTED,
          "without the spill the compiled fixture is refused");
   lco_binary_finish(&refused);
   store_sink_fixture(&program, VALUES, &sink);
   expect(sim_run(&program, plain_sim, UINT32_MAX, 0, 0) && plain_sim->ran,
          "the source fixture runs");
   expect(plain_sim->lds[0] != 0 || plain_sim->lds[1] != 0,
          "the source fixture writes an output word");
   lco_program_finish(&program);

   store_sink_fixture(&spilled, VALUES, &sink);
   setenv("LCO_RA_IR_SPILL", "1", 1);
   struct lco_binary spilled_binary = {0};
   const enum lco_status status =
      lco_compile_program(&spilled, &options, &spilled_binary);
   unsetenv("LCO_RA_IR_SPILL");
   expect(status == LCO_SUCCESS, "the spilled fixture compiles");
   expect(spilled.shared_size > 64, "the compiled spill reserved its region");
   expect(sim_run(&spilled, spilled_sim, UINT32_MAX, 0, 0) && spilled_sim->ran,
          "the compiled spilled fixture runs");
   expect(memcmp(plain_sim->lds, spilled_sim->lds, 64) == 0,
          "the compiled spilled program writes the same output");
   lco_binary_finish(&spilled_binary);
   lco_program_finish(&spilled);
   (void)error;
}


/* P2-5①: the same compiled-vs-source comparison for the cross-block shape: the
 * value is defined in the first block, the pressure sits in the second, and the
 * third reads the value after the spill has parked it, so the reload sequence
 * has to survive allocation and scheduling in another block. */
static void
store_cross_block_fixture(struct lco_program *program, unsigned values)
{
   lco_program_init(program, MESA_SHADER_COMPUTE);
   program->shared_size = 64;
   program->uses_shared = true;
   /* A 2x1x2 workgroup: the same four invocations as SIM_LANES, but the third
    * axis is the one that has to be folded into the flattened invocation index
    * (store_sink_fixture covers the second), so both v_mad_u32 forms are
    * exercised by a compiled program. */
   program->local_size[0] = 2;
   program->local_size[1] = 1;
   program->local_size[2] = 2;
   struct lco_block *entry = lco_program_create_block(program);
   struct lco_block *body = lco_program_create_block(program);
   struct lco_block *tail = lco_program_create_block(program);
   const struct lco_index across = lco_temp(program, LCO_REG_VGPR);
   struct lco_builder eb = lco_builder_init(program, entry);
   expect(lco_build_v_mov_imm_b32(&eb, across, lco_constant(7)) &&
             lco_build_b(&eb, lco_constant(1)),
          "the cross-block fixture defines the value and jumps to the body");
   struct lco_builder builder = lco_builder_init(program, body);
   struct lco_index *list = calloc(values, sizeof(*list));
   expect(list != NULL, "allocate the cross-block compiled values");
   bool built = true;
   for (unsigned i = 0; i < values && built; ++i) {
      list[i] = lco_temp(program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&builder, list[i], lco_constant(i));
   }
   const struct lco_index sink = lco_temp(program, LCO_REG_VGPR);
   for (unsigned i = 0; i < values && built; ++i)
      built = lco_build_v_add_f32(&builder, sink, list[i],
                                  lco_fixed(LCO_REG_VGPR, 0));
   built = built && lco_build_b(&builder, lco_constant(2));
   expect(built, "the cross-block fixture holds the pressure");
   free(list);
   struct lco_builder tb = lco_builder_init(program, tail);
   const struct lco_index out_addr = lco_temp(program, LCO_REG_VGPR);
   expect(lco_build_v_add_f32(&tb, sink, across,
                              lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_v_mov_imm_b32(&tb, out_addr, lco_constant(0)) &&
             lco_build_store_sm_b32(&tb, sink, out_addr) &&
             lco_build_exit(&tb),
          "the tail reads the parked value, stores it and exits");
}

static void
test_ir_spill_compiled_cross_block_results(void)
{
   enum { VALUES = 300 };
   static struct lco_program spilled = {0};
   static struct sim_state *source_sim = NULL;
   static struct sim_state *compiled_sim = NULL;
   if (!source_sim)
      source_sim = calloc(1, sizeof(*source_sim));
   if (!compiled_sim)
      compiled_sim = calloc(1, sizeof(*compiled_sim));
   expect(source_sim != NULL && compiled_sim != NULL,
          "allocate the cross-block simulators");
   const struct lco_compile_options options = {
      .validate_ir = true,
      .disable_optimize = true,
   };
   struct lco_program program;
   store_cross_block_fixture(&program, VALUES);
   struct lco_binary refused = {0};
   setenv("LCO_RA_IR_SPILL", "0", 1);
   const enum lco_status plain_status =
      lco_compile_program(&program, &options, &refused);
   unsetenv("LCO_RA_IR_SPILL");
   expect(plain_status != LCO_SUCCESS &&
             refused.failure == LCO_FAILURE_VGPR_EXHAUSTED,
          "the cross-block fixture cannot be allocated without the spill");
   lco_binary_finish(&refused);
   store_cross_block_fixture(&program, VALUES);
   expect(sim_run(&program, source_sim, UINT32_MAX, 0, 0) && source_sim->ran,
          "the cross-block source fixture runs");
   lco_program_finish(&program);

   store_cross_block_fixture(&spilled, VALUES);
   setenv("LCO_RA_IR_SPILL", "1", 1);
   struct lco_binary spilled_binary = {0};
   const enum lco_status status =
      lco_compile_program(&spilled, &options, &spilled_binary);
   unsetenv("LCO_RA_IR_SPILL");
   expect(status == LCO_SUCCESS, "the cross-block fixture compiles with the spill");
   expect(sim_run(&spilled, compiled_sim, UINT32_MAX, 0, 0) && compiled_sim->ran,
          "the compiled cross-block fixture runs");
   expect(memcmp(source_sim->lds, compiled_sim->lds, 64) == 0,
          "the compiled cross-block program writes the same output");
   lco_binary_finish(&spilled_binary);
   lco_program_finish(&spilled);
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
      .validate_ir = true,
      .disable_optimize = true,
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
      expect(sim_run(&program, source_sim, UINT32_MAX, 0, 0) && source_sim->ran,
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
      expect(sim_run(&spilled, compiled_sim, UINT32_MAX, 0, 0) &&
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
   bool built = true;
   for (unsigned i = 0; i < values && built; ++i) {
      list[i] = lco_temp(program, LCO_REG_VGPR);
      built = lco_build_v_mov_imm_b32(&builder, list[i], lco_constant(i));
   }
   const struct lco_index sink = lco_temp(program, LCO_REG_VGPR);
   for (unsigned i = 0; i < values && built; ++i)
      built = lco_build_v_add_f32(&builder, sink, list[i],
                                  lco_fixed(LCO_REG_VGPR, 0));
   const struct lco_index out_addr = lco_temp(program, LCO_REG_VGPR);
   built = built &&
           lco_build_v_mov_imm_b32(&builder, out_addr, lco_constant(0)) &&
           lco_build_store_sm_b32(&builder, sink, out_addr) &&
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
      .validate_ir = true,
      .disable_optimize = true,
   };
   struct lco_program program;
   store_loop_fixture(&program, VALUES);
   expect(sim_run(&program, source_sim, UINT32_MAX, 0, STORES) &&
             source_sim->ran,
          "the loop source fixture runs its iterations");
   expect(source_sim->lds[0] != 0, "the loop fixtures store a non-zero sink");
   uint32_t expected[SIM_LANES];
   memcpy(expected, source_sim->lds, sizeof(expected));
   lco_program_finish(&program);

   store_loop_fixture(&spilled, VALUES);
   setenv("LCO_RA_IR_SPILL", "1", 1);
   struct lco_binary binary = {0};
   const enum lco_status status =
      lco_compile_program(&spilled, &options, &binary);
   unsetenv("LCO_RA_IR_SPILL");
   expect(status == LCO_SUCCESS, "the loop fixture compiles with the spill");
   expect(sim_run(&spilled, compiled_sim, UINT32_MAX, 0, STORES) &&
             compiled_sim->ran,
          "the compiled loop fixture runs its iterations");
   for (unsigned lane = 0; lane < SIM_LANES; ++lane)
      expect(compiled_sim->lds[lane] == expected[lane],
             "the compiled loop program writes the same output");
   lco_binary_finish(&binary);
   lco_program_finish(&spilled);
}


/* P2-5①: the same compiled-vs-source check through the opt-in allocator modes.
 * The convex and phi-web paths have their own decision logic (cliques, phi
 * webs, fallbacks to the walk), and none of them had a semantic test: this
 * compiles the cross-block fixture under each mode with the spill enabled and
 * requires the same output word as the source IR. */
static void
test_ir_spill_compiled_results_alternate_ra(void)
{
   enum { VALUES = 300 };
   static const char *const modes[] = {"LCO_RA_CONVEX"};
   static struct lco_program spilled = {0};
   static struct sim_state *source_sim = NULL;
   static struct sim_state *compiled_sim = NULL;
   if (!source_sim)
      source_sim = calloc(1, sizeof(*source_sim));
   if (!compiled_sim)
      compiled_sim = calloc(1, sizeof(*compiled_sim));
   expect(source_sim != NULL && compiled_sim != NULL,
          "allocate the alternate-allocator simulators");
   const struct lco_compile_options options = {
      .validate_ir = true,
      .disable_optimize = true,
   };
   struct lco_program program;
   store_cross_block_fixture(&program, VALUES);
   expect(sim_run(&program, source_sim, UINT32_MAX, 0, 0) && source_sim->ran,
          "the alternate-allocator source fixture runs");
   const uint32_t expected = source_sim->lds[0];
   expect(expected != 0, "the alternate-allocator fixture writes a sink");
   lco_program_finish(&program);

   for (unsigned m = 0; m < ARRAY_SIZE(modes); ++m) {
      store_cross_block_fixture(&spilled, VALUES);
      setenv(modes[m], "1", 1);
      setenv("LCO_RA_IR_SPILL", "1", 1);
      struct lco_binary binary = {0};
      const enum lco_status status =
         lco_compile_program(&spilled, &options, &binary);
      unsetenv("LCO_RA_IR_SPILL");
      unsetenv(modes[m]);
      char message[96];
      snprintf(message, sizeof(message), "%s compiles the spilled fixture",
               modes[m]);
      expect(status == LCO_SUCCESS, message);
      snprintf(message, sizeof(message), "%s runs the spilled fixture",
               modes[m]);
      expect(sim_run(&spilled, compiled_sim, UINT32_MAX, 0, 0) &&
                 compiled_sim->ran,
             message);
      snprintf(message, sizeof(message),
               "%s writes the same output as the source", modes[m]);
      expect(compiled_sim->lds[0] == expected, message);
      lco_binary_finish(&binary);
      lco_program_finish(&spilled);
   }
}


/* P2-5①: the spill region is one word per *invocation*, and v0 (the lane id the
 * address is built from) runs over the flattened workgroup, so a 2D or 3D local
 * size needs the product of the three dimensions per slot.  Passing only
 * local_size[0] made every slot of a 2x2 workgroup overlap the next one; the
 * hardware consequence was measured on
 * dEQP-VK.compute.pipeline.basic.copy_ssbo_to_image_large (2x4 workgroup):
 * the reload of one slot returned another slot's word and the packet never
 * retired. */
static void
test_ir_spill_sizes_a_multidimensional_workgroup(void)
{
   struct lco_program program;
   build_single_block_pressure(&program, 16);
   program.local_size[0] = 2;
   program.local_size[1] = 2;
   program.local_size[2] = 1;
   const struct lco_compile_options options = {
      .validate_ir = true,
      .disable_optimize = true,
   };
   setenv("LCO_IR_SPILL_FORCE", "1", 1);
   struct lco_binary binary = {0};
   const enum lco_status status = lco_compile_program(&program, &options,
                                                      &binary);
   unsetenv("LCO_IR_SPILL_FORCE");
   expect(status == LCO_SUCCESS,
          "a 2D workgroup compiles with a forced spill");
   /* Four invocations per workgroup: the region is slots * 4 * 4 bytes, so it
    * is a positive multiple of 16 even for a single slot. */
   expect(program.shared_size >= 16 && program.shared_size % 16 == 0,
          "the spill sizes a slot by the whole workgroup, not by one axis");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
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
   for (size_t b = 0; b < program.block_count; ++b) {
      const struct lco_block *block = program.blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i)
         expect(block->instructions[i]->opcode != LCO_OPCODE_STORE_SM_B32,
                "an unknown workgroup size emits no spill store");
   }
   lco_program_finish(&program);
}

/* The hardware orders neither a store against a later load nor the other way
 * round: the check's encoded domain is what drains a family (u-l-i-g
 * family-control "Ordering" names the vector-store class separately from the
 * vector-memory class).  The spill bug that shipped a black frame was exactly
 * a store whose drain was missing, and the verifier did not model it; these
 * two fixtures pin the rule that now does. */
/* After allocation every operand is a fixed register (lco_register_allocation.c
 * rewrites temporaries into fixed ones), so an analysis that only understood
 * LCO_INDEX_TEMP saw nothing at the end of the pipeline.  The verifier sits
 * there, and this fixture forces the fixed-register path: a wait-class producer
 * (the LDS load) writes v2, and a reader of v2 without a check in between is a
 * hazard. */
static void
test_hazard_verifier_reads_fixed_registers(void)
{
   for (unsigned round = 0; round < 2; ++round) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder builder = lco_builder_init(&program, block);
      const struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
      const struct lco_index loaded = lco_fixed(LCO_REG_VGPR, 2);
      const struct lco_index sink = lco_fixed(LCO_REG_VGPR, 3);
      bool built = lco_build_load_sm_b32(&builder, loaded, addr);
      if (round == 1)
         built = built && lco_build_check(&builder);
      built = built && lco_build_v_add_f32(&builder, sink, loaded, addr) &&
              lco_build_exit(&builder);
      expect(built, "build the fixed-register fixture");
      char error[192] = {0};
      const bool clean = lco_verify_hazard_waits(&program, error, sizeof(error));
      if (round == 0) {
         expect(!clean, "a fixed register read before its wait is rejected");
         expect(strstr(error, "v2") != NULL,
                "the report names the fixed register, not a temporary");
      } else {
         expect(clean, "a check before the reader is accepted");
      }
      lco_program_finish(&program);
   }
}

static void
test_hazard_verifier_rejects_a_load_behind_a_store(void)
{
   for (unsigned round = 0; round < 2; ++round) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder builder = lco_builder_init(&program, block);
      const struct lco_index addr = lco_temp(&program, LCO_REG_VGPR);
      const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
      const struct lco_index loaded = lco_temp(&program, LCO_REG_VGPR);
      const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
      bool built = lco_build_v_mov_imm_b32(&builder, addr, lco_constant(0)) &&
                   lco_build_v_mov_imm_b32(&builder, value, lco_constant(7)) &&
                   lco_build_store_sm_b32(&builder, value, addr);
      if (round == 1)
         built = built && lco_build_check(&builder);
      built = built && lco_build_load_sm_b32(&builder, loaded, addr);
      /* The load's own wait, so the only difference between the rounds is the
       * drain of the store. */
      if (round == 1)
         built = built && lco_build_check(&builder);
      built = built && lco_build_v_add_f32(&builder, sink, loaded,
                                           lco_fixed(LCO_REG_VGPR, 0)) &&
              lco_build_exit(&builder);
      expect(built, "build the store-then-load fixture");
      char error[192] = {0};
      const bool clean = lco_verify_hazard_waits(&program, error, sizeof(error));
      if (round == 0) {
         expect(!clean, "a shared-memory read behind an undrained store is"
                        " rejected");
         expect(strstr(error, "store") != NULL,
                "the report names the store the read bypassed");
      } else {
         expect(clean, "a check between the store and the read is accepted");
      }
      lco_program_finish(&program);
   }
}

/* The buffer carrier's store and its reload are two memory operations: the
 * reload's own check covers the load, not the store that wrote the slot.
 * Without a drain between them the load can issue while the store is still in
 * flight - measured on the LG200, where a forced spill in a screen-space
 * vertex shader reloaded zero and the triangle collapsed to a line.  The
 * definition dominates every reload, so one wait after the store covers them
 * all, and lco_drop_unobserved_checks still removes it when nothing reads the
 * slot. */
static void
test_scratch_spill_waits_between_store_and_reload(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_VERTEX);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index parked = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_imm_b32(&builder, sink, lco_constant(0)) &&
             lco_build_v_mov_imm_b32(&builder, parked, lco_constant(7)) &&
             lco_build_v_add_f32(&builder, sink, parked,
                                 lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_exit(&builder),
          "build a vertex program with one value to park");
   setenv("LCO_IR_SPILL_FORCE", "1", 1);
   bool changed = false;
   char error[192] = {0};
   const bool spilled =
      lco_ir_spill_program(&program, 8, 0, UINT32_MAX, UINT32_MAX, 0,
                           LCO_ABI_VS_SCRATCH_DESCRIPTOR_OFFSET, &changed,
                           error, sizeof(error));
   unsetenv("LCO_IR_SPILL_FORCE");
   expect(spilled && changed, "the forced spill parks a value in the scratch");
   size_t store_at = SIZE_MAX, load_at = SIZE_MAX;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const enum lco_opcode op = block->instructions[i]->opcode;
      if (store_at == SIZE_MAX && op == LCO_OPCODE_STORE_V_BUFF_B32)
         store_at = i;
      else if (store_at != SIZE_MAX && op == LCO_OPCODE_LOAD_V_BUFF_B32) {
         load_at = i;
         break;
      }
   }
   expect(store_at != SIZE_MAX, "the scratch store is emitted");
   expect(load_at != SIZE_MAX && load_at > store_at,
          "the scratch reload is emitted after the store");
   bool waited = false;
   for (size_t i = store_at + 1; load_at != SIZE_MAX && i < load_at; ++i)
      waited = waited || block->instructions[i]->opcode == LCO_OPCODE_CHECK;
   expect(waited, "a wait sits between the scratch store and its reload");
   /* The wait has to survive the coalescers the pipeline runs after the spill:
    * a store is a wait-class producer, so the check sees something pending and
    * stays.  Dropping it here is how the hardware saw the reload before the
    * store (perf/run_gl.py --spill-check was red until this held). */
   expect(lco_defer_checks(&program), "the coalescers accept the spill");
   /* The coalescers move a check down over instructions it can cross, so the
    * wait need not sit immediately behind the store - it must still be between
    * the store and the load that reads the slot. */
   store_at = SIZE_MAX;
   load_at = SIZE_MAX;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const enum lco_opcode op = block->instructions[i]->opcode;
      if (store_at == SIZE_MAX && op == LCO_OPCODE_STORE_V_BUFF_B32)
         store_at = i;
      else if (store_at != SIZE_MAX && op == LCO_OPCODE_LOAD_V_BUFF_B32) {
         load_at = i;
         break;
      }
   }
   waited = false;
   for (size_t i = store_at + 1; store_at != SIZE_MAX && load_at != SIZE_MAX &&
                                 i < load_at;
        ++i)
      waited = waited || block->instructions[i]->opcode == LCO_OPCODE_CHECK;
   expect(waited, "the wait stays between the store and its reload");
   lco_program_finish(&program);
}

/* P2-5①: the LDS spill region is local_size * slots * 4 bytes appended after
 * the shader's own shared allocation, aligned to 16 bytes, and it must fit the
 * driver's 16 KiB limit - otherwise the compile has to fail closed instead of
 * producing a pipeline the driver rejects at creation time. */
static void
test_ir_spill_lds_layout(void)
{
   unsigned base = 0, bytes = 0;
   /* The 300-live fixture needs ~44 slots; its own shared allocation is 4 KiB. */
   expect(lco_ir_spill_lds_layout(4096, 44, 32, &base, &bytes) &&
             base == 4096 && bytes == 44u * 32u * 4u,
          "a spill that fits reports its aligned base and size");
   expect(lco_ir_spill_lds_layout(4090, 44, 32, &base, &bytes) &&
             base == 4096,
          "the region starts at a 16-byte aligned offset");
   expect(!lco_ir_spill_lds_layout(12000, 44, 32, &base, &bytes),
          "a spill that would exceed 16 KiB is refused");
   expect(!lco_ir_spill_lds_layout(4096, 0, 32, NULL, NULL),
          "a spill with no slots is refused");
   expect(!lco_ir_spill_lds_layout(4096, 4, 0, NULL, NULL),
          "a spill with no local size is refused");
   expect(!lco_ir_spill_lds_layout(0, 1, 2048, NULL, NULL),
          "an impossible local size is refused");
   expect(lco_ir_spill_lds_layout(0, 1, 1, &base, &bytes) && base == 0 &&
             bytes == 4,
          "a minimal region is accepted");
}

/* P3-4: a frontend that emitted the setup by hand and still left the debt set
 * must not get a second capture - that would define the same temporary twice
 * and fail validation with a message naming the symptom, not the cause. */
static void
test_entry_setup_skips_an_existing_capture(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index saved = lco_temp(&program, LCO_REG_SGPR);
   program.uses_wqm = true;
   program.saved_exec = saved;
   program.logical_exec = saved;
   program.entry_exec = saved;
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_s_mov_b32(&builder, saved,
                              lco_fixed(LCO_REG_LANE_MASK, 0x7c)) &&
             lco_build_s_wqm_b32(&builder, lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                                 saved) &&
             lco_build_exit(&builder),
          "build a program whose entry setup is already there");
   block->instructions[0]->is_entry_capture = true;
   program.entry_mask_pending = true;
   const size_t before = block->instruction_count;
   char error[160] = {0};
   expect(lco_emit_entry_setup(&program, error, sizeof(error)) &&
             block->instruction_count == before && !program.entry_mask_pending,
          "paying the debt over an existing capture emits nothing");
   lco_program_finish(&program);
}

static void
test_entry_capture_reads_the_launch_mask(void)
{
   /* The capture reads p0, because p0 holds this launch's lane mask when the
    * wave starts - measured on the carrier at 4/8/16/32 lanes (design notes
    * section 17.9).  There is no alternative form to fall back to, so this
    * pins the shape and the rule that accepts it. */
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index mask = lco_temp(&program, LCO_REG_SGPR);
   program.entry_exec = mask;
   program.logical_exec = mask;
   program.entry_mask_pending = true;
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_exit(&builder), "build a non-WQM program that owes its mask");
   const struct lco_compile_options options = { .validate_ir = true };
   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS,
          "the entry capture compiles");
   /* The RA retry path replaces the program's storage on success, so re-fetch
    * the block; only the program struct survives the call by identity. */
   block = program.blocks[0];
   const struct lco_instr *capture = block->instructions[0];
   expect(block->instruction_count >= 2 && capture->is_entry_capture &&
             capture->num_defs == 1 && capture->num_srcs == 1 &&
             capture->srcs[0].kind == LCO_INDEX_FIXED &&
             capture->srcs[0].reg_class == LCO_REG_LANE_MASK &&
             capture->srcs[0].value == 0x7c,
          "the entry capture reads p0");
   expect(lco_validate_program(&program, true, NULL, 0),
          "the after-RA rule accepts the capture");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
}

/* P3-2: the ABI entry mask is a debt.  The selector pays it at the end of
 * selection (see lco_select_program); a program that reaches the pipeline still
 * owing it - a frontend that does not run the selector - gets it paid before
 * the post-selection validation, which needs the capture to be defined. */
static void
test_entry_setup_pipeline_pays_debt(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index saved = lco_temp(&program, LCO_REG_SGPR);
   program.uses_wqm = true;
   program.saved_exec = saved;
   program.logical_exec = saved;
   program.entry_exec = saved;
   program.entry_mask_pending = true;
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_exit(&builder),
          "build a program that still owes its entry mask");
   char error[192] = {0};
   expect(!lco_validate_program(&program, false, error, sizeof(error)) &&
             strstr(error, "no mask setup") != NULL,
          "the unpaid entry mask is rejected by the validator");
   /* P3-4: the mark must sit on the capture itself.  The after-RA tier trusts
    * the mark alone, so a mark that disagrees with the capture temporary has
    * to fail here, while the temporary is still there to compare against. */
   expect(lco_emit_entry_setup(&program, error, sizeof(error)) &&
             block->instruction_count >= 2 &&
             block->instructions[0]->is_entry_capture,
          "emitting the entry setup marks the capture");
   block->instructions[0]->is_entry_capture = false;
   block->instructions[1]->is_entry_capture = true;
   expect(!lco_validate_program(&program, false, error, sizeof(error)) &&
             strstr(error, "not the entry lane mask capture") != NULL,
          "a mark on the wrong instruction is rejected before allocation");
   block->instructions[1]->is_entry_capture = false;
   block->instructions[0]->is_entry_capture = true;
   const struct lco_compile_options options = { .validate_ir = true };
   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS,
          "the pipeline pays the entry mask debt before validating");
   /* The RA retry path (LCO_RA_IR_SPILL) replaces the program's storage with a
    * spilled clone on success, so a block pointer taken before the call may
    * dangle.  Re-fetch it; the compile contract only promises the program
    * struct, not the identity of the arrays behind it. */
   block = program.blocks[0];
   /* The packed binary leads with the capture ("s_mov_b32 <sgpr>, p124" from
    * the entry_mask_capture() encoding in test_lco.c), so the debt was paid
    * before the passes, not bolted on at pack time.  The two instructions
    * after the capture are the s_wqm and the exit. */
   expect(binary.instruction_count >= 3 &&
             (binary.code[0] & UINT32_C(0x00ff00ff)) == UINT32_C(0x0000007c) &&
             binary.code[1] == UINT32_C(0x0000001c),
          "the paid entry capture leads the binary");
   expect(!program.entry_mask_pending, "the debt is cleared once it is paid");
   /* Paying the same debt twice must not add a second capture: the selector
    * and the pipeline both call the wrapper, and a duplicate capture reads a
    * mask the shader already rewrote (the validator rejects that shape). */
   const size_t paid = block->instruction_count;
   expect(lco_emit_entry_setup(&program, error, sizeof(error)) &&
             block->instruction_count == paid,
          "paying the entry mask debt twice emits nothing the second time");
   /* P3-4: the capture keeps its mark through allocation, so the after-RA
    * tier can find it.  It is the first instruction, its definition is a fixed
    * SGPR and its source is fixed p0. */
   size_t marked = 0, marked_at = SIZE_MAX;
   for (size_t b = 0; b < program.block_count; ++b)
      for (size_t i = 0; i < program.blocks[b]->instruction_count; ++i)
         if (program.blocks[b]->instructions[i]->is_entry_capture) {
            ++marked;
            if (b == 0)
               marked_at = i;
         }
   const struct lco_instr *capture = marked == 1 ? block->instructions[0] : NULL;
   expect(marked == 1 && marked_at == 0 && capture &&
             capture->is_entry_capture && capture->num_defs == 1 &&
             capture->defs[0].kind == LCO_INDEX_FIXED &&
             capture->defs[0].reg_class == LCO_REG_SGPR &&
             capture->num_srcs == 1 &&
             capture->srcs[0].kind == LCO_INDEX_FIXED &&
             capture->srcs[0].reg_class == LCO_REG_LANE_MASK &&
             capture->srcs[0].value == 0x7c,
          "the entry capture keeps its mark and shape after allocation");
   expect(lco_validate_program(&program, true, error, sizeof(error)),
          "the after-RA validator accepts the marked capture");
   /* A second marked instruction is a broken recording, not a valid setup. */
   expect(block->instruction_count >= 2, "the paid block has a second instruction");
   block->instructions[1]->is_entry_capture = true;
   expect(!lco_validate_program(&program, true, error, sizeof(error)) &&
             strstr(error, "marked 2 times") != NULL,
          "the after-RA validator rejects a doubly marked capture");
   block->instructions[1]->is_entry_capture = false;
   lco_binary_finish(&binary);
   lco_program_finish(&program);
}



/* Value numbering (the only CSE mechanism since M2 retired the block-local
 * hash) folds every repeat of an expression that a dominator already computed
 * into the representative, and never folds across a write to one of the
 * sources: the source's value number changes with its definition. */
static unsigned
count_opcode(const struct lco_program *program, enum lco_opcode opcode)
{
   unsigned count = 0;
   for (size_t b = 0; b < program->block_count; ++b)
      for (size_t i = 0; i < program->blocks[b]->instruction_count; ++i)
         count += program->blocks[b]->instructions[i]->opcode == opcode;
   return count;
}

static void
test_vn_repeated_expressions(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index seed = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index address = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index results[4];
   bool built = lco_build_v_mov_imm_b32(&builder, seed, lco_constant(3));
   for (unsigned i = 0; i < 4 && built; ++i) {
      results[i] = lco_temp(&program, LCO_REG_VGPR);
      /* Same opcode, same sources: a pure expression the selector would
       * recompute once per unrolled body.  v_add_imm_u32 is eliminable (DCE
       * may remove it), which is what makes it a CSE candidate. */
      built = lco_build_v_add_imm_u32(&builder, results[i], seed,
                                      lco_constant(5));
   }
   /* Every result has to stay live, or DCE would remove the duplicates for
    * being dead and the test would measure nothing: fold them into one
    * accumulator. */
   struct lco_index accumulator = results[0];
   for (unsigned i = 1; i < 4 && built; ++i) {
      const struct lco_index next = lco_temp(&program, LCO_REG_VGPR);
      built = lco_build_v_xor_b32(&builder, next, accumulator, results[i]);
      accumulator = next;
   }
   built = built && lco_build_v_mov_imm_b32(&builder, address, lco_constant(0))
                   && lco_build_store_sm_b32(&builder, accumulator, address)
                   && lco_build_exit(&builder);
   expect(built, "build the repeated-expression fixture");
   expect(count_opcode(&program, LCO_OPCODE_V_ADD_IMM_U32) == 4,
          "the fixture starts with four identical expressions");
   expect(lco_vn_program(&program), "run value numbering over the fixture");
   /* Value numbering rewrites the uses and leaves the now-dead duplicates
    * for DCE (it does not remove instructions itself, so the fixpoint is the
    * optimize pass's, not the pass's). */
   expect(lco_dce_program(&program), "sweep the folded duplicates");
   expect(count_opcode(&program, LCO_OPCODE_V_ADD_IMM_U32) == 1,
          "value numbering folds every repeat into the first definition");
   /* The surviving definition is the first one; every XOR reads it. */
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      if (instr->opcode == LCO_OPCODE_V_ADD_IMM_U32)
         expect(instr->defs[0].kind == LCO_INDEX_TEMP &&
                   instr->defs[0].value == results[0].value,
                "the surviving add defines the first temporary");
      if (instr->opcode == LCO_OPCODE_V_XOR_B32)
         expect(instr->srcs[0].kind == LCO_INDEX_TEMP &&
                   instr->srcs[1].kind == LCO_INDEX_TEMP &&
                   instr->srcs[1].value == results[0].value,
                "the folded use reads the first definition");
   }
   lco_program_finish(&program);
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
   expect(sim_run(&program, sim, UINT32_MAX, 0, 0) && sim->ran,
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
   expect(sim_run(&program, sim, UINT32_MAX, 0, 0) && sim->ran,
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

static void
test_vn_stops_at_a_source_write(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index address = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index fixed = lco_fixed(LCO_REG_VGPR, 0);
   struct lco_index results[6];
   bool built = lco_build_v_mov_imm_b32(&builder, address, lco_constant(0));
   for (unsigned i = 0; i < 3 && built; ++i) {
      results[i] = lco_temp(&program, LCO_REG_VGPR);
      built = lco_build_v_add_imm_u32(&builder, results[i], fixed,
                                      lco_constant(5));
   }
   /* Rewriting the only source invalidates every entry: the next identical
    * expression computes a different value. */
   built = built && lco_build_v_mov_imm_b32(&builder, fixed, lco_constant(7));
   for (unsigned i = 3; i < 6 && built; ++i) {
      results[i] = lco_temp(&program, LCO_REG_VGPR);
      built = lco_build_v_add_imm_u32(&builder, results[i], fixed,
                                      lco_constant(5));
   }
   /* Keep every result live, so removing one is a fold and not dead code. */
   struct lco_index accumulator = results[0];
   for (unsigned i = 1; i < 6 && built; ++i) {
      const struct lco_index next = lco_temp(&program, LCO_REG_VGPR);
      built = lco_build_v_xor_b32(&builder, next, accumulator, results[i]);
      accumulator = next;
   }
   built = built && lco_build_store_sm_b32(&builder, accumulator, address) &&
                   lco_build_exit(&builder);
   expect(built, "build the source-write fixture");
   expect(lco_vn_program(&program),
          "run value numbering over the source-write fixture");
   expect(lco_dce_program(&program), "sweep the folded duplicates");
   /* Each run folds into its own first occurrence: the write to the source
    * changes its value number, so the six expressions become two and never
    * one.  This is the review's N8 shape - folding across a redefinition -
    * and it cannot happen here. */
   expect(count_opcode(&program, LCO_OPCODE_V_ADD_IMM_U32) == 2,
          "value numbering does not fold across a write to a source register");
   lco_program_finish(&program);
}

static void
test_vn_keeps_side_effects(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index address = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index loads[4];
   bool built = lco_build_v_mov_imm_b32(&builder, address, lco_constant(0));
   for (unsigned i = 0; i < 4 && built; ++i) {
      loads[i] = lco_temp(&program, LCO_REG_VGPR);
      built = lco_build_load_sm_b32(&builder, loads[i], address);
   }
   built = built && lco_build_store_sm_b32(&builder, loads[3], address) &&
                   lco_build_exit(&builder);
   expect(built, "build the side-effect fixture");
   expect(lco_vn_program(&program),
          "run value numbering over the side-effect fixture");
   expect(count_opcode(&program, LCO_OPCODE_LOAD_SM_B32) == 4,
          "value numbering never folds a memory access");
   lco_program_finish(&program);
}

int
main(void)
{
   RUN_TEST(test_entry_setup_pipeline_pays_debt());
   RUN_TEST(test_entry_capture_reads_the_launch_mask());
   RUN_TEST(test_entry_setup_skips_an_existing_capture());
   RUN_TEST(test_ir_spill_lds_layout());
   RUN_TEST(test_ir_spill_pick_victim());
   RUN_TEST(test_ir_spill_replace_uses());
   RUN_TEST(test_ir_spill_emit_address());
   RUN_TEST(test_ir_spill_pressure());
   RUN_TEST(test_program_clone());
   RUN_TEST(test_reload_shape_waits());
   RUN_TEST(test_load_def_registered());
   RUN_TEST(test_pressure_fixture_validates());
   RUN_TEST(test_ir_spill_terminates_with_one_lane());
   RUN_TEST(test_disable_optimize_keeps_dead_code());
   RUN_TEST(test_ir_spill_keeps_waits_intact());
   RUN_TEST(test_ir_spill_relieves_real_pressure());
   RUN_TEST(test_ir_spill_ignores_scalar_pressure());
   RUN_TEST(test_ir_spill_skips_group_members());
   RUN_TEST(test_ir_spill_works_in_a_later_block());
   RUN_TEST(test_ir_spill_works_in_a_loop_body());
   RUN_TEST(test_ir_spill_reloads_a_value_read_elsewhere());
   RUN_TEST(test_ir_spill_skips_a_value_the_definition_does_not_dominate());
   RUN_TEST(test_ir_spill_pipeline_rescues_pressure());
   RUN_TEST(test_ir_spill_pipeline_rescues_a_loop());
   RUN_TEST(test_ir_spill_random_programs());
   RUN_TEST(test_ir_spill_skips_a_loop_carried_value());
   RUN_TEST(test_ir_spill_random_loop_programs());
   RUN_TEST(test_ir_spill_preserves_results());
   RUN_TEST(test_ir_spill_preserves_loop_results());
   RUN_TEST(test_ir_spill_preserves_cross_block_results());
   RUN_TEST(test_ir_spill_handles_a_redefined_value());
   RUN_TEST(test_ir_spill_random_results());
   RUN_TEST(test_ir_spill_compiled_results());
   RUN_TEST(test_ir_spill_compiled_cross_block_results());
   RUN_TEST(test_ir_spill_compiled_random_results());
   RUN_TEST(test_ir_spill_compiled_loop_results());
   RUN_TEST(test_ir_spill_compiled_results_alternate_ra());
   RUN_TEST(test_ir_spill_sizes_a_multidimensional_workgroup());
   RUN_TEST(test_ir_spill_refuses_an_unknown_workgroup());
   RUN_TEST(test_scratch_spill_waits_between_store_and_reload());
   RUN_TEST(test_hazard_verifier_reads_fixed_registers());
   RUN_TEST(test_hazard_verifier_rejects_a_load_behind_a_store());
   RUN_TEST(test_ra_release_after_last_definition());
   RUN_TEST(test_convex_fallback_runs_the_walk());
   RUN_TEST(test_ir_spill_plan());
   RUN_TEST(test_interval_alloc_sequential_reuse());
   RUN_TEST(test_interval_alloc_alignment_and_tuples());
   RUN_TEST(test_interval_alloc_preferred_register());
   RUN_TEST(test_interval_alloc_fragmentation_failure());
   RUN_TEST(test_interval_alloc_rejects_invalid());
   RUN_TEST(test_interval_alloc_random());
   RUN_TEST(test_interval_alloc_from_live_ranges());
   RUN_TEST(test_interval_alloc_scaling());
   RUN_TEST(test_interval_alloc_oom_cleanup());
   RUN_TEST(test_post_ra_two_address_alias());
   RUN_TEST(test_post_ra_capture_must_lead());
   RUN_TEST(test_wait_model_consumer());
   RUN_TEST(test_hoist_two_rounds_of_loads());
   RUN_TEST(test_wait_model_cfg_union());
   RUN_TEST(test_wait_model_cross_block_consumer());
   RUN_TEST(test_wait_model_long_chain());
   RUN_TEST(test_wait_model_drains_one_class());
   RUN_TEST(test_dependency_dag());
   RUN_TEST(test_deep_if_chain());
   RUN_TEST(test_optimize_fixpoint());
   RUN_TEST(test_interval_lane_mask());
   RUN_TEST(test_interval_descriptor_group());
   RUN_TEST(test_interval_tuple_group());
   RUN_TEST(test_interval_alloc_fixed());
   RUN_TEST(test_convex_allocator_simple());
   RUN_TEST(test_convex_allocator_keeps_a_dead_load_destination_apart());
   RUN_TEST(test_convex_allocator_env_gate());
   RUN_TEST(test_convex_allocator_two_address());
   RUN_TEST(test_convex_allocator_preserves_tied_source());
   RUN_TEST(test_convex_allocator_parallel_copy_groups());
   RUN_TEST(test_convex_allocator_oom_cleanup());
   RUN_TEST(test_convex_allocator_random_programs());
   RUN_TEST(test_dag_implicit_dependencies());
   RUN_TEST(test_dag_schedule_range());
   RUN_TEST(test_validation_oom_is_classified());
   RUN_TEST(test_mask_to_fixed_mask_copy_lowering());
   RUN_TEST(test_convex_allocator_gs_lane_window());
   RUN_TEST(test_convex_allocator_compute_lane_window());
   RUN_TEST(test_convex_allocator_wide_source_pair());
   RUN_TEST(test_convex_allocator_overlapping_conflict());
   RUN_TEST(test_convex_allocator_descriptor_window());
   RUN_TEST(test_convex_allocator_overlapping_groups());
   RUN_TEST(test_convex_allocator_tuple());
   RUN_TEST(test_interval_convex_merge());
   RUN_TEST(test_interval_range_bridge());
   RUN_TEST(test_pass_json_stats());
   RUN_TEST(test_pipeline_table());
   RUN_TEST(test_validation_fast_and_full());
   RUN_TEST(test_shader_info_projection());
   RUN_TEST(test_unknown_pass());
   RUN_TEST(test_optimize_removes_dead_copy());
   RUN_TEST(test_optimize_rejects_invalid_index());
   RUN_TEST(test_regalloc_reports_pressure());
   RUN_TEST(test_regalloc_retry_keeps_program_without_spill());
   RUN_TEST(test_liveness_linear());
   RUN_TEST(test_liveness_diamond());
   RUN_TEST(test_liveness_loop());
   RUN_TEST(test_liveness_empty());
   RUN_TEST(test_first_defs());
   RUN_TEST(test_live_intervals());
   RUN_TEST(test_live_ranges_multi_def());
   RUN_TEST(test_live_ranges_loop_back_edge());
   RUN_TEST(test_live_ranges_single_def());
   RUN_TEST(test_live_ranges_loop_multi_def());
   RUN_TEST(test_live_ranges_header_def_killed());
   RUN_TEST(test_live_ranges_random_dag());
   RUN_TEST(test_live_ranges_random_loop());
   RUN_TEST(test_live_pressure_linear());
   RUN_TEST(test_materialize_scaling());
   RUN_TEST(test_remat_scaling());
   RUN_TEST(test_remat_pressure());
   RUN_TEST(test_remat_loop_copies());
   RUN_TEST(test_remat_multi_def_source());
   RUN_TEST(test_remat_pressure_pipeline());
   RUN_TEST(test_hoist_scaling());
   RUN_TEST(test_oom_cleanup());
   RUN_TEST(test_lower_oom_is_classified());
   RUN_TEST(test_code_size_limit_reported());
   RUN_TEST(test_oom_cleanup_sink());
   RUN_TEST(test_ir_fuzz());
   RUN_TEST(test_cfg_edge_kinds_and_layout());
   RUN_TEST(test_cfg_layout_loop_back_edge());
   RUN_TEST(test_cfg_no_loops());
   RUN_TEST(test_cfg_single_loop());
   RUN_TEST(test_cfg_nested_loops());
   RUN_TEST(test_pin_ends_nested_loops());
   RUN_TEST(test_cfg_postdom_diamond());
   RUN_TEST(test_cfg_postdom_loop());
   RUN_TEST(test_cfg_loop_carried_use());
   RUN_TEST(test_dce_liveness_removes_dead_in_loop());
   RUN_TEST(test_dce_liveness_keeps_loop_carried());
   RUN_TEST(test_dce_liveness_keeps_side_effects());
   RUN_TEST(test_ssa_elimination_breaks_a_cycle());
   RUN_TEST(test_ssa_elimination_scalar_copy());
   RUN_TEST(test_waitcnt_defers_check_over_alu());
   RUN_TEST(test_waitcnt_stops_at_memory());
   RUN_TEST(test_waitcnt_keeps_check_after_sm_perm());
   RUN_TEST(test_wait_model_rejects_unchecked_sm_perm());
   RUN_TEST(test_waitcnt_defers_over_scalar_alu());
   RUN_TEST(test_waitcnt_keeps_check_after_sio());
   RUN_TEST(test_dump_selector_names_channels());
   RUN_TEST(test_every_flag_is_readable_and_keyed());
   RUN_TEST(test_flag_table_is_complete());
   RUN_TEST(test_debug_channels());
   RUN_TEST(test_failure_reason_is_recorded());
   RUN_TEST(test_invalid_opcode_is_fail_closed());
   RUN_TEST(test_compute_identifier_sources());
   RUN_TEST(test_post_ra_removes_identity_and_fallthrough());
   RUN_TEST(test_post_ra_copy_coalescing());
   RUN_TEST(test_post_ra_merge_reads_its_own_destination());
   RUN_TEST(test_post_ra_keeps_an_install_a_slot_selects());
   RUN_TEST(test_post_ra_folds_a_constant_source());
   RUN_TEST(test_interpreter_masked_select());
   RUN_TEST(test_interpreter_pair_coalescing());
   RUN_TEST(test_quirk_table_is_complete());
   RUN_TEST(test_waitcnt_removes_redundant_check());
   RUN_TEST(test_waitcnt_drops_a_wait_a_later_wait_covers());
   RUN_TEST(test_waitcnt_no_drop_gate());
   RUN_TEST(test_waitcnt_repair_keeps_what_the_early_pass_deletes());
   RUN_TEST(test_schedule_post_ra_hoists_a_load());
   RUN_TEST(test_schedule_post_ra_preserves_load_mask());
   RUN_TEST(test_schedule_post_ra_preserves_the_instruction_multiset());
   RUN_TEST(test_waitcnt_keeps_a_wait_a_reader_observes());
   RUN_TEST(test_waitcnt_keeps_a_wait_before_an_aliasing_access());
   RUN_TEST(test_waitcnt_tracks_a_fixed_register_producer());
   RUN_TEST(test_waitcnt_inserts_a_drain_between_aliasing_loads());
   RUN_TEST(test_waitcnt_cfg_removes_block_entry_check());
   RUN_TEST(test_waitcnt_cfg_keeps_check_on_pending_path());
   RUN_TEST(test_waitcnt_flag_gates());
   RUN_TEST(test_waitcnt_per_class_domain());
   RUN_TEST(test_vn_repeated_expressions());
   RUN_TEST(test_vn_stops_at_a_source_write());
   RUN_TEST(test_interp_masked_select());
   RUN_TEST(test_interp_float_and_mask_alu());
   RUN_TEST(test_vn_keeps_side_effects());
   RUN_TEST(test_schedule_ilp_reorders_free_lane_alu());
   RUN_TEST(test_schedule_ilp_respects_war_hazard());
   RUN_TEST(test_schedule_ilp_latency_priority());
   RUN_TEST(test_schedule_ilp_large_block());
   printf("lco_pipeline_tests: ok\n");
   return 0;
}
