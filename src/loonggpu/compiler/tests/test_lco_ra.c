/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* ra selection tests, moved out of test_lco.c (F-CLN-11). */

#include "lco_alloc.h"
#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_eval.h"
#include "lco_flags.h"
#include "lco_compiler.h"
#include "lco_gather.h"
#include "lco_isel.h"
#include "lco_liveness.h"
#include "lco_nir_internal.h"
#include "lco_pack.h"
#include "lco_post_ra.h"
#include "lco_passes.h"
#include "lco_ra_place.h"
#include "lco_ra_internal.h"
#include "lco_ra_verify.h"
#include "lco_streamout.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lco_test_util.h"
#include "lco_test_shared.h"

/* Direct IR tests supply an artificial pressure point without invoking placement. */
static bool
park_scalar_at(struct lco_program *program, unsigned target_sgprs,
                        uint32_t at_block, uint32_t at_instr, unsigned want,
                        bool *changed, char *error, size_t error_size)
{
   bool parked = false;
   struct lco_cfg cfg = {0};
   struct lco_liveness live = {0};
   struct lco_live_ranges ranges = {0};
   struct lco_scalar_plan *plan = NULL;
   bool ok = true;
   if (program && program->block_count) {
      bool oom = false;
      ok = lco_cfg_build_checked(program, &cfg, &oom, error, error_size) &&
           lco_cfg_compute_idom(&cfg) && lco_cfg_compute_loop_depth(&cfg) &&
           lco_liveness_build_with_cfg(program, &cfg, &live) &&
           lco_live_ranges_build_with(program, &ranges, &cfg, &live) &&
           lco_plan_scalar_splits(program, &cfg, &live, &ranges, target_sgprs,
                                  at_block, at_instr, want, &plan);
      if (ok)
         ok = lco_apply_scalar_splits(program, plan, &parked, error, error_size);
      else if (!cfg.resolvable && !oom)
         program->failure = LCO_FAILURE_INVALID_IR;
      else {
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         if (error && error_size)
            snprintf(error, error_size, "out of memory planning a scalar spill");
      }
   }
   lco_scalar_plan_destroy(plan);
   lco_liveness_finish(&live);
   lco_live_ranges_finish(&ranges);
   lco_cfg_finish(&cfg);
   if (changed)
      *changed = parked;
   return ok;
}

/* Defined and called in this file; declared here because the RUN_TEST list and
 * the shared prototype header belong to other files this round. */
void test_fragment_vector_exhaustion(void);
void test_fragment_spill_carrier_refusal(void);

/* Scalar interpreter for the subset the phi-web fixtures use (defined below).
 * The type and the entry point are declared here so fixtures that appear
 * before the interpreter can run it too. */
struct interp_state {
   int32_t value[256];
   bool defined[256];
};


void
test_ra_and_unlowered_pseudo(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_VERTEX);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create copy pseudo block");
   struct lco_builder builder = lco_builder_init(&program, block);

   struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *instr =
      lco_build_p_copy(&builder, value, lco_fixed(LCO_REG_VGPR, 0));
   expect(instr, "append copy pseudo");
   expect(lco_build_p_copy(&builder, lco_fixed(LCO_REG_VGPR, 1), value),
          "keep copy live through fixed write");
   /* The surviving move has to be live: post-RA removes a copy nothing reads,
    * so a fixture without a reader would assert on an empty program. */
   expect(lco_build_v_and_b32(&builder, lco_fixed(LCO_REG_VGPR, 2),
                              lco_fixed(LCO_REG_VGPR, 1),
                              lco_fixed(LCO_REG_VGPR, 0)),
          "read the copy result");
   /* Packing refuses a program whose last block has no terminator: nothing
    * follows it in the layout, so the wave would run off the code. */
   expect(lco_build_exit(&builder), "terminate the fixture");

   struct lco_binary binary;
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS,
          "compile the vector copy chain");
   struct lco_eval state;
   lco_eval_init(&state, 0);
   for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
      state.vgpr[0][lane] = 0xf0f00000u + lane;
   expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
   for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
      expect(state.vgpr[2][lane] == 0xf0f00000u + lane,
             "the value copied through the temporary reaches its consumer");

   lco_binary_finish(&binary);
   lco_program_finish(&program);
}

void
test_ra_scattered_source_group(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create source tuple block");
   struct lco_builder b = lco_builder_init(&program, block);
   struct lco_index lo = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index unrelated = lco_temp(&program, LCO_REG_SGPR);
   struct lco_index hi = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index address = lco_fixed(LCO_REG_VGPR, 12);

   /* The second tuple member is defined first. An unrelated scalar temp
    * with an intervening ID must retain its own register and reach its use. */
   struct lco_instr *scalar = lco_build_s_mov_imm_b32(&b, unrelated, lco_constant(7));
   struct lco_instr *high = lco_build_v_mov_imm_b32(&b, hi, lco_constant(0xbb));
   struct lco_instr *low = lco_build_v_mov_imm_b32(&b, lo, lco_constant(0xaa));
   struct lco_instr *store = lco_build_store_sm_b64(&b, lo, hi, address);
   struct lco_instr *use = lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 13), unrelated);
   expect(scalar && high && low && store && use && lco_build_exit(&b),
          "build reversed tuple definitions");
   unsigned sgprs = 0, vgprs = 0;
   char error[192] = {0};
   expect(lco_assign_registers(&program, &sgprs, &vgprs, error, sizeof(error)), error);
   expect(store->srcs[0].value == low->defs[0].value &&
          store->srcs[1].value == high->defs[0].value &&
          high->defs[0].value == low->defs[0].value + 1 &&
          !(low->defs[0].value & 1),
          "the low and high definitions reach their own aligned tuple slots");
   expect(use->srcs[0].reg_class == LCO_REG_SGPR && use->srcs[0].value == scalar->defs[0].value,
          "the unrelated scalar reaches its original source");
   lco_program_finish(&program);
}

void
test_ra_copy_and_ordinary_definition(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *b0 = lco_program_create_block(&program);
   struct lco_block *b1 = lco_program_create_block(&program);
   struct lco_block *b2 = lco_program_create_block(&program);
   expect(b0 && b1 && b2, "create the mixed-definition blocks");
   struct lco_builder builder0 = lco_builder_init(&program, b0);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index source = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *def0 =
      lco_build_v_mov_b32(&builder0, value, lco_fixed(LCO_REG_VGPR, 0));
   expect(def0 &&
             lco_build_v_mov_b32(&builder0, source,
                                 lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_build_b(&builder0, lco_constant(1)),
          "build the ordinary definition");
   struct lco_builder builder1 = lco_builder_init(&program, b1);
   struct lco_instr *copy =
      lco_build_p_copy(&builder1, value, source);
   expect(copy && lco_build_b(&builder1, lco_constant(2)),
          "build the copy definition");
   struct lco_builder builder2 = lco_builder_init(&program, b2);
   expect(lco_build_v_mov_b32(&builder2,
                              lco_temp(&program, LCO_REG_VGPR), value) &&
             lco_build_exit(&builder2),
          "read the mixed definition");
   char error[160];
   /* Reverse which writer is the pseudo. An ordinary second definition
    * needs the mixed-definition proof even when it dominates the only use. */
   def0->opcode = LCO_OPCODE_P_COPY;
   copy->opcode = LCO_OPCODE_V_MOV_B32;
   setenv("LCO_ALLOW_MIXED_DEFS", "0", 1);
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "the default validator rejects an ordinary writer after a copy");
   setenv("LCO_ALLOW_MIXED_DEFS", "1", 1);
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "the mixed-definition proof admits the same second writer");
   def0->opcode = LCO_OPCODE_V_MOV_B32;
   copy->opcode = LCO_OPCODE_P_COPY;
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "copy plus ordinary definition is accepted");
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                               sizeof(error)),
          "copy plus ordinary definition allocates");
   expect(lco_validate_program(&program, true, error, sizeof(error)),
          "copy plus ordinary definition validates after RA");
   unsetenv("LCO_ALLOW_MIXED_DEFS");
   lco_program_finish(&program);
}
void
test_ra_loop_redefinition(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *b0 = lco_program_create_block(&program);
   struct lco_block *b1 = lco_program_create_block(&program);
   expect(b0 && b1, "create the loop redefinition blocks");
   struct lco_builder builder0 = lco_builder_init(&program, b0);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&builder0, value, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_b(&builder0, lco_constant(1)),
          "build the loop entry");
   struct lco_builder builder1 = lco_builder_init(&program, b1);
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&builder1, sink, value) &&
             lco_build_v_mov_b32(&builder1, value,
                                 lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_build_b(&builder1, lco_constant(0)),
          "build the loop latch redefinition");
   char error[160];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "the loop redefinition is accepted");
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                               sizeof(error)),
          "the loop redefinition allocates");
   expect(lco_validate_program(&program, true, error, sizeof(error)),
          "the loop redefinition validates after RA");
   lco_program_finish(&program);
}
void
test_ra_liveness_and_fixed_resources(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_VERTEX);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create RA test block");
   struct lco_builder builder = lco_builder_init(&program, block);

   struct lco_index first = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index second = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index third = lco_temp(&program, LCO_REG_VGPR);
   append_copy(&builder, first, lco_fixed(LCO_REG_VGPR, 0));
   append_copy(&builder, second, first);
   append_copy(&builder, third, lco_constant(9));
   append_copy(&builder, lco_fixed(LCO_REG_VGPR, 4), third);
   append_copy(&builder, lco_fixed(LCO_REG_VGPR, 5), second);
   struct lco_index scalar_first = lco_temp(&program, LCO_REG_SGPR);
   struct lco_index scalar_second = lco_temp(&program, LCO_REG_SGPR);
   append_copy(&builder, scalar_first, lco_constant(4));
   append_copy(&builder, scalar_second, scalar_first);
   append_copy(&builder, lco_fixed(LCO_REG_SGPR, 2), scalar_second);
   expect(lco_build_exit(&builder), "terminate the allocation fixture");

   char error[160];
   unsigned num_sgprs = 0;
   unsigned num_vgprs = 0;
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate RA fixture");
   expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                               sizeof(error)),
          "allocate RA fixture");
   expect(lco_validate_program(&program, true, error, sizeof(error)),
          "validate allocated RA fixture");
   expect(num_vgprs >= 6 && num_sgprs >= 3,
          "the launch covers both fixed output windows");
   struct lco_eval state;
   lco_eval_init(&state, 0);
   for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
      state.vgpr[0][lane] = 17 + lane;
   expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
   for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
      expect(state.vgpr[4][lane] == 9 && state.vgpr[5][lane] == 17 + lane,
             "the live value survives the independent vector write");
   expect(state.sgpr[2] == 4, "the scalar output survives vector allocation");

   lco_program_finish(&program);
}


/* A shader that uses only SSBOs still reads its descriptor table through the
 * constant root s4/s5, so the allocator must keep the graphics root window out
 * of ordinary SGPR allocation even when uses_ubo/uses_texture are false.  The
 * witness is the first allocated scalar: s8, not s0. */
void
test_ra_reserves_const_root_for_ssbo_only(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the SSBO-only RA block");
   struct lco_builder builder = lco_builder_init(&program, block);

   const struct lco_index value = lco_temp(&program, LCO_REG_SGPR);
   struct lco_instr *def = append_copy(&builder, value, lco_constant(1));
   expect(def != NULL &&
             append_copy(&builder, lco_fixed(LCO_REG_SGPR, 20), value) &&
             lco_build_exit(&builder),
          "build the SSBO-only RA fixture");
   program.uses_ssbo = true;

   char error[160];
   unsigned num_sgprs = 0;
   unsigned num_vgprs = 0;
   expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                               sizeof(error)),
          "allocate the SSBO-only fixture");
   expect(def->defs[0].kind == LCO_INDEX_FIXED &&
             (def->defs[0].value < LCO_ABI_CONST_ROOT_LO ||
              def->defs[0].value >= LCO_ABI_FS_RESOURCE_ROOT_LO + 2),
          "the SSBO-only shader keeps s4-s7 for the constant root");

   lco_program_finish(&program);
}

void
test_fragment_vector_exhaustion(void)
{
   /* All values remain live at the tail. Fragment has no LDS spill carrier. */
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the convex spill-hook block");
   struct lco_builder builder = lco_builder_init(&program, block);

   enum { VALUES = 300 };
   struct lco_index value[VALUES];
   for (unsigned i = 0; i < VALUES; ++i) {
      value[i] = lco_temp(&program, LCO_REG_VGPR);
      /* The carry output is the builder's lane-mask result; it is unused here,
       * so each one dies at its own definition and adds no pressure. */
      expect(lco_build_v_add_i32(&builder, value[i],
                                 lco_temp(&program, LCO_REG_LANE_MASK),
                                 lco_fixed(LCO_REG_VGPR, 0),
                                 lco_fixed(LCO_REG_VGPR, 1)),
             "append a value that stays live to the tail");
   }
   for (unsigned i = VALUES; i-- > 0;)
      expect(lco_build_v_add_i32(&builder, lco_fixed(LCO_REG_VGPR, 2),
                                 lco_temp(&program, LCO_REG_LANE_MASK),
                                 lco_fixed(LCO_REG_VGPR, 2), value[i]),
             "read a value at the tail");
   expect(lco_build_exit(&builder), "terminate the spill-hook fixture");

   char error[192];
   error[0] = '\0';
   unsigned num_sgprs = 0;
   unsigned num_vgprs = 0;
   const bool allocated = lco_assign_registers(&program, &num_sgprs, &num_vgprs,
                                               error, sizeof(error));
   expect(!allocated, "the convex probe fails closed instead of allocating");
   expect(program.failure == LCO_FAILURE_VGPR_EXHAUSTED,
          "the refusal keeps its structured exhaustion class");
   expect(program.ra.demand.valid,
          "the refusal carries the demand it failed on");
   lco_program_finish(&program);
}
/* The ordinary scalar that holds a comparison mask can also be written with
 * an integer move. Both names must keep the same physical word live. */
void
test_post_ra_scalar_mask_uses(void)
{
   for (unsigned split = 0; split < 2; ++split) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_block *entry = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, entry);
      const struct lco_index scalar = lco_fixed(LCO_REG_SGPR, 20);
      const struct lco_index mask = lco_fixed(LCO_REG_LANE_MASK, 20);
      expect(lco_build_s_mov_b32(&b, scalar, lco_fixed(LCO_REG_SGPR, 21)),
             "copy the incoming lane bits into ordinary scalar storage");
      if (split) {
         struct lco_block *use = lco_program_create_block(&program);
         expect(lco_build_b(&b, lco_constant(use->index)), "branch to the mask use");
         b = lco_builder_init(&program, use);
      }
      const struct lco_index data = lco_fixed(LCO_REG_VGPR, 2);
      expect(lco_build_v_select_b32(&b, data, lco_constant(1), lco_constant(0), mask) &&
                lco_build_store_v_buff_b32(&b, data, lco_fixed(LCO_REG_VGPR, 1),
                                           lco_fixed(LCO_REG_SGPR, 4), lco_constant(0)) &&
                lco_build_exit(&b), "store a distinct word for each selected lane");
      char error[160] = {0};
      expect(lco_post_ra_simplify(&program, true, error, sizeof(error)), error);
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.sgpr[20] = 0x55;
      state.sgpr[21] = 0xaa;
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
         state.vgpr[1][lane] = 4 * lane;
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
         expect(state.memory[lane] == (lane & 1), "the select reads the copied lane bits");
      lco_program_finish(&program);
   }
}

void
test_fragment_spill_carrier_refusal(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the spill-fixpoint block");
   struct lco_builder builder = lco_builder_init(&program, block);

   enum { VALUES = 300 };
   struct lco_index value[VALUES];
   for (unsigned i = 0; i < VALUES; ++i) {
      value[i] = lco_temp(&program, LCO_REG_VGPR);
      expect(lco_build_v_add_i32(&builder, value[i],
                                 lco_temp(&program, LCO_REG_LANE_MASK),
                                 lco_fixed(LCO_REG_VGPR, 0),
                                 lco_fixed(LCO_REG_VGPR, 1)),
             "append a value that stays live to the tail");
   }
   for (unsigned i = VALUES; i-- > 0;)
      expect(lco_build_v_add_i32(&builder, lco_fixed(LCO_REG_VGPR, 2),
                                 lco_temp(&program, LCO_REG_LANE_MASK),
                                 lco_fixed(LCO_REG_VGPR, 2), value[i]),
             "read a value at the tail");
   expect(lco_build_exit(&builder), "terminate the spill-fixpoint fixture");

   char error[192] = {0};
   unsigned num_sgprs = 0;
   unsigned num_vgprs = 0;
   struct lco_ra_split_plan split = {0};
   const bool allocated =
      lco_ra_plan_intervals(&program, &num_sgprs, &num_vgprs,
                                       0, &split, error,
                                       sizeof(error));
   expect(!allocated, "the rich entry still fails closed without a carrier");
   expect(split.edit == LCO_RA_SPILL_VECTOR && split.victims.count > 0, "the allocator identifies live values to park");
   struct lco_ra_spill_round round = {0};
   expect(!lco_ra_park_vector_victims(&program, &split.victims, 1, &round, error, sizeof(error)) &&
             !round.changed && !round.parked && !program.shared_size,
          "the fragment stage cannot reserve compute LDS for parked values");
   lco_ra_split_plan_finish(&split);
   lco_program_finish(&program);
}
void
test_ra_fixed_register_overflow(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_VERTEX);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create fixed register overflow block");
   struct lco_builder builder = lco_builder_init(&program, block);
   append_copy(&builder, lco_fixed(LCO_REG_VGPR, UINT16_MAX),
               lco_constant(0));

   struct lco_binary binary;
   expect(lco_compile_program(&program, NULL, &binary) == LCO_ERROR_INVALID_IR,
          "unrepresentable fixed register is rejected");
   expect(binary.completed_stage == LCO_COMPILE_STAGE_RA,
          "fixed register overflow is attributed to RA");

   lco_binary_finish(&binary);
   lco_program_finish(&program);

   test_fragment_vector_exhaustion();
   test_fragment_spill_carrier_refusal();
}

void
test_ra_hardware_register_bounds(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_VERTEX);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create hardware register-bound block");
   struct lco_builder builder = lco_builder_init(&program, block);
   append_copy(&builder, lco_fixed(LCO_REG_SGPR, 101), lco_constant(0));
   append_copy(&builder, lco_fixed(LCO_REG_VGPR, 255), lco_constant(0));

   char error[160];
   unsigned num_sgprs = 0;
   unsigned num_vgprs = 0;
   expect(lco_validate_program(&program, false, error, sizeof(error)) &&
             lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                  sizeof(error)) &&
             num_sgprs == LCO_ABI_ORDINARY_SGPR_COUNT &&
             num_vgprs == LCO_ABI_VISIBLE_VGPR_COUNT,
          "RA accepts the measured s101/v255 high-water marks");
   lco_program_finish(&program);

   lco_program_init(&program, MESA_SHADER_VERTEX);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create SGPR bound rejection block");
   builder = lco_builder_init(&program, block);
   append_copy(&builder, lco_fixed(LCO_REG_SGPR, 102), lco_constant(0));
   expect(lco_validate_program(&program, false, error, sizeof(error)) &&
             !lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                   sizeof(error)),
          "RA rejects s102 as a non-ordinary SGPR selector");
   lco_program_finish(&program);

   lco_program_init(&program, MESA_SHADER_VERTEX);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create VGPR bound rejection block");
   builder = lco_builder_init(&program, block);
   append_copy(&builder, lco_fixed(LCO_REG_VGPR, 256), lco_constant(0));
   expect(lco_validate_program(&program, false, error, sizeof(error)) &&
             !lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                   sizeof(error)),
          "RA rejects v256 outside the visible VGPR file");
   lco_program_finish(&program);
}

/* P6 of the register-allocation review: a loop-carried value whose definition
 * sits in a block every path reaches.
 *
 * The live range of such a value wraps: the read is in a block *before* the
 * definition in layout order, because the loop is entered through its body
 *
 *     entry -> body (defines the value) -> header (reads it) -> { body, exit }
 *
 * and the definition dominates the read, so every read is preceded by this
 * iteration's store.  Up to this test the spill refused every wrapped range by
 * name - one flag, three call sites - which made this shape unspillable even
 * though it is a legal single-definition value; P6 is the check that the reason
 * for the refusal is gone (the reload at the read runs after the store on every
 * path) rather than weakened.  The corpus has no such victim (measured: zero
 * wrapped victims over 286 llama.cpp shaders and the 23 fixture shaders), so the
 * case is built here. */
void
test_ir_spill_parks_a_loop_carried_value(void)
{
   char error[192] = {0};

   /* Both public entries tolerate a NULL program: their own guards are written
    * as "program && ...", so the class pass has to test the pointer before its
    * first dereference.  It used to read program->spill_prologue ten lines
    * before the check, which made this call a NULL+offset load
    * (review SPILL-002 / P0 WP-07a). */
   bool null_changed = true;
   expect(lco_ir_spill_program(NULL, 0, 8, UINT32_MAX, UINT32_MAX, 0, 0,
                               &null_changed, error, sizeof(error)),
          "a NULL program is a no-op, not a crash");
   expect(!null_changed, "the NULL program reports no change");
   expect(lco_ir_spill_lane_masks(NULL, 0, 8, false, &null_changed, error,
                                  sizeof(error)),
          "the lane-mask entry tolerates a NULL program too");

   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   /* A 2D workgroup whose x dimension has no inline encoding: the lane word's
    * mad used to carry 128 as a VOP3 source, which cannot be encoded, so the
    * rewrite produced an unencodable program (review SPILL-001 / P0 WP-04).
    * 128x2 = 256 invocations, a legal workgroup. */
   program.local_size[0] = 128;
   program.local_size[1] = 2;
   struct lco_block *entry = lco_program_create_block(&program);
   /* Created in this order so the header has the lower index: the wrap is a
    * layout-order fact, and putting the definition "later" is the only way the
    * range can wrap while the definition still dominates. */
   struct lco_block *header = lco_program_create_block(&program);
   struct lco_block *body = lco_program_create_block(&program);
   struct lco_block *exit = lco_program_create_block(&program);
   expect(entry && header && body && exit, "create the loop blocks");

   struct lco_builder builder = lco_builder_init(&program, entry);
   expect(lco_build_b(&builder, lco_constant(body->index)) != NULL,
          "enter the loop through its body");

   const struct lco_index carried = lco_temp(&program, LCO_REG_VGPR);
   builder = lco_builder_init(&program, body);
   expect(lco_build_v_mov_b32(&builder, carried, lco_constant(7)),
          "define the loop-carried value");
   /* Three more values that stay live into the header.  Without them the
    * program's peak is one register, and the picker refuses a victim that
    * cannot lower the peak - the fixture would then test nothing. */
   const struct lco_index extra[3] = {
      lco_temp(&program, LCO_REG_VGPR),
      lco_temp(&program, LCO_REG_VGPR),
      lco_temp(&program, LCO_REG_VGPR),
   };
   for (unsigned i = 0; i < 3; ++i)
      expect(lco_build_v_mov_b32(&builder, extra[i], lco_constant(i + 1)),
             "define a live value");
   expect(lco_build_b(&builder, lco_constant(header->index)),
          "branch to the header");

   builder = lco_builder_init(&program, header);
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&builder, sink, carried),
          "read the value before its definition in layout order");
   for (unsigned i = 0; i < 3; ++i)
      expect(lco_build_v_mov_b32(&builder, sink, extra[i]),
             "consume a live value");
   /* The header falls through to the body (the next block in layout order) and
    * leaves the loop on an empty mask: the back edge is the fallthrough, which
    * is also why the header's index is below the body's. */
   expect(lco_build_czb(&builder, lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                        lco_constant(exit->index)) != NULL,
          "leave the loop on an empty mask");
   builder = lco_builder_init(&program, exit);
   expect(lco_build_exit(&builder), "exit");
   expect(lco_validate_program(&program, false, error, sizeof(error)), error);

   /* The range really wraps, and it really is one definition: the test is about
    * the wrapped single-definition form, not the phi form next door. */
   struct lco_live_ranges ranges = {0};
   expect(lco_live_ranges_build(&program, &ranges), "build live ranges");
   const uint32_t defs = ranges.count[carried.value];
   const struct lco_live_range *range = &ranges.ranges[ranges.start[carried.value]];
   const bool wraps = defs == 1 && range->wraps;
   lco_live_ranges_finish(&ranges);
   expect(defs == 1 && wraps,
          "the fixture is a wrapped single-definition range");

   bool changed = false;
   expect(lco_ir_spill_program(&program, 0, 8, UINT32_MAX, UINT32_MAX, 1, 0,
                               &changed, error, sizeof(error)),
          error);
   expect(changed, "the spill parks a loop-carried value");

   expect(lco_validate_program(&program, false, error, sizeof(error)), error);

   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                               sizeof(error)),
          error);
   expect(lco_validate_program(&program, true, error, sizeof(error)), error);

   /* The entry prologue has to *encode*, not merely build.  The lane word is
    * (v0 + local_x * (v1 + local_y * v2)) * bytes_per_lane, and a v_mad_u32
    * source slot only names a register or an inline constant, so a dimension
    * above 64 is materialised with v_mov_imm_b32 first (WP-04).  Packing every
    * instruction is the direct check - the packer is where a bare 128 was
    * rejected with "v_mad_u32 requires an 8-bit VGPR destination and three VOP
    * sources". */
   for (size_t b = 0; b < program.block_count; ++b) {
      const struct lco_block *block = program.blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lg200_instruction encoding = {0};
         expect(lco_pack_instruction(block->instructions[i], &encoding, error,
                                     sizeof(error)),
                error);
      }
   }
   lco_program_finish(&program);
}

void
test_vgpr_pressure_without_a_spiller(void)
{
   char error[160];
   unsigned num_sgprs = 0;
   unsigned num_vgprs = 0;

   /* Control: as many live values as the file holds (minus the fixed sources
    * the fixture pins) must still allocate. */
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the VGPR pressure block");
   append_live_vgpr_pressure(&program, block, LCO_ABI_VISIBLE_VGPR_COUNT - 4);
   expect(lco_validate_program(&program, false, error, sizeof(error)) &&
             lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                  sizeof(error)) &&
             num_vgprs == LCO_ABI_VISIBLE_VGPR_COUNT,
          "live VGPR pressure that fills the file allocates");
   lco_program_finish(&program);

   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create the over-pressure block");
   append_live_vgpr_pressure(&program, block, LCO_ABI_VISIBLE_VGPR_COUNT + 4);
   expect(lco_validate_program(&program, false, error, sizeof(error)) &&
             !lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                   sizeof(error)),
          "a shader beyond the visible VGPR file is refused loudly (A2)");
   /* The refusal is also a structured reason, so the pipeline can retry on it
    * without matching the message text. */
   expect(program.failure == LCO_FAILURE_VGPR_EXHAUSTED,
          "VGPR exhaustion is reported as a structured failure reason");
   lco_program_finish(&program);
}

/* The convex rewrite builds a fresh fixed index from the assigned register.
 * A source modifier (neg/abs) and the uniformity bit belong to the operand,
 * not to the register: dropping them silently changes the computation (CTS
 * texture filtering rendered wrong images until this was fixed). */
void
test_convex_preserves_source_modifiers(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index src = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index dst = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&builder, src, lco_fixed(LCO_REG_VGPR, 2)),
          "build the modified source definition");
   struct lco_instr *add = lco_build_v_add_f32(
      &builder, dst, src, lco_fixed(LCO_REG_VGPR, 3));
   expect(add && lco_build_exit(&builder), "build the modified consumer");
   add->srcs[0].modifiers = LCO_SRC_MOD_NEG;
   add->srcs[0].uniformity = LCO_UNIFORM_YES;
   char error[160];
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "the modifier fixture validates before RA");
   const bool allocated =
      lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                           sizeof(error));
   expect(allocated, "the convex allocator accepts the modifier fixture");
   expect(add->srcs[0].kind == LCO_INDEX_FIXED &&
             (add->srcs[0].modifiers & LCO_SRC_MOD_NEG) == LCO_SRC_MOD_NEG &&
             add->srcs[0].uniformity == LCO_UNIFORM_YES,
          "the convex rewrite keeps the source modifier and uniformity");
   lco_program_finish(&program);
}

void
test_convex_preserves_latch_value_at_entry(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_GEOMETRY);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_block *body = lco_program_create_block(&program);
   struct lco_block *latch = lco_program_create_block(&program);
   const struct lco_index carried = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index scratch = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index next = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder b = lco_builder_init(&program, entry);
   expect(lco_build_v_mov_b32(&b, carried, lco_constant(7)) &&
             lco_build_b(&b, lco_constant(body->index)), "build the loop entry");
   b = lco_builder_init(&program, body);
   struct lco_instr *clobber = lco_build_v_mov_b32(&b, scratch, lco_constant(3));
   struct lco_instr *consume = lco_build_v_add_f32(&b, next, scratch, carried);
   expect(clobber && consume && lco_build_b(&b, lco_constant(latch->index)),
          "build an instruction before the incoming value's first use");
   b = lco_builder_init(&program, latch);
   expect(lco_build_p_copy(&b, carried, next) &&
             lco_build_b(&b, lco_constant(body->index)), "build the back edge");
   struct lco_live_ranges ranges;
   expect(lco_live_ranges_build(&program, &ranges), "build loop live ranges");
   for (unsigned i = ranges.start[carried.value];
        i < ranges.start[carried.value + 1]; ++i) {
      const struct lco_live_range *range = &ranges.ranges[i];
      if (range->def_block == latch->index)
         expect(range->start_block == body->index && range->start_instr == 0,
                "the latch value is live before the body's first instruction");
   }
   lco_live_ranges_finish(&ranges);
   char error[160];
   unsigned sgprs, vgprs;
   const bool allocated = lco_assign_registers(&program, &sgprs, &vgprs,
                                               error, sizeof(error));
   expect(allocated, "allocate the loop-carried fixture");
   expect(clobber->defs[0].value != consume->srcs[1].value,
          "scratch cannot overwrite the incoming latch value");
   lco_program_finish(&program);
}

/* Only the base of the image and sampler descriptors is explicit in the
 * instruction. Even a shader without any scalar temporaries needs the tail. */
void
test_ra_fixed_descriptor_footprint(void)
{
   for (unsigned sampler = 96; sampler <= 100; sampler += 4) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, block);
      expect(lco_build_samp(&b, lco_fixed(LCO_REG_VGPR, 4),
                           lco_fixed(LCO_REG_VGPR, 5), lco_fixed(LCO_REG_VGPR, 6),
                           lco_fixed(LCO_REG_VGPR, 7), lco_fixed(LCO_REG_VGPR, 0),
                           lco_fixed(LCO_REG_VGPR, 1), lco_fixed(LCO_REG_VGPR, 2),
                           lco_fixed(LCO_REG_SGPR, 8), lco_fixed(LCO_REG_SGPR, sampler)) &&
                lco_build_exit(&b), "build a sample using fixed descriptors");
      unsigned sgprs = 0, vgprs = 0;
      char error[192] = {0};
      bool ok = lco_assign_registers(&program, &sgprs, &vgprs, error, sizeof(error));
      if (sampler == 96)
         expect(ok && sgprs >= sampler + 4 && sgprs <= LCO_ABI_ORDINARY_SGPR_COUNT,
                "the launch covers all four sampler words");
      else
         expect(!ok && program.failure == LCO_FAILURE_INVALID_IR,
                "reject a sampler whose last word exceeds the register file");
      lco_program_finish(&program);
   }
}

/* Lane masks and scalars share physical registers. A fixed scalar that stays
 * live across a comparison must survive either allocator's mask assignment.
 */
void
test_ra_fixed_scalar_mask_alias(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_GEOMETRY);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder b = lco_builder_init(&program, block);
   const struct lco_index scalar = lco_fixed(LCO_REG_SGPR, 3);
   const struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
   expect(lco_build_s_mov_imm_b32(&b, scalar, lco_constant(42)),
          "define a fixed scalar across the mask lifetime");
   struct lco_instr *cmp = lco_build_v_cmp_eq_u32(
      &b, mask, lco_fixed(LCO_REG_VGPR, 0), lco_constant(0));
   expect(cmp && lco_build_v_select_b32(
                    &b, lco_fixed(LCO_REG_VGPR, 1), scalar,
                    lco_constant(0), mask) && lco_build_exit(&b),
          "consume both the fixed scalar and the mask");
   unsigned sgprs = 0, vgprs = 0;
   char error[160];
   const bool ok = lco_assign_registers(&program, &sgprs, &vgprs,
                                        error, sizeof(error));
   expect(ok, "allocate the fixed scalar/mask fixture");
   expect(ok && cmp->defs[0].value != scalar.value,
          "a lane mask must not overwrite a live fixed scalar");
   lco_program_finish(&program);
}

/* P1-2 prerequisite: reaching definitions distinguish a use that has one
 * producer (a per-definition register works) from a merge that has two (a
 * phi-web/parallel copy is required). */
void
test_reaching_definitions(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index t = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index d = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index d2 = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_imm_b32(&builder, t, lco_constant(0x3f800000)) &&
             lco_build_v_add_f32(&builder, d, t, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_v_mov_imm_b32(&builder, t, lco_constant(0x40000000)) &&
             lco_build_v_add_f32(&builder, d2, t, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_exit(&builder),
          "build the straight-line reaching fixture");

   struct lco_def_use du = {0};
   struct lco_reaching_defs rd = {0};
   expect(lco_def_use_build(&program, &du, NULL),
          "build the straight-line summary");
   bool oom = false;
   expect(lco_reaching_build(&program, &du, &rd, &oom) && !oom,
          "build the straight-line reaching definitions");
   uint32_t index = UINT32_MAX;
   expect(lco_reaching_at(&rd, t.value, 0, 1, &index) == 1 &&
             index == du.def_start[t.value],
          "the first use sees only the first definition");
   expect(lco_reaching_at(&rd, t.value, 0, 3, &index) == 1 &&
             index == du.def_start[t.value] + 1,
          "the second use sees only the second definition");
   lco_reaching_finish(&rd);
   lco_def_use_finish(&du);
   lco_program_finish(&program);

   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *blocks[4];
   for (unsigned i = 0; i < 4; ++i)
      blocks[i] = lco_program_create_block(&program);
   const struct lco_index phi = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index cond = lco_temp(&program, LCO_REG_SGPR);
   builder = lco_builder_init(&program, blocks[0]);
   expect(lco_build_v_mov_imm_b32(&builder, phi, lco_constant(0x3f800000)) &&
             lco_build_s_cmp_ge_i32(&builder, cond,
                                    lco_fixed(LCO_REG_SGPR, 0),
                                    lco_fixed(LCO_REG_SGPR, 1)) &&
             lco_build_cb(&builder, cond, lco_constant(2)),
          "build the diamond entry");
   builder = lco_builder_init(&program, blocks[1]);
   expect(lco_build_v_mov_imm_b32(&builder, phi, lco_constant(0x40000000)) &&
             lco_build_b(&builder, lco_constant(3)),
          "build the first diamond arm");
   builder = lco_builder_init(&program, blocks[2]);
   expect(lco_build_v_mov_imm_b32(&builder, phi, lco_constant(0x40400000)) &&
             lco_build_b(&builder, lco_constant(3)),
          "build the second diamond arm");
   builder = lco_builder_init(&program, blocks[3]);
   const struct lco_index out = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_add_f32(&builder, out, phi,
                              lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_exit(&builder),
          "build the diamond merge");
   memset(&du, 0, sizeof(du));
   memset(&rd, 0, sizeof(rd));
   expect(lco_def_use_build(&program, &du, NULL),
          "build the diamond summary");
   expect(lco_reaching_build(&program, &du, &rd, &oom) && !oom,
          "build the diamond reaching definitions");
   expect(lco_reaching_at(&rd, phi.value, 1, 0, &index) == 1,
          "an arm use sees only the entry definition");
   expect(lco_reaching_at(&rd, phi.value, 3, 0, &index) == 2,
          "the merge sees both arm definitions");
   lco_reaching_finish(&rd);
   lco_def_use_finish(&du);
   lco_program_finish(&program);
}

/* P2-3: splitting is program-owned allocation; finishing the program must
 * release everything the split created (the phi-web pre-pass uses it while a
 * compile is in flight, and a leak there shows up as a growing outstanding
 * set across compiles). */
void
test_block_split_allocation_balance(void)
{
   lco_alloc_accounting(true);
   lco_alloc_accounting_reset();
   const size_t baseline = lco_alloc_live_blocks();
   for (unsigned round = 0; round < 2; ++round) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder builder = lco_builder_init(&program, block);
      const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
      expect(lco_build_v_mov_imm_b32(&builder, value, lco_constant(1)) &&
                lco_build_v_add_f32(&builder, lco_temp(&program, LCO_REG_VGPR),
                                    value, lco_constant(2)) &&
                lco_build_v_mov_imm_b32(&builder, value, lco_constant(3)) &&
                lco_build_exit(&builder),
             "build the allocation-balance fixture");
      bool oom = false;
      expect(lco_block_split_at(&program, 0, 2, &oom) && !oom,
             "split the allocation-balance fixture");
      lco_program_finish(&program);
      expect(lco_alloc_live_blocks() == baseline,
             "a split program leaves no allocation behind");
   }
   lco_alloc_accounting(false);
}

/* Mid-pipeline fixtures may build a block whose last instruction is not a
 * terminator; the CFG then treats it as falling through to the next block.
 * Pin that convention down here rather than letting it drift, because the
 * phi-web pass looks for the terminator the same way. */
void
test_unterminated_block_falls_through(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *first = lco_program_create_block(&program);
   struct lco_block *second = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, first);
   expect(lco_build_v_mov_imm_b32(&builder, lco_temp(&program, LCO_REG_VGPR),
                                  lco_constant(1)),
          "build the unterminated block");
   builder = lco_builder_init(&program, second);
   expect(lco_build_exit(&builder), "build the fall-through target");
   struct lco_cfg cfg = {0};
   expect(lco_cfg_build(&program, &cfg), "the CFG accepts the unterminated block");
   expect(cfg.resolvable, "an unterminated block stays resolvable");
   uint32_t successors[2] = {UINT32_MAX, UINT32_MAX};
   expect(lco_block_successors(&program, 0, successors) &&
             successors[0] == 1 && successors[1] == UINT32_MAX,
          "the unterminated block falls through to the next block");
   lco_cfg_finish(&cfg);
   lco_program_finish(&program);
}

/* The first iteration reads the entry comparison. A later iteration must
 * see it too, even if the intervening instruction has no explicit reader. */
void
test_scc_temporary_aliasing(void)
{
   enum { PRESERVED, UNUSED_COMPARE, FIXED_COMPARE, IMPLICIT_WRITE, SELECT_WRITE };
   for (unsigned mode = PRESERVED; mode <= SELECT_WRITE; ++mode) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_builder entry = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_builder loop = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_builder latch = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_builder exit = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_index input = lco_fixed(LCO_REG_SGPR, 0);
      struct lco_index condition = lco_temp(&program, LCO_REG_SCC);
      expect(lco_build_s_cmp_ge_i32(&entry, condition, input, lco_constant(0)) &&
             lco_build_czb(&loop, condition, lco_constant(exit.block->index)),
             "consume the entry comparison on each iteration");
      if (mode == UNUSED_COMPARE || mode == FIXED_COMPARE) {
         struct lco_index overwrite = mode == UNUSED_COMPARE ? lco_temp(&program, LCO_REG_SCC) :
                                                               lco_fixed(LCO_REG_SCC, 0x80);
         expect(lco_build_s_cmp_lt_i32(&latch, overwrite, input, lco_constant(0)),
                "overwrite the condition on the backedge");
      } else if (mode == IMPLICIT_WRITE) {
         expect(lco_build_s_add_u32(&latch, lco_temp(&program, LCO_REG_SGPR), input,
                                    lco_constant(1)), "overwrite the implicit condition");
      } else if (mode == SELECT_WRITE) {
         expect(lco_build_s_select_b32(&latch, lco_temp(&program, LCO_REG_SGPR),
                                       input, lco_constant(0), condition),
                "the select consumes the comparison and replaces SCC");
      }
      expect(lco_build_cb(&latch, input, lco_constant(loop.block->index)) &&
             lco_build_exit(&exit), "branch back to the consumer");
      char error[192] = {0};
      expect(lco_validate_program(&program, false, error, sizeof(error)) &&
             lco_validate_program_fast(&program, false, error, sizeof(error)),
             "a named condition can outlive the physical SCC write");
      expect(lco_ra_check_scc(&program, error, sizeof(error)) == (mode == PRESERVED),
             "in-place residency requires every backedge to preserve the condition");
      program.failure = LCO_FAILURE_NONE;
      struct lco_program copy;
      expect(lco_program_clone(&program, &copy), "clone named SCC range");
      unsigned sgprs, vgprs;
      if (mode != PRESERVED) {
         expect(!lco_ra_place_intervals(&copy, &sgprs, &vgprs, error, sizeof(error)) &&
                copy.failure == LCO_FAILURE_SCC_EXHAUSTED && copy.ra.demand.valid &&
                copy.ra.demand.reg_class == LCO_REG_SCC && copy.ra.demand.free_slots == 0,
                "report the occupied singleton before splitting its live range");
      }
      expect(lco_ra_place_prepared(&copy, &sgprs, &vgprs, error, sizeof(error)), error);
      expect(copy.blocks[1]->instructions[0]->srcs[0].reg_class ==
                (mode == PRESERVED ? LCO_REG_SCC : LCO_REG_SGPR),
             "keep the loop condition in SCC exactly while all backedges preserve it");
      lco_program_finish(&copy);
      lco_program_finish(&program);
   }
}


/* The literal compare has no destination selector. Its raw flag is read as
 * well as a later named use, so saving the boolean must preserve both.
 * A different physical compare separates the two named uses. */
void
test_scc_conflict_placement(void)
{
   for (unsigned trial = 0; trial < 2; ++trial) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_index first = lco_temp(&program, LCO_REG_SCC);
      struct lco_index second = lco_temp(&program, LCO_REG_SCC);
      struct lco_index input = lco_fixed(LCO_REG_SGPR, 1);
      struct lco_index a = lco_constant(9), z = lco_constant(3);
      const uint32_t literal = 0x123456;
      expect(lco_build_s_cmp_imm_eq_u32(&b, first, input, lco_constant(literal)) &&
             lco_build_s_select_b32(&b, lco_fixed(LCO_REG_SGPR, 8), a, z, lco_scc()) &&
             lco_build_s_cmp_ne_u32(&b, second, input, lco_fixed(LCO_REG_SGPR, 2)) &&
             lco_build_s_select_b32(&b, lco_fixed(LCO_REG_SGPR, 9), a, z, second) &&
             lco_build_s_select_b32(&b, lco_fixed(LCO_REG_SGPR, 10), a, z, first) &&
             lco_build_exit(&b), "overlap two named conditions and a fixed reader");
      struct lco_binary binary = {0};
      expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.sgpr[1] = trial ? literal : 0;
      state.sgpr[2] = literal;
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      expect(state.sgpr[8] == (trial ? 9u : 3u) && state.sgpr[10] == state.sgpr[8] &&
             state.sgpr[9] == (trial ? 3u : 9u),
             "a later writer cannot change the named condition or an earlier raw read");
      lco_binary_finish(&binary);
      lco_program_finish(&program);
   }

   /* An unrelated vector move can run while the comparison is still
    * resident. Its SGPR home begins immediately before the next writer. */
   {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_index flag = lco_temp(&program, LCO_REG_SCC);
      struct lco_index input = lco_fixed(LCO_REG_SGPR, 1);
      expect(lco_build_s_cmp_imm_eq_u32(&b, flag, input, lco_constant(7)) &&
             lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 5), input) &&
             lco_build_s_add_u32(&b, lco_fixed(LCO_REG_SGPR, 8), input, input) &&
             lco_build_s_select_b32(&b, input, lco_constant(4), lco_constant(3), flag) &&
             lco_build_exit(&b), "build a condition spanning an independent move and a clobber");
      char error[192] = {0};
      struct lco_instr *consumer = b.block->instructions[3];
      const uint32_t temp_count = program.next_temp;
      unsigned sgprs, vgprs;
      struct lco_ra_split_plan split = {0};
      expect(!lco_ra_plan_intervals(&program, &sgprs, &vgprs, 0, &split, error, sizeof(error)) &&
             program.failure == LCO_FAILURE_SCC_EXHAUSTED && split.edit == LCO_RA_SAVE_SCC, "obtain the actual SCC interference set");
      lco_alloc_accounting(true);
      for (unsigned nth = 1; ; ++nth) {
         const size_t before = lco_alloc_failure_count();
         lco_alloc_fail_after(nth);
         bool ok = lco_apply_scc_splits(&program, split.conditions, error, sizeof(error));
         lco_alloc_fail_after(0);
         if (ok)
            break;
         expect(lco_alloc_failure_count() != before && program.failure == LCO_FAILURE_OUT_OF_MEMORY,
                "classify each failed SCC split allocation");
         expect(program.blocks[0] == b.block && b.block->instruction_count == 5 &&
                b.block->instructions[3] == consumer && consumer->srcs[2].reg_class == LCO_REG_SCC &&
                consumer->srcs[2].value == flag.value && program.next_temp == temp_count,
                "retry the same input after undoing the split");
      }
      lco_alloc_accounting(false);
      lco_ra_split_plan_finish(&split);
      struct lco_instr **ins = program.blocks[0]->instructions;
      expect(program.blocks[0]->instruction_count == 6 &&
             ins[1]->opcode == LCO_OPCODE_V_MOV_B32 && ins[2]->opcode == LCO_OPCODE_S_SELECT_B32 &&
             ins[2]->srcs[2].kind == LCO_INDEX_TEMP && ins[2]->srcs[2].value == flag.value &&
             ins[2]->defs[0].reg_class == LCO_REG_SGPR && ins[3]->opcode == LCO_OPCODE_S_ADD_U32 &&
             ins[4]->srcs[2].value == ins[2]->defs[0].value,
             "the save splits the named SCC and SGPR intervals at the clobber");
      lco_program_finish(&program);
   }

   {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      const struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
      const struct lco_index flag = lco_temp(&program, LCO_REG_SCC);
      const struct lco_index input = lco_fixed(LCO_REG_SGPR, 1);
      expect(lco_build_s_mov_b32(&b, mask, input) &&
             lco_build_s_cmp_imm_eq_u32(&b, flag, input, lco_constant(7)) &&
             lco_build_s_cmp_imm_ne_u32(&b, lco_scc(), input, lco_constant(7)) &&
             lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 5), input) &&
             lco_build_s_select_b32(&b, input, lco_constant(4), lco_constant(3), flag) &&
             lco_build_exit(&b), "gate a vector move inside a parked condition lifetime");
      b.block->instructions[3]->gate = mask;
      unsigned sgprs, vgprs;
      char error[192] = {0};
      expect(lco_assign_registers(&program, &sgprs, &vgprs, error, sizeof(error)), error);
      for (unsigned value = 6; value <= 7; ++value) {
         struct lco_eval state;
         lco_eval_init(&state, 0);
         state.sgpr[1] = value;
         expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
         expect(state.sgpr[1] == (value == 7 ? 4u : 3u), "preserve the condition across the second compare");
         for (unsigned lane = 0; lane < state.lanes; ++lane)
            expect(state.vgpr[5][lane] == ((value >> lane & 1) ? value : 0),
                   "the parked condition and the gate retain independent values");
      }
      lco_program_finish(&program);
   }

   {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_builder entry = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_builder arm = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_builder sibling = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_index condition = lco_temp(&program, LCO_REG_SCC);
      struct lco_index input = lco_fixed(LCO_REG_SGPR, 0);
      expect(lco_build_s_cmp_imm_eq_u32(&entry, condition, input, lco_constant(7)) &&
             lco_build_czb(&entry, input, lco_constant(sibling.block->index)) &&
             lco_build_s_cmp_imm_eq_u32(&arm, lco_scc(), input, lco_constant(2)) &&
             lco_build_s_select_b32(&arm, input, lco_constant(4), lco_constant(3), condition) &&
             lco_build_exit(&arm) &&
             lco_build_s_select_b32(&sibling, input, lco_constant(4), lco_constant(3), condition) &&
             lco_build_exit(&sibling), "clobber the condition on only one path");
      char error[192] = {0};
      unsigned sgprs, vgprs;
      struct lco_ra_split_plan split = {0};
      expect(!lco_ra_plan_intervals(&program, &sgprs, &vgprs, 0, &split, error, sizeof(error)) &&
             program.failure == LCO_FAILURE_SCC_EXHAUSTED, "identify the clobbered branch condition");
      expect(lco_apply_scc_splits(&program, split.conditions, error, sizeof(error)), error);
      lco_ra_split_plan_finish(&split);
      expect(entry.block->instruction_count == 2 && arm.block->instruction_count == 4 &&
             arm.block->instructions[2]->srcs[2].reg_class == LCO_REG_SGPR &&
             sibling.block->instructions[0]->srcs[2].reg_class == LCO_REG_SCC,
             "limit the saved scalar to the arm with the clobber");
      expect(lco_assign_registers(&program, &sgprs, &vgprs, error, sizeof(error)), error);
      const uint32_t inputs[] = {0, 7, 2};
      for (unsigned j = 0; j < ARRAY_SIZE(inputs); ++j) {
         struct lco_eval state;
         lco_eval_init(&state, 0);
         state.sgpr[0] = inputs[j];
         expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
         expect(state.sgpr[0] == (inputs[j] == 7 ? 4u : 3u),
                "both paths select from the original condition");
      }
      lco_program_finish(&program);
   }

   {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_index input = lco_fixed(LCO_REG_SGPR, 7);
      enum { conditions = 80 };
      struct lco_work_budget work = {0};
      program.work = &work;
      struct lco_index result = lco_fixed(LCO_REG_SGPR, 8);
      for (unsigned i = 0; i < conditions; ++i) {
         struct lco_index flag = lco_temp(&program, LCO_REG_SCC);
         expect(lco_build_s_cmp_imm_eq_u32(&b, flag, input, lco_constant(i)) &&
                lco_build_s_cmp_imm_ne_u32(&b, lco_scc(), input, lco_constant(i)) &&
                lco_build_s_select_b32(&b, result, lco_constant(i + 1), result, flag),
                "clobber independent conditions at disjoint positions");
      }
      expect(lco_build_exit(&b), "finish independent SCC ranges");
      unsigned sgprs, vgprs;
      char error[192] = {0};
      expect(lco_ra_place_prepared(&program, &sgprs, &vgprs, error, sizeof(error)), error);
      expect(work.used == 2, "one scan collects all singleton conflicts before final assignment");
      for (unsigned i = 0; i <= conditions; ++i) {
         struct lco_eval state;
         lco_eval_init(&state, 0);
         state.sgpr[7] = i;
         expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
         expect(state.sgpr[8] == (i < conditions ? i + 1 : 0), "each saved condition selects its own result");
      }
      lco_program_finish(&program);
   }

   for (unsigned define_in_one_arm = 0; define_in_one_arm < 2; ++define_in_one_arm) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_builder entry = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_builder arm = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_builder join = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_index condition = lco_temp(&program, LCO_REG_SCC);
      struct lco_index input = lco_fixed(LCO_REG_SGPR, 0);
      expect(lco_build_czb(&entry, input, lco_constant(join.block->index)) &&
             (!define_in_one_arm || lco_build_s_cmp_lt_i32(&arm, condition, input, lco_constant(1))) &&
             lco_build_s_select_b32(&join, input, lco_constant(1), lco_constant(0), condition) &&
             lco_build_exit(&join), "build missing reaching condition");
      char error[192] = {0};
      expect(!lco_validate_program(&program, false, error, sizeof(error)) &&
             !lco_validate_program_fast(&program, false, error, sizeof(error)),
             "both virtual validators reject a condition missing on an incoming path");
      expect(!lco_ra_check_scc(&program, error, sizeof(error)) &&
             program.failure == LCO_FAILURE_INVALID_IR && error[0],
             "reject undefined and non-dominating named SCC");
      expect(program.next_temp == 1 && program.blocks[1] == arm.block &&
             arm.block->instruction_count == define_in_one_arm &&
             join.block->instructions[0]->srcs[2].reg_class == LCO_REG_SCC,
             "failed placement preserves the original instructions and values");
      lco_program_finish(&program);
   }
}

/* Scalar arithmetic executes even when p0 is empty. Parking its result
 * must also work when the next scalar reader runs under disjoint lanes. */
void
test_scalar_park_across_lane_change(void)
{
   for (unsigned trial = 0; trial < 2; ++trial) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, block);
      struct lco_index p0 = lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE);
      if (trial) {
         for (unsigned slot = 1; slot < LCO_PREDICATE_COUNT; ++slot)
            expect(lco_build_s_mov_b32(&b, lco_predicate(slot), lco_constant(1u << slot)),
                   "define the predicates preserved across the lane change");
      }
      struct lco_index values[8];
      for (unsigned i = 0; i < ARRAY_SIZE(values); ++i) {
         values[i] = lco_temp(&program, LCO_REG_SGPR);
         expect(lco_build_s_add_i32(&b, values[i], lco_fixed(LCO_REG_SGPR, i),
                                    lco_constant(1)), "define the scalar before the lane change");
      }
      const size_t change = block->instruction_count;
      expect(lco_build_s_mov_b32(&b, p0, lco_constant(1)), "select a different first lane");
      const unsigned repeats = trial ? 65 : 1;
      struct lco_index sum = lco_constant(0);
      for (unsigned i = 0; i < ARRAY_SIZE(values); ++i) {
         for (unsigned j = 0; j < repeats; ++j) {
            struct lco_index next = lco_temp(&program, LCO_REG_SGPR);
            expect(lco_build_s_add_i32(&b, next, sum, values[i]), "accumulate the live scalar");
            sum = next;
         }
      }
      struct lco_index result = lco_fixed(LCO_REG_SGPR, ARRAY_SIZE(values));
      expect(lco_build_s_mov_b32(&b, result, sum), "reserve the scalar result");
      const struct lco_index data = lco_fixed(LCO_REG_VGPR, 4), addr = lco_fixed(LCO_REG_VGPR, 5);
      const struct lco_index desc = lco_fixed(LCO_REG_SGPR, 16);
      expect(lco_build_v_mov_b32(&b, data, result) &&
             lco_build_store_v_buff_b32(&b, data, addr, desc, lco_constant(0)), "publish the sum");
      if (trial) {
         for (unsigned slot = 1; slot < LCO_PREDICATE_COUNT; ++slot) {
            struct lco_index mask = lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE + slot);
            expect(lco_build_s_mov_b32(&b, result, mask) && lco_build_v_mov_b32(&b, data, result) &&
                   lco_build_store_v_buff_b32(&b, data, addr, desc, lco_constant(4 * slot)),
                   "publish the original predicate bits");
         }
      }
      expect(lco_build_exit(&b), "finish the scalar spill program");
      bool parked = false;
      char error[192] = {0};
      expect(park_scalar_at(&program, 1, 0, change, 1, &parked, error, sizeof(error)) &&
             parked, "park a live scalar across the lane change");
      bool virtual_transfer = false, borrowed_transfer = false;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *ins = block->instructions[i];
         if (ins->opcode != LCO_OPCODE_V_MOV_B32 && ins->opcode != LCO_OPCODE_V_FIRSTV2S_B32)
            continue;
         virtual_transfer |= ins->gate.kind == LCO_INDEX_TEMP;
         borrowed_transfer |= ins->gate.kind == LCO_INDEX_FIXED &&
                              ins->gate.value == LCO_PREDICATE_BASE + 1;
      }
      expect(virtual_transfer && borrowed_transfer == (trial != 0),
             "use a virtual transfer gate and borrow p1 only under fixed predicate pressure");
      for (unsigned pass = 0; pass < 2; ++pass) {
         if (pass) {
            unsigned sgprs, vgprs;
            expect(lco_assign_registers(&program, &sgprs, &vgprs, error, sizeof(error)), error);
            expect(lco_post_ra_simplify(&program, true, error, sizeof(error)), error);
         }
         struct lco_eval state;
         lco_eval_init(&state, 0);
         state.mask[0] = trial ? 0 : 2;
         uint32_t expected = 0;
         for (unsigned i = 0; i < ARRAY_SIZE(values); ++i) {
            state.sgpr[i] = 11 * i;
            expected += (state.sgpr[i] + 1) * repeats;
         }
         expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
         expect(state.memory[0] == expected, "a scalar survives changing or empty active lanes");
         if (trial)
            for (unsigned slot = 1; slot < LCO_PREDICATE_COUNT; ++slot)
               expect(state.memory[slot] == (1u << slot), "live predicates survive the transfer");
      }
      lco_program_finish(&program);
   }
}

/* Inject a failure at each allocation the rewrite makes. A failed candidate
 * can be discarded and a new one compiled from the original program. */
void
test_scalar_park_allocation_failure(void)
{
   struct lco_program original;
   lco_program_init(&original, MESA_SHADER_FRAGMENT);
   struct lco_builder b = lco_builder_init(&original, lco_program_create_block(&original));
   struct lco_index a = lco_temp(&original, LCO_REG_SGPR);
   struct lco_index c = lco_temp(&original, LCO_REG_SGPR);
   struct lco_index result = lco_fixed(LCO_REG_SGPR, 2);
   expect(lco_build_s_add_i32(&b, a, lco_fixed(LCO_REG_SGPR, 0), lco_constant(1)) &&
          lco_build_s_add_i32(&b, c, lco_fixed(LCO_REG_SGPR, 1), lco_constant(1)) &&
          lco_build_s_add_i32(&b, result, a, c) && lco_build_exit(&b),
          "create overlapping scalar values");
   for (unsigned nth = 1;; ++nth) {
      struct lco_alloc_scope scope;
      lco_alloc_scope_begin(&scope);
      struct lco_program trial;
      expect(lco_program_clone(&original, &trial), "copy the input for this failure point");
      const size_t failures = lco_alloc_failure_count();
      lco_alloc_fail_after(nth);
      char error[160] = {0};
      bool changed;
      bool ok = park_scalar_at(&trial, 1, 0, 2, 1, &changed, error, sizeof(error));
      lco_alloc_fail_after(0);
      const bool injected = lco_alloc_failure_count() != failures;
      if (!ok) {
         expect(injected && trial.failure == LCO_FAILURE_OUT_OF_MEMORY && error[0],
                "allocation failure reaches the caller");
      } else if (!injected) {
         expect(changed, "the unmodified input is recoverable");
         struct lco_eval state;
         lco_eval_init(&state, 0);
         state.sgpr[0] = 9;
         state.sgpr[1] = 17;
         expect(lco_eval_run(&trial, &state) && state.sgpr[result.value] ==
                state.sgpr[0] + state.sgpr[1] + 2, "the recovered program computes the sum");
      }
      lco_program_finish(&trial);
      lco_alloc_scope_end(&scope);
      expect(scope.live_bytes == 0, "discarding a partial candidate releases its allocations");
      if (!injected)
         break;
   }
   lco_program_finish(&original);
}

/* Reserve all but one vector word. The optional live vector input can
 * occupy that word across the scalar definitions and their consumers. */
void
test_scalar_park_vector_capacity(void)
{
   for (unsigned live = 0; live <= 1; ++live) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, block);
      const unsigned limit = LCO_ABI_VISIBLE_VGPR_COUNT;
      for (unsigned i = 0; i + 1 < limit; ++i) {
         struct lco_index fixed = lco_fixed(LCO_REG_VGPR, i);
         expect(lco_build_v_mov_b32(&b, fixed, fixed), "keep the input vector words reserved");
      }
      struct lco_index source = lco_fixed(LCO_REG_VGPR, 0);
      struct lco_index carried = live ? lco_temp(&program, LCO_REG_VGPR) : source;
      if (live)
         expect(lco_build_v_mov_b32(&b, carried, source), "carry the input across the sum");
      struct lco_index terms[4];
      for (unsigned i = 0; i < ARRAY_SIZE(terms); ++i) {
         terms[i] = lco_temp(&program, LCO_REG_SGPR);
         expect(lco_build_s_add_i32(&b, terms[i], lco_fixed(LCO_REG_SGPR, i), lco_constant(1)),
                "define a scalar addend");
      }
      const size_t point = block->instruction_count;
      struct lco_index sum = lco_constant(0);
      for (unsigned i = 0; i < ARRAY_SIZE(terms); ++i) {
         struct lco_index next = lco_temp(&program, LCO_REG_SGPR);
         expect(lco_build_s_add_i32(&b, next, sum, terms[i]), "reduce the addends");
         sum = next;
      }
      struct lco_index output = lco_fixed(LCO_REG_VGPR, 1);
      expect(lco_build_v_xor_b32(&b, output, carried, sum) && lco_build_exit(&b),
             "consume the scalar sum and the live vector input");
      char error[192] = {0};
      unsigned sgprs, vgprs;
      bool changed;
      expect(park_scalar_at(&program, 1, 0, point, ARRAY_SIZE(terms),
                                     &changed, error, sizeof(error)), error);
      expect(lco_assign_registers(&program, &sgprs, &vgprs, error, sizeof(error)), error);
      struct lco_eval state;
      lco_eval_init(&state, 0);
      uint32_t expected = 0;
      for (unsigned i = 0; i < ARRAY_SIZE(terms); ++i) {
         state.sgpr[i] = i;
         expected += i + 1;
      }
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
         state.vgpr[source.value][lane] = lane;
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
         expect(state.vgpr[output.value][lane] == (lane ^ expected),
                "the scalar reduction and live vector input survive allocation");
      lco_program_finish(&program);
   }
}

void
test_ra_forward_live_in(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_GEOMETRY);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_block *header = lco_program_create_block(&program);
   struct lco_block *body = lco_program_create_block(&program);
   struct lco_block *latch = lco_program_create_block(&program);
   /* Emit selection can append the preheader after the loop's NIR blocks. */
   struct lco_block *preheader = lco_program_create_block(&program);
   const struct lco_index carried = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index scratch = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index next = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder b = lco_builder_init(&program, entry);
   expect(lco_build_b(&b, lco_constant(preheader->index)), "enter the preheader");
   b = lco_builder_init(&program, header);
   struct lco_instr *clobber = lco_build_v_mov_b32(&b, scratch, lco_constant(3));
   expect(clobber && lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 0), scratch) &&
             lco_build_b(&b, lco_constant(body->index)),
          "scratch dies before the carried value is read in a successor");
   b = lco_builder_init(&program, body);
   struct lco_instr *consume = lco_build_v_add_f32(&b, next, carried, lco_constant(1));
   expect(consume && lco_build_b(&b, lco_constant(latch->index)),
          "read the live-in value");
   b = lco_builder_init(&program, latch);
   struct lco_instr *back = lco_build_p_copy(&b, carried, next);
   expect(back && lco_build_b(&b, lco_constant(header->index)), "build the latch");
   b = lco_builder_init(&program, preheader);
   struct lco_instr *init = lco_build_p_copy(&b, carried, lco_constant(7));
   expect(init && lco_build_b(&b, lco_constant(header->index)), "initialize the phi");

   char error[160];
   unsigned sgprs, vgprs;
   const bool allocated = lco_assign_registers(&program, &sgprs, &vgprs,
                                               error, sizeof(error));
   expect(allocated, "allocate the forward live-in fixture");
   expect(clobber->defs[0].value != consume->srcs[0].value,
          "scratch cannot overwrite a live-in before its first textual use");
   lco_program_finish(&program);
}

void
test_ra_live_out_after_last_use(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_GEOMETRY);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_block *body = lco_program_create_block(&program);
   struct lco_block *preheader = lco_program_create_block(&program);
   const struct lco_index input = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index scratch = lco_temp(&program, LCO_REG_VGPR);
   struct lco_builder b = lco_builder_init(&program, entry);
   expect(lco_build_v_mov_b32(&b, input, lco_constant(7)) &&
             lco_build_b(&b, lco_constant(preheader->index)), "define incoming value");
   b = lco_builder_init(&program, body);
   struct lco_instr *consume = lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 0), input);
   expect(consume && lco_build_exit(&b), "consume the value and exit");
   b = lco_builder_init(&program, preheader);
   struct lco_instr *clobber = lco_build_v_mov_b32(&b, scratch, lco_constant(3));
   expect(clobber && lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 1), scratch) &&
             lco_build_b(&b, lco_constant(body->index)), "build a later incoming edge");
   char error[160];
   unsigned sgprs, vgprs;
   const bool allocated = lco_assign_registers(&program, &sgprs, &vgprs,
                                               error, sizeof(error));
   expect(allocated, "allocate a layout with a backward non-loop edge");
   expect(clobber->defs[0].value != consume->srcs[0].value,
          "a live-out value survives blocks after its last textual use");
   lco_program_finish(&program);
}


/* P1 of the register-allocation review (analysis/lco/regalloc-review-2026-11-05.md
 * section 5.7): the physical contract of the allocated stream, and the replay
 * of the allocation against the live ranges it consumed. */

void
test_ra_verify_accepts_an_allocated_program(void)
{
   struct lco_program program;
   char error[192] = {0};
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_v_mov_b32(&builder, lco_temp(&program, LCO_REG_VGPR),
                              lco_constant(1)) &&
             lco_build_exit(&builder),
          "build a program for the physical verifier");
   unsigned sgprs = 0, vgprs = 0;
   const bool allocated =
      lco_assign_registers(&program, &sgprs, &vgprs, error, sizeof(error));
   expect(allocated, "allocate the verifier fixture");
   expect(lco_ra_verify(&program, error, sizeof(error)),
          "an allocated program satisfies the physical contract");
   lco_program_finish(&program);
}

void
test_ra_verify_rejects_a_leftover_temporary(void)
{
   struct lco_program program;
   char error[192] = {0};
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&builder, value, lco_constant(3)) &&
             lco_build_exit(&builder),
          "build a pre-allocation program");
   /* The verifier runs on the stream the allocator produced; a temporary that
    * survived would reach the encoder as a register number. */
   expect(!lco_ra_verify(&program, error, sizeof(error)),
          "a leftover temporary is reported by the physical verifier");
   lco_program_finish(&program);
}

void
test_ra_verify_rejects_an_uncodable_selector_and_group(void)
{
   struct lco_program program;
   char error[192] = {0};
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   struct lco_instr *mov =
      lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 2),
                          lco_constant(1));
   expect(mov && lco_build_exit(&builder), "build a fixed-register program");
   expect(lco_ra_verify(&program, error, sizeof(error)),
          "a fixed register inside the file is accepted");
   /* v256 does not exist: the selector is eight bits and the file is 256
    * registers wide. */
   mov->defs[0] = lco_fixed(LCO_REG_VGPR, LCO_ABI_VISIBLE_VGPR_COUNT);
   expect(!lco_ra_verify(&program, error, sizeof(error)),
          "a register outside the file is reported");
   /* SCC lives at one selector and nowhere else. */
   mov->defs[0] = lco_fixed(LCO_REG_SCC, 0x81);
   expect(!lco_ra_verify(&program, error, sizeof(error)),
          "an SCC value that is not the flag register is reported");
   lco_program_finish(&program);
}

void
test_ra_verify_rejects_a_split_definition_group(void)
{
   struct lco_program program;
   char error[192] = {0};
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   /* v_add_f64 defines an even-based register pair. */
   struct lco_instr *add = lco_build_v_add_f64(
      &builder, lco_fixed(LCO_REG_VGPR, 2), lco_fixed(LCO_REG_VGPR, 3),
      lco_fixed(LCO_REG_VGPR, 4), lco_fixed(LCO_REG_VGPR, 5),
      lco_fixed(LCO_REG_VGPR, 6), lco_fixed(LCO_REG_VGPR, 7));
   expect(add && lco_build_exit(&builder), "build a 64-bit add");
   expect(lco_ra_verify(&program, error, sizeof(error)),
          "a consecutive even-based pair is accepted");
   add->defs[1] = lco_fixed(LCO_REG_VGPR, 5);
   expect(!lco_ra_verify(&program, error, sizeof(error)),
          "a definition group that is not one window is reported");
   lco_program_finish(&program);
}

void
test_ra_verify_interference_reports_a_shared_register(void)
{
   struct lco_program program;
   char error[192] = {0};
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index first = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index second = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&builder, first, lco_constant(1)) &&
             lco_build_v_mov_b32(&builder, second, lco_constant(2)) &&
             lco_build_v_add_i32(&builder, lco_fixed(LCO_REG_VGPR, 0),
                                 lco_temp(&program, LCO_REG_LANE_MASK), first,
                                 second) &&
             lco_build_exit(&builder),
          "build two overlapping values");

   struct lco_live_ranges ranges;
   expect(lco_live_ranges_build(&program, &ranges),
          "build the live ranges the replay consumes");
   /* Both values are live at the add, so one register cannot hold both.  The
    * third temporary is the lane-mask definition the add also carries; it is
    * never read, so it holds no register. */
   uint32_t reg_of_temp[3] = {0, 0, UINT32_MAX};
   unsigned violations = 0;
   expect(lco_ra_verify_interference(&program, &ranges, reg_of_temp, 3, false,
                                     &violations, error, sizeof(error)) == LCO_FAILURE_NONE &&
             violations == 1,
          "two live values in one register are reported");
   /* The same program with distinct registers is clean. */
   reg_of_temp[1] = 1;
   violations = 0;
   expect(lco_ra_verify_interference(&program, &ranges, reg_of_temp, 3, false,
                                     &violations, error, sizeof(error)) == LCO_FAILURE_NONE &&
             violations == 0,
          "distinct registers report nothing");
   reg_of_temp[1] = 0;
   const size_t before_verify = lco_alloc_live_blocks();
   expect(lco_ra_verify_interference(&program, &ranges, reg_of_temp, 3, true,
                                      &violations, error, sizeof(error)) == LCO_FAILURE_INVALID_IR &&
             violations && lco_alloc_live_blocks() == before_verify,
          "strict interference rejection reports the conflict and releases its analysis");
   /* An unresolvable live-range set used to make the replay report success for
    * a question it never asked (lco_liveness.h: the sets "must not be used for
    * correctness decisions").  A strict caller now learns that the program is
    * outside what the analysis can describe; a measuring caller gets the same
    * answer as before - no violations - plus one line on stderr. */
   ranges.resolvable = false;
   violations = 123;
   expect(lco_ra_verify_interference(&program, &ranges, reg_of_temp, 3, true,
                                      &violations, error, sizeof(error)) == LCO_FAILURE_INVALID_IR,
          "an unresolvable CFG is refused instead of silently passing");
   expect(lco_ra_verify_interference(&program, &ranges, reg_of_temp, 3, false,
                                     &violations, error, sizeof(error)) == LCO_FAILURE_NONE &&
             violations == 0,
          "the measuring mode keeps going and reports no violations");
   ranges.resolvable = true;
   struct lco_alloc_scope scope;
   lco_alloc_scope_begin(&scope);
   expect(lco_ra_verify_interference(&program, &ranges, reg_of_temp, 3, false,
                                     &violations, error, sizeof(error)) == LCO_FAILURE_NONE,
          "measure the allocations required to replay the overlap");
   lco_alloc_scope_end(&scope);
   for (unsigned nth = 1; nth <= scope.allocations; ++nth) {
      lco_alloc_fail_after(nth);
      expect(lco_ra_verify_interference(&program, &ranges, reg_of_temp, 3, true,
                                        &violations, error, sizeof(error)) == LCO_FAILURE_OUT_OF_MEMORY &&
             lco_alloc_live_blocks() == before_verify,
             "a truncated interference analysis reports OOM and releases partial results");
   }

   lco_live_ranges_finish(&ranges);
   lco_program_finish(&program);

   /* A scalar stays live while two short-lived masks reuse the same slot.
    * The two masks are disjoint. Each would destroy the scalar in that slot. */
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   builder = lco_builder_init(&program, block);
   struct lco_index saved = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_build_s_mov_b32(&builder, saved, lco_constant(1)), "define the live scalar");
   for (unsigned i = 0; i < 2; ++i) {
      struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
      expect(lco_build_s_mov_b32(&builder, mask, lco_constant(2)) &&
             lco_build_s_mov_b32(&builder, lco_fixed(LCO_REG_SGPR, 2), mask),
             "define and consume one short-lived mask");
   }
   expect(lco_build_s_mov_b32(&builder, lco_fixed(LCO_REG_SGPR, 3), saved) &&
          lco_build_exit(&builder) && lco_live_ranges_build(&program, &ranges),
          "read the scalar after both masks");
   uint32_t same_slot[] = {0, 0, 0};
   expect(lco_ra_verify_interference(&program, &ranges, same_slot, ARRAY_SIZE(same_slot),
                                     false, &violations, error, sizeof(error)) == LCO_FAILURE_NONE && violations == 2,
          "each mask would overwrite the live scalar");
   same_slot[saved.value] = 1;
   expect(lco_ra_verify_interference(&program, &ranges, same_slot, ARRAY_SIZE(same_slot),
                                     true, &violations, error, sizeof(error)) == LCO_FAILURE_NONE && !violations,
          "the two masks can reuse a slot while the scalar occupies another");
   for (unsigned i = 0; i < ARRAY_SIZE(same_slot); ++i)
      same_slot[i] = LCO_PREDICATE_BASE;
   expect(lco_ra_verify_interference(&program, &ranges, same_slot, ARRAY_SIZE(same_slot),
                                     true, &violations, error, sizeof(error)) == LCO_FAILURE_INVALID_IR &&
          violations == 1, "reject simultaneous predicate users on the same CFG path");
   lco_live_ranges_finish(&ranges);
   lco_program_finish(&program);
}

void
test_ra_verify_reaching_words(void)
{
   struct lco_program logical, physical;
   lco_program_init(&logical, MESA_SHADER_COMPUTE);
   struct lco_builder b[4];
   for (unsigned i = 0; i < ARRAY_SIZE(b); ++i)
      b[i] = lco_builder_init(&logical, lco_program_create_block(&logical));
   const struct lco_index value = lco_temp(&logical, LCO_REG_VGPR);
   const struct lco_index alias = lco_temp(&logical, LCO_REG_VGPR);
   const struct lco_index select = lco_fixed(LCO_REG_SGPR, 8);
   const struct lco_index result = lco_fixed(LCO_REG_VGPR, 9);
   expect(lco_build_cb(&b[0], select, lco_constant(2)) &&
          lco_build_v_mov_imm_b32(&b[1], value, lco_constant(11)) &&
          lco_build_b(&b[1], lco_constant(3)) &&
          lco_build_v_mov_imm_b32(&b[2], value, lco_constant(23)) &&
          lco_build_p_copy(&b[3], alias, value) &&
          lco_build_v_xor_b32(&b[3], result, value, lco_constant(8)) &&
          lco_build_exit(&b[3]), "build the two-writer diamond");
   expect(lco_program_clone(&logical, &physical), "clone the diamond before allocation");
   for (unsigned arm = 1; arm <= 2; ++arm)
      physical.blocks[arm]->instructions[0]->defs[0] = lco_fixed(LCO_REG_VGPR, 4);
   struct lco_instr *copy = physical.blocks[3]->instructions[0];
   struct lco_instr *read = physical.blocks[3]->instructions[1];
   read->srcs[0] = copy->srcs[0] = copy->defs[0] = lco_fixed(LCO_REG_VGPR, 4);
   char error[256] = {0};
   expect(lco_ra_verify_values(&logical, &physical, error, sizeof(error)) == LCO_FAILURE_NONE,
          "both predecessors and the coalesced copy preserve the original value");

   read->gate.value_id = 1;
   expect(lco_ra_verify_values(&logical, &physical, error, sizeof(error)) == LCO_FAILURE_INVALID_IR &&
          strstr(error, "changed gate value id"), "reject a different gate identity at the same PJ2 slot");
   read->gate.value_id = 0;
   read->srcs[0].value_id = 1;
   expect(lco_ra_verify_values(&logical, &physical, error, sizeof(error)) == LCO_FAILURE_INVALID_IR &&
          strstr(error, "changed value id"), "reject a corrupted id even when the word agrees");
   read->srcs[0].value_id = 0;

   /* The interval replay sees the original legal assignment even if a single
    * later source has been changed. */
   struct lco_live_ranges ranges = {0};
   uint32_t assignment[] = {4, 5};
   unsigned overlaps = 0;
   expect(lco_live_ranges_build(&logical, &ranges), "build the independent interval control");
   copy->defs[0] = lco_fixed(LCO_REG_VGPR, 5);
   read->srcs[0] = lco_fixed(LCO_REG_VGPR, 6);
   expect(lco_ra_verify(&physical, error, sizeof(error)) &&
          lco_ra_verify_interference(&logical, &ranges, assignment, ARRAY_SIZE(assignment),
             true, &overlaps, error, sizeof(error)) == LCO_FAILURE_NONE && !overlaps,
          "v6 is legal and the assigned ranges remain disjoint");
   expect(lco_ra_verify_values(&logical, &physical, error, sizeof(error)) == LCO_FAILURE_INVALID_IR &&
          strstr(error, "block 3 instruction 1 source 0 expects t0 in v6"),
          "name the wrong read, expected logical word and actual register");

   read->srcs[0] = lco_fixed(LCO_REG_VGPR, 4);
   physical.blocks[1]->instructions[0]->defs[0] = lco_fixed(LCO_REG_VGPR, 6);
   expect(lco_ra_verify_values(&logical, &physical, error, sizeof(error)) == LCO_FAILURE_INVALID_IR &&
          strstr(error, "writer differs at block 1 instruction 0"),
          "identify the single wrong incoming edge");
   physical.blocks[1]->instructions[0]->defs[0] = read->srcs[0];

   const size_t live = lco_alloc_live_blocks();
   for (size_t nth = 1; ; ++nth) {
      size_t previous = lco_alloc_failure_count();
      lco_alloc_fail_after(nth);
      enum lco_failure_reason failure = lco_ra_verify_values(&logical, &physical, error, sizeof(error));
      lco_alloc_fail_after(0);
      expect(lco_alloc_live_blocks() == live, "release every partial replay table");
      if (lco_alloc_failure_count() == previous) {
         expect(failure == LCO_FAILURE_NONE, "complete the allocation-failure sweep");
         break;
      }
      expect(failure == LCO_FAILURE_OUT_OF_MEMORY, "report the injected replay OOM");
   }
   lco_live_ranges_finish(&ranges);
   lco_program_finish(&physical);
   lco_program_finish(&logical);
}

void
test_ra_verify_mask_and_scc(void)
{
   struct lco_program logical, physical;
   lco_program_init(&logical, MESA_SHADER_COMPUTE);
   struct lco_builder b = lco_builder_init(&logical, lco_program_create_block(&logical));
   const struct lco_index flag = lco_temp(&logical, LCO_REG_SCC);
   const struct lco_index x = lco_fixed(LCO_REG_SGPR, 8);
   const struct lco_index p1 = lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE + 1);
   expect(lco_build_s_mov_b32(&b, p1, x) &&
          lco_build_v_mov_imm_b32(&b, lco_fixed(LCO_REG_VGPR, 2), lco_constant(1)) &&
          lco_build_s_cmp_eq_u32(&b, flag, x, lco_constant(1)) &&
          lco_build_nop(&b) &&
          lco_build_s_select_b32(&b, x, x, lco_constant(2), flag) &&
          lco_build_exit(&b), "build mask and flag reads");
   logical.blocks[0]->instructions[1]->gate = lco_predicate(1);
   expect(lco_program_clone(&logical, &physical), "clone resource replay program");
   struct lco_instr **ins = physical.blocks[0]->instructions;
   ins[2]->defs[0] = ins[4]->srcs[2] = lco_scc();
   char error[192] = {0};
   expect(lco_ra_verify_values(&logical, &physical, error, sizeof(error)) == LCO_FAILURE_NONE, error);
   ins[1]->gate = lco_predicate(0);
   expect(lco_ra_verify_values(&logical, &physical, error, sizeof(error)) == LCO_FAILURE_INVALID_IR &&
          strstr(error, "PJ2"), "reject a different valid mask slot");
   ins[1]->gate = lco_predicate(1);
   struct lco_instr *clobber = logical.blocks[0]->instructions[3];
   clobber->opcode = LCO_OPCODE_S_ADD_U32;
   clobber->num_defs = 1;
   clobber->defs[0] = lco_fixed(LCO_REG_SGPR, 10);
   clobber->num_srcs = 2;
   clobber->srcs[0] = clobber->srcs[1] = x;
   *ins[3] = *clobber;
   expect(lco_ra_verify_values(&logical, &physical, error, sizeof(error)) == LCO_FAILURE_INVALID_IR &&
          strstr(error, "writer differs"), "implicit clobber destroys a logical SCC value");
   lco_program_finish(&physical);
   lco_program_finish(&logical);

   lco_program_init(&logical, MESA_SHADER_COMPUTE);
   b = lco_builder_init(&logical, lco_program_create_block(&logical));
   struct lco_index input = lco_temp(&logical, LCO_REG_VGPR);
   struct lco_index later = lco_temp(&logical, LCO_REG_VGPR);
   expect(lco_build_v_mov_imm_b32(&b, input, lco_constant(11)) &&
          lco_builder_insert_at(&b, 1, LCO_OPCODE_P_PHI_GATE, 0, NULL, 0, NULL) &&
          lco_build_v_mov_imm_b32(&b, later, lco_constant(22)) &&
          lco_build_b(&b, lco_constant(1)), "build a clobber after the phi transfer");
   b = lco_builder_init(&logical, lco_program_create_block(&logical));
   struct lco_index result = lco_temp(&logical, LCO_REG_VGPR);
   expect(lco_builder_insert_at(&b, 0, LCO_OPCODE_P_PHI, 1, &result, 1, &input) &&
          lco_build_exit(&b) && lco_program_clone(&logical, &physical), "clone a prepared edge");
   struct lco_index word = lco_fixed(LCO_REG_VGPR, 3);
   physical.blocks[0]->instructions[0]->defs[0] = physical.blocks[0]->instructions[2]->defs[0] = word;
   physical.blocks[1]->instructions[0]->srcs[0] = word;
   physical.blocks[1]->instructions[0]->defs[0] = lco_fixed(LCO_REG_VGPR, 4);
   expect(lco_ra_verify_values(&logical, &physical, error, sizeof(error)) == LCO_FAILURE_NONE,
          "allow reuse after the prepared edge has read its phi input");
   logical.blocks[1]->instructions[0]->srcs[0] = later;
   expect(lco_ra_verify_values(&logical, &physical, error, sizeof(error)) == LCO_FAILURE_INVALID_IR &&
          strstr(error, "writer differs at block 0 instruction 0"),
          "a definition after the transfer cannot supply the phi input");
   lco_program_finish(&physical);
   lco_program_finish(&logical);
}

/* An identity copy aliases p1 until RD8 updates the carry. Keeping that
 * alias for the update corrupts a later PJ2=1 without changing PJ2 itself. */
void
test_ra_verify_tied_mask(void)
{
   struct lco_program logical, physical;
   lco_program_init(&logical, MESA_SHADER_COMPUTE);
   struct lco_builder b = lco_builder_init(&logical, lco_program_create_block(&logical));
   const struct lco_index p1 = lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE + 1);
   const struct lco_index carry = lco_temp(&logical, LCO_REG_LANE_MASK);
   const struct lco_index home = lco_fixed(LCO_REG_LANE_MASK, 17);
   const struct lco_index v = lco_fixed(LCO_REG_VGPR, 3);
   expect(lco_build_s_mov_b32(&b, p1, lco_fixed(LCO_REG_SGPR, 8)) &&
          lco_build_p_copy(&b, carry, p1) &&
          lco_build_v_addc_u32(&b, v, v, v, carry) &&
          lco_build_v_mov_imm_b32(&b, v, lco_constant(7)) &&
          lco_build_exit(&b), "build a gate independent of the updated carry");
   logical.blocks[0]->instructions[3]->gate = lco_predicate(1);
   expect(lco_program_clone(&logical, &physical), "snapshot the carry chain");
   struct lco_instr **ins = physical.blocks[0]->instructions;
   ins[1]->defs[0] = ins[2]->srcs[2] = home;
   char error[192] = {0};
   expect(lco_ra_verify_values(&logical, &physical, error, sizeof(error)) == LCO_FAILURE_NONE, error);
   ins[2]->srcs[2] = p1;
   expect(lco_ra_verify_values(&logical, &physical, error, sizeof(error)) == LCO_FAILURE_INVALID_IR &&
          strstr(error, "instruction 2 source 2"), "RD8 must read the correct input before it writes");
   ins[1]->defs[0] = p1;
   expect(lco_ra_verify_values(&logical, &physical, error, sizeof(error)) == LCO_FAILURE_INVALID_IR &&
          strstr(error, "instruction 3 source") && strstr(error, "writer differs at block 0 instruction 2"),
          "an intervening RD8 write destroys the gate even when PJ2 is unchanged");
   lco_program_finish(&physical);
   lco_program_finish(&logical);
}

void
test_linear_tuple_subviews(void)
{
   struct lco_program logical, placed;
   lco_program_init(&logical, MESA_SHADER_FRAGMENT);
   struct lco_builder b = lco_builder_init(&logical, lco_program_create_block(&logical));
   struct lco_index words[4];
   struct lco_value view = {.bits = 32, .components = 4, .linear = true,
                            .align = 8, .file = LCO_REG_SGPR};
   for (unsigned i = 0; i < 4; ++i) {
      words[i] = lco_temp(&logical, LCO_REG_SGPR);
      view.temp[i] = words[i].value;
   }
   uint32_t id = lco_program_create_value(&logical, &view);
   expect(id, "record a linear value with a stronger base alignment");
   for (unsigned i = 0; i < 4; ++i)
      words[i].value_id = id;
   struct lco_instr *pair = lco_build_p_parallelcopy_s2(&b, words[0], words[1],
                                                       lco_constant(3), lco_constant(5));
   expect(pair && lco_operand_group_alignment(&logical, pair, true) == 8,
          "the leading pair inherits the base alignment");
   pair->defs[0] = words[2];
   pair->defs[1] = words[3];
   expect(lco_operand_group_alignment(&logical, pair, true) == 2,
          "the upper pair begins two words into the view");
   pair->defs[0] = words[0];
   expect(lco_operand_group_alignment(&logical, pair, true) == 2,
          "a collect of unrelated components only needs the opcode alignment");
   pair->defs[1] = words[1];
   expect(lco_build_exit(&b), "end the tuple program");
   char error[192] = {0};
   expect(lco_program_clone(&logical, &placed), "clone the virtual group");
   unsigned sgprs = 0, vgprs = 0;
   expect(lco_assign_registers(&placed, &sgprs, &vgprs, error, sizeof(error)), error);
   struct lco_instr *result = placed.blocks[0]->instructions[0];
   expect(result->defs[0].value % 8 == 0 &&
          result->defs[1].value == result->defs[0].value + 1,
          "allocate the requested window");
   expect(lco_ra_verify_values(&logical, &placed, error, sizeof(error)) == LCO_FAILURE_NONE, error);
   result->defs[0].value += 2;
   result->defs[1].value += 2;
   expect(lco_ra_verify_values(&logical, &placed, error, sizeof(error)) == LCO_FAILURE_INVALID_IR &&
          strstr(error, "8-aligned"), "replay rejects a consecutive pair at the wrong base");
   lco_program_finish(&placed);
   lco_program_finish(&logical);
}

void
test_flat_cmpswap_tuple(void)
{
   struct lco_program p;
   lco_program_init(&p, MESA_SHADER_COMPUTE);
   struct lco_builder b = lco_builder_init(&p, lco_program_create_block(&p));
   struct lco_index compare = lco_temp(&p, LCO_REG_VGPR);
   struct lco_index replace = lco_temp(&p, LCO_REG_VGPR);
   struct lco_index result = lco_temp(&p, LCO_REG_VGPR);
   expect(lco_build_p_copy(&b, compare, lco_constant(1)) &&
          lco_build_p_copy(&b, replace, lco_constant(2)), "build compare-exchange data");
   struct lco_instr *op = lco_build_atomic_v_flat_cmpswap_b32(
      &b, result, compare, replace, lco_fixed(LCO_REG_VGPR, 4), lco_fixed(LCO_REG_VGPR, 5),
      lco_fixed(LCO_REG_SGPR, 8), lco_fixed(LCO_REG_SGPR, 9));
   expect(op && lco_build_p_copy(&b, lco_fixed(LCO_REG_VGPR, 1), compare) &&
          lco_build_exit(&b), "keep the compare word live across the atomic");
   unsigned sgprs, vgprs;
   char error[192] = {0};
   expect(lco_ra_place_intervals(&p, &sgprs, &vgprs, error, sizeof(error)), error);
   expect(op->defs[0].value == op->srcs[0].value && !(op->srcs[0].value & 1) &&
          op->srcs[1].value == op->srcs[0].value + 1, "tie preserves the aligned pair");
   lco_program_finish(&p);
}

void
test_tuple_copy_affinity(void)
{
   for (unsigned still_live = 0; still_live <= 1; ++still_live) {
      struct lco_program p;
      lco_program_init(&p, MESA_SHADER_FRAGMENT);
      struct lco_builder b = lco_builder_init(&p, lco_program_create_block(&p));
      struct lco_index lo = lco_temp(&p, LCO_REG_SGPR), hi = lco_temp(&p, LCO_REG_SGPR);
      struct lco_index word = lco_temp(&p, LCO_REG_SGPR);
      struct lco_instr *tuple = lco_build_p_parallelcopy_s2(&b, lo, hi, lco_constant(3),
                                                            lco_constant(7));
      struct lco_instr *split = lco_build_p_copy(&b, word, hi);
      struct lco_index sink = lco_fixed(LCO_REG_SGPR, 31);
      expect(tuple && split && lco_build_s_add_i32(&b, sink, word, still_live ? hi : sink) &&
             lco_build_exit(&b), "consume a split word");
      char error[192] = {0};
      unsigned sgprs = 0, vgprs = 0;
      expect(lco_ra_place_intervals(&p, &sgprs, &vgprs, error, sizeof(error)), error);
      expect((split->defs[0].value == tuple->defs[1].value) == !still_live,
             "split reuses the upper register only at its last read");
      lco_program_finish(&p);
   }
}

void
test_scalar_tuple_capacity(void)
{
   enum { FULL, SPLIT, ADJACENT };
   for (unsigned mode = FULL; mode <= ADJACENT; ++mode) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      const struct lco_index sink = lco_fixed(LCO_REG_SGPR, 31);
      for (unsigned s = 0; s < LCO_ABI_ORDINARY_SGPR_COUNT; ++s) {
         if (mode != FULL && (s == 64 || s == (mode == SPLIT ? 66 : 65)))
            continue;
         expect(lco_build_s_add_i32(&b, sink, sink, lco_fixed(LCO_REG_SGPR, s)),
                "reserve the scalar word through a fixed operand");
      }
      struct lco_index lo = lco_temp(&program, LCO_REG_SGPR), hi = lco_temp(&program, LCO_REG_SGPR);
      struct lco_instr *tuple = lco_build_p_parallelcopy_s2(&b, lo, hi, lco_constant(3), lco_constant(7));
      expect(tuple && lco_build_s_add_i32(&b, sink, lo, hi) && lco_build_exit(&b), "consume the scalar pair");
      char error[192] = {0};
      unsigned sgprs = 0, vgprs = 0;
      /* A prior vector refusal can be present on a rewritten spill candidate. */
      program.ra.demand = (struct lco_ra_demand){.valid = true, .reg_class = LCO_REG_VGPR};
      program.failure = LCO_FAILURE_VGPR_EXHAUSTED;
      bool ok = lco_ra_place_intervals(&program, &sgprs, &vgprs, error, sizeof(error));
      if (mode == ADJACENT) {
         expect(ok && !program.ra.demand.valid && program.failure == LCO_FAILURE_NONE &&
                tuple->defs[0].value == 64 && tuple->defs[1].value == 65,
                "the adjacent free pair admits the same request");
      } else {
         const struct lco_ra_demand *d = &program.ra.demand;
         expect(!ok && program.failure == LCO_FAILURE_SGPR_EXHAUSTED &&
                d->valid && d->reg_class == LCO_REG_SGPR && d->request_width == 2 &&
                d->fragmented == (mode == SPLIT) && d->free_slots == (mode == SPLIT ? 2 : 0) &&
                d->largest_run == (mode == SPLIT ? 1 : 0) &&
                (strstr(error, "fragmented") != NULL) == (mode == SPLIT), error);
      }
      lco_program_finish(&program);
   }
}

/* Leave exactly one prospective home. With a descriptor-backed graphics
 * shader, or the CS kernarg and group-ID live-ins, some of those words
 * belong to the launch even when the fixture has no explicit read of them. */
void
test_stage_scalar_windows(void)
{
   static const struct {
      mesa_shader_stage stage;
      unsigned first, words;
      bool fits;
   } cases[] = {
      {MESA_SHADER_VERTEX, 11, 1, false}, {MESA_SHADER_VERTEX, 12, 1, true},
      {MESA_SHADER_FRAGMENT, 6, 2, false}, {MESA_SHADER_FRAGMENT, 8, 2, true},
      {MESA_SHADER_GEOMETRY, 7, 1, false}, {MESA_SHADER_GEOMETRY, 8, 1, true},
      {MESA_SHADER_COMPUTE, 5, 1, true}, {MESA_SHADER_COMPUTE, 6, 2, false},
      {MESA_SHADER_COMPUTE, 8, 2, true}, {MESA_SHADER_COMPUTE, 10, 2, false},
      {MESA_SHADER_COMPUTE, 12, 2, false}, {MESA_SHADER_COMPUTE, 14, 2, true},
      {MESA_SHADER_COMPUTE, 100, 2, true},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct lco_program program;
      lco_program_init(&program, cases[i].stage);
      program.uses_ssbo = true;
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      const struct lco_index sink = lco_fixed(LCO_REG_SGPR, 31);
      const struct lco_index lo = lco_temp(&program, LCO_REG_SGPR);
      struct lco_instr *write;
      if (cases[i].words == 2) {
         struct lco_index hi = lco_temp(&program, LCO_REG_SGPR);
         write = lco_build_p_parallelcopy_s2(&b, lo, hi, lco_constant(3), lco_constant(7));
         expect(lco_build_s_add_i32(&b, sink, lo, hi), "consume the pair");
      } else {
         write = lco_build_s_mov_imm_b32(&b, lo, lco_constant(3));
         expect(lco_build_s_mov_b32(&b, sink, lo), "consume the word");
      }
      expect(write, "build the scalar definition");
      for (unsigned s = 0; s < LCO_ABI_ORDINARY_SGPR_COUNT; ++s) {
         if (s < cases[i].first || s >= cases[i].first + cases[i].words)
            expect(lco_build_s_add_i32(&b, sink, sink, lco_fixed(LCO_REG_SGPR, s)),
                   "keep each other incoming word live");
      }
      expect(lco_build_exit(&b), "finish the stage window fixture");
      char error[192] = {0};
      unsigned sgprs = 0, vgprs = 0;
      const bool ok = lco_assign_registers(&program, &sgprs, &vgprs, error, sizeof(error));
      if (ok != cases[i].fits)
         fprintf(stderr, "stage %u, s%u, width %u: assigned %u, %s\n",
                 cases[i].stage, cases[i].first, cases[i].words, ok, error);
      expect(ok == cases[i].fits, "reserve the live-in window for the current stage");
      if (ok) {
         for (unsigned d = 0; d < cases[i].words; ++d)
            expect(write->defs[d].kind == LCO_INDEX_FIXED && write->defs[d].value == cases[i].first + d,
                   "assign the exact free words");
      } else {
         expect(program.failure == LCO_FAILURE_SGPR_EXHAUSTED, error);
      }
      lco_program_finish(&program);
   }
}
