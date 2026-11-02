/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* ra selection tests, moved out of test_lco.c (F-CLN-11). */

#include "lco_alloc.h"
#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_compiler.h"
#include "lco_gather.h"
#include "lco_isel.h"
#include "lco_liveness.h"
#include "lco_nir_internal.h"
#include "lco_pack.h"
#include "lco_passes.h"
#include "lco_streamout.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lco_test_util.h"
#include "lco_test_shared.h"

/* Scalar interpreter for the subset the phi-web fixtures use (defined below).
 * The type and the entry point are declared here so fixtures that appear
 * before the interpreter can run it too. */
struct interp_state {
   int32_t value[256];
   bool defined[256];
};

static bool interp_run(const struct lco_program *program,
                       struct interp_state *state, uint32_t out_temp,
                       int32_t *result);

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
          "copy pseudos lower to moves");
   /* Four vector registers: the two copies, the register the copy's source ends
    * up in (it stays live because the copy's destination is read) and the
    * vector op's destination.  What this asserts is that the vector file is
    * counted on its own: nothing here needs a scalar register. */
   expect(binary.info.num_vgprs == 4 && binary.info.num_sgprs == 0,
          "register files allocated independently");
   /* Compilation rebuilds the instruction list, so the pointer the builder
    * returned is stale by now (it used to be read anyway and only looked right
    * because the freed bytes still held the old value).  Check the surviving
    * move instead: the two copies coalesce into one, and its destination is an
    * allocated register rather than the temporary the builder created. */
   unsigned moves = 0;
   bool allocated = false;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *in = block->instructions[i];
      if (in->opcode != LCO_OPCODE_V_MOV_B32)
         continue;
      ++moves;
      if (in->num_defs == 1 && in->defs[0].kind == LCO_INDEX_FIXED)
         allocated = true;
   }
   expect(moves == 1 && allocated, "the copy temporary is allocated");

   lco_binary_finish(&binary);
   lco_program_finish(&program);
}

/* A redefinition inside one arm is safe when the value is dead at the merge;
 * the same shape with a merge use is a phi web and must stay rejected. */
static void
build_branch_redefinition(struct lco_program *program, bool use_at_merge,
                          struct lco_instr **first_def,
                          struct lco_instr **second_def)
{
   struct lco_block *b0 = lco_program_create_block(program);
   struct lco_block *b1 = lco_program_create_block(program);
   struct lco_block *b2 = lco_program_create_block(program);
   struct lco_block *b3 = lco_program_create_block(program);
   expect(b0 && b1 && b2 && b3, "create the branch redefinition blocks");
   struct lco_builder builder0 = lco_builder_init(program, b0);
   const struct lco_index value = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index mask = lco_temp(program, LCO_REG_LANE_MASK);
   struct lco_instr *def0 =
      lco_build_v_mov_b32(&builder0, value, lco_fixed(LCO_REG_VGPR, 0));
   expect(def0 && lco_build_v_cmp_eq_u32(&builder0, mask,
                                    lco_fixed(LCO_REG_VGPR, 0),
                                    lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_build_cb(&builder0, mask, lco_constant(2)),
          "build the divergent entry");
   struct lco_builder builder1 = lco_builder_init(program, b1);
   const struct lco_index sink = lco_temp(program, LCO_REG_VGPR);
   struct lco_instr *def1 =
      lco_build_v_mov_b32(&builder1, value, lco_fixed(LCO_REG_VGPR, 2));
   expect(def1 && lco_build_v_mov_b32(&builder1, sink, value) &&
             lco_build_b(&builder1, lco_constant(3)),
          "build the then arm redefinition");
   struct lco_builder builder2 = lco_builder_init(program, b2);
   expect(lco_build_b(&builder2, lco_constant(3)), "build the else arm");
   struct lco_builder builder3 = lco_builder_init(program, b3);
   if (use_at_merge)
      expect(lco_build_v_mov_b32(&builder3, lco_temp(program, LCO_REG_VGPR),
                                 value),
             "use the value at the merge");
   expect(lco_build_exit(&builder3), "terminate the merge");
   if (first_def)
      *first_def = def0;
   if (second_def)
      *second_def = def1;
}

void
test_ra_branch_local_redefinition(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   build_branch_redefinition(&program, false, NULL, NULL);
   char error[160];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "a branch-local redefinition is accepted");
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                               sizeof(error)),
          "the branch-local redefinition allocates");
   expect(lco_validate_program(&program, true, error, sizeof(error)),
          "the branch-local redefinition validates after RA");
   lco_program_finish(&program);
}

/* The standard phi-web: the value is defined in both arms and read at the
 * merge.  Both definitions must receive one physical register. */
/* Loop-carried de-SSA value: the header reads the previous iteration's
 * value, then redefines it.  One held register serves both definitions. */
void
test_ra_loop_carried_redefinition(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *b0 = lco_program_create_block(&program);
   struct lco_block *b1 = lco_program_create_block(&program);
   expect(b0 && b1, "create the loop-carried blocks");
   struct lco_builder builder0 = lco_builder_init(&program, b0);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *def0 =
      lco_build_v_mov_b32(&builder0, value, lco_fixed(LCO_REG_VGPR, 0));
   expect(def0 && lco_build_b(&builder0, lco_constant(1)),
          "build the loop preheader");
   struct lco_builder builder1 = lco_builder_init(&program, b1);
   struct lco_instr *def1 =
      lco_build_v_mov_b32(&builder1, value, lco_fixed(LCO_REG_VGPR, 1));
   expect(lco_build_v_mov_b32(&builder1,
                              lco_temp(&program, LCO_REG_VGPR), value) &&
             def1 && lco_build_b(&builder1, lco_constant(1)),
          "read then redefine in the loop header");
   char error[160];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "the loop-carried redefinition is accepted");
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                               sizeof(error)),
          "the loop-carried redefinition allocates");
   expect(lco_validate_program(&program, true, error, sizeof(error)),
          "the loop-carried redefinition validates after RA");
   expect(def0->defs[0].kind == LCO_INDEX_FIXED &&
             def1->defs[0].kind == LCO_INDEX_FIXED &&
             def0->defs[0].value == def1->defs[0].value,
          "the loop-carried value keeps one physical register");
   lco_program_finish(&program);
}
void
test_ra_copy_and_ordinary_definition(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   setenv("LCO_ALLOW_MIXED_DEFS", "1", 1);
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
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "copy plus ordinary definition is accepted");
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                               sizeof(error)),
          "copy plus ordinary definition allocates");
   expect(lco_validate_program(&program, true, error, sizeof(error)),
          "copy plus ordinary definition validates after RA");
   expect(def0->defs[0].kind == LCO_INDEX_FIXED &&
             copy->defs[0].kind == LCO_INDEX_FIXED &&
             def0->defs[0].value == copy->defs[0].value,
          "the copy writes the ordinary definition register");
   unsetenv("LCO_ALLOW_MIXED_DEFS");
   lco_program_finish(&program);
}
void
test_ra_three_definitions(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *b0 = lco_program_create_block(&program);
   struct lco_block *b1 = lco_program_create_block(&program);
   struct lco_block *b2 = lco_program_create_block(&program);
   struct lco_block *b3 = lco_program_create_block(&program);
   expect(b0 && b1 && b2 && b3, "create the three-definition blocks");
   struct lco_builder builder0 = lco_builder_init(&program, b0);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_instr *def0 =
      lco_build_v_mov_b32(&builder0, value, lco_fixed(LCO_REG_VGPR, 0));
   expect(def0 &&
             lco_build_v_cmp_eq_u32(&builder0, mask,
                                    lco_fixed(LCO_REG_VGPR, 0),
                                    lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_build_cb(&builder0, mask, lco_constant(2)),
          "build the three-definition entry");
   struct lco_builder builder1 = lco_builder_init(&program, b1);
   struct lco_instr *def1 =
      lco_build_v_mov_b32(&builder1, value, lco_fixed(LCO_REG_VGPR, 2));
   expect(def1 && lco_build_b(&builder1, lco_constant(3)),
          "build the then definition");
   struct lco_builder builder2 = lco_builder_init(&program, b2);
   struct lco_instr *def2 =
      lco_build_v_mov_b32(&builder2, value, lco_fixed(LCO_REG_VGPR, 3));
   expect(def2 && lco_build_b(&builder2, lco_constant(3)),
          "build the else definition");
   struct lco_builder builder3 = lco_builder_init(&program, b3);
   expect(lco_build_v_mov_b32(&builder3,
                              lco_temp(&program, LCO_REG_VGPR), value) &&
             lco_build_exit(&builder3),
          "read the three-definition value");
   char error[160];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "three definitions are accepted");
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                               sizeof(error)),
          "three definitions allocate");
   expect(lco_validate_program(&program, true, error, sizeof(error)),
          "three definitions validate after RA");
   expect(def0->defs[0].kind == LCO_INDEX_FIXED &&
             def1->defs[0].kind == LCO_INDEX_FIXED &&
             def2->defs[0].kind == LCO_INDEX_FIXED &&
             def0->defs[0].value == def1->defs[0].value &&
             def1->defs[0].value == def2->defs[0].value,
          "all three definitions write one physical register");
   lco_program_finish(&program);
}
void
test_ra_phi_web_both_arms(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *b0 = lco_program_create_block(&program);
   struct lco_block *b1 = lco_program_create_block(&program);
   struct lco_block *b2 = lco_program_create_block(&program);
   struct lco_block *b3 = lco_program_create_block(&program);
   expect(b0 && b1 && b2 && b3, "create the phi-web blocks");
   struct lco_builder builder0 = lco_builder_init(&program, b0);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
   expect(lco_build_v_cmp_eq_u32(&builder0, mask,
                                 lco_fixed(LCO_REG_VGPR, 0),
                                 lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_build_cb(&builder0, mask, lco_constant(2)),
          "build the phi-web dispatch");
   struct lco_builder builder1 = lco_builder_init(&program, b1);
   struct lco_instr *def0 =
      lco_build_v_mov_b32(&builder1, value, lco_fixed(LCO_REG_VGPR, 2));
   expect(def0 && lco_build_b(&builder1, lco_constant(3)),
          "build the then definition");
   struct lco_builder builder2 = lco_builder_init(&program, b2);
   struct lco_instr *def1 =
      lco_build_v_mov_b32(&builder2, value, lco_fixed(LCO_REG_VGPR, 3));
   expect(def1 && lco_build_b(&builder2, lco_constant(3)),
          "build the else definition");
   struct lco_builder builder3 = lco_builder_init(&program, b3);
   expect(lco_build_v_mov_b32(&builder3,
                              lco_temp(&program, LCO_REG_VGPR), value) &&
             lco_build_exit(&builder3),
          "read the phi-web value at the merge");
   char error[160];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "the both-arms phi web is accepted");
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                               sizeof(error)),
          "the both-arms phi web allocates");
   expect(lco_validate_program(&program, true, error, sizeof(error)),
          "the both-arms phi web validates after RA");
   expect(def0->defs[0].kind == LCO_INDEX_FIXED &&
             def1->defs[0].kind == LCO_INDEX_FIXED &&
             def0->defs[0].value == def1->defs[0].value,
          "both arms write the same physical register");
   lco_program_finish(&program);
}
void
test_ra_redefinition_merge_use(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_instr *def0 = NULL, *def1 = NULL;
   build_branch_redefinition(&program, true, &def0, &def1);
   char error[160];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "a merge-use redefinition is accepted as a phi web");
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                               sizeof(error)),
          "the merge-use redefinition coalesces to one register");
   expect(lco_validate_program(&program, true, error, sizeof(error)),
          "the merge-use phi web validates after RA");
   expect(def0 && def1 && def0->defs[0].kind == LCO_INDEX_FIXED &&
             def1->defs[0].kind == LCO_INDEX_FIXED &&
             def0->defs[0].value == def1->defs[0].value,
          "both merge definitions write the same physical register");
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
test_ra_sequential_redefinition(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *b0 = lco_program_create_block(&program);
   expect(b0 != NULL, "create the first redefinition block");
   struct lco_builder builder0 = lco_builder_init(&program, b0);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index sink0 = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *def0 =
      lco_build_v_mov_b32(&builder0, value, lco_fixed(LCO_REG_VGPR, 0));
   struct lco_instr *use0 =
      lco_build_v_mov_b32(&builder0, sink0, value);
   expect(def0 && use0 && lco_build_b(&builder0, lco_constant(1)),
          "build the first lifetime");

   struct lco_block *b1 = lco_program_create_block(&program);
   expect(b1 != NULL, "create the second redefinition block");
   struct lco_builder builder1 = lco_builder_init(&program, b1);
   const struct lco_index sink1 = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *def1 =
      lco_build_v_mov_b32(&builder1, value, lco_fixed(LCO_REG_VGPR, 1));
   struct lco_instr *use1 =
      lco_build_v_mov_b32(&builder1, sink1, value);
   expect(def1 && use1 && lco_build_exit(&builder1),
          "build the second lifetime");

   char error[160];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "the validated redefinition is accepted");
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                               sizeof(error)),
          "the allocator releases the first lifetime at the redefinition");
   expect(lco_validate_program(&program, true, error, sizeof(error)),
          "the redefined IR validates after RA");
   expect(def0->defs[0].kind == LCO_INDEX_FIXED &&
             def1->defs[0].kind == LCO_INDEX_FIXED,
          "both lifetimes receive physical registers");
   lco_program_finish(&program);
}
void
test_ra_preassign_simple_values(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create preassign block");
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index a = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index b = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *a_copy =
      lco_build_v_mov_b32(&builder, a, lco_fixed(LCO_REG_VGPR, 0));
   struct lco_instr *b_copy =
      lco_build_v_mov_b32(&builder, b, a);
   expect(a_copy && b_copy &&
             lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 2), b) &&
             lco_build_exit(&builder),
          "build the preassign fixture");

   char error[160];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate the preassign fixture");
   setenv("LCO_RA_PREASSIGN", "1", 1);
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                               sizeof(error)),
          "allocate with interval preassignment");
   unsetenv("LCO_RA_PREASSIGN");
   expect(lco_validate_program(&program, true, error, sizeof(error)),
          "preassigned IR validates");
   expect(a_copy->defs[0].kind == LCO_INDEX_FIXED &&
             b_copy->defs[0].kind == LCO_INDEX_FIXED,
          "the simple values receive their interval registers");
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
   struct lco_instr *first_copy =
      append_copy(&builder, first, lco_fixed(LCO_REG_VGPR, 0));
   struct lco_instr *second_copy = append_copy(&builder, second, first);
   struct lco_instr *third_copy =
      append_copy(&builder, third, lco_constant(9));
   append_copy(&builder, lco_fixed(LCO_REG_VGPR, 4), third);
   append_copy(&builder, lco_fixed(LCO_REG_VGPR, 5), second);
   struct lco_index scalar_first = lco_temp(&program, LCO_REG_SGPR);
   struct lco_index scalar_second = lco_temp(&program, LCO_REG_SGPR);
   struct lco_instr *scalar_first_copy =
      append_copy(&builder, scalar_first, lco_constant(4));
   struct lco_instr *scalar_second_copy =
      append_copy(&builder, scalar_second, scalar_first);
   append_copy(&builder, lco_fixed(LCO_REG_SGPR, 2), scalar_second);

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
   expect(num_vgprs == 6 && num_sgprs == 3,
          "register files have independent resource high-water marks");
   expect(first_copy->defs[0].value == 1 &&
             second_copy->defs[0].value == 2 &&
             third_copy->defs[0].value == 1,
          "dead VGPR is reused after late source kill");
   expect(scalar_first_copy->defs[0].value == 0 &&
             scalar_second_copy->defs[0].value == 1,
          "SGPR allocation is independent from fixed VGPRs");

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
             def->defs[0].value == 8,
          "the SSBO-only shader keeps s4-s7 for the constant root");

   lco_program_finish(&program);
}

void
test_ra_many_dead_carry_masks(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create dead carry pressure block");
   struct lco_builder builder = lco_builder_init(&program, block);

   for (unsigned i = 0; i < 96; ++i) {
      const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
      const struct lco_index carry =
         lco_temp(&program, LCO_REG_LANE_MASK);
      expect(lco_build_v_add_i32(
                &builder, value, carry, lco_fixed(LCO_REG_VGPR, 0),
                lco_fixed(LCO_REG_VGPR, 1)),
             "append integer add with an unused carry result");
   }

   char error[160];
   const size_t instruction_count = block->instruction_count;
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate many dead carry definitions");
   expect(lco_spill_lane_masks(&program, error, sizeof(error)),
          "dead carries do not manufacture lane-mask spill pressure");
   expect(block->instruction_count == instruction_count,
          "dead carries need no spill save or reload instructions");

   unsigned num_sgprs = 0;
   unsigned num_vgprs = 0;
   expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                               sizeof(error)),
          "allocate more than 64 dead carry definitions");
   expect(num_sgprs == 0 && num_vgprs == 3,
          "dead carry and vector results release at each definition point");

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
   expect(binary.completed_stage == LCO_COMPILE_STAGE_RA &&
             strstr(binary.error, "exceeds the LG200 register file") != NULL,
          "fixed register overflow is attributed to RA");

   lco_binary_finish(&binary);
   lco_program_finish(&program);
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
                                   sizeof(error)) &&
             strstr(error, "SGPR register 102") != NULL,
          "RA rejects s102 as a non-ordinary SGPR selector");
   lco_program_finish(&program);

   lco_program_init(&program, MESA_SHADER_VERTEX);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create VGPR bound rejection block");
   builder = lco_builder_init(&program, block);
   append_copy(&builder, lco_fixed(LCO_REG_VGPR, 256), lco_constant(0));
   expect(lco_validate_program(&program, false, error, sizeof(error)) &&
             !lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                   sizeof(error)) &&
             strstr(error, "VGPR register 256") != NULL,
          "RA rejects v256 outside the visible VGPR file");
   lco_program_finish(&program);
}

/* A2: the allocator used to pin any temporary whose FIRST definition block is
 * not dominated by the loop header, even when a later definition in the use
 * block already provides the value on that path.  The lane-mask spill pass
 * creates exactly that shape: it saves a mask right after each definition, and
 * the save inside the loop then keeps the original mask pinned for the whole
 * program, starving the four-slot file.
 *
 * This fixture has one lane mask M defined outside the loop and again inside
 * it, a use of M after the local definition, and four further live masks at
 * one point.  Without the local-definition rule M is pinned, the fifth live
 * mask overflows the four-register file, and allocation fails. */
void
test_ra_local_definition_does_not_pin(void)
{
   char error[160];
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *outside = lco_program_create_block(&program);
   struct lco_block *loop = lco_program_create_block(&program);
   struct lco_block *latch = lco_program_create_block(&program);
   expect(outside && loop && latch, "create the loop-pin fixture blocks");

   const struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_builder builder = lco_builder_init(&program, outside);
   expect(lco_build_p_copy(&builder, mask,
                           lco_fixed(LCO_REG_LANE_MASK, 0x7c)),
          "define the mask outside the loop");
   expect(lco_build_b(&builder, lco_constant(1)), "enter the loop body");

   builder = lco_builder_init(&program, loop);
   expect(lco_build_p_copy(&builder, mask,
                           lco_fixed(LCO_REG_LANE_MASK, 0x7c)),
          "redefine the mask inside the loop");
   expect(lco_build_s_and_b32(&builder, lco_temp(&program, LCO_REG_SGPR),
                              mask, mask),
          "use the mask after its local definition");

   struct lco_index live[4];
   for (unsigned i = 0; i < 4; ++i) {
      live[i] = lco_temp(&program, LCO_REG_LANE_MASK);
      expect(lco_build_v_add_i32(&builder, lco_temp(&program, LCO_REG_VGPR),
                                 live[i], lco_fixed(LCO_REG_VGPR, 0),
                                 lco_fixed(LCO_REG_VGPR, 1)),
             "define a live mask under pressure");
   }
   expect(lco_build_s_and_b32(&builder, lco_temp(&program, LCO_REG_SGPR),
                              live[0], live[1]),
          "consume two live masks");
   expect(lco_build_s_and_b32(&builder, lco_temp(&program, LCO_REG_SGPR),
                              live[2], live[3]),
          "consume the other two live masks");
   expect(lco_build_b(&builder, lco_constant(2)), "leave the loop body");

   builder = lco_builder_init(&program, latch);
   expect(lco_build_b(&builder, lco_constant(1)), "close the back edge");

   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate the loop-pin fixture");
   unsigned num_sgprs = 0;
   unsigned num_vgprs = 0;
   expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                               sizeof(error)),
          "a mask redefined in the use block is not pinned");
   lco_program_finish(&program);
}

/* P2-2: a loop-carried value is live from its definition to the *exit* of
 * the loop that carries it, but the allocator used to mark it pinned for the
 * whole program: every release site tests !pinned[temp], so one carried value
 * per loop accumulates until the file is exhausted.  This fixture is 300
 * sequential loops, each carrying one VGPR defined before its own loop and
 * read in the body.  Pin-forever holds all 300 at once against the 256-slot
 * file and fails; an interval that ends at the loop exit keeps one per loop
 * and succeeds. */
void
test_ra_loop_carried_pin_interval(void)
{
   enum { LOOPS = 300 };
   char error[160];
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);

   struct lco_block *entry = lco_program_create_block(&program);
   expect(entry != NULL, "create the loop-pin interval entry block");
   const struct lco_index cond = lco_temp(&program, LCO_REG_SGPR);
   struct lco_builder builder = lco_builder_init(&program, entry);
   expect(lco_build_s_mov_imm_b32(&builder, cond, lco_constant(1)) &&
             lco_build_b(&builder, lco_constant(1)),
          "define the loop condition and enter the first loop");

   for (unsigned l = 0; l < LOOPS; ++l) {
      const uint32_t pre = 1 + 4 * l;
      const uint32_t header = pre + 1;
      const uint32_t latch = pre + 3;
      struct lco_block *pre_block = lco_program_create_block(&program);
      struct lco_block *header_block = lco_program_create_block(&program);
      struct lco_block *exit_block = lco_program_create_block(&program);
      struct lco_block *latch_block = lco_program_create_block(&program);
      expect(pre_block && header_block && exit_block && latch_block,
             "create the loop-pin interval blocks");

      const struct lco_index carried = lco_temp(&program, LCO_REG_VGPR);
      builder = lco_builder_init(&program, pre_block);
      expect(lco_build_v_mov_b32(&builder, carried,
                                 lco_fixed(LCO_REG_VGPR, 0)) &&
                lco_build_b(&builder, lco_constant(header)),
             "define the loop-carried value before the loop");

      builder = lco_builder_init(&program, header_block);
      expect(lco_build_v_mov_b32(&builder, lco_fixed(LCO_REG_VGPR, 1),
                                 carried) &&
                lco_build_cb(&builder, cond, lco_constant(latch)),
             "read the loop-carried value and branch to the latch");

      builder = lco_builder_init(&program, exit_block);
      expect(lco_build_b(&builder,
                         lco_constant(l + 1 < LOOPS ? 1 + 4 * (l + 1)
                                                    : 1 + 4 * LOOPS)),
             "leave the loop");

      builder = lco_builder_init(&program, latch_block);
      expect(lco_build_b(&builder, lco_constant(header)),
             "close the loop back edge");
   }

   struct lco_block *last = lco_program_create_block(&program);
   expect(last != NULL, "create the loop-pin interval exit block");
   builder = lco_builder_init(&program, last);
   expect(lco_build_exit(&builder), "terminate the loop-pin interval program");

   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate the loop-pin interval program");
   unsigned num_sgprs = 0;
   unsigned num_vgprs = 0;
   const bool allocated = lco_assign_registers(&program, &num_sgprs, &num_vgprs,
                                                error, sizeof(error));
   if (!allocated)
      fprintf(stderr, "pin fixture RA error: %s\n", error);
   expect(allocated,
          "a sequential loop nest releases its loop-carried values at the exit");
   /* Two fixed VGPRs (v0/v1) plus one allocated slot; 300 sequential loops do
    * not grow this number.  Pin-forever needed one slot per loop. */
   expect(num_vgprs <= 3, "the loop-carried pin interval is one loop wide");
   lco_program_finish(&program);
}

/* A spilled lane mask may have definitions on more than one predecessor path.
 * The scalar save inserted after each definition is the only real consumer of
 * that definition; retaining one SSA assignment across all saves makes the
 * linear allocator hold a lane-mask slot until the last predecessor, even
 * though every later shader use reloads the scalar value. */
void
test_spilled_multidef_lane_mask_releases_per_definition(void)
{
   char error[160];
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_block *body = lco_program_create_block(&program);
   struct lco_block *exit = lco_program_create_block(&program);
   expect(entry && body && exit, "create the multi-definition spill fixture");

   struct lco_index shared[3];
   for (unsigned i = 0; i < ARRAY_SIZE(shared); ++i)
      shared[i] = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_builder builder = lco_builder_init(&program, entry);
   for (unsigned i = 0; i < ARRAY_SIZE(shared); ++i)
      expect(lco_build_p_copy(&builder, shared[i],
                              lco_fixed(LCO_REG_LANE_MASK, 0x7c)),
             "define a shared mask on the entry path");
   expect(lco_build_b(&builder, lco_constant(1)),
          "branch to the second definition path");

   builder = lco_builder_init(&program, body);
   struct lco_index pressure[4];
   for (unsigned i = 0; i < ARRAY_SIZE(pressure); ++i) {
      pressure[i] = lco_temp(&program, LCO_REG_LANE_MASK);
      expect(lco_build_p_copy(&builder, pressure[i],
                              lco_fixed(LCO_REG_LANE_MASK, 0x7c)),
             "define a live pressure mask");
   }
   for (unsigned i = 0; i < ARRAY_SIZE(pressure); ++i)
      expect(lco_build_s_and_b32(&builder, lco_temp(&program, LCO_REG_SGPR),
                                 pressure[i], pressure[i]),
             "consume a pressure mask");
   for (unsigned i = 0; i < ARRAY_SIZE(shared); ++i) {
      expect(lco_build_p_copy(&builder, shared[i],
                              lco_fixed(LCO_REG_LANE_MASK, 0x7c)),
             "redefine a shared mask after the pressure cluster");
      expect(lco_build_s_and_b32(&builder, lco_temp(&program, LCO_REG_SGPR),
                                 shared[i], shared[i]),
             "consume a multi-definition mask after the pressure cluster");
   }
   expect(lco_build_b(&builder, lco_constant(2)),
          "leave the multi-definition spill fixture");

   builder = lco_builder_init(&program, exit);
   expect(lco_build_exit(&builder), "terminate the multi-definition fixture");

   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate the multi-definition spill fixture");
   size_t instructions_before_spill = 0;
   for (size_t b = 0; b < program.block_count; ++b)
      instructions_before_spill += program.blocks[b]->instruction_count;
   expect(lco_spill_lane_masks(&program, error, sizeof(error)),
          "spill the multi-definition lane mask");
   size_t instructions_after_spill = 0;
   for (size_t b = 0; b < program.block_count; ++b)
      instructions_after_spill += program.blocks[b]->instruction_count;
   expect(instructions_after_spill > instructions_before_spill,
          "the fixture actually inserts lane-mask save/reload instructions");
   for (unsigned i = 0; i < ARRAY_SIZE(shared); ++i)
      expect(entry->instructions[i]->defs[0].value != shared[i].value,
             "each entry definition gets a short-lived lane-mask carrier");
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate the renamed spill fixture");

   unsigned num_sgprs = 0;
   unsigned num_vgprs = 0;
   expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                               sizeof(error)),
          "allocate the renamed multi-definition spill fixture");
   expect(lco_validate_program(&program, true, error, sizeof(error)),
          "validate allocated multi-definition spill fixture");
   lco_program_finish(&program);
}

void
test_spill_slot_reuse_across_block_edges(void)
{
   char error[160];

   /* Two pressure clusters inside one block: the second cluster's masks are
    * layout-disjoint from the first cluster's, so the pass hands them the
    * first cluster's slots instead of spending a fresh scalar on each. */
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the single-block spill fixture");
   append_mask_pressure_cluster(&program, block);
   append_mask_pressure_cluster(&program, block);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_exit(&builder), "terminate the single-block fixture");
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate the single-block spill fixture");
   expect(lco_spill_lane_masks(&program, error, sizeof(error)),
          "spill the single-block fixture");
   const struct lco_spill_slot_stats one_block = count_spill_slots(&program);
   expect(one_block.saves > 0 && one_block.slots < one_block.saves,
          "layout-disjoint spans in one block share spill slots");
   lco_program_finish(&program);

   /* The identical clusters split across two blocks: the second mask's span
    * reaches across the block edge, so layout order is no longer an execution
    * order and every save takes its own slot. */
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *first = lco_program_create_block(&program);
   struct lco_block *second = lco_program_create_block(&program);
   expect(first != NULL && second != NULL, "create the two-block spill fixture");
   append_mask_pressure_cluster(&program, first);
   builder = lco_builder_init(&program, first);
   expect(lco_build_b(&builder, lco_constant(1)),
          "branch from the first to the second block");
   append_mask_pressure_cluster(&program, second);
   builder = lco_builder_init(&program, second);
   expect(lco_build_exit(&builder), "terminate the two-block fixture");
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate the two-block spill fixture");
   expect(lco_spill_lane_masks(&program, error, sizeof(error)),
          "spill the two-block fixture");
   const struct lco_spill_slot_stats two_blocks = count_spill_slots(&program);
   expect(two_blocks.saves == one_block.saves &&
             two_blocks.slots == two_blocks.saves,
          "a span across a block edge keeps its own spill slot");
   lco_program_finish(&program);
}

void
test_lane_mask_hazard_opcode_model(void)
{
   expect(hazard_saves_for(HAZARD_ALU) == 0,
          "an ALU instruction needs no lane-mask round trip");
   expect(hazard_saves_for(HAZARD_LOAD_BUFF) == 1,
          "a buffer load between a mask and its use forces a round trip");
   expect(hazard_saves_for(HAZARD_STORE_BUFF) == 1,
          "a buffer store between a mask and its use forces a round trip");
   expect(hazard_saves_for(HAZARD_LOAD_BUFF_U16) == 1,
          "the whole buffer-load family is in the clobber model, not just b32");
   expect(hazard_saves_for(HAZARD_LOAD_BUFF_B128) == 1,
          "a 128-bit buffer load forces the round trip as well");
   expect(hazard_saves_for(HAZARD_STORE_BUFF_B16) == 1,
          "the whole buffer-store family is in the clobber model");
   expect(hazard_saves_for(HAZARD_STORE_BUFF_B128) == 1,
          "a 128-bit buffer store forces the round trip as well");
   expect(hazard_saves_for(HAZARD_LOAD_FLAT) == 0,
          "a flat load is outside the reviewed clobber model (A2 widens this)");
   expect(hazard_saves_for(HAZARD_LOAD_FLAT_B128) == 0,
          "a 128-bit flat load is outside the reviewed clobber model too");
   expect(hazard_saves_for(HAZARD_STORE_FLAT) == 0,
          "a flat store is outside the reviewed clobber model");
   /* The flat family is the A2 gap and LOONG_MASK_HAZARD_FLAT=1 is the switch
    * that admits it, so both directions are pinned like the sampler one. */
   setenv("LOONG_MASK_HAZARD_FLAT", "1", 1);
   expect(hazard_saves_for(HAZARD_LOAD_FLAT) == 1,
          "LOONG_MASK_HAZARD_FLAT=1 admits the flat load family");
   expect(hazard_saves_for(HAZARD_LOAD_FLAT_B128) == 1,
          "the admitted flat family covers the wide loads too");
   expect(hazard_saves_for(HAZARD_STORE_FLAT) == 1,
          "the admitted flat family covers the stores too");
   unsetenv("LOONG_MASK_HAZARD_FLAT");
   /* The sampler exception is a deliberate narrowing (the wider rule doubled
    * DXSDK HDRCubeMap's submissions); LOONG_MASK_HAZARD_SAMPLES=1 restores it,
    * so pin both directions. */
   expect(hazard_saves_for(HAZARD_SAMP) == 0,
          "a sampler instruction is outside the default clobber model");
   setenv("LOONG_MASK_HAZARD_SAMPLES", "1", 1);
   expect(hazard_saves_for(HAZARD_SAMP) == 1,
          "LOONG_MASK_HAZARD_SAMPLES=1 puts samplers back in the model");
   unsetenv("LOONG_MASK_HAZARD_SAMPLES");
}

void
test_lane_mask_hazard_across_blocks(void)
{
   struct lco_program program;
   char error[160];

   /* The graphics stages keep the buffer class: the rule was established on a
    * vertex shader and HDRCubeMap submits better with it. */
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   build_lane_mask_hazard_across_blocks(&program);
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate the cross-block hazard fixture");
   expect(lco_spill_lane_masks(&program, error, sizeof(error)),
          "spill the cross-block hazard fixture");
   expect(count_mask_saves(&program) == 1,
          "a graphics buffer load between blocks forces a lane-mask round trip");
   lco_program_finish(&program);

   /* Compute deliberately skips the buffer class (see
    * lco_program_clobbers_lane_masks): no compute shape has been shown to
    * lose a mask across a buffer access, and the saves it would force are what
    * pushed subgroupor_bvec3 past the spill-slot budget. */
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   build_lane_mask_hazard_across_blocks(&program);
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate the compute cross-block hazard fixture");
   expect(lco_spill_lane_masks(&program, error, sizeof(error)),
          "spill the compute cross-block hazard fixture");
   expect(count_mask_saves(&program) == 0,
          "compute keeps a lane mask live across a buffer load");
   lco_program_finish(&program);
}

/* A2: an immediate defined before a loop and used inside it otherwise holds a
 * vector register for the whole loop (the allocator pins it).  The
 * rematerialization pass re-issues the move at each such use, which makes the
 * original definition dead.  Measured need: the geometry shader of
 * dEQP-VK.geometry.layered.3d.64_64_8.render_to_all pinned 244 vectors, all
 * moves, and could not compile. */
void
test_rematerialize_loop_constant(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_block *body = lco_program_create_block(&program);
   expect(entry != NULL && body != NULL, "create the loop constant blocks");

   struct lco_builder builder = lco_builder_init(&program, entry);
   const struct lco_index constant = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_imm_b32(&builder, constant, lco_constant(0x3f800000)) &&
             lco_build_b(&builder, lco_constant(1)),
          "define the constant before the loop and branch into it");

   builder = lco_builder_init(&program, body);
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mul_f32(&builder, sink, constant,
                              lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_build_b(&builder, lco_constant(1)),
          "use the constant inside the loop and branch back");
   const unsigned before = program.next_temp;

   expect(lco_rematerialize_loop_constants(&program),
          "rematerialize the loop constant");
   expect(program.next_temp == before + 1,
          "the in-loop use got a fresh temporary");
   expect(body->instruction_count == 3 &&
             body->instructions[0]->opcode == LCO_OPCODE_V_MOV_IMM_B32,
          "the refill move sits in front of the use");
   const struct lco_index refill = body->instructions[0]->defs[0];
   expect(refill.kind == LCO_INDEX_TEMP && refill.value == before &&
             body->instructions[1]->srcs[0].value == before &&
             body->instructions[1]->srcs[0].kind == LCO_INDEX_TEMP,
          "the multiply reads the fresh temporary, not the pinned constant");
   char error[160];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "the rematerialized program validates");
   lco_program_finish(&program);

   /* Boundary: only the immediate form is rewritten.  Re-issuing a
    * scalar-source move at the sink needs the scalar to still hold the same
    * value there, and the static rule cannot prove that for the geometry
    * emitter: a variant that accepted any single-definition scalar made
    * dEQP-VK.geometry.layered.3d.64_64_8.render_to_all render incorrectly
    * (Pass -> "Rendered images are incorrect"), so the scalar form stays
    * unhandled until the liveness is worked out. */
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   entry = lco_program_create_block(&program);
   body = lco_program_create_block(&program);
   expect(entry != NULL && body != NULL, "create the scalar boundary blocks");
   builder = lco_builder_init(&program, entry);
   const struct lco_index scalar = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&builder, scalar, lco_fixed(LCO_REG_SGPR, 4)) &&
             lco_build_b(&builder, lco_constant(1)),
          "define the scalar-sourced value before the loop");
   builder = lco_builder_init(&program, body);
   const struct lco_index scalar_sink = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mul_f32(&builder, scalar_sink, scalar,
                              lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_build_b(&builder, lco_constant(1)),
          "use the scalar-sourced value inside the loop");
   const unsigned scalar_before = program.next_temp;
   expect(lco_rematerialize_loop_constants(&program) &&
             program.next_temp == scalar_before,
          "a scalar-source move is left alone");
   lco_program_finish(&program);

   /* Boundary: a value redefined inside the loop before the use is not the
    * hoisted constant.  The allocator reads the in-loop definition - that is
    * the "earlier definition in the use block" case of
    * lco_cfg_use_is_loop_carried - so it never pins the entry value and the
    * pass must not rewrite the use back to the entry immediate.  The old
    * block-index rule did exactly that: it only asked whether the *first*
    * definition preceded the loop, so a shadowed value was rewritten with the
    * wrong constant. */
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   entry = lco_program_create_block(&program);
   body = lco_program_create_block(&program);
   expect(entry != NULL && body != NULL, "create the redefined constant blocks");
   builder = lco_builder_init(&program, entry);
   const struct lco_index shadow = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_imm_b32(&builder, shadow, lco_constant(0x3f800000)) &&
             lco_build_b(&builder, lco_constant(1)),
          "define the constant before the loop, then enter it");
   builder = lco_builder_init(&program, body);
   const struct lco_index shadow_sink = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_imm_b32(&builder, shadow, lco_constant(0x40000000)) &&
             lco_build_v_mul_f32(&builder, shadow_sink, shadow,
                                 lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_build_b(&builder, lco_constant(1)),
          "redefine the value inside the loop before its use");
   const unsigned shadow_before = program.next_temp;
   expect(lco_rematerialize_loop_constants(&program) &&
             program.next_temp == shadow_before,
          "a value redefined in the loop is not rematerialized");
   expect(body->instruction_count == 3 &&
             body->instructions[1]->srcs[0].kind == LCO_INDEX_TEMP &&
             body->instructions[1]->srcs[0].value == shadow.value,
          "the use still reads the in-loop definition, not the entry immediate");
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
                                   sizeof(error)) &&
             strstr(error, "VGPR register file exhausted") != NULL,
          "a shader beyond the visible VGPR file is refused loudly (A2)");
   /* The refusal is also a structured reason, so the pipeline can retry on it
    * without matching the message text. */
   expect(program.failure == LCO_FAILURE_VGPR_EXHAUSTED,
          "VGPR exhaustion is reported as a structured failure reason");
   expect(strcmp(lco_failure_reason_name(LCO_FAILURE_VGPR_EXHAUSTED),
                 "vgpr-exhausted") == 0,
          "the structured failure reason has a stable name");
   lco_program_finish(&program);
}

/* P5-5: the status-to-reason mapping and the reason names are the
 * driver-facing contract.  Every status maps to its documented reason, every
 * reason has a distinct stable name, and the count sentinel cannot collide
 * with a real reason. */
void
test_failure_reason_contract(void)
{
   static const struct {
      enum lco_status status;
      enum lco_failure_reason reason;
   } status_map[] = {
      {LCO_SUCCESS, LCO_FAILURE_NONE},
      {LCO_ERROR_INVALID_ARGUMENT, LCO_FAILURE_INVALID_IR},
      {LCO_ERROR_INVALID_IR, LCO_FAILURE_INVALID_IR},
      {LCO_ERROR_UNSUPPORTED, LCO_FAILURE_UNSUPPORTED},
      {LCO_ERROR_UNENCODABLE, LCO_FAILURE_UNENCODABLE},
      {LCO_ERROR_OUT_OF_MEMORY, LCO_FAILURE_OUT_OF_MEMORY},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(status_map); ++i)
      expect(lco_failure_reason_for_status(status_map[i].status) ==
                status_map[i].reason,
             "every status maps to its documented failure reason");

   static const char *const names[] = {
      "none", "out-of-memory", "invalid-ir", "unsupported", "unencodable",
      "vgpr-exhausted", "sgpr-exhausted", "lane-mask-exhausted",
      "scratch-budget-exhausted", "optimize-fixpoint",
   };
   expect(ARRAY_SIZE(names) == LCO_FAILURE_COUNT,
          "the name table covers every failure reason");
   for (enum lco_failure_reason reason = 0; reason < LCO_FAILURE_COUNT;
        reason = (enum lco_failure_reason)((int)reason + 1)) {
      const char *name = lco_failure_reason_name(reason);
      expect(name && name[0] && strcmp(name, "unknown") != 0,
             "every failure reason has a stable name");
      expect((unsigned)reason < ARRAY_SIZE(names) &&
                strcmp(name, names[reason]) == 0,
             "the failure reason name matches the contract");
      for (enum lco_failure_reason other = 0; other < reason;
           other = (enum lco_failure_reason)((int)other + 1))
         expect(strcmp(name, lco_failure_reason_name(other)) != 0,
                "failure reason names are distinct");
   }
   expect(strcmp(lco_failure_reason_name(LCO_FAILURE_COUNT), "unknown") == 0,
          "the count sentinel is not a real reason");
}

void
test_binary_error_reason_text(void)
{
   struct lco_binary binary = {0};
   char buf[160];
   snprintf(binary.error, sizeof(binary.error), "boom");
   binary.failure = LCO_FAILURE_OUT_OF_MEMORY;
   lco_binary_error_with_reason(&binary, buf, sizeof(buf));
   expect(strcmp(buf, "boom (reason: out-of-memory)") == 0,
          "the driver message keeps the diagnostic and names the reason");
   binary.error[0] = '\0';
   lco_binary_error_with_reason(&binary, buf, sizeof(buf));
   expect(strcmp(buf, "reason: out-of-memory") == 0,
          "an empty diagnostic still names the reason");
   binary.failure = LCO_FAILURE_VGPR_EXHAUSTED;
   lco_binary_error_with_reason(&binary, buf, sizeof(buf));
   expect(strcmp(buf, "reason: vgpr-exhausted") == 0,
          "the reason name comes from the shared contract");
   lco_binary_error_with_reason(NULL, buf, sizeof(buf));
   expect(strcmp(buf, "reason: unknown") == 0,
          "a missing binary is reported as unknown, not as a crash");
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
   setenv("LCO_RA_CONVEX", "1", 1);
   const bool allocated =
      lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                           sizeof(error));
   unsetenv("LCO_RA_CONVEX");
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
   setenv("LCO_RA_CONVEX", "1", 1);
   const bool allocated = lco_assign_registers(&program, &sgprs, &vgprs,
                                               error, sizeof(error));
   unsetenv("LCO_RA_CONVEX");
   expect(allocated, "allocate the loop-carried fixture");
   expect(clobber->defs[0].value != consume->srcs[1].value,
          "scratch cannot overwrite the incoming latch value");
   lco_program_finish(&program);
}

/* A texture descriptor is named only by its base SGPR while the hardware
 * reads the whole window (eight image words, four sampler words).  With a
 * fixed base, a temporary in the implicit tail silently changes the
 * descriptor, so the convex allocator must reserve the window. */
void
test_convex_reserves_fixed_descriptor_tails(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   program.uses_texture = true;
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index scratch = lco_temp(&program, LCO_REG_SGPR);
   struct lco_instr *scratch_def =
      lco_build_s_add_i32(&builder, scratch, lco_fixed(LCO_REG_SGPR, 4),
                          lco_fixed(LCO_REG_SGPR, 5));
   struct lco_instr *sample = lco_build_samp(
      &builder, lco_fixed(LCO_REG_VGPR, 4), lco_fixed(LCO_REG_VGPR, 5),
      lco_fixed(LCO_REG_VGPR, 6), lco_fixed(LCO_REG_VGPR, 7),
      lco_fixed(LCO_REG_VGPR, 0), lco_fixed(LCO_REG_VGPR, 1),
      lco_fixed(LCO_REG_VGPR, 2), lco_fixed(LCO_REG_SGPR, 8),
      lco_fixed(LCO_REG_SGPR, 16));
   expect(scratch_def != NULL, "build the descriptor-tail scratch definition");
   expect(sample != NULL, "build the fixed-descriptor sample");
   expect(lco_build_exit(&builder), "build the descriptor-tail fixture exit");
   char error[160];
   unsigned num_sgprs = 0, num_vgprs = 0;
   setenv("LCO_RA_CONVEX", "1", 1);
   const bool allocated =
      lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                           sizeof(error));
   unsetenv("LCO_RA_CONVEX");
   expect(allocated, "the convex allocator accepts the descriptor fixture");
   expect(scratch_def->defs[0].kind == LCO_INDEX_FIXED &&
             scratch_def->defs[0].value >= 20,
          "convex keeps a fixed texture descriptor's implicit tail free");
   lco_program_finish(&program);
}

/* Lane masks and scalars share physical registers. A fixed scalar that stays
 * live across a comparison must survive either allocator's mask assignment.
 */
void
test_ra_fixed_scalar_mask_alias(void)
{
   const char *modes[] = { "1", "walk" };
   for (unsigned m = 0; m < ARRAY_SIZE(modes); ++m) {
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
      setenv("LCO_RA_CONVEX", modes[m], 1);
      const bool ok = lco_assign_registers(&program, &sgprs, &vgprs,
                                           error, sizeof(error));
      unsetenv("LCO_RA_CONVEX");
      expect(ok, "allocate the fixed scalar/mask fixture");
      expect(ok && cmp->defs[0].value != scalar.value,
             "a lane mask must not overwrite a live fixed scalar");
      lco_program_finish(&program);
   }
}

/* P1-6: the def/use summary must agree with the per-definition live ranges
 * that the allocator already trusts, and with the exact instruction sites. */
void
test_def_use_summary(void)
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
          "build the def/use summary fixture");

   struct lco_def_use du = {0};
   bool oom = false;
   expect(lco_def_use_build(&program, &du, &oom) && !oom,
          "the def/use summary builds");
   expect(du.temp_count == 3, "the summary covers every temporary");
   expect(du.def_start[t.value + 1] - du.def_start[t.value] == 2,
          "the summary sees both definitions of the redefined temporary");
   expect(du.defs[du.def_start[t.value]].block == 0 &&
             du.defs[du.def_start[t.value]].instr == 0 &&
             du.defs[du.def_start[t.value] + 1].block == 0 &&
             du.defs[du.def_start[t.value] + 1].instr == 2,
          "the summary records the exact definition sites");
   expect(du.use_start[t.value + 1] - du.use_start[t.value] == 2 &&
             du.uses[du.use_start[t.value]].instr == 1 &&
             du.uses[du.use_start[t.value] + 1].instr == 3,
          "the summary records the exact use sites");
   expect(du.block_defs[0] == 4 && du.block_uses[0] == 2,
          "block summaries count temporary definitions and uses");

   struct lco_live_ranges ranges = {0};
   expect(lco_live_ranges_build(&program, &ranges), "build the live ranges");
   expect(ranges.count[t.value] == 2,
          "the range view also sees two definitions");
   uint32_t uses = 0;
   for (uint32_t r = 0; r < ranges.count[t.value]; ++r) {
      const struct lco_live_range *range =
         &ranges.ranges[ranges.start[t.value] + r];
      expect(range->def_block == 0 &&
                (range->def_instr == 0 || range->def_instr == 2),
             "the range definition sites match the summary");
      uses += (uint32_t)range->use_count;
   }
   expect(uses == 2, "the range view accounts for the same two uses");
   lco_live_ranges_finish(&ranges);
   lco_def_use_finish(&du);

   expect(!lco_def_use_build(NULL, &du, NULL),
          "the summary rejects a missing program");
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

/* P2-3 infrastructure: a parallel copy must implement the permutation
 * without overwriting a source that a later copy still needs, which is what
 * the scratch temporary is for. */
void
test_parallel_copy_cycles(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index a = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index b = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index c = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index scratch = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_exit(&builder), "build the parallel-copy exit");
   const struct lco_index dsts[] = {a, b, c};
   const struct lco_index srcs[] = {b, c, a};
   bool oom = false;
   expect(lco_parallel_copy(&program, block, 0, dsts, srcs, 3, scratch, &oom) &&
             !oom,
          "emit the three-way parallel copy");
   uint32_t value[8] = {0};
   value[a.value] = 1;
   value[b.value] = 2;
   value[c.value] = 3;
   size_t copies = 0;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      if (instr->opcode != LCO_OPCODE_P_COPY)
         break;
      ++copies;
      value[instr->defs[0].value] = value[instr->srcs[0].value];
   }
   expect(copies >= 3 && value[a.value] == 2 && value[b.value] == 3 &&
             value[c.value] == 1,
          "the parallel copy implements the permutation");

   const size_t before = block->instruction_count;
   const struct lco_index self_dst[] = {a};
   const struct lco_index self_src[] = {a};
   expect(lco_parallel_copy(&program, block, 0, self_dst, self_src, 1,
                            scratch, &oom) &&
             !oom && block->instruction_count == before,
          "a self-copy is dropped");
   lco_program_finish(&program);
}

/* P2-3 prerequisite: inserting a block renumbers the blocks from that index
 * and bumps every branch target at or after it, so the fall-through order can
 * be changed.  The old blocks keep their contents; only targets move. */
void
test_program_insert_block(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *b0 = lco_program_create_block(&program);
   struct lco_builder b = lco_builder_init(&program, b0);
   expect(lco_build_b(&b, lco_constant(1)), "build the insertion fixture block 0");
   struct lco_block *b1 = lco_program_create_block(&program);
   b = lco_builder_init(&program, b1);
   expect(lco_build_b(&b, lco_constant(2)), "build the insertion fixture block 1");
   struct lco_block *b2 = lco_program_create_block(&program);
   b = lco_builder_init(&program, b2);
   expect(lco_build_exit(&b), "build the insertion fixture exit");

   struct lco_block *inserted = lco_program_insert_block_at(&program, 1);
   expect(inserted != NULL && program.block_count == 4,
          "insert a block in the middle");
   expect(inserted->index == 1 && inserted->instruction_count == 0,
          "the inserted block is empty and carries the new index");
   expect(program.blocks[0]->instructions[0]->srcs[0].value == 2,
          "the branch that targeted the old block 1 now targets block 2");
   expect(program.blocks[2]->instructions[0]->srcs[0].value == 3,
          "the shifted block's own branch target is bumped too");
   expect(program.blocks[3]->instructions[0]->opcode == LCO_OPCODE_EXIT,
          "the exit block moved to the end");

   b = lco_builder_init(&program, inserted);
   expect(lco_build_b(&b, lco_constant(2)),
          "the inserted block branches to the shifted target");
   char verror[192] = {0};
   expect(lco_validate_program(&program, false, verror, sizeof(verror)),
          "the inserted-block IR validates");

   struct lco_block *tail =
      lco_program_insert_block_at(&program, program.block_count);
   expect(tail != NULL && tail->index == 4 && program.block_count == 5,
          "inserting at the end appends with the next index");

   /* Invalid requests are refused without mutating the program. */
   const size_t count_before = program.block_count;
   bool split_oom = false;
   expect(lco_program_insert_block_at(&program, count_before + 1) == NULL &&
             program.block_count == count_before,
          "inserting past the end is refused without mutation");
   expect(lco_program_insert_block_at(NULL, 0) == NULL,
          "inserting into no program is refused");
   expect(!lco_block_split_at(&program, program.block_count, 1, &split_oom) &&
             program.block_count == count_before,
          "splitting a missing block is refused without mutation");
   expect(!lco_block_split_at(&program, 0, 0, &split_oom) &&
             program.block_count == count_before,
          "splitting at index zero is refused");
   expect(!lco_block_split_at(&program, 0,
                              program.blocks[0]->instruction_count,
                              &split_oom) &&
             program.block_count == count_before,
          "splitting at the block end is refused");
   lco_program_finish(&program);

   /* Splitting a block moves its tail into a new block and branches there. */
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   b0 = lco_program_create_block(&program);
   b = lco_builder_init(&program, b0);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_imm_b32(&b, value, lco_constant(1)) &&
             lco_build_v_add_f32(&b, lco_temp(&program, LCO_REG_VGPR), value,
                                 lco_constant(2)) &&
             lco_build_v_mov_imm_b32(&b, value, lco_constant(3)) &&
             lco_build_exit(&b),
          "build the split fixture");
   b1 = lco_program_create_block(&program);
   b = lco_builder_init(&program, b1);
   expect(lco_build_exit(&b), "build the split fixture continuation");
   expect(lco_block_split_at(&program, 0, 2, &split_oom) && !split_oom,
          "split the block at the redefinition");
   expect(program.blocks[0]->instruction_count == 3 &&
             program.blocks[0]->instructions[2]->opcode == LCO_OPCODE_B &&
             program.blocks[0]->instructions[2]->srcs[0].value == 1,
          "the head keeps the earlier instructions and branches to the tail");
   expect(program.blocks[1]->instruction_count == 2 &&
             program.blocks[1]->instructions[0]->defs[0].value == value.value &&
             program.blocks[1]->instructions[1]->opcode == LCO_OPCODE_EXIT,
          "the tail owns the redefinition and the original terminator");
   expect(program.blocks[2]->instruction_count == 1,
          "the old continuation block moved one slot");
   verror[0] = 0;
   expect(lco_validate_program(&program, false, verror, sizeof(verror)),
          "the split IR validates");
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

/* Scalar interpreter for the subset the phi-web fixtures use.  The point is
 * differential testing: run the program, transform it, run it again, and the
 * observable value must not change.  Unknown opcodes are treated as no-ops with
 * zero results, which is still a valid oracle as long as both runs agree. */

static int32_t
interp_src(const struct lco_instr *instr, unsigned idx,
           const struct interp_state *state)
{
   if (idx >= instr->num_srcs)
      return 0;
   const struct lco_index src = instr->srcs[idx];
   if (src.kind == LCO_INDEX_TEMP && src.value < 256 && state->defined[src.value])
      return state->value[src.value];
   return (int32_t)src.value;
}

static bool
interp_run(const struct lco_program *program, struct interp_state *state,
           uint32_t out_temp, int32_t *result)
{
   memset(state, 0, sizeof(*state));
   size_t block = 0;
   for (unsigned step = 0; step < 100000; ++step) {
      if (block >= program->block_count)
         return false;
      const struct lco_block *b = program->blocks[block];
      bool jumped = false;
      for (size_t i = 0; i < b->instruction_count; ++i) {
         const struct lco_instr *instr = b->instructions[i];
         const char *name = lco_opcode_infos[instr->opcode].name;
         if (!strcmp(name, "p_copy") || !strcmp(name, "v_mov_b32") ||
             !strcmp(name, "s_mov_b32")) {
            state->value[instr->defs[0].value] = interp_src(instr, 0, state);
            state->defined[instr->defs[0].value] = true;
         } else if (!strcmp(name, "v_mov_imm_b32")) {
            state->value[instr->defs[0].value] = (int32_t)instr->srcs[0].value;
            state->defined[instr->defs[0].value] = true;
         } else if (!strcmp(name, "v_add_i32") || !strcmp(name, "v_add_f32") ||
                    !strcmp(name, "v_sub_i32") ||
                    !strcmp(name, "v_add_imm_u32") ||
                    !strcmp(name, "v_add_imm_f32") ||
                    !strcmp(name, "v_sub_imm_u32")) {
            const int32_t a = interp_src(instr, 0, state);
            const int32_t b2 = interp_src(instr, 1, state);
            state->value[instr->defs[0].value] =
               (!strcmp(name, "v_sub_i32") || !strcmp(name, "v_sub_imm_u32"))
                  ? a - b2
                  : a + b2;
            state->defined[instr->defs[0].value] = true;
         } else if (!strcmp(name, "v_mul_f32") || !strcmp(name, "v_mul_i32")) {
            state->value[instr->defs[0].value] =
               interp_src(instr, 0, state) * interp_src(instr, 1, state);
            state->defined[instr->defs[0].value] = true;
         } else if (!strcmp(name, "v_and_b32") || !strcmp(name, "v_or_b32") ||
                    !strcmp(name, "v_xor_b32") || !strcmp(name, "v_lshlrev_b32")) {
            const int32_t a = interp_src(instr, 0, state);
            const int32_t b2 = interp_src(instr, 1, state);
            state->value[instr->defs[0].value] =
               !strcmp(name, "v_and_b32") ? (a & b2)
               : !strcmp(name, "v_or_b32") ? (a | b2)
               : !strcmp(name, "v_xor_b32") ? (a ^ b2)
                                            : (int32_t)((uint32_t)a << b2);
            state->defined[instr->defs[0].value] = true;
         } else if (!strcmp(name, "s_cmp_ge_i32") || !strcmp(name, "s_cmp_lt_i32")) {
            const int32_t a = interp_src(instr, 0, state);
            const int32_t b2 = interp_src(instr, 1, state);
            state->value[instr->defs[0].value] =
               !strcmp(name, "s_cmp_ge_i32") ? (a >= b2) : (a < b2);
            state->defined[instr->defs[0].value] = true;
         } else if (!strcmp(name, "b")) {
            block = (size_t)instr->srcs[0].value;
            jumped = true;
            break;
         } else if (!strcmp(name, "cb") || !strcmp(name, "czb")) {
            const bool cond = interp_src(instr, 0, state) != 0;
            const bool take = !strcmp(name, "cb") ? cond : !cond;
            if (take) {
               block = (size_t)instr->srcs[1].value;
               jumped = true;
               break;
            }
         } else if (!strcmp(name, "exit")) {
            *result = state->value[out_temp & 255];
            return true;
         }
      }
      if (!jumped)
         block += 1;
   }
   return false;
}

/* P2-3 randomized differential test: chains of diamonds, each merging t and
 * accumulating it, so any wrong value on a merge edge changes the checksum. */
static uint32_t
interp_rng(uint32_t *state)
{
   *state = *state * 1664525u + 1013904223u;
   return *state >> 8;
}

/* Every SCC temporary is the one physical register 0x80.  A compare that
 * reads the previous result and writes its own is fine (the hardware reads
 * before it writes), but a second compare that overwrites the register while
 * the first result is still needed aliases it silently. */
void
test_scc_temporary_aliasing(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the SCC aliasing test block");
   struct lco_builder b = lco_builder_init(&program, block);

   const struct lco_index zero = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index one = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index first = lco_temp(&program, LCO_REG_SCC);
   const struct lco_index second = lco_temp(&program, LCO_REG_SCC);
   append_copy(&b, zero, lco_constant(0));
   append_copy(&b, one, lco_constant(1));
   expect(lco_build_s_cmp_ge_i32(&b, first, zero, one) != NULL,
          "the first compare writes SCC");
   expect(lco_build_s_cmp_ge_i32(&b, second, zero, one) != NULL,
          "the second compare overwrites SCC");
   /* Both results are consumed, and the first one only after the second
    * definition: the two live ranges overlap. */
   append_copy(&b, lco_temp(&program, LCO_REG_SGPR), first);
   append_copy(&b, lco_temp(&program, LCO_REG_SGPR), second);
   expect(lco_build_exit(&b), "exit the aliasing test block");

   char error[192] = {0};
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "two simultaneously live SCC temporaries are rejected");
   expect(strstr(error, "SCC") != NULL,
          "the diagnostic names the SCC aliasing");
   lco_program_finish(&program);
}


/* P1-ARCH-07: the read-only exec-mask fact layer. */
void
test_exec_mask_facts(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the exec-mask fact block");
   struct lco_builder b = lco_builder_init(&program, block);

   /* A plain vector move names no mask operand. */
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&b, value, lco_fixed(LCO_REG_VGPR, 0)) != NULL,
          "append a mask-free move");
   const struct lco_instr *plain =
      block->instructions[block->instruction_count - 1];
   expect(!lco_instr_reads_lane_mask(plain) &&
             !lco_instr_writes_lane_mask(plain),
          "a plain ALU instruction has no mask fact");

   /* A comparison carried in a lane-mask temporary defines one. */
   const struct lco_index carry = lco_temp(&program, LCO_REG_LANE_MASK);
   expect(lco_build_v_cmp_eq_u32(&b, carry, lco_fixed(LCO_REG_VGPR, 0),
                                 lco_fixed(LCO_REG_VGPR, 1)) != NULL,
          "append a mask-defining compare");
   const struct lco_instr *cmp = block->instructions[block->instruction_count - 1];
   expect(lco_instr_writes_lane_mask(cmp), "the compare defines a lane mask");

   /* A buffer load redefines the mask in hardware without naming it in the
    * IR, so it reports the write fact and no read. */
   const struct lco_index loaded = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_load_v_buff_b32(&b, loaded, lco_fixed(LCO_REG_VGPR, 3),
                                    lco_fixed(LCO_REG_SGPR, 4),
                                    lco_constant(0)) != NULL,
          "append a buffer load");
   const struct lco_instr *buff = block->instructions[block->instruction_count - 1];
   expect(!lco_instr_reads_lane_mask(buff) && lco_instr_writes_lane_mask(buff),
          "a buffer access is a hardware mask clobber");

   /* A source naming the fixed mask register is a read fact. */
   expect(lco_build_s_and_b32(&b, lco_temp(&program, LCO_REG_SGPR),
                              lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                              lco_fixed(LCO_REG_SGPR, 5)) != NULL,
          "append a mask-reading AND");
   const struct lco_instr *reader =
      block->instructions[block->instruction_count - 1];
   expect(lco_instr_reads_lane_mask(reader), "the AND reads the lane mask");

   lco_program_finish(&program);
}

/* M3 acceptance: two arms that each keep ARM_VALUES vector values live at the
 * same point must share the register file - the peak is one arm's worth, not
 * both.  This is the property the unified liveness buys: the allocator asks the
 * CFG which values can be live here, so the else arm's values do not occupy
 * registers while the then arm runs.  A linear scan over the whole program
 * keeps both arms live and reports roughly twice the file. */
void
test_ra_exclusive_arms_share_the_register_file(void)
{
   enum { ARM_VALUES = 20 };
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_block *then_arm = lco_program_create_block(&program);
   struct lco_block *else_arm = lco_program_create_block(&program);
   struct lco_block *merge = lco_program_create_block(&program);
   expect(entry && then_arm && else_arm && merge, "create the arm blocks");

   struct lco_builder entry_builder = lco_builder_init(&program, entry);
   const struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
   const struct lco_index seed = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_b32(&entry_builder, seed,
                              lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_v_cmp_eq_u32(&entry_builder, mask,
                                    lco_fixed(LCO_REG_VGPR, 0),
                                    lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_build_cb(&entry_builder, mask, lco_constant(1)),
          "build the divergent entry");

   struct lco_block *arms[2] = {then_arm, else_arm};
   for (unsigned arm = 0; arm < 2; ++arm) {
      struct lco_builder builder = lco_builder_init(&program, arms[arm]);
      struct lco_index values[ARM_VALUES];
      bool built = true;
      for (unsigned i = 0; i < ARM_VALUES && built; ++i) {
         values[i] = lco_temp(&program, LCO_REG_VGPR);
         built = lco_build_v_add_imm_u32(&builder, values[i], seed,
                                         lco_constant(i + 1));
      }
      /* Fold the whole run into one value *after* the last definition, so all
       * ARM_VALUES are live at one point and would each need a register. */
      struct lco_index accumulator = values[0];
      for (unsigned i = 1; i < ARM_VALUES && built; ++i) {
         const struct lco_index next = lco_temp(&program, LCO_REG_VGPR);
         built = lco_build_v_xor_b32(&builder, next, accumulator, values[i]);
         accumulator = next;
      }
      built = built && lco_build_v_mov_b32(&builder,
                                           lco_temp(&program, LCO_REG_VGPR),
                                           accumulator) &&
              lco_build_b(&builder, lco_constant(3));
      expect(built, "build an arm that holds ARM_VALUES values live");
   }
   struct lco_builder merge_builder = lco_builder_init(&program, merge);
   expect(lco_build_exit(&merge_builder), "terminate the merge");

   char error[192];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "the two-arm program validates");
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                               sizeof(error)),
          "the two-arm program allocates");
   /* One arm's worth of values has to fit (the arms really are that wide) and
    * both arms together must not (they are never live at the same time). */
   expect(num_vgprs >= ARM_VALUES,
          "each arm keeps its own values live long enough to need them");
   expect(num_vgprs <= ARM_VALUES + 6,
          "exclusive arms share the register file: the peak is one arm, not "
          "both");
   lco_program_finish(&program);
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
   setenv("LCO_RA_CONVEX", "walk", 1);
   const bool allocated = lco_assign_registers(&program, &sgprs, &vgprs,
                                               error, sizeof(error));
   unsetenv("LCO_RA_CONVEX");
   expect(allocated, "allocate the forward live-in fixture");
   expect(clobber->defs[0].value != consume->srcs[0].value,
          "scratch cannot overwrite a live-in before its first textual use");
   expect(init->defs[0].value == consume->srcs[0].value &&
             back->defs[0].value == consume->srcs[0].value,
          "both predecessors write the incoming register");
   lco_program_finish(&program);
}

static void
test_ra_live_out_after_last_use_mode(const char *mode)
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
   setenv("LCO_RA_CONVEX", mode, 1);
   const bool allocated = lco_assign_registers(&program, &sgprs, &vgprs,
                                               error, sizeof(error));
   unsetenv("LCO_RA_CONVEX");
   expect(allocated, "allocate a layout with a backward non-loop edge");
   expect(clobber->defs[0].value != consume->srcs[0].value,
          "a live-out value survives blocks after its last textual use");
   lco_program_finish(&program);
}

void
test_ra_live_out_after_last_use(void)
{
   test_ra_live_out_after_last_use_mode("walk");
   test_ra_live_out_after_last_use_mode("1");
}

