/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* SSA pass tests: dead code elimination, copy propagation and register
 * classes. */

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
#include <string.h>
#include "lco_test_util.h"
#include "lco_test_shared.h"

/* Defined in test_lco.c. */
unsigned count_program_opcode(const struct lco_program *program,
                              enum lco_opcode opcode);
unsigned count_gs_cut_payload_resets(const struct lco_program *program,
                                     unsigned sep_register);
unsigned count_emit_vertex(nir_shader *shader);

void
test_ssa_dead_code_elimination(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create DCE test block");
   struct lco_builder builder = lco_builder_init(&program, block);

   struct lco_index dead_first = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index dead_second = lco_temp(&program, LCO_REG_VGPR);
   append_copy(&builder, dead_first, lco_constant(1));
   append_copy(&builder, dead_second, dead_first);

   struct lco_index live = lco_temp(&program, LCO_REG_VGPR);
   append_copy(&builder, live, lco_constant(2));
   append_copy(&builder, lco_fixed(LCO_REG_VGPR, 7), live);
   expect(lco_build_nop(&builder) && lco_build_exit(&builder),
          "append non-eliminable machine instructions");

   char error[160];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate DCE input");
   expect(lco_dce_program(&program), "run SSA DCE");
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate DCE output");
   expect(block->instruction_count == 4,
          "dead copy chain removed while live instructions remain");
   expect(block->instructions[0]->opcode == LCO_OPCODE_P_COPY &&
             block->instructions[1]->opcode == LCO_OPCODE_P_COPY &&
             block->instructions[2]->opcode == LCO_OPCODE_NOP &&
             block->instructions[3]->opcode == LCO_OPCODE_EXIT,
          "fixed write and machine control instructions are preserved");

   lco_program_finish(&program);
}

void
test_ssa_copy_propagation(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create copy propagation block");
   struct lco_builder builder = lco_builder_init(&program, block);

   struct lco_index constant = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index constant_chain = lco_temp(&program, LCO_REG_VGPR);
   append_copy(&builder, constant, lco_constant(42));
   append_copy(&builder, constant_chain, constant);
   struct lco_instr *constant_sink =
      append_copy(&builder, lco_fixed(LCO_REG_VGPR, 3), constant_chain);

   struct lco_index fixed_copy = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index temp_chain = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *fixed_source =
      append_copy(&builder, fixed_copy, lco_fixed(LCO_REG_VGPR, 0));
   struct lco_instr *fixed_clobber =
      append_copy(&builder, lco_fixed(LCO_REG_VGPR, 0), lco_constant(99));
   append_copy(&builder, temp_chain, fixed_copy);
   struct lco_instr *fixed_sink =
      append_copy(&builder, lco_fixed(LCO_REG_VGPR, 4), temp_chain);
   expect(lco_build_exit(&builder),
          "append copy propagation terminator");

   char error[160];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate copy propagation input");
   expect(lco_optimize_program(&program) == LCO_SUCCESS,
          "run copy propagation and DCE");
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate copy propagation output");
   expect(block->instruction_count == 5,
          "constant and temporary copy chains are collapsed");
   expect(block->instructions[0] == constant_sink &&
             constant_sink->srcs[0].kind == LCO_INDEX_CONSTANT &&
             constant_sink->srcs[0].value == 42,
          "constant propagates through copy chain");
   expect(block->instructions[1] == fixed_source &&
             fixed_source->srcs[0].kind == LCO_INDEX_FIXED &&
             block->instructions[2] == fixed_clobber &&
             block->instructions[3] == fixed_sink &&
             fixed_sink->srcs[0].kind == LCO_INDEX_TEMP &&
             fixed_sink->srcs[0].value == fixed_copy.value,
          "fixed source is not propagated across a clobber");
   expect(block->instructions[4]->opcode == LCO_OPCODE_EXIT,
          "terminator remains after copy propagation");

   lco_program_finish(&program);
}

/* Copy propagation asks the CFG whether the copy dominates the use.  A purely
 * linear rule ("the first use block is at or after the definition") drops the
 * whole alias as soon as one use sits in a lower-indexed block, so a loop
 * carried read disables propagation to uses the copy does dominate.  Here the
 * header reads the value on the back edge (the loop-carried shape the IR
 * legitimately contains) while the tail block is dominated by the definition:
 * the tail read must take the propagated constant, the header read must not. */
void
test_ssa_copy_propagation_dominance(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *blocks[5];
   for (unsigned i = 0; i < 5; ++i) {
      blocks[i] = lco_program_create_block(&program);
      expect(blocks[i] != NULL, "create copy dominance blocks");
   }

   const struct lco_index cond = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index zero = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index carried = lco_temp(&program, LCO_REG_VGPR);

   struct lco_builder b = lco_builder_init(&program, blocks[0]);
   append_copy(&b, zero, lco_constant(0));
   expect(lco_build_b(&b, lco_constant(1)), "the preheader enters the header");

   b = lco_builder_init(&program, blocks[1]);
   struct lco_instr *header_use =
      append_copy(&b, lco_fixed(LCO_REG_VGPR, 3), carried);
   expect(lco_build_s_cmp_ge_i32(&b, cond, zero, zero) != NULL &&
             lco_build_cb(&b, cond, lco_constant(1)),
          "the header loops on itself and falls through");

   b = lco_builder_init(&program, blocks[2]);
   append_copy(&b, carried, lco_constant(7));
   expect(lco_build_b(&b, lco_constant(3)), "the definition runs into the tail");

   b = lco_builder_init(&program, blocks[3]);
   struct lco_instr *tail_use =
      append_copy(&b, lco_fixed(LCO_REG_VGPR, 4), carried);
   expect(lco_build_b(&b, lco_constant(4)), "the tail runs into the exit");

   b = lco_builder_init(&program, blocks[4]);
   expect(lco_build_exit(&b), "the exit terminates");

   expect(lco_optimize_program(&program) == LCO_SUCCESS,
          "run copy propagation on the loop graph");

   expect(tail_use->srcs[0].kind == LCO_INDEX_CONSTANT &&
             tail_use->srcs[0].value == 7,
          "a dominated loop-exit read takes the propagated value");
   expect(header_use->srcs[0].kind == LCO_INDEX_TEMP &&
             header_use->srcs[0].value == carried.value,
          "the carried read before the definition is left alone");

   lco_program_finish(&program);
}

void
test_ssa_register_class_mismatch(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_VERTEX);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create class mismatch block");
   struct lco_builder builder = lco_builder_init(&program, block);

   struct lco_index vector = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index scalar = lco_temp(&program, LCO_REG_SGPR);
   append_copy(&builder, vector, lco_constant(1));
   struct lco_index mismatched = vector;
   mismatched.reg_class = LCO_REG_SGPR;
   append_copy(&builder, scalar, mismatched);

   char error[160];
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "SSA register class mismatch rejected");
   expect(strstr(error, "register class mismatch") != NULL,
          "specific register class validation error");
   lco_program_finish(&program);
}
