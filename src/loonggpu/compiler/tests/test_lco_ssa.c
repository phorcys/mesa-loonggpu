/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* SSA pass tests: dead code elimination, copy propagation and register
 * classes. */

#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_eval.h"
#include "lco_compiler.h"
#include "lco_gather.h"
#include "lco_isel.h"
#include "lco_nir_internal.h"
#include "lco_pack.h"
#include "lco_passes.h"
#include "lco_ra_verify.h"
#include "lco_schedule_post_ra.h"
#include "lco_streamout.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lco_test_util.h"
#include "lco_test_shared.h"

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
   lco_program_finish(&program);
}
/* The copies a phi lowers to have to be simultaneous *per edge*.  Judging the
 * whole block by predecessor 0 is enough for a diamond (both arms copy the
 * same values) and wrong for a loop header: the preheader copies constants
 * while the back edge swaps two values, and a plain sequence on the back edge
 * (`s15 = s8; s8 = s15`) loses the old value, so `a,b = b,a` computes `a+a`.
 * Review OPT-001; the GLSL reproduction is
 * analysis/lco_v2/evidence/s1-phi-swap/swap.comp. */
static void
check_phi_swap(bool with_wait, bool physical, bool late)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *pre = lco_program_create_block(&program);
   struct lco_block *head = lco_program_create_block(&program);
   struct lco_block *latch = lco_program_create_block(&program);
   struct lco_block *leave = lco_program_create_block(&program);
   expect(pre && head && latch && leave,
          "create the loop-carried swap blocks");

   const struct lco_index x = physical ? lco_fixed(LCO_REG_SGPR, 5) : lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index y = physical ? lco_fixed(LCO_REG_SGPR, 6) : lco_temp(&program, LCO_REG_SGPR);

   struct lco_builder b = lco_builder_init(&program, pre);
   expect(lco_build_b(&b, lco_constant(1)), "the preheader enters the header");

   /* x = phi(1, y); y = phi(2, x): the back edge swaps, the preheader does
    * not.  Scalar phis are the shape without a parallel-copy group, which is
    * where an ordered copy sequence is observable. */
   struct lco_instr *phi_x = lco_instr_create(LCO_OPCODE_P_PHI);
   struct lco_instr *phi_y = lco_instr_create(LCO_OPCODE_P_PHI);
   expect(phi_x && phi_y && lco_instr_set_def(phi_x, 0, x) &&
             lco_instr_set_src(phi_x, 0, lco_constant(1)) &&
             lco_instr_set_src(phi_x, 1, y) &&
             lco_instr_set_def(phi_y, 0, y) &&
             lco_instr_set_src(phi_y, 0, lco_constant(2)) &&
             lco_instr_set_src(phi_y, 1, x),
          "build the swapping loop-carried phis");
   if (late) {
      /* The unused parameter still receives an edge write alongside x and y. */
      struct lco_builder header = lco_builder_init(&program, head);
      const struct lco_index dead = lco_temp(&program, LCO_REG_SGPR);
      struct lco_index inputs[] = {lco_constant(99), lco_constant(98)};
      expect(lco_builder_insert_at(&header, 0, LCO_OPCODE_P_PHI, 1, &dead, 2, inputs),
             "define an unused loop parameter");
   }
   expect(lco_block_add_instr(head, phi_x) && lco_block_add_instr(head, phi_y),
          "place the phis in the header");
   b = lco_builder_init(&program, head);
   expect(lco_build_czb(&b, lco_fixed(LCO_REG_LANE_MASK, 0), lco_constant(3)),
          "leave when the loop counter reaches zero");

   b = lco_builder_init(&program, latch);
   const struct lco_index counter = lco_fixed(LCO_REG_SGPR, 0);
   expect(lco_build_s_add_imm_i32(&b, counter, counter, lco_constant(1)) &&
             lco_build_b(&b, lco_constant(1)), "advance the loop counter");
   b = lco_builder_init(&program, leave);
   append_copy(&b, lco_fixed(LCO_REG_SGPR, 20), x);
   append_copy(&b, lco_fixed(LCO_REG_SGPR, 21), y);
   expect(lco_build_exit(&b), "the exit terminates");

   char error[192] = {0};
   if (physical)
      expect(lco_eliminate_ssa(&program, error, sizeof(error)), error);
   else if (!late)
      expect(lco_lower_phis_program(&program), "lower the swapping phis");
   if (with_wait) {
      /* Wait placement and spilling can insert work between an edge's reads
       * and writes. Keep the simultaneous transfer intact across that gap. */
      size_t write = 0;
      while (write < latch->instruction_count &&
             !(latch->instructions[write]->num_defs &&
               latch->instructions[write]->defs[0].kind == LCO_INDEX_TEMP &&
               latch->instructions[write]->defs[0].value == x.value))
         ++write;
      struct lco_instr *wait = lco_instr_create(LCO_OPCODE_CHECK);
      expect(wait && lco_block_insert_instr_at(latch, write, wait), "insert a wait on the loop edge");
   }
   expect(lco_schedule_program(&program) == LCO_SUCCESS, "schedule the loop with its edge copies");
   struct lco_program logical = {0};
   if (late)
      expect(lco_program_clone(&program, &logical), "save the virtual phi inputs");
   unsigned num_sgprs, num_vgprs;
   if (!physical)
      expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                  sizeof(error)), error);
   if (late) {
      head = program.blocks[1];
      expect(head->instructions[0]->defs[0].value != head->instructions[1]->defs[0].value &&
             head->instructions[0]->defs[0].value != head->instructions[2]->defs[0].value,
             "simultaneous edge destinations occupy distinct registers");
      expect(head->instructions[1]->opcode == LCO_OPCODE_P_PHI &&
             head->instructions[1]->defs[0].kind == LCO_INDEX_FIXED &&
             head->instructions[1]->srcs[1].kind == LCO_INDEX_FIXED, "allocate the loop phi in place");
      expect(lco_ra_verify_values(&logical, &program, error, sizeof(error)) == LCO_FAILURE_NONE, error);
      struct lco_index *backedge = &head->instructions[1]->srcs[1];
      uint32_t reg = backedge->value;
      backedge->value = head->instructions[1]->defs[0].value;
      expect(lco_ra_verify_values(&logical, &program, error, sizeof(error)) == LCO_FAILURE_INVALID_IR,
             "reject a backedge reading the other phi result");
      backedge->value = reg;
      lco_program_finish(&logical);
      expect(lco_eliminate_ssa(&program, error, sizeof(error)), error);
   }
   expect(lco_schedule_post_ra(&program, error, sizeof(error)), error);
   for (unsigned rounds = 0; rounds < 4; ++rounds) {
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.sgpr[0] = 0u - rounds;
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      expect(state.sgpr[20] == (rounds % 2 ? 2 : 1) &&
                state.sgpr[21] == (rounds % 2 ? 1 : 2),
             "each back edge exchanges the two incoming phi values");
   }
   lco_program_finish(&program);
}

void
test_ssa_phi_swap_is_per_edge(void)
{
   check_phi_swap(false, false, false);
   check_phi_swap(true, false, false);
   check_phi_swap(false, true, false);
   check_phi_swap(false, false, true);
}

/* The loop reads the previous iteration's word before it defines this
 * iteration's word. Only the second iteration publishes the saved value. */
void
test_copy_loop_carried_value(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder head = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_builder exit = lco_builder_init(&program, lco_program_create_block(&program));
   const struct lco_index input = lco_fixed(LCO_REG_SGPR, 3);
   const struct lco_index counter = lco_fixed(LCO_REG_SGPR, 4);
   const struct lco_index current = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index saved = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index output = lco_fixed(LCO_REG_SGPR, 5);
   expect(lco_build_p_copy(&head, saved, current) &&
          lco_build_s_mov_b32(&head, current, input) &&
          lco_build_s_add_imm_i32(&head, input, input, lco_constant(1)) &&
          lco_build_s_xor_imm_b32(&head, counter, counter, lco_constant(1)) &&
          lco_build_cb(&head, counter, lco_constant(head.block->index)) &&
          lco_build_s_mov_b32(&exit, output, saved) && lco_build_exit(&exit),
          "build the loop carrying the previous input");
   for (unsigned opt = 0; opt < 2; ++opt) {
      if (opt)
         expect(lco_copy_propagate_program(&program), "propagate the loop copies");
      struct lco_eval state;
      lco_eval_init(&state, 0);
      const uint32_t initial = 73;
      state.sgpr[input.value] = initial;
      expect(lco_eval_run(&program, &state) &&
             state.sgpr[output.value] == initial && state.sgpr[input.value] == initial + 2,
             "the exit reads the first iteration's word");
   }
   lco_program_finish(&program);
}

void
test_loop_phi_rotation(void)
{
   enum { count = 10, rounds = 3 };
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &lco_nir_options,
                                                  "loop phi rotation");
   b.shader->info.workgroup_size[0] = LCO_EVAL_LANES;
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *input = nir_load_ssbo(&b, 1, 32, zero, nir_imm_int(&b, count * 4),
                                  .align_mul = 4);
   nir_def *initial[count + 1];
   for (unsigned i = 0; i < count; ++i)
      initial[i] = nir_iadd_imm(&b, input, i);
   initial[count] = zero;
   nir_block *entry = nir_cursor_current_block(b.cursor);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_cursor_current_block(b.cursor);
   nir_phi_instr *phi[count + 1];
   for (unsigned i = 0; i <= count; ++i) {
      phi[i] = nir_phi_instr_create(b.shader);
      nir_def_init(&phi[i]->instr, &phi[i]->def, 1, 32);
      nir_phi_instr_add_src(phi[i], entry, initial[i]);
   }
   nir_break_if(&b, nir_uge_imm(&b, &phi[count]->def, rounds));
   nir_def *next = nir_iadd_imm(&b, &phi[count]->def, 1);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   for (unsigned i = 0; i < count; ++i)
      nir_phi_instr_add_src(phi[i], latch, &phi[(i + 1) % count]->def);
   nir_phi_instr_add_src(phi[count], latch, next);
   for (unsigned i = 0; i <= count; ++i)
      nir_instr_insert(nir_before_block(header), &phi[i]->instr);
   nir_pop_loop(&b, loop);

   for (unsigned i = 0; i < count; ++i)
      nir_store_ssbo(&b, &phi[i]->def, zero, nir_imm_int(&b, i * 4),
                     .write_mask = 1, .align_mul = 4);
   nir_validate_shader(b.shader, "loop phi rotation");

   struct lco_program program = {0};
   char error[192];
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) == LCO_SUCCESS,
          error);
   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
   struct lco_eval state;
   lco_eval_init(&state, 0);
   state.memory[count] = 19;
   state.mask[0] = 1; /* One invocation owns this output buffer. */
   expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
   for (unsigned i = 0; i < count; ++i)
      expect(state.memory[i] == state.memory[count] + (i + rounds) % count,
             "the loop rotates every incoming word across group boundaries");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}
