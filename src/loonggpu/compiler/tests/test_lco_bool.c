/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Boolean selection tests. */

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
test_bool_invert_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO boolean negation");
   nir_def *left =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *right =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 1,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0 + 1);
   nir_def *uniform = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 4),
      .align_mul = 4, .range = 4);
   nir_def *other = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 8),
      .align_mul = 4, .range = 4);

   nir_def *lane_mask = nir_ine(&b, left, right);
   nir_def *scalar = nir_ieq(&b, uniform, other);
   nir_def *immediate = nir_ieq(&b, uniform, nir_imm_int(&b, 0x12345678));

   nir_store_output(
      &b, nir_vec4(&b, nir_b2i32(&b, nir_inot(&b, lane_mask)),
                   nir_b2i32(&b, nir_inot(&b, scalar)),
                   nir_b2i32(&b, nir_inot(&b, immediate)),
                   nir_b2i32(&b, nir_b2b1(&b, immediate))),
      nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_VAR0);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
              LCO_SUCCESS,
          "select boolean negation for every predicate class");
   expect(count_program_opcode(&program, LCO_OPCODE_V_CMP_LG_I32) == 2 &&
              count_program_opcode(&program, LCO_OPCODE_V_CMP_EQ_I32) == 0 &&
              count_program_opcode(&program, LCO_OPCODE_S_NOT_B32) == 0,
          "lane-mask booleans are folded to data VGPRs and re-materialized "
          "for the negated consumer");
   expect(count_program_opcode(&program, LCO_OPCODE_S_CMP_EQ_I32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_S_XOR_IMM_B32) == 2,
          "register and preserved immediate SGPR predicates invert through complemented xor");
   expect(count_program_opcode(&program, LCO_OPCODE_S_CMP_IMM_EQ_I32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_S_SELECT_B32) == 5 &&
              count_program_opcode(&program, LCO_OPCODE_V_SELECT_B32) == 2,
          "the immediate SCC is preserved before all negated predicates "
          "convert back to 32-bit data");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_bool_mask_binary_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO lane-mask boolean chain");
   nir_def *left =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *middle =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 1,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0 + 1);
   nir_def *right =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 2,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0 + 2);
   nir_def *equal = nir_ieq(&b, left, middle);
   nir_def *less = nir_ult(&b, middle, right);
   nir_def *both = nir_iand(&b, equal, less);
   nir_def *either = nir_ior(&b, equal, less);
   nir_def *different = nir_ixor(&b, equal, less);
   nir_def *neither = nir_inot(&b, either);
   nir_store_output(
      &b,
      nir_vec4(&b, nir_b2i32(&b, both), nir_b2i32(&b, either),
               nir_b2i32(&b, different), nir_b2i32(&b, neither)),
      nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_VAR0);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select a nonuniform LG200 boolean mask chain");
   expect(count_program_opcode(&program, LCO_OPCODE_S_AND_B32) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_S_OR_B32) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_S_XOR_B32) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_S_NOT_B32) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_V_AND_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_OR_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_XOR_B32) == 1,
          "compare-result logic runs in the data VGPR domain");

   unsigned typed_mask_ops = 0;
   for (size_t block = 0; block < program.block_count; ++block) {
      for (size_t i = 0; i < program.blocks[block]->instruction_count; ++i) {
         const struct lco_instr *instr = program.blocks[block]->instructions[i];
         if (instr->opcode != LCO_OPCODE_V_AND_B32 &&
             instr->opcode != LCO_OPCODE_V_OR_B32 &&
             instr->opcode != LCO_OPCODE_V_XOR_B32)
            continue;
         bool lane_mask = instr->num_defs == 1 &&
                          instr->defs[0].reg_class == LCO_REG_VGPR;
         for (unsigned src = 0; src < instr->num_srcs; ++src)
            lane_mask &= instr->srcs[src].reg_class == LCO_REG_VGPR;
         typed_mask_ops += lane_mask;
      }
   }
   expect(typed_mask_ops == 3,
          "binary boolean operands retain the data-VGPR class");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_bool_identity_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO boolean identity");
   nir_def *left =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *right =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 1,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0 + 1);
   nir_def *predicate = nir_ine(&b, left, right);
   nir_def *ident = nir_b2i1(&b, predicate);
   nir_store_output(&b, nir_vec4(&b, nir_b2i32(&b, ident),
                                 nir_b2i32(&b, ident), nir_b2i32(&b, ident),
                                 nir_b2i32(&b, predicate)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = VARYING_SLOT_VAR0);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
              LCO_SUCCESS,
          "select boolean identity conversions");
   expect(count_program_opcode(&program, LCO_OPCODE_V_CMP_LG_I32) == 5 &&
              count_program_opcode(&program, LCO_OPCODE_V_SELECT_B32) == 5,
          "b2i1 and b2b1 re-materialize the folded lane mask per consumer");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* A 1-bit comparison that only feeds an if/else is lowered through a
 * -1/0 data value and back: v_cmp (the condition), v_select (the data form)
 * and a second v_cmp for the consumer.  Two of those three instructions
 * recompute what the first one produced.
 *
 * This test pins the cost, so a change to the count is a deliberate decision
 * rather than drift. */
void
test_boolean_round_trip_cost(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO boolean round trip cost");
   b.shader->info.workgroup_size[0] = 1;
   nir_def *value = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 4);
   nir_push_if(&b, nir_ult(&b, value, nir_imm_int(&b, 1)));
   nir_store_ssbo(&b, nir_imm_int(&b, 7), nir_imm_int(&b, 0),
                  nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
   nir_push_else(&b, NULL);
   nir_store_ssbo(&b, nir_imm_int(&b, 9), nir_imm_int(&b, 0),
                  nir_imm_int(&b, 4), .write_mask = 1, .align_mul = 4);
   nir_pop_if(&b, NULL);

   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select the boolean round-trip shape");

   const unsigned selects =
      count_program_opcode(&program, LCO_OPCODE_V_SELECT_B32);
   const unsigned compares =
      count_program_opcode(&program, LCO_OPCODE_V_CMP_LG_I32) +
      count_program_opcode(&program, LCO_OPCODE_V_CMP_IMM_LG_I32);
   fprintf(stderr, "bool-round-trip: %u v_select, %u data-form v_cmp%c",
           selects, compares, 10);
   /* The pinned cost of this shape.  An if/else whose condition is a bare
    * comparison keeps the mask: one v_select remains because the merge
    * phi materialises the 0/1 value the two arms store.  A shape where the
    * condition is a nested mask (the corpus compute shader) pays the full
    * round trip; this number is the baseline that work has to move. */
   expect(selects == 1 && compares == 0,
          "the boolean round trip costs one v_select in this shape");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}
