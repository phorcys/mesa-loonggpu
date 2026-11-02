/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Uniform (scalar) selection tests. */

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
test_uniform_narrowing_gate(void)
{
   /* A VGPR->SGPR copy is only sound when the source is wave-uniform.
    * With uniformity marked, a copy from a per-lane producer must be
    * rejected instead of silently taking lane 0. */
   struct lco_program program;
   struct lco_block *block;
   struct lco_builder builder;
   char error[160] = {0};

   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create A7 red block");
   builder = lco_builder_init(&program, block);
   struct lco_index lane = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index scalar = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_build_load_v_flat_b32(
             &builder, lane, lco_fixed(LCO_REG_VGPR, 0),
             lco_fixed(LCO_REG_VGPR, 1), lco_fixed(LCO_REG_SGPR, 0),
             lco_fixed(LCO_REG_SGPR, 1)) &&
             lco_build_check(&builder) &&
             lco_build_p_copy(&builder, scalar, lane) &&
             lco_build_exit(&builder),
          "build a per-lane load narrowed to a scalar");
   expect(lco_program_mark_uniform(&program) &&
             !lco_lower_program(&program, error, sizeof(error)) &&
             strstr(error, "per-lane source") != NULL,
          "a per-lane VGPR->SGPR copy is rejected (A7)");
   lco_program_finish(&program);

   /* Green: the same narrowing from a proven-uniform vector is allowed and
    * lowers to the first-lane form. */
   memset(error, 0, sizeof(error));
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create A7 green block");
   builder = lco_builder_init(&program, block);
   struct lco_index uniform_lane = lco_temp(&program, LCO_REG_VGPR);
   scalar = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_build_v_mov_b32(&builder, uniform_lane, lco_constant(7)) &&
             lco_build_p_copy(&builder, scalar, uniform_lane) &&
             lco_build_exit(&builder),
          "build a uniform-move narrowed to a scalar");
   const bool lowered =
      lco_program_mark_uniform(&program) &&
      lco_lower_program(&program, error, sizeof(error));
   bool first_lane = false;
   for (size_t i = 0; i < block->instruction_count; ++i)
      first_lane |= block->instructions[i]->opcode == LCO_OPCODE_V_FIRSTV2S_B32;
   expect(lowered && first_lane,
          "a proven-uniform VGPR->SGPR copy lowers through v_firstv2s (A7)");
   lco_program_finish(&program);
}

void
test_uniform_scalar_unary_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO uniform scalar unary selection");
   nir_def *value =
      nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 4),
                   .align_mul = 4, .range = 4);
   (void)nir_iabs(&b, value);
   (void)nir_bit_count(&b, value);
   (void)nir_bitfield_reverse(&b, value);
   (void)nir_uclz(&b, value);
   (void)nir_ineg(&b, value);
   (void)nir_inot(&b, value);
   (void)nir_i2i32(&b, nir_i2i8(&b, value));
   (void)nir_i2i32(&b, nir_i2i16(&b, value));

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select typed-S5 scalar unary operations on a uniform UBO value");
   expect(count_program_opcode(&program, LCO_OPCODE_S_ABS_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_BCNT_1_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_BFREV_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_CLZ_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_INEG_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_NOT_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_SEXT_I32_I8) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_SEXT_I32_I16) == 1,
          "uniform unary NIR selects every matching scalar machine opcode");
   expect(count_program_opcode(&program, LCO_OPCODE_V_ABS_I32) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_V_BCNT1_U32) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_V_BFREV_B32) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_V_CLZ_U32) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_V_INEG_I32) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_V_NOT_B32) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_V_SEXT_I32_I8) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_V_SEXT_I32_I16) == 0,
          "uniform unary NIR does not round-trip through the VGPR file");
   lco_program_finish(&program);
   ralloc_free(b.shader);

   nir_builder compile = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO uniform scalar unary compile");
   value = nir_load_ubo(&compile, 1, 32, nir_imm_int(&compile, 0x40),
                        nir_imm_int(&compile, 4), .align_mul = 4, .range = 4);
   nir_store_output(
      &compile,
      nir_vec4(&compile, nir_iabs(&compile, value),
               nir_bit_count(&compile, value),
               nir_bitfield_reverse(&compile, value),
               nir_uclz(&compile, value)),
      nir_imm_int(&compile, 0), .write_mask = 0xf,
      .src_type = nir_type_uint32,
      .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_binary binary;
   expect(lco_compile_shader_nir(compile.shader, NULL, &binary) == LCO_SUCCESS,
          "compile uniform scalar unary values through fragment export");
   expect(binary.info.uses_ubo && binary.info.num_sgprs >= 6,
          "compiled uniform unary path retains UBO and scalar resources");
   lco_binary_finish(&binary);
   ralloc_free(compile.shader);
}

void
test_uniform_scalar_binary_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO uniform scalar binary selection");
   nir_def *left =
      nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 4),
                   .align_mul = 4, .range = 4);
   nir_def *right =
      nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 8),
                   .align_mul = 4, .range = 4);
   (void)nir_iadd(&b, left, right);
   (void)nir_isub(&b, left, right);
   (void)nir_imul(&b, left, right);
   (void)nir_umul_high(&b, left, right);
   (void)nir_imin(&b, left, right);
   (void)nir_imax(&b, left, right);
   (void)nir_iand(&b, left, right);
   (void)nir_bfm(&b, left, right);
   (void)nir_ior(&b, left, right);
   (void)nir_ixor(&b, left, right);
   (void)nir_ishl(&b, left, right);
   (void)nir_ishr(&b, left, right);
   (void)nir_ushr(&b, left, right);
   (void)nir_urol(&b, left, right);
   (void)nir_uror(&b, left, right);
   (void)nir_imul_high(&b, left, right);
   (void)nir_umin(&b, left, right);
   (void)nir_umax(&b, left, right);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select typed-S5 scalar binary operations on uniform UBO values");
   expect(count_program_opcode(&program, LCO_OPCODE_S_ADD_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_SUB_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_MUL_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_MUL_HI_U32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_MIN_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_MAX_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_BFM_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_OR_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_XOR_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_SLL_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_SRA_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_SRL_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_ROTR_B32) == 2,
          "uniform binary NIR selects the discriminating scalar forms");
   expect(count_program_opcode(&program, LCO_OPCODE_S_AND_B32) == 6 &&
             count_program_opcode(&program, LCO_OPCODE_S_INEG_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_MOV_IMM_B32) == 0,
          "scalar shifts and rotates mask every NIR count explicitly");
   expect(count_program_opcode(&program, LCO_OPCODE_V_MUL_HI_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MIN_U32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MAX_U32) == 1,
          "nondiscriminating scalar S5 cases retain reviewed vector fallback");
   lco_program_finish(&program);
   ralloc_free(b.shader);

   nir_builder bfe = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO bounded uniform scalar bitfield extract");
   nir_def *base =
      nir_load_ubo(&bfe, 1, 32, nir_imm_int(&bfe, 0x40),
                   nir_imm_int(&bfe, 4), .align_mul = 4, .range = 4);
   (void)nir_ibfe(&bfe, base, nir_imm_int(&bfe, 4), nir_imm_int(&bfe, 4));
   (void)nir_ubfe(&bfe, base, nir_imm_int(&bfe, 4), nir_imm_int(&bfe, 4));
   (void)nir_ubfe(&bfe, base, nir_imm_int(&bfe, 0), nir_imm_int(&bfe, 0));
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(bfe.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select bounded scalar BFE and retain zero-width fallback");
   expect(count_program_opcode(&program, LCO_OPCODE_S_BFE_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_BFE_U32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_BFE_U32) == 1,
          "only the case-bounded BFE subset uses scalar machine forms");
   lco_program_finish(&program);
   ralloc_free(bfe.shader);
}

void
test_uniform_scalar_compare_select_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO uniform scalar compare and select");
   nir_def *left = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 4),
      .align_mul = 4, .range = 4);
   nir_def *right = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 8),
      .align_mul = 4, .range = 4);

   nir_def *predicates[] = {
      nir_ieq(&b, left, right), nir_ine(&b, left, right),
      nir_ige(&b, left, right), nir_ilt(&b, left, right),
      nir_uge(&b, left, right), nir_ult(&b, left, right),
   };
   for (unsigned i = 0; i < ARRAY_SIZE(predicates); ++i) {
      (void)nir_b2i32(&b, predicates[i]);
      (void)nir_bcsel(&b, predicates[i], left, right);
   }

   nir_def *literal_predicate =
      nir_ieq(&b, left, nir_imm_int(&b, 0x12345678));
   (void)nir_b2i32(&b, literal_predicate);

   nir_def *vector =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   (void)nir_bcsel(&b, predicates[0], vector, nir_imm_int(&b, 7));

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select uniform scalar compare and conditional data paths");
   expect(count_program_opcode(&program, LCO_OPCODE_S_CMP_EQ_I32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_S_CMP_NE_I32) == 7 &&
              count_program_opcode(&program, LCO_OPCODE_S_CMP_GE_I32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_S_CMP_GT_I32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_S_CMP_GE_U32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_S_CMP_LT_U32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_S_CMP_IMM_EQ_I32) == 1,
           "uniform register predicates use materializing scalar compares "
           "and literal predicates use the immediate SCC form");
   expect(count_program_opcode(&program, LCO_OPCODE_S_SELECT_B32) == 20,
          "scalar immediate predicates are preserved before their SGPR "
          "boolean conversions and selects");
   expect(count_program_opcode(&program, LCO_OPCODE_S_MOV_IMM_B32) >= 2,
          "register-register compare chains hoist their select constants "
          "into SGPRs (the carrier-verified scc,s,s shape)");
   expect(count_program_opcode(&program, LCO_OPCODE_V_CMP_LG_I32) == 7 &&
              count_program_opcode(&program, LCO_OPCODE_V_SELECT_B32) == 1,
           "scalar predicates rebuild SCC before select and one is bridged "
           "to a lane mask for nonuniform data");

   static const enum lco_opcode pack_only[] = {
      LCO_OPCODE_S_CMP_EQ_U32, LCO_OPCODE_S_CMP_LT_I32,
      LCO_OPCODE_S_CMP_GT_U32, LCO_OPCODE_S_CMP_LE_I32,
      LCO_OPCODE_S_CMP_LE_U32, LCO_OPCODE_S_CMP_NE_U32,
      LCO_OPCODE_S_CMP_IMM_EQ_U32, LCO_OPCODE_S_CMP_IMM_GE_I32,
      LCO_OPCODE_S_CMP_IMM_GE_U32, LCO_OPCODE_S_CMP_IMM_GT_I32,
      LCO_OPCODE_S_CMP_IMM_GT_U32, LCO_OPCODE_S_CMP_IMM_LE_I32,
      LCO_OPCODE_S_CMP_IMM_LE_U32, LCO_OPCODE_S_CMP_IMM_LT_I32,
      LCO_OPCODE_S_CMP_IMM_LT_U32, LCO_OPCODE_S_CMP_IMM_NE_I32,
      LCO_OPCODE_S_CMP_IMM_NE_U32,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(pack_only); ++i) {
      expect(count_program_opcode(&program, pack_only[i]) == 0,
             "redundant or reversed scalar compares stay unselected");
   }

   lco_program_finish(&program);
   ralloc_free(b.shader);
}
