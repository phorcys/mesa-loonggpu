/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Scalar compare and immediate selection tests. */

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

void
test_s5_scalar_immediate_compare_compile(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO scalar immediate compare compile");
   nir_def *uniform = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 4),
      .align_mul = 4, .range = 4);
   nir_def *other = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 8),
      .align_mul = 4, .range = 4);
   nir_def *literal = nir_imm_int(&b, 0x12345678);
   nir_def *equal = nir_b2i32(&b, nir_ieq(&b, uniform, literal));
   nir_def *reversed = nir_b2i32(&b, nir_ilt(&b, literal, uniform));
   nir_def *selected =
      nir_bcsel(&b, nir_uge(&b, uniform, literal), uniform, other);
   nir_store_output(&b, nir_vec4(&b, equal, reversed, selected, selected),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile scalar immediate compares through RA and packing");
   unsigned imm_eq = 0, imm_gt = 0, imm_ge = 0, select_count = 0,
            scc_condition = 0;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      const uint32_t lo = binary.code[i * 2];
      const uint32_t hi = binary.code[i * 2 + 1];
      imm_eq += (hi & 0xd07f0000) == 0x40380000 && lo == 0x12345678;
      imm_gt += (hi & 0xd07f0000) == 0x403a0000 && lo == 0x12345678;
      imm_ge += (hi & 0xd07f0000) == 0x40410000 && lo == 0x12345678;
      select_count += hi == 0x00000036;
      scc_condition += hi == 0x00000036 && (lo & 0x00ff0000) == 0x00800000;
   }
   expect(imm_eq == 1 && imm_gt == 1 && imm_ge == 1,
          "final binary retains the exact scalar immediate compare words");
   expect(select_count == 6 && scc_condition == 4,
          "uniform selects use the reviewed SCC condition form");
   expect(binary.info.uses_ubo && binary.info.export_channels == 2,
          "scalar immediate compare compile retains fragment ABI metadata");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_s5_immediate_compare_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO typed-S5 immediate compare selection");
   nir_def *value =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *f = nir_imm_float(&b, 1.0f);
   nir_def *i = nir_imm_int(&b, 0x12345678);

   (void)nir_feq(&b, value, f);
   (void)nir_fneu(&b, value, f);
   (void)nir_fneo(&b, value, f);
   (void)nir_fequ(&b, value, f);
   (void)nir_ford(&b, value, f);
   (void)nir_funord(&b, value, f);
   (void)nir_fge(&b, value, f);
   (void)nir_fge(&b, f, value);
   (void)nir_flt(&b, value, f);
   (void)nir_flt(&b, f, value);
   (void)nir_fgeu(&b, value, f);
   (void)nir_fgeu(&b, f, value);
   (void)nir_fltu(&b, value, f);
   (void)nir_fltu(&b, f, value);

   (void)nir_ieq(&b, value, i);
   (void)nir_ine(&b, value, i);
   (void)nir_ige(&b, value, i);
   (void)nir_ige(&b, i, value);
   (void)nir_ilt(&b, value, i);
   (void)nir_ilt(&b, i, value);
   (void)nir_uge(&b, value, i);
   (void)nir_uge(&b, i, value);
   (void)nir_ult(&b, value, i);
   (void)nir_ult(&b, i, value);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select every distinguishable S5 immediate compare from NIR");
   static const enum lco_opcode selected[] = {
      LCO_OPCODE_V_CMP_IMM_EQ_F32,
      LCO_OPCODE_V_CMP_IMM_NEQ_F32,
      LCO_OPCODE_V_CMP_IMM_LG_F32,
      LCO_OPCODE_V_CMP_IMM_NLG_F32,
      LCO_OPCODE_V_CMP_IMM_O_F32,
      LCO_OPCODE_V_CMP_IMM_U_F32,
      LCO_OPCODE_V_CMP_IMM_GE_F32,
      LCO_OPCODE_V_CMP_IMM_LE_F32,
      LCO_OPCODE_V_CMP_IMM_LT_F32,
      LCO_OPCODE_V_CMP_IMM_GT_F32,
      LCO_OPCODE_V_CMP_IMM_NLT_F32,
      LCO_OPCODE_V_CMP_IMM_NGT_F32,
      LCO_OPCODE_V_CMP_IMM_NGE_F32,
      LCO_OPCODE_V_CMP_IMM_NLE_F32,
      LCO_OPCODE_V_CMP_IMM_EQ_I32,
      LCO_OPCODE_V_CMP_IMM_LG_I32,
      LCO_OPCODE_V_CMP_IMM_GE_I32,
      LCO_OPCODE_V_CMP_IMM_LE_I32,
      LCO_OPCODE_V_CMP_IMM_LT_I32,
      LCO_OPCODE_V_CMP_IMM_GT_I32,
      LCO_OPCODE_V_CMP_IMM_GE_U32,
      LCO_OPCODE_V_CMP_IMM_LE_U32,
      LCO_OPCODE_V_CMP_IMM_LT_U32,
      LCO_OPCODE_V_CMP_IMM_GT_U32,
   };
   for (unsigned n = 0; n < ARRAY_SIZE(selected); ++n) {
      expect(count_program_opcode(&program, selected[n]) == 1,
             "each typed-S5 immediate compare has one NIR selection path");
   }
   static const enum lco_opcode aliases[] = {
      LCO_OPCODE_V_CMP_IMM_F_F32,
      LCO_OPCODE_V_CMP_IMM_TRU_F32,
      LCO_OPCODE_V_CMP_IMM_F_I32,
      LCO_OPCODE_V_CMP_IMM_TRU_I32,
      LCO_OPCODE_V_CMP_IMM_EQ_U32,
      LCO_OPCODE_V_CMP_IMM_F_U32,
      LCO_OPCODE_V_CMP_IMM_LG_U32,
      LCO_OPCODE_V_CMP_IMM_TRU_U32,
   };
   for (unsigned n = 0; n < ARRAY_SIZE(aliases); ++n) {
      expect(count_program_opcode(&program, aliases[n]) == 0,
             "constant predicates and untyped equality aliases stay unselected");
   }
   expect(count_program_opcode(&program, LCO_OPCODE_V_MOV_IMM_B32) == 0,
          "immediate compares do not materialize their literal operand");

   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_s5_16bit_compare_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO typed-S5 16-bit compare selection");
   nir_def *left32 =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *right32 =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 1,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0 + 1);
   nir_def *left = nir_u2u16(&b, left32);
   nir_def *right = nir_u2u16(&b, right32);

   (void)nir_feq(&b, left, right);
   (void)nir_fneu(&b, left, right);
   (void)nir_fneo(&b, left, right);
   (void)nir_fequ(&b, left, right);
   (void)nir_fge(&b, left, right);
   (void)nir_flt(&b, left, right);
   (void)nir_fgeu(&b, left, right);
   (void)nir_fltu(&b, left, right);
   (void)nir_ford(&b, left, right);
   (void)nir_funord(&b, left, right);
   (void)nir_ieq(&b, left, right);
   (void)nir_ine(&b, left, right);
   (void)nir_ige(&b, left, right);
   (void)nir_ilt(&b, left, right);
   (void)nir_uge(&b, left, right);
   (void)nir_ult(&b, left, right);
   (void)nir_feq(&b, left, nir_imm_intN_t(&b, 0x3c00, 16));

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select every distinguishable S5 16-bit compare from NIR");
   static const enum lco_opcode selected[] = {
      LCO_OPCODE_V_CMP_EQ_F16,  LCO_OPCODE_V_CMP_NEQ_F16,
      LCO_OPCODE_V_CMP_LG_F16,  LCO_OPCODE_V_CMP_NLG_F16,
      LCO_OPCODE_V_CMP_GE_F16,  LCO_OPCODE_V_CMP_LT_F16,
      LCO_OPCODE_V_CMP_NLT_F16, LCO_OPCODE_V_CMP_NGE_F16,
      LCO_OPCODE_V_CMP_O_F16,   LCO_OPCODE_V_CMP_U_F16,
      LCO_OPCODE_V_CMP_EQ_I16,  LCO_OPCODE_V_CMP_LG_I16,
      LCO_OPCODE_V_CMP_GE_I16,  LCO_OPCODE_V_CMP_LT_I16,
      LCO_OPCODE_V_CMP_GE_U16,  LCO_OPCODE_V_CMP_LT_U16,
   };
   for (unsigned n = 0; n < ARRAY_SIZE(selected); ++n) {
      expect(count_program_opcode(&program, selected[n]) == 1,
             "each semantic 16-bit compare has its NIR selection path");
   }
   static const enum lco_opcode aliases[] = {
      LCO_OPCODE_V_CMP_F_F16,   LCO_OPCODE_V_CMP_TRU_F16,
      LCO_OPCODE_V_CMP_F_I16,   LCO_OPCODE_V_CMP_TRU_I16,
      LCO_OPCODE_V_CMP_F_U16,   LCO_OPCODE_V_CMP_TRU_U16,
      LCO_OPCODE_V_CMP_EQ_U16,  LCO_OPCODE_V_CMP_LG_U16,
      LCO_OPCODE_V_CMP_GT_F16,  LCO_OPCODE_V_CMP_LE_F16,
      LCO_OPCODE_V_CMP_NGT_F16, LCO_OPCODE_V_CMP_NLE_F16,
      LCO_OPCODE_V_CMP_GT_I16,  LCO_OPCODE_V_CMP_LE_I16,
      LCO_OPCODE_V_CMP_GT_U16,  LCO_OPCODE_V_CMP_LE_U16,
   };
   for (unsigned n = 0; n < ARRAY_SIZE(aliases); ++n) {
      expect(count_program_opcode(&program, aliases[n]) == 0,
             "constant, signedness, and reverse aliases stay unselected");
   }
   expect(count_program_opcode(&program, LCO_OPCODE_V_MOV_IMM_B32) == 0 &&
             count_program_opcode(&program,
                                  LCO_OPCODE_V_CMP_IMM_EQ_F16) == 1,
          "arbitrary f16 constants use the immediate compare form");
   expect(count_program_opcode(&program, LCO_OPCODE_V_AND_IMM_B32) == 33 &&
             count_program_opcode(&program, LCO_OPCODE_S_AND_IMM_B32) == 0,
          "dynamic VGPR compare sources clear their unresolved high half");

   lco_program_finish(&program);
   ralloc_free(b.shader);

   nir_builder uniform = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO uniform 16-bit compare source masking");
   nir_def *uniform_left = nir_load_ubo(
      &uniform, 1, 32, nir_imm_int(&uniform, 0x40),
      nir_imm_int(&uniform, 4), .align_mul = 4, .range = 4);
   nir_def *uniform_right = nir_load_ubo(
      &uniform, 1, 32, nir_imm_int(&uniform, 0x40),
      nir_imm_int(&uniform, 8), .align_mul = 4, .range = 4);
   (void)nir_ieq(&uniform, nir_u2u16(&uniform, uniform_left),
                 nir_u2u16(&uniform, uniform_right));

   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(uniform.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select a uniform 16-bit compare with canonicalized sources");
   expect(count_program_opcode(&program, LCO_OPCODE_S_AND_IMM_B32) == 2 &&
             count_program_opcode(&program, LCO_OPCODE_V_AND_IMM_B32) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_EQ_I16) == 1,
          "uniform compare sources stay in SGPRs while clearing high bits");
   lco_program_finish(&program);
   ralloc_free(uniform.shader);
}

void
test_s5_16bit_immediate_compare_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO typed-S5 16-bit immediate compare selection");
   nir_def *value32 =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *value = nir_u2u16(&b, value32);
   nir_def *f = nir_imm_intN_t(&b, 0x3c00, 16);
   nir_def *i = nir_imm_intN_t(&b, 0x1234, 16);

   (void)nir_feq(&b, value, f);
   (void)nir_fneu(&b, value, f);
   (void)nir_fneo(&b, value, f);
   (void)nir_fequ(&b, value, f);
   (void)nir_ford(&b, value, f);
   (void)nir_funord(&b, value, f);
   (void)nir_fge(&b, value, f);
   (void)nir_fge(&b, f, value);
   (void)nir_flt(&b, value, f);
   (void)nir_flt(&b, f, value);
   (void)nir_fgeu(&b, value, f);
   (void)nir_fgeu(&b, f, value);
   (void)nir_fltu(&b, value, f);
   (void)nir_fltu(&b, f, value);

   (void)nir_ieq(&b, value, i);
   (void)nir_ine(&b, value, i);
   (void)nir_ige(&b, value, i);
   (void)nir_ige(&b, i, value);
   (void)nir_ilt(&b, value, i);
   (void)nir_ilt(&b, i, value);
   (void)nir_uge(&b, value, i);
   (void)nir_uge(&b, i, value);
   (void)nir_ult(&b, value, i);
   (void)nir_ult(&b, i, value);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select every distinguishable S5 16-bit immediate compare from NIR");
   static const enum lco_opcode selected[] = {
      LCO_OPCODE_V_CMP_IMM_EQ_F16,
      LCO_OPCODE_V_CMP_IMM_NEQ_F16,
      LCO_OPCODE_V_CMP_IMM_LG_F16,
      LCO_OPCODE_V_CMP_IMM_NLG_F16,
      LCO_OPCODE_V_CMP_IMM_O_F16,
      LCO_OPCODE_V_CMP_IMM_U_F16,
      LCO_OPCODE_V_CMP_IMM_GE_F16,
      LCO_OPCODE_V_CMP_IMM_LE_F16,
      LCO_OPCODE_V_CMP_IMM_LT_F16,
      LCO_OPCODE_V_CMP_IMM_GT_F16,
      LCO_OPCODE_V_CMP_IMM_NLT_F16,
      LCO_OPCODE_V_CMP_IMM_NGT_F16,
      LCO_OPCODE_V_CMP_IMM_NGE_F16,
      LCO_OPCODE_V_CMP_IMM_NLE_F16,
      LCO_OPCODE_V_CMP_IMM_EQ_I16,
      LCO_OPCODE_V_CMP_IMM_LG_I16,
      LCO_OPCODE_V_CMP_IMM_GE_I16,
      LCO_OPCODE_V_CMP_IMM_LE_I16,
      LCO_OPCODE_V_CMP_IMM_LT_I16,
      LCO_OPCODE_V_CMP_IMM_GT_I16,
      LCO_OPCODE_V_CMP_IMM_GE_U16,
      LCO_OPCODE_V_CMP_IMM_LE_U16,
      LCO_OPCODE_V_CMP_IMM_LT_U16,
      LCO_OPCODE_V_CMP_IMM_GT_U16,
   };
   for (unsigned n = 0; n < ARRAY_SIZE(selected); ++n) {
      expect(count_program_opcode(&program, selected[n]) == 1,
             "each typed-S5 16-bit immediate compare has one NIR path");
   }
   static const enum lco_opcode aliases[] = {
      LCO_OPCODE_V_CMP_IMM_F_F16,   LCO_OPCODE_V_CMP_IMM_TRU_F16,
      LCO_OPCODE_V_CMP_IMM_F_I16,   LCO_OPCODE_V_CMP_IMM_TRU_I16,
      LCO_OPCODE_V_CMP_IMM_F_U16,   LCO_OPCODE_V_CMP_IMM_TRU_U16,
      LCO_OPCODE_V_CMP_IMM_EQ_U16,  LCO_OPCODE_V_CMP_IMM_LG_U16,
   };
   for (unsigned n = 0; n < ARRAY_SIZE(aliases); ++n) {
      expect(count_program_opcode(&program, aliases[n]) == 0,
             "constant predicates and untyped equality aliases stay unselected");
   }
   expect(count_program_opcode(&program, LCO_OPCODE_V_AND_IMM_B32) == 24 &&
             count_program_opcode(&program, LCO_OPCODE_S_AND_IMM_B32) == 0,
          "16-bit immediate compares clear the dynamic VGPR high half");
   expect(count_program_opcode(&program, LCO_OPCODE_V_MOV_IMM_B32) == 0,
          "16-bit immediate compares do not materialize their literal");

   lco_program_finish(&program);
   ralloc_free(b.shader);

   nir_builder uniform = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO uniform 16-bit immediate compare source");
   nir_def *uniform_value = nir_load_ubo(
      &uniform, 1, 32, nir_imm_int(&uniform, 0x40),
      nir_imm_int(&uniform, 4), .align_mul = 4, .range = 4);
   (void)nir_ieq(&uniform, nir_u2u16(&uniform, uniform_value),
                 nir_imm_intN_t(&uniform, 7, 16));

   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(uniform.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select a uniform 16-bit immediate compare");
   expect(count_program_opcode(&program, LCO_OPCODE_V_MOV_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_AND_IMM_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_AND_IMM_B32) == 0 &&
             count_program_opcode(&program,
                                  LCO_OPCODE_V_CMP_IMM_EQ_I16) == 1,
          "format-5 compare copies an SGPR source to a masked VGPR");
   lco_program_finish(&program);
   ralloc_free(uniform.shader);
}

void
test_s5_native_nir_preprocess(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO S5 native NIR preprocess");
   nir_def *left =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *right =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 1,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0 + 1);

   nir_def *finds = nir_iadd(
      &b, nir_ufind_msb(&b, left),
      nir_iadd(&b, nir_ifind_msb(&b, right), nir_find_lsb(&b, left)));
   nir_def *rotated =
      nir_ixor(&b, nir_urol(&b, left, right), nir_uror(&b, left, right));
   nir_def *multiply_add = nir_imad(&b, left, right, rotated);
   nir_def *integer = nir_iadd(&b, multiply_add, finds);
   nir_def *half = nir_f2f16_rtz(&b, nir_i2f32(&b, integer));
   nir_def *pair = nir_vec2(&b, left, right);
   nir_def *packed_signed = nir_pack_sint_2x16(&b, pair);
   nir_def *packed_unsigned = nir_pack_uint_2x16(&b, pair);
   nir_store_output(
      &b,
      nir_vec4(&b, nir_f2f32(&b, half), nir_i2f32(&b, packed_signed),
               nir_u2f32(&b, packed_unsigned), nir_imm_float(&b, 1.0)),
      nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_POS);

   lco_preprocess_nir(b.shader);

   bool scalar;
   expect(count_alu_instructions(b.impl, nir_op_ifind_msb, &scalar) == 0 &&
             count_alu_instructions(b.impl, nir_op_ufind_msb, &scalar) == 0 &&
             count_alu_instructions(b.impl, nir_op_find_lsb, &scalar) == 1 &&
             count_alu_instructions(b.impl, nir_op_uclz, &scalar) >= 2,
          "find-bit NIR lowers to the S5 count-leading-zero operation");
   expect(count_alu_instructions(b.impl, nir_op_imad, &scalar) == 1 &&
             count_alu_instructions(b.impl, nir_op_urol, &scalar) == 1 &&
             count_alu_instructions(b.impl, nir_op_uror, &scalar) == 1,
          "preprocessing preserves native 32-bit mad and rotates");
   /* The single hardware f32->f16 carrier rounds to nearest even, so an
    * explicit RTZ conversion is built during preprocessing from that carrier
    * plus the half-grid correction; it must not reach selection as an f2f16_rtz
    * op that the selector would silently map to RTNE. */
   expect(count_alu_instructions(b.impl, nir_op_f2f16_rtz, &scalar) == 0 &&
             count_alu_instructions(b.impl, nir_op_f2f16_rtne, &scalar) >= 1 &&
             count_alu_instructions(b.impl, nir_op_f2f32, &scalar) >= 1,
          "explicit RTZ f16 conversion lowers to the RTNE carrier plus a "
          "correction");
   expect(count_alu_instructions(b.impl, nir_op_pack_sint_2x16, &scalar) == 1 &&
             count_alu_instructions(b.impl, nir_op_pack_uint_2x16, &scalar) == 1,
          "reviewed signed and unsigned 2x16 packs survive preprocessing");

   struct lco_program program = {0};
   char error[160] = {0};
   enum lco_status sel_status =
      lco_select_program(b.shader, NULL, &program, error, sizeof(error));
   if (sel_status != LCO_SUCCESS)
      fprintf(stderr, "sel-status=%d err=%s\n", (int)sel_status, error);
   expect(sel_status == LCO_SUCCESS, "select preprocessed S5-native NIR");
   /* The explicit RTZ conversion widened into the RTNE carrier plus its
    * correction, so each direction appears twice: once for the correction and
    * once for the value the shader asked for. */
   expect(count_program_opcode(&program, LCO_OPCODE_V_CLZ_U32) >= 2 &&
             count_program_opcode(&program, LCO_OPCODE_V_MAD_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_ROTR_B32) == 2 &&
             count_program_opcode(&program, LCO_OPCODE_V_FCVT_F16_F32) >= 2 &&
             count_program_opcode(&program, LCO_OPCODE_V_FCVT_F32_F16) >= 2 &&
             count_program_opcode(&program, LCO_OPCODE_V_PACK_I16_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_PACK_U16_U32) == 1,
          "preprocessed NIR emits the reviewed S5 machine instructions");

   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_s5_ssbo_lowering(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO S5 SSBO lowering");
   nir_def *descriptor = nir_imm_int(&b, 0x40);
   for (unsigned components = 1; components <= 4; ++components) {
      const unsigned offset = (components - 1) * 0x20;
      nir_def *value = nir_load_ssbo(
         &b, components, 32, descriptor, nir_imm_int(&b, offset),
         .align_mul = 4);
      nir_store_ssbo(&b, value, descriptor, nir_imm_int(&b, 0x100 + offset),
                     .write_mask = BITFIELD_MASK(components), .align_mul = 4);
   }

   nir_def *four = nir_imm_ivec4(&b, 11, 22, 33, 44);
   nir_store_ssbo(&b, four, descriptor, nir_imm_int(&b, 0x200),
                  .write_mask = 0x6, .align_mul = 4);
   nir_def *three = nir_vec3(&b, nir_imm_int(&b, 55), nir_imm_int(&b, 66),
                             nir_imm_int(&b, 77));
   nir_store_ssbo(&b, three, descriptor, nir_imm_int(&b, 0x240),
                  .write_mask = 0x7, .align_mul = 4);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select bounded fragment SSBO loads and stores");
   expect(program.uses_ssbo && !program.uses_ubo,
          "SSBO selection reports independent resource metadata");
   expect(count_program_opcode(&program, LCO_OPCODE_LOAD_V_BUFF_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_V_BUFF_B64) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_V_BUFF_B96) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_V_BUFF_B128) == 1,
          "each reviewed vector buffer load width is selected");
   expect(count_program_opcode(&program, LCO_OPCODE_STORE_V_BUFF_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_STORE_V_BUFF_B64) == 2 &&
             count_program_opcode(&program, LCO_OPCODE_STORE_V_BUFF_B96) == 2 &&
             count_program_opcode(&program, LCO_OPCODE_STORE_V_BUFF_B128) == 1,
          "full and partial stores select the exact reviewed widths");
   expect(count_program_opcode(&program, LCO_OPCODE_P_PARALLELCOPY2) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_P_PARALLELCOPY3) == 1,
          "nonconsecutive store values acquire physical VGPR tuples");
   lco_program_finish(&program);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile bounded fragment SSBO loads and stores");
   expect(binary.info.uses_ssbo && !binary.info.uses_ubo,
          "compiled SSBO metadata remains distinct from UBO usage");
   bool found_partial_store = false;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      const uint32_t inst_hi = binary.code[i * LCO_INSTRUCTION_DWORDS + 1];
      found_partial_store |=
         (inst_hi & UINT32_C(0xfffff000)) == UINT32_C(0x29d85000) &&
         (inst_hi & UINT32_C(0xfff)) == UINT32_C(0x204);
   }
   expect(found_partial_store,
          "partial xy store advances UO12 to its first written component");

   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_s5_scalar_immediate_compare_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO typed-S5 scalar immediate compare selection");
   nir_def *uniform = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 4),
      .align_mul = 4, .range = 4);
   nir_def *other = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 8),
      .align_mul = 4, .range = 4);
   nir_def *literal = nir_imm_int(&b, 0x12345678);

   nir_def *canonical[] = {
      nir_ieq(&b, uniform, literal), nir_ine(&b, uniform, literal),
      nir_ige(&b, uniform, literal), nir_ilt(&b, uniform, literal),
      nir_uge(&b, uniform, literal), nir_ult(&b, uniform, literal),
   };
   nir_def *reversed[] = {
      nir_ieq(&b, literal, uniform), nir_ine(&b, literal, uniform),
      nir_ige(&b, literal, uniform), nir_ilt(&b, literal, uniform),
      nir_uge(&b, literal, uniform), nir_ult(&b, literal, uniform),
   };
   for (unsigned i = 0; i < ARRAY_SIZE(canonical); ++i) {
      (void)nir_b2i32(&b, canonical[i]);
      (void)nir_bcsel(&b, reversed[i], uniform, other);
   }
   nir_def *vector =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   (void)nir_bcsel(&b, canonical[0], vector, nir_imm_int(&b, 7));

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select every distinguishable S5 scalar immediate compare");
   expect(count_program_opcode(&program, LCO_OPCODE_S_CMP_IMM_EQ_I32) == 2 &&
              count_program_opcode(&program, LCO_OPCODE_S_CMP_IMM_NE_I32) == 2 &&
              count_program_opcode(&program, LCO_OPCODE_S_CMP_IMM_GE_I32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_S_CMP_IMM_GT_I32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_S_CMP_IMM_LE_I32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_S_CMP_IMM_LT_I32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_S_CMP_IMM_GE_U32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_S_CMP_IMM_GT_U32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_S_CMP_IMM_LE_U32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_S_CMP_IMM_LT_U32) == 1,
           "each typed-S5 scalar immediate compare has a canonical or "
           "reversed NIR selection");
   expect(count_program_opcode(&program, LCO_OPCODE_S_CMP_IMM_EQ_U32) == 0 &&
              count_program_opcode(&program, LCO_OPCODE_S_CMP_IMM_NE_U32) == 0,
           "unsigned equality aliases stay unselected");
   expect(count_program_opcode(&program, LCO_OPCODE_S_SELECT_B32) == 24,
          "each SCC predicate is preserved before later conversions and "
          "uniform data selects");
   unsigned preserved_scc = 0;
   for (size_t block = 0; block < program.block_count; ++block) {
      const struct lco_block *current = program.blocks[block];
      for (size_t i = 0; i + 1 < current->instruction_count; ++i) {
         const struct lco_instr *compare = current->instructions[i];
         const struct lco_instr *materialize = current->instructions[i + 1];
         if (lco_opcode_infos[compare->opcode].format !=
             LCO_FORMAT_SOP_IMM_COMPARE)
            continue;
         preserved_scc +=
            materialize->opcode == LCO_OPCODE_S_SELECT_B32 &&
            ((materialize->srcs[2].kind == LCO_INDEX_TEMP &&
              materialize->srcs[2].reg_class == LCO_REG_SCC &&
              materialize->srcs[2].value == compare->defs[0].value) ||
             (materialize->srcs[2].kind == LCO_INDEX_FIXED &&
              materialize->srcs[2].reg_class == LCO_REG_SCC &&
              materialize->srcs[2].value == 0x80));
      }
   }
   expect(preserved_scc == 12,
          "every scalar immediate compare saves SCC before another compare can clobber it");
   expect(count_program_opcode(&program, LCO_OPCODE_S_MOV_IMM_B32) <= 24 &&
              count_program_opcode(&program, LCO_OPCODE_V_CMP_IMM_EQ_I32) == 0,
          "register-register compare chains hoist their select constants "
          "into SGPRs (the carrier-verified scc,s,s shape); literal "
          "compares still encode directly");
   expect(count_program_opcode(&program, LCO_OPCODE_S_CMP_EQ_I32) == 0 &&
              count_program_opcode(&program, LCO_OPCODE_V_CMP_EQ_I32) == 0,
          "literal predicates do not fall back to register compares");
   expect(count_program_opcode(&program, LCO_OPCODE_V_CMP_LG_I32) == 7 &&
              count_program_opcode(&program, LCO_OPCODE_V_SELECT_B32) == 1,
          "scalar predicates rebuild SCC and one is bridged to a lane "
          "mask for nonuniform data");

   lco_program_finish(&program);
   ralloc_free(b.shader);

   nir_builder reg = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO register scalar compare negative");
   nir_def *left = nir_load_ubo(
      &reg, 1, 32, nir_imm_int(&reg, 0x40), nir_imm_int(&reg, 4),
      .align_mul = 4, .range = 4);
   nir_def *right = nir_load_ubo(
      &reg, 1, 32, nir_imm_int(&reg, 0x40), nir_imm_int(&reg, 8),
      .align_mul = 4, .range = 4);
   (void)nir_b2i32(&reg, nir_ieq(&reg, left, right));

   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(reg.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select register-only uniform compare");
   expect(count_program_opcode(&program, LCO_OPCODE_S_CMP_IMM_EQ_I32) == 0 &&
              count_program_opcode(&program, LCO_OPCODE_S_CMP_EQ_I32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_S_SELECT_B32) == 2,
          "register-only compares retain the materializing scalar form");
   lco_program_finish(&program);
   ralloc_free(reg.shader);
}

void
test_s5_immediate_alu_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO typed-S5 scalar and vector immediate ALU selection");
   nir_def *vector =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *uniform =
      nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 4),
                   .align_mul = 4, .range = 4);
   nir_def *integer = nir_imm_int(&b, 0x12345678);
   nir_def *floating = nir_imm_float(&b, 2.0f);

   (void)nir_iadd(&b, uniform, integer);
   (void)nir_isub(&b, uniform, integer);
   (void)nir_isub(&b, integer, uniform);
   (void)nir_imul(&b, uniform, integer);
   (void)nir_imul_high(&b, uniform, integer);
   (void)nir_umul_high(&b, uniform, integer);
   (void)nir_imin(&b, uniform, integer);
   (void)nir_umin(&b, uniform, integer);
   (void)nir_imax(&b, uniform, integer);
   (void)nir_umax(&b, uniform, integer);
   (void)nir_iand(&b, uniform, integer);
   (void)nir_ior(&b, uniform, integer);
   (void)nir_ixor(&b, uniform, integer);
   (void)nir_ishl(&b, integer, uniform);
   (void)nir_ishr(&b, integer, uniform);
   (void)nir_ushr(&b, integer, uniform);
   (void)nir_urol(&b, integer, uniform);
   (void)nir_uror(&b, integer, uniform);

   (void)nir_fadd(&b, vector, floating);
   (void)nir_fsub(&b, vector, floating);
   (void)nir_fsub(&b, floating, vector);
   (void)nir_fmul(&b, vector, floating);
   (void)nir_fmin(&b, vector, floating);
   (void)nir_fmax(&b, vector, floating);
   (void)nir_iadd(&b, vector, integer);
   (void)nir_isub(&b, vector, integer);
   (void)nir_isub(&b, integer, vector);
   (void)nir_imul(&b, vector, integer);
   (void)nir_imul24(&b, vector, integer);
   (void)nir_umul24(&b, vector, integer);
   (void)nir_imul_high(&b, vector, integer);
   (void)nir_umul_high(&b, vector, integer);
   (void)nir_imin(&b, vector, integer);
   (void)nir_umin(&b, vector, integer);
   (void)nir_imax(&b, vector, integer);
   (void)nir_umax(&b, vector, integer);
   (void)nir_iand(&b, vector, integer);
   (void)nir_ior(&b, vector, integer);
   (void)nir_ixor(&b, vector, integer);
   (void)nir_ishl(&b, integer, vector);
   (void)nir_ishr(&b, integer, vector);
   (void)nir_ushr(&b, integer, vector);
   (void)nir_urol(&b, integer, vector);
   (void)nir_uror(&b, integer, vector);
   (void)nir_ldexp(&b, vector, nir_imm_int(&b, 2));
   (void)nir_pack_half_2x16_rtz_split(&b, vector, floating);
   nir_def *pair = nir_vec2(&b, vector, nir_imm_int(&b, 7));
   (void)nir_pack_sint_2x16(&b, pair);
   (void)nir_pack_uint_2x16(&b, pair);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select the typed-S5 immediate ALU batch from standard NIR");

   static const struct {
      enum lco_opcode opcode;
      unsigned count;
   } expected[] = {
      {LCO_OPCODE_S_ADD_IMM_I32, 1},
      {LCO_OPCODE_S_AND_IMM_B32, 1},
      {LCO_OPCODE_S_MAX_IMM_I32, 1},
      {LCO_OPCODE_S_MAX_IMM_U32, 1},
      {LCO_OPCODE_S_MIN_IMM_I32, 1},
      {LCO_OPCODE_S_MIN_IMM_U32, 1},
      {LCO_OPCODE_S_MUL_HI_IMM_I32, 1},
      {LCO_OPCODE_S_MUL_HI_IMM_U32, 1},
      {LCO_OPCODE_S_MUL_IMM_I32, 1},
      {LCO_OPCODE_S_OR_IMM_B32, 1},
      {LCO_OPCODE_S_ROTRREV_IMM_B32, 2},
      {LCO_OPCODE_S_SLLREV_IMM_B32, 1},
      {LCO_OPCODE_S_SRAREV_IMM_B32, 1},
      {LCO_OPCODE_S_SRLREV_IMM_B32, 1},
      {LCO_OPCODE_S_SUB_IMM_I32, 1},
      {LCO_OPCODE_S_SUBREV_IMM_I32, 1},
      {LCO_OPCODE_S_XOR_IMM_B32, 1},
      {LCO_OPCODE_V_ADD_F32, 1},
      {LCO_OPCODE_V_ADD_IMM_U32, 1},
      {LCO_OPCODE_V_AND_IMM_B32, 1},
      {LCO_OPCODE_V_LDEXP_F32, 1},
      {LCO_OPCODE_V_MAX_F32, 1},
      {LCO_OPCODE_V_MAX_IMM_I32, 1},
      {LCO_OPCODE_V_MAX_IMM_U32, 1},
      {LCO_OPCODE_V_MIN_F32, 1},
      {LCO_OPCODE_V_MIN_IMM_I32, 1},
      {LCO_OPCODE_V_MIN_IMM_U32, 1},
      {LCO_OPCODE_V_MUL24_IMM_I32, 1},
      {LCO_OPCODE_V_MUL24_IMM_U32, 1},
      {LCO_OPCODE_V_MUL_HI_IMM_I32, 1},
      {LCO_OPCODE_V_MUL_HI_IMM_U32, 1},
      {LCO_OPCODE_V_MUL_F32, 1},
      {LCO_OPCODE_V_MUL_IMM_I32, 1},
      {LCO_OPCODE_V_OR_IMM_B32, 1},
      {LCO_OPCODE_V_PACK_F16RTZ_F32, 1},
      {LCO_OPCODE_V_PACK_IMM_I16_I32, 1},
      {LCO_OPCODE_V_PACK_IMM_U16_U32, 1},
      {LCO_OPCODE_V_ROTRREV_IMM_B32, 2},
      {LCO_OPCODE_V_SLLREV_IMM_B32, 1},
      {LCO_OPCODE_V_SRAREV_IMM_B32, 1},
      {LCO_OPCODE_V_SRLREV_IMM_B32, 1},
      {LCO_OPCODE_V_SUB_F32, 2},
      {LCO_OPCODE_V_SUB_IMM_U32, 1},
      {LCO_OPCODE_V_SUBREV_IMM_U32, 1},
      {LCO_OPCODE_V_XOR_IMM_B32, 1},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(expected); ++i) {
      expect(count_program_opcode(&program, expected[i].opcode) ==
                expected[i].count,
             "each typed-S5 immediate machine opcode is selected");
   }
   expect(count_program_opcode(&program, LCO_OPCODE_S_AND_B32) == 5 &&
             count_program_opcode(&program, LCO_OPCODE_V_AND_B32) == 5 &&
             count_program_opcode(&program, LCO_OPCODE_S_INEG_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_INEG_I32) == 1,
          "immediate shifts and rotates preserve explicit NIR count masking");

   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_s5_scalar_immediate_compile(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO scalar immediate ALU compile");
   nir_def *uniform =
      nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 4),
                   .align_mul = 4, .range = 4);
   nir_def *sum = nir_iadd(&b, uniform, nir_imm_int(&b, 65));
   nir_def *difference =
      nir_isub(&b, nir_imm_int(&b, 0x12345678), uniform);
   nir_def *minimum =
      nir_umin(&b, uniform, nir_imm_int(&b, 0xffffffff));
   nir_def *shifted = nir_ishl(&b, nir_imm_int(&b, 1), uniform);
   nir_store_output(&b, nir_vec4(&b, sum, difference, minimum, shifted),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile scalar immediate ALU through RA, packing, and export");
   expect(binary.info.uses_ubo && binary.info.num_sgprs >= 6 &&
             binary.info.export_channels == 2,
          "compiled scalar immediate path retains ABI resource metadata");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_s5_scalar_compare_compile(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO scalar compare and select compile");
   nir_def *left = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 4),
      .align_mul = 4, .range = 4);
   nir_def *right = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 8),
      .align_mul = 4, .range = 4);
   nir_def *equal = nir_b2i32(&b, nir_ieq(&b, left, right));
   nir_def *signed_less = nir_b2i32(&b, nir_ilt(&b, left, right));
   nir_def *unsigned_ge = nir_b2i32(&b, nir_uge(&b, left, right));
   nir_def *different = nir_b2i32(&b, nir_ine(&b, left, right));
   nir_store_output(
      &b, nir_vec4(&b, equal, signed_less, unsigned_ge, different),
      nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_uint32,
      .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile scalar compare/select through RA and packing");
   unsigned eq_count = 0, gt_count = 0, ge_u_count = 0, ne_count = 0,
            select_count = 0;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      const uint32_t hi = binary.code[i * 2 + 1];
      eq_count += hi == 0x00000038;
      gt_count += hi == 0x0000003a;
      ge_u_count += hi == 0x00000041;
      ne_count += hi == 0x00000039;
      select_count += hi == 0x00000036;
   }
   expect(eq_count == 1 && gt_count == 1 && ge_u_count == 1 &&
             ne_count == 1 && select_count == 8,
          "final binary retains materializing scalar compares and selects");
   expect(binary.info.uses_ubo && binary.info.export_channels == 2,
          "scalar compare compile retains fragment ABI metadata");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}
