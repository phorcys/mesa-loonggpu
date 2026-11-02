/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* f64 selection tests. */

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

/* Defined in test_lco.c as non-static. */
unsigned count_program_opcode(const struct lco_program *program,
                              enum lco_opcode opcode);
unsigned count_gs_cut_payload_resets(const struct lco_program *program,
                                     unsigned sep_register);
unsigned count_emit_vertex(nir_shader *shader);

void
test_f64_alu_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO f64 ALU selection");
   nir_def *input =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *wide = nir_f2f64(&b, input);
   nir_def *one_point_five = nir_imm_double(&b, 1.5);
   nir_def *three = nir_imm_double(&b, 3.0);
   nir_def *sum = nir_fadd(&b, wide, one_point_five);
   nir_def *product = nir_fmul(&b, sum, three);
   nir_def *minimum = nir_fmin(&b, sum, product);
   nir_def *maximum = nir_fmax(&b, sum, product);
   nir_def *fused = nir_ffma(&b, sum, three, product);
   nir_def *equal = nir_b2i32(&b, nir_feq(&b, sum, product));
   nir_def *ordered = nir_b2i32(&b, nir_fge(&b, fused, maximum));
   nir_def *narrow = nir_f2f32(&b, minimum);
   nir_def *integer = nir_f2i32(&b, maximum);
   nir_def *unsigned_integer = nir_f2u32(&b, fused);
   nir_store_output(
      &b, nir_vec4(&b, equal, ordered, narrow, narrow), nir_imm_int(&b, 0),
      .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_VAR0);
   (void)integer;
   (void)unsigned_integer;

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
              LCO_SUCCESS,
          "select reviewed f64 ALU and conversions from NIR");
   expect(count_program_opcode(&program, LCO_OPCODE_V_FCVT_F64_F32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_ADD_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_MUL_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_MIN_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_MAX_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_FMA_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_CMP_EQ_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_CMP_GE_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_FCVT_F32_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_FCVT_I32_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_FCVT_U32_F64) == 1,
           "f64 arithmetic, conversion, and compare NIR selects pair forms");
   expect(count_program_opcode(&program, LCO_OPCODE_P_PARALLELCOPY2) == 3,
          "non-inline f64 constants materialize per use as aligned pairs");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_f64_compare_select_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO f64 predicate selection");
   nir_def *input =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *wide = nir_u2f64(&b, input);
   nir_def *other = nir_f2f64(&b, nir_imm_float(&b, 2.0f));
   (void)nir_b2i32(&b, nir_feq(&b, wide, other));
   (void)nir_b2i32(&b, nir_fneu(&b, wide, other));
   (void)nir_b2i32(&b, nir_flt(&b, wide, other));
   (void)nir_b2i32(&b, nir_fge(&b, wide, other));
   (void)nir_b2i32(&b, nir_ieq(&b, wide, other));
   (void)nir_b2i32(&b, nir_ine(&b, wide, other));
   (void)nir_b2i32(&b, nir_ilt(&b, wide, other));
   (void)nir_b2i32(&b, nir_ige(&b, wide, other));
   (void)nir_b2i32(&b, nir_ult(&b, wide, other));
   (void)nir_b2i32(&b, nir_uge(&b, wide, other));

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
              LCO_SUCCESS,
          "select every reviewed f64/i64/u64 compare predicate");
   expect(count_program_opcode(&program, LCO_OPCODE_V_CMP_EQ_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_CMP_NEQ_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_CMP_LT_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_CMP_GE_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_CMP_EQ_I64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_CMP_LG_I64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_CMP_LT_I64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_CMP_GE_I64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_CMP_LT_U64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_CMP_GE_U64) == 1,
           "f64 and 64-bit integer predicates select their pair compares");
   expect(count_program_opcode(&program, LCO_OPCODE_V_SELECT_B32) == 10,
          "64-bit compare lane masks feed 32-bit boolean conversion");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_f64_compile(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO f64 compile");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 1, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *wide = nir_f2f64(&b, input);
   nir_def *sum = nir_fadd(&b, wide, nir_imm_double(&b, 1.5));
   nir_def *narrow = nir_f2f32(&b, sum);
   nir_store_output(&b, nir_vec4(&b, narrow, narrow, narrow, narrow),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   const enum lco_status compile_status =
      lco_compile_shader_nir(b.shader, NULL, &binary);
   if (compile_status != LCO_SUCCESS)
      fprintf(stderr, "F64-COMPILE failed: %s (stage %d, failure %d)\n",
              binary.error, (int)binary.completed_stage, (int)binary.failure);
   expect(compile_status == LCO_SUCCESS,
          "compile f64 conversion and arithmetic to fragment export");
   unsigned widen = 0, add = 0, narrow_count = 0;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      const uint32_t hi = binary.code[i * 2 + 1];
      widen += (hi & 0xffffc000) == 0x10258000;
      add += (hi & 0xffffc000) == 0x10600000;
      narrow_count += (hi & 0xffffc000) == 0x10254000;
   }
   expect(widen == 1 && add == 1 && narrow_count == 1,
          "final binary retains exact f64 conversion and arithmetic words");
   expect(binary.info.num_vgprs >= 6 && binary.info.export_channels == 2,
          "f64 compile allocates aligned pairs and retains fragment ABI");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_f64_unary_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO f64 unary selection");
   nir_def *input =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *wide = nir_f2f64(&b, input);
   nir_def *root = nir_fsqrt(&b, wide);
   nir_def *reciprocal = nir_frcp(&b, root);
   nir_def *inverse_sqrt = nir_frsq(&b, reciprocal);
   nir_def *floored = nir_ffloor(&b, inverse_sqrt);
   nir_def *ceiled = nir_fceil(&b, floored);
   nir_def *fraction = nir_ffract(&b, ceiled);
   nir_def *truncated = nir_ftrunc(&b, fraction);
   nir_def *rounded = nir_fround_even(&b, truncated);
   nir_def *exponent = nir_frexp_exp(&b, rounded);
   nir_def *mantissa = nir_frexp_sig(&b, rounded);
   nir_store_output(
      &b, nir_vec4(&b, nir_f2f32(&b, mantissa), nir_f2f32(&b, rounded),
                   nir_f2f32(&b, truncated), exponent),
      nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_VAR0);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
              LCO_SUCCESS,
          "select reviewed f64 unary math and frexp from NIR");
   expect(count_program_opcode(&program, LCO_OPCODE_V_SQRT_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_RCP_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_RSQ_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_FLOOR_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_CEIL_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_FRACT_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_TRUNC_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_RNDNE_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_FREXP_EXP_I32_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_FREXP_MANT_F64) == 1,
           "f64 unary math and frexp select their pair forms");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_f64_ordered_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO f64 ordered compare");
   nir_def *input =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *left = nir_f2f64(&b, input);
   nir_def *right = nir_f2f64(&b, nir_imm_float(&b, 1.0f));
   (void)nir_b2i32(&b, nir_ford(&b, left, right));
   (void)nir_b2i32(&b, nir_funord(&b, left, right));

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
              LCO_SUCCESS,
          "select f64 ordered and unordered predicates");
   expect(count_program_opcode(&program, LCO_OPCODE_V_CMP_O_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_CMP_U_F64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_SELECT_B32) == 2,
          "f64 ordered predicates produce lane masks for boolean conversion");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_f64_unary_compile(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO f64 unary compile");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 1, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *wide = nir_f2f64(&b, input);
   nir_def *root = nir_fsqrt(&b, wide);
   nir_def *narrow = nir_f2f32(&b, root);
   nir_store_output(&b, nir_vec4(&b, narrow, narrow, narrow, narrow),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile f64 unary math to fragment export");
   unsigned widen = 0, root_count = 0, narrow_count = 0;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      const uint32_t hi = binary.code[i * 2 + 1];
      widen += (hi & 0xffffc000) == 0x10258000;
      root_count += (hi & 0xffffc000) == 0x10628000;
      narrow_count += (hi & 0xffffc000) == 0x10254000;
   }
   expect(widen == 1 && root_count == 1 && narrow_count == 1,
          "final binary retains exact f64 unary conversion and math words");
   expect(binary.info.export_channels == 2,
          "f64 unary compile retains fragment ABI metadata");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}
