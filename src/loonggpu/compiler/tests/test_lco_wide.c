/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Wide (64-bit) selection tests. */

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
test_wide_f64_pack(void)
{
   char error[160];
   struct lg200_instruction encoding;

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } binary[] = {
      {LCO_OPCODE_V_ADD_F64, 0x10600000},
      {LCO_OPCODE_V_MUL_F64, 0x10604000},
      {LCO_OPCODE_V_MIN_F64, 0x1060c000},
      {LCO_OPCODE_V_MAX_F64, 0x10610000},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(binary); ++i) {
      struct lco_instr *instruction = lco_instr_create(binary[i].opcode);
      expect(instruction &&
                 lco_instr_set_def(instruction, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
                 lco_instr_set_def(instruction, 1, lco_fixed(LCO_REG_VGPR, 5)) &&
                 lco_instr_set_src(instruction, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
                 lco_instr_set_src(instruction, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
                 lco_instr_set_src(instruction, 2, lco_fixed(LCO_REG_VGPR, 2)) &&
                 lco_instr_set_src(instruction, 3, lco_fixed(LCO_REG_VGPR, 3)) &&
                 lco_pack_instruction(instruction, &encoding, error,
                                      sizeof(error)),
             "pack a 64-bit binary ALU pair form");
      expect(encoding.inst_lo == 0x04000200 &&
                 encoding.inst_hi == (binary[i].inst_hi | 0x00000009) &&
                 (encoding.inst_hi & 0xffffc000) == binary[i].inst_hi,
             "64-bit pair selectors hold the pair base and fixed bits match");
      free(instruction);
   }

   struct lco_instr *inline_zero = lco_instr_create(LCO_OPCODE_V_ADD_F64);
   expect(inline_zero &&
              lco_instr_set_def(inline_zero, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
              lco_instr_set_def(inline_zero, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
              lco_instr_set_src(inline_zero, 0, lco_constant(0)) &&
              lco_instr_set_src(inline_zero, 1, lco_constant(0)) &&
              lco_instr_set_src(inline_zero, 2, lco_fixed(LCO_REG_VGPR, 0)) &&
              lco_instr_set_src(inline_zero, 3, lco_fixed(LCO_REG_VGPR, 1)) &&
              lco_pack_instruction(inline_zero, &encoding, error,
                                   sizeof(error)),
          "pack a 64-bit source as one replicated inline constant");
   expect(encoding.inst_lo == 0x00000066 && encoding.inst_hi == 0x10600008,
          "the reviewed seed form replicates inline zero across the pair");
   free(inline_zero);

   struct lco_instr *fma = lco_instr_create(LCO_OPCODE_V_FMA_F64);
   expect(fma &&
              lco_instr_set_def(fma, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
              lco_instr_set_def(fma, 1, lco_fixed(LCO_REG_VGPR, 5)) &&
              lco_instr_set_src(fma, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
              lco_instr_set_src(fma, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
              lco_instr_set_src(fma, 2, lco_fixed(LCO_REG_VGPR, 2)) &&
              lco_instr_set_src(fma, 3, lco_fixed(LCO_REG_VGPR, 3)) &&
              lco_instr_set_src(fma, 4, lco_fixed(LCO_REG_VGPR, 6)) &&
              lco_instr_set_src(fma, 5, lco_fixed(LCO_REG_VGPR, 7)) &&
              lco_pack_instruction(fma, &encoding, error, sizeof(error)),
          "pack a 64-bit ternary fma pair form");
   expect(encoding.inst_lo == 0x04060200 &&
              (encoding.inst_hi & 0xffffc000) == 0x10608000,
          "fma pair selectors hold all three pair bases");
   free(fma);

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } wide_dst[] = {
      {LCO_OPCODE_V_FCVT_F64_F32, 0x10258000},
      {LCO_OPCODE_V_FCVT_F64_I32, 0x10244000},
      {LCO_OPCODE_V_FCVT_F64_U32, 0x10248000},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(wide_dst); ++i) {
      struct lco_instr *instruction = lco_instr_create(wide_dst[i].opcode);
      expect(instruction &&
                 lco_instr_set_def(instruction, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
                 lco_instr_set_def(instruction, 1, lco_fixed(LCO_REG_VGPR, 5)) &&
                 lco_instr_set_src(instruction, 0, lco_fixed(LCO_REG_SGPR, 5)) &&
                 lco_pack_instruction(instruction, &encoding, error,
                                      sizeof(error)),
             "pack a widening 64-bit conversion");
      expect(encoding.inst_lo == 0x04000005 &&
                 (encoding.inst_hi & 0xffffc000) == wide_dst[i].inst_hi,
             "widening conversion holds the single source and pair result");
      free(instruction);
   }

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } wide_src[] = {
      {LCO_OPCODE_V_FCVT_F32_F64, 0x10254000},
      {LCO_OPCODE_V_FCVT_I32_F64, 0x1024c000},
      {LCO_OPCODE_V_FCVT_U32_F64, 0x10250000},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(wide_src); ++i) {
      struct lco_instr *instruction = lco_instr_create(wide_src[i].opcode);
      expect(instruction &&
                 lco_instr_set_def(instruction, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
                 lco_instr_set_src(instruction, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
                 lco_instr_set_src(instruction, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
                 lco_pack_instruction(instruction, &encoding, error,
                                      sizeof(error)),
             "pack a narrowing 64-bit conversion");
      expect(encoding.inst_lo == 0x04000000 &&
                 (encoding.inst_hi & 0xffffc000) == wide_src[i].inst_hi,
             "narrowing conversion holds the pair source and single result");
      free(instruction);
   }

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } compares[] = {
      {LCO_OPCODE_V_CMP_EQ_F64, 0x10508000},
      {LCO_OPCODE_V_CMP_NEQ_F64, 0x10534000},
      {LCO_OPCODE_V_CMP_LT_F64, 0x10504000},
      {LCO_OPCODE_V_CMP_GE_F64, 0x10518000},
      {LCO_OPCODE_V_CMP_EQ_I64, 0x10548000},
      {LCO_OPCODE_V_CMP_LG_I64, 0x10554000},
      {LCO_OPCODE_V_CMP_LT_I64, 0x10544000},
      {LCO_OPCODE_V_CMP_GE_I64, 0x10558000},
      {LCO_OPCODE_V_CMP_EQ_U64, 0x10568000},
      {LCO_OPCODE_V_CMP_LG_U64, 0x10574000},
      {LCO_OPCODE_V_CMP_LT_U64, 0x10564000},
      {LCO_OPCODE_V_CMP_GE_U64, 0x10578000},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(compares); ++i) {
      struct lco_instr *instruction = lco_instr_create(compares[i].opcode);
      expect(instruction &&
                 lco_instr_set_def(instruction, 0,
                                   lco_fixed(LCO_REG_LANE_MASK, 0x7c)) &&
                 lco_instr_set_src(instruction, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
                 lco_instr_set_src(instruction, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
                 lco_instr_set_src(instruction, 2, lco_fixed(LCO_REG_VGPR, 2)) &&
                 lco_instr_set_src(instruction, 3, lco_fixed(LCO_REG_VGPR, 3)) &&
                 lco_pack_instruction(instruction, &encoding, error,
                                      sizeof(error)),
             "pack a 64-bit compare pair form");
      expect(encoding.inst_lo == 0x7c000200 &&
                 (encoding.inst_hi & 0xffffc000) == compares[i].inst_hi,
             "64-bit compare holds pair sources and a lane-mask result");
      free(instruction);
   }

   struct lco_instr *odd_pair = lco_instr_create(LCO_OPCODE_V_ADD_F64);
   expect(odd_pair &&
              lco_instr_set_def(odd_pair, 0, lco_fixed(LCO_REG_VGPR, 3)) &&
              lco_instr_set_def(odd_pair, 1, lco_fixed(LCO_REG_VGPR, 4)) &&
              lco_instr_set_src(odd_pair, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
              lco_instr_set_src(odd_pair, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
              lco_instr_set_src(odd_pair, 2, lco_fixed(LCO_REG_VGPR, 2)) &&
              lco_instr_set_src(odd_pair, 3, lco_fixed(LCO_REG_VGPR, 3)) &&
              !lco_pack_instruction(odd_pair, &encoding, error, sizeof(error)),
          "64-bit pair results must be even-aligned");
   free(odd_pair);

   struct lco_instr *unequal_const = lco_instr_create(LCO_OPCODE_V_ADD_F64);
   expect(unequal_const &&
              lco_instr_set_def(unequal_const, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
              lco_instr_set_def(unequal_const, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
              lco_instr_set_src(unequal_const, 0, lco_constant(0)) &&
              lco_instr_set_src(unequal_const, 1, lco_constant(1)) &&
              lco_instr_set_src(unequal_const, 2, lco_fixed(LCO_REG_VGPR, 0)) &&
              lco_instr_set_src(unequal_const, 3, lco_fixed(LCO_REG_VGPR, 1)) &&
              !lco_pack_instruction(unequal_const, &encoding, error,
                                    sizeof(error)),
          "unequal pair constants are not inline-replicated");
   free(unequal_const);
}

void
test_wide_f64_unary_pack(void)
{
   char error[160];
   struct lg200_instruction encoding;

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } unary[] = {
      {LCO_OPCODE_V_SQRT_F64, 0x10628000},
      {LCO_OPCODE_V_RCP_F64, 0x10620000},
      {LCO_OPCODE_V_RSQ_F64, 0x10624000},
      {LCO_OPCODE_V_FLOOR_F64, 0x10630000},
      {LCO_OPCODE_V_CEIL_F64, 0x10634000},
      {LCO_OPCODE_V_FRACT_F64, 0x1062c000},
      {LCO_OPCODE_V_TRUNC_F64, 0x1063c000},
      {LCO_OPCODE_V_RNDNE_F64, 0x10638000},
      {LCO_OPCODE_V_FREXP_MANT_F64, 0x1061c000},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(unary); ++i) {
      struct lco_instr *instruction = lco_instr_create(unary[i].opcode);
      expect(instruction &&
                 lco_instr_set_def(instruction, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
                 lco_instr_set_def(instruction, 1, lco_fixed(LCO_REG_VGPR, 5)) &&
                 lco_instr_set_src(instruction, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
                 lco_instr_set_src(instruction, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
                 lco_pack_instruction(instruction, &encoding, error,
                                      sizeof(error)),
             "pack a 64-bit unary pair form");
   if (!(encoding.inst_lo == 0x04000000 &&
         (encoding.inst_hi & 0xffffc000) == unary[i].inst_hi))
      fprintf(stderr, "unary %u: lo=%08x hi=%08x anchor=%08x\n", i,
              encoding.inst_lo, encoding.inst_hi, unary[i].inst_hi);
   expect(encoding.inst_lo == 0x04000000 &&
              (encoding.inst_hi & 0xffffc000) == unary[i].inst_hi,
          "64-bit unary holds one pair source and pair result");
      free(instruction);
   }

   struct lco_instr *exp = lco_instr_create(LCO_OPCODE_V_FREXP_EXP_I32_F64);
   expect(exp &&
              lco_instr_set_def(exp, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
              lco_instr_set_src(exp, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
              lco_instr_set_src(exp, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
              lco_pack_instruction(exp, &encoding, error, sizeof(error)),
          "pack the f64 exponent extraction form");
   expect(encoding.inst_lo == 0x04000000 &&
              (encoding.inst_hi & 0xffffc000) == 0x10618000,
          "f64 exponent extraction holds a pair source and single result");
   free(exp);
}

void
test_wide_shift_pack(void)
{
   char error[160];
   struct lg200_instruction encoding;

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } shifts[] = {
      {LCO_OPCODE_V_SLL_B64, 0x10640000},
      {LCO_OPCODE_V_SRL_B64, 0x10644000},
      {LCO_OPCODE_V_SRA_B64, 0x10648000},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(shifts); ++i) {
      struct lco_instr *instruction = lco_instr_create(shifts[i].opcode);
      expect(instruction &&
                 lco_instr_set_def(instruction, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
                 lco_instr_set_def(instruction, 1, lco_fixed(LCO_REG_VGPR, 5)) &&
                 lco_instr_set_src(instruction, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
                 lco_instr_set_src(instruction, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
                 lco_instr_set_src(instruction, 2, lco_fixed(LCO_REG_VGPR, 2)) &&
                 lco_pack_instruction(instruction, &encoding, error,
                                      sizeof(error)),
             "pack a 64-bit shift with a pair value and single count");
      expect(encoding.inst_lo == 0x04000200 &&
                 encoding.inst_hi == (shifts[i].inst_hi | 0x00000009) &&
                 (encoding.inst_hi & 0xffffc000) == shifts[i].inst_hi,
             "64-bit shift selectors hold the value pair base and single count");
      free(instruction);
   }

   struct lco_instr *inline_count = lco_instr_create(LCO_OPCODE_V_SLL_B64);
   expect(inline_count &&
              lco_instr_set_def(inline_count, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
              lco_instr_set_def(inline_count, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
              lco_instr_set_src(inline_count, 0, lco_constant(0)) &&
              lco_instr_set_src(inline_count, 1, lco_constant(0)) &&
              lco_instr_set_src(inline_count, 2, lco_fixed(LCO_REG_VGPR, 2)) &&
              lco_pack_instruction(inline_count, &encoding, error,
                                   sizeof(error)),
          "pack a 64-bit shift with an inline zero value pair");
   expect(encoding.inst_lo == 0x00000266 &&
              (encoding.inst_hi & 0xffffc000) == 0x10640000,
          "64-bit shift inline zero replicates across the value pair");
   free(inline_count);
}

void
test_wide_shift_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO 64-bit shift selection");
   nir_def *input =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *wide = nir_u2u64(&b, input);
   nir_def *shifted_left = nir_ishl(&b, wide, input);
   nir_def *shifted_right = nir_ushr(&b, shifted_left, input);
   nir_def *signed_shift = nir_ishr(&b, nir_i2i64(&b, input), input);
   nir_store_output(
      &b, nir_vec4(&b, nir_unpack_64_2x32_split_x(&b, shifted_right),
                   nir_unpack_64_2x32_split_y(&b, shifted_right),
                   nir_unpack_64_2x32_split_x(&b, signed_shift),
                   input),
      nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_VAR0);

   struct lco_program program = {0};
   char error[160] = {0};
   enum lco_status status = lco_select_program(
      b.shader, NULL, &program, error, sizeof(error));
   if (status != LCO_SUCCESS)
      fprintf(stderr, "select failed: %s\n", error);
   expect(status == LCO_SUCCESS,
          "select 64-bit shifts and integer widening from NIR");
   expect(count_program_opcode(&program, LCO_OPCODE_V_SLL_B64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_SRL_B64) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_SRA_B64) == 1,
          "64-bit NIR shifts select their reviewed pair forms");
   expect(count_program_opcode(&program, LCO_OPCODE_V_AND_IMM_B32) == 3 &&
              count_program_opcode(&program, LCO_OPCODE_V_SRA_B32) == 1,
          "shift counts are masked to six bits and sign extension uses sra");
   expect(count_program_opcode(&program, LCO_OPCODE_P_PARALLELCOPY2) == 2,
          "64-bit integer widening materializes aligned pairs");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}
