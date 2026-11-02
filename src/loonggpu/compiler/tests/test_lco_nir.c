/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* NIR preprocessing and lowering tests. */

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
#include "lco_test_util.h"
#include "lco_test_shared.h"

void
test_empty_nir_jit(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO empty shader");
   struct lco_binary binary;
   const struct lco_compile_options options = {
      .validate_ir = true,
   };

   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          "compile empty NIR shader");
   /* Block 0 captures the incoming lane mask in an ordinary SGPR instead of
    * reading the state-dependent active-mask register back, so every shader
    * carries one extra scalar move in front of its exit. */
   expect(binary.instruction_count == 2 && binary.code_size == 16,
          "empty NIR emits the entry-mask capture and one termination");
   expect(binary.code[3] == 0x402e0000 && binary.code[2] == 0,
          "empty NIR exit encoding");
   expect(binary.info.stage == MESA_SHADER_FRAGMENT,
          "NIR stage propagated to shader info");

   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_constant_nir_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO constant shader");
   nir_imm_vec4(&b, 1.0, 2.0, 3.0, 4.0);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "1-4 component 32-bit load_const is selected");
   expect(program.block_count == 1 &&
             program.blocks[0]->instruction_count == 2 &&
             program_entry_mask_capture(&program),
          "unused constant adds no machine move beyond the entry-mask capture");

   dump_program("test_constant_nir_isel.program", &program);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_bitfield_nir_lowering(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO bitfield lowering");
   nir_def *base =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *insert =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 1,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0 + 1);
   nir_def *offset =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 2,
                     .component = 0, .dest_type = nir_type_int32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0 + 2);
   nir_def *bits =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 3,
                     .component = 0, .dest_type = nir_type_int32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0 + 3);
   nir_def *unsigned_extract =
      nir_ubitfield_extract(&b, base, offset, bits);
   nir_def *signed_extract = nir_ibitfield_extract(&b, base, offset, bits);
   nir_def *inserted = nir_bitfield_insert(&b, base, insert, offset, bits);
   nir_store_output(&b,
                    nir_vec4(&b, unsigned_extract, signed_extract, inserted,
                             nir_imm_int(&b, 1)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);

   lco_preprocess_nir(b.shader);
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "lower high-level NIR bitfield operations before selection");
   expect(count_program_opcode(&program, LCO_OPCODE_V_BFE_U32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_BFE_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_BFM_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_BFI_B32) == 1,
          "NIR boundary lowering terminates in direct LG200 bitfield opcodes");

   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_bitfield_full_width_lowering(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO bitfield full width");
   nir_def *base =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *insert =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 1,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0 + 1);
   nir_def *offset = nir_imm_int(&b, 0);
   nir_def *bits = nir_imm_int(&b, 32);
   nir_def *unsigned_extract = nir_ubitfield_extract(&b, base, offset, bits);
   nir_def *signed_extract = nir_ibitfield_extract(&b, base, offset, bits);
   nir_def *inserted = nir_bitfield_insert(&b, base, insert, offset, bits);
   nir_store_output(&b,
                    nir_vec4(&b, unsigned_extract, signed_extract, inserted,
                             nir_imm_int(&b, 1)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);

   lco_preprocess_nir(b.shader);
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "lower full-width bitfield boundaries before LG200 selection");
   expect(count_program_opcode(&program, LCO_OPCODE_V_BFE_U32) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_V_BFE_I32) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_V_BFM_B32) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_V_BFI_B32) == 0,
          "full-width bitfields do not alias hardware width zero");

   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_standard_nir_normalization(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO standard normalization");
   nir_def *left =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *right =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 1,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0 + 1);
   nir_def *factor =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 2,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0 + 2);

   nir_def *interpolated = nir_flrp(&b, left, right, factor);
   nir_def *signed_half = nir_ihadd(&b, left, right);
   nir_def *unsigned_half = nir_uhadd(&b, left, right);
   nir_def *signed_rounded = nir_irhadd(&b, left, right);
   nir_def *unsigned_rounded = nir_urhadd(&b, left, right);
   nir_store_output(
      &b,
      nir_vec4(&b, interpolated, nir_iadd(&b, signed_half, unsigned_half),
               nir_iadd(&b, signed_rounded, unsigned_rounded),
               nir_imm_int(&b, 1)),
      nir_imm_int(&b, 0), .write_mask = 0xf,
      .io_semantics.location = VARYING_SLOT_POS);

   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "normalize flrp and integer half-add NIR to the LCO core");
   expect(count_program_opcode(&program, LCO_OPCODE_V_SRA_B32) >= 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_SRL_B32) >= 1 &&
             (count_program_opcode(&program, LCO_OPCODE_V_FMA_F32) >= 1 ||
              count_program_opcode(&program, LCO_OPCODE_V_MUL_F32) >= 1),
          "standard NIR lowering reaches direct shift and floating ALU ops");

   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_constant_output(mesa_shader_stage stage, unsigned location,
                     const char *name)
{
   nir_builder b =
      nir_builder_init_simple_shader(stage, &lco_nir_options, "%s", name);
   nir_store_output(&b, nir_imm_vec4(&b, 0.0, 0.0, 0.0, 1.0),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = location);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile constant output with immediate moves");
   if (stage == MESA_SHADER_VERTEX) {
      expect(binary.instruction_count == 10 && binary.code_size == 80 &&
                entry_mask_capture(&binary),
             "constant VS instruction count");
      expect(binary.code[3] == 0x50680000 && binary.code[2] == 0 &&
                binary.code[5] == 0x50680100 && binary.code[4] == 0 &&
                binary.code[7] == 0x50680200 && binary.code[6] == 0 &&
                binary.code[9] == 0x50680300 &&
                binary.code[8] == 0x3f800000 &&
                binary.code[11] == 0x3a800004 && binary.code[10] == 0 &&
                binary.code[15] == 0x33000004,
             "constant VS move and export words");
      expect(binary.info.num_vgprs == 4,
             "constant VS uses one consecutive output tuple");
   } else {
      char count_message[128];
      snprintf(count_message, sizeof(count_message),
               "constant FS instruction count (%zu instructions, %zu bytes)\n",
               binary.instruction_count, binary.code_size);
      /* 12 instructions, not 14: value numbering shares one zero
       * materialisation between the three zero channels instead of emitting one
       * per channel, and the peak drops from five VGPRs to three.  The 1.0
       * channel keeps its own materialisation (it is a different immediate). */
      expect(binary.instruction_count == 12 && binary.code_size == 96 &&
                entry_mask_capture(&binary),
             count_message);
      expect(binary.code[3] == 0x10098000 && binary.code[2] == 0x66 &&
                binary.code[5] == 0x50680100 &&
                binary.code[4] == 0x3f800000 &&
                binary.code[7] == 0x101a8009 &&
                binary.code[6] == 0x02000000 &&
                binary.code[8] == 0 &&
                binary.code[9] == 0x39c02002 &&
                binary.code[13] == 0x101a8009 &&
                binary.code[12] == 0x02000100 &&
                binary.code[15] == 0x39c02002 && binary.code[14] == 1 &&
                binary.code[19] == 0x33400002 && binary.code[18] == 0 &&
                binary.code[23] == 0x402e0000 && binary.code[22] == 0,
             "constant FS packs two half2 values and exports SIO1");
      expect(binary.info.num_vgprs == 3,
             "constant FS reserves materialization and packed registers");
      expect(binary.info.ps_input_addr == 0xf077 &&
                binary.info.ps_input_ena == 0x0020,
             "constant FS carries the captured launch input defaults");
   }
   expect(binary.info.export_channels ==
             (stage == MESA_SHADER_FRAGMENT ? 2 : 4),
          "constant output export metadata");

   dump_binary(name, &binary);
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_preprocessed_constant_expression(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO preprocessed constant expression");
   nir_def *sum =
      nir_fadd(&b, nir_imm_float(&b, 0.25), nir_imm_float(&b, 0.5));
   nir_store_output(&b,
                    nir_vec4(&b, sum, nir_imm_float(&b, 0.0),
                             nir_imm_float(&b, 0.0), nir_imm_float(&b, 1.0)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(b.shader);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile folded constant expression through immediate moves");
   /* 13 instructions: value numbering shares one of the two identical zero
    * materialisations the export needs. */
   expect(binary.instruction_count == 13 && entry_mask_capture(&binary) &&
             binary.code[2] == 0x3f400000,
          "constant expression folds before materialization");

   dump_binary("test_preprocessed_constant_expression.binary", &binary);
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_trig_nir_normalization(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO trigonometry normalization");
   nir_def *input =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *sine = nir_fsin(&b, input);
   nir_def *cosine = nir_fcos(&b, input);
   nir_store_output(&b,
                    nir_vec4(&b, sine, cosine, nir_imm_float(&b, 0.0),
                             nir_imm_float(&b, 1.0)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);

   lco_preprocess_nir(b.shader);

   bool scalar;
   expect(count_alu_instructions(b.impl, nir_op_fsin, &scalar) == 0 &&
             count_alu_instructions(b.impl, nir_op_fcos, &scalar) == 0 &&
             count_alu_instructions(b.impl, nir_op_fsin_normalized_2_pi,
                                    &scalar) == 1 &&
             count_alu_instructions(b.impl, nir_op_fcos_normalized_2_pi,
                                    &scalar) == 1,
          "radian sin and cos become normalized-cycle NIR operations");

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select normalized trigonometry NIR");
   expect(count_program_opcode(&program, LCO_OPCODE_V_FRACT_F32) == 2 &&
             count_program_opcode(&program, LCO_OPCODE_V_SIN_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_COS_F32) == 1,
          "normalized trigonometry follows the reviewed fract and SFU chain");

   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_extended_standard_nir_lowering(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO extended standard NIR lowering");
   nir_def *left =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *right =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 1,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0 + 1);
   nir_def *nonzero = nir_fadd(&b, right, nir_imm_float(&b, 1.0));

   nir_def *floating = nir_fadd(
      &b, nir_fsat(&b, left),
      nir_fadd(&b, nir_fmod(&b, left, nonzero),
               nir_fadd(&b, nir_frem(&b, left, nonzero),
                        nir_fsign(&b, left))));
   nir_def *carry = nir_iadd(&b, nir_uadd_carry(&b, left, right),
                             nir_usub_borrow(&b, left, right));
   nir_def *saturated = nir_iadd(
      &b, nir_uadd_sat(&b, left, right),
      nir_iadd(&b, nir_usub_sat(&b, left, right),
               nir_iadd(&b, nir_iadd_sat(&b, left, right),
                        nir_isub_sat(&b, left, right))));
   nir_def *extracted = nir_iadd(
      &b, nir_extract_u8(&b, left, nir_imm_int(&b, 2)),
      nir_extract_i16(&b, right, nir_imm_int(&b, 1)));
   nir_def *integer = nir_iadd(
      &b, carry,
      nir_iadd(&b, saturated, nir_iadd(&b, extracted, nir_isign(&b, left))));
   nir_store_output(&b,
                    nir_vec4(&b, floating, nir_i2f32(&b, integer),
                             nir_i2f32(&b, extracted),
                             nir_imm_float(&b, 1.0)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);

   lco_preprocess_nir(b.shader);

   static const nir_op lowered_ops[] = {
      nir_op_fsat,         nir_op_fmod,        nir_op_frem,
      nir_op_fsign,        nir_op_uadd_carry,  nir_op_usub_borrow,
      nir_op_uadd_sat,     nir_op_usub_sat,    nir_op_iadd_sat,
      nir_op_isub_sat,     nir_op_isign,       nir_op_extract_u8,
      nir_op_extract_i16,
   };
   bool all_lowered = true;
   for (unsigned i = 0; i < ARRAY_SIZE(lowered_ops); ++i) {
      bool scalar;
      all_lowered &=
         count_alu_instructions(b.impl, lowered_ops[i], &scalar) == 0;
   }
   expect(all_lowered,
          "standard numeric operations lower to the reviewed 32-bit core");
   expect(lco_nir_options.lower_insert_byte &&
             lco_nir_options.lower_insert_word,
          "late algebraic optimization cannot introduce unsupported inserts");

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select extended standard NIR lowering result");
   expect(count_program_opcode(&program, LCO_OPCODE_V_FLOOR_F32) >= 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_TRUNC_F32) >= 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_SELECT_B32) >= 1,
          "standard lowering terminates in reviewed native numeric opcodes");

   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_constant_control_flow_cleanup(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO constant CFG cleanup");

   nir_push_if(&b, nir_imm_false(&b));
   nir_def *dead = nir_load_vertex_id(&b);
   nir_def *dead_value = nir_vec4(&b, dead, dead, dead, dead);
   nir_push_else(&b, NULL);
   nir_def *live_value = nir_imm_vec4(&b, 0.0, 0.0, 0.0, 1.0);
   nir_pop_if(&b, NULL);
   nir_def *merged = nir_if_phi(&b, dead_value, live_value);
   nir_store_output(&b, merged, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);

   lco_preprocess_nir(b.shader);
   lco_preprocess_nir(b.shader);
   nir_index_blocks(b.impl);

   bool scalar_phi;
   expect(b.impl->num_blocks == 1,
          "constant branch is reduced to one NIR block");
   expect(count_phi_instructions(b.impl, &scalar_phi) == 0,
          "dead branch phi is removed");

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile cleaned constant-CFG shader");
   expect(binary.instruction_count == 10 && binary.info.num_vgprs == 4 &&
             entry_mask_capture(&binary),
          "dead unsupported branch is removed before tuple materialization");

   dump_binary("test_constant_control_flow_cleanup.binary", &binary);
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_algebraic_nir_cleanup(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO algebraic cleanup");
   nir_def *input =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *sum = nir_iadd(&b, input, nir_imm_int(&b, 0));
   nir_store_output(&b, sum, nir_imm_int(&b, 0), .write_mask = 0x1,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = VARYING_SLOT_VAR0);

   lco_preprocess_nir(b.shader);

   bool scalar_iadd;
   expect(count_alu_instructions(b.impl, nir_op_iadd, &scalar_iadd) == 0,
          "identity integer add is removed before isel");

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "algebraically simplified shader compiles with hardware vertex ID");

   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_scalar_nir_contract(void)
{
   expect(lco_nir_options.lower_to_scalar,
          "frontend is asked to produce scalar ALU");

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO scalar NIR contract");
   nir_def *input =
      nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *condition =
      nir_flt(&b, nir_channel(&b, input, 0), nir_imm_float(&b, 0.0));

   nir_push_if(&b, condition);
   nir_def *then_value =
      nir_fadd(&b, input, nir_imm_vec4(&b, 1.0, 2.0, 3.0, 4.0));
   nir_push_else(&b, NULL);
   nir_def *else_value =
      nir_fmul(&b, input, nir_imm_vec4(&b, 2.0, 3.0, 4.0, 5.0));
   nir_pop_if(&b, NULL);
   nir_def *merged = nir_if_phi(&b, then_value, else_value);
   nir_store_output(&b, merged, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);

   lco_preprocess_nir(b.shader);
   lco_preprocess_nir(b.shader);

   bool scalar_fadd;
   bool scalar_fmul;
   bool scalar_bcsel;
   bool scalar_constants;
   expect(count_alu_instructions(b.impl, nir_op_fadd, &scalar_fadd) == 4 &&
             scalar_fadd,
          "vector fadd is lowered to four scalar operations");
   expect(count_alu_instructions(b.impl, nir_op_fmul, &scalar_fmul) == 4 &&
             scalar_fmul,
          "vector fmul is lowered to four scalar operations");
   expect(b.impl->num_blocks == 1 &&
             count_phi_instructions(b.impl, &scalar_bcsel) == 0,
          "value-only control flow is flattened before isel");
   expect(count_alu_instructions(b.impl, nir_op_bcsel, &scalar_bcsel) == 4 &&
             scalar_bcsel,
          "vector phi is lowered to four scalar selects");
   expect(count_load_constants(b.impl, &scalar_constants) > 0 &&
             scalar_constants,
          "vector constants are reconstructed from scalar loads");

   struct lco_binary binary;
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          "compile flattened scalar select shader");

   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_compile_nir_rescalarization(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO variant rescalarization");
   nir_def *input =
      nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *sum =
      nir_fadd(&b, input, nir_imm_vec4(&b, 1.0, 2.0, 3.0, 4.0));
   nir_store_output(&b, sum, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile path accepts rescalarized vertex input");

   bool scalar_fadd;
   expect(count_alu_instructions(b.impl, nir_op_fadd, &scalar_fadd) == 4 &&
             scalar_fadd,
          "compile path rescalarizes vector ALU introduced by specialization");

   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_preprocessed_function_temp_gate(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO preprocessed function temp");
   const struct glsl_type *array_type =
      glsl_array_type(glsl_vec4_type(), 2, 0);
   nir_variable *source =
      nir_local_variable_create(b.impl, array_type, "source");
   nir_variable *destination =
      nir_local_variable_create(b.impl, array_type, "destination");
   nir_constant array_elements[2] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(array_elements); ++i) {
      array_elements[i].values[0].f32 = 0.25 * (i + 1);
      array_elements[i].values[1].f32 = 0.5;
      array_elements[i].values[2].f32 = 0.75;
      array_elements[i].values[3].f32 = 1.0;
   }
   nir_constant *element_ptrs[] = {&array_elements[0], &array_elements[1]};
   nir_constant initializer = {
      .num_elements = ARRAY_SIZE(element_ptrs),
      .elements = element_ptrs,
   };
   source->constant_initializer = &initializer;

   nir_copy_var(&b, destination, source);
   nir_deref_instr *output_value = nir_build_deref_array_imm(
      &b, nir_build_deref_var(&b, destination), 1);
   nir_store_output(&b, nir_load_deref(&b, output_value),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(b.shader);
   expect(exec_list_is_empty(&b.impl->locals),
          "function temporary variables are removed after SSA lowering");
   expect(b.shader->info.var_copies_lowered,
          "function temporary copies are fully lowered");

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile function-temp constant dataflow");
   /* 13 instructions, same folded immediate and the same move as before. */
   expect(binary.instruction_count == 13 && binary.code[2] == 0x3f000000 &&
             binary.code[3] == 0x50680000,
          "function-temp constants reach raw-literal materialization");

   dump_binary("test_preprocessed_function_temp_gate.binary", &binary);
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_scalar_ubo_load_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO scalar UBO loads");
   nir_def *descriptor = nir_imm_int(&b, 0x40);
   (void)nir_load_ubo(&b, 1, 32, descriptor, nir_imm_int(&b, 4),
                      .align_mul = 4, .range = 4);
   (void)nir_load_ubo(&b, 3, 32, descriptor, nir_imm_int(&b, 4),
                      .align_mul = 4, .range = 12);
   (void)nir_load_ubo(&b, 2, 32, descriptor, nir_imm_int(&b, 12),
                      .align_mul = 4, .range = 8);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select scalar, vec4-contained, and crossing UBO loads");
   expect(program.uses_ubo && !program.uses_ssbo,
          "scalar UBO selection reports independent resource metadata");
   expect(count_program_opcode(&program, LCO_OPCODE_LOAD_S_BUFF_W1) == 3 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_S_BUFF_W4) == 1,
          "UBO loads choose exact scalar or contained vec4 machine widths");
   /* Reusing a descriptor load within a block removes two descriptor fetches
    * here, and each fetched descriptor otherwise carries its own check: 6 -> 4.
    * The UBO load widths are unchanged. */
   expect(count_program_opcode(&program, LCO_OPCODE_CHECK) == 4,
          "each descriptor fetch and UBO load group is checked");
   const struct lco_instr *descriptor_load =
      first_program_opcode(&program, LCO_OPCODE_LOAD_S_FLAT_W4);
   expect(descriptor_load &&
             descriptor_load->srcs[2].kind == LCO_INDEX_CONSTANT &&
             descriptor_load->srcs[2].value == 0x40,
          "default UBO descriptors remain raw const-root byte offsets");
   lco_program_finish(&program);

   const struct lco_compile_options robust_options = {
      .validate_ir = true,
      .target.robust_ubo_access = true,
   };
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(b.shader, &robust_options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select constant UBO loads with Vulkan robustness");
   expect(count_program_opcode(&program, LCO_OPCODE_LOAD_S_BUFF_W1) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_S_BUFF_W4) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_V_BUFF_B32) == 6,
          "robust UBO loads use one descriptor-bounded dword load per component");
   expect(count_program_opcode(&program, LCO_OPCODE_V_CMP_LT_U32) == 6 &&
             count_program_opcode(&program, LCO_OPCODE_V_SELECT_B32) >= 6,
          "robust UBO components explicitly validate and zero their dword range");
   lco_program_finish(&program);

   /* Register-pressure retry (lco_compile_shader_nir): the same shader with
    * scalar_ubo_rows set must emit no four-register group, so the allocation
    * has no 4-alignment requirement and the scalar-load sink pass can move
    * every word independently to its reader. */
   const struct lco_compile_options scalar_options = {
      .validate_ir = true,
      .target.scalar_ubo_rows = true,
   };
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(b.shader, &scalar_options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select UBO loads with the scalar-row retry option");
   expect(count_program_opcode(&program, LCO_OPCODE_LOAD_S_BUFF_W4) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_S_BUFF_W1) == 6,
          "the scalar-row retry has no four-register UBO group");
   lco_program_finish(&program);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, &robust_options, &binary) ==
             LCO_SUCCESS,
          "compile robust constant UBO loads through packing");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);

   /* The window is the 20-bit constant offset the row actually encodes (UO20),
    * not a 16-bit one: a load that ends exactly at 64 KiB is legal
    * (test_ubo_scalar_offset_beyond_16_bits covers the accepted side), and only
    * one that spills the field is refused. */
   nir_builder overflow = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO UBO scalar window gate");
   (void)nir_load_ubo(&overflow, 2, 32, nir_imm_int(&overflow, 0),
                      nir_imm_int(&overflow, 0xffffc), .align_mul = 4,
                      .range = 8);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(overflow.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED &&
             strstr(error, "20-bit scalar-load window") != NULL,
          "UBO loads reject a component beyond the 20-bit offset field");
   lco_program_finish(&program);
   ralloc_free(overflow.shader);
}

/* A shader whose live scalar temporaries do not fit the 102-slot SGPR file.  A
 * 32-bit component-buffer read is 4 slots wide (load_s_buff_w4), so the count
 * is well past the file on purpose: this test only needs the allocator to
 * report SGPR exhaustion. */
static nir_shader *
build_sgpr_pressure_nir(unsigned loads)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO SGPR pressure");
   nir_def **values = calloc(loads ? loads : 1, sizeof(*values));
   for (unsigned i = 0; i < loads; ++i)
      values[i] = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                               nir_imm_int(&b, i * 4), .align_mul = 4,
                               .range = 4);
   /* Sum after every load: each value stays live from its definition to the
    * end of the shader, which is what puts the file under pressure.  Folding
    * each load into the running sum instead let the sink pass keep one value
    * live at a time and the shader compiled.
    *
    * The store between the loads and their uses is load-bearing: the scalar
    * load sink stops at a memory write (lco_load_hoist_blocker), so it cannot
    * walk the ubo loads down to the add that reads them.  Without it the sink
    * fires once the check placement runs after allocation (the load/check pair
    * travels together) and the same 200 loads compile in 15 SGPRs instead of
    * exhausting the file. */
   nir_store_ssbo(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                  nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
   nir_def *sum = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < loads; ++i)
      sum = nir_iadd(&b, sum, values[i]);
   free(values);
   nir_store_output(&b, sum, nir_imm_int(&b, 0), .write_mask = 1,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   return b.shader;
}

/* An SGPR-exhausted compile is rescued by two paths that run after the failed
 * attempt - scalar UBO rows and pressure rematerialization.  The binary records
 * whether they ran, so a driver log can tell a shader that compiled first time
 * from one that only compiled on its third attempt.  The test pins both halves:
 * the retries really fire on SGPR exhaustion, and the binary says so. */
void
test_sgpr_exhaustion_rescues(void)
{
   nir_shader *nir = build_sgpr_pressure_nir(200);
   struct lco_binary binary = {0};
   /* Only the rematerialization retry can be switched off; the scalar-row
    * retry has no knob, which is the point of the first assertion. */
   const struct lco_compile_options no_remat = {
      .disable_pressure_remat_retry = true,
   };
   const enum lco_status status =
      lco_compile_shader_nir(nir, &no_remat, &binary);
   expect(status != LCO_SUCCESS &&
             binary.failure == LCO_FAILURE_SGPR_EXHAUSTED,
          "200 wide component-buffer reads do not fit the SGPR file");
   expect(binary.rescues_attempted == LCO_RESCUE_SCALAR_UBO_ROWS &&
             binary.rescues_succeeded == LCO_RESCUE_NONE,
          "SGPR exhaustion really takes the scalar-UBO-row retry, and the "
          "binary records that it did not rescue the shader");
   lco_binary_finish(&binary);

   memset(&binary, 0, sizeof(binary));
   const struct lco_compile_options rescues = {0};
   (void)lco_compile_shader_nir(nir, &rescues, &binary);
   expect((binary.rescues_attempted & LCO_RESCUE_SCALAR_UBO_ROWS) != 0 &&
             (binary.rescues_attempted & LCO_RESCUE_PRESSURE_REMAT) != 0,
          "both exhaustion rescues are attempted before reporting failure");
   expect((binary.rescues_succeeded & ~binary.rescues_attempted) == 0,
          "a rescue cannot succeed without having been attempted");
   lco_binary_finish(&binary);
   ralloc_free(nir);
}

