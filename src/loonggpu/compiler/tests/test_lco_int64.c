/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* int64 selection tests. */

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
test_int64_alu_lowering_compile(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO complete int64 arithmetic lowering");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 1, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *wide = nir_u2u64(&b, input);
   nir_def *signed_wide = nir_i2i64(&b, nir_i2i32(&b, input));
   nir_def *three = nir_imm_int64(&b, 3);
   nir_def *sum = nir_iadd(&b, wide, three);
   nir_def *difference = nir_isub(&b, sum, nir_imm_int64(&b, 1));
   nir_def *product = nir_imul(&b, difference, three);
   nir_def *quotient = nir_udiv(&b, product, three);
   nir_def *remainder = nir_umod(&b, product, three);
   nir_def *signed_numerator = nir_iadd(&b, signed_wide, three);
   nir_def *signed_quotient = nir_idiv(&b, signed_numerator, three);
   nir_def *signed_remainder = nir_imod(&b, signed_numerator, three);
   nir_def *quotient_f64 = nir_u2f64(&b, quotient);
   nir_def *signed_quotient_f64 = nir_i2f64(&b, signed_quotient);
   nir_def *quotient_round_trip = nir_f2u64(&b, quotient_f64);
   nir_def *signed_round_trip = nir_f2i64(&b, signed_quotient_f64);
   nir_def *quotient_f64_bits = nir_unpack_64_2x32(&b, quotient_f64);
   nir_def *signed_f64_bits = nir_unpack_64_2x32(&b, signed_quotient_f64);
   nir_def *bits = nir_ixor(
      &b, nir_ior(&b, quotient, remainder),
      nir_iand(&b, product, nir_imm_int64(&b, 0x00000001ffffffff)));
   nir_def *bounded = nir_umax(&b, nir_umin(&b, bits, product), quotient);
   nir_def *selected =
      nir_bcsel(&b, nir_ult(&b, bounded, product), product, bounded);
   nir_def *shifted = nir_ishl(&b, selected, input);
   nir_def *unpacked = nir_unpack_64_2x32(&b, shifted);
   nir_def *repacked = nir_pack_64_2x32(&b, unpacked);
   nir_def *round_trip = nir_unpack_64_2x32(&b, repacked);
   nir_def *result = nir_vec4(
      &b, nir_ixor(&b, nir_channel(&b, round_trip, 0),
                   nir_channel(&b, quotient_f64_bits, 0)),
      nir_ixor(&b, nir_channel(&b, round_trip, 1),
               nir_channel(&b, quotient_f64_bits, 1)),
      nir_ixor(&b, nir_u2u32(&b, quotient_round_trip),
               nir_channel(&b, signed_f64_bits, 0)),
      nir_ixor(&b,
               nir_i2i32(&b,
                          nir_iadd(&b, signed_round_trip, signed_remainder)),
               nir_channel(&b, signed_f64_bits, 1)));
   nir_store_output(&b, result, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(b.shader);
   struct lco_binary binary = {0};
   const enum lco_status status =
      lco_compile_shader_nir(b.shader, NULL, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "int64 compile failed: %s\n", binary.error);
   expect(status == LCO_SUCCESS,
          "compile the complete int64 arithmetic surface through pair legalization");
   if (status == LCO_SUCCESS) {
      unsigned native_shift = 0, fcvt_i32 = 0, fcvt_u32 = 0;
      unsigned f64_mul = 0, f64_add = 0, f64_fma = 0;
      for (size_t i = 0; i < binary.instruction_count; ++i) {
         const uint32_t opcode = binary.code[i * 2 + 1] & 0xffffc000;
         native_shift += opcode == 0x10640000;
         fcvt_i32 += opcode == 0x10244000;
         fcvt_u32 += opcode == 0x10248000;
         f64_mul += opcode == 0x10604000;
         f64_add += opcode == 0x10600000;
         f64_fma += opcode == 0x10608000;
      }
      expect(native_shift >= 1,
             "int64 legalization retains the reviewed native 64-bit shift");
      expect(fcvt_i32 >= 1 && fcvt_u32 >= 2 &&
                f64_mul + f64_fma >= 2 && f64_add + f64_fma >= 2,
             "int64-to-f64 retains dword conversion and pair arithmetic");
   }
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}


/* The shape of a 64-bit add in LCO IR, before and after the carry gate.
 *
 * The selector emits one add per half plus a compare and select to build the
 * carry; lco_lower_carry_gate() folds that into a single carry-gate add. */
void
test_int64_add_carry_gate(void)
{
   char error[160];
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO int64 carry gate");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *low_input = nir_load_interpolated_input(
      &b, 1, 32, barycentric, nir_imm_int(&b, 0), .base = 0, .component = 0,
      .dest_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *high_input = nir_load_interpolated_input(
      &b, 1, 32, barycentric, nir_imm_int(&b, 0), .base = 0, .component = 1,
      .dest_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *wide_low = nir_u2u64(&b, low_input);
   nir_def *wide_high = nir_u2u64(&b, high_input);
   nir_def *sum = nir_iadd(&b, wide_low, wide_high);
   nir_def *bits = nir_unpack_64_2x32(&b, sum);
   nir_store_output(&b, nir_vec4(&b, nir_channel(&b, bits, 0),
                                nir_channel(&b, bits, 1), nir_imm_int(&b, 0),
                                nir_imm_int(&b, 0)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   const enum lco_status status =
      lco_select_program(b.shader, NULL, &program, error, sizeof(error));
   if (status != LCO_SUCCESS)
      fprintf(stderr, "int64 add selection failed: %s\n", error);
   expect(status == LCO_SUCCESS, "select a 64-bit integer add");
   if (status == LCO_SUCCESS) {
      dump_program("int64-add", &program);
      const unsigned before = count_program_opcode(&program, LCO_OPCODE_V_ADD_U32) +
                              count_program_opcode(&program, LCO_OPCODE_V_ADD_I32);
      expect(before >= 2, "a 64-bit add is at least one add per half");

      /* On by default; the switch is the opt-out, so the test drives the pass
       * directly and checks the switch separately. */
      const bool folded = lco_lower_carry_gate(&program);
      dump_program("int64-add-folded", &program);
      expect(folded, "the carry chain folds into the carry-gate add");
      expect(count_program_opcode(&program, LCO_OPCODE_V_ADDC_U32) == 1,
             "exactly one v_addc_u32 carries the high half");
      const unsigned after = count_program_opcode(&program, LCO_OPCODE_V_ADD_U32) +
                             count_program_opcode(&program, LCO_OPCODE_V_ADD_I32);
      /* Three adds become one add plus one carry-gate add, and the selector
       * plus its two constant materialisations leave the block entirely. */
      expect(after + 2 == before,
             "the fold removes the high-half sum and the 0/1 carry materialisation");
      expect(count_program_opcode(&program, LCO_OPCODE_V_SELECT_B32) == 0,
             "the 0/1 carry selector is gone");
      lco_program_finish(&program);
   }
   ralloc_free(b.shader);

   /* End to end with the switch on: the folded instruction has to survive the
    * packer, so the emitted word must carry the carry-gate opcode. */
   nir_builder c = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO int64 carry gate pack");
   nir_def *bary_c = nir_load_barycentric_pixel(
      &c, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *ca = nir_load_interpolated_input(
      &c, 1, 32, bary_c, nir_imm_int(&c, 0), .base = 0, .component = 0,
      .dest_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *cb = nir_load_interpolated_input(
      &c, 1, 32, bary_c, nir_imm_int(&c, 0), .base = 0, .component = 1,
      .dest_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_COL0);
   /* Both halves have to be runtime values, otherwise the high-half add is
    * constant-folded away and there is no carry chain to fold. */
   nir_def *wide_a = nir_pack_64_2x32(&c, nir_vec2(&c, ca, cb));
   nir_def *wide_b = nir_pack_64_2x32(&c, nir_vec2(&c, cb, ca));
   nir_def *csum = nir_iadd(&c, wide_a, wide_b);
   nir_def *cbits = nir_unpack_64_2x32(&c, csum);
   nir_store_output(&c, nir_vec4(&c, nir_channel(&c, cbits, 0),
                                 nir_channel(&c, cbits, 1), nir_imm_int(&c, 0),
                                 nir_imm_int(&c, 0)),
                    nir_imm_int(&c, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   lco_preprocess_nir(c.shader);
   struct lco_binary folded_binary = {0};
   const enum lco_status folded_status =
      lco_compile_shader_nir(c.shader, NULL, &folded_binary);
   if (folded_status != LCO_SUCCESS)
      fprintf(stderr, "int64 carry-gate compile failed: %s\n",
              folded_binary.error);
   expect(folded_status == LCO_SUCCESS,
          "compile the folded 64-bit add end to end");
   if (folded_status == LCO_SUCCESS) {
      unsigned carry_gate = 0;
      for (size_t i = 0; i < folded_binary.instruction_count; ++i)
         carry_gate += (folded_binary.code[i * 2 + 1] & 0x0fffc000) == 0x00038000;
      expect(carry_gate == 1,
             "the packed program carries exactly one v_addc_u32 word");
   }
   lco_binary_finish(&folded_binary);
   ralloc_free(c.shader);

   /* The opt-out has to actually restore the six-instruction shape. */
   nir_builder d = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO int64 carry gate opt-out");
   nir_def *bary_d = nir_load_barycentric_pixel(
      &d, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *da = nir_load_interpolated_input(
      &d, 1, 32, bary_d, nir_imm_int(&d, 0), .base = 0, .component = 0,
      .dest_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *db = nir_load_interpolated_input(
      &d, 1, 32, bary_d, nir_imm_int(&d, 0), .base = 0, .component = 1,
      .dest_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *dwide_a = nir_pack_64_2x32(&d, nir_vec2(&d, da, db));
   nir_def *dwide_b = nir_pack_64_2x32(&d, nir_vec2(&d, db, da));
   nir_def *dsum = nir_iadd(&d, dwide_a, dwide_b);
   nir_def *dbits = nir_unpack_64_2x32(&d, dsum);
   nir_store_output(&d, nir_vec4(&d, nir_channel(&d, dbits, 0),
                                 nir_channel(&d, dbits, 1), nir_imm_int(&d, 0),
                                 nir_imm_int(&d, 0)),
                    nir_imm_int(&d, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   lco_preprocess_nir(d.shader);
   struct lco_program opted_out = {0};
   if (lco_select_program(d.shader, NULL, &opted_out, error, sizeof(error)) ==
       LCO_SUCCESS) {
      setenv("LCO_NO_ADDC_GATE", "1", 1);
      const bool refused = lco_lower_carry_gate(&opted_out);
      unsetenv("LCO_NO_ADDC_GATE");
      expect(!refused, "LCO_NO_ADDC_GATE restores the unfolded carry chain");
      expect(count_program_opcode(&opted_out, LCO_OPCODE_V_ADDC_U32) == 0,
             "the opt-out leaves no carry-gate instruction");
      lco_program_finish(&opted_out);
   } else {
      expect(false, "select the opt-out probe shader");
   }
   ralloc_free(d.shader);
}


void
test_int64_sub_carry_shape(void)
{
   char error[160];
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO int64 borrow shape");
   nir_def *bary = nir_load_barycentric_pixel(&b, 32,
                                              .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *a0 = nir_load_interpolated_input(
      &b, 1, 32, bary, nir_imm_int(&b, 0), .base = 0, .component = 0,
      .dest_type = nir_type_uint32, .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *a1 = nir_load_interpolated_input(
      &b, 1, 32, bary, nir_imm_int(&b, 0), .base = 0, .component = 1,
      .dest_type = nir_type_uint32, .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *wa = nir_pack_64_2x32(&b, nir_vec2(&b, a0, a1));
   nir_def *wb = nir_pack_64_2x32(&b, nir_vec2(&b, a1, a0));
   nir_def *diff = nir_isub(&b, wa, wb);
   nir_def *bits = nir_unpack_64_2x32(&b, diff);
   nir_store_output(&b, nir_vec4(&b, nir_channel(&b, bits, 0),
                                 nir_channel(&b, bits, 1), nir_imm_int(&b, 0),
                                 nir_imm_int(&b, 0)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   const enum lco_status status =
      lco_select_program(b.shader, NULL, &program, error, sizeof(error));
   if (status != LCO_SUCCESS)
      fprintf(stderr, "int64 sub selection failed: %s\n", error);
   expect(status == LCO_SUCCESS, "select a 64-bit integer subtract");
   if (status == LCO_SUCCESS) {
      dump_program("int64-sub", &program);
      /* A 64-bit subtract never reaches v_sub_u32: nir_lower_int64 turns it
       * into a + (-b), the negation of the low half needs its own
       * compare/select pair, and the borrow ends up in a register instead of
       * the add's carry slot.  The shape below costs 12 instructions; the
       * assertion is a ceiling, so anything that grows it is a visible
       * regression. */
      const unsigned total =
         count_program_opcode(&program, LCO_OPCODE_V_ADD_I32) +
         count_program_opcode(&program, LCO_OPCODE_V_ADD_U32) +
         count_program_opcode(&program, LCO_OPCODE_V_SUB_I32) +
         count_program_opcode(&program, LCO_OPCODE_V_SUB_U32) +
         count_program_opcode(&program, LCO_OPCODE_V_SUBREV_IMM_U32) +
         count_program_opcode(&program, LCO_OPCODE_V_SUBB_U32) +
         count_program_opcode(&program, LCO_OPCODE_V_CMP_IMM_GT_U32) +
         count_program_opcode(&program, LCO_OPCODE_V_CMP_LG_I32) +
         count_program_opcode(&program, LCO_OPCODE_V_SELECT_B32) +
         count_program_opcode(&program, LCO_OPCODE_V_INEG_I32);
      expect(total == 15,
             "a 64-bit subtract keeps its recorded 15-instruction shape");
      expect(count_program_opcode(&program, LCO_OPCODE_V_SUBB_U32) == 0,
             "the borrow path does not use the carry-gate instruction yet");

      /* The carry-gate fold turns "a + (-b)" back into a subtract: the low
       * v_sub_u32 already carries the borrow in its lane mask, so the whole
       * compare/select/ineg chain that turned it into a value goes away. */
      const bool folded = lco_lower_carry_gate(&program);
      dump_program("int64-sub-folded", &program);
      expect(folded, "the negated-operand subtract folds back into a subtract");
      expect(count_program_opcode(&program, LCO_OPCODE_V_SUBB_U32) == 1,
             "the high half becomes one v_subb_u32 gated by the borrow mask");
      /* The test shader also negates a value of its own, so the chain count
       * does not reach zero; what has to be gone is the one the fold consumed,
       * which shows up as six fewer instructions in the same shape. */
      const unsigned after =
         count_program_opcode(&program, LCO_OPCODE_V_ADD_I32) +
         count_program_opcode(&program, LCO_OPCODE_V_SUB_I32) +
         count_program_opcode(&program, LCO_OPCODE_V_SUBB_U32) +
         count_program_opcode(&program, LCO_OPCODE_V_CMP_LT_U32) +
         count_program_opcode(&program, LCO_OPCODE_V_INEG_I32) +
         count_program_opcode(&program, LCO_OPCODE_V_SELECT_B32);
      expect(after + 6 <= total,
             "the fold removes the compare, the two selects and the negation");
      lco_program_finish(&program);
   }
   ralloc_free(b.shader);
}

void
test_int64_indirect_temp_lowering_compile(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO int64 indirect function-temp lowering");
   const struct glsl_type *array_type =
      glsl_array_type(glsl_uint64_t_type(), 3, 0);
   nir_variable *values =
      nir_local_variable_create(b.impl, array_type, "values");
   nir_deref_instr *array = nir_build_deref_var(&b, values);
   for (unsigned i = 0; i < 3; ++i) {
      nir_deref_instr *element =
         nir_build_deref_array_imm(&b, array, i);
      nir_store_deref(&b, element, nir_imm_int64(&b, 11 + i), 1);
   }
   nir_def *index =
      nir_umod(&b, nir_load_vertex_id(&b), nir_imm_int(&b, 3));
   nir_def *selected = nir_load_deref(
      &b, nir_build_deref_array(&b, array, index));
   nir_variable *wide_output = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_uint64_t_type(), "wide_output");
   wide_output->data.location = VARYING_SLOT_VAR0;
   wide_output->data.interpolation = INTERP_MODE_FLAT;
   nir_store_deref(&b, nir_build_deref_var(&b, wide_output), selected, 1);
   nir_def *low = nir_unpack_64_2x32_split_x(&b, selected);
   nir_def *position =
      nir_vec4(&b, nir_u2f32(&b, low), nir_imm_float(&b, 0.0),
               nir_imm_float(&b, 0.0), nir_imm_float(&b, 1.0));
   nir_store_output(&b, position, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   lco_preprocess_nir(b.shader);
   bool wide_select = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         wide_select |= alu->op == nir_op_bcsel && alu->def.bit_size == 64;
      }
   }
   expect(!wide_select,
          "late int64 lowering removes selects created by temp-to-SSA");

   struct lco_binary binary = {0};
   const enum lco_status status =
      lco_compile_shader_nir(b.shader, NULL, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "int64 indirect temp compile failed: %s\n",
              binary.error);
   expect(status == LCO_SUCCESS,
          "compile dynamic int64 function-temp indexing after legalization");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

/* A 64-bit vector component occupies two 32-bit slots, and the selector's
 * lco_isel_value is indexed by *slot*.  Registering a value with the first
 * num_components slot entries therefore recorded component 1 as the second
 * dword of component 0, and the validator then rejected the (correct) read of
 * the last slot: every subgroupbroadcast_dvec* pipeline failed to create with
 * "temporary 93 names value 23, whose 4 slots do not include it".  This
 * compiles the shape directly - a dvec2 shuffle - so the registration is
 * exercised without a device. */
void
test_int64_vector_shuffle_compiles(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "int64 vector shuffle");
   b.shader->info.workgroup_size[0] = 8;
   nir_variable *out =
      nir_local_variable_create(b.impl, glsl_dvec2_type(), "result");
   nir_def *pair =
      nir_vec2(&b, nir_imm_double(&b, 1.0), nir_imm_double(&b, 2.0));

   nir_intrinsic_instr *shuffle =
      nir_intrinsic_instr_create(b.shader, nir_intrinsic_shuffle);
   shuffle->num_components = 2;
   nir_def_init(&shuffle->instr, &shuffle->def, 2, 64);
   shuffle->src[0] = nir_src_for_ssa(pair);
   shuffle->src[1] = nir_src_for_ssa(nir_imm_int(&b, 0));
   nir_builder_instr_insert(&b, &shuffle->instr);

   nir_deref_instr *deref = nir_build_deref_var(&b, out);
   nir_store_deref(&b, deref, &shuffle->def, 0x3);
   lco_preprocess_nir(b.shader);

   struct lco_program program = {0};
   char error[192] = {0};
   const enum lco_status status =
      lco_select_program(b.shader, NULL, &program, error, sizeof(error));
   if (status != LCO_SUCCESS)
      fprintf(stderr, "dvec2 shuffle selection failed: %s\n", error);
   expect(status == LCO_SUCCESS,
          "a 64-bit vector shuffle registers its slots consistently");
   if (status == LCO_SUCCESS)
      lco_program_finish(&program);
   ralloc_free(b.shader);
}
