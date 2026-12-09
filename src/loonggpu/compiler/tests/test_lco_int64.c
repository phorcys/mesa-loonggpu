/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* int64 selection tests. */

#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_alloc.h"
#include "lco_eval.h"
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
test_geometry_int64_divmod_size(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, lco_get_nir_options(MESA_SHADER_GEOMETRY),
      "geometry int64 division and modulo");
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = b.shader->info.gs.vertices_out = 1;
   b.shader->info.gs.invocations = b.shader->info.gs.active_stream_mask = 1;

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *num = nir_load_ubo(&b, 1, 64, zero, zero, .align_mul = 8, .range = 8);
   nir_def *den = nir_load_ubo(&b, 1, 64, zero, nir_imm_int(&b, 8), .align_mul = 8, .range = 8);
   nir_def *quotient = nir_idiv(&b, num, den);
   nir_def *modulo = nir_imod(&b, num, den);
   nir_def *value = nir_ixor(&b, nir_u2u32(&b, quotient), nir_u2u32(&b, modulo));
   nir_store_output(&b, value, zero, .base = 1, .write_mask = 1, .src_type = nir_type_uint32,
                    .io_semantics.location = VARYING_SLOT_VAR0);
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), zero, .write_mask = 0xf,
                    .src_type = nir_type_float32, .io_semantics.location = VARYING_SLOT_POS);
   nir_emit_vertex(&b, 0);

   expect(lco_preprocess_vulkan_nir(b.shader, false), "preprocess geometry int64 division and modulo");
   struct lco_binary binary = {0};
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS, binary.error);
   expect(binary.instruction_count < 1024, "keep geometry int64 division and modulo in loops");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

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
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}


static void
test_live_carry_result(void)
{
   lco_alloc_accounting(true);
   const size_t live = lco_alloc_live_blocks();
   for (unsigned variant = 0; variant < 4; ++variant) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_block *body = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, body);
      struct lco_index low = lco_temp(&program, LCO_REG_VGPR);
      struct lco_index middle = lco_temp(&program, LCO_REG_VGPR);
      struct lco_index high = lco_temp(&program, LCO_REG_VGPR);
      struct lco_index bit = lco_temp(&program, LCO_REG_VGPR);
      struct lco_index low_mask = lco_temp(&program, LCO_REG_LANE_MASK);
      struct lco_index mid_mask = lco_temp(&program, LCO_REG_LANE_MASK);
      struct lco_index high_mask = lco_temp(&program, LCO_REG_LANE_MASK);
      struct lco_index lo = lco_fixed(LCO_REG_VGPR, 0);
      struct lco_index hi = lco_fixed(LCO_REG_VGPR, 1);
      expect(lco_build_v_add_u32(&b, low, low_mask, lo, lco_constant(1)) &&
             lco_build_v_select_b32(&b, bit, lco_constant(1), lco_constant(0), low_mask) &&
             lco_build_v_add_i32(&b, middle, mid_mask, hi, lco_constant(1)) &&
             lco_build_v_add_i32(&b, high, high_mask, middle, bit),
             "build both explicit carry results");
      if (variant) {
         if (variant == 3) {
            struct lco_block *successor = lco_program_create_block(&program);
            expect(lco_build_b(&b, lco_constant(successor->index)), "branch to carry use");
            b = lco_builder_init(&program, successor);
         }
         expect(lco_build_v_select_b32(&b, lco_fixed(LCO_REG_VGPR, 4),
                                       lco_constant(1), lco_constant(0),
                                       variant == 2 ? mid_mask : high_mask),
                "export the additional carry result");
      }
      expect(lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 2), low) &&
             lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 3), high) &&
             lco_build_exit(&b), "export both words");
      expect(lco_dce_liveness_program(&program), "preserve live carry results during DCE");
      struct lco_eval state;
      lco_eval_init(&state, 0);
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
         state.vgpr[0][lane] = lane & 1 ? UINT32_MAX : lane;
         state.vgpr[1][lane] = lane & 2 ? UINT32_MAX : UINT32_MAX - 1;
         state.vgpr[4][lane] = UINT32_MAX;
      }
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
         const uint64_t low_sum = (uint64_t)state.vgpr[0][lane] + 1;
         const uint64_t middle_sum = (uint64_t)state.vgpr[1][lane] + 1;
         const uint64_t high_sum = (uint64_t)(uint32_t)middle_sum + (low_sum >> 32);
         expect(state.vgpr[2][lane] == (uint32_t)low_sum &&
                state.vgpr[3][lane] == (uint32_t)high_sum, "preserve both sum words");
         if (variant)
            expect(state.vgpr[4][lane] == ((variant == 2 ? middle_sum : high_sum) >> 32),
                   "preserve the carry consumed here or in the next block");
      }
      lco_program_finish(&program);
      expect(lco_alloc_live_blocks() == live, "release the absorbed carry chain");
   }
   lco_alloc_accounting(false);
}

static nir_def *
load_ssbo_word(nir_builder *b, unsigned byte_offset)
{
   return nir_load_ssbo(b, 1, 32, nir_imm_int(b, 0), nir_imm_int(b, byte_offset),
                        .align_mul = 4);
}

static void
test_int64_arithmetic(bool subtract)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "64-bit arithmetic");
   nir_def *lo = load_ssbo_word(&b, 12);
   nir_def *lhs = nir_pack_64_2x32_split(&b, lo, load_ssbo_word(&b, 16));
   nir_def *rhs_lo = load_ssbo_word(&b, 20);
   nir_def *rhs = nir_pack_64_2x32_split(&b, rhs_lo, load_ssbo_word(&b, 24));
   nir_def *result = subtract ? nir_isub(&b, lhs, rhs) : nir_iadd(&b, lhs, rhs);
   nir_store_ssbo(&b, nir_unpack_64_2x32_split_x(&b, result),
                  nir_imm_int(&b, 0), nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
   nir_store_ssbo(&b, nir_unpack_64_2x32_split_y(&b, result),
                  nir_imm_int(&b, 0), nir_imm_int(&b, 4), .write_mask = 1, .align_mul = 4);

   lco_preprocess_nir(b.shader);
   struct lco_program program;
   char error[192];
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
          LCO_SUCCESS, error);
   const uint64_t pairs[][2] = {
      {0, 0}, {0, 1}, {1, 1},
      {UINT32_MAX, 1}, {UINT64_C(0x100000000), 1},
      {UINT64_MAX, 1}, {UINT64_MAX, UINT64_MAX},
      {UINT64_C(0x12345678ffffffff), UINT64_C(0x9abcdef000000002)},
   };
   for (unsigned pass = 0; pass < 2; ++pass) {
      if (pass)
         expect(lco_dce_liveness_program(&program), "optimize selected arithmetic");
      for (unsigned i = 0; i < ARRAY_SIZE(pairs); ++i) {
         const uint64_t a = pairs[i][0], other = pairs[i][1];
         const uint64_t expected = subtract ? a - other : a + other;
         struct lco_eval state;
         lco_eval_init(&state, 0);
         state.memory[3] = (uint32_t)a;
         state.memory[4] = a >> 32;
         state.memory[5] = (uint32_t)other;
         state.memory[6] = other >> 32;
         state.memory[0] = ~(uint32_t)expected;
         state.memory[1] = ~(uint32_t)(expected >> 32);
         expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
         if (state.memory[0] != (uint32_t)expected || state.memory[1] != expected >> 32) {
            fprintf(stderr, "64-bit %s, pass %u, case %u: got %08x%08x, expected %016" PRIx64 "\n",
                    subtract ? "sub" : "add", pass, i, state.memory[1], state.memory[0], expected);
            lco_print_program(&program, stderr);
         }
         expect(state.memory[0] == (uint32_t)expected &&
                state.memory[1] == expected >> 32,
                "both stored words match unsigned 64-bit arithmetic");
      }
   }
   lco_program_finish(&program);
   struct lco_binary binary = {0};
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS, binary.error);
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

/* Only the 32-bit data path has established per-lane behavior above bit
 * 15. Exercise both words in the four boundary lanes and inactive stores. */
static void
test_wide_wave_arithmetic(bool subtract)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "wave32 carry and borrow");
   b.shader->info.workgroup_size[0] = 32;
   nir_def *id = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *buf = nir_imm_int(&b, 0);
   nir_def *addr = nir_ishl_imm(&b, id, 3);
   nir_def *lo = nir_load_ssbo(&b, 1, 32, buf, addr, .align_mul = 4);
   nir_def *lhs = nir_pack_64_2x32_split(&b, lo, id);
   nir_def *rhs = nir_imm_int64(&b, UINT64_C(0x1200000001));
   nir_def *result = subtract ? nir_isub(&b, lhs, rhs) : nir_iadd(&b, lhs, rhs);
   nir_store_ssbo(&b, nir_unpack_64_2x32_split_x(&b, result), buf, addr,
                  .write_mask = 1, .align_mul = 4);
   nir_store_ssbo(&b, nir_unpack_64_2x32_split_y(&b, result), buf,
                  nir_iadd_imm(&b, addr, 4), .write_mask = 1, .align_mul = 4);
   expect(lco_preprocess_nir(b.shader), "legalize wave32 arithmetic");
   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
          LCO_SUCCESS, error);
   bool chain = false;
   for (size_t n = 0; n < program.block_count; ++n) {
      struct lco_block *block = program.blocks[n];
      for (size_t i = 1; i < block->instruction_count; ++i) {
         const struct lco_instr *low = block->instructions[i - 1];
         const struct lco_instr *high = block->instructions[i];
         if ((low->opcode == LCO_OPCODE_V_ADD_U32 && high->opcode == LCO_OPCODE_V_ADDC_U32) ||
             (low->opcode == LCO_OPCODE_V_SUB_U32 && high->opcode == LCO_OPCODE_V_SUBB_U32))
            chain |= low->defs[1].reg_class == LCO_REG_SGPR &&
                     low->defs[1].kind == LCO_INDEX_TEMP &&
                     high->srcs[2].kind == LCO_INDEX_TEMP &&
                     low->defs[1].value == high->srcs[2].value;
         /* The pair form states the chain in one instruction: the carry word
          * trails the two halves, so one allocatable RD8 word feeds both. */
         if (low->opcode == LCO_OPCODE_P_ADDR_ADD && low->num_defs == 3)
            chain |= low->defs[2].reg_class == LCO_REG_SGPR &&
                     low->defs[2].kind == LCO_INDEX_TEMP;
      }
   }
   expect(chain, "selection gives both halves the same allocatable RD8 word");
   const uint32_t masks[] = {UINT32_MAX, 0x80018001, 0x7ffe7ffe};
   for (unsigned invert = 0; invert < 2; ++invert) {
      uint32_t inputs[32];
      for (unsigned i = 0; i < 32; ++i)
         inputs[i] = ((i ^ invert) & 1) ? UINT32_MAX : 0;
      for (unsigned m = 0; m < ARRAY_SIZE(masks); ++m) {
         struct lco_eval state;
         lco_eval_init_lanes(&state, inputs, 32);
         state.mask[0] = masks[m];
         for (unsigned i = 0; i < 32; ++i) {
            state.vgpr[0][i] = i;
            state.memory[2 * i] = state.memory[2 * i + 1] = 0xa5a5a5a5;
         }
         expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
         for (unsigned i = 0; i < 32; ++i) {
            uint64_t a = ((uint64_t)i << 32) | inputs[i];
            uint64_t expected = subtract ? a - UINT64_C(0x1200000001)
                                         : a + UINT64_C(0x1200000001);
            if (!(masks[m] & BITFIELD_BIT(i)))
               expected = UINT64_C(0xa5a5a5a5a5a5a5a5);
            expect(state.memory[2 * i] == (uint32_t)expected &&
                   state.memory[2 * i + 1] == expected >> 32,
                   "wave32 words and masked stores match uint64_t reference");
         }
      }
   }
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* Both compares name the same vector SSA source. Only its low component
 * is an input of the arithmetic. Keep another vector operation between
 * the producer and the first compare, and consume both booleans later. */
static void
test_arithmetic_compare_components(bool subtract)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "disjoint RD8 and compare uses");
   nir_def *lo = load_ssbo_word(&b, 12);
   nir_def *hi = load_ssbo_word(&b, 16);
   nir_def *rhs = load_ssbo_word(&b, 20);
   nir_def *pair = nir_vec2(&b, lo, hi);
   nir_def *word = subtract ? nir_isub(&b, lo, rhs) : nir_iadd(&b, lo, rhs);
   nir_alu_instr *arithmetic = nir_instr_as_alu(nir_def_instr(word));
   nir_src_rewrite(&arithmetic->src[0].src, pair);
   nir_def *extra = nir_ixor(&b, word, rhs);
   nir_def *condition[2];
   for (unsigned i = 0; i < 2; ++i) {
      condition[i] = nir_ult(&b, subtract ? lo : word, subtract ? rhs : lo);
      nir_alu_instr *cmp = nir_instr_as_alu(nir_def_instr(condition[i]));
      nir_alu_src *component = &cmp->src[subtract ? 0 : 1];
      nir_src_rewrite(&component->src, pair);
      component->swizzle[0] = i;
   }
   nir_def *bits = nir_ior(&b, nir_b2i32(&b, condition[0]),
                           nir_ishl_imm(&b, nir_b2i32(&b, condition[1]), 1));
   nir_store_ssbo(&b, nir_ixor(&b, bits, extra), nir_imm_int(&b, 0),
                  nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);

   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
          LCO_SUCCESS, error);
   unsigned flags = 0, comparisons = 0;
   for (size_t n = 0; n < program.block_count; ++n) {
      const struct lco_block *block = program.blocks[n];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         enum lco_opcode op = block->instructions[i]->opcode;
         flags += op == (subtract ? LCO_OPCODE_V_SUB_U32 : LCO_OPCODE_V_ADD_U32);
         comparisons += lco_opcode_infos[op].format == LCO_FORMAT_VOP2_COMPARE;
      }
   }
   expect(flags == 1 && comparisons == 1, "only the unrelated component needs a compare");
   struct lco_binary binary = {0};
   for (unsigned pass = 0; pass < 2; ++pass) {
      if (pass)
         expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
      for (unsigned flip = 0; flip < 2; ++flip) {
         struct lco_eval state;
         lco_eval_init(&state, 0);
         uint32_t a = flip ? UINT32_MAX : 0, other = ~a, c = 2;
         state.memory[3] = a;
         state.memory[4] = other;
         state.memory[5] = c;
         uint32_t result = subtract ? a - c : a + c;
         unsigned flag = subtract ? a < c : result < a;
         unsigned independent = subtract ? other < c : result < other;
         expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
         expect(state.memory[0] == ((flag | (independent << 1)) ^ result ^ c),
                "arithmetic flag survives and independent comparison reads its component");
      }
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_int64_add_rd8_carry(void)
{
   test_arithmetic_compare_components(false);
   test_arithmetic_compare_components(true);
   test_live_carry_result();
   test_int64_arithmetic(false);
   test_wide_wave_arithmetic(false);
}

void
test_int64_subtract(void)
{
   test_int64_arithmetic(true);
   test_wide_wave_arithmetic(true);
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

void
test_masked_rd8(void)
{
   const uint32_t masks[] = {0, UINT32_MAX, 0x80018001, 0x7ffe7ffe,
                             0xaaaaaaaa, 0x55555555, 1, 0x80000000};
   const uint32_t opcode_hi[] = {0x10000009, 0x10038009, 0x10008009, 0x1003c009};
   const struct lco_index dst = lco_fixed(LCO_REG_VGPR, 8);
   const struct lco_index a = lco_fixed(LCO_REG_VGPR, 4);
   const struct lco_index b = lco_fixed(LCO_REG_VGPR, 5);
   const struct lco_index rd8 = lco_fixed(LCO_REG_LANE_MASK, 6);
   for (unsigned op = 0; op < ARRAY_SIZE(opcode_hi); ++op) {
      struct lco_program p;
      lco_program_init(&p, MESA_SHADER_COMPUTE);
      struct lco_builder build = lco_builder_init(&p, lco_program_create_block(&p));
      struct lco_instr *alu;
      switch (op) {
      case 0: alu = lco_build_v_add_u32(&build, dst, rd8, a, b); break;
      case 1: alu = lco_build_v_addc_u32(&build, dst, a, b, rd8); break;
      case 2: alu = lco_build_v_sub_u32(&build, dst, rd8, a, b); break;
      default: alu = lco_build_v_subb_u32(&build, dst, a, b, rd8); break;
      }
      struct lg200_instruction code;
      char error[160] = {0};
      expect(alu && lco_pack_instruction(alu, &code, error, sizeof(error)), error);
      expect(code.inst_lo == 0x08060504 && code.inst_hi == opcode_hi[op],
             "pack the CPIPE arithmetic word with RD8 at s6");
      expect(lco_build_exit(&build), "finish the arithmetic program");
      for (unsigned m = 0; m < ARRAY_SIZE(masks); ++m) {
         for (unsigned polarity = 0; polarity < 2; ++polarity) {
            struct lco_eval state;
            lco_eval_init(&state, 0);
            state.lanes = 32;
            const uint32_t seed = polarity ? 0x3ce7ae55 : 0xc31851aa;
            state.mask[0] = state.sgpr[7] = masks[m];
            state.sgpr[6] = seed;
            uint32_t expected[32], bitmap = 0;
            for (unsigned lane = 0; lane < state.lanes; ++lane) {
               const uint32_t add_a[] = {UINT32_MAX, 5, UINT32_MAX}, add_b[] = {1, 2, 0};
               const uint32_t sub_a[] = {0, 5, 4}, sub_b[] = {1, 2, 4};
               uint32_t left = (op < 2 ? add_a : sub_a)[lane % 3];
               uint32_t right = (op < 2 ? add_b : sub_b)[lane % 3];
               uint32_t bit = (op & 1) && (seed & BITFIELD_BIT(lane));
               int64_t value = op < 2 ? (int64_t)left + right + bit
                                      : (int64_t)left - right - bit;
               state.vgpr[4][lane] = left;
               state.vgpr[5][lane] = right;
               state.vgpr[8][lane] = expected[lane] = lane;
               if (masks[m] & BITFIELD_BIT(lane)) {
                  expected[lane] = value;
                  if (value < 0 || value > UINT32_MAX)
                     bitmap |= BITFIELD_BIT(lane);
               }
            }
            expect(lco_eval_run(&p, &state), lco_eval_unsupported_name(&state));
            expect(!memcmp(state.vgpr[8], expected, sizeof(expected)), "gated vector result");
            expect(state.sgpr[6] == bitmap && state.sgpr[7] == masks[m] &&
                   state.mask[0] == masks[m], "RD8 writeback, neighbor and gate");
         }
      }
      lco_program_finish(&p);
   }
}
