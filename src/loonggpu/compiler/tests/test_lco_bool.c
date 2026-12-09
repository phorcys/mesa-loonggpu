/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Boolean selection tests. */

#include "lco_builder.h"
#include "lco_eval.h"
#include "lco_passes.h"
#include "lco_isel.h"
#include "lco_nir_internal.h"
#include "lco_test_util.h"

#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

void
test_bool_invert_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO boolean negation");
   nir_def *left =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *right = nir_imm_int(&b, 1);
   nir_def *uniform = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 4),
      .align_mul = 4, .range = 4);
   nir_def *other = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 8),
      .align_mul = 4, .range = 4);

   nir_def *lane_mask = nir_ine(&b, left, right);
   nir_def *scalar = nir_ieq(&b, uniform, other);
   nir_def *immediate = nir_ieq(&b, uniform, nir_imm_int(&b, 0x12345678));

   nir_def *predicates[] = {nir_inot(&b, lane_mask), nir_inot(&b, scalar),
                            nir_inot(&b, immediate), nir_b2b1(&b, immediate)};
   nir_def *result = nir_b2i32(&b, predicates[0]);
   for (unsigned i = 1; i < ARRAY_SIZE(predicates); ++i)
      result = nir_ior(&b, result, nir_ishl_imm(&b, nir_b2i32(&b, predicates[i]), i));
   nir_store_ssbo(&b, result, nir_imm_int(&b, 0), nir_imm_int(&b, 16),
                  .write_mask = 1, .align_mul = 4);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
          LCO_SUCCESS, error);
   const uint32_t inputs[LCO_EVAL_LANES] = {1, 0, 2, 1, UINT32_MAX, 1, 0, 3};
   for (unsigned combination = 0; combination < 4; ++combination) {
      struct lco_eval state;
      lco_eval_init_lanes(&state, inputs, ARRAY_SIZE(inputs));
      state.memory[1] = (combination & 1) ? 0x12345678 : 2;
      state.memory[2] = (combination & 2) ? state.memory[1] : 1;
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      expect(state.stored, "the shader wrote the inverted predicates");
      for (unsigned lane = 0; lane < ARRAY_SIZE(inputs); ++lane) {
         const uint32_t expected = (inputs[lane] == 1) |
            ((state.memory[1] != state.memory[2]) << 1) |
            ((state.memory[1] != 0x12345678) << 2) |
            ((state.memory[1] == 0x12345678) << 3);
         expect(state.stored_value[lane] == expected, "preserve each negated predicate");
      }
   }
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* Two independent predicates cover all four truth-table rows in a single
 * wave. Each output bit observes a different boolean operation. */
void
test_bool_lane_results(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "per-lane boolean logic");
   nir_def *x = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                              .align_mul = 4);
   nir_def *a = nir_ine_imm(&b, nir_iand_imm(&b, x, 1), 0);
   nir_def *c = nir_ine_imm(&b, nir_iand_imm(&b, x, 2), 0);
   nir_def *either = nir_ior(&b, a, c);
   nir_def *bits[] = {nir_iand(&b, a, c), either, nir_ixor(&b, a, c),
                      nir_inot(&b, either), nir_b2i1(&b, a), nir_ieq(&b, a, c),
                      nir_ine(&b, a, c)};
   nir_def *result = nir_b2i32(&b, bits[0]);
   for (unsigned i = 1; i < ARRAY_SIZE(bits); ++i)
      result = nir_ior(&b, result, nir_ishl_imm(&b, nir_b2i32(&b, bits[i]), i));
   nir_store_ssbo(&b, result, nir_imm_int(&b, 0), nir_imm_int(&b, 4),
                  .write_mask = 1, .align_mul = 4);
   struct lco_program program;
   char error[192];
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
          LCO_SUCCESS, error);
   const uint32_t inputs[LCO_EVAL_LANES] = {0, 1, 2, 3, 3, 2, 1, 0};
   struct lco_eval state;
   lco_eval_init_lanes(&state, inputs, ARRAY_SIZE(inputs));
   expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
   expect(state.stored, "the shader wrote the boolean result");
   for (unsigned lane = 0; lane < ARRAY_SIZE(inputs); ++lane) {
      const bool first = inputs[lane] & 1u;
      const bool second = inputs[lane] & 2u;
      const uint32_t expected = (first && second) | ((first || second) << 1) |
                                ((first != second) << 2) | (!(first || second) << 3) |
                                (first << 4) | ((first == second) << 5) | ((first != second) << 6);
      expect(state.stored_value[lane] == expected, "evaluate this lane's truth table");
   }
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_boolean_branch_stores(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "conditional SSBO stores");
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

   for (unsigned condition = 0; condition < 2; ++condition) {
      struct lco_eval state;
      lco_eval_init(&state, condition);
      state.memory[0] = condition;
      state.memory[1] = UINT32_MAX;
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      expect(state.memory[0] == (condition ? condition : 7) &&
             state.memory[1] == (condition ? 9 : UINT32_MAX),
             "only the selected branch writes its SSBO word");
   }
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_bool_round_trip_reaching_mask(void)
{
   enum { UNCHANGED, SOURCE_WRITE, DATA_WRITE, RESULT_WRITE, GATE_WRITE,
          FIXED_DATA_ALIAS, SOURCE_CARRY, RESULT_CARRY, CASE_COUNT };
   for (unsigned shape = 0; shape < CASE_COUNT; ++shape) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      const struct lco_index source = lco_temp(&program, LCO_REG_LANE_MASK);
      const struct lco_index temp = lco_temp(&program, LCO_REG_VGPR);
      const struct lco_index data = shape == FIXED_DATA_ALIAS ?
         lco_fixed(LCO_REG_VGPR, temp.value) : temp;
      const struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
      const struct lco_index input = lco_fixed(LCO_REG_VGPR, 0);
      const struct lco_index zero = lco_constant(0);
      const struct lco_index ones = lco_constant(UINT32_MAX);
      expect(lco_build_v_cmp_lg_i32(&b, source, input, zero) &&
             lco_build_v_select_b32(&b, data, ones, zero, source),
             "materialise the original alternating predicate");
      if (shape == SOURCE_WRITE)
         expect(lco_build_v_cmp_eq_i32(&b, source, input, zero), "overwrite source mask");
      if (shape == SOURCE_CARRY)
         expect(lco_build_v_addc_u32(&b, lco_fixed(LCO_REG_VGPR, 3), input, zero, source),
                "overwrite source via RD8");
      if (shape == DATA_WRITE)
         expect(lco_build_v_mov_b32(&b, data, zero), "overwrite materialised data");
      if (shape == GATE_WRITE)
         expect(lco_build_s_mov_b32(&b, lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE),
                                    lco_constant(0x0f)), "narrow active lanes");
      if (shape == FIXED_DATA_ALIAS)
         expect(lco_build_v_mov_b32(&b, temp, zero), "define like-numbered temporary");
      expect(lco_build_v_cmp_lg_i32(&b, mask, temp, zero), "compare materialised value");
      if (shape == RESULT_WRITE)
         expect(lco_build_v_cmp_eq_i32(&b, mask, input, zero), "overwrite comparison result");
      if (shape == RESULT_CARRY)
         expect(lco_build_v_addc_u32(&b, lco_fixed(LCO_REG_VGPR, 3), input, zero, mask),
                "overwrite comparison via RD8");
      struct lco_instr *read = lco_build_s_mov_b32(&b, lco_fixed(LCO_REG_SGPR, 4), mask);
      expect(read && lco_build_exit(&b), "observe the entire mask word");
      for (unsigned pass = 0; pass < 2; ++pass) {
         if (pass)
            expect(lco_fold_lane_mask_round_trip_program(&program), "fold mask round trip");
         struct lco_eval state;
         lco_eval_init(&state, 0);
         for (unsigned lane = 0; lane < state.lanes; ++lane)
            state.vgpr[0][lane] = lane & 1u;
         expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
         const uint32_t expected[] = {0xaa, 0xaa, 0, 0x55, 0x0a, 0, 0xaa, 0};
         if (state.sgpr[4] != expected[shape])
            fprintf(stderr, "round trip case %u pass %u expected %x got %x\n",
                    shape, pass, expected[shape], state.sgpr[4]);
         expect(state.sgpr[4] == expected[shape], "read the last reaching value");
      }
      expect(read->srcs[0].value == (shape == UNCHANGED ? source.value : mask.value),
             "fold only the unchanged mask");
      lco_program_finish(&program);
   }
}

/* D3D9 flushes denormals by wrapping every value it consumes:
 *   r = (|x| < 0x00800000) ? (x & 0x80000000) : x
 * The vector unit already reads a denormal operand as zero and flushes a
 * denormal result, so a float arithmetic reader cannot see the difference and
 * the wrapper is dead there.  A stored value must keep it: the store is the
 * one path the hardware does not flush. */
static nir_def *
flush_wrapper(nir_builder *b, nir_def *x)
{
   nir_def *magnitude = nir_iand_imm(b, x, 0x7fffffff);
   nir_def *small = nir_ult_imm(b, magnitude, 0x00800000);
   nir_def *sign = nir_iand_imm(b, x, 0x80000000);
   return nir_bcsel(b, small, sign, x);
}

static unsigned
flush_shader_size(nir_op consumer, bool crossed_channels, bool arithmetic_producer, bool nested)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO flush wrapper");
   nir_def *x = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0), .base = 0,
                               .component = 0, .dest_type = nir_type_float32,
                               .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *channel = nir_channel(&b, x, 0);
   if (arithmetic_producer)
      channel = nir_fadd(&b, channel, nir_channel(&b, x, 1));
   nir_def *wrapped = flush_wrapper(&b, channel);
   if (crossed_channels) {
      nir_alu_instr *select = nir_def_as_alu(wrapped);
      nir_alu_instr *condition = nir_def_as_alu(select->src[0].src.ssa);
      nir_alu_instr *sign = nir_def_as_alu(select->src[1].src.ssa);
      nir_alu_instr *magnitude = nir_def_as_alu(condition->src[0].src.ssa);
      nir_src_rewrite(&magnitude->src[0].src, x);
      nir_src_rewrite(&sign->src[0].src, x);
      nir_src_rewrite(&select->src[2].src, x);
      select->src[2].swizzle[0] = 1;
   }
   nir_def *value = nested ? flush_wrapper(&b, wrapped) : wrapped;
   if (consumer == nir_op_fmul)
      value = nir_fmul(&b, wrapped, nir_imm_float(&b, 2.0f));
   else if (consumer == nir_op_fneg)
      value = nir_fneg(&b, wrapped);
   nir_store_ssbo(&b, value, nir_imm_int(&b, 0), nir_imm_int(&b, 16),
                  .write_mask = 1, .align_mul = 4);

   lco_preprocess_nir(b.shader);
   struct lco_binary binary = {0};
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS, binary.error);
   const unsigned instructions = binary.instruction_count;
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
   return instructions;
}

void
test_lco_fold_redundant_flush(void)
{
   const unsigned arithmetic = flush_shader_size(nir_op_fmul, false, false, false);
   const unsigned stored = flush_shader_size(nir_op_mov, false, false, false);
   expect(flush_shader_size(nir_op_mov, false, false, true) == stored,
          "a repeated denormal flush gives the same stored bits");
   expect(stored >= arithmetic + 3,
          "a float arithmetic reader lets the denormal wrapper fold away");
   expect(flush_shader_size(nir_op_fneg, false, false, false) >= stored,
          "a stored sign change still needs the denormal wrapper");
   expect(flush_shader_size(nir_op_fmul, true, false, false) >= stored,
          "a select from different channels is not a denormal wrapper");
   expect(flush_shader_size(nir_op_mov, false, true, false) < stored,
          "a native f32 add flushes its result before the store");
}
