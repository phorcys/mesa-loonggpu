/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Numerical contracts for the floating point paths the selector owns.
 *
 * Every case compiles a shader and compares what the compiled program computes
 * against a CPU oracle, never against the instruction sequence it happens to
 * emit today:
 *
 *   - fquantize2f16 must convert to half and back with round-to-nearest-even
 *     and flush everything below 2^-14 to a signed zero (Mesa's own algebraic
 *     lowering of the op states exactly that rule; the oracle is written from
 *     it, and the unlowered NIR fold is checked against it first);
 *   - converting f32 or f64 to f16 must round once in the requested mode;
 *   - clamp(x, lo, hi) is min_num(max_num(x, lo), hi), whose NaN result is
 *     lo.  A reversed-bound pair (max(min(x, lo), hi)) is a constant, not a
 *     clamp, and must not be fused.
 *
 * Contract cases that are known-broken live in LCO_KNOWN_BUG until the fix
 * lands; see lco_contract.h. */

#include "lco_compiler.h"
#include "lco_contract.h"
#include "lco_eval.h"
#include "lco_isel.h"
#include "lco_nir_internal.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
#include "util/ralloc.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static uint32_t
bits_of_float(float value)
{
   uint32_t bits = 0;
   memcpy(&bits, &value, sizeof(bits));
   return bits;
}

static float
float_of_bits(uint32_t bits)
{
   float value = 0.0f;
   memcpy(&value, &bits, sizeof(value));
   return value;
}

/* The rounding helpers are shared with the instruction model, so before any
 * case trusts them, check published conversion vectors and IEEE half boundaries. */
static bool
oracle_self_check(void)
{
   return lco_round_f32_to_f16(0x3f800000u, LCO_ROUND_NEAREST_EVEN) == 0x3c00u &&
          lco_round_f32_to_f16(0x3c8efa35u, LCO_ROUND_NEAREST_EVEN) == 0x2478u &&
          lco_round_f32_to_f16(0x33800000u, LCO_ROUND_NEAREST_EVEN) == 0x0001u &&
          lco_round_f32_to_f16(0x71a202d0u, LCO_ROUND_NEAREST_EVEN) == 0x7c00u &&
          lco_round_f32_to_f16(0x7f800001u, LCO_ROUND_NEAREST_EVEN) == 0x7e00u &&
          lco_round_f32_to_f16(0x3f801800u, LCO_ROUND_TOWARD_ZERO) == 0x3c00u &&
          lco_round_f32_to_f16(0x3f801800u, LCO_ROUND_DOWN) == 0x3c00u &&
          lco_round_f32_to_f16(0x3f801800u, LCO_ROUND_UP) == 0x3c01u &&
          lco_round_f64_to_f16(0x3fefffffffffffffull, LCO_ROUND_TOWARD_ZERO) == 0x3bffu &&
          lco_round_f64_to_f16(0x7fefffffffffffffull, LCO_ROUND_NEAREST_EVEN) == 0x7c00u &&
          lco_round_f64_to_f16(1, LCO_ROUND_UP) == 1 &&
          lco_f16_to_f32_bits(0x3c00u, false) == 0x3f800000u &&
          lco_f16_to_f32_bits(0x0001u, false) == 0x33800000u &&
          lco_f16_to_f32_bits(0x0001u, true) == 0x00000000u;
}

/* -------------------------------------------------------------------------
 * fquantize2f16
 * ---------------------------------------------------------------------- */

/* nir_opt_algebraic's lowering of fquantize2f16:
 *    flt(fabs(a), 2^-14) ? (a & 0x80000000) : f2f32(f2f16_rtne(a))
 * which is the instruction's meaning: nearest-even on the half grid, and
 * everything that would round into the half subnormal range becomes a signed
 * zero. */
static uint32_t
quantize_oracle(uint32_t bits)
{
   if (fabsf(float_of_bits(bits)) < ldexpf(1.0f, -14))
      return bits & 0x80000000u;
   return lco_f16_to_f32_bits(
      lco_round_f32_to_f16(bits, LCO_ROUND_NEAREST_EVEN), false);
}

/* Fold fquantize2f16 of a constant, optionally through the compiler's
 * lowering, and read the constant the shader would store. */
static uint32_t
quantize_folded(uint32_t bits, bool lower)
{
   nir_builder builder = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "fquantize2f16 contract");
   nir_def *quantized = nir_fquantize2f16(&builder, nir_imm_float(
      &builder, float_of_bits(bits)));
   nir_store_output(&builder, quantized, nir_imm_int(&builder, 0),
                    .write_mask = 1, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);
   if (lower)
      nir_shader_instructions_pass(builder.shader,
                                   lco_lower_fquantize2f16_instr,
                                   nir_metadata_control_flow, NULL);
   while (nir_opt_constant_folding(builder.shader))
      ;
   uint32_t result = 0xdeadbeefu;
   nir_foreach_function_impl(impl, builder.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
            if (intrinsic->intrinsic == nir_intrinsic_store_output &&
                nir_src_is_const(intrinsic->src[0]))
               result = nir_src_as_uint(intrinsic->src[0]);
         }
      }
   }
   ralloc_free(builder.shader);
   return result;
}

static void
case_quantize(struct lco_contract_run *run, const char *name, uint32_t bits)
{
   const uint32_t expected = quantize_oracle(bits);
   const uint32_t original = quantize_folded(bits, false);
   const uint32_t lowered = quantize_folded(bits, true);
   char message[160];
   snprintf(message, sizeof(message),
            "fquantize2f16(0x%08x): compiled 0x%08x, oracle 0x%08x "
            "(NIR fold 0x%08x)", bits, lowered, expected, original);
   lco_contract_check(run, name,
                      original == expected && lowered == expected, message);
}

/* -------------------------------------------------------------------------
 * f2f16 rounding modes
 * ---------------------------------------------------------------------- */

static nir_def *
shader_input(nir_builder *builder)
{
   return nir_load_input(builder, 1, 32, nir_imm_int(builder, 0), .base = 0,
                         .component = 0, .dest_type = nir_type_float32,
                         .io_semantics.location = VERT_ATTRIB_GENERIC0);
}

static void
store_result(nir_builder *builder, nir_def *value)
{
   nir_store_ssbo(builder, value, nir_imm_int(builder, 0),
                  nir_imm_int(builder, 0), .write_mask = 1, .align_mul = 4);
}

static bool
select_for_evaluation(nir_shader *shader, struct lco_program *program,
                      char *error, size_t error_size)
{
   lco_preprocess_nir(shader);
   if (lco_select_program(shader, NULL, program, error, error_size) != LCO_SUCCESS)
      return false;
   if (getenv("LCO_FP_DUMP"))
      lco_print_program(program, stderr);
   return true;
}

/* The vertex input supplies x. Two-input fixtures load y from the SSBO
 * at byte offset 16. Each run starts with fresh registers and memory. */
static bool
evaluate(const struct lco_program *program, uint32_t x, uint32_t y,
         uint32_t *result, char *error, size_t error_size)
{
   struct lco_eval state;
   lco_eval_init(&state, x);
   state.memory[4] = y;
   if (!lco_eval_run(program, &state)) {
      snprintf(error, error_size, "evaluation stopped at %s",
               lco_eval_unsupported_name(&state));
      return false;
   }
   if (!state.stored) {
      snprintf(error, error_size, "the program stored no result");
      return false;
   }
   *result = state.stored_value[0];
   return true;
}

static nir_def *
second_input(nir_builder *b)
{
   return nir_load_ssbo(b, 1, 32, nir_imm_int(b, 0), nir_imm_int(b, 16),
                        .align_mul = 4);
}

static nir_def *
third_input(nir_builder *b)
{
   return nir_load_ssbo(b, 1, 32, nir_imm_int(b, 0), nir_imm_int(b, 32),
                        .align_mul = 4);
}

/* The inputs every rounding mode is checked on: one value that separates
 * nearest-even from all three directed modes, its negative (which separates
 * toward-zero from down and up), the subnormal boundary, both ends of the
 * finite range, the overflow point, signed zero, NaN and both infinities. */
static const struct {
   uint32_t input;
   uint16_t expected[4]; /* nearest even, toward zero, down, up */
} f16_rounding_inputs[] = {
   {0x3f801800u, {0x3c01, 0x3c00, 0x3c00, 0x3c01}},
   {0xbf801800u, {0xbc01, 0xbc00, 0xbc01, 0xbc00}},
   {0x3f7fffffu, {0x3c00, 0x3bff, 0x3bff, 0x3c00}},
   {0xbf7fffffu, {0xbc00, 0xbbff, 0xbc00, 0xbbff}},
   {0x00800000u, {0x0000, 0x0000, 0x0000, 0x0001}},
   {0x80800000u, {0x8000, 0x8000, 0x8001, 0x8000}},
   {0x387fffffu, {0x0400, 0x03ff, 0x03ff, 0x0400}},
   {0x38800000u, {0x0400, 0x0400, 0x0400, 0x0400}},
   {0x3f801000u, {0x3c00, 0x3c00, 0x3c00, 0x3c01}},
   {0x3f803000u, {0x3c02, 0x3c01, 0x3c01, 0x3c02}},
   {0x33000000u, {0x0000, 0x0000, 0x0000, 0x0001}},
   {0x33800000u, {0x0001, 0x0001, 0x0001, 0x0001}},
   {0x00000001u, {0x0000, 0x0000, 0x0000, 0x0001}},
   {0x3f800000u, {0x3c00, 0x3c00, 0x3c00, 0x3c00}},
   {0x477fe000u, {0x7bff, 0x7bff, 0x7bff, 0x7bff}},
   {0x477ff000u, {0x7c00, 0x7bff, 0x7bff, 0x7c00}},
   {0x7f7fffffu, {0x7c00, 0x7bff, 0x7bff, 0x7c00}},
   {0x00000000u, {0x0000, 0x0000, 0x0000, 0x0000}},
   {0x80000000u, {0x8000, 0x8000, 0x8000, 0x8000}},
   {0x7fc00000u, {0x7e00, 0x7e00, 0x7e00, 0x7e00}},
   {0x7f800000u, {0x7c00, 0x7c00, 0x7c00, 0x7c00}},
   {0xff800000u, {0xfc00, 0xfc00, 0xfc00, 0xfc00}},
};

/* NIR permits a conversion to choose the NaN payload. Finite bits,
 * infinity and the sign of zero must match exactly. */
static bool
half_matches(uint32_t actual, uint16_t expected)
{
   if ((expected & 0x7fffu) > 0x7c00u)
      return (actual & 0x7fffu) > 0x7c00u;
   return (uint16_t)actual == expected;
}

static void
case_f2f16(struct lco_contract_run *run, const char *name, nir_op op,
           enum lco_round_mode mode)
{
   nir_builder builder = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "%s", name);
   /* Exercise implicit RTZ and the precedence of explicit rounding modes. */
   builder.shader->info.float_controls_execution_mode = FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP16;
   /* Store the half bits directly to keep subnormals and signed zero visible. */
   nir_def *narrowed = nir_build_alu1(&builder, op, shader_input(&builder));
   store_result(&builder, narrowed);

   struct lco_program program = {0};
   char first_failure[256] = {0};
   bool ok = select_for_evaluation(builder.shader, &program, first_failure,
                                   sizeof(first_failure));
   for (unsigned i = 0; ok && i < ARRAY_SIZE(f16_rounding_inputs); ++i) {
      const uint32_t input_bits = f16_rounding_inputs[i].input;
      uint32_t actual = 0;
      char error[256] = {0};
      const bool compiled =
         evaluate(&program, input_bits, 0, &actual, error, sizeof(error));
      const uint32_t expected = f16_rounding_inputs[i].expected[mode];
      if (compiled && half_matches(actual, expected))
         continue;
      ok = false;
      snprintf(first_failure, sizeof(first_failure),
               "%s(0x%08x): compiled 0x%08x, oracle 0x%08x%s%s",
               nir_op_infos[op].name, input_bits, actual, expected,
               compiled ? "" : ", compile failed: ", compiled ? "" : error);
      break;
   }
   lco_contract_check(run, name, ok, first_failure);

   lco_program_finish(&program);
   ralloc_free(builder.shader);
}

/* -------------------------------------------------------------------------
 * clamp
 * ---------------------------------------------------------------------- */

/* The three shapes that look like a clamp.  Only CANONICAL and MIRROR are
 * one; REVERSED is the constant 2 and must not fuse. */
enum clamp_form {
   CLAMP_CANONICAL, /* fmin(fmax(x, 1), 2) = clamp(x, 1, 2) */
   CLAMP_MIRROR,    /* fmax(fmin(x, 2), 1) = clamp(x, 1, 2) */
   CLAMP_REVERSED,  /* fmax(fmin(x, 1), 2) = 2 */
};

static nir_def *
build_clamp_form(nir_builder *builder, enum clamp_form form)
{
   nir_def *x = shader_input(builder);
   nir_def *one = nir_imm_float(builder, 1.0f);
   nir_def *two = nir_imm_float(builder, 2.0f);
   switch (form) {
   case CLAMP_CANONICAL:
      return nir_fmin(builder, nir_fmax(builder, x, one), two);
   case CLAMP_MIRROR:
      return nir_fmax(builder, nir_fmin(builder, x, two), one);
   default:
      return nir_fmax(builder, nir_fmin(builder, x, one), two);
   }
}

/* fmin/fmax are NIR's min_num/max_num: the non-NaN operand wins. */
static float
reference_clamp_form(enum clamp_form form, float x)
{
   switch (form) {
   case CLAMP_CANONICAL:
      return fminf(fmaxf(x, 1.0f), 2.0f);
   case CLAMP_MIRROR:
      return fmaxf(fminf(x, 2.0f), 1.0f);
   default:
      return fmaxf(fminf(x, 1.0f), 2.0f);
   }
}

static void
case_clamp(struct lco_contract_run *run, const char *name,
           enum clamp_form form, const float *inputs, unsigned count)
{
   nir_builder builder = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "%s", name);
   builder.fp_math_ctrl = nir_fp_preserve_nan | nir_fp_preserve_inf;
   store_result(&builder, build_clamp_form(&builder, form));

   struct lco_program program = {0};
   char first_failure[256] = {0};
   bool ok = select_for_evaluation(builder.shader, &program, first_failure,
                                   sizeof(first_failure));
   for (unsigned i = 0; ok && i < count; ++i) {
      const uint32_t input_bits = bits_of_float(inputs[i]);
      const float x_value = inputs[i];
      const uint32_t expected = bits_of_float(reference_clamp_form(form, x_value));

      uint32_t actual = 0;
      char error[256] = {0};
      const bool compiled =
         evaluate(&program, input_bits, 0, &actual, error, sizeof(error));
      if (compiled && actual == expected)
         continue;
      ok = false;
      snprintf(first_failure, sizeof(first_failure),
               "x=%g: compiled 0x%08x, oracle 0x%08x%s%s", x_value, actual,
               expected, compiled ? "" : ", compile failed: ",
               compiled ? "" : error);
      break;
   }
   lco_contract_check(run, name, ok, first_failure);

   lco_program_finish(&program);
   ralloc_free(builder.shader);
}

static void
case_saturate(struct lco_contract_run *run)
{
   const char *name = "saturate_nan_and_signed_zero";
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "%s", name);
   store_result(&b, nir_fsat(&b, shader_input(&b)));
   struct lco_program program = {0};
   char error[256] = {0};
   bool ok = select_for_evaluation(b.shader, &program, error, sizeof(error));
   bool native = false;
   for (size_t j = 0; j < program.block_count; ++j) {
      const struct lco_block *block = program.blocks[j];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         native |= instr->opcode == LCO_OPCODE_V_ADD_F32 && instr->clamp_result;
      }
   }
   const float inputs[] = {-INFINITY, -2.0f, -0.0f, 0.0f, 0.5f, 2.0f, INFINITY, NAN, -NAN};
   for (unsigned i = 0; i < ARRAY_SIZE(inputs) && ok; ++i) {
      uint32_t actual;
      const float x = inputs[i];
      const float expected = x > 0.0f ? fminf(x, 1.0f) : 0.0f;
      ok = evaluate(&program, bits_of_float(x), 0, &actual, error, sizeof(error)) &&
           actual == bits_of_float(expected);
   }
   lco_contract_check(run, name, ok && native, native ? error : "native clamp was not selected");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

static void
case_ordered_minmax(struct lco_contract_run *run, bool is_min)
{
   const char *name = is_min ? "min_with_negative_bound" : "max_with_positive_bound";
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "%s", name);
   b.fp_math_ctrl = nir_fp_preserve_nan | nir_fp_preserve_inf;
   const float bound = is_min ? -1.0f : 1.0f;
   nir_def *x = shader_input(&b);
   nir_def *limit = nir_imm_float(&b, bound);
   store_result(&b, is_min ? nir_fmin(&b, x, limit) : nir_fmax(&b, x, limit));
   struct lco_program program = {0};
   char error[256] = {0};
   bool ok = select_for_evaluation(b.shader, &program, error, sizeof(error));
   bool ordered = false;
   for (size_t j = 0; j < program.block_count; ++j) {
      const struct lco_block *block = program.blocks[j];
      for (size_t i = 0; i < block->instruction_count; ++i)
         ordered |= block->instructions[i]->opcode == LCO_OPCODE_V_CMP_LT_F32;
   }
   const float inputs[] = {-INFINITY, -2.0f, -1.0f, -0.0f, 0.0f,
                           0x1p-126f, 1.0f, 2.0f, INFINITY, NAN};
   for (unsigned i = 0; i < ARRAY_SIZE(inputs) && ok; ++i) {
      uint32_t actual;
      const float value = inputs[i];
      const float expected = is_min ? fminf(value, bound) : fmaxf(value, bound);
      ok = evaluate(&program, bits_of_float(value), 0, &actual, error, sizeof(error)) &&
           actual == bits_of_float(expected);
   }
   lco_contract_check(run, name, ok && ordered,
                      ordered ? error : "ordered comparison was not selected");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

static void
case_abs_source(struct lco_contract_run *run)
{
   const char *name = "mul_abs_source";
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "%s", name);
   nir_def *x = shader_input(&b);
   nir_def *magnitude = nir_fabs(&b, x);
   nir_def *y = second_input(&b);
   nir_store_ssbo(&b, magnitude, nir_imm_int(&b, 0), nir_imm_int(&b, 8),
                  .write_mask = 1, .align_mul = 4);
   store_result(&b, nir_fmul(&b, magnitude, y));

   struct lco_program program = {0};
   char error[256] = {0};
   bool ok = select_for_evaluation(b.shader, &program, error, sizeof(error));
   bool folded = false;
   for (size_t j = 0; j < program.block_count; ++j) {
      const struct lco_block *block = program.blocks[j];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->opcode == LCO_OPCODE_V_MUL_F32)
            folded |= instr->srcs[0].modifiers == LCO_SRC_MOD_ABS ||
                      instr->srcs[1].modifiers == LCO_SRC_MOD_ABS;
      }
   }
   const float inputs[] = {-INFINITY, -2.0f, -0.0f, 0.0f, 2.0f, INFINITY};
   for (unsigned i = 0; i < ARRAY_SIZE(inputs) && ok; ++i) {
      struct lco_eval state;
      lco_eval_init(&state, bits_of_float(inputs[i]));
      state.memory[4] = bits_of_float(3.0f);
      const float expected = fabsf(inputs[i]);
      ok = lco_eval_run(&program, &state) &&
           state.memory[2] == bits_of_float(expected) &&
           state.memory[0] == bits_of_float(expected * 3.0f);
      if (!ok)
         snprintf(error, sizeof(error), "source modifier or separate store differs for %a",
                  (double)inputs[i]);
   }
   lco_contract_check(run, name, ok && folded,
                      folded ? error : "source modifier was not selected");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

static void
case_modified_add(struct lco_contract_run *run, unsigned scale, bool clamp)
{
   const float factors[] = {1.0f, 2.0f, 4.0f, 0.5f};
   char name[48], error[256] = {0};
   snprintf(name, sizeof(name), "v_add_f32_scale_%u_clamp_%u", scale, clamp);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &lco_nir_options, "%s", name);
   nir_def *value = nir_fadd(&b, shader_input(&b), second_input(&b));
   if (scale)
      value = nir_fmul_imm(&b, value, factors[scale]);
   if (clamp)
      value = nir_fmin(&b, nir_fmax(&b, value, nir_imm_float(&b, 0.0)), nir_imm_float(&b, 1.0));
   store_result(&b, value);
   struct lco_program program = {0};
   bool ok = select_for_evaluation(b.shader, &program, error, sizeof(error));
   bool selected = false;
   for (size_t j = 0; j < program.block_count; ++j) {
      for (size_t i = 0; i < program.blocks[j]->instruction_count; ++i) {
         const struct lco_instr *instr = program.blocks[j]->instructions[i];
         selected |= instr->opcode == LCO_OPCODE_V_ADD_F32 &&
                     instr->result_scale == scale && instr->clamp_result == clamp;
      }
   }
   const float inputs[] = {-INFINITY, -2.0f, -0.25f, -0.125f, 0.0f, 0.5f, 3.5f, INFINITY, NAN, -NAN};
   for (unsigned i = 0; i < ARRAY_SIZE(inputs) && ok; ++i) {
      const float scaled = (inputs[i] + 0.25f) * factors[scale];
      const float expected = clamp ? fminf(fmaxf(scaled, 0.0f), 1.0f) : scaled;
      uint32_t actual;
      ok = evaluate(&program, bits_of_float(inputs[i]), bits_of_float(0.25f), &actual, error, sizeof(error)) &&
           (isnan(expected) ? isnan(float_of_bits(actual)) : actual == bits_of_float(expected));
   }
   lco_contract_check(run, name, ok && selected, selected ? error : "result modifiers were not selected");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

static void
case_native_ldexp(struct lco_contract_run *run)
{
   const char *name = "native_ldexp_f32";
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "%s", name);
   nir_def *value = shader_input(&b);
   nir_def *exponent = nir_i2i32(&b, second_input(&b));
   store_result(&b, nir_ldexp(&b, value, exponent));

   struct lco_program program = {0};
   char error[256] = {0};
   bool ok = select_for_evaluation(b.shader, &program, error, sizeof(error));
   unsigned native = 0;
   for (size_t j = 0; j < program.block_count; ++j) {
      for (size_t i = 0; i < program.blocks[j]->instruction_count; ++i)
         native += program.blocks[j]->instructions[i]->opcode ==
                   LCO_OPCODE_V_LDEXP_F32;
   }
   const struct {
      float value;
      int32_t exponent;
   } cases[] = {{1.25f, 3}, {-0.75f, 4}, {0.5f, -2}, {-3.0f, -3}};
   for (unsigned i = 0; i < ARRAY_SIZE(cases) && ok; ++i) {
      struct lco_eval state;
      lco_eval_init(&state, bits_of_float(cases[i].value));
      state.memory[4] = (uint32_t)cases[i].exponent;
      const bool evaluated = lco_eval_run(&program, &state);
      const float expected = scalbnf(cases[i].value, cases[i].exponent);
      ok = evaluated && state.stored_value[0] == bits_of_float(expected);
      if (!evaluated)
         snprintf(error, sizeof(error), "case %u: evaluator stopped at %s", i,
                  lco_eval_unsupported_name(&state));
      else if (!ok)
         snprintf(error, sizeof(error),
                  "case %u: got 0x%08x expected 0x%08x", i,
                  state.stored_value[0], bits_of_float(expected));
   }
   lco_contract_check(run, name, ok && native == 1,
                      native == 1 ? error : "native v_ldexp.f32 was not selected");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

static void
case_fma_abs_neg_source_modifier(struct lco_contract_run *run)
{
   const char *name = "fma_neg_abs_source_modifier";
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "%s", name);
   nir_def *x = shader_input(&b);
   nir_def *y = second_input(&b);
   nir_def *z = third_input(&b);
   nir_def *value = nir_ffma(&b, x, y, nir_fneg(&b, nir_fabs(&b, z)));
   store_result(&b, value);

   struct lco_program program = {0};
   char error[256] = {0};
   bool ok = select_for_evaluation(b.shader, &program, error, sizeof(error));
   unsigned fused = 0;
   for (size_t j = 0; j < program.block_count; ++j) {
      for (size_t i = 0; i < program.blocks[j]->instruction_count; ++i) {
         const struct lco_instr *instr = program.blocks[j]->instructions[i];
         if (instr->opcode != LCO_OPCODE_V_FMA_F32)
            continue;
         fused += instr->srcs[2].modifiers ==
                  (LCO_SRC_MOD_ABS | LCO_SRC_MOD_NEG);
      }
   }
   const float values[][3] = {
      {2.0f, 3.0f, 1.0f},
      {0.5f, 0.5f, 1.0f},
      {-1.0f, 2.0f, -1.0f},
      {0.25f, 4.0f, 0.5f},
      {0.0f, 0.0f, 0.5f},
      {0.0f, 0.0f, -0.5f},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(values) && ok; ++i) {
      struct lco_eval state;
      lco_eval_init(&state, bits_of_float(values[i][0]));
      state.memory[4] = bits_of_float(values[i][1]);
      state.memory[8] = bits_of_float(values[i][2]);
      const float expected = fmaf(values[i][0], values[i][1], -fabsf(values[i][2]));
      const bool evaluated = lco_eval_run(&program, &state);
      ok = evaluated && state.stored_value[0] == bits_of_float(expected);
      if (!evaluated)
         snprintf(error, sizeof(error), "case %u: evaluator stopped at %s", i,
                  lco_eval_unsupported_name(&state));
      else if (!ok)
         snprintf(error, sizeof(error),
                  "case %u: got 0x%08x expected 0x%08x", i,
                  state.stored_value[0], bits_of_float(expected));
   }
   lco_contract_check(run, name, ok && fused == 1,
                      fused == 1 ? error : "FMA ABS|NEG source modifier was not selected");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* The addend can lie below one binary32 ulp while still deciding which
 * binary16 number to return. Keep it dynamic through instruction selection. */
static void
case_half_sum(struct lco_contract_run *run, nir_op op, bool rtz,
              uint16_t x, uint16_t y, uint16_t z, uint16_t expected)
{
   const char *name = nir_op_infos[op].name;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &lco_nir_options,
                                                  "half %s", name);
   b.shader->info.float_controls_execution_mode = rtz ? FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP16 :
                                                        FLOAT_CONTROLS_ROUNDING_MODE_RTE_FP16;
   nir_def *a = nir_u2u16(&b, shader_input(&b));
   nir_def *c = nir_u2u16(&b, second_input(&b));
   nir_def *value = op == nir_op_fadd ? nir_fadd(&b, a, c) :
                    nir_build_alu3(&b, op, a, nir_imm_intN_t(&b, y, 16), c);
   store_result(&b, nir_u2u32(&b, value));
   lco_lower_fp16_rounding(b.shader);
   struct lco_program program = {0};
   char failure[256] = {0};
   uint32_t actual = 0;
   bool ok = select_for_evaluation(b.shader, &program, failure, sizeof(failure)) &&
             evaluate(&program, x, z, &actual, failure, sizeof(failure));
   if (ok && actual != expected) {
      snprintf(failure, sizeof(failure), "%s: stored %#x, expected %#x", name, actual, expected);
      ok = false;
   }
   lco_contract_check(run, name, ok, failure);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* Both components are halfway between the two smallest nonzero half
 * magnitudes. A packed RTZ conversion would truncate both to one. */
static void
case_pack_subnormal_midpoint(struct lco_contract_run *run, bool rtz)
{
   const char *name = rtz ? "pack_half_subnormal_rtz" : "pack_half_subnormal_rte";
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &lco_nir_options,
                                                   "%s", name);
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_PRESERVE_FP16 |
      (rtz ? FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP16 : FLOAT_CONTROLS_ROUNDING_MODE_RTE_FP16);
   nir_def *pair = nir_vec2(&b, shader_input(&b), second_input(&b));
   store_result(&b, nir_pack_half_2x16(&b, pair));
   lco_lower_fp16_rounding(b.shader);

   struct lco_program program = {0};
   char failure[256] = {0};
   uint32_t actual = 0;
   const uint32_t expected = rtz ? 0x80010001u : 0x80020002u;
   bool ok = select_for_evaluation(b.shader, &program, failure, sizeof(failure)) &&
             evaluate(&program, bits_of_float(0x1.8p-24f), bits_of_float(-0x1.8p-24f),
                      &actual, failure, sizeof(failure));
   if (ok && actual != expected) {
      snprintf(failure, sizeof(failure), "stored %#x, expected %#x", actual, expected);
      ok = false;
   }
   lco_contract_check(run, name, ok, failure);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* (2 ulps)*(1 ulp) cannot move the largest subnormal. Conversely, a
 * product whose low bits break a tie must round once on that same grid. */
static void
case_fp64_subnormal_fma(struct lco_contract_run *run)
{
   static const struct { uint64_t x, y, z, expected; } cases[] = {
      {2, 1, 0x000fffffffffffff, 0x000fffffffffffff},
      {0x0008f55dbcc65b61, 0xbfdf190bda1b1e32, 0x000c61c4c380bdea, 0x00080769dabf3cb1},
      {0x0007f679261b5f90, 0x3ecc92a5d3cbc6a2, 0x000de1b8e19cd7be, 0x000de1baa8a6cb29},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &lco_nir_options,
                                                     "subnormal fma");
      b.shader->info.float_controls_execution_mode = FLOAT_CONTROLS_DENORM_PRESERVE_FP64;
      nir_def *value = nir_ffma(&b, nir_imm_int64(&b, cases[i].x), nir_imm_int64(&b, cases[i].y),
                                nir_imm_int64(&b, cases[i].z));
      nir_def *zero = nir_imm_int(&b, 0);
      nir_intrinsic_instr *store = nir_store_ssbo(&b, value, zero, zero, .write_mask = 1,
                                                  .align_mul = 8);
      bool lowered = lco_lower_fp64_controls(b.shader);
      while (nir_opt_constant_folding(b.shader))
         ;
      uint64_t actual = nir_src_is_const(store->src[0]) ? nir_src_as_uint(store->src[0]) : UINT64_MAX;
      char failure[96];
      snprintf(failure, sizeof(failure), "case %u: got %#" PRIx64 ", expected %#" PRIx64,
               i, actual, cases[i].expected);
      lco_contract_check(run, "fp64_subnormal_fma", lowered && actual == cases[i].expected, failure);
      ralloc_free(b.shader);
   }
}

static void
case_rtz_constants(struct lco_contract_run *run)
{
   static const struct {
      nir_op op;
      unsigned src_bits, dst_bits;
      uint64_t a, b, c;
      uint64_t expected;
   } cases[] = {
      {nir_op_fsub, 32, 32, 0x3f800000, 1, 0, 0x3f7fffff},
      {nir_op_fadd, 32, 32, 0xbf800000, 1, 0, 0xbf7fffff},
      {nir_op_ffma, 32, 32, 0xbf800000, 0x3f800000, 0x3f800000, 0},
      {nir_op_ffma, 32, 32, 0, 0x3f800000, 0x80000000, 0},
      {nir_op_ffma, 32, 32, 0x80000000, 0x3f800000, 0x80000000, 0x80000000},
      {nir_op_i2f32, 32, 32, 16777219, 0, 0, 0x4b800001},
      {nir_op_u2f32, 64, 32, UINT64_MAX, 0, 0, 0x5f7fffff},
      {nir_op_i2f32, 64, 32, (uint64_t)INT64_MIN + 1, 0, 0, 0xdeffffff},
      {nir_op_i2f32, 64, 32, (uint64_t)INT64_MIN, 0, 0, 0xdf000000},
      {nir_op_fsub, 64, 64, 0, 0, 0, 0},
      {nir_op_fadd, 64, 64, 0, UINT64_C(1) << 63, 0, 0},
      {nir_op_ffma, 64, 64, 0xbff0000000000000, 1, 1, 0},
      {nir_op_ffma, 64, 64, 0, 0x3ff0000000000000, UINT64_C(1) << 63, 0},
      {nir_op_ffma, 64, 64, 0xffe7a4452605b56f, 0x801cb1b7119df584,
       0xc0153308602eb7d8, 0x3c23c2d69f20f000},
      {nir_op_u2f64, 64, 64, UINT64_MAX, 0, 0, 0x43efffffffffffff},
      {nir_op_i2f64, 64, 64, (uint64_t)INT64_MIN + 1, 0, 0, 0xc3dfffffffffffff},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      unsigned width = cases[i].src_bits;
      nir_const_value a = nir_const_value_for_raw_uint(cases[i].a, width);
      nir_const_value b = nir_const_value_for_raw_uint(cases[i].b, width);
      nir_const_value c = nir_const_value_for_raw_uint(cases[i].c, width);
      nir_const_value *src[] = {&a, &b, &c}, value;
      bool wide = cases[i].dst_bits == 64;
      nir_eval_const_opcode(cases[i].op, &value, NULL, 1, width, src,
                            wide ? FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP64 | FLOAT_CONTROLS_DENORM_PRESERVE_FP64 :
                                   FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32 | FLOAT_CONTROLS_DENORM_PRESERVE_FP32);
      uint64_t actual = wide ? value.u64 : value.u32;
      char name[64], detail[96];
      snprintf(name, sizeof(name), "rtz%u_constant_%s_%u", cases[i].dst_bits, nir_op_infos[cases[i].op].name, i);
      snprintf(detail, sizeof(detail), "got 0x%" PRIx64 ", expected 0x%" PRIx64, actual, cases[i].expected);
      lco_contract_check(run, name, actual == cases[i].expected, detail);
   }
}

/* Defined below main(), next to the cases they drive. */
static void test_f2f16_from_f64_single_rounding(struct lco_contract_run *run);
static void test_f2f16_from_f64_lowers(struct lco_contract_run *run);
static void case_fmax(struct lco_contract_run *run, const char *name, bool raw,
                      bool preserve_nan);

static void
case_minmax_flushed(struct lco_contract_run *run, bool is_min,
                    bool flush_inputs, bool signed_zero, bool subnormal_bound)
{
   static const float inputs[][2] = {
      {1.0f, 2.0f}, {2.0f, 1.0f}, {-2.0f, -1.0f},
      {NAN, 2.0f}, {2.0f, NAN}, {NAN, NAN},
      {-INFINITY, INFINITY}, {INFINITY, -INFINITY}, {-0.0f, 0.0f},
   };
   char name[64], failure[256] = {0};
   snprintf(name, sizeof(name), "f%s_number_flush_%u_signed_zero_%u_subnormal_%u",
            is_min ? "min" : "max", flush_inputs, signed_zero, subnormal_bound);
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "%s", name);
   b.fp_math_ctrl = nir_fp_preserve_nan | nir_fp_preserve_inf;
   if (signed_zero)
      b.fp_math_ctrl |= nir_fp_preserve_signed_zero;
   nir_def *x = shader_input(&b);
   nir_def *y = subnormal_bound ? nir_imm_int(&b, 1) : second_input(&b);
   if (flush_inputs) {
      x = nir_fmul_imm(&b, x, 2.0f);
      if (!subnormal_bound)
         y = nir_fmul_imm(&b, y, 2.0f);
   }
   store_result(&b, is_min ? nir_fmin(&b, x, y) : nir_fmax(&b, x, y));
   struct lco_program program = {0};
   bool ok = select_for_evaluation(b.shader, &program, failure, sizeof(failure));
   if (ok) {
      unsigned native = 0, selects = 0;
      for (size_t block = 0; block < program.block_count; ++block) {
         for (size_t i = 0; i < program.blocks[block]->instruction_count; ++i) {
            const enum lco_opcode op = program.blocks[block]->instructions[i]->opcode;
            native += op == (is_min ? LCO_OPCODE_V_MIN_F32 : LCO_OPCODE_V_MAX_F32);
            selects += op == LCO_OPCODE_V_SELECT_B32;
         }
      }
      const bool short_form = flush_inputs && !signed_zero && !subnormal_bound;
      ok = short_form ? native == 0 && selects == 1 : native == 1;
      if (!ok)
         snprintf(failure, sizeof(failure), "unexpected native min/max and select counts");
   }
   for (unsigned i = 0; ok && i < ARRAY_SIZE(inputs); ++i) {
      float lhs = inputs[i][0], rhs = inputs[i][1];
      const float effective_lhs = flush_inputs ? lhs * 2.0f : lhs;
      float effective_rhs = flush_inputs ? rhs * 2.0f : rhs;
      if (subnormal_bound)
         effective_rhs = float_of_bits(1);
      float expected = is_min ? fminf(effective_lhs, effective_rhs)
                              : fmaxf(effective_lhs, effective_rhs);
      uint32_t result;
      ok = evaluate(&program, bits_of_float(lhs), bits_of_float(rhs),
                    &result, failure, sizeof(failure));
      /* Signed-zero selection on the fallback is checked by requiring
       * the native operation above. The evaluator compares zero values. */
      if (ok && !(isnan(expected) ? isnan(float_of_bits(result))
                                  : float_of_bits(result) == expected)) {
         ok = false;
         snprintf(failure, sizeof(failure), "%s(%g, %g): stored %g, expected %g",
                  name, lhs, rhs, float_of_bits(result), expected);
      }
   }
   lco_contract_check(run, name, ok, failure);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

static void
case_nested_minmax(struct lco_contract_run *run, bool is_min, bool preserve_nan)
{
   char failure[256] = {0};
   char name[64];
   snprintf(name, sizeof(name), "nested_%s_preserve_nan_%u",
            is_min ? "min" : "max", preserve_nan);
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "%s", name);
   b.fp_math_ctrl = preserve_nan ? nir_fp_preserve_nan : 0;
   nir_def *x = shader_input(&b);
   nir_def *y = second_input(&b);
   nir_def *z = nir_imm_float(&b, 2.0f);
   nir_def *result = is_min ? nir_fmin(&b, nir_fmin(&b, x, y), z)
                            : nir_fmax(&b, z, nir_fmax(&b, x, y));
   store_result(&b, result);

   struct lco_program program = {0};
   bool ok = select_for_evaluation(b.shader, &program, failure, sizeof(failure));
   if (ok) {
      const enum lco_opcode opcode = is_min ? LCO_OPCODE_V_MIN3_F32 : LCO_OPCODE_V_MAX3_F32;
      unsigned count = 0;
      for (size_t block = 0; block < program.block_count; ++block)
         for (size_t i = 0; i < program.blocks[block]->instruction_count; ++i)
            count += program.blocks[block]->instructions[i]->opcode == opcode;
      ok = count == !preserve_nan;
      if (!ok)
         snprintf(failure, sizeof(failure), "unexpected three-source min/max count: %u", count);
   }
   for (unsigned i = 0; ok && i < (preserve_nan ? 3 : 2); ++i) {
      const float a[] = { -1.0f, 5.0f, NAN };
      const float c[] = { 4.0f, 7.0f, 1.0f };
      const float expected = is_min ? fminf(fminf(a[i], c[i]), 2.0f)
                                    : fmaxf(fmaxf(a[i], c[i]), 2.0f);
      uint32_t actual;
      ok = evaluate(&program, bits_of_float(a[i]), bits_of_float(c[i]),
                    &actual, failure, sizeof(failure));
      if (ok && actual != bits_of_float(expected)) {
         snprintf(failure, sizeof(failure), "got 0x%08x, expected %g", actual, expected);
         ok = false;
      }
   }
   lco_contract_check(run, name, ok, failure);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   if (!oracle_self_check()) {
      fprintf(stderr, "FAIL: the f16 oracle disagrees with the conversion vectors\n");
      glsl_type_singleton_decref();
      return 1;
   }

   struct lco_contract_run run;
   lco_contract_init(&run, "lco_fp_semantics_tests");
   case_rtz_constants(&run);
   case_abs_source(&run);
   case_native_ldexp(&run);
   case_fma_abs_neg_source_modifier(&run);
   for (unsigned scale = 0; scale < 4; ++scale) {
      case_modified_add(&run, scale, false);
      case_modified_add(&run, scale, true);
   }

   /* +/-2^-24 round into the half subnormal range and must flush; 2^-14 is the
    * smallest normal and 1.0 is exact in both formats. */
   case_quantize(&run, "fquantize_flush_2p_minus_24", 0x33800000u);
   case_quantize(&run, "fquantize_flush_neg_2p_minus_24", 0xb3800000u);
   case_quantize(&run, "fquantize_exact_2p_minus_14", 0x38800000u);
   case_quantize(&run, "fquantize_exact_1p0", 0x3f800000u);

   /* 1 + 3*2^-12 sits three quarters of a half-ULP above 1.0, so nearest-even
    * rounds up while toward-zero and down stay at 1.0.  The negative input
    * separates toward-zero from up. */
   case_f2f16(&run, "f2f16_rtne", nir_op_f2f16_rtne,
              LCO_ROUND_NEAREST_EVEN);
   case_f2f16(&run, "f2f16_shader_rtz", nir_op_f2f16, LCO_ROUND_TOWARD_ZERO);
   case_f2f16(&run, "f2f16_rtz", nir_op_f2f16_rtz, LCO_ROUND_TOWARD_ZERO);
   case_f2f16(&run, "f2f16_rd", nir_op_f2f16_rd, LCO_ROUND_DOWN);
   case_f2f16(&run, "f2f16_ru", nir_op_f2f16_ru, LCO_ROUND_UP);

   /* The 64-bit source rounds once, not twice. */
   test_f2f16_from_f64_single_rounding(&run);
   test_f2f16_from_f64_lowers(&run);

   case_half_sum(&run, nir_op_fadd, true, 0x0001, 0, 0xbc01, 0xbc00);
   case_half_sum(&run, nir_op_ffma, true, 0x0001, 0x0001, 0xfbff, 0xfbfe);
   case_half_sum(&run, nir_op_ffma_weak, false, 0x3c01, 0x3e00, 0x8001, 0x3e01);
   case_pack_subnormal_midpoint(&run, false);
   case_pack_subnormal_midpoint(&run, true);
   case_fp64_subnormal_fma(&run);
   case_fmax(&run, "fmax_raw", true, false);
   case_fmax(&run, "fmax_maximum_number", false, true);
   case_fmax(&run, "fmax_without_nan_preservation", false, false);
   case_ordered_minmax(&run, true);
   case_ordered_minmax(&run, false);
   case_nested_minmax(&run, true, false);
   case_nested_minmax(&run, false, false);
   case_nested_minmax(&run, true, true);
   case_nested_minmax(&run, false, true);
   case_minmax_flushed(&run, true, true, false, false);
   case_minmax_flushed(&run, false, true, false, false);
   case_minmax_flushed(&run, true, true, true, false);
   case_minmax_flushed(&run, false, false, false, false);
   case_minmax_flushed(&run, true, true, false, true);

   /* NaN is part of every clamp case: NIR's min/max ignore it, so the answer
    * is decided by which operand each instruction keeps, and the fused median
    * has to be corrected to the same value. */
   static const float clamp_inputs[] = {0.5f, 1.5f, 3.0f, NAN};

   /* The reversed-bound pair is the constant 2, not a clamp to [1, 2]; folding
    * it into v_med3_f32 makes every finite input come back as the inner
    * bound. */
   case_saturate(&run);
   case_clamp(&run, "clamp_reversed_bounds_not_fused", CLAMP_REVERSED,
              clamp_inputs, 4);
   /* The canonical form is the one the NaN case is about: clamp(NaN, 1, 2) is
    * 1, not 2. */
   case_clamp(&run, "clamp_canonical_nan", CLAMP_CANONICAL, clamp_inputs, 4);
   /* The positive control: the mirrored ordered pair is clamp(x, 1, 2). */
   case_clamp(&run, "clamp_ordered_pair", CLAMP_MIRROR, clamp_inputs, 4);

   glsl_type_singleton_decref();
   return lco_contract_finish(&run);
}

static void
test_f2f16_from_f64_single_rounding(struct lco_contract_run *run)
{
   static const struct {
      uint64_t input;
      uint16_t expected[4]; /* nearest even, toward zero, down, up */
   } inputs[] = {
      {0x3e60000000000000ull, {0x0000, 0x0000, 0x0000, 0x0001}},
      {0x3e60000000000001ull, {0x0001, 0x0000, 0x0000, 0x0001}},
      {0x3e5fffffffffffffull, {0x0000, 0x0000, 0x0000, 0x0001}},
      {0x3e70000000000000ull, {0x0001, 0x0001, 0x0001, 0x0001}},
      {0x3e70000000000001ull, {0x0001, 0x0001, 0x0001, 0x0002}},
      {0x3f10000000000000ull, {0x0400, 0x0400, 0x0400, 0x0400}},
      {0x3ff0030000000000ull, {0x3c01, 0x3c00, 0x3c00, 0x3c01}},
      {0x3ff001ffffffffffull, {0x3c00, 0x3c00, 0x3c00, 0x3c01}},
      {0x3ff0020000000000ull, {0x3c00, 0x3c00, 0x3c00, 0x3c01}},
      {0x3ff0020000000001ull, {0x3c01, 0x3c00, 0x3c00, 0x3c01}},
      {0x3fefffffffffffffull, {0x3c00, 0x3bff, 0x3bff, 0x3c00}},
      {0xbfefffffffffffffull, {0xbc00, 0xbbff, 0xbc00, 0xbbff}},
      {0x7fefffffffffffffull, {0x7c00, 0x7bff, 0x7bff, 0x7c00}},
      {0xffefffffffffffffull, {0xfc00, 0xfbff, 0xfc00, 0xfbff}},
      {0x0000000000000001ull, {0x0000, 0x0000, 0x0000, 0x0001}},
      {0x8000000000000001ull, {0x8000, 0x8000, 0x8001, 0x8000}},
      {0x0010000000000000ull, {0x0000, 0x0000, 0x0000, 0x0001}},
      {0x8010000000000000ull, {0x8000, 0x8000, 0x8001, 0x8000}},
      {0x7ff0000000000000ull, {0x7c00, 0x7c00, 0x7c00, 0x7c00}},
      {0xfff0000000000000ull, {0xfc00, 0xfc00, 0xfc00, 0xfc00}},
      {0x7ffab00000000001ull, {0x7e00, 0x7e00, 0x7e00, 0x7e00}},
      {0x40effe0000000000ull, {0x7c00, 0x7bff, 0x7bff, 0x7c00}},
      {0x40effdffffffffffull, {0x7bff, 0x7bff, 0x7bff, 0x7c00}},
      {0x40effe0000000001ull, {0x7c00, 0x7bff, 0x7bff, 0x7c00}},
      {0x8000000000000000ull, {0x8000, 0x8000, 0x8000, 0x8000}},
      {0x3ff0000000000000ull, {0x3c00, 0x3c00, 0x3c00, 0x3c00}},
      {0x40effc0000000000ull, {0x7bff, 0x7bff, 0x7bff, 0x7bff}},
   };
   static const struct {
      enum lco_round_mode mode;
      nir_op op;
   } modes[] = {
      {LCO_ROUND_NEAREST_EVEN, nir_op_f2f16_rtne},
      {LCO_ROUND_TOWARD_ZERO, nir_op_f2f16_rtz},
      {LCO_ROUND_TOWARD_ZERO, nir_op_f2f16},
      {LCO_ROUND_DOWN, nir_op_f2f16_rd},
      {LCO_ROUND_UP, nir_op_f2f16_ru},
   };
   for (unsigned m = 0; m < ARRAY_SIZE(modes); ++m) {
      const char *name = nir_op_infos[modes[m].op].name;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &lco_nir_options, "%s from f64", name);
      b.shader->info.float_controls_execution_mode = FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP16;
      nir_def *low = shader_input(&b);
      nir_def *high = second_input(&b);
      nir_def *x = nir_pack_64_2x32_split(&b, low, high);
      store_result(&b, nir_build_alu1(&b, modes[m].op, x));
      struct lco_program program = {0};
      char failure[256] = {0};
      bool ok = select_for_evaluation(b.shader, &program, failure, sizeof(failure));
      for (unsigned i = 0; ok && i < ARRAY_SIZE(inputs); ++i) {
         uint32_t actual;
         ok = evaluate(&program, (uint32_t)inputs[i].input, inputs[i].input >> 32,
                       &actual, failure, sizeof(failure));
         const uint16_t expected = inputs[i].expected[modes[m].mode];
         if (ok && !half_matches(actual, expected)) {
            ok = false;
            snprintf(failure, sizeof(failure),
                     "%s(0x%016" PRIx64 "): stored 0x%04x, expected 0x%04x",
                     name, inputs[i].input, actual, expected);
         }
      }
      char test_name[64];
      snprintf(test_name, sizeof(test_name), "%s_from_f64", name);
      lco_contract_check(run, test_name, ok, failure);
      lco_program_finish(&program);
      ralloc_free(b.shader);
   }
}

static void
test_f2f16_from_f64_lowers(struct lco_contract_run *run)
{
   nir_builder builder = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO f64 to f16 lowering");
   /* The compile entry also accepts specialized NIR that introduces a new
    * conversion after preprocessing. Exercise it with a dynamic UBO. */
   nir_def *x =
      nir_load_ubo(&builder, 1, 64, nir_imm_int(&builder, 0),
                   nir_imm_int(&builder, 0), .align_mul = 8, .range = 8);
   nir_def *nearest = nir_f2f16_rtne(&builder, x);
   nir_def *truncated = nir_f2f16_rtz(&builder, x);
   nir_store_output(
      &builder,
      nir_vec2(&builder, nir_f2f32(&builder, nearest),
               nir_f2f32(&builder, truncated)),
      nir_imm_int(&builder, 0), .write_mask = 0x3, .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary = {0};
   const enum lco_status status = lco_compile_shader_nir(builder.shader, NULL, &binary);
   lco_contract_check(run, "f2f16_from_f64_packs",
                      status == LCO_SUCCESS && binary.code_size > 0, binary.error);
   lco_binary_finish(&binary);
   ralloc_free(builder.shader);
}

static void
case_fmax(struct lco_contract_run *run, const char *name, bool raw, bool preserve_nan)
{
   static const float inputs[][2] = {
      {1.0f, 2.0f}, {2.0f, 1.0f}, {-2.0f, -1.0f},
      {NAN, 2.0f}, {2.0f, NAN}, {NAN, NAN},
   };
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "%s", name);
   if (preserve_nan)
      b.fp_math_ctrl = nir_fp_preserve_nan;
   nir_def *x = shader_input(&b);
   nir_def *y = second_input(&b);
   store_result(&b, raw ? nir_fmax_raw_pco(&b, x, y) : nir_fmax(&b, x, y));

   struct lco_program program = {0};
   char failure[256] = {0};
   bool ok = select_for_evaluation(b.shader, &program, failure, sizeof(failure));
   if (ok && !raw && !preserve_nan) {
      unsigned native = 0, guards = 0;
      for (size_t j = 0; j < program.block_count; ++j) {
         const struct lco_block *block = program.blocks[j];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            const enum lco_opcode op = block->instructions[i]->opcode;
            native += op == LCO_OPCODE_V_MAX_F32;
            guards += op == LCO_OPCODE_V_CMP_NEQ_F32 || op == LCO_OPCODE_V_SELECT_B32;
         }
      }
      ok = native == 1 && guards == 0;
      if (!ok)
         snprintf(failure, sizeof(failure), "expected one unguarded native max");
   }
   for (unsigned i = 0; ok && i < ARRAY_SIZE(inputs); ++i) {
      float lhs = inputs[i][0], rhs = inputs[i][1];
      if (!raw && !preserve_nan && (isnan(lhs) || isnan(rhs)))
         continue;
      float expected = raw && (isnan(lhs) || isnan(rhs)) ? NAN : fmaxf(lhs, rhs);
      uint32_t actual;
      ok = evaluate(&program, bits_of_float(lhs), bits_of_float(rhs),
                    &actual, failure, sizeof(failure));
      if (ok && !(isnan(expected) ? isnan(float_of_bits(actual))
                                  : actual == bits_of_float(expected))) {
         ok = false;
         snprintf(failure, sizeof(failure), "%s(%g, %g): stored %g, expected %g",
                  name, lhs, rhs, float_of_bits(actual), expected);
      }
   }
   lco_contract_check(run, name, ok, failure);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}
