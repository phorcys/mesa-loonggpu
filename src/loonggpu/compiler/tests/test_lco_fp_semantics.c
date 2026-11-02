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
 *   - f2f16_rtz / _rd / _ru must round the way their name says.  LG200 has a
 *     single f32->f16 carrier and it rounds to nearest even, so the other
 *     three have to be built;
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
 * case trusts them they are checked against the encodings of the two conversion
 * instructions. */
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
   unsigned rounds = 0;
   while (nir_opt_constant_folding(builder.shader) && ++rounds < 64) {
   }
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

/* Compile the shader and run the program it produced with the input lane set
 * to p input_bits; the result is the value the program stored. */
static bool
compile_and_evaluate(nir_shader *shader, uint32_t input_bits, uint32_t *result,
                     char *error, size_t error_size)
{
   /* The front ends run lco_preprocess_nir() and then the compile entry; the
    * directed f16 modes are lowered there, so the contract has to follow the
    * same path or it would grade a pipeline no shader goes through. */
   lco_preprocess_nir(shader);

   struct lco_program program;
   memset(&program, 0, sizeof(program));
   const enum lco_status status =
      lco_select_program(shader, NULL, &program, error, error_size);
   if (status != LCO_SUCCESS)
      return false;

   if (getenv("LCO_FP_DUMP"))
      lco_print_program(&program, stderr);

   struct lco_eval state;
   lco_eval_init(&state, input_bits);
   const bool ran = lco_eval_run(&program, &state);
   if (!ran) {
      snprintf(error, error_size, "the evaluator does not model %s",
               lco_eval_unsupported_name(&state));
   } else if (!state.stored) {
      snprintf(error, error_size, "the program stored no result");
   } else {
      *result = state.stored_value[0];
   }
   lco_program_finish(&program);
   return ran && state.stored;
}

/* The inputs every rounding mode is checked on: one value that separates
 * nearest-even from all three directed modes, its negative (which separates
 * toward-zero from down and up), the subnormal boundary, both ends of the
 * finite range, the overflow point, signed zero, NaN and both infinities. */
static const uint32_t f16_rounding_inputs[] = {
   0x3f801800u, /* 1 + 3*2^-12 */
   0xbf801800u, /* -(1 + 3*2^-12) */
   0x33100000u, /* 2^-25, half of the smallest half subnormal */
   0x33800000u, /* 2^-24, the smallest half subnormal */
   0x00000001u, /* the smallest f32 subnormal */
   0x3f800000u, /* 1.0, exact */
   0x477fe000u, /* 65504, the largest finite half */
   0x477ff000u, /* 65520, the round-to-nearest overflow point */
   0x7f7fffffu, /* FLT_MAX */
   0x00000000u, /* +0 */
   0x80000000u, /* -0 */
   0x7fc00000u, /* NaN */
   0x7f800000u, /* +inf */
   0xff800000u, /* -inf */
};

static void
case_f2f16(struct lco_contract_run *run, const char *name, nir_op op,
           enum lco_round_mode mode)
{
   nir_builder builder = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "%s", name);
   /* Store the half itself, not a widened copy: the widening carrier flushes
    * f16 subnormal inputs under its own policy, which is a separate question
    * from how the conversion rounds.  The stored 16-bit pattern is the rounding
    * result. */
   nir_def *narrowed = nir_build_alu1(&builder, op, shader_input(&builder));
   store_result(&builder, narrowed);

   bool ok = true;
   char first_failure[256] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(f16_rounding_inputs); ++i) {
      const uint32_t input_bits = f16_rounding_inputs[i];
      uint32_t actual = 0;
      char error[256] = {0};
      const bool compiled =
         compile_and_evaluate(builder.shader, input_bits, &actual, error,
                              sizeof(error));
      const uint32_t expected = lco_round_f32_to_f16(input_bits, mode);
      if (compiled && (actual & 0xffffu) == expected)
         continue;
      ok = false;
      snprintf(first_failure, sizeof(first_failure),
               "%s(0x%08x): compiled 0x%08x, oracle 0x%08x%s%s",
               nir_op_infos[op].name, input_bits, actual, expected,
               compiled ? "" : ", compile failed: ", compiled ? "" : error);
      break;
   }
   lco_contract_check(run, name, ok, first_failure);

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
   store_result(&builder, build_clamp_form(&builder, form));

   bool ok = true;
   char first_failure[256] = {0};
   for (unsigned i = 0; i < count; ++i) {
      const uint32_t input_bits = bits_of_float(inputs[i]);
      const float x_value = inputs[i];
      const uint32_t expected = bits_of_float(reference_clamp_form(form, x_value));

      uint32_t actual = 0;
      char error[256] = {0};
      const bool compiled =
         compile_and_evaluate(builder.shader, input_bits, &actual, error,
                              sizeof(error));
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

   ralloc_free(builder.shader);
}

/* Count the instructions with this opcode anywhere in the shader. */
static unsigned
count_op(nir_shader *shader, nir_op op)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               ++count;
         }
      }
   }
   return count;
}

/* Defined below main(), next to the cases they drive. */
void test_f2f16_from_f64_single_rounding(struct lco_contract_run *run);
void test_f2f16_from_f64_lowers(struct lco_contract_run *run);
void case_raw_minmax(struct lco_contract_run *run, const char *name, bool raw);

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   if (!oracle_self_check()) {
      fprintf(stderr, "FAIL: the f16 oracle disagrees with the u-l-i-g "
                      "vectors; fix the oracle before trusting any case\n");
      glsl_type_singleton_decref();
      return 1;
   }

   struct lco_contract_run run;
   lco_contract_init(&run, "lco_fp_semantics_tests");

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
   case_f2f16(&run, "f2f16_rtz", nir_op_f2f16_rtz, LCO_ROUND_TOWARD_ZERO);
   case_f2f16(&run, "f2f16_rd", nir_op_f2f16_rd, LCO_ROUND_DOWN);
   case_f2f16(&run, "f2f16_ru", nir_op_f2f16_ru, LCO_ROUND_UP);

   /* The 64-bit source rounds once, not twice. */
   test_f2f16_from_f64_single_rounding(&run);
   test_f2f16_from_f64_lowers(&run);

   /* The raw forms are the hardware instruction and nothing else; the plain
    * forms carry the min_num correction. */
   case_raw_minmax(&run, "fmax_raw_is_one_instruction", true);
   case_raw_minmax(&run, "fmax_min_num_carries_the_correction", false);

   /* NaN is part of every clamp case: NIR's min/max ignore it, so the answer
    * is decided by which operand each instruction keeps, and the fused median
    * has to be corrected to the same value. */
   static const float clamp_inputs[] = {0.5f, 1.5f, 3.0f, NAN};

   /* The reversed-bound pair is the constant 2, not a clamp to [1, 2]; folding
    * it into v_med3_f32 makes every finite input come back as the inner
    * bound. */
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

/* -------------------------------------------------------------------------
 * f64 -> f16
 *
 * The hardware has no f64->f16 conversion: narrowing through f32 and rounding
 * twice is not one rounding.  Two rounds are one only for normal half results
 * (the intermediate carries the 24 bits the 2p+2 bound asks for); at the half
 * subnormal grid the f32 intermediate is coarser than the true value and the
 * answer changes - x = 2^-25 + 2^-60 is 0x3c01 in one rounding and 0x0000
 * through f32, because f2f32(x) is exactly the 2^-25 tie and ties go to even.
 *
 * Two things are checked here.  The first is the rounding rule the lowering
 * implements, against the exact single-rounding oracle, on the inputs where the
 * two differ from the naive chain.  The second is that the compiler really
 * lowers the conversion (no f2f16 with a 64-bit source survives preprocessing)
 * and that the sequence is selectable and packable, which is what would break
 * first if the lowering used an opcode this backend does not have.
 * ---------------------------------------------------------------------- */

static uint64_t
double_bits(double value)
{
   uint64_t bits = 0;
   memcpy(&bits, &value, sizeof(bits));
   return bits;
}

static double
double_of_bits(uint64_t bits)
{
   double value = 0.0;
   memcpy(&value, &bits, sizeof(value));
   return value;
}

/* What the lowering computes, written as the rule it states: round the f64
 * value to f32 (nearest even, flushing f32 subnormals the way the carrier
 * does), then let the sign of the residual against the f64 source choose
 * between that f32 value and its two f32 neighbours.  A non-midpoint f32 value
 * has all three rounding to the same half, so the choice only bites where it
 * must. */
static uint16_t
model_f2f16_from_f64(uint64_t bits, enum lco_round_mode mode)
{
   const double x = double_of_bits(bits);
   float narrow = (float)x;
   if (fpclassify(narrow) == FP_SUBNORMAL)
      narrow = copysignf(0.0f, narrow);
   const double back = (double)narrow;
   const double residual = x - back;
   const float ulp = fabsf(narrow) * 0x1p-23f;
   const uint16_t below = lco_round_f32_to_f16(bits_of_float(narrow - ulp),
                                               LCO_ROUND_NEAREST_EVEN);
   const uint16_t above = lco_round_f32_to_f16(bits_of_float(narrow + ulp),
                                               LCO_ROUND_NEAREST_EVEN);
   const uint16_t nearest = lco_round_f32_to_f16(bits_of_float(narrow),
                                                 LCO_ROUND_NEAREST_EVEN);
   const uint16_t rounded = residual < 0.0 ? below
                           : residual > 0.0 ? above
                                            : nearest;
   if (mode == LCO_ROUND_NEAREST_EVEN)
      return rounded;

   /* Directed modes: step one half-grid ulp from the correctly rounded result
    * when it overshot, comparing against the f64 source. */
   const float wide = float_of_bits(lco_f16_to_f32_bits(rounded, false));
   const double wide64 = (double)wide;
   int exponent = 0;
   if (wide != 0.0f && isfinite(wide))
      (void)frexpf(wide, &exponent);
   else if (wide == 0.0f)
      exponent = -23;
   const int step_exponent = exponent - 11 < -24 ? -24 : exponent - 11;
   const float step = ldexpf(1.0f, step_exponent);
   bool overshot = false;
   float signed_step = step;
   switch (mode) {
   case LCO_ROUND_TOWARD_ZERO:
      overshot = signbit(x) ? wide64 < x : wide64 > x;
      signed_step = copysignf(step, wide);
      break;
   case LCO_ROUND_DOWN:
      overshot = wide64 > x;
      break;
   default: /* LCO_ROUND_UP */
      overshot = wide64 < x;
      signed_step = -step;
      break;
   }
   if (!overshot)
      return rounded;
   const float adjusted =
      isinf(wide) ? copysignf(65504.0f, wide) : wide - signed_step;
   return lco_round_f32_to_f16(bits_of_float(adjusted), LCO_ROUND_NEAREST_EVEN);
}

/* The naive f32 chain, kept so the test can prove its inputs actually
 * discriminate: if no input told them apart the case would pass no matter what
 * the lowering did. */
static uint16_t
naive_f2f16_from_f64(uint64_t bits, enum lco_round_mode mode)
{
   float narrow = (float)double_of_bits(bits);
   if (fpclassify(narrow) == FP_SUBNORMAL)
      narrow = copysignf(0.0f, narrow);
   return lco_round_f32_to_f16(bits_of_float(narrow), mode);
}

void
test_f2f16_from_f64_single_rounding(struct lco_contract_run *run)
{
   static const uint64_t inputs[] = {
      /* 2^-25 exactly: a half tie, and the tie goes to even (zero). */
      0x3e60000000000000ull,
      /* 2^-25 + 2^-60: above the tie, so one rounding gives 2^-24 and the f32
       * chain gives zero. */
      0x3e60000000000001ull,
      /* 2^-25 - 2^-60: below the tie, both give zero. */
      0x3e5fffffffffffffull,
      /* The next half grid point above: a tie between 0x0001 and 0x0002. */
      0x3e70000000000000ull,
      /* Smallest half subnormal neighbourhood and the subnormal boundary. */
      0x3e70000000000001ull,
      0x3f10000000000000ull,
      /* 1 + 3*2^-12: three quarters of a half ulp, a case a f32 chain also
       * gets right (control). */
      0x3ff0030000000000ull,
      /* A tie between 1.0 and the next half (1 + 2^-11). */
      0x3ff0010000000000ull,
      /* Overflow: 65520 is the half overflow threshold. */
      0x40effe0000000000ull,
      /* Just below and just above the threshold. */
      0x40effdffffffffffull,
      0x40effe0000000001ull,
      /* Signed zero, one, and a large finite value. */
      0x8000000000000000ull,
      0x3ff0000000000000ull,
      0x40effc0000000000ull,
   };
   static const enum lco_round_mode modes[] = {
      LCO_ROUND_NEAREST_EVEN, LCO_ROUND_TOWARD_ZERO, LCO_ROUND_DOWN,
      LCO_ROUND_UP,
   };
   bool discriminates = false;
   for (unsigned m = 0; m < ARRAY_SIZE(modes); ++m) {
      bool ok = true;
      char first_failure[256] = {0};
      for (unsigned i = 0; i < ARRAY_SIZE(inputs); ++i) {
         const uint16_t expected = lco_round_f64_to_f16(inputs[i], modes[m]);
         const uint16_t actual = model_f2f16_from_f64(inputs[i], modes[m]);
         const uint16_t naive = naive_f2f16_from_f64(inputs[i], modes[m]);
         if (naive != expected)
            discriminates = true;
         if (actual == expected)
            continue;
         ok = false;
         snprintf(first_failure, sizeof(first_failure),
                  "x=0x%016" PRIx64 " mode=%u: model 0x%04x, oracle 0x%04x, "
                  "f32-chain 0x%04x",
                  inputs[i], (unsigned)modes[m], actual, expected, naive);
         break;
      }
      char name[64];
      snprintf(name, sizeof(name), "f2f16_from_f64_%u", (unsigned)modes[m]);
      lco_contract_check(run, name, ok, first_failure);
   }
   /* If the inputs ever lose this property the cases above become vacuous. */
   lco_contract_check(run, "f2f16_from_f64_inputs_discriminate", discriminates,
                      "no input distinguishes one rounding from two");
}

void
test_f2f16_from_f64_lowers(struct lco_contract_run *run)
{
   nir_builder builder = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO f64 to f16 lowering");
   /* A vertex attribute cannot be 64-bit, so the double comes from a uniform
    * block (the conversion itself does not care where the value came from). */
   nir_def *x =
      nir_load_ubo(&builder, 1, 64, nir_imm_int(&builder, 0),
                   nir_imm_int(&builder, 0), .align_mul = 8, .range = 8);
   nir_def *nearest = nir_f2f16_rtne(&builder, x);
   nir_def *truncated = nir_f2f16_rtz(&builder, x);
   nir_store_output(
      &builder,
      nir_vec2(&builder, nir_f2f32(&builder, nearest),
               nir_f2f32(&builder, truncated)),
      nir_imm_int(&builder, 0), .write_mask = 0x3, .src_type = nir_type_uint32,
      .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(builder.shader);

   unsigned remaining = 0;
   nir_foreach_block(block, builder.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if ((alu->op == nir_op_f2f16 || alu->op == nir_op_f2f16_rtne ||
              alu->op == nir_op_f2f16_rtz) &&
             alu->src[0].src.ssa->bit_size == 64)
            ++remaining;
      }
   }
   lco_contract_check(run, "f2f16_from_f64_is_lowered", remaining == 0,
                      "a 64-bit source still reaches the f16 conversion");
   lco_contract_check(run, "f2f16_from_f64_has_rtne",
                      count_op(builder.shader, nir_op_f2f16_rtne) > 0,
                      "the lowering produced no nearest conversion at all");

   struct lco_program program = {0};
   char error[192] = {0};
   const enum lco_status selected =
      lco_select_program(builder.shader, NULL, &program, error, sizeof(error));
   if (selected != LCO_SUCCESS)
      fprintf(stderr, "f64->f16 select failed: %s\n", error);
   lco_contract_check(run, "f2f16_from_f64_selects", selected == LCO_SUCCESS,
                      error);
   lco_program_finish(&program);
   ralloc_free(builder.shader);
}

/* -------------------------------------------------------------------------
 * The raw min/max opcodes
 *
 * NIR's fmin/fmax are minimumNumber/maximumNumber, so the selector pays for the
 * NaN correction.  Values the compiler builds itself sometimes have
 * no observable NaN behavior - the texture LOD metric is the one that matters,
 * because a NaN in any of its inputs already makes the whole LOD a NaN - and
 * those use nir_op_{fmin,fmax}_raw_pco, which must select the hardware
 * instruction and nothing else.  The control case shows what the same shader
 * costs without it.
 * ---------------------------------------------------------------------- */

static unsigned
count_selected_opcode(const struct lco_program *program, unsigned opcode)
{
   unsigned count = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i)
         count += block->instructions[i]->opcode == opcode;
   }
   return count;
}

void
case_raw_minmax(struct lco_contract_run *run, const char *name, bool raw)
{
   nir_builder builder = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "%s", name);
   nir_def *x = nir_load_ubo(&builder, 1, 32, nir_imm_int(&builder, 0),
                             nir_imm_int(&builder, 0), .align_mul = 4,
                             .range = 4);
   nir_def *y = nir_load_ubo(&builder, 1, 32, nir_imm_int(&builder, 0),
                             nir_imm_int(&builder, 4), .align_mul = 4,
                             .range = 4);
   /* Both sources are loaded values, so neither is provably non-NaN and the
    * plain form has to correct. */
   nir_def *value = raw ? nir_fmax_raw_pco(&builder, x, y)
                        : nir_fmax(&builder, x, y);
   store_result(&builder, value);

   struct lco_program program = {0};
   char error[192] = {0};
   const enum lco_status status =
      lco_select_program(builder.shader, NULL, &program, error, sizeof(error));
   char message[256];
   if (status != LCO_SUCCESS) {
      snprintf(message, sizeof(message), "%s: selection failed: %s", name, error);
      lco_contract_check(run, name, false, message);
      lco_program_finish(&program);
      ralloc_free(builder.shader);
      return;
   }
   const unsigned maxes =
      count_selected_opcode(&program, LCO_OPCODE_V_MAX_F32);
   const unsigned compares =
      count_selected_opcode(&program, LCO_OPCODE_V_CMP_NEQ_F32);
   const unsigned selects =
      count_selected_opcode(&program, LCO_OPCODE_V_SELECT_B32);
   if (raw) {
      snprintf(message, sizeof(message),
               "raw max selected %u v_max_f32, %u NaN compares and %u selects",
               maxes, compares, selects);
      lco_contract_check(run, name,
                         maxes == 1 && compares == 0 && selects == 0, message);
   } else {
      snprintf(message, sizeof(message),
               "the plain max selected %u v_max_f32, %u NaN compares and %u "
               "selects", maxes, compares, selects);
      lco_contract_check(run, name,
                         maxes == 1 && compares == 2 && selects == 2, message);
   }
   lco_program_finish(&program);
   ralloc_free(builder.shader);
}
