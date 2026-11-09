/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_nir_internal.h"
#include "compiler/nir/nir_builder.h"

static nir_def *
high_word(nir_builder *b, nir_def *x)
{
   return nir_unpack_64_2x32_split_y(b, x);
}

static nir_def *
with_high_word(nir_builder *b, nir_def *x, nir_def *hi)
{
   return nir_pack_64_2x32_split(b, nir_unpack_64_2x32_split_x(b, x), hi);
}

static nir_def *
magnitude_high(nir_builder *b, nir_def *x)
{
   return nir_iand_imm(b, high_word(b, x), 0x7fffffff);
}

/* For a subnormal x, (1.fraction - 1) gives |x| * 2^1022 exactly.
 * Restoring the sign after subtraction also preserves negative zero. */
static nir_def *
scale_subnormal_54(nir_builder *b, nir_def *x)
{
   nir_def *hi = high_word(b, x);
   nir_def *fraction = with_high_word(b, x, nir_ior_imm(b, nir_iand_imm(b, hi, 0xfffff),
                                                       0x3ff00000));
   nir_def *mag = nir_fmul_imm(b, nir_fadd_imm(b, fraction, -1.0), 0x1p-968);
   nir_def *sign = nir_iand_imm(b, hi, 0x80000000);
   return with_high_word(b, mag, nir_ior(b, high_word(b, mag), sign));
}

static nir_def *
scale_up_54(nir_builder *b, nir_def *x)
{
   return nir_bcsel(b, nir_ult_imm(b, magnitude_high(b, x), 0x00100000),
                    scale_subnormal_54(b, x), nir_fmul_imm(b, x, 0x1p54));
}

static nir_def *
add_preserve(nir_builder *b, nir_op op, nir_def *x, nir_def *y)
{
   /* A subnormal can affect the rounding of a sum only when the other
    * operand is within 54 binades of the normal boundary. This range
    * also includes every cancellation that can give a subnormal. */
   nir_def *largest = nir_umax(b, magnitude_high(b, x), magnitude_high(b, y));
   nir_def *near = nir_ult_imm(b, largest, 0x03800000);
   nir_def *sum = nir_build_alu2(b, op, scale_up_54(b, x), scale_up_54(b, y));
   nir_def *normal = nir_fmul_imm(b, sum, 0x1p-54);
   /* Within the subnormal range the sum is an exact multiple of
    * 2^(-1074+54). Adding 2^-968 places that integer in the fraction. */
   nir_def *bias = nir_fadd_imm(b, nir_fabs(b, sum), 0x1p-968);
   nir_def *hi = nir_ior(b, nir_iand_imm(b, high_word(b, bias), 0xfffff),
                         nir_iand_imm(b, high_word(b, sum), 0x80000000));
   nir_def *scaled = nir_bcsel(b, nir_ult_imm(b, magnitude_high(b, sum), 0x03700000),
                               with_high_word(b, bias, hi), normal);
   return nir_bcsel(b, near, scaled, nir_build_alu2(b, op, x, y));
}

static nir_def *
compare_preserve(nir_builder *b, nir_op op, nir_def *x, nir_def *y)
{
   nir_def *xh = high_word(b, x), *yh = high_word(b, y);
   nir_def *xl = nir_unpack_64_2x32_split_x(b, x), *yl = nir_unpack_64_2x32_split_x(b, y);
   nir_def *xm = nir_iand_imm(b, xh, 0x7fffffff), *ym = nir_iand_imm(b, yh, 0x7fffffff);
   nir_def *both_zero = nir_ieq_imm(b, nir_ior(b, nir_ior(b, xm, ym), nir_ior(b, xl, yl)), 0);
   nir_def *equal = nir_ior(b, both_zero, nir_iand(b, nir_ieq(b, xh, yh), nir_ieq(b, xl, yl)));
   /* For equal signs, increasing magnitude reverses the order of negatives.
    * Opposite signs order directly, except for the two encodings of zero. */
   nir_def *mag_lt = nir_ior(b, nir_ult(b, xm, ym),
                             nir_iand(b, nir_ieq(b, xm, ym), nir_ult(b, xl, yl)));
   nir_def *neg = nir_ilt_imm(b, xh, 0);
   nir_def *different = nir_ilt_imm(b, nir_ixor(b, xh, yh), 0);
   nir_def *lt = nir_iand(b, nir_inot(b, equal),
                          nir_bcsel(b, different, neg, nir_ixor(b, neg, mag_lt)));
   nir_def *xn = nir_ior(b, nir_ult(b, nir_imm_int(b, 0x7ff00000), xm),
                         nir_iand(b, nir_ieq_imm(b, xm, 0x7ff00000), nir_ine_imm(b, xl, 0)));
   nir_def *yn = nir_ior(b, nir_ult(b, nir_imm_int(b, 0x7ff00000), ym),
                         nir_iand(b, nir_ieq_imm(b, ym, 0x7ff00000), nir_ine_imm(b, yl, 0)));
   nir_def *unordered = nir_ior(b, xn, yn);
   nir_def *ordered = nir_inot(b, unordered);
   switch (op) {
   case nir_op_feq:  return nir_iand(b, ordered, equal);
   case nir_op_fneu: return nir_ior(b, unordered, nir_inot(b, equal));
   case nir_op_fequ: return nir_ior(b, unordered, equal);
   case nir_op_fneo: return nir_iand(b, ordered, nir_inot(b, equal));
   case nir_op_flt:  return nir_iand(b, ordered, lt);
   case nir_op_fge:  return nir_iand(b, ordered, nir_inot(b, lt));
   case nir_op_fltu: return nir_ior(b, unordered, lt);
   case nir_op_fgeu: return nir_ior(b, unordered, nir_inot(b, lt));
   default: {
      nir_def *less = nir_bcsel(b, both_zero, neg, lt);
      nir_def *take_x = op == nir_op_fmin ? less : nir_inot(b, less);
      return nir_bcsel(b, nir_ior(b, yn, nir_iand(b, nir_inot(b, xn), take_x)), x, y);
   }
   }
}

/* Represent a finite nonzero operand as a signed normal significand in
 * [1, 2) in magnitude and a separate unbiased exponent. Keep zeros and
 * nonfinite values in the significand for native special-value arithmetic. */
struct fp64_parts {
   nir_def *unit;
   nir_def *exp;
};

static struct fp64_parts
split_operand(nir_builder *b, nir_def *x)
{
   nir_def *tiny = nir_ult_imm(b, magnitude_high(b, x), 0x00100000);
   nir_def *v = nir_bcsel(b, tiny, scale_subnormal_54(b, x), x);
   nir_def *hi = high_word(b, v);
   nir_def *field = nir_ushr_imm(b, nir_iand_imm(b, hi, 0x7fffffff), 20);
   nir_def *zero = nir_ieq_imm(b, field, 0);
   nir_def *special = nir_ieq_imm(b, field, 2047);
   nir_def *unit_hi = nir_ior_imm(b, nir_iand_imm(b, hi, 0x800fffff), 0x3ff00000);
   nir_def *unit = nir_bcsel(b, nir_ior(b, zero, special), v, with_high_word(b, v, unit_hi));
   nir_def *exp = nir_iadd(b, field, nir_bcsel(b, tiny, nir_imm_int(b, -1077),
                                                nir_imm_int(b, -1023)));
   return (struct fp64_parts){unit, nir_bcsel(b, zero, nir_imm_int(b, -4096), exp)};
}

/* At this bias the binary64 ULP represents 2^-1074 in the final result.
 * A clamped exponent can only be used by a discarded normal path or
 * for a result which rounds to zero. */
static nir_def *
subnormal_bias(nir_builder *b, nir_def *exp)
{
   nir_def *field = nir_iclamp(b, nir_isub(b, nir_imm_int(b, 1), exp),
                               nir_imm_int(b, 1), nir_imm_int(b, 2046));
   return nir_pack_64_2x32_split(b, nir_imm_int(b, 0), nir_ishl_imm(b, field, 20));
}

static nir_def *
pack_scaled(nir_builder *b, nir_def *value, nir_def *exp,
            nir_def *biased, nir_def *bias, bool rtz)
{
   nir_def *hi = high_word(b, value);
   nir_def *sign = nir_iand_imm(b, hi, 0x80000000);
   nir_def *field = nir_ushr_imm(b, magnitude_high(b, value), 20);
   nir_def *final_field = nir_iadd(b, field, exp);
   nir_def *normal = with_high_word(b, value, nir_iadd(b, hi, nir_ishl_imm(b, exp, 20)));
   nir_def *sub_hi = nir_isub(b, high_word(b, biased), high_word(b, bias));
   nir_def *sub = with_high_word(b, biased, nir_ior(b, sign, sub_hi));
   nir_def *finite = nir_bcsel(b, nir_ilt_imm(b, final_field, 1), sub, normal);
   nir_def *inf = nir_pack_64_2x32_split(b, nir_imm_int(b, 0), nir_ior_imm(b, sign, 0x7ff00000));
   nir_def *overflow = rtz ? nir_pack_64_2x32_split(b, nir_imm_int(b, -1),
                                                   nir_ior_imm(b, sign, 0x7fefffff)) : inf;
   finite = nir_bcsel(b, nir_ige_imm(b, final_field, 2047), overflow, finite);
   return nir_bcsel(b, nir_ior(b, nir_ieq_imm(b, field, 0), nir_ieq_imm(b, field, 2047)),
                    value, finite);
}

/* Subtract one from the encoding magnitude, preserving the sign. */
static nir_def *
decrement_magnitude(nir_builder *b, nir_def *v)
{
   nir_def *lo = nir_unpack_64_2x32_split_x(b, v);
   nir_def *borrow = nir_b2i32(b, nir_ieq_imm(b, lo, 0));
   return nir_pack_64_2x32_split(b, nir_iadd_imm(b, lo, -1),
                                 nir_isub(b, high_word(b, v), borrow));
}

static nir_def *
pack_rtz(nir_builder *b, nir_def *truncated, nir_def *exp)
{
   /* Truncating first to 53 bits and then to the subnormal grid gives
    * the same result as a single truncation. Align the latter grid at
    * the bias and undo an upward rounding of the biased magnitude. */
   nir_def *bias = subnormal_bias(b, exp);
   nir_def *mag = nir_fabs(b, truncated);
   nir_def *biased = nir_fadd(b, bias, mag);
   nir_def *up = nir_flt(b, mag, nir_fsub(b, biased, bias));
   biased = nir_bcsel(b, up, decrement_magnitude(b, biased), biased);
   return pack_scaled(b, truncated, exp, biased, bias, true);
}

static nir_def *
truncate_with_residual(nir_builder *b, nir_def *value, nir_def *residual)
{
   nir_def *zero = nir_imm_double(b, 0);
   nir_def *up = nir_bcsel(b, nir_ilt_imm(b, high_word(b, value), 0),
                           nir_flt(b, zero, residual), nir_flt(b, residual, zero));
   return nir_bcsel(b, up, decrement_magnitude(b, value), value);
}

static nir_def *
multiply_scaled(nir_builder *b, nir_def *x, nir_def *y, bool rtz)
{
   struct fp64_parts a = split_operand(b, x), c = split_operand(b, y);
   nir_def *exp = nir_iadd(b, a.exp, c.exp);
   nir_def *value = nir_fmul(b, a.unit, c.unit);
   if (rtz) {
      nir_def *residual = nir_ffma(b, a.unit, c.unit, nir_fneg(b, value));
      return pack_rtz(b, truncate_with_residual(b, value, residual), exp);
   }
   nir_def *bias = subnormal_bias(b, exp);
   /* One fused operation rounds the exact product directly on the subnormal grid. */
   nir_def *biased = nir_ffma(b, nir_fabs(b, a.unit), nir_fabs(b, c.unit), bias);
   return pack_scaled(b, value, exp, biased, bias, false);
}

/* For S = RN(a*b+c), compare the exact product a*b with the exact
 * difference S-c. Each is a rounded leading term plus an exact residual.
 * Distinct leading terms already decide the order by monotonicity of RN.
 * Otherwise compare the residuals. For RTE, nudge a midpoint toward
 * the exact value. For RTZ, undo any rounding away from zero. */
static nir_def *
adjust_fma(nir_builder *b, nir_def *a, nir_def *y, nir_def *c, nir_def *s, bool rtz)
{
   nir_def *p = nir_fmul(b, a, y);
   nir_def *pe = nir_ffma(b, a, y, nir_fneg(b, p));
   nir_def *t = nir_fsub(b, s, c);
   nir_def *neg_c = nir_fneg(b, c);
   nir_def *larger = nir_fge(b, nir_fabs(b, s), nir_fabs(b, c));
   nir_def *big = nir_bcsel(b, larger, s, neg_c);
   nir_def *small = nir_bcsel(b, larger, neg_c, s);
   nir_def *te = nir_fsub(b, small, nir_fsub(b, t, big));
   nir_def *tie = nir_feq(b, p, t);
   nir_def *below = nir_ior(b, nir_flt(b, p, t), nir_iand(b, tie, nir_flt(b, pe, te)));
   nir_def *above = nir_ior(b, nir_flt(b, t, p), nir_iand(b, tie, nir_flt(b, te, pe)));
   if (rtz) {
      nir_def *up = nir_bcsel(b, nir_ilt_imm(b, high_word(b, s), 0), above, below);
      return nir_bcsel(b, up, decrement_magnitude(b, s), s);
   }
   nir_def *lo = nir_unpack_64_2x32_split_x(b, s);
   nir_def *hi = high_word(b, s);
   nir_def *down = nir_ixor(b, below, nir_ilt_imm(b, hi, 0));
   nir_def *step = nir_bcsel(b, down, nir_imm_int(b, -1), nir_imm_int(b, 1));
   nir_def *borrow = nir_iand(b, down, nir_ieq_imm(b, lo, 0));
   nir_def *carry = nir_iand(b, nir_inot(b, down), nir_ieq_imm(b, lo, UINT32_MAX));
   hi = nir_iadd(b, hi, nir_b2i32(b, carry));
   nir_def *adjusted = nir_pack_64_2x32_split(b, nir_iadd(b, lo, step),
                                              nir_isub(b, hi, nir_b2i32(b, borrow)));
   return nir_bcsel(b, nir_ior(b, above, below), adjusted, s);
}

static nir_def *
align_significand(nir_builder *b, nir_def *unit, nir_def *exp, nir_def *common)
{
   /* A normalized binary64 product has at most 106 significant bits.
    * Beyond 200 bits a smaller nonzero term can only break a rounding
    * tie. Keep its sign while bounding the residual arithmetic away from
    * hardware underflow. A power-of-two multiply also preserves specials. */
   nir_def *delta = nir_imax(b, nir_isub(b, exp, common), nir_imm_int(b, -200));
   nir_def *hi = nir_ishl_imm(b, nir_iadd_imm(b, delta, 1023), 20);
   return nir_fmul(b, unit, nir_pack_64_2x32_split(b, nir_imm_int(b, 0), hi));
}

static nir_def *
fma_scaled(nir_builder *b, nir_def *x, nir_def *y, nir_def *z, bool rtz)
{
   struct fp64_parts a = split_operand(b, x), m = split_operand(b, y), c = split_operand(b, z);
   nir_def *product_exp = nir_iadd(b, a.exp, m.exp);
   nir_def *exp = nir_imax(b, product_exp, c.exp);
   nir_def *factor = align_significand(b, a.unit, product_exp, exp);
   nir_def *addend = align_significand(b, c.unit, c.exp, exp);
   nir_def *value = nir_ffma(b, factor, m.unit, addend);
   nir_def *adjusted = adjust_fma(b, factor, m.unit, addend, value, rtz);
   if (rtz)
      return pack_rtz(b, adjusted, exp);
   nir_def *bias = subnormal_bias(b, exp);
   nir_def *mag = nir_fabs(b, value);
   nir_def *biased = nir_fadd(b, mag, bias);
   nir_def *distance = nir_fabs(b, nir_fsub(b, nir_fsub(b, biased, bias), mag));
   nir_def *tie = nir_feq(b, distance, nir_fmul_imm(b, bias, 0x1p-53));
   return pack_scaled(b, value, exp,
                      nir_bcsel(b, tie, nir_fadd(b, nir_fabs(b, adjusted), bias), biased), bias, false);
}

static nir_def *
add_rtz(nir_builder *b, nir_op op, nir_def *x, nir_def *y)
{
   struct fp64_parts a = split_operand(b, x), c = split_operand(b, y);
   nir_def *exp = nir_imax(b, a.exp, c.exp);
   nir_def *lhs = align_significand(b, a.unit, a.exp, exp);
   nir_def *rhs = align_significand(b, c.unit, c.exp, exp);
   if (op == nir_op_fsub)
      rhs = nir_fneg(b, rhs);
   nir_def *sum = nir_fadd(b, lhs, rhs);
   nir_def *larger = nir_fge(b, nir_fabs(b, lhs), nir_fabs(b, rhs));
   nir_def *big = nir_bcsel(b, larger, lhs, rhs);
   nir_def *small = nir_bcsel(b, larger, rhs, lhs);
   nir_def *residual = nir_fsub(b, small, nir_fsub(b, sum, big));
   return pack_rtz(b, truncate_with_residual(b, sum, residual), exp);
}

static bool
lower_fp64_controls(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (nir_op_infos[alu->op].num_inputs < 2 || alu->src[0].src.ssa->bit_size != 64)
      return false;
   /* CPIPE preserves native round-to-nearest arithmetic inputs and results. Its min/max
    * still needs an integer comparison to distinguish subnormal operands. */
   bool rtz = nir_is_rounding_mode_rtz(b->shader->info.float_controls_execution_mode, 64);
   if (!rtz && b->shader->info.stage == MESA_SHADER_COMPUTE &&
       alu->op != nir_op_fmin && alu->op != nir_op_fmax)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = nir_fp_exact | nir_fp_preserve_signed_zero |
                     nir_fp_preserve_nan | nir_fp_preserve_inf;
   nir_def *result;
   switch (alu->op) {
   case nir_op_fmul:
      result = multiply_scaled(b, nir_ssa_for_alu_src(b, alu, 0),
                                 nir_ssa_for_alu_src(b, alu, 1), rtz);
      break;
   case nir_op_ffma:
   case nir_op_ffma_weak:
      result = fma_scaled(b, nir_ssa_for_alu_src(b, alu, 0),
                            nir_ssa_for_alu_src(b, alu, 1), nir_ssa_for_alu_src(b, alu, 2), rtz);
      break;
   case nir_op_fadd:
   case nir_op_fsub: {
      nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *y = nir_ssa_for_alu_src(b, alu, 1);
      result = rtz ? add_rtz(b, alu->op, x, y) : add_preserve(b, alu->op, x, y);
      break;
   }
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_flt:
   case nir_op_fge:
   case nir_op_feq:
   case nir_op_fneu:
   case nir_op_fltu:
   case nir_op_fgeu:
   case nir_op_fequ:
   case nir_op_fneo:
      result = compare_preserve(b, alu->op, nir_ssa_for_alu_src(b, alu, 0),
                                nir_ssa_for_alu_src(b, alu, 1));
      break;
   default:
      return false;
   }
   nir_def_replace(&alu->def, result);
   return true;
}

bool
lco_lower_fp64_controls(nir_shader *nir)
{
   return nir_shader_alu_pass(nir, lower_fp64_controls, nir_metadata_control_flow, NULL);
}
