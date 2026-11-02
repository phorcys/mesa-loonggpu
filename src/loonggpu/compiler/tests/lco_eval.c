/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_eval.h"

#include <math.h>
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

/* ---------------------------------------------------------------------------
 * f16 conversions.  These are the CPU oracle side as well as the model of the
 * two converters, so the test uses the same code for "what the program should
 * compute" and "what the converter instruction does".  The encodings pin the
 * two down (test_lco_fp_semantics.c checks them first).
 * ------------------------------------------------------------------------ */

uint16_t
lco_round_f32_to_f16(uint32_t bits, enum lco_round_mode mode)
{
   const uint32_t sign = (bits >> 31) & 1u;
   const uint32_t exponent = (bits >> 23) & 0xffu;
   const uint32_t mantissa = bits & 0x7fffffu;
   const uint16_t sign_bit = (uint16_t)(sign << 15);

   if (exponent == 0xffu) {
      if (mantissa == 0)
         return (uint16_t)(sign_bit | 0x7c00u);
      /* Quiet the NaN and keep the top ten payload bits. */
      return (uint16_t)(sign_bit | 0x7e00u | (mantissa >> 13));
   }
   /* Every f32 subnormal is far below the smallest f16 subnormal, so the
    * nearest modes round it to zero.  The outward modes still have to leave
    * it: rounding toward +inf moves a positive subnormal up to the smallest
    * half subnormal, and rounding toward -inf does the same for a negative
    * one. */
   if (exponent == 0) {
      if (mantissa == 0)
         return sign_bit;
      if (mode == LCO_ROUND_UP && !sign)
         return 0x0001u;
      if (mode == LCO_ROUND_DOWN && sign)
         return (uint16_t)(sign_bit | 0x0001u);
      return sign_bit;
   }

   const int32_t value_exponent = (int32_t)exponent - 127;
   int drop = 13;
   if (value_exponent < -14)
      drop += -14 - value_exponent;
   if (drop >= 32)
      return sign_bit;

   const uint32_t significand = (1u << 23) | mantissa;
   uint32_t quotient = significand >> drop;
   const uint32_t remainder = significand & ((1u << drop) - 1u);
   const uint32_t half = 1u << (drop - 1);

   bool increment = false;
   switch (mode) {
   case LCO_ROUND_NEAREST_EVEN:
      increment = remainder > half || (remainder == half && (quotient & 1u));
      break;
   case LCO_ROUND_TOWARD_ZERO:
      break;
   case LCO_ROUND_DOWN:
      increment = sign ? remainder != 0 : false;
      break;
   case LCO_ROUND_UP:
      increment = sign ? false : remainder != 0;
      break;
   }
   if (increment)
      ++quotient;

   if (value_exponent >= -14) {
      int32_t exponent_field = value_exponent + 15;
      if (quotient == 0x800u) { /* rounding carried into the next binade */
         ++exponent_field;
         quotient = 0x400u;
      }
      if (exponent_field >= 31) {
         /* Overflow: the unbounded result is at or beyond 2^16, and only the
          * rounding direction decides between an infinity and the largest
          * finite half (IEEE 754-2019 7.4): nearest goes to infinity, toward
          * zero to 65504, and the outward modes go to infinity only in the
          * direction they round. */
         switch (mode) {
         case LCO_ROUND_NEAREST_EVEN:
            return (uint16_t)(sign_bit | 0x7c00u);
         case LCO_ROUND_TOWARD_ZERO:
            return (uint16_t)(sign_bit | 0x7bffu);
         case LCO_ROUND_DOWN:
            return (uint16_t)(sign ? (sign_bit | 0x7c00u)
                                   : (sign_bit | 0x7bffu));
         case LCO_ROUND_UP:
            return (uint16_t)(sign ? (sign_bit | 0x7bffu)
                                   : (sign_bit | 0x7c00u));
         }
      }
      return (uint16_t)(sign_bit | ((uint16_t)exponent_field << 10) |
                        (quotient & 0x3ffu));
   }

   /* Subnormal: the quotient is the count of 2^-24 units.  A carry out of the
    * subnormal field lands on the smallest normal. */
   if (quotient >= 0x400u)
      return (uint16_t)(sign_bit | 0x0400u);
   return (uint16_t)(sign_bit | (uint16_t)quotient);
}

uint16_t
lco_round_f64_to_f16(uint64_t bits, enum lco_round_mode mode)
{
   const uint32_t sign = (uint32_t)(bits >> 63) & 1u;
   const uint32_t exponent = (uint32_t)((bits >> 52) & 0x7ffu);
   const uint64_t mantissa = bits & ((UINT64_C(1) << 52) - 1u);
   const uint16_t sign_bit = (uint16_t)(sign << 15);

   if (exponent == 0x7ffu) {
      if (mantissa == 0)
         return (uint16_t)(sign_bit | 0x7c00u);
      /* Quiet the NaN and keep the top ten payload bits. */
      return (uint16_t)(sign_bit | 0x7e00u | (uint16_t)(mantissa >> 42));
   }
   /* Every f64 subnormal is far below the smallest half subnormal, so the
    * nearest modes round it to zero and only the outward modes have to leave
    * it. */
   if (exponent == 0) {
      if (mantissa == 0)
         return sign_bit;
      if (mode == LCO_ROUND_UP && !sign)
         return 0x0001u;
      if (mode == LCO_ROUND_DOWN && sign)
         return (uint16_t)(sign_bit | 0x0001u);
      return sign_bit;
   }

   const int32_t value_exponent = (int32_t)exponent - 1023;
   int drop = 42;
   if (value_exponent < -14)
      drop += -14 - value_exponent;
   if (drop >= 64)
      return sign_bit;

   const uint64_t significand = (UINT64_C(1) << 52) | mantissa;
   uint64_t quotient = significand >> drop;
   const uint64_t remainder =
      drop ? (significand & ((UINT64_C(1) << drop) - 1u)) : 0;
   const uint64_t half = drop ? (UINT64_C(1) << (drop - 1)) : 0;

   bool increment = false;
   switch (mode) {
   case LCO_ROUND_NEAREST_EVEN:
      increment = remainder > half || (remainder == half && (quotient & 1u));
      break;
   case LCO_ROUND_TOWARD_ZERO:
      break;
   case LCO_ROUND_DOWN:
      increment = sign ? remainder != 0 : false;
      break;
   case LCO_ROUND_UP:
      increment = sign ? false : remainder != 0;
      break;
   }
   if (increment)
      ++quotient;

   if (value_exponent >= -14) {
      int32_t exponent_field = value_exponent + 15;
      if (quotient == 0x800u) {
         ++exponent_field;
         quotient = 0x400u;
      }
      if (exponent_field >= 31) {
         /* IEEE 754-2019 7.4: only the rounding direction decides between an
          * infinity and the largest finite half. */
         switch (mode) {
         case LCO_ROUND_NEAREST_EVEN:
            return (uint16_t)(sign_bit | 0x7c00u);
         case LCO_ROUND_TOWARD_ZERO:
            return (uint16_t)(sign_bit | 0x7bffu);
         case LCO_ROUND_DOWN:
            return (uint16_t)(sign ? (sign_bit | 0x7c00u)
                                   : (sign_bit | 0x7bffu));
         case LCO_ROUND_UP:
            return (uint16_t)(sign ? (sign_bit | 0x7bffu)
                                   : (sign_bit | 0x7c00u));
         }
      }
      return (uint16_t)(sign_bit | ((uint16_t)exponent_field << 10) |
                        ((uint16_t)quotient & 0x3ffu));
   }

   /* Subnormal: the quotient counts 2^-24 units; a carry out of the field
    * lands on the smallest normal. */
   if (quotient >= 0x400u)
      return (uint16_t)(sign_bit | 0x0400u);
   return (uint16_t)(sign_bit | (uint16_t)quotient);
}

/* Rounding an f64 to f16 in one step.  The hardware chain is f64 -> f32 -> f16
 * and two roundings are not one, so the reference has to round from
 * the full 53-bit significand.  The structure mirrors lco_round_f32_to_f16():
 * the significand is twice as long and the normal-half drop is 42 bits instead
 * of 13. */
uint32_t
lco_f16_to_f32_bits(uint16_t half, bool denormals_are_zero)
{
   const uint32_t sign = (uint32_t)(half >> 15) << 31;
   const uint32_t exponent = (half >> 10) & 0x1fu;
   uint32_t mantissa = half & 0x3ffu;

   if (exponent == 0x1fu)
      return sign | 0x7f800000u | (mantissa << 13);
   if (exponent == 0) {
      if (mantissa == 0 || denormals_are_zero)
         return sign;
      unsigned shift = 0;
      while (!(mantissa & 0x400u)) {
         mantissa <<= 1;
         ++shift;
      }
      mantissa &= 0x3ffu;
      const int32_t value_exponent = -14 - (int32_t)shift;
      return sign | ((uint32_t)(value_exponent + 127) << 23) | (mantissa << 13);
   }
   return sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
}

/* --------------------------------------------------------------------------
 * The interpreter.
 * ----------------------------------------------------------------------- */

static uint32_t
eval_read(const struct lco_eval *state, struct lco_index index, unsigned lane)
{
   switch (index.kind) {
   case LCO_INDEX_CONSTANT:
      return index.value;
   case LCO_INDEX_TEMP:
      return index.value < LCO_EVAL_TEMPS ? state->temps[index.value][lane] : 0;
   case LCO_INDEX_FIXED:
      if (index.reg_class == LCO_REG_VGPR)
         return index.value < LCO_EVAL_VGPRS ? state->vgpr[index.value][lane]
                                             : 0;
      if (index.reg_class == LCO_REG_LANE_MASK &&
          index.value >= LCO_PREDICATE_BASE &&
          index.value < LCO_PREDICATE_BASE + LCO_PREDICATE_COUNT)
         return state->mask[index.value - LCO_PREDICATE_BASE];
      if (index.reg_class == LCO_REG_SGPR && index.value < LCO_EVAL_SGPRS)
         return state->sgpr[index.value];
      return 0;
   default:
      return 0;
   }
}

static void
eval_store(struct lco_eval *state, struct lco_index index, unsigned lane,
           uint32_t value)
{
   if (index.kind == LCO_INDEX_TEMP && index.value < LCO_EVAL_TEMPS)
      state->temps[index.value][lane] = value;
   else if (index.kind == LCO_INDEX_FIXED &&
            index.reg_class == LCO_REG_VGPR && index.value < LCO_EVAL_VGPRS)
      state->vgpr[index.value][lane] = value;
   else if (index.kind == LCO_INDEX_FIXED &&
            index.reg_class == LCO_REG_LANE_MASK &&
            index.value >= LCO_PREDICATE_BASE &&
            index.value < LCO_PREDICATE_BASE + LCO_PREDICATE_COUNT)
      state->mask[index.value - LCO_PREDICATE_BASE] = value;
   else if (index.kind == LCO_INDEX_FIXED &&
            index.reg_class == LCO_REG_SGPR && index.value < LCO_EVAL_SGPRS)
      state->sgpr[index.value] = value;
}

/* Whether a destination names a slot in the scalar file.  The lane-mask
 * registers take their place there, and so does the temporary that carries a
 * mask bit word: one word per register, the same for every lane. */
static bool
eval_scalar_destination(struct lco_index index)
{
   if (index.kind != LCO_INDEX_TEMP && index.kind != LCO_INDEX_FIXED)
      return false;
   return index.reg_class == LCO_REG_SGPR ||
          index.reg_class == LCO_REG_LANE_MASK;
}

/* Write a destination.  PJ2 gates the lane file only: a scalar instruction
 * cannot even carry a selector, and a mask register is one word the whole wave
 * shares, so a scalar destination is written in every lane slot whatever mask
 * the instruction runs under.  Gating it would leave the word stale exactly
 * when lane 0 sits in another arm - the scalar readers here read lane 0 - which
 * is what the nested-mask fixture does at depth 5, where every arm keeps its
 * mask live to the end. */
static void
eval_write(struct lco_eval *state, struct lco_index index, unsigned lane,
           uint32_t value)
{
   if (eval_scalar_destination(index)) {
      for (unsigned l = 0; l < LCO_EVAL_LANES; ++l)
         eval_store(state, index, l, value);
      return;
   }
   if (((state->lane_enable >> lane) & 1u) != 0u)
      eval_store(state, index, lane, value);
}

/* Write a wave-wide value into every lane slot.  A mask word is one value the
 * whole wave shares, so the per-instruction gate does not apply to it: a gated
 * compare still leaves a word behind, computed from the lanes its gate covers -
 * skipping the write wholesale would leave the slots a scalar read depends on
 * (they read lane 0) holding whatever was there before. */
static void
eval_write_wave(struct lco_eval *state, struct lco_index index, uint32_t value)
{
   const uint32_t saved = state->lane_enable;
   state->lane_enable = ~0u;
   for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
      eval_write(state, index, lane, value);
   state->lane_enable = saved;
}

/* A predicate operand is either a lane-mask temporary (one 0xffff/0 per lane)
 * or an SCC.  Nonzero means the true operand is selected. */
static bool
eval_predicate(const struct lco_eval *state, struct lco_index index,
               unsigned lane)
{
   if (index.kind == LCO_INDEX_FIXED && index.reg_class == LCO_REG_LANE_MASK &&
       index.value >= LCO_PREDICATE_BASE &&
       index.value < LCO_PREDICATE_BASE + LCO_PREDICATE_COUNT)
      return (state->mask[index.value - LCO_PREDICATE_BASE] >> lane) & 1u;
   if (index.kind == LCO_INDEX_FIXED && index.reg_class == LCO_REG_SCC)
      return state->sgpr[0] != 0;
   return eval_read(state, index, lane) != 0;
}

/* Hardware-faithful min/max for this model: NaN wins over the other operand
 * (v_min_f32/v_max_f32 propagate, they do not order). */
static uint32_t
eval_minmax(uint32_t lhs, uint32_t rhs, bool is_min)
{
   const float x = float_of_bits(lhs), y = float_of_bits(rhs);
   if (isnan(x))
      return lhs;
   if (isnan(y))
      return rhs;
   return is_min ? (y < x ? rhs : lhs) : (y > x ? rhs : lhs);
}

static uint32_t
eval_median3(uint32_t a, uint32_t b, uint32_t c)
{
   const float fa = float_of_bits(a), fb = float_of_bits(b),
               fc = float_of_bits(c);
   if (isnan(fa))
      return a;
   if (isnan(fb))
      return b;
   if (isnan(fc))
      return c;
   if ((fa <= fb && fb <= fc) || (fc <= fb && fb <= fa))
      return b;
   if ((fb <= fa && fa <= fc) || (fc <= fa && fa <= fb))
      return a;
   return c;
}

/* The source modifiers the selector puts on an operand: |x| clears the sign
 * and -x flips it.  This is the float reading; the integer fixtures express a
 * negation with v_ineg_i32 instead of a modifier, so an integer source never
 * carries one. */
static uint32_t
eval_modify(uint32_t bits, uint8_t modifiers)
{
   if (modifiers & LCO_SRC_MOD_ABS)
      bits &= 0x7fffffffu;
   if (modifiers & LCO_SRC_MOD_NEG)
      bits ^= 0x80000000u;
   return bits;
}

/* Whether an opcode writes a lane-mask word rather than a per-lane value.  The
 * hardware keeps a compare result as one word with a bit per lane, and every
 * consumer downstream (s_mov of a mask, a select condition, a czb) reads that
 * word - so the model collects the bits instead of writing 0xffff per lane. */
static bool
eval_opcode_writes_lane_bits(enum lco_opcode opcode)
{
   switch (opcode) {
   case LCO_OPCODE_V_CMP_LG_I32:
   case LCO_OPCODE_V_CMP_IMM_LG_I32:
   case LCO_OPCODE_V_CMP_EQ_I32:
   case LCO_OPCODE_V_CMP_IMM_EQ_I32:
   case LCO_OPCODE_V_CMP_LT_I32:
   case LCO_OPCODE_V_CMP_IMM_LT_I32:
   case LCO_OPCODE_V_CMP_LE_I32:
   case LCO_OPCODE_V_CMP_IMM_LE_I32:
   case LCO_OPCODE_V_CMP_GT_I32:
   case LCO_OPCODE_V_CMP_IMM_GT_I32:
   case LCO_OPCODE_V_CMP_GE_I32:
   case LCO_OPCODE_V_CMP_IMM_GE_I32:
   case LCO_OPCODE_V_CMP_EQ_U32:
   case LCO_OPCODE_V_CMP_IMM_EQ_U32:
   case LCO_OPCODE_V_CMP_LT_U32:
   case LCO_OPCODE_V_CMP_IMM_LT_U32:
   case LCO_OPCODE_V_CMP_GT_U32:
   case LCO_OPCODE_V_CMP_IMM_GT_U32:
   case LCO_OPCODE_V_CMP_GE_U32:
   case LCO_OPCODE_V_CMP_IMM_GE_U32:
   case LCO_OPCODE_V_CMP_NEQ_F32:
   case LCO_OPCODE_V_CMP_EQ_F32:
   case LCO_OPCODE_V_CMP_LT_F32:
   case LCO_OPCODE_V_CMP_LE_F32:
   case LCO_OPCODE_V_CMP_GT_F32:
   case LCO_OPCODE_V_CMP_GE_F32:
   case LCO_OPCODE_V_CMP_TRU_F32:
   case LCO_OPCODE_V_CMP_IMM_NEQ_F32:
   case LCO_OPCODE_V_CMP_IMM_EQ_F32:
   case LCO_OPCODE_V_CMP_IMM_LT_F32:
   case LCO_OPCODE_V_CMP_IMM_LE_F32:
   case LCO_OPCODE_V_CMP_IMM_GT_F32:
   case LCO_OPCODE_V_CMP_IMM_GE_F32:
      return true;
   default:
      return false;
   }
}

static void
eval_alu(struct lco_eval *state, const struct lco_instr *instr)
{
   const bool lane_bits = eval_opcode_writes_lane_bits(instr->opcode);
   uint32_t collected = 0;
   for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
      const uint32_t a = eval_modify(eval_read(state, instr->srcs[0], lane),
                                     instr->srcs[0].modifiers);
      const uint32_t b =
         instr->num_srcs > 1
            ? eval_modify(eval_read(state, instr->srcs[1], lane),
                          instr->srcs[1].modifiers)
            : 0;
      const uint32_t c =
         instr->num_srcs > 2
            ? eval_modify(eval_read(state, instr->srcs[2], lane),
                          instr->srcs[2].modifiers)
            : 0;
      uint32_t result = 0;
      switch (instr->opcode) {
      case LCO_OPCODE_V_MOV_IMM_B32:
      case LCO_OPCODE_V_MOV_B32:
      case LCO_OPCODE_P_COPY:
         result = a;
         break;
      case LCO_OPCODE_V_MUL_I32:
      case LCO_OPCODE_V_MUL_IMM_I32:
      case LCO_OPCODE_V_MUL_U32:
      case LCO_OPCODE_V_MUL_IMM_U32:
         result = a * b;
         break;
      /* v_mad_i32: d = a * b + c, wrapped modulo 2^32.  The selector
       * fuses multiply-add shapes, so the model needs the fused form or the
       * differential fixtures fail to evaluate at all. */
      case LCO_OPCODE_V_MAD_I32:
         result = a * b + c;
         break;
      case LCO_OPCODE_V_XOR_B32:
      case LCO_OPCODE_V_XOR_IMM_B32:
         result = a ^ b;
         break;
      case LCO_OPCODE_V_AND_B32:
         result = a & b;
         break;
      case LCO_OPCODE_V_OR_B32:
         result = a | b;
         break;
      case LCO_OPCODE_V_NOT_B32:
         result = ~a;
         break;
      case LCO_OPCODE_V_ADD_U32:
      case LCO_OPCODE_V_ADD_I32:
      case LCO_OPCODE_V_ADD_IMM_U32:
         result = a + b;
         break;
      case LCO_OPCODE_V_SUB_U32:
      case LCO_OPCODE_V_SUB_IMM_U32:
         result = a - b;
         break;
      case LCO_OPCODE_V_INEG_I32:
         result = 0u - a;
         break;
      case LCO_OPCODE_V_ABS_F32:
         result = a & 0x7fffffffu;
         break;
      case LCO_OPCODE_V_COPYSIGN_F32:
      case LCO_OPCODE_V_COPYSIGN_IMM_F32:
         /* Magnitude of src0, sign of src1. */
         result = (a & 0x7fffffffu) | (b & 0x80000000u);
         break;
      case LCO_OPCODE_V_SUB_I32: {
         result = a - b;
         /* The second definition is the borrow mask the VOP2 form produces;
          * nothing in these fixtures reads it, but leaving it zero would be a
          * lie about the instruction. */
         if (instr->num_defs > 1)
            eval_write(state, instr->defs[1], lane,
                       (a < b) ? (1u << lane) : 0u);
         break;
      }
      case LCO_OPCODE_V_SLL_B32:
         result = a << (b & 31u);
         break;
      case LCO_OPCODE_V_SRA_B32:
         result = (uint32_t)((int32_t)a >> (b & 31u));
         break;
      case LCO_OPCODE_V_MAX_I32:
      case LCO_OPCODE_V_MAX_IMM_I32:
         result = ((int32_t)a > (int32_t)b) ? a : b;
         break;
      case LCO_OPCODE_V_MIN_I32:
      case LCO_OPCODE_V_MIN_IMM_I32:
         result = ((int32_t)a < (int32_t)b) ? a : b;
         break;
      case LCO_OPCODE_V_CMP_LG_I32:
      case LCO_OPCODE_V_CMP_IMM_LG_I32:
         result = (a != b) ? (1u << lane) : 0u;
         break;
      /* The ordered integer compares, signed and unsigned, register and
       * immediate: the selector emits whichever fits the operand. */
      case LCO_OPCODE_V_CMP_EQ_I32:
      case LCO_OPCODE_V_CMP_IMM_EQ_I32:
         result = ((int32_t)a == (int32_t)b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_CMP_LT_I32:
      case LCO_OPCODE_V_CMP_IMM_LT_I32:
         result = ((int32_t)a < (int32_t)b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_CMP_LE_I32:
      case LCO_OPCODE_V_CMP_IMM_LE_I32:
         result = ((int32_t)a <= (int32_t)b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_CMP_GT_I32:
      case LCO_OPCODE_V_CMP_IMM_GT_I32:
         result = ((int32_t)a > (int32_t)b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_CMP_GE_I32:
      case LCO_OPCODE_V_CMP_IMM_GE_I32:
         result = ((int32_t)a >= (int32_t)b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_CMP_EQ_U32:
      case LCO_OPCODE_V_CMP_IMM_EQ_U32:
         result = (a == b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_CMP_LT_U32:
      case LCO_OPCODE_V_CMP_IMM_LT_U32:
         result = (a < b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_CMP_GT_U32:
      case LCO_OPCODE_V_CMP_IMM_GT_U32:
         result = (a > b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_CMP_GE_U32:
      case LCO_OPCODE_V_CMP_IMM_GE_U32:
         result = (a >= b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_FREXP_EXP_I32_F32: {
         /* frexp's exponent: v = m * 2^e with 0.5 <= |m| < 1.  Zero, infinity
          * and NaN have no exponent and report 0. */
         const float value = float_of_bits(a);
         int exponent = 0;
         if (isfinite(value) && value != 0.0f)
            (void)frexpf(value, &exponent);
         result = (uint32_t)exponent;
         break;
      }
      case LCO_OPCODE_V_ADD_F32:
         result = bits_of_float(float_of_bits(a) + float_of_bits(b));
         break;
      case LCO_OPCODE_V_SUB_F32:
         result = bits_of_float(float_of_bits(a) - float_of_bits(b));
         break;
      case LCO_OPCODE_V_MUL_F32:
         result = bits_of_float(float_of_bits(a) * float_of_bits(b));
         break;
      case LCO_OPCODE_V_FMA_F32:
         result = bits_of_float(fmaf(float_of_bits(a), float_of_bits(b),
                                     float_of_bits(c)));
         break;
      case LCO_OPCODE_V_MIN_F32:
         result = eval_minmax(a, b, true);
         break;
      case LCO_OPCODE_V_MAX_F32:
         result = eval_minmax(a, b, false);
         break;
      case LCO_OPCODE_V_MED3_F32:
         result = eval_median3(a, b, c);
         break;
      case LCO_OPCODE_V_FCVT_F16_F32:
         result = lco_round_f32_to_f16(a, LCO_ROUND_NEAREST_EVEN);
         break;
      case LCO_OPCODE_V_FCVT_F32_F16:
         /* Widening is exact here: FpPolicy's default has daz off, and the
          * half-subnormal row is an explicit daz policy rather than the default
          * behaviour.  Whether the hardware flushes a half subnormal input is
          * not established. */
         result = lco_f16_to_f32_bits((uint16_t)a, false);
         break;
      case LCO_OPCODE_V_PACK_F16RTZ_F32:
         result = (lco_round_f32_to_f16(b, LCO_ROUND_TOWARD_ZERO) << 16) |
                  lco_round_f32_to_f16(a, LCO_ROUND_TOWARD_ZERO);
         break;
      case LCO_OPCODE_V_SELECT_B32:
         /* The condition is a word whose bit `lane` decides. */
         result = ((eval_read(state, instr->srcs[2], lane) >> lane) & 1u) != 0u
                     ? a
                     : b;
         break;
      case LCO_OPCODE_V_CMP_NEQ_F32:
         result = float_of_bits(a) != float_of_bits(b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_CMP_EQ_F32:
         result = float_of_bits(a) == float_of_bits(b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_CMP_LT_F32:
         result = float_of_bits(a) < float_of_bits(b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_CMP_LE_F32:
         result = float_of_bits(a) <= float_of_bits(b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_CMP_GT_F32:
         result = float_of_bits(a) > float_of_bits(b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_CMP_GE_F32:
         result = float_of_bits(a) >= float_of_bits(b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_CMP_TRU_F32:
         result = 1u << lane;
         break;
      /* The immediate forms compare src0 against the literal in src1; the
       * compare itself is the same. */
      case LCO_OPCODE_V_CMP_IMM_NEQ_F32:
         result = float_of_bits(a) != float_of_bits(b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_CMP_IMM_EQ_F32:
         result = float_of_bits(a) == float_of_bits(b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_CMP_IMM_LT_F32:
         result = float_of_bits(a) < float_of_bits(b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_CMP_IMM_LE_F32:
         result = float_of_bits(a) <= float_of_bits(b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_CMP_IMM_GT_F32:
         result = float_of_bits(a) > float_of_bits(b) ? (1u << lane) : 0u;
         break;
      case LCO_OPCODE_V_CMP_IMM_GE_F32:
         result = float_of_bits(a) >= float_of_bits(b) ? (1u << lane) : 0u;
         break;
      default:
         state->unsupported = true;
         state->unsupported_opcode = instr->opcode;
         return;
      }
      if (lane_bits) {
         /* A gated compare only writes the lanes its mask covers, so only those
          * lanes contribute a bit to the word it leaves behind. */
         if (((state->lane_enable >> lane) & 1u) != 0u)
            collected |= result;
      }
      else
         eval_write(state, instr->defs[0], lane, result);
   }
   if (lane_bits)
      /* One word, visible to every lane: that is what a mask register holds,
       * and a lane reads the same word as any other (the bit it acts on is its
       * own).  The wave-wide write is not gated - see eval_write_wave. */
      eval_write_wave(state, instr->defs[0], collected);
}

static bool
eval_parallel_copy(struct lco_eval *state, const struct lco_instr *instr)
{
   for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
      uint32_t staged[LCO_MAX_DEFS];
      const unsigned count =
         instr->num_defs < instr->num_srcs ? instr->num_defs : instr->num_srcs;
      for (unsigned i = 0; i < count; ++i)
         staged[i] = eval_read(state, instr->srcs[i], lane);
      for (unsigned i = 0; i < count; ++i)
         eval_write(state, instr->defs[i], lane, staged[i]);
   }
   return true;
}

static bool
eval_is_parallel_copy(enum lco_opcode opcode)
{
   switch (opcode) {
   case LCO_OPCODE_P_PARALLELCOPY2:
   case LCO_OPCODE_P_PARALLELCOPY3:
   case LCO_OPCODE_P_PARALLELCOPY4:
   case LCO_OPCODE_P_PARALLELCOPY5:
   case LCO_OPCODE_P_PARALLELCOPY6:
   case LCO_OPCODE_P_PARALLELCOPY8:
   case LCO_OPCODE_P_PARALLELCOPY9:
   case LCO_OPCODE_P_PARALLELCOPY10:
      return true;
   default:
      return false;
   }
}

void
lco_eval_init_lanes(struct lco_eval *state, const uint32_t *values,
                    unsigned count)
{
   lco_eval_init(state, count ? values[0] : 0u);
   state->per_lane_load = true;
   for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
      state->load_value_lane[lane] = lane < count ? values[lane] : 0u;
}

void
lco_eval_init(struct lco_eval *state, uint32_t load_value)
{
   memset(state, 0, sizeof(*state));
   state->load_value = load_value;
   /* Word 0 starts as the input value, so a fixture whose load uses the
    * constant address 0 reads the value under test and a fixture that stores
    * before loading sees its own write. */
   state->memory[0] = load_value;
   /* p0 is the wave's own lanes at entry; p1..p3 are undefined there and start
    * at zero. */
   state->mask[0] = LCO_EVAL_LANES >= 32 ? ~0u
                                        : ((1u << LCO_EVAL_LANES) - 1u);
   state->lane_enable = ~0u;
}

const char *
lco_eval_unsupported_name(const struct lco_eval *state)
{
   if (!state->unsupported || state->unsupported_opcode >= LCO_OPCODE_COUNT)
      return "";
   return lco_opcode_infos[state->unsupported_opcode].name;
}

bool
lco_eval_run(const struct lco_program *program, struct lco_eval *state)
{
   size_t block = 0;
   for (unsigned step = 0; step < LCO_EVAL_STEPS; ++step) {
      if (block >= program->block_count)
         return true;
      const struct lco_block *current = program->blocks[block];
      bool jumped = false;
      for (size_t i = 0; i < current->instruction_count; ++i) {
         const struct lco_instr *instr = current->instructions[i];
         /* Which lanes this instruction may write.  An instruction the mask
          * emission gated names the register its domain lives in; everything
          * else writes every lane. */
         /* An instruction runs under the mask its PJ2 names; with no execution
          * domain that is the live mask, which is p0.  A program that never
          * went through the mask emission leaves p0 at the wave's own lanes,
          * so this is "every lane" for it. */
         state->lane_enable =
            state->mask[instr->pj2 < LCO_PREDICATE_COUNT ? instr->pj2 : 0];
         if (eval_is_parallel_copy(instr->opcode)) {
            eval_parallel_copy(state, instr);
            continue;
         }
         switch (instr->opcode) {
         case LCO_OPCODE_CHECK:
            continue;
         case LCO_OPCODE_EXIT:
            state->steps = step;
            return true;
         case LCO_OPCODE_B:
            block = instr->srcs[0].value;
            jumped = true;
            break;
         case LCO_OPCODE_CZB: {
            /* czb branches when the scalar condition is ZERO.  A mask
             * register read as a scalar is a bit word, so every lane reads the
             * same value and the branch is uniform; a condition that still
             * differs per lane is control flow this model does not cover, and
             * saying so beats picking a path. */
            bool any_zero = false, any_nonzero = false;
            for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
               if (eval_read(state, instr->srcs[0], lane) == 0)
                  any_zero = true;
               else
                  any_nonzero = true;
            }
            if (any_zero && any_nonzero) {
               state->unsupported = true;
               state->unsupported_opcode = instr->opcode;
               state->steps = step;
               return false;
            }
            if (!any_nonzero) {
               block = instr->srcs[1].value;
               jumped = true;
            }
            break;
         }
         case LCO_OPCODE_LOAD_V_BUFF_B32:
         case LCO_OPCODE_LOAD_V_BUFF_FMTDESC_C1:
         case LCO_OPCODE_LOAD_V_BUFF_FMTDESC_C2:
         case LCO_OPCODE_LOAD_V_BUFF_FMTDESC_C3:
         case LCO_OPCODE_LOAD_V_BUFF_FMTDESC_C4:
            /* A constant address reads the memory image; anything else is the
             * fixture's single input (raw buffer load or a formatted vertex
             * fetch). */
            if (instr->num_srcs >= 3 &&
                instr->srcs[instr->num_srcs - 1].kind == LCO_INDEX_CONSTANT) {
               const uint32_t word =
                  instr->srcs[instr->num_srcs - 1].value / 4u;
               const uint32_t value =
                  word < ARRAY_SIZE(state->memory) ? state->memory[word] : 0u;
               for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
                  eval_write(state, instr->defs[0], lane,
                             state->per_lane_load ? state->load_value_lane[lane]
                                                  : value);
            } else {
               for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
                  eval_write(state, instr->defs[0], lane,
                             state->per_lane_load ? state->load_value_lane[lane]
                                                  : state->load_value);
            }
            break;
         case LCO_OPCODE_STORE_V_BUFF_B32:


            for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
               if (((state->lane_enable >> lane) & 1u) != 0u)
                  state->stored_value[lane] =
                     eval_read(state, instr->srcs[0], lane);
            state->stored = true;
            if (instr->num_srcs >= 3 &&
                instr->srcs[instr->num_srcs - 1].kind == LCO_INDEX_CONSTANT) {
               const uint32_t word =
                  instr->srcs[instr->num_srcs - 1].value / 4u;
               if (word < ARRAY_SIZE(state->memory))
                  state->memory[word] = state->stored_value[0];
            }
            break;
         case LCO_OPCODE_STORE_V_BUFF_B16:
            /* The half pattern itself, in the low half of the word. */
            for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
               if (((state->lane_enable >> lane) & 1u) != 0u)
                  state->stored_value[lane] =
                     eval_read(state, instr->srcs[0], lane) & 0xffffu;
            state->stored = true;
            break;
         case LCO_OPCODE_S_MOV_B32:
         case LCO_OPCODE_S_MOV_IMM_B32:
            eval_write(state, instr->defs[0], 0,
                       eval_read(state, instr->srcs[0], 0));
            break;
         /* The scalar bitwise forms carry the mask arithmetic an if/else
          * lowers to.  Lane masks are per-lane in the IR but the fixtures are
          * uniform, so the first lane stands for the wave here just as the
          * uniforms above do. */
         case LCO_OPCODE_S_AND_B32:
         case LCO_OPCODE_S_ANDN2_B32:
         case LCO_OPCODE_S_OR_B32:
         case LCO_OPCODE_S_XOR_B32: {
            const uint32_t left = eval_read(state, instr->srcs[0], 0);
            const uint32_t right = eval_read(state, instr->srcs[1], 0);
            uint32_t value = 0;
            if (instr->opcode == LCO_OPCODE_S_AND_B32)
               value = left & right;
            else if (instr->opcode == LCO_OPCODE_S_ANDN2_B32)
               /* d = a & ~b, the second source complemented before the
                * AND. */
               value = left & ~right;
            else if (instr->opcode == LCO_OPCODE_S_OR_B32)
               value = left | right;
            else
               value = left ^ right;
            for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
               eval_write(state, instr->defs[0], lane, value);
            break;
         }
         default:
            /* Scalar memory loads bring in descriptors and kernel arguments;
             * their values only become addresses in these fixtures, so zero is
             * the faithful model of "the buffer is wherever the driver put
             * it". */
            if (instr->num_defs >= 1 &&
                lco_opcode_infos[instr->opcode].wait_class ==
                   LCO_WAIT_SCALAR_MEMORY) {
               for (unsigned d = 0; d < instr->num_defs; ++d)
                  eval_write(state, instr->defs[d], 0, 0);
            } else if (instr->num_defs >= 1 && instr->num_srcs >= 1)
               eval_alu(state, instr);
            else {
               state->unsupported = true;
               state->unsupported_opcode = instr->opcode;
            }
            break;
         }
         if (state->unsupported) {
            state->steps = step;
            return false;
         }
         if (jumped)
            break;
      }
      if (!jumped)
         ++block;
   }
   return false;
}
