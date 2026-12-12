/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_eval.h"
#include "lco_effects.h"
#include "util/bitscan.h"
#include "util/u_math.h"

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
   if (drop >= 32) {
      const bool outward = (mode == LCO_ROUND_UP && !sign) ||
                           (mode == LCO_ROUND_DOWN && sign);
      return sign_bit | (uint16_t)outward;
   }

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
   if (drop >= 64) {
      const bool outward = (mode == LCO_ROUND_UP && !sign) ||
                           (mode == LCO_ROUND_DOWN && sign);
      return sign_bit | (uint16_t)outward;
   }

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
      if (index.reg_class == LCO_REG_SCC)
         return state->scc;
      if (index.reg_class == LCO_REG_VGPR)
         return index.value < LCO_EVAL_VGPRS ? state->vgpr[index.value][lane]
                                             : 0;
      if (index.reg_class == LCO_REG_LANE_MASK &&
          index.value >= LCO_PREDICATE_BASE &&
          index.value < LCO_PREDICATE_BASE + LCO_PREDICATE_COUNT)
         return state->mask[index.value - LCO_PREDICATE_BASE];
      if (lco_storage_class(index) == LCO_REG_SGPR && index.value < LCO_EVAL_SGPRS)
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
            lco_storage_class(index) == LCO_REG_SGPR && index.value < LCO_EVAL_SGPRS)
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
      for (unsigned l = 0; l < state->lanes; ++l)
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
   for (unsigned lane = 0; lane < state->lanes; ++lane)
      eval_write(state, index, lane, value);
   state->lane_enable = saved;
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

static float
eval_result_modifiers(const struct lco_instr *instr, float value)
{
   static const int exponent[] = {0, 1, 2, -1};
   if (instr->result_scale)
      value = scalbnf(value, exponent[instr->result_scale]);
   if (instr->clamp_result)
      value = value > 0.0f ? fminf(value, 1.0f) : 0.0f;
   return value;
}

/* u-l-i-g vector and scalar compare rows. Each predicate accepts a subset
 * of the four possible relations. A double represents all the input integers
 * here exactly, as well as every binary16 and binary32 value. */
enum compare_type { NO_COMPARE, F16, F32, I16, I32, U16, U32 };
enum relation { LESS = 1, EQUAL = 2, GREATER = 4, UNORDERED = 8 };
struct compare_info {
   enum compare_type type;
   unsigned accepts;
};

#define CMP(pipe, pred, type, relations) \
   [LCO_OPCODE_##pipe##_CMP_##pred##_##type] = {type, relations}, \
   [LCO_OPCODE_##pipe##_CMP_IMM_##pred##_##type] = {type, relations}
#define ORDERED(pipe, type) \
   CMP(pipe, EQ, type, EQUAL), CMP(pipe, LT, type, LESS), \
   CMP(pipe, LE, type, LESS | EQUAL), CMP(pipe, GT, type, GREATER), \
   CMP(pipe, GE, type, GREATER | EQUAL)
#define FLOAT_COMPARE(type) \
   ORDERED(V, type), CMP(V, LG, type, LESS | GREATER), \
   CMP(V, NEQ, type, LESS | GREATER | UNORDERED), \
   CMP(V, NLG, type, EQUAL | UNORDERED), CMP(V, U, type, UNORDERED), \
   CMP(V, O, type, LESS | EQUAL | GREATER), \
   CMP(V, NLT, type, EQUAL | GREATER | UNORDERED), \
   CMP(V, NGT, type, EQUAL | LESS | UNORDERED), \
   CMP(V, NLE, type, GREATER | UNORDERED), CMP(V, NGE, type, LESS | UNORDERED)
static const struct compare_info comparisons[LCO_OPCODE_COUNT] = {
   FLOAT_COMPARE(F16), FLOAT_COMPARE(F32),
   CMP(V, TRU, F32, LESS | EQUAL | GREATER | UNORDERED),
   ORDERED(V, I16), CMP(V, LG, I16, LESS | GREATER),
   ORDERED(V, U16), CMP(V, LG, U16, LESS | GREATER),
   ORDERED(V, I32), CMP(V, LG, I32, LESS | GREATER),
   ORDERED(V, U32), CMP(V, LG, U32, LESS | GREATER),
   ORDERED(S, I32), CMP(S, NE, I32, LESS | GREATER),
   ORDERED(S, U32), CMP(S, NE, U32, LESS | GREATER),
};
#undef FLOAT_COMPARE
#undef ORDERED
#undef CMP

static double
compare_operand(enum compare_type type, uint32_t bits, unsigned modifiers)
{
   switch (type) {
   case F16:
      bits = lco_f16_to_f32_bits((uint16_t)bits, true);
      return float_of_bits(eval_modify(bits, modifiers));
   case F32: return float_of_bits(eval_modify(bits, modifiers));
   case I16: return (int16_t)bits;
   case I32: return (int32_t)bits;
   case U16: return (uint16_t)bits;
   case U32: return bits;
   default: UNREACHABLE("unknown compare type");
   }
}

static void
eval_compare(struct lco_eval *state, const struct lco_instr *instr)
{
   const struct compare_info info = comparisons[instr->opcode];
   const enum lco_format format = lco_opcode_infos[instr->opcode].format;
   const bool scalar = format == LCO_FORMAT_SOP2 || format == LCO_FORMAT_SOP_IMM_COMPARE;
   uint32_t mask = 0;
   for (unsigned lane = 0; lane < (scalar ? 1 : state->lanes); ++lane) {
      /* A gated comparison only inspects its selected lanes. The same
       * VGPR may hold an unrelated word on an inactive lane. */
      if (!scalar && !(state->lane_enable & (1u << lane)))
         continue;
      const struct lco_index a = instr->srcs[0], b = instr->srcs[1];
      const double left = compare_operand(info.type, eval_read(state, a, lane), a.modifiers);
      const double right = compare_operand(info.type, eval_read(state, b, lane), b.modifiers);
      if (info.type == F32 && (fpclassify((float)left) == FP_SUBNORMAL ||
                               fpclassify((float)right) == FP_SUBNORMAL)) {
         state->unsupported = true;
         state->unsupported_opcode = instr->opcode;
         return;
      }
      enum relation relation = UNORDERED;
      if (left < right)
         relation = LESS;
      else if (left == right)
         relation = EQUAL;
      else if (left > right)
         relation = GREATER;
      if (info.accepts & relation)
         mask |= 1u << lane;
   }
   if (scalar) {
      mask = mask ? 0xffff : 0;
      if (format == LCO_FORMAT_SOP_IMM_COMPARE || instr->defs[0].reg_class == LCO_REG_SCC)
         state->scc = mask;
   }
   eval_write_wave(state, instr->defs[0], mask);
}

/* An unknown second result can be ignored only when nothing observes it.
 * The reference has no result for a live v_sub_i32 condition or the carry
 * outside the measured unsigned tuple (u-l-i-g, Conditions and masks). */
static bool
carry_result_observed(const struct lco_program *program, struct lco_index carry)
{
   if (carry.kind != LCO_INDEX_TEMP)
      return true;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->gate.kind == LCO_INDEX_TEMP && instr->gate.value == carry.value)
            return true;
         for (unsigned s = 0; s < instr->num_srcs; ++s)
            if (instr->srcs[s].kind == LCO_INDEX_TEMP && instr->srcs[s].value == carry.value)
               return true;
      }
   }
   return false;
}

/* docs/gpu/isa/execution.md, "The carry word": a partial gate clears
 * excluded RD8 bits and preserves excluded vector destinations. */
static bool
has_carry_word(enum lco_opcode opcode)
{
   switch (opcode) {
   case LCO_OPCODE_V_ADD_I32:
   case LCO_OPCODE_V_ADD_U32:
   case LCO_OPCODE_V_SUB_U32:
   case LCO_OPCODE_V_ADDC_U32:
   case LCO_OPCODE_V_SUBB_U32:
      return true;
   default:
      return false;
   }
}

static void
eval_alu(const struct lco_program *program, struct lco_eval *state, const struct lco_instr *instr)
{
   if (comparisons[instr->opcode].type != NO_COMPARE) {
      eval_compare(state, instr);
      return;
   }
   /* The address add states its aligned pair and its carry word at once;
    * lowering splits it into v_add_u32 + v_addc_u32 after allocation, but the
    * evaluator runs on the IR it is handed, which may still carry the pair.
    * lo = a + b, carry = lo < a, hi = a_hi + b_hi + carry. */
   if (instr->opcode == LCO_OPCODE_P_ADDR_ADD) {
      uint32_t pair_carry = 0;
      for (unsigned lane = 0; lane < state->lanes; ++lane) {
         const uint32_t a = eval_modify(eval_read(state, instr->srcs[0], lane),
                                        instr->srcs[0].modifiers);
         const uint32_t b = eval_modify(eval_read(state, instr->srcs[1], lane),
                                        instr->srcs[1].modifiers);
         const uint64_t sum = (uint64_t)a + b;
         eval_write(state, instr->defs[0], lane, (uint32_t)sum);
         const uint32_t a_hi =
            eval_modify(eval_read(state, instr->srcs[2], lane),
                        instr->srcs[2].modifiers);
         const uint32_t b_hi =
            eval_modify(eval_read(state, instr->srcs[3], lane),
                        instr->srcs[3].modifiers);
         eval_write(state, instr->defs[1], lane,
                    a_hi + b_hi + (uint32_t)(sum >> 32));
         pair_carry |= (uint32_t)(sum >> 32) << lane;
      }
      eval_write_wave(state, instr->defs[2], pair_carry & state->lane_enable);
      return;
   }
   uint32_t carry_bits = 0;
   for (unsigned lane = 0; lane < state->lanes; ++lane) {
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
      case LCO_OPCODE_V_DP4A_I8_I8_I32:
      case LCO_OPCODE_V_DP4A_I8_U8_I32:
      case LCO_OPCODE_V_DP4A_U8_I8_I32:
      case LCO_OPCODE_V_DP4A_U8_U8_I32: {
         result = c;
         const bool signed_a = instr->opcode == LCO_OPCODE_V_DP4A_I8_I8_I32 ||
                               instr->opcode == LCO_OPCODE_V_DP4A_I8_U8_I32;
         const bool signed_b = instr->opcode == LCO_OPCODE_V_DP4A_I8_I8_I32 ||
                               instr->opcode == LCO_OPCODE_V_DP4A_U8_I8_I32;
         for (unsigned shift = 0; shift < 32; shift += 8) {
            int left = (a >> shift) & 0xff;
            int right = (b >> shift) & 0xff;
            if (signed_a && left >= 128)
               left -= 256;
            if (signed_b && right >= 128)
               right -= 256;
            result += left * right;
         }
         break;
      }
      case LCO_OPCODE_V_MUL24_I32:
         result = (uint32_t)util_mask_sign_extend(a, 24) *
                  (uint32_t)util_mask_sign_extend(b, 24);
         break;
      case LCO_OPCODE_V_MUL24_U32:
         result = (a & 0xffffffu) * (b & 0xffffffu);
         break;
      case LCO_OPCODE_V_MAD24_U32:
         result = (a & 0xffffffu) * (b & 0xffffffu) + c;
         break;
      case LCO_OPCODE_V_MUL_I32:
      case LCO_OPCODE_V_MUL_IMM_I32:
      case LCO_OPCODE_V_MUL_U32:
      case LCO_OPCODE_V_MUL_IMM_U32:
         result = a * b;
         break;
      case LCO_OPCODE_V_ABSDIFF_U32:
         result = a < b ? b - a : a - b;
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
      case LCO_OPCODE_V_AND_IMM_B32:
         result = a & b;
         break;
      case LCO_OPCODE_V_OR_B32:
      case LCO_OPCODE_V_OR_IMM_B32:
         result = a | b;
         break;
      case LCO_OPCODE_V_NOT_B32:
         result = ~a;
         break;
      case LCO_OPCODE_V_ADD_U32:
      case LCO_OPCODE_V_ADD_I32:
      case LCO_OPCODE_V_ADDC_U32: {
         const uint32_t cin = instr->opcode == LCO_OPCODE_V_ADDC_U32
                                 ? (c >> lane) & 1u : 0;
         const uint64_t sum = (uint64_t)a + b + cin;
         result = (uint32_t)sum;
         carry_bits |= (uint32_t)(sum >> 32) << lane;
         break;
      }
      case LCO_OPCODE_V_SUB_U32:
      case LCO_OPCODE_V_SUBB_U32: {
         const uint32_t bin = instr->opcode == LCO_OPCODE_V_SUBB_U32
                                 ? (c >> lane) & 1u : 0;
         const uint64_t sub = (uint64_t)b + bin;
         result = a - (uint32_t)sub;
         carry_bits |= (uint32_t)(a < sub) << lane;
         break;
      }
      case LCO_OPCODE_V_ADD_IMM_U32:
         result = a + b;
         break;
      case LCO_OPCODE_V_SUB_IMM_U32:
         result = a - b;
         break;
      case LCO_OPCODE_V_SUBREV_IMM_U32:
         result = b - a;
         break;
      case LCO_OPCODE_V_SEXT_I32_I16:
         result = (int16_t)a;
         break;
      case LCO_OPCODE_V_SEXT_I32_I8:
         result = (int8_t)a;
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
      case LCO_OPCODE_V_SUB_I32:
         result = a - b;
         break;
      case LCO_OPCODE_V_SLL_B32:
         result = a << (b & 31u);
         break;
      case LCO_OPCODE_V_SLLREV_IMM_B32:
         result = b << (a & 31u);
         break;
      case LCO_OPCODE_V_SRL_B32:
         result = a >> (b & 31u);
         break;
      case LCO_OPCODE_V_BFE_I32:
      case LCO_OPCODE_V_BFE_U32:
         if (b >= 32 || c >= 32 || c > 32 - b) {
            state->unsupported = true;
            state->unsupported_opcode = instr->opcode;
            return;
         }
         result = (a >> b) & ((1u << c) - 1u);
         if (instr->opcode == LCO_OPCODE_V_BFE_I32 && c)
            result = util_mask_sign_extend(result, c);
         break;
      case LCO_OPCODE_V_BFI_B32:
         result = (a & b) | (~a & c);
         break;
      case LCO_OPCODE_V_BFM_B32:
         result = ((1u << (a & 31u)) - 1u) << (b & 31u);
         break;
      case LCO_OPCODE_V_SRA_B32:
         result = (uint32_t)((int32_t)a >> (b & 31u));
         break;
      case LCO_OPCODE_V_MAX_I32:
      case LCO_OPCODE_V_MAX_IMM_I32:
         result = ((int32_t)a > (int32_t)b) ? a : b;
         break;
      case LCO_OPCODE_V_MAX_U32:
         result = a > b ? a : b;
         break;
      case LCO_OPCODE_V_MIN_U32:
         result = a < b ? a : b;
         break;
      case LCO_OPCODE_V_MIN_I32:
      case LCO_OPCODE_V_MIN_IMM_I32:
         result = ((int32_t)a < (int32_t)b) ? a : b;
         break;
      case LCO_OPCODE_V_MED3_I32: {
         const int32_t x = a, y = b, z = c;
         result = MAX2(MIN2(x, y), MIN2(MAX2(x, y), z));
         break;
      }
      case LCO_OPCODE_V_MED3_U32:
         result = MAX2(MIN2(a, b), MIN2(MAX2(a, b), c));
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
      case LCO_OPCODE_V_ADD_F32: {
         float value = float_of_bits(a) + float_of_bits(b);
         value = eval_result_modifiers(instr, value);
         result = bits_of_float(value);
         break;
      }
      case LCO_OPCODE_V_SUB_F32:
         result = bits_of_float(float_of_bits(a) - float_of_bits(b));
         break;
      case LCO_OPCODE_V_MUL_F32:
         result = bits_of_float(eval_result_modifiers(
            instr, float_of_bits(a) * float_of_bits(b)));
         break;
      case LCO_OPCODE_V_FMA_F32:
         result = bits_of_float(eval_result_modifiers(
            instr, fmaf(float_of_bits(a), float_of_bits(b),
                        float_of_bits(c))));
         break;
      case LCO_OPCODE_V_LDEXP_F32:
         result = bits_of_float(scalbnf(float_of_bits(a), (int32_t)b));
         break;
      case LCO_OPCODE_V_MIN_F32:
         result = eval_minmax(a, b, true);
         break;
      case LCO_OPCODE_V_MAX_F32:
         result = eval_minmax(a, b, false);
         break;
      case LCO_OPCODE_V_MIN3_F32:
      case LCO_OPCODE_V_MAX3_F32: {
         const bool is_min = instr->opcode == LCO_OPCODE_V_MIN3_F32;
         result = eval_minmax(eval_minmax(a, b, is_min), c, is_min);
         break;
      }
      case LCO_OPCODE_V_MED3_F32:
         result = eval_median3(a, b, c);
         break;
      case LCO_OPCODE_V_FCVT_F16_F32:
         result = lco_round_f32_to_f16(a, LCO_ROUND_NEAREST_EVEN);
         break;
      case LCO_OPCODE_V_FCVT_F32_F16:
         /* Model the no-flush mode here. */
         result = lco_f16_to_f32_bits((uint16_t)a, false);
         break;
      case LCO_OPCODE_V_PACK_U16_U32:
         result = MIN2(a, 0xffffu) | (MIN2(b, 0xffffu) << 16);
         break;
      case LCO_OPCODE_V_PACK_U8_U32: {
         const unsigned shift = (b & 3u) * 8;
         result = (c & ~(0xffu << shift)) | (MIN2(a, 0xffu) << shift);
         break;
      }
      case LCO_OPCODE_V_PACK_F16RTZ_F32:
         result = ((uint32_t)lco_round_f32_to_f16(b, LCO_ROUND_TOWARD_ZERO) << 16) |
                  lco_round_f32_to_f16(a, LCO_ROUND_TOWARD_ZERO);
         break;
      case LCO_OPCODE_V_SELECT_B32:
         /* The condition is a word whose bit `lane` decides. */
         result = ((eval_read(state, instr->srcs[2], lane) >> lane) & 1u) != 0u
                     ? a
                     : b;
         break;
      default:
         state->unsupported = true;
         state->unsupported_opcode = instr->opcode;
         return;
      }
      eval_write(state, instr->defs[0], lane, result);
   }
   /* RD8 holds one bitmap for the wave. A carry-in instruction reads
    * the old bitmap on every lane before writing its replacement. */
   switch (instr->opcode) {
   case LCO_OPCODE_V_ADD_I32:
   case LCO_OPCODE_V_ADD_U32:
   case LCO_OPCODE_V_SUB_U32:
      if (instr->num_defs > 1)
         eval_write_wave(state, instr->defs[1], carry_bits & state->lane_enable);
      break;
   case LCO_OPCODE_V_SUB_I32:
      if (instr->num_defs > 1 && carry_result_observed(program, instr->defs[1]))
         goto unsupported_carry;
      break;
   case LCO_OPCODE_V_ADDC_U32:
   case LCO_OPCODE_V_SUBB_U32:
      eval_write_wave(state, instr->srcs[2], carry_bits & state->lane_enable);
      break;
   default:
      break;
   }
   return;

unsupported_carry:
   state->unsupported = true;
   state->unsupported_opcode = instr->opcode;
}

static bool
eval_parallel_copy(struct lco_eval *state, const struct lco_instr *instr)
{
   for (unsigned lane = 0; lane < state->lanes; ++lane) {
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
   assert(count <= LCO_EVAL_MAX_LANES);
   if (count > LCO_EVAL_LANES) {
      state->lanes = LCO_EVAL_MAX_LANES;
      state->mask[0] = BITFIELD_MASK(count);
   }
   state->per_lane_load = true;
   for (unsigned lane = 0; lane < state->lanes; ++lane)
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
   state->lanes = LCO_EVAL_LANES;
   state->mask[0] = BITFIELD_MASK(state->lanes);
   state->lane_enable = ~0u;
}

const char *
lco_eval_unsupported_name(const struct lco_eval *state)
{
   if (!state->unsupported || state->unsupported_opcode >= LCO_OPCODE_COUNT)
      return "";
   return lco_opcode_infos[state->unsupported_opcode].name;
}

/* The stage fixtures run one invocation. Inter-lane merging, unaligned
 * bases and accesses outside the write window are UNRESOLVED. */
static bool
eval_sio(struct lco_eval *state, const struct lco_instr *instr)
{
   if (!state->lane_enable)
      return true;
   if (!util_is_power_of_two_nonzero(state->lane_enable))
      return false;
   const unsigned lane = ffs(state->lane_enable) - 1;
   if (lane >= state->lanes)
      return false;

   const unsigned width = instr->opcode == LCO_OPCODE_SIOEXPORT ? 0 :
                          instr->opcode == LCO_OPCODE_SIOWRROT_IMM_C4 ? 4 : 1;
   const unsigned id = instr->srcs[width].value;
   const unsigned count = instr->srcs[width + 1].value;
   if (id >= ARRAY_SIZE(state->sio) || !count)
      return false;
   struct lco_eval_sio *sio = &state->sio[id];
   if (sio->committed || count > ARRAY_SIZE(sio->channel))
      return false;

   if (instr->opcode == LCO_OPCODE_SIOEXPORT) {
      if (sio->written != BITFIELD_MASK(count))
         return false;
      sio->committed = count;
      return true;
   }
   const unsigned base = instr->srcs[width + 2].value;
   const unsigned slot = instr->srcs[width + 3].value;
   const unsigned first = (base >> 7) + slot;
   if ((base & 0x7f) || slot + width > count ||
       first + width > ARRAY_SIZE(sio->channel))
      return false;
   for (unsigned i = 0; i < width; ++i) {
      sio->channel[first + i] = eval_read(state, instr->srcs[i], lane);
      sio->written |= BITFIELD_BIT(first + i);
   }
   return true;
}

/* Quad patterns used by the LG200 fragment derivative programs. */
static bool
eval_quad_op(struct lco_eval *state, const struct lco_instr *instr,
             unsigned pattern, mesa_shader_stage stage)
{
   const bool subtract = instr->opcode == LCO_OPCODE_P_QUAD_SUB ||
                         instr->opcode == LCO_OPCODE_V_SUB_F32;
   switch (pattern) {
   case 0x00: case 0x55: case 0xaa: /* coarse broadcasts */
      break;
   case 0xa0: case 0xf5:           /* fine horizontal pairs */
   case 0x44: case 0xee:           /* fine vertical pairs */
      if (stage != MESA_SHADER_FRAGMENT)
         return false;
      break;
   default:
      return false;
   }
   for (unsigned base = 0; base < state->lanes; base += 4) {
      /* An in-place quad operation reads before any lane writes. */
      uint32_t src[4];
      for (unsigned i = 0; i < 4; ++i)
         src[i] = eval_read(state, instr->srcs[0], base + i);
      for (unsigned i = 0; i < 4; ++i) {
         uint32_t result = src[(pattern >> (2 * i)) & 3];
         if (subtract)
            result = bits_of_float(float_of_bits(result) -
               float_of_bits(eval_read(state, instr->srcs[1], base + i)));
         eval_write(state, instr->defs[0], base + i, result);
      }
   }
   return true;
}


bool
lco_eval_run(const struct lco_program *program, struct lco_eval *state)
{
   size_t block = 0;
   const struct lco_block *pred = NULL;
   for (unsigned step = 0; step < LCO_EVAL_STEPS; ++step) {
      if (block >= program->block_count)
         return true;
      const struct lco_block *current = program->blocks[block];
      uint32_t incoming_gate = 0, incoming_coverage = 0;
      if (pred && current->instruction_count &&
          lco_opcode_infos[current->instructions[0]->opcode].is_phi) {
         incoming_gate = eval_read(state, pred->exit_gate, 0);
         incoming_coverage = eval_read(state, pred->exit_coverage, 0);
      }
      pred = current;
      bool jumped = false;
      for (size_t i = 0; i < current->instruction_count; ++i) {
         const struct lco_instr *instr = current->instructions[i];
         ++state->executed_instructions;
         state->lane_enable = instr->gate.kind == LCO_INDEX_UNDEF
                                 ? state->mask[0] : eval_read(state, instr->gate, 0);
         if (eval_is_parallel_copy(instr->opcode)) {
            eval_parallel_copy(state, instr);
            continue;
         }
         switch (instr->opcode) {
         case LCO_OPCODE_P_PHI:
            if (!(instr->is_gate_phi || instr->is_coverage_phi)) {
               state->unsupported = true;
               state->unsupported_opcode = instr->opcode;
               return false;
            }
            eval_write(state, instr->defs[0], 0,
                       instr->is_gate_phi ? incoming_gate : incoming_coverage);
            break;
         case LCO_OPCODE_P_QUAD_PERM:
         case LCO_OPCODE_P_QUAD_SUB:
            if (!eval_quad_op(state, instr, instr->srcs[instr->num_srcs - 1].value,
                              program->stage)) {
               state->unsupported = true;
               state->unsupported_opcode = instr->opcode;
            }
            break;
         case LCO_OPCODE_PREFIX_TP4: {
            const uint32_t imm = instr->srcs[0].value;
            if ((imm & ~0xffu) == 0x1fe00 && i + 1 < current->instruction_count) {
               const struct lco_instr *consumer = current->instructions[i + 1];
               if ((consumer->opcode == LCO_OPCODE_V_MOV_B32 ||
                    consumer->opcode == LCO_OPCODE_V_SUB_F32) && !consumer->srcs[0].modifiers) {
                  state->lane_enable = consumer->gate.kind == LCO_INDEX_UNDEF
                     ? state->mask[0] : eval_read(state, consumer->gate, 0);
                  if (eval_quad_op(state, consumer, imm & 0xff, program->stage)) {
                     ++i;
                     break;
                  }
               }
            }
            state->unsupported = true;
            state->unsupported_opcode = instr->opcode;
            break;
         }
         case LCO_OPCODE_SIOWRROT_IMM:
         case LCO_OPCODE_SIOWRROT_IMM_C4:
         case LCO_OPCODE_SIOEXPORT:
            if (!eval_sio(state, instr)) {
               state->unsupported = true;
               state->unsupported_opcode = instr->opcode;
            }
            break;
         case LCO_OPCODE_ATOMIC_V_FLAT_ADD_I32:
            for (unsigned lane = 0; lane < state->lanes; ++lane) {
               if (!(state->lane_enable & (1u << lane)))
                  continue;
               const uint64_t address = (uint64_t)eval_read(state, instr->srcs[2], lane) << 32 |
                                        eval_read(state, instr->srcs[1], lane);
               const uint64_t base = (uint64_t)eval_read(state, instr->srcs[4], lane) << 32 |
                                     eval_read(state, instr->srcs[3], lane);
               const uint64_t offset = address + base;
               if (offset % sizeof(uint32_t) || offset / sizeof(uint32_t) >= ARRAY_SIZE(state->memory)) {
                  state->unsupported = true;
                  state->unsupported_opcode = instr->opcode;
                  return false;
               }
               uint32_t *word = &state->memory[offset / sizeof(uint32_t)];
               uint32_t old = *word;
               *word += eval_read(state, instr->srcs[0], lane);
               eval_write(state, instr->defs[0], lane, old);
            }
            break;
         case LCO_OPCODE_ATOMIC_SM_ADD_U32:
         case LCO_OPCODE_LOAD_SM_B32:
         case LCO_OPCODE_STORE_SM_B32: {
            const bool atomic = instr->opcode == LCO_OPCODE_ATOMIC_SM_ADD_U32;
            const bool load = instr->opcode == LCO_OPCODE_LOAD_SM_B32;
            for (unsigned lane = 0; lane < state->lanes; ++lane) {
               if (!(state->lane_enable & (1u << lane)))
                  continue;
               const uint32_t addr = eval_read(state, instr->srcs[(load || atomic) ? 0 : 1], lane);
               if (addr % sizeof(uint32_t) || addr / sizeof(uint32_t) >= ARRAY_SIZE(state->shared)) {
                  state->unsupported = true;
                  state->unsupported_opcode = instr->opcode;
                  return false;
               }
               uint32_t *word = &state->shared[addr / sizeof(uint32_t)];
               if (atomic) {
                  /* defs[0] takes the old value, srcs[1] is the addend. */
                  const uint32_t old = *word;
                  *word = old + eval_read(state, instr->srcs[1], lane);
                  eval_write(state, instr->defs[0], lane, old);
               } else if (load) {
                  eval_write(state, instr->defs[0], lane, *word);
               } else {
                  *word = eval_read(state, instr->srcs[0], lane);
               }
            }
            break;
         }
         case LCO_OPCODE_BARRIER:
            /* The interpreter completes an instruction for the entire wave
             * before advancing. Multi-wave barriers require a launch runner. */
            if ((uint64_t)program->local_size[0] * program->local_size[1] *
                program->local_size[2] > state->lanes) {
               state->unsupported = true;
               state->unsupported_opcode = instr->opcode;
               return false;
            }
            continue;
         case LCO_OPCODE_CHECK:
         case LCO_OPCODE_NOP:
            continue;
         case LCO_OPCODE_EXIT:
            state->steps = step;
            return true;
         case LCO_OPCODE_B:
            block = instr->srcs[0].value;
            jumped = true;
            break;
         case LCO_OPCODE_CB:
         case LCO_OPCODE_CZB: {
            /* A mask
             * register read as a scalar is a bit word, so every lane reads the
             * same value and the branch is uniform; a condition that still
             * differs per lane is control flow this model does not cover, and
             * saying so beats picking a path. */
            bool any_zero = false, any_nonzero = false;
            for (unsigned lane = 0; lane < state->lanes; ++lane) {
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
            if (instr->opcode == LCO_OPCODE_CB ? any_nonzero : any_zero) {
               block = instr->srcs[1].value;
               jumped = true;
            }
            break;
         }
         case LCO_OPCODE_LOAD_V_BUFF_B32:
            if (state->ssbo) {
               for (unsigned lane = 0; lane < state->lanes; ++lane) {
                  if (!(state->lane_enable & (1u << lane)))
                     continue;
                  uint64_t addr = (uint64_t)eval_read(state, instr->srcs[0], lane) +
                                  instr->srcs[2].value;
                  if (addr % 4 || addr / 4 >= state->ssbo_words)
                     return false;
                  eval_write(state, instr->defs[0], lane, state->ssbo[addr / 4]);
               }
               break;
            }
            /* fall through */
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
               for (unsigned lane = 0; lane < state->lanes; ++lane)
                  eval_write(state, instr->defs[0], lane,
                             state->per_lane_load ? state->load_value_lane[lane]
                                                  : value);
            } else {
               for (unsigned lane = 0; lane < state->lanes; ++lane)
                  eval_write(state, instr->defs[0], lane,
                             state->per_lane_load ? state->load_value_lane[lane]
                                                  : state->load_value);
            }
            break;
         case LCO_OPCODE_LOAD_V_BUFF_B64:
         case LCO_OPCODE_LOAD_V_BUFF_B96:
         case LCO_OPCODE_LOAD_V_BUFF_B128:
         case LCO_OPCODE_STORE_V_BUFF_B64:
         case LCO_OPCODE_STORE_V_BUFF_B96:
         case LCO_OPCODE_STORE_V_BUFF_B128: {
            /* One bound buffer, zero descriptor base, DWORD-aligned byte
             * offsets. u-l-i-g's buffer rows transfer consecutive words. */
            const bool load = instr->num_defs != 0;
            const unsigned width = load ? instr->num_defs : instr->num_srcs - 3;
            const struct lco_index offset = instr->srcs[instr->num_srcs - 1];
            for (unsigned lane = 0; lane < state->lanes; ++lane) {
               if (!(state->lane_enable & (1u << lane)))
                  continue;
               const uint64_t address =
                  (uint64_t)eval_read(state, instr->srcs[load ? 0 : width], lane) +
                  offset.value;
               if (offset.kind != LCO_INDEX_CONSTANT || address % 4 ||
                   address / 4 + width > ARRAY_SIZE(state->memory)) {
                  state->unsupported = true;
                  state->unsupported_opcode = instr->opcode;
                  return false;
               }
               for (unsigned c = 0; c < width; ++c) {
                  uint32_t *word = &state->memory[address / 4 + c];
                  if (load)
                     eval_write(state, instr->defs[c], lane, *word);
                  else
                     *word = eval_read(state, instr->srcs[c], lane);
               }
            }
            break;
         }
         case LCO_OPCODE_STORE_V_BUFF_B32:
            for (unsigned lane = 0; lane < state->lanes; ++lane) {
               if (!(state->lane_enable & (1u << lane)))
                  continue;
               const uint32_t value = eval_read(state, instr->srcs[0], lane);
               state->stored_value[lane] = value;
               state->stored = true;
               if (instr->num_srcs == 4 && instr->srcs[3].kind == LCO_INDEX_CONSTANT) {
                  const uint64_t address = (uint64_t)eval_read(state, instr->srcs[1], lane) +
                                           instr->srcs[3].value;
                  if (state->ssbo) {
                     if (address % 4 || address / 4 >= state->ssbo_words)
                        return false;
                     state->ssbo[address / 4] = value;
                  } else if (address % 4 == 0 && address / 4 < ARRAY_SIZE(state->memory))
                     state->memory[address / 4] = value;
               }
            }
            break;
         case LCO_OPCODE_STORE_V_BUFF_B16:
            /* The half pattern itself, in the low half of the word. */
            for (unsigned lane = 0; lane < state->lanes; ++lane)
               if (((state->lane_enable >> lane) & 1u) != 0u)
                  state->stored_value[lane] =
                     eval_read(state, instr->srcs[0], lane) & 0xffffu;
            state->stored = true;
            break;
         case LCO_OPCODE_LOAD_S_FLAT_W4:
         case LCO_OPCODE_LOAD_S_FLAT_W8: {
            const unsigned width = instr->num_defs;
            uint64_t addr = eval_read(state, instr->srcs[0], 0) |
                            ((uint64_t)eval_read(state, instr->srcs[1], 0) << 32);
            addr += eval_read(state, instr->srcs[2], 0);
            const uint64_t offset = addr - state->flat_base;
            if (state->flat && (addr < state->flat_base || offset % 4 ||
                                state->flat_words < width || offset / 4 > state->flat_words - width)) {
               state->unsupported = true;
               state->unsupported_opcode = instr->opcode;
               return false;
            }
            for (unsigned d = 0; d < width; ++d)
               eval_write_wave(state, instr->defs[d], state->flat ? state->flat[offset / 4 + d] : 0);
            break;
         }
         case LCO_OPCODE_LOAD_S_BUFF_W1: {
            const struct lco_index offset = instr->srcs[instr->num_srcs - 1];
            if (offset.kind != LCO_INDEX_CONSTANT || offset.value % 4 ||
                offset.value / 4 >= ARRAY_SIZE(state->memory)) {
               state->unsupported = true;
               state->unsupported_opcode = instr->opcode;
               return false;
            }
            eval_write_wave(state, instr->defs[0], state->memory[offset.value / 4]);
            break;
         }
         case LCO_OPCODE_S_WQM_B32: {
            const uint32_t exact = eval_read(state, instr->srcs[0], 0);
            uint32_t quads = 0;
            for (unsigned bit = 0; bit < 32; bit += 4) {
               const uint32_t quad = 0xfu << bit;
               if (exact & quad)
                  quads |= quad;
            }
            eval_write_wave(state, instr->defs[0], quads);
            break;
         }
         case LCO_OPCODE_V_THREADID_U32:
            for (unsigned lane = 0; lane < state->lanes; ++lane)
               eval_write(state, instr->defs[0], lane, lane);
            break;
         case LCO_OPCODE_SUBGROUP_SHUFFLE:
         case LCO_OPCODE_V_BPERM_SM_B32: {
            /* Only aligned gathers from another active lane are covered.
             * Snapshot every source before writing an aliased destination. */
            uint32_t values[LCO_EVAL_MAX_LANES] = {0};
            for (unsigned lane = 0; lane < state->lanes; ++lane) {
               if (!(state->lane_enable & BITFIELD_BIT(lane)))
                  continue;
               const uint32_t address = eval_read(state, instr->srcs[1], lane);
               const uint32_t peer = address / sizeof(uint32_t);
               if (address % sizeof(uint32_t) || peer >= state->lanes ||
                   !(state->lane_enable & BITFIELD_BIT(peer))) {
                  state->unsupported = true;
                  state->unsupported_opcode = instr->opcode;
                  return false;
               }
               values[lane] = eval_read(state, instr->srcs[0], peer);
            }
            for (unsigned lane = 0; lane < state->lanes; ++lane)
               eval_write(state, instr->defs[0], lane, values[lane]);
            break;
         }
         case LCO_OPCODE_V_FIRSTV2S_B32: {
            const uint32_t active = state->lane_enable & BITFIELD_MASK(state->lanes);
            if (!active) {
               state->unsupported = true;
               state->unsupported_opcode = instr->opcode;
               return false;
            }
            eval_write_wave(state, instr->defs[0],
                            eval_read(state, instr->srcs[0], __builtin_ctz(active)));
            break;
         }
         case LCO_OPCODE_S_ADD_I32:
         case LCO_OPCODE_S_ADD_IMM_I32:
         case LCO_OPCODE_S_SUB_I32:
         case LCO_OPCODE_S_MAX_U32:
         case LCO_OPCODE_S_MIN_I32:
         case LCO_OPCODE_S_MAX_IMM_I32:
         case LCO_OPCODE_S_BFE_U32: {
            const uint32_t a = eval_read(state, instr->srcs[0], 0);
            const uint32_t b = eval_read(state, instr->srcs[1], 0);
            uint32_t result;
            switch (instr->opcode) {
            case LCO_OPCODE_S_MIN_I32: result = MIN2((int32_t)a, (int32_t)b); break;
            case LCO_OPCODE_S_MAX_IMM_I32: result = MAX2((int32_t)a, (int32_t)b); break;
            case LCO_OPCODE_S_MAX_U32: result = MAX2(a, b); break;
            case LCO_OPCODE_S_SUB_I32: result = a - b; break;
            case LCO_OPCODE_S_BFE_U32: {
               const uint32_t width = eval_read(state, instr->srcs[2], 0);
               if (b >= 32 || width > 32 - b) {
                  state->unsupported = true;
                  state->unsupported_opcode = instr->opcode;
                  return false;
               }
               result = (a >> b) & BITFIELD_MASK(width);
               break;
            }
            default: result = a + b; break;
            }
            eval_write_wave(state, instr->defs[0], result);
            break;
         }
         case LCO_OPCODE_S_SEXT_I32_I16:
            eval_write_wave(state, instr->defs[0], (int16_t)eval_read(state, instr->srcs[0], 0));
            break;
         case LCO_OPCODE_S_SEXT_I32_I8:
            eval_write_wave(state, instr->defs[0], (int8_t)eval_read(state, instr->srcs[0], 0));
            break;
         case LCO_OPCODE_S_SELECT_B32: {
            const unsigned src = eval_read(state, instr->srcs[2], 0) ? 0 : 1;
            eval_write_wave(state, instr->defs[0], eval_read(state, instr->srcs[src], 0));
            break;
         }
         case LCO_OPCODE_S_MOV_B32:
         case LCO_OPCODE_S_MOV_IMM_B32:
            eval_write_wave(state, instr->defs[0], eval_read(state, instr->srcs[0], 0));
            break;
         /* The scalar bitwise forms carry the mask arithmetic an if/else
          * lowers to.  Lane masks are per-lane in the IR but the fixtures are
          * uniform, so the first lane stands for the wave here just as the
          * uniforms above do. */
         case LCO_OPCODE_S_AND_B32:
         case LCO_OPCODE_S_AND_IMM_B32:
         case LCO_OPCODE_S_ANDN2_B32:
         case LCO_OPCODE_S_OR_B32:
         case LCO_OPCODE_S_XOR_B32:
         case LCO_OPCODE_S_XOR_IMM_B32:
         case LCO_OPCODE_S_SRL_B32:
         case LCO_OPCODE_S_SLL_B32: {
            const uint32_t left = eval_read(state, instr->srcs[0], 0);
            const uint32_t right = eval_read(state, instr->srcs[1], 0);
            uint32_t value = 0;
            if (instr->opcode == LCO_OPCODE_S_AND_B32 || instr->opcode == LCO_OPCODE_S_AND_IMM_B32)
               value = left & right;
            else if (instr->opcode == LCO_OPCODE_S_ANDN2_B32)
               /* d = a & ~b, the second source complemented before the
                * AND. */
               value = left & ~right;
            else if (instr->opcode == LCO_OPCODE_S_OR_B32)
               value = left | right;
            else if (instr->opcode == LCO_OPCODE_S_SRL_B32)
               value = left >> (right & 31u);
            else if (instr->opcode == LCO_OPCODE_S_SLL_B32)
               value = left << (right & 31u);
            else
               value = left ^ right;
            for (unsigned lane = 0; lane < state->lanes; ++lane)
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
               eval_alu(program, state, instr);
            else {
               state->unsupported = true;
               state->unsupported_opcode = instr->opcode;
            }
            break;
         }
         if (jumped && block >= program->block_count) {
            state->unsupported = true;
            state->unsupported_opcode = instr->opcode;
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
