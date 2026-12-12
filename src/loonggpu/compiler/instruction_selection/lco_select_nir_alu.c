/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_instruction_selection.h"
#include "lco_nir_internal.h"


static bool
lco_scalar_binary_supported(nir_op op)
{
   switch (op) {
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_umul_high:
   case nir_op_imin:
   case nir_op_imax:
   case nir_op_iand:
   case nir_op_bfm:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
   case nir_op_urol:
   case nir_op_uror:
      return true;
   default:
      return false;
   }
}


static struct lco_instr *
lco_build_scalar_binary(struct lco_isel_context *ctx, nir_op op,
                        struct lco_index dest, struct lco_index src0,
                        struct lco_index src1)
{
   switch (op) {
   case nir_op_iadd:
      return lco_build_s_add_i32(&ctx->builder, dest, src0, src1);
   case nir_op_isub:
      return lco_build_s_sub_i32(&ctx->builder, dest, src0, src1);
   case nir_op_imul:
      return lco_build_s_mul_i32(&ctx->builder, dest, src0, src1);
   case nir_op_umul_high:
      return lco_build_s_mul_hi_u32(&ctx->builder, dest, src0, src1);
   case nir_op_imin:
      return lco_build_s_min_i32(&ctx->builder, dest, src0, src1);
   case nir_op_imax:
      return lco_build_s_max_i32(&ctx->builder, dest, src0, src1);
   case nir_op_iand:
      return lco_build_s_and_b32(&ctx->builder, dest, src0, src1);
   case nir_op_bfm:
      return lco_build_s_bfm_b32(&ctx->builder, dest, src0, src1);
   case nir_op_ior:
      return lco_build_s_or_b32(&ctx->builder, dest, src0, src1);
   case nir_op_ixor:
      return lco_build_s_xor_b32(&ctx->builder, dest, src0, src1);
   default:
      break;
   }

   struct lco_index count = src1;
   if (count.kind == LCO_INDEX_CONSTANT && !count.modifiers) {
      count = lco_constant((op == nir_op_urol ? 0u - count.value : count.value) & 31u);
   } else if (op == nir_op_urol) {
      count = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_ineg_i32(&ctx->builder, count, src1))
         return NULL;
   }
   struct lco_index masked_count = count;
   if (count.kind != LCO_INDEX_CONSTANT) {
      masked_count = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_and_b32(&ctx->builder, masked_count, count,
                               lco_constant(31)))
         return NULL;
   }

   switch (op) {
   case nir_op_ishl:
      return lco_build_s_sll_b32(&ctx->builder, dest, src0, masked_count);
   case nir_op_ishr:
      return lco_build_s_sra_b32(&ctx->builder, dest, src0, masked_count);
   case nir_op_ushr:
      return lco_build_s_srl_b32(&ctx->builder, dest, src0, masked_count);
   case nir_op_urol:
   case nir_op_uror:
      return lco_build_s_rotr_b32(&ctx->builder, dest, src0, masked_count);
   default:
      return NULL;
   }
}


static enum lco_immediate_side
lco_scalar_immediate_side(nir_op op, struct lco_index left,
                          struct lco_index right)
{
   const bool left_constant = lco_is_plain_constant(left);
   const bool right_constant = lco_is_plain_constant(right);
   if (left_constant == right_constant)
      return LCO_IMMEDIATE_NONE;

   const struct lco_index dynamic = left_constant ? right : left;
   if (!lco_is_sgpr_value(dynamic) || dynamic.modifiers)
      return LCO_IMMEDIATE_NONE;

   switch (op) {
   case nir_op_iadd:
   case nir_op_imul:
   case nir_op_imul_high:
   case nir_op_umul_high:
   case nir_op_imin:
   case nir_op_umin:
   case nir_op_imax:
   case nir_op_umax:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
      return left_constant ? LCO_IMMEDIATE_LEFT : LCO_IMMEDIATE_RIGHT;
   case nir_op_isub:
      return left_constant ? LCO_IMMEDIATE_LEFT : LCO_IMMEDIATE_RIGHT;
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
   case nir_op_urol:
   case nir_op_uror:
      return left_constant ? LCO_IMMEDIATE_LEFT : LCO_IMMEDIATE_NONE;
   default:
      return LCO_IMMEDIATE_NONE;
   }
}


static enum lco_immediate_side
lco_vector_immediate_side(nir_op op, struct lco_index left,
                          struct lco_index right)
{
   const bool left_constant = lco_is_plain_constant(left);
   const bool right_constant = lco_is_plain_constant(right);
   if (left_constant == right_constant)
      return LCO_IMMEDIATE_NONE;

   const struct lco_index dynamic = left_constant ? right : left;
   if (!lco_is_vop_source(dynamic))
      return LCO_IMMEDIATE_NONE;

   switch (op) {
   case nir_op_iadd:
   case nir_op_imul:
   case nir_op_imul24:
   case nir_op_imul24_relaxed:
   case nir_op_umul24:
   case nir_op_umul24_relaxed:
   case nir_op_imul_high:
   case nir_op_umul_high:
   case nir_op_imin:
   case nir_op_umin:
   case nir_op_imax:
   case nir_op_umax:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
      return left_constant ? LCO_IMMEDIATE_LEFT : LCO_IMMEDIATE_RIGHT;
   case nir_op_fadd:
   case nir_op_fmul:
   case nir_op_ldexp:
   case nir_op_pack_half_2x16_rtz_split:
      return right_constant ? LCO_IMMEDIATE_RIGHT : LCO_IMMEDIATE_NONE;
   /* fmin/fmax are deliberately absent: the hardware min/max propagate a NaN
    * while NIR's are min_num/max_num, so they need the correction sequence in
    * lco_select_binary_alu rather than one immediate-form instruction. */
   case nir_op_fsub:
   case nir_op_isub:
      return left_constant ? LCO_IMMEDIATE_LEFT : LCO_IMMEDIATE_RIGHT;
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
   case nir_op_urol:
   case nir_op_uror:
      return left_constant ? LCO_IMMEDIATE_LEFT : LCO_IMMEDIATE_NONE;
   default:
      return LCO_IMMEDIATE_NONE;
   }
}


static struct lco_instr *
lco_build_scalar_immediate(struct lco_isel_context *ctx, nir_op op,
                           struct lco_index dest, struct lco_index left,
                           struct lco_index right,
                           enum lco_immediate_side immediate_side)
{
   const struct lco_index immediate =
      immediate_side == LCO_IMMEDIATE_LEFT ? left : right;
   const struct lco_index dynamic =
      immediate_side == LCO_IMMEDIATE_LEFT ? right : left;

   switch (op) {
   case nir_op_iadd:
      return lco_build_s_add_imm_i32(&ctx->builder, dest, dynamic, immediate);
   case nir_op_isub:
      return immediate_side == LCO_IMMEDIATE_LEFT
                ? lco_build_s_subrev_imm_i32(&ctx->builder, dest, dynamic,
                                             immediate)
                : lco_build_s_sub_imm_i32(&ctx->builder, dest, dynamic,
                                          immediate);
   case nir_op_imul:
      return lco_build_s_mul_imm_i32(&ctx->builder, dest, dynamic, immediate);
   case nir_op_imul_high:
      return lco_build_s_mul_hi_imm_i32(&ctx->builder, dest, dynamic,
                                        immediate);
   case nir_op_umul_high:
      return lco_build_s_mul_hi_imm_u32(&ctx->builder, dest, dynamic,
                                        immediate);
   case nir_op_imin:
      return lco_build_s_min_imm_i32(&ctx->builder, dest, dynamic, immediate);
   case nir_op_umin:
      return lco_build_s_min_imm_u32(&ctx->builder, dest, dynamic, immediate);
   case nir_op_imax:
      return lco_build_s_max_imm_i32(&ctx->builder, dest, dynamic, immediate);
   case nir_op_umax:
      return lco_build_s_max_imm_u32(&ctx->builder, dest, dynamic, immediate);
   case nir_op_iand:
      return lco_build_s_and_imm_b32(&ctx->builder, dest, dynamic, immediate);
   case nir_op_ior:
      return lco_build_s_or_imm_b32(&ctx->builder, dest, dynamic, immediate);
   case nir_op_ixor:
      return lco_build_s_xor_imm_b32(&ctx->builder, dest, dynamic, immediate);
   default:
      break;
   }

   struct lco_index count = dynamic;
   if (op == nir_op_urol) {
      count = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_ineg_i32(&ctx->builder, count, dynamic))
         return NULL;
   }
   const struct lco_index masked_count =
      lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_and_b32(&ctx->builder, masked_count, count,
                            lco_constant(31)))
      return NULL;

   switch (op) {
   case nir_op_ishl:
      return lco_build_s_sllrev_imm_b32(&ctx->builder, dest, masked_count,
                                        immediate);
   case nir_op_ishr:
      return lco_build_s_srarev_imm_b32(&ctx->builder, dest, masked_count,
                                        immediate);
   case nir_op_ushr:
      return lco_build_s_srlrev_imm_b32(&ctx->builder, dest, masked_count,
                                        immediate);
   case nir_op_urol:
   case nir_op_uror:
      return lco_build_s_rotrrev_imm_b32(&ctx->builder, dest, masked_count,
                                         immediate);
   default:
      return NULL;
   }
}


static struct lco_instr *
lco_build_vector_immediate(struct lco_isel_context *ctx, nir_op op,
                           struct lco_index dest, struct lco_index dynamic,
                           struct lco_index immediate,
                           enum lco_immediate_side immediate_side,
                           char *error, size_t error_size)
{
   /* The format-5 f32 imm forms carry unresolved 0x5 prefix bits and wedge
    * the gfx ring when executed with a real literal, so the constant is
    * materialized through v_mov_imm_b32 and the two-source form is used
    * instead. */
   struct lco_index imm_src;
   enum lco_status status =
      lco_prepare_vop_source(ctx, immediate, &imm_src, error, error_size);
   if (status != LCO_SUCCESS)
      return NULL;
   switch (op) {
   case nir_op_fadd:
      return lco_build_v_add_f32(&ctx->builder, dest, dynamic, imm_src);
   case nir_op_fsub:
      return immediate_side == LCO_IMMEDIATE_LEFT
                ? lco_build_v_sub_f32(&ctx->builder, dest, imm_src, dynamic)
                : lco_build_v_sub_f32(&ctx->builder, dest, dynamic, imm_src);
   case nir_op_fmul:
      return lco_build_v_mul_f32(&ctx->builder, dest, dynamic, imm_src);
   case nir_op_fmin:
      return lco_build_v_min_f32(&ctx->builder, dest, dynamic, imm_src);
   case nir_op_fmax:
      return lco_build_v_max_f32(&ctx->builder, dest, dynamic, imm_src);
   case nir_op_iadd:
      return lco_build_v_add_imm_u32(&ctx->builder, dest, dynamic, immediate);
   case nir_op_isub:
      return immediate_side == LCO_IMMEDIATE_LEFT
                ? lco_build_v_subrev_imm_u32(&ctx->builder, dest, dynamic,
                                             immediate)
                : lco_build_v_sub_imm_u32(&ctx->builder, dest, dynamic,
                                          immediate);
   case nir_op_imul:
      return lco_build_v_mul_imm_i32(&ctx->builder, dest, dynamic, immediate);
   case nir_op_imul24:
   case nir_op_imul24_relaxed:
      return lco_build_v_mul24_imm_i32(&ctx->builder, dest, dynamic,
                                       immediate);
   case nir_op_umul24:
   case nir_op_umul24_relaxed:
      return lco_build_v_mul24_imm_u32(&ctx->builder, dest, dynamic,
                                       immediate);
   case nir_op_imul_high:
      return lco_build_v_mul_hi_imm_i32(&ctx->builder, dest, dynamic,
                                        immediate);
   case nir_op_umul_high:
      return lco_build_v_mul_hi_imm_u32(&ctx->builder, dest, dynamic,
                                        immediate);
   case nir_op_imin:
      return lco_build_v_min_imm_i32(&ctx->builder, dest, dynamic, immediate);
   case nir_op_umin:
      return lco_build_v_min_imm_u32(&ctx->builder, dest, dynamic, immediate);
   case nir_op_imax:
      return lco_build_v_max_imm_i32(&ctx->builder, dest, dynamic, immediate);
   case nir_op_umax:
      return lco_build_v_max_imm_u32(&ctx->builder, dest, dynamic, immediate);
   case nir_op_iand:
      return lco_build_v_and_imm_b32(&ctx->builder, dest, dynamic, immediate);
   case nir_op_ior:
      return lco_build_v_or_imm_b32(&ctx->builder, dest, dynamic, immediate);
   case nir_op_ixor:
      return lco_build_v_xor_imm_b32(&ctx->builder, dest, dynamic, immediate);
   case nir_op_ldexp: {
      const int32_t exponent = (int32_t)immediate.value;
      if (exponent < INT8_MIN || exponent > INT8_MAX)
         return NULL;
      return lco_build_v_ldexp_f32(&ctx->builder, dest, dynamic, imm_src);
   }
   case nir_op_pack_half_2x16_rtz_split:
      return lco_build_v_pack_f16rtz_f32(&ctx->builder, dest, dynamic,
                                         imm_src);
   default:
      break;
   }

   struct lco_index count = dynamic;
   if (op == nir_op_urol) {
      count = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_ineg_i32(&ctx->builder, count, dynamic))
         return NULL;
   }
   const struct lco_index masked_count =
      lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_and_b32(&ctx->builder, masked_count, count,
                            lco_constant(31)))
      return NULL;

   switch (op) {
   case nir_op_ishl:
      return lco_build_v_sllrev_imm_b32(&ctx->builder, dest, masked_count,
                                        immediate);
   case nir_op_ishr:
      return lco_build_v_srarev_imm_b32(&ctx->builder, dest, masked_count,
                                        immediate);
   case nir_op_ushr:
      return lco_build_v_srlrev_imm_b32(&ctx->builder, dest, masked_count,
                                        immediate);
   case nir_op_urol:
   case nir_op_uror:
      return lco_build_v_rotrrev_imm_b32(&ctx->builder, dest, masked_count,
                                         immediate);
   default:
      return NULL;
   }
}


/* Keep constant shifts of a uniform pair in the scalar file. Variable
 * counts use the native vector shift. */
static enum lco_status
lco_select_scalar_wide_shift(struct lco_isel_context *ctx, nir_alu_instr *alu,
                             const struct lco_isel_value *left, uint32_t count,
                             char *error, size_t error_size)
{
   const uint32_t k = count & 63;
   if (!k) {
      const struct lco_isel_value result = {
         .num_components = 1,
         .bit_size = 64,
         .components = {left->components[0], left->components[1]},
      };
      if (!lco_set_ssa(ctx, &alu->def, result))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid scalar 64-bit shift SSA definition");
      return LCO_SUCCESS;
   }

   const struct lco_index lo = left->components[0];
   const struct lco_index hi = left->components[1];
   struct lco_index dest[2] = {lco_temp(ctx->program, LCO_REG_SGPR),
                               lco_temp(ctx->program, LCO_REG_SGPR)};
   struct lco_index part[2] = {lco_temp(ctx->program, LCO_REG_SGPR),
                               lco_temp(ctx->program, LCO_REG_SGPR)};
   const bool left_shift = alu->op == nir_op_ishl;
   const bool arithmetic = alu->op == nir_op_ishr;

   if (k < 32) {
      const struct lco_index shift = lco_constant(k);
      const struct lco_index complement = lco_constant(32 - k);
      bool low_ok, high_ok;
      if (left_shift) {
         low_ok = lco_build_s_sll_b32(&ctx->builder, part[0], lo, shift) &&
                  lco_build_s_srl_b32(&ctx->builder, part[1], hi, complement) &&
                  lco_build_s_or_b32(&ctx->builder, dest[0], part[0], part[1]);
         high_ok = lco_build_s_sll_b32(&ctx->builder, dest[1], hi, shift);
      } else {
         low_ok = lco_build_s_srl_b32(&ctx->builder, part[0], lo, shift) &&
                  lco_build_s_sll_b32(&ctx->builder, part[1], hi, complement) &&
                  lco_build_s_or_b32(&ctx->builder, dest[0], part[0], part[1]);
         high_ok = arithmetic
                      ? lco_build_s_sra_b32(&ctx->builder, dest[1], hi, shift)
                      : lco_build_s_srl_b32(&ctx->builder, dest[1], hi, shift);
      }
      if (!low_ok || !high_ok)
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to synthesize a uniform 64-bit shift");
   } else {
      const struct lco_index shift = lco_constant(k - 32);
      bool ok;
      if (left_shift) {
         ok = lco_build_s_mov_imm_b32(&ctx->builder, dest[0],
                                      lco_constant(0)) &&
              lco_build_s_sll_b32(&ctx->builder, dest[1], lo, shift);
      } else {
         ok = lco_build_s_srl_b32(&ctx->builder, dest[0], hi, shift) &&
              (arithmetic
                  ? lco_build_s_sra_b32(&ctx->builder, dest[1], hi,
                                        lco_constant(31))
                  : lco_build_s_mov_imm_b32(&ctx->builder, dest[1],
                                            lco_constant(0)));
      }
      if (!ok)
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to synthesize a uniform 64-bit shift");
   }

   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 64,
      .components = {dest[0], dest[1]},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid scalar 64-bit shift SSA definition");
   return LCO_SUCCESS;
}


static enum lco_status
select_wide_integer(struct lco_isel_context *ctx, nir_alu_instr *alu,
                    const struct lco_index *left, const struct lco_index *right,
                    bool subtract, char *error, size_t error_size)
{
   const bool scalar = lco_is_uniform_value(left[0]) &&
                       lco_is_uniform_value(left[1]) &&
                       lco_is_uniform_value(right[0]) &&
                       lco_is_uniform_value(right[1]);
   const enum lco_reg_class file = scalar ? LCO_REG_SGPR : LCO_REG_VGPR;
   struct lco_index a[2], b[2];
   for (unsigned w = 0; w < 2; ++w) {
      enum lco_status status = scalar ?
         lco_prepare_sop_source(ctx, left[w], &a[w], error, error_size) :
         lco_prepare_vop_source(ctx, left[w], &a[w], error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      status = scalar ?
         lco_prepare_sop_source(ctx, right[w], &b[w], error, error_size) :
         lco_prepare_vop_source(ctx, right[w], &b[w], error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }

   struct lco_index lo = lco_temp(ctx->program, file);
   struct lco_index hi = lco_temp(ctx->program, file);
   bool ok;
   if (scalar) {
      struct lco_index cc = lco_temp(ctx->program, LCO_REG_SCC);
      if (subtract)
         ok = lco_build_s_sub_u32(&ctx->builder, lo, a[0], b[0]) &&
              lco_build_s_cmp_lt_u32(&ctx->builder, cc, a[0], b[0]) &&
              lco_build_s_subb_u32(&ctx->builder, hi, a[1], b[1], cc);
      else
         ok = lco_build_s_add_u32(&ctx->builder, lo, a[0], b[0]) &&
              lco_build_s_cmp_lt_u32(&ctx->builder, cc, lo, a[0]) &&
              lco_build_s_addc_u32(&ctx->builder, hi, a[1], b[1], cc);
   } else {
      /* RD8 carries one bit per lane. Each chain gets its own word and
       * the high operation reads and overwrites that same allocation. */
      struct lco_index carry = lco_temp(ctx->program, LCO_REG_SGPR);
      if (subtract)
         ok = lco_build_v_sub_u32(&ctx->builder, lo, carry, a[0], b[0]) &&
              lco_build_v_subb_u32(&ctx->builder, hi, a[1], b[1], carry);
      else {
         /* The two words are an aligned pair in the consumer that matters - a
          * flat address, an index buffer - so state the pair here instead of
          * defining two words and copying them together afterwards: the copy
          * cannot be folded because its sources are not adjacent. */
         lo = lco_temp(ctx->program, LCO_REG_VGPR);
         hi = lco_temp(ctx->program, LCO_REG_VGPR);
         ok = lco_build_p_addr_add(&ctx->builder, lo, hi, carry, a[0], b[0],
                                   a[1], b[1]);
      }
   }
   if (!ok)
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to build wide integer arithmetic");
   struct lco_isel_value result = {
      .num_components = 1, .bit_size = 64, .components = {lo, hi},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid wide integer SSA definition");
   return LCO_SUCCESS;
}


static enum lco_status
lco_select_wide_binary_alu(struct lco_isel_context *ctx, nir_alu_instr *alu,
                           char *error, size_t error_size)
{
   struct lco_isel_value left, right;
   if (alu->def.num_components != 1 || alu->def.bit_size != 64 ||
       !lco_get_alu_src(ctx, &alu->src[0], 1, &left) ||
       !lco_get_alu_src(ctx, &alu->src[1], 1, &right) ||
       left.bit_size != 64) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "64-bit binary ALU requires a scalar pair value");
   }

   if (alu->op == nir_op_ishl || alu->op == nir_op_ishr ||
       alu->op == nir_op_ushr) {
      /* The form reads the value pair through the first source slot and a
       * single 32-bit count through the second; NIR shift counts are 32-bit.
       * Mask the count to six bits explicitly. */
      if (right.bit_size != 32) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "64-bit shift count must be 32-bit");
      }
      struct lco_index count;
      enum lco_status status = lco_prepare_vop_source(
         ctx, right.components[0], &count, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      /* A constant count over a wave-uniform pair stays in the scalar file;
       * see lco_select_scalar_wide_shift().  The count has to be prepared
       * first: a count that arrives as a folded constant is only visible as
       * one after lco_prepare_vop_source() has resolved it. */
      if (count.kind == LCO_INDEX_CONSTANT && !count.modifiers &&
          lco_is_sgpr_value(left.components[0]) &&
          lco_is_sgpr_value(left.components[1]))
         return lco_select_scalar_wide_shift(ctx, alu, &left, count.value,
                                             error, error_size);
      struct lco_index left_pair[2];
      status = lco_materialize_wide_vgpr_pair(ctx, &left, 0, left_pair, error,
                                              error_size);
      if (status != LCO_SUCCESS)
         return status;
      struct lco_index masked_count;
      if (count.kind == LCO_INDEX_CONSTANT && !count.modifiers) {
         masked_count = lco_constant(count.value & 63);
      } else {
         struct lco_index count_reg;
         status = lco_materialize_vgpr(ctx, count, &count_reg, error,
                                       error_size);
         if (status != LCO_SUCCESS)
            return status;
         masked_count = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_and_imm_b32(&ctx->builder, masked_count, count_reg,
                                      lco_constant(63))) {
            const enum lco_status builder_status =
               lco_builder_failure(ctx);
            return lco_isel_error(error, error_size, builder_status,
                                  "failed to mask a 64-bit shift count");
         }
      }

      const struct lco_index dest[2] = {lco_temp(ctx->program, LCO_REG_VGPR),
                                        lco_temp(ctx->program, LCO_REG_VGPR)};
      struct lco_instr *instruction = NULL;
      switch (alu->op) {
      case nir_op_ishl:
         instruction = lco_build_v_sll_b64(
            &ctx->builder, dest[0], dest[1], left_pair[0], left_pair[1],
            masked_count);
         break;
      case nir_op_ishr:
         instruction = lco_build_v_sra_b64(
            &ctx->builder, dest[0], dest[1], left_pair[0], left_pair[1],
            masked_count);
         break;
      case nir_op_ushr:
         instruction = lco_build_v_srl_b64(
            &ctx->builder, dest[0], dest[1], left_pair[0], left_pair[1],
            masked_count);
         break;
      default:
         break;
      }
      if (!instruction) {
         const enum lco_status builder_status =
            lco_builder_failure(ctx);
         return lco_isel_error(error, error_size, builder_status,
                               "failed to build a 64-bit shift");
      }

      const struct lco_isel_value result = {
         .num_components = 1,
         .bit_size = 64,
         .components = {dest[0], dest[1]},
      };
      if (!lco_set_ssa(ctx, &alu->def, result))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid 64-bit shift SSA definition");
      return LCO_SUCCESS;
   }

   if (right.bit_size != 64) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "64-bit binary ALU requires scalar pair values");
   }

   if (alu->op == nir_op_iadd || alu->op == nir_op_isub)
      return select_wide_integer(ctx, alu, left.components, right.components,
                                 alu->op == nir_op_isub, error, error_size);

   struct lco_index left_pair[2], right_pair[2];
   enum lco_status status = lco_materialize_wide_vgpr_pair(
      ctx, &left, 0, left_pair, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   status = lco_materialize_wide_vgpr_pair(ctx, &right, 0, right_pair, error,
                                           error_size);
   if (status != LCO_SUCCESS)
      return status;

   const struct lco_index dest[2] = {lco_temp(ctx->program, LCO_REG_VGPR),
                                     lco_temp(ctx->program, LCO_REG_VGPR)};
   struct lco_instr *instruction = NULL;
   switch (alu->op) {
   case nir_op_fadd:
      instruction = lco_build_v_add_f64(
         &ctx->builder, dest[0], dest[1], left_pair[0], left_pair[1],
         right_pair[0], right_pair[1]);
      break;
   case nir_op_fsub: {
      /* No v_sub_f64: add the bitwise-negated right operand. */
      struct lco_index sign_mask = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index neg_hi = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_mov_imm_b32(&ctx->builder, sign_mask,
                                   lco_constant(0x80000000u)) ||
          !lco_build_v_xor_b32(&ctx->builder, neg_hi, right_pair[1],
                               sign_mask)) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to negate the f64 subtrahend");
      }
      struct lco_index neg_pair[2] = {
         lco_temp(ctx->program, LCO_REG_VGPR),
         lco_temp(ctx->program, LCO_REG_VGPR),
      };
      if (!lco_build_p_parallelcopy2(
             &ctx->builder, neg_pair[0], neg_pair[1], right_pair[0],
             neg_hi)) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to align the negated subtrahend");
      }
      instruction = lco_build_v_add_f64(
         &ctx->builder, dest[0], dest[1], left_pair[0], left_pair[1],
         neg_pair[0], neg_pair[1]);
      break;
   }
   case nir_op_fmul:
      instruction = lco_build_v_mul_f64(
         &ctx->builder, dest[0], dest[1], left_pair[0], left_pair[1],
         right_pair[0], right_pair[1]);
      break;
   case nir_op_fmin:
   case nir_op_fmax: {
      const bool preserve_nan = nir_alu_instr_is_nan_preserve(alu);
      struct lco_index ordered[2] = {dest[0], dest[1]};
      if (preserve_nan) {
         ordered[0] = lco_temp(ctx->program, LCO_REG_VGPR);
         ordered[1] = lco_temp(ctx->program, LCO_REG_VGPR);
      }
      instruction = alu->op == nir_op_fmin
         ? lco_build_v_min_f64(&ctx->builder, ordered[0], ordered[1],
                               left_pair[0], left_pair[1], right_pair[0], right_pair[1])
         : lco_build_v_max_f64(&ctx->builder, ordered[0], ordered[1],
                               left_pair[0], left_pair[1], right_pair[0], right_pair[1]);
      if (!instruction || !preserve_nan)
         break;

      /* The native result preserves signed zero for ordered inputs. For
       * minNum/maxNum with one NaN, select both words of the other input. */
      const struct lco_index left_nan = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      const struct lco_index right_nan = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      if (!lco_build_v_cmp_u_f64(&ctx->builder, left_nan, left_pair[0], left_pair[1],
                                 left_pair[0], left_pair[1]) ||
          !lco_build_v_cmp_u_f64(&ctx->builder, right_nan, right_pair[0], right_pair[1],
                                 right_pair[0], right_pair[1]))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to classify f64 min/max operands");
      for (unsigned i = 0; i < 2; ++i) {
         struct lco_index tmp = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_select_b32(&ctx->builder, tmp, left_pair[i], ordered[i], right_nan) ||
             !lco_build_v_select_b32(&ctx->builder, dest[i], right_pair[i], tmp, left_nan))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to select f64 min/max result");
      }
      break;
   }
   default:
      break;
   }
   if (!instruction) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "64-bit binary ALU opcode is not implemented");
   }

   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 64,
      .components = {dest[0], dest[1]},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid 64-bit ALU SSA definition");
   return LCO_SUCCESS;
}


static enum lco_status
lco_select_wide_ternary_alu(struct lco_isel_context *ctx, nir_alu_instr *alu,
                            char *error, size_t error_size)
{
   struct lco_isel_value sources[3];
    /* ffma_weak is the same instruction: NIR only permits it to be fused OR
     * unfused (nir_opcodes.py), so using the hardware FFMA - which is fused -
     * is always a legal implementation. */
   if (alu->def.num_components != 1 || alu->def.bit_size != 64 ||
       (alu->op != nir_op_ffma && alu->op != nir_op_ffma_weak)) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "64-bit ternary ALU requires scalar ffma/ffma_weak");
   }
   for (unsigned i = 0; i < 3; ++i) {
      if (!lco_get_alu_src(ctx, &alu->src[i], 1, &sources[i]) ||
          sources[i].bit_size != 64) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "64-bit ternary ALU source is not a pair value");
      }
   }

   struct lco_index pairs[3][2];
   for (unsigned i = 0; i < 3; ++i) {
      enum lco_status status = lco_materialize_wide_vgpr_pair(
         ctx, &sources[i], 0, pairs[i], error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }

   const struct lco_index dest[2] = {lco_temp(ctx->program, LCO_REG_VGPR),
                                     lco_temp(ctx->program, LCO_REG_VGPR)};
   if (!lco_build_v_fma_f64(&ctx->builder, dest[0], dest[1], pairs[0][0],
                            pairs[0][1], pairs[1][0], pairs[1][1],
                            pairs[2][0], pairs[2][1])) {
      const enum lco_status status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, status,
                            "failed to build 64-bit fma");
   }

   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 64,
      .components = {dest[0], dest[1]},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid 64-bit fma SSA definition");
   return LCO_SUCCESS;
}


static enum lco_status
lco_select_wide_compare(struct lco_isel_context *ctx, nir_alu_instr *alu,
                        struct lco_isel_value *left,
                        struct lco_isel_value *right, char *error,
                        size_t error_size)
{
   if (alu->def.num_components != 1 || left->num_components != 1 ||
       right->num_components != 1) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "64-bit compare requires scalar pair values");
   }

   struct lco_index left_pair[2], right_pair[2];
   enum lco_status status = lco_materialize_wide_vgpr_pair(
      ctx, left, 0, left_pair, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   status = lco_materialize_wide_vgpr_pair(ctx, right, 0, right_pair, error,
                                           error_size);
   if (status != LCO_SUCCESS)
      return status;

   const struct lco_index dest = lco_temp(ctx->program, LCO_REG_LANE_MASK);
   struct lco_instr *instruction = NULL;
   switch (alu->op) {
   case nir_op_feq:
      instruction = lco_build_v_cmp_eq_f64(
         &ctx->builder, dest, left_pair[0], left_pair[1], right_pair[0],
         right_pair[1]);
      break;
   case nir_op_fneu:
      instruction = lco_build_v_cmp_neq_f64(
         &ctx->builder, dest, left_pair[0], left_pair[1], right_pair[0],
         right_pair[1]);
      break;
   case nir_op_flt:
      instruction = lco_build_v_cmp_lt_f64(
         &ctx->builder, dest, left_pair[0], left_pair[1], right_pair[0],
         right_pair[1]);
      break;
   case nir_op_fge:
      instruction = lco_build_v_cmp_ge_f64(
         &ctx->builder, dest, left_pair[0], left_pair[1], right_pair[0],
         right_pair[1]);
      break;
   case nir_op_ford:
      instruction = lco_build_v_cmp_o_f64(
         &ctx->builder, dest, left_pair[0], left_pair[1], right_pair[0],
         right_pair[1]);
      break;
   case nir_op_funord:
      instruction = lco_build_v_cmp_u_f64(
         &ctx->builder, dest, left_pair[0], left_pair[1], right_pair[0],
         right_pair[1]);
      break;
   case nir_op_fltu:
   case nir_op_fgeu:
   case nir_op_fequ:
   case nir_op_fneo: {
      /* These unordered forms have no single opcode on LG200: lco_opcodes.py
       * defines only v_cmp_eq/neq/lt/ge/o/u_f64.  Derive each from the ordered
       * compare combined with the orderedness mask, per nir_opcodes.py:
       *   fltu = isnan(a) || isnan(b) || a <  b   -> lt  | u
       *   fgeu = isnan(a) || isnan(b) || a >= b   -> ge  | u
       *   fequ = isnan(a) || isnan(b) || a == b   -> eq  | u
       *   fneo = !isnan(a) && !isnan(b) && a != b -> neq & o
       * Reached from fp64 step(). */
      const struct lco_index lhs = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      const struct lco_index rhs = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      struct lco_instr *first = NULL;
      switch (alu->op) {
      case nir_op_fltu:
         first = lco_build_v_cmp_lt_f64(&ctx->builder, lhs, left_pair[0],
                                        left_pair[1], right_pair[0],
                                        right_pair[1]);
         break;
      case nir_op_fgeu:
         first = lco_build_v_cmp_ge_f64(&ctx->builder, lhs, left_pair[0],
                                        left_pair[1], right_pair[0],
                                        right_pair[1]);
         break;
      case nir_op_fequ:
         first = lco_build_v_cmp_eq_f64(&ctx->builder, lhs, left_pair[0],
                                        left_pair[1], right_pair[0],
                                        right_pair[1]);
         break;
      default:
         first = lco_build_v_cmp_neq_f64(&ctx->builder, lhs, left_pair[0],
                                         left_pair[1], right_pair[0],
                                         right_pair[1]);
         break;
      }
      struct lco_instr *second = NULL;
      if (first) {
         second =
            alu->op == nir_op_fneo
               ? lco_build_v_cmp_o_f64(&ctx->builder, rhs, left_pair[0],
                                       left_pair[1], right_pair[0],
                                       right_pair[1])
               : lco_build_v_cmp_u_f64(&ctx->builder, rhs, left_pair[0],
                                       left_pair[1], right_pair[0],
                                       right_pair[1]);
      }
      if (second) {
         instruction =
            alu->op == nir_op_fneo
               ? lco_build_s_and_b32(&ctx->builder, dest, lhs, rhs)
               : lco_build_s_or_b32(&ctx->builder, dest, lhs, rhs);
      }
      break;
   }
   case nir_op_ieq:
      instruction = lco_build_v_cmp_eq_i64(
         &ctx->builder, dest, left_pair[0], left_pair[1], right_pair[0],
         right_pair[1]);
      break;
   case nir_op_ine:
      instruction = lco_build_v_cmp_lg_i64(
         &ctx->builder, dest, left_pair[0], left_pair[1], right_pair[0],
         right_pair[1]);
      break;
   case nir_op_ilt:
      instruction = lco_build_v_cmp_lt_i64(
         &ctx->builder, dest, left_pair[0], left_pair[1], right_pair[0],
         right_pair[1]);
      break;
   case nir_op_ige:
      instruction = lco_build_v_cmp_ge_i64(
         &ctx->builder, dest, left_pair[0], left_pair[1], right_pair[0],
         right_pair[1]);
      break;
   case nir_op_ult:
      instruction = lco_build_v_cmp_lt_u64(
         &ctx->builder, dest, left_pair[0], left_pair[1], right_pair[0],
         right_pair[1]);
      break;
   case nir_op_uge:
      instruction = lco_build_v_cmp_ge_u64(
         &ctx->builder, dest, left_pair[0], left_pair[1], right_pair[0],
         right_pair[1]);
      break;
   default:
      break;
   }
   if (!instruction) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "64-bit compare predicate is not implemented");
   }

   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 1,
      .components = {dest},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid 64-bit compare SSA definition");
   return LCO_SUCCESS;
}


/* 64-bit fneg/fabs: sign-bit flips on the scalar pair. */
static enum lco_status
lco_select_wide_unary_sign(struct lco_isel_context *ctx, nir_alu_instr *alu,
                           struct lco_index pair[2], char *error,
                           size_t error_size)
{
   /* Flip or mask the sign bit of the high word; the two half words are
    * packed through a parallel copy so the result is a contiguous,
    * aligned pair (single-word defs do not imply pair contiguity). */
   const uint32_t mask = alu->op == nir_op_fneg ? 0x80000000u
                                                : 0x7fffffffu;
   struct lco_index sign_mask = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mov_imm_b32(&ctx->builder, sign_mask,
                                lco_constant(mask))) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to materialize the sign mask");
   }
   struct lco_index hi_new = lco_temp(ctx->program, LCO_REG_VGPR);
   if (alu->op == nir_op_fneg) {
      if (!lco_build_v_xor_b32(&ctx->builder, hi_new, pair[1],
                               sign_mask))
         return lco_isel_error(error, error_size,
                               lco_builder_failure(ctx),
                               "failed to negate the f64 sign");
   } else {
      if (!lco_build_v_and_b32(&ctx->builder, hi_new, pair[1],
                               sign_mask))
         return lco_isel_error(error, error_size,
                               lco_builder_failure(ctx),
                               "failed to mask the f64 sign");
   }
   struct lco_index result_pair[2] = {
      lco_temp(ctx->program, LCO_REG_VGPR),
      lco_temp(ctx->program, LCO_REG_VGPR),
   };
   if (!lco_build_p_parallelcopy2(&ctx->builder, result_pair[0],
                                  result_pair[1], pair[0], hi_new))
      return lco_isel_error(error, error_size,
                            lco_builder_failure(ctx),
                            "failed to pack the f64 sign result");
   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 64,
      .components = {result_pair[0], result_pair[1]},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid f64 sign SSA definition");
   return LCO_SUCCESS;
}

static enum lco_status
lco_select_wide_unary_alu(struct lco_isel_context *ctx, nir_alu_instr *alu,
                          struct lco_isel_value *source, char *error,
                          size_t error_size)
{
   if (alu->def.num_components != 1 || source->num_components != 1 ||
       source->bit_size != 64 || alu->def.bit_size != 64) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "64-bit unary ALU requires scalar pair values");
   }

   if (alu->op == nir_op_ineg) {
      struct lco_index zero[2] = {lco_constant(0), lco_constant(0)};
      return select_wide_integer(ctx, alu, zero, source->components, true, error, error_size);
   }

   struct lco_index pair[2];
   enum lco_status status = lco_materialize_wide_vgpr_pair(
      ctx, source, 0, pair, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   const struct lco_index dest[2] = {lco_temp(ctx->program, LCO_REG_VGPR),
                                     lco_temp(ctx->program, LCO_REG_VGPR)};
   struct lco_instr *instruction = NULL;
   if (alu->op == nir_op_fneg || alu->op == nir_op_fabs) {
      return lco_select_wide_unary_sign(ctx, alu, pair, error, error_size);
   }
   switch (alu->op) {
   case nir_op_fsqrt:
      instruction = lco_build_v_sqrt_f64(&ctx->builder, dest[0], dest[1],
                                         pair[0], pair[1]);
      break;
   case nir_op_frcp:
      instruction = lco_build_v_rcp_f64(&ctx->builder, dest[0], dest[1],
                                        pair[0], pair[1]);
      break;
   case nir_op_frsq:
      instruction = lco_build_v_rsq_f64(&ctx->builder, dest[0], dest[1],
                                        pair[0], pair[1]);
      break;
   case nir_op_ffloor:
      instruction = lco_build_v_floor_f64(&ctx->builder, dest[0], dest[1],
                                          pair[0], pair[1]);
      break;
   case nir_op_fceil:
      instruction = lco_build_v_ceil_f64(&ctx->builder, dest[0], dest[1],
                                         pair[0], pair[1]);
      break;
   case nir_op_ffract:
      instruction = lco_build_v_fract_f64(&ctx->builder, dest[0], dest[1],
                                          pair[0], pair[1]);
      break;
   case nir_op_ftrunc:
      instruction = lco_build_v_trunc_f64(&ctx->builder, dest[0], dest[1],
                                          pair[0], pair[1]);
      break;
   case nir_op_fround_even:
      instruction = lco_build_v_rndne_f64(&ctx->builder, dest[0], dest[1],
                                          pair[0], pair[1]);
      break;
   case nir_op_frexp_sig:
      instruction = lco_build_v_frexp_mant_f64(&ctx->builder, dest[0], dest[1],
                                               pair[0], pair[1]);
      break;
   default:
      break;
   }
   if (!instruction) {
      return lco_isel_errorf(error, error_size, LCO_ERROR_UNSUPPORTED,
                             "unsupported 64-bit unary ALU %s", nir_op_infos[alu->op].name);
   }

   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 64,
      .components = {dest[0], dest[1]},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid 64-bit unary ALU SSA definition");
   return LCO_SUCCESS;
}


static enum lco_status
lco_select_f64_conversion(struct lco_isel_context *ctx, nir_alu_instr *alu,
                          struct lco_isel_value *source, char *error,
                          size_t error_size)
{
   if (alu->def.num_components != 1 || source->num_components != 1) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "64-bit conversion requires a scalar value");
   }

   /* f64 -> f16 can round twice through f32, including at normal half
    * midpoints. Preprocessing rounds the original significand directly. */
   if (source->bit_size == 64 && alu->def.bit_size == 16 &&
       (alu->op == nir_op_f2f16 || alu->op == nir_op_f2f16_rtne ||
        alu->op == nir_op_f2f16_rtz || alu->op == nir_op_f2f16_rd ||
        alu->op == nir_op_f2f16_ru)) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "f64 to f16 requires the single-rounding lowering in "
         "lco_preprocess_nir: narrowing through f32 rounds twice and changes "
         "half subnormal results");
   }

   const bool to_f64 = alu->op == nir_op_f2f64 ||
                       alu->op == nir_op_i2f64 ||
                       alu->op == nir_op_u2f64;
   if (to_f64) {
      struct lco_index src;
      enum lco_status status;
      if (source->bit_size == 16) {
         /* LG200 has no single instruction widening f16 straight to f64: its
          * only 16-bit float carriers are v_fcvt_f32_f16 / v_fcvt_f16_f32, so
          * widen through f32. */
         if (alu->op != nir_op_f2f64) {
            return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                                  "f64 conversion from a 16-bit source requires f2f64");
         }
         struct lco_index half;
         status = lco_prepare_vop_source(ctx, source->components[0], &half,
                                         error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         src = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_fcvt_f32_f16(&ctx->builder, src, half)) {
            return lco_isel_error(
               error, error_size,
               lco_builder_failure(ctx),
               "failed to widen a 16-bit float to f32 for the f64 conversion");
         }
      } else {
         if (source->bit_size != 32) {
            return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                                  "f64 conversion requires a 32-bit source");
         }
         status = lco_prepare_vop_source(ctx, source->components[0], &src,
                                         error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }

      const struct lco_index dest[2] = {
         lco_temp(ctx->program, LCO_REG_VGPR),
         lco_temp(ctx->program, LCO_REG_VGPR),
      };
      struct lco_instr *instruction = NULL;
      switch (alu->op) {
      case nir_op_f2f64:
         instruction = lco_build_v_fcvt_f64_f32(&ctx->builder, dest[0],
                                                dest[1], src);
         break;
      case nir_op_i2f64:
         instruction = lco_build_v_fcvt_f64_i32(&ctx->builder, dest[0],
                                                dest[1], src);
         break;
      case nir_op_u2f64:
         instruction = lco_build_v_fcvt_f64_u32(&ctx->builder, dest[0],
                                                dest[1], src);
         break;
      default:
         break;
      }
      if (!instruction) {
         const enum lco_status builder_status =
            lco_builder_failure(ctx);
         return lco_isel_error(error, error_size, builder_status,
                               "failed to build f64 conversion");
      }

      const struct lco_isel_value result = {
         .num_components = 1,
         .bit_size = 64,
         .components = {dest[0], dest[1]},
      };
      if (!lco_set_ssa(ctx, &alu->def, result))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid f64 conversion SSA definition");
      return LCO_SUCCESS;
   }

   if (source->bit_size != 64 || alu->def.bit_size != 32) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "f64 narrowing requires a 64-bit source");
   }
   struct lco_index pair[2];
   enum lco_status status = lco_materialize_wide_vgpr_pair(
      ctx, source, 0, pair, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   const struct lco_index dest = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_instr *instruction = NULL;
   switch (alu->op) {
   case nir_op_f2f32:
      instruction = lco_build_v_fcvt_f32_f64(&ctx->builder, dest, pair[0],
                                             pair[1]);
      break;
   case nir_op_f2i32:
      instruction = lco_build_v_fcvt_i32_f64(&ctx->builder, dest, pair[0],
                                             pair[1]);
      break;
   case nir_op_f2u32:
      instruction = lco_build_v_fcvt_u32_f64(&ctx->builder, dest, pair[0],
                                             pair[1]);
      break;
   case nir_op_frexp_exp:
      instruction = lco_build_v_frexp_exp_i32_f64(
         &ctx->builder, dest, pair[0], pair[1]);
      break;
   default:
      break;
   }
   if (!instruction) {
      const enum lco_status builder_status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, builder_status,
                            "failed to build f64 narrowing conversion");
   }

   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 32,
      .components = {dest},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid f64 narrowing SSA definition");
   return LCO_SUCCESS;
}


static bool
lco_shift_one_count(nir_def *value, bool *inverted, nir_def **count)
{
   if (!value || nir_def_instr(value)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_def_as_alu(value);
   *inverted = false;
   if (alu->op == nir_op_inot) {
      *inverted = true;
      if (nir_def_instr(alu->src[0].src.ssa)->type != nir_instr_type_alu)
         return false;
      alu = nir_def_as_alu(alu->src[0].src.ssa);
   }
   if (alu->op != nir_op_ishl ||
       !nir_src_is_const(alu->src[0].src) ||
       nir_src_as_uint(alu->src[0].src) != 1)
      return false;
   *count = alu->src[1].src.ssa;
   return true;
}


static enum lco_status
lco_try_select_bitset(struct lco_isel_context *ctx, nir_alu_instr *alu,
                      bool *matched, char *error, size_t error_size)
{
   *matched = false;
   if (alu->def.num_components != 1 || alu->def.bit_size != 32)
      return LCO_SUCCESS;

   nir_def *data = NULL;
   nir_def *count = NULL;
   bool inverted = false;
   for (unsigned i = 0; i < 2; ++i) {
      bool side_inverted;
      nir_def *side_count;
      if (lco_shift_one_count(alu->src[i].src.ssa, &side_inverted,
                              &side_count)) {
         if (inverted && count != side_count)
            return LCO_SUCCESS;
         inverted = side_inverted;
         count = side_count;
      } else if (!data) {
         data = alu->src[i].src.ssa;
      } else {
         return LCO_SUCCESS;
      }
   }
   if (!data || !count)
      return LCO_SUCCESS;
   if ((alu->op == nir_op_iand) != inverted)
      return LCO_SUCCESS;

   struct lco_isel_value data_value;
   if (!list_is_singular(&data->uses) ||
       !lco_get_ssa(ctx, data, &data_value) ||
       data_value.num_components != 1 || data_value.bit_size != 32 ||
       !lco_is_sgpr_value(data_value.components[0])) {
      return LCO_SUCCESS;
   }

   struct lco_isel_value count_value;
   if (!lco_get_ssa(ctx, count, &count_value) ||
       count_value.num_components != 1 || count_value.bit_size != 32 ||
       !lco_is_uniform_value(count_value.components[0])) {
      return LCO_SUCCESS;
   }
   struct lco_index bit;
   enum lco_status status = lco_prepare_sop_source(
      ctx, count_value.components[0], &bit, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   const struct lco_index dest = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_instr *instruction =
      alu->op == nir_op_ior
         ? lco_build_s_bitset1_b32(&ctx->builder, dest, bit,
                                   data_value.components[0])
         : lco_build_s_bitset0_b32(&ctx->builder, dest, bit,
                                   data_value.components[0]);
   if (!instruction) {
      const enum lco_status builder_status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, builder_status,
                            "failed to build a scalar bit-set operation");
   }

   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 32,
      .components = {dest},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid bit-set SSA definition");
   *matched = true;
   return LCO_SUCCESS;
}


static enum lco_status
lco_try_select_mac(struct lco_isel_context *ctx, nir_alu_instr *alu,
                   bool *matched, char *error, size_t error_size)
{
   *matched = false;
   if (alu->def.num_components != 1 || alu->def.bit_size != 32)
      return LCO_SUCCESS;

   const nir_scalar accumulator = nir_get_scalar(alu->src[2].src.ssa,
                                                  alu->src[2].swizzle[0]);
   if (nir_scalar_is_alu(accumulator) &&
       (nir_scalar_alu_op(accumulator) == nir_op_fneg ||
        nir_scalar_alu_op(accumulator) == nir_op_fabs))
      return LCO_SUCCESS;

   struct lco_isel_value addend;
   if (!list_is_singular(&alu->src[2].src.ssa->uses) ||
       !lco_get_alu_src(ctx, &alu->src[2], 1, &addend) ||
       addend.num_components != 1 || addend.bit_size != 32 ||
       !lco_is_vgpr_value(addend.components[0])) {
      return LCO_SUCCESS;
   }

   struct lco_isel_value factor_a;
   if (!lco_get_alu_src(ctx, &alu->src[0], 1, &factor_a) ||
       factor_a.num_components != 1 || factor_a.bit_size != 32) {
      return LCO_SUCCESS;
   }

   const struct lco_index dest = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_instr *instruction = NULL;
   if (nir_src_is_const(alu->src[1].src)) {
      struct lco_index source;
      enum lco_status status = lco_materialize_vgpr(
         ctx, factor_a.components[0], &source, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
       /* v_mac_imm_f32 shares the unresolved 0x5-prefix imm family that wedges
        * the gfx ring; use the three-source v_mac_f32 with a prepared
        * constant. */
      struct lco_index factor;
      status = lco_prepare_vop_source(
         ctx, lco_constant(nir_src_as_uint(alu->src[1].src)), &factor,
         error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      instruction = lco_build_v_mac_f32(&ctx->builder, dest, source, factor,
                                        addend.components[0]);
   } else {
      struct lco_isel_value factor_b;
      if (!lco_get_alu_src(ctx, &alu->src[1], 1, &factor_b) ||
          factor_b.num_components != 1 || factor_b.bit_size != 32) {
         return LCO_SUCCESS;
      }
      struct lco_index src_a, src_b;
      enum lco_status status = lco_prepare_vop_source(
         ctx, factor_a.components[0], &src_a, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      status = lco_prepare_vop_source(ctx, factor_b.components[0], &src_b,
                                      error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      instruction = lco_build_v_mac_f32(&ctx->builder, dest, src_a, src_b,
                                        addend.components[0]);
   }
   if (!instruction) {
      const enum lco_status builder_status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, builder_status,
                            "failed to build a multiply-accumulate");
   }

   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 32,
      .components = {dest},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid multiply-accumulate SSA definition");
   *matched = true;
   return LCO_SUCCESS;
}


static enum lco_status
lco_try_select_dp4a(struct lco_isel_context *ctx, nir_alu_instr *alu,
                    bool *matched, char *error, size_t error_size)
{
   *matched = false;
   if (alu->def.num_components != 1 || alu->def.bit_size != 32)
      return LCO_SUCCESS;

   struct lco_isel_value addend;
   if (!lco_get_alu_src(ctx, &alu->src[2], 1, &addend) ||
       addend.num_components != 1 || addend.bit_size != 32) {
      return LCO_SUCCESS;
   }

   struct lco_isel_value sources[2];
   for (unsigned i = 0; i < 2; ++i) {
      if (!lco_get_alu_src(ctx, &alu->src[i], 1, &sources[i]) ||
          sources[i].num_components != 1 || sources[i].bit_size != 32) {
         return LCO_SUCCESS;
      }
   }
   struct lco_index src[2];
   for (unsigned i = 0; i < 2; ++i) {
       /* The LG200 DP4A carrier covers vector operands (plus the encoded zero
        * selector), not arbitrary scalar VOP selectors.  Materialize uniform
        * values so production shaders stay inside that exact tuple. */
      enum lco_status status = lco_materialize_vgpr(
         ctx, sources[i].components[0], &src[i], error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }

   const struct lco_index accumulator = lco_fixed(LCO_REG_SGPR, 0);
   const struct lco_index dot = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_instr *instruction = NULL;
   switch (alu->op) {
   case nir_op_sdot_4x8_iadd:
      instruction = lco_build_v_dp4a_i8_i8_i32(
         &ctx->builder, dot, src[0], src[1], accumulator);
      break;
   case nir_op_udot_4x8_uadd:
      instruction = lco_build_v_dp4a_u8_u8_i32(
         &ctx->builder, dot, src[0], src[1], accumulator);
      break;
   case nir_op_sudot_4x8_iadd:
      /* Mixed sign dot products are not commutative; the signed operand
       * stays in the first source slot. */
      instruction = lco_build_v_dp4a_i8_u8_i32(
         &ctx->builder, dot, src[0], src[1], accumulator);
      break;
   default:
      return LCO_SUCCESS;
   }
   if (!instruction) {
      const enum lco_status builder_status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, builder_status,
                            "failed to build an 8-bit dot product");
   }
   struct lco_index result_dot = dot;
   if (ctx->program->stage == MESA_SHADER_COMPUTE) {
      ctx->program->needs_dp4a_zero_slot = true;
   } else {
      /* The encoded dot includes s0. Graphics can have a live ABI value
       * there, so remove its contribution while preserving the register. */
      result_dot = lco_temp(ctx->program, LCO_REG_VGPR);
      const struct lco_index carry = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      if (!lco_build_v_sub_u32(&ctx->builder, result_dot, carry, dot,
                               accumulator))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to remove the graphics dot-product accumulator");
   }
   struct lco_index dest = result_dot;
   if (addend.components[0].kind != LCO_INDEX_CONSTANT ||
       addend.components[0].value != 0 || addend.components[0].modifiers) {
      struct lco_index prepared_addend;
      enum lco_status status = lco_prepare_vop_source(
         ctx, addend.components[0], &prepared_addend, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      dest = lco_temp(ctx->program, LCO_REG_VGPR);
      const struct lco_index unused_carry =
         lco_temp(ctx->program, LCO_REG_LANE_MASK);
      if (!lco_build_v_add_i32(&ctx->builder, dest, unused_carry, result_dot,
                               prepared_addend)) {
         const enum lco_status builder_status =
            lco_builder_failure(ctx);
         return lco_isel_error(error, error_size, builder_status,
                               "failed to add a packed dot-product addend");
      }
   }

   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 32,
      .components = {dest},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid dot product SSA definition");
   *matched = true;
   return LCO_SUCCESS;
}


static enum lco_status
lco_select_class_predicate(struct lco_isel_context *ctx, nir_alu_instr *alu,
                           char *error, size_t error_size)
{
   struct lco_isel_value source;
   if (alu->def.num_components != 1 || alu->def.bit_size != 1 ||
       !lco_get_alu_src(ctx, &alu->src[0], 1, &source) ||
       source.bit_size != 32 || source.num_components != 1) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "class predicate requires a scalar 32-bit source");
   }

    /* Class bits: SNaN 0, QNaN 1, -inf 2, -norm 3, -sub 4, -0 5, +0 6,
     * +sub 7, +norm 8, +inf 9. */
   const uint32_t mask =
      alu->op == nir_op_fisnormal
         ? 0x108u /* -norm | +norm */
         : 0x1f8u; /* everything but NaN and +-inf */
   struct lco_index class_mask;
   enum lco_status status = lco_prepare_sop_source(
      ctx, lco_constant(mask), &class_mask, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   struct lco_index value;
   status = lco_prepare_vop_source(ctx, source.components[0], &value, error,
                                   error_size);
   if (status != LCO_SUCCESS)
      return status;

   const struct lco_index dest = lco_temp(ctx->program, LCO_REG_LANE_MASK);
   if (!lco_build_v_cmpclass_f32(&ctx->builder, dest, value, class_mask)) {
      const enum lco_status builder_status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, builder_status,
                            "failed to build a class predicate");
   }

   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 1,
      .components = {dest},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid class predicate SSA definition");
   return LCO_SUCCESS;
}


/* Boolean values carry the predicate class they came from: a lane mask is
 * 0xffff/0, an SGPR boolean is 0xffffffff/0, and an SCC value is a raw
 * condition.  Normalize to the 0xffff/0 lane-mask model for VOP data paths. */
enum lco_status
lco_bool_to_lane_mask(struct lco_isel_context *ctx, struct lco_index value,
                      struct lco_index *result, char *error,
                      size_t error_size)
{
   if (value.reg_class == LCO_REG_LANE_MASK) {
      *result = value;
      return LCO_SUCCESS;
   }
   if (value.reg_class == LCO_REG_SCC) {
      const struct lco_index condition = value;
      struct lco_index one, zero;
      enum lco_status status = lco_prepare_sop_source(
         ctx, lco_constant(1), &one, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      status = lco_prepare_sop_source(ctx, lco_constant(0), &zero, error,
                                      error_size);
      if (status != LCO_SUCCESS)
         return status;
      value = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_select_b32(&ctx->builder, value, one, zero, condition))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to materialize an SCC boolean");
   }
   *result = lco_temp(ctx->program, LCO_REG_LANE_MASK);
   if (!lco_build_v_cmp_lg_i32(&ctx->builder, *result, value,
                               lco_constant(0)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to normalize a boolean to a lane mask");
   return LCO_SUCCESS;
}


/* Materialize each lane's truth bit when a consumer needs vector data. */
enum lco_status
lco_bool_operand_to_vgpr(struct lco_isel_context *ctx,
                         struct lco_index value, struct lco_index *result,
                         char *error, size_t error_size)
{
   if (value.reg_class == LCO_REG_VGPR) {
      *result = value;
      return LCO_SUCCESS;
   }
   if (value.reg_class == LCO_REG_LANE_MASK) {
      *result = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_select_b32(&ctx->builder, *result,
                                  lco_constant(UINT32_MAX),
                                  lco_constant(0), value))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to save a boolean lane mask");
      return LCO_SUCCESS;
   }
   if (value.reg_class == LCO_REG_SCC) {
      const struct lco_index condition = value;
      struct lco_index one, zero;
      enum lco_status status = lco_prepare_sop_source(
         ctx, lco_constant(1), &one, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      status = lco_prepare_sop_source(ctx, lco_constant(0), &zero, error,
                                      error_size);
      if (status != LCO_SUCCESS)
         return status;
      value = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_select_b32(&ctx->builder, value, one, zero,
                                  condition))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to materialize an SCC boolean");
   }
   enum lco_status status = lco_materialize_vgpr(ctx, value, result, error,
                                                 error_size);
   if (status != LCO_SUCCESS)
      return status;
   return LCO_SUCCESS;
}


static enum lco_status
lco_select_bool_binary(struct lco_isel_context *ctx, nir_alu_instr *alu,
                       char *error, size_t error_size)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 1) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "boolean binary requires a scalar predicate");
   }
   struct lco_isel_value left, right;
   if (!lco_get_alu_src(ctx, &alu->src[0], 1, &left) ||
       !lco_get_alu_src(ctx, &alu->src[1], 1, &right)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid boolean binary source");
   }
   const struct lco_index left_value = left.components[0];
   const struct lco_index right_value = right.components[0];
   const bool both_scalar =
      lco_is_sgpr_value(left_value) && lco_is_sgpr_value(right_value);
   const bool both_masks = left_value.reg_class == LCO_REG_LANE_MASK &&
                           right_value.reg_class == LCO_REG_LANE_MASK;
   struct lco_index dest;
   struct lco_instr *instruction = NULL;
   if (both_scalar || both_masks) {
      dest = lco_temp(ctx->program, both_masks ? LCO_REG_LANE_MASK : LCO_REG_SGPR);
      switch (alu->op) {
      case nir_op_iand:
         instruction = lco_build_s_and_b32(&ctx->builder, dest, left_value,
                                           right_value);
         break;
      case nir_op_ior:
         instruction = lco_build_s_or_b32(&ctx->builder, dest, left_value,
                                          right_value);
         break;
      case nir_op_ixor:
         instruction = lco_build_s_xor_b32(&ctx->builder, dest, left_value,
                                           right_value);
         break;
      default:
         break;
      }
      if (!instruction)
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "boolean binary opcode is not implemented");
      const struct lco_isel_value result = {
         .num_components = 1,
         .bit_size = 1,
         .components = {dest},
      };
      if (!lco_set_ssa(ctx, &alu->def, result))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid boolean binary SSA definition");
      return LCO_SUCCESS;
   }

   /* Mixed representations require a per-lane data operation. */
   struct lco_index left_vgpr, right_vgpr;
   enum lco_status status = lco_bool_operand_to_vgpr(
      ctx, left_value, &left_vgpr, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   status = lco_bool_operand_to_vgpr(ctx, right_value, &right_vgpr, error,
                                     error_size);
   if (status != LCO_SUCCESS)
      return status;
   dest = lco_temp(ctx->program, LCO_REG_VGPR);
   switch (alu->op) {
   case nir_op_iand:
      instruction =
         lco_build_v_and_b32(&ctx->builder, dest, left_vgpr, right_vgpr);
      break;
   case nir_op_ior:
      instruction =
         lco_build_v_or_b32(&ctx->builder, dest, left_vgpr, right_vgpr);
      break;
   case nir_op_ixor:
      instruction =
         lco_build_v_xor_b32(&ctx->builder, dest, left_vgpr, right_vgpr);
      break;
   default:
      break;
   }
   if (!instruction)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "boolean binary opcode is not implemented");
   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 1,
      .components = {dest},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid boolean binary SSA definition");
   return LCO_SUCCESS;
}


static enum lco_status
lco_select_pack_64_2x32_split(struct lco_isel_context *ctx,
                              nir_alu_instr *alu, char *error,
                              size_t error_size)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 64) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "pack_64_2x32_split requires a scalar 64-bit result");
   }
   struct lco_isel_value lo, hi;
   if (!lco_get_alu_src(ctx, &alu->src[0], 1, &lo) ||
       !lco_get_alu_src(ctx, &alu->src[1], 1, &hi) ||
       lo.bit_size != 32 || hi.bit_size != 32) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid pack_64_2x32_split source");
   }
   /* Preserve scalar residency when packing two uniform words. */
   const bool scalar_pair = lco_is_sgpr_value(lo.components[0]) &&
                            lco_is_sgpr_value(hi.components[0]);
   struct lco_index pair[2] = {
      lco_temp(ctx->program, scalar_pair ? LCO_REG_SGPR : LCO_REG_VGPR),
      lco_temp(ctx->program, scalar_pair ? LCO_REG_SGPR : LCO_REG_VGPR),
   };
   /* One pair copy, because a 64-bit value has to be recorded as a contiguous
    * even pair (the value table and every pair consumer assume it).  The
    * sources are the two halves as they are; a pair copy names its sources
    * individually. */
   const bool packed =
      scalar_pair ? (lco_build_p_parallelcopy_s2(
                        &ctx->builder, pair[0], pair[1], lo.components[0],
                        hi.components[0]) != NULL)
                  : (lco_build_p_parallelcopy2(
                        &ctx->builder, pair[0], pair[1], lo.components[0],
                        hi.components[0]) != NULL);
   if (!packed) {
      const enum lco_status status = lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, status,
                            "failed to pack a 64-bit value");
   }
   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 64,
      .components = {pair[0], pair[1]},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid pack_64_2x32_split SSA definition");
   return LCO_SUCCESS;
}


/* iand(x, 1 << k) whose only consumers are ine(..., 0) tests is bit k of x.
 *
 * The ballot broadcast shapes build exactly that: @ballot_relaxed, iand with a
 * single-bit constant, ine(that, 0), b2b32, and a vec4 store.  The compare the
 * selector emits for the ine writes SCC, which the dead-code pass keeps alive,
 * so without elision the whole and/compare/two-select chain stays in the
 * binary.  The and is replaced here by one s_bfe; the value is marked
 * zero-or-one so the compare and the b2b32 conversion below consume it
 * directly.
 *
 * The elision is only valid when EVERY consumer asks the zero test, because
 * the replacement value is 0/1 while the NIR def is 0 or (1 << k). */
static enum lco_status
lco_try_extract_bit_test(struct lco_isel_context *ctx, nir_alu_instr *alu,
                         bool *matched, char *error, size_t error_size)
{
   *matched = false;
   if (alu->def.num_components != 1 || alu->def.bit_size != 32)
      return LCO_SUCCESS;
   uint32_t bit_constant = 0;
   nir_def *source = NULL;
   for (unsigned side = 0; side < 2; ++side) {
      if (nir_src_is_const(alu->src[side].src)) {
         bit_constant = nir_src_as_uint(alu->src[side].src);
         source = alu->src[1 - side].src.ssa;
      }
   }
   if (!source || !bit_constant || (bit_constant & (bit_constant - 1)) != 0)
      return LCO_SUCCESS;

   nir_foreach_use(use, &alu->def) {
      nir_instr *user = nir_src_use_instr(use);
      if (!user || user->type != nir_instr_type_alu)
         return LCO_SUCCESS;
      nir_alu_instr *test = nir_instr_as_alu(user);
      if (test->op != nir_op_ine || test->def.num_components != 1 ||
          test->def.bit_size != 1)
         return LCO_SUCCESS;
      bool found = false;
      for (unsigned side = 0; side < 2; ++side) {
         const nir_src compared = test->src[side].src;
         if (compared.ssa == &alu->def)
            continue;
         if (!nir_src_is_const(compared) || nir_src_as_uint(compared) != 0)
            return LCO_SUCCESS;
         found = true;
      }
      if (!found)
         return LCO_SUCCESS;
   }

   struct lco_isel_value bits;
   if (!lco_get_ssa(ctx, source, &bits) || bits.num_components != 1 ||
       bits.bit_size != 32 ||
       (bits.components[0].reg_class != LCO_REG_SGPR &&
        bits.components[0].reg_class != LCO_REG_LANE_MASK))
      return LCO_SUCCESS;

   const unsigned shift = __builtin_ctz(bit_constant);
   const struct lco_index extracted = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_bfe_u32(&ctx->builder, extracted, bits.components[0],
                            lco_constant(shift), lco_constant(1)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to extract a boolean bit");
   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 32,
      .zero_one = true,
      .components = {extracted},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid extracted boolean SSA definition");
   *matched = true;
   return LCO_SUCCESS;
}


/* RD8 is an ordinary bitmap definition. Match a scalar comparison using
 * the NIR components, and publish it under the comparison's own SSA name.
 * Fragment WQM and discard can change the domain within one NIR block. */
static nir_alu_instr *
arithmetic_compare(const struct lco_isel_context *ctx, nir_alu_instr *alu)
{
   if (alu->def.num_components != 1 || ctx->program->uses_wqm || ctx->program->uses_discard)
      return NULL;

   const bool add = alu->op == nir_op_iadd;
   nir_def *first = add ? &alu->def : alu->src[0].src.ssa;
   unsigned first_component = add ? 0 : alu->src[0].swizzle[0];
   nir_foreach_use(use, first) {
      nir_instr *instr = nir_src_use_instr(use);
      if (!instr || instr->type != nir_instr_type_alu || instr->block != alu->instr.block)
         continue;
      nir_alu_instr *cmp = nir_instr_as_alu(instr);
      if (cmp->op != nir_op_ult || cmp->def.num_components != 1 ||
          ctx->ssa_mapped[cmp->def.index] || use != &cmp->src[0].src ||
          cmp->src[0].swizzle[0] != first_component)
         continue;
      for (unsigned i = add ? 0 : 1; i < 2; ++i)
         if (cmp->src[1].src.ssa == alu->src[i].src.ssa &&
             cmp->src[1].swizzle[0] == alu->src[i].swizzle[0])
            return cmp;
   }
   return NULL;
}

/* A numeric operand of minimumNumber or maximumNumber guarantees a numeric
 * result. Limit the search through producer chains to keep selection bounded. */
static bool
lco_scalar_is_nan_free(nir_scalar scalar, unsigned depth)
{
   if (!depth)
      return false;
   if (nir_scalar_is_const(scalar))
      return !isnan(nir_scalar_as_float(scalar));
   if (!nir_scalar_is_alu(scalar))
      return false;

   switch (nir_scalar_alu_op(scalar)) {
   case nir_op_i2f32:
   case nir_op_u2f32:
   case nir_op_b2f32:
      return true;
   case nir_op_fmul: {
      /* Integer-to-float conversion is finite. Multiplying it by a finite
       * constant cannot produce a NaN, including when it overflows. */
      for (unsigned i = 0; i < 2; ++i) {
         const nir_scalar a = nir_scalar_chase_alu_src(scalar, i);
         const nir_scalar b = nir_scalar_chase_alu_src(scalar, i ^ 1);
         if (nir_scalar_is_const(a) && isfinite(nir_scalar_as_float(a)) &&
             nir_scalar_is_alu(b) &&
             (nir_scalar_alu_op(b) == nir_op_i2f32 ||
              nir_scalar_alu_op(b) == nir_op_u2f32))
            return true;
      }
      return false;
   }
   case nir_op_fabs:
   case nir_op_fneg:
   case nir_op_frcp:
      return lco_scalar_is_nan_free(nir_scalar_chase_alu_src(scalar, 0), depth - 1);
   case nir_op_fmin:
   case nir_op_fmax: {
      const bool left = lco_scalar_is_nan_free(
         nir_scalar_chase_alu_src(scalar, 0), depth - 1);
      const bool right = lco_scalar_is_nan_free(
         nir_scalar_chase_alu_src(scalar, 1), depth - 1);
      return nir_alu_instr_is_nan_preserve(nir_def_as_alu(scalar.def))
                ? left || right : left && right;
   }
   case nir_op_bcsel:
      return lco_scalar_is_nan_free(nir_scalar_chase_alu_src(scalar, 1), depth - 1) &&
             lco_scalar_is_nan_free(nir_scalar_chase_alu_src(scalar, 2), depth - 1);
   default:
      return false;
   }
}

/* The bitwise select in the short min/max sequence bypasses the FP ALU's
 * output flush, so it can only return inputs already free of denormals. */
static bool
lco_f32_has_no_denorm(nir_scalar scalar)
{
   if (nir_scalar_is_const(scalar)) {
      const uint32_t magnitude = nir_scalar_as_uint(scalar) & 0x7fffffff;
      return magnitude == 0 || magnitude >= 0x00800000;
   }
   return lco_flushes_f32_result(scalar);
}

static bool
lco_is_minmax_saturation(nir_scalar a, nir_scalar b)
{
   if (!nir_scalar_is_const(a) || nir_scalar_as_float(a) != 1.0 ||
       !nir_scalar_is_alu(b) || nir_scalar_alu_op(b) != nir_op_fmax)
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      const nir_scalar bound = nir_scalar_chase_alu_src(b, i);
      if (nir_scalar_is_const(bound) && nir_scalar_as_uint(bound) == 0)
         return true;
   }
   return false;
}

static enum lco_status
lco_try_select_minmax3(struct lco_isel_context *ctx, nir_alu_instr *alu,
                       bool *matched, char *error, size_t error_size)
{
   *matched = false;
   if (alu->def.bit_size != 32 || alu->def.num_components != 1 ||
       nir_is_denorm_preserve(ctx->nir->info.float_controls_execution_mode, 32))
      return LCO_SUCCESS;

   for (unsigned side = 0; side < 2; ++side) {
      nir_alu_instr *inner = nir_def_as_alu_or_null(alu->src[side].src.ssa);
      if (!inner || inner->op != alu->op || inner->def.bit_size != 32 ||
          inner->def.num_components != 1 || inner->instr.block != alu->instr.block ||
          !list_is_singular(&inner->def.uses))
         continue;

      const nir_scalar nested = nir_get_scalar(&inner->def, 0);
      const nir_scalar outer = nir_get_scalar(&alu->def, 0);
      const nir_scalar inputs[] = {
         nir_scalar_chase_alu_src(nested, 0),
         nir_scalar_chase_alu_src(nested, 1),
         nir_scalar_chase_alu_src(outer, side ^ 1),
      };
      /* Keep min(max(x, 0), 1) intact so it can use a single clamped add. */
      if (alu->op == nir_op_fmin &&
          (lco_is_minmax_saturation(inputs[0], inputs[1]) ||
           lco_is_minmax_saturation(inputs[1], inputs[0])))
         continue;

      const bool preserve_nan = nir_alu_instr_is_nan_preserve(inner) ||
                                nir_alu_instr_is_nan_preserve(alu);
      const bool preserve_zero = nir_alu_instr_is_signed_zero_preserve(inner) ||
                                 nir_alu_instr_is_signed_zero_preserve(alu);
      struct lco_index src[ARRAY_SIZE(inputs)];
      bool valid = true;
      for (unsigned i = 0; i < ARRAY_SIZE(inputs); ++i) {
         struct lco_isel_value value;
         if ((preserve_nan && !lco_scalar_is_nan_free(inputs[i], 6)) ||
             (preserve_zero && !lco_f32_has_no_denorm(inputs[i])) ||
             !lco_get_ssa(ctx, inputs[i].def, &value)) {
            valid = false;
            break;
         }
         src[i] = value.components[inputs[i].comp];
      }
      if (!valid)
         continue;
      for (unsigned i = 0; i < ARRAY_SIZE(src); ++i) {
         enum lco_status status =
            lco_prepare_vop_source(ctx, src[i], &src[i], error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }

      const struct lco_index dest = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_instr *instr = alu->op == nir_op_fmin
         ? lco_build_v_min3_f32(&ctx->builder, dest, src[0], src[1], src[2])
         : lco_build_v_max3_f32(&ctx->builder, dest, src[0], src[1], src[2]);
      if (!instr)
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build three-source min/max");
      const struct lco_isel_value result = {
         .num_components = 1, .bit_size = 32, .components = { dest },
      };
      if (!lco_set_ssa(ctx, &alu->def, result))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid three-source min/max result");
      *matched = true;
      break;
   }
   return LCO_SUCCESS;
}

/* Peel a scalar operation with one exact, constant operand. Stay on the
 * original control path and keep explicit FP execution contracts intact. */
static bool
peel_result_op(nir_def **value, nir_op op, uint32_t *literal, nir_block *block)
{
   nir_alu_instr *alu = nir_def_as_alu_or_null(*value);
   if (!alu || alu->op != op || alu->instr.block != block || nir_alu_instr_is_exact(alu))
      return false;
   for (unsigned i = 0; i < 2; ++i) {
      uint64_t bits;
      nir_def *src = alu->src[1 - i].src.ssa;
      if (src->num_components == 1 && list_is_singular(&src->uses) &&
          nir_alu_src_comp_get_uint(alu->src[i], 0, &bits)) {
         *literal = (uint32_t)bits;
         *value = src;
         return true;
      }
   }
   return false;
}

/* u-l-i-g, vector.md: register v_add.f32 scales its result, then clamps,
 * including NaN -> +0. Reversed min/max has a different NaN result.
 * Match the lowered NIR at its consumer; ordinary DCE drops intermediate
 * instructions and no operand or result outside this expression is changed. */
static struct lco_index
lco_fold_fp32_source_sign(struct lco_isel_context *ctx, nir_scalar scalar,
                          struct lco_index original);

static enum lco_status
select_modified_fp32(struct lco_isel_context *ctx, nir_alu_instr *alu, bool *matched,
                    char *error, size_t error_size)
{
   *matched = false;
   if (alu->def.bit_size != 32 || alu->def.num_components != 1 ||
       (alu->op != nir_op_fmul && alu->op != nir_op_fmin) ||
       ctx->nir->info.float_controls_execution_mode)
      return LCO_SUCCESS;
   nir_def *value = &alu->def;
   nir_block *block = alu->instr.block;
   uint32_t bits;
   bool clamp = alu->op == nir_op_fmin;
   if (clamp && (!peel_result_op(&value, nir_op_fmin, &bits, block) || bits != 0x3f800000 ||
                 !peel_result_op(&value, nir_op_fmax, &bits, block) || bits != 0))
      return LCO_SUCCESS;
   enum lco_result_scale scale = LCO_SCALE_ONE;
   if (peel_result_op(&value, nir_op_fmul, &bits, block)) {
      switch (bits) {
      case 0x40000000: scale = LCO_SCALE_MUL2; break;
      case 0x40800000: scale = LCO_SCALE_MUL4; break;
      case 0x3f000000: scale = LCO_SCALE_DIV2; break;
      default: return LCO_SUCCESS;
      }
   }
   nir_alu_instr *add = nir_def_as_alu_or_null(value);
   if ((!clamp && !scale) || !add || add->instr.block != block ||
       (add->op != nir_op_fadd && add->op != nir_op_fmul &&
        add->op != nir_op_ffma) ||
       nir_alu_instr_is_exact(add))
      return LCO_SUCCESS;
   const unsigned source_count = add->op == nir_op_ffma ? 3 : 2;
   struct lco_index src[3];
   for (unsigned i = 0; i < source_count; ++i) {
      struct lco_isel_value input;
      if (!lco_get_alu_src(ctx, &add->src[i], 1, &input))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR, "missing modified arithmetic input");
      struct lco_index source = input.components[0];
      if (add->op == nir_op_ffma)
         source = lco_fold_fp32_source_sign(ctx, nir_get_scalar(
            add->src[i].src.ssa, add->src[i].swizzle[0]), source);
      enum lco_status status = lco_prepare_vop_source(ctx, source, &src[i], error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }
   struct lco_index dst = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_instr *instr =
      add->op == nir_op_ffma
         ? lco_build_v_fma_f32(&ctx->builder, dst, src[0], src[1], src[2])
         : add->op == nir_op_fmul
              ? lco_build_v_mul_f32(&ctx->builder, dst, src[0], src[1])
              : lco_build_v_add_f32(&ctx->builder, dst, src[0], src[1]);
   if (!instr)
      return lco_isel_error(error, error_size, lco_builder_failure(ctx), "failed to select modified add");
   instr->result_scale = scale;
   instr->clamp_result = clamp;
   const struct lco_isel_value result = {.num_components = 1, .bit_size = 32, .components = {dst}};
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR, "invalid modified add result");
   *matched = true;
   return LCO_SUCCESS;
}

/* Extended arithmetic has two NIR definitions that may be scheduled apart.
 * Their scalarized sources must name exactly the same components. */
static nir_alu_instr *
arithmetic_partner(struct lco_isel_context *ctx, nir_alu_instr *alu, nir_op other)
{
   nir_foreach_use(use, alu->src[0].src.ssa) {
      nir_instr *user = nir_src_use_instr(use);
      if (!user || user->type != nir_instr_type_alu || user->block != alu->instr.block)
         continue;
      nir_alu_instr *pair = nir_instr_as_alu(user);
      if (pair->op != other || ctx->ssa_mapped[pair->def.index] ||
          pair->def.bit_size != 32 || pair->def.num_components != alu->def.num_components)
         continue;
      unsigned side = use == &pair->src[1].src;
      if (side && (alu->op == nir_op_isub || alu->op == nir_op_usub_borrow))
         continue;
      if (pair->src[1 - side].src.ssa == alu->src[1].src.ssa &&
          !memcmp(pair->src[side].swizzle, alu->src[0].swizzle, alu->def.num_components) &&
          !memcmp(pair->src[1 - side].swizzle, alu->src[1].swizzle, alu->def.num_components))
         return pair;
   }
   return NULL;
}

/* These FP32 arithmetic consumers flush denormal inputs, as does v_abs.f32.
 * Keep the original producer for other uses. The selector applies ABS first
 * and NEG second, so the combined source modifier represents -abs(x). */
static struct lco_index
lco_fold_fp32_source_sign(struct lco_isel_context *ctx, nir_scalar scalar,
                          struct lco_index original)
{
   enum { SIGN_IDENTITY, SIGN_NEGATE, SIGN_ABSOLUTE, SIGN_ABSOLUTE_NEGATED };
   nir_op chain[8];
   unsigned chain_length = 0;
   nir_scalar input = scalar;
   while (nir_scalar_is_alu(input) && chain_length < ARRAY_SIZE(chain)) {
      const nir_op op = nir_scalar_alu_op(input);
      if (op != nir_op_fabs && op != nir_op_fneg)
         break;
      chain[chain_length++] = op;
      input = nir_scalar_chase_alu_src(input, 0);
   }
   if (chain_length == ARRAY_SIZE(chain) && nir_scalar_is_alu(input))
      return original;
   if (!chain_length)
      return original;
   unsigned sign = SIGN_IDENTITY;
   while (chain_length) {
      const nir_op op = chain[--chain_length];
      if (op == nir_op_fabs) {
         sign = SIGN_ABSOLUTE;
      } else {
         switch (sign) {
         case SIGN_IDENTITY: sign = SIGN_NEGATE; break;
         case SIGN_NEGATE: sign = SIGN_IDENTITY; break;
         case SIGN_ABSOLUTE: sign = SIGN_ABSOLUTE_NEGATED; break;
         case SIGN_ABSOLUTE_NEGATED: sign = SIGN_ABSOLUTE; break;
         }
      }
   }
   struct lco_isel_value value;
   if (!lco_get_ssa(ctx, input.def, &value) || value.bit_size != 32)
      return original;
   const struct lco_index src = value.components[input.comp];
   if (src.modifiers || !lco_is_vop_source(src))
      return original;
   return sign == SIGN_ABSOLUTE_NEGATED ? lco_neg(lco_abs(src))
      : sign == SIGN_ABSOLUTE ? lco_abs(src)
      : sign == SIGN_NEGATE ? lco_neg(src) : src;
}

static enum lco_status
select_fma_from_sub(struct lco_isel_context *ctx, nir_alu_instr *alu,
                    bool *matched, char *error, size_t error_size)
{
   *matched = false;
   if (alu->op != nir_op_fsub || alu->def.bit_size != 32 ||
       ctx->nir->info.float_controls_execution_mode ||
       nir_alu_instr_no_contract(alu))
      return LCO_SUCCESS;

   nir_alu_instr *mul = NULL;
   unsigned mul_side = 0;
   for (unsigned side = 0; side < 2; ++side) {
      nir_alu_instr *candidate =
         nir_def_as_alu_or_null(alu->src[side].src.ssa);
      if (!candidate || candidate->op != nir_op_fmul ||
          candidate->def.bit_size != 32 ||
          candidate->def.num_components != alu->def.num_components ||
          candidate->instr.block != alu->instr.block ||
          nir_alu_instr_no_contract(candidate) ||
          !list_is_singular(&candidate->def.uses) ||
          nir_src_use_instr(list_first_entry(&candidate->def.uses, nir_src,
                                             use_link)) != &alu->instr)
         continue;
      mul = candidate;
      mul_side = side;
      break;
   }
   if (!mul)
      return LCO_SUCCESS;

   struct lco_isel_value product[2], other;
   if (!lco_get_alu_src(ctx, &mul->src[0], alu->def.num_components,
                        &product[0]) ||
       !lco_get_alu_src(ctx, &mul->src[1], alu->def.num_components,
                        &product[1]) ||
       !lco_get_alu_src(ctx, &alu->src[1 - mul_side],
                        alu->def.num_components, &other))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "missing multiply-subtract input");

   struct lco_isel_value result = {
      .num_components = alu->def.num_components,
      .bit_size = 32,
      .contiguity = alu->def.num_components == 1
         ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED,
   };
   for (unsigned i = 0; i < alu->def.num_components; ++i) {
      struct lco_index a = lco_fold_fp32_source_sign(
         ctx, nir_get_scalar(mul->src[0].src.ssa,
                             mul->src[0].swizzle[i]), product[0].components[i]);
      struct lco_index b = lco_fold_fp32_source_sign(
         ctx, nir_get_scalar(mul->src[1].src.ssa,
                             mul->src[1].swizzle[i]), product[1].components[i]);
      struct lco_index c = lco_fold_fp32_source_sign(
         ctx, nir_get_scalar(alu->src[1 - mul_side].src.ssa,
                             alu->src[1 - mul_side].swizzle[i]),
         other.components[i]);
      if (a.modifiers || b.modifiers || c.modifiers)
         return LCO_SUCCESS;

      if (mul_side == 0)
         c = lco_neg(c);
      else
         a = lco_neg(a);
      if (!lco_is_vop_source(a) || !lco_is_vop_source(b) ||
          !lco_is_vop_source(c))
         return LCO_SUCCESS;
      struct lco_index src[3];
      enum lco_status status =
         lco_prepare_vop_source(ctx, a, &src[0], error, error_size);
      if (status == LCO_SUCCESS)
         status = lco_prepare_vop_source(ctx, b, &src[1], error, error_size);
      if (status == LCO_SUCCESS)
         status = lco_prepare_vop_source(ctx, c, &src[2], error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      result.components[i] = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_fma_f32(&ctx->builder, result.components[i],
                               src[0], src[1], src[2]))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to fuse multiply-subtract");
   }
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid multiply-subtract result");
   *matched = true;
   return LCO_SUCCESS;
}

enum lco_status
lco_select_binary_alu(struct lco_isel_context *ctx, nir_alu_instr *alu,
                      char *error, size_t error_size)
{
   bool fused;
   enum lco_status fuse_status =
      select_fma_from_sub(ctx, alu, &fused, error, error_size);
   if (fuse_status != LCO_SUCCESS || fused)
      return fuse_status;
   if (alu->op == nir_op_fmin || alu->op == nir_op_fmax) {
      bool matched;
      enum lco_status status =
         lco_try_select_minmax3(ctx, alu, &matched, error, error_size);
      if (status != LCO_SUCCESS || matched)
         return status;
   }
   if (alu->op == nir_op_fmul) {
      bool matched;
      enum lco_status status = select_modified_fp32(ctx, alu, &matched, error, error_size);
      if (status != LCO_SUCCESS || matched)
         return status;
   }
   if (alu->def.bit_size == 1)
      return lco_select_bool_binary(ctx, alu, error, error_size);
   if (alu->op == nir_op_pack_64_2x32_split)
      return lco_select_pack_64_2x32_split(ctx, alu, error, error_size);
   if (alu->op == nir_op_iand) {
      bool matched;
      enum lco_status status =
         lco_try_extract_bit_test(ctx, alu, &matched, error, error_size);
      if (status != LCO_SUCCESS || matched)
         return status;
   }
   if (alu->op == nir_op_ior || alu->op == nir_op_iand) {
      bool matched;
      enum lco_status status =
         lco_try_select_bitset(ctx, alu, &matched, error, error_size);
      if (status != LCO_SUCCESS || matched)
         return status;
   }

   if (alu->def.bit_size == 64)
      return lco_select_wide_binary_alu(ctx, alu, error, error_size);

   const unsigned components = alu->def.num_components;
   bool flag_result = alu->op == nir_op_uadd_carry || alu->op == nir_op_usub_borrow;
   bool subtract = alu->op == nir_op_isub || alu->op == nir_op_usub_borrow;
   nir_alu_instr *partner = NULL;
   if (flag_result || alu->op == nir_op_iadd || alu->op == nir_op_isub) {
      if (ctx->ssa_mapped[alu->def.index])
         return LCO_SUCCESS;
      nir_op other = flag_result ? (subtract ? nir_op_isub : nir_op_iadd)
                                 : (subtract ? nir_op_usub_borrow : nir_op_uadd_carry);
      partner = arithmetic_partner(ctx, alu, other);
   }
   struct lco_isel_value left, right;
   const bool left_ok =
      lco_get_alu_src(ctx, &alu->src[0], components, &left);
   const bool right_ok =
      lco_get_alu_src(ctx, &alu->src[1], components, &right);
   if (!components || components > LCO_ISEL_MAX_COMPONENTS ||
       alu->def.bit_size != 32 || !left_ok || !right_ok ||
       left.bit_size != 32 || right.bit_size != 32) {
      /* Name the opcode and every width, exactly like the unary selector: the
       * bare message cannot distinguish a missing opcode from a missing width
       * path, and those need different work.  The source widths are reported
       * as "?" when the source was not even mapped, so a failure cannot be
       * misread as a width problem when it is really an unselected producer. */
      return lco_isel_errorf(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "binary ALU %s is not implemented for %u-component %u-bit result "
         "from %s/%s-bit sources (produced by %s / %s)",
         nir_op_infos[alu->op].name, components, alu->def.bit_size,
         left_ok ? (left.bit_size == 32 ? "32"
                                       : left.bit_size == 64 ? "64"
                                       : left.bit_size == 16 ? "16"
                                       : left.bit_size == 8  ? "8" : "1")
                 : "?",
         right_ok ? (right.bit_size == 32 ? "32"
                                        : right.bit_size == 64 ? "64"
                                        : right.bit_size == 16 ? "16"
                                        : right.bit_size == 8  ? "8" : "1")
                  : "?",
         lco_nir_producer_name(ctx->impl, alu->src[0].src.ssa),
         lco_nir_producer_name(ctx->impl, alu->src[1].src.ssa));
   }

   struct lco_isel_value result = {
      .num_components = components,
      .bit_size = 32,
      .contiguity = components == 1 ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED,
   };
   if (partner || flag_result) {
      struct lco_isel_value flags = result;
      for (unsigned i = 0; i < components; ++i) {
         struct lco_index a, b;
         enum lco_status status = lco_prepare_vop_source(ctx, left.components[i], &a, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         status = lco_prepare_vop_source(ctx, right.components[i], &b, error, error_size);
         if (status != LCO_SUCCESS)
            return status;

         struct lco_index word = lco_temp(ctx->program, LCO_REG_VGPR);
         struct lco_index mask = lco_temp(ctx->program, LCO_REG_LANE_MASK);
         struct lco_index bit = lco_temp(ctx->program, LCO_REG_VGPR);
         struct lco_instr *op = subtract ? lco_build_v_sub_u32(&ctx->builder, word, mask, a, b)
                                         : lco_build_v_add_u32(&ctx->builder, word, mask, a, b);
         if (!op || !lco_build_v_select_b32(&ctx->builder, bit, lco_constant(1),
                                            lco_constant(0), mask))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx), "failed to select arithmetic flag");
         result.components[i] = word;
         flags.components[i] = bit;
      }
      if (!lco_set_ssa(ctx, &alu->def, flag_result ? flags : result) ||
          (partner && !lco_set_ssa(ctx, &partner->def, flag_result ? result : flags)))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR, "invalid arithmetic result");
      return LCO_SUCCESS;
   }
   for (unsigned i = 0; i < components; ++i) {
      const struct lco_index left_value = left.components[i];
      const struct lco_index right_value = right.components[i];
      const bool both_uniform = lco_is_uniform_value(left_value) &&
                                lco_is_uniform_value(right_value);
      const enum lco_immediate_side scalar_immediate =
         both_uniform
            ? lco_scalar_immediate_side(alu->op, left_value, right_value)
            : LCO_IMMEDIATE_NONE;
      const bool use_scalar = scalar_immediate != LCO_IMMEDIATE_NONE ||
                              (both_uniform &&
                               lco_scalar_binary_supported(alu->op));
      const enum lco_immediate_side vector_immediate =
         use_scalar ? LCO_IMMEDIATE_NONE
                    : lco_vector_immediate_side(alu->op, left_value,
                                                right_value);
      const struct lco_index dest = lco_temp(
         ctx->program, use_scalar ? LCO_REG_SGPR : LCO_REG_VGPR);
      struct lco_instr *instruction = NULL;

      if (scalar_immediate != LCO_IMMEDIATE_NONE) {
         instruction = lco_build_scalar_immediate(
            ctx, alu->op, dest, left_value, right_value, scalar_immediate);
         goto selected;
      }
      if (vector_immediate != LCO_IMMEDIATE_NONE) {
         const struct lco_index immediate =
            vector_immediate == LCO_IMMEDIATE_LEFT ? left_value : right_value;
         const struct lco_index dynamic =
            vector_immediate == LCO_IMMEDIATE_LEFT ? right_value : left_value;
         struct lco_index source;
         enum lco_status status = lco_prepare_vop_immediate_source(
            ctx, dynamic, &source, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         instruction = lco_build_vector_immediate(
            ctx, alu->op, dest, source, immediate, vector_immediate, error,
            error_size);
         if (instruction)
            goto selected;
      }

      struct lco_index src0, src1;
      struct lco_index left_input = left_value;
      struct lco_index right_input = right_value;
      if (!use_scalar &&
          (alu->op == nir_op_fadd || alu->op == nir_op_fsub ||
           alu->op == nir_op_fmul || alu->op == nir_op_fmin ||
           alu->op == nir_op_fmax)) {
         left_input = lco_fold_fp32_source_sign(ctx, nir_get_scalar(
            alu->src[0].src.ssa, alu->src[0].swizzle[i]), left_value);
         right_input = lco_fold_fp32_source_sign(ctx, nir_get_scalar(
            alu->src[1].src.ssa, alu->src[1].swizzle[i]), right_value);
      }
      enum lco_status status =
         use_scalar
            ? lco_prepare_sop_source(ctx, left_value, &src0, error,
                                     error_size)
            : lco_prepare_vop_source(ctx, left_input, &src0, error,
                                     error_size);
      if (status != LCO_SUCCESS)
         return status;
      status = use_scalar
                  ? lco_prepare_sop_source(ctx, right_value, &src1,
                                           error, error_size)
                  : lco_prepare_vop_source(ctx, right_input, &src1,
                                           error, error_size);
      if (status != LCO_SUCCESS)
         return status;

      instruction = use_scalar
                       ? lco_build_scalar_binary(ctx, alu->op, dest, src0, src1)
                       : NULL;
      if (use_scalar)
         goto selected;
      switch (alu->op) {
      case nir_op_fadd:
         instruction = lco_build_v_add_f32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_fsub:
         instruction = lco_build_v_sub_f32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_fmul:
         instruction = lco_build_v_mul_f32(&ctx->builder, dest, src0, src1);
         break;
      /* The raw forms are the hardware instructions with their own NaN
       * behavior; the compiler only builds them for values it owns, where the
       * difference is unobservable (see nir_opcodes.py). */
      case nir_op_fmin_raw_pco:
      case nir_op_fmax_raw_pco:
         instruction = alu->op == nir_op_fmin_raw_pco
                          ? lco_build_v_min_f32(&ctx->builder, dest, src0, src1)
                          : lco_build_v_max_f32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_fmin:
      case nir_op_fmax: {
         const bool is_min = alu->op == nir_op_fmin;
         /* Without NaN preservation NIR leaves the result undefined for
          * NaN operands. Native min/max already handles ordered operands. */
         if (!nir_alu_instr_is_nan_preserve(alu)) {
            instruction = is_min
               ? lco_build_v_min_f32(&ctx->builder, dest, src0, src1)
               : lco_build_v_max_f32(&ctx->builder, dest, src0, src1);
            break;
         }
         const nir_scalar left_scalar =
            nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[i]);
         const nir_scalar right_scalar =
            nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[i]);
         const bool left_nan_free = lco_scalar_is_nan_free(left_scalar, 6);
         const bool right_nan_free = lco_scalar_is_nan_free(right_scalar, 6);
         /* Both operands are known numbers: hardware min/max already is
          * min_num/max_num, so the single instruction is exact. */
         if (left_nan_free && right_nan_free) {
            instruction = is_min
                             ? lco_build_v_min_f32(&ctx->builder, dest, src0,
                                                   src1)
                             : lco_build_v_max_f32(&ctx->builder, dest, src0,
                                                   src1);
            break;
         }
         const nir_scalar bound = left_nan_free ? left_scalar : right_scalar;
         const nir_scalar value = left_nan_free ? right_scalar : left_scalar;
         if (nir_scalar_is_const(bound)) {
            const float limit = nir_scalar_as_float(bound);
            const nir_op producer = nir_scalar_is_alu(value)
                                      ? nir_scalar_alu_op(value) : nir_num_opcodes;
            /* An ordered comparison selects the bound for NaN. A normal
             * bound has bit-identical ties. The selected value cannot be
             * subnormal if it is beyond the bound away from zero, or if
             * it comes from a native reciprocal. */
            if (isnormal(limit) &&
                ((is_min ? limit < 0.0f : limit > 0.0f) ||
                 producer == nir_op_frcp || producer == nir_op_frsq)) {
               const struct lco_index known = left_nan_free ? src0 : src1;
               const struct lco_index maybe = left_nan_free ? src1 : src0;
               const struct lco_index take = lco_temp(ctx->program, LCO_REG_LANE_MASK);
               if (!(is_min ? lco_build_v_cmp_lt_f32(&ctx->builder, take, maybe, known)
                            : lco_build_v_cmp_lt_f32(&ctx->builder, take, known, maybe)))
                  break;
               instruction = lco_build_v_select_b32(&ctx->builder, dest, maybe, known, take);
               break;
            }
         }
         if (!nir_alu_instr_is_signed_zero_preserve(alu) &&
             !nir_is_denorm_preserve(ctx->nir->info.float_controls_execution_mode, 32) &&
             lco_f32_has_no_denorm(left_scalar) &&
             lco_f32_has_no_denorm(right_scalar)) {
            /* Prefer the left operand if it wins the ordered comparison
             * or if only the right operand can be NaN. Both NaNs select
             * the right operand, as in the general sequence below. */
            struct lco_index take = lco_temp(ctx->program, LCO_REG_LANE_MASK);
            if (left_nan_free || right_nan_free) {
               const struct lco_index known = left_nan_free ? src0 : src1;
               const struct lco_index maybe = left_nan_free ? src1 : src0;
               struct lco_instr *cmp = is_min
                  ? lco_build_v_cmp_lt_f32(&ctx->builder, take, maybe, known)
                  : lco_build_v_cmp_lt_f32(&ctx->builder, take, known, maybe);
               if (cmp)
                  instruction = lco_build_v_select_b32(&ctx->builder, dest,
                                                       maybe, known, take);
               break;
            }

            const struct lco_index wins_or_unordered =
               lco_temp(ctx->program, LCO_REG_LANE_MASK);
            const struct lco_index left_nan = lco_temp(ctx->program, LCO_REG_LANE_MASK);
            struct lco_instr *cmp = is_min
               ? lco_build_v_cmp_nge_f32(&ctx->builder, wins_or_unordered, src0, src1)
               : lco_build_v_cmp_nle_f32(&ctx->builder, wins_or_unordered, src0, src1);
            if (cmp &&
                lco_build_v_cmp_neq_f32(&ctx->builder, left_nan, src0, src0) &&
                lco_build_s_andn2_b32(&ctx->builder, take, wins_or_unordered, left_nan))
               instruction = lco_build_v_select_b32(&ctx->builder, dest, src0, src1, take);
            break;
         }
         const struct lco_index ordered =
            lco_temp(ctx->program, LCO_REG_VGPR);
         struct lco_instr *ordered_instr =
            is_min ? lco_build_v_min_f32(&ctx->builder, ordered, src0, src1)
                   : lco_build_v_max_f32(&ctx->builder, ordered, src0, src1);
         if (!ordered_instr)
            break;
         if (left_nan_free || right_nan_free) {
            /* One operand cannot be NaN: when the other one is, NIR returns
             * this one and the hardware would return the NaN. */
            const struct lco_index known = left_nan_free ? src0 : src1;
            const struct lco_index maybe = left_nan_free ? src1 : src0;
            const struct lco_index nan =
               lco_temp(ctx->program, LCO_REG_LANE_MASK);
            if (!lco_build_v_cmp_neq_f32(&ctx->builder, nan, maybe, maybe))
               break;
            instruction = lco_build_v_select_b32(&ctx->builder, dest, known,
                                                 ordered, nan);
            break;
         }
         /* Both may be NaN: NIR returns the other operand, so pick it out of
          * the pair when the corresponding comparison says it is a NaN, and
          * let the hardware result stand otherwise.  v_select_b32 is
          * "condition ? source0 : source1". */
         const struct lco_index left_nan =
            lco_temp(ctx->program, LCO_REG_LANE_MASK);
         const struct lco_index right_nan =
            lco_temp(ctx->program, LCO_REG_LANE_MASK);
         const struct lco_index staged = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_cmp_neq_f32(&ctx->builder, left_nan, src0, src0) ||
             !lco_build_v_cmp_neq_f32(&ctx->builder, right_nan, src1, src1) ||
             !lco_build_v_select_b32(&ctx->builder, staged, src0, ordered,
                                     right_nan))
            break;
         instruction = lco_build_v_select_b32(&ctx->builder, dest, src1,
                                              staged, left_nan);
         break;
      }
      case nir_op_iadd:
      case nir_op_isub: {
         const struct lco_index flag = lco_temp(ctx->program, LCO_REG_LANE_MASK);
         nir_alu_instr *cmp = arithmetic_compare(ctx, alu);
         if (alu->op == nir_op_iadd)
            instruction = cmp ? lco_build_v_add_u32(&ctx->builder, dest, flag, src0, src1)
                              : lco_build_v_add_i32(&ctx->builder, dest, flag, src0, src1);
         else
            instruction = cmp ? lco_build_v_sub_u32(&ctx->builder, dest, flag, src0, src1)
                              : lco_build_v_sub_i32(&ctx->builder, dest, flag, src0, src1);
         if (instruction && cmp) {
            const struct lco_isel_value bits = {
               .num_components = 1, .bit_size = 1, .components = {flag},
            };
            if (!lco_set_ssa(ctx, &cmp->def, bits))
               return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                                     "invalid arithmetic flag SSA definition");
         }
         break;
      }
      case nir_op_imul:
         instruction = lco_build_v_mul_i32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_uadd_sat:
      case nir_op_usub_sat: {
         const bool sub = alu->op == nir_op_usub_sat;
         const struct lco_index word = lco_temp(ctx->program, LCO_REG_VGPR);
         const struct lco_index overflow = lco_temp(ctx->program, LCO_REG_LANE_MASK);
         struct lco_instr *arith = sub
            ? lco_build_v_sub_u32(&ctx->builder, word, overflow, src0, src1)
            : lco_build_v_add_u32(&ctx->builder, word, overflow, src0, src1);
         if (arith)
            instruction = lco_build_v_select_b32(&ctx->builder, dest,
               lco_constant(sub ? 0 : UINT32_MAX), word, overflow);
         break;
      }
      case nir_op_uabs_isub:
      case nir_op_uabs_usub: {
         if (alu->op == nir_op_uabs_isub) {
            /* Bias both operands to map signed order to unsigned order
             * without changing their distance, even across INT_MIN/MAX. */
            const struct lco_index sign = lco_constant(0x80000000);
            const struct lco_index a = lco_temp(ctx->program, LCO_REG_VGPR);
            const struct lco_index b = lco_temp(ctx->program, LCO_REG_VGPR);
            status = lco_prepare_vop_immediate_source(ctx, src0, &src0, error, error_size);
            if (status != LCO_SUCCESS)
               return status;
            status = lco_prepare_vop_immediate_source(ctx, src1, &src1, error, error_size);
            if (status != LCO_SUCCESS)
               return status;
            if (!lco_build_v_xor_imm_b32(&ctx->builder, a, src0, sign) ||
                !lco_build_v_xor_imm_b32(&ctx->builder, b, src1, sign))
               break;
            src0 = a;
            src1 = b;
         }
         const struct lco_index unused = lco_temp(ctx->program, LCO_REG_LANE_MASK);
         instruction = lco_build_v_absdiff_u32(&ctx->builder, dest, unused, src0, src1);
         break;
      }
      case nir_op_imul24:
      case nir_op_imul24_relaxed:
         instruction =
            lco_build_v_mul24_i32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_umul24:
      case nir_op_umul24_relaxed:
         instruction =
            lco_build_v_mul24_u32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_imul_high:
         instruction =
            lco_build_v_mul_hi_i32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_umul_high:
         instruction =
            lco_build_v_mul_hi_u32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_imin:
         instruction = lco_build_v_min_i32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_umin:
         instruction = lco_build_v_min_u32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_imax:
         instruction = lco_build_v_max_i32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_umax:
         instruction = lco_build_v_max_u32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_fcopysign_pco:
         instruction =
            lco_build_v_copysign_f32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_iand:
         instruction = lco_build_v_and_b32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_ior:
         instruction = lco_build_v_or_b32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_ixor:
         instruction = lco_build_v_xor_b32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_bfm:
         instruction = lco_build_v_bfm_b32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_ishl:
         instruction = lco_build_v_sll_b32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_ishr:
         instruction = lco_build_v_sra_b32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_ushr:
         instruction = lco_build_v_srl_b32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_urol: {
         const struct lco_index negated_count =
            lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_ineg_i32(&ctx->builder, negated_count, src1))
            break;
         instruction = lco_build_v_rotr_b32(&ctx->builder, dest, src0,
                                             negated_count);
         break;
      }
      case nir_op_uror:
         instruction =
            lco_build_v_rotr_b32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_ldexp:
         instruction =
            lco_build_v_ldexp_f32(&ctx->builder, dest, src0, src1);
         break;
      case nir_op_pack_half_2x16_rtz_split:
         instruction =
            lco_build_v_pack_f16rtz_f32(&ctx->builder, dest, src0, src1);
         break;
      default:
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "binary ALU opcode is not implemented");
      }
selected:
      if (!instruction) {
         const enum lco_status builder_status =
            lco_builder_failure(ctx);
         return lco_isel_error(error, error_size, builder_status,
                               "failed to build binary ALU instruction");
      }
      result.components[i] = dest;
   }

   if (!lco_set_ssa(ctx, &alu->def, result)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid binary ALU SSA definition");
   }
   return LCO_SUCCESS;
}


enum lco_status
lco_select_64_pack_unpack(struct lco_isel_context *ctx, nir_alu_instr *alu,
                          char *error, size_t error_size)
{
   struct lco_isel_value result;
   if (alu->op == nir_op_pack_64_2x32) {
      struct lco_isel_value lo, hi;
      if (alu->def.num_components != 1 || alu->def.bit_size != 64 ||
          !lco_get_alu_src(ctx, &alu->src[0], 1, &lo) ||
          lo.bit_size != 32 || !lco_get_alu_src(ctx, &alu->src[1], 1, &hi) ||
          hi.bit_size != 32) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "64-bit pack requires two scalar 32-bit halves");
      }
      result = (struct lco_isel_value){
         .num_components = 1,
         .bit_size = 64,
         .components = {lo.components[0], hi.components[0]},
      };
   } else {
      struct lco_isel_value source;
      const unsigned slot =
         alu->op == nir_op_unpack_64_2x32_split_x ? 0 : 1;
      if (alu->def.num_components != 1 || alu->def.bit_size != 32 ||
          !lco_get_alu_src(ctx, &alu->src[0], 1, &source) ||
          source.bit_size != 64) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "64-bit unpack requires one scalar pair value");
      }
      result = (struct lco_isel_value){
         .num_components = 1,
         .bit_size = 32,
         .components = {source.components[slot]},
      };
   }

   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid 64-bit pack/unpack SSA definition");
   return LCO_SUCCESS;
}


/* Keep uniform indices in SGPRs when extending narrow integer values. */
static enum lco_status
lco_extend_integer(struct lco_isel_context *ctx, struct lco_index value,
                   unsigned bits, bool sign, struct lco_index *result,
                   char *error, size_t error_size)
{
   const uint32_t mask = BITFIELD_MASK(bits);
   if (lco_is_plain_constant(value)) {
      uint32_t low = value.value & mask;
      if (sign && (low & (1u << (bits - 1))))
         low |= ~mask;
      *result = lco_constant(low);
      return LCO_SUCCESS;
   }

   const bool scalar = lco_is_sgpr_value(value);
   *result = lco_temp(ctx->program, scalar ? LCO_REG_SGPR : LCO_REG_VGPR);
   struct lco_instr *instruction;
   if (scalar) {
      if (!sign)
         instruction = lco_build_s_and_imm_b32(&ctx->builder, *result, value, lco_constant(mask));
      else if (bits == 8)
         instruction = lco_build_s_sext_i32_i8(&ctx->builder, *result, value);
      else
         instruction = lco_build_s_sext_i32_i16(&ctx->builder, *result, value);
   } else {
      struct lco_index src;
      enum lco_status status = lco_prepare_vop_source(ctx, value, &src, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      if (!sign) {
         struct lco_index mask_src;
         status = lco_prepare_vop_source(ctx, lco_constant(mask), &mask_src, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         instruction = lco_build_v_and_b32(&ctx->builder, *result, src, mask_src);
      } else if (bits == 8) {
         instruction = lco_build_v_sext_i32_i8(&ctx->builder, *result, src);
      } else {
         instruction = lco_build_v_sext_i32_i16(&ctx->builder, *result, src);
      }
   }
   return instruction ? LCO_SUCCESS :
      lco_isel_error(error, error_size, lco_builder_failure(ctx), "failed to extend integer");
}

enum lco_status
lco_select_integer_conversion(struct lco_isel_context *ctx,
                              nir_alu_instr *alu, char *error,
                              size_t error_size)
{
   const bool sign_extend = alu->op == nir_op_i2i8 ||
                            alu->op == nir_op_i2i16 ||
                            alu->op == nir_op_i2i32 ||
                            alu->op == nir_op_i2i64;
   const bool zero_extend = alu->op == nir_op_u2u8 ||
                            alu->op == nir_op_u2u16 ||
                            alu->op == nir_op_u2u32 ||
                            alu->op == nir_op_u2u64;
   const unsigned components = alu->def.num_components;
   struct lco_isel_value source;
   if ((!sign_extend && !zero_extend) || !components ||
       components > LCO_ISEL_MAX_COMPONENTS ||
       (alu->def.bit_size != 8 && alu->def.bit_size != 16 &&
        alu->def.bit_size != 32 && alu->def.bit_size != 64) ||
       !lco_get_alu_src(ctx, &alu->src[0], components, &source) ||
       (source.bit_size != 8 && source.bit_size != 16 &&
        source.bit_size != 32 && source.bit_size != 64)) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "integer conversion requires 8/16/32/64-bit values");
   }

   if (alu->def.bit_size == 64) {
      /* Widen a 32-bit value to a 64-bit pair: zero extension pairs the
       * source with zero; sign extension pairs it with its own sign bit. */
      if (components != 1 || source.bit_size != 32 ||
          source.num_components != 1) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "64-bit integer conversion requires a scalar 32-bit source");
      }
      struct lco_index high;
      if (sign_extend) {
         struct lco_index src;
         enum lco_status status = lco_prepare_vop_source(
            ctx, source.components[0], &src, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         high = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_sra_b32(&ctx->builder, high, src,
                                  lco_constant(31))) {
            const enum lco_status builder_status =
               lco_builder_failure(ctx);
            return lco_isel_error(error, error_size, builder_status,
                                  "failed to build 64-bit sign extension");
         }
      } else {
         high = lco_constant(0);
      }
      const struct lco_index dest[2] = {lco_temp(ctx->program, LCO_REG_VGPR),
                                        lco_temp(ctx->program, LCO_REG_VGPR)};
      if (!lco_build_p_parallelcopy2(&ctx->builder, dest[0], dest[1],
                                     source.components[0], high)) {
         const enum lco_status builder_status =
            lco_builder_failure(ctx);
         return lco_isel_error(error, error_size, builder_status,
                               "failed to build 64-bit integer conversion");
      }
      const struct lco_isel_value result = {
         .num_components = 1,
         .bit_size = 64,
         .components = {dest[0], dest[1]},
      };
      if (!lco_set_ssa(ctx, &alu->def, result))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid 64-bit integer conversion SSA definition");
      return LCO_SUCCESS;
   }

   struct lco_isel_value result = {
      .num_components = components,
      .bit_size = alu->def.bit_size,
      .contiguity = source.contiguity,
   };
   if (alu->def.bit_size <= source.bit_size) {
      for (unsigned i = 0; i < components; ++i)
         result.components[i] = source.components[i];
   } else {
      result.contiguity = components == 1 ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED;
      for (unsigned i = 0; i < components; ++i) {
         enum lco_status status = lco_extend_integer(ctx, source.components[i], source.bit_size,
                                                     sign_extend, &result.components[i],
                                                     error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
   }

   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid integer conversion SSA definition");
   return LCO_SUCCESS;
}


static bool
lco_scalar_unary_supported(nir_op op)
{
   switch (op) {
   case nir_op_isign:
   case nir_op_iabs:
   case nir_op_bit_count:
   case nir_op_bitfield_reverse:
   case nir_op_uclz:
   case nir_op_ineg:
   case nir_op_inot:
      return true;
   default:
      return false;
   }
}


static struct lco_instr *
lco_build_scalar_unary(struct lco_isel_context *ctx, nir_op op,
                       struct lco_index dest, struct lco_index src)
{
   switch (op) {
   case nir_op_isign: {
      const struct lco_index lower = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_max_imm_i32(&ctx->builder, lower, src, lco_constant(-1)))
         return NULL;
      return lco_build_s_min_imm_i32(&ctx->builder, dest, lower, lco_constant(1));
   }
   case nir_op_iabs:
      return lco_build_s_abs_i32(&ctx->builder, dest, src);
   case nir_op_bit_count:
      return lco_build_s_bcnt_1_b32(&ctx->builder, dest, src);
   case nir_op_bitfield_reverse:
      return lco_build_s_bfrev_b32(&ctx->builder, dest, src);
   case nir_op_uclz:
      return lco_build_s_clz_b32(&ctx->builder, dest, src);
   case nir_op_ineg:
      return lco_build_s_ineg_i32(&ctx->builder, dest, src);
   case nir_op_inot:
      return lco_build_s_not_b32(&ctx->builder, dest, src);
   default:
      return NULL;
   }
}


static enum lco_status
lco_select_invert_bool(struct lco_isel_context *ctx, nir_alu_instr *alu,
                       char *error, size_t error_size)
{
   struct lco_isel_value source;
   if (alu->def.num_components != 1 || alu->def.bit_size != 1 ||
       !lco_get_alu_src(ctx, &alu->src[0], 1, &source)) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "boolean negation requires a scalar predicate");
   }
   const struct lco_index predicate = source.components[0];
   struct lco_instr *instruction = NULL;
   struct lco_index dest;
   if (predicate.reg_class == LCO_REG_LANE_MASK) {
      /* Keep the complement inside the execution domain of this use. */
      dest = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      instruction = lco_build_s_andn2_b32(&ctx->builder, dest,
                                          ctx->program->selection_exec, predicate);
   } else if (predicate.reg_class == LCO_REG_SGPR) {
      /* The SGPR boolean is 0xffffffff/0; a complemented xor flips it. */
      dest = lco_temp(ctx->program, LCO_REG_SGPR);
      instruction = lco_build_s_xor_imm_b32(&ctx->builder, dest, predicate,
                                            lco_constant(0xffffffff));
   } else if (predicate.reg_class == LCO_REG_SCC) {
      /* The SCC condition selects the opposite data boolean. */
      struct lco_index one, zero;
      enum lco_status status = lco_prepare_sop_source(
         ctx, lco_constant(0), &zero, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      status = lco_prepare_sop_source(ctx, lco_constant(1), &one, error,
                                      error_size);
      if (status != LCO_SUCCESS)
         return status;
      dest = lco_temp(ctx->program, LCO_REG_SGPR);
      instruction = lco_build_s_select_b32(&ctx->builder, dest, zero, one,
                                           predicate);
   } else if (predicate.reg_class == LCO_REG_VGPR) {
      dest = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      instruction = lco_build_v_cmp_eq_i32(&ctx->builder, dest, predicate, lco_constant(0));
   } else {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "boolean negation predicate class is not implemented");
   }
   if (!instruction) {
      const enum lco_status builder_status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, builder_status,
                            "failed to build boolean negation");
   }

   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 1,
      .components = {dest},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid boolean negation SSA definition");
   return LCO_SUCCESS;
}


enum lco_status
lco_select_unary_alu(struct lco_isel_context *ctx, nir_alu_instr *alu,
                     char *error, size_t error_size)
{
   if (alu->op == nir_op_inot && alu->def.bit_size == 1)
      return lco_select_invert_bool(ctx, alu, error, error_size);
   if (alu->op == nir_op_fisnormal || alu->op == nir_op_fisfinite)
      return lco_select_class_predicate(ctx, alu, error, error_size);

   const unsigned components = alu->def.num_components;
   struct lco_isel_value source;
   const bool f32_to_f16 = alu->op == nir_op_f2f16_rtz ||
                           alu->op == nir_op_f2f16_rtne ||
                           alu->op == nir_op_f2f16_rd ||
                           alu->op == nir_op_f2f16_ru ||
                           alu->op == nir_op_f2f16;
   const bool f16_to_f32 = alu->op == nir_op_f2f32;
   const unsigned source_bit_size = f16_to_f32 ? 16 : 32;
   const unsigned result_bit_size = f32_to_f16 ? 16 : 32;
   if (alu->def.bit_size == 64 || alu->op == nir_op_f2f32 ||
       alu->op == nir_op_f2i32 || alu->op == nir_op_f2u32 ||
       alu->op == nir_op_frexp_exp ||
       f32_to_f16) {
      struct lco_isel_value wide_source;
      if (!lco_get_alu_src(ctx, &alu->src[0], 1, &wide_source))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid unary ALU source");
      if (wide_source.bit_size == 64 && alu->def.bit_size == 64)
         return lco_select_wide_unary_alu(ctx, alu, &wide_source, error,
                                          error_size);
      if (wide_source.bit_size == 64 || alu->def.bit_size == 64)
         return lco_select_f64_conversion(ctx, alu, &wide_source, error,
                                          error_size);
   }
    /* A 32-bit integer produced from a 16-bit float (f2i32/f2u32 over an f16
     * value) has no single-instruction form on LG200: the only 16-bit float
     * carriers are the v_fcvt_f32_f16 / v_fcvt_f16_f32 converters and the f16
     * compares and packs.  Widen the f16 source to f32, then run the i32/u32
     * converter.  The NIR optimizers fold the pair back into f2i32(f16) again
     * (nir_opt_algebraic has no rule to keep them apart), so this has to be
     * selected here rather than rewritten earlier. */
   if ((alu->op == nir_op_f2i32 || alu->op == nir_op_f2u32) &&
       alu->def.bit_size == 32) {
      struct lco_isel_value narrow;
      if (!lco_get_alu_src(ctx, &alu->src[0], components, &narrow))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid narrow float conversion source");
      if (narrow.bit_size == 16) {
         struct lco_isel_value result = {
            .num_components = components,
            .bit_size = 32,
            .contiguity = components == 1 ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED,
         };
         for (unsigned i = 0; i < components; ++i) {
            struct lco_index half;
            enum lco_status status = lco_prepare_vop_source(
               ctx, narrow.components[i], &half, error, error_size);
            if (status != LCO_SUCCESS)
               return status;
            const struct lco_index wide = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_fcvt_f32_f16(&ctx->builder, wide, half))
               return lco_isel_error(error, error_size,
                                     lco_builder_failure(ctx),
                                     "failed to widen the half for conversion");
            struct lco_index wide_src;
            status = lco_prepare_vop_source(ctx, wide, &wide_src, error,
                                            error_size);
            if (status != LCO_SUCCESS)
               return status;
            const struct lco_index dest = lco_temp(ctx->program, LCO_REG_VGPR);
            const bool is_signed = alu->op == nir_op_f2i32;
            if (!(is_signed ? lco_build_v_fcvt_i32_f32(&ctx->builder, dest,
                                                       wide_src)
                            : lco_build_v_fcvt_u32_f32(&ctx->builder, dest,
                                                       wide_src)))
               return lco_isel_error(error, error_size,
                                     lco_builder_failure(ctx),
                                     "failed to convert the widened half");
            result.components[i] = dest;
         }
         if (!lco_set_ssa(ctx, &alu->def, result))
            return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                                  "invalid narrow float conversion SSA");
         return LCO_SUCCESS;
      }
   }
   if (!components || components > LCO_ISEL_MAX_COMPONENTS ||
       alu->def.bit_size != result_bit_size ||
       !lco_get_alu_src(ctx, &alu->src[0], components, &source) ||
       source.bit_size != source_bit_size) {
      /* Name the opcode and the widths: "is not implemented" alone cannot
       * distinguish a missing converter from a missing 16-bit path, and the
       * two need different work. */
      /* The source width is "?" when the source was never mapped: reading
       * source.bit_size then would print an uninitialised word. */
      return lco_isel_errorf(error, error_size, LCO_ERROR_UNSUPPORTED,
                             "unary ALU %s is not implemented for %u-bit "
                             "result from a %s-bit source (produced by %s)",
                             nir_op_infos[alu->op].name, alu->def.bit_size,
                             source.bit_size == 32   ? "32"
                             : source.bit_size == 64 ? "64"
                             : source.bit_size == 16 ? "16"
                             : source.bit_size == 8  ? "8"
                                                     : "?",
                             lco_nir_producer_name(ctx->impl, alu->src[0].src.ssa));
   }

   struct lco_isel_value result = {
      .num_components = components,
      .bit_size = result_bit_size,
      .contiguity = components == 1 ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED,
   };
   for (unsigned i = 0; i < components; ++i) {
      const bool use_scalar = lco_is_sgpr_value(source.components[i]) &&
                              lco_scalar_unary_supported(alu->op);
      struct lco_index src;
      if (use_scalar) {
         src = source.components[i];
      } else {
         struct lco_index input = source.components[i];
         if (source_bit_size == 32 && alu->op != nir_op_fneg &&
             alu->op != nir_op_fabs)
            input = lco_fold_fp32_source_sign(ctx, nir_get_scalar(
               alu->src[0].src.ssa, alu->src[0].swizzle[i]), input);
         enum lco_status status = lco_prepare_vop_source(
            ctx, input, &src, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }

      const struct lco_index dest = lco_temp(
         ctx->program, use_scalar ? LCO_REG_SGPR : LCO_REG_VGPR);
       /* find_lsb(x) = (x == 0) ? -1 : ctz(x).  v_ctz_u32 reports 32 for a zero
        * input, so one compare and one select turn it into the NIR
        * semantics. */
      if (alu->op == nir_op_find_lsb) {
         struct lco_index ctz_value = lco_temp(ctx->program, LCO_REG_VGPR);
         struct lco_index zero_mask = lco_temp(ctx->program, LCO_REG_LANE_MASK);
         if (!lco_build_v_ctz_u32(&ctx->builder, ctz_value, src) ||
             !lco_build_v_cmp_eq_u32(&ctx->builder, zero_mask, ctz_value,
                                     lco_constant(32)) ||
             !lco_build_v_select_b32(&ctx->builder, dest, lco_constant(-1),
                                     ctz_value, zero_mask))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to build find_lsb");
         result.components[i] = dest;
         continue;
      }
      struct lco_instr *instruction =
         use_scalar ? lco_build_scalar_unary(ctx, alu->op, dest, src) : NULL;
      if (use_scalar)
         goto selected;
      switch (alu->op) {
      case nir_op_fneg:
         instruction =
            lco_build_v_mov_b32(&ctx->builder, dest, lco_neg(src));
         break;
      case nir_op_fabs:
         instruction = lco_build_v_abs_f32(&ctx->builder, dest, src);
         break;
      case nir_op_iabs:
         instruction = lco_build_v_abs_i32(&ctx->builder, dest, src);
         break;
      case nir_op_isign:
         instruction = lco_build_v_med3_i32(&ctx->builder, dest, src,
                                           lco_constant(-1), lco_constant(1));
         break;
      case nir_op_bit_count:
         instruction = lco_build_v_bcnt1_u32(&ctx->builder, dest, src);
         break;
      case nir_op_bitfield_reverse:
         instruction = lco_build_v_bfrev_b32(&ctx->builder, dest, src);
         break;
      case nir_op_uclz:
         instruction = lco_build_v_clz_u32(&ctx->builder, dest, src);
         break;
      case nir_op_ineg:
         instruction = lco_build_v_ineg_i32(&ctx->builder, dest, src);
         break;
      case nir_op_inot:
         instruction = lco_build_v_not_b32(&ctx->builder, dest, src);
         break;
      case nir_op_frcp:
         instruction = lco_build_v_rcp_f32(&ctx->builder, dest, src);
         break;
      case nir_op_frsq:
         instruction = lco_build_v_rsq_f32(&ctx->builder, dest, src);
         break;
      case nir_op_fsqrt:
         instruction = lco_build_v_sqrt_f32(&ctx->builder, dest, src);
         break;
      case nir_op_flog2:
         instruction = lco_build_v_log2_f32(&ctx->builder, dest, src);
         break;
      case nir_op_fexp2:
         instruction = lco_build_v_exp2_f32(&ctx->builder, dest, src);
         break;
      case nir_op_frexp_sig:
         instruction = lco_build_v_frexp_mant_f32(&ctx->builder, dest, src);
         break;
      case nir_op_frexp_exp:
         instruction = lco_build_v_frexp_exp_i32_f32(&ctx->builder, dest, src);
         break;
      case nir_op_fceil:
         instruction = lco_build_v_ceil_f32(&ctx->builder, dest, src);
         break;
      case nir_op_ffloor:
         instruction = lco_build_v_floor_f32(&ctx->builder, dest, src);
         break;
      case nir_op_ffract:
         instruction = lco_build_v_fract_f32(&ctx->builder, dest, src);
         break;
      case nir_op_fround_even:
         instruction = lco_build_v_rndne_f32(&ctx->builder, dest, src);
         break;
      case nir_op_ftrunc:
         instruction = lco_build_v_trunc_f32(&ctx->builder, dest, src);
         break;
      case nir_op_fsin_normalized_2_pi:
      case nir_op_fcos_normalized_2_pi:
         instruction = alu->op == nir_op_fsin_normalized_2_pi
                          ? lco_build_v_sin_f32(&ctx->builder, dest, src)
                          : lco_build_v_cos_f32(&ctx->builder, dest, src);
         break;
      case nir_op_fsign: {
         const struct lco_index nonzero = lco_temp(ctx->program, LCO_REG_LANE_MASK);
         const struct lco_index signed_one = lco_temp(ctx->program, LCO_REG_VGPR);
         const struct lco_index zero = lco_constant(0);
         const struct lco_index one = lco_constant(0x3f800000);
         /* Ordered inequality excludes both zeros and NaNs, as did the
          * two ordered comparisons in the generic lowering. */
         if (lco_build_v_cmp_lg_f32(&ctx->builder, nonzero, src, zero) &&
             lco_build_v_copysign_f32(&ctx->builder, signed_one, one, src))
            instruction = lco_build_v_select_b32(&ctx->builder, dest,
                                                 signed_one, zero, nonzero);
         break;
      }
      case nir_op_i2f32:
         instruction = lco_build_v_fcvt_f32_i32(&ctx->builder, dest, src);
         break;
      case nir_op_u2f32:
         instruction = lco_build_v_fcvt_f32_u32(&ctx->builder, dest, src);
         break;
      case nir_op_f2i32:
         instruction = lco_build_v_fcvt_i32_f32(&ctx->builder, dest, src);
         break;
      case nir_op_f2u32:
         instruction = lco_build_v_fcvt_u32_f32(&ctx->builder, dest, src);
         break;
      case nir_op_f2f16:
      case nir_op_f2f16_rtne:
      case nir_op_f2f16_rtz:
         if (alu->op == nir_op_f2f16_rtz ||
             (alu->op == nir_op_f2f16 &&
              nir_is_rounding_mode_rtz(ctx->nir->info.float_controls_execution_mode, 16))) {
            /* v_pack_f16rtz_f32 places the first half in the low 16 bits. */
            instruction = lco_build_v_pack_f16rtz_f32(&ctx->builder, dest, src,
                                                       lco_constant(0));
         } else {
            instruction = lco_build_v_fcvt_f16_f32(&ctx->builder, dest, src);
         }
         break;
      case nir_op_f2f16_rd:
      case nir_op_f2f16_ru:
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "directed f16 conversion requires NIR lowering");
      case nir_op_f2f32:
         instruction = lco_build_v_fcvt_f32_f16(&ctx->builder, dest, src);
         break;
      default:
         break;
      }
selected:
      if (!instruction) {
         const enum lco_status builder_status =
            lco_builder_failure(ctx);
         return lco_isel_error(error, error_size, builder_status,
                               "failed to build unary ALU instruction");
      }
      result.components[i] = dest;
   }

   if (!lco_set_ssa(ctx, &alu->def, result)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid unary ALU SSA definition");
   }
   return LCO_SUCCESS;
}


/* Select saturation and clamps expressed as nested min/max operations. */
enum lco_status
lco_try_select_clamp(struct lco_isel_context *ctx, nir_alu_instr *alu,
                     bool *matched, char *error, size_t error_size)
{
   *matched = false;
   if (alu->def.num_components != 1 || alu->def.bit_size != 32)
      return LCO_SUCCESS;
   const bool outer_is_min = alu->op == nir_op_fmin ||
                             alu->op == nir_op_imin || alu->op == nir_op_umin;
   const bool fp = alu->op == nir_op_fmin || alu->op == nir_op_fmax;
   const bool signed_int = alu->op == nir_op_imin || alu->op == nir_op_imax;
   if (alu->op == nir_op_fmin) {
      enum lco_status status = select_modified_fp32(ctx, alu, matched, error, error_size);
      if (status != LCO_SUCCESS || *matched)
         return status;
   }
   const nir_op inner_op = fp ? (outer_is_min ? nir_op_fmax : nir_op_fmin) :
      signed_int ? (outer_is_min ? nir_op_imax : nir_op_imin) :
                   (outer_is_min ? nir_op_umax : nir_op_umin);
   /* Ordered constant bounds let a median implement the numeric portion
    * of either min/max nesting. The inner bound is the answer for NaN. */
   for (unsigned inner_side = 0; inner_side < 2; ++inner_side) {
      nir_alu_instr *inner =
         nir_def_as_alu_or_null(alu->src[inner_side].src.ssa);
      if (!inner || inner->op != inner_op ||
          inner->def.num_components != 1 || inner->def.bit_size != 32 ||
          inner->src[0].src.ssa == NULL || inner->src[1].src.ssa == NULL)
         continue;
      /* Soundness: min(max(A, B), C) is the clamp only while the bound that
       * ends up under C really is below it.  A two-element conditional swap has
       * the same shape with the operands the other way round: for
       * x = [4, 3, 2, 1] the second swap makes min(max(x0, x1), x2) = 2, but
       * v_med3_f32(x0, x1, x2) is 3.  Require a constant proof that A <= C or
       * B <= C; a clamp with dynamic bounds keeps the fmin/fmax pair, which is
       * always the expression the shader wrote. */
      const nir_alu_src *outer = &alu->src[1 - inner_side];
      if (outer->src.ssa == NULL)
         continue;
      const nir_scalar c_scalar =
         nir_get_scalar(outer->src.ssa, outer->swizzle[0]);
      if (!nir_scalar_is_const(c_scalar))
         continue;
      const double c_value = fp ? nir_scalar_as_float(c_scalar) :
         signed_int ? (double)nir_scalar_as_int(c_scalar) : (double)nir_scalar_as_uint(c_scalar);
      if (isnan(c_value))
         continue;
      /* The inner operand that the outer op turns into a bound has to be a
       * constant too, and it has to be on the correct side of the outer one:
       *
       *   fmin(fmax(x, lo), hi)  is clamp(x, lo, hi)  only when lo <= hi
       *   fmax(fmin(x, hi), lo)  is clamp(x, lo, hi)  only when hi >= lo
       *
       * The reversed pairs are not clamps at all: max(min(x, lo), hi) with
       * lo < hi is the constant hi, and merging it into a median returns the
       * inner bound instead.  The direction has to follow the outer op. */
      int bound_side = -1;
      for (unsigned side = 0; side < 2 && bound_side < 0; ++side) {
         const nir_alu_src *na = &inner->src[side];
         if (na->src.ssa == NULL)
            continue;
         const nir_scalar bound =
            nir_get_scalar(na->src.ssa, na->swizzle[0]);
         if (!nir_scalar_is_const(bound))
            continue;
         const double bound_value = fp ? nir_scalar_as_float(bound) :
            signed_int ? (double)nir_scalar_as_int(bound) : (double)nir_scalar_as_uint(bound);
         if (isnan(bound_value))
            continue;
         const bool ordered = outer_is_min ? bound_value <= c_value
                                           : c_value <= bound_value;
         if (ordered)
            bound_side = (int)side;
      }
      if (bound_side < 0)
         continue;
      struct lco_isel_value v0, v1, v2;
      if (!lco_get_alu_src(ctx, &inner->src[0], 1, &v0) ||
          !lco_get_alu_src(ctx, &inner->src[1], 1, &v1) ||
          !lco_get_alu_src(ctx, &alu->src[1 - inner_side], 1, &v2))
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "clamp pattern sources unavailable");
      const struct lco_index src[3] = {
         v0.components[0], v1.components[0], v2.components[0],
      };
      /* Preserve scalar integer clamps so uniform consumers stay scalar. */
      if (!fp && lco_is_uniform_value(src[1 - bound_side]))
         continue;
      /* v_med3_f32 is a VOP3 form: the packer requires an 8-bit VGPR
       * destination and three VOP selectors (VGPR or the verified inline
       * constants).  A clamp bound can arrive as an SGPR or a non-inline
       * constant - fixed-function lit/normal shaders clamp against uniform and
       * immediate bounds - so materialize every operand through the VOP-source
       * move first. */
      struct lco_index vop[3];
      for (unsigned k = 0; k < 3; ++k) {
         const enum lco_status prep = lco_prepare_vop_source(
            ctx, src[k], &vop[k], error, error_size);
         if (prep != LCO_SUCCESS)
            return prep;
      }
      const struct lco_index result = lco_temp(ctx->program, LCO_REG_VGPR);
      const nir_scalar inner_bound =
         nir_scalar_chase_alu_src(nir_get_scalar(&inner->def, 0), bound_side);
      const bool saturate = fp && outer_is_min && c_value == 1.0 &&
                            nir_scalar_as_uint(inner_bound) == 0 &&
                            !nir_is_denorm_preserve(ctx->nir->info.float_controls_execution_mode, 32);
      if (!fp) {
         struct lco_instr *median = signed_int
            ? lco_build_v_med3_i32(&ctx->builder, result, vop[0], vop[1], vop[2])
            : lco_build_v_med3_u32(&ctx->builder, result, vop[0], vop[1], vop[2]);
         if (!median)
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to build an integer clamp median");
      } else if (saturate) {
         /* v_add.f32 with clmp1 also maps either sign of NaN to +0.
          * Adding +0 preserves finite values and gives +0 for -0. */
         struct lco_instr *add = lco_build_v_add_f32(
            &ctx->builder, result, vop[1 - bound_side], lco_constant(0));
         if (!add)
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to build native saturation");
         add->clamp_result = true;
      } else {
         const nir_scalar value =
            nir_scalar_chase_alu_src(nir_get_scalar(&inner->def, 0), 1 - bound_side);
         const bool numeric = lco_scalar_is_nan_free(value, 6);
         const struct lco_index median =
            numeric ? result : lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_med3_f32(&ctx->builder, median, vop[0], vop[1], vop[2]))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to build a clamp median");
         if (!numeric) {
            const struct lco_index nan = lco_temp(ctx->program, LCO_REG_LANE_MASK);
            if (!lco_build_v_cmp_neq_f32(&ctx->builder, nan, median, median) ||
                !lco_build_v_select_b32(&ctx->builder, result, vop[bound_side], median, nan))
               return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                     "failed to build a NaN-safe clamp");
         }
      }
      struct lco_isel_value result_value = {
         .num_components = 1,
         .bit_size = 32,
      };
      result_value.components[0] = result;
      if (!lco_set_ssa(ctx, &alu->def, result_value))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid clamp median SSA");
      *matched = true;
      return LCO_SUCCESS;
   }
   return LCO_SUCCESS;
}

/* NIR permits either rounding for weak FMA. Use one target-wide choice so
 * precise weak FMA is consistent across stages. Splitting introduces a live
 * VGPR, so require a measured win on the chain with no issue-cost increase. */
static bool
lco_prefer_split_weak_fma(void)
{
   const struct lco_opcode_info *fma = &lco_opcode_infos[LCO_OPCODE_V_FMA_F32];
   const struct lco_opcode_info *mul = &lco_opcode_infos[LCO_OPCODE_V_MUL_F32];
   const struct lco_opcode_info *add = &lco_opcode_infos[LCO_OPCODE_V_ADD_F32];
   return fma->cost_kind == LCO_SCHEDULE_COST_CHAIN &&
          mul->cost_kind == LCO_SCHEDULE_COST_CHAIN &&
          add->cost_kind == LCO_SCHEDULE_COST_CHAIN &&
          mul->latency_ticks + add->latency_ticks < fma->latency_ticks &&
          mul->issue_ticks + add->issue_ticks <= fma->issue_ticks;
}

enum lco_status
lco_select_ternary_alu(struct lco_isel_context *ctx, nir_alu_instr *alu,
                       char *error, size_t error_size)
{
   if (alu->op == nir_op_ffma) {
      bool matched;
      enum lco_status status =
         lco_try_select_mac(ctx, alu, &matched, error, error_size);
      if (status != LCO_SUCCESS || matched)
         return status;
   }
   if (alu->op == nir_op_sdot_4x8_iadd || alu->op == nir_op_udot_4x8_uadd ||
       alu->op == nir_op_sudot_4x8_iadd) {
      bool matched;
      enum lco_status status =
         lco_try_select_dp4a(ctx, alu, &matched, error, error_size);
      if (status != LCO_SUCCESS || matched)
         return status;
   }

   if (alu->def.bit_size == 64)
      return lco_select_wide_ternary_alu(ctx, alu, error, error_size);

   const unsigned components = alu->def.num_components;
   struct lco_isel_value sources[3];
   if (!components || components > LCO_ISEL_MAX_COMPONENTS ||
       alu->def.bit_size != 32)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "ternary ALU requires 1-4 component 32-bit values");
   for (unsigned i = 0; i < 3; ++i) {
      if (!lco_get_alu_src(ctx, &alu->src[i], components, &sources[i]) ||
          sources[i].bit_size != 32)
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "ternary ALU source is not a 32-bit value");
   }

   struct lco_isel_value result = {
      .num_components = components,
      .bit_size = 32,
      .contiguity = components == 1 ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED,
   };
   for (unsigned i = 0; i < components; ++i) {
      const uint32_t offset =
         sources[1].components[i].kind == LCO_INDEX_CONSTANT
            ? sources[1].components[i].value & 31
            : 0;
      const uint32_t width =
         sources[2].components[i].kind == LCO_INDEX_CONSTANT
            ? sources[2].components[i].value & 31
            : 0;
      const bool use_scalar_bfe =
         (alu->op == nir_op_ibfe || alu->op == nir_op_ubfe) &&
         lco_is_uniform_value(sources[0].components[i]) &&
         sources[1].components[i].kind == LCO_INDEX_CONSTANT &&
         sources[2].components[i].kind == LCO_INDEX_CONSTANT && width > 0 &&
         offset + width <= 32;
      struct lco_index src[3];
      for (unsigned s = 0; s < 3; ++s) {
         struct lco_index value = sources[s].components[i];
         if (use_scalar_bfe && s == 1)
            value = lco_constant(offset);
         else if (use_scalar_bfe && s == 2)
            value = lco_constant(width);
         else if (alu->op == nir_op_ffma || alu->op == nir_op_ffma_weak)
            value = lco_fold_fp32_source_sign(ctx, nir_get_scalar(
               alu->src[s].src.ssa, alu->src[s].swizzle[i]), value);
         enum lco_status status =
            use_scalar_bfe
               ? lco_prepare_sop_source(ctx, value, &src[s], error,
                                        error_size)
               : lco_prepare_vop_source(ctx, value, &src[s], error,
                                        error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
      result.components[i] = lco_temp(
         ctx->program, use_scalar_bfe ? LCO_REG_SGPR : LCO_REG_VGPR);
      struct lco_instr *instruction =
         use_scalar_bfe
            ? (alu->op == nir_op_ibfe
                  ? lco_build_s_bfe_i32(&ctx->builder, result.components[i],
                                        src[0], src[1], src[2])
                  : lco_build_s_bfe_u32(&ctx->builder, result.components[i],
                                        src[0], src[1], src[2]))
            : NULL;
      if (use_scalar_bfe)
         goto selected;
      switch (alu->op) {
      case nir_op_ffma_weak:
         if (lco_prefer_split_weak_fma()) {
            const struct lco_index product = lco_temp(ctx->program, LCO_REG_VGPR);
            if (lco_build_v_mul_f32(&ctx->builder, product, src[0], src[1]))
               instruction = lco_build_v_add_f32(&ctx->builder, result.components[i],
                                                 product, src[2]);
            break;
         }
         FALLTHROUGH;
      case nir_op_ffma:
         instruction = lco_build_v_fma_f32(
            &ctx->builder, result.components[i], src[0], src[1], src[2]);
         break;
      case nir_op_imad:
         instruction = lco_build_v_mad_i32(
            &ctx->builder, result.components[i], src[0], src[1], src[2]);
         break;
      case nir_op_umad24:
         instruction = lco_build_v_mad24_u32(
            &ctx->builder, result.components[i], src[0], src[1], src[2]);
         break;
      case nir_op_ibfe:
         instruction = lco_build_v_bfe_i32(
            &ctx->builder, result.components[i], src[0], src[1], src[2]);
         break;
      case nir_op_ubfe:
         instruction = lco_build_v_bfe_u32(
            &ctx->builder, result.components[i], src[0], src[1], src[2]);
         break;
      case nir_op_bfi:
          /* The v_bfi_b32 machine row encodes the three operand slots but
           * leaves the operation provisional.  The hardware computes NIR's
           * bitfield_select(mask, insert, base) and does NOT slide insert up
           * to the mask's lowest set bit the way nir_op_bfi requires, so a
           * direct mapping silently drops the shift whenever the field does
           * not start at bit 0.  The bitfield_insert lowering supplies an
           * already-shifted insert through nir_op_bitfield_select; a raw bfi
           * node reaching selection would be miscompiled, so fail closed
           * rather than emit it. */
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "bfi needs the aligned bitfield-select form");
      case nir_op_bitfield_select:
         /* v_bfi_b32 computes (src0 & src1) | (~src0 & src2). */
         instruction = lco_build_v_bfi_b32(
            &ctx->builder, result.components[i], src[0], src[1], src[2]);
         break;
      default:
         break;
      }
selected:
      if (!instruction)
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build ternary ALU instruction");
   }

   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid ffma SSA definition");
   return LCO_SUCCESS;
}


/* unpack_unorm_4x8: four unorm8 lanes out of one packed word.  DXVK's
 * Direct3D 9 fixed-function vertex shader needs it for the packed attribute
 * formats (D3DDECLTYPE_UBYTE4N and friends). */
enum lco_status
lco_select_unpack_unorm_4x8(struct lco_isel_context *ctx, nir_alu_instr *alu,
                            char *error, size_t error_size)
{
   if (alu->def.num_components != 4 || alu->def.bit_size != 32) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "unpack_unorm_4x8 requires a float32 vec4 result");
   }
   struct lco_isel_value source;
   if (!lco_get_alu_src(ctx, &alu->src[0], 1, &source) ||
       source.num_components != 1 || source.bit_size != 32) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "unpack_unorm_4x8 requires a 32-bit packed source");
   }

   struct lco_index packed;
   enum lco_status status = lco_prepare_vop_source(
      ctx, source.components[0], &packed, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   const struct lco_index scale = lco_constant(0x3b808081u); /* 1 / 255 */
   struct lco_index converted[4];
   for (unsigned i = 0; i < 4; ++i) {
      const struct lco_index byte = lco_temp(ctx->program, LCO_REG_VGPR);
      const struct lco_index widened = lco_temp(ctx->program, LCO_REG_VGPR);
      converted[i] = lco_temp(ctx->program, LCO_REG_VGPR);
      bool built = lco_build_v_bfe_u32(&ctx->builder, byte, packed,
                                        lco_constant(8u * i), lco_constant(8)) &&
                   lco_build_v_fcvt_f32_u32(&ctx->builder, widened, byte) &&
                   lco_build_v_mul_imm_f32(&ctx->builder, converted[i], widened, scale);
      if (!built) {
         const enum lco_status builder_status =
            lco_builder_failure(ctx);
         return lco_isel_error(error, error_size, builder_status,
                               "failed to unpack a unorm8 lane");
      }
   }

   const struct lco_isel_value result = {
      .num_components = 4,
      .bit_size = 32,
      .contiguity = LCO_ISEL_CONTIGUITY_SCATTERED,
      .components = {converted[0], converted[1], converted[2], converted[3]},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid unpack_unorm_4x8 SSA definition");
   return LCO_SUCCESS;
}


enum lco_status
lco_select_pack_2x16(struct lco_isel_context *ctx, nir_alu_instr *alu,
                     char *error, size_t error_size)
{
   struct lco_isel_value source;
   const bool raw_16 = alu->op == nir_op_pack_32_2x16;
   if (alu->def.num_components != 1 || alu->def.bit_size != 32 ||
       !lco_get_alu_src(ctx, &alu->src[0], 2, &source) ||
       source.bit_size != (raw_16 ? 16 : 32)) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            raw_16
                               ? "raw 2x16 pack requires a 16-bit vec2 source"
                               : "2x16 pack requires a 32-bit vec2 source");
   }

   if (raw_16) {
      for (unsigned i = 0; i < 2; i++) {
         if (lco_is_plain_constant(source.components[i])) {
            source.components[i] =
               lco_constant(source.components[i].value & 0xffff);
            continue;
         }

         struct lco_index src;
         enum lco_status status = lco_prepare_vop_immediate_source(
            ctx, source.components[i], &src, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         source.components[i] = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_and_imm_b32(&ctx->builder, source.components[i], src,
                                      lco_constant(0xffff))) {
            const enum lco_status builder_status =
               lco_builder_failure(ctx);
            return lco_isel_error(error, error_size, builder_status,
                                  "failed to mask a raw 16-bit pack source");
         }
      }
   }

   const bool use_immediate =
      lco_is_vop_source(source.components[0]) &&
      lco_is_plain_constant(source.components[1]);
   struct lco_index src[2];
   enum lco_status status =
      use_immediate
         ? lco_prepare_vop_immediate_source(ctx, source.components[0], &src[0],
                                            error, error_size)
         : lco_prepare_vop_source(ctx, source.components[0], &src[0], error,
                                  error_size);
   if (status != LCO_SUCCESS)
      return status;
   src[1] = source.components[1];
   if (!use_immediate) {
      status = lco_prepare_vop_source(ctx, src[1], &src[1], error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }

   const struct lco_index dest = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_instr *instruction;
   if (use_immediate) {
      instruction = alu->op == nir_op_pack_sint_2x16
                       ? lco_build_v_pack_imm_i16_i32(
                            &ctx->builder, dest, src[0], src[1])
                       : lco_build_v_pack_imm_u16_u32(
                            &ctx->builder, dest, src[0], src[1]);
   } else {
      instruction = alu->op == nir_op_pack_sint_2x16
                       ? lco_build_v_pack_i16_i32(&ctx->builder, dest, src[0],
                                                  src[1])
                       : lco_build_v_pack_u16_u32(&ctx->builder, dest, src[0],
                                                  src[1]);
   }
   if (!instruction) {
      const enum lco_status status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, status,
                            "failed to build 2x16 pack instruction");
   }

   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 32,
      .components = {dest},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid 2x16 pack SSA definition");
   return LCO_SUCCESS;
}

enum lco_status
lco_select_pack_unorm_4x8(struct lco_isel_context *ctx, nir_alu_instr *alu,
                          char *error, size_t error_size)
{
   struct lco_isel_value source;
   if (alu->def.num_components != 1 || alu->def.bit_size != 32 ||
       !lco_get_alu_src(ctx, &alu->src[0], 4, &source) || source.bit_size != 32)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "pack_unorm_4x8 requires four f32 lanes");

   const struct lco_index zero = lco_constant(0);
   const struct lco_index scale = lco_constant(0x437f0000); /* 255.0f */
   struct lco_index word = zero;
   for (unsigned i = 0; i < 4; ++i) {
      struct lco_index src;
      enum lco_status status = lco_prepare_vop_source(
         ctx, source.components[i], &src, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_index clamped = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_instr *sat = lco_build_v_add_f32(&ctx->builder, clamped, src, zero);
      if (!sat)
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to clamp a normalized byte");
      sat->clamp_result = true;

      /* The insert converts by truncating, so round the scaled value first. */
      const struct lco_index scaled = lco_temp(ctx->program, LCO_REG_VGPR);
      const struct lco_index rounded = lco_temp(ctx->program, LCO_REG_VGPR);
      const struct lco_index packed = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_mul_imm_f32(&ctx->builder, scaled, clamped, scale) ||
          !lco_build_v_rndne_f32(&ctx->builder, rounded, scaled) ||
          !lco_build_v_pack_u8_f32(&ctx->builder, packed, rounded,
                                   lco_constant(i), word))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to pack a normalized byte");
      word = packed;
   }

   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 32,
      .components = {word},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid pack_unorm_4x8 SSA definition");
   return LCO_SUCCESS;
}

/* The hardware pack instructions saturate. Mask the inputs to preserve
 * the low bits of arbitrary values, including signed normalized lanes. */
enum lco_status
lco_select_pack_uvec_to_uint(struct lco_isel_context *ctx, nir_alu_instr *alu,
                             char *error, size_t error_size)
{
   const bool wide = alu->op == nir_op_pack_uvec4_to_uint;
   const unsigned lanes = wide ? 4u : 2u;
   const uint32_t lane_mask = wide ? 0xffu : 0xffffu;

   if (alu->def.num_components != 1 || alu->def.bit_size != 32) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "pack_uvec concatenation requires a 32-bit word");
   }

   struct lco_isel_value source;
   if (!lco_get_alu_src(ctx, &alu->src[0], lanes, &source) ||
       source.bit_size != 32) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "pack_uvec concatenation requires 32-bit lanes");
   }

   struct lco_index masked[4];
   for (unsigned i = 0; i < lanes; ++i) {
      const struct lco_index value = source.components[i];
      /* The three byte inserts overwrite all high bits of the seed. */
      if (wide && i == 0) {
         enum lco_status status = lco_prepare_vop_source(
            ctx, value, &masked[i], error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         continue;
      }
      if (lco_is_plain_constant(value)) {
         enum lco_status status = lco_prepare_vop_source(
            ctx, lco_constant(value.value & lane_mask), &masked[i],
            error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         continue;
      }

      struct lco_index lane;
      enum lco_status status = lco_prepare_vop_immediate_source(
         ctx, value, &lane, error, error_size);
      if (status != LCO_SUCCESS)
         return status;

      masked[i] = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_and_imm_b32(&ctx->builder, masked[i], lane,
                                   lco_constant(lane_mask)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to mask a pack_uvec lane");
   }

   struct lco_index word = masked[0];
   if (wide) {
      for (unsigned i = 1; i < lanes; ++i) {
         const struct lco_index packed = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_pack_u8_u32(&ctx->builder, packed, masked[i],
                                     lco_constant(i), word))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to insert a masked byte");
         word = packed;
      }
   } else {
      word = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_pack_u16_u32(&ctx->builder, word, masked[0], masked[1]))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to pack two masked halfwords");
   }

   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 32,
      .components = {word},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid pack_uvec SSA definition");
   return LCO_SUCCESS;
}


enum lco_status
lco_select_unpack_half_2x16(struct lco_isel_context *ctx,
                            nir_alu_instr *alu, char *error,
                            size_t error_size)
{
   if (alu->def.num_components != 2 || alu->def.bit_size != 32) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "unpack_half_2x16 requires a float32 vec2 result");
   }
   struct lco_isel_value source;
   if (!lco_get_alu_src(ctx, &alu->src[0], 1, &source) ||
       source.num_components != 1 || source.bit_size != 32) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "unpack_half_2x16 requires a 32-bit packed source");
   }

   struct lco_index packed;
   enum lco_status status = lco_prepare_vop_source(
      ctx, source.components[0], &packed, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   const struct lco_index lo = lco_temp(ctx->program, LCO_REG_VGPR);
   const struct lco_index hi = lco_temp(ctx->program, LCO_REG_VGPR);
    /* The high half is extracted with the scalar-immediate BFE form
     * ((src >> 16) & 0xffff).  v_srlrev_imm_b32 produced a zero high half on
     * hardware while the low half was exact, so BFE is the instruction for this
     * extraction. */
   if (!lco_build_v_and_imm_b32(&ctx->builder, lo, packed,
                                lco_constant(0xffff)) ||
       !lco_build_v_bfe_u32(&ctx->builder, hi, packed, lco_constant(16),
                            lco_constant(16))) {
      const enum lco_status builder_status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, builder_status,
                            "failed to split the packed half word");
   }

   const struct lco_index halves[2] = {lo, hi};
   struct lco_index converted[2];
   for (unsigned i = 0; i < 2; ++i) {
      converted[i] = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_fcvt_f32_f16(&ctx->builder, converted[i], halves[i])) {
         const enum lco_status builder_status =
            lco_builder_failure(ctx);
         return lco_isel_error(error, error_size, builder_status,
                               "failed to widen a packed half component");
      }
   }

   const struct lco_isel_value result = {
      .num_components = 2,
      .bit_size = 32,
      .contiguity = LCO_ISEL_CONTIGUITY_SCATTERED,
      .components = {converted[0], converted[1]},
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid unpack_half_2x16 SSA definition");
   return LCO_SUCCESS;
}


enum lco_status
lco_select_bool_to_1(struct lco_isel_context *ctx, nir_alu_instr *alu,
                     char *error, size_t error_size)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 1) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "narrow boolean conversion requires a scalar predicate");
   }
   struct lco_isel_value source;
   if (!lco_get_alu_src(ctx, &alu->src[0], 1, &source) ||
       source.num_components != 1 || source.bit_size != 32) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "narrow boolean conversion requires a 32-bit value");
   }
   const struct lco_index value = source.components[0];
   if ((value.kind != LCO_INDEX_TEMP && value.kind != LCO_INDEX_FIXED) ||
       (value.reg_class != LCO_REG_SGPR && value.reg_class != LCO_REG_VGPR &&
        value.reg_class != LCO_REG_LANE_MASK)) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "narrow boolean conversion source class is not supported");
   }
   struct lco_index result;
   if (value.reg_class == LCO_REG_SGPR) {
      /* A uniform boolean stays in the scalar domain (0xffffffff/0):
       * comparing the source against zero yields the SCC condition, and
       * s_select materializes the data boolean.  Keeping uniform booleans
       * scalar lets branch conditions fold to SCC without touching the
       * p0-only mask read of s_mov_b32. */
      struct lco_index zero, one;
      enum lco_status status = lco_prepare_sop_source(
         ctx, lco_constant(0), &zero, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      status = lco_prepare_sop_source(ctx, lco_constant(UINT32_MAX),
                                      &one, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
       /* The scalar compare writes SCC; the SGPR-boolean s_select form is not
        * usable, so consume the physical SCC register immediately.  Constants
        * are hoisted before the compare. */
      const struct lco_index condition =
         lco_temp(ctx->program, LCO_REG_SCC);
      if (!lco_build_s_cmp_ne_i32(&ctx->builder, condition, value, zero))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to narrow a uniform boolean");
      result = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_select_b32(&ctx->builder, result, one, zero,
                                  lco_scc()))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to narrow a uniform boolean");
   } else {
      result = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      if (!lco_build_v_cmp_lg_i32(&ctx->builder, result, value,
                                  lco_constant(0)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to narrow a lane boolean");
   }
   const struct lco_isel_value converted = {
      .num_components = 1,
      .bit_size = 1,
      .components = {result},
   };
   if (!lco_set_ssa(ctx, &alu->def, converted))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid narrow boolean SSA definition");
   return LCO_SUCCESS;
}


/* b2f16 is b2f32's sibling: the fp16 bit patterns are 0x3c00 for 1.0h and 0
 * for 0.0h, so no float conversion is involved - the pattern is selected
 * directly, exactly as lco_select_bool_to_32 selects 0x3f800000. */
enum lco_status
lco_select_bool_to_16(struct lco_isel_context *ctx, nir_alu_instr *alu,
                      char *error, size_t error_size)
{
   const unsigned components = alu->def.num_components;
   struct lco_isel_value condition;
   if (!components || components > LCO_ISEL_MAX_COMPONENTS ||
       alu->def.bit_size != 16 ||
       !lco_get_alu_src(ctx, &alu->src[0], components, &condition) ||
       condition.bit_size != 1)
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "16-bit boolean conversion requires a 1-bit predicate");

   struct lco_isel_value result = {
      .num_components = components,
      .bit_size = 16,
      .contiguity = components == 1 ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED,
   };
   for (unsigned i = 0; i < components; ++i) {
      const struct lco_index predicate = condition.components[i];
      const bool scalar = predicate.reg_class == LCO_REG_SGPR ||
                          predicate.reg_class == LCO_REG_SCC;
      const struct lco_index half_one = lco_constant(UINT32_C(0x3c00));
      const struct lco_index zero = lco_constant(0);
      struct lco_index one;
      enum lco_status status = scalar
         ? lco_prepare_sop_source(ctx, half_one, &one, error, error_size)
         : lco_prepare_vop_source(ctx, half_one, &one, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      struct lco_index predicate_mask = predicate;
      if (!scalar && predicate.reg_class == LCO_REG_VGPR) {
         /* A data-domain boolean must be normalized to a lane mask before it
          * can select between VGPR values. */
         status = lco_bool_to_lane_mask(ctx, predicate, &predicate_mask,
                                        error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
      const struct lco_index dest = lco_temp(ctx->program, scalar ? LCO_REG_SGPR :
                                                                  LCO_REG_VGPR);
      struct lco_instr *select = scalar
         ? lco_build_s_select_b32(&ctx->builder, dest, one, zero, predicate)
         : lco_build_v_select_b32(&ctx->builder, dest, one, zero, predicate_mask);
      if (!select)
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build boolean conversion selection");
      result.components[i] = dest;
   }

   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid b2f16 SSA definition");
   return LCO_SUCCESS;
}

enum lco_status
lco_select_bool_to_f64(struct lco_isel_context *ctx, nir_alu_instr *alu,
                       char *error, size_t error_size)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 64)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "b2f64 requires a single 64-bit result");

   struct lco_isel_value condition;
   if (!lco_get_alu_src(ctx, &alu->src[0], 1, &condition) ||
       condition.bit_size != 1)
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "b2f64 requires a 1-bit predicate");

   const struct lco_index predicate = condition.components[0];
   if ((predicate.kind != LCO_INDEX_TEMP &&
        predicate.kind != LCO_INDEX_FIXED) ||
       (predicate.reg_class != LCO_REG_LANE_MASK &&
        predicate.reg_class != LCO_REG_SGPR &&
        predicate.reg_class != LCO_REG_SCC &&
        predicate.reg_class != LCO_REG_VGPR))
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "b2f64 predicate is not a scalar or lane mask");

   const struct lco_index zero = lco_constant(0);
   const struct lco_index one = lco_constant(UINT32_C(0x3ff00000));
   const bool scalar = predicate.reg_class == LCO_REG_SGPR ||
                       predicate.reg_class == LCO_REG_SCC;
   const struct lco_index high = lco_temp(ctx->program, scalar ? LCO_REG_SGPR :
                                                               LCO_REG_VGPR);
   struct lco_index materialized;
   enum lco_status status = scalar
      ? lco_prepare_sop_source(ctx, one, &materialized, error, error_size)
      : lco_prepare_vop_source(ctx, one, &materialized, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   struct lco_index mask = predicate;
   if (predicate.reg_class == LCO_REG_VGPR) {
      status = lco_bool_to_lane_mask(ctx, predicate, &mask, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }
   struct lco_instr *select = scalar
      ? lco_build_s_select_b32(&ctx->builder, high, materialized, zero, mask)
      : lco_build_v_select_b32(&ctx->builder, high, materialized, zero, mask);
   if (!select)
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to select the high word of b2f64");

   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 64,
      .components = { zero, high },
   };
   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid b2f64 SSA definition");
   return LCO_SUCCESS;
}


enum lco_status
lco_select_bool_to_32(struct lco_isel_context *ctx, nir_alu_instr *alu,
                      char *error, size_t error_size)
{
   const unsigned components = alu->def.num_components;
   struct lco_isel_value condition;
   if (!components || components > LCO_ISEL_MAX_COMPONENTS ||
       alu->def.bit_size != 32 ||
       !lco_get_alu_src(ctx, &alu->src[0], components, &condition) ||
       condition.bit_size != 1)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "32-bit boolean conversion requires a 1-bit predicate");

   /* A boolean the selector already reduced to a 0/1 value is that value:
    * extracting the bit (s_bfe) cost one instruction and the conversion would
    * spend a select to redo it. */
   if ((alu->op == nir_op_b2i32 || alu->op == nir_op_b2b32) &&
       components == 1 && condition.zero_one &&
       condition.num_components == 1 && condition.bit_size == 32) {
      if (!lco_set_ssa(ctx, &alu->def, condition))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid zero-or-one SSA definition");
      return LCO_SUCCESS;
   }

   const uint32_t true_value =
      alu->op == nir_op_b2f32 ? UINT32_C(0x3f800000) : 1;

    /* b2i32/b2b32(ine(iand(x, 1), 0)) is the mask iand(x, 1) itself: the
     * operand is already zero or one, so the boolean round trip buys nothing
     * and costs the compare, the canonical 0xffffffff/0 fold and the select
     * back to one.  The subgroup ballot comparisons are built from exactly this
     * bit-test idiom (@ballot_relaxed, iand(ballot, 1), ine(that, 0), b2b32,
     * vec4, @store_global). */
   if ((alu->op == nir_op_b2i32 || alu->op == nir_op_b2b32) &&
       components == 1) {
      nir_instr *condition_def =
         nir_def_instr_nonconst(alu->src[0].src.ssa);
      if (condition_def && condition_def->type == nir_instr_type_alu) {
         nir_alu_instr *compare = nir_instr_as_alu(condition_def);
         nir_def *mask = NULL;
         if (compare->op == nir_op_ine && compare->def.num_components == 1 &&
             compare->def.bit_size == 1) {
            for (unsigned side = 0; side < 2 && !mask; ++side) {
               const nir_src zero = compare->src[side].src;
               const nir_src other = compare->src[1 - side].src;
               if (nir_src_is_const(zero) && nir_src_as_uint(zero) == 0)
                  mask = other.ssa;
            }
         }
         if (mask) {
            /* The bit test keeps the mask; anything else compared against
             * zero is "one when non-zero", which is min(x, 1). */
            nir_def *reuse = NULL;
            nir_instr *mask_def = nir_def_instr_nonconst(mask);
            if (mask_def && mask_def->type == nir_instr_type_alu) {
               nir_alu_instr *iand = nir_instr_as_alu(mask_def);
               if (iand->op == nir_op_iand && iand->def.bit_size == 32 &&
                   iand->def.num_components == 1 &&
                   nir_src_is_const(iand->src[1].src) &&
                   nir_src_as_uint(iand->src[1].src) == 1)
                  reuse = &iand->def;
            }
            struct lco_isel_value tested;
            nir_def *source = reuse ? reuse : mask;
            /* v_min_u32 takes a vector source; a uniform value must keep the
             * generic scalar path so the packer never sees an SGPR there. */
            if (lco_get_ssa(ctx, source, &tested) &&
                tested.num_components == 1 && tested.bit_size == 32 &&
                (reuse || lco_is_vgpr_value(tested.components[0]))) {
               if (reuse) {
                  if (lco_set_ssa(ctx, &alu->def, tested))
                     return LCO_SUCCESS;
               } else {
                  const struct lco_index clamped =
                     lco_temp(ctx->program, LCO_REG_VGPR);
                  if (!lco_build_v_min_u32(&ctx->builder, clamped,
                                           tested.components[0],
                                           lco_constant(1)))
                     return lco_isel_error(
                        error, error_size, lco_builder_failure(ctx),
                        "failed to clamp a boolean to zero or one");
                  const struct lco_isel_value result = {
                     .num_components = 1,
                     .bit_size = 32,
                     .components = {clamped},
                  };
                  if (!lco_set_ssa(ctx, &alu->def, result))
                     return lco_isel_error(error, error_size,
                                           LCO_ERROR_INVALID_IR,
                                           "invalid clamped boolean SSA definition");
                  return LCO_SUCCESS;
               }
            }
         }
      }
   }

   struct lco_isel_value result = {
      .num_components = components,
      .bit_size = 32,
      .contiguity = components == 1 ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED,
   };
   for (unsigned i = 0; i < components; ++i) {
      const struct lco_index predicate = condition.components[i];
      if ((predicate.kind != LCO_INDEX_TEMP &&
           predicate.kind != LCO_INDEX_FIXED) ||
          (predicate.reg_class != LCO_REG_LANE_MASK &&
           predicate.reg_class != LCO_REG_SGPR &&
           predicate.reg_class != LCO_REG_SCC &&
           predicate.reg_class != LCO_REG_VGPR))
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "boolean conversion predicate is not a scalar or lane mask");

      if (predicate.reg_class == LCO_REG_SGPR ||
          predicate.reg_class == LCO_REG_SCC) {
         struct lco_index one, zero;
         enum lco_status status = lco_prepare_sop_source(
            ctx, lco_constant(true_value), &one, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         status = lco_prepare_sop_source(ctx, lco_constant(0), &zero, error,
                                         error_size);
         if (status != LCO_SUCCESS)
            return status;
         result.components[i] = lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_build_s_select_b32(&ctx->builder, result.components[i], one,
                                     zero, predicate))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to build scalar boolean conversion");
         continue;
      }

      struct lco_index predicate_mask = predicate;
      if (predicate.reg_class == LCO_REG_VGPR) {
         enum lco_status status = lco_bool_to_lane_mask(ctx, predicate, &predicate_mask,
                                                        error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
      result.components[i] = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_select_b32(&ctx->builder, result.components[i],
                                  lco_constant(true_value), lco_constant(0),
                                  predicate_mask))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build boolean conversion selection");
   }

   if (!lco_set_ssa(ctx, &alu->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid b2f32 SSA definition");
   return LCO_SUCCESS;
}


static enum lco_immediate_side
lco_compare_immediate_side(struct lco_index left, struct lco_index right)
{
   const bool left_constant = lco_is_plain_constant(left);
   const bool right_constant = lco_is_plain_constant(right);
   if (left_constant == right_constant)
      return LCO_IMMEDIATE_NONE;

   const struct lco_index dynamic = left_constant ? right : left;
   return lco_is_vop_source(dynamic)
             ? (left_constant ? LCO_IMMEDIATE_LEFT : LCO_IMMEDIATE_RIGHT)
             : LCO_IMMEDIATE_NONE;
}


static bool
lco_scalar_compare_supported(nir_op op)
{
   switch (op) {
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ige:
   case nir_op_ilt:
   case nir_op_uge:
   case nir_op_ult:
      return true;
   default:
      return false;
   }
}


static struct lco_instr *
lco_build_scalar_compare(struct lco_isel_context *ctx, nir_op op,
                         struct lco_index dest, struct lco_index src0,
                         struct lco_index src1)
{
   switch (op) {
   case nir_op_ieq:
      return lco_build_s_cmp_eq_i32(&ctx->builder, dest, src0, src1);
   case nir_op_ine:
      return lco_build_s_cmp_ne_i32(&ctx->builder, dest, src0, src1);
   case nir_op_ige:
      return lco_build_s_cmp_ge_i32(&ctx->builder, dest, src0, src1);
   case nir_op_ilt:
      /* s_cmp_lt_i32 compares unsigned on hardware; signed less-than is the
       * reversed signed greater-than. */
      return lco_build_s_cmp_gt_i32(&ctx->builder, dest, src1, src0);
   case nir_op_uge:
      return lco_build_s_cmp_ge_u32(&ctx->builder, dest, src0, src1);
   case nir_op_ult:
      return lco_build_s_cmp_lt_u32(&ctx->builder, dest, src0, src1);
   default:
      return NULL;
   }
}


static struct lco_instr *
lco_build_scalar_compare_immediate(struct lco_isel_context *ctx, nir_op op,
                                   struct lco_index dest,
                                   struct lco_index dynamic,
                                   struct lco_index immediate,
                                   enum lco_immediate_side immediate_side)
{
   /* A literal on the left reverses the relational predicate while keeping
    * the dynamic SGPR operand in the register field. Equality has no
    * signedness or order and keeps the same canonical form either way. */
   const bool reversed = immediate_side == LCO_IMMEDIATE_LEFT;
   switch (op) {
   case nir_op_ieq:
      return lco_build_s_cmp_imm_eq_i32(&ctx->builder, dest, dynamic,
                                        immediate);
   case nir_op_ine:
      return lco_build_s_cmp_imm_ne_i32(&ctx->builder, dest, dynamic,
                                        immediate);
   case nir_op_ige:
      return reversed
                ? lco_build_s_cmp_imm_le_i32(&ctx->builder, dest, dynamic,
                                             immediate)
                : lco_build_s_cmp_imm_ge_i32(&ctx->builder, dest, dynamic,
                                             immediate);
   case nir_op_ilt:
      return reversed
                ? lco_build_s_cmp_imm_gt_i32(&ctx->builder, dest, dynamic,
                                             immediate)
                : lco_build_s_cmp_imm_lt_i32(&ctx->builder, dest, dynamic,
                                             immediate);
   case nir_op_uge:
      return reversed
                ? lco_build_s_cmp_imm_le_u32(&ctx->builder, dest, dynamic,
                                             immediate)
                : lco_build_s_cmp_imm_ge_u32(&ctx->builder, dest, dynamic,
                                             immediate);
   case nir_op_ult:
      return reversed
                ? lco_build_s_cmp_imm_gt_u32(&ctx->builder, dest, dynamic,
                                             immediate)
                : lco_build_s_cmp_imm_lt_u32(&ctx->builder, dest, dynamic,
                                             immediate);
   default:
      return NULL;
   }
}


/* 16-bit immediate-compare opcode selection. */
static struct lco_instr *
lco_build_compare_immediate_switch(struct lco_isel_context *ctx, nir_op op,
                                   struct lco_index dest,
                                   struct lco_index dynamic,
                                   struct lco_index immediate,
                                   enum lco_immediate_side immediate_side)
{
   switch (op) {
   case nir_op_feq:
      return lco_build_v_cmp_imm_eq_f16(&ctx->builder, dest, dynamic,
                                        immediate);
   case nir_op_fneu:
      return lco_build_v_cmp_imm_neq_f16(&ctx->builder, dest, dynamic,
                                         immediate);
   case nir_op_fneo:
      return lco_build_v_cmp_imm_lg_f16(&ctx->builder, dest, dynamic,
                                        immediate);
   case nir_op_fequ:
      return lco_build_v_cmp_imm_nlg_f16(&ctx->builder, dest, dynamic,
                                         immediate);
   case nir_op_ford:
      return lco_build_v_cmp_imm_o_f16(&ctx->builder, dest, dynamic,
                                       immediate);
   case nir_op_funord:
      return lco_build_v_cmp_imm_u_f16(&ctx->builder, dest, dynamic,
                                       immediate);
   case nir_op_fge:
      return immediate_side == LCO_IMMEDIATE_LEFT
                ? lco_build_v_cmp_imm_le_f16(&ctx->builder, dest, dynamic,
                                             immediate)
                : lco_build_v_cmp_imm_ge_f16(&ctx->builder, dest, dynamic,
                                             immediate);
   case nir_op_flt:
      return immediate_side == LCO_IMMEDIATE_LEFT
                ? lco_build_v_cmp_imm_gt_f16(&ctx->builder, dest, dynamic,
                                             immediate)
                : lco_build_v_cmp_imm_lt_f16(&ctx->builder, dest, dynamic,
                                             immediate);
   case nir_op_fgeu:
      return immediate_side == LCO_IMMEDIATE_LEFT
                ? lco_build_v_cmp_imm_ngt_f16(&ctx->builder, dest, dynamic,
                                              immediate)
                : lco_build_v_cmp_imm_nlt_f16(&ctx->builder, dest, dynamic,
                                              immediate);
   case nir_op_fltu:
      return immediate_side == LCO_IMMEDIATE_LEFT
                ? lco_build_v_cmp_imm_nle_f16(&ctx->builder, dest, dynamic,
                                              immediate)
                : lco_build_v_cmp_imm_nge_f16(&ctx->builder, dest, dynamic,
                                              immediate);
   case nir_op_ieq:
      return lco_build_v_cmp_imm_eq_i16(&ctx->builder, dest, dynamic,
                                        immediate);
   case nir_op_ine:
      return lco_build_v_cmp_imm_lg_i16(&ctx->builder, dest, dynamic,
                                        immediate);
   case nir_op_ige:
      return immediate_side == LCO_IMMEDIATE_LEFT
                ? lco_build_v_cmp_imm_le_i16(&ctx->builder, dest, dynamic,
                                             immediate)
                : lco_build_v_cmp_imm_ge_i16(&ctx->builder, dest, dynamic,
                                             immediate);
   case nir_op_ilt:
      return immediate_side == LCO_IMMEDIATE_LEFT
                ? lco_build_v_cmp_imm_gt_i16(&ctx->builder, dest, dynamic,
                                             immediate)
                : lco_build_v_cmp_imm_lt_i16(&ctx->builder, dest, dynamic,
                                             immediate);
   case nir_op_uge:
      return immediate_side == LCO_IMMEDIATE_LEFT
                ? lco_build_v_cmp_imm_le_u16(&ctx->builder, dest, dynamic,
                                             immediate)
                : lco_build_v_cmp_imm_ge_u16(&ctx->builder, dest, dynamic,
                                             immediate);
   case nir_op_ult:
      return immediate_side == LCO_IMMEDIATE_LEFT
                ? lco_build_v_cmp_imm_gt_u16(&ctx->builder, dest, dynamic,
                                             immediate)
                : lco_build_v_cmp_imm_lt_u16(&ctx->builder, dest, dynamic,
                                             immediate);
   default:
      return NULL;
   }
}

static struct lco_instr *
lco_build_compare_immediate(struct lco_isel_context *ctx, nir_op op,
                            unsigned bit_size, struct lco_index dest,
                            struct lco_index dynamic, struct lco_index immediate,
                            enum lco_immediate_side immediate_side)
{
   if (bit_size == 16) {
      return lco_build_compare_immediate_switch(ctx, op, dest, dynamic,
                                                 immediate, immediate_side);
   }

   if (bit_size != 32)
      return NULL;
   switch (op) {
   case nir_op_feq:
      return lco_build_v_cmp_imm_eq_f32(&ctx->builder, dest, dynamic,
                                        immediate);
   case nir_op_fneu:
      return lco_build_v_cmp_imm_neq_f32(&ctx->builder, dest, dynamic,
                                         immediate);
   case nir_op_fneo:
      return lco_build_v_cmp_imm_lg_f32(&ctx->builder, dest, dynamic,
                                        immediate);
   case nir_op_fequ:
      return lco_build_v_cmp_imm_nlg_f32(&ctx->builder, dest, dynamic,
                                         immediate);
   case nir_op_ford:
      return lco_build_v_cmp_imm_o_f32(&ctx->builder, dest, dynamic,
                                       immediate);
   case nir_op_funord:
      return lco_build_v_cmp_imm_u_f32(&ctx->builder, dest, dynamic,
                                       immediate);
   case nir_op_fge:
      return immediate_side == LCO_IMMEDIATE_LEFT
                ? lco_build_v_cmp_imm_le_f32(&ctx->builder, dest, dynamic,
                                             immediate)
                : lco_build_v_cmp_imm_ge_f32(&ctx->builder, dest, dynamic,
                                             immediate);
   case nir_op_flt:
      return immediate_side == LCO_IMMEDIATE_LEFT
                ? lco_build_v_cmp_imm_gt_f32(&ctx->builder, dest, dynamic,
                                             immediate)
                : lco_build_v_cmp_imm_lt_f32(&ctx->builder, dest, dynamic,
                                             immediate);
   case nir_op_fgeu:
      return immediate_side == LCO_IMMEDIATE_LEFT
                ? lco_build_v_cmp_imm_ngt_f32(&ctx->builder, dest, dynamic,
                                              immediate)
                : lco_build_v_cmp_imm_nlt_f32(&ctx->builder, dest, dynamic,
                                              immediate);
   case nir_op_fltu:
      return immediate_side == LCO_IMMEDIATE_LEFT
                ? lco_build_v_cmp_imm_nle_f32(&ctx->builder, dest, dynamic,
                                              immediate)
                : lco_build_v_cmp_imm_nge_f32(&ctx->builder, dest, dynamic,
                                              immediate);
   case nir_op_ieq:
      return lco_build_v_cmp_imm_eq_i32(&ctx->builder, dest, dynamic,
                                        immediate);
   case nir_op_ine:
      return lco_build_v_cmp_imm_lg_i32(&ctx->builder, dest, dynamic,
                                        immediate);
   case nir_op_ige:
      return immediate_side == LCO_IMMEDIATE_LEFT
                ? lco_build_v_cmp_imm_le_i32(&ctx->builder, dest, dynamic,
                                             immediate)
                : lco_build_v_cmp_imm_ge_i32(&ctx->builder, dest, dynamic,
                                             immediate);
   case nir_op_ilt:
      return immediate_side == LCO_IMMEDIATE_LEFT
                ? lco_build_v_cmp_imm_gt_i32(&ctx->builder, dest, dynamic,
                                             immediate)
                : lco_build_v_cmp_imm_lt_i32(&ctx->builder, dest, dynamic,
                                             immediate);
   case nir_op_uge:
      return immediate_side == LCO_IMMEDIATE_LEFT
                ? lco_build_v_cmp_imm_le_u32(&ctx->builder, dest, dynamic,
                                             immediate)
                : lco_build_v_cmp_imm_ge_u32(&ctx->builder, dest, dynamic,
                                             immediate);
   case nir_op_ult:
      return immediate_side == LCO_IMMEDIATE_LEFT
                ? lco_build_v_cmp_imm_gt_u32(&ctx->builder, dest, dynamic,
                                             immediate)
                : lco_build_v_cmp_imm_lt_u32(&ctx->builder, dest, dynamic,
                                             immediate);
   default:
      return NULL;
   }
}


static struct lco_instr *
lco_build_compare_register(struct lco_isel_context *ctx, nir_op op,
                           unsigned bit_size, struct lco_index dest,
                           struct lco_index src0, struct lco_index src1)
{
   if (bit_size == 16) {
      switch (op) {
      case nir_op_feq:
         return lco_build_v_cmp_eq_f16(&ctx->builder, dest, src0, src1);
      case nir_op_ieq:
         return lco_build_v_cmp_eq_i16(&ctx->builder, dest, src0, src1);
      case nir_op_ine:
         return lco_build_v_cmp_lg_i16(&ctx->builder, dest, src0, src1);
      case nir_op_uge:
         return lco_build_v_cmp_ge_u16(&ctx->builder, dest, src0, src1);
      case nir_op_fge:
         return lco_build_v_cmp_ge_f16(&ctx->builder, dest, src0, src1);
      case nir_op_ige:
         return lco_build_v_cmp_ge_i16(&ctx->builder, dest, src0, src1);
      case nir_op_flt:
         return lco_build_v_cmp_lt_f16(&ctx->builder, dest, src0, src1);
      case nir_op_ilt:
         return lco_build_v_cmp_lt_i16(&ctx->builder, dest, src0, src1);
      case nir_op_ult:
         return lco_build_v_cmp_lt_u16(&ctx->builder, dest, src0, src1);
      case nir_op_fneu:
         return lco_build_v_cmp_neq_f16(&ctx->builder, dest, src0, src1);
      case nir_op_fneo:
         return lco_build_v_cmp_lg_f16(&ctx->builder, dest, src0, src1);
      case nir_op_fequ:
         return lco_build_v_cmp_nlg_f16(&ctx->builder, dest, src0, src1);
      case nir_op_fgeu:
         return lco_build_v_cmp_nlt_f16(&ctx->builder, dest, src0, src1);
      case nir_op_fltu:
         return lco_build_v_cmp_nge_f16(&ctx->builder, dest, src0, src1);
      case nir_op_ford:
         return lco_build_v_cmp_o_f16(&ctx->builder, dest, src0, src1);
      case nir_op_funord:
         return lco_build_v_cmp_u_f16(&ctx->builder, dest, src0, src1);
      default:
         return NULL;
      }
   }

   if (bit_size != 32)
      return NULL;
   switch (op) {
   case nir_op_feq:
      return lco_build_v_cmp_eq_f32(&ctx->builder, dest, src0, src1);
   case nir_op_ieq:
      return lco_build_v_cmp_eq_i32(&ctx->builder, dest, src0, src1);
   case nir_op_ine:
      return lco_build_v_cmp_lg_i32(&ctx->builder, dest, src0, src1);
   case nir_op_uge:
      return lco_build_v_cmp_ge_u32(&ctx->builder, dest, src0, src1);
   case nir_op_fge:
      return lco_build_v_cmp_ge_f32(&ctx->builder, dest, src0, src1);
   case nir_op_ige:
      return lco_build_v_cmp_ge_i32(&ctx->builder, dest, src0, src1);
   case nir_op_flt:
      return lco_build_v_cmp_lt_f32(&ctx->builder, dest, src0, src1);
   case nir_op_ilt:
      return lco_build_v_cmp_lt_i32(&ctx->builder, dest, src0, src1);
   case nir_op_ult:
      return lco_build_v_cmp_lt_u32(&ctx->builder, dest, src0, src1);
   case nir_op_fneu:
      return lco_build_v_cmp_neq_f32(&ctx->builder, dest, src0, src1);
   case nir_op_fneo:
      return lco_build_v_cmp_lg_f32(&ctx->builder, dest, src0, src1);
   case nir_op_fequ:
      return lco_build_v_cmp_nlg_f32(&ctx->builder, dest, src0, src1);
   case nir_op_fgeu:
      return lco_build_v_cmp_nlt_f32(&ctx->builder, dest, src0, src1);
   case nir_op_fltu:
      return lco_build_v_cmp_nge_f32(&ctx->builder, dest, src0, src1);
   case nir_op_ford:
      return lco_build_v_cmp_o_f32(&ctx->builder, dest, src0, src1);
   case nir_op_funord:
      return lco_build_v_cmp_u_f32(&ctx->builder, dest, src0, src1);
   default:
      return NULL;
   }
}


nir_op
lco_inverse_comparison(nir_op op)
{
   switch (op) {
   case nir_op_ieq: return nir_op_ine;
   case nir_op_ine: return nir_op_ieq;
   case nir_op_ilt: return nir_op_ige;
   case nir_op_ige: return nir_op_ilt;
   case nir_op_ult: return nir_op_uge;
   case nir_op_uge: return nir_op_ult;
   /* Complement the relation on NaN as well as on ordered inputs. */
   case nir_op_flt: return nir_op_fgeu;
   case nir_op_fgeu: return nir_op_flt;
   case nir_op_fge: return nir_op_fltu;
   case nir_op_fltu: return nir_op_fge;
   case nir_op_feq: return nir_op_fneu;
   case nir_op_fneu: return nir_op_feq;
   case nir_op_fneo: return nir_op_fequ;
   case nir_op_fequ: return nir_op_fneo;
   case nir_op_ford: return nir_op_funord;
   case nir_op_funord: return nir_op_ford;
   default: return nir_num_opcodes;
   }
}

/* Select the positive membership of the next loop iteration. A comparison
 * intersects its relation with its PJ2 input. A conjunction can therefore
 * feed one comparison directly into the gate of the next one. */
enum lco_status
lco_select_continue_condition(struct lco_isel_context *ctx, nir_if *nif,
                              bool invert, struct lco_index *result)
{
   nir_def *condition = nif->condition.ssa;
   nir_alu_instr *root = nir_def_as_alu_or_null(condition);
   if (!root || &root->instr.block->cf_node != nir_cf_node_prev(&nif->cf_node) ||
       !list_is_singular(&condition->uses))
      return LCO_SUCCESS;
   nir_def *terms[2] = {condition};
   unsigned count = 1;
   if (root->op == (invert ? nir_op_ior : nir_op_iand)) {
      count = 2;
      for (unsigned t = 0; t < count; ++t)
         terms[t] = root->src[t].src.ssa;
   }

   nir_op ops[2];
   struct lco_index operands[2][2];
   for (unsigned t = 0; t < count; ++t) {
      nir_alu_instr *cmp = nir_def_as_alu_or_null(terms[t]);
      if (!cmp || cmp->instr.block != root->instr.block ||
          !list_is_singular(&terms[t]->uses) || terms[t]->num_components != 1)
         return LCO_SUCCESS;
      nir_op inverse = lco_inverse_comparison(cmp->op);
      if (inverse == nir_num_opcodes)
         return LCO_SUCCESS;
      ops[t] = invert ? inverse : cmp->op;
      for (unsigned s = 0; s < 2; ++s) {
         struct lco_isel_value value;
         if (!lco_get_alu_src(ctx, &cmp->src[s], 1, &value) || value.bit_size != 32)
            return LCO_SUCCESS;
         operands[t][s] = value.components[0];
         if (!lco_is_plain_constant(operands[t][s]) && !lco_is_vop_source(operands[t][s]))
            return LCO_SUCCESS;
      }
      const struct lco_index a = operands[t][0], b = operands[t][1];
      if (lco_is_plain_constant(a) && lco_is_plain_constant(b))
         return LCO_SUCCESS;
      /* VJ8 needs an unmodified vector register. The register form has
       * two general source selectors and can read an SGPR directly. */
      const enum lco_immediate_side side = lco_compare_immediate_side(a, b);
      if (side != LCO_IMMEDIATE_NONE) {
         const struct lco_index dynamic = side == LCO_IMMEDIATE_LEFT ? b : a;
         if (!lco_is_vgpr_value(dynamic) || dynamic.modifiers)
            return LCO_SUCCESS;
      }
   }

   struct lco_index gate = {0}; /* the first comparison inherits the header gate */
   for (unsigned t = 0; t < count; ++t) {
      struct lco_index dest = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      const struct lco_index a = operands[t][0], b = operands[t][1];
      const enum lco_immediate_side side = lco_compare_immediate_side(a, b);
      struct lco_instr *cmp = side == LCO_IMMEDIATE_NONE
         ? lco_build_compare_register(ctx, ops[t], 32, dest, a, b)
         : lco_build_compare_immediate(ctx, ops[t], 32, dest,
                                       side == LCO_IMMEDIATE_LEFT ? b : a,
                                       side == LCO_IMMEDIATE_LEFT ? a : b, side);
      if (!cmp)
         return lco_builder_failure(ctx);
      cmp->gate = gate;
      gate = dest;
   }
   *result = gate;
   return LCO_SUCCESS;
}

/* The per-component compare emission: one comparison per component,
 * accumulated into the result value.  The caller supplies the partially
 * initialised result; the filled copy comes back through *out. */
static enum lco_status
lco_emit_compare_components(struct lco_isel_context *ctx,
                            nir_alu_instr *alu,
                            struct lco_isel_value left,
                            struct lco_isel_value right,
                            unsigned components,
                            struct lco_isel_value result,
                            struct lco_isel_value *out, char *error,
                            size_t error_size)
{
for (unsigned i = 0; i < components; ++i) {
   const struct lco_index left_value = left.components[i];
   const struct lco_index right_value = right.components[i];
   const bool use_scalar =
      left.bit_size == 32 && lco_is_uniform_value(left_value) &&
      lco_is_uniform_value(right_value) &&
      lco_scalar_compare_supported(alu->op) &&
      lco_is_plain_constant(left_value) ==
         lco_is_plain_constant(right_value);
   const bool use_scalar_immediate =
      left.bit_size == 32 && lco_scalar_compare_supported(alu->op) &&
      lco_is_uniform_value(left_value) && lco_is_uniform_value(right_value) &&
      lco_is_plain_constant(left_value) !=
         lco_is_plain_constant(right_value);
   const enum lco_immediate_side scalar_immediate =
      use_scalar_immediate
         ? (lco_is_plain_constant(left_value) ? LCO_IMMEDIATE_LEFT
                                              : LCO_IMMEDIATE_RIGHT)
         : LCO_IMMEDIATE_NONE;
   const enum lco_immediate_side immediate_side =
      use_scalar || use_scalar_immediate
         ? LCO_IMMEDIATE_NONE
         : lco_compare_immediate_side(left_value, right_value);
   const struct lco_index dest =
      lco_temp(ctx->program,
               use_scalar ? LCO_REG_SCC
                          : (use_scalar_immediate ? LCO_REG_SCC
                                                  : LCO_REG_LANE_MASK));
   struct lco_instr *instruction = NULL;
   if (use_scalar) {
      struct lco_index src0, src1;
      enum lco_status status = lco_prepare_sop_source(
         ctx, left_value, &src0, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      status = lco_prepare_sop_source(ctx, right_value, &src1, error,
                                      error_size);
      if (status != LCO_SUCCESS)
         return status;
      if (nir_def_only_used_by_if(&alu->def)) {
         if (!lco_build_scalar_compare(ctx, alu->op, dest, src0, src1))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to build scalar branch condition");
         result.components[i] = dest;
         continue;
      }
       /* The materialize-select constants are hoisted into SGPRs BEFORE the
        * compare: inline-encoded select sources read a stale SCC on the fourth
        * of four back-to-back chains, and hoisting after the compare would
        * clobber the SCC the select consumes. */
      const struct lco_index one =
         lco_temp(ctx->program, LCO_REG_SGPR);
      const struct lco_index zero =
         lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_mov_imm_b32(&ctx->builder, one,
                                   lco_constant(UINT32_MAX)) ||
          !lco_build_s_mov_imm_b32(&ctx->builder, zero,
                                   lco_constant(0))) {
         return lco_isel_error(
            error, error_size, lco_builder_failure(ctx),
            "failed to materialize scalar compare constants");
      }
      instruction =
         lco_build_scalar_compare(ctx, alu->op, dest, src0, src1);
      if (!instruction)
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build scalar compare instruction");
      /* NIR data booleans require all 32 bits set for true. The scalar
       * compare's ordinary destination supplies only 0xffff. */
      const struct lco_index materialized =
         lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_select_b32(&ctx->builder, materialized, one, zero,
                                  lco_scc())) {
         return lco_isel_error(
            error, error_size, lco_builder_failure(ctx),
            "failed to preserve scalar compare result");
      }
      result.components[i] = materialized;
      continue;
   }
   if (use_scalar_immediate) {
      const struct lco_index immediate =
         scalar_immediate == LCO_IMMEDIATE_LEFT ? left_value : right_value;
      const struct lco_index dynamic =
         scalar_immediate == LCO_IMMEDIATE_LEFT ? right_value : left_value;
      struct lco_index source;
      enum lco_status status = lco_prepare_sop_source(
         ctx, dynamic, &source, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      instruction = lco_build_scalar_compare_immediate(
         ctx, alu->op, dest, source, immediate, scalar_immediate);
      if (!instruction) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build scalar immediate compare");
      }
      if (nir_def_only_used_by_if(&alu->def)) {
         result.components[i] = dest;
         continue;
      }
      /* Materialize a full-width NIR data boolean from the literal
       * compare's condition. Branch-only conditions stayed named above. */
      struct lco_index one, zero;
      status = lco_prepare_sop_source(
         ctx, lco_constant(UINT32_MAX), &one, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      status = lco_prepare_sop_source(
         ctx, lco_constant(0), &zero, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      const struct lco_index materialized =
         lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_select_b32(
             &ctx->builder, materialized, one, zero,
             lco_scc())) {
         return lco_isel_error(
            error, error_size, lco_builder_failure(ctx),
            "failed to preserve scalar immediate compare result");
      }
      result.components[i] = materialized;
      continue;
   }
   if (immediate_side != LCO_IMMEDIATE_NONE) {
      const struct lco_index immediate =
         immediate_side == LCO_IMMEDIATE_LEFT ? left_value : right_value;
      const struct lco_index dynamic =
         immediate_side == LCO_IMMEDIATE_LEFT ? right_value : left_value;
      struct lco_index source;
      enum lco_status status = lco_prepare_vop_immediate_source(
         ctx, dynamic, &source, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      instruction = lco_build_compare_immediate(
         ctx, alu->op, left.bit_size, dest, source, immediate,
         immediate_side);
      if (!instruction) {
         /* Three different refusals reach here (WP-08b): a predicate the
          * selector does not implement (the builder never ran, so it has no
          * state to report), an operand this format cannot encode, and a
          * real allocation failure.  Collapsing them was how a permanent
          * answer became a retryable one (P0-R4) and back (ISEL-008). */
         const enum lco_status builder_status = lco_builder_failure(ctx);
         if (builder_status == LCO_ERROR_UNENCODABLE)
            return lco_isel_error(error, error_size, builder_status,
                                  "immediate compare operand is not encodable");
         if (builder_status == LCO_ERROR_OUT_OF_MEMORY)
            return lco_isel_error(error, error_size, builder_status,
                                  "out of memory building an immediate compare");
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "immediate compare predicate is not implemented");
      }
      result.components[i] = dest;
      continue;
   }

   struct lco_index src0, src1;
   enum lco_status status = lco_prepare_vop_source(
      ctx, left_value, &src0, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   status = lco_prepare_vop_source(
      ctx, right_value, &src1, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   instruction = lco_build_compare_register(
      ctx, alu->op, left.bit_size, dest, src0, src1);
   if (!instruction) {
      const enum lco_status builder_status =
         lco_builder_failure(ctx);
      return lco_isel_error(error, error_size, builder_status,
                            "failed to build compare instruction");
   }
   result.components[i] = dest;
}
   *out = result;
   return LCO_SUCCESS;
}

enum lco_status
lco_select_compare(struct lco_isel_context *ctx, nir_alu_instr *alu,
                   char *error, size_t error_size)
{
   const unsigned components = alu->def.num_components;
   if (alu->op == nir_op_ult && ctx->ssa_mapped[alu->def.index])
      return LCO_SUCCESS;
   /* ine(x, 0) where x is a value already reduced to 0/1 is that value: the
    * compare and its SCC write would be pure overhead. */
   if (alu->op == nir_op_ine && components == 1 && alu->def.bit_size == 1) {
      for (unsigned side = 0; side < 2; ++side) {
         const nir_src tested = alu->src[side].src;
         const nir_src zero = alu->src[1 - side].src;
         if (!nir_src_is_const(zero) || nir_src_as_uint(zero) != 0)
            continue;
         struct lco_isel_value value;
         if (!lco_get_ssa(ctx, tested.ssa, &value) || !value.zero_one ||
             value.num_components != 1 || value.bit_size != 32)
            continue;
         const struct lco_isel_value result = {
            .num_components = 1,
            .bit_size = 1,
            .zero_one = true,
            .components = {value.components[0]},
         };
         if (!lco_set_ssa(ctx, &alu->def, result))
            return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                                  "invalid zero-or-one compare SSA definition");
         return LCO_SUCCESS;
      }
   }
   struct lco_isel_value left, right;
   if (!components || components > LCO_ISEL_MAX_COMPONENTS ||
       alu->def.bit_size != 1 ||
       !lco_get_alu_src(ctx, &alu->src[0], components, &left) ||
       !lco_get_alu_src(ctx, &alu->src[1], components, &right) ||
       right.bit_size != left.bit_size) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "compare requires matching values and a 1-bit result");
   }
   if (left.bit_size == 1) {
      if (alu->op != nir_op_ieq && alu->op != nir_op_ine) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "boolean comparison supports equality only");
      }
      struct lco_isel_value result = {
         .num_components = components,
         .bit_size = 1,
         .contiguity = components == 1 ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED,
      };
      for (unsigned i = 0; i < components; ++i) {
         /* Nonzero data booleans may use different true encodings. Compare
          * their lane bits. Equality complements within this execution gate. */
         struct lco_index a, b;
         enum lco_status status = lco_bool_to_lane_mask(ctx, left.components[i], &a,
                                                        error, error_size);
         if (status == LCO_SUCCESS)
            status = lco_bool_to_lane_mask(ctx, right.components[i], &b, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         struct lco_index different = lco_temp(ctx->program, LCO_REG_LANE_MASK);
         if (!lco_build_s_xor_b32(&ctx->builder, different, a, b))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to compare boolean masks");
         result.components[i] = different;
         if (alu->op == nir_op_ieq) {
            result.components[i] = lco_temp(ctx->program, LCO_REG_LANE_MASK);
            if (!lco_build_s_andn2_b32(&ctx->builder, result.components[i],
                                       ctx->program->selection_exec, different))
               return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                     "failed to complement boolean inequality");
         }
      }
      if (!lco_set_ssa(ctx, &alu->def, result))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid boolean compare SSA definition");
      return LCO_SUCCESS;
   }
   if (left.bit_size == 64)
      return lco_select_wide_compare(ctx, alu, &left, &right, error,
                                     error_size);

   /* LG200 has native halfword comparisons. Byte comparisons use word
    * operands extended according to the NIR relation, including literals. */
   if (left.bit_size == 8) {
      if (!lco_scalar_compare_supported(alu->op))
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "unsupported byte comparison");
      const bool sign = alu->op == nir_op_ilt || alu->op == nir_op_ige;
      for (unsigned i = 0; i < components; ++i) {
         enum lco_status status = lco_extend_integer(ctx, left.components[i], 8, sign,
                                                     &left.components[i], error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         status = lco_extend_integer(ctx, right.components[i], 8, sign,
                                     &right.components[i], error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
      left.bit_size = right.bit_size = 32;
   }

   struct lco_isel_value result = {
      .num_components = components,
      .bit_size = 1,
      .contiguity = components == 1 ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED,
   };
   if (left.bit_size == 32) {
      for (unsigned i = 0; i < components; ++i) {
         left.components[i] = lco_fold_fp32_source_sign(
            ctx, nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[i]),
            left.components[i]);
         right.components[i] = lco_fold_fp32_source_sign(
            ctx, nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[i]),
            right.components[i]);
      }
   }
   enum lco_status compare_status =
      lco_emit_compare_components(ctx, alu, left, right, components, result,
                                  &result, error, error_size);
   if (compare_status != LCO_SUCCESS)
      return compare_status;

   if (!lco_set_ssa(ctx, &alu->def, result)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid compare SSA definition");
   }
   return LCO_SUCCESS;
}


/* Broadcast one bcsel predicate to a reusable lane mask.  Keeping the mask
 * around across the whole vector select avoids the four back-to-back
 * compare/select pairs that read stale lane masks on hardware. */
static enum lco_status
lco_materialize_bcsel_lane_predicate(struct lco_isel_context *ctx,
                                     struct lco_index predicate,
                                     struct lco_index *lane_predicate,
                                     char *error, size_t error_size)
{
   if (predicate.reg_class == LCO_REG_LANE_MASK) {
      *lane_predicate = predicate;
      return LCO_SUCCESS;
   }
   if (predicate.reg_class == LCO_REG_SGPR) {
      *lane_predicate = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      if (!lco_build_v_cmp_lg_i32(&ctx->builder, *lane_predicate, predicate,
                                  lco_constant(0)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to broadcast a scalar predicate");
      return LCO_SUCCESS;
   }
   if (predicate.reg_class == LCO_REG_VGPR) {
      return lco_bool_to_lane_mask(ctx, predicate, lane_predicate, error,
                                   error_size);
   }
   if (predicate.reg_class == LCO_REG_SCC) {
      struct lco_index one, zero, data;
      enum lco_status status = lco_prepare_sop_source(
         ctx, lco_constant(1), &one, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      status = lco_prepare_sop_source(ctx, lco_constant(0), &zero, error,
                                      error_size);
      if (status != LCO_SUCCESS)
         return status;
      data = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_select_b32(&ctx->builder, data, one, zero,
                                  lco_scc()))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to materialize the SCC condition");
      *lane_predicate = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      if (!lco_build_v_cmp_lg_i32(&ctx->builder, *lane_predicate, data,
                                  lco_constant(0)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to broadcast an SCC predicate");
      return LCO_SUCCESS;
   }
   return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                         "bcsel predicate cannot become a lane mask");
}


/* Materialize a 1-bit boolean as a VGPR holding 0xffffffff (true) or 0
 * (false).
 *
 * A lane mask may only be read back through the dedicated predicate operand of
 * v_select_b32 / the compare forms.  Feeding p0-p3 to v_and_b32/v_or_b32 as
 * ordinary VOP arithmetic sources does not return the per-lane mask: a 1-bit
 * bcsel lowered to (true & p) | (false & ~p) answers with the then arm for
 * every lane, while the 32-bit bcsel in the same shader, which passes its
 * condition through v_select's predicate field, is bit-exact.  Building each
 * arm with v_select keeps every mask out of the data path. */
static enum lco_status
lco_materialize_bool_arm(struct lco_isel_context *ctx, struct lco_index value,
                         struct lco_index *result, char *error,
                         size_t error_size)
{
   if (value.reg_class == LCO_REG_VGPR) {
      /* The data-domain boolean is already 0 / -1. */
      *result = value;
      return LCO_SUCCESS;
   }
   struct lco_index mask;
   enum lco_status status =
      lco_bool_to_lane_mask(ctx, value, &mask, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   struct lco_index one, zero;
   status = lco_materialize_vgpr(ctx, lco_constant(UINT32_MAX), &one, error,
                                 error_size);
   if (status != LCO_SUCCESS)
      return status;
   status = lco_materialize_vgpr(ctx, lco_constant(0), &zero, error,
                                 error_size);
   if (status != LCO_SUCCESS)
      return status;
   *result = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_select_b32(&ctx->builder, *result, one, zero, mask))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to materialize a boolean select arm");
   return LCO_SUCCESS;
}


enum lco_status
lco_select_bcsel(struct lco_isel_context *ctx, nir_alu_instr *alu,
                 char *error, size_t error_size)
{
   const unsigned components = alu->def.num_components;
    /* A 64-bit value is a single component carried in a consecutive pair of
     * 32-bit words, so the select has to run over components * words.  16-bit
     * is accepted for the same reason: it is the prerequisite for flushing an
     * fp16 denormal before it is widened to f32.  A 16-bit value is one word,
     * so words stays 1. */
   const unsigned words = alu->def.bit_size == 64 ? 2 : 1;
   struct lco_isel_value condition, if_true, if_false;
   if (!components || components * words > LCO_ISEL_MAX_COMPONENTS ||
       (alu->def.bit_size != 32 && alu->def.bit_size != 1 &&
        alu->def.bit_size != 64 && alu->def.bit_size != 16) ||
       !lco_get_alu_src(ctx, &alu->src[0], components, &condition) ||
       !lco_get_alu_src(ctx, &alu->src[1], components, &if_true) ||
       !lco_get_alu_src(ctx, &alu->src[2], components, &if_false) ||
       condition.bit_size != 1 || if_true.bit_size != alu->def.bit_size ||
       if_false.bit_size != alu->def.bit_size) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "bcsel requires a 1-bit predicate and matching values");
   }

   struct lco_isel_value result = {
      .num_components = components,
      .bit_size = alu->def.bit_size,
      .contiguity = components == 1 ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED,
   };

    /* A scalar predicate broadcast once is reused by every component: four
     * back-to-back compare/select pairs read a stale lane mask on hardware. */
   struct lco_index shared_predicate = {0};
   bool shared_predicate_valid = false;
   if (alu->def.bit_size != 1) {
      bool identical = true;
      for (unsigned i = 1; i < components; ++i) {
         if (condition.components[i].kind != condition.components[0].kind ||
             condition.components[i].reg_class !=
                condition.components[0].reg_class ||
             condition.components[i].modifiers !=
                condition.components[0].modifiers ||
             condition.components[i].value != condition.components[0].value) {
            identical = false;
            break;
         }
      }
      if (identical) {
         enum lco_status status = lco_materialize_bcsel_lane_predicate(
            ctx, condition.components[0], &shared_predicate, error,
            error_size);
         if (status != LCO_SUCCESS)
            return status;
         shared_predicate_valid = true;
      }
   }

   for (unsigned i = 0; i < components * words; ++i) {
      const struct lco_index predicate = condition.components[i / words];
      /* A constant predicate picks one arm unconditionally.  NIR carries that
       * shape whenever a fold happens after the last pass that revisits
       * selects, so fold it here instead of failing the shader.  A plain
       * register arm is aliased (the select costs nothing); anything that
       * needs a modifier, a constant or a wide pair is copied into the
       * destination the rest of the loop would have written. */
      if (predicate.kind == LCO_INDEX_CONSTANT) {
         const struct lco_index arm =
            (predicate.value != 0 ? if_true : if_false).components[i];
         if (alu->def.bit_size == 1) {
            enum lco_status status = lco_bool_to_lane_mask(
               ctx, arm, &result.components[i], error, error_size);
            if (status != LCO_SUCCESS)
               return status;
         } else if (words == 1 && lco_is_vgpr_value(arm) && !arm.modifiers) {
            result.components[i] = arm;
         } else {
            const struct lco_index dest =
               words == 2 ? result.components[i] : lco_temp(ctx->program, LCO_REG_VGPR);
            struct lco_index source;
            enum lco_status status = lco_prepare_vop_source(
               ctx, arm, &source, error, error_size);
            if (status != LCO_SUCCESS)
               return status;
            if (!lco_build_v_mov_b32(&ctx->builder, dest, source))
               return lco_isel_error(error, error_size,
                                     lco_builder_failure(ctx),
                                     "failed to fold a constant bcsel predicate");
            result.components[i] = dest;
         }
         continue;
      }
      if ((predicate.kind != LCO_INDEX_TEMP &&
           predicate.kind != LCO_INDEX_FIXED) ||
          (predicate.reg_class != LCO_REG_LANE_MASK &&
           predicate.reg_class != LCO_REG_SGPR &&
           predicate.reg_class != LCO_REG_SCC &&
           predicate.reg_class != LCO_REG_VGPR)) {
         return lco_isel_errorf(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "bcsel %u predicate (kind %u class %u) is not a "
                               "scalar or lane mask", alu->def.index,
                               (unsigned)predicate.kind,
                               (unsigned)predicate.reg_class);
      }

      const bool scalar_select =
         (predicate.reg_class == LCO_REG_SGPR ||
          predicate.reg_class == LCO_REG_SCC) &&
         lco_is_uniform_value(if_true.components[i]) &&
         lco_is_uniform_value(if_false.components[i]) &&
         (words == 1 || (lco_is_uniform_value(if_true.components[i ^ 1]) &&
                         lco_is_uniform_value(if_false.components[i ^ 1])));
      /* A wide component's value row records the low temporary and derives
       * the high one as low + 1. Reserve both before materializing either
       * arm, which may need a temporary of its own for a literal. */
      if (words == 2 && !(i & 1)) {
         enum lco_reg_class file = scalar_select ? LCO_REG_SGPR : LCO_REG_VGPR;
         result.components[i] = lco_temp(ctx->program, file);
         result.components[i + 1] = lco_temp(ctx->program, file);
      }
      if (scalar_select) {
         struct lco_index true_value, false_value;
         enum lco_status status = lco_prepare_sop_source(
            ctx, if_true.components[i], &true_value, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         status = lco_prepare_sop_source(ctx, if_false.components[i],
                                         &false_value, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
          /* The SGPR-boolean s_select form ignores its condition and always
           * picks the first source; only the SCC condition form is usable.
           * Rebuild SCC from the boolean SGPR immediately before the select,
           * after hoisting both select sources. */
         struct lco_index condition = lco_scc();
         if (predicate.reg_class == LCO_REG_SGPR &&
             !lco_build_s_cmp_ne_i32(&ctx->builder, condition, predicate,
                                     lco_constant(0)))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to rebuild scalar select SCC");
         if (words == 1)
            result.components[i] = lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_build_s_select_b32(&ctx->builder, result.components[i],
                                     true_value, false_value, condition))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to build scalar conditional select");
         continue;
      }

      if (alu->def.bit_size == 1) {
          /* Select between two all-ones / all-zeros boolean arms in the data
           * domain and re-normalize the winner to a lane mask.  Feeding the
           * three masks to v_and/v_or as arithmetic sources does not read the
           * per-lane mask (see lco_materialize_bool_arm); v_select's predicate
           * operand is the only lane-mask read. */
         struct lco_index lane_predicate;
         enum lco_status status = lco_bool_to_lane_mask(
            ctx, predicate, &lane_predicate, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         struct lco_index true_arm, false_arm;
         status = lco_materialize_bool_arm(ctx, if_true.components[i],
                                           &true_arm, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         status = lco_materialize_bool_arm(ctx, if_false.components[i],
                                           &false_arm, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         const struct lco_index selected =
            lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_select_b32(&ctx->builder, selected, true_arm,
                                     false_arm, lane_predicate))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to build the boolean select");
         result.components[i] = lco_temp(ctx->program, LCO_REG_LANE_MASK);
         if (!lco_build_v_cmp_lg_i32(&ctx->builder, result.components[i],
                                     selected, lco_constant(0)))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to fold the boolean select");
         continue;
      }

      struct lco_index lane_predicate = predicate;
      if (!shared_predicate_valid) {
         enum lco_status status = lco_materialize_bcsel_lane_predicate(
            ctx, predicate, &lane_predicate, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      } else {
         lane_predicate = shared_predicate;
      }

      struct lco_index true_value, false_value;
      enum lco_status status = lco_prepare_vop_source(
         ctx, if_true.components[i], &true_value, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      status = lco_prepare_vop_source(ctx, if_false.components[i], &false_value,
                                     error, error_size);
      if (status != LCO_SUCCESS)
         return status;

      const struct lco_index dest = words == 2 ? result.components[i] :
                                                lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_select_b32(&ctx->builder, dest, true_value,
                                  false_value, lane_predicate)) {
         const enum lco_status builder_status =
            lco_builder_failure(ctx);
         return lco_isel_error(error, error_size, builder_status,
                               "failed to build conditional select");
      }
      result.components[i] = dest;
   }

   if (!lco_set_ssa(ctx, &alu->def, result)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid bcsel SSA definition");
   }
   return LCO_SUCCESS;
}

