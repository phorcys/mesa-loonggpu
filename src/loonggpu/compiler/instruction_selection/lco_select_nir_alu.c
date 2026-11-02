/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_instruction_selection.h"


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
   if (op == nir_op_urol) {
      count = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_ineg_i32(&ctx->builder, count, src1))
         return NULL;
   }
   const struct lco_index masked_count =
      lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_and_b32(&ctx->builder, masked_count, count,
                            lco_constant(31)))
      return NULL;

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


static enum lco_status
lco_prepare_vop_immediate_source(struct lco_isel_context *ctx,
                                 struct lco_index value,
                                 struct lco_index *result, char *error,
                                 size_t error_size)
{
   if (lco_is_vgpr_value(value) && !value.modifiers) {
      *result = value;
      return LCO_SUCCESS;
   }
   if (!lco_is_vop_source(value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "immediate ALU source is not a register");
   }

   *result = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mov_b32(&ctx->builder, *result, value) ||
       !lco_build_check(&ctx->builder)) {
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to materialize an immediate ALU source");
   }
   return LCO_SUCCESS;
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
      struct lco_index left_pair[2];
      enum lco_status status = lco_materialize_wide_vgpr_pair(
         ctx, &left, 0, left_pair, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      struct lco_index count;
      status = lco_prepare_vop_source(ctx, right.components[0], &count,
                                      error, error_size);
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
               ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
                  ? LCO_ERROR_OUT_OF_MEMORY
                  : LCO_ERROR_INVALID_IR;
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
            ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
               ? LCO_ERROR_OUT_OF_MEMORY
               : LCO_ERROR_INVALID_IR;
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
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to negate the f64 subtrahend");
      }
      struct lco_index neg_pair[2] = {
         lco_temp(ctx->program, LCO_REG_VGPR),
         lco_temp(ctx->program, LCO_REG_VGPR),
      };
      if (!lco_build_p_parallelcopy2(
             &ctx->builder, neg_pair[0], neg_pair[1], right_pair[0],
             neg_hi)) {
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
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
      instruction = lco_build_v_min_f64(
         &ctx->builder, dest[0], dest[1], left_pair[0], left_pair[1],
         right_pair[0], right_pair[1]);
      break;
   case nir_op_fmax:
      instruction = lco_build_v_max_f64(
         &ctx->builder, dest[0], dest[1], left_pair[0], left_pair[1],
         right_pair[0], right_pair[1]);
      break;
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
         ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
            ? LCO_ERROR_OUT_OF_MEMORY
            : LCO_ERROR_INVALID_IR;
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
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to materialize the sign mask");
   }
   struct lco_index hi_new = lco_temp(ctx->program, LCO_REG_VGPR);
   if (alu->op == nir_op_fneg) {
      if (!lco_build_v_xor_b32(&ctx->builder, hi_new, pair[1],
                               sign_mask))
         return lco_isel_error(error, error_size,
                               LCO_ERROR_OUT_OF_MEMORY,
                               "failed to negate the f64 sign");
   } else {
      if (!lco_build_v_and_b32(&ctx->builder, hi_new, pair[1],
                               sign_mask))
         return lco_isel_error(error, error_size,
                               LCO_ERROR_OUT_OF_MEMORY,
                               "failed to mask the f64 sign");
   }
   struct lco_index result_pair[2] = {
      lco_temp(ctx->program, LCO_REG_VGPR),
      lco_temp(ctx->program, LCO_REG_VGPR),
   };
   if (!lco_build_p_parallelcopy2(&ctx->builder, result_pair[0],
                                  result_pair[1], pair[0], hi_new))
      return lco_isel_error(error, error_size,
                            LCO_ERROR_OUT_OF_MEMORY,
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
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "64-bit unary ALU opcode is not implemented");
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

    /* f64 -> f16 must not go through f32: the f32 intermediate rounds twice,
     * and for a half subnormal it is coarser than the true value.  The
     * single-rounding sequence is built in preprocessing
     * (lco_lower_f2f16_from_f64_instr), where it can compare the f64 source
     * against the f32 residual; reaching this point means a program skipped
     * that lowering, and refusing is better than rounding twice. */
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
               ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
                  ? LCO_ERROR_OUT_OF_MEMORY : LCO_ERROR_INVALID_IR,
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
            ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
               ? LCO_ERROR_OUT_OF_MEMORY
               : LCO_ERROR_INVALID_IR;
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
         ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
            ? LCO_ERROR_OUT_OF_MEMORY
            : LCO_ERROR_INVALID_IR;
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
         ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
            ? LCO_ERROR_OUT_OF_MEMORY
            : LCO_ERROR_INVALID_IR;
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
         ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
            ? LCO_ERROR_OUT_OF_MEMORY
            : LCO_ERROR_INVALID_IR;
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

   const struct lco_index dot = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_instr *instruction = NULL;
   switch (alu->op) {
   case nir_op_sdot_4x8_iadd:
      instruction = lco_build_v_dp4a_i8_i8_i32(
         &ctx->builder, dot, src[0], src[1]);
      break;
   case nir_op_udot_4x8_uadd:
      instruction = lco_build_v_dp4a_u8_u8_i32(
         &ctx->builder, dot, src[0], src[1]);
      break;
   case nir_op_sudot_4x8_iadd:
      /* Mixed sign dot products are not commutative; the signed operand
       * stays in the first source slot. */
      instruction = lco_build_v_dp4a_i8_u8_i32(
         &ctx->builder, dot, src[0], src[1]);
      break;
   default:
      return LCO_SUCCESS;
   }
   if (!instruction) {
      const enum lco_status builder_status =
         ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
            ? LCO_ERROR_OUT_OF_MEMORY
            : LCO_ERROR_INVALID_IR;
      return lco_isel_error(error, error_size, builder_status,
                            "failed to build an 8-bit dot product");
   }

   struct lco_index dest = dot;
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
      if (!lco_build_v_add_i32(&ctx->builder, dest, unused_carry, dot,
                               prepared_addend)) {
         const enum lco_status builder_status =
            ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
               ? LCO_ERROR_OUT_OF_MEMORY
               : LCO_ERROR_INVALID_IR;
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
         ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
            ? LCO_ERROR_OUT_OF_MEMORY
            : LCO_ERROR_INVALID_IR;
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
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to materialize an SCC boolean");
   }
   *result = lco_temp(ctx->program, LCO_REG_LANE_MASK);
   if (!lco_build_v_cmp_lg_i32(&ctx->builder, *result, value,
                               lco_constant(0)))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to normalize a boolean to a lane mask");
   return LCO_SUCCESS;
}


/* Convert a boolean operand to a data-domain VGPR.  A lane mask must be
 * saved immediately: the hardware clears it at the next vector
 * instruction, so the select right here is its single consumer. */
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
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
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
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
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
   struct lco_index dest;
   struct lco_instr *instruction = NULL;
   if (both_scalar) {
      dest = lco_temp(ctx->program, LCO_REG_SGPR);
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

   /* LG200 hardware lane masks survive only until the next vector
    * instruction, so a scalar AND of two masks breaks whenever any
    * vector instruction interleaves between the definitions and the AND.
    * Convert both operands to data-domain VGPRs and combine those; the
    * consumers re-materialize the mask with v_cmp_lg right before their
    * own use. */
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
   struct lco_index pair[2] = {
      lco_temp(ctx->program, LCO_REG_VGPR),
      lco_temp(ctx->program, LCO_REG_VGPR),
   };
   if (!lco_build_p_parallelcopy2(&ctx->builder, pair[0], pair[1],
                                  lo.components[0], hi.components[0])) {
      const enum lco_status status =
         ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
            ? LCO_ERROR_OUT_OF_MEMORY
            : LCO_ERROR_INVALID_IR;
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
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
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


/* The ult that consumes an integer add's carry-out, if that is the only thing
 * the add's result is used for.
 *
 * nir_lower_int64 turns a 64-bit address bump into exactly
 *
 *    %s = iadd %lhs, %rhs
 *    %c = ult %s, %lhs          ; the carry-out of that same add
 *    %z = b2i32 %c
 *    %h = iadd %hi, %z
 *
 * and v_add_u32 writes dst[1] = (sum < lhs), exactly that predicate.  For a
 * wrapped sum (sum < lhs) and (sum < rhs) are both true, and for an unwrapped
 * one both are false, so the carry is the predicate whichever operand the
 * compare names.
 *
 * v_add_i32 does not write a carry-out, so only an add whose carry is actually
 * read switches to v_add_u32 and every other site keeps its bytes. */
static nir_alu_instr *
lco_iadd_carry_compare(nir_alu_instr *alu)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 32)
      return NULL;
   nir_alu_instr *compare = NULL;
   nir_foreach_use(use, &alu->def) {
      nir_instr *user = nir_src_use_instr(use);
      if (!user || user->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *candidate = nir_instr_as_alu(user);
      if (candidate->op != nir_op_ult ||
          candidate->def.num_components != 1 ||
          candidate->def.bit_size != 1)
         continue;
      nir_def *other = NULL;
      for (unsigned side = 0; side < 2; ++side) {
         if (candidate->src[side].src.ssa == &alu->def)
            other = candidate->src[1 - side].src.ssa;
      }
      if (!other ||
          (other != alu->src[0].src.ssa && other != alu->src[1].src.ssa))
         continue;
      /* Other uses (the 64-bit pack of the address, for instance) do not
       * prevent the reuse; only the emission order does, and that is checked
       * when the compare itself is selected. */
      if (!compare)
         compare = candidate;
   }
   return compare;
}



/* Whether a 32-bit subtract's borrow-out is actually read, i.e. whether some
 * ult compares the subtrahend's two sources in the same order.
 *
 * nir_lower_int64 lowers a 64-bit subtract as
 *
 *    %lo = isub %x_lo, %y_lo
 *    %b  = ineg (b2i32 (ult %x_lo, %y_lo))      ; the borrow of that same sub
 *    %hi = iadd (isub %x_hi, %y_hi), %b
 *
 * so the compare recomputes a predicate the subtract already produces.
 * v_sub_u32 writes dst[1] = (src[0] < src[1]) while v_sub_i32 writes only the
 * difference, so the form switches opcode exactly when the borrow is read - the
 * same rule the add side follows for its carry. */
static bool
lco_isub_borrow_read(struct lco_isel_context *ctx, const nir_alu_instr *alu)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 32)
      return false;
   const nir_def *left = alu->src[0].src.ssa;
   const nir_def *right = alu->src[1].src.ssa;
   nir_foreach_block(block, ctx->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         const nir_alu_instr *candidate = nir_instr_as_alu(instr);
         if (candidate->op != nir_op_ult || candidate->def.bit_size != 1)
            continue;
         if (candidate->src[0].src.ssa == left &&
             candidate->src[1].src.ssa == right)
            return true;
      }
   }
   return false;
}

/* True when @instr is the instruction the builder emitted last, i.e. no other
 * instruction has been selected since.  The compare-result lane mask only
 * survives until the next vector instruction, so this is the whole safety
 * condition for reusing an add's carry. */
static bool
lco_isel_last_instruction(struct lco_isel_context *ctx,
                          struct lco_instr *instr)
{
   struct lco_block *block = ctx->builder.block;
   return block && instr && block->instruction_count &&
          block->instructions[block->instruction_count - 1] == instr;
}


/* NIR's fmin/fmax are min_num/max_num: a NaN operand is ignored and the other
 * one is returned.  v_min_f32/v_max_f32 do the opposite - they propagate the
 * NaN - so a plain mapping makes isnan(min(x, 1.0)) false in the shader while
 * the value reads back as NaN.  This predicate answers "can this operand be NaN
 * at all", and only then does the selector pay for the correction; a wrong
 * "yes" costs instructions, a wrong "no" would cost correctness, so the list of
 * producers is deliberately short. */
static bool
lco_scalar_is_nan_free(const nir_scalar *scalar)
{
   if (!scalar || !scalar->def)
      return false;
   if (nir_scalar_is_const(*scalar)) {
      if (scalar->def->bit_size != 32)
         return true;
      return !isnan(nir_scalar_as_float(*scalar));
   }
   const nir_alu_instr *producer = nir_def_as_alu_or_null(scalar->def);
   if (!producer)
      return false;
   switch (producer->op) {
   /* Integer and boolean to float: finite by construction (a large integer
    * can reach an infinity, which is not a NaN). */
   case nir_op_i2f32:
   case nir_op_u2f32:
   case nir_op_b2f32:
      return true;
   /* A select is NaN-free when both arms are, which is the shape the front
    * ends leave behind for "this value or a default". */
   case nir_op_bcsel: {
      const nir_scalar taken = {.def = producer->src[1].src.ssa,
                                .comp = scalar->comp};
      const nir_scalar otherwise = {.def = producer->src[2].src.ssa,
                                    .comp = scalar->comp};
      return lco_scalar_is_nan_free(&taken) &&
             lco_scalar_is_nan_free(&otherwise);
   }
   default:
      return false;
   }
}

enum lco_status
lco_select_binary_alu(struct lco_isel_context *ctx, nir_alu_instr *alu,
                      char *error, size_t error_size)
{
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
      enum lco_status status =
         use_scalar
            ? lco_prepare_sop_source(ctx, left_value, &src0, error,
                                     error_size)
            : lco_prepare_vop_source(ctx, left_value, &src0, error,
                                     error_size);
      if (status != LCO_SUCCESS)
         return status;
      status = use_scalar
                  ? lco_prepare_sop_source(ctx, right_value, &src1,
                                           error, error_size)
                  : lco_prepare_vop_source(ctx, right_value, &src1,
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
         const nir_scalar left_scalar =
            nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[i]);
         const nir_scalar right_scalar =
            nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[i]);
         const bool left_nan_free = lco_scalar_is_nan_free(&left_scalar);
         const bool right_nan_free = lco_scalar_is_nan_free(&right_scalar);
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
      case nir_op_iadd: {
         const struct lco_index carry =
            lco_temp(ctx->program, LCO_REG_LANE_MASK);
         /* Only the form whose carry-out a following ult reads switches
          * opcode; every other add keeps v_add_i32 and its exact bytes. */
         const nir_alu_instr *carry_compare = lco_iadd_carry_compare(alu);
         instruction =
            carry_compare
               ? lco_build_v_add_u32(&ctx->builder, dest, carry, src0, src1)
               : lco_build_v_add_i32(&ctx->builder, dest, carry, src0, src1);
         if (instruction && carry_compare) {
            ctx->carry_add_instr = instruction;
            ctx->carry_add_value = carry;
            ctx->carry_add_sum = &alu->def;
            ctx->carry_add_left = alu->src[0].src.ssa;
            ctx->carry_add_right = alu->src[1].src.ssa;
         }
         break;
      }
      case nir_op_isub: {
         const struct lco_index carry =
            lco_temp(ctx->program, LCO_REG_LANE_MASK);
         /* Only the form whose borrow a following ult reads switches opcode;
          * every other subtract keeps v_sub_i32 and its exact bytes. */
         instruction =
            lco_isub_borrow_read(ctx, alu)
               ? lco_build_v_sub_u32(&ctx->builder, dest, carry, src0, src1)
               : lco_build_v_sub_i32(&ctx->builder, dest, carry, src0, src1);
         break;
      }
      case nir_op_imul:
         instruction = lco_build_v_mul_i32(&ctx->builder, dest, src0, src1);
         break;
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
            ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
               ? LCO_ERROR_OUT_OF_MEMORY
               : LCO_ERROR_INVALID_IR;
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
               ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
                  ? LCO_ERROR_OUT_OF_MEMORY
                  : LCO_ERROR_INVALID_IR;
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
            ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
               ? LCO_ERROR_OUT_OF_MEMORY
               : LCO_ERROR_INVALID_IR;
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
      const uint32_t mask = source.bit_size == 8 ? 0xff : 0xffff;
      for (unsigned i = 0; i < components; ++i) {
         struct lco_index src;
         enum lco_status status = lco_prepare_vop_source(
            ctx, source.components[i], &src, error, error_size);
         if (status != LCO_SUCCESS)
            return status;

         /* A uniform source stays in the scalar domain: widening a value that
          * lives in an SGPR must not silently demote it to a VGPR, or a uniform
          * push-constant index becomes a VGPR and fails the texture-handle
          * contract (DXVK's sampler heap indexes its sampler array with a
          * 16-bit push constant). */
         const bool scalar_source = lco_is_sgpr_value(source.components[i]);
         const struct lco_index dest =
            lco_temp(ctx->program,
                     scalar_source ? LCO_REG_SGPR : LCO_REG_VGPR);
         struct lco_instr *instruction = NULL;
         if (sign_extend && scalar_source) {
            instruction = source.bit_size == 8
                             ? lco_build_s_sext_i32_i8(
                                  &ctx->builder, dest, source.components[i])
                             : lco_build_s_sext_i32_i16(
                                  &ctx->builder, dest, source.components[i]);
         } else if (sign_extend) {
            instruction = source.bit_size == 8
                             ? lco_build_v_sext_i32_i8(&ctx->builder, dest,
                                                       src)
                             : lco_build_v_sext_i32_i16(&ctx->builder, dest,
                                                        src);
         } else if (scalar_source) {
            instruction = lco_build_s_and_imm_b32(
               &ctx->builder, dest, source.components[i],
               lco_constant(mask));
         } else {
            struct lco_index mask_src;
            status = lco_prepare_vop_source(ctx, lco_constant(mask),
                                            &mask_src, error, error_size);
            if (status != LCO_SUCCESS)
               return status;
            instruction = lco_build_v_and_b32(&ctx->builder, dest, src,
                                               mask_src);
         }
         if (!instruction) {
            const enum lco_status builder_status =
               ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
                  ? LCO_ERROR_OUT_OF_MEMORY
                  : LCO_ERROR_INVALID_IR;
            return lco_isel_error(error, error_size, builder_status,
                                  "failed to build integer conversion");
         }
         result.components[i] = dest;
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
      /*
       * A lane mask is a 32-bit mask register: instructions that take it as a
       * per-lane predicate (v_select, the mask operand of v_cmp) read bit i
       * for lane i, but used as an ordinary v_cmp DATA operand it is read as
       * the whole mask word.  Comparing it against zero that way is a UNIFORM
       * test - false on every lane as soon as the mask is non-empty - so
       * boolean negation would come out false everywhere.
       *
       * Save the mask into per-lane data first - the same idiom the boolean
       * compare and the bcsel predicate already use - then invert in the data
       * domain: v_cmp_eq(data, 0) is true exactly on the lanes whose predicate
       * was false, and v_cmp only writes active lanes, so the active-lane
       * restriction is preserved.
       */
      struct lco_index data;
      enum lco_status save_status =
         lco_bool_operand_to_vgpr(ctx, predicate, &data, error, error_size);
      if (save_status != LCO_SUCCESS)
         return save_status;
      dest = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      instruction = lco_build_v_cmp_eq_i32(&ctx->builder, dest, data,
                                           lco_constant(0));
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
      /* A data-domain boolean (0xffff/0 or 0xffffffff/0): flipping all
       * 32 bits keeps a non-zero truth value non-zero. */
      dest = lco_temp(ctx->program, LCO_REG_VGPR);
      instruction = lco_build_v_xor_imm_b32(
         &ctx->builder, dest, predicate, lco_constant(UINT32_MAX));
   } else {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "boolean negation predicate class is not implemented");
   }
   if (!instruction) {
      const enum lco_status builder_status =
         ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
            ? LCO_ERROR_OUT_OF_MEMORY
            : LCO_ERROR_INVALID_IR;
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
       /* f2f16 from a 64-bit source is not a single instruction either;
        * entering here lets lco_select_f64_conversion narrow through f32. */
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
                                     LCO_ERROR_OUT_OF_MEMORY,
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
                                     LCO_ERROR_OUT_OF_MEMORY,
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
         enum lco_status status = lco_prepare_vop_source(
            ctx, source.components[i], &src, error, error_size);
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
                                     ctz_value, zero_mask) ||
             !lco_build_check(&ctx->builder))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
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
      case nir_op_fcos_normalized_2_pi: {
         const struct lco_index fractional =
            lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_fract_f32(&ctx->builder, fractional, src))
            break;
         instruction = alu->op == nir_op_fsin_normalized_2_pi
                          ? lco_build_v_sin_f32(&ctx->builder, dest,
                                                fractional)
                          : lco_build_v_cos_f32(&ctx->builder, dest,
                                                fractional);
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
      case nir_op_f2f16_rd:
      case nir_op_f2f16_ru:
         /* LG200 exposes exactly one f32->f16 narrowing carrier,
          * v_fcvt_f16_f32; the ISA table has no rounding-mode operand for it
          * (rows 604-607 carry only mod2/clmp1/PJ2), so every NIR rounding
          * variant selects the same instruction.  The narrower modes are
          * legalized where the Vulkan feature requires them rather than
          * emulated here. */
         instruction = lco_build_v_fcvt_f16_f32(&ctx->builder, dest, src);
         break;
      case nir_op_f2f32:
         instruction = lco_build_v_fcvt_f32_f16(&ctx->builder, dest, src);
         break;
      default:
         break;
      }
selected:
      if (!instruction) {
         const enum lco_status builder_status =
            ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
               ? LCO_ERROR_OUT_OF_MEMORY
               : LCO_ERROR_INVALID_IR;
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


/* clamp(x, lo, hi) arriving as fmax(fmin(x, hi), lo) (or the mirrored
 * fmin(fmax(x, lo), hi)) lower to the ternary median: v_med3_f32 sorts a NaN
 * to a bound, while the plain fmin/fmax pair propagates NaN. */
enum lco_status
lco_try_select_clamp(struct lco_isel_context *ctx, nir_alu_instr *alu,
                     bool *matched, char *error, size_t error_size)
{
   *matched = false;
   if (alu->def.num_components != 1 || alu->def.bit_size != 32 ||
       (alu->op != nir_op_fmin && alu->op != nir_op_fmax))
      return LCO_SUCCESS;
   const nir_op inner_op = alu->op == nir_op_fmax ? nir_op_fmin : nir_op_fmax;
    /* clamp(x, lo, hi) reaches the backend as fmin(fmax(x, lo), hi) (or the
     * mirrored fmax(fmin(x, hi), lo)).  That pair propagates a NaN input on
     * this hardware, but NIR's fmin/fmax are NaN-ignoring (nir_opt_algebraic
     * rewrites bcsel(flt(b, a), b, a) with "a is a number" into fmin), so NIR
     * folds isnan(clamp()) to false and the shader reports "not NaN" for a
     * value that reads back as NaN.  v_med3_f32 sorts a NaN to one of the
     * bounds, which matches the folded expectation, and for lo <= hi the median
     * is exactly the clamp.  The two bounds are the inner op's operands and
     * the outer op's other operand; the median is symmetric, so which inner
     * operand is x and which is lo does not matter. */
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
      const double c_value = nir_scalar_as_float(c_scalar);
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
      const bool outer_is_min = alu->op == nir_op_fmin;
      int bound_side = -1;
      for (unsigned side = 0; side < 2 && bound_side < 0; ++side) {
         const nir_alu_src *na = &inner->src[side];
         if (na->src.ssa == NULL)
            continue;
         const nir_scalar bound =
            nir_get_scalar(na->src.ssa, na->swizzle[0]);
         if (!nir_scalar_is_const(bound))
            continue;
         const double bound_value = nir_scalar_as_float(bound);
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
      /* The median needs a fresh VGPR definition: an uninitialized index makes
       * lco_builder_insert reject the opcode's VGPR def type. */
      const struct lco_index median =
         lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_med3_f32(&ctx->builder, median, vop[0], vop[1],
                                vop[2]))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build a clamp median");
      /* v_med3_f32 propagates a NaN operand, so the median needs the value
       * NIR's own min/max pair would produce for a NaN input.  A NaN operand
       * makes the inner op return its other operand - the inner bound - and the
       * outer op then keeps whichever of that bound and the outer constant it
       * selects.  That is the inner bound, vop[bound_side]. */
      const struct lco_index nan = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      const struct lco_index result = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_cmp_neq_f32(&ctx->builder, nan, median, median) ||
          !lco_build_v_select_b32(&ctx->builder, result, vop[bound_side],
                                  median, nan))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build a NaN-safe clamp");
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
      case nir_op_ffma:
      case nir_op_ffma_weak:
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
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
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

    /* 1.0f / 255.0f, the unorm8 scaling factor.  It is not one of the VOP
     * inline constants, so materialise it in a VGPR: the raw constant makes the
     * encoder reject the multiply ('v_mul_f32 source 1 is not a VOP selector
     * ... reg 998277249'). */
   const uint32_t scale = 0x3b808081u;
   struct lco_index scale_reg;
   enum lco_status scale_status = lco_materialize_vgpr(
      ctx, lco_constant(scale), &scale_reg, error, error_size);
   if (scale_status != LCO_SUCCESS)
      return scale_status;

   struct lco_index converted[4];
   for (unsigned i = 0; i < 4; ++i) {
      struct lco_index byte = lco_temp(ctx->program, LCO_REG_VGPR);
      bool built;
      if (i == 0) {
         built = lco_build_v_and_imm_b32(&ctx->builder, byte, packed,
                                         lco_constant(0xffu));
      } else {
         struct lco_index shifted = lco_temp(ctx->program, LCO_REG_VGPR);
         built = lco_build_v_srlrev_imm_b32(&ctx->builder, shifted, packed,
                                            lco_constant(8u * i)) &&
                 lco_build_v_and_imm_b32(&ctx->builder, byte, shifted,
                                         lco_constant(0xffu));
      }
      /* Separate temporaries: v_mul_f32 has no two-address form, so the
       * widened value cannot be written back into its own source register
       * (the pre-RA validator rejects a re-defined temporary). */
      struct lco_index widened = lco_temp(ctx->program, LCO_REG_VGPR);
      converted[i] = lco_temp(ctx->program, LCO_REG_VGPR);
      built = built &&
              lco_build_v_fcvt_f32_u32(&ctx->builder, widened, byte) &&
              lco_build_v_mul_f32(&ctx->builder, converted[i], widened,
                                  scale_reg);
      if (!built) {
         const enum lco_status builder_status =
            ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
               ? LCO_ERROR_OUT_OF_MEMORY
               : LCO_ERROR_INVALID_IR;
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
               ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
                  ? LCO_ERROR_OUT_OF_MEMORY
                  : LCO_ERROR_INVALID_IR;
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
         ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
            ? LCO_ERROR_OUT_OF_MEMORY
            : LCO_ERROR_INVALID_IR;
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

/* pack_uvec2_to_uint / pack_uvec4_to_uint: concatenate two 16-bit or four
 * 8-bit lanes into one 32-bit word.  nir_opt_algebraic emits these as the
 * final step of the GLSL packUnorm/packSnorm builtins once the driver asks
 * it to lower them (see the pack options in lco_nir_preprocess.c); the
 * clamp, scale, round and convert steps in front of it are ordinary NIR ALU
 * that the selector already covers.  There is no generic lowering for the
 * concatenation itself outside nir_lower_alu_width, which this driver does
 * not run, so it stays native - the same reason unpack_unorm_4x8 is native.
 * The lanes arrive already clamped, so a mask is all the sign handling the
 * signed packs need: pack_snorm truncates through a two's-complement
 * convert and the mask keeps exactly the low lane. */
enum lco_status
lco_select_pack_uvec_to_uint(struct lco_isel_context *ctx, nir_alu_instr *alu,
                             char *error, size_t error_size)
{
   const bool wide = alu->op == nir_op_pack_uvec4_to_uint;
   const unsigned lanes = wide ? 4u : 2u;
   const unsigned lane_bits = wide ? 8u : 16u;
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

   struct lco_index word = lco_constant(0);
   for (unsigned i = 0; i < lanes; ++i) {
      struct lco_index lane;
      enum lco_status status = lco_prepare_vop_source(
         ctx, source.components[i], &lane, error, error_size);
      if (status != LCO_SUCCESS)
         return status;

      struct lco_index masked = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_and_imm_b32(&ctx->builder, masked, lane,
                                   lco_constant(lane_mask))) {
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "failed to mask a pack_uvec lane");
      }
      if (i == 0) {
         word = masked;
         continue;
      }

      /* The shift amount is not a VOP inline constant, so materialise it
       * in a VGPR rather than passing the raw literal. */
      struct lco_index amount;
      status = lco_materialize_vgpr(ctx, lco_constant(lane_bits * i), &amount,
                                    error, error_size);
      if (status != LCO_SUCCESS)
         return status;

      struct lco_index placed = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_sll_b32(&ctx->builder, placed, masked, amount)) {
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "failed to place a pack_uvec lane");
      }

      struct lco_index combined = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_or_b32(&ctx->builder, combined, word, placed)) {
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "failed to merge a pack_uvec lane");
      }
      word = combined;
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
         ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
            ? LCO_ERROR_OUT_OF_MEMORY
            : LCO_ERROR_INVALID_IR;
      return lco_isel_error(error, error_size, builder_status,
                            "failed to split the packed half word");
   }

   const struct lco_index halves[2] = {lo, hi};
   struct lco_index converted[2];
   for (unsigned i = 0; i < 2; ++i) {
      converted[i] = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_fcvt_f32_f16(&ctx->builder, converted[i], halves[i])) {
         const enum lco_status builder_status =
            ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
               ? LCO_ERROR_OUT_OF_MEMORY
               : LCO_ERROR_INVALID_IR;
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
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to narrow a uniform boolean");
      result = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_select_b32(&ctx->builder, result, one, zero,
                                  lco_fixed(LCO_REG_SCC, 0x80)))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to narrow a uniform boolean");
   } else {
      result = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      if (!lco_build_v_cmp_lg_i32(&ctx->builder, result, value,
                                  lco_constant(0)))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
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


/*
 * b2f64: a 1-bit predicate as a double (0.0 / 1.0).
 *
 * There is no 64-bit boolean-select converter, and none is needed: the value
 * equals f2f64 of the same predicate's 32-bit float form.  Select the 0/1.0f
 * pair on the b2f32 path, then widen with v_fcvt_f64_f32.  Deriving it this way
 * keeps one implementation of the 0.0/1.0 choice and one of the f32->f64
 * conversion.
 */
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
      struct lco_index one, zero;
      enum lco_status status = lco_materialize_vgpr(
         ctx, lco_constant(UINT32_C(0x3c00)), &one, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      status = lco_materialize_vgpr(ctx, lco_constant(0), &zero, error,
                                    error_size);
      if (status != LCO_SUCCESS)
         return status;
      struct lco_index predicate_mask = predicate;
      if (predicate.reg_class == LCO_REG_VGPR) {
         /* A data-domain boolean must be normalized to a lane mask before it
          * can select between VGPR values. */
         status = lco_bool_to_lane_mask(ctx, predicate, &predicate_mask,
                                        error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
      result.components[i] = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_select_b32(&ctx->builder, result.components[i], one,
                                  zero, predicate_mask))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build boolean conversion selection");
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

   struct lco_index zero, one;
   enum lco_status status = lco_materialize_vgpr(
      ctx, lco_constant(0), &zero, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   status = lco_materialize_vgpr(ctx, lco_constant(UINT32_C(0x3f800000)),
                                 &one, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   struct lco_index predicate_mask = predicate;
   if (predicate.reg_class == LCO_REG_VGPR ||
       predicate.reg_class == LCO_REG_SGPR ||
       predicate.reg_class == LCO_REG_SCC) {
      status = lco_bool_to_lane_mask(ctx, predicate, &predicate_mask, error,
                                     error_size);
      if (status != LCO_SUCCESS)
         return status;
   }

   const struct lco_index as_f32 = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_select_b32(&ctx->builder, as_f32, one, zero,
                               predicate_mask))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to build the b2f64 float selection");

   struct lco_index wide_src;
   status = lco_prepare_vop_source(ctx, as_f32, &wide_src, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   const struct lco_index dest[2] = {
      lco_temp(ctx->program, LCO_REG_VGPR),
      lco_temp(ctx->program, LCO_REG_VGPR),
   };
   if (!lco_build_v_fcvt_f64_f32(&ctx->builder, dest[0], dest[1], wide_src))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to widen the b2f64 selection");

   const struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 64,
      .components = { dest[0], dest[1] },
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
                        error, error_size, LCO_ERROR_OUT_OF_MEMORY,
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
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to build scalar boolean conversion");
         continue;
      }

      struct lco_index one, zero;
      enum lco_status status = lco_materialize_vgpr(
         ctx, lco_constant(true_value), &one, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      status = lco_materialize_vgpr(ctx, lco_constant(0), &zero, error,
                                    error_size);
      if (status != LCO_SUCCESS)
         return status;
      struct lco_index predicate_mask = predicate;
      if (predicate.reg_class == LCO_REG_VGPR) {
         /* A data-domain boolean must be normalized to a lane mask before
          * it can select between VGPR values. */
         status = lco_bool_to_lane_mask(ctx, predicate, &predicate_mask,
                                        error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
      result.components[i] = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_select_b32(&ctx->builder, result.components[i], one,
                                  zero, predicate_mask))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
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

    /* An 8-bit integer operand is masked to its own width by
     * lco_prepare_compare_immediate_source, so after that it is an ordinary
     * unsigned 0..255 value and the 32-bit integer immediates give the right
     * answer.  There is no 8-bit immediate compare carrier in the ISA table,
     * and none is needed: the compared registers hold the masked value. */
   if (bit_size == 8) {
      switch (op) {
      case nir_op_ieq:
         return lco_build_v_cmp_imm_eq_i32(&ctx->builder, dest, dynamic,
                                           immediate);
      case nir_op_ine:
         return lco_build_v_cmp_imm_lg_i32(&ctx->builder, dest, dynamic,
                                           immediate);
      case nir_op_ige:
         return immediate_side == LCO_IMMEDIATE_LEFT
                   ? lco_build_v_cmp_imm_le_u32(&ctx->builder, dest, dynamic,
                                                 immediate)
                   : lco_build_v_cmp_imm_ge_u32(&ctx->builder, dest, dynamic,
                                                 immediate);
      case nir_op_ilt:
         return immediate_side == LCO_IMMEDIATE_LEFT
                   ? lco_build_v_cmp_imm_gt_u32(&ctx->builder, dest, dynamic,
                                                 immediate)
                   : lco_build_v_cmp_imm_lt_u32(&ctx->builder, dest, dynamic,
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


static enum lco_status
lco_prepare_compare_register_source(struct lco_isel_context *ctx,
                                    struct lco_index value,
                                    unsigned bit_size,
                                    struct lco_index *source, char *error,
                                    size_t error_size)
{
   if (bit_size == 32 || value.kind == LCO_INDEX_CONSTANT)
      return lco_prepare_vop_source(ctx, value, source, error, error_size);
   if (bit_size != 16 && bit_size != 8)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "compare source bit size is not implemented");

   const bool scalar = lco_is_sgpr_value(value);
   struct lco_index dynamic = value;
   if (!scalar) {
      enum lco_status status = lco_prepare_vop_immediate_source(
         ctx, value, &dynamic, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }

   /* The 32-bit compare reads the full register, so a narrow integer operand
    * is masked to its own width first: an 8- or 16-bit value can carry
    * garbage above its width (the producer only widens with extend/bitcast
    * forms that leave the high bits undefined), and comparing that would
    * disagree with the source language. */
   const uint32_t narrow_mask = bit_size == 16 ? 0xffffu : 0xffu;
   const struct lco_index masked = lco_temp(
      ctx->program, scalar ? LCO_REG_SGPR : LCO_REG_VGPR);
   struct lco_instr *instruction =
      scalar ? lco_build_s_and_imm_b32(&ctx->builder, masked, dynamic,
                                       lco_constant(narrow_mask))
             : lco_build_v_and_imm_b32(&ctx->builder, masked, dynamic,
                                       lco_constant(narrow_mask));
   if (!instruction) {
      const enum lco_status status =
         ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
            ? LCO_ERROR_OUT_OF_MEMORY
            : LCO_ERROR_INVALID_IR;
      return lco_isel_error(error, error_size, status,
                            "failed to mask a 16-bit compare source");
   }

   *source = masked;
   return LCO_SUCCESS;
}


static enum lco_status
lco_prepare_compare_immediate_source(struct lco_isel_context *ctx,
                                     struct lco_index value,
                                     unsigned bit_size,
                                     struct lco_index *source, char *error,
                                     size_t error_size)
{
   enum lco_status status = lco_prepare_vop_immediate_source(
      ctx, value, source, error, error_size);
   if (status != LCO_SUCCESS || bit_size == 32)
      return status;
   if (bit_size != 16 && bit_size != 8)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "immediate compare source bit size is not implemented");

   /* Same reason as the register form: mask the operand to its own width so
    * the 32-bit compare cannot see undefined high bits. */
   const uint32_t narrow_mask = bit_size == 16 ? 0xffffu : 0xffu;
   const struct lco_index masked = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_and_imm_b32(&ctx->builder, masked, *source,
                                lco_constant(narrow_mask))) {
      status = ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
                  ? LCO_ERROR_OUT_OF_MEMORY
                  : LCO_ERROR_INVALID_IR;
      return lco_isel_error(error, error_size, status,
                            "failed to mask a narrow immediate compare source");
   }

   *source = masked;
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
            error, error_size, LCO_ERROR_OUT_OF_MEMORY,
            "failed to materialize scalar compare constants");
      }
      instruction =
         lco_build_scalar_compare(ctx, alu->op, dest, src0, src1);
      if (!instruction)
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build scalar compare instruction");
       /* The SGPR boolean result of the sop2 compare is not a selectable
        * condition on hardware, so the compare writes the SCC directly (dest =
        * SCC, the scc,s,s form) and the boolean is materialized from SCC
        * immediately, before any other scalar instruction can clobber it.  The
        * SGPR-destination form (s,s,s) additionally reads a stale SCC on the
        * fourth of four back-to-back chains, so the SCC-destination form is the
        * only used encoding. */
      const struct lco_index materialized =
         lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_select_b32(&ctx->builder, materialized, one, zero,
                                  lco_fixed(LCO_REG_SCC, 0x80))) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_OUT_OF_MEMORY,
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
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build scalar immediate compare");
      }
      /* SCC is a single physical condition register and scalar
       * instructions may overwrite it implicitly.  Preserve the boolean
       * immediately in an ordinary SGPR so independent compare SSA values
       * cannot alias at RA.  Consumers that need SCC (branches) rebuild it
       * immediately before use. */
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
             lco_fixed(LCO_REG_SCC, 0x80))) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_OUT_OF_MEMORY,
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
      enum lco_status status = lco_prepare_compare_immediate_source(
         ctx, dynamic, left.bit_size, &source, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      instruction = lco_build_compare_immediate(
         ctx, alu->op, left.bit_size, dest, source, immediate,
         immediate_side);
      if (!instruction) {
         /* A NULL build is either an unimplemented predicate or an
          * allocation failure; reporting the latter as unsupported turns a
          * retryable OOM into a permanent driver error. */
         const bool oom = ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY;
         return lco_isel_error(
            error, error_size,
            oom ? LCO_ERROR_OUT_OF_MEMORY : LCO_ERROR_UNSUPPORTED,
            oom ? "out of memory building an immediate compare"
                : "immediate compare predicate is not implemented");
      }
      /* This was the one vector-compare path that did not preserve its
       * ephemeral LG200 lane mask.  Back-to-back immediate compares then
       * clobbered every earlier predicate before its NIR consumer. */
      status = lco_bool_operand_to_vgpr(
         ctx, dest, &result.components[i], error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      continue;
   }

   struct lco_index src0, src1;
   enum lco_status status = lco_prepare_compare_register_source(
      ctx, left_value, left.bit_size, &src0, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   status = lco_prepare_compare_register_source(
      ctx, right_value, right.bit_size, &src1, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   instruction = lco_build_compare_register(
      ctx, alu->op, left.bit_size, dest, src0, src1);
   if (!instruction) {
      const enum lco_status builder_status =
         ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
            ? LCO_ERROR_OUT_OF_MEMORY
            : LCO_ERROR_INVALID_IR;
      return lco_isel_error(error, error_size, builder_status,
                            "failed to build compare instruction");
   }
   /* LG200 hardware lane masks die at the next vector instruction, so
    * back-to-back compares clobber each other's masks before any
    * consumer runs.  Fold the mask into a data-domain 1/0 VGPR right
    * here (the select is the mask's single consumer); the boolean
    * paths re-materialize the mask with v_cmp_lg at the final use. */
   if (dest.reg_class == LCO_REG_LANE_MASK) {
      const struct lco_index saved =
         lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_select_b32(&ctx->builder, saved,
                                  lco_constant(UINT32_MAX),
                                  lco_constant(0), dest))
         return lco_isel_error(error, error_size,
                               LCO_ERROR_OUT_OF_MEMORY,
                               "failed to save a compare lane mask");
      result.components[i] = saved;
   } else {
      result.components[i] = dest;
   }
}
   *out = result;
   return LCO_SUCCESS;
}

enum lco_status
lco_select_compare(struct lco_isel_context *ctx, nir_alu_instr *alu,
                   char *error, size_t error_size)
{
   const unsigned components = alu->def.num_components;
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
   /* ult(add, operand) is the add's own carry-out when the add was the
    * instruction just emitted: the lane mask is still live, and the compare
    * plus the boolean round trip it would otherwise cost (3 instructions per
    * address) are redundant.  See lco_iadd_carry_compare(). */
   /* The carry is a lane mask: it survives only until the next vector
    * instruction, so the very next selected instruction has to consume it.
    * The int64 lowering always puts the b2i32 there; any other shape keeps
    * the ordinary compare. */
   bool carry_consumed_next = false;
   if (alu->op == nir_op_ult) {
      nir_instr *next = nir_instr_next(&alu->instr);
      if (next && next->type == nir_instr_type_alu) {
         nir_alu_instr *convert = nir_instr_as_alu(next);
         carry_consumed_next =
            (convert->op == nir_op_b2i32 || convert->op == nir_op_b2b32) &&
            convert->def.num_components == 1 &&
            convert->src[0].src.ssa == &alu->def;
      }
   }
   if (alu->op == nir_op_ult && components == 1 && carry_consumed_next &&
       ctx->carry_add_instr &&
       lco_isel_last_instruction(ctx, ctx->carry_add_instr)) {
      nir_def *left_def = alu->src[0].src.ssa;
      nir_def *right_def = alu->src[1].src.ssa;
      nir_def *other = NULL;
      if (left_def == ctx->carry_add_sum)
         other = right_def;
      else if (right_def == ctx->carry_add_sum)
         other = left_def;
      if (other &&
          (other == ctx->carry_add_left || other == ctx->carry_add_right)) {
         const struct lco_isel_value carried = {
            .num_components = 1,
            .bit_size = 1,
            .components = {ctx->carry_add_value},
         };
         if (!lco_set_ssa(ctx, &alu->def, carried))
            return lco_isel_error(error, error_size,
                                  LCO_ERROR_INVALID_IR,
                                  "invalid carry compare SSA definition");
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
      /* A lane mask must be consumed by the immediately following vector
       * instruction.  Preserve both booleans as ordinary VGPR data before
       * comparing them, then preserve the resulting mask immediately too. */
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
          /*
           * Canonicalize each operand through a predicate before taking its
           * data form.  A boolean's DATA representation is class-dependent -
           * a lane mask becomes 0xffffffff/0, an SGPR boolean is
           * 0xffffffff/0, but a VGPR or a folded constant can hold 0xffff/0 -
           * so comparing the raw data of two "true" booleans can come out
           * unequal.
           *
           * lco_bool_to_lane_mask normalizes every class with a
           * compare-against-zero; lco_bool_operand_to_vgpr then yields the
           * canonical 0xffffffff/0 data form for both operands.
           */
         struct lco_index left_mask, right_mask, left_data, right_data;
         enum lco_status status = lco_bool_to_lane_mask(
            ctx, left.components[i], &left_mask, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         status = lco_bool_to_lane_mask(ctx, right.components[i], &right_mask,
                                        error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         status = lco_bool_operand_to_vgpr(ctx, left_mask, &left_data, error,
                                           error_size);
         if (status != LCO_SUCCESS)
            return status;
         status = lco_bool_operand_to_vgpr(ctx, right_mask, &right_data, error,
                                           error_size);
         if (status != LCO_SUCCESS)
            return status;
         if (alu->op == nir_op_ine) {
            /* Two canonical booleans (0xffffffff/0) EXOR to the canonical
             * result, and v_xor's destination is already that form: one
             * instruction where the compare plus its fold back to data costs
             * two, and no lane mask is created, so the "a mask dies at the
             * next vector instruction" hazard cannot arise.  Every 1-bit
             * inequality in the subgroup broadcast shapes paid that extra
             * instruction, and subgroupbroadcast_dvec3 sits 122 instructions
             * over the 16-bit Shader Info limit. */
            const struct lco_index both =
               lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_xor_b32(&ctx->builder, both, left_data,
                                     right_data))
               return lco_isel_error(error, error_size,
                                     LCO_ERROR_OUT_OF_MEMORY,
                                     "failed to build a boolean inequality");
            result.components[i] = both;
            continue;
         }
         const struct lco_index predicate =
            lco_temp(ctx->program, LCO_REG_LANE_MASK);
         if (!lco_build_v_cmp_eq_i32(&ctx->builder, predicate, left_data,
                                     right_data))
            return lco_isel_error(error, error_size,
                                  LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to build a boolean equality");
         status = lco_bool_operand_to_vgpr(
            ctx, predicate, &result.components[i], error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
      if (!lco_set_ssa(ctx, &alu->def, result))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid boolean compare SSA definition");
      return LCO_SUCCESS;
   }
   if (left.bit_size == 64)
      return lco_select_wide_compare(ctx, alu, &left, &right, error,
                                     error_size);

   struct lco_isel_value result = {
      .num_components = components,
      .bit_size = 1,
      .contiguity = components == 1 ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED,
   };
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
                                  lco_constant(0)) ||
          !lco_build_check(&ctx->builder))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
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
                                  lco_fixed(LCO_REG_SCC, 0x80)))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to materialize the SCC condition");
      *lane_predicate = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      if (!lco_build_v_cmp_lg_i32(&ctx->builder, *lane_predicate, data,
                                  lco_constant(0)) ||
          !lco_build_check(&ctx->builder))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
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
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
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
   if (!components || components > LCO_ISEL_MAX_COMPONENTS ||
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
      if ((predicate.kind != LCO_INDEX_TEMP &&
           predicate.kind != LCO_INDEX_FIXED) ||
          (predicate.reg_class != LCO_REG_LANE_MASK &&
           predicate.reg_class != LCO_REG_SGPR &&
           predicate.reg_class != LCO_REG_SCC &&
           predicate.reg_class != LCO_REG_VGPR)) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "bcsel predicate is not a scalar or lane mask");
      }

      const bool scalar_select =
         (predicate.reg_class == LCO_REG_SGPR ||
          predicate.reg_class == LCO_REG_SCC) &&
         lco_is_uniform_value(if_true.components[i]) &&
         lco_is_uniform_value(if_false.components[i]);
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
         struct lco_index condition = lco_fixed(LCO_REG_SCC, 0x80);
         if (predicate.reg_class == LCO_REG_SGPR &&
             !lco_build_s_cmp_ne_i32(&ctx->builder, condition, predicate,
                                     lco_constant(0)))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to rebuild scalar select SCC");
         result.components[i] = lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_build_s_select_b32(&ctx->builder, result.components[i],
                                     true_value, false_value, condition))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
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
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to build the boolean select");
         result.components[i] = lco_temp(ctx->program, LCO_REG_LANE_MASK);
         if (!lco_build_v_cmp_lg_i32(&ctx->builder, result.components[i],
                                     selected, lco_constant(0)))
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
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

      const struct lco_index dest = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_select_b32(&ctx->builder, dest, true_value,
                                  false_value, lane_predicate)) {
         const enum lco_status builder_status =
            ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
               ? LCO_ERROR_OUT_OF_MEMORY
               : LCO_ERROR_INVALID_IR;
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

