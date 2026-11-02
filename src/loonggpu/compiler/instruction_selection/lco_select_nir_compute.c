/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_instruction_selection.h"


/* Compute (CPIPE) dispatch-id selectors.
 *
 * workgroup_id is read from s[kernel_sgpr_cnt + 0..2] and
 * local_invocation_id from v0/v1/v2.  The group count, the local size and the
 * dispatch base come from the implicit-argument block the driver stages behind
 * the kernargs: num_workgroups u32 x/y/z at +0/+4/+8, workgroup_size u16 x/y/z
 * at +12/+14/+16, global_offset i64 x/y/z at +32/+40/+48.  Compute has no
 * constant-root register, so the block is addressed from the kernarg pointer in
 * s[6:7] plus lco_compile_options::cs_implicit_arg_offset.
 *
 * The u16 fields are only 2-byte aligned while the only scalar flat load is
 * the 4-byte load_s_flat_w4, so each field is read from the word containing it
 * and extracted with s_bfe_u32.  No u16 straddles a word: x and y share +12
 * and z is the low half of +16.
 *
 * There is no load_global_invocation_id selector; nir_lower_compute_system_values
 * rewrites it to workgroup_id * workgroup_size + local_invocation_id.
 */


/* Four 16-byte scalar flat loads cover the block: words 0..3 hold the group
 * counts and the u16 local sizes, words 8..13 the three i64 global offsets.
 * The staging base is not an ABI constant, it is whatever the driver passed in
 * lco_compile_options::cs_implicit_arg_offset; only the block-relative offsets
 * below come from lco_abi.h. */
#define LCO_CS_IMPLICIT_LOAD_BYTES 64u
/* The i64 global offsets live in the third and fourth 16-byte vectors. */
#define LCO_CS_IMPLICIT_GLOBAL_OFFSET_WORD 8u

/* Materialize the block in the block currently being selected.  The guard is
 * reset by the per-block selection loop (lco_select_nir.c), so every block
 * that reads a compute builtin defines its own words and no use reads an SSA
 * value defined in a block that does not dominate it. */
static enum lco_status
lco_select_cs_implicit_block(struct lco_isel_context *ctx, char *error,
                             size_t error_size)
{
   if (ctx->cs_implicit_loaded)
      return LCO_SUCCESS;

   const bool staged =
      ctx->options && ctx->options->abi.cs_implicit_arg_staged;
   const uint32_t offset =
      ctx->options ? ctx->options->abi.cs_implicit_arg_offset : 0;

   /* Two 16-byte loads, so the base must be 16-byte aligned and the offset of
    * the last one must still fit the immediate's 16-bit field. */
   if (!staged) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "load_num_workgroups/load_workgroup_size need the compute implicit-argument block, which the driver has not staged");
   }
   if ((offset & 0xf) || offset > 0xffffu - LCO_CS_IMPLICIT_LOAD_BYTES) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "the compute implicit-argument offset must be 16-byte aligned and leave room for the whole block");
   }

   for (unsigned i = 0; i < LCO_CS_IMPLICIT_WORD_COUNT; ++i)
      ctx->cs_implicit_words[i] = lco_temp(ctx->program, LCO_REG_SGPR);

   for (unsigned base = 0; base < LCO_CS_IMPLICIT_WORD_COUNT; base += 4) {
      if (!lco_build_load_s_flat_w4(
             &ctx->builder, ctx->cs_implicit_words[base + 0],
             ctx->cs_implicit_words[base + 1],
             ctx->cs_implicit_words[base + 2],
             ctx->cs_implicit_words[base + 3],
             lco_fixed(LCO_REG_SGPR, LCO_ABI_CS_KERNARG_SGPR_LO),
             lco_fixed(LCO_REG_SGPR, LCO_ABI_CS_KERNARG_SGPR_LO + 1),
             lco_constant(offset + base * 4u)) ||
          !lco_build_check(&ctx->builder)) {
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to load the compute implicit-argument block");
      }
   }

   ctx->cs_implicit_loaded = true;
   return LCO_SUCCESS;
}


/* Extract the 16-bit half of a loaded block word.  The u16 fields are 2-byte
 * aligned but the available scalar flat load is 4-byte, so this is the
 * documented extract (see the file comment). */
static enum lco_status
lco_select_cs_u16(struct lco_isel_context *ctx, struct lco_index word,
                  unsigned bit_offset, struct lco_index *result, char *error,
                  size_t error_size)
{
   *result = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_bfe_u32(&ctx->builder, *result, word,
                            lco_constant(bit_offset), lco_constant(16)) ||
       !lco_build_check(&ctx->builder)) {
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to extract a 16-bit compute implicit-argument field");
   }
   return LCO_SUCCESS;
}


enum lco_status
lco_select_load_workgroup_id(struct lco_isel_context *ctx,
                             nir_intrinsic_instr *intrinsic, char *error,
                             size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_COMPUTE) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "load_workgroup_id is only implemented for the compute stage");
   }
   if (intrinsic->def.num_components != 3 || intrinsic->def.bit_size != 32) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "load_workgroup_id requires three 32-bit components");
   }

   struct lco_isel_value value = {
      .num_components = 3,
      .bit_size = 32,
      .components = {
         lco_fixed(LCO_REG_SGPR, LCO_ABI_CS_GROUP_ID_SGPR + 0),
         lco_fixed(LCO_REG_SGPR, LCO_ABI_CS_GROUP_ID_SGPR + 1),
         lco_fixed(LCO_REG_SGPR, LCO_ABI_CS_GROUP_ID_SGPR + 2),
      },
   };

   /* vkCmdDispatchBase: the raw hardware id counts from the device's own
    * origin, so the base group has to be added here.  The hardware has no base
    * register; the value arrives only in the i64 global_offset fields of the
    * implicit-argument block.  The add is 32-bit because gl_WorkGroupID is a
    * u32 and Vulkan defines the dispatched group index as base + id, wrapping
    * in 32 bits; global offset is i64 on the wire only so a signed base can be
    * spelled. */
   if (ctx->options && ctx->options->abi.cs_global_offset_staged) {
      enum lco_status status = lco_select_cs_implicit_block(ctx, error,
                                                            error_size);
      if (status != LCO_SUCCESS)
         return status;
      static const unsigned low_word[3] = {
         LCO_CS_IMPLICIT_GLOBAL_OFFSET_WORD + 0u,
         LCO_CS_IMPLICIT_GLOBAL_OFFSET_WORD + 2u,
         LCO_CS_IMPLICIT_GLOBAL_OFFSET_WORD + 4u,
      };
      for (unsigned i = 0; i < 3; ++i) {
         struct lco_index sum = lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_build_s_add_i32(&ctx->builder, sum, value.components[i],
                                  ctx->cs_implicit_words[low_word[i]]) ||
             !lco_build_check(&ctx->builder)) {
            return lco_isel_errorf(
               error, error_size,
               ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
                  ? LCO_ERROR_OUT_OF_MEMORY : LCO_ERROR_INVALID_IR,
               "failed to add the dispatch base group (i=%u addend={k%d,c%d,v%u} "
               "builder_error=%d word%d={k%d,c%d,v%u})",
               i, (int)value.components[i].kind,
               (int)value.components[i].reg_class, value.components[i].value,
               (int)ctx->builder.error, low_word[i],
               (int)ctx->cs_implicit_words[low_word[i]].kind,
               (int)ctx->cs_implicit_words[low_word[i]].reg_class,
               ctx->cs_implicit_words[low_word[i]].value);
         }
         value.components[i] = sum;
      }
   }

   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid workgroup-id SSA definition");
   }
   return LCO_SUCCESS;
}


/* ------------------------------------------------------------------------
 * Subgroup (wave) system values.
 *
 * A wave is LCO_ABI_WAVE_SIZE lanes and v_threadid_u32 writes each lane's
 * index within it.  The lane-mask variables are per-lane bit arithmetic on
 * that index and need no cross-lane hardware.  With n = subgroup invocation:
 *
 *   eq = 1 << n
 *   lt = (1 << n) - 1            = s_bfm_b32(n, 0)
 *   le = lt | eq
 *   gt = ~le
 *   ge = ~lt
 * ------------------------------------------------------------------------ */

static enum lco_status
subgroup_require_compute(struct lco_isel_context *ctx, const char *what,
                         char *error, size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_COMPUTE) {
      return lco_isel_errorf(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "%s is only implemented for the compute stage", what);
   }
   return LCO_SUCCESS;
}


enum lco_status
lco_select_load_subgroup_size(struct lco_isel_context *ctx,
                              nir_intrinsic_instr *intrinsic, char *error,
                              size_t error_size)
{
   enum lco_status status =
      subgroup_require_compute(ctx, "load_subgroup_size", error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   if (intrinsic->def.num_components != 1 || intrinsic->def.bit_size != 32) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "load_subgroup_size requires one 32-bit component");
   }

   const struct lco_index def = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mov_imm_b32(&ctx->builder, def,
                                lco_constant(LCO_ABI_WAVE_SIZE))) {
      return lco_isel_error(
         error, error_size,
         ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
            ? LCO_ERROR_OUT_OF_MEMORY : LCO_ERROR_INVALID_IR,
         "subgroup size could not be encoded");
   }
   const struct lco_isel_value value = {
      .num_components = 1,
      .bit_size = 32,
      .components = {def},
   };
   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid subgroup-size SSA definition");
   }
   return LCO_SUCCESS;
}


enum lco_status
lco_select_load_subgroup_mask(struct lco_isel_context *ctx,
                              nir_intrinsic_instr *intrinsic, char *error,
                              size_t error_size)
{
   enum lco_status status =
      subgroup_require_compute(ctx, "subgroup mask variables", error,
                               error_size);
   if (status != LCO_SUCCESS)
      return status;

   /* The mask variables count bits by subgroup invocation.  The wave is 32
    * lanes, so the mask is one 32-bit word; a 64-bit scalar or a uvec4 carries
    * it in the low word with the rest zero. */
   const bool mask_scalar =
      intrinsic->def.num_components == 1 && intrinsic->def.bit_size == 32;
   const bool mask_wide =
      intrinsic->def.num_components == 1 && intrinsic->def.bit_size == 64;
   const bool mask_vec4 =
      intrinsic->def.num_components == 4 && intrinsic->def.bit_size == 32;
   if (!mask_scalar && !mask_wide && !mask_vec4) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "subgroup mask variables require a 32-bit scalar, 64-bit scalar or uvec4 result");
   }

   /* n = lane id, per lane. */
   const struct lco_index lane = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_threadid_u32(&ctx->builder, lane)) {
      return lco_isel_error(
         error, error_size,
         ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
            ? LCO_ERROR_OUT_OF_MEMORY : LCO_ERROR_INVALID_IR,
         "subgroup invocation id could not be encoded");
   }

   const struct lco_index one = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mov_imm_b32(&ctx->builder, one, lco_constant(1u))) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "subgroup mask constant could not be encoded");
   }

   /* BFM(a, b) = ((1 << a) - 1) << b, so lt needs shift 0:
    * lt = (1 << n) - 1 ; eq = 1 << n ; le = lt | eq ; ge = ~lt ; gt = ~le. */
   const struct lco_index lt = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_bfm_b32(&ctx->builder, lt, lane, lco_constant(0))) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "subgroup lt-mask could not be encoded");
   }

   const struct lco_index eq = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_bfm_b32(&ctx->builder, eq, one, lane)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "subgroup eq-mask could not be encoded");
   }

   const struct lco_index le = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_or_b32(&ctx->builder, le, lt, eq)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "subgroup le-mask could not be encoded");
   }

   struct lco_index result = {0};
   switch (intrinsic->intrinsic) {
   case nir_intrinsic_load_subgroup_eq_mask:
      result = eq;
      break;
   case nir_intrinsic_load_subgroup_lt_mask:
      result = lt;
      break;
   case nir_intrinsic_load_subgroup_le_mask:
      result = le;
      break;
   case nir_intrinsic_load_subgroup_gt_mask:
      result = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_not_b32(&ctx->builder, result, le)) {
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "subgroup gt-mask could not be encoded");
      }
      break;
   case nir_intrinsic_load_subgroup_ge_mask:
      result = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_not_b32(&ctx->builder, result, lt)) {
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "subgroup ge-mask could not be encoded");
      }
      break;
   default:
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "unhandled subgroup mask variable");
   }

   struct lco_isel_value value = {
      .num_components = intrinsic->def.num_components,
      .bit_size = intrinsic->def.bit_size,
      .components = {result},
   };
   if (mask_wide) {
      value.components[1] = lco_constant(0);
   } else if (mask_vec4) {
      value.components[1] = lco_constant(0);
      value.components[2] = lco_constant(0);
      value.components[3] = lco_constant(0);
   }
   if (!lco_build_check(&ctx->builder) ||
       !lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid subgroup-mask SSA definition");
   }
   return LCO_SUCCESS;
}


enum lco_status
lco_select_load_local_invocation_id(struct lco_isel_context *ctx,
                                    nir_intrinsic_instr *intrinsic,
                                    char *error, size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_COMPUTE) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "load_local_invocation_id is only implemented for the compute stage");
   }
   if (intrinsic->def.num_components != 3 || intrinsic->def.bit_size != 32) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "load_local_invocation_id requires three 32-bit components");
   }

   /* Per-lane local invocation ids arrive in v0/v1/v2.  Register allocation
    * reserves them so no ordinary temporary can overwrite them. */
   const struct lco_isel_value value = {
      .num_components = 3,
      .bit_size = 32,
      .components = {
         lco_fixed(LCO_REG_VGPR, 0),
         lco_fixed(LCO_REG_VGPR, 1),
         lco_fixed(LCO_REG_VGPR, 2),
      },
   };
   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_INVALID_IR,
         "invalid local-invocation-id SSA definition");
   }
   return LCO_SUCCESS;
}


enum lco_status
lco_select_load_num_workgroups(struct lco_isel_context *ctx,
                               nir_intrinsic_instr *intrinsic, char *error,
                               size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_COMPUTE) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "load_num_workgroups is only implemented for the compute stage");
   }
   if (intrinsic->def.num_components != 3 || intrinsic->def.bit_size != 32) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "load_num_workgroups requires three 32-bit components");
   }

   enum lco_status status = lco_select_cs_implicit_block(ctx, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   /* Grid size in workgroups: three full u32 words at block offsets 0/4/8. */
   const struct lco_isel_value value = {
      .num_components = 3,
      .bit_size = 32,
      .components = {
         ctx->cs_implicit_words[0],
         ctx->cs_implicit_words[1],
         ctx->cs_implicit_words[2],
      },
   };
   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid num-workgroups SSA definition");
   }
   return LCO_SUCCESS;
}


enum lco_status
lco_select_load_workgroup_size(struct lco_isel_context *ctx,
                               nir_intrinsic_instr *intrinsic, char *error,
                               size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_COMPUTE) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "load_workgroup_size is only implemented for the compute stage");
   }
   if (intrinsic->def.num_components != 3 || intrinsic->def.bit_size != 32) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "load_workgroup_size requires three 32-bit components");
   }

   /* A static workgroup size is constant-folded by
    * nir_lower_compute_system_values (workgroup_size_variable == false), so
    * this selector is normally reached only for a variable local size; the
    * block read is nonetheless correct for both and is the only way to
    * support a variable size. */
   enum lco_status status = lco_select_cs_implicit_block(ctx, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   /* Local size: u16 group_size_x at +12, y at +14, z at +16.  x and y share
    * the block word at +12 (low and high half), z is the low half of the word
    * at +16.  Extracted with s_bfe_u32 from the loaded 4-byte words. */
   struct lco_index size_x, size_y, size_z;
   status = lco_select_cs_u16(ctx, ctx->cs_implicit_words[3], 0, &size_x,
                              error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   status = lco_select_cs_u16(ctx, ctx->cs_implicit_words[3], 16, &size_y,
                              error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   status = lco_select_cs_u16(ctx, ctx->cs_implicit_words[4], 0, &size_z,
                              error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   const struct lco_isel_value value = {
      .num_components = 3,
      .bit_size = 32,
      .components = {size_x, size_y, size_z},
   };
   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid workgroup-size SSA definition");
   }
   return LCO_SUCCESS;
}
