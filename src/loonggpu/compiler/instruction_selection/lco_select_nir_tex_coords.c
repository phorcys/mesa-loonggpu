/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_select_tex.h"
#include "lco_debug.h"
#include "lco_flags.h"
#include "lco_gather.h"

/* Convert normalized txl coordinates into the integer texel coordinates the
 * LG200 load_v_tex_mip form consumes.  That form is a raw texel fetch with no
 * sampler, so it selects a level exactly but applies no image filter: it is
 * used for texelFetch / txf_ms and for explicit samples that have no sampler
 * (the array and shadow fallbacks).  It interprets coordinates in the selected
 * level's dimensions, so each is scaled by max(1, size >> lod), truncated and
 * clamped to the level's last texel.  The mip load bypasses the sampler unit,
 * so the LOD bias, minlod and maxlod are compiled into the level operand here.
 * Normalized explicit-LOD sampling uses samp_l, which selects the level from
 * the sampler LOD window instead. */
static struct lco_index
lco_constant_f32(float f)
{
   union { float f; uint32_t u; } bits = { .f = f };
   return lco_constant(bits.u);
}

/* LG200's texel address unit wraps a negative integer coordinate as a 28-bit
 * unsigned byte offset: a texelFetch at x = -8 on an RGBA32 image becomes
 * base + 0x0fffff80 and trips the VM fault handler.  GLSL leaves out-of-range
 * texelFetch results undefined, so clamp the coordinates to a mapped texel
 * before issuing the fetch.  The wrap belongs to the address unit, not to the
 * stage, so every stage that reaches this 2D integer-fetch path is clamped. */
enum lco_status
lco_clamp_texel_fetch_coords(struct lco_isel_context *ctx,
                             const struct lco_index image[8],
                             struct lco_index packed_coord[10],
                             unsigned num_spatial,
                             char *error, size_t error_size)
{
   /* num_spatial is 1 for 1D, 2 for 2D/RECT and 3 for 3D.  The wrap is a
    * property of the integer coordinates, so every shape that carries one is
    * clamped.  width is image[2][13:0], height image[2][27:14], depth
    * image[4][12:0] - the same fields lco_select_nir_tex uses for
    * textureSize. */
   struct lco_index size_s[3];
   struct lco_index last_s[3];
   for (unsigned i = 0; i < num_spatial; ++i) {
      size_s[i] = lco_temp(ctx->program, LCO_REG_SGPR);
      last_s[i] = lco_temp(ctx->program, LCO_REG_SGPR);
   }
   if (!lco_build_s_bfe_u32(&ctx->builder, size_s[0], image[2],
                            lco_constant(0), lco_constant(14)) ||
       (num_spatial >= 2 &&
        !lco_build_s_bfe_u32(&ctx->builder, size_s[1], image[2],
                             lco_constant(14), lco_constant(14))) ||
       (num_spatial >= 3 &&
        !lco_build_s_bfe_u32(&ctx->builder, size_s[2], image[4],
                             lco_constant(0), lco_constant(13))) ||
       !lco_build_s_sub_i32(&ctx->builder, last_s[0], size_s[0],
                            lco_constant(1)) ||
       (num_spatial >= 2 &&
        !lco_build_s_sub_i32(&ctx->builder, last_s[1], size_s[1],
                             lco_constant(1))) ||
       (num_spatial >= 3 &&
        !lco_build_s_sub_i32(&ctx->builder, last_s[2], size_s[2],
                             lco_constant(1))) ||
       !lco_build_check(&ctx->builder))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to unpack texel-fetch bounds");

   for (unsigned i = 0; i < num_spatial; ++i) {
      struct lco_index coord;
      enum lco_status status = lco_materialize_vgpr(
         ctx, packed_coord[i], &coord, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      struct lco_index nonnegative = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index last = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index clamped = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_max_i32(&ctx->builder, nonnegative, coord,
                               lco_constant(0)) ||
          !lco_build_v_mov_b32(&ctx->builder, last, last_s[i]) ||
          !lco_build_v_min_u32(&ctx->builder, clamped, nonnegative, last) ||
          !lco_build_check(&ctx->builder))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to clamp vertex texel-fetch coordinate");
      packed_coord[i] = clamped;
   }
   /* The texture carrier encodes only the base VGPR.  Re-materialize the
    * complete tuple after the per-coordinate clamps so the allocator sees a
    * consecutive, aligned source group. */
   struct lco_index tuple[4];
   for (unsigned i = 0; i < ARRAY_SIZE(tuple); ++i)
      tuple[i] = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_p_parallelcopy4(
          &ctx->builder, tuple[0], tuple[1], tuple[2], tuple[3],
          packed_coord[0], packed_coord[1], packed_coord[2], packed_coord[3]) ||
       !lco_build_check(&ctx->builder))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to align vertex texel-fetch coordinates");
   for (unsigned i = 0; i < ARRAY_SIZE(tuple); ++i)
      packed_coord[i] = tuple[i];
   return LCO_SUCCESS;
}

/* Fold the sampler LOD state into the explicit LOD operand: either force
 * the base level (mip filtering off) or clamp lod+bias into the view range.
 * Returns the folded value through *folded; level_f is only an input. */
static enum lco_status
lco_tex_fold_lod_state(struct lco_isel_context *ctx, struct lco_index level_f,
                       const struct lco_sampler_lod_state *lod_state,
                       struct lco_index *folded, char *error,
                       size_t error_size)
{
   if (lod_state->mip_filter_none) {
      /* Mip filtering is off: every explicit-LOD sample reads the
       * view's base level regardless of the requested LOD. */
      struct lco_index zero_v = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_mov_b32(&ctx->builder, zero_v,
                               lco_constant(0)) ||
          !lco_build_check(&ctx->builder)) {
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to clear an explicit LOD");
      }
      *folded = zero_v;
   } else {
      /* GL effective LOD = clamp(lod + state_bias, minlod, maxlod),
       * then the mip index clamps into the view's level range.  All
       * state values arrive as compile-time floats, which are
       * materialized through the initializer move (format-5 f32
       * literals wedge the ring). */
      struct lco_index sum = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index clamped_max = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index clamped_min = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index clamped_last = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index clamped_floor = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index bias_src, max_src, min_src, last_src, zero_src;
      enum lco_status status = LCO_SUCCESS;
      status = lco_prepare_vop_source(ctx, lco_constant_f32(lod_state->bias),
                                      &bias_src, error, error_size);
      if (status == LCO_SUCCESS)
         status = lco_prepare_vop_source(
            ctx, lco_constant_f32(lod_state->max_lod), &max_src,
            error, error_size);
      if (status == LCO_SUCCESS)
         status = lco_prepare_vop_source(
            ctx, lco_constant_f32(lod_state->min_lod), &min_src,
            error, error_size);
      if (status == LCO_SUCCESS)
         status = lco_prepare_vop_source(
            ctx, lco_constant_f32((float)lod_state->last_level_rel),
            &last_src, error, error_size);
      if (status == LCO_SUCCESS)
         status = lco_prepare_vop_source(ctx, lco_constant_f32(0.0f),
                                         &zero_src, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      if (!lco_build_v_add_f32(&ctx->builder, sum, level_f, bias_src) ||
          !lco_build_v_min_f32(&ctx->builder, clamped_max, sum, max_src) ||
          !lco_build_v_max_f32(&ctx->builder, clamped_min, clamped_max,
                               min_src) ||
          !lco_build_v_min_f32(&ctx->builder, clamped_last, clamped_min,
                               last_src) ||
          !lco_build_v_max_f32(&ctx->builder, clamped_floor, clamped_last,
                               zero_src) ||
          !lco_build_check(&ctx->builder)) {
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to fold explicit-LOD sampler state");
      }
      *folded = clamped_floor;
   }
   return LCO_SUCCESS;
}

enum lco_status
lco_tex_scaled_int_coords(struct lco_isel_context *ctx,
                          const struct lco_index image[8],
                          struct lco_index packed_coord[9],
                          unsigned n, bool is_array,
                          const struct lco_sampler_lod_state *lod_state,
                          const struct lco_index *sampler,
                          char *error, size_t error_size)
{
   /* The txl carrier places the float LOD after the coordinates; array
    * forms keep the integer layer before it: {x, y, [layer,] lod}. */
   const unsigned lod_slot = n + (is_array ? 1 : 0);
   struct lco_index level_f = packed_coord[lod_slot];
   if (lod_state && lod_state->fold) {
      enum lco_status fold_status =
         lco_tex_fold_lod_state(ctx, level_f, lod_state, &level_f, error,
                                error_size);
      if (fold_status != LCO_SUCCESS)
         return fold_status;
   }
   struct lco_index lod_i = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_fcvt_i32flr_f32(&ctx->builder, lod_i, level_f) ||
       !lco_build_check(&ctx->builder)) {
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to integerize an explicit LOD");
   }
   packed_coord[lod_slot] = lod_i;
   /* The mip load bypasses the sampler unit, so nothing between here and the
    * texture pipe bounds the level operand: a LOD below zero and a LOD past the
    * chain's last level both reach the pipe as an out-of-range level.  The last
    * level is floor(log2(max dimension)) of the level-0 dimensions decoded
    * below, and 31 - clz computes it exactly.  An array descriptor carries the
    * view's base level in word 3; the load's level operand is relative to it,
    * so the last legal operand there is last_level - base_level.  The clamped
    * operand is also the shift used for the coordinate minification below, so
    * both stay in step. */
   {
      struct lco_index max_dim = lco_temp(ctx->program, LCO_REG_VGPR);
      for (unsigned i = 0; i < n; ++i) {
         struct lco_index dim_s = lco_temp(ctx->program, LCO_REG_SGPR);
         struct lco_index dim_v = lco_temp(ctx->program, LCO_REG_VGPR);
         const unsigned bfe_offset = i == 0 ? 0 : i == 1 ? 14 : 0;
         const unsigned bfe_width = i <= 1 ? 14 : 13;
         const struct lco_index bfe_src = i <= 1 ? image[2] : image[4];
         if (!lco_build_s_bfe_u32(&ctx->builder, dim_s, bfe_src,
                                  lco_constant(bfe_offset),
                                  lco_constant(bfe_width)) ||
             !lco_build_v_mov_b32(&ctx->builder, dim_v, dim_s) ||
             !lco_build_check(&ctx->builder)) {
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to unpack an explicit-LOD image size");
         }
         if (i == 0) {
            if (!lco_build_v_mov_b32(&ctx->builder, max_dim, dim_v) ||
                !lco_build_check(&ctx->builder)) {
               return lco_isel_error(error, error_size,
                                     LCO_ERROR_OUT_OF_MEMORY,
                                     "failed to seed an explicit-LOD size");
            }
         } else {
            /* Two-address results are rejected: fold into a fresh temp. */
            struct lco_index wider = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_max_u32(&ctx->builder, wider, max_dim, dim_v) ||
                !lco_build_check(&ctx->builder)) {
               return lco_isel_error(error, error_size,
                                     LCO_ERROR_OUT_OF_MEMORY,
                                     "failed to widen an explicit-LOD size");
            }
            max_dim = wider;
         }
      }
      struct lco_index clz = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index last_level = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index last_carry = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      struct lco_index base_l = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index base_v = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index rel_last = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index rel_carry = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      struct lco_index bounded = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index floored = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_clz_u32(&ctx->builder, clz, max_dim) ||
          !lco_build_v_sub_i32(&ctx->builder, last_level, last_carry,
                               lco_constant(31), clz) ||
          (is_array &&
           /* image[3] bits 12..15 are the descriptor's base_level
            * (LG200_IMAGE_DESCRIPTOR packs base_level at bit 108 of the
            * 8-word image = word 3 bit 12, last_level at word 3 bit 16). */
           (!lco_build_s_bfe_u32(&ctx->builder, base_l, image[3],
                                 lco_constant(12), lco_constant(4)) ||
            !lco_build_v_mov_b32(&ctx->builder, base_v, base_l) ||
            !lco_build_v_sub_i32(&ctx->builder, rel_last, rel_carry,
                                 last_level, base_v))) ||
          /* Floor first: a negative LOD is the all-ones pattern, so an
           * unsigned min against the last level would send it to the far
           * end of the chain instead of to level zero. */
          !lco_build_v_max_i32(&ctx->builder, floored, lod_i,
                               lco_constant(0)) ||
          !lco_build_v_min_u32(&ctx->builder, bounded, floored,
                               is_array ? rel_last : last_level) ||
          !lco_build_check(&ctx->builder)) {
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to clamp an explicit LOD into the "
                               "texture mip chain");
      }
      lod_i = bounded;
      packed_coord[lod_slot] = lod_i;
   }
   /* Array descriptors carry the full base-level dimensions plus the view
    * base level in descriptor word 3 [15:12] (see the base_level note
    * above); the hardware mip index is
    * base_level + operand, so the coordinate scaling must minify the base
    * dims by both.  Non-array descriptors arrive already minified with
    * base_level zero. */
   struct lco_index shift = lod_i;
   if (is_array) {
      struct lco_index base_l = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index base_v = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index carry = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      shift = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_s_bfe_u32(&ctx->builder, base_l, image[3],
                               lco_constant(12), lco_constant(4)) ||
          !lco_build_v_mov_b32(&ctx->builder, base_v, base_l) ||
          !lco_build_v_add_u32(&ctx->builder, shift, carry, lod_i,
                               base_v) ||
          !lco_build_check(&ctx->builder)) {
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to unpack an array base level");
      }
   }
   for (unsigned i = 0; i < n; ++i) {
      /* The mip load bypasses the sampler unit, so the flat clamp below
       * implements CLAMP_TO_EDGE unconditionally: a normalized coordinate of
       * exactly one lands on the last texel instead of wrapping.  The sampler
       * descriptor is already materialized for this instruction and its word 0
       * carries the per-axis address mode (Clamp X/Y/Z at bits 0..8), so REPEAT
       * is folded in place.  fract() is GLSL x - floor(x), which also maps
       * negative coordinates into [0,1). */
      if (sampler) {
         const unsigned clamp_offset =
            LCO_ABI_SAMPLER_CLAMP_OFFSET + i * LCO_ABI_SAMPLER_CLAMP_WIDTH;
         struct lco_index clamp_s = lco_temp(ctx->program, LCO_REG_SGPR);
         struct lco_index clamp_v = lco_temp(ctx->program, LCO_REG_VGPR);
         struct lco_index repeat_mask = lco_temp(ctx->program, LCO_REG_LANE_MASK);
         struct lco_index frac = lco_temp(ctx->program, LCO_REG_VGPR);
         struct lco_index wrapped = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_s_bfe_u32(&ctx->builder, clamp_s, sampler[0],
                                  lco_constant(clamp_offset),
                                  lco_constant(3)) ||
             !lco_build_v_mov_b32(&ctx->builder, clamp_v, clamp_s) ||
             !lco_build_v_cmp_eq_u32(&ctx->builder, repeat_mask, clamp_v,
                                     lco_constant(
                                        LCO_ABI_SAMPLER_CLAMP_REPEAT)) ||
             !lco_build_v_fract_f32(&ctx->builder, frac, packed_coord[i]) ||
             /* The lane mask selects src0, so the REPEAT lane takes the
              * wrapped fract() coordinate. */
             !lco_build_v_select_b32(&ctx->builder, wrapped, frac,
                                     packed_coord[i], repeat_mask) ||
             !lco_build_check(&ctx->builder)) {
            return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to fold an explicit-LOD wrap mode");
         }
         packed_coord[i] = wrapped;
      }
      struct lco_index size_s = lco_temp(ctx->program, LCO_REG_SGPR);
      const unsigned bfe_offset = i == 0 ? 0 : i == 1 ? 14 : 0;
      const unsigned bfe_width = i <= 1 ? 14 : 13;
      const struct lco_index bfe_src = i <= 1 ? image[2] : image[4];
      if (!lco_build_s_bfe_u32(&ctx->builder, size_s, bfe_src,
                               lco_constant(bfe_offset),
                               lco_constant(bfe_width)) ||
          !lco_build_check(&ctx->builder)) {
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to unpack an explicit-LOD image size");
      }
      /* materialize the scalar size in a VGPR, minify by the integer LOD,
       * and clamp the level size to one texel */
      struct lco_index size_v = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index minified = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index level_size = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_mov_b32(&ctx->builder, size_v, size_s) ||
          !lco_build_v_srl_b32(&ctx->builder, minified, size_v, shift) ||
          !lco_build_v_max_u32(&ctx->builder, level_size, minified,
                               lco_constant(1)) ||
          !lco_build_check(&ctx->builder)) {
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to minify an explicit-LOD image size");
      }
      struct lco_index size_f = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index scaled = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index texel = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_fcvt_f32_u32(&ctx->builder, size_f, level_size) ||
          !lco_build_v_mul_f32(&ctx->builder, scaled, packed_coord[i],
                               size_f) ||
          !lco_build_v_fcvt_i32flr_f32(&ctx->builder, texel, scaled) ||
          !lco_build_check(&ctx->builder)) {
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to scale an explicit-LOD coordinate");
      }
      /* clamp into [0, level_size - 1]: a normalized coordinate of exactly
       * one (or a float rounding up) must land on the last texel, not an
       * out-of-range slot that can fault the texture pipe */
      struct lco_index last = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index clamped = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index clamped2 = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index sub_carry = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      if (!lco_build_v_sub_i32(&ctx->builder, last, sub_carry, level_size,
                               lco_constant(1)) ||
          !lco_build_v_min_u32(&ctx->builder, clamped, texel, last) ||
          !lco_build_v_max_u32(&ctx->builder, clamped2, clamped,
                               lco_constant(0)) ||
          !lco_build_check(&ctx->builder)) {
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to clamp an explicit-LOD coordinate");
      }
      packed_coord[i] = clamped2;
   }
   if (is_array) {
      /* The array layer arrives as a float from the NIR coordinate source and
       * the load form consumes an integer layer: {x, y, layer, lod}.  Unlike
       * s/t, the layer is not subject to the sampler's W address mode -
       * Vulkan clamps it to the array view's range and the hardware sampler
       * path enforces that itself, but this software mip-load path replaces the
       * sampler, so an out-of-range layer reaches the pipe and reads past the
       * image's layers, which faults the whole submission.  Clamp the layer to
       * the descriptor's base/last array (word 5 bits 12:0 and 25:13). */
      struct lco_index layer_i = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index base_a = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index base_v = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index last_a = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index last_v = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index floor_a = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index bounded_a = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_fcvt_i32flr_f32(&ctx->builder, layer_i,
                                       packed_coord[n]) ||
          !lco_build_s_bfe_u32(&ctx->builder, base_a, image[5],
                               lco_constant(0), lco_constant(13)) ||
          !lco_build_v_mov_b32(&ctx->builder, base_v, base_a) ||
          !lco_build_s_bfe_u32(&ctx->builder, last_a, image[5],
                               lco_constant(13), lco_constant(13)) ||
          !lco_build_v_mov_b32(&ctx->builder, last_v, last_a) ||
          /* signed floor first: a negative layer is the all-ones pattern and
           * an unsigned min would send it to the last layer instead. */
          !lco_build_v_max_i32(&ctx->builder, floor_a, layer_i, base_v) ||
          !lco_build_v_min_u32(&ctx->builder, bounded_a, floor_a, last_v) ||
          !lco_build_check(&ctx->builder)) {
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to clamp an array layer");
      }
      packed_coord[n] = bounded_a;
   }
   return LCO_SUCCESS;
}

static enum lco_status
lco_tex_cube_coords(struct lco_isel_context *ctx,
                    const struct lco_index *coord, bool is_array,
                    struct lco_index out[4], unsigned *out_count,
                    char *error, size_t error_size)
{
         struct lco_index source[3];
         for (unsigned i = 0; i < 3; ++i) {
            enum lco_status status = lco_prepare_vop_source(
               ctx, coord[i], &source[i], error, error_size);
            if (status != LCO_SUCCESS)
               return status;
         }

         const struct lco_index ma = lco_temp(ctx->program, LCO_REG_VGPR);
         const struct lco_index sc = lco_temp(ctx->program, LCO_REG_VGPR);
         const struct lco_index tc = lco_temp(ctx->program, LCO_REG_VGPR);
         const struct lco_index face = lco_temp(ctx->program, LCO_REG_VGPR);
         const struct lco_index abs_ma = lco_temp(ctx->program, LCO_REG_VGPR);
         const struct lco_index inv_ma = lco_temp(ctx->program, LCO_REG_VGPR);
         const struct lco_index s = lco_temp(ctx->program, LCO_REG_VGPR);
         const struct lco_index t = lco_temp(ctx->program, LCO_REG_VGPR);
         struct lco_index center;
         /* v_cubema_f32 returns twice the dominant component, so sc * (1 / ma)
          * is the half-scale face coordinate in [-0.5, 0.5].  The bias that
          * maps it into [0, 1] is coupled to the descriptor convention, not to
          * the instruction: a native CUBE descriptor takes the coordinate with
          * a further +1.0 normalisation offset and needs 1.5, while a plain
          * normalised 2D-array view needs 0.5.  LOONG_CUBE_BIAS selects the
          * value; either wrong choice clamps the whole face to the edge. */
         uint32_t bias_bits = 0x3fc00000u;
         {
            const char *bias = getenv("LOONG_CUBE_BIAS");
            if (bias && bias[0]) {
               float f = strtof(bias, NULL);
               memcpy(&bias_bits, &f, sizeof bias_bits);
            }
         }
         if (bias_bits == 0)
            bias_bits = 0x3fc00000u;
         enum lco_status status = lco_prepare_vop_source(
            ctx, lco_constant(bias_bits), &center, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
         if (!lco_build_v_cubema_f32(&ctx->builder, ma, source[0], source[1],
                                     source[2]) ||
             !lco_build_v_cubes_f32(&ctx->builder, sc, source[0], source[1],
                                    source[2]) ||
             !lco_build_v_cubet_f32(&ctx->builder, tc, source[0], source[1],
                                    source[2]) ||
             !lco_build_v_cubeface_f32(&ctx->builder, face, source[0],
                                       source[1], source[2]) ||
             !lco_build_v_abs_f32(&ctx->builder, abs_ma, ma) ||
             !lco_build_v_rcp_f32(&ctx->builder, inv_ma, abs_ma) ||
             !lco_build_v_fma_f32(&ctx->builder, s, sc, inv_ma,
                                  center) ||
             !lco_build_v_fma_f32(&ctx->builder, t, tc, inv_ma,
                                  center)) {
            return lco_isel_error(error, error_size,
                                  ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
                                     ? LCO_ERROR_OUT_OF_MEMORY
                                     : LCO_ERROR_INVALID_IR,
                                  "failed to lower LG200 cube coordinates");
         }
         /* LG200 samp consumes projected {s,t,face}, not the raw GLSL direction
          * vector from which the face was selected. */
         if (lco_debug_enabled(LCO_DEBUG_CUBE))
            fprintf(stderr,
                    "lco: cube coords s=v%u t=v%u face=v%u (from %u,%u,%u)\n",
                    s.value, t.value, face.value, coord[0].value,
                    coord[1].value, coord[2].value);
         out[(*out_count)++] = s;
         out[(*out_count)++] = t;
         out[(*out_count)++] = face;
         if (is_array)
            out[(*out_count)++] = coord[3];
   return LCO_SUCCESS;
}

static enum lco_status
lco_tex_gradient_coords(struct lco_isel_context *ctx, nir_tex_instr *tex,
                        const struct lco_isel_value *coord,
                        unsigned expected_coords, bool shadow_gradient,
                        bool offset_leads, bool is_array,
                        struct lco_index *coord_source, unsigned *coord_count,
                        char *error, size_t error_size)
{
         const int ddx_index =
            nir_tex_instr_src_index(tex, nir_tex_src_ddx);
         const int ddy_index =
            nir_tex_instr_src_index(tex, nir_tex_src_ddy);
         struct lco_isel_value ddx, ddy;
         if (ddx_index < 0 || ddy_index < 0 ||
             !lco_get_ssa(ctx, tex->src[ddx_index].src.ssa, &ddx) ||
             !lco_get_ssa(ctx, tex->src[ddy_index].src.ssa, &ddy) ||
             ddx.num_components != expected_coords ||
             ddy.num_components != expected_coords ||
             ddx.bit_size != 32 || ddy.bit_size != 32) {
            return lco_isel_errorf(
               error, error_size, LCO_ERROR_UNSUPPORTED,
               "explicit gradients require two %u-component 32-bit derivatives",
               expected_coords);
         }
         /* The derivative carrier puts the target-dependent derivatives
          * before the normalized coordinates: {ddx, ddy, coord}. */
         for (unsigned i = 0; i < expected_coords; ++i)
            coord_source[(*coord_count)++] = ddx.components[i];
         for (unsigned i = 0; i < expected_coords; ++i)
            coord_source[(*coord_count)++] = ddy.components[i];
         for (unsigned i = 0; i < expected_coords; ++i)
            coord_source[(*coord_count)++] = coord->components[i];
         if (is_array)
            /* The array layer rides after the spatial coordinates; without
             * it the load samples a garbage layer. */
            coord_source[(*coord_count)++] = coord->components[expected_coords];
         if (shadow_gradient) {
            const int compare_index =
               nir_tex_instr_src_index(tex, nir_tex_src_comparator);
            struct lco_isel_value compare;
            if (compare_index < 0 ||
                !lco_get_ssa(ctx, tex->src[compare_index].src.ssa,
                             &compare) ||
                compare.num_components != 1 || compare.bit_size != 32) {
               return lco_isel_error(
                  error, error_size, LCO_ERROR_UNSUPPORTED,
                  "shadow comparators must be one 32-bit value");
            }
            /* The compare value precedes the derivative/coordinate tuple:
             * {compare, ddx, ddy, coord}. */
            const unsigned compare_slot = offset_leads ? 1 : 0;
            for (unsigned i = (*coord_count); i > compare_slot; --i)
               coord_source[i] = coord_source[i - 1];
            coord_source[compare_slot] = compare.components[0];
            (*coord_count)++;
         }
   return LCO_SUCCESS;
}

/* LG200 numbers its four 4x sample slots in a different order than Vulkan
 * numbers the standard 4x positions:
 *
 *   hardware slot : 0        1        2        3
 *   position      : (0.875, (0.625, (0.375, (0.125,
 *                    0.375)   0.875)   0.125)   0.625)
 *   Vulkan sample : 1        3        0        2
 *
 * The slot sums 1.25 / 1.50 / 0.50 / 0.75 are exactly the standard sums of
 * P1 / P3 / P0 / P2.  The texture unit reads slots, so every API sample index
 * - texelFetch's sample operand as well as the SAMPLE_ZERO resolve - has to be
 * translated, otherwise the read comes from the wrong sample position. */
static const unsigned lco_ms_slot_of_sample[4] = {2, 0, 3, 1};

static enum lco_status
lco_ms_remap_sample_index(struct lco_isel_context *ctx, struct lco_index sample,
                          struct lco_index *result, char *error,
                          size_t error_size)
{
   /* Only the Vulkan frontend numbers samples that way; GL's sample index is
    * the hardware slot (see lco_frontend_key::ms_sample_slots_are_vulkan_order). */
   if (!ctx->options || !ctx->options->frontend.ms_sample_slots_are_vulkan_order) {
      *result = sample;
      return LCO_SUCCESS;
   }
   if (sample.kind == LCO_INDEX_CONSTANT) {
      *result = sample.value < 4 ? lco_constant(lco_ms_slot_of_sample[sample.value])
                                 : sample;
      return LCO_SUCCESS;
   }

   struct lco_index index;
   enum lco_status status =
      lco_materialize_vgpr(ctx, sample, &index, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   /* out = slot of whichever in-range value the lane holds. */
   struct lco_index mapped = index;
   for (unsigned value = 0; value < 4; value++) {
      const unsigned slot = lco_ms_slot_of_sample[value];
      if (slot == value)
         continue;
      const struct lco_index mask = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      const struct lco_index selected = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_cmp_eq_i32(&ctx->builder, mask, index,
                                  lco_constant(value)) ||
          !lco_build_v_select_b32(&ctx->builder, selected, lco_constant(slot),
                                  mapped, mask) ||
          !lco_build_check(&ctx->builder)) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to remap a multisample index");
      }
      mapped = selected;
   }
   *result = mapped;
   return LCO_SUCCESS;
}

/* Pack the coordinate tuple for one texture operation.  It reads the
 * analysed texture info and the stage-independent coordinate value and
 * fills packed_coord; the parallel-copy carriers stay in the selector.
 * The widest carrier is the 3D gradient+offset samp_d_o tuple:
 * {offset, ddx.xyz, ddy.xyz, coord.xyz} = ten VGPRs. */
enum lco_status
lco_tex_build_coordinates(struct lco_isel_context *ctx, nir_tex_instr *tex,
                          const struct lco_tex_info *ti,
                          struct lco_isel_value *coord,
                          const struct lco_index packed_texture_offset_src,
                          struct lco_index packed_coord[10], char *error,
                          size_t error_size)
{
      /* packed_coord is an array parameter here, so ARRAY_SIZE() would
       * measure a pointer; the carrier is ten VGPRs wide. */
      for (unsigned i = 0; i < 10; ++i)
         packed_coord[i] = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index coord_source[10];
      unsigned coord_count = 0;
      const unsigned native_tuple_count = ti->native_gather
         ? lco_native_gather_tuple_width(tex) : 0;
      const struct lco_native_gather_layout native_layout =
         ti->native_gather ? lco_native_gather_layout(tex)
                           : (struct lco_native_gather_layout) {0};
      if (ti->native_gather &&
          (native_tuple_count == 0 || native_tuple_count > 9))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "native gather tuple width is invalid");
      /* Native gather puts a packed offset before the coordinate values.
       * Keep it out of the generic sampler path, whose offset tuple is only
       * three slots wide. */
      if (ti->offset_index >= 0 && !ti->native_gather)
         coord_source[coord_count++] = packed_texture_offset_src;
      if (lco_debug_enabled(LCO_DEBUG_CUBE))
         fprintf(stderr,
                 "lco: tex op=%d dim=%d (%s) array=%d shadow=%d coords=%u"
                 " ctor=%d (shadow_sample=%d)\n",
                 (int)tex->op, (int)tex->sampler_dim,
                 tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE ? "CUBE" :
                 tex->sampler_dim == GLSL_SAMPLER_DIM_2D ? "2D" :
                 tex->sampler_dim == GLSL_SAMPLER_DIM_MS ? "MS" : "other",
                 (int)tex->is_array,
                 (int)tex->is_shadow, tex->coord_components,
                 nir_tex_instr_src_index(tex, nir_tex_src_comparator),
                 (int)ti->shadow_sample);
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) {
         enum lco_status status =
            lco_tex_cube_coords(ctx, coord->components,
                                ti->is_array, coord_source,
                                &coord_count, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      } else if (ti->any_gradient) {
         enum lco_status status =
            lco_tex_gradient_coords(
               ctx, tex, coord, ti->expected_coords,
               ti->shadow_gradient || ti->shadow_array_gradient,
               ti->offset_index >= 0 && tex->is_shadow,
               tex->is_array, coord_source, &coord_count,
               error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      } else if (!ti->texture_fetch_ms) {
         /* Shadow array coordinates keep their layer in the SSA tuple even
          * though ti->is_array excludes shadows from ordinary array samples. */
         for (unsigned i = 0; i < coord->num_components; ++i)
            coord_source[coord_count++] = coord->components[i];
      }
      if (ti->shadow_bias_offset_sample) {
         /* The packed offset already leads the tuple; insert the compare
          * after it and the bias between them. */
         const int compare_index =
            nir_tex_instr_src_index(tex, nir_tex_src_comparator);
         const int bias_index =
            nir_tex_instr_src_index(tex, nir_tex_src_bias);
         struct lco_isel_value compare, bias;
         if (compare_index < 0 ||
             !lco_get_ssa(ctx, tex->src[compare_index].src.ssa, &compare) ||
             compare.num_components != 1 || compare.bit_size != 32)
            return lco_isel_error(
               error, error_size, LCO_ERROR_UNSUPPORTED,
               "shadow bias offsets require a 32-bit comparator");
         if (bias_index < 0 ||
             !lco_get_ssa(ctx, tex->src[bias_index].src.ssa, &bias) ||
             bias.num_components != 1 || bias.bit_size != 32)
            return lco_isel_error(
               error, error_size, LCO_ERROR_UNSUPPORTED,
               "shadow bias offsets require a 32-bit bias");
         for (unsigned i = coord_count; i > 1; --i)
            coord_source[i] = coord_source[i - 1];
         coord_source[1] = compare.components[0];
         coord_count++;
         for (unsigned i = coord_count; i > 1; --i)
            coord_source[i] = coord_source[i - 1];
         coord_source[1] = bias.components[0];
         coord_count++;
      } else if (ti->shadow_sample || ti->shadow_gather ||
                 ti->shadow_explicit_sample || ti->shadow_bias_sample ||
                 ti->shadow_array_sample) {
         const int compare_index =
            nir_tex_instr_src_index(tex, nir_tex_src_comparator);
         if (compare_index < 0) {
            return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                                  "shadow samples require a comparator");
         }
         const bool offset_leads_compare =
            ti->offset_index >= 0 && !ti->shadow_gather &&
            (ti->shadow_sample || ti->shadow_explicit_sample ||
             ti->shadow_array_sample);
         struct lco_isel_value compare;
         if (!lco_get_ssa(ctx, tex->src[compare_index].src.ssa, &compare) ||
             compare.num_components != 1 || compare.bit_size != 32) {
            return lco_isel_error(
               error, error_size, LCO_ERROR_UNSUPPORTED,
               "shadow comparators must be one 32-bit value");
         }
         /* The compare forms place compare before the coordinate tuple:
          * {compare, coord}.  gather_c_lz uses the same ordering as samp_c
          * while its result stays a four-tap vector.  On the offset carrier
          * the packed offset takes the leading slot and the compare rides
          * second: {offset, compare, coords}. */
         for (unsigned i = coord_count; i > 0; --i)
            coord_source[i] = coord_source[i - 1];
         coord_source[offset_leads_compare ? 1 : 0] = compare.components[0];
         coord_count++;
         if (ti->shadow_bias_sample) {
            const int bias_index =
               nir_tex_instr_src_index(tex, nir_tex_src_bias);
            if (bias_index < 0)
               return lco_isel_error(
                  error, error_size, LCO_ERROR_UNSUPPORTED,
                  "shadow bias sample requires a bias value");
            struct lco_isel_value bias;
            if (!lco_get_ssa(ctx, tex->src[bias_index].src.ssa, &bias) ||
                bias.num_components != 1 || bias.bit_size != 32)
               return lco_isel_error(
                  error, error_size, LCO_ERROR_UNSUPPORTED,
                  "shadow bias samples require one 32-bit bias value");
            /* samp_c_b keeps bias first, then compare:
             * {bias, compare, x[, y]}. */
            for (unsigned i = coord_count; i > 0; --i)
               coord_source[i] = coord_source[i - 1];
            coord_source[0] = bias.components[0];
            coord_count++;
         }
         if (ti->shadow_explicit_sample) {
            const int lod_index = nir_tex_instr_src_index(tex, nir_tex_src_lod);
            if (lod_index < 0)
               return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                                     "shadow explicit texture access requires a level");
            struct lco_isel_value lod;
            if (!lco_get_ssa(ctx, tex->src[lod_index].src.ssa, &lod) ||
                lod.num_components != 1 || lod.bit_size != 32)
               return lco_isel_error(
                  error, error_size, LCO_ERROR_UNSUPPORTED,
                  "shadow explicit texture access requires one 32-bit level");
            /* The 2D array form is the five-slot samp_c_l_2d_array
             * {compare, x, y, layer, lod}; a 1D array has no y and rides the
             * plain four-slot samp_c_l {compare, x, layer, lod}, which the
             * opcode selector below picks.  The layer, not a zero y pad,
             * occupies slot 2. */
            coord_source[coord_count++] = lod.components[0];
         }
      } else if (ti->bias_sample || ti->bias_offset_sample) {
         /* LG200 samp_b takes the float bias in the FIRST slot followed by
          * the implicit coordinates: {bias, x, y}.  With {x, y, bias} packing
          * each field reads the next one, so the order matters.  With a packed
          * offset the offset keeps the leading slot: {offset, bias, x, y}. */
         const int bias_index = nir_tex_instr_src_index(tex, nir_tex_src_bias);
         if (bias_index < 0) {
            return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                                  "bias sample requires a bias value");
         }
         struct lco_isel_value bias;
         if (!lco_get_ssa(ctx, tex->src[bias_index].src.ssa, &bias) ||
             bias.num_components != 1 || bias.bit_size != 32) {
            return lco_isel_error(
               error, error_size, LCO_ERROR_UNSUPPORTED,
               "bias samples require one 32-bit bias value");
         }
         /* The bias rides behind the packed offset when one is present. */
         const unsigned bias_slot = ti->bias_offset_sample ? 1 : 0;
         for (unsigned i = coord_count; i > 0; --i)
            coord_source[i] = coord_source[i - 1];
         coord_source[bias_slot] = bias.components[0];
         coord_count++;
      } else if (ti->texture_fetch || ti->explicit_sample) {
         const int lod_index = nir_tex_instr_src_index(tex, nir_tex_src_lod);
         /* RECT texelFetch carries no level: it always reads level 0 */
         if (lod_index < 0 &&
             tex->sampler_dim != GLSL_SAMPLER_DIM_RECT) {
            return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                                  "explicit texture access requires a level");
         }
         if (lod_index >= 0) {
            struct lco_isel_value lod;
            if (!lco_get_ssa(ctx, tex->src[lod_index].src.ssa, &lod) ||
                lod.num_components != 1 || lod.bit_size != 32) {
               return lco_isel_error(
                  error, error_size, LCO_ERROR_UNSUPPORTED,
                  "explicit texture access requires one 32-bit level");
            }
            /* The explicit level is passed through unchanged: the LG200
             * sampler classifies on lambda <= 0, and an explicit-LOD sample
             * keeps a level in (0, 0.5] minified.  Clamping that range to
             * level 0 magnifies it and blurs the minified cells. */
            struct lco_index level = lod.components[0];
            coord_source[coord_count++] = level;
         } else {
            coord_source[coord_count++] = lco_constant(0);
         }
      } else if (ti->texture_fetch_ms) {
         const int sample_index =
            nir_tex_instr_src_index(tex, nir_tex_src_ms_index);
         struct lco_isel_value sample;
         if (sample_index < 0 ||
             !lco_get_ssa(ctx, tex->src[sample_index].src.ssa, &sample) ||
             sample.num_components != 1 || sample.bit_size != 32) {
            return lco_isel_error(
               error, error_size, LCO_ERROR_UNSUPPORTED,
               "multisample texel fetch requires one 32-bit sample index");
         }
         /* The texture unit reads hardware slots, not Vulkan sample
          * indices. */
         struct lco_index sample_slot;
         enum lco_status slot_status = lco_ms_remap_sample_index(
            ctx, sample.components[0], &sample_slot, error, error_size);
         if (slot_status != LCO_SUCCESS)
            return slot_status;
         if (tex->is_array) {
            /* The MSAA-array tuple is {x, y, layer, sample}; NIR already
             * supplies the layer as the third coordinate. */
            coord_source[coord_count++] = coord->components[0];
            coord_source[coord_count++] = coord->components[1];
            coord_source[coord_count++] = coord->components[2];
            coord_source[coord_count++] = sample_slot;
         } else {
            /* The sample selector is the raw index, which is what a resolve
             * needs: a shifted index aliases every sample onto one, so the
             * resolve returns that sample instead of their average.
             * LOONG_MSAA_SAMPLE_ENC selects the alternative encodings. */
            const unsigned sample_encoding =
               debug_get_num_option("LOONG_MSAA_SAMPLE_ENC", 0);
            struct lco_index encoded = sample_slot;
            if (sample_encoding && encoded.kind == LCO_INDEX_CONSTANT) {
               if (sample_encoding == 1)
                  encoded = lco_constant(encoded.value + 0xa0);
               else if (sample_encoding == 2)
                  encoded = lco_constant(encoded.value
                                            ? encoded.value + 0xa0 - 1
                                            : 0);
               else if (sample_encoding == 3)
                  encoded = lco_constant(encoded.value <<
                     debug_get_num_option("LOONG_MSAA_SAMPLE_SHIFT", 7));
            }
            coord_source[coord_count++] = coord->components[0];
            coord_source[coord_count++] = coord->components[1];
            coord_source[coord_count++] = encoded;
            coord_source[coord_count++] =
               sample_encoding == 4 ? sample_slot : lco_constant(0);
         }
      }
      if (ti->native_gather && ti->offset_index >= 0) {
         if (coord_count >= ARRAY_SIZE(coord_source))
            return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                                  "native gather tuple exceeds VJ8x8 width");
         /* The shadow forms (gather_c_*_o) take the compare before the
          * packed offset.  Ordinary offset gathers have no leading source
          * and insert at slot zero. */
         const unsigned offset_slot = native_layout.has_compare ? 1 : 0;
         if (offset_slot > coord_count)
            return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                                  "native gather offset has no compare slot");
         for (unsigned i = coord_count; i > offset_slot; --i)
            coord_source[i] = coord_source[i - 1];
         coord_source[offset_slot] = packed_texture_offset_src;
         coord_count++;
      }
      if (ti->native_gather && native_layout.has_bias) {
         const int bias_index =
            nir_tex_instr_src_index(tex, nir_tex_src_bias);
         struct lco_isel_value bias;
         if (bias_index < 0 ||
             !lco_get_ssa(ctx, tex->src[bias_index].src.ssa, &bias) ||
             bias.num_components != 1 || bias.bit_size != 32)
            return lco_isel_error(
               error, error_size, LCO_ERROR_UNSUPPORTED,
               "native gather bias requires one 32-bit zero value");
         const unsigned bias_slot = native_layout.has_compare ? 1 : 0;
         if (bias_slot > coord_count)
            return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                                  "native gather bias has no prefix slot");
         for (unsigned i = coord_count; i > bias_slot; --i)
            coord_source[i] = coord_source[i - 1];
         coord_source[bias_slot] = bias.components[0];
         coord_count++;
      }
      if (ti->native_gather) {
         /* The LOD slot follows compare/offset and x/y[,layer].  *_lz forms
          * receive an explicit zero while *_l forms retain the NIR value;
          * both remain in the live VGPR window even though the encoded VJ
          * field is only a base register. */
         const int lod_index = nir_tex_instr_src_index(tex, nir_tex_src_lod);
         if (native_layout.has_lod && lod_index >= 0) {
            struct lco_isel_value lod;
            if (!lco_get_ssa(ctx, tex->src[lod_index].src.ssa, &lod) ||
                lod.num_components != 1 || lod.bit_size != 32)
               return lco_isel_error(
                  error, error_size, LCO_ERROR_UNSUPPORTED,
                  "native gather LOD requires one 32-bit value");
            coord_source[coord_count++] = lod.components[0];
         } else if (native_layout.has_lod) {
            coord_source[coord_count++] = lco_constant(0);
         }
         if (coord_count != native_layout.width ||
             coord_count != native_tuple_count)
            return lco_isel_errorf(
               error, error_size, LCO_ERROR_INVALID_IR,
               "native gather source placement does not match the carrier tuple (got %u, expected %u, kind %d)",
               coord_count, native_tuple_count,
               lco_native_gather_tuple_kind(tex));
      }
      const bool wide_tuple = coord_count > 4;
      const bool use_copy8 = wide_tuple && coord_count <= 8 &&
         !ti->any_gradient && !ti->native_gather;
      /* The 3D gradient+offset carrier is the only ten-value tuple; it must not
       * fall into the nine-slot copy below, which would drop the last
       * coordinate.  Record the real width before the padding below inflates
       * coord_count to the array size. */
      const bool use_copy10 = coord_count > 9;
      while (coord_count < ARRAY_SIZE(coord_source))
         coord_source[coord_count++] = lco_constant(0);
      const bool copied = use_copy10
         ? lco_build_p_parallelcopy10(
              &ctx->builder, packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], packed_coord[4],
              packed_coord[5], packed_coord[6], packed_coord[7],
              packed_coord[8], packed_coord[9],
              coord_source[0], coord_source[1], coord_source[2],
              coord_source[3], coord_source[4], coord_source[5],
              coord_source[6], coord_source[7], coord_source[8],
              coord_source[9])
         : use_copy8
         ? lco_build_p_parallelcopy8(
              &ctx->builder, packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], packed_coord[4],
              packed_coord[5], packed_coord[6], packed_coord[7],
              coord_source[0], coord_source[1], coord_source[2],
              coord_source[3], coord_source[4], coord_source[5],
              coord_source[6], coord_source[7])
         : ti->any_gradient || wide_tuple ||
         (ti->native_gather && native_tuple_count > 4)
         ? lco_build_p_parallelcopy9(
              &ctx->builder, packed_coord[0], packed_coord[1], packed_coord[2],
              packed_coord[3], packed_coord[4], packed_coord[5],
              packed_coord[6], packed_coord[7], packed_coord[8],
              coord_source[0], coord_source[1], coord_source[2],
              coord_source[3], coord_source[4], coord_source[5],
              coord_source[6], coord_source[7], coord_source[8])
            : ti->native_gather && native_tuple_count == 3
            ? lco_build_p_parallelcopy3(
                 &ctx->builder, packed_coord[0], packed_coord[1],
                 packed_coord[2], coord_source[0], coord_source[1],
                 coord_source[2])
            : ti->native_gather && native_tuple_count == 4
            ? lco_build_p_parallelcopy4(
                 &ctx->builder, packed_coord[0], packed_coord[1],
                 packed_coord[2], packed_coord[3], coord_source[0],
                 coord_source[1], coord_source[2], coord_source[3])
            : ti->native_gather ? false
            : ti->texture_fetch || ti->explicit_sample || ti->shadow_explicit_sample ||
                 (ti->shadow_array_sample &&
                  tex->sampler_dim != GLSL_SAMPLER_DIM_1D) ||
                 ti->texture_fetch_ms || ti->cube_array_sample ||
                 (ti->shadow_bias_sample &&
                  (tex->sampler_dim != GLSL_SAMPLER_DIM_1D ||
                   tex->is_array)) ||
                 (ti->bias_sample &&
                  (tex->sampler_dim == GLSL_SAMPLER_DIM_3D ||
                   tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE ||
                   (tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
                    tex->is_array)) &&
                  ti->offset_index < 0) ||
                 ((ti->shadow_sample || ti->bias_sample) &&
                  ti->offset_index >= 0) ||
                 (ti->bias_offset_sample &&
                  (tex->sampler_dim != GLSL_SAMPLER_DIM_1D ||
                   tex->is_array)) ||
                 (ti->shadow_bias_offset_sample &&
                  tex->sampler_dim == GLSL_SAMPLER_DIM_1D) ||
                 (ti->offset_index >= 0 && ti->plain_sample &&
                  tex->sampler_dim == GLSL_SAMPLER_DIM_3D) ||
                 /* The plain-offset 2D-array carrier is a four-slot
                  * {offset, s, t, layer} tuple; materialize all four slots.
                  * ti->plain_sample excludes arrays, so test array_sample. */
                 (ti->offset_index >= 0 && ti->array_sample &&
                  tex->sampler_dim == GLSL_SAMPLER_DIM_2D) ||
                 (ti->offset_index >= 0 && ti->shadow_array_sample &&
                  tex->sampler_dim == GLSL_SAMPLER_DIM_1D)
            ? lco_build_p_parallelcopy4(
                 &ctx->builder, packed_coord[0], packed_coord[1],
                 packed_coord[2], packed_coord[3], coord_source[0],
                 coord_source[1], coord_source[2], coord_source[3])
            : lco_build_p_parallelcopy3(
                 &ctx->builder, packed_coord[0], packed_coord[1],
                 packed_coord[2], coord_source[0], coord_source[1],
                 coord_source[2]);
      if (!copied) {
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to materialize texture coordinates");
      }

   return LCO_SUCCESS;
}

