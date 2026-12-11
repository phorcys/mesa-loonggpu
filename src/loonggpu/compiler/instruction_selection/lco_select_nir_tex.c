/* Sequence shared by the LOONGVK_DUMP_DEPTH_MS prints. */
unsigned loong_tex_dbg_seq;

/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_select_tex.h"
#include "lco_flags.h"
#include "lco_gather.h"
#include "lco_nir_internal.h"

static struct lco_tex_info
lco_tex_analyze(nir_tex_instr *tex)
{
   struct lco_tex_info ti = {0};
   ti.coord_index = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   ti.texture_index = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   ti.sampler_index = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   ti.offset_index = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   ti.texture_size =
      tex->op == nir_texop_txs &&
      ((tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) ||
       (tex->sampler_dim == GLSL_SAMPLER_DIM_1D) ||
       (tex->sampler_dim == GLSL_SAMPLER_DIM_2D) ||
       (tex->sampler_dim == GLSL_SAMPLER_DIM_3D && !tex->is_array) ||
       (tex->sampler_dim == GLSL_SAMPLER_DIM_RECT && !tex->is_array) ||
       (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE && !tex->is_array) ||
       (tex->sampler_dim == GLSL_SAMPLER_DIM_MS));
   ti.texture_size_components =
      tex->sampler_dim == GLSL_SAMPLER_DIM_BUF
         ? 1
         : tex->sampler_dim == GLSL_SAMPLER_DIM_1D
         ? 1 + tex->is_array
         : tex->sampler_dim == GLSL_SAMPLER_DIM_2D
              ? 2 + tex->is_array
              : tex->sampler_dim == GLSL_SAMPLER_DIM_3D
                   ? 3
                   : tex->sampler_dim == GLSL_SAMPLER_DIM_MS
                        ? 2 + tex->is_array
                        : 2;
   ti.expected_coords =
      tex->sampler_dim == GLSL_SAMPLER_DIM_BUF
         ? 1
         : tex->sampler_dim == GLSL_SAMPLER_DIM_1D
              ? 1
          : tex->sampler_dim == GLSL_SAMPLER_DIM_3D ||
                  tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE
             ? 3
             : 2;
   ti.is_array = tex->is_array && !tex->is_shadow;
   ti.array_sample =
      tex->op == nir_texop_tex && ti.is_array &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE);
   ti.cube_array_sample =
      ti.array_sample && tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   ti.shadow_sample =
      tex->op == nir_texop_tex && tex->is_shadow && !tex->is_array &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_RECT);
   /* The implicit-bias shadow compare shares the sampled-image compare
    * carrier, with the bias inserted after the compare: {compare, bias,
    * x[, y]}. */
   ti.shadow_bias_sample =
      tex->op == nir_texop_txb && tex->is_shadow &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       (tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !tex->is_array));
   ti.texture_fetch =
      tex->op == nir_texop_txf && !tex->is_shadow &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_RECT ||
       (tex->sampler_dim == GLSL_SAMPLER_DIM_3D && !tex->is_array));
   ti.texture_fetch_ms =
      tex->op == nir_texop_txf_ms && !tex->is_shadow &&
      tex->sampler_dim == GLSL_SAMPLER_DIM_MS;
   ti.buffer_fetch =
      tex->op == nir_texop_txf && !tex->is_shadow &&
      tex->sampler_dim == GLSL_SAMPLER_DIM_BUF;
   ti.plain_sample =
      tex->op == nir_texop_tex && !ti.is_array && !tex->is_shadow &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_3D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_RECT);
   ti.explicit_sample =
      tex->op == nir_texop_txl && !tex->is_shadow &&
       (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_3D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE);
   /* Vulkan's shadow-gather fallback lowers each tap to a scalar explicit-LOD
    * sample carrying the original comparator.  Both plain and array 2D forms
    * are accepted; array samples use the dedicated five-slot carrier alias
    * ({compare, x, y, layer, lod}).  The 1D shadow form shares the plain
    * samp_c_l carrier with a zero y slot (GL: sampler1DShadow textureLod). */
   ti.shadow_explicit_sample =
      tex->op == nir_texop_txl && tex->is_shadow &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_2D);
   ti.native_gather = lco_native_gather_eligible(tex);
   ti.shadow_gather = ti.native_gather && tex->is_shadow;
   ti.explicit_gradient =
      tex->op == nir_texop_txd &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_3D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_RECT ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) &&
      (!tex->is_array ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_2D) &&
      !tex->is_shadow;
   ti.shadow_gradient =
      tex->op == nir_texop_txd && tex->is_shadow && !tex->is_array &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_RECT);
   ti.shadow_array_gradient =
      tex->op == nir_texop_txd && tex->is_shadow && tex->is_array &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_2D);
   /* GL sampler1DArrayShadow/sampler2DArrayShadow texture() rides the
    * samp_c_2d_array carrier: the tuple is {compare, x, y, layer}, i.e. the
    * compare leads and the array layer follows the spatial coordinates. */
   ti.shadow_array_sample =
      tex->op == nir_texop_tex && tex->is_shadow && tex->is_array &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_2D);
   ti.any_gradient = ti.explicit_gradient || ti.shadow_gradient ||
                     ti.shadow_array_gradient;
   /* Bias/compare-array forms follow the same modifier convention: compare,
    * bias or offset lead the tuple and the array layer follows the spatial
    * coordinates. */
   const bool bias_src =
      (tex->op == nir_texop_tex || tex->op == nir_texop_txb) &&
      nir_tex_instr_src_index(tex, nir_tex_src_bias) >= 0;
   ti.bias_sample =
      bias_src && !tex->is_shadow &&
      ti.offset_index < 0 &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_3D ||
       (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE && !tex->is_array));
   /* The packed six-bit offset leads, the bias rides second, then the
    * spatial coordinates: {offset, bias, x[, y]}.  2D uses the four-slot
    * samp_b_o window, 1D the three-slot alias. */
   ti.bias_offset_sample =
      bias_src && !tex->is_shadow &&
      ti.offset_index >= 0 &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_3D);
   /* The shadow compare joins the bias+offset carrier as
    * {offset, bias, compare, x[, y]}. */
   ti.shadow_bias_offset_sample =
      bias_src && tex->is_shadow &&
      ti.offset_index >= 0 &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       (tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !tex->is_array));
   /* The widened samp_b/samp_c_b carrier windows (3D, cube, arrays, shadow
    * variants) have no established tuple layout and stay rejected. */
   return ti;
}

struct lco_native_gather_variant {
   enum lco_native_gather_tuple_kind tuple_kind;
   enum lco_opcode opcode_2d;
   enum lco_opcode opcode_2d_array;
   bool array_supported;
};

/* The table is limited to variants whose Vulkan semantics are established;
 * adding one here requires a matching NIR source/result contract. */
static const struct lco_native_gather_variant lco_native_gather_variants[] = {
   {LCO_NATIVE_GATHER_TUPLE_COORDS, LCO_OPCODE_GATHER_LZ_2D,
    LCO_OPCODE_GATHER_LZ_2D_ARRAY, true},
   {LCO_NATIVE_GATHER_TUPLE_COORDS_LOD, LCO_OPCODE_GATHER_L_2D,
    LCO_OPCODE_GATHER_L_2D_ARRAY, true},
   {LCO_NATIVE_GATHER_TUPLE_BIAS_COORDS, LCO_OPCODE_GATHER_B_2D,
    LCO_OPCODE_GATHER_B_2D, false},
   {LCO_NATIVE_GATHER_TUPLE_OFFSET_COORDS, LCO_OPCODE_GATHER_LZ_O_2D,
    LCO_OPCODE_GATHER_LZ_O_2D, false},
   {LCO_NATIVE_GATHER_TUPLE_OFFSET_COORDS_LOD, LCO_OPCODE_GATHER_L_O_2D,
    LCO_OPCODE_GATHER_L_O_2D, false},
   {LCO_NATIVE_GATHER_TUPLE_COMPARE_COORDS, LCO_OPCODE_GATHER_C_LZ_2D,
    LCO_OPCODE_GATHER_C_LZ_2D, false},
   {LCO_NATIVE_GATHER_TUPLE_COMPARE_COORDS_LOD, LCO_OPCODE_GATHER_C_L_2D,
    LCO_OPCODE_GATHER_C_L_2D, false},
   {LCO_NATIVE_GATHER_TUPLE_COMPARE_OFFSET_COORDS,
    LCO_OPCODE_GATHER_C_LZ_O_2D, LCO_OPCODE_GATHER_C_LZ_O_2D, false},
   {LCO_NATIVE_GATHER_TUPLE_COMPARE_OFFSET_COORDS_LOD,
    LCO_OPCODE_GATHER_C_L_O_2D, LCO_OPCODE_GATHER_C_L_O_2D, false},
};

/* Build a native gather from the data-driven tuple contract.  Every LG200
 * gather mnemonic uses the same VD/RK/RA encoding; the opcode metadata owns
 * the tuple width and the table owns the active Vulkan variant boundary. */
static struct lco_instr *
lco_build_native_gather(struct lco_isel_context *ctx,
                       const nir_tex_instr *tex,
                       const struct lco_index result[4],
                       const struct lco_index tuple[9], bool is_array,
                       enum lco_native_gather_tuple_kind tuple_kind,
                       const struct lco_index image[8],
                       const struct lco_index sampler[4])
{
   const struct lco_native_gather_variant *variant = NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(lco_native_gather_variants); ++i) {
      if (lco_native_gather_variants[i].tuple_kind == tuple_kind) {
         variant = &lco_native_gather_variants[i];
         break;
      }
   }
   if (!variant || (is_array && !variant->array_supported))
      return NULL;
   const enum lco_opcode opcode =
      is_array ? variant->opcode_2d_array : variant->opcode_2d;
   const unsigned tuple_count = lco_opcode_infos[opcode].src_group_size;
   if (tuple_count != lco_native_gather_tuple_width(tex) ||
       tuple_count > 9)
      return NULL;
   struct lco_index sources[11];
   for (unsigned i = 0; i < tuple_count; ++i)
      sources[i] = tuple[i];
   sources[tuple_count] = image[0];
   sources[tuple_count + 1] = sampler[0];
   return lco_builder_insert(&ctx->builder, opcode, 4, result,
                             tuple_count + 2, sources);
}

/* A constant zero texel offset is a no-op; anything else needs a carrier slot
 * that can carry it. */
static bool
lco_tex_offset_is_zero(const nir_tex_instr *tex)
{
   const int index = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   if (index < 0)
      return true;
   const nir_src *src = &tex->src[index].src;
   if (!nir_src_is_const(*src))
      return false;
   const nir_const_value *value = nir_src_as_const_value(*src);
   const unsigned components = nir_src_num_components(*src);
   for (unsigned c = 0; c < components; ++c)
      if (value[c].i32 != 0)
         return false;
   return true;
}

/* Emit the texture access itself.  The tuple carrier is chosen from the
 * analyzed shape: native gather, then the sampled/compare/gradient/bias/
 * offset families, then the plain sample.  Coordinates, image and sampler
 * descriptors arrive already built; the caller owns the result fixups.
 * Returns NULL through *out when the shape has no carrier. */
static enum lco_status
lco_tex_emit_access(struct lco_isel_context *ctx, nir_tex_instr *tex,
                    const struct lco_tex_info *ti,
                    const struct lco_index *image,
                    const struct lco_index *sampler,
                    struct lco_index *packed_coord,
                    const struct lco_index *result_regs, bool have_sampler,
                    struct lco_instr **out, char *error, size_t error_size)
{
   if (lco_flag_value(LCO_FLAG_DUMP_DEPTH_MS) != NULL) {
      /* D4 entry: identify the instruction behind every texture emit (op,
       * dim, array flag, result type).  This is what tells us whether the
       * constant sampled 0..3 fetches are the depth reads or unrelated. */
      fprintf(stderr,
              "lco: depth_ms seq=%u entry op=%d dim=%d array=%d dest_type=%d "
              "is_shadow=%d have_sampler=%d coords=%u gate=%d opts=%p",
              loong_tex_dbg_seq++, (int)tex->op, (int)tex->sampler_dim, (int)tex->is_array,
              (int)tex->dest_type, (int)tex->is_shadow, (int)have_sampler,
              (unsigned)ti->expected_coords,
              ctx->options && ctx->options->frontend.ms_sample_slots_are_vulkan_order,
              (void *)ctx->options);
      fputc(10, stderr);
   }

   /* The samp_c_2d_array carrier is {compare, x, y, layer}: it has no offset
    * slot, so an implicit-LOD textureOffset on sampler2DArrayShadow would
    * silently drop the offset and sample the wrong texels.  The layout for the
    * offset form is not established, so refuse it instead of guessing; a
    * constant zero offset is a no-op and keeps the supported form. */
   if (ti->shadow_array_sample && tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
       ti->offset_index >= 0 && !lco_tex_offset_is_zero(tex))
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "sampler2DArrayShadow textureOffset has no reviewed carrier");
   /* textureLodOffset on the same shape has the same problem: the carrier is
    * samp_c_l_o {offset, compare, x, y, lod} and has no layer slot, so a 2D
    * array would sample layer 0.  The six-slot {offset, compare, x, y, layer,
    * lod} layout is not established, so refuse it; the 1D array form keeps its
    * five-slot alias. */
   if (ti->shadow_explicit_sample && tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
       tex->is_array && ti->offset_index >= 0 &&
       !lco_tex_offset_is_zero(tex))
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "sampler2DArrayShadow textureLodOffset has no reviewed carrier");
   struct lco_instr *built;
   if (ti->native_gather) {
      const unsigned component = tex->component;
      if (component >= 4)
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "native gather component exceeds dmask width");
      built = lco_build_native_gather(ctx, tex, result_regs, packed_coord,
                                      tex->is_array,
                                      lco_native_gather_tuple_kind(tex),
                                      image, sampler);
      if (built && lco_flag_value(LCO_FLAG_DUMP_DEPTH_MS) != NULL) {
      /* D4: the sample operand computed in the coords path only matters if the
       * final instruction actually carries it. */
      const char *d4_name = "opcode";
      switch ((unsigned)built->opcode) {
      case LCO_OPCODE_SAMP_L: d4_name = "samp_l"; break;
      case LCO_OPCODE_LOAD_V_TEX_MIP: d4_name = "load_v_tex_mip"; break;
      case LCO_OPCODE_SAMP_C: d4_name = "samp_c"; break;
      case LCO_OPCODE_SAMP_B: d4_name = "samp_b"; break;
      default: break;
      }
      fprintf(stderr, "lco: depth_ms seq=%u emit opcode=%u (%s) num_srcs=%u",
              loong_tex_dbg_seq, (unsigned)built->opcode, d4_name, (unsigned)built->num_srcs);
      fputc(10, stderr);
   }
   if (!built)
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "native gather variant has no reviewed opcode");
      built->dmask = 1u << component;
      /* V10-10 diagnostic arm, kept as a recorded negative result: the
       * hypothesis that dmask:0001 (only one written result register)
       * explains the black integer gathers was refuted on hardware.  Forcing
       * dmask:1111 for integer destinations changes nothing -- the four
       * integer gather acceptance cases still read black -- so the native
       * gather_lz carries no integer result at all regardless of the write
       * mask.  The real fix is in lco_native_gather_eligible(), which keeps
       * integer destinations on the four-sample software path.  This switch
       * only documents the experiment and is inert without the variable. */
      if (lco_flag_value(LCO_FLAG_INT_GATHER_DMASK) != NULL &&
          (tex->dest_type == nir_type_int32 ||
           tex->dest_type == nir_type_uint32))
         built->dmask = 0xf;
   } else if (ti->shadow_array_gradient)
      /* Array shadow gradients append the layer to the compare, derivative
       * and coordinate tuple.  The sampler's VJ window is target-sized: five
       * slots for 1D arrays and eight for 2D arrays. */
      built = ti->offset_index >= 0
         ? (tex->sampler_dim == GLSL_SAMPLER_DIM_1D
               ? lco_build_samp_c_d_o_w6(
                    &ctx->builder, result_regs[0], result_regs[1],
                    result_regs[2], result_regs[3], packed_coord[0],
                    packed_coord[1], packed_coord[2], packed_coord[3],
                    packed_coord[4], packed_coord[5], image[0], sampler[0])
               : lco_build_samp_c_d_o_w9(
                    &ctx->builder, result_regs[0], result_regs[1],
                    result_regs[2], result_regs[3], packed_coord[0],
                    packed_coord[1], packed_coord[2], packed_coord[3],
                    packed_coord[4], packed_coord[5], packed_coord[6],
                    packed_coord[7], packed_coord[8], image[0], sampler[0]))
         : (tex->sampler_dim == GLSL_SAMPLER_DIM_1D
               ? lco_build_samp_c_d_w5(
                    &ctx->builder, result_regs[0], result_regs[1],
                    result_regs[2], result_regs[3], packed_coord[0],
                    packed_coord[1], packed_coord[2], packed_coord[3],
                    packed_coord[4], image[0], sampler[0])
               : lco_build_samp_c_d_w8(
                    &ctx->builder, result_regs[0], result_regs[1],
                    result_regs[2], result_regs[3], packed_coord[0],
                    packed_coord[1], packed_coord[2], packed_coord[3],
                    packed_coord[4], packed_coord[5], packed_coord[6],
                    packed_coord[7], image[0], sampler[0]));
   else if (ti->shadow_gradient)
      /* The offset carrier leads with the packed offset:
       * {offset, compare, ddx, ddy, coord} on samp_c_d_o. */
      built = ti->offset_index >= 0
         ? lco_build_samp_c_d_o(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], packed_coord[4],
              packed_coord[5], packed_coord[6], packed_coord[7], image[0],
              sampler[0])
         : tex->sampler_dim == GLSL_SAMPLER_DIM_1D
         ? lco_build_samp_c_d_w4(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], image[0], sampler[0])
         : tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
           tex->sampler_dim == GLSL_SAMPLER_DIM_RECT
         ? lco_build_samp_c_d_w7(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], packed_coord[4],
              packed_coord[5], packed_coord[6], image[0], sampler[0])
         : lco_build_samp_c_d(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], packed_coord[4],
              packed_coord[5], packed_coord[6], packed_coord[7],
              packed_coord[8], image[0], sampler[0]);
   else if (ti->shadow_bias_offset_sample)
      built = tex->sampler_dim == GLSL_SAMPLER_DIM_1D && tex->is_array
         ? lco_build_samp_c_b_o_w5(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], packed_coord[4], image[0],
              sampler[0])
         : tex->sampler_dim == GLSL_SAMPLER_DIM_1D
         ? lco_build_samp_c_b_o(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], image[0], sampler[0])
         : lco_build_samp_c_b_o_w5(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], packed_coord[4], image[0],
              sampler[0]);
   else if (ti->shadow_bias_sample)
      built = tex->sampler_dim == GLSL_SAMPLER_DIM_1D && tex->is_array
         ? lco_build_samp_c_b(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], image[0], sampler[0])
         : tex->sampler_dim == GLSL_SAMPLER_DIM_1D
         ? lco_build_samp_c_b_w3(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], image[0], sampler[0])
         : lco_build_samp_c_b(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], image[0], sampler[0]);
   else if (ti->shadow_array_sample)
      /* The plain samp_c carrier serves sampler1DArrayShadow
       * ({compare, x, layer}); the five-slot samp_c_2d_array serves
       * sampler2DArrayShadow ({compare, x, y, layer}). */
      built = tex->sampler_dim == GLSL_SAMPLER_DIM_1D
         ? (ti->offset_index >= 0
            ? lco_build_samp_c_o(
                 &ctx->builder, result_regs[0], result_regs[1],
                 result_regs[2], result_regs[3], packed_coord[0],
                 packed_coord[1], packed_coord[2], packed_coord[3], image[0],
                 sampler[0])
            : lco_build_samp_c(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], image[0], sampler[0]))
         : lco_build_samp_c_2d_array(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], image[0], sampler[0]);
   else if (ti->shadow_sample)
      built = ti->offset_index >= 0
         ? lco_build_samp_c_o(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], image[0], sampler[0])
         : lco_build_samp_c(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1], packed_coord[2],
              image[0], sampler[0]);
   else if (ti->shadow_explicit_sample && ti->offset_index >= 0)
      /* textureLodOffset: {offset, compare, x, y, lod} on samp_c_l_o for 2D
       * and {offset, compare, x, lod} on the four-slot alias for 1D. */
      built = tex->sampler_dim == GLSL_SAMPLER_DIM_1D && tex->is_array
         ? lco_build_samp_c_l_o_w5_array(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], packed_coord[4], image[0],
              sampler[0])
         : tex->sampler_dim == GLSL_SAMPLER_DIM_1D
         ? lco_build_samp_c_l_o_w4(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], image[0], sampler[0])
         : lco_build_samp_c_l_o(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], packed_coord[4], image[0],
              sampler[0]);
   else if (ti->shadow_explicit_sample)
      built = tex->is_array && tex->sampler_dim == GLSL_SAMPLER_DIM_2D
         ? lco_build_samp_c_l_2d_array(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], packed_coord[4], image[0],
              sampler[0])
         : tex->is_array
         ? lco_build_samp_c_l(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], image[0], sampler[0])
         : tex->sampler_dim == GLSL_SAMPLER_DIM_1D
         ? lco_build_samp_c_l_w3(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], image[0], sampler[0])
         : lco_build_samp_c_l(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], image[0], sampler[0]);
   else if (lco_tex_has_2d_gradient_tuple(tex, ti))
      built = ti->offset_index >= 0
         ? lco_build_samp_d_o_w7(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], packed_coord[4],
              packed_coord[5], packed_coord[6], image[0], sampler[0])
         : lco_build_samp_d_w6(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], packed_coord[4],
              packed_coord[5], image[0], sampler[0]);
   else if (ti->explicit_gradient)
      built = ti->offset_index >= 0
         ? (ti->expected_coords == 3 && !tex->is_array
            /* 3D gradient+offset is the one ten-value carrier:
             * {offset, ddx.xyz, ddy.xyz, coord.xyz}; with only nine slots the
             * trailing coordinate component is truncated. */
            ? lco_build_samp_d_o_w10(
                 &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
                 result_regs[3], packed_coord[0], packed_coord[1],
                 packed_coord[2], packed_coord[3], packed_coord[4],
                 packed_coord[5], packed_coord[6], packed_coord[7],
                 packed_coord[8], packed_coord[9], image[0], sampler[0])
            : lco_build_samp_d_o(
                 &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
                 result_regs[3], packed_coord[0], packed_coord[1],
                 packed_coord[2], packed_coord[3], packed_coord[4],
                 packed_coord[5], packed_coord[6], packed_coord[7],
                 packed_coord[8], image[0], sampler[0]))
         : lco_build_samp_d(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], packed_coord[4],
              packed_coord[5], packed_coord[6], packed_coord[7],
              packed_coord[8], image[0], sampler[0]);
   else if (ti->texture_fetch || ti->texture_fetch_ms)
      built = lco_build_load_v_tex_mip(
         &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
         result_regs[3], packed_coord[0], packed_coord[1], packed_coord[2],
         packed_coord[3], image[0]);
   else if (ti->explicit_sample) {
      if (ti->offset_index >= 0 &&
          (tex->sampler_dim == GLSL_SAMPLER_DIM_3D ||
           (tex->sampler_dim == GLSL_SAMPLER_DIM_2D && tex->is_array))) {
         built = lco_build_samp_l_o_w5(
            &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
            result_regs[3], packed_coord[0], packed_coord[1], packed_coord[2],
            packed_coord[3], packed_coord[4], image[0], sampler[0]);
      } else if (ti->offset_index >= 0) {
         built = lco_build_samp_l_o(
            &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
            result_regs[3], packed_coord[0], packed_coord[1], packed_coord[2],
            packed_coord[3], image[0], sampler[0]);
      } else if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE) {
         /* Explicit-LOD normalized sampling stays on the sampler unit
          * (samp_l): the sampler descriptor carries the image filter, the wrap
          * modes and the LOD window, and the samp_l LOD operand picks the
          * level.  The sampler packer collapses the window to max_lod = 0 when
          * the GL min filter is not a mipmap filter, so the LOD state has to be
          * passed through for the level to be selected at all.  The mip load is
          * a raw texel fetch and cannot filter, so it stays the lowering for
          * texelFetch and txf_ms only.
          *
          * Vulkan's unnormalized-coordinate samplers also belong here: the
          * sampler descriptor's FORCE_UNNORMALIZED bit makes the sampler read
          * raw texel coordinates. */
         /* The filtered 1D/2D array forms place the layer between the
          * spatial coordinates and LOD in the four-VGPR samp_l window.
          * This preserves min/mag filtering and fractional mip blending. */
         if (ti->sampler_index >= 0 && !tex->is_shadow &&
             (!ti->is_array || tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
              (tex->sampler_dim == GLSL_SAMPLER_DIM_1D && ctx->options &&
               ctx->options->frontend.vulkan_descriptor_handles_are_indirect))) {
            built = lco_build_samp_l(
               &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
               result_regs[3], packed_coord[0], packed_coord[1],
               packed_coord[2], packed_coord[3], image[0], sampler[0]);
         } else {
            const unsigned spatial =
               tex->sampler_dim == GLSL_SAMPLER_DIM_3D
                  ? 3
                  : tex->sampler_dim == GLSL_SAMPLER_DIM_1D ? 1 : 2;
            const struct lco_sampler_lod_state *lod_state = NULL;
            if (ctx->options && ctx->options->frontend.sampler_lod) {
               const unsigned count = ctx->options->frontend.sampler_lod_count;
               if (tex->texture_index >= count)
                  return lco_isel_errorf(error, error_size, LCO_ERROR_INVALID_ARGUMENT,
                                         "%s texture unit %u exceeds the supplied sampler LOD table (%u entries)",
                                         _mesa_shader_stage_to_string(ctx->program->stage),
                                         tex->texture_index, count);
               lod_state = &ctx->options->frontend.sampler_lod[tex->texture_index];
            }
            enum lco_status scaled_status = lco_tex_scaled_int_coords(
               ctx, image, packed_coord, spatial, tex->is_array, lod_state,
               have_sampler ? sampler : NULL, error, error_size);
            if (scaled_status != LCO_SUCCESS)
               return scaled_status;
            /* The mip load consumes its coordinate tuple as an aligned
             * consecutive group; the scaling work above produced fresh
             * temporaries, so a parallelcopy re-materializes the tuple. */
            struct lco_index tuple2[4];
            for (unsigned i = 0; i < 4; ++i)
               tuple2[i] = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_p_parallelcopy4(
                   &ctx->builder, tuple2[0], tuple2[1], tuple2[2], tuple2[3],
                   packed_coord[0], packed_coord[1], packed_coord[2],
                   packed_coord[3])) {
               return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                                     "failed to materialize mip-load coordinates");
            }
            for (unsigned i = 0; i < 4; ++i)
               packed_coord[i] = tuple2[i];
            built = lco_build_load_v_tex_mip(
               &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
               result_regs[3], packed_coord[0], packed_coord[1], packed_coord[2],
               packed_coord[3], image[0]);
         }
      } else {
         built = lco_build_samp_l(
            &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
            result_regs[3], packed_coord[0], packed_coord[1], packed_coord[2],
            packed_coord[3], image[0], sampler[0]);
      }
   }
   else if (ti->bias_offset_sample)
      /* texture-bias-offset: {offset, bias, x[, y]}.  An array appends the
       * layer, so a 2D array widens to the five-slot window
       * ({offset, bias, x, y, layer}) and a 1D array lands on the plain
       * four-slot samp_b_o ({offset, bias, x, layer}). */
      built = (tex->sampler_dim == GLSL_SAMPLER_DIM_1D && !tex->is_array)
         ? lco_build_samp_b_o_w3(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], image[0], sampler[0])
         : (tex->sampler_dim == GLSL_SAMPLER_DIM_3D ||
            (tex->sampler_dim == GLSL_SAMPLER_DIM_2D && tex->is_array))
         ? lco_build_samp_b_o_w5(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], packed_coord[4], image[0],
              sampler[0])
         : lco_build_samp_b_o(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1],
              packed_coord[2], packed_coord[3], image[0], sampler[0]);
   else if (ti->bias_sample &&
            (tex->sampler_dim == GLSL_SAMPLER_DIM_3D ||
             tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE ||
             (tex->sampler_dim == GLSL_SAMPLER_DIM_2D && tex->is_array)))
      /* texture-bias-3d/cube: {bias, x, y, z} in the widened samp_b_w4
       * window (v0=2.0 bias, v1=x, v2=y, v3=z).  A 2D array carries the layer
       * as the fourth coordinate, so it rides the same four-slot window
       * ({bias, x, y, layer}); a 1D array keeps the three-slot
       * {bias, x, layer}. */
      built = lco_build_samp_b_w4(
         &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
         result_regs[3], packed_coord[0], packed_coord[1], packed_coord[2],
         packed_coord[3], image[0], sampler[0]);
   else if (ti->bias_sample)
      built = lco_build_samp_b(
         &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
         result_regs[3], packed_coord[0], packed_coord[1], packed_coord[2],
         image[0], sampler[0]);
   else if (ti->offset_index >= 0 &&
            (tex->sampler_dim == GLSL_SAMPLER_DIM_3D && !tex->is_array))
      /* texture-offset-3d: {packed_offset, x, y, z}.  An offset of
       * ivec3(1,-2,1) packs as 0x00013e01, x in byte 0, y in byte 1 and z in
       * byte 2. */
      built = lco_build_samp_o_w4(
         &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
         result_regs[3], packed_coord[0], packed_coord[1], packed_coord[2],
         packed_coord[3], image[0], sampler[0]);
   else if (ti->offset_index >= 0 && tex->is_array &&
            tex->sampler_dim == GLSL_SAMPLER_DIM_2D)
      /* texture-offset-2d-array: the offset tuple keeps the array layer as
       * its fourth slot, i.e. {offset, s, t, layer}; the three-slot samp_o
       * drops the layer and samples layer 0 for every layer.  The 1D array
       * spacing stays on the three-slot form until its own tuple is
       * established. */
      built = lco_build_samp_o_w4(
         &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
         result_regs[3], packed_coord[0], packed_coord[1], packed_coord[2],
         packed_coord[3], image[0], sampler[0]);
   else
      built = ti->offset_index >= 0
         ? lco_build_samp_o(
              &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
              result_regs[3], packed_coord[0], packed_coord[1], packed_coord[2],
              image[0], sampler[0])
         : lco_build_samp(
             &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
             result_regs[3], packed_coord[0], packed_coord[1], packed_coord[2],
             image[0], sampler[0]);
   *out = built;
   return LCO_SUCCESS;
}

/* The texture-samples query: the sample count is derived from the image
 * descriptor and written straight to the SSA definition. */
static enum lco_status
lco_tex_select_samples(struct lco_isel_context *ctx, nir_tex_instr *tex,
                       const struct lco_index image[8], char *error,
                       size_t error_size)
{
   /* Sample count of the view: only the multisample descriptor types
    * (word 3, bits 28..31 = 14/15) carry four samples; everything else
    * returns one.  The LG200 limits MSAA to 4x. */
   if (tex->def.num_components != 1 || tex->def.bit_size != 32) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "texture samples query requires one 32-bit result");
   }
   struct lco_index typef = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_bfe_u32(&ctx->builder, typef, image[3],
                            lco_constant(28), lco_constant(4)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to read the image descriptor type");
   struct lco_index one_s = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index zero_s = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_mov_imm_b32(&ctx->builder, one_s,
                                lco_constant(UINT32_MAX)) ||
       !lco_build_s_mov_imm_b32(&ctx->builder, zero_s,
                                lco_constant(0)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to materialize texture samples constants");
   struct lco_index ms14 = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index ms15 = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index cmp14 = lco_temp(ctx->program, LCO_REG_SCC);
   struct lco_index cmp15 = lco_temp(ctx->program, LCO_REG_SCC);
   if (!lco_build_s_cmp_imm_eq_u32(&ctx->builder, cmp14, typef,
                                   lco_constant(14)) ||
       !lco_build_s_select_b32(&ctx->builder, ms14, one_s, zero_s,
                               lco_scc()) ||
       !lco_build_s_cmp_imm_eq_u32(&ctx->builder, cmp15, typef,
                                   lco_constant(15)) ||
       !lco_build_s_select_b32(&ctx->builder, ms15, one_s, zero_s,
                               lco_scc()))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to detect a multisample image type");
   struct lco_index ms = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_or_b32(&ctx->builder, ms, ms14, ms15))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to combine the multisample type");
   struct lco_index four = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index one_v = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index count = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index cmpms = lco_temp(ctx->program, LCO_REG_SCC);
   if (!lco_build_s_mov_imm_b32(&ctx->builder, four, lco_constant(4)) ||
       !lco_build_s_mov_imm_b32(&ctx->builder, one_v, lco_constant(1)) ||
       !lco_build_s_cmp_ne_i32(&ctx->builder, cmpms, ms, lco_constant(0)) ||
       !lco_build_s_select_b32(&ctx->builder, count, four, one_v,
                               lco_scc()))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to select the sample count");
   /* Zero-sized descriptors are the null-image pack: the sample count
    * must read 0 (robustness2 null semantics). */
   struct lco_index raw_w1 = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index cmp0 = lco_temp(ctx->program, LCO_REG_SCC);
   struct lco_index count2 = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_bfe_u32(&ctx->builder, raw_w1, image[2],
                            lco_constant(0), lco_constant(14)) ||
       !lco_build_s_cmp_imm_eq_u32(&ctx->builder, cmp0, raw_w1,
                                   lco_constant(0)) ||
       !lco_build_s_select_b32(&ctx->builder, count2, zero_s, count,
                               lco_scc()))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to null-test the sample count");
   count = count2;
   struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 32,
   };
   result.components[0] = count;
   if (!lco_set_ssa(ctx, &tex->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid texture samples SSA definition");
   ctx->program->uses_texture = true;
   return LCO_SUCCESS;
}

/* The buffer texel-fetch arm: it takes the coord and the texture handle
 * analysed above and always returns. */
static enum lco_status
lco_tex_select_buffer_fetch(struct lco_isel_context *ctx,
                            nir_tex_instr *tex,
                            struct lco_isel_value coord,
                            struct lco_isel_value texture_handle,
                            char *error, size_t error_size)
{
   if (texture_handle.components[0].kind != LCO_INDEX_CONSTANT &&
       !lco_is_sgpr_value(texture_handle.components[0])) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "buffer texel fetch requires a scalar uniform descriptor handle");
   }
   struct lco_index descriptor[4];
   enum lco_status status =
      texture_handle.components[0].kind == LCO_INDEX_CONSTANT
         ? lco_load_texture_buffer_descriptor(
              ctx, texture_handle.components[0].value, descriptor, error,
              error_size)
         : lco_load_texture_buffer_descriptor_dynamic(
              ctx, texture_handle.components[0], descriptor, error,
              error_size);
   if (status != LCO_SUCCESS)
      return status;
   struct lco_index address;
   status = lco_materialize_vgpr(
      ctx, coord.components[0], &address, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   struct lco_index result_regs[4];
   for (unsigned i = 0; i < ARRAY_SIZE(result_regs); ++i)
      result_regs[i] = lco_temp(ctx->program, LCO_REG_VGPR);
   /* Robust texel fetch: buffer-texel lanes outside [0, size/4) must
    * return the (0,0,0,1) missing value (robustBufferAccess2), and the
    * fetch must not touch the unmapped negative/overflow addresses. */
   const bool robust_texel =
      ctx->options &&
      (ctx->options->pipeline.robust_ubo_access ||
       ctx->options->pipeline.robust_ssbo_access);
   struct lco_index valid_mask = {0};
   struct lco_index valid_value = {0};
   struct lco_index safe_address = address;
   struct lco_index block = {0};
   if (robust_texel) {
      /* The view's block size is the descriptor stride (bits 48..61 of
       * dword one).  The bound is checked in bytes - (index + 1) * block
       * <= byte size - so a view wider than one dword (RG32, RGBA16,
       * R64) no longer admits texels past the end of the bound range the
       * way a "byte size >> 2" element count did. */
      block = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index block_shift = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index stride_mask = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_mov_imm_b32(&ctx->builder, stride_mask,
                                   lco_constant(0x3fff)) ||
          !lco_build_s_srl_b32(&ctx->builder, block_shift, descriptor[1],
                               lco_constant(16)) ||
          !lco_build_s_and_b32(&ctx->builder, block, block_shift,
                               stride_mask)) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to size a robust texel fetch");
      }
      struct lco_index ge = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      struct lco_index lt = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      struct lco_index carry = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      struct lco_index next = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index end_byte = lco_temp(ctx->program, LCO_REG_VGPR);
      /* High half of (index + 1) * block.  The in-bounds test is
       * (index + 1) * block <= byte size with block up to 0x3fff, so the
       * product needs 46 bits and a 32-bit multiply silently wraps: index
       * 0x20000000 on an RGBA32 view (block 16) lands on 0x10, which looks
       * in-bounds, and the out-of-range index then reaches the formatted fetch
       * instead of the (0,0,0,1) missing value robustness2 promises (review
       * TEXGS-002).  The ISA has no integer divide, so the exact test is the
       * 64-bit product: a non-zero high word means the product exceeds
       * 2^32 - 1 and therefore exceeds any byte size. */
      struct lco_index prod_hi = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index hi_zero = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      struct lco_index hi_val = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index lt_val = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index ge_val = lco_temp(ctx->program, LCO_REG_VGPR);
      valid_value = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_cmp_ge_i32(&ctx->builder, ge, address,
                                  lco_constant(0)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "rmask ge");
      if (!lco_build_v_add_u32(&ctx->builder, next, carry,
                               address, lco_constant(1)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "rmask add");
      if (!lco_build_v_mul_u32(&ctx->builder, end_byte, next, block) ||
          !lco_build_v_mul_hi_u32(&ctx->builder, prod_hi, next, block) ||
          !lco_build_v_cmp_eq_u32(&ctx->builder, hi_zero, prod_hi,
                                  lco_constant(0)) ||
          !lco_build_v_cmp_le_u32(&ctx->builder, lt, end_byte,
                                  descriptor[2]))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "rmask lt");
      if (!lco_build_v_select_b32(&ctx->builder, lt_val,
                                  lco_constant(0xffffffff),
                                  lco_constant(0), lt))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "rmask selt");
      if (!lco_build_v_select_b32(&ctx->builder, ge_val,
                                  lco_constant(0xffffffff),
                                  lco_constant(0), ge))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "rmask selg");
      if (!lco_build_v_select_b32(&ctx->builder, hi_val,
                                  lco_constant(0xffffffff),
                                  lco_constant(0), hi_zero) ||
          !lco_build_v_and_b32(&ctx->builder, valid_value, ge_val, lt_val) ||
          !lco_build_v_and_b32(&ctx->builder, valid_value, valid_value,
                               hi_val))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "rmask and");
      valid_mask = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      if (!lco_build_v_cmp_lg_i32(&ctx->builder, valid_mask, valid_value,
                                  lco_constant(0))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to mask a robust texel fetch");
      }
      safe_address = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_select_b32(&ctx->builder, safe_address, address,
                                  lco_constant(0), valid_mask)) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to clamp a robust texel fetch");
      }
   }
   if (!lco_build_load_v_buff_fmtdesc_c4(
          &ctx->builder, result_regs[0], result_regs[1], result_regs[2],
          result_regs[3], safe_address, descriptor[0], lco_constant(0))) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to build buffer texel fetch");
   }
   if (robust_texel) {
      /* The formatted buffer fetch may clear the predicate file on a
       * compute carrier.  valid_value is an ordinary VGPR and survives the
       * fetch, so rebuild the lane mask before every post-fetch select. */
      struct lco_index result_mask =
         lco_temp(ctx->program, LCO_REG_LANE_MASK);
      if (!lco_build_v_cmp_lg_i32(&ctx->builder, result_mask, valid_value,
                                  lco_constant(0))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to rebuild a robust texel fetch mask");
      }
       /* Missing-channel alpha.  The formatted buffer fetch resolves an
        * absent alpha channel through the descriptor's ONE source, and the
        * hardware presents that as 1.0f even for an integer number format,
        * where the missing value is the integer 1.  A view with no alpha
        * channel therefore takes the format's own one - integer 1 for
        * UINT/SINT, 1.0f otherwise - while a view that has alpha keeps the
        * fetched channel. */
      struct lco_index swiz_fmt = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index num_fmt = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index is_u = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index is_s = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index is_int = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index int_cmp_u = lco_temp(ctx->program, LCO_REG_SCC);
      struct lco_index int_cmp_s = lco_temp(ctx->program, LCO_REG_SCC);
      struct lco_index int_cmp_any = lco_temp(ctx->program, LCO_REG_SCC);
      struct lco_index one_bits = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index has_alpha =
         lco_temp(ctx->program, LCO_REG_LANE_MASK);
      struct lco_index one_v = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index alpha_sel = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index low3_mask = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index swiz_shift = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index num_shift = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_mov_imm_b32(&ctx->builder, low3_mask,
                                   lco_constant(7)) ||
          !lco_build_s_srl_b32(&ctx->builder, swiz_shift, descriptor[3],
                               lco_constant(9)) ||
          !lco_build_s_and_b32(&ctx->builder, swiz_fmt, swiz_shift,
                               low3_mask) ||
          !lco_build_s_srl_b32(&ctx->builder, num_shift, descriptor[3],
                               lco_constant(12)) ||
          !lco_build_s_and_b32(&ctx->builder, num_fmt, num_shift,
                               low3_mask) ||
          !lco_build_s_cmp_imm_eq_u32(&ctx->builder, int_cmp_u, num_fmt,
                                      lco_constant(4)) ||
          !lco_build_s_select_b32(&ctx->builder, is_u, lco_constant(1),
                                  lco_constant(0),
                                  lco_scc()) ||
          !lco_build_s_cmp_imm_eq_u32(&ctx->builder, int_cmp_s, num_fmt,
                                      lco_constant(5)) ||
          !lco_build_s_select_b32(&ctx->builder, is_s, lco_constant(1),
                                  lco_constant(0),
                                  lco_scc()) ||
          !lco_build_s_or_b32(&ctx->builder, is_int, is_u, is_s) ||
          !lco_build_s_cmp_imm_ne_u32(&ctx->builder, int_cmp_any, is_int,
                                      lco_constant(0)) ||
          !lco_build_s_select_b32(&ctx->builder, one_bits,
                                  lco_constant(1),
                                  lco_constant(0x3f800000),
                                  lco_scc()) ||
          !lco_build_v_cmp_eq_u32(&ctx->builder, has_alpha, swiz_fmt,
                                  lco_constant(7)) ||
          !lco_build_v_mov_b32(&ctx->builder, one_v, one_bits) ||
          !lco_build_v_select_b32(&ctx->builder, alpha_sel,
                                  result_regs[3], one_v, has_alpha)) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to synthesize a texel alpha");
      }
      result_regs[3] = alpha_sel;
       /* The valid lanes keep the descriptor's own formatted result: the
        * packed buffer view carries the format's missing-channel swizzle
        * (ZERO/ONE for an R view, W for an RGBA view), so the hardware already
        * presents the texelFetch vector.  Only the masked lanes are replaced
        * below, with exact zeros for a view that has alpha and the format's
        * own one in the missing alpha channel otherwise. */
      struct lco_index fill_alpha = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index fill_zero = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      struct lco_index fill_sel = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_select_b32(&ctx->builder, fill_alpha,
                                  lco_constant(0), one_v, has_alpha) ||
          /* A null (zero-sized) view has no whole texel in range and takes
           * exact zeros rather than the format's one. */
          !lco_build_v_cmp_ge_u32(&ctx->builder, fill_zero, descriptor[2],
                                  block) ||
          !lco_build_v_select_b32(&ctx->builder, fill_sel, fill_alpha,
                                  lco_constant(0), fill_zero)) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to fill a robust texel fetch");
      }
      for (unsigned i = 0; i < 3; ++i) {
         struct lco_index sel = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_select_b32(&ctx->builder, sel, result_regs[i],
                                     lco_constant(0), result_mask)) {
            return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                                  "failed to zero-fill a robust texel fetch");
         }
         result_regs[i] = sel;
      }
      struct lco_index sel = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_select_b32(&ctx->builder, sel, result_regs[3],
                                  fill_sel, result_mask)) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to alpha-fill a robust texel fetch");
      }
      result_regs[3] = sel;
   }
   /* Only the plain fetch returns the formatted-load carrier's own
    * aligned def group.  The robust mask/fill selects above replace every
    * lane with a fresh temporary, so the four components are no longer a
    * materialized group: claiming consecutiveness would let a grouped
    * consumer (the 128-bit SSBO/texel-buffer store) skip its grouped copy
    * and the packer would then reject scattered registers.  Report the
    * value as non-consecutive so a tuple consumer materializes the copy. */
   struct lco_isel_value result = {
      .num_components = 4,
      .bit_size = 32,
      .contiguity = robust_texel ? LCO_ISEL_CONTIGUITY_SCATTERED : LCO_ISEL_CONTIGUITY_LINEAR,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(result_regs); ++i)
      result.components[i] = result_regs[i];
   if (!lco_set_ssa(ctx, &tex->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid buffer texel fetch SSA definition");
   ctx->program->uses_texture = true;
   return LCO_SUCCESS;
}

/* Clamp the texel-fetch coordinates to the image bounds: the spatial
 * dimension count comes from the sampler dim. */
static enum lco_status
lco_tex_clamp_fetch_coords(struct lco_isel_context *ctx, nir_tex_instr *tex,
                           const struct lco_index image[8],
                           struct lco_index packed_coord[10], char *error,
                           size_t error_size)
{
   unsigned num_spatial = 0;
   switch (tex->sampler_dim) {
   case GLSL_SAMPLER_DIM_1D:
      num_spatial = 1;
      break;
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_RECT:
      num_spatial = 2;
      break;
   case GLSL_SAMPLER_DIM_3D:
      num_spatial = 3;
      break;
   default:
      break;
   }
   if (num_spatial > 0) {
      enum lco_status status = lco_clamp_texel_fetch_coords(
         ctx, image, packed_coord, num_spatial, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }
   return LCO_SUCCESS;
}

/* Round the interpolated layer and repack the coordinate slots for an
 * array sample.  packed_coord is in/out: the slots are rewritten.  The
 * five layer predicates are computed by the caller. */
/* Diagnostic: the instruction that defines want, searched across every block.
 * A phi's incoming values live in its predecessor blocks, so a within-block
 * scan cannot name them. */
static const struct lco_instr *
lco_dbg_program_producer(const struct lco_program *program, struct lco_index want)
{
   if (!program || !program->blocks)
      return NULL;
   for (size_t b = 0; b < program->block_count; b++) {
      const struct lco_block *blk = program->blocks[b];
      if (!blk)
         continue;
      for (size_t i = blk->instruction_count; i > 0; i--) {
         const struct lco_instr *ins = blk->instructions[i - 1];
         for (unsigned d = 0; d < ins->num_defs; d++)
            if (ins->defs[d].kind == want.kind &&
                ins->defs[d].value == want.value)
               return ins;
      }
   }
   return NULL;
}

static enum lco_status
lco_tex_pack_array_layer(struct lco_isel_context *ctx,
                         const struct lco_tex_info ti,
                         const struct lco_index image[8], unsigned layer_slot,
                         bool gradient_array_layer,
                         bool gradient_offset_array_layer,
                         bool lod_offset_array_layer,
                         bool lod_array_layer,
                         bool bias_offset_array_layer,
                         bool shadow_gradient_offset_array_layer,
                         struct lco_index packed_coord[10], char *error,
                         size_t error_size)
{
   /* Round the interpolated layer via its fractional part: the layer
    * picks up one ulp of hardware-vs-CPU interpolation difference at
    * the .5 boundary, and v_add_f32(layer + 0.5) can hit the f32
    * half-way rounding to the next integer; comparing fract(layer)
    * against 0.5 in VGPRs avoids both sources. */
   struct lco_index last_s = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index last_f = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_index frac = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_index ge = lco_temp(ctx->program, LCO_REG_LANE_MASK);
   struct lco_index one = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_index carry = lco_temp(ctx->program, LCO_REG_VGPR);
   if (lco_flag_value(LCO_FLAG_DUMP_LAYER_ROUND) != NULL) {
      /* The layer that enters the round-half-up lives in packed_coord[layer_slot];
       * its kind/value identify the producing index (constant vs temporary).
       * Printing the producing opcode needs the builder block walk, which is
       * the next diagnostic step if the kind/value pair is not enough. */
      fprintf(stderr, "lco: pack_array_layer layer_slot=%u src_kind=%d src_value=%u",
              layer_slot, (int)packed_coord[layer_slot].kind,
              (unsigned)packed_coord[layer_slot].value);
      fputc(10, stderr);
      /* Two hops back from the layer value: which instruction produced it, and
       * which produced that instruction's first temporary source.  A layer
       * that arrives with a half already added shows a V_ADD_F32 against
       * 0x3f000000 in one of those hops. */
      if (ctx->builder.block && ctx->builder.block->instruction_count) {
         const struct lco_block *block = ctx->builder.block;
         const unsigned tag = (unsigned)packed_coord[layer_slot].value;
         struct lco_index cur = packed_coord[layer_slot];
         for (unsigned hop = 0; hop < 2; hop++) {
            const struct lco_instr *producer = NULL;
            for (size_t i = block->instruction_count; i > 0; i--) {
               const struct lco_instr *ins = block->instructions[i - 1];
               for (unsigned d = 0; d < ins->num_defs; d++) {
                  if (ins->defs[d].kind == cur.kind &&
                      ins->defs[d].value == cur.value) {
                     producer = ins;
                     break;
                  }
               }
               if (producer)
                  break;
            }
            if (!producer) {
               fprintf(stderr, "lco: layer_producer tag=%u hop%u=none",
                       tag, hop + 1);
               fputc(10, stderr);
               break;
            }
            fprintf(stderr, "lco: layer_producer tag=%u hop%u=opcode %d srcs=[",
                    tag, hop + 1, (int)producer->opcode);
            for (unsigned s = 0; s < producer->num_srcs; s++)
               fprintf(stderr, "%sk=%d v=%u", s ? ", " : "",
                       (int)producer->srcs[s].kind,
                       (unsigned)producer->srcs[s].value);
            fprintf(stderr, "]");
            fputc(10, stderr);
            /* A phi carries the layer across the loop, so its incoming edges
             * are where a wrong coordinate enters: name each edge producer. */
            if (producer->opcode == LCO_OPCODE_P_PHI) {
               for (unsigned s = 0; s < producer->num_srcs; s++) {
                  const struct lco_index edge = producer->srcs[s];
                  const struct lco_instr *in =
                     lco_dbg_program_producer(ctx->builder.program, edge);
                  fprintf(stderr, "lco: layer_phi tag=%u edge=%u src_k=%d v=%u in=",
                          tag, s, (int)edge.kind, (unsigned)edge.value);
                  if (!in) {
                     fprintf(stderr, "none");
                  } else {
                     fprintf(stderr, "opcode %d srcs=[", (int)in->opcode);
                     for (unsigned q = 0; q < in->num_srcs; q++)
                        fprintf(stderr, "%sk=%d v=%u", q ? ", " : "",
                                (int)in->srcs[q].kind,
                                (unsigned)in->srcs[q].value);
                     fprintf(stderr, "]");
                  }
                  fputc(10, stderr);
               }
            }
            /* A parallel copy places the layer at the same slot index it
             * occupies in packed_coord; following its first temporary instead
             * walks into an unrelated coordinate. */
            bool followed = false;
            const bool copy = producer->opcode >= LCO_OPCODE_P_PARALLELCOPY2 &&
                              producer->opcode <= LCO_OPCODE_P_PARALLELCOPY9;
            if (copy && layer_slot < producer->num_srcs) {
               cur = producer->srcs[layer_slot];
               followed = true;
            }
            for (unsigned s = 0; !followed && s < producer->num_srcs; s++) {
               if (producer->srcs[s].kind == LCO_INDEX_TEMP) {
                  cur = producer->srcs[s];
                  followed = true;
               }
            }
            if (!followed)
               break;
         }
      }
   }
   struct lco_index round_f = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_index clamped = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_index clamped2 = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_index floor_f = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_index floor_i = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_index low_bit = lco_temp(ctx->program, LCO_REG_VGPR);
   /* The layer is computed as an exact integer in the isel instead of handing
    * the sampler "z + carry".  The old form leaves the coordinate at
    * 3.99999976 for z = 3 - 1ulp, and the hardware fixed-point conversion
    * rounds that to 4.0, so the sampled layer jumps one layer at the boundary
    * (hardware probe: z=0x403fffff sampled layer 4 before this).  The integer
    * form produces 3.0 and is unambiguous whatever conversion follows, which
    * is what turns the fifteen image_view 2d_array cases from failing to
    * passing (18/18 with the arm, 15 failures without it) while the array
    * filtering rows stay green.  The floor step is a real floor, not a
    * truncation: a negative coordinate such as -0.3 has to floor to -1 so the
    * carry lands on 0, and truncation would give 1.  The interface keeps the
    * parity bit so half-even can be enabled here later; this stays half-up,
    * which is the rule the hardware probe measured (z = 2.5 samples layer 3).
    * LOONGVK_LAYER_INTEGER_ROUND=0 restores the old floating-point form and is
    * only kept for the A/B that proved the split. */
   const char *integer_round_env = lco_flag_value(LCO_FLAG_LAYER_INTEGER_ROUND);
   const bool integer_round =
      !(integer_round_env && *integer_round_env &&
        integer_round_env[0] == '0');
   const bool base_ok =
      lco_build_s_bfe_u32(&ctx->builder, last_s, image[5],
                          lco_constant(13), lco_constant(13)) &&
      lco_build_v_fcvt_f32_u32(&ctx->builder, last_f, last_s) &&
      lco_build_v_fract_f32(&ctx->builder, frac, packed_coord[layer_slot]) &&
      lco_build_v_cmp_ge_f32(&ctx->builder, ge, frac, lco_constant(0x3f000000)) &&
      lco_build_v_mov_b32(&ctx->builder, one, lco_constant(0x3f800000)) &&
      (lco_flag_value(LCO_FLAG_ARRAY_LAYER_TRUNC) != NULL
          ? lco_build_v_mov_b32(&ctx->builder, carry, lco_constant(0))
          : lco_build_v_select_b32(&ctx->builder, carry, one,
                                   lco_constant(0), ge));
   bool round_ok = false;
   if (base_ok && integer_round) {
      /* `v_fcvt_i32_f32` truncates toward zero, which is wrong for negative
       * texture coordinates (the filtering family samples outside [0,1)):
       * for z=-0.3 the true floor is -1 while the truncation is 0, so the
       * half-up carry would select layer 1 instead of 0.  Use v_floor_f32 as
       * the base and only use the integer conversion for the parity bit that
       * the half-even interface needs later. */
      round_ok =
         lco_build_v_floor_f32(&ctx->builder, floor_f,
                               packed_coord[layer_slot]) &&
         lco_build_v_fcvt_i32_f32(&ctx->builder, floor_i, floor_f) &&
         lco_build_v_and_b32(&ctx->builder, low_bit, floor_i,
                             lco_constant(1)) &&
         lco_build_v_add_f32(&ctx->builder, round_f, floor_f, carry);
   } else if (base_ok) {
      round_ok = lco_build_v_add_f32(&ctx->builder, round_f,
                                     packed_coord[layer_slot], carry);
   }
   if (!round_ok ||
       !lco_build_v_min_f32(&ctx->builder, clamped, round_f, last_f) ||
       !lco_build_v_max_f32(&ctx->builder, clamped2, clamped, lco_constant(0))) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to round an array sampling layer");
   }
   /* Repack the whole tuple so the rounded layer lands back in its slot.
    * The carrier keeps its materialized width because the sampler's source
    * group must stay consecutive: three slots for the 1D array (layer in
    * slot 1 or, with a leading offset/bias, slot 2), four for the 2D
    * plain/shadow and cube-array forms, and the full nine-slot group for
    * the gradient arrays (the derivatives lead, so the layer sits at
    * 3 * expected_coords).  Substituting the layer in place without this
    * repack leaves the slot on a pre-rounding temporary and the pipeline
    * fails with "source group temporaries are not consecutive". */
   const unsigned repack_slots =
      (gradient_array_layer || gradient_offset_array_layer)
         ? 9u
         : shadow_gradient_offset_array_layer
            ? 3u * ti.expected_coords + 3u
         : lod_offset_array_layer
            ? ti.expected_coords + 3u /* {offset, x[, y], layer, lod} */
         : lod_array_layer
            ? 4u /* {x[, y], layer, lod} in a four-register window */
            : bias_offset_array_layer
               ? ti.expected_coords + 3u /* {offset, bias, x[, y], layer} */
               : layer_slot == 3 ? 4u : 3u;
   struct lco_index repack[9];
   struct lco_index repack_src[9];
   for (unsigned i = 0; i < repack_slots; ++i) {
      repack[i] = lco_temp(ctx->program, LCO_REG_VGPR);
      repack_src[i] =
         i == layer_slot ? clamped2 : packed_coord[i];
   }
   const bool layer_copied =
      repack_slots == 9
         ? lco_build_p_parallelcopy9(
              &ctx->builder, repack[0], repack[1], repack[2], repack[3],
              repack[4], repack[5], repack[6], repack[7], repack[8],
              repack_src[0], repack_src[1], repack_src[2], repack_src[3],
              repack_src[4], repack_src[5], repack_src[6], repack_src[7],
              repack_src[8])
      : repack_slots == 6
         ? lco_build_p_parallelcopy6(
              &ctx->builder, repack[0], repack[1], repack[2], repack[3],
              repack[4], repack[5], repack_src[0], repack_src[1],
              repack_src[2], repack_src[3], repack_src[4], repack_src[5])
      : repack_slots == 5
         ? lco_build_p_parallelcopy5(
              &ctx->builder, repack[0], repack[1], repack[2], repack[3],
              repack[4], repack_src[0], repack_src[1], repack_src[2],
              repack_src[3], repack_src[4])
      : repack_slots == 4
         ? lco_build_p_parallelcopy4(
              &ctx->builder, repack[0], repack[1], repack[2], repack[3],
              repack_src[0], repack_src[1], repack_src[2], repack_src[3])
         : lco_build_p_parallelcopy3(
              &ctx->builder, repack[0], repack[1], repack[2],
              repack_src[0], repack_src[1], repack_src[2]);
   if (!layer_copied) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to repack an array sampling layer");
   }
   for (unsigned i = 0; i < repack_slots; ++i)
      packed_coord[i] = repack[i];
   return LCO_SUCCESS;
}

/* Build the robustImageAccess clamp state: the per-dimension limits from
 * the image descriptor, the clamped coordinates, LOD and the mask.  The
 * arrays and the three scalars are written through. */
static enum lco_status
lco_tex_build_robust_state(struct lco_isel_context *ctx, nir_tex_instr *tex,
                           const struct lco_index image[8],
                           struct lco_isel_value coord,
                           struct lco_index packed_coord[10],
                           bool robust_array, unsigned robust_spatial,
                           unsigned robust_dims,
                           struct lco_index robust_limits[4],
                           struct lco_index robust_coord[4],
                           struct lco_index *robust_lod,
                           struct lco_index *robust_last_level,
                           struct lco_index *robust_mask, char *error,
                           size_t error_size)
{
   for (unsigned i = 0; i < robust_dims; ++i)
      robust_limits[i] = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_bfe_u32(&ctx->builder, robust_limits[0], image[2],
                            lco_constant(0), lco_constant(14)) ||
          (robust_spatial >= 2 &&
           !lco_build_s_bfe_u32(&ctx->builder, robust_limits[1], image[2],
                                lco_constant(14), lco_constant(14))) ||
          (robust_spatial >= 3 &&
           !lco_build_s_bfe_u32(&ctx->builder, robust_limits[2], image[4],
                                lco_constant(0), lco_constant(13))) ||
          (robust_array &&
           !lco_build_s_bfe_u32(&ctx->builder, robust_limits[robust_spatial],
                                image[5], lco_constant(13),
                                lco_constant(13))))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to unpack robust image bounds");
   /* Array layer bound: clamp the layer to the view's first layer and
    * mask lanes whose layer is past the last layer. */
   if (robust_array) {
      struct lco_index base = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index delta = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index count = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_bfe_u32(&ctx->builder, base, image[5],
                               lco_constant(0), lco_constant(13)) ||
          !lco_build_s_sub_i32(&ctx->builder, delta,
                               robust_limits[robust_spatial], base) ||
          !lco_build_s_add_imm_i32(&ctx->builder, count, delta,
                                   lco_constant(1)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to size the robust layer range");
      robust_limits[robust_spatial] = count;
   }
   for (unsigned i = 0; i < robust_dims; ++i) {
      enum lco_status cs = lco_materialize_vgpr(
         ctx, coord.components[i], &robust_coord[i], error, error_size);
      if (cs != LCO_SUCCESS)
         return cs;
   }
   (*robust_lod) = packed_coord[robust_dims];
   (*robust_last_level) = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_bfe_u32(&ctx->builder, (*robust_last_level), image[3],
                            lco_constant(16), lco_constant(4)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to unpack robust image last level");
   enum lco_status ms = lco_build_robust_fetch_mask(
      ctx, robust_coord, robust_limits, robust_dims, &(*robust_lod),
      &(*robust_last_level), &(*robust_mask), error, error_size);
   if (ms != LCO_SUCCESS)
      return ms;
   /* Clamp every fetch coordinate to the descriptor bound before the
    * fetch (an unmapped texel can fault/hang the texture pipe); the
    * masked-out lanes are replaced afterwards.  v_select takes the first
    * source on a set mask lane.  The fetch consumes its coordinate tuple
    * as an aligned consecutive group, so a fresh parallelcopy
    * materializes the clamped tuple. */
   struct lco_index safe_coord[4];
   for (unsigned i = 0; i < 4; ++i)
      safe_coord[i] = lco_temp(ctx->program, LCO_REG_VGPR);
   for (unsigned i = 0; i <= robust_dims; ++i) {
      if (i == robust_dims &&
          (robust_dims >= 4 || tex->op != nir_texop_txf))
         break;
      if (!lco_build_v_select_b32(&ctx->builder, safe_coord[i],
                                  packed_coord[i], lco_constant(0),
                                  (*robust_mask)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to clamp a robust fetch coordinate");
   }
   for (unsigned i = robust_dims; i < 4; ++i)
      safe_coord[i] = packed_coord[i];
   struct lco_index tuple[4];
   for (unsigned i = 0; i < 4; ++i)
      tuple[i] = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_p_parallelcopy4(&ctx->builder, tuple[0], tuple[1],
                                  tuple[2], tuple[3], safe_coord[0],
                                  safe_coord[1], safe_coord[2],
                                  safe_coord[3]))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to materialize robust fetch coords");
   for (unsigned i = 0; i < 4; ++i)
      packed_coord[i] = tuple[i];
   return LCO_SUCCESS;
}

/* Apply the robustImageAccess clamp result to the fetched registers: the
 * mask selects the in-bounds transfer and the zero fill otherwise. */
static enum lco_status
lco_tex_apply_robust(struct lco_isel_context *ctx, nir_tex_instr *tex,
                     const struct lco_index image[8],
                     struct lco_index result_regs[4],
                     const struct lco_index robust_limits[4],
                     const struct lco_index robust_coord[4],
                     struct lco_index robust_lod,
                     struct lco_index robust_last_level,
                     struct lco_index robust_mask, unsigned robust_dims,
                     char *error, size_t error_size)
{
   /* Fill out-of-bounds lanes with the missing-channel value (0,0,0,1) for
    * R/RG/RGB formats.  The fetch above clobbers the predicate registers, so
    * the in-bounds mask is regenerated here. */
   enum lco_status ms = lco_build_robust_fetch_mask(
      ctx, robust_coord, robust_limits, robust_dims, &robust_lod,
      &robust_last_level, &robust_mask, error, error_size);
   if (ms != LCO_SUCCESS)
      return ms;
   const struct lco_index zero = lco_constant(0);
   const struct lco_index one =
      tex->dest_type == nir_type_float32
         ? lco_constant(0x3f800000) : lco_constant(1);
   /* Robustness2: out-of-bounds fetch fills missing channels, so formats
    * with an alpha component return all-zero while R/RG/RGB formats keep
    * the implicit alpha of one.  The image descriptor data-format field
    * (word 1, bits 20..25) carries the runtime format; alpha formats are
    * RGB10A2(9), RGBA8(10), RGBA16(12) and RGBA32(14).  The scalar
    * compare/SCC route keeps the lane-mask register file free for the
    * fill masks. */
   struct lco_index df = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_bfe_u32(&ctx->builder, df, image[1],
                            lco_constant(20), lco_constant(6)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to unpack robust image format");
   /* The scalar compare writes the SCC and its select sources must be
    * hoisted SGPR values BEFORE the compare: inlined constants can read a
    * stale SCC across a chain of back-to-back compares. */
   struct lco_index one_s = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index zero_s = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_mov_imm_b32(&ctx->builder, one_s,
                                lco_constant(UINT32_MAX)) ||
          !lco_build_s_mov_imm_b32(&ctx->builder, zero_s,
                                   lco_constant(0)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to materialize robust format constants");
   static const uint32_t alpha_codes[4] = {9, 10, 12, 14};
   struct lco_index has_a[4];
   for (unsigned f = 0; f < 4; ++f) {
      struct lco_index cmp = lco_temp(ctx->program, LCO_REG_SCC);
      if (!lco_build_s_cmp_imm_eq_u32(&ctx->builder, cmp, df,
                                      lco_constant(alpha_codes[f])))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to detect a robust image format");
      has_a[f] = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_select_b32(&ctx->builder, has_a[f], one_s, zero_s,
                                  lco_scc()))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to detect a robust image format");
   }
   struct lco_index has_a01 = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index has_a012 = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index has_a_all = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_or_b32(&ctx->builder, has_a01, has_a[0], has_a[1]) ||
          !lco_build_s_or_b32(&ctx->builder, has_a012, has_a01, has_a[2]) ||
          !lco_build_s_or_b32(&ctx->builder, has_a_all, has_a012, has_a[3]))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to combine a robust image format");
   /* Zero-sized descriptors are the null-image pack: every fill must be
    * exactly zero, not the implicit-alpha one used for real R-format
    * images. */
   struct lco_index raw_w0 = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index null_cmp = lco_temp(ctx->program, LCO_REG_SCC);
   struct lco_index is_null = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index has_a_all2 = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_bfe_u32(&ctx->builder, raw_w0, image[2],
                            lco_constant(0), lco_constant(14)) ||
          !lco_build_s_cmp_imm_eq_u32(&ctx->builder, null_cmp, raw_w0,
                                      lco_constant(0)) ||
          !lco_build_s_select_b32(&ctx->builder, is_null, one_s, zero_s,
                                  lco_scc()) ||
          !lco_build_s_or_b32(&ctx->builder, has_a_all2, has_a_all,
                              is_null))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to null-test a robust image format");
   has_a_all = has_a_all2;
   struct lco_index has_alpha_mask = lco_temp(ctx->program,
                                               LCO_REG_LANE_MASK);
   if (!lco_build_v_cmp_lg_i32(&ctx->builder, has_alpha_mask, has_a_all,
                               lco_constant(0)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to normalize a robust image format");
   struct lco_index alpha_fill = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_select_b32(&ctx->builder, alpha_fill, zero, one,
                               has_alpha_mask))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to select a robust image alpha fill");
   for (unsigned i = 0; i < 4; ++i) {
      struct lco_index selected = lco_temp(ctx->program, LCO_REG_VGPR);
      const struct lco_index fill = i == 3 ? alpha_fill : zero;
      if (!lco_build_v_select_b32(&ctx->builder, selected,
                                  result_regs[i], fill, robust_mask))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to zero-fill a robust image fetch");
      result_regs[i] = selected;
   }
   return LCO_SUCCESS;
}

/* Analyse the texture coordinate and the texture/sampler descriptor
 * handles: level presence for a size query, and constant-or-uniform handle
 * validation.  The analysed values come back through the out parameters. */
static enum lco_status
lco_tex_prepare_descriptors(struct lco_isel_context *ctx, nir_tex_instr *tex,
                            const struct lco_tex_info ti,
                            struct lco_isel_value *out_coord,
                            struct lco_isel_value *out_texture_handle,
                            struct lco_isel_value *out_sampler_handle,
                            bool *out_indirect, char *error,
                            size_t error_size)
{
if (ti.texture_size) {
   const int lod_index = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   const bool level_free =
      tex->sampler_dim == GLSL_SAMPLER_DIM_RECT ||
      tex->sampler_dim == GLSL_SAMPLER_DIM_BUF;
   if (lod_index < 0 && !level_free) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "texture size requires an explicit level");
   }
}

const bool indirect_descriptors =
   ctx->options && ctx->options->frontend.vulkan_descriptor_handles_are_indirect;
struct lco_isel_value coord = {0}, texture_handle, sampler_handle;
if ((!ti.texture_size &&
     tex->op != nir_texop_query_levels &&
     tex->op != nir_texop_texture_samples &&
     (ti.coord_index < 0 ||
      !lco_get_ssa(ctx, tex->src[ti.coord_index].src.ssa, &coord) ||
      coord.num_components != tex->coord_components ||
      coord.bit_size != 32)) ||
    !lco_get_ssa(ctx, tex->src[ti.texture_index].src.ssa,
                 &texture_handle) ||
    texture_handle.num_components != 1 ||
    texture_handle.bit_size != 32 ||
    (!lco_is_plain_constant(texture_handle.components[0]) &&
     !lco_is_sgpr_value(texture_handle.components[0])) ||
    (!indirect_descriptors &&
     lco_is_plain_constant(texture_handle.components[0]) &&
     texture_handle.components[0].value > 0xfffff)) {
   return lco_isel_error(
      error, error_size, LCO_ERROR_UNSUPPORTED,
      "texture descriptor handles must be constant or uniform byte offsets");
}
if (ti.sampler_index >= 0) {
   if (!lco_get_ssa(ctx, tex->src[ti.sampler_index].src.ssa,
                    &sampler_handle) ||
       sampler_handle.num_components != 1 ||
       sampler_handle.bit_size != 32 ||
       (!lco_is_plain_constant(sampler_handle.components[0]) &&
        !lco_is_sgpr_value(sampler_handle.components[0])) ||
       (!indirect_descriptors &&
        lco_is_plain_constant(sampler_handle.components[0]) &&
        sampler_handle.components[0].value > 0xfffff - 0x30)) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "texture sampler handles must be constant or uniform byte offsets");
   }
}
   *out_coord = coord;
   *out_texture_handle = texture_handle;
   *out_sampler_handle = sampler_handle;
   *out_indirect = indirect_descriptors;
   return LCO_SUCCESS;
}

/* Emit the texture access and define its SSA value: the emit call, the
 * integer-gather repair, the robust clamp application, the unnormalized
 * flags, the trailing check and the result assembly. */
static enum lco_status
lco_tex_emit_and_define(struct lco_isel_context *ctx, nir_tex_instr *tex,
                        const struct lco_tex_info ti,
                        struct lco_index image[8],
                        struct lco_index sampler[4],
                        struct lco_index packed_coord[10],
                        bool have_sampler, bool robust_fetch,
                        const struct lco_index robust_limits[4],
                        const struct lco_index robust_coord[4],
                        struct lco_index robust_lod,
                        struct lco_index robust_last_level,
                        struct lco_index robust_mask, unsigned robust_dims,
                        char *error, size_t error_size)
{
struct lco_index result_regs[4];
for (unsigned i = 0; i < ARRAY_SIZE(result_regs); ++i)
   result_regs[i] = lco_temp(ctx->program, LCO_REG_VGPR);
struct lco_instr *built;
enum lco_status emit_status = lco_tex_emit_access(
   ctx, tex, &ti, image, sampler, packed_coord, result_regs, have_sampler,
   &built, error, error_size);
if (emit_status != LCO_SUCCESS)
   return emit_status;
if (ti.native_gather &&
    (tex->dest_type == nir_type_uint32 ||
     tex->dest_type == nir_type_int32) && built) {
   enum lco_status gather_status = lco_tex_repair_integer_gather(
      ctx, tex, image, result_regs, error, error_size);
   if (gather_status != LCO_SUCCESS)
      return gather_status;
}
if (robust_fetch && built) {
   enum lco_status robust_status =
      lco_tex_apply_robust(ctx, tex, image, result_regs, robust_limits,
                           robust_coord, robust_lod, robust_last_level,
                           robust_mask, robust_dims, error, error_size);
   if (robust_status != LCO_SUCCESS)
      return robust_status;
}
if (built && (ti.texture_fetch || ti.texture_fetch_ms ||
              tex->sampler_dim == GLSL_SAMPLER_DIM_RECT))
   built->unnormalized_coords = true;
if (built && (ti.shadow_sample || ti.shadow_explicit_sample ||
              ti.shadow_gradient || ti.shadow_array_gradient ||
              ti.shadow_bias_sample || ti.shadow_bias_offset_sample ||
              ti.shadow_array_sample)) {
   /* Shadow compares are scalar semantically, but the non-array carriers keep
    * the full result mask: the plain implicit compare on 1D/2D/RECT shadow
    * returns an unusable value with dmask:0001, so it joins the gradient and
    * bias forms on dmask:1111; array carriers use channel zero. */
   built->dmask = (ti.shadow_sample || ti.shadow_gradient ||
                   ti.shadow_bias_sample) &&
                     !tex->is_array ? 0xf : 1;
}
if (!built) {
   return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                         "failed to build texture access");
}
struct lco_isel_value result = {
   .num_components = tex->def.num_components,
   .bit_size = 32,
   .contiguity = tex->def.num_components == 1 ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED,
};
for (unsigned i = 0; i < result.num_components; ++i)
   result.components[i] = result_regs[i];
if (!lco_set_ssa(ctx, &tex->def, result))
   return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                         "invalid texture sample SSA definition");

ctx->program->uses_texture = true;
   return LCO_SUCCESS;
}

static enum lco_status
lco_tex_load_view_metadata(struct lco_isel_context *ctx, struct lco_index texture,
                           struct lco_index words[4], char *error, size_t error_size)
{
   struct lco_index base[2], offset;
   enum lco_status status = lco_resolve_vulkan_descriptor_address(
      ctx, texture, LCO_ABI_VK_IMAGE_METADATA_OFFSET, base, &offset, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   for (unsigned i = 0; i < 4; i++)
      words[i] = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_load_s_flat_w4(&ctx->builder, words[0], words[1], words[2], words[3],
                                 base[0], base[1], offset))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to load sampled view metadata");
   return LCO_SUCCESS;
}

/* Pair the selected sampler with the array view's mip range. The image
 * descriptor needs the complete mip chain for cross-layer addressing. */
static enum lco_status
lco_tex_array_sampler(struct lco_isel_context *ctx, struct lco_index texture,
                      struct lco_index sampler[4], char *error, size_t error_size)
{
   struct lco_index metadata[4];
   enum lco_status status = lco_tex_load_view_metadata(ctx, texture, metadata, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   struct lco_builder *b = &ctx->builder;
   struct lco_index min = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index max = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index view_max = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index min_clamped = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index max_clamped = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index high = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index bounds = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index filter = lco_temp(ctx->program, LCO_REG_SGPR);
   /* The ICD leaves the performance hints above the two LOD fields zero. */
   if (!lco_build_s_bfe_u32(b, min, sampler[1], lco_constant(0), lco_constant(12)) ||
       !lco_build_s_bfe_u32(b, max, sampler[1], lco_constant(12), lco_constant(12)) ||
       !lco_build_s_bfe_u32(b, view_max, metadata[1], lco_constant(0), lco_constant(12)) ||
       !lco_build_s_min_u32(b, min_clamped, min, view_max) ||
       !lco_build_s_min_u32(b, max_clamped, max, view_max) ||
       !lco_build_s_sll_b32(b, high, max_clamped, lco_constant(12)) ||
       !lco_build_s_or_b32(b, bounds, min_clamped, high) ||
       !lco_build_s_and_b32(b, filter, sampler[2], metadata[3]))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to apply the sampled array view mip range");
   sampler[1] = bounds;
   sampler[2] = filter;
   return LCO_SUCCESS;
}

static bool
lco_tex_same_descriptor(const struct lco_index *a, const struct lco_index *b,
                        unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      if (a[i].kind != b[i].kind || a[i].reg_class != b[i].reg_class ||
          a[i].value != b[i].value || a[i].modifiers != b[i].modifiers)
         return false;
   }
   return true;
}

enum lco_status
lco_select_texture(struct lco_isel_context *ctx, nir_tex_instr *tex,
                   char *error, size_t error_size)
{
   const bool image_query = tex->op == nir_texop_descriptor_amd;
   if (image_query || tex->op == nir_texop_sampler_descriptor_amd) {
      const int index = nir_tex_instr_src_index(
         tex, image_query ? nir_tex_src_texture_handle : nir_tex_src_sampler_handle);
      struct lco_isel_value handle;
      if (index < 0 || !lco_get_ssa(ctx, tex->src[index].src.ssa, &handle) ||
          handle.num_components != 1 || handle.bit_size != 32 ||
          !(lco_is_plain_constant(handle.components[0]) ||
            lco_is_sgpr_value(handle.components[0])))
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "descriptor query requires a uniform handle");
      struct lco_isel_value words = {
         .num_components = image_query ? 8 : 4, .bit_size = 32,
      };
      enum lco_status status = image_query ?
         lco_tex_load_image(ctx, handle.components[0], words.components, error, error_size) :
         tex->backend_flags & LCO_TEX_BACKEND_SAMPLER_METADATA ?
         lco_tex_load_view_metadata(ctx, handle.components[0], words.components, error, error_size) :
         lco_tex_load_sampler(ctx, handle.components[0], words.components, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      if (!lco_set_ssa(ctx, &tex->def, words))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid descriptor query result");
      ctx->program->uses_texture = true;
      return LCO_SUCCESS;
   }

   const struct lco_tex_info ti = lco_tex_analyze(tex);
   /* Vertex, fragment, geometry and compute sampling share one sequence: the
    * image and sampler descriptors come from the stage's resource root SGPR
    * pair, which the driver populates for every stage from the same descriptor
    * pointer records, and the sampler and mip-load ISA forms are stage-agnostic.
    * Compute's root is the kernarg pointer at the same SGPR pair
    * (LCO_ABI_CS_KERNARG_SGPR_LO == LCO_ABI_FS_RESOURCE_ROOT_LO == 6), and
    * cs_build_descriptor_root stages the same 16-byte-stride set pointer table
    * and 64-byte slots, so the handles resolve identically. */
   enum lco_status validation =
      lco_tex_validate(ctx, tex, &ti, error, error_size);
   if (validation != LCO_SUCCESS)
      return validation;
   uint32_t packed_texture_offset = 0;
   struct lco_index packed_texture_offset_src = lco_constant(0);
   enum lco_status offset_status =
      lco_tex_pack_offset(ctx, tex, &ti, &packed_texture_offset,
                          &packed_texture_offset_src, error, error_size);
   if (offset_status != LCO_SUCCESS)
      return offset_status;
   struct lco_isel_value coord = {0}, texture_handle, sampler_handle;
   bool indirect_descriptors = false;
   enum lco_status descriptor_status =
      lco_tex_prepare_descriptors(ctx, tex, ti, &coord, &texture_handle,
                                  &sampler_handle, &indirect_descriptors,
                                  error, error_size);
   if (descriptor_status != LCO_SUCCESS)
      return descriptor_status;

   if (ti.buffer_fetch)
      return lco_tex_select_buffer_fetch(ctx, tex, coord, texture_handle,
                                         error, error_size);


   /* The widest carrier is the 3D gradient+offset samp_d_o tuple:
    * {offset, ddx.xyz, ddy.xyz, coord.xyz} = ten VGPRs. */
   struct lco_index packed_coord[10] = {0};
   if (!ti.texture_size && tex->op != nir_texop_query_levels &&
       tex->op != nir_texop_texture_samples) {
      enum lco_status coord_status =
         lco_tex_build_coordinates(ctx, tex, &ti, &coord,
                                   packed_texture_offset_src, packed_coord,
                                   error, error_size);
      if (coord_status != LCO_SUCCESS)
         return coord_status;
   }

   struct lco_index image[8];
   const struct lco_index texture_value = texture_handle.components[0];
   if (tex->op == nir_texop_query_levels && indirect_descriptors) {
      struct lco_index words[4];
      enum lco_status status = lco_tex_load_view_metadata(ctx, texture_value, words, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      struct lco_isel_value result = {
         .num_components = 1, .bit_size = 32, .components = {words[0]},
      };
      if (!lco_set_ssa(ctx, &tex->def, result))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid view level count result");
      ctx->program->uses_texture = true;
      return LCO_SUCCESS;
   }
   const bool prefetched = tex->backend_flags & LCO_TEX_BACKEND_PREFETCHED_DESCRIPTORS;
   if (prefetched) {
      nir_def *def = nir_get_tex_src(tex, nir_tex_src_backend2);
      struct lco_isel_value words;
      if (!def || !lco_get_ssa(ctx, def, &words) ||
          words.num_components != ARRAY_SIZE(image) || words.bit_size != 32)
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid prefetched image descriptor");
      memcpy(image, words.components, sizeof(image));
   } else {
      enum lco_status status = lco_tex_load_image(
         ctx, texture_value, image, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }

   if (tex->op == nir_texop_texture_samples)
      return lco_tex_select_samples(ctx, tex, image, error, error_size);
   if (tex->op == nir_texop_query_levels)
      return lco_tex_query_levels(ctx, tex, image, error, error_size);
   if (ti.texture_size)
      return lco_tex_texture_size(ctx, tex, &ti, image, error, error_size);

   struct lco_index sampler[4] = {0};
   const bool have_sampler = ti.sampler_index >= 0;
   if (have_sampler) {
      if (prefetched) {
         nir_def *def = nir_get_tex_src(tex, nir_tex_src_backend1);
         struct lco_isel_value words;
         if (!def || !lco_get_ssa(ctx, def, &words) ||
             words.num_components != ARRAY_SIZE(sampler) || words.bit_size != 32)
            return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                                  "invalid prefetched sampler descriptor");
         memcpy(sampler, words.components, sizeof(sampler));
      } else {
         enum lco_status status = lco_tex_load_sampler(
            ctx, sampler_handle.components[0], sampler, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }

      /* Combined Vulkan slots already carry the format-specific border
       * index. A separate sampler can be paired with different formats.
       * Its descriptor carries the color group in bits 10..11, with the
       * low ten bits reserved for the paired image's format fields. */
      const struct lco_index sampler_value = sampler_handle.components[0];
      const bool same_slot = lco_is_plain_constant(texture_value) &&
                             lco_is_plain_constant(sampler_value) &&
                             texture_value.value == sampler_value.value;
      const bool vk_graphics = indirect_descriptors && ctx->program->stage != MESA_SHADER_COMPUTE;
      const bool array_sampler = indirect_descriptors && tex->is_array &&
         (tex->sampler_dim == GLSL_SAMPLER_DIM_1D || tex->sampler_dim == GLSL_SAMPLER_DIM_2D);
      const bool linear_slice = tex->backend_flags & LCO_TEX_BACKEND_LINEAR_SLICE;
      const bool point_tap = tex->backend_flags & LCO_TEX_BACKEND_POINT_TAP;
      const bool bias_applied = tex->backend_flags & LCO_TEX_BACKEND_BIAS_APPLIED;
      const uint32_t sampler_flags =
         tex->backend_flags & (LCO_TEX_BACKEND_LINEAR_SLICE |
                               LCO_TEX_BACKEND_POINT_TAP |
                               LCO_TEX_BACKEND_BIAS_APPLIED);
      /* The loaded words identify the descriptor instances, including
       * prefetched descriptors. The view handle also identifies its metadata. */
      const bool cache_array = array_sampler && lco_is_plain_constant(texture_value);
      struct lco_index raw_sampler[4];
      if (cache_array) {
         if (ctx->array_sampler_block == ctx->builder.block &&
             ctx->array_sampler_view == texture_value.value &&
             ctx->array_sampler_flags == sampler_flags &&
             ctx->array_sampler_same_slot == same_slot &&
             lco_tex_same_descriptor(ctx->array_sampler_image, image, ARRAY_SIZE(image)) &&
             lco_tex_same_descriptor(ctx->array_sampler_input, sampler, ARRAY_SIZE(sampler))) {
            memcpy(sampler, ctx->array_sampler_result, sizeof(sampler));
            goto sampler_ready;
         }
         memcpy(raw_sampler, sampler, sizeof(sampler));
      }
      if (array_sampler && !linear_slice && !point_tap) {
         enum lco_status sampler_status =
            lco_tex_array_sampler(ctx, texture_value, sampler, error, error_size);
         if (sampler_status != LCO_SUCCESS)
            return sampler_status;
      }
      if (vk_graphics && !same_slot) {
         struct lco_index format = lco_temp(ctx->program, LCO_REG_SGPR);
         struct lco_index color = lco_temp(ctx->program, LCO_REG_SGPR);
         struct lco_index opaque = lco_temp(ctx->program, LCO_REG_SCC);
         struct lco_index format_bits = lco_temp(ctx->program, LCO_REG_SGPR);
         struct lco_index word = lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_build_s_bfe_u32(&ctx->builder, format, image[1],
                                   lco_constant(20), lco_constant(10)) ||
             !lco_build_s_bfe_u32(&ctx->builder, color, sampler[3],
                                   lco_constant(10), lco_constant(2)) ||
             !lco_build_s_cmp_imm_ne_u32(&ctx->builder, opaque, color,
                                          lco_constant(0)) ||
             !lco_build_s_select_b32(&ctx->builder, format_bits, format,
                                      lco_constant(0), lco_scc()) ||
             !lco_build_s_or_b32(&ctx->builder, word, sampler[3], format_bits))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to resolve the sampler border format");
         sampler[3] = word;
      }
      if (linear_slice || point_tap) {
         /* The shader chose an integer mip and mixes slices and levels.
          * Keep the address modes and border color from the sampler. */
         struct lco_builder *b = &ctx->builder;
         struct lco_index bounds = lco_temp(ctx->program, LCO_REG_SGPR);
         struct lco_index filters = lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_build_s_mov_imm_b32(b, bounds, lco_constant(0xfff000)) ||
             !lco_build_s_mov_imm_b32(b, filters, lco_constant(point_tap ? (1u << 26) : (1u << 20) | (1u << 22) | (1u << 26))))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to select a linear slice at one mip");
         sampler[1] = bounds;
         sampler[2] = filters;
      }
      if (bias_applied) {
         struct lco_index filters = lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_build_s_and_imm_b32(&ctx->builder, filters, sampler[2],
                                      lco_constant(~0x3fffu)))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to clear the sampler LOD bias");
         sampler[2] = filters;
      }
      if (array_sampler || linear_slice || point_tap || bias_applied || (vk_graphics && !same_slot)) {
         struct lco_index group[4];
         for (unsigned i = 0; i < ARRAY_SIZE(group); i++)
            group[i] = lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_build_p_parallelcopy_s4(&ctx->builder, group[0], group[1], group[2],
                                          group[3], sampler[0], sampler[1], sampler[2],
                                          sampler[3]))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to group the sampled view's sampler descriptor");
         memcpy(sampler, group, sizeof(group));
      }
      if (cache_array) {
         ctx->array_sampler_block = ctx->builder.block;
         ctx->array_sampler_view = texture_value.value;
         ctx->array_sampler_flags = sampler_flags;
         ctx->array_sampler_same_slot = same_slot;
         memcpy(ctx->array_sampler_image, image, sizeof(image));
         memcpy(ctx->array_sampler_input, raw_sampler, sizeof(raw_sampler));
         memcpy(ctx->array_sampler_result, sampler, sizeof(sampler));
      }
   }

sampler_ready:
   /* Every integer texel fetch needs the clamp: the address unit wraps a
    * negative coordinate as a 28-bit unsigned byte offset regardless of the
    * sampler dimension or array-ness, so 1D, 2D, RECT and 3D (array or not) all
    * take it, one max+min pair per *spatial* coordinate.  The layer slot is
    * still left alone: it is not one of the leading spatial coordinates, and
    * clamping it needs the carrier-specific slot mapping plus image[5]'s
    * base/last layer.  Buffer fetches have no width/height. */
   if (ti.texture_fetch && !ti.texture_fetch_ms) {
      enum lco_status clamp_status =
         lco_tex_clamp_fetch_coords(ctx, tex, image, packed_coord, error,
                                    error_size);
      if (clamp_status != LCO_SUCCESS)
         return clamp_status;
   }

   /* Array sampling carries the layer as a trailing coordinate slot, and
    * Vulkan selects the layer as floor(layer + 0.5).  The LG200
    * unit reads the float layer as floor and returns (0,0,0,1) for a negative
    * or past-last layer, so bias the coordinate by +0.5 and clamp to
    * [0, last_array] (descriptor word 5, bits 13..25): floor(clamp(...)) then
    * equals clamp(round(layer)) with the last layer reachable.
    *
    * A leading offset, bias or derivative pair shifts the layer slot: n
    * spatial coordinates put the plain layer at slot n, one prefix slot later
    * with offset or bias, two with offset+bias, and at 3n / 3n+1 / 3n+2 for
    * the gradient forms, where the two derivative vectors lead.  The flags
    * below select the carrier and derive the slot the repack fills. */
   const bool cube_array_layer =
      ti.array_sample && tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   const bool offset_array_layer =
      lco_flag_value(LCO_FLAG_NO_ROUND_OFFSET_LAYER) == NULL &&
      ti.offset_index >= 0 && ti.array_sample &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_2D) &&
      ti.expected_coords >= 1 && ti.expected_coords <= 2;
   const bool gradient_array_layer =
      lco_flag_value(LCO_FLAG_NO_ROUND_OFFSET_LAYER) == NULL &&
      ti.explicit_gradient && tex->is_array && !tex->is_shadow &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_2D) &&
      ti.expected_coords >= 1 && ti.expected_coords <= 2;
   const bool gradient_offset_array_layer =
      lco_flag_value(LCO_FLAG_NO_ROUND_OFFSET_LAYER) == NULL &&
      ti.explicit_gradient && ti.offset_index >= 0 && tex->is_array &&
      !tex->is_shadow &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_2D) &&
      ti.expected_coords >= 1 && ti.expected_coords <= 2;
   const bool lod_offset_array_layer =
      lco_flag_value(LCO_FLAG_NO_ROUND_OFFSET_LAYER) == NULL &&
      ti.explicit_sample && ti.offset_index >= 0 && ti.is_array &&
      ((tex->sampler_dim == GLSL_SAMPLER_DIM_1D && ti.expected_coords == 1) ||
       (tex->sampler_dim == GLSL_SAMPLER_DIM_2D && ti.expected_coords == 2));
   /* A shadow gradient+offset array sample interleaves the compare after the
    * packed offset, so the layer sits at 3 * expected_coords + 2.  Only the 2D
    * form {offset, compare, ddx.xy, ddy.xy, x, y, layer} is established; the
    * six-slot 1D layout is not. */
   const bool shadow_gradient_offset_array_layer =
      lco_flag_value(LCO_FLAG_NO_ROUND_OFFSET_LAYER) == NULL &&
      ti.any_gradient && ti.offset_index >= 0 && tex->is_array &&
      tex->is_shadow && tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
      ti.expected_coords == 2;
   const bool bias_offset_array_layer =
      lco_flag_value(LCO_FLAG_NO_ROUND_OFFSET_LAYER) == NULL &&
      ti.bias_offset_sample && ti.is_array &&
      ((tex->sampler_dim == GLSL_SAMPLER_DIM_1D && ti.expected_coords == 1) ||
       (tex->sampler_dim == GLSL_SAMPLER_DIM_2D && ti.expected_coords == 2));
   const bool bias_array_layer =
      lco_flag_value(LCO_FLAG_NO_ROUND_OFFSET_LAYER) == NULL &&
      ti.bias_sample && ti.is_array &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_2D) &&
      ti.expected_coords >= 1 && ti.expected_coords <= 2;
   const bool lod_array_layer =
      lco_flag_value(LCO_FLAG_NO_ROUND_OFFSET_LAYER) == NULL &&
      ti.explicit_sample && ti.is_array && !tex->is_shadow &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
       (tex->sampler_dim == GLSL_SAMPLER_DIM_1D && indirect_descriptors)) && ti.offset_index < 0;
   const unsigned layer_slot =
      shadow_gradient_offset_array_layer
         ? 3u * ti.expected_coords + 2
      : gradient_offset_array_layer
         ? 3u * ti.expected_coords + 1
      : lod_array_layer
         ? ti.expected_coords
      : gradient_array_layer
         ? 3u * ti.expected_coords
      : bias_offset_array_layer
         ? ti.expected_coords + 2
      : offset_array_layer || bias_array_layer || lod_offset_array_layer
         ? ti.expected_coords + 1
      : (ti.shadow_array_sample && tex->sampler_dim == GLSL_SAMPLER_DIM_2D) ||
            cube_array_layer
         ? 3
      : ti.array_sample && tex->sampler_dim == GLSL_SAMPLER_DIM_1D ? 1
                                                                   : 2;
   if ((ti.array_sample || ti.shadow_array_sample || bias_array_layer ||
        lod_array_layer ||
        gradient_array_layer || gradient_offset_array_layer ||
        lod_offset_array_layer || bias_offset_array_layer ||
        shadow_gradient_offset_array_layer) &&
       !ti.native_gather &&
       !ti.shadow_sample && !ti.shadow_explicit_sample && !ti.texture_fetch &&
       !ti.texture_fetch_ms &&
       (!ti.any_gradient || gradient_array_layer ||
        gradient_offset_array_layer ||
        shadow_gradient_offset_array_layer) &&
       (ti.offset_index < 0 || offset_array_layer ||
        gradient_offset_array_layer || lod_offset_array_layer ||
        bias_offset_array_layer ||
        shadow_gradient_offset_array_layer)) {
      enum lco_status layer_status =
         lco_tex_pack_array_layer(ctx, ti, image, layer_slot,
                                  gradient_array_layer,
                                  gradient_offset_array_layer,
                                  lod_offset_array_layer,
                                  lod_array_layer,
                                  bias_offset_array_layer,
                                  shadow_gradient_offset_array_layer,
                                  packed_coord, error, error_size);
      if (layer_status != LCO_SUCCESS)
         return layer_status;
   }

   /* Vulkan robustImageAccess2 (debug: LOONGVK_ROBUST_IMG): texel-fetch lanes
    * outside the descriptor bounds must return the missing-channel value
    * (0,0,0,1) instead of an out-of-range texel read.  The LG200 texture unit
    * performs no robust fill (an out-of-bounds read returns -nan), so mask the
    * lane range,
    * clamp the coordinate to descriptor bounds before the fetch (an unmapped
    * texel access can fault/hang the texture pipe), and replace the fetch
    * result for masked-out lanes.  The fetch consumes its coordinate tuple as
    * an aligned consecutive group, so a fresh parallelcopy materializes the
    * clamped tuple. */
   const bool robust_fetch =
      ti.texture_fetch && !ti.texture_fetch_ms && ti.offset_index < 0 &&
      tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE &&
      tex->sampler_dim != GLSL_SAMPLER_DIM_RECT &&
      tex->sampler_dim != GLSL_SAMPLER_DIM_MS &&
      ((ctx->options && ctx->options->pipeline.robust_image_access) ||
       lco_flag_value(LCO_FLAG_ROBUST_IMG) != NULL);
   const bool robust_array = tex->is_array && !tex->is_shadow;
   const unsigned robust_spatial =
      tex->sampler_dim == GLSL_SAMPLER_DIM_1D
         ? 1
         : tex->sampler_dim == GLSL_SAMPLER_DIM_3D ? 3 : 2;
   /* Arrays carry the layer after the spatial coordinates (2D array:
    * {x, y, layer}); the layer bound replaces the depth/height clamp at
    * the last mask slot. */
   const unsigned robust_dims = robust_spatial + (robust_array ? 1 : 0);
   struct lco_index robust_limits[4] = {0};
   struct lco_index robust_coord[4] = {0};
   struct lco_index robust_lod = {0};
   struct lco_index robust_last_level = {0};
   struct lco_index robust_mask = {0};
   if (robust_fetch) {
      enum lco_status robust_status =
         lco_tex_build_robust_state(ctx, tex, image, coord, packed_coord,
                                    robust_array, robust_spatial, robust_dims,
                                    robust_limits, robust_coord, &robust_lod,
                                    &robust_last_level, &robust_mask, error,
                                    error_size);
      if (robust_status != LCO_SUCCESS)
         return robust_status;
   }
   return lco_tex_emit_and_define(
      ctx, tex, ti, image, sampler, packed_coord, have_sampler, robust_fetch,
      robust_limits, robust_coord, robust_lod, robust_last_level, robust_mask,
      robust_dims, error, error_size);
}

