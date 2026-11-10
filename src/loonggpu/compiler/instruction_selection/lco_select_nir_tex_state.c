/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_select_tex.h"
#include "lco_flags.h"
#include "lco_gather.h"

/* The fail-closed checks every texture op runs before any instruction is
 * emitted.  They only read the analysed texture info, so they are one
 * helper instead of the first 150 lines of lco_select_texture(). */
enum lco_status
lco_tex_validate(const struct lco_isel_context *ctx,
                 const nir_tex_instr *tex,
                 const struct lco_tex_info *ti, char *error,
                 size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_FRAGMENT &&
       ctx->program->stage != MESA_SHADER_VERTEX &&
       ctx->program->stage != MESA_SHADER_GEOMETRY &&
       ctx->program->stage != MESA_SHADER_COMPUTE) {
      return lco_isel_errorf(error, error_size, LCO_ERROR_UNSUPPORTED,
                             "texture stage %s is not supported",
                             mesa_shader_stage_name(ctx->program->stage));
   }
   /* Explicit fetches and size queries only read the surviving lanes.
    * Implicit derivatives also need neighbors which terminate removed. */
   if (ctx->has_terminate && nir_tex_instr_has_implicit_derivative(tex)) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "implicit texture derivatives after terminate require helper lanes");
   }
   if (tex->is_sparse) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "sparse texture access is not supported");
   }
   if (tex->op == nir_texop_txf_ms && tex->sampler_dim != GLSL_SAMPLER_DIM_MS)
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "multisample texel fetch only supports the reviewed 2D tuples");
   if (tex->def.bit_size != 32 ||
       (tex->dest_type != nir_type_float32 &&
        tex->dest_type != nir_type_int32 &&
        tex->dest_type != nir_type_uint32)) {
      return lco_isel_errorf(error, error_size, LCO_ERROR_UNSUPPORTED,
                             "texture requires a 32-bit result, got %d",
                             tex->dest_type);
   }
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_BUF &&
       tex->sampler_dim != GLSL_SAMPLER_DIM_1D &&
       tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
       tex->sampler_dim != GLSL_SAMPLER_DIM_3D &&
       tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE &&
       tex->sampler_dim != GLSL_SAMPLER_DIM_RECT &&
       tex->sampler_dim != GLSL_SAMPLER_DIM_MS) {
      return lco_isel_errorf(error, error_size, LCO_ERROR_UNSUPPORTED,
                             "texture dim %d is not supported",
                             tex->sampler_dim);
   }
   if ((!ti->texture_size && tex->op != nir_texop_query_levels &&
        tex->op != nir_texop_texture_samples &&
        ti->coord_index < 0) ||
       ti->texture_index < 0) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "texture requires coordinate and image descriptor handles");
   }
   if (tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
       tex->op != nir_texop_txf && tex->op != nir_texop_txf_ms &&
       tex->op != nir_texop_txl && tex->op != nir_texop_txd &&
       tex->op != nir_texop_tg4 &&
       tex->op != nir_texop_txs &&
       tex->op != nir_texop_query_levels &&
       tex->op != nir_texop_texture_samples) {
      return lco_isel_errorf(error, error_size, LCO_ERROR_UNSUPPORTED,
                             "texture op %d is not supported", tex->op);
   }
   if (!ti->array_sample && !ti->shadow_sample && !ti->shadow_explicit_sample &&
       !ti->shadow_bias_sample &&
       !ti->texture_fetch && !ti->texture_fetch_ms &&
       !ti->buffer_fetch && !ti->plain_sample && !ti->bias_sample &&
       !ti->bias_offset_sample && !ti->shadow_bias_offset_sample &&
       !ti->explicit_sample && !ti->explicit_gradient && !ti->shadow_gradient &&
       !ti->native_gather && !ti->shadow_array_gradient &&
       !ti->shadow_array_sample &&
       !ti->texture_size && tex->op != nir_texop_query_levels &&
       tex->op != nir_texop_texture_samples) {
      return lco_isel_errorf(error, error_size, LCO_ERROR_UNSUPPORTED,
                             "texture form is not supported (op %d, array %d, shadow %d)",
                             tex->op, tex->is_array, tex->is_shadow);
   }
   if (!ti->texture_size && tex->is_array && tex->is_shadow &&
       !ti->shadow_gather && !ti->shadow_explicit_sample &&
       !ti->shadow_array_gradient && !ti->shadow_array_sample &&
       !ti->shadow_bias_sample && !ti->shadow_bias_offset_sample) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "array shadow texture is not supported");
   }
   if ((ti->shadow_sample || ti->shadow_explicit_sample || ti->bias_sample ||
        ti->shadow_bias_sample || ti->shadow_bias_offset_sample ||
        ti->any_gradient || ti->native_gather || ti->shadow_array_sample) &&
       ti->sampler_index < 0) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "texture operation requires a sampler handle");
   }
   if (ti->shadow_sample || ti->shadow_gradient || ti->shadow_array_gradient ||
       ti->shadow_explicit_sample ||
       ti->shadow_bias_sample || ti->shadow_bias_offset_sample ||
       ti->shadow_array_sample) {
      if (tex->def.num_components != 1 && tex->def.num_components != 4) {
         return lco_isel_errorf(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "shadow texture requires a scalar or vec4 result, got %u",
            tex->def.num_components);
      }
   } else if (ti->texture_size &&
              tex->def.num_components != ti->texture_size_components) {
      return lco_isel_errorf(error, error_size, LCO_ERROR_UNSUPPORTED,
                             "texture size requires %u components, got %u",
                             ti->texture_size_components,
                             tex->def.num_components);
   } else if (!ti->texture_size &&
              tex->op != nir_texop_query_levels &&
              tex->op != nir_texop_texture_samples &&
              tex->def.num_components != 4) {
      return lco_isel_errorf(error, error_size, LCO_ERROR_UNSUPPORTED,
                             "texture requires a vec4 result, got %u",
                             tex->def.num_components);
   }
   if (!ti->texture_size &&
       tex->op != nir_texop_query_levels &&
       tex->op != nir_texop_texture_samples &&
       tex->coord_components !=
          ti->expected_coords + (tex->is_array ? 1 : 0)) {
      return lco_isel_errorf(error, error_size, LCO_ERROR_UNSUPPORTED,
                             "texture requires %u coordinates, got %u",
                             ti->expected_coords + (ti->is_array ? 1 : 0),
                             tex->coord_components);
   }
   if (tex->op == nir_texop_txf && !ti->buffer_fetch &&
       nir_tex_instr_src_index(tex, nir_tex_src_lod) < 0) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "texel fetches require an explicit level");
   }
   if (ti->buffer_fetch) {
      const int lod_index = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      if (tex->coord_components != 1 ||
          (lod_index >= 0 &&
           (!nir_src_is_const(tex->src[lod_index].src) ||
            tex->src[lod_index].src.ssa->num_components != 1 ||
            tex->src[lod_index].src.ssa->bit_size != 32 ||
            nir_src_as_uint(tex->src[lod_index].src) != 0))) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "buffer texel fetch requires one coordinate and a zero LOD");
      }
   }

return LCO_SUCCESS;
}

/* Pack the texture offset into the six-bit X/Y/Z fields the offset
 * carriers use.  It reads only the analysed texture info and writes the
 * packed constant plus the register the coordinate tuple leads with; a
 * divergent offset emits its packing sequence on ctx->builder. */
enum lco_status
lco_tex_pack_offset(struct lco_isel_context *ctx,
                    const nir_tex_instr *tex,
                    const struct lco_tex_info *ti, uint32_t *packed_out,
                    struct lco_index *src_out, char *error,
                    size_t error_size)
{
   uint32_t packed_texture_offset = 0;
   struct lco_index packed_texture_offset_src = lco_constant(0);
   if (ti->offset_index >= 0) {
      nir_src offset = tex->src[ti->offset_index].src;
      /* Offset carriers.  Plain and shadow sampling lead with the packed
       * offset: samp_o {o, x, y[, 0]} and samp_c_o {c, o, x[, 0], y}, with
       * samp_l_o, samp_c_l_o, samp_d_o and samp_c_d_o for explicit LOD and
       * gradients, the array forms appending the layer.  Any other target/op
       * combination is rejected. */
      const bool shadow_gradient_offset =
         tex->op == nir_texop_txd && tex->is_shadow;
      const bool shadow_explicit_offset =
         tex->op == nir_texop_txl && tex->is_shadow;
      const bool offset_op_ok =
         ((tex->op == nir_texop_tex || tex->op == nir_texop_txl ||
           tex->op == nir_texop_txd) &&
          !(tex->is_shadow && (tex->op == nir_texop_txl ||
                               tex->op == nir_texop_txd))) ||
         shadow_gradient_offset || shadow_explicit_offset ||
         (ti->bias_offset_sample && tex->op == nir_texop_txb) ||
         (ti->shadow_bias_offset_sample && tex->op == nir_texop_txb);
      /* Explicit-LOD and gradient offsets cover 1D/2D/RECT, the 1D/2D array
       * forms, and 3D through the packed Z field.  A plain 3D samp_o tuple is
       * not established and stays rejected. */
      const bool offset_dim_ok =
         tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
         tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
         tex->sampler_dim == GLSL_SAMPLER_DIM_RECT ||
         ((tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
           tex->sampler_dim == GLSL_SAMPLER_DIM_2D) &&
          tex->is_array &&
          (tex->op == nir_texop_txl || tex->op == nir_texop_txd ||
           (tex->op == nir_texop_txb && ti->shadow_bias_offset_sample))) ||
         (tex->sampler_dim == GLSL_SAMPLER_DIM_3D && !tex->is_array &&
          (tex->op == nir_texop_txl || tex->op == nir_texop_txd ||
           tex->op == nir_texop_tex || tex->op == nir_texop_txb));
      if ((!ti->native_gather &&
           (!offset_op_ok ||
            (!offset_dim_ok && !(tex->op == nir_texop_tex &&
                                 (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
                                  tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
                                  tex->sampler_dim == GLSL_SAMPLER_DIM_RECT) &&
                                 !tex->is_array)))) ||
          (ti->native_gather &&
           nir_tex_instr_has_explicit_tg4_offsets(tex))) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "native texture offsets require a reviewed carrier for this target");
      }
      if (!offset.ssa || offset.ssa->bit_size != 32 ||
          (offset.ssa->num_components != 2 &&
           !(offset.ssa->num_components == 1 &&
             tex->sampler_dim == GLSL_SAMPLER_DIM_1D) &&
           !(offset.ssa->num_components == 3 &&
             tex->sampler_dim == GLSL_SAMPLER_DIM_3D))) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            ti->native_gather
               ? "native gather offsets require a 32-bit ivec2"
               : "native texture offsets require a constant 32-bit offset");
      }
      const int limit = ti->native_gather ? 32 : 8;
      if (nir_src_is_const(offset)) {
         if (ti->native_gather &&
             !lco_gather_offset_source_in_range(tex, ti->offset_index)) {
            return lco_isel_error(
               error, error_size, LCO_ERROR_UNSUPPORTED,
               "native gather offsets exceed the reviewed [-32, 31] range");
         }
         const int64_t offset_x = nir_src_comp_as_int(offset, 0);
         const int64_t offset_y =
            offset.ssa->num_components >= 2
               ? nir_src_comp_as_int(offset, 1) : 0;
         const int64_t offset_z =
            offset.ssa->num_components == 3
               ? nir_src_comp_as_int(offset, 2) : 0;
         if (!ti->native_gather &&
             (offset_x < -limit || offset_x > limit - 1 ||
              offset_y < -limit || offset_y > limit - 1 ||
              offset_z < -limit || offset_z > limit - 1)) {
            return lco_isel_error(
               error, error_size, LCO_ERROR_UNSUPPORTED,
               "native texture offsets exceed the reviewed [-8, 7] range");
         }
         /* The packed offset holds signed six-bit X/Y fields in separate
          * bytes: (-2, 1) is 0x013e and (2, -2) is 0x3e02.  The 3D Z field
          * rides the next byte. */
         packed_texture_offset =
            ((uint32_t)offset_x & 0x3f) | (((uint32_t)offset_y & 0x3f) << 8) |
            (((uint32_t)offset_z & 0x3f) << 16);
         packed_texture_offset_src = lco_constant(packed_texture_offset);
      } else if (!ti->native_gather) {
         /* A divergent (per-invocation) offset is expressible: the sampling
          * instruction encodes no offset of its own - the 0x10-opcode variant
          * only marks that the coordinate tuple carries one - and the leading
          * tuple slot may come from a register.  Pack the runtime value with
          * the same six-bit signed fields as the constant path.  A runtime
          * value can only be masked, so an offset beyond the advertised
          * min/maxTexelOffset range aliases exactly as it does on the constant
          * path. */
         struct lco_isel_value offset_value;
         if (!lco_get_ssa(ctx, offset.ssa, &offset_value) ||
             offset_value.num_components < 1 ||
             offset_value.num_components > 3) {
            return lco_isel_error(
               error, error_size, LCO_ERROR_UNSUPPORTED,
               "texture offsets require a 32-bit vector of up to three lanes");
         }
         const unsigned offset_components = offset_value.num_components;
         struct lco_index packed = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_and_b32(&ctx->builder, packed,
                                  offset_value.components[0],
                                  lco_constant(0x3f))) {
            return lco_isel_error(
               error, error_size, lco_builder_failure(ctx) ,
               "failed to pack a runtime texture offset");
         }
         for (unsigned i = 1; i < offset_components; ++i) {
            /* Byte i of the packed word: mask the signed six-bit field and
             * shift it into place.  There is no v_lshl helper in the builder
             * set, so the shift is a multiply by 0x100 << (8 * (i - 1)).
             * Every instruction defines its own temporary because the program
             * validator rejects a temporary defined twice. */
            struct lco_index component = lco_temp(ctx->program, LCO_REG_VGPR);
            struct lco_index shifted = lco_temp(ctx->program, LCO_REG_VGPR);
            struct lco_index merged = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_and_b32(&ctx->builder, component,
                                     offset_value.components[i],
                                     lco_constant(0x3f)) ||
                /* Neither source of v_mul_u32 takes a constant ("not a VOP
                 * selector") and v_mov_b32 rejects the literal, so use the
                 * immediate form v_mul24_imm_u32; the product fits 24 bits
                 * (component is masked to six bits and the multiplier is at
                 * most 0x10000, so at most 63 * 65536). */
                !lco_build_v_mul24_imm_u32(&ctx->builder, shifted, component,
                                           lco_constant(0x100u << (8 * (i - 1)))) ||
                !lco_build_v_or_b32(&ctx->builder, merged, packed,
                                    shifted)) {
               return lco_isel_error(
                  error, error_size, lco_builder_failure(ctx) ,
                  "failed to pack a runtime texture offset");
            }
            packed = merged;
         }
         packed_texture_offset_src = packed;
      } else {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "native gather offsets require a constant 32-bit ivec2");
      }
   }
   *packed_out = packed_texture_offset;
   *src_out = packed_texture_offset_src;
   return LCO_SUCCESS;
}

/* nir_texop_query_levels: the level count is the descriptor mip span with
 * the robustness2 null-image correction. */
enum lco_status
lco_tex_query_levels(struct lco_isel_context *ctx, nir_tex_instr *tex,
                     const struct lco_index image[8], char *error,
                     size_t error_size)
{
   /* Level count is the descriptor mip span (word 3, bits 12..15 base,
    * 16..19 last, per the genxml image descriptor layout). */
   if (tex->def.num_components != 1 || tex->def.bit_size != 32) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "texture query requires one 32-bit result");
   }
   struct lco_index level0 = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index level1 = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index delta = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index count = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_bfe_u32(&ctx->builder, level0, image[3],
                            lco_constant(12), lco_constant(4)) ||
       !lco_build_s_bfe_u32(&ctx->builder, level1, image[3],
                            lco_constant(16), lco_constant(4)) ||
       !lco_build_s_sub_i32(&ctx->builder, delta, level1, level0) ||
       !lco_build_s_add_imm_i32(&ctx->builder, count, delta,
                                lco_constant(1))) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to build a texture level query");
   }
   /* Null image descriptors (robustness2) carry a zero-sized image;
    * their level queries must read 0, not the packed delta+1. */
   struct lco_index raw_w = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index cmp = lco_temp(ctx->program, LCO_REG_SCC);
   struct lco_index count2 = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_bfe_u32(&ctx->builder, raw_w, image[2],
                            lco_constant(0), lco_constant(14)) ||
       !lco_build_s_cmp_imm_ne_u32(&ctx->builder, cmp, raw_w,
                                   lco_constant(0)) ||
       !lco_build_s_select_b32(&ctx->builder, count2, count,
                               lco_constant(0),
                               lco_scc())) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to null-test a texture level query");
   }
   count = count2;
   struct lco_isel_value result = {
      .num_components = 1,
      .bit_size = 32,
   };
   result.components[0] = count;
   if (!lco_set_ssa(ctx, &tex->def, result))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid texture query SSA definition");
   ctx->program->uses_texture = true;
   return LCO_SUCCESS;
}


/* Load the eight-dword image descriptor for one texture handle, or take it
 * from the per-context cache.  Direct and indirect (Vulkan descriptor
 * index) handles both fold into the resource-root SGPR pair here. */
enum lco_status
lco_tex_load_image(struct lco_isel_context *ctx,
                   const struct lco_index texture_value,
                   struct lco_index image[8], char *error,
                   size_t error_size)
{
   bool image_cached = false;
   for (unsigned i = 0; i < ctx->image_cache_count; ++i) {
      const struct lco_index cached = ctx->image_cache[i].handle;
      if (cached.kind != texture_value.kind ||
          cached.reg_class != texture_value.reg_class ||
          cached.modifiers != texture_value.modifiers ||
          cached.value != texture_value.value)
         continue;
      memcpy(image, ctx->image_cache[i].descriptor, 8 * sizeof(image[0]));
      image_cached = true;
      break;
   }

   if (!image_cached) {
      struct lco_index image_base[2];
      struct lco_index image_offset;
      if (ctx->options &&
          ctx->options->frontend.vulkan_descriptor_handles_are_indirect) {
         enum lco_status status = lco_resolve_vulkan_descriptor_address(
            ctx, texture_value, 0, image_base, &image_offset, error,
            error_size);
         if (status != LCO_SUCCESS)
            return status;
      } else if (texture_value.kind == LCO_INDEX_CONSTANT) {
         image_base[0] =
            lco_fixed(LCO_REG_SGPR, LCO_ABI_FS_RESOURCE_ROOT_LO);
         image_base[1] =
            lco_fixed(LCO_REG_SGPR, LCO_ABI_FS_RESOURCE_ROOT_LO + 1);
         image_offset = texture_value;
      } else if (lco_is_sgpr_value(texture_value)) {
         /* A uniform handle arrives as a byte offset in an SGPR; fold it
          * into the resource root base (32-bit add with carry into the high
          * half) so the flat load reads the descriptor at that address. */
         image_base[0] = lco_temp(ctx->program, LCO_REG_SGPR);
         image_base[1] = lco_temp(ctx->program, LCO_REG_SGPR);
         struct lco_index root_lo =
            lco_fixed(LCO_REG_SGPR, LCO_ABI_FS_RESOURCE_ROOT_LO);
         struct lco_index root_hi =
            lco_fixed(LCO_REG_SGPR, LCO_ABI_FS_RESOURCE_ROOT_LO + 1);
         if (!lco_build_s_add_i32(&ctx->builder, image_base[0], root_lo,
                                  texture_value) ||
             !lco_build_s_cmp_lt_u32(&ctx->builder,
                                     lco_scc(),
                                     image_base[0], root_lo) ||
             !lco_build_s_addc_u32(&ctx->builder, image_base[1], root_hi,
                                   lco_constant(0),
                                   lco_scc())) {
            return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                                  "failed to fold a dynamic image handle");
         }
         image_offset = lco_constant(0);
      } else {
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "texture descriptor handles must be constant or uniform byte offsets");
      }
      if (image_base[0].kind != LCO_INDEX_FIXED ||
          image_base[0].value != LCO_ABI_FS_RESOURCE_ROOT_LO) {
         /* The flat load reads a consecutive aligned SGPR pair; pack the
          * computed base through a scalar parallel copy. */
         struct lco_index base_pair[2] = {
            lco_temp(ctx->program, LCO_REG_SGPR),
            lco_temp(ctx->program, LCO_REG_SGPR),
         };
         if (!lco_build_p_parallelcopy_s2(&ctx->builder, base_pair[0],
                                          base_pair[1], image_base[0],
                                          image_base[1])) {
            return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                                  "failed to align the dynamic image base");
         }
         image_base[0] = base_pair[0];
         image_base[1] = base_pair[1];
      }
      for (unsigned i = 0; i < 8; ++i)
         image[i] = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_load_s_flat_w8(
             &ctx->builder, image[0], image[1], image[2], image[3], image[4],
             image[5], image[6], image[7], image_base[0], image_base[1],
             image_offset)) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to load the texture image descriptor");
      }
      if (ctx->image_cache_count < ARRAY_SIZE(ctx->image_cache)) {
         struct lco_image_cache_entry *entry =
            &ctx->image_cache[ctx->image_cache_count++];
         entry->handle = texture_value;
         memcpy(entry->descriptor, image, 8 * sizeof(image[0]));
      }
   }

   return LCO_SUCCESS;
}

/* A texture size query never gives the coordinate pipeline anything to do;
 * it only unpacks the image descriptor already loaded by the caller.  This
 * owns that unpacking: buffer views, spatial dimensions, array layers,
 * minification by the query LOD and the robust null-image result. */
enum lco_status
lco_tex_texture_size(struct lco_isel_context *ctx, nir_tex_instr *tex,
                     const struct lco_tex_info *ti,
                     const struct lco_index *image, char *error,
                     size_t error_size)
{
   if (ti->texture_size && tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
      /* A buffer view's descriptor slot holds a 4-dword buffer descriptor,
       * not an image descriptor, so there is no width/height to unpack.
       * The driver mirrors the view's texel count (byte_size / block_size)
       * into descriptor dword 4 (slot offset 0x10, unused by the buffer
       * descriptor and below the sampler at 0x30); image[4] already holds
       * that dword from the eight-dword descriptor load above. */
      struct lco_isel_value result = {
         .num_components = 1,
         .bit_size = 32,
      };
      result.components[0] = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_mov_b32(&ctx->builder, result.components[0],
                               image[4])) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to read a buffer texture size");
      }
      if (!lco_set_ssa(ctx, &tex->def, result))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid texture size SSA definition");
      ctx->program->uses_texture = true;
      return LCO_SUCCESS;
   }
   if (ti->texture_size) {
      struct lco_index size_lod = lco_constant(0);
      const int lod_index = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      if (lod_index >= 0) {
         struct lco_isel_value lod;
         if (!lco_get_ssa(ctx, tex->src[lod_index].src.ssa, &lod) ||
             lod.num_components != 1 || lod.bit_size != 32 ||
             (!lco_is_plain_constant(lod.components[0]) &&
              !lco_is_sgpr_value(lod.components[0]))) {
            return lco_isel_error(
               error, error_size, LCO_ERROR_UNSUPPORTED,
               "texture size level must be a constant or uniform 32-bit value");
         }
         size_lod = lod.components[0];
      }
      /* LG200 has no texture-query opcode.  The open image descriptor already
       * carries view-relative width/height/depth for non-array views.  Array
       * and cube views retain the resource base dimensions, so apply their
       * descriptor base level before returning them. */
      struct lco_isel_value result = {
         .num_components = ti->texture_size_components,
         .bit_size = 32,
      };
      for (unsigned i = 0; i < result.num_components; ++i)
         result.components[i] = lco_temp(ctx->program, LCO_REG_SGPR);

      struct lco_index spatial[3] = {0};
      const unsigned spatial_components =
         tex->sampler_dim == GLSL_SAMPLER_DIM_1D
            ? 1
            : tex->sampler_dim == GLSL_SAMPLER_DIM_3D ? 3 : 2;
      const bool base_level_minified_view =
         tex->is_array || tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
      const bool minify_size =
         base_level_minified_view || size_lod.kind != LCO_INDEX_CONSTANT ||
         size_lod.value != 0;
      for (unsigned i = 0; i < spatial_components; ++i)
         spatial[i] = minify_size ? lco_temp(ctx->program, LCO_REG_SGPR)
                                  : result.components[i];

      if (!lco_build_s_bfe_u32(&ctx->builder, spatial[0], image[2],
                               lco_constant(0), lco_constant(14))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to unpack texture width");
      }
      if (tex->sampler_dim != GLSL_SAMPLER_DIM_1D &&
          !lco_build_s_bfe_u32(&ctx->builder, spatial[1], image[2],
                               lco_constant(14), lco_constant(14))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to unpack texture height");
      }
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_3D &&
          !lco_build_s_bfe_u32(&ctx->builder, spatial[2], image[4],
                               lco_constant(0), lco_constant(13))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to unpack texture depth");
      }
      if (tex->is_array) {
         const unsigned layer_component = ti->texture_size_components - 1;
         struct lco_index base_layer = lco_temp(ctx->program, LCO_REG_SGPR);
         struct lco_index last_layer = lco_temp(ctx->program, LCO_REG_SGPR);
         struct lco_index layer_delta = lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_build_s_bfe_u32(&ctx->builder, base_layer, image[5],
                                  lco_constant(0), lco_constant(13)) ||
             !lco_build_s_bfe_u32(&ctx->builder, last_layer, image[5],
                                  lco_constant(13), lco_constant(13)) ||
             !lco_build_s_sub_i32(&ctx->builder, layer_delta, last_layer,
                                  base_layer) ||
             !lco_build_s_add_imm_i32(&ctx->builder,
                                      result.components[layer_component],
                                      layer_delta, lco_constant(1))) {
            return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                                  "failed to unpack texture array size");
         }
      }

      struct lco_index effective_lod = size_lod;
      if (base_level_minified_view) {
         struct lco_index base_level = lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_build_s_bfe_u32(&ctx->builder, base_level, image[3],
                                  lco_constant(12), lco_constant(4))) {
            return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                                  "failed to unpack texture array base level");
         }
         /* Array and cube descriptors keep resource base dimensions, so the
          * answer is expressed in view-relative levels: minify by the query
          * level plus the descriptor's base level. */
         if (size_lod.kind == LCO_INDEX_CONSTANT) {
            if (size_lod.value != 0) {
               struct lco_index sum = lco_temp(ctx->program, LCO_REG_SGPR);
               if (!lco_build_s_add_imm_i32(&ctx->builder, sum, base_level,
                                            lco_constant(size_lod.value))) {
                  return lco_isel_error(
                     error, error_size, lco_builder_failure(ctx) ,
                     "failed to fold an array texture size level");
               }
               effective_lod = sum;
            } else {
               effective_lod = base_level;
            }
         } else {
            struct lco_index sum = lco_temp(ctx->program, LCO_REG_SGPR);
            if (!lco_build_s_add_i32(&ctx->builder, sum, size_lod,
                                     base_level)) {
               return lco_isel_error(
                  error, error_size, lco_builder_failure(ctx) ,
                  "failed to fold an array texture size level");
            }
            effective_lod = sum;
         }
      }
      if (effective_lod.kind != LCO_INDEX_CONSTANT || effective_lod.value != 0) {
         /* SOP2 has no inline constants: the srl shift count must be an
          * SGPR even when the texture-size query level is a constant.
          * Levels >= 32 always minify to one (max(srl, 1) folds). */
         if (effective_lod.kind == LCO_INDEX_CONSTANT &&
             effective_lod.value >= 32) {
            for (unsigned i = 0; i < spatial_components; ++i)
               result.components[i] = lco_constant(1);
         } else {
         struct lco_index lod_reg = effective_lod;
         if (effective_lod.kind == LCO_INDEX_CONSTANT) {
            lod_reg = lco_temp(ctx->program, LCO_REG_SGPR);
            /* SOP1 has no general inline source, so a constant level needs
             * the immediate form; v_mov/s_mov with an LCO_INDEX_CONSTANT
             * source is rejected by the builder. */
            if (!lco_build_s_mov_imm_b32(&ctx->builder, lod_reg,
                                         effective_lod)) {
               return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                                     "failed to materialize the texture size level");
            }
         }
         for (unsigned i = 0; i < spatial_components; ++i) {
            struct lco_index minified = lco_temp(ctx->program, LCO_REG_SGPR);
            if (!lco_build_s_srl_b32(&ctx->builder, minified, spatial[i],
                                     lod_reg) ||
                !lco_build_s_max_u32(&ctx->builder, result.components[i],
                                     minified, lco_constant(1))) {
               return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                                     "failed to minify texture size");
            }
         }
         }
      }
      /* Null image descriptors (robustness2) carry a zero-sized image;
       * their size queries must read 0, not the min-1 clamp applied to
       * real views. */
      struct lco_index raw_w = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index cmp = lco_temp(ctx->program, LCO_REG_SCC);
      if (!lco_build_s_bfe_u32(&ctx->builder, raw_w, image[2],
                               lco_constant(0), lco_constant(14)) ||
          !lco_build_s_cmp_imm_ne_u32(&ctx->builder, cmp, raw_w,
                                      lco_constant(0))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to null-test a texture size");
      }
      for (unsigned i = 0; i < result.num_components; ++i) {
         struct lco_index sel = lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_build_s_select_b32(&ctx->builder, sel,
                                     result.components[i],
                                     lco_constant(0),
                                     lco_scc())) {
            return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                                  "failed to null-select a texture size");
         }
         result.components[i] = sel;
      }
      if (!lco_set_ssa(ctx, &tex->def, result))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid texture size SSA definition");
      ctx->program->uses_texture = true;
      return LCO_SUCCESS;
   }

   return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                         "texture size query did not match a known shape");
}

/* Load the four-dword sampler descriptor for one sampler handle.  Texel
 * fetches have no sampler and never call this.  Direct and indirect (Vulkan
 * descriptor index) handles both fold into the resource-root SGPR pair. */
enum lco_status
lco_tex_load_sampler(struct lco_isel_context *ctx,
                     const struct lco_index handle,
                     struct lco_index sampler[4], char *error,
                     size_t error_size)
{
   struct lco_index sampler_base[2];
   struct lco_index sampler_offset;
   const struct lco_index sampler_value = handle;
   /* A sampler handle is a byte offset into the descriptor table; the low six
    * bits are the offset inside the slot, so the slot is what identifies the
    * descriptor.  Cache by slot and keep the full value to detect a collision
    * (more samplers than cache lines). */
   const bool cacheable = sampler_value.kind == LCO_INDEX_CONSTANT ||
                          (sampler_value.kind == LCO_INDEX_TEMP &&
                           sampler_value.reg_class == LCO_REG_SGPR);
   const unsigned cache_slot =
      ((unsigned)sampler_value.value ^
       (unsigned)(sampler_value.kind == LCO_INDEX_TEMP ? 0x1f : 0u)) & 15u;
   /* A hit returns the four dwords the fill left in the slot, so every hit has
    * to be dominated by the fill.  The slot table (16 entries, one handle word
    * each) carries no block stamp, and the struct that holds it is outside this
    * change's write scope, so the fill is restricted to the entry block: an
    * entry-block definition dominates every reachable block and every hit is
    * therefore dominated by construction.  Filling from an arbitrary block is
    * exactly the defect (review TEXGS-001): two sibling branches that each
    * sample the same handle left the second branch reading the descriptor
    * temporaries the first branch defined, which the dominance check reports as
    * "t62 is read in block 2 instruction 22 (samp_l) with no dominating
    * definition" and which lets a wave that took the else path sample with a
    * sampler descriptor it never loaded.  The image cache avoids the same
    * question by being reset per block (lco_select_nir.c:4250); recovering the
    * per-block reuse here needs a block field in
    * lco_instruction_selection.h's cache entry, not a wider slot table. */
   const bool cache_fill_dominated =
      ctx->builder.block != NULL && ctx->builder.block->index == 0;
   if (cacheable &&
       (ctx->sampler_descriptor_loaded_mask & (1u << cache_slot)) &&
       ctx->sampler_descriptor_value[cache_slot] ==
          (uint32_t)sampler_value.value) {
      for (unsigned i = 0; i < 4; ++i)
         sampler[i] = ctx->sampler_descriptors[cache_slot][i];
      return LCO_SUCCESS;
   }
   if (ctx->options &&
       ctx->options->frontend.vulkan_descriptor_handles_are_indirect) {
      enum lco_status status = lco_resolve_vulkan_descriptor_address(
         ctx, sampler_value, LCO_ABI_VK_DESCRIPTOR_SAMPLER_OFFSET,
         sampler_base, &sampler_offset, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   } else if (sampler_value.kind == LCO_INDEX_CONSTANT) {
      sampler_base[0] =
         lco_fixed(LCO_REG_SGPR, LCO_ABI_FS_RESOURCE_ROOT_LO);
      sampler_base[1] =
         lco_fixed(LCO_REG_SGPR, LCO_ABI_FS_RESOURCE_ROOT_LO + 1);
      sampler_offset = lco_constant(sampler_value.value + 0x30);
   } else if (lco_is_sgpr_value(sampler_value)) {
      sampler_base[0] = lco_temp(ctx->program, LCO_REG_SGPR);
      sampler_base[1] = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index shifted = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_add_imm_i32(&ctx->builder, shifted, sampler_value,
                                   lco_constant(0x30)) ||
          !lco_build_s_add_i32(&ctx->builder, sampler_base[0],
                               lco_fixed(LCO_REG_SGPR,
                                         LCO_ABI_FS_RESOURCE_ROOT_LO),
                               shifted) ||
          !lco_build_s_cmp_lt_u32(
             &ctx->builder, lco_scc(),
             sampler_base[0],
             lco_fixed(LCO_REG_SGPR, LCO_ABI_FS_RESOURCE_ROOT_LO)) ||
          !lco_build_s_addc_u32(
             &ctx->builder, sampler_base[1],
             lco_fixed(LCO_REG_SGPR, LCO_ABI_FS_RESOURCE_ROOT_LO + 1),
             lco_constant(0), lco_scc())) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to fold a dynamic sampler handle");
      }
      sampler_offset = lco_constant(0);
   } else {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "texture sampler handles must be constant or uniform byte offsets");
   }
   if (sampler_base[0].kind != LCO_INDEX_FIXED ||
       sampler_base[0].value != LCO_ABI_FS_RESOURCE_ROOT_LO) {
      struct lco_index base_pair[2] = {
         lco_temp(ctx->program, LCO_REG_SGPR),
         lco_temp(ctx->program, LCO_REG_SGPR),
      };
      if (!lco_build_p_parallelcopy_s2(&ctx->builder, base_pair[0],
                                       base_pair[1], sampler_base[0],
                                       sampler_base[1])) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                               "failed to align the dynamic sampler base");
      }
      sampler_base[0] = base_pair[0];
      sampler_base[1] = base_pair[1];
   }
   /* A sampler parameter is a pointer here, so ARRAY_SIZE(sampler) would
    * measure the pointer and materialize only one dword. */
   for (unsigned i = 0; i < 4; ++i)
      sampler[i] = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_load_s_flat_w4(
          &ctx->builder, sampler[0], sampler[1], sampler[2], sampler[3],
          sampler_base[0], sampler_base[1], sampler_offset)) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to load the texture sampler descriptor");
   }
   if (cacheable && cache_fill_dominated) {
      for (unsigned i = 0; i < 4; ++i)
         ctx->sampler_descriptors[cache_slot][i] = sampler[i];
      ctx->sampler_descriptor_value[cache_slot] = (uint32_t)sampler_value.value;
      ctx->sampler_descriptor_loaded_mask |= (uint16_t)(1u << cache_slot);
   }

   return LCO_SUCCESS;
}

/* LG200's image descriptor ZERO selector is correct for integer gathers but
 * the ONE selector returns zero, so repair the selected descriptor channel
 * after reading its 3-bit swizzle field from the loaded image descriptor.
 * This keeps X/Y/Z and ZERO hardware-driven. */
enum lco_status
lco_tex_repair_integer_gather(struct lco_isel_context *ctx,
                              const nir_tex_instr *tex,
                              const struct lco_index image[8],
                              struct lco_index result_regs[4], char *error,
                              size_t error_size)
{
   const unsigned swizzle_shift = 3u * tex->component;
   struct lco_index swizzle = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index is_one = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index one_s = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index zero_s = lco_temp(ctx->program, LCO_REG_SGPR);
   struct lco_index cmp = lco_temp(ctx->program, LCO_REG_SCC);
   if (!lco_build_s_bfe_u32(&ctx->builder, swizzle, image[3],
                            lco_constant(swizzle_shift), lco_constant(3)) ||
       !lco_build_s_mov_imm_b32(&ctx->builder, one_s,
                                lco_constant(UINT32_MAX)) ||
       !lco_build_s_mov_imm_b32(&ctx->builder, zero_s,
                                lco_constant(0)) ||
       !lco_build_s_cmp_imm_eq_u32(&ctx->builder, cmp, swizzle,
                                   lco_constant(1)) ||
       !lco_build_s_select_b32(&ctx->builder, is_one, one_s, zero_s,
                               lco_scc())) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to inspect an integer gather swizzle");
   }
   struct lco_index one_mask = lco_temp(ctx->program, LCO_REG_LANE_MASK);
   if (!lco_build_v_cmp_lg_i32(&ctx->builder, one_mask, is_one,
                               lco_constant(0)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to select an integer gather one");
   struct lco_index one_v = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mov_b32(&ctx->builder, one_v, lco_constant(1)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to materialize an integer gather one");
   /* result_regs is an array parameter: ARRAY_SIZE would measure the
    * pointer instead of the four result lanes. */
   for (unsigned i = 0; i < 4; ++i) {
      struct lco_index selected = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_select_b32(&ctx->builder, selected, one_v,
                                  result_regs[i], one_mask))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx) ,
                            "failed to repair an integer gather one");
      result_regs[i] = selected;
   }

   return LCO_SUCCESS;
}

