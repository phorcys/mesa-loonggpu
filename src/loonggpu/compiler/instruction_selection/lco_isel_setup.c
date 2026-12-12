/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_exec_lower.h"
#include "lco_flags.h"
#include "lco_instruction_selection.h"
#include "lco_debug.h"


bool
lco_is_clip_distance(gl_varying_slot location)
{
   return location == VARYING_SLOT_CLIP_DIST0 ||
          location == VARYING_SLOT_CLIP_DIST1;
}


bool
lco_is_cull_distance(gl_varying_slot location)
{
   return location == VARYING_SLOT_CULL_DIST0 ||
          location == VARYING_SLOT_CULL_DIST1;
}


static bool
lco_varying_physical_base(gl_varying_slot location, unsigned *physical_base)
{
   if (location == VARYING_SLOT_PNTC) {
      *physical_base = 0;
      return true;
   }
   if (location >= VARYING_SLOT_VAR0 &&
       location < VARYING_SLOT_VAR0 + LCO_GENERIC_VARYINGS) {
      *physical_base = 0;
      return true;
   }
   if (location == VARYING_SLOT_PRIMITIVE_ID) {
      /* gl_PrimitiveID written by the geometry stage and read by the
       * fragment stage is transported as a FLAT varying.  The closed
       * contract (2026-09-09 19:20 evidence block) reads it with
       * v_interp_mov_b32 out of attribute window 0 while the ordinary
       * varyings shift to later windows, which is exactly what the dense
       * allocation below produces because PRIMITIVE_ID sorts before
       * VARYING_SLOT_VAR0 in the third allocation pass.  A pipeline
       * without a geometry producer gets no value (the fragment read
       * stays fail-closed in the instruction selection). */
      *physical_base = 0;
      return true;
   }
   if (location == VARYING_SLOT_COL0 ||
       location == VARYING_SLOT_COL1 ||
       location == VARYING_SLOT_BFC0 ||
       location == VARYING_SLOT_BFC1 ||
       location == VARYING_SLOT_FOGC ||
       location == VARYING_SLOT_PSIZ ||
       location == VARYING_SLOT_CLIP_VERTEX) {
      *physical_base = 0;
      return true;
   }
   if (lco_is_clip_distance(location) || lco_is_cull_distance(location)) {
      *physical_base = 0;
      return true;
   }
   if (location >= VARYING_SLOT_TEX0 &&
       location < VARYING_SLOT_TEX0 + LCO_TEXTURE_VARYINGS) {
      *physical_base = 0;
      return true;
   }
   return false;
}


bool
lco_varying_is_mapped(gl_varying_slot location)
{
   unsigned base;
   return lco_varying_physical_base(location, &base);
}


unsigned
lco_clip_distance_position_base(unsigned count, bool writes_edge_flag)
{
   /* LG200 shares position channel 4 with the first clip-distance group
    * when no miscellaneous output is present.  A second clip group or an
    * edge flag moves clip distances to channels 8-15. */
   return count > 4 || writes_edge_flag ? 8 : 4;
}


unsigned
lco_vertex_position_channels(unsigned clip_distance_count,
                             bool writes_edge_flag)
{
   if (!clip_distance_count)
      return writes_edge_flag ? 8 : 4;

   return lco_clip_distance_position_base(clip_distance_count,
                                          writes_edge_flag) +
          DIV_ROUND_UP(clip_distance_count, 4) * 4;
}


/* SIO0 producer and consumer use the same record width. The position block
 * includes distances; the remaining channels hold generic varying quads.
 */
unsigned
lco_geometry_ring_channels(unsigned position_channels, unsigned varying_count)
{
   const unsigned with_varyings = position_channels + varying_count * 4;
   const unsigned with_spare = (varying_count + 2) * 4;
   const unsigned channels = MAX2(MAX2(with_varyings, with_spare), 12);
   /* Round wide SIO0 records to complete 32-channel rows to avoid input
    * quads aliasing adjacent vertices. Matching producer/consumer widths
    * and ordered reads alone do not prevent that aliasing.
    */
   return channels > 32 ? ALIGN_POT(channels, 32) : channels;
}


/* Rank generic slots in the complete linked layout. Distance slots already
 * occupy the position block, and must not consume another generic quad.
 * Using max(position_channels, 4 + base * 4) aliases the first two generic
 * slots when the position block contains a miscellaneous quad.
 */
unsigned
lco_geometry_varying_channel(const struct lco_varying_layout *layout,
                             unsigned position_channels,
                             gl_varying_slot location)
{
   unsigned ordinal = 0;
   uint64_t slots = layout->slots;
   while (slots) {
      const unsigned slot = u_bit_scan64(&slots);
      if (lco_is_clip_distance(slot) || lco_is_cull_distance(slot))
         continue;
      if (layout->bases[slot] < layout->bases[location])
         ++ordinal;
   }
   return position_channels + 4 * ordinal;
}


/* Varying-IO scanners used to build the physical layout.  The vertex stage
 * counts the output variables (TGSI-to-NIR keeps the GLSL interpolation
 * qualifier on the variable) and falls back to store_output intrinsics for
 * variable-less test NIR, and the fragment stage reads the input variables
 * plus the barycentric-mode-aware interpolated loads of io-lowered shaders.
 * Both stages walk the same canonical semantic order during allocation. */
static void
lco_mask_add(struct lco_varying_masks *masks, enum glsl_interp_mode mode,
             gl_varying_slot location)
{
   switch (mode) {
   case INTERP_MODE_SMOOTH:
   case INTERP_MODE_NONE:
      masks->smooth |= UINT64_C(1) << location;
      break;
   case INTERP_MODE_FLAT:
      masks->flat |= UINT64_C(1) << location;
      break;
   case INTERP_MODE_NOPERSPECTIVE:
      masks->noperspective |= UINT64_C(1) << location;
      break;
   case INTERP_MODE_EXPLICIT:
      /* Explicit interpolation (SPIR-V ExplicitInterpAMD, GLSL
       * interpolateAtVertexAMD) has no physical path here: nir_lower_io turns
       * the access into load_input_vertex, which the selector rejects before
       * it could read the slot.  Keeping the variable-level masks clear is
       * therefore safe - the shader fails to compile instead of reading an
       * unallocated varying (see test_explicit_interp_input_is_rejected). */
      break;
   case INTERP_MODE_COUNT:
      break;
   }
}


void
lco_vs_varying_mask(nir_function_impl *impl, struct lco_varying_masks *masks)
{
   nir_foreach_variable_with_modes(var, impl->function->shader,
                                   nir_var_shader_out) {
      if (var->data.location == VARYING_SLOT_POS ||
          var->data.location == VARYING_SLOT_PSIZ ||
          !lco_varying_is_mapped(var->data.location))
         continue;
      lco_mask_add(masks, var->data.interpolation, var->data.location);
      /* gl_ClipDistance/gl_CullDistance arrays span two varying slots
       * when they hold 5-8 elements (VARYING_SLOT_CLIP_DIST0/1 or
       * CULL_DIST0/1).  The per-slot loads/stores only appear after the
       * IO lowering, which runs after this scan, so the layout must
       * reserve the second slot from the array variable itself (round-184:
       * clip_distance.vert.8_fragmentshader_read read channel 0 for
       * gl_ClipDistance[4] because CLIP_DIST1 had no base). */
      if ((var->data.location == VARYING_SLOT_CLIP_DIST0 ||
           var->data.location == VARYING_SLOT_CULL_DIST0) &&
          glsl_get_length(var->type) > 4)
         lco_mask_add(masks, var->data.interpolation,
                      (gl_varying_slot)(var->data.location + 1));
   }
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
         if (intrinsic->intrinsic != nir_intrinsic_store_output)
            continue;
         const nir_io_semantics semantics =
            nir_intrinsic_io_semantics(intrinsic);
         /* Point size uses the position record's miscellaneous quad,
          * independently of transform-feedback capture.
          */
         if (semantics.location == VARYING_SLOT_POS ||
             semantics.location == VARYING_SLOT_PSIZ ||
             !lco_varying_is_mapped(semantics.location))
            continue;
         const uint64_t bit = UINT64_C(1) << semantics.location;
         if (masks->smooth & bit)
            continue;
         lco_mask_add(masks, INTERP_MODE_SMOOTH, semantics.location);
      }
   }
}


bool
lco_vs_writes_edge_flag(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
         if (intrinsic->intrinsic == nir_intrinsic_store_output &&
             nir_intrinsic_io_semantics(intrinsic).location ==
                VARYING_SLOT_EDGE)
            return true;
      }
   }
   return false;
}


bool
lco_writes_point_size(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
         if (intrinsic->intrinsic == nir_intrinsic_store_output &&
             nir_intrinsic_io_semantics(intrinsic).location ==
                VARYING_SLOT_PSIZ)
            return true;
      }
   }
   return false;
}

enum lco_status
lco_raster_point_size(struct lco_isel_context *ctx, struct lco_index source,
                      struct lco_index *result, char *error, size_t error_size)
{
   enum lco_status status =
      lco_materialize_vgpr(ctx, source, result, error, error_size);
   if (status != LCO_SUCCESS || !ctx->options ||
       ctx->options->pipeline.point_size_max == 0)
      return status;

   /* Clamp only the raster copy: XFB must retain the shader's raw value. */
   uint32_t min_bits, max_bits;
   memcpy(&min_bits, &ctx->options->pipeline.point_size_min, sizeof(min_bits));
   memcpy(&max_bits, &ctx->options->pipeline.point_size_max, sizeof(max_bits));
   struct lco_index min_size, max_size;
   status = lco_prepare_vop_source(ctx, lco_constant(min_bits), &min_size,
                                   error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   status = lco_prepare_vop_source(ctx, lco_constant(max_bits), &max_size,
                                   error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   struct lco_index lower = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_index upper = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_max_f32(&ctx->builder, lower, *result,
                            min_size) ||
       !lco_build_v_min_f32(&ctx->builder, upper, lower,
                            max_size))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to clamp raster point size");
   *result = upper;
   return LCO_SUCCESS;
}


/**
 * Whether the vertex stage emits the miscellaneous vector that follows the
 * position quad.  Both the edge flag and gl_PointSize ride position channel 4;
 * the DS-config Output Edge Flag / Output Point Size bit says which one the
 * rasterizer reads.
 */
bool
lco_vs_writes_position_misc(nir_function_impl *impl)
{
   return lco_vs_writes_edge_flag(impl) || lco_writes_point_size(impl);
}


void
lco_fs_varying_mask(nir_function_impl *impl, struct lco_varying_masks *masks)
{
   nir_foreach_variable_with_modes(var, impl->function->shader,
                                   nir_var_shader_in) {
      if (!lco_varying_is_mapped(var->data.location))
         continue;
      lco_mask_add(masks, var->data.interpolation, var->data.location);
      /* Same second-slot reservation as the vertex stage (round-184): a
       * 5-8 element gl_ClipDistance/gl_CullDistance input array needs
       * the CLIP_DIST1/CULL_DIST1 window even though its lowered loads
       * only materialize after this scan. */
      if ((var->data.location == VARYING_SLOT_CLIP_DIST0 ||
           var->data.location == VARYING_SLOT_CULL_DIST0) &&
          glsl_get_length(var->type) > 4)
         lco_mask_add(masks, var->data.interpolation,
                      (gl_varying_slot)(var->data.location + 1));
   }
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
         nir_io_semantics semantics;
         enum glsl_interp_mode mode;
         switch (intrinsic->intrinsic) {
         case nir_intrinsic_load_input:
            semantics = nir_intrinsic_io_semantics(intrinsic);
            mode = INTERP_MODE_FLAT;
            break;
         case nir_intrinsic_load_interpolated_input: {
            semantics = nir_intrinsic_io_semantics(intrinsic);
            nir_intrinsic_instr *barycentric = nir_def_as_intrinsic(
               intrinsic->src[0].ssa);
            mode = nir_intrinsic_interp_mode(barycentric);
            break;
         }
         case nir_intrinsic_load_color0_amd:
            semantics.location = VARYING_SLOT_COL0;
            mode = INTERP_MODE_SMOOTH;
            break;
         case nir_intrinsic_load_primitive_id:
            /* gl_PrimitiveID in the fragment stage: the geometry stage
             * exports the value through the flat varying plane (see
             * lco_varying_physical_base), so the fragment mask must
             * reserve the same window the linked union allocates. */
            semantics.location = VARYING_SLOT_PRIMITIVE_ID;
            mode = INTERP_MODE_FLAT;
            break;
         default:
            continue;
         }
         if (!lco_varying_is_mapped(semantics.location))
            continue;
         lco_mask_add(masks, mode, semantics.location);
      }
   }
}


void
lco_gs_varying_mask(nir_shader *shader, nir_variable_mode mode,
                    struct lco_varying_masks *masks)
{
   /* POS and PSIZ never occupy a generic ring base (see lco_vs_varying_mask
    * for the round-71 evidence: letting PSIZ claim base 0 shifted every
    * generic channel and desynced separately-compiled geometry readers).
    * The vertex stage already refuses to claim them, so the geometry stage
    * must refuse as well, or a VS->GS link asks the vertex producer for a
    * slot its output mask provably never carries.  glslang emits the whole
    * gl_PerVertex block on both sides, so the GS SPIR-V loads member 1
    * (PointSize) and stores it to its own PointSize output even when its
    * GLSL never mentions gl_PointSize; without this the link is rejected
    * with "fragment shader reads a missing vertex varying" and the whole
    * pipeline fails at submit (134 in-scope dEQP-VK.glsl.builtin.function
    * cases, round 35). */
   nir_foreach_variable_with_modes(var, shader, mode) {
      const bool distance = lco_is_clip_distance(var->data.location) ||
                            lco_is_cull_distance(var->data.location);
      if ((mode == nir_var_shader_out && var->data.is_xfb_only && !distance) ||
          var->data.location == VARYING_SLOT_POS ||
          var->data.location == VARYING_SLOT_PSIZ ||
          !lco_varying_is_mapped(var->data.location))
         continue;
      lco_mask_add(masks, var->data.interpolation, var->data.location);
   }
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      return;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
         nir_io_semantics semantics;
         enum glsl_interp_mode interpolation;
         if (mode == nir_var_shader_in &&
             (intrinsic->intrinsic == nir_intrinsic_load_input ||
              intrinsic->intrinsic == nir_intrinsic_load_per_vertex_input)) {
            semantics = nir_intrinsic_io_semantics(intrinsic);
            interpolation = INTERP_MODE_SMOOTH;
         } else if (mode == nir_var_shader_out &&
                    intrinsic->intrinsic == nir_intrinsic_store_output) {
            semantics = nir_intrinsic_io_semantics(intrinsic);
            /* XFB-only values need no varying record. Distances still need
             * their fixed-function payload even without a fragment reader.
             */
            if (semantics.no_varying &&
                !lco_is_clip_distance(semantics.location) &&
                !lco_is_cull_distance(semantics.location))
               continue;
            interpolation = INTERP_MODE_SMOOTH;
         } else {
            continue;
         }
         if (semantics.location == VARYING_SLOT_POS ||
             semantics.location == VARYING_SLOT_PSIZ ||
             !lco_varying_is_mapped(semantics.location))
            continue;
         lco_mask_add(masks, interpolation, semantics.location);
      }
   }
}


/* Varying-IO masks of one NIR stage: the physical varying slots the stage
 * writes (vertex) or reads (fragment), partitioned by interpolation mode.
 * The driver ORs the vertex and fragment masks and passes the union back
 * through the compile options so an unlinked pair allocates identical
 * channels even when one stage consumes a subset of the varyings. */
bool
lco_varying_io_mask(nir_shader *nir, struct lco_varying_masks *masks)
{
   if (!nir || !masks)
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return false;
   memset(masks, 0, sizeof(*masks));
   if (nir->info.stage == MESA_SHADER_VERTEX)
      lco_vs_varying_mask(impl, masks);
   else if (nir->info.stage == MESA_SHADER_FRAGMENT)
      lco_fs_varying_mask(impl, masks);
   else if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      lco_gs_varying_mask(nir, nir_var_shader_in, masks);
      lco_gs_varying_mask(nir, nir_var_shader_out, masks);
   }
   return true;
}


unsigned
lco_varying_channel(const struct lco_varying_layout *layout,
                    gl_varying_slot location)
{
   unsigned mask = layout->components[location];
   if (!mask)
      return 0;
   /* PROBE: the distance payload rides the record's channel 4 (the geometry
    * stage writes it with the position block, posadj=1), so the fragment's
    * coefficient slot for a distance must start there. */
   if (location >= VARYING_SLOT_CLIP_DIST0 &&
       location <= VARYING_SLOT_CULL_DIST1 &&
       lco_flag_value(LCO_FLAG_FS_DIST_CH4))
      return 4;
   return ffs(mask) - 1;
}


/* Allocate one dense physical attribute window per varying.  Closed LG200
 * two/three-varying captures program fragment-map entries 0/1/2 and load
 * coefficient slots at base*4+component, even when multiple attributes use
 * the same interpolation mode.  The vertex and fragment stages walk the same
 * semantic priority, so their dense bases and absolute SIO channels agree.
 * modes[] independently records which barycentric stream each window uses. */
void
lco_allocate_varying_layout(struct lco_varying_layout *layout,
                            const struct lco_varying_masks *masks,
                            bool flat_color, uint64_t producer_slots,
                            bool distance_last)
{
   unsigned next_base = 0;

   memset(layout, 0, sizeof(*layout));
   /* Keep texture coordinates and legacy color ahead of generic slots.  This
    * preserves the established single-varying binaries while assigning every
    * additional input the next dense fragment-map window.
    *
    * Within each priority pass the slots the producer writes are numbered
    * before the consumer-only ones.  The vertex stage's attribute payload is
    * addressed by the fragment attribute map, and an id at or beyond the
    * stage's attribute count is not readable; leaving a hole among the
    * producer's windows (a linked union where the fragment shader reads more
    * slots than the vertex stage writes) pushed later written slots past that
    * bound and the draw produced nothing.  Both stages walk this same order,
    * so their bases still agree and the consumer-only slots land after the
    * producer's, where the fragment attribute map marks them generated. */
   /* distance_last: allocate the merged clip/cull distance slots after
    * every ordinary varying, so the distance payload is the record's last
    * varying block (the geometry record's clip window is the +4 slot of each
    * emitted vertex's eight-channel block).  Only the geometry stage's own
    * output layout may use this: reordering the vertex stage's layout moves
    * the DS record's export channels, and the geometry stage then reads the
    * wrong positions. */
   const bool clip_tail = distance_last;
   const unsigned pass_count = clip_tail ? 5 : 4;
   for (unsigned sub = 0; sub < 2; ++sub) {
   for (unsigned pass = 0; pass < pass_count; ++pass) {
      for (unsigned slot = 0; slot < VARYING_SLOT_MAX; ++slot) {
         const bool distance_slot =
            slot >= VARYING_SLOT_CLIP_DIST0 &&
            slot <= VARYING_SLOT_CULL_DIST1;
         if (clip_tail && (pass == 4) != distance_slot)
            continue;
         gl_varying_slot location;
         const bool point_coord = slot == VARYING_SLOT_PNTC;
         const bool texture_slot =
            slot >= VARYING_SLOT_TEX0 &&
            slot < VARYING_SLOT_TEX0 + LCO_TEXTURE_VARYINGS;
         if (pass == 0 && !point_coord)
            continue;
         if (pass == 1 && !texture_slot)
            continue;
         if (pass == 2 && slot != VARYING_SLOT_COL0)
            continue;
         if (pass == 3 &&
             (point_coord || texture_slot || slot == VARYING_SLOT_COL0))
            continue;
         location = (gl_varying_slot)slot;
         if (!lco_varying_is_mapped(location))
            continue;
         if (!(masks->smooth & (UINT64_C(1) << location)) &&
             !(masks->flat & (UINT64_C(1) << location)) &&
             !(masks->noperspective & (UINT64_C(1) << location)))
            continue;
         const bool producer =
            (producer_slots & (UINT64_C(1) << location)) != 0;
         if ((sub == 0) != producer)
            continue;

         enum glsl_interp_mode mode;
         if (flat_color && location == VARYING_SLOT_COL0)
            mode = INTERP_MODE_FLAT;
         else if (masks->flat & (UINT64_C(1) << location))
            mode = INTERP_MODE_FLAT;
         else if (masks->noperspective & (UINT64_C(1) << location))
            mode = INTERP_MODE_NOPERSPECTIVE;
         else
            mode = INTERP_MODE_SMOOTH;
         layout->slots |= UINT64_C(1) << location;
         layout->bases[location] = next_base++;
         layout->modes[location] = mode;
         layout->components[location] =
            location == VARYING_SLOT_PNTC ? 0x3 : 0xf;
      }
   }
   }
}


unsigned
lco_vertex_varying_channels(const struct lco_varying_layout *layout)
{
   unsigned channels = 0;
   for (unsigned slot = 0; slot < VARYING_SLOT_MAX; ++slot) {
      if (!(layout->slots & (UINT64_C(1) << slot)))
         continue;
      const unsigned end = layout->bases[slot] * 4 +
                           lco_varying_channel(layout,
                                               (gl_varying_slot)slot) +
                           4;
      if (end > channels)
         channels = end;
   }
   /* LG200 sizes the coefficient region in power-of-two channel groups.
    * Closed captures use 4, 8, and 16 channels for one, two, and three or
    * four attributes respectively. */
   return channels ? util_next_power_of_two(channels) : 0;
}


void
lco_filter_varying_layout(struct lco_varying_layout *layout,
                          const struct lco_varying_masks *stage_masks)
{
   const uint64_t stage_slots = stage_masks->smooth | stage_masks->flat |
                                stage_masks->noperspective;
   layout->slots &= stage_slots;
   for (unsigned slot = 0; slot < VARYING_SLOT_MAX; ++slot) {
      if (stage_slots & (UINT64_C(1) << slot))
         continue;
      layout->bases[slot] = 0;
      layout->modes[slot] = INTERP_MODE_NONE;
      layout->components[slot] = 0;
   }
}


bool
lco_shader_needs_wqm(nir_shader *nir, nir_function_impl *impl,
                     bool include_helper_queries)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      return false;

   /* SPIR-V quad operations become lane shuffles during preprocessing.
    * Their inputs still need invocations outside the raster coverage. */
   if (nir->info.fs.require_full_quads)
      return true;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex) {
            /* Explicit LOD selects the mip level per invocation. A derivative
             * or helper query elsewhere can still require quad execution. */
            if (nir_instr_as_tex(instr)->op != nir_texop_txl)
               return true;
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         switch (nir_instr_as_intrinsic(instr)->intrinsic) {
         case nir_intrinsic_quad_swizzle_amd:
         case nir_intrinsic_ddx:
         case nir_intrinsic_ddy:
         case nir_intrinsic_ddx_coarse:
         case nir_intrinsic_ddy_coarse:
         case nir_intrinsic_ddx_fine:
         case nir_intrinsic_ddy_fine:
         case nir_intrinsic_demote:
         case nir_intrinsic_demote_if:
            return true;
         case nir_intrinsic_is_helper_invocation:
         case nir_intrinsic_load_helper_invocation:
            if (include_helper_queries)
               return true;
            break;
         default:
            break;
         }
      }
   }
   return false;
}


bool
lco_shader_uses_demote(nir_function_impl *impl)
{
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         switch (nir_instr_as_intrinsic(instr)->intrinsic) {
         case nir_intrinsic_demote:
         case nir_intrinsic_demote_if:
            return true;
         default:
            break;
         }
      }
   }
   return false;
}


bool
lco_shader_uses_terminate(nir_function_impl *impl)
{
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         switch (nir_instr_as_intrinsic(instr)->intrinsic) {
         case nir_intrinsic_terminate:
         case nir_intrinsic_terminate_if:
            return true;
         default:
            break;
         }
      }
   }
   return false;
}




enum lco_status
lco_select_load_vertex_id(struct lco_isel_context *ctx,
                          nir_intrinsic_instr *intrinsic, char *error,
                          size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_VERTEX ||
       intrinsic->def.num_components != 1 || intrinsic->def.bit_size != 32) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "load_vertex_id requires one 32-bit vertex value");
   }

   struct lco_index value_index =
      lco_fixed(LCO_REG_VGPR, LCO_ABI_VERTEX_ID_VGPR);
   if (ctx->options && ctx->options->abi.xfb_vertex_id_descriptor_offset) {
      /* Indexed XFB draws are rewritten to non-indexed: the hardware v0 is
       * the sequential invocation id, so fetch the API index value from
       * the expansion upload instead. */
      struct lco_index descriptor[4];
      enum lco_status status = lco_load_buffer_descriptor(
         ctx, ctx->options->abi.xfb_vertex_id_descriptor_offset, descriptor,
         error, error_size);
      if (status != LCO_SUCCESS)
         return status;

      struct lco_index byte_offset = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_mul_imm_u32(
             &ctx->builder, byte_offset,
             lco_fixed(LCO_REG_VGPR, LCO_ABI_VERTEX_ID_VGPR),
             lco_constant(4))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build the xfb index byte offset");
      }
      value_index = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_load_v_buff_b32(
             &ctx->builder, value_index, byte_offset, descriptor[0],
             lco_constant(0))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to fetch the xfb index value");
      }
   }

   const struct lco_isel_value value = {
      .num_components = 1,
      .bit_size = 32,
      .components = {value_index},
   };
   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid vertex ID SSA definition");
   }
   return LCO_SUCCESS;
}


static enum lco_status
lco_load_frontend_draw_params(struct lco_isel_context *ctx, char *error,
                              size_t error_size)
{
   /* A load selected inside a branch or loop may not dominate later uses. */
   if (ctx->draw_params_block == ctx->program->blocks[0] ||
       ctx->draw_params_block == ctx->builder.block)
      return LCO_SUCCESS;

   const uint32_t offset = ctx->options ? ctx->options->abi.draw_params_offset : 0;
   if (!offset || (offset & 0xf) || offset > 0xfffff) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "frontend draw parameters require an aligned root offset");
   }

   for (unsigned i = 0; i < ARRAY_SIZE(ctx->draw_params); ++i)
      ctx->draw_params[i] = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_load_root_record(&ctx->builder, ctx->draw_params, LCO_ABI_CONST_ROOT_LO,
                             offset)) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to load frontend draw parameters");
   }
   ctx->draw_params_block = ctx->builder.block;
   return LCO_SUCCESS;
}


enum lco_status
lco_select_load_instance_id(struct lco_isel_context *ctx,
                            nir_intrinsic_instr *intrinsic, char *error,
                            size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_VERTEX ||
       intrinsic->def.num_components != 1 || intrinsic->def.bit_size != 32) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "load_instance_id requires one 32-bit instance value");
   }
   struct lco_index instance =
      lco_fixed(LCO_REG_VGPR, LCO_ABI_INSTANCE_ID_VGPR);
   if (ctx->options && ctx->options->abi.draw_params_offset &&
       !ctx->options->frontend.native_instance_id) {
      enum lco_status status =
         lco_load_frontend_draw_params(ctx, error, error_size);
      if (status != LCO_SUCCESS)
         return status;

      instance = ctx->draw_params[1];
   }

   const struct lco_isel_value value = {
      .num_components = 1,
      .bit_size = 32,
      .components = {instance},
   };
   ctx->program->uses_instance_id = true;
   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid instance ID SSA definition");
   }
   return LCO_SUCCESS;
}


static enum lco_status
lco_select_load_frontend_draw_param(struct lco_isel_context *ctx,
                                    nir_intrinsic_instr *intrinsic,
                                    unsigned param, const char *message,
                                    char *error, size_t error_size)
{
   const uint32_t offset = ctx->options ? ctx->options->abi.draw_params_offset : 0;
   if (ctx->program->stage != MESA_SHADER_VERTEX ||
       intrinsic->def.num_components != 1 || intrinsic->def.bit_size != 32 ||
       !offset || (offset & 0xf) || offset > 0xfffff) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED, message);
   }

   enum lco_status status =
      lco_load_frontend_draw_params(ctx, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   const struct lco_isel_value value = {
      .num_components = 1,
      .bit_size = 32,
      .components = {ctx->draw_params[param]},
   };
   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid base instance SSA definition");
   }
   return LCO_SUCCESS;
}


enum lco_status
lco_select_load_base_instance(struct lco_isel_context *ctx,
                              nir_intrinsic_instr *intrinsic, char *error,
                              size_t error_size)
{
   return lco_select_load_frontend_draw_param(
      ctx, intrinsic, 0,
      "load_base_instance requires an aligned frontend root offset", error,
      error_size);
}


enum lco_status
lco_select_load_base_vertex(struct lco_isel_context *ctx,
                            nir_intrinsic_instr *intrinsic, char *error,
                            size_t error_size)
{
   return lco_select_load_frontend_draw_param(
      ctx, intrinsic, 2,
      "load_base_vertex requires an aligned frontend root offset", error,
      error_size);
}


enum lco_status
lco_select_load_draw_id(struct lco_isel_context *ctx,
                        nir_intrinsic_instr *intrinsic, char *error,
                        size_t error_size)
{
   return lco_select_load_frontend_draw_param(
      ctx, intrinsic, 3,
      "load_draw_id requires an aligned frontend root offset", error,
      error_size);
}


enum lco_status
lco_select_load_view_index(struct lco_isel_context *ctx,
                           nir_intrinsic_instr *intrinsic, char *error,
                           size_t error_size)
{
   const uint32_t offset = ctx->options ? ctx->options->abi.draw_params_offset : 0;
   if ((ctx->program->stage != MESA_SHADER_VERTEX &&
        ctx->program->stage != MESA_SHADER_GEOMETRY &&
        ctx->program->stage != MESA_SHADER_FRAGMENT) ||
       intrinsic->def.num_components != 1 || intrinsic->def.bit_size != 32 ||
       !offset || (offset & 0xf) ||
       offset > 0xfffff - (LCO_ABI_VIEW_INDEX_OFFSET -
                           LCO_ABI_DRAW_PARAMS_OFFSET)) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "load_view_index requires an aligned frontend root offset");
   }

   if (ctx->view_params_block != ctx->program->blocks[0] &&
       ctx->view_params_block != ctx->builder.block) {
      for (unsigned i = 0; i < ARRAY_SIZE(ctx->view_params); ++i)
         ctx->view_params[i] = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_load_root_record(&ctx->builder, ctx->view_params, LCO_ABI_CONST_ROOT_LO,
                                offset + LCO_ABI_VIEW_INDEX_OFFSET - LCO_ABI_DRAW_PARAMS_OFFSET)) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to load frontend view index");
      }
      ctx->view_params_block = ctx->builder.block;
   }

   const struct lco_isel_value value = {
      .num_components = 1,
      .bit_size = 32,
      .components = {ctx->view_params[0]},
   };
   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid view index SSA definition");
   }
   return LCO_SUCCESS;
}


/* The fragment-stage gl_Layer builtin.  The LG200 rasterizer delivers no
 * layer value to the fragment stage, so the frontend stages the array layer
 * the current submission renders into at LCO_ABI_LAYER_FILTER_OFFSET and the
 * builtin reads it: with per-layer replay every primitive of the submission
 * belongs to that layer, and LCO_ABI_LAYER_FILTER_NONE (staged for every
 * submission that covers the whole framebuffer) has its layer bits clear, so
 * the builtin reads back zero there.  Mirrors lco_select_load_view_index: the
 * reviewed 16-byte constant load returns the whole draw-parameter vector, so
 * the value is component 3 of the quad at LCO_ABI_LAYER_FILTER_QUAD_OFFSET. */
enum lco_status
lco_select_load_layer_id(struct lco_isel_context *ctx,
                         nir_intrinsic_instr *intrinsic, char *error,
                         size_t error_size)
{
   const uint32_t offset = ctx->options ? ctx->options->abi.draw_params_offset : 0;
   if (ctx->program->stage != MESA_SHADER_FRAGMENT ||
       intrinsic->def.num_components != 1 || intrinsic->def.bit_size != 32 ||
       !offset || (offset & 0xf) ||
       offset > 0xfffff - (LCO_ABI_LAYER_FILTER_QUAD_OFFSET -
                           LCO_ABI_DRAW_PARAMS_OFFSET)) {
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "load_layer_id requires an aligned frontend root offset");
   }

   if (!ctx->layer_params_loaded) {
      struct lco_index filter = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index scratch[3];
      for (unsigned i = 0; i < ARRAY_SIZE(scratch); ++i)
         scratch[i] = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_load_s_flat_w4(
             &ctx->builder, scratch[0], scratch[1], scratch[2], filter,
             lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO),
             lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO + 1),
             lco_constant(offset + LCO_ABI_LAYER_FILTER_QUAD_OFFSET -
                          LCO_ABI_DRAW_PARAMS_OFFSET))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to load the frontend replay layer");
      }
      ctx->layer_param = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_and_imm_b32(&ctx->builder, ctx->layer_param, filter,
                                   lco_constant(
                                      LCO_ABI_LAYER_FILTER_LAYER_MASK))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to mask the frontend replay layer");
      }
      ctx->layer_params_loaded = true;
   }

   const struct lco_isel_value value = {
      .num_components = 1,
      .bit_size = 32,
      .components = {ctx->layer_param},
   };
   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid layer id SSA definition");
   }
   return LCO_SUCCESS;
}


static enum lco_status
lco_select_fragment_flat_input(struct lco_isel_context *ctx,
                               nir_intrinsic_instr *intrinsic, char *error,
                               size_t error_size)
{   if (!lco_is_zero_offset(intrinsic->src[0])) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "dynamic fragment input offset is not implemented");
   }

   const unsigned components = intrinsic->def.num_components;
   const unsigned base = nir_intrinsic_base(intrinsic);
   const unsigned component = nir_intrinsic_component(intrinsic);
   const nir_io_semantics semantics = nir_intrinsic_io_semantics(intrinsic);
   struct lco_varying_layout *layout = &ctx->program->varying_inputs;
   if (!lco_varying_is_mapped(semantics.location))
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "flat input exceeds the reviewed varying contract");
   const unsigned first_slot =
      layout->bases[semantics.location] * 4 +
      lco_varying_channel(layout, semantics.location) + component;
   if (lco_debug_enabled(LCO_DEBUG_FSSLOT))
      fprintf(stderr,
              "FSSLOT loc=%u base=%u ch=%u comp=%u slot=%u comps=%x\n",
              (unsigned)semantics.location, layout->bases[semantics.location],
              lco_varying_channel(layout, semantics.location), component,
              first_slot, layout->components[semantics.location]);
   if (!components || components > LCO_ISEL_MAX_COMPONENTS ||
       intrinsic->def.bit_size != 32 || base >= MAX_VARYING ||
       component + components > 4) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "flat input exceeds the reviewed varying contract");
   }

   struct lco_isel_value value = {
      .num_components = components,
      .bit_size = 32,
      .contiguity = components == 1 ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED,
   };
   for (unsigned i = 0; i < components; ++i) {
      const struct lco_index coefficient =
         lco_temp(ctx->program, LCO_REG_VGPR);
      value.components[i] = coefficient;
      if (!lco_build_load_sm_interp(&ctx->builder, coefficient,
                                    lco_fixed(LCO_REG_SGPR, 9),
                                    lco_constant(first_slot + i)) ||
          !lco_build_v_interp_mov_b32(&ctx->builder, coefficient,
                                      lco_fixed(LCO_REG_SGPR, 2),
                                      coefficient)) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build flat fragment input");
      }
   }

   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid flat fragment input SSA definition");
   }
   ctx->program->uses_interpolation = true;
   ctx->program->uses_flat_input = true;
   return LCO_SUCCESS;
}


/* gl_PrimitiveID in the fragment stage.  The geometry stage exports the
 * GS-written value into the flat varying plane, so the fragment read is the
 * plain flat coefficient load of that window: no interpolation math, the raw
 * 32-bit integer travels bit-exactly (the value is an i32, not a float, and
 * interp_mov passes it through unchanged).  Fail closed when the pipeline has
 * no geometry producer: the window would then hold undefined ring data and
 * the hardware primitive-id carrier for a GS-less draw is unreviewed. */
enum lco_status
lco_select_fragment_primitive_id(struct lco_isel_context *ctx,
                                 struct lco_index *result, char *error,
                                 size_t error_size)
{
   if (!result)
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_ARGUMENT,
                            "fragment primitive id requires an output index");
   if (!(ctx->options && ctx->options->pipeline.geometry_pipeline))
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "fragment primitive id requires a geometry stage producer");

   const struct lco_varying_layout *layout = &ctx->program->varying_inputs;
   if (!lco_varying_is_mapped(VARYING_SLOT_PRIMITIVE_ID) ||
       !(layout->slots & VARYING_BIT_PRIMITIVE_ID))
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "fragment primitive id has no varying window");

   const unsigned slot =
      layout->bases[VARYING_SLOT_PRIMITIVE_ID] * 4 +
      lco_varying_channel(layout, VARYING_SLOT_PRIMITIVE_ID);
   struct lco_index coefficient = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_load_sm_interp(&ctx->builder, coefficient,
                                 lco_fixed(LCO_REG_SGPR, 9),
                                 lco_constant(slot)) ||
       !lco_build_v_interp_mov_b32(&ctx->builder, coefficient,
                                   lco_fixed(LCO_REG_SGPR, 2),
                                   coefficient)) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to build the fragment primitive id");
   }
   *result = coefficient;
   ctx->program->uses_interpolation = true;
   ctx->program->uses_flat_input = true;
   return LCO_SUCCESS;
}


/* Build the per-attribute vertex fetch index.  Divisor zero keeps the
 * hardware vertex id; divisor one switches to the instance id VGPR; larger
 * divisors lower the instance id division into the reviewed multiply-high
 * sequence (same shape as the closed producer's
 * vertex-fetch-instanced capture). */
static enum lco_status
lco_build_vertex_fetch_index(struct lco_isel_context *ctx, unsigned base,
                             struct lco_index *index, char *error,
                             size_t error_size)
{
   if (!index)
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_ARGUMENT,
                            "vertex fetch index requires an output index");

   if (ctx->options &&
       (ctx->options->frontend.vertex_fetch_zero_mask & BITFIELD_BIT(base))) {
      return lco_materialize_vgpr(ctx, lco_constant(0), index, error,
                                  error_size);
   }

   if (ctx->options && base < 32 &&
       (ctx->options->frontend.vertex_instance_zero_mask & BITFIELD_BIT(base))) {
      /* Instance-rate broadcast (Vulkan divisor 0): the element never
       * advances and the descriptor base already names it, so the fetch
       * index is a constant zero (same materialization as a zero-masked
       * attribute, but the descriptor stays the real binding).  The divisor
       * array carries the real value, so a divisor of UINT32_MAX still
       * divides instead of aliasing a sentinel. */
      return lco_materialize_vgpr(ctx, lco_constant(0), index, error,
                                  error_size);
   }
   if (ctx->options && base < 32 &&
       (ctx->options->frontend.vertex_instance_rate_mask & BITFIELD_BIT(base))) {
      /* Instance-rate fetch, any divisor.  The element is baked into the
       * descriptor per instance-replay submission, so the index must stay
       * zero: computing instance_id / divisor (or the vertex id when the
       * divisor is 0) adds the element twice and walks the fetch past the
       * end of the descriptor window.  On the point-expansion pipeline that
       * walk faults the GPU (round 706: +21 VM faults, CPIPE quarantined).
       * The divisor array stays in the options for the reviewed division
       * sequence, which carrier tests still exercise directly. */
      return lco_materialize_vgpr(ctx, lco_constant(0), index, error,
                                  error_size);
   }
   const uint32_t divisor =
      ctx->options && ctx->options->frontend.vertex_instance_divisors
         ? ctx->options->frontend.vertex_instance_divisors[base] : 0;
   if (!divisor) {
      *index = lco_fixed(LCO_REG_VGPR, LCO_ABI_VERTEX_ID_VGPR);
      return LCO_SUCCESS;
   }
   ctx->program->uses_instance_id = true;
   if (divisor == 1) {
      *index = lco_fixed(LCO_REG_VGPR, LCO_ABI_INSTANCE_ID_VGPR);
      return LCO_SUCCESS;
   }

   const struct util_fast_udiv_info info =
      util_compute_fast_udiv_info(divisor, 32, 32);
   if (!info.multiplier || info.multiplier > UINT32_MAX)
      return lco_isel_error(error, error_size, LCO_ERROR_UNENCODABLE,
                            "vertex instance divisor is not encodable");

   struct lco_index value =
      lco_fixed(LCO_REG_VGPR, LCO_ABI_INSTANCE_ID_VGPR);
   if (info.pre_shift) {
      struct lco_index amount;
      struct lco_index shifted = lco_temp(ctx->program, LCO_REG_VGPR);
      enum lco_status status =
         lco_prepare_sop_source(ctx, lco_constant(info.pre_shift),
                                &amount, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      if (!lco_build_v_srl_b32(&ctx->builder, shifted, value, amount))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build vertex divisor pre-shift");
      value = shifted;
   }
   if (info.increment) {
      struct lco_index incremented = lco_temp(ctx->program, LCO_REG_VGPR);
      /* v_add_imm_u32 keeps the lane mask untouched; the two-definition
       * v_add_u32 form writes its carry into the lane mask and would mask
       * the immediately following vertex fetch ([HW] divisor=7 probe). */
      if (!lco_build_v_add_imm_u32(&ctx->builder, incremented, value,
                                   lco_constant(1)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build vertex divisor increment");
      value = incremented;
   }
   struct lco_index magic;
   enum lco_status status =
      lco_prepare_sop_source(ctx, lco_constant((uint32_t)info.multiplier),
                             &magic, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   struct lco_index multiplied = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mul_hi_u32(&ctx->builder, multiplied, value, magic))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to build vertex divisor multiply-high");
   value = multiplied;
   if (info.post_shift) {
      struct lco_index amount;
      struct lco_index shifted = lco_temp(ctx->program, LCO_REG_VGPR);
      enum lco_status status =
         lco_prepare_sop_source(ctx, lco_constant(info.post_shift),
                                &amount, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      if (!lco_build_v_srl_b32(&ctx->builder, shifted, value, amount))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build vertex divisor post-shift");
      value = shifted;
   }
   *index = value;
   return LCO_SUCCESS;
}


/* Fetch a 10_10_10_2 attribute through the R32_UINT descriptor and convert
 * it to the GL vertex-attribute float semantics in shader ALU. */
static enum lco_status
lco_select_packed_vertex_input(struct lco_isel_context *ctx,
                               struct lco_isel_value *value,
                               const struct lco_index *index,
                               const struct lco_index *descriptors,
                               enum lco_vertex_input_packed packed,
                               unsigned components, unsigned fetched,
                               char *error, size_t error_size)
{
   struct lco_index raw = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_load_v_buff_fmtdesc_c1(&ctx->builder, raw, *index,
                                         descriptors[0], lco_constant(0)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to build packed vertex fetch");

   const bool bgr = packed >= LCO_VERTEX_INPUT_BGR10A2_USCALED;
   const bool signed_channels =
      packed == LCO_VERTEX_INPUT_RGB10A2_SSCALED ||
      packed == LCO_VERTEX_INPUT_RGB10A2_SNORM ||
      packed == LCO_VERTEX_INPUT_BGR10A2_SSCALED ||
      packed == LCO_VERTEX_INPUT_BGR10A2_SNORM;
   const bool normalized =
      packed == LCO_VERTEX_INPUT_RGB10A2_UNORM ||
      packed == LCO_VERTEX_INPUT_RGB10A2_SNORM ||
      packed == LCO_VERTEX_INPUT_BGR10A2_UNORM ||
      packed == LCO_VERTEX_INPUT_BGR10A2_SNORM;
   uint32_t offsets[4];
   if (bgr) {
      offsets[0] = 20;
      offsets[1] = 10;
      offsets[2] = 0;
   } else {
      offsets[0] = 0;
      offsets[1] = 10;
      offsets[2] = 20;
   }
   offsets[3] = 30;
   static const uint32_t widths[4] = {10, 10, 10, 2};
   const float rgb_scale =
      signed_channels ? 1.0f / 511.0f : 1.0f / 1023.0f;
   const float alpha_scale = signed_channels ? 1.0f : 1.0f / 3.0f;
   struct lco_index scale_sources[2];
   struct lco_index minus_one;
   enum lco_status status =
      lco_prepare_sop_source(ctx, lco_constant(fui(rgb_scale)),
                             &scale_sources[0], error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   status = lco_prepare_sop_source(ctx, lco_constant(fui(alpha_scale)),
                                   &scale_sources[1], error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   status = lco_prepare_sop_source(ctx, lco_constant(fui(-1.0f)), &minus_one,
                                   error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   const unsigned count = MIN2(fetched, 4u);
   for (unsigned i = 0; i < count; ++i) {
      struct lco_index channel = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!(signed_channels
               ? lco_build_v_bfe_i32(&ctx->builder, channel, raw,
                                     lco_constant(offsets[i]),
                                     lco_constant(widths[i]))
               : lco_build_v_bfe_u32(&ctx->builder, channel, raw,
                                     lco_constant(offsets[i]),
                                     lco_constant(widths[i]))))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to extract packed vertex channel");
      if (!normalized) {
         if (!(signed_channels
                  ? lco_build_v_fcvt_f32_i32(&ctx->builder,
                                             value->components[i], channel)
                  : lco_build_v_fcvt_f32_u32(&ctx->builder,
                                             value->components[i], channel)))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to convert packed vertex channel");
         continue;
      }
      struct lco_index converted = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!(signed_channels
               ? lco_build_v_fcvt_f32_i32(&ctx->builder, converted, channel)
               : lco_build_v_fcvt_f32_u32(&ctx->builder, converted,
                                          channel)) ||
          !lco_build_v_mul_f32(&ctx->builder, value->components[i],
                               converted, scale_sources[i == 3]))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to normalize packed vertex channel");
      /* GL signed-normalized conversion clamps: the most negative code maps to
       * exactly -1.0 (max{c / (2^(b-1) - 1), -1}).  Without the clamp the
       * 2-bit alpha code 2 (sign-extended -2) came back as -2.0 where the
       * reference wants -1.0, and the 10-bit code -512 as -1.002.  The CTS
       * does exactly this in
       * framework/referencerenderer/rrVertexAttrib.cpp
       * readSnorm2101010RevClampOrder ("Clamped formats, GLES3-style
       * conversion: max{c / (2^(b-1) - 1), -1}").  Measured 2026-10-16 with
       * tmp/gl-regress-20261014/vtx-first-probe.c.  It is a no-op for the
       * unsigned-normalized codes, which are >= 0. */
      struct lco_index clamped = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_max_f32(&ctx->builder, clamped, value->components[i],
                               minus_one))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to clamp packed vertex channel");
      value->components[i] = clamped;
   }
   for (unsigned i = count; i < components; ++i) {
      /* GL default attribute components: (0,0,0,1). */
      value->components[i] = lco_constant(i == 3 ? 0x3f800000u : 0u);
   }
   value->contiguity = LCO_ISEL_CONTIGUITY_SCATTERED;
   return LCO_SUCCESS;
}


static unsigned
lco_coverage_position_base(const struct lco_program *program)
{
   return 2 * util_bitcount(program->ps_input_addr & 0x77);
}

static unsigned
lco_fragment_face_vgpr(const struct lco_program *program)
{
   unsigned position = program->uses_sample_mask ? lco_coverage_position_base(program) : 12;
   return position + (program->uses_frag_coord ? 4 : 0);
}

unsigned
lco_coverage_mask_vgpr(const struct lco_program *program)
{
   return lco_fragment_face_vgpr(program) + (program->uses_front_face ? 1 : 0);
}

enum lco_status
lco_select_fragment_front_face(struct lco_isel_context *ctx,
                               nir_intrinsic_instr *intrinsic,
                               char *error, size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_FRAGMENT) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "front face is only implemented for the fragment stage");
   }
   if (intrinsic->def.num_components != 1 ||
       (intrinsic->def.bit_size != 32 && intrinsic->def.bit_size != 1)) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "front-face input must be a scalar");
   }

   /* Closed-producer contract (LGGPU_DEBUG capture, 2026-09-12): the
    * fs_config0.in_enable bit 0x1000 delivers the primitive-face flag as
    * the next fragment-input VGPR after the enabled position streams
    * (x,y,z,w at bits 0x0f00), packed from v12.  Face reads compare the
    * stream against zero (v_cmp_lg_u32) exactly as the closed producer
    * does. */
   const unsigned slot = (unsigned)lco_flag_number_or(LCO_FLAG_FACE_SLOT, lco_fragment_face_vgpr(ctx->program));
   struct lco_index mask = lco_temp(ctx->program, LCO_REG_LANE_MASK);
   struct lco_index bit = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_cmp_lg_u32(&ctx->builder, mask,
                               lco_fixed(LCO_REG_VGPR, slot),
                               lco_constant(0)) ||
       !lco_build_v_select_b32(&ctx->builder, bit, lco_constant(UINT32_MAX),
                               lco_constant(0), mask)) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to read the face flag");
   }
   if (ctx->program->face_rules_keyed && ctx->program->face_always_front) {
      /* gl_FrontFacing is true for every fragment of a line or point
       * primitive (piglit polygon-mode-facing draws GL_LINE_LOOP and
       * GL_POINTS reference primitives whose fragments must be front-facing).
       * A polygon the rasterizer draws as lines or points keeps its
       * geometric face, which the hardware reports through the slot above,
       * so only the primitive kind is forced here. */
      struct lco_index forced = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_mov_imm_b32(&ctx->builder, forced, lco_constant(UINT32_MAX)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to force the front-facing flag");
      bit = forced;
   }
   ctx->program->uses_front_face = true;

   const struct lco_isel_value value = {
      .num_components = 1,
      .bit_size = intrinsic->def.bit_size,
      .components = { bit },
   };
   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid front-face SSA definition");
   }
   return LCO_SUCCESS;
}


enum lco_status
lco_preload_vertex_input_descriptors(struct lco_isel_context *ctx,
                                     nir_function_impl *impl, char *error,
                                     size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_VERTEX || !impl ||
       !ctx->builder.block)
      return LCO_SUCCESS;

   const bool vulkan =
      ctx->options && ctx->options->frontend.vertex_input_ordinal_is_location;
   const unsigned descriptor_slots = vulkan ? LCO_ABI_VK_VERTEX_ATTRIBUTE_SLOTS : 16;
   unsigned slots[LCO_ISEL_VERTEX_DESCRIPTOR_PREFETCH];
   unsigned slot_count = 0;
   const unsigned available =
      ARRAY_SIZE(ctx->vertex_descriptors) - ctx->vertex_descriptor_count;
   if (available < 2)
      return LCO_SUCCESS;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
         if (intrinsic->intrinsic != nir_intrinsic_load_input)
            continue;

         const unsigned base = nir_intrinsic_base(intrinsic);
         const nir_io_semantics semantics =
            nir_intrinsic_io_semantics(intrinsic);
         const unsigned attribute =
            semantics.location >= VERT_ATTRIB_GENERIC0
               ? semantics.location - VERT_ATTRIB_GENERIC0
               : semantics.location;
         const unsigned slot = vulkan ? attribute : base;
         if (slot >= descriptor_slots)
            continue;

         bool cached = false;
         for (unsigned i = 0; i < ctx->vertex_descriptor_count; ++i)
            cached |= ctx->vertex_descriptors[i].slot == slot;
         for (unsigned i = 0; i < slot_count; ++i)
            cached |= slots[i] == slot;
         if (cached || slot_count == available)
            continue;
         slots[slot_count++] = slot;
      }
   }

   /* Small input sets do not expose enough independent loads to pay for the
    * longer SGPR live ranges. Keep eager preloading for broader vertex layouts. */
   if (slot_count < 3)
      return LCO_SUCCESS;

   for (unsigned slot_index = 0; slot_index < slot_count; ++slot_index) {
      struct lco_isel_vertex_descriptor_entry *entry =
         &ctx->vertex_descriptors[ctx->vertex_descriptor_count];
      entry->slot = slots[slot_index];
      for (unsigned i = 0; i < ARRAY_SIZE(entry->descriptor); ++i)
         entry->descriptor[i] = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_load_root_record(
             &ctx->builder, entry->descriptor, 8,
             entry->slot * LCO_ABI_VK_VERTEX_ATTRIBUTE_STRIDE))
         return lco_isel_error(error, error_size,
                               lco_builder_failure(ctx),
                               "failed to preload a vertex descriptor");
      ++ctx->vertex_descriptor_count;
   }
   return LCO_SUCCESS;
}

enum lco_status
lco_select_load_input(struct lco_isel_context *ctx,
                      nir_intrinsic_instr *intrinsic, char *error,
                      size_t error_size)
{
   const nir_io_semantics load_semantics =
      nir_intrinsic_io_semantics(intrinsic);
   if (ctx->program->stage == MESA_SHADER_FRAGMENT) {
      if (load_semantics.location == VARYING_SLOT_FACE)
         return lco_select_fragment_front_face(ctx, intrinsic, error,
                                               error_size);
      return lco_select_fragment_flat_input(ctx, intrinsic, error,
                                            error_size);
   }
   if (ctx->program->stage == MESA_SHADER_GEOMETRY)
      return lco_select_gs_load_input(ctx, intrinsic, error, error_size);
   if (ctx->program->stage != MESA_SHADER_VERTEX)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "load_input is only implemented for graphics stages");
   if (!lco_is_zero_offset(intrinsic->src[0])) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "dynamic vertex input offset is not implemented");
   }

   const unsigned components = intrinsic->def.num_components;
   const unsigned base = nir_intrinsic_base(intrinsic);
   const nir_io_semantics semantics = nir_intrinsic_io_semantics(intrinsic);
   const unsigned attribute =
      semantics.location >= VERT_ATTRIB_GENERIC0
         ? semantics.location - VERT_ATTRIB_GENERIC0
         : semantics.location;
   /* GLSL 4.4 component-wise input linkage: the shader may read a slice of the
    * bound element's tuple, starting at component k (nir_intrinsic_component).
    * The hardware fetch always starts at the element's component 0, so the
    * selector fetches the tuple up to the last requested lane and hands back
    * lanes k..k+n-1; lanes past the bound element's component count keep the GL
    * (0,0,0,1) defaults.  dEQP-VK.glsl.440.linkage.varying.component.vert_in.*
    * is exactly this shape (24 in-scope cases) and used to be rejected here. */
   const unsigned component_offset = nir_intrinsic_component(intrinsic);
   const unsigned requested = component_offset + components;
   if (ctx->options && ctx->options->dump_ir)
      fprintf(stderr, "lco: vs-input loc=%u base=%u attr=%u comps=%u comp=%u\n",
              semantics.location, base, attribute, components, component_offset);
   if (!components || components > LCO_ISEL_MAX_COMPONENTS ||
       intrinsic->def.bit_size != 32 ||
       attribute >= LCO_ABI_VK_VERTEX_ATTRIBUTE_SLOTS || semantics.num_slots != 1 ||
       requested > LCO_ISEL_MAX_COMPONENTS) {
      return lco_isel_errorf(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "vertex input location %u is not a 1-4 component 32-bit attribute slice"
         " (components %u bit_size %u component %u num_slots %u)",
         semantics.location, components, intrinsic->def.bit_size,
         component_offset, semantics.num_slots);
   }

   /* Descriptor slot and driver-state lookups are keyed by the DRIVER
    * input ordinal, NOT by the NIR io_semantics location.  The two diverge
    * for the fixed-function vertex program: st maps gl_MultiTexCoord0 to
    * TGSI input index 1 (base=1) while its semantic location resolves to
    * 6, so a location-keyed descriptor slot read a zeroed table entry -
    * the fetch dereferenced base address 0 (MMU page fault per fragment)
    * and the texcoord came back as zero (texture sampled at texel (0,0)).
    * The gallium contract is that VS input i consumes pipe_vertex_element
    * i, i.e. base.  The Vulkan frontend has no such ordinal in the NIR
    * base (nir_lower_io leaves it 0) and indexes its attribute descriptor
    * table by the VkVertexInputAttributeDescription location, which
    * io_semantics encodes as VERT_ATTRIB_GENERIC0 + location; keying that
    * frontend by base made every attribute read descriptor slot 0
    * (dEQP-VK.geometry.emit regressed six cases after the mainline
    * merge). */
   const bool vulkan =
      ctx->options && ctx->options->frontend.vertex_input_ordinal_is_location;
   const unsigned descriptor_slot = vulkan ? attribute : base;
   const unsigned descriptor_slots = vulkan ? LCO_ABI_VK_VERTEX_ATTRIBUTE_SLOTS : 16;
   if (ctx->options && ctx->options->dump_ir)
      fprintf(stderr, "lco: vs-input loc=%u base=%u slot=%u comps=%u\n",
              semantics.location, base, descriptor_slot, components);

   if (descriptor_slot >= descriptor_slots) {
      /* Gallium's fixed-function draws can read beyond their bound table. */
      const nir_alu_type base_type =
         nir_alu_type_get_base_type(nir_intrinsic_dest_type(intrinsic));
      const bool integer_input =
         base_type == nir_type_int || base_type == nir_type_uint;
      struct lco_isel_value defaults = {
         .num_components = components,
         .bit_size = intrinsic->def.bit_size,
      };
      for (unsigned i = 0; i < components; ++i)
         defaults.components[i] =
            lco_constant(i == 3 ? (integer_input ? 1u : 0x3f800000u) : 0u);
      if (!lco_set_ssa(ctx, &intrinsic->def, defaults))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid default vertex input SSA definition");
      return LCO_SUCCESS;
   }

   if (ctx->options) {
      const struct lco_frontend_key *frontend = &ctx->options->frontend;
      if ((frontend->vertex_components || frontend->vertex_instance_divisors ||
           frontend->vertex_packed_formats) && descriptor_slot >= frontend->vertex_attribute_count)
         return lco_isel_errorf(error, error_size, LCO_ERROR_INVALID_ARGUMENT,
                                "vertex input slot %u exceeds the supplied attribute table (%u entries)",
                                descriptor_slot, frontend->vertex_attribute_count);
   }

   /* Reuse an entry-block preload when available. Its distinct SGPR window
    * lets other formatted fetches issue before this one completes. */
   struct lco_index descriptors[4];
   bool descriptor_preloaded = false;
   for (unsigned i = 0; i < ctx->vertex_descriptor_count; ++i) {
      const struct lco_isel_vertex_descriptor_entry *entry =
         &ctx->vertex_descriptors[i];
      if (entry->slot != descriptor_slot)
         continue;
      memcpy(descriptors, entry->descriptor, sizeof(descriptors));
      descriptor_preloaded = true;
      break;
   }
   if (!descriptor_preloaded) {
      for (unsigned i = 0; i < ARRAY_SIZE(descriptors); ++i)
         descriptors[i] = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_load_root_record(&ctx->builder, descriptors, 8,
                                descriptor_slot * LCO_ABI_VK_VERTEX_ATTRIBUTE_STRIDE))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build vertex descriptor load");
   }

   struct lco_isel_value value = {
      .num_components = components,
      .bit_size = intrinsic->def.bit_size,
   };
   /* Every lane the fetch may write needs a destination: a component slice
    * starts at k, so lanes 0..k+n-1 are live even though only n of them are
    * handed back. */
   for (unsigned i = 0; i < requested; ++i)
      value.components[i] = lco_temp(ctx->program, LCO_REG_VGPR);

   /* The GLSL shader declares up to vec4 inputs, but the bound vertex
    * element may provide fewer components.  Fetching c4 from a 2- or
    * 3-component format reads past the attribute stride (into the next
    * vertex), so cap the fetch at the element's component count and pad
    * the remaining lanes to the GL (0,0,0,1) defaults. */
   unsigned fetched = requested;
   if (ctx->options && ctx->options->frontend.vertex_components) {
      const unsigned bound = ctx->options->frontend.vertex_components[descriptor_slot];
      if (bound && bound < fetched)
         fetched = bound;
   }
   struct lco_instr *fetch = NULL;
   struct lco_index index;
   enum lco_status index_status =
      lco_build_vertex_fetch_index(ctx, descriptor_slot, &index, error, error_size);
   if (index_status != LCO_SUCCESS)
      return index_status;
   if (ctx->options && ctx->options->frontend.dynamic_vertex_stride) {
      /* The stride is draw state. A zero stride broadcasts element zero,
       * including when robust bounds checks and instance divisors are used. */
      const struct lco_index stride = lco_temp(ctx->program, LCO_REG_SGPR);
      const struct lco_index advancing = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      const struct lco_index selected = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_s_bfe_u32(&ctx->builder, stride, descriptors[1],
                               lco_constant(16), lco_constant(14)) ||
          !lco_build_v_cmp_lg_u32(&ctx->builder, advancing, lco_constant(0), stride) ||
          !lco_build_v_select_b32(&ctx->builder, selected, index, lco_constant(0), advancing))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to apply the dynamic vertex stride");
      index = selected;
   }
   const bool robust = ctx->options && ctx->options->pipeline.robust_vertex_access;
   struct lco_index in_bounds;
   if (robust) {
      struct lco_index counts[4];
      for (unsigned i = 0; i < ARRAY_SIZE(counts); ++i)
         counts[i] = lco_temp(ctx->program, LCO_REG_SGPR);
      const unsigned offset = LCO_ABI_VK_VERTEX_ATTRIBUTE_COUNT_OFFSET +
                              (descriptor_slot & ~3u) * sizeof(uint32_t);
      in_bounds = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      const struct lco_index safe_index = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_load_root_record(&ctx->builder, counts, 8,
                                offset) ||
          !lco_build_v_cmp_lt_u32(&ctx->builder, in_bounds, index,
                                  counts[descriptor_slot % 4]) ||
          !lco_build_v_select_b32(&ctx->builder, safe_index, index,
                                  lco_constant(0), in_bounds))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to bound a vertex input fetch");
      index = safe_index;
   }
   const enum lco_vertex_input_packed packed =
      ctx->options && ctx->options->frontend.vertex_packed_formats
         ? (enum lco_vertex_input_packed)ctx->options->frontend.vertex_packed_formats[descriptor_slot]
         : LCO_VERTEX_INPUT_DEFAULT;
   const nir_alu_type base_type =
      nir_alu_type_get_base_type(nir_intrinsic_dest_type(intrinsic));
   const uint32_t one = base_type == nir_type_int || base_type == nir_type_uint ?
      1u : 0x3f800000u;
   if (packed >= LCO_VERTEX_INPUT_64BIT_R &&
       packed <= LCO_VERTEX_INPUT_64BIT_RGBA) {
      const unsigned words = 2 * (packed - LCO_VERTEX_INPUT_64BIT_R + 1);
      const unsigned first_word = component_offset + (semantics.high_dvec2 ? 4 : 0);
      for (unsigned i = 0; i < components; ++i) {
         const unsigned word = first_word + i;
         if (word >= words) {
            value.components[i] = lco_constant(0);
            continue;
         }
         if (!lco_build_load_v_buff_fmtdesc_c1(&ctx->builder, value.components[i],
                                              index, descriptors[0],
                                              lco_constant(word * 4)))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to fetch a 64-bit vertex word");
      }
      value.contiguity = LCO_ISEL_CONTIGUITY_SCATTERED;
      goto finish;
   }
   if (packed >= LCO_VERTEX_INPUT_FLOAT16_R &&
       packed <= LCO_VERTEX_INPUT_FLOAT16_RGBA) {
      const unsigned channels = packed - LCO_VERTEX_INPUT_FLOAT16_R + 1;
      for (unsigned i = 0; i < components; ++i) {
         const unsigned channel = component_offset + i;
         if (channel >= channels) {
            value.components[i] = lco_constant(channel == 3 ? one : 0);
            continue;
         }
         const struct lco_index raw = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_load_v_buff_fmtdesc_c1(&ctx->builder, raw, index,
                                              descriptors[0],
                                              lco_constant(channel * 2)) ||
             !lco_build_v_fcvt_f32_f16(&ctx->builder, value.components[i], raw))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to fetch a half-float vertex channel");
      }
      value.contiguity = LCO_ISEL_CONTIGUITY_SCATTERED;
      goto finish;
   }
   if (packed == LCO_VERTEX_INPUT_RGB8 ||
       packed == LCO_VERTEX_INPUT_RGB16) {
      const unsigned bytes = packed == LCO_VERTEX_INPUT_RGB8 ? 1 : 2;
      for (unsigned i = 0; i < components; ++i) {
         const unsigned channel = component_offset + i;
         if (channel == 3) {
            value.components[i] = lco_constant(one);
         } else if (!lco_build_load_v_buff_fmtdesc_c1(
                       &ctx->builder, value.components[i], index,
                       descriptors[0], lco_constant(channel * bytes))) {
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to fetch an RGB vertex channel");
         }
      }
      value.contiguity = LCO_ISEL_CONTIGUITY_SCATTERED;
      goto finish;
   }
   if (packed != LCO_VERTEX_INPUT_DEFAULT) {
      /* Packed carriers (R10G10B10A2, packed 8888, ...) decode a fixed tuple
       * shape; a component slice of one has no reviewed decode yet. */
      if (component_offset != 0)
         return lco_isel_error(
            error, error_size, LCO_ERROR_UNSUPPORTED,
            "component-wise vertex input is not implemented for packed formats");
      enum lco_status status =
         lco_select_packed_vertex_input(ctx, &value, &index, descriptors,
                                        packed, components, fetched, error,
                                        error_size);
      if (status != LCO_SUCCESS)
         return status;
      goto finish;
   }
   switch (fetched) {
   case 1:
      fetch = lco_build_load_v_buff_fmtdesc_c1(
         &ctx->builder, value.components[0], index, descriptors[0],
         lco_constant(0));
      break;
   case 2:
      fetch = lco_build_load_v_buff_fmtdesc_c2(
         &ctx->builder, value.components[0], value.components[1], index,
         descriptors[0], lco_constant(0));
      break;
   case 3:
      fetch = lco_build_load_v_buff_fmtdesc_c3(
         &ctx->builder, value.components[0], value.components[1],
         value.components[2], index, descriptors[0], lco_constant(0));
      break;
   default:
      fetch = lco_build_load_v_buff_fmtdesc_c4(
         &ctx->builder, value.components[0], value.components[1],
         value.components[2], value.components[3], index, descriptors[0],
         lco_constant(0));
      break;
   }

   if (!fetch)
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to build vertex input fetch");
   for (unsigned i = fetched; i < requested; ++i)
      value.components[i] = lco_constant(i == 3 ? one : 0);
   /* Hand back the requested slice; the lanes were fetched into element order,
    * so the copy runs forward into lower indices and never reads a lane it has
    * already overwritten. */
   for (unsigned i = 0; i < components; ++i)
      value.components[i] = value.components[component_offset + i];
   value.contiguity = component_offset == 0 && fetched == components ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED;
finish:
   if (robust) {
      for (unsigned i = 0; i < components; ++i) {
         const struct lco_index component = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_select_b32(&ctx->builder, component, value.components[i],
                                     lco_constant(0), in_bounds))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to zero an out-of-bounds vertex input");
         value.components[i] = component;
      }
      value.contiguity = LCO_ISEL_CONTIGUITY_SCATTERED;
   }
   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid vertex input SSA definition");
   }

   ctx->program->uses_vertex_inputs = true;
   return LCO_SUCCESS;
}


enum lco_status
lco_select_load_color0(struct lco_isel_context *ctx,
                       nir_intrinsic_instr *intrinsic, char *error,
                       size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_FRAGMENT ||
       intrinsic->def.num_components != 4 || intrinsic->def.bit_size != 32)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "load_color0 requires a 32-bit fragment vec4");

   struct lco_isel_value value = {
      .num_components = 4,
      .bit_size = 32,
      .contiguity = LCO_ISEL_CONTIGUITY_SCATTERED,
   };
   const struct lco_index barycentric[2] = {
      lco_fixed(LCO_REG_VGPR, 2),
      lco_fixed(LCO_REG_VGPR, 3),
   };
    const bool flat = ctx->options && ctx->options->pipeline.flatshade_color;
    const struct lco_varying_layout *layout = &ctx->program->varying_inputs;
    const unsigned col0_slot =
       layout->bases[VARYING_SLOT_COL0] * 4 +
       lco_varying_channel(layout, VARYING_SLOT_COL0);
    for (unsigned i = 0; i < 4; ++i) {
       const struct lco_index coefficient =
          lco_temp(ctx->program, LCO_REG_VGPR);
       value.components[i] =
          flat ? coefficient : lco_temp(ctx->program, LCO_REG_VGPR);
       if (!lco_build_load_sm_interp(&ctx->builder, coefficient,
                                     lco_fixed(LCO_REG_SGPR, 9),
                                     lco_constant(col0_slot + i)) ||
           (flat ? !lco_build_v_interp_mov_b32(
                      &ctx->builder, coefficient,
                      lco_fixed(LCO_REG_SGPR, 2), coefficient)
                 : (!lco_build_v_interp_1_f32(
                       &ctx->builder, value.components[i], barycentric[0],
                       coefficient) ||
                    !lco_build_v_interp_2_f32(
                       &ctx->builder, value.components[i], barycentric[1],
                       coefficient))))
          return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                "failed to build color interpolation");
    }

    if (!lco_set_ssa(ctx, &intrinsic->def, value))
       return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                             "invalid load_color0 SSA definition");
    ctx->program->uses_interpolation = true;
    if (flat)
       ctx->program->uses_flat_input = true;
    else
       ctx->program->uses_plain_persp = true;
    return LCO_SUCCESS;
}


enum lco_status
lco_select_barycentric_pixel(struct lco_isel_context *ctx,
                             nir_intrinsic_instr *intrinsic, char *error,
                             size_t error_size)
{
   const enum glsl_interp_mode mode =
      nir_intrinsic_interp_mode(intrinsic);
   if (ctx->program->stage != MESA_SHADER_FRAGMENT ||
       intrinsic->def.num_components != 2 || intrinsic->def.bit_size != 32 ||
       (mode != INTERP_MODE_NONE && mode != INTERP_MODE_SMOOTH &&
        mode != INTERP_MODE_NOPERSPECTIVE)) {
      /* The guard above rejects FLAT as well; a flat input arrives through
       * the ordinary input load, not the barycentric intrinsic, so the
       * diagnostic must not claim flat is accepted here. */
      return lco_isel_error(
         error, error_size, LCO_ERROR_UNSUPPORTED,
         "only 32-bit smooth and noperspective pixel barycentrics are implemented");
   }

   /* Closed-producer captures decode the interpolation carriers per stream
    * (probe-results/lg200-fragment-input-msaa-centroid/, disassembled with
    * the open v2 codec): perspective reads use the v2/v3 pair, perspective
    * centroid requests the dedicated v4/v5 pair, non-perspective reads
    * v8/v9, and non-perspective centroid v10/v11.  The interpolator only
    * computes the centroid pairs when fs_config0.in_enable carries their
    * stream bits (0x4 / 0x40, lco_select_nir.c), so selecting the pair here
    * and the bit there are one contract; rounds 166/195 showed that
    * swapping the pair alone leaves the rasterizer on the pixel-centre
    * stream. The coverage layout packs the ordinary pair first, followed
    * by the centroid pair when requested. */
   const bool centroid =
      intrinsic->intrinsic == nir_intrinsic_load_barycentric_centroid;
   const unsigned stream = (mode == INTERP_MODE_NOPERSPECTIVE ? 5 : 1) + centroid;
   const unsigned preceding = ctx->program->uses_sample_mask ? ctx->program->ps_input_addr : 0x77;
   const unsigned base = 2 * util_bitcount(preceding & BITFIELD_MASK(stream) & 0x77);
   if (mode == INTERP_MODE_NOPERSPECTIVE) {
      if (centroid)
         ctx->program->uses_centroid_linear = true;
      else
         ctx->program->uses_plain_linear = true;
   } else {
      if (centroid)
         ctx->program->uses_centroid_persp = true;
      else
         ctx->program->uses_plain_persp = true;
   }
   const struct lco_isel_value value = {
      .num_components = 2,
      .bit_size = 32,
      .components = {
         lco_fixed(LCO_REG_VGPR, base),
         lco_fixed(LCO_REG_VGPR, base + 1),
      },
   };
   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid barycentric SSA definition");
   }

   ctx->program->uses_interpolation = true;
   return LCO_SUCCESS;
}


enum lco_status
lco_select_load_frag_coord(struct lco_isel_context *ctx,
                           nir_intrinsic_instr *intrinsic, char *error,
                           size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_FRAGMENT ||
       intrinsic->def.num_components != 4 || intrinsic->def.bit_size != 32) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "load_frag_coord requires a 32-bit fragment vec4");
   }

   const unsigned base = ctx->program->uses_sample_mask ? lco_coverage_position_base(ctx->program) : 12;
   const unsigned mask = ctx->program->frag_coord_input_mask;
   const struct lco_isel_value value = {
      .num_components = 4,
      .bit_size = 32,
      .components = {
         lco_fixed(LCO_REG_VGPR, base),
         lco_fixed(LCO_REG_VGPR, base + 1),
         lco_fixed(LCO_REG_VGPR, base + (mask == BITFIELD_BIT(2) ? 0 : 2)),
         lco_fixed(LCO_REG_VGPR, base + 3),
      },
   };
   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid fragment-coordinate SSA definition");
   }
   ctx->program->uses_frag_coord = true;
   return LCO_SUCCESS;
}


enum lco_status
lco_select_load_sample_id(struct lco_isel_context *ctx,
                          nir_intrinsic_instr *intrinsic, char *error,
                          size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_FRAGMENT ||
       intrinsic->def.num_components != 1 || intrinsic->def.bit_size != 32) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "load_sample_id requires a 32-bit fragment scalar");
   }

   /* Per-sample invocations carry a one-bit coverage mask in the fixed
    * mask VGPR; the sample id is ctz(mask). */
   const struct lco_index mask =
      lco_fixed(LCO_REG_VGPR, lco_coverage_mask_vgpr(ctx->program));
   struct lco_index slot = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_ctz_u32(&ctx->builder, slot, mask)) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to build the sample-id ctz");
   }
   /* Only the 4x pipelines have permuted slots; a 1x pipeline's single
    * invocation always reports sample 0. */
   struct lco_index id = slot;
   if (ctx->options && ctx->options->pipeline.multisample) {
      enum lco_status id_status =
         lco_remap_vulkan_sample(ctx, slot, true, &id, error, error_size);
      if (id_status != LCO_SUCCESS)
         return id_status;
   }
   const struct lco_isel_value value = {
      .num_components = 1,
      .bit_size = 32,
      .components = { id },
   };
   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid sample-id SSA definition");
   }
   ctx->program->uses_sample_mask = true;
   return LCO_SUCCESS;
}


enum lco_status
lco_select_load_sample_mask(struct lco_isel_context *ctx,
                            nir_intrinsic_instr *intrinsic, char *error,
                            size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_FRAGMENT ||
       intrinsic->def.num_components != 1 || intrinsic->def.bit_size != 32) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "load_sample_mask_in requires a 32-bit fragment scalar");
   }

   const struct lco_isel_value value = {
      .num_components = 1,
      .bit_size = 32,
      .components = {
         lco_fixed(LCO_REG_VGPR,
                   lco_coverage_mask_vgpr(ctx->program)),
      },
   };
   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid sample-mask SSA definition");
   }
   ctx->program->uses_sample_mask = true;
   return LCO_SUCCESS;
}


enum lco_status
lco_select_interpolated_input(struct lco_isel_context *ctx,
                              nir_intrinsic_instr *intrinsic, char *error,
                              size_t error_size)
{
   struct lco_isel_value barycentric;
   if (ctx->program->stage != MESA_SHADER_FRAGMENT ||
       !lco_get_ssa(ctx, intrinsic->src[0].ssa, &barycentric) ||
       barycentric.num_components != 2 || barycentric.bit_size != 32 ||
       !lco_is_zero_offset(intrinsic->src[1])) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "interpolated input requires reviewed pixel barycentrics and zero offset");
   }

    const unsigned components = intrinsic->def.num_components;
    const unsigned base = nir_intrinsic_base(intrinsic);
    const unsigned component = nir_intrinsic_component(intrinsic);
    const nir_io_semantics semantics = nir_intrinsic_io_semantics(intrinsic);
    struct lco_varying_layout *layout = &ctx->program->varying_inputs;
    if (!lco_varying_is_mapped(semantics.location))
       return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                             "interpolated input exceeds the reviewed varying contract");
    const bool flat =
       layout->modes[semantics.location] == INTERP_MODE_FLAT;
    if (flat)
       ctx->program->uses_flat_input = true;
    const unsigned first_slot =
       layout->bases[semantics.location] * 4 +
       lco_varying_channel(layout, semantics.location) + component;
    if (lco_debug_enabled(LCO_DEBUG_DCH) &&
        semantics.location >= VARYING_SLOT_CLIP_DIST0 &&
        semantics.location <= VARYING_SLOT_CULL_DIST1)
       fprintf(stderr, "DCH fs loc=%u base=%u vchan=%u slot=%u\n",
               (unsigned)semantics.location,
               layout->bases[semantics.location],
               lco_varying_channel(layout, semantics.location), first_slot);
    if (!components || components > LCO_ISEL_MAX_COMPONENTS ||
        intrinsic->def.bit_size != 32 || base >= MAX_VARYING ||
        component + components > 4) {
       return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                             "interpolated input exceeds the reviewed varying contract");
    }

    struct lco_isel_value value = {
       .num_components = components,
       .bit_size = 32,
       .contiguity = components == 1 ? LCO_ISEL_CONTIGUITY_LINEAR : LCO_ISEL_CONTIGUITY_SCATTERED,
    };
    /* Issue the independent coefficient loads for this varying together.
     * Keep both interpolation phases together for each channel. */
    struct lco_index coefficients[4];
    for (unsigned i = 0; i < components; ++i) {
       coefficients[i] = lco_temp(ctx->program, LCO_REG_VGPR);
       if (!lco_build_load_sm_interp(&ctx->builder, coefficients[i],
                                     lco_fixed(LCO_REG_SGPR, 9),
                                     lco_constant(first_slot + i)))
          return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                "failed to load interpolation coefficient");
    }
    for (unsigned i = 0; i < components; ++i) {
       const struct lco_index coefficient = coefficients[i];
       value.components[i] =
          flat ? coefficient : lco_temp(ctx->program, LCO_REG_VGPR);
       if (flat ? !lco_build_v_interp_mov_b32(
                      &ctx->builder, coefficient,
                      lco_fixed(LCO_REG_SGPR, 2), coefficient)
                 : (!lco_build_v_interp_1_f32(
                       &ctx->builder, value.components[i],
                       barycentric.components[0], coefficient) ||
                    !lco_build_v_interp_2_f32(
                       &ctx->builder, value.components[i],
                       barycentric.components[1], coefficient))) {
          return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                "failed to build interpolated input");
       }
    }
    if (ctx->debug_coords_wanted < 0)
       ctx->debug_coords_wanted = lco_debug_enabled(LCO_DEBUG_COORDS);
    if (ctx->debug_coords_wanted && first_slot >= 4) {
       for (unsigned k = 0; k < 4; ++k)
          ctx->debug_coords[k] =
             k < components ? value.components[k] : lco_constant(0);
       ctx->debug_coords_valid = true;
    }

   if (!lco_set_ssa(ctx, &intrinsic->def, value)) {
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid interpolated input SSA definition");
   }
   return LCO_SUCCESS;
}


unsigned
lco_position_scale_steps(void)
{
   const char *env = lco_flag_value(LCO_FLAG_POS_SCALE);
   if (!env || !*env)
      return 0;
   const float scale = strtof(env, NULL);
   if (!(scale > 0.0f) || scale >= 1.0f)
      return 0;
   unsigned steps = 0;
   for (float s = scale; s < 0.99f && steps < 16; s *= 2.0f)
      steps++;
   return steps;
}

enum lco_status
lco_emit_vertex_output(struct lco_isel_context *ctx,
                       struct lco_isel_value value, unsigned channel_count,
                       uint16_t offset, unsigned first_channel,
                       unsigned scale_steps, char *error, size_t error_size)
{
   struct lco_index sources[4];
   for (unsigned i = 0; i < 4; ++i) {
      sources[i] =
         i < value.num_components ? value.components[i] : lco_constant(0);
   }

   /* The packed export form takes ONE aligned VGPR quad (VJ8), so the four
    * sources have to come from a *group definition* - a run of consecutive
    * temporaries that one tuple instruction defines (a vec4 load, a parallel
    * copy) and the allocator therefore places as an aligned quad.  Four
    * unrelated values the allocator merely happened to place side by side are
    * consecutive but not necessarily aligned, and the packer then rejects the
    * shader ("siowrrot_imm_c4 requires four aligned VGPRs"); the divergent-mask
    * emission produces exactly that shape, because a merge leaves four separate
    * values behind.  The parallel copy below is the group definition. */
   bool tuple =
      lco_isel_value_is_linear(ctx, &value) &&
      sources[0].kind == LCO_INDEX_TEMP &&
                !sources[0].modifiers &&
                sources[0].reg_class == LCO_REG_VGPR;
   for (unsigned i = 1; i < 4 && tuple; ++i)
      tuple = sources[i].kind == LCO_INDEX_TEMP && !sources[i].modifiers &&
              sources[i].reg_class == LCO_REG_VGPR &&
              sources[i].value == sources[0].value + i;
   bool copy_required = !tuple || scale_steps > 0;
   struct lco_index scaled_sources[4];
   for (unsigned i = 0; i < 4; ++i) {
      scaled_sources[i] = sources[i];
      for (unsigned s = 0; s < scale_steps; ++s) {
         struct lco_index src_reg;
         enum lco_status st = lco_prepare_vop_source(
            ctx, scaled_sources[i], &src_reg, error, error_size);
         if (st != LCO_SUCCESS)
            return st;
         struct lco_index t = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_mul_f32(&ctx->builder, t, src_reg,
                                  lco_constant(UINT32_C(0x3f000000)))) {
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to build vertex output scale");
         }
         scaled_sources[i] = t;
      }
   }
   for (unsigned i = 0; i < 4; ++i) {
      copy_required |= !lco_is_vgpr_value(sources[i]);
      if (!lco_is_vop_source(sources[i]) &&
          sources[i].kind != LCO_INDEX_CONSTANT) {
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "vertex output cannot be copied to a VGPR tuple");
      }
   }
   if (copy_required) {
      struct lco_isel_value tuple = {
         .num_components = 4,
         .bit_size = 32,
      };
      for (unsigned i = 0; i < 4; ++i)
         tuple.components[i] = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_p_parallelcopy4(
             &ctx->builder, tuple.components[0], tuple.components[1],
             tuple.components[2], tuple.components[3], scaled_sources[0],
             scaled_sources[1], scaled_sources[2], scaled_sources[3])) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build vertex output tuple copy");
      }
      value = tuple;
   }

   /* The closed LGC exports size the varying coefficient region with the
    * channum field: interpolation-centroid (two smooth varyings) writes
    * channum(8) at chan(0) and chan(4), interpolation-flat (four varying
    * groups) channum(16) at chan(0/4/8).  A per-tuple width of four left
    * channels 4-7 outside the coefficient window, so the interpolator
    * returned garbage for every varying beyond the first. */
   if (!lco_build_siowrrot_imm_c4(
          &ctx->builder, value.components[0], value.components[1],
          value.components[2], value.components[3], lco_constant(0),
          lco_constant(channel_count), lco_constant(offset),
          lco_constant(first_channel))) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to build vertex output");
   }
   return LCO_SUCCESS;
}


enum lco_status
lco_emit_vertex_scalar_output(struct lco_isel_context *ctx,
                              struct lco_index value,
                              unsigned channel_count, uint16_t offset,
                              unsigned first_channel, char *error,
                              size_t error_size)
{
   struct lco_index source;
   enum lco_status status =
      lco_materialize_vgpr(ctx, value, &source, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   if (!lco_build_siowrrot_imm(
          &ctx->builder, source, lco_constant(0),
          lco_constant(channel_count), lco_constant(offset),
          lco_constant(first_channel))) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to build scalar vertex output");
   }
   return LCO_SUCCESS;
}


enum lco_status
lco_xfb_payload_descriptor(struct lco_isel_context *ctx, unsigned buffer,
                           struct lco_index descriptor[4], char *error,
                           size_t error_size)
{
   if (buffer > 3)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "xfb buffer index out of range");
   if (ctx->xfb_descriptor_loaded_mask & (1u << buffer)) {
      memcpy(descriptor, ctx->xfb_descriptors[buffer],
             sizeof(ctx->xfb_descriptors[buffer]));
      return LCO_SUCCESS;
   }
   for (unsigned i = 0; i < 4; ++i)
      descriptor[i] = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_load_root_record(&ctx->builder, descriptor, LCO_ABI_CONST_ROOT_LO,
                             LCO_ABI_XFB_PAYLOAD_DESCRIPTOR_OFFSET + buffer * LCO_ABI_XFB_DESCRIPTOR_STRIDE)) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to load the xfb payload descriptor");
   }
   memcpy(ctx->xfb_descriptors[buffer], descriptor,
          sizeof(ctx->xfb_descriptors[buffer]));
   ctx->xfb_descriptor_loaded_mask |= 1u << buffer;
   return LCO_SUCCESS;
}


/* VS-direct xfb (doc 74 C.3, LOONGGPU_DELTA): for every nir->xfb_info
 * output matching this store_output, emit store_v_buff_b32 of the
 * component into the transform-feedback buffer itself (the per-buffer
 * descriptors at the VS const-table xfb slots) at vertex_id * stride +
 * record offset.  The SS-stage copy loop is not used: scalar flat loads
 * inside a loop hang the ring ([HW] xfb_probe round 38), and the vertex
 * stage's own stores are proven, so the open driver writes the records
 * directly. */
/* The per-output XFB stores: descriptor/address state is loop-local. */
static enum lco_status
lco_emit_xfb_output_stores(struct lco_isel_context *ctx,
                           const struct nir_xfb_info *xfb,
                           unsigned location, unsigned component,
                           unsigned write_mask,
                           const struct lco_isel_value *value, char *error,
                           size_t error_size)
{
struct lco_index descriptor[4];
struct lco_index address = {0};
struct lco_index xfb_lane_ok = {0};
bool xfb_lane_ok_valid = false;
bool address_built = false;
unsigned address_buffer = 0;
for (unsigned o = 0; o < xfb->output_count; ++o) {
   const nir_xfb_output_info *out = &xfb->outputs[o];
   if (out->location != location || out->data_is_16bit)
      continue;
   if (!address_built || out->buffer != address_buffer) {
      /* address = vertex_id * stride (bytes); the per-record offsets
       * ride the store immediate. */
      /* nir_gather_xfb_info stores the stride in bytes already
       * (xfb_stride * 4 at nir_gather_xfb_info.c:450). */
      const uint32_t stride_bytes =
         (uint32_t)xfb->buffers[out->buffer].stride;
      struct lco_index stride;
      enum lco_status status = lco_materialize_vgpr(
         ctx, lco_constant(stride_bytes), &stride, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      /* address = vertex_id * stride_bytes (the per-record offsets
       * ride the store immediates).  The vertex id is the per-lane v0
       * captured at entry ([HW] xfb_probe round 41: one padded wave,
       * per-lane v0 = vertex id; the fetch indexes element v0 per
       * lane; s1 is a scalar launch index, not the vertex id). */
      /* record_id = v0 - record_base: non-indexed draws with a
       * nonzero start carry that start in v0, while the XFB records
       * always begin at the current buffer offset. */
      struct lco_index record_base = lco_temp(ctx->program,
                                              LCO_REG_SGPR);
      struct lco_index base_dummy[3];
      for (unsigned d = 0; d < 3; ++d)
         base_dummy[d] = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_load_s_flat_w4(
             &ctx->builder, record_base, base_dummy[0], base_dummy[1],
             base_dummy[2],
             lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO),
             lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO + 1),
             lco_constant(LCO_ABI_XFB_RECORD_BASE_OFFSET))) {
         return lco_isel_error(error, error_size,
                               lco_builder_failure(ctx),
                               "failed to load the xfb record base");
      }
      struct lco_index record_base_vgpr = lco_temp(ctx->program,
                                                    LCO_REG_VGPR);
      enum lco_status base_status = lco_materialize_vgpr(
         ctx, record_base, &record_base_vgpr, error, error_size);
      if (base_status != LCO_SUCCESS)
         return base_status;
      struct lco_index record_id = lco_temp(ctx->program,
                                            LCO_REG_VGPR);
      struct lco_index record_carry = lco_temp(ctx->program,
                                               LCO_REG_LANE_MASK);
      if (!ctx->xfb_vertex_id_valid ||
          !lco_build_v_sub_u32(&ctx->builder, record_id, record_carry,
                               ctx->xfb_vertex_id, record_base_vgpr)) {
         return lco_isel_error(error, error_size,
                               lco_builder_failure(ctx),
                               "failed to build the xfb record id");
      }
      address = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_mul_u32(&ctx->builder, address, record_id,
                               stride)) {
         return lco_isel_error(error, error_size,
                               lco_builder_failure(ctx),
                               "failed to build the xfb address");
      }
      /* Store guard: the padded wave's out-of-range lanes carry a
       * garbage per-lane v0 for some workloads and their stores
       * issue to garbage VAs, faulting the GPU ([HW] max-varyings
       * protection faults).  The per-draw record count (packed by
       * the driver at const_root + 0x160) selects a safe address for
       * those lanes: their vertex fetch is descriptor-size-gated
       * and returns the clamped first element, so the redirected
       * store rewrites record 0 with the same data (invisible). */
      {
         struct lco_index count_dummy[3];
         struct lco_index count = lco_temp(ctx->program,
                                           LCO_REG_SGPR);
         for (unsigned d = 0; d < 3; ++d)
            count_dummy[d] = lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_build_load_s_flat_w4(
                &ctx->builder, count, count_dummy[0], count_dummy[1],
                count_dummy[2],
                lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO),
                lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO + 1),
                lco_constant(LCO_ABI_XFB_RECORD_COUNT_OFFSET))) {
            return lco_isel_error(error, error_size,
                                  lco_builder_failure(ctx),
                                  "failed to load the xfb record count");
         }
         struct lco_index lane_ok = lco_temp(ctx->program,
                                             LCO_REG_LANE_MASK);
         if (!lco_build_v_cmp_lt_u32(&ctx->builder, lane_ok,
                                     record_id, count)) {
            return lco_isel_error(error, error_size,
                                  lco_builder_failure(ctx),
                                  "failed to build the xfb lane guard");
         }
         struct lco_index safe = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_mov_imm_b32(&ctx->builder, safe,
                                      lco_constant(0))) {
            return lco_isel_error(error, error_size,
                                  lco_builder_failure(ctx),
                                  "failed to build the xfb safe address");
         }
         struct lco_index selected = lco_temp(ctx->program,
                                              LCO_REG_VGPR);
         if (!lco_build_v_select_b32(&ctx->builder, selected, address,
                                     safe, lane_ok)) {
            return lco_isel_error(error, error_size,
                                  lco_builder_failure(ctx),
                                  "failed to select the xfb address");
         }
         address = selected;
         /* The redirect alone is not enough once the driver keeps the
          * full raster: the extra lanes carry real vertex data and
          * would rewrite record 0.  Keep the lane predicate so the
          * stores of those lanes can be masked out below. */
         xfb_lane_ok = lane_ok;
         xfb_lane_ok_valid = true;
      }
      enum lco_status desc_status = lco_xfb_payload_descriptor(
         ctx, out->buffer, descriptor, error, error_size);
      if (desc_status != LCO_SUCCESS)
         return desc_status;
      address_buffer = out->buffer;
      address_built = true;
   }
   unsigned component_mask = out->component_mask;
   struct lco_index store_data[4];
   uint32_t store_imm[4];
   unsigned store_count = 0;
   while (component_mask) {
      const unsigned c = u_bit_scan(&component_mask);
      if (c < component || c >= component + value->num_components ||
          !(write_mask & BITFIELD_BIT(c - component)))
         continue;
      struct lco_index data;
      enum lco_status status = lco_materialize_vgpr(
         ctx, value->components[c - component], &data, error,
         error_size);
      if (status != LCO_SUCCESS)
         return status;
      if (ctx->xfb_diag_wanted < 0)
         ctx->xfb_diag_wanted = lco_debug_enabled(LCO_DEBUG_XFB_DIAG);
      if (ctx->xfb_diag_wanted && c == component) {
         /* Lane table: four dwords per lane at +0x800 + v0_cap*64
          * (non-overlapping rows): the s1 and v0 entry captures, then
          * the store-point raw s1 and v0. */
         struct lco_index diag[4];
         diag[0] = ctx->xfb_s1_diag;
         diag[1] = ctx->xfb_vertex_id;
         enum lco_status dstatus = lco_materialize_vgpr(
            ctx, lco_fixed(LCO_REG_SGPR, 1), &diag[2], error,
            error_size);
         if (dstatus == LCO_SUCCESS)
            dstatus = lco_materialize_vgpr(
               ctx, lco_fixed(LCO_REG_VGPR, LCO_ABI_VERTEX_ID_VGPR),
               &diag[3], error, error_size);
         if (dstatus != LCO_SUCCESS)
            return dstatus;
         struct lco_index diag_row = lco_temp(ctx->program,
                                              LCO_REG_VGPR);
         if (!lco_build_v_mul_u32(&ctx->builder, diag_row,
                                  ctx->xfb_vertex_id,
                                  lco_constant(64))) {
            return lco_isel_error(error, error_size,
                                  lco_builder_failure(ctx),
                                  "failed to build the xfb diag row");
         }
         for (unsigned d = 0; d < 4; ++d) {
            if (!lco_build_store_v_buff_b32(&ctx->builder, diag[d],
                                            diag_row, descriptor[0],
                                            lco_constant(0x800 + 4 * d))) {
               return lco_isel_error(error, error_size,
                                     lco_builder_failure(ctx),
                                     "failed to build the xfb diag");
            }
         }
         if (ctx->xfb_diag_wanted > 1 ||
             (ctx->xfb_diag_wanted < 0 &&
              lco_debug_enabled(LCO_DEBUG_XFB_DIAG2))) {
            /* Raw v0-v15 at the store point, one row per lane
             * (v0_cap*64 + 0x100; the 12-bit store immediate caps the
             * table below 0x500): per-lane register observability for
             * the indexed-draw invocation-id hunt. */
            struct lco_index raw_diag[16];
            for (unsigned d = 0; d < 16; ++d) {
               enum lco_status dstatus = lco_materialize_vgpr(
                  ctx, lco_fixed(LCO_REG_VGPR, d), &raw_diag[d], error,
                  error_size);
               if (dstatus != LCO_SUCCESS)
                  return dstatus;
            }
            struct lco_index raw_row = lco_temp(ctx->program,
                                                LCO_REG_VGPR);
            if (!lco_build_v_mul_u32(&ctx->builder, raw_row,
                                     ctx->xfb_vertex_id,
                                     lco_constant(64))) {
               return lco_isel_error(error, error_size,
                                     lco_builder_failure(ctx),
                                     "failed to build the xfb diag2 row");
            }
            for (unsigned d = 0; d < 16; ++d) {
               if (!lco_build_store_v_buff_b32(
                      &ctx->builder, raw_diag[d], raw_row,
                      descriptor[0], lco_constant(0x100 + 4 * d))) {
                  return lco_isel_error(error, error_size,
                                        lco_builder_failure(ctx),
                                        "failed to build the xfb diag2");
               }
            }
         }
      }
      store_data[store_count] = data;
      store_imm[store_count] =
         (uint32_t)out->offset + (c - out->component_offset) * 4u;
      store_count++;
   }
   /* Drop the out-of-range records: with the full raster running, the
    * overflow lanes carry real vertex data and the guard's
    * safe-address redirect would rewrite record 0 with it.  Every
    * component value is materialized above, before EXEC narrows, so no
    * lazily emitted definition is computed for a subset of the lanes. */
   struct lco_index saved_exec = {0};
   if (xfb_lane_ok_valid && !lco_lower_restrict_members(&ctx->builder, xfb_lane_ok, &saved_exec))
      return lco_isel_error(error, error_size,
                            lco_builder_failure(ctx),
                            "failed to narrow the xfb store mask");
   for (unsigned s = 0; s < store_count; ++s) {
      if (!lco_build_store_v_buff_b32(&ctx->builder, store_data[s],
                                      address, descriptor[0],
                                      lco_constant(store_imm[s]))) {
         return lco_isel_error(error, error_size,
                               lco_builder_failure(ctx),
                               "failed to build the xfb store");
      }
   }
   if (xfb_lane_ok_valid && !lco_lower_restore_members(&ctx->builder, saved_exec))
      return lco_isel_error(error, error_size,
                            lco_builder_failure(ctx),
                            "failed to restore the xfb store mask");
}
   return LCO_SUCCESS;
}

enum lco_status
lco_emit_xfb_stores(struct lco_isel_context *ctx, unsigned location,
                    unsigned component, unsigned write_mask,
                    const struct lco_isel_value *value, char *error,
                    size_t error_size)
{
   const struct nir_xfb_info *xfb = ctx->nir->xfb_info;
   if (!xfb || !ctx->options || !ctx->options->abi.xfb_payload_offset)
      return LCO_SUCCESS;
   return lco_emit_xfb_output_stores(ctx, xfb, location, component,
                                     write_mask, value, error, error_size);
}
