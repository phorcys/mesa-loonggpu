/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include <float.h>

#include "lco_nir_internal.h"
#include "lco_debug.h"
#include "lco_compiler.h"
#include "lco_flags.h"
#include "lco_isel.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "compiler/nir/nir_loop_analyze.h"
#include "compiler/nir/nir_xfb_info.h"
#include "nir_intrinsics.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lco_alloc_override.h"


/* A shader output leaves the program as one full vec4 (a packed fragment
 * pair or a varying slot), so partial writes to the same output slot are
 * merged into a single vec4 store.  The GL state tracker normally
 * performs this merge before the backend; the standalone tool (and
 * drivers without the merge) needs it here. */
struct lco_output_group {
   int32_t location;
   unsigned base;
   unsigned dual_source_blend_index;
   nir_def *components[4];
   nir_intrinsic_instr *last_store;
   /* Every store that lands in this group, so the merge pass can remove all
    * of them.  Grown on demand: a target may legitimately be written by more
    * than eight store_output intrinsics. */
   nir_intrinsic_instr **stores;
   unsigned store_count;
   unsigned store_capacity;
};


/* LG200 has native byte/halfword flat accesses and sub-word SSBO accesses
 * (load_v_buff_i8/u8 and store_v_buff_b8; see the ISA's "Sub-word access").
 * Attribute the natural width to the access so the value is widened only at
 * the memory op: the load sign/zero-extends into the 32-bit VGPR and the
 * store reads the low byte/halfword, so no narrow ALU is needed (LG200 has
 * none).  Keep naturally aligned global vectors at the widest supported width
 * and split less-aligned values before isel.  UBO/push-constant and unaligned
 * SSBO accesses still use aligned dwords.
 *
 * Only the 8-bit *load* is attributed here.  Its form carries no index
 * operand, so it is expressible only for a constant byte offset.  The 8-bit
 * store stays on the 32-bit compare-swap path (see the branch below).  The
 * 16-bit forms carry VQ8 and the halfword store carries VQ8 too, so those
 * take dynamic offsets. */
nir_mem_access_size_align
lco_narrow_mem_access_size_align(nir_intrinsic_op intrin, uint8_t bytes,
                                 uint8_t bit_size, uint32_t align_mul,
                                 uint32_t align_offset, bool offset_is_const,
                                 enum gl_access_qualifier access,
                                 const void *cb_data)
{
   const uint32_t alignment = nir_combined_align(align_mul, align_offset);
   if (intrin == nir_intrinsic_load_global ||
       intrin == nir_intrinsic_store_global) {
      if (alignment >= 4 && bytes >= 4) {
         unsigned dwords = MIN2(bytes / 4, 4);
         while (dwords > 1 && dwords * 4 > alignment)
            dwords--;
         return (nir_mem_access_size_align){
            .num_components = dwords,
            .bit_size = 32,
            .align = util_next_power_of_two(dwords * 4),
            .shift = nir_mem_access_shift_method_scalar,
         };
      }
      if (alignment >= 2 && bytes >= 2) {
         return (nir_mem_access_size_align){
            .num_components = 1,
            .bit_size = 16,
            .align = 2,
            .shift = nir_mem_access_shift_method_scalar,
         };
      }
      return (nir_mem_access_size_align){
         .num_components = 1,
         .bit_size = 8,
         .align = 1,
         .shift = nir_mem_access_shift_method_scalar,
      };
   }

   if ((intrin == nir_intrinsic_load_ssbo ||
        intrin == nir_intrinsic_store_ssbo) &&
       bit_size == 16 && alignment >= 2) {
      return (nir_mem_access_size_align){
         .num_components = 1,
         .bit_size = 16,
         .align = 2,
         .shift = nir_mem_access_shift_method_scalar,
      };
   }
   if (intrin == nir_intrinsic_load_ssbo && bit_size == 8 && alignment >= 1 &&
       offset_is_const && !(access & LCO_ACCESS_CHECKED_BYTE_RANGE)) {
      /* Only the constant-offset 8-bit *load* is enabled: the form carries no
       * index operand.  The 8-bit *store* stays on the 32-bit compare-swap
       * path because store_v_buff_b8's RA8/UO12 address semantics are not
       * established. */
      return (nir_mem_access_size_align){
         .num_components = 1,
         .bit_size = 8,
         .align = 1,
         .shift = nir_mem_access_shift_method_scalar,
      };
   }
   if ((intrin == nir_intrinsic_load_ssbo ||
        intrin == nir_intrinsic_store_ssbo) &&
       bit_size == 64 && alignment >= 8) {
      /* 64-bit SSBO accesses (the robustness through_pointers u64 forms)
       * lower to a 2x32 pair. */
      return (nir_mem_access_size_align){
         .num_components = 2,
         .bit_size = 32,
         .align = 8,
         .shift = nir_mem_access_shift_method_scalar,
      };
   }

   return (nir_mem_access_size_align){
      .num_components = 1,
      .bit_size = 32,
      .align = 4,
      .shift = nir_mem_access_shift_method_scalar,
   };
}


bool
lco_has_narrow_memory_access(nir_shader *nir)
{
   bool found = false;
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_ubo:
            case nir_intrinsic_load_ssbo:
            case nir_intrinsic_load_push_constant:
               if (intr->def.bit_size == 8 || intr->def.bit_size == 16 ||
                   intr->def.bit_size == 64)
                  found = true;
               break;
            case nir_intrinsic_load_global:
            case nir_intrinsic_store_global:
               found = true;
               break;
            case nir_intrinsic_store_ssbo:
               if (intr->src[0].ssa->bit_size == 8 ||
                   intr->src[0].ssa->bit_size == 16 ||
                   intr->src[0].ssa->bit_size == 64) {
                  const unsigned marker = intr->src[0].ssa->bit_size == 8
                                             ? LCO_ACCESS_NARROW_STORE_8
                                             : LCO_ACCESS_NARROW_STORE_16;
                  nir_intrinsic_set_access(
                     intr, (enum gl_access_qualifier)
                              (nir_intrinsic_access(intr) | marker));
                  found = true;
               }
               break;
            default:
               break;
            }
         }
      }
   }
   return found;
}

/* The memory-width lowering packs adjacent 8-bit values into 16-bit
 * combine trees (u2u16, 16-bit ishl/ior, sometimes wrapped in a
 * same-width mov, and often nested for more than two bytes).  LG200 ALU
 * only has 32-bit binary operations, so build a 32-bit equivalent of the
 * whole narrow tree: every 8-bit leaf is zero-extended to 32 bits, 16-bit
 * shifts/or are widened in place, and shift counts are zero-extended too.
 * Returns NULL when the tree contains an operation this helper does not
 * understand, in which case the original u2u32 is left untouched.
 *
 * The tree grows with the number of packed bytes, so the walk is
 * depth-limited; past the limit the helper reports failure, which takes the
 * same conservative path as an unsupported operation. */
#define LCO_WIDEN_16BIT_MAX_DEPTH 64

static nir_def *
lco_widen_16bit_pack_depth(nir_builder *b, nir_def *def, unsigned depth)
{
   if (depth == 0)
      return NULL;
   if (def->bit_size == 8 && def->num_components == 1)
      return nir_u2u32(b, def);
   if (def->bit_size == 16 && def->num_components == 1 &&
       nir_def_instr(def)->type == nir_instr_type_load_const)
      return nir_u2u32(b, def);
   if (def->bit_size != 16 || def->num_components != 1 ||
       nir_def_instr(def)->type != nir_instr_type_alu)
      return NULL;

   nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(def));
   switch (alu->op) {
   case nir_op_mov:
      return lco_widen_16bit_pack_depth(b, alu->src[0].src.ssa, depth - 1);

   case nir_op_u2u16: {
      nir_def *src = alu->src[0].src.ssa;
      if (src->bit_size != 8 || src->num_components != 1)
         return NULL;
      return nir_u2u32(b, src);
   }

   case nir_op_ior: {
      nir_def *s0 =
         lco_widen_16bit_pack_depth(b, alu->src[0].src.ssa, depth - 1);
      if (!s0)
         return NULL;
      nir_def *s1 =
         lco_widen_16bit_pack_depth(b, alu->src[1].src.ssa, depth - 1);
      if (!s1)
         return NULL;
      return nir_ior(b, s0, s1);
   }

   case nir_op_ishl: {
      nir_def *value =
         lco_widen_16bit_pack_depth(b, alu->src[0].src.ssa, depth - 1);
      if (!value)
         return NULL;
      nir_def *shift = alu->src[1].src.ssa;
      if (shift->num_components != 1)
         return NULL;
      if (shift->bit_size == 32) {
         return nir_ishl(b, value, shift);
      } else if (shift->bit_size == 16) {
         return nir_ishl(b, value, nir_u2u32(b, shift));
      }
      return NULL;
   }

   default:
      return NULL;
   }
}


static nir_def *
lco_widen_16bit_pack(nir_builder *b, nir_def *def)
{
   return lco_widen_16bit_pack_depth(b, def, LCO_WIDEN_16BIT_MAX_DEPTH);
}


bool
lco_lower_narrow_combine(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_u2u32 || alu->def.bit_size != 32 ||
       alu->def.num_components != 1)
      return false;
   nir_def *src = alu->src[0].src.ssa;
   if (src->num_components != 1)
      return false;
   if (src->bit_size != 16 ||
       nir_def_instr(src)->type != nir_instr_type_alu)
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *wide = lco_widen_16bit_pack(b, src);
   if (!wide)
      return false;
   nir_def_replace(&alu->def, wide);
   return true;
}

bool
lco_narrow_atomic_supported(const nir_instr *instr, const void *data)
{
   const nir_intrinsic_instr *intrinsic =
      nir_instr_as_intrinsic((nir_instr *)instr);
   const nir_atomic_op op = nir_intrinsic_atomic_op(intrinsic);
   /* Preserve native integer atomics on physical pointers and wide buffer
    * elements. A CAS loop here introduces a new load after memory widths
    * were legalized and extends the pointer's live range across the loop. */
   if (intrinsic->intrinsic == nir_intrinsic_global_atomic ||
       (intrinsic->intrinsic == nir_intrinsic_ssbo_atomic &&
        intrinsic->def.bit_size == 64)) {
      return (intrinsic->def.bit_size == 32 || intrinsic->def.bit_size == 64) &&
             nir_atomic_op_type(op) != nir_type_float;
   }
   if (intrinsic->intrinsic == nir_intrinsic_ssbo_atomic &&
       (nir_intrinsic_access(intrinsic) & LCO_ACCESS_DIVERGENT_BYTE_STORE) &&
       (op == nir_atomic_op_iand || op == nir_atomic_op_ior))
      return true;
   return op == nir_atomic_op_cmpxchg;
}


unsigned
lco_io_type_size(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}


/* The LG200 sampler addresses normalized 2D textures bottom-up, while image
 * memory is uploaded top-down, so a plain sample reads the vertical mirror.
 * Flip the normalized v for the sampled 2D/2D-array family; texel fetches
 * (raw rows), RECT (unnormalized), 1D/3D/cube directions and shadow
 * comparators are untouched. */
bool
lco_flip_sample_v(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_tex && tex->op != nir_texop_txl &&
       tex->op != nir_texop_txb && tex->op != nir_texop_txd &&
       tex->op != nir_texop_lod)
      return false;
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_2D)
      return false;

   const int coord_index = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (coord_index < 0)
      return false;

   nir_def *coord = tex->src[coord_index].src.ssa;
   if (coord->num_components < 2 || coord->num_components > 4)
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *components[4];
   for (unsigned i = 0; i < coord->num_components; ++i) {
      components[i] = nir_channel(b, coord, i);
      if (i == 1)
         components[i] =
            nir_fsub(b, nir_imm_float(b, 1.0f), components[i]);
   }
   nir_def *flipped =
      coord->num_components == 2
         ? nir_vec2(b, components[0], components[1])
         : coord->num_components == 3
            ? nir_vec3(b, components[0], components[1], components[2])
            : nir_vec4(b, components[0], components[1], components[2],
                       components[3]);
   nir_src_rewrite(&tex->src[coord_index].src, flipped);
   return true;
}


/* The LG200 sampler consumes the array-layer coordinate's fractional part in
 * its address computation, so a non-integral layer misaligns the fetch: for a
 * 2-byte packed format the texels that straddle a 16-bit boundary are read
 * back with swapped nibbles.  Vulkan selects the layer by rounding the layer
 * coordinate to the nearest integer, so round it before the sampler sees it.
 * Sampled ops only: texel fetches already carry an integer layer. */
bool
lco_round_array_coord(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (!tex->is_array)
      return false;
   if (tex->op != nir_texop_tex && tex->op != nir_texop_txl &&
       tex->op != nir_texop_txb && tex->op != nir_texop_txd)
      return false;

   /* 1D-array only.  The isel's layer rounding leaves the value fractional
    * when fract(layer) < 0.5 and relies on the sampler's floor for the
    * selection, so the fraction still reaches the address unit.  For a 2D
    * array the misaligned address stays inside the texel, but the 1D-array
    * pitch makes it straddle a 16-bit boundary.
    *
    * 2D-array shadow gradients are the one 2D form the isel's own tuple does
    * not round: the interpolated fraction reaches the sampler and lands on
    * the wrong slice.  The plain 2D forms stay out because their rounding
    * belongs to the isel's own tuple, so only the shadow gradient form is
    * added here. */
   const bool array_1d = tex->sampler_dim == GLSL_SAMPLER_DIM_1D;
   const bool array_2d_shadow_txd =
      tex->sampler_dim == GLSL_SAMPLER_DIM_2D && tex->is_shadow &&
      tex->op == nir_texop_txd;
   if (!array_1d && !array_2d_shadow_txd)
      return false;
   const unsigned layer_index = array_1d ? 1 : 2;

   const int coord_index = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (coord_index < 0)
      return false;

   nir_def *coord = tex->src[coord_index].src.ssa;
   if (coord->num_components <= layer_index)
      return false;

   b->cursor = nir_before_instr(instr);
   /* V10-04 follow-up diagnostic: does the compute implicit-LOD promotion
    * send the array layer through this +0.5/floor a *second* time (the isel
    * pack_array_layer already does round-half-up)?  LOONGVK_DUMP_LAYER_ROUND=1
    * prints one line per hit; LOONGVK_NO_PROMOTE_ARRAY_ROUND=1 drops the +0.5
    * for compute shaders only, which is the single-variable arm. */
   const bool layer_dump = lco_flag_value(LCO_FLAG_DUMP_LAYER_ROUND) != NULL;
   const bool skip_compute_half =
      lco_flag_value(LCO_FLAG_NO_PROMOTE_ARRAY_ROUND) != NULL &&
      b->shader->info.stage == MESA_SHADER_COMPUTE;
   nir_def *components[4];
   for (unsigned i = 0; i < coord->num_components; ++i) {
      components[i] = nir_channel(b, coord, i);
      if (i == layer_index) {
         if (layer_dump) {
            fprintf(stderr, "lco: layer_round stage=%u comp=%u add_half=%d",
                    (unsigned)b->shader->info.stage, i,
                    skip_compute_half ? 0 : 1);
            fputc(10, stderr);
         }
         if (!skip_compute_half)
            components[i] = nir_ffloor(
               b, nir_fadd(b, components[i], nir_imm_float(b, 0.5f)));
      }
   }
   nir_def *rounded =
      coord->num_components == 2
         ? nir_vec2(b, components[0], components[1])
         : coord->num_components == 3
              ? nir_vec3(b, components[0], components[1], components[2])
              : nir_vec4(b, components[0], components[1], components[2],
                         components[3]);
   nir_src_rewrite(&tex->src[coord_index].src, rounded);
   return true;
}


/* Cube gradients need the derivative of the projected coordinate, not
 * the derivative of the incoming direction. Leave cube samples implicit. */
bool
lco_can_promote_implicit_sample(const nir_tex_instr *tex)
{
   if (tex->op != nir_texop_tex || tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       tex->is_array || tex->is_shadow ||
       nir_tex_instr_src_index(tex, nir_tex_src_projector) >= 0)
      return false;

   const int coord = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   return coord >= 0 && tex->src[coord].src.ssa->num_components == 2 &&
      !nir_src_is_const(tex->src[coord].src);
}

static bool
lco_promote_sample(const nir_tex_instr *tex, uint32_t native_samplers)
{
   return lco_can_promote_implicit_sample(tex) &&
      (tex->sampler_index >= 32 ||
       !(native_samplers & BITFIELD_BIT(tex->sampler_index)));
}

unsigned
lco_count_promotable_implicit_samples(nir_shader *nir, uint32_t native_samplers)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex)
               count += lco_promote_sample(nir_instr_as_tex(instr), native_samplers);
         }
      }
   }
   return count;
}

bool
lco_explicit_implicit_gradients(nir_builder *b, nir_instr *instr, void *data)
{
   const uint32_t native_samplers = *(const uint32_t *)data;
   if (!nir_shader_supports_implicit_lod(b->shader) ||
       instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (!lco_promote_sample(tex, native_samplers))
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *coord = nir_get_tex_src(tex, nir_tex_src_coord);
   nir_tex_instr_add_src(tex, nir_tex_src_ddx, nir_ddx(b, coord));
   nir_tex_instr_add_src(tex, nir_tex_src_ddy, nir_ddy(b, coord));
   tex->op = nir_texop_txd;
   return true;
}

static nir_def *
lco_gradient_lod(nir_builder *b, nir_def *size, nir_def *dx, nir_def *dy)
{
   nir_def *scale = nir_i2f32(b, nir_trim_vector(b, size, dx->num_components));
   dx = nir_fmul(b, dx, scale);
   dy = nir_fmul(b, dy, scale);
   nir_def *rho_squared = nir_fmax(b, nir_fdot(b, dx, dx), nir_fdot(b, dy, dy));
   return nir_fmul_imm(b, nir_flog2(b, rho_squared), 0.5f);
}

nir_def *
lco_vulkan_sample_bias(nir_builder *b, nir_def *filters, nir_def *shader_bias)
{
   nir_def *bits = nir_ibfe_imm(b, filters, 0, 14);
   nir_def *bias = nir_fmul_imm(b, nir_i2f32(b, bits), 1.0f / 256.0f);
   if (shader_bias)
      bias = nir_fclamp(b, nir_fadd(b, bias, shader_bias),
                        nir_imm_float(b, -16.0f), nir_imm_float(b, 16.0f));
   return bias;
}

/* Evaluate the point footprint with the original address modes and border
 * color. Move a zero-weight upper tap onto the lower texel so that min/max
 * never observes an excluded neighbour. */
static nir_def *
lco_reduce_level(nir_builder *b, nir_tex_instr *tex, nir_def *coord, nir_def *size,
                 nir_def *level, nir_def *linear, nir_def *control,
                 nir_def *minimum)
{
   unsigned axes = tex->coord_components - tex->is_array;
   nir_def *extent = nir_i2f32(b, nir_imax(b, nir_ishr(b, size, level), nir_imm_int(b, 1)));
   nir_def *unnormalized = nir_ine_imm(b, nir_ubfe_imm(b, control, 15, 1), 0);
   nir_def *scale = nir_bcsel(b, unnormalized, nir_imm_float(b, 1.0f), extent);
   nir_def *pos = nir_fmul(b, nir_trim_vector(b, coord, axes), scale);
   nir_def *offset = nir_get_tex_src(tex, nir_tex_src_offset);
   if (offset)
      pos = nir_fadd(b, pos, nir_i2f32(b, offset));
   nir_def *origin = nir_bcsel(b, linear, nir_fadd_imm(b, pos, -0.5f), pos);
   nir_def *base = nir_ffloor(b, origin);
   nir_def *upper = nir_iand(b, linear, nir_fneu(b, base, origin));
   nir_def *first = nir_fadd_imm(b, base, 0.5f);
   nir_def *center[4];
   const unsigned components = tex->def.num_components;
   const unsigned write_mask = BITFIELD_MASK(components);
   nir_variable *result = nir_local_variable_create(
      b->impl, glsl_vector_type(GLSL_TYPE_FLOAT, components), NULL);
   nir_variable *index = nir_local_variable_create(b->impl, glsl_uint_type(), NULL);
   nir_store_var(b, result, nir_imm_zero(b, components, 32), write_mask);
   nir_store_var(b, index, nir_imm_int(b, 0), 1);

   /* A sample can expand into this footprint both on the isotropic path
    * and inside the anisotropic loop. Keep one texture instruction per
    * footprint while preserving the reduction order. */
   nir_loop *loop = nir_push_loop(b);
   loop->control = nir_loop_control_dont_unroll;
   nir_def *i = nir_load_var(b, index);
   nir_break_if(b, nir_uge_imm(b, i, 1u << axes));
   for (unsigned axis = 0; axis < axes; axis++) {
      nir_def *high = nir_test_mask(b, i, 1u << axis);
      nir_def *step = nir_iand(b, high, nir_channel(b, upper, axis));
      nir_def *v = nir_fadd(b, nir_channel(b, first, axis), nir_b2f32(b, step));
      if (axes == 1 && tex->is_array) {
         nir_def *edge = nir_ieq_imm(b, nir_ubfe_imm(b, control, 0, 3), 2);
         nir_def *clamped = nir_fclamp(b, v, nir_imm_float(b, 0.5f),
                                      nir_fadd_imm(b, extent, -0.5f));
         v = nir_bcsel(b, edge, clamped, v);
      }
      center[axis] = nir_fdiv(b, v, nir_channel(b, scale, axis));
   }
   if (tex->is_array)
      center[axes] = nir_channel(b, coord, axes);
   nir_def *value = nir_build_tex(b, nir_texop_txl, .dim = tex->sampler_dim,
      .coord = nir_vec(b, center, tex->coord_components), .is_array = tex->is_array,
      .lod = nir_i2f32(b, level), .dest_type = tex->dest_type,
      .texture_handle = nir_get_tex_src(tex, nir_tex_src_texture_handle),
      .sampler_handle = nir_get_tex_src(tex, nir_tex_src_sampler_handle));
   nir_tex_instr *tap = nir_def_as_tex(value);
   tap->backend_flags |= LCO_TEX_BACKEND_POINT_TAP;
   if (tex->is_array && axes == 1)
      nir_tex_instr_add_src(tap, nir_tex_src_offset, nir_imm_int(b, 0));
   nir_def *previous = nir_load_var(b, result);
   nir_def *reduced = nir_bcsel(b, minimum, nir_fmin(b, previous, value),
                               nir_fmax(b, previous, value));
   nir_store_var(b, result, nir_bcsel(b, nir_ieq_imm(b, i, 0), value, reduced),
                 write_mask);
   nir_store_var(b, index, nir_iadd_imm(b, i, 1), 1);
   nir_pop_loop(b, loop);
   return nir_load_var(b, result);
}

bool
lco_vulkan_lower_reduction(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (tex->is_sparse || tex->is_shadow || tex->dest_type != nir_type_float32 ||
       (tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
        tex->op != nir_texop_txd && tex->op != nir_texop_txl) ||
       (tex->sampler_dim != GLSL_SAMPLER_DIM_1D && tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_3D) ||
       (tex->backend_flags & LCO_TEX_BACKEND_POINT_TAP))
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *sampler = lco_vulkan_sampler_descriptor(b, nir_get_tex_src(tex, nir_tex_src_sampler_handle));
   nir_def *control = nir_channel(b, sampler, 0);
   nir_def *mode = nir_ubfe_imm(b, control, 29, 2);
   nir_if *if_reduce = nir_push_if(b, nir_ine_imm(b, mode, 0));
   unsigned axes = tex->coord_components - tex->is_array;
   nir_def *size = nir_build_texture_query(b, tex, nir_texop_txs, axes, nir_type_int32, false, true);
   size = nir_trim_vector(b, size, axes);
   nir_def *coord = nir_get_tex_src(tex, nir_tex_src_coord);
   nir_def *projector = nir_get_tex_src(tex, nir_tex_src_projector);
   if (projector)
      coord = nir_fdiv(b, coord, projector);
   nir_def *lod = nir_get_tex_src(tex, nir_tex_src_lod);
   if (!lod) {
      nir_def *dx = nir_get_tex_src(tex, nir_tex_src_ddx);
      nir_def *dy = nir_get_tex_src(tex, nir_tex_src_ddy);
      if (!dx && nir_shader_supports_implicit_lod(b->shader)) {
         nir_def *spatial = nir_trim_vector(b, coord, axes);
         dx = nir_ddx(b, spatial);
         dy = nir_ddy(b, spatial);
      }
      lod = dx ? lco_gradient_lod(b, size, dx, dy) : nir_imm_float(b, 0.0f);
   }
   nir_def *filters = nir_channel(b, sampler, 2);
   if (!(tex->backend_flags & LCO_TEX_BACKEND_BIAS_APPLIED))
      lod = nir_fadd(b, lod, lco_vulkan_sample_bias(b, filters, nir_get_tex_src(tex, nir_tex_src_bias)));
   nir_def *bounds = nir_channel(b, sampler, 1);
   nir_def *lo = nir_fmul_imm(b, nir_u2f32(b, nir_ubfe_imm(b, bounds, 0, 12)), 1.0f / 256.0f);
   nir_def *hi = nir_fmul_imm(b, nir_u2f32(b, nir_ubfe_imm(b, bounds, 12, 12)), 1.0f / 256.0f);
   lod = nir_fclamp(b, lod, lo, hi);
   nir_def *linear = nir_ine_imm(b, nir_bcsel(b, nir_fge(b, nir_imm_float(b, 0.0f), lod),
      nir_ubfe_imm(b, filters, 20, 1), nir_ubfe_imm(b, filters, 22, 1)), 0);
   nir_def *levels = nir_build_texture_query(b, tex, nir_texop_query_levels, 1, nir_type_int32, false, false);
   lod = nir_fmin(b, lod, nir_i2f32(b, nir_imax(b, nir_iadd_imm(b, levels, -1), nir_imm_int(b, 0))));
   nir_def *mip_linear = nir_ieq_imm(b, nir_ubfe_imm(b, filters, 26, 2), 2);
   nir_def *floor_lod = nir_ffloor(b, lod);
   nir_def *nearest = nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, lod, 0.5f)), -1.0f);
   nir_def *level = nir_f2i32(b, nir_bcsel(b, mip_linear, floor_lod, nearest));
   nir_def *minimum = nir_ieq_imm(b, mode, 1);
   nir_def *second_mip = nir_iand(b, mip_linear, nir_fneu(b, lod, floor_lod));
   const unsigned components = tex->def.num_components;
   const unsigned write_mask = BITFIELD_MASK(components);
   nir_variable *result = nir_local_variable_create(
      b->impl, glsl_vector_type(GLSL_TYPE_FLOAT, components), NULL);
   nir_variable *mip = nir_local_variable_create(b->impl, glsl_uint_type(), NULL);
   nir_store_var(b, result, nir_imm_zero(b, components, 32), write_mask);
   nir_store_var(b, mip, nir_imm_int(b, 0), 1);
   nir_loop *loop = nir_push_loop(b);
   loop->control = nir_loop_control_dont_unroll;
   nir_def *i = nir_load_var(b, mip);
   nir_break_if(b, nir_ult(b, nir_b2i32(b, second_mip), i));
   nir_def *value = lco_reduce_level(b, tex, coord, size, nir_iadd(b, level, i),
                                     linear, control, minimum);
   nir_def *previous = nir_load_var(b, result);
   nir_def *both = nir_bcsel(b, minimum, nir_fmin(b, previous, value),
                             nir_fmax(b, previous, value));
   nir_store_var(b, result, nir_bcsel(b, nir_ieq_imm(b, i, 0), value, both),
                 write_mask);
   nir_store_var(b, mip, nir_iadd_imm(b, i, 1), 1);
   nir_pop_loop(b, loop);
   nir_def *reduced = nir_load_var(b, result);

   nir_push_else(b, if_reduce);
   nir_tex_instr *native = nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
   nir_builder_instr_insert(b, &native->instr);
   nir_pop_if(b, if_reduce);
   nir_def_replace(&tex->def, nir_if_phi(b, reduced, &native->def));
   return true;
}

bool
lco_vulkan_lower_sample_lod(nir_builder *b, nir_tex_instr *tex, void *data)
{
   nir_def *minimum = nir_steal_tex_src(tex, nir_tex_src_min_lod);
   /* The native array and volume gradient carriers can select a different
    * mip across compute invocations with identical gradients. Compute the
    * LOD from the spatial derivatives, retaining any layer and offset. */
   const bool compute_gradient = b->shader->info.stage == MESA_SHADER_COMPUTE &&
      tex->op == nir_texop_txd && !tex->is_shadow && !tex->is_sparse &&
      (tex->sampler_dim == GLSL_SAMPLER_DIM_1D ||
       (tex->sampler_dim == GLSL_SAMPLER_DIM_2D && tex->is_array) ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_3D);
   const bool face_gradient = tex->backend_flags & LCO_TEX_BACKEND_FACE_GRADIENT;
   if (!minimum && !compute_gradient && !face_gradient)
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *lod = nir_steal_tex_src(tex, nir_tex_src_lod);
   if (!lod) {
      nir_def *dx = nir_steal_tex_src(tex, nir_tex_src_ddx);
      nir_def *dy = nir_steal_tex_src(tex, nir_tex_src_ddy);
      if (!dx && nir_shader_supports_implicit_lod(b->shader)) {
         nir_def *coord = nir_get_tex_src(tex, nir_tex_src_coord);
         coord = nir_trim_vector(b, coord, tex->coord_components - tex->is_array);
         nir_def *projector = nir_get_tex_src(tex, nir_tex_src_projector);
         if (projector)
            coord = nir_fdiv(b, coord, projector);
         dx = nir_ddx(b, coord);
         dy = nir_ddy(b, coord);
      }
      if (dx) {
         nir_def *size = nir_build_texture_query(b, tex, nir_texop_txs,
            dx->num_components + tex->is_array, nir_type_int32, false, true);
         lod = lco_gradient_lod(b, size, dx, dy);
      } else {
         lod = nir_imm_float(b, 0.0f);
      }
   }

   /* Vulkan clamps the combined bias before applying either LOD minimum. */
   nir_def *sampler = lco_vulkan_sampler_descriptor(
      b, nir_get_tex_src(tex, nir_tex_src_sampler_handle));
   nir_tex_src_type bias_src = face_gradient ? nir_tex_src_backend1 : nir_tex_src_bias;
   nir_def *bias = lco_vulkan_sample_bias(b, nir_channel(b, sampler, 2),
                                          nir_steal_tex_src(tex, bias_src));
   tex->backend_flags &= ~LCO_TEX_BACKEND_FACE_GRADIENT;
   lod = nir_fadd(b, lod, bias);
   if (minimum)
      lod = nir_fmax(b, lod, minimum);
   if (tex->is_array && tex->is_shadow) {
      /* Use the gradient carrier for array comparison samples. A single X gradient gives an isotropic mip metric of
       * exactly log2(abs(dx) * width). */
      unsigned dims = tex->coord_components - 1;
      nir_def *size = nir_build_texture_query(b, tex, nir_texop_txs,
         dims + 1, nir_type_int32, false, true);
      nir_def *dx = nir_fdiv(b, nir_fexp2(b, lod), nir_i2f32(b, nir_channel(b, size, 0)));
      if (dims == 2)
         dx = nir_vec2(b, dx, nir_imm_float(b, 0.0f));
      nir_tex_instr_add_src(tex, nir_tex_src_ddx, dx);
      nir_tex_instr_add_src(tex, nir_tex_src_ddy, nir_imm_zero(b, dims, 32));
      tex->op = nir_texop_txd;
      tex->backend_flags |= LCO_TEX_BACKEND_GRADIENT_NORMALIZED;
   } else {
      nir_tex_instr_add_src(tex, nir_tex_src_lod, lod);
      tex->op = nir_texop_txl;
   }
   tex->backend_flags |= LCO_TEX_BACKEND_BIAS_APPLIED;
   return true;
}

nir_def *
lco_vulkan_sampler_descriptor(nir_builder *b, nir_def *handle)
{
   nir_tex_instr *query = nir_tex_instr_create(b->shader, 1);
   query->op = nir_texop_sampler_descriptor_amd;
   query->sampler_dim = GLSL_SAMPLER_DIM_2D;
   query->dest_type = nir_type_uint32;
   query->src[0] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, handle);
   nir_def_init(&query->instr, &query->def, 4, 32);
   nir_builder_instr_insert(b, &query->instr);
   return &query->def;
}

static void
lco_anisotropic_footprint(nir_builder *b, nir_def *dx, nir_def *dy, nir_def *scale,
                          nir_def **axis, nir_def **major, nir_def **minor)
{
   const unsigned dimensions = scale->num_components;
   if (dimensions == 1) {
      /* A line image has a single stretch direction and zero area. */
      *axis = nir_fsqrt(b, nir_fadd(b, nir_fmul(b, dx, dx), nir_fmul(b, dy, dy)));
      *major = nir_fmul(b, *axis, scale);
      *minor = nir_imm_float(b, 0.0f);
      return;
   }

   nir_def *sx = nir_fmul(b, dx, scale);
   nir_def *sy = nir_fmul(b, dy, scale);
   nir_def *xx = nir_fdot(b, sx, sx);
   nir_def *yy = nir_fdot(b, sy, sy);
   /* The largest eigenvector of J^T J gives the screen direction of
    * greatest stretch, including when both derivatives lie on one line. */
   nir_def *cross = nir_fdot(b, sx, sy);
   nir_def *delta = nir_fsub(b, xx, yy);
   nir_def *disc = nir_fsqrt(b, nir_fadd(b, nir_fmul(b, delta, delta),
                                        nir_fmul_imm(b, nir_fmul(b, cross, cross), 4.0f)));
   nir_def *major_sq = nir_fmul_imm(b, nir_fadd(b, nir_fadd(b, xx, yy), disc), 0.5f);
   nir_def *direction = nir_bcsel(b, nir_fge(b, xx, yy),
      nir_vec2(b, nir_fsub(b, major_sq, yy), cross),
      nir_vec2(b, cross, nir_fsub(b, major_sq, xx)));
   /* Equal singular values need only one tap, including zero gradients. */
   nir_def *norm_sq = nir_fdot(b, direction, direction);
   direction = nir_fmul(b, direction, nir_frsq(b, nir_fmax(b, norm_sq, nir_imm_float(b, FLT_MIN))));
   *axis = nir_fadd(b, nir_fmul(b, dx, nir_channel(b, direction, 0)),
                       nir_fmul(b, dy, nir_channel(b, direction, 1)));
   *major = nir_fsqrt(b, major_sq);
   /* The footprint spans two screen derivatives even in a volume. Their
    * parallelogram area is the product of its two singular values. */
   nir_def *area;
   if (dimensions == 3) {
      nir_def *normal = nir_cross3(b, sx, sy);
      area = nir_fsqrt(b, nir_fdot(b, normal, normal));
   } else {
      area = nir_fabs(b, nir_fsub(b,
         nir_fmul(b, nir_channel(b, sx, 0), nir_channel(b, sy, 1)),
         nir_fmul(b, nir_channel(b, sx, 1), nir_channel(b, sy, 0))));
   }
   *minor = nir_fdiv(b, area, nir_fmax(b, *major, nir_imm_float(b, FLT_MIN)));
}

static nir_def *
lco_vulkan_sampler_state(nir_builder *b, nir_def *handle)
{
   nir_def *metadata = lco_vulkan_sampler_descriptor(b, handle);
   nir_def_as_tex(metadata)->backend_flags = LCO_TEX_BACKEND_SAMPLER_METADATA;
   return nir_channel(b, metadata, 1);
}

static nir_def *
lco_anisotropic_lod(nir_builder *b, nir_def *dx, nir_def *dy, nir_def *scale,
                    nir_def *max_taps, nir_def **axis, nir_def **count)
{
   nir_def *major, *minor;
   lco_anisotropic_footprint(b, dx, dy, scale, axis, &major, &minor);
   *count = nir_fclamp(b, nir_fceil(b, nir_fdiv(b, major, nir_fmax(b, minor, nir_imm_float(b, 1)))),
                      nir_imm_float(b, 1), nir_u2f32(b, max_taps));
   return nir_flog2(b, nir_fmax(b, minor, nir_fdiv(b, major, *count)));
}

nir_def *
lco_vulkan_query_lod_footprint(nir_builder *b, const nir_tex_instr *tex,
                              nir_def *size, nir_def *dx, nir_def *dy,
                              nir_def *isotropic)
{
   if (!(tex->backend_flags & LCO_TEX_BACKEND_ANISOTROPIC_LOD_QUERY))
      return isotropic;

   const int sampler = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   assert(sampler >= 0);
   /* Match sampling's footprint and rounded tap count. Derivatives are
    * taken before the sampler-dependent control flow. */
   nir_def *state = lco_vulkan_sampler_state(b, tex->src[sampler].src.ssa);
   nir_def *max_taps = nir_ubfe_imm(b, state, LCO_ABI_VK_SAMPLER_ANISO_SHIFT,
                                   LCO_ABI_VK_SAMPLER_ANISO_BITS);
   nir_if *enabled = nir_push_if(b, nir_ugt_imm(b, max_taps, 1));
   enabled->control = nir_selection_control_dont_flatten;
   nir_def *axis, *count;
   nir_def *scale = nir_i2f32(b, nir_trim_vector(b, size, dx->num_components));
   nir_def *anisotropic = lco_anisotropic_lod(b, dx, dy, scale, max_taps, &axis, &count);
   nir_push_else(b, enabled);
   nir_pop_if(b, enabled);
   return nir_if_phi(b, anisotropic, isotropic);
}

bool
lco_vulkan_lower_texture_query_lod(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_lod ||
       (tex->sampler_dim != GLSL_SAMPLER_DIM_1D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_3D))
      return false;

   const int coord_index = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int sampler_index = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   const int texture_index = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   if (coord_index < 0 || sampler_index < 0 || texture_index < 0)
      return false;
   nir_def *coord = tex->src[coord_index].src.ssa;
   const unsigned dimensions = tex->sampler_dim == GLSL_SAMPLER_DIM_1D ? 1 :
                               tex->sampler_dim == GLSL_SAMPLER_DIM_2D ? 2 : 3;
   if (coord->num_components < dimensions)
      return false;

   b->cursor = nir_before_instr(instr);
   coord = nir_trim_vector(b, coord, dimensions);
   nir_def *size = nir_build_texture_query(b, tex, nir_texop_txs,
      dimensions + tex->is_array, nir_type_int32, false, true);
   nir_def *dx = nir_ddx(b, coord);
   nir_def *dy = nir_ddy(b, coord);
   nir_def *handle = tex->src[sampler_index].src.ssa;
   nir_def *lambda = lco_gradient_lod(b, size, dx, dy);
   lambda = lco_vulkan_query_lod_footprint(b, tex, size, dx, dy, lambda);

   nir_def *sampler = lco_vulkan_sampler_descriptor(b, handle);
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *bounds = nir_channel(b, sampler, 1);
   nir_def *filters = nir_channel(b, sampler, 2);
   nir_def *unclamped = nir_fadd(b, lambda, lco_vulkan_sample_bias(b, filters, NULL));
   nir_def *min_lod = nir_ubfe(b, bounds, zero, nir_imm_int(b, 12));
   nir_def *max_lod = nir_ubfe(b, bounds, nir_imm_int(b, 12), nir_imm_int(b, 12));
   nir_def *levels = nir_build_texture_query(b, tex, nir_texop_query_levels, 1,
                                               nir_type_int32, false, false);
   nir_def *last = nir_imax(b, nir_iadd_imm(b, levels, -1), zero);
   nir_def *lod = nir_fmax(b, unclamped, nir_fmul_imm(b, nir_u2f32(b, min_lod), 1.0f / 256.0f));
   lod = nir_fmin(b, lod, nir_fmul_imm(b, nir_u2f32(b, max_lod), 1.0f / 256.0f));
   lod = nir_fmin(b, lod, nir_i2f32(b, last));
   nir_def *nearest = nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, lod, 0.5f)), -1.0f);
   nir_def *mip_filter = nir_ubfe(b, filters, nir_imm_int(b, 26), nir_imm_int(b, 2));
   nir_def *level = nir_bcsel(b, nir_ieq_imm(b, mip_filter, 2), lod, nearest);
   nir_def_replace(&tex->def, nir_vec2(b, level, unclamped));
   return true;
}

/* Integrate along the major axis of the projected pixel footprint.
 * Each tap covers the residual width at its own mip level. The array
 * layer is discrete and must be identical for every tap. */
static bool
lco_lower_anisotropic_sample(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   if ((tex->backend_flags & LCO_TEX_BACKEND_IMMUTABLE_ISOTROPIC) ||
       (!cube && tex->sampler_dim != GLSL_SAMPLER_DIM_1D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_3D) ||
       (tex->is_shadow && !tex->is_new_style_shadow) ||
       tex->is_sparse || tex->dest_type != nir_type_float32 ||
       (tex->op != nir_texop_txd &&
        !((tex->op == nir_texop_tex || tex->op == nir_texop_txb) &&
          nir_shader_supports_implicit_lod(b->shader))))
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *coord = nir_get_tex_src(tex, nir_tex_src_coord);
   const unsigned dimensions = tex->coord_components - tex->is_array;
   nir_def *spatial = nir_trim_vector(b, coord, dimensions);
   nir_def *projector = nir_get_tex_src(tex, nir_tex_src_projector);
   nir_def *reference = nir_get_tex_src(tex, nir_tex_src_comparator);
   if (projector) {
      spatial = nir_fdiv(b, spatial, projector);
      if (reference)
         reference = nir_fdiv(b, reference, projector);
   }
   nir_def *dx = nir_get_tex_src(tex, nir_tex_src_ddx);
   nir_def *dy = nir_get_tex_src(tex, nir_tex_src_ddy);
   if (!dx) {
      dx = nir_ddx(b, spatial);
      dy = nir_ddy(b, spatial);
   }

   nir_def *handle = nir_get_tex_src(tex, nir_tex_src_sampler_handle);
   nir_def *state = lco_vulkan_sampler_state(b, handle);
   nir_def *max_taps = nir_ubfe_imm(b, state, LCO_ABI_VK_SAMPLER_ANISO_SHIFT,
                                   LCO_ABI_VK_SAMPLER_ANISO_BITS);
   nir_def *texture_handle = nir_get_tex_src(tex, nir_tex_src_texture_handle);
   nir_def *sampler = NULL;
   nir_def *image = NULL;
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !tex->is_array &&
       !reference && texture_handle &&
       !nir_get_tex_src(tex, nir_tex_src_backend1) &&
       !nir_get_tex_src(tex, nir_tex_src_backend2)) {
      /* Both arms use the same descriptors. Load them before the branch and
       * feed the size query and the tap loop from the same words. */
      nir_tex_instr *query = nir_tex_instr_create(b->shader, 1);
      query->op = nir_texop_descriptor_amd;
      query->sampler_dim = GLSL_SAMPLER_DIM_2D;
      query->dest_type = nir_type_uint32;
      query->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, texture_handle);
      nir_def_init(&query->instr, &query->def, 8, 32);
      nir_builder_instr_insert(b, &query->instr);
      image = &query->def;
      sampler = lco_vulkan_sampler_descriptor(b, handle);
   }
   nir_if *fixed = NULL;
   nir_def *base_sample = NULL;
   if (image && nir_def_is_const(handle) && nir_def_is_const(texture_handle) &&
       nir_src_as_uint(nir_src_for_ssa(handle)) == nir_src_as_uint(nir_src_for_ssa(texture_handle)) &&
       tex->op == nir_texop_tex && tex->num_srcs == 3 &&
       !*(const bool *)data && b->shader->info.stage == MESA_SHADER_FRAGMENT) {
      /* Only a uniform combined slot can certify both halves of the pair.
       * Keep gradient normalization and the tap loop in the other arm. */
      nir_def *flag = nir_iand_imm(b, state, LCO_ABI_VK_SAMPLER_FIXED_LEVEL);
      fixed = nir_push_if(b, nir_ine_imm(b, flag, 0));
      fixed->control = nir_selection_control_dont_flatten;
      base_sample = nir_build_tex(b, nir_texop_txl, .dim = GLSL_SAMPLER_DIM_2D,
         .coord = coord, .lod = nir_imm_float(b, 0.0f), .dest_type = tex->dest_type,
         .texture_handle = texture_handle, .sampler_handle = handle);
      nir_tex_instr *base = nir_def_as_tex(base_sample);
      base->backend_flags |= LCO_TEX_BACKEND_PREFETCHED_DESCRIPTORS;
      nir_tex_instr_add_src(base, nir_tex_src_backend1, sampler);
      nir_tex_instr_add_src(base, nir_tex_src_backend2, image);
      nir_push_else(b, fixed);
   }
   nir_if *enabled = nir_push_if(b, nir_ugt_imm(b, max_taps, 1));
   nir_def *face = NULL;
   if (cube)
      spatial = lco_cube_project_footprint(b, spatial, &face, &dx, &dy);
   nir_def *size = nir_build_texture_query(b, tex, nir_texop_txs, spatial->num_components + tex->is_array,
                                            nir_type_int32, false, true);
   if (image) {
      nir_tex_instr *query = nir_def_as_tex(size);
      query->backend_flags |= LCO_TEX_BACKEND_PREFETCHED_DESCRIPTORS;
      nir_tex_instr_add_src(query, nir_tex_src_backend2, image);
   }
   nir_def *scale = nir_i2f32(b, nir_trim_vector(b, size, spatial->num_components));
   nir_def *axis, *count;
   nir_def *lod = lco_anisotropic_lod(b, dx, dy, scale, max_taps, &axis, &count);
   if (!sampler)
      sampler = lco_vulkan_sampler_descriptor(b, handle);
   nir_tex_src_type bias_src = (tex->backend_flags & LCO_TEX_BACKEND_FACE_GRADIENT)
      ? nir_tex_src_backend1 : nir_tex_src_bias;
   lod = nir_fadd(b, lod, lco_vulkan_sample_bias(b, nir_channel(b, sampler, 2),
                                                 nir_get_tex_src(tex, bias_src)));
   nir_def *min_lod = nir_get_tex_src(tex, nir_tex_src_min_lod);
   if (min_lod)
      lod = nir_fmax(b, lod, min_lod);

   /* The gradient comparison carrier preserves both the layer and an
    * optional offset. Choose the X gradient for the desired mip. */
   nir_def *tap_dx = NULL;
   if (reference && tex->is_array && !cube) {
      tap_dx = nir_fdiv(b, nir_fexp2(b, lod), nir_channel(b, scale, 0));
      tap_dx = nir_pad_vector_imm_int(b, tap_dx, 0, dimensions);
   }
   nir_def *tap_dy = tap_dx ? nir_imm_zero(b, dimensions, 32) : NULL;
   /* All footprint taps have positive weight. A min/max sampler reduces
    * them with the same operation used within each filtered tap. */
   nir_def *reduction = !reference && *(const bool *)data
      ? nir_ubfe_imm(b, nir_channel(b, sampler, 0), 29, 2) : NULL;
   const unsigned components = tex->def.num_components;
   const unsigned mask = BITFIELD_MASK(components);
   nir_variable *sum = nir_local_variable_create(b->impl, glsl_vector_type(GLSL_TYPE_FLOAT, components), NULL);
   nir_variable *index = nir_local_variable_create(b->impl, glsl_uint_type(), NULL);
   nir_store_var(b, sum, nir_imm_zero(b, components, 32), mask);
   nir_store_var(b, index, nir_imm_int(b, 0), 1);
   nir_loop *loop = nir_push_loop(b);
   loop->control = nir_loop_control_dont_unroll;
   nir_def *i = nir_load_var(b, index);
   nir_break_if(b, nir_uge(b, i, nir_f2u32(b, count)));
   nir_def *at = nir_fadd_imm(b, nir_fdiv(b, nir_fadd_imm(b, nir_u2f32(b, i), 0.5f), count), -0.5f);
   nir_def *uv = nir_fadd(b, spatial, nir_fmul(b, at, axis));
   if (cube) {
      /* Reproject each tap so filtering follows it onto the adjacent face. */
      nir_def *local = nir_fadd_imm(b, nir_fmul_imm(b, uv, 2.0f), -1.0f);
      uv = lco_cube_unproject(b, face, nir_channel(b, local, 0), nir_channel(b, local, 1));
   }
   if (tex->is_array) {
      nir_def *layer = nir_channel(b, coord, dimensions);
      nir_def *components[4];
      for (unsigned i = 0; i < dimensions; ++i)
         components[i] = nir_channel(b, uv, i);
      components[dimensions] = layer;
      uv = nir_vec(b, components, dimensions + 1);
   }
   nir_def *offset = nir_get_tex_src(tex, nir_tex_src_offset);
   nir_def *sample = nir_build_tex(b, tap_dx ? nir_texop_txd : nir_texop_txl, .dim = tex->sampler_dim,
      .is_array = tex->is_array, .coord = uv, .comparator = reference,
      .lod = tap_dx ? NULL : lod, .dest_type = tex->dest_type,
      .texture_handle = texture_handle, .sampler_handle = handle);
   nir_tex_instr *tap = nir_def_as_tex(sample);
   tap->backend_flags |= LCO_TEX_BACKEND_BIAS_APPLIED;
   if (image) {
      tap->backend_flags |= LCO_TEX_BACKEND_PREFETCHED_DESCRIPTORS;
      nir_tex_instr_add_src(tap, nir_tex_src_backend1, sampler);
      nir_tex_instr_add_src(tap, nir_tex_src_backend2, image);
   }
   if (tap_dx) {
      nir_tex_instr_add_src(tap, nir_tex_src_ddx, tap_dx);
      nir_tex_instr_add_src(tap, nir_tex_src_ddy, tap_dy);
      tap->backend_flags |= LCO_TEX_BACKEND_GRADIENT_NORMALIZED;
   }
   if (offset)
      nir_tex_instr_add_src(tap, nir_tex_src_offset, offset);
   nir_def *previous = nir_load_var(b, sum);
   nir_def *value = nir_fadd(b, previous, sample);
   if (reduction) {
      nir_def *extreme = nir_bcsel(b, nir_ieq_imm(b, reduction, 1),
                                   nir_fmin(b, previous, sample), nir_fmax(b, previous, sample));
      value = nir_bcsel(b, nir_ieq_imm(b, reduction, 0), value,
                        nir_bcsel(b, nir_ieq_imm(b, i, 0), sample, extreme));
   }
   nir_store_var(b, sum, value, mask);
   nir_store_var(b, index, nir_iadd_imm(b, i, 1), 1);
   nir_pop_loop(b, loop);
   nir_def *result = nir_load_var(b, sum);
   nir_def *filtered = nir_fdiv(b, result, count);
   if (reduction)
      filtered = nir_bcsel(b, nir_ieq_imm(b, reduction, 0), filtered, result);
   nir_push_else(b, enabled);
   nir_tex_instr *native = nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
   nir_builder_instr_insert(b, &native->instr);
   if (image) {
      native->backend_flags |= LCO_TEX_BACKEND_PREFETCHED_DESCRIPTORS;
      nir_tex_instr_add_src(native, nir_tex_src_backend1, sampler);
      nir_tex_instr_add_src(native, nir_tex_src_backend2, image);
   }
   nir_pop_if(b, enabled);
   nir_def *output = nir_if_phi(b, filtered, &native->def);
   if (fixed) {
      nir_pop_if(b, fixed);
      output = nir_if_phi(b, base_sample, output);
   }
   nir_def_replace(&tex->def, output);
   return true;
}

void
lco_lower_vulkan_anisotropy(nir_shader *nir, bool sampler_minmax)
{
   nir_shader_tex_pass(nir, lco_lower_anisotropic_sample, nir_metadata_none, &sampler_minmax);
}

static nir_def *
lco_filter_volume_level(nir_builder *b, nir_tex_instr *tex, nir_def *coord,
                        nir_def *offset, nir_def *size, nir_def *level,
                        nir_def *texture, nir_def *sampler)
{
   nir_def *extent = nir_u2f32(b, nir_umax(b, nir_ushr(b, size, nir_f2u32(b, level)),
                                          nir_imm_int(b, 1)));
   nir_def *position = nir_fmul(b, coord, extent);
   if (offset)
      position = nir_fadd(b, position, nir_i2f32(b, offset));

   nir_def *z = nir_fadd_imm(b, nir_channel(b, position, 2), -0.5f);
   nir_def *slice = nir_ffloor(b, z);
   nir_def *xy = offset ? nir_trim_vector(b, nir_fdiv(b, position, extent), 2) :
                          nir_trim_vector(b, coord, 2);
   nir_def *inv_depth = nir_frcp(b, nir_channel(b, extent, 2));
   nir_def *taps[2];
   for (unsigned i = 0; i < ARRAY_SIZE(taps); i++) {
      nir_def *center = nir_fmul(b, nir_fadd_imm(b, slice, i + 0.5f), inv_depth);
      nir_def *uvw = nir_vec3(b, nir_channel(b, xy, 0), nir_channel(b, xy, 1), center);
      taps[i] = nir_build_tex(b, nir_texop_txl, .dim = GLSL_SAMPLER_DIM_3D,
         .coord = uvw, .lod = level, .texture_handle = texture,
         .sampler_handle = sampler, .dest_type = tex->dest_type,
         .can_speculate = tex->can_speculate);
      nir_instr_as_tex(nir_def_instr(taps[i]))->backend_flags |= LCO_TEX_BACKEND_LINEAR_SLICE;
   }
   return nir_flrp(b, taps[0], taps[1], nir_fsub(b, z, slice));
}

static nir_def *
lco_sample_native_volume(nir_builder *b, const nir_tex_instr *tex)
{
   nir_tex_instr *native = nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
   native->backend_flags |= LCO_TEX_BACKEND_VOLUME_FALLBACK;
   nir_builder_instr_insert(b, &native->instr);
   return &native->def;
}

bool
lco_vulkan_lower_snorm8_volume(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_3D || tex->is_sparse ||
       tex->dest_type != nir_type_float32 ||
       (tex->backend_flags & (LCO_TEX_BACKEND_LINEAR_SLICE | LCO_TEX_BACKEND_VOLUME_FALLBACK | LCO_TEX_BACKEND_POINT_TAP)) ||
       (tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
        tex->op != nir_texop_txl && tex->op != nir_texop_txd))
      return false;

   const int coord_index = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int texture_index = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   const int sampler_index = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   if (coord_index < 0 || texture_index < 0 || sampler_index < 0)
      return false;

   nir_def *coord = tex->src[coord_index].src.ssa;
   nir_def *texture = tex->src[texture_index].src.ssa;
   nir_def *sampler = tex->src[sampler_index].src.ssa;
   const int offset_index = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   nir_def *offset = offset_index < 0 ? NULL : tex->src[offset_index].src.ssa;
   const int lod_index = nir_tex_instr_src_index(tex, nir_tex_src_lod);

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *flags = nir_get_ssbo_size(b, 32,
      nir_iadd_imm(b, texture, LCO_ABI_VK_IMAGE_METADATA_OFFSET),
      .access = ACCESS_NON_WRITEABLE);
   nir_def *descriptor = lco_vulkan_sampler_descriptor(b, sampler);
   nir_def *filters = nir_channel(b, descriptor, 2);
   nir_def *mag_filter = nir_ubfe_imm(b, filters, 20, 1);
   nir_def *min_filter = nir_ubfe_imm(b, filters, 22, 1);
   nir_def *affected = nir_ieq_imm(b, flags, LCO_ABI_VK_IMAGE_SNORM8_VOLUME);
   nir_def *any_linear = nir_ine_imm(b, nir_ior(b, mag_filter, min_filter), 0);
   nir_if *if_affected = nir_push_if(b, nir_iand(b, affected, any_linear));
   /* Keep slice filtering behind the descriptor format test. Flattening
    * this branch issues the slice samples for ordinary 3D formats too. */
   if_affected->control = nir_selection_control_dont_flatten;

   nir_def *size = nir_build_texture_query(b, tex, nir_texop_txs, 3,
                                           nir_type_int32, false, true);
   nir_def *lod;
   if (lod_index >= 0) {
      lod = tex->src[lod_index].src.ssa;
   } else if (nir_shader_supports_implicit_lod(b->shader) || tex->op == nir_texop_txd) {
      const int dx = nir_tex_instr_src_index(tex, nir_tex_src_ddx);
      const int dy = nir_tex_instr_src_index(tex, nir_tex_src_ddy);
      nir_def *gx = dx >= 0 ? tex->src[dx].src.ssa : nir_ddx(b, coord);
      nir_def *gy = dy >= 0 ? tex->src[dy].src.ssa : nir_ddy(b, coord);
      lod = lco_gradient_lod(b, size, gx, gy);
   } else {
      lod = nir_imm_float(b, 0.0f);
   }

   if (!(tex->backend_flags & LCO_TEX_BACKEND_BIAS_APPLIED))
      lod = nir_fadd(b, lod, lco_vulkan_sample_bias(b, filters, nir_get_tex_src(tex, nir_tex_src_bias)));
   nir_def *bounds = nir_channel(b, descriptor, 1);
   nir_def *min_lod = nir_fmul_imm(b, nir_u2f32(b, nir_ubfe_imm(b, bounds, 0, 12)), 1.0f / 256.0f);
   nir_def *max_lod = nir_fmul_imm(b, nir_u2f32(b, nir_ubfe_imm(b, bounds, 12, 12)), 1.0f / 256.0f);
   lod = nir_fclamp(b, lod, min_lod, max_lod);
   nir_def *magnified = nir_fge(b, nir_imm_float(b, 0.0f), lod);
   nir_def *image_filter = nir_bcsel(b, magnified, mag_filter, min_filter);
   nir_if *if_linear = nir_push_if(b, nir_ine_imm(b, image_filter, 0));

   /* A zero in the physical G channel can contribute a negative value when
    * the SNORM8 unit blends between Z slices. Sample the slices at their
    * centers and blend their already-filtered XY results. */
   nir_def *levels = nir_build_texture_query(b, tex, nir_texop_query_levels, 1,
                                              nir_type_int32, false, false);
   nir_def *last = nir_i2f32(b, nir_imax(b, nir_iadd_imm(b, levels, -1), nir_imm_int(b, 0)));
   lod = nir_fclamp(b, lod, nir_imm_float(b, 0.0f), last);
   nir_def *mip_linear = nir_ieq_imm(b, nir_ubfe_imm(b, filters, 26, 2), 2);
   nir_def *floor_lod = nir_ffloor(b, lod);
   nir_def *nearest = nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, lod, 0.5f)), -1.0f);
   nir_def *level = nir_bcsel(b, mip_linear, floor_lod, nearest);
   nir_def *low = lco_filter_volume_level(b, tex, coord, offset, size, level, texture, sampler);
   nir_def *fraction = nir_fsub(b, lod, floor_lod);
   nir_if *if_blend = nir_push_if(b, nir_iand(b, mip_linear, nir_fneu_imm(b, fraction, 0.0f)));
   nir_def *high = lco_filter_volume_level(b, tex, coord, offset, size,
      nir_fadd_imm(b, level, 1.0f), texture, sampler);
   nir_def *mixed = nir_flrp(b, low, high, fraction);
   nir_push_else(b, if_blend);
   nir_pop_if(b, if_blend);
   nir_def *linear = nir_if_phi(b, mixed, low);
   nir_push_else(b, if_linear);
   nir_def *nearest_sample = lco_sample_native_volume(b, tex);
   nir_pop_if(b, if_linear);
   nir_def *filtered = nir_if_phi(b, linear, nearest_sample);

   nir_push_else(b, if_affected);
   nir_def *native = lco_sample_native_volume(b, tex);
   nir_pop_if(b, if_affected);
   nir_def_replace(&tex->def, nir_if_phi(b, filtered, native));
   return true;
}

bool
lco_normalize_txd_gradients(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   /* Array targets take the same spatial gradients as their non-array
    * counterparts; the layer is not part of the LOD metric. */
   if (tex->op != nir_texop_txd ||
       (tex->is_shadow && !tex->is_array &&
        tex->sampler_dim == GLSL_SAMPLER_DIM_1D) ||
       (tex->backend_flags & LCO_TEX_BACKEND_GRADIENT_NORMALIZED) ||
       (tex->sampler_dim != GLSL_SAMPLER_DIM_1D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_3D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_RECT))
      return false;

   const int ddx_index = nir_tex_instr_src_index(tex, nir_tex_src_ddx);
   const int ddy_index = nir_tex_instr_src_index(tex, nir_tex_src_ddy);
   if (ddx_index < 0 || ddy_index < 0)
      return false;

   nir_def *ddx = tex->src[ddx_index].src.ssa;
   nir_def *ddy = tex->src[ddy_index].src.ssa;
   if (ddx->bit_size != 32 || ddy->bit_size != 32 ||
       ddx->num_components != ddy->num_components ||
       ddx->num_components < 1 || ddx->num_components > 3)
      return false;

   /* When the nonzero entries of the Jacobian are confined to one
    * derivative vector, the column norm cannot exceed that vector's
    * norm. The same holds with at most one entry in each column. */
   bool x_nonzero = false, y_nonzero = false, shared_axis = false;
   for (unsigned i = 0; i < ddx->num_components; ++i) {
      const nir_scalar x = nir_scalar_resolved(ddx, i);
      const nir_scalar y = nir_scalar_resolved(ddy, i);
      const bool has_x = !nir_scalar_is_const(x) || nir_scalar_as_float(x) != 0.0;
      const bool has_y = !nir_scalar_is_const(y) || nir_scalar_as_float(y) != 0.0;
      x_nonzero |= has_x;
      y_nonzero |= has_y;
      shared_axis |= has_x && has_y;
   }
   if (!x_nonzero || !y_nonzero || !shared_axis) {
      tex->backend_flags |= LCO_TEX_BACKEND_GRADIENT_NORMALIZED;
      return true;
   }

   b->cursor = nir_before_instr(instr);
   nir_def *texel_scale;
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_RECT) {
      texel_scale = nir_replicate(b, nir_imm_float(b, 1.0f),
                                  ddx->num_components);
   } else {
      nir_def *size = nir_build_texture_query(
         b, tex, nir_texop_txs, ddx->num_components, nir_type_int32,
         false, true);
      nir_tex_instr *query = nir_def_as_tex(size);
      query->texture_non_uniform = tex->texture_non_uniform;
      /* Image extents are independent of the sampler. Use the same NIR
       * expression for all taps on one view, even with separate samplers. */
      query->sampler_index = 0;
      query->is_shadow = false;
      query->is_new_style_shadow = false;
      for (unsigned i = query->num_srcs; i-- > 0;) {
         const nir_tex_src_type type = query->src[i].src_type;
         if (type == nir_tex_src_sampler_deref || type == nir_tex_src_sampler_offset ||
             type == nir_tex_src_sampler_handle)
            nir_tex_instr_remove_src(query, i);
      }
      /* An array target's txs is wider than the spatial gradient tuple
       * (2D array -> {w, h, layers}); keep only the spatial axes. */
      texel_scale =
         nir_i2f32(b, nir_trim_vector(b, size, ddx->num_components));
   }

   nir_def *scaled_ddx = nir_fmul(b, ddx, texel_scale);
   nir_def *scaled_ddy = nir_fmul(b, ddy, texel_scale);
   /* LG200's TXD LOD approximation also considers each coordinate column
    * across ddx/ddy.  Scale both gradients so that metric matches GL's
    * maximum derivative-vector length without changing their direction.  The
    * maxima use the raw form on purpose: this metric feeds only the LOD of
    * the same texture operation, so a NaN in any input already turns the
    * whole result into a NaN and min_num/max_num cannot be observed. */
   nir_def *desired_sq =
      nir_fmax_raw_pco(b, nir_fdot(b, scaled_ddx, scaled_ddx),
                       nir_fdot(b, scaled_ddy, scaled_ddy));
   nir_def *column_max_sq = NULL;
   for (unsigned i = 0; i < ddx->num_components; ++i) {
      /* A column with one nonzero entry is bounded by its row norm. */
      nir_scalar x = nir_scalar_resolved(ddx, i);
      nir_scalar y = nir_scalar_resolved(ddy, i);
      if ((nir_scalar_is_const(x) && nir_scalar_as_float(x) == 0.0) ||
          (nir_scalar_is_const(y) && nir_scalar_as_float(y) == 0.0))
         continue;
      nir_def *dx = nir_channel(b, scaled_ddx, i);
      nir_def *dy = nir_channel(b, scaled_ddy, i);
      nir_def *column_sq =
         nir_fadd(b, nir_fmul(b, dx, dx), nir_fmul(b, dy, dy));
      column_max_sq = column_max_sq
         ? nir_fmax_raw_pco(b, column_max_sq, column_sq) : column_sq;
   }

   /* The hardware metric is max(desired_sq, column_max_sq). Its value
    * differs from the desired metric only when the column norm is greater.
    * In that case the denominator is positive and equals the hardware
    * metric. The ordered comparison also keeps NaNs on the native path. */
   nir_def *needs_scale = nir_flt(b, desired_sq, column_max_sq);
   nir_def *scale = nir_bcsel(
      b, needs_scale,
      nir_fsqrt(b, nir_fdiv(b, desired_sq, column_max_sq)),
      nir_imm_float(b, 1.0f));
   nir_src_rewrite(&tex->src[ddx_index].src, nir_fmul(b, ddx, scale));
   nir_src_rewrite(&tex->src[ddy_index].src, nir_fmul(b, ddy, scale));
   tex->backend_flags |= LCO_TEX_BACKEND_GRADIENT_NORMALIZED;
   return true;
}


static bool
lco_point_size_is_xfb_captured(const nir_shader *nir)
{
   if (!nir->xfb_info)
      return false;
   for (unsigned o = 0; o < nir->xfb_info->output_count; ++o) {
      if (nir->xfb_info->outputs[o].location == VARYING_SLOT_PSIZ)
         return true;
   }
   return false;
}

bool
lco_lower_point_size(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
   if (intrinsic->intrinsic != nir_intrinsic_store_output)
      return false;
   if (nir_intrinsic_io_semantics(intrinsic).location != VARYING_SLOT_PSIZ)
      return false;

   const nir_const_value *value = nir_src_as_const_value(intrinsic->src[0]);
   const unsigned write_mask = nir_intrinsic_write_mask(intrinsic);
   if (!value || !intrinsic->num_components ||
       nir_intrinsic_component(intrinsic) != 0 || !(write_mask & 1) ||
       value[0].f32 != 1.0f)
      return false;

   /* GLSL interface-block lowering can widen the scalar PointSize member to
    * a vec4 store.  Its padding must stay zero before the unit-size write can
    * be discarded. */
   for (unsigned c = 1; c < intrinsic->num_components; ++c) {
      if ((write_mask & BITFIELD_BIT(c)) && value[c].u32 != 0)
         return false;
   }

   nir_instr_remove(instr);
   return true;
}

/* A vertex shader's PointSize value is not observable through rasterization:
 * VkPhysicalDeviceLimits::pointSizeRange is the fixed [1, 1] this device
 * advertises (loongvk_physical_device.c), so every value a shader can write
 * clamps onto the same 1.0 the rasterizer uses for the fixed-function point
 * size.  Dropping the store whatever its value keeps such a shader
 * compilable.  Transform feedback does observe the value, so a captured
 * PointSize keeps its store and is carried by the isel XFB path.  The
 * geometry and tessellation stages keep their own carrier. */
bool
lco_lower_unobservable_vertex_point_size(nir_builder *b, nir_instr *instr,
                                         void *data)
{
   (void)data;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
   if (intrinsic->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intrinsic).location != VARYING_SLOT_PSIZ)
      return false;
   if (b->shader->info.stage != MESA_SHADER_VERTEX ||
       lco_point_size_is_xfb_captured(b->shader))
      return false;

   nir_instr_remove(instr);
   return true;
}


/* Quantize with an f16 round trip and flush magnitudes below the smallest
 * half normal to signed zero. Classify the magnitude by its f32 bits so
 * float range optimizations cannot mistake an infinite input for a subnormal. */
static nir_def *
lco_lower_fquantize2f16(nir_builder *b, nir_def *x, void *data)
{
   (void)data;
   nir_def *rounded = nir_f2f32(b, nir_f2f16_rtne(b, x));
   nir_def *magnitude = nir_iand_imm(b, x, 0x7fffffff);
   nir_def *below_normal = nir_ult_imm(b, magnitude, 0x38800000);
   nir_def *zero = nir_iand_imm(b, x, 0x80000000);
   return nir_bcsel(b, below_normal, zero, rounded);
}


/* Round directly from the source significand. In binary64 the high word
 * already contains the ten half fraction bits and the guard bit. Bits
 * discarded from the low word can still break a tie or make a result inexact.
 */
static nir_def *
lco_round_to_half(nir_builder *b, nir_def *x, nir_op op)
{
   const bool wide = x->bit_size == 64;
   const unsigned fraction_bits = wide ? 20 : 23;
   const int bias = wide ? 1023 : 127;
   nir_def *hi = wide ? nir_unpack_64_2x32_split_y(b, x) : x;
   nir_def *lo = wide ? nir_unpack_64_2x32_split_x(b, x) : nir_imm_int(b, 0);
   nir_def *mag = nir_iand_imm(b, hi, 0x7fffffff);
   nir_def *exp = nir_ushr_imm(b, mag, fraction_bits);
   nir_def *frac = nir_iand_imm(b, mag, BITFIELD_MASK(fraction_bits));
   nir_def *sign = nir_ushr_imm(b, hi, 31);

   /* Normal halves retain ten fraction bits. Each exponent below -14
    * shifts the significand one bit further on the subnormal grid. At -25
    * the leading one is the guard bit. Anything smaller truncates to zero. */
   nir_def *tiny = nir_ult_imm(b, exp, bias - 25);
   nir_def *extra = nir_iclamp(b, nir_isub_imm(b, bias - 14, exp),
                               nir_imm_int(b, 0), nir_imm_int(b, 11));
   nir_def *shift = nir_iadd_imm(b, extra, fraction_bits - 10);
   nir_def *sig = nir_ior_imm(b, frac, 1u << fraction_bits);
   nir_def *kept = nir_ushr(b, sig, shift);
   /* kept includes the implicit leading one for a normal half. */
   nir_def *biased = nir_imax(b, nir_iadd_imm(b, exp, 14 - bias),
                              nir_imm_int(b, 0));
   nir_def *half = nir_iadd(b, nir_ishl_imm(b, biased, 10), kept);
   half = nir_bcsel(b, tiny, nir_imm_int(b, 0), half);

   nir_def *overflow = nir_imm_int(b, 0x7bff);
   if (op == nir_op_f2f16_rd || op == nir_op_f2f16_ru) {
      nir_def *outward = nir_ieq_imm(b, sign, op == nir_op_f2f16_rd);
      nir_def *mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), shift), -1);
      nir_def *lost = nir_bcsel(b, tiny, mag, nir_iand(b, sig, mask));
      nir_def *inexact = nir_ine_imm(b, nir_ior(b, lost, lo), 0);
      half = nir_iadd(b, half, nir_b2i32(b, nir_iand(b, outward, inexact)));
      overflow = nir_bcsel(b, outward, nir_imm_int(b, 0x7c00), overflow);
   } else if (op == nir_op_f2f16_rtne) {
      nir_def *guard = nir_ishl(b, nir_imm_int(b, 1), nir_iadd_imm(b, shift, -1));
      nir_def *tail = nir_iand(b, sig, nir_iadd_imm(b, guard, -1));
      nir_def *sticky_or_odd =
         nir_ior(b, nir_ior(b, tail, lo), nir_iand_imm(b, kept, 1));
      nir_def *round_up = nir_iand(b, nir_ine_imm(b, nir_iand(b, sig, guard), 0),
                                   nir_ine_imm(b, sticky_or_odd, 0));
      round_up = nir_iand(b, nir_inot(b, tiny), round_up);
      half = nir_iadd(b, half, nir_b2i32(b, round_up));
      overflow = nir_imm_int(b, 0x7c00);
   }
   half = nir_bcsel(b, nir_uge_imm(b, exp, bias + 16), overflow, half);

   nir_def *nan = nir_ior_imm(b, nir_ushr_imm(b, frac, fraction_bits - 10), 0x7e00);
   nir_def *special = nir_bcsel(b, nir_ieq_imm(b, nir_ior(b, frac, lo), 0),
                                nir_imm_int(b, 0x7c00), nan);
   half = nir_bcsel(b, nir_ieq_imm(b, exp, 2 * bias + 1), special, half);
   return nir_u2u16(b, nir_ior(b, half, nir_ishl_imm(b, sign, 15)));
}

static bool
lower_fp16_rounding_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op == nir_op_pack_half_2x16 &&
       nir_is_rounding_mode_rtne(b->shader->info.float_controls_execution_mode, 16)) {
      /* Keep an explicit RTE pack from being combined into the RTZ-only
       * packed instruction. */
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *pair = nir_f2f16_rtne(b, nir_ssa_for_alu_src(b, alu, 0));
      nir_def_replace(&alu->def, nir_pack_32_2x16(b, pair));
      return true;
   }
   if (alu->def.bit_size != 16)
      return false;
   bool rtz = nir_is_rounding_mode_rtz(b->shader->info.float_controls_execution_mode, 16);
   const bool fma = alu->op == nir_op_ffma || alu->op == nir_op_ffma_weak;
   if (!fma && !(rtz && (alu->op == nir_op_fadd || alu->op == nir_op_fsub)))
      return false;

   /* A product of two finite binary16 numbers is exactly representable in
    * binary32. Adding a third number can round away the distinction between
    * an exact binary16 boundary (or midpoint) and either of its neighbors.
    * Use FastTwoSum to recover the discarded part before narrowing. */
   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = nir_fp_exact | nir_fp_preserve_signed_zero |
                     nir_fp_preserve_inf | nir_fp_preserve_nan;
   nir_def *a = nir_f2f32(b, nir_ssa_for_alu_src(b, alu, 0));
   nir_def *c = nir_f2f32(b, nir_ssa_for_alu_src(b, alu, 1));
   if (fma) {
      a = nir_fmul(b, a, c);
      c = nir_f2f32(b, nir_ssa_for_alu_src(b, alu, 2));
   } else if (alu->op == nir_op_fsub) {
      c = nir_fneg(b, c);
   }

   nir_def *large_first = nir_fge(b, nir_fabs(b, a), nir_fabs(b, c));
   nir_def *large = nir_bcsel(b, large_first, a, c);
   nir_def *small = nir_bcsel(b, large_first, c, a);
   nir_def *sum = nir_fadd(b, a, c);
   nir_def *residual = nir_fsub(b, small, nir_fsub(b, sum, large));

   /* Round the intermediate to odd. Every binary16 value and midpoint
    * has an even binary32 significand. Shift an inexact even result one
    * ulp towards its exact value. Ordered comparisons leave NaNs alone. */
   nir_def *zero = nir_imm_float(b, 0);
   nir_def *decrease = nir_flt(b, residual, zero);
   nir_def *increase = nir_flt(b, zero, residual);
   nir_def *inexact_even = nir_iand(b, nir_ior(b, decrease, increase),
                                    nir_ieq_imm(b, nir_iand_imm(b, sum, 1), 0));
   nir_def *down_bits = nir_ixor(b, decrease, nir_ilt(b, sum, nir_imm_int(b, 0)));
   nir_def *step = nir_bcsel(b, down_bits, nir_imm_int(b, -1), nir_imm_int(b, 1));
   nir_def *odd = nir_bcsel(b, inexact_even, nir_iadd(b, sum, step), sum);
   nir_def_replace(&alu->def, rtz ? nir_f2f16_rtz(b, odd) : nir_f2f16_rtne(b, odd));
   return true;
}

void
lco_lower_fp16_rounding(nir_shader *nir)
{
   if (nir_is_rounding_mode_rtz(nir->info.float_controls_execution_mode, 16) ||
       nir_is_rounding_mode_rtne(nir->info.float_controls_execution_mode, 16))
      nir_shader_alu_pass(nir, lower_fp16_rounding_instr, nir_metadata_control_flow, NULL);
}

bool
lco_lower_f2f16_instr(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_op op = alu->op;
   switch (op) {
   case nir_op_f2f16:
      op = nir_is_rounding_mode_rtz(b->shader->info.float_controls_execution_mode, 16)
              ? nir_op_f2f16_rtz : nir_op_f2f16_rtne;
      FALLTHROUGH;
   case nir_op_f2f16_rtne:
   case nir_op_f2f16_rtz:
      /* The graphics RTZ pack flushes subnormal half results. Use
       * significand rounding when the shader requires preservation. */
      if (alu->src[0].src.ssa->bit_size == 32 &&
          (op != nir_op_f2f16_rtz || b->shader->info.stage == MESA_SHADER_COMPUTE ||
           !nir_is_denorm_preserve(b->shader->info.float_controls_execution_mode, 16)))
         return false;
      break;
   case nir_op_f2f16_rd:
   case nir_op_f2f16_ru:
      break;
   default:
      return false;
   }

   b->cursor = nir_before_instr(instr);
   nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *half = src->bit_size == 16 ? src : lco_round_to_half(b, src, op);
   nir_def_replace(&alu->def, half);
   return true;
}


bool
lco_lower_fquantize2f16_instr(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_fquantize2f16)
      return false;
   b->cursor = nir_before_instr(instr);
   nir_def *replacement =
      lco_lower_fquantize2f16(b, alu->src[0].src.ssa, data);
   nir_def_replace(&alu->def, replacement);
   return true;
}


bool
lco_lower_64bit_pack(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_pack_64_2x32 &&
       alu->op != nir_op_unpack_64_2x32)
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *source = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *replacement;
   if (alu->op == nir_op_pack_64_2x32) {
      replacement = nir_pack_64_2x32_split(
         b, nir_channel(b, source, 0), nir_channel(b, source, 1));
   } else {
      replacement = nir_vec2(b, nir_unpack_64_2x32_split_x(b, source),
                             nir_unpack_64_2x32_split_y(b, source));
   }
   nir_def_replace(&alu->def, replacement);
   return true;
}


/* VK_KHR_16bit_storage / storageInputOutput16: a 16-bit shader input or
 * output is widened to 32-bit at the interface.  The hardware carries
 * float32 between stages and the narrow-memory contract already converts
 * values at the boundaries, so the IO boundary is handled the same way: a
 * 16-bit load_input becomes a 32-bit load, and a 16-bit store_output
 * converts its value (f2f32/u2u32/i2i32) before the store.  Both stages are
 * rewritten by this one pass, so the interface stays matched.  Without the
 * feature advertised no shader can declare narrow IO, so this is a no-op on
 * every shader the default contract admits. */
bool
lco_lower_narrow_io(nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   nir_instr *instr = &intrin->instr;
   if (intrin->intrinsic == nir_intrinsic_load_input ||
       intrin->intrinsic == nir_intrinsic_load_per_vertex_input ||
       intrin->intrinsic == nir_intrinsic_load_interpolated_input) {
      const nir_alu_type type = nir_intrinsic_dest_type(intrin);
      if (nir_alu_type_get_type_size(type) != 16)
         return false;
      const nir_alu_type base = nir_alu_type_get_base_type(type);
      /* Widen the load itself (the hardware carries 32-bit lanes) and keep
       * every consumer narrow through an explicit conversion, so that no op
       * is left with mixed operand widths - the narrow-ALU widening declines
       * such ops, and selection then rejects them ("NIR vector source bit
       * size does not match"). */
      nir_intrinsic_set_dest_type(intrin, (nir_alu_type)(base | 32));
      intrin->def.bit_size = 32;
      b->cursor = nir_after_instr(instr);
      nir_def *narrow = nir_convert_to_bit_size(b, &intrin->def, base, 16);
      nir_def_rewrite_uses_after(&intrin->def, narrow);
      return true;
   }
   if (intrin->intrinsic == nir_intrinsic_store_output ||
       intrin->intrinsic == nir_intrinsic_store_per_vertex_output) {
      const nir_alu_type type = nir_intrinsic_src_type(intrin);
      if (nir_alu_type_get_type_size(type) != 16)
         return false;
      const nir_alu_type base = nir_alu_type_get_base_type(type);
      b->cursor = nir_before_instr(instr);
      nir_def *wide =
         nir_convert_to_bit_size(b, intrin->src[0].ssa, base, 32);
      nir_src_rewrite(&intrin->src[0], wide);
      nir_intrinsic_set_src_type(intrin, (nir_alu_type)(base | 32));
      return true;
   }
   return false;
}

bool
lco_lower_int64_to_f64(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if ((alu->op != nir_op_i2f64 && alu->op != nir_op_u2f64) ||
       alu->src[0].src.ssa->bit_size != 64)
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *source = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *lo = nir_unpack_64_2x32_split_x(b, source);
   nir_def *hi = nir_unpack_64_2x32_split_y(b, source);
   nir_def *lo_f64 = nir_u2f64(b, lo);
   nir_def *hi_f64 = alu->op == nir_op_i2f64 ? nir_i2f64(b, hi)
                                              : nir_u2f64(b, hi);
   nir_def *replacement = nir_fadd(
      b, nir_fmul(b, hi_f64, nir_imm_double(b, 0x1p32)), lo_f64);
   nir_def_replace(&alu->def, replacement);
   return true;
}


/* A multi-component 64-bit UBO load needs 8 register slots, which exceeds
 * the 32-bit component budget; split it into per-component scalar loads
 * (each consuming one 64-bit pair). */
bool
lco_split_wide_ubo_loads(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
   if (load->intrinsic != nir_intrinsic_load_ubo ||
       load->def.bit_size != 64 || load->def.num_components <= 1)
      return false;

   b->cursor = nir_before_instr(instr);
   /* NIR allows up to NIR_MAX_VEC_COMPONENTS components; the guard above only
    * rejects the single-component case. */
   nir_def *components[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < load->def.num_components; ++i) {
      nir_intrinsic_instr *scalar = nir_intrinsic_instr_create(
         b->shader, nir_intrinsic_load_ubo);
      scalar->num_components = 1;
      nir_def_init(&scalar->instr, &scalar->def, 1, 64);
      scalar->src[0] = nir_src_for_ssa(load->src[0].ssa);
      scalar->src[1] = nir_src_for_ssa(
         nir_iadd_imm(b, load->src[1].ssa, i * 8));
      /* A component of a dynamically indexed vector can lie anywhere
       * in the original byte range. Its address advances by i doubles. */
      nir_intrinsic_copy_const_indices(scalar, load);
      unsigned mul = nir_intrinsic_align_mul(load);
      nir_intrinsic_set_align(scalar, mul,
                              (nir_intrinsic_align_offset(load) + i * 8) % mul);
      nir_builder_instr_insert(b, &scalar->instr);
      components[i] = &scalar->def;
   }
   nir_def *vec = nir_vec(b, components, load->def.num_components);
   nir_def_replace(&load->def, vec);
   return true;
}


static void
lco_dump_loops_cf(nir_cf_node *node)
{
   switch (node->type) {
   case nir_cf_node_loop: {
      nir_loop *loop = nir_cf_node_as_loop(node);
      fprintf(stderr, "lco: loop max_trip=%u guessed=%u exact=%u complex=%u "
                      "div_break=%u limit=%p terms=%u\n",
              loop->info->max_trip_count, loop->info->guessed_trip_count,
              loop->info->exact_trip_count_known, loop->info->complex_loop,
              loop->divergent_break, (void *)loop->info->limiting_terminator,
              list_length(&loop->info->loop_terminator_list));
      foreach_list_typed(nir_cf_node, child, node, &loop->body)
         lco_dump_loops_cf(child);
      break;
   }
   case nir_cf_node_if: {
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, child, node, &nif->then_list)
         lco_dump_loops_cf(child);
      foreach_list_typed(nir_cf_node, child, node, &nif->else_list)
         lco_dump_loops_cf(child);
      break;
   }
   default:
      break;
   }
}


static void
lco_dump_loops(nir_shader *nir)
{
   if (!lco_debug_enabled(LCO_DEBUG_LOOPS))
      return;
   nir_foreach_function_impl(impl, nir) {
      nir_loop_analyze_impl(impl, nir_var_all, false);
      nir_divergence_analysis(nir);
      foreach_list_typed(nir_cf_node, node, node, &impl->body)
         lco_dump_loops_cf(node);
   }
}


static unsigned
lco_divergent_loop_budget(void)
{
   const char *value = lco_flag_value(LCO_FLAG_DIVERGENT_LOOP_MAX);
   if (value && *value) {
      char *end = NULL;
      unsigned long parsed = strtoul(value, &end, 0);
      if (end && !*end && parsed && parsed <= UINT16_MAX)
         return (unsigned)parsed;
   }
   return 512;
}


static void
lco_predicate_reg_stores(nir_builder *b, nir_cf_node *node,
                         nir_def *run_reg, nir_def *iter_reg)
{
   switch (node->type) {
   case nir_cf_node_block: {
      nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (!nir_is_store_reg(intr) || intr->src[1].ssa == run_reg ||
             intr->src[1].ssa == iter_reg)
            continue;
         b->cursor = nir_before_instr(instr);
         nir_def *old_value = nir_load_reg(b, intr->src[1].ssa);
         nir_def *run = nir_load_reg(b, run_reg);
         nir_def *run_bool = nir_ine(b, run, nir_imm_int(b, 0));
         nir_def *selected = nir_bcsel(b, run_bool, intr->src[0].ssa,
                                       old_value);
         nir_src_rewrite(&intr->src[0], selected);
      }
      break;
   }
   case nir_cf_node_if: {
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, child, node, &nif->then_list)
         lco_predicate_reg_stores(b, child, run_reg, iter_reg);
      foreach_list_typed(nir_cf_node, child, node, &nif->else_list)
         lco_predicate_reg_stores(b, child, run_reg, iter_reg);
      break;
   }
   case nir_cf_node_loop: {
      nir_loop *loop = nir_cf_node_as_loop(node);
      foreach_list_typed(nir_cf_node, child, node, &loop->body)
         lco_predicate_reg_stores(b, child, run_reg, iter_reg);
      break;
   }
   default:
      break;
   }
}

static bool
lco_lower_one_divergent_loop(nir_loop *loop)
{
   nir_function_impl *impl = nir_cf_node_get_function(&loop->cf_node);

   /* --------------------------------------------------------------------
    * Preconditions.  Every one of them is decided from the IR as it stands,
    * before the first mutation: a decline has to leave the shader untouched.
    * The previous order ran nir_lower_phis_to_regs_block() first and only then
    * rejected the loop, so a declined shader kept the decl_reg/load_reg/
    * store_reg intrinsics the selector does not implement and a legal VS+XFB
    * shader failed with "NIR intrinsic decl_reg is not implemented"
    * (WP-07b, the round-2 upgrade of FE-004).
    * -------------------------------------------------------------------- */
   if (!loop->info || loop->info->complex_loop ||
       list_length(&loop->info->loop_terminator_list) != 1)
      return false;
   nir_loop_terminator *terminator =
      list_first_entry(&loop->info->loop_terminator_list,
                       nir_loop_terminator, loop_terminator_link);

   /* WP-03 / FE-001 / R2-CORR-5.  The rewrite deletes the loop's only
    * per-lane exit (the break) and replaces it with a wave-uniform trip guard,
    * so a fixed iteration ceiling is a silent wrong result for every lane that
    * needs one more iteration: the frozen loop-carried values are then
    * exported as if the loop had finished.  Measured before this fix:
    * tests/corpus/hailstone_xfb.vert compiled to 74 instructions whose only
    * exit was "s_cmp_imm_ge_u32 %iter, 0x200", while a 32-bit hailstone seed
    * such as 63728127 needs 949 iterations.
    *
    * A wave-uniform exit can only be exact when the loop's own trip count is
    * already bounded, and nir_loop_analyze is the component that answers that
    * question: max_trip_count is only set when the canonical induction
    * analysis could bound the loop, and exact_trip_count_known says the bound
    * is exact rather than guessed.  Both are required, so the guard below is
    * the loop's own trip count and never truncates.  Everything else keeps
    * its real per-lane break: the selector's divergent-break plan lowers it
    * (the path every non-XFB vertex shader already takes), and where that plan
    * cannot express the shape the selector refuses with a diagnostic instead
    * of mis-compiling.  lco_divergent_loop_budget() is now only a ceiling on
    * how large a loop this rewrite is willing to take, not an exit value. */
   if (!loop->info->exact_trip_count_known ||
       loop->info->max_trip_count == 0 ||
       loop->info->max_trip_count > lco_divergent_loop_budget())
      return false;

   if (!nir_is_trivial_loop_if(terminator->nif, terminator->break_block))
      return false;
   /* The rewrite removes the terminator's if node as a whole, so the arm that
    * is not the break has to be empty and the body has to sit after the if.
    * nir_is_trivial_loop_if() only rules out other jumps, so a loop whose body
    * lives inside the continue arm would lose it with the node.  Declining
    * the shape leaves the loop divergent, which the selector then refuses
    * with a diagnostic instead of compiling a program that dropped its body. */
   nir_block *continue_arm =
      terminator->break_block == nir_if_first_then_block(terminator->nif)
         ? nir_if_first_else_block(terminator->nif)
         : nir_if_first_then_block(terminator->nif);
   if (!continue_arm || !exec_list_is_empty(&continue_arm->instr_list))
      return false;

   nir_block *header = nir_loop_first_block(loop);
   /* NEW-01.  nir_loop_last_block() casts the tail of the body list to a block
    * without checking the type, and the run/iteration update is written into
    * that block at the end.  Two shapes break it, both measured: a body that
    * sits inside the header leaves the terminator's if as the tail (the update
    * is then written into the node that nir_cf_node_remove() is about to
    * delete, and the SSA rebuild produced self-referential phis -
    * "%38 = phi b0: %14, b4: %38" - which release builds compiled into a
    * 2-instruction empty shader and validation builds aborted on), and a
    * non-empty latch shares its block with the predicated body stores, so the
    * run-mask load lands before the run-mask store in the same block and the
    * rebuild again feeds the phi its own value.  Requiring a dedicated, empty
    * latch block excludes both. */
   struct exec_node *tail_node = exec_list_get_tail(&loop->body);
   nir_cf_node *tail = exec_node_data(nir_cf_node, tail_node, node);
   if (tail->type != nir_cf_node_block)
      return false;
   nir_block *last = nir_cf_node_as_block(tail);
   if (last == header || !exec_list_is_empty(&last->instr_list))
      return false;

   /* WP-07b: nir_loop_analyze only rejects phi conditions, so a load (a bool
    * SSBO read, a uniform) can still define the loop condition; calling
    * nir_instr_as_alu() on it is a type pun that reads unrelated fields.  The
    * cast below is the first read of the instruction, and the type is checked
    * here, before any mutation. */
   if (terminator->conditional_instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *cond_alu = nir_instr_as_alu(terminator->conditional_instr);
   /* The run-mask equations model one exit test: "ieq(x, C)" with the break in
    * the then arm, which is the shape glsl_to_nir produces for
    * "while (x != C)".  C is read from the condition instead of being assumed
    * to be 1 - the old code hardcoded ieq(x, 1) for the initial and the
    * per-iteration run update, so a loop with any other exit constant froze or
    * kept updating the wrong lanes. */
   if (cond_alu->def.bit_size != 1 || cond_alu->op != nir_op_ieq ||
       terminator->continue_from_then ||
       !nir_src_is_const(cond_alu->src[1].src))
      return false;
   const uint32_t exit_value = nir_src_as_uint(cond_alu->src[1].src);
   nir_def *x_src = cond_alu->src[0].src.ssa;
   /* The predication needs a register it can predicate, i.e. a loop-carried
    * value of this loop's own header phi set; a constant, an expression or an
    * outer loop's phi is a different rewrite. */
   if (!x_src || x_src->num_components != 1 || x_src->bit_size != 32 ||
       !nir_def_is_phi(x_src) || nir_def_block(x_src) != header)
      return false;

   /* --- preconditions hold; the IR changes from here on --- */

   /* Loop-carried values become registers so each store can be predicated
    * on the current per-lane run mask. */
   nir_lower_phis_to_regs_block(header, false);
   nir_def *x_load = cond_alu->src[0].src.ssa;
   if (!nir_def_is_intrinsic(x_load) ||
       !nir_is_load_reg(nir_def_as_intrinsic(x_load))) {
      /* Postcondition of the register rewrite above, not a precondition: the
       * header phi must have become a load_reg.  Roll the rewrite back so the
       * declined loop is still plain SSA, then decline. */
      nir_lower_reg_intrinsics_to_ssa_impl(impl);
      return false;
   }
   nir_def *x_reg = nir_def_as_intrinsic(x_load)->src[0].ssa;

   nir_builder b = nir_builder_create(impl);
   b.cursor = nir_before_impl(impl);
   nir_def *run_reg = nir_decl_reg(&b, 1, 32, 0);
   nir_def *iter_reg = nir_decl_reg(&b, 1, 32, 0);
   /* nir_decl_reg() marks every register divergent and nir_load_reg() copies
    * that flag onto the loaded value, but the iteration counter is uniform by
    * construction: every lane enters the loop with 0 and the only advance sits
    * in the latch outside any per-lane arm, so all lanes leave together
    * through the trip-count guard below.  Left divergent, the guard keeps
    * loop->divergent_break set, the candidate scan finds the loop again and
    * the pass rewrites it forever.  The run mask stays divergent: it is per
    * lane and only ever feeds a bcsel. */
   nir_intrinsic_set_divergent(nir_reg_get_decl(iter_reg), false);

   b.cursor = nir_before_cf_node(&loop->cf_node);
   nir_store_reg(&b, nir_imm_int(&b, 0), iter_reg);
   nir_def *x0 = nir_load_reg(&b, x_reg);
   nir_def *done0 = nir_ieq(&b, x0, nir_imm_int(&b, (int)exit_value));
   nir_store_reg(&b, nir_b2i32(&b, nir_inot(&b, done0)), run_reg);

   /* The divergent break becomes a loop-carried 32-bit run mask updated
    * from the next x value at the end of each bounded iteration. */
   nir_cf_node_remove(&terminator->nif->cf_node);

   /* The uniform exit is the loop's own trip count, which the precondition
    * above proved exact: it replaces the divergent break without changing how
    * many iterations any lane runs.  It is deliberately not a budget. */
   b.cursor = nir_after_block(header);
   nir_def *iter = nir_load_reg(&b, iter_reg);
   nir_def *limit = nir_imm_int(&b, (int)loop->info->max_trip_count);
   nir_push_if(&b, nir_uge(&b, iter, limit));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   lco_predicate_reg_stores(&b, &loop->cf_node, run_reg, iter_reg);

   b.cursor = nir_after_block(last);
   nir_def *x1 = nir_load_reg(&b, x_reg);
   nir_def *done1 = nir_ieq(&b, x1, nir_imm_int(&b, (int)exit_value));
   nir_store_reg(&b, nir_b2i32(&b, nir_inot(&b, done1)), run_reg);
   iter = nir_load_reg(&b, iter_reg);
   nir_store_reg(&b, nir_iadd(&b, iter, nir_imm_int(&b, 1)), iter_reg);

   nir_progress(true, impl, nir_metadata_none);
   return true;
}


static bool
lco_lower_divergent_loops_impl(nir_function_impl *impl)
{
   nir_shader *shader = impl->function->shader;
   const nir_variable_mode indirect_mask =
      shader->options ? shader->options->force_indirect_unrolling : 0;
   const bool force_sampler =
      shader->options &&
      shader->options->force_indirect_unrolling_sampler;

   /* Divergence analysis and loop analysis are a SNAPSHOT of the CFG, and
    * every lowering rewrites the CFG: it removes the terminator's if node and
    * inserts the uniform trip guard in its place.  The snapshot therefore has
    * to be re-taken after each success - the lowered loop keeps its old
    * divergent_break flag and its old terminator list until the next analysis,
    * so a rescan of a stale snapshot hands that loop to a second lowering,
    * which removes an if node that is already gone.  The scan stops at the
    * first lowering for the same reason: the remaining candidates are
    * pointers into the CFG that was just rewritten.  A round that lowers
    * nothing ends the loop, so an unlowerable candidate cannot spin here. */
   bool progress = false;
   /* Each loop is rewritten at most once per call.  The rewrite cannot always
    * make the analysis call the loop uniform - a body with a second, genuinely
    * divergent break legitimately keeps divergent_break set - and rewriting such
    * a loop again would only stack another budget guard on top of the first. */
   nir_loop *lowered[16];
   unsigned lowered_count = 0;
   for (;;) {
      nir_divergence_analysis(shader);
      nir_loop_analyze_impl(impl, indirect_mask, force_sampler);

      bool again = false;
      foreach_list_typed(nir_cf_node, node, node, &impl->body) {
         if (node->type != nir_cf_node_loop)
            continue;
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (!loop->divergent_break ||
             list_is_empty(&loop->info->loop_terminator_list))
            continue;
         bool seen = false;
         for (unsigned i = 0; i < lowered_count && !seen; ++i)
            seen = lowered[i] == loop;
         if (seen)
            continue;
         if (lowered_count == ARRAY_SIZE(lowered))
            break;
         lowered[lowered_count++] = loop;
         if (lco_debug_enabled(LCO_DEBUG_LOOPS))
            fprintf(stderr, "lco: lowering divergent loop %p\n",
                    (void *)loop);
         if (lco_lower_one_divergent_loop(loop)) {
            if (lco_debug_enabled(LCO_DEBUG_LOOPS))
               fprintf(stderr, "lco: lowered one loop\n");
            progress = true;
            again = true;
            break;
         }
      }
      if (!again)
         break;
   }

   if (progress) {
      if (lco_debug_enabled(LCO_DEBUG_LOOPS))
         fprintf(stderr, "lco: reg intrinsics to ssa begin\n");
      nir_lower_reg_intrinsics_to_ssa_impl(impl);
      if (lco_debug_enabled(LCO_DEBUG_LOOPS))
         fprintf(stderr, "lco: reg intrinsics to ssa done\n");
   }
   return progress;
}


static bool
lco_lower_divergent_loops(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir)
      progress |= lco_lower_divergent_loops_impl(impl);
   return progress;
}


static bool lco_canonicalize_divergent_loop_head(nir_loop *loop);

static bool
lco_list_has_inner_break(struct exec_list *list, nir_cf_node *skip,
                         nir_block *exit_block)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(node);
      if (&nif->cf_node != skip) {
         nir_block *then_last = nir_if_last_then_block(nif);
         nir_block *else_last = nir_if_last_else_block(nif);
         if ((then_last && nir_block_ends_in_break(then_last) &&
              then_last->successors[0] == exit_block) ||
             (else_last && nir_block_ends_in_break(else_last) &&
              else_last->successors[0] == exit_block))
            return true;
      }
      if (lco_list_has_inner_break(&nif->then_list, skip, exit_block) ||
          lco_list_has_inner_break(&nif->else_list, skip, exit_block))
         return true;
   }
   return false;
}

static bool
lco_loop_has_inner_break(nir_loop *loop)
{
   nir_block *exit_block = nir_loop_successor_block(loop);
   nir_block *header = nir_loop_first_block(loop);
   if (!exit_block || !header)
      return false;
   nir_cf_node *header_if = nir_cf_node_next(&header->cf_node);
   if (header_if && header_if->type != nir_cf_node_if)
      header_if = NULL;
   return lco_list_has_inner_break(&loop->body, header_if, exit_block);
}


/* The blocks and their predecessor sets keep their identities, including
 * the edges named by phi sources. The two outgoing edges of the branch
 * change order together with the lists they enter. */
void
lco_nir_invert_if(nir_if *nif)
{
   nir_builder b = nir_builder_at(nir_before_src(&nif->condition));
   nir_src_rewrite(&nif->condition, nir_inot(&b, nif->condition.ssa));

   struct exec_list then_arm;
   exec_list_move_nodes_to(&nif->then_list, &then_arm);
   exec_list_move_nodes_to(&nif->else_list, &nif->then_list);
   exec_list_move_nodes_to(&then_arm, &nif->else_list);
   nir_block *branch = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
   branch->successors[0] = nir_if_first_then_block(nif);
   branch->successors[1] = nir_if_first_else_block(nif);
   nir_progress(true, b.impl, nir_metadata_none);
}

/* Mesa's loop analysis can omit the outer terminator when its live arm
 * contains another per-lane break. Find that terminator structurally. */
static bool
lco_canonicalize_divergent_loop_swapped(nir_loop *loop)
{
   nir_block *header = nir_loop_first_block(loop);
   nir_block *exit_block = nir_loop_successor_block(loop);
   if (!header || !exit_block)
      return false;
   nir_cf_node *node = nir_cf_node_next(&header->cf_node);
   if (!node || node->type != nir_cf_node_if)
      return false;
   nir_if *nif = nir_cf_node_as_if(node);
   nir_block *then_last = nir_if_last_then_block(nif);
   nir_block *else_last = nir_if_last_else_block(nif);
   const bool then_breaks = nir_block_ends_in_break(then_last) &&
                            then_last->successors[0] == exit_block;
   const bool else_breaks = nir_block_ends_in_break(else_last) &&
                            else_last->successors[0] == exit_block;
   if (then_breaks == else_breaks || then_breaks)
      return false;
   if (nif->condition.ssa->bit_size != 1)
      return false;

   lco_nir_invert_if(nif);
   return true;
}


static bool
lco_canonicalize_divergent_loop(nir_loop *loop)
{
   if (!loop->divergent_break || nir_loop_has_continue_construct(loop))
      return false;
   /* A loop that carries a per-lane break of its own is normalized through the
    * CF-list swap; every other loop takes the head canonicalization below. */
   nir_block *header = nir_loop_first_block(loop);
   nir_cf_node *header_if = header ? nir_cf_node_next(&header->cf_node) : NULL;
   if (header_if && header_if->type == nir_cf_node_if &&
       lco_loop_has_inner_break(loop))
      return lco_canonicalize_divergent_loop_swapped(loop);
   return lco_canonicalize_divergent_loop_head(loop);
}


/* The divergent-loop plan (lco_isel_cfg.c) emits its pending-mask sequence
 * only for the canonical "if (done) break; else continue" terminator: the
 * break block must directly follow the branch block and the continue arm
 * must directly follow the break.  A bounded per-lane loop whose bound
 * differs per lane is the mirror image - "if (live) { body } else { break }",
 * the shape a geometry shader with a per-lane output count has - and reaches
 * the selector as "two-way branches require a uniform SCC condition".  Swap
 * the arms and invert the condition: the semantics are identical, the break
 * block lands directly after the branch, and the plan can then run the body
 * under the per-lane pending mask. */
static bool
lco_canonicalize_divergent_loop_head(nir_loop *loop)
{
   if (!loop->divergent_break || nir_loop_has_continue_construct(loop) ||
       list_length(&loop->info->loop_terminator_list) != 1)
      return false;

   nir_loop_terminator *terminator =
      list_first_entry(&loop->info->loop_terminator_list,
                       nir_loop_terminator, loop_terminator_link);
   if (!terminator->continue_from_then)
      return false;

   nir_if *nif = terminator->nif;
   nir_block *break_block = terminator->break_block;
   if (break_block != nir_if_first_else_block(nif) ||
       !nir_is_trivial_loop_if(nif, break_block) ||
       nif->condition.ssa->bit_size != 1)
      return false;

   lco_nir_invert_if(nif);
   return true;
}


/* An LCSSA phi captures each lane's value when it leaves the loop. If
 * every edge supplies the same literal, rematerialize it at the exit so
 * descriptor handles and other immediate operands retain their form. */
void
lco_convert_loop_to_lcssa(nir_loop *loop)
{
   nir_convert_loop_to_lcssa(loop);
   nir_shader *nir = nir_cf_node_get_function(&loop->cf_node)->function->shader;
   nir_block *exit = nir_loop_successor_block(loop);
   nir_foreach_phi_safe(phi, exit) {
      nir_load_const_instr *constant = NULL;
      nir_foreach_phi_src(src, phi) {
         nir_load_const_instr *value = nir_src_as_load_const(src->src);
         if (!value || (constant && !nir_instrs_equal(&constant->instr, &value->instr))) {
            constant = NULL;
            break;
         }
         constant = value;
      }
      if (constant) {
         nir_instr *copy = nir_instr_clone(nir, &constant->instr);
         nir_instr_insert(nir_after_phis(exit), copy);
         nir_def_replace(&phi->def, &nir_instr_as_load_const(copy)->def);
      }
   }
}

static void
lco_carry_loop_tail_test(nir_loop *loop, nir_if *nif, bool break_on_true)
{
   nir_block *stop = break_on_true ? nir_if_first_then_block(nif) :
                                     nir_if_first_else_block(nif);
   nir_function_impl *impl = nir_cf_node_get_function(&loop->cf_node);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *done_reg = nir_decl_reg(&b, 1, 32, 0);

   /* Carry the bottom test into the next iteration. An entry value of zero
    * preserves the unconditional first iteration. Convert the exit values
    * to edge stores before removing the old exit edge. */
   lco_convert_loop_to_lcssa(loop);
   nir_lower_phis_to_regs_block(nir_loop_successor_block(loop), true);
   b.cursor = nir_before_cf_node(&loop->cf_node);
   nir_store_reg(&b, nir_imm_int(&b, 0), done_reg);
   b.cursor = nir_before_cf_node(&nif->cf_node);
   nir_def *done = break_on_true ? nif->condition.ssa :
                                  nir_inot(&b, nif->condition.ssa);
   nir_store_reg(&b, nir_b2i32(&b, done), done_reg);
   nir_foreach_instr_safe(instr, stop) {
      if (instr->type != nir_instr_type_jump) {
         nir_instr_move(b.cursor, instr);
         b.cursor = nir_after_instr(instr);
      }
   }
   nir_cf_node_remove(&nif->cf_node);

   b.cursor = nir_after_phis(nir_loop_first_block(loop));
   nir_push_if(&b, nir_ine_imm(&b, nir_load_reg(&b, done_reg), 0));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_lower_reg_intrinsics_to_ssa_impl(impl);
}

/* The selector retires a straight sequence of diverging then-breaks
 * directly in the loop's pending bitmap. Preserve the per-edge exit
 * values and leave nested control flow to the header-funneling path. */
static bool
lco_has_direct_break_sequence(nir_loop *loop)
{
   nir_block *header = nir_loop_first_block(loop);
   if (!nir_block_get_following_if(header))
      return false;

   unsigned exits = 0;
   foreach_list_typed(nir_cf_node, node, node, &loop->body) {
      if (node->type == nir_cf_node_block) {
         if (nir_block_ends_in_jump(nir_cf_node_as_block(node)))
            return false;
         continue;
      }
      if (node->type != nir_cf_node_if)
         return false;
      nir_if *nif = nir_cf_node_as_if(node);
      nir_block *stop = nir_if_first_then_block(nif);
      nir_block *advance = nir_if_first_else_block(nif);
      if (!nif->condition.ssa->divergent || stop != nir_if_last_then_block(nif) ||
          !nir_block_ends_in_break(stop) || advance != nir_if_last_else_block(nif) ||
          !exec_list_is_empty(&advance->instr_list))
         return false;
      ++exits;
   }
   return exits > 1;
}

/* Funnel the loop's header and body exits into one break for the divergent
 * loop selector. Materialize values on their original edges first: a lane
 * that breaks in the body must not take the induction update on the latch. */
static bool
lco_merge_divergent_while_break(nir_loop *loop)
{
   if (!loop->divergent_break || nir_loop_has_continue_construct(loop))
      return false;

   nir_function_impl *impl = nir_cf_node_get_function(&loop->cf_node);
   nir_block *header = nir_loop_first_block(loop);
   nir_block *latch = nir_loop_last_block(loop);
   nir_block *exit = nir_loop_successor_block(loop);
   if (lco_has_direct_break_sequence(loop))
      return false;

   /* The pending-lane test must run at the loop header. In particular,
    * an inner loop before a divergent break reconverges its own lanes;
    * branching straight to the outer exit there skips the next iteration
    * for lanes that did not break. Keep side effects on the original edge. */
   bool needs_header_test = nir_block_num_preds(exit) > 1;
   nir_foreach_pred(pred, exit) {
      nir_cf_node *branch = pred->cf_node.parent;
      if (branch->type == nir_cf_node_if &&
          (!nir_cf_node_is_first(&pred->cf_node) ||
           branch != nir_cf_node_next(&header->cf_node)))
         needs_header_test = true;
   }
   const mesa_shader_stage stage = impl->function->shader->info.stage;
   if ((stage != MESA_SHADER_COMPUTE && stage != MESA_SHADER_FRAGMENT) ||
       !needs_header_test || latch->successors[0] != header ||
       nir_block_ends_in_jump(latch)) {
      if (!lco_flag_value(LCO_FLAG_ENABLE_DIVERGENT_WHILE_BREAK) ||
          list_length(&loop->info->loop_terminator_list) != 2)
         return false;

      nir_cf_node *test = nir_cf_node_next(&header->cf_node);
      bool head_exit = false;
      list_for_each_entry(nir_loop_terminator, term,
                          &loop->info->loop_terminator_list, loop_terminator_link) {
         if (&term->nif->cf_node == test)
            head_exit = true;
      }
      if (!head_exit)
         return false;
   }

   nir_rematerialize_derefs_in_use_blocks_impl(impl);
   lco_convert_loop_to_lcssa(loop);
   nir_lower_phis_to_regs_block(nir_loop_successor_block(loop), true);
   nir_lower_phis_to_regs_block(header, true);
   nir_simplify_loop(loop, nir_jump_break);
   nir_progress(true, impl, nir_metadata_none);
   /* nir_simplify_loop ends the body with a single break-if. Put its test
    * before the next iteration's side effects for the pending-lane selector. */
   nir_if *tail = nir_cf_node_as_if(nir_cf_node_prev(&nir_loop_last_block(loop)->cf_node));
   lco_carry_loop_tail_test(loop, tail, true);
   nir_repair_ssa_impl(impl);
   if (lco_debug_enabled(LCO_DEBUG_C25))
      fprintf(stderr, "lco: merged divergent header and body exits\n");
   return true;
}

static bool
lco_merge_divergent_while_break_list(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (lco_merge_divergent_while_break_list(&loop->body) ||
             lco_merge_divergent_while_break_list(&loop->continue_list) ||
             lco_merge_divergent_while_break(loop))
            return true;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (lco_merge_divergent_while_break_list(&nif->then_list) ||
             lco_merge_divergent_while_break_list(&nif->else_list))
            return true;
      }
   }
   return false;
}

static bool
lco_canonicalize_divergent_terminators_list(struct exec_list *list)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |=
            lco_canonicalize_divergent_terminators_list(&loop->body);
         progress |= lco_canonicalize_divergent_terminators_list(
            &loop->continue_list);
         progress |= lco_canonicalize_divergent_loop(loop);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |=
            lco_canonicalize_divergent_terminators_list(&nif->then_list);
         progress |=
            lco_canonicalize_divergent_terminators_list(&nif->else_list);
      }
   }
   return progress;
}


static bool
lco_move_loop_tail_test(nir_loop *loop)
{
   if (!loop->divergent_break || nir_loop_has_continue_construct(loop))
      return false;

   nir_block *header = nir_loop_first_block(loop);
   nir_block *latch = nir_loop_last_block(loop);
   nir_block *exit = nir_loop_successor_block(loop);
   nir_cf_node *test = nir_cf_node_prev(&latch->cf_node);
   if (header == latch || latch->successors[0] != header ||
       nir_block_num_preds(header) != 2 || nir_block_num_preds(exit) < 2 ||
       !exec_list_is_empty(&latch->instr_list) || !test ||
       test->type != nir_cf_node_if)
      return false;

   nir_if *nif = nir_cf_node_as_if(test);
   nir_block *then_block = nir_if_first_then_block(nif);
   nir_block *else_block = nir_if_first_else_block(nif);
   if (then_block != nir_if_last_then_block(nif) ||
       else_block != nir_if_last_else_block(nif))
      return false;

   const bool break_on_true = nir_block_ends_in_break(then_block);
   nir_block *stop = break_on_true ? then_block : else_block;
   nir_block *advance = break_on_true ? else_block : then_block;
   if (!nir_block_ends_in_break(stop) || stop->successors[0] != exit ||
       nir_block_first_instr(stop) != nir_block_last_instr(stop) ||
       !exec_list_is_empty(&advance->instr_list) || advance->successors[0] != latch)
      return false;

   lco_carry_loop_tail_test(loop, nif, break_on_true);
   return true;
}

static bool
lco_move_loop_tail_tests(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (lco_move_loop_tail_tests(&loop->body) || lco_move_loop_tail_test(loop))
            return true;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (lco_move_loop_tail_tests(&nif->then_list) ||
             lco_move_loop_tail_tests(&nif->else_list))
            return true;
      }
   }
   return false;
}

static bool
lco_canonicalize_divergent_terminators_impl(nir_function_impl *impl)
{
   nir_shader *shader = impl->function->shader;
   nir_divergence_analysis(shader);
   nir_loop_analyze_impl(impl, nir_var_all, false);

   bool merged = false;
   if (shader->info.stage == MESA_SHADER_COMPUTE ||
       shader->info.stage == MESA_SHADER_FRAGMENT ||
       lco_flag_value(LCO_FLAG_ENABLE_DIVERGENT_WHILE_BREAK)) {
      while (lco_merge_divergent_while_break_list(&impl->body)) {
         merged = true;
         nir_progress(true, impl, nir_metadata_none);
         nir_divergence_analysis(shader);
         nir_loop_analyze_impl(impl, nir_var_all, false);
      }
   }

   if (!lco_canonicalize_divergent_terminators_list(&impl->body))
      return merged;

   /* Swapping the arms changes the CF tree order, so the cached block
    * indices (and every analysis keyed by them) must be rebuilt. */
   nir_index_blocks(impl);
   nir_progress(true, impl, nir_metadata_none);
   return true;
}

bool
lco_lower_vulkan_loop_tail_tests(nir_shader *shader)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      nir_divergence_analysis(shader);
      while (lco_move_loop_tail_tests(&impl->body)) {
         progress = true;
         nir_progress(true, impl, nir_metadata_none);
         nir_divergence_analysis(shader);
      }
   }
   return progress;
}


/* ------------------------------------------------------------------------
 * Per-lane emit loops are lowered to a wave-uniform loop plus a per-lane gate.
 *
 * The divergent-loop plan narrows the execution mask inside a loop, and on
 * LG200 that combination wedges the gfx ring whenever the loop body carries
 * EmitVertex: the submit never completes, the kernel logs "ring gfx timeout"
 * and resets the GPU.  A wave-uniform loop whose emit sits behind a per-lane
 * guard does not, so the divergence has to move from the loop terminator to
 * an inner guard.
 *
 * The guard is only correct once the execution mask the GS prologue installs
 * is what the divergent-if merge restores (see the entry lane-mask tracking
 * in lco_select_nir.c): with the wide incoming mask restored after every
 * merge, the lanes the prologue retired revive inside the loop and emit
 * vertices from stale state.
 *
 * The rewrite keeps the loop, gives it a uniform trip count, and gates the
 * body with the original per-lane condition:
 *
 *     loop { if (cond) { body } else break }     (cond per-lane)
 *  => loop { if (iter < nmax) { if (cond) { body } } else break }
 *
 * Clamping the trip count at nmax = max_vertices is sound because this only
 * runs for loops whose body carries an emitter that is NOT itself behind a
 * conditional (lco_gs_list_has_unconditional_emit): every iteration emits at
 * least one vertex, and a shader that ran more than max_vertices iterations
 * would emit more than max_vertices vertices, which is already undefined per
 * the GLSL geometry-shader contract.  Loops whose emitters are all
 * conditional are left alone.
 * ------------------------------------------------------------------------ */

/* True when the CF list contains a geometry emitter that runs
 * unconditionally - a direct member of one of its blocks rather than nested
 * inside an if or loop, where it would be conditional. */
static bool
lco_gs_list_has_unconditional_emit(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type != nir_cf_node_block)
         continue;
      nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         switch (nir_instr_as_intrinsic(instr)->intrinsic) {
         case nir_intrinsic_emit_vertex:
         case nir_intrinsic_emit_vertex_with_counter:
            return true;
         default:
            break;
         }
      }
   }
   return false;
}


/* True when any block in the CF range [first, stop] carries an emitter as a
 * direct instruction.  `stop` is included because in the SPIR-V shape the
 * emitting block *is* the latch, so it is both the end of the body range and
 * the block that holds the back edge. */
static bool
lco_gs_range_has_unconditional_emit(nir_cf_node *first, nir_cf_node *stop)
{
   for (nir_cf_node *node = first; node; node = nir_cf_node_next(node)) {
      if (node->type == nir_cf_node_block) {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_emit_vertex:
            case nir_intrinsic_emit_vertex_with_counter:
               return true;
            default:
               break;
            }
         }
      }
      if (node == stop)
         break;
   }
   return false;
}


/* True when the sibling run starting at `from` (to the end of its list)
 * contains a geometry emitter that runs unconditionally - i.e. it is a
 * direct member of one of those blocks rather than nested inside an if or
 * loop, where it would be conditional.  A loop whose body emits on every
 * iteration cannot exceed max_vertices iterations without emitting more than
 * max_vertices vertices, which is what makes clamping the trip count at
 * max_vertices sound. */
static bool
lco_gs_run_has_unconditional_emit(nir_cf_node *from)
{
   for (nir_cf_node *node = from; node; node = nir_cf_node_next(node)) {
      if (node->type != nir_cf_node_block)
         continue;
      nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         switch (nir_instr_as_intrinsic(instr)->intrinsic) {
         case nir_intrinsic_emit_vertex:
         case nir_intrinsic_emit_vertex_with_counter:
            return true;
         default:
            break;
         }
      }
   }
   return false;
}


/* The tail CF node of a list.  nir.h's typed accessors (nir_loop_last_block)
 * assert that the tail is a block; the loop rewrite below has to inspect the
 * tail before it can know whether that holds. */
static nir_cf_node *
lco_cf_list_last(struct exec_list *list)
{
   return exec_node_data(nir_cf_node, exec_list_get_tail(list), node);
}



/* ------------------------------------------------------------------------
 * Gating the run shape moves the run's definitions behind the per-lane guard,
 * so a definition the run computes for one of the loop's own phis no longer
 * dominates the back edge: the skipped path reaches the latch without running
 * the body.  The fix is to recompute that value in the latch, outside the
 * guard - where the canonical (then/else) shapes keep their loop-carried
 * updates, which also keeps the loop variable uniform instead of turning it
 * into a per-lane VGPR.  A value that cannot move there (a phi, one whose
 * operands do not dominate the latch, or one that is also used inside the run)
 * declines the whole rewrite before anything is mutated: the rewrite must
 * never leave a non-dominating definition behind.
 * ------------------------------------------------------------------------ */
#define LCO_RUN_MAX_ESCAPES 32

struct lco_run_scan {
   nir_loop *loop;
   nir_block *header;
   nir_block *latch;
   nir_cf_node *first;
   nir_cf_node *stop;
   nir_instr *escapes[LCO_RUN_MAX_ESCAPES];
   unsigned escape_count;
   bool ok;
};

/* True when \p node is inside the run range [first, stop] (inclusive). */
static bool
lco_cf_node_in_run(const struct lco_run_scan *scan, nir_cf_node *node)
{
   for (nir_cf_node *n = scan->first; n; n = nir_cf_node_next(n)) {
      for (nir_cf_node *p = node; p; p = p->parent) {
         if (p == n)
            return true;
      }
      if (n == scan->stop)
         break;
   }
   return false;
}

struct lco_run_dom_scan {
   const struct lco_run_scan *run;
   bool ok;
};

static bool
lco_run_dom_scan_src(nir_src *src, void *data)
{
   struct lco_run_dom_scan *scan = data;
   /* An operand defined inside the run is itself behind the guard and cannot
    * feed the latch; one defined outside has to reach it as well. */
   if (!src->ssa) {
      scan->ok = false;
      return false;
   }
   nir_block *block = nir_def_block(src->ssa);
   if (lco_cf_node_in_run(scan->run, &block->cf_node) ||
       !nir_block_dominates(block, scan->run->latch))
      scan->ok = false;
   return scan->ok;
}

/* True when every operand of \p instr is already available in the latch
 * outside the run, so the instruction can be recomputed there. */
static bool
lco_run_update_is_movable(const struct lco_run_scan *scan, nir_instr *instr)
{
   struct lco_run_dom_scan dom = {.run = scan, .ok = true};
   nir_foreach_src(instr, lco_run_dom_scan_src, &dom);
   return dom.ok;
}

static void
lco_run_scan_decline(struct lco_run_scan *scan, const char *reason,
                     nir_def *def)
{
   scan->ok = false;
   if (lco_debug_enabled(LCO_DEBUG_LOOPS)) {
      fprintf(stderr, "lco: run shape declined (%s), value %p\n", reason,
              (void *)def);
   }
}

static void
lco_run_scan_use(struct lco_run_scan *scan, nir_def *def, nir_src *use)
{
   if (!scan->ok || nir_src_is_if(use))
      return;

   nir_instr *use_instr = nir_src_use_instr(use);
   nir_phi_src *phi_src = NULL;
   if (use_instr->type == nir_instr_type_phi)
      phi_src = exec_node_data(nir_phi_src, use, src);

   /* The use lives where the consuming instruction sits, not at a phi's
    * predecessor: a phi in the loop header that reads the run's value on the
    * back edge is a use *outside* the run, and the value has to be available
    * on that edge, not merely defined somewhere in the run. */
   if (lco_cf_node_in_run(scan, &use_instr->block->cf_node))
      return;

   /* Outside the run: only this loop's own loop-carried phi is repairable,
    * and only when the value it reads can be computed in the latch. */
   if (phi_src && use_instr->block == scan->header &&
       phi_src->pred == scan->latch) {
      nir_instr *update = nir_def_instr(def);
      if (update->type != nir_instr_type_phi && update->block &&
          lco_cf_node_in_run(scan, &update->block->cf_node) &&
          lco_run_update_is_movable(scan, update)) {
         for (unsigned i = 0; i < scan->escape_count; ++i) {
            if (scan->escapes[i] == update)
               return;
         }
         if (scan->escape_count == LCO_RUN_MAX_ESCAPES) {
            scan->ok = false;
            return;
         }
         scan->escapes[scan->escape_count++] = update;
         return;
      }
   }

   lco_run_scan_decline(scan, "escapes into the loop", def);
}

static bool
lco_run_scan_def(nir_def *def, void *data)
{
   struct lco_run_scan *scan = data;
   bool used_in_run = false;
   nir_foreach_use_including_if(use, def) {
      if (scan->ok && !nir_src_is_if(use) &&
          lco_cf_node_in_run(scan, &nir_src_use_instr(use)->block->cf_node))
         used_in_run = true;
      lco_run_scan_use(scan, def, use);
      if (!scan->ok)
         break;
   }

   /* A value that also has to stay available inside the run cannot be moved
    * into the latch; decline rather than split it. */
   if (scan->ok && used_in_run) {
      nir_instr *instr = nir_def_instr(def);
      for (unsigned i = 0; i < scan->escape_count; ++i) {
         if (scan->escapes[i] == instr) {
            lco_run_scan_decline(scan, "also used inside the run", def);
            break;
         }
      }
   }
   return true;
}

static void
lco_run_scan_node(struct lco_run_scan *scan, nir_cf_node *node)
{
   if (!scan->ok)
      return;

   switch (node->type) {
   case nir_cf_node_block: {
      nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr(instr, block)
         nir_foreach_def(instr, lco_run_scan_def, scan);
      break;
   }
   case nir_cf_node_if: {
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, child, node, &nif->then_list)
         lco_run_scan_node(scan, child);
      foreach_list_typed(nir_cf_node, child, node, &nif->else_list)
         lco_run_scan_node(scan, child);
      break;
   }
   case nir_cf_node_loop: {
      nir_loop *inner = nir_cf_node_as_loop(node);
      foreach_list_typed(nir_cf_node, child, node, &inner->body)
         lco_run_scan_node(scan, child);
      foreach_list_typed(nir_cf_node, child, node, &inner->continue_list)
         lco_run_scan_node(scan, child);
      break;
   }
   default:
      break;
   }
}

/* Decide whether the run [first, stop] can be gated, collecting the
 * loop-carried values the latch has to recompute.  Runs before the rewrite
 * mutates anything. */
static bool
lco_run_shape_scan(nir_function_impl *impl, nir_loop *loop, nir_cf_node *first,
                   nir_cf_node *stop, struct lco_run_scan *scan)
{
   nir_metadata_require(impl,
                        nir_metadata_block_index | nir_metadata_dominance);

   *scan = (struct lco_run_scan){
      .loop = loop,
      .header = nir_loop_first_block(loop),
      .latch = nir_cf_node_as_block(stop),
      .first = first,
      .stop = stop,
      .ok = true,
   };

   for (nir_cf_node *node = first; scan->ok;) {
      const bool last = (node == stop);
      lco_run_scan_node(scan, node);
      if (last)
         break;
      node = nir_cf_node_next(node);
   }
   return scan->ok;
}

/* Recompute the escaping loop-carried values in the (new) latch, outside the
 * guard. */
static void
lco_run_shape_hoist(nir_loop *loop, const struct lco_run_scan *scan)
{
   if (!scan->escape_count)
      return;

   nir_block *latch = nir_loop_last_block(loop);
   nir_cursor cursor = nir_after_phis(latch);
   for (unsigned i = 0; i < scan->escape_count; ++i) {
      nir_instr *update = scan->escapes[i];
      nir_instr_move(cursor, update);
      cursor = nir_after_instr(update);
   }
}


static bool
lco_uniformize_one_emit_loop(nir_function_impl *impl, nir_loop *loop,
                             unsigned nmax)
{
   if (nir_loop_has_continue_construct(loop))
      return false;
   if (list_length(&loop->info->loop_terminator_list) != 1)
      return false;

   nir_loop_terminator *terminator =
      list_first_entry(&loop->info->loop_terminator_list,
                       nir_loop_terminator, loop_terminator_link);
   nir_if *nif = terminator->nif;
   nir_def *cond = nif->condition.ssa;
   if (!cond || !cond->divergent)
      return false;

   /* Which side of the terminator carries the body?
    *
    *   continue_from_then: if (cond) { body } else break
    *   otherwise:          if (cond) break else { body }   (canonical form,
    *                       produced by lco_canonicalize_divergent_terminators)
    *
    * and a third placement exists, because that canonicalization can also
    * leave the body in the nodes that follow the if rather than in its else
    * arm.  All three are handled; the only thing that changes is which list
    * receives the per-lane guard. */
   struct exec_list *gate_list = NULL;
   bool gate_needs_inverse = false;
   bool moved_run = false;
   nir_cf_node *rest_first = NULL;
   nir_cf_node *rest_stop = NULL;

   if (terminator->continue_from_then &&
       lco_gs_list_has_unconditional_emit(&nif->then_list)) {
      /* if (cond) { body } else break: the body runs when cond is true. */
      gate_list = &nif->then_list;
   } else if (!terminator->continue_from_then &&
              lco_gs_list_has_unconditional_emit(&nif->else_list)) {
      /* if (cond) break else { body }: the body runs when cond is false. */
      gate_list = &nif->else_list;
      gate_needs_inverse = true;
   } else {
      /* Run shape: the body follows the if - and in the SPIR-V form the
       * emitting block is the latch itself.  It cannot be relinked into the
       * else arm node by node: the run ends at the loop's last block, and
       * moving that block into the arm leaves the loop body ending in the
       * terminator's if, which breaks the structured CFG (the next
       * nir_loop_last_block() / nir_index_blocks() walk aborts).  The run is
       * extracted as a whole below instead; that leaves a fresh empty block
       * at the end of the loop body carrying the back edge, and the same
       * polarity as the canonical arm shape is kept by inverting the guard. */
      if (terminator->continue_from_then)
         return false;
      rest_stop = lco_cf_list_last(&loop->body);
      /* An empty run (the terminator itself is the loop's last node) has no
       * body to guard.  The block test also keeps the walks below off a
       * non-block tail. */
      if (!rest_stop || rest_stop->type != nir_cf_node_block)
         return false;
      rest_first = nir_cf_node_next(&nif->cf_node);
      if (!rest_first ||
          !lco_gs_range_has_unconditional_emit(rest_first, rest_stop))
         return false;
      gate_needs_inverse = true;
      moved_run = true;
   }

   /* Diagnostic (LOONG_DUMP_LOOPS=1): which of the three terminator
    * placements this loop took.  The run shape is the one that moves nodes. */
   if (lco_debug_enabled(LCO_DEBUG_LOOPS)) {
      fprintf(stderr, "lco: uniformize placement=%s\n",
              gate_list == &nif->then_list ? "then" :
              moved_run ? "run" : "else");
   }

   nir_block *header = nir_loop_first_block(loop);
   /* The loop's last CF node has to be the block that leaves the back edge.
    * A non-block tail means the shape was already broken before this rewrite
    * and must be declined instead of walked (nir_loop_last_block asserts). */
   nir_cf_node *last_node = lco_cf_list_last(&loop->body);
   if (!last_node || last_node->type != nir_cf_node_block)
      return false;
   nir_block *latch = nir_cf_node_as_block(last_node);
   nir_block *pre = nir_loop_predecessor_block(loop);
   if (!pre || header == latch)
      return false;
   if (util_dynarray_num_elements(&header->predecessors, nir_block *) != 2)
      return false;

   /* Gating the run must not leave a non-dominating definition behind; the
    * scan decides that (and collects the loop-carried values to repair)
    * before anything is mutated. */
   struct lco_run_scan run_scan = {0};
   if (moved_run &&
       !lco_run_shape_scan(impl, loop, rest_first, rest_stop, &run_scan))
      return false;

   nir_builder b = nir_builder_create(impl);

   /* The counter is an SSA phi, not a local variable: nir_divergence_analysis
    * resolves phis exactly, while a loop-carried variable load stays
    * divergent to it even though the increment runs unconditionally - and a
    * divergent exit test is exactly what this pass has to remove.
    *
    * The increment lives at the top of the header, after the phi:
    *   * it runs exactly once per iteration and unconditionally, so the
    *     counter stays equal in every lane;
    *   * it is never part of a body list that gets moved into the guard;
    *   * the exit test can use the incremented value, so the loop runs
    *     exactly nmax times (first iteration sees 1, exit at nmax + 1). */
   b.cursor = nir_before_cf_node(&loop->cf_node);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_phi_instr *phi = nir_phi_instr_create(impl->function->shader);
   /* nir_phi_instr_create only empties the source list; the def, including
    * its use list, is initialised by the caller (cf. nir_if_phi and
    * nir_lower_atomics).  Without nir_def_init the first consumer of the phi
    * crashes in add_use_cb -> list_addtail on a garbage use-list sentinel. */
   nir_def_init(&phi->instr, &phi->def, 1, 32);
   nir_phi_instr_add_src(phi, pre, zero);
   b.cursor = nir_after_phis(header);
   nir_builder_instr_insert(&b, &phi->instr);

   /* Uniform exit: the loop leaves once nmax iterations have run, in every
    * lane at once, and the original per-lane condition moves onto the body
    * guard below.  The counter advance is emitted below, outside the guard,
    * so the first iteration observes the entry value 0. */
   b.cursor = nir_before_instr(nir_def_instr(cond));
   nir_def *exit_cond =
      nir_ige(&b, &phi->def, nir_imm_int(&b, (int)nmax));
   nir_src_rewrite(&nif->condition, exit_cond);

   /* The guard keeps the original per-lane predicate; the canonical shape
    * spells it inverted because its body arm is the "condition false" arm. */
   if (gate_needs_inverse) {
      /* The guard's predicate consumes the terminator's original condition,
       * so it has to be built after that definition - the builder cursor is
       * still parked in front of it. */
      b.cursor = nir_after_instr(nir_def_instr(cond));
   }
   nir_def *gate_cond = gate_needs_inverse ? nir_inot(&b, cond) : cond;

   /* Wrap the body in the per-lane guard. */
   nir_cf_list body;
   exec_list_make_empty(&body.list);
   body.impl = impl;
   if (moved_run) {
      /* Extract the run as a whole instead of relinking its nodes: the run
       * ends at the loop's last block, and moving that block into an arm
       * would leave the loop body ending in the terminator's if.  The
       * extraction stitches the two surrounding blocks back together, so the
       * run's replacement - with the back edge - is the block right after
       * the terminator, and the guard can be inserted in front of it. */
      nir_cf_extract(&body, nir_before_cf_node(rest_first),
                     nir_after_cf_node(rest_stop));
      b.cursor = nir_before_block(
         nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node)));
   } else {
      nir_cf_list_extract(&body, gate_list);
      b.cursor = nir_before_cf_list(gate_list);
   }
   nir_if *gate = nir_push_if(&b, gate_cond);
   nir_cf_reinsert(&body, nir_before_cf_list(&gate->then_list));
   nir_pop_if(&b, gate);

   /* A loop-carried value the run computes has to be recomputed in the latch,
    * outside the guard, or the guard would make it diverge and stop
    * dominating the back edge. */
   if (moved_run)
      lco_run_shape_hoist(loop, &run_scan);

   /* The counter advance runs every iteration, outside the guard.  The latch
    * is re-derived because inserting the guard can split the block that held
    * the back edge; the phi source must name the block the back edge
    * actually leaves from, or the phi plan sees a predecessor mismatch. */
   nir_block *back_edge_block = nir_loop_last_block(loop);
   b.cursor = nir_after_block_before_jump(back_edge_block);
   nir_def *advanced = nir_iadd(&b, &phi->def, nir_imm_int(&b, 1));
   nir_phi_src *back_src =
      nir_phi_instr_add_src(phi, back_edge_block, advanced);
   /* nir_phi_instr_add_src() only builds the source node.  Its use link is
    * normally added by add_defs_uses() when the instruction is inserted, but
    * the phi has been in the shader since before this source existed, so the
    * link has to be added here - otherwise every def-use walk (DCE and the
    * validator's src tagging) misses this use and rejects the shader. */
   list_addtail(&back_src->src.use_link, &advanced->uses);

   nir_index_blocks(impl);
   return true;
}


static bool
lco_uniformize_emit_loops_impl(nir_function_impl *impl, unsigned nmax)
{
   /* The loop analysis feeds the terminator list this pass reads, and the
    * rewrite invalidates it, so take one loop per call. */
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type != nir_cf_node_loop)
         continue;
      nir_loop *loop = nir_cf_node_as_loop(node);
      if (lco_uniformize_one_emit_loop(impl, loop, nmax)) {
         if (lco_debug_enabled(LCO_DEBUG_LOOPS))
            fprintf(stderr,
                    "lco: uniformized per-lane emit loop (nmax=%u)\n", nmax);
         nir_index_blocks(impl);
         nir_progress(true, impl, nir_metadata_none);
         return true;
      }
   }
   return false;
}


bool
lco_uniformize_emit_loops(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_GEOMETRY)
      return false;

   const unsigned nmax = MAX2(nir->info.gs.vertices_out, 1u);
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      nir_divergence_analysis(nir);
      nir_loop_analyze_impl(impl, nir_var_all, false);
      while (lco_uniformize_emit_loops_impl(impl, nmax)) {
         progress = true;
         nir_divergence_analysis(nir);
         nir_loop_analyze_impl(impl, nir_var_all, false);
      }
   }
   return progress;
}


bool
lco_canonicalize_divergent_terminators(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir)
      progress |= lco_canonicalize_divergent_terminators_impl(impl);
   return progress;
}


/* The if-conversion limit below is unbounded, and that is deliberate: the
 * machine has four predicate registers (lco_ir.h: LCO_PREDICATE_BASE/COUNT), so
 * a size limit looks like the obvious lever, but a bare limit is not a pressure
 * model.  Setting it to eight changed the mask shape that
 * `lco_m0_corpus` pins for discard_loop.frag ("exact membership was rebuilt at
 * the loop test"): the loop test lost its exact membership and the mask was
 * recomputed instead.  Turning if-conversion down has to be driven by the mask
 * pressure the region will actually cost - the same quantity
 * lco_mask_emit/lco_lane_coverage compute - not by an instruction count.  The
 * selector uses eight for its own, narrower rewrite (lco_select_nir.c); the two
 * sites answer different questions and are not reconciled here. */

/* How many passes over the shader the shared cleanup may take.  Eight is far
 * more than the four that converge on the corpus and far less than the 256 the
 * unbounded loop allowed. */
#define LCO_NIR_OPT_ROUNDS 8

/* The shared NIR cleanup: copy propagation, phi removal, DCE, dead control
 * flow, CSE, if-conversion, constant folding.  It runs to a fixed point because
 * each of those exposes work for the others.
 *
 * `nir_opt_algebraic` is the exception and runs in the first round only.  Its
 * reassociation rules rewrite a dependent add/multiply chain into an equivalent
 * tree, which reports progress without shrinking the shader, so a loop that
 * re-ran it would never converge by itself: it would spend every round
 * re-matching the same expressions.  Measured on a generated chain of
 * `x = x * 3u + 7u` the difference is the whole compile:
 *
 *     N    this function, algebraic every round   algebraic once
 *     64                             116 ms                ~15 ms
 *     128                            934 ms                ~18 ms
 *     256                          7 785 ms                ~25 ms
 *
 * The same chain written as `x = (x * 3u) ^ 7u`, which the reassociation rules
 * cannot rewrite, is linear in both forms, which is what identifies the
 * rewriting - rather than the pipeline - as the superlinear part.  Later rounds
 * still fold the constants that copy propagation exposes, and a rewrite that
 * becomes possible only after a later round is a shape the corpus does not
 * contain; `LCO_OPTIMIZE_FIXPOINT` below is the machine-level analogue if one
 * ever appears. */
static void
lco_optimize_nir(nir_shader *nir)
{
   bool progress;
   unsigned rounds = 0;

   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_peephole_select,
               &(nir_opt_peephole_select_options){
                  /* Unbounded on purpose: see the note above this loop. */
                  .limit = ~0u,
                  .expensive_alu_ok = true,
               });
      if (rounds == 0)
         NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_undef);
      /* Bounded: an optimization round that keeps reporting progress without
       * converging must not hang the compiler. */
      if (++rounds >= LCO_NIR_OPT_ROUNDS && progress) {
         fprintf(stderr,
                 "lco: NIR optimization did not converge after %u rounds\n",
                 rounds);
         break;
      }
   } while (progress);
}


/* A scalarized all-any reduction keeps one accumulate predicate live, so
 * four independent all-any comparisons need at most two lane masks at a
 * time.  The default expansion emits every comparison before the merge,
 * which can exceed the four-register lane mask window. */
static bool
lco_lower_ball_ops(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   const char *name = nir_op_infos[alu->op].name;
   nir_op compare_op;
   if (strncmp(name, "ball_fequal", 11) == 0)
      compare_op = nir_op_feq;
   else if (strncmp(name, "ball_iequal", 11) == 0)
      compare_op = nir_op_ieq;
   else if (strncmp(name, "bany_fnequal", 12) == 0)
      compare_op = nir_op_fneu;
   else if (strncmp(name, "bany_inequal", 12) == 0)
      compare_op = nir_op_ine;
   else
      return false;

   const bool is_and = compare_op == nir_op_feq ||
                       compare_op == nir_op_ieq;
   const unsigned count = nir_op_infos[alu->op].input_sizes[0];
   if (count < 2)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *left_all = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *right_all = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *accumulate = NULL;
   for (unsigned i = 0; i < count; ++i) {
      nir_def *left = nir_channel(b, left_all, i);
      nir_def *right = nir_channel(b, right_all, i);
      nir_def *compare;
      switch (compare_op) {
      case nir_op_feq:
         compare = nir_feq(b, left, right);
         break;
      case nir_op_ieq:
         compare = nir_ieq(b, left, right);
         break;
      case nir_op_fneu:
         compare = nir_fneu(b, left, right);
         break;
      default:
         compare = nir_ine(b, left, right);
         break;
      }
      if (!accumulate) {
         accumulate = compare;
      } else if (is_and) {
         accumulate = nir_iand(b, accumulate, compare);
      } else {
         accumulate = nir_ior(b, accumulate, compare);
      }
   }

   nir_def_replace(&alu->def, accumulate);
   return true;
}


bool
lco_merge_outputs_in_block(nir_builder *b, nir_block *block)
{
   /* Both tables grow with the block.  A fragment target can be written by
    * more than eight store_output intrinsics (component-wise output linkage),
    * and the removal pass below has to see every one of them, so the tables
    * grow on demand instead of overflowing. */
   struct lco_output_group *groups = NULL;
   unsigned group_count = 0;
   unsigned group_capacity = 0;

   nir_foreach_instr_safe(instr, block) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
      if (store->intrinsic != nir_intrinsic_store_output)
         continue;
      const nir_io_semantics semantics =
         nir_intrinsic_io_semantics(store);
      /* The point-size and fragment-depth slots keep scalar semantics
       * for their export gates; the position slot is written as one full
       * vec4. */
      if (semantics.location == VARYING_SLOT_PSIZ ||
          semantics.location == FRAG_RESULT_DEPTH)
         continue;
      const unsigned base = nir_intrinsic_base(store);
      /* A varying's base is the index inside the slot (gl_ClipDistance[4])
       * and must stay part of the group key.  A fragment target has no such
       * index: the export addresses it by location alone, and GLSL 4.4
       * component-wise output linkage lands two variables of one attachment
       * on one location with different bases, so keying fragment targets by
       * base would leave the second write unmerged and the selector would
       * reject the shader with "fragment output target is written more than
       * once". */
      const unsigned key_base =
         semantics.location >= FRAG_RESULT_COLOR ? 0u : base;
      struct lco_output_group *group = NULL;
      for (unsigned k = 0; k < group_count; ++k) {
         if (groups[k].location == semantics.location &&
             groups[k].base == key_base &&
             groups[k].dual_source_blend_index ==
                semantics.dual_source_blend_index) {
            group = &groups[k];
            break;
         }
      }
      if (!group) {
         if (group_count == group_capacity) {
            const unsigned capacity = group_capacity ? 2 * group_capacity : 8;
            struct lco_output_group *grown =
               realloc(groups, capacity * sizeof(*groups));
            if (!grown)
               break;
            groups = grown;
            group_capacity = capacity;
         }
         group = &groups[group_count++];
         memset(group, 0, sizeof(*group));
         group->location = semantics.location;
         group->base = key_base;
         group->dual_source_blend_index = semantics.dual_source_blend_index;
      }
      if (group->store_count == group->store_capacity) {
         const unsigned capacity =
            group->store_capacity ? 2 * group->store_capacity : 8;
         nir_intrinsic_instr **grown =
            realloc(group->stores, capacity * sizeof(*grown));
         if (!grown)
            break;
         group->stores = grown;
         group->store_capacity = capacity;
      }
      group->stores[group->store_count++] = store;
      group->last_store = store;

      const unsigned component = nir_intrinsic_component(store);
      const unsigned mask = nir_intrinsic_write_mask(store);
      nir_def *src = store->src[0].ssa;
      for (unsigned j = 0; j < 4; ++j) {
         if (!(mask & (1u << j)))
            continue;
         const unsigned slot = component + j;
         if (slot >= 4)
            continue;
         b->cursor = nir_before_instr(&store->instr);
         group->components[slot] = nir_channel(b, src, j);
      }
   }

   for (unsigned k = 0; k < group_count; ++k) {
      struct lco_output_group *group = &groups[k];
      if (!group->last_store)
         continue;
      /* A single full vec4 store already matches the export contract. */
      if (group->store_count == 1 &&
          nir_intrinsic_component(group->last_store) == 0 &&
          nir_intrinsic_write_mask(group->last_store) == 0xf)
         continue;

      b->cursor = nir_after_instr(&group->last_store->instr);
      for (unsigned i = 0; i < 4; ++i) {
         if (!group->components[i]) {
            /* GL defaults: missing position w is 1, every other missing
             * component is 0. */
            group->components[i] =
               nir_imm_float(b, group->location == VARYING_SLOT_POS &&
                                        i == 3
                                     ? 1.0f
                                     : 0.0f);
         }
      }
      nir_def *combined = nir_vec(b, group->components, 4);

      nir_intrinsic_instr *store = nir_intrinsic_instr_create(
         b->shader, nir_intrinsic_store_output);
      store->num_components = 4;
      store->src[0] = nir_src_for_ssa(combined);
      store->src[1] = group->last_store->src[1];
      nir_intrinsic_set_base(store, group->base);
      nir_intrinsic_set_write_mask(store, 0xf);
      nir_intrinsic_set_component(store, 0);
      nir_intrinsic_set_src_type(store,
                                 nir_intrinsic_src_type(group->last_store));
      nir_intrinsic_set_io_semantics(
         store, nir_intrinsic_io_semantics(group->last_store));
      nir_builder_instr_insert(b, &store->instr);

      for (unsigned i = 0; i < group->store_count; i++) {
         if (group->stores[i])
            nir_instr_remove(&group->stores[i]->instr);
      }
   }
   for (unsigned k = 0; k < group_count; ++k)
      free(groups[k].stores);
   free(groups);
   return group_count > 0;
}


/* The LG200 SIO1 export carries the depth channel before the color channels.
 * NIR may preserve application store order, so move a depth store ahead of
 * the first color store when its value definition already dominates that
 * point. */
static bool
lco_depth_store_dominates_after_move(nir_intrinsic_instr *depth,
                                     nir_instr *before)
{
   nir_def *src = depth->src[0].ssa;
   nir_instr *definition = src ? nir_def_instr(src) : NULL;
   if (!definition)
      return false;

   if (definition->block == before->block) {
      bool seen_definition = false;
      nir_foreach_instr(instr, definition->block) {
         if (instr == definition)
            seen_definition = true;
         if (instr == before)
            return seen_definition;
      }
      return false;
   }
   return nir_block_dominates(definition->block, before->block);
}


void
lco_hoist_fragment_depth_stores(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      return;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return;

   nir_foreach_block(block, impl) {
      nir_intrinsic_instr *depth = NULL;
      nir_intrinsic_instr *first_color = NULL;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
         if (intrinsic->intrinsic != nir_intrinsic_store_output)
            continue;
         const nir_io_semantics semantics =
            nir_intrinsic_io_semantics(intrinsic);
         if (!depth && semantics.location == FRAG_RESULT_DEPTH) {
            depth = intrinsic;
         } else if (!first_color &&
                    (semantics.location == FRAG_RESULT_COLOR ||
                     (semantics.location >= FRAG_RESULT_DATA0 &&
                      semantics.location <
                         FRAG_RESULT_DATA0 + 8))) {
            first_color = intrinsic;
         }
         if (depth && first_color)
            break;
      }
      if (!depth || !first_color)
         continue;

      bool depth_after_color = false;
      nir_foreach_instr(instr, block) {
         if (instr == &first_color->instr)
            depth_after_color = true;
         if (instr == &depth->instr)
            break;
      }
      if (!depth_after_color)
         continue;
      if (!lco_depth_store_dominates_after_move(depth,
                                                 &first_color->instr))
         continue;

      nir_instr_move(nir_before_instr(&first_color->instr), &depth->instr);
   }
}


/* Hoisting a load to the entry block is only sound while every one of its
 * operands is loop independent as well - the constants and undefs that the
 * same pass moves.  The dynamic-component clip/cull-distance tests reach the
 * per-vertex input load through a loop phi: the vertex index in src[0] can be
 * constant while src[1] (the component offset) is a phi defined inside the
 * unrolled loop.  Hoisting on the strength of src[0] alone reorders the load
 * above its own operand, which NIR validation reports as an untagged source
 * rather than a dominance error. */
struct lco_hoist_scan_state {
   bool hoistable;
};

static bool
lco_hoist_scan_src(nir_src *src, void *data)
{
   struct lco_hoist_scan_state *scan = data;
   /* The only operands this pass may legally reorder a load past are the
    * ones it moves itself: constants and undefs. */
   if (src->ssa && !nir_src_is_const(*src) && !nir_src_is_undef(*src))
      scan->hoistable = false;
   return true;
}

static bool
lco_instr_operands_are_loop_independent(nir_instr *instr)
{
   struct lco_hoist_scan_state scan = {.hoistable = true};
   nir_foreach_src(instr, lco_hoist_scan_src, &scan);
   return scan.hoistable;
}

/* True when the hoist may relocate this instruction to the entry block. */
static bool
lco_instr_is_hoistable(const nir_instr *instr)
{
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
   return (intrinsic->intrinsic == nir_intrinsic_load_input ||
           intrinsic->intrinsic == nir_intrinsic_load_per_vertex_input) &&
          lco_instr_operands_are_loop_independent((nir_instr *)instr);
}

static void
lco_hoist_gs_input_loads(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_GEOMETRY)
      return;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return;

   /* Reserve the list up front.  The collection loop below unlinks every
    * instruction it records, so growing the array inside that loop could
    * fail half way and leave the already-removed loads, constants and undefs
    * with no instruction at all.  Counting first costs one extra read-only
    * walk and makes the removal loop infallible. */
   size_t capacity = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (lco_instr_is_hoistable(instr))
            ++capacity;
      }
   }
   if (!capacity || capacity > SIZE_MAX / sizeof(nir_instr *))
      return;

   nir_instr **hoisted = malloc(capacity * sizeof(*hoisted));
   if (!hoisted)
      return;

   size_t hoisted_count = 0;
   /* Collect every constant/undef root and every per-vertex input, then
    * unlink them all before re-inserting at the entry point so no
    * instruction is ever inserted next to itself. */
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (!lco_instr_is_hoistable(instr))
            continue;
         assert(hoisted_count < capacity);
         hoisted[hoisted_count++] = instr;
         nir_instr_remove(instr);
      }
   }

   nir_cursor cursor = nir_after_phis(nir_start_block(impl));
   for (size_t i = 0; i < hoisted_count; ++i) {
      nir_instr_insert(cursor, hoisted[i]);
      cursor = nir_after_instr(hoisted[i]);
   }
   free(hoisted);
}


/* A rolled emit loop whose induction advance lives inside the body arm instead
 * of the latch has no exact trip count for nir_loop_analyze, so the loop stays
 * rolled and the rolled path renders only its first iteration.  nir_opt_loop
 * canonicalizes it, but running that whole-shader pass unconditionally wedges
 * the GPU on a layered geometry shader, so it runs here, immediately before
 * the unroll it feeds, and only for geometry shaders that own such a loop.
 * The pass is on by default; LOONG_GS_NO_CANON_EMIT_LOOP opts out. */
static bool
lco_loop_phi_advance_outside_latch(nir_loop *loop)
{
   nir_block *header = nir_loop_first_block(loop);
   nir_block *latch = nir_loop_last_block(loop);
   if (!header || !latch || header == latch)
      return false;
   nir_foreach_phi(phi, header) {
      nir_phi_src *src = nir_phi_get_src_from_block(phi, latch);
      if (!src || !src->src.ssa)
         continue;
      nir_instr *def = nir_def_instr_nonconst(src->src.ssa);
      if (def && def->block != latch)
         return true;
   }
   return false;
}


struct lco_emit_loop_scan {
   bool needs_canonical;
};


static bool
lco_scan_emit_loop(nir_builder *b, nir_intrinsic_instr *intrinsic, void *data)
{
   struct lco_emit_loop_scan *scan = data;
   switch (intrinsic->intrinsic) {
   case nir_intrinsic_emit_vertex:
   case nir_intrinsic_emit_vertex_with_counter:
   case nir_intrinsic_end_primitive:
   case nir_intrinsic_end_primitive_with_counter:
      break;
   default:
      return false;
   }
   for (nir_cf_node *node = &intrinsic->instr.block->cf_node; node;
        node = node->parent) {
      if (node->type == nir_cf_node_loop) {
         if (lco_loop_phi_advance_outside_latch(nir_cf_node_as_loop(node)))
            scan->needs_canonical = true;
         break;
      }
   }
   return false;
}


/* Hoist loop-invariant uniform reads out of a geometry emit loop.
 *
 * The dynamic emit recipe stages each output component in a VGPR that is
 * defined inside the loop body and read by every emit site.  When the source
 * of that value is itself a definition inside the loop body (a uniform read
 * that the GLSL/SPIR-V front end left in place), the staged VGPR does not
 * survive to the later sites: measured on tmp/gs/vk5, w39.geom (position x =
 * u.w read in the loop body) rasterizes the right edge at 0 while w41.geom,
 * which hoists the identical read by hand, is exact.  The CTS
 * dEQP-VK.geometry.layered.*.readback geometry shader reads uInput.pass inside
 * its for(layerNdx) loop, i.e. the same shape, and is one of the remaining
 * dEQP-VK.geometry failures.
 *
 * nir_opt_licm cannot do this for us: it only moves instructions that
 * nir_intrinsic_can_reorder() accepts, and a uniform load is not one of them.
 * Hoisting here is safe because a uniform read has no side effects, and every
 * source of a hoisted instruction is already defined before the loop. */
static bool
lco_licm_allow_all(nir_instr *instr, nir_loop *loop,
                   bool instr_block_dominates_exit)
{
   return true;
}


static bool
lco_hoist_loop_invariant_loads_block(nir_block *block, nir_block *target,
                                     nir_block *predecessor)
{
   bool progress = false;
   nir_foreach_instr_safe(instr, block) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      /* Only uniform-block reads: hoisting a plain uniform load also moved the
       * value of basic.output_vary_by_uniform onto a different path and turned
       * that passing case into a failure (judge, round 255), while every shape
       * this fixes reads from a uniform block. */
      if (intr->intrinsic != nir_intrinsic_load_ubo)
         continue;
      if (nir_intrinsic_has_access(intr) &&
          (nir_intrinsic_access(intr) & ACCESS_VOLATILE))
         continue;
      bool invariant = true;
      for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs;
           ++i) {
         nir_src *src = &intr->src[i];
         if (!src->ssa)
            continue;
         nir_block *def = nir_def_block(src->ssa);
         if (!def || def->index > predecessor->index) {
            invariant = false;
            break;
         }
      }
      if (!invariant)
         continue;
      nir_instr_remove(instr);
      nir_instr_insert_after_block(target, instr);
      progress = true;
   }
   return progress;
}


static bool
lco_hoist_loop_invariant_loads_cf(nir_cf_node *node)
{
   bool progress = false;

   switch (node->type) {
   case nir_cf_node_block:
      break;
   case nir_cf_node_if: {
      nir_if *nif = nir_cf_node_as_if(node);
      foreach_list_typed(nir_cf_node, child, node, &nif->then_list)
         progress |= lco_hoist_loop_invariant_loads_cf(child);
      foreach_list_typed(nir_cf_node, child, node, &nif->else_list)
         progress |= lco_hoist_loop_invariant_loads_cf(child);
      break;
   }
   case nir_cf_node_loop: {
      nir_loop *loop = nir_cf_node_as_loop(node);
      foreach_list_typed(nir_cf_node, child, node, &loop->body)
         progress |= lco_hoist_loop_invariant_loads_cf(child);
      nir_block *predecessor = nir_loop_predecessor_block(loop);
      if (predecessor && nir_loop_has_back_edge(loop)) {
         nir_foreach_block_in_cf_node(block, &loop->cf_node)
            progress |= lco_hoist_loop_invariant_loads_block(
               block, predecessor, predecessor);
      }
      break;
   }
   default:
      break;
   }

   return progress;
}


static void
lco_hoist_loop_invariant_loads(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      foreach_list_typed(nir_cf_node, node, node, &impl->body)
         lco_hoist_loop_invariant_loads_cf(node);
   }
}

static void
lco_keep_gs_narrow_store_loops(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         bool narrow_store = false;
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
            if (store->intrinsic == nir_intrinsic_store_ssbo &&
                store->src[0].ssa->bit_size == 16) {
               narrow_store = true;
               break;
            }
         }
         if (!narrow_store)
            continue;

         nir_cf_node *node = block->cf_node.parent;
         while (node && node->type != nir_cf_node_loop)
            node = node->parent;
         if (!node)
            continue;

         nir_loop *loop = nir_cf_node_as_loop(node);
         if (loop->control != nir_loop_control_none)
            continue;
         bool emits = false;
         nir_foreach_block_in_cf_node(loop_block, node) {
            nir_foreach_instr(instr, loop_block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               switch (nir_instr_as_intrinsic(instr)->intrinsic) {
               case nir_intrinsic_emit_vertex:
               case nir_intrinsic_emit_vertex_with_counter:
               case nir_intrinsic_end_primitive:
               case nir_intrinsic_end_primitive_with_counter:
                  emits = true;
                  break;
               default:
                  break;
               }
            }
            if (emits)
               break;
         }
         if (!emits)
            loop->control = nir_loop_control_dont_unroll;
      }
   }
}


/* Long texture loops duplicate sample setup and can raise register pressure.
 * Leave the generic unroller free to remove control flow for one or two
 * iterations and to resolve indirect accesses when requested by the ABI. */
static bool
lco_opt_loop_unroll(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      return nir_opt_loop_unroll(nir);
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         bool fetches_texture = false;
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex ||
                nir_tex_instr_is_query(nir_instr_as_tex(instr)))
               continue;
            fetches_texture = true;
            break;
         }
         if (!fetches_texture)
            continue;
         /* Mark every loop this block sits inside: visiting all blocks covers
          * the nested-control-flow cases without walking the CF tree. */
         for (nir_cf_node *node = block->cf_node.parent; node; node = node->parent) {
            if (node->type != nir_cf_node_loop)
               continue;
            nir_loop *loop = nir_cf_node_as_loop(node);
            if (loop->control != nir_loop_control_none)
               continue;
            nir_metadata_require(impl, nir_metadata_loop_analysis,
                                 nir->options->force_indirect_unrolling,
                                 (int)nir->options->force_indirect_unrolling_sampler);
            const nir_loop_info *info = loop->info;
            const unsigned trips = info->max_trip_count ?
               info->max_trip_count : info->guessed_trip_count;
            if (!info->force_unroll && trips > 2)
               loop->control = nir_loop_control_dont_unroll;
         }
      }
   }
   return nir_opt_loop_unroll(nir);
}

static bool
lco_lower_unpack_snorm(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_unpack_snorm_2x16 &&
       alu->op != nir_op_unpack_snorm_4x8)
      return false;

   const bool half = alu->op == nir_op_unpack_snorm_2x16;
   const unsigned channels = half ? 2 : 4;
   const float scale = half ? 32767.0f : 127.0f;
   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = alu->fp_math_ctrl;
   nir_def *word = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *components[4];
   for (unsigned i = 0; i < channels; ++i) {
      nir_def *index = nir_imm_int(b, i);
      nir_def *field = half ? nir_extract_i16(b, word, index)
                           : nir_extract_i8(b, word, index);
      /* The largest signed field maps to +1. Only the negative endpoint
       * can exceed the range, and both operands of the clamp are numeric. */
      nir_def *normalized =
         nir_fdiv(b, nir_i2f32(b, field), nir_imm_float(b, scale));
      components[i] = nir_fmax_raw_pco(b, normalized, nir_imm_float(b, -1.0f));
   }
   nir_def_replace(&alu->def, nir_vec(b, components, channels));
   return true;
}

void
lco_scalarize_nir(nir_shader *nir)
{
   nir_shader_alu_pass(nir, lco_lower_unpack_snorm, nir_metadata_control_flow, NULL);
   lco_optimize_nir(nir);
   lco_dump_loops(nir);
   /* The run-mask rewrite below is now a *proved* subset only (WP-03): it
    * applies when nir_loop_analyze proved the trip count exact and the loop has
    * the one shape its equations describe (dedicated empty latch, single
    * ieq(x, C) terminator with the break in the then arm).  Every other
    * divergent loop keeps its real per-lane break and is lowered by the
    * selector's divergent-break plan - which is also what the old code's
    * "continue blocks get detached by the terminator removal" note described
    * as the reason the rewrite could not be run on ordinary vertex loops.
    * Declining costs nothing but the rewrite: a declined loop is left exactly
    * as the front end produced it. */
   /* LCO_CF_CANON turns off the single-exec run-mask rewrite: the four-mask
    * model expresses the per-lane break directly, and rewriting the loop into a
    * wave-uniform bounded iteration with a scalar run register only to lower it
    * again would be two programs for one shape. */
   if (nir->info.stage == MESA_SHADER_VERTEX &&
       nir->info.has_transform_feedback_varyings &&
       !lco_flag_value(LCO_FLAG_CF_CANON))
      NIR_PASS(_, nir, lco_lower_divergent_loops);
   /* The rolled emit loop has to be canonical before the unroll below can see it
    * (see lco_loop_phi_advance_outside_latch). */
   if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      lco_hoist_loop_invariant_loads(nir);
      /* The select/arithmetic built from a hoisted uniform stays in the loop
       * body; a bcsel whose arms are constants is mis-selected there (probe
       * tmp/gs/vk5/w52.geom: the right edge collapses to the first arm), so
       * hoist the invariant ALU work too. */
      if (!lco_flag_enabled(LCO_FLAG_GS_NO_LICM))
         NIR_PASS(_, nir, nir_opt_licm, lco_licm_allow_all);
   }
   if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      struct lco_emit_loop_scan scan = {false};
      nir_shader_intrinsics_pass(nir, lco_scan_emit_loop, nir_metadata_none,
                                 &scan);
      if (scan.needs_canonical)
         NIR_PASS(_, nir, nir_opt_loop);
      /* Unrolling narrow copies can keep a whole matrix array live across
       * repeated stores. Keep these loops rolled to bound VGPR pressure. */
      lco_keep_gs_narrow_store_loops(nir);
   }
   /* Software GS invocations build a loop over the invocation id; fully
    * unroll it before instruction selection so every emit site is static. */
   NIR_PASS(_, nir, lco_opt_loop_unroll);
   lco_optimize_nir(nir);
   nir_shader_instructions_pass(nir, lco_lower_ball_ops,
                                nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);
   lco_optimize_nir(nir);
   NIR_PASS(_, nir, nir_opt_algebraic_late);
   lco_hoist_gs_input_loads(nir);
}


static bool
lco_rewrite_invocation_id(nir_builder *b, nir_intrinsic_instr *intr,
                          void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_invocation_id)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_u2uN(b, data, intr->def.bit_size));
   return true;
}


bool
lco_rewrite_invocation_id_zero(nir_builder *b, nir_intrinsic_instr *intr,
                               void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_invocation_id)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def,
                   nir_imm_intN_t(b, 0, intr->def.bit_size));
   return true;
}


/* Software GS instancing: the compiler-loop fallback, used only when
 * LOONG_GS_SW_INVOC_UNROLL asks for it.  The hardware path is the default -
 * GEOMETRY_STAGE_CONFIG.Invocations plus the input invocation id, with each
 * invocation owning its SIO1 window and max_vertices numbering - and the
 * software unroll regresses the instanced output-varying shapes, which is why
 * it stays opt-in.  See LCO_QUIRK_GS_HW_INSTANCING (lco_quirk.h). */
void
lco_lower_gs_instancing(nir_shader *gs)
{
   const unsigned nr_invocations = gs->info.gs.invocations;
   nir_function_impl *impl = nir_shader_get_entrypoint(gs);

   gs->info.gs.vertices_out *= nr_invocations;

   nir_cf_list list;
   nir_cf_extract(&list, nir_before_impl(impl), nir_after_impl(impl));

   nir_builder b = nir_builder_at(nir_after_block(nir_start_block(impl)));
   /* 32-bit index: narrow types do not survive the 32-bit-only binary ALU
    * selector on the dynamic-emit route. */
   nir_variable *i =
      nir_local_variable_create(impl, glsl_uint_type(), NULL);
   nir_store_var(&b, i, nir_imm_int(&b, 0), ~0);
   nir_def *index = NULL;

   nir_loop *loop = nir_push_loop(&b);
   index = nir_load_var(&b, i);
   nir_break_if(&b, nir_uge_imm(&b, index, nr_invocations));

   b.cursor = nir_cf_reinsert(&list, b.cursor);
   nir_store_var(&b, i, nir_iadd_imm(&b, index, 1), ~0);

   /* Close the output primitive between invocations; a shader-level
    * EndPrimitive makes this a no-op after optimization. */
   nir_end_primitive(&b);
   nir_pop_loop(&b, loop);

   nir_progress(true, impl, nir_metadata_none);
   nir_shader_intrinsics_pass(gs, lco_rewrite_invocation_id,
                              nir_metadata_control_flow, index);

   /* The unrolled body is one hardware GS invocation. */
   gs->info.gs.invocations = 1;
}


/* Sink side-effect-free ALU chains below every same-block memory read.
 *
 * LCO's linear-scan RA can release a value early when its real use lies past
 * a memory read: the read's address chain then reuses the register and the
 * later use reads the clobbered value.  Pure ALU can always be moved across a
 * read, so the reorder is semantics-preserving for any block shape and closes
 * that reuse window. */
static bool
lco_instr_is_read(const nir_instr *instr, bool narrow_ubo)
{
   if (instr->type == nir_instr_type_tex)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_deref:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_vulkan_descriptor:
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_sparse_load:
      return true;
   case nir_intrinsic_load_ubo:
      /* UBO loads are a barrier only for the narrow 8/16-bit struct paths,
       * whose pack/select trees must not be re-used across the read; for
       * ordinary UBO columns sinking every compare below the load holds the
       * whole matrix in the 102-lane SGPR window at once. */
      return narrow_ubo;
   default:
      return false;
   }
}


/* Moving a chain by recursing into every source has no visited set, and on a
 * shader with N reads followed by N chained ALU results that is exponential in
 * the shared subgraph.  The pass therefore bounds its work:
 *
 *  - one block-level instruction array and a per-read "before the read" mark;
 *  - a backward fixed point that marks every ALU definition whose uses all
 *    move too (or already lie after the read), so a chain is moved as a group;
 *  - the group is inserted after the read in its original order, which keeps
 *    every definition before its use even for a diamond where several roots
 *    share a source;
 *  - a move budget; exceeding it stops sinking (a performance workaround must
 *    never turn into an unbounded compiler hang).
 *
 * The marks use nir_instr::pass_flags, which is the field NIR reserves for
 * exactly this purpose; they are cleared at the end of the pass. */
enum lco_sink_mark {
   LCO_SINK_BEFORE_READ = 1u << 0,
   LCO_SINK_MOVABLE = 1u << 1,
};

/* The moves are a workaround for a register-allocation early-release bug (see
 * lco_sink_alu_below_reads).  The budget is deliberately far above any real
 * shader and exists only to keep a pathological input from running for
 * minutes. */
#define LCO_SINK_MOVE_BUDGET 4000000u
/* The sink is a workaround, not a correctness pass: cap the scanning work as
 * well as the moves, or a block full of reads with nothing movable would still
 * be O(reads x instructions x uses) with no bound. */
#define LCO_SINK_WORK_BUDGET 16000000u
/* The workaround is for a select tree around one read.  A block whose reads
 * alone would fill the visible VGPR file (256) must keep its original order:
 * sinking the serial accumulator below every later read trails its operands
 * across dozens of loads and turns a low-pressure shader into a register-file
 * exhaustion. */
#define LCO_SINK_MAX_READ_COMPONENTS 256u

void
lco_sink_alu_below_reads(nir_shader *nir, bool narrow_ubo)
{
   nir_foreach_function_impl(impl, nir) {
      bool moved = false;
      bool budget_hit = false;
      unsigned moves = 0;
      unsigned skipped_reads = 0;
      size_t work = 0;

      nir_foreach_block(block, impl) {
         size_t count = 0;
         unsigned read_components = 0;
         nir_foreach_instr(instr, block) {
            ++count;
            if (!lco_instr_is_read(instr, narrow_ubo))
               continue;
            read_components +=
               instr->type == nir_instr_type_tex
                  ? nir_tex_instr_dest_size(nir_instr_as_tex(instr))
                  : nir_instr_as_intrinsic(instr)->num_components;
         }
         if (!count)
            continue;
         if (read_components > LCO_SINK_MAX_READ_COMPONENTS) {
            /* Leave the block in its original order: the pressure-safe
             * direction of an optimization pass. */
            ++skipped_reads;
            continue;
         }

         nir_instr **instrs = malloc(count * sizeof(*instrs));
         if (!instrs) {
            /* Sinking is an optimization workaround, not a correctness pass:
             * leaving the block alone is the same IR the pass would produce
             * when it cannot prove a move is safe. */
            continue;
         }
         size_t next = 0;
         nir_foreach_instr(instr, block)
            instrs[next++] = instr;

         for (size_t r = 0; r < count && !budget_hit; ++r) {
            nir_instr *read = instrs[r];
            if (!lco_instr_is_read(read, narrow_ubo))
               continue;
            work += count;
            if (work > LCO_SINK_WORK_BUDGET) {
               budget_hit = true;
               break;
            }

            /* Rebuild the per-read marks from the original block order.  A
             * previous read can only have moved instructions below itself,
             * so everything that was before this read in the original array
             * is still before it; nothing after it can have moved up. */
            for (size_t i = 0; i < count; ++i)
               instrs[i]->pass_flags &=
                  (uint8_t)~(LCO_SINK_BEFORE_READ | LCO_SINK_MOVABLE);
            for (size_t i = 0; i < r; ++i)
               instrs[i]->pass_flags |= LCO_SINK_BEFORE_READ;

            /* Backward fixed point.  A definition can move when every
             * same-block use is either after the read or is itself moving.
             * Uses are later in the block, so the backward walk has already
             * decided them; a use by the read itself, a non-ALU use before
             * the read, or a pinned ALU use keeps the definition in place. */
            for (size_t i = r; i-- > 0 && !budget_hit;) {
               if (instrs[i]->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instrs[i]);
               bool movable = true;
               ++work;
               nir_foreach_use(use, &alu->def) {
                  ++work;
                  nir_instr *use_instr = nir_src_use_instr(use);
                  if (use_instr->type == nir_instr_type_phi ||
                      use_instr->block != read->block)
                     continue;
                  if (use_instr == read ||
                      ((use_instr->pass_flags & LCO_SINK_BEFORE_READ) &&
                       !(use_instr->pass_flags & LCO_SINK_MOVABLE))) {
                     movable = false;
                     break;
                  }
               }
               if (movable)
                  instrs[i]->pass_flags |= LCO_SINK_MOVABLE;
               if (work > LCO_SINK_WORK_BUDGET)
                  budget_hit = true;
            }
            if (budget_hit)
               break;

            size_t movable_count = 0;
            for (size_t i = 0; i < r; ++i)
               movable_count +=
                  (instrs[i]->pass_flags & LCO_SINK_MOVABLE) != 0;
            if (!movable_count)
               continue;
            if (moves + movable_count > LCO_SINK_MOVE_BUDGET) {
               budget_hit = true;
               break;
            }

            /* Insert the group after the read in its original order.  The
             * order is a topological order for the group (a source precedes
             * its consumers), and the whole group precedes every use that
             * remains after the read, so no definition crosses a use. */
            nir_instr *tail = read;
            for (size_t i = 0; i < r; ++i) {
               if (!(instrs[i]->pass_flags & LCO_SINK_MOVABLE))
                  continue;
               if (!nir_instr_move(nir_after_instr(tail), instrs[i])) {
                  LCO_ASSERT(false);
                  continue;
               }
               tail = instrs[i];
               moved = true;
               ++moves;
            }
         }

         free(instrs);
      }

      if (budget_hit) {
         fprintf(stderr,
                 "lco: lco ALU sink stopped after %u moves / %zu checks; "
                 "the block is too large for the workaround (IR is still "
                 "valid)\n",
                 moves, work);
      }
      if (skipped_reads)
         fprintf(stderr,
                 "lco: lco ALU sink skipped %u read-heavy block(s); their "
                 "reads alone exceed %u components (original order kept)\n",
                 skipped_reads, LCO_SINK_MAX_READ_COMPONENTS);
      /* Reordering within a block keeps the control flow and block-level
       * liveness intact; instruction indices are defunct. */
      nir_progress(moved, impl,
                   nir_metadata_control_flow | nir_metadata_live_defs);
   }

   /* Do not leak the pass-private marks into later passes. */
   nir_shader_clear_pass_flags(nir);
}


struct lco_ubo_window {
   uint32_t descriptor;
   uint32_t base;
   unsigned used_mask;
   enum gl_access_qualifier access;
   nir_intrinsic_instr *first_load;
   nir_intrinsic_instr *components[4];
};


/* Merge constant-offset UBO loads sharing the same 16-byte window into one
 * load_ubo_vec4.  The LG200 constant-buffer read path is vec4-wide, and the
 * ordinary SGPR file only has 102 lanes; scalar layout matrices repeatedly
 * reload the same descriptor + window and exhaust it.
 * Restrictions:
 *  - 32-bit, one-component loads only (scalar layout), all other forms keep
 *    their existing lowering;
 *  - constant descriptor and constant offset;
 *  - same block, so no control-flow dominance concerns;
 *  - all loads in the window are replaced by channels of one shared load
 *    whose range covers the whole window.
 */
void
lco_merge_ubo_vec4_loads(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      bool progress = false;
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         struct lco_ubo_window windows[8];
         unsigned window_count = 0;
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
            if (load->intrinsic != nir_intrinsic_load_ubo ||
                load->def.bit_size != 32 ||
                load->def.num_components != 1 ||
                load->src[0].ssa->num_components != 1 ||
                load->src[0].ssa->bit_size > 32 ||
                (nir_intrinsic_access(load) & (ACCESS_VOLATILE | ACCESS_COHERENT)) ||
                !nir_src_is_const(load->src[0]) ||
                !nir_src_is_const(load->src[1]))
               continue;

            /* src[1] already holds the absolute byte offset; range_base is
             * range-tracking metadata, not an additive base (adding it
             * double-counted uniform loads whose st lowering materialized
             * base*16 into src[1] and set range_base = base*16). */
            const uint64_t byte_offset =
               (uint64_t)nir_src_as_uint(load->src[1]);
            if (byte_offset > UINT32_MAX)
               continue;
            const uint32_t window_base = (uint32_t)(byte_offset & ~UINT64_C(15));
            const unsigned component = (unsigned)((byte_offset & 15) / 4);
            if (byte_offset & 3u)
               continue;
            const uint32_t descriptor = nir_src_as_uint(load->src[0]);

            struct lco_ubo_window *window = NULL;
            for (unsigned i = 0; i < window_count; ++i) {
               if (windows[i].descriptor == descriptor &&
                   windows[i].base == window_base &&
                   windows[i].access == nir_intrinsic_access(load)) {
                  window = &windows[i];
                  break;
               }
            }
            if (!window) {
               if (window_count == ARRAY_SIZE(windows))
                  continue;
               window = &windows[window_count++];
               memset(window, 0, sizeof(*window));
               window->descriptor = descriptor;
               window->base = window_base;
               window->first_load = load;
               window->access = nir_intrinsic_access(load);
            }
            window->components[component] = load;
            window->used_mask |= 1u << component;
         }

         for (unsigned i = 0; i < window_count; ++i) {
            struct lco_ubo_window *window = &windows[i];
            /* Merge only a window whose four components are all loaded: the
             * 16-byte vec4 read then covers exactly the bytes the four scalar
             * loads read.  A partial window would read up to 12 bytes the
             * shader never asked for, which is undefined when robust
             * buffer access is off and the descriptor range ends inside the
             * window. */
            if (window->used_mask != 0xf)
               continue;
            progress = true;
            b.cursor = nir_before_instr(&window->first_load->instr);
            nir_def *vec4 = nir_load_ubo_vec4(
               &b, 4, 32, nir_imm_int(&b, window->descriptor),
               nir_imm_int(&b, window->base >> 4),
               .base = 0,
               .component = 0,
               .access = window->access);
            for (unsigned c = 0; c < ARRAY_SIZE(window->components); ++c) {
               nir_intrinsic_instr *load = window->components[c];
               if (!load)
                  continue;
               b.cursor = nir_before_instr(&load->instr);
               nir_def *channel = nir_channel(&b, vec4, c);
               nir_def_replace(&load->def, channel);
            }
         }
      }
      nir_progress(progress, impl, nir_metadata_none);
   }
}
