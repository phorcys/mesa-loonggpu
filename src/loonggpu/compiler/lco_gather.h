/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_GATHER_H
#define LCO_GATHER_H

#include "lco_flags.h"
#include <stdlib.h>

#include "compiler/nir/nir.h"

/* Native gather selection is shared by the Vulkan lowering pass and LCO.
 * Keeping the structural contract here prevents one layer from silently
 * passing a source that the other layer drops.  Variant-specific checks, such
 * as the constant offset range, remain at the consumer. */
static inline bool
lco_gather_source_scalar_32(const nir_tex_instr *tex, nir_tex_src_type type)
{
   const int index = nir_tex_instr_src_index(tex, type);
   if (index < 0 || !tex->src[index].src.ssa)
      return false;

   const nir_def *value = tex->src[index].src.ssa;
   return value->num_components == 1 && value->bit_size == 32;
}

/* The native gather tuple stages a zero bias and has no distinct-mip
 * descriptor, so a nonzero or dynamic bias cannot be expressed through it. */
static inline bool
lco_gather_bias_source_zero(const nir_tex_instr *tex)
{
   const int index = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   if (index < 0 || !lco_gather_source_scalar_32(tex, nir_tex_src_bias))
      return false;

   const nir_src source = tex->src[index].src;
   return nir_src_is_const(source) && nir_src_as_uint(source) == 0;
}

/* Every LG200 gather writes a four-lane 32-bit result and selects one
 * descriptor component through the instruction dmask.  Validate that before
 * either native selection or a software fallback can reinterpret a malformed
 * result/component. */
static inline bool
lco_gather_result_valid(const nir_tex_instr *tex)
{
   return tex->def.bit_size == 32 && tex->def.num_components == 4 &&
          (tex->dest_type == nir_type_float32 ||
           tex->dest_type == nir_type_int32 ||
           tex->dest_type == nir_type_uint32) &&
          tex->component < 4;
}

/* Native tuples consume the coordinate SSA directly as 32-bit scalar
 * components.  Keep the source shape in the shared contract instead of
 * relying on the selector's later value extraction to reject malformed NIR.
 */
static inline bool
lco_gather_coord_source_valid(const nir_tex_instr *tex)
{
   const int index = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (index < 0 || !tex->src[index].src.ssa)
      return false;

   const nir_def *coord = tex->src[index].src.ssa;
   return coord->num_components == tex->coord_components &&
          coord->num_components == 2 + tex->is_array &&
          coord->bit_size == 32;
}

/* Native tuples pack implementation offsets as two signed 32-bit values.
 * Keep this shape check in the shared predicate so LCO cannot classify a
 * malformed source as a native gather before the selector's diagnostics run.
 */
static inline bool
lco_gather_offset_source_valid(const nir_tex_instr *tex, int index)
{
   if (index < 0 || !tex->src[index].src.ssa)
      return false;

   const nir_def *offset = tex->src[index].src.ssa;
   return offset->num_components == 2 && offset->bit_size == 32;
}

/* Native gather offsets use signed six-bit X/Y fields with the Vulkan
 * inclusive range [-32, 31].  Keep the value check beside the source-shape
 * check so descriptor lowering and LCO selection cannot diverge. */
static inline bool
lco_gather_offset_source_in_range(const nir_tex_instr *tex, int index)
{
   if (!lco_gather_offset_source_valid(tex, index) ||
       !nir_src_is_const(tex->src[index].src))
      return false;

   const int64_t x = nir_src_comp_as_int(tex->src[index].src, 0);
   const int64_t y = nir_src_comp_as_int(tex->src[index].src, 1);
   return x >= -32 && x <= 31 && y >= -32 && y <= 31;
}

/* nir_tex_instr_src_index() returns the first matching source.  Reject
 * duplicate tuple sources before callers use that helper, otherwise a
 * malformed instruction could silently lose a second LOD/offset/comparator
 * (or descriptor reference) while still selecting native hardware. */
static inline bool
lco_gather_sources_unique(const nir_tex_instr *tex)
{
   unsigned coord = 0, offset = 0, bias = 0, lod = 0, min_lod = 0,
            max_lod = 0, packed_lod = 0, comparator = 0;
   unsigned texture_ref = 0, sampler_ref = 0;

   for (unsigned i = 0; i < tex->num_srcs; ++i) {
      switch (tex->src[i].src_type) {
      case nir_tex_src_coord:
         if (++coord > 1)
            return false;
         break;
      case nir_tex_src_offset:
         if (++offset > 1)
            return false;
         break;
      case nir_tex_src_bias:
         if (++bias > 1)
            return false;
         break;
      case nir_tex_src_lod:
         if (++lod > 1)
            return false;
         break;
      case nir_tex_src_min_lod:
         if (++min_lod > 1)
            return false;
         break;
      case nir_tex_src_max_lod_kk:
         if (++max_lod > 1)
            return false;
         break;
      case nir_tex_src_lod_bias_min_agx:
         if (++packed_lod > 1)
            return false;
         break;
      case nir_tex_src_comparator:
         if (++comparator > 1)
            return false;
         break;
      case nir_tex_src_texture_deref:
      case nir_tex_src_texture_deref_intrinsic:
      case nir_tex_src_texture_handle:
         if (++texture_ref > 1)
            return false;
         break;
      case nir_tex_src_sampler_deref:
      case nir_tex_src_sampler_deref_intrinsic:
      case nir_tex_src_sampler_handle:
         if (++sampler_ref > 1)
            return false;
         break;
      default:
         break;
      }
   }

   return true;
}

/* Both descriptor lowering and LCO must agree on which source kinds can be
 * carried by the native tuple.  Intrinsic/unknown source kinds are kept
 * outside this list so producers cannot bypass the fail-closed boundary. */
static inline bool
lco_gather_source_type_supported(const nir_tex_instr *tex,
                                 nir_tex_src_type type)
{
   switch (type) {
   case nir_tex_src_coord:
   case nir_tex_src_offset:
   case nir_tex_src_bias:
   case nir_tex_src_lod:
   case nir_tex_src_texture_deref:
   case nir_tex_src_sampler_deref:
   case nir_tex_src_texture_handle:
   case nir_tex_src_sampler_handle:
      return true;
   case nir_tex_src_comparator:
      return tex->is_shadow;
   default:
      return false;
   }
}

enum lco_native_gather_tuple_kind {
   LCO_NATIVE_GATHER_TUPLE_INVALID,
   /* {x, y, layer-or-zero}. */
   LCO_NATIVE_GATHER_TUPLE_COORDS,
   /* {x, y, layer-or-zero, lod}. */
   LCO_NATIVE_GATHER_TUPLE_COORDS_LOD,
   /* {bias, x, y}. */
   LCO_NATIVE_GATHER_TUPLE_BIAS_COORDS,
   /* {packed_offset, x, y}. */
   LCO_NATIVE_GATHER_TUPLE_OFFSET_COORDS,
   /* {packed_offset, x, y, lod}. */
   LCO_NATIVE_GATHER_TUPLE_OFFSET_COORDS_LOD,
   /* {compare, x, y}. */
   LCO_NATIVE_GATHER_TUPLE_COMPARE_COORDS,
   /* {compare, x, y, lod}. */
   LCO_NATIVE_GATHER_TUPLE_COMPARE_COORDS_LOD,
   /* {compare, packed_offset, x, y, zero lod}. */
   LCO_NATIVE_GATHER_TUPLE_COMPARE_OFFSET_COORDS,
   /* {compare, packed_offset, x, y, lod}. */
   LCO_NATIVE_GATHER_TUPLE_COMPARE_OFFSET_COORDS_LOD,
};

static inline enum lco_native_gather_tuple_kind
lco_native_gather_tuple_kind(const nir_tex_instr *tex);

/* Register-window layout for a native gather.  The instruction encoding stores
 * only the VJ base, while the instruction reads the values in this order:
 * optional compare/offset prefix, x/y[, layer], then the final zero-or-explicit
 * LOD slot.  Keep the slot arithmetic in one place so the selector and its
 * validation cannot drift. */
struct lco_native_gather_layout {
   enum lco_native_gather_tuple_kind kind;
   unsigned width;
   unsigned coord_slot;
   unsigned lod_slot;
   bool has_compare;
   bool has_bias;
   bool has_offset;
   bool has_lod;
};

static inline struct lco_native_gather_layout
lco_native_gather_layout(const nir_tex_instr *tex)
{
   const enum lco_native_gather_tuple_kind kind =
      lco_native_gather_tuple_kind(tex);
   struct lco_native_gather_layout layout = {
      .kind = kind,
   };
   if (kind == LCO_NATIVE_GATHER_TUPLE_INVALID)
      return layout;

   layout.has_compare =
      kind == LCO_NATIVE_GATHER_TUPLE_COMPARE_COORDS ||
      kind == LCO_NATIVE_GATHER_TUPLE_COMPARE_COORDS_LOD ||
      kind == LCO_NATIVE_GATHER_TUPLE_COMPARE_OFFSET_COORDS ||
      kind == LCO_NATIVE_GATHER_TUPLE_COMPARE_OFFSET_COORDS_LOD;
   layout.has_bias = kind == LCO_NATIVE_GATHER_TUPLE_BIAS_COORDS;
   layout.has_offset =
      kind == LCO_NATIVE_GATHER_TUPLE_OFFSET_COORDS ||
      kind == LCO_NATIVE_GATHER_TUPLE_OFFSET_COORDS_LOD ||
      kind == LCO_NATIVE_GATHER_TUPLE_COMPARE_OFFSET_COORDS ||
      kind == LCO_NATIVE_GATHER_TUPLE_COMPARE_OFFSET_COORDS_LOD;
   layout.coord_slot = layout.has_compare + layout.has_bias + layout.has_offset;
   layout.has_lod = kind != LCO_NATIVE_GATHER_TUPLE_BIAS_COORDS;
   layout.lod_slot = layout.has_lod
      ? layout.coord_slot + 2 + tex->is_array : 0;
   layout.width = layout.coord_slot + 2 + tex->is_array + layout.has_lod;
   return layout;
}

/* The LG200 tex-gather encoding carries a VJ base field and the instruction
 * reads a suffix-dependent source window rooted at that base; this helper
 * describes the logical placement independently of the encoded field. */
static inline enum lco_native_gather_tuple_kind
lco_native_gather_tuple_kind(const nir_tex_instr *tex)
{
   /* Keep this helper purely structural; callers own semantic gates. */
   if (!lco_gather_sources_unique(tex) ||
       tex->op != nir_texop_tg4 || !lco_gather_result_valid(tex) ||
       tex->is_sparse ||
       tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       !lco_gather_coord_source_valid(tex) ||
       nir_tex_instr_has_explicit_tg4_offsets((nir_tex_instr *)tex))
      return LCO_NATIVE_GATHER_TUPLE_INVALID;

   const int comparator =
      nir_tex_instr_src_index(tex, nir_tex_src_comparator);
   const int offset = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   const int bias = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   const int lod = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   const bool explicit_lod = lod >= 0;

   /* The gather-bias form is an implicit-LOD tg4 with a scalar bias source.
    * The minimal tuple is non-array and has no compare, offset or explicit LOD
    * operand; wider combinations need their own validation before entering
    * this table. */
   if (bias >= 0) {
      if (!tex->is_gather_implicit_lod || tex->is_array || comparator >= 0 ||
          offset >= 0 || explicit_lod ||
          !lco_gather_bias_source_zero(tex))
         return LCO_NATIVE_GATHER_TUPLE_INVALID;
      return LCO_NATIVE_GATHER_TUPLE_BIAS_COORDS;
   }
   if (tex->is_gather_implicit_lod)
      return LCO_NATIVE_GATHER_TUPLE_INVALID;
   if (explicit_lod &&
       !lco_gather_source_scalar_32(tex, nir_tex_src_lod))
      return LCO_NATIVE_GATHER_TUPLE_INVALID;

   if (tex->is_shadow) {
      /* A three-source VJ group can carry compare+x+y, but an array shadow
       * gather would additionally need the layer.  Only the five-source
       * non-array constant-offset placement is supported; dynamic and array
       * shadow offsets stay fail-closed. */
      if (tex->is_new_style_shadow || tex->is_array || comparator < 0 ||
          !lco_gather_source_scalar_32(tex, nir_tex_src_comparator))
         return LCO_NATIVE_GATHER_TUPLE_INVALID;
      if (offset >= 0) {
         if (!lco_gather_offset_source_in_range(tex, offset))
            return LCO_NATIVE_GATHER_TUPLE_INVALID;
         return explicit_lod ? LCO_NATIVE_GATHER_TUPLE_COMPARE_OFFSET_COORDS_LOD
                             : LCO_NATIVE_GATHER_TUPLE_COMPARE_OFFSET_COORDS;
      }
      if (explicit_lod)
         return LCO_NATIVE_GATHER_TUPLE_COMPARE_COORDS_LOD;
      return LCO_NATIVE_GATHER_TUPLE_COMPARE_COORDS;
   }

   if (comparator >= 0)
      return LCO_NATIVE_GATHER_TUPLE_INVALID;
   if (offset >= 0) {
      /* {offset,x,y} is the only non-shadow offset placement: the offset is
       * one value broadcast into the VGPR window.  A divergent NIR offset is a
       * different Vulkan composition and is not mapped per lane. */
      if (!lco_gather_offset_source_in_range(tex, offset) || tex->is_array)
         return LCO_NATIVE_GATHER_TUPLE_INVALID;
      return explicit_lod ? LCO_NATIVE_GATHER_TUPLE_OFFSET_COORDS_LOD
                          : LCO_NATIVE_GATHER_TUPLE_OFFSET_COORDS;
   }
   return explicit_lod ? LCO_NATIVE_GATHER_TUPLE_COORDS_LOD
                       : LCO_NATIVE_GATHER_TUPLE_COORDS;
}

/* The native Vulkan forms select the LG200 *_lz or *_l opcode family.  Both
 * have a LOD slot after the coordinate tuple; *_lz receives an explicit zero
 * and *_l receives the NIR LOD value.  The slot is part of the VGPR liveness
 * contract even though the encoded VJ field contains only the base register. */
static inline unsigned
lco_native_gather_tuple_width(const nir_tex_instr *tex)
{
   return lco_native_gather_layout(tex).width;
}

static inline bool
lco_native_gather_eligible(const nir_tex_instr *tex)
{
   /* V10-10: the native gather_lz is unusable for integer destinations.
    * The integer gather cases (rgba8i/rgba8ui, POT and NPOT) read black with
    * both dmask:0001 and dmask:1111, so the native result carries no integer
    * value at all; u-l-i-g has no [HW-observed] data for this row (it is
    * observed-mode/UNRESOLVED), hence nothing to model the integer result
    * against.  The software four-sample fallback is verified by the cube and
    * offset integer families and by the V10-10 acceptance run (4/4 Pass), so
    * integer gather always takes that path.  This is a correctness-first
    * trade: four texture fetches instead of one gather, recorded as
    * UNRESOLVED for performance until u-l-i-g establishes the integer result
    * semantics.  LOONGVK_INT_GATHER_NATIVE=1 forces the native path back for
    * diagnosis/debugging only. */
   if (tex->dest_type == nir_type_int32 ||
       tex->dest_type == nir_type_uint32) {
      const char *int_native = lco_flag_value(LCO_FLAG_INT_GATHER_NATIVE);
      if (int_native == NULL || atoi(int_native) != 1)
         return false;
   }

   if (lco_native_gather_tuple_kind(tex) ==
       LCO_NATIVE_GATHER_TUPLE_INVALID)
      return false;

   /* The native packer has no semantics for any additional NIR source. */
   for (unsigned i = 0; i < tex->num_srcs; ++i) {
      if (!lco_gather_source_type_supported(tex, tex->src[i].src_type))
         return false;
   }

   return true;
}

#endif /* LCO_GATHER_H */
