/*
 * Copyright © 2025 Red Hat
 * SPDX-License-Identifier: MIT
 */

/* LG200 represents each invocation's share of the matrix as NIR vectors.
 * Lane addressing, subgroup exchanges, descriptor access and legalization
 * are target-specific. Elementwise arithmetic shares the NIR lowering
 * used by lavapipe. */
#include "lco_nir_internal.h"
#include "lco_debug.h"
#include "lco_abi.h"
#include "lco_compiler.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"

/* Largest lane or component index supported by the software tile. */
#define LCO_CMAT_MAX_LEN 32
#define LCO_CMAT_CHUNK_LEN 8
#define LCO_CMAT_PTR_MODES_MAX_DEPTH 4

/* A and accumulator distribute columns across lanes. B distributes rows
 * across lanes so each lane contributes a contraction term to muladd. */
static unsigned
get_cmat_length(struct glsl_cmat_description desc)
{
   return desc.use == GLSL_CMAT_USE_B ? desc.cols : desc.rows;
}

static bool
lco_coopmat_description_is_representable(struct glsl_cmat_description desc)
{
   return desc.scope == SCOPE_SUBGROUP && desc.rows && desc.cols &&
          desc.rows <= LCO_CMAT_MAX_LEN &&
          desc.cols <= LCO_CMAT_MAX_LEN &&
          (get_cmat_length(desc) == LCO_CMAT_MAX_LEN ||
           nir_num_components_valid(get_cmat_length(desc))) &&
          glsl_base_type_bit_size(desc.element_type);
}

static bool
cmat_deref_desc(nir_src src, struct glsl_cmat_description *out)
{
   nir_deref_instr *deref = nir_src_as_deref(src);
   if (!deref || !glsl_type_is_cmat(deref->type))
      return false;
   *out = *glsl_get_cmat_description(deref->type);
   return true;
}

static bool
cmat_same_tile(struct glsl_cmat_description a, struct glsl_cmat_description b)
{
   return a.rows == b.rows && a.cols == b.cols &&
          (a.use == GLSL_CMAT_USE_B) == (b.use == GLSL_CMAT_USE_B);
}

static bool
cmat_muladd_shapes_match(struct glsl_cmat_description dst,
                         struct glsl_cmat_description a,
                         struct glsl_cmat_description b,
                         struct glsl_cmat_description c)
{
   return dst.use == GLSL_CMAT_USE_ACCUMULATOR &&
          a.use == GLSL_CMAT_USE_A && b.use == GLSL_CMAT_USE_B &&
          c.use == GLSL_CMAT_USE_ACCUMULATOR &&
          a.rows == c.rows && a.cols == b.rows &&
          b.cols == c.cols && c.rows == dst.rows && c.cols == dst.cols &&
          a.scope == b.scope && a.scope == c.scope && c.scope == dst.scope;
}

static bool
cmat_call_supported(nir_cmat_call_instr *call)
{
   const bool store = call->op == nir_cmat_call_op_tensor_store;
   struct glsl_cmat_description dst, src;
   if (!cmat_deref_desc(call->params[store], &dst))
      return false;
   /* The NV call lowerings consume one vector per matrix operand. */
   for (unsigned i = 0; i < call->num_params; ++i) {
      if (cmat_deref_desc(call->params[i], &src) &&
          get_cmat_length(src) > LCO_CMAT_CHUNK_LEN)
         return false;
   }

   if (store || call->op == nir_cmat_call_op_tensor_load)
      return nir_src_as_deref(call->params[!store]) &&
             (store || (cmat_deref_desc(call->params[4], &src) && cmat_same_tile(dst, src)));

   if (call->op == nir_cmat_call_op_per_element_op) {
      if (!cmat_deref_desc(call->params[3], &src) || !cmat_same_tile(dst, src))
         return false;
      for (unsigned i = 4; i < call->num_params; ++i)
         if (cmat_deref_desc(call->params[i], &src) && !cmat_same_tile(dst, src))
            return false;
      return true;
   }

   if (dst.use != GLSL_CMAT_USE_ACCUMULATOR)
      return false;
   for (unsigned i = 1; i < call->num_params; ++i)
      if (!cmat_deref_desc(call->params[i], &src) || src.use != dst.use ||
          !cmat_same_tile(dst, src))
         return false;

   if (call->op == nir_cmat_call_op_reduce_2x2)
      return !(dst.rows % 2) && !(dst.cols % 2);
   /* Single-input 2x2 still requires flexible-dimension tiling. */
   const unsigned flags = nir_cmat_call_reduce_flags(call);
   return flags && !(flags & ~(NIR_CMAT_REDUCE_ROW | NIR_CMAT_REDUCE_COLUMN));
}

static bool
lco_coopmat_impl_is_representable(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_cmat_call &&
             !cmat_call_supported(nir_instr_as_cmat_call(instr)))
            return false;
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_cmat_muladd) {
               struct glsl_cmat_description dst, a, b, c;
               const bool ok = cmat_deref_desc(intr->src[0], &dst) &&
                               cmat_deref_desc(intr->src[1], &a) &&
                               cmat_deref_desc(intr->src[2], &b) &&
                               cmat_deref_desc(intr->src[3], &c) &&
                               cmat_muladd_shapes_match(dst, a, b, c);
               if (!ok)
                  return false;
            }
            if (intr->intrinsic == nir_intrinsic_cmat_length &&
                !lco_coopmat_description_is_representable(nir_intrinsic_cmat_desc(intr)))
               return false;
            if ((intr->intrinsic == nir_intrinsic_cmat_convert ||
                 intr->intrinsic == nir_intrinsic_cmat_muladd) && nir_intrinsic_saturate(intr))
               return false;
         }
         if (instr->type != nir_instr_type_deref)
            continue;
         const nir_deref_instr *deref = nir_instr_as_deref(instr);
         const struct glsl_type *type = deref->type;
         while (glsl_type_is_array(type))
            type = glsl_get_array_element(type);
         if (!glsl_type_is_cmat(type))
            continue;
         if (!lco_coopmat_description_is_representable(
                 *glsl_get_cmat_description(type)))
            return false;
      }
   }
   return true;
}

static const struct glsl_type *
cmat_storage_type(struct glsl_cmat_description desc)
{
   const unsigned length = get_cmat_length(desc);
   const struct glsl_type *vector =
      glsl_vector_type(desc.element_type, MIN2(length, LCO_CMAT_CHUNK_LEN));
   return length > LCO_CMAT_CHUNK_LEN
          ? glsl_array_type(vector, length / LCO_CMAT_CHUNK_LEN, 0)
          : vector;
}

static const struct glsl_type *
remap_matrix_type(struct hash_table *mapping, const struct glsl_type *orig)
{
   struct hash_entry *entry = _mesa_hash_table_search(mapping, orig);

   if (entry)
      return entry->data;

   const struct glsl_type *new_type = orig;

   if (glsl_type_is_cmat(orig)) {
      struct glsl_cmat_description matrix_desc =
         *glsl_get_cmat_description(orig);

      new_type = cmat_storage_type(matrix_desc);
   } else if (glsl_type_is_array(orig)) {
      const struct glsl_type *elem_type = glsl_get_array_element(orig);
      const struct glsl_type *new_elem_type =
         remap_matrix_type(mapping, elem_type);

      if (elem_type != new_elem_type) {
         new_type = glsl_array_type(new_elem_type, glsl_get_length(orig),
                                    glsl_get_explicit_stride(orig));
      }
   }
   _mesa_hash_table_insert(mapping, orig, (void *)new_type);
   return new_type;
}

static nir_def *
load_cmat_deref(nir_builder *b, nir_deref_instr *src)
{
   struct glsl_cmat_description matrix_desc =
      *glsl_get_cmat_description(src->type);

   return nir_build_load_deref(
      b, get_cmat_length(matrix_desc),
      glsl_base_type_bit_size(matrix_desc.element_type), &src->def, 0);
}

static ALWAYS_INLINE nir_def *
load_cmat_src(nir_builder *b, nir_src src)
{
   return load_cmat_deref(b, nir_src_as_deref(src));
}

static void
store_cmat_deref(nir_builder *b, nir_deref_instr *dst, nir_def *val)
{
   ASSERTED struct glsl_cmat_description matrix_desc =
      *glsl_get_cmat_description(dst->type);

   assert(val->bit_size == glsl_base_type_bit_size(matrix_desc.element_type));
   assert(val->num_components == get_cmat_length(matrix_desc));

   nir_store_deref(b, dst, val, ~0);
}

static ALWAYS_INLINE void
store_cmat_src(nir_builder *b, nir_src dst_src, nir_def *val)
{
   store_cmat_deref(b, nir_src_as_deref(dst_src), val);
}

static nir_deref_instr *
cmat_chunk_deref(nir_builder *b, nir_src src,
                 struct glsl_cmat_description desc, unsigned chunk)
{
   nir_deref_instr *deref = nir_src_as_deref(src);
   if (get_cmat_length(desc) <= LCO_CMAT_CHUNK_LEN)
      return deref;

   /* The original deref is retyped when the reverse traversal reaches it. */
   deref = nir_build_deref_cast(b, &deref->def, deref->modes,
                               cmat_storage_type(desc), 0);
   return nir_build_deref_array_imm(b, deref, chunk);
}

static nir_def *
load_cmat_chunk(nir_builder *b, nir_src src,
                struct glsl_cmat_description desc, unsigned chunk)
{
   return nir_build_load_deref(b, MIN2(get_cmat_length(desc), LCO_CMAT_CHUNK_LEN),
                               glsl_base_type_bit_size(desc.element_type),
                               &cmat_chunk_deref(b, src, desc, chunk)->def, 0);
}

static void
store_cmat_chunk(nir_builder *b, nir_src src,
                 struct glsl_cmat_description desc, unsigned chunk, nir_def *value)
{
   nir_store_deref(b, cmat_chunk_deref(b, src, desc, chunk), value, ~0);
}

static void
load_cmat_components(nir_builder *b, nir_src src,
                     struct glsl_cmat_description desc, nir_def **components)
{
   const unsigned length = get_cmat_length(desc);
   for (unsigned first = 0; first < length; first += LCO_CMAT_CHUNK_LEN) {
      nir_def *part = load_cmat_chunk(b, src, desc, first / LCO_CMAT_CHUNK_LEN);
      for (unsigned i = 0; i < part->num_components; ++i)
         components[first + i] = nir_channel(b, part, i);
   }
}

static void
store_cmat_components(nir_builder *b, nir_src src,
                      struct glsl_cmat_description desc, nir_def **components)
{
   const unsigned length = get_cmat_length(desc);
   for (unsigned first = 0; first < length; first += LCO_CMAT_CHUNK_LEN) {
      nir_def *part = nir_vec(b, components + first,
                              MIN2(length - first, LCO_CMAT_CHUNK_LEN));
      store_cmat_chunk(b, src, desc, first / LCO_CMAT_CHUNK_LEN, part);
   }
}

static bool
lower_cmat_copy(nir_builder *b, nir_intrinsic_instr *intr)
{
   struct glsl_cmat_description desc;
   if (!cmat_deref_desc(intr->src[0], &desc))
      return false;
   for (unsigned first = 0; first < get_cmat_length(desc); first += LCO_CMAT_CHUNK_LEN) {
      const unsigned chunk = first / LCO_CMAT_CHUNK_LEN;
      nir_def *value = load_cmat_chunk(b, intr->src[1], desc, chunk);
      store_cmat_chunk(b, intr->src[0], desc, chunk, value);
   }
   nir_instr_remove(&intr->instr);
   return true;
}

static nir_def *
convert_base_type(nir_builder *b, nir_def *src, enum glsl_base_type src_type, enum glsl_base_type dst_type)
{
   if (dst_type == src_type)
      return src;

   nir_op op = nir_type_conversion_op(nir_get_nir_type_for_glsl_base_type(src_type),
                                      nir_get_nir_type_for_glsl_base_type(dst_type), nir_rounding_mode_undef);

   return nir_build_alu1(b, op, src);
}

static bool
lower_cmat_convert(nir_builder *b,
                   nir_intrinsic_instr *intr)
{
   const bool transpose = intr->intrinsic == nir_intrinsic_cmat_transpose;
   struct glsl_cmat_description dst_desc, src_desc;
   if (!cmat_deref_desc(intr->src[0], &dst_desc) ||
       !cmat_deref_desc(intr->src[1], &src_desc))
      return false;
   b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);

   enum glsl_base_type dst_element_type = dst_desc.element_type;
   enum glsl_base_type src_element_type = src_desc.element_type;

   if (!transpose) {
      const nir_cmat_signed sign = nir_intrinsic_cmat_signed_mask(intr);
      src_element_type = glsl_apply_signedness_to_base_type(src_element_type, sign & NIR_CMAT_A_SIGNED);
      dst_element_type = glsl_apply_signedness_to_base_type(dst_element_type, sign & NIR_CMAT_RESULT_SIGNED);
   }
   const bool changed_layout = (dst_desc.use == GLSL_CMAT_USE_B) !=
                               (src_desc.use == GLSL_CMAT_USE_B);
   const unsigned length = get_cmat_length(dst_desc);
   if (transpose != changed_layout) {
      nir_def *src[LCO_CMAT_MAX_LEN], *dst[LCO_CMAT_MAX_LEN];
      nir_def *lane = nir_load_subgroup_invocation(b);
      load_cmat_components(b, intr->src[1], src_desc, src);
      for (unsigned i = 0; i < length; ++i) {
         nir_def *value = nir_imm_zero(b, 1, src[0]->bit_size);
         for (unsigned j = 0; j < get_cmat_length(src_desc); ++j) {
            nir_def *element = nir_read_invocation(b, src[j], nir_imm_int(b, i));
            value = nir_bcsel(b, nir_ieq_imm(b, lane, j), element, value);
         }
         dst[i] = convert_base_type(b, value, src_element_type, dst_element_type);
      }
      store_cmat_components(b, intr->src[0], dst_desc, dst);
   } else {
      for (unsigned first = 0; first < length; first += LCO_CMAT_CHUNK_LEN) {
         const unsigned chunk = first / LCO_CMAT_CHUNK_LEN;
         nir_def *value = load_cmat_chunk(b, intr->src[1], src_desc, chunk);
         store_cmat_chunk(b, intr->src[0], dst_desc, chunk,
                          convert_base_type(b, value, src_element_type, dst_element_type));
      }
   }
   nir_instr_remove(&intr->instr);
   b->fp_math_ctrl = nir_fp_fast_math;
   return true;
}

/* Raw-pointer support: the SPIR-V frontend hands cmat_load/cmat_store a
 * pointer that is only sometimes a deref; for descriptor and workgroup storage
 * it is an address/index computed by ordinary ALU.  Classify the storage by
 * walking the producer chain looking for a deref whose mode names the space,
 * then address with the plain load/store intrinsics. */

static nir_variable_mode
coopmat_ptr_modes(nir_src src, unsigned depth)
{
   nir_deref_instr *d = nir_src_as_deref(src);
   if (d)
      return d->modes;
   if (depth == 0)
      return 0;
   nir_instr *pi = nir_def_instr(src.ssa);
   if (!pi)
      return 0;
   if (pi->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(pi);
      nir_variable_mode m = 0;
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
         m |= coopmat_ptr_modes(alu->src[i].src, depth - 1);
      return m;
   }
   if (pi->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *ii = nir_instr_as_intrinsic(pi);
      if (ii->intrinsic == nir_intrinsic_load_shared)
         return nir_var_mem_shared;
      if (ii->intrinsic == nir_intrinsic_load_ssbo)
         return nir_var_mem_ssbo;
   }
   return 0;
}

static bool
lower_cmat_load_store(nir_builder *b, nir_intrinsic_instr *intr)
{
   const bool is_load = intr->intrinsic == nir_intrinsic_cmat_load;
   if (lco_debug_enabled(LCO_DEBUG_COOPMAT)) {
      nir_instr *prod = nir_def_instr(intr->src[1].ssa);
      fprintf(stderr, "cmat_ls: %s is_load=%d", nir_intrinsic_infos[intr->intrinsic].name, is_load);
      if (prod == NULL) {
         fprintf(stderr, " producer=none%s", "\n");
      } else {
         fprintf(stderr, " producer_type=%d", (int)prod->type);
         if (prod->type == nir_instr_type_alu)
            fprintf(stderr, " alu=%s", nir_op_infos[nir_instr_as_alu(prod)->op].name);
         if (prod->type == nir_instr_type_intrinsic)
            fprintf(stderr, " intr=%s",
                    nir_intrinsic_infos[nir_instr_as_intrinsic(prod)->intrinsic].name);
         if (prod->type == nir_instr_type_deref)
            fprintf(stderr, " deref_mode=%d", (int)nir_instr_as_deref(prod)->modes);
         fprintf(stderr, "%s", "\n");
      }
   }
   if (lco_debug_enabled(LCO_DEBUG_COOPMAT)) {
      nir_deref_instr *d0 = nir_src_as_deref(intr->src[0]);
      nir_deref_instr *d1 = nir_src_as_deref(intr->src[1]);
      fprintf(stderr, "cmat_ls: %s is_load=%d src0_deref=%d src1_deref=%d",
              nir_intrinsic_infos[intr->intrinsic].name, is_load,
              d0 != NULL, d1 != NULL);
      if (d0)
         fprintf(stderr, " src0_cmat=%d", glsl_type_is_cmat(d0->type) ? 1 : 0);
      if (d1)
         fprintf(stderr, " src1_cmat=%d", glsl_type_is_cmat(d1->type) ? 1 : 0);
      fprintf(stderr, "%s", "\n");
   }
   enum glsl_matrix_layout layout = nir_intrinsic_matrix_layout(intr);
   nir_deref_instr *deref = nir_src_as_deref(intr->src[is_load]);
   nir_def *stride = intr->src[2].ssa;

   /* The description lives on the matrix side's deref.  Dereferencing a
    * non-deref or non-cmat operand faults, so refuse the intrinsic instead and
    * let selection report it. */
   struct glsl_cmat_description desc;
   if (!cmat_deref_desc(intr->src[!is_load], &desc))
      return false;

   /* SPIR-V logical SSBO and physical addresses can reach here as SSA. */
   if (deref == NULL) {
      /* Raw-pointer path: the pointer is an address (shared / physical) or a
       * descriptor index (SSBO); classify it and address per element. */
      nir_def *ptr = intr->src[is_load].ssa;
      nir_def *lane_id = nir_load_subgroup_invocation(b);
      /* The pointer representation determines the address space except for
       * scalar 32-bit pointers, which can carry an SSBO index or a shared
       * offset. A physical address can itself have been loaded from an SSBO. */
      const bool descriptor_and_offset =
         ptr->num_components == 2 && ptr->bit_size == 32;
      const bool scalar32 = ptr->num_components == 1 && ptr->bit_size == 32;
      const nir_variable_mode mode = scalar32
         ? coopmat_ptr_modes(intr->src[is_load], LCO_CMAT_PTR_MODES_MAX_DEPTH)
         : 0;
      const bool is_ssbo = descriptor_and_offset || (mode & nir_var_mem_ssbo);
      const bool is_shared = scalar32 && (!is_ssbo || (mode & nir_var_mem_shared));
      nir_def *ssbo_desc = NULL;
      nir_def *ssbo_base = NULL;
      if (descriptor_and_offset) {
         ssbo_desc = nir_channel(b, ptr, 0);
         ssbo_base = nir_channel(b, ptr, 1);
      }

      unsigned elem_bits = glsl_base_type_bit_size(desc.element_type);
      unsigned elem_B = elem_bits / 8;
      const unsigned cmat_len = get_cmat_length(desc);
      nir_def *vars[LCO_CMAT_MAX_LEN];

      /* The B matrix is addressed transposed, exactly as the deferred-deref
       * path below already does.  Without this the raw descriptor path gave B
       * a different in-register mapping than the deref path - component i of
       * lane L was B[i][L] instead of B[L][i], which the element-wise operators
       * cannot see but the matrix multiply needs. */
      if (desc.use == GLSL_CMAT_USE_B)
         layout = layout == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR
                     ? GLSL_MATRIX_LAYOUT_ROW_MAJOR
                     : GLSL_MATRIX_LAYOUT_COLUMN_MAJOR;

      if (!is_load) {
         load_cmat_components(b, intr->src[!is_load], desc, vars);
      }

      /* A lane owns an element only while it is below the matrix dimension
       * that runs across the lanes, and a component only while it is below
       * the dimension that runs across the components.  A is not transposed:
       * its lanes are the K columns and its components the M rows.  B is
       * transposed: its lanes are the K rows and its components the N
       * columns.  The accumulator follows A.
       *
       * A lane or component outside those bounds still computes an address and
       * writes there - into the matrix row's padding, or into the next row's
       * or the next matrix's data - which races with the lanes that do own the
       * location and makes the workgroup stores non-deterministic.  For B it
       * also truncates the store: the rows past the bound are never written. */
      /* The scalar SSBO selector accepts elements up to 32 bits. */
      if (!is_shared && is_ssbo && elem_bits > 32)
         return false;
      const bool b_use = desc.use == GLSL_CMAT_USE_B;
      const unsigned lane_bound = b_use ? desc.rows : desc.cols;
      nir_if *store_active = NULL;
      if (is_load)
         lane_id = nir_umin_imm(b, lane_id, lane_bound - 1);
      else
         store_active =
            nir_push_if(b, nir_ilt(b, lane_id, nir_imm_int(b, lane_bound)));

      const unsigned addr_bits = is_shared || is_ssbo ? 32 : ptr->bit_size;
      nir_def *lane_offset = nir_u2uN(b, lane_id, addr_bits);
      nir_def *address_stride = nir_u2uN(b, stride, addr_bits);
      for (unsigned i = 0; i < cmat_len; i++) {
         nir_def *col_offset = lane_offset;
         nir_def *row_offset = nir_imm_intN_t(b, i, addr_bits);
         if (layout == GLSL_MATRIX_LAYOUT_ROW_MAJOR)
            SWAP(col_offset, row_offset);
         col_offset = nir_imul(b, col_offset, address_stride);
         nir_def *byte_off = nir_imul_imm(b, nir_iadd(b, col_offset, row_offset),
                                          elem_B);
         nir_def *val = NULL;

         if (is_shared) {
            nir_def *soff = nir_iadd(b, ptr, byte_off);
            if (is_load)
               val = nir_load_shared(b, 1, elem_bits, soff,
                                     .base = 0, .align_mul = elem_B);
            else
               nir_store_shared(b, vars[i], soff,
                                .base = 0, .align_mul = elem_B);
         } else if (is_ssbo) {
            nir_def *desc = ssbo_desc ? ssbo_desc : ptr;
            nir_def *off = ssbo_base ? nir_iadd(b, ssbo_base, byte_off) : byte_off;
            if (is_load)
               val = nir_load_ssbo(b, 1, elem_bits, desc, off, .align_mul = elem_B);
            else
               nir_store_ssbo(b, vars[i], desc, off, .align_mul = elem_B);
         } else {
            /* Physical storage buffer / global: the pointer is an address. */
            nir_def *addr = nir_iadd(b, ptr, byte_off);
            if (is_load)
               val = nir_load_global(b, 1, elem_bits, addr,
                                     .align_mul = elem_B);
            else
               nir_store_global(b, vars[i], addr, .align_mul = elem_B);
         }
         if (is_load)
            vars[i] = val;
      }

      if (store_active)
         nir_pop_if(b, store_active);

      if (is_load)
         store_cmat_components(b, intr->src[0], desc, vars);
      nir_instr_remove(&intr->instr);
      return true;
   }

   nir_def *lane_id = nir_load_subgroup_invocation(b);
   unsigned type_size_B = glsl_base_type_bit_size(desc.element_type) / 8;
   const uint32_t ptr_stride = glsl_get_bit_size(deref->type) / 8 * glsl_get_vector_elements(deref->type);
   deref = nir_build_deref_cast(b, &deref->def, deref->modes, deref->type, ptr_stride);
   /* store B matrix transposed */
   if (desc.use == GLSL_CMAT_USE_B)
      layout =
         layout == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR ? GLSL_MATRIX_LAYOUT_ROW_MAJOR : GLSL_MATRIX_LAYOUT_COLUMN_MAJOR;

   unsigned idx_bits = deref->def.bit_size;
   const unsigned cmat_len = get_cmat_length(desc);
   nir_def *vars[LCO_CMAT_MAX_LEN];

   if (!is_load)
      load_cmat_components(b, intr->src[!is_load], desc, vars);

   /* Same lane and component masking as the raw-pointer store path: for B
    * the lanes are the K rows and the components the N columns. */
   const bool b_use = desc.use == GLSL_CMAT_USE_B;
   const unsigned lane_bound = b_use ? desc.rows : desc.cols;
   nir_if *store_active = NULL;
   if (is_load)
      lane_id = nir_umin_imm(b, lane_id, lane_bound - 1);
   else
      store_active =
         nir_push_if(b, nir_ilt(b, lane_id, nir_imm_int(b, lane_bound)));

   nir_def *lane_offset = nir_u2uN(b, lane_id, idx_bits);
   nir_def *address_stride = nir_u2uN(b, stride, idx_bits);
   for (unsigned i = 0; i < cmat_len; i++) {
      nir_def *col_offset = lane_offset;
      nir_def *row_offset = nir_imm_intN_t(b, i, idx_bits);

      if (layout == GLSL_MATRIX_LAYOUT_ROW_MAJOR) {
         SWAP(col_offset, row_offset);
      }

      col_offset = nir_imul(b, col_offset, address_stride);

      nir_deref_instr *iter_deref = nir_build_deref_ptr_as_array(b, deref, col_offset);

      iter_deref = nir_build_deref_cast(b, &iter_deref->def,
                                        deref->modes,
                                        glsl_scalar_type(desc.element_type),
                                        type_size_B);
      iter_deref = nir_build_deref_ptr_as_array(b, iter_deref, row_offset);

      if (is_load) {
         vars[i] = nir_load_deref(b, iter_deref);
      } else {
         nir_store_deref(b, iter_deref, vars[i], ~0);
      }
   }

   if (store_active)
      nir_pop_if(b, store_active);

   if (is_load)
      store_cmat_components(b, intr->src[0], desc, vars);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_cmat_construct(nir_builder *b,
                     nir_intrinsic_instr *intr)
{
   struct glsl_cmat_description desc;
   if (!cmat_deref_desc(intr->src[0], &desc))
      return false;
   nir_def *elem = intr->src[1].ssa;

   const unsigned length = get_cmat_length(desc);
   nir_def *value = nir_replicate(b, elem, MIN2(length, LCO_CMAT_CHUNK_LEN));
   for (unsigned first = 0; first < length; first += LCO_CMAT_CHUNK_LEN)
      store_cmat_chunk(b, intr->src[0], desc, first / LCO_CMAT_CHUNK_LEN, value);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_cmat_extract(nir_builder *b,
                     nir_intrinsic_instr *intr)
{
   struct glsl_cmat_description desc;
   if (!cmat_deref_desc(intr->src[0], &desc))
      return false;
   nir_def *index = intr->src[1].ssa;
   const unsigned length = get_cmat_length(desc);
   nir_def *channel = length > LCO_CMAT_CHUNK_LEN
                     ? nir_iand_imm(b, index, LCO_CMAT_CHUNK_LEN - 1) : index;
   nir_def *elem = nir_vector_extract(b, load_cmat_chunk(b, intr->src[0], desc, 0), channel);
   for (unsigned first = LCO_CMAT_CHUNK_LEN; first < length; first += LCO_CMAT_CHUNK_LEN) {
      nir_def *part = load_cmat_chunk(b, intr->src[0], desc, first / LCO_CMAT_CHUNK_LEN);
      elem = nir_bcsel(b, nir_uge_imm(b, index, first),
                        nir_vector_extract(b, part, channel), elem);
   }
   nir_def_replace(&intr->def, elem);
   return true;
}

static bool
lower_cmat_insert(nir_builder *b,
                  nir_intrinsic_instr *intr)
{
   struct glsl_cmat_description desc;
   if (!cmat_deref_desc(intr->src[2], &desc))
      return false;
   nir_def *elem = intr->src[1].ssa;
   nir_def *index = intr->src[3].ssa;
   const unsigned length = get_cmat_length(desc);
   for (unsigned first = 0; first < length; first += LCO_CMAT_CHUNK_LEN) {
      const unsigned chunk = first / LCO_CMAT_CHUNK_LEN;
      nir_def *value = load_cmat_chunk(b, intr->src[2], desc, chunk);
      nir_def *channel = nir_iadd_imm(b, index, -(int)first);
      nir_def *result = nir_vector_insert(b, value, elem, channel);
      if (length > LCO_CMAT_CHUNK_LEN)
         result = nir_bcsel(b, nir_ult_imm(b, channel, LCO_CMAT_CHUNK_LEN),
                            result, value);
      store_cmat_chunk(b, intr->src[0], desc, chunk, result);
   }

   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_cmat_length(nir_builder *b,
                  nir_intrinsic_instr *intr)
{
   const struct glsl_cmat_description desc = nir_intrinsic_cmat_desc(intr);
   if (!lco_coopmat_description_is_representable(desc))
      return false;
   nir_def_replace(&intr->def, nir_imm_int(b, get_cmat_length(desc)));
   return true;
}

static bool
lower_cmat_alu(nir_builder *b, nir_intrinsic_instr *intr)
{
   struct glsl_cmat_description dst, src, right = {0};
   if (!cmat_deref_desc(intr->src[0], &dst) ||
       !cmat_deref_desc(intr->src[1], &src))
      return false;
   const bool binary = intr->intrinsic == nir_intrinsic_cmat_binary_op;
   if (binary && !cmat_deref_desc(intr->src[2], &right))
      return false;

   const nir_fp_math_control saved = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
   const nir_op op = nir_intrinsic_alu_op(intr);
   for (unsigned first = 0; first < get_cmat_length(dst); first += LCO_CMAT_CHUNK_LEN) {
      const unsigned chunk = first / LCO_CMAT_CHUNK_LEN;
      nir_def *left = load_cmat_chunk(b, intr->src[1], src, chunk);
      nir_def *value;
      if (binary)
         value = nir_build_alu2(b, op, left, load_cmat_chunk(b, intr->src[2], right, chunk));
      else if (intr->intrinsic == nir_intrinsic_cmat_scalar_op)
         value = nir_build_alu2(b, op, left, intr->src[2].ssa);
      else
         value = nir_build_alu1(b, op, left);
      store_cmat_chunk(b, intr->src[0], dst, chunk, value);
   }
   nir_instr_remove(&intr->instr);
   b->fp_math_ctrl = saved;
   return true;
}

/* The logical tile stores eight rows (columns for B) at each K lane.
 * Transpose the bytes into the native lane's one word: row = lane / 4,
 * first K = (lane % 4) * 4. Pack four rows before exchanging lanes. */
static nir_def *
pack_mma_8816_input(nir_builder *b, nir_def *tile, nir_def *lane)
{
   nir_def *rows[2];
   for (unsigned group = 0; group < 2; group++) {
      rows[group] = nir_u2u32(b, nir_channel(b, tile, 4 * group));
      for (unsigned i = 1; i < 4; i++) {
         nir_def *value = nir_u2u32(b, nir_channel(b, tile, 4 * group + i));
         rows[group] = nir_ior(b, rows[group], nir_ishl_imm(b, value, 8 * i));
      }
   }

   /* Put the second row group in the upper half-wave once, so every
    * subsequent byte exchange reads from a single packed word per lane. */
   nir_def *upper_half = nir_test_mask(b, lane, 16);
   nir_def *lane_rows = nir_bcsel(b, upper_half,
                                  nir_shuffle(b, rows[1], nir_iand_imm(b, lane, 15)),
                                  rows[0]);
   nir_def *packed = nir_imm_int(b, 0);
   nir_def *first_k = nir_ishl_imm(b, nir_iand_imm(b, lane, 3), 2);
   first_k = nir_ior(b, first_k, nir_iand_imm(b, lane, 16));
   nir_def *shift = nir_iand_imm(b, nir_ishl_imm(b, lane, 1), 24);
   for (unsigned byte = 0; byte < 4; byte++) {
      nir_def *k = nir_ior_imm(b, first_k, byte);
      nir_def *word = nir_shuffle(b, lane_rows, k);
      nir_def *value = nir_iand_imm(b, nir_ushr(b, word, shift), 0xff);
      packed = nir_ior(b, packed, nir_ishl_imm(b, value, 8 * byte));
   }
   return packed;
}

static nir_def *
native_mma_8816(nir_builder *b, nir_def *a, nir_def *bt, nir_def *c, nir_cmat_signed flags)
{
   nir_def *lane = nir_load_subgroup_invocation(b);
   /* The sixteen byte products fit in int32_t. Starting the native dot at
    * zero keeps it in range even when adding C would overflow, as observed
    * on LG200. Add C in logical layout with SPIR-V's wrapping arithmetic. */
   nir_def *pair = nir_mma_8816_loonggpu(b, pack_mma_8816_input(b, a, lane),
                                         pack_mma_8816_input(b, bt, lane),
                                         nir_imm_zero(b, 2, 32), .cmat_signed_mask = flags);
   nir_def *result[8];
   nir_def *slot = nir_ushr_imm(b, nir_iand_imm(b, lane, 7), 1);
   for (unsigned i = 0; i < 8; i++) {
      nir_def *owner = nir_ior_imm(b, slot, 4 * i);
      result[i] = nir_bcsel(b, nir_test_mask(b, lane, 1),
                            nir_shuffle(b, nir_channel(b, pair, 1), owner),
                            nir_shuffle(b, nir_channel(b, pair, 0), owner));
   }
   return nir_iadd(b, nir_vec(b, result, 8), c);
}

static nir_def *
pack_mma_323216_input(nir_builder *b, nir_def **tile, nir_def *lane)
{
   nir_def *words[4];
   for (unsigned r = 0; r < 4; ++r)
      words[r] = pack_mma_8816_input(b, nir_vec(b, tile + 8 * r, 8), lane);
   return nir_vec(b, words, 4);
}

static void
native_mma_323216(nir_builder *b, nir_def **a, nir_def **bt,
                   nir_def **c, nir_def **d, nir_cmat_signed flags)
{
   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *packed_a = pack_mma_323216_input(b, a, lane);
   nir_def *packed_b = pack_mma_323216_input(b, bt, lane);
   nir_def *handle = nir_mma_323216_loonggpu(b, packed_a, packed_b,
                                            .cmat_signed_mask = flags);
   nir_def *words[32];
   for (unsigned r = 0; r < 32; ++r)
      words[r] = nir_mma_323216_result_loonggpu(b, handle, .base = r);

   /* The native tuple contains four groups of eight rows. Within each
    * group, each pair of words covers eight columns. The high lane bits
    * select the row and the low lane bits select the column pair. */
   nir_def *pair = nir_iand_imm(b, nir_ushr_imm(b, lane, 1), 3);
   nir_def *odd = nir_test_mask(b, lane, 1);
   nir_def *column_group[3];
   for (unsigned g = 1; g < 4; ++g)
      column_group[g - 1] = nir_uge_imm(b, lane, 8 * g);
   for (unsigned row = 0; row < 32; ++row) {
      nir_def *owner = nir_ior_imm(b, pair, 4 * (row % 8));
      nir_def *value = NULL;
      for (unsigned g = 0; g < 4; ++g) {
         const unsigned word = 8 * (row / 8) + 2 * g;
         nir_def *even_value = nir_shuffle(b, words[word], owner);
         nir_def *odd_value = nir_shuffle(b, words[word + 1], owner);
         nir_def *col = nir_bcsel(b, odd, odd_value, even_value);
         value = g == 0 ? col : nir_bcsel(b, column_group[g - 1], col, value);
      }
      d[row] = nir_iadd(b, value, c[row]);
   }
}

static bool
lower_cmat_muladd(nir_builder *b,
                  nir_intrinsic_instr *intr)
{
   struct glsl_cmat_description dst_desc, a_desc, b_desc, c_desc;
   if (!cmat_deref_desc(intr->src[0], &dst_desc) ||
       !cmat_deref_desc(intr->src[1], &a_desc) ||
       !cmat_deref_desc(intr->src[2], &b_desc) ||
       !cmat_deref_desc(intr->src[3], &c_desc))
      return false;
   const unsigned a_length = get_cmat_length(a_desc);
   const unsigned b_length = get_cmat_length(b_desc);
   const unsigned c_length = get_cmat_length(c_desc);
   /* The contraction is spread across the lanes: lane index is A's column (K)
    * and B's row (K).  A reduction sums over the WHOLE wave, so the lanes at or
    * above K - which hold elements loaded from past the matrix - must be forced
    * to zero or every output element accumulates garbage. */
   const unsigned k_lanes = a_desc.cols;
   nir_def *a_comps[LCO_CMAT_MAX_LEN];
   nir_def *b_comps[LCO_CMAT_MAX_LEN];
   nir_def *c_comps[LCO_CMAT_MAX_LEN];
   nir_def *d_comps[LCO_CMAT_MAX_LEN];
   const nir_cmat_signed cmat_signed_mask = nir_intrinsic_cmat_signed_mask(intr);

   /* The A and B operands carry their OWN signedness flags.  Using the
    * accumulator's type for them sign-extends an unsigned int8 operand.  Test
    * the flags directly rather than the glsl_base_type:
    * glsl_apply_signedness_to_base_type() returns INT8/UINT8 for the narrow
    * operands, which never equals GLSL_TYPE_INT, so a type comparison silently
    * zero-extends everything. */
   const bool a_signed = (cmat_signed_mask & NIR_CMAT_A_SIGNED) != 0;
   const bool b_signed = (cmat_signed_mask & NIR_CMAT_B_SIGNED) != 0;

   const uint16_t *wg = b->shader->info.workgroup_size;
   const unsigned invocations = (unsigned)wg[0] * wg[1] * wg[2];
   const bool native = b->shader->info.stage == MESA_SHADER_COMPUTE &&
                       !b->shader->info.workgroup_size_variable && invocations &&
                       invocations % LCO_ABI_WAVE_SIZE == 0 && k_lanes == 16 &&
                       glsl_base_type_is_integer(a_desc.element_type) &&
                       glsl_base_type_bit_size(a_desc.element_type) == 8 &&
                       glsl_base_type_is_integer(b_desc.element_type) &&
                       glsl_base_type_bit_size(b_desc.element_type) == 8 &&
                       glsl_base_type_is_integer(c_desc.element_type) &&
                       glsl_base_type_bit_size(c_desc.element_type) == 32;
   if (native && a_length == 8 && b_length == 8 && a_signed == b_signed) {
      nir_def *cmat_a = load_cmat_src(b, intr->src[1]);
      nir_def *cmat_b = load_cmat_src(b, intr->src[2]);
      nir_def *cmat_c = load_cmat_src(b, intr->src[3]);
      store_cmat_src(b, intr->src[0], native_mma_8816(b, cmat_a, cmat_b, cmat_c, cmat_signed_mask));
      nir_instr_remove(&intr->instr);
      return true;
   }

   load_cmat_components(b, intr->src[1], a_desc, a_comps);
   load_cmat_components(b, intr->src[2], b_desc, b_comps);
   load_cmat_components(b, intr->src[3], c_desc, c_comps);
   if (native && a_length == 32 && b_length == 32) {
      native_mma_323216(b, a_comps, b_comps, c_comps, d_comps, cmat_signed_mask);
      store_cmat_components(b, intr->src[0], dst_desc, d_comps);
      nir_instr_remove(&intr->instr);
      return true;
   }

   nir_def *lane_id = nir_load_subgroup_invocation(b);
   /* Zero the lanes at or above K, which hold elements loaded from past the
    * matrix; see the k_lanes note above. */
   nir_def *contracting =
      nir_ilt(b, lane_id, nir_imm_int(b, k_lanes));
   const bool integer_accum = glsl_base_type_is_integer(c_desc.element_type);
   int accum_bit_size = glsl_base_type_bit_size(c_desc.element_type);
   nir_def *lane_pred[LCO_CMAT_MAX_LEN];

   /* The widening into the accumulator and the zeroing of the lanes at or
    * above K depend on one row of A or one column of B alone, and the lane == j
    * predicate on one column alone.  Hoisting them out of the output-element
    * loop keeps the MMA below the 16-bit Shader Info code_size field, which the
    * redundant per-element form overflows. */
   for (unsigned i = 0; i < a_length; i++) {
      nir_def *a_i = a_comps[i];
      if (integer_accum)
         a_i = a_signed ? nir_i2iN(b, a_i, accum_bit_size)
                        : nir_u2uN(b, a_i, accum_bit_size);
      else
         a_i = nir_f2fN(b, a_i, accum_bit_size);
      a_comps[i] = nir_bcsel(b, contracting, a_i,
                             nir_imm_zero(b, 1, accum_bit_size));
   }

   for (unsigned j = 0; j < b_length; j++) {
      nir_def *b_j = b_comps[j]; /* B is stored transposed */
      if (integer_accum)
         b_j = b_signed ? nir_i2iN(b, b_j, accum_bit_size)
                        : nir_u2uN(b, b_j, accum_bit_size);
      else
         b_j = nir_f2fN(b, b_j, accum_bit_size);
      b_comps[j] = nir_bcsel(b, contracting, b_j,
                             nir_imm_zero(b, 1, accum_bit_size));
   }

   for (unsigned j = 0; j < b_length; j++)
      lane_pred[j] = nir_ieq_imm(b, lane_id, j);

   for (unsigned i = 0; i < c_length; i++) {
      nir_def *ref = nir_imm_zero(b, 1, accum_bit_size);
      for (unsigned j = 0; j < b_length; j++) {
         nir_def *outer_else_val = ref;
         nir_def *val = integer_accum ? nir_imul(b, a_comps[i], b_comps[j])
                                      : nir_fmul(b, a_comps[i], b_comps[j]);
         /* The contraction spans k_lanes lanes, not the whole wave: the lanes
          * at or above K were zeroed above.  A full-wave reduction costs five
          * butterfly steps where log2(K) suffice, and with one reduction per
          * output element that difference decides whether the shader fits the
          * 16-bit Shader Info code_size field. */
         ref = val;
         for (unsigned step = 1; step < k_lanes; step <<= 1) {
            nir_def *other =
               nir_shuffle(b, ref,
                           nir_ixor(b, lane_id, nir_imm_int(b, step)));
            ref = integer_accum ? nir_iadd(b, ref, other)
                                : nir_fadd(b, ref, other);
         }
         /* Columns outside the first reduction group need its sum too. */
         if (j >= util_next_power_of_two(k_lanes))
            ref = nir_read_invocation(b, ref, nir_imm_int(b, 0));
         ref = nir_bcsel(b, lane_pred[j], ref, outer_else_val);
      }

      if (integer_accum)
         ref = nir_iadd(b, ref, c_comps[i]);
      else
         ref = nir_fadd(b, ref, c_comps[i]);
      d_comps[i] = ref;
   }
   store_cmat_components(b, intr->src[0], dst_desc, d_comps);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_cmat_bitcast(nir_builder *b, nir_intrinsic_instr *intr)
{
   struct glsl_cmat_description dst_desc, src_desc;
   if (!cmat_deref_desc(intr->src[0], &dst_desc) ||
       !cmat_deref_desc(intr->src[1], &src_desc))
      return false;
   for (unsigned first = 0; first < get_cmat_length(dst_desc); first += LCO_CMAT_CHUNK_LEN) {
      const unsigned chunk = first / LCO_CMAT_CHUNK_LEN;
      nir_def *value = load_cmat_chunk(b, intr->src[1], src_desc, chunk);
      store_cmat_chunk(b, intr->src[0], dst_desc, chunk, value);
   }
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_cmat_reduce_finish_call(nir_builder *b, nir_cmat_call_instr *call)
{
   nir_deref_instr *dst_deref = nir_src_as_deref(call->params[0]);
   nir_deref_instr *src0_deref = nir_src_as_deref(call->params[1]);
   if (!src0_deref || !glsl_type_is_cmat(src0_deref->type))
      return false;
   struct glsl_cmat_description src_desc =
      *glsl_get_cmat_description(src0_deref->type);
   nir_function *fnptr = call->callee;
   nir_cmat_reduce reduce = nir_cmat_call_reduce_flags(call);
   nir_def *src0 = load_cmat_src(b, call->params[1]);
   nir_def *src1 = load_cmat_src(b, call->params[2]);

   assert(src_desc.use == GLSL_CMAT_USE_ACCUMULATOR);

   nir_def *comps[NIR_MAX_VEC_COMPONENTS] = {0};
   const unsigned cmat_len = get_cmat_length(src_desc);

   if (reduce & NIR_CMAT_REDUCE_COLUMN) {
      nir_variable *col_tmp = nir_local_variable_create(b->impl, glsl_get_bare_type(fnptr->params[0].type), "col_tmp");
      /* All of the rows contains the same data, so just reduce both first rows. */
      nir_def *row_accum0 = nir_channel(b, src0, 0);
      nir_def *row_accum1 = nir_channel(b, src1, 0);

      nir_deref_instr *col_tmp_deref = nir_build_deref_var(b, col_tmp);

      nir_call(b, fnptr, &col_tmp_deref->def, row_accum0, row_accum1);

      nir_def *first_col = nir_load_deref(b, col_tmp_deref);

      for (unsigned i = 0; i < cmat_len; i++)
         comps[i] = first_col;
   } else if (reduce & NIR_CMAT_REDUCE_ROW) {
      for (unsigned i = 0; i < cmat_len; ++i) {
         nir_def *row0_accum = nir_channel(b, src0, i);
         nir_def *row1_accum = nir_channel(b, src1, i);

         nir_variable *row_tmp = nir_local_variable_create(b->impl, glsl_get_bare_type(fnptr->params[0].type), "row_tmp");
         nir_deref_instr *row_tmp_deref = nir_build_deref_var(b, row_tmp);

         nir_call(b, fnptr, &row_tmp_deref->def, row0_accum, row1_accum);

         nir_def *row = nir_load_deref(b, row_tmp_deref);
         comps[i] = row;
      }
   }
   nir_def *mat = nir_vec(b, comps, cmat_len);
   nir_store_deref(b, dst_deref, mat, nir_component_mask(mat->num_components));
   nir_instr_remove(&call->instr);
   return true;
}

static bool
lower_cmat_reduce_call(nir_builder *b, nir_cmat_call_instr *call)
{
   nir_deref_instr *dst_deref = nir_src_as_deref(call->params[0]);
   nir_deref_instr *src_deref = nir_src_as_deref(call->params[1]);
   if (!src_deref || !glsl_type_is_cmat(src_deref->type))
      return false;
   struct glsl_cmat_description src_desc =
      *glsl_get_cmat_description(src_deref->type);
   nir_cmat_reduce reduce = nir_cmat_call_reduce_flags(call);
   nir_def *src = load_cmat_src(b, call->params[1]);
   nir_function *fnptr = call->callee;
   nir_def *lane_id = nir_load_subgroup_invocation(b);

   assert(src_desc.use == GLSL_CMAT_USE_ACCUMULATOR);

   const unsigned cmat_len = get_cmat_length(src_desc);
   nir_def *comps[NIR_MAX_VEC_COMPONENTS] = {0};
   for (unsigned i = 0; i < cmat_len; ++i) {
      comps[i] = nir_channel(b, src, i);
   }

   if (reduce & NIR_CMAT_REDUCE_COLUMN) {
      nir_variable *col_tmp = nir_local_variable_create(b->impl, glsl_get_bare_type(fnptr->params[0].type), "col_tmp");

      nir_deref_instr *col_tmp_deref = nir_build_deref_var(b, col_tmp);
      nir_store_deref(b, col_tmp_deref, comps[0], 1);

      for (unsigned i = 1; i < cmat_len; i++) {
         nir_def *col_accum_val = nir_load_deref(b, col_tmp_deref);
         nir_call(b, fnptr, &col_tmp_deref->def, col_accum_val, comps[i]);
      }

      for (unsigned i = 0; i < cmat_len; i++)
         comps[i] = nir_load_deref(b, col_tmp_deref);
   }

   if (reduce & NIR_CMAT_REDUCE_ROW) {
      for (unsigned i = 0; i < cmat_len; ++i) {
         nir_def *row_accum = comps[i];
         nir_variable *row_tmp = nir_local_variable_create(b->impl, glsl_get_bare_type(fnptr->params[0].type), "row_tmp");
         nir_deref_instr *row_tmp_deref = nir_build_deref_var(b, row_tmp);
         nir_store_deref(b, row_tmp_deref, row_accum, 1);

         for (unsigned step = 1; step < src_desc.cols; step *= 2) {
            nir_def *partial = nir_load_deref(b, row_tmp_deref);
            nir_def *lane = nir_iadd_imm(b, lane_id, step);
            nir_def *other = nir_shuffle(b, partial, lane);
            nir_call(b, fnptr, &row_tmp_deref->def, partial, other);
            nir_def *combined = nir_bcsel(b, nir_ult_imm(b, lane, src_desc.cols),
                                          nir_load_deref(b, row_tmp_deref), partial);
            nir_store_deref(b, row_tmp_deref, combined, 1);
         }
         comps[i] = nir_read_invocation(b, nir_load_deref(b, row_tmp_deref), nir_imm_int(b, 0));
      }
   }

   /* this should be lowered earlier */
   assert(!(reduce & NIR_CMAT_REDUCE_2X2));
   nir_def *mat = nir_vec(b, comps, cmat_len);
   nir_store_deref(b, dst_deref, mat, nir_component_mask(mat->num_components));
   nir_instr_remove(&call->instr);
   return true;
}

static bool
lower_cmat_reduce_2x2_call(nir_builder *b, nir_cmat_call_instr *call)
{
   nir_deref_instr *dst_deref = nir_src_as_deref(call->params[0]);
   nir_deref_instr *src_deref = nir_src_as_deref(call->params[1]);
   if (!src_deref || !glsl_type_is_cmat(src_deref->type))
      return false;
   struct glsl_cmat_description src_desc =
      *glsl_get_cmat_description(src_deref->type);
   nir_function *fnptr = call->callee;
   nir_def *lane_id = nir_load_subgroup_invocation(b);
   assert(src_desc.use == GLSL_CMAT_USE_ACCUMULATOR);

   const unsigned half_rows = src_desc.rows / 2;
   const unsigned half_cols = src_desc.cols / 2;
   nir_def *left = nir_ult_imm(b, lane_id, half_cols);
   nir_def *src_col = nir_imul_imm(b, nir_umod_imm(b, lane_id, half_cols), 2);
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   nir_def *tile[4];
   for (unsigned m = 0; m < 4; ++m)
      tile[m] = load_cmat_src(b, call->params[m + 1]);

   nir_variable *tmp = nir_local_variable_create(b->impl, glsl_get_bare_type(fnptr->params[0].type), "quad");
   nir_deref_instr *out = nir_build_deref_var(b, tmp);
   for (unsigned row = 0; row < src_desc.rows; ++row) {
      const unsigned top = row < half_rows ? 0 : 2;
      const unsigned first = (row % half_rows) * 2;
      nir_def *pair[2];
      for (unsigned i = 0; i < 2; ++i) {
         nir_def *t = tile[top + i];
         nir_call(b, fnptr, &out->def, nir_channel(b, t, first), nir_channel(b, t, first + 1));
         nir_def *column = nir_load_deref(b, out);
         nir_call(b, fnptr, &out->def, nir_shuffle(b, column, src_col),
                  nir_shuffle(b, column, nir_iadd_imm(b, src_col, 1)));
         pair[i] = nir_load_deref(b, out);
      }
      comps[row] = nir_bcsel(b, left, pair[0], pair[1]);
   }
   store_cmat_deref(b, dst_deref, nir_vec(b, comps, src_desc.rows));
   nir_instr_remove(&call->instr);
   return true;
}

static bool
lower_cmat_per_element_op_call(nir_builder *b, nir_cmat_call_instr *call)
{
   nir_deref_instr *dst_deref = nir_src_as_deref(call->params[0]);
   struct glsl_cmat_description desc, src_desc;
   if (!cmat_deref_desc(call->params[0], &desc) ||
       !cmat_deref_desc(call->params[3], &src_desc))
      return false;
   const unsigned length = get_cmat_length(desc);
   nir_def *src = load_cmat_src(b, call->params[3]);
   nir_function *fnptr = call->callee;
   nir_def *lane_id = nir_load_subgroup_invocation(b);

   nir_variable *elem_tmp = nir_local_variable_create(b->impl, glsl_get_cmat_element(dst_deref->type), "elemtmp");
   nir_deref_instr *elem_deref = nir_build_deref_var(b, elem_tmp);

   nir_def *comps[NIR_MAX_VEC_COMPONENTS];

   const unsigned lanes = desc.use == GLSL_CMAT_USE_B ? desc.rows : desc.cols;
   nir_if *active = nir_push_if(b, nir_ult_imm(b, lane_id, lanes));
   for (unsigned i = 0; i < length; i++) {
      nir_def *src_elem = nir_channel(b, src, i);
      nir_call_instr *new_call = nir_call_instr_create(b->shader, fnptr);

      nir_def *row_val = nir_imm_int(b, i);
      nir_def *col_val = lane_id;

      if (desc.use == GLSL_CMAT_USE_B)
         SWAP(col_val, row_val);

      row_val = nir_iadd(b, call->params[1].ssa, row_val);
      col_val = nir_iadd(b, call->params[2].ssa, col_val);

      new_call->params[0] = nir_src_for_ssa(&elem_deref->def);
      new_call->params[1] = nir_src_for_ssa(row_val);
      new_call->params[2] = nir_src_for_ssa(col_val);
      new_call->params[3] = nir_src_for_ssa(src_elem);

      for (unsigned p = 4; p < call->num_params; p++) {
         nir_deref_instr *deref = nir_src_as_deref(call->params[p]);
         nir_def *def = call->params[p].ssa;
         if (deref && glsl_type_is_cmat(deref->type))
            def = nir_channel(b, load_cmat_deref(b, deref), i);
         new_call->params[p] = nir_src_for_ssa(def);
      }
      nir_builder_instr_insert(b, &new_call->instr);
      comps[i] = nir_build_load_deref(b, 1, glsl_base_type_bit_size(desc.element_type), &elem_deref->def, 0);
   }

   nir_def *mat = nir_vec(b, comps, length);
   nir_store_deref(b, dst_deref, mat, nir_component_mask(mat->num_components));

   nir_pop_if(b, active);
   nir_instr_remove(&call->instr);
   return true;
}

static bool
lower_cmat_tensor_load_store(nir_builder *b, nir_cmat_call_instr *call)
{
   bool is_load = call->op != nir_cmat_call_op_tensor_store;
   nir_deref_instr *cmat_deref = nir_src_as_deref(call->params[!is_load]);
   struct glsl_cmat_description desc;
   if (!cmat_deref_desc(call->params[!is_load], &desc))
      return false;

   nir_deref_instr *deref = nir_src_as_deref(call->params[is_load]);

   nir_def *local_idx = nir_load_subgroup_invocation(b);
   const unsigned length = get_cmat_length(desc);
   const unsigned lanes = desc.use == GLSL_CMAT_USE_B ? desc.rows : desc.cols;
   nir_if *active = nir_push_if(b, nir_ult_imm(b, local_idx, lanes));
   nir_def *vars[NIR_MAX_VEC_COMPONENTS];
   nir_def *clips[NIR_MAX_VEC_COMPONENTS];
   if (is_load) {
      nir_def *clip_src = load_cmat_src(b, call->params[4]);
      for (unsigned i = 0; i < length; ++i)
         clips[i] = nir_channel(b, clip_src, i);
   } else {
      nir_def *src = load_cmat_src(b, call->params[!is_load]);
      for (unsigned i = 0; i < length; ++i)
         vars[i] = nir_channel(b, src, i);
   }

   struct nir_calc_tensor_info info = {0};
   nir_calc_tensor_derefs_init(b, &info, call);

   if (info.decode_fnptr) {
      if (nir_deref_mode_is_one_of(deref, nir_var_mem_ssbo)) {
         nir_def *def = nir_load_ssbo_address(b, 1, 64, nir_trim_vector(b, &deref->def, 2),
                                              nir_channel(b, &deref->def, 2));
         deref = nir_build_deref_cast(b, def, nir_var_mem_global, deref->type, glsl_base_type_bit_size(desc.element_type) / 8);
      }
   }
   for (unsigned i = 0; i < length; ++i) {
      nir_deref_instr *iter_deref = deref;
      nir_def *col_offset = local_idx;
      nir_def *row_offset = nir_imm_int(b, i);

      if (desc.use == GLSL_CMAT_USE_B) {
         SWAP(row_offset, col_offset);
      }

      nir_def *idx = nir_calc_tensor_derefs(b, &info, row_offset, col_offset, &iter_deref);
      if (!info.decode_fnptr) {
         if (is_load) {
            if (info.clamp_value) {
               vars[i] = nir_bcsel(b, info.do_clamp,
                                   nir_u2uN(b, info.clamp_value, glsl_base_type_bit_size(desc.element_type)),
                                   nir_load_deref(b, iter_deref));
            } else {
               vars[i] = nir_load_deref(b, iter_deref);
            }
         } else {
            nir_if *store_if_inner = nir_push_if(b, nir_inot(b, info.do_clamp));
            nir_store_deref(b, iter_deref, vars[i], 1);
            nir_pop_if(b, store_if_inner);
         }
      } else {
         vars[i] = idx;
      }

      if (info.clipped_if) {
         nir_push_else(b, info.clipped_if);
         nir_pop_if(b, info.clipped_if);
         if (is_load)
            vars[i] = nir_if_phi(b, vars[i], clips[i]);
      }

   }

   if (is_load) {
      nir_def *mat = nir_vec(b, vars, length);
      nir_store_deref(b, cmat_deref, mat, nir_component_mask(mat->num_components));
   }

   nir_pop_if(b, active);
   nir_instr_remove(&call->instr);
   return true;
}

static bool
lower_impl(nir_function_impl *impl,
           struct hash_table *type_mapping)
{
   bool progress = false;
   /* Remap all cmat temp var to array of scalars */
   nir_foreach_function_temp_variable(var, impl) {
      const struct glsl_type *new_type =
         remap_matrix_type(type_mapping, var->type);
      if (new_type != var->type) {
         var->type = new_type;
         progress = true;
      }
   }

   /* Iterate in reverse order so the lowering still sees the matrix types on
    * the derefs before they are remapped. */
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block_reverse_safe (block, impl) {
      nir_foreach_instr_reverse_safe (instr, block) {
         b.cursor = nir_before_instr(instr);
         switch (instr->type) {
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_cmat_length:
               progress |= lower_cmat_length(&b, intr);
               break;
            case nir_intrinsic_cmat_construct:
               progress |= lower_cmat_construct(&b, intr);
               break;
            case nir_intrinsic_cmat_extract:
               progress |= lower_cmat_extract(&b, intr);
               break;
            case nir_intrinsic_cmat_insert:
               progress |= lower_cmat_insert(&b, intr);
               break;
            case nir_intrinsic_cmat_load:
            case nir_intrinsic_cmat_store:
               progress |= lower_cmat_load_store(&b, intr);
               break;
            case nir_intrinsic_cmat_binary_op:
            case nir_intrinsic_cmat_unary_op:
            case nir_intrinsic_cmat_scalar_op:
               progress |= lower_cmat_alu(&b, intr);
               break;
            case nir_intrinsic_cmat_muladd:
               progress |= lower_cmat_muladd(&b, intr);
               break;
            case nir_intrinsic_cmat_copy:
               progress |= lower_cmat_copy(&b, intr);
               break;
            case nir_intrinsic_cmat_convert:
            case nir_intrinsic_cmat_transpose:
               progress |= lower_cmat_convert(&b, intr);
               break;
            case nir_intrinsic_cmat_bitcast:
               progress |= lower_cmat_bitcast(&b, intr);
               break;
            default:
               break;
            }
            break;
         }
         case nir_instr_type_deref: {
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            const struct glsl_type *new_type =
               remap_matrix_type(type_mapping, deref->type);

            if (new_type != deref->type) {
               deref->type = new_type;
               progress = true;
            }
            break;
         }
         case nir_instr_type_cmat_call: {
            nir_cmat_call_instr *call = nir_instr_as_cmat_call(instr);
            switch (call->op) {
            case nir_cmat_call_op_reduce:
               progress |= lower_cmat_reduce_call(&b, call);
               break;
            case nir_cmat_call_op_reduce_finish:
               progress |= lower_cmat_reduce_finish_call(&b, call);
               break;
            case nir_cmat_call_op_reduce_2x2:
               progress |= lower_cmat_reduce_2x2_call(&b, call);
               break;
            case nir_cmat_call_op_per_element_op:
               progress |= lower_cmat_per_element_op_call(&b, call);
               break;
            case nir_cmat_call_op_tensor_load:
            case nir_cmat_call_op_tensor_store:
               progress |= lower_cmat_tensor_load_store(&b, call);
               break;
            default:
               break;
            }
            break;
         }
         default:
            break;
         }
      }
   }
   return nir_progress(progress, impl, nir_metadata_none);
}

bool
lco_lower_cooperative_matrix(nir_shader *shader, bool *supported)
{
   bool progress = false;

   *supported = true;
   if (!shader->info.cs.has_cooperative_matrix)
      return false;

   /* Every description this pass consumes comes from a cmat-typed deref, and
    * the remap below destroys those types, so check before remapping. */
   nir_foreach_function_impl(impl, shader) {
      if (!lco_coopmat_impl_is_representable(impl)) {
         *supported = false;
         return false;
      }
   }

   struct hash_table *type_mapping = _mesa_pointer_hash_table_create(NULL);
   nir_foreach_variable_with_modes(var, shader, nir_var_shader_temp) {
      const struct glsl_type *new_type =
         remap_matrix_type(type_mapping, var->type);

      if (new_type != var->type) {
         var->type = new_type;
         progress = true;
      }
   }

   /* Calls can exchange matrices outside the entrypoint. */
   nir_foreach_function_impl(impl, shader)
      progress |= lower_impl(impl, type_mapping);

   _mesa_hash_table_destroy(type_mapping, NULL);

   nir_foreach_function_impl(fnim, shader)
      nir_progress(progress, fnim, 0);
   return progress;
}
