/*
 * Copyright © 2025 Red Hat
 * SPDX-License-Identifier: MIT
 */

/* Vendored from lavapipe's cooperative-matrix lowering with three changes: the
 * include is LCO's internal NIR header, the vendored "lp_native_vector_width"
 * is the constant LCO_CMAT_NATIVE_VECTOR_WIDTH, and the entry point is renamed
 * lco_lower_cooperative_matrix.  It is called from lco_compile_shader_nir
 * before scalarization, and only does anything for shaders that use
 * cooperative matrix. */
#include "lco_nir_internal.h"
#include "lco_debug.h"
#include "lco_compiler.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"

/* LCO has no native-vector-width concept.  The value only decides how many
 * 32-bit words a packed matrix is stored in; LCO scalarizes vectors afterwards
 * anyway, so it is a layout constant here, not a hardware property. */
#define LCO_CMAT_NATIVE_VECTOR_WIDTH 256u

/* Widest matrix side the vendored lowering accepts, and the packed word count
 * the layouts above assume. */
#define LCO_CMAT_MAX_LEN 16
#define LCO_CMAT_LEN (LCO_CMAT_NATIVE_VECTOR_WIDTH / 32)

/* The reduce paths below are written for a 32-lane ballot; the address walk
 * follows a deref/ALU chain and stops after this many levels (a deeper chain
 * yields no mode bits, which is conservative). */
#define LCO_CMAT_SUBGROUP_LANES 32u
#define LCO_CMAT_EVEN_LANES 0x55555555u
#define LCO_CMAT_PTR_MODES_MAX_DEPTH 4

/* This pass lowers cooperative matrix.
 *
 * The driver advertises 8x8 matrices, so a matrix is stored as vec8[8] and the
 * backend scalarizes the vector afterwards.
 */
static unsigned
get_cmat_size(struct glsl_cmat_description matrix_desc)
{
   return matrix_desc.cols * matrix_desc.rows;
}

static unsigned
get_cmat_length(struct glsl_cmat_description matrix_desc)
{
   return get_cmat_size(matrix_desc) / LCO_CMAT_LEN;
}

/* The lowering feeds a description's rows/cols/length straight into fixed
 * arrays (vars[LCO_CMAT_MAX_LEN], a_comps[NIR_MAX_VEC_COMPONENTS], ...) and into
 * nir_channel() of values it built with that many components.  The driver
 * only advertises the 8x8 shape, but the shape travels in the type, so a
 * forged SPIR-V module can carry anything.  Refuse a description the arrays
 * cannot hold; the intrinsics then stay in the shader and selection reports a
 * clean unsupported failure instead of writing past an array. */
bool
lco_coopmat_description_is_representable(struct glsl_cmat_description desc)
{
   if (!desc.rows || !desc.cols || desc.rows > LCO_CMAT_MAX_LEN ||
       desc.cols > LCO_CMAT_MAX_LEN ||
       !glsl_base_type_bit_size(desc.element_type))
      return false;
   const unsigned length = get_cmat_length(desc);
   return length > 0 && length <= NIR_MAX_VEC_COMPONENTS;
}

static bool
lco_coopmat_impl_is_representable(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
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
remap_matrix_type(struct hash_table *mapping, const struct glsl_type *orig)
{
  struct hash_entry *entry = _mesa_hash_table_search(mapping, orig);

   if (entry)
      return entry->data;

   const struct glsl_type *new_type = orig;

   if (glsl_type_is_cmat(orig)) {
      struct glsl_cmat_description matrix_desc =
         *glsl_get_cmat_description(orig);

      new_type = glsl_vector_type(matrix_desc.element_type, matrix_desc.rows);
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
      b, matrix_desc.rows,
      glsl_base_type_bit_size(matrix_desc.element_type), &src->def, 0);
}

static ALWAYS_INLINE nir_def *
load_cmat_src(nir_builder *b, nir_src src)
{
   return load_cmat_deref(b, nir_src_as_deref(src));
}

/* Checked description accessor.  A malformed front end can hand a
 * non-cmat deref to a cmat intrinsic; glsl_get_cmat_description() dereferences
 * the type without checking it.  Every lowering that needs a matrix
 * description goes through this and leaves the intrinsic unlowered on failure,
 * so selection reports a clean unsupported-intrinsic error instead of reading
 * a null description. */
static bool
cmat_deref_desc(nir_src src, struct glsl_cmat_description *out)
{
   nir_deref_instr *deref = nir_src_as_deref(src);
   if (!deref || !glsl_type_is_cmat(deref->type))
      return false;
   *out = *glsl_get_cmat_description(deref->type);
   return true;
}

static void
store_cmat_deref(nir_builder *b, nir_deref_instr *dst, nir_def *val)
{
   ASSERTED struct glsl_cmat_description matrix_desc =
      *glsl_get_cmat_description(dst->type);

   assert(val->bit_size == glsl_base_type_bit_size(matrix_desc.element_type));
   assert(val->num_components == matrix_desc.rows);

   nir_store_deref(b, dst, val, ~0);
}

static ALWAYS_INLINE void
store_cmat_src(nir_builder *b, nir_src dst_src, nir_def *val)
{
   store_cmat_deref(b, nir_src_as_deref(dst_src), val);
}

static bool
lower_cmat_copy(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_build_copy_deref(b, intr->src[0].ssa, intr->src[1].ssa);
   nir_instr_remove(&intr->instr);
   return true;
}

static nir_def *
convert_use(nir_builder *b, nir_def *src, enum glsl_cmat_use src_use,
            enum glsl_cmat_use dst_use)
{
   nir_def *comps[NIR_MAX_VEC_COMPONENTS] = {0};
   nir_def *out_comps[NIR_MAX_VEC_COMPONENTS] = {0};
   unsigned num_comps = src->num_components;
   for (unsigned i = 0; i < num_comps; i++) {
      comps[i] = nir_channel(b, src, i);
      out_comps[i] = nir_imm_zero(b, 1, comps[i]->bit_size);
   }

   nir_def *lane_id = nir_load_subgroup_invocation(b);

   /* construct the outer row */
   for (unsigned i = 0; i < num_comps; i++) {

      for (unsigned j = 0; j < LCO_CMAT_LEN; j++) {
         nir_def *else_val = out_comps[i];
         nir_def *active_lane = nir_ieq(b, lane_id, nir_imm_int(b, j));

         out_comps[i] = nir_read_invocation(b, comps[j], nir_imm_int(b, i));

         out_comps[i] = nir_bcsel(b, active_lane, out_comps[i], else_val);
      }
   }
   return nir_vec(b, out_comps, num_comps);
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

   enum glsl_cmat_use dst_use = dst_desc.use;
   enum glsl_cmat_use src_use = src_desc.use;

   nir_def *cmat = load_cmat_src(b, intr->src[1]);

   if (dst_use == GLSL_CMAT_USE_ACCUMULATOR)
      dst_use = GLSL_CMAT_USE_A;
   if (src_use == GLSL_CMAT_USE_ACCUMULATOR)
      src_use = GLSL_CMAT_USE_A;

   if (transpose) {
      if (src_use == GLSL_CMAT_USE_A && dst_use == GLSL_CMAT_USE_B)
         src_use = dst_use;
      if (src_use == GLSL_CMAT_USE_B && dst_use == GLSL_CMAT_USE_A)
         src_use = dst_use;
   }

   nir_def *ret = cmat;
   if (dst_use != src_use) {
      ret = convert_use(b, cmat, src_use, dst_use);
   }
   ret = convert_base_type(b, ret, src_element_type, dst_element_type);
   store_cmat_src(b, intr->src[0], ret);
   nir_instr_remove(&intr->instr);
   b->fp_math_ctrl = nir_fp_fast_math;
   return true;
}

/* Raw-pointer support: the SPIR-V frontend hands cmat_load/cmat_store a
 * pointer that is only sometimes a deref; for descriptor and workgroup storage
 * it is an address/index computed by ordinary ALU.  Classify the storage by
 * walking the producer chain looking for a deref whose mode names the space,
 * then address with the plain load/store intrinsics. */

static nir_instr *
coopmat_producer(nir_builder *b, nir_def *def)
{
   nir_foreach_block(blk, b->impl) {
      nir_foreach_instr(i2, blk) {
         nir_def *dd = nir_instr_def(i2);
         if (dd && dd == def)
            return i2;
      }
   }
   return NULL;
}

static nir_variable_mode
coopmat_ptr_modes(nir_builder *b, nir_src src, unsigned depth)
{
   nir_deref_instr *d = nir_src_as_deref(src);
   if (d)
      return d->modes;
   if (depth == 0)
      return 0;
   nir_instr *pi = coopmat_producer(b, src.ssa);
   if (!pi)
      return 0;
   if (pi->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(pi);
      nir_variable_mode m = 0;
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
         m |= coopmat_ptr_modes(b, alu->src[i].src, depth - 1);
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

/* Load one sub-word element out of its containing 32-bit SSBO word.  The
 * element is at most 16 bits and two-byte aligned, so it never crosses the
 * word boundary and the field mask is elem_bits wide - masking a byte here
 * truncated every 16-bit element to its low half. */
static nir_def *
coopmat_ssbo_load_narrow(nir_builder *b, nir_def *desc, nir_def *byte_off,
                         unsigned elem_bits)
{
   const uint32_t field = (1u << elem_bits) - 1u;
   nir_def *waddr = nir_iand(b, byte_off, nir_imm_int(b, ~3u));
   /* The address is a vector when the caller batches several elements of one
    * row per lane (the 8-bit shapes do: four bytes share a word, so the
    * lowering asks for three addresses at once).  The load then has to carry
    * the same component count - a one-component load with a three-component
    * offset address is invalid NIR ("src->ssa->num_components ==
    * num_components", nir_validate), and in a release build, where validation
    * is compiled out, it silently reads the wrong words. */
   const unsigned comps = byte_off->num_components;
   nir_def *word;
   if (comps == 1) {
      word = nir_load_ssbo(b, 1, 32, desc, waddr, .align_mul = 4);
   } else {
      /* One word per component: a descriptor load cannot gather, so the
       * batched addresses become as many scalar loads and a vec. */
      nir_def *words[LCO_CMAT_MAX_LEN];
      for (unsigned i = 0; i < comps; ++i) {
         nir_def *off = nir_channel(b, byte_off, i);
         nir_def *wa = nir_iand(b, off, nir_imm_int(b, ~3u));
         words[i] = nir_load_ssbo(b, 1, 32, desc, wa, .align_mul = 4);
      }
      word = nir_vec(b, words, comps);
   }
   nir_def *sh = nir_ishl(b, nir_iand(b, byte_off, nir_imm_int(b, 3u)),
                          nir_imm_int(b, 3));
   nir_def *bits =
      nir_iand(b, nir_ushr(b, word, sh), nir_imm_int(b, field));
   return nir_u2uN(b, bits, elem_bits);
}

static bool
lower_cmat_load_store(nir_builder *b,
                      struct hash_table *type_mapping,
                      nir_intrinsic_instr *intr)
{
   const bool is_load = intr->intrinsic == nir_intrinsic_cmat_load;
   if (lco_debug_enabled(LCO_DEBUG_COOPMAT)) {
      nir_instr *prod = NULL;
      nir_foreach_block(blk2, b->impl) {
         nir_foreach_instr(i2, blk2) {
            nir_def *dd = nir_instr_def(i2);
            if (dd && dd == intr->src[1].ssa) { prod = i2; break; }
         }
         if (prod) break;
      }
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
   nir_deref_instr *cmat_deref = nir_src_as_deref(intr->src[!is_load]);
   nir_deref_instr *deref = nir_src_as_deref(intr->src[is_load]);
   nir_def *stride = intr->src[2].ssa;

   /* The description lives on the matrix side's deref.  Dereferencing a
    * non-deref or non-cmat operand faults, so refuse the intrinsic instead and
    * let selection report it. */
   struct glsl_cmat_description desc;
   if (!cmat_deref_desc(intr->src[!is_load], &desc))
      return false;

   /* The pointer source is vtn_pointer_to_ssa(), which is only sometimes a
    * deref: for descriptor-based storage it is the result of a pointer load,
    * a plain SSA.  This lowering addresses through derefs only, so such a
    * store/load has to stay unlowered - leaving it makes selection report a
    * clean unsupported-intrinsic failure instead of faulting on a NULL type. */
   if (deref == NULL) {
      /* Raw-pointer path: the pointer is an address (shared / physical) or a
       * descriptor index (SSBO); classify it and address per element. */
      nir_def *ptr = intr->src[is_load].ssa;
      nir_def *lane_id = nir_load_subgroup_invocation(b);
      nir_variable_mode mode =
         coopmat_ptr_modes(b, intr->src[is_load], LCO_CMAT_PTR_MODES_MAX_DEPTH);
      bool is_shared = (mode & nir_var_mem_shared) != 0;
      bool is_ssbo = (mode & nir_var_mem_ssbo) != 0;
      /* The SPIR-V front end hands descriptor-based storage to this lowering as
       * a vtn_pointer_to_ssa() logical pointer: a vec2 of (descriptor, byte
       * offset) that the producer walk above cannot classify (it walks to the
       * descriptor load, not to a load_ssbo).  Treat that form as SSBO storage
       * and split it, otherwise it falls to the physical-storage branch and the
       * selection then rejects the resulting vec2 "address" with "global memory
       * address must be scalar 64-bit SSA". */
      nir_def *ssbo_desc = NULL;
      nir_def *ssbo_base = NULL;
      if (!is_shared && !is_ssbo) {
         if (ptr->num_components == 2 && ptr->bit_size == 32) {
            /* Logical pointer: (descriptor, byte offset). */
            ssbo_desc = nir_channel(b, ptr, 0);
            ssbo_base = nir_channel(b, ptr, 1);
            is_ssbo = true;
         } else if (ptr->num_components == 1 && ptr->bit_size == 32) {
            /* A scalar 32-bit value is a shared-memory byte offset: that is the
             * address format nir_lower_explicit_io gives nir_var_mem_shared, and
             * for a workgroup matrix the pointer is an iadd of the shared base
             * with the matrix offset, which the producer walk above cannot
             * classify.  Without this it fell to the physical-storage branch and
             * selection rejected it with "global memory address must be scalar
             * 64-bit SSA". */
            is_shared = true;
         }
      }

      unsigned elem_bits = glsl_base_type_bit_size(desc.element_type);
      unsigned elem_B = elem_bits / 8;
      const unsigned cmat_len = desc.rows;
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
         nir_def *srcv = load_cmat_src(b, intr->src[!is_load]);
         for (unsigned i = 0; i < cmat_len; i++)
            vars[i] = nir_channel(b, srcv, i);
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
      /* A descriptor SSBO has no carrier for an element wider than
       * 32 bits: the narrow path below addresses the containing word, which
       * would truncate a 64-bit element to 32.  Leave the intrinsic for the
       * selector to reject instead. */
      if (!is_shared && is_ssbo && elem_bits > 32)
         return false;
      const bool b_use = desc.use == GLSL_CMAT_USE_B;
      const unsigned lane_bound = b_use ? desc.rows : desc.cols;
      const unsigned comp_bound = b_use ? desc.cols : desc.rows;
      nir_if *store_active = NULL;
      if (!is_load)
         store_active =
            nir_push_if(b, nir_ilt(b, lane_id, nir_imm_int(b, lane_bound)));

      for (unsigned i = 0; i < cmat_len; i++) {
         /* A component past the stored width belongs to the next row's
          * elements; the loop bound (desc.rows) is the value's width, which
          * for B is wider than the matrix' column count. */
         if (!is_load && i >= comp_bound)
            continue;
         nir_def *col_offset = lane_id;
         nir_def *row_offset = nir_imm_int(b, i);
         if (layout == GLSL_MATRIX_LAYOUT_ROW_MAJOR)
            SWAP(col_offset, row_offset);
         col_offset = nir_imul(b, col_offset, stride);
         nir_def *byte_off = nir_imul(b, nir_iadd(b, col_offset, row_offset),
                                      nir_imm_int(b, elem_B));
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
            if (elem_bits == 32) {
               if (is_load)
                  val = nir_load_ssbo(b, 1, 32, desc, off, .align_mul = 4);
               else
                  nir_store_ssbo(b, vars[i], desc, off, .align_mul = 4);
            } else {
               /* 8/16-bit: the descriptor SSBO path carries whole words, so
                * load the containing word and extract the field; stores use
                * the clear/insert pair below. */
               const uint32_t field = (1u << elem_bits) - 1u;
               if (is_load)
                  val = coopmat_ssbo_load_narrow(b, desc, off, elem_bits);
               else {
                  nir_def *waddr = nir_iand(b, off, nir_imm_int(b, ~3u));
                  nir_def *sh = nir_ishl(b, nir_iand(b, off,
                                                     nir_imm_int(b, 3u)),
                                         nir_imm_int(b, 3));
                  /* Two SSBO atomics instead of a load/mask/store
                   * read-modify-write.  With byte = row*stride + lane, four
                   * lanes share one 32-bit word, and a plain RMW has each lane
                   * read the word and write back only its own byte, so three of
                   * the four bytes are lost.  Each lane's clear mask and
                   * inserted value touch only its own byte, so any interleaving
                   * of the two atomics is correct. */
                  nir_def *clear =
                     nir_inot(b, nir_ishl(b, nir_imm_int(b, field), sh));
                  nir_ssbo_atomic(b, 32, desc, waddr, clear,
                                  .atomic_op = nir_atomic_op_iand);
                  nir_def *ins = nir_ishl(b, nir_u2uN(b, vars[i], 32), sh);
                  nir_ssbo_atomic(b, 32, desc, waddr, ins,
                                  .atomic_op = nir_atomic_op_ior);
               }
            }
         } else {
            /* Physical storage buffer / global: the pointer is an address. */
            nir_def *addr = nir_iadd(b, ptr,
                                     nir_u2uN(b, byte_off, ptr->bit_size));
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

      if (is_load) {
         nir_def *mat = nir_vec(b, vars, cmat_len);
         nir_store_deref(b, cmat_deref, mat,
                         nir_component_mask(mat->num_components));
      }
      nir_instr_remove(&intr->instr);
      return true;
   }

   nir_def *lane_id = nir_load_subgroup_invocation(b);
   unsigned type_size_B = glsl_base_type_bit_size(desc.element_type) / 8;
   const uint32_t ptr_stride = glsl_get_bit_size(deref->type) / 8 * glsl_get_vector_elements(deref->type);
   deref = nir_build_deref_cast(b, &deref->def, deref->modes, deref->type, ptr_stride);
   const struct glsl_type *cmat_type = remap_matrix_type(type_mapping, cmat_deref->type);
   cmat_deref = nir_build_deref_cast(b, &cmat_deref->def, cmat_deref->modes,
                                     cmat_type, 0);

   /* store B matrix transposed */
   if (desc.use == GLSL_CMAT_USE_B)
      layout =
         layout == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR ? GLSL_MATRIX_LAYOUT_ROW_MAJOR : GLSL_MATRIX_LAYOUT_COLUMN_MAJOR;

   unsigned idx_bits = deref->def.bit_size;
   const unsigned cmat_len = desc.rows;
   nir_def *vars[LCO_CMAT_MAX_LEN];

   if (!is_load) {
      nir_def *src = load_cmat_src(b, intr->src[!is_load]);
      for (unsigned i = 0; i < cmat_len; i++) {
         vars[i] = nir_channel(b, src, i);
      }
   }

   /* Same lane and component masking as the raw-pointer store path: for B
    * the lanes are the K rows and the components the N columns. */
   const bool b_use = desc.use == GLSL_CMAT_USE_B;
   const unsigned lane_bound = b_use ? desc.rows : desc.cols;
   const unsigned comp_bound = b_use ? desc.cols : desc.rows;
   nir_if *store_active = NULL;
   if (!is_load)
      store_active =
         nir_push_if(b, nir_ilt(b, lane_id, nir_imm_int(b, lane_bound)));

   for (unsigned i = 0; i < cmat_len; i++) {
      if (!is_load && i >= comp_bound)
         continue;
      nir_def *col_offset = lane_id;
      nir_def *row_offset = nir_imm_int(b, i);

      if (layout == GLSL_MATRIX_LAYOUT_ROW_MAJOR) {
         SWAP(col_offset, row_offset);
      }

      col_offset = nir_imul(b, col_offset, stride);
      col_offset = nir_u2uN(b, col_offset, idx_bits);
      row_offset = nir_u2uN(b, row_offset, idx_bits);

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

   if (is_load) {
      nir_def *mat = nir_vec(b, vars, cmat_len);
      nir_store_deref(b, cmat_deref, mat, nir_component_mask(mat->num_components));
   }
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_cmat_construct(nir_builder *b,
                     nir_intrinsic_instr *intr)
{
   nir_deref_instr *dst_deref = nir_src_as_deref(intr->src[0]);
   struct glsl_cmat_description desc;
   if (!cmat_deref_desc(intr->src[0], &desc))
      return false;
   nir_def *elem = intr->src[1].ssa;

   /* The value's length is the number of Rows of the matrix type, matching
    * remap_matrix_type; get_cmat_length() (= size/LCO_CMAT_LEN) is larger for
    * any non-square matrix and would build a value wider than the
    * destination, i.e. malformed NIR. */
   nir_def *r = nir_replicate(b, elem, desc.rows);

   nir_store_deref(b, dst_deref, r, nir_component_mask(r->num_components));
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_cmat_extract(nir_builder *b,
                     nir_intrinsic_instr *intr)
{
   nir_def *mat = load_cmat_src(b, intr->src[0]);
   nir_def *index = intr->src[1].ssa;
   nir_def *elem = nir_vector_extract(b, mat, index);
   nir_def_replace(&intr->def, elem);
   return true;
}

static bool
lower_cmat_insert(nir_builder *b,
                  nir_intrinsic_instr *intr)
{
   nir_def *elem = intr->src[1].ssa;
   nir_def *mat = load_cmat_src(b, intr->src[2]);
   nir_def *index = intr->src[3].ssa;

   nir_def *r = nir_vector_insert(b, mat, elem, index);
   store_cmat_src(b, intr->src[0], r);

   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_cmat_binary_op(nir_builder *b,
                     nir_intrinsic_instr *intr)
{
   b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
   nir_def *src_a = load_cmat_src(b, intr->src[1]);
   nir_def *src_b = load_cmat_src(b, intr->src[2]);
   nir_op op = nir_intrinsic_alu_op(intr);

   nir_def *ret = nir_build_alu2(b, op, src_a, src_b);
   store_cmat_src(b, intr->src[0], ret);

   nir_instr_remove(&intr->instr);
   b->fp_math_ctrl = nir_fp_fast_math;
   return true;
}

static bool
lower_cmat_unary_op(nir_builder *b,
                     nir_intrinsic_instr *intr)
{
   b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
   nir_def *src = load_cmat_src(b, intr->src[1]);
   nir_op op = nir_intrinsic_alu_op(intr);

   nir_def *ret = nir_build_alu1(b, op, src);
   store_cmat_src(b, intr->src[0], ret);

   nir_instr_remove(&intr->instr);
   b->fp_math_ctrl = nir_fp_fast_math;
   return true;
}

static bool
lower_cmat_scalar_op(nir_builder *b,
                     nir_intrinsic_instr *intr)
{
   b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
   nir_def *src_a = load_cmat_src(b, intr->src[1]);
   nir_op op = nir_intrinsic_alu_op(intr);

   nir_def *ret = nir_build_alu2(b, op, src_a, intr->src[2].ssa);
   store_cmat_src(b, intr->src[0], ret);

   nir_instr_remove(&intr->instr);
   b->fp_math_ctrl = nir_fp_fast_math;
   return true;
}

static bool
lower_cmat_length(nir_builder *b,
                  nir_intrinsic_instr *intr)
{
   /* The SPIR-V length is the number of elements ONE invocation holds, which
    * is get_cmat_length(desc) - not the constant LCO_CMAT_LEN (they differ as
    * soon as the matrix is not square: in the 8x8x16 shape the A matrix is MxK
    * = 8x16, so it has 16 elements per invocation while C/D have 8).
    *
    * cmat_length carries its description as an INDEX (indices=[CMAT_DESC]),
    * not as a source - reading intr->src[0] dereferences whatever happens to
    * be in the union. */
   const struct glsl_cmat_description desc = nir_intrinsic_cmat_desc(intr);
   nir_def_replace(&intr->def, nir_imm_int(b, get_cmat_length(desc)));
   return true;
}

static bool
lower_cmat_muladd(nir_builder *b,
                  nir_intrinsic_instr *intr)
{
   struct glsl_cmat_description a_desc, b_desc, c_desc;
   if (!cmat_deref_desc(intr->src[1], &a_desc) ||
       !cmat_deref_desc(intr->src[2], &b_desc) ||
       !cmat_deref_desc(intr->src[3], &c_desc))
      return false;
   nir_def *cmat_a = load_cmat_src(b, intr->src[1]);
   nir_def *cmat_b = load_cmat_src(b, intr->src[2]);
   nir_def *cmat_c = load_cmat_src(b, intr->src[3]);

   /* These are the lengths of the NIR values this lowering builds, i.e. the
    * SPIR-V Rows operand of each matrix type (A: M, B: K, accumulator: M),
    * NOT get_cmat_length() - that is size/LCO_CMAT_LEN and only coincides with
    * the value length when the matrix has 8 columns.  For the 8x8x16 shape A
    * holds 8 components while get_cmat_length(A) is 16, so a_comps[] would be
    * filled from components 8..15 of an 8-component vector. */
   unsigned a_length = a_desc.rows;
   /* The inner loop walks the OUTPUT columns, one per lane: the B value this
    * lowering builds stores the contraction (K) across the lanes and the
    * output column (N) in its components - the address formula moves the
    * lane term into the row index for use=B - so the loop bound is N, i.e.
    * B's column count, not its component count. */
   unsigned b_length = b_desc.cols;
   unsigned c_length = c_desc.rows;
   /* The contraction is spread across the lanes: lane index is A's column (K)
    * and B's row (K).  A reduction sums over the WHOLE wave, so the lanes at or
    * above K - which hold elements loaded from past the matrix - must be forced
    * to zero or every output element accumulates garbage. */
   const unsigned k_lanes = a_desc.cols;
   nir_def *a_comps[NIR_MAX_VEC_COMPONENTS];
   nir_def *b_comps[NIR_MAX_VEC_COMPONENTS];
   nir_def *c_comps[NIR_MAX_VEC_COMPONENTS];
   nir_def *d_comps[NIR_MAX_VEC_COMPONENTS];
   const nir_cmat_signed cmat_signed_mask = nir_intrinsic_cmat_signed_mask(intr);

   /* The A and B operands carry their OWN signedness flags.  Using the
    * accumulator's type for them sign-extends an unsigned int8 operand.  Test
    * the flags directly rather than the glsl_base_type:
    * glsl_apply_signedness_to_base_type() returns INT8/UINT8 for the narrow
    * operands, which never equals GLSL_TYPE_INT, so a type comparison silently
    * zero-extends everything. */
   const bool a_signed = (cmat_signed_mask & NIR_CMAT_A_SIGNED) != 0;
   const bool b_signed = (cmat_signed_mask & NIR_CMAT_B_SIGNED) != 0;

   nir_def *lane_id = nir_load_subgroup_invocation(b);
   /* Zero the lanes at or above K, which hold elements loaded from past the
    * matrix; see the k_lanes note above. */
   nir_def *contracting =
      nir_ilt(b, lane_id, nir_imm_int(b, k_lanes));
   const bool integer_accum = glsl_base_type_is_integer(c_desc.element_type);
   int accum_bit_size = glsl_base_type_bit_size(c_desc.element_type);
   nir_def *lane_pred[NIR_MAX_VEC_COMPONENTS];

   /* The widening into the accumulator and the zeroing of the lanes at or
    * above K depend on one row of A or one column of B alone, and the lane == j
    * predicate on one column alone.  Hoisting them out of the output-element
    * loop keeps the MMA below the 16-bit Shader Info code_size field, which the
    * redundant per-element form overflows. */
   for (unsigned i = 0; i < a_length; i++) {
      nir_def *a_i = nir_channel(b, cmat_a, i);
      if (integer_accum)
         a_i = a_signed ? nir_i2iN(b, a_i, accum_bit_size)
                        : nir_u2uN(b, a_i, accum_bit_size);
      else
         a_i = nir_f2fN(b, a_i, accum_bit_size);
      a_comps[i] = nir_bcsel(b, contracting, a_i,
                             nir_imm_zero(b, 1, accum_bit_size));
   }

   for (unsigned j = 0; j < b_length; j++) {
      nir_def *b_j = nir_channel(b, cmat_b, j); /* B is stored transposed */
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

   for (unsigned i = 0; i < c_length; i++)
      c_comps[i] = nir_channel(b, cmat_c, i);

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
         ref = nir_bcsel(b, lane_pred[j], ref, outer_else_val);
      }

      if (integer_accum)
         ref = nir_iadd(b, ref, c_comps[i]);
      else
         ref = nir_fadd(b, ref, c_comps[i]);
      d_comps[i] = ref;
   }
   nir_def *ret = nir_vec(b, d_comps, c_length);
   store_cmat_src(b, intr->src[0], ret);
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
   nir_def *src1 = load_cmat_src(b, intr->src[1]);
   nir_store_deref(b, nir_src_as_deref(intr->src[0]), src1, nir_component_mask(src1->num_components));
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

         for (unsigned j = 1; j < cmat_len; j *= 2) {
            nir_def *prev_row_accum_val = nir_load_deref(b, row_tmp_deref);
            nir_def *this_row = nir_shuffle(b, prev_row_accum_val, nir_iadd(b, lane_id, nir_imm_int(b, j)));

            nir_call(b, fnptr, &row_tmp_deref->def, prev_row_accum_val, this_row);
         }
         row_tmp_deref = nir_build_deref_var(b, row_tmp);
         comps[i] = nir_load_deref(b, row_tmp_deref);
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

   nir_def *comps[NIR_MAX_VEC_COMPONENTS];

   nir_def *src_components[4][NIR_MAX_VEC_COMPONENTS];
   for (unsigned m = 0; m < 4; m++) {
      nir_def *src = load_cmat_src(b, call->params[m + 1]);
      for (unsigned i = 0; i < LCO_CMAT_LEN; i++) {
         src_components[m][i] = nir_channel(b, src, i);
      }
   }
   nir_variable *qd_tmp = nir_local_variable_create(b->impl, glsl_get_bare_type(fnptr->params[0].type), "qd_tmp");
   nir_deref_instr *qd_tmp_deref = nir_build_deref_var(b, qd_tmp);

   for (unsigned m = 0; m < 4; m++) {
      for (unsigned i = 0; i < LCO_CMAT_LEN / 2; i++) {
         nir_call(b, fnptr, &qd_tmp_deref->def, src_components[m][i * 2], src_components[m][i * 2 + 1]);
         src_components[m][i] = nir_load_deref(b, qd_tmp_deref);

         nir_def *other_col = nir_shuffle_down(b, src_components[m][i], nir_imm_int(b, 1));
         nir_call(b, fnptr, &qd_tmp_deref->def, src_components[m][i], other_col);
         src_components[m][i] = nir_load_deref(b, qd_tmp_deref);
      }
   }

   /* The 32-bit pattern matches the 32-lane ballot this path assumes. */
   nir_def *even =
      nir_inverse_ballot_imm(b, LCO_CMAT_EVEN_LANES, LCO_CMAT_SUBGROUP_LANES);
   for (unsigned m = 0; m < 2; m++) {
      for (unsigned i = 0; i < LCO_CMAT_LEN / 2; i++) {
         nir_def *m0_comp = src_components[m * 2][i];
         nir_def *m1_comp = nir_shuffle_up(b, src_components[m * 2 + 1][i], nir_imm_int(b, 1));

         nir_def *combined = nir_bcsel(b, even, m0_comp, m1_comp);
         comps[m * (LCO_CMAT_LEN / 2) + i] = combined;
      }
   }

   nir_def *low_lane_id = nir_ilt_imm(b, lane_id, 4);
   nir_def *new_lane_id_lo = nir_imul_imm(b, lane_id, 2);
   nir_def *new_lane_id_hi = nir_iadd_imm(b, nir_imul_imm(b, nir_iadd_imm(b, lane_id, -4), 2), 1);
   nir_def *new_lane_id = nir_bcsel(b, low_lane_id, new_lane_id_lo, new_lane_id_hi);

   for (unsigned m = 0; m < LCO_CMAT_LEN; m++) {
      comps[m] = nir_shuffle(b, comps[m], new_lane_id);
   }
   nir_def *mat = nir_vec(b, comps, LCO_CMAT_LEN);
   nir_store_deref(b, dst_deref, mat, nir_component_mask(mat->num_components));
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
   nir_def *src = load_cmat_src(b, call->params[3]);
   nir_function *fnptr = call->callee;
   nir_def *lane_id = nir_load_subgroup_invocation(b);

   nir_variable *elem_tmp = nir_local_variable_create(b->impl, glsl_get_cmat_element(dst_deref->type), "elemtmp");
   nir_deref_instr *elem_deref = nir_build_deref_var(b, elem_tmp);

   nir_def *comps[NIR_MAX_VEC_COMPONENTS];

   for (unsigned i = 0; i < LCO_CMAT_LEN; i++) {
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
         if (deref) {
            if (glsl_type_is_cmat(deref->type)) {
               def = nir_build_load_deref(b, get_cmat_length(desc),
                                          glsl_base_type_bit_size(desc.element_type), def);
               def = nir_channel(b, def, i);
            }
         }
         new_call->params[p] = nir_src_for_ssa(def);
      }
      nir_builder_instr_insert(b, &new_call->instr);
      comps[i] = nir_build_load_deref(b, 1, glsl_base_type_bit_size(desc.element_type), &elem_deref->def, 0);
   }

   nir_def *mat = nir_vec(b, comps, LCO_CMAT_LEN);
   /* The mask has to match the value that was just built (LCO_CMAT_LEN wide), not
    * the source: masking with src->num_components stored only part of the
    * matrix when the two differ. */
   nir_store_deref(b, dst_deref, mat, nir_component_mask(mat->num_components));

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
   nir_def *vars[16];
   nir_def *clips[16];
   if (is_load) {
      nir_def *clip_src = load_cmat_src(b, call->params[4]);
      for (unsigned i = 0; i < LCO_CMAT_LEN; ++i)
         clips[i] = nir_channel(b, clip_src, i);
   } else {
      nir_def *src = load_cmat_src(b, call->params[!is_load]);
      for (unsigned i = 0; i < LCO_CMAT_LEN; ++i)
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
   for (unsigned i = 0; i < LCO_CMAT_LEN; ++i) {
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
      nir_def *mat = nir_vec(b, vars, LCO_CMAT_LEN);
      nir_store_deref(b, cmat_deref, mat, nir_component_mask(mat->num_components));
   }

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
               progress |= lower_cmat_load_store(&b, type_mapping, intr);
               break;
            case nir_intrinsic_cmat_binary_op:
               progress |= lower_cmat_binary_op(&b, intr);
               break;
            case nir_intrinsic_cmat_unary_op:
               progress |= lower_cmat_unary_op(&b, intr);
               break;
            case nir_intrinsic_cmat_scalar_op:
               progress |= lower_cmat_scalar_op(&b, intr);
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
lco_lower_cooperative_matrix(nir_shader *shader)
{
   bool progress = false;

   if (!shader->info.cs.has_cooperative_matrix)
      return false;

   /* Every description this pass consumes comes from a cmat-typed deref, and
    * the remap below destroys those types, so check before remapping. */
   nir_foreach_function_impl(impl, shader) {
      if (!lco_coopmat_impl_is_representable(impl))
         return false;
   }

   struct hash_table *type_mapping = _mesa_pointer_hash_table_create(NULL);
   /* Remap all cmat shader temp var to array of vectors.  The SPIR-V front end
    * creates them as FUNCTION temp locals (cmat_bitcast / cmat_ssa /
    * cmat_binary), so both modes have to be remapped - walking only
    * nir_var_shader_temp left the function temps with their cooperative-matrix
    * type. */
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_variable_in_list(var, &impl->locals) {
         const struct glsl_type *new_type =
            remap_matrix_type(type_mapping, var->type);

         if (new_type != var->type) {
            var->type = new_type;
            progress = true;
         }
      }
   }
   /* Remap all cmat shader temp var to array of vectors */
   nir_foreach_variable_with_modes(var, shader, nir_var_shader_temp) {
      const struct glsl_type *new_type =
         remap_matrix_type(type_mapping, var->type);

      if (new_type != var->type) {
         var->type = new_type;
         progress = true;
      }
   }

   /* The locals of every impl were remapped above, so every impl's intrinsics
    * must be lowered too: lowering only the entrypoint would leave a non-entry
    * function with a remapped cmat type and a stale intrinsic. */
   nir_foreach_function_impl(impl, shader)
      progress |= lower_impl(impl, type_mapping);

   _mesa_hash_table_destroy(type_mapping, NULL);

   nir_foreach_function_impl(fnim, shader)
      nir_progress(progress, fnim, 0);
   return progress;
}
