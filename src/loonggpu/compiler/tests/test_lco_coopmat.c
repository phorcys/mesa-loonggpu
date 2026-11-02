/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Cooperative-matrix selection tests. */

#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_compiler.h"
#include "lco_gather.h"
#include "lco_isel.h"
#include "lco_nir_internal.h"
#include "lco_pack.h"
#include "lco_passes.h"
#include "lco_streamout.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lco_test_util.h"
#include "lco_test_shared.h"

/* Defined in test_lco.c. */
unsigned count_program_opcode(const struct lco_program *program,
                              enum lco_opcode opcode);
unsigned count_gs_cut_payload_resets(const struct lco_program *program,
                                     unsigned sep_register);
unsigned count_emit_vertex(nir_shader *shader);

void
test_coopmat_per_element_op_store_mask(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO cmat per-element op");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.cs.has_cooperative_matrix = true;

   struct glsl_cmat_description desc = {
      .rows = 8,
      .cols = 8,
      .element_type = GLSL_TYPE_UINT,
      .scope = SCOPE_SUBGROUP,
      .use = GLSL_CMAT_USE_ACCUMULATOR,
   };
   const struct glsl_type *cmat_type = glsl_cmat_type(&desc);
   nir_variable *dst = nir_local_variable_create(b.impl, cmat_type, "dst");
   nir_variable *src = nir_local_variable_create(b.impl, cmat_type, "src");
   nir_deref_instr *dst_deref = nir_build_deref_var(&b, dst);
   nir_deref_instr *src_deref = nir_build_deref_var(&b, src);

   /* The callee takes the four arguments the lowering passes: the element
    * pointer, row, column and value. */
   nir_function *callee = nir_function_create(b.shader, "per_element");
   nir_function_impl_create(callee);
   callee->cmat_call = true;
   callee->num_params = 4;
   callee->params = rzalloc_array(b.shader, nir_parameter, 4);
   for (unsigned i = 0; i < 4; ++i)
      callee->params[i] = (nir_parameter) {
         .num_components = 1,
         .bit_size = 32,
         .type = glsl_uint_type(),
      };

   nir_cmat_call_instr *call = nir_cmat_call_instr_create(
      b.shader, nir_cmat_call_op_per_element_op, callee);
   call->params[0] = nir_src_for_ssa(&dst_deref->def);
   call->params[1] = nir_src_for_ssa(nir_imm_int(&b, 0));
   call->params[2] = nir_src_for_ssa(nir_imm_int(&b, 0));
   call->params[3] = nir_src_for_ssa(&src_deref->def);
   nir_builder_instr_insert(&b, &call->instr);

   NIR_PASS(_, b.shader, lco_lower_cooperative_matrix);
   expect(cmat_call_store_mask_is(b.shader, 0xffu),
          "the per-element write-back stores LCO_CMAT_LEN components");
   ralloc_free(b.shader);
}

void
test_coopmat_ssbo_narrow_load_width(void)
{
   expect(coopmat_narrow_mask_count(GLSL_TYPE_UINT16, 16) > 0,
          "a 16-bit SSBO element is extracted with a 16-bit field mask");
   expect(coopmat_narrow_mask_count(GLSL_TYPE_UINT8, 8) > 0,
          "an 8-bit SSBO element is extracted with an 8-bit field mask");
}

void
test_coopmat_description_bounds(void)
{
   struct glsl_cmat_description desc = {
      .rows = 8,
      .cols = 8,
      .element_type = GLSL_TYPE_UINT8,
      .scope = SCOPE_SUBGROUP,
      .use = GLSL_CMAT_USE_A,
   };
   expect(lco_coopmat_description_is_representable(desc),
          "the advertised 8x8 shape is representable");

   desc.rows = 0;
   expect(!lco_coopmat_description_is_representable(desc),
          "a zero row count is refused");
   desc.rows = 17;
   expect(!lco_coopmat_description_is_representable(desc),
          "a row count above the fixed array bound is refused");

   desc.rows = 8;
   desc.cols = 0;
   expect(!lco_coopmat_description_is_representable(desc),
          "a zero column count is refused");
   desc.cols = 17;
   expect(!lco_coopmat_description_is_representable(desc),
          "a column count above the fixed array bound is refused");

   /* 16x16 passes the side bound but packs rows*cols/8 = 32 words per lane,
    * past the per-invocation vector limit (16). */
   desc.rows = 16;
   desc.cols = 16;
   expect(!lco_coopmat_description_is_representable(desc),
          "a shape whose packed length exceeds the vector limit is refused");

   /* A 64-bit element is a legal cooperative-matrix element type; the side and
    * length bounds are what limit it, not the element. */
   desc.rows = 8;
   desc.cols = 8;
   desc.element_type = GLSL_TYPE_DOUBLE;
   expect(lco_coopmat_description_is_representable(desc),
          "a 64-bit element type is representable at 8x8");

   /* The widest uint16 side is far past the array bound. */
   desc.rows = UINT16_MAX;
   expect(!lco_coopmat_description_is_representable(desc),
          "the widest representable row count is still refused");
}

/* A malformed front end can put a non-cmat deref where a cmat intrinsic
 * expects a matrix.  The checked description accessor must reject it instead
 * of dereferencing the type unconditionally (null + offset), so the intrinsic
 * stays unlowered and selection reports a clean unsupported error. */
void
test_coopmat_non_cmat_deref_is_refused(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO cmat non-cmat deref");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.cs.has_cooperative_matrix = true;

   nir_variable *vec = nir_local_variable_create(b.impl, glsl_vec4_type(), "v");
   nir_deref_instr *vec_deref = nir_build_deref_var(&b, vec);

   nir_intrinsic_instr *load =
      nir_intrinsic_instr_create(b.shader, nir_intrinsic_cmat_load);
   load->num_components = 4;
   nir_def_init(&load->instr, &load->def, 4, 32);
   load->src[0] = nir_src_for_ssa(&vec_deref->def);
   load->src[1] = nir_src_for_ssa(nir_imm_ivec2(&b, 0, 0));
   load->src[2] = nir_src_for_ssa(nir_imm_int(&b, 16));
   nir_intrinsic_set_matrix_layout(load, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_builder_instr_insert(&b, &load->instr);
   nir_jump_instr *ret = nir_jump_instr_create(b.shader, nir_jump_return);
   nir_builder_instr_insert(&b, &ret->instr);

   NIR_PASS(_, b.shader, lco_lower_cooperative_matrix);
   expect(count_cmat_intrinsics(b.shader) == 1,
          "U-10: a non-cmat matrix deref leaves the intrinsic unlowered");
   ralloc_free(b.shader);
}

/* The pass remaps the locals of every function impl, so it has to lower the
 * cooperative matrix in all of them; visiting only the entrypoint would leave
 * a non-entry function with a remapped type and a stale intrinsic. */
void
test_coopmat_non_entry_lowering(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO cmat non-entry");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.cs.has_cooperative_matrix = true;

   struct glsl_cmat_description desc = {
      .rows = 8,
      .cols = 8,
      .element_type = GLSL_TYPE_UINT,
      .scope = SCOPE_SUBGROUP,
      .use = GLSL_CMAT_USE_A,
   };
   const struct glsl_type *cmat_type = glsl_cmat_type(&desc);

   nir_function *callee = nir_function_create(b.shader, "cmat_callee");
   nir_function_impl *callee_impl = nir_function_impl_create(callee);
   nir_builder cb = nir_builder_create(callee_impl);
   cb.cursor = nir_after_cf_list(&callee_impl->body);
   nir_variable *var = nir_local_variable_create(callee_impl, cmat_type, "m");
   nir_deref_instr *deref = nir_build_deref_var(&cb, var);

   nir_intrinsic_instr *load =
      nir_intrinsic_instr_create(b.shader, nir_intrinsic_cmat_load);
   load->num_components = desc.rows;
   nir_def_init(&load->instr, &load->def, desc.rows, 32);
   load->src[0] = nir_src_for_ssa(&deref->def);
   load->src[1] = nir_src_for_ssa(nir_imm_ivec2(&cb, 0, 0));
   load->src[2] = nir_src_for_ssa(nir_imm_int(&cb, 16));
   nir_intrinsic_set_matrix_layout(load, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_builder_instr_insert(&cb, &load->instr);
   nir_jump_instr *ret = nir_jump_instr_create(b.shader, nir_jump_return);
   nir_builder_instr_insert(&cb, &ret->instr);

   expect(count_cmat_intrinsics(b.shader) == 1,
          "the fixture holds one cmat intrinsic in a non-entry function");
   NIR_PASS(_, b.shader, lco_lower_cooperative_matrix);
   expect(count_cmat_intrinsics(b.shader) == 0,
          "R6-04: a non-entry function's cmat intrinsic is lowered too");
   ralloc_free(b.shader);
}

/* The descriptor-SSBO cooperative-matrix load addresses `(column * stride +
 * row) * (bits / 8)`.  The stride is a runtime value in the handwritten-SPIR-V
 * shapes (dEQP-VK.compute.pipeline.cooperative_matrix.khr_a.*.
 * matrixmuladd_cross.*), so the lowering cannot fold it into the constant
 * offset, and for an 8-bit element the `bits / 8` scale is 1 - the two
 * properties that make a wrong address invisible in every shape the corpus
 * covers.  This pins that the stride operand the front end hands over actually
 * reaches the address arithmetic.
 *
 * The earlier test for this path only counted the sub-word masks
 * (test_coopmat_ssbo_narrow_load_width), which says nothing about where the
 * element is read from: the failing shape is exactly the one it does not
 * describe. */
static bool
alu_reads_def(const nir_alu_instr *alu, const nir_def *def)
{
   for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s)
      if (alu->src[s].src.ssa == def)
         return true;
   return false;
}

static unsigned
count_alu_reading(const nir_shader *shader, const nir_def *def)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            if (alu_reads_def(nir_instr_as_alu(instr), def))
               ++count;
         }
      }
   }
   return count;
}

unsigned
coopmat_ssbo_stride_reads(uint16_t element_type)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO cmat runtime stride");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.cs.has_cooperative_matrix = true;

   struct glsl_cmat_description desc = {
      .rows = 8,
      .cols = 8,
      .element_type = element_type,
      .scope = SCOPE_SUBGROUP,
      .use = GLSL_CMAT_USE_A,
   };
   const struct glsl_type *cmat_type = glsl_cmat_type(&desc);
   nir_variable *var = nir_local_variable_create(b.impl, cmat_type, "m");
   nir_deref_instr *deref = nir_build_deref_var(&b, var);
   nir_def *ptr = nir_imm_ivec2(&b, 0, 0);
   /* Not a constant: the lowering has to keep the multiply. */
   nir_def *stride = nir_iadd(&b, nir_imm_int(&b, 16),
                             nir_load_workgroup_id(&b));

   nir_intrinsic_instr *load =
      nir_intrinsic_instr_create(b.shader, nir_intrinsic_cmat_load);
   load->num_components = desc.rows;
   nir_def_init(&load->instr, &load->def, desc.rows, 32);
   load->src[0] = nir_src_for_ssa(&deref->def);
   load->src[1] = nir_src_for_ssa(ptr);
   load->src[2] = nir_src_for_ssa(stride);
   nir_intrinsic_set_matrix_layout(load, GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_builder_instr_insert(&b, &load->instr);

   NIR_PASS(_, b.shader, lco_lower_cooperative_matrix);
   const unsigned reads = count_alu_reading(b.shader, stride);
   ralloc_free(b.shader);
   return reads;
}

void
test_coopmat_ssbo_runtime_stride_reaches_the_address(void)
{
   expect(coopmat_ssbo_stride_reads(GLSL_TYPE_UINT8) > 0,
          "an 8-bit SSBO matrix load multiplies by the runtime stride");
   expect(coopmat_ssbo_stride_reads(GLSL_TYPE_UINT16) > 0,
          "a 16-bit SSBO matrix load multiplies by the runtime stride");
}

/* Counts that pin the `lower_cmat_muladd()` operand work: the widening and the
 * "contracting" zeroing depend on a row (A) or a column (B) alone, and the
 * `lane == j` predicate on a column alone, so none of them may be emitted once
 * per output element.  The 8x8x16 int8 shape has 64 output elements; emitting
 * these per element is what pushed the int8 cooperative-matrix kernels over the
 * 16-bit Shader Info code_size field (8338 instructions for
 * dEQP-VK.compute.pipeline.cooperative_matrix.op_constant_null.null_a, limit
 * 8191). */
static unsigned
count_impl_intrinsic_op(nir_shader *shader, nir_intrinsic_op op)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            if (nir_instr_as_intrinsic(instr)->intrinsic == op)
               ++count;
         }
      }
   }
   return count;
}

static unsigned
count_impl_alu_op(nir_shader *shader, nir_op op)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               ++count;
         }
      }
   }
   return count;
}

static void
count_muladd_operand_ops(unsigned *reduces, unsigned *compares,
                         unsigned *selects, unsigned *widens)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO cmat muladd operands");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.cs.has_cooperative_matrix = true;

   struct glsl_cmat_description da = {
      .rows = 8, .cols = 16, .element_type = GLSL_TYPE_INT8,
      .scope = SCOPE_SUBGROUP, .use = GLSL_CMAT_USE_A,
   };
   struct glsl_cmat_description db = {
      .rows = 16, .cols = 8, .element_type = GLSL_TYPE_INT8,
      .scope = SCOPE_SUBGROUP, .use = GLSL_CMAT_USE_B,
   };
   struct glsl_cmat_description dc = {
      .rows = 8, .cols = 8, .element_type = GLSL_TYPE_INT,
      .scope = SCOPE_SUBGROUP, .use = GLSL_CMAT_USE_ACCUMULATOR,
   };
   nir_variable *va = nir_local_variable_create(b.impl, glsl_cmat_type(&da), "a");
   nir_variable *vb = nir_local_variable_create(b.impl, glsl_cmat_type(&db), "b");
   nir_variable *vc = nir_local_variable_create(b.impl, glsl_cmat_type(&dc), "c");
   nir_variable *vd = nir_local_variable_create(b.impl, glsl_cmat_type(&dc), "d");
   nir_deref_instr *da_deref = nir_build_deref_var(&b, va);
   nir_deref_instr *db_deref = nir_build_deref_var(&b, vb);
   nir_deref_instr *dc_deref = nir_build_deref_var(&b, vc);
   nir_deref_instr *dd_deref = nir_build_deref_var(&b, vd);

   nir_intrinsic_instr *mma =
      nir_intrinsic_instr_create(b.shader, nir_intrinsic_cmat_muladd);
   mma->num_components = dc.rows;
   nir_def_init(&mma->instr, &mma->def, dc.rows, 32);
   mma->src[0] = nir_src_for_ssa(&dd_deref->def);
   mma->src[1] = nir_src_for_ssa(&da_deref->def);
   mma->src[2] = nir_src_for_ssa(&db_deref->def);
   mma->src[3] = nir_src_for_ssa(&dc_deref->def);
   nir_builder_instr_insert(&b, &mma->instr);

   NIR_PASS(_, b.shader, lco_lower_cooperative_matrix);
   *reduces = count_impl_intrinsic_op(b.shader, nir_intrinsic_reduce) +
              count_impl_intrinsic_op(b.shader, nir_intrinsic_shuffle);
   *compares = count_impl_alu_op(b.shader, nir_op_ieq);
   *selects = count_impl_alu_op(b.shader, nir_op_bcsel);
   *widens = count_impl_alu_op(b.shader, nir_op_u2u32) +
             count_impl_alu_op(b.shader, nir_op_i2i32);
   ralloc_free(b.shader);
}

void
test_coopmat_muladd_operand_hoisting(void)
{
   unsigned reduces, compares, selects, widens;
   count_muladd_operand_ops(&reduces, &compares, &selects, &widens);
   fprintf(stderr, "muladd operand ops: reduces=%u compares=%u selects=%u "
                   "widens=%u\n", reduces, compares, selects, widens);
   /* One contraction per output element, each a log2(K)-step shuffle butterfly:
    * 64 outputs and K = 16, so four steps apiece (192 shuffle intrinsics).  A
    * whole-wave nir_reduce would take five steps per element. */
   expect(reduces == 64 * 4,
          "a K-lane MMA contracts once per output element over log2(K) steps");
   expect(compares <= 8,
          "the lane==j predicate is computed once per output column");
   expect(selects <= 80,
          "the contracting zeroing and the lane select are per row/column");
   expect(widens <= 16,
          "the accumulator widening is applied once per row and column");
}
