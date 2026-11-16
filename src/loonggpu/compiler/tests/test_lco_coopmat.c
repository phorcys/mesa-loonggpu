/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Cooperative-matrix selection tests. */

#include "lco_compiler.h"
#include "lco_isel.h"
#include "lco_nir_internal.h"
#include "lco_test_util.h"
#include "compiler/nir/nir_builder.h"
#include "loonggpu/isa/lg200_isa.h"

void
test_coopmat_elementwise_results(void)
{
   for (unsigned use = GLSL_CMAT_USE_A; use <= GLSL_CMAT_USE_ACCUMULATOR; ++use) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &lco_nir_options,
                                                     "rectangular matrix arithmetic");
      struct glsl_cmat_description desc = {.rows = 8, .cols = 16, .element_type = GLSL_TYPE_UINT,
                                           .scope = SCOPE_SUBGROUP, .use = use};
      b.shader->info.cs.has_cooperative_matrix = true;
      const struct glsl_type *type = glsl_cmat_type(&desc);
      nir_def *x = &nir_build_deref_var(&b, nir_local_variable_create(b.impl, type, "x"))->def;
      nir_def *y = &nir_build_deref_var(&b, nir_local_variable_create(b.impl, type, "y"))->def;
      nir_cmat_construct(&b, x, nir_imm_int(&b, 7));
      nir_cmat_scalar_op(&b, y, x, nir_imm_int(&b, 3), .alu_op = nir_op_imul);
      nir_cmat_binary_op(&b, y, y, x, .alu_op = nir_op_iadd);
      nir_cmat_unary_op(&b, x, y, .alu_op = nir_op_ineg);
      nir_def *length = nir_cmat_length(&b, .cmat_desc = desc);
      nir_def *last = nir_cmat_extract(&b, 32, x, nir_iadd_imm(&b, length, -1));
      nir_intrinsic_instr *store = nir_store_ssbo(&b, last,
                                                 nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                                 .write_mask = 1, .align_mul = 4);
      bool supported;
      NIR_PASS(_, b.shader, lco_lower_cooperative_matrix, &supported);
      NIR_PASS(_, b.shader, nir_opt_deref);
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      bool progress;
      do {
         progress = nir_opt_copy_prop(b.shader);
         progress |= nir_opt_constant_folding(b.shader);
      } while (progress);
      expect(nir_src_is_const(store->src[0]) &&
             nir_src_as_uint(store->src[0]) == 0u - (7u * 3u + 7u),
             "reading the last component returns the negated sum for every matrix role");
      ralloc_free(b.shader);
   }
}

/* LG200's native dot must start at zero. A nonzero input accumulator
 * produced INT_MAX for positive overflow on the hardware probe. */
void
test_coopmat_8816_wrapping_accumulator(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &lco_nir_options,
                                                  "8816 wrapping accumulator");
   b.shader->info.cs.has_cooperative_matrix = true;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   struct glsl_cmat_description desc[] = {
      {.rows = 8, .cols = 16, .element_type = GLSL_TYPE_INT8, .scope = SCOPE_SUBGROUP, .use = GLSL_CMAT_USE_A},
      {.rows = 16, .cols = 8, .element_type = GLSL_TYPE_INT8, .scope = SCOPE_SUBGROUP, .use = GLSL_CMAT_USE_B},
      {.rows = 8, .cols = 8, .element_type = GLSL_TYPE_INT, .scope = SCOPE_SUBGROUP, .use = GLSL_CMAT_USE_ACCUMULATOR},
   };
   nir_def *mat[3];
   for (unsigned i = 0; i < ARRAY_SIZE(mat); i++) {
      nir_variable *var = nir_local_variable_create(b.impl, glsl_cmat_type(&desc[i]), "matrix");
      mat[i] = &nir_build_deref_var(&b, var)->def;
      nir_cmat_construct(&b, mat[i], nir_imm_intN_t(&b, i == 2 ? INT32_MAX : 1,
                                                    i == 2 ? 32 : 8));
   }
   nir_cmat_muladd(&b, mat[2], mat[0], mat[1], mat[2],
                   .cmat_signed_mask = NIR_CMAT_A_SIGNED | NIR_CMAT_B_SIGNED);
   bool supported;
   NIR_PASS(_, b.shader, lco_lower_cooperative_matrix, &supported);
   unsigned mma = 0, add = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu)
            add += nir_instr_as_alu(instr)->op == nir_op_iadd;
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *op = nir_instr_as_intrinsic(instr);
         if (op->intrinsic == nir_intrinsic_mma_8816_loonggpu) {
            mma++;
            expect(nir_src_is_const(op->src[2]) &&
                   nir_src_comp_as_uint(op->src[2], 0) == 0 &&
                   nir_src_comp_as_uint(op->src[2], 1) == 0,
                   "both native accumulator words start at zero");
         }
      }
   }
   expect(supported && mma == 1 && add == 1, "8816 dot followed by a wrapping add");
   ralloc_free(b.shader);
}

void
test_coopmat_323216_native(void)
{
   const enum lg200_opcode opcodes[] = {
      LG200_OPCODE_V_MMA_323216_U8_U8_I32, LG200_OPCODE_V_MMA_323216_U8_I8_I32,
      LG200_OPCODE_V_MMA_323216_I8_U8_I32, LG200_OPCODE_V_MMA_323216_I8_I8_I32,
   };
   for (unsigned sign = 0; sign < ARRAY_SIZE(opcodes); ++sign) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &lco_nir_options,
                                                       "323216 mixed signedness");
      b.shader->info.cs.has_cooperative_matrix = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      const struct glsl_cmat_description desc[] = {
         { .rows = 32, .cols = 16, .element_type = GLSL_TYPE_UINT8,
           .scope = SCOPE_SUBGROUP, .use = GLSL_CMAT_USE_A },
         { .rows = 16, .cols = 32, .element_type = GLSL_TYPE_UINT8,
           .scope = SCOPE_SUBGROUP, .use = GLSL_CMAT_USE_B },
         { .rows = 32, .cols = 32, .element_type = GLSL_TYPE_UINT,
           .scope = SCOPE_SUBGROUP, .use = GLSL_CMAT_USE_ACCUMULATOR },
      };
      nir_def *mat[3];
      for (unsigned i = 0; i < ARRAY_SIZE(mat); ++i) {
         nir_variable *var = nir_local_variable_create(b.impl, glsl_cmat_type(&desc[i]), "matrix");
         mat[i] = &nir_build_deref_var(&b, var)->def;
         nir_cmat_construct(&b, mat[i], nir_imm_intN_t(&b, 0xfe - i, i == 2 ? 32 : 8));
      }
      nir_cmat_muladd(&b, mat[2], mat[0], mat[1], mat[2],
                      .cmat_signed_mask = (sign & 2 ? NIR_CMAT_A_SIGNED : 0) |
                                          (sign & 1 ? NIR_CMAT_B_SIGNED : 0));
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *value = nir_cmat_extract(&b, 32, mat[2], lane);
      nir_store_ssbo(&b, value, nir_imm_int(&b, 0), nir_ishl_imm(&b, lane, 2),
                     .write_mask = 1, .align_mul = 4);
      struct lco_binary binary = {0};
      expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS, binary.error);
      unsigned matches = 0;
      for (size_t i = 0; i < binary.instruction_count; ++i) {
         const struct lg200_instruction insn = {binary.code[2 * i], binary.code[2 * i + 1]};
         matches += lg200_validate_encoding(opcodes[sign], &insn);
      }
      expect(matches == 1, "one native 323216 opcode for each signedness combination");
      lco_binary_finish(&binary);
      ralloc_free(b.shader);
   }
}

/* Byte bounds are checked before loading the containing dword. Preserve
 * the element width through cooperative-matrix lowering so the last valid
 * byte of a non-word-sized SSBO remains readable with robustBufferAccess. */
static void
test_coopmat_byte_access(bool physical)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &lco_nir_options,
                                                  "cooperative matrix byte access");
   struct glsl_cmat_description desc = {.rows = 8, .cols = 16, .element_type = GLSL_TYPE_UINT8,
                                        .scope = SCOPE_SUBGROUP, .use = GLSL_CMAT_USE_A};
   b.shader->info.cs.has_cooperative_matrix = true;
   nir_variable *var = nir_local_variable_create(b.impl, glsl_cmat_type(&desc), "tile");
   nir_def *tile = &nir_build_deref_var(&b, var)->def;
   nir_def *ptr = physical
      ? nir_load_ssbo(&b, 1, 64, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                      .align_mul = 8)
      : nir_imm_ivec2(&b, 0, 3);
   nir_def *stride = nir_imm_int(&b, 19);
   nir_cmat_load(&b, tile, ptr, stride, .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   nir_cmat_store(&b, ptr, tile, stride, .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   bool supported;
   NIR_PASS(_, b.shader, lco_lower_cooperative_matrix, &supported);
   const nir_intrinsic_op load = physical ? nir_intrinsic_load_global : nir_intrinsic_load_ssbo;
   const nir_intrinsic_op store = physical ? nir_intrinsic_store_global : nir_intrinsic_store_ssbo;
   unsigned reads = 0, writes = 0, wrong_space = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *op = nir_instr_as_intrinsic(instr);
         if (op->intrinsic == load)
            reads += op->def.bit_size == 8;
         if (op->intrinsic == store)
            writes += op->src[0].ssa->bit_size == 8;
         if (physical && op->intrinsic == nir_intrinsic_load_ssbo)
            wrong_space += op->def.bit_size != 64;
         if (physical && op->intrinsic == nir_intrinsic_store_ssbo)
            wrong_space++;
      }
   }
   expect(supported && reads == desc.rows && writes == desc.rows && !wrong_space,
          "each matrix component reads and writes a byte in the pointer's address space");
   ralloc_free(b.shader);
}

void
test_coopmat_ssbo_byte_access(void)
{
   test_coopmat_byte_access(false);
   test_coopmat_byte_access(true);

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &lco_nir_options,
                                                  "cooperative matrix wide stride");
   const struct glsl_cmat_description desc = {
      .rows = 8, .cols = 16, .element_type = GLSL_TYPE_UINT8,
      .scope = SCOPE_SUBGROUP, .use = GLSL_CMAT_USE_A,
   };
   b.shader->info.cs.has_cooperative_matrix = true;
   nir_variable *var = nir_local_variable_create(b.impl, glsl_cmat_type(&desc), "tile");
   nir_def *tile = &nir_build_deref_var(&b, var)->def;
   const uint64_t address = 0x100000000;
   const uint64_t stride = 0x90000000;
   nir_cmat_load(&b, tile, nir_imm_int64(&b, address), nir_imm_int(&b, stride),
                 .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
   bool supported;
   NIR_PASS(_, b.shader, lco_lower_cooperative_matrix, &supported);
   expect(supported, "wide physical matrix stride lowers");
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_load_subgroup_invocation)
            continue;
         b.cursor = nir_before_instr(instr);
         nir_def_replace(nir_instr_def(instr), nir_imm_int(&b, 3));
      }
   }
   while (nir_opt_constant_folding(b.shader))
      ;
   unsigned row = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_global) {
            expect(nir_src_is_const(intr->src[0]) &&
                   nir_src_as_uint(intr->src[0]) == address + row * stride + 3,
                   "physical matrix address keeps carry above bit 31");
            row++;
         }
      }
   }
   expect(row == desc.rows, "all physical matrix rows were loaded");
   ralloc_free(b.shader);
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
   bool supported;
   NIR_PASS(_, b.shader, lco_lower_cooperative_matrix, &supported);
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_ERROR_UNSUPPORTED,
          "selection refuses a non-matrix dereference");
   ralloc_free(b.shader);
}
