/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* SSBO selection tests. */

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

/* Defined in test_lco.c as non-static. */

void
test_ssbo_descriptor_modes(void)
{
   const struct lco_compile_options slot_options = {
      .frontend.ssbo_descriptor_indices_are_slots = true,
   };
   nir_builder slots = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO Gallium SSBO slots");
   (void)nir_load_ssbo(&slots, 1, 32, nir_imm_int(&slots, 0),
                       nir_imm_int(&slots, 0), .align_mul = 4);
   (void)nir_load_ssbo(&slots, 1, 32, nir_imm_int(&slots, 15),
                       nir_imm_int(&slots, 4), .align_mul = 4);
   (void)nir_get_ssbo_size(&slots, 32, nir_imm_int(&slots, 7));
   nir_scoped_memory_barrier(&slots, SCOPE_DEVICE, NIR_MEMORY_ACQ_REL,
                             nir_var_mem_ssbo);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(slots.shader, &slot_options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select Gallium SSBO slots and buffer memory barrier");
   expect(program.uses_ssbo, "the shader requests SSBO resources");
   lco_program_finish(&program);
   ralloc_free(slots.shader);

   nir_builder invalid = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO invalid Gallium SSBO slot");
   (void)nir_load_ssbo(&invalid, 1, 32, nir_imm_int(&invalid, 16),
                       nir_imm_int(&invalid, 0), .align_mul = 4);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(invalid.shader, &slot_options, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
          "Gallium SSBO slot 16 is rejected");
   lco_program_finish(&program);
   ralloc_free(invalid.shader);
}

void
test_ssbo_atomic_cmpswap_only_sets_uses_ssbo(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO compare-swap-only SSBO atomic");
   nir_def *descriptor = nir_imm_int(&b, 3);
   (void)nir_ssbo_atomic_swap(&b, 32, descriptor, nir_imm_int(&b, 0),
                              nir_imm_int(&b, 5), nir_imm_int(&b, 9),
                              .atomic_op = nir_atomic_op_cmpxchg);
   const struct lco_compile_options options = {
      .frontend.ssbo_descriptor_indices_are_slots = true,
   };
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS &&
             program.uses_ssbo,
          "a compare-swap-only SSBO atomic still marks the shader as using an SSBO");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_ssbo_atomic_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO PS SSBO atomics");
   nir_def *descriptor = nir_imm_int(&b, 2);
   nir_def *add = nir_ssbo_atomic(
      &b, 32, descriptor, nir_imm_int(&b, 0), nir_imm_int(&b, 3),
      .atomic_op = nir_atomic_op_iadd);
   nir_def *and_op = nir_ssbo_atomic(
      &b, 32, descriptor, nir_imm_int(&b, 4), nir_imm_int(&b, 0xf),
      .atomic_op = nir_atomic_op_iand);
   nir_def *bounded = nir_ssbo_atomic(
      &b, 32, descriptor, nir_imm_int(&b, 8), nir_imm_int(&b, 7),
      .atomic_op = nir_atomic_op_inc_wrap);
   nir_def *swapped = nir_ssbo_atomic_swap(
      &b, 32, descriptor, nir_imm_int(&b, 12), nir_imm_int(&b, 5),
      nir_imm_int(&b, 9),
      .atomic_op = nir_atomic_op_cmpxchg);
   (void)nir_ssbo_atomic(
      &b, 32, descriptor, nir_imm_int(&b, 16), nir_imm_int(&b, 2),
      .atomic_op = nir_atomic_op_isub);
   nir_store_output(
      &b, nir_vec4(&b, add, and_op, bounded, swapped), nir_imm_int(&b, 0),
      .write_mask = 0xf, .src_type = nir_type_uint32,
      .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_program program = {0};
   char error[160] = {0};
   const struct lco_compile_options slot_options = {
      .frontend.ssbo_descriptor_indices_are_slots = true,
   };
   expect(lco_select_program(b.shader, &slot_options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select reviewed PS SSBO atomics");
   lco_program_finish(&program);
   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, &slot_options, &binary) ==
             LCO_SUCCESS,
          "compile consecutive reviewed PS SSBO atomics with validated two-address VD operands");
   expect(binary.info.uses_ssbo,
          "compiled PS atomics retain SSBO resource metadata");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);

   nir_builder wide = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO PS 64-bit SSBO atomics");
   nir_def *wide_descriptor = nir_imm_int(&wide, 3);
   (void)nir_ssbo_atomic(&wide, 64, wide_descriptor, nir_imm_int(&wide, 0),
                         nir_imm_int64(&wide, 3),
                         .atomic_op = nir_atomic_op_iadd);
   (void)nir_ssbo_atomic(&wide, 64, wide_descriptor, nir_imm_int(&wide, 8),
                         nir_imm_int64(&wide, 3),
                         .atomic_op = nir_atomic_op_isub);
   (void)nir_ssbo_atomic(&wide, 64, wide_descriptor, nir_imm_int(&wide, 16),
                         nir_imm_int64(&wide, 3),
                         .atomic_op = nir_atomic_op_iand);
   (void)nir_ssbo_atomic(&wide, 64, wide_descriptor, nir_imm_int(&wide, 24),
                         nir_imm_int64(&wide, 3),
                         .atomic_op = nir_atomic_op_ior);
   (void)nir_ssbo_atomic(&wide, 64, wide_descriptor, nir_imm_int(&wide, 32),
                         nir_imm_int64(&wide, 3),
                         .atomic_op = nir_atomic_op_ixor);
   (void)nir_ssbo_atomic(&wide, 64, wide_descriptor, nir_imm_int(&wide, 40),
                         nir_imm_int64(&wide, 3),
                         .atomic_op = nir_atomic_op_xchg);
   (void)nir_ssbo_atomic(&wide, 64, wide_descriptor, nir_imm_int(&wide, 48),
                         nir_imm_int64(&wide, 3),
                         .atomic_op = nir_atomic_op_imin);
   (void)nir_ssbo_atomic(&wide, 64, wide_descriptor, nir_imm_int(&wide, 56),
                         nir_imm_int64(&wide, 3),
                         .atomic_op = nir_atomic_op_umin);
   (void)nir_ssbo_atomic(&wide, 64, wide_descriptor, nir_imm_int(&wide, 64),
                         nir_imm_int64(&wide, 3),
                         .atomic_op = nir_atomic_op_imax);
   (void)nir_ssbo_atomic(&wide, 64, wide_descriptor, nir_imm_int(&wide, 72),
                         nir_imm_int64(&wide, 3),
                         .atomic_op = nir_atomic_op_umax);
   (void)nir_ssbo_atomic(&wide, 64, wide_descriptor, nir_imm_int(&wide, 80),
                         nir_imm_int64(&wide, 3),
                         .atomic_op = nir_atomic_op_inc_wrap);
   (void)nir_ssbo_atomic(&wide, 64, wide_descriptor, nir_imm_int(&wide, 88),
                         nir_imm_int64(&wide, 3),
                         .atomic_op = nir_atomic_op_dec_wrap);
   (void)nir_ssbo_atomic_swap(
      &wide, 64, wide_descriptor, nir_imm_int(&wide, 96),
      nir_imm_int64(&wide, 5), nir_imm_int64(&wide, 9),
      .atomic_op = nir_atomic_op_cmpxchg);

   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(wide.shader, &slot_options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select every proven PS 64-bit SSBO atomic");
   lco_program_finish(&program);
   expect(lco_compile_shader_nir(wide.shader, &slot_options, &binary) ==
             LCO_SUCCESS,
          "compile all proven PS 64-bit atomics through two-address RA");
   expect(binary.info.uses_ssbo,
          "compiled 64-bit PS atomics retain SSBO resource metadata");
   lco_binary_finish(&binary);
   ralloc_free(wide.shader);

   /* LoongVK lowers a Vulkan descriptor to a byte offset in the descriptor
    * root, unlike Gallium's logical SSBO slot.  Exercise both widths through
    * that direct-root contract so a frontend cannot silently regress to slot
    * scaling. */
   nir_builder vulkan = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO Vulkan byte-root SSBO atomics");
   nir_def *root_descriptor = nir_imm_int(&vulkan, 0x140);
   (void)nir_ssbo_atomic(&vulkan, 32, root_descriptor,
                         nir_imm_int(&vulkan, 0), nir_imm_int(&vulkan, 1),
                         .atomic_op = nir_atomic_op_iadd);
   (void)nir_ssbo_atomic(&vulkan, 64, root_descriptor,
                         nir_imm_int(&vulkan, 8), nir_imm_int64(&vulkan, 1),
                         .atomic_op = nir_atomic_op_iadd);
   const struct lco_compile_options byte_root_options = {
      .frontend.ssbo_descriptor_indices_are_slots = false,
      .frontend.vulkan_descriptor_handles_are_indirect = true,
   };
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(vulkan.shader, &byte_root_options, &program,
                             error, sizeof(error)) == LCO_SUCCESS,
          "select Vulkan byte-root PS SSBO atomics without slot scaling");
   lco_program_finish(&program);
   expect(lco_compile_shader_nir(vulkan.shader, &byte_root_options, &binary) ==
             LCO_SUCCESS && binary.info.uses_ssbo,
          "compile Vulkan byte-root PS SSBO atomics");
   lco_binary_finish(&binary);
   ralloc_free(vulkan.shader);

   /* vertexPipelineStoresAndAtomics advertises the atomic forms too, and CTS
    * has a _vertex variant of every glsl.atomic_operations row. */
   nir_builder vs = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO vertex SSBO atomic");
   (void)nir_ssbo_atomic(&vs, 32, nir_imm_int(&vs, 0), nir_imm_int(&vs, 0),
                         nir_imm_int(&vs, 1),
                         .atomic_op = nir_atomic_op_iadd);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(vs.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "vertex SSBO atomics select through the graphics buffer carrier");
   lco_program_finish(&program);
   ralloc_free(vs.shader);

   nir_builder narrow = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO narrow SSBO atomic gate");
   (void)nir_ssbo_atomic(&narrow, 16, nir_imm_int(&narrow, 0),
                         nir_imm_int(&narrow, 0),
                         nir_imm_intN_t(&narrow, 1, 16),
                         .atomic_op = nir_atomic_op_iadd);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(narrow.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
          "sub-dword SSBO atomics remain fail-closed");
   lco_program_finish(&program);
   ralloc_free(narrow.shader);

   nir_builder misaligned = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO misaligned 64-bit SSBO atomic gate");
   (void)nir_ssbo_atomic(&misaligned, 64, nir_imm_int(&misaligned, 0),
                         nir_imm_int(&misaligned, 4),
                         nir_imm_int64(&misaligned, 1),
                         .atomic_op = nir_atomic_op_iadd);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(misaligned.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
          "misaligned 64-bit SSBO atomics remain fail-closed");
   lco_program_finish(&program);
   ralloc_free(misaligned.shader);
}

void
test_ssbo_flat_atomic_isel(void)
{
   static const nir_atomic_op operations[] = {
      nir_atomic_op_iadd,     nir_atomic_op_isub,
      nir_atomic_op_iand,     nir_atomic_op_ior,
      nir_atomic_op_ixor,     nir_atomic_op_xchg,
      nir_atomic_op_imin,     nir_atomic_op_umin,
      nir_atomic_op_imax,     nir_atomic_op_umax,
      nir_atomic_op_inc_wrap, nir_atomic_op_dec_wrap,
      nir_atomic_op_cmpxchg,
   };
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO dynamic PS SSBO flat atomics");
   nir_def *descriptor = nir_imm_int(&b, 0x40);
   nir_def *byte_offset =
      nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   for (unsigned i = 0; i < ARRAY_SIZE(operations); ++i) {
      if (operations[i] == nir_atomic_op_cmpxchg) {
         (void)nir_ssbo_atomic_swap(
            &b, 32, descriptor, byte_offset, nir_imm_int(&b, 5),
            nir_imm_int(&b, 9), .atomic_op = operations[i]);
         (void)nir_ssbo_atomic_swap(
            &b, 64, descriptor, byte_offset, nir_imm_int64(&b, 5),
            nir_imm_int64(&b, 9), .atomic_op = operations[i]);
      } else {
         (void)nir_ssbo_atomic(&b, 32, descriptor, byte_offset,
                               nir_imm_int(&b, 3),
                               .atomic_op = operations[i]);
         (void)nir_ssbo_atomic(&b, 64, descriptor, byte_offset,
                               nir_imm_int64(&b, 3),
                               .atomic_op = operations[i]);
      }
   }

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select every reviewed dynamic 32/64-bit SSBO atomic through flat addressing");
   unsigned base_extractions = 0;
   for (size_t b = 0; b < program.block_count; b++) {
      const struct lco_block *block = program.blocks[b];
      for (size_t i = 0; i < block->instruction_count; i++) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->opcode == LCO_OPCODE_S_BFE_U32 &&
             instr->srcs[1].kind == LCO_INDEX_CONSTANT &&
             instr->srcs[1].value == 0 &&
             instr->srcs[2].kind == LCO_INDEX_CONSTANT &&
             instr->srcs[2].value == 16)
            base_extractions++;
      }
   }
   expect(base_extractions == 2 * ARRAY_SIZE(operations),
          "flat atomics extract the address high bits without the descriptor stride");
   lco_program_finish(&program);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile and pack every reviewed dynamic 32/64-bit flat atomic");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);

   nir_builder large = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO large constant PS SSBO flat atomic");
   (void)nir_ssbo_atomic(&large, 32, nir_imm_int(&large, 0x40),
                         nir_imm_int(&large, 0x1000), nir_imm_int(&large, 1),
                         .atomic_op = nir_atomic_op_iadd);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(large.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "constant SSBO atomic beyond UO12 uses an absolute flat address");
   lco_program_finish(&program);
   ralloc_free(large.shader);
}

void
test_ssbo_scope_gates(void)
{
   char error[160] = {0};
   struct lco_program program = {0};

   nir_builder unaligned = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO unaligned SSBO gate");
   (void)nir_load_ssbo(&unaligned, 1, 32, nir_imm_int(&unaligned, 0),
                       nir_imm_int(&unaligned, 2), .align_mul = 1);
   memset(&program, 0, sizeof(program));
   expect(lco_select_program(unaligned.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
           "unaligned SSBO byte offsets remain gated");
   lco_program_finish(&program);
   ralloc_free(unaligned.shader);

   /* A non-contiguous write mask is not gated: the selector splits it
    * into maximal contiguous runs and emits one hardware store per run
    * (piglit arb_shader_storage_buffer_object@layout-std430-write-shader
    * exercises "v3a[0].xz").  The mask 0x5 must therefore compile. */
   nir_builder mask = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO SSBO mask split");
   nir_store_ssbo(&mask, nir_imm_ivec4(&mask, 1, 2, 3, 4),
                  nir_imm_int(&mask, 0), nir_imm_int(&mask, 0),
                  .write_mask = 0x5, .align_mul = 4);
   memset(&program, 0, sizeof(program));
   expect(lco_select_program(mask.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "noncontiguous SSBO write masks split into contiguous runs");
    lco_program_finish(&program);
    ralloc_free(mask.shader);
}

void
test_ssbo_dynamic_addressing(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO dynamic SSBO addressing");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *dynamic_offset = nir_load_interpolated_input(
      &b, 1, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *uniform_descriptor = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 4),
      .align_mul = 4, .range = 4);
   nir_def *large_offset = nir_imm_int(&b, 0x2000);
   nir_def *uniform_offset =
      nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   uniform_offset = nir_ishl(&b, uniform_offset, nir_imm_int(&b, 4));

   nir_def *dynamic = nir_load_ssbo(
      &b, 1, 32, nir_imm_int(&b, 0x80), dynamic_offset, .align_mul = 4);
   nir_def *uniform_dynamic = nir_load_ssbo(
      &b, 4, 32, nir_imm_int(&b, 0x80), uniform_offset, .align_mul = 4);
   nir_def *indexed = nir_load_ssbo(&b, 1, 32, uniform_descriptor,
                                    nir_imm_int(&b, 0), .align_mul = 4);
   nir_def *large = nir_load_ssbo(&b, 2, 32, nir_imm_int(&b, 0x80),
                                  large_offset, .align_mul = 4);
   nir_store_ssbo(&b, nir_vec4(&b, nir_channel(&b, uniform_dynamic, 0),
                               dynamic, indexed,
                               nir_channel(&b, large, 1)),
                  nir_imm_int(&b, 0x80), nir_imm_int(&b, 0),
                  .write_mask = 0xf, .align_mul = 4);

   struct lco_program program = {0};
   struct lco_binary binary;
   char error[160] = {0};
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile dynamic SSBO descriptor indexing through tuple-aware RA");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);

   nir_builder bad = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO unaligned dynamic gate");
   nir_def *bad_bary = nir_load_barycentric_pixel(
      &bad, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *bad_offset = nir_load_interpolated_input(
      &bad, 1, 32, bad_bary, nir_imm_int(&bad, 0), .base = 0,
      .component = 0, .dest_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_COL0);
   (void)nir_load_ssbo(&bad, 1, 32, nir_imm_int(&bad, 0x80), bad_offset,
                       .align_mul = 1);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(bad.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
          "dynamic offsets without 4-byte alignment stay gated");
   lco_program_finish(&program);
   ralloc_free(bad.shader);
}
