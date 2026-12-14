/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* UBO selection tests. */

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

void
test_ubo_select_table(void)
{
   const uint32_t keys[] = {0, 3, 6, 11, 12, UINT32_MAX};
   for (unsigned t = 0; t < ARRAY_SIZE(keys); t++) {
      const unsigned stride = t % 2 ? 32 : 16;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &lco_nir_options, "UBO table and parallel nonzero test");
      nir_def *index = nir_load_sample_id(&b);
      nir_def *buf = nir_imm_int(&b, 0);
      nir_def *acc = nir_imm_int(&b, 0);
      nir_def *nz = nir_ine_imm(&b, acc, 0);
      for (unsigned i = 0; i < 9; i++) {
         nir_def *test = nir_ieq_imm(&b, index, i + 3);
         nir_def *v = nir_load_ubo(&b, 4, 32, buf, nir_imm_int(&b, stride * i),
                                    .align_mul = 16, .range_base = stride * i, .range = 16);
         nir_def *sum = nir_ior(&b, acc, nir_channel(&b, v, 2));
         acc = nir_bcsel(&b, test, sum, acc);
         nz = nir_bcsel(&b, test, nir_ine_imm(&b, sum, 0), nz);
      }
      nir_intrinsic_instr *store = nir_store_output(
         &b, nir_vec2(&b, acc, nir_b2i32(&b, nz)), buf, .write_mask = 3,
         .src_type = nir_type_uint32, .io_semantics.location = FRAG_RESULT_DATA0);
      nir_opt_copy_prop(b.shader);
      expect(nir_shader_alu_pass(b.shader, lco_fold_ubo_table, nir_metadata_control_flow, NULL),
             "fold indexed select chain");
      nir_opt_dce(b.shader);
      b.cursor = nir_before_instr(nir_def_instr(index));
      nir_def_replace(index, nir_imm_int(&b, keys[t]));
      nir_opt_constant_folding(b.shader);
      unsigned loads = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_load_ubo)
               continue;
            nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
            unsigned addr = nir_src_as_uint(load->src[1]);
            expect(addr <= 8 * stride + 8 && addr % stride == 8 && load->def.num_components == 1,
                   "speculative address stays on a table component");
            b.cursor = nir_before_instr(instr);
            nir_def_replace(&load->def, nir_imm_int(&b, addr));
            loads++;
         }
      }
      expect(loads == 1, "integer and boolean results share one load");
      nir_opt_constant_folding(b.shader);
      unsigned row = keys[t] - 3;
      expect(nir_src_comp_as_uint(store->src[0], 0) == (row < 9 ? row * stride + 8 : 0) &&
             nir_src_comp_as_uint(store->src[0], 1) == (row < 9),
             "selected word and nonzero test agree on hits and misses");
      ralloc_free(b.shader);
   }
}

/* Materialize a legal address after lowering. A consumer may rely on both
 * the range and the alignment of every byte it fetches. */
void
test_ubo_dynamic_address_contract(void)
{
   for (unsigned index = 0; index < 4; ++index) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &lco_nir_options, "indexed UBO dvec2");
      nir_def *input = nir_load_local_invocation_index(&b);
      nir_def *offset = nir_iadd_imm(&b, nir_imul_imm(&b, input, 16), 4);
      nir_def *value = nir_load_ubo(&b, 2, 64, nir_imm_int(&b, 0), offset,
                                    .align_mul = 16, .align_offset = 4,
                                    .range_base = 4, .range = 64);
      nir_intrinsic_instr *output = nir_store_shared(
         &b, value, nir_imm_int(&b, 0), .write_mask = 3, .align_mul = 16);
      nir_shader_instructions_pass(b.shader, lco_split_wide_ubo_loads,
                                   nir_metadata_control_flow, NULL);
      b.cursor = nir_before_instr(nir_def_instr(input));
      nir_def_replace(input, nir_imm_int(&b, index));
      nir_opt_constant_folding(b.shader);

      nir_foreach_block(block, b.impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
            if (load->intrinsic != nir_intrinsic_load_ubo)
               continue;
            unsigned address = nir_src_as_uint(load->src[1]);
            unsigned size = load->def.num_components * sizeof(uint64_t);
            unsigned base = nir_intrinsic_range_base(load);
            expect(address >= base && address + size <= base + nir_intrinsic_range(load),
                   "downstream UBO range covers the actual bytes read");
            expect(address % nir_intrinsic_align_mul(load) == nir_intrinsic_align_offset(load),
                   "downstream UBO alignment holds at the actual address");
            b.cursor = nir_before_instr(instr);
            nir_def *components[NIR_MAX_VEC_COMPONENTS];
            for (unsigned c = 0; c < load->def.num_components; ++c)
               components[c] = nir_imm_int64(&b, address + c * sizeof(uint64_t));
            nir_def_replace(&load->def, nir_vec(&b, components, load->def.num_components));
         }
      }
      nir_opt_constant_folding(b.shader);
      for (unsigned c = 0; c < 2; ++c)
         expect(nir_src_comp_as_uint(output->src[0], c) == 4 + index * 16 + c * 8,
                "each result comes from its indexed UBO component");
      ralloc_free(b.shader);
   }
}

void
test_ubo_uniform_dynamic_row(void)
{
   for (unsigned c = 0; c < 3; ++c) {
      const unsigned align_offset = c == 1 ? 4 : 0;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &lco_nir_options, "uniform dynamic UBO row");
      nir_def *group = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *offset = nir_iadd_imm(&b, nir_ishl_imm(&b, group, 4), align_offset);
      nir_def *value = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), offset,
                                    .align_mul = 16, .align_offset = align_offset,
                                    .range_base = align_offset, .range = 64);
      nir_store_shared(&b, value, nir_imm_int(&b, 0), .write_mask = 0xf,
                       .align_mul = 16);
      const struct lco_compile_options options = {.scalar_ubo_rows = c == 2};
      struct lco_program program = {0};
      char error[192] = {0};
      expect(lco_select_program(b.shader, &options, &program, error, sizeof(error)) ==
                LCO_SUCCESS, error);
      unsigned rows = 0, words = 0;
      for (size_t j = 0; j < program.block_count; ++j) {
         const struct lco_block *block = program.blocks[j];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            rows += block->instructions[i]->opcode == LCO_OPCODE_LOAD_S_BUFF_W4;
            words += block->instructions[i]->opcode == LCO_OPCODE_LOAD_S_BUFF_W1;
         }
      }
      expect(rows == (c == 0 ? 1 : 0) && words == (c == 0 ? 0 : 4),
             "use a wide scalar read only for a complete aligned dynamic row");
      lco_program_finish(&program);
      ralloc_free(b.shader);
   }
}

/* A volatile word may change between observations. Immutable words retain
 * their address-derived value, including the last word of a short binding. */
void
test_ubo_window_read_values(void)
{
   for (unsigned words = 1; words <= 4; ++words) {
      for (unsigned volatile_mask = 0; volatile_mask < (1u << words); ++volatile_mask) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &lco_nir_options, "UBO window reads");
         nir_def *values[4];
         for (unsigned i = 0; i < words; ++i) {
            unsigned access = volatile_mask & BITFIELD_BIT(i) ? ACCESS_VOLATILE : 0;
            values[i] = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                     nir_imm_int(&b, i * 4), .align_mul = 4,
                                     .range_base = i * 4, .range = 4, .access = access);
         }
         nir_intrinsic_instr *output = nir_store_shared(
            &b, nir_vec(&b, values, words), nir_imm_int(&b, 0),
            .write_mask = BITFIELD_MASK(words), .align_mul = 4);
         lco_merge_ubo_vec4_loads(b.shader);
         unsigned observations = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
               unsigned first;
               if (load->intrinsic == nir_intrinsic_load_ubo)
                  first = nir_src_as_uint(load->src[1]) / 4;
               else if (load->intrinsic == nir_intrinsic_load_ubo_vec4)
                  first = (nir_intrinsic_base(load) + nir_src_as_uint(load->src[1])) * 4 +
                          nir_intrinsic_component(load);
               else
                  continue;
               expect(first + load->num_components <= words,
                      "the read fits the descriptor");
               unsigned generation = nir_intrinsic_access(load) & ACCESS_VOLATILE
                                        ? ++observations : 0;
               b.cursor = nir_before_instr(instr);
               nir_def *read[4];
               for (unsigned c = 0; c < load->num_components; ++c)
                  read[c] = nir_imm_int(&b, generation * words + first + c);
               nir_def_replace(&load->def, nir_vec(&b, read, load->num_components));
            }
         }
         nir_opt_constant_folding(b.shader);
         unsigned observed = 0;
         for (unsigned i = 0; i < words; ++i) {
            unsigned generation = volatile_mask & BITFIELD_BIT(i) ? ++observed : 0;
            expect(nir_src_comp_as_uint(output->src[0], i) == generation * words + i,
                   "each UBO word retains its value and volatile observation");
         }
         ralloc_free(b.shader);
      }
   }
}

/* The scalar-memory rows encode a 20-bit constant offset: the field is UO20
 * and every load_s_{flat,buff} form adds a 20-bit offset to its address.  A
 * uniform-block load can therefore sit well inside the block and still need
 * the wide field, and selection and packing have to agree on the width: a
 * 16-bit cap in either one refuses a legal address. */
void
test_ubo_scalar_offset_beyond_16_bits(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO UBO 20-bit offset");
   /* Past the 16-bit window, well inside the 20-bit one. */
   const int offset = 70000;
   nir_def *value = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                                 nir_imm_int(&b, offset), .align_mul = 4,
                                 .range = 4);
   nir_store_output(&b, value, nir_imm_int(&b, 0), .write_mask = 1,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_program program = {0};
   char error[160] = {0};
   enum lco_status status =
      lco_select_program(b.shader, NULL, &program, error, sizeof(error));
   if (status != LCO_SUCCESS)
      fprintf(stderr, "20-bit UBO offset select failed: %s\n", error);
   expect(status == LCO_SUCCESS,
          "select a UBO load 70000 bytes into the block");

   struct lco_binary binary;
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS &&
             binary.completed_stage == LCO_COMPILE_STAGE_PACK,
          "the 20-bit offset packs into the scalar buffer row");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_robust_ubo_constant_end_address(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "robust UBO constant end address");
   nir_def *value = nir_load_ubo(&b, 2, 32, nir_imm_int(&b, 0),
                                 nir_imm_int(&b, UINT32_MAX - 3),
                                 .align_mul = 4, .range = 8);
   nir_store_output(&b, nir_pad_vector_imm_int(&b, value, 0, 4),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_DATA0);

   const struct lco_compile_options options = {
      .pipeline.robust_ubo_access = true,
   };
   struct lco_program program = {0};
   char error[160] = {0};
   enum lco_status status = lco_select_program(b.shader, &options, &program,
                                                error, sizeof(error));
   if (status != LCO_SUCCESS)
      fprintf(stderr, "robust UBO constant end address: %s\n", error);
   expect(status == LCO_SUCCESS, "select a robust UBO load across 32-bit wrap");

   unsigned loads = 0;
   for (size_t bi = 0; bi < program.block_count; ++bi) {
      const struct lco_block *block = program.blocks[bi];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const enum lco_opcode op = block->instructions[i]->opcode;
         loads += op == LCO_OPCODE_LOAD_V_BUFF_B32;
         expect(op != LCO_OPCODE_V_ADD_U32,
                "constant byte ends need no runtime address add");
      }
   }
   expect(loads == 1, "the wrapped word never emits a buffer read");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}
