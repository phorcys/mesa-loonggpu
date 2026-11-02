/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* dp4a selection tests. */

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
test_dp4a_encoding(void)
{
   char error[160];
   struct lg200_instruction encoding;

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } dp4a[] = {
      {LCO_OPCODE_V_DP4A_U8_U8_I32, 0x10380000},
      {LCO_OPCODE_V_DP4A_U8_I8_I32, 0x10384000},
      {LCO_OPCODE_V_DP4A_I8_U8_I32, 0x10388000},
      {LCO_OPCODE_V_DP4A_I8_I8_I32, 0x1038c000},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(dp4a); ++i) {
      struct lco_instr *instruction = lco_instr_create(dp4a[i].opcode);
      expect(instruction &&
                 lco_instr_set_def(instruction, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
                 lco_instr_set_src(instruction, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
                 lco_instr_set_src(instruction, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
                 lco_pack_instruction(instruction, &encoding, error,
                                      sizeof(error)),
             "pack a two-source 8-bit dot product");
      /* The low word carries the two packed sources and the destination, and
       * the extra scalar selector in LO[23:16] is zero: that names s0, which
       * the compute entry keeps at zero (the allocator reserves it; see
       * test_dp4a_isel).  Asserting the field rather than the whole word keeps
       * this from silently blessing a selector that points somewhere else. */
      expect(encoding.inst_lo == 0x04000100 &&
                 ((encoding.inst_lo >> 16) & 0xff) == 0 &&
                 (encoding.inst_hi & 0xffffc000) == dp4a[i].inst_hi,
             "dot product encodes two packed sources, an independent "
             "destination and the zero scalar selector");
      expect(instruction->num_srcs == 2 &&
                lco_opcode_infos[dp4a[i].opcode].two_address_src < 0,
             "dot product metadata has no disproven accumulator source");
      free(instruction);
   }
}

void
test_dp4a_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO dot product selection");
   nir_def *a =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *signed_a =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 1,
                     .component = 0, .dest_type = nir_type_int32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0 + 1);
   nir_def *packed_b = nir_imm_int(&b, 0x01010101);
   nir_def *acc1 = nir_f2i32(&b, nir_imm_float(&b, 1.0f));
   nir_def *acc2 = nir_f2i32(&b, nir_imm_float(&b, 2.0f));
   nir_def *acc3 = nir_f2i32(&b, nir_imm_float(&b, 3.0f));
   nir_def *signed_dot = nir_sdot_4x8_iadd(&b, signed_a, packed_b, acc1);
   nir_def *unsigned_dot = nir_udot_4x8_uadd(&b, a, packed_b, acc2);
   nir_def *mixed_dot = nir_sudot_4x8_iadd(&b, signed_a, packed_b, acc3);
   nir_store_output(
      &b, nir_vec4(&b, signed_dot, unsigned_dot, mixed_dot, signed_a),
      nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_VAR0);

   struct lco_program program = {0};
   char error[160] = {0};
   enum lco_status status = lco_select_program(
      b.shader, NULL, &program, error, sizeof(error));
   if (status != LCO_SUCCESS)
      fprintf(stderr, "dp4a select failed: %s\n", error);
   expect(status == LCO_SUCCESS,
          "select 8-bit dot products with single-use addends");
   expect(count_program_opcode(&program, LCO_OPCODE_V_DP4A_I8_I8_I32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_DP4A_U8_U8_I32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_DP4A_I8_U8_I32) == 1,
          "signed, unsigned, and mixed dot products select their forms");
   expect(count_program_opcode(&program, LCO_OPCODE_V_DP4A_U8_I8_I32) == 0,
          "the unsigned-signed form has no standard NIR counterpart");
   expect(count_program_opcode(&program, LCO_OPCODE_V_ADD_I32) == 3,
          "nonzero NIR dot addends use explicit vector integer adds");
   /* The graphics carrier hydrates the implicit scalar selector to zero by
    * itself, so a graphics shader must not pay for the slot. */
   unsigned graphics_zero_slot = 0;
   for (size_t b = 0; b < program.block_count; ++b) {
      const struct lco_block *block = program.blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i)
         graphics_zero_slot +=
            block->instructions[i]->opcode == LCO_OPCODE_S_MOV_IMM_B32 &&
            block->instructions[i]->defs[0].kind == LCO_INDEX_FIXED &&
            block->instructions[i]->defs[0].reg_class == LCO_REG_SGPR &&
            block->instructions[i]->defs[0].value == 0;
   }
   expect(graphics_zero_slot == 0,
          "a graphics dot product does not reserve the compute zero slot");
   lco_program_finish(&program);
   ralloc_free(b.shader);

   nir_builder production = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO production dot product lowering");
   nir_def *left =
      nir_load_input(&production, 1, 32, nir_imm_int(&production, 0),
                     .base = 0, .component = 0,
                     .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *right =
      nir_load_input(&production, 1, 32, nir_imm_int(&production, 0),
                     .base = 1, .component = 0,
                     .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0 + 1);
   nir_def *shared =
      nir_load_input(&production, 1, 32, nir_imm_int(&production, 0),
                     .base = 2, .component = 0,
                     .dest_type = nir_type_int32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0 + 2);
   nir_def *zero = nir_imm_int(&production, 0);
   nir_def *production_signed =
      nir_sdot_4x8_iadd(&production, left, right, zero);
   nir_def *production_unsigned =
      nir_udot_4x8_uadd(&production, left, right, zero);
   nir_def *production_mixed =
      nir_sudot_4x8_iadd(&production, left, right, shared);
   nir_store_output(
      &production,
      nir_vec4(&production, production_signed, production_unsigned,
               production_mixed, shared),
      nir_imm_int(&production, 0), .write_mask = 0xf,
      .src_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_VAR0);

   lco_preprocess_nir(production.shader);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   status = lco_select_program(production.shader, NULL, &program, error,
                               sizeof(error));
   if (status != LCO_SUCCESS)
      fprintf(stderr, "production dp4a select failed: %s\n", error);
   expect(status == LCO_SUCCESS,
          "preserve native packed dot products through production preprocessing");
   expect(count_program_opcode(&program, LCO_OPCODE_V_DP4A_I8_I8_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_DP4A_U8_U8_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_DP4A_I8_U8_I32) == 1,
          "production preprocessing retains every native LG200 packed dot form");
   expect(count_program_opcode(&program, LCO_OPCODE_V_ADD_I32) == 1,
          "only the nonzero production dot addend needs an explicit add");
   unsigned num_sgprs, num_vgprs;
   expect(lco_validate_program(&program, false, error, sizeof(error)) &&
             lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                  sizeof(error)) &&
             lco_validate_program(&program, true, error, sizeof(error)),
          "allocate native packed dots and explicit addend completion");
   lco_program_finish(&program);
   ralloc_free(production.shader);

   /* The compute carrier does not hydrate the implicit scalar selector, so the
    * entry has to zero s0 and the allocator has to keep the slot out of every
    * temporary.  A prelude that stages its result-store descriptor base in s0
    * leaves a non-zero selector in the field and every dot product reads the
    * wrong scalar source. */
   nir_builder compute = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO compute dot product slot");
   compute.shader->info.workgroup_size[0] = 32;
   nir_def *c_left = nir_load_ssbo(compute.shader ? &compute : &compute, 1, 32,
                                   nir_imm_int(&compute, 0),
                                   nir_imm_int(&compute, 0), .align_mul = 4);
   nir_def *c_right = nir_load_ssbo(&compute, 1, 32, nir_imm_int(&compute, 0),
                                    nir_imm_int(&compute, 4), .align_mul = 4);
   nir_def *c_dot = nir_udot_4x8_uadd(&compute, c_left, c_right,
                                      nir_imm_int(&compute, 0));
   nir_store_ssbo(&compute, c_dot, nir_imm_int(&compute, 0),
                  nir_imm_int(&compute, 8), .write_mask = 1, .align_mul = 4);

   struct lco_program compute_program = {0};
   memset(error, 0, sizeof(error));
   status = lco_select_program(compute.shader, NULL, &compute_program, error,
                               sizeof(error));
   if (status != LCO_SUCCESS)
      fprintf(stderr, "compute dp4a select failed: %s\n", error);
   expect(status == LCO_SUCCESS, "select a compute packed dot product");
   expect(count_program_opcode(&compute_program, LCO_OPCODE_V_DP4A_U8_U8_I32) ==
             1,
          "the compute dot product selects its packed form");

   unsigned zero_inits = 0, other_zero_writers = 0;
   for (size_t b = 0; b < compute_program.block_count; ++b) {
      const struct lco_block *block = compute_program.blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind != LCO_INDEX_FIXED ||
                def.reg_class != LCO_REG_SGPR || def.value != 0)
               continue;
            if (b == 0 && d == 0 &&
                instr->opcode == LCO_OPCODE_S_MOV_IMM_B32)
               ++zero_inits;
            else
               ++other_zero_writers;
         }
      }
   }
   expect(zero_inits == 1 && other_zero_writers == 0,
          "the compute entry zeroes the implicit scalar slot exactly once");
   expect(lco_validate_program(&compute_program, false, error, sizeof(error)),
          "the compute zero slot validates before allocation");
   unsigned compute_sgprs = 0, compute_vgprs = 0;
   expect(lco_assign_registers(&compute_program, &compute_sgprs,
                               &compute_vgprs, error, sizeof(error)),
          "allocate the compute dot product");
   unsigned s0_writers = 0;
   for (size_t b = 0; b < compute_program.block_count; ++b) {
      const struct lco_block *block = compute_program.blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            s0_writers += def.kind == LCO_INDEX_FIXED &&
                          def.reg_class == LCO_REG_SGPR && def.value == 0;
         }
      }
   }
   expect(s0_writers == 1,
          "the allocator never hands the zero slot to a temporary");
   lco_program_finish(&compute_program);
   ralloc_free(compute.shader);
}
