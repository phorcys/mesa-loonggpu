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

/* Defined in test_lco.c. */
unsigned count_program_opcode(const struct lco_program *program,
                              enum lco_opcode opcode);
unsigned count_gs_cut_payload_resets(const struct lco_program *program,
                                     unsigned sep_register);
unsigned count_emit_vertex(nir_shader *shader);

void
test_ubo_descriptor_modes(void)
{
   nir_builder slots = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO Gallium UBO slots");
   (void)nir_load_ubo(&slots, 1, 32, nir_imm_int(&slots, 0),
                      nir_imm_int(&slots, 0), .align_mul = 4, .range = 4);
   (void)nir_load_ubo(&slots, 1, 32, nir_imm_int(&slots, 1),
                      nir_imm_int(&slots, 0), .align_mul = 4, .range = 4);
   (void)nir_load_ubo(&slots, 1, 32, nir_imm_int(&slots, 12),
                      nir_imm_int(&slots, 0), .align_mul = 4, .range = 4);

   const struct lco_compile_options slot_options = {
      .frontend.ubo_descriptor_indices_are_slots = true,
   };
   struct lco_program program = {0};
   struct lco_binary binary;
   char error[160] = {0};
   expect(lco_select_program(slots.shader, &slot_options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select Gallium UBO slots 0, 1, and 12");
   const uint32_t expected_offsets[] = {
      0,
      LCO_ABI_FS_UBO_DESCRIPTOR_OFFSET,
      LCO_ABI_FS_UBO_DESCRIPTOR_OFFSET +
         11 * LCO_ABI_UBO_DESCRIPTOR_STRIDE,
   };
   unsigned descriptor = 0;
   for (size_t b = 0; b < program.block_count; ++b) {
      for (size_t i = 0; i < program.blocks[b]->instruction_count; ++i) {
         const struct lco_instr *instr = program.blocks[b]->instructions[i];
         if (instr->opcode != LCO_OPCODE_LOAD_S_FLAT_W4)
            continue;
         expect(descriptor < ARRAY_SIZE(expected_offsets) &&
                   instr->srcs[2].kind == LCO_INDEX_CONSTANT &&
                   instr->srcs[2].value == expected_offsets[descriptor],
                "Gallium UBO slots map to the packed FS descriptor table");
         descriptor++;
      }
   }
   expect(descriptor == ARRAY_SIZE(expected_offsets),
          "each Gallium UBO slot emits one descriptor load");
   lco_program_finish(&program);
   ralloc_free(slots.shader);

   /* The geometry stage has a constant root of its own, so its UBO table
    * has its own constant-root-relative base.  Before it existed the GS fell
    * back to the fragment base and slot 1 read argument + 0x1ce4 + 0x14b0 =
    * 0x3194, i.e. the middle of the fragment SSBO table: a storage record
    * interpreted as a uniform-block descriptor. */
   nir_builder gs_slots = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options, "LCO Gallium GS UBO slots");
   gs_slots.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   gs_slots.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   gs_slots.shader->info.gs.vertices_in = 3;
   gs_slots.shader->info.gs.vertices_out = 3;
   gs_slots.shader->info.gs.invocations = 1;
   gs_slots.shader->info.gs.active_stream_mask = 1;
   nir_def *gs_ubo =
      nir_load_ubo(&gs_slots, 1, 32, nir_imm_int(&gs_slots, 1),
                   nir_imm_int(&gs_slots, 0), .align_mul = 4, .range = 4);
   nir_store_output(&gs_slots, gs_ubo, nir_imm_int(&gs_slots, 0),
                    .write_mask = 0x1, .src_type = nir_type_uint32,
                    .io_semantics.location = VARYING_SLOT_VAR0);
   nir_emit_vertex(&gs_slots, 0);
   nir_end_primitive(&gs_slots, 0);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(gs_slots.shader, &slot_options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select a GS Gallium UBO slot");
   {
      bool saw_gs_descriptor = false;
      for (size_t b = 0; b < program.block_count; ++b) {
         for (size_t i = 0; i < program.blocks[b]->instruction_count; ++i) {
            const struct lco_instr *instr =
               program.blocks[b]->instructions[i];
            if (instr->opcode == LCO_OPCODE_LOAD_S_FLAT_W4 &&
                instr->srcs[2].kind == LCO_INDEX_CONSTANT &&
                instr->srcs[2].value == LCO_ABI_GS_UBO_DESCRIPTOR_OFFSET)
               saw_gs_descriptor = true;
         }
      }
      expect(saw_gs_descriptor,
             "a GS UBO slot maps to the GS descriptor table base");
   }
   lco_program_finish(&program);
   ralloc_free(gs_slots.shader);

   nir_builder invalid = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO invalid Gallium UBO slot");
   (void)nir_load_ubo(&invalid, 1, 32, nir_imm_int(&invalid, 13),
                      nir_imm_int(&invalid, 0), .align_mul = 4, .range = 4);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(invalid.shader, &slot_options, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED &&
             strstr(error, "packed table") != NULL,
          "Gallium UBO slot 13 is rejected without consuming an offset");
   lco_program_finish(&program);
   ralloc_free(invalid.shader);

   nir_builder dynamic_raw = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO dynamic raw UBO descriptor");
   nir_def *raw_offset =
      nir_load_push_constant(&dynamic_raw, 1, 32, nir_imm_int(&dynamic_raw, 0));
   (void)nir_load_ubo(&dynamic_raw, 1, 32, raw_offset,
                      nir_imm_int(&dynamic_raw, 0), .align_mul = 4, .range = 4);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(dynamic_raw.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select a dynamic raw UBO descriptor offset");
   expect(count_program_opcode(&program, LCO_OPCODE_S_ADD_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_SUB_IMM_I32) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_S_MUL_IMM_I32) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_S_ADD_IMM_I32) == 0 &&
             count_program_opcode(
                &program, LCO_OPCODE_P_PARALLELCOPY_S2) == 1,
          "dynamic raw UBO descriptor adds its byte offset and packs the address pair");
   lco_program_finish(&program);
   expect(lco_compile_shader_nir(dynamic_raw.shader, NULL, &binary) ==
             LCO_SUCCESS,
          "compile a dynamic raw UBO descriptor through tuple-aware RA");
   lco_binary_finish(&binary);
   ralloc_free(dynamic_raw.shader);

   nir_builder dynamic_offset = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO dynamic UBO byte offset");
   nir_def *byte_offset = nir_load_push_constant(
      &dynamic_offset, 1, 32, nir_imm_int(&dynamic_offset, 0), .range = 4);
   (void)nir_load_ubo(&dynamic_offset, 1, 32,
                      nir_imm_int(&dynamic_offset, 0x40), byte_offset,
                      .align_mul = 4, .range = 4);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(dynamic_offset.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "materialize an SGPR dynamic UBO byte offset for load_v_buff");
   expect(count_program_opcode(&program, LCO_OPCODE_LOAD_V_BUFF_B32) == 1,
          "dynamic UBO byte offset uses the reviewed VGPR buffer load");
   lco_program_finish(&program);
   ralloc_free(dynamic_offset.shader);

   nir_builder dynamic_slot = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO dynamic Gallium UBO slot");
   nir_def *slot =
      nir_load_push_constant(&dynamic_slot, 1, 32, nir_imm_int(&dynamic_slot, 0));
   (void)nir_load_ubo(&dynamic_slot, 1, 32, slot,
                      nir_imm_int(&dynamic_slot, 0), .align_mul = 4, .range = 4);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(dynamic_slot.shader, &slot_options, &program,
                             error, sizeof(error)) == LCO_SUCCESS,
          "select a dynamic Gallium UBO slot");
   expect(count_program_opcode(&program, LCO_OPCODE_S_ADD_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_SUB_IMM_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_MUL_IMM_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_ADD_IMM_I32) == 1 &&
             count_program_opcode(
                &program, LCO_OPCODE_P_PARALLELCOPY_S2) == 1,
          "dynamic Gallium UBO slot maps through the packed table and address tuple");
   lco_program_finish(&program);
   expect(lco_compile_shader_nir(dynamic_slot.shader, &slot_options,
                                 &binary) == LCO_SUCCESS,
          "compile a dynamic Gallium UBO slot through tuple-aware RA");
   lco_binary_finish(&binary);
   ralloc_free(dynamic_slot.shader);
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
   expect(count_program_opcode(&program, LCO_OPCODE_LOAD_S_BUFF_W1) == 1,
          "the distant component uses the scalar buffer row");

   bool saw_offset = false;
   for (size_t blk = 0; blk < program.block_count; ++blk) {
      const struct lco_block *block = program.blocks[blk];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->opcode != LCO_OPCODE_LOAD_S_BUFF_W1)
            continue;
         if (instr->srcs[4].kind == LCO_INDEX_CONSTANT &&
             instr->srcs[4].value == (uint32_t)offset)
            saw_offset = true;
      }
   }
   expect(saw_offset, "the 20-bit constant offset reaches the instruction");

   /* The packer is the last line of defence: the row has to encode, and the
    * field it writes really is 20 bits wide. */
   struct lco_binary binary;
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS &&
             binary.completed_stage == LCO_COMPILE_STAGE_PACK,
          "the 20-bit offset packs into the scalar buffer row");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}
