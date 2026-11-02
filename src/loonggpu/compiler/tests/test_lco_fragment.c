/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Fragment-stage selection tests. */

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

static void
expect_fragment_mrt_routes(const struct lco_program *program,
                           unsigned target_count)
{
   unsigned writes = 0;
   unsigned terminators = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->opcode == LCO_OPCODE_SIOWRROT_IMM) {
            const unsigned target = writes / 2;
            const unsigned channel = writes % 2;
            expect(instr->num_srcs == 5 &&
                      instr->srcs[1].kind == LCO_INDEX_CONSTANT &&
                      instr->srcs[1].value == 1 &&
                      instr->srcs[2].kind == LCO_INDEX_CONSTANT &&
                      instr->srcs[2].value == 2 &&
                      instr->srcs[3].kind == LCO_INDEX_CONSTANT &&
                      instr->srcs[3].value == (target << 8) &&
                      instr->srcs[4].kind == LCO_INDEX_CONSTANT &&
                      instr->srcs[4].value == channel,
                   "fragment MRT uses target-major SIO1 immediate routing");
            writes++;
         } else if (instr->opcode == LCO_OPCODE_SIOEXPORT) {
            expect(instr->num_srcs == 2 &&
                      instr->srcs[0].kind == LCO_INDEX_CONSTANT &&
                      instr->srcs[0].value == 1 &&
                      instr->srcs[1].kind == LCO_INDEX_CONSTANT &&
                      instr->srcs[1].value == target_count * 2,
                   "fragment MRT terminator covers every packed target");
            terminators++;
         }
      }
   }
   expect(writes == target_count * 2 && terminators == 1,
          "fragment MRT emits two routed half2 writes and one terminator per target set");
   expect(program->fragment_output_slots == target_count &&
             program->export_channels == target_count * 2,
          "fragment MRT selection records the highest output slot");
}

void
test_fragment_mrt_output(void)
{
   for (unsigned target_count = 2; target_count <= 4; target_count += 2) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO MRT%u output",
         target_count);
      for (unsigned target = 0; target < target_count; ++target) {
         nir_store_output(
            &b,
            nir_imm_vec4(&b, target == 0, target == 1, target == 2,
                         target == 3),
            nir_imm_int(&b, 0), .write_mask = 0xf,
            .src_type = nir_type_float32,
            .io_semantics.location = FRAG_RESULT_DATA0 + target);
      }

      struct lco_program program = {0};
      char error[160] = {0};
      expect(lco_select_program(b.shader, NULL, &program, error,
                                sizeof(error)) == LCO_SUCCESS,
             "select explicit LG200 MRT outputs");
      expect_fragment_mrt_routes(&program, target_count);
      lco_program_finish(&program);
      ralloc_free(b.shader);
   }

   nir_builder broadcast = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO gl_FragColor MRT2");
   nir_store_output(&broadcast,
                    nir_imm_vec4(&broadcast, 0.25f, 0.5f, 0.75f, 1.0f),
                    nir_imm_int(&broadcast, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   const struct lco_compile_options broadcast_options = {
      .target.fragment_output_count = 2,
   };
   struct lco_program broadcast_program = {0};
   char error[160] = {0};
   expect(lco_select_program(broadcast.shader, &broadcast_options,
                             &broadcast_program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select legacy fragment color broadcast for two LG200 targets");
   expect_fragment_mrt_routes(&broadcast_program, 2);
   lco_program_finish(&broadcast_program);

   struct lco_binary broadcast_binary;
   expect(lco_compile_shader_nir(broadcast.shader, &broadcast_options,
                                 &broadcast_binary) == LCO_SUCCESS &&
             broadcast_binary.info.fragment_output_slots == 2,
          "compiled MRT metadata preserves the two fragment output slots");
   lco_binary_finish(&broadcast_binary);
   ralloc_free(broadcast.shader);

   nir_builder dual_pair = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO dual-source output pair");
   nir_store_output(
      &dual_pair, nir_imm_vec4(&dual_pair, 0.125f, 0.25f, 0.5f, 1.0f),
      nir_imm_int(&dual_pair, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR,
      .io_semantics.dual_source_blend_index = 0);
   nir_store_output(
      &dual_pair, nir_imm_vec4(&dual_pair, 0.5f, 0.25f, 0.125f, 1.0f),
      nir_imm_int(&dual_pair, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR,
      .io_semantics.dual_source_blend_index = 1);
   struct lco_program dual_pair_program = {0};
   char dual_pair_error[160] = {0};
   expect(lco_select_program(dual_pair.shader, NULL, &dual_pair_program,
                             dual_pair_error, sizeof(dual_pair_error)) ==
             LCO_SUCCESS,
          dual_pair_error[0] ? dual_pair_error
                             : "select both dual-source fragment output indices");
   unsigned dual_pair_writes = 0;
   unsigned dual_pair_imm0 = 0;
   unsigned dual_pair_imm1 = 0;
   for (size_t block = 0; block < dual_pair_program.block_count; ++block) {
      const struct lco_block *b = dual_pair_program.blocks[block];
      for (size_t i = 0; i < b->instruction_count; ++i) {
         const struct lco_instr *instr = b->instructions[i];
         if (instr->opcode != LCO_OPCODE_SIOWRROT_IMM)
            continue;
         dual_pair_writes++;
         if (instr->srcs[3].kind == LCO_INDEX_CONSTANT &&
             instr->srcs[3].value == 0x0000)
            dual_pair_imm0++;
         if (instr->srcs[3].kind == LCO_INDEX_CONSTANT &&
             instr->srcs[3].value == 0x0100)
            dual_pair_imm1++;
      }
   }
   expect(dual_pair_writes == 4 && dual_pair_imm0 == 2 && dual_pair_imm1 == 2 &&
             dual_pair_program.fragment_output_slots == 2 &&
             dual_pair_program.export_channels == 4,
          "dual-source output merge preserves separate SIO1 export slots");
   lco_program_finish(&dual_pair_program);
   ralloc_free(dual_pair.shader);

   nir_builder colorless = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO colorless PS export");
   nir_store_output(&colorless,
                    nir_imm_vec4(&colorless, 0.25f, 0.5f, 0.75f, 1.0f),
                    nir_imm_int(&colorless, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   const struct lco_compile_options colorless_options = {
      .target.null_fragment_export = true,
   };
   struct lco_program colorless_program = {0};
   expect(lco_select_program(colorless.shader, &colorless_options,
                             &colorless_program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select the LG200 colorless fragment completion export");
   const struct lco_instr *null_export = NULL;
   for (size_t block = 0; block < colorless_program.block_count; ++block) {
      for (size_t i = 0;
           i < colorless_program.blocks[block]->instruction_count; ++i) {
         const struct lco_instr *instr =
            colorless_program.blocks[block]->instructions[i];
         if (instr->opcode == LCO_OPCODE_SIOEXPORT)
            null_export = instr;
      }
   }
   expect(count_program_opcode(&colorless_program, LCO_OPCODE_SIOWRROT_IMM) ==
             0 &&
             count_program_opcode(&colorless_program, LCO_OPCODE_SIOEXPORT) ==
                1 &&
             null_export && null_export->num_srcs == 2 &&
             null_export->srcs[0].kind == LCO_INDEX_CONSTANT &&
             null_export->srcs[0].value == 1 &&
             null_export->srcs[1].kind == LCO_INDEX_CONSTANT &&
             null_export->srcs[1].value == 1 &&
             colorless_program.fragment_output_slots == 0 &&
             colorless_program.export_channels == 1,
          "colorless PS omits color writes and exports one completion channel");
   lco_program_finish(&colorless_program);
   ralloc_free(colorless.shader);

   nir_builder colorless_depth = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO colorless fragment depth output");
   nir_store_output(&colorless_depth, nir_imm_float(&colorless_depth, 0.5f),
                    nir_imm_int(&colorless_depth, 0), .write_mask = 0x1,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DEPTH);
   struct lco_binary colorless_depth_binary = {0};
   const enum lco_status colorless_depth_status =
      lco_compile_shader_nir(colorless_depth.shader, &colorless_options,
                             &colorless_depth_binary);
   expect(colorless_depth_status == LCO_SUCCESS,
          colorless_depth_binary.error[0]
             ? colorless_depth_binary.error
             : "colorless depth shader failed without an error");
   if (colorless_depth_status == LCO_SUCCESS) {
      char depth_meta[160];
      snprintf(depth_meta, sizeof(depth_meta),
               "colorless depth metadata writes_depth=%u slots=%u channels=%u",
               colorless_depth_binary.info.writes_depth,
               colorless_depth_binary.info.fragment_output_slots,
               colorless_depth_binary.info.export_channels);
      expect(colorless_depth_binary.info.writes_depth &&
                colorless_depth_binary.info.fragment_output_slots == 0 &&
                colorless_depth_binary.info.export_channels == 1,
             depth_meta);
   }
   lco_binary_finish(&colorless_depth_binary);
   ralloc_free(colorless_depth.shader);

   nir_builder dual = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO dual-source output gate");
   nir_store_output(
      &dual, nir_imm_vec4(&dual, 1.0f, 0.0f, 0.0f, 1.0f),
      nir_imm_int(&dual, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_DATA0,
      .io_semantics.dual_source_blend_index = 1);
   struct lco_binary dual_binary;
   expect(lco_compile_shader_nir(dual.shader, NULL, &dual_binary) ==
             LCO_SUCCESS &&
             dual_binary.info.fragment_output_slots == 2,
          "dual-source index-1 output must compile into the next SIO1 export slot");
   lco_binary_finish(&dual_binary);
   ralloc_free(dual.shader);
}

void
test_fragment_depth_export(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO fragment depth plus color export");
   /* Depth first matches the NIR lowering. */
   nir_store_output(&b, nir_imm_float(&b, 0.25f),
                    nir_imm_int(&b, 0), .write_mask = 0x1,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DEPTH);
   nir_store_output(
      &b, nir_imm_vec4(&b, 0.0f, 1.0f, 0.0f, 1.0f),
      nir_imm_int(&b, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(b.shader);

   struct lco_binary binary = {0};
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile fragment depth plus one RGBA8 color export");
   char depth_color_meta[160];
   snprintf(depth_color_meta, sizeof(depth_color_meta),
            "fragment depth+color metadata writes_depth=%u slots=%u channels=%u",
            binary.info.writes_depth, binary.info.fragment_output_slots,
            binary.info.export_channels);
   expect(binary.info.writes_depth &&
             binary.info.fragment_output_slots == 1 &&
             binary.info.export_channels == 3,
          depth_color_meta);

   unsigned sio_writes = 0, sio_exports = 0;
   bool first_write_is_depth = false, color_base_is_depth_offset = false;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      const uint32_t lo = binary.code[i * 2];
      const uint32_t hi = binary.code[i * 2 + 1];
      if ((hi & 0x9f800000u) == 0x19800000u) {
         if (!sio_writes) {
            first_write_is_depth =
               lo == 0x00000000u && hi == 0x39c04001u;
         }
         if (((lo >> 16) & 0xffffu) == 0x0080u &&
             (lo & 0xfffu) < 2 && (hi & 0xfffu) == 2)
            color_base_is_depth_offset = true;
         ++sio_writes;
      } else if ((hi & 0x87800000u) == 0x03000000u) {
         ++sio_exports;
         expect((hi & 0xfffu) == 3 && (hi & 0x400000u),
                "fragment depth+color export covers three channels in SIO1");
      }
   }
   expect(sio_writes == 3 && sio_exports == 1 &&
             first_write_is_depth && color_base_is_depth_offset,
          "depth uses VGPR4 slot 0 and color starts at 0x80");

   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_fragment_derivative_contract(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO fragment derivative");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 1, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_VAR0);
   nir_def *dx = nir_ddx(&b, input);
   nir_store_output(&b, nir_vec4(&b, dx, dx, dx, nir_imm_float(&b, 1.0)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile coarse fragment derivative");
   expect(binary.info.uses_wqm && binary.info.num_sgprs == 10,
          "derivative enables WQM without counting p0 as an SGPR");

   bool saw_save = false;
   bool saw_wqm = false;
   bool saw_lane0 = false;
   bool saw_lane1 = false;
   bool saw_restore = false;
   for (unsigned i = 0; i < binary.code_size / 8; ++i) {
      const uint32_t inst_lo = binary.code[i * 2];
      const uint32_t inst_hi = binary.code[i * 2 + 1];
      saw_save |= inst_hi == UINT32_C(0x0000001c) &&
                  (inst_lo & UINT32_C(0x00ffffff)) == UINT32_C(0x0000007c);
      saw_wqm |= inst_hi == UINT32_C(0x00000030) &&
                 (inst_lo & UINT32_C(0xff000000)) == UINT32_C(0x7c000000);
      saw_lane0 |= inst_hi == UINT32_C(0xffff4000) &&
                   inst_lo == UINT32_C(0x0001fe00);
      saw_lane1 |= inst_hi == UINT32_C(0xffff4000) &&
                   inst_lo == UINT32_C(0x0001fe55);
      saw_restore |= inst_hi == UINT32_C(0x00000014) &&
                     (inst_lo & UINT32_C(0xff000000)) ==
                        UINT32_C(0x7c000000);
   }
   expect(saw_save && saw_wqm && saw_lane0 && saw_lane1 && saw_restore,
          "derivative binary saves, expands, shuffles, and restores p0");

   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

static void
build_wqm_entry_program(struct lco_program *program, bool setup_in_entry)
{
   lco_program_init(program, MESA_SHADER_FRAGMENT);
   program->uses_wqm = true;
   program->saved_exec = lco_temp(program, LCO_REG_SGPR);
   program->logical_exec = program->saved_exec;
   struct lco_block *b0 = lco_program_create_block(program);
   struct lco_block *b1 = lco_program_create_block(program);
   expect(b0 && b1, "create the WQM entry blocks");
   struct lco_builder builder = lco_builder_init(program, b0);
   if (setup_in_entry) {
      expect(lco_build_s_mov_b32(&builder, program->saved_exec,
                                 lco_fixed(LCO_REG_LANE_MASK, 0x7c)) &&
                lco_build_s_wqm_b32(&builder,
                                    lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                                    program->saved_exec) &&
                lco_build_exit(&builder),
             "build the entry WQM setup");
   } else {
      expect(lco_build_b(&builder, lco_constant(1)),
             "branch over the misplaced WQM setup");
      builder = lco_builder_init(program, b1);
      expect(lco_build_s_mov_b32(&builder, program->saved_exec,
                                 lco_fixed(LCO_REG_LANE_MASK, 0x7c)) &&
                lco_build_s_wqm_b32(&builder,
                                    lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                                    program->saved_exec) &&
                lco_build_exit(&builder),
             "build the misplaced WQM setup");
   }
}

void
test_wqm_setup_pair_adjacent(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   program.uses_wqm = true;
   program.saved_exec = lco_temp(&program, LCO_REG_SGPR);
   program.logical_exec = program.saved_exec;
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the WQM pair block");
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index other = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_build_s_mov_b32(&builder, program.saved_exec,
                              lco_fixed(LCO_REG_LANE_MASK, 0x7c)) &&
             lco_build_s_mov_b32(&builder, other,
                                 lco_fixed(LCO_REG_LANE_MASK, 0x7c)) &&
             lco_build_s_wqm_b32(&builder,
                                 lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                                 program.saved_exec) &&
             lco_build_exit(&builder),
          "build a WQM setup with an instruction in between");
   char error[160];
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "a non-adjacent WQM setup pair is rejected");
   expect(strstr(error, "immediately preceded") != NULL,
          "the rejection names the missing adjacency");
   lco_program_finish(&program);
}
void
test_wqm_saved_exec_defined_once(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   program.uses_wqm = true;
   program.saved_exec = lco_temp(&program, LCO_REG_SGPR);
   program.logical_exec = program.saved_exec;
   struct lco_block *b0 = lco_program_create_block(&program);
   struct lco_block *b1 = lco_program_create_block(&program);
   expect(b0 && b1, "create the saved_exec blocks");
   struct lco_builder builder = lco_builder_init(&program, b0);
   expect(lco_build_s_mov_b32(&builder, program.saved_exec,
                              lco_fixed(LCO_REG_LANE_MASK, 0x7c)) &&
             lco_build_s_wqm_b32(&builder,
                                 lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                                 program.saved_exec) &&
             lco_build_b(&builder, lco_constant(1)),
          "build the entry mask setup and branch");
   builder = lco_builder_init(&program, b1);
   expect(lco_build_s_mov_b32(&builder, program.saved_exec,
                              lco_fixed(LCO_REG_LANE_MASK, 0x7c)) &&
             lco_build_exit(&builder),
          "redefine saved_exec after the setup");
   char error[160];
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "a second saved_exec definition is rejected");
   expect(strstr(error, "saved_exec temporary is defined") != NULL,
          "the rejection names the saved_exec definition");
   lco_program_finish(&program);
}
void
test_wqm_setup_must_be_in_entry(void)
{
   struct lco_program program;
   char error[160];
   build_wqm_entry_program(&program, true);
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "the entry WQM setup is accepted");
   lco_program_finish(&program);
   build_wqm_entry_program(&program, false);
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "a WQM setup outside the entry block is rejected");
   expect(strstr(error, "entry block") != NULL,
          "the rejection names the entry block");
   lco_program_finish(&program);
}
/* The draw preparation reads the whole-quad entry from the first instructions
 * of block 0, so a pair that something precedes is a compile-time failure
 * rather than a draw-time rejection ("the WQM mask setup is not at the top of
 * the entry block", deqp shaders.discard.dynamic_loop_texture). */
void
test_wqm_setup_must_lead_entry(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   program.uses_wqm = true;
   program.saved_exec = lco_temp(&program, LCO_REG_SGPR);
   program.logical_exec = program.saved_exec;
   program.entry_exec = program.saved_exec;
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the WQM lead block");
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index other = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_build_s_mov_b32(&builder, other,
                              lco_fixed(LCO_REG_LANE_MASK, 0x7c)) &&
             lco_build_s_mov_b32(&builder, program.saved_exec,
                                 lco_fixed(LCO_REG_LANE_MASK, 0x7c)) &&
             lco_build_s_wqm_b32(&builder,
                                 lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                                 program.saved_exec) &&
             lco_build_exit(&builder),
          "build a WQM pair behind another mask move");
   char error[160];
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "a WQM setup that does not lead the entry block is rejected");
   expect(strstr(error, "first two instructions") != NULL,
          "the rejection names the entry-block position");
   lco_program_finish(&program);
}
/* The incoming mask may only be read before the shader redefines it: a mask
 * write (or a hardware clobber) in front of the capture makes every later
 * mask decision start from the replaced value.  The entry emission prepends
 * the capture, so this only fires on a program that was built the other way
 * round - a hand-built one here, and in the field the descriptor loads that can
 * overtake the setup. */
void
test_entry_mask_capture_leads_mask_writes(void)
{
   struct lco_program program;
   char error[160];
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   program.entry_exec = lco_temp(&program, LCO_REG_SGPR);
   program.logical_exec = program.entry_exec;
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the capture-order block");
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_s_mov_b32(&builder,
                              lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                              lco_constant(0x0000ffff)) &&
             lco_build_s_mov_b32(&builder, program.entry_exec,
                                 lco_fixed(LCO_REG_LANE_MASK, 0x7c)) &&
             lco_build_exit(&builder),
          "build a mask write in front of the entry capture");
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "a mask write in front of the entry capture is rejected");
   expect(strstr(error, "capture must precede") != NULL,
          "the rejection names the capture ordering");
   lco_program_finish(&program);

   /* Control: the same program with the capture first validates. */
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   program.entry_exec = lco_temp(&program, LCO_REG_SGPR);
   program.logical_exec = program.entry_exec;
   block = lco_program_create_block(&program);
   expect(block != NULL, "create the capture-first block");
   builder = lco_builder_init(&program, block);
   expect(lco_build_s_mov_b32(&builder, program.entry_exec,
                              lco_fixed(LCO_REG_LANE_MASK, 0x7c)) &&
             lco_build_s_mov_b32(&builder,
                                 lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                                 lco_constant(0x0000000f)) &&
             lco_build_exit(&builder),
          "build the capture in front of the mask write");
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "the capture-first ordering validates");
   lco_program_finish(&program);

   /* The capture has to read the incoming execution mask, not some other mask
    * register: the linkage check alone cannot tell the two apart. */
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   program.uses_wqm = true;
   program.saved_exec = lco_temp(&program, LCO_REG_SGPR);
   program.logical_exec = program.saved_exec;
   program.entry_exec = program.saved_exec;
   block = lco_program_create_block(&program);
   expect(block != NULL, "create the narrow-capture block");
   builder = lco_builder_init(&program, block);
   expect(lco_build_s_mov_b32(&builder, program.saved_exec,
                              lco_fixed(LCO_REG_LANE_MASK, 0x78)) &&
             lco_build_s_wqm_b32(&builder,
                                 lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                                 program.saved_exec) &&
             lco_build_exit(&builder),
          "build a WQM pair capturing another mask register");
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "a WQM setup that captures another mask register is rejected");
   expect(strstr(error, "incoming execution mask") != NULL,
          "the rejection names the capture source");
   lco_program_finish(&program);

   /* The same rule covers the scalar capture of a program that does not use
    * the helper-lane mask. */
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   program.entry_exec = lco_temp(&program, LCO_REG_SGPR);
   program.logical_exec = program.entry_exec;
   block = lco_program_create_block(&program);
   expect(block != NULL, "create the narrow scalar capture block");
   builder = lco_builder_init(&program, block);
   expect(lco_build_s_mov_b32(&builder, program.entry_exec,
                              lco_fixed(LCO_REG_LANE_MASK, 0x78)) &&
             lco_build_exit(&builder),
          "build a scalar capture of another mask register");
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "a scalar capture of another mask register is rejected");
   expect(strstr(error, "incoming execution mask") != NULL,
          "the scalar rejection names the capture source");
   lco_program_finish(&program);
}
/* The shader reads the incoming mask exactly once; a second capture would read
 * a mask this shader has already rewritten, so the tracked mask would start
 * from the narrowed value. */
void
test_entry_mask_capture_defined_once(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   program.entry_exec = lco_temp(&program, LCO_REG_SGPR);
   program.logical_exec = program.entry_exec;
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the double-capture block");
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_s_mov_b32(&builder, program.entry_exec,
                              lco_fixed(LCO_REG_LANE_MASK, 0x7c)) &&
             lco_build_s_mov_b32(&builder,
                                 lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                                 lco_constant(0x00000001)) &&
             lco_build_s_mov_b32(&builder, program.entry_exec,
                                 lco_fixed(LCO_REG_LANE_MASK, 0x7c)) &&
             lco_build_exit(&builder),
          "build a second entry capture");
   char error[160];
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "a second entry capture is rejected");
   expect(strstr(error, "capture is defined") != NULL,
          "the rejection names the duplicate capture");
   lco_program_finish(&program);
}
void
test_fragment_terminate_contract(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO fragment terminate");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 1, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_VAR0);
   nir_def *dx = nir_ddx(&b, input);
   nir_terminate_if(&b, nir_fneu(&b, input, nir_imm_float(&b, 0.0f)));
   nir_store_output(&b, nir_vec4(&b, dx, dx, dx, nir_imm_float(&b, 1.0f)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select fragment terminate after helper-lane operations");
   expect(program.uses_wqm &&
             count_program_opcode(&program, LCO_OPCODE_S_ANDN2_B32) == 2 &&
             count_program_opcode(&program, LCO_OPCODE_V_SELECT_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_LG_I32) == 1,
          "terminate clears both p0 and the tracked exact mask after rematerializing its per-lane condition");
   /* Selection already leads the entry block with the capture pair: the entry
    * emission runs after the block loop and prepends, so nothing the selector
    * banked into block 0 (descriptor loads, prologues) can get in front of it.
    * This is the ordering invariant at the selection boundary; the
    * compiler-side rules check the same shape again at every pass boundary. */
   expect(program.blocks[0]->instruction_count >= 2 &&
             program.blocks[0]->instructions[0]->opcode ==
                LCO_OPCODE_S_MOV_B32 &&
             program.blocks[0]->instructions[1]->opcode ==
                LCO_OPCODE_S_WQM_B32,
          "selection leads the entry block with the WQM capture pair");
   /* Disposition canary: selector output defines every temporary at most once,
    * which is why phi-web and per-def are inert - they need a temporary with
    * two or more definitions meeting at a merge.  This divergent shader is the
    * best candidate to produce one; if it ever reports a duplicate definition,
    * the "structurally dead code" decision has to be revisited deliberately
    * rather than by accident. */
   {
      bool duplicate = false;
      for (uint32_t t = 0; t < program.next_temp && !duplicate; ++t) {
         unsigned defs = 0;
         for (size_t db = 0; db < program.block_count && defs < 2; ++db) {
            const struct lco_block *db_block = program.blocks[db];
            for (size_t di = 0; di < db_block->instruction_count; ++di)
               for (unsigned d = 0; d < db_block->instructions[di]->num_defs;
                    ++d) {
                  const struct lco_index def =
                     db_block->instructions[di]->defs[d];
                  if (def.kind == LCO_INDEX_TEMP && def.value == t)
                     ++defs;
               }
         }
         duplicate = defs > 1;
      }
      expect(!duplicate,
             "selection defines every temporary at most once on a divergent shader");
   }
   expect(lco_optimize_program(&program) == LCO_SUCCESS,
          "optimize the fragment terminate program");

   bool saw_restore = false;
   bool saw_exec_update = false;
   for (size_t block = 0; block < program.block_count; ++block) {
      for (size_t i = 0; i < program.blocks[block]->instruction_count; ++i) {
         const struct lco_instr *instr = program.blocks[block]->instructions[i];
         if ((instr->opcode == LCO_OPCODE_S_MOV_B32 ||
              instr->opcode == LCO_OPCODE_S_AND_B32) &&
             instr->num_defs &&
             instr->defs[0].kind == LCO_INDEX_FIXED &&
             instr->defs[0].reg_class == LCO_REG_LANE_MASK &&
             instr->defs[0].value == 0x7c)
            saw_restore = true;
         if (instr->opcode == LCO_OPCODE_S_ANDN2_B32 && instr->num_defs &&
             instr->defs[0].kind == LCO_INDEX_FIXED &&
             instr->defs[0].reg_class == LCO_REG_LANE_MASK &&
             instr->defs[0].value == 0x7c && instr->num_srcs == 2 &&
             instr->srcs[0].kind == LCO_INDEX_FIXED &&
             instr->srcs[0].reg_class == LCO_REG_LANE_MASK &&
             instr->srcs[0].value == 0x7c)
            saw_exec_update = true;
      }
   }
   expect(saw_restore && saw_exec_update,
          "terminate restores exact execution and preserves the p0 update through DCE");

   struct lco_binary binary;
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS,
          "pack fragment terminate using the LG200 predicate destination");
   bool saw_p0_andn2 = false;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      const uint32_t lo = binary.code[i * 2];
      const uint32_t hi = binary.code[i * 2 + 1];
      saw_p0_andn2 |= hi == UINT32_C(0x0000001d) &&
                      (lo & UINT32_C(0xff0000ff)) ==
                         UINT32_C(0x7c00007c);
   }
   expect(saw_p0_andn2,
          "encode p0 = p0 & ~kill_mask with the S5 scalar bit operation");
   expect(binary.info.uses_wqm && binary.info.uses_discard,
          "fragment terminate retains helper-lane and discard metadata");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);

   nir_builder unconditional = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO unconditional fragment terminate");
   nir_terminate(&unconditional);
   nir_store_output(
      &unconditional,
      nir_imm_vec4(&unconditional, 1.0f, 0.0f, 0.0f, 1.0f),
      nir_imm_int(&unconditional, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);
   lco_preprocess_nir(unconditional.shader);
   expect(lco_compile_shader_nir(unconditional.shader, &options, &binary) ==
             LCO_SUCCESS,
          "compile unconditional fragment terminate");
   bool saw_p0_zero = false;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      saw_p0_zero |= binary.code[i * 2] == 0 &&
                     binary.code[i * 2 + 1] == UINT32_C(0x40177c00);
   }
   expect(saw_p0_zero, "encode unconditional terminate as p0 = 0");
   lco_binary_finish(&binary);
   ralloc_free(unconditional.shader);

   nir_builder late = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO fragment terminate before derivative");
   nir_def *late_input = nir_load_input(
      &late, 1, 32, nir_imm_int(&late, 0), .base = 0, .component = 0,
      .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_terminate_if(
      &late, nir_fneu(&late, late_input, nir_imm_float(&late, 0.0f)));
   nir_def *late_dx = nir_ddx(&late, late_input);
   nir_store_output(
      &late,
      nir_vec4(&late, late_dx, late_dx, late_dx, nir_imm_float(&late, 1.0f)),
      nir_imm_int(&late, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);
   lco_preprocess_nir(late.shader);
   expect(lco_compile_shader_nir(late.shader, &options, &binary) ==
             LCO_ERROR_UNSUPPORTED &&
             strstr(binary.error, "after terminate") != NULL,
          "reject helper-lane operations after terminate until exact and helper masks are separate");
   lco_binary_finish(&binary);
   ralloc_free(late.shader);
}


/* A terminate inside a divergent if sets wqm_restored, the merge re-enters
 * whole-quad mode, and the final exact restore must still run - skipping it
 * re-enables the killed lanes in the export.  The witness is the last write to
 * p0: it must be an s_and (exact = logical & saved), not the merge's s_mov of
 * the WQM restore mask. */
void
test_fragment_terminate_inside_divergent_if_restores_exact(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO terminate inside a divergent if");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 1, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_VAR0);
   nir_def *dx = nir_ddx(&b, input);
   /* A side effect in each arm keeps the if from being flattened into a
    * conditional terminate (an SSBO store is the shape that matters). */
   nir_def *address = nir_imm_int64(&b, 0x1000);
   nir_if *nif =
      nir_push_if(&b, nir_fneu(&b, input, nir_imm_float(&b, 0.5f)));
   nir_store_global(&b, nir_imm_int(&b, 1), address, .write_mask = 0x1,
                    .align_mul = 4);
   nir_terminate_if(&b, nir_fneu(&b, input, nir_imm_float(&b, 0.25f)));
   nir_push_else(&b, nif);
   nir_store_global(&b, nir_imm_int(&b, 2), address, .write_mask = 0x1,
                    .align_mul = 4);
   nir_pop_if(&b, nif);
   nir_store_output(&b, nir_vec4(&b, dx, dx, dx, nir_imm_float(&b, 1.0f)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select a terminate inside a divergent if");

   enum lco_opcode last_exec_write = LCO_OPCODE_COUNT;
   for (size_t block = 0; block < program.block_count; ++block) {
      for (size_t i = 0; i < program.blocks[block]->instruction_count; ++i) {
         const struct lco_instr *instr = program.blocks[block]->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind == LCO_INDEX_FIXED &&
                def.reg_class == LCO_REG_LANE_MASK && def.value == 0x7c)
               last_exec_write = instr->opcode;
         }
      }
   }
   expect(last_exec_write == LCO_OPCODE_S_AND_B32,
          "the merge after a terminate restores the exact mask before export");

   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_fragment_interpolation_and_color_export(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO fragment interpolation export");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *color = nir_load_interpolated_input(
      &b, 4, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_store_output(&b, color, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile smooth pixel interpolation to color export");
   expect(binary.instruction_count == 26 && binary.code_size == 208 &&
             entry_mask_capture(&binary),
          "fragment interpolation/export instruction count");
   expect(binary.code[3] == 0x20c00000 && binary.code[2] == 0x00090000 &&
             binary.code[7] == 0x10154009 &&
             binary.code[6] == 0x01000002 &&
             binary.code[9] == 0x10158009 &&
             binary.code[8] == 0x01000003 &&
             binary.code[35] == 0x101a8009 &&
             binary.code[34] == 0x00000401 &&
             binary.code[41] == 0x101a8009 &&
             binary.code[40] == 0x00000605 &&
             binary.code[47] == 0x33400002 && binary.code[46] == 0,
          "fragment interpolation and final export words");
   expect(binary.info.uses_interpolation &&
             binary.info.ps_input_addr == 0xf077 &&
             binary.info.ps_input_ena == 0x0002 &&
             binary.info.export_channels == 2 &&
             binary.info.varying_inputs.slots == VARYING_BIT_COL0 &&
             binary.info.varying_inputs.bases[VARYING_SLOT_COL0] == 0 &&
             binary.info.varying_inputs.components[VARYING_SLOT_COL0] == 0xf,
          "fragment interpolation ABI metadata");

   dump_binary("test_fragment_interpolation_and_color_export.binary", &binary);
   lco_binary_finish(&binary);

   const struct lco_compile_options flat_options = {
      .validate_ir = true,
      .target.flatshade_color = true,
   };
   expect(lco_compile_shader_nir(b.shader, &flat_options, &binary) ==
             LCO_SUCCESS,
          "compile smooth color under the legacy flat-shade key");
   expect(binary.instruction_count == 22,
          "keyed flat shade replaces the two-step interpolation sequence");
   unsigned keyed_flat_moves = 0;
   unsigned keyed_smooth_steps = 0;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      keyed_flat_moves += binary.code[i * 2 + 1] == 0x1018c008;
      keyed_smooth_steps += binary.code[i * 2 + 1] == 0x10154009 ||
                            binary.code[i * 2 + 1] == 0x10158009;
   }
   expect(keyed_flat_moves == 4 && keyed_smooth_steps == 0,
          "keyed flat shade emits the reviewed flat move sequence");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_fragment_coordinate_input(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO fragment coordinate");
   nir_def *coord = nir_load_frag_coord(&b);
   nir_store_output(&b, coord, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile the LG200 fragment-coordinate system input");
   expect(binary.info.ps_input_addr == 0xff77 &&
             binary.info.ps_input_ena == 0x0f02 &&
             binary.info.num_vgprs == 16,
          "fragment coordinates hydrate the reviewed v12-v15 input window");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_fragment_sample_mask_input(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO sample mask input");
   nir_def *coverage =
      nir_u2f32(&b, nir_bit_count(&b, nir_load_sample_mask_in(&b)));
   coverage = nir_fmul_imm(&b, coverage, 0.25f);
   nir_store_output(
      &b,
      nir_vec4(&b, nir_imm_float(&b, 1.0f), nir_imm_float(&b, 0.0f),
               nir_imm_float(&b, 0.0f), coverage),
      nir_imm_int(&b, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile the LG200 fragment coverage-mask system input");
   unsigned coverage_counts = 0;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      coverage_counts += binary.code[i * 2 + 1] == 0x100b4001 &&
                         (binary.code[i * 2] & 0xff) == 2;
   }
   expect(binary.info.ps_input_addr == 0x4020 &&
             binary.info.ps_input_ena == 0x4020 &&
             binary.info.num_vgprs >= 3 && coverage_counts == 1,
          "sample coverage uses LG200 v2 and the 0x4020 fragment entry layout");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);

   nir_builder fragcoord = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO sample mask and fragment coordinates");
   nir_def *coord = nir_load_frag_coord(&fragcoord);
   nir_def *frag_coverage = nir_u2f32(
      &fragcoord,
      nir_bit_count(&fragcoord, nir_load_sample_mask_in(&fragcoord)));
   frag_coverage = nir_fmul_imm(&fragcoord, frag_coverage, 0.25f);
   nir_store_output(
      &fragcoord,
      nir_vec4(&fragcoord, nir_channel(&fragcoord, coord, 0),
               nir_channel(&fragcoord, coord, 1),
               nir_channel(&fragcoord, coord, 2),
               nir_fmul(&fragcoord, nir_channel(&fragcoord, coord, 3),
                        frag_coverage)),
      nir_imm_int(&fragcoord, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);
   expect(lco_compile_shader_nir(fragcoord.shader, NULL, &binary) ==
             LCO_SUCCESS,
          "compile LG200 fragment coordinates with a coverage mask");
   coverage_counts = 0;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      coverage_counts += binary.code[i * 2 + 1] == 0x100b4001 &&
                         (binary.code[i * 2] & 0xff) == 6;
   }
   expect(binary.info.ps_input_addr == 0x4f02 &&
             binary.info.ps_input_ena == 0x4f02 &&
             binary.info.num_vgprs >= 7 && coverage_counts == 1,
          "line smoothing compacts FragCoord to v2-v5 and coverage to v6");
   lco_binary_finish(&binary);
   ralloc_free(fragcoord.shader);
}

void
test_fragment_point_coordinate_input(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO point coordinate");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *coord = nir_load_interpolated_input(
      &b, 2, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_PNTC);
   nir_store_output(
      &b,
      nir_vec4(&b, nir_channel(&b, coord, 0), nir_channel(&b, coord, 1),
               nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)),
      nir_imm_int(&b, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile the LG200 generated point-coordinate input");
   expect(binary.info.varying_inputs.slots ==
                BITFIELD64_BIT(VARYING_SLOT_PNTC) &&
             binary.info.varying_inputs.bases[VARYING_SLOT_PNTC] == 0 &&
             binary.info.varying_inputs.components[VARYING_SLOT_PNTC] ==
                0x3 &&
             binary.info.ps_input_addr == 0xf077 &&
             binary.info.ps_input_ena == 0x2,
          "point coordinates occupy the first two sprite-generated channels");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_fragment_flat_color_interpolation(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO keyed flat legacy color");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_NONE);
   nir_def *color = nir_load_interpolated_input(
      &b, 4, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_store_output(&b, color, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile default-qualified legacy color with smooth interpolation");
   expect(binary.instruction_count == 26 && binary.code_size == 208 &&
             entry_mask_capture(&binary),
          "default legacy color keeps both perspective interpolation steps");
   unsigned smooth_interp1 = 0;
   unsigned smooth_interp2 = 0;
   unsigned smooth_moves = 0;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      const uint32_t hi = binary.code[i * 2 + 1];
      smooth_interp1 += hi == UINT32_C(0x10154009);
      smooth_interp2 += hi == UINT32_C(0x10158009);
      smooth_moves += hi == UINT32_C(0x1018c008);
   }
   expect(smooth_interp1 == 4 && smooth_interp2 == 4 && smooth_moves == 0,
          "default-qualified color follows the smooth legacy shade model");
   dump_binary("test_fragment_flat_color_interpolation.binary", &binary);
   lco_binary_finish(&binary);

   const struct lco_compile_options options = {
      .validate_ir = true,
      .target.flatshade_color = true,
   };
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          "compile keyed legacy color with flat interpolation");
   expect(binary.instruction_count == 22 && binary.code_size == 176,
          "flat interpolation replaces both smooth interpolation steps");
   unsigned flat_moves = 0;
   unsigned smooth_steps = 0;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      flat_moves += binary.code[i * 2 + 1] == 0x1018c008;
      smooth_steps += binary.code[i * 2 + 1] == 0x10154009 ||
                      binary.code[i * 2 + 1] == 0x10158009;
   }
   expect(flat_moves == 4 && smooth_steps == 0,
          "each flat color component uses the reviewed interpolation move");
   expect(binary.info.uses_interpolation &&
             binary.info.ps_input_addr == 0xf077 &&
             binary.info.ps_input_ena == 0x0002 &&
             binary.info.varying_inputs.slots == VARYING_BIT_COL0 &&
             binary.info.varying_inputs.bases[VARYING_SLOT_COL0] == 0 &&
             binary.info.varying_inputs.components[VARYING_SLOT_COL0] == 0xf,
          "flat interpolation preserves the fragment input ABI");
   dump_binary("test_fragment_flat_color_interpolation.flat_binary", &binary);
   lco_binary_finish(&binary);

   nir_builder direct = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO statically flat fragment input");
   nir_def *flat = nir_load_input(
      &direct, 4, 32, nir_imm_int(&direct, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_VAR0);
   nir_store_output(&direct, flat, nir_imm_int(&direct, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   expect(lco_compile_shader_nir(direct.shader, NULL, &binary) == LCO_SUCCESS,
          "compile statically flat fragment input");
   expect(binary.instruction_count == 22,
          "static flat input uses the same reviewed sequence");
   dump_binary("test_fragment_flat_color_interpolation.static_binary", &binary);
   lco_binary_finish(&binary);

   ralloc_free(direct.shader);
   ralloc_free(b.shader);
}

void
test_fragment_interpolation_constant_alu_export(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO fragment interpolation constant ALU export");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 1, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *sum = nir_fadd(&b, input, nir_imm_float(&b, 1.25f));
   nir_store_output(&b, nir_vec4(&b, sum, sum, sum, sum), nir_imm_int(&b, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile interpolated input plus constant ALU to color export");
   if (binary.instruction_count != 16 || binary.code_size != 128)
      fprintf(stderr, "FRAG-ALU: %zu instructions, %zu bytes, %u sgpr, %u vgpr, %u channels\n",
              binary.instruction_count, binary.code_size, binary.info.num_sgprs,
              binary.info.num_vgprs, binary.info.export_channels);
   /* 15 instructions, not 16: value numbering folds the second of the two
    * identical 1.0 materialisations a four-channel export needs, and the export
    * stays packed (same channel count, same SGPR/VGPR peaks). */
   expect(binary.instruction_count == 15 && binary.code_size == 120 &&
             entry_mask_capture(&binary),
          "fragment constant ALU instruction count");
   expect(binary.code[3] == 0x20c00000 && binary.code[2] == 0x00090000 &&
             binary.code[7] == 0x10154009 &&
             binary.code[6] == 0x01000002 &&
             binary.code[11] == 0x50680000 &&
             binary.code[10] == 0x3fa00000 &&
             binary.code[13] == 0x10104009 &&
             binary.code[12] == 0x04000001 &&
             binary.code[15] == 0x101a8009 &&
             binary.code[14] == 0x00000404 &&
             binary.code[17] == 0x39c00002 && binary.code[16] == 0 &&
             binary.code[25] == 0x33400002,
          "interpolation, materialized constant add, and export exact words");
   expect(binary.info.num_sgprs == 10 && binary.info.num_vgprs == 5 &&
             binary.info.uses_interpolation &&
             binary.info.export_channels == 2,
          "fragment constant ALU resource metadata");

   if (getenv("LCO_DUMP_CODES")) {
      for (size_t w = 0; w < binary.code_size / 4; ++w)
         fprintf(stderr, "ALUCODE[%zu] = 0x%08x\n", w, binary.code[w]);
   }
   dump_binary("test_fragment_interpolation_constant_alu_export.binary", &binary);
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_fragment_compare_select_export(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO fragment compare select export");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 1, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *reciprocal = nir_frcp(&b, input);
   nir_def *predicate =
      nir_uge(&b, input, nir_imm_int(&b, 0x3f000000));
   nir_def *selected = nir_bcsel(&b, predicate, input, reciprocal);
   nir_store_output(&b,
                    nir_vec4(&b, selected, selected, selected, selected),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   const struct lco_compile_options options = {
      .dump_ir = getenv("LOONG_DUMP_ASM") != NULL,
   };
   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          "compile interpolated compare/select to color export");
   /* 18 instructions, not 19: the duplicate materialisation of the saved
    * immediate is folded into the first. */
   /* 16 instructions, not 18: the lane-mask round trip the select was built
    * through is folded, so the compare feeds the export directly instead of
    * going mask -> 0xffffffff/0 -> mask. */
   expect(binary.instruction_count == 16 && binary.code_size == 128 &&
             entry_mask_capture(&binary),
          "fragment compare/select instruction count");
   expect(binary.code[3] == 0x20c00000 && binary.code[2] == 0x00090000 &&
             binary.code[5] == 0x40320000 && binary.code[4] == 0x00000008 &&
             binary.code[7] == 0x10154009 && binary.code[6] == 0x01000002 &&
             binary.code[9] == 0x10158009 && binary.code[8] == 0x01000003 &&
             binary.code[11] == 0x10124001 && binary.code[10] == 0x00000001 &&
             binary.code[13] == 0x54780001 && binary.code[12] == 0x3f000000 &&
             binary.code[15] == 0x100e0009 && binary.code[14] == 0x04000001 &&
             binary.code[17] == 0x101a8009 && binary.code[16] == 0x00000404 &&
             binary.code[19] == 0x39c00002 && binary.code[18] == 0 &&
             binary.code[23] == 0x39c00002 && binary.code[22] == 1 &&
             binary.code[27] == 0x33400002 && binary.code[26] == 0 &&
             binary.code[31] == 0x402e0000 && binary.code[30] == 0,

          "unary, saved immediate predicate, rematerialized select, and export exact words");
   expect(binary.info.num_sgprs == 10 && binary.info.num_vgprs == 5 &&
             binary.info.uses_interpolation &&
             binary.info.export_channels == 2,
          "fragment compare/select resource metadata");

   if (getenv("LCO_DUMP_CODES")) {
      for (size_t w = 0; w < binary.code_size / 4; ++w)
         fprintf(stderr, "SELCODE[%zu] = 0x%08x\n", w, binary.code[w]);
   }
   dump_binary("test_fragment_compare_select_export.binary", &binary);
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_fragment_extended_compare_export(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO fragment ordered and unordered compare export");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 2, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *x = nir_channel(&b, input, 0);
   nir_def *y = nir_channel(&b, input, 1);
   nir_def *constant = nir_imm_float(&b, 1.0f);
   nir_def *ordered_ne = nir_b2f32(&b, nir_fneo(&b, x, constant));
   nir_def *unordered_eq = nir_b2f32(&b, nir_fequ(&b, x, constant));
   nir_def *ordered = nir_b2f32(&b, nir_ford(&b, x, y));
   nir_def *unordered = nir_b2f32(&b, nir_funord(&b, x, y));
   nir_store_output(
      &b, nir_vec4(&b, ordered_ne, unordered_eq, ordered, unordered),
      nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile ordered/unordered predicates through NIR preprocessing");
   unsigned immediate_lg = 0, immediate_nlg = 0, ordered_count = 0,
            unordered_count = 0;
   for (size_t n = 0; n < binary.instruction_count; ++n) {
      const uint32_t hi = binary.code[n * 2 + 1];
      immediate_lg += (hi & 0xfffc0000) == 0x54140000;
      immediate_nlg += (hi & 0xfffc0000) == 0x54280000;
      ordered_count += (hi & 0xffffc000) == 0x1041c000;
      unordered_count += (hi & 0xffffc000) == 0x10420000;
   }
   expect(immediate_lg == 1 && immediate_nlg == 1 && ordered_count == 1 &&
             unordered_count == 1,
          "preprocessed FP predicates retain their exact S5 compare forms");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_fragment_f16_compare_export(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO fragment f16 compare export");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 2, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *x = nir_f2f16_rtz(&b, nir_channel(&b, input, 0));
   nir_def *y = nir_f2f16_rtz(&b, nir_channel(&b, input, 1));
   nir_def *ordered_ne = nir_b2f32(&b, nir_fneo(&b, x, y));
   nir_def *unordered_eq = nir_b2f32(&b, nir_fequ(&b, x, y));
   nir_def *ordered = nir_b2f32(&b, nir_ford(&b, x, y));
   nir_def *unordered = nir_b2f32(&b, nir_funord(&b, x, y));
   nir_store_output(
      &b, nir_vec4(&b, ordered_ne, unordered_eq, ordered, unordered),
      nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile f16 predicates through NIR preprocessing");
   unsigned ordered_ne_count = 0, unordered_eq_count = 0, ordered_count = 0,
            unordered_count = 0;
   for (size_t n = 0; n < binary.instruction_count; ++n) {
      const uint32_t hi = binary.code[n * 2 + 1];
      ordered_ne_count += (hi & 0xffffc000) == 0x10494000;
      unordered_eq_count += (hi & 0xffffc000) == 0x104a8000;
      ordered_count += (hi & 0xffffc000) == 0x1049c000;
      unordered_count += (hi & 0xffffc000) == 0x104a0000;
   }
   expect(ordered_ne_count == 1 && unordered_eq_count == 1 &&
             ordered_count == 1 && unordered_count == 1,
          "preprocessed f16 predicates retain their exact S5 compare forms");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_fragment_f16_immediate_compare_export(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO fragment f16 immediate compare export");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 1, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *x = nir_f2f16_rtz(&b, input);
   nir_def *one = nir_imm_intN_t(&b, 0x3c00, 16);
   nir_def *ordered_ne = nir_b2f32(&b, nir_fneo(&b, x, one));
   nir_def *unordered_eq = nir_b2f32(&b, nir_fequ(&b, x, one));
   nir_def *ordered = nir_b2f32(&b, nir_ford(&b, x, one));
   nir_def *unordered = nir_b2f32(&b, nir_funord(&b, x, one));
   nir_store_output(
      &b, nir_vec4(&b, ordered_ne, unordered_eq, ordered, unordered),
      nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile f16 immediate predicates through NIR preprocessing");
   unsigned ordered_ne_count = 0, unordered_eq_count = 0, ordered_count = 0,
            unordered_count = 0;
   for (size_t n = 0; n < binary.instruction_count; ++n) {
      const uint32_t lo = binary.code[n * 2];
      const uint32_t hi = binary.code[n * 2 + 1];
      if (lo != 0x00003c00)
         continue;
      ordered_ne_count += (hi & 0xfffc0000) == 0x54940000;
      unordered_eq_count += (hi & 0xfffc0000) == 0x54a80000;
      ordered_count += (hi & 0xfffc0000) == 0x549c0000;
      unordered_count += (hi & 0xfffc0000) == 0x54a00000;
   }
   expect(ordered_ne_count == 1 && unordered_eq_count == 1 &&
             ordered_count == 1 && unordered_count == 1,
          "f16 immediate predicates retain their literal and exact S5 forms");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}
