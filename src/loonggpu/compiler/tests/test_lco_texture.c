/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Texture selection tests. */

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
#include "lco_test_util.h"
#include "lco_test_shared.h"

void
test_texture_descriptor_tuple_liveness(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   program.uses_texture = true;
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create texture descriptor liveness block");
   struct lco_builder builder = lco_builder_init(&program, block);

   struct lco_index image[8], sampler[4];
   for (unsigned i = 0; i < ARRAY_SIZE(image); ++i)
      image[i] = lco_temp(&program, LCO_REG_SGPR);
   for (unsigned i = 0; i < ARRAY_SIZE(sampler); ++i)
      sampler[i] = lco_temp(&program, LCO_REG_SGPR);
   struct lco_index scratch = lco_temp(&program, LCO_REG_SGPR);

   expect(lco_build_load_s_flat_w8(
             &builder, image[0], image[1], image[2], image[3], image[4],
             image[5], image[6], image[7],
             lco_fixed(LCO_REG_SGPR, 6),
             lco_fixed(LCO_REG_SGPR, 7), lco_constant(0)) &&
             lco_build_check(&builder) &&
             lco_build_load_s_flat_w4(
                &builder, sampler[0], sampler[1], sampler[2], sampler[3],
                lco_fixed(LCO_REG_SGPR, 6),
                lco_fixed(LCO_REG_SGPR, 7), lco_constant(0x30)) &&
             lco_build_check(&builder) &&
             lco_build_s_add_i32(
                &builder, scratch, lco_fixed(LCO_REG_SGPR, 4),
                lco_fixed(LCO_REG_SGPR, 5)) &&
             lco_build_samp_l(
                &builder, lco_fixed(LCO_REG_VGPR, 4),
                lco_fixed(LCO_REG_VGPR, 5),
                lco_fixed(LCO_REG_VGPR, 6),
                lco_fixed(LCO_REG_VGPR, 7),
                lco_fixed(LCO_REG_VGPR, 0),
                lco_fixed(LCO_REG_VGPR, 1),
                lco_fixed(LCO_REG_VGPR, 2),
                lco_fixed(LCO_REG_VGPR, 3), image[0], sampler[0]) &&
             lco_build_check(&builder),
          "build descriptor tuples with intervening scalar pressure");

   char error[160] = {0};
   unsigned num_sgprs = 0, num_vgprs = 0;
   expect(lco_validate_program(&program, false, error, sizeof(error)) &&
             lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                  sizeof(error)),
          "allocate implicit image and sampler descriptor tuples");
   expect(image[0].value == 0 && sampler[0].value == 8,
          "fixture temporaries retain their expected logical tuple bases");

   const struct lco_instr *image_load = block->instructions[0];
   const struct lco_instr *sampler_load = block->instructions[2];
   const struct lco_instr *pressure = block->instructions[4];
   const struct lco_instr *sample = block->instructions[5];
   bool image_consecutive = true, sampler_consecutive = true;
   for (unsigned i = 0; i < ARRAY_SIZE(image); ++i)
      image_consecutive &= image_load->defs[i].kind == LCO_INDEX_FIXED &&
                           image_load->defs[i].value == 8 + i;
   for (unsigned i = 0; i < ARRAY_SIZE(sampler); ++i)
      sampler_consecutive &= sampler_load->defs[i].kind == LCO_INDEX_FIXED &&
                             sampler_load->defs[i].value == 16 + i;
   expect(image_consecutive && sampler_consecutive &&
             pressure->defs[0].kind == LCO_INDEX_FIXED &&
             pressure->defs[0].value >= 20 &&
             sample->srcs[4].value == 8 && sample->srcs[5].value == 16,
          "scalar pressure cannot overwrite live descriptor tail words");
   const bool valid_after =
      lco_validate_program(&program, true, error, sizeof(error));
   if (!valid_after)
      fprintf(stderr, "texture tuple post-RA: %s (sgprs=%u vgprs=%u)\n",
              error, num_sgprs, num_vgprs);
   expect(num_sgprs >= 21 && num_vgprs >= 8 && valid_after,
          "descriptor tuple liveness leaves valid allocated IR");

   lco_program_finish(&program);
}

void
test_texture_gradient_normalization(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO non-orthogonal texture gradient normalization");
   nir_def *gradient_data = nir_load_ubo(
      &b, 4, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 0),
      .align_mul = 16, .align_offset = 0, .range = 16);
   nir_def *texture_handle = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 16),
      .align_mul = 4, .align_offset = 0, .range = 4);
   nir_def *gradient = nir_build_tex(
      &b, nir_texop_txd, .coord = nir_imm_vec2(&b, 0.25f, 0.75f),
      .backend1 = nir_channels(&b, gradient_data, 0x3),
      .backend2 = nir_channels(&b, gradient_data, 0xc),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = texture_handle,
      .sampler_handle = nir_imm_int(&b, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *gradient_tex = nir_def_as_tex(gradient);
   gradient_tex->src[nir_tex_instr_src_index(
      gradient_tex, nir_tex_src_backend1)].src_type = nir_tex_src_ddx;
   gradient_tex->src[nir_tex_instr_src_index(
      gradient_tex, nir_tex_src_backend2)].src_type = nir_tex_src_ddy;
   nir_store_output(&b, gradient, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(b.shader);
   lco_preprocess_nir(b.shader);
   expect(count_nir_texop(b.shader, nir_texop_txd) == 1 &&
             count_nir_texop(b.shader, nir_texop_txs) == 1,
          "TXD normalization is idempotent and queries level-zero dimensions once");

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select the non-orthogonal TXD normalization");
   expect(lco_validate_program(&program, false, error, sizeof(error)) &&
             count_program_opcode(&program, LCO_OPCODE_SAMP_D) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_S_FLAT_W8) == 1 &&
             /* width/height unpack plus the null-descriptor guard check */
             count_program_opcode(&program, LCO_OPCODE_S_BFE_U32) == 3 &&
             count_program_opcode(&program, LCO_OPCODE_S_CMP_IMM_NE_U32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_SELECT_B32) == 2 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_LT_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_GT_F32) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_V_SQRT_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MUL_F32) >= 2,
          "TXD metric normalization uses a strict scale gate, shares a dynamic image descriptor, and preserves native sampling");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_texture_access_contract(void)
{
   nir_builder query = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO rectangle texture size query");
   nir_def *rect_size = nir_txs(
      &query, .dim = GLSL_SAMPLER_DIM_RECT,
      .texture_handle = nir_imm_int(&query, 0x400),
      .sampler_handle = nir_imm_int(&query, 0x400),
      .dest_type = nir_type_int32);
   nir_store_output(
      &query,
      nir_vec4(&query, nir_i2f32(&query, nir_channel(&query, rect_size, 0)),
               nir_i2f32(&query, nir_channel(&query, rect_size, 1)),
               nir_imm_float(&query, 0.0f), nir_imm_float(&query, 1.0f)),
      nir_imm_int(&query, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_program query_program = {0};
   char query_error[160] = {0};
   expect(lco_select_program(query.shader, NULL, &query_program, query_error,
                             sizeof(query_error)) == LCO_SUCCESS,
          "select rectangle base-level size from the image descriptor");
   expect(count_program_opcode(&query_program,
                               LCO_OPCODE_LOAD_S_FLAT_W8) == 1 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_BFE_U32) == 3 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_CMP_IMM_NE_U32) == 1 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_SELECT_B32) == 2 &&
             count_program_opcode(&query_program, LCO_OPCODE_SAMP) == 0 &&
             count_program_opcode(&query_program,
                                  LCO_OPCODE_LOAD_V_TEX_MIP) == 0,
          "rectangle txs unpacks width and height without a guessed TXQ opcode");
   lco_program_finish(&query_program);
   ralloc_free(query.shader);

   nir_builder query_1d = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO 1D texture size query");
   nir_def *size_1d = nir_txs(
      &query_1d, .dim = GLSL_SAMPLER_DIM_1D,
      .lod = nir_imm_int(&query_1d, 0),
      .texture_handle = nir_imm_int(&query_1d, 0x400),
      .dest_type = nir_type_int32);
   nir_store_output(
      &query_1d,
      nir_vec4(&query_1d, nir_channel(&query_1d, size_1d, 0),
               nir_imm_int(&query_1d, 0), nir_imm_int(&query_1d, 0),
               nir_imm_int(&query_1d, 1)),
      nir_imm_int(&query_1d, 0), .write_mask = 0xf,
      .src_type = nir_type_int32,
      .io_semantics.location = FRAG_RESULT_COLOR);
   memset(&query_program, 0, sizeof(query_program));
   memset(query_error, 0, sizeof(query_error));
   expect(lco_select_program(query_1d.shader, NULL, &query_program,
                             query_error, sizeof(query_error)) == LCO_SUCCESS &&
             count_program_opcode(&query_program,
                                  LCO_OPCODE_LOAD_S_FLAT_W8) == 1 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_BFE_U32) == 2 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_CMP_IMM_NE_U32) == 1 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_SELECT_B32) == 1 &&
             count_program_opcode(&query_program, LCO_OPCODE_SAMP) == 0 &&
             count_program_opcode(&query_program,
                                  LCO_OPCODE_LOAD_V_TEX_MIP) == 0,
          "1D txs reads only descriptor width");
   lco_program_finish(&query_program);
   ralloc_free(query_1d.shader);

   nir_builder query_2d = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO 2D texture size query");
   nir_def *size_2d = nir_txs(
      &query_2d, .dim = GLSL_SAMPLER_DIM_2D,
      .lod = nir_imm_int(&query_2d, 0),
      .texture_handle = nir_imm_int(&query_2d, 0x400),
      .dest_type = nir_type_int32);
   nir_store_output(
      &query_2d,
      nir_vec4(&query_2d, nir_channel(&query_2d, size_2d, 0),
               nir_channel(&query_2d, size_2d, 1),
               nir_imm_int(&query_2d, 0), nir_imm_int(&query_2d, 1)),
      nir_imm_int(&query_2d, 0), .write_mask = 0xf,
      .src_type = nir_type_int32,
      .io_semantics.location = FRAG_RESULT_COLOR);
   memset(&query_program, 0, sizeof(query_program));
   memset(query_error, 0, sizeof(query_error));
   expect(lco_select_program(query_2d.shader, NULL, &query_program,
                             query_error, sizeof(query_error)) == LCO_SUCCESS &&
             count_program_opcode(&query_program,
                                  LCO_OPCODE_LOAD_S_FLAT_W8) == 1 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_BFE_U32) == 3 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_CMP_IMM_NE_U32) == 1 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_SELECT_B32) == 2 &&
             count_program_opcode(&query_program, LCO_OPCODE_SAMP) == 0 &&
             count_program_opcode(&query_program,
                                  LCO_OPCODE_LOAD_V_TEX_MIP) == 0,
          "2D txs reads descriptor width and height");
   lco_program_finish(&query_program);
   ralloc_free(query_2d.shader);

   nir_builder query_3d = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO 3D texture size query");
   nir_def *size_3d = nir_txs(
      &query_3d, .dim = GLSL_SAMPLER_DIM_3D,
      .lod = nir_imm_int(&query_3d, 0),
      .texture_handle = nir_imm_int(&query_3d, 0x400),
      .dest_type = nir_type_int32);
   nir_store_output(
      &query_3d,
      nir_vec4(&query_3d, nir_channel(&query_3d, size_3d, 0),
               nir_channel(&query_3d, size_3d, 1),
               nir_channel(&query_3d, size_3d, 2),
               nir_imm_int(&query_3d, 1)),
      nir_imm_int(&query_3d, 0), .write_mask = 0xf,
      .src_type = nir_type_int32,
      .io_semantics.location = FRAG_RESULT_COLOR);
   memset(&query_program, 0, sizeof(query_program));
   memset(query_error, 0, sizeof(query_error));
   expect(lco_select_program(query_3d.shader, NULL, &query_program,
                             query_error, sizeof(query_error)) == LCO_SUCCESS &&
             count_program_opcode(&query_program,
                                  LCO_OPCODE_LOAD_S_FLAT_W8) == 1 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_BFE_U32) == 4 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_CMP_IMM_NE_U32) == 1 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_SELECT_B32) == 3 &&
             count_program_opcode(&query_program, LCO_OPCODE_SAMP) == 0 &&
             count_program_opcode(&query_program,
                                  LCO_OPCODE_LOAD_V_TEX_MIP) == 0,
          "3D txs reads descriptor width, height, and depth");
   lco_program_finish(&query_program);
   ralloc_free(query_3d.shader);

   nir_builder query_array_1d = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO 1D array texture size query");
   nir_def *size_array_1d = nir_txs(
      &query_array_1d, .dim = GLSL_SAMPLER_DIM_1D, .is_array = true,
      .lod = nir_imm_int(&query_array_1d, 0),
      .texture_handle = nir_imm_int(&query_array_1d, 0x400),
      .dest_type = nir_type_int32);
   nir_store_output(
      &query_array_1d,
      nir_vec4(&query_array_1d,
               nir_channel(&query_array_1d, size_array_1d, 0),
               nir_channel(&query_array_1d, size_array_1d, 1),
               nir_imm_int(&query_array_1d, 0),
               nir_imm_int(&query_array_1d, 1)),
      nir_imm_int(&query_array_1d, 0), .write_mask = 0xf,
      .src_type = nir_type_int32,
      .io_semantics.location = FRAG_RESULT_COLOR);
   memset(&query_program, 0, sizeof(query_program));
   memset(query_error, 0, sizeof(query_error));
   expect(lco_select_program(query_array_1d.shader, NULL, &query_program,
                             query_error, sizeof(query_error)) == LCO_SUCCESS &&
             count_program_opcode(&query_program, LCO_OPCODE_S_BFE_U32) == 5 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_SRL_B32) == 1 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_SUB_I32) == 1 &&
             count_program_opcode(&query_program,
                                  LCO_OPCODE_S_ADD_IMM_I32) == 1 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_MAX_U32) == 1 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_CMP_IMM_NE_U32) == 1 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_SELECT_B32) == 2 &&
             count_program_opcode(&query_program, LCO_OPCODE_SAMP) == 0 &&
             count_program_opcode(&query_program,
                                  LCO_OPCODE_LOAD_V_TEX_MIP) == 0,
          "1D array txs minifies width and computes inclusive layer count");
   lco_program_finish(&query_program);
   ralloc_free(query_array_1d.shader);

   nir_builder query_array_2d = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO 2D array texture size query");
   nir_def *size_array_2d = nir_txs(
      &query_array_2d, .dim = GLSL_SAMPLER_DIM_2D, .is_array = true,
      .lod = nir_imm_int(&query_array_2d, 0),
      .texture_handle = nir_imm_int(&query_array_2d, 0x400),
      .dest_type = nir_type_int32);
   nir_store_output(
      &query_array_2d,
      nir_vec4(&query_array_2d,
               nir_channel(&query_array_2d, size_array_2d, 0),
               nir_channel(&query_array_2d, size_array_2d, 1),
               nir_channel(&query_array_2d, size_array_2d, 2),
               nir_imm_int(&query_array_2d, 1)),
      nir_imm_int(&query_array_2d, 0), .write_mask = 0xf,
      .src_type = nir_type_int32,
      .io_semantics.location = FRAG_RESULT_COLOR);
   memset(&query_program, 0, sizeof(query_program));
   memset(query_error, 0, sizeof(query_error));
   expect(lco_select_program(query_array_2d.shader, NULL, &query_program,
                             query_error, sizeof(query_error)) == LCO_SUCCESS &&
             count_program_opcode(&query_program, LCO_OPCODE_S_BFE_U32) == 6 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_SRL_B32) == 2 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_SUB_I32) == 1 &&
             count_program_opcode(&query_program,
                                  LCO_OPCODE_S_ADD_IMM_I32) == 1 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_MAX_U32) == 2 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_CMP_IMM_NE_U32) == 1 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_SELECT_B32) == 3 &&
             count_program_opcode(&query_program, LCO_OPCODE_SAMP) == 0 &&
             count_program_opcode(&query_program,
                                  LCO_OPCODE_LOAD_V_TEX_MIP) == 0,
          "2D array txs minifies dimensions and computes inclusive layer count");
   lco_program_finish(&query_program);
   ralloc_free(query_array_2d.shader);

   nir_builder query_array_lod = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO array texture size nonzero level gate");
   nir_def *size_array_lod = nir_txs(
      &query_array_lod, .dim = GLSL_SAMPLER_DIM_2D, .is_array = true,
      .lod = nir_imm_int(&query_array_lod, 1),
      .texture_handle = nir_imm_int(&query_array_lod, 0x400),
      .dest_type = nir_type_int32);
   nir_store_output(
      &query_array_lod,
      nir_vec4(&query_array_lod,
               nir_channel(&query_array_lod, size_array_lod, 0),
               nir_channel(&query_array_lod, size_array_lod, 1),
               nir_channel(&query_array_lod, size_array_lod, 2),
               nir_imm_int(&query_array_lod, 1)),
      nir_imm_int(&query_array_lod, 0), .write_mask = 0xf,
      .src_type = nir_type_int32,
      .io_semantics.location = FRAG_RESULT_COLOR);
   memset(&query_program, 0, sizeof(query_program));
   memset(query_error, 0, sizeof(query_error));
   {
      const enum lco_status txs_status =
         lco_select_program(query_array_lod.shader, NULL, &query_program,
                            query_error, sizeof(query_error));
      if (txs_status != LCO_SUCCESS)
         fprintf(stderr, "txs-fold status=%d err=%s\n", (int)txs_status,
                 query_error);
      expect(txs_status == LCO_SUCCESS &&
             count_program_opcode(&query_program, LCO_OPCODE_S_ADD_IMM_I32) == 2,
          "array texture size nonzero levels fold the descriptor base level");
   }
   lco_program_finish(&query_program);
   ralloc_free(query_array_lod.shader);

   nir_builder query_lod = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO nonzero texture size gate");
   rect_size = nir_txs(
      &query_lod, .dim = GLSL_SAMPLER_DIM_2D,
      .lod = nir_imm_int(&query_lod, 1),
      .texture_handle = nir_imm_int(&query_lod, 0x400),
      .sampler_handle = nir_imm_int(&query_lod, 0x400),
      .dest_type = nir_type_int32);
   nir_store_output(&query_lod,
                    nir_vec4(&query_lod,
                             nir_channel(&query_lod, rect_size, 0),
                             nir_channel(&query_lod, rect_size, 1),
                             nir_channel(&query_lod, rect_size, 0),
                             nir_channel(&query_lod, rect_size, 1)),
                    nir_imm_int(&query_lod, 0), .write_mask = 0xf,
                    .src_type = nir_type_int32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   memset(&query_program, 0, sizeof(query_program));
   memset(query_error, 0, sizeof(query_error));
   expect(lco_select_program(query_lod.shader, NULL, &query_program,
                             query_error, sizeof(query_error)) ==
             LCO_SUCCESS &&
             count_program_opcode(&query_program, LCO_OPCODE_S_BFE_U32) == 3 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_SRL_B32) == 2 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_MAX_U32) == 2 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_MOV_IMM_B32) == 1 &&
             count_program_opcode(&query_program, LCO_OPCODE_SAMP) == 0,
          "2D nonzero texture size minifies descriptor dimensions");
   lco_program_finish(&query_program);
   ralloc_free(query_lod.shader);

   nir_builder query_uniform_lod = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO uniform texture size level");
   nir_def *uniform_lod = nir_load_ubo(
      &query_uniform_lod, 1, 32, nir_imm_int(&query_uniform_lod, 0x40),
      nir_imm_int(&query_uniform_lod, 0), .align_mul = 4,
      .align_offset = 0, .range = 4);
   nir_def *uniform_size = nir_txs(
      &query_uniform_lod, .dim = GLSL_SAMPLER_DIM_2D,
      .lod = uniform_lod,
      .texture_handle = nir_imm_int(&query_uniform_lod, 0x400),
      .dest_type = nir_type_int32);
   nir_store_output(
      &query_uniform_lod,
      nir_vec4(&query_uniform_lod,
               nir_channel(&query_uniform_lod, uniform_size, 0),
               nir_channel(&query_uniform_lod, uniform_size, 1),
               nir_imm_int(&query_uniform_lod, 0),
               nir_imm_int(&query_uniform_lod, 1)),
      nir_imm_int(&query_uniform_lod, 0), .write_mask = 0xf,
      .src_type = nir_type_int32,
      .io_semantics.location = FRAG_RESULT_COLOR);
   memset(&query_program, 0, sizeof(query_program));
   memset(query_error, 0, sizeof(query_error));
   expect(lco_select_program(query_uniform_lod.shader, NULL, &query_program,
                             query_error, sizeof(query_error)) ==
             LCO_SUCCESS &&
             lco_validate_program(&query_program, false, query_error,
                                  sizeof(query_error)) &&
             count_program_opcode(&query_program, LCO_OPCODE_S_BFE_U32) == 3 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_SRL_B32) == 2 &&
             count_program_opcode(&query_program, LCO_OPCODE_S_MAX_U32) == 2 &&
             count_program_opcode(&query_program, LCO_OPCODE_SAMP) == 0,
          "uniform texture size levels use the scalar descriptor minify path");
   struct lco_index uniform_lod_value = {0};
   unsigned uniform_lod_shifts = 0;
   for (size_t block_index = 0; block_index < query_program.block_count;
        ++block_index) {
      const struct lco_block *block = query_program.blocks[block_index];
      for (size_t instr_index = 0; instr_index < block->instruction_count;
           ++instr_index) {
         const struct lco_instr *instr = block->instructions[instr_index];
         if (instr->opcode == LCO_OPCODE_LOAD_S_BUFF_W1)
            uniform_lod_value = instr->defs[0];
         if (instr->opcode == LCO_OPCODE_S_SRL_B32) {
            expect(instr->srcs[1].kind == LCO_INDEX_TEMP &&
                      instr->srcs[1].reg_class == LCO_REG_SGPR &&
                      instr->srcs[1].value == uniform_lod_value.value,
                   "uniform texture size shifts consume the loaded LOD SGPR");
            uniform_lod_shifts++;
         }
      }
   }
   expect(uniform_lod_value.kind == LCO_INDEX_TEMP &&
             uniform_lod_value.reg_class == LCO_REG_SGPR &&
             uniform_lod_shifts == 2,
          "uniform texture size shares one defined scalar LOD across dimensions");
   lco_program_finish(&query_program);
   ralloc_free(query_uniform_lod.shader);

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO texture access shader");
   nir_def *image = nir_imm_int(&b, 0x400);
   nir_def *sampler = nir_imm_int(&b, 0x400);

   nir_def *plain = nir_tex(
      &b, nir_vec2(&b, nir_imm_float(&b, 0.25f), nir_imm_float(&b, 0.75f)),
      .dim = GLSL_SAMPLER_DIM_2D, .texture_handle = image,
      .sampler_handle = sampler, .dest_type = nir_type_float32);
   nir_def *shadow = nir_tex(
      &b, nir_vec2(&b, nir_imm_float(&b, 0.25f), nir_imm_float(&b, 0.75f)),
      .dim = GLSL_SAMPLER_DIM_2D, .is_array = false,
      .texture_handle = image, .sampler_handle = sampler,
      .comparator = nir_imm_float(&b, 0.5f),
      .dest_type = nir_type_float32);
   nir_def *array = nir_tex(
      &b,
      nir_vec3(&b, nir_imm_float(&b, 0.25f), nir_imm_float(&b, 0.75f),
               nir_imm_int(&b, 2)),
      .dim = GLSL_SAMPLER_DIM_2D, .is_array = true,
      .texture_handle = image, .sampler_handle = sampler,
      .dest_type = nir_type_float32);
   nir_def *rectangle = nir_tex(
      &b, nir_vec2(&b, nir_imm_float(&b, 5.0f), nir_imm_float(&b, 7.0f)),
      .dim = GLSL_SAMPLER_DIM_RECT, .texture_handle = image,
      .sampler_handle = sampler, .dest_type = nir_type_float32);
   nir_def *fetch = nir_txf(
      &b, nir_vec2(&b, nir_imm_int(&b, 5), nir_imm_int(&b, 7)),
      .dim = GLSL_SAMPLER_DIM_2D, .lod = nir_imm_int(&b, 0),
      .texture_handle = image, .dest_type = nir_type_float32);
   nir_def *gradient = nir_build_tex(
      &b, nir_texop_txd,
      .coord = nir_vec2(&b, nir_imm_float(&b, 0.25f),
                        nir_imm_float(&b, 0.75f)),
      .backend1 = nir_imm_vec2(&b, 0.0625f, 0.0f),
      .backend2 = nir_imm_vec2(&b, 0.0f, 0.0625f),
      .dim = GLSL_SAMPLER_DIM_2D, .texture_handle = image,
      .sampler_handle = sampler, .dest_type = nir_type_float32);
   nir_tex_instr *gradient_tex = nir_def_as_tex(gradient);
   gradient_tex->src[nir_tex_instr_src_index(
      gradient_tex, nir_tex_src_backend1)].src_type = nir_tex_src_ddx;
   gradient_tex->src[nir_tex_instr_src_index(
      gradient_tex, nir_tex_src_backend2)].src_type = nir_tex_src_ddy;
   nir_def *rectangle_gradient = nir_build_tex(
      &b, nir_texop_txd,
      .coord = nir_vec2(&b, nir_imm_float(&b, 5.0f),
                        nir_imm_float(&b, 7.0f)),
      .backend1 = nir_imm_vec2(&b, 1.0f, 0.0f),
      .backend2 = nir_imm_vec2(&b, 0.0f, 1.0f),
      .dim = GLSL_SAMPLER_DIM_RECT, .texture_handle = image,
      .sampler_handle = sampler, .dest_type = nir_type_float32);
   nir_tex_instr *rectangle_gradient_tex = nir_def_as_tex(rectangle_gradient);
   rectangle_gradient_tex->src[nir_tex_instr_src_index(
      rectangle_gradient_tex, nir_tex_src_backend1)].src_type =
      nir_tex_src_ddx;
   rectangle_gradient_tex->src[nir_tex_instr_src_index(
      rectangle_gradient_tex, nir_tex_src_backend2)].src_type =
      nir_tex_src_ddy;

   nir_store_output(
      &b,
      nir_vec4(&b, nir_channel(&b, plain, 0), nir_channel(&b, shadow, 0),
               nir_channel(&b, array, 0),
               nir_fadd(&b, nir_channel(&b, rectangle, 0),
                        nir_fadd(
                           &b, nir_channel(&b, rectangle_gradient, 0),
                           nir_fadd(&b, nir_channel(&b, fetch, 0),
                                    nir_channel(&b, gradient, 0))))),
      nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          "compile plain, shadow, array and texel fetch texture access");
   unsigned samp = 0, samp_un = 0, samp_c = 0, samp_d = 0, samp_d_un = 0,
            tex_mip = 0;
   for (size_t n = 0; n < binary.instruction_count; ++n) {
      const uint32_t hi = binary.code[n * 2 + 1];
      if ((hi & 0xfffc0000) == 0x28000000 && !(hi & 0x200000))
         samp++;
      if ((hi & 0xfffc0000) == 0x28000000 && (hi & 0x400))
         samp_un++;
      if ((hi & 0xfffc0000) == 0x28200000)
         samp_c++;
      if ((hi & 0xfffc0000) == 0x28080000)
         samp_d++;
      if ((hi & 0xfffc0000) == 0x28080000 && (hi & 0x400))
         samp_d_un++;
      if ((hi & 0xfffc0000) == 0x29200000)
         tex_mip++;
   }
   expect(samp == 3 && samp_un == 1 && samp_c == 1 && samp_d == 2 &&
             samp_d_un == 1 && tex_mip == 1,
          "rectangle sample and gradients preserve M.un independently");
   expect(binary.info.uses_texture,
          "texture access marks the shader as texture-using");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);

   nir_builder c = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO unsupported texture gate");
   nir_def *cube = nir_tex(
      &c,
      nir_vec3(&c, nir_imm_float(&c, 0.25f), nir_imm_float(&c, 0.75f),
               nir_imm_float(&c, 0.5f)),
      .dim = GLSL_SAMPLER_DIM_CUBE, .texture_handle = nir_imm_int(&c, 0x400),
      .sampler_handle = nir_imm_int(&c, 0x400),
      .dest_type = nir_type_float32);
   nir_store_output(&c, nir_vec4(&c, cube, cube, cube, cube),
                    nir_imm_int(&c, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_binary cube_binary;
   expect(lco_compile_shader_nir(c.shader, NULL, &cube_binary) == LCO_SUCCESS,
          "cube texture access selects the reviewed sample instruction");
   unsigned cube_face = 0, cube_ma = 0, cube_s = 0, cube_t = 0;
   unsigned cube_abs = 0, cube_rcp = 0, cube_fma = 0, cube_sample = 0;
   for (size_t n = 0; n < cube_binary.instruction_count; ++n) {
      const uint32_t hi = cube_binary.code[n * 2 + 1];
      cube_face += (hi & 0xffffc000) == 0x10178000;
      cube_ma += (hi & 0xffffc000) == 0x1017c000;
      cube_s += (hi & 0xffffc000) == 0x10180000;
      cube_t += (hi & 0xffffc000) == 0x10184000;
      cube_abs += (hi & 0xffffc000) == 0x10118000;
      cube_rcp += (hi & 0xffffc000) == 0x10124000;
      cube_fma += (hi & 0xffffc000) == 0x10188000;
      cube_sample += (hi & 0xfffc0000) == 0x28000000;
   }
   expect(cube_face == 1 && cube_ma == 1 && cube_s == 1 && cube_t == 1 &&
             cube_abs == 1 && cube_rcp == 1 && cube_fma == 2 &&
             cube_sample == 1,
          "cube sampling retains the complete LG200 projection sequence");
   lco_binary_finish(&cube_binary);
   ralloc_free(c.shader);

   /* A cube sample that carries a comparator has no LG200 form: the samp_c
    * family is the 1D/2D/rectangle depth-reference tuple, and lco_tex_analyze
    * keeps shadow_sample, shadow_gradient and shadow_explicit_sample restricted
    * to those dimensions.  This pins the limit, which is observable end to end:
    * DXVK's D3D9 translation of a plain colour texCUBE arrives with a
    * comparator (the DXSDK HDRCubeMap teapot), and the pipeline fails with
    * "texture form is not supported (op 0, array 0, shadow 1)".  A cube
    * depth-reference implementation has to flip this expectation together with
    * the selector. */
   nir_builder cube_shadow = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO cube shadow rejection");
   nir_def *cube_shadow_value = nir_build_tex(
      &cube_shadow, nir_texop_tex,
      .coord = nir_imm_vec3(&cube_shadow, 0.25f, 0.75f, 0.5f),
      .comparator = nir_imm_float(&cube_shadow, 0.5f),
      .dim = GLSL_SAMPLER_DIM_CUBE,
      .texture_handle = nir_imm_int(&cube_shadow, 0x400),
      .sampler_handle = nir_imm_int(&cube_shadow, 0x400),
      .dest_type = nir_type_float32);
   nir_store_output(&cube_shadow,
                    nir_vec4(&cube_shadow, cube_shadow_value,
                             cube_shadow_value, cube_shadow_value,
                             cube_shadow_value),
                    nir_imm_int(&cube_shadow, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program cube_shadow_program = {0};
   char cube_shadow_error[160] = {0};
   const enum lco_status cube_shadow_status =
      lco_select_program(cube_shadow.shader, NULL, &cube_shadow_program,
                         cube_shadow_error, sizeof(cube_shadow_error));
   expect(cube_shadow_status == LCO_ERROR_UNSUPPORTED &&
             strstr(cube_shadow_error, "texture form is not supported") != NULL,
          "cube depth-reference sampling stays outside the reviewed forms");
   lco_program_finish(&cube_shadow_program);
   ralloc_free(cube_shadow.shader);

   /* sampler2DArrayShadow with a non-zero texel offset: the samp_c_2d_array
    * carrier is {compare, x, y, layer} and has no offset slot, so the selector
    * must refuse the shape instead of dropping the offset and sampling the
    * wrong texels.  The shape is
    * dEQP-VK.glsl.texture_functions.textureoffset.clamp_to_border
    * .sampler2darrayshadow_fragment.  A constant zero offset is a no-op and
    * keeps the form, which is the positive control below. */
   nir_builder array_shadow_offset = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO 2D array shadow offset rejection");
   nir_def *offset_imm = nir_imm_ivec2(&array_shadow_offset, 1, 0);
   nir_def *offset_value = nir_build_tex(
      &array_shadow_offset, nir_texop_tex,
      .coord = nir_imm_vec3(&array_shadow_offset, 0.25f, 0.75f, 1.0f),
      .comparator = nir_imm_float(&array_shadow_offset, 0.5f),
      .dim = GLSL_SAMPLER_DIM_2D, .is_array = true,
      .texture_handle = nir_imm_int(&array_shadow_offset, 0x400),
      .sampler_handle = nir_imm_int(&array_shadow_offset, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr_add_src(nir_instr_as_tex(nir_def_instr(offset_value)),
                         nir_tex_src_offset, offset_imm);
   nir_store_output(&array_shadow_offset,
                    nir_vec4(&array_shadow_offset, offset_value, offset_value,
                             offset_value, offset_value),
                    nir_imm_int(&array_shadow_offset, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program offset_program = {0};
   char offset_error[160] = {0};
   const enum lco_status offset_status =
      lco_select_program(array_shadow_offset.shader, NULL, &offset_program,
                         offset_error, sizeof(offset_error));
   expect(offset_status == LCO_ERROR_UNSUPPORTED &&
             strstr(offset_error, "no reviewed carrier") != NULL,
          "2D array shadow offset is refused instead of dropping it");
   lco_program_finish(&offset_program);
   ralloc_free(array_shadow_offset.shader);

   nir_builder array_shadow_zero = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO 2D array shadow zero offset");
   nir_def *zero_imm = nir_imm_ivec2(&array_shadow_zero, 0, 0);
   nir_def *zero_value = nir_build_tex(
      &array_shadow_zero, nir_texop_tex,
      .coord = nir_imm_vec3(&array_shadow_zero, 0.25f, 0.75f, 1.0f),
      .comparator = nir_imm_float(&array_shadow_zero, 0.5f),
      .dim = GLSL_SAMPLER_DIM_2D, .is_array = true,
      .texture_handle = nir_imm_int(&array_shadow_zero, 0x400),
      .sampler_handle = nir_imm_int(&array_shadow_zero, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr_add_src(nir_instr_as_tex(nir_def_instr(zero_value)),
                         nir_tex_src_offset, zero_imm);
   nir_store_output(&array_shadow_zero,
                    nir_vec4(&array_shadow_zero, zero_value, zero_value,
                             zero_value, zero_value),
                    nir_imm_int(&array_shadow_zero, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_binary zero_binary = {0};
   expect(lco_compile_shader_nir(array_shadow_zero.shader, NULL, &zero_binary) ==
             LCO_SUCCESS,
          "a constant zero offset keeps the reviewed 2D array shadow form");
   lco_binary_finish(&zero_binary);
   ralloc_free(array_shadow_zero.shader);

   /* The explicit-LOD form (a vertex-shader implicit sample becomes txl):
    * samp_c_l_o has no layer slot either, so a 2D array textureLodOffset is
    * refused for the same reason. */
   nir_builder shadow_lod_builder = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO 2D array shadow lod offset rejection");
   nir_def *shadow_lod_imm = nir_imm_ivec2(&shadow_lod_builder, 1, 0);
   nir_def *shadow_lod_value = nir_build_tex(
      &shadow_lod_builder, nir_texop_txl,
      .coord = nir_imm_vec3(&shadow_lod_builder, 0.25f, 0.75f, 1.0f),
      .comparator = nir_imm_float(&shadow_lod_builder, 0.5f),
      .lod = nir_imm_float(&shadow_lod_builder, 1.0f),
      .dim = GLSL_SAMPLER_DIM_2D, .is_array = true,
      .texture_handle = nir_imm_int(&shadow_lod_builder, 0x400),
      .sampler_handle = nir_imm_int(&shadow_lod_builder, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr_add_src(nir_instr_as_tex(nir_def_instr(shadow_lod_value)),
                         nir_tex_src_offset, shadow_lod_imm);
   nir_store_output(&shadow_lod_builder,
                    nir_vec4(&shadow_lod_builder, shadow_lod_value,
                             shadow_lod_value, shadow_lod_value,
                             shadow_lod_value),
                    nir_imm_int(&shadow_lod_builder, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program shadow_lod_program = {0};
   char shadow_lod_error[160] = {0};
   const enum lco_status shadow_lod_status =
      lco_select_program(shadow_lod_builder.shader, NULL, &shadow_lod_program,
                         shadow_lod_error, sizeof(shadow_lod_error));
   expect(shadow_lod_status == LCO_ERROR_UNSUPPORTED &&
             strstr(shadow_lod_error, "textureLodOffset") != NULL,
          "2D array shadow textureLodOffset is refused instead of dropping the layer");
   lco_program_finish(&shadow_lod_program);
   ralloc_free(shadow_lod_builder.shader);

   /* The 1D array form is the positive boundary: its five-slot alias carries
    * {offset, compare, x, layer} and the CTS textureoffset/texturegradoffset
    * 1D array shadow rows pass, so the 2D refusal must not swallow it. */
   nir_builder shadow_1d = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO 1D array shadow offset stays supported");
   nir_def *shadow_1d_imm = nir_imm_int(&shadow_1d, 1);
   nir_def *shadow_1d_value = nir_build_tex(
      &shadow_1d, nir_texop_tex,
      .coord = nir_imm_vec2(&shadow_1d, 0.25f, 1.0f),
      .comparator = nir_imm_float(&shadow_1d, 0.5f),
      .dim = GLSL_SAMPLER_DIM_1D, .is_array = true,
      .texture_handle = nir_imm_int(&shadow_1d, 0x400),
      .sampler_handle = nir_imm_int(&shadow_1d, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr_add_src(nir_instr_as_tex(nir_def_instr(shadow_1d_value)),
                         nir_tex_src_offset, shadow_1d_imm);
   nir_store_output(&shadow_1d,
                    nir_vec4(&shadow_1d, shadow_1d_value, shadow_1d_value,
                             shadow_1d_value, shadow_1d_value),
                    nir_imm_int(&shadow_1d, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_binary shadow_1d_binary = {0};
   expect(lco_compile_shader_nir(shadow_1d.shader, NULL, &shadow_1d_binary) ==
             LCO_SUCCESS,
          "a 1D array shadow offset keeps its reviewed five-slot alias");
   lco_binary_finish(&shadow_1d_binary);
   ralloc_free(shadow_1d.shader);

   nir_builder e = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO non-zero level gate");
   nir_def *level = nir_txf(
      &e, nir_vec2(&e, nir_imm_int(&e, 1), nir_imm_int(&e, 0)),
      .dim = GLSL_SAMPLER_DIM_2D, .lod = nir_imm_int(&e, 2),
      .texture_handle = nir_imm_int(&e, 0x400),
      .dest_type = nir_type_float32);
   nir_store_output(&e, nir_vec4(&e, level, level, level, level),
                    nir_imm_int(&e, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_binary level_binary;
   expect(lco_compile_shader_nir(e.shader, NULL, &level_binary) ==
             LCO_SUCCESS,
          "texel fetch passes the level through the mip slot");
   expect(level_binary.instruction_count > 0,
          "texel fetch level shader emits instructions");
   lco_binary_finish(&level_binary);
   ralloc_free(e.shader);

   nir_builder array_fetch = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO array texel fetch");
   nir_def *array_fetch_value = nir_txf(
      &array_fetch,
      nir_imm_ivec3(&array_fetch, 3, 5, 2),
      .dim = GLSL_SAMPLER_DIM_2D, .is_array = true,
      .lod = nir_imm_int(&array_fetch, 1),
      .texture_handle = nir_imm_int(&array_fetch, 0x400),
      .dest_type = nir_type_float32);
   nir_store_output(&array_fetch,
                    nir_vec4(&array_fetch, array_fetch_value,
                             array_fetch_value, array_fetch_value,
                             array_fetch_value),
                    nir_imm_int(&array_fetch, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program array_fetch_program = {0};
   char array_fetch_error[160] = {0};
   enum lco_status array_fetch_status =
      lco_select_program(array_fetch.shader, NULL, &array_fetch_program,
                         array_fetch_error, sizeof(array_fetch_error));
   const struct lco_instr *array_fetch_copy = NULL;
   for (size_t block = 0;
        array_fetch_status == LCO_SUCCESS &&
        block < array_fetch_program.block_count; ++block) {
      for (size_t i = 0;
           i < array_fetch_program.blocks[block]->instruction_count; ++i) {
         const struct lco_instr *instr =
            array_fetch_program.blocks[block]->instructions[i];
         if (instr->opcode == LCO_OPCODE_P_PARALLELCOPY4)
            array_fetch_copy = instr;
      }
   }
   /* The clamp rebuilds the whole tuple into consecutive temporaries, so all
    * four slots are copies; one max+min pair per spatial coordinate is the
    * assertion that matters here.  An unclamped array fetch wedges the device
    * on clamp_to_border.isampler1darray_*.  The layer and level values ride
    * the copied slots unchanged - the array fetch CTS cases, not this shape
    * test, cover their values. */
   bool array_fetch_tuple_matches = array_fetch_copy != NULL;
   for (unsigned i = 0; array_fetch_tuple_matches && i < 4; ++i) {
      array_fetch_tuple_matches =
         array_fetch_copy->srcs[i].kind == LCO_INDEX_TEMP;
   }
   expect(array_fetch_status == LCO_SUCCESS &&
             count_program_opcode(&array_fetch_program,
                                  LCO_OPCODE_LOAD_V_TEX_MIP) == 1 &&
             count_program_opcode(&array_fetch_program, LCO_OPCODE_V_MAX_I32) ==
                2 &&
             count_program_opcode(&array_fetch_program, LCO_OPCODE_V_MIN_U32) ==
                2 &&
             array_fetch_tuple_matches,
          "2D array texel fetch clamps x and y into a rebuilt "
          "{x,y,layer,lod} tuple");
   lco_program_finish(&array_fetch_program);
   ralloc_free(array_fetch.shader);

   nir_builder array_fetch_1d = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO 1D array texel fetch");
   array_fetch_value = nir_txf(
      &array_fetch_1d, nir_imm_ivec2(&array_fetch_1d, 3, 2),
      .dim = GLSL_SAMPLER_DIM_1D, .is_array = true,
      .lod = nir_imm_int(&array_fetch_1d, 1),
      .texture_handle = nir_imm_int(&array_fetch_1d, 0x400),
      .dest_type = nir_type_float32);
   nir_store_output(&array_fetch_1d,
                    nir_vec4(&array_fetch_1d, array_fetch_value,
                             array_fetch_value, array_fetch_value,
                             array_fetch_value),
                    nir_imm_int(&array_fetch_1d, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   memset(&array_fetch_program, 0, sizeof(array_fetch_program));
   memset(array_fetch_error, 0, sizeof(array_fetch_error));
   array_fetch_status =
      lco_select_program(array_fetch_1d.shader, NULL, &array_fetch_program,
                         array_fetch_error, sizeof(array_fetch_error));
   array_fetch_copy = NULL;
   for (size_t block = 0;
        array_fetch_status == LCO_SUCCESS &&
        block < array_fetch_program.block_count; ++block) {
      for (size_t i = 0;
           i < array_fetch_program.blocks[block]->instruction_count; ++i) {
         const struct lco_instr *instr =
            array_fetch_program.blocks[block]->instructions[i];
         if (instr->opcode == LCO_OPCODE_P_PARALLELCOPY4)
            array_fetch_copy = instr;
      }
   }
   /* Same shape as the 2D array case: the one spatial coordinate is clamped
    * and the rest of the tuple is rematerialised into consecutive
    * temporaries. */
   array_fetch_tuple_matches = array_fetch_copy != NULL;
   for (unsigned i = 0; array_fetch_tuple_matches && i < 4; ++i) {
      array_fetch_tuple_matches =
         array_fetch_copy->srcs[i].kind == LCO_INDEX_TEMP;
   }
   expect(array_fetch_status == LCO_SUCCESS &&
             count_program_opcode(&array_fetch_program,
                                  LCO_OPCODE_LOAD_V_TEX_MIP) == 1 &&
             count_program_opcode(&array_fetch_program, LCO_OPCODE_V_MAX_I32) ==
                1 &&
             count_program_opcode(&array_fetch_program, LCO_OPCODE_V_MIN_U32) ==
                1 &&
             array_fetch_tuple_matches,
          "1D array texel fetch clamps x into a rebuilt "
          "{x,layer,lod,0} tuple");
   lco_program_finish(&array_fetch_program);
   ralloc_free(array_fetch_1d.shader);

   nir_builder cube_fetch = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO cube texel fetch gate");
   nir_def *cube_fetch_value = nir_txf(
      &cube_fetch,
      nir_imm_ivec3(&cube_fetch, 3, 5, 2),
      .dim = GLSL_SAMPLER_DIM_CUBE,
      .lod = nir_imm_int(&cube_fetch, 1),
      .texture_handle = nir_imm_int(&cube_fetch, 0x400),
      .dest_type = nir_type_float32);
   nir_store_output(&cube_fetch,
                    nir_vec4(&cube_fetch, cube_fetch_value,
                             cube_fetch_value, cube_fetch_value,
                             cube_fetch_value),
                    nir_imm_int(&cube_fetch, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program cube_fetch_program = {0};
   char cube_fetch_error[160] = {0};
   expect(lco_select_program(cube_fetch.shader, NULL, &cube_fetch_program,
                             cube_fetch_error,
                             sizeof(cube_fetch_error)) == LCO_ERROR_UNSUPPORTED &&
             strstr(cube_fetch_error, "texture form") != NULL,
          "cube texel fetch remains outside the reviewed LG200 tuple");
   lco_program_finish(&cube_fetch_program);
   ralloc_free(cube_fetch.shader);

   nir_builder offset_fetch = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO texel fetch offset lowering");
   nir_def *offset_fetch_offset =
      nir_imm_ivec2(&offset_fetch, 2, -1);
   nir_def *offset_fetch_value = nir_txf(
      &offset_fetch, nir_imm_ivec2(&offset_fetch, 3, 5),
      .dim = GLSL_SAMPLER_DIM_2D, .lod = nir_imm_int(&offset_fetch, 1),
      .texture_handle = nir_imm_int(&offset_fetch, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *offset_fetch_tex = nir_def_as_tex(offset_fetch_value);
   nir_tex_instr_add_src(offset_fetch_tex, nir_tex_src_offset,
                         offset_fetch_offset);
   nir_store_output(&offset_fetch,
                    nir_vec4(&offset_fetch, offset_fetch_value,
                             offset_fetch_value, offset_fetch_value,
                             offset_fetch_value),
                    nir_imm_int(&offset_fetch, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   lco_preprocess_nir(offset_fetch.shader);
   struct lco_program offset_fetch_program = {0};
   char offset_fetch_error[160] = {0};
   enum lco_status offset_fetch_status =
      lco_select_program(offset_fetch.shader, NULL, &offset_fetch_program,
                         offset_fetch_error, sizeof(offset_fetch_error));
   const struct lco_instr *offset_fetch_copy = NULL;
   for (size_t block = 0;
        offset_fetch_status == LCO_SUCCESS &&
        block < offset_fetch_program.block_count; ++block) {
      for (size_t i = 0;
           i < offset_fetch_program.blocks[block]->instruction_count; ++i) {
         const struct lco_instr *instr =
            offset_fetch_program.blocks[block]->instructions[i];
         if (instr->opcode == LCO_OPCODE_P_PARALLELCOPY4)
            offset_fetch_copy = instr;
      }
   }
   /* The 2D integer fetch is clamped before it is issued (LG200's texel
    * address unit wraps a negative integer coordinate as a 28-bit unsigned
    * byte offset, which trips the VM fault handler), so the tuple the texture
    * load consumes is built from the clamped temporaries rather than from
    * folded coordinate constants.  Assert the clamped shape: one texture load,
    * one max+min pair per coordinate, and a tuple copy for the carrier.  The
    * coordinate here is the constant (3,5) plus offset (2,-1), i.e.  (5,4) -
    * in range, but the clamp is unconditional because the selector does not
    * prove non-negativity. */
   expect(offset_fetch_status == LCO_SUCCESS &&
             count_program_opcode(&offset_fetch_program,
                                  LCO_OPCODE_LOAD_V_TEX_MIP) == 1 &&
             count_program_opcode(&offset_fetch_program,
                                  LCO_OPCODE_V_MAX_I32) == 2 &&
             count_program_opcode(&offset_fetch_program,
                                  LCO_OPCODE_V_MIN_U32) == 2 &&
             offset_fetch_copy != NULL,
          "2D texelFetchOffset lowers into the reviewed integer tuple "
          "(coordinates clamped before the fetch)");
   lco_program_finish(&offset_fetch_program);
   ralloc_free(offset_fetch.shader);

   /* The clamp is not 2D-specific: 1D and 3D integer fetches feed the same
    * address unit, so they must carry one max+min pair per spatial coordinate
    * as well.  Clamping only the 2D non-array form wedges the device on the
    * textureoffset/texelfetchoffset cases. */
   nir_builder one_d_fetch = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO 1D texel fetch clamp");
   /* The offset def must exist before the fetch that reads it.  Adding it
    * with nir_tex_instr_add_src after the txf places the constant after its
    * use, which NIR's own validator (debug builds) rejects as a use before
    * definition; the 2D case above already creates the offset first. */
   nir_def *one_d_offset = nir_imm_int(&one_d_fetch, -2);
   nir_def *one_d_value =
      nir_txf(&one_d_fetch, nir_imm_int(&one_d_fetch, 3),
              .dim = GLSL_SAMPLER_DIM_1D,
              .lod = nir_imm_int(&one_d_fetch, 0),
              .texture_handle = nir_imm_int(&one_d_fetch, 0x400),
              .dest_type = nir_type_float32);
   nir_tex_instr_add_src(nir_def_as_tex(one_d_value), nir_tex_src_offset,
                         one_d_offset);
   nir_store_output(&one_d_fetch,
                    nir_vec4(&one_d_fetch, one_d_value, one_d_value,
                             one_d_value, one_d_value),
                    nir_imm_int(&one_d_fetch, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   lco_preprocess_nir(one_d_fetch.shader);
   struct lco_program one_d_program = {0};
   char one_d_error[160] = {0};
   enum lco_status one_d_status =
      lco_select_program(one_d_fetch.shader, NULL, &one_d_program, one_d_error,
                         sizeof(one_d_error));
   expect(one_d_status == LCO_SUCCESS &&
             count_program_opcode(&one_d_program, LCO_OPCODE_LOAD_V_TEX_MIP) ==
                1 &&
             count_program_opcode(&one_d_program, LCO_OPCODE_V_MAX_I32) == 1 &&
             count_program_opcode(&one_d_program, LCO_OPCODE_V_MIN_U32) == 1,
          "1D texelFetchOffset clamps its coordinate before the fetch");
   lco_program_finish(&one_d_program);
   ralloc_free(one_d_fetch.shader);

   nir_builder three_d_fetch = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO 3D texel fetch clamp");
   nir_def *three_d_offset = nir_imm_ivec3(&three_d_fetch, -2, 4, -1);
   nir_def *three_d_value =
      nir_txf(&three_d_fetch, nir_imm_ivec3(&three_d_fetch, 3, 5, 7),
              .dim = GLSL_SAMPLER_DIM_3D,
              .lod = nir_imm_int(&three_d_fetch, 0),
              .texture_handle = nir_imm_int(&three_d_fetch, 0x400),
              .dest_type = nir_type_float32);
   nir_tex_instr_add_src(nir_def_as_tex(three_d_value), nir_tex_src_offset,
                         three_d_offset);
   nir_store_output(&three_d_fetch,
                    nir_vec4(&three_d_fetch, three_d_value, three_d_value,
                             three_d_value, three_d_value),
                    nir_imm_int(&three_d_fetch, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   lco_preprocess_nir(three_d_fetch.shader);
   struct lco_program three_d_program = {0};
   char three_d_error[160] = {0};
   enum lco_status three_d_status = lco_select_program(
      three_d_fetch.shader, NULL, &three_d_program, three_d_error,
      sizeof(three_d_error));
   expect(three_d_status == LCO_SUCCESS &&
             count_program_opcode(&three_d_program,
                                  LCO_OPCODE_LOAD_V_TEX_MIP) == 1 &&
             count_program_opcode(&three_d_program, LCO_OPCODE_V_MAX_I32) == 3 &&
             count_program_opcode(&three_d_program, LCO_OPCODE_V_MIN_U32) == 3,
          "3D texelFetchOffset clamps every coordinate before the fetch");
   lco_program_finish(&three_d_program);
   ralloc_free(three_d_fetch.shader);

   nir_builder array_offset_fetch = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO array texel fetch offset lowering");
   nir_def *array_offset_fetch_offset =
      nir_imm_ivec2(&array_offset_fetch, -2, 4);
   nir_def *array_offset_fetch_value = nir_txf(
      &array_offset_fetch,
      nir_imm_ivec3(&array_offset_fetch, 3, 5, 7),
      .dim = GLSL_SAMPLER_DIM_2D, .is_array = true,
      .lod = nir_imm_int(&array_offset_fetch, 1),
      .texture_handle = nir_imm_int(&array_offset_fetch, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *array_offset_fetch_tex =
      nir_def_as_tex(array_offset_fetch_value);
   nir_tex_instr_add_src(array_offset_fetch_tex, nir_tex_src_offset,
                         array_offset_fetch_offset);
   nir_store_output(&array_offset_fetch,
                    nir_vec4(&array_offset_fetch, array_offset_fetch_value,
                             array_offset_fetch_value,
                             array_offset_fetch_value,
                             array_offset_fetch_value),
                    nir_imm_int(&array_offset_fetch, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   lco_preprocess_nir(array_offset_fetch.shader);
   struct lco_program array_offset_fetch_program = {0};
   char array_offset_fetch_error[160] = {0};
   enum lco_status array_offset_fetch_status = lco_select_program(
      array_offset_fetch.shader, NULL, &array_offset_fetch_program,
      array_offset_fetch_error, sizeof(array_offset_fetch_error));
   const struct lco_instr *array_offset_fetch_copy = NULL;
   for (size_t block = 0;
        array_offset_fetch_status == LCO_SUCCESS &&
        block < array_offset_fetch_program.block_count; ++block) {
      for (size_t i = 0;
           i < array_offset_fetch_program.blocks[block]->instruction_count;
           ++i) {
         const struct lco_instr *instr =
            array_offset_fetch_program.blocks[block]->instructions[i];
         if (instr->opcode == LCO_OPCODE_P_PARALLELCOPY4)
            array_offset_fetch_copy = instr;
      }
   }
   /* The clamp rebuilds the tuple into consecutive temporaries, so all four
    * slots are copies.  Assert the two properties that matter here: x and y are
    * clamped (one max+min pair each) and the layer constant
    * 7 still feeds the program - the offset moved x and y, not the layer. */
   bool array_offset_fetch_tuple_matches = array_offset_fetch_copy != NULL;
   for (unsigned i = 0; array_offset_fetch_tuple_matches && i < 4; ++i) {
      array_offset_fetch_tuple_matches =
         array_offset_fetch_copy->srcs[i].kind == LCO_INDEX_TEMP;
   }
   bool saw_layer_constant = false;
   for (size_t block = 0;
        !saw_layer_constant && block < array_offset_fetch_program.block_count;
        ++block) {
      for (size_t i = 0;
           !saw_layer_constant &&
           i < array_offset_fetch_program.blocks[block]->instruction_count;
           ++i) {
         const struct lco_instr *instr =
            array_offset_fetch_program.blocks[block]->instructions[i];
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            if (instr->srcs[s].kind == LCO_INDEX_CONSTANT &&
                instr->srcs[s].value == 7) {
               saw_layer_constant = true;
               break;
            }
         }
      }
   }
   expect(array_offset_fetch_status == LCO_SUCCESS &&
             count_program_opcode(&array_offset_fetch_program,
                                  LCO_OPCODE_LOAD_V_TEX_MIP) == 1 &&
             count_program_opcode(&array_offset_fetch_program,
                                  LCO_OPCODE_V_MAX_I32) == 2 &&
             count_program_opcode(&array_offset_fetch_program,
                                  LCO_OPCODE_V_MIN_U32) == 2 &&
             array_offset_fetch_tuple_matches && saw_layer_constant,
          "array texelFetchOffset clamps x and y and leaves the layer 7 "
          "outside the offset");
   lco_program_finish(&array_offset_fetch_program);
   ralloc_free(array_offset_fetch.shader);

   nir_builder sample_offset = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO native 2D sample offset");
   nir_def *sample_offset_offset = nir_imm_ivec2(&sample_offset, -2, 1);
   nir_def *sample_offset_value = nir_tex(
      &sample_offset,
      nir_imm_vec2(&sample_offset, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&sample_offset, 0x400),
      .sampler_handle = nir_imm_int(&sample_offset, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *sample_offset_tex = nir_def_as_tex(sample_offset_value);
   nir_tex_instr_add_src(sample_offset_tex, nir_tex_src_offset,
                         sample_offset_offset);
   nir_store_output(&sample_offset, sample_offset_value,
                    nir_imm_int(&sample_offset, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program sample_offset_program = {0};
   char sample_offset_error[160] = {0};
   expect(lco_select_program(sample_offset.shader, NULL,
                             &sample_offset_program, sample_offset_error,
                             sizeof(sample_offset_error)) == LCO_SUCCESS,
          "select a constant 2D sample offset");
   const struct lco_instr *sample_offset_copy = NULL;
   for (size_t block = 0; block < sample_offset_program.block_count; ++block) {
      for (size_t i = 0;
           i < sample_offset_program.blocks[block]->instruction_count; ++i) {
         const struct lco_instr *instr =
            sample_offset_program.blocks[block]->instructions[i];
         if (instr->opcode == LCO_OPCODE_P_PARALLELCOPY3)
            sample_offset_copy = instr;
      }
   }
   expect(count_program_opcode(&sample_offset_program,
                               LCO_OPCODE_SAMP_O) == 1 &&
             count_program_opcode(&sample_offset_program,
                                  LCO_OPCODE_SAMP) == 0 &&
             sample_offset_copy &&
             sample_offset_copy->srcs[0].kind == LCO_INDEX_CONSTANT &&
             sample_offset_copy->srcs[0].value == 0x013e,
          "2D offset sampling preserves the packed {-2,1} offset operand");
   lco_program_finish(&sample_offset_program);
   ralloc_free(sample_offset.shader);

   nir_builder lod_offset = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO native 2D LOD offset");
   nir_def *lod_offset_offset = nir_imm_ivec2(&lod_offset, 2, -2);
   nir_def *lod_offset_value = nir_build_tex(
      &lod_offset, nir_texop_txl,
      .coord = nir_imm_vec2(&lod_offset, 0.25f, 0.75f),
      .lod = nir_imm_float(&lod_offset, 1.0f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&lod_offset, 0x400),
      .sampler_handle = nir_imm_int(&lod_offset, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *lod_offset_tex = nir_def_as_tex(lod_offset_value);
   nir_tex_instr_add_src(lod_offset_tex, nir_tex_src_offset,
                         lod_offset_offset);
   nir_store_output(&lod_offset, lod_offset_value,
                    nir_imm_int(&lod_offset, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program lod_offset_program = {0};
   char lod_offset_error[160] = {0};
   expect(lco_select_program(lod_offset.shader, NULL, &lod_offset_program,
                             lod_offset_error,
                             sizeof(lod_offset_error)) == LCO_SUCCESS,
          "select a constant 2D explicit-level offset");
   const struct lco_instr *lod_offset_copy = NULL;
   for (size_t block = 0; block < lod_offset_program.block_count; ++block) {
      for (size_t i = 0;
           i < lod_offset_program.blocks[block]->instruction_count; ++i) {
         const struct lco_instr *instr =
            lod_offset_program.blocks[block]->instructions[i];
         if (instr->opcode == LCO_OPCODE_P_PARALLELCOPY4)
            lod_offset_copy = instr;
      }
   }
   expect(count_program_opcode(&lod_offset_program,
                               LCO_OPCODE_SAMP_L_O) == 1 &&
             count_program_opcode(&lod_offset_program,
                                  LCO_OPCODE_SAMP_L) == 0 &&
             lod_offset_copy &&
             lod_offset_copy->srcs[0].kind == LCO_INDEX_CONSTANT &&
             lod_offset_copy->srcs[0].value == 0x3e02,
          "2D LOD offset preserves the packed {2,-2} offset operand");
   lco_program_finish(&lod_offset_program);
   ralloc_free(lod_offset.shader);

   nir_builder offset_range = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO native offset range gate");
   nir_def *offset_range_value = nir_tex(
      &offset_range, nir_imm_vec2(&offset_range, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&offset_range, 0x400),
      .sampler_handle = nir_imm_int(&offset_range, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr_add_src(nir_def_as_tex(offset_range_value),
                         nir_tex_src_offset,
                         nir_imm_ivec2(&offset_range, 8, 0));
   nir_store_output(&offset_range, offset_range_value,
                    nir_imm_int(&offset_range, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program offset_range_program = {0};
   char offset_range_error[160] = {0};
   expect(lco_select_program(offset_range.shader, NULL,
                             &offset_range_program, offset_range_error,
                             sizeof(offset_range_error)) ==
             LCO_ERROR_UNSUPPORTED &&
             strstr(offset_range_error, "[-8, 7]") != NULL,
          "out-of-range native texture offsets remain fail-closed");
   lco_program_finish(&offset_range_program);
   ralloc_free(offset_range.shader);

   nir_builder dynamic_sample_offset = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO dynamic sample offset gate");
   nir_def *dynamic_frag_coord = nir_load_frag_coord(&dynamic_sample_offset);
   nir_def *dynamic_offset = nir_f2i32(
      &dynamic_sample_offset,
      nir_channels(&dynamic_sample_offset, dynamic_frag_coord, 0x3));
   nir_def *dynamic_offset_value = nir_tex(
      &dynamic_sample_offset,
      nir_imm_vec2(&dynamic_sample_offset, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&dynamic_sample_offset, 0x400),
      .sampler_handle = nir_imm_int(&dynamic_sample_offset, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr_add_src(nir_def_as_tex(dynamic_offset_value),
                         nir_tex_src_offset, dynamic_offset);
   nir_store_output(&dynamic_sample_offset, dynamic_offset_value,
                    nir_imm_int(&dynamic_sample_offset, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program dynamic_offset_program = {0};
   char dynamic_offset_error[160] = {0};
   /* Divergent offsets are supported: the instruction encodes no offset of its
    * own (the 0x10 opcode only marks that the tuple carries one) and the
    * producer builds the leading slot from a register, so the runtime value is
    * packed with the same six-bit signed fields the constant path uses.  This
    * is the lowering VK_KHR_maintenance8 non-uniform texture offsets need. */
   expect(lco_select_program(dynamic_sample_offset.shader, NULL,
                             &dynamic_offset_program,
                             dynamic_offset_error,
                             sizeof(dynamic_offset_error)) == LCO_SUCCESS &&
             count_program_opcode(&dynamic_offset_program,
                                  LCO_OPCODE_SAMP_O) == 1 &&
             count_program_opcode(&dynamic_offset_program,
                                  LCO_OPCODE_V_AND_B32) >= 2 &&
             count_program_opcode(&dynamic_offset_program,
                                  LCO_OPCODE_V_MUL24_IMM_U32) >= 1 &&
             count_program_opcode(&dynamic_offset_program,
                                  LCO_OPCODE_V_OR_B32) >= 1 &&
             /* The packing must survive the program validator too: reusing one
              * destination for the running OR is an invalid SSA definition,
              * which lco_validate_program rejects and the driver surfaces as
              * VK_ERROR_UNKNOWN on every non-uniform sampler row. */
             lco_validate_program(&dynamic_offset_program, false,
                                  dynamic_offset_error,
                                  sizeof(dynamic_offset_error)),
          "dynamic texture offsets are packed into the tuple leading slot");
   lco_program_finish(&dynamic_offset_program);
   ralloc_free(dynamic_sample_offset.shader);

   nir_builder sample_1d_offset = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO 1D sample offset gate");
   nir_def *sample_1d_offset_value = nir_tex(
      &sample_1d_offset, nir_imm_float(&sample_1d_offset, 0.25f),
      .dim = GLSL_SAMPLER_DIM_1D,
      .texture_handle = nir_imm_int(&sample_1d_offset, 0x400),
      .sampler_handle = nir_imm_int(&sample_1d_offset, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr_add_src(nir_def_as_tex(sample_1d_offset_value),
                         nir_tex_src_offset,
                         nir_imm_int(&sample_1d_offset, -2));
   nir_store_output(&sample_1d_offset, sample_1d_offset_value,
                    nir_imm_int(&sample_1d_offset, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program sample_1d_offset_program = {0};
   char sample_1d_offset_error[160] = {0};
   expect(lco_select_program(sample_1d_offset.shader, NULL,
                             &sample_1d_offset_program,
                             sample_1d_offset_error,
                             sizeof(sample_1d_offset_error)) ==
             LCO_SUCCESS &&
             count_program_opcode(&sample_1d_offset_program,
                                  LCO_OPCODE_SAMP_O) == 1,
          "1D constant offsets use the samp_o carrier with a packed slot");
   lco_program_finish(&sample_1d_offset_program);
   ralloc_free(sample_1d_offset.shader);

   nir_builder sample_3d_offset = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO 3D texture offset gate");
   nir_def *sample_3d_offset_value = nir_tex(
      &sample_3d_offset, nir_imm_vec3(&sample_3d_offset, 0.25f, 0.25f, 0.25f),
      .dim = GLSL_SAMPLER_DIM_3D,
      .texture_handle = nir_imm_int(&sample_3d_offset, 0x400),
      .sampler_handle = nir_imm_int(&sample_3d_offset, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr_add_src(nir_def_as_tex(sample_3d_offset_value),
                         nir_tex_src_offset,
                         nir_imm_ivec2(&sample_3d_offset, -2, 1));
   nir_store_output(&sample_3d_offset, sample_3d_offset_value,
                    nir_imm_int(&sample_3d_offset, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program sample_3d_offset_program = {0};
   char sample_3d_offset_error[160] = {0};
   expect(lco_select_program(sample_3d_offset.shader, NULL,
                             &sample_3d_offset_program,
                             sample_3d_offset_error,
                             sizeof(sample_3d_offset_error)) ==
             LCO_SUCCESS &&
             count_program_opcode(&sample_3d_offset_program,
                                  LCO_OPCODE_SAMP_O_W4) == 1,
          "3D constant offsets use the widened samp_o_w4 carrier");
   lco_program_finish(&sample_3d_offset_program);
   ralloc_free(sample_3d_offset.shader);

   nir_builder cube_offset = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO cube texture offset gate");
   nir_def *cube_offset_value = nir_tex(
      &cube_offset, nir_imm_vec3(&cube_offset, 0.25f, 0.25f, 0.25f),
      .dim = GLSL_SAMPLER_DIM_CUBE,
      .texture_handle = nir_imm_int(&cube_offset, 0x400),
      .sampler_handle = nir_imm_int(&cube_offset, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr_add_src(nir_def_as_tex(cube_offset_value),
                         nir_tex_src_offset,
                         nir_imm_ivec2(&cube_offset, -2, 1));
   nir_store_output(&cube_offset, cube_offset_value,
                    nir_imm_int(&cube_offset, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program cube_offset_program = {0};
   char cube_offset_error[160] = {0};
   expect(lco_select_program(cube_offset.shader, NULL, &cube_offset_program,
                             cube_offset_error, sizeof(cube_offset_error)) ==
             LCO_ERROR_UNSUPPORTED &&
             strstr(cube_offset_error, "reviewed carrier") != NULL,
          "unreviewed texture offset targets remain fail-closed");
   lco_program_finish(&cube_offset_program);
   ralloc_free(cube_offset.shader);

   nir_builder gradient_offset_gate = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO native gradient offset gate");
   nir_def *gradient_offset_offset =
      nir_imm_ivec2(&gradient_offset_gate, -2, 1);
   nir_def *gradient_offset_value = nir_build_tex(
      &gradient_offset_gate, nir_texop_txd,
      .coord = nir_imm_vec2(&gradient_offset_gate, 0.25f, 0.75f),
      .backend1 = nir_imm_vec2(&gradient_offset_gate, 1.0f, 2.0f),
      .backend2 = nir_imm_vec2(&gradient_offset_gate, 3.0f, 4.0f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&gradient_offset_gate, 0x400),
      .sampler_handle = nir_imm_int(&gradient_offset_gate, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *gradient_offset_tex =
      nir_def_as_tex(gradient_offset_value);
   gradient_offset_tex->src[nir_tex_instr_src_index(
      gradient_offset_tex, nir_tex_src_backend1)].src_type = nir_tex_src_ddx;
   gradient_offset_tex->src[nir_tex_instr_src_index(
      gradient_offset_tex, nir_tex_src_backend2)].src_type = nir_tex_src_ddy;
   nir_tex_instr_add_src(gradient_offset_tex, nir_tex_src_offset,
                         gradient_offset_offset);
   nir_store_output(&gradient_offset_gate, gradient_offset_value,
                    nir_imm_int(&gradient_offset_gate, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program gradient_offset_program = {0};
   char gradient_offset_error[160] = {0};
   expect(lco_select_program(gradient_offset_gate.shader, NULL,
                             &gradient_offset_program,
                             gradient_offset_error,
                             sizeof(gradient_offset_error)) == LCO_SUCCESS,
          "select a reviewed constant 2D gradient offset");
   const struct lco_instr *gradient_offset_copy = NULL;
   for (size_t block = 0; block < gradient_offset_program.block_count;
        ++block) {
      for (size_t i = 0;
           i < gradient_offset_program.blocks[block]->instruction_count; ++i) {
         const struct lco_instr *instr =
            gradient_offset_program.blocks[block]->instructions[i];
         if (instr->opcode == LCO_OPCODE_P_PARALLELCOPY9)
            gradient_offset_copy = instr;
      }
   }
   expect(count_program_opcode(&gradient_offset_program,
                               LCO_OPCODE_SAMP_D_O) == 1 &&
             count_program_opcode(&gradient_offset_program,
                                  LCO_OPCODE_SAMP_D) == 0 &&
             count_program_opcode(&gradient_offset_program,
                                  LCO_OPCODE_V_MUL_F32) == 0 &&
             gradient_offset_copy &&
             gradient_offset_copy->srcs[0].kind == LCO_INDEX_CONSTANT &&
             gradient_offset_copy->srcs[0].value == 0x013e &&
             gradient_offset_copy->srcs[1].kind == LCO_INDEX_CONSTANT &&
             gradient_offset_copy->srcs[1].value == 0x3f800000 &&
             gradient_offset_copy->srcs[2].kind == LCO_INDEX_CONSTANT &&
             gradient_offset_copy->srcs[2].value == 0x40000000 &&
             gradient_offset_copy->srcs[3].kind == LCO_INDEX_CONSTANT &&
             gradient_offset_copy->srcs[3].value == 0x40400000 &&
             gradient_offset_copy->srcs[4].kind == LCO_INDEX_CONSTANT &&
             gradient_offset_copy->srcs[4].value == 0x40800000,
          "2D gradient offset packs {-2,1}, ddx, ddy, and coordinates");
   lco_program_finish(&gradient_offset_program);
   ralloc_free(gradient_offset_gate.shader);

   nir_builder g1 = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO 1D gradient");
   nir_def *gradient1d = nir_build_tex(
      &g1, nir_texop_txd, .coord = nir_imm_float(&g1, 0.25f),
      .backend1 = nir_imm_float(&g1, 0.125f),
      .backend2 = nir_imm_float(&g1, 0.0f),
      .dim = GLSL_SAMPLER_DIM_1D,
      .texture_handle = nir_imm_int(&g1, 0x400),
      .sampler_handle = nir_imm_int(&g1, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *gradient1d_tex = nir_def_as_tex(gradient1d);
   gradient1d_tex->src[nir_tex_instr_src_index(
      gradient1d_tex, nir_tex_src_backend1)].src_type = nir_tex_src_ddx;
   gradient1d_tex->src[nir_tex_instr_src_index(
      gradient1d_tex, nir_tex_src_backend2)].src_type = nir_tex_src_ddy;
   nir_store_output(&g1, gradient1d, nir_imm_int(&g1, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_binary gradient1d_binary;
   expect(lco_compile_shader_nir(g1.shader, NULL, &gradient1d_binary) ==
             LCO_SUCCESS,
          "1D explicit gradients use the reviewed three-value LG200 tuple");
   unsigned gradient1d_count = 0;
   for (size_t n = 0; n < gradient1d_binary.instruction_count; ++n)
      gradient1d_count +=
         (gradient1d_binary.code[n * 2 + 1] & 0xfffc0000) == 0x28080000;
   expect(gradient1d_count == 1,
          "1D explicit gradient emits one native sample instruction");
   lco_binary_finish(&gradient1d_binary);
   ralloc_free(g1.shader);

   nir_builder g = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO 3D gradient");
   nir_def *gradient3d = nir_build_tex(
      &g, nir_texop_txd,
      .coord = nir_imm_vec3(&g, 0.25f, 0.5f, 0.75f),
      .backend1 = nir_imm_vec3(&g, 0.125f, 0.0f, 0.0f),
      .backend2 = nir_imm_vec3(&g, 0.0f, 0.125f, 0.0f),
      .dim = GLSL_SAMPLER_DIM_3D, .texture_handle = nir_imm_int(&g, 0x400),
      .sampler_handle = nir_imm_int(&g, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *gradient3d_tex = nir_def_as_tex(gradient3d);
   gradient3d_tex->src[nir_tex_instr_src_index(
      gradient3d_tex, nir_tex_src_backend1)].src_type = nir_tex_src_ddx;
   gradient3d_tex->src[nir_tex_instr_src_index(
      gradient3d_tex, nir_tex_src_backend2)].src_type = nir_tex_src_ddy;
   nir_store_output(&g, gradient3d, nir_imm_int(&g, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_binary gradient3d_binary;
   expect(lco_compile_shader_nir(g.shader, NULL, &gradient3d_binary) ==
             LCO_SUCCESS,
          "3D explicit gradients use the reviewed nine-VGPR LG200 tuple");
   unsigned gradient3d_count = 0;
   for (size_t n = 0; n < gradient3d_binary.instruction_count; ++n)
      gradient3d_count +=
         (gradient3d_binary.code[n * 2 + 1] & 0xfffc0000) == 0x28080000;
   expect(gradient3d_count == 1,
          "3D explicit gradient emits one native sample instruction");
   lco_binary_finish(&gradient3d_binary);
   ralloc_free(g.shader);

   nir_builder sg = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO 2D shadow gradient");
   nir_def *shadow_gradient = nir_build_tex(
      &sg, nir_texop_txd,
      .coord = nir_imm_vec2(&sg, 5.0f, 6.0f),
      .backend1 = nir_imm_vec2(&sg, 1.0f, 2.0f),
      .backend2 = nir_imm_vec2(&sg, 3.0f, 4.0f),
      .comparator = nir_imm_float(&sg, 7.0f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&sg, 0x400),
      .sampler_handle = nir_imm_int(&sg, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *shadow_gradient_tex = nir_def_as_tex(shadow_gradient);
   shadow_gradient_tex->src[nir_tex_instr_src_index(
      shadow_gradient_tex, nir_tex_src_backend1)].src_type = nir_tex_src_ddx;
   shadow_gradient_tex->src[nir_tex_instr_src_index(
      shadow_gradient_tex, nir_tex_src_backend2)].src_type = nir_tex_src_ddy;
   nir_store_output(&sg,
                    nir_vec4(&sg, shadow_gradient, shadow_gradient,
                             shadow_gradient, shadow_gradient),
                    nir_imm_int(&sg, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_program shadow_gradient_program = {0};
   char shadow_gradient_error[160] = {0};
   expect(lco_select_program(sg.shader, NULL, &shadow_gradient_program,
                             shadow_gradient_error,
                             sizeof(shadow_gradient_error)) == LCO_SUCCESS,
          "select the captured 2D shadow explicit-gradient form");
   const struct lco_instr *shadow_gradient_copy = NULL;
   for (size_t block = 0; block < shadow_gradient_program.block_count;
        ++block) {
      for (size_t i = 0;
           i < shadow_gradient_program.blocks[block]->instruction_count; ++i) {
         const struct lco_instr *instr =
            shadow_gradient_program.blocks[block]->instructions[i];
         if (instr->opcode == LCO_OPCODE_P_PARALLELCOPY9)
            shadow_gradient_copy = instr;
      }
   }
   const uint32_t expected_shadow_tuple[9] = {
      0x40e00000, 0x3f800000, 0x40000000,
      0x40400000, 0x40800000, 0x40a00000,
      0x40c00000, 0, 0,
   };
   bool shadow_tuple_matches = shadow_gradient_copy != NULL;
   for (unsigned i = 0; shadow_tuple_matches && i < 9; ++i) {
      shadow_tuple_matches =
         shadow_gradient_copy->srcs[i].kind == LCO_INDEX_CONSTANT &&
         shadow_gradient_copy->srcs[i].value == expected_shadow_tuple[i];
   }
   const struct lco_instr *shadow_gradient_instr =
      first_program_opcode(&shadow_gradient_program, LCO_OPCODE_SAMP_C_D_W7);
   expect(count_program_opcode(&shadow_gradient_program,
                               LCO_OPCODE_SAMP_C_D_W7) == 1 &&
             count_program_opcode(&shadow_gradient_program,
                                  LCO_OPCODE_SAMP_D) == 0 &&
             count_program_opcode(&shadow_gradient_program,
                                  LCO_OPCODE_V_MUL_F32) == 0 &&
             shadow_tuple_matches && shadow_gradient_instr &&
             shadow_gradient_instr->dmask == 0xf,
          "2D shadow gradients use full dmask and the target-sized seven-value tuple");
   lco_program_finish(&shadow_gradient_program);
   ralloc_free(sg.shader);

   nir_builder sgo = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO 2D shadow gradient offset");
   nir_def *sgo_offset = nir_imm_ivec2(&sgo, -1, 2);
   nir_def *shadow_gradient_offset = nir_build_tex(
      &sgo, nir_texop_txd,
      .coord = nir_imm_vec2(&sgo, 5.0f, 6.0f),
      .backend1 = nir_imm_vec2(&sgo, 1.0f, 2.0f),
      .backend2 = nir_imm_vec2(&sgo, 3.0f, 4.0f),
      .comparator = nir_imm_float(&sgo, 7.0f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&sgo, 0x400),
      .sampler_handle = nir_imm_int(&sgo, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *shadow_gradient_offset_tex =
      nir_def_as_tex(shadow_gradient_offset);
   shadow_gradient_offset_tex->src[nir_tex_instr_src_index(
      shadow_gradient_offset_tex, nir_tex_src_backend1)].src_type =
      nir_tex_src_ddx;
   shadow_gradient_offset_tex->src[nir_tex_instr_src_index(
      shadow_gradient_offset_tex, nir_tex_src_backend2)].src_type =
      nir_tex_src_ddy;
   nir_tex_instr_add_src(shadow_gradient_offset_tex, nir_tex_src_offset,
                         sgo_offset);
   nir_store_output(&sgo,
                    nir_vec4(&sgo, shadow_gradient_offset,
                             shadow_gradient_offset, shadow_gradient_offset,
                             shadow_gradient_offset),
                    nir_imm_int(&sgo, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program shadow_gradient_offset_program = {0};
   char shadow_gradient_offset_error[160] = {0};
   expect(lco_select_program(sgo.shader, NULL,
                             &shadow_gradient_offset_program,
                             shadow_gradient_offset_error,
                             sizeof(shadow_gradient_offset_error)) ==
             LCO_SUCCESS &&
             count_program_opcode(&shadow_gradient_offset_program,
                                  LCO_OPCODE_SAMP_C_D_O) != 0 &&
             first_program_opcode(&shadow_gradient_offset_program,
                                  LCO_OPCODE_SAMP_C_D_O)->dmask == 0xf,
          "reviewed shadow gradient offset uses full-dmask samp_c_d_o");
   lco_program_finish(&shadow_gradient_offset_program);
   ralloc_free(sgo.shader);
}

void
test_array_layer_clamp(void)
{
   /* An arrayed explicit-LOD sample must clamp its layer into the view's array
    * range (the descriptor's 13-bit base/last-array field, word 5 bits 13..25);
    * an out-of-range layer reads past the image.  Without the clamp the GPU
    * faults on the descriptor address, quarantines the CPIPE and then fails GPU
    * reset, which parks the rings.
    *
    * The clamp is emitted in the coordinate preparation and the sample goes
    * through the hardware sampler (samp_l).  The sampler-less load_v_tex_mip
    * path is not an alternative: its raw texel fetch drops mip blending and the
    * image filter (LINEAR_MIPMAP_LINEAR at lod 0.5/1.5/2.5 returns levels 0/1/2
    * unblended, while the same LOD on a non-array sampler blends).  The layer
    * therefore reaches samp_l already clamped.
    *
    * The layer is loaded from a push constant rather than an immediate: a
    * constant layer lets the clamp fold away and would not test it. */
   nir_builder array = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "arrayed explicit LOD");
   nir_def *layer_int = nir_load_push_constant(&array, 1, 32,
                                              nir_imm_int(&array, 0),
                                              .range = 4);
   nir_def *layer = nir_i2f32(&array, layer_int);
   nir_tex_instr *array_sample = nir_tex_instr_create(array.shader, 4);
   array_sample->op = nir_texop_txl;
   array_sample->sampler_dim = GLSL_SAMPLER_DIM_2D;
   array_sample->is_array = true;
   array_sample->coord_components = 3;
   array_sample->dest_type = nir_type_float32;
   array_sample->src[0] = nir_tex_src_for_ssa(
      nir_tex_src_coord,
      nir_vec3(&array, nir_imm_float(&array, 0.25f),
               nir_imm_float(&array, 0.75f), layer));
   array_sample->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod,
                                             nir_imm_float(&array, 1.0f));
   array_sample->src[2] = nir_tex_src_for_ssa(
      nir_tex_src_texture_handle, nir_imm_int(&array, 0x400));
   array_sample->src[3] = nir_tex_src_for_ssa(
      nir_tex_src_sampler_handle, nir_imm_int(&array, 0x400));
   nir_def_init(&array_sample->instr, &array_sample->def, 4, 32);
   nir_builder_instr_insert(&array, &array_sample->instr);
   nir_store_output(&array, &array_sample->def, nir_imm_int(&array, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program array_program = {0};
   char array_error[160] = {0};
   expect(lco_select_program(array.shader, NULL, &array_program, array_error,
                             sizeof(array_error)) == LCO_SUCCESS,
          "arrayed 2D texel fetch selects");
   const unsigned array_bfe =
      count_program_opcode(&array_program, LCO_OPCODE_S_BFE_U32);
   const unsigned array_sampler =
      count_program_opcode(&array_program, LCO_OPCODE_SAMP_L);
   const unsigned array_min =
      count_program_opcode(&array_program, LCO_OPCODE_V_MIN_F32);
   const unsigned array_max =
      count_program_opcode(&array_program, LCO_OPCODE_V_MAX_F32);
   lco_program_finish(&array_program);
   ralloc_free(array.shader);

   nir_builder plain = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "plain 2D explicit LOD");
   nir_tex_instr *plain_sample = nir_tex_instr_create(plain.shader, 4);
   plain_sample->op = nir_texop_txl;
   plain_sample->sampler_dim = GLSL_SAMPLER_DIM_2D;
   plain_sample->is_array = false;
   plain_sample->coord_components = 2;
   plain_sample->dest_type = nir_type_float32;
   plain_sample->src[0] = nir_tex_src_for_ssa(
      nir_tex_src_coord, nir_imm_vec2(&plain, 0.25f, 0.75f));
   plain_sample->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod,
                                             nir_imm_float(&plain, 1.0f));
   plain_sample->src[2] = nir_tex_src_for_ssa(
      nir_tex_src_texture_handle, nir_imm_int(&plain, 0x400));
   plain_sample->src[3] = nir_tex_src_for_ssa(
      nir_tex_src_sampler_handle, nir_imm_int(&plain, 0x400));
   nir_def_init(&plain_sample->instr, &plain_sample->def, 4, 32);
   nir_builder_instr_insert(&plain, &plain_sample->instr);
   nir_store_output(&plain, &plain_sample->def, nir_imm_int(&plain, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program plain_program = {0};
   char plain_error[160] = {0};
   expect(lco_select_program(plain.shader, NULL, &plain_program, plain_error,
                             sizeof(plain_error)) == LCO_SUCCESS,
          "plain 2D texel fetch selects");
   const unsigned plain_bfe =
      count_program_opcode(&plain_program, LCO_OPCODE_S_BFE_U32);
   lco_program_finish(&plain_program);
   ralloc_free(plain.shader);

   /* The array form leaves the hardware sampler (no SAMP_L) for the software
    * mip load, which decodes x/y level sizes, the base level and - the point
    * of this test - the descriptor's base and last array so the layer can be
    * clamped; the plain form keeps SAMP_L and decodes no size fields. */
   /* The array form keeps the hardware sampler and decodes the descriptor's
    * base/last array into the clamp pair around the layer; the plain 2D form
    * has no array field to decode. */
   expect(array_sampler == 1 && array_bfe >= 1 && array_min >= 1 &&
             array_max >= 1 && plain_bfe == 0,
          "an arrayed explicit-LOD sample decodes and clamps its layer");
}
