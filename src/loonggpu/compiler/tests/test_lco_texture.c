/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Texture selection tests. */

#include "lg200_cmd_pack.h"
#include "lco_abi.h"
#include "lco_eval.h"
#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_compiler.h"
#include "lco_gather.h"
#include "lco_isel.h"
#include "lco_liveness.h"
#include "lco_nir_internal.h"
#include "lco_pack.h"
#include "lco_passes.h"
#include "lco_streamout.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

#include <math.h>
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
   expect(lco_validate_program(&program, true, error, sizeof(error)), error);
   struct lco_eval state;
   lco_eval_init(&state, 0);
   uint32_t records[16];
   for (unsigned i = 0; i < ARRAY_SIZE(records); ++i)
      records[i] = 0xbad00000 + i;
   state.flat = records;
   state.flat_words = ARRAY_SIZE(records);

   /* Execute up to the sample. Read both tuples at the bases the packed
    * instruction actually consumes, after the intervening scalar definition. */
   block = program.blocks[0];
   size_t at = 0;
   while (at < block->instruction_count && block->instructions[at]->opcode != LCO_OPCODE_SAMP_L)
      ++at;
   expect(at < block->instruction_count, "find the texture consumer after allocation");
   if (at < block->instruction_count) {
      struct lg200_instruction word = {0};
      expect(lco_pack_instruction(block->instructions[at], &word, error, sizeof(error)), error);
      const unsigned image_base = (word.inst_lo >> 8) & 0xff;
      const unsigned sampler_base = word.inst_lo & 0xff;
      struct lco_block prefix = *block;
      prefix.instruction_count = at;
      struct lco_block *blocks[] = {&prefix};
      const struct lco_program setup = {.stage = program.stage, .blocks = blocks, .block_count = 1};
      bool ran = lco_eval_run(&setup, &state);
      expect(ran, lco_eval_unsupported_name(&state));
      expect(image_base + 8 <= num_sgprs && sampler_base + 4 <= num_sgprs,
             "launch SGPRs include both complete descriptor tuples");
      if (image_base + 8 <= ARRAY_SIZE(state.sgpr) && sampler_base + 4 <= ARRAY_SIZE(state.sgpr)) {
         for (unsigned i = 0; i < 8; ++i)
            expect(state.sgpr[image_base + i] == records[i], "wrong image word at sample");
         for (unsigned i = 0; i < 4; ++i)
            expect(state.sgpr[sampler_base + i] == records[0x30 / 4 + i], "wrong sampler word at sample");
      } else {
         expect(false, "descriptor extends outside the scalar file");
      }
   }
   lco_program_finish(&program);
}

static void
check_texture_size(enum glsl_sampler_dim dim, bool array, int lod)
{
   const bool uniform_lod = lod < 0;
   enum { IMAGE_OFFSET = 0x400 };
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &lco_nir_options,
                                                   "texture size result");
   nir_def *level = NULL;
   if (uniform_lod)
      level = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 64),
                           .align_mul = 4, .range = 4);
   else if (dim != GLSL_SAMPLER_DIM_RECT)
      level = nir_imm_int(&b, lod);

   nir_def *size = nir_txs(&b, .dim = dim, .is_array = array, .lod = level,
                           .texture_handle = nir_imm_int(&b, IMAGE_OFFSET),
                           .dest_type = nir_type_int32);
   for (unsigned i = 0; i < size->num_components; ++i)
      nir_store_ssbo(&b, nir_channel(&b, size, i), nir_imm_int(&b, 0), nir_imm_int(&b, 4 * i),
                     .write_mask = 1, .align_mul = 4);

   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) == LCO_SUCCESS,
          error);
   struct lco_binary binary;
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
   expect(binary.info.uses_texture && binary.info.uses_ssbo &&
          (!uniform_lod || binary.info.uses_ubo), "query launch resources");

   const unsigned spatial = dim == GLSL_SAMPLER_DIM_3D ? 3 : dim == GLSL_SAMPLER_DIM_1D ? 1 : 2;
   const unsigned dimensions[] = {113, 47, 5};
   const unsigned levels[] = {0, 1, 5};
   for (unsigned l = 0; l < (uniform_lod ? ARRAY_SIZE(levels) : 1); ++l) {
      const unsigned query_level = uniform_lod ? levels[l] : (unsigned)lod;
      for (unsigned null_view = 0; null_view <= 1; ++null_view) {
         struct LG200_IMAGE_DESCRIPTOR view = {
            .base_address = 0x10000,
            .width = null_view ? 0 : dimensions[0],
            .height = null_view ? 0 : spatial > 1 ? dimensions[1] : 1,
            .depth = !null_view && spatial == 3 ? dimensions[2] : 1,
            .pitch = null_view ? 1 : 128,
            .base_array = !null_view && array ? 4 : 0,
            .last_array = !null_view && array ? 10 : 0,
            .base_level = !null_view && array ? 1 : 0,
            .last_level = null_view ? 0 : 6,
            .type = null_view ? LG200_IMAGE_TYPE_1D :
                    array ? (spatial == 1 ? LG200_IMAGE_TYPE_1D_ARRAY : LG200_IMAGE_TYPE_2D_ARRAY) :
                    spatial == 1 ? LG200_IMAGE_TYPE_1D :
                    spatial == 3 ? LG200_IMAGE_TYPE_3D : LG200_IMAGE_TYPE_2D,
         };
         uint32_t table[IMAGE_OFFSET / 4 + LG200_IMAGE_DESCRIPTOR_WORDS] = {0};
         expect(LG200_IMAGE_DESCRIPTOR_pack(&table[IMAGE_OFFSET / 4], &view),
                "pack the sampled image record with the driver descriptor schema");
         struct lco_eval state;
         lco_eval_init(&state, 0);
         state.flat = table;
         state.flat_words = ARRAY_SIZE(table);
         state.flat_base = UINT64_C(0x1ffffff00);
         state.sgpr[LCO_ABI_FS_RESOURCE_ROOT_LO] = (uint32_t)state.flat_base;
         state.sgpr[LCO_ABI_FS_RESOURCE_ROOT_LO + 1] = state.flat_base >> 32;
         const uint64_t buffers = state.flat_base + 0x80;
         state.sgpr[LCO_ABI_CONST_ROOT_LO] = (uint32_t)buffers;
         state.sgpr[LCO_ABI_CONST_ROOT_LO + 1] = buffers >> 32;
         memset(state.memory, 0xa5, sizeof(state.memory));
         state.memory[16] = query_level;
         uint32_t expected[ARRAY_SIZE(state.memory)];
         memcpy(expected, state.memory, sizeof(expected));
         for (unsigned i = 0; i < spatial; ++i)
            expected[i] = null_view ? 0 : MAX2(1, dimensions[i] >> (query_level + view.base_level));
         if (array)
            expected[spatial] = null_view ? 0 : 7;
         bool ran = lco_eval_run(&program, &state);
         expect(ran, lco_eval_unsupported_name(&state));
         for (unsigned i = 0; i < ARRAY_SIZE(expected); ++i) {
            if (state.memory[i] != expected[i]) {
               fprintf(stderr, "txs dim %u array %d null %u lod %u word %u: got %08x expected %08x\n",
                       dim, array, null_view, query_level, i, state.memory[i], expected[i]);
               expect(false, "wrong texture size or side effect");
            }
         }
      }
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_texture_size_results(void)
{
   check_texture_size(GLSL_SAMPLER_DIM_RECT, false, 0);
   check_texture_size(GLSL_SAMPLER_DIM_1D, false, 0);
   check_texture_size(GLSL_SAMPLER_DIM_3D, false, 1);
   check_texture_size(GLSL_SAMPLER_DIM_1D, true, 0);
   check_texture_size(GLSL_SAMPLER_DIM_2D, true, 0);
   check_texture_size(GLSL_SAMPLER_DIM_2D, true, 1);
   check_texture_size(GLSL_SAMPLER_DIM_2D, false, 1);
   check_texture_size(GLSL_SAMPLER_DIM_2D, false, -1);
}

void
test_texture_access_contract(void)
{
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
   lco_binary_finish(&cube_binary);
   ralloc_free(c.shader);

   /* A cube compare needs lowering before selection because samp_c takes
    * 1D and 2D coordinates. */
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
   expect(cube_shadow_status == LCO_ERROR_UNSUPPORTED,
          "selection rejects an unlowered cube compare");
   lco_program_finish(&cube_shadow_program);

   expect(lco_nir_lower_cube_to_array(cube_shadow.shader, true, false),
          "lower Vulkan cube shadow sampling");
   unsigned compare_taps = 0;
   nir_foreach_block(block, cube_shadow.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         const nir_tex_instr *tap = nir_instr_as_tex(instr);
         if (!tap->is_shadow)
            continue;
         expect(tap->op == nir_texop_txl && tap->sampler_dim == GLSL_SAMPLER_DIM_2D &&
                tap->is_array && (tap->backend_flags & LCO_TEX_BACKEND_POINT_TAP) &&
                nir_tex_instr_src_index(tap, nir_tex_src_comparator) >= 0,
                "compare each remapped cube texel at the selected mip");
         compare_taps++;
      }
   }
   expect(compare_taps > 0, "retain cube compare taps before filtering");
   nir_validate_shader(cube_shadow.shader, "after Vulkan cube shadow lowering");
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
   expect(offset_status == LCO_ERROR_UNSUPPORTED,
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
   expect(shadow_lod_status == LCO_ERROR_UNSUPPORTED,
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
   lco_binary_finish(&level_binary);
   ralloc_free(e.shader);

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
                             sizeof(cube_fetch_error)) == LCO_ERROR_UNSUPPORTED,
          "cube texel fetch remains outside the reviewed LG200 tuple");
   lco_program_finish(&cube_fetch_program);
   ralloc_free(cube_fetch.shader);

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
             LCO_ERROR_UNSUPPORTED,
          "out-of-range native texture offsets remain fail-closed");
   lco_program_finish(&offset_range_program);
   ralloc_free(offset_range.shader);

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
             LCO_ERROR_UNSUPPORTED,
          "unreviewed texture offset targets remain fail-closed");
   lco_program_finish(&cube_offset_program);
   ralloc_free(cube_offset.shader);
}

void
test_sampler_lod_table_bounds(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "explicit LOD table bounds");
   nir_def *value = nir_build_tex(
      &b, nir_texop_txl, .coord = nir_imm_vec2(&b, 0.25f, 0.75f),
      .lod = nir_imm_float(&b, 1.0f), .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&b, 0x400), .dest_type = nir_type_float32);
   nir_def_as_tex(value)->texture_index = 1;
   nir_store_output(&b, value, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32, .io_semantics.location = FRAG_RESULT_COLOR);
   const struct lco_sampler_lod_state states[2] = {0};
   struct lco_compile_options options = {0};
   for (unsigned i = 0; i < 3; ++i) {
      options.frontend.sampler_lod = i ? states : NULL;
      options.frontend.sampler_lod_count = i;
      struct lco_program program = {0};
      char error[192] = {0};
      enum lco_status status = lco_select_program(b.shader, &options, &program,
                                                   error, sizeof(error));
      if (i == 1)
         expect(status == LCO_ERROR_INVALID_ARGUMENT && strstr(error, "fragment texture unit 1"),
                "reject the first unit beyond the supplied LOD table");
      else
         expect(status == LCO_SUCCESS, error);
      lco_program_finish(&program);
   }
   ralloc_free(b.shader);

   const struct lco_sampler_lod_state cube[] = {
      {0}, {.cube_filter_flags = LCO_CUBE_FILTER_MIN_LINEAR, .mip_filter_none = true},
   };
   setenv("LOONG_CUBE_SEAMLESS", "1", 1);
   lco_codegen_fingerprint_relatch();
   for (unsigned has_handle = 0; has_handle <= 1; ++has_handle) {
      b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &lco_nir_options,
                                         "projected cube sampler table bounds");
      nir_def *handle = nir_imm_int(&b, 0x400);
      value = nir_build_tex(
         &b, nir_texop_tex, .coord = nir_imm_vec3(&b, 0.25f, 0.75f, 1.0f),
         .is_array = true, .dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32);
      if (has_handle) {
         nir_tex_instr_add_src(nir_def_as_tex(value), nir_tex_src_texture_handle, handle);
         nir_tex_instr_add_src(nir_def_as_tex(value), nir_tex_src_sampler_handle, handle);
      }
      nir_def_as_tex(value)->texture_index = 1;
      nir_store_output(&b, value, nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32, .io_semantics.location = FRAG_RESULT_COLOR);
      expect(!lco_nir_lower_cube_seamless(b.shader, cube, 1),
             "the neighbouring linear sampler cannot specialize unit 1");
      expect(lco_nir_lower_cube_seamless(b.shader, cube, ARRAY_SIZE(cube)),
             "the supplied last unit specializes the projected cube");
      unsigned size_queries = 0, taps = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (has_handle)
               expect(nir_get_tex_src(tex, nir_tex_src_texture_handle) == handle,
                      "every cube fetch uses the bound handle");
            else
               expect(tex->texture_index == 1, "every cube fetch uses the bound static unit");
            if (tex->op == nir_texop_txs) {
               expect(tex->dest_type == nir_type_int32, "cube size has a sized integer result");
               size_queries++;
            }
            taps += tex->op == nir_texop_txf;
         }
      }
      expect(size_queries == 1 && taps >= 4, "the base-level footprint uses the queried extent");
      ralloc_free(b.shader);
   }
}

void
test_volume_filter_format_branch(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, lco_get_nir_options(MESA_SHADER_FRAGMENT),
      "3D SNORM slice filtering");
   nir_def *handle = nir_imm_int(&b, 0x40);
   nir_def *sample = nir_build_tex(
      &b, nir_texop_txl, .coord = nir_imm_vec3(&b, 0.3f, 0.4f, 0.6f),
      .lod = nir_imm_float(&b, 0.5f), .dim = GLSL_SAMPLER_DIM_3D,
      .texture_handle = handle, .sampler_handle = handle,
      .dest_type = nir_type_float32, .can_speculate = true);
   nir_store_output(&b, sample, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   expect(lco_preprocess_vulkan_nir(b.shader, false), "preprocess 3D filtering");

   nir_cf_node *node = nir_cf_node_next(&nir_start_block(b.impl)->cf_node);
   expect(node && node->type == nir_cf_node_if, "keep the 3D format branch");
   nir_if *format = nir_cf_node_as_if(node);
   unsigned slice_samples = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex ||
             !(nir_instr_as_tex(instr)->backend_flags & LCO_TEX_BACKEND_LINEAR_SLICE))
            continue;
         nir_cf_node *parent = &block->cf_node;
         while (parent && parent->parent != &format->cf_node)
            parent = parent->parent;
         while (parent && nir_cf_node_prev(parent))
            parent = nir_cf_node_prev(parent);
         expect(parent == &nir_if_first_then_block(format)->cf_node,
                "issue the slice sample only in the affected format arm");
         slice_samples++;
      }
   }
   expect(slice_samples == 4, "preserve the four slice samples");
   nir_validate_shader(b.shader, "after volume filter lowering");
   ralloc_free(b.shader);
}

void
test_anisotropic_query_lod(void)
{
   static const struct {
      unsigned max_taps;
      bool anisotropic;
      float lod;
   } cases[] = {
      {1, false, 3.0f},
      {1, true, 3.0f},
      {2, true, 2.5f},
      {4, true, 1.5f},
      {8, true, 0.5f},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, lco_get_nir_options(MESA_SHADER_FRAGMENT),
         "anisotropic LOD query");
      nir_def *handle = nir_imm_int(&b, 0x40);
      nir_tex_instr *query = nir_def_as_tex(nir_build_tex(
         &b, nir_texop_lod, .dim = GLSL_SAMPLER_DIM_2D,
         .coord = nir_imm_vec2(&b, 0.5f, 0.5f),
         .texture_handle = handle, .sampler_handle = handle,
         .dest_type = nir_type_float32));
      if (cases[i].anisotropic)
         query->backend_flags |= LCO_TEX_BACKEND_ANISOTROPIC_LOD_QUERY;

      /* Both screen axes advance eight texels along U. The row norm is
       * eight, whereas the major axis is eight times sqrt(2). */
      nir_def *d = nir_imm_vec2(&b, 8.0f / 256.0f, 0.0f);
      nir_def *size = nir_imm_ivec2(&b, 256, 64);
      nir_def *isotropic = nir_imm_float(&b, 3.0f);
      nir_def *lod = lco_vulkan_query_lod_footprint(&b, query, size, d, d, isotropic);
      nir_instr_remove(&query->instr);
      nir_store_output(&b, lod, nir_imm_int(&b, 0), .write_mask = 1,
                       .src_type = nir_type_float32, .io_semantics.location = FRAG_RESULT_DATA0);
      nir_intrinsic_instr *store = nir_instr_as_intrinsic(nir_block_last_instr(nir_impl_last_block(b.impl)));

      unsigned metadata_reads = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *read = nir_instr_as_tex(instr);
            expect(read->op == nir_texop_sampler_descriptor_amd &&
                   (read->backend_flags & LCO_TEX_BACKEND_SAMPLER_METADATA) &&
                   nir_get_tex_src(read, nir_tex_src_sampler_handle) == handle,
                   "read anisotropy from the queried sampler's metadata");
            b.cursor = nir_before_instr(instr);
            nir_def_replace(&read->def, nir_imm_ivec4(
               &b, 0, cases[i].max_taps << LCO_ABI_VK_SAMPLER_ANISO_SHIFT, 0, 0));
            metadata_reads++;
         }
      }
      expect(metadata_reads == cases[i].anisotropic, "read metadata only when multiple taps are possible");

      bool progress;
      do {
         progress = false;
         NIR_PASS(progress, b.shader, nir_opt_constant_folding);
         NIR_PASS(progress, b.shader, nir_opt_dead_cf);
         NIR_PASS(progress, b.shader, nir_opt_remove_phis);
      } while (progress);
      expect(nir_src_is_const(store->src[0]) &&
             fabsf(nir_src_as_float(store->src[0]) - cases[i].lod) < 1e-5f,
             "query LOD uses the residual width after applying the tap limit");
      nir_validate_shader(b.shader, "after anisotropic query LOD");
      ralloc_free(b.shader);
   }
}

void
test_cube_filter_branches(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, lco_get_nir_options(MESA_SHADER_FRAGMENT),
      "cube filtering branches");
   nir_def *handle = nir_imm_int(&b, 0x40);
   nir_def *sample = nir_build_tex(
      &b, nir_texop_txl, .coord = nir_imm_vec3(&b, 1.0f, 0.25f, 0.5f),
      .lod = nir_imm_float(&b, 0.5f), .dim = GLSL_SAMPLER_DIM_CUBE,
      .texture_handle = handle, .sampler_handle = handle,
      .dest_type = nir_type_float32, .can_speculate = true);
   nir_store_output(&b, sample, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   expect(lco_preprocess_vulkan_nir(b.shader, false), "preprocess cube filtering");

   unsigned low_mip_fetches = 0, high_mip_fetches = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex ||
             nir_instr_as_tex(instr)->op != nir_texop_txf)
            continue;
         unsigned depth = 0;
         for (const nir_cf_node *parent = block->cf_node.parent;
              parent; parent = parent->parent)
            depth += parent->type == nir_cf_node_if;
         expect(depth == 1 || depth == 2, "guard each cube fetch by its filter");
         low_mip_fetches += depth == 1;
         high_mip_fetches += depth == 2;
      }
   }
   expect(low_mip_fetches == 5 && high_mip_fetches == 5,
          "guard high-mip fetches by the mip blend condition");
   ralloc_free(b.shader);
}

static void
check_geometry_cube_sampling_loops(bool separate_images)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, lco_get_nir_options(MESA_SHADER_GEOMETRY),
      "GS seamless cube LOD sampling");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 1;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   nir_def *handle = nir_imm_int(&b, 0x400);
   nir_def *lod = nir_imm_float(&b, 0.0f);
   nir_def *accumulator = nir_imm_vec4(&b, 0.1f, 0.2f, 0.3f, 0.4f);
   nir_push_if(&b, nir_ieq_imm(&b, nir_load_primitive_id(&b), 0));
   nir_def *then_sample = nir_build_tex(
      &b, nir_texop_txl, .coord = nir_imm_vec3(&b, 1.0f, -0.25f, 0.5f),
      .lod = lod, .dim = GLSL_SAMPLER_DIM_CUBE,
      .texture_handle = handle, .sampler_handle = handle,
      .dest_type = nir_type_float32);
   nir_def *then_color = nir_fadd(&b, accumulator, then_sample);
   nir_push_else(&b, NULL);
   nir_def *else_sample = nir_build_tex(
      &b, nir_texop_txl, .coord = nir_imm_vec3(&b, -1.0f, 0.25f, 0.75f),
      .lod = lod, .dim = GLSL_SAMPLER_DIM_CUBE,
      .texture_handle = separate_images ? nir_imm_int(&b, 0x440) : handle,
      .sampler_handle = nir_imm_int(&b, 0x440),
      .dest_type = nir_type_float32);
   nir_def *else_color = nir_fadd(&b, accumulator, else_sample);
   nir_pop_if(&b, NULL);
   nir_def *sample = nir_if_phi(&b, then_color, else_color);
   nir_store_output(&b, sample, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_emit_vertex(&b, 0);
   nir_end_primitive(&b, 0);
   nir_shader_gather_info(b.shader, b.impl);

   expect(lco_preprocess_vulkan_nir(b.shader, false),
          "preprocess explicit cube sampling in a geometry shader");
   unsigned fetches = 0, sampler_reads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         expect(tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE,
                "lower every cube sample before selection");
         sampler_reads += tex->op == nir_texop_sampler_descriptor_amd;
         if (tex->op == nir_texop_txf) {
            nir_def *image = nir_get_tex_src(tex, nir_tex_src_texture_handle);
            expect(tex->is_array && image,
                   "fetch the projected face from the bound array");
            expect(nir_def_is_const(image) != separate_images,
                   "select the image handle only when the branches use different images");
            fetches++;
         }
      }
   }
   expect(fetches == 2,
          "share the point and bilinear fetches across the branches and mip levels");
   expect(sampler_reads == 2, "load both original sampler descriptors");
   nir_validate_shader(b.shader, "after geometry cube sample lowering");
   ralloc_free(b.shader);
}

void
test_geometry_cube_sampling_loops(void)
{
   check_geometry_cube_sampling_loops(false);
   check_geometry_cube_sampling_loops(true);
}

void
test_shadow_gradient_offset_tuple(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "1D array shadow textureGradOffset");
   nir_def *offset = nir_imm_int(&b, 7);
   nir_def *value = nir_build_tex(
      &b, nir_texop_txd, .coord = nir_imm_vec2(&b, 0.25f, 2.0f),
      .comparator = nir_imm_float(&b, 0.5f), .backend1 = nir_imm_float(&b, 0.0625f),
      .backend2 = nir_imm_float(&b, 0.125f), .dim = GLSL_SAMPLER_DIM_1D, .is_array = true,
      .texture_handle = nir_imm_int(&b, 0x400), .sampler_handle = nir_imm_int(&b, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *tex = nir_def_as_tex(value);
   tex->src[nir_tex_instr_src_index(tex, nir_tex_src_backend1)].src_type = nir_tex_src_ddx;
   tex->src[nir_tex_instr_src_index(tex, nir_tex_src_backend2)].src_type = nir_tex_src_ddy;
   nir_tex_instr_add_src(tex, nir_tex_src_offset, offset);
   nir_store_output(&b, nir_vec4(&b, value, value, value, value), nir_imm_int(&b, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program p = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &p, error, sizeof(error)) == LCO_SUCCESS, error);
   const struct lco_instr *sample = NULL;
   for (size_t block = 0; block < p.block_count; ++block) {
      for (size_t i = 0; i < p.blocks[block]->instruction_count; ++i) {
         const struct lco_instr *instr = p.blocks[block]->instructions[i];
         if (instr->opcode == LCO_OPCODE_SAMP_C_D_O_W6) {
            expect(!sample, "select one shadow gradient sample");
            sample = instr;
         }
      }
   }
   struct lco_eval state;
   lco_eval_init(&state, 0);
   expect(sample && !lco_eval_run(&p, &state) && state.unsupported &&
          state.unsupported_opcode == sample->opcode, "evaluate up to the six-word sampler");
   /* Read the values actually consumed by the sampler. The Vulkan CTS
    * textureGradOffset sampler1DArrayShadow fragment cases check the image. */
   const uint32_t expected[] = {7, fui(0.5f), fui(0.0625f), fui(0.125f), fui(0.25f), fui(2.0f)};
   for (unsigned slot = 0; slot < ARRAY_SIZE(expected); ++slot) {
      const struct lco_index src = sample->srcs[slot];
      expect(src.kind == LCO_INDEX_TEMP && src.value < LCO_EVAL_TEMPS, "sampler tuple member");
      for (unsigned lane = 0; lane < state.lanes; ++lane)
         expect(state.temps[src.value][lane] == expected[slot],
                "sample offset, comparison, dx, dy, coordinate and layer in order");
   }
   lco_program_finish(&p);
   ralloc_free(b.shader);
}
