/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Native instruction and gather selection tests. */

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
test_native_specialized_nir_preprocess(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO native specialized NIR preprocess");
   nir_def *left =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *right =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 1,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0 + 1);
   nir_def *signed_product = nir_imul24(&b, left, right);
   nir_def *unsigned_product = nir_umul24(&b, left, right);
   nir_def *multiply_add = nir_umad24(&b, left, right, left);
   nir_def *packed = nir_pack_half_2x16_rtz_split(&b, left, right);
   nir_store_output(&b,
                    nir_vec4(&b, signed_product, unsigned_product,
                             multiply_add, packed),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = VARYING_SLOT_POS);

   lco_preprocess_nir(b.shader);

   bool scalar;
   expect(count_alu_instructions(b.impl, nir_op_imul24, &scalar) == 1 &&
             count_alu_instructions(b.impl, nir_op_umul24, &scalar) == 1 &&
             count_alu_instructions(b.impl, nir_op_umad24, &scalar) == 1 &&
             count_alu_instructions(b.impl,
                                    nir_op_pack_half_2x16_rtz_split,
                                    &scalar) == 1,
          "preprocessing preserves reviewed specialized 32-bit operations");

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select preprocessed specialized NIR");
   expect(count_program_opcode(&program, LCO_OPCODE_V_MUL24_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MUL24_U32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MAD24_U32) == 1 &&
             count_program_opcode(&program,
                                  LCO_OPCODE_V_PACK_F16RTZ_F32) == 1,
          "specialized NIR maps one-to-one after preprocessing");

   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_native_gather_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO native texture gather");
   nir_def *image = nir_imm_int(&b, 0x400);
   nir_def *sampler = nir_imm_int(&b, 0x400);

   nir_def *g2d = nir_build_tex(
      &b, nir_texop_tg4, .coord = nir_imm_vec2(&b, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D, .texture_handle = image,
      .sampler_handle = sampler, .dest_type = nir_type_float32);
   nir_def_as_tex(g2d)->component = 0;

   nir_def *g2d_array = nir_build_tex(
      &b, nir_texop_tg4,
      .coord = nir_imm_vec3(&b, 0.25f, 0.75f, 2.0f),
      .dim = GLSL_SAMPLER_DIM_2D, .is_array = true,
      .texture_handle = image, .sampler_handle = sampler,
      .dest_type = nir_type_float32);
   nir_def_as_tex(g2d_array)->component = 2;

   /* Exercise the exact Vulkan gather limits (-32, +31) on the native tuple. */
   nir_def *offset_a = nir_imm_ivec2(&b, -32, 31);
   nir_def *g2d_offset = nir_build_tex(
      &b, nir_texop_tg4, .coord = nir_imm_vec2(&b, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D, .texture_handle = image,
      .sampler_handle = sampler, .dest_type = nir_type_float32);
   nir_tex_instr *g2d_offset_tex = nir_def_as_tex(g2d_offset);
   g2d_offset_tex->component = 1;
   nir_tex_instr_add_src(g2d_offset_tex, nir_tex_src_offset, offset_a);

   nir_store_output(
      &b,
      nir_vec4(&b, nir_channel(&b, g2d, 0),
               nir_channel(&b, g2d_array, 0),
               nir_channel(&b, g2d_offset, 0),
               nir_imm_float(&b, 0.0f)),
      nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          error[0] ? error : "select native 2D gather forms");
   expect(count_program_opcode(&program, LCO_OPCODE_GATHER_LZ_2D) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_GATHER_LZ_2D_ARRAY) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_GATHER_LZ_O_2D) == 1 &&
             count_program_opcode(&program,
                                  LCO_OPCODE_GATHER_LZ_O_2D_ARRAY) == 0,
          "native gather selection keeps array offsets out of the fixed tuple");

   const struct lco_native_gather_layout plain_layout =
      lco_native_gather_layout(nir_def_as_tex(g2d));
   const struct lco_native_gather_layout array_layout =
      lco_native_gather_layout(nir_def_as_tex(g2d_array));
   const struct lco_native_gather_layout offset_layout =
      lco_native_gather_layout(g2d_offset_tex);
   expect(plain_layout.kind == LCO_NATIVE_GATHER_TUPLE_COORDS &&
             plain_layout.width == 3 && plain_layout.coord_slot == 0 &&
             plain_layout.lod_slot == 2 && !plain_layout.has_compare &&
             !plain_layout.has_offset,
          "plain gather layout keeps coordinates then zero LOD");
   expect(array_layout.kind == LCO_NATIVE_GATHER_TUPLE_COORDS &&
             array_layout.width == 4 && array_layout.coord_slot == 0 &&
             array_layout.lod_slot == 3,
          "array gather layout reserves the layer before zero LOD");
   expect(offset_layout.kind == LCO_NATIVE_GATHER_TUPLE_OFFSET_COORDS &&
             offset_layout.width == 4 && offset_layout.coord_slot == 1 &&
             offset_layout.lod_slot == 3 && !offset_layout.has_compare &&
             offset_layout.has_offset,
          "offset gather layout prefixes the packed offset");

   const struct {
      enum lco_opcode opcode;
      unsigned tuple_width;
   } tuple_contract[] = {
      {LCO_OPCODE_GATHER_LZ_2D, 3},
      {LCO_OPCODE_GATHER_LZ_2D_ARRAY, 4},
      {LCO_OPCODE_GATHER_LZ_O_2D, 4},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(tuple_contract); ++i) {
      const struct lco_instr *instr =
         first_program_opcode(&program, tuple_contract[i].opcode);
      bool vgpr_window = instr != NULL &&
         instr->num_srcs == tuple_contract[i].tuple_width + 2;
      for (unsigned s = 0; vgpr_window && s < tuple_contract[i].tuple_width;
           ++s)
         vgpr_window = instr->srcs[s].reg_class == LCO_REG_VGPR;
      expect(vgpr_window &&
                instr->srcs[tuple_contract[i].tuple_width].reg_class ==
                   LCO_REG_SGPR &&
                instr->srcs[tuple_contract[i].tuple_width + 1].reg_class ==
                   LCO_REG_SGPR,
             "native gather keeps the complete VGPR window before image/sampler tails");
   }

   const struct {
      enum lco_opcode opcode;
      uint8_t dmask;
   } expected[] = {
      {LCO_OPCODE_GATHER_LZ_2D, 1},
      {LCO_OPCODE_GATHER_LZ_2D_ARRAY, 4},
      {LCO_OPCODE_GATHER_LZ_O_2D, 2},
   };
   for (unsigned e = 0; e < ARRAY_SIZE(expected); ++e) {
      const struct lco_instr *instr =
         first_program_opcode(&program, expected[e].opcode);
      expect(instr && instr->dmask == expected[e].dmask,
             "tg4 component maps to the native gather dmask");
   }
   lco_program_finish(&program);

   struct lco_binary binary;
   const struct lco_compile_options options = {.validate_ir = true};
   const enum lco_status status =
      lco_compile_shader_nir(b.shader, &options, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "native gather compile: %s\n", binary.error);
   expect(status == LCO_SUCCESS,
          "pack and validate the complete native gather shader");
   unsigned lz = 0, lz_offset = 0;
   unsigned dmask_counts[16] = {0};
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      const uint32_t hi = binary.code[i * LCO_INSTRUCTION_DWORDS + 1];
      const uint32_t dmask = hi & 0xf;
      if ((hi & UINT32_C(0xfffc0000)) == UINT32_C(0x28940000)) {
         lz++;
         dmask_counts[dmask]++;
      } else if ((hi & UINT32_C(0xfffc0000)) == UINT32_C(0x28c40000)) {
         lz_offset++;
         dmask_counts[dmask]++;
      }
   }
   expect(lz == 2 && lz_offset == 1 && dmask_counts[1] == 1 &&
             dmask_counts[2] == 1 && dmask_counts[4] == 1,
          "packed gather_lz and gather_lz_o retain each component dmask");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);

   /* Explicit LOD is carried after the normalized coordinates.  The carrier
    * covers both gather_l and gather_l_o; the Vulkan contract stays limited to
    * float32 2D/2D-array and constant-offset 2D forms until the remaining
    * modifiers have their own semantic contract. */
   nir_builder explicit_lod = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO native gather explicit LOD");
   nir_def *lod_2d = nir_build_tex(
      &explicit_lod, nir_texop_tg4,
      .coord = nir_imm_vec2(&explicit_lod, 0.25f, 0.75f),
      .lod = nir_imm_float(&explicit_lod, 1.0f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&explicit_lod, 0x400),
      .sampler_handle = nir_imm_int(&explicit_lod, 0x400),
      .dest_type = nir_type_float32);
   nir_def *lod_array = nir_build_tex(
      &explicit_lod, nir_texop_tg4,
      .coord = nir_imm_vec3(&explicit_lod, 0.25f, 0.75f, 2.0f),
      .lod = nir_imm_float(&explicit_lod, 1.0f),
      .dim = GLSL_SAMPLER_DIM_2D, .is_array = true,
      .texture_handle = nir_imm_int(&explicit_lod, 0x400),
      .sampler_handle = nir_imm_int(&explicit_lod, 0x400),
      .dest_type = nir_type_float32);
   nir_def *lod_offset_value = nir_imm_ivec2(&explicit_lod, -3, 5);
   nir_def *lod_offset = nir_build_tex(
      &explicit_lod, nir_texop_tg4,
      .coord = nir_imm_vec2(&explicit_lod, 0.25f, 0.75f),
      .lod = nir_imm_float(&explicit_lod, 1.0f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&explicit_lod, 0x400),
      .sampler_handle = nir_imm_int(&explicit_lod, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr_add_src(nir_def_as_tex(lod_offset), nir_tex_src_offset,
                         lod_offset_value);
   nir_store_output(
      &explicit_lod,
      nir_vec4(&explicit_lod, nir_channel(&explicit_lod, lod_2d, 0),
               nir_channel(&explicit_lod, lod_array, 0),
               nir_channel(&explicit_lod, lod_offset, 0),
               nir_imm_float(&explicit_lod, 0.0f)),
      nir_imm_int(&explicit_lod, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program explicit_lod_program = {0};
   char explicit_lod_error[160] = {0};
   expect(lco_select_program(explicit_lod.shader, NULL,
                             &explicit_lod_program, explicit_lod_error,
                             sizeof(explicit_lod_error)) == LCO_SUCCESS,
          explicit_lod_error[0] ? explicit_lod_error
                                : "select native explicit LOD gathers");
   expect(count_program_opcode(&explicit_lod_program,
                               LCO_OPCODE_GATHER_L_2D) == 1 &&
             count_program_opcode(&explicit_lod_program,
                                  LCO_OPCODE_GATHER_L_2D_ARRAY) == 1 &&
             count_program_opcode(&explicit_lod_program,
                                  LCO_OPCODE_GATHER_L_O_2D) == 1 &&
             count_program_opcode(&explicit_lod_program,
                                  LCO_OPCODE_GATHER_L_O_2D_ARRAY) == 0,
          "native explicit LOD gather variants retain their tuple shapes");
   const struct {
      enum lco_opcode opcode;
      unsigned tuple_width;
   } explicit_lod_tuples[] = {
      {LCO_OPCODE_GATHER_L_2D, 3},
      {LCO_OPCODE_GATHER_L_2D_ARRAY, 4},
      {LCO_OPCODE_GATHER_L_O_2D, 4},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(explicit_lod_tuples); ++i) {
      const struct lco_instr *instr =
         first_program_opcode(&explicit_lod_program,
                              explicit_lod_tuples[i].opcode);
      bool valid_window = instr != NULL &&
         instr->num_srcs == explicit_lod_tuples[i].tuple_width + 2;
      for (unsigned s = 0; valid_window &&
           s < explicit_lod_tuples[i].tuple_width; ++s)
         valid_window = instr->srcs[s].reg_class == LCO_REG_VGPR;
      expect(valid_window &&
                instr->srcs[explicit_lod_tuples[i].tuple_width].reg_class ==
                   LCO_REG_SGPR &&
                instr->srcs[explicit_lod_tuples[i].tuple_width + 1].reg_class ==
                   LCO_REG_SGPR,
             "explicit LOD gather keeps VGPR window before descriptors");
   }
   struct lco_binary explicit_lod_binary;
   const enum lco_status explicit_lod_status =
      lco_compile_shader_nir(explicit_lod.shader, &options,
                             &explicit_lod_binary);
   if (explicit_lod_status != LCO_SUCCESS)
      fprintf(stderr, "native explicit LOD gather compile: %s\n",
              explicit_lod_binary.error);
   expect(explicit_lod_status == LCO_SUCCESS,
          "pack and validate native explicit LOD gathers");
   lco_binary_finish(&explicit_lod_binary);
   lco_program_finish(&explicit_lod_program);
   ralloc_free(explicit_lod.shader);

   /* The carrier has a gather_b variant.  The Vulkan bias tuple stays narrow:
    * non-array, implicit-LOD, one scalar zero bias before {x,y}.  Nonzero bias
    * and offset/array/compare combinations stay fail-closed until their own
    * semantic contracts exist. */
   nir_builder bias = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO native gather bias");
   nir_def *bias_value = nir_imm_float(&bias, 0.0f);
   nir_def *bias_gather = nir_build_tex(
      &bias, nir_texop_tg4,
      .coord = nir_imm_vec2(&bias, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&bias, 0x400),
      .sampler_handle = nir_imm_int(&bias, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *bias_tex = nir_def_as_tex(bias_gather);
   bias_tex->is_gather_implicit_lod = true;
   nir_tex_instr_add_src(bias_tex, nir_tex_src_bias, bias_value);
   nir_store_output(&bias, bias_gather, nir_imm_int(&bias, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program bias_program = {0};
   char bias_error[160] = {0};
   expect(lco_select_program(bias.shader, NULL, &bias_program, bias_error,
                             sizeof(bias_error)) == LCO_SUCCESS,
          bias_error[0] ? bias_error : "select native gather bias");
   const struct lco_instr *bias_instr =
      first_program_opcode(&bias_program, LCO_OPCODE_GATHER_B_2D);
   const struct lco_native_gather_layout bias_layout =
      lco_native_gather_layout(bias_tex);
   expect(bias_instr && bias_instr->num_srcs == 5 &&
             bias_layout.kind == LCO_NATIVE_GATHER_TUPLE_BIAS_COORDS &&
             bias_layout.width == 3 && bias_layout.coord_slot == 1 &&
             bias_layout.lod_slot == 0 && bias_layout.has_bias &&
             !bias_layout.has_lod,
          "native gather bias keeps bias,x,y without an LOD slot");
   struct lco_binary bias_binary;
   const enum lco_status bias_status =
      lco_compile_shader_nir(bias.shader, &options, &bias_binary);
   if (bias_status != LCO_SUCCESS)
      fprintf(stderr, "native gather bias compile: %s\n", bias_binary.error);
   expect(bias_status == LCO_SUCCESS,
          "pack and validate native gather bias");
   lco_binary_finish(&bias_binary);
   lco_program_finish(&bias_program);
   ralloc_free(bias.shader);

   /* A nonzero bias can select a different mip level, which the single-level
    * descriptor cannot observe.  Keep it fail-closed. */
   nir_builder nonzero_bias = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO nonzero gather bias rejection");
   nir_def *nonzero_bias_value = nir_imm_float(&nonzero_bias, 1.0f);
   nir_def *nonzero_gather = nir_build_tex(
      &nonzero_bias, nir_texop_tg4,
      .coord = nir_imm_vec2(&nonzero_bias, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&nonzero_bias, 0x400),
      .sampler_handle = nir_imm_int(&nonzero_bias, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *nonzero_bias_tex = nir_def_as_tex(nonzero_gather);
   nonzero_bias_tex->is_gather_implicit_lod = true;
   nir_tex_instr_add_src(nonzero_bias_tex, nir_tex_src_bias,
                         nonzero_bias_value);
   struct lco_program nonzero_bias_program = {0};
   char nonzero_bias_error[160] = {0};
   const enum lco_status nonzero_bias_status =
      lco_select_program(nonzero_bias.shader, NULL, &nonzero_bias_program,
                         nonzero_bias_error, sizeof(nonzero_bias_error));
   expect(nonzero_bias_status == LCO_ERROR_UNSUPPORTED &&
             count_program_opcode(&nonzero_bias_program,
                                  LCO_OPCODE_GATHER_B_2D) == 0,
          "nonzero gather bias stays fail-closed");
   lco_program_finish(&nonzero_bias_program);
   ralloc_free(nonzero_bias.shader);

   /* The carrier has no array-bias window.  Keep this source
    * combination outside native selection rather than dropping the layer. */
   nir_builder array_bias = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO array gather bias rejection");
   nir_def *array_bias_value = nir_imm_float(&array_bias, 0.0f);
   nir_def *bias_array_gather = nir_build_tex(
      &array_bias, nir_texop_tg4,
      .coord = nir_imm_vec3(&array_bias, 0.25f, 0.75f, 1.0f),
      .dim = GLSL_SAMPLER_DIM_2D, .is_array = true,
      .texture_handle = nir_imm_int(&array_bias, 0x400),
      .sampler_handle = nir_imm_int(&array_bias, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *array_bias_tex = nir_def_as_tex(bias_array_gather);
   array_bias_tex->is_gather_implicit_lod = true;
   nir_tex_instr_add_src(array_bias_tex, nir_tex_src_bias,
                         array_bias_value);
   struct lco_program array_bias_program = {0};
   char array_bias_error[160] = {0};
   const enum lco_status array_bias_status =
      lco_select_program(array_bias.shader, NULL, &array_bias_program,
                         array_bias_error, sizeof(array_bias_error));
   expect(array_bias_status == LCO_ERROR_UNSUPPORTED &&
             count_program_opcode(&array_bias_program,
                                  LCO_OPCODE_GATHER_B_2D) == 0,
          "array gather bias stays outside the native tuple");
   lco_program_finish(&array_bias_program);
   ralloc_free(array_bias.shader);

   /* Bias plus an explicit LOD needs a distinct carrier form; do not treat
    * the implicit gather_b tuple as if it consumed both values. */
   nir_builder bias_lod = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO gather bias explicit LOD rejection");
   nir_def *bias_lod_value = nir_imm_float(&bias_lod, 0.0f);
   nir_def *bias_lod_lod = nir_imm_float(&bias_lod, 1.0f);
   nir_def *bias_lod_texel = nir_build_tex(
      &bias_lod, nir_texop_tg4,
      .coord = nir_imm_vec2(&bias_lod, 0.25f, 0.75f),
      .lod = bias_lod_lod, .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&bias_lod, 0x400),
      .sampler_handle = nir_imm_int(&bias_lod, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *bias_lod_tex = nir_def_as_tex(bias_lod_texel);
   bias_lod_tex->is_gather_implicit_lod = true;
   nir_tex_instr_add_src(bias_lod_tex, nir_tex_src_bias, bias_lod_value);
   struct lco_program bias_lod_program = {0};
   char bias_lod_error[160] = {0};
   const enum lco_status bias_lod_status =
      lco_select_program(bias_lod.shader, NULL, &bias_lod_program,
                         bias_lod_error, sizeof(bias_lod_error));
   expect(bias_lod_status == LCO_ERROR_UNSUPPORTED &&
             count_program_opcode(&bias_lod_program,
                                  LCO_OPCODE_GATHER_B_2D) == 0,
          "gather bias plus explicit LOD stays fail-closed");
   lco_program_finish(&bias_lod_program);
   ralloc_free(bias_lod.shader);

   /* The tuple is a 32-bit source window.  A 16-bit bias must not
    * be reinterpreted as a 32-bit payload. */
   nir_builder narrow_bias = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO narrow gather bias rejection");
   nir_def *narrow_bias_value = nir_imm_float16(&narrow_bias, 0.0f);
   nir_def *narrow_bias_texel = nir_build_tex(
      &narrow_bias, nir_texop_tg4,
      .coord = nir_imm_vec2(&narrow_bias, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&narrow_bias, 0x400),
      .sampler_handle = nir_imm_int(&narrow_bias, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *narrow_bias_tex = nir_def_as_tex(narrow_bias_texel);
   narrow_bias_tex->is_gather_implicit_lod = true;
   nir_tex_instr_add_src(narrow_bias_tex, nir_tex_src_bias,
                         narrow_bias_value);
   struct lco_program narrow_bias_program = {0};
   char narrow_bias_error[160] = {0};
   const enum lco_status narrow_bias_status =
      lco_select_program(narrow_bias.shader, NULL, &narrow_bias_program,
                         narrow_bias_error, sizeof(narrow_bias_error));
   expect(narrow_bias_status == LCO_ERROR_UNSUPPORTED &&
             count_program_opcode(&narrow_bias_program,
                                  LCO_OPCODE_GATHER_B_2D) == 0,
          "16-bit gather bias stays outside the native tuple");
   lco_program_finish(&narrow_bias_program);
   ralloc_free(narrow_bias.shader);

   /* Old-style shadow textureGather returns four compare results.  The
    * comparator is a leading tuple source for gather_c_lz; new-style scalar
    * shadow gathers remain outside the native contract. */
   nir_builder shadow = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO native shadow gather");
   nir_def *shadow_gather = nir_build_tex(
      &shadow, nir_texop_tg4,
      .coord = nir_imm_vec2(&shadow, 0.25f, 0.75f),
      .comparator = nir_imm_float(&shadow, 0.5f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&shadow, 0x400),
      .sampler_handle = nir_imm_int(&shadow, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *shadow_tex = nir_def_as_tex(shadow_gather);
   shadow_tex->is_new_style_shadow = false;
   shadow_tex->def.num_components = 4;
   shadow_tex->component = 3;
   nir_def *shadow_gather_x = nir_channel(&shadow, shadow_gather, 0);
   nir_def *shadow_gather_y = nir_channel(&shadow, shadow_gather, 1);
   nir_def *shadow_combined = nir_vec4(&shadow, shadow_gather_x,
                                       shadow_gather_x,
                                       shadow_gather_y,
                                       shadow_gather_y);
   nir_store_output(&shadow,
                    shadow_combined,
                    nir_imm_int(&shadow, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program shadow_program = {0};
   char shadow_error[160] = {0};
   const enum lco_status shadow_select =
      lco_select_program(shadow.shader, NULL, &shadow_program, shadow_error,
                         sizeof(shadow_error));
   expect(shadow_select == LCO_SUCCESS,
          shadow_error[0] ? shadow_error : "select native shadow gather");
   const struct lco_instr *shadow_instr =
      first_program_opcode(&shadow_program, LCO_OPCODE_GATHER_C_LZ_2D);
   expect(shadow_instr && shadow_instr->dmask == 8,
          "shadow gather comparator selects gather_c_lz and component dmask");
   const struct lco_native_gather_layout shadow_layout =
      lco_native_gather_layout(shadow_tex);
   expect(shadow_layout.kind == LCO_NATIVE_GATHER_TUPLE_COMPARE_COORDS &&
             shadow_layout.width == 4 && shadow_layout.coord_slot == 1 &&
             shadow_layout.lod_slot == 3 && shadow_layout.has_compare &&
             !shadow_layout.has_offset,
          "shadow gather layout prefixes compare before coordinates");
   struct lco_binary shadow_binary;
   const enum lco_status shadow_status =
      lco_compile_shader_nir(shadow.shader, &options, &shadow_binary);
   if (shadow_status != LCO_SUCCESS)
      fprintf(stderr, "native shadow gather compile: %s\n",
              shadow_binary.error);
   expect(shadow_status == LCO_SUCCESS,
          "pack and validate the native shadow gather shader");
   lco_binary_finish(&shadow_binary);
   lco_program_finish(&shadow_program);
   ralloc_free(shadow.shader);

   /* Shadow gathers lowered by Vulkan use scalar explicit-LOD samples.  The
    * compare value remains the first VGPR in the samp_c_l tuple. */
   nir_builder shadow_lod = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO shadow explicit LOD sample");
   nir_def *shadow_sample_l = nir_build_tex(
      &shadow_lod, nir_texop_txl,
      .coord = nir_imm_vec2(&shadow_lod, 0.25f, 0.75f),
      .comparator = nir_imm_float(&shadow_lod, 0.5f),
      .lod = nir_imm_float(&shadow_lod, 1.0f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&shadow_lod, 0x400),
      .sampler_handle = nir_imm_int(&shadow_lod, 0x400),
      .dest_type = nir_type_float32);
   nir_store_output(&shadow_lod,
                    nir_vec4(&shadow_lod, shadow_sample_l, shadow_sample_l,
                             shadow_sample_l, shadow_sample_l),
                    nir_imm_int(&shadow_lod, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program shadow_lod_program = {0};
   char shadow_lod_error[160] = {0};
   expect(lco_select_program(shadow_lod.shader, NULL, &shadow_lod_program,
                             shadow_lod_error,
                             sizeof(shadow_lod_error)) == LCO_SUCCESS,
          shadow_lod_error[0] ? shadow_lod_error
                              : "select shadow explicit LOD sample");
   const struct lco_instr *shadow_lod_instr =
      first_program_opcode(&shadow_lod_program, LCO_OPCODE_SAMP_C_L);
   expect(shadow_lod_instr && shadow_lod_instr->num_srcs == 6 &&
             shadow_lod_instr->srcs[0].reg_class == LCO_REG_VGPR &&
             shadow_lod_instr->srcs[1].reg_class == LCO_REG_VGPR &&
             shadow_lod_instr->srcs[2].reg_class == LCO_REG_VGPR &&
             shadow_lod_instr->srcs[3].reg_class == LCO_REG_VGPR,
          "shadow explicit LOD sample keeps compare-first VGPR tuple");
   struct lco_binary shadow_lod_binary;
   const enum lco_status shadow_lod_status =
      lco_compile_shader_nir(shadow_lod.shader, &options,
                             &shadow_lod_binary);
   if (shadow_lod_status != LCO_SUCCESS)
      fprintf(stderr, "shadow explicit LOD sample compile: %s\n",
              shadow_lod_binary.error);
   expect(shadow_lod_status == LCO_SUCCESS,
          "pack and validate shadow explicit LOD sample");
   unsigned shadow_c_l = 0;
   for (size_t n = 0; n < shadow_lod_binary.instruction_count; ++n)
      shadow_c_l += (shadow_lod_binary.code[n * LCO_INSTRUCTION_DWORDS + 1] &
                     UINT32_C(0xfffc0000)) == UINT32_C(0x28300000);
   expect(shadow_c_l == 1,
          "shadow explicit LOD sample emits samp_c_l");
   lco_binary_finish(&shadow_lod_binary);
   lco_program_finish(&shadow_lod_program);
   ralloc_free(shadow_lod.shader);

   /* Array shadow samples carry the layer between the 2D coordinates and
    * the explicit LOD.  The dedicated alias prevents the five-value tuple
    * from being truncated to samp_c_l's non-array width. */
   nir_builder shadow_lod_array = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO array shadow explicit LOD sample");
   nir_def *shadow_array_sample = nir_build_tex(
      &shadow_lod_array, nir_texop_txl,
      .coord = nir_imm_vec3(&shadow_lod_array, 0.25f, 0.75f, 2.0f),
      .comparator = nir_imm_float(&shadow_lod_array, 0.5f),
      .lod = nir_imm_float(&shadow_lod_array, 1.0f),
      .dim = GLSL_SAMPLER_DIM_2D, .is_array = true,
      .texture_handle = nir_imm_int(&shadow_lod_array, 0x400),
      .sampler_handle = nir_imm_int(&shadow_lod_array, 0x400),
      .dest_type = nir_type_float32);
   nir_store_output(&shadow_lod_array,
                    nir_vec4(&shadow_lod_array, shadow_array_sample,
                             shadow_array_sample, shadow_array_sample,
                             shadow_array_sample),
                    nir_imm_int(&shadow_lod_array, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program shadow_lod_array_program = {0};
   char shadow_lod_array_error[160] = {0};
   expect(lco_select_program(shadow_lod_array.shader, NULL,
                             &shadow_lod_array_program,
                             shadow_lod_array_error,
                             sizeof(shadow_lod_array_error)) == LCO_SUCCESS,
          shadow_lod_array_error[0] ? shadow_lod_array_error
                                    : "select array shadow explicit LOD sample");
   const struct lco_instr *shadow_lod_array_instr =
      first_program_opcode(&shadow_lod_array_program,
                           LCO_OPCODE_SAMP_C_L_2D_ARRAY);
   const struct lco_instr *shadow_lod_array_copy =
      first_program_opcode(&shadow_lod_array_program, LCO_OPCODE_P_PARALLELCOPY8);
   expect(shadow_lod_array_instr && shadow_lod_array_instr->num_srcs == 7 &&
             shadow_lod_array_copy &&
             shadow_lod_array_copy->srcs[0].kind == LCO_INDEX_CONSTANT &&
             shadow_lod_array_copy->srcs[1].kind == LCO_INDEX_CONSTANT &&
             shadow_lod_array_copy->srcs[2].kind == LCO_INDEX_CONSTANT &&
             shadow_lod_array_copy->srcs[3].kind == LCO_INDEX_CONSTANT &&
             shadow_lod_array_copy->srcs[4].kind == LCO_INDEX_CONSTANT,
          "array shadow explicit LOD keeps compare, layer, and LOD tuple");
   struct lco_binary shadow_lod_array_binary;
   const enum lco_status shadow_lod_array_status =
      lco_compile_shader_nir(shadow_lod_array.shader, &options,
                             &shadow_lod_array_binary);
   if (shadow_lod_array_status != LCO_SUCCESS)
      fprintf(stderr, "array shadow explicit LOD sample compile: %s\n",
              shadow_lod_array_binary.error);
   expect(shadow_lod_array_status == LCO_SUCCESS,
          "pack and validate array shadow explicit LOD sample");
   lco_binary_finish(&shadow_lod_array_binary);
   lco_program_finish(&shadow_lod_array_program);
   ralloc_free(shadow_lod_array.shader);

   /* The old-style shadow offset tuple is
    * {compare, packed_offset, x, y, lod}.  Exercise both the selector and
    * packer so the compare/offset ordering cannot regress. */
   nir_builder shadow_offset = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO native shadow gather offset");
   nir_def *shadow_offset_value =
      nir_imm_ivec2(&shadow_offset, -3, 5);
   nir_def *shadow_offset_gather = nir_build_tex(
      &shadow_offset, nir_texop_tg4,
      .coord = nir_imm_vec2(&shadow_offset, 0.25f, 0.75f),
      .comparator = nir_imm_float(&shadow_offset, 0.5f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&shadow_offset, 0x400),
      .sampler_handle = nir_imm_int(&shadow_offset, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *shadow_offset_tex =
      nir_def_as_tex(shadow_offset_gather);
   shadow_offset_tex->is_new_style_shadow = false;
   shadow_offset_tex->def.num_components = 4;
   shadow_offset_tex->component = 0;
   nir_tex_instr_add_src(shadow_offset_tex, nir_tex_src_offset,
                         shadow_offset_value);
   nir_store_output(&shadow_offset, shadow_offset_gather,
                    nir_imm_int(&shadow_offset, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program shadow_offset_program = {0};
   char shadow_offset_error[160] = {0};
   expect(lco_select_program(shadow_offset.shader, NULL,
                             &shadow_offset_program, shadow_offset_error,
                             sizeof(shadow_offset_error)) == LCO_SUCCESS,
          shadow_offset_error[0] ? shadow_offset_error
                                 : "select native shadow offset gather");
   const struct lco_instr *shadow_offset_instr =
      first_program_opcode(&shadow_offset_program,
                           LCO_OPCODE_GATHER_C_LZ_O_2D);
   const struct lco_instr *shadow_offset_copy =
      first_program_opcode(&shadow_offset_program, LCO_OPCODE_P_PARALLELCOPY9);
   expect(shadow_offset_instr && shadow_offset_instr->dmask == 1 &&
             shadow_offset_instr->srcs[0].kind == LCO_INDEX_TEMP &&
             shadow_offset_instr->srcs[1].kind == LCO_INDEX_TEMP &&
             shadow_offset_copy &&
             shadow_offset_copy->srcs[0].kind == LCO_INDEX_CONSTANT &&
             shadow_offset_copy->srcs[0].value == 0x3f000000 &&
             shadow_offset_copy->srcs[1].kind == LCO_INDEX_CONSTANT &&
             shadow_offset_copy->srcs[1].value == 0x053d,
          "shadow offset gather keeps compare then packed offset ordering");
   const struct lco_native_gather_layout shadow_offset_layout =
      lco_native_gather_layout(shadow_offset_tex);
   expect(shadow_offset_layout.kind ==
             LCO_NATIVE_GATHER_TUPLE_COMPARE_OFFSET_COORDS &&
             shadow_offset_layout.width == 5 &&
             shadow_offset_layout.coord_slot == 2 &&
             shadow_offset_layout.lod_slot == 4 &&
             shadow_offset_layout.has_compare &&
             shadow_offset_layout.has_offset,
          "shadow offset layout prefixes compare and packed offset");
   struct lco_binary shadow_offset_binary;
   const enum lco_status shadow_offset_status =
      lco_compile_shader_nir(shadow_offset.shader, &options,
                             &shadow_offset_binary);
   if (shadow_offset_status != LCO_SUCCESS)
      fprintf(stderr, "native shadow offset gather compile: %s\n",
              shadow_offset_binary.error);
   expect(shadow_offset_status == LCO_SUCCESS,
          "pack and validate native shadow offset gather");
   lco_binary_finish(&shadow_offset_binary);
   lco_program_finish(&shadow_offset_program);
   ralloc_free(shadow_offset.shader);

   /* Explicit LOD uses the same compare/offset prefix and replaces the
    * implicit zero in the final tuple slot. */
   nir_builder shadow_offset_lod = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO native shadow gather offset explicit LOD");
   nir_def *shadow_offset_lod_value =
      nir_imm_ivec2(&shadow_offset_lod, -3, 5);
   nir_def *shadow_offset_lod_gather = nir_build_tex(
      &shadow_offset_lod, nir_texop_tg4,
      .coord = nir_imm_vec2(&shadow_offset_lod, 0.25f, 0.75f),
      .comparator = nir_imm_float(&shadow_offset_lod, 0.5f),
      .lod = nir_imm_float(&shadow_offset_lod, 1.0f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&shadow_offset_lod, 0x400),
      .sampler_handle = nir_imm_int(&shadow_offset_lod, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *shadow_offset_lod_tex =
      nir_def_as_tex(shadow_offset_lod_gather);
   shadow_offset_lod_tex->is_new_style_shadow = false;
   shadow_offset_lod_tex->def.num_components = 4;
   nir_tex_instr_add_src(shadow_offset_lod_tex, nir_tex_src_offset,
                         shadow_offset_lod_value);
   nir_store_output(&shadow_offset_lod, shadow_offset_lod_gather,
                    nir_imm_int(&shadow_offset_lod, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program shadow_offset_lod_program = {0};
   char shadow_offset_lod_error[160] = {0};
   expect(lco_select_program(shadow_offset_lod.shader, NULL,
                             &shadow_offset_lod_program,
                             shadow_offset_lod_error,
                             sizeof(shadow_offset_lod_error)) == LCO_SUCCESS,
          shadow_offset_lod_error[0] ? shadow_offset_lod_error
                                     : "select native shadow offset LOD gather");
   const struct lco_instr *shadow_offset_lod_instr =
      first_program_opcode(&shadow_offset_lod_program,
                           LCO_OPCODE_GATHER_C_L_O_2D);
   const struct lco_instr *shadow_offset_lod_copy =
      first_program_opcode(&shadow_offset_lod_program,
                           LCO_OPCODE_P_PARALLELCOPY9);
   expect(shadow_offset_lod_instr && shadow_offset_lod_instr->dmask == 1 &&
             shadow_offset_lod_copy &&
             shadow_offset_lod_copy->srcs[0].kind == LCO_INDEX_CONSTANT &&
             shadow_offset_lod_copy->srcs[0].value == 0x3f000000 &&
             shadow_offset_lod_copy->srcs[1].kind == LCO_INDEX_CONSTANT &&
             shadow_offset_lod_copy->srcs[1].value == 0x053d &&
             shadow_offset_lod_copy->srcs[4].kind == LCO_INDEX_CONSTANT &&
             shadow_offset_lod_copy->srcs[4].value == 0x3f800000,
          "shadow offset explicit LOD keeps compare, offset, and LOD order");
   struct lco_binary shadow_offset_lod_binary;
   const enum lco_status shadow_offset_lod_status =
      lco_compile_shader_nir(shadow_offset_lod.shader, &options,
                             &shadow_offset_lod_binary);
   if (shadow_offset_lod_status != LCO_SUCCESS)
      fprintf(stderr, "native shadow offset LOD gather compile: %s\n",
              shadow_offset_lod_binary.error);
   expect(shadow_offset_lod_status == LCO_SUCCESS,
          "pack and validate native shadow offset LOD gather");
   lco_binary_finish(&shadow_offset_lod_binary);
   lco_program_finish(&shadow_offset_lod_program);
   ralloc_free(shadow_offset_lod.shader);

   /* Array shadow still needs a layer placement in addition to the compare and
    * offset fields; retain the fail-closed boundary until its carrier is
    * defined. */
   nir_builder shadow_array_offset = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO array shadow gather offset");
   nir_def *shadow_array_offset_value =
      nir_imm_ivec2(&shadow_array_offset, -3, 5);
   nir_def *array_gather = nir_build_tex(
      &shadow_array_offset, nir_texop_tg4,
      .coord = nir_imm_vec3(&shadow_array_offset, 0.25f, 0.75f, 2.0f),
      .comparator = nir_imm_float(&shadow_array_offset, 0.5f),
      .dim = GLSL_SAMPLER_DIM_2D, .is_array = true,
      .texture_handle = nir_imm_int(&shadow_array_offset, 0x400),
      .sampler_handle = nir_imm_int(&shadow_array_offset, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *array_tex = nir_def_as_tex(array_gather);
   array_tex->is_new_style_shadow = false;
   array_tex->def.num_components = 4;
   nir_tex_instr_add_src(array_tex, nir_tex_src_offset,
                         shadow_array_offset_value);
   nir_store_output(&shadow_array_offset, array_gather,
                    nir_imm_int(&shadow_array_offset, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program shadow_array_program = {0};
   char shadow_array_error[160] = {0};
   expect(lco_select_program(shadow_array_offset.shader, NULL,
                             &shadow_array_program, shadow_array_error,
                             sizeof(shadow_array_error)) == LCO_ERROR_UNSUPPORTED &&
             first_program_opcode(&shadow_array_program,
                                  LCO_OPCODE_GATHER_C_LZ_O_2D_ARRAY) == NULL,
          "array shadow offset gather remains fail-closed");
   lco_program_finish(&shadow_array_program);
   ralloc_free(shadow_array_offset.shader);
}

void
test_native_gather_fail_closed(void)
{
   /* A tg4 without a sampler handle must never reach the gather packer with
    * an uninitialized sampler tuple. */
   nir_builder missing_sampler = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO gather missing sampler");
   nir_def *gather = nir_build_tex(
      &missing_sampler, nir_texop_tg4,
      .coord = nir_imm_vec2(&missing_sampler, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&missing_sampler, 0x400),
      .dest_type = nir_type_float32);
   nir_store_output(&missing_sampler, gather, nir_imm_int(&missing_sampler, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(missing_sampler.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
          "native gather without a sampler handle fails closed");
   lco_program_finish(&program);
   ralloc_free(missing_sampler.shader);

   /* The carrier and the Vulkan swizzle CTS matrix cover 32-bit signed and
    * unsigned gathers as well as floating-point results.  Keep the same
    * structural tuple gate for all three scalar result classes. */
   const nir_alu_type integer_types[] = {
      nir_type_int32,
      nir_type_uint32,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(integer_types); ++i) {
      nir_builder integer = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &lco_nir_options,
         i ? "LCO uint gather native gate" : "LCO int gather native gate");
      gather = nir_build_tex(
         &integer, nir_texop_tg4,
         .coord = nir_imm_vec2(&integer, 0.25f, 0.75f),
         .dim = GLSL_SAMPLER_DIM_2D,
         .texture_handle = nir_imm_int(&integer, 0x400),
         .sampler_handle = nir_imm_int(&integer, 0x400),
         .dest_type = integer_types[i]);
      nir_store_output(&integer, gather, nir_imm_int(&integer, 0),
                       .write_mask = 0xf, .src_type = integer_types[i],
                       .io_semantics.location = FRAG_RESULT_COLOR);
      program = (struct lco_program) {0};
      memset(error, 0, sizeof(error));
      const enum lco_status integer_status =
         lco_select_program(integer.shader, NULL, &program, error,
                            sizeof(error));
      expect(integer_status == LCO_SUCCESS &&
                count_program_opcode(&program, LCO_OPCODE_GATHER_LZ_2D) == 1 &&
                count_program_opcode(&program, LCO_OPCODE_GATHER_LZ_O_2D) == 0 &&
                count_program_opcode(&program, LCO_OPCODE_S_BFE_U32) >= 1 &&
                count_program_opcode(&program, LCO_OPCODE_V_CMP_LG_I32) >= 1 &&
                count_program_opcode(&program, LCO_OPCODE_V_SELECT_B32) >= 4,
             i ? "uint gather selects the native tuple"
               : "int gather selects the native tuple");
      lco_program_finish(&program);
      ralloc_free(integer.shader);
   }

   /* A malformed LOD source must not be truncated into the scalar carrier
    * slot.  Valid float32 explicit LOD forms are covered by the positive
    * selection matrix above. */
   nir_builder explicit_lod = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO malformed gather LOD");
   nir_def *malformed_lod = nir_imm_vec2(&explicit_lod, 1.0f, 0.0f);
   gather = nir_build_tex(
      &explicit_lod, nir_texop_tg4,
      .coord = nir_imm_vec2(&explicit_lod, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&explicit_lod, 0x400),
      .sampler_handle = nir_imm_int(&explicit_lod, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr_add_src(nir_def_as_tex(gather), nir_tex_src_lod,
                         malformed_lod);
   nir_store_output(&explicit_lod, gather, nir_imm_int(&explicit_lod, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   program = (struct lco_program) {0};
   memset(error, 0, sizeof(error));
   expect(lco_select_program(explicit_lod.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
          "native gather with malformed LOD fails closed");
   lco_program_finish(&program);
   ralloc_free(explicit_lod.shader);

   /* nir_tex_instr_src_index() selects the first source of a type.  Duplicate
    * LODs are therefore rejected before native selection can drop the second
    * value from the carrier tuple. */
   nir_builder duplicate_lod = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO duplicate gather LOD sources");
   nir_def *duplicate_lod_value = nir_imm_float(&duplicate_lod, 2.0f);
   gather = nir_build_tex(
      &duplicate_lod, nir_texop_tg4,
      .coord = nir_imm_vec2(&duplicate_lod, 0.25f, 0.75f),
      .lod = nir_imm_float(&duplicate_lod, 1.0f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&duplicate_lod, 0x400),
      .sampler_handle = nir_imm_int(&duplicate_lod, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr_add_src(nir_def_as_tex(gather), nir_tex_src_lod,
                         duplicate_lod_value);
   nir_store_output(&duplicate_lod, gather,
                    nir_imm_int(&duplicate_lod, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   program = (struct lco_program) {0};
   memset(error, 0, sizeof(error));
   expect(lco_select_program(duplicate_lod.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED &&
             count_program_opcode(&program, LCO_OPCODE_GATHER_L_2D) == 0,
          "native gather with duplicate LOD sources fails closed");
   lco_program_finish(&program);
   ralloc_free(duplicate_lod.shader);

   /* Modifiers without a tuple slot (for example min_lod from the
    * AMD gather path) must remain unsupported at the LCO boundary. */
   nir_builder unsupported_source = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO gather unsupported source kind");
   nir_def *unsupported_min_lod_a = nir_imm_float(&unsupported_source, 0.5f);
   nir_def *unsupported_min_lod_b = nir_imm_float(&unsupported_source, 1.0f);
   gather = nir_build_tex(
      &unsupported_source, nir_texop_tg4,
      .coord = nir_imm_vec2(&unsupported_source, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&unsupported_source, 0x400),
      .sampler_handle = nir_imm_int(&unsupported_source, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr_add_src(nir_def_as_tex(gather), nir_tex_src_min_lod,
                         unsupported_min_lod_a);
   nir_tex_instr_add_src(nir_def_as_tex(gather), nir_tex_src_min_lod,
                         unsupported_min_lod_b);
   expect(!lco_gather_sources_unique(nir_def_as_tex(gather)),
          "duplicate gather min_lod sources are rejected structurally");
   nir_store_output(&unsupported_source, gather,
                    nir_imm_int(&unsupported_source, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   program = (struct lco_program) {0};
   memset(error, 0, sizeof(error));
   expect(lco_select_program(unsupported_source.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED &&
             count_program_opcode(&program, LCO_OPCODE_GATHER_LZ_2D) == 0,
          "native gather with an unsupported source kind fails closed");
   lco_program_finish(&program);
   ralloc_free(unsupported_source.shader);

   /* Gather results are always vec4.  A malformed narrower result must not be
    * widened or routed through a native tuple with an invalid dmask. */
   nir_builder invalid_result = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO gather invalid result shape");
   gather = nir_build_tex(
      &invalid_result, nir_texop_tg4,
      .coord = nir_imm_vec2(&invalid_result, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&invalid_result, 0x400),
      .sampler_handle = nir_imm_int(&invalid_result, 0x400),
      .dest_type = nir_type_float32);
   gather->num_components = 3;
   nir_store_output(&invalid_result, gather,
                    nir_imm_int(&invalid_result, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   program = (struct lco_program) {0};
   memset(error, 0, sizeof(error));
   expect(lco_select_program(invalid_result.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED &&
             count_program_opcode(&program, LCO_OPCODE_GATHER_LZ_2D) == 0,
          "native gather with an invalid result shape fails closed");
   lco_program_finish(&program);
   ralloc_free(invalid_result.shader);

   /* Native offset tuples consume exactly an ivec2.  A wider source must not
    * be truncated into the packed six-bit X/Y fields. */
   nir_builder malformed_offset = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO malformed gather offset shape");
   nir_def *bad_offset = nir_imm_ivec3(&malformed_offset, -3, 5, 1);
   gather = nir_build_tex(
      &malformed_offset, nir_texop_tg4,
      .coord = nir_imm_vec2(&malformed_offset, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&malformed_offset, 0x400),
      .sampler_handle = nir_imm_int(&malformed_offset, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr_add_src(nir_def_as_tex(gather), nir_tex_src_offset,
                         bad_offset);
   nir_store_output(&malformed_offset, gather,
                    nir_imm_int(&malformed_offset, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   program = (struct lco_program) {0};
   memset(error, 0, sizeof(error));
   expect(lco_select_program(malformed_offset.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED &&
             count_program_opcode(&program, LCO_OPCODE_GATHER_LZ_O_2D) == 0,
          "native gather with a non-ivec2 offset fails closed");
   lco_program_finish(&program);
   ralloc_free(malformed_offset.shader);

   /* The carrier has no 16-bit offset lane.  Keep a narrow source out of the
    * native path instead of reinterpreting its payload as signed 32-bit. */
   nir_builder narrow_offset = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO narrow gather offset source");
   nir_def *narrow_offset_value = nir_imm_ivec2(&narrow_offset, -3, 5);
   narrow_offset_value->bit_size = 16;
   gather = nir_build_tex(
      &narrow_offset, nir_texop_tg4,
      .coord = nir_imm_vec2(&narrow_offset, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&narrow_offset, 0x400),
      .sampler_handle = nir_imm_int(&narrow_offset, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr_add_src(nir_def_as_tex(gather), nir_tex_src_offset,
                         narrow_offset_value);
   nir_store_output(&narrow_offset, gather,
                    nir_imm_int(&narrow_offset, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   program = (struct lco_program) {0};
   memset(error, 0, sizeof(error));
   expect(lco_select_program(narrow_offset.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED &&
             count_program_opcode(&program, LCO_OPCODE_GATHER_LZ_O_2D) == 0,
          "native gather with a narrow offset source fails closed");
   lco_program_finish(&program);
   ralloc_free(narrow_offset.shader);

   /* The native gather offset contract is inclusive at both device limits;
    * an offset just outside either side must remain fail-closed. */
   nir_builder out_of_range_offset = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO gather offset outside device range");
   gather = nir_build_tex(
      &out_of_range_offset, nir_texop_tg4,
      .coord = nir_imm_vec2(&out_of_range_offset, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&out_of_range_offset, 0x400),
      .sampler_handle = nir_imm_int(&out_of_range_offset, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr_add_src(
      nir_def_as_tex(gather), nir_tex_src_offset,
      nir_imm_ivec2(&out_of_range_offset, 32, 0));
   nir_store_output(&out_of_range_offset, gather,
                    nir_imm_int(&out_of_range_offset, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   program = (struct lco_program) {0};
   memset(error, 0, sizeof(error));
   const enum lco_status out_of_range_status =
      lco_select_program(out_of_range_offset.shader, NULL, &program, error,
                         sizeof(error));
   expect(out_of_range_status == LCO_ERROR_UNSUPPORTED &&
             count_program_opcode(&program, LCO_OPCODE_GATHER_LZ_O_2D) == 0,
          "native gather offset above +31 fails closed");
   lco_program_finish(&program);
   ralloc_free(out_of_range_offset.shader);

   /* Four independent ConstOffsets are represented in tg4_offsets, not by a
    * single offset source.  They must stay on the software/fail-closed path
    * until a native multi-offset contract exists. */
   nir_builder explicit_offsets = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO gather explicit four offsets");
   gather = nir_build_tex(
      &explicit_offsets, nir_texop_tg4,
      .coord = nir_imm_vec2(&explicit_offsets, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&explicit_offsets, 0x400),
      .sampler_handle = nir_imm_int(&explicit_offsets, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *offset_tex = nir_def_as_tex(gather);
   offset_tex->tg4_offsets[0][0] = 1;
   nir_store_output(&explicit_offsets, gather,
                    nir_imm_int(&explicit_offsets, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   program = (struct lco_program) {0};
   memset(error, 0, sizeof(error));
   expect(lco_select_program(explicit_offsets.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
          "native gather with four explicit offsets fails closed");
   lco_program_finish(&program);
   ralloc_free(explicit_offsets.shader);

   /* The carrier broadcasts the tested offset into its VGPR window, so a
    * per-lane ivec2 is a different question: CTS cases with distinct per-lane
    * offsets do not follow from the broadcast result. */
   nir_builder dynamic_offset = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO gather dynamic offset");
   nir_def *dynamic_coord = nir_imm_vec2(&dynamic_offset, 0.25f, 0.75f);
   nir_def *dynamic_value = nir_load_input(
      &dynamic_offset, 2, 32, nir_imm_int(&dynamic_offset, 0), .base = 0,
      .component = 0, .dest_type = nir_type_int32,
      .io_semantics.location = VARYING_SLOT_VAR0);
   nir_def *dynamic_gather = nir_build_tex(
      &dynamic_offset, nir_texop_tg4, .coord = dynamic_coord,
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&dynamic_offset, 0x400),
      .sampler_handle = nir_imm_int(&dynamic_offset, 0x400),
      .dest_type = nir_type_float32);
   nir_tex_instr *dynamic_tex = nir_def_as_tex(dynamic_gather);
   nir_tex_instr_add_src(dynamic_tex, nir_tex_src_offset, dynamic_value);
   nir_store_output(&dynamic_offset, dynamic_gather,
                    nir_imm_int(&dynamic_offset, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   program = (struct lco_program) {0};
   memset(error, 0, sizeof(error));
   expect(lco_select_program(dynamic_offset.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED &&
             count_program_opcode(&program, LCO_OPCODE_GATHER_LZ_O_2D) == 0,
          "native gather with a dynamic offset remains fail-closed");
   lco_program_finish(&program);
   ralloc_free(dynamic_offset.shader);

   /* The native table is shape-specific.  A malformed extra coordinate must
    * not be truncated into the 2D tuple consumed by the gather packer. */
   nir_builder malformed_shape = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO gather malformed shape");
   gather = nir_build_tex(
      &malformed_shape, nir_texop_tg4,
      .coord = nir_imm_vec2(&malformed_shape, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&malformed_shape, 0x400),
      .sampler_handle = nir_imm_int(&malformed_shape, 0x400),
      .dest_type = nir_type_float32);
   nir_def_as_tex(gather)->coord_components = 3;
   nir_store_output(&malformed_shape, gather,
                    nir_imm_int(&malformed_shape, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   program = (struct lco_program) {0};
   memset(error, 0, sizeof(error));
   expect(lco_select_program(malformed_shape.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED &&
             count_program_opcode(&program, LCO_OPCODE_GATHER_LZ_2D) == 0,
          "native gather with a malformed coordinate shape fails closed");
   lco_program_finish(&program);
   ralloc_free(malformed_shape.shader);

   /* The tuple carrier is 32-bit only.  A coordinate SSA with the right
    * component count but a narrower element width must not be reinterpreted
    * as a native gather source. */
   nir_builder narrow_coord = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO gather narrow coordinate source");
   nir_def *narrow = nir_imm_vec2(&narrow_coord, 0.25f, 0.75f);
   narrow->bit_size = 16;
   gather = nir_build_tex(
      &narrow_coord, nir_texop_tg4, .coord = narrow,
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&narrow_coord, 0x400),
      .sampler_handle = nir_imm_int(&narrow_coord, 0x400),
      .dest_type = nir_type_float32);
   nir_store_output(&narrow_coord, gather,
                    nir_imm_int(&narrow_coord, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   program = (struct lco_program) {0};
   memset(error, 0, sizeof(error));
   expect(lco_select_program(narrow_coord.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED &&
             count_program_opcode(&program, LCO_OPCODE_GATHER_LZ_2D) == 0,
          "native gather with a narrow coordinate source fails closed");
   lco_program_finish(&program);
   ralloc_free(narrow_coord.shader);

   /* New-style shadow gathers produce a scalar result and must not be mapped
    * to the old-style four-result gather_c_lz instruction. */
   nir_builder new_shadow = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO new-style shadow gather");
   gather = nir_build_tex(
      &new_shadow, nir_texop_tg4,
      .coord = nir_imm_vec2(&new_shadow, 0.25f, 0.75f),
      .comparator = nir_imm_float(&new_shadow, 0.5f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&new_shadow, 0x400),
      .sampler_handle = nir_imm_int(&new_shadow, 0x400),
      .dest_type = nir_type_float32);
   nir_store_output(&new_shadow, gather, nir_imm_int(&new_shadow, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   program = (struct lco_program) {0};
   memset(error, 0, sizeof(error));
   expect(lco_select_program(new_shadow.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED &&
             count_program_opcode(&program, LCO_OPCODE_GATHER_C_LZ_2D) == 0,
          "new-style shadow gather remains fail-closed");
   lco_program_finish(&program);
   ralloc_free(new_shadow.shader);
}
