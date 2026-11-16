/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Native instruction and gather selection tests. */

#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_eval.h"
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
   nir_def *inputs[3];
   for (unsigned i = 0; i < ARRAY_SIZE(inputs); ++i)
      inputs[i] = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                nir_imm_int(&b, (4 + i) * 4), .align_mul = 4);
   nir_def *results[] = {
      nir_imul24(&b, inputs[0], inputs[1]),
      nir_umul24(&b, inputs[0], inputs[1]),
      nir_umad24(&b, inputs[0], inputs[1], inputs[2]),
      nir_pack_half_2x16_rtz_split(&b, inputs[0], inputs[1]),
   };
   for (unsigned i = 0; i < ARRAY_SIZE(results); ++i)
      nir_store_ssbo(&b, results[i], nir_imm_int(&b, 0), nir_imm_int(&b, i * 4),
                     .write_mask = 1, .align_mul = 4);

   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS, error);
   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);

   /* Flip the 24-bit sign independently of bit 31, exercise a wrapping add,
    * the RTZ side of a half ULP, negative zero and both packed half slots. */
   const struct { uint32_t left, right, addend, halves; } cases[] = {
      {0x3f800001, 0xbf001fff, 0xffffffff, 0xb8003c00},
      {0x3f801fff, 0x40002000, 0xedcb5432, 0x40013c00},
      {0x007fffff, 0x00800000, 0x80000001, 0x00000000},
      {0x40800000, 0xbf7fffff, 0x12345678, 0xbbff4400},
      {0x807fffff, 0x3f800000, 0xff000001, 0x3c008000},
      {0x3c8efa35, 0x3c8efa35, 0, 0x24772477},
   };
   for (unsigned n = 0; n < ARRAY_SIZE(cases); ++n) {
      const uint32_t a = cases[n].left & 0xffffff;
      const uint32_t b24 = cases[n].right & 0xffffff;
      const int64_t sa = a >= 0x800000 ? (int64_t)a - 0x1000000 : a;
      const int64_t sb = b24 >= 0x800000 ? (int64_t)b24 - 0x1000000 : b24;
      const uint32_t expected[] = {
         (uint32_t)(sa * sb), a * b24, a * b24 + cases[n].addend, cases[n].halves,
      };
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.memory[4] = cases[n].left;
      state.memory[5] = cases[n].right;
      state.memory[6] = cases[n].addend;
      for (unsigned i = 0; i < ARRAY_SIZE(expected); ++i)
         state.memory[i] = ~expected[i];
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned i = 0; i < ARRAY_SIZE(expected); ++i) {
         if (state.memory[i] != expected[i])
            fprintf(stderr, "case %u word %u: expected %08x, got %08x\n",
                    n, i, expected[i], state.memory[i]);
         expect(state.memory[i] == expected[i], "24-bit arithmetic and packed halves");
      }
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_native_gather_isel(void)
{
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
   struct lco_binary bias_binary;
   const enum lco_status bias_status =
      lco_compile_shader_nir(bias.shader, NULL, &bias_binary);
   if (bias_status != LCO_SUCCESS)
      fprintf(stderr, "native gather bias compile: %s\n", bias_binary.error);
   expect(bias_status == LCO_SUCCESS,
          "pack and validate native gather bias");
   lco_binary_finish(&bias_binary);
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
   expect(nonzero_bias_status == LCO_ERROR_UNSUPPORTED,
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
   expect(array_bias_status == LCO_ERROR_UNSUPPORTED,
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
   expect(bias_lod_status == LCO_ERROR_UNSUPPORTED,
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
   expect(narrow_bias_status == LCO_ERROR_UNSUPPORTED,
          "16-bit gather bias stays outside the native tuple");
   lco_program_finish(&narrow_bias_program);
   ralloc_free(narrow_bias.shader);

   /* Old-style shadow textureGather returns four compare results.  The
    * comparator is a leading tuple source for gather_c_lz; new-style scalar
    * shadow gathers remain outside the native contract. */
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
                             sizeof(shadow_array_error)) == LCO_ERROR_UNSUPPORTED,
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
      /* V10-10 contract: the hardware gather_lz result for an integer
       * destination is unusable (rgba8i/rgba8ui gathers read black with both
       * dmask:0001 and dmask:1111, and u-l-i-g leaves that result semantics
       * UNRESOLVED), so the native tuple is no longer selected for int/uint.
       * The four-sample software lowering lives in the Vulkan front end
       * (loongvk_shader.c), which rewrites tg4 before selection; the
       * instruction selector therefore only sees already-lowered sample
       * forms and must fail closed on a raw integer tg4 instead of emitting
       * a native GATHER_* tuple.  Before V10-10 this call succeeded with
       * GATHER_LZ_2D == 1, so the assertion fails on the old tree. */
      expect(integer_status == LCO_ERROR_UNSUPPORTED,
             i ? "uint gather requires the front-end sample lowering (V10-10)"
               : "int gather requires the front-end sample lowering (V10-10)");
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
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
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
   nir_store_output(&unsupported_source, gather,
                    nir_imm_int(&unsupported_source, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   program = (struct lco_program) {0};
   memset(error, 0, sizeof(error));
   expect(lco_select_program(unsupported_source.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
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
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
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
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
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
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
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
   expect(out_of_range_status == LCO_ERROR_UNSUPPORTED,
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
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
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
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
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
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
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
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
          "new-style shadow gather remains fail-closed");
   lco_program_finish(&program);
   ralloc_free(new_shadow.shader);
}
