/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Integer selection tests. */

#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_compile.h"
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
test_integer_alu_selection(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "integer ALU selection");
   b.shader->info.workgroup_size[0] = b.shader->info.workgroup_size[1] =
      b.shader->info.workgroup_size[2] = 1;
   nir_def *buffer = nir_imm_int(&b, 0);
   nir_def *a = nir_load_ssbo(&b, 1, 32, buffer, nir_imm_int(&b, 32), .align_mul = 4);
   nir_def *c = nir_load_ssbo(&b, 1, 32, buffer, nir_imm_int(&b, 36), .align_mul = 4);
   nir_def *outputs[] = {
      nir_uadd_sat(&b, a, c), nir_usub_sat(&b, a, c),
      nir_uabs_usub(&b, a, c), nir_uabs_isub(&b, a, c),
      nir_imul_32x16(&b, a, c), nir_umul_32x16(&b, a, c),
      nir_isign(&b, a),
   };
   for (unsigned i = 0; i < ARRAY_SIZE(outputs); ++i)
      nir_store_ssbo(&b, outputs[i], buffer, nir_imm_int(&b, 4 * i),
                     .write_mask = 1, .align_mul = 4);

   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   struct lco_binary binary = {0};
   char error[160] = {0};
   const bool selected = lco_select_program(b.shader, NULL, &program, error,
                                            sizeof(error)) == LCO_SUCCESS;
   expect(selected, error);
   if (selected && lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS) {
      unsigned absdiffs = 0, medians = 0;
      for (size_t i = 0; i < binary.instruction_count; ++i) {
         struct lg200_instruction insn = {binary.code[2 * i], binary.code[2 * i + 1]};
         absdiffs += lg200_validate_encoding(LG200_OPCODE_V_ABSDIFF_U32, &insn);
         medians += lg200_validate_encoding(LG200_OPCODE_V_MED3_I32, &insn);
      }
      expect(absdiffs == 2 && medians == 1, "select native absdiff and sign");
      const uint32_t cases[][2] = {
         {0, 0}, {1, 2}, {UINT32_MAX, 1}, {0x80000000, 0x7fffffff},
         {0x7fffffff, 0x80000000}, {3, 0xabcd8001},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
         uint32_t x = cases[i][0], y = cases[i][1];
         int64_t sx = (int32_t)x, sy = (int32_t)y;
         const uint64_t sum = (uint64_t)x + y;
         const uint32_t expected[] = {
            sum > UINT32_MAX ? UINT32_MAX : sum, x < y ? 0 : x - y,
            x < y ? y - x : x - y, sx < sy ? sy - sx : sx - sy,
            x * (uint32_t)(int16_t)y, x * (uint16_t)y,
            (sx > 0) - (sx < 0),
         };
         struct lco_eval state;
         lco_eval_init(&state, 0);
         state.memory[8] = x;
         state.memory[9] = y;
         expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
         for (unsigned j = 0; j < ARRAY_SIZE(expected); ++j)
            expect(state.memory[j] == expected[j], "integer ALU boundary result");
      }
   } else if (selected) {
      expect(false, binary.error);
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_narrow_integer_shifts(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "narrow shifts with a 32-bit count");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *value = nir_u2u16(&b, nir_load_push_constant(&b, 1, 32, zero, .range = 8));
   nir_def *count = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 8);
   nir_def *result = nir_vec4(&b,
      nir_u2u32(&b, nir_ishl(&b, value, count)),
      nir_i2i32(&b, nir_ishr(&b, value, count)),
      nir_u2u32(&b, nir_ushr(&b, value, count)), zero);
   nir_store_output(&b, result, zero, .write_mask = 0xf, .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_DATA0);

   const struct lco_compile_options options = {
      .validate_ir = true,
      .pipeline.fragment_output_count = 1,
      .pipeline.fragment_export_formats = {LCO_FRAGMENT_EXPORT_UINT32},
      .pipeline.fragment_export_channels = {4},
   };
   struct lco_binary binary = {0};
   const bool preprocessed = lco_preprocess_vulkan_nir(b.shader, false);
   expect(preprocessed, "preprocess Vulkan narrow shifts");
   if (preprocessed)
      expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
             "compile Vulkan narrow shifts with a dynamic count");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_narrow_boolean_to_integer(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "packed narrow boolean conversions");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *value = nir_load_push_constant(&b, 1, 32, zero, .range = 4);
   nir_def *predicate = nir_ine_imm(&b, value, 0);
   nir_def *byte = nir_b2i8(&b, predicate);
   nir_def *half = nir_b2i16(&b, nir_b2b32(&b, predicate));
   nir_def *packed = nir_pack_32_2x16(&b, nir_vec2(&b, nir_u2u16(&b, byte), half));
   nir_store_output(&b, packed, zero, .write_mask = 1, .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_DATA0);

   const struct lco_compile_options options = {
      .validate_ir = true,
      .pipeline.fragment_output_count = 1,
      .pipeline.fragment_export_formats = {LCO_FRAGMENT_EXPORT_UINT32},
      .pipeline.fragment_export_channels = {1},
   };
   struct lco_binary binary = {0};
   if (lco_preprocess_vulkan_nir(b.shader, false))
      expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
             binary.error);
   else
      expect(false, "preprocess narrow boolean conversions");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_repeated_integer_additions(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "repeated integer additions");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *base = nir_load_push_constant(&b, 1, 32, zero, .range = 8);
   nir_def *term = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 8);
   nir_def *sum = base;
   for (unsigned i = 0; i < 10000; ++i)
      sum = (i & 1) ? nir_iadd(&b, sum, term) : nir_iadd(&b, term, sum);
   nir_store_output(&b, sum, zero, .write_mask = 1, .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_DATA0);

   const struct lco_compile_options options = {
      .validate_ir = true,
      .pipeline.fragment_output_count = 1,
      .pipeline.fragment_export_formats = {LCO_FRAGMENT_EXPORT_UINT32},
      .pipeline.fragment_export_channels = {1},
   };
   struct lco_binary binary = {0};
   expect(lco_preprocess_vulkan_nir(b.shader, false), "preprocess repeated additions");
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          binary.error);
   expect(binary.instruction_count < 64, "collapse a chain of repeated integer additions");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_integer_texel_fetch_targets(void)
{
   nir_builder invalid_buffer = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "invalid integer buffer texel fetch");
   nir_tex_instr *invalid_fetch =
      nir_tex_instr_create(invalid_buffer.shader, 3);
   invalid_fetch->op = nir_texop_txf;
   invalid_fetch->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   invalid_fetch->coord_components = 1;
   invalid_fetch->dest_type = nir_type_uint32;
   invalid_fetch->src[0] = nir_tex_src_for_ssa(
      nir_tex_src_coord, nir_imm_int(&invalid_buffer, 3));
   invalid_fetch->src[1] = nir_tex_src_for_ssa(
      nir_tex_src_lod, nir_imm_int(&invalid_buffer, 1));
   invalid_fetch->src[2] = nir_tex_src_for_ssa(
      nir_tex_src_texture_handle, nir_imm_int(&invalid_buffer, 0x400));
   nir_def_init(&invalid_fetch->instr, &invalid_fetch->def, 4, 32);
   nir_builder_instr_insert(&invalid_buffer, &invalid_fetch->instr);
   nir_store_output(&invalid_buffer, &invalid_fetch->def,
                    nir_imm_int(&invalid_buffer, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(invalid_buffer.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
          "reject a nonzero buffer texel-fetch LOD");
   lco_program_finish(&program);
   ralloc_free(invalid_buffer.shader);
}

void
test_integer_fragment_exports(void)
{
   static const struct {
      enum lco_fragment_export_format format;
      nir_alu_type src_type;
      unsigned channels;
      const char *name;
   } cases[] = {
      {LCO_FRAGMENT_EXPORT_UINT8, nir_type_uint32, 1, "unsigned 8-bit fragment export"},
      {LCO_FRAGMENT_EXPORT_SINT8, nir_type_int32, 1, "signed 8-bit fragment export"},
      {LCO_FRAGMENT_EXPORT_UINT16, nir_type_uint32, 2, "unsigned 16-bit fragment export"},
      {LCO_FRAGMENT_EXPORT_SINT16, nir_type_int32, 2, "signed 16-bit fragment export"},
      {LCO_FRAGMENT_EXPORT_RGB10A2, nir_type_float32, 2,
       "native RGB10A2 fragment export"},
      {LCO_FRAGMENT_EXPORT_UINT32, nir_type_uint32, 4,
       "unsigned 32-bit fragment export"},
      {LCO_FRAGMENT_EXPORT_SINT32, nir_type_int32, 4,
       "signed 32-bit fragment export"},
      {LCO_FRAGMENT_EXPORT_RGB10A2_UINT, nir_type_uint32, 1, "unsigned RGB10A2 fragment export"},
   };

   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &lco_nir_options, "%s", cases[c].name);
      nir_store_output(&b, nir_imm_ivec4(&b, 1, 2, 3, 4),
                       nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = cases[c].src_type,
                       .io_semantics.location = FRAG_RESULT_DATA0);
      const struct lco_compile_options options = {
         .pipeline.fragment_output_count = 1,
         .pipeline.fragment_export_formats = {cases[c].format},
         .pipeline.fragment_export_channels = {cases[c].channels},
      };
      struct lco_binary binary = {0};
      expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
             cases[c].name);
      expect(binary.info.export_channels == cases[c].channels,
             "launch declares the channels required by the attachment");
      lco_binary_finish(&binary);
      ralloc_free(b.shader);
   }

   nir_builder invalid = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "invalid integer attachment output type");
   nir_store_output(&invalid, nir_imm_vec4(&invalid, 1.0, 2.0, 3.0, 4.0),
                    nir_imm_int(&invalid, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   const struct lco_compile_options invalid_options = {
      .pipeline.fragment_output_count = 1,
      .pipeline.fragment_export_formats = {LCO_FRAGMENT_EXPORT_UINT8},
      .pipeline.fragment_export_channels = {1},
   };
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(invalid.shader, &invalid_options, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
          "reject float output for an unsigned integer attachment");
   lco_program_finish(&program);
   ralloc_free(invalid.shader);
}
