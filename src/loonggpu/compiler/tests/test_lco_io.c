/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* io: tests split out of test_lco.c (F-CLN-11). */

#include "lco_alloc.h"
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
#include "compiler/nir/nir_xfb_info.h"
#include "util/ralloc.h"

#include <stdio.h>
#include <stdlib.h>
#include "lco_test_util.h"
#include "lco_test_shared.h"

void
test_streamout_compile(void)
{
   struct lco_binary binary;
   struct lco_streamout_options options = {
      .payload_offset = 0xf00,
      .slot2_offset = 0x20,
      .control_offset = 0xf80,
      .dump_ir = false,
   };
   unsetenv("LCO_DAG_SCHEDULE");
   lco_codegen_fingerprint_relatch();
   const uint32_t default_key = lco_codegen_fingerprint();
   enum lco_status ss_status = lco_compile_streamout(&options, &binary);
   if (ss_status != LCO_SUCCESS)
      fprintf(stderr, "%s\n", binary.error);
   expect(ss_status == LCO_SUCCESS,
          "streamout SS kernel compiles through RA and packing");
   setenv("LCO_DAG_SCHEDULE", "0", 1);
   struct lco_binary unscheduled = {0};
   expect(lco_compile_streamout(&options, &unscheduled) == LCO_SUCCESS &&
          lco_codegen_fingerprint() != default_key,
          "a new streamout compile publishes its scheduling policy in the cache key");
   const uint32_t unscheduled_key = lco_codegen_fingerprint();
   struct lco_flag_scope request;
   expect(lco_flag_scope_begin(&request), "capture the streamout request");
   unsetenv("LCO_DAG_SCHEDULE");
   struct lco_binary nested = {0};
   expect(lco_compile_streamout(&options, &nested) == LCO_SUCCESS &&
             nested.code_size == unscheduled.code_size &&
             !memcmp(nested.code, unscheduled.code, unscheduled.code_size) &&
             lco_codegen_fingerprint() == unscheduled_key,
          "streamout uses its caller's scheduling policy in a nested compile");
   lco_flag_scope_end(&request);
   lco_binary_finish(&nested);
   lco_binary_finish(&unscheduled);
   lco_binary_finish(&binary);
}

void
test_partial_output_export(void)
{
   nir_builder fs = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO partial color output");
   nir_store_output(&fs, nir_imm_vec2(&fs, 0.25f, 0.5f),
                    nir_imm_int(&fs, 0), .write_mask = 0x3,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(fs.shader);
   const uint32_t color[] = {0x38003400, 0};
   expect_stage_output(fs.shader, color, ARRAY_SIZE(color));
   ralloc_free(fs.shader);

   nir_builder vs = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO partial COL0 output");
   nir_store_output(&vs, nir_imm_vec4(&vs, -1.0f, -1.0f, 0.0f, 1.0f),
                    nir_imm_int(&vs, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_store_output(&vs, nir_imm_vec2(&vs, 0.25f, 0.5f),
                    nir_imm_int(&vs, 0), .write_mask = 0x3,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_COL0);

   struct lco_binary vs_binary;
   expect(lco_compile_shader_nir(vs.shader, NULL, &vs_binary) == LCO_SUCCESS,
          "compile a partial vertex COL0 after vec4 zero expansion");
   expect(vs_binary.info.export_channels == 8 &&
             vs_binary.info.varying_outputs.slots ==
                BITFIELD64_BIT(VARYING_SLOT_COL0) &&
             vs_binary.info.varying_outputs.components[VARYING_SLOT_COL0] ==
                0xf,
          "partial COL0 reserves one complete LG200 varying window");
   lco_binary_finish(&vs_binary);
   const uint32_t record[] = {
      0xbf800000, 0xbf800000, 0, 0x3f800000,
      0x3e800000, 0x3f000000, 0, 0,
   };
   expect_stage_output(vs.shader, record, ARRAY_SIZE(record));
   ralloc_free(vs.shader);
}

void
test_linked_varying_pair(void)
{
   nir_builder vs = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO linked varying VS");
   nir_def *zero = nir_imm_int(&vs, 0);
   nir_def *id = nir_load_vertex_id(&vs);
   nir_def *position = nir_imm_vec4(&vs, -1.0f, 0.25f, 0.0f, 1.0f);
   nir_def *varying = nir_vec4(&vs, nir_imm_float(&vs, 0.5f), id,
                               nir_imm_float(&vs, -0.5f), nir_imm_float(&vs, 1.0f));
   nir_store_output(&vs, position, zero, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_store_output(&vs, varying, zero, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);

   struct lco_program program = {0};
   char error[160] = {0};
   struct lco_binary vs_binary = {0};
   expect(lco_select_program(vs.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS, error);
   expect(lco_compile_program(&program, NULL, &vs_binary) == LCO_SUCCESS,
          vs_binary.error);
   /* The second varying channel passes through the incoming vertex ID bits. */
   const uint32_t ids[] = {0, 37};
   for (unsigned i = 0; i < ARRAY_SIZE(ids); ++i) {
      const uint32_t channels[] = {0xbf800000, 0x3e800000, 0, 0x3f800000,
                                   0x3f000000, ids[i], 0xbf000000, 0x3f800000};
      expect_sio_channels(&program, &vs_binary, ids[i], channels, ARRAY_SIZE(channels));
   }
   lco_program_finish(&program);
   const uint64_t var0 = UINT64_C(1) << VARYING_SLOT_VAR0;
   expect(vs_binary.info.writes_position &&
             vs_binary.info.export_channels == 8 &&
             vs_binary.info.varying_outputs.slots == var0 &&
             vs_binary.info.varying_outputs.bases[VARYING_SLOT_VAR0] == 0 &&
             vs_binary.info.varying_outputs.components[VARYING_SLOT_VAR0] ==
                0xf,
          "VS publishes the four components of its first varying");

   nir_builder fs = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO linked varying FS");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &fs, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &fs, 4, 32, barycentric, nir_imm_int(&fs, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_VAR0);
   nir_store_output(&fs, input, nir_imm_int(&fs, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary fs_binary;
   expect(lco_compile_shader_nir(fs.shader, NULL, &fs_binary) == LCO_SUCCESS,
          "compile matching fragment varying");
   expect(fs_binary.info.varying_inputs.slots == var0 &&
             fs_binary.info.varying_inputs.bases[VARYING_SLOT_VAR0] == 0 &&
             fs_binary.info.varying_inputs.components[VARYING_SLOT_VAR0] ==
                0xf,
          "unlinked FS varying layout");
   expect((fs_binary.info.varying_inputs.slots &
           ~vs_binary.info.varying_outputs.slots) == 0 &&
             fs_binary.info.varying_inputs.bases[VARYING_SLOT_VAR0] ==
                vs_binary.info.varying_outputs.bases[VARYING_SLOT_VAR0] &&
             (fs_binary.info.varying_inputs.components[VARYING_SLOT_VAR0] &
              ~vs_binary.info.varying_outputs
                 .components[VARYING_SLOT_VAR0]) == 0,
          "VS outputs satisfy the FS semantic/base/component contract");

   dump_binary("test_linked_varying_pair.fs_binary", &fs_binary);
   lco_binary_finish(&fs_binary);
   dump_binary("test_linked_varying_pair.vs_binary", &vs_binary);
   lco_binary_finish(&vs_binary);
   ralloc_free(fs.shader);
   ralloc_free(vs.shader);
}

void
test_linked_point_coordinate_varying_pair(void)
{
   nir_builder vs = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO generated point coordinate varying VS");
   nir_def *value = nir_imm_vec4(&vs, 0.0f, 0.0f, 0.0f, 1.0f);
   nir_store_output(&vs, value, nir_imm_int(&vs, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_store_output(&vs, value, nir_imm_int(&vs, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);

   nir_builder fs = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO generated point coordinate varying FS");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &fs, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *point = nir_load_interpolated_input(
      &fs, 2, 32, barycentric, nir_imm_int(&fs, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_PNTC);
   nir_def *varying = nir_load_interpolated_input(
      &fs, 4, 32, barycentric, nir_imm_int(&fs, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_VAR0);
   nir_store_output(
      &fs,
      nir_vec4(&fs, nir_channel(&fs, point, 0), nir_channel(&fs, point, 1),
               nir_channel(&fs, varying, 0),
               nir_channel(&fs, varying, 1)),
      nir_imm_int(&fs, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);

   const uint64_t var0 = BITFIELD64_BIT(VARYING_SLOT_VAR0);
   const uint64_t point_coord = BITFIELD64_BIT(VARYING_SLOT_PNTC);
   const struct lco_compile_options options = {
      .validate_ir = true,
      .frontend.varying_masks.smooth = var0 | point_coord,
   };
   struct lco_binary vs_binary, fs_binary;
   expect(lco_compile_shader_nir(vs.shader, &options, &vs_binary) ==
                LCO_SUCCESS &&
             lco_compile_shader_nir(fs.shader, &options, &fs_binary) ==
                LCO_SUCCESS,
          "compile PointCoord with a linked ordinary varying");
   expect(vs_binary.info.varying_outputs.slots == var0 &&
             vs_binary.info.varying_outputs.components[VARYING_SLOT_PNTC] ==
                0 &&
             vs_binary.info.varying_outputs.bases[VARYING_SLOT_VAR0] == 1 &&
             vs_binary.info.varying_outputs.components[VARYING_SLOT_VAR0] ==
                0xf &&
             vs_binary.info.export_channels == 12 &&
             fs_binary.info.varying_inputs.slots == (point_coord | var0) &&
             fs_binary.info.varying_inputs.bases[VARYING_SLOT_PNTC] == 0 &&
             fs_binary.info.varying_inputs.components[VARYING_SLOT_PNTC] ==
                0x3 &&
             fs_binary.info.varying_inputs.bases[VARYING_SLOT_VAR0] == 1 &&
             fs_binary.info.varying_inputs.components[VARYING_SLOT_VAR0] ==
                0xf,
          "generated PointCoord reserves channels without becoming a VS output");

   lco_binary_finish(&fs_binary);
   lco_binary_finish(&vs_binary);
   ralloc_free(fs.shader);
   ralloc_free(vs.shader);
}

void
test_legacy_texture_varying_pair(void)
{
   nir_builder vs = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO legacy texture VS");
   nir_def *value =
      nir_load_input(&vs, 4, 32, nir_imm_int(&vs, 0), .base = 1,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_TEX0);
   nir_store_output(&vs, value, nir_imm_int(&vs, 0), .base = 1,
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_TEX0);
   nir_store_output(&vs, nir_imm_vec4(&vs, 0.0, 0.0, 0.0, 1.0),
                    nir_imm_int(&vs, 0), .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);

   nir_builder fs = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO legacy texture FS");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &fs, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &fs, 4, 32, barycentric, nir_imm_int(&fs, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_TEX0);
   nir_store_output(&fs, input, nir_imm_int(&fs, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   struct lco_binary vs_binary, fs_binary;
   expect(lco_compile_shader_nir(vs.shader, &options, &vs_binary) ==
             LCO_SUCCESS &&
             lco_compile_shader_nir(fs.shader, &options, &fs_binary) ==
             LCO_SUCCESS,
          "compile matching legacy TEX0 VS/FS varyings");
   expect(vs_binary.info.varying_outputs.bases[VARYING_SLOT_TEX0] == 0 &&
             fs_binary.info.varying_inputs.bases[VARYING_SLOT_TEX0] == 0,
          "legacy TEX0 alone uses smooth base 0");
   lco_binary_finish(&vs_binary);
   lco_binary_finish(&fs_binary);
   ralloc_free(vs.shader);
   ralloc_free(fs.shader);
}

void
test_aliased_vertex_varying_gate(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO second varying gate");
   nir_def *value = nir_imm_vec4(&b, 0.0, 0.0, 0.0, 1.0);
   nir_store_output(&b, value, nir_imm_int(&b, 0), .base = 0,
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);
   nir_store_output(&b, value, nir_imm_int(&b, 0), .base = 0,
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_COL0);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "COL0 and VAR0 pack sequentially instead of aliasing");
   expect(binary.info.varying_outputs.slots ==
                ((UINT64_C(1) << VARYING_SLOT_COL0) |
                 (UINT64_C(1) << VARYING_SLOT_VAR0)) &&
             binary.info.varying_outputs.bases[VARYING_SLOT_COL0] == 0 &&
             binary.info.varying_outputs.bases[VARYING_SLOT_VAR0] == 1 &&
             binary.info.varying_outputs.components[VARYING_SLOT_COL0] ==
                0xf &&
             binary.info.varying_outputs.components[VARYING_SLOT_VAR0] ==
                0xf,
          "COL0 and VAR0 use dense smooth bases 0 and 1");

   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_multiple_varying_pair(void)
{
   const uint64_t var0 = UINT64_C(1) << VARYING_SLOT_VAR0;
   const uint64_t var1 = UINT64_C(1) << VARYING_SLOT_VAR1;
   nir_builder vs = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO multiple varying VS");
   nir_def *value = nir_imm_vec4(&vs, 0.0, 0.25, 0.5, 1.0);
   nir_store_output(&vs, value, nir_imm_int(&vs, 0), .base = 0,
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_store_output(&vs, value, nir_imm_int(&vs, 0), .base = 0,
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);
   nir_store_output(&vs, nir_channels(&vs, value, 0x7),
                    nir_imm_int(&vs, 0), .base = 0, .write_mask = 0x7,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR1);

   struct lco_binary vs_binary;
   expect(lco_compile_shader_nir(vs.shader, NULL, &vs_binary) == LCO_SUCCESS,
          "compile two vertex varying slots");
   expect(vs_binary.info.writes_position &&
             vs_binary.info.export_channels == 12 &&
             vs_binary.info.varying_outputs.slots == (var0 | var1) &&
             vs_binary.info.varying_outputs.bases[VARYING_SLOT_VAR0] == 0 &&
             vs_binary.info.varying_outputs.bases[VARYING_SLOT_VAR1] == 1 &&
             vs_binary.info.varying_outputs.components[VARYING_SLOT_VAR0] ==
                0xf &&
             vs_binary.info.varying_outputs.components[VARYING_SLOT_VAR1] ==
                0xf,
          "two-slot vertex varying layout is explicit");

   nir_builder fs = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO multiple varying FS");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &fs, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input0 = nir_load_interpolated_input(
      &fs, 4, 32, barycentric, nir_imm_int(&fs, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_VAR0);
   nir_def *input1 = nir_load_interpolated_input(
      &fs, 3, 32, barycentric, nir_imm_int(&fs, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_VAR1);
   nir_def *padded1 =
      nir_vec4(&fs, nir_channel(&fs, input1, 0), nir_channel(&fs, input1, 1),
               nir_channel(&fs, input1, 2), nir_imm_float(&fs, 0.0));
   nir_store_output(&fs, nir_fadd(&fs, input0, padded1), nir_imm_int(&fs, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   unsetenv("LCO_DEBUG");
   unsetenv("LCO_DUMP");
   unsetenv("LOONG_DUMP_COORDS");
   nir_shader *input = nir_shader_clone(NULL, fs.shader);
   struct lco_binary fs_binary;
   expect(lco_compile_shader_nir(input, NULL, &fs_binary) == LCO_SUCCESS,
          "compile two fragment varying slots");
   expect(fs_binary.info.varying_inputs.slots == (var0 | var1) &&
             fs_binary.info.varying_inputs.bases[VARYING_SLOT_VAR0] == 0 &&
             fs_binary.info.varying_inputs.bases[VARYING_SLOT_VAR1] == 1 &&
             fs_binary.info.varying_inputs.components[VARYING_SLOT_VAR0] ==
                0xf &&
             fs_binary.info.varying_inputs.components[VARYING_SLOT_VAR1] ==
                0xf,
          "two-slot fragment varying layout matches the vertex layout");

   ralloc_free(input);
   const uint32_t color_key = lco_codegen_fingerprint();
   setenv("LCO_DUMP", "spill", 1);
   struct lco_flag_scope request;
   expect(lco_flag_scope_begin(&request), "capture the logging-only request");
   setenv("LCO_DUMP", "coords", 1);
   input = nir_shader_clone(NULL, fs.shader);
   struct lco_binary logged = {0};
   expect(lco_compile_shader_nir(input, NULL, &logged) == LCO_SUCCESS &&
             logged.code_size == fs_binary.code_size &&
             !memcmp(logged.code, fs_binary.code, fs_binary.code_size) &&
             lco_codegen_fingerprint() == color_key,
          "logging preserves the requested color shader and its cache identity");
   lco_flag_scope_end(&request);
   lco_binary_finish(&logged);
   ralloc_free(input);

   input = nir_shader_clone(NULL, fs.shader);
   struct lco_binary coords = {0};
   expect(lco_compile_shader_nir(input, NULL, &coords) == LCO_SUCCESS &&
             (coords.code_size != fs_binary.code_size ||
              memcmp(coords.code, fs_binary.code, fs_binary.code_size)) &&
             lco_codegen_fingerprint() != color_key,
          "instrumenting the varying windows changes the fragment shader and key");
   ralloc_free(input);
   const uint32_t coords_key = lco_codegen_fingerprint();
   unsetenv("LCO_DUMP");
   setenv("LCO_DEBUG", "LOONG_DUMP_COORDS;LCO_DUMP_SPILL", 1);
   struct lco_binary alias = {0};
   expect(lco_compile_shader_nir(fs.shader, NULL, &alias) == LCO_SUCCESS &&
             alias.code_size == coords.code_size &&
             !memcmp(alias.code, coords.code, coords.code_size) &&
             lco_codegen_fingerprint() == coords_key,
          "both selectors reproduce the instrumented shader and cache identity");
   lco_binary_finish(&alias);
   lco_binary_finish(&coords);
   lco_binary_finish(&fs_binary);
   lco_binary_finish(&vs_binary);
   ralloc_free(fs.shader);
   ralloc_free(vs.shader);
}

void
test_push_constant_contract(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO push constant VS");
   nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *y = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_store_output(&b, nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                                 nir_imm_float(&b, 1.0f)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);

   struct lco_binary binary;
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          "compile push-constant fed vertex position");
   expect(binary.info.uses_ubo,
          "push-constant loads mark uniform data usage");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);

   nir_builder pointer = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO 64-bit push-constant pointer VS");
   nir_def *address =
      nir_load_push_constant(&pointer, 1, 64, nir_imm_int(&pointer, 0));
   nir_def *address_lo = nir_unpack_64_2x32_split_x(&pointer, address);
   nir_def *address_hi = nir_unpack_64_2x32_split_y(&pointer, address);
   nir_store_output(&pointer,
                    nir_vec4(&pointer, address_lo, address_hi,
                             nir_imm_float(&pointer, 0.0f),
                             nir_imm_float(&pointer, 1.0f)),
                    nir_imm_int(&pointer, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = VARYING_SLOT_POS);
   expect(lco_compile_shader_nir(pointer.shader, &options, &binary) ==
             LCO_SUCCESS,
          "compile a 64-bit PhysicalStorageBuffer pointer from push constants");
   lco_binary_finish(&binary);
   ralloc_free(pointer.shader);

   nir_builder tail = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO push constant tail");
   nir_def *last = nir_load_push_constant(
      &tail, 1, 32,
      nir_imm_int(&tail, LCO_ABI_PUSH_CONSTANT_MAX - sizeof(uint32_t)));
   nir_store_output(&tail,
                    nir_vec4(&tail, last, last, last,
                             nir_imm_float(&tail, 1.0f)),
                    nir_imm_int(&tail, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = VARYING_SLOT_POS);
   expect(lco_compile_shader_nir(tail.shader, NULL, &binary) == LCO_SUCCESS,
          "compile the final dword of the 256-byte push-constant window");
   lco_binary_finish(&binary);
   ralloc_free(tail.shader);

   nir_builder outside = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO push constant byte 256");
   nir_def *past_end = nir_load_push_constant(
      &outside, 1, 32, nir_imm_int(&outside, LCO_ABI_PUSH_CONSTANT_MAX),
      .range = LCO_ABI_PUSH_CONSTANT_MAX + sizeof(uint32_t));
   nir_store_output(&outside,
                    nir_vec4(&outside, past_end, past_end, past_end,
                             nir_imm_float(&outside, 1.0f)),
                    nir_imm_int(&outside, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = VARYING_SLOT_POS);
   struct lco_binary outside_binary = {0};
   expect(lco_compile_shader_nir(outside.shader, NULL, &outside_binary) ==
             LCO_ERROR_UNSUPPORTED,
          "reject a push-constant load beginning at byte 256");
   lco_binary_finish(&outside_binary);
   ralloc_free(outside.shader);

   nir_builder e = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO push constant range gate");
   nir_def *wide = nir_load_push_constant(
      &e, 4, 32,
      nir_imm_int(&e, LCO_ABI_PUSH_CONSTANT_MAX - sizeof(uint32_t)));
   nir_store_output(&e, nir_vec4(&e, wide, wide, wide, wide),
                    nir_imm_int(&e, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   struct lco_binary range_binary;
   expect(lco_compile_shader_nir(e.shader, NULL, &range_binary) ==
             LCO_ERROR_UNSUPPORTED,
          "push-constant ranges outside the 256-byte window are gated");
   lco_binary_finish(&range_binary);
   ralloc_free(e.shader);


}

void
test_instance_id_contract(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO instance ID shader");
   nir_def *instance = nir_load_instance_id(&b);
   nir_def *id = nir_load_vertex_id(&b);
   nir_store_output(
      &b, nir_vec4(&b, instance, id, nir_imm_int(&b, 0),
                   nir_imm_int(&b, 1)),
      nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_POS);

   struct lco_binary binary;
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          "compile hardware instance ID sourced from the fixed initial VGPR");
   expect(binary.info.writes_position,
          "instanced shader still exports its position");
   expect(binary.info.uses_instance_id,
          "shader metadata records the instance-ID ABI dependency");

   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_base_instance_contract(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO base instance shader");
   nir_def *base = nir_load_base_instance(&b);
   nir_def *instance = nir_load_instance_id(&b);
   nir_def *index = nir_iadd(&b, instance, base);
   nir_store_output(
      &b, nir_vec4(&b, index, base, nir_imm_int(&b, 0), nir_imm_int(&b, 1)),
      nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_POS);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
                LCO_ERROR_UNSUPPORTED,
          "base instance stays gated without a frontend root contract");
   lco_program_finish(&program);

   const struct lco_compile_options options = {
      .validate_ir = true,
      .abi.draw_params_offset = LCO_ABI_DRAW_PARAMS_OFFSET,
   };
   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          "compile the frontend-staged base instance path");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_shader_draw_parameters_contract(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO Vulkan 1.1 shader draw parameters");
   nir_def *base_vertex = nir_load_first_vertex(&b);
   nir_def *draw_id = nir_load_draw_id(&b);
   nir_store_output(
      &b, nir_vec4(&b, base_vertex, draw_id, nir_imm_int(&b, 0),
                   nir_imm_int(&b, 1)),
      nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_POS);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_ERROR_UNSUPPORTED,
          "draw parameters stay gated without a frontend root contract");
   lco_program_finish(&program);

   const struct lco_compile_options options = {
      .validate_ir = true,
      .abi.draw_params_offset = LCO_ABI_DRAW_PARAMS_OFFSET,
   };
   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          "compile Vulkan 1.1 BaseVertex and DrawIndex system values");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_view_index_contract(void)
{
   const mesa_shader_stage stages[] = {
      MESA_SHADER_VERTEX,
      MESA_SHADER_GEOMETRY,
      MESA_SHADER_FRAGMENT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(stages); i++) {
      nir_builder b = nir_builder_init_simple_shader(
         stages[i], &lco_nir_options, "LCO Vulkan multiview index");
      nir_def *view = nir_load_view_index(&b);
      if (stages[i] != MESA_SHADER_FRAGMENT) {
         nir_store_output(
            &b, nir_vec4(&b, view, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                         nir_imm_int(&b, 1)),
            nir_imm_int(&b, 0), .write_mask = 0xf,
            .src_type = nir_type_uint32,
            .io_semantics.location = VARYING_SLOT_POS);
         if (stages[i] == MESA_SHADER_GEOMETRY) {
            b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
            b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
            b.shader->info.gs.vertices_in = b.shader->info.gs.vertices_out = 1;
            b.shader->info.gs.invocations = 1;
            nir_emit_vertex(&b, 0);
            nir_end_primitive(&b, 0);
         }
      } else {
         nir_store_output(
            &b, nir_vec4(&b, view, view, view, nir_imm_int(&b, 1)),
            nir_imm_int(&b, 0), .write_mask = 0xf,
            .src_type = nir_type_uint32,
            .io_semantics.location = FRAG_RESULT_COLOR);
      }

      struct lco_program program = {0};
      char error[160] = {0};
      expect(lco_select_program(b.shader, NULL, &program, error,
                                sizeof(error)) == LCO_ERROR_UNSUPPORTED,
             "ViewIndex stays gated without a frontend root contract");
      lco_program_finish(&program);

      const struct lco_compile_options options = {
         .validate_ir = true,
         .abi.draw_params_offset = LCO_ABI_DRAW_PARAMS_OFFSET,
      };
      struct lco_binary binary;
      expect(lco_compile_shader_nir(b.shader, &options, &binary) ==
                LCO_SUCCESS,
             "compile the Vulkan multiview index system value");
      lco_binary_finish(&binary);
      ralloc_free(b.shader);
   }
}

/* An explicit-interpolation fragment input (SPIR-V ExplicitInterpAMD, GLSL
 * interpolateAtVertexAMD) has no physical path in this backend: the varying
 * scans classify INTERP_MODE_EXPLICIT nowhere, so the slot never gets a base,
 * and nir_lower_io turns the access into load_input_vertex, which the selector
 * does not implement.  Pin the order of those two facts: the compile fails
 * with a clean unsupported status naming the intrinsic, so a shader that
 * reaches the unallocated slot cannot read it silently. */
void
test_explicit_interp_input_is_rejected(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO explicit interp input");
   nir_variable *in = nir_variable_create(b.shader, nir_var_shader_in,
                                          glsl_float_type(), "in_explicit");
   in->data.location = VARYING_SLOT_VAR0;
   /* The SPIR-V ExplicitInterpAMD decoration (vtn_variables.c). */
   in->data.interpolation = INTERP_MODE_EXPLICIT;
   nir_deref_instr *deref = nir_build_deref_var(&b, in);

   nir_intrinsic_instr *interp = nir_intrinsic_instr_create(
      b.shader, nir_intrinsic_interp_deref_at_vertex);
   interp->num_components = 1;
   nir_def_init(&interp->instr, &interp->def, 1, 32);
   interp->src[0] = nir_src_for_ssa(&deref->def);
   interp->src[1] = nir_src_for_ssa(nir_imm_int(&b, 0));
   nir_builder_instr_insert(&b, &interp->instr);
   nir_def *value = &interp->def;

   nir_store_output(&b, nir_vec4(&b, value, value, value, value),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(b.shader);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) ==
             LCO_ERROR_UNSUPPORTED,
          "an explicit-interpolation input is rejected where it is read");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

/* Compare every successful attempt with a clean compile under the same
 * allocator. An optional allocation can fail before a required one is reached. */
void
test_streamout_oom_cleanup(void)
{
   const struct lco_streamout_options options = {
      .payload_offset = 0xf00,
      .slot2_offset = 0x20,
      .control_offset = 0xf80,
   };
   lco_alloc_accounting(true);
   const size_t entry = lco_alloc_live_blocks();
   struct lco_binary reference;
   expect(lco_compile_streamout(&options, &reference) == LCO_SUCCESS &&
             reference.code_size && reference.code,
          "compile the reference streamout kernel");
   const size_t baseline = lco_alloc_live_blocks();
   const size_t serial = lco_alloc_serial();
   unsigned refused = 0, recovered = 0;
   for (unsigned nth = 1; ; ++nth) {
      struct lco_binary binary;
      const size_t before = lco_alloc_failure_count();
      lco_alloc_fail_after(nth);
      const enum lco_status status = lco_compile_streamout(&options, &binary);
      lco_alloc_fail_after(0);
      const bool injected = lco_alloc_failure_count() != before;
      if (status == LCO_SUCCESS) {
         recovered += injected;
         expect(binary.code && binary.code_size == reference.code_size &&
                   !memcmp(binary.code, reference.code, reference.code_size) &&
                   binary.info.num_sgprs == reference.info.num_sgprs &&
                   binary.info.num_vgprs == reference.info.num_vgprs &&
                   binary.failure == LCO_FAILURE_NONE,
                "successful streamout recovery preserves code and launch resources");
      } else {
         ++refused;
         expect(injected && status == LCO_ERROR_OUT_OF_MEMORY &&
                   binary.failure == LCO_FAILURE_OUT_OF_MEMORY && binary.error[0],
                "report the injected streamout allocation failure");
      }
      lco_binary_finish(&binary);
      if (lco_alloc_live_blocks() != baseline) {
         fprintf(stderr, "streamout residual at allocation %u\n", nth);
         lco_alloc_dump_since(serial, stderr);
      }
      expect(lco_alloc_live_blocks() == baseline, "release each streamout attempt");
      if (!injected)
         break;
   }
   if (getenv("LCO_TEST_REPORT"))
      fprintf(stderr, "streamout: %u OOM, %u recovered\n", refused, recovered);
   expect(refused, "exercise required streamout allocations");
   lco_binary_finish(&reference);
   expect(lco_alloc_live_blocks() == entry, "release the reference kernel");
   lco_alloc_accounting(false);
}
