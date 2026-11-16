/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Vertex-stage selection tests. */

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
test_vertex_edge_flag_export(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO vertex edge flag export");
   nir_def *value = nir_imm_vec4(&b, -1.0f, -1.0f, 0.0f, 1.0f);
   nir_store_output(&b, nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 0.0f),
                    nir_imm_int(&b, 0), .base = 1, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_EDGE);
   nir_store_output(&b, value, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_store_output(&b, value, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile LG200 edge flag as a special vertex output");
   expect(binary.info.writes_position && binary.info.writes_edge_flag &&
             binary.info.export_channels == 12 &&
             binary.info.varying_outputs.slots ==
                (UINT64_C(1) << VARYING_SLOT_VAR0),
          "edge flag export metadata distinguishes special and varying data");

   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_vertex_clip_distance_export(void)
{
   nir_builder one = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO one-plane clip-distance export");
   nir_def *position = nir_imm_vec4(&one, -1.0f, -1.0f, 0.0f, 1.0f);
   nir_store_output(&one, position, nir_imm_int(&one, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_store_output(&one, nir_imm_vec4(&one, 1.0f, 0.0f, 0.0f, 0.0f),
                    nir_imm_int(&one, 0), .write_mask = 0x1,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_CLIP_DIST0);
   one.shader->info.clip_distance_array_size = 1;

   struct lco_binary one_binary;
   expect(lco_compile_shader_nir(one.shader, NULL, &one_binary) ==
             LCO_SUCCESS,
          "compile one LG200 hardware clip distance");
   expect(one_binary.info.clip_distance_count == 1 &&
             one_binary.info.export_channels == 8 &&
             one_binary.info.varying_outputs.slots == 0,
          "one clip distance shares the eight-channel position payload");
   lco_binary_finish(&one_binary);
   ralloc_free(one.shader);

   nir_builder eight = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO eight-plane clip-distance export");
   position = nir_imm_vec4(&eight, -1.0f, -1.0f, 0.0f, 1.0f);
   nir_store_output(&eight, position, nir_imm_int(&eight, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_store_output(&eight,
                    nir_imm_vec4(&eight, 1.0f, 2.0f, 3.0f, 4.0f),
                    nir_imm_int(&eight, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_CLIP_DIST0);
   nir_store_output(&eight,
                    nir_imm_vec4(&eight, 5.0f, 6.0f, 7.0f, 8.0f),
                    nir_imm_int(&eight, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_CLIP_DIST1);
   eight.shader->info.clip_distance_array_size = 8;

   struct lco_binary eight_binary;
   expect(lco_compile_shader_nir(eight.shader, NULL, &eight_binary) ==
             LCO_SUCCESS,
          "compile eight LG200 hardware clip distances");
   expect(eight_binary.info.clip_distance_count == 8 &&
             eight_binary.info.export_channels == 16 &&
             eight_binary.info.varying_outputs.slots == 0,
          "eight clip distances occupy LG200 position channels 8-15");
   lco_binary_finish(&eight_binary);
   ralloc_free(eight.shader);

   nir_builder linked_vs = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO linked clip-distance export");
   position = nir_imm_vec4(&linked_vs, -1.0f, -1.0f, 0.0f, 1.0f);
   nir_store_output(&linked_vs, position, nir_imm_int(&linked_vs, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_store_output(&linked_vs,
                    nir_imm_vec4(&linked_vs, 1.0f, 2.0f, 3.0f, 4.0f),
                    nir_imm_int(&linked_vs, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_CLIP_DIST0);
   nir_store_output(&linked_vs,
                    nir_imm_vec4(&linked_vs, 5.0f, 6.0f, 7.0f, 8.0f),
                    nir_imm_int(&linked_vs, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_CLIP_DIST1);
   nir_store_output(&linked_vs,
                    nir_imm_vec4(&linked_vs, 9.0f, 10.0f, 11.0f, 12.0f),
                    nir_imm_int(&linked_vs, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);
   linked_vs.shader->info.clip_distance_array_size = 8;
   const uint64_t linked_slots =
      BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST0) |
      BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST1) |
      BITFIELD64_BIT(VARYING_SLOT_VAR0);
   const struct lco_compile_options linked_options = {
      .validate_ir = true,
      .frontend.use_linked_varying_masks = true,
      .frontend.varying_masks.smooth = linked_slots,
   };
   struct lco_binary linked_vs_binary;
   expect(lco_compile_shader_nir(linked_vs.shader, &linked_options,
                                 &linked_vs_binary) == LCO_SUCCESS,
          "compile FS-visible LG200 clip distances with a third varying");
   expect(linked_vs_binary.info.export_channels == 32 &&
             linked_vs_binary.info.varying_outputs.slots == linked_slots &&
             linked_vs_binary.info.varying_outputs
                   .bases[VARYING_SLOT_CLIP_DIST0] == 0 &&
             linked_vs_binary.info.varying_outputs
                   .bases[VARYING_SLOT_CLIP_DIST1] == 1 &&
             linked_vs_binary.info.varying_outputs.bases[VARYING_SLOT_VAR0] ==
                2,
          "three linked attributes pad the LG200 coefficient region to sixteen channels");
   lco_binary_finish(&linked_vs_binary);
   ralloc_free(linked_vs.shader);

   nir_builder linked_fs = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO linked clip-distance input");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &linked_fs, 32, .interp_mode = INTERP_MODE_NONE);
   nir_def *clip_input = nir_load_interpolated_input(
      &linked_fs, 4, 32, barycentric, nir_imm_int(&linked_fs, 0),
      .base = 0, .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_CLIP_DIST0);
   nir_store_output(&linked_fs, clip_input, nir_imm_int(&linked_fs, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   linked_fs.shader->info.clip_distance_array_size = 8;
   struct lco_binary linked_fs_binary;
   expect(lco_compile_shader_nir(linked_fs.shader, &linked_options,
                                 &linked_fs_binary) == LCO_SUCCESS,
          "compile smooth LG200 fragment clip-distance input");
   lco_binary_finish(&linked_fs_binary);
   ralloc_free(linked_fs.shader);
}

void
test_vertex_attribute_table_bounds(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "vertex attribute table bounds");
   nir_def *input = nir_load_input(
      &b, 4, 32, nir_imm_int(&b, 0), .base = 1, .dest_type = nir_type_float32,
      .io_semantics = {.location = VERT_ATTRIB_GENERIC1, .num_slots = 1});
   nir_store_output(&b, input, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32, .io_semantics.location = VARYING_SLOT_POS);

   const uint8_t components[] = {4, 2};
   const uint32_t divisors[] = {0, 1};
   const uint8_t formats[] = {0, 0};
   const struct lco_frontend_key tables[] = {
      {.vertex_components = components}, {.vertex_instance_divisors = divisors},
      {.vertex_packed_formats = formats}, {0},
   };
   for (unsigned table = 0; table < ARRAY_SIZE(tables); ++table) {
      struct lco_compile_options options = {.frontend = tables[table]};
      const bool supplied = options.frontend.vertex_components ||
         options.frontend.vertex_instance_divisors || options.frontend.vertex_packed_formats;
      for (unsigned count = 0; count <= ARRAY_SIZE(components); ++count) {
         options.frontend.vertex_attribute_count = count;
         struct lco_program program = {0};
         char error[192] = {0};
         enum lco_status status = lco_select_program(b.shader, &options, &program,
                                                      error, sizeof(error));
         if (supplied && count <= 1)
            expect(status == LCO_ERROR_INVALID_ARGUMENT && strstr(error, "vertex input slot 1"),
                   "reject slot 1 when the supplied table ends before it");
         else
            expect(status == LCO_SUCCESS, error);
         lco_program_finish(&program);
      }
   }
   ralloc_free(b.shader);
}
