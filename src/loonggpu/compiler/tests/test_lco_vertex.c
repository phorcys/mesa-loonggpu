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
test_vertex_input_and_position_export(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO vertex input export");
   nir_def *position =
      nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_POS);
   nir_store_output(&b, position, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);

   struct lco_binary binary;
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          "compile hardware-biased vertex input to position export");
   expect(binary.instruction_count == 10 && binary.code_size == 80 &&
             entry_mask_capture(&binary),
          "vertex input/export instruction count");
   const unsigned descriptor = (binary.code[3] >> 8) & 0xff;
   expect((binary.code[3] & ~0xff00u) == 0x60020066 &&
             descriptor >= 12 && descriptor % 4 == 0 &&
             binary.code[2] == 0x00000008 &&
             binary.code[7] == 0x29f02000 &&
             binary.code[6] == (0x04000066 | (descriptor << 8)) &&
             binary.code[11] == 0x3a804004 && binary.code[10] == 0 &&
             binary.code[15] == 0x33000004 && binary.code[14] == 0,
          "vertex descriptor, fetch, write, and export words");
   expect(binary.info.uses_vertex_inputs &&
             binary.info.export_channels == 4 &&
             binary.info.num_sgprs == descriptor + 4 &&
             binary.info.num_vgprs == 8,
          "vertex ABI metadata and fixed arguments");

   dump_binary("test_vertex_input_and_position_export.binary", &binary);
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_vertex_input_location_and_zero_index(void)
{
   const uint8_t components[] = {2, 4};

   /* Gallium: base picks the slot.  Both inputs deliberately carry the
    * same location, so a location-keyed table cannot satisfy this case. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO Gallium vertex ordinals and constant fetch index");
   nir_def *position = nir_load_input(
      &b, 2, 32, nir_imm_int(&b, 0), .base = 0, .component = 0,
      .dest_type = nir_type_float32,
      .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *color = nir_load_input(
      &b, 4, 32, nir_imm_int(&b, 0), .base = 1, .component = 0,
      .dest_type = nir_type_float32,
      .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_store_output(
      &b, nir_vec4(&b, nir_channel(&b, position, 0),
                   nir_channel(&b, position, 1), nir_imm_float(&b, 0.0f),
                   nir_imm_float(&b, 1.0f)),
      nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_POS);
   nir_store_output(&b, color, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);

   const struct lco_compile_options options = {
      .validate_ir = true,
      .frontend.vertex_components = components,
      .frontend.vertex_fetch_zero_mask = BITFIELD_BIT(1),
   };
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select two Gallium vertex ordinals with a constant instance fetch");
   expect_vertex_descriptor_slots(
      &program,
      "Gallium vertex descriptor slots follow the driver input ordinal",
      "Gallium prebased attributes fetch element zero through a VGPR index");
   dump_program("test_vertex_input_location_and_zero_index.gallium", &program);
   lco_program_finish(&program);
   ralloc_free(b.shader);

   /* Vulkan: nir_lower_io leaves base 0, so the location ordinal picks the
    * slot (the driver indexes the attribute table by location). */
   nir_builder vk = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO Vulkan vertex locations and constant fetch index");
   nir_def *vk_position = nir_load_input(
      &vk, 2, 32, nir_imm_int(&vk, 0), .base = 0, .component = 0,
      .dest_type = nir_type_float32,
      .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *vk_color = nir_load_input(
      &vk, 4, 32, nir_imm_int(&vk, 0), .base = 0, .component = 0,
      .dest_type = nir_type_float32,
      .io_semantics.location = VERT_ATTRIB_GENERIC1);
   nir_store_output(
      &vk, nir_vec4(&vk, nir_channel(&vk, vk_position, 0),
                    nir_channel(&vk, vk_position, 1),
                    nir_imm_float(&vk, 0.0f), nir_imm_float(&vk, 1.0f)),
      nir_imm_int(&vk, 0), .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_POS);
   nir_store_output(&vk, vk_color, nir_imm_int(&vk, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);

   const struct lco_compile_options vk_options = {
      .validate_ir = true,
      .frontend.vertex_components = components,
      .frontend.vertex_fetch_zero_mask = BITFIELD_BIT(1),
      .frontend.vertex_input_ordinal_is_location = true,
   };
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(vk.shader, &vk_options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select two Vulkan vertex locations with a constant instance fetch");
   expect_vertex_descriptor_slots(
      &program,
      "Vulkan vertex descriptor slots follow the attribute location",
      "Vulkan prebased attributes fetch element zero through a VGPR index");
   dump_program("test_vertex_input_location_and_zero_index.vulkan", &program);
   lco_program_finish(&program);
   ralloc_free(vk.shader);
}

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
   bool saw_normalize = false, saw_position = false, saw_edge = false;
   bool saw_varying = false;
   bool saw_export = false;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      const uint32_t lo = binary.code[i * 2];
      const uint32_t hi = binary.code[i * 2 + 1];
      const uint32_t source_agnostic = hi & UINT32_C(0xfff00fff);
      saw_normalize |= (hi & UINT32_C(0xffffc000)) ==
                          UINT32_C(0x10048000) &&
                       (lo & UINT32_C(0x0000ff00)) == UINT32_C(0x0000a000);
      saw_position |= source_agnostic == UINT32_C(0x3a800008) && lo == 0;
      saw_edge |= source_agnostic == UINT32_C(0x39800008) && lo == 4;
      saw_varying |= source_agnostic == UINT32_C(0x3a800004) &&
                     lo == UINT32_C(0x04000000);
      saw_export |= hi == UINT32_C(0x3300000c) && lo == 0;
   }
   expect(saw_normalize && saw_position && saw_edge && saw_varying &&
             saw_export,
          "edge flag normalizes its token, expands position, and shifts varyings");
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
   bool one_position = false, one_clip = false, one_export = false;
   for (size_t i = 0; i < one_binary.instruction_count; ++i) {
      const uint32_t lo = one_binary.code[i * 2];
      const uint32_t hi = one_binary.code[i * 2 + 1];
      const uint32_t source_agnostic = hi & UINT32_C(0xfff00fff);
      one_position |= source_agnostic == UINT32_C(0x3a800008) && lo == 0;
      one_clip |= source_agnostic == UINT32_C(0x3a800008) && lo == 4;
      one_export |= hi == UINT32_C(0x33000008) && lo == 0;
   }
   expect(one_position && one_clip && one_export &&
             one_binary.info.clip_distance_count == 1 &&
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
   bool eight_position = false, clip_lo = false, clip_hi = false;
   bool eight_export = false;
   for (size_t i = 0; i < eight_binary.instruction_count; ++i) {
      const uint32_t lo = eight_binary.code[i * 2];
      const uint32_t hi = eight_binary.code[i * 2 + 1];
      const uint32_t source_agnostic = hi & UINT32_C(0xfff00fff);
      eight_position |= source_agnostic == UINT32_C(0x3a800010) && lo == 0;
      clip_lo |= source_agnostic == UINT32_C(0x3a800010) && lo == 8;
      clip_hi |= source_agnostic == UINT32_C(0x3a800010) && lo == 12;
      eight_export |= hi == UINT32_C(0x33000010) && lo == 0;
   }
   expect(eight_position && clip_lo && clip_hi && eight_export &&
             eight_binary.info.clip_distance_count == 8 &&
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
   bool linked_clip0 = false, linked_clip1 = false;
   bool linked_var0 = false, linked_export = false;
   for (size_t i = 0; i < linked_vs_binary.instruction_count; ++i) {
      const uint32_t lo = linked_vs_binary.code[i * 2];
      const uint32_t hi = linked_vs_binary.code[i * 2 + 1];
      const uint32_t source_agnostic = hi & UINT32_C(0xfff00fff);
      linked_clip0 |= source_agnostic == UINT32_C(0x3a800010) &&
                      lo == UINT32_C(0x08000000);
      linked_clip1 |= source_agnostic == UINT32_C(0x3a800010) &&
                      lo == UINT32_C(0x08000004);
      linked_var0 |= source_agnostic == UINT32_C(0x3a800010) &&
                     lo == UINT32_C(0x08000008);
      linked_export |= hi == UINT32_C(0x33000020) && lo == 0;
   }
   expect(linked_clip0 && linked_clip1 && linked_var0 && linked_export &&
             linked_vs_binary.info.export_channels == 32 &&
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
   unsigned interp1 = 0, interp2 = 0, interp_mov = 0;
   for (size_t i = 0; i < linked_fs_binary.instruction_count; ++i) {
      const uint32_t hi = linked_fs_binary.code[i * 2 + 1];
      interp1 += hi == UINT32_C(0x10154009);
      interp2 += hi == UINT32_C(0x10158009);
      interp_mov += hi == UINT32_C(0x1018c008);
   }
   expect(interp1 == 4 && interp2 == 4 && interp_mov == 0,
          "clip-distance inputs use perspective interpolation instead of flat moves");
   lco_binary_finish(&linked_fs_binary);
   ralloc_free(linked_fs.shader);
}

void
test_vertex_id_contract(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO vertex ID shader");
   nir_def *id = nir_load_vertex_id(&b);
   nir_store_output(&b, nir_vec4(&b, id, id, id, id), nir_imm_int(&b, 0),
                    .write_mask = 0xf, .src_type = nir_type_uint32,
                    .io_semantics.location = VARYING_SLOT_POS);

   struct lco_binary binary;
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          "compile hardware-biased vertex ID");
   expect(binary.info.writes_position && binary.info.num_vgprs >= 5,
          "vertex ID is sourced from the fixed initial VGPR");

   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}
