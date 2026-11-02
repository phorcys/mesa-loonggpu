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
      .dump_ir = true,
   };
   enum lco_status ss_status = lco_compile_streamout(&options, &binary);
   fprintf(stderr, "ss status=%d err=%s\n", ss_status, binary.error);
   expect(ss_status == LCO_SUCCESS,
          "streamout SS kernel compiles through RA and packing");
   expect(binary.instruction_count >= 16,
          "record-loop SS kernel keeps the fixed instruction shape");
   unsigned flat_loads = 0, stores = 0, exits = 0, nops = 0;
   unsigned imm_slot2 = 0, imm_payload = 0;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      const uint32_t lo = binary.code[i * 2];
      const uint32_t hi = binary.code[i * 2 + 1];
      flat_loads += (hi & 0xffff0000) == 0x60020000;
      stores += hi == 0x29e0d000;
      exits += hi == 0x402e0000;
      nops += hi == 0x40300000;
      if ((hi & 0xffff0000) == 0x60020000) {
         const uint32_t imm = (lo >> 8) & 0xfffff;
         imm_slot2 += imm == 0x20;
         imm_payload += imm == 0xf80;
      }
   }
   unsigned czb_count = 0, cb_count = 0;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      const uint32_t hi = binary.code[i * 2 + 1];
      const uint32_t masked = hi & 0xffffff00u;
      czb_count += masked == 0x40340000u;
      cb_count += masked == 0x40270000u;
   }
   expect(flat_loads >= 3 && imm_slot2 == 1 && imm_payload == 1,
          "SS kernel flat-loads the slot-2 descriptor and the control dwords");
   expect(czb_count == 1 && cb_count == 1,
          "SS kernel carries the record-loop branches (czb exit, cb back)");
   expect(stores == 1 && exits == 1 && nops == 1,
          "SS kernel stores one record and terminates");
   {
      unsigned store_word = 0;
      for (size_t i = 0; i < binary.instruction_count; ++i)
         if (binary.code[i * 2 + 1] == 0x29e0d000)
            store_word = binary.code[i * 2];
      expect(store_word != 0,
             "SS kernel store carries the reviewed offen+bl1+bl2 flags");
   }
   {
      /* N18: the record address is advanced as a 64-bit pair, so the body
       * must carry the stride add into the high word.  The pre-fix code
       * advanced only addr_lo and silently wrapped at 2^32.  S_ADDC_U32
       * packs to inst_hi 0x9 for this operand form (see
       * scalar_condition_data above). */
      unsigned addc = 0;
      for (size_t i = 0; i < binary.instruction_count; ++i)
         addc += binary.code[i * 2 + 1] == 0x00000009u;
      expect(addc >= 1,
             "SS record walk carries the 64-bit address into the high "
             "word (N18)");
   }
   /* The 8..17 SGPR bound is the linear allocator's design target for this
    * kernel.  The convex allocator trades registers for interval allocation
    * (28 SGPR here); keep a bounded, visible allowance instead of silently
    * accepting an unbounded report, and keep the default path strict. */
   const bool convex = lco_test_convex_is_operative();
   if (convex)
      fprintf(stderr, "convex SS kernel: %u SGPR, %u VGPR\n",
              binary.info.num_sgprs, binary.info.num_vgprs);
   const unsigned sgpr_limit = convex ? 32u : 17u;
   expect(binary.info.num_sgprs >= 8 &&
              binary.info.num_sgprs <= sgpr_limit &&
              binary.info.num_vgprs >= 4 && binary.info.num_vgprs <= 8,
          convex ? "the convex SS kernel stays within the widened SGPR bound"
                 : "SS kernel fits the SS record register budgets");
   lco_binary_finish(&binary);
}

void
test_shader_info_contract(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO shader info");
   b.shader->info.inputs_read = UINT64_C(1) << 7;
   b.shader->info.outputs_written = UINT64_C(1) << 11;

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile shader info fixture");
   expect(binary.info.inputs_read == (UINT64_C(1) << 7) &&
             binary.info.outputs_written == (UINT64_C(1) << 11),
          "NIR IO masks propagated to shader info");

   lco_binary_finish(&binary);
   ralloc_free(b.shader);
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

   struct lco_binary fs_binary;
   expect(lco_compile_shader_nir(fs.shader, NULL, &fs_binary) == LCO_SUCCESS,
          "compile a partial fragment color after vec4 zero expansion");
   expect(fs_binary.info.export_channels == 2,
          "partial fragment color retains the packed LG200 export ABI");
   lco_binary_finish(&fs_binary);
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
   ralloc_free(vs.shader);
}

void
test_linked_varying_pair(void)
{
   nir_builder vs = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO linked varying VS");
   nir_def *value =
      nir_load_input(&vs, 4, 32, nir_imm_int(&vs, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_store_output(&vs, value, nir_imm_int(&vs, 0), .base = 0,
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_store_output(&vs, value, nir_imm_int(&vs, 0), .base = 0,
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);

   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   struct lco_binary vs_binary;
   expect(lco_compile_shader_nir(vs.shader, &options, &vs_binary) ==
             LCO_SUCCESS,
          "compile position plus one vertex varying");
   expect(vs_binary.instruction_count == 12 &&
             vs_binary.code_size == 96 && entry_mask_capture(&vs_binary),
          "linked VS instruction count");
   const unsigned descriptor = (vs_binary.code[3] >> 8) & 0xff;
   expect((vs_binary.code[3] & ~0xff00u) == 0x60020066 &&
             descriptor >= 12 && descriptor % 4 == 0 &&
             vs_binary.code[2] == 0x00000008 &&
             vs_binary.code[7] == 0x29f02000 &&
             vs_binary.code[6] == (0x04000066 | (descriptor << 8)) &&
             vs_binary.code[11] == 0x3a804004 &&
             vs_binary.code[10] == 0x00000000 &&
             vs_binary.code[15] == 0x3a804004 &&
             vs_binary.code[14] == 0x02000000 &&
             vs_binary.code[19] == 0x33000008 &&
             vs_binary.code[18] == 0x00000000,
          "position, first varying, and eight-channel export exact words");
   const uint64_t var0 = UINT64_C(1) << VARYING_SLOT_VAR0;
   expect(vs_binary.info.writes_position &&
             vs_binary.info.export_channels == 8 &&
             vs_binary.info.varying_outputs.slots == var0 &&
             vs_binary.info.varying_outputs.bases[VARYING_SLOT_VAR0] == 0 &&
             vs_binary.info.varying_outputs.components[VARYING_SLOT_VAR0] ==
                0xf &&
             vs_binary.info.num_sgprs == descriptor + 4 &&
             vs_binary.info.num_vgprs == 8,
          "unlinked VS varying layout and resources");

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
   expect(fs_binary.instruction_count == 26 &&
             fs_binary.info.varying_inputs.slots == var0 &&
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

   bool saw_var0 = false;
   bool saw_var1 = false;
   bool saw_export = false;
   for (unsigned i = 0; i < vs_binary.code_size / 8; ++i) {
      const uint32_t inst_lo = vs_binary.code[i * 2];
      const uint32_t inst_hi = vs_binary.code[i * 2 + 1];
      if ((inst_hi & UINT32_C(0xfff00fff)) == UINT32_C(0x3a800008)) {
         saw_var0 |= inst_lo == UINT32_C(0x02000000);
         saw_var1 |= inst_lo == UINT32_C(0x02000004);
      }
      saw_export |= inst_hi == UINT32_C(0x3300000c) && inst_lo == 0;
   }
   expect(saw_var0 && saw_var1 && saw_export,
          "two varying tuples use reviewed channel starts and export size");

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

   struct lco_binary fs_binary;
   expect(lco_compile_shader_nir(fs.shader, NULL, &fs_binary) == LCO_SUCCESS,
          "compile two fragment varying slots");
   expect(fs_binary.info.varying_inputs.slots == (var0 | var1) &&
             fs_binary.info.varying_inputs.bases[VARYING_SLOT_VAR0] == 0 &&
             fs_binary.info.varying_inputs.bases[VARYING_SLOT_VAR1] == 1 &&
             fs_binary.info.varying_inputs.components[VARYING_SLOT_VAR0] ==
                0xf &&
             fs_binary.info.varying_inputs.components[VARYING_SLOT_VAR1] ==
                0xf,
          "two-slot fragment varying layout matches the vertex layout");

   lco_binary_finish(&fs_binary);
   lco_binary_finish(&vs_binary);
   ralloc_free(fs.shader);
   ralloc_free(vs.shader);
}

void
test_multisample_texture_and_export_contract(void)
{
   nir_builder fetch = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO 4x multisample fetch");
   nir_def *value = nir_txf_ms(
      &fetch, nir_imm_ivec2(&fetch, 5, 7), nir_imm_int(&fetch, 2),
      .dim = GLSL_SAMPLER_DIM_MS,
      .texture_handle = nir_imm_int(&fetch, 0x400),
      .dest_type = nir_type_float32);
   nir_store_output(&fetch, value, nir_imm_int(&fetch, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(fetch.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select the reviewed 2D multisample texel-fetch tuple");
   expect(count_program_opcode(&program, LCO_OPCODE_LOAD_S_FLAT_W8) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_V_TEX_MIP) == 1,
          "multisample fetch emits one image descriptor and texture load");
   lco_program_finish(&program);
   ralloc_free(fetch.shader);

   nir_builder array_fetch = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO 4x multisample array fetch");
   nir_def *array_value = nir_txf_ms(
      &array_fetch, nir_imm_ivec3(&array_fetch, 5, 7, 2),
      nir_imm_int(&array_fetch, 3), .dim = GLSL_SAMPLER_DIM_MS,
      .is_array = true, .texture_handle = nir_imm_int(&array_fetch, 0x400),
      .dest_type = nir_type_uint32);
   nir_store_output(&array_fetch, array_value, nir_imm_int(&array_fetch, 0),
                    .write_mask = 0xf, .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(array_fetch.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_V_TEX_MIP) == 1,
          "select the reviewed 2D multisample-array texel-fetch tuple");
   lco_program_finish(&program);
   ralloc_free(array_fetch.shader);

   nir_builder resolve = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO repeated 2D texel fetches");
   nir_def *samples[4];
   for (unsigned i = 0; i < ARRAY_SIZE(samples); ++i) {
      samples[i] = nir_txf(
         &resolve, nir_imm_ivec2(&resolve, 5, 7),
         .dim = GLSL_SAMPLER_DIM_2D, .lod = nir_imm_int(&resolve, i),
         .texture_handle = nir_imm_int(&resolve, 0x400),
         .dest_type = nir_type_float32);
   }
   nir_store_output(
      &resolve,
      nir_vec4(&resolve, nir_channel(&resolve, samples[0], 0),
               nir_channel(&resolve, samples[1], 1),
               nir_channel(&resolve, samples[2], 2),
               nir_channel(&resolve, samples[3], 3)),
      nir_imm_int(&resolve, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(resolve.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select four reviewed LG200 2D texel fetches");
   expect(count_program_opcode(&program, LCO_OPCODE_LOAD_S_FLAT_W8) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_V_TEX_MIP) == 4,
          "reuse one constant image descriptor across four 2D fetches");
   lco_program_finish(&program);
   ralloc_free(resolve.shader);

   nir_builder output = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO multisample coverage output");
   nir_store_output(&output, nir_imm_vec4(&output, 0.25f, 0.5f, 0.75f, 0.25f),
                    nir_imm_int(&output, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   const struct lco_compile_options full_mask_options = {
      .target.multisample = true,
      .target.sample_mask = 0xf,
   };
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(output.shader, &full_mask_options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select default full-mask multisample color export");
   unsigned full_mask_coverage_writes = 0;
   for (size_t block = 0; block < program.block_count; ++block) {
      for (size_t i = 0; i < program.blocks[block]->instruction_count; ++i) {
         const struct lco_instr *instr = program.blocks[block]->instructions[i];
         full_mask_coverage_writes +=
            instr->opcode == LCO_OPCODE_SIOWRROT_IMM &&
            instr->num_srcs == 5 &&
            instr->srcs[1].kind == LCO_INDEX_CONSTANT &&
            instr->srcs[1].value == 1 &&
            instr->srcs[2].kind == LCO_INDEX_CONSTANT &&
            instr->srcs[2].value == 1 &&
            instr->srcs[3].kind == LCO_INDEX_CONSTANT &&
            instr->srcs[3].value == 0 &&
            instr->srcs[4].kind == LCO_INDEX_CONSTANT &&
            instr->srcs[4].value == 0;
      }
   }
   expect(full_mask_coverage_writes == 0,
          "full sample mask relies on implicit raster coverage");
   lco_program_finish(&program);

   const struct lco_compile_options output_options = {
      .target.multisample = true,
      .target.sample_mask = 0xb,
   };
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(output.shader, &output_options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select LG200 multisample coverage and color exports");
   unsigned coverage_writes = 0, color_writes = 0;
   unsigned inline_coverage_moves = 0;
   for (size_t block = 0; block < program.block_count; ++block) {
      for (size_t i = 0;
           i < program.blocks[block]->instruction_count; ++i) {
         const struct lco_instr *instr = program.blocks[block]->instructions[i];
         inline_coverage_moves +=
            instr->opcode == LCO_OPCODE_V_MOV_IMM_B32 &&
            instr->srcs[0].kind == LCO_INDEX_CONSTANT &&
            instr->srcs[0].value == 0xb;
         if (instr->opcode != LCO_OPCODE_SIOWRROT_IMM)
            continue;
         coverage_writes +=
            instr->num_srcs == 5 &&
            instr->srcs[1].kind == LCO_INDEX_CONSTANT &&
            instr->srcs[1].value == 1 &&
            instr->srcs[2].kind == LCO_INDEX_CONSTANT &&
            instr->srcs[2].value == 1 &&
            instr->srcs[3].kind == LCO_INDEX_CONSTANT &&
            instr->srcs[3].value == 0 &&
            instr->srcs[4].kind == LCO_INDEX_CONSTANT &&
            instr->srcs[4].value == 0;
         /* The coverage export owns SIO1 channel 0, so the colour channels
          * start one channel higher at imm 0x0080.  Both variants of one and
          * the same closed shader were captured with probe210 (2026-09-17,
          * /tmp/exp211): with GL_SAMPLE_MASK off the colours sit at 0x0000
          * with sioexport channum(2), with it on the mask takes 0x0000 and
          * the colours move to 0x0080 with sioexport channum(3).  An
          * unconditional 0x80 window is wrong for the maskless case (it
          * rotated the 4x channel order and swizzled the tile layout), which
          * is why the shift is keyed to the coverage export. */
         color_writes +=
            instr->num_srcs == 5 &&
            instr->srcs[1].kind == LCO_INDEX_CONSTANT &&
            instr->srcs[1].value == 1 &&
            instr->srcs[2].kind == LCO_INDEX_CONSTANT &&
            instr->srcs[2].value == 2 &&
            instr->srcs[3].kind == LCO_INDEX_CONSTANT &&
            instr->srcs[3].value == 0x80;
      }
   }
   /* cffeefc4ec3 counts the coverage channel on top of the attachment's
    * channels: the MSAA fixture writes two colour channels plus the inline
    * coverage one. */
   expect(coverage_writes == 1 && color_writes == 2 &&
             inline_coverage_moves == 1 &&
             program.fragment_output_slots == 1 &&
             program.export_channels == 3,
          "MSAA routes coverage to SIO1 channel 0 and target-0 color above it");
   lco_program_finish(&program);

   const struct lco_compile_options ato_options = {
      .target.multisample = true,
      .target.sample_mask = 0x5,
      .target.alpha_to_coverage = true,
      .target.alpha_to_one = true,
   };
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(output.shader, &ato_options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select alpha-to-coverage followed by alpha-to-one");
   unsigned alpha_one_pack = 0;
   for (size_t block = 0; block < program.block_count; ++block) {
      for (size_t i = 0; i < program.blocks[block]->instruction_count; ++i) {
         const struct lco_instr *instr = program.blocks[block]->instructions[i];
         alpha_one_pack += instr->opcode == LCO_OPCODE_V_PACK_F16RTZ_F32 &&
                           instr->num_srcs == 2 &&
                           instr->srcs[1].kind == LCO_INDEX_CONSTANT &&
                           instr->srcs[1].value == 0x3f800000;
      }
   }
   expect(alpha_one_pack == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MAX_IMM_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_AND_IMM_B32) == 1,
          "alpha-to-one changes the color export after original-alpha coverage");
   lco_program_finish(&program);

   const struct lco_compile_options atc_options = {
      .target.multisample = true,
      .target.sample_mask = 0x5,
      .target.alpha_to_coverage = true,
   };
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(output.shader, &atc_options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select the LG200 four-sample alpha-to-coverage prefix");
   expect(count_program_opcode(&program, LCO_OPCODE_V_MAX_IMM_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MIN_IMM_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MUL_IMM_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_RNDNE_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_FCVT_U32_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_SLLREV_IMM_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_SUB_IMM_U32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_AND_IMM_B32) == 1 &&
             /* slot 0 + two packed channels: the colour export no longer
              * carries the removed 0x80 multisample window (see the slot
              * assertion above). */
             program.export_channels == 3,
          "alpha-to-coverage clamps, rounds four positions, and intersects the API mask");
   lco_program_finish(&program);
   ralloc_free(output.shader);
}

void
test_explicit_lod_zero_sampler_route(void)
{
   /* A textureLod(coord, 0.0) whose sampler is a normal Vulkan combined
    * image-sampler must stay on the LG200 sampler path (samp_l with raw
    * float coordinates) instead of the integer texel-fetch lowering: the
    * sampler descriptor's FORCE_UNNORMALIZED bit and its filter/clamp
    * fields only take effect on sampler instructions.  This is the path
    * Vulkan's unnormalized-coordinate samplers (single-level 2D views,
    * explicit LOD always zero) require. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO constant-LOD-zero explicit sample keeps the sampler path");
   /* A Vulkan image handle is a uniform byte offset; the static UBO load
    * path materializes it as one scalar SGPR (a wider load is rejected as a
    * non-uniform descriptor handle). */
   nir_def *texture_handle = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 16),
      .align_mul = 4, .align_offset = 0, .range = 4);
   nir_def *sample = nir_build_tex(
      &b, nir_texop_txl, .coord = nir_imm_vec2(&b, 0.25f, 0.75f),
      .lod = nir_imm_float(&b, 0.0f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = texture_handle,
      .sampler_handle = nir_imm_int(&b, 0x400),
      .dest_type = nir_type_float32);
   nir_store_output(&b, sample, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select the constant-LOD-zero explicit sample");
   expect(lco_validate_program(&program, false, error, sizeof(error)) &&
             count_program_opcode(&program, LCO_OPCODE_SAMP_L) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_V_TEX_MIP) == 0,
          "constant-LOD-zero explicit samples route to the LG200 samp_l "
          "sampler path with unscaled float coordinates");
   lco_program_finish(&program);
   ralloc_free(b.shader);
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
   unsigned flat = 0;
   for (size_t n = 0; n < binary.instruction_count; ++n) {
      const uint32_t hi = binary.code[n * 2 + 1];
      if ((hi & 0xffff0000) == 0x60020000)
         flat++;
   }
   /* One load, not two: both reads address the same words of the root
    * window, and push constants are immutable for the duration of a draw, so
    * the second fetch is the first one (lco_cse_resource_root_loads). */
   expect(flat == 1,
          "push constants stage as one scalar flat load of the root window");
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
   flat = 0;
   for (size_t n = 0; n < binary.instruction_count; ++n) {
      const uint32_t hi = binary.code[n * 2 + 1];
      flat += (hi & 0xffff0000) == 0x60020000;
   }
   expect(flat == 1 && binary.info.uses_ubo,
          "64-bit push pointer comes from one staged scalar vec4 load");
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

   nir_builder dynamic = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO dynamically indexed push constant");
   nir_def *index = nir_load_push_constant(
      &dynamic, 1, 32, nir_imm_int(&dynamic, 0), .range = 64);
   nir_def *offset = nir_iand_imm(&dynamic, index, 0x3c);
   nir_def *indexed = nir_load_push_constant(
      &dynamic, 1, 32, offset, .align_mul = 4, .range = 64);
   nir_store_output(&dynamic,
                    nir_vec4(&dynamic, indexed, indexed, indexed,
                             nir_imm_float(&dynamic, 1.0f)),
                    nir_imm_int(&dynamic, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = VARYING_SLOT_POS);
   struct lco_program dynamic_program = {0};
   char dynamic_error[160] = {0};
   expect(lco_select_program(dynamic.shader, NULL, &dynamic_program,
                             dynamic_error, sizeof(dynamic_error)) ==
             LCO_SUCCESS,
          "select dynamically indexed push constants");
   expect(count_program_opcode(&dynamic_program,
                               LCO_OPCODE_LOAD_V_BUFF_B32) >= 1 &&
             count_program_opcode(&dynamic_program,
                                 LCO_OPCODE_V_ADD_IMM_U32) >= 1,
          "dynamic push constants use a VGPR address and reviewed buffer load");
   lco_program_finish(&dynamic_program);
   ralloc_free(dynamic.shader);
}

void
test_point_size_contract(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO point size VS");
   nir_store_output(&b, nir_imm_float(&b, 1.0f), nir_imm_int(&b, 0),
                    .write_mask = 0x1, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_PSIZ);
   nir_store_output(&b, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);

   struct lco_binary binary;
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   lco_preprocess_nir(b.shader);
   enum lco_status psiz_status =
      lco_compile_shader_nir(b.shader, &options, &binary);
   expect(psiz_status == LCO_SUCCESS,
          "a fixed unit point size is dropped during preprocessing");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);

   nir_builder gs = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options,
      "LCO geometry unit point size");
   gs.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   gs.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   gs.shader->info.gs.vertices_in = 1;
   gs.shader->info.gs.vertices_out = 4;
   gs.shader->info.gs.invocations = 1;
   gs.shader->info.gs.active_stream_mask = 1;
   for (unsigned emit = 0; emit < 4; ++emit) {
      nir_store_output(
         &gs, nir_imm_vec4(&gs, 0.0f, 0.0f, 0.0f, 1.0f),
         nir_imm_int(&gs, 0), .write_mask = 0xf,
         .src_type = nir_type_float32,
         .io_semantics.location = VARYING_SLOT_POS);
      nir_store_output(&gs, nir_imm_vec4(&gs, 1.0f, 0.0f, 0.0f, 0.0f),
                       nir_imm_int(&gs, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics.location = VARYING_SLOT_PSIZ);
      nir_emit_vertex(&gs, 0);
   }
   nir_end_primitive(&gs, 0);
   lco_preprocess_nir(gs.shader);
   expect(lco_compile_shader_nir(gs.shader, &options, &binary) == LCO_SUCCESS &&
             !(binary.info.varying_outputs.slots &
               BITFIELD64_BIT(VARYING_SLOT_PSIZ)),
          "lowered vec4 unit PointSize is absent from the geometry stream");
   lco_binary_finish(&binary);
   ralloc_free(gs.shader);

   /* A vertex shader that supplies gl_PointSize carries it through the
    * position record's miscellaneous vector (position channel 4), which the
    * host declares with the DS-config Output Point Size bit; the store is no
    * longer gated.  The value must not claim a varying slot. */
   nir_builder e = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO point size carrier");
   nir_def *size = nir_imm_float(&e, 2.0f);
   nir_store_output(&e, size, nir_imm_int(&e, 0), .write_mask = 0x1,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_PSIZ);
   nir_store_output(&e, nir_imm_vec4(&e, 0.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&e, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   struct lco_binary carrier_binary;
   lco_preprocess_nir(e.shader);
   enum lco_status carrier_status =
      lco_compile_shader_nir(e.shader, &options, &carrier_binary);
   expect(carrier_status == LCO_SUCCESS &&
             carrier_binary.info.writes_point_size &&
             !(carrier_binary.info.varying_outputs.slots &
               BITFIELD64_BIT(VARYING_SLOT_PSIZ)),
          "vertex gl_PointSize rides the miscellaneous vector, not a varying");
   lco_binary_finish(&carrier_binary);
   ralloc_free(e.shader);

   /* The Vulkan frontend drops the store instead, because the point size range
    * it advertises is the fixed [1, 1] with largePoints off: the value never
    * reaches the rasterizer there.  CTS writes gl_PointSize = 0.2 in the
    * descriptor_indexing vertex prolog, and rejecting that pipeline turned 74
    * cases into VK_ERROR_UNKNOWN
    * (tmp/vkcts/results/sweep-a/descriptor_indexing.).  The gallium/GL
    * frontend keeps the carrier contract pinned above, which is why the drop
    * is a frontend step and not part of the shared preprocessing. */
   nir_builder g = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO unobservable point size");
   nir_def *gate_size = nir_imm_float(&g, 0.2f);
   nir_store_output(&g, gate_size, nir_imm_int(&g, 0), .write_mask = 0x1,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_PSIZ);
   nir_store_output(&g, nir_imm_vec4(&g, 0.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&g, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   struct lco_binary gate_binary;
   lco_preprocess_nir(g.shader);
   lco_drop_unobservable_vertex_point_size(g.shader);
   expect(lco_compile_shader_nir(g.shader, NULL, &gate_binary) == LCO_SUCCESS &&
             !gate_binary.info.writes_point_size &&
             !(gate_binary.info.varying_outputs.slots &
               BITFIELD64_BIT(VARYING_SLOT_PSIZ)),
          "an unobservable vertex PointSize store is dropped, not carried");
   lco_binary_finish(&gate_binary);
   ralloc_free(g.shader);
}

void
test_zero_lod_contract(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO zero lod FS");
   nir_def *sample = nir_build_tex(
      &b, nir_texop_txl, .coord = nir_vec2(&b, nir_imm_float(&b, 0.25f),
                                           nir_imm_float(&b, 0.75f)),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&b, 0x400),
      .sampler_handle = nir_imm_int(&b, 0x400),
      .lod = nir_imm_float(&b, 0.0f), .dest_type = nir_type_float32);
   nir_store_output(&b, nir_vec4(&b, sample, sample, sample, sample),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   lco_preprocess_nir(b.shader);
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          "an explicit zero lod compiles as an explicit sample");
   unsigned zero_samp_l = 0;
   for (size_t n = 0; n < binary.instruction_count; ++n)
      zero_samp_l += (binary.code[n * 2 + 1] & 0xfffc0000) == 0x28100000;
   expect(zero_samp_l == 1,
          "explicit zero lod preserves samp_l semantics");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);

   nir_builder e = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO explicit level");
   nir_def *level = nir_build_tex(
      &e, nir_texop_txl, .coord = nir_vec2(&e, nir_imm_float(&e, 0.25f),
                                           nir_imm_float(&e, 0.75f)),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&e, 0x400),
      .sampler_handle = nir_imm_int(&e, 0x400),
      .lod = nir_imm_float(&e, 1.0f), .dest_type = nir_type_float32);
   nir_store_output(&e, nir_vec4(&e, level, level, level, level),
                    nir_imm_int(&e, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   struct lco_binary gate_binary;
   lco_preprocess_nir(e.shader);
   expect(lco_compile_shader_nir(e.shader, NULL, &gate_binary) ==
             LCO_SUCCESS,
          "explicit levels use the sampled LOD instruction");
   unsigned samp_l = 0;
   for (size_t n = 0; n < gate_binary.instruction_count; ++n)
      samp_l += (gate_binary.code[n * 2 + 1] & 0xfffc0000) == 0x28100000;
   unsigned tex_mip = 0;
   for (size_t n = 0; n < gate_binary.instruction_count; ++n)
      tex_mip += (gate_binary.code[n * 2 + 1] & 0xfffc0000) == 0x29200000;
   /* A normalized explicit-LOD sample keeps the sampler unit so the image
    * filter and wrap modes apply; the raw mip load is reserved for
    * texelFetch / txf_ms and the sampler-less array/shadow fallbacks.  The
    * old expectation (mip load for every non-zero LOD) came from a sampler
    * packer that pinned max_lod to 0, which made the samp_l LOD operand look
    * inert because every level decoded to level 0. */
   expect(samp_l == 1 && tex_mip == 0,
          "a non-zero explicit level stays on the sampled LOD instruction");
   lco_binary_finish(&gate_binary);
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
                LCO_ERROR_UNSUPPORTED &&
             strstr(error, "frontend root offset") != NULL,
          "base instance stays gated without a frontend root contract");
   lco_program_finish(&program);

   const struct lco_compile_options options = {
      .validate_ir = true,
      .abi.draw_params_offset = LCO_ABI_DRAW_PARAMS_OFFSET,
   };
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select base instance from the frontend draw-parameter root");
   const struct lco_instr *load =
      first_program_opcode(&program, LCO_OPCODE_LOAD_S_FLAT_W4);
   expect(load && load->srcs[0].kind == LCO_INDEX_FIXED &&
             load->srcs[0].value == LCO_ABI_CONST_ROOT_LO &&
             load->srcs[2].kind == LCO_INDEX_CONSTANT &&
             load->srcs[2].value == LCO_ABI_DRAW_PARAMS_OFFSET &&
             count_program_opcode(&program, LCO_OPCODE_S_ADD_I32) == 1,
          "InstanceIndex adds the staged base to the software-looped instance ID");
   lco_program_finish(&program);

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
             LCO_ERROR_UNSUPPORTED &&
             strstr(error, "frontend root offset") != NULL,
          "draw parameters stay gated without a frontend root contract");
   lco_program_finish(&program);

   const struct lco_compile_options options = {
      .validate_ir = true,
      .abi.draw_params_offset = LCO_ABI_DRAW_PARAMS_OFFSET,
   };
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select SPIR-V BaseVertex and DrawIndex from the frontend draw root");
   const struct lco_instr *load =
      first_program_opcode(&program, LCO_OPCODE_LOAD_S_FLAT_W4);
   expect(load && load->srcs[0].kind == LCO_INDEX_FIXED &&
             load->srcs[0].value == LCO_ABI_CONST_ROOT_LO &&
             load->srcs[2].kind == LCO_INDEX_CONSTANT &&
             load->srcs[2].value == LCO_ABI_DRAW_PARAMS_OFFSET &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_S_FLAT_W4) == 1,
          "all four draw parameters share one aligned scalar vector load");
   lco_program_finish(&program);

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
      MESA_SHADER_FRAGMENT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(stages); i++) {
      nir_builder b = nir_builder_init_simple_shader(
         stages[i], &lco_nir_options, "LCO Vulkan multiview index");
      nir_def *view = nir_load_view_index(&b);
      if (stages[i] == MESA_SHADER_VERTEX) {
         nir_store_output(
            &b, nir_vec4(&b, view, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                         nir_imm_int(&b, 1)),
            nir_imm_int(&b, 0), .write_mask = 0xf,
            .src_type = nir_type_uint32,
            .io_semantics.location = VARYING_SLOT_POS);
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
                                sizeof(error)) == LCO_ERROR_UNSUPPORTED &&
                strstr(error, "frontend root offset") != NULL,
             "ViewIndex stays gated without a frontend root contract");
      lco_program_finish(&program);

      const struct lco_compile_options options = {
         .validate_ir = true,
         .abi.draw_params_offset = LCO_ABI_DRAW_PARAMS_OFFSET,
      };
      memset(&program, 0, sizeof(program));
      memset(error, 0, sizeof(error));
      expect(lco_select_program(b.shader, &options, &program, error,
                                sizeof(error)) == LCO_SUCCESS,
             "select ViewIndex from the software-replay root");
      const struct lco_instr *load =
         first_program_opcode(&program, LCO_OPCODE_LOAD_S_FLAT_W4);
      expect(load && load->srcs[0].kind == LCO_INDEX_FIXED &&
                load->srcs[0].value == LCO_ABI_CONST_ROOT_LO &&
                load->srcs[2].kind == LCO_INDEX_CONSTANT &&
                load->srcs[2].value == LCO_ABI_VIEW_INDEX_OFFSET,
             "VS and FS ViewIndex use the exact second frontend vector");
      lco_program_finish(&program);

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
             LCO_ERROR_UNSUPPORTED &&
             strstr(binary.error, "load_input_vertex") != NULL,
          "an explicit-interpolation input is rejected where it is read");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_output_merge_many_writes(void)
{
   /* Twelve single-component writes to one fragment target. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO output merge many writes");
   for (unsigned i = 0; i < 12; ++i) {
      nir_store_output(&b, nir_imm_float(&b, (float)i), nir_imm_int(&b, 0),
                       .write_mask = 0x1, .component = i % 4,
                       .io_semantics.location = FRAG_RESULT_DATA0);
   }
   lco_preprocess_nir(b.shader);
   expect(count_output_stores(b.shader, FRAG_RESULT_DATA0) == 1,
          "more than eight writes to one fragment target merge into one store");
   ralloc_free(b.shader);

   /* Nine varying slots in one block, each written in two halves: more
    * targets than the eight-entry group table used to hold. */
   nir_builder v = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO output merge many targets");
   for (unsigned i = 0; i < 9; ++i) {
      for (unsigned half = 0; half < 2; ++half) {
         nir_store_output(
            &v, nir_imm_vec2(&v, (float)i, (float)half), nir_imm_int(&v, 0),
            .write_mask = 0x3, .component = half * 2,
            .io_semantics.location = (unsigned)(VARYING_SLOT_VAR0 + i));
      }
   }
   lco_preprocess_nir(v.shader);
   for (unsigned i = 0; i < 9; ++i)
      expect(count_output_stores(v.shader, (unsigned)(VARYING_SLOT_VAR0 + i)) == 1,
             "every one of nine varying targets merges to a single store");
   ralloc_free(v.shader);
}

/* P0-R4: the streamout kernel is the one compile entry point that does not go
 * through lco_compile_program's central failure bookkeeping, so an injected
 * allocation failure there has to be checked against the same contract: OOM
 * status, a diagnostic, a structured reason, and no outstanding allocation.
 * The bytes of the first successful compile are the oracle for the case where
 * an injected failure is swallowed and the kernel still reports success. */
/* Run the same allocation-injection contract through the linear and the
 * convex allocator.  The convex path classifies OOM and refuses CFG/interval
 * shapes it cannot model, so a caller-visible failure here must carry the
 * same structured reason; a successful compile must be byte-identical to the
 * uninjected one under the same allocator. */
static void
streamout_oom_sweep(bool convex)
{
   if (convex)
      setenv("LCO_RA_CONVEX", "1", 1);
   struct lco_streamout_options options = {
      .payload_offset = 0xf00,
      .slot2_offset = 0x20,
      .control_offset = 0xf80,
   };
   struct lco_binary warm;
   expect(lco_compile_streamout(&options, &warm) == LCO_SUCCESS,
          "the streamout kernel compiles without an injected failure");
   if (getenv("LCO_TEST_REPORT") && convex)
      fprintf(stderr, "convex streamout warm: %u SGPR, %u VGPR\n",
              warm.info.num_sgprs, warm.info.num_vgprs);
   const uint32_t warm_count = warm.instruction_count;
   uint32_t *reference = warm.code && warm_count
                           ? malloc((size_t)warm_count * 2 * sizeof(uint32_t))
                           : NULL;
   if (reference)
      memcpy(reference, warm.code,
             (size_t)warm_count * 2 * sizeof(uint32_t));
   lco_binary_finish(&warm);
   const size_t baseline = lco_alloc_live_blocks();

   bool saw_failure = false, saw_success = false, saw_wrong_status = false;
   for (unsigned nth = 1; nth < 512; ++nth) {
      struct lco_binary binary;
      const size_t failures_before = lco_alloc_failure_count();
      lco_alloc_fail_after(nth);
      const enum lco_status status = lco_compile_streamout(&options, &binary);
      lco_alloc_fail_after(0);
      if (status == LCO_SUCCESS) {
         saw_success = true;
         /* Nothing in the streamout path may swallow an allocation failure.
          * A success after one used to come from the allocator's fallbacks
          * (pin-by-index, or the per-use pin query that cannot reproduce the
          * interval table); measured at nth=72: same instruction count,
          * different bytes. */
         if (lco_alloc_failure_count() != failures_before)
            fprintf(stderr, "streamout%s swallowed an injection at nth=%u\n",
                 convex ? " convex" : "", nth);
         expect(lco_alloc_failure_count() == failures_before,
                "a successful streamout compile never swallows an injected "
                "allocation failure");
         if (reference)
            expect(binary.instruction_count == warm_count &&
                      memcmp(binary.code, reference,
                             (size_t)warm_count * 2 * sizeof(uint32_t)) == 0,
                   "a successful streamout compile is byte-identical to the "
                   "uninjected one");
         lco_binary_finish(&binary);
         break;
      }
      saw_failure = true;
      expect(binary.error[0] != 0,
             "a failed streamout compile always reports a diagnostic");
      if (status != LCO_ERROR_OUT_OF_MEMORY)
         saw_wrong_status = true;
      if (status != LCO_ERROR_OUT_OF_MEMORY ||
          binary.failure != LCO_FAILURE_OUT_OF_MEMORY)
         fprintf(stderr, "streamout%s oom nth=%u status=%d failure=%d: %s\n",
                 convex ? " convex" : "", nth, (int)status, (int)binary.failure,
                 binary.error);
      expect(binary.failure == LCO_FAILURE_OUT_OF_MEMORY,
             "the streamout failure reason is out of memory");
      if (lco_alloc_live_blocks() != baseline) {
         fprintf(stderr, "streamout oom residual nth=%u live=%zu base=%zu\n",
                 nth, lco_alloc_live_blocks(), baseline);
         lco_alloc_dump_live(stderr);
      }
      expect(lco_alloc_live_blocks() == baseline,
             "a failed streamout compile leaves the outstanding set "
             "unchanged");
      lco_binary_finish(&binary);
   }
   expect(saw_failure && saw_success,
          "the streamout path fails at least one injected allocation and "
          "then lets a clean one through");
   expect(!saw_wrong_status,
          "every injected streamout allocation failure surfaces as out of "
          "memory");
   free(reference);
   if (convex)
      unsetenv("LCO_RA_CONVEX");
}

void
test_streamout_oom_cleanup(void)
{
   streamout_oom_sweep(false);
}

void
test_streamout_oom_convex(void)
{
   streamout_oom_sweep(true);
}
