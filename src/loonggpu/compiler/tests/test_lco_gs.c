/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

/* Geometry-shader selection tests, moved out of test_lco.c (F-CLN-11). */

#include "instruction_selection/lco_gs_plan.h"
#include "instruction_selection/lco_instruction_selection.h"

#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_compiler.h"
#include "lco_compile.h"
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
test_gs_compact_indirect_input(void)
{
   for (unsigned prepare = 0; prepare < 2; ++prepare) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_GEOMETRY, &lco_nir_options, "compact indirect GS input");
      b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
      b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
      b.shader->info.gs.vertices_in = 3;
      b.shader->info.gs.vertices_out = 1;
      b.shader->info.gs.invocations = 1;
      b.shader->info.gs.active_stream_mask = 1;
      const struct glsl_type *distances = glsl_array_type(glsl_float_type(), 8, 0);
      nir_variable *input = nir_variable_create(
         b.shader, nir_var_shader_in, glsl_array_type(distances, 3, 0),
         "gl_ClipDistance");
      input->data.location = VARYING_SLOT_CLIP_DIST0;
      input->data.compact = true;
      nir_def *index = nir_load_uniform(&b, 1, 32, nir_imm_int(&b, 0), .range = 1);
      nir_deref_instr *vertex = nir_build_deref_array_imm(
         &b, nir_build_deref_var(&b, input), 2);
      nir_def *distance = nir_load_deref(&b, nir_build_deref_array(&b, vertex, index));
      nir_store_output(&b, nir_vec4(&b, distance, distance, distance,
                                    nir_imm_float(&b, 1.0f)),
                       nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics.location = VARYING_SLOT_POS);
      nir_emit_vertex(&b, 0);
      if (prepare)
         lco_driver_prepare_io(b.shader);
      else
         lco_preprocess_nir(b.shader);

      unsigned channels = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
            if (load->intrinsic != nir_intrinsic_load_per_vertex_input)
               continue;
            const unsigned slot = nir_intrinsic_io_semantics(load).location;
            expect(slot == VARYING_SLOT_CLIP_DIST0 || slot == VARYING_SLOT_CLIP_DIST1,
                   "compact input elements stay within their two vec4 slots");
            expect(nir_src_is_const(load->src[1]) &&
                      nir_src_as_uint(load->src[1]) == 0,
                   "compact input accesses have no remaining indirect slot offset");
            const unsigned channel = 4 * (slot - VARYING_SLOT_CLIP_DIST0) +
                                     nir_intrinsic_component(load);
            if (channel < 8)
               channels |= BITFIELD_BIT(channel);
         }
      }
      expect(channels == 0xff, "dynamic indexing can select all eight packed distances");
      ralloc_free(b.shader);
   }
}

/* Check the record bounds independently of the instruction selectors. */
void
test_gs_ring_window_covers_reads(void)
{
   for (unsigned payload = 0; payload <= 8; ++payload) {
      const unsigned position_channels =
         lco_vertex_position_channels(payload, false);
      for (unsigned varyings = 0; varyings <= 6; ++varyings) {
         const unsigned window =
            lco_geometry_ring_channels(position_channels, varyings);
         /* Every generic varying occupies four channels after the position
          * block, so the last one ends at position_channels + varyings * 4. */
         expect(window >= position_channels + varyings * 4,
                "the ring window covers the last generic varying");
         /* The historical "two spare groups" floor and the twelve-channel floor
          * still hold: the helper only ever widens. */
         expect(window >= (varyings + 2) * 4 && window >= 12,
                "the ring window keeps the spare-group and twelve-channel floors");
      }
   }

   const uint64_t distance_slots = VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1;
   struct lco_varying_masks masks = {
      .smooth = distance_slots | VARYING_BIT_TEX0 | VARYING_BIT_VAR(0) |
                VARYING_BIT_VAR(1),
   };
   struct lco_varying_layout layout;
   lco_allocate_varying_layout(&layout, &masks, false, masks.smooth, false);
   for (unsigned payload = 0; payload <= 8; ++payload) {
      const unsigned pos = lco_vertex_position_channels(payload, false);
      const unsigned tex = lco_geometry_varying_channel(&layout, pos, VARYING_SLOT_TEX0);
      const unsigned a = lco_geometry_varying_channel(&layout, pos, VARYING_SLOT_VAR0);
      const unsigned b = lco_geometry_varying_channel(&layout, pos, VARYING_SLOT_VAR1);
      expect(tex == pos && a == tex + 4 && b == a + 4,
             "generic inputs follow the payload without aliasing or distance holes");
      expect(b + 4 <= lco_geometry_ring_channels(pos, 3),
             "generic inputs fit the producer window");
   }

   /* The two shapes that pin the change: no clip payload leaves the window at
    * the twelve-channel floor, and a payload wider than one group moves the
    * generics past channel 8 and therefore widens it. */
   expect(lco_geometry_ring_channels(lco_vertex_position_channels(0, false), 1) ==
             12,
          "one varying with no clip payload keeps the twelve-channel window");
   expect(lco_geometry_ring_channels(lco_vertex_position_channels(8, false), 1) ==
             20,
          "seven cull distances widen the window to twenty channels");
}

/* Defined in test_lco.c; 63 other tests use it there. */
unsigned count_program_opcode(const struct lco_program *program, enum lco_opcode opcode);

/* Same: defined in test_lco.c. */

/* Same: defined in test_lco.c. */
unsigned count_emit_vertex(nir_shader *shader);
unsigned count_gs_cut_payload_resets(const struct lco_program *program,
                                     unsigned payload);

void
test_gs_five_varying_descriptor_stride(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options,
      "LCO five-varying geometry descriptor rows");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   for (unsigned emit = 0; emit < 3; ++emit) {
      nir_store_output(
         &b, nir_imm_vec4(&b, -1.0f, -1.0f, 0.0f, 1.0f),
         nir_imm_int(&b, 0), .write_mask = 0xf,
         .src_type = nir_type_float32,
         .io_semantics.location = VARYING_SLOT_POS);
      for (unsigned attribute = 0; attribute < 5; ++attribute) {
         nir_store_output(
            &b, nir_imm_vec4(&b, (float)(attribute + 1), 0.0f, 0.0f, 1.0f),
            nir_imm_int(&b, 0), .write_mask = 0xf,
            .src_type = nir_type_float32,
            .io_semantics.location = VARYING_SLOT_VAR0 + attribute);
      }
      nir_emit_vertex(&b, 0);
   }
   nir_end_primitive(&b, 0);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select a five-varying geometry shader");

   const unsigned expected_ga[] = {0x43, 0x47, 0x4b};
   const unsigned expected_row_end[] = {0x53, 0x73, 0x93};
   bool saw_row_end[ARRAY_SIZE(expected_row_end)] = {false};
   unsigned emits = 0;
   for (size_t block = 0; block < program.block_count; ++block) {
      const struct lco_block *current = program.blocks[block];
      for (size_t i = 0; i < current->instruction_count; ++i) {
         const struct lco_instr *instr = current->instructions[i];
         if ((instr->opcode == LCO_OPCODE_S_MOV_IMM_B32 ||
              instr->opcode == LCO_OPCODE_V_MOV_IMM_B32) &&
             instr->num_srcs == 1 &&
             instr->srcs[0].kind == LCO_INDEX_CONSTANT) {
            for (unsigned row = 0; row < ARRAY_SIZE(expected_row_end); ++row)
               saw_row_end[row] |=
                  instr->srcs[0].value == expected_row_end[row];
         }
         if (instr->opcode != LCO_OPCODE_V_EMIT2 &&
             instr->opcode != LCO_OPCODE_V_EMIT3)
            continue;
         expect(emits < ARRAY_SIZE(expected_ga) && i > 0,
                "five-varying emits have bounded stream-window arguments");
         const struct lco_instr *argument = NULL;
         for (size_t back = i; back > 0 && i - back < 8; --back) {
            const struct lco_instr *candidate = current->instructions[back - 1];
            if (candidate->opcode == LCO_OPCODE_S_MOV_IMM_B32 &&
                candidate->num_defs == 1 &&
                candidate->defs[0].kind == LCO_INDEX_FIXED &&
                candidate->defs[0].reg_class == LCO_REG_SGPR &&
                candidate->defs[0].value == 0) {
               argument = candidate;
               break;
            }
         }
         expect(argument && argument->num_srcs == 1 &&
                   argument->srcs[0].kind == LCO_INDEX_CONSTANT &&
                   argument->srcs[0].value == expected_ga[emits],
                "five-varying GA follows the canonical per-emit window");
         emits++;
      }
   }
   expect(emits == ARRAY_SIZE(expected_ga),
          "five-varying geometry emits retain all three descriptor rows");
   for (unsigned row = 0; row < ARRAY_SIZE(expected_row_end); ++row)
      expect(saw_row_end[row],
             "five-varying semantic descriptors retain 32-channel rows");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_gs_three_varying_four_emit_template(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options,
      "LCO three-varying four-emit geometry template");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 4;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   for (unsigned emit = 0; emit < 4; ++emit) {
      nir_store_output(
         &b, nir_imm_vec4(&b, -1.0f, -1.0f, 0.0f, 1.0f),
         nir_imm_int(&b, 0), .write_mask = 0xf,
         .src_type = nir_type_float32,
         .io_semantics.location = VARYING_SLOT_POS);
      for (unsigned attribute = 0; attribute < 3; ++attribute) {
         nir_store_output(
            &b, nir_imm_vec4(&b, (float)(attribute + 1), 0.0f, 0.0f, 1.0f),
            nir_imm_int(&b, 0), .write_mask = 0xf,
            .src_type = nir_type_float32,
            .io_semantics.location = VARYING_SLOT_VAR0 + attribute);
      }
      nir_emit_vertex(&b, 0);
   }
   nir_end_primitive(&b, 0);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select a three-varying four-emission geometry shader");

   /* The plan owns a four-site three-varying record now, so GK is the plan's
    * single emit-index register (v45) instead of the captured per-site column;
    * GA and VJ still come from the window state, which stays captured. */
   static const uint8_t expected_gk[4] = {45, 45, 45, 45};
   static const uint8_t expected_ga[4] = {0x43, 0x47, 0x4b, 0x4f};
   /* VJ8 names the site's separator register, not a count (round 212): for
    * this four-emit layout that is lco_gs_window_sep_source[1] = 47, 47, 27,
    * 43 - the register the window masks and writes to the separator channel
    * after each emit. */
   static const uint8_t expected_vj[4] = {35, 35, 35, 35};
   unsigned emits = 0;
   bool first_window_pending = false;
   bool saw_full_first_window = false;
   for (size_t block = 0; block < program.block_count; ++block) {
      const struct lco_block *current = program.blocks[block];
      for (size_t i = 0; i < current->instruction_count; ++i) {
         const struct lco_instr *instr = current->instructions[i];
         if (first_window_pending && instr->opcode == LCO_OPCODE_S_MOV_B32 &&
             instr->num_defs == 1 && instr->num_srcs == 1 &&
             instr->defs[0].kind == LCO_INDEX_FIXED &&
             instr->defs[0].reg_class == LCO_REG_LANE_MASK &&
             instr->defs[0].value == 0x7c &&
             instr->srcs[0].kind == LCO_INDEX_FIXED &&
             instr->srcs[0].reg_class == LCO_REG_SGPR &&
             instr->srcs[0].value == 2)
            saw_full_first_window = true;
         if (first_window_pending && instr->opcode == LCO_OPCODE_CZB)
            first_window_pending = false;
         if (instr->opcode != LCO_OPCODE_V_EMIT2 &&
             instr->opcode != LCO_OPCODE_V_EMIT3)
            continue;
         const struct lco_instr *argument = NULL;
         for (size_t back = i; back > 0 && i - back < 8; --back) {
            const struct lco_instr *candidate = current->instructions[back - 1];
            if (candidate->opcode == LCO_OPCODE_S_MOV_IMM_B32 &&
                candidate->num_defs == 1 &&
                candidate->defs[0].kind == LCO_INDEX_FIXED &&
                candidate->defs[0].reg_class == LCO_REG_SGPR &&
                candidate->defs[0].value == 0) {
               argument = candidate;
               break;
            }
         }
         expect(emits < ARRAY_SIZE(expected_gk) &&
                   instr->srcs[0].kind == LCO_INDEX_FIXED &&
                   instr->srcs[0].reg_class == LCO_REG_VGPR &&
                   instr->srcs[0].value == expected_gk[emits] &&
                   instr->srcs[2].kind == LCO_INDEX_FIXED &&
                   instr->srcs[2].reg_class == LCO_REG_VGPR &&
                   instr->srcs[2].value == expected_vj[emits] && argument &&
                   argument->num_srcs == 1 &&
                   argument->srcs[0].kind == LCO_INDEX_CONSTANT &&
                   argument->srcs[0].value == expected_ga[emits],
                "four-emission geometry uses the plan's emit-index register and "
                "the window's GA and VJ");
         if (emits == 0)
            first_window_pending = true;
         emits++;
      }
   }
   expect(emits == ARRAY_SIZE(expected_gk),
          "three-varying geometry retains all four emit operations");
   expect(saw_full_first_window,
          "multi-varying geometry admits the complete first window mask");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_gs_dynamic_route_selects(void)
{
   /* Design doc 107: declared output vertices above the reviewed static
    * template count compile through guarded dynamic emission sites.  A
    * straight-line shader still needs one emit instruction per site; only a
    * loop-carried site is shared at run time. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options,
      "LCO dynamic geometry emission recipe");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 17;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   for (unsigned emit = 0; emit < 17; ++emit) {
      nir_store_output(
         &b, nir_imm_vec4(&b, -1.0f, -1.0f, 0.0f, 1.0f),
         nir_imm_int(&b, 0), .write_mask = 0xf,
         .src_type = nir_type_float32,
         .io_semantics.location = VARYING_SLOT_POS);
      nir_emit_vertex(&b, 0);
   }
   nir_end_primitive(&b, 0);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "seventeen static emissions select through the dynamic route");
   expect(program.geometry_dynamic_emit &&
             program.geometry_output_vertices == 17,
          "dynamic-route metadata records the wide declared output");
   expect(count_program_opcode(&program, LCO_OPCODE_V_EMIT3) == 17,
          "the dynamic route retains every straight-line emit instruction");
   /* 17 emits x (4 position slot writes + 1 per-emit separator); the
    * EndPrimitive cut is a separator payload reset, not a separator. */
   expect(count_program_opcode(&program, LCO_OPCODE_SIOWRROT) == 85,
          "the dynamic route writes every position slot and separator");
   /* The straight-line dynamic route seeds no payload register of its own,
    * so the single reset here is the EndPrimitive cut. */
   expect(count_gs_cut_payload_resets(&program, 35) == 1,
          "the dynamic route cuts by resetting the separator payload");

   struct lco_binary bin17;
   expect(lco_compile_program(&program, NULL, &bin17) == LCO_SUCCESS,
          "compile the straight-line dynamic geometry shader");
   lco_binary_finish(&bin17);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_gs_dynamic_wide_varying_base(void)
{
   /* A wide single-varying dynamic route uses descriptor base 96.  That
    * value is outside the reviewed VOP inline-integer selectors and must be
    * materialized before the runtime descriptor add is packed. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options,
      "LCO dynamic wide varying descriptor base");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 13;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   nir_variable *counter = nir_local_variable_create(
      b.impl, glsl_uint_type(), "emit_loop");
   nir_store_var(&b, counter, nir_imm_int(&b, 0), 0x1);
   nir_def *limit = nir_load_push_constant(
      &b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_loop *loop = nir_push_loop(&b);
   nir_def *index = nir_load_var(&b, counter);
   nir_break_if(&b, nir_uge(&b, index, limit));
   nir_store_output(
      &b, nir_imm_vec4(&b, -1.0f, -1.0f, 0.0f, 1.0f),
      nir_imm_int(&b, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_POS);
   nir_store_output(
      &b, nir_imm_vec4(&b, 0.2f, 0.4f, 0.6f, 1.0f),
      nir_imm_int(&b, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_VAR0);
   nir_emit_vertex(&b, 0);
   nir_store_var(&b, counter, nir_iadd_imm(&b, index, 1), 0x1);
   nir_pop_loop(&b, loop);
   nir_end_primitive(&b, 0);
   lco_preprocess_nir(b.shader);

   /* Declared 13 is inside the reviewed sixteen-emission universe, so the
    * entry would normally route through the exact templates; force the
    * counter-keyed recipe to keep the wide-window descriptor path covered. */
   setenv("LOONG_GS_FORCE_GENERIC", "1", 1);
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select a wide dynamic geometry varying route");
   unsetenv("LOONG_GS_FORCE_GENERIC");
   expect(program.geometry_dynamic_emit && program.geometry_emit_sites == 0 &&
             program.geometry_output_vertices == 13,
          "wide dynamic varying route retains runtime metadata");

   struct lco_binary binary;
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS,
          "compile the wide dynamic varying descriptor route");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_gs_dynamic_counter_recipe(void)
{
   const enum mesa_prim topologies[] = {
       MESA_PRIM_POINTS,
       MESA_PRIM_LINE_STRIP,
       MESA_PRIM_TRIANGLE_STRIP,
   };
   for (unsigned t = 0; t < ARRAY_SIZE(topologies); ++t) {
      nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options,
      "LCO loop-carried geometry counter recipe");
      b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
      b.shader->info.gs.output_primitive = topologies[t];
      b.shader->info.gs.vertices_in = 3;
      b.shader->info.gs.vertices_out = 16;
      b.shader->info.gs.invocations = 1;
      b.shader->info.gs.active_stream_mask = 1;

      nir_variable *counter = nir_local_variable_create(
         b.impl, glsl_uint_type(), "emit_loop");
      nir_store_var(&b, counter, nir_imm_int(&b, 0), 0x1);
      nir_def *limit = nir_load_push_constant(
         &b, 1, 32, nir_imm_int(&b, 0), .range = 4);
      nir_loop *loop = nir_push_loop(&b);
      nir_def *index = nir_load_var(&b, counter);
      nir_break_if(&b, nir_uge(&b, index, limit));
      nir_store_output(
         &b, nir_imm_vec4(&b, -1.0f, -1.0f, 0.0f, 1.0f),
         nir_imm_int(&b, 0), .write_mask = 0xf,
         .src_type = nir_type_float32,
         .io_semantics.location = VARYING_SLOT_POS);
      nir_store_output(
         &b, nir_imm_vec4(&b, 0.2f, 0.4f, 0.6f, 1.0f),
         nir_imm_int(&b, 0), .write_mask = 0xf,
         .src_type = nir_type_float32,
         .io_semantics.location = VARYING_SLOT_VAR0);
      nir_emit_vertex(&b, 0);
      nir_store_var(&b, counter, nir_iadd_imm(&b, index, 1), 0x1);
      nir_pop_loop(&b, loop);
      nir_end_primitive(&b, 0);
      lco_preprocess_nir(b.shader);

      struct lco_program program = {0};
      char error[160] = {0};
      expect(lco_select_program(b.shader, NULL, &program, error,
                                sizeof(error)) == LCO_SUCCESS,
             "select the loop-carried geometry counter recipe");
      expect(program.geometry_dynamic_emit && program.geometry_emit_sites == 0 &&
                program.geometry_output_vertices == 16,
             "runtime loop retains the counter-recipe metadata");
         /* One emitter for the whole loop: the recipe computes the descriptor per
          * execution instead of materializing one arm per declared vertex. */
         const bool triangles = topologies[t] == MESA_PRIM_TRIANGLE_STRIP;
         expect(count_program_opcode(&program, LCO_OPCODE_V_EMIT3) == triangles &&
                    count_program_opcode(&program, LCO_OPCODE_V_EMIT2) ==
                        !triangles,
                "runtime emits select the output stream topology");
      expect(count_program_opcode(&program, LCO_OPCODE_V_FIRSTV2S_B32) == 1,
             "the recipe broadcasts the emit ordinal once per execution");
         /* Four position channels, four varying channels and the separator all
          * ride the same recipe, so the write count is a shape number, not a site
          * count. */
         expect(count_program_opcode(&program, LCO_OPCODE_SIOWRROT) >= 9,
             "the recipe writes every record channel of one emitted vertex");

      struct lco_binary binary;
      expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS,
             "compile the loop-carried geometry counter recipe");
      lco_binary_finish(&binary);
      lco_program_finish(&program);
      ralloc_free(b.shader);
   }
}

void
test_gs_dynamic_stats_publish(void)
{
   /* The driver's stats descriptor must select and compile: the entry
    * block loads the descriptor and the exit adds the runtime ordinal. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options,
      "LCO dynamic geometry stats publish");
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 9;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   nir_variable *counter = nir_local_variable_create(
      b.impl, glsl_uint_type(), "emit_loop");
   nir_store_var(&b, counter, nir_imm_int(&b, 0), 0x1);
   nir_def *limit = nir_load_push_constant(
      &b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_loop *loop = nir_push_loop(&b);
   nir_def *index = nir_load_var(&b, counter);
   nir_break_if(&b, nir_uge(&b, index, limit));
   nir_store_output(
      &b, nir_imm_vec4(&b, 0.2f, 0.4f, 0.6f, 1.0f),
      nir_imm_int(&b, 0), .write_mask = 0x1,
      .src_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_VAR0);
   nir_emit_vertex(&b, 0);
   nir_store_var(&b, counter, nir_iadd_imm(&b, index, 1), 0x1);
   nir_pop_loop(&b, loop);
   nir_end_primitive(&b, 0);
   lco_preprocess_nir(b.shader);

   struct lco_compile_options options = {0};
   options.abi.gs_stats_descriptor_offset = LCO_ABI_GS_STATS_DESCRIPTOR_OFFSET;
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          error[0] ? error : "select the dynamic stats publish");
   expect(count_program_opcode(&program, LCO_OPCODE_STORE_V_BUFF_B32) >= 1,
          "the dynamic exit stores the stats counter");
   expect(count_program_opcode(&program, LCO_OPCODE_LOAD_S_FLAT_W4) >= 1,
          "the exit loads the stats descriptor");
   struct lco_binary binary;
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS,
          "compile the dynamic stats publish");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_gs_dynamic_three_emit_fallback(void)
{
   /* A forced-dynamic three-site shader must use the reviewed layout-0
    * producer.  The dynamic metadata remains set for the pipeline, but the
    * instruction stream must retain one exact template per static site. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options,
      "LCO dynamic three-emit ABI fallback");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   for (unsigned emit = 0; emit < 3; ++emit) {
      nir_store_output(
         &b, nir_imm_vec4(&b, -1.0f, -1.0f, 0.0f, 1.0f),
         nir_imm_int(&b, 0), .write_mask = 0xf,
         .src_type = nir_type_float32,
         .io_semantics.location = VARYING_SLOT_POS);
      nir_emit_vertex(&b, 0);
   }
   nir_end_primitive(&b, 0);

   setenv("LOONG_GS_FORCE_DYNAMIC", "1", 1);
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "forced-dynamic three-emission shader selects");
   expect(program.geometry_dynamic_emit && program.geometry_emit_sites == 3,
          "forced-dynamic metadata keeps the three-site shape");
   expect(count_program_opcode(&program, LCO_OPCODE_V_EMIT3) == 3,
          "three-site fallback retains one reviewed emit template per site");
   struct lco_binary binary;
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS,
          "compile the forced-dynamic three-emission fallback");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   unsetenv("LOONG_GS_FORCE_DYNAMIC");
   ralloc_free(b.shader);
}

void
test_gs_dynamic_three_template_cut(void)
{
   /* Keep the loop bound nonconstant so preprocessing cannot turn this into
    * the straight-line fallback.  The counter-keyed recipe serves the whole
    * loop with one emitter - its descriptor is the runtime ordinal, so no
    * per-declared-vertex arm is materialized - and EndPrimitive still closes
    * the stream by resetting the separator payload through the same v35
    * separator ABI. */
   for (unsigned declared = 3; declared <= 4; ++declared) {
      nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options, "LCO dynamic final cut");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = declared;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   nir_variable *counter = nir_local_variable_create(
      b.impl, glsl_uint_type(), "emit_loop");
   nir_store_var(&b, counter, nir_imm_int(&b, 0), 0x1);
   nir_def *limit = nir_load_push_constant(
      &b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_loop *loop = nir_push_loop(&b);
   nir_def *index = nir_load_var(&b, counter);
   nir_break_if(&b, nir_uge(&b, index, limit));
   nir_store_output(
      &b, nir_imm_vec4(&b, -1.0f, -1.0f, 0.0f, 1.0f),
      nir_imm_int(&b, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_POS);
   nir_emit_vertex(&b, 0);
   nir_store_var(&b, counter, nir_iadd_imm(&b, index, 1), 0x1);
   nir_pop_loop(&b, loop);
   nir_end_primitive(&b, 0);
   lco_preprocess_nir(b.shader);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
             "select the runtime geometry recipe");
   expect(program.geometry_dynamic_emit && program.geometry_emit_sites == 0 &&
             program.geometry_output_vertices == declared,
             "runtime loop retains the declared vertex bound");
   expect(count_program_opcode(&program, LCO_OPCODE_V_EMIT3) == 1,
          "the loop-carried recipe emits every vertex through one v_emit3");

   unsigned layout0_separator_writes = 0;
   for (size_t block = 0; block < program.block_count; ++block) {
      const struct lco_block *current = program.blocks[block];
      for (size_t i = 0; i < current->instruction_count; ++i) {
         const struct lco_instr *instr = current->instructions[i];
         if (instr->opcode != LCO_OPCODE_SIOWRROT || instr->num_srcs != 5)
            continue;
         if (instr->srcs[0].kind == LCO_INDEX_FIXED &&
             instr->srcs[0].reg_class == LCO_REG_VGPR &&
             instr->srcs[0].value == 35 &&
             instr->srcs[4].kind == LCO_INDEX_CONSTANT &&
             instr->srcs[4].value == 33)
            ++layout0_separator_writes;
      }
   }
   expect(layout0_separator_writes == 1,
          "the recipe writes the separator payload through its own channel");
   /* EndPrimitive closes the stream through the separator payload. */
   expect(count_gs_cut_payload_resets(&program, 35) >= 1,
          "the loop-carried route cuts by resetting the separator payload");

   struct lco_binary binary;
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS,
             "compile the runtime geometry recipe");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
   }
}

void
test_gs_dynamic_route_static_equivalence(void)
{
   /* Loop-carried emission compiles on the dynamic route: the runtime
    * clamp (emit_index < vertices_out) replaces the compile-time
    * unroll, so exactly one recipe serves every loop iteration. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options,
      "LCO dynamic geometry loop emission");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 256;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   nir_variable *counter = nir_local_variable_create(
      b.impl, glsl_uint_type(), "emit_loop");
   nir_store_var(&b, counter, nir_imm_int(&b, 0), 0x1);
   nir_loop *loop = nir_push_loop(&b);
   nir_def *index = nir_load_var(&b, counter);
   nir_break_if(&b, nir_ige_imm(&b, index, 3));
   nir_store_output(
      &b, nir_imm_vec4(&b, -1.0f, -1.0f, 0.0f, 1.0f),
      nir_imm_int(&b, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_POS);
   nir_emit_vertex(&b, 0);
   nir_store_var(&b, counter, nir_iadd_imm(&b, index, 1), 0x1);
   nir_pop_loop(&b, loop);
   nir_end_primitive(&b, 0);

   /* The counter variable is loop-carried: run the driver's NIR
    * preprocess (locals to SSA/phis, derefs resolved) before ISel. */
   lco_preprocess_nir(b.shader);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "loop-carried emission selects through the dynamic route");
   expect(program.geometry_dynamic_emit &&
             program.geometry_output_vertices == 256,
          "loop-carried metadata keeps the declared 256-vertex bound");
   expect(count_program_opcode(&program, LCO_OPCODE_V_EMIT3) >= 1,
          "the dynamic route retains loop emission instructions");

   struct lco_binary binary;
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS,
          "compile the loop-carried dynamic geometry shader");
   expect(binary.info.gs_dynamic_emit &&
             binary.info.gs_output_vertices == 256,
          "compiled shader info preserves the dynamic metadata");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_gs_layer_declaration_window(void)
{
   /* The uniformiser unrolls a "for (layer) { gl_Layer = layer; EmitVertex();
    * }" geometry body, so every gl_Layer store in the unrolled body carries a
    * compile-time constant - yet a twelve-layer stage is not a constant-layer
    * stage: it addresses twelve layers, and the host replays the draw once per
    * layer on exactly that answer (info->layer_is_constant).  The declared
    * count has to be decided by the same rule, or the SIO1 record window is
    * sized for the whole max_vertices and rotates, clobbering the leading
    * records (analysis/lco/gs-rewrite.md 10.12/10.13). */
   for (unsigned distinct = 0; distinct < 2; ++distinct) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_GEOMETRY, &lco_nir_options,
         "LCO layered declaration window");
      b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
      b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
      b.shader->info.gs.vertices_in = 3;
      b.shader->info.gs.vertices_out = 48;
      b.shader->info.gs.invocations = 1;
      b.shader->info.gs.active_stream_mask = 1;
      for (unsigned emit = 0; emit < 12; ++emit) {
         nir_store_output(&b, nir_imm_vec4(&b, -1.0f, -1.0f, 0.0f, 1.0f),
                          nir_imm_int(&b, 0), .write_mask = 0xf,
                          .src_type = nir_type_float32,
                          .io_semantics.location = VARYING_SLOT_POS);
         nir_store_output(&b, nir_imm_int(&b, distinct ? (int)emit : 0),
                          nir_imm_int(&b, 0), .write_mask = 0x1,
                          .src_type = nir_type_int32,
                          .io_semantics.location = VARYING_SLOT_LAYER);
         nir_emit_vertex(&b, 0);
      }
      nir_end_primitive(&b, 0);

      struct lco_program program = {0};
      char error[160] = {0};
      expect(lco_select_program(b.shader, NULL, &program, error,
                                sizeof(error)) == LCO_SUCCESS,
             "the layered declaration fixture selects");
      if (distinct) {
         expect(program.geometry_output_vertices ==
                   LCO_GS_COMPACT_RING_RECORDS,
                "twelve distinct constant layers cap the declaration at the "
                "compact ring");
         expect(!program.layer_all_constant,
                "twelve distinct constant layers are not a constant layer");
      } else {
         expect(program.geometry_output_vertices == 48,
                "one constant layer keeps the whole declared set");
         expect(program.layer_all_constant,
                "one constant layer reports the constant-layer route");
      }
      lco_program_finish(&program);
      ralloc_free(b.shader);
   }
}

void
test_gs_emit_boundary(void)
{
   nir_builder over = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options,
      "LCO reviewed geometry emission boundary");
   over.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   over.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   over.shader->info.gs.vertices_in = 3;
   over.shader->info.gs.vertices_out = 17;
   over.shader->info.gs.invocations = 1;
   over.shader->info.gs.active_stream_mask = 1;
   for (unsigned emit = 0; emit < 17; ++emit) {
      nir_store_output(
         &over, nir_imm_vec4(&over, -1.0f, -1.0f, 0.0f, 1.0f),
         nir_imm_int(&over, 0), .write_mask = 0xf,
         .src_type = nir_type_float32,
         .io_semantics.location = VARYING_SLOT_POS);
      nir_emit_vertex(&over, 0);
   }
   nir_end_primitive(&over, 0);

   /* The static-template boundary only applies on the static route; a
    * 17-emit shader selects through the dynamic recipe (design doc 107)
    * and LOONG_GS_STATIC_EMIT=1 restores the static rejection. */
   setenv("LOONG_GS_STATIC_EMIT", "1", 1);
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(over.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED &&
             strstr(error, "reviewed sixteen-emission") != NULL,
          "seventeen static emissions fail at the reviewed software template "
          "boundary");
   unsetenv("LOONG_GS_STATIC_EMIT");
   lco_program_finish(&program);
   ralloc_free(over.shader);
}

void
test_gs_emit_primitives(void)
{
   /* The compiler's PRIMITIVES_GENERATED count for a static emitter sums
    * complete primitives over EndPrimitive-delimited runs: a triangle strip
    * of n emitted vertices is n-2 triangles, and EndPrimitive restarts the
    * strip.  The closed driver counts a 4-vertex strip invocation as 2
    * primitives and two EndPrimitive-separated 3-vertex strips as 2 (probe
    * /tmp/gsprim.c and piglit intervening-read prims_generated use_gs; the
    * driver previously divided the declared max_vertices by the vertices
    * per primitive and reported 1 and 4). */
   struct {
      unsigned run_vertices;
      unsigned runs;
      unsigned expected;
   } cases[] = {
      { 0, 1, 0 },  /* emits too few vertices for one triangle */
      { 2, 1, 0 },
      { 3, 1, 1 },
      { 4, 1, 2 },
      { 6, 1, 4 },
      { 3, 2, 2 },  /* two EndPrimitive-separated strips */
      { 4, 2, 4 },
   };
   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_GEOMETRY, &lco_nir_options,
         "LCO geometry emitted-primitive count");
      b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
      b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
      b.shader->info.gs.vertices_in = 3;
      /* The declared budget is the upper bound, never the count: keep it
       * above the site total so a regression to the old division shows. */
      b.shader->info.gs.vertices_out = 16;
      b.shader->info.gs.invocations = 1;
      b.shader->info.gs.active_stream_mask = 1;
      for (unsigned r = 0; r < cases[c].runs; ++r) {
         for (unsigned v = 0; v < cases[c].run_vertices; ++v) {
            nir_store_output(
               &b, nir_imm_vec4(&b, -1.0f, -1.0f, 0.0f, 1.0f),
               nir_imm_int(&b, 0), .write_mask = 0xf,
               .src_type = nir_type_float32,
               .io_semantics.location = VARYING_SLOT_POS);
            nir_emit_vertex(&b, 0);
         }
         nir_end_primitive(&b, 0);
      }

      struct lco_program program = {0};
      char error[160] = {0};
      expect(lco_select_program(b.shader, NULL, &program, error,
                                sizeof(error)) == LCO_SUCCESS,
             "static emitter with EndPrimitive runs selects");
      expect(program.geometry_emit_primitives == cases[c].expected,
             "static emitter counts complete primitives per EndPrimitive run");
      lco_program_finish(&program);
      ralloc_free(b.shader);
   }
}

void
test_gs_output_vertices_gate(void)
{
   /* The reviewed static route stops at sixteen emissions; a static GS
    * that declares more must fail at compile time instead of wedging the
    * gfx ring (CTS dEQP-VK.geometry.basic.output_128 executed a
    * loop-carried emit recipe repeatedly and wedged hardware on
    * 2026-08-25). */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options,
      "LCO reviewed geometry output-vertex boundary");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 17;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   for (unsigned emit = 0; emit < 16; ++emit) {
      nir_store_output(
         &b, nir_imm_vec4(&b, -1.0f, -1.0f, 0.0f, 1.0f),
         nir_imm_int(&b, 0), .write_mask = 0xf,
         .src_type = nir_type_float32,
         .io_semantics.location = VARYING_SLOT_POS);
      nir_emit_vertex(&b, 0);
   }
   nir_end_primitive(&b, 0);

   /* The declared-vertices gate is a static-route boundary; the dynamic
    * route accepts 17 (up to 256).  LOONG_GS_STATIC_EMIT=1 restores the
    * static rejection. */
   setenv("LOONG_GS_STATIC_EMIT", "1", 1);
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED &&
             strstr(error, "sixteen-emission") != NULL,
          "declared output vertices above sixteen fail at the template boundary");
   unsetenv("LOONG_GS_STATIC_EMIT");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_gs_point_stream_ga_argument(void)
{
   /* Closed point-stream producer (round-26 fullBO decode: every passing
    * closed GS case): each v_emit2 is preceded by an s_mov_imm_b32 into
    * the GA SGPR (s0 for the first emit, s1 for the rest) with the
    * per-emit stream-window selector 0x43 + 4*emit.  The point path left
    * the GA SGPR unloaded before (only the window mask 0xfcffffff reached
    * SGPR0 after the first emit); it now mirrors the strip path. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options,
      "LCO point-stream GA emit arguments");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   for (unsigned emit = 0; emit < 3; ++emit) {
      nir_store_output(
         &b, nir_imm_vec4(&b, -1.0f, -1.0f, 0.0f, 1.0f),
         nir_imm_int(&b, 0), .write_mask = 0xf,
         .src_type = nir_type_float32,
         .io_semantics.location = VARYING_SLOT_POS);
      nir_emit_vertex(&b, 0);
   }
   nir_end_primitive(&b, 0);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select a point-stream geometry shader");

   const unsigned expected_ga[] = {0x43, 0x47, 0x4b};
   const unsigned expected_sgpr[] = {0, 1, 1};
   unsigned emits = 0;
   for (size_t block = 0; block < program.block_count; ++block) {
      const struct lco_block *current = program.blocks[block];
      for (size_t i = 0; i < current->instruction_count; ++i) {
         const struct lco_instr *instr = current->instructions[i];
         if (instr->opcode != LCO_OPCODE_V_EMIT2)
            continue;
         expect(emits < ARRAY_SIZE(expected_ga) && i > 0,
                "point-stream emits have bounded stream-window arguments");
         const struct lco_instr *argument = NULL;
         for (size_t back = i; back > 0 && i - back < 8; --back) {
            const struct lco_instr *candidate =
               current->instructions[back - 1];
            if (candidate->opcode == LCO_OPCODE_S_MOV_IMM_B32 &&
                candidate->num_defs == 1 &&
                candidate->defs[0].kind == LCO_INDEX_FIXED &&
                candidate->defs[0].reg_class == LCO_REG_SGPR &&
                candidate->defs[0].value == expected_sgpr[emits]) {
               argument = candidate;
               break;
            }
         }
         expect(argument && argument->num_srcs == 1 &&
                   argument->srcs[0].kind == LCO_INDEX_CONSTANT &&
                   argument->srcs[0].value == expected_ga[emits],
                "point-stream GA follows the canonical per-emit window");
         emits++;
      }
   }
   expect(emits == ARRAY_SIZE(expected_ga),
          "point-stream emits retain all three emit arguments");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_gs_run_shape_loop_keeps_emit(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options,
      "LCO geometry run-shape emit loop");
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 128;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   nir_variable *in = nir_variable_create(b.shader, nir_var_shader_in,
                                         glsl_vec4_type(), "in0");
   in->data.location = VARYING_SLOT_VAR0;
   nir_def *loaded = nir_load_var(&b, in);

   /* loop { cond = f(input); if (cond) break; <body: position, emit> } - the
    * condition is computed in the loop header and the body follows the
    * terminator's if, which is the run shape.  Computing cond *outside* the
    * loop would let the uniform exit test land outside it as well, a shape
    * this pass is not allowed to rewrite. */
   nir_loop *loop = nir_push_loop(&b);
   nir_def *cond = nir_flt_imm(&b, nir_channel(&b, loaded, 0), 0.5f);
   nir_if *nif = nir_push_if(&b, cond);
   nir_jump_instr *brk = nir_jump_instr_create(b.shader, nir_jump_break);
   nir_builder_instr_insert(&b, &brk->instr);
   nir_pop_if(&b, nif);
   nir_store_output(&b, nir_imm_vec4(&b, -1.0f, -1.0f, 0.0f, 1.0f),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_emit_vertex(&b, 0);
   nir_pop_loop(&b, loop);
   nir_end_primitive(&b, 0);

   expect(count_emit_vertex(b.shader) == 1,
          "the run-shape loop starts with its emit");
   lco_canonicalize_divergent_terminators(b.shader);
   expect(count_emit_vertex(b.shader) == 1,
          "canonicalizing the terminator keeps the emit");

   /* The run shape is the placement that moves the body as a whole.  The move
    * used to leave the terminator's if as the loop's last node, so the next
    * nir_loop_last_block() walk aborted (R1-NIR-1); the loop must still end in
    * a block, and the whole preprocess must stay valid. */
   expect(lco_uniformize_emit_loops(b.shader),
          "the run-shape loop is uniformized");
   nir_cf_node *tail = exec_node_data(
      nir_cf_node, exec_list_get_tail(&loop->body), node);
   expect(tail->type == nir_cf_node_block,
          "the uniformized loop still ends in a block");
   expect(count_emit_vertex(b.shader) == 1,
          "uniformizing the run-shape loop keeps the emit");
   lco_preprocess_nir(b.shader);
   expect(count_emit_vertex(b.shader) == 1,
          "the whole preprocess keeps the emit");
   ralloc_free(b.shader);
}

/* A run-shape loop whose body updates a loop-carried value.  Gating the body
 * puts that update behind the per-lane guard, so the back-edge definition no
 * longer dominates the header phi; the rewrite has to route the loop
 * variable's previous value through the latch instead of leaving the phi
 * source undefined on the skipped path. */
void
test_gs_run_shape_loop_repairs_loop_carried_value(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options,
      "LCO geometry run-shape loop-carried emit loop");
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 128;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   nir_variable *in = nir_variable_create(b.shader, nir_var_shader_in,
                                         glsl_vec4_type(), "in0");
   in->data.location = VARYING_SLOT_VAR0;
   nir_def *loaded = nir_load_var(&b, in);
   nir_def *bound =
      nir_iadd_imm(&b, nir_f2i32(&b, nir_channel(&b, loaded, 0)), 2);
   /* The induction variable's entry value belongs to the preheader block:
    * built after nir_push_loop() it would land inside the loop body and the
    * phi's entry edge would read a value that does not dominate it. */
   nir_def *zero = nir_imm_int(&b, 0);
   /* The increment's constant has to be outside the run too, or the update
    * could not be recomputed in the latch. */
   nir_def *one = nir_imm_int(&b, 1);

   /* i = 0; loop { if (i >= bound) break; <position, emit>; i++ } */
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_loop_first_block(loop);
   nir_block *pre = nir_loop_predecessor_block(loop);

   nir_phi_instr *i = nir_phi_instr_create(b.shader);
   nir_def_init(&i->instr, &i->def, 1, 32);
   nir_phi_instr_add_src(i, pre, zero);
   b.cursor = nir_after_phis(header);
   nir_builder_instr_insert(&b, &i->instr);

   nir_def *cond = nir_ige(&b, &i->def, bound);
   nir_if *nif = nir_push_if(&b, cond);
   nir_jump_instr *brk = nir_jump_instr_create(b.shader, nir_jump_break);
   nir_builder_instr_insert(&b, &brk->instr);
   nir_pop_if(&b, nif);

   nir_store_output(&b, nir_imm_vec4(&b, -1.0f, -1.0f, 0.0f, 1.0f),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_emit_vertex(&b, 0);
   nir_def *next = nir_iadd(&b, &i->def, one);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_src *src = nir_phi_instr_add_src(i, latch, next);
   list_addtail(&src->src.use_link, &next->uses);
   nir_pop_loop(&b, loop);
   nir_end_primitive(&b, 0);

   lco_canonicalize_divergent_terminators(b.shader);
   expect(lco_uniformize_emit_loops(b.shader),
          "the loop-carried run shape is uniformized");

   /* The update has to move into the latch, outside the guard: left inside the
    * guard it would become divergent and stop dominating the back edge, and
    * the guard would then test a per-lane value. */
   nir_block *new_latch = nir_loop_last_block(loop);
   bool carried = false;
   nir_foreach_phi_src(src, i) {
      if (src->pred == new_latch && nir_def_block(src->src.ssa) == new_latch)
         carried = true;
   }
   expect(carried, "the latch recomputes the loop variable outside the guard");
   expect(count_emit_vertex(b.shader) == 1,
          "uniformizing the loop-carried run shape keeps the emit");
   lco_preprocess_nir(b.shader);
   expect(count_emit_vertex(b.shader) == 1,
          "the whole preprocess keeps the emit");
   ralloc_free(b.shader);
}

/* A geometry shader that writes gl_Position before every emit, inside a
 * *nested* loop, must still put that value into the record.
 *
 * The substitute exists for emits that happen before any position store, and
 * must never reach a site whose own store already ran.  A shader that always
 * writes the position therefore cannot materialise the offscreen x/y constant
 * at all - so that is the assertion.
 *
 * Scope: this pins the invariant for a nested loop whose inner bound is
 * loop-carried.  It does NOT reproduce the layered render_different_content
 * failure by itself - that shader was measured to keep its position constants
 * (0xbf800000, 0x3f800000 present in its IR) and its record writes carry
 * computed values, so whatever loses the value there is not the plain
 * nested-loop selection order.  See gs-rewrite.md 9.8. */
void
test_gs_nested_loop_position_reaches_the_record(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options,
      "LCO geometry nested loop writes its position");
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 32;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   nir_variable *layer = nir_variable_create(b.shader, nir_var_shader_out,
                                            glsl_int_type(), "layer");
   layer->data.location = VARYING_SLOT_LAYER;

   /* outer: two layers; inner: one column each.  The inner bound depends on the
    * outer counter, which is what keeps the uniformiser from unrolling it -
    * the shape the dynamic recipe has to handle. */
   nir_loop *outer = nir_push_loop(&b);
   {
      nir_def *layer_index = nir_imm_int(&b, 0);
      /* The inner loop's back edge feeds this phi, so its trip count is not a
       * compile-time constant. */
      nir_loop *inner = nir_push_loop(&b);
      {
         nir_store_output(&b, layer_index, nir_imm_int(&b, 0),
                          .write_mask = 0x1, .src_type = nir_type_int32,
                          .io_semantics.location = VARYING_SLOT_LAYER);
         nir_store_output(&b, nir_imm_vec4(&b, 0.5f, 0.5f, 0.0f, 1.0f),
                          nir_imm_int(&b, 0), .write_mask = 0xf,
                          .src_type = nir_type_float32,
                          .io_semantics.location = VARYING_SLOT_POS);
         nir_emit_vertex(&b, 0);
         nir_def *next = nir_iadd_imm(&b, layer_index, 1);
         nir_if *done = nir_push_if(&b, nir_ige_imm(&b, next, 2));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, done);
         layer_index = next;
      }
      nir_pop_loop(&b, inner);
      nir_end_primitive(&b, 0);
   }
   nir_pop_loop(&b, outer);
   nir_end_primitive(&b, 0);

   lco_preprocess_nir(b.shader);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select a nested-loop geometry shader that writes its position");

   unsigned offscreen = 0;
   for (size_t block = 0; block < program.block_count; ++block) {
      const struct lco_block *current = program.blocks[block];
      for (size_t i = 0; i < current->instruction_count; ++i) {
         const struct lco_instr *instr = current->instructions[i];
         if ((instr->opcode != LCO_OPCODE_S_MOV_IMM_B32 &&
              instr->opcode != LCO_OPCODE_V_MOV_IMM_B32) ||
             instr->num_srcs != 1 ||
             instr->srcs[0].kind != LCO_INDEX_CONSTANT)
            continue;
         if (instr->srcs[0].value == 0x40000000u)
            offscreen++;
      }
   }
   expect(offscreen == 0,
          "a site whose own position store ran never gets the offscreen "
          "substitute");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* The record decision is the one place the geometry record's numbers come
 * from: the setup publishes them, the host programs GEOMETRY_STAGE_CONFIG from
 * them, and the emitter's channum is the same decision.  This pins every class
 * and the two forms of the record, so a future edit has to be deliberate. */
/* The plan's descriptors must stay inside the record's planes: position block,
 * then any payload quads, then the varying plane, and the varying plane must
 * end at or before the window.  Rounds 176, 188 and 189 were each a violation
 * of exactly this, found one shape at a time; this walks the matrix instead. */
void
test_gs_plan_planes_stay_inside_the_record(void)
{
   for (unsigned varying = 0; varying <= LCO_GS_PLAN_MAX_VARYINGS; ++varying) {
      for (unsigned declared = 1; declared <= 24; ++declared) {
         for (unsigned payload = 0; payload <= 2; ++payload) {
            const unsigned position_quads =
                lco_gs_distance_offset(payload) / 4 + payload;
            /* Only the shapes the plan actually accepts: the point is to prove
             * that every record we serve is internally consistent. */
            if (!lco_gs_plan_shape(varying, declared, 1, declared, false, false,
                                   4 * position_quads))
               continue;
            struct lco_gs_plan plan;
            lco_gs_plan_init(&plan, varying, declared, declared, false,
                             4 * position_quads, payload);
            struct lco_gs_record record;
            lco_gs_record_decide(varying, declared, false, position_quads,
                                 &record);
            expect(32 * record.position_size ==
                       record.varying_desc_base - record.position_desc_base,
                   "host position size reaches the emitted varying plane");
            const unsigned position_end =
               plan.position_descriptor_base + plan.position_block * declared;
            const unsigned varying_base =
               lco_gs_plan_varying_descriptor(&plan, 0, 0, 0);
            const unsigned varying_end =
               varying_base + 4 * MAX2(varying, 1u) * declared;
            expect(position_end <= record.channum,
                   "the position plane ends inside the window");
            /* The adjacent-pair form deliberately shares one four-channel set
             * with the position block (slot = 2*component), and a record with
             * no varyings at all has no varying plane to collide with, so the
             * containment statement is about the per-vertex-quad form only. */
            if (!plan.adjacent && varying > 0)
               expect(varying_base >= position_end,
                      "the varying plane starts after the position plane");
            /* One row per vertex only exists for a single varying: a
             * multi-varying row is ALIGN_POT(4N,16) = 16 channels and the
             * compact window's 32-channel plane holds two of them, while the
             * measured cliff sits between twelve and sixteen sites - i.e. the
             * hardware reuses rows there (gs-rewrite.md D2h), so containment is
             * not the contract for that form. */
            if (!plan.adjacent && varying == 1)
               expect(varying_end <= record.channum,
                      "the varying plane ends inside the window");
            for (unsigned e = 0; e < declared; ++e) {
               for (unsigned c = 0; c < 4 * payload; ++c) {
                  unsigned channel = lco_gs_plan_distance_channel(&plan, e, c);
                  expect(channel != 19 && channel != 33 && channel != 35 &&
                             channel != 45,
                         "distance descriptors preserve live stream state");
               }
            }
            if (payload > 0)
               expect(lco_gs_plan_distance_descriptor(&plan, declared - 1, 0) <
                         varying_base,
                      "the payload stays below the varying plane");
         }
      }
   }
}
void
test_gs_record_decision(void)
{
   struct lco_gs_record record;

   /* The compact record: channum = total - 1, the commit count is the whole
    * record, and the position plane never follows the declared count. */
   lco_gs_record_decide(1, 4, false, 1, &record);
   expect(record.cls == LCO_GS_RECORD_COMPACT && record.channum == 96 &&
             record.export_channels == 97 && record.total_size == 97 &&
             record.stride == 3 && record.position_size == 1 &&
             record.attribute_count == 1,
          "one varying, declared 4 is the compact 96/97 record");
   lco_gs_record_decide(0, 4, false, 1, &record);
   expect(record.cls == LCO_GS_RECORD_COMPACT && record.channum == 96 &&
             record.total_size == 97 && record.stride == 3,
          "a no-varying record keeps the reviewed stride-3 shape");
   lco_gs_record_decide(5, 4, false, 1, &record);
   expect(record.cls == LCO_GS_RECORD_COMPACT && record.channum == 224 &&
             record.export_channels == 225 && record.stride == 7 &&
             record.attribute_count == 5,
          "five varyings under nine declared vertices take the general form");

   /* The captured multi-varying records keep their own pair. */
   lco_gs_record_decide(2, 3, false, 1, &record);
   expect(record.cls == LCO_GS_RECORD_MULTI && record.channum == 96 &&
             record.export_channels == 97 && record.stride == 3 &&
             record.attribute_count == 3,
          "the two-attribute record keeps its captured 96/97 and stride 3");
   lco_gs_record_decide(3, 4, false, 1, &record);
   expect(record.cls == LCO_GS_RECORD_MULTI && record.channum == 128 &&
             record.export_channels == 125 && record.stride == 4,
          "the three-attribute record keeps its captured 128/125");

   /* A distance payload rides one position-adjacent quad per four-channel
    * group, and a record that carries one takes the general form: the captured
    * multi-varying numbers describe a record with no payload.  Without the
    * extra quad an eight-distance stage's second group lands on the next
    * vertex's position quad (round 176's descriptor trace: emit 0's clip
    * distances 4..7 went to 40..43, which is emit 1's position). */
   lco_gs_record_decide(2, 4, false, 3, &record);
   expect(record.cls == LCO_GS_RECORD_COMPACT && record.stride == 6 &&
             record.position_size == 3 && record.total_size == 193 &&
             record.channum == 192 && record.varying_desc_base == 128 &&
             record.position_desc_base == 32,
          "two distance groups take two payload quads, stride 6 and plane 128");
   lco_gs_record_decide(2, 4, false, 2, &record);
   expect(record.cls == LCO_GS_RECORD_COMPACT && record.stride == 5 &&
             record.position_size == 2 && record.varying_desc_base == 96,
          "one distance group takes one payload quad, stride 5 and plane 96");
   /* A wide record reserves position_quads quads per slot, so its varying plane
    * starts after all of them; the capacity stays the slot count for any
    * payload, which is what "one slot per declared vertex" means. */
   expect(lco_gs_plan_site_capacity(1, 16, false, 4) == 16 &&
             lco_gs_plan_site_capacity(1, 16, false, 8) == 16,
          "a wide record's capacity is its slot count whatever payload it "
          "carries");
   expect(lco_gs_plan_site_capacity(2, 4, false, 4) == 8 &&
             lco_gs_plan_site_capacity(2, 4, false, 8) == 8 &&
             lco_gs_plan_site_capacity(2, 4, false, 12) == 8,
          "the payload quads and the plane step out together, so the site "
          "capacity is the same for zero, one and two distance groups");

   /* The special chunk costs one stride slot and one position quad, and moves
    * the varying plane one stride slot out (64 -> 96). */
   lco_gs_record_decide(1, 24, true, 1, &record);
   expect(record.cls == LCO_GS_RECORD_COMPACT && record.channum == 128 &&
             record.export_channels == 129 && record.total_size == 129 &&
             record.stride == 4 && record.position_size == 2 &&
             record.attribute_count == 1 && record.varying_desc_base == 96 &&
             record.position_desc_base == 32,
          "a layered one-varying record is position_size 2 / stride 4 / total "
          "129");

   /* The wide window: channum is the window, the commit count is the ring
    * count, and the planes start at the cut chunk. */
   lco_gs_record_decide(1, 16, false, 1, &record);
   expect(record.cls == LCO_GS_RECORD_WIDE && record.cut == 32 &&
             record.slots == 16 && record.channum == 160 &&
             record.export_channels == 126 && record.total_size == 126 &&
             record.stride == 5 && record.position_size == 2 &&
             record.position_desc_base == 32 &&
             record.varying_desc_base == 96,
          "one varying, declared 16 is the closed dynamic window");
   lco_gs_record_decide(2, 16, false, 1, &record);
   expect(record.cls == LCO_GS_RECORD_WIDE && record.channum == 224 &&
             record.stride == 7 && record.export_channels == 127,
          "two varyings, declared 16 is the wide window, not the compact 97");
   lco_gs_record_decide(0, 64, false, 1, &record);
   expect(record.cls == LCO_GS_RECORD_WIDE && record.cut == 64 &&
             record.channum == 64 + 4 * 64 && record.stride == 10 &&
             record.position_desc_base == 64 && record.varying_desc_base == 320,
          "a position-only producer past 32 declared vertices goes wide");

   /* The wide window is refused rather than programmed when it cannot fit the
    * 4096-channel ring. */
   lco_gs_record_decide(5, 256, false, 1, &record);
   expect(record.cls == LCO_GS_RECORD_WIDE && record.channum > 4096 &&
             record.threads == 0,
          "a window past the ring is reported instead of underflowing threads");

   /* Every cell of the shape grid satisfies its class's form. */
   static const unsigned declares[] = {1, 4, 8, 9, 16, 24, 32, 33, 64, 128};
   for (unsigned varying = 0; varying <= LCO_GS_PLAN_MAX_VARYINGS; ++varying) {
      for (unsigned d = 0; d < ARRAY_SIZE(declares); ++d) {
         for (unsigned special = 0; special <= 1; ++special) {
            lco_gs_record_decide(varying, declares[d], special != 0, 1,
                                 &record);
            const bool ok =
               record.cls == LCO_GS_RECORD_WIDE
                  ? (record.channum ==
                        record.cut + 4 * (1 + varying) * record.slots &&
                     record.stride == record.channum / 32 &&
                     !(record.channum % 32) &&
                     record.total_size == record.export_channels &&
                     (record.channum > 4096 ||
                      record.export_channels ==
                         (4096 / record.channum) * (record.channum / 32) + 1))
                  : record.cls == LCO_GS_RECORD_MULTI
                       ? ((record.channum == 96 && record.total_size == 97) ||
                          (record.channum == 128 &&
                           record.total_size == 125)) &&
                            record.export_channels == record.total_size &&
                            record.position_desc_base == 32
                       : record.channum + 1 == record.total_size &&
                            record.total_size == 1 + record.stride * 32 &&
                            record.export_channels == record.total_size &&
                            record.position_desc_base == 32;
            if (!ok)
               fprintf(stderr,
                       "bad cell: vary=%u decl=%u special=%u cls=%d ch=%u "
                       "exp=%u total=%u stride=%u pos=%u attr=%u pbase=%u\n",
                       varying, declares[d], special, (int)record.cls,
                       record.channum, record.export_channels,
                       record.total_size, record.stride, record.position_size,
                       record.attribute_count, record.position_desc_base);
            expect(ok, "every record satisfies its class's form");
            expect(record.position_size >= 1 && record.attribute_count >= 1,
                   "a record always describes at least one position and one "
                   "attribute slot");
            /* The host adapter carries the same numbers. */
            struct lco_gs_host_window window;
            lco_gs_plan_host_window(varying, declares[d], 1, special != 0,
                                    &window);
            expect(window.window == record.channum &&
                      window.stride == record.stride &&
                      window.position_size == record.position_size &&
                      window.total_size == record.total_size &&
                      window.attribute_count == record.attribute_count,
                   "the host window is the decision's own numbers");
         }
      }
   }

   /* A wide record is the plan's as well: its numbers are the record decision's
    * (window, stride, export, position_size) and the plan only places channels
    * on top of them, so the two no longer disagree (the 160-against-224
    * mismatch was the window, which the decision owns now). */
   expect(lco_gs_plan_shape(2, 3, 3, 16, false, false, 4),
          "a wide record is the plan's too");
   expect(lco_gs_plan_shape(2, 3, 3, 3, false, false, 4),
          "the measured two-attribute record is the plan's");
   /* The site bound is the position plane (lco_gs_plan_site_capacity): eight
    * quads for an ordinary record (32..63, varyings at 64) and sixteen for one
    * that carries a special chunk.  A stage with more sites than its record has
    * position quads cannot use static per-site descriptors. */
   expect(lco_gs_plan_site_capacity(1, 4, false, 4) == 8,
          "an ordinary compact record addresses eight sites");
   expect(lco_gs_plan_site_capacity(1, 24, true, 4) == 16,
          "a special-chunk compact record addresses sixteen");
   expect(lco_gs_plan_site_capacity(1, 24, false, 4) == 24,
          "a wide record addresses as many sites as it has slots");

   /* The plan publishes the record's *commit* count, not its window, and the
    * two coincide only for the compact class.  A wide record's ring packs
    * floor(4096/window) windows, so the 224-channel window of a declared-18,
    * one-varying record commits 127: publishing channum + 1 (225) is what kept
    * that shape from rendering at all (round 371), and the captured
    * multi-varying records commit 97 of 96 and 125 of 128 the same way. */
   for (unsigned varying = 0; varying <= LCO_GS_PLAN_MAX_VARYINGS; ++varying) {
      for (unsigned d = 0; d < ARRAY_SIZE(declares); ++d) {
         for (unsigned special = 0; special <= 1; ++special) {
            struct lco_gs_plan plan;
            lco_gs_plan_init(&plan, varying, 1, declares[d], special != 0, 4, 0);
            lco_gs_record_decide(varying,
                                 declares[d], special != 0, 1, &record);
            if (plan.export_channels != record.export_channels)
               fprintf(stderr,
                       "bad export: vary=%u decl=%u special=%u plan=%u rec=%u "
                       "channum=%u\n",
                       varying, declares[d], special, plan.export_channels,
                       record.export_channels, record.channum);
            expect(plan.export_channels == record.export_channels,
                   "the plan commits the record's own channel count");
            /* A wide record's commit count is its ring count, which is never
             * the window + 1 (the two-attribute captured record does commit
             * 97 of 96, so the compact/multi classes are not distinguished
             * here). */
            expect(record.cls != LCO_GS_RECORD_WIDE ||
                      record.channum > 4096 ||
                      record.export_channels != record.channum + 1,
                   "a wide record commits its ring count, not its window + 1");
         }
      }
   }
}

/* Exercise the former eight-entry point-header table at and past its end.
 * Selection, allocation and packing must work for every admitted site count.
 */
void
test_gs_point_header_boundary(void)
{
   const unsigned counts[] = {8, 9, 12, 13, 16};
   for (unsigned k = 0; k < ARRAY_SIZE(counts); ++k) {
      const unsigned sites = counts[k];
      nir_builder b = nir_builder_init_simple_shader(
          MESA_SHADER_GEOMETRY, &lco_nir_options, "point header boundary");
      b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
      b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
      b.shader->info.gs.vertices_in = 1;
      b.shader->info.gs.vertices_out = sites;
      b.shader->info.gs.invocations = 1;
      b.shader->info.gs.active_stream_mask = 1;
      for (unsigned e = 0; e < sites; ++e) {
         nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                          .write_mask = 0xf, .src_type = nir_type_float32,
                          .io_semantics.location = VARYING_SLOT_POS);
         nir_emit_vertex(&b, 0);
      }
      struct lco_program program = {0};
      char error[160] = {0};
      expect(lco_select_program(b.shader, NULL, &program, error,
                                sizeof(error)) == LCO_SUCCESS,
             "select all admitted point-header site counts");
      unsigned headers = 0;
      for (size_t b = 0; b < program.block_count; ++b) {
         const struct lco_block *block = program.blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            const struct lco_instr *ins = block->instructions[i];
            if (ins->opcode != LCO_OPCODE_SIOWRROT_IMM || ins->num_srcs != 5 ||
                ins->srcs[4].value != 0 || ins->srcs[0].kind != LCO_INDEX_FIXED)
               continue;
            ++headers;
            bool count_written = false;
            for (size_t j = 0; j < i; ++j) {
               const struct lco_instr *mov = block->instructions[j];
               if ((mov->opcode == LCO_OPCODE_V_MOV_IMM_B32 ||
                    mov->opcode == LCO_OPCODE_V_MOV_B32) &&
                   mov->num_defs == 1 &&
                   mov->defs[0].value == ins->srcs[0].value &&
                   mov->defs[0].kind == ins->srcs[0].kind &&
                   mov->num_srcs == 1 &&
                   mov->srcs[0].kind == LCO_INDEX_CONSTANT)
                  count_written = mov->srcs[0].value == sites;
            }
            expect(count_written,
                   "point header carries the invocation's emit count");
         }
      }
      expect(headers == 1, "one header is committed for each point invocation");
      struct lco_binary binary;
      expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS,
             "allocate and encode the point header at the boundary");
      lco_binary_finish(&binary);
      lco_program_finish(&program);
      ralloc_free(b.shader);
   }
}

void
test_gs_plan_preserves_shader_shape(void)
{
   struct lco_gs_plan plan;
   struct lco_gs_record record;
   lco_gs_plan_init(&plan, 1, 49, 49, false, 4, 0);
   expect(plan.emits == 49,
          "static site counts are not clamped to an unrelated array bound");
   /* Separate branches can contribute more CFG sites than max_vertices. */
   lco_gs_plan_init(&plan, 1, 10, 4, false, 4, 0);
   lco_gs_record_decide(1, 4, false, 1, &record);
   expect(plan.max_emits == 4 && plan.channels == record.channum &&
              plan.varying_descriptor_base == record.varying_desc_base,
          "CFG site count cannot silently change the shader's record class");
}

void
test_gs_emit_preheader_phi_edges(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options, "emit before a loop header");
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *one = nir_imm_int(&b, 1);
   for (unsigned e = 0; e < 2; ++e) {
      nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), zero,
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics.location = VARYING_SLOT_POS);
      nir_emit_vertex(&b, 0);
   }
   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *i = nir_phi_instr_create(b.shader);
   nir_def_init(&i->instr, &i->def, 1, 32);
   nir_phi_instr_add_src(i, nir_loop_predecessor_block(loop), zero);
   nir_builder_instr_insert(&b, &i->instr);
   nir_if *stop = nir_push_if(&b, nir_ige(&b, &i->def, one));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, stop);
   nir_def *next = nir_iadd(&b, &i->def, one);
   nir_phi_src *back = nir_phi_instr_add_src(
      i, nir_cursor_current_block(b.cursor), next);
   list_addtail(&back->src.use_link, &next->uses);
   nir_pop_loop(&b, loop);
   nir_store_output(&b, nir_vec4(&b, nir_i2f32(&b, &i->def),
                                nir_imm_float(&b, 0), nir_imm_float(&b, 0),
                                nir_imm_float(&b, 1)), zero,
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_emit_vertex(&b, 0);
   nir_end_primitive(&b, 0);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS, "select emit followed by a scalar loop");
   struct lco_cfg cfg = {0};
   expect(lco_cfg_build(&program, &cfg) && cfg.resolvable,
          "resolve the selected geometry CFG");
   unsigned checked = 0;
   for (unsigned bi = 0; bi < program.block_count; ++bi) {
      struct lco_block *block = program.blocks[bi];
      for (unsigned n = 0; n < block->instruction_count; ++n) {
         struct lco_instr *phi = block->instructions[n];
         if (phi->opcode != LCO_OPCODE_P_PHI)
            continue;
         for (unsigned e = 0; e < phi->num_srcs; ++e) {
            const struct lco_block *pred =
               program.blocks[cfg.preds[cfg.pred_start[bi] + e]];
            const struct lco_instr *advance = NULL;
            for (unsigned j = 0; j < pred->instruction_count; ++j)
               if (pred->instructions[j]->opcode == LCO_OPCODE_S_ADD_IMM_I32)
                  advance = pred->instructions[j];
            if (advance) {
               expect(phi->srcs[e].kind == LCO_INDEX_TEMP &&
                         phi->srcs[e].value == advance->defs[0].value,
                      "loop back edge carries the increment after emit splitting");
               ++checked;
            } else {
               expect(phi->srcs[e].kind == LCO_INDEX_CONSTANT &&
                         phi->srcs[e].value == 0,
                      "emit continuation initializes the loop counter");
            }
         }
      }
   }
   expect(checked == 1, "exercise one loop back edge after geometry emission");
   lco_cfg_finish(&cfg);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_gs_window_preserves_constant_root(void)
{
   nir_builder b =
       nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY, &lco_nir_options,
                                      "geometry constant-root lifetime");
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 5;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   for (unsigned e = 0; e < 5; ++e) {
      nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4 * e),
                                          .range = 20);
      nir_store_output(&b,
                       nir_vec4(&b, x, nir_imm_float(&b, 0),
                                nir_imm_float(&b, 0), nir_imm_float(&b, 1)),
                       nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics.location = VARYING_SLOT_POS);
      nir_emit_vertex(&b, 0);
   }
   nir_end_primitive(&b, 0);
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
              LCO_SUCCESS,
          "select uniform loads interleaved with geometry emits");
   unsigned loads = 0;
   for (size_t b = 0; b < program.block_count; ++b) {
      const struct lco_block *block = program.blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            expect(def.kind != LCO_INDEX_FIXED ||
                       def.reg_class != LCO_REG_SGPR ||
                       def.value < LCO_ABI_CONST_ROOT_LO ||
                       def.value > LCO_ABI_CONST_ROOT_LO + 1,
                   "window maintenance cannot overwrite the constant-root "
                   "address");
         }
         for (unsigned a = 0; a < instr->num_srcs; ++a) {
            const struct lco_index src = instr->srcs[a];
            loads += src.kind == LCO_INDEX_FIXED &&
                     src.reg_class == LCO_REG_SGPR &&
                     src.value == LCO_ABI_CONST_ROOT_LO;
         }
      }
   }
   expect(loads > 0, "the regression actually consumes the ABI constant root");
   struct lco_binary binary;
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS,
          "allocate and encode the preserved-root geometry program");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_gs_linked_zero_distance_payload(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options, "linked zero distance payload");
   b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 1;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   b.shader->info.clip_distance_array_size = 8;
   nir_def *position = nir_load_per_vertex_input(
      &b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .io_semantics.location = VARYING_SLOT_POS);
   for (unsigned e = 0; e < 3; ++e) {
      nir_store_output(&b, position, nir_imm_int(&b, 0),
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics.location = VARYING_SLOT_POS);
      nir_store_output(&b, nir_imm_vec4(&b, 1, 1, 1, 1), nir_imm_int(&b, 0),
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics.location = VARYING_SLOT_CLIP_DIST0);
      nir_store_output(&b, nir_imm_vec4(&b, 1, 1, 1, 1), nir_imm_int(&b, 0),
                       .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics.location = VARYING_SLOT_CLIP_DIST1);
      nir_emit_vertex(&b, 0);
   }
   struct lco_compile_options options = {
      .abi.producer_distance_valid = true,
   };
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select a GS that creates distances absent from its input");
   unsigned reads = 0;
   for (size_t b = 0; b < program.block_count; ++b) {
      struct lco_block *block = program.blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         if (instr->opcode != LCO_OPCODE_SIORDROT_ID_C4)
            continue;
         ++reads;
         expect(instr->srcs[3].kind == LCO_INDEX_CONSTANT &&
                   instr->srcs[3].value == 12,
                "GS output distances do not widen the linked input window");
      }
   }
   expect(reads > 0, "the test consumes the geometry input ring");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}
