/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

/* Geometry-shader selection tests, moved out of test_lco.c (F-CLN-11). */

#include "instruction_selection/lco_gs_plan.h"
#include "instruction_selection/lco_instruction_selection.h"

#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_eval.h"
#include "lco_compiler.h"
#include "lco_compile.h"
#include "lco_gather.h"
#include "lco_isel.h"
#include "lco_nir_internal.h"
#include "lco_pack.h"
#include "lco_passes.h"
#include "lco_post_ra_liveness.h"
#include "lco_streamout.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_xfb_info.h"
#include "util/ralloc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lco_test_util.h"
#include "lco_test_shared.h"

void
test_gs_invocation_input(void)
{
   const struct {
      unsigned invocations;
      bool primitive_id;
   } cases[] = {{1, false}, {2, false}, {2, true}};
   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_GEOMETRY, &lco_nir_options, "geometry invocation ID");
      b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
      b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
      b.shader->info.gs.vertices_in = b.shader->info.gs.vertices_out = 1;
      b.shader->info.gs.active_stream_mask = 1;
      b.shader->info.gs.invocations = cases[c].invocations;
      nir_def *id = nir_i2f32(&b, nir_load_invocation_id(&b));
      nir_def *primitive = cases[c].primitive_id ? nir_i2f32(&b, nir_load_primitive_id(&b)) : id;
      nir_store_output(&b, nir_vec4(&b, id, primitive, id, nir_imm_float(&b, 1)),
                       nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics.location = VARYING_SLOT_POS);
      nir_emit_vertex(&b, 0);
      nir_end_primitive(&b, 0);

      struct lco_program program = {0};
      char error[160] = {0};
      expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) == LCO_SUCCESS,
             error[0] ? error : "select the invocation-dependent position");
      unsigned captures = 0;
      const unsigned invocation_vgpr = cases[c].primitive_id ? 2 : 1;
      const struct lco_block *entry = program.blocks[0];
      for (size_t i = 0; i < entry->instruction_count; ++i) {
         const struct lco_instr *instr = entry->instructions[i];
         if (instr->opcode == LCO_OPCODE_V_MOV_B32 &&
             instr->srcs[0].kind == LCO_INDEX_FIXED &&
             instr->srcs[0].reg_class == LCO_REG_VGPR && instr->srcs[0].value == invocation_vgpr)
            ++captures;
      }
      expect(captures == (cases[c].invocations > 1),
             "GS captures the invocation ID after the enabled primitive ID");
      lco_program_finish(&program);
      ralloc_free(b.shader);
   }
}

void
test_gs_dynamic_three_emit_fallback(void)
{
   /* Both emit routes support this strip. The driver consumes the dynamic
    * flag alongside the binary, including when a request nests compilation. */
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

   setenv("LOONG_GS_EXPORT_SIZE", "32", 1);
   struct lco_binary reference = {0};
   nir_shader *input = nir_shader_clone(NULL, b.shader);
   expect(lco_compile_shader_nir(input, NULL, &reference) == LCO_SUCCESS &&
             reference.info.gs_uniform_emit && reference.info.gs_record.total_size == 32 &&
             reference.code_size,
          "compile the dynamic three-vertex strip");
   ralloc_free(input);
   const uint32_t dynamic_key = lco_codegen_fingerprint();

   setenv("LOONG_GS_EXPORT_SIZE", "0x20", 1);
   struct lco_flag_scope request;
   expect(lco_flag_scope_begin(&request), "begin a dynamic geometry request");
   setenv("LOONG_GS_EXPORT_SIZE", "16", 1);
   struct lco_binary nested = {0};
   input = nir_shader_clone(NULL, b.shader);
   expect(lco_compile_shader_nir(input, NULL, &nested) == LCO_SUCCESS &&
             nested.info.gs_uniform_emit && nested.info.gs_record.total_size == 32 &&
             nested.code_size == reference.code_size &&
             !memcmp(nested.code, reference.code, reference.code_size) &&
             lco_codegen_fingerprint() == dynamic_key,
          "equivalent options reproduce the captured dynamic binary and key");
   ralloc_free(input);
   lco_binary_finish(&nested);
   lco_flag_scope_end(&request);

   struct lco_binary next = {0};
   expect(lco_compile_shader_nir(b.shader, NULL, &next) == LCO_SUCCESS &&
             next.info.gs_uniform_emit && next.info.gs_record.total_size == 16 &&
             lco_codegen_fingerprint() != dynamic_key,
          "the next dynamic shader publishes its new launch record size and cache identity");
   lco_binary_finish(&reference);
   lco_binary_finish(&next);
   ralloc_free(b.shader);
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

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(over.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS &&
             program.geometry_emit_sites == 17,
          "seventeen emission sites select through the runtime counter");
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

   b.shader->info.gs.vertices_out = LCO_GS_DYNAMIC_MAX_VERTICES + 1;
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
          "a declaration beyond the runtime vertex capacity is rejected");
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
test_gs_compatibility_outputs(void)
{
   static const gl_varying_slot slots[] = {
      VARYING_SLOT_COL0, VARYING_SLOT_COL1,
      VARYING_SLOT_BFC0, VARYING_SLOT_BFC1, VARYING_SLOT_FOGC,
      VARYING_SLOT_TEX0, VARYING_SLOT_TEX7,
   };
   for (unsigned s = 0; s < ARRAY_SIZE(slots); ++s) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_GEOMETRY, &lco_nir_options, "GS compatibility output");
      b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
      b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
      b.shader->info.gs.vertices_in = 1;
      b.shader->info.gs.vertices_out = 3;
      b.shader->info.gs.invocations = 1;
      b.shader->info.gs.active_stream_mask = 1;
      for (unsigned e = 0; e < 3; ++e) {
         nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1),
                          nir_imm_int(&b, 0), .write_mask = 0xf,
                          .src_type = nir_type_float32,
                          .io_semantics.location = VARYING_SLOT_POS);
         nir_store_output(&b, nir_imm_vec4(&b, 1, 0, 0, 1),
                          nir_imm_int(&b, 0), .write_mask = 0xf,
                          .src_type = nir_type_float32,
                          .io_semantics.location = slots[s]);
         nir_store_output(&b, nir_imm_vec4(&b, 0, 1, 0, 1),
                          nir_imm_int(&b, 0), .write_mask = 0xf,
                          .src_type = nir_type_float32,
                          .io_semantics.location = VARYING_SLOT_VAR0);
         nir_emit_vertex(&b, 0);
      }
      nir_end_primitive(&b, 0);
      nir_shader_gather_info(b.shader, b.impl);
      struct lco_program program = {0};
      char error[160] = {0};
      const enum lco_status status =
         lco_select_program(b.shader, NULL, &program, error, sizeof(error));
      expect(status == LCO_SUCCESS,
             "select compatibility and generic GS outputs together");
      if (status == LCO_SUCCESS) {
         const struct lco_varying_layout *layout = &program.varying_outputs;
         expect(layout->slots ==
                   (BITFIELD64_BIT(slots[s]) | VARYING_BIT_VAR(0)) &&
                   layout->bases[slots[s]] != layout->bases[VARYING_SLOT_VAR0],
                "compatibility and generic outputs occupy distinct attributes");
         expect(program.gs_record_valid &&
                   program.gs_record_attribute_count == 2,
                "compatibility and generic outputs share the dense record ABI");
         struct lco_binary binary = {0};
         expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS,
                "allocate and encode the compatibility output record");
         lco_binary_finish(&binary);
      }
      lco_program_finish(&program);
      ralloc_free(b.shader);
   }
}

/* Vertex-major reductions must not force all six 128-component inputs to
 * coexist in VGPRs. This also exercises channel immediates beyond 64.
 */
void
test_gs_large_input_reductions(void)
{
   const nir_op ops[] = {nir_op_iand, nir_op_ior, nir_op_ixor};
   for (unsigned op = 0; op < ARRAY_SIZE(ops); ++op) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_GEOMETRY, lco_get_nir_options(MESA_SHADER_GEOMETRY),
         "GS six-vertex input pressure");
      b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES_ADJACENCY;
      b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
      b.shader->info.gs.vertices_in = 6;
      b.shader->info.gs.vertices_out = 1;
      b.shader->info.gs.invocations = 1;
      b.shader->info.gs.active_stream_mask = 1;
      nir_def *result = nir_imm_bool(&b, ops[op] == nir_op_iand);
      for (unsigned v = 0; v < 6; ++v) {
         for (unsigned q = 0; q < 32; ++q) {
            nir_def *value = nir_load_per_vertex_input(
               &b, 4, 32, nir_imm_int(&b, v), nir_imm_int(&b, 0),
               .io_semantics.location = VARYING_SLOT_VAR0 + q);
            for (unsigned c = 0; c < 4; ++c) {
               nir_def *equal = nir_feq(&b, nir_channel(&b, value, c),
                                       nir_imm_float(&b, v * 1000 + q * 4 + c + 1));
               result = nir_build_alu2(&b, ops[op], result, equal);
            }
         }
      }
      nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1),
                       nir_imm_int(&b, 0), .write_mask = 0xf,
                       .io_semantics.location = VARYING_SLOT_POS);
      nir_store_output(&b, nir_vec4(&b, nir_b2f32(&b, result),
                                   nir_imm_float(&b, 0), nir_imm_float(&b, 0),
                                   nir_imm_float(&b, 1)),
                       nir_imm_int(&b, 0), .write_mask = 0xf,
                       .io_semantics.location = VARYING_SLOT_VAR0);
      nir_emit_vertex(&b, 0);
      nir_end_primitive(&b, 0);
      nir_shader_gather_info(b.shader, b.impl);
      struct lco_program program = {0};
      char error[160] = {0};
      expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
                LCO_SUCCESS,
             "select a complete GS input reduction");
      nir_validate_shader(b.shader, "after GS input scheduling");
      const struct lco_index separator = lco_fixed(LCO_REG_VGPR,
                                                    LCO_GS_DYN_SEP_VGPR);
      unsigned separator_reads = 0;
      for (unsigned block = 0; block < program.block_count; ++block) {
         const struct lco_block *body = program.blocks[block];
         for (size_t i = 1; i < body->instruction_count; ++i) {
            const struct lco_instr *read = body->instructions[i];
            if (read->opcode != LCO_OPCODE_SIORDROT_ID_C4 ||
                !lco_post_ra_same_register(read->defs[3], separator))
               continue;
            const struct lco_instr *save = body->instructions[i - 1];
            const struct lco_instr *restore = NULL;
            for (size_t j = i + 1; !restore && j < body->instruction_count; ++j) {
               const struct lco_instr *next = body->instructions[j];
               for (unsigned d = 0; d < next->num_defs; ++d)
                  if (lco_post_ra_same_register(next->defs[d], separator))
                     restore = next;
            }
            ++separator_reads;
            expect(save->opcode == LCO_OPCODE_V_MOV_B32 &&
                      lco_post_ra_same_register(save->srcs[0], separator) &&
                      restore && restore->opcode == LCO_OPCODE_V_MOV_B32 &&
                      lco_post_ra_same_register(restore->defs[0], separator) &&
                      save->defs[0].kind == LCO_INDEX_TEMP &&
                      restore->srcs[0].kind == LCO_INDEX_TEMP &&
                      restore->srcs[0].value == save->defs[0].value,
                   "preserve the separator across a streaming SIO0 read");
         }
      }
      expect(separator_reads > 0, "stream input through the separator quad");
      struct lco_binary binary;
      expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS,
             "allocate and encode six full input vertices without spilling");
      lco_binary_finish(&binary);
      lco_program_finish(&program);
      ralloc_free(b.shader);
   }
}

void
test_gs_distance_input_read_dedup(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options,
      "GS distance input reads share SIO quads");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES_ADJACENCY;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 6;
   b.shader->info.gs.vertices_out = 1;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   b.shader->info.clip_distance_array_size = 8;

   nir_def *sum = nir_imm_float(&b, 0.0f);
   for (unsigned vertex = 0; vertex < 6; ++vertex) {
      for (unsigned distance = 0; distance < 8; ++distance) {
         nir_def *value = nir_load_per_vertex_input(
            &b, 1, 32, nir_imm_int(&b, vertex), nir_imm_int(&b, 0));
         nir_intrinsic_instr *load = nir_def_as_intrinsic(value);
         nir_intrinsic_set_component(load, distance % 4);
         nir_io_semantics semantics = {
            .location = (gl_varying_slot)(VARYING_SLOT_CLIP_DIST0 +
                                          distance / 4),
            .num_slots = 1,
         };
         nir_intrinsic_set_io_semantics(load, semantics);
         nir_intrinsic_set_range(load, 1);
         sum = nir_fadd(&b, sum, value);
      }
   }
   nir_store_output(
      &b, nir_vec4(&b, sum, nir_imm_float(&b, 0.0f),
                   nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)),
      nir_imm_int(&b, 0), .write_mask = 0xf,
      .io_semantics.location = VARYING_SLOT_POS);
   nir_emit_vertex(&b, 0);
   nir_end_primitive(&b, 0);
   nir_shader_gather_info(b.shader, b.impl);

   const struct lco_compile_options options = {
      .abi = {
         .producer_clip_count = 8,
         .producer_distance_payload = 8,
         .producer_distance_valid = true,
      },
   };
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          error[0] ? error : "select all per-vertex distance inputs");
   unsigned reads = 0;
   bool separator_initialized = false;
   for (unsigned block = 0; block < program.block_count; ++block) {
      for (size_t i = 0; i < program.blocks[block]->instruction_count; ++i) {
         const struct lco_instr *instr = program.blocks[block]->instructions[i];
         if (instr->opcode == LCO_OPCODE_SIORDROT_ID_C4) {
            ++reads;
            expect(!separator_initialized,
                   "read SIO0 quads before seeding the separator");
         } else if (instr->opcode == LCO_OPCODE_V_MOV_IMM_B32 &&
                    instr->defs[0].kind == LCO_INDEX_FIXED &&
                    instr->defs[0].reg_class == LCO_REG_VGPR &&
                    instr->defs[0].value == LCO_GS_DYN_SEP_VGPR &&
                    instr->srcs[0].kind == LCO_INDEX_CONSTANT &&
                    instr->srcs[0].value == 0) {
            separator_initialized = true;
         }
      }
   }
   expect(reads == 12,
          "six vertices read two distance quads once each");
   expect(separator_initialized, "seed the separator for the first emit");
   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS,
          "encode unique SIO reads for scalar distance inputs");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_gs_large_static_emit_indices(void)
{
   const enum mesa_prim prims[] = {MESA_PRIM_POINTS, MESA_PRIM_TRIANGLE_STRIP};
   for (unsigned p = 0; p < ARRAY_SIZE(prims); ++p) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_GEOMETRY, lco_get_nir_options(MESA_SHADER_GEOMETRY),
         "GS static emit indices beyond inline constants");
      b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
      b.shader->info.gs.output_primitive = prims[p];
      b.shader->info.gs.vertices_in = 1;
      b.shader->info.gs.vertices_out = 128;
      b.shader->info.gs.invocations = 1;
      b.shader->info.gs.active_stream_mask = 1;
      for (unsigned i = 0; i < 128; ++i) {
         nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1),
                          nir_imm_int(&b, 0), .write_mask = 0xf,
                          .io_semantics.location = VARYING_SLOT_POS);
         nir_store_output(&b, nir_imm_vec4(&b, 0, 1, 0, 1),
                          nir_imm_int(&b, 0), .write_mask = 0xf,
                          .io_semantics.location = VARYING_SLOT_VAR0);
         nir_emit_vertex(&b, 0);
      }
      nir_end_primitive(&b, 0);
      struct lco_program program = {0};
      char error[160] = {0};
      expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
                LCO_SUCCESS,
             "select 128 static geometry emits");
      /* The 128 cut channels precede two contiguous vec4 planes. Every
       * component of each vertex must have its own immediate destination. */
      bool written[2 * 128 * 4] = {0};
      for (unsigned block = 0; block < program.block_count; block++) {
         struct lco_block *bb = program.blocks[block];
         for (unsigned i = 0; i < bb->instruction_count; i++) {
            const struct lco_instr *instr = bb->instructions[i];
            if (instr->opcode != LCO_OPCODE_SIOWRROT_IMM || instr->srcs[3].value != 0x80)
               continue;
            unsigned channel = instr->srcs[4].value - 128;
            expect(channel < ARRAY_SIZE(written) && !written[channel],
                   "static position and varying channels are distinct");
            written[channel] = true;
         }
      }
      for (unsigned channel = 0; channel < ARRAY_SIZE(written); channel++)
         expect(written[channel], "every static vertex payload channel is written");
      struct lco_binary binary;
      expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS,
             "encode every static emit ordinal through 127");
      lco_binary_finish(&binary);
      lco_program_finish(&program);
      ralloc_free(b.shader);
   }
}

/* A position-only compact record has eight static slots even though the
 * emitter bookkeeping can represent sixteen sites. Conditional middle emits
 * also make the final segment's invocation ordinal depend on the input.
 */
void
test_gs_position_only_route_capacity(void)
{
   const struct {
      unsigned count;
      bool uniform;
   } cases[] = {{8, false}, {9, false}, {12, false}, {12, true}, {16, false}};
   for (unsigned variant = 0; variant < ARRAY_SIZE(cases); ++variant) {
      const unsigned count = cases[variant].count;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_GEOMETRY, lco_get_nir_options(MESA_SHADER_GEOMETRY),
         "GS position-only static capacity");
      b.shader->info.gs.input_primitive = MESA_PRIM_POINTS;
      b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
      b.shader->info.gs.vertices_in = 1;
      b.shader->info.gs.vertices_out = count;
      b.shader->info.gs.invocations = 1;
      b.shader->info.gs.active_stream_mask = 1;
      nir_def *middle = cases[variant].uniform
         ? nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4)
         : nir_load_per_vertex_input(
              &b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
              .io_semantics.location = VARYING_SLOT_VAR0);
      nir_if *conditional = NULL;
      for (unsigned emit = 0; emit < count; ++emit) {
         if (count == 12 && emit == 4)
            conditional = nir_push_if(&b, nir_flt_imm(&b, middle, 0.5f));
         if (count == 12 && emit == 8)
            nir_pop_if(&b, conditional);
         nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1),
                          nir_imm_int(&b, 0), .write_mask = 0xf,
                          .io_semantics.location = VARYING_SLOT_POS);
         nir_emit_vertex(&b, 0);
         if (emit % 4 == 3)
            nir_end_primitive(&b, 0);
      }
      nir_shader_gather_info(b.shader, b.impl);
      lco_preprocess_nir(b.shader);
      struct lco_program program = {0};
      char error[160] = {0};
      enum lco_status status = lco_select_program(
         b.shader, NULL, &program, error, sizeof(error));
      if (status != LCO_SUCCESS)
         fprintf(stderr, "position-only count=%u: %s\n", count, error);
      expect(status == LCO_SUCCESS,
             "select position-only output at the static capacity boundary");
      expect(program.geometry_static_emit == (count != 12) &&
             program.geometry_uniform_emit == (count != 12 || cases[variant].uniform),
             "conditional emits can be wave-uniform without a static count");
      const unsigned position_slots = ALIGN_POT(count, 8);
      expect(program.gs_record_window == (count <= 8 ? 96 : 32 + 4 * position_slots) &&
             program.gs_record_threads <= 31,
             "the SIO1 window covers every declared position");
      if (count == 12)
         expect(program.geometry_emit_sites == 0 &&
                program.geometry_xfb_record_span == count,
                "conditional sites cannot shorten a dynamic invocation's XFB span");
      struct lco_binary binary;
      status = lco_compile_program(&program, NULL, &binary);
      if (status != LCO_SUCCESS)
         fprintf(stderr, "position-only encoding count=%u: %s\n", count,
                 binary.error);
      expect(status == LCO_SUCCESS,
             "encode position-only output with conditional middle emits");
      lco_binary_finish(&binary);
      lco_program_finish(&program);
      ralloc_free(b.shader);
   }
}
