/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* NIR preprocessing and lowering tests. */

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
test_switch_series_and_late_width(void)
{
   enum { wrappers = 80 };
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "independent switch exits");
   b.shader->info.workgroup_size[0] = LCO_EVAL_LANES;
   nir_def *x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   for (unsigned i = 0; i < wrappers; ++i) {
      nir_loop *loop = nir_push_loop(&b);
      nir_if *early = nir_push_if(&b, nir_ieq_imm(&b, x, i));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, early);
      nir_store_ssbo(&b, x, nir_imm_int(&b, 0), nir_imm_int(&b, i * 4),
                     .align_mul = 4, .write_mask = 1);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, loop);
   }
   nir_validate_shader(b.shader, "long switch series");
   expect(lco_nir_flatten_switch_loops(b.impl) == wrappers,
          "each successful rewrite removes exactly one of the eighty loops");
   expect(lco_nir_flatten_switch_loops(b.impl) == 0, "the rewritten CFG is stable");
   nir_validate_shader(b.shader, "flattened switch series");
   ralloc_free(b.shader);

   b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &lco_nir_options,
                                      "late signed byte compare");
   b.shader->info.workgroup_size[0] = LCO_EVAL_LANES;
   expect(lco_preprocess_nir(b.shader), "preprocess before the late specialization");
   b.cursor = nir_after_impl(b.impl);
   x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *byte = nir_u2u8(&b, nir_iadd_imm(&b, x, 126));
   nir_def *less = nir_ilt(&b, byte, nir_imm_intN_t(&b, 0, 8));
   nir_store_ssbo(&b, nir_b2i32(&b, less), nir_imm_int(&b, 0), nir_ishl_imm(&b, x, 2),
                  .align_mul = 4, .write_mask = 1);
   nir_validate_shader(b.shader, "late narrow comparison");
   struct lco_binary binary = {0};
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS && binary.code_size,
          binary.error);
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            expect(alu->op != nir_op_ilt || alu->src[0].src.ssa->bit_size == 32,
                   "the selector receives a widened signed compare");
         }
      }
   }
   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) == LCO_SUCCESS,
          error);
   struct lco_eval state;
   lco_eval_init(&state, 0);
   for (unsigned i = 0; i < ARRAY_SIZE(state.memory); ++i)
      state.memory[i] = UINT32_MAX;
   for (unsigned i = 0; i < LCO_EVAL_LANES; ++i)
      state.vgpr[0][i] = i;
   expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
   for (unsigned i = 0; i < ARRAY_SIZE(state.memory); ++i) {
      uint32_t expected = i < LCO_EVAL_LANES ? (i >= 2) : UINT32_MAX;
      expect(state.memory[i] == expected, "the late compare preserves the signed byte boundary");
   }
   lco_program_finish(&program);
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

static void
check_target_binary(enum lco_status status, const struct lco_binary *binary,
                    bool supported, const char *entry)
{
   if (supported)
      expect(status == LCO_SUCCESS && binary->code && binary->code_size &&
                lco_target_is_lg200(binary->info.target),
             entry);
   else
      expect(status == LCO_ERROR_UNSUPPORTED && binary->status == status &&
                binary->failure == LCO_FAILURE_UNSUPPORTED &&
                !binary->code && !binary->code_size,
             entry);
}

static void
init_target_test_program(struct lco_program *program)
{
   lco_program_init(program, MESA_SHADER_FRAGMENT);
   struct lco_builder builder =
      lco_builder_init(program, lco_program_create_block(program));
   expect(lco_build_exit(&builder), "create a valid machine program");
}

static void
check_target_request(struct lco_target_id target, bool supported)
{
   const enum lco_status expected = supported ? LCO_SUCCESS : LCO_ERROR_UNSUPPORTED;
   const struct lco_compile_options options = {
      .target = target, .validate_ir = true,
   };
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "target admission");
   lco_preprocess_nir(b.shader);
   struct lco_program selected = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, &options, &selected, error,
                             sizeof(error)) == expected,
          "direct selection checks the requested target");
   lco_program_finish(&selected);
   struct lco_binary binary;
   enum lco_status status = lco_compile_shader_nir(b.shader, &options, &binary);
   check_target_binary(status, &binary, supported, "NIR target admission");
   if (supported)
      expect(binary.info.stage == MESA_SHADER_FRAGMENT, "fragment stage launch identity");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);

   struct lco_program program;
   init_target_test_program(&program);
   expect(lco_pipeline_run_pass(&program, &options, "optimize", error,
                                sizeof(error)) == expected,
          "a standalone pass checks the requested target");
   lco_program_finish(&program);
   init_target_test_program(&program);
   status = lco_compile_program(&program, &options, &binary);
   check_target_binary(status, &binary, supported, "machine program target admission");
   lco_binary_finish(&binary);
   lco_program_finish(&program);

   const struct lco_streamout_options streamout = {
      .payload_offset = 0xf00, .slot2_offset = 0x20, .control_offset = 0xf80,
      .target = target,
   };
   status = lco_compile_streamout(&streamout, &binary);
   check_target_binary(status, &binary, supported, "streamout target admission");
   lco_binary_finish(&binary);
}

void
test_compile_target(void)
{
   const struct lco_target_id lg200 = LCO_LG200_TARGET_INIT;
   check_target_request((struct lco_target_id){0}, true);
   check_target_request(lg200, true);

   struct lco_target_id unknown = lg200;
   unknown.generation++;
   check_target_request(unknown, false);
   unknown = lg200;
   unknown.revision++;
   check_target_request(unknown, false);
   unknown = lg200;
   unknown.isa_schema++;
   check_target_request(unknown, false);
   unknown = lg200;
   unknown.abi_version++;
   check_target_request(unknown, false);
}

static void
check_bitfield_nir(bool full_width)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO bitfield results");
   nir_def *buffer = nir_imm_int(&b, 0);
   nir_def *inputs[4];
   unsigned count = full_width ? 2 : 4;
   for (unsigned i = 0; i < count; ++i)
      inputs[i] = nir_load_ssbo(&b, 1, 32, buffer, nir_imm_int(&b, (4 + i) * 4),
                                .align_mul = 4);
   nir_def *offset = full_width ? nir_imm_int(&b, 0) : inputs[2];
   nir_def *width = full_width ? nir_imm_int(&b, 32) : inputs[3];
   nir_def *result[] = {
      nir_ubitfield_extract(&b, inputs[0], offset, width),
      nir_ibitfield_extract(&b, inputs[0], offset, width),
      nir_bitfield_insert(&b, inputs[0], inputs[1], offset, width),
   };
   for (unsigned i = 0; i < ARRAY_SIZE(result); ++i)
      nir_store_ssbo(&b, result[i], buffer, nir_imm_int(&b, i * 4),
                     .write_mask = 1, .align_mul = 4);

   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS, error);
   struct lco_binary binary;
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
   const struct { uint32_t base, insert; unsigned offset, width; } cases[] = {
      {0x80000015, 0xf3045a6c, 0, 0}, {0x9ce43210, 0x9542bac7, 4, 12},
      {0x73123456, 0xebcd4095, 24, 8}, {0x80000001, 0, 31, 1},
      {0xbfffffff, UINT32_MAX, 1, 31},
   };
   for (unsigned n = 0; n < ARRAY_SIZE(cases); ++n) {
      unsigned off = full_width ? 0 : cases[n].offset;
      unsigned bits = full_width ? 32 : cases[n].width;
      uint32_t mask = (UINT64_C(1) << bits) - 1;
      uint32_t field = (cases[n].base >> off) & mask;
      uint32_t sign = bits ? 1u << (bits - 1) : 0;
      uint32_t expected[] = {
         field, (field & sign) ? field | ~mask : field,
         (cases[n].base & ~(mask << off)) | ((cases[n].insert & mask) << off),
      };
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.memory[4] = cases[n].base;
      state.memory[5] = cases[n].insert;
      state.memory[6] = off;
      state.memory[7] = bits;
      for (unsigned i = 0; i < ARRAY_SIZE(expected); ++i)
         state.memory[i] = ~expected[i];
      bool ran = lco_eval_run(&program, &state);
      expect(ran, lco_eval_unsupported_name(&state));
      for (unsigned i = 0; i < ARRAY_SIZE(expected); ++i)
         expect(state.memory[i] == expected[i], "preserve the extracted and inserted bits");
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* Execute one invocation of the allocated program that was passed to pack. */
void
expect_sio_channels(const struct lco_program *program, const struct lco_binary *binary,
                    uint32_t vertex_id, const uint32_t *expected, unsigned count)
{
   const unsigned stream = program->stage == MESA_SHADER_FRAGMENT;
   struct lco_eval state;
   lco_eval_init(&state, 0);
   state.mask[0] = 1;
   if (program->stage == MESA_SHADER_VERTEX)
      state.vgpr[0][0] = vertex_id; /* VS launch ABI, invocation 0 */
   if (!lco_eval_run(program, &state)) {
      expect(false, lco_eval_unsupported_name(&state));
      return;
   }
   expect(state.sio[stream].committed == count &&
             !state.sio[1 - stream].written &&
             binary->info.export_channels == count,
          "stage commits its declared channels to the consumer stream");
   for (unsigned i = 0; i < count; ++i) {
      if (state.sio[stream].channel[i] != expected[i]) {
         fprintf(stderr, "SIO%u channel %u: expected %08x, got %08x\n",
                 stream, i, expected[i], state.sio[stream].channel[i]);
         expect(false, "stage output channel value");
      }
   }
}

void
expect_stage_output(nir_shader *shader, const uint32_t *expected,
                    unsigned count)
{
   struct lco_program program = {0};
   char error[160] = {0};
   struct lco_binary binary = {0};
   if (lco_select_program(shader, NULL, &program, error, sizeof(error)) !=
       LCO_SUCCESS) {
      expect(false, error);
      goto out;
   }
   if (lco_compile_program(&program, NULL, &binary) != LCO_SUCCESS) {
      expect(false, binary.error);
      goto out;
   }

   expect_sio_channels(&program, &binary, 0, expected, count);
   dump_binary(shader->info.name, &binary);
out:
   lco_binary_finish(&binary);
   lco_program_finish(&program);
}

void
test_constant_output(mesa_shader_stage stage, unsigned location,
                     const char *name)
{
   nir_builder b =
      nir_builder_init_simple_shader(stage, &lco_nir_options, "%s", name);
   nir_store_output(&b, nir_imm_vec4(&b, 0.25, -0.5, 2.0, 1.0),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = location);

   if (stage == MESA_SHADER_VERTEX) {
      const uint32_t position[] = {0x3e800000, 0xbf000000, 0x40000000, 0x3f800000};
      expect_stage_output(b.shader, position, ARRAY_SIZE(position));
   } else {
      const uint32_t color[] = {0xb8003400, 0x3c004000};
      struct lco_binary binary = {0};
      expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
             "compile constant color through the driver entry point");
      expect(binary.info.ps_input_addr == 0xf077 &&
                binary.info.ps_input_ena == 0x0020 &&
                binary.info.export_channels == ARRAY_SIZE(color),
             "constant FS reports the driver launch and export metadata");
      lco_binary_finish(&binary);
      expect_stage_output(b.shader, color, ARRAY_SIZE(color));
   }
   ralloc_free(b.shader);
}

void
test_preprocessed_constant_expression(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO preprocessed constant expression");
   nir_def *sum =
      nir_fadd(&b, nir_imm_float(&b, 0.25), nir_imm_float(&b, 0.5));
   nir_store_output(&b,
                    nir_vec4(&b, sum, nir_imm_float(&b, 0.0),
                             nir_imm_float(&b, 0.0), nir_imm_float(&b, 1.0)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(b.shader);

   const uint32_t color[] = {0x00003a00, 0x3c000000};
   expect_stage_output(b.shader, color, ARRAY_SIZE(color));
   ralloc_free(b.shader);
}

void
test_preprocessed_function_temp_gate(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO preprocessed function temp");
   const struct glsl_type *array_type =
      glsl_array_type(glsl_vec4_type(), 2, 0);
   nir_variable *source =
      nir_local_variable_create(b.impl, array_type, "source");
   nir_variable *destination =
      nir_local_variable_create(b.impl, array_type, "destination");
   nir_constant array_elements[2] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(array_elements); ++i) {
      array_elements[i].values[0].f32 = 0.25 * (i + 1);
      array_elements[i].values[1].f32 = 0.5;
      array_elements[i].values[2].f32 = 0.75;
      array_elements[i].values[3].f32 = 1.0;
   }
   nir_constant *element_ptrs[] = {&array_elements[0], &array_elements[1]};
   nir_constant initializer = {
      .num_elements = ARRAY_SIZE(element_ptrs),
      .elements = element_ptrs,
   };
   source->constant_initializer = &initializer;

   nir_copy_var(&b, destination, source);
   nir_deref_instr *output_value = nir_build_deref_array_imm(
      &b, nir_build_deref_var(&b, destination), 1);
   nir_store_output(&b, nir_load_deref(&b, output_value),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(b.shader);
   const uint32_t color[] = {0x38003800, 0x3c003a00};
   expect_stage_output(b.shader, color, ARRAY_SIZE(color));
   ralloc_free(b.shader);
}

void
test_constant_control_flow_cleanup(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO constant CFG cleanup");

   nir_push_if(&b, nir_imm_false(&b));
   nir_def *dead = nir_load_vertex_id(&b);
   nir_def *dead_value = nir_vec4(&b, dead, dead, dead, dead);
   nir_push_else(&b, NULL);
   nir_def *live_value = nir_imm_vec4(&b, 0.0, 0.0, 0.0, 1.0);
   nir_pop_if(&b, NULL);
   nir_def *merged = nir_if_phi(&b, dead_value, live_value);
   nir_store_output(&b, merged, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);

   lco_preprocess_nir(b.shader);
   lco_preprocess_nir(b.shader);
   const uint32_t position[] = {0, 0, 0, 0x3f800000};
   expect_stage_output(b.shader, position, ARRAY_SIZE(position));
   ralloc_free(b.shader);
}

void
test_bitfield_nir_lowering(void)
{
   check_bitfield_nir(false);
}

void
test_bitfield_full_width_lowering(void)
{
   check_bitfield_nir(true);
}
