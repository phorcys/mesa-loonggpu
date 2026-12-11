/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Fragment-stage selection tests. */

#include "lco_builder.h"
#include "lco_eval.h"
#include "lco_exec_plan.h"
#include "lco_exec_lower.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_compiler.h"
#include "lco_gather.h"
#include "lco_isel.h"
#include "lco_nir_internal.h"
#include "lco_pack.h"
#include "lco_post_ra.h"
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

static void
check_derivatives(bool fine, bool demote, bool include_helpers)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "derivatives with helpers");
   nir_def *coord = nir_load_frag_coord(&b);
   nir_def *x = nir_channel(&b, coord, 0);
   nir_def *y = nir_channel(&b, coord, 1);
   /* x = 8.5 .. 11.5, y = 8.5 .. 9.5. Index a 4 by 2 pixel tile. */
   nir_def *col = nir_iand_imm(&b, nir_ushr_imm(&b, x, 20), 3);
   nir_def *row = nir_iand_imm(&b, nir_ushr_imm(&b, y, 20), 1);
   nir_def *index = nir_ior(&b, col, nir_ishl_imm(&b, row, 2));
   nir_def *offset = nir_ishl_imm(&b, index, 2);
   const enum gl_access_qualifier access = include_helpers ? ACCESS_INCLUDE_HELPERS : 0;
   nir_store_ssbo(&b, index, nir_imm_int(&b, 0), nir_iadd_imm(&b, offset, 128),
                  .align_mul = 4, .write_mask = 1, .access = access);
   if (demote) {
      nir_def *non_origin = nir_ior(&b, row, nir_iand_imm(&b, col, 1));
      nir_demote_if(&b, nir_ine_imm(&b, non_origin, 0));
   }
   nir_def *bias = nir_bcsel(&b, nir_is_helper_invocation(&b, 1),
                             nir_imm_float(&b, 4), nir_imm_float(&b, 1));
   nir_def *value = fine ? nir_fmul(&b, x, nir_fadd(&b, y, bias))
                         : nir_fadd(&b, nir_fsub(&b, x, y), bias);
   nir_def *dx = fine ? nir_ddx_fine(&b, value) : nir_ddx_coarse(&b, value);
   nir_def *dy = fine ? nir_ddy_fine(&b, value) : nir_ddy_coarse(&b, value);
   /* Each pixel owns a separate counter. Both the update and its returned
    * old value are observable without assuming an order between lanes. */
   nir_def *addr = nir_pack_64_2x32_split(&b, nir_iadd_imm(&b, offset, 64), nir_imm_int(&b, 0));
   nir_def *old = nir_global_atomic(&b, 32, addr, nir_imm_int(&b, 1),
                                    .atomic_op = nir_atomic_op_iadd);
   nir_store_ssbo(&b, old, nir_imm_int(&b, 0), nir_iadd_imm(&b, offset, 96),
                  .align_mul = 4, .write_mask = 1);
   nir_store_ssbo(&b, index, nir_imm_int(&b, 0), nir_iadd_imm(&b, offset, 160),
                  .align_mul = 4, .write_mask = 1, .access = access);
   nir_store_ssbo(&b, dx, nir_imm_int(&b, 0), offset,
                  .align_mul = 4, .write_mask = 1);
   nir_store_ssbo(&b, dy, nir_imm_int(&b, 0), nir_iadd_imm(&b, offset, 32),
                  .align_mul = 4, .write_mask = 1);

   if (include_helpers)
      nir_store_ssbo(&b, dx, nir_imm_int(&b, 0), nir_iadd_imm(&b, offset, 192),
                     .align_mul = 4, .write_mask = 1, .access = ACCESS_INCLUDE_HELPERS);

   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
          LCO_SUCCESS, error);
   struct lco_binary binary = {0};
   for (unsigned pass = 0; pass < 2; ++pass) {
      if (pass) {
         expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS,
                binary.error);
         expect(binary.info.uses_wqm, "derivatives request whole quads");
      }
      dump_program(fine ? "fine derivative" : "coarse derivative", &program);
      struct lco_eval state;
      lco_eval_init(&state, 0);
      const uint32_t coverage = 0x7b;
      state.mask[0] = coverage;
      uint32_t expected[ARRAY_SIZE(state.memory)];
      memset(expected, 0xa5, sizeof(expected));
      memcpy(state.memory, expected, sizeof(expected));
      float values[LCO_EVAL_LANES];
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
         const unsigned col = 2 * (lane / 4) + (lane & 1);
         const unsigned row = (lane >> 1) & 1;
         const float px = 8.5f + col, py = 8.5f + row;
         state.vgpr[12][lane] = fui(px);
         state.vgpr[13][lane] = fui(py);
         const bool helper = !(coverage & BITFIELD_BIT(lane)) ||
                             (demote && (lane % 4 != 0));
         const float bias = helper ? 4 : 1;
         values[lane] = fine ? px * (py + bias) : px - py + bias;
      }
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
         const unsigned origin = lane & ~3u;
         const unsigned pixel = 2 * (lane / 4) + (lane & 1) + 4 * ((lane >> 1) & 1);
         const bool exact = (coverage & BITFIELD_BIT(lane)) && (!demote || lane % 4 == 0);
         const uint32_t old = expected[pixel + 16];
         if (include_helpers || (coverage & BITFIELD_BIT(lane)))
            expected[pixel + 32] = pixel;
         if (include_helpers || exact)
            expected[pixel + 40] = pixel;
         const unsigned left = fine ? (lane & ~1u) : origin;
         if (include_helpers)
            expected[pixel + 48] = fui(values[left + 1] - values[left]);
         if (!exact)
            continue;
         expected[pixel + 16] = old + 1;
         expected[pixel + 24] = old;
         const unsigned top = fine ? (lane & ~2u) : origin;
         expected[pixel] = fui(values[left + 1] - values[left]);
         expected[pixel + 8] = fui(values[top + 2] - values[top]);
      }
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned word = 0; word < ARRAY_SIZE(expected); ++word) {
         if (state.memory[word] != expected[word])
            fprintf(stderr, "fine %u demote %u helpers %u pass %u word %u: expected %08x, got %08x\n",
                    fine, demote, include_helpers, pass, word, expected[word], state.memory[word]);
         expect(state.memory[word] == expected[word], "derivative SSBO result");
      }
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_fragment_terminate_contract(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO fragment terminate");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 1, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_VAR0);
   nir_def *dx = nir_ddx(&b, input);
   nir_terminate_if(&b, nir_fneu(&b, input, nir_imm_float(&b, 0.0f)));
   nir_store_output(&b, nir_vec4(&b, dx, dx, dx, nir_imm_float(&b, 1.0f)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(b.shader);
   struct lco_binary binary = {0};
   const struct lco_compile_options options = {.validate_ir = true};
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          binary.error);
   expect(binary.info.uses_wqm && binary.info.uses_discard,
          "fragment terminate retains helper-lane and discard metadata");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);

   nir_builder unconditional = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO unconditional fragment terminate");
   nir_terminate(&unconditional);
   nir_store_output(
      &unconditional,
      nir_imm_vec4(&unconditional, 1.0f, 0.0f, 0.0f, 1.0f),
      nir_imm_int(&unconditional, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);
   lco_preprocess_nir(unconditional.shader);
   expect(lco_compile_shader_nir(unconditional.shader, &options, &binary) ==
             LCO_SUCCESS,
          "compile unconditional fragment terminate");
   lco_binary_finish(&binary);
   ralloc_free(unconditional.shader);

   nir_builder late = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO fragment terminate before derivative");
   nir_def *late_input = nir_load_input(
      &late, 1, 32, nir_imm_int(&late, 0), .base = 0, .component = 0,
      .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_terminate_if(
      &late, nir_fneu(&late, late_input, nir_imm_float(&late, 0.0f)));
   nir_def *late_dx = nir_ddx(&late, late_input);
   nir_store_output(
      &late,
      nir_vec4(&late, late_dx, late_dx, late_dx, nir_imm_float(&late, 1.0f)),
      nir_imm_int(&late, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);
   lco_preprocess_nir(late.shader);
   expect(lco_compile_shader_nir(late.shader, &options, &binary) ==
             LCO_ERROR_UNSUPPORTED,
          "reject helper-lane operations after terminate until exact and helper masks are separate");
   lco_binary_finish(&binary);
   ralloc_free(late.shader);
}


/* A terminate or demote reached by one divergent arm must preserve the other arm.
 * The condition is available before the branch and can name lanes outside it. */
static void
check_fragment_lane_stores(bool demote, bool conditional)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "divergent terminate and store");
   nir_def *coord = nir_channel(&b, nir_load_frag_coord(&b), 0);
   nir_def *index = nir_iand_imm(&b, nir_ushr_imm(&b, coord, 20), 7);
   nir_def *offset = nir_ishl_imm(&b, index, 2);
   nir_def *x = nir_iand_imm(&b, index, 3);
   nir_def *kill = nir_ine_imm(&b, nir_iand_imm(&b, x, 2), 0);
   nir_if *arm = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, x, 1), 0));
   nir_store_ssbo(&b, nir_imm_int(&b, 0xba), nir_imm_int(&b, 0), offset,
                  .align_mul = 4, .write_mask = 1, .access = ACCESS_VOLATILE);
   if (demote && conditional)
      nir_demote_if(&b, kill);
   else if (demote)
      nir_demote(&b);
   else if (conditional)
      nir_terminate_if(&b, kill);
   else
      nir_terminate(&b);
   nir_pop_if(&b, arm);
   nir_store_ssbo(&b, x, nir_imm_int(&b, 0), offset,
                  .align_mul = 4, .write_mask = 1);
   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
          LCO_SUCCESS, error);
   dump_program("terminate-store", &program);
   for (unsigned pass = 0; pass < 2; ++pass) {
      if (pass) {
         struct lco_binary binary = {0};
         expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
         lco_binary_finish(&binary);
      }
      struct lco_eval state;
      lco_eval_init(&state, 0);
      const uint32_t coverage = 0x7b;
      state.mask[0] = coverage;
      for (unsigned word = 0; word < ARRAY_SIZE(state.memory); ++word)
         state.memory[word] = UINT32_MAX;
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
         /* gl_FragCoord.x is 8.5 + lane in v12. Its three high
          * mantissa bits identify a distinct SSBO word per invocation. */
         state.vgpr[12][lane] = 0x41080000u + (lane << 20);
      }
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned word = 0; word < ARRAY_SIZE(state.memory); ++word) {
         uint32_t expected = UINT32_MAX;
         if (word < LCO_EVAL_LANES && (coverage & (1u << word))) {
            const uint32_t x = word & 3u;
            const bool removed = (x & 1) && (!conditional || (x & 2));
            expected = removed ? 0xbau : x;
         }
         expect(state.memory[word] == expected,
                "preserve helpers, removed lanes and adjacent SSBO words");
      }
   }
   lco_program_finish(&program);
   struct lco_binary binary = {0};
   const struct lco_compile_options options = {.validate_ir = true};
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          binary.error);
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

/* A top-level terminate consumes a WQM comparison while only surviving
 * launch lanes may write. The derivative needs values from the helpers. */
static void
check_top_level_terminate(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "top-level terminate with helpers");
   nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
   nir_def *index = nir_iand_imm(&b, nir_ushr_imm(&b, x, 20), 7);
   nir_def *dx = nir_ddx_fine(&b, x);
   nir_terminate_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, index, 2), 0));
   nir_store_ssbo(&b, dx, nir_imm_int(&b, 0), nir_ishl_imm(&b, index, 2),
                  .align_mul = 4, .write_mask = 1);

   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   struct lco_binary binary = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
          LCO_SUCCESS, error);
   for (unsigned pass = 0; pass < 2; ++pass) {
      if (pass) {
         expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
         expect(binary.info.uses_wqm && binary.info.uses_discard, "WQM and terminate");
      }
      struct lco_eval state;
      lco_eval_init(&state, 0);
      const uint32_t coverage = 0x79;
      state.mask[0] = coverage;
      memset(state.memory, 0xa5, sizeof(state.memory));
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
         state.vgpr[12][lane] = fui(8.5f + lane);
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned word = 0; word < ARRAY_SIZE(state.memory); ++word) {
         const bool survives = word < LCO_EVAL_LANES &&
                               (coverage & BITFIELD_BIT(word)) && !(word & 2);
         expect(state.memory[word] == (survives ? fui(1.0f) : 0xa5a5a5a5),
                "top-level terminate preserves helper, killed and adjacent words");
      }
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* Both arms have observable writes. Only lanes in the inner arm may
 * retire; derivatives need the helper lane next to a surviving pixel. */
static void
check_nested_terminate(bool wqm)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "nested terminate and reconvergence");
   nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
   nir_def *index = nir_iand_imm(&b, nir_ushr_imm(&b, x, 20), 7);
   nir_def *offset = nir_ishl_imm(&b, index, 2);
   nir_def *value = wqm ? nir_ddx_fine(&b, x) : x;
   nir_def *zero = nir_imm_int(&b, 0);
   nir_if *outer = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, index, 1), 0));
   nir_store_ssbo(&b, index, zero, offset, .align_mul = 4, .write_mask = 1, .access = ACCESS_VOLATILE);
   nir_if *inner = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, index, 2), 0));
   nir_store_ssbo(&b, index, zero, nir_iadd_imm(&b, offset, 32),
                  .align_mul = 4, .write_mask = 1, .access = ACCESS_VOLATILE);
   nir_terminate_if(&b, nir_flt(&b, nir_imm_float(&b, 12.5f), x));
   nir_pop_if(&b, inner);
   nir_pop_if(&b, outer);
   nir_store_ssbo(&b, value, zero, nir_iadd_imm(&b, offset, 64),
                  .align_mul = 4, .write_mask = 1);

   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   struct lco_binary binary = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) == LCO_SUCCESS, error);
   unsigned joins = 0;
   for (size_t n = 0; n < program.block_count; ++n) {
      const struct lco_block *block = program.blocks[n];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         if (block->instructions[i]->is_coverage_phi) {
            expect(block->phi_join && block->phi_arguments >= 2,
                   "exact coverage arguments are bound when selection returns");
            ++joins;
         }
      }
   }
   expect(program.entry_exec.kind == LCO_INDEX_TEMP && joins,
          "nested retirement passes exact coverage on reconverging edges");
   for (unsigned pass = 0; pass < 2; ++pass) {
      if (pass)
         expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
      /* Skip both arms, skip only the inner arm, take the kill, and mix
       * those paths under a sparse launch. Check the entire memory image. */
      const unsigned masks[] = {0x55, 0x22, 0x80, 0xfb};
      for (unsigned m = 0; m < ARRAY_SIZE(masks); ++m) {
         const unsigned coverage = masks[m];
         struct lco_eval state;
         lco_eval_init(&state, 0);
         state.mask[0] = coverage;
         memset(state.memory, 0xa5, sizeof(state.memory));
         uint32_t expected[ARRAY_SIZE(state.memory)];
         memcpy(expected, state.memory, sizeof(expected));
         for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
            state.vgpr[12][lane] = fui(8.5f + lane);
            if (!(coverage & BITFIELD_BIT(lane)))
               continue;
            if (lane & 1)
               expected[lane] = lane;
            if ((lane & 3) == 3)
               expected[8 + lane] = lane;
            if (lane != 7)
               expected[16 + lane] = wqm ? fui(1.0f) : state.vgpr[12][lane];
         }
         expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
         expect(memcmp(expected, state.memory, sizeof(expected)) == 0,
                "only covered lanes in the nested discard arm may retire");
      }
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_fragment_terminate_lane_stores(void)
{
   check_nested_terminate(false);
   check_nested_terminate(true);
   check_top_level_terminate();
   check_fragment_lane_stores(false, false);
   check_fragment_lane_stores(false, true);
   check_fragment_lane_stores(true, false);
   check_fragment_lane_stores(true, true);
}

/* A counted loop dynamically terminates the right-hand column of each
 * quad on its second iteration. Every iteration owns a separate SSBO row. */
static void
check_loop_terminate(bool wqm, bool divergent_count, bool retest)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "terminate on second iteration");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *count = nir_load_ubo(&b, 1, 32, zero, nir_imm_int(&b, 63 * 4),
                                 .align_mul = 4, .range = 4);
   nir_def *coord = nir_load_frag_coord(&b);
   nir_def *x = nir_channel(&b, coord, 0);
   nir_def *y = nir_channel(&b, coord, 1);
   nir_def *col = nir_iand_imm(&b, nir_ushr_imm(&b, x, 20), 3);
   nir_def *row = nir_iand_imm(&b, nir_ushr_imm(&b, y, 20), 1);
   nir_def *pixel = nir_ior(&b, col, nir_ishl_imm(&b, row, 2));
   nir_def *offset = nir_ishl_imm(&b, pixel, 2);
   nir_def *kill = nir_ine_imm(&b, nir_iand_imm(&b, col, 1), 0);
   if (divergent_count)
      count = nir_iand_imm(&b, nir_ixor(&b, col, count), 3);
   nir_def *before = wqm ? nir_ddx_coarse(&b, x) : pixel;
   nir_store_ssbo(&b, before, zero, offset, .align_mul = 4, .write_mask = 1);

   nir_variable *counter = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, counter, zero, 1);
   nir_loop *loop = nir_push_loop(&b);
   nir_def *iteration = nir_load_var(&b, counter);
   nir_push_if(&b, nir_uge(&b, iteration, count));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_push_if(&b, nir_ieq_imm(&b, iteration, 1));
   nir_terminate_if(&b, kill);
   if (retest) {
      nir_def *word = nir_b2i32(&b, kill);
      nir_store_ssbo(&b, word, zero, nir_iadd_imm(&b, offset, 40 * 4),
                     .align_mul = 4, .write_mask = 1);
   }
   nir_pop_if(&b, NULL);
   nir_def *step = nir_iadd_imm(&b, iteration, 1);
   nir_def *destination = nir_ior(&b, offset, nir_ishl_imm(&b, step, 5));
   nir_store_ssbo(&b, step, zero, destination, .align_mul = 4, .write_mask = 1);
   nir_store_var(&b, counter, step, 1);
   nir_pop_loop(&b, loop);
   nir_store_ssbo(&b, pixel, zero, nir_iadd_imm(&b, offset, 32 * 4),
                  .align_mul = 4, .write_mask = 1);

   if (retest) {
      nir_shader_gather_info(b.shader, b.impl);
      expect(lco_opt_fragment_loop_survivors(b.shader) == !wqm,
             "only exact execution folds the second use of a terminated predicate");
   }
   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
          LCO_SUCCESS, error);
   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
   dump_program("terminate loop", &program);
   const unsigned masks[] = {0x7b, 0xaa, 0x55};
   for (unsigned scenario = 0; scenario < ARRAY_SIZE(masks) * 4; ++scenario) {
      unsigned iterations = scenario % 4;
      struct lco_eval state;
      lco_eval_init(&state, 0);
      const unsigned coverage = masks[scenario / 4];
      state.mask[0] = coverage;
      uint32_t expected[ARRAY_SIZE(state.memory)];
      memset(expected, 0xa5, sizeof(expected));
      expected[63] = iterations;
      memcpy(state.memory, expected, sizeof(expected));
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
         const unsigned col = 2 * (lane / 4) + (lane & 1);
         const unsigned row = (lane >> 1) & 1;
         state.vgpr[12][lane] = fui(8.5f + col);
         state.vgpr[13][lane] = fui(8.5f + row);
         if (!(coverage & BITFIELD_BIT(lane)))
            continue;
         const unsigned pixel = row * 4 + col;
         expected[pixel] = wqm ? fui(1.0f) : pixel;
         unsigned trips = divergent_count ? (col ^ iterations) & 3 : iterations;
         for (unsigned i = 0; i < trips; ++i)
            if (i == 0 || !(col & 1))
               expected[(1 + i) * 8 + pixel] = i + 1;
         if (retest && trips >= 2 && !(col & 1))
            expected[40 + pixel] = 0;
         if (trips < 2 || !(col & 1))
            expected[32 + pixel] = pixel;
      }
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned word = 0; word < ARRAY_SIZE(expected); ++word) {
         if (state.memory[word] != expected[word])
            fprintf(stderr, "WQM %u iterations %u word %u: expected %08x, got %08x\n",
                    wqm, iterations, word, expected[word], state.memory[word]);
         expect(state.memory[word] == expected[word], "loop termination and exit writes");
      }
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_fragment_divergent_loop_terminate(void)
{
   check_loop_terminate(false, true, false);
   check_loop_terminate(false, true, true);
}

void
test_fragment_wqm_loop_parents(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "nested and adjacent WQM loops");
   nir_loop *outer = nir_push_loop(&b);
   nir_loop *inner = nir_push_loop(&b);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, inner);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, outer);
   nir_loop *last = nir_push_loop(&b);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, last);
   nir_index_blocks(b.impl);

   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   program.uses_wqm = true;
   struct lco_divergent_loop_plan loops;
   expect(lco_divergent_loop_plan_build(&loops, b.shader, b.impl, &program) == LCO_SUCCESS,
          "plan ordinary WQM loops");
   struct lco_builder builder = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index outer_mask = lco_temp(&program, LCO_REG_SGPR);
   struct lco_index inner_mask = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_lower_loop_preheader(&builder, &loops, nir_loop_predecessor_block(outer)->index, outer_mask) &&
          lco_lower_loop_preheader(&builder, &loops, nir_loop_predecessor_block(inner)->index, inner_mask),
          "capture independently nested regions");
   struct lco_index region = {0};
   expect(lco_lower_loop_exit(&builder, &loops, nir_loop_successor_block(inner)->index, &region) &&
          (region.kind == LCO_INDEX_TEMP && region.value == inner_mask.value), "restore inner region");
   unsigned shared = nir_loop_successor_block(outer)->index;
   expect(shared == nir_loop_predecessor_block(last)->index, "adjacent loops share a block");
   program.wqm_restored = true;
   expect(lco_lower_loop_exit(&builder, &loops, shared, &region) &&
          (region.kind == LCO_INDEX_TEMP && region.value == outer_mask.value) && !program.wqm_restored, "restore outer region");
   expect(lco_lower_loop_preheader(&builder, &loops, shared, region) &&
          lco_lower_loop_exit(&builder, &loops, nir_loop_successor_block(last)->index, &region) &&
          (region.kind == LCO_INDEX_TEMP && region.value == outer_mask.value), "forward the enclosing mask to the adjacent loop");
   lco_divergent_loop_plan_finish(&loops);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_fragment_divergent_loop_derivative(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "quad derivative in divergent loop");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *coords = nir_load_frag_coord(&b);
   nir_def *x = nir_channel(&b, coords, 0);
   nir_def *y = nir_channel(&b, coords, 1);
   nir_def *col = nir_iand_imm(&b, nir_ushr_imm(&b, x, 20), 3);
   nir_def *row = nir_iand_imm(&b, nir_ushr_imm(&b, y, 20), 1);
   nir_def *pixel = nir_ior(&b, col, nir_ishl_imm(&b, row, 2));
   nir_def *count = nir_iadd_imm(&b, nir_ushr_imm(&b, col, 1), 1);
   nir_variable *counter = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *result = nir_local_variable_create(b.impl, glsl_float_type(), "result");
   nir_store_var(&b, counter, zero, 1);
   nir_store_var(&b, result, nir_imm_float(&b, 0.0f), 1);

   nir_loop *loop = nir_push_loop(&b);
   nir_def *i = nir_load_var(&b, counter);
   nir_push_if(&b, nir_uge(&b, i, count));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_def *step = nir_iadd_imm(&b, i, 1);
   nir_def *value = nir_bcsel(&b, nir_ieq_imm(&b, step, 1), x, nir_fadd(&b, x, x));
   nir_def *derivative = nir_ddx(&b, value);
   nir_store_var(&b, result, derivative, 1);
   nir_def *slot = nir_ior(&b, pixel, nir_ishl_imm(&b, step, 3));
   nir_store_ssbo(&b, derivative, zero, nir_ishl_imm(&b, slot, 2),
                  .align_mul = 4, .write_mask = 1);
   nir_store_var(&b, counter, step, 1);
   nir_pop_loop(&b, loop);

   nir_store_ssbo(&b, nir_load_var(&b, result), zero, nir_ishl_imm(&b, pixel, 2),
                  .align_mul = 4, .write_mask = 1);
   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
          LCO_SUCCESS, error);
   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
   expect(binary.info.uses_wqm, "loop derivative uses whole quads");
   dump_program("quad derivative in divergent loop", &program);

   struct lco_eval state;
   lco_eval_init(&state, 0);
   const uint32_t coverage = 0x5d;
   state.mask[0] = coverage;
   uint32_t expected[ARRAY_SIZE(state.memory)];
   memset(expected, 0xa5, sizeof(expected));
   memcpy(state.memory, expected, sizeof(expected));
   for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
      const unsigned column = 2 * (lane / 4) + (lane & 1);
      const unsigned line = (lane >> 1) & 1;
      state.vgpr[12][lane] = fui(8.5f + column);
      state.vgpr[13][lane] = fui(8.5f + line);
      if (coverage & BITFIELD_BIT(lane)) {
         const unsigned slot = 4 * line + column;
         const unsigned trips = 1 + column / 2;
         expected[slot] = fui(trips);
         for (unsigned step = 1; step <= trips; ++step)
            expected[slot + 8 * step] = fui(step);
      }
   }
   expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
   for (unsigned word = 0; word < ARRAY_SIZE(expected); ++word) {
      if (state.memory[word] != expected[word])
         fprintf(stderr, "quad derivative word %u: expected %08x, got %08x\n",
                 word, expected[word], state.memory[word]);
      expect(state.memory[word] == expected[word], "quad derivative and exact stores in a divergent loop");
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_fragment_read_first_in_divergent_loop(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "first pending fragment invocation");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *coords = nir_load_frag_coord(&b);
   nir_def *x = nir_channel(&b, coords, 0);
   nir_def *y = nir_channel(&b, coords, 1);
   nir_def *column = nir_iand_imm(&b, nir_ushr_imm(&b, x, 20), 3);
   nir_def *row = nir_iand_imm(&b, nir_ushr_imm(&b, y, 20), 1);
   nir_def *pixel = nir_iadd(&b, column, nir_ishl_imm(&b, row, 2));
   nir_def *dx = nir_ddx(&b, x);

   nir_loop *loop = nir_push_loop(&b);
   nir_def *first = nir_read_first_invocation(&b, column);
   nir_push_if(&b, nir_ieq(&b, column, first))->control =
      nir_selection_control_divergent_always_taken;
   nir_store_ssbo(&b, dx, zero, nir_ishl_imm(&b, pixel, 2),
                  .align_mul = 4, .write_mask = 1);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, loop);

   expect(lco_preprocess_vulkan_nir(b.shader, false), "preprocess address grouping loop");
   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
          LCO_SUCCESS, error);
   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
   expect(binary.info.uses_wqm, "fragment address grouping uses whole quads");

   const uint32_t coverage_masks[] = {0x5d, 0xff};
   for (unsigned i = 0; i < ARRAY_SIZE(coverage_masks); ++i) {
      const uint32_t coverage = coverage_masks[i];
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.mask[0] = coverage;
      memset(state.memory, 0xa5, sizeof(state.memory));
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
         const unsigned col = 2 * (lane / 4) + (lane & 1);
         const unsigned line = (lane >> 1) & 1;
         state.vgpr[12][lane] = fui(8.5f + col);
         state.vgpr[13][lane] = fui(8.5f + line);
      }
      if (!lco_eval_run(&program, &state)) {
         fprintf(stderr, "%s\n", lco_eval_unsupported_name(&state));
         expect(false, "each loop iteration retires the lanes of one column");
      }
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
         const unsigned slot = 2 * (lane / 4) + (lane & 1) + ((lane >> 1) & 1) * 4;
         const uint32_t expected = coverage & BITFIELD_BIT(lane) ? fui(1.0f) : 0xa5a5a5a5;
         expect(state.memory[slot] == expected, "only covered fragments write the derivative");
      }
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_fragment_uniform_loop_restores_exact_mask(void)
{
   check_loop_terminate(false, false, false);
   check_loop_terminate(true, false, false);
   check_loop_terminate(true, false, true);
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO whole-quad fragment with a divergent branch in a uniform loop");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *count = nir_load_push_constant(&b, 1, 32, zero,
                                           .base = 0, .range = 4);
   nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
   nir_def *dx = nir_ddx(&b, x);
   nir_variable *index = nir_local_variable_create(b.impl, glsl_uint_type(), "index");
   nir_store_var(&b, index, zero, 1);

   nir_loop *loop = nir_push_loop(&b);
   nir_def *i = nir_load_var(&b, index);
   nir_push_if(&b, nir_uge(&b, i, count));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_push_if(&b, nir_flt_imm(&b, x, 2.0f));
   nir_store_ssbo(&b, dx, zero, nir_ishl_imm(&b, i, 2), .write_mask = 1,
                  .align_mul = 4);
   nir_pop_if(&b, NULL);
   nir_store_var(&b, index, nir_iadd_imm(&b, i, 1), 1);
   nir_pop_loop(&b, loop);

   nir_store_output(&b, dx, zero, .write_mask = 1,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   lco_preprocess_vulkan_nir(b.shader, false);
   const struct lco_compile_options options = {
      .frontend.vulkan_descriptor_handles_are_indirect = true,
   };
   struct lco_binary binary;
   enum lco_status status = lco_compile_shader_nir(b.shader, &options, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "%s\n", binary.error);
   expect(status == LCO_SUCCESS && binary.info.uses_wqm,
          "the exact export mask is defined on the zero-iteration path");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_fragment_point_coordinate_input(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO point coordinate");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *coord = nir_load_interpolated_input(
      &b, 2, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_PNTC);
   nir_store_output(
      &b,
      nir_vec4(&b, nir_channel(&b, coord, 0), nir_channel(&b, coord, 1),
               nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)),
      nir_imm_int(&b, 0), .write_mask = 0xf,
      .src_type = nir_type_float32,
      .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile the LG200 generated point-coordinate input");
   expect(binary.info.varying_inputs.slots ==
                BITFIELD64_BIT(VARYING_SLOT_PNTC) &&
             binary.info.varying_inputs.bases[VARYING_SLOT_PNTC] == 0 &&
             binary.info.varying_inputs.components[VARYING_SLOT_PNTC] ==
                0x3 &&
             binary.info.ps_input_addr == 0xf077 &&
             binary.info.ps_input_ena == 0x2,
          "point coordinates occupy the first two sprite-generated channels");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

/* Quad broadcast reads the whole source quad. Only the selected lanes may
 * update the destination, including after physical pseudo lowering. */
void
test_quad_broadcast_write_mask(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder b = lco_builder_init(&program, block);
   struct lco_instr *quad = lco_build_p_quad_perm(
      &b, lco_fixed(LCO_REG_VGPR, 1), lco_fixed(LCO_REG_VGPR, 0), lco_constant(0));
   expect(quad && lco_build_exit(&b), "build a masked quad broadcast");
   quad->gate = lco_predicate(1);
   quad->gate = lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE + 1);
   char error[160] = {0};
   for (unsigned pass = 0; pass < 3; ++pass) {
      if (pass)
         expect(lco_lower_program(&program, error, sizeof(error)), error);
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.mask[1] = 0xau;
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
         state.vgpr[0][lane] = 13 + lane;
         state.vgpr[1][lane] = 23 + lane;
      }
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
         const bool active = (state.mask[1] >> lane) & 1;
         expect(state.vgpr[1][lane] == (active ? 13 + (lane & ~3u) : 23 + lane),
                "the broadcast updates only the selected lanes");
      }
   }
   lco_program_finish(&program);
}

/* A partial quad permutation must not make the earlier p0 definition look
 * dead.  The excluded lanes still reach a later p0 consumer. */
void
test_post_ra_quad_partial_write(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index value = lco_fixed(LCO_REG_VGPR, 1);
   struct lco_instr *producer =
      lco_build_v_mov_imm_b32(&builder, value, lco_constant(7));
   struct lco_instr *quad = lco_build_p_quad_perm(
      &builder, value, lco_fixed(LCO_REG_VGPR, 0), lco_constant(0));
   if (quad)
      quad->gate = lco_predicate(1);
   expect(producer && quad &&
             lco_build_store_sm_b32(&builder, value,
                                    lco_fixed(LCO_REG_VGPR, 2)) &&
             lco_build_exit(&builder),
          "build a p0 producer, p1 quad write and p0 consumer");
   char error[160] = {0};
   expect(lco_post_ra_simplify(&program, true, error, sizeof(error)), error);
   bool kept = false;
   for (size_t i = 0; i < block->instruction_count; ++i)
      kept |= block->instructions[i] == producer;
   expect(kept, "retain the p0 producer for lanes excluded by p1");
   lco_program_finish(&program);
}

void
test_fragment_derivative_export_order(void)
{
   const gl_frag_result outputs[] = {FRAG_RESULT_DEPTH, FRAG_RESULT_SAMPLE_MASK};
   for (unsigned o = 0; o < ARRAY_SIZE(outputs); ++o) {
      for (unsigned late = 0; late <= 1; ++late) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &lco_nir_options, "fragment derivative and exact export");
         nir_def *coord = nir_channel(&b, nir_load_frag_coord(&b), 0);
         nir_def *zero = nir_imm_int(&b, 0);
         nir_def *dx = NULL;
         if (!late)
            dx = nir_ddx_fine(&b, coord);
         const bool depth = outputs[o] == FRAG_RESULT_DEPTH;
         nir_store_output(&b, depth ? coord : nir_imm_int(&b, 1), zero,
                          .src_type = depth ? nir_type_float32 : nir_type_int32,
                          .write_mask = 1, .io_semantics.location = outputs[o]);
         if (late)
            dx = nir_ddx_fine(&b, coord);
         nir_store_ssbo(&b, dx, zero, zero, .write_mask = 1, .align_mul = 4);
         struct lco_program program = {0};
         char error[192] = {0};
         enum lco_status status = lco_select_program(b.shader, NULL, &program, error, sizeof(error));
         if (late)
            expect(status == LCO_ERROR_UNSUPPORTED && strstr(error, "before exact export"),
                   "refuse a derivative after depth or sample coverage closed WQM");
         else
            expect(status == LCO_SUCCESS, error);
         lco_program_finish(&program);
         ralloc_free(b.shader);
      }
   }
}

void
test_fragment_derivative_contract(void)
{
   check_derivatives(false, false, false);
   check_derivatives(false, true, false);
   check_derivatives(true, false, false);
   check_derivatives(true, true, false);
   check_derivatives(true, false, true);
   check_derivatives(true, true, true);

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "constant derivative components");
   nir_def *finite = nir_imm_float(&b, 1.0f);
   nir_def *infinity = nir_imm_int(&b, 0x7f800000);
   nir_def *dx = nir_ddx(&b, nir_vec2(&b, finite, infinity));
   nir_def *zero = nir_imm_int(&b, 0);
   nir_store_ssbo(&b, dx, zero, zero, .write_mask = 3, .align_mul = 4);
   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
          LCO_SUCCESS, error);
   unsigned permutations = 0, quad_subtractions = 0;
   for (size_t block = 0; block < program.block_count; ++block) {
      for (size_t i = 0; i < program.blocks[block]->instruction_count; ++i) {
         const enum lco_opcode op = program.blocks[block]->instructions[i]->opcode;
         permutations += op == LCO_OPCODE_P_QUAD_PERM;
         quad_subtractions += op == LCO_OPCODE_P_QUAD_SUB;
      }
   }
   expect(permutations == 1 && quad_subtractions == 1,
          "only the non-finite derivative needs a broadcast and quad subtraction");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}
