/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

/* control selection tests, moved out of test_lco.c (F-CLN-11). */

#include "tests/lco_eval.h"
#include "lco_alloc.h"
#include "lco_branch.h"
#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_compiler.h"
#include "lco_gather.h"
#include "lco_isel.h"
#include "lco_mask.h"
#include "lco_liveness.h"
#include "lco_nir_internal.h"
#include "lco_dag.h"
#include "lco_effects.h"
#include "lco_exec_lower.h"
#include "lco_pack.h"
#include "lco_passes.h"
#include "lco_schedule_post_ra.h"
#include "lco_streamout.h"
#include "lco_wait_class.h"
#include "instruction_selection/lco_instruction_selection.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

/* WP-18 / SCHED-001 and WP-22a: called from test_sink_pure_alu_shortens_range()
 * because registering them needs tests/test_lco.c + tests/lco_test_util.h (out
 * of these work packages' write scopes).  Both are reordering passes, so the
 * ALU-sink test is their host. */
void test_dag_permutation_contract(void);
void test_dag_gate_contract(void);

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lco_test_util.h"
#include "lco_ra_predicates.h"
#include "lco_test_shared.h"
#include "instruction_selection/lco_gs_plan.h"

/* Shared with test_lco.c (F-CLN-11). */

void
test_divergent_if_role_owners(void)
{
   struct lco_divergent_if_entry owners[LCO_DIVIF_ROLE_COUNT] = {0};
   struct lco_divergent_if_entry *roles[1][LCO_DIVIF_ROLE_COUNT] = {0};
   struct lco_divergent_if_plan plan = {.roles = roles, .block_count = 1};
   for (unsigned r = 0; r < LCO_DIVIF_ROLE_COUNT; ++r)
      expect(lco_divif_claim(&plan, 0, r, &owners[r]), "each distinct role fits at the same block");
   for (unsigned r = 0; r < LCO_DIVIF_ROLE_COUNT; ++r)
      expect(!lco_divif_claim(&plan, 0, r, &owners[0]) && lco_divif_role(&plan, 0, r) == &owners[r],
             "a second claim cannot replace the role owner");
}

void
test_loop_dispatch_edges(void)
{
   /* Exercise layouts where the next block is the exit, continue, or a
    * separate predecessor whose fallthrough enters the shared exit. */
   static const unsigned layouts[][3] = {{2, 1, 3}, {1, 3, 2}, {3, 2, 1}};
   for (unsigned i = 0; i < ARRAY_SIZE(layouts); ++i) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_block *blocks[4];
      for (unsigned b = 0; b < ARRAY_SIZE(blocks); ++b) {
         blocks[b] = lco_program_create_block(&program);
         expect(blocks[b], "create loop dispatch fixture");
      }
      const struct lco_block *continuing = blocks[layouts[i][0]];
      const struct lco_block *exit = blocks[layouts[i][1]];
      const struct lco_block *other = blocks[layouts[i][2]];
      struct lco_builder builder = lco_builder_init(&program, blocks[0]);
      struct lco_instr *term = lco_build_b(&builder, lco_constant(exit->index));
      struct lco_index pending = lco_temp(&program, LCO_REG_SGPR);
      expect(term && lco_lower_loop_dispatch(&builder, continuing, exit, pending),
             "lower the pending-lane decision");
      expect(term->srcs[0].kind == pending.kind && term->srcs[0].value == pending.value, "dispatch tests the pending lanes");
      const struct lco_block *taken = program.blocks[term->srcs[1].value];
      const struct lco_block *fallthrough = program.blocks[1];
      if (i == 2) {
         expect(program.block_count == 5 && fallthrough->instruction_count == 1 &&
                fallthrough->instructions[0]->opcode == LCO_OPCODE_B &&
                fallthrough->instructions[0]->srcs[0].value == continuing->index,
                "only the continuing lanes use the inserted edge");
         expect(other->index + 1 == exit->index, "preserve the separate fallthrough to exit");
         fallthrough = continuing;
      } else {
         expect(program.block_count == 4, "use the adjacent branch arm directly");
      }
      expect((term->opcode == LCO_OPCODE_CB && taken == continuing && fallthrough == exit) ||
             (term->opcode == LCO_OPCODE_CZB && taken == exit && fallthrough == continuing),
             "pending lanes continue and an empty mask exits");
      lco_program_finish(&program);
   }
   /* In either layout a stale true predicate with zero active lanes must
    * leave the loop. Also check both polarities with nonempty membership. */
   for (unsigned exit_first = 0; exit_first < 2; ++exit_first) {
      for (unsigned break_on_true = 0; break_on_true < 2; ++break_on_true) {
         struct lco_program program;
         lco_program_init(&program, MESA_SHADER_COMPUTE);
         struct lco_block *blocks[3];
         for (unsigned b = 0; b < 3; ++b) {
            blocks[b] = lco_program_create_block(&program);
            expect(blocks[b], "create masked exit arms");
         }
         struct lco_block *keep = blocks[1 + exit_first], *leave = blocks[2 - exit_first];
         program.selection_exec = lco_fixed(LCO_REG_SGPR, 8);
         struct lco_builder builder = lco_builder_init(&program, blocks[0]);
         expect(lco_lower_masked_loop_branch(&builder, lco_fixed(LCO_REG_SGPR, 9), break_on_true,
                                             keep, leave), "lower masked exit in either layout");
         builder = lco_builder_init(&program, keep);
         expect(lco_build_s_mov_b32(&builder, lco_fixed(LCO_REG_SGPR, 10), lco_constant(1)) &&
                lco_build_exit(&builder), "mark the continuing arm");
         builder = lco_builder_init(&program, leave);
         expect(lco_build_exit(&builder), "end the breaking arm");
         for (unsigned live = 0; live < 2; ++live) {
            for (unsigned pred = 0; pred < 2; ++pred) {
               struct lco_eval state;
               lco_eval_init(&state, 0);
               state.sgpr[8] = live;
               state.sgpr[9] = pred;
               expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
               expect(state.sgpr[10] == (live && pred != break_on_true),
                      "only members satisfying the continuing condition reach that arm");
            }
         }
         lco_program_finish(&program);
      }
   }
}

void
test_use_before_definition(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_VERTEX);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_instr *instr = lco_instr_create(LCO_OPCODE_P_COPY);
   expect(block && instr, "create copy pseudo");

   struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_instr_set_def(instr, 0, value), "set same-instruction definition");
   expect(lco_instr_set_src(instr, 0, value), "set undefined source");
   expect(lco_block_add_instr(block, instr), "append copy pseudo");

   char error[160];
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "use before definition rejected");
   lco_program_finish(&program);
}

/* A loop header may read a value that both of its predecessors write, even
 * when both writes sit in higher-indexed blocks: the definition walk in the
 * validator and the register allocator both visit blocks in index order and
 * used to reject exactly that shape ("use before definition t0",
 * "temporary t0 has no compatible assignment"), which the GS shaders of
 * dEQP-VK.clipping.user_defined.*_dynamic_index.vert_geom.* hit. */
void
test_definition_flow_loop_header(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_VERTEX);
   struct lco_index induction = lco_temp(&program, LCO_REG_SGPR);

   /* BB0: entry jumps forward, over the read, to the first definition. */
   struct lco_block *entry = lco_program_create_block(&program);
   expect(entry != NULL, "create flow entry block");
   struct lco_builder builder = lco_builder_init(&program, entry);
   expect(lco_build_b(&builder, lco_constant(2)), "flow entry branch");

   /* BB1: loop header; the read has no earlier definition in index order. */
   struct lco_block *header = lco_program_create_block(&program);
   expect(header != NULL, "create flow loop header");
   builder = lco_builder_init(&program, header);
   struct lco_index copy = lco_temp(&program, LCO_REG_SGPR);
   expect(append_copy(&builder, copy, induction) != NULL,
          "loop header induction read");
   expect(lco_build_b(&builder, lco_constant(3)), "flow header branch");

   /* BB2: first definition, reached from the entry. */
   struct lco_block *first = lco_program_create_block(&program);
   expect(first != NULL, "create first definition block");
   builder = lco_builder_init(&program, first);
   expect(append_copy(&builder, induction, lco_constant(0)) != NULL,
          "first induction definition");
   expect(lco_build_b(&builder, lco_constant(1)), "first definition branch");

   /* BB3: second definition (the loop latch). */
   struct lco_block *second = lco_program_create_block(&program);
   expect(second != NULL, "create second definition block");
   builder = lco_builder_init(&program, second);
   expect(append_copy(&builder, induction, lco_constant(1)) != NULL,
          "second induction definition");
   expect(lco_build_b(&builder, lco_constant(1)), "second definition branch");

   char error[160];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "loop header read is defined on every path");
   unsigned num_sgprs = 0;
   unsigned num_vgprs = 0;
   expect(lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                               sizeof(error)),
          "loop header value is allocated from its read");
   lco_program_finish(&program);
}

void
test_definition_flow_undefined_predecessor(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_VERTEX);
   struct lco_index induction = lco_temp(&program, LCO_REG_SGPR);

   /* BB0: the entry reaches the read without defining the value. */
   struct lco_block *entry = lco_program_create_block(&program);
   expect(entry != NULL, "create undefined entry block");
   struct lco_builder builder = lco_builder_init(&program, entry);
   expect(lco_build_b(&builder, lco_constant(1)), "undefined entry branch");

   struct lco_block *header = lco_program_create_block(&program);
   expect(header != NULL, "create undefined loop header");
   builder = lco_builder_init(&program, header);
   struct lco_index copy = lco_temp(&program, LCO_REG_SGPR);
   expect(append_copy(&builder, copy, induction) != NULL,
          "undefined induction read");
   expect(lco_build_b(&builder, lco_constant(2)), "undefined header branch");

   struct lco_block *def = lco_program_create_block(&program);
   expect(def != NULL, "create late definition block");
   builder = lco_builder_init(&program, def);
   expect(append_copy(&builder, induction, lco_constant(0)) != NULL,
          "late induction definition");
   expect(lco_build_b(&builder, lco_constant(1)), "late definition branch");

   char error[160];
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "read reachable without a definition rejected");
   lco_program_finish(&program);
}

/* P0-R4: the phi plan, the divergent if/loop plans and the selector all
 * allocate before a program exists.  This shader carries a real nir_phi, so
 * sweeping the allocation hook drives those paths under failure and requires
 * a diagnostic, no live compiler block left behind, and the OOM status the
 * driver maps for every other allocation failure. */
void
test_select_oom_cleanup_phi(void)
{
   lco_alloc_accounting(true);
   lco_alloc_accounting_reset();
   const struct lco_compile_options options = { .validate_ir = true };
   /* Warm the process-lifetime caches (flag table, codegen fingerprint) so the
    * invariant below is "this compile left nothing behind", not "the process
    * has never cached anything". */
   {
      nir_shader *warm = build_divergent_while_break_shader();
      struct lco_binary warm_binary = {0};
      expect(lco_compile_shader_nir(warm, &options, &warm_binary) ==
                LCO_SUCCESS,
             "the phi OOM fixture compiles without an injected failure");
      lco_binary_finish(&warm_binary);
      ralloc_free(warm);
      if (getenv("LCO_ALLOC_DUMP"))
         lco_alloc_dump_live(stderr);
   }
   const size_t baseline = lco_alloc_live_blocks();
   {
      /* A second successful compile must not grow the outstanding set: the
       * instruction arrays are grown by wrapper TUs and released by
       * lco_program_finish, so both sides have to use the same allocator
       * (before that, every compile left a phantom block behind). */
      nir_shader *again = build_divergent_while_break_shader();
      struct lco_binary again_binary = {0};
      expect(lco_compile_shader_nir(again, &options, &again_binary) ==
                LCO_SUCCESS,
             "the phi fixture compiles a second time");
      lco_binary_finish(&again_binary);
      ralloc_free(again);
      if (lco_alloc_live_blocks() != baseline)
         fprintf(stderr, "oom-account base=%zu live=%zu\n", baseline,
                 lco_alloc_live_blocks());
      expect(lco_alloc_live_blocks() == baseline,
             "a successful compile leaves the outstanding set unchanged");
   }
   bool saw_failure = false, saw_success = false, saw_wrong_status = false;
   for (unsigned nth = 1; nth < 256; ++nth) {
      nir_shader *shader = build_divergent_while_break_shader();
      struct lco_binary binary = {0};
      lco_alloc_fail_after(nth);
      const enum lco_status status =
         lco_compile_shader_nir(shader, &options, &binary);
      lco_alloc_fail_after(0);
      if (status == LCO_SUCCESS) {
         saw_success = true;
         lco_binary_finish(&binary);
         ralloc_free(shader);
         break;
      }
      saw_failure = true;
      /* A failed compile must release everything it allocated.  The sweep
       * used to leave one instruction behind per injected failure because the
       * builder released it with the plain deallocator; the reference count is
       * now exact, so this is an equality instead of a report. */
      if (lco_alloc_live_blocks() != baseline) {
         fprintf(stderr, "phi oom residual nth=%u live=%zu base=%zu\n", nth,
                 lco_alloc_live_blocks(), baseline);
         lco_alloc_dump_live(stderr);
      }
      expect(lco_alloc_live_blocks() == baseline,
             "a failed compile leaves the outstanding set unchanged");
      if (binary.error[0] == 0)
         fprintf(stderr,
                 "phi oom nth=%u status=%d failure=%d stage=%d has no message\n",
                 nth, (int)status, (int)binary.failure,
                 (int)binary.completed_stage);
      expect(binary.error[0] != 0,
             "a failed compile always reports a diagnostic");
      if (status != LCO_ERROR_OUT_OF_MEMORY)
         saw_wrong_status = true;
      expect(binary.failure == LCO_FAILURE_OUT_OF_MEMORY,
             "the structured failure reason is out of memory");
      lco_binary_finish(&binary);
      ralloc_free(shader);
   }
   expect(saw_failure && saw_success,
          "the selection hook fails at least one phi shader and then lets a "
          "clean one through");
   expect(!saw_wrong_status,
          "every injected allocation failure surfaces as out of memory");
}

/* A body break exits with the current induction value. The update on the
 * back edge only executes for invocations which continue. */
void
test_divergent_break_values(void)
{
   nir_shader *shader = build_divergent_while_break_shader();
   lco_canonicalize_divergent_terminators(shader);
   nir_validate_shader(shader, "after merging loop exits");
   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(shader, NULL, &program, error, sizeof(error)) ==
          LCO_SUCCESS, error);
   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);

   const uint32_t input[LCO_EVAL_LANES] = {1, 25, 26, 50, 99, 100, 101, 3};
   struct lco_eval state;
   lco_eval_init_lanes(&state, input, ARRAY_SIZE(input));
   for (unsigned i = 0; i < ARRAY_SIZE(input); ++i) {
      state.vgpr[0][i] = i;
      state.memory[i] = UINT32_MAX;
   }
   expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
   for (unsigned i = 0; i < ARRAY_SIZE(input); ++i) {
      unsigned expected = input[i];
      while (expected < 100 && expected * 2 <= 50)
         expected *= 2;
      expect(state.memory[i] == expected, "each lane publishes its value at the taken exit");
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(shader);
}

static void
check_break_after_inner_loop(mesa_shader_stage stage)
{
   nir_builder b = nir_builder_init_simple_shader(
      stage, &lco_nir_options, "divergent break after inner loop");
   nir_def *lane;
   if (stage == MESA_SHADER_COMPUTE) {
      b.shader->info.workgroup_size[0] = LCO_EVAL_LANES;
      lane = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   } else {
      /* Pixel centers 8.5 through 15.5 encode the column in bits 22:20. */
      nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
      lane = nir_iand_imm(&b, nir_ushr_imm(&b, x, 20), 7);
   }
   nir_def *outer_count = nir_decl_reg(&b, 1, 32, 0);
   nir_def *inner_count = nir_decl_reg(&b, 1, 32, 0);
   nir_def *total = nir_decl_reg(&b, 1, 32, 0);
   nir_store_reg(&b, nir_imm_int(&b, 0), outer_count);
   nir_store_reg(&b, nir_imm_int(&b, 0), total);
   nir_loop *outer = nir_push_loop(&b);
   nir_store_reg(&b, nir_imm_int(&b, 0), inner_count);
   nir_loop *inner = nir_push_loop(&b);
   nir_store_reg(&b, nir_iadd_imm(&b, nir_load_reg(&b, total), 1), total);
   nir_def *j = nir_iadd_imm(&b, nir_load_reg(&b, inner_count), 1);
   nir_store_reg(&b, j, inner_count);
   nir_break_if(&b, nir_ult(&b, nir_iand_imm(&b, lane, 1), j));
   nir_pop_loop(&b, inner);
   nir_def *i = nir_iadd_imm(&b, nir_load_reg(&b, outer_count), 1);
   nir_store_reg(&b, i, outer_count);
   nir_break_if(&b, nir_ult(&b, lane, i));
   nir_pop_loop(&b, outer);
   nir_store_ssbo(&b, nir_load_reg(&b, total), nir_imm_int(&b, 0),
                  nir_ishl_imm(&b, lane, 2), .align_mul = 4, .write_mask = 1);
   nir_lower_reg_intrinsics_to_ssa(b.shader);
   lco_canonicalize_divergent_terminators(b.shader);
   nir_validate_shader(b.shader, "divergent outer break");

   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
          LCO_SUCCESS, error);
   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
   const uint32_t masks[] = {BITFIELD_MASK(LCO_EVAL_LANES), 0x5d};
   for (unsigned m = 0; m < ARRAY_SIZE(masks); ++m) {
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.mask[0] = masks[m];
      memset(state.memory, 0xa5, sizeof(state.memory));
      for (unsigned l = 0; l < LCO_EVAL_LANES; ++l) {
         if (stage == MESA_SHADER_COMPUTE)
            state.vgpr[0][l] = l;
         else
            state.vgpr[12][l] = fui(l + 8.5f);
      }
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned l = 0; l < LCO_EVAL_LANES; ++l) {
         uint32_t expected = masks[m] & BITFIELD_BIT(l) ? (1 + (l & 1)) * (l + 1) : 0xa5a5a5a5;
         expect(state.memory[l] == expected, "only covered lanes complete their outer iterations");
      }
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_break_after_inner_loop(void)
{
   check_break_after_inner_loop(MESA_SHADER_COMPUTE);
   check_break_after_inner_loop(MESA_SHADER_FRAGMENT);
}

void
test_early_exit_phi_sources(void)
{
   for (unsigned count = 2; count <= 3; ++count) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &lco_nir_options, "early-exit predecessor identities");
      b.shader->info.workgroup_size[0] = LCO_EVAL_LANES;
      nir_def *lane = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *values[3];
      nir_block *preds[3];
      for (unsigned i = 0; i < count; ++i)
         values[i] = nir_imm_int(&b, 11 * (i + 1));
      nir_loop *loop = nir_push_loop(&b);
      for (unsigned i = 0; i + 1 < count; ++i) {
         nir_if *arm = nir_push_if(&b, nir_ieq_imm(&b, lane, i));
         preds[i] = nir_cursor_current_block(b.cursor);
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, arm);
      }
      preds[count - 1] = nir_cursor_current_block(b.cursor);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, loop);
      nir_phi_instr *phi = nir_phi_instr_create(b.shader);
      nir_def_init(&phi->instr, &phi->def, 1, 32);
      for (unsigned i = 0; i < count; ++i)
         nir_phi_instr_add_src(phi, preds[i], values[i]);
      nir_builder_instr_insert(&b, &phi->instr);
      nir_store_ssbo(&b, &phi->def, nir_imm_int(&b, 0), nir_ishl_imm(&b, lane, 2),
                     .align_mul = 4, .write_mask = 1);
      nir_validate_shader(b.shader, "early-exit phi arity");
      char error[160];
      const nir_src *taken, *other;
      for (unsigned i = 0; i < count; ++i) {
         enum lco_status status = lco_early_exit_phi_sources(
            phi, preds[i], &taken, &other, error, sizeof(error));
         if (count == 2) {
            expect(status == LCO_SUCCESS, "two distinct exit predecessors");
            expect(taken->ssa == values[i] && other->ssa == values[1 - i],
                   "flag selects the break predecessor in either arm");
         } else {
            expect(status == LCO_ERROR_UNSUPPORTED && strstr(error, "3 sources"),
                   "a two-way exit flag cannot select three values");
         }
      }
      /* A missing source and a duplicate identity are malformed even when
       * the exit has three CFG predecessors. */
      nir_phi_src *last = nir_phi_get_src_from_block(phi, preds[count - 1]);
      last->pred = preds[0];
      expect(lco_early_exit_phi_sources(phi, preds[0], &taken, &other, error,
                                        sizeof(error)) == LCO_ERROR_INVALID_IR,
             "duplicate exit edge");
      last->pred = preds[count - 1];

      if (count == 3) {
         nir_src_rewrite(&last->src, values[1]);
         expect(lco_early_exit_phi_sources(phi, preds[0], &taken, &other, error,
                                           sizeof(error)) == LCO_SUCCESS &&
                taken->ssa == values[0] && other->ssa == values[1],
                "a two-way exit flag can select a shared fallback value");
         nir_src_rewrite(&last->src, values[2]);
      }

      /* Follow the same valid NIR through normal loop simplification. The
       * resulting shader must publish the value from each original edge. */
      struct lco_binary normal = {0};
      expect(lco_compile_shader_nir(b.shader, NULL, &normal) == LCO_SUCCESS,
             normal.error);
      struct lco_program program = {0};
      struct lco_binary replay = {0};
      expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS, error);
      expect(lco_compile_program(&program, NULL, &replay) == LCO_SUCCESS, replay.error);
      expect(replay.code_size == normal.code_size &&
             !memcmp(replay.code, normal.code, normal.code_size),
             "replay the normal exit-phi program");
      struct lco_eval state;
      lco_eval_init(&state, 0);
      memset(state.memory, 0xa5, sizeof(state.memory));
      for (unsigned i = 0; i < LCO_EVAL_LANES; ++i)
         state.vgpr[0][i] = i;
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned i = 0; i < ARRAY_SIZE(state.memory); ++i) {
         const uint32_t expected = i < LCO_EVAL_LANES ? 11 * MIN2(i + 1, count)
                                                      : 0xa5a5a5a5u;
         expect(state.memory[i] == expected, "each lane stores its original exit value");
      }
      lco_program_finish(&program);
      lco_binary_finish(&replay);
      lco_binary_finish(&normal);
      ralloc_free(b.shader);
   }
}

/* The exit reads x directly from the header. Lanes that leave at k must
 * retain x even when the same physical register is written on the latch. */
void
test_loop_header_exit_values(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "per-lane header value at break");
   b.shader->info.workgroup_size[0] = LCO_EVAL_LANES;
   nir_def *lane = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *offset = nir_ishl_imm(&b, lane, 2);
   nir_def *input = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), offset,
                                  .align_mul = 4);
   nir_def *limit = nir_iand_imm(&b, input, 7);
   nir_def *seed = nir_iadd_imm(&b, lane, 11);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_block *entry = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_cursor_current_block(b.cursor);
   nir_phi_instr *iteration = nir_phi_instr_create(b.shader);
   nir_phi_instr *value = nir_phi_instr_create(b.shader);
   nir_def_init(&iteration->instr, &iteration->def, 1, 32);
   nir_def_init(&value->instr, &value->def, 1, 32);
   nir_phi_instr_add_src(iteration, entry, zero);
   nir_phi_instr_add_src(value, entry, seed);
   nir_def *header_result = nir_ixor(&b, &value->def, nir_imm_int(&b, 0x315));
   nir_break_if(&b, nir_uge(&b, &iteration->def, limit));
   nir_def *next = nir_iadd_imm(&b, nir_imul_imm(&b, &value->def, 5), 3);
   nir_def *step = nir_iadd_imm(&b, &iteration->def, 1);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(iteration, latch, step);
   nir_phi_instr_add_src(value, latch, next);
   nir_instr_insert(nir_before_block(header), &iteration->instr);
   nir_instr_insert(nir_before_block(header), &value->instr);
   nir_pop_loop(&b, loop);
   nir_store_ssbo(&b, &value->def, nir_imm_int(&b, 0), offset,
                  .align_mul = 4, .write_mask = 1);
   nir_store_ssbo(&b, header_result, nir_imm_int(&b, 0),
                  nir_iadd_imm(&b, offset, 4 * LCO_EVAL_LANES),
                  .align_mul = 4, .write_mask = 1);
   nir_validate_shader(b.shader, "header carried exit value");

   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
          LCO_SUCCESS, error);
   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
   const uint32_t counts[][LCO_EVAL_LANES] = {
      {3, 3, 3, 3, 3, 3, 3, 3}, {0, 1, 5, 2, 7, 0, 3, 1},
   };
   for (unsigned c = 0; c < ARRAY_SIZE(counts); ++c) {
      struct lco_eval state;
      lco_eval_init_lanes(&state, counts[c], LCO_EVAL_LANES);
      for (unsigned i = 0; i < LCO_EVAL_LANES; ++i) {
         state.vgpr[0][i] = i;
         state.memory[i] = state.memory[LCO_EVAL_LANES + i] = UINT32_MAX;
      }
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned i = 0; i < LCO_EVAL_LANES; ++i) {
         uint32_t expected = 11 + i;
         for (unsigned k = 0; k < counts[c][i]; ++k)
            expected = 5 * expected + 3;
         if (state.memory[i] != expected)
            fprintf(stderr, "header case %u lane %u k %u: %u != %u\n",
                    c, i, counts[c][i], state.memory[i], expected);
         expect(state.memory[LCO_EVAL_LANES + i] == (expected ^ 0x315),
                "loop exit keeps the computed word from each lane's break iteration");
         expect(state.memory[i] == expected, "exit reads this lane's header value");
      }
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* P2/WP-22 (SCHED-003): the exec domain in the dependency model.
 *
 * A predicated write is gated by a lane-mask register that is not in its
 * operand list, and a write to the mask is a barrier for the memory operations
 * around it.  Neither relationship showed up as a graph edge, so a scheduler
 * could hoist a gated write out of the range where its gate is computed: the
 * instruction still encodes, the program runs the wrong lanes.
 *
 * The test asserts both halves - the builder creates the edges, and the
 * permutation contract refuses to lose them. */
void
test_dag_gate_contract(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the exec-domain block");
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index address = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_imm_b32(&builder, address, lco_constant(16)),
          "materialise the buffer address");
   /* The compare writes the physical predicate read by the load below. */
   expect(lco_build_v_cmp_lt_i32(&builder, lco_predicate(0),
                                 lco_fixed(LCO_REG_VGPR, 20),
                                 lco_fixed(LCO_REG_VGPR, 21)),
          "compute the gate mask");
   /* A predicated (buffer) load: its encoding has a PJ2 field, so it reads p0
    * without naming it. */
   struct lco_instr *gated = lco_instr_create(LCO_OPCODE_LOAD_V_BUFF_B32);
   expect(gated && lco_instr_set_def(gated, 0, value) &&
             lco_instr_set_src(gated, 0, address) &&
             lco_instr_set_src(gated, 1, lco_fixed(LCO_REG_SGPR, 8)) &&
             lco_instr_set_src(gated, 2, lco_constant(0)) &&
             lco_block_add_instr(block, gated),
          "emit the gated buffer load");
   gated->gate = lco_predicate(0);
   expect(lco_build_exit(&builder), "emit the exit");

   struct lco_dag_snapshot snapshot;
   expect(lco_dag_snapshot_program(&program, &snapshot),
          "snapshot the exec-domain graph");
   struct lco_instr *gated_at = block->instructions[2];
   struct lco_instr *gate_at = block->instructions[1];
   block->instructions[1] = gated_at;
   block->instructions[2] = gate_at;
   char error[256];
   error[0] = '\0';
   expect(!lco_dag_isomorphic(&snapshot, &program, error, sizeof(error)),
          "moving a gated write out of its gate's range is refused");
   /* put it back and check the contract still accepts the original order */
   block->instructions[1] = gate_at;
   block->instructions[2] = gated_at;
   error[0] = '\0';
   expect(lco_dag_isomorphic(&snapshot, &program, error, sizeof(error)),
          "the original order still verifies");
   lco_dag_snapshot_finish(&snapshot);
   lco_program_finish(&program);

   /* A legal reorder next to a gated write: swapping the two independent
    * materialisations must stay legal, or the new edges would freeze every
    * schedule. */
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create the legal-order block");
   builder = lco_builder_init(&program, block);
   const struct lco_index first = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index second = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_imm_b32(&builder, first, lco_constant(1)) &&
             lco_build_v_mov_imm_b32(&builder, second, lco_constant(2)),
          "materialise two independent constants");
   const struct lco_index gated_value = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *legal_gated = lco_instr_create(LCO_OPCODE_LOAD_V_BUFF_B32);
   expect(legal_gated && lco_instr_set_def(legal_gated, 0, gated_value) &&
             lco_instr_set_src(legal_gated, 0, first) &&
             lco_instr_set_src(legal_gated, 1, lco_fixed(LCO_REG_SGPR, 8)) &&
             lco_instr_set_src(legal_gated, 2, lco_constant(0)) &&
             lco_block_add_instr(block, legal_gated),
          "emit a gated load reading the first constant");
   expect(lco_build_exit(&builder), "emit the exit");
   expect(lco_dag_snapshot_program(&program, &snapshot),
          "snapshot the legal-order graph");
   struct lco_instr *swapped = block->instructions[0];
   block->instructions[0] = block->instructions[1];
   block->instructions[1] = swapped;
   error[0] = '\0';
   expect(lco_dag_isomorphic(&snapshot, &program, error, sizeof(error)),
          "two independent materialisations may still swap next to a gated "
          "write");
   lco_dag_snapshot_finish(&snapshot);
   lco_program_finish(&program);

   /* A workgroup barrier is an ordering point even though it has no wait
    * class. A scheduler must not move an LDS request across it. */
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create the barrier permutation block");
   builder = lco_builder_init(&program, block);
   const struct lco_index barrier_address = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index barrier_value = lco_fixed(LCO_REG_VGPR, 1);
   expect(lco_build_barrier(&builder) &&
             lco_build_load_sm_b32(&builder, barrier_value, barrier_address) &&
             lco_build_exit(&builder),
          "build a barrier and LDS load");
   expect(lco_dag_snapshot_program(&program, &snapshot),
          "snapshot the barrier dependency graph");
   struct lco_instr *barrier = block->instructions[0];
   block->instructions[0] = block->instructions[1];
   block->instructions[1] = barrier;
   error[0] = '\0';
   expect(!lco_dag_isomorphic(&snapshot, &program, error, sizeof(error)),
          "moving an LDS request before a barrier is refused");
   lco_dag_snapshot_finish(&snapshot);
   lco_program_finish(&program);
}

/* P2/WP-22 (SCHED-005): the permutation contract as a graph property.
 *
 * The pass runner used to compare a count fingerprint ("same opcodes, same
 * operand counts, same order-insensitive multiset") before and after a
 * reordering pass.  That accepts a swap which puts a consumer before its
 * producer, which is exactly the thing a scheduler must never do.
 *
 * lco_dag_isomorphic() compares the dependency graphs instead: same instruction
 * objects, every old edge still pointing forward, and no edge the old order did
 * not have.  These are the four cases a scheduler can produce: a legal swap of
 * independent work, a swap that breaks a def-use edge, a swap across the
 * conservative memory ordering, and a changed instruction count. */
void
test_dag_permutation_contract(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the permutation block");
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index left = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index right = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index product = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_imm_b32(&builder, left, lco_constant(1)),
          "materialise the left operand");
   expect(lco_build_v_mov_imm_b32(&builder, right, lco_constant(2)),
          "materialise the right operand");
   expect(lco_build_v_mul_f32(&builder, product, left, right),
          "multiply both");
   expect(lco_build_exit(&builder), "emit the exit");

   struct lco_dag_snapshot snapshot;
   expect(lco_dag_snapshot_program(&program, &snapshot),
          "snapshot the dependency graph");
   char error[256];

   /* 1) A legal swap: the two materialisations do not depend on each other. */
   struct lco_instr *first = block->instructions[0];
   block->instructions[0] = block->instructions[1];
   block->instructions[1] = first;
   error[0] = '\0';
   expect(lco_dag_isomorphic(&snapshot, &program, error, sizeof(error)),
          "swapping two independent instructions keeps the dependency graph");
   /* put it back */
   first = block->instructions[0];
   block->instructions[0] = block->instructions[1];
   block->instructions[1] = first;

   /* 2) A swap that breaks the def-use edge: the consumer first. */
   struct lco_instr *consumer = block->instructions[2];
   block->instructions[2] = block->instructions[0];
   block->instructions[0] = consumer;
   error[0] = '\0';
   expect(!lco_dag_isomorphic(&snapshot, &program, error, sizeof(error)),
          "moving a consumer before its producer is refused");
   /* put it back */
   consumer = block->instructions[0];
   block->instructions[0] = block->instructions[2];
   block->instructions[2] = consumer;

   struct lco_instr *saved_exit = block->instructions[3];
   block->instructions[3] = block->instructions[0];
   expect(!lco_dag_isomorphic(&snapshot, &program, error, sizeof(error)),
          "repeating an identity cannot replace the missing instruction");
   block->instructions[3] = saved_exit;

   /* 3) An instruction count change is not a permutation at all.  (The builder
    * refuses to append after the terminator, so the extra instruction goes in
    * before the exit.) */
   struct lco_instr *extra = lco_instr_create(LCO_OPCODE_V_MOV_IMM_B32);
   expect(extra && lco_instr_set_def(extra, 0, lco_temp(&program, LCO_REG_VGPR)) &&
             lco_instr_set_src(extra, 0, lco_constant(7)) &&
             lco_block_insert_instr_at(block, 3, extra),
          "insert one more instruction before the exit");
   error[0] = '\0';
   expect(!lco_dag_isomorphic(&snapshot, &program, error, sizeof(error)),
          "adding an instruction is refused");
   lco_dag_snapshot_finish(&snapshot);
   lco_program_finish(&program);

   /* 4) The memory ordering counts too: two wait-class producers are
    * conservatively ordered against each other even when they share no
    * register, so swapping them is a lost dependency, not a free reorder. */
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create the memory permutation block");
   builder = lco_builder_init(&program, block);
   const struct lco_index address = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index stored = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_imm_b32(&builder, address, lco_constant(16)) &&
             lco_build_v_mov_imm_b32(&builder, stored, lco_constant(3)),
          "materialise the memory operands");
   struct lco_instr *load = lco_instr_create(LCO_OPCODE_LOAD_SM_B32);
   expect(load && lco_instr_set_def(load, 0, value) &&
             lco_instr_set_src(load, 0, address) &&
             lco_block_add_instr(block, load),
          "emit the load");
   struct lco_instr *store = lco_instr_create(LCO_OPCODE_STORE_SM_B32);
   expect(store && lco_instr_set_src(store, 0, stored) &&
             lco_instr_set_src(store, 1, address) &&
             lco_block_add_instr(block, store),
          "emit the store");
   expect(lco_build_exit(&builder), "emit the exit");
   expect(lco_dag_snapshot_program(&program, &snapshot),
          "snapshot the memory dependency graph");
   /* A load and a store that share no register still may not swap places. */
   struct lco_instr *load_pos = block->instructions[2];
   struct lco_instr *store_pos = block->instructions[3];
   block->instructions[2] = store_pos;
   block->instructions[3] = load_pos;
   error[0] = '\0';
   expect(!lco_dag_isomorphic(&snapshot, &program, error, sizeof(error)),
          "swapping two memory operations is refused: their order is a "
          "dependency");
   lco_dag_snapshot_finish(&snapshot);
   lco_program_finish(&program);
}

void
test_cross_block_scc_writer(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder b[4];
   for (unsigned i = 0; i < ARRAY_SIZE(b); ++i)
      b[i] = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index input = lco_fixed(LCO_REG_SGPR, 8);
   struct lco_index result = lco_fixed(LCO_REG_VGPR, 3);
   struct lco_instr *move = lco_build_s_mov_b32(&b[0], lco_fixed(LCO_REG_SGPR, 9), input);
   struct lco_instr *cmp = lco_build_s_cmp_imm_ne_i32(&b[0], lco_scc(), input, lco_constant(0));
   expect(move && cmp && lco_build_b(&b[0], lco_constant(1)) &&
             lco_build_cb(&b[1], lco_scc(), lco_constant(3)) &&
             lco_build_v_mov_imm_b32(&b[2], result, lco_constant(11)) && lco_build_exit(&b[2]) &&
             lco_build_v_mov_imm_b32(&b[3], result, lco_constant(23)) && lco_build_exit(&b[3]),
          "branch on the predecessor's comparison");

   struct lco_dag_snapshot snapshot;
   expect(lco_dag_snapshot_program(&program, &snapshot), "snapshot SCC reaching the successor");
   char error[192] = {0};
   b[0].block->instructions[0] = cmp;
   b[0].block->instructions[1] = move;
   expect(!lco_dag_isomorphic(&snapshot, &program, error, sizeof(error)) &&
             strstr(error, "SCC exit writer changed") && strstr(error, "s_mov_b32"),
          "the successor would see the move's implicit condition write");
   b[0].block->instructions[0] = move;
   b[0].block->instructions[1] = cmp;
   expect(lco_dag_isomorphic(&snapshot, &program, error, sizeof(error)), "preserve the outgoing comparison");

   struct lco_eval state;
   for (unsigned bit = 0; bit < 2; ++bit) {
      lco_eval_init(&state, 0);
      state.sgpr[8] = bit;
      expect(lco_eval_run(&program, &state) && state.vgpr[3][0] == (bit ? 23 : 11),
             "the successor takes the arm selected by the original comparison");
   }
   lco_dag_snapshot_finish(&snapshot);
   lco_program_finish(&program);
}

/* The two arms define the same physical register through different pipes.
 * Both paths reach the reader along descending block indices (5 -> 4 -> 3
 * -> 2). A check in one arm cannot drain the other arm's definition. */
void
test_hazard_verifier_across_blocks(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder b[7];
   for (unsigned i = 0; i < ARRAY_SIZE(b); ++i)
      b[i] = lco_builder_init(&program, lco_program_create_block(&program));

   const struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index high = lco_fixed(LCO_REG_VGPR, 1);
   const struct lco_index value = lco_fixed(LCO_REG_VGPR, 2);
   const struct lco_index sink = lco_fixed(LCO_REG_VGPR, 3);
   const struct lco_index predicate = lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE);
   expect(lco_build_czb(&b[0], predicate, lco_constant(6)) &&
          lco_build_load_v_flat_b32(&b[1], value, addr, high,
                                    lco_fixed(LCO_REG_SGPR, 0),
                                    lco_fixed(LCO_REG_SGPR, 1)) &&
          lco_build_b(&b[1], lco_constant(5)) &&
          lco_build_load_sm_b32(&b[6], value, addr),
          "build reachable vector and shared-memory producers");
   struct lco_instr *arm_wait = lco_build_check(&b[6]);
   expect(arm_wait && lco_build_b(&b[6], lco_constant(5)),
          "join after the shared-memory wait");
   for (unsigned i = 5; i > 2; --i)
      expect(lco_build_b(&b[i], lco_constant(i - 1)), "continue toward reader");
   struct lco_instr *join_wait = lco_build_check(&b[2]);
   expect(join_wait && lco_build_v_mov_b32(&b[2], sink, value) &&
          lco_build_exit(&b[2]), "read the value after the join");

   char error[192];
   arm_wait->check_domain = 2;  /* vector memory */
   join_wait->check_domain = 2;
   expect(!lco_verify_hazard_waits(&program, error, sizeof(error)),
          "the shared load reaches the reader despite both vector waits");
   arm_wait->check_domain = 8;  /* shared memory */
   expect(lco_verify_hazard_waits(&program, error, sizeof(error)),
          "each arm's producer is drained before the read");
   join_wait->check_domain = 8;
   expect(!lco_verify_hazard_waits(&program, error, sizeof(error)),
          "the shared arm's wait cannot drain the vector arm");
   join_wait->check_domain = 0xf;
   expect(lco_verify_hazard_waits(&program, error, sizeof(error)),
          "a full wait covers both incoming definitions");
   lco_program_finish(&program);

   /* The first iteration reads a live-in. The next reads the load that the
    * previous iteration issued after that read, even in a single-block CFG. */
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder loop = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_instr *wait = lco_build_check(&loop);
   expect(wait && lco_build_v_mov_b32(&loop, sink, value) &&
          lco_build_load_sm_b32(&loop, value, addr) &&
          lco_build_b(&loop, lco_constant(0)), "build a loop-carried load");
   wait->check_domain = 2;
   expect(!lco_verify_hazard_waits(&program, error, sizeof(error)),
          "a subsequent iteration reads the preceding iteration's LDS value");
   wait->check_domain = 8;
   expect(lco_verify_hazard_waits(&program, error, sizeof(error)),
          "waiting at the loop head also covers the back edge");
   lco_program_finish(&program);
}

void
test_nested_loop_pins(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *blocks[5];
   for (unsigned i = 0; i < ARRAY_SIZE(blocks); i++) {
      blocks[i] = lco_program_create_block(&program);
      expect(blocks[i] != NULL, "create nested loop blocks");
   }
   struct lco_index outer = lco_temp(&program, LCO_REG_SGPR);
   struct lco_index inner = lco_temp(&program, LCO_REG_SGPR);
   struct lco_index cond = lco_temp(&program, LCO_REG_SGPR);
   struct lco_builder b = lco_builder_init(&program, blocks[0]);
   append_copy(&b, outer, lco_constant(7));
   expect(lco_build_b(&b, lco_constant(1)), "enter outer loop");
   b = lco_builder_init(&program, blocks[1]);
   append_copy(&b, inner, lco_constant(3));
   expect(lco_build_b(&b, lco_constant(2)), "enter inner loop");
   b = lco_builder_init(&program, blocks[2]);
   expect(lco_build_s_cmp_ge_i32(&b, cond, inner, outer) &&
          lco_build_cb(&b, cond, lco_constant(2)), "inner loop latch");
   b = lco_builder_init(&program, blocks[3]);
   expect(lco_build_cb(&b, cond, lco_constant(1)), "outer loop latch");
   b = lco_builder_init(&program, blocks[4]);
   expect(lco_build_exit(&b), "exit nested loops");
   uint32_t defs[3], pins[3];
   bool carried[3];
   expect(program.next_temp == ARRAY_SIZE(defs) &&
          lco_first_defs(&program, NULL, defs, NULL) &&
          lco_program_mark_loop_carried(&program, defs, carried, pins) &&
          pins[inner.value] == 2 && pins[outer.value] == 3,
          "only the outer invariant needs a register through the outer latch");
   lco_program_finish(&program);
}

/* The bulk loop-carried summary must agree with the per-use query it replaces,
 * use for use.  The graph defines a value in the preheader, reads it in the
 * header (a self back edge) and again in the exit, and defines a second value
 * in the header that is only read in the exit: the first is carried, the
 * second is not (the header dominates its definition).  Keeping both
 * implementations is deliberate - this test is the oracle. */
void
test_loop_carried_summary_matches_per_use_query(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *blocks[3];
   for (unsigned i = 0; i < 3; ++i) {
      blocks[i] = lco_program_create_block(&program);
      expect(blocks[i] != NULL, "create the loop-carried test blocks");
   }

   const struct lco_index cond = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index zero = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index carried = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index local = lco_temp(&program, LCO_REG_SGPR);

   const struct lco_index gate = lco_temp(&program, LCO_REG_LANE_MASK);

   struct lco_builder b = lco_builder_init(&program, blocks[0]);
   append_copy(&b, zero, lco_constant(0));
   append_copy(&b, gate, lco_constant(1));
   append_copy(&b, carried, lco_constant(7));
   expect(lco_build_b(&b, lco_constant(1)), "the preheader enters the header");

   b = lco_builder_init(&program, blocks[1]);
   expect(lco_build_s_cmp_ge_i32(&b, cond, carried, zero) != NULL,
          "the header reads the preheader value");
   struct lco_instr *move = lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 0), zero);
   expect(move != NULL, "build a loop with a gate-only mask use");
   move->gate = gate;
   append_copy(&b, local, lco_constant(3));
   expect(lco_build_s_cmp_ge_i32(&b, cond, local, zero) != NULL &&
             lco_build_cb(&b, cond, lco_constant(1)),
          "the header loops back to itself and falls through");

   b = lco_builder_init(&program, blocks[2]);
   expect(lco_build_s_cmp_ge_i32(&b, cond, carried, local) != NULL &&
             lco_build_exit(&b),
          "the exit reads both values and terminates");

   struct lco_cfg cfg;
   expect(lco_cfg_build(&program, &cfg) && cfg.resolvable &&
             lco_cfg_compute_idom(&cfg),
          "build and dominate the loop-carried graph");

   const uint32_t temp_count = program.next_temp;
   uint32_t *def_block = calloc(temp_count, sizeof(*def_block));
   bool *bulk = calloc(temp_count, sizeof(*bulk));
   bool *any_use = calloc(temp_count, sizeof(*any_use));
   expect(def_block && bulk && any_use,
          "allocate the loop-carried oracle arrays");
   expect(lco_first_defs(&program, NULL, def_block, NULL),
          "collect the first definition of every temporary");
   expect(lco_program_mark_loop_carried(&program, def_block, bulk, NULL),
          "compute the bulk loop-carried summary");

   for (size_t u = 0; u < program.block_count; ++u) {
      const struct lco_block *block = program.blocks[u];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned s = 0; s <= instr->num_srcs; ++s) {
            const struct lco_index src = s == instr->num_srcs ? instr->gate : instr->srcs[s];
            if (src.kind != LCO_INDEX_TEMP)
               continue;
            const bool expected = lco_cfg_use_is_loop_carried(
               &program, &cfg, src,
               def_block[src.value] == UINT32_MAX ? SIZE_MAX
                                                  : def_block[src.value],
               u, i);
            if (expected) {
               expect(bulk[src.value],
                      "every per-use carried answer is in the bulk summary");
               any_use[src.value] = true;
            }
         }
      }
   }
   for (uint32_t t = 0; t < temp_count; ++t) {
      if (bulk[t])
         expect(any_use[t],
                "the bulk summary is the union of the per-use answers");
   }
   expect(bulk[carried.value] && !bulk[local.value],
          "the preheader value is carried and the header-defined value is not");

   free(def_block);
   free(bulk);
   free(any_use);
   lco_cfg_finish(&cfg);
   lco_program_finish(&program);
}

/* A graph owns a snapshot of the successor relation. Retargeting a branch
 * requires a new graph, while repeated queries of the old graph remain valid. */
void
test_cfg_repeated_dominance(void)
{
   enum { block_count = 192 };
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   for (unsigned i = 0; i < block_count; ++i)
      expect(lco_program_create_block(&program) != NULL, "create the CFG chain");
   struct lco_builder head = lco_builder_init(&program, program.blocks[0]);
   struct lco_instr *branch =
      lco_build_cb(&head, lco_fixed(LCO_REG_SGPR, 8), lco_constant(2));
   struct lco_builder tail = lco_builder_init(&program, program.blocks[block_count - 1]);
   expect(branch && lco_build_exit(&tail), "construct the optional bypass");

   struct lco_cfg old;
   expect(lco_cfg_build(&program, &old) && lco_cfg_compute_idom(&old) &&
             lco_cfg_dominates(&old, 2, block_count - 1),
          "both entry paths traverse block two");
   /* While the old snapshot is live, let one path bypass block two as well. */
   branch->srcs[1] = lco_constant(3);
   struct lco_cfg changed, cold;
   expect(lco_cfg_build(&program, &changed) && lco_cfg_build(&program, &cold),
          "take two independent snapshots after retargeting the edge");
   lco_alloc_fail_after(1);
   bool built = lco_cfg_compute_idom(&changed);
   lco_alloc_fail_after(0);
   expect(!built && !changed.idom && !changed.depth, "failed cold construction can be retried");
   expect(lco_cfg_compute_idom(&changed) && lco_cfg_compute_idom(&cold),
          "build both changed dominator trees");
   lco_alloc_fail_after(1);
   bool reused = lco_cfg_compute_idom(&old) && lco_cfg_compute_idom(&changed);
   lco_alloc_fail_after(0);
   expect(reused, "repeated dominator queries use the already owned tree");
   expect(lco_cfg_dominates(&old, 2, block_count - 1) &&
             !lco_cfg_dominates(&changed, 2, block_count - 1),
          "the single changed edge affects only the new graph");
   for (unsigned i = 0; i < block_count; ++i) {
      expect(changed.idom[i] == cold.idom[i] && changed.depth[i] == cold.depth[i],
             "a reused tree agrees with cold construction at every block");
   }
   lco_cfg_finish(&old);
   lco_cfg_finish(&changed);
   lco_cfg_finish(&cold);
   lco_program_finish(&program);
}

/* The control-flow graph is built once and answers both dominance and the
 * must-definition query the validator and the register allocator share.  A
 * definition in a block that dominates the queried one is on every path in
 * (the loop-preheader case); a definition only one arm carries is not, and a
 * definition inside the queried block itself is not defined on entry. */
void
test_control_flow_dominance(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *blocks[4];
   for (unsigned i = 0; i < 4; ++i) {
      blocks[i] = lco_program_create_block(&program);
      expect(blocks[i] != NULL, "create the diamond test blocks");
   }

   const struct lco_index cond = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index zero = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index head_value = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index then_value = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index both_value = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index join_value = lco_temp(&program, LCO_REG_SGPR);

   struct lco_builder b = lco_builder_init(&program, blocks[0]);
   append_copy(&b, zero, lco_constant(0));
   append_copy(&b, head_value, lco_constant(1));
   expect(lco_build_s_cmp_ge_i32(&b, cond, zero, zero) != NULL &&
             lco_build_cb(&b, cond, lco_constant(2)),
          "the diamond head branches to the else arm");

   b = lco_builder_init(&program, blocks[1]);
   append_copy(&b, then_value, lco_constant(2));
   append_copy(&b, both_value, lco_constant(3));
   expect(lco_build_b(&b, lco_constant(3)), "the then arm joins");

   b = lco_builder_init(&program, blocks[2]);
   append_copy(&b, both_value, lco_constant(4));
   expect(lco_build_b(&b, lco_constant(3)), "the else arm joins");

   b = lco_builder_init(&program, blocks[3]);
   append_copy(&b, join_value, lco_constant(5));
   expect(lco_build_exit(&b), "the join exits");

   struct lco_cfg cfg;
   expect(lco_cfg_build(&program, &cfg) && cfg.resolvable,
          "build the control-flow graph");
   expect(lco_cfg_compute_idom(&cfg), "compute the dominator tree");
   expect(lco_cfg_dominates(&cfg, 0, 1) && lco_cfg_dominates(&cfg, 0, 2) &&
             lco_cfg_dominates(&cfg, 0, 3) && lco_cfg_dominates(&cfg, 3, 3) &&
             /* Neither arm dominates the join: the other arm can skip it. */
             !lco_cfg_dominates(&cfg, 1, 3) && !lco_cfg_dominates(&cfg, 2, 3) &&
             !lco_cfg_dominates(&cfg, 1, 2) && !lco_cfg_dominates(&cfg, 3, 1),
          "dominance follows the diamond, not the block order");

   expect(lco_program_temp_defined_on_entry_cfg(&cfg, &program,
                                                head_value.value, 3),
          "a dominating definition answers without the dataflow");
   expect(!lco_program_temp_defined_on_entry_cfg(&cfg, &program,
                                                 then_value.value, 3),
          "a definition on one arm only is not defined on entry to the join");
   expect(lco_program_temp_defined_on_entry_cfg(&cfg, &program,
                                                both_value.value, 3),
          "a definition on both arms is defined on entry to the join");
   expect(!lco_program_temp_defined_on_entry_cfg(&cfg, &program,
                                                 join_value.value, 3),
          "a definition inside the queried block is not defined on entry");
   expect(!lco_program_temp_defined_on_entry(&program, then_value.value, 3),
          "the single-query wrapper agrees with the prebuilt graph");
   {
      /* The all-blocks form (one dataflow per temporary) must agree with the
       * single-block query block for block. */
      bool both_defined[4] = {false, false, false, false};
      expect(lco_program_temp_defined_on_entry_all_cfg(
                &cfg, &program, both_value.value, both_defined) &&
                both_defined[3] && !both_defined[0],
             "the all-blocks query agrees on a both-arms definition");
      bool then_defined[4] = {false, false, false, false};
      expect(lco_program_temp_defined_on_entry_all_cfg(
                &cfg, &program, then_value.value, then_defined) &&
                !then_defined[3],
             "the all-blocks query keeps an arm-only definition out of the join");
   }
   lco_cfg_finish(&cfg);
   lco_program_finish(&program);
}

/* The entry has no predecessor from which this phi could read. */
void
test_optimize_rejects_a_leaked_phi(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the leaked-phi block");
   struct lco_instr *phi = lco_instr_create(LCO_OPCODE_P_PHI);
   expect(phi && lco_instr_set_def(phi, 0, lco_temp(&program, LCO_REG_VGPR)) &&
             lco_instr_set_src(phi, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_block_add_instr(block, phi),
          "build a phi that nobody lowered");

   expect(lco_optimize_program(&program) == LCO_ERROR_INVALID_IR,
          "the optimizer refuses a leaked phi");
   expect(program.failure == LCO_FAILURE_INVALID_IR,
          "the refusal carries the invalid-IR reason");
   lco_program_finish(&program);
}

/* A join with three predecessors: one copy per edge, each reading the source
 * the phi lists for that edge (the order is ascending predecessor index, which
 * is the order the CFG reports them in). */

/* M4: the de-SSA dominance statement.  A definition in a sibling arm is earlier
 * in program order (which the linear validator accepts) but cannot reach the
 * use, so the CFG-accurate check has to reject it; a definition in the entry
 * block dominates and is accepted. */
void
test_dominance_needs_a_reaching_definition(void)
{
   const struct lco_index predicate = lco_fixed(LCO_REG_LANE_MASK, 0);

   /* Accepted: the value is defined in the entry, both arms read it. */
   struct lco_program dominated;
   lco_program_init(&dominated, MESA_SHADER_COMPUTE);
   struct lco_block *entry = lco_program_create_block(&dominated);
   struct lco_block *left = lco_program_create_block(&dominated);
   struct lco_block *right = lco_program_create_block(&dominated);
   expect(entry && left && right, "create the dominated blocks");
   const struct lco_index shared = lco_temp(&dominated, LCO_REG_VGPR);
   struct lco_instr *define = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   struct lco_instr *branch = lco_instr_create(LCO_OPCODE_CB);
   expect(define && branch && lco_instr_set_def(define, 0, shared) &&
             lco_instr_set_src(define, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(define, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_block_add_instr(entry, define) &&
             lco_instr_set_src(branch, 0, predicate) &&
             lco_instr_set_src(branch, 1, lco_constant(2)) &&
             lco_block_add_instr(entry, branch),
          "define the value in the entry and branch");
   struct lco_block *arms[2] = {left, right};
   for (unsigned i = 0; i < 2; ++i) {
      struct lco_instr *use = lco_instr_create(LCO_OPCODE_V_ADD_F32);
      struct lco_instr *jump = lco_instr_create(LCO_OPCODE_B);
      expect(use && jump &&
                lco_instr_set_def(use, 0, lco_temp(&dominated, LCO_REG_VGPR)) &&
                lco_instr_set_src(use, 0, shared) &&
                lco_instr_set_src(use, 1, lco_fixed(LCO_REG_VGPR, 2)) &&
                lco_block_add_instr(arms[i], use) &&
                lco_instr_set_src(jump, 0, lco_constant(3)) &&
                lco_block_add_instr(arms[i], jump),
             "read the value in both arms");
   }
   struct lco_block *end = lco_program_create_block(&dominated);
   expect(end && lco_block_add_instr(end, lco_instr_create(LCO_OPCODE_EXIT)),
          "end both arms at the shared target");
   expect(lco_validate_dominance(&dominated, NULL, NULL, 0),
          "a definition in the entry dominates both arms");
   lco_program_finish(&dominated);

   /* Accepted: the value is defined once on each incoming edge and read in
    * the merge - the shape a phi lowers to.  Neither edge dominates the
    * merge, while every path through it defines the value, so this is not a
    * dominance violation; the pass only has a single-dominator statement for
    * temporaries with one definition (see lco_dominance.c's file comment). */
   struct lco_program phi_edges;
   lco_program_init(&phi_edges, MESA_SHADER_COMPUTE);
   entry = lco_program_create_block(&phi_edges);
   left = lco_program_create_block(&phi_edges);
   right = lco_program_create_block(&phi_edges);
   struct lco_block *merge = lco_program_create_block(&phi_edges);
   expect(entry && left && right && merge, "create the phi-edge blocks");
   branch = lco_instr_create(LCO_OPCODE_CB);
   expect(branch && lco_instr_set_src(branch, 0, predicate) &&
             lco_instr_set_src(branch, 1, lco_constant(2)) &&
             lco_block_add_instr(entry, branch),
          "branch to the phi edges");
   const struct lco_index carried = lco_temp(&phi_edges, LCO_REG_VGPR);
   struct lco_block *edge_blocks[2] = {left, right};
   for (unsigned i = 0; i < 2; ++i) {
      struct lco_instr *copy = lco_instr_create(LCO_OPCODE_V_ADD_F32);
      struct lco_instr *jump = lco_instr_create(LCO_OPCODE_B);
      expect(copy && jump && lco_instr_set_def(copy, 0, carried) &&
                lco_instr_set_src(copy, 0, lco_fixed(LCO_REG_VGPR, i)) &&
                lco_instr_set_src(copy, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
                lco_block_add_instr(edge_blocks[i], copy) &&
                lco_instr_set_src(jump, 0, lco_constant(3)) &&
                lco_block_add_instr(edge_blocks[i], jump),
             "define the carried value on this edge");
   }
   struct lco_instr *merge_read = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   struct lco_instr *merge_exit = lco_instr_create(LCO_OPCODE_EXIT);
   expect(merge_read && merge_exit &&
             lco_instr_set_def(merge_read, 0,
                               lco_temp(&phi_edges, LCO_REG_VGPR)) &&
             lco_instr_set_src(merge_read, 0, carried) &&
             lco_instr_set_src(merge_read, 1, lco_fixed(LCO_REG_VGPR, 2)) &&
             lco_block_add_instr(merge, merge_read) &&
             lco_block_add_instr(merge, merge_exit),
          "read the carried value in the merge");
   expect(lco_validate_dominance(&phi_edges, NULL, NULL, 0),
          "a definition on every incoming edge is not a dominance violation");
   lco_program_finish(&phi_edges);
   /* Rejected: the value is defined in the first arm only and read in the
    * second.  Program order says the definition comes first; the CFG says it
    * cannot reach. */
   struct lco_program sibling;
   lco_program_init(&sibling, MESA_SHADER_COMPUTE);
   entry = lco_program_create_block(&sibling);
   left = lco_program_create_block(&sibling);
   right = lco_program_create_block(&sibling);
   expect(entry && left && right, "create the sibling blocks");
   branch = lco_instr_create(LCO_OPCODE_CB);
   expect(branch && lco_instr_set_src(branch, 0, predicate) &&
             lco_instr_set_src(branch, 1, lco_constant(2)) &&
             lco_block_add_instr(entry, branch),
          "branch to the two arms");
   const struct lco_index arm_value = lco_temp(&sibling, LCO_REG_VGPR);
   define = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   expect(define && lco_instr_set_def(define, 0, arm_value) &&
             lco_instr_set_src(define, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(define, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_block_add_instr(left, define),
          "define the value in the first arm");
   const struct lco_index stolen = lco_temp(&sibling, LCO_REG_VGPR);
   struct lco_instr *read = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   expect(read && lco_instr_set_def(read, 0, stolen) &&
             lco_instr_set_src(read, 0, arm_value) &&
             lco_instr_set_src(read, 1, lco_fixed(LCO_REG_VGPR, 2)) &&
             lco_block_add_instr(right, read),
          "read it in the second arm");
   struct lco_block *joins[2] = {left, right};
   for (unsigned i = 0; i < 2; ++i) {
      struct lco_instr *jump = lco_instr_create(LCO_OPCODE_B);
      expect(jump && lco_instr_set_src(jump, 0, lco_constant(3)) &&
                lco_block_add_instr(joins[i], jump),
             "leave the arm");
   }
   struct lco_block *exit_block = lco_program_create_block(&sibling);
   expect(exit_block && lco_block_add_instr(exit_block,
                                            lco_instr_create(LCO_OPCODE_EXIT)),
          "end the sibling diamond");

   char error[192] = {0};
   expect(!lco_validate_dominance(&sibling, NULL, error, sizeof(error)),
          "a definition in a sibling arm does not reach the use");
   lco_program_finish(&sibling);
}

/* M4: a branch target is a block index, and the optimizer's
 * structural check refuses a target outside the block table.  The layout pass
 * would catch it later, but by then the diagnostic can only say that the offset
 * arithmetic went wrong. */
void
test_branch_targets_stay_inside_the_block_table(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_block *exit_block = lco_program_create_block(&program);
   expect(entry && exit_block, "create the branch blocks");
   struct lco_instr *jump = lco_instr_create(LCO_OPCODE_B);
   expect(jump && lco_instr_set_src(jump, 0, lco_constant(1)) &&
             lco_block_add_instr(entry, jump),
          "jump to the second block");
   struct lco_instr *final = lco_instr_create(LCO_OPCODE_EXIT);
   expect(final && lco_block_add_instr(exit_block, final), "end the program");
   char error[160];
   bool oom = false;
   expect(lco_program_indices_are_valid(&program) &&
          lco_validate_program(&program, false, error, sizeof(error)) &&
          lco_validate_dominance(&program, &oom, error, sizeof(error)),
          "the input branch passes structural and graph validation");

   expect(lco_instr_set_src(jump, 0, lco_constant(2)),
          "point the jump past the last block");
   expect(!lco_program_indices_are_valid(&program),
          "a target outside the table is refused");
   expect(!lco_validate_dominance(&program, &oom, error, sizeof(error)) && !oom &&
          strstr(error, "successor in block 0"),
          "dominance rejects the edited edge at its origin");
   error[0] = 0;
   expect(!lco_validate_program_classified(&program, false, &oom, error, sizeof(error)) &&
          !oom && strstr(error, "successor in block 0"),
          "full validation reports the same broken edge");
   error[0] = 0;
   expect(!lco_layout_program(&program, error, sizeof(error)) &&
          !program.laid_out && strstr(error, "invalid branch block"),
          "layout independently refuses the invalid final target");
   expect(lco_instr_set_src(jump, 0, lco_constant(1)) &&
          lco_layout_program(&program, error, sizeof(error)),
          "restoring the valid edge allows layout to finish");
   lco_program_finish(&program);
}

void
test_wait_repair_widens_unknown_domain(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_GEOMETRY);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder b = lco_builder_init(&program, block);
   expect(lco_build_load_s_flat_w4(&b, lco_fixed(LCO_REG_SGPR, 8),
             lco_fixed(LCO_REG_SGPR, 9), lco_fixed(LCO_REG_SGPR, 10),
             lco_fixed(LCO_REG_SGPR, 11), lco_fixed(LCO_REG_SGPR, 4),
             lco_fixed(LCO_REG_SGPR, 5), lco_constant(0)), "build scalar producer");
   struct lco_instr *check = lco_build_check(&b);
   expect(check && lco_build_v_emit3(&b, lco_fixed(LCO_REG_VGPR, 45),
                                     lco_fixed(LCO_REG_SGPR, 0), lco_constant(35)) &&
          lco_build_exit(&b), "issue a stream operation after a scalar drain");
   check->check_domain = 1;
   char error[160];
   expect(lco_place_physical_waits(&program, error, sizeof(error)), error);
   struct lco_instr *last = block->instructions[block->instruction_count - 2];
   expect(check->check_domain == 1 && last->opcode == LCO_OPCODE_CHECK &&
          last->check_domain == 15, "drain the unknown stream class before exit");
   lco_program_finish(&program);
}


/* Exercise the full SIO1 varying window and its upper bound. */
void
test_gs_varying_window_limit(void)
{
   for (unsigned attributes = LCO_GS_MAX_VARYINGS;
        attributes <= LCO_GS_MAX_VARYINGS + 1; ++attributes) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_GEOMETRY, &lco_nir_options, "LCO geometry varying limit");
      b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
      b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
      b.shader->info.gs.vertices_in = 3;
      b.shader->info.gs.vertices_out = 3;
      b.shader->info.gs.invocations = 1;
      b.shader->info.gs.active_stream_mask = 1;
      nir_store_output(&b, nir_imm_vec4(&b, -1.0f, -1.0f, 0.0f, 1.0f),
                       nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics.location = VARYING_SLOT_POS);
      for (unsigned attribute = 0; attribute < attributes; ++attribute)
         nir_store_output(&b, nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f),
                          nir_imm_int(&b, 0), .write_mask = 0xf,
                          .src_type = nir_type_float32,
                          .io_semantics.location = attribute < MAX_VARYING
                             ? VARYING_SLOT_VAR0 + attribute : VARYING_SLOT_COL0);
      nir_emit_vertex(&b, 0);
      nir_end_primitive(&b, 0);

      struct lco_program program = {0};
      char error[160] = {0};
      enum lco_status status = lco_select_program(b.shader, NULL, &program,
                                                  error, sizeof(error));
      if (attributes > LCO_GS_MAX_VARYINGS) {
         expect(status == LCO_ERROR_UNSUPPORTED && error[0],
                "a geometry record beyond the varying limit is refused");
      } else {
         expect(status == LCO_SUCCESS, "select the full geometry varying window");
         unsigned payload_components = 0;
         for (unsigned block = 0; block < program.block_count; ++block) {
            for (unsigned i = 0;
                 i < program.blocks[block]->instruction_count; ++i) {
               const struct lco_instr *instr =
                  program.blocks[block]->instructions[i];
               if (instr->opcode == LCO_OPCODE_SIOWRROT_IMM && instr->srcs[3].value == 0x80) {
                  expect(instr->srcs[4].value < program.gs_record_window,
                         "static payload channel lies in the SIO1 window");
                  payload_components++;
                  continue;
               }
               if (instr->opcode != LCO_OPCODE_SIOWRROT ||
                   (instr->srcs[4].value == 33 &&
                    instr->srcs[0].kind == LCO_INDEX_FIXED &&
                    instr->srcs[0].value == LCO_GS_DYN_SEP_VGPR))
                  continue;
               const unsigned slot = instr->srcs[4].value;
               expect(slot < 33 || slot > 48,
                      "payload descriptors preserve the GS stream registers");
               payload_components++;
            }
         }
         expect(payload_components == 4 * (attributes + 1),
                "all position and varying components write the SIO1 window");
         struct lco_binary binary;
         status = lco_compile_program(&program, NULL, &binary);
         if (status != LCO_SUCCESS)
            fprintf(stderr, "full GS varying window: %s\n", binary.error);
         expect(status == LCO_SUCCESS, "encode the full geometry varying window");
         lco_binary_finish(&binary);
      }
      lco_program_finish(&program);
      ralloc_free(b.shader);
   }
}
/* The varying limit also applies when an emit executes in a loop. */
void
test_gs_varying_limit_in_loop(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options,
      "LCO over-wide dynamic geometry record");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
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
   nir_store_output(&b, nir_imm_vec4(&b, -1.0f, -1.0f, 0.0f, 1.0f),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   for (unsigned attribute = 0; attribute < LCO_GS_MAX_VARYINGS + 1; ++attribute)
      nir_store_output(&b, nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f),
                       nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics.location = attribute < MAX_VARYING
                          ? VARYING_SLOT_VAR0 + attribute : VARYING_SLOT_COL0);
   nir_emit_vertex(&b, 0);
   nir_store_var(&b, counter, nir_iadd_imm(&b, index, 1), 0x1);
   nir_pop_loop(&b, loop);
   nir_end_primitive(&b, 0);

   struct lco_program program = {0};
   char error[160] = {0};
   const bool ok = lco_select_program(b.shader, NULL, &program, error,
                                     sizeof(error)) == LCO_SUCCESS;
   expect(!ok, "a seventeen-attribute dynamic record is refused too");
   expect(error[0] != 0, "and it carries a message");
}
/* The reference evaluator has to read the lane-mask registers as the hardware
 * does: a bit word, not a wave-wide truth value, and not a scalar register. Two
 * things follow and both are checked here - a select with a bit-word condition
 * takes both sources in one instruction, and an instruction gated by a mask
 * register writes only that mask's lanes. */
/* The reference evaluator has to read the lane-mask registers as the hardware
 * does: a bit word, not a wave-wide truth value, and not a scalar register. Two
 * things follow and both are checked here - a select whose condition is one of
 * those words takes *both* sources in one instruction, and an instruction gated
 * by a mask register writes only the lanes that mask covers. */
void
test_eval_models_the_lane_mask_file(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the block");
   struct lco_builder b = lco_builder_init(&program, block);

   const struct lco_index even_lanes =
      lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE + 1);
   const struct lco_index carried = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index picked = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index gated = lco_temp(&program, LCO_REG_VGPR);

   /* p1 = 0x55: the even lanes of an eight-lane wave. */
   expect(lco_build_s_mov_imm_b32(&b, carried, lco_constant(0x55u)) != NULL &&
             lco_build_s_mov_b32(&b, even_lanes, carried) != NULL,
          "narrow a mask register to the even lanes");
   struct lco_instr *select = lco_instr_create(LCO_OPCODE_V_SELECT_B32);
   expect(select && lco_instr_set_def(select, 0, picked) &&
             lco_instr_set_src(select, 0, lco_constant(0x11111111u)) &&
             lco_instr_set_src(select, 1, lco_constant(0x22222222u)) &&
             lco_instr_set_src(select, 2, even_lanes) &&
             lco_block_add_instr(block, select),
          "select under the mask register");
   /* A write gated by the same register: only the lanes it covers are written.
    */
   struct lco_instr *gated_move = lco_instr_create(LCO_OPCODE_V_MOV_B32);
   expect(gated_move && lco_instr_set_def(gated_move, 0, gated) &&
             lco_instr_set_src(gated_move, 0, lco_constant(0x33333333u)) &&
             lco_block_add_instr(block, gated_move),
          "a write under the same mask");
   gated_move->gate = even_lanes;
   gated_move->gate = lco_predicate(1);
   struct lco_instr *store = lco_instr_create(LCO_OPCODE_STORE_V_BUFF_B32);
   expect(store && lco_instr_set_src(store, 0, picked) &&
             lco_instr_set_src(store, 1, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(store, 2, lco_fixed(LCO_REG_SGPR, 0)) &&
             lco_instr_set_src(store, 3, lco_constant(0)) &&
             lco_block_add_instr(block, store),
          "store the select");
   expect(lco_build_exit(&b) != NULL, "exit");

   struct lco_eval state;
   lco_eval_init(&state, 0);
   expect(lco_eval_run(&program, &state), "the program evaluates");
   expect(state.stored, "the store ran");
   for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
      const uint32_t want = (lane % 2u == 0u) ? 0x11111111u : 0x22222222u;
      expect(state.stored_value[lane] == want,
             "a bit-word condition takes both sources, lane by lane");
   }
   /* The gated write ran under the same mask: its lanes hold the constant and
    * the others were never written. */
   for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
      const uint32_t want = (lane % 2u == 0u) ? 0x33333333u : 0u;
      expect(state.temps[gated.value][lane] == want,
             "a gated write touches only the lanes its mask covers");
   }
   lco_program_finish(&program);
}

/* Divergent control flow, end to end: a per-lane compare branches, each arm
 * writes under its own mask, and the value a lane ends up with is the one its
 * own path wrote.  This is the shape the mask emission exists for, and until
 * the evaluator kept the mask registers as bit words the two arms overwrote
 * each other. */
static bool
evaluate_divergent_shader(const uint32_t *inputs, uint32_t *out)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO differential divergence");
   nir_def *x = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                               .component = 0, .dest_type = nir_type_uint32,
                               .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *takes_then = nir_ine(&b, x, nir_imm_int(&b, 3));
   nir_if *nif = nir_push_if(&b, takes_then);
   nir_store_ssbo(&b, nir_imm_int(&b, 11), nir_imm_int(&b, 0),
                  nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
   nir_push_else(&b, nif);
   nir_store_ssbo(&b, nir_imm_int(&b, 22), nir_imm_int(&b, 0),
                  nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
   nir_pop_if(&b, nif);
   lco_preprocess_nir(b.shader);

   struct lco_program program = {0};
   char error[192] = {0};
   bool ok = lco_select_program(b.shader, NULL, &program, error,
                                sizeof(error)) == LCO_SUCCESS;
   if (ok)
      ok = lco_pipeline_run_pass(&program, NULL, "regalloc", error, sizeof(error)) == LCO_SUCCESS;
   struct lco_eval state = {0};
   if (ok) {
      lco_eval_init_lanes(&state, inputs, LCO_EVAL_LANES);
      ok = lco_eval_run(&program, &state) && state.stored;
      if (ok)
         for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
            out[lane] = state.stored_value[lane];
   }
   if (!ok && state.unsupported)
      fprintf(stderr, "divergent fixture hit unmodelled %s\n",
              lco_eval_unsupported_name(&state));
   lco_program_finish(&program);
   ralloc_free(b.shader);
   return ok;
}

void
test_eval_models_divergent_control_flow(void)
{
   /* Lane 1 and 3 take the else path, the rest the then path. */
   const uint32_t inputs[LCO_EVAL_LANES] = {0u, 3u, 5u, 3u, 7u, 1u, 3u, 9u};
   uint32_t out[LCO_EVAL_LANES] = {0};
   expect(evaluate_divergent_shader(inputs, out), "the divergent program evaluates");
   for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
      const uint32_t want = inputs[lane] != 3u ? 11u : 22u;
      expect(out[lane] == want,
             "each lane keeps the value its own path wrote");
   }
}

/* Nested divergence at the size the register file cannot hold: eight levels,
 * each narrowing from the level above and each merge restoring it, so the
 * emission has to keep eight region masks alive through an eight-deep nest. The
 * file has four registers, so this is the spill ladder under load - and the
 * reference evaluator checks the answer, which means a misplaced fill or a
 * merge that commits the wrong lanes shows up as a wrong value instead of as a
 * plausible one.
 *
 * Every arm stores, so per lane the *last* store wins: a lane that descends all
 * the way gets the innermost constant, one that stops at level k gets the
 * escape constant, which every level's else arm writes. */
static bool
evaluate_nested_masks_shader(const uint32_t *inputs, unsigned depth,
                             uint32_t *out)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO differential nested masks");
   nir_def *x = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                               .component = 0, .dest_type = nir_type_uint32,
                               .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_if *levels[8] = {0};
   unsigned open = 0;
   for (unsigned level = 0; level < depth; ++level) {
      nir_def *descend = nir_ine(&b, x, nir_imm_int(&b, (int)level));
      levels[open++] = nir_push_if(&b, descend);
   }
   nir_store_ssbo(&b, nir_imm_int(&b, 1 << (depth - 1)), nir_imm_int(&b, 0),
                  nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
   while (open > 0) {
      --open;
      nir_push_else(&b, levels[open]);
      nir_store_ssbo(&b, nir_imm_int(&b, 0x100), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
      nir_pop_if(&b, levels[open]);
   }
   lco_preprocess_nir(b.shader);

   struct lco_program program = {0};
   char error[192] = {0};
   bool ok = lco_select_program(b.shader, NULL, &program, error,
                                sizeof(error)) == LCO_SUCCESS;
   if (ok)
      ok = lco_pipeline_run_pass(&program, NULL, "regalloc", error, sizeof(error)) == LCO_SUCCESS;
   struct lco_eval state = {0};
   if (ok) {
      lco_eval_init_lanes(&state, inputs, LCO_EVAL_LANES);
      ok = lco_eval_run(&program, &state) && state.stored;
      if (ok)
         for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
            out[lane] = state.stored_value[lane];
   }
   if (!ok && state.unsupported)
      fprintf(stderr, "nested-mask fixture hit unmodelled %s\n",
              lco_eval_unsupported_name(&state));
   lco_program_finish(&program);
   ralloc_free(b.shader);
   return ok;
}

/* Keep distinct output regions for the three NIR paths. A later write by the
 * outer else arm cannot hide an inner store that escaped its parent. */
void
test_nested_if_parent_writes(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "nested condition histories");
   nir_def *x = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                               .component = 0, .dest_type = nir_type_uint32,
                               .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *addr = nir_ishl_imm(&b, x, 2);
   nir_def *outer = nir_ine_imm(&b, nir_iand_imm(&b, x, 1), 0);
   nir_def *inner = nir_ine_imm(&b, nir_iand_imm(&b, x, 2), 0);
   nir_if *outer_if = nir_push_if(&b, outer);
   nir_if *inner_if = nir_push_if(&b, inner);
   nir_store_ssbo(&b, nir_imm_int(&b, 11), nir_imm_int(&b, 0), addr,
                  .write_mask = 1, .align_mul = 4);
   nir_push_else(&b, inner_if);
   nir_store_ssbo(&b, nir_imm_int(&b, 22), nir_imm_int(&b, 0),
                  nir_iadd_imm(&b, addr, 32), .write_mask = 1, .align_mul = 4);
   nir_pop_if(&b, inner_if);
   nir_push_else(&b, outer_if);
   nir_store_ssbo(&b, nir_imm_int(&b, 33), nir_imm_int(&b, 0),
                  nir_iadd_imm(&b, addr, 64), .write_mask = 1, .align_mul = 4);
   nir_pop_if(&b, outer_if);
   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) == LCO_SUCCESS, error);
   expect(lco_pipeline_run_pass(&program, NULL, "regalloc", error, sizeof(error)) == LCO_SUCCESS, error);
   const uint32_t inputs[LCO_EVAL_LANES] = {3, 6, 1, 4, 7, 0, 5, 2};
   struct lco_eval state;
   lco_eval_init_lanes(&state, inputs, ARRAY_SIZE(inputs));
   const uint32_t sentinel = 0xdeadbeef;
   for (unsigned i = 0; i < ARRAY_SIZE(state.memory); ++i)
      state.memory[i] = sentinel;
   expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
   for (unsigned i = 0; i < ARRAY_SIZE(state.memory); ++i) {
      unsigned x_value = i % LCO_EVAL_LANES;
      unsigned region = i / LCO_EVAL_LANES;
      unsigned written = !(x_value & 1) ? 2 : (x_value & 2) ? 0 : 1;
      uint32_t expected = region == written ? 11 * (region + 1) : sentinel;
      if (state.memory[i] != expected)
         fprintf(stderr, "nested NIR input %u region %u: expected %08x got %08x\n",
                 x_value, region, expected, state.memory[i]);
      expect(state.memory[i] == expected, "only the NIR-selected arm writes its own word");
   }
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* A lane descends while every level's test holds; the first level it fails
 * hands it the escape constant, and a lane that never fails keeps the innermost
 * one. */
static uint32_t
nested_masks_expected(uint32_t input, unsigned depth)
{
   for (unsigned level = 0; level < depth; ++level)
      if (input == level)
         return 0x100u;
   return 1u << (depth - 1);
}

void
test_eval_handles_nested_masks_at_scale(void)
{
   /* Depths 1..2 fit the file, 5 and 8 do not: the same shader shape has to be
    * right whether the allocation spilled a mask or not. */
   const unsigned depths[] = {1u, 2u, 5u, 8u};
   const uint32_t inputs[LCO_EVAL_LANES] = {0u, 1u, 3u, 7u, 2u, 9u, 5u, 4u};
   for (unsigned d = 0; d < ARRAY_SIZE(depths); ++d) {
      uint32_t out[LCO_EVAL_LANES] = {0};
      expect(evaluate_nested_masks_shader(inputs, depths[d], out),
             "the nested-mask program evaluates");
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
         const uint32_t want = nested_masks_expected(inputs[lane], depths[d]);
         if (out[lane] != want)
            fprintf(stderr, "nested depth %u lane %u: got %08x want %08x\n",
                    depths[d], lane, out[lane], want);
         expect(out[lane] == want,
                "every lane follows its own path through the nest");
      }
   }
}

/* The allocation and DCE variants have to compute the same thing.
 *
 * Each of these knobs changes which program the compiler builds - a different
 * register assignment, a different liveness notion, a different common
 * subexpression - and the plan's differential rule is that only the values are
 * fixed.  The fixtures feed one input, run the whole pipeline and compare the
 * stored word.
 */
enum lco_diff_variant {
   LCO_DIFF_DEFAULT,
   LCO_DIFF_NO_VN,
   LCO_DIFF_DAG_SCHEDULE,
   LCO_DIFF_COUNT,
};

static void
lco_diff_apply_variant(enum lco_diff_variant variant)
{
   unsetenv("LCO_VN");
   unsetenv("LCO_DAG_SCHEDULE");
   switch (variant) {
   case LCO_DIFF_NO_VN:
      setenv("LCO_VN", "0", 1);
      break;
   case LCO_DIFF_DAG_SCHEDULE:
      setenv("LCO_DAG_SCHEDULE", "0", 1);
      break;
   default:
      break;
   }
}

static bool
evaluate_variant_shader(enum lco_diff_variant variant, uint32_t input,
                        uint32_t *result)
{
   lco_diff_apply_variant(variant);
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO differential variant");
   nir_def *x = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                               .component = 0, .dest_type = nir_type_uint32,
                               .io_semantics.location = VERT_ATTRIB_GENERIC0);
   /* A shared subexpression (what VN folds), a duplicate the load fold removes,
    * and a value whose last use is a merge, so DCE has something to decide. */
   nir_def *shared = nir_iadd(&b, nir_imul(&b, x, nir_imm_int(&b, 5)),
                              nir_imm_int(&b, 3));
   nir_def *again = nir_iadd(&b, nir_imul(&b, x, nir_imm_int(&b, 5)),
                             nir_imm_int(&b, 3));
   nir_def *dead = nir_ixor(&b, nir_ishl(&b, x, nir_imm_int(&b, 7)),
                            nir_imm_int(&b, 0x11));
   nir_def *merged = nir_bcsel(&b, nir_ilt(&b, x, nir_imm_int(&b, 9)), shared,
                               again);
   nir_store_ssbo(&b, nir_iadd(&b, merged, dead), nir_imm_int(&b, 0),
                  nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
   lco_preprocess_nir(b.shader);

   struct lco_program program = {0};
   struct lco_binary binary = {0};
   const struct lco_compile_options options = { .validate_ir = true };
   char error[192] = {0};
   bool ok = lco_select_program(b.shader, NULL, &program, error,
                                sizeof(error)) == LCO_SUCCESS;
   if (ok)
      ok = lco_compile_program(&program, &options, &binary) == LCO_SUCCESS;
   struct lco_eval state;
   if (ok) {
      lco_eval_init(&state, input);
      ok = lco_eval_run(&program, &state) && state.stored;
      if (ok)
         *result = state.stored_value[0];
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
   lco_diff_apply_variant(LCO_DIFF_DEFAULT);
   return ok;
}

void
test_allocation_variants_compute_the_same_values(void)
{
   const uint32_t inputs[] = {0u, 1u, 9u, 0x40u, 0xffffffffu};
   for (unsigned i = 0; i < ARRAY_SIZE(inputs); ++i) {
      const uint32_t x = inputs[i];
      const uint32_t expected = x * 5u + 3u + ((x << 7) ^ 0x11u);
      for (unsigned v = 0; v < LCO_DIFF_COUNT; ++v) {
         uint32_t got;
         expect(evaluate_variant_shader(v, x, &got) && got == expected,
                "each compiled variant stores the shader's arithmetic result");
      }
   }
}

/* Control flow: an if/else whose arms store different values.  The evaluator
 * follows it because the condition is uniform across lanes (the fixtures hold
 * one input value per lane). */
static bool
evaluate_branch_shader(uint32_t input, uint32_t *result)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO differential branch");
   nir_def *x = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                               .component = 0, .dest_type = nir_type_uint32,
                               .io_semantics.location = VERT_ATTRIB_GENERIC0);
   /* Each arm stores; a merge phi would be a second feature under test. */
   nir_push_if(&b, nir_ilt(&b, x, nir_imm_int(&b, 10)));
   nir_store_ssbo(&b, nir_iadd(&b, x, nir_imm_int(&b, 100)),
                  nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                  .write_mask = 1, .align_mul = 4);
   nir_push_else(&b, NULL);
   nir_store_ssbo(&b, nir_ixor(&b, x, nir_imm_int(&b, 0xff)),
                  nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                  .write_mask = 1, .align_mul = 4);
   nir_pop_if(&b, NULL);
   lco_preprocess_nir(b.shader);

   struct lco_program program = {0};
   char error[192] = {0};
   bool ok = lco_select_program(b.shader, NULL, &program, error,
                                sizeof(error)) == LCO_SUCCESS;
   struct lco_eval state;
   if (ok) {
      lco_eval_init(&state, input);
      ok = lco_eval_run(&program, &state) && state.stored;
      if (ok)
         *result = state.stored_value[0];
   }
   lco_program_finish(&program);
   ralloc_free(b.shader);
   return ok;
}

void
test_branches_compute_the_same_values(void)
{
   const uint32_t inputs[] = {0u, 5u, 9u, 10u, 11u, 0xffffffffu};
   for (unsigned i = 0; i < ARRAY_SIZE(inputs); ++i) {
      uint32_t result = 0;
      const uint32_t x = inputs[i];
      const uint32_t expected = (int32_t)x < 10 ? x + 100 : x ^ 0xff;
      expect(evaluate_branch_shader(x, &result) && result == expected,
             "the selected branch stores its value");
   }
}

/* The merge after an if/else: each arm produces a value and the phi joins them.
 * The phi is lowered to per-edge copies before anything reads it, so what this
 * checks is that the copies, the folds and value numbering agree on the value
 * the shader computes. */
static bool
evaluate_phi_shader(uint32_t input, uint32_t *result)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO differential phi");
   nir_def *x = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                               .component = 0, .dest_type = nir_type_uint32,
                               .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_push_if(&b, nir_ilt(&b, x, nir_imm_int(&b, 10)));
   nir_def *then_value = nir_iadd(&b, x, nir_imm_int(&b, 100));
   nir_push_else(&b, NULL);
   nir_def *else_value = nir_ixor(&b, x, nir_imm_int(&b, 0xff));
   nir_pop_if(&b, NULL);
   nir_def *merged = nir_if_phi(&b, then_value, else_value);
   nir_store_ssbo(&b, merged, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                  .write_mask = 1, .align_mul = 4);
   lco_preprocess_nir(b.shader);

   struct lco_program program = {0};
   char error[192] = {0};
   bool ok = lco_select_program(b.shader, NULL, &program, error,
                                sizeof(error)) == LCO_SUCCESS;
   struct lco_eval state;
   if (ok) {
      lco_eval_init(&state, input);
      ok = lco_eval_run(&program, &state) && state.stored;
      if (ok)
         *result = state.stored_value[0];
   }
   lco_program_finish(&program);
   ralloc_free(b.shader);
   return ok;
}

/* Each edge contributes a constant. Divergence comes entirely from the
 * condition. Keep the phi alive through selection before optimization can
 * fold the equal-value control. */
static void
check_constant_phi(unsigned else_value)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "constant phi under lane condition");
   nir_def *x = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                               .component = 0, .dest_type = nir_type_uint32,
                               .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, x, 0));
   nir_def *left = nir_imm_int(&b, 1);
   nir_push_else(&b, nif);
   nir_def *right = nir_imm_int(&b, else_value);
   nir_pop_if(&b, nif);
   nir_def *phi = nir_if_phi(&b, left, right);
   nir_store_ssbo(&b, phi, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                  .write_mask = 1, .align_mul = 4);
   nir_validate_shader(b.shader, "constant phi input");
   char error[192] = {0};
   struct lco_program program = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS, "select the divergent constant phi");
   struct lco_binary compiled = {0};
   expect(lco_compile_program(&program, NULL, &compiled) == LCO_SUCCESS, compiled.error);
   lco_binary_finish(&compiled);
   const uint32_t inputs[LCO_EVAL_LANES] = {0, 1, 1, 0, 1, 0, 0, 1};
   struct lco_eval state;
   lco_eval_init_lanes(&state, inputs, LCO_EVAL_LANES);
   expect(lco_eval_run(&program, &state) && state.stored,
          "evaluate the materialized constant phi");
   for (unsigned i = 0; i < LCO_EVAL_LANES; ++i)
      expect(state.stored_value[i] == (inputs[i] ? 1u : else_value),
             "each phi lane gets its own edge constant");
   lco_program_finish(&program);
   struct lco_binary binary = {0};
   lco_preprocess_nir(b.shader);
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile the constant phi through pack");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_phi_merges_compute_the_same_values(void)
{
   check_constant_phi(2);
   check_constant_phi(1);
   const uint32_t inputs[] = {0u, 5u, 9u, 10u, 11u, 0xffffffffu};
   for (unsigned i = 0; i < ARRAY_SIZE(inputs); ++i) {
      uint32_t result = 0;
      const uint32_t x = inputs[i];
      const uint32_t expected = (int32_t)x < 10 ? x + 100 : x ^ 0xff;
      expect(evaluate_phi_shader(x, &result) && result == expected,
             "the selected branch stores its value");
   }
}

/* Six distinct gates, each dead before the next is defined. Holding all
 * four fixed slots at the reads forces the same requests to be refused. */
void
test_gate_pressure_admission(void)
{
   enum { count = 6, positions = 2 * count };
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index values[count];
   bool direct[count] = {0};
   struct lco_instr *stream[positions];
   uint32_t governing[positions];
   uint32_t blocks[positions] = {0};
   size_t first[] = {0, positions};
   uint8_t occupied[positions] = {0};
   for (unsigned v = 0; v < count; ++v) {
      values[v] = lco_temp(&program, LCO_REG_LANE_MASK);
      direct[v] = true;
      stream[2 * v] = lco_build_s_mov_b32(&b, values[v], lco_fixed(LCO_REG_SGPR, 20 + v));
      stream[2 * v + 1] = lco_build_v_mov_imm_b32(&b, lco_fixed(LCO_REG_VGPR, v), lco_constant(1));
      expect(stream[2 * v] && stream[2 * v + 1], "build disjoint gate lifetimes");
      stream[2 * v + 1]->gate = values[v];
      governing[2 * v] = UINT32_MAX;
      governing[2 * v + 1] = v;
   }
   struct lco_cfg cfg = {0};
   expect(lco_cfg_build(&program, &cfg) && lco_cfg_compute_idom(&cfg), "build gate constraint graph");
   struct lco_mask_reg_input input = {
      .cfg = &cfg,
      .program = &program, .flat_count = positions, .block_count = 1, .block_first = first,
      .flat_block = blocks, .flat_instr = stream, .occupied = occupied, .governing = governing,
      .value_count = count, .values = values, .can_write_register = direct,
   };
   struct lco_mask_reg_assignment assignment[count] = {0};
   struct lco_mask_reg_stats stats;
   char error[160];
   expect(lco_ra_place_predicates(&input, assignment, &stats, error, sizeof(error)), error);
   expect(stats.peak_live == 1, "send disjoint gates directly to final placement");
   for (unsigned v = 0; v < count; ++v)
      free(assignment[v].emit);
   /* Every gate has a different fixed neighbour. Their union occupies
    * all slots, but each individual gate can use any of three. */
   for (unsigned v = 0; v < count; ++v)
      occupied[2 * v + 1] = 1u << (v % LCO_MASK_REG_COUNT);
   expect(lco_ra_place_predicates(&input, assignment, &stats, error, sizeof(error)), error);
   expect(stats.peak_live == 2, "disjoint gates share capacity across fixed uses");
   for (unsigned v = 0; v < count; ++v)
      free(assignment[v].emit);
   memset(occupied, 0xff, sizeof(occupied));
   expect(!lco_ra_place_predicates(&input, assignment, &stats, error, sizeof(error)) &&
          stats.failure == LCO_MASK_ALLOC_FAILURE_EXHAUSTED,
          "report the required use that overlaps all four fixed slots");
   lco_cfg_finish(&cfg);
   lco_program_finish(&program);
}

/* Both arms reach the final gate. Move its mask definition from the
 * entry block to one arm, leaving the other incoming edge uncovered. */
void
test_mask_gate_dominating_definition(void)
{
   for (unsigned bypass = 0; bypass <= 1; ++bypass) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_builder entry = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_builder arm = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_builder join = lco_builder_init(&program, lco_program_create_block(&program));
      const struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
      struct lco_instr *def = lco_build_s_mov_b32(bypass ? &arm : &entry, mask,
                                                  lco_fixed(LCO_REG_SGPR, 3));
      struct lco_instr *branch = lco_build_czb(&entry, lco_fixed(LCO_REG_SGPR, 4),
                                              lco_constant(join.block->index));
      struct lco_instr *through = lco_build_nop(&arm);
      struct lco_instr *gate = lco_build_p_copy(&join, lco_fixed(LCO_REG_VGPR, 2),
                                                   lco_fixed(LCO_REG_VGPR, 0));
      struct lco_instr *exit = lco_build_exit(&join);
      expect(def && branch && through && gate && exit, "build a conditional mask definition");
      gate->gate = mask;
      struct lco_instr *stream[] = {bypass ? branch : def, bypass ? def : branch,
                                    through, gate, exit};
      const uint32_t blocks[] = {0, bypass ? 1 : 0, 1, 2, 2};
      const size_t first[] = {0, entry.block->instruction_count, 3, 5};
      const uint32_t governing[] = {UINT32_MAX, UINT32_MAX, UINT32_MAX, 0, UINT32_MAX};
      /* The copy lowers to a gated v_mov. Only its actual edge
       * predicate is live here. No following instruction reads p0. */
      const uint8_t occupied[ARRAY_SIZE(stream)] = {0};
      const bool direct[] = {true, false};
      const struct lco_index values[] = {mask, lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE)};
      struct lco_cfg cfg = {0};
      expect(lco_cfg_build(&program, &cfg) && lco_cfg_compute_idom(&cfg), "build gate constraint graph");
      const struct lco_mask_reg_input input = {
         .cfg = &cfg,
         .program = &program, .flat_count = ARRAY_SIZE(stream), .block_count = 3,
         .block_first = first, .flat_block = blocks, .flat_instr = stream,
         .occupied = occupied, .governing = governing, .value_count = ARRAY_SIZE(values), .values = values, .can_write_register = direct,
      };
      struct lco_mask_reg_assignment assignment[ARRAY_SIZE(values)] = {0};
      struct lco_mask_reg_stats stats = {0};
      char error[160] = {0};
      bool ok = lco_ra_place_predicates(&input, assignment, &stats, error, sizeof(error));
      if (bypass) {
         expect(!ok && stats.failure == LCO_MASK_ALLOC_FAILURE_NON_DOMINATING &&
                strstr(error, "block 2"), "identify the gate reachable without its mask");
      } else {
         expect(ok && assignment[0].writes_register && assignment[0].emit_count == 1 &&
                assignment[0].emit[0].block == 0, "fill the mask in the dominating entry block");
         expect(!assignment[1].needed,
                "a gated edge transfer only needs the edge predicate");
      }
      for (unsigned i = 0; i < ARRAY_SIZE(assignment); ++i) {
         free(assignment[i].emit);
      }
      lco_cfg_finish(&cfg);
      lco_program_finish(&program);
   }
}

/* The first load feeds the conditional write. Both outgoing paths reach
 * the second load, which publishes the word the chosen path left behind. */
void
test_load_fold_stops_at_a_store(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_builder entry = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_builder update = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_builder join = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
   struct lco_index desc = lco_fixed(LCO_REG_SGPR, 4);
   struct lco_index first = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index changed = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index last = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_load_v_buff_b32(&entry, first, addr, desc, lco_constant(0)) &&
          lco_build_check(&entry) &&
          lco_build_czb(&entry, lco_fixed(LCO_REG_SGPR, 0), lco_constant(join.block->index)) &&
          lco_build_v_mov_b32(&update, changed, lco_neg(first)) &&
          lco_build_store_v_buff_b32(&update, changed, addr, desc, lco_constant(0)) &&
          lco_build_check(&update) &&
          lco_build_load_v_buff_b32(&join, last, addr, desc, lco_constant(0)) &&
          lco_build_check(&join) &&
          lco_build_store_v_buff_b32(&join, last, addr, desc, lco_constant(4)) &&
          lco_build_check(&join) && lco_build_exit(&join), "build the conditional buffer update");

   for (unsigned optimized = 0; optimized <= 1; ++optimized) {
      if (optimized)
         expect(lco_cse_pure_loads(&program), "optimize the conditional buffer update");
      for (unsigned write = 0; write <= 1; ++write) {
         struct lco_eval state;
         lco_eval_init(&state, 0);
         state.sgpr[0] = write;
         const uint32_t initial = 0x3f800000;
         state.memory[0] = initial;
         const uint32_t expected = write ? initial ^ (1u << 31) : initial;
         expect(lco_eval_run(&program, &state) && state.memory[0] == expected &&
                state.memory[1] == expected, "the join publishes the current buffer word");
      }
   }
   lco_program_finish(&program);
}

/* The entry and join compute the same XOR on paper. Only the taken edge
 * changes its operand. Observe both computations through buffer writes. */
void
test_vn_conditional_operand(void)
{
   for (unsigned fixed = 0; fixed <= 1; ++fixed) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_builder entry = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_builder update = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_builder join = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_index value = fixed ? lco_fixed(LCO_REG_VGPR, 2) : lco_temp(&program, LCO_REG_VGPR);
      struct lco_index first = lco_temp(&program, LCO_REG_VGPR);
      struct lco_index last = lco_temp(&program, LCO_REG_VGPR);
      struct lco_index initial = lco_fixed(LCO_REG_VGPR, 1);
      struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
      struct lco_index desc = lco_fixed(LCO_REG_SGPR, 4);
      expect(lco_build_p_copy(&entry, value, initial) &&
             lco_build_v_xor_imm_b32(&entry, first, value, lco_constant(1)) &&
             lco_build_czb(&entry, lco_fixed(LCO_REG_SGPR, 0), lco_constant(join.block->index)) &&
             lco_build_v_not_b32(&update, value, initial) &&
             lco_build_v_xor_imm_b32(&join, last, value, lco_constant(1)) &&
             lco_build_store_v_buff_b32(&join, first, addr, desc, lco_constant(0)) &&
             lco_build_store_v_buff_b32(&join, last, addr, desc, lco_constant(4)) &&
             lco_build_check(&join) && lco_build_exit(&join), "build a conditional definition");
      for (unsigned optimized = 0; optimized <= 1; ++optimized) {
         if (optimized)
            expect(lco_vn_program(&program), "optimize the two computations");
         for (unsigned write = 0; write <= 1; ++write) {
            struct lco_eval state;
            lco_eval_init(&state, 0);
            state.sgpr[0] = write;
            const uint32_t input = 0x1234;
            for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
               state.vgpr[initial.value][lane] = input;
            expect(lco_eval_run(&program, &state) &&
                   state.memory[0] == (input ^ 1) &&
                   state.memory[1] == ((write ? ~input : input) ^ 1),
                   "the join reads the definition on the incoming edge");
         }
      }
      lco_program_finish(&program);
   }
}

/* Copy propagation exposes the duplicate XOR after value numbering has
 * already walked the block. Both results have independent consumers. */
void
test_optimizer_rounds(void)
{
   for (unsigned fixpoint = 0; fixpoint <= 1; ++fixpoint) {
      if (fixpoint)
         setenv("LCO_OPTIMIZE_FIXPOINT", "1", 1);
      else
         unsetenv("LCO_OPTIMIZE_FIXPOINT");
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_index input = lco_temp(&program, LCO_REG_VGPR);
      struct lco_index copy = lco_temp(&program, LCO_REG_VGPR);
      struct lco_index a = lco_temp(&program, LCO_REG_VGPR);
      struct lco_index c = lco_temp(&program, LCO_REG_VGPR);
      expect(lco_build_v_mov_b32(&b, input, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_p_copy(&b, copy, input) &&
             lco_build_v_xor_imm_b32(&b, a, input, lco_constant(3)) &&
             lco_build_v_xor_imm_b32(&b, c, copy, lco_constant(3)) &&
             lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 4), a) &&
             lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 5), c) &&
             lco_build_exit(&b), "build two computations through a copy");
      char error[160] = {0};
      expect(lco_pipeline_run_pass(&program, NULL, "optimize", error, sizeof(error))
             == LCO_SUCCESS, error);
      unsigned xors = 0;
      for (size_t i = 0; i < b.block->instruction_count; ++i)
         xors += b.block->instructions[i]->opcode == LCO_OPCODE_V_XOR_IMM_B32;
      expect(xors == 1, "the second round shares the exposed expression");
      struct lco_eval state;
      lco_eval_init(&state, 0);
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
         state.vgpr[0][lane] = 0x10203040u + lane;
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
         uint32_t expected = (0x10203040u + lane) ^ 3u;
         expect(state.vgpr[4][lane] == expected && state.vgpr[5][lane] == expected,
                "both consumers receive the expected lane value");
      }
      lco_program_finish(&program);
   }
}

/* The dead tail spans block boundaries. Each DCE round removes one link
 * because the preceding block's live-out still contains its successor's use.
 * One additional round observes convergence. */
void
test_optimizer_round_limit(void)
{
   setenv("LCO_OPTIMIZE_FIXPOINT", "1", 1);
   for (unsigned length = 63; length <= 64; ++length) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_index prev = lco_fixed(LCO_REG_VGPR, 0);
      for (unsigned i = 0; i < length; ++i) {
         struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
         struct lco_index next = lco_temp(&program, LCO_REG_VGPR);
         expect(lco_build_v_xor_imm_b32(&b, next, prev, lco_constant(i + 1)),
                "build a dependency on the previous block");
         expect(i + 1 == length ? lco_build_exit(&b) : lco_build_b(&b, lco_constant(i + 1)),
                "terminate the block");
         prev = next;
      }
      struct lco_binary binary = {0};
      enum lco_status status = lco_compile_program(&program, NULL, &binary);
      if (length == 63) {
         expect(status == LCO_SUCCESS && binary.code && binary.code_size, binary.error);
      } else {
         expect(status == LCO_ERROR_INVALID_IR && binary.failure == LCO_FAILURE_OPTIMIZE_FIXPOINT &&
                binary.completed_stage == LCO_COMPILE_STAGE_OPTIMIZE && !binary.code && !binary.code_size,
                "exhausting the optimization rounds returns its reason and an empty binary");
         expect(strstr(binary.error, "round limit"), "the diagnostic names the optimization limit");
      }
      lco_binary_finish(&binary);
      lco_program_finish(&program);
   }
}

/* A second retirement in the body reads the updated membership. At the
 * join either the first or the second bitmap can arrive. */
void
test_vn_predicate_home(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_builder entry = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_builder body = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_builder join = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index first = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_index second = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_index third = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_index home = lco_temp(&program, LCO_REG_SGPR);
   struct lco_index result = lco_temp(&program, LCO_REG_LANE_MASK);
   expect(lco_build_s_mov_b32(&entry, first, lco_fixed(LCO_REG_SGPR, 8)) &&
          lco_build_p_copy(&entry, home, first) &&
          lco_build_czb(&entry, lco_fixed(LCO_REG_SGPR, 9), lco_constant(join.block->index)),
          "publish the entry membership");
   struct lco_instr *remove = lco_build_s_andn2_b32(&body, second, home, lco_constant(1));
   expect(remove && lco_build_p_copy(&body, home, second), "publish the first retirement");
   struct lco_instr *again = lco_build_s_andn2_b32(&body, third, home, lco_constant(2));
   expect(again && lco_build_p_copy(&body, home, third), "publish the second retirement");
   struct lco_instr *merged = lco_build_s_andn2_b32(&join, result, home, lco_constant(4));
   expect(merged && lco_build_s_mov_b32(&join, lco_fixed(LCO_REG_SGPR, 10), result) &&
          lco_build_exit(&join) && lco_vn_program(&program), "number the joined membership");
   expect(remove->srcs[0].value == first.value && again->srcs[0].value == second.value &&
          merged->srcs[0].value == home.value, "forward only the definition reaching this edge");
   for (unsigned update = 0; update <= 1; ++update) {
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.sgpr[8] = 0xff;
      state.sgpr[9] = update;
      expect(lco_eval_run(&program, &state) && state.sgpr[10] == (update ? 0xf8 : 0xfb),
             "the join preserves lanes that skipped retirement");
   }
   lco_program_finish(&program);
}

/* A union under two gates may escape a region; a saved gate can also
 * outlive a change to the scalar loop accumulator it was copied from. */
static void
test_mask_intersection(bool different_gate, bool change_pending)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index pending = lco_temp(&program, LCO_REG_SGPR);
   struct lco_index snapshot = lco_temp(&program, LCO_REG_SGPR);
   struct lco_index left = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_index right = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_index either = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_index both = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_index input = lco_fixed(LCO_REG_VGPR, 0);
   expect(lco_build_s_mov_imm_b32(&b, pending, lco_constant(0x55)) &&
          lco_build_s_mov_b32(&b, snapshot, pending), "snapshot the pending lanes");
   struct lco_instr *a = lco_build_v_cmp_eq_i32(&b, left, input, lco_constant(0));
   struct lco_instr *c = lco_build_v_cmp_eq_i32(&b, right, input, lco_constant(1));
   expect(a && c, "compare two lane values");
   a->gate = snapshot;
   c->gate = different_gate ? lco_predicate(0) : snapshot;
   if (change_pending)
      expect(lco_build_s_mov_imm_b32(&b, pending, lco_constant(0x33)), "shrink and widen pending");
   expect(lco_build_s_or_b32(&b, either, left, right) &&
          lco_build_s_and_b32(&b, both, pending, either), "intersect the union with current pending");
   struct lco_instr *use = lco_build_s_mov_b32(&b, lco_fixed(LCO_REG_SGPR, 10), both);
   expect(use && lco_build_exit(&b) && lco_vn_program(&program), "number mask expressions");
   expect(use->srcs[0].value == ((different_gate || change_pending) ? both.value : either.value),
          "reuse a union only when both comparisons are contained in current pending");
   struct lco_eval state;
   lco_eval_init(&state, 0);
   for (unsigned i = 0; i < LCO_EVAL_LANES; ++i)
      state.vgpr[0][i] = i & 1;
   expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
   expect(state.sgpr[10] == ((different_gate ? 0xff : 0x55) & (change_pending ? 0x33 : 0x55)),
          "only lanes still pending are returned");
   lco_program_finish(&program);
}

/* A consumer outside the intersection still needs every helper lane's
 * comparison result. Observe it separately when present. */
static void
test_compare_quad_domain(bool read_full_quad)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index region = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_index quad = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_index match = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_index keep = lco_temp(&program, LCO_REG_LANE_MASK);
   expect(lco_build_s_mov_b32(&b, region, lco_fixed(LCO_REG_SGPR, 8)) &&
          lco_build_s_wqm_b32(&b, quad, region), "expand the region by quads");
   b = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_instr *cmp = lco_build_v_cmp_eq_i32(&b, match, lco_fixed(LCO_REG_VGPR, 0),
                                                 lco_constant(0));
   expect(cmp != NULL, "compare over both quads");
   cmp->gate = quad;
   expect(lco_build_s_and_b32(&b, keep, region, match), "restrict membership to exact lanes");
   expect(lco_build_s_andn2_b32(&b, lco_fixed(LCO_REG_SGPR, 11), region, match),
          "the complementary arm observes the same region");
   if (read_full_quad)
      expect(lco_build_s_mov_b32(&b, lco_fixed(LCO_REG_SGPR, 9), match),
             "also observe comparisons from helper lanes");
   struct lco_instr *publish = lco_build_s_mov_b32(&b, lco_fixed(LCO_REG_SGPR, 10), keep);
   expect(publish && lco_build_exit(&b) && lco_vn_program(&program), "optimize the region");
   expect(cmp->gate.value == (read_full_quad ? quad.value : region.value),
          "a shared compare retains its full quad gate");
   if (!read_full_quad)
      expect(publish->srcs[0].value == match.value, "the compare supplies exact membership directly");
   struct lco_eval state;
   lco_eval_init(&state, 0);
   state.sgpr[8] = 0x21;
   expect(lco_eval_run(&program, &state) && state.sgpr[10] == 0x21 && state.sgpr[11] == 0 &&
          (!read_full_quad || state.sgpr[9] == 0xff), "preserve covered and helper results");
   lco_program_finish(&program);
}

void
test_vn_changed_gate(void)
{
   test_compare_quad_domain(false);
   test_compare_quad_domain(true);
   test_mask_intersection(false, false);
   test_mask_intersection(true, false);
   test_mask_intersection(false, true);

   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
   const struct lco_index mask = lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE + 1);
   const struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index input = lco_fixed(LCO_REG_VGPR, 1);
   const struct lco_index desc = lco_fixed(LCO_REG_SGPR, 4);
   for (unsigned half = 0; half < 2; ++half) {
      const struct lco_index copy = lco_temp(&program, LCO_REG_VGPR);
      expect(lco_build_s_mov_imm_b32(&b, mask, lco_constant(half ? 0xaa : 0x55)),
             "select alternating lanes");
      struct lco_instr *move = lco_build_v_mov_b32(&b, copy, input);
      struct lco_instr *store = lco_build_store_v_buff_b32(&b, copy, addr, desc, lco_constant(0));
      expect(move && store, "copy and publish the selected lanes");
      move->gate = store->gate = lco_predicate(1);
   }
   expect(lco_build_check(&b) && lco_build_exit(&b), "finish the masked writes");
   for (unsigned optimized = 0; optimized <= 1; ++optimized) {
      if (optimized)
         expect(lco_vn_program(&program), "optimize the masked writes");
      struct lco_eval state;
      lco_eval_init(&state, 0);
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
         state.vgpr[addr.value][lane] = lane * sizeof(uint32_t);
         state.vgpr[input.value][lane] = lane + 1;
      }
      expect(lco_eval_run(&program, &state), "run the masked writes");
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
         expect(state.memory[lane] == lane + 1, "each active lane publishes its input");
   }
   lco_program_finish(&program);
}

static void
check_root_fetch(bool change_address)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
   const struct lco_index base = lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO);
   struct lco_index word[4], value[2];
   for (unsigned i = 0; i < 2; ++i) {
      for (unsigned d = 0; d < 4; ++d)
         word[d] = lco_temp(&program, LCO_REG_SGPR);
      if (i && change_address)
         expect(lco_build_s_mov_imm_b32(&b, base, lco_constant(16)), "change the flat address");
      expect(lco_load_root_record(&b, word, LCO_ABI_CONST_ROOT_LO, 0) && lco_build_check(&b),
             "read four words at the current address");
      value[i] = word[0];
   }
   for (unsigned i = 0; i < 2; ++i) {
      struct lco_index data = lco_temp(&program, LCO_REG_VGPR);
      expect(lco_build_v_mov_b32(&b, data, i ? lco_neg(value[i]) : value[i]) &&
             lco_build_store_v_buff_b32(&b, data, lco_fixed(LCO_REG_VGPR, 0),
                                        lco_fixed(LCO_REG_SGPR, 8), lco_constant(4 * i)),
             "publish each fetch");
   }
   expect(lco_build_check(&b) && lco_build_exit(&b), "finish the readback");
   const uint32_t words[8] = { 19, 0, 0, 0, 31, 0, 0, 0 };
   for (unsigned optimized = 0; optimized <= 1; ++optimized) {
      if (optimized)
         expect(lco_cse_pure_loads(&program), "optimize the two fetches");
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.flat = words;
      state.flat_words = ARRAY_SIZE(words);
      expect(lco_eval_run(&program, &state) && state.memory[0] == words[0] &&
             state.memory[1] == (words[change_address ? 4 : 0] ^ (1u << 31)),
             "each fetch and its modified consumer read the current address");
   }
   lco_program_finish(&program);
}

void
test_root_fetch_reads_current_address(void)
{
   check_root_fetch(false);
   check_root_fetch(true);

   enum { SAME_TABLE, REBOUND, APPLICATION_READ, OTHER_OFFSET };
   for (unsigned variant = SAME_TABLE; variant <= OTHER_OFFSET; ++variant) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_index pointer[4], desc[4];
      for (unsigned d = 0; d < 4; ++d)
         pointer[d] = lco_temp(&program, LCO_REG_SGPR);
      expect(lco_load_root_record(&b, pointer, LCO_ABI_CS_KERNARG_SGPR_LO, 0),
             "load the table pointer from a launch record");
      for (unsigned i = 0; i < 2; ++i) {
         if (i) {
            b = lco_builder_init(&program, lco_program_create_block(&program));
            if (variant == REBOUND)
               expect(lco_build_s_mov_imm_b32(&b, pointer[0], lco_constant(32)),
                      "replace the low address word");
         }
         for (unsigned d = 0; d < 4; ++d)
            desc[d] = lco_temp(&program, LCO_REG_SGPR);
         const unsigned offset = i && variant == OTHER_OFFSET ? 16 : 0;
         struct lco_instr *load = lco_load_private_record(&b, desc, pointer[0], pointer[1],
                                                          lco_constant(offset));
         expect(load, "fetch the descriptor");
         load->is_invariant_load = variant != APPLICATION_READ;
         struct lco_index data = lco_temp(&program, LCO_REG_VGPR);
         expect(lco_build_v_mov_b32(&b, data, desc[3]) &&
                lco_build_store_v_buff_b32(&b, data, lco_fixed(LCO_REG_VGPR, 0),
                                           lco_fixed(LCO_REG_SGPR, 12), lco_constant(i * 4)),
                "consume the last word of each descriptor");
      }
      expect(lco_build_exit(&b) && lco_cse_pure_loads(&program), "fold dominated private loads");
      expect(b.block->instruction_count == (variant == SAME_TABLE ? 3 : variant == REBOUND ? 5 : 4),
             "share only a dominating read of the same immutable table entry");
      const uint32_t words[12] = {[0] = 16, [7] = 19, [11] = 31};
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.flat = words;
      state.flat_words = ARRAY_SIZE(words);
      expect(lco_eval_run(&program, &state) && state.memory[0] == 19 &&
             state.memory[1] == (variant == REBOUND || variant == OTHER_OFFSET ? 31 : 19),
             "each access uses the descriptor selected on its path");
      lco_program_finish(&program);
   }
}

void
test_dead_private_records(void)
{
   for (unsigned legacy = 0; legacy < 2; ++legacy) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      struct lco_index words[4];
      for (unsigned record = 0; record < 3; ++record) {
         for (unsigned i = 0; i < 4; ++i)
            words[i] = lco_temp(&program, LCO_REG_SGPR);
         struct lco_instr *load = lco_load_root_record(&b, words, LCO_ABI_CS_KERNARG_SGPR_LO, 16 * record);
         expect(load, "select a four-word fetch");
         /* The middle record models an ordinary application memory access. */
         load->is_invariant_load = record != 1;
      }
      expect(lco_build_s_mov_b32(&b, lco_fixed(LCO_REG_SGPR, 20), words[3]) &&
             lco_build_exit(&b), "observe only the last word of the final record");
      expect(legacy ? lco_dce_program(&program) : lco_dce_liveness_program(&program),
             "eliminate the unused private record");
      expect(b.block->instruction_count == 4 &&
             b.block->instructions[0]->opcode == LCO_OPCODE_LOAD_S_FLAT_W4 &&
             b.block->instructions[0]->srcs[2].value == 16 &&
             b.block->instructions[1]->opcode == LCO_OPCODE_LOAD_S_FLAT_W4 &&
             b.block->instructions[1]->srcs[2].value == 32,
             "retain the application access and the private record with a live tail");
      lco_program_finish(&program);
   }
}

void
test_load_cse_failure_reason(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
   expect(lco_build_b(&b, lco_constant(program.block_count)), "build an out-of-range branch");
   expect(!lco_cse_pure_loads(&program) && program.failure == LCO_FAILURE_INVALID_IR,
          "report the invalid branch");
   program.failure = LCO_FAILURE_NONE;
   lco_alloc_fail_after(1);
   const bool optimized = lco_cse_pure_loads(&program);
   lco_alloc_fail_after(0);
   expect(!optimized && program.failure == LCO_FAILURE_OUT_OF_MEMORY,
          "report allocation failure while building the CFG");
   lco_program_finish(&program);
}

void
test_phi_conditional_edges(void)
{
   for (unsigned zero_branch = 0; zero_branch < 2; ++zero_branch) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_block *entry = lco_program_create_block(&program);
      struct lco_block *join = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, entry);
      struct lco_index cond = lco_fixed(LCO_REG_SGPR, 0);
      expect(zero_branch ? lco_build_czb(&b, cond, lco_constant(1)) != NULL
                         : lco_build_cb(&b, cond, lco_constant(1)) != NULL,
             "branch and fall through to the same phi block");
      const struct lco_index result = lco_temp(&program, LCO_REG_SGPR);
      struct lco_instr *phi = lco_instr_create(LCO_OPCODE_P_PHI);
      expect(phi && lco_instr_set_def(phi, 0, result) &&
                lco_instr_set_src(phi, 0, lco_constant(11)) &&
                lco_instr_set_src(phi, 1, lco_constant(29)) &&
                lco_block_add_instr(join, phi),
             "give the two edges distinct phi values");
      b = lco_builder_init(&program, join);
      expect(lco_build_exit(&b), "end the conditional phi");
      struct lco_cfg before;
      expect(lco_cfg_build(&program, &before), "build unbound CFG");
      before.argument[entry->index][1] = 0;
      expect(!lco_cfg_bind_phi_join(&program, &before, join->index) &&
             program.failure == LCO_FAILURE_INVALID_IR && !join->phi_join &&
             !entry->phi_edge[0].join && !entry->phi_edge[1].join && !program.last_phi_join,
             "reject a conflicting arm without partially binding the join");
      lco_cfg_finish(&before);
      program.failure = LCO_FAILURE_NONE;
      expect(lco_prepare_phi_edges(&program) && program.block_count == 4,
             "bind both arms to dedicated transfer blocks");
      struct lco_block *taken = program.blocks[1];
      struct lco_block *other = program.blocks[2];
      struct lco_cfg cfg;
      const struct lco_phi_edge saved = other->phi_edge[0];
      other->phi_edge[0] = taken->phi_edge[0];
      expect(lco_cfg_build(&program, &cfg) && !cfg.resolvable,
             "two edges cannot own the same phi argument");
      lco_cfg_finish(&cfg);
      other->phi_edge[0] = saved;

      /* Exchange their layout while keeping the same paths. Both edges now
       * enter the join in the opposite order to the phi's source array. */
      b = lco_builder_init(&program, other);
      expect(lco_build_b(&b, lco_constant(join->index)), "keep former fallthrough target");
      program.blocks[1] = other;
      program.blocks[2] = taken;
      other->index = 1;
      taken->index = 2;
      struct lco_instr *branch = entry->instructions[entry->instruction_count - 1];
      branch->opcode = zero_branch ? LCO_OPCODE_CZB : LCO_OPCODE_CB;
      branch->srcs[1] = lco_constant(taken->index);
      expect(lco_lower_phis_program(&program), "lower conditional edges");
      for (unsigned condition = 0; condition < 2; ++condition) {
         struct lco_eval state;
         lco_eval_init(&state, 0);
         state.sgpr[cond.value] = condition;
         expect(lco_eval_run(&program, &state) &&
                   state.temps[result.value][0] == (condition != zero_branch ? 11 : 29),
                "only the selected edge supplies the phi value");
      }
      lco_program_finish(&program);
   }
}

void
test_phi_conditional_backedge(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_block *header = lco_program_create_block(&program);
   struct lco_block *exit = lco_program_create_block(&program);
   const struct lco_index current = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index next = lco_temp(&program, LCO_REG_SGPR);
   struct lco_builder b = lco_builder_init(&program, entry);
   expect(lco_build_b(&b, lco_constant(header->index)), "enter the loop");
   struct lco_instr *phi = lco_instr_create(LCO_OPCODE_P_PHI);
   expect(phi && lco_instr_set_def(phi, 0, current) &&
             lco_instr_set_src(phi, 0, lco_constant(0)) &&
             lco_instr_set_src(phi, 1, next) && lco_block_add_instr(header, phi),
          "build a loop-carried scalar phi");
   b = lco_builder_init(&program, header);
   expect(lco_build_s_xor_b32(&b, next, current, lco_constant(1)) &&
             lco_build_cb(&b, next, lco_constant(header->index)),
          "take the backedge only on the first iteration");
   b = lco_builder_init(&program, exit);
   expect(lco_build_exit(&b), "finish the loop");
   struct lco_eval state;
   lco_eval_init(&state, 0);
   expect(lco_lower_phis_program(&program) && lco_eval_run(&program, &state) &&
             state.temps[current.value][0] == 1 && state.temps[next.value][0] == 0,
          "the exit retains the last header value and the next candidate");
   lco_program_finish(&program);
}

enum loop_prefix {
   NO_PREFIX,
   UNIFORM_PREFIX,
   DIVERGENT_PREFIX,
   NESTED_PREFIX,
   GUARDED_EXIT,
   LANE_GUARDED_EXIT,
};

/* Each lane owns one output pair and one word per trip. The loop has two
 * predecessors of its exit, and both words on the inner break vary by trip. */
static void
check_two_exit_loop(bool mirror, bool compile_nir, enum loop_prefix prefix)
{
   enum { trips = 3, lanes = LCO_EVAL_LANES };
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "64-bit two-exit loop");
   b.shader->info.workgroup_size[0] = lanes;
   nir_def *lane = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *limit = nir_iand_imm(&b, lane, 3);
   nir_def *address = nir_ishl_imm(&b, lane, 2);
   nir_block *entry = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_cursor_current_block(b.cursor);
   nir_phi_instr *trip = nir_phi_instr_create(b.shader);
   nir_def_init(&trip->instr, &trip->def, 1, 32);
   nir_phi_instr_add_src(trip, entry, zero);
   nir_def *base = nir_ior(&b, lane, nir_ishl_imm(&b, &trip->def, 4));
   nir_def *term = nir_pack_64_2x32_split(&b, nir_iadd_imm(&b, base, 13),
                                           nir_iadd_imm(&b, base, 29));
   /* A guarded store before the exit records the last trip for each selected lane. */
   if (prefix == UNIFORM_PREFIX || prefix == DIVERGENT_PREFIX || prefix == NESTED_PREFIX) {
      nir_def *group = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *which = group;
      if (prefix == DIVERGENT_PREFIX || prefix == NESTED_PREFIX)
         which = nir_iand_imm(&b, nir_ixor(&b, group, lane), 1);
      nir_if *guard = nir_push_if(&b, nir_ieq_imm(&b, which, 0));
      nir_if *inner = NULL;
      if (prefix == NESTED_PREFIX)
         inner = nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, lane, 2), 0));
      nir_store_ssbo(&b, base, zero, nir_iadd_imm(&b, address, 20 * lanes),
                     .align_mul = 4, .write_mask = 1);
      if (inner)
         nir_pop_if(&b, inner);
      nir_pop_if(&b, guard);
   }
   nir_if *enable = NULL;
   if (prefix == GUARDED_EXIT || prefix == LANE_GUARDED_EXIT) {
      nir_def *group = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      if (prefix == LANE_GUARDED_EXIT)
         group = nir_iand_imm(&b, nir_ixor(&b, lane, group), 1);
      enable = nir_push_if(&b, nir_ieq_imm(&b, group, 0));
   }
   nir_if *done = nir_push_if(&b, nir_uge_imm(&b, &trip->def, trips));
   nir_block *term_pred = nir_cursor_current_block(b.cursor);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, done);
   if (enable)
      nir_pop_if(&b, enable);

   nir_def *word = nir_iadd_imm(&b, base, 7);
   nir_def *slot = nir_ior(&b, address, nir_imul_imm(&b, &trip->def, 4 * lanes));
   nir_store_ssbo(&b, word, zero, nir_iadd_imm(&b, slot, 8 * lanes),
                  .align_mul = 4, .write_mask = 1);
   nir_def *taken = nir_pack_64_2x32_split(&b, word, nir_iadd_imm(&b, base, 41));
   nir_def *condition = mirror ? nir_ine(&b, &trip->def, limit)
                               : nir_ieq(&b, &trip->def, limit);
   nir_if *early = nir_push_if(&b, condition);
   if (mirror)
      nir_push_else(&b, early);
   nir_block *break_pred = nir_cursor_current_block(b.cursor);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, early);
   nir_def *step = nir_iadd_imm(&b, &trip->def, 1);
   nir_phi_instr_add_src(trip, nir_cursor_current_block(b.cursor), step);
   nir_instr_insert(nir_before_block(header), &trip->instr);
   nir_pop_loop(&b, loop);
   nir_phi_instr *result = nir_phi_instr_create(b.shader);
   nir_def_init(&result->instr, &result->def, 1, 64);
   nir_phi_instr_add_src(result, term_pred, term);
   nir_phi_instr_add_src(result, break_pred, taken);
   nir_builder_instr_insert(&b, &result->instr);
   nir_store_ssbo(&b, nir_unpack_64_2x32_split_x(&b, &result->def), zero, address,
                  .align_mul = 4, .write_mask = 1);
   nir_store_ssbo(&b, nir_unpack_64_2x32_split_y(&b, &result->def), zero,
                  nir_iadd_imm(&b, address, 4 * lanes), .align_mul = 4, .write_mask = 1);
   nir_validate_shader(b.shader, "wide exit and per-iteration stores");

   struct lco_binary from_nir = {0};
   if (compile_nir)
      expect(lco_compile_shader_nir(b.shader, NULL, &from_nir) == LCO_SUCCESS,
             from_nir.error);
   /* Replay selection on the NIR left by the normal compile so the evaluated
    * register program can be tied to its actual packed bytes. */
   struct lco_program program = {0};
   struct lco_binary binary = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
          LCO_SUCCESS, error);
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
   if (compile_nir)
      expect(binary.code_size == from_nir.code_size &&
             !memcmp(binary.code, from_nir.code, binary.code_size),
             "evaluated program reproduces the normal compiler output");
   const unsigned groups = prefix == NO_PREFIX ? 1 : 2;
   for (unsigned group = 0; group < groups; ++group) {
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.sgpr[LCO_ABI_CS_GROUP_ID_SGPR] = group;
      uint32_t expected[ARRAY_SIZE(state.memory)];
      memset(expected, 0xa5, sizeof(expected));
      memcpy(state.memory, expected, sizeof(expected));
      for (unsigned i = 0; i < lanes; ++i) {
         state.vgpr[0][i] = i;
         unsigned last = i % 4;
         unsigned exit_value = i + 16 * last;
         bool enabled = prefix == LANE_GUARDED_EXIT ? ((group ^ i) & 1) == 0
                      : prefix == GUARDED_EXIT ? group == 0 : true;
         bool term_wins = last == trips && enabled;
         if ((prefix == UNIFORM_PREFIX && group == 0) ||
             (prefix == DIVERGENT_PREFIX && ((group ^ i) & 1) == 0) ||
             (prefix == NESTED_PREFIX && ((group ^ i) & 1) == 0 && (i & 2) == 0))
            expected[5 * lanes + i] = exit_value;
         expected[i] = exit_value + (term_wins ? 13 : 7);
         expected[lanes + i] = exit_value + (term_wins ? 29 : 41);
         for (unsigned t = 0; t <= last && (!term_wins || t < trips); ++t)
            expected[(2 + t) * lanes + i] = i + 16 * t + 7;
      }
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned i = 0; i < ARRAY_SIZE(expected); ++i) {
         if (state.memory[i] != expected[i])
            fprintf(stderr, "mirror=%u prefix=%u group=%u word=%u: %08x != %08x\n",
                    mirror, prefix, group, i, state.memory[i], expected[i]);
         expect(state.memory[i] == expected[i], "wide exit and per-trip memory");
      }
   }
   lco_binary_finish(&from_nir);
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_two_exit_loop(void)
{
   for (unsigned mirror = 0; mirror < 2; ++mirror) {
      for (enum loop_prefix prefix = NO_PREFIX; prefix <= LANE_GUARDED_EXIT; ++prefix) {
         check_two_exit_loop(mirror, false, prefix);
         check_two_exit_loop(mirror, true, prefix);
      }
   }
}

void
test_adjacent_condition_branch(void)
{
   const struct lco_index conds[] = {lco_fixed(LCO_REG_SGPR, 10),
                                     lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE + 1),
                                     lco_scc()};
   const uint32_t selector[] = {10, 0x7d, 0x80};
   const uint32_t values[] = {0, 1, 0x80000000};
   for (unsigned c = 0; c < ARRAY_SIZE(conds); ++c) {
      for (unsigned zero = 0; zero < 2; ++zero) {
         for (unsigned gap = 0; gap < 2; ++gap) {
            struct lco_program p;
            lco_program_init(&p, MESA_SHADER_COMPUTE);
            struct lco_builder entry = lco_builder_init(&p, lco_program_create_block(&p));
            struct lco_builder fall = lco_builder_init(&p, lco_program_create_block(&p));
            struct lco_builder end = lco_builder_init(&p, lco_program_create_block(&p));
            for (unsigned w = 0; w < 2; ++w) {
               struct lco_index source = lco_fixed(LCO_REG_SGPR, 7 - w);
               expect(c == 2 ? lco_build_s_cmp_ne_u32(&entry, conds[c], source, lco_constant(0))
                             : lco_build_s_mov_b32(&entry, conds[c], source),
                      "write old then new condition");
               if (!w || gap)
                  expect(lco_build_nop(&entry), "space the control pair");
            }
            struct lco_instr *branch = zero ? lco_build_czb(&entry, conds[c], lco_constant(2))
                                            : lco_build_cb(&entry, conds[c], lco_constant(2));
            expect(branch && lco_registers_conflict(entry.block->instructions[2], branch),
                   "the scheduler sees the branch read the condition writer's register");
            expect(lco_build_v_mov_b32(&fall, lco_fixed(LCO_REG_VGPR, 8), lco_fixed(LCO_REG_VGPR, 5)) &&
                   lco_build_exit(&end), "mark fall-through");
            char error[192] = {0};
            uint32_t words[14];
            size_t count = 6 + gap;
            struct lco_binary bin = {.code = words, .code_size = count * 8, .instruction_count = count};
            expect(lco_layout_program(&p, error, sizeof(error)) &&
                   lco_pack_program(&p, &bin, false, error, sizeof(error)), error);
            expect(words[4] == (selector[c] << 24 | (c == 2 ? 0x6606 : 6)) &&
                   words[5] == (c == 2 ? 0x3f : 0x1c), "pack the observed condition writer");
            if (gap)
               expect(words[6] == 0 && words[7] == 0x40300000, "pack one intervening nop");
            expect(words[6 + gap * 2] == 1 &&
                   words[7 + gap * 2] == ((zero ? 0x40340000 : 0x40270000) | selector[c]),
                   "branch from the measured distance and skip exactly the marker");
            for (unsigned v = 0; v < ARRAY_SIZE(values); ++v) {
               struct lco_eval state;
               lco_eval_init(&state, 0);
               state.lanes = 32;
               state.mask[0] = UINT32_MAX;
               state.sgpr[6] = values[v];
               state.sgpr[7] = !values[v];
               for (unsigned lane = 0; lane < state.lanes; ++lane) {
                  state.vgpr[8][lane] = 100 + lane;
                  state.vgpr[5][lane] = 200 + lane;
               }
               expect(lco_eval_run(&p, &state), lco_eval_unsupported_name(&state));
               const bool taken = zero ? !values[v] : values[v] != 0;
               for (unsigned lane = 0; lane < state.lanes; ++lane)
                  expect(state.vgpr[8][lane] == (taken ? 100 : 200) + lane,
                         "the edge observes the newest condition value");
            }
            lco_program_finish(&p);
         }
      }
   }
}

/* Exercise the transformations for every scalar calculation in the frozen
 * inventory. A flag-only result or an implicit carry input changes which
 * uses two otherwise identical instructions may share. */
void
test_scalar_value_effects(void)
{
   unsigned checked = 0;
   for (enum lco_opcode op = 0; op < LCO_OPCODE_COUNT; ++op) {
      const struct lco_opcode_info *info = &lco_opcode_infos[op];
      /* Machine calculations only: a pseudo has no encoding and no machine
       * opcode, so building it through the generic insert path here would be
       * asking the frozen inventory to describe something it does not.
       * p_addr_add states a definition group, which this loop cannot build. */
      if (info->format < LCO_FORMAT_SOP1 ||
          info->format > LCO_FORMAT_SOP2_TWO_ADDRESS ||
          info->machine_opcode == LG200_OPCODE_INVALID || !info->can_eliminate)
         continue;
      ++checked;
      for (unsigned mode = 0; mode < 3; ++mode) {
         struct lco_program p;
         lco_program_init(&p, MESA_SHADER_COMPUTE);
         struct lco_builder b = lco_builder_init(&p, lco_program_create_block(&p));
         enum lco_reg_class cls = info->def_types[0] & LCO_OPERAND_SGPR ? LCO_REG_SGPR :
            info->def_types[0] & LCO_OPERAND_LANE_MASK ? LCO_REG_LANE_MASK : LCO_REG_SCC;
         struct lco_index dst[2], src[LCO_MAX_SRCS];
         for (unsigned i = 0; i < info->num_srcs; ++i)
            src[i] = info->src_types[i] & LCO_OPERAND_SGPR
               ? lco_fixed(LCO_REG_SGPR, 2 + i) : lco_constant(1);
         bool carry = lco_instr_reads_carry_implicitly(&(struct lco_instr){.opcode = op});
         if (carry)
            expect(lco_build_s_cmp_eq_i32(&b, lco_scc(), src[0], src[0]), info->name);
         for (unsigned i = 0; i < 2; ++i) {
            dst[i] = lco_temp(&p, cls);
            expect(lco_builder_insert(&b, op, 1, &dst[i], info->num_srcs, src), info->name);
            if (mode == 2 && (info->scc_clobber || cls == LCO_REG_SCC))
               expect(lco_build_s_select_b32(&b, lco_fixed(LCO_REG_SGPR, 20 + i),
                                             src[0], src[0], lco_scc()), info->name);
         }
         struct lco_instr *consumer = NULL;
         if (mode == 1 && cls != LCO_REG_SCC)
            consumer = lco_build_s_mov_b32(&b, lco_fixed(LCO_REG_SGPR, 18), dst[1]);
         expect(lco_build_exit(&b) && lco_vn_program(&p), info->name);
         if (consumer)
            expect(consumer->srcs[0].value == dst[carry ? 1 : 0].value, info->name);
         expect(lco_dce_liveness_program(&p), info->name);
         unsigned remaining = 0;
         for (size_t i = 0; i < b.block->instruction_count; ++i) {
            const struct lco_instr *ins = b.block->instructions[i];
            remaining += ins->opcode == op && ins->defs[0].kind == LCO_INDEX_TEMP;
         }
         if (mode == 0)
            expect(!remaining, info->name);
         if (mode == 2 && (info->scc_clobber || cls == LCO_REG_SCC))
            expect(remaining == 2, info->name);
         lco_program_finish(&p);
      }
   }
   expect(checked == 112, "frozen scalar calculation inventory");
}
