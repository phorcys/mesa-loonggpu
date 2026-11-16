/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_builder.h"
#include "lco_effects.h"
#include "lco_exec_verify.h"
#include "lco_resource_ssa.h"
#include "lco_isel.h"
#include "lco_mask.h"
#include "lco_ra_internal.h"
#include "lco_eval.h"
#include "lco_passes.h"
#include "lco_ra_verify.h"
#include "lco_nir_internal.h"
#include "lco_test_util.h"

#include "compiler/nir/nir_builder.h"

/* One input of AND is a snapshot of the other. Placement may rewrite both
 * to that scalar. A different snapshot or a changed modifier is observable. */
static void
check_aliased_mask_replay(void)
{
   struct lco_program logical;
   lco_program_init(&logical, MESA_SHADER_COMPUTE);
   struct lco_builder b = lco_builder_init(&logical, lco_program_create_block(&logical));
   struct lco_index input = lco_fixed(LCO_REG_SGPR, 8);
   struct lco_index snapshot = lco_temp(&logical, LCO_REG_LANE_MASK);
   struct lco_index result = lco_temp(&logical, LCO_REG_LANE_MASK);
   expect(lco_build_s_mov_b32(&b, snapshot, input) &&
          lco_build_s_and_b32(&b, result, input, snapshot), "construct intersected snapshot");
   struct lco_instr *use = lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 2), lco_neg(result));
   expect(use != NULL, "read the modified bitmap as vector data");
   use->gate = result;
   struct lco_program placed;
   expect(lco_program_clone(&logical, &placed), "copy logical mask program");
   struct lco_block *block = placed.blocks[0];
   for (unsigned i = 0; i < block->instruction_count; ++i)
      block->instructions[i]->mask_origin = i + 1;
   struct lco_instr *def = block->instructions[1];
   struct lco_instr *read = block->instructions[2];
   def->defs[0] = read->gate = lco_predicate(1);
   def->srcs[1] = input;
   read->srcs[0] = lco_neg(lco_predicate(1));
   char error[160] = {0};
   expect(lco_verify_gate_placement(&logical, &placed, error, sizeof(error)) == LCO_FAILURE_NONE,
          "folding two aliases retains the same AND result");
   def->srcs[1] = lco_fixed(LCO_REG_SGPR, 9);
   expect(lco_verify_gate_placement(&logical, &placed, error, sizeof(error)) == LCO_FAILURE_INVALID_IR,
          "reject a different scalar reaching the same AND");
   def->srcs[1] = input;
   read->srcs[0].modifiers = 0;
   expect(lco_verify_gate_placement(&logical, &placed, error, sizeof(error)) == LCO_FAILURE_INVALID_IR,
          "reject a missing mask-as-data source modifier");
   lco_program_finish(&placed);
   lco_program_finish(&logical);
}

void
test_selected_and_allocated_arm_gates(void)
{
   check_aliased_mask_replay();
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "divergent shared write");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.shared_size = 32;
   nir_def *lane = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *address = nir_imul_imm(&b, lane, 4);
   nir_if *branch = nir_push_if(&b, nir_ilt_imm(&b, lane, 4));
   nir_store_shared(&b, nir_imm_int(&b, 1), address, .align_mul = 4);
   nir_push_else(&b, branch);
   nir_store_shared(&b, nir_imm_int(&b, 2), address, .align_mul = 4);
   nir_pop_if(&b, branch);

   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS, error);

   struct lco_instr *store[2] = {0};
   unsigned count = 0;
   for (size_t n = 0; n < program.block_count; ++n)
      for (size_t i = 0; i < program.blocks[n]->instruction_count; ++i) {
         struct lco_instr *ins = program.blocks[n]->instructions[i];
         if (ins->opcode == LCO_OPCODE_STORE_SM_B32 && count < 2)
            store[count++] = ins;
      }
   expect(count == 2 && store[0]->gate.kind == LCO_INDEX_TEMP &&
          store[1]->gate.kind == LCO_INDEX_TEMP && store[0]->gate.value != store[1]->gate.value,
          "selection binds each arm's store to its own mask");
   uint32_t ids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
   struct lco_program logical;
   expect(lco_program_clone(&program, &logical), "save the selected gates");
   for (size_t n = 0; n < program.block_count; ++n)
      for (size_t i = 0; i < program.blocks[n]->instruction_count; ++i)
         program.blocks[n]->instructions[i]->mask_origin = i + 1;
   for (unsigned pass = 0; pass < 3; ++pass) {
      if (pass == 1)
         expect(lco_prepare_instruction_gates(&program, NULL, error, sizeof(error)), error);
      if (pass == 2)
         store[0]->gate = store[1]->gate;
      if (pass) {
         enum lco_failure_reason failure = lco_verify_gate_placement(&logical, &program, error, sizeof(error));
         expect(failure == (pass == 2 ? LCO_FAILURE_INVALID_IR : LCO_FAILURE_NONE),
                "source replay distinguishes a different initialized gate");
      }
      struct lco_eval state;
      lco_eval_init_lanes(&state, ids, 8);
      for (unsigned lane = 0; lane < 8; ++lane)
         state.vgpr[0][lane] = lane;
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      bool matched = true;
      for (unsigned lane = 0; lane < 8; ++lane)
         matched &= state.shared[lane] == (lane < 4 ? 1u : 2u);
      expect(matched == (pass != 2), "each store must write exactly its four lanes");
   }
   lco_program_finish(&program);
   lco_program_finish(&logical);
   ralloc_free(b.shader);
}

/* The latch mutates its scalar twice. The header must receive the value
 * captured on this edge even though the scalar changes before the branch. */
static void
check_entry_capture_join(bool overwrite_p0, bool overwrite_capture)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder b[4];
   for (unsigned i = 0; i < ARRAY_SIZE(b); ++i)
      b[i] = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index exec = program.selection_exec = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_index saved = lco_temp(&program, LCO_REG_SGPR);
   struct lco_instr *capture = lco_build_s_mov_b32(&b[0], saved, lco_predicate(0));
   expect(capture, "capture the launch word before the branch");
   capture->is_entry_capture = true;
   expect(lco_build_cb(&b[0], lco_fixed(LCO_REG_SGPR, 0), lco_constant(2)) &&
          lco_build_s_mov_b32(&b[1], exec, saved) && lco_build_b(&b[1], lco_constant(3)),
          "one edge uses the entry snapshot");
   if (overwrite_p0 || overwrite_capture)
      expect(lco_build_s_mov_imm_b32(&b[2], overwrite_p0 ? lco_predicate(0) : saved,
                                     lco_constant(0x55)), "invalidate entry equivalence");
   expect(lco_build_b(&b[2], lco_constant(3)), "the other edge uses launch p0");
   struct lco_instr *use = lco_build_v_mov_imm_b32(&b[3], lco_fixed(LCO_REG_VGPR, 0),
                                                  lco_constant(7));
   char error[192] = {0};
   expect(use && lco_build_exit(&b[3]) && lco_seal_exec_ssa(&program, error, sizeof(error)), error);
   expect(b[3].block->instructions[0]->is_gate_phi == (overwrite_p0 || overwrite_capture),
          "merge only equivalent immutable launch words");
   if (!overwrite_p0 && !overwrite_capture)
      expect(use->gate.kind == LCO_INDEX_TEMP && use->gate.value == saved.value,
             "consume the dominating entry capture");
   use->gate = (struct lco_index){0};
   expect(lco_pipeline_run_pass(&program, NULL, "verify-pre-ra-lanes", error, sizeof(error)) ==
          LCO_ERROR_INVALID_IR && strstr(error, "missing gate"),
          "reject a replacement that dropped its gate even when it has no VGPR source");
   lco_program_finish(&program);
}

void
test_loop_gate_arguments(void)
{
   check_entry_capture_join(false, false);
   check_entry_capture_join(true, false);
   check_entry_capture_join(false, true);

   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder blocks[3];
   for (unsigned b = 0; b < ARRAY_SIZE(blocks); ++b)
      blocks[b] = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index var = program.selection_exec = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_index scalar = lco_temp(&program, LCO_REG_SGPR);
   struct lco_instr *use = lco_build_v_mov_imm_b32(&blocks[1], lco_fixed(LCO_REG_VGPR, 0), lco_constant(7));
   expect(use && lco_build_s_mov_imm_b32(&blocks[2], scalar, lco_constant(3)) &&
          lco_build_s_mov_b32(&blocks[2], var, scalar) &&
          lco_build_s_mov_imm_b32(&blocks[2], scalar, lco_constant(4)) &&
          lco_build_b(&blocks[2], lco_constant(1)), "construct loop argument");
   char error[160] = {0};
   expect(lco_seal_exec_ssa(&program, error, sizeof(error)), error);
   const struct lco_instr *phi = blocks[1].block->instructions[0];
   const struct lco_instr *snapshot = blocks[2].block->instructions[1];
   expect(phi->is_gate_phi && use->gate.value == phi->defs[0].value &&
          blocks[0].block->exit_gate.kind == LCO_INDEX_FIXED &&
          blocks[2].block->exit_gate.value == snapshot->defs[0].value &&
          snapshot->defs[0].value != scalar.value && snapshot->srcs[0].value == scalar.value,
          "launch and the immutable latch snapshot reach the header");
   struct lco_cfg cfg = {0};
   expect(lco_cfg_build(&program, &cfg), "resolve header predecessors");
   const struct lco_index saved = use->gate;
   use->gate = snapshot->defs[0];
   expect(lco_verify_exec_ssa(&program, &cfg, error, sizeof(error)) == LCO_FAILURE_INVALID_IR,
          "the latch does not dominate the first header use");
   use->gate = lco_predicate(2);
   expect(lco_verify_exec_ssa(&program, &cfg, error, sizeof(error)) == LCO_FAILURE_INVALID_IR,
          "p2 is not a launch value");
   use->gate = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_verify_exec_ssa(&program, &cfg, error, sizeof(error)) == LCO_FAILURE_INVALID_IR,
          "an unwritten temporary cannot gate a vector write");
   use->gate = saved;
   blocks[0].block->exit_gate = saved;
   expect(lco_verify_exec_ssa(&program, &cfg, error, sizeof(error)) == LCO_FAILURE_INVALID_IR &&
          strstr(error, "edge bb0 -> bb1"), "a header cannot provide its own entry argument");
   blocks[0].block->exit_gate = lco_predicate(0);
   expect(lco_verify_exec_ssa(&program, &cfg, error, sizeof(error)) == LCO_FAILURE_NONE,
          "restoring the launch edge repairs the header");
   lco_cfg_finish(&cfg);
   lco_program_finish(&program);

   lco_program_init(&program, MESA_SHADER_COMPUTE);
   var = program.selection_exec = lco_temp(&program, LCO_REG_LANE_MASK);
   const unsigned edges = LCO_MAX_SRCS + 3;
   for (unsigned e = 0; e <= edges; ++e)
      expect(lco_program_create_block(&program), "create multiway join");
   for (unsigned e = 0; e < edges; ++e) {
      struct lco_builder b = lco_builder_init(&program, program.blocks[e]);
      expect(lco_build_s_mov_imm_b32(&b, var, lco_constant(e + 1)), "define incoming word");
      if (e + 1 < edges)
         expect(lco_build_cb(&b, lco_fixed(LCO_REG_SGPR, e), lco_constant(edges)), "branch to join");
   }
   struct lco_builder join = lco_builder_init(&program, program.blocks[edges]);
   use = lco_build_v_mov_imm_b32(&join, lco_fixed(LCO_REG_VGPR, 0), lco_constant(7));
   expect(use && lco_build_exit(&join) && lco_seal_exec_ssa(&program, error, sizeof(error)), error);
   expect(join.block->instructions[0]->is_gate_phi && use->gate.kind == LCO_INDEX_TEMP,
          "join arity is independent of instruction operand capacity");
   expect(lco_lower_phis_program(&program), "split and lower each incoming edge");
   unsigned supplied = 0;
   for (size_t b = 0; b < program.block_count; ++b)
      for (size_t i = 0; i < program.blocks[b]->instruction_count; ++i) {
         const struct lco_instr *ins = program.blocks[b]->instructions[i];
         if (lco_is_independent_edge_copy(ins) && ins->defs[0].value == use->gate.value)
            ++supplied;
      }
   expect(supplied == edges, "each incoming edge supplies its own word");
   lco_program_finish(&program);
}

void
test_lane_coverage(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder entry = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_builder arm = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_builder join = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index cond = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_index rest = lco_temp(&program, LCO_REG_SGPR);
   struct lco_index data = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index launch = lco_predicate(0);
   struct lco_instr *cmp = lco_build_v_cmp_eq_i32(&entry, cond, lco_fixed(LCO_REG_VGPR, 0),
                                                  lco_constant(7));
   /* The compare returns a subset of launch, so XOR computes the complement
    * inside launch. The skipped edge implies that every cond lane is zero. */
   expect(cmp && lco_build_s_xor_b32(&entry, rest, launch, cond), "split launch");
   struct lco_instr *left = lco_build_v_mov_imm_b32(&entry, data, lco_constant(1));
   struct lco_instr *skip = lco_build_czb(&entry, cond, lco_constant(2));
   struct lco_instr *right = lco_build_v_mov_imm_b32(&arm, data, lco_constant(2));
   struct lco_instr *read = lco_build_v_mov_b32(&join, lco_fixed(LCO_REG_VGPR, 1), data);
   expect(left && skip && right && read && lco_build_exit(&join), "build partial writes");
   struct lco_compile_stats stats = {0};
   program.stats = &stats;
   left->gate = rest;
   right->gate = cond;
   char error[192] = {0};
   expect(lco_verify_lane_coverage(&program, error, sizeof(error)) == LCO_FAILURE_NONE, error);
   right->gate = rest;
   expect(lco_verify_lane_coverage(&program, error, sizeof(error)) == LCO_FAILURE_LANE_COVERAGE_UNPROVEN &&
          strstr(error, "bb2 instruction 0"), "two writes to the same arm leave a hole");
   expect(stats.lane_coverage.passed == 1 && stats.lane_coverage.unproven == 1 &&
          !stats.lane_coverage.witness, "count an inconclusive use separately from a concrete witness");
   right->gate = cond;
   skip->opcode = LCO_OPCODE_CB;
   expect(lco_verify_lane_coverage(&program, error, sizeof(error)) == LCO_FAILURE_LANE_COVERAGE_UNPROVEN,
          "a wave taking the nonzero edge can skip the defining block");
   skip->opcode = LCO_OPCODE_CZB;
   read->srcs[0] = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_verify_lane_coverage(&program, error, sizeof(error)) == LCO_FAILURE_LANE_COVERAGE_UNPROVEN,
          "an unwritten vector is rejected at its use");
   struct lco_index merged = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *phi = lco_instr_create(LCO_OPCODE_P_PHI);
   expect(phi && lco_instr_set_def(phi, 0, merged) &&
          lco_instr_set_src(phi, 0, data) && lco_instr_set_src(phi, 1, data) &&
          lco_block_insert_instr_at(join.block, 0, phi), "insert a virtual join");
   read->srcs[0] = merged;
   expect(lco_verify_lane_coverage(&program, error, sizeof(error)) == LCO_FAILURE_NONE, error);
   struct lco_index arm_data = lco_temp(&program, LCO_REG_VGPR);
   right->defs[0] = arm_data;
   arm.block->exit_gate = cond;
   phi->srcs[1] = arm_data;
   read->gate = cond;
   expect(lco_verify_lane_coverage(&program, error, sizeof(error)) == LCO_FAILURE_NONE, error);
   phi->srcs[0] = arm_data;
   expect(lco_pipeline_run_pass(&program, NULL, "verify-lane-coverage", error, sizeof(error)) ==
             LCO_ERROR_UNSUPPORTED && program.failure == LCO_FAILURE_LANE_COVERAGE_UNPROVEN,
          "the production pass rejects a phi reading the opposite arm's value");
   phi->srcs[0] = data;
   expect(lco_pipeline_run_pass(&program, NULL, "prepare-phi-edges", error, sizeof(error)) ==
             LCO_SUCCESS, "prepare vector phi transfers");
   expect(lco_pipeline_run_pass(&program, NULL, "verify-pre-ra-lanes", error, sizeof(error)) ==
             LCO_SUCCESS, error);
   struct lco_instr *marker = NULL;
   for (size_t i = 0; i < arm.block->instruction_count; ++i)
      if (arm.block->instructions[i]->opcode == LCO_OPCODE_P_PHI_GATE)
         marker = arm.block->instructions[i];
   expect(marker && marker->gate.kind == LCO_INDEX_TEMP, "the prepared edge owns its gate");
   marker->gate = rest;
   expect(lco_pipeline_run_pass(&program, NULL, "verify-pre-ra-lanes", error, sizeof(error)) ==
             LCO_ERROR_UNSUPPORTED && program.failure == LCO_FAILURE_LANE_COVERAGE_UNPROVEN,
          "the final virtual contract rejects an edge transfer under the opposite gate");
   lco_program_finish(&program);

   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   entry = lco_builder_init(&program, lco_program_create_block(&program));
   arm = lco_builder_init(&program, lco_program_create_block(&program));
   join = lco_builder_init(&program, lco_program_create_block(&program));
   cond = lco_temp(&program, LCO_REG_LANE_MASK);
   rest = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_index qleft = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_index qright = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_index qread = lco_temp(&program, LCO_REG_LANE_MASK);
   data = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_cmp_eq_i32(&entry, cond, lco_fixed(LCO_REG_VGPR, 0), lco_constant(7)) &&
          lco_build_s_andn2_b32(&entry, rest, launch, cond) &&
          lco_build_s_wqm_b32(&entry, qleft, rest) &&
          lco_build_s_wqm_b32(&entry, qright, cond), "expand the two arms of the partition");
   left = lco_build_v_mov_imm_b32(&entry, data, lco_constant(1));
   expect(left && lco_build_czb(&entry, cond, lco_constant(2)), "skip the empty arm");
   right = lco_build_v_mov_imm_b32(&arm, data, lco_constant(2));
   expect(right && lco_build_s_wqm_b32(&join, qread, launch), "expand the parent at the join");
   read = lco_build_v_mov_b32(&join, lco_fixed(LCO_REG_VGPR, 1), data);
   expect(read && lco_build_exit(&join), "read both arms' helper lanes");
   left->gate = qleft;
   right->gate = qright;
   read->gate = qread;
   expect(lco_verify_lane_coverage(&program, error, sizeof(error)) == LCO_FAILURE_NONE, error);
   right->gate = cond;
   expect(lco_verify_lane_coverage(&program, error, sizeof(error)) == LCO_FAILURE_LANE_COVERAGE_UNPROVEN,
          "writing just the exact member can leave its helper unwritten");
   lco_program_finish(&program);

   /* A WQM expansion of x XOR x cannot expose an unwritten helper.
    * Flip one input to make a reachable read and check the opposite result. */
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   entry = lco_builder_init(&program, lco_program_create_block(&program));
   cond = lco_temp(&program, LCO_REG_SGPR);
   qread = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_instr *cancel = lco_build_s_xor_b32(&entry, cond, launch, launch);
   expect(cancel && lco_build_s_wqm_b32(&entry, qread, cond), "expand a cancelled mask");
   read = lco_build_v_mov_b32(&entry, lco_fixed(LCO_REG_VGPR, 1), lco_temp(&program, LCO_REG_VGPR));
   expect(read && lco_build_exit(&entry), "read an unwritten value under the expanded gate");
   read->gate = qread;
   expect(lco_verify_lane_coverage(&program, error, sizeof(error)) == LCO_FAILURE_NONE, error);
   cancel->srcs[1] = lco_constant(0);
   expect(lco_verify_lane_coverage(&program, error, sizeof(error)) != LCO_FAILURE_NONE,
          "an expanded nonempty mask can expose the unwritten helper");
   lco_program_finish(&program);

   lco_program_init(&program, MESA_SHADER_COMPUTE);
   entry = lco_builder_init(&program, lco_program_create_block(&program));
   data = lco_temp(&program, LCO_REG_VGPR);
   cond = lco_temp(&program, LCO_REG_LANE_MASK);
   expect(lco_build_s_mov_imm_b32(&entry, cond, lco_constant(1)), "enable lane zero");
   arm = lco_builder_init(&program, lco_program_create_block(&program));
   join = lco_builder_init(&program, lco_program_create_block(&program));
   expect(lco_build_b(&entry, lco_constant(arm.block->index)), "enter the masked write block");
   left = lco_build_v_mov_imm_b32(&arm, data, lco_constant(4));
   expect(left && lco_build_v_mov_b32(&arm, lco_fixed(LCO_REG_VGPR, 1), data) &&
          lco_build_v_mov_b32(&join, lco_fixed(LCO_REG_VGPR, 2), data) &&
          lco_build_exit(&join), "read the partial write on the fallthrough edge");
   arm.block->instructions[1]->gate = cond;
   left->gate = cond;
   expect(lco_pipeline_run_pass(&program, NULL, "verify-pre-ra-lanes", error, sizeof(error)) ==
          LCO_ERROR_INVALID_IR && strstr(error, "lane 1 reads before its first write"),
          "report the concrete lane from a full-wave entry replay");
   lco_program_finish(&program);

   lco_program_init(&program, MESA_SHADER_COMPUTE);
   entry = lco_builder_init(&program, lco_program_create_block(&program));
   data = lco_temp(&program, LCO_REG_VGPR);
   for (unsigned i = 0; i < 17; ++i) {
      cond = lco_temp(&program, LCO_REG_LANE_MASK);
      expect(lco_build_s_mov_b32(&entry, cond, lco_fixed(LCO_REG_SGPR, i)),
             "load an independent lane mask");
      left = lco_build_v_mov_imm_b32(&entry, data, lco_constant(i));
      expect(left != NULL, "write a subset of the destination");
      left->gate = cond;
   }
   expect(lco_build_v_mov_b32(&entry, lco_fixed(LCO_REG_VGPR, 1), data) &&
          lco_build_exit(&entry), "read the union of the written lanes");
   expect(lco_verify_lane_coverage(&program, error, sizeof(error)) == LCO_FAILURE_ATTEMPT_LIMIT &&
          strstr(error, "16 lane literals"), "classify a widened path that reaches entry");
   lco_program_finish(&program);
}
