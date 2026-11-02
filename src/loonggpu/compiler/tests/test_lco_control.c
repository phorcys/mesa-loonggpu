/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

/* control selection tests, moved out of test_lco.c (F-CLN-11). */

#include "tests/lco_eval.h"
#include "lco_alloc.h"
#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_compiler.h"
#include "lco_gather.h"
#include "lco_isel.h"
#include "lco_mask.h"
#include "lco_liveness.h"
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
#include "instruction_selection/lco_gs_plan.h"

/* Shared with test_lco.c (F-CLN-11). */
unsigned count_program_opcode(const struct lco_program *program,
                              enum lco_opcode opcode);
unsigned count_gs_cut_payload_resets(const struct lco_program *program,
                                     unsigned sep_register);
unsigned count_emit_vertex(nir_shader *shader);

void
test_control_flow_branch_contract(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO uniform branch VS");
   nir_def *uniform = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *condition =
      nir_ieq(&b, nir_iand_imm(&b, uniform, 1), nir_imm_int(&b, 1));

   nir_push_if(&b, condition);
   nir_store_output(&b, nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);
   nir_push_else(&b, NULL);
   nir_store_output(&b, nir_imm_vec4(&b, 0.0f, 1.0f, 0.0f, 1.0f),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR1);
   nir_pop_if(&b, NULL);
   nir_store_output(&b, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);

   struct lco_binary binary;
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   enum lco_status cstat = lco_compile_shader_nir(b.shader, &options, &binary);
   expect(cstat == LCO_SUCCESS,
          "compile a uniform SCC branch with varying exports in both arms");
   unsigned b_count = 0, cb_count = 0, czb_count = 0, exit_count = 0;
   for (size_t n = 0; n < binary.instruction_count; ++n) {
      const uint32_t hi = binary.code[n * 2 + 1];
      const uint32_t lo = binary.code[n * 2];
      if ((hi & 0xd07f0000) == 0x40260000 && (lo & 0x80) == 0)
         b_count++;
      if ((hi & 0xd07f0000) == 0x40270000)
         cb_count++;
      if ((hi & 0xd07f0000) == 0x40340000)
         czb_count++;
      if ((hi & 0xd07f0000) == 0x402e0000)
         exit_count++;
   }
   expect(b_count >= 1 && (cb_count + czb_count) == 1 && exit_count == 1,
          "uniform branches lower to reviewed cb/czb and b forms");
   expect(binary.info.writes_position,
          "branched shader still exports its position");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);

   nir_builder e = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO non-uniform branch gate");
   nir_def *id2 = nir_load_vertex_id(&e);
   nir_def *lane_condition =
      nir_ieq(&e, nir_iand_imm(&e, id2, 3), nir_imm_int(&e, 1));
   nir_push_if(&e, lane_condition);
   nir_store_output(&e, nir_imm_vec4(&e, 1.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&e, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);
   nir_push_else(&e, NULL);
   nir_store_output(&e, nir_imm_vec4(&e, 0.0f, 1.0f, 0.0f, 1.0f),
                    nir_imm_int(&e, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR1);
   nir_pop_if(&e, NULL);
   nir_store_output(&e, nir_imm_vec4(&e, 0.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&e, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   struct lco_binary divergent_binary;
   const enum lco_status divergent_status =
      lco_compile_shader_nir(e.shader, &options, &divergent_binary);
   if (divergent_status != LCO_SUCCESS)
      fprintf(stderr, "per-lane branch status %d stage %d: %s\n",
              (int)divergent_status, (int)divergent_binary.completed_stage,
              divergent_binary.error);
   expect(divergent_status == LCO_SUCCESS,
          "compile per-lane structured branch conditions");
   lco_binary_finish(&divergent_binary);
   ralloc_free(e.shader);

   /* The split is expressed in the per-instruction selector, not in mask
    * writes: each arm's export runs under its own non-zero selector (the then
    * and else masks) and the export after the merge runs under p0 again, i.e.
    * with the parent mask restored.  Four-mask emission is the only mask
    * emission, so the old "p124 = s_mov_b32" counting no longer describes the
    * code. */
   nir_builder f = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO non-uniform branch selector");
   nir_def *lane_id = nir_load_vertex_id(&f);
   nir_def *lane_test =
      nir_ieq(&f, nir_iand_imm(&f, lane_id, 3), nir_imm_int(&f, 1));
   nir_push_if(&f, lane_test);
   nir_store_output(&f, nir_imm_vec4(&f, 1.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&f, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);
   nir_push_else(&f, NULL);
   nir_store_output(&f, nir_imm_vec4(&f, 0.0f, 1.0f, 0.0f, 1.0f),
                    nir_imm_int(&f, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR1);
   nir_pop_if(&f, NULL);
   nir_store_output(&f, nir_imm_vec4(&f, 0.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&f, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);

   struct lco_program program = {0};
   char mask_error[160] = {0};
   expect(lco_select_program(f.shader, &options, &program, mask_error,
                             sizeof(mask_error)) == LCO_SUCCESS,
          "select the per-lane branch for the selector check");
   struct lco_mask_emit_stats mask_stats;
   const bool emitted =
      lco_mask_emit(&program, &mask_stats, mask_error, sizeof(mask_error));
   if (!emitted)
      fprintf(stderr, "mask emission status %d: %s\n", (int)program.failure,
              mask_error);
   expect(emitted, "emit the masks of the per-lane branch");

   /* Each export is a lane-writing SIO instruction, which carries no selector
    * of its own: it runs under the live mask register, so the region's mask has
    * to be installed into p0 before it.  The two arms therefore install two
    * different values - their own masks - and the block after the merge
    * installs the parent mask again. */
   struct lco_index installs[8];
   size_t install_count = 0;
   unsigned exports = 0;
   struct lco_index install = {0};
   bool installed = false;
   for (size_t b = 0; b < program.block_count; ++b) {
      const struct lco_block *block = program.blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->num_defs == 1 && instr->defs[0].kind == LCO_INDEX_FIXED &&
             instr->defs[0].reg_class == LCO_REG_LANE_MASK &&
             instr->defs[0].value == LCO_PREDICATE_BASE &&
             instr->num_srcs == 1) {
            install = instr->srcs[0];
            installed = true;
            continue;
         }
         if (instr->opcode != LCO_OPCODE_SIOWRROT_IMM_C4)
            continue;
         ++exports;
         expect(installed,
                "every arm installs its mask register before it exports");
         if (installed && install_count < 8)
            installs[install_count++] = install;
      }
   }
   expect(exports == 3, "the shader exports the two varyings and the position");
   unsigned distinct = 0;
   for (size_t i = 0; i < install_count; ++i) {
      bool seen = false;
      for (size_t k = 0; k < i; ++k)
         if (installs[k].kind == installs[i].kind &&
             installs[k].reg_class == installs[i].reg_class &&
             installs[k].value == installs[i].value)
            seen = true;
      distinct += !seen;
   }
   expect(install_count == 3 && distinct == 3,
          "each arm and the merge install a mask of their own");
   lco_program_finish(&program);
   ralloc_free(f.shader);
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
   expect(strstr(error, "use before definition") != NULL,
          "specific SSA validation error");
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
   expect(strstr(error, "use before definition") != NULL,
          "undefined read keeps its SSA diagnostic");
   lco_program_finish(&program);
}

/* The two-way uniform branch is the one place where a wrong czb/cb polarity
 * *silently* computes the sibling arm: the workgroup reaches a valid block and
 * stores a plausible constant, so no fault fires.  Counting branch opcodes
 * cannot catch that (test_control_flow_branch_contract above counts only), so
 * this asserts the relation that actually fixes the polarity:
 *
 *   when the THEN arm is laid out as the fall-through, the selector must issue
 *   a czb against the ELSE entry.  czb is taken when its condition is zero
 *   (guide/generated/instructions.tsv row 105, hardware_status=S5), so a FALSE
 *   condition branches into the else arm and a TRUE condition falls through
 *   into the then arm.  Issuing cb here would invert every uniform if/else.
 *
 * The else arm is made non-empty and non-foldable by giving both arms a shared
 * store of a different constant, so the layout cannot collapse the branch. */
void
test_uniform_branch_polarity_targets_else(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO uniform branch polarity");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.shared_size = 128;

   /* A workgroup-level (uniform) condition is the case that mis-lowered; the
    * local invocation id would make the branch divergent and take the lane-mask
    * path instead, which is a different code path entirely. */
   nir_def *wg3 = nir_load_workgroup_id(&b);
   nir_def *wg = nir_channel(&b, wg3, 0);
   nir_def *condition = nir_ieq(&b, wg, nir_imm_int(&b, 0));
   nir_def *offset = nir_imul_imm(&b, wg, 4);

   nir_push_if(&b, condition);
   nir_store_shared(&b, nir_imm_int(&b, 2), offset, .base = 0);
   nir_push_else(&b, NULL);
   nir_store_shared(&b, nir_imm_int(&b, 3), offset, .base = 0);
   nir_pop_if(&b, NULL);
   nir_store_shared(&b, nir_imm_int(&b, 4), offset, .base = 0);

   struct lco_program program = {0};
   char error[160] = {0};
   enum lco_status status =
      lco_select_program(b.shader, NULL, &program, error, sizeof(error));
   if (status != LCO_SUCCESS)
      fprintf(stderr, "uniform polarity status=%d error=%s\n", status, error);
   expect(status == LCO_SUCCESS,
          "select a compute shader with a uniform if/else around shared stores");

   /* Find the conditional branch and require that its target is the arm that
    * is NOT the fall-through, i.e. that a taken czb lands on the else block.
    * Walk every block and look at the terminator. */
   struct lco_instr *branch = NULL;
   unsigned header = 0;
   for (size_t bi = 0; bi < program.block_count; ++bi) {
      struct lco_block *block = program.blocks[bi];
      for (size_t ii = 0; ii < block->instruction_count; ++ii) {
         enum lco_opcode op = block->instructions[ii]->opcode;
         if (op == LCO_OPCODE_CZB || op == LCO_OPCODE_CB)
            if (branch == NULL) {
               branch = block->instructions[ii];
               header = (unsigned)bi;
            }
      }
   }
   expect(branch != NULL && branch->num_srcs == 2,
          "the uniform if/else lowers to one conditional branch with a target");
   if (branch != NULL && branch->num_srcs == 2) {
      expect(branch->opcode == LCO_OPCODE_CZB,
             "the then-arm is the fall-through, so the selector must be czb "
             "(taken when the condition is zero) and not cb");
      expect(branch->srcs[1].kind == LCO_INDEX_CONSTANT,
             "the conditional branch target is a constant block index");
      if (branch->srcs[1].kind == LCO_INDEX_CONSTANT) {
         const uint32_t target = branch->srcs[1].value;
         /* The fall-through block cannot be the target: a taken branch must
          * leave the fall-through path.  This is the relational property that
          * a polarity inversion violates. */
         expect(target != header + 1,
                "the conditional branch must not target its own fall-through "
                "block (that would make one arm unreachable)");
         expect(target < program.block_count,
                "the conditional branch target names a real block");
      }
   }
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_divergent_while_break_merge(void)
{
   /* C25.  The NIR merge is opt-in while it has no hardware rows, and the
    * shape used to need it: the loop plan refused a loop with a second
    * terminator, so both breaks became early exits that wanted the same exit
    * and preheader.  The loop plan now owns the loop's condition terminator
    * and only the break is an early exit, so the shape compiles either way.
    * validate_ir also makes the pass chain check the merged and the plain CFG
    * (terminators, phi sources matching predecessors). */
   const struct lco_compile_options options = { .validate_ir = true };

   nir_shader *merged = build_divergent_while_break_shader();
   struct lco_binary binary = {0};
   setenv("LOONGVK_ENABLE_DIVERGENT_WHILE_BREAK", "1", 1);
   enum lco_status merged_status =
      lco_compile_shader_nir(merged, &options, &binary);
   unsetenv("LOONGVK_ENABLE_DIVERGENT_WHILE_BREAK");
   if (merged_status != LCO_SUCCESS)
      fprintf(stderr, "merged compile status %d stage %d: %s\n",
              (int)merged_status, (int)binary.completed_stage, binary.error);
   expect(merged_status == LCO_SUCCESS,
          "the merged divergent while/break loop compiles");
   lco_binary_finish(&binary);
   ralloc_free(merged);

   nir_shader *plain = build_divergent_while_break_shader();
   struct lco_binary control = {0};
   enum lco_status control_status =
      lco_compile_shader_nir(plain, &options, &control);
   if (control_status != LCO_SUCCESS)
      fprintf(stderr, "plain compile status %d stage %d: %s\n",
              (int)control_status, (int)control.completed_stage, control.error);
   expect(control_status == LCO_SUCCESS,
          "the same loop compiles without the merge switch too (C25)");
   lco_binary_finish(&control);
   ralloc_free(plain);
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
   /* The merge switch is what makes this shader selectable at all; without
    * it the plan refuses the shape every time and the sweep would only see
    * that refusal. */
   setenv("LOONGVK_ENABLE_DIVERGENT_WHILE_BREAK", "1", 1);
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
   unsetenv("LOONGVK_ENABLE_DIVERGENT_WHILE_BREAK");
   expect(!saw_wrong_status,
          "every injected allocation failure surfaces as out of memory");
}

/* The convex allocator is opt-in, so nothing in the default suite proves it can
 * carry a real shader through the whole pipeline.  The divergent loop is the
 * fixture with a phi web, a loop-carried value and a divergent merge, which is
 * the shape the interval model is most likely to reject. */
void
test_convex_pipeline_compiles_divergent(void)
{
   setenv("LCO_RA_CONVEX", "1", 1);
   /* The selector only accepts this divergent shape behind its own switch. */
   setenv("LOONGVK_ENABLE_DIVERGENT_WHILE_BREAK", "1", 1);
   nir_shader *shader = build_divergent_while_break_shader();
   struct lco_binary binary = {0};
   const enum lco_status status =
      lco_compile_shader_nir(shader, NULL, &binary);
   unsetenv("LCO_RA_CONVEX");
   unsetenv("LOONGVK_ENABLE_DIVERGENT_WHILE_BREAK");
   if (status != LCO_SUCCESS)
      fprintf(stderr, "convex pipeline status %d stage %d: %s\n", (int)status,
              (int)binary.completed_stage, binary.error);
   expect(status == LCO_SUCCESS && binary.instruction_count > 0 &&
             binary.code_size == binary.instruction_count * 8,
          "the convex allocator compiles the divergent loop end to end");
   lco_binary_finish(&binary);
   ralloc_free(shader);
}
void
test_divergent_mirror_break_loop(void)
{
   const struct lco_compile_options options = { .validate_ir = true };
   nir_shader *shader = build_mirror_break_loop_shader();
   struct lco_binary binary = {0};
   enum lco_status status =
      lco_compile_shader_nir(shader, &options, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "mirror break compile status %d stage %d: %s\n",
              (int)status, (int)binary.completed_stage, binary.error);
   expect(status == LCO_SUCCESS,
          "the mirror else-break loop compiles");
   lco_binary_finish(&binary);
   ralloc_free(shader);
}

/* A5 ILP step: with LOONG_SINK_ALU a pure lane-ALU producer is sunk to just
 * before its first reader, shortening its live range.  Off by default. */
void
test_sink_pure_alu_shortens_range(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_VERTEX);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the ALU sink block");
   struct lco_builder builder = lco_builder_init(&program, block);
   struct lco_index v0 = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index v1 = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index v2 = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *i0 = lco_build_v_mul_f32(
      &builder, v0, lco_fixed(LCO_REG_VGPR, 1), lco_fixed(LCO_REG_VGPR, 2));
   struct lco_instr *i1 = lco_build_v_mul_f32(
      &builder, v1, lco_fixed(LCO_REG_VGPR, 3), lco_fixed(LCO_REG_VGPR, 4));
   struct lco_instr *i2 = lco_build_v_mul_f32(&builder, v2, v0, v1);
   expect(i0 && i1 && i2, "build the ALU sink fixture");
   char error[160];
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "validate the ALU sink fixture");

   expect(lco_schedule_program(&program) == LCO_SUCCESS,
          "schedule with the switch off");
   expect(block->instructions[0] == i0,
          "without the switch the ALU producer stays put");

   setenv("LOONG_SINK_ALU", "1", 1);
   expect(lco_schedule_program(&program) == LCO_SUCCESS,
          "schedule with the switch on");
   unsetenv("LOONG_SINK_ALU");
   expect(block->instructions[0] != i0,
          "A5: with the switch the producer sinks to its reader");

   lco_program_finish(&program);
}

/* The loop case of the same graph: block 0 branches to the header, the header
 * branches back to itself and falls through to the exit, so the header
 * dominates the exit but not the other way round, and a definition in the
 * header is on every path into the exit (the loop-carried read the linear
 * walks report as a use before definition). */

void
test_cfg_mask_depth(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *blocks[4];
   for (unsigned i = 0; i < 4; ++i) {
      blocks[i] = lco_program_create_block(&program);
      expect(blocks[i] != NULL, "create the mask-depth blocks");
   }
   const struct lco_index cond = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index zero = lco_temp(&program, LCO_REG_SGPR);
   struct lco_builder b = lco_builder_init(&program, blocks[0]);
   expect(lco_build_b(&b, lco_constant(1)), "enter the mask loop");
   b = lco_builder_init(&program, blocks[1]);
   expect(lco_build_s_cmp_ge_i32(&b, cond, zero, zero) &&
             lco_build_cb(&b, cond, lco_constant(3)),
          "loop header branches to the exit");
   b = lco_builder_init(&program, blocks[2]);
   expect(lco_build_b(&b, lco_constant(1)), "loop latch");
   b = lco_builder_init(&program, blocks[3]);
   expect(lco_build_exit(&b), "mask exit");
   struct lco_cfg cfg;
   expect(lco_cfg_build(&program, &cfg) && cfg.resolvable &&
             lco_cfg_compute_idom(&cfg) && lco_cfg_compute_postdom(&cfg) &&
             lco_cfg_compute_conditional_depth(&cfg) &&
             lco_cfg_compute_loop_depth(&cfg),
          "compute the mask-depth CFG");
   expect(lco_cfg_mask_depth(&cfg, 0) == 0 &&
             lco_cfg_mask_depth(&cfg, 1) == 1 &&
             lco_cfg_mask_depth(&cfg, 2) == 2 &&
             lco_cfg_mask_depth(&cfg, 3) == 0 &&
             lco_cfg_max_mask_depth(&cfg) == 2,
          "a conditional inside a loop adds both depths");
   lco_cfg_finish(&cfg);
   lco_program_finish(&program);
}
void
test_cfg_loop_depth(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *b0 = lco_program_create_block(&program);
   struct lco_block *b1 = lco_program_create_block(&program);
   struct lco_builder b = lco_builder_init(&program, b0);
   expect(lco_build_b(&b, lco_constant(1)), "enter the self loop");
   b = lco_builder_init(&program, b1);
   expect(lco_build_b(&b, lco_constant(1)), "self loop back edge");
   struct lco_cfg cfg;
   expect(lco_cfg_build(&program, &cfg) && cfg.resolvable &&
             lco_cfg_compute_idom(&cfg) && lco_cfg_compute_loop_depth(&cfg),
          "compute loop depth");
   expect(lco_cfg_loop_depth(&cfg, 0) == 0 &&
             lco_cfg_loop_depth(&cfg, 1) == 1,
          "the self-loop body has depth one");
   lco_cfg_finish(&cfg);
   lco_program_finish(&program);
}
void
test_cfg_conditional_depth(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *blocks[6];
   for (unsigned i = 0; i < 6; ++i) {
      blocks[i] = lco_program_create_block(&program);
      expect(blocks[i] != NULL, "create the depth blocks");
   }
   const struct lco_index cond = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index zero = lco_temp(&program, LCO_REG_SGPR);
   struct lco_builder b = lco_builder_init(&program, blocks[0]);
   expect(lco_build_s_cmp_ge_i32(&b, cond, zero, zero) &&
             lco_build_cb(&b, cond, lco_constant(4)),
          "outer branch");
   b = lco_builder_init(&program, blocks[1]);
   expect(lco_build_cb(&b, cond, lco_constant(3)), "inner branch");
   b = lco_builder_init(&program, blocks[2]);
   expect(lco_build_b(&b, lco_constant(5)), "outer then merge");
   b = lco_builder_init(&program, blocks[3]);
   expect(lco_build_b(&b, lco_constant(5)), "inner then merge");
   b = lco_builder_init(&program, blocks[4]);
   expect(lco_build_b(&b, lco_constant(5)), "inner else merge");
   b = lco_builder_init(&program, blocks[5]);
   expect(lco_build_exit(&b), "depth exit");
   struct lco_cfg cfg;
   expect(lco_cfg_build(&program, &cfg) && cfg.resolvable &&
             lco_cfg_compute_idom(&cfg) && lco_cfg_compute_postdom(&cfg) &&
             lco_cfg_compute_conditional_depth(&cfg),
          "compute the depth CFG");
   expect(lco_cfg_conditional_depth(&cfg, 0) == 0 &&
             lco_cfg_conditional_depth(&cfg, 1) == 1 &&
             lco_cfg_conditional_depth(&cfg, 2) == 2 &&
             lco_cfg_conditional_depth(&cfg, 3) == 2 &&
             lco_cfg_conditional_depth(&cfg, 4) == 1 &&
             lco_cfg_conditional_depth(&cfg, 5) == 0,
          "nested conditional arms add depth and merges do not");
   lco_cfg_finish(&cfg);
   lco_program_finish(&program);
}
void
test_cfg_block_kinds(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *blocks[5];
   for (unsigned i = 0; i < 5; ++i) {
      blocks[i] = lco_program_create_block(&program);
      expect(blocks[i] != NULL, "create the block-kind blocks");
   }
   const struct lco_index cond = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index zero = lco_temp(&program, LCO_REG_SGPR);
   struct lco_builder b = lco_builder_init(&program, blocks[0]);
   expect(lco_build_s_cmp_ge_i32(&b, cond, zero, zero) &&
             lco_build_cb(&b, cond, lco_constant(2)),
          "build the block-kind dispatch");
   b = lco_builder_init(&program, blocks[1]);
   expect(lco_build_b(&b, lco_constant(3)), "then reaches the merge");
   b = lco_builder_init(&program, blocks[2]);
   expect(lco_build_b(&b, lco_constant(3)), "else reaches the merge");
   b = lco_builder_init(&program, blocks[3]);
   expect(lco_build_b(&b, lco_constant(4)), "merge reaches the exit");
   b = lco_builder_init(&program, blocks[4]);
   expect(lco_build_exit(&b), "terminate the block-kind exit");
   struct lco_cfg cfg;
   expect(lco_cfg_build(&program, &cfg) && cfg.resolvable &&
             lco_cfg_compute_idom(&cfg),
          "build the block-kind CFG");
   expect(lco_cfg_block_kind(&cfg, 0) == LCO_BLOCK_ENTRY &&
             lco_cfg_block_kind(&cfg, 1) == LCO_BLOCK_OTHER &&
             lco_cfg_block_kind(&cfg, 2) == LCO_BLOCK_OTHER &&
             lco_cfg_block_kind(&cfg, 3) == LCO_BLOCK_MERGE &&
             lco_cfg_block_kind(&cfg, 4) == LCO_BLOCK_EXIT,
          "if/else merge and exit kinds are classified");
   lco_cfg_finish(&cfg);
   lco_program_finish(&program);

   /* A self-loop is both header and latch; the header classification wins. */
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *loop[2];
   loop[0] = lco_program_create_block(&program);
   loop[1] = lco_program_create_block(&program);
   b = lco_builder_init(&program, loop[0]);
   expect(lco_build_b(&b, lco_constant(1)), "enter the self loop");
   b = lco_builder_init(&program, loop[1]);
   expect(lco_build_b(&b, lco_constant(1)), "self loop back edge");
   expect(lco_cfg_build(&program, &cfg) && cfg.resolvable &&
             lco_cfg_compute_idom(&cfg),
          "build the self-loop CFG");
   expect(lco_cfg_block_kind(&cfg, 1) == LCO_BLOCK_LOOP_HEADER,
          "the self-loop block is a loop header");
   expect(lco_cfg_block_kind(&cfg, 0) == LCO_BLOCK_ENTRY,
          "the entry stays the entry");
   lco_cfg_finish(&cfg);
   lco_program_finish(&program);
}
void
test_control_flow_loop_dominance(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *blocks[3];
   for (unsigned i = 0; i < 3; ++i) {
      blocks[i] = lco_program_create_block(&program);
      expect(blocks[i] != NULL, "create the loop test blocks");
   }

   const struct lco_index cond = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index zero = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index carried = lco_temp(&program, LCO_REG_SGPR);

   struct lco_builder b = lco_builder_init(&program, blocks[0]);
   append_copy(&b, zero, lco_constant(0));
   expect(lco_build_b(&b, lco_constant(1)), "the preheader enters the header");

   b = lco_builder_init(&program, blocks[1]);
   append_copy(&b, carried, lco_constant(7));
   expect(lco_build_s_cmp_ge_i32(&b, cond, zero, zero) != NULL &&
             lco_build_cb(&b, cond, lco_constant(1)),
          "the header branches back to itself and falls through");

   b = lco_builder_init(&program, blocks[2]);
   expect(lco_build_exit(&b), "the exit terminates");

   struct lco_cfg cfg;
   expect(lco_cfg_build(&program, &cfg) && cfg.resolvable &&
             lco_cfg_compute_idom(&cfg),
          "build and dominate the loop");
   /* The entry has no immediate dominator, so self-dominance is the one case
    * the idom walk cannot answer on its own; every block dominates itself. */
   expect(lco_cfg_dominates(&cfg, 0, 0) && lco_cfg_dominates(&cfg, 0, 1) &&
             lco_cfg_dominates(&cfg, 0, 2) &&
             lco_cfg_dominates(&cfg, 1, 2) && lco_cfg_dominates(&cfg, 1, 1) &&
             lco_cfg_dominates(&cfg, 2, 2) &&
             !lco_cfg_dominates(&cfg, 2, 1) && !lco_cfg_dominates(&cfg, 2, 0),
          "the entry dominates itself and the header dominates the exit");
   expect(lco_program_temp_defined_on_entry_cfg(&cfg, &program,
                                               carried.value, 2),
          "a header definition is on every path into the exit");
   lco_cfg_finish(&cfg);
   lco_program_finish(&program);
}




/* The rewritten sink must still do the transformation, not merely terminate:
 * a pure ALU chain that feeds a value read after a later memory read moves
 * below that read, in dependency order.  The old recursive implementation did
 * the same but took 12 s at 500 chain elements and never returned at 1000. */
void
test_sink_alu_below_reads_moves_the_chain(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO sink chain");
   nir_def *address = nir_imm_int64(&b, 0x1000);
   nir_def *first = nir_load_global(&b, 1, 32, address, .align_mul = 4);
   nir_def *chain = first;
   nir_instr *first_alu = NULL;
   for (unsigned i = 0; i < 512; ++i) {
      chain = nir_iadd(&b, chain, nir_imm_int(&b, 1));
      if (!first_alu)
         first_alu = nir_def_instr(chain);
   }
   nir_def *second = nir_load_global(&b, 1, 32, address, .align_mul = 4);
   nir_instr *second_read = nir_def_instr(second);
   nir_def *use = nir_iadd(&b, chain, second);
   nir_store_output(&b, nir_vec4(&b, nir_i2f32(&b, use),
                                 nir_imm_float(&b, 0.0f),
                                 nir_imm_float(&b, 0.0f),
                                 nir_imm_float(&b, 0.0f)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_sink_alu_below_reads(b.shader, false);

   ptrdiff_t read_pos = -1, alu_pos = -1, use_pos = -1;
   ptrdiff_t pos = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr == second_read)
            read_pos = pos;
         if (instr == first_alu)
            alu_pos = pos;
         if (instr == nir_def_instr(use))
            use_pos = pos;
         ++pos;
      }
   }
   expect(read_pos >= 0 && alu_pos >= 0 && use_pos >= 0,
          "the sink fixture keeps all three anchors");
   expect(alu_pos > read_pos && use_pos > alu_pos,
          "the ALU chain moved below the read and stayed before its use");

   ralloc_free(b.shader);
}

/* The sink is skipped when the block's reads alone would fill the VGPR file:
 * a serial accumulator with 300 loads must keep its original order instead of
 * being trailed below every later load.  The small-block transformation is
 * covered by the preceding test; this one pins the pressure guard. */
void
test_sink_skips_read_heavy_block(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO sink read-heavy");
   nir_def *address = nir_imm_int64(&b, 0x1000);
   nir_def *acc = nir_imm_int(&b, 0);
   nir_instr *first_read = NULL;
   nir_instr *first_alu = NULL;
   for (unsigned i = 0; i < 300; ++i) {
      nir_def *value = nir_load_global(&b, 1, 32, address, .align_mul = 4);
      acc = nir_iadd(&b, acc, value);
      if (!first_read) {
         first_read = nir_def_instr(value);
         first_alu = nir_def_instr(acc);
      }
   }
   nir_store_output(&b, nir_vec4(&b, nir_i2f32(&b, acc),
                                 nir_imm_float(&b, 0.0f),
                                 nir_imm_float(&b, 0.0f),
                                 nir_imm_float(&b, 0.0f)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_sink_alu_below_reads(b.shader, false);

   /* The first add still consumes the first load directly: the block was left
    * in its original order (300 components > 256). */
   expect(nir_instr_next(first_read) == first_alu,
          "a read-heavy block keeps its original instruction order");

   ralloc_free(b.shader);
}

/* The selector implements VS/GS/FS/CS only.  TESS_CTRL and TESS_EVAL used to
 * pass the old enum-range gate and fail later with a message that did not name
 * the stage; the gate now rejects them (and every other stage) by name. */
void
test_unsupported_stage_is_rejected_by_name(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO unsupported stage");
   nir_store_output(&b, nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   b.shader->info.stage = MESA_SHADER_TESS_EVAL;

   struct lco_program program = {0};
   char error[160] = {0};
   const enum lco_status status =
      lco_select_program(b.shader, NULL, &program, error, sizeof(error));
   expect(status == LCO_ERROR_UNSUPPORTED &&
             strstr(error, "tessellation evaluation") != NULL,
          "a tessellation stage is refused with its stage name");

   b.shader->info.stage = MESA_SHADER_RAYGEN;
   memset(error, 0, sizeof(error));
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_ERROR_UNSUPPORTED &&
             strstr(error, "raygen") != NULL,
          "a ray-tracing stage is refused with its stage name");

   lco_program_finish(&program);
   ralloc_free(b.shader);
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

   struct lco_builder b = lco_builder_init(&program, blocks[0]);
   append_copy(&b, zero, lco_constant(0));
   append_copy(&b, carried, lco_constant(7));
   expect(lco_build_b(&b, lco_constant(1)), "the preheader enters the header");

   b = lco_builder_init(&program, blocks[1]);
   expect(lco_build_s_cmp_ge_i32(&b, cond, carried, zero) != NULL,
          "the header reads the preheader value");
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
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index src = instr->srcs[s];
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

/* M2: dominator-scoped structural value numbering, on a hand-built program.
 *
 * The pass has to fold an expression into the one the dominator computed,
 * keep the operand's register class (the rewrite copies the destination index
 * into the operand), leave a different expression alone, and produce a program
 * that still validates.  The CFG here is one block, so this pins the fold and
 * the key, not the dominator walk (the corpus measures that). */
void
test_value_numbering_folds_identical_expressions(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the value numbering block");

   const struct lco_index a = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index b = lco_fixed(LCO_REG_VGPR, 1);
   const struct lco_index first = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index second = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index third = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index other = lco_temp(&program, LCO_REG_VGPR);

   struct lco_instr *first_add = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   struct lco_instr *second_add = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   struct lco_instr *user = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   struct lco_instr *different = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   expect(first_add && second_add && user && different,
          "create the value numbering instructions");

   expect(lco_instr_set_def(first_add, 0, first) &&
             lco_instr_set_src(first_add, 0, a) &&
             lco_instr_set_src(first_add, 1, b),
          "build the first add");
   expect(lco_instr_set_def(second_add, 0, second) &&
             lco_instr_set_src(second_add, 0, a) &&
             lco_instr_set_src(second_add, 1, b),
          "build the identical add");
   expect(lco_instr_set_def(user, 0, third) &&
             lco_instr_set_src(user, 0, first) &&
             lco_instr_set_src(user, 1, second),
          "build the consumer of both adds");
   expect(lco_instr_set_def(different, 0, other) &&
             lco_instr_set_src(different, 0, b) &&
             lco_instr_set_src(different, 1, b),
          "build a different expression");

   expect(lco_block_add_instr(block, first_add) &&
             lco_block_add_instr(block, second_add) &&
             lco_block_add_instr(block, user) &&
             lco_block_add_instr(block, different),
          "append the value numbering instructions");

   expect(lco_vn_program(&program), "value numbering runs to completion");
   expect(user->srcs[0].value == first.value &&
             user->srcs[1].value == first.value,
          "the duplicate expression folds into the one the dominator computed");
   expect(user->srcs[0].reg_class == LCO_REG_VGPR &&
             user->srcs[1].reg_class == LCO_REG_VGPR,
          "the fold keeps the operand's register class");
   expect(different->srcs[0].value == b.value &&
             different->srcs[1].value == b.value,
          "a different expression is left alone");

   char error[160] = {0};
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "the numbered program still validates");
   lco_program_finish(&program);
}


/* M2 value numbering is scoped to the dominator tree, and the case that matters
 * most is the one where the answer must be "no": two sibling arms of a branch
 * compute the same expression, neither arm dominates the other, so neither may
 * reuse the other's result - only one of the two paths reaches each.  The
 * positive half is the expression the *entry* computed and both arms recompute:
 * that one must fold. */
/* Build a diamond: entry (optionally computing @entry_value) branches to two
 * arms, each computing a + b, and a merge block adds the two arm values. */
static bool
vn_build_diamond(struct lco_program *program, bool entry_computes,
                 struct lco_instr **entry_add_out,
                 struct lco_instr **merge_add_out)
{
   const struct lco_index a = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index b = lco_fixed(LCO_REG_VGPR, 1);
   const struct lco_index predicate = lco_fixed(LCO_REG_LANE_MASK, 0);
   const struct lco_index entry_value = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index arm_a = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index arm_b = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index merge_value = lco_temp(program, LCO_REG_VGPR);

   struct lco_block *entry = lco_program_create_block(program);
   struct lco_block *arm0 = lco_program_create_block(program);
   struct lco_block *arm1 = lco_program_create_block(program);
   struct lco_block *merge = lco_program_create_block(program);
   if (!entry || !arm0 || !arm1 || !merge)
      return false;

   if (entry_computes) {
      struct lco_instr *add = lco_instr_create(LCO_OPCODE_V_ADD_F32);
      if (!add || !lco_instr_set_def(add, 0, entry_value) ||
          !lco_instr_set_src(add, 0, a) || !lco_instr_set_src(add, 1, b) ||
          !lco_block_add_instr(entry, add))
         return false;
      *entry_add_out = add;
   }
   struct lco_instr *branch = lco_instr_create(LCO_OPCODE_CB);
   if (!branch || !lco_instr_set_src(branch, 0, predicate) ||
       !lco_instr_set_src(branch, 1, lco_constant(2)) ||
       !lco_block_add_instr(entry, branch))
      return false;

   const struct lco_index arms[2] = {arm_a, arm_b};
   struct lco_block *blocks[2] = {arm0, arm1};
   for (unsigned i = 0; i < 2; ++i) {
      struct lco_instr *add = lco_instr_create(LCO_OPCODE_V_ADD_F32);
      struct lco_instr *jump = lco_instr_create(LCO_OPCODE_B);
      if (!add || !jump || !lco_instr_set_def(add, 0, arms[i]) ||
          !lco_instr_set_src(add, 0, a) || !lco_instr_set_src(add, 1, b) ||
          !lco_instr_set_src(jump, 0, lco_constant(3)) ||
          !lco_block_add_instr(blocks[i], add) ||
          !lco_block_add_instr(blocks[i], jump))
         return false;
   }

   struct lco_instr *add = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   struct lco_instr *exit = lco_instr_create(LCO_OPCODE_EXIT);
   if (!add || !exit || !lco_instr_set_def(add, 0, merge_value) ||
       !lco_instr_set_src(add, 0, arm_a) || !lco_instr_set_src(add, 1, arm_b) ||
       !lco_block_add_instr(merge, add) || !lco_block_add_instr(merge, exit))
      return false;
   *merge_add_out = add;
   return true;
}

/* The entry computed a + b, so both arms recompute a value the dominator
 * already has: both fold into it. */
void
test_value_numbering_folds_into_the_dominator(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_instr *entry_add = NULL, *merge_add = NULL;
   expect(vn_build_diamond(&program, true, &entry_add, &merge_add),
          "build the diamond with an entry computation");
   const uint32_t entry_value = entry_add->defs[0].value;
   expect(lco_vn_program(&program), "value numbering runs on the diamond");
   expect(merge_add->srcs[0].value == entry_value &&
             merge_add->srcs[1].value == entry_value,
          "an expression the dominator computed folds into it in both arms");
   expect(merge_add->srcs[0].reg_class == LCO_REG_VGPR &&
             merge_add->srcs[1].reg_class == LCO_REG_VGPR,
          "the fold keeps the operand's register class");
   lco_program_finish(&program);
}

/* Nothing in the entry: the two arms compute the same expression in sibling
 * blocks, and neither may see the other's value. */
void
test_value_numbering_respects_dominance(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_instr *entry_add = NULL, *merge_add = NULL;
   expect(vn_build_diamond(&program, false, &entry_add, &merge_add),
          "build the diamond without an entry computation");
   const uint32_t arm_a = merge_add->srcs[0].value;
   const uint32_t arm_b = merge_add->srcs[1].value;
   expect(lco_vn_program(&program), "value numbering runs on the sibling arms");
   expect(merge_add->srcs[0].value == arm_a && merge_add->srcs[1].value == arm_b,
          "a sibling arm's expression is not reused (neither arm dominates the "
          "other)");
   lco_program_finish(&program);
}

/* A commutative opcode's operands are unordered: a + b and b + a are one
 * expression, while a - b and b - a are two.  The opcode table carries the flag
 * (lco_opcodes.py's _COMMUTATIVE list, checked against the opcode list at
 * generation time), so this is a property of the instruction set rather than a
 * mnemonic guess in the pass. */
void
test_value_numbering_folds_commutative_pairs(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the commutative block");

   const struct lco_index a = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index b = lco_fixed(LCO_REG_VGPR, 1);
   const struct lco_index sum = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index swapped_sum = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index difference = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index swapped_difference = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index user = lco_temp(&program, LCO_REG_VGPR);

   struct lco_instr *add = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   struct lco_instr *add_swapped = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   struct lco_instr *sub = lco_instr_create(LCO_OPCODE_V_SUB_F32);
   struct lco_instr *sub_swapped = lco_instr_create(LCO_OPCODE_V_SUB_F32);
   struct lco_instr *merge = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   expect(add && add_swapped && sub && sub_swapped && merge,
          "create the commutative instructions");

   expect(lco_instr_set_def(add, 0, sum) && lco_instr_set_src(add, 0, a) &&
             lco_instr_set_src(add, 1, b),
          "build a + b");
   expect(lco_instr_set_def(add_swapped, 0, swapped_sum) &&
             lco_instr_set_src(add_swapped, 0, b) &&
             lco_instr_set_src(add_swapped, 1, a),
          "build b + a");
   expect(lco_instr_set_def(sub, 0, difference) &&
             lco_instr_set_src(sub, 0, a) && lco_instr_set_src(sub, 1, b),
          "build a - b");
   expect(lco_instr_set_def(sub_swapped, 0, swapped_difference) &&
             lco_instr_set_src(sub_swapped, 0, b) &&
             lco_instr_set_src(sub_swapped, 1, a),
          "build b - a");
   expect(lco_instr_set_def(merge, 0, user) &&
             lco_instr_set_src(merge, 0, swapped_sum) &&
             lco_instr_set_src(merge, 1, swapped_difference),
          "build the consumer");

   expect(lco_block_add_instr(block, add) &&
             lco_block_add_instr(block, add_swapped) &&
             lco_block_add_instr(block, sub) &&
             lco_block_add_instr(block, sub_swapped) &&
             lco_block_add_instr(block, merge),
          "append the commutative instructions");

   expect(lco_vn_program(&program), "value numbering runs on the commutative pair");
   expect(merge->srcs[0].value == sum.value,
          "b + a folds into a + b");
   expect(merge->srcs[1].value == swapped_difference.value,
          "b - a does not fold into a - b");
   lco_program_finish(&program);
}

/* M3: the live ranges answer "how many vector definitions are live in this
 * block", which is the question a pass asks before it adds a live range.  The
 * hand-built block defines five values and reads all five at the end, so the
 * demand is five - and the value numbering pass refuses a fold there when the
 * budget says the block has no slack. */
void
test_live_ranges_block_demand(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the demand block");

   const struct lco_index a = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index b = lco_fixed(LCO_REG_VGPR, 1);
   struct lco_index values[5];
   for (unsigned i = 0; i < 5; ++i) {
      values[i] = lco_temp(&program, LCO_REG_VGPR);
      struct lco_instr *add = lco_instr_create(LCO_OPCODE_V_ADD_F32);
      expect(add && lco_instr_set_def(add, 0, values[i]) &&
                lco_instr_set_src(add, 0, a) && lco_instr_set_src(add, 1, b) &&
                lco_block_add_instr(block, add),
             "build a live value");
   }
   /* One reader keeps all five live to the end of the block. */
   struct lco_instr *merge = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   expect(merge && lco_instr_set_def(merge, 0, lco_temp(&program, LCO_REG_VGPR)) &&
             lco_instr_set_src(merge, 0, values[0]) &&
             lco_instr_set_src(merge, 1, values[4]) &&
             lco_block_add_instr(block, merge),
          "build the reader");

   struct lco_live_ranges ranges = {0};
   expect(lco_live_ranges_build(&program, &ranges),
          "build the live ranges for the demand");
   expect(ranges.resolvable, "the demand block has a resolvable CFG");
   expect(lco_live_ranges_block_demand(&ranges, 0) >= 5,
          "the block reports the five vector definitions it keeps live");
   expect(lco_live_ranges_block_demand(&ranges, 1) == 0,
          "a block that does not exist has no demand");

   /* With the budget below the demand, value numbering must not fold here.
    * The two adds are the same expression, so without the budget they would. */
   struct lco_instr *first = block->instructions[0];
   struct lco_instr *second = block->instructions[1];
   expect(setenv("LCO_VN_MAX_DEMAND", "1", 1) == 0, "set the demand budget");
   expect(setenv("LCO_VN_MAX_DISTANCE", "1000", 1) == 0, "set the distance budget");
   expect(lco_vn_program_with_liveness(&program, &ranges),
          "value numbering runs with a demand budget");
   unsetenv("LCO_VN_MAX_DEMAND");
   unsetenv("LCO_VN_MAX_DISTANCE");
   expect(second->defs[0].value != first->defs[0].value,
          "the second definition stays: the block had no demand slack");

   lco_live_ranges_finish(&ranges);
   lco_program_finish(&program);
}

/* M3: the live ranges are a program-owned cache, so the passes that need them
 * (value numbering today, the spill plan next) share one build per program
 * state.  The contract is the interesting part: a second call returns the same
 * facts, and invalidation really drops them, because a pass that forgets to
 * invalidate after rewriting the IR would read a stale answer - which is worse
 * than reading none. */
void
test_live_ranges_cache(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the cache block");
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *add = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   expect(add && lco_instr_set_def(add, 0, value) &&
             lco_instr_set_src(add, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(add, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_block_add_instr(block, add),
          "build the cache block body");

   const struct lco_live_ranges *first = lco_program_live_ranges(&program);
   expect(first != NULL, "the live ranges build on demand");
   expect(program.live_ranges == first, "the program owns the built ranges");
   expect(lco_program_live_ranges(&program) == first,
          "a second request reuses the cached ranges");
   expect(lco_live_ranges_block_demand(first, 0) >= 1,
          "the cached ranges answer the demand question");

   lco_program_invalidate_live_ranges(&program);
   expect(program.live_ranges == NULL, "invalidation drops the cache");
   expect(lco_program_live_ranges(&program) != NULL,
          "the facts can be rebuilt after invalidation");
   lco_program_finish(&program);
}

/* M4: phi coalescing.  The selector lowers a phi into one copy per predecessor
 * edge; when every edge copies the same value, the phi's temporary is an alias
 * for it.  The hand-built diamond below has exactly that shape: both arms copy
 * the same source into the same destination, and the merge reads the
 * destination.  After the pass the merge reads the source and the copies are
 * dead.  A loop header is the case the pass must refuse, and the second half
 * builds one. */
static bool
phi_build_alias_diamond(struct lco_program *program, struct lco_instr **merge_add,
                        struct lco_instr *copies[2])
{
   const struct lco_index predicate = lco_fixed(LCO_REG_LANE_MASK, 0);
   const struct lco_index source = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index other = lco_fixed(LCO_REG_VGPR, 1);
   const struct lco_index destination = lco_temp(program, LCO_REG_VGPR);
   const struct lco_index merged = lco_temp(program, LCO_REG_VGPR);

   struct lco_block *entry = lco_program_create_block(program);
   struct lco_block *arm0 = lco_program_create_block(program);
   struct lco_block *arm1 = lco_program_create_block(program);
   struct lco_block *join = lco_program_create_block(program);
   if (!entry || !arm0 || !arm1 || !join)
      return false;

   struct lco_instr *branch = lco_instr_create(LCO_OPCODE_CB);
   if (!branch || !lco_instr_set_src(branch, 0, predicate) ||
       !lco_instr_set_src(branch, 1, lco_constant(2)) ||
       !lco_block_add_instr(entry, branch))
      return false;

   struct lco_block *arms[2] = {arm0, arm1};
   for (unsigned i = 0; i < 2; ++i) {
      struct lco_instr *copy = lco_instr_create(LCO_OPCODE_P_COPY);
      struct lco_instr *jump = lco_instr_create(LCO_OPCODE_B);
      if (!copy || !jump || !lco_instr_set_def(copy, 0, destination) ||
          !lco_instr_set_src(copy, 0, source) ||
          !lco_instr_set_src(jump, 0, lco_constant(3)) ||
          !lco_block_add_instr(arms[i], copy) ||
          !lco_block_add_instr(arms[i], jump))
         return false;
      copy->is_phi_copy = true;
      copies[i] = copy;
   }

   struct lco_instr *add = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   struct lco_instr *exit = lco_instr_create(LCO_OPCODE_EXIT);
   if (!add || !exit || !lco_instr_set_def(add, 0, merged) ||
       !lco_instr_set_src(add, 0, destination) ||
       !lco_instr_set_src(add, 1, other) ||
       !lco_block_add_instr(join, add) || !lco_block_add_instr(join, exit))
      return false;
   *merge_add = add;
   return true;
}

void
test_phi_coalesce_folds_alias_phis(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_instr *merge_add = NULL, *copies[2] = {0};
   expect(phi_build_alias_diamond(&program, &merge_add, copies),
          "build the alias phi diamond");
   const uint32_t destination = copies[0]->defs[0].value;
   expect(merge_add->srcs[0].value == destination,
          "the merge reads the phi temporary before the pass");
   expect(lco_phi_coalesce_program(&program), "phi coalescing runs");
   expect(!(merge_add->srcs[0].kind == LCO_INDEX_TEMP &&
             merge_add->srcs[0].value == destination),
          "the merge no longer reads the phi temporary");
   expect(merge_add->srcs[0].kind == LCO_INDEX_FIXED &&
             merge_add->srcs[0].value == 0 &&
             merge_add->srcs[0].reg_class == LCO_REG_VGPR,
          "the merge reads the aliased source register");
   lco_program_finish(&program);
}

/* The rule that decides the fold is dominance, not shape: the source has to be
 * the same value on every edge.  Here the source temporary is defined inside
 * the first arm, so it does not dominate the second arm's copy and the pass
 * must leave the phi alone - folding would read an undefined register on the
 * path that never executed the definition. */
void
test_phi_coalesce_needs_a_dominating_source(void)
{
   const struct lco_index predicate = lco_fixed(LCO_REG_LANE_MASK, 0);
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   const struct lco_index destination = lco_temp(&program, LCO_REG_VGPR);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_block *arm0 = lco_program_create_block(&program);
   struct lco_block *arm1 = lco_program_create_block(&program);
   struct lco_block *join = lco_program_create_block(&program);
   expect(entry && arm0 && arm1 && join, "create the asymmetric diamond");

   struct lco_instr *branch = lco_instr_create(LCO_OPCODE_CB);
   expect(branch && lco_instr_set_src(branch, 0, predicate) &&
             lco_instr_set_src(branch, 1, lco_constant(2)) &&
             lco_block_add_instr(entry, branch),
          "branch to the two arms");

   /* The value both copies read is defined in arm0 only. */
   const struct lco_index arm_value = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *define = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   struct lco_instr *copy0 = lco_instr_create(LCO_OPCODE_P_COPY);
   struct lco_instr *jump0 = lco_instr_create(LCO_OPCODE_B);
   expect(define && copy0 && jump0 &&
             lco_instr_set_def(define, 0, arm_value) &&
             lco_instr_set_src(define, 0, lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_instr_set_src(define, 1, lco_fixed(LCO_REG_VGPR, 2)) &&
             lco_block_add_instr(arm0, define),
          "define the source inside the first arm");
   expect(lco_instr_set_def(copy0, 0, destination) &&
             lco_instr_set_src(copy0, 0, arm_value) &&
             lco_instr_set_src(jump0, 0, lco_constant(3)) &&
             lco_block_add_instr(arm0, copy0) && lco_block_add_instr(arm0, jump0),
          "copy in the first arm");
   copy0->is_phi_copy = true;

   struct lco_instr *copy1 = lco_instr_create(LCO_OPCODE_P_COPY);
   struct lco_instr *jump1 = lco_instr_create(LCO_OPCODE_B);
   expect(copy1 && jump1 && lco_instr_set_def(copy1, 0, destination) &&
             lco_instr_set_src(copy1, 0, arm_value) &&
             lco_instr_set_src(jump1, 0, lco_constant(3)) &&
             lco_block_add_instr(arm1, copy1) && lco_block_add_instr(arm1, jump1),
          "copy in the second arm");
   copy1->is_phi_copy = true;

   struct lco_instr *add = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   struct lco_instr *exit = lco_instr_create(LCO_OPCODE_EXIT);
   expect(add && exit &&
             lco_instr_set_def(add, 0, lco_temp(&program, LCO_REG_VGPR)) &&
             lco_instr_set_src(add, 0, destination) &&
             lco_instr_set_src(add, 1, lco_fixed(LCO_REG_VGPR, 3)) &&
             lco_block_add_instr(join, add) && lco_block_add_instr(join, exit),
          "read the phi in the join");

   expect(lco_phi_coalesce_program(&program), "phi coalescing runs");
   expect(add->srcs[0].kind == LCO_INDEX_TEMP &&
             add->srcs[0].value == destination.value,
          "a source that does not dominate every edge is not folded");
   lco_program_finish(&program);
}

/* M4: the phi and its lowering.  The selector builds a phi at a join with one
 * source per predecessor; lco_lower_phis_program() rewrites it into one copy on
 * each incoming edge and removes it, so nothing below the selector sees a phi.
 * The join here has two predecessors (blocks 1 and 2) and the phi selects a
 * different register on each. */
void
test_lower_phis_rewrites_a_join(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_block *left = lco_program_create_block(&program);
   struct lco_block *right = lco_program_create_block(&program);
   struct lco_block *join = lco_program_create_block(&program);
   expect(entry && left && right && join, "create the phi join blocks");

   struct lco_instr *branch = lco_instr_create(LCO_OPCODE_CB);
   expect(branch && lco_instr_set_src(branch, 0, lco_fixed(LCO_REG_LANE_MASK, 0)) &&
             lco_instr_set_src(branch, 1, lco_constant(2)) &&
             lco_block_add_instr(entry, branch),
          "branch to the two arms");

   struct lco_block *arms[2] = {left, right};
   for (unsigned i = 0; i < 2; ++i) {
      struct lco_instr *jump = lco_instr_create(LCO_OPCODE_B);
      expect(jump && lco_instr_set_src(jump, 0, lco_constant(3)) &&
                lco_block_add_instr(arms[i], jump),
             "jump from an arm to the join");
   }

   const struct lco_index phi_temp = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *phi = lco_instr_create(LCO_OPCODE_P_PHI);
   expect(phi && lco_instr_set_def(phi, 0, phi_temp) &&
             lco_instr_set_src(phi, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(phi, 1, lco_fixed(LCO_REG_VGPR, 1)),
          "build the phi with one source per predecessor");
   expect(lco_block_insert_instr_at(join, 0, phi), "place the phi at the join");

   const struct lco_index result = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *add = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   struct lco_instr *exit = lco_instr_create(LCO_OPCODE_EXIT);
   expect(add && exit && lco_instr_set_def(add, 0, result) &&
             lco_instr_set_src(add, 0, phi_temp) &&
             lco_instr_set_src(add, 1, lco_fixed(LCO_REG_VGPR, 2)) &&
             lco_block_add_instr(join, add) && lco_block_add_instr(join, exit),
          "read the phi at the join");

   expect(lco_lower_phis_program(&program), "lower the phi");
   expect(join->instruction_count == 2 &&
             join->instructions[0] == add && join->instructions[1] == exit,
          "the phi is gone from the join");
   for (unsigned i = 0; i < 2; ++i) {
      const struct lco_block *arm = arms[i];
      const struct lco_instr *copy = arm->instructions[arm->instruction_count - 2];
      expect(copy != NULL &&
                lco_opcode_infos[copy->opcode].is_value_copy &&
                copy->is_phi_copy && copy->defs[0].value == phi_temp.value &&
                copy->srcs[0].value == (uint32_t)i &&
                copy->srcs[0].kind == LCO_INDEX_FIXED,
             "each edge copies its own source into the phi temporary");
      expect(lco_opcode_infos[arm->instructions[arm->instruction_count - 1]->opcode]
                .is_terminator,
             "the copy sits before the arm's terminator");
   }
   lco_program_finish(&program);
}

/* x = phi(y), y = phi(x) on the same edge: both sources have to be read before
 * either destination is written, so the lowering goes through a scratch
 * temporary instead of copying directly. */
void
test_lower_phis_breaks_swaps(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_block *left = lco_program_create_block(&program);
   struct lco_block *right = lco_program_create_block(&program);
   struct lco_block *join = lco_program_create_block(&program);
   expect(entry && left && right && join, "create the swap blocks");

   struct lco_instr *branch = lco_instr_create(LCO_OPCODE_CB);
   expect(branch && lco_instr_set_src(branch, 0, lco_fixed(LCO_REG_LANE_MASK, 0)) &&
             lco_instr_set_src(branch, 1, lco_constant(2)) &&
             lco_block_add_instr(entry, branch),
          "branch to the swap arms");
   struct lco_block *arms[2] = {left, right};
   for (unsigned i = 0; i < 2; ++i) {
      struct lco_instr *jump = lco_instr_create(LCO_OPCODE_B);
      expect(jump && lco_instr_set_src(jump, 0, lco_constant(3)) &&
                lco_block_add_instr(arms[i], jump),
             "jump to the swap join");
   }

   const struct lco_index x = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index y = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *phi_x = lco_instr_create(LCO_OPCODE_P_PHI);
   struct lco_instr *phi_y = lco_instr_create(LCO_OPCODE_P_PHI);
   expect(phi_x && phi_y && lco_instr_set_def(phi_x, 0, x) &&
             lco_instr_set_src(phi_x, 0, y) && lco_instr_set_src(phi_x, 1, y) &&
             lco_instr_set_def(phi_y, 0, y) &&
             lco_instr_set_src(phi_y, 0, x) && lco_instr_set_src(phi_y, 1, x),
          "build the swapping phis");
   expect(lco_block_insert_instr_at(join, 0, phi_x) &&
             lco_block_insert_instr_at(join, 1, phi_y),
          "place the swapping phis");

   struct lco_instr *exit = lco_instr_create(LCO_OPCODE_EXIT);
   expect(exit && lco_block_add_instr(join, exit), "end the swap join");

   const size_t arm_before = left->instruction_count;
   expect(lco_lower_phis_program(&program), "lower the swapping phis");
   /* Two scratch reads and two destination copies per edge, all before the
    * terminator. */
   expect(left->instruction_count == arm_before + 4,
          "a swap costs the scratch chain on the edge");
   expect(join->instruction_count == 1 && join->instructions[0] == exit,
          "both phis are gone");
   lco_program_finish(&program);
}

/* The optimizer refuses to run on a program that still has a phi: a pass there
 * would read a source that belongs to a different edge.  This is the
 * fail-closed half of the phi contract, and it is what makes a missing lowering
 * loud instead of a wrong shader. */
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
   expect(lco_validate_dominance(&dominated, NULL, 0),
          "a definition in the entry dominates both arms");
   lco_program_finish(&dominated);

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
   expect(!lco_validate_dominance(&sibling, error, sizeof(error)),
          "a definition in a sibling arm does not reach the use");
   expect(strstr(error, "no dominating definition") != NULL,
          "the diagnostic names the missing definition");
   lco_program_finish(&sibling);
}

/* M4: a branch target is a block index until layout, and the optimizer's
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
   expect(lco_program_indices_are_valid(&program),
          "a target inside the table is accepted");

   expect(lco_instr_set_src(jump, 0, lco_constant(2)),
          "point the jump past the last block");
   expect(!lco_program_indices_are_valid(&program),
          "a target outside the table is refused");
   lco_program_finish(&program);
}

/* N14: v_select_b32(0xffffffff, 0, mask) whose only use is "data != 0" is the
 * mask.  The rule is about the use, so the negative case matters as much as the
 * positive one: a value that also feeds arithmetic keeps both instructions. */
void
test_lane_mask_round_trip_folds(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the round-trip block");
   const struct lco_index mask = lco_temp(&program, LCO_REG_LANE_MASK);
   const struct lco_index data = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index back = lco_temp(&program, LCO_REG_LANE_MASK);
   const struct lco_index sink = lco_temp(&program, LCO_REG_VGPR);

   struct lco_instr *materialize = lco_instr_create(LCO_OPCODE_V_SELECT_B32);
   expect(materialize && lco_instr_set_def(materialize, 0, data) &&
             lco_instr_set_src(materialize, 0, lco_constant(UINT32_MAX)) &&
             lco_instr_set_src(materialize, 1, lco_constant(0)) &&
             lco_instr_set_src(materialize, 2, mask) &&
             lco_block_add_instr(block, materialize),
          "materialise the mask as 0xffffffff/0");
   struct lco_instr *compare = lco_instr_create(LCO_OPCODE_V_CMP_LG_I32);
   expect(compare && lco_instr_set_def(compare, 0, back) &&
             lco_instr_set_src(compare, 0, data) &&
             lco_instr_set_src(compare, 1, lco_constant(0)) &&
             lco_block_add_instr(block, compare),
          "turn it back into a mask");
   struct lco_instr *use = lco_instr_create(LCO_OPCODE_S_AND_B32);
   expect(use && lco_instr_set_def(use, 0, sink) &&
             lco_instr_set_src(use, 0, back) &&
             lco_instr_set_src(use, 1, lco_constant(1)) &&
             lco_block_add_instr(block, use),
          "consume the round-tripped mask");

   expect(lco_fold_lane_mask_round_trip_program(&program),
          "the round-trip fold runs");
   expect(use->srcs[0].kind == LCO_INDEX_TEMP &&
             use->srcs[0].value == mask.value &&
             use->srcs[0].reg_class == LCO_REG_LANE_MASK,
          "the consumer reads the original mask");
   lco_program_finish(&program);

   /* The negative case: the materialised value also feeds a second consumer, so
    * the data form is doing real work and the fold must leave it alone. */
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create the shared round-trip block");
   const struct lco_index shared_mask = lco_temp(&program, LCO_REG_LANE_MASK);
   const struct lco_index shared_data = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index shared_back = lco_temp(&program, LCO_REG_LANE_MASK);
   materialize = lco_instr_create(LCO_OPCODE_V_SELECT_B32);
   expect(materialize && lco_instr_set_def(materialize, 0, shared_data) &&
             lco_instr_set_src(materialize, 0, lco_constant(UINT32_MAX)) &&
             lco_instr_set_src(materialize, 1, lco_constant(0)) &&
             lco_instr_set_src(materialize, 2, shared_mask) &&
             lco_block_add_instr(block, materialize),
          "materialise the shared value");
   compare = lco_instr_create(LCO_OPCODE_V_CMP_LG_I32);
   expect(compare && lco_instr_set_def(compare, 0, shared_back) &&
             lco_instr_set_src(compare, 0, shared_data) &&
             lco_instr_set_src(compare, 1, lco_constant(0)) &&
             lco_block_add_instr(block, compare),
          "compare it against zero");
   struct lco_instr *other = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   expect(other && lco_instr_set_def(other, 0, lco_temp(&program, LCO_REG_VGPR)) &&
             lco_instr_set_src(other, 0, shared_data) &&
             lco_instr_set_src(other, 1, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_block_add_instr(block, other),
          "use the value as data too");
   expect(lco_fold_lane_mask_round_trip_program(&program),
          "the fold runs on the shared value");
   expect(other->srcs[0].kind == LCO_INDEX_TEMP &&
             other->srcs[0].value == shared_data.value,
          "a value with another use keeps both instructions");
   lco_program_finish(&program);

   /* A value that feeds two round-trip comparisons folds as well: both results
    * are the mask, and the materialisation dies. */
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create the twice-tested block");
   const struct lco_index shared2 = lco_temp(&program, LCO_REG_LANE_MASK);
   const struct lco_index data2 = lco_temp(&program, LCO_REG_VGPR);
   materialize = lco_instr_create(LCO_OPCODE_V_SELECT_B32);
   expect(materialize && lco_instr_set_def(materialize, 0, data2) &&
             lco_instr_set_src(materialize, 0, lco_constant(UINT32_MAX)) &&
             lco_instr_set_src(materialize, 1, lco_constant(0)) &&
             lco_instr_set_src(materialize, 2, shared2) &&
             lco_block_add_instr(block, materialize),
          "materialise the twice-tested value");
   const struct lco_index back2 = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_instr *compare2 = lco_instr_create(LCO_OPCODE_V_CMP_LG_I32);
   expect(compare2 && lco_instr_set_def(compare2, 0, back2) &&
             lco_instr_set_src(compare2, 0, data2) &&
             lco_instr_set_src(compare2, 1, lco_constant(0)) &&
             lco_block_add_instr(block, compare2),
          "the first comparison of the shared value");
   const struct lco_index back3 = lco_temp(&program, LCO_REG_LANE_MASK);
   struct lco_instr *compare3 = lco_instr_create(LCO_OPCODE_V_CMP_LG_I32);
   expect(compare3 && lco_instr_set_def(compare3, 0, back3) &&
             lco_instr_set_src(compare3, 0, data2) &&
             lco_instr_set_src(compare3, 1, lco_constant(0)) &&
             lco_block_add_instr(block, compare3),
          "the second comparison of the shared value");
   struct lco_instr *consumer = lco_instr_create(LCO_OPCODE_S_AND_B32);
   expect(consumer &&
             lco_instr_set_def(consumer, 0, lco_temp(&program, LCO_REG_SGPR)) &&
             lco_instr_set_src(consumer, 0, back2) &&
             lco_instr_set_src(consumer, 1, lco_constant(1)) &&
             lco_block_add_instr(block, consumer),
          "consume the first comparison");
   expect(lco_fold_lane_mask_round_trip_program(&program),
          "the fold runs on the twice-tested value");
   expect(consumer->srcs[0].kind == LCO_INDEX_TEMP &&
             consumer->srcs[0].value == shared2.value,
          "a value shared by two comparisons folds for both");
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
   expect(check && lco_build_exit(&b), "build scalar wait");
   expect(lco_defer_checks(&program) && check->check_domain == 1,
          "the first placement narrows the scalar wait");
   struct lco_instr *emit = lco_instr_create(LCO_OPCODE_V_EMIT3);
   expect(emit && lco_instr_set_src(emit, 0, lco_fixed(LCO_REG_VGPR, 45)) &&
             lco_instr_set_src(emit, 1, lco_fixed(LCO_REG_SGPR, 0)) &&
             lco_instr_set_src(emit, 2, lco_constant(35)) &&
             lco_block_insert_instr_at(block, 1, emit),
          "introduce a stream producer before the previously narrowed check");
   expect(lco_defer_checks_repair(&program), "repair the changed producer set");
   struct lg200_instruction packed;
   char error[160];
   expect(lco_pack_instruction(check, &packed, error, sizeof(error)),
          "pack the repaired check");
   expect((packed.inst_lo & 15) == 15,
          "an unknown stream domain cannot retain the earlier scalar-only wait");
   lco_program_finish(&program);
}


void
test_wait_moves_down_to_the_reader(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the wait block");

   const struct lco_index loaded = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index filler = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index other = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index result = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *load = lco_instr_create(LCO_OPCODE_LOAD_V_BUFF_B32);
   expect(load && lco_instr_set_def(load, 0, loaded) &&
             lco_instr_set_src(load, 0, lco_fixed(LCO_REG_SGPR, 0)) &&
             lco_instr_set_src(load, 1, lco_constant(0)) &&
             lco_instr_set_src(load, 2, lco_constant(0)) &&
             lco_block_add_instr(block, load),
          "emit the load");
   struct lco_instr *check = lco_instr_create(LCO_OPCODE_CHECK);
   expect(check && lco_block_add_instr(block, check), "emit the check");
   struct lco_instr *move = lco_instr_create(LCO_OPCODE_V_MOV_IMM_B32);
   expect(move && lco_instr_set_def(move, 0, filler) &&
             lco_instr_set_src(move, 0, lco_constant(1)) &&
             lco_block_add_instr(block, move),
          "emit an instruction that does not read the load");
   struct lco_instr *unrelated = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   expect(unrelated && lco_instr_set_def(unrelated, 0, other) &&
             lco_instr_set_src(unrelated, 0, filler) &&
             lco_instr_set_src(unrelated, 1, filler) &&
             lco_block_add_instr(block, unrelated),
          "emit another independent instruction");
   struct lco_instr *reader = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   expect(reader && lco_instr_set_def(reader, 0, result) &&
             lco_instr_set_src(reader, 0, loaded) &&
             lco_instr_set_src(reader, 1, other) &&
             lco_block_add_instr(block, reader),
          "emit the reader");
   struct lco_instr *exit_instr = lco_instr_create(LCO_OPCODE_EXIT);
   expect(exit_instr && lco_block_add_instr(block, exit_instr),
          "emit the exit");

   expect(lco_defer_checks(&program), "defer the checks");
   size_t check_at = block->instruction_count;
   size_t reader_at = block->instruction_count;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      if (block->instructions[i]->opcode == LCO_OPCODE_CHECK)
         check_at = i;
      if (block->instructions[i] == reader)
         reader_at = i;
   }
   expect(check_at + 1 == reader_at,
          "the check sits immediately before the instruction that reads the load");
   lco_program_finish(&program);
}


/* M6: a wait covers one band at a time.  A producer of a *different* band
 * neither observes the pending value nor is observed by it, so the wait can
 * pass it and the band it covers joins the wait; a producer of the same band
 * stops the move, because waiting after it reorders the wait against it. */
void
test_wait_moves_past_a_different_band(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the cross-band block");

   const struct lco_index vector = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index scalar = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index filler = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index result = lco_temp(&program, LCO_REG_VGPR);
   /* Descriptors are temporaries in real code, not fixed registers: the
    * fixed-register rule exists for the vertex fetch, which reads s0-s3
    * directly. */
   const struct lco_index vector_descriptor = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index scalar_descriptor = lco_temp(&program, LCO_REG_SGPR);

   /* Descriptors are temporaries in real code, not fixed registers: the
    * fixed-register rule exists for the vertex fetch, which reads s0-s3
    * directly. */
   struct lco_instr *load = lco_instr_create(LCO_OPCODE_LOAD_V_FLAT_B32);
   expect(load && lco_instr_set_def(load, 0, vector) &&
             lco_instr_set_src(load, 0, vector_descriptor) &&
             lco_block_add_instr(block, load),
          "emit the vector load");
   struct lco_instr *check = lco_instr_create(LCO_OPCODE_CHECK);
   expect(check && lco_block_add_instr(block, check), "emit the check");
   /* A scalar load is a producer of the scalar band. */
   struct lco_instr *scalar_load = lco_instr_create(LCO_OPCODE_LOAD_S_FLAT_W4);
   expect(scalar_load && lco_instr_set_def(scalar_load, 0, scalar) &&
             lco_instr_set_src(scalar_load, 0, scalar_descriptor) &&
             lco_block_add_instr(block, scalar_load),
          "emit a scalar load of the other band");
   struct lco_instr *reader = lco_instr_create(LCO_OPCODE_V_MOV_B32);
   expect(reader && lco_instr_set_def(reader, 0, result) &&
             lco_instr_set_src(reader, 0, vector) &&
             lco_block_add_instr(block, reader),
          "emit the reader of the vector load");
   struct lco_instr *move = lco_instr_create(LCO_OPCODE_V_MOV_IMM_B32);
   expect(move && lco_instr_set_def(move, 0, filler) &&
             lco_instr_set_src(move, 0, lco_constant(1)) &&
             lco_block_add_instr(block, move),
          "keep the sink alive");
   struct lco_instr *exit_instr = lco_instr_create(LCO_OPCODE_EXIT);
   expect(exit_instr && lco_block_add_instr(block, exit_instr), "exit");

   expect(lco_defer_checks(&program), "defer the checks");
   size_t check_at = block->instruction_count;
   for (size_t i = 0; i < block->instruction_count; ++i)
      if (block->instructions[i]->opcode == LCO_OPCODE_CHECK)
         check_at = i;
   expect(check_at > 1 &&
             block->instructions[check_at - 1] == scalar_load,
          "the vector wait moves past the scalar producer, to the reader");
   lco_program_finish(&program);
}


/* M6 litmus: a store's wait must not disappear just because the next
 * instruction reads no value the store produced.  The load that follows reads
 * memory, and the hardware orders a later access against a posted store only
 * after the store's wait has drained.  This is the compile-time half of the
 * memory-ordering argument: what the code must still contain, not what the
 * hardware will do with it. */
void
test_memory_ordering_keeps_the_store_wait(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the ordering block");

   const struct lco_index store_value = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index descriptor = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index loaded = lco_temp(&program, LCO_REG_VGPR);

   struct lco_instr *store = lco_instr_create(LCO_OPCODE_STORE_V_BUFF_B32);
   expect(store && lco_instr_set_src(store, 0, store_value) &&
             lco_instr_set_src(store, 1, descriptor) &&
             lco_instr_set_src(store, 2, lco_constant(0)) &&
             lco_block_add_instr(block, store),
          "emit the store");
   struct lco_instr *check = lco_instr_create(LCO_OPCODE_CHECK);
   expect(check && lco_block_add_instr(block, check), "wait for the store");
   struct lco_instr *load = lco_instr_create(LCO_OPCODE_LOAD_V_BUFF_B32);
   expect(load && lco_instr_set_def(load, 0, loaded) &&
             lco_instr_set_src(load, 0, descriptor) &&
             lco_instr_set_src(load, 1, lco_constant(0)) &&
             lco_block_add_instr(block, load),
          "emit the load that follows it");
   /* A second wait after the load: the drop pass removes a wait when a later
    * one covers it, and it must not treat the load's own wait as covering
    * the store - that would let the load run before the store drained. */
   struct lco_instr *second = lco_instr_create(LCO_OPCODE_CHECK);
   expect(second && lco_block_add_instr(block, second),
          "wait for the load too");
   struct lco_instr *exit_instr = lco_instr_create(LCO_OPCODE_EXIT);
   expect(exit_instr && lco_block_add_instr(block, exit_instr), "exit");

   expect(lco_defer_checks(&program), "the placement pass accepts the program");
   bool wait_between = false;
   for (size_t i = 1; i < block->instruction_count; ++i)
      if (block->instructions[i] == load &&
          block->instructions[i - 1]->opcode == LCO_OPCODE_CHECK)
         wait_between = true;
   expect(wait_between,
          "a wait still separates the store from the load that follows it");
   expect(block->instructions[0] == store,
          "the store stays where it was");
   lco_program_finish(&program);
}


/* M6: the descriptor fetches all read the driver-built resource root, which no
 * shader store can write, so two of them are one value.  The fetch defines four
 * registers at once, which is why this fold is its own pass and not a value
 * numbering rule.  A load whose address is computed reads user memory and stays
 * alone - a store may well have hit the same bytes. */
void
test_resource_root_loads_fold(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the root-cse block");

   const struct lco_index root_lo = lco_fixed(LCO_REG_SGPR, 6);
   const struct lco_index root_hi = lco_fixed(LCO_REG_SGPR, 7);

   /* Two identical four-word fetches from the resource root. */
   const struct lco_index first[4] = {
      lco_temp(&program, LCO_REG_SGPR), lco_temp(&program, LCO_REG_SGPR),
      lco_temp(&program, LCO_REG_SGPR), lco_temp(&program, LCO_REG_SGPR),
   };
   struct lco_instr *load = lco_instr_create(LCO_OPCODE_LOAD_S_FLAT_W4);
   expect(load && lco_instr_set_def(load, 0, first[0]) &&
             lco_instr_set_def(load, 1, first[1]) &&
             lco_instr_set_def(load, 2, first[2]) &&
             lco_instr_set_def(load, 3, first[3]) &&
             lco_instr_set_src(load, 0, root_lo) &&
             lco_instr_set_src(load, 1, root_hi) &&
             lco_instr_set_src(load, 2, lco_constant(0)) &&
             lco_block_add_instr(block, load),
          "emit the first root fetch");

   const struct lco_index second[4] = {
      lco_temp(&program, LCO_REG_SGPR), lco_temp(&program, LCO_REG_SGPR),
      lco_temp(&program, LCO_REG_SGPR), lco_temp(&program, LCO_REG_SGPR),
   };
   struct lco_instr *reload = lco_instr_create(LCO_OPCODE_LOAD_S_FLAT_W4);
   expect(reload && lco_instr_set_def(reload, 0, second[0]) &&
             lco_instr_set_def(reload, 1, second[1]) &&
             lco_instr_set_def(reload, 2, second[2]) &&
             lco_instr_set_def(reload, 3, second[3]) &&
             lco_instr_set_src(reload, 0, root_lo) &&
             lco_instr_set_src(reload, 1, root_hi) &&
             lco_instr_set_src(reload, 2, lco_constant(0)) &&
             lco_block_add_instr(block, reload),
          "fetch the same root words again");

   const struct lco_index consumer = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *read = lco_instr_create(LCO_OPCODE_V_MOV_B32);
   expect(read && lco_instr_set_def(read, 0, consumer) &&
             lco_instr_set_src(read, 0, second[2]) &&
             lco_block_add_instr(block, read),
          "consume a word of the second fetch");
   struct lco_instr *exit_instr = lco_instr_create(LCO_OPCODE_EXIT);
   expect(exit_instr && lco_block_add_instr(block, exit_instr), "exit");

   expect(lco_cse_pure_loads(&program), "fold the root fetches");
   expect(read->srcs[0].kind == LCO_INDEX_TEMP &&
             read->srcs[0].value == first[2].value,
          "the second fetch reads the words the first one already loaded");
   lco_program_finish(&program);
}


/* M2/M6: value numbering must not make two loads the same value when a store
 * sits between them.  The pass folds expressions by structure, so a memory op
 * that slipped through the candidate filter would fold a load across a write
 * to the same address - the same class of mistake the load-reuse pass had. */
void
test_vn_does_not_fold_a_load_across_a_store(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the block");
   struct lco_builder b = lco_builder_init(&program, block);

   const struct lco_index address = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index first = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index second = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index consumer = lco_temp(&program, LCO_REG_VGPR);

   expect(lco_build_load_sm_b32(&b, first, address) != NULL &&
             lco_build_store_sm_b32(&b, value, address) != NULL &&
             lco_build_load_sm_b32(&b, second, address) != NULL &&
             lco_build_v_mov_b32(&b, consumer, second) != NULL &&
             lco_build_exit(&b) != NULL,
          "emit the loads around a store");
   struct lco_instr *use = block->instructions[block->instruction_count - 2];

   expect(lco_vn_program(&program), "value numbering runs");
   expect(use->srcs[0].kind == LCO_INDEX_TEMP &&
             use->srcs[0].value == second.value,
          "the second load is not folded into the one before the store");
   expect(block->instruction_count == 5, "nothing was removed");
   lco_program_finish(&program);
}

/* M6: a texture fetch is a read with a side effect - the implicit LOD comes
 * from the derivatives of the coordinates - so the load-reuse pass leaves that
 * space alone: two fetches with identical operands are two fetches. */
void
test_cse_does_not_fold_a_texture_fetch(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the block");
   struct lco_builder b = lco_builder_init(&program, block);
   const struct lco_index coords = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index sampler = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index image = lco_temp(&program, LCO_REG_SGPR);
   const struct lco_index first[4] = {
      lco_temp(&program, LCO_REG_VGPR), lco_temp(&program, LCO_REG_VGPR),
      lco_temp(&program, LCO_REG_VGPR), lco_temp(&program, LCO_REG_VGPR),
   };
   const struct lco_index second[4] = {
      lco_temp(&program, LCO_REG_VGPR), lco_temp(&program, LCO_REG_VGPR),
      lco_temp(&program, LCO_REG_VGPR), lco_temp(&program, LCO_REG_VGPR),
   };
   const struct lco_index consumer = lco_temp(&program, LCO_REG_VGPR);

   expect(lco_build_samp(&b, first[0], first[1], first[2], first[3], coords,
                         coords, coords, sampler, image) != NULL &&
             lco_build_samp(&b, second[0], second[1], second[2], second[3],
                            coords, coords, coords, sampler, image) != NULL &&
             lco_build_v_mov_b32(&b, consumer, second[0]) != NULL &&
             lco_build_exit(&b) != NULL,
          "emit the same fetch twice");
   struct lco_instr *use = block->instructions[block->instruction_count - 2];
   expect(lco_cse_pure_loads(&program), "run the reuse pass");
   expect(use->srcs[0].kind == LCO_INDEX_TEMP &&
             use->srcs[0].value == second[0].value,
          "the second fetch stays: folding it would drop its gradient work");
   expect(block->instruction_count == 4, "nothing was removed");
   lco_program_finish(&program);
}

/* M6: the write generation is one counter, not one per space.  A shared load
 * therefore does not fold across a buffer store either, even though a buffer
 * store cannot change shared memory: measured on nested_masks, letting loads
 * reach across a write of another space grew the shader 504 -> 568 bytes (and
 * 504 -> 648 with free folds only), because the value that reach keeps alive
 * costs the allocator more than the second fetch costs.  The space a write
 * lands in is still modelled - the hazard and wait passes ask for it - but the
 * reuse pass stays conservative. */
void
test_cse_does_not_fold_across_a_store(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the block");
   struct lco_builder b = lco_builder_init(&program, block);
   const struct lco_index address = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index first = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index second = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index consumer = lco_temp(&program, LCO_REG_VGPR);

   expect(lco_build_load_sm_b32(&b, first, address) != NULL &&
             lco_build_store_v_buff_b32(&b, value, address,
                                        lco_fixed(LCO_REG_SGPR, 0),
                                        lco_constant(0)) != NULL &&
             lco_build_load_sm_b32(&b, second, address) != NULL &&
             lco_build_v_mov_b32(&b, consumer, second) != NULL &&
             lco_build_exit(&b) != NULL,
          "emit the shared loads around a buffer store");
   struct lco_instr *use = block->instructions[block->instruction_count - 2];
   expect(lco_cse_pure_loads(&program), "run the reuse pass");
   expect(use->srcs[0].kind == LCO_INDEX_TEMP &&
             use->srcs[0].value == second.value,
          "a store of any space invalidates the load");
   lco_program_finish(&program);
}

/* GS record plan: the descriptors name the record planes and the channels are
 * a free choice, so the plan has to keep the two apart.  These are the two
 * formulas the emitter relies on, plus the window the plan reports to the
 * host: position component c of emitted vertex e is 32 + 4*e + c, varying
 * (a, c) of vertex e is 64 + 4*(a + varying_count*e) + c, and no two channels
 * of one emitted vertex collide. */
void
test_gs_plan_record_shape(void)
{

   /* The special-output chunk: a layered one-varying record reports
    * position_size 2, stride 4, total 129 and attribute_count 1 on hardware
    * for declared 24, 28 and 50 alike (LOONGVK_TRACE_GSFWD on
    * dEQP-VK.geometry.layered.*), and the derived window has to reproduce
    * those four numbers before the plan may own a layer-writing stage. */
   struct lco_gs_host_window layered;
   lco_gs_plan_host_window(1, 24, 1, true, &layered);
   expect(layered.position_size == 2 && layered.stride == 4 &&
             layered.total_size == 129 && layered.attribute_count == 1,
          "the layered one-varying window keeps the measured host numbers");
   lco_gs_plan_host_window(1, 50, 1, true, &layered);
   expect(layered.position_size == 2 && layered.stride == 4 &&
             layered.total_size == 129 && layered.attribute_count == 1,
          "the layered window does not follow the declared count");
   /* Without the chunk and past eight declared vertices the record is the
    * closed dynamic window: cut 32 + 4*(1 + 1)*24 = 224 channels, stride 7,
    * position slots/8 = 3, and the ring-sized commit count
    * floor(4096/224)*7 + 1 = 127.  Declaring 24 vertices out of a 97-channel
    * compact record is what the plan used to do and it disagreed with the
    * window the setup gave the same stage. */
   struct lco_gs_host_window plain;
   lco_gs_plan_host_window(1, 24, 1, false, &plain);
   expect(plain.window == 224 && plain.position_size == 3 && plain.stride == 7 &&
             plain.total_size == 127 && plain.attribute_count == 1,
          "a declared-24 record is the closed dynamic window");
   /* Below nine declared vertices the compact record keeps its own numbers, and
    * a two-attribute record keeps its captured 3 only without a special chunk;
    * with one it returns to 2 + special + attributes. */
   lco_gs_plan_host_window(1, 8, 1, false, &plain);
   expect(plain.window == 96 && plain.position_size == 1 && plain.stride == 3 &&
             plain.total_size == 97 && plain.attribute_count == 1,
          "a declared-8 record is the compact record");
   lco_gs_plan_host_window(2, 8, 1, false, &plain);
   expect(plain.stride == 3 && plain.attribute_count == 3 &&
             plain.total_size == 97,
          "the reviewed two-attribute record keeps stride 3");
   lco_gs_plan_host_window(2, 8, 1, true, &layered);
   expect(layered.stride == 5 && layered.attribute_count == 2,
          "a two-attribute record with a special chunk uses the general form");

   struct lco_gs_plan plan;
   lco_gs_plan_init(&plan, 1, 3, 4, false, 4, 0);
   /* The closed producer's own numbers for this shape: declared 4, one
    * varying -> position_size 1, stride 3, total 97, and a 96-channel ring.
    * The plan and the host have to agree on all of them. */
   expect(plan.channels == 96,
          "the window is the host's channum, not the sum of the writes");
   expect(plan.position_size == 1 && plan.output_stride == 3 &&
             plan.attribute_count == 1 && plan.total_size == 97,
          "the host numbers are the captured record's");

   expect(lco_gs_plan_position_descriptor(&plan, 0, 0) == 32 &&
             lco_gs_plan_position_descriptor(&plan, 2, 3) == 32 + 8 + 3,
          "position descriptors are 32 + 4*emit + component");
   expect(lco_gs_plan_varying_descriptor(&plan, 0, 0, 0) == 64 &&
             lco_gs_plan_varying_descriptor(&plan, 0, 1, 1) == 64 + 4 + 1,
          "a single varying walks the plane by emit, not by component");

   for (unsigned emit = 0; emit < 3; ++emit) {
      unsigned seen[64] = {0};
      for (unsigned c = 0; c < 4; ++c) {
         const unsigned ch = lco_gs_plan_position_channel(&plan, emit, c);
         expect(ch < ARRAY_SIZE(seen) && !seen[ch],
                "position channels of one vertex are distinct");
         seen[ch] = 1;
      }
      const unsigned vch = lco_gs_plan_varying_channel(&plan, 0, 0, emit);
      expect(vch < ARRAY_SIZE(seen) && !seen[vch],
             "the varying does not collide with its vertex's position");
   }
   expect(plan.varying_emit_stride == 4,
          "one attribute gives every emitted vertex one four-channel quad");
}

/* M2/M5: a two-attribute record.  The planes are the captured two-varying
 * template's (tmp/gs dumps of dEQP-VK.geometry.varying.vertex_0_geometry_out_2
 * with LOONG_GS_TRACE_EMIT: descriptors 64..71 at the first site, 80..87 at the
 * second, 96..103 at the third), which is the vertex-major sixteen-channel row,
 * not the attribute-major 4*(a + count*e) form: the latter puts attribute 1 of
 * vertex 1 on 76..79 while the hardware reads 80..83, and past the fourth emit
 * it aliases attribute 1 onto attribute 0 outright. */
/* The position block and the channel rule decide the varying plane's base, and
 * both are formulas, so they are pinned here: the channels stay four apart per
 * emitted vertex, the descriptor plane moves by the block, and the varying base
 * starts past the last block (five blocks' worth in the adjacent-pair form,
 * where every site shares one set of position channels). */
void
test_gs_plan_position_block_is_the_callers(void)
{
   struct lco_gs_plan wide = {0};
   lco_gs_plan_init(&wide, 1, 3, 4, false, 8, 0);
   expect(wide.position_block == 8, "the block width is the caller's decision");
   expect(!wide.adjacent, "three sites keep the per-vertex-quad form");
   expect(lco_gs_plan_position_channel(&wide, 0, 0) == wide.position_base,
          "the first vertex starts at the position base");
   expect(lco_gs_plan_position_channel(&wide, 1, 0) == wide.position_base + 4,
          "channels stay four apart whatever the block is");
   expect(lco_gs_plan_position_descriptor(&wide, 1, 0) ==
             wide.position_descriptor_base + 8,
          "the descriptor plane moves by the block");
   expect(wide.varying_base == wide.position_base + 8 * wide.emits,
          "the varying plane starts past every position block");
   expect(wide.distance_groups == 0,
          "a widened block without distances claims no distance groups");

   /* The same shape with one distance group: the payload is the second quad of
    * its vertex in both planes. */
   struct lco_gs_plan distances = {0};
   lco_gs_plan_init(&distances, 1, 3, 4, false, 8, 1);
   expect(distances.distance_groups == 1, "one group is one vec4 of payload");
   expect(lco_gs_plan_distance_channel(&distances, 2, 3) == 14,
          "distance payloads reuse an even descriptor channel");
   expect(lco_gs_plan_distance_descriptor(&distances, 2, 3) ==
             distances.position_descriptor_base + 8 * 2 + 4 + 3,
          "and its descriptor moves with the vertex's block");

   /* Six sites take the adjacent-pair rule: one shared set of position
    * channels, and the varying base clears five blocks. */
   struct lco_gs_plan adjacent = {0};
   lco_gs_plan_init(&adjacent, 1, 6, 6, false, 4, 0);
   expect(adjacent.adjacent, "past three sites the adjacent-pair rule applies");
   expect(lco_gs_plan_position_channel(&adjacent, 3, 1) == 2,
          "every site shares slot 2*component");
   expect(adjacent.varying_base == adjacent.position_base + 4 * 5,
          "the varying base clears the shared position slots");
}

/* A zero-varying record past the site count that per-vertex quads cover shares
 * one position quad across every site and lets the descriptor name the vertex -
 * the captured fourteen-site table does the same (13/9/10/11 for sites 2..12),
 * and the plan route only renders that family with this form. */
/* The site count is what bounds every per-site accessor: the tables that used
 * to describe a site were zero past it, and a caller asking for a later site
 * used to get that zero.  Round 303 replaced the zero with a cycle of channels
 * and took a GPU reset for it, so the bound is pinned here. */

/* The GK register a site emits through: 45, 38, 26, then 26 until the pair the
 * site count's remainder picks.  Pinned because it is derived now instead of
 * read off a seventeen-row table. */
/* A stage that writes more varying attributes than the emit ring can stage has
 * no recipe: the payload arrays are 4 + 4 * LCO_GS_MAX_VARYINGS indices, and a
 * seventeen-attribute record would write past them.  Pin the refusal so the
 * stack stays intact if someone widens the arrays later. */
void
test_gs_seventeen_varyings_is_refused(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options,
      "LCO seventeen-varying geometry record");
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
   for (unsigned attribute = 0; attribute < LCO_GS_MAX_VARYINGS + 1; ++attribute)
      nir_store_output(&b, nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f),
                       nir_imm_int(&b, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics.location = VARYING_SLOT_VAR0 + attribute);
   nir_emit_vertex(&b, 0);
   nir_end_primitive(&b, 0);

   struct lco_program program = {0};
   char error[160] = {0};
   const bool ok = lco_select_program(b.shader, NULL, &program, error,
                                     sizeof(error)) == LCO_SUCCESS;
   expect(!ok, "a seventeen-attribute geometry record is refused");
   expect(error[0] != 0, "and the refusal carries a message");
}
/* The dynamic route keeps its own copy of the attribute limit (it stages
 * through a different pair of local arrays), so pin that path as well: a
 * loop-carried stage with seventeen attributes must be refused before either
 * array is filled. */
void
test_gs_seventeen_varyings_is_refused_on_the_dynamic_route(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options,
      "LCO seventeen-varying dynamic geometry record");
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
                       .io_semantics.location = VARYING_SLOT_VAR0 + attribute);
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
void
test_gs_plan_shared_position_quad(void)
{
   struct lco_gs_plan shared = {0};
   lco_gs_plan_init(&shared, 0, 14, 14, true, 4, 0);
   expect(shared.shared_position,
          "a zero-varying record past eight sites shares one quad");
   expect(lco_gs_plan_position_channel(&shared, 0, 0) == 9 &&
             lco_gs_plan_position_channel(&shared, 13, 3) == 12,
          "every site writes the same four channels");
   expect(lco_gs_plan_position_descriptor(&shared, 13, 0) ==
             shared.position_descriptor_base + 4 * 13,
          "and the descriptor still names the vertex");

   struct lco_gs_plan per_vertex = {0};
   lco_gs_plan_init(&per_vertex, 0, 8, 8, false, 4, 0);
   expect(!per_vertex.shared_position,
          "eight sites keep the per-vertex quads");
   expect(lco_gs_plan_position_channel(&per_vertex, 3, 1) ==
             per_vertex.position_base + 4 * 3 + 1,
          "and they still move with the emit");
}
void
test_gs_plan_two_varying_record_shape(void)
{
   struct lco_gs_plan plan;
   lco_gs_plan_init(&plan, 2, 3, 3, false, 4, 0);
   /* The window grows with the first attribute only, and the host's numbers
    * are the ones programmed, so the plan has to produce them: 96-channel
    * window, stride 3, total 97, three attribute slots (the closed
    * two-attribute producer's own values). */
   expect(plan.channels == 96,
          "a two-attribute record keeps the one-attribute window");
   expect(plan.output_stride == 3 && plan.attribute_count == 3 &&
             plan.total_size == 97,
          "the host numbers are the closed two-attribute record's");
   expect(plan.varying_emit_stride == 16,
          "two attributes need the sixteen-channel row per emitted vertex");

   expect(lco_gs_plan_varying_descriptor(&plan, 0, 0, 0) == 64 &&
             lco_gs_plan_varying_descriptor(&plan, 1, 3, 0) == 71,
          "the first site's two attributes share one row");
   expect(lco_gs_plan_varying_descriptor(&plan, 0, 0, 1) == 80 &&
             lco_gs_plan_varying_descriptor(&plan, 1, 3, 1) == 87 &&
             lco_gs_plan_varying_descriptor(&plan, 1, 3, 2) == 103,
          "each emitted vertex moves the row by sixteen, not by four");

   /* The channel is free, the descriptor is the address: attribute a keeps one
    * channel for every site, and the site does not move it. */
   expect(lco_gs_plan_varying_channel(&plan, 0, 0, 0) ==
             lco_gs_plan_varying_channel(&plan, 0, 0, 2) &&
             lco_gs_plan_varying_channel(&plan, 1, 3, 1) ==
                lco_gs_plan_varying_channel(&plan, 0, 0, 0) + 14,
          "each varying component owns a distinct even descriptor channel");

   /* The window has to cover every channel the record writes. */
   expect(plan.channels > lco_gs_plan_varying_channel(&plan, 1, 3, 2),
          "the window covers the varying slots the sites write");

   expect(lco_gs_plan_shape(2, 3, 3, 3, false, false, 4),
          "two varyings, three sites, triangles in are inside the plan");
   /* The captured template's site/varying/input gates are gone: the record's
    * channels are a free choice, its descriptors are formulas, and the plan
    * owns the payload scratch and the descriptor arithmetic, so every compact
    * strip shape is the plan's.  What stays out is what the plan cannot
    * describe: a special-output chunk, a point-size side band, a record past
    * the compact ring (wide) and more attributes or sites than the plan's own
    * arrays carry. */
   expect(lco_gs_plan_shape(3, 3, 1, 3, false, false, 4),
          "a third attribute is the plan's too");
   expect(lco_gs_plan_shape(2, 4, 1, 4, false, false, 4),
          "a multi-varying record with four sites is the plan's");
   /* The site bound is the record's position plane (lco_gs_plan_site_capacity):
    * sixteen sites need more quads than an ordinary compact record has (32..63
    * is eight of them), so that shape is not the plan's - it keeps the
    * counter-keyed recipe.  Sixteen sites fit a special-chunk record's plane,
    * which is why the layered bound is sixteen. */
   expect(!lco_gs_plan_shape(1, 16, 1, 8, false, false, 4),
          "sixteen sites do not fit an ordinary compact record's position plane");
   expect(lco_gs_plan_shape(1, 16, 1, 8, false, false, 8) == false,
          "a distance-carrying block halves the sites the plane holds");
   expect(lco_gs_plan_shape(2, 8, 1, 8, false, false, 4),
          "a two-varying record with eight sites is the plan's");
   /* The input primitive is not a record-shape input: every site writes the
    * same channels and the descriptor's ordinal names the emitted vertex, so a
    * triangle input is the plan's at any attribute count the plan carries.  The
    * whole dEQP-VK.geometry.input family (28 cases, multi-vertex inputs)
    * renders with this gate. */
   expect(lco_gs_plan_shape(3, 3, 3, 3, false, false, 4),
          "a multi-vertex input is not a record-shape input");
   expect(lco_gs_plan_shape(5, 3, 1, 3, false, false, 4),
          "five attributes are the plan's: the varying row is "
          "ALIGN_POT(4*5,16) = 32 channels, and the probe tmp/gs/vk5 renders "
          "the closed driver's 167 on it");
   expect(lco_gs_plan_shape(1, 17, 1, 17, false, false, 4),
          "seventeen sites are the plan's: declared 17 is a wide record, whose "
          "position plane has one quad per slot (align(17, 8) = 24)");
   expect(lco_gs_plan_shape(1, 49, 1, 49, false, false, 4),
          "a wide record is the plan's while its slots cover the site count "
          "(align(49, 8) = 56)");
   expect(lco_gs_plan_shape(2, 9, 1, 9, false, false, 4),
          "multi-varying sites use the record's position-plane capacity");
   expect(
       lco_gs_plan_shape(2, 16, 1, 16, false, false, 4) &&
           !lco_gs_plan_shape(2, 17, 1, 16, false, false, 4),
       "the last position quad fits, but the next aliases the varying plane");
   /* A wide record is the plan's too: its numbers (window, stride, export,
    * position_size) are the record decision's, so the plan's channels cover it.
    * dEQP-VK.geometry.input is the witness - its nine-vertex stages are wide.
    */
   expect(lco_gs_plan_shape(1, 3, 1, 9, false, false, 4),
          "a wide record is the plan's");
   /* A layer side band is the plan's too: the chunk changes the record's
    * numbers (which come from the decision), not the plan's channel placement -
    * the layer write has its own slot and descriptor.  The per-layer replay and
    * its guard stay. */
   expect(lco_gs_plan_shape(2, 3, 3, 3, true, false, 4),
          "a layer side band is the plan's as well");
   /* Twenty-four sites need twenty-four position quads; the captured layered
    * record is the compact one, whose plane has sixteen (32..95 with the
    * varyings pushed to 96).  A six-layer four-vertex stage is therefore NOT
    * the plan's - it needs the runtime emit ordinal, not a per-site descriptor.
    */
   expect(!lco_gs_plan_shape(1, 24, 1, 24, true, false, 4),
          "a layered record is the plan's up to its sixteen position quads");
   expect(lco_gs_plan_shape(1, 16, 1, 24, true, false, 4),
          "sixteen sites still fit the layered record's plane");
}

/* M6/GS: a fixed register names a physical location, not a value.  Two buffer
 * fetches that read the same fixed address pair are the same words only while
 * nothing has redefined the registers holding that pair.  The geometry stage
 * does exactly this: fetch four channels, load the address pair again for the
 * next plane, fetch again.  Folding the second fetch onto the first fed the
 * second SIO1 plane the first buffer's bytes, and every geometry shader whose
 * record is built that way rendered nothing (tmp/gs/tri-c0, gl-vary2,
 * gl-gs-novar).  The generation counter only tracked memory writes, so the
 * redefinition went unnoticed. */
void
test_cse_does_not_fold_across_a_fixed_definition(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_GEOMETRY);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the block");

   const struct lco_index handle = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index pair = lco_temp(&program, LCO_REG_SGPR);

   const struct lco_index first[4] = {
      lco_temp(&program, LCO_REG_VGPR), lco_temp(&program, LCO_REG_VGPR),
      lco_temp(&program, LCO_REG_VGPR), lco_temp(&program, LCO_REG_VGPR),
   };
   struct lco_instr *fetch = lco_instr_create(LCO_OPCODE_LOAD_V_BUFF_FMTDESC_C4);
   expect(fetch && lco_instr_set_def(fetch, 0, first[0]) &&
             lco_instr_set_def(fetch, 1, first[1]) &&
             lco_instr_set_def(fetch, 2, first[2]) &&
             lco_instr_set_def(fetch, 3, first[3]) &&
             lco_instr_set_src(fetch, 0, handle) &&
             lco_instr_set_src(fetch, 1, pair) &&
             lco_instr_set_src(fetch, 2, lco_constant(0)) &&
             lco_block_add_instr(block, fetch),
          "emit the first buffer fetch");

   /* The address pair is rebuilt into the same fixed registers, exactly the
    * shape the vertex stage's descriptor chain has. */
   struct lco_instr *reload_pair =
      lco_instr_create(LCO_OPCODE_LOAD_S_FLAT_W4);
   expect(reload_pair &&
             lco_instr_set_def(reload_pair, 0, lco_fixed(LCO_REG_SGPR, 0)) &&
             lco_instr_set_def(reload_pair, 1, lco_fixed(LCO_REG_SGPR, 1)) &&
             lco_instr_set_def(reload_pair, 2, lco_fixed(LCO_REG_SGPR, 2)) &&
             lco_instr_set_def(reload_pair, 3, lco_fixed(LCO_REG_SGPR, 3)) &&
             lco_instr_set_src(reload_pair, 0, lco_fixed(LCO_REG_SGPR, 8)) &&
             lco_instr_set_src(reload_pair, 1, lco_fixed(LCO_REG_SGPR, 9)) &&
             lco_instr_set_src(reload_pair, 2, lco_constant(0x10)) &&
             lco_block_add_instr(block, reload_pair),
          "redefine the address pair");

   const struct lco_index second[4] = {
      lco_temp(&program, LCO_REG_VGPR), lco_temp(&program, LCO_REG_VGPR),
      lco_temp(&program, LCO_REG_VGPR), lco_temp(&program, LCO_REG_VGPR),
   };
   struct lco_instr *refetch =
      lco_instr_create(LCO_OPCODE_LOAD_V_BUFF_FMTDESC_C4);
   expect(refetch && lco_instr_set_def(refetch, 0, second[0]) &&
             lco_instr_set_def(refetch, 1, second[1]) &&
             lco_instr_set_def(refetch, 2, second[2]) &&
             lco_instr_set_def(refetch, 3, second[3]) &&
             lco_instr_set_src(refetch, 0, handle) &&
             lco_instr_set_src(refetch, 1, pair) &&
             lco_instr_set_src(refetch, 2, lco_constant(0)) &&
             lco_block_add_instr(block, refetch),
          "fetch the same words through the rebuilt pair");

   const struct lco_index consumer = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *read = lco_instr_create(LCO_OPCODE_V_MOV_B32);
   expect(read && lco_instr_set_def(read, 0, consumer) &&
             lco_instr_set_src(read, 0, second[0]) &&
             lco_block_add_instr(block, read),
          "consume a word of the second fetch");
   struct lco_instr *exit_instr = lco_instr_create(LCO_OPCODE_EXIT);
   expect(exit_instr && lco_block_add_instr(block, exit_instr), "exit");

   expect(lco_cse_pure_loads(&program), "run the reuse pass");
   expect(read->srcs[0].kind == LCO_INDEX_TEMP &&
             read->srcs[0].value == second[0].value,
          "a fixed definition invalidates the cached load");
   lco_program_finish(&program);
}

/* M7: what a spill should park.  Parking a value frees its register from the
 * store to its next read and costs a reload for every read after that, so the
 * value worth parking is the one with the best ratio of freed span to read
 * count.  Both simpler rules were measured and both are wrong: the value that
 * ends last is the accumulator of a loop (read once per element - 397 of one
 * spill's 740 reloads), and the value read least often is usually a chain value
 * read immediately after its definition, which frees nothing at all (the
 * attempt ran out of temporaries). */
void
test_spill_picks_the_value_worth_parking(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create the spill-choice block");

   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index seed = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index hot = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index cold = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_v_mov_imm_b32(&builder, seed, lco_constant(1)) != NULL,
          "seed the block");
   struct lco_instr *hot_def = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   expect(hot_def && lco_instr_set_def(hot_def, 0, hot) &&
             lco_instr_set_src(hot_def, 0, seed) &&
             lco_instr_set_src(hot_def, 1, seed) &&
             lco_block_add_instr(block, hot_def),
          "define the value read all the time");
   struct lco_instr *cold_def = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   expect(cold_def && lco_instr_set_def(cold_def, 0, cold) &&
             lco_instr_set_src(cold_def, 0, seed) &&
             lco_instr_set_src(cold_def, 1, seed) &&
             lco_block_add_instr(block, cold_def),
          "define the value read once, late");
   /* The hot value is read right after the pressure point; the cold one far
    * below it. */
   for (unsigned i = 0; i < 40; ++i) {
      struct lco_instr *use = lco_instr_create(LCO_OPCODE_V_ADD_F32);
      expect(use && lco_instr_set_def(use, 0, seed) &&
                 lco_instr_set_src(use, 0, hot) &&
                 lco_instr_set_src(use, 1, hot) &&
                 lco_block_add_instr(block, use),
             "use the hot value");
   }
   for (unsigned i = 0; i < 6; ++i) {
      struct lco_instr *pad = lco_instr_create(LCO_OPCODE_V_ADD_F32);
      expect(pad && lco_instr_set_def(pad, 0, seed) &&
                 lco_instr_set_src(pad, 0, seed) &&
                 lco_instr_set_src(pad, 1, seed) &&
                 lco_block_add_instr(block, pad),
             "pad the block");
   }
   struct lco_instr *cold_use = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   expect(cold_use && lco_instr_set_def(cold_use, 0, seed) &&
             lco_instr_set_src(cold_use, 0, cold) &&
             lco_instr_set_src(cold_use, 1, cold) &&
             lco_block_add_instr(block, cold_use),
          "use the cold value once, late");
   struct lco_instr *exit_instr = lco_instr_create(LCO_OPCODE_EXIT);
   expect(exit_instr && lco_block_add_instr(block, exit_instr), "exit");

   struct lco_live_ranges ranges = {0};
   expect(lco_live_ranges_build(&program, &ranges) && ranges.resolvable,
          "build the live ranges");
   uint32_t victim = UINT32_MAX, victim_def = UINT32_MAX;
   const bool found = lco_ir_spill_pick_victim(
      &ranges, &program, 0, 2, program.next_temp, NULL, 0, NULL, &victim,
      &victim_def);
   expect(found, "a victim is chosen");
   expect(victim == cold.value, "the value read once far below is parked, not "
                                "the one read all the time");
   lco_live_ranges_finish(&ranges);
   lco_program_finish(&program);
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
   gated_move->exec_domain = even_lanes;
   gated_move->pj2 = 1;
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
   /* The instance gating that makes a divergent arm write only its own lanes is
    * the mask emission, not selection, so the fixture has to run it. */
   if (ok && !lco_insert_exec_mask(&program, error, sizeof(error)))
      ok = false;
   struct lco_eval state;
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
   if (ok && !lco_insert_exec_mask(&program, error, sizeof(error)))
      ok = false;
   struct lco_eval state;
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

/* The optimisation passes have to compute the same thing, not just fewer
 * instructions.  This compiles one shader twice - with the pure-load fold and
 * the boolean round trip enabled and disabled - runs both programs through the
 * reference evaluator on the same inputs, and compares what they store.
 *
 * It is the differential check the plan asks for: a fold that changes a byte
 * layout is fine, a fold that changes a value is not. */
static bool
evaluate_boolean_shader(bool optimised, uint32_t input, uint32_t *result)
{
   if (optimised) {
      unsetenv("LCO_NO_LOAD_CSE");
      unsetenv("LCO_NO_BOOL_FOLD");
   } else {
      setenv("LCO_NO_LOAD_CSE", "1", 1);
      setenv("LCO_NO_BOOL_FOLD", "1", 1);
   }
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO differential boolean");
   nir_def *x = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                               .component = 0, .dest_type = nir_type_uint32,
                               .io_semantics.location = VERT_ATTRIB_GENERIC0);
   /* A -1/0 materialisation that a comparison turns back into a predicate: the
    * shape the round-trip fold removes. */
   nir_def *compare = nir_ine(&b, x, nir_imm_int(&b, 3));
   nir_def *data = nir_b2i32(&b, compare);
   nir_def *again = nir_ine(&b, data, nir_imm_int(&b, 0));
   nir_def *picked =
      nir_iadd(&b, nir_b2i32(&b, again), nir_imm_int(&b, 7));
   nir_store_ssbo(&b, nir_iadd(&b, picked, nir_imm_int(&b, 1)),
                  nir_imm_int(&b, 0), nir_imm_int(&b, 0), .write_mask = 1,
                  .align_mul = 4);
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
   unsetenv("LCO_NO_LOAD_CSE");
   unsetenv("LCO_NO_BOOL_FOLD");
   return ok;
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
   LCO_DIFF_LEGACY_DCE,
   LCO_DIFF_CONVEX_RA,
   LCO_DIFF_NO_VN,
   LCO_DIFF_ILP_SCHEDULE,
   LCO_DIFF_DAG_SCHEDULE,
   LCO_DIFF_LEGACY_CHECKS,
   LCO_DIFF_COUNT,
};

static void
lco_diff_apply_variant(enum lco_diff_variant variant)
{
   unsetenv("LCO_LEGACY_DCE");
   unsetenv("LCO_RA_CONVEX");
   unsetenv("LCO_VN");
   unsetenv("LCO_SCHEDULE_ILP");
   unsetenv("LCO_DAG_SCHEDULE");
   unsetenv("LCO_LEGACY_CHECKS");
   switch (variant) {
   case LCO_DIFF_LEGACY_DCE:
      setenv("LCO_LEGACY_DCE", "1", 1);
      break;
   case LCO_DIFF_CONVEX_RA:
      setenv("LCO_RA_CONVEX", "1", 1);
      break;
   case LCO_DIFF_NO_VN:
      setenv("LCO_VN", "0", 1);
      break;
   case LCO_DIFF_ILP_SCHEDULE:
      setenv("LCO_SCHEDULE_ILP", "1", 1);
      break;
   case LCO_DIFF_DAG_SCHEDULE:
      setenv("LCO_DAG_SCHEDULE", "1", 1);
      break;
   case LCO_DIFF_LEGACY_CHECKS:
      setenv("LCO_LEGACY_CHECKS", "1", 1);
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
   if (getenv("LCO_DIFF_DEBUG")) {
      uint32_t hash = 2166136261u;
      for (size_t i = 0; i < binary.code_size / 4; ++i)
         hash = (hash ^ binary.code[i]) * 16777619u;
      fprintf(stderr, "variant %u: %zu bytes hash %08x\n", (unsigned)variant,
              binary.code_size, hash);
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
      uint32_t want = 0;
      expect(evaluate_variant_shader(LCO_DIFF_DEFAULT, inputs[i], &want),
             "the default program evaluates");
      for (unsigned v = 1; v < LCO_DIFF_COUNT; ++v) {
         uint32_t got = 0;
         if (!evaluate_variant_shader((enum lco_diff_variant)v, inputs[i],
                                      &got) ||
             got != want)
            fprintf(stderr, "variant %u input %08x: got %08x want %08x\n", v,
                    inputs[i], got, want);
         expect(evaluate_variant_shader((enum lco_diff_variant)v, inputs[i],
                                        &got) &&
                   got == want,
                "every allocation and DCE variant computes the same value");
      }
   }
}

/* Spilling has to compute the same thing.
 *
 * The spill rewrites a program: it parks live values in scratch, reloads them
 * and rewrites every operand it touches.  Offline the only honest check is to
 * build the same shader both ways - LCO_IR_SPILL_FORCE makes the recovery path
 * run on a shader that does not need it - run both through the reference
 * evaluator on the same input, and compare what they store.  A shape check
 * would freeze today's spill choice; this one fails only if the value changes.
 */
static bool
evaluate_spilled_shader(bool forced, uint32_t input, uint32_t *result,
                        size_t *code_size)
{
   if (forced)
      setenv("LCO_IR_SPILL_FORCE", "1", 1);
   else
      unsetenv("LCO_IR_SPILL_FORCE");
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO differential spill");
   nir_def *x = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                               .component = 0, .dest_type = nir_type_uint32,
                               .io_semantics.location = VERT_ATTRIB_GENERIC0);
   /* Enough independent values in flight that the picker has something to park:
    * eight chains that are all live until the final sum.  A smaller fixture let
    * the spill find no victim at all, and the value check then passed without
    * testing anything. */
   nir_def *chain[8];
   for (unsigned i = 0; i < 8; ++i) {
      nir_def *step = nir_iadd(&b, x, nir_imm_int(&b, (int)i + 1));
      step = nir_imul(&b, step, nir_imm_int(&b, (int)i * 2 + 3));
      step = nir_ixor(&b, step, nir_imm_int(&b, 0x5a5a + (int)i));
      chain[i] = nir_iadd(&b, nir_ishr(&b, step, nir_imm_int(&b, 1)),
                          nir_ishl(&b, step, nir_imm_int(&b, 2)));
   }
   nir_def *total = chain[0];
   for (unsigned i = 1; i < 8; ++i)
      total = nir_iadd(&b, total, chain[i]);
   nir_store_ssbo(&b, nir_iadd(&b, total, nir_imm_int(&b, 5)),
                  nir_imm_int(&b, 0), nir_imm_int(&b, 0), .write_mask = 1,
                  .align_mul = 4);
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
      if (code_size)
         *code_size = binary.code_size;
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
   unsetenv("LCO_IR_SPILL_FORCE");
   return ok;
}

void
test_spilling_computes_the_same_values(void)
{
   const uint32_t inputs[] = {0u, 1u, 3u, 0x7fffffffu, 0xffffffffu};
   for (unsigned i = 0; i < ARRAY_SIZE(inputs); ++i) {
      uint32_t plain = 0, spilled = 0;
      size_t plain_size = 0, spilled_size = 0;
      expect(evaluate_spilled_shader(false, inputs[i], &plain, &plain_size),
             "the program evaluates without spilling");
      expect(evaluate_spilled_shader(true, inputs[i], &spilled, &spilled_size),
             "the forced-spill program evaluates");
      expect(plain == spilled,
             "spilling does not change the value the shader computes");
      /* Whether the forced pass finds a victim depends on the shader's
       * pressure: on a fixture that does not need spilling it parks nothing
       * (measured: the build is byte-identical), so this only asserts that it
       * never *shrinks*. The value comparison above is the check that matters.
       */
      /* Whether a forced run parks anything depends on the stage: measured
       * across the corpus it parks values in every compute shader and in no
       * vertex or fragment one, so on this fixture the two builds are
       * byte-identical and the check below is the one that matters.
       * test_passes.c covers the rewrite itself on a program that needs
       * spilling. */
      expect(spilled_size >= plain_size,
             "the forced spill never shrinks the program");
   }
}


void
test_optimisations_compute_the_same_values(void)
{
   const uint32_t inputs[] = {0u, 1u, 3u, 4u, 7u, 0xffffffffu};
   for (unsigned i = 0; i < ARRAY_SIZE(inputs); ++i) {
      uint32_t folded = 0, unfurled = 0;
      expect(evaluate_boolean_shader(true, inputs[i], &folded),
             "the optimised program evaluates");
      expect(evaluate_boolean_shader(false, inputs[i], &unfurled),
             "the unoptimised program evaluates");
      expect(folded == unfurled,
             "the folds do not change the value the shader computes");
   }
}


/* Value numbering shares identical subexpressions across blocks.  The check is
 * the same one the round-trip test makes: the shared program and the unshared
 * one have to store the same value. */
static bool
evaluate_common_subexpression_shader(bool shared, uint32_t input,
                                     uint32_t *result)
{
   if (shared)
      unsetenv("LCO_VN");
   else
      setenv("LCO_VN", "0", 1);
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO differential VN");
   nir_def *x = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                               .component = 0, .dest_type = nir_type_uint32,
                               .io_semantics.location = VERT_ATTRIB_GENERIC0);
   /* The same expression twice with a different use in between, which is what
    * value numbering folds and what a wrong fold would change. */
   nir_def *first = nir_ixor(&b, x, nir_imm_int(&b, 3));
   nir_def *other = nir_iadd(&b, x, nir_imm_int(&b, 5));
   nir_def *second = nir_ixor(&b, x, nir_imm_int(&b, 3));
   nir_store_ssbo(&b, nir_ixor(&b, nir_iadd(&b, first, second), other),
                  nir_imm_int(&b, 0), nir_imm_int(&b, 0), .write_mask = 1,
                  .align_mul = 4);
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
   unsetenv("LCO_VN");
   return ok;
}

void
test_value_numbering_computes_the_same_values(void)
{
   const uint32_t inputs[] = {0u, 1u, 2u, 5u, 0x7fffffffu};
   for (unsigned i = 0; i < ARRAY_SIZE(inputs); ++i) {
      uint32_t shared = 0, separate = 0;
      expect(evaluate_common_subexpression_shader(true, inputs[i], &shared),
             "the shared program evaluates");
      expect(evaluate_common_subexpression_shader(false, inputs[i], &separate),
             "the unshared program evaluates");
      expect(shared == separate,
             "value numbering does not change the value the shader computes");
   }
}


/* Control flow: an if/else whose arms store different values.  The evaluator
 * follows it because the condition is uniform across lanes (the fixtures hold
 * one input value per lane). */
static bool
evaluate_branch_shader(bool optimised, uint32_t input, uint32_t *result)
{
   if (optimised) {
      unsetenv("LCO_NO_LOAD_CSE");
      unsetenv("LCO_NO_BOOL_FOLD");
      unsetenv("LCO_VN");
   } else {
      setenv("LCO_NO_LOAD_CSE", "1", 1);
      setenv("LCO_NO_BOOL_FOLD", "1", 1);
      setenv("LCO_VN", "0", 1);
   }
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
   unsetenv("LCO_NO_LOAD_CSE");
   unsetenv("LCO_NO_BOOL_FOLD");
   unsetenv("LCO_VN");
   return ok;
}

void
test_branches_compute_the_same_values(void)
{
   const uint32_t inputs[] = {0u, 5u, 9u, 10u, 11u, 0xffffffffu};
   for (unsigned i = 0; i < ARRAY_SIZE(inputs); ++i) {
      uint32_t folded = 0, unfurled = 0;
      expect(evaluate_branch_shader(true, inputs[i], &folded),
             "the optimised branch program evaluates");
      expect(evaluate_branch_shader(false, inputs[i], &unfurled),
             "the unoptimised branch program evaluates");
      expect(folded == unfurled,
             "the folds do not change what a branch computes");
   }
}

/* The merge after an if/else: each arm produces a value and the phi joins them.
 * The phi is lowered to per-edge copies before anything reads it, so what this
 * checks is that the copies, the folds and value numbering agree on the value
 * the shader computes. */
static bool
evaluate_phi_shader(bool optimised, uint32_t input, uint32_t *result)
{
   if (optimised) {
      unsetenv("LCO_NO_LOAD_CSE");
      unsetenv("LCO_NO_BOOL_FOLD");
      unsetenv("LCO_VN");
   } else {
      setenv("LCO_NO_LOAD_CSE", "1", 1);
      setenv("LCO_NO_BOOL_FOLD", "1", 1);
      setenv("LCO_VN", "0", 1);
   }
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
   unsetenv("LCO_NO_LOAD_CSE");
   unsetenv("LCO_NO_BOOL_FOLD");
   unsetenv("LCO_VN");
   return ok;
}

void
test_phi_merges_compute_the_same_values(void)
{
   const uint32_t inputs[] = {0u, 5u, 9u, 10u, 11u, 0xffffffffu};
   for (unsigned i = 0; i < ARRAY_SIZE(inputs); ++i) {
      uint32_t folded = 0, unfurled = 0;
      expect(evaluate_phi_shader(true, inputs[i], &folded),
             "the optimised phi program evaluates");
      expect(evaluate_phi_shader(false, inputs[i], &unfurled),
             "the unoptimised phi program evaluates");
      expect(folded == unfurled,
             "the folds do not change what a merge computes");
   }
}

/* The load fold must not reach across a store.  This fixture reads one word,
 * stores a different value to it, reads it again and stores what it saw: if the
 * second read were folded into the first, the second store would keep the old
 * value and the optimised program would disagree with the unoptimised one. */
static bool
evaluate_store_between_loads(bool optimised, uint32_t input, uint32_t *result)
{
   if (optimised) {
      unsetenv("LCO_NO_LOAD_CSE");
   } else {
      setenv("LCO_NO_LOAD_CSE", "1", 1);
   }
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO differential load/store");
   nir_def *first = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                  nir_imm_int(&b, 0), .align_mul = 4);
   nir_store_ssbo(&b, nir_iadd(&b, first, nir_imm_int(&b, 1)),
                  nir_imm_int(&b, 0), nir_imm_int(&b, 0), .write_mask = 1,
                  .align_mul = 4);
   nir_def *second = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0),
                                   nir_imm_int(&b, 0), .align_mul = 4);
   nir_store_ssbo(&b, second, nir_imm_int(&b, 0), nir_imm_int(&b, 4),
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
   unsetenv("LCO_NO_LOAD_CSE");
   return ok;
}

void
test_load_fold_stops_at_a_store(void)
{
   const uint32_t inputs[] = {0u, 7u, 0xffffffffu};
   for (unsigned i = 0; i < ARRAY_SIZE(inputs); ++i) {
      uint32_t folded = 0, unfurled = 0;
      expect(evaluate_store_between_loads(true, inputs[i], &folded),
             "the optimised load/store program evaluates");
      expect(evaluate_store_between_loads(false, inputs[i], &unfurled),
             "the unoptimised load/store program evaluates");
      expect(folded == unfurled,
             "the load fold does not read across a store");
      /* And the value is the one the store wrote, not the one that was read
       * before it: the fold would have to be wrong to produce anything else. */
      expect(folded == inputs[i] + 1u,
             "the second load sees the value the store wrote");
   }
}

/* Past three sites a one-varying record uses the adjacent-pair channel form:
 * position component c on channel 2*c, varying component c on 2*(4+c), the same
 * channels for every site, with the descriptor in the even register and the
 * payload in the odd one.  Measured by diffing the emit trace of the plan and
 * the captured route on
 * dEQP-VK.geometry.emit.triangle_strip_emit_3_end_2_emit_3_end_0. */
void
test_gs_plan_adjacent_channels(void)
{
   struct lco_gs_plan plan;
   lco_gs_plan_init(&plan, 1, 6, 6, false, 4, 0);
   expect(plan.adjacent, "six sites and one varying take the adjacent-pair rule");
   for (unsigned emit = 0; emit < 6; ++emit) {
      for (unsigned c = 0; c < 4; ++c) {
         expect(lco_gs_plan_position_channel(&plan, emit, c) == 2 * c,
                "the position channel is 2*component for every site");
         expect(lco_gs_plan_varying_channel(&plan, 0, c, emit) == 2 * (4 + c),
                "the varying channel is 2*(4+component) for every site");
      }
      /* The descriptors still name the emitted vertex. */
      expect(lco_gs_plan_position_descriptor(&plan, emit, 0) == 32 + 4 * emit,
             "the position descriptor keeps the per-vertex ordinal");
   }
   struct lco_gs_plan three;
   lco_gs_plan_init(&three, 1, 3, 3, false, 4, 0);
   expect(!three.adjacent,
          "three sites keep the per-vertex quad placement");
   expect(lco_gs_plan_position_channel(&three, 1, 0) == 8,
          "three sites place the second vertex one quad on");
}
