/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Pass-level contracts for the passes the default pipeline runs.
 *
 * Each case is a counterexample that pins a defect class: post-RA
 * simplification treating a read-modify-write as a kill, its liveness not
 * following a back edge, a masked copy being widened to an unmasked write,
 * local CSE reusing a value across a redefinition of its source, and wait
 * narrowing dropping a class a predecessor left pending.
 *
 * The assertions are stated as contracts, not as the current defect:
 *   - "the pass must preserve the value of the register the fixture reads";
 *   - "the wait model must accept the program the pass produced".
 * The fixtures are hand-built IR, so each case is one variable.
 *
 * Contract cases that are known-broken live in LCO_KNOWN_BUG (comma separated)
 * until the fix lands; see lco_contract.h. */

#include "lco_builder.h"
#include "lco_compiler.h"
#include "lco_contract.h"
#include "lco_passes.h"
#include "lco_post_ra.h"
#include "lco_wait_model.h"

#include <stdio.h>
#include <string.h>

/* The fixtures use physical registers so post-RA has the shape it sees in
 * production; a temporary and a fixed register share the index space here
 * because a fixture names only one of the two at a time. */
#define FIXTURE_REGS 1024

struct fixture_state {
   uint32_t regs[FIXTURE_REGS];
};

static struct lco_index
v(unsigned reg)
{
   return lco_fixed(LCO_REG_VGPR, reg);
}

static uint32_t
fixture_operand(const struct lco_index index, const uint32_t *regs)
{
   if (index.kind == LCO_INDEX_CONSTANT)
      return index.value;
   return index.value < FIXTURE_REGS ? regs[index.value] : 0;
}

static void
fixture_write(const struct lco_index index, uint32_t *regs, uint32_t value)
{
   if (index.kind != LCO_INDEX_CONSTANT && index.value < FIXTURE_REGS)
      regs[index.value] = value;
}

/* Execute the fixture until it exits, runs off the end, or takes p back_edges
 * backward branches.  p mask_one is the value of the mask slot a pj2==1
 * instruction depends on; a false mask means the instruction does not run,
 * which is exactly the lane the masked-copy case is about. */
static void
fixture_run(const struct lco_program *program, struct fixture_state *state,
            bool mask_one, unsigned back_edges)
{
   size_t block = 0;
   unsigned taken = 0;
   for (unsigned step = 0; step < 4096 && block < program->block_count; ++step) {
      const struct lco_block *current = program->blocks[block];
      bool jumped = false;
      for (size_t i = 0; i < current->instruction_count; ++i) {
         const struct lco_instr *instr = current->instructions[i];
         if (instr->pj2 == 1 && !mask_one)
            continue;
         switch (instr->opcode) {
         case LCO_OPCODE_V_MOV_IMM_B32:
         case LCO_OPCODE_V_MOV_B32:
         case LCO_OPCODE_P_COPY:
            if (instr->num_defs >= 1 && instr->num_srcs >= 1)
               fixture_write(instr->defs[0], state->regs,
                             fixture_operand(instr->srcs[0], state->regs));
            break;
         case LCO_OPCODE_V_XOR_B32:
            if (instr->num_defs >= 1 && instr->num_srcs >= 2)
               fixture_write(instr->defs[0], state->regs,
                             fixture_operand(instr->srcs[0], state->regs) ^
                                fixture_operand(instr->srcs[1], state->regs));
            break;
         case LCO_OPCODE_B: {
            const uint32_t target = instr->srcs[0].value;
            if (target <= block && ++taken >= back_edges)
               return;
            block = target;
            jumped = true;
            break;
         }
         case LCO_OPCODE_CHECK:
         case LCO_OPCODE_EXIT:
            break;
         default:
            break;
         }
         if (jumped)
            break;
      }
      if (!jumped)
         ++block;
   }
}

/* Coalescing a copy into its producer can rewrite the producer's destination
 * while the instruction after it reads the register the producer used to write.
 * The value the last read observes must not change. */
static void
case_post_ra_read_modify_write(struct lco_contract_run *run)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder builder =
      lco_builder_init(&program, lco_program_create_block(&program));
   lco_build_v_mov_imm_b32(&builder, v(1), lco_constant(7));
   lco_build_v_mov_b32(&builder, v(2), v(1));
   lco_build_v_xor_b32(&builder, v(1), v(1), v(3));

   struct lco_program reference;
   memset(&reference, 0, sizeof(reference));
   char error[256] = {0};
   const bool cloned = lco_program_clone(&program, &reference);
   const bool simplified =
      cloned && lco_post_ra_simplify(&program, true, error, sizeof(error));

   struct fixture_state before = {0}, after = {0};
   before.regs[1] = after.regs[1] = 100;
   before.regs[2] = after.regs[2] = 42;
   before.regs[3] = after.regs[3] = 1;
   if (cloned)
      fixture_run(&reference, &before, false, 0);
   if (simplified)
      fixture_run(&program, &after, false, 0);

   lco_contract_check(run, "post_ra_read_modify_write",
                      cloned && simplified && before.regs[1] == 6 &&
                         after.regs[1] == before.regs[1],
                      "post-RA simplification changed the register a later "
                      "read observes");

   lco_program_finish(&reference);
   lco_program_finish(&program);
}

/* The producer sits in the loop latch and the value is carried around the
 * back edge; a liveness scan that only walks forward in block order calls it
 * dead after the first iteration. */
static void
case_post_ra_loop_backedge(struct lco_contract_run *run)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder builder =
      lco_builder_init(&program, lco_program_create_block(&program));
   lco_build_v_xor_b32(&builder, v(9), v(1), v(3));

   struct lco_block *latch = lco_program_create_block(&program);
   builder = lco_builder_init(&program, latch);
   lco_build_v_mov_imm_b32(&builder, v(1), lco_constant(7));
   lco_build_v_mov_b32(&builder, v(2), v(1));
   lco_build_b(&builder, lco_constant(0));

   struct lco_program reference;
   memset(&reference, 0, sizeof(reference));
   char error[256] = {0};
   const bool cloned = lco_program_clone(&program, &reference);
   const bool simplified =
      cloned && lco_post_ra_simplify(&program, true, error, sizeof(error));

   struct fixture_state before = {0}, after = {0};
   before.regs[1] = after.regs[1] = 100;
   before.regs[2] = after.regs[2] = 42;
   before.regs[3] = after.regs[3] = 1;
   /* Two trips around the loop: the first one carries the entry value, the
    * second one the value the latch wrote. */
   if (cloned)
      fixture_run(&reference, &before, false, 2);
   if (simplified)
      fixture_run(&program, &after, false, 2);

   lco_contract_check(run, "post_ra_loop_backedge",
                      cloned && simplified && before.regs[9] != 0 &&
                         after.regs[9] == before.regs[9],
                      "the value carried around the back edge differs after "
                      "post-RA simplification");

   lco_program_finish(&reference);
   lco_program_finish(&program);
}

/* The copy runs under a mask, the producer does not.  Merging them makes
 * the producer's write unconditional and the lanes the mask excludes change. */
static void
case_post_ra_masked_copy(struct lco_contract_run *run)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder builder =
      lco_builder_init(&program, lco_program_create_block(&program));
   lco_build_v_mov_imm_b32(&builder, v(1), lco_constant(7));
   struct lco_instr *copy = lco_build_v_mov_b32(&builder, v(2), v(1));
   if (copy)
      copy->pj2 = 1;

   struct lco_program reference;
   memset(&reference, 0, sizeof(reference));
   char error[256] = {0};
   const bool cloned = lco_program_clone(&program, &reference);
   const bool simplified =
      cloned && lco_post_ra_simplify(&program, true, error, sizeof(error));

   struct fixture_state before = {0}, after = {0};
   before.regs[2] = after.regs[2] = 42;
   /* The mask is off for this lane, so the copy must not run and v2 must keep
    * the value it had on entry. */
   if (cloned)
      fixture_run(&reference, &before, false, 0);
   if (simplified)
      fixture_run(&program, &after, false, 0);

   lco_contract_check(run, "post_ra_masked_copy",
                      cloned && simplified && before.regs[2] == 42 &&
                         after.regs[2] == 42,
                      "a masked copy was widened to an unmasked write");

   lco_program_finish(&reference);
   lco_program_finish(&program);
}

static unsigned
eval_linear(const struct lco_block *block, unsigned *regs, unsigned result)
{
   memset(regs, 0, sizeof(unsigned) * FIXTURE_REGS);
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      if (instr->num_defs < 1 || instr->num_srcs < 1)
         continue;
      if (instr->opcode == LCO_OPCODE_P_COPY ||
          instr->opcode == LCO_OPCODE_V_MOV_IMM_B32 ||
          instr->opcode == LCO_OPCODE_V_MOV_B32) {
         fixture_write(instr->defs[0], regs,
                       fixture_operand(instr->srcs[0], regs));
      } else if (instr->opcode == LCO_OPCODE_V_XOR_B32 &&
                 instr->num_srcs >= 2) {
         fixture_write(instr->defs[0], regs,
                       fixture_operand(instr->srcs[0], regs) ^
                          fixture_operand(instr->srcs[1], regs));
      }
   }
   return regs[result];
}

/* The expression "x xor y" is recomputed after x is redefined.  The two halves
 * are different values, so value numbering must not merge them; the result
 * must equal what the unoptimized program computes.  The source's value number
 * is part of the key, so the wrong fold is not expressible, not merely
 * untested. */
static void
case_cse_redefined_source(struct lco_contract_run *run)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   struct lco_index source = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index argument = lco_temp(&program, LCO_REG_VGPR);
   lco_build_p_copy(&builder, source, lco_constant(7));
   lco_build_p_copy(&builder, argument, lco_constant(1));
   for (unsigned i = 0; i < 3; ++i)
      lco_build_v_xor_b32(&builder, lco_temp(&program, LCO_REG_VGPR), source,
                          argument);
   lco_build_p_copy(&builder, source, lco_constant(100));
   struct lco_index last = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index out = lco_temp(&program, LCO_REG_VGPR);
   lco_build_v_xor_b32(&builder, last, source, argument);
   lco_build_p_copy(&builder, out, last);

   unsigned regs[FIXTURE_REGS];
   const unsigned before = eval_linear(block, regs, out.value);
   const bool optimized = lco_vn_program(&program);
   const unsigned after =
      eval_linear(program.blocks[0], regs, out.value);

   lco_contract_check(run, "cse_redefined_source",
                      optimized && before == 101 && after == before,
                      "value numbering merged two expressions whose source "
                      "temporary was redefined between them");

   lco_program_finish(&program);
}

/* The entry block leaves vector memory pending; the successor's check
 * only names the shared-memory class, so the domain the pass computes must
 * still cover the inherited class.  The wait model is the oracle. */
static void
case_wait_inherited_class(struct lco_contract_run *run)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *entry = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, entry);
   struct lco_index vector_memory = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index shared_memory = lco_temp(&program, LCO_REG_VGPR);
   lco_build_load_v_buff_b32(&builder, vector_memory, lco_fixed(LCO_REG_VGPR, 0),
                             lco_fixed(LCO_REG_SGPR, 4), lco_constant(0));
   lco_build_b(&builder, lco_constant(1));

   struct lco_block *successor = lco_program_create_block(&program);
   builder = lco_builder_init(&program, successor);
   lco_build_load_sm_b32(&builder, shared_memory, lco_fixed(LCO_REG_VGPR, 1));
   lco_build_check(&builder);
   lco_build_v_xor_b32(&builder, lco_temp(&program, LCO_REG_VGPR),
                       vector_memory, shared_memory);
   lco_build_exit(&builder);

   bool out_of_memory = false;
   char error[256] = {0};
   const bool before = lco_wait_model_validate_program(
      &program, &out_of_memory, error, sizeof(error));
   const bool deferred = lco_defer_checks(&program);
   memset(error, 0, sizeof(error));
   out_of_memory = false;
   const bool after = lco_wait_model_validate_program(
      &program, &out_of_memory, error, sizeof(error));

   lco_contract_check(run, "wait_inherited_class", before && deferred && after,
                      "wait narrowing left a class a predecessor had pending "
                      "uncovered");

   lco_program_finish(&program);
}

/* Every pass states what it leaves behind, and the pipeline checks that
 * statement at the boundary.  A check that stopped working would make the whole
 * mechanism decorative, so each property is also driven here with a program
 * that violates it on purpose. */
static void
case_pass_postconditions(struct lco_contract_run *run)
{
   char error[192];

   /* Physical operands after allocation. */
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   const struct lco_index temp = lco_temp(&program, LCO_REG_VGPR);
   const bool built = lco_build_v_mov_imm_b32(&builder, temp, lco_constant(1)) &&
                      lco_build_v_add_f32(&builder, temp, temp,
                                          lco_fixed(LCO_REG_VGPR, 0)) &&
                      lco_build_exit(&builder);
   memset(error, 0, sizeof(error));
   const bool temp_rejected =
      built && !lco_pass_postcondition("regalloc", &program, error,
                                       sizeof(error)) &&
      strstr(error, "temporary") != NULL;

   /* The same program with the definition in a fixed register satisfies it. */
   struct lco_program fixed_program;
   lco_program_init(&fixed_program, MESA_SHADER_FRAGMENT);
   struct lco_block *fixed_block = lco_program_create_block(&fixed_program);
   struct lco_builder fixed_builder = lco_builder_init(&fixed_program, fixed_block);
   const struct lco_index fixed = lco_fixed(LCO_REG_VGPR, 1);
   const bool fixed_built =
      lco_build_v_mov_imm_b32(&fixed_builder, fixed, lco_constant(1)) &&
      lco_build_exit(&fixed_builder);
   memset(error, 0, sizeof(error));
   const bool fixed_accepted =
      fixed_built && lco_pass_postcondition("regalloc", &fixed_program, error,
                                            sizeof(error));

   /* A phi survives lower-phis. */
   struct lco_program phi_program;
   lco_program_init(&phi_program, MESA_SHADER_FRAGMENT);
   struct lco_block *phi_block = lco_program_create_block(&phi_program);
   struct lco_instr *phi = lco_instr_create(LCO_OPCODE_P_PHI);
   const bool phi_built =
      phi != NULL &&
      lco_instr_set_def(phi, 0, lco_fixed(LCO_REG_VGPR, 1)) &&
      lco_block_add_instr(phi_block, phi) &&
      lco_block_add_instr(phi_block, lco_instr_create(LCO_OPCODE_EXIT));
   memset(error, 0, sizeof(error));
   const bool phi_rejected =
      phi_built && !lco_pass_postcondition("lower-phis", &phi_program, error,
                                           sizeof(error)) &&
      strstr(error, "phi") != NULL;
   /* The same instruction is also a pseudo one, so lower-to-hw must reject it
    * for that reason even when the phi argument does not apply. */
   memset(error, 0, sizeof(error));
   const bool pseudo_rejected =
      phi_built && !lco_pass_postcondition("lower", &phi_program, error,
                                           sizeof(error)) &&
      strstr(error, "pseudo") != NULL;

   /* A check domain outside the four ISA classes. */
   struct lco_program domain_program;
   lco_program_init(&domain_program, MESA_SHADER_FRAGMENT);
   struct lco_block *domain_block = lco_program_create_block(&domain_program);
   struct lco_instr *check = lco_instr_create(LCO_OPCODE_CHECK);
   check->check_domain = 0x10;
   const bool domain_built =
      lco_block_add_instr(domain_block, check) &&
      lco_block_add_instr(domain_block, lco_instr_create(LCO_OPCODE_EXIT));
   memset(error, 0, sizeof(error));
   const bool domain_rejected =
      domain_built && !lco_pass_postcondition("waitcnt", &domain_program, error,
                                              sizeof(error)) &&
      strstr(error, "domain") != NULL;
   /* A zero domain is "not narrowed" and must be accepted. */
   check->check_domain = 0;
   memset(error, 0, sizeof(error));
   const bool full_domain_accepted =
      lco_pass_postcondition("waitcnt", &domain_program, error,
                             sizeof(error));

   lco_contract_check(run, "postcondition_temporary_operand", temp_rejected &&
                       fixed_accepted,
                       "the allocation boundary accepted a temporary operand, "
                       "or rejected a fixed register");
   lco_contract_check(run, "postcondition_phi_after_lower_phis", phi_rejected,
                      "a phi survived the pass that removes them");
   lco_contract_check(run, "postcondition_pseudo_before_lower", pseudo_rejected,
                      "a pseudo instruction survived lower-to-hw");
   lco_contract_check(run, "postcondition_check_domain", domain_rejected &&
                       full_domain_accepted,
                       "a check domain outside the ISA classes was accepted, or "
                       "the full-domain encoding was rejected");

   lco_program_finish(&domain_program);
   lco_program_finish(&phi_program);
   lco_program_finish(&fixed_program);
   lco_program_finish(&program);
}

/* The IR spill's contract: a spill store and the reload that reads it need a
 * wait between them.  Both are marked by the pass, so this fixture marks them
 * by hand and requires the check.  It is the shape that once came back as a
 * black vertex shader, so it gets a regression rather than a comment. */
static void
case_spill_accesses_are_drained(struct lco_contract_run *run)
{
   char error[192] = {0};
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_builder builder = lco_builder_init(&program,
                                                 lco_program_create_block(&program));
   const struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index address = lco_temp(&program, LCO_REG_VGPR);
   bool built = lco_build_v_mov_imm_b32(&builder, value, lco_constant(7)) &&
                lco_build_v_mov_imm_b32(&builder, address, lco_constant(0)) &&
                lco_build_store_sm_b32(&builder, value, address);
   if (built)
      builder.block->instructions[builder.block->instruction_count - 1]
         ->is_spill_access = true;
   built = built &&
           lco_build_load_sm_b32(&builder, value, address);
   if (built)
      builder.block->instructions[builder.block->instruction_count - 1]
         ->is_spill_access = true;
   built = built && lco_build_exit(&builder);
   const bool undrained =
      built && !lco_pass_postcondition("ir-spill", &program, error,
                                       sizeof(error)) &&
      strstr(error, "no wait") != NULL;

   /* The same program with the wait the pass inserts. */
   struct lco_program waited;
   lco_program_init(&waited, MESA_SHADER_FRAGMENT);
   struct lco_builder waited_builder =
      lco_builder_init(&waited, lco_program_create_block(&waited));
   built = lco_build_v_mov_imm_b32(&waited_builder, value, lco_constant(7)) &&
           lco_build_v_mov_imm_b32(&waited_builder, address, lco_constant(0)) &&
           lco_build_store_sm_b32(&waited_builder, value, address);
   if (built)
      waited.blocks[0]->instructions[waited.blocks[0]->instruction_count - 1]
         ->is_spill_access = true;
   struct lco_instr *wait = lco_instr_create(LCO_OPCODE_CHECK);
   built = built && wait && lco_block_add_instr(waited.blocks[0], wait);
   built = built &&
           lco_build_load_sm_b32(&waited_builder, value, address);
   if (built)
      waited.blocks[0]->instructions[waited.blocks[0]->instruction_count - 1]
         ->is_spill_access = true;
   built = built && lco_build_exit(&waited_builder);
   memset(error, 0, sizeof(error));
   const bool drained =
      built && lco_pass_postcondition("ir-spill", &waited, error, sizeof(error));

   lco_contract_check(run, "spill_accesses_are_drained", undrained && drained,
                      "a spill reload without a wait after its store was "
                      "accepted, or the waited program was rejected");

   lco_program_finish(&waited);
   lco_program_finish(&program);
}

/* Every pass in the pipeline states what it guarantees - a check the runner
 * runs, the permutation check, or a written reason why there is nothing
 * machine-checkable to say.  A pass added without an entry fails here, and so
 * does an entry for a pass that no longer runs. */
static void
case_every_pass_declares_a_contract(struct lco_contract_run *run)
{
   bool declared = true;
   for (size_t i = 0; i < lco_pipeline_pass_count(); ++i) {
      const char *pass = lco_pipeline_pass_name(i);
      if (!pass || !lco_pass_contract_for(pass))
         declared = false;
   }
   bool all_run = true;
   for (size_t i = 0; i < lco_pass_contract_count(); ++i) {
      const char *name = lco_pass_contract_name(i);
      bool found = false;
      for (size_t p = 0; p < lco_pipeline_pass_count(); ++p)
         if (name && !strcmp(lco_pipeline_pass_name(p), name))
            found = true;
      if (!name || !found)
         all_run = false;
   }
   lco_contract_check(run, "every_pass_declares_a_contract", declared && all_run,
                      "a pipeline pass has no contract entry, or the table names "
                      "a pass the pipeline does not run");
}

int
main(void)
{
   struct lco_contract_run run;
   lco_contract_init(&run, "lco_pass_contract_tests");

   case_post_ra_read_modify_write(&run);
   case_post_ra_loop_backedge(&run);
   case_post_ra_masked_copy(&run);
   case_cse_redefined_source(&run);
   case_wait_inherited_class(&run);
   case_pass_postconditions(&run);
   case_spill_accesses_are_drained(&run);
   case_every_pass_declares_a_contract(&run);

   return lco_contract_finish(&run);
}

/* A check that the selector wrote right after a load is moved down to the
 * first instruction that reads the loaded value; the ordering the hardware
 * needs is unchanged, and everything in between gets the window instead of the
 * stall. */
