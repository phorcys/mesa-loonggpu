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

#include "lco_alloc.h"
#include "lco_builder.h"
#include "lco_compiler.h"
#include "lco_contract.h"
#include "lco_passes.h"
#include "lco_post_ra.h"
#include "lco_wait_model.h"

#include <stdio.h>
#include <string.h>

/* This pass model observes one invocation with p0 enabled and a supplied p1
 * bit. The fixtures use physical registers so post-RA has the shape it sees in
 * production; a temporary and a fixed register share the index space here
 * because a fixture names only one of the two at a time. */
#define FIXTURE_REGS 1024

struct fixture_state {
   uint32_t regs[FIXTURE_REGS];
   uint32_t lds_word_zero;
   bool abs_last;
};

static struct lco_index
v(unsigned reg)
{
   return lco_fixed(LCO_REG_VGPR, reg);
}

static uint32_t
fixture_operand(const struct lco_index index, const uint32_t *regs, bool abs_last)
{
   uint32_t value = index.kind == LCO_INDEX_CONSTANT
                       ? index.value
                       : index.value < FIXTURE_REGS ? regs[index.value] : 0;
   if ((index.modifiers & LCO_SRC_MOD_ABS) && !abs_last)
      value &= UINT32_C(0x7fffffff);
   if (index.modifiers & LCO_SRC_MOD_NEG)
      value ^= UINT32_C(0x80000000);
   if ((index.modifiers & LCO_SRC_MOD_ABS) && abs_last)
      value &= UINT32_C(0x7fffffff);
   return value;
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
         if (lco_gate_selector(instr) == 1 && !mask_one)
            continue;
         switch (instr->opcode) {
         case LCO_OPCODE_V_MOV_IMM_B32:
         case LCO_OPCODE_V_MOV_B32:
         case LCO_OPCODE_P_COPY:
            if (instr->num_defs >= 1 && instr->num_srcs >= 1)
               fixture_write(instr->defs[0], state->regs,
                             fixture_operand(instr->srcs[0], state->regs, state->abs_last));
            break;
         case LCO_OPCODE_V_XOR_B32:
            if (instr->num_defs >= 1 && instr->num_srcs >= 2)
               fixture_write(instr->defs[0], state->regs,
                             fixture_operand(instr->srcs[0], state->regs, state->abs_last) ^
                                fixture_operand(instr->srcs[1], state->regs, state->abs_last));
            break;
         case LCO_OPCODE_V_SELECT_B32:
            fixture_write(instr->defs[0], state->regs,
                          fixture_operand(
                             instr->srcs[fixture_operand(instr->srcs[2],
                                                        state->regs, state->abs_last) & 1
                                            ? 0 : 1],
                             state->regs, state->abs_last));
            break;
         case LCO_OPCODE_B: {
            const uint32_t target = instr->srcs[0].value;
            if (target <= block && ++taken >= back_edges)
               return;
            block = target;
            jumped = true;
            break;
         }
         case LCO_OPCODE_STORE_SM_B32:
            if (fixture_operand(instr->srcs[1], state->regs, false) == 0)
               state->lds_word_zero = fixture_operand(instr->srcs[0], state->regs, false);
            break;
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
      copy->gate = lco_predicate(1);
   /* Reading the destination keeps the masked copy live through dead-copy removal. */
   const bool built = copy && lco_build_store_sm_b32(&builder, v(2), v(0)) &&
                      lco_build_exit(&builder);
   struct lco_program reference = {0};
   char error[256] = {0};
   const bool cloned = built && lco_program_clone(&program, &reference);
   const bool simplified =
      cloned && lco_post_ra_simplify(&program, true, error, sizeof(error));

   bool correct = simplified;
   for (unsigned enabled = 0; enabled <= 1 && correct; ++enabled) {
      struct fixture_state before = {0}, after = {0};
      before.regs[2] = after.regs[2] = 42;
      fixture_run(&reference, &before, enabled, 0);
      fixture_run(&program, &after, enabled, 0);
      const uint32_t expected = enabled ? 7 : 42;
      correct = before.lds_word_zero == expected && after.lds_word_zero == expected;
   }
   lco_contract_check(run, "post_ra_masked_copy", correct,
                      "the destination must retain 42 under a disabled p1 "
                      "and receive 7 under an enabled p1");

   lco_program_finish(&reference);
   lco_program_finish(&program);
}

/* Compare values across copy/constant folding, including both select arms.
 * Sign modifiers act on bit patterns, so zeros, infinities and NaNs belong in
 * this test as well as ordinary floating-point values.
 */
static void
case_post_ra_source_modifiers(struct lco_contract_run *run)
{
   static const uint32_t inputs[] = {
      0, UINT32_C(0x80000000), UINT32_C(0x3f000000),
      UINT32_C(0xbf000000), UINT32_C(0x7f800000),
      UINT32_C(0xff800000), UINT32_C(0xffc12345),
   };
   static const uint8_t modifiers[] = {
      0, LCO_SRC_MOD_NEG, LCO_SRC_MOD_ABS,
      LCO_SRC_MOD_ABS | LCO_SRC_MOD_NEG,
   };
   for (unsigned shape = 0; shape < 6; ++shape) {
      for (unsigned cm = 0; cm < ARRAY_SIZE(modifiers); ++cm) {
         const unsigned kind = shape % 3;
         if (kind == 2 && cm != 0)
            continue;
         for (unsigned um = 0; um < ARRAY_SIZE(modifiers); ++um) {
            struct lco_program program;
            lco_program_init(&program, MESA_SHADER_COMPUTE);
            struct lco_builder builder =
               lco_builder_init(&program, lco_program_create_block(&program));
            struct lco_index source = v(4);
            source.modifiers = modifiers[cm];
            struct lco_index scratch = v(9);
            scratch.modifiers = modifiers[um];
            struct lco_index other = kind == 1 ? v(4) : v(5);
            if (kind == 1)
               other.modifiers = modifiers[cm];
            const struct lco_index mask =
               lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE + 1);
            bool built = kind == 2
                            ? lco_build_v_mov_imm_b32(
                                 &builder, v(9), lco_constant(0xbf800000)) != NULL
                            : lco_build_v_mov_b32(&builder, v(9), source) != NULL;
            built = built &&
                    lco_build_v_select_b32(&builder, v(4),
                                           shape < 3 ? other : scratch,
                                           shape < 3 ? scratch : other, mask) &&
                    lco_build_v_xor_b32(&builder, v(6), v(4), lco_constant(0)) &&
                    lco_build_exit(&builder);

            struct lco_program reference = {0};
            char error[256] = {0};
            const bool cloned = built && lco_program_clone(&program, &reference);
            const bool simplified = cloned && lco_post_ra_simplify(
               &program, true, error, sizeof(error));
            bool equal = simplified;
            for (unsigned i = 0; i < ARRAY_SIZE(inputs) && equal; ++i) {
               for (unsigned take = 0; take < 2; ++take) {
                  /* u-l-i-g leaves ABS+NEG order unresolved. The fold
                   * must preserve the result for either interpretation. */
                  for (unsigned order = 0; order < 2; ++order) {
                     struct fixture_state ref = {0}, opt = {0};
                     ref.regs[4] = opt.regs[4] = inputs[i];
                     ref.regs[5] = opt.regs[5] = UINT32_C(0x41200000);
                     ref.regs[mask.value] = opt.regs[mask.value] = take;
                     ref.abs_last = opt.abs_last = order != 0;
                     fixture_run(&reference, &ref, false, 0);
                     fixture_run(&program, &opt, false, 0);
                     equal &= ref.regs[6] == opt.regs[6];
                  }
               }
            }
            char name[80];
            snprintf(name, sizeof(name), "post_ra_modifiers_%u_%u_%u",
                     shape, cm, um);
            lco_contract_check(run, name, equal,
                               "post-RA folding changed a select source's sign bits");
            lco_program_finish(&reference);
            lco_program_finish(&program);
         }
      }
   }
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
                       fixture_operand(instr->srcs[0], regs, false));
      } else if (instr->opcode == LCO_OPCODE_V_XOR_B32 &&
                 instr->num_srcs >= 2) {
         fixture_write(instr->defs[0], regs,
                       fixture_operand(instr->srcs[0], regs, false) ^
                          fixture_operand(instr->srcs[1], regs, false));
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
   struct lco_index vector_memory = lco_fixed(LCO_REG_VGPR, 2);
   struct lco_index shared_memory = lco_fixed(LCO_REG_VGPR, 3);
   lco_build_load_v_buff_b32(&builder, vector_memory, lco_fixed(LCO_REG_VGPR, 0),
                             lco_fixed(LCO_REG_SGPR, 4), lco_constant(0));
   lco_build_b(&builder, lco_constant(1));

   struct lco_block *successor = lco_program_create_block(&program);
   builder = lco_builder_init(&program, successor);
   lco_build_load_sm_b32(&builder, shared_memory, lco_fixed(LCO_REG_VGPR, 1));
   lco_build_check(&builder)->check_domain = 8;
   lco_build_v_xor_b32(&builder, lco_fixed(LCO_REG_VGPR, 4),
                       vector_memory, shared_memory);
   lco_build_exit(&builder);

   char error[256] = {0};
   const bool missing = !lco_verify_hazard_waits(&program, error, sizeof(error));
   const bool placed = lco_place_physical_waits(&program, error, sizeof(error));
   const bool ready = lco_verify_hazard_waits(&program, error, sizeof(error));
   lco_contract_check(run, "wait_inherited_class", missing && placed && ready,
                      "the join must drain vector memory left pending by its predecessor");

   lco_program_finish(&program);
}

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
   const bool temp_rejected =
      built && !lco_validate_physical_operands(&program, error, sizeof(error));

   /* The same program with the definition in a fixed register satisfies it. */
   struct lco_program fixed_program;
   lco_program_init(&fixed_program, MESA_SHADER_FRAGMENT);
   struct lco_block *fixed_block = lco_program_create_block(&fixed_program);
   struct lco_builder fixed_builder = lco_builder_init(&fixed_program, fixed_block);
   const struct lco_index fixed = lco_fixed(LCO_REG_VGPR, 1);
   const bool fixed_built =
      lco_build_v_mov_imm_b32(&fixed_builder, fixed, lco_constant(1)) &&
      lco_build_exit(&fixed_builder);
   const bool fixed_accepted =
      fixed_built && lco_validate_physical_operands(&fixed_program, error, sizeof(error));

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
   const bool phi_rejected =
      phi_built && !lco_validate_no_phis(&phi_program, error, sizeof(error));
   /* The same instruction is also a pseudo one, so lower-to-hw must reject it
    * for that reason even when the phi argument does not apply. */
   const bool pseudo_rejected =
      phi_built && !lco_validate_lowered_operands(&phi_program, error, sizeof(error));

   if (phi_built)
      phi->opcode = LCO_OPCODE_P_PHI_GATE;
   const bool gate_rejected =
      phi_built && !lco_validate_no_phis(&phi_program, error, sizeof(error));

   /* A check domain outside the four ISA classes. */
   struct lco_program domain_program;
   lco_program_init(&domain_program, MESA_SHADER_FRAGMENT);
   struct lco_block *domain_block = lco_program_create_block(&domain_program);
   struct lco_instr *check = lco_instr_create(LCO_OPCODE_CHECK);
   check->check_domain = 0x10;
   const bool domain_built =
      lco_block_add_instr(domain_block, check) &&
      lco_block_add_instr(domain_block, lco_instr_create(LCO_OPCODE_EXIT));
   const bool domain_rejected =
      domain_built && !lco_validate_check_domains(&domain_program, error, sizeof(error));
   /* A zero domain is "not narrowed" and must be accepted. */
   check->check_domain = 0;
   const bool full_domain_accepted =
      lco_validate_check_domains(&domain_program, error, sizeof(error));

   lco_contract_check(run, "postcondition_temporary_operand", temp_rejected &&
                       fixed_accepted,
                       "the allocation boundary accepted a temporary operand, "
                       "or rejected a fixed register");
   lco_contract_check(run, "postcondition_phi_after_lower_phis", phi_rejected && gate_rejected,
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

static void
case_spill_accesses_are_drained(struct lco_contract_run *run)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
   const struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index data = lco_fixed(LCO_REG_VGPR, 1);
   struct lco_instr *store = lco_build_store_sm_b32(&b, data, addr);
   struct lco_instr *wait = lco_build_check(&b);
   struct lco_instr *reload = lco_build_load_sm_b32(&b, data, addr);
   bool ok = store && wait && reload && lco_build_exit(&b);
   if (ok) {
      store->is_spill_access = reload->is_spill_access = true;
      char error[160];
      wait->check_domain = 2;
      ok = !lco_validate_spill_waits(&program, error, sizeof(error));
      wait->check_domain = 8;
      ok &= lco_validate_spill_waits(&program, error, sizeof(error));
   }
   lco_contract_check(run, "spill_accesses_are_drained", ok,
                      "only a wait covering the spill store orders its reload");
   lco_program_finish(&program);
}

/* On the first iteration neither path into the reload carries a spill. On
 * the next iteration the store reaches it through either predecessor. */
static void
case_loop_spill_waits(struct lco_contract_run *run)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder blocks[4];
   for (unsigned b = 0; b < ARRAY_SIZE(blocks); ++b)
      blocks[b] = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
   struct lco_index data = lco_fixed(LCO_REG_VGPR, 1);
   struct lco_index condition = lco_fixed(LCO_REG_SGPR, 0);
   bool ok = lco_build_cb(&blocks[0], condition, lco_constant(2)) != NULL;
   struct lco_instr *arm[2];
   for (unsigned i = 0; i < 2; ++i) {
      arm[i] = lco_build_check(&blocks[i + 1]);
      ok &= arm[i] && lco_build_b(&blocks[i + 1], lco_constant(3));
   }
   struct lco_instr *reload = lco_build_load_sm_b32(&blocks[3], data, addr);
   struct lco_instr *store = lco_build_store_sm_b32(&blocks[3], data, addr);
   ok &= reload && store && lco_build_b(&blocks[3], lco_constant(0));
   if (ok) {
      store->is_spill_access = reload->is_spill_access = true;
      char error[192];
      for (unsigned i = 0; i < 2; ++i) {
         arm[i]->check_domain = 2;
         arm[1 - i]->check_domain = 8;
         ok &= !lco_validate_spill_waits(&program, error, sizeof(error)) &&
               strstr(error, i ? "2 -> 3" : "1 -> 3");
      }
      arm[0]->check_domain = arm[1]->check_domain = 8;
      ok &= lco_validate_spill_waits(&program, error, sizeof(error));
   }
   lco_contract_check(run, "loop_spill_waits", ok,
                      "a spill store on the previous iteration must drain on both paths");
   lco_program_finish(&program);
}

static void
check_spill_status(struct lco_contract_run *run, struct lco_program *program,
                   const char *name, enum lco_status expected, const char *detail)
{
   char error[192] = {0};
   unsigned cross_domain;
   enum lco_status status = lco_ir_spill_verify_lds_slots(program, 8, &cross_domain, error, sizeof(error));
   lco_contract_check(run, name, status == expected && strstr(error, detail),
                      error[0] ? error : "unexpected LDS verification result");
}

/* Both arms fill the same slot. A store after the reload reaches it on the
 * backedge only, and a byte store can overlap the final lane of the word slot. */
static void
case_spill_reaching_stores(struct lco_contract_run *run)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder blocks[4];
   for (unsigned i = 0; i < ARRAY_SIZE(blocks); ++i)
      blocks[i] = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index lane_word = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index victim = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index other = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index addr[3];
   struct lco_instr *stores[2];
   bool ok = lco_build_v_sll_b32(&blocks[0], lane_word, v(0), lco_constant(2)) &&
             lco_build_v_mov_b32(&blocks[0], victim, v(1)) &&
             lco_build_v_mov_b32(&blocks[0], other, v(2)) &&
             lco_build_cb(&blocks[0], lco_fixed(LCO_REG_SGPR, 0), lco_constant(2));
   for (unsigned i = 0; i < 3; ++i) {
      addr[i] = lco_temp(&program, LCO_REG_VGPR);
      ok &= lco_build_v_add_imm_u32(&blocks[i + 1], addr[i], lane_word, lco_constant(64)) != NULL;
      if (i < 2) {
         stores[i] = lco_build_store_sm_b32(&blocks[i + 1], victim, addr[i]);
         ok &= stores[i] && lco_build_b(&blocks[i + 1], lco_constant(3));
      }
   }
   struct lco_instr *load = lco_build_load_sm_b32(&blocks[3], v(3), addr[2]);
   struct lco_instr *back = lco_build_store_sm_b32(&blocks[3], victim, addr[2]);
   ok &= load && back && lco_build_b(&blocks[3], lco_constant(3));
   lco_contract_check(run, "spill_slot_fixture", ok, "building the loop and its predecessors");
   if (ok) {
      struct lco_instr *right = stores[1];
      struct lco_instr *add = blocks[2].block->instructions[0];
      stores[0]->is_spill_access = right->is_spill_access = true;
      load->is_spill_access = back->is_spill_access = true;
      stores[0]->spill_origin = right->spill_origin = load->spill_origin =
         back->spill_origin = victim.value + 1;
      check_spill_status(run, &program, "spill_slot_join", LCO_SUCCESS, "");

      struct lco_alloc_scope scope;
      lco_alloc_scope_begin(&scope);
      char error[192];
      unsigned cross_domain;
      ok = lco_ir_spill_verify_lds_slots(&program, 8, &cross_domain, error, sizeof(error)) == LCO_SUCCESS;
      lco_alloc_scope_end(&scope);
      for (unsigned nth = 1; nth <= scope.allocations; ++nth) {
         lco_alloc_fail_after(nth);
         ok &= lco_ir_spill_verify_lds_slots(&program, 8, &cross_domain, error, sizeof(error)) ==
               LCO_ERROR_OUT_OF_MEMORY;
         lco_alloc_fail_after(0);
      }
      lco_contract_check(run, "spill_slot_oom", ok && scope.allocations > 0,
                         "every CFG and verifier workspace allocation reports OOM");

      right->srcs[0] = other;
      check_spill_status(run, &program, "spill_slot_wrong_source", LCO_ERROR_INVALID_IR, "victim");
      right->spill_origin = other.value + 1;
      check_spill_status(run, &program, "spill_slot_wrong_victim", LCO_ERROR_INVALID_IR, "store bb2");
      right->srcs[0] = victim;
      right->spill_origin = victim.value + 1;

      add->srcs[1] = lco_constant(96);
      check_spill_status(run, &program, "spill_slot_missing_first_iteration", LCO_ERROR_INVALID_IR,
                         "entry path");
      right->opcode = LCO_OPCODE_STORE_SM_B8;
      add->srcs[1] = lco_constant(95);
      check_spill_status(run, &program, "spill_slot_partial_overlap", LCO_ERROR_INVALID_IR,
                         "[95,103)");
      right->opcode = LCO_OPCODE_STORE_SM_B32;
      add->srcs[1] = lco_constant(64);

      right->gate = lco_predicate(1);
      check_spill_status(run, &program, "spill_slot_partial_store", LCO_SUCCESS, "");
      right->gate = lco_predicate(0);
      right->srcs[1] = v(0);
      check_spill_status(run, &program, "spill_slot_unknown_address", LCO_ERROR_UNSUPPORTED, "store");
      right->srcs[1] = addr[1];

      back->spill_origin = other.value + 1;
      back->srcs[0] = other;
      check_spill_status(run, &program, "spill_slot_stale_backedge", LCO_ERROR_INVALID_IR, "store bb3");
      back->spill_origin = victim.value + 1;
      back->srcs[0] = victim;
      check_spill_status(run, &program, "spill_slot_recovered", LCO_SUCCESS, "");
      ok = lco_ir_spill_verify_lds_slots(&program, 8, &cross_domain, error, sizeof(error)) ==
              LCO_SUCCESS && cross_domain == 0;
      struct lco_index gate = lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE);
      const struct lco_index bits = lco_fixed(LCO_REG_SGPR, 1);
      ok &= lco_builder_insert_at(&blocks[2], 2, LCO_OPCODE_S_MOV_B32, 1, &gate, 1, &bits) != NULL;
      ok &= lco_ir_spill_verify_lds_slots(&program, 8, &cross_domain, error, sizeof(error)) ==
               LCO_SUCCESS && cross_domain == 1;
      lco_contract_check(run, "spill_slot_p0_change", ok,
                         "record the reload for which reaching ownership leaves lane coverage unresolved");
      right->spill_origin = other.value + 1;
      right->srcs[0] = other;
      check_spill_status(run, &program, "spill_slot_wrong_victim_after_p0", LCO_ERROR_INVALID_IR,
                         "store bb2");
   }
   lco_program_finish(&program);
}

int
main(void)
{
   struct lco_contract_run run;
   lco_contract_init(&run, "lco_pass_contract_tests");

   case_post_ra_read_modify_write(&run);
   case_post_ra_loop_backedge(&run);
   case_post_ra_masked_copy(&run);
   case_post_ra_source_modifiers(&run);
   case_cse_redefined_source(&run);
   case_wait_inherited_class(&run);
   case_pass_postconditions(&run);
   case_spill_accesses_are_drained(&run);
   case_loop_spill_waits(&run);
   case_spill_reaching_stores(&run);

   return lco_contract_finish(&run);
}
