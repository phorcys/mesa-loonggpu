/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* What each pass promises about the program it leaves behind.
 *
 * This is deliberately not a second copy of lco_validate_program(): the
 * validator answers "is this IR well formed" for every pass, while these are
 * the per-pass guarantees the *next* pass relies on.  A pass that returns
 * success without doing its job leaves well-formed IR that breaks the next
 * step, and that is the failure this catches.
 *
 * The pipeline calls it after every pass when validation is on; the contract
 * tests call it directly with a program that violates each property, so a
 * check that silently stops working shows up as a test that stops failing. */

#include "lco_passes.h"
#include "lco_wait_model.h"

#include "lco_alloc.h"

#include <stdio.h>

/* A 64-bit order-independent fingerprint of the program's instruction stream:
 * every instruction contributes a step built from its block, its opcode and its
 * operand counts, and the steps are summed.  Summing makes the value blind to
 * order, which is what a reordering pass needs; including the block makes a
 * move between blocks visible, and the counts catch a pass that rewrote an
 * instruction in place.  Not a cryptographic hash - it has to be cheap enough
 * to run around every pass. */
uint64_t
lco_pass_instruction_multiset(const struct lco_program *program)
{
   uint64_t sum = 0;
   if (!program)
      return sum;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         uint64_t step = 0x9e3779b97f4a7c15ull;
         step ^= (uint64_t)b * 0x100000001b3ull;
         step ^= (uint64_t)instr->opcode * 0xc2b2ae3d27d4eb4full;
         step ^= (uint64_t)instr->num_defs * 0x165667b19e3779f9ull;
         step ^= (uint64_t)instr->num_srcs * 0x9e3779b185ebca87ull;
         step *= 0xff51afd7ed558ccdull;
         step ^= step >> 33;
         sum += step;
      }
   }
   return sum;
}

static bool
contract_fail(char *error, size_t size, const char *what)
{
   if (error && size)
      snprintf(error, size, "%s", what);
   return false;
}

/* Allocation resolves the encoded operands of every instruction. */
bool
lco_validate_physical_operands(const struct lco_program *program,
                               char *error, size_t size)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (lco_gate_selector(instr) >= LCO_PREDICATE_COUNT)
            return contract_fail(error, size, "unallocated instruction gate");
         for (unsigned k = 0; k < instr->num_defs + instr->num_srcs; ++k) {
            const struct lco_index index =
               k < instr->num_defs ? instr->defs[k]
                                   : instr->srcs[k - instr->num_defs];
            if (index.kind == LCO_INDEX_TEMP) {
               char what[96];
               snprintf(what, sizeof(what),
                        "block %zu instruction %zu still names temporary %u",
                        b, i, index.value);
               return contract_fail(error, size, what);
            }
         }
      }
   }
   return true;
}

bool
lco_validate_no_phis(const struct lco_program *program,
                     char *error, size_t size)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i)
         if (lco_opcode_infos[block->instructions[i]->opcode].is_phi ||
             block->instructions[i]->opcode == LCO_OPCODE_P_PHI_GATE) {
            char what[80];
            snprintf(what, sizeof(what), "block %zu instruction %zu still contains %s",
                     b, i, lco_opcode_infos[block->instructions[i]->opcode].name);
            return contract_fail(error, size, what);
         }
   }
   return true;
}

/* A zero domain is the encoding for "not narrowed": the packer fills in the
 * full domain (lco_check_domain(), 0xf).  A *nonzero* one must stay inside the
 * four classes the ISA defines - a bogus bit would wait for a class that does
 * not exist while missing the one that does. */
bool
lco_validate_check_domains(const struct lco_program *program,
                           char *error, size_t size)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->opcode == LCO_OPCODE_CHECK && instr->check_domain != 0 &&
             (instr->check_domain & ~0xfu) != 0) {
            char what[96];
            snprintf(what, sizeof(what),
                     "block %zu instruction %zu has domain 0x%x, not a set of"
                     " the four check classes",
                     b, i, instr->check_domain);
            return contract_fail(error, size, what);
         }
      }
   }
   return true;
}

/* lower-to-hw exists to remove the pseudo instructions; one left behind is a
 * selector or lowering gap, and the packer would either refuse it or encode
 * whatever the row happens to contain. */
static bool
no_pseudos(const struct lco_program *program,
           char *error, size_t size)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (info->is_pseudo) {
            char what[96];
            snprintf(what, sizeof(what),
                     "block %zu instruction %zu is the pseudo %s", b, i,
                     info->name);
            return contract_fail(error, size, what);
         }
      }
   }
   return true;
}

/* The IR spill's own contract: the store and the reload that reads it are an
 * ordinary memory hazard, so a wait has to sit between them.  The reload is
 * exactly the read that would return the slot's previous contents. */
bool
lco_validate_spill_waits(const struct lco_program *program,
                         char *error, size_t size)
{
   struct lco_block_wait_state *incoming = NULL;
   if (!lco_wait_model_compute_cfg(program, LCO_PENDING_SPILL_WRITES, &incoming))
      return contract_fail(error, size, "unable to analyze spill wait CFG");
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      uint8_t stores = incoming[b].in;
      uint8_t carried = stores;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->opcode == LCO_OPCODE_CHECK) {
            const uint8_t mask = lco_effective_check_domain(instr->check_domain);
            stores &= ~mask;
            carried &= ~mask;
            continue;
         }
         if (!instr->is_spill_access)
            continue;
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (stores & lco_prior_write_domains(info)) {
            char what[128];
            snprintf(what, sizeof(what),
                     "block %zu instruction %zu reloads a spill slot with no"
                     " wait after its store", b, i);
            const uint8_t missing = carried & lco_prior_write_domains(info);
            for (size_t pred = 0; missing && pred < program->block_count; ++pred) {
               uint32_t successors[2];
               if ((incoming[pred].out & missing) &&
                   lco_block_successors(program, pred, successors) &&
                   (successors[0] == b || successors[1] == b)) {
                  snprintf(what, sizeof(what),
                           "spill reload at block %zu instruction %zu reached by "
                           "%zu -> %zu with pending domain %#x",
                           b, i, pred, b, incoming[pred].out & missing);
                  break;
               }
            }
            lco_free(incoming);
            return contract_fail(error, size, what);
         }
         if (info->mem_kind & LCO_MEM_WRITE)
            stores |= lco_check_class_for_format(info->format);
      }
   }
   lco_free(incoming);
   return true;
}

bool
lco_validate_lowered_operands(const struct lco_program *program,
                              char *error, size_t size)
{
   return no_pseudos(program, error, size) &&
          lco_validate_physical_operands(program, error, size);
}
