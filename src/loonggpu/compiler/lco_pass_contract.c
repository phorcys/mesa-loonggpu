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

#include <stdio.h>
#include <string.h>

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
contract_fail(char *error, size_t size, const char *pass, const char *what)
{
   if (error && size)
      snprintf(error, size, "%s postcondition: %s", pass, what);
   return false;
}

/* Every operand is a physical location or a constant.  This is what makes the
 * IR carry only physical positions, and the three passes below all promise
 * it. */
static bool
operands_are_physical(const struct lco_program *program, const char *pass,
                      char *error, size_t size)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned k = 0; k < instr->num_defs + instr->num_srcs; ++k) {
            const struct lco_index index =
               k < instr->num_defs ? instr->defs[k]
                                   : instr->srcs[k - instr->num_defs];
            if (index.kind == LCO_INDEX_TEMP) {
               char what[96];
               snprintf(what, sizeof(what),
                        "block %zu instruction %zu still names temporary %u",
                        b, i, index.value);
               return contract_fail(error, size, pass, what);
            }
         }
      }
   }
   return true;
}

static bool
no_phis(const struct lco_program *program, const char *pass, char *error,
        size_t size)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i)
         if (block->instructions[i]->opcode == LCO_OPCODE_P_PHI) {
            char what[80];
            snprintf(what, sizeof(what), "block %zu instruction %zu is a phi",
                     b, i);
            return contract_fail(error, size, pass, what);
         }
   }
   return true;
}

/* A zero domain is the encoding for "not narrowed": the packer fills in the
 * full domain (lco_check_domain(), 0xf).  A *nonzero* one must stay inside the
 * four classes the ISA defines - a bogus bit would wait for a class that does
 * not exist while missing the one that does. */
static bool
check_domains_are_isa_classes(const struct lco_program *program,
                              const char *pass, char *error, size_t size)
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
            return contract_fail(error, size, pass, what);
         }
      }
   }
   return true;
}

/* lower-to-hw exists to remove the pseudo instructions; one left behind is a
 * selector or lowering gap, and the packer would either refuse it or encode
 * whatever the row happens to contain. */
static bool
no_pseudos(const struct lco_program *program, const char *pass, char *error,
           size_t size)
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
            return contract_fail(error, size, pass, what);
         }
      }
   }
   return true;
}

/* The IR spill's own contract: the store and the reload that reads it are an
 * ordinary memory hazard, so a wait has to sit between them.  The reload is
 * exactly the read that would return the slot's previous contents. */
static bool
spill_accesses_are_drained(const struct lco_program *program, const char *pass,
                           char *error, size_t size)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      bool store_pending = false;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->opcode == LCO_OPCODE_CHECK) {
            store_pending = false;
            continue;
         }
         if (!instr->is_spill_access)
            continue;
         /* The shared-memory row is one format for both directions, so the
          * format cannot tell a store from a reload; the mnemonic can, and the
          * spill only builds these four rows. */
         const char *mnemonic = lco_opcode_infos[instr->opcode].name;
         if (!strncmp(mnemonic, "store_", 6)) {
            store_pending = true;
            continue;
         }
         if (store_pending) {
            char what[128];
            snprintf(what, sizeof(what),
                     "block %zu instruction %zu reloads a spill slot with no"
                     " wait after its store",
                     b, i);
            return contract_fail(error, size, pass, what);
         }
      }
   }
   return true;
}

/* What each pass promises, as a table rather than an if-chain, so that every
 * pass has an entry by construction: either a check the runner runs, the
 * permutation check, or a written reason why this pass has no machine-checkable
 * guarantee.  A pass with nothing to state is a decision someone made, and it
 * says so here; a pass added to the pipeline without an entry fails
 * test_every_pass_declares_a_contract. */
typedef bool (*lco_contract_check)(const struct lco_program *program,
                                   const char *pass, char *error, size_t size);

enum lco_contract_kind {
   /* The runner calls the check. */
   LCO_CONTRACT_CHECKED,
   /* The runner compares the per-block instruction multiset around the pass. */
   LCO_CONTRACT_PERMUTATION,
   /* Nothing to check; the note says why. */
   LCO_CONTRACT_NONE,
};

struct lco_contract {
   const char *pass;
   enum lco_contract_kind kind;
   lco_contract_check check;
   const char *note;
};

static bool
no_pseudos_and_physical(const struct lco_program *program, const char *pass,
                        char *error, size_t size)
{
   return no_pseudos(program, pass, error, size) &&
          operands_are_physical(program, pass, error, size);
}

static const struct lco_contract lco_contracts[] = {
   /* Phis exist between selection and lower-phis, and only there: the
    * optimizer may not see one, and the phi web pass removes the ones the
    * lowerer could not fold. */
   { "lower-phis", LCO_CONTRACT_CHECKED, no_phis, NULL },
   { "optimize", LCO_CONTRACT_CHECKED, no_phis, NULL },
   /* What a wait drains has to be a set of the four ISA classes, or the packer
    * encodes a domain the hardware does not have. */
   { "waitcnt", LCO_CONTRACT_CHECKED, check_domains_are_isa_classes, NULL },
   { "waitcnt-late", LCO_CONTRACT_CHECKED, check_domains_are_isa_classes, NULL },
   /* The allocation boundary: from here on a value is a place in the register
    * file, which is what ssa-elim and the post-RA optimiser consume. */
   { "regalloc", LCO_CONTRACT_CHECKED, operands_are_physical, NULL },
   { "ssa-elim", LCO_CONTRACT_CHECKED, operands_are_physical, NULL },
   { "post-ra", LCO_CONTRACT_CHECKED, operands_are_physical, NULL },
   { "lower", LCO_CONTRACT_CHECKED, no_pseudos_and_physical, NULL },
   { "schedule", LCO_CONTRACT_PERMUTATION, NULL, NULL },
   { "schedule-post-ra", LCO_CONTRACT_PERMUTATION, NULL, NULL },
   { "mark-uniform", LCO_CONTRACT_NONE, NULL,
     "it fills in operand uniformity, and no later pass relies on a particular "
     "value being present: an operand left unknown simply schedules as if it "
     "were divergent" },
   { "exec-mask", LCO_CONTRACT_NONE, NULL,
     "it rewrites execution masks and domains; the structural side is what "
     "lco_validate_program checks at every boundary, and the semantic side is "
     "covered by the mask tests" },
   { "carry-gate", LCO_CONTRACT_NONE, NULL,
     "the fold deletes instructions, so the only property worth checking is that "
     "no read lost its definition - which is exactly what lco_validate_program "
     "checks at every boundary, and the isel tests pin the fold itself" },
   { "rematerialize", LCO_CONTRACT_NONE, NULL,
     "it replaces a use with a recomputation; the validator already covers the "
     "one property that matters here - every read has a definition" },
   { "lane-spill", LCO_CONTRACT_NONE, NULL,
     "it parks masks in the lane spill slots; the ordering the hardware needs is "
     "the hazard verifier's subject, and the verifier runs on the final code" },
   { "ir-spill", LCO_CONTRACT_CHECKED, spill_accesses_are_drained, NULL },
   { "verify-hazards", LCO_CONTRACT_NONE, NULL,
     "it reads the program and fails on a hazard; a successful run leaves the "
     "program unchanged, which the permutation check would say of any pass but "
     "buys nothing here" },
   /* The layout pass drops the branches that become fall-through, so a block may
    * legitimately end in a non-terminator (or be empty) after it.  Whether the
    * result is encodable is the packer's question, and it reports it. */
   { "layout", LCO_CONTRACT_NONE, NULL,
     "it lays blocks out and drops fall-through branches, so a block may end in "
     "a non-terminator or be empty; encodability is the packer's report" },
};

/* The entry a pass declared, or NULL when it declared none. */
const struct lco_contract *
lco_pass_contract_for(const char *pass)
{
   if (!pass)
      return NULL;
   for (size_t i = 0; i < sizeof(lco_contracts) / sizeof(lco_contracts[0]); ++i)
      if (!strcmp(lco_contracts[i].pass, pass))
         return &lco_contracts[i];
   return NULL;
}

size_t
lco_pass_contract_count(void)
{
   return sizeof(lco_contracts) / sizeof(lco_contracts[0]);
}

const char *
lco_pass_contract_name(size_t index)
{
   return index < lco_pass_contract_count() ? lco_contracts[index].pass : NULL;
}

const char *
lco_pass_contract_note(const char *pass)
{
   const struct lco_contract *entry = lco_pass_contract_for(pass);
   return entry ? entry->note : NULL;
}

bool
lco_pass_postcondition(const char *pass, const struct lco_program *program,
                       char *error, size_t error_size)
{
   if (!pass || !program)
      return true;
   const struct lco_contract *entry = lco_pass_contract_for(pass);
   if (!entry) {
      /* A pass with no entry is a gap in the table, not a runtime failure: the
       * contract test is where that shows up. */
      return true;
   }
   switch (entry->kind) {
   case LCO_CONTRACT_CHECKED:
      return entry->check ? entry->check(program, pass, error, error_size)
                          : true;
   case LCO_CONTRACT_PERMUTATION:
      /* The runner does this one: it snapshots the instruction multiset before
       * the pass and compares after. */
      return true;
   case LCO_CONTRACT_NONE:
   default:
      return true;
   }
}

