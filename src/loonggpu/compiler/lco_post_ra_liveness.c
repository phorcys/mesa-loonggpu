/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_post_ra_liveness.h"

#include "lco_cfg.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LCO_LIVENESS_WORDS ((LCO_POST_RA_REG_SLOTS + 63u) / 64u)

struct lco_post_ra_block_facts {
   /* Registers the block reads before it redefines them. */
   uint64_t use[LCO_LIVENESS_WORDS];
   /* Registers the block redefines on every lane (a write with pj2 == 0). */
   uint64_t defined[LCO_LIVENESS_WORDS];
   uint64_t live_in[LCO_LIVENESS_WORDS];
};

struct lco_post_ra_liveness {
   const struct lco_program *program;
   struct lco_cfg cfg;
   struct lco_post_ra_block_facts *blocks;
   size_t block_count;
};

static unsigned
register_slot(struct lco_index index)
{
   if (index.kind != LCO_INDEX_FIXED ||
       index.reg_class >= LCO_REG_CLASS_COUNT || index.value >= 256)
      return UINT32_MAX;
   return (unsigned)index.reg_class * 256u + (unsigned)index.value;
}

static bool
slot_test(const uint64_t *set, unsigned slot)
{
   return (set[slot / 64u] >> (slot % 64u)) & 1u;
}

static void
slot_set(uint64_t *set, unsigned slot)
{
   set[slot / 64u] |= 1ull << (slot % 64u);
}

static bool
reads_register(const struct lco_instr *instr, struct lco_index reg)
{
   for (unsigned s = 0; s < instr->num_srcs; ++s)
      if (instr->srcs[s].kind == LCO_INDEX_FIXED &&
          instr->srcs[s].reg_class == reg.reg_class &&
          instr->srcs[s].value == reg.value)
         return true;
   return false;
}

static bool
writes_register(const struct lco_instr *instr, struct lco_index reg)
{
   for (unsigned d = 0; d < instr->num_defs; ++d)
      if (instr->defs[d].kind == LCO_INDEX_FIXED &&
          instr->defs[d].reg_class == reg.reg_class &&
          instr->defs[d].value == reg.value)
         return true;
   return false;
}

/* An SIO write reads its channel descriptor from the VGPR whose *number*
 * equals the channel slot - the hardware reads that register, not an operand.
 * Both the block facts and the forward "is this value still wanted" scan have
 * to see that read: without it the dead-copy sweep deletes every
 * "v<slot> = <descriptor>" staging move and the geometry stage stops producing
 * records.  A non-constant slot names a runtime register number, so every VGPR
 * has to be treated as read. */
bool
lco_post_ra_instr_reads_implicitly(const struct lco_instr *instr,
                                   struct lco_index reg)
{
   if (reg.kind != LCO_INDEX_FIXED || reg.reg_class != LCO_REG_VGPR)
      return false;
   unsigned slot_source;
   unsigned slots;
   switch (instr->opcode) {
   case LCO_OPCODE_SIOWRROT:
   case LCO_OPCODE_SIOWRROT_IMM:
      slot_source = 4;
      slots = 1;
      break;
   case LCO_OPCODE_SIOWRROT_IMM_C4:
      slot_source = 7;
      slots = 4;
      break;
   default:
      return false;
   }
   if (slot_source >= instr->num_srcs)
      return true;
   if (instr->srcs[slot_source].kind != LCO_INDEX_CONSTANT)
      return true;
   const unsigned slot = (unsigned)instr->srcs[slot_source].value;
   return (unsigned)reg.value >= slot && (unsigned)reg.value < slot + slots;
}

static void
collect_sio_slot_uses(const struct lco_instr *instr, const uint64_t *defined,
                      uint64_t *use)
{
   for (unsigned v = 0; v < 256; ++v) {
      const struct lco_index reg = {
         .kind = LCO_INDEX_FIXED,
         .reg_class = LCO_REG_VGPR,
         .value = v,
      };
      if (!lco_post_ra_instr_reads_implicitly(instr, reg))
         continue;
      const unsigned slot = register_slot(reg);
      if (slot != UINT32_MAX && !slot_test(defined, slot))
         slot_set(use, slot);
   }
}

/* Upward-exposed uses and full definitions of one block. */
static void
collect_block_facts(const struct lco_block *block,
                    struct lco_post_ra_block_facts *facts)
{
   uint64_t defined[LCO_LIVENESS_WORDS] = {0};
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      /* The selector word is a read of that lane-mask register: an install into
       * p1 is live exactly while an instruction selects slot 1, and the pass
       * that removes a dead install would otherwise take it for garbage.
       *
       * The execution domain says whether an instruction is gated at all: an
       * ungated one leaves pj2 at its zero default, which is also slot 0's
       * number, so the selector alone cannot tell "runs under p0" from "runs
       * under nothing". */
      if (instr->exec_domain.kind != LCO_INDEX_UNDEF &&
          instr->pj2 < LCO_PREDICATE_COUNT) {
         const unsigned slot =
            register_slot(lco_fixed(LCO_REG_LANE_MASK,
                                    LCO_PREDICATE_BASE + instr->pj2));
         if (slot != UINT32_MAX && !slot_test(defined, slot))
            slot_set(facts->use, slot);
      }
      for (unsigned s = 0; s < instr->num_srcs; ++s) {
         const unsigned slot = register_slot(instr->srcs[s]);
         if (slot != UINT32_MAX && !slot_test(defined, slot))
            slot_set(facts->use, slot);
      }
      collect_sio_slot_uses(instr, defined, facts->use);
      for (unsigned d = 0; d < instr->num_defs; ++d) {
         const unsigned slot = register_slot(instr->defs[d]);
         if (slot == UINT32_MAX)
            continue;
         /* A masked write leaves the previous value on the lanes the mask
          * excludes, so it is not a definition of the whole register. */
         if (instr->pj2 != 0)
            continue;
         slot_set(defined, slot);
         slot_set(facts->defined, slot);
      }
   }
}

static void
merge_successors(const struct lco_post_ra_liveness *liveness, size_t block,
                 uint64_t *live_out)
{
   const struct lco_cfg *cfg = &liveness->cfg;
   for (unsigned slot = 0; slot < 2; ++slot) {
      const uint32_t successor = cfg->succ[slot][block];
      if (successor == UINT32_MAX || successor >= liveness->block_count)
         continue;
      const uint64_t *live_in = liveness->blocks[successor].live_in;
      for (unsigned w = 0; w < LCO_LIVENESS_WORDS; ++w)
         live_out[w] |= live_in[w];
   }
}

bool
lco_post_ra_liveness_build(const struct lco_program *program,
                           struct lco_post_ra_liveness **out, char *error,
                           size_t error_size)
{
   if (!program || !out) {
      if (error && error_size)
         snprintf(error, error_size, "no program");
      return false;
   }
   *out = NULL;

   struct lco_post_ra_liveness *liveness = calloc(1, sizeof(*liveness));
   if (!liveness) {
      if (error && error_size)
         snprintf(error, error_size, "out of memory");
      return false;
   }
   liveness->program = program;
   liveness->block_count = program->block_count;
   if (!lco_cfg_build(program, &liveness->cfg)) {
      if (error && error_size)
         snprintf(error, error_size, "out of memory building the CFG");
      free(liveness);
      return false;
   }
   liveness->blocks = calloc(program->block_count ? program->block_count : 1,
                             sizeof(*liveness->blocks));
   if (!liveness->blocks) {
      lco_cfg_finish(&liveness->cfg);
      free(liveness);
      if (error && error_size)
         snprintf(error, error_size, "out of memory");
      return false;
   }

   for (size_t b = 0; b < program->block_count; ++b)
      collect_block_facts(program->blocks[b], &liveness->blocks[b]);

   /* live_in[b] = use[b] | (live_out[b] & ~defined[b]), with
    * live_out[b] = union of live_in over the successors.  live_in only grows,
    * so the iteration terminates; a graph that needs more rounds than it has
    * blocks plus one is a bug in the transfer, and the caller must not trust
    * the result. */
   for (size_t round = 0; round <= program->block_count + 1; ++round) {
      bool changed = false;
      for (size_t b = 0; b < program->block_count; ++b) {
         struct lco_post_ra_block_facts *facts = &liveness->blocks[b];
         uint64_t live_out[LCO_LIVENESS_WORDS] = {0};
         merge_successors(liveness, b, live_out);
         for (unsigned w = 0; w < LCO_LIVENESS_WORDS; ++w) {
            const uint64_t next =
               facts->use[w] | (live_out[w] & ~facts->defined[w]);
            if (next != facts->live_in[w]) {
               facts->live_in[w] = next;
               changed = true;
            }
         }
      }
      if (!changed) {
         *out = liveness;
         return true;
      }
   }

   lco_post_ra_liveness_finish(liveness);
   if (error && error_size)
      snprintf(error, error_size, "liveness did not converge");
   return false;
}

void
lco_post_ra_liveness_finish(struct lco_post_ra_liveness *liveness)
{
   if (!liveness)
      return;
   lco_cfg_finish(&liveness->cfg);
   free(liveness->blocks);
   free(liveness);
}

bool
lco_post_ra_liveness_reg_is_dead_after(
   const struct lco_post_ra_liveness *liveness, size_t block, size_t instr,
   struct lco_index reg)
{
   if (!liveness || block >= liveness->block_count)
      return false;
   const unsigned slot = register_slot(reg);
   if (slot == UINT32_MAX)
      return false;

   const struct lco_block *current = liveness->program->blocks[block];
   for (size_t i = instr + 1; i < current->instruction_count; ++i) {
      const struct lco_instr *next = current->instructions[i];
      /* Selecting the register as the instruction's lane mask reads it, the
       * same way collect_block_facts() counts it. */
      if (reg.reg_class == LCO_REG_LANE_MASK &&
          next->exec_domain.kind != LCO_INDEX_UNDEF &&
          next->pj2 < LCO_PREDICATE_COUNT &&
          LCO_PREDICATE_BASE + (uint32_t)next->pj2 == reg.value)
         return false;
      if (reads_register(next, reg))
         return false;
      if (lco_post_ra_instr_reads_implicitly(next, reg))
         return false;
      /* An unmasked write redefines the register on every lane, so nothing
       * after it can observe the old value.  A masked write does not: the
       * lanes outside the mask still hold it. */
      if (writes_register(next, reg) && next->pj2 == 0)
         return true;
   }

   /* Whatever the block did not redefine flows into its successors. */
   uint64_t live_out[LCO_LIVENESS_WORDS] = {0};
   merge_successors(liveness, block, live_out);
   return !slot_test(live_out, slot);
}
