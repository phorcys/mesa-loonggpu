/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_post_ra_liveness.h"

#include "lco_cfg.h"
#include "lco_effects.h"
#include "lco_ra_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LCO_LIVENESS_WORDS ((LCO_POST_RA_REG_SLOTS + 63u) / 64u)

struct lco_post_ra_block_facts {
   /* Registers the block reads before it redefines them. */
   uint64_t use[LCO_LIVENESS_WORDS];
   /* Registers the block redefines with an ungated write. */
   uint64_t defined[LCO_LIVENESS_WORDS];
   uint64_t live_in[LCO_LIVENESS_WORDS];
};

struct lco_post_ra_liveness {
   const struct lco_program *program;
   struct lco_cfg cfg;
   struct lco_post_ra_block_facts *blocks;
   size_t block_count;
};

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
      if (lco_post_ra_same_register(instr->srcs[s], reg))
         return true;
   return false;
}

static bool
writes_register(const struct lco_instr *instr, struct lco_index reg)
{
   for (unsigned d = 0; d < lco_instr_write_count(instr); ++d)
      if (lco_post_ra_same_register(lco_instr_write_operand(instr, d), reg))
         return true;
   return false;
}

/* Pseudos can carry a fixed gate before they are lowered to a machine row.
 * lco_instr_physical_gate() deliberately reports only encoded PJ2 fields, so
 * post-RA cleanup needs the effective selector for the remaining gated
 * pseudos as well. */
static int
effective_gate(const struct lco_instr *instr)
{
   const int physical = lco_instr_physical_gate(instr);
   if (physical >= 0)
      return physical;
   const unsigned selector = lco_gate_selector(instr);
   return selector < LCO_PREDICATE_COUNT ? (int)selector : -1;
}

bool
lco_post_ra_instr_reads_implicitly(const struct lco_instr *instr,
                                   struct lco_index reg)
{
   if (reg.kind != LCO_INDEX_FIXED)
      return false;
   if (reg.reg_class == LCO_REG_SCC)
      return lco_instr_reads_carry_implicitly(instr);
   if (lco_storage_class(reg) == LCO_REG_SGPR) {
      for (unsigned s = 0; s < instr->num_srcs; ++s) {
         const struct lco_index base = instr->srcs[s];
         const unsigned width = lco_descriptor_width(instr, s);
         if (base.kind == LCO_INDEX_FIXED && lco_storage_class(base) == LCO_REG_SGPR &&
             reg.value > base.value && reg.value - base.value < width)
            return true;
      }
      return false;
   }
   const int sio = lco_sio_descriptor_vgpr(instr);
   return reg.reg_class == LCO_REG_VGPR && sio >= 0 && reg.value == (unsigned)sio;
}

/* Upward-exposed uses and full definitions of one block. */
static void
collect_block_facts(const struct lco_block *block, size_t first,
                    struct lco_post_ra_block_facts *facts)
{
   uint64_t defined[LCO_LIVENESS_WORDS] = {0};
   for (size_t i = first; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      unsigned masks = lco_instr_predicate_reads(instr);
      while (masks) {
         unsigned reg = u_bit_scan(&masks);
         unsigned slot = lco_post_ra_reg_slot(lco_fixed(LCO_REG_LANE_MASK,
                                                       LCO_PREDICATE_BASE + reg));
         if (!slot_test(defined, slot))
            slot_set(facts->use, slot);
      }
      for (unsigned s = 0; s < instr->num_srcs; ++s) {
         struct lco_index reg = lco_instr_read_operand(instr, s);
         const unsigned width = MAX2(1, lco_descriptor_width(instr, s));
         for (unsigned word = 0; word < width; ++word, ++reg.value) {
            const unsigned slot = lco_post_ra_reg_slot(reg);
            if (slot != UINT32_MAX && !slot_test(defined, slot))
               slot_set(facts->use, slot);
         }
      }
      const unsigned scc = lco_post_ra_reg_slot(lco_scc());
      if (lco_instr_reads_carry_implicitly(instr) && !slot_test(defined, scc))
         slot_set(facts->use, scc);
      if (lco_opcode_infos[instr->opcode].scc_clobber) {
         slot_set(defined, scc);
         slot_set(facts->defined, scc);
      }
      for (unsigned d = 0; d < lco_instr_write_count(instr); ++d) {
         const unsigned slot =
            lco_post_ra_reg_slot(lco_instr_write_operand(instr, d));
         if (slot == UINT32_MAX)
            continue;
         /* Excluded lanes retain their old value. Before phi destruction,
          * keep incoming words exposed across all simultaneous parameters. */
         if (lco_instr_accepts_gate(instr) || lco_opcode_infos[instr->opcode].is_phi)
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
      collect_block_facts(program->blocks[b], 0, &liveness->blocks[b]);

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

bool
lco_post_ra_mark_live_before(const struct lco_program *program, size_t block, size_t at,
                            bool *sgpr, bool *vgpr)
{
   struct lco_post_ra_liveness *live;
   if (!lco_post_ra_liveness_build(program, &live, NULL, 0))
      return false;
   struct lco_post_ra_block_facts suffix = {0};
   uint64_t out[LCO_LIVENESS_WORDS] = {0};
   collect_block_facts(program->blocks[block], at, &suffix);
   merge_successors(live, block, out);
   for (unsigned w = 0; w < LCO_LIVENESS_WORDS; ++w)
      out[w] = suffix.use[w] | (out[w] & ~suffix.defined[w]);
   for (unsigned r = 0; r < LCO_ABI_ORDINARY_SGPR_COUNT; ++r)
      sgpr[r] |= slot_test(out, lco_post_ra_reg_slot(lco_fixed(LCO_REG_SGPR, r)));
   for (unsigned r = 0; r < LCO_ABI_VISIBLE_VGPR_COUNT; ++r)
      vgpr[r] |= slot_test(out, lco_post_ra_reg_slot(lco_fixed(LCO_REG_VGPR, r)));
   lco_post_ra_liveness_finish(live);
   return true;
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
   const unsigned slot = lco_post_ra_reg_slot(reg);
   if (slot == UINT32_MAX)
      return false;

   const struct lco_block *current = liveness->program->blocks[block];
   unsigned overwritten_lanes = 0;
   for (size_t i = instr + 1; i < current->instruction_count; ++i) {
      const struct lco_instr *next = current->instructions[i];
      /* Selecting the register as the instruction's lane mask reads it, the
       * same way collect_block_facts() counts it. */
      if (lco_instr_predicate_reads(next) & lco_fixed_predicate_bit(reg))
         return false;
      const int gate = effective_gate(next);
      const unsigned lanes = gate < 0 ? 0 : 1u << gate;
      /* A store or lane-local move only consumes the selected source lanes.
       * Their last same-version write supplies those values, regardless of
       * what a gated write does to the other lanes. Cross-lane operations
       * and implicit operands still require the original value. */
      const bool selected_only = (next->opcode == LCO_OPCODE_V_MOV_B32 &&
                                  !lco_tp4_prefix_block(liveness->program, current, i)) ||
                                 lco_opcode_infos[next->opcode].mem_kind == LCO_MEM_WRITE;
      const bool covered_use = reg.reg_class == LCO_REG_VGPR && selected_only &&
                               (overwritten_lanes & lanes);
      if (reads_register(next, reg) && !covered_use)
         return false;
      if (lco_post_ra_instr_reads_implicitly(next, reg))
         return false;
      if (reg.reg_class == LCO_REG_SCC && lco_opcode_infos[next->opcode].scc_clobber)
         return true;
      if (writes_register(next, reg)) {
         if (gate < 0)
            return true;
         overwritten_lanes |= lanes;
      }
      overwritten_lanes &= ~lco_instr_predicate_writes(next);
   }

   /* Whatever the block did not redefine flows into its successors. */
   uint64_t live_out[LCO_LIVENESS_WORDS] = {0};
   merge_successors(liveness, block, live_out);
   return !slot_test(live_out, slot);
}
