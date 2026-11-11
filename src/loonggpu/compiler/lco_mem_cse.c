/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Share dominating loads of immutable ABI records. Ordinary memory reads
 * can observe writes on other CFG paths or from other invocations. Only the
 * selector knows which address windows the driver reserves for the shader. */
#include "lco_cfg.h"
#include "lco_effects.h"
#include "lco_flags.h"
#include "lco_liveness.h"
#include "lco_passes.h"

#include <stdlib.h>

#include "lco_alloc_override.h"

/* Whether the entry's definition is still needed after this position.  When it
 * is, folding a use here adds no live range at all: the value is already live,
 * so the fold is free however far away the representative sits.  Otherwise the
 * fold keeps the value alive longer, and the block has to have room for it -
 * the same trade value numbering makes, and the reason this pass needs a
 * budget. */
static bool
still_live_after(const struct lco_live_ranges *ranges, uint32_t temp,
                 uint32_t block, uint32_t instr)
{
   if (!ranges || !ranges->resolvable || temp >= ranges->temp_count)
      return false;
   for (uint32_t r = 0; r < ranges->count[temp]; ++r) {
      const struct lco_live_range *range =
         &ranges->ranges[ranges->start[temp] + r];
      if (range->end_block > block ||
          (range->end_block == block && range->end_instr > instr))
         return true;
   }
   return false;
}

struct root_cse {
   const struct lco_instr **entries;
   size_t count;
   size_t capacity;
   unsigned folded;
   bool sgpr_written[UINT8_MAX + 1];
   bool *pinned;
};

static bool
stable_record(const struct lco_instr *instr, const struct root_cse *cse,
              const struct lco_live_ranges *ranges)
{
   if (!instr->is_invariant_load || instr->opcode != LCO_OPCODE_LOAD_S_FLAT_W4 ||
       instr->num_srcs != 3 || instr->num_defs != 4 || lco_gate_selector(instr) ||
       instr->srcs[2].kind != LCO_INDEX_CONSTANT)
      return false;
   for (unsigned d = 0; d < instr->num_defs; ++d) {
      const struct lco_index def = instr->defs[d];
      if (def.kind != LCO_INDEX_TEMP || def.reg_class != LCO_REG_SGPR ||
          def.value >= ranges->temp_count || ranges->count[def.value] != 1 ||
          cse->pinned[def.value])
         return false;
   }
   const struct lco_index lo = instr->srcs[0], hi = instr->srcs[1];
   if (lo.reg_class != LCO_REG_SGPR || hi.reg_class != LCO_REG_SGPR ||
       lo.modifiers || hi.modifiers || instr->srcs[2].modifiers || lo.kind != hi.kind)
      return false;
   if (lo.kind == LCO_INDEX_FIXED)
      return lo.value <= UINT8_MAX && hi.value <= UINT8_MAX &&
             !cse->sgpr_written[lo.value] && !cse->sgpr_written[hi.value];
   if (lo.kind == LCO_INDEX_TEMP) {
      /* The table address must be the same pair from a dominating immutable
       * fetch, including on a loop backedge. An arbitrary pair of SSA names
       * can denote a different address on the next iteration. */
      for (size_t i = 0; i < cse->count; ++i) {
         const struct lco_instr *root = cse->entries[i];
         if (root->defs[0].value == lo.value && root->defs[1].value == hi.value)
            return true;
      }
   }
   return false;
}

static bool
root_visit(struct lco_program *program, uint32_t block, const uint32_t *children,
           const uint32_t *children_start, struct root_cse *cse,
           const struct lco_live_ranges *ranges, unsigned max_demand,
           struct lco_defuse *def_use)
{
   const size_t mark = cse->count;
   struct lco_block *blk = program->blocks[block];
   for (size_t i = 0; i < blk->instruction_count;) {
      struct lco_instr *instr = blk->instructions[i];
      if (!stable_record(instr, cse, ranges)) {
         ++i;
         continue;
      }
      const struct lco_instr *found = NULL;
      for (size_t e = 0; e < cse->count; ++e) {
         const struct lco_instr *entry = cse->entries[e];
         if (entry->srcs[0].kind == instr->srcs[0].kind &&
             entry->srcs[0].value == instr->srcs[0].value &&
             entry->srcs[1].value == instr->srcs[1].value &&
             entry->srcs[2].value == instr->srcs[2].value) {
            found = entry;
            break;
         }
      }
      if (!found) {
         if (cse->count == cse->capacity) {
            size_t capacity = cse->capacity ? cse->capacity * 2 : 16;
            const struct lco_instr **grown =
               realloc(cse->entries, capacity * sizeof(*grown));
            if (!grown)
               return false;
            cse->entries = grown;
            cse->capacity = capacity;
         }
         cse->entries[cse->count++] = instr;
         ++i;
         continue;
      }
      /* A fold that only keeps an already-live value alive is free; any
       * other fold extends a live range and has to fit the block budget. */
      unsigned extended = 0;
      for (unsigned d = 0; d < found->num_defs; ++d)
         extended += !still_live_after(ranges, found->defs[d].value, block, i);
      const bool demand_ok =
         lco_live_ranges_block_demand(ranges, block) + extended <= max_demand;
      if (extended && !demand_ok) {
         ++i;
         continue;
      }
      for (unsigned d = 0; d < instr->num_defs; ++d)
         lco_defuse_replace(def_use, instr->defs[d], found->defs[d]);
      lco_defuse_forget(def_use, instr);
      lco_block_remove_instr_at(blk, i);
      free(instr);
      ++cse->folded;
   }

   for (uint32_t c = children_start[block]; c < children_start[block + 1]; ++c)
      if (!root_visit(program, children[c], children, children_start, cse,
                     ranges, max_demand, def_use))
         return false;

   cse->count = mark;
   return true;
}

bool
lco_cse_pure_loads(struct lco_program *program)
{
   if (!program || program->block_count == 0)
      return true;

   struct lco_cfg cfg;
   if (!lco_cfg_build(program, &cfg)) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return false;
   }
   if (!cfg.resolvable) {
      lco_cfg_finish(&cfg);
      program->failure = LCO_FAILURE_INVALID_IR;
      return false;
   }
   struct root_cse cse = {0};
   size_t records = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         records += instr->is_invariant_load;
         for (unsigned d = 0; d < lco_instr_write_count(instr); ++d) {
            const struct lco_index def = lco_instr_write_operand(instr, d);
            if (def.kind == LCO_INDEX_FIXED && lco_storage_class(def) == LCO_REG_SGPR &&
                def.value <= UINT8_MAX)
               cse.sgpr_written[def.value] = true;
         }
      }
   }
   if (records < 2) {
      lco_cfg_finish(&cfg);
      return true;
   }
   bool ok = lco_cfg_compute_dom_children(&cfg);
   const struct lco_live_ranges *ranges = lco_program_live_ranges(program);
   struct lco_defuse def_use = {0};
   cse.pinned = calloc(MAX2(1, program->next_temp), sizeof(*cse.pinned));
   ok = ok && cse.pinned && ranges && ranges->resolvable && lco_defuse_build(&def_use, program);
   /* The use index rewrites ordinary inputs. Gate fields live outside it,
    * and redirecting a destructive carry input would also redirect a write. */
   for (size_t b = 0; ok && b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      const struct lco_index exits[] = {block->exit_gate, block->exit_coverage};
      for (unsigned e = 0; e < ARRAY_SIZE(exits); ++e)
         if (exits[e].kind == LCO_INDEX_TEMP && exits[e].value < program->next_temp)
            cse.pinned[exits[e].value] = true;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->gate.kind == LCO_INDEX_TEMP && instr->gate.value < program->next_temp)
            cse.pinned[instr->gate.value] = true;
         if (lco_instr_writes_carry(instr) && instr->srcs[2].kind == LCO_INDEX_TEMP &&
             instr->srcs[2].value < program->next_temp)
            cse.pinned[instr->srcs[2].value] = true;
      }
   }
   const char *demand_env = lco_flag_value(LCO_FLAG_LOAD_CSE_MAX_DEMAND);
   unsigned max_demand = demand_env ? (unsigned)strtoul(demand_env, NULL, 10)
                                   : 200;
   if (!max_demand)
      max_demand = 200;
   if (ok)
      ok = root_visit(program, 0, cfg.children, cfg.child_start, &cse, ranges,
                      max_demand, &def_use);
   lco_defuse_finish(&def_use);
   free(cse.pinned);
   free(cse.entries);
   lco_cfg_finish(&cfg);
   if (cse.folded)
      lco_program_invalidate_live_ranges(program);
   if (!ok) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return false;
   }
   if (cse.folded && lco_flag_value(LCO_FLAG_VN_STATS))
      fprintf(stderr, "root-load: folded %u duplicate fetch(es)%c", cse.folded,
              10);
   return true;
}
