/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */
#include "lco_builder.h"
#include "lco_effects.h"
#include "lco_liveness.h"
#include "lco_ra_internal.h"
#include "lco_ra_place.h"
#include "lco_resource_ssa.h"

#include <stdlib.h>
#include "lco_alloc_override.h"

struct condition_range {
   size_t split, split_block;
   struct lco_index home;
   bool conflicts, restore;
};

struct condition_use {
   struct lco_instr *instr;
   unsigned slot;
   struct lco_index original;
};

struct condition_save {
   struct lco_block *block;
   struct lco_index condition;
   size_t at;
   bool restore;
   unsigned inserted;
};

struct lco_condition_plan {
   bool *selected;
   struct condition_range *ranges;
   struct condition_use *uses;
   struct condition_save *saves;
   size_t use_count, save_count;
};

static int
save_order(const void *left, const void *right)
{
   const struct condition_save *a = left, *b = right;
   if (a->block->index != b->block->index)
      return a->block->index < b->block->index ? -1 : 1;
   return a->at > b->at ? -1 : a->at < b->at;
}

static enum lco_failure_reason
plan_conflicts(const struct lco_program *program, const struct lco_cfg *cfg,
               const struct lco_liveness *live, const struct lco_live_ranges *intervals,
               struct lco_condition_plan *plan, char *error, size_t error_size)
{
   const uint32_t temps = program->next_temp;
   enum lco_failure_reason failure = LCO_FAILURE_NONE;
   struct condition_range *ranges = plan->ranges = calloc(MAX2(temps, 1), sizeof(*ranges));
   struct lco_resource_live *raw = calloc(cfg->block_count, sizeof(*raw));
   struct lco_block_clobbers *writes = calloc(cfg->block_count, sizeof(*writes));
   bool *lost = calloc(cfg->block_count, sizeof(*lost));
   size_t named_defs = 0, named_reads = 0;
   if (!ranges || !raw || !writes || !lost)
      goto oom;
   for (size_t b = 0; b < cfg->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      writes[b].first = writes[b].last = SIZE_MAX;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *ins = block->instructions[i];
         if (lco_instr_defines_scc(ins)) {
            if (writes[b].first == SIZE_MAX) {
               writes[b].first = i;
               writes[b].restore_first = lco_instr_reads_fixed_scc(ins);
            }
            writes[b].last = i;
         }
         for (unsigned k = 0; k < ins->num_srcs; ++k)
            named_reads += ins->srcs[k].kind == LCO_INDEX_TEMP && ins->srcs[k].reg_class == LCO_REG_SCC;
      }
   }
   for (uint32_t t = 0; t < temps; ++t) {
      if (!plan->selected[t])
         continue;
      if (intervals->count[t] != 1)
         goto invalid;
      const struct lco_live_range *interval = &intervals->ranges[intervals->start[t]];
      if (interval->reg_class != LCO_REG_SCC)
         goto invalid;
      ++named_defs;
   }
   plan->uses = calloc(MAX2(named_reads, 1), sizeof(*plan->uses));
   plan->saves = calloc(MAX2(named_defs, 1), sizeof(*plan->saves));
   if (!plan->uses || !plan->saves)
      goto oom;
   lco_fixed_resource_liveness(program, cfg, raw);
   /* Split at the last point in the defining block that dominates every
    * outgoing edge and still holds the comparison. This also shortens the
    * SGPR interval seen by ordinary placement. */
   for (size_t b = 0; b < cfg->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      size_t split = block->instruction_count;
      bool needed = (raw[b].out & (1u << LCO_RESOURCE_SCC)) != 0;
      bool restore = needed;
      for (size_t i = block->instruction_count; i-- > 0;) {
         struct lco_instr *ins = block->instructions[i];
         for (unsigned d = 0; d < ins->num_defs; ++d) {
            struct lco_index dst = ins->defs[d];
            if (dst.kind == LCO_INDEX_TEMP && dst.reg_class == LCO_REG_SCC) {
               if (dst.value >= temps)
                  goto invalid;
               ranges[dst.value].split = split;
               ranges[dst.value].restore = restore;
            }
         }
         needed = lco_instr_reads_fixed_scc(ins) || (needed && !lco_instr_defines_scc(ins));
         if (lco_instr_defines_scc(ins) || lco_opcode_infos[ins->opcode].is_terminator) {
            split = i;
            restore = needed;
         }
      }
   }
   /* Sink the transfer to a dominating clobber while its incoming SCC
    * still names this definition. The clobber kills the save's flag side
    * effect, so uses on a sibling path can keep their hardware condition. */
   for (uint32_t t = 0; t < temps; ++t) {
      struct condition_range *range = &ranges[t];
      if (!plan->selected[t])
         continue;
      const struct lco_live_range *interval = &intervals->ranges[intervals->start[t]];
      struct lco_split_site site = {interval->def_block, range->split, range->restore};
      if (!lco_live_range_plan_save(program, cfg, live, interval, t, writes, lost, &site, &range->conflicts))
         goto invalid;
      range->split_block = site.block;
      range->split = site.at;
      range->restore = site.restore;
   }
   for (size_t b = 0; b < cfg->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *ins = block->instructions[i];
         for (unsigned k = 0; k < ins->num_srcs; ++k) {
            struct lco_index src = ins->srcs[k];
            if (src.kind != LCO_INDEX_TEMP || src.reg_class != LCO_REG_SCC)
               continue;
            if (src.value >= temps)
               goto invalid;
            struct condition_range *range = &ranges[src.value];
            if (!range->conflicts || !lco_cfg_dominates(cfg, range->split_block, b) ||
                (range->split_block == b && i < range->split))
               continue;
            /* Only zero/nonzero consumers can interchange a named hardware
             * condition and the scalar compare's materialized true word. */
            if (src.modifiers || !((k == 0 && (ins->opcode == LCO_OPCODE_CB || ins->opcode == LCO_OPCODE_CZB)) ||
                (k == 2 && (ins->opcode == LCO_OPCODE_S_SELECT_B32 || ins->opcode == LCO_OPCODE_S_ADDC_U32 ||
                            ins->opcode == LCO_OPCODE_S_SUBB_U32))))
               goto invalid;
            plan->uses[plan->use_count++] = (struct condition_use){ins, k, src};
         }
      }
   }
   /* Go backwards so all definition positions continue to refer to the scan
    * above. Preserve the hardware writer when a fixed or implicit use needs
    * it, including along another outgoing edge. */
   for (size_t b = 0; b < cfg->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = block->instruction_count; i-- > 0;) {
         struct lco_instr *ins = block->instructions[i];
         struct lco_index dst = ins->defs[0];
         if (!ins->num_defs || dst.kind != LCO_INDEX_TEMP || dst.reg_class != LCO_REG_SCC ||
             !ranges[dst.value].conflicts)
            continue;
         struct condition_range *range = &ranges[dst.value];
         const struct lco_opcode_info *info = &lco_opcode_infos[ins->opcode];
         if (ins->num_defs != 1 || ins->num_srcs != 2 ||
             !(info->def_types[0] & LCO_OPERAND_SCC) ||
             (info->format != LCO_FORMAT_SOP_IMM_COMPARE && info->format != LCO_FORMAT_SOP2))
            goto invalid;
         plan->saves[plan->save_count++] = (struct condition_save){
            .block = program->blocks[range->split_block], .condition = dst, .at = range->split, .restore = range->restore,
         };
      }
   }
   qsort(plan->saves, plan->save_count, sizeof(*plan->saves), save_order);
   goto done;
invalid:
   if (error && error_size)
      snprintf(error, error_size, "SCC split requires a dominating condition and a scalar-compatible use");
   failure = LCO_FAILURE_INVALID_IR;
   goto done;
oom:
   failure = LCO_FAILURE_OUT_OF_MEMORY;
done:
   free(raw);
   free(writes);
   free(lost);
   return failure;
}

/* The plan uses original instruction positions and condition identities. Its
 * descending insertions keep later edits from shifting earlier positions. */
static enum lco_failure_reason
apply_condition_plan(struct lco_program *program, struct lco_condition_plan *plan,
                     char *error, size_t error_size)
{
   const uint32_t temps = program->next_temp;
   enum lco_failure_reason failure = LCO_FAILURE_INVALID_IR;
   for (size_t i = 0; i < plan->save_count; ++i) {
      struct condition_save *save = &plan->saves[i];
      struct lco_index home = lco_temp(program, LCO_REG_SGPR);
      plan->ranges[save->condition.value].home = home;
      struct lco_builder builder = lco_builder_init(program, save->block);
      struct lco_index srcs[] = {lco_constant(1), lco_constant(0), save->condition};
      if (lco_builder_insert_at(&builder, save->at, LCO_OPCODE_S_SELECT_B32, 1, &home, 3, srcs)) {
         ++save->inserted;
         if (save->restore) {
            struct lco_index scc = lco_scc();
            struct lco_index restore[] = {home, lco_constant(0)};
            if (lco_builder_insert_at(&builder, save->at + 1, LCO_OPCODE_S_CMP_IMM_NE_U32,
                                      1, &scc, 2, restore))
               ++save->inserted;
         }
      }
      if (builder.error != LCO_BUILDER_SUCCESS) {
         if (builder.error == LCO_BUILDER_OUT_OF_MEMORY)
            failure = LCO_FAILURE_OUT_OF_MEMORY;
         goto undo_saves;
      }
   }
   for (size_t i = 0; i < plan->use_count; ++i) {
      const struct condition_use *use = &plan->uses[i];
      use->instr->srcs[use->slot] = plan->ranges[use->original.value].home;
   }
   if (lco_ra_check_selected_scc(program, plan->selected, error, error_size)) {
      lco_program_invalidate_live_ranges(program);
      return LCO_FAILURE_NONE;
   }
   failure = program->failure;
   for (size_t i = 0; i < plan->use_count; ++i) {
      const struct condition_use *use = &plan->uses[i];
      use->instr->srcs[use->slot] = use->original;
   }
undo_saves:
   for (size_t i = plan->save_count; i-- > 0;) {
      struct condition_save *save = &plan->saves[i];
      while (save->inserted) {
         size_t at = save->at + --save->inserted;
         free(save->block->instructions[at]);
         lco_block_remove_instr_at(save->block, at);
      }
   }
   program->next_temp = temps;
   return failure;
}

void
lco_condition_plan_destroy(struct lco_condition_plan *plan)
{
   if (plan) {
      free(plan->selected);
      free(plan->saves);
      free(plan->uses);
      free(plan->ranges);
      free(plan);
   }
}

enum lco_failure_reason
lco_plan_scc_splits(const struct lco_program *program, const struct lco_cfg *cfg,
                    const struct lco_liveness *live, const struct lco_live_ranges *intervals,
                    struct lco_condition_plan **out, char *error, size_t error_size)
{
   const struct lco_ra_conflicts *conflicts = &program->ra.conflicts;
   if (!conflicts->valid || conflicts->file != LCO_REG_SCC || conflicts->request_temp >= program->next_temp)
      return LCO_FAILURE_INVALID_IR;
   struct lco_condition_plan *plan = *out = calloc(1, sizeof(*plan));
   if (!plan)
      return LCO_FAILURE_OUT_OF_MEMORY;
   plan->selected = calloc(program->next_temp, sizeof(*plan->selected));
   if (!plan->selected)
      return LCO_FAILURE_OUT_OF_MEMORY;
   plan->selected[conflicts->request_temp] = true;
   for (unsigned i = 0; i < conflicts->count; ++i)
      plan->selected[conflicts->temps[i]] = true;
   return plan_conflicts(program, cfg, live, intervals, plan, error, error_size);
}

bool
lco_apply_scc_splits(struct lco_program *program, struct lco_condition_plan *plan,
                     char *error, size_t error_size)
{
   program->failure = plan->save_count ? apply_condition_plan(program, plan, error, error_size)
                                       : LCO_FAILURE_SCC_EXHAUSTED;
   if (program->failure == LCO_FAILURE_NONE && error && error_size)
      error[0] = 0;
   return program->failure == LCO_FAILURE_NONE;
}
