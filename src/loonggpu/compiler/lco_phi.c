/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Phi coalescing.
 *
 * During optimization, a phi names the value supplied by each edge.  When every edge copies the same value, the
 * temporary is an alias for that value no matter which edge was taken, so
 * neither the copies nor the temporary are needed.
 *
 * A loop header is exempt: a back-edge copy there carries the previous
 * iteration's value, so folding it would read the preheader's value instead. */

#include "lco_alloc.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_liveness.h"
#include "lco_passes.h"
#include "lco_ra_internal.h"
#include "lco_effects.h"

#include <stdlib.h>
#include <string.h>

/* Does @block dominate @other, walking the immediate-dominator chain? */
static bool
phi_block_dominates(const struct lco_cfg *cfg, uint32_t block, uint32_t other)
{
   if (!cfg->idom || block >= cfg->block_count || other >= cfg->block_count)
      return false;
   uint32_t walk = other;
   for (size_t steps = 0; steps <= cfg->block_count; ++steps) {
      if (walk == block)
         return true;
      const uint32_t parent = cfg->idom[walk];
      if (parent == walk)
         return false;
      walk = parent;
   }
   return false;
}

/* Forward the producer on each incoming edge into the merge destination.
 * Each write retains its original gate, preserving the lanes delivered by
 * other edges. Inspect all transfers before rewriting the first. The def/use positions stay valid until compaction. */
static struct lco_instr *
arm_producer(const struct lco_program *program, const struct lco_def_use *du,
             struct lco_def_use_ref edge, uint32_t dest)
{
   const struct lco_block *block = program->blocks[edge.block];
   const struct lco_instr *copy = block->instructions[edge.instr];
   if (!copy || !lco_is_independent_edge_copy(copy) ||
       copy->num_defs != 1 || copy->num_srcs != 1 || copy->merge_form != LCO_MERGE_EDGE ||
       copy->defs[0].kind != LCO_INDEX_TEMP || copy->defs[0].value != dest ||
       copy->defs[0].reg_class != LCO_REG_VGPR || copy->gate.kind != LCO_INDEX_TEMP)
      return NULL;
   const struct lco_index src = copy->srcs[0];
   if (src.kind != LCO_INDEX_TEMP || src.reg_class != LCO_REG_VGPR ||
       src.modifiers || src.value == dest ||
       du->use_start[src.value + 1] - du->use_start[src.value] != 1 ||
       du->def_start[src.value + 1] - du->def_start[src.value] != 1)
      return NULL;
   const struct lco_def_use_ref def = du->defs[du->def_start[src.value]];
   if (def.block != edge.block || def.instr + 1 != edge.instr)
      return NULL;
   struct lco_instr *producer = block->instructions[def.instr];
   if (!producer)
      return NULL;
   const struct lco_opcode_info *op = &lco_opcode_infos[producer->opcode];
   if (producer->num_defs != 1 || producer->defs[0].kind != LCO_INDEX_TEMP ||
       producer->defs[0].reg_class != LCO_REG_VGPR || producer->defs[0].value != src.value ||
       producer->gate.kind != copy->gate.kind || producer->gate.value != copy->gate.value ||
       !lco_format_is_lane_alu_table[op->format] ||
       op->two_address_src >= 0 || op->def_group_size || op->has_wide_value || op->is_pseudo ||
       op->wait_class || !op->can_eliminate ||
       op->is_value_copy || producer->phi_swap_bundle)
      return NULL;
   return producer;
}

/* The inherited word can itself carry the merged result if its old value
 * dies on the split. Require a direct diamond: both arms start from the
 * defining header, and the result is only read in their common successor. */
static bool
can_update_parent(const struct lco_program *program, const struct lco_cfg *cfg,
                  const struct lco_def_use *du, struct lco_def_use_ref update,
                  struct lco_def_use_ref inherit, uint32_t dest)
{
   const struct lco_instr *copy = program->blocks[inherit.block]->instructions[inherit.instr];
   const struct lco_instr *write = program->blocks[update.block]->instructions[update.instr];
   if (!copy || copy->merge_form != LCO_MERGE_EDGE || write->merge_form != LCO_MERGE_EDGE ||
       copy->num_defs != 1 || copy->num_srcs != 1 || copy->defs[0].kind != LCO_INDEX_TEMP ||
       copy->defs[0].value != dest ||
       copy->opcode != LCO_OPCODE_P_COPY || copy->phi_swap_bundle ||
       copy->srcs[0].kind != LCO_INDEX_TEMP || copy->srcs[0].reg_class != LCO_REG_VGPR ||
       copy->srcs[0].modifiers || copy->gate.kind != LCO_INDEX_TEMP)
      return false;
   const uint32_t src = copy->srcs[0].value;
   if (src == dest || du->def_start[src + 1] - du->def_start[src] != 1)
      return false;
   const uint32_t header = du->defs[du->def_start[src]].block;
   if (header == inherit.block || header == update.block ||
       !((cfg->succ[0][header] == update.block && cfg->succ[1][header] == inherit.block) ||
         (cfg->succ[1][header] == update.block && cfg->succ[0][header] == inherit.block)))
      return false;
   if (du->use_start[dest] == du->use_start[dest + 1])
      return false;
   const uint32_t join = du->uses[du->use_start[dest]].block;
   if (join == header || join == inherit.block || join == update.block ||
       (cfg->succ[0][update.block] != join && cfg->succ[1][update.block] != join) ||
       (cfg->succ[0][inherit.block] != join && cfg->succ[1][inherit.block] != join) ||
       !phi_block_dominates(cfg, header, join))
      return false;
   /* The machine CFG serializes the arms when both sets are nonempty.
    * No side entry or backedge may reach an arm without reloading the
    * parent, or reach the join without passing through the partition. */
   if ((cfg->succ[0][update.block] == inherit.block || cfg->succ[1][update.block] == inherit.block) &&
       (cfg->succ[0][inherit.block] == update.block || cfg->succ[1][inherit.block] == update.block))
      return false;
   const uint32_t arms[] = { update.block, inherit.block };
   for (unsigned a = 0; a < 2; ++a) {
      for (size_t i = cfg->pred_start[arms[a]]; i < cfg->pred_start[arms[a] + 1]; ++i)
         if (cfg->preds[i] != header && cfg->preds[i] != arms[1 - a])
            return false;
   }
   if (cfg->pred_start[join + 1] - cfg->pred_start[join] != 2)
      return false;
   for (size_t i = du->use_start[dest]; i < du->use_start[dest + 1]; ++i)
      if (du->uses[i].block != join)
         return false;
   for (size_t i = du->use_start[src]; i < du->use_start[src + 1]; ++i) {
      const struct lco_def_use_ref use = du->uses[i];
      if (!(use.block == header && use.instr > du->defs[du->def_start[src]].instr) &&
          !(use.block == inherit.block && use.instr == inherit.instr) &&
          !(use.block == update.block && use.instr < update.instr))
         return false;
   }
   return true;
}

/* A descriptor base also reads its implicit neighbours. Exclude those
 * words, grouped/tied operands and wide values from single-word renaming. */
static void
mark_constrained_words(const struct lco_program *program, bool *blocked)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *op = &lco_opcode_infos[instr->opcode];
         for (unsigned k = 0; k < instr->num_srcs; ++k) {
            struct lco_index src = instr->srcs[k];
            if (src.kind != LCO_INDEX_TEMP)
               continue;
            unsigned width = lco_descriptor_width(instr, k);
            if (op->has_wide_value || k < op->src_group_size ||
                (op->two_address_src >= 0 && k >= (unsigned)op->two_address_src))
               blocked[src.value] = true;
            for (unsigned w = 0; w < width && w < program->next_temp - src.value; ++w)
               blocked[src.value + w] = true;
         }
      }
   }
}

static void
coalesce_arm_results(struct lco_program *program, const struct lco_cfg *cfg,
                     const struct lco_def_use *du, bool *blocked, struct lco_index *rename)
{
   memset(blocked, 0, du->temp_count * sizeof(*blocked));
   memset(rename, 0, du->temp_count * sizeof(*rename));
   mark_constrained_words(program, blocked);
   bool changed = false;
   for (uint32_t t = 0; t < du->temp_count; ++t) {
      const size_t count = du->def_start[t + 1] - du->def_start[t];
      if (blocked[t] || count < 2)
         continue;
      const struct lco_def_use_ref *edges = &du->defs[du->def_start[t]];
      size_t inherited = count;
      bool eligible = true;
      for (size_t a = 0; a < count; ++a) {
         struct lco_instr *producer = arm_producer(program, du, edges[a], t);
         if (producer && !blocked[producer->defs[0].value])
            continue;
         if (count != 2 || producer || inherited != count) {
            eligible = false;
            break;
         }
         inherited = a;
      }
      if (!eligible)
         continue;
      const struct lco_def_use_ref edge = edges[inherited == 0 ? 1 : 0];
      struct lco_index dst = program->blocks[edge.block]->instructions[edge.instr]->defs[0];
      if (inherited < count) {
         if (edges[0].block == edges[1].block ||
             !can_update_parent(program, cfg, du, edges[1 - inherited], edges[inherited], t))
            continue;
         const struct lco_def_use_ref from = edges[inherited];
         const struct lco_instr *copy = program->blocks[from.block]->instructions[from.instr];
         const struct lco_index parent = copy->srcs[0];
         const struct lco_def_use_ref def = du->defs[du->def_start[parent.value]];
         const struct lco_block *header = program->blocks[def.block];
         if (blocked[parent.value])
            continue;
         const struct lco_instr *initial = header->instructions[def.instr];
         if (!initial || initial->num_defs != 1 || initial->defs[0].value != parent.value)
            continue;
         const struct lco_opcode_info *op = &lco_opcode_infos[initial->opcode];
         const bool plain_alu = lco_format_is_lane_alu_table[op->format] && !op->is_value_copy &&
                                !op->has_wide_value && op->two_address_src < 0 && !op->wait_class;
         if (!plain_alu && !lco_is_parent_word_load(initial))
            continue;
         rename[t] = parent;
         blocked[parent.value] = true;
         dst = parent;
      }
      for (size_t a = 0; a < count; ++a) {
         struct lco_block *block = program->blocks[edges[a].block];
         struct lco_instr **copy = &block->instructions[edges[a].instr];
         if (a != inherited) {
            struct lco_instr *producer = block->instructions[edges[a].instr - 1];
            producer->defs[0] = dst;
            producer->merge_form = inherited == count ? LCO_MERGE_ARM : LCO_MERGE_UPDATE;
         }
         lco_free(*copy);
         *copy = NULL;
      }
      changed = true;
   }
   if (changed) {
      for (size_t b = 0; b < program->block_count; ++b) {
         struct lco_block *block = program->blocks[b];
         size_t n = 0;
         for (size_t i = 0; i < block->instruction_count; ++i)
            if (block->instructions[i])
               block->instructions[n++] = block->instructions[i];
         block->instruction_count = n;
      }
      lco_program_apply_temp_replacements(program, rename);
      lco_program_invalidate_live_ranges(program);
   }
}

bool
lco_phi_coalesce_program(struct lco_program *program)
{
   if (!program || !program->block_count || !program->next_temp)
      return true;
   /* A shader without phis (or whose phis the selector lowered into
    * something else) pays one scan and nothing more. */
   bool any_phi_copy = false;
   for (size_t b = 0; b < program->block_count && !any_phi_copy; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i)
         if (lco_is_independent_edge_copy(block->instructions[i])) {
            any_phi_copy = true;
            break;
         }
   }
   if (!any_phi_copy)
      return true;

   struct lco_def_use summary = {0};
   bool out_of_memory = false;
   if (!lco_def_use_build(program, &summary, &out_of_memory))
      return !out_of_memory;

   struct lco_cfg cfg = {0};
   if (!lco_cfg_build(program, &cfg) || !cfg.resolvable ||
       !lco_cfg_compute_idom(&cfg)) {
      lco_cfg_finish(&cfg);
      lco_def_use_finish(&summary);
      return true;
   }

   /* Collect the phi copies per destination temporary: a destination is
    * coalescable when every definition of it is a phi copy with the same
    * source. */
   const uint32_t temp_count = (uint32_t)program->next_temp;
   uint32_t *phi_copy_count = calloc(temp_count, sizeof(*phi_copy_count));
   uint32_t *total_defs = calloc(temp_count, sizeof(*total_defs));
   struct lco_index *source = calloc(temp_count, sizeof(*source));
   bool *coalescable = calloc(temp_count, sizeof(*coalescable));
   bool ok = phi_copy_count && total_defs && source && coalescable;

   for (uint32_t t = 0; t < temp_count && ok; ++t) {
      total_defs[t] = summary.def_start[t + 1] - summary.def_start[t];
      coalescable[t] = true;
   }

   bool have_partition = false;
   for (size_t b = 0; b < program->block_count && ok; ++b) {
      const struct lco_block *block = program->blocks[b];
      (void)b;
      for (size_t i = 0; i < block->instruction_count && ok; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (!lco_is_independent_edge_copy(instr))
            continue;
         have_partition |= instr->merge_form == LCO_MERGE_EDGE;
         /* A phi can be a single copy or one lane of a parallel copy: the
          * operands are pairwise, so each (def, src) pair is one edge copy. */
         if (instr->num_defs == 0 || instr->num_defs != instr->num_srcs) {
            for (unsigned d = 0; d < instr->num_defs; ++d)
               if (instr->defs[d].kind == LCO_INDEX_TEMP &&
                   instr->defs[d].value < temp_count)
                  coalescable[instr->defs[d].value] = false;
            continue;
         }
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            if (instr->defs[d].kind != LCO_INDEX_TEMP ||
                instr->defs[d].value >= temp_count)
               continue;
            const uint32_t dest = instr->defs[d].value;
            const struct lco_index src = instr->srcs[d];
            /* The source may be a temporary or a fixed register (an input,
             * a lane mask): both are values the use can name directly. */
            const bool nameable = src.kind == LCO_INDEX_TEMP ||
                                  src.kind == LCO_INDEX_FIXED;
            if (!nameable ||
                src.reg_class != instr->defs[d].reg_class ||
                (src.kind == LCO_INDEX_TEMP &&
                 (src.value == dest || src.value >= temp_count))) {
               coalescable[dest] = false;
               continue;
            }
            if (phi_copy_count[dest] == 0) {
               source[dest] = src;
            } else if (source[dest].value != src.value ||
                       source[dest].kind != src.kind ||
                       source[dest].reg_class != src.reg_class) {
               coalescable[dest] = false;
            }
            ++phi_copy_count[dest];
         }
      }
   }

   /* The source has to be the same value on every edge.  A fixed register
    * is, and so is a temporary with one definition that dominates every
    * block holding a copy: then every edge reads that one definition.  A
    * source defined inside a loop body does not dominate the other arms, and
    * folding it would read the preheader's value where the loop meant the
    * previous iteration's. */
   for (uint32_t t = 0; t < temp_count && ok; ++t) {
      if (!coalescable[t] || !phi_copy_count[t] || source[t].kind != LCO_INDEX_TEMP)
         continue;
      const uint32_t defined = summary.def_start[t + 1] - summary.def_start[t];
      if (defined != 1)
         goto not_coalescable;
      const uint32_t definition_block =
         summary.defs[summary.def_start[t]].block;
      for (size_t b = 0; b < program->block_count; ++b) {
         const struct lco_block *block = program->blocks[b];
         bool copies_here = false;
         for (size_t i = 0; i < block->instruction_count; ++i) {
            const struct lco_instr *instr = block->instructions[i];
            if (!lco_is_independent_edge_copy(instr))
               continue;
            for (unsigned d = 0; d < instr->num_defs; ++d)
               if (instr->defs[d].kind == LCO_INDEX_TEMP &&
                   instr->defs[d].value == t)
                  copies_here = true;
         }
         if (copies_here &&
             !phi_block_dominates(&cfg, definition_block, (uint32_t)b))
            goto not_coalescable;
      }
      continue;
   not_coalescable:
      coalescable[t] = false;
   }

   /* Fold: every definition is one of these copies, and there is at least one.
    * The index makes each fold rewrite just that temporary's uses instead of
    * rescanning the program once per coalesced phi. */
   struct lco_defuse def_use;
   const bool have_index = lco_defuse_build(&def_use, program);
   unsigned folded = 0;
   for (uint32_t t = 0; t < temp_count && ok; ++t) {
      if (!coalescable[t] || !phi_copy_count[t] || phi_copy_count[t] != total_defs[t])
         continue;
      struct lco_index from = {
         .kind = LCO_INDEX_TEMP,
         .reg_class = source[t].reg_class,
         .value = t,
      };
      const unsigned rewired =
         have_index ? lco_defuse_replace(&def_use, from, source[t])
                    : lco_program_replace_temp_uses(program, from, source[t]);
      if (rewired > 0)
         ++folded;
   }

   if (ok && lco_flag_value(LCO_FLAG_PHI_STATS) && folded)
      fprintf(stderr, "phi-coalesce: folded %u phi temporaries\n", folded);

   if (have_index)
      lco_defuse_finish(&def_use);
   if (ok && !folded && have_partition)
      coalesce_arm_results(program, &cfg, &summary, coalescable, source);
   free(phi_copy_count);
   free(total_defs);
   free(source);
   free(coalescable);
   lco_cfg_finish(&cfg);
   lco_def_use_finish(&summary);
   return ok;
}
