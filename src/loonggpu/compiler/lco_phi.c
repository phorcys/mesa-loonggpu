/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Phi coalescing.
 *
 * The selector lowers every phi into per-predecessor copies (lco_phi_plan),
 * because the IR has no phi instruction: each edge copies its incoming value
 * into the phi's temporary.  When every edge copies the same value, the
 * temporary is an alias for that value no matter which edge was taken, so
 * neither the copies nor the temporary are needed.
 *
 * A loop header is exempt: a back-edge copy there carries the previous
 * iteration's value, so folding it would read the preheader's value instead. */

#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_liveness.h"
#include "lco_passes.h"

#include <stdlib.h>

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
         if (block->instructions[i]->is_phi_copy) {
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

   for (size_t b = 0; b < program->block_count && ok; ++b) {
      const struct lco_block *block = program->blocks[b];
      (void)b;
      for (size_t i = 0; i < block->instruction_count && ok; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (!instr->is_phi_copy)
            continue;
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
            if (!instr->is_phi_copy)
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

   /* Fold: every definition is one of these copies, and there is at least one. */
   unsigned folded = 0;
   for (uint32_t t = 0; t < temp_count && ok; ++t) {
      if (!coalescable[t] || !phi_copy_count[t] || phi_copy_count[t] != total_defs[t])
         continue;
      struct lco_index from = {
         .kind = LCO_INDEX_TEMP,
         .reg_class = source[t].reg_class,
         .value = t,
      };
      if (lco_program_replace_temp_uses(program, from, source[t]) > 0)
         ++folded;
   }

   if (ok && lco_flag_value(LCO_FLAG_PHI_STATS) && folded)
      fprintf(stderr, "phi-coalesce: folded %u phi temporaries\n", folded);

   free(phi_copy_count);
   free(total_defs);
   free(source);
   free(coalescable);
   lco_cfg_finish(&cfg);
   lco_def_use_finish(&summary);
   return ok;
}
