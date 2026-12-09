/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Logical dominance.
 *
 * The IR is de-SSA: a temporary may be written in several blocks, and the
 * copies a phi lowers to are exactly that.  The invariant is SSA's, stated in
 * de-SSA form, and it only has one definition to talk about: for a temporary
 * with a single definition, that definition must dominate the use or precede
 * it in the same block.
 *
 * A temporary with several definitions is a register, and "some definition
 * dominates" is not the right statement for one: a phi-lowered value is
 * defined once on each incoming edge and read in the merge, where neither edge
 * dominates while every path through the merge defines it.  The invariant that
 * does hold there is definite assignment over the CFG; this pass does not
 * attempt it and says so, rather than reporting correct code
 * (texture_if_else.frag's t5 after lower-phis was exactly that shape, and the
 * note was pure noise: both incoming edges defined it).
 *
 * Program order alone is neither necessary nor sufficient once there are
 * branches, so the check runs on the CFG.  This is a validation pass, not a
 * repair pass: the selector takes its SSA from NIR, so a violation means the
 * selector or a later pass broke the invariant, and the useful answer is to
 * name it rather than to invent a phi after the fact. */

#include "lco_flags.h"
#include "lco_cfg.h"
#include "lco_liveness.h"
#include "lco_passes.h"

#include <stdlib.h>

bool
lco_validate_dominance_with_cfg(const struct lco_program *program,
                                const struct lco_cfg *shared,
                                bool *oom, char *error, size_t error_size)
{
   if (oom)
      *oom = false;
   if (!program || !program->block_count)
      return true;

   struct lco_cfg built = {0};
   const struct lco_cfg *cfg = shared;
   if (!cfg) {
      if (!lco_cfg_build_checked(program, &built, oom, error, error_size))
         return false;
      if (!lco_cfg_compute_idom(&built)) {
         lco_cfg_finish(&built);
         goto no_memory;
      }
      cfg = &built;
   }

   struct lco_def_use summary = {0};
   bool out_of_memory = false;
   if (!lco_def_use_build(program, &summary, &out_of_memory)) {
      lco_cfg_finish(&built);
      if (out_of_memory)
         goto no_memory;
      if (error && error_size)
         snprintf(error, error_size, "invalid def-use index");
      return false;
   }

   bool ok = true;
   for (size_t b = 0; b < program->block_count && ok; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count && ok; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         size_t inputs = instr->num_srcs;
         if (info->is_phi) {
            inputs = cfg->pred_start[b + 1] - cfg->pred_start[b];
            if (!lco_phi_has_inputs(instr, inputs)) {
               if (error && error_size)
                  snprintf(error, error_size, "invalid phi inputs for %zu incoming edges at block %zu",
                           inputs, b);
               ok = false;
               break;
            }
         }
         for (size_t s = 0; s <= inputs && ok; ++s) {
            bool edge = info->is_phi && s < inputs;
            size_t use_block = edge ? cfg->preds[cfg->pred_start[b] + s] : b;
            size_t use_index = edge ? program->blocks[use_block]->instruction_count : i;
            const struct lco_index src = edge ? lco_phi_input(instr, program->blocks[use_block], s) :
                                         s == inputs ? instr->gate : instr->srcs[s];
            if (src.kind != LCO_INDEX_TEMP || src.value >= program->next_temp)
               continue;
            /* More than one definition is a de-SSA register, which the
             * single-dominator statement does not describe (see the file
             * comment).  Zero definitions is still reported: a read of a
             * temporary nobody writes is invalid IR. */
            const uint32_t def_begin = summary.def_start[src.value];
            const uint32_t def_end = summary.def_start[src.value + 1];
            if (def_end - def_begin > 1)
               continue;
            bool reached = false;
            for (uint32_t d = def_begin; d < def_end && !reached; ++d) {
               const struct lco_def_use_ref *def = &summary.defs[d];
               if (def->block == use_block)
                  reached = def->instr <= use_index;
               else
                  reached = lco_cfg_dominates(cfg, def->block, use_block);
            }
            if (reached)
               continue;
            ok = false;
            if (lco_flag_value(LCO_FLAG_DOMINANCE_DEBUG)) {
               fprintf(stderr, "dominance: t%u used at b%zu i%zu; defs:",
                       src.value, b, i);
               for (uint32_t dd = summary.def_start[src.value];
                    dd < summary.def_start[src.value + 1]; ++dd)
                  fprintf(stderr, " b%u i%u", summary.defs[dd].block,
                          summary.defs[dd].instr);
               fprintf(stderr, " idom(b%zu)=%u\n", b, cfg->idom[b]);
            }
            if (edge && error && error_size) {
               snprintf(error, error_size, "phi input %zu on edge %zu -> %zu has no dominating definition for t%u",
                        s, use_block, b, src.value);
            } else if (error && error_size)
               snprintf(error, error_size,
                        "t%u is read in block %zu instruction %zu (%s) with no "
                        "dominating definition",
                        src.value, b, i, info->name);
         }
      }
   }

   lco_def_use_finish(&summary);
   lco_cfg_finish(&built);
   return ok;

no_memory:
   if (oom)
      *oom = true;
   if (error && error_size)
      snprintf(error, error_size, "out of memory building dominance information");
   return false;
}

bool
lco_validate_dominance(const struct lco_program *program, bool *oom,
                       char *error, size_t error_size)
{
   return lco_validate_dominance_with_cfg(program, NULL, oom, error, error_size);
}
