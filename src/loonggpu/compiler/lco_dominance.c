/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Logical dominance.
 *
 * The IR is de-SSA: a temporary may be written in several blocks, and the
 * copies a phi lowers to are exactly that.  The invariant is SSA's, stated in
 * de-SSA form: for each read of a temporary, some definition of it dominates
 * the use, or precedes it in the same block.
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
lco_validate_dominance(const struct lco_program *program, char *error,
                       size_t error_size)
{
   if (!program || !program->block_count)
      return true;

   struct lco_cfg cfg = {0};
   if (!lco_cfg_build(program, &cfg))
      return false;
   if (!cfg.resolvable) {
      lco_cfg_finish(&cfg);
      /* Without a CFG there is no dominance to speak of; the other validators
       * report the unresolvable edges. */
      return true;
   }
   if (!lco_cfg_compute_idom(&cfg)) {
      lco_cfg_finish(&cfg);
      return false;
   }

   struct lco_def_use summary = {0};
   bool out_of_memory = false;
   if (!lco_def_use_build(program, &summary, &out_of_memory)) {
      lco_cfg_finish(&cfg);
      return !out_of_memory;
   }

   bool ok = true;
   for (size_t b = 0; b < program->block_count && ok; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count && ok; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (info->is_phi)
            continue;
         for (unsigned s = 0; s < instr->num_srcs && ok; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind != LCO_INDEX_TEMP || src.value >= program->next_temp)
               continue;
            bool reached = false;
            for (uint32_t d = summary.def_start[src.value];
                 d < summary.def_start[src.value + 1] && !reached; ++d) {
               const struct lco_def_use_ref *def = &summary.defs[d];
               if (def->block == b)
                  reached = def->instr <= i;
               else
                  reached = lco_cfg_dominates(&cfg, def->block, (uint32_t)b);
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
               fprintf(stderr, " idom(b%zu)=%u\n", b, cfg.idom[b]);
            }
            if (error && error_size)
               snprintf(error, error_size,
                        "t%u is read in block %zu instruction %zu (%s) with no "
                        "dominating definition",
                        src.value, b, i, info->name);
         }
      }
   }

   lco_def_use_finish(&summary);
   lco_cfg_finish(&cfg);
   return ok;
}
