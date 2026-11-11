/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_passes.h"

#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_liveness.h"

#include <stdlib.h>

#include "lco_alloc_override.h"

struct lco_alias {
   bool valid;
   struct lco_index value;
};

static bool
lco_can_alias_copy(const struct lco_instr *instr)
{
   if (instr->opcode != LCO_OPCODE_P_COPY || instr->num_defs != 1 ||
       instr->num_srcs != 1 || instr->defs[0].kind != LCO_INDEX_TEMP)
      return false;

   const struct lco_index def = instr->defs[0];
   const struct lco_index src = instr->srcs[0];
   /* The use site keeps its own modifiers, so a modified copy source would be
    * propagated without its ABS/NEG.  The builder's p_copy format carries no
    * modifiers, but the IR contract does not forbid them. */
   if (src.modifiers)
      return false;
   if (src.kind == LCO_INDEX_CONSTANT)
      return true;
   return src.kind == LCO_INDEX_TEMP && src.reg_class == def.reg_class;
}

/* The dominator tree is built lazily: a program whose copies and all their
 * uses stay inside one block never needs it. */
struct lco_copy_cfg {
   struct lco_cfg cfg;
   bool attempted;
   enum lco_failure_reason failure;
};

static bool
definition_dominates(struct lco_program *program, struct lco_copy_cfg *state,
                     unsigned def_block, unsigned def_instr, size_t block, size_t instr)
{
   if (def_block == block)
      return def_instr < instr;
   if (!state->attempted) {
      state->attempted = true;
      if (!lco_cfg_build(program, &state->cfg))
         state->failure = LCO_FAILURE_OUT_OF_MEMORY;
      else if (!state->cfg.resolvable)
         state->failure = LCO_FAILURE_INVALID_IR;
      else if (!lco_cfg_compute_idom(&state->cfg))
         state->failure = LCO_FAILURE_OUT_OF_MEMORY;
   }
   return state->failure == LCO_FAILURE_NONE &&
          lco_cfg_dominates(&state->cfg, def_block, block);
}

bool
lco_copy_propagate_program(struct lco_program *program)
{
   if (!lco_program_indices_are_valid(program)) {
      if (program)
         program->failure = LCO_FAILURE_INVALID_IR;
      return false;
   }

   struct lco_copy_cfg state = {0};
   bool changed = false;

   struct lco_alias *aliases = calloc(program->next_temp, sizeof(*aliases));
   unsigned *def_count = calloc(program->next_temp, sizeof(*def_count));
   unsigned *def_block = calloc(program->next_temp, sizeof(*def_block));
   unsigned *def_instr = calloc(program->next_temp, sizeof(*def_instr));
   if (program->next_temp &&
       (!aliases || !def_count || !def_block || !def_instr)) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      free(aliases);
      free(def_count);
      free(def_block);
      free(def_instr);
      return false;
   }

   /* A phi temporary is written by one copy per predecessor, so it has
    * several definitions; its value depends on which edge was taken.  Only a
    * temporary with a single definition (a straight-line copy) can be
    * replaced everywhere by its copied value. */
   for (unsigned t = 0; t < program->next_temp; ++t) {
      def_block[t] = UINT32_MAX;
      def_instr[t] = UINT32_MAX;
   }
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind != LCO_INDEX_TEMP)
               continue;
            if (++def_count[def.value] == 1) {
               def_block[def.value] = (unsigned)b;
               def_instr[def.value] = (unsigned)i;
            } else {
               def_block[def.value] = UINT32_MAX;
               def_instr[def.value] = UINT32_MAX;
            }
         }
      }
   }

   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];

         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind != LCO_INDEX_TEMP || !aliases[src.value].valid)
               continue;

            struct lco_index replacement = aliases[src.value].value;
            replacement.modifiers = src.modifiers;
            if (!definition_dominates(program, &state, def_block[src.value],
                                      def_instr[src.value], b, i))
               continue;
            if ((info->src_types[s] & lco_index_operand_type(replacement)) &&
                lco_index_modifiers_valid(replacement, false, info->format)) {
               replacement.value_id = 0;
               replacement.uniformity = src.uniformity;
               instr->srcs[s] = replacement;
               changed = true;
            }
         }

         if (lco_can_alias_copy(instr)) {
            const struct lco_index def = instr->defs[0];
            const struct lco_index source = instr->srcs[0];
            /* A loop may read the previous iteration's source here, then
             * redefine it before the use of this copy. Only publish an alias
             * when the reaching definition dominates the copy itself. */
            if (def_count[def.value] == 1 &&
                (source.kind == LCO_INDEX_CONSTANT ||
                 (def_count[source.value] == 1 &&
                  definition_dominates(program, &state, def_block[source.value],
                                       def_instr[source.value], b, i))))
               aliases[def.value] = (struct lco_alias){
                  .valid = true,
                  .value = instr->srcs[0],
               };
         }
      }
   }

   /* LCO_COPY_PROP_STATS: tally why copies survive this pass.  The pass
    * rewrites uses and leaves the copy itself for DCE, so a surviving copy is
    * one whose uses were all refused. */
   if (lco_flag_enabled(LCO_FLAG_COPY_PROP_STATS)) {
      unsigned copies = 0, multi_def = 0, gated = 0, still_used = 0;
      for (size_t b = 0; b < program->block_count; ++b) {
         struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            struct lco_instr *instr = block->instructions[i];
            if (instr->opcode != LCO_OPCODE_P_COPY || instr->num_defs != 1)
               continue;
            ++copies;
            const struct lco_index def = instr->defs[0];
            if (def.kind != LCO_INDEX_TEMP) {
               ++gated;
               continue;
            }
            if (def_count[def.value] != 1) {
               ++multi_def;
               continue;
            }
            if (!lco_can_alias_copy(instr)) {
               ++gated;
               continue;
            }
            unsigned uses = 0;
            for (size_t ub = 0; ub < program->block_count && !uses; ++ub) {
               struct lco_block *user = program->blocks[ub];
               for (size_t ui = 0; ui < user->instruction_count; ++ui) {
                  const struct lco_instr *u = user->instructions[ui];
                  for (unsigned s = 0; s < u->num_srcs; ++s)
                     if (u->srcs[s].kind == LCO_INDEX_TEMP &&
                         u->srcs[s].value == def.value) {
                        uses = 1;
                        break;
                     }
                  if (uses)
                     break;
               }
            }
            if (uses)
               ++still_used;
         }
      }
      fprintf(stderr,
              "copy-prop: %u p_copy survive (%u multi-def, %u gated, %u still "
              "used)\n",
              copies, multi_def, gated, still_used);
   }

   free(aliases);
   free(def_count);
   free(def_block);
   free(def_instr);
   lco_cfg_finish(&state.cfg);
   if (changed)
      lco_program_invalidate_live_ranges(program);
   if (state.failure != LCO_FAILURE_NONE)
      program->failure = state.failure;
   return state.failure == LCO_FAILURE_NONE;
}
