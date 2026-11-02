/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_passes.h"
#include "lco_pack.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lco_alloc_override.h"

bool
lco_format_is_lane_alu(enum lco_format format)
{
   if ((unsigned)format >= LCO_FORMAT_COUNT)
      return false;
   return lco_format_is_lane_alu_table[format];
}


static uint8_t
lco_index_uniformity(const struct lco_index *index,
                     const uint8_t *temp_uniformity)
{
   switch (index->kind) {
   case LCO_INDEX_TEMP:
      return index->reg_class == LCO_REG_VGPR
                ? temp_uniformity[index->value]
                : LCO_UNIFORM_YES;
   case LCO_INDEX_FIXED:
      /* A fixed vector register can hold a per-lane value; a fixed scalar
       * register (SGPR/SCC/lane mask) is wave-uniform by construction. */
      return index->reg_class == LCO_REG_VGPR ? LCO_UNIFORM_UNKNOWN
                                              : LCO_UNIFORM_YES;
   case LCO_INDEX_CONSTANT:
      return LCO_UNIFORM_YES;
   default:
      return LCO_UNIFORM_UNKNOWN;
   }
}


/* Prove uniformity so a scalar value never silently becomes "lane 0 of a
 * per-lane vector".  A VGPR is YES only when every vector source it depends
 * on is YES and the opcode is a lane-wise ALU form (or a pure copy); a
 * memory/sampler/atomic/lane-id producer is NO.  The lattice only climbs
 * (UNKNOWN -> YES/NO, NO sticky), so the fixpoint terminates.  Running this
 * before register allocation lets the bit ride on the assigned index through
 * to lco_lower_program. */
bool
lco_program_mark_uniform(struct lco_program *program)
{
   if (!program || !program->next_temp)
      return true;

   uint8_t *temp_uniformity =
      calloc(program->next_temp, sizeof(*temp_uniformity));
   if (!temp_uniformity)
      return false;

   bool changed = true;
   while (changed) {
      changed = false;
      for (size_t b = 0; b < program->block_count; ++b) {
         const struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            const struct lco_instr *instr = block->instructions[i];
            uint8_t value = LCO_UNIFORM_YES;
            if (!lco_opcode_infos[instr->opcode].is_value_copy &&
                !lco_format_is_lane_alu(
                   lco_opcode_infos[instr->opcode].format)) {
               value = LCO_UNIFORM_NO;
            } else {
               for (unsigned s = 0; s < instr->num_srcs; ++s) {
                  const struct lco_index src = instr->srcs[s];
                  if (src.reg_class != LCO_REG_VGPR)
                     continue;
                  const uint8_t su = src.kind == LCO_INDEX_TEMP
                                        ? temp_uniformity[src.value]
                                        : lco_index_uniformity(&src,
                                                               temp_uniformity);
                  if (su == LCO_UNIFORM_NO) {
                     value = LCO_UNIFORM_NO;
                     break;
                  }
                  if (su == LCO_UNIFORM_UNKNOWN)
                     value = LCO_UNIFORM_UNKNOWN;
               }
            }
            for (unsigned d = 0; d < instr->num_defs; ++d) {
               const struct lco_index def = instr->defs[d];
               if (def.kind != LCO_INDEX_TEMP)
                  continue;
               const uint8_t candidate =
                  def.reg_class == LCO_REG_VGPR ? value : LCO_UNIFORM_YES;
               if (candidate != LCO_UNIFORM_UNKNOWN &&
                   temp_uniformity[def.value] == LCO_UNIFORM_UNKNOWN) {
                  temp_uniformity[def.value] = candidate;
                  changed = true;
               }
            }
         }
      }
   }

   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d)
            instr->defs[d].uniformity =
               lco_index_uniformity(&instr->defs[d], temp_uniformity);
         for (unsigned s = 0; s < instr->num_srcs; ++s)
            instr->srcs[s].uniformity =
               lco_index_uniformity(&instr->srcs[s], temp_uniformity);
      }
   }
   free(temp_uniformity);
   return true;
}


bool
lco_lower_program(struct lco_program *program, char *error, size_t error_size)
{
   if (!program)
      return false;

   /* SSA destruction has its own pass (lco_ssa_elimination.c).  This entry
    * point lowers a whole program in one call for the offline streamout
    * generator and the unit tests; in the pipeline ssa-elim has already run
    * and this scan finds nothing to do. */
   if (!lco_eliminate_ssa(program, error, error_size))
      return false;

   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];

      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];


         if (instr->opcode == LCO_OPCODE_P_QUAD_BROADCAST) {
            static const uint32_t lane_selectors[] = {
               UINT32_C(0x0001fe00),
               UINT32_C(0x0001fe55),
               UINT32_C(0x0001feaa),
            };
            const struct lco_index def = instr->defs[0];
            const struct lco_index src = instr->srcs[0];
            const struct lco_index lane = instr->srcs[1];
            struct lco_instr *prefix =
               lco_instr_create(LCO_OPCODE_PREFIX_TP4);
            struct lco_instr *move = lco_instr_create(LCO_OPCODE_V_MOV_B32);
            /* A NULL instruction is an allocation failure, not a malformed
             * pseudo: reporting it as "failed to lower" reaches the driver as
             * UNENCODABLE, which it treats as permanent instead of retrying. */
            const bool oom = !prefix || !move;
            const bool valid =
               def.kind == LCO_INDEX_FIXED &&
               def.reg_class == LCO_REG_VGPR &&
               src.kind == LCO_INDEX_FIXED &&
               src.reg_class == LCO_REG_VGPR &&
               lane.kind == LCO_INDEX_CONSTANT &&
               lane.value < 3 && !oom &&
               lco_instr_set_src(prefix, 0,
                                 lco_constant(lane_selectors[lane.value])) &&
               lco_instr_set_def(move, 0, def) &&
               lco_instr_set_src(move, 0, src);
            if (!valid || block->instruction_count == SIZE_MAX) {
               free(prefix);
               free(move);
               if (oom)
                  program->failure = LCO_FAILURE_OUT_OF_MEMORY;
               if (error && error_size)
                  snprintf(error, error_size,
                           oom ? "out of memory"
                               : "failed to lower p_quad_broadcast");
               return false;
            }

            const size_t old_count = block->instruction_count;
            struct lco_instr **instructions =
               lco_realloc(block->instructions,
                       (old_count + 1) * sizeof(*instructions));
            if (!instructions) {
               free(prefix);
               free(move);
               if (error && error_size)
                  snprintf(error, error_size, "out of memory");
               program->failure = LCO_FAILURE_OUT_OF_MEMORY;
               return false;
            }

            block->instructions = instructions;
            memmove(&instructions[i + 2], &instructions[i + 1],
                    (old_count - i - 1) * sizeof(*instructions));
            instructions[i] = prefix;
            instructions[i + 1] = move;
            free(instr);
            block->instruction_count = old_count + 1;
            block->instruction_capacity = old_count + 1;
            ++i;
            continue;
         }


         if (!info->can_pack) {
            if (error && error_size) {
               snprintf(error, error_size, "%s pseudo was not lowered",
                        info->name);
            }
            return false;
         }
      }
   }

   return true;
}

