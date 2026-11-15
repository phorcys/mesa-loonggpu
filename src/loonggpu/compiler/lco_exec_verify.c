/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */
#include "lco_exec_verify.h"
#include "lco_effects.h"

#include <stdlib.h>
#include "lco_alloc_override.h"

struct gate_definition {
   size_t block, position;
   enum lco_reg_class reg_class;
   uint8_t count;
};

static bool
gate_available(const struct lco_program *program, const struct lco_cfg *cfg,
               const struct gate_definition *defs, struct lco_index gate,
               size_t block, size_t position)
{
   if (gate.modifiers)
      return false;
   if (gate.kind == LCO_INDEX_FIXED)
      return gate.reg_class == LCO_REG_LANE_MASK && gate.value == LCO_PREDICATE_BASE;
   if (gate.kind != LCO_INDEX_TEMP || gate.value >= program->next_temp ||
       (gate.reg_class != LCO_REG_LANE_MASK && gate.reg_class != LCO_REG_SGPR))
      return false;
   const struct gate_definition *def = &defs[gate.value];
   return def->count == 1 && def->reg_class == gate.reg_class &&
          (def->block == block ? def->position < position
                               : lco_cfg_dominates(cfg, def->block, block));
}

/* Run on the selector's sealed CFG, while block arguments still name incoming
 * edges. A gate must be an immutable, available scalar word even when the
 * vector data that it guards has multiple partial writes. */
enum lco_failure_reason
lco_verify_exec_ssa(const struct lco_program *program, struct lco_cfg *cfg,
                    char *error, size_t error_size)
{
   struct gate_definition *defs = calloc(MAX2(program->next_temp, 1), sizeof(*defs));
   enum lco_failure_reason failure = LCO_FAILURE_NONE;
   if (!defs || !lco_cfg_compute_idom(cfg)) {
      failure = LCO_FAILURE_OUT_OF_MEMORY;
      if (error && error_size)
         snprintf(error, error_size, "out of memory verifying execution-mask SSA");
      goto done;
   }
   for (size_t b = 0; b < cfg->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < lco_instr_write_count(instr); ++d) {
            struct lco_index dst = lco_instr_write_operand(instr, d);
            if (dst.kind != LCO_INDEX_TEMP)
               continue;
            if (dst.value >= program->next_temp) {
               if (error && error_size)
                  snprintf(error, error_size, "bb%zu instruction %zu: invalid definition t%u", b, i, dst.value);
               failure = LCO_FAILURE_INVALID_IR;
               goto done;
            }
            struct gate_definition *def = &defs[dst.value];
            def->count = MIN2(def->count + 1, 2);
            def->block = b;
            def->position = i;
            def->reg_class = dst.reg_class;
         }
      }
   }
   for (size_t b = 0; b < cfg->block_count; ++b) {
      if (!cfg->reachable[b])
         continue;
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const bool edge_phi = instr->is_gate_phi || instr->is_coverage_phi;
         const size_t phi_position = instr->is_coverage_phi && block->instructions[0]->is_gate_phi;
         if (edge_phi &&
             (i != phi_position || (instr->is_gate_phi && instr->is_coverage_phi) ||
              instr->opcode != LCO_OPCODE_P_PHI || instr->num_srcs ||
              instr->num_defs != 1 || instr->defs[0].kind != LCO_INDEX_TEMP ||
              instr->defs[0].reg_class != LCO_REG_SGPR ||
              cfg->pred_start[b] == cfg->pred_start[b + 1])) {
            if (error && error_size)
               snprintf(error, error_size, "bb%zu instruction %zu: malformed gate phi", b, i);
            failure = LCO_FAILURE_INVALID_IR;
            goto done;
         }
         if (lco_opcode_infos[instr->opcode].is_phi &&
             (edge_phi || instr->defs[0].reg_class == LCO_REG_VGPR)) {
            for (size_t p = cfg->pred_start[b]; p < cfg->pred_start[b + 1]; ++p) {
               size_t pred = cfg->preds[p];
               const struct lco_block *edge = program->blocks[pred];
               struct lco_index arg = instr->is_coverage_phi ? edge->exit_coverage : edge->exit_gate;
               if (cfg->reachable[pred] &&
                   !gate_available(program, cfg, defs, arg, pred, edge->instruction_count)) {
                  if (error && error_size)
                     snprintf(error, error_size, "edge bb%zu -> bb%zu: unavailable %s", pred, b,
                              instr->is_coverage_phi ? "exact coverage" : "exit gate");
                  failure = LCO_FAILURE_INVALID_IR;
                  goto done;
               }
            }
         }
         if (lco_instr_accepts_gate(instr)
                ? !gate_available(program, cfg, defs, instr->gate, b, i)
                : instr->gate.kind != LCO_INDEX_UNDEF) {
            if (error && error_size)
               snprintf(error, error_size, "bb%zu instruction %zu (%s): invalid execution gate %u",
                        b, i, lco_opcode_infos[instr->opcode].name, instr->gate.value);
            failure = LCO_FAILURE_INVALID_IR;
            goto done;
         }
      }
   }
done:
   free(defs);
   return failure;
}
