/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Park ordinary scalar values in one lane of a private VGPR. PJ2 selects
 * an absolute lane set. Set the same singleton mask for the save and every
 * v_firstv2s reload, including when the shader's p0 is empty or has changed.
 * A scalar load must complete before the transfer. The allocation retry runs
 * wait placement after it inserts these moves. */
#include "lco_alloc.h"
#include "lco_effects.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_liveness.h"
#include "lco_passes.h"
#include "lco_ra_internal.h"
#include "lco_ra_place.h"
#include "lco_resource_ssa.h"
#include "util/macros.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* An lco_index naming an existing temporary. */
static struct lco_index
demote_temp_ref(uint32_t value)
{
   struct lco_index index = {0};
   index.kind = LCO_INDEX_TEMP;
   index.reg_class = LCO_REG_SGPR;
   index.value = value;
   return index;
}

/* Whether one temporary may be parked.
 *
 * The rules are narrow on purpose: each of them excludes a case where the two
 * instructions above would not express the same value, and a narrow rule that
 * always works is worth more than a wide one that sometimes does not.
 */
static bool
demote_eligible(const struct lco_program *program,
                const struct lco_live_ranges *ranges,
                const struct lco_cfg *cfg, uint32_t temp, uint32_t spare_from)
{
   if (temp >= spare_from)
      return false;
   /* One definition, and one that does not wrap: a multi-definition value needs
    * one carrier per definition and a merge at every use, which is the phi-web
    * problem again. */
   if (ranges->count[temp] != 1)
      return false;
   const struct lco_live_range *range = &ranges->ranges[ranges->start[temp]];
   if (range->reg_class != LCO_REG_SGPR || range->wraps || !range->has_use)
      return false;
   if (range->def_block >= program->block_count)
      return false;
   const struct lco_block *def_block = program->blocks[range->def_block];
   if (range->def_instr >= def_block->instruction_count)
      return false;

   const struct lco_instr *def = def_block->instructions[range->def_instr];
   bool defines = false;
   for (unsigned d = 0; d < def->num_defs && !defines; ++d)
      defines = def->defs[d].kind == LCO_INDEX_TEMP &&
                def->defs[d].value == temp;
   if (!defines)
      return false;

   /* Every read has to be a register operand of an instruction this pass can put
    * a reload in front of:
    *   - a phi reads its sources on the incoming edge, not at the phi, so a
    *     reload placed before the phi would run on the wrong side of the edge;
    *   - a parallel copy is a simultaneous move whose lanes may name each other,
    *     and the SSA-destruction pass materialises it later;
    *   - a member of a register group (a descriptor tuple) has to stay
    *     consecutive with the rest of the tuple, on the definition side too;
    *   - an execution domain belongs to the mask emitter, not to an operand.
    * The definition therefore also has to dominate every reader: the carrier is
    * written once, right after it. */
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         const bool edge_read =
            info->is_phi || info->is_parallel_copy || info->is_ssa_parallel_copy;
         bool reads = false;
         for (unsigned s = 0; s < instr->num_srcs && !reads; ++s)
            reads = instr->srcs[s].kind == LCO_INDEX_TEMP &&
                    instr->srcs[s].value == temp;
         if (!reads)
            continue;
         if (edge_read)
            return false;
         for (unsigned s = 0; s < instr->num_srcs; ++s)
            if (instr->srcs[s].kind == LCO_INDEX_TEMP &&
                instr->srcs[s].value == temp &&
                info->src_group_size > 1 && s < info->src_group_size)
               return false;
         if (b != range->def_block &&
             !lco_cfg_dominates(cfg, range->def_block, b))
            return false;
      }
   }
   for (unsigned d = 0; d < def->num_defs; ++d)
      if (def->defs[d].kind == LCO_INDEX_TEMP && def->defs[d].value == temp &&
          lco_opcode_infos[def->opcode].def_group_size > 1)
         return false;
   return true;
}

static bool
park_move(struct lco_block *block, size_t at, enum lco_opcode op, struct lco_index gate,
          struct lco_index dst, struct lco_index src)
{
   struct lco_instr *move = lco_instr_create(op);
   if (!move)
      return false;
   if (lco_instr_accepts_gate(move))
      move->gate = gate;
   if (lco_instr_set_def(move, 0, dst) && lco_instr_set_src(move, 0, src) &&
       lco_block_insert_instr_at(block, at, move))
      return true;
   lco_free(move);
   return false;
}

static bool
park_transfer(struct lco_program *program, struct lco_block *block, size_t at,
              unsigned live, enum lco_opcode op,
              struct lco_index dst, struct lco_index src)
{
   /* Borrow p1 only across the instruction pair when every fixed word is
    * live. The scalar save makes its old value available for the restore. */
   const bool preserve = live == (1u << LCO_PREDICATE_COUNT) - 1;
   const struct lco_index mask = preserve ? lco_predicate(1) : lco_temp(program, LCO_REG_LANE_MASK);
   const struct lco_index ungated = {0};
   struct lco_index prior = {0};
   if (preserve) {
      prior = lco_temp(program, LCO_REG_SGPR);
      if (!park_move(block, at++, LCO_OPCODE_S_MOV_B32, ungated, prior, mask))
         return false;
   }
   return park_move(block, at++, LCO_OPCODE_S_MOV_B32, ungated, mask, lco_constant(1)) &&
          park_move(block, at++, op, mask, dst, src) &&
          (!preserve || park_move(block, at, LCO_OPCODE_S_MOV_B32, ungated, mask, prior));
}

/* Scan backwards so inserted instructions cannot shift any unvisited
 * positions. Consecutive readers share one reload before the first reader. */
static bool
demote_one(struct lco_program *program, uint32_t temp, struct lco_instr *def,
           const struct lco_resource_live *fixed, char *error, size_t error_size)
{
   const struct lco_index carrier = lco_temp(program, LCO_REG_VGPR);
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      unsigned live = fixed[b].out & ((1u << LCO_PREDICATE_COUNT) - 1);
      struct lco_index reload = {0};
      for (size_t i = block->instruction_count; i-- > 0;) {
         struct lco_instr *instr = block->instructions[i];
         bool reads = false;
         for (unsigned s = 0; s < instr->num_srcs; ++s)
            reads |= instr->srcs[s].kind == LCO_INDEX_TEMP && instr->srcs[s].value == temp;
         if (!reads && reload.kind == LCO_INDEX_TEMP) {
            if (!park_transfer(program, block, i + 1, live, LCO_OPCODE_V_FIRSTV2S_B32, reload, carrier))
               goto oom;
            reload = (struct lco_index){0};
         }
         if (instr == def &&
             !park_transfer(program, block, i + 1, live, LCO_OPCODE_V_MOV_B32, carrier, demote_temp_ref(temp)))
            goto oom;
         live = (live & ~lco_instr_predicate_writes(instr)) | lco_instr_predicate_reads(instr);
         if (!reads)
            continue;
         if (reload.kind != LCO_INDEX_TEMP)
            reload = lco_temp(program, LCO_REG_SGPR);
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            struct lco_index *src = &instr->srcs[s];
            if (src->kind == LCO_INDEX_TEMP && src->value == temp) {
               src->value = reload.value;
               src->value_id = 0;
            }
         }
      }
      if (reload.kind == LCO_INDEX_TEMP &&
          !park_transfer(program, block, 0, live, LCO_OPCODE_V_FIRSTV2S_B32, reload, carrier))
         goto oom;
   }
   return true;
oom:
   program->failure = LCO_FAILURE_OUT_OF_MEMORY;
   if (error && error_size)
      snprintf(error, error_size, "out of memory parking a scalar value");
   return false;
}

/* A save extends vector pressure from just after the scalar definition
 * through its last reload. Use the range hull across blocks, including
 * blocks which carry the value without reading it. */
static bool
carrier_fits(const struct lco_live_pressure *pressure, const struct lco_live_range *range,
             unsigned capacity, bool reserve)
{
   size_t first = pressure->instr_offset[range->def_block] + range->def_instr;
   size_t end = MIN2((size_t)pressure->instr_offset[range->end_block] + range->end_instr + 1,
                     pressure->instr_offset[range->end_block + 1]);
   for (size_t i = first; i < end; ++i) {
      size_t slot = i * LCO_REG_CLASS_COUNT + LCO_REG_VGPR;
      /* After the save and before the final reader. A value carried out of
       * a block may also be live past its last instruction. */
      if (pressure->after[slot] >= capacity ||
          (i != first && pressure->before[slot] >= capacity))
         return false;
   }
   if (reserve) {
      for (size_t i = first; i < end; ++i) {
         size_t slot = i * LCO_REG_CLASS_COUNT + LCO_REG_VGPR;
         ++pressure->after[slot];
         if (i != first)
            ++pressure->before[slot];
      }
   }
   return true;
}

struct demote_victim {
   uint32_t temp;
   struct lco_instr *def;
};

struct lco_scalar_plan {
   unsigned count;
   struct lco_resource_live *fixed;
   struct demote_victim victims[];
};

void
lco_scalar_plan_destroy(struct lco_scalar_plan *plan)
{
   if (plan)
      lco_free(plan->fixed);
   lco_free(plan);
}

bool
lco_plan_scalar_splits(struct lco_program *program, const struct lco_cfg *cfg,
                       const struct lco_liveness *live, const struct lco_live_ranges *ranges,
                       unsigned target_sgprs, uint32_t at_block, uint32_t at_instr,
                       unsigned want, struct lco_scalar_plan **out)
{
   const uint32_t spare_from = program->spill_prologue.watermark ?
      program->spill_prologue.watermark : program->next_temp;
   struct lco_live_pressure pressure = {0};
   bool sgpr[LCO_ABI_ORDINARY_SGPR_COUNT] = {0};
   bool vgpr[LCO_ABI_VISIBLE_VGPR_COUNT] = {0};
   lco_ra_mark_fixed_registers(program, sgpr, vgpr);
   unsigned capacity = 0;
   for (unsigned v = 0; v < lco_vgpr_limit(program); ++v)
      capacity += !vgpr[v];
   if (!capacity)
      return true;
   uint8_t *dockable = NULL;
   struct lco_spill_selection selection = {0};
   bool ok = lco_live_pressure_build_with(program, &pressure, live);
   if (ok && spare_from) {
      dockable = lco_calloc(spare_from, 1);
      ok = dockable != NULL;
   }
   for (uint32_t t = 0; ok && t < spare_from; ++t) {
      if (demote_eligible(program, ranges, cfg, t, spare_from))
         dockable[t] = carrier_fits(&pressure, &ranges->ranges[ranges->start[t]], capacity, false);
   }
   if (ok)
      ok = lco_ir_spill_select(program, cfg, live, ranges, LCO_REG_SGPR,
                               target_sgprs ? target_sgprs : 1, want ? want : 1,
                               spare_from, at_block, at_instr, NULL, 0, dockable,
                               NULL, &selection);
   /* Resolve every victim's definition to an instruction *pointer* before any
    * of them is rewritten.  range->def_instr is an index into the block as it
    * stood when the ranges were built, and the first parked value's carrier move
    * shifts every later index by one - which is how a reload ends up in front of
    * the move that defines what it reads (the same mistake as D13, made here
    * first). */
   struct lco_scalar_plan *plan = NULL;
   if (ok && selection.count) {
      plan = lco_calloc(1, sizeof(*plan) + selection.count * sizeof(plan->victims[0]));
      if (plan)
         plan->fixed = lco_calloc(program->block_count, sizeof(*plan->fixed));
      ok = plan && plan->fixed;
      if (ok)
         lco_fixed_resource_liveness(program, cfg, plan->fixed);
   }
   for (unsigned i = 0; ok && i < selection.count; ++i) {
      const uint32_t temp = selection.items[i].temp;
      const struct lco_live_range *range =
         &ranges->ranges[ranges->start[temp] + selection.items[i].range];
      if (range->def_block >= program->block_count)
         continue;
      struct lco_block *block = program->blocks[range->def_block];
      if (range->def_instr >= block->instruction_count)
         continue;
      if (!carrier_fits(&pressure, range, capacity, true))
         continue;
      plan->victims[plan->count++] = (struct demote_victim){
         .temp = temp,
         .def = block->instructions[range->def_instr],
      };
   }

   lco_free(dockable);
   lco_live_pressure_finish(&pressure);
   lco_ir_spill_selection_finish(&selection);
   if (!ok)
      lco_scalar_plan_destroy(plan);
   else
      *out = plan;
   return ok;
}

bool
lco_apply_scalar_splits(struct lco_program *program, const struct lco_scalar_plan *plan,
                        bool *changed, char *error, size_t error_size)
{
   *changed = false;
   if (!plan || !plan->count)
      return true;
   if (!program->spill_prologue.watermark)
      program->spill_prologue.watermark = program->next_temp;
   for (unsigned i = 0; i < plan->count; ++i) {
      if (!demote_one(program, plan->victims[i].temp, plan->victims[i].def, plan->fixed,
                      error, error_size))
         return false;
      *changed = true;
   }
   return true;
}
