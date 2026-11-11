/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* The lane-mask round trip.
 *
 * A boolean carried in the data domain is 0xffffffff/0, and this compiler
 * materialises it with v_select_b32(0xffffffff, 0, mask) whenever a mask has to
 * become a value - a branch condition merged by a select, a boolean phi, a
 * scalar-domain copy.  When that value goes straight back to being a mask
 * (v_cmp_lg_b32 data, 0), the two instructions compute the mask they started
 * from.  Nested ifs are built entirely out of that round trip: every level
 * costs a v_cmp, a v_select and a second v_cmp.
 *
 * The predicate, materialised data and recovered predicate must each have
 * one definition. A vector comparison clears bits outside its active lanes,
 * so both conversions must see the same gate as the original comparison.
 *
 * The mask may not be read as an ordinary operand, which is why the value form
 * exists at all - so this only rewrites the *use* of the comparison result into
 * a mask, never the select into a mask source. */

#include "lco_effects.h"
#include "lco_flags.h"
#include "lco_liveness.h"
#include "lco_passes.h"

#include <stdlib.h>

static bool
single_temp_def(const struct lco_def_use *du, struct lco_index value)
{
   return value.kind == LCO_INDEX_TEMP && value.value < du->temp_count &&
          du->def_start[value.value + 1] - du->def_start[value.value] == 1;
}

/* RD8 of a carry-in operation is also a destination. The def/use summary
 * lists that operand as a use, so it cannot be redirected to another mask. */
static bool
immutable_mask(const struct lco_program *program, const struct lco_def_use *du,
               struct lco_index mask)
{
   if (!single_temp_def(du, mask))
      return false;
   for (uint32_t u = du->use_start[mask.value]; u < du->use_start[mask.value + 1]; ++u) {
      const struct lco_def_use_ref ref = du->uses[u];
      const struct lco_instr *instr = program->blocks[ref.block]->instructions[ref.instr];
      if (lco_instr_writes_carry(instr) && instr->srcs[2].kind == LCO_INDEX_TEMP &&
          instr->srcs[2].value == mask.value)
         return false;
   }
   return true;
}

static bool
same_gate(const struct lco_instr *a, const struct lco_instr *b)
{
   return a->gate.kind == b->gate.kind && a->gate.reg_class == b->gate.reg_class &&
          a->gate.value == b->gate.value;
}

/* Is @instr the canonical "materialise 0xffffffff/0 from a lane mask"? */
static bool
round_trip_select(const struct lco_instr *instr, struct lco_index *mask)
{
   if (instr->num_defs != 1 || instr->num_srcs != 3)
      return false;
   if (instr->opcode != LCO_OPCODE_V_SELECT_B32)
      return false;
   /* v_select_b32(true, false, predicate) */
   const struct lco_index on = instr->srcs[0];
   const struct lco_index off = instr->srcs[1];
   const struct lco_index predicate = instr->srcs[2];
   if (on.kind != LCO_INDEX_CONSTANT || off.kind != LCO_INDEX_CONSTANT)
      return false;
   if ((on.value != UINT32_MAX && on.value != 1) || off.value != 0)
      return false;
   if (predicate.kind != LCO_INDEX_TEMP ||
       predicate.reg_class != LCO_REG_LANE_MASK)
      return false;
   *mask = predicate;
   return true;
}

/* Is @instr "mask = data != 0", comparing @data against zero? */
static bool
round_trip_compare(const struct lco_instr *instr, struct lco_index data)
{
   if (instr->num_defs != 1 || instr->num_srcs != 2 || (instr->opcode != LCO_OPCODE_V_CMP_LG_I32 && instr->opcode != LCO_OPCODE_V_CMP_IMM_LG_I32))
      return false;
   if (instr->defs[0].reg_class != LCO_REG_LANE_MASK)
      return false;
   const struct lco_index left = instr->srcs[0];
   const struct lco_index right = instr->srcs[1];
   if (left.kind == LCO_INDEX_TEMP && left.value == data.value &&
       right.kind == LCO_INDEX_CONSTANT && right.value == 0)
      return true;
   return left.kind == LCO_INDEX_CONSTANT && left.value == 0 &&
          right.kind == LCO_INDEX_TEMP && right.value == data.value;
}

bool
lco_fold_lane_mask_round_trip_program(struct lco_program *program)
{
   if (!program || !program->block_count)
      return true;

   struct lco_def_use summary = {0};
   bool out_of_memory = false;
   if (!lco_def_use_build(program, &summary, &out_of_memory)) {
      if (out_of_memory)
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return false;
   }

   /* The rewire below used to be one whole-program walk per comparison; the
    * index rewrites just that result's uses. */
   struct lco_defuse rewires;
   const bool have_index = lco_defuse_build(&rewires, program);
   unsigned folded = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_index mask = {0};
         if (!round_trip_select(block->instructions[i], &mask))
            continue;
         const struct lco_instr *select = block->instructions[i];
         const struct lco_index data = select->defs[0];
         if (!single_temp_def(&summary, data) || !immutable_mask(program, &summary, mask))
            continue;
         const uint32_t materialised = data.value;
         const struct lco_def_use_ref def = summary.defs[summary.def_start[mask.value]];
         if (def.block != b || def.instr >= i)
            continue;
         const struct lco_instr *producer = block->instructions[def.instr];
         const enum lco_format format = lco_opcode_infos[producer->opcode].format;
         const bool arithmetic_flag = (producer->opcode == LCO_OPCODE_V_ADD_U32 ||
                                       producer->opcode == LCO_OPCODE_V_SUB_U32) &&
                                      producer->defs[1].value == mask.value;
         if ((!arithmetic_flag && format != LCO_FORMAT_VOP2_COMPARE &&
              format != LCO_FORMAT_VOP_IMM_COMPARE && format != LCO_FORMAT_VOP2_WIDE_COMPARE) ||
             !same_gate(producer, select) ||
             (select->gate.kind == LCO_INDEX_TEMP &&
              !immutable_mask(program, &summary, select->gate)))
            continue;
         /* Every use has to be the round-trip comparison.  One value can feed
          * several of them (a condition tested twice), and each of those results
          * is the mask - so the rule is "only" comparisons, not "one". */
         const uint32_t first = summary.use_start[materialised];
         const uint32_t last = summary.use_start[materialised + 1];
         if (first == last)
            continue;
         uint32_t end = i;
         bool all_compare = true;
         for (uint32_t u = first; u < last && all_compare; ++u) {
            const struct lco_def_use_ref use = summary.uses[u];
            const struct lco_instr *cmp = program->blocks[use.block]->instructions[use.instr];
            all_compare = use.block == b && use.instr > i &&
                          round_trip_compare(cmp, data) && same_gate(cmp, select) &&
                          immutable_mask(program, &summary, cmp->defs[0]);
            if (use.instr > end)
               end = use.instr;
         }
         /* A physical predicate can be reused while keeping the same PJ2. */
         for (size_t pos = def.instr; select->gate.kind != LCO_INDEX_TEMP && all_compare && pos < end; ++pos)
            all_compare = !(lco_instr_predicate_writes(block->instructions[pos]) &
                            (1u << lco_gate_selector(select)));
         if (!all_compare)
            continue;
         /* Each comparison's result becomes the mask it started from: every
          * use of a comparison is a use of the original predicate. */
         unsigned rewired = 0;
         for (uint32_t u = first; u < last; ++u) {
            const struct lco_def_use_ref use = summary.uses[u];
            const struct lco_instr *compare =
               program->blocks[use.block]->instructions[use.instr];
            const unsigned rewired_here =
               have_index ? lco_defuse_replace(&rewires, compare->defs[0], mask)
                          : lco_program_replace_temp_uses(program, compare->defs[0],
                                                          mask);
            if (rewired_here > 0)
               ++rewired;
         }
         if (!rewired)
            continue;
         ++folded;
      }
   }

   if (have_index)
      lco_defuse_finish(&rewires);
   lco_def_use_finish(&summary);
   if (folded && lco_flag_value(LCO_FLAG_BOOL_STATS))
      fprintf(stderr, "bool-round-trip: folded %u lane-mask round trips%c",
              folded, 10);
   return true;
}
