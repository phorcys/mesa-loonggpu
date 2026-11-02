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
 * The fold is a peephole over the *use*: the materialised value must have
 * exactly one use, and that use must be the comparison against zero.  Anything
 * else (the value also feeds arithmetic, or several comparisons) keeps both
 * instructions, because then the data form earns its place.
 *
 * The mask may not be read as an ordinary operand, which is why the value form
 * exists at all - so this only rewrites the *use* of the comparison result into
 * a mask, never the select into a mask source. */

#include "lco_flags.h"
#include "lco_liveness.h"
#include "lco_passes.h"

#include <stdlib.h>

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
   if (on.value != UINT32_MAX || off.value != 0)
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
   if (instr->num_defs != 1 || instr->num_srcs != 2 || instr->opcode != LCO_OPCODE_V_CMP_LG_I32)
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
   if (!lco_def_use_build(program, &summary, &out_of_memory))
      return !out_of_memory;

   unsigned folded = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_index mask = {0};
         if (!round_trip_select(block->instructions[i], &mask))
            continue;
         const uint32_t materialised = block->instructions[i]->defs[0].value;
         if (materialised >= summary.temp_count)
            continue;
         /* Every use has to be the round-trip comparison.  One value can feed
          * several of them (a condition tested twice), and each of those results
          * is the mask - so the rule is "only" comparisons, not "one". */
         const uint32_t first = summary.use_start[materialised];
         const uint32_t last = summary.use_start[materialised + 1];
         if (first == last)
            continue;
         bool all_compare = true;
         for (uint32_t u = first; u < last && all_compare; ++u) {
            const struct lco_def_use_ref use = summary.uses[u];
            all_compare = round_trip_compare(
               program->blocks[use.block]->instructions[use.instr],
               block->instructions[i]->defs[0]);
         }
         if (!all_compare)
            continue;
         /* Each comparison's result becomes the mask it started from: every
          * use of a comparison is a use of the original predicate. */
         unsigned rewired = 0;
         for (uint32_t u = first; u < last; ++u) {
            const struct lco_def_use_ref use = summary.uses[u];
            const struct lco_instr *compare =
               program->blocks[use.block]->instructions[use.instr];
            if (lco_program_replace_temp_uses(program, compare->defs[0], mask) > 0)
               ++rewired;
         }
         if (!rewired)
            continue;
         ++folded;
      }
   }

   lco_def_use_finish(&summary);
   if (folded && lco_flag_value(LCO_FLAG_BOOL_STATS))
      fprintf(stderr, "bool-round-trip: folded %u lane-mask round trips%c",
              folded, 10);
   return true;
}
