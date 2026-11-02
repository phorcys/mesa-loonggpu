/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_flags.h"
#include "lco_schedule_post_ra.h"

#include "lco_passes.h"

#include <stdio.h>
#include <string.h>

/* Descriptor operands are windows, not registers: a buffer descriptor is four
 * words that the load copies as a unit, and a texture descriptor is four or
 * eight.  The widths are properties of the row, but the scheduler does not need
 * the exact width to stay correct: a window of four is the smallest any of them
 * uses, so treating every operand of a memory row as four words wide can only
 * make the pass more careful.  Without the window a load can be hoisted past an
 * instruction that rewrote one word of its descriptor. */
#define LCO_POST_RA_GROUP_WINDOW 4u

/* Two operand windows name the same storage.  After allocation every operand is
 * a fixed register or a constant; constants never conflict, and the class has
 * to match or they are different files. */
static bool
lco_windows_overlap(const struct lco_index a, unsigned a_width,
                    const struct lco_index b, unsigned b_width)
{
   if (a.kind != b.kind || a.kind == LCO_INDEX_CONSTANT ||
       a.reg_class != b.reg_class)
      return false;
   const uint64_t a_low = a.value, a_high = (uint64_t)a.value + a_width - 1u;
   const uint64_t b_low = b.value, b_high = (uint64_t)b.value + b_width - 1u;
   return a_low <= b_high && b_low <= a_high;
}

/* Would crossing this instruction with the load change what either computes?
 *
 * Three dependencies, all on the physical locations:
 *   - a definition of something the load reads (its address or its data),
 *   - a read of something the load defines,
 *   - a definition of something the load defines.
 * The load's own operands are widened to a descriptor window; the instruction
 * being crossed is widened too when it is a memory row of its own. */
static bool
lco_post_ra_conflicts(const struct lco_instr *blocked,
                      const struct lco_instr *load)
{
   const bool blocked_memory = lco_opcode_infos[blocked->opcode].wait_class != 0;
   const unsigned load_width = LCO_POST_RA_GROUP_WINDOW;
   const unsigned blocked_width =
      blocked_memory ? LCO_POST_RA_GROUP_WINDOW : 1u;

   /* PJ2 selects a predicate register outside srcs[].  Hoisting above its
    * installation would issue the load with the previous lane set. */
   for (unsigned d = 0; d < blocked->num_defs; ++d) {
      const struct lco_index def = blocked->defs[d];
      if (def.kind == LCO_INDEX_FIXED &&
          def.reg_class == LCO_REG_LANE_MASK &&
          def.value == LCO_PREDICATE_BASE + load->pj2) {
         struct lg200_instruction probe = {0};
         if (lg200_insert_field(lco_opcode_infos[load->opcode].machine_opcode,
                                 LG200_FIELD_PJ2, load->pj2, &probe))
            return true;
      }
   }

   for (unsigned d = 0; d < blocked->num_defs; ++d)
      for (unsigned s = 0; s < load->num_srcs; ++s)
         if (lco_windows_overlap(blocked->defs[d], blocked_width,
                                 load->srcs[s], load_width))
            return true;
   for (unsigned s = 0; s < blocked->num_srcs; ++s)
      for (unsigned d = 0; d < load->num_defs; ++d)
         if (lco_windows_overlap(blocked->srcs[s], blocked_width,
                                 load->defs[d], load_width))
            return true;
   for (unsigned d = 0; d < blocked->num_defs; ++d)
      for (unsigned ld = 0; ld < load->num_defs; ++ld)
         if (lco_windows_overlap(blocked->defs[d], blocked_width,
                                 load->defs[ld], load_width))
            return true;
   return false;
}

/* Can the load move above this instruction?
 *
 * Anything with a memory side effect stays a barrier: a store or an atomic
 * orders against the loads around it, and crossing one would change the order
 * the hardware sees.  Another load is crossable - two reads in flight are
 * exactly what the placement's wait is for.  Control flow, pseudo instructions
 * and waits are walls; plain ALU is free to pass. */
static bool
lco_post_ra_may_cross(const struct lco_instr *blocked)
{
   const struct lco_opcode_info *info = &lco_opcode_infos[blocked->opcode];
   if (blocked->opcode == LCO_OPCODE_CHECK || info->is_pseudo ||
       info->is_terminator)
      return false;
   /* The entry lane-mask setup is the first instruction of the program for a
    * reason: it captures the incoming mask (p0) before anything can narrow it,
    * and the whole-quad expand follows it.  The ABI checker requires that
    * order, and a load moved above it would also read with the wrong mask. */
   if (blocked->is_entry_capture || blocked->opcode == LCO_OPCODE_S_WQM_B32)
      return false;
   if (info->wait_class) {
      bool reads = false, writes = false;
      lco_format_memory_access(info->format, &reads, &writes);
      if (writes)
         return false;
      return true;
   }
   return lco_format_is_wait_transparent(info->format);
}

/* A load is an instruction whose memory effect is a read and nothing else. */
static bool
lco_post_ra_is_load(const struct lco_instr *instr)
{
   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   if (!info->wait_class)
      return false;
   bool reads = false, writes = false;
   lco_format_memory_access(info->format, &reads, &writes);
   return reads && !writes;
}

/* The entry block starts with the mask setup: the capture (marked
 * is_entry_capture) and, when the program uses whole-quad masks, the expand
 * right after it.  Nothing may be hoisted above them. */
static size_t
lco_post_ra_block_floor(const struct lco_program *program, size_t block)
{
   if (block != 0)
      return 0;
   const struct lco_block *entry = program->blocks[0];
   size_t floor = 0;
   for (size_t i = 0; i < entry->instruction_count; ++i) {
      const struct lco_instr *instr = entry->instructions[i];
      if (!instr->is_entry_capture && instr->opcode != LCO_OPCODE_S_WQM_B32)
         break;
      floor = i + 1;
   }
   return floor;
}

static bool
lco_post_ra_hoist_block(struct lco_block *block, size_t floor, unsigned *moved)
{
   size_t region_start = floor;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      struct lco_instr *instr = block->instructions[i];
      if (instr->opcode == LCO_OPCODE_CHECK) {
         region_start = i + 1;
         continue;
      }
      if (!lco_post_ra_is_load(instr))
         continue;
      size_t target = i;
      while (target > region_start) {
         const struct lco_instr *before = block->instructions[target - 1];
         if (!lco_post_ra_may_cross(before) ||
             lco_post_ra_conflicts(before, instr))
            break;
         --target;
      }
      if (target == i)
         continue;
      if (!lco_block_insert_instr_at(block, target, instr))
         return false;
      lco_block_remove_instr_at(block, i + 1);
      ++*moved;
   }
   return true;
}

bool
lco_schedule_post_ra(struct lco_program *program, char *error,
                     size_t error_size)
{
   (void)error;
   (void)error_size;
   if (!program)
      return true;
   unsigned moved = 0;
   for (size_t b = 0; b < program->block_count; ++b)
      if (!lco_post_ra_hoist_block(program->blocks[b],
                                   lco_post_ra_block_floor(program, b),
                                   &moved))
         return false;
   if (moved && lco_flag_value(LCO_FLAG_WAITCNT_STATS))
      fprintf(stderr, "schedule-post-ra: hoisted %u load(s)%c", moved, 10);
   return true;
}
