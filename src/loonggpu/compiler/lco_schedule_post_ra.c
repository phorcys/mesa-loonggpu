/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_flags.h"
#include "lco_effects.h"
#include "lco_dag.h"
#include "lco_schedule_post_ra.h"

#include "lco_passes.h"
#include "lco_ra_internal.h"
#include "lco_wait_class.h"

#include <stdio.h>
#include <string.h>

/* Can the load move above this instruction?
 *
 * Anything with a memory side effect stays a barrier: a store or an atomic
 * orders against the loads around it, and crossing one would change the order
 * the hardware sees.  Another load is crossable - two reads in flight are
 * exactly what the placement's wait is for.  Control flow, pseudo instructions
 * and waits are walls; plain ALU is free to pass.
 *
 * The direction comes from lco_memory_direction() (opcode table mem_kind), not
 * from the format: LCO_FORMAT_SM_MEM spells both the LDS load and the LDS
 * store, so a format-based answer called every LDS load a writer and nothing
 * was ever hoisted across one. */
static bool
lco_post_ra_may_cross(const struct lco_instr *blocked,
                      const struct lco_instr *moved)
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
   /* The exec domain (SCHED-003).  A gated access executes under the lane set
    * its gate names, and a lane-mask clobber rewrites that mask in hardware.
    * Crossing either way would run the access under the wrong lane set - found
    * on corpus/shared-style output where a gated load hoisted above the sampler
    * that updates its mask (texture_offset.frag). */
   const unsigned moved_writes = lco_instr_predicate_writes(moved);
   const unsigned blocked_writes = lco_instr_predicate_writes(blocked);
   if ((moved_writes & (blocked_writes | lco_instr_predicate_reads(blocked))) ||
       (blocked_writes & lco_instr_predicate_reads(moved)))
      return false;
   if (info->wait_class) {
      bool reads = false, writes = false;
      lco_memory_direction(info, &reads, &writes);
      if (writes)
         return false;
      return true;
   }
   return lco_format_is_wait_transparent(info->format);
}

/* A load is an instruction whose memory effect is a read and nothing else.
 *
 * "Nothing else" is the mem_kind answer, not the format one: load_sm_b32 and
 * store_sm_b32 share LCO_FORMAT_SM_MEM, and asking the format made the LDS
 * load a writer, so an LDS load was never hoisted at all (WP-22a). */
static bool
lco_post_ra_is_load(const struct lco_instr *instr)
{
   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   if (!info->wait_class)
      return false;
   bool reads = false, writes = false;
   lco_memory_direction(info, &reads, &writes);
   return reads && !writes;
}

/* A final-code scheduling run may contain only ordinary ALU rows.  Memory,
 * control, mask-changing, destructive and pseudo rows remain boundaries.  The
 * dependency DAG still carries fixed-register, SCC and predicate hazards
 * inside the run, so this predicate only describes which rows are eligible to
 * move. */
static bool
lco_post_ra_is_schedulable_alu(const struct lco_program *program,
                               const struct lco_block *block, size_t at)
{
   if (lco_instr_in_schedule_bundle(program, block, at))
      return false;

   const struct lco_instr *instr = block->instructions[at];
   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   if (instr->is_entry_capture || instr->is_memory_fence ||
       instr->opcode == LCO_OPCODE_S_WQM_B32 || info->is_pseudo ||
       info->is_terminator ||
       info->wait_class || info->two_address_src >= 0 ||
       info->lane_mask_clobber != LCO_LANE_MASK_CLOBBER_NONE ||
       lco_instr_has_external_effect(instr) ||
       !lco_format_is_wait_transparent(info->format))
      return false;

   for (unsigned d = 0; d < instr->num_defs; ++d)
      if (instr->defs[d].reg_class == LCO_REG_LANE_MASK)
         return false;
   for (unsigned s = 0; s < instr->num_srcs; ++s)
      if (instr->srcs[s].reg_class == LCO_REG_LANE_MASK)
         return false;
   return true;
}

/* Only measured dependency chains establish a ready time. */
static bool
lco_post_ra_is_chain(const struct lco_program *program,
                     const struct lco_block *block, size_t at)
{
   const struct lco_opcode_info *info =
      &lco_opcode_infos[block->instructions[at]->opcode];
   return info->cost_kind == LCO_SCHEDULE_COST_CHAIN &&
          lco_post_ra_is_schedulable_alu(program, block, at);
}

/* Regions stay in place relative to instructions they cannot cross. Build
 * only the edges inside each region the list scheduler can actually change. */
static bool
lco_post_ra_schedule_chain(struct lco_program *program, struct lco_block *block,
                           size_t first, size_t count)
{
   struct lco_dependency_dag dag = {0};
   if (!lco_dependency_dag_build_range(block, first, count, &dag))
      return false;

   uint32_t *latency = calloc(count, sizeof(*latency));
   uint32_t *issue = calloc(count, sizeof(*issue));
   uint32_t *order = calloc(count, sizeof(*order));
   bool ok = latency && issue && order;
   if (ok) {
      for (size_t i = 0; i < count; ++i) {
         const struct lco_instr *instr = block->instructions[first + i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         latency[i] = lco_dag_instruction_latency(instr);
         issue[i] = MAX2(1, info->issue_ticks);
      }
      ok = lco_dependency_dag_schedule_range(&dag, latency, issue, 0, count, order);
   }
   if (ok) {
      bool reordered = false;
      for (size_t i = 0; i < count; ++i) {
         reordered |= order[i] != i;
         order[i] += first;
      }
      if (reordered)
         ok = lco_dependency_dag_apply_order_range(program, block->index, first, count, order);
   }

   lco_dependency_dag_finish(&dag);
   free(order);
   free(issue);
   free(latency);
   return ok;
}

static bool
lco_schedule_post_ra_alu(struct lco_program *program, struct lco_block *block)
{
   const size_t count = block->instruction_count;
   if (!lco_flag_bool(LCO_FLAG_DAG_SCHEDULE) || count < 3)
      return true;
   if (count >= UINT32_MAX)
      return false;

   for (size_t first = 0; first < count;) {
      if (!lco_post_ra_is_chain(program, block, first)) {
         ++first;
         continue;
      }
      size_t end = first + 1;
      while (end < count && lco_post_ra_is_chain(program, block, end))
         ++end;
      if (end - first >= 2 && !lco_post_ra_schedule_chain(program, block, first, end - first))
         return false;
      first = end;
   }
   return true;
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

struct lco_hoist_stats {
   unsigned moved;
   unsigned bundle;
   unsigned may_cross;
   unsigned reg_conflict;
};

static bool
lco_post_ra_hoist_block(struct lco_program *program, struct lco_block *block,
                       size_t floor, struct lco_hoist_stats *stats)
{
   size_t region_start = floor;
   bool bundle_boundary = false;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      struct lco_instr *instr = block->instructions[i];
      const bool bundled = lco_instr_in_schedule_bundle(program, block, i);
      if (instr->opcode == LCO_OPCODE_CHECK || bundled) {
         region_start = i + 1;
         bundle_boundary = bundled;
         continue;
      }
      if (!lco_post_ra_is_load(instr))
         continue;
      size_t target = i;
      while (target > region_start) {
         /* A TP4 prefix binds the following instruction to its rotated
          * source word.  The bundle consumer is a machine row rather than a
          * pseudo, so lco_post_ra_may_cross() cannot identify this boundary
          * from the blocked instruction alone.  Do not insert a load between
          * the prefix and its consumer. */
         if (lco_instr_in_schedule_bundle(program, block, target - 1)) {
            ++stats->bundle;
            break;
         }
         const struct lco_instr *before = block->instructions[target - 1];
         if (!lco_post_ra_may_cross(before, instr)) {
            ++stats->may_cross;
            break;
         }
         if (lco_registers_conflict(before, instr)) {
            ++stats->reg_conflict;
            break;
         }
         --target;
      }
      if (target == region_start && bundle_boundary)
         stats->bundle++;
      if (target == i)
         continue;
      if (!lco_block_insert_instr_at(block, target, instr))
         return false;
      lco_block_remove_instr_at(block, i + 1);
      ++stats->moved;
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
   struct lco_hoist_stats stats = {0};
   for (size_t b = 0; b < program->block_count; ++b) {
      if (!lco_post_ra_hoist_block(program, program->blocks[b],
                                   lco_post_ra_block_floor(program, b),
                                   &stats)) {
         if (error && error_size)
            snprintf(error, error_size, "post-RA load scheduling failed");
         return false;
      }
      if (!lco_schedule_post_ra_alu(program, program->blocks[b])) {
         if (error && error_size)
            snprintf(error, error_size, "post-RA DAG scheduling failed");
         return false;
      }
   }
   if (lco_flag_value(LCO_FLAG_WAITCNT_STATS)) {
      fprintf(stderr, "schedule-post-ra: hoisted %u load(s), stopped bundle=%u may_cross=%u reg_conflict=%u%c",
              stats.moved, stats.bundle, stats.may_cross, stats.reg_conflict, 10);
   }
   return true;
}
