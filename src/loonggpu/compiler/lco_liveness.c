/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_flags.h"
#include "lco_debug.h"
#include "lco_liveness.h"
#include "lco_passes.h"

#include "lco_cfg.h"
#include "lco_ra_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline bool
lco_bit_test(const uint64_t *set, uint32_t bit)
{
   return (set[bit >> 6] >> (bit & 63)) & 1;
}

static inline void
lco_bit_set(uint64_t *set, uint32_t bit)
{
   set[bit >> 6] |= UINT64_C(1) << (bit & 63);
}

static inline uint64_t *
lco_set_at(uint64_t *base, size_t words, size_t block)
{
   return base + block * words;
}

bool
lco_liveness_build(const struct lco_program *program,
                   struct lco_liveness *liveness)
{
   if (!liveness)
      return false;
   memset(liveness, 0, sizeof(*liveness));
   if (!program)
      return false;

   struct lco_cfg cfg;
   if (!lco_cfg_build(program, &cfg)) {
      lco_cfg_finish(&cfg);
      return false;
   }

   liveness->block_count = cfg.block_count;
   liveness->temp_count = program->next_temp;
   liveness->resolvable = cfg.resolvable;
   liveness->words = ((size_t)liveness->temp_count + 63) / 64;

   if (!liveness->block_count || !liveness->temp_count) {
      /* Nothing to solve; a built-but-empty result is the honest answer. */
      liveness->words = 0;
      lco_cfg_finish(&cfg);
      return true;
   }

   const size_t words = liveness->words;
   const size_t blocks = liveness->block_count;
   const size_t sets = blocks * words;
   liveness->live_in = calloc(sets, sizeof(uint64_t));
   liveness->live_out = calloc(sets, sizeof(uint64_t));
   liveness->gen = calloc(sets, sizeof(uint64_t));
   liveness->kill = calloc(sets, sizeof(uint64_t));
   liveness->temp_class = malloc(liveness->temp_count);
   uint64_t *def = calloc(sets, sizeof(uint64_t));
   uint64_t *scratch = calloc(words, sizeof(uint64_t));
   uint64_t *defined = calloc(words, sizeof(uint64_t));
   if (!liveness->live_in || !liveness->live_out || !liveness->gen ||
       !liveness->kill || !liveness->temp_class || !def || !scratch ||
       !defined) {
      free(def);
      free(scratch);
      free(defined);
      lco_cfg_finish(&cfg);
      lco_liveness_finish(liveness);
      return false;
   }
   memset(liveness->temp_class, LCO_REG_CLASS_COUNT, liveness->temp_count);

   /* Up-exposed uses and definitions per block.  Sources are walked before
    * the definitions of the same instruction because the hardware reads
    * before it writes, so a two-address operand is a use of the old value. */
   for (size_t b = 0; b < blocks; ++b) {
      const struct lco_block *block = program->blocks[b];
      memset(defined, 0, words * sizeof(uint64_t));
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind != LCO_INDEX_TEMP || src.value >= liveness->temp_count)
               continue;
            liveness->temp_class[src.value] = (uint8_t)src.reg_class;
            if (!lco_bit_test(defined, src.value))
               lco_bit_set(lco_set_at(liveness->gen, words, b), src.value);
         }
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index value = instr->defs[d];
            if (value.kind != LCO_INDEX_TEMP ||
                value.value >= liveness->temp_count)
               continue;
            liveness->temp_class[value.value] = (uint8_t)value.reg_class;
            lco_bit_set(defined, value.value);
            lco_bit_set(lco_set_at(def, words, b), value.value);
         }
      }
   }

   /* kill = def & ~gen: a definition kills the incoming value only when the
    * block did not read it first.  A two-address read-before-write is in gen,
    * so it is not killed and stays live-in. */
   for (size_t b = 0; b < blocks; ++b) {
      const uint64_t *gen = lco_set_at(liveness->gen, words, b);
      const uint64_t *defs = lco_set_at(def, words, b);
      uint64_t *kill = lco_set_at(liveness->kill, words, b);
      for (size_t w = 0; w < words; ++w)
         kill[w] = defs[w] & ~gen[w];
   }

   /* Backward dataflow to a fixed point:
    *   live_out[b] = union of live_in[successors]
    *   live_in[b]  = gen[b] | (live_out[b] & ~kill[b]) */
   bool changed = true;
   size_t rounds = 0;
   const size_t round_limit = blocks + 2;
   while (changed) {
      changed = false;
      for (size_t b = 0; b < blocks; ++b) {
         uint64_t *out = lco_set_at(liveness->live_out, words, b);
         const uint64_t *in = NULL;
         memset(scratch, 0, words * sizeof(uint64_t));
         for (unsigned s = 0; s < 2; ++s) {
            const uint32_t succ = cfg.succ[s][b];
            if (succ == UINT32_MAX || succ >= blocks)
               continue;
            in = lco_set_at(liveness->live_in, words, succ);
            for (size_t w = 0; w < words; ++w)
               scratch[w] |= in[w];
         }
         if (memcmp(scratch, out, words * sizeof(uint64_t)) != 0) {
            memcpy(out, scratch, words * sizeof(uint64_t));
            changed = true;
         }

         uint64_t *in_block = lco_set_at(liveness->live_in, words, b);
         const uint64_t *gen = lco_set_at(liveness->gen, words, b);
         const uint64_t *kill = lco_set_at(liveness->kill, words, b);
         bool in_changed = false;
         for (size_t w = 0; w < words; ++w) {
            const uint64_t value = gen[w] | (scratch[w] & ~kill[w]);
            if (value != in_block[w]) {
               in_block[w] = value;
               in_changed = true;
            }
         }
         if (in_changed)
            changed = true;
      }
      if (++rounds >= round_limit && changed) {
         /* The CFG has an edge the successor decoder could not describe, or a
          * cycle the iteration did not settle.  Stop and mark the result as an
          * approximation rather than spinning. */
         liveness->resolvable = false;
         break;
      }
   }

   free(def);
   free(scratch);
   free(defined);
   lco_cfg_finish(&cfg);
   return true;
}

void
lco_liveness_finish(struct lco_liveness *liveness)
{
   if (!liveness)
      return;
   free(liveness->live_in);
   free(liveness->live_out);
   free(liveness->gen);
   free(liveness->kill);
   free(liveness->temp_class);
   memset(liveness, 0, sizeof(*liveness));
}

static bool
lco_liveness_test(const struct lco_liveness *liveness, const uint64_t *sets,
                  size_t block, uint32_t temp)
{
   if (!liveness || !sets || block >= liveness->block_count ||
       temp >= liveness->temp_count || !liveness->words)
      return false;
   return lco_bit_test(sets + block * liveness->words, temp);
}

bool
lco_liveness_live_in(const struct lco_liveness *liveness, size_t block,
                     uint32_t temp)
{
   return lco_liveness_test(liveness, liveness ? liveness->live_in : NULL,
                            block, temp);
}

bool
lco_liveness_live_out(const struct lco_liveness *liveness, size_t block,
                      uint32_t temp)
{
   return lco_liveness_test(liveness, liveness ? liveness->live_out : NULL,
                            block, temp);
}

bool
lco_liveness_gen(const struct lco_liveness *liveness, size_t block,
                 uint32_t temp)
{
   return lco_liveness_test(liveness, liveness ? liveness->gen : NULL, block,
                            temp);
}

bool
lco_liveness_kill(const struct lco_liveness *liveness, size_t block,
                  uint32_t temp)
{
   return lco_liveness_test(liveness, liveness ? liveness->kill : NULL, block,
                            temp);
}

bool
lco_first_defs(const struct lco_program *program,
               const struct lco_instr **def_instr, uint32_t *def_block,
               bool *multi_block_def)
{
   if (!program || (!def_instr && !def_block))
      return false;
   if (multi_block_def && !def_block)
      return false;
   const uint32_t temp_count = program->next_temp;
   if (def_instr)
      memset(def_instr, 0, temp_count * sizeof(*def_instr));
   if (multi_block_def)
      memset(multi_block_def, 0, temp_count * sizeof(*multi_block_def));
   if (def_block) {
      for (uint32_t t = 0; t < temp_count; ++t)
         def_block[t] = UINT32_MAX;
   }
   /* Program order, so the first definition seen is the first in the block
    * list and in the instruction list. */
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind != LCO_INDEX_TEMP || def.value >= temp_count)
               continue;
            if (def_instr && !def_instr[def.value])
               def_instr[def.value] = instr;
            if (def_block) {
               if (def_block[def.value] == UINT32_MAX)
                  def_block[def.value] = (uint32_t)b;
               else if (multi_block_def &&
                        def_block[def.value] != (uint32_t)b)
                  multi_block_def[def.value] = true;
            }
         }
      }
   }
   return true;
}

bool
lco_live_intervals_build(const struct lco_program *program,
                         struct lco_live_intervals *intervals)
{
   if (!program || !intervals)
      return false;
   memset(intervals, 0, sizeof(*intervals));
   const uint32_t temp_count = program->next_temp;
   intervals->temp_count = temp_count;
   if (!temp_count)
      return true;

   intervals->reg_class = malloc(temp_count * sizeof(*intervals->reg_class));
   intervals->def_block = malloc(temp_count * sizeof(*intervals->def_block));
   intervals->def_instr = malloc(temp_count * sizeof(*intervals->def_instr));
   intervals->multi_block_def =
      calloc(temp_count, sizeof(*intervals->multi_block_def));
   intervals->use_count = calloc(temp_count, sizeof(*intervals->use_count));
   intervals->last_use_block =
      malloc(temp_count * sizeof(*intervals->last_use_block));
   intervals->last_use_instr =
      malloc(temp_count * sizeof(*intervals->last_use_instr));
   if (!intervals->reg_class || !intervals->def_block ||
       !intervals->def_instr || !intervals->multi_block_def ||
       !intervals->use_count || !intervals->last_use_block ||
       !intervals->last_use_instr) {
      lco_live_intervals_finish(intervals);
      return false;
   }
   memset(intervals->reg_class, LCO_REG_CLASS_COUNT, temp_count);
   for (uint32_t t = 0; t < temp_count; ++t) {
      intervals->def_block[t] = UINT32_MAX;
      intervals->def_instr[t] = UINT32_MAX;
      intervals->last_use_block[t] = UINT32_MAX;
      intervals->last_use_instr[t] = UINT32_MAX;
   }
   /* Program order, so "first" and "last" are the first and last in the block
    * list and the instruction list. */
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind != LCO_INDEX_TEMP || src.value >= temp_count)
               continue;
            intervals->reg_class[src.value] = (uint8_t)src.reg_class;
            if (intervals->use_count[src.value] != UINT32_MAX)
               ++intervals->use_count[src.value];
            intervals->last_use_block[src.value] = (uint32_t)b;
            intervals->last_use_instr[src.value] = (uint32_t)i;
         }
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind != LCO_INDEX_TEMP || def.value >= temp_count)
               continue;
            intervals->reg_class[def.value] = (uint8_t)def.reg_class;
            if (intervals->def_block[def.value] == UINT32_MAX) {
               intervals->def_block[def.value] = (uint32_t)b;
               intervals->def_instr[def.value] = (uint32_t)i;
            } else if (intervals->def_block[def.value] != (uint32_t)b) {
               intervals->multi_block_def[def.value] = true;
            }
         }
      }
   }
   return true;
}

void
lco_live_intervals_finish(struct lco_live_intervals *intervals)
{
   if (!intervals)
      return;
   free(intervals->reg_class);
   free(intervals->def_block);
   free(intervals->def_instr);
   free(intervals->multi_block_def);
   free(intervals->use_count);
   free(intervals->last_use_block);
   free(intervals->last_use_instr);
   memset(intervals, 0, sizeof(*intervals));
}

static void
lco_live_range_note_use(struct lco_live_range *range, uint32_t block,
                        uint32_t instr)
{
   const bool first_use = !range->has_use;
   range->has_use = true;
   const bool before = block < range->def_block ||
                       (block == range->def_block &&
                        instr < range->def_instr);
   if (before) {
      range->wraps = true;
      /* A value reaching an earlier block is live at that block's entry.
       * Starting at its first use would let a preceding instruction reuse
       * the register and destroy the incoming value (for example a latch
       * copy consumed partway through the next loop iteration).
       */
      const uint32_t start_instr = block < range->def_block ? 0 : instr;
      if (block < range->start_block) {
         range->start_block = block;
         range->start_instr = start_instr;
      } else if (block == range->start_block && start_instr < range->start_instr) {
         range->start_instr = start_instr;
      }
   }
   if (first_use || block > range->last_use_block ||
       (block == range->last_use_block && instr > range->last_use_instr)) {
      range->last_use_block = block;
      range->last_use_instr = instr;
   }
   if (block > range->end_block ||
       (block == range->end_block && instr > range->end_instr)) {
      range->end_block = block;
      range->end_instr = instr;
   }
   ++range->use_count;
}

/* A difference array of live VGPR values over the linearised program order: one
 * entry per instruction, +1 where a range starts and -1 where it ends.
 *
 * Both searches below walk exactly this sweep - the peak and the first point
 * over a limit.  The linear index of (block, instr) is the number of
 * instructions in the preceding blocks plus instr, which is the order the live
 * ranges are built on. */
static int *
lco_vgpr_liveness_delta(const struct lco_program *program,
                        const struct lco_live_ranges *ranges, size_t *total)
{
   *total = 0;
   for (size_t b = 0; b < program->block_count; ++b)
      *total += program->blocks[b]->instruction_count;
   if (*total == 0)
      return NULL;
   int *delta = calloc(*total + 1, sizeof(*delta));
   if (!delta)
      return NULL;
   for (uint32_t t = 0; t < ranges->temp_count; ++t) {
      for (uint32_t d = 0; d < ranges->count[t]; ++d) {
         const struct lco_live_range *range =
            &ranges->ranges[ranges->start[t] + d];
         /* The spill relieves the VGPR file; scalars do not compete with it
          * and must not inflate the peak or the search. */
         if (range->reg_class != LCO_REG_VGPR)
            continue;
         size_t begin = 0, end = 0;
         for (size_t b = 0; b < program->block_count; ++b) {
            if (b < range->def_block)
               begin += program->blocks[b]->instruction_count;
            if (b < range->end_block)
               end += program->blocks[b]->instruction_count;
         }
         begin += range->def_instr;
         end += range->end_instr;
         if (end >= *total)
            end = *total - 1;
         if (begin > end || begin >= *total)
            continue;
         ++delta[begin];
         --delta[end + 1];
      }
   }
   return delta;
}

/* How many definitions are live at the same time, and where.  The spill needs
 * the point of maximum pressure to know how many slots it has to free: without
 * it, a shader that exceeds the file by a handful of values would be spilled
 * all over, and one that exceeds it by a hundred would still fail.  Sweeps the
 * linearised program order with a difference array, so the answer is
 * O(instructions + ranges).
 *
 * Blocks are visited in layout order and the linear index of (block, instr) is
 * the number of instructions in the preceding blocks plus instr, which is the
 * same order the live ranges are built on. */
bool
lco_ir_spill_pressure(const struct lco_program *program,
                      const struct lco_live_ranges *ranges, unsigned *max_live,
                      uint32_t *at_block, uint32_t *at_instr)
{
   size_t total = 0;
   int *delta = lco_vgpr_liveness_delta(program, ranges, &total);
   if (!delta)
      return false;
   unsigned live = 0, best = 0;
   size_t best_at = 0;
   for (size_t i = 0; i < total; ++i) {
      live += (unsigned)delta[i];
      if (live > best) {
         best = live;
         best_at = i;
      }
   }
   free(delta);
   if (max_live)
      *max_live = best;
   if (at_block || at_instr) {
      size_t rest = best_at;
      size_t b = 0;
      while (b < program->block_count && rest >= program->blocks[b]->instruction_count) {
         rest -= program->blocks[b]->instruction_count;
         ++b;
      }
      if (at_block)
         *at_block = (uint32_t)b;
      if (at_instr)
         *at_instr = (uint32_t)rest;
   }
   return true;
}

/* The whole decision the pass needs before it rewrites anything: how many
 * slots must be freed (peak pressure minus the file), where the peak is, and
 * where the LDS region goes.  Keeping it separate from the rewrite lets a
 * refusal (does not fit) happen before any instruction is touched. */
bool
lco_ir_spill_plan(struct lco_program *program, unsigned reserve_vgprs,
                  unsigned local_size, struct lco_ir_spill_plan_result *out,
                  char *error, size_t error_size)
{
   if (!program || !out)
      return false;
   memset(out, 0, sizeof(*out));
   /* The program's cached ranges, shared with every other consumer
    * (value numbering built them earlier in this compile).  The spill pass
    * invalidates them after it rewrites the program. */
   const struct lco_live_ranges *ranges = lco_program_live_ranges(program);
   if (!ranges)
      return false;
   const bool measured = lco_ir_spill_pressure(program, ranges, &out->peak,
                                               &out->at_block, &out->at_instr);
   if (!measured) {
      if (error && error_size)
         snprintf(error, error_size, "the spill had nothing to measure");
      return false;
   }
   const unsigned limit = reserve_vgprs < 256 ? 256 - reserve_vgprs : 0;
   if (out->peak <= limit)
      return true;
   out->needed = true;
   out->slots = out->peak - limit;
   if (local_size == 0u) {
      /* No LDS region to lay out: the caller has a scratch carrier, so the
       * slots live inside every invocation's own block behind whatever private
       * size the shader already reports.  Unlike the LDS table this needs no
       * geometry - one invocation's block is the whole layout - and the cap is
       * what keeps a draw's allocation finite. */
      const uint64_t base = ((uint64_t)program->scratch_size + 3u) & ~UINT64_C(3);
      const uint64_t end = base + (uint64_t)out->slots * 4u;
      if (end > LCO_SCRATCH_MAX_BYTES) {
         out->needed = false;
         if (error && error_size)
            snprintf(error, error_size,
                     "the spill needs %u scratch bytes per invocation and the"
                     " cap is %u", (unsigned)end, LCO_SCRATCH_MAX_BYTES);
         return false;
      }
      out->base = (unsigned)base;
      out->bytes = out->slots * 4u;
      return true;
   }
   if (!lco_ir_spill_lds_layout(program->shared_size, out->slots, local_size,
                                &out->base, &out->bytes)) {
      out->needed = false;
      if (error && error_size)
         snprintf(error, error_size,
                  "the spill needs %u slots but shared memory cannot hold them",
                  out->slots);
      return false;
   }
   return true;
}

/* The first program point where more definitions are live than the limit
 * allows.  Spilling at the global peak is not enough when the excess appears
 * earlier: allocation fails at the first over-limit point, not at the peak, so
 * the values parked there would not be the ones it complains about.  Same
 * difference-array sweep as lco_ir_spill_pressure, stopping early. */
bool
lco_ir_spill_first_over(const struct lco_program *program,
                        const struct lco_live_ranges *ranges, unsigned limit,
                        uint32_t *at_block, uint32_t *at_instr)
{
   size_t total = 0;
   int *delta = lco_vgpr_liveness_delta(program, ranges, &total);
   if (!delta)
      return false;
   unsigned live = 0;
   size_t found = SIZE_MAX;
   for (size_t i = 0; i < total; ++i) {
      live += (unsigned)delta[i];
      if (live > limit) {
         found = i;
         break;
      }
   }
   free(delta);
   if (found == SIZE_MAX)
      return false;
   size_t rest = found;
   size_t b = 0;
   while (b < program->block_count &&
          rest >= program->blocks[b]->instruction_count) {
      rest -= program->blocks[b]->instruction_count;
      ++b;
   }
   if (at_block)
      *at_block = (uint32_t)b;
   if (at_instr)
      *at_instr = (uint32_t)rest;
   return true;
}

/* A group is read or written as one contiguous window, so parking a single
 * member in LDS breaks it: a buffer descriptor is a four-word tuple the
 * load copies as a unit, and a group definition writes several registers at
 * once.  A temporary belongs to a group when it is one of a group-writing
 * instruction's definitions, one of an explicit source group's sources, or the
 * base plus implicit tail words of a buffer/texture descriptor window. */
static bool
lco_ir_spill_temp_in_group(const struct lco_program *program, uint32_t temp)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (info->def_group_size > 1) {
            for (unsigned d = 0; d < instr->num_defs; ++d) {
               const struct lco_index def = instr->defs[d];
               if (def.kind == LCO_INDEX_TEMP && def.value == temp)
                  return true;
            }
         }
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind != LCO_INDEX_TEMP)
               continue;
            unsigned width = lco_descriptor_width(instr, s);
            if (info->src_group_size > 1 && s < info->src_group_size &&
                width < info->src_group_size)
               width = info->src_group_size;
            if (width > 1 && temp >= src.value && temp < src.value + width)
               return true;
         }
      }
   }
   return false;
}

bool
lco_ir_spill_pick_victim(const struct lco_live_ranges *ranges,
                         const struct lco_program *program, uint32_t block,
                         uint32_t instr, uint32_t spare_from,
                         const uint32_t *rejected, unsigned rejected_count,
                         const uint8_t *dockable, uint32_t *victim,
                         uint32_t *victim_def)
{
   uint32_t best_temp = UINT32_MAX, best_def = UINT32_MAX;
   uint32_t best_block = 0, best_instr = 0;
   uint32_t best_span = 0, best_cost = 1;
   /* LCO_IR_SPILL_STATS3 reports why candidates were refused.  The
    * multi-definition rejects are ranked with the same span/cost rule as the
    * chosen victim, which answers whether allowing them would have changed the
    * choice. */
   unsigned refused_multi = 0, refused_wraps = 0, refused_group = 0;
   unsigned refused_dockable = 0, refused_window = 0, refused_list = 0;
   uint32_t multi_best_span = 0, multi_best_cost = 1;
   uint32_t multi_best_temp = UINT32_MAX;
   /* What spilling a value is worth.  Parking it frees its register from the
    * store to its *next read*, and costs a reload for every read after that.
    * The value picked must therefore be the one with the best ratio of freed
    * span to cost, not the one that ends last (which is the accumulator of a
    * loop: read once per element, so it frees almost nothing per reload) and
    * not the one read least often (a chain value read once right after its
    * definition frees nothing at all). */
   uint32_t *uses = calloc(ranges->temp_count, sizeof(*uses));
   uint32_t *next_use = malloc(ranges->temp_count * sizeof(*next_use));
   if (!uses || !next_use) {
      free(uses);
      free(next_use);
      return false;
   }
   for (uint32_t t = 0; t < ranges->temp_count; ++t)
      next_use[t] = UINT32_MAX;
   const uint32_t here = block * 65536u + instr;
   for (size_t b = program->block_count; b-- > 0;) {
      const struct lco_block *blk = program->blocks[b];
      for (size_t i = blk->instruction_count; i-- > 0;) {
         const struct lco_instr *instr_i = blk->instructions[i];
         const uint32_t pos = (uint32_t)b * 65536u + (uint32_t)i;
         if (pos < here)
            continue;
         for (unsigned s = 0; s < instr_i->num_srcs; ++s) {
            const struct lco_index src = instr_i->srcs[s];
            if (src.kind != LCO_INDEX_TEMP || src.value >= ranges->temp_count)
               continue;
            ++uses[src.value];
            next_use[src.value] = pos;
         }
      }
   }
   for (uint32_t t = 0; t < ranges->temp_count; ++t) {
      for (uint32_t d = 0; d < ranges->count[t]; ++d) {
         const struct lco_live_range *range =
            &ranges->ranges[ranges->start[t] + d];
         if (range->reg_class != LCO_REG_VGPR)
            continue;
         /* Never the caller's own spill temporaries, and never a group
          * member: a group is read as one window, so parking a single word
          * breaks it. */
         if (t >= spare_from)
            continue;
         /* Never a temporary with more than one definition: the rewrite parks
          * one definition and reloads every later read, which would feed a read
          * belonging to a later definition the earlier value.  Never one whose
          * range wraps either: a use before the definition runs before this
          * iteration's store, so a reload there would read the previous
          * iteration's slot.  Both are decided here, in the same scan, so the
          * spill loop does not rebuild liveness once per rejected candidate. */
         if (ranges->count[t] > 1) {
            ++refused_multi;
            const uint32_t multi_end =
               range->end_block * 65536u + range->end_instr;
            const uint32_t multi_span =
               next_use[t] == UINT32_MAX
                  ? (multi_end > here ? multi_end - here : 0)
                  : next_use[t] - here;
            const uint32_t multi_cost = uses[t] + 1;
            if (multi_best_temp == UINT32_MAX ||
                (uint64_t)multi_span * multi_best_cost >
                   (uint64_t)multi_best_span * multi_cost) {
               multi_best_temp = t;
               multi_best_span = multi_span;
               multi_best_cost = multi_cost;
            }
            continue;
         }
         if (range->wraps) {
            ++refused_wraps;
            continue;
         }
         /* The caller rejected this one for a reason it found out while
          * rewriting (a reader its definition does not dominate, or no use it
          * could reload); try the next farthest-ending value instead of
          * giving the whole spill up. */
         bool skip = false;
         for (unsigned r = 0; r < rejected_count && !skip; ++r)
            skip = rejected[r] == t;
         if (skip) {
            ++refused_list;
            continue;
         }
         /* The caller decided once which values it can actually park (its
          * readers are dominated, a use exists, and a memory definition's wait
          * lands before its first use); choosing outside that set only costs a
          * liveness rebuild. */
         if (dockable && !dockable[t]) {
            ++refused_dockable;
            continue;
         }
         if (lco_ir_spill_temp_in_group(program, t)) {
            ++refused_group;
            continue;
         }
         const bool after_def = block > range->def_block ||
                                (block == range->def_block &&
                                 instr >= range->def_instr);
         const bool before_end = block < range->end_block ||
                                 (block == range->end_block &&
                                  instr <= range->end_instr);
         if (!after_def || !before_end) {
            ++refused_window;
            continue;
         }
         /* Freed span: how far the register stays free after the store, i.e.
          * the distance to the next read.  A value with no read after this
          * point is free to move and frees the register to the end of its
          * range. */
         const uint32_t end =
            range->end_block * 65536u + range->end_instr;
         const uint32_t span = next_use[t] == UINT32_MAX
                                ? (end > here ? end - here : 0)
                                : next_use[t] - here;
         const uint32_t cost = uses[t] + 1;
         /* Compare spans per unit of cost without dividing: two candidates
          * are ranked by span_a * cost_b against span_b * cost_a. */
         /* LCO_IR_SPILL_STATS2=1 dumps every candidate at the over-point with
          * the numbers the ranking uses. */
         if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS2))
            fprintf(stderr, "ir-spill candidate t%u span=%u uses=%u next=%d\n",
                    t, span, uses[t],
                    next_use[t] == UINT32_MAX ? -1 : (int)(next_use[t] - here));
         const bool better =
            best_temp == UINT32_MAX ||
            (uint64_t)span * best_cost > (uint64_t)best_span * cost;
         if (better) {
            best_temp = t;
            best_def = d;
            best_span = span;
            best_cost = cost;
            best_block = range->end_block;
            best_instr = range->end_instr;
         }
      }
   }
   free(uses);
   free(next_use);
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS3))
      fprintf(stderr,
              "ir-spill pick: refused multi=%u wraps=%u group=%u dockable=%u "
              "window=%u listed=%u; best multi span=%u cost=%u chosen span=%u "
              "cost=%u multi_would_win=%d%c",
              refused_multi, refused_wraps, refused_group, refused_dockable,
              refused_window, refused_list, multi_best_span, multi_best_cost,
              best_span, best_cost,
              (int)(multi_best_temp != UINT32_MAX && best_temp != UINT32_MAX &&
                    (uint64_t)multi_best_span * best_cost >
                       (uint64_t)best_span * multi_best_cost),
              10);
   if (best_temp == UINT32_MAX)
      return false;
   if (victim)
      *victim = best_temp;
   if (victim_def)
      *victim_def = best_def;
   return true;
}

/* Per-block use and definition index for the live-range walk.
 *
 * Scanning every instruction of every visited block for one temporary costs N
 * partial scans for a block with N definitions, so compile time grows
 * quadratically with the instruction count.  The index answers the same two
 * questions - where are this temporary's uses in this block, and which
 * definition kills the path - with a binary search, built once per program.
 */
struct lco_range_index_entry {
   uint32_t temp;
   uint32_t instr;
};

struct lco_range_index {
   struct lco_range_index_entry *uses;
   size_t *use_start;   /* block_count + 1, prefix sums into uses */
   struct lco_range_index_entry *defs;
   size_t *def_start;   /* block_count + 1, prefix sums into defs */
   size_t *scratch;
};

static int
lco_range_index_compare(const void *a, const void *b)
{
   const struct lco_range_index_entry *left = a;
   const struct lco_range_index_entry *right = b;
   if (left->temp != right->temp)
      return left->temp < right->temp ? -1 : 1;
   if (left->instr != right->instr)
      return left->instr < right->instr ? -1 : 1;
   return 0;
}

/* First entry in [lo, hi) at or after (temp, instr). */
static size_t
lco_range_index_lower(const struct lco_range_index_entry *entries, size_t lo,
                      size_t hi, uint32_t temp, uint32_t instr)
{
   while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      const struct lco_range_index_entry *entry = &entries[mid];
      if (entry->temp < temp || (entry->temp == temp && entry->instr < instr))
         lo = mid + 1;
      else
         hi = mid;
   }
   return lo;
}

static void
lco_range_index_finish(struct lco_range_index *index)
{
   free(index->uses);
   free(index->use_start);
   free(index->defs);
   free(index->def_start);
   free(index->scratch);
   memset(index, 0, sizeof(*index));
}

static bool
lco_range_index_build(const struct lco_program *program, uint32_t blocks,
                      struct lco_range_index *index)
{
   memset(index, 0, sizeof(*index));
   index->use_start = calloc(blocks + 2, sizeof(*index->use_start));
   index->def_start = calloc(blocks + 2, sizeof(*index->def_start));
   index->scratch = calloc(blocks + 2, sizeof(*index->scratch));
   if (!index->use_start || !index->def_start || !index->scratch)
      return false;
   for (size_t b = 0; b < blocks; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned s = 0; s < instr->num_srcs; ++s)
            if (instr->srcs[s].kind == LCO_INDEX_TEMP)
               ++index->use_start[b + 1];
         for (unsigned d = 0; d < instr->num_defs; ++d)
            if (instr->defs[d].kind == LCO_INDEX_TEMP)
               ++index->def_start[b + 1];
      }
   }
   for (size_t b = 0; b < blocks; ++b) {
      index->use_start[b + 1] += index->use_start[b];
      index->def_start[b + 1] += index->def_start[b];
   }
   index->uses = calloc(index->use_start[blocks] + 1, sizeof(*index->uses));
   index->defs = calloc(index->def_start[blocks] + 1, sizeof(*index->defs));
   if (!index->uses || !index->defs)
      return false;
   memcpy(index->scratch, index->use_start,
          (blocks + 1) * sizeof(*index->scratch));
   for (size_t b = 0; b < blocks; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            if (instr->srcs[s].kind != LCO_INDEX_TEMP)
               continue;
            index->uses[index->scratch[b]++] = (struct lco_range_index_entry){
               .temp = instr->srcs[s].value,
               .instr = (uint32_t)i,
            };
         }
      }
   }
   memcpy(index->scratch, index->def_start,
          (blocks + 1) * sizeof(*index->scratch));
   for (size_t b = 0; b < blocks; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            if (instr->defs[d].kind != LCO_INDEX_TEMP)
               continue;
            index->defs[index->scratch[b]++] = (struct lco_range_index_entry){
               .temp = instr->defs[d].value,
               .instr = (uint32_t)i,
            };
         }
      }
   }
   for (size_t b = 0; b < blocks; ++b) {
      const size_t use_begin = index->use_start[b];
      const size_t use_end = index->use_start[b + 1];
      if (use_end - use_begin > 1)
         qsort(&index->uses[use_begin], use_end - use_begin,
               sizeof(*index->uses), lco_range_index_compare);
      const size_t def_begin = index->def_start[b];
      const size_t def_end = index->def_start[b + 1];
      if (def_end - def_begin > 1)
         qsort(&index->defs[def_begin], def_end - def_begin,
               sizeof(*index->defs), lco_range_index_compare);
   }
   return true;
}

/* Notes every use of temp in block from "from" up to and including the
 * instruction that redefines it (or up to "limit"), and reports whether a
 * definition stopped the walk.  Two binary searches over the block index. */
static bool
lco_range_index_scan(struct lco_live_range *range,
                     const struct lco_range_index *index, uint32_t block,
                     uint32_t temp, uint32_t from, uint32_t limit)
{
   uint32_t stop = limit;
   bool killed = false;
   size_t def = lco_range_index_lower(index->defs, index->def_start[block],
                                      index->def_start[block + 1], temp, from);
   if (def < index->def_start[block + 1] &&
       index->defs[def].temp == temp && index->defs[def].instr < limit) {
      killed = true;
      stop = index->defs[def].instr;
   }
   size_t use = lco_range_index_lower(index->uses, index->use_start[block],
                                      index->use_start[block + 1], temp, from);
   for (; use < index->use_start[block + 1] && index->uses[use].temp == temp &&
          index->uses[use].instr <= stop;
        ++use)
      lco_live_range_note_use(range, block, index->uses[use].instr);
   return killed;
}


bool
lco_live_ranges_build(const struct lco_program *program,
                      struct lco_live_ranges *ranges)
{
   if (!ranges)
      return false;
   memset(ranges, 0, sizeof(*ranges));
   if (!program)
      return false;
   ranges->temp_count = program->next_temp;
   if (!program->next_temp)
      return true;

   /* LCO_TIME_STAGES: where the range build spends its time.  The phase
    * breakdown is what to read before touching a structure the allocator
    * depends on. */
   const bool range_time = lco_debug_enabled(LCO_DEBUG_TIME);
   struct timespec range_mark = {0};
   if (range_time)
      clock_gettime(CLOCK_MONOTONIC, &range_mark);
#define LCO_RANGE_TIME(label)                                                      do {                                                                               if (range_time) {                                                                  struct timespec range_now;                                                      clock_gettime(CLOCK_MONOTONIC, &range_now);                                     fprintf(stderr, "  ranges: %-12s %7.2f ms\n", label,                                   (range_now.tv_sec - range_mark.tv_sec) * 1e3 +                                     (range_now.tv_nsec - range_mark.tv_nsec) / 1e6);                     range_mark = range_now;                                                      }                                                                            } while (0)

   struct lco_cfg cfg;
   const bool cfg_ok = lco_cfg_build(program, &cfg);
   LCO_RANGE_TIME("cfg");
   ranges->resolvable = cfg_ok && cfg.resolvable;

   const uint32_t temp_count = program->next_temp;
   uint32_t *counts = calloc(temp_count, sizeof(*counts));
   uint32_t *cursor = calloc(temp_count, sizeof(*cursor));
   uint32_t *visit = calloc(program->block_count ? program->block_count : 1,
                            sizeof(*visit));
   uint32_t *stack = malloc((program->block_count ? program->block_count : 1) *
                            sizeof(*stack));
   uint32_t total = 0;
   if (!counts || !cursor || !visit || !stack) {
      free(counts);
      free(cursor);
      free(visit);
      free(stack);
      lco_cfg_finish(&cfg);
      lco_live_ranges_finish(ranges);
      return false;
   }

   LCO_RANGE_TIME("setup");
   /* Pass 1: one entry per definition, grouped by temporary. */
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind != LCO_INDEX_TEMP || def.value >= temp_count)
               continue;
            ++counts[def.value];
            ++total;
         }
      }
   }
   ranges->start = calloc(temp_count + 1, sizeof(*ranges->start));
   ranges->count = calloc(temp_count, sizeof(*ranges->count));
   if (total)
      ranges->ranges = calloc(total, sizeof(*ranges->ranges));
   if (!ranges->start || !ranges->count || (total && !ranges->ranges)) {
      free(counts);
      free(cursor);
      free(visit);
      free(stack);
      lco_cfg_finish(&cfg);
      lco_live_ranges_finish(ranges);
      return false;
   }
   for (uint32_t t = 0; t < temp_count; ++t) {
      ranges->start[t + 1] = ranges->start[t] + counts[t];
      ranges->count[t] = counts[t];
      cursor[t] = ranges->start[t];
   }
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind != LCO_INDEX_TEMP || def.value >= temp_count)
               continue;
            struct lco_live_range *range =
               &ranges->ranges[cursor[def.value]++];
            range->def_block = (uint32_t)b;
            range->def_instr = (uint32_t)i;
            range->reg_class = (uint8_t)def.reg_class;
            range->start_block = (uint32_t)b;
            range->start_instr = (uint32_t)i;
            /* Filled by the reachable-use walk; a definition with no use
             * falls back to its own site after the walk. */
            range->last_use_block = UINT32_MAX;
            range->last_use_instr = UINT32_MAX;
            range->end_block = (uint32_t)b;
            range->end_instr = (uint32_t)i;
         }
      }
   }

   if (!cfg_ok) {
      /* Without a CFG the only honest answer is "one range per definition,
       * no uses assigned".  The caller sees resolvable == false. */
      free(counts);
      free(cursor);
      free(visit);
      free(stack);
      lco_cfg_finish(&cfg);
      return true;
   }

   LCO_RANGE_TIME("pass1");
   /* The walk below asks "where are this temporary's uses in this block, and
    * which definition kills the path" once per visited block; the index answers
    * both with a binary search instead of a scan of the block. */
   struct lco_range_index index;
   if (!lco_range_index_build(program, (uint32_t)program->block_count, &index)) {
      free(counts);
      free(cursor);
      free(visit);
      free(stack);
      lco_cfg_finish(&cfg);
      lco_live_ranges_finish(ranges);
      return false;
   }

   struct lco_liveness live;
   if (!lco_liveness_build(program, &live)) {
      lco_range_index_finish(&index);
      free(counts);
      free(cursor);
      free(visit);
      free(stack);
      lco_cfg_finish(&cfg);
      lco_live_ranges_finish(ranges);
      return false;
   }
   ranges->resolvable &= live.resolvable;

   /* Pass 2: from each definition, walk forward until another definition of
    * the same temporary kills the path.  A block is visited at most once per
    * definition, so a use is assigned once even when two paths reach it. */
   const uint32_t blocks = (uint32_t)program->block_count;
   uint32_t generation = 0;
   for (uint32_t t = 0; t < temp_count; ++t) {
      for (uint32_t r = ranges->start[t]; r < ranges->start[t + 1]; ++r) {
         struct lco_live_range *range = &ranges->ranges[r];
         if (++generation == 0) {
            memset(visit, 0, blocks * sizeof(*visit));
            generation = 1;
         }
         /* The prefix of the defining block (uses before the definition) only
          * belongs to this definition when the value survives the loop body
          * and comes back through the back edge; the forward walk below decides
          * that, so the prefix is scanned after it. */
         bool reached_header = false;
         uint32_t top = 0;
         stack[top++] = range->def_block;
         visit[range->def_block] = generation;
         while (top) {
            const uint32_t b = stack[--top];
            const struct lco_block *block = program->blocks[b];
            const uint32_t from =
               b == range->def_block ? range->def_instr + 1u : 0u;
            const bool killed =
               lco_range_index_scan(range, &index, b, t, from,
                                    (uint32_t)block->instruction_count);
            if (killed)
               continue;
            /* A value crosses blocks without being named in them.  Include
             * those blocks in its span: layout may place an incoming edge
             * after the last use or before the definition. */
            if (lco_liveness_live_out(&live, b, t)) {
               if (b < range->start_block) {
                  range->start_block = b;
                  range->start_instr = from;
                  range->wraps = true;
               }
               const uint32_t end = block->instruction_count
                                      ? block->instruction_count - 1 : 0;
               if (b > range->end_block ||
                   (b == range->end_block && end > range->end_instr)) {
                  range->end_block = b;
                  range->end_instr = end;
               }
            }
            for (unsigned s = 0; s < 2; ++s) {
               const uint32_t succ = cfg.succ[s][b];
               if (succ == UINT32_MAX || succ >= blocks)
                  continue;
               if (succ == range->def_block)
                  reached_header = true;
               if (visit[succ] == generation)
                  continue;
               visit[succ] = generation;
               if (top < blocks)
                  stack[top++] = succ;
            }
         }
         /* Only a value that actually survives back to the header reaches the
          * header's prefix; a path that redefines it stops the walk above. */
         if (reached_header) {
            const struct lco_block *block = program->blocks[range->def_block];
            for (size_t i = 0; i < range->def_instr; ++i) {
               const struct lco_instr *instr = block->instructions[i];
               bool prefix_killed = false;
               for (unsigned s = 0; s < instr->num_srcs; ++s) {
                  const struct lco_index src = instr->srcs[s];
                  if (src.kind == LCO_INDEX_TEMP && src.value == t)
                     lco_live_range_note_use(range, range->def_block,
                                             (uint32_t)i);
               }
               for (unsigned d = 0; d < instr->num_defs; ++d) {
                  const struct lco_index def = instr->defs[d];
                  if (def.kind == LCO_INDEX_TEMP && def.value == t) {
                     prefix_killed = true;
                     break;
                  }
               }
               if (prefix_killed)
                  break;
            }
         }
      }
   }

   LCO_RANGE_TIME("pass2-walk");
   lco_liveness_finish(&live);
   lco_range_index_finish(&index);
   for (uint32_t r = 0; r < total; ++r) {
      struct lco_live_range *range = &ranges->ranges[r];
      if (!range->has_use) {
         range->last_use_block = range->def_block;
         range->last_use_instr = range->def_instr;
      }
   }

   /* Per-block vector demand: every range counts for the blocks its span
    * covers, which is a difference array over the block order.  A range the
    * spill would count is a VGPR definition; the scalar file does not spill
    * for these programs. */
   ranges->block_count = (uint32_t)program->block_count;
   uint32_t *delta = calloc(program->block_count + 1, sizeof(*delta));
   ranges->block_demand = calloc(program->block_count, sizeof(*delta));
   if (delta && (ranges->block_demand || !program->block_count) && total) {
      for (uint32_t r = 0; r < total; ++r) {
         const struct lco_live_range *range = &ranges->ranges[r];
         if (range->reg_class != LCO_REG_VGPR ||
             range->end_block >= ranges->block_count)
            continue;
         ++delta[range->start_block];
         --delta[range->end_block + 1];
      }
      uint32_t live = 0;
      for (uint32_t b = 0; b < ranges->block_count; ++b) {
         live += delta[b];
         ranges->block_demand[b] = live;
      }
   }
   free(delta);

   LCO_RANGE_TIME("demand");
   free(counts);
   free(cursor);
   free(visit);
   free(stack);
   lco_cfg_finish(&cfg);
   /* LCO_DUMP_INTERVALS: every range, in a form two builds can be diffed with.
    * The allocator and copy propagation read these, so a change to the range
    * construction has to prove it left them alone. */
   if (lco_debug_enabled(LCO_DEBUG_INTERVALS)) {
      for (uint32_t t = 0; t < temp_count; ++t) {
         for (uint32_t r = ranges->start[t]; r < ranges->start[t + 1]; ++r) {
            const struct lco_live_range *range = &ranges->ranges[r];
            fprintf(stderr,
                    "range t%u c%d def=%u:%u start=%u:%u last=%u:%u "
                    "end=%u:%u uses=%u used=%d wraps=%d\n",
                    t, (int)range->reg_class, range->def_block,
                    range->def_instr, range->start_block, range->start_instr,
                    range->last_use_block, range->last_use_instr,
                    range->end_block, range->end_instr, range->use_count,
                    range->has_use ? 1 : 0, range->wraps ? 1 : 0);
         }
      }
   }

   return true;
}

uint32_t
lco_live_ranges_block_demand(const struct lco_live_ranges *ranges,
                             uint32_t block)
{
   if (!ranges || !ranges->block_demand || block >= ranges->block_count)
      return 0;
   return ranges->block_demand[block];
}

const struct lco_live_ranges *
lco_program_live_ranges(struct lco_program *program)
{
   if (!program)
      return NULL;
   if (program->live_ranges)
      return program->live_ranges;
   struct lco_live_ranges *ranges = calloc(1, sizeof(*ranges));
   if (!ranges)
      return NULL;
   if (!lco_live_ranges_build(program, ranges)) {
      lco_live_ranges_finish(ranges);
      free(ranges);
      return NULL;
   }
   program->live_ranges = ranges;
   return ranges;
}

void
lco_program_invalidate_live_ranges(struct lco_program *program)
{
   if (!program || !program->live_ranges)
      return;
   lco_live_ranges_finish(program->live_ranges);
   free(program->live_ranges);
   program->live_ranges = NULL;
}

void
lco_live_ranges_finish(struct lco_live_ranges *ranges)
{
   if (!ranges)
      return;
   free(ranges->start);
   free(ranges->count);
   free(ranges->ranges);
   free(ranges->block_demand);
   memset(ranges, 0, sizeof(*ranges));
}

bool
lco_live_pressure_build(const struct lco_program *program,
                        struct lco_live_pressure *pressure)
{
   if (!pressure)
      return false;
   memset(pressure, 0, sizeof(*pressure));
   if (!program)
      return false;

   struct lco_liveness live;
   if (!lco_liveness_build(program, &live))
      return false;
   pressure->block_count = (uint32_t)live.block_count;
   pressure->temp_count = live.temp_count;
   pressure->resolvable = live.resolvable;
   if (!live.block_count || !live.temp_count) {
      lco_liveness_finish(&live);
      return true;
   }

   const uint32_t classes = LCO_REG_CLASS_COUNT;
   const uint32_t blocks = pressure->block_count;
   const uint32_t temps = pressure->temp_count;
   size_t total = 0;
   size_t max_instrs = 0;
   for (size_t b = 0; b < blocks; ++b) {
      const size_t count = program->blocks[b]->instruction_count;
      if (count > SIZE_MAX - total) {
         lco_liveness_finish(&live);
         return false;
      }
      total += count;
      if (count > max_instrs)
         max_instrs = count;
   }
   if (total > UINT32_MAX) {
      lco_liveness_finish(&live);
      return false;
   }

   pressure->instr_offset = calloc(blocks + 1, sizeof(*pressure->instr_offset));
   pressure->before = calloc(total * classes, sizeof(*pressure->before));
   pressure->after = calloc(total * classes, sizeof(*pressure->after));
   pressure->block_peak = calloc((size_t)blocks * classes,
                                 sizeof(*pressure->block_peak));
   uint32_t *last_use = malloc((size_t)temps * sizeof(*last_use));
   uint32_t *next = malloc((size_t)temps * sizeof(*next));
   bool *live_now = calloc(temps, sizeof(*live_now));
   uint32_t *bucket_head =
      malloc((max_instrs ? max_instrs : 1) * sizeof(*bucket_head));
   if (!pressure->instr_offset || (total && (!pressure->before ||
                                              !pressure->after)) ||
       !pressure->block_peak || !last_use || !next || !live_now ||
       !bucket_head) {
      free(last_use);
      free(next);
      free(live_now);
      free(bucket_head);
      lco_liveness_finish(&live);
      lco_live_pressure_finish(pressure);
      return false;
   }
   pressure->instruction_count = total;
   for (size_t b = 0; b < blocks; ++b) {
      pressure->instr_offset[b] = (uint32_t)(b == 0
                                                ? 0
                                                : pressure->instr_offset[b - 1] +
                                                     program->blocks[b - 1]
                                                        ->instruction_count);
   }
   pressure->instr_offset[blocks] = (uint32_t)total;

   for (uint32_t b = 0; b < blocks; ++b) {
      const struct lco_block *block = program->blocks[b];
      const uint32_t offset = pressure->instr_offset[b];
      uint32_t counts[LCO_REG_CLASS_COUNT] = {0};
      memset(live_now, 0, (size_t)temps * sizeof(*live_now));
      memset(last_use, 0xff, (size_t)temps * sizeof(*last_use));
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind == LCO_INDEX_TEMP && src.value < temps)
               last_use[src.value] = (uint32_t)i;
         }
      }
      for (size_t i = 0; i < block->instruction_count; ++i)
         bucket_head[i] = UINT32_MAX;
      for (uint32_t t = 0; t < temps; ++t) {
         if (last_use[t] == UINT32_MAX)
            continue;
         next[t] = bucket_head[last_use[t]];
         bucket_head[last_use[t]] = t;
      }
      for (uint32_t t = 0; t < temps; ++t) {
         if (!lco_liveness_live_in(&live, b, t))
            continue;
         const uint8_t cls = live.temp_class[t];
         if (cls >= classes)
            continue;
         live_now[t] = true;
         ++counts[cls];
      }

      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         uint32_t *before =
            pressure->before + ((size_t)offset + i) * classes;
         memcpy(before, counts, sizeof(counts));

         /* A definition adds a value unless this instruction also retires the
          * old one and the block does not need the new value afterwards.  A
          * redefinition of a live value replaces it without changing the
          * count, but still retires it when the new value is dead. */
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind != LCO_INDEX_TEMP || def.value >= temps)
               continue;
            const uint8_t cls = live.temp_class[def.value];
            if (cls >= classes)
               continue;
            const bool out = lco_liveness_live_out(&live, b, def.value);
            const bool later_use = last_use[def.value] != UINT32_MAX &&
                                   last_use[def.value] > i;
            if (!live_now[def.value] && (later_use || out)) {
               live_now[def.value] = true;
               ++counts[cls];
            } else if (live_now[def.value] && !later_use && !out) {
               live_now[def.value] = false;
               --counts[cls];
            }
         }

         /* A last use retires the value unless the block's live_out still
          * carries it (a later block reads it). */
         for (uint32_t t = bucket_head[i]; t != UINT32_MAX; t = next[t]) {
            if (!live_now[t] || lco_liveness_live_out(&live, b, t))
               continue;
            const uint8_t cls = live.temp_class[t];
            if (cls >= classes)
               continue;
            live_now[t] = false;
            --counts[cls];
         }

         uint32_t *after =
            pressure->after + ((size_t)offset + i) * classes;
         memcpy(after, counts, sizeof(counts));
         uint32_t *peak =
            pressure->block_peak + (size_t)b * classes;
         for (uint32_t c = 0; c < classes; ++c) {
            uint32_t value = before[c];
            if (after[c] > value)
               value = after[c];
            if (value > peak[c])
               peak[c] = value;
         }
      }
   }

   free(last_use);
   free(next);
   free(live_now);
   free(bucket_head);
   lco_liveness_finish(&live);
   return true;
}

void
lco_live_pressure_finish(struct lco_live_pressure *pressure)
{
   if (!pressure)
      return;
   free(pressure->instr_offset);
   free(pressure->before);
   free(pressure->after);
   free(pressure->block_peak);
   memset(pressure, 0, sizeof(*pressure));
}

static const uint32_t *
lco_live_pressure_at(const struct lco_live_pressure *pressure, size_t block,
                     size_t instr, const uint32_t *base)
{
   if (!pressure || block >= pressure->block_count ||
       block + 1 > pressure->block_count ||
       instr >= pressure->instr_offset[block + 1] -
                   pressure->instr_offset[block])
      return NULL;
   return base +
          ((size_t)pressure->instr_offset[block] + instr) *
             LCO_REG_CLASS_COUNT;
}

const uint32_t *
lco_live_pressure_before(const struct lco_live_pressure *pressure,
                         size_t block, size_t instr)
{
   return lco_live_pressure_at(pressure, block, instr,
                               pressure ? pressure->before : NULL);
}

const uint32_t *
lco_live_pressure_after(const struct lco_live_pressure *pressure,
                        size_t block, size_t instr)
{
   return lco_live_pressure_at(pressure, block, instr,
                               pressure ? pressure->after : NULL);
}



/* A linear-time definition/use summary.  The live-range builder computes
 * per-definition ranges, but a consumer that needs "where is t defined",
 * "where is t used" or "how busy is this block" would have to rescan the whole
 * program.  This index answers those questions in O(I + U) once.  Uses are
 * attributed to the temporary, not to a reaching definition: that attribution
 * is the reaching-definition analysis, which builds on this summary. */
bool
lco_def_use_build(const struct lco_program *program, struct lco_def_use *out,
                  bool *out_of_memory)
{
   if (out_of_memory)
      *out_of_memory = false;
   if (!program || !out)
      return false;
   memset(out, 0, sizeof(*out));

   const uint32_t temp_count = program->next_temp;
   const size_t blocks = program->block_count;
   out->temp_count = temp_count;

   out->def_start = calloc((size_t)temp_count + 1, sizeof(*out->def_start));
   out->use_start = calloc((size_t)temp_count + 1, sizeof(*out->use_start));
   out->block_defs = calloc(blocks ? blocks : 1, sizeof(*out->block_defs));
   out->block_uses = calloc(blocks ? blocks : 1, sizeof(*out->block_uses));
   if (!out->def_start || !out->use_start || !out->block_defs ||
       !out->block_uses) {
      if (out_of_memory)
         *out_of_memory = true;
      lco_def_use_finish(out);
      return false;
   }

   /* First pass: counts, stored one slot to the right so the prefix sum below
    * turns them into offsets without a second array. */
   for (size_t b = 0; b < blocks; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned k = 0; k < instr->num_defs; ++k) {
            const struct lco_index def = instr->defs[k];
            if (def.kind != LCO_INDEX_TEMP)
               continue;
            if (def.value >= temp_count) {
               lco_def_use_finish(out);
               return false;
            }
            ++out->def_start[def.value + 1];
         }
         for (unsigned k = 0; k < instr->num_srcs; ++k) {
            const struct lco_index src = instr->srcs[k];
            if (src.kind != LCO_INDEX_TEMP)
               continue;
            if (src.value >= temp_count) {
               lco_def_use_finish(out);
               return false;
            }
            ++out->use_start[src.value + 1];
         }
      }
   }
   for (uint32_t t = 0; t < temp_count; ++t) {
      out->def_start[t + 1] += out->def_start[t];
      out->use_start[t + 1] += out->use_start[t];
   }

   const size_t def_count = out->def_start[temp_count];
   const size_t use_count = out->use_start[temp_count];
   out->defs = calloc(def_count ? def_count : 1, sizeof(*out->defs));
   out->uses = calloc(use_count ? use_count : 1, sizeof(*out->uses));
   uint32_t *def_write =
      calloc((size_t)temp_count + 1, sizeof(*def_write));
   uint32_t *use_write =
      calloc((size_t)temp_count + 1, sizeof(*use_write));
   if (!out->defs || !out->uses || !def_write || !use_write) {
      free(def_write);
      free(use_write);
      if (out_of_memory)
         *out_of_memory = true;
      lco_def_use_finish(out);
      return false;
   }
   /* def_write/use_write start at the per-temp base: the prefix-sum array
    * holds the base in slot t, so a running cursor per temp is a copy. */
   memcpy(def_write, out->def_start, ((size_t)temp_count + 1) * sizeof(uint32_t));
   memcpy(use_write, out->use_start, ((size_t)temp_count + 1) * sizeof(uint32_t));

   for (size_t b = 0; b < blocks; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned k = 0; k < instr->num_defs; ++k) {
            const struct lco_index def = instr->defs[k];
            if (def.kind != LCO_INDEX_TEMP)
               continue;
            out->defs[def_write[def.value]++] =
               (struct lco_def_use_ref){.block = (uint32_t)b,
                                        .instr = (uint32_t)i};
            ++out->block_defs[b];
         }
         for (unsigned k = 0; k < instr->num_srcs; ++k) {
            const struct lco_index src = instr->srcs[k];
            if (src.kind != LCO_INDEX_TEMP)
               continue;
            out->uses[use_write[src.value]++] =
               (struct lco_def_use_ref){.block = (uint32_t)b,
                                        .instr = (uint32_t)i};
            ++out->block_uses[b];
         }
      }
   }
   free(def_write);
   free(use_write);
   return true;
}

void
lco_def_use_finish(struct lco_def_use *du)
{
   if (!du)
      return;
   free(du->def_start);
   free(du->defs);
   free(du->use_start);
   free(du->uses);
   free(du->block_defs);
   free(du->block_uses);
   memset(du, 0, sizeof(*du));
}


/* Reaching definitions on top of the def/use summary.
 *
 * A definition is identified by its index in the summary's flattened def
 * array (def_start[temp] + k).  The dataflow is the textbook one: a block
 * generates the last definition of each temporary it defines and kills every
 * other definition of those temporaries; in[b] is the union of out[pred] and
 * out[b] = gen[b] | (in[b] & ~kill[b]).  A use is then resolved by the last
 * definition of its temporary before it in the block, or by the block's in set
 * when the block has no earlier definition. */
bool
lco_reaching_build(const struct lco_program *program,
                   const struct lco_def_use *du,
                   struct lco_reaching_defs *out, bool *out_of_memory)
{
   if (out_of_memory)
      *out_of_memory = false;
   if (!program || !du || !out)
      return false;
   memset(out, 0, sizeof(*out));
   if (du->temp_count != program->next_temp) {
      if (lco_flag_value(LCO_FLAG_REACHING_DUMP))
         fprintf(stderr, "reaching: temp_count %u != next_temp %u\n",
                 du->temp_count, program->next_temp);
      return false;
   }
   out->du = du;
   out->temp_count = du->temp_count;
   out->def_count = du->def_start[du->temp_count];
   out->block_count = (uint32_t)program->block_count;
   out->words = (out->def_count + 63) / 64;

   if (!lco_cfg_build(program, &out->cfg)) {
      if (out_of_memory)
         *out_of_memory = true;
      lco_reaching_finish(out);
      return false;
   }
   if (!out->cfg.resolvable) {
      if (lco_flag_value(LCO_FLAG_REACHING_DUMP))
         fprintf(stderr, "reaching: cfg unresolvable\n");
      lco_reaching_finish(out);
      return false;
   }
   if (out->block_count == 0)
      return true;

   const size_t blocks = out->block_count;
   const size_t words = out->words ? out->words : 1;
   uint64_t *gen = calloc(blocks * words, sizeof(*gen));
   uint64_t *kill = calloc(blocks * words, sizeof(*kill));
   out->in = calloc(blocks * words, sizeof(*out->in));
   out->out = calloc(blocks * words, sizeof(*out->out));
   uint32_t *seen = calloc((size_t)out->temp_count + 1, sizeof(*seen));
   if (!gen || !kill || !out->in || !out->out || !seen) {
      free(gen);
      free(kill);
      free(seen);
      if (out_of_memory)
         *out_of_memory = true;
      lco_reaching_finish(out);
      return false;
   }

   /* gen/kill: the k-th definition of temporary t in program order is
    * def_start[t] + k, exactly the order the summary stored.  A block generates
    * the last definition of each temporary it defines and kills *every*
    * definition of those temporaries; killing only the block's own definitions
    * would let a predecessor's definition leak through a merge. */
   uint32_t *last_in_block =
      malloc(((size_t)out->temp_count + 1) * sizeof(*last_in_block));
   uint8_t *defined = calloc((size_t)out->temp_count + 1, 1);
   uint32_t *defined_list =
      malloc(((size_t)out->temp_count + 1) * sizeof(*defined_list));
   if (!last_in_block || !defined || !defined_list) {
      free(last_in_block);
      free(defined);
      free(defined_list);
      free(gen);
      free(kill);
      free(seen);
      if (out_of_memory)
         *out_of_memory = true;
      lco_reaching_finish(out);
      return false;
   }
   for (uint32_t t = 0; t < out->temp_count; ++t)
      last_in_block[t] = UINT32_MAX;
   for (size_t b = 0; b < blocks; ++b) {
      const struct lco_block *block = program->blocks[b];
      size_t defined_count = 0;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned k = 0; k < instr->num_defs; ++k) {
            const struct lco_index def = instr->defs[k];
            if (def.kind != LCO_INDEX_TEMP)
               continue;
            const uint32_t t = def.value;
            if (t >= out->temp_count) {
               free(last_in_block);
               free(defined);
               free(defined_list);
               free(gen);
               free(kill);
               free(seen);
               lco_reaching_finish(out);
               return false;
            }
            const uint32_t id = du->def_start[t] + seen[t]++;
            if (last_in_block[t] != UINT32_MAX)
               gen[b * words + last_in_block[t] / 64] &=
                  ~((uint64_t)1 << (last_in_block[t] % 64));
            gen[b * words + id / 64] |= (uint64_t)1 << (id % 64);
            last_in_block[t] = id;
            if (!defined[t]) {
               defined[t] = 1;
               defined_list[defined_count++] = t;
            }
         }
      }
      for (size_t j = 0; j < defined_count; ++j) {
         const uint32_t t = defined_list[j];
         for (uint32_t d = du->def_start[t]; d < du->def_start[t + 1]; ++d)
            kill[b * words + d / 64] |= (uint64_t)1 << (d % 64);
         defined[t] = 0;
         last_in_block[t] = UINT32_MAX;
      }
   }
   free(last_in_block);
   free(defined);
   free(defined_list);

   bool changed = true;
   while (changed) {
      changed = false;
      for (size_t b = 0; b < blocks; ++b) {
         if (!out->cfg.reachable[b])
            continue;
         uint64_t *in_b = &out->in[b * words];
         uint64_t *out_b = &out->out[b * words];
         uint64_t *gen_b = &gen[b * words];
         uint64_t *kill_b = &kill[b * words];
         uint64_t *new_in = calloc(words, sizeof(*new_in));
         if (!new_in) {
            free(gen);
            free(kill);
            free(seen);
            if (out_of_memory)
               *out_of_memory = true;
            lco_reaching_finish(out);
            return false;
         }
         for (size_t p = out->cfg.pred_start[b];
              p < out->cfg.pred_start[b + 1]; ++p) {
            const uint32_t pred = out->cfg.preds[p];
            if (pred >= blocks)
               continue;
            const uint64_t *out_p = &out->out[(size_t)pred * words];
            for (size_t w = 0; w < words; ++w)
               new_in[w] |= out_p[w];
         }
         bool in_changed = false;
         for (size_t w = 0; w < words; ++w)
            if (new_in[w] != in_b[w])
               in_changed = true;
         uint64_t *new_out = calloc(words, sizeof(*new_out));
         if (!new_out) {
            free(new_in);
            free(gen);
            free(kill);
            free(seen);
            if (out_of_memory)
               *out_of_memory = true;
            lco_reaching_finish(out);
            return false;
         }
         for (size_t w = 0; w < words; ++w) {
            new_out[w] = gen_b[w] | (new_in[w] & ~kill_b[w]);
            if (new_out[w] != out_b[w])
               in_changed = true;
         }
         if (in_changed) {
            memcpy(in_b, new_in, words * sizeof(*in_b));
            memcpy(out_b, new_out, words * sizeof(*out_b));
            changed = true;
         }
         free(new_in);
         free(new_out);
      }
   }

   free(gen);
   free(kill);
   free(seen);
   return true;
}

void
lco_reaching_finish(struct lco_reaching_defs *rd)
{
   if (!rd)
      return;
   lco_cfg_finish(&rd->cfg);
   free(rd->in);
   free(rd->out);
   memset(rd, 0, sizeof(*rd));
}

unsigned
lco_reaching_at(const struct lco_reaching_defs *rd, uint32_t temp,
                uint32_t block, uint32_t instr, uint32_t *def_index)
{
   if (def_index)
      *def_index = UINT32_MAX;
   if (!rd || !rd->du || temp >= rd->temp_count || block >= rd->block_count)
      return 0;
   const struct lco_def_use *du = rd->du;
   const uint32_t start = du->def_start[temp];
   const uint32_t end = du->def_start[temp + 1];
   uint32_t last = UINT32_MAX;
   for (uint32_t d = start; d < end; ++d) {
      if (du->defs[d].block == block && du->defs[d].instr < instr &&
          (last == UINT32_MAX || du->defs[d].instr > du->defs[last].instr))
         last = d;
   }
   if (last != UINT32_MAX) {
      if (def_index)
         *def_index = last;
      return 1;
   }
   if (!rd->in || !rd->words)
      return 0;
   const size_t words = rd->words;
   const uint64_t *in_b = &rd->in[(size_t)block * words];
   uint32_t found = UINT32_MAX;
   unsigned count = 0;
   for (uint32_t d = start; d < end; ++d) {
      const uint64_t bit = (uint64_t)1 << (d % 64);
      if (in_b[d / 64] & bit) {
         ++count;
         if (found == UINT32_MAX)
            found = d;
      }
   }
   if (count == 1 && def_index)
      *def_index = found;
   return count;
}



unsigned
lco_reaching_collect(const struct lco_reaching_defs *rd, uint32_t temp,
                     uint32_t block, uint32_t instr, uint32_t *defs,
                     unsigned capacity)
{
   if (!rd || !rd->du || temp >= rd->temp_count || block >= rd->block_count)
      return 0;
   const struct lco_def_use *du = rd->du;
   const uint32_t start = du->def_start[temp];
   const uint32_t end = du->def_start[temp + 1];
   uint32_t last = UINT32_MAX;
   for (uint32_t d = start; d < end; ++d) {
      if (du->defs[d].block == block && du->defs[d].instr < instr &&
          (last == UINT32_MAX || du->defs[d].instr > du->defs[last].instr))
         last = d;
   }
   if (last != UINT32_MAX) {
      if (defs && capacity)
         defs[0] = last;
      return 1;
   }
   if (!rd->in || !rd->words)
      return 0;
   const size_t words = rd->words;
   const uint64_t *in_b = &rd->in[(size_t)block * words];
   unsigned count = 0;
   for (uint32_t d = start; d < end; ++d) {
      const uint64_t bit = (uint64_t)1 << (d % 64);
      if (in_b[d / 64] & bit) {
         if (defs && count < capacity)
            defs[count] = d;
         ++count;
      }
   }
   return count;
}
