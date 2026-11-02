/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_cfg.h"
#include "lco_mask_alloc.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The allocation itself; lco_mask_alloc.h has the model.  Four steps:
 *
 *   1. where each value is filled: as late as the control flow allows for a
 *      value with one definition, after every definition for one with several;
 *   2. liveness: the ordinary backward dataflow, where a gated instruction
 *      *uses* its value and a fill *defines* it;
 *   3. colouring: four registers, graph colouring, with the predicate registers
 *      the selector already named pre-coloured and immovable;
 *   4. splitting: a value the colouring cannot place keeps a register per block
 *      instead of one for the whole program, and a program whose blocks hold
 *      more live values than the file has registers falls back to a copy per
 *      use.
 *
 * The one place this is not a textbook allocator: a value's uses are the
 * instructions it gates, and those are not source operands of anything.  PJ2
 * names the register, so the use is invisible to every other analysis in the
 * compiler - which is exactly why this one exists. */

/* The value table is bounded by LCO_MASK_MAX_VALUES (512), so a bitset never
 * needs more than 8 words and the buffers below can live on the stack. */
#define ALLOC_MAX_WORDS 8
#define BITSET_WORDS(count) (((size_t)(count) + 63) / 64)
#define BITSET(name, index)                                                    \
   ((name)[(index) / 64] & (UINT64_C(1) << ((index) % 64)))
#define BITSET_SET(name, index)                                                \
   ((name)[(index) / 64] |= (UINT64_C(1) << ((index) % 64)))

/* Everything the allocation knows about one value. */
struct value_info {
   /* Positions that define the value's temporary. */
   size_t *defs;
   unsigned def_count;
   /* Positions of the instructions that run under the value. */
   size_t *gates;
   unsigned gate_count;
   /* Where the register is filled. */
   struct lco_mask_reg_point *emit;
   unsigned emit_count;
   /* The hardware supplies the value (a predicate register at the wave's
    * entry); nothing fills it and blocks before it are live. */
   bool entry_def;
};

struct alloc {
   const struct lco_mask_reg_input *in;
   struct lco_mask_reg_assignment *out;
   struct lco_mask_reg_stats *stats;
   const struct lco_cfg *cfg;
   struct value_info *info;
   unsigned values;
   size_t blocks;
   size_t flat_count;

   /* Live at the entry / exit of a block, and the uses / definitions a block
    * holds: bitsets of one bit per value. */
   uint64_t *live_in;
   uint64_t *live_out;
   uint64_t *block_use;
   uint64_t *block_def;

   /* Block-local live hull of every value, in flattened positions.  SIZE_MAX
    * marks "not live in this block". */
   size_t *span_lo;
   size_t *span_hi;

   /* Interference: one bitset per value. */
   uint64_t *interfere;

   bool *materialize;
   bool *needed;
   char *error;
   size_t error_size;
};

struct colour_order {
   unsigned value;
   unsigned degree;
   unsigned span;
};

static bool
alloc_fail(struct alloc *alloc, const char *format, ...)
{
   if (alloc->error && alloc->error_size) {
      va_list args;
      va_start(args, format);
      vsnprintf(alloc->error, alloc->error_size, format, args);
      va_end(args);
   }
   return false;
}

static bool
same_value(const struct lco_index *a, const struct lco_index *b)
{
   return a->kind == b->kind && a->reg_class == b->reg_class &&
          a->value == b->value;
}

static bool
is_predicate(const struct lco_index *index)
{
   return index->kind == LCO_INDEX_FIXED &&
          index->reg_class == LCO_REG_LANE_MASK &&
          index->value >= LCO_PREDICATE_BASE &&
          index->value < LCO_PREDICATE_END;
}

static size_t
block_first(const struct alloc *alloc, size_t block)
{
   return alloc->in->block_first[block];
}

/* The last flattened position of a block: one before the next block's first, or
 * the end of the stream for the last block. */
static size_t
block_last(const struct alloc *alloc, size_t block)
{
   const size_t next = block + 1 < alloc->blocks
                          ? block_first(alloc, block + 1)
                          : alloc->flat_count;
   return next > block_first(alloc, block) ? next - 1
                                           : block_first(alloc, block);
}

static size_t
position_block(const struct alloc *alloc, size_t position)
{
   return alloc->in->flat_block[position];
}

static bool
span_live(const struct alloc *alloc, unsigned value, size_t block)
{
   return alloc->span_lo[(size_t)value * alloc->blocks + block] != SIZE_MAX;
}

static void
span_of(const struct alloc *alloc, unsigned value, size_t block, size_t *lo,
        size_t *hi)
{
   const size_t index = (size_t)value * alloc->blocks + block;
   *lo = alloc->span_lo[index];
   *hi = alloc->span_hi[index];
}

static bool
grow_positions(size_t **items, unsigned *count, size_t position)
{
   size_t *grown = realloc(*items, (*count + 1) * sizeof(*grown));
   if (!grown)
      return false;
   grown[*count] = position;
   *items = grown;
   ++*count;
   return true;
}

static bool
add_point(struct alloc *alloc, unsigned value, size_t position, bool before)
{
   struct value_info *info = &alloc->info[value];
   struct lco_mask_reg_point *grown =
      realloc(info->emit, (info->emit_count + 1) * sizeof(*grown));
   if (!grown)
      return alloc_fail(alloc, "out of memory");
   grown[info->emit_count++] = (struct lco_mask_reg_point){
      .block = (uint32_t)position_block(alloc, position),
      .position = position,
      .before = before,
   };
   info->emit = grown;
   return true;
}

/* The nearest block that dominates both.  Walks the dominator tree from the
 * deeper block up; SIZE_MAX when the graph has no dominator tree. */
static size_t
nearest_common_dominator(const struct lco_cfg *cfg, size_t a, size_t b)
{
   if (!cfg || !cfg->idom || !cfg->depth || a >= cfg->block_count ||
       b >= cfg->block_count || !cfg->reachable[a] || !cfg->reachable[b])
      return SIZE_MAX;
   while (a != b) {
      if (cfg->depth[a] > cfg->depth[b])
         a = cfg->idom[a];
      else if (cfg->depth[b] > cfg->depth[a])
         b = cfg->idom[b];
      else
         a = cfg->idom[a], b = cfg->idom[b];
   }
   return a;
}

/* Where a value with one definition is filled: the last block that dominates
 * every instruction the value gates, at the first of those gates inside it.  A
 * value gated in one block is filled there, so two arms of an if that never run
 * together share a register; a value gated in two sibling arms is filled where
 * they split. */
static bool
place_single_definition(struct alloc *alloc, unsigned value)
{
   struct value_info *info = &alloc->info[value];
   const size_t def = info->defs[0];

   /* The instruction that produces the value can write a lane-mask register
    * itself, so there is nothing to copy: the value is owned from its
    * definition, and the allocation has to keep the register free from there
    * (a longer range than filling it at the first use, and the honest one when
    * no copy is emitted). */
   if (alloc->in->can_write_register && alloc->in->can_write_register[value]) {
      alloc->out[value].writes_register = true;
      return add_point(alloc, value, def, false);
   }

   size_t block = position_block(alloc, def);
   if (alloc->cfg) {
      size_t common = SIZE_MAX;
      for (unsigned i = 0; i < info->gate_count; ++i) {
         const size_t gate_block = position_block(alloc, info->gates[i]);
         common = common == SIZE_MAX
                     ? gate_block
                     : nearest_common_dominator(alloc->cfg, common, gate_block);
         if (common == SIZE_MAX)
            break;
      }
      if (common != SIZE_MAX && lco_cfg_dominates(alloc->cfg, block, common))
         block = common;
      else
         /* No place that dominates every gate: fill after the definition and
          * let the dominator check below reject the program if a gate is not
          * covered. */
         block = position_block(alloc, def);
   }

   size_t position = SIZE_MAX;
   for (unsigned i = 0; i < info->gate_count; ++i)
      if (position_block(alloc, info->gates[i]) == block &&
          info->gates[i] < position)
         position = info->gates[i];
   if (position == SIZE_MAX) {
      /* The value is gated in blocks the chosen one does not contain: fill at
       * the definition and let the check below decide. */
      position = def;
      return add_point(alloc, value, position, false);
   }
   /* A value read before it is written cannot be filled at the read: the
    * temporary holds the previous iteration's value (or nothing). */
   if (block == position_block(alloc, def) && position <= def)
      return alloc_fail(alloc, "mask value %u is read before its definition",
                        alloc->in->values[value].value);
   return add_point(alloc, value, position, true);
}

/* Backward liveness over the control-flow graph: a block's live-in set is its
 * upward-exposed uses plus what its successors need and the block does not
 * define.  A plain fixpoint: the graphs the selector builds are small, and
 * iterating to quiescence is cheaper to get right than an ordering. */
static bool
compute_liveness(struct alloc *alloc)
{
   const size_t words = BITSET_WORDS(alloc->values);
   const size_t blocks = alloc->blocks;
   alloc->live_in = calloc(blocks * words, sizeof(*alloc->live_in));
   alloc->live_out = calloc(blocks * words, sizeof(*alloc->live_out));
   alloc->block_use = calloc(blocks * words, sizeof(*alloc->block_use));
   alloc->block_def = calloc(blocks * words, sizeof(*alloc->block_def));
   if (!alloc->live_in || !alloc->live_out || !alloc->block_use ||
       !alloc->block_def)
      return alloc_fail(alloc, "out of memory");

   for (unsigned v = 0; v < alloc->values; ++v) {
      const struct value_info *info = &alloc->info[v];
      if (info->entry_def && info->gate_count)
         BITSET_SET(alloc->block_def, v);
      for (unsigned i = 0; i < info->emit_count; ++i)
         BITSET_SET(alloc->block_def + (size_t)info->emit[i].block * words, v);
      for (unsigned i = 0; i < info->gate_count; ++i) {
         const size_t gate = info->gates[i];
         const size_t block = position_block(alloc, gate);
         bool covered = false;
         for (unsigned k = 0; k < info->emit_count && !covered; ++k) {
            const struct lco_mask_reg_point *point = &info->emit[k];
            if ((size_t)point->block != block)
               continue;
            covered = point->before ? point->position <= gate
                                    : point->position < gate;
         }
         if (!covered)
            BITSET_SET(alloc->block_use + block * words, v);
      }
   }

   bool changed = true;
   for (size_t round = 0; changed && round < blocks + 8; ++round) {
      changed = false;
      for (size_t b = blocks; b-- > 0;) {
         uint64_t *out = alloc->live_out + b * words;
         uint64_t *in = alloc->live_in + b * words;
         uint64_t successor[ALLOC_MAX_WORDS] = {0};
         for (unsigned s = 0; s < 2; ++s) {
            const uint32_t succ =
               alloc->cfg ? alloc->cfg->succ[s][b] : UINT32_MAX;
            if (succ == UINT32_MAX || succ >= blocks)
               continue;
            const uint64_t *succ_in = alloc->live_in + (size_t)succ * words;
            for (size_t w = 0; w < words; ++w)
               successor[w] |= succ_in[w];
         }
         for (size_t w = 0; w < words; ++w) {
            if (out[w] != successor[w]) {
               out[w] = successor[w];
               changed = true;
            }
         }
         const uint64_t *defs = alloc->block_def + b * words;
         const uint64_t *uses = alloc->block_use + b * words;
         for (size_t w = 0; w < words; ++w) {
            const uint64_t next_in = uses[w] | (out[w] & ~defs[w]);
            if (in[w] != next_in) {
               in[w] = next_in;
               changed = true;
            }
         }
      }
   }
   return true;
}

/* The block-local hull of every value's live range.  Inside one block the
 * positions are totally ordered, so [first, last] is exact up to the gap
 * between two disjoint uses in the same block - no program the selector emits
 * has one.  Across blocks there is no hull at all, which is the point: a value
 * that gates
 * instructions in two sibling arms of an if lives in both, and no flattened
 * interval can say that without also covering everything between them. */
static bool
compute_spans(struct alloc *alloc)
{
   const size_t blocks = alloc->blocks;
   const size_t words = BITSET_WORDS(alloc->values);
   const size_t count = (size_t)alloc->values * blocks;
   alloc->span_lo = malloc(count * sizeof(*alloc->span_lo));
   alloc->span_hi = malloc(count * sizeof(*alloc->span_hi));
   if (!alloc->span_lo || !alloc->span_hi)
      return alloc_fail(alloc, "out of memory");
   for (size_t i = 0; i < count; ++i) {
      alloc->span_lo[i] = SIZE_MAX;
      alloc->span_hi[i] = SIZE_MAX;
   }

   /* Anchors: a gate that runs under the value, or a fill of it. */
   for (unsigned v = 0; v < alloc->values; ++v) {
      const struct value_info *info = &alloc->info[v];
      for (unsigned i = 0; i < info->gate_count; ++i) {
         const size_t p = info->gates[i];
         const size_t block = position_block(alloc, p);
         size_t *lo = &alloc->span_lo[(size_t)v * blocks + block];
         size_t *hi = &alloc->span_hi[(size_t)v * blocks + block];
         if (*lo == SIZE_MAX)
            *lo = p;
         *hi = p;
      }
      for (unsigned i = 0; i < info->emit_count; ++i) {
         const size_t p = info->emit[i].position;
         const size_t block = (size_t)info->emit[i].block;
         size_t *lo = &alloc->span_lo[(size_t)v * blocks + block];
         size_t *hi = &alloc->span_hi[(size_t)v * blocks + block];
         if (*lo == SIZE_MAX || p < *lo)
            *lo = p;
         if (*hi == SIZE_MAX || p > *hi)
            *hi = p;
      }
   }

   for (unsigned v = 0; v < alloc->values; ++v) {
      for (size_t b = 0; b < blocks; ++b) {
         size_t *lo = &alloc->span_lo[(size_t)v * blocks + b];
         size_t *hi = &alloc->span_hi[(size_t)v * blocks + b];
         const bool live_in = BITSET(alloc->live_in + b * words, v);
         const bool live_out = BITSET(alloc->live_out + b * words, v);
         /* A predicate value is live from the wave's entry. */
         if (alloc->info[v].entry_def && b == 0 &&
             (*lo == SIZE_MAX || block_first(alloc, b) < *lo))
            *lo = block_first(alloc, b);
         if (live_in && (*lo == SIZE_MAX || block_first(alloc, b) < *lo))
            *lo = block_first(alloc, b);
         /* Flowing out of the block keeps the register busy to its last
          * instruction: the successor reads the same register. */
         if (live_out && (*hi == SIZE_MAX || block_last(alloc, b) > *hi))
            *hi = block_last(alloc, b);
         if (*lo == SIZE_MAX) {
            *hi = SIZE_MAX;
            continue;
         }
         if (*hi == SIZE_MAX || *hi < *lo)
            *hi = *lo;
      }
   }
   return true;
}

/* Two values interfere when their live hulls overlap in some block. */
static bool
values_interfere(const struct alloc *alloc, unsigned a, unsigned b)
{
   for (size_t block = 0; block < alloc->blocks; ++block) {
      if (!span_live(alloc, a, block) || !span_live(alloc, b, block))
         continue;
      size_t a_lo, a_hi, b_lo, b_hi;
      span_of(alloc, a, block, &a_lo, &a_hi);
      span_of(alloc, b, block, &b_lo, &b_hi);
      if (a_lo <= b_hi && b_lo <= a_hi)
         return true;
   }
   return false;
}

static bool
build_interference(struct alloc *alloc)
{
   const size_t words = BITSET_WORDS(alloc->values);
   alloc->interfere =
      calloc((size_t)alloc->values * words, sizeof(*alloc->interfere));
   if (!alloc->interfere)
      return false;
   for (unsigned a = 0; a < alloc->values; ++a) {
      for (unsigned b = a + 1; b < alloc->values; ++b) {
         if (!values_interfere(alloc, a, b))
            continue;
         BITSET_SET(alloc->interfere + (size_t)a * words, b);
         BITSET_SET(alloc->interfere + (size_t)b * words, a);
      }
   }
   return true;
}

static bool
interferes_with(const struct alloc *alloc, unsigned a, unsigned b)
{
   const size_t words = BITSET_WORDS(alloc->values);
   return BITSET(alloc->interfere + (size_t)a * words, b);
}

static unsigned
value_span_length(const struct alloc *alloc, unsigned value)
{
   size_t total = 0;
   for (size_t block = 0; block < alloc->blocks; ++block) {
      if (!span_live(alloc, value, block))
         continue;
      size_t lo, hi;
      span_of(alloc, value, block, &lo, &hi);
      total += hi - lo;
   }
   return (unsigned)(total > UINT32_MAX ? UINT32_MAX : total);
}

static int
compare_order(const void *left, const void *right)
{
   const struct colour_order *a = left;
   const struct colour_order *b = right;
   if (a->degree != b->degree)
      return a->degree < b->degree ? 1 : -1;
   if (a->span != b->span)
      return a->span < b->span ? 1 : -1;
   return a->value < b->value ? -1 : (a->value > b->value ? 1 : 0);
}

/* The lowest register none of the value's coloured neighbours holds.
 * LCO_MASK_REG_COUNT when there is none. */
static unsigned
free_register(const struct alloc *alloc, unsigned value, const uint8_t *phys)
{
   bool taken[LCO_MASK_REG_COUNT] = {false};
   for (unsigned other = 0; other < alloc->values; ++other) {
      if (other == value || phys[other] >= LCO_MASK_REG_COUNT)
         continue;
      if (interferes_with(alloc, value, other))
         taken[phys[other]] = true;
   }
   for (unsigned reg = 0; reg < LCO_MASK_REG_COUNT; ++reg)
      if (!taken[reg])
         return reg;
   return LCO_MASK_REG_COUNT;
}

/* An uncoloured value whose neighbours hold every register still fits when one
 * of them moves: a four register file is small enough that this is worth doing
 * instead of spilling. */
static unsigned
free_register_by_moving(const struct alloc *alloc, unsigned value, uint8_t *phys)
{
   for (unsigned other = 0; other < alloc->values; ++other) {
      if (other == value || phys[other] >= LCO_MASK_REG_COUNT ||
          alloc->out[other].fixed || !interferes_with(alloc, value, other))
         continue;
      const uint8_t saved = phys[other];
      phys[other] = LCO_MASK_REG_COUNT;
      const unsigned moved = free_register(alloc, other, phys);
      if (moved < LCO_MASK_REG_COUNT) {
         phys[other] = (uint8_t)moved;
         const unsigned reg = free_register(alloc, value, phys);
         if (reg < LCO_MASK_REG_COUNT)
            return reg;
      }
      phys[other] = saved;
   }
   return LCO_MASK_REG_COUNT;
}

/* A register no other live value holds at this use.
 *
 * A value that was spilled holds a register only at its own uses (it is filled
 * right before each one), so it does not block anything here. */
static unsigned
free_register_at(const struct alloc *alloc, unsigned value, size_t position,
                 const uint8_t *phys)
{
   const size_t block = position_block(alloc, position);
   bool taken[LCO_MASK_REG_COUNT] = {false};
   for (unsigned other = 0; other < alloc->values; ++other) {
      if (other == value || !alloc->needed[other] ||
          phys[other] >= LCO_MASK_REG_COUNT)
         continue;
      if (!span_live(alloc, other, block))
         continue;
      size_t lo, hi;
      span_of(alloc, other, block, &lo, &hi);
      if (position >= lo && position <= hi)
         taken[phys[other]] = true;
   }
   for (unsigned reg = 0; reg < LCO_MASK_REG_COUNT; ++reg)
      if (!taken[reg])
         return reg;
   return LCO_MASK_REG_COUNT;
}

/* Is the register quiet between two uses of the value?  Holding it across the
 * gap is only safe when no other live value writes it there: a use that finds
 * another value's mask in the register would be gated by the wrong one. */
static bool
register_quiet_between(const struct alloc *alloc, unsigned value, size_t from,
                       size_t to, unsigned reg, const uint8_t *phys)
{
   for (unsigned other = 0; other < alloc->values; ++other) {
      if (other == value || !alloc->needed[other] || phys[other] != reg)
         continue;
      for (size_t block = 0; block < alloc->blocks; ++block) {
         if (!span_live(alloc, other, block))
            continue;
         size_t lo, hi;
         span_of(alloc, other, block, &lo, &hi);
         if (hi > from && lo < to)
            return false;
      }
   }
   return true;
}

/* Spill a value at its uses: it keeps no register, and every instruction it
 * gates is preceded by a copy into a register that no live value holds there.
 * Consecutive uses that can share a register share one copy.
 *
 * This is the four-register class running out of registers - the normal
 * allocation result for a program that keeps five masks live, not an error.  It
 * returns false only when even the use has no register free, which means every
 * register holds a value that is live *at that instruction*; the caller then
 * falls back to filling before every gated instruction in the program. */
static bool
spill_at_uses(struct alloc *alloc, unsigned value, const uint8_t *phys)
{
   struct value_info *info = &alloc->info[value];
   struct lco_mask_reg_assignment *assignment = &alloc->out[value];
   /* An attempt may be retried after another value was spilled to free a
    * register, so start from nothing. */
   free(assignment->gate_phys);
   free(assignment->gate_positions);
   assignment->gate_phys = calloc(info->gate_count ? info->gate_count : 1,
                                  sizeof(*assignment->gate_phys));
   assignment->gate_positions =
      calloc(info->gate_count ? info->gate_count : 1,
             sizeof(*assignment->gate_positions));
   if (!assignment->gate_phys || !assignment->gate_positions)
      return false;
   assignment->emit_count = 0;
   /* The fills recorded so far belong to the colouring that just failed. */
   info->emit_count = 0;

   size_t run_start = SIZE_MAX;
   unsigned run_reg = LCO_MASK_REG_COUNT;
   for (unsigned i = 0; i < info->gate_count; ++i) {
      const size_t position = info->gates[i];
      const unsigned reg = free_register_at(alloc, value, position, phys);
      if (reg >= LCO_MASK_REG_COUNT)
         return false;
      const bool reuse =
         run_reg == reg &&
         register_quiet_between(alloc, value, run_start, position, reg, phys);
      if (!reuse) {
         if (!add_point(alloc, value, position, true))
            return false;
         run_start = position;
         run_reg = reg;
      }
      assignment->gate_positions[i] = position;
      assignment->gate_phys[i] = (uint8_t)reg;
   }
   assignment->spilled = true;
   assignment->gate_count = info->gate_count;
   assignment->phys = LCO_MASK_REG_COUNT;
   return true;
}

/* The values that hold a register at this use.  One of them has to give way
 * when the value being spilled finds no register: it is spilled itself and the
 * register it held becomes free at this instruction. */
static unsigned
holders_at(const struct alloc *alloc, unsigned value, size_t position,
           const uint8_t *phys, unsigned *holders, unsigned capacity)
{
   const size_t block = position_block(alloc, position);
   unsigned count = 0;
   for (unsigned other = 0; other < alloc->values; ++other) {
      if (other == value || !alloc->needed[other] || alloc->out[other].fixed ||
          phys[other] >= LCO_MASK_REG_COUNT)
         continue;
      if (!span_live(alloc, other, block))
         continue;
      size_t lo, hi;
      span_of(alloc, other, block, &lo, &hi);
      if (position < lo || position > hi)
         continue;
      if (count < capacity)
         holders[count] = other;
      ++count;
   }
   return count;
}

/* Give the value a register at every use, spilling whatever is in the way.
 *
 * A program that keeps five masks live has to lose something: either the fifth
 * value keeps no register and is filled before each of its uses, or a value it
 * runs into gives up its register and is filled before its own.  Spilling the
 * cheapest of them - the one with the fewest uses - costs fewer copies than
 * making every gated instruction copy its value, which is the fallback the
 * caller resorts to when even this cannot find a register. */
static bool
spill_value(struct alloc *alloc, unsigned value, uint8_t *phys, unsigned depth)
{
   if (spill_at_uses(alloc, value, phys)) {
      phys[value] = LCO_MASK_REG_COUNT;
      return true;
   }
   if (depth >= LCO_MASK_REG_COUNT + 1)
      return false;
   /* The first use that has no register free is the one to break up. */
   unsigned holders[LCO_MASK_REG_COUNT];
   size_t blocked = SIZE_MAX;
   unsigned holder_count = 0;
   for (unsigned i = 0; i < alloc->info[value].gate_count; ++i) {
      const size_t position = alloc->info[value].gates[i];
      holder_count = holders_at(alloc, value, position, phys, holders,
                                LCO_MASK_REG_COUNT);
      if (holder_count > 0 && free_register_at(alloc, value, position, phys) >=
                                 LCO_MASK_REG_COUNT) {
         blocked = position;
         break;
      }
   }
   if (blocked == SIZE_MAX)
      return false;
   /* Cheapest first: the value with the fewest uses costs the fewest copies.
    * Only the ones that fit the array are candidates; the array holds every
    * register the file has, so a longer list cannot exist. */
   const unsigned stored = holder_count < LCO_MASK_REG_COUNT
                              ? holder_count
                              : LCO_MASK_REG_COUNT;
   unsigned victim = UINT32_MAX;
   unsigned best = UINT32_MAX;
   for (unsigned i = 0; i < stored; ++i) {
      const unsigned candidate = holders[i];
      if (alloc->out[candidate].spilled)
         continue;
      const unsigned uses = alloc->info[candidate].gate_count;
      if (uses < best) {
         best = uses;
         victim = candidate;
      }
   }
   if (victim == UINT32_MAX)
      return false;
   if (!spill_value(alloc, victim, phys, depth + 1))
      return false;
   return spill_value(alloc, value, phys, depth + 1);
}

/* The register the per-use fallback copies into: one no value the hardware
 * supplies (a predicate the selector wrote) sits in. */
static bool
pick_per_use_register(struct alloc *alloc, uint8_t *out)
{
   bool taken[LCO_MASK_REG_COUNT] = {false};
   for (unsigned v = 0; v < alloc->values; ++v)
      if (alloc->out[v].fixed && alloc->out[v].needed)
         taken[alloc->out[v].phys] = true;
   for (unsigned reg = LCO_MASK_REG_COUNT; reg-- > 0;)
      if (!taken[reg]) {
         *out = (uint8_t)reg;
         return true;
      }
   return alloc_fail(alloc,
                     "every lane mask register holds a mask the selector "
                     "named, so nothing is left to copy a mask into");
}

/* The peak number of values live in one block: the pressure the file has to
 * hold.  Reported rather than acted on. */
static unsigned
peak_pressure(const struct alloc *alloc)
{
   unsigned peak = 0;
   for (size_t block = 0; block < alloc->blocks; ++block) {
      unsigned live = 0;
      for (unsigned v = 0; v < alloc->values; ++v)
         if (span_live(alloc, v, block))
            ++live;
      if (live > peak)
         peak = live;
   }
   return peak;
}

/* A value that gates instructions must be reachable from the point it is filled
 * - the emitter copies it there, so a gate that point does not dominate would
 * read whatever the register held. */
static bool
check_dominance(struct alloc *alloc)
{
   if (!alloc->cfg)
      return true;
   for (unsigned v = 0; v < alloc->values; ++v) {
      const struct value_info *info = &alloc->info[v];
      if (!alloc->needed[v] || info->entry_def)
         continue;
      /* A value with several definitions is filled at each of them, so a gate
       * needs one fill that dominates it, not every fill to do so. */
      for (unsigned g = 0; g < info->gate_count; ++g) {
         const size_t gate = info->gates[g];
         const size_t gate_block = position_block(alloc, gate);
         bool covered = false;
         for (unsigned i = 0; i < info->emit_count && !covered; ++i) {
            const struct lco_mask_reg_point *point = &info->emit[i];
            if ((size_t)point->block == gate_block)
               covered = point->before ? point->position <= gate
                                       : point->position < gate;
            else
               covered = lco_cfg_dominates(alloc->cfg, point->block,
                                           gate_block);
         }
         if (!covered)
            return alloc_fail(alloc,
                              "no definition of mask value %u dominates the "
                              "instruction it gates in block %zu",
                              alloc->in->values[v].value, gate_block);
      }
   }
   return true;
}

bool
lco_mask_reg_allocate(const struct lco_mask_reg_input *input,
                      struct lco_mask_reg_assignment *assignment,
                      struct lco_mask_reg_stats *stats, char *error,
                      size_t error_size)
{
   struct lco_mask_reg_stats local = {0};
   if (!stats)
      stats = &local;
   memset(stats, 0, sizeof(*stats));
   if (error && error_size)
      error[0] = '\0';
   if (!input || !assignment || !input->value_count)
      return true;
   if (BITSET_WORDS(input->value_count) > ALLOC_MAX_WORDS) {
      if (error && error_size)
         snprintf(error, error_size,
                  "more mask values than the allocator holds");
      return false;
   }

   struct alloc alloc = {
      .in = input,
      .out = assignment,
      .stats = stats,
      .values = input->value_count,
      .blocks = input->block_count,
      .flat_count = input->flat_count,
      .error = error,
      .error_size = error_size,
   };
   struct lco_cfg cfg = {0};
   const bool cfg_ready = lco_cfg_build(input->program, &cfg) &&
                          cfg.resolvable &&
                          cfg.block_count == input->block_count;
   /* The dominator tree decides where a value with one definition is filled, so
    * a program whose tree cannot be built keeps the definition as the fill
    * point and is checked against the flat order instead. */
   if (cfg_ready)
      lco_cfg_compute_idom(&cfg);
   alloc.cfg = cfg.idom ? &cfg : NULL;

   bool ok = true;
   alloc.info = calloc(alloc.values, sizeof(*alloc.info));
   alloc.materialize = calloc(alloc.values, sizeof(*alloc.materialize));
   alloc.needed = calloc(alloc.values, sizeof(*alloc.needed));
   if (!alloc.info || !alloc.materialize || !alloc.needed)
      ok = alloc_fail(&alloc, "out of memory");

   /* Definitions and gates of every value, in one pass over the stream. */
   for (size_t p = 0; p < alloc.flat_count && ok; ++p) {
      struct lco_instr *instr = input->flat_instr[p];
      const uint32_t governing = input->governing[p];
      if (governing != UINT32_MAX && !grow_positions(&alloc.info[governing].gates,
                                                     &alloc.info[governing].gate_count,
                                                     p))
         ok = alloc_fail(&alloc, "out of memory");
      for (unsigned d = 0; d < instr->num_defs && ok; ++d) {
         const struct lco_index def = instr->defs[d];
         if (def.kind != LCO_INDEX_TEMP)
            continue;
         for (unsigned v = 0; v < alloc.values; ++v)
            if (input->values[v].kind == LCO_INDEX_TEMP &&
                same_value(&def, &input->values[v]) &&
                !grow_positions(&alloc.info[v].defs, &alloc.info[v].def_count, p))
               ok = alloc_fail(&alloc, "out of memory");
      }
   }

   /* Which values need a register at all, and where they are filled. */
   for (unsigned v = 0; v < alloc.values && ok; ++v) {
      const struct lco_index *value = &input->values[v];
      assignment[v] = (struct lco_mask_reg_assignment){
         .phys = LCO_MASK_REG_PER_USE,
         .fixed = is_predicate(value),
      };
      alloc.needed[v] = alloc.info[v].gate_count > 0;
      assignment[v].needed = alloc.needed[v];
      if (assignment[v].fixed) {
         assignment[v].phys = (uint8_t)(value->value - LCO_PREDICATE_BASE);
         alloc.info[v].entry_def = true;
         continue;
      }
      if (value->kind != LCO_INDEX_TEMP) {
         ok = alloc_fail(&alloc,
                         "a %s value gates instructions; the emission needs a "
                         "mask value",
                         value->kind == LCO_INDEX_CONSTANT ? "constant"
                                                           : "undefined");
         break;
      }
      alloc.materialize[v] = true;
      if (!alloc.needed[v])
         continue;
      if (!alloc.info[v].def_count) {
         ok = alloc_fail(&alloc, "mask value %u has no definition",
                         value->value);
         break;
      }
      if (alloc.info[v].def_count > 1) {
         for (unsigned i = 0; i < alloc.info[v].def_count && ok; ++i)
            ok = add_point(&alloc, v, alloc.info[v].defs[i], false);
      } else {
         ok = place_single_definition(&alloc, v);
      }
   }

   if (ok)
      ok = compute_liveness(&alloc);
   if (ok)
      ok = compute_spans(&alloc);
   if (ok)
      ok = check_dominance(&alloc);
   if (ok && !build_interference(&alloc))
      ok = alloc_fail(&alloc, "out of memory");

   uint8_t *phys = NULL;
   struct colour_order *order = NULL;
   if (ok) {
      phys = calloc(alloc.values, sizeof(*phys));
      order = calloc(alloc.values, sizeof(*order));
      if (!phys || !order)
         ok = alloc_fail(&alloc, "out of memory");
   }
   if (ok) {
      unsigned count = 0;
      for (unsigned v = 0; v < alloc.values; ++v) {
         if (assignment[v].fixed) {
            phys[v] = assignment[v].phys;
            continue;
         }
         phys[v] = LCO_MASK_REG_PER_USE;
         if (!alloc.needed[v])
            continue;
         unsigned degree = 0;
         for (unsigned other = 0; other < alloc.values; ++other)
            if (other != v && alloc.needed[other] &&
                interferes_with(&alloc, v, other))
               ++degree;
         order[count++] = (struct colour_order){
            .value = v,
            .degree = degree,
            .span = value_span_length(&alloc, v),
         };
      }
      qsort(order, count, sizeof(*order), compare_order);
      for (unsigned i = 0; i < count; ++i) {
         const unsigned v = order[i].value;
         const unsigned reg = free_register(&alloc, v, phys);
         if (reg < LCO_MASK_REG_COUNT)
            phys[v] = (uint8_t)reg;
      }
      for (unsigned i = 0; i < count; ++i) {
         const unsigned v = order[i].value;
         if (phys[v] >= LCO_MASK_REG_COUNT)
            phys[v] = (uint8_t)free_register_by_moving(&alloc, v, phys);
      }
      for (unsigned i = 0; i < count && ok; ++i) {
         const unsigned v = order[i].value;
         if (phys[v] < LCO_MASK_REG_COUNT) {
            assignment[v].phys = phys[v];
            continue;
         }
         if (!spill_value(&alloc, v, phys, 0)) {
            /* Some use has no register free: every register holds a value that
             * is live at that very instruction.  Then every gated instruction
             * copies its own value first, which is correct because no
             * instruction ever reads a register it did not just write. */
            stats->fallback = true;
            if (!pick_per_use_register(&alloc, &stats->per_use_register))
               ok = false;
            break;
         }
      }
      if (ok && stats->fallback) {
         for (unsigned v = 0; v < alloc.values; ++v) {
            free(assignment[v].gate_phys);
            free(assignment[v].gate_positions);
            assignment[v].gate_phys = NULL;
            assignment[v].gate_positions = NULL;
            assignment[v].spilled = false;
            assignment[v].emit_count = 0;
            assignment[v].phys = assignment[v].fixed ? assignment[v].phys
                                                     : LCO_MASK_REG_PER_USE;
         }
      }
   }

   if (ok) {
      unsigned registers = 0;
      for (unsigned v = 0; v < alloc.values; ++v) {
         const struct lco_mask_reg_assignment *a = &assignment[v];
         if (!a->needed)
            continue;
         if (a->spilled) {
            ++stats->spilled;
            for (unsigned i = 0; i < a->gate_count; ++i)
               if (a->gate_phys[i] + 1u > registers)
                  registers = a->gate_phys[i] + 1u;
            continue;
         }
         if (a->phys + 1u > registers)
            registers = a->phys + 1u;
      }
      stats->registers = registers;
      stats->peak_live = peak_pressure(&alloc);
      for (unsigned v = 0; v < alloc.values; ++v) {
         bool seen = false;
         for (size_t b = 0; b < alloc.blocks; ++b) {
            if (!span_live(&alloc, v, b))
               continue;
            size_t lo, hi;
            span_of(&alloc, v, b, &lo, &hi);
            if (!seen)
               assignment[v].begin = lo;
            if (hi > assignment[v].end)
               assignment[v].end = hi;
            seen = true;
         }
      }
   }

   if (alloc.info)
      for (unsigned v = 0; v < alloc.values; ++v) {
         free(alloc.info[v].defs);
         free(alloc.info[v].gates);
         /* The fill points are the caller's once the allocation succeeds: they
          * are what the emission copies a value into its register at. */
         if (ok) {
            assignment[v].emit = alloc.info[v].emit;
            assignment[v].emit_count = alloc.info[v].emit_count;
         } else {
            free(alloc.info[v].emit);
         }
      }
   free(alloc.info);
   free(alloc.materialize);
   free(alloc.needed);
   free(alloc.live_in);
   free(alloc.live_out);
   free(alloc.block_use);
   free(alloc.block_def);
   free(alloc.span_lo);
   free(alloc.span_hi);
   free(alloc.interfere);
   free(phys);
   free(order);
   lco_cfg_finish(&cfg);
   return ok;
}
