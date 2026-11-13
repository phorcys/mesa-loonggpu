/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_cfg.h"
#include "lco_alloc.h"
#include "lco_effects.h"
#include "lco_ra_predicates.h"
#include "lco_liveness.h"
#include "lco_ra_internal.h"
#include "lco_ra_intervals.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Establish fill points and CFG live segments for the gate operands.
 * The interval allocator owns physical residency and split-use locations. */

/* The value table is bounded by LCO_MASK_MAX_VALUES (4096), so a bitset never
 * needs more than 64 words and the buffers below can live on the stack. */
#define ALLOC_MAX_WORDS 64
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
   /* Ordinary operands also keep a directly written predicate alive. */
   size_t *reads;
   unsigned read_count;
   /* Where the register is filled. */
   struct lco_mask_reg_point *emit;
   unsigned emit_count;
};

struct alloc {
   const struct lco_mask_reg_input *in;
   struct lco_mask_reg_assignment *out;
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

   /* Block-local live hull in read/write phases (2*p and 2*p+1).  SIZE_MAX
    * marks "not live in this block". */
   struct lco_ra_segment *segments;
   bool *needed;
   enum lco_mask_alloc_failure failure;
   char *error;
   size_t error_size;
};

static bool
alloc_fail(struct alloc *alloc, const char *format, ...)
{
   if (alloc->failure == LCO_MASK_ALLOC_FAILURE_NONE)
      alloc->failure = LCO_MASK_ALLOC_FAILURE_GENERIC;
   if (alloc->error && alloc->error_size) {
      va_list args;
      va_start(args, format);
      vsnprintf(alloc->error, alloc->error_size, format, args);
      va_end(args);
   }
   return false;
}

static bool
alloc_oom(struct alloc *alloc)
{
   alloc->failure = LCO_MASK_ALLOC_FAILURE_OUT_OF_MEMORY;
   return alloc_fail(alloc, "out of memory");
}

static bool
alloc_fail_non_dominating(struct alloc *alloc, const char *format, ...)
{
   alloc->failure = LCO_MASK_ALLOC_FAILURE_NON_DOMINATING;
   if (alloc->error && alloc->error_size) {
      va_list args;
      va_start(args, format);
      vsnprintf(alloc->error, alloc->error_size, format, args);
      va_end(args);
   }
   return false;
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
   return alloc->segments[(size_t)value * alloc->blocks + block].first != SIZE_MAX;
}

static void
span_of(const struct alloc *alloc, unsigned value, size_t block, size_t *lo,
        size_t *hi)
{
   const size_t index = (size_t)value * alloc->blocks + block;
   *lo = alloc->segments[index].first;
   *hi = alloc->segments[index].last;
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
      return alloc_oom(alloc);
   grown[info->emit_count++] = (struct lco_mask_reg_point){
      .block = (uint32_t)position_block(alloc, position),
      .position = position,
      .before = before,
   };
   info->emit = grown;
   return true;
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
                     : lco_cfg_common_dominator(alloc->cfg, common, gate_block);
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
compute_fill_liveness(struct alloc *alloc)
{
   bool has_fills = false;
   for (unsigned v = 0; v < alloc->values; ++v)
      has_fills |= alloc->needed[v] && !alloc->out[v].fixed && !alloc->out[v].writes_register;
   if (!has_fills)
      return true;

   const size_t words = BITSET_WORDS(alloc->values);
   const size_t blocks = alloc->blocks;
   alloc->live_in = calloc(blocks * words, sizeof(*alloc->live_in));
   alloc->live_out = calloc(blocks * words, sizeof(*alloc->live_out));
   alloc->block_use = calloc(blocks * words, sizeof(*alloc->block_use));
   alloc->block_def = calloc(blocks * words, sizeof(*alloc->block_def));
   if (!alloc->live_in || !alloc->live_out || !alloc->block_use ||
       !alloc->block_def)
      return alloc_oom(alloc);

   for (unsigned v = 0; v < alloc->values; ++v) {
      const struct value_info *info = &alloc->info[v];
      if (alloc->out[v].fixed || alloc->out[v].writes_register)
         continue;
      for (unsigned i = 0; i < info->emit_count; ++i)
         BITSET_SET(alloc->block_def + (size_t)info->emit[i].block * words, v);
      for (unsigned i = 0; i < info->gate_count + info->read_count; ++i) {
         const size_t gate = i < info->gate_count ? info->gates[i] : info->reads[i - info->gate_count];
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

   lco_solve_live_sets(alloc->cfg, words, alloc->block_use, alloc->block_def, NULL,
                       alloc->live_in, alloc->live_out);
   return true;
}



/* PJ2 and scalar operands are read before the result is published. A
 * spilled gate filled immediately before its consumer occupies the read
 * phase. A direct definition or a fill after an instruction starts at the
 * write phase. Edges carry a live value through both endpoint phases. */
static bool
compute_spans(struct alloc *alloc, const struct lco_liveness *live)
{
   const size_t blocks = alloc->blocks;
   const size_t words = BITSET_WORDS(alloc->values);
   const size_t count = (size_t)alloc->values * blocks;
   alloc->segments = calloc(count, sizeof(*alloc->segments));
   if (!alloc->segments)
      return alloc_oom(alloc);
   for (size_t i = 0; i < count; ++i)
      alloc->segments[i] = (struct lco_ra_segment){SIZE_MAX, SIZE_MAX};

   /* Anchors: a gate that runs under the value, or a fill of it. */
   for (unsigned v = 0; v < alloc->values; ++v) {
      const struct value_info *info = &alloc->info[v];
      if (alloc->out[v].fixed)
         continue;
      for (unsigned i = 0; i < info->gate_count + info->read_count; ++i) {
         const size_t p = i < info->gate_count ? info->gates[i] : info->reads[i - info->gate_count];
         const size_t block = position_block(alloc, p);
         const size_t phase = 2 * p;
         size_t *lo = &alloc->segments[(size_t)v * blocks + block].first;
         size_t *hi = &alloc->segments[(size_t)v * blocks + block].last;
         if (*lo == SIZE_MAX || phase < *lo)
            *lo = phase;
         if (*hi == SIZE_MAX || phase > *hi)
            *hi = phase;
      }
      for (unsigned i = 0; i < info->emit_count; ++i) {
         const size_t p = info->emit[i].position;
         const size_t block = (size_t)info->emit[i].block;
         const size_t phase = 2 * p + !info->emit[i].before;
         size_t *lo = &alloc->segments[(size_t)v * blocks + block].first;
         size_t *hi = &alloc->segments[(size_t)v * blocks + block].last;
         if (*lo == SIZE_MAX || phase < *lo)
            *lo = phase;
         if (*hi == SIZE_MAX || phase > *hi)
            *hi = phase;
      }
   }

   for (unsigned v = 0; v < alloc->values; ++v) {
      const struct lco_mask_reg_assignment *home = &alloc->out[v];
      if (home->fixed || !alloc->needed[v]) {
         for (size_t b = 0; b < blocks; ++b)
            alloc->segments[(size_t)v * blocks + b].last = 0;
         continue;
      }
      const uint32_t temp = alloc->in->values[v].value;
      for (size_t b = 0; b < blocks; ++b) {
         size_t *lo = &alloc->segments[(size_t)v * blocks + b].first;
         size_t *hi = &alloc->segments[(size_t)v * blocks + b].last;
         /* Empty blocks propagate liveness but own no physical instruction
          * positions. Their first ordinal belongs to the next nonempty block. */
         if (block_first(alloc, b) == alloc->in->block_first[b + 1]) {
            *lo = SIZE_MAX;
            *hi = 0;
            continue;
         }
         const bool live_in = home->writes_register ? lco_liveness_live_in(live, b, temp)
                                                    : BITSET(alloc->live_in + b * words, v);
         const bool live_out = home->writes_register ? lco_liveness_live_out(live, b, temp)
                                                     : BITSET(alloc->live_out + b * words, v);
         if (live_in && (*lo == SIZE_MAX || 2 * block_first(alloc, b) < *lo))
            *lo = 2 * block_first(alloc, b);
         /* Flowing out of the block keeps the register busy to its last
          * instruction: the successor reads the same register. */
         if (live_out && (*hi == SIZE_MAX || 2 * block_last(alloc, b) + 1 > *hi))
            *hi = 2 * block_last(alloc, b) + 1;
         if (*lo == SIZE_MAX) {
            *hi = 0;
            continue;
         }
         if (*hi == SIZE_MAX || *hi < *lo)
            *hi = *lo;
      }
   }
   return true;
}

static bool
measure_peak_pressure(struct alloc *alloc, struct lco_mask_reg_stats *stats)
{
   int *delta = calloc(2 * alloc->flat_count + 1, sizeof(*delta));
   if (!delta)
      return alloc_oom(alloc);
   for (unsigned v = 0; v < alloc->values; ++v) {
      if (!alloc->info[v].gate_count || alloc->out[v].fixed)
         continue;
      for (size_t b = 0; b < alloc->blocks; ++b) {
         if (!span_live(alloc, v, b))
            continue;
         size_t first, last;
         span_of(alloc, v, b, &first, &last);
         ++delta[first];
         --delta[last + 1];
      }
   }
   int live = 0;
   for (size_t phase = 0; phase < 2 * alloc->flat_count; ++phase) {
      live += delta[phase];
      unsigned fixed = alloc->in->occupied ? alloc->in->occupied[phase / 2] : 0;
      fixed = (fixed >> (4 * (phase % 2))) & 15u;
      const unsigned gate = alloc->in->governing[phase / 2];
      if (!(phase & 1) && fixed == (1u << LCO_MASK_REG_COUNT) - 1 &&
          gate != UINT32_MAX && !alloc->out[gate].fixed) {
         free(delta);
         alloc->failure = LCO_MASK_ALLOC_FAILURE_EXHAUSTED;
         return alloc_fail(alloc, "all predicate slots are live at a gate of t%u",
                           alloc->in->values[gate].value);
      }
      stats->peak_live = MAX2(stats->peak_live, (unsigned)live + util_bitcount(fixed));
   }
   free(delta);
   return true;
}

/* A value that gates instructions must be reachable from the point it is filled
 * - the emitter copies it there, so a gate that point does not dominate would
 * read whatever the register held. */
static bool
check_dominance(struct alloc *alloc)
{
   if (!alloc->cfg)
      return true;
   /* An edge copy defines a block parameter on its own path. Propagate
    * "can enter without a fill" from launch, stopping at each block's
    * first fill. A loop backedge cannot establish the first iteration. */
   size_t *first = malloc(alloc->blocks * sizeof(*first));
   bool *missing = calloc(alloc->blocks, sizeof(*missing));
   if (!first || !missing) {
      free(first);
      free(missing);
      return alloc_oom(alloc);
   }
   bool ok = true;
   for (unsigned v = 0; v < alloc->values && ok; ++v) {
      const struct value_info *info = &alloc->info[v];
      if (!alloc->needed[v] || alloc->out[v].fixed)
         continue;
      memset(first, 0xff, alloc->blocks * sizeof(*first));
      memset(missing, 0, alloc->blocks * sizeof(*missing));
      missing[0] = true;
      for (unsigned i = 0; i < info->emit_count; ++i) {
         const struct lco_mask_reg_point *p = &info->emit[i];
         first[p->block] = MIN2(first[p->block], p->position + !p->before);
      }
      bool changed;
      do {
         changed = false;
         for (size_t b = 0; b < alloc->blocks; ++b) {
            if (!missing[b] || first[b] != SIZE_MAX)
               continue;
            for (unsigned e = 0; e < 2; ++e) {
               uint32_t succ = alloc->cfg->succ[e][b];
               if (succ != UINT32_MAX && !missing[succ]) {
                  changed = true;
                  missing[succ] = true;
               }
            }
         }
      } while (changed);
      for (unsigned g = 0; g < info->gate_count + info->read_count && ok; ++g) {
         size_t gate = g < info->gate_count ? info->gates[g] : info->reads[g - info->gate_count];
         size_t b = position_block(alloc, gate);
         if (missing[b] && gate < first[b]) {
            if (!info->gate_count) {
               /* A conditional definition may legally feed a don't-care
                * data input. Only promote values proved on all paths. */
               alloc->out[v].needed = false;
               alloc->out[v].writes_register = false;
               break;
            }
            ok = alloc_fail_non_dominating(alloc,
               "mask value %u has an unfilled incoming path at block %zu",
               alloc->in->values[v].value, b);
         }
      }
   }
   free(first);
   free(missing);
   return ok;
}

bool
lco_ra_place_predicates(const struct lco_mask_reg_input *input,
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
      stats->failure = LCO_MASK_ALLOC_FAILURE_GENERIC;
      if (error && error_size)
         snprintf(error, error_size,
                  "more mask values than the allocator holds");
      return false;
   }

   struct alloc alloc = {
      .in = input,
      .out = assignment,
      .values = input->value_count,
      .blocks = input->block_count,
      .flat_count = input->flat_count,
      .error = error,
      .error_size = error_size,
   };
   alloc.cfg = input->cfg;
   if (!alloc.cfg || !alloc.cfg->resolvable || !alloc.cfg->idom ||
       alloc.cfg->block_count != alloc.blocks) {
      stats->failure = LCO_MASK_ALLOC_FAILURE_GENERIC;
      if (error && error_size)
         snprintf(error, error_size, "predicate placement requires resolved control flow and dominance");
      return false;
   }

   bool ok = true;
   alloc.info = calloc(alloc.values, sizeof(*alloc.info));
   alloc.needed = calloc(alloc.values, sizeof(*alloc.needed));
   if (!alloc.info || !alloc.needed)
      ok = alloc_oom(&alloc);

   /* Every temporary has one id in the program. Use the same identity for
    * explicit data reads, tied carry writes and the implicit PJ2 use. */
   const size_t temps = input->program->next_temp;
   uint32_t *by_temp = calloc(MAX2(temps, 1), sizeof(*by_temp));
   if (!by_temp)
      ok = alloc_oom(&alloc);
   for (unsigned v = 0; v < alloc.values && ok; ++v) {
      const struct lco_index x = input->values[v];
      if (x.kind == LCO_INDEX_TEMP && x.value < temps)
         by_temp[x.value] = v + 1;
   }
   for (size_t p = 0; p < alloc.flat_count && ok; ++p) {
      const struct lco_instr *instr = input->flat_instr[p];
      const uint32_t governing = input->governing[p];
      if (governing != UINT32_MAX && governing >= alloc.values) {
         ok = alloc_fail(&alloc, "invalid gate value at instruction %zu", p);
         break;
      }
      if (governing != UINT32_MAX && !grow_positions(&alloc.info[governing].gates,
                                                     &alloc.info[governing].gate_count, p))
         ok = alloc_oom(&alloc);
      for (unsigned d = 0; d < lco_instr_write_count(instr) && ok; ++d) {
         const struct lco_index def = lco_instr_write_operand(instr, d);
         if (def.kind != LCO_INDEX_TEMP || def.value >= temps || !by_temp[def.value])
            continue;
         struct value_info *info = &alloc.info[by_temp[def.value] - 1];
         if (!grow_positions(&info->defs, &info->def_count, p))
            ok = alloc_oom(&alloc);
      }
      for (unsigned j = 0; j < instr->num_srcs && ok; ++j) {
         const struct lco_index src = instr->srcs[j];
         if (src.kind != LCO_INDEX_TEMP || src.value >= temps || !by_temp[src.value])
            continue;
         const unsigned v = by_temp[src.value] - 1;
         if (input->can_write_register && input->can_write_register[v] &&
             !grow_positions(&alloc.info[v].reads, &alloc.info[v].read_count, p))
            ok = alloc_oom(&alloc);
      }
   }
   free(by_temp);

   /* Which values need a register at all, and where they are filled. */
   for (unsigned v = 0; v < alloc.values && ok; ++v) {
      const struct lco_index *value = &input->values[v];
      assignment[v] = (struct lco_mask_reg_assignment){
         .fixed = is_predicate(value),
      };
      alloc.needed[v] = alloc.info[v].gate_count || alloc.info[v].read_count;
      assignment[v].needed = alloc.needed[v];
      if (assignment[v].fixed) {
         if (!input->occupied)
            ok = alloc_fail(&alloc, "physical gate requires slot liveness");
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

   bool need_live = false;
   for (unsigned v = 0; ok && v < alloc.values; ++v)
      need_live |= assignment[v].writes_register;
   struct lco_liveness live = {0};
   if (ok && need_live && !lco_liveness_build_with_cfg(input->program, alloc.cfg, &live))
      ok = alloc_oom(&alloc);
   if (ok)
      ok = compute_fill_liveness(&alloc);
   if (ok)
      ok = compute_spans(&alloc, &live);
   if (ok)
      ok = check_dominance(&alloc);
   if (ok)
      ok = measure_peak_pressure(&alloc, stats);
   lco_liveness_finish(&live);

   if (alloc.info)
      for (unsigned v = 0; v < alloc.values; ++v) {
         free(alloc.info[v].defs);
         free(alloc.info[v].gates);
         free(alloc.info[v].reads);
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
   free(alloc.needed);
   free(alloc.live_in);
   free(alloc.live_out);
   free(alloc.block_use);
   free(alloc.block_def);
   free(alloc.segments);
   stats->failure = alloc.failure;
   return ok;
}
