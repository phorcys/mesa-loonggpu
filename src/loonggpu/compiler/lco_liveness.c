/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_alloc.h"
#include "lco_flags.h"
#include "lco_effects.h"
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

/* Propagate the presence of a previous definition. When no definition can
 * arrive from any predecessor, even a partial write begins the lifetime. */
static void
lco_reaching_temps(const struct lco_program *program, const struct lco_cfg *cfg,
                   size_t words, uint64_t *incoming, uint64_t *local,
                   uint64_t *seen, uint64_t *redefined)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind != LCO_INDEX_TEMP || def.value >= program->next_temp)
               continue;
            if (lco_bit_test(seen, def.value))
               lco_bit_set(redefined, def.value);
            lco_bit_set(seen, def.value);
            lco_bit_set(local + b * words, def.value);
         }
      }
   }

   /* Ordinary SSA results start a fresh lifetime at their defining
    * instruction, including on the next iteration. A temporary with multiple defining
    * instructions can carry contributions from earlier writes. */
   for (size_t b = 0; b < program->block_count; ++b)
      for (size_t w = 0; w < words; ++w)
         local[b * words + w] &= redefined[w];

   bool changed;
   do {
      changed = false;
      for (size_t b = 0; b < program->block_count; ++b) {
         for (unsigned edge = 0; edge < 2; ++edge) {
            const uint32_t succ = cfg->succ[edge][b];
            if (succ >= program->block_count)
               continue;
            uint64_t *next = incoming + succ * words;
            for (size_t w = 0; w < words; ++w) {
               const uint64_t bits = incoming[b * words + w] | local[b * words + w];
               changed |= (bits & ~next[w]) != 0;
               next[w] |= bits;
            }
         }
      }
   } while (changed);
}

/* gen and kill may describe whole values or the portion of a value resident
 * in a constrained register file. Both must reach the same CFG fixpoint. */
void
lco_solve_live_sets(const struct lco_cfg *cfg, size_t words, const uint64_t *gen,
                    const uint64_t *kill, const uint64_t *edge_uses, uint64_t *in, uint64_t *out)
{
   bool changed;
   do {
      changed = false;
      for (size_t pos = cfg->block_count; pos-- > 0;) {
         size_t b = cfg->layout_valid ? cfg->layout_order[pos] : pos;
         uint32_t a = cfg->succ[0][b], c = cfg->succ[1][b];
         const uint64_t *left = a < cfg->block_count ? in + a * words : NULL;
         const uint64_t *right = c < cfg->block_count ? in + c * words : NULL;
         for (size_t w = 0; w < words; ++w) {
            size_t at = b * words + w;
            out[at] = (left ? left[w] : 0) | (right ? right[w] : 0) |
                      (edge_uses ? edge_uses[at] : 0);
            uint64_t live = gen[at] | (out[at] & ~kill[at]);
            changed |= live != in[at];
            in[at] = live;
         }
      }
   } while (changed);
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

   bool ok = lco_liveness_build_with_cfg(program, &cfg, liveness);
   lco_cfg_finish(&cfg);
   return ok;
}

bool
lco_liveness_build_with_cfg(const struct lco_program *program, const struct lco_cfg *cfg,
                            struct lco_liveness *liveness)
{
   memset(liveness, 0, sizeof(*liveness));
   liveness->block_count = cfg->block_count;
   liveness->temp_count = program->next_temp;
   liveness->resolvable = cfg->resolvable;
   liveness->words = ((size_t)liveness->temp_count + 63) / 64;

   if (!liveness->block_count || !liveness->temp_count) {
      /* Nothing to solve; a built-but-empty result is the honest answer. */
      liveness->words = 0;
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
   liveness->resources = calloc(blocks, sizeof(*liveness->resources));
   uint64_t *def = calloc(sets, sizeof(uint64_t));
   uint64_t *scratch = calloc(words, sizeof(uint64_t));
   uint64_t *defined = calloc(words, sizeof(uint64_t));
   if (!liveness->live_in || !liveness->live_out || !liveness->gen ||
       !liveness->kill || !liveness->temp_class || !liveness->resources || !def || !scratch ||
       !defined) {
      free(def);
      free(scratch);
      free(defined);
      lco_liveness_finish(liveness);
      return false;
   }
   memset(liveness->temp_class, LCO_REG_CLASS_COUNT, liveness->temp_count);

   /* Reuse the result buffers as scratch before the backward solve. */
   lco_reaching_temps(program, cfg, words, liveness->live_in, liveness->live_out,
                      scratch, defined);

   memset(liveness->live_out, 0, sets * sizeof(uint64_t));

   /* Up-exposed uses and definitions per block.  Sources are walked before
    * the definitions of the same instruction because the hardware reads
    * before it writes, so a two-address operand is a use of the old value. */
   for (size_t b = 0; b < blocks; ++b) {
      const struct lco_block *block = program->blocks[b];
      memset(defined, 0, words * sizeof(uint64_t));
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         lco_resource_live_add(&liveness->resources[b],
            lco_instr_predicate_reads(instr) | (lco_instr_reads_scc(instr) << LCO_RESOURCE_SCC),
            lco_instr_predicate_writes(instr) | (lco_instr_defines_scc(instr) << LCO_RESOURCE_SCC));
         /* A phi defines at entry. Its inputs are read at predecessor exits.
          * live_out was scratch for reaching definitions and is now available
          * to collect those reads, including implicit gate/coverage operands. */
         const bool phi = lco_opcode_infos[instr->opcode].is_phi;
         if (phi) {
            size_t edges = cfg->pred_start[b + 1] - cfg->pred_start[b];
            if (!lco_phi_has_inputs(instr, edges)) {
               liveness->resolvable = false;
            } else {
               for (size_t e = 0; e < edges; ++e) {
                  size_t pred = cfg->preds[cfg->pred_start[b] + e];
                  struct lco_index src = lco_phi_input(instr, program->blocks[pred], e);
                  /* The edge transfer into a VGPR is itself a masked write. */
                  struct lco_index gate = program->blocks[pred]->exit_gate;
                  if (instr->defs[0].reg_class == LCO_REG_VGPR &&
                      gate.kind == LCO_INDEX_TEMP && gate.value < liveness->temp_count) {
                     liveness->temp_class[gate.value] = gate.reg_class;
                     lco_bit_set(liveness->live_out + pred * words, gate.value);
                  }
                  if (src.kind == LCO_INDEX_TEMP && src.value < liveness->temp_count) {
                     liveness->temp_class[src.value] = src.reg_class;
                     lco_bit_set(liveness->live_out + pred * words, src.value);
                  }
               }
            }
         }
         for (unsigned s = 0; !phi && s < instr->num_srcs; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind != LCO_INDEX_TEMP || src.value >= liveness->temp_count)
               continue;
            liveness->temp_class[src.value] = (uint8_t)src.reg_class;
            if (!lco_bit_test(defined, src.value))
               lco_bit_set(lco_set_at(liveness->gen, words, b), src.value);
         }
         /* An execution-domain mask is a real read even though it is metadata
          * rather than an ordinary source operand.  Omitting it makes every
          * downstream pressure query believe a gated value is dead at the
          * instruction that actually consumes it. */
         const struct lco_index domain = instr->gate;
         if (domain.kind == LCO_INDEX_TEMP &&
             domain.value < liveness->temp_count) {
            liveness->temp_class[domain.value] =
               (uint8_t)domain.reg_class;
            if (!lco_bit_test(defined, domain.value))
               lco_bit_set(lco_set_at(liveness->gen, words, b),
                           domain.value);
         }
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index value = instr->defs[d];
            if (value.kind != LCO_INDEX_TEMP ||
                value.value >= liveness->temp_count)
               continue;
            liveness->temp_class[value.value] = (uint8_t)value.reg_class;
            if (lco_instr_may_write_partial(instr, value) &&
                lco_bit_test(liveness->live_in + b * words, value.value))
               continue;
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

   memset(liveness->live_in, 0, sets * sizeof(uint64_t));
   /* Reuse the temporary definition sets for the result of the solve. */
   uint64_t *edge_uses = liveness->live_out;
   liveness->live_out = def;

   lco_resource_live_solve(cfg, liveness->resources);
   lco_solve_live_sets(cfg, words, liveness->gen, liveness->kill,
                       edge_uses, liveness->live_in, liveness->live_out);

   free(edge_uses);
   free(scratch);
   free(defined);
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
   free(liveness->resources);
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

/* Phi reads happen after the last instruction of the corresponding
 * predecessor, even when that instruction produces the input itself. */
typedef void (*lco_note_use_fn)(void *, struct lco_index, uint32_t, uint32_t);

static bool
visit_temp_uses(const struct lco_program *program, const struct lco_cfg *cfg,
                const struct lco_instr *instr, uint32_t b, uint32_t i,
                lco_note_use_fn note, void *data)
{
   if (lco_opcode_infos[instr->opcode].is_phi) {
      size_t edges = cfg->pred_start[b + 1] - cfg->pred_start[b];
      if (!lco_phi_has_inputs(instr, edges))
         return false;
      for (size_t e = 0; e < edges; ++e) {
         uint32_t pred = cfg->preds[cfg->pred_start[b] + e];
         const struct lco_block *block = program->blocks[pred];
         struct lco_index src = lco_phi_input(instr, block, e);
         if (src.kind == LCO_INDEX_TEMP)
            note(data, src, pred, block->instruction_count);
         if (instr->defs[0].reg_class == LCO_REG_VGPR && block->exit_gate.kind == LCO_INDEX_TEMP)
            note(data, block->exit_gate, pred, block->instruction_count);
      }
   } else {
      for (unsigned s = 0; s < instr->num_srcs; ++s) {
         struct lco_index src = instr->srcs[s];
         if (src.kind == LCO_INDEX_TEMP)
            note(data, src, b, i);
      }
   }
   if (instr->gate.kind == LCO_INDEX_TEMP)
      note(data, instr->gate, b, i);
   return true;
}

static void
interval_note_use(void *data, struct lco_index src, uint32_t b, uint32_t i)
{
   struct lco_live_intervals *intervals = data;
   uint32_t t = src.value;
   if (t >= intervals->temp_count)
      return;
   intervals->reg_class[t] = src.reg_class;
   if (intervals->use_count[t] != UINT32_MAX)
      ++intervals->use_count[t];
   if (intervals->last_use_block[t] == UINT32_MAX || b > intervals->last_use_block[t] ||
       (b == intervals->last_use_block[t] && i > intervals->last_use_instr[t])) {
      intervals->last_use_block[t] = b;
      intervals->last_use_instr[t] = i;
   }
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
   struct lco_cfg cfg = {0};
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if ((lco_opcode_infos[instr->opcode].is_phi && !cfg.pred_start && !lco_cfg_build(program, &cfg)) ||
             !visit_temp_uses(program, &cfg, instr, b, i, interval_note_use, intervals)) {
            lco_live_intervals_finish(intervals);
            lco_cfg_finish(&cfg);
            return false;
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
   intervals->has_phis = cfg.pred_start != NULL;
   lco_cfg_finish(&cfg);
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

bool
lco_live_out_requires_pin(const struct lco_liveness *liveness,
                          const struct lco_live_intervals *intervals,
                          size_t block, uint32_t temp)
{
   if (!liveness || !intervals || block >= liveness->block_count ||
       temp >= intervals->temp_count || temp >= liveness->temp_count ||
       intervals->last_use_block[temp] == UINT32_MAX ||
       intervals->last_use_block[temp] > block)
      return false;
   return lco_liveness_live_out(liveness, block, temp);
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


/* The occupancy of each register class at every instruction, as a difference
 * array over the program's linear instruction positions.  Two of a temporary's
 * ranges that are disjoint still occupy one register each in the model; the
 * *union* correction below is what keeps the gap between them accounted. */
static int *
lco_regclass_liveness_delta(const struct lco_program *program,
                            const struct lco_live_ranges *ranges,
                            enum lco_reg_class reg_class, size_t *total)
{
   *total = 0;
   for (size_t b = 0; b < program->block_count; ++b)
      *total += program->blocks[b]->instruction_count;
   if (*total == 0)
      return NULL;
   int *delta = calloc(*total + 1, sizeof(*delta));
   if (!delta)
      return NULL;
   /* A loop-carried value keeps one register until the end of its loop, whether
    * or not it is read there: that reservation is what the allocator does with
    * lco_program_mark_loop_carried, and modelling the value's live ranges
    * without it describes a different program.  Measured on an 8x8 accumulator
    * block: the sweep says 82 values, the allocation needs 150, and the loop is
    * the difference. */
   uint32_t *pins = lco_live_range_pin_ends(program, ranges);
   if (ranges->temp_count && !pins) {
      free(delta);
      return NULL;
   }
   for (uint32_t t = 0; t < ranges->temp_count; ++t) {
      /* One de-SSA register is the same physical register from its first
       * definition to the last read of its last definition, so its occupancy is
       * the *union* of its ranges.  Charging each range on its own leaves the gap
       * between two definitions unaccounted: the model then reports a peak far
       * below what the allocator is holding, and the spill stops while the
       * allocation still fails (measured on matmul_q8_0_q8_1_s: ours_peak=41
       * with the allocator holding 249 of 252 slots).  lco_spill_last_def_pos
       * already charges that tail in the *selection*'s held count; this is the
       * same correction in the model the retry loop reads. */
      const struct lco_live_range *first = NULL, *last = NULL;
      for (uint32_t d = 0; d < ranges->count[t]; ++d) {
         const struct lco_live_range *range =
            &ranges->ranges[ranges->start[t] + d];
         if (range->reg_class != reg_class)
            continue;
         if (!first || range->def_block < first->def_block ||
             (range->def_block == first->def_block &&
              range->def_instr < first->def_instr))
            first = range;
         if (!last || range->end_block > last->end_block ||
             (range->end_block == last->end_block &&
              range->end_instr > last->end_instr))
            last = range;
      }
      if (!first || !last)
         continue;
      size_t begin = 0, end = 0;
      for (size_t b = 0; b < program->block_count; ++b) {
         if (b < first->def_block)
            begin += program->blocks[b]->instruction_count;
         if (b < last->end_block)
            end += program->blocks[b]->instruction_count;
      }
      begin += first->def_instr;
      end += last->end_instr;
      if (pins && t < program->next_temp && pins[t] != UINT32_MAX &&
          pins[t] < program->block_count) {
         size_t pinned_end = 0;
         for (size_t b = 0; b <= pins[t]; ++b)
            pinned_end += program->blocks[b]->instruction_count;
         if (pinned_end && pinned_end - 1 > end)
            end = pinned_end - 1;
      }
      if (end >= *total)
         end = *total - 1;
      if (begin > end || begin >= *total)
         continue;
      ++delta[begin];
      --delta[end + 1];
   }
   lco_free(pins);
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
lco_ir_spill_class_pressure(const struct lco_program *program,
                            const struct lco_live_ranges *ranges,
                            enum lco_reg_class reg_class, unsigned *max_live,
                            uint32_t *at_block, uint32_t *at_instr)
{
   return lco_ir_spill_class_pressure_with(program, ranges, NULL, reg_class,
                                           max_live, at_block, at_instr);
}

bool
lco_ir_spill_class_pressure_with(const struct lco_program *program,
                                 const struct lco_live_ranges *ranges,
                                 const struct lco_liveness *live,
                                 enum lco_reg_class reg_class,
                                 unsigned *max_live, uint32_t *at_block,
                                 uint32_t *at_instr)
{
   if (!program)
      return false;
   /* A graphics shader has no workgroup LDS carrier.  Its spill path parks
    * values in the per-invocation scratch buffer, and the RA walk uses linear
    * live ranges for that carrier.  Keep the planning metric in the same
    * coordinate space: the block-local CFG counter treats the inserted
    * scratch reload/address values as simultaneously live at the linear peak
    * and can make every retry look stagnant.  Compute/LDS spill still uses the
    * path-sensitive model because mutually-exclusive branches are common in
    * generated kernels. */
   if (reg_class == LCO_REG_VGPR &&
       program->stage != MESA_SHADER_COMPUTE)
      return lco_ir_spill_pressure(program, ranges, max_live, at_block,
                                   at_instr);
   /* The spill decision must use the same path-sensitive pressure model as the
    * allocator.  A linear range sweep treats values from mutually exclusive
    * branches as simultaneously live in layout order; on llama's matmul this
    * inflated a real 253-register demand to 324 and caused the compiler to
    * rewrite almost one hundred values before RA had even run.  The explicit
    * post-RA retry still supplies slots_wanted when tuple/pinning demand is
    * known only to RA, so using CFG pressure here does not hide a real failure. */
   struct lco_live_pressure pressure = {0};
   if (!lco_live_pressure_build_with(program, &pressure, live))
      return false;
   unsigned best = 0;
   uint32_t best_block = 0, best_instr = 0;
   for (uint32_t b = 0; b < pressure.block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (uint32_t i = 0; i < block->instruction_count; ++i) {
         const uint32_t *before = lco_live_pressure_before(&pressure, b, i);
         const uint32_t *after = lco_live_pressure_after(&pressure, b, i);
         if (!before || !after)
            continue;
         const unsigned value = before[reg_class] > after[reg_class]
                                   ? before[reg_class]
                                   : after[reg_class];
         if (value > best) {
            best = value;
            best_block = b;
            best_instr = i;
         }
      }
   }
   lco_live_pressure_finish(&pressure);
   /* What the allocator will actually hold: the same sweep with loop-carried
    * pins charged, which is the number the register file sees.  The CFG model
    * above answers "how many values are live at once", and on a block whose
    * values are all loop-carried the two disagree by the pin reservation
    * (measured on corpora/pressure_block.comp: 82 against an allocation of 150).
    * Printed rather than used, because switching the spill trigger to the
    * pinned number re-opens the inflation the CFG model was introduced for. */
   if (reg_class == LCO_REG_VGPR && lco_flag_value(LCO_FLAG_IR_SPILL_STATS)) {
      size_t total = 0;
      int *delta = lco_regclass_liveness_delta(program, ranges, reg_class,
                                               &total);
      if (delta) {
         unsigned live = 0, pinned_peak = 0;
         for (size_t i = 0; i < total; ++i) {
            live += (unsigned)delta[i];
            if (live > pinned_peak)
               pinned_peak = live;
         }
         fprintf(stderr, "ir-spill: model peak cfg=%u pinned=%u%c", best,
                 pinned_peak, 10);
         free(delta);
         /* Reported, not used: on llama.cpp's mul_mat_vec_q8_0_q8_1_f32 the
          * pinned model reports 518 registers for a 252-register file while the
          * allocator holds 249, and driving the plan from it made the spill plan
          * 148 slots per round and thrash (measured on hardware, 2026-11-06).
          * The post-RA retry supplies the real number when the allocator
          * refuses, so the plan keeps the CFG peak. */
      }
   }
   if (max_live)
      *max_live = best;
   if (at_block)
      *at_block = best_block;
   if (at_instr)
      *at_instr = best_instr;
   return true;
}

bool
lco_ir_spill_pressure(const struct lco_program *program,
                      const struct lco_live_ranges *ranges, unsigned *max_live,
                      uint32_t *at_block, uint32_t *at_instr)
{
   size_t total = 0;
   int *delta = lco_regclass_liveness_delta(program, ranges, LCO_REG_VGPR,
                                            &total);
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
      while (b < program->block_count &&
             rest >= program->blocks[b]->instruction_count) {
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

/* The first program point where more definitions are live than the limit
 * allows.  Spilling at the global peak is not enough when the excess appears
 * earlier: allocation fails at the first over-limit point, not at the peak, so
 * the values parked there would not be the ones it complains about.  Same
 * difference-array sweep as lco_ir_spill_pressure, stopping early. */
bool
lco_ir_spill_class_first_over(const struct lco_program *program,
                              const struct lco_live_ranges *ranges,
                              enum lco_reg_class reg_class, unsigned limit,
                              uint32_t *at_block, uint32_t *at_instr)
{
   if (!program)
      return false;
   if (reg_class == LCO_REG_VGPR) {
      size_t total = 0;
      int *delta = lco_regclass_liveness_delta(program, ranges, reg_class,
                                               &total);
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
   struct lco_live_pressure pressure = {0};
   if (!lco_live_pressure_build(program, &pressure))
      return false;
   bool found = false;
   for (uint32_t b = 0; b < pressure.block_count && !found; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (uint32_t i = 0; i < block->instruction_count; ++i) {
         const uint32_t *before = lco_live_pressure_before(&pressure, b, i);
         const uint32_t *after = lco_live_pressure_after(&pressure, b, i);
         if (!before || !after)
            continue;
         const unsigned value = before[reg_class] > after[reg_class]
                                   ? before[reg_class]
                                   : after[reg_class];
         if (value > limit) {
            if (at_block)
               *at_block = b;
            if (at_instr)
               *at_instr = i;
            found = true;
            break;
         }
      }
   }
   lco_live_pressure_finish(&pressure);
   return found;
}

bool
lco_ir_spill_first_over(const struct lco_program *program,
                        const struct lco_live_ranges *ranges, unsigned limit,
                        uint32_t *at_block, uint32_t *at_instr)
{
   return lco_ir_spill_class_first_over(program, ranges, LCO_REG_VGPR, limit,
                                        at_block, at_instr);
}

/* The 64-bit source forms that take their pair from a single source slot: the
 * allocator still has to keep that pair adjacent, even though the instruction
 * names only one of the two registers.  Every other wide read either declares a
 * source group or names both halves as separate sources, which the window scan
 * below sees.  (Same opcodes as the generated table's "vop1_wide_src" format.) */
static bool
group_pair_from_one_slot(enum lco_opcode opcode)
{
   switch (opcode) {
   case LCO_OPCODE_V_FCVT_F32_F64:
   case LCO_OPCODE_V_FCVT_I32_F64:
   case LCO_OPCODE_V_FCVT_U32_F64:
   case LCO_OPCODE_V_FREXP_EXP_I32_F64:
      return true;
   default:
      return false;
   }
}

/* A group of values the pass cannot move one word at a time: a definition or
 * source group is read as one contiguous window, and a single member parked on
 * its own would leave the reader naming a register that no longer holds the
 * other half.
 *
 * What pins a group is a *window read* of it - an instruction that declares a
 * source group, one of the pair-from-one-slot forms above, a wide form that
 * produces a pair, or a single instruction naming two of its members.  A group
 * whose members are only ever read as individual 32-bit operands is not pinned:
 * parking one of them is sound, because the definition's adjacency is all the
 * hardware asked for and it happened at the definition.  The pass used to pin
 * every definition group unconditionally, which kept values in registers for the
 * whole span between two such reads for no reason.
 *
 * The answer is a property of the program, not of a candidate, so it is computed
 * once and shared by every consumer - asking it per candidate turned one victim
 * selection into a quadratic scan of the whole program and was repeated for every
 * spill round. */
static uint8_t *
lco_ir_spill_grouped_flags(const struct lco_program *program,
                           const struct lco_live_ranges *ranges)
{
   const uint32_t temp_count = ranges->temp_count;
   uint8_t *grouped = calloc(temp_count ? temp_count : 1, 1);
   if (!grouped)
      return NULL;
   /* The flat index of the instruction that defines each definition group, so a
    * read can be attributed to the group it pins. */
   uint32_t *group_of = malloc((temp_count ? temp_count : 1) * sizeof(*group_of));
   if (!group_of) {
      free(grouped);
      return NULL;
   }
   for (uint32_t t = 0; t < temp_count; ++t)
      group_of[t] = UINT32_MAX;
   uint32_t flat = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *blk = program->blocks[b];
      for (size_t i = 0; i < blk->instruction_count; ++i, ++flat) {
         const struct lco_instr *instr_i = blk->instructions[i];
         if (lco_opcode_infos[instr_i->opcode].def_group_size < 2)
            continue;
         for (unsigned d = 0; d < instr_i->num_defs; ++d) {
            const struct lco_index def = instr_i->defs[d];
            if (def.kind == LCO_INDEX_TEMP && def.value < temp_count)
               group_of[def.value] = flat;
         }
      }
   }
   const size_t groups = flat ? flat : 1;
   uint8_t *pinned = calloc(groups, 1);
   if (!pinned) {
      free(group_of);
      free(grouped);
      return NULL;
   }
   flat = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *blk = program->blocks[b];
      for (size_t i = 0; i < blk->instruction_count; ++i, ++flat) {
         const struct lco_instr *instr_i = blk->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr_i->opcode];
         /* A parallel copy reads its sources one slot at a time - it is how the
          * pass itself re-assembles a group - so it never pins what it names,
          * even when two of its slots name members of the same group. */
         const bool parallel_copy = info->is_parallel_copy ||
                                    instr_i->opcode == LCO_OPCODE_P_COPY;
         const bool window_read =
            !parallel_copy &&
            (info->src_group_size > 1 ||
             group_pair_from_one_slot(instr_i->opcode) ||
             info->def_group_size > 1);
         /* An explicit source group names its members in its own slots, so the
          * window is exactly srcs[0..src_group_size-1] whatever the temporary
          * numbers are. */
         if (info->src_group_size > 1) {
            for (unsigned k = 0; k < info->src_group_size &&
                                k < instr_i->num_srcs; ++k) {
               const struct lco_index member = instr_i->srcs[k];
               if (member.kind == LCO_INDEX_TEMP &&
                   member.value < temp_count)
                  grouped[member.value] = 1;
            }
         }
         for (unsigned s = 0; s < instr_i->num_srcs; ++s) {
            const struct lco_index src = instr_i->srcs[s];
            if (src.kind != LCO_INDEX_TEMP || src.value >= temp_count)
               continue;
            /* A descriptor's words are materialised consecutively by the
             * selector, so that window really is src.value + k. */
            const unsigned width = lco_descriptor_width(instr_i, s);
            for (unsigned k = 0; k < width && src.value + k < temp_count; ++k)
               grouped[src.value + k] = 1;
            if (window_read && group_of[src.value] != UINT32_MAX)
               pinned[group_of[src.value]] = 1;
            /* One instruction naming two members of the same group pins it even
             * without a declared window: the two halves are read together. */
            if (parallel_copy)
               continue;
            for (unsigned s2 = s + 1; s2 < instr_i->num_srcs; ++s2) {
               const struct lco_index other = instr_i->srcs[s2];
               if (other.kind != LCO_INDEX_TEMP || other.value >= temp_count)
                  continue;
               if (group_of[other.value] != UINT32_MAX &&
                   group_of[other.value] == group_of[src.value])
                  pinned[group_of[src.value]] = 1;
            }
         }
      }
   }
   flat = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *blk = program->blocks[b];
      for (size_t i = 0; i < blk->instruction_count; ++i, ++flat) {
         const struct lco_instr *instr_i = blk->instructions[i];
         if (lco_opcode_infos[instr_i->opcode].def_group_size < 2 || !pinned[flat])
            continue;
         for (unsigned d = 0; d < instr_i->num_defs; ++d) {
            const struct lco_index def = instr_i->defs[d];
            if (def.kind == LCO_INDEX_TEMP && def.value < temp_count)
               grouped[def.value] = 1;
         }
      }
   }
   free(pinned);
   free(group_of);
   return grouped;
}

/* Test hook: whether the pass refuses to park \p temp on its own because a
 * window read pins its group.  Read-only, and only the tests ask it. */
bool
lco_ir_spill_grouped_temp(const struct lco_program *program,
                          const struct lco_live_ranges *ranges, uint32_t temp)
{
   if (!program || !ranges || temp >= ranges->temp_count)
      return false;
   uint8_t *grouped = lco_ir_spill_grouped_flags(program, ranges);
   if (!grouped)
      return false;
   const bool result = grouped[temp] != 0;
   free(grouped);
   return result;
}

/* The linear position of a temporary last definition, or UINT32_MAX when it
 * has none.
 *
 * The walk keeps a temporary register until its last *definition*, not its
 * last read: every definition writes the same register, so the register
 * cannot be handed to another value while a later definition is still to
 * come.  A hull built from reads alone therefore under-reports the pressure
 * by the tail of every redefined value, and on matmul_q8_0_q8_1_s that tail
 * is the whole loop: the model reported a peak of 91 while the allocator was
 * holding 249 of 252 slots, and the selection stopped proposing victims
 * ("stuck") with two hundred registers it could not see. */
static uint32_t *
lco_spill_last_def_pos(const struct lco_program *program, const uint32_t *base,
                       uint32_t temp_count)
{
   uint32_t *pos = malloc((size_t)(temp_count ? temp_count : 1u) * sizeof(*pos));
   if (!pos)
      return NULL;
   for (uint32_t t = 0; t < temp_count; ++t)
      pos[t] = UINT32_MAX;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind == LCO_INDEX_TEMP && def.value < temp_count)
               pos[def.value] = base[b] + (uint32_t)i;
         }
      }
   }
   return pos;
}

bool
lco_ir_spill_class_pick_victim(
   const struct lco_live_ranges *ranges, const struct lco_program *program,
   enum lco_reg_class reg_class, uint32_t block, uint32_t instr,
   uint32_t spare_from, const uint32_t *rejected, unsigned rejected_count,
   const uint8_t *dockable, uint32_t *victim, uint32_t *victim_def)
{
   uint32_t best_temp = UINT32_MAX, best_def = UINT32_MAX;
   uint32_t best_span = 0, best_cost = 1;
   /* LCO_IR_SPILL_STATS3 reports why candidates were refused.  The
    * multi-definition rejects are ranked with the same span/cost rule as the
    * chosen victim, which answers whether allowing them would have changed the
    * choice. */
   unsigned refused_multi = 0, refused_wraps = 0, refused_group = 0;
   unsigned refused_dockable = 0, refused_window = 0, refused_list = 0;
   uint32_t multi_best_span = 0, multi_best_cost = 1;
   uint32_t multi_best_temp = UINT32_MAX;
   uint32_t multi_best_def = UINT32_MAX;
   uint32_t multi_best_db = UINT32_MAX, multi_best_di = UINT32_MAX;
   uint32_t multi_best_eb = UINT32_MAX, multi_best_ei = UINT32_MAX;
   unsigned multi_best_uses = 0;
   bool multi_best_wraps = false;
   uint8_t *grouped = lco_ir_spill_grouped_flags(program, ranges);
   /* What spilling a value is worth.  Parking it frees its register from the
    * store to its *next read*, and costs a reload for every read after that.
    * The value picked must therefore be the one with the best ratio of freed
    * span to cost, not the one that ends last (which is the accumulator of a
    * loop: read once per element, so it frees almost nothing per reload) and
    * not the one read least often (a chain value read once right after its
    * definition frees nothing at all). */
   uint32_t *uses = calloc(ranges->temp_count, sizeof(*uses));
   uint32_t *next_use = malloc(ranges->temp_count * sizeof(*next_use));
   if (!uses || !next_use || !grouped) {
      free(uses);
      free(next_use);
      free(grouped);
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
         const struct lco_index domain = instr_i->gate;
         if (domain.kind == LCO_INDEX_TEMP &&
             domain.value < ranges->temp_count) {
            ++uses[domain.value];
            next_use[domain.value] = pos;
         }
      }
   }
   for (uint32_t t = 0; t < ranges->temp_count; ++t) {
      for (uint32_t d = 0; d < ranges->count[t]; ++d) {
         const struct lco_live_range *range =
            &ranges->ranges[ranges->start[t] + d];
         if (range->reg_class != reg_class)
            continue;
         /* Never the caller's own spill temporaries, and never a group
          * member: a group is read as one window, so parking a single word
          * breaks it. */
         if (t >= spare_from)
            continue;
         /* A single-definition value can be rewritten by the ordinary spill
          * path.  Multi-definition values are accepted only when the spill
          * pass proved that all definitions are phi copies and all reads are
          * covered by them; the rewrite then stores every definition into one
          * slot.  A wrap *inside* the defining block is a loop-carried value and
          * is now spillable (see lco_live_range_wraps_in_def_block); a wrap into
          * an earlier block is not. */
         if (ranges->count[t] > 1) {
            ++refused_multi;
            if (range->wraps || !dockable || !dockable[t])
               continue;
         }
         /* A wrapped range is not refused here: the caller's dockable set is
          * the legality proof (the definition dominates every reader), and a
          * wrap that satisfies it is a loop-carried value the register held all
          * along.  The counter stays because a caller without that proof still
          * has to refuse one. */
         if (range->wraps && !dockable)
            ++refused_wraps;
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
         if (grouped[t]) {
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
         /* next_use is the earliest read at or after this point (the scan below
          * skips everything before it), so this distance cannot underflow. */
         const uint32_t span =
            next_use[t] == UINT32_MAX
               ? (end > here ? end - here : 0)
               : next_use[t] - here;
         const uint32_t cost = uses[t] + 1;
         if (ranges->count[t] > 1) {
            const uint32_t multi_end =
               range->end_block * 65536u + range->end_instr;
            const uint32_t multi_span =
               next_use[t] == UINT32_MAX
                  ? (multi_end > here ? multi_end - here : 0)
                  : next_use[t] - here;
            if (multi_best_temp == UINT32_MAX ||
                (uint64_t)multi_span * multi_best_cost >
                   (uint64_t)multi_best_span * cost) {
               multi_best_temp = t;
               multi_best_def = d;
               multi_best_db = range->def_block;
               multi_best_di = range->def_instr;
               multi_best_eb = range->end_block;
               multi_best_ei = range->end_instr;
               multi_best_uses = range->use_count;
               multi_best_wraps = range->wraps;
               multi_best_span = multi_span;
               multi_best_cost = cost;
            }
         }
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
         }
      }
   }
   free(uses);
   free(next_use);
   free(grouped);
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS3))
      fprintf(stderr,
              "ir-spill pick: refused multi=%u wraps=%u group=%u dockable=%u "
              "window=%u listed=%u; best multi t=%u def=%u range=%u:%u-%u:%u "
              "uses=%u wraps=%d span=%u cost=%u chosen t=%u span=%u cost=%u "
              "multi_would_win=%d%c",
              refused_multi, refused_wraps, refused_group, refused_dockable,
              refused_window, refused_list, multi_best_temp, multi_best_def,
              multi_best_db, multi_best_di, multi_best_eb, multi_best_ei,
              multi_best_uses, (int)multi_best_wraps, multi_best_span,
              multi_best_cost, best_temp, best_span, best_cost,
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

/* One program point as a linear index: the instructions of the preceding
 * blocks plus this instruction's index - the coordinate both the pressure
 * sweep and the live ranges are built on. */
static uint32_t
lco_spill_position(const uint32_t *base, uint32_t block, uint32_t instr)
{
   return base[block] + instr;
}

void
lco_ir_spill_selection_finish(struct lco_spill_selection *selection)
{
   if (!selection)
      return;
   lco_free(selection->items);
   selection->items = NULL;
   selection->count = 0;
}

/* The last block that must hold each temporary across a loop back edge. */
uint32_t *
lco_live_range_pin_ends(const struct lco_program *program, const struct lco_live_ranges *ranges)
{
   uint32_t temps = program->next_temp;
   if (!temps || ranges->temp_count != temps)
      return NULL;
   uint32_t *pins = lco_malloc((size_t)temps * sizeof(*pins));
   uint32_t *defs = lco_malloc((size_t)temps * sizeof(*defs));
   bool *carried = lco_calloc(temps, sizeof(*carried));
   bool ok = pins && defs && carried;
   if (ok) {
      for (uint32_t t = 0; t < temps; ++t)
         defs[t] = ranges->count[t] ? ranges->ranges[ranges->start[t]].def_block : UINT32_MAX;
      ok = lco_program_mark_loop_carried(program, defs, carried, pins);
   }
   lco_free(defs);
   lco_free(carried);
   if (!ok) {
      lco_free(pins);
      return NULL;
   }
   return pins;
}

/* Is the allocator holding \p temp at the instruction it refused?
 *
 * The sweep this selector walks is a convex-hull model: a value counts as live
 * from its first definition to its last read, so values in mutually exclusive
 * branches count as simultaneous.  The allocator holds something else - the
 * CFG-live values plus everything its pins reserve - and on llama.cpp's
 * matmul_q8_0_q8_1_s the two disagree by 99 registers at the refusal (150 live
 * against 249 held, LCO_RA_FAIL_LIVE plus LCO_DUMP_RA_SLOTS).  Reading the hull
 * there produced a selection that reported "point 223 -> 214" while the
 * allocator's demand did not move for three attempts: the values it parked were
 * hull-live at the point, not held by the allocator there.  So a targeted
 * selection tests the allocator's set, not the hull's.
 *
 * \p at_live is the exact live set before the refused instruction (built by the
 * caller from liveness plus the block's own instructions), and NULL when it
 * could not be built - then the hull test stands alone. */
/* Is \p temp one of the values the allocator was holding?  \p held is the
 * sorted temporary IDs from the refused placement. */
static bool
lco_spill_held_member(const uint32_t *held, unsigned count, uint32_t temp)
{
   if (!held || !count)
      return false;
   unsigned low = 0, high = count;
   while (low < high) {
      const unsigned mid = low + (high - low) / 2;
      if (held[mid] == temp)
         return true;
      if (held[mid] < temp)
         low = mid + 1;
      else
         high = mid;
   }
   return false;
}

static bool
lco_spill_held_at(const uint64_t *at_live, const uint32_t *pin_end,
                  uint32_t temp, uint32_t pin_temps, uint32_t at_block,
                  uint32_t begin, uint32_t at_pos)
{
   if (at_live && ((at_live[temp >> 6] >> (temp & 63)) & 1))
      return true;
   if (!pin_end || temp >= pin_temps || pin_end[temp] == UINT32_MAX)
      return false;
   /* The pin keeps the register from the definition to the end of its block,
    * so it holds here when that block has not been walked past yet. */
   return pin_end[temp] >= at_block && begin <= at_pos;
}


/* How many values the allocator is holding at the refuse point.
 *
 * This is the number a targeted batch is trying to get under the file, so it has
 * to be counted the same way the allocator counts slots: same register class,
 * parkable (the caller's dockable set), not a group member, defined at or before
 * the point, and either CFG-live there or pinned across it.  Counting the hull
 * instead reported 223 on a point the allocator held 249 registers at, which is
 * the whole gap that made three attempts look like progress. */
static unsigned
lco_spill_count_held(const struct lco_live_ranges *ranges,
                     const uint32_t *base,
                     enum lco_reg_class reg_class, const uint8_t *grouped,
                     const uint8_t *dockable, const uint8_t *dock_reasons,
                     const struct lco_ra_conflicts *conflicts,
                     uint32_t spare_from,
                     const uint64_t *at_live, const uint32_t *pin_end,
                     uint32_t pin_temps, uint32_t at_block, uint32_t at_pos,
                     uint32_t total, unsigned *total_out, unsigned *live_out,
                     unsigned *pinned_out)
{
   const uint32_t *ra_held = conflicts ? conflicts->temps : NULL;
   const unsigned ra_held_count = conflicts ? conflicts->count : 0;
   unsigned held = 0;
   unsigned blocked[LCO_SPILL_DOCK_LANE_DOMAIN + 1] = {0};
   unsigned blocked_grouped = 0, blocked_unknown = 0;
   const uint32_t temp_count = ranges->temp_count;
   for (uint32_t t = 0; t < temp_count && t < spare_from; ++t) {
      uint32_t begin = UINT32_MAX;
      for (uint32_t d = 0; d < ranges->count[t]; ++d) {
         const struct lco_live_range *range =
            &ranges->ranges[ranges->start[t] + d];
         if (range->reg_class != reg_class)
            continue;
         const uint32_t pos =
            lco_spill_position(base, range->def_block, range->def_instr);
         if (pos < begin)
            begin = pos;
      }
      if (begin >= total || begin > at_pos || begin == at_pos)
         continue;
      /* The allocator's own set wins when it named one: it is the only
       * account of what a slot is being held for. */
      if (conflicts ? !lco_spill_held_member(ra_held, ra_held_count, t)
                     : !lco_spill_held_at(at_live, pin_end, t, pin_temps,
                                          at_block, begin, at_pos))
         continue;
      /* Two answers, because they lead to different work: the whole held set
       * says whether the model now describes the file the allocator refused,
       * and the parkable subset says whether this pass can act on it.  A held
       * set that is much larger than the parkable one is a dockable-set
       * question, not a selection question. */
      if (total_out)
         ++*total_out;
      if (at_live && ((at_live[t >> 6] >> (t & 63)) & 1)) {
         if (live_out)
            ++*live_out;
      } else if (pinned_out) {
         ++*pinned_out;
      }
      if (grouped[t]) {
         ++blocked_grouped;
         continue;
      }
      if (dockable && !dockable[t]) {
         const unsigned reason = dock_reasons ? dock_reasons[t] : 0u;
         if (reason && reason <= LCO_SPILL_DOCK_LANE_DOMAIN)
            ++blocked[reason];
         else
            ++blocked_unknown;
         continue;
      }
      ++held;
   }
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS)) {
      unsigned owned = 0, parkable_owned = 0;
      for (unsigned i = 0; i < ra_held_count; ++i) {
         const uint32_t t = ra_held[i];
         if (t < spare_from)
            continue;
         ++owned;
         if (dockable && t < (dockable ? spare_from : 0u))
            ++parkable_owned;
      }
      fprintf(stderr,
              "ir-spill: held-set total=%u of-spill=%u%c",
              ra_held_count, owned, 10);
   }
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
      fprintf(stderr,
              "ir-spill: held-blocked grouped=%u unknown=%u not-must-defined=%u "
              "no-use=%u few-defs=%u other=%u not-dominated=%u "
              "wrap-entry=%u lane-domain=%u%c",
              blocked_grouped, blocked_unknown,
              blocked[LCO_SPILL_DOCK_MULTI_NOT_MUST_DEFINED],
              blocked[LCO_SPILL_DOCK_MULTI_NO_USE],
              blocked[LCO_SPILL_DOCK_MULTI_FEW_DEFS],
              blocked[LCO_SPILL_DOCK_MULTI_OTHER],
              blocked[LCO_SPILL_DOCK_NOT_DOMINATED],
              blocked[LCO_SPILL_DOCK_WRAP_ENTRY],
              blocked[LCO_SPILL_DOCK_LANE_DOMAIN], 10);
   return held;
}

/* Choose a spill set, then measure what it did.
 *
 * The pass used to ask a scalar question - "by how many is the peak over the
 * file?" - and then park that many values one at a time, each chosen at a
 * point that was itself a guess (the global peak, the first point over, or the
 * allocator's failure).  Both halves are wrong for the same reason: what the
 * allocator runs out of is a set of values live at one instruction, while what
 * the plan measured was one global number, and nothing connected the two.  The
 * leak was visible in the log as a peak that never fell while the pass spilled
 * value after value up to its slot cap: the values it picked were live at the
 * over point by their convex hull but not at the *instant* the file was
 * exhausted, so each store only added reload code.
 *
 * So the choice is made as a set on a pressure function that is re-measured
 * after every pick:
 *
 *   1. sweep the per-position pressure from the live ranges;
 *   2. take the first position over the limit (later ones may be unreachable
 *      until it is fixed, and the allocator fails at the first, not the
 *      worst);
 *   3. score every value actually live there by the register-time it frees
 *      per reload it costs, and take the best;
 *   4. subtract that range from the sweep and repeat.
 *
 * The loop stops when the measured peak fits and the caller's minimum is met,
 * or when nothing eligible covers an over-limit point - a property of the
 * program, reported instead of silently burning the slot cap.
 */
uint32_t
lco_spill_charge_transfer(uint32_t cost, const struct lco_cfg *cfg, size_t block)
{
   return MIN2(UINT32_MAX, (uint64_t)cost + 1 + lco_cfg_loop_depth(cfg, block));
}

static uint32_t
save_cost(const struct lco_cfg *cfg, size_t block, bool restore)
{
   uint32_t cost = lco_spill_charge_transfer(0, cfg, block);
   return restore ? lco_spill_charge_transfer(cost, cfg, block) : cost;
}

/* A constrained value needs a save at a use if a path carrying its
 * live interval crosses another writer of its physical word. Propagate only over live edges.
 * A loop iteration that executes the definition starts the interval again. */
static void
clobbered_entries(const struct lco_cfg *cfg, const struct lco_liveness *live,
                  const struct lco_block_clobbers *writes, const struct lco_live_range *range,
                  uint32_t temp, bool *lost)
{
   memset(lost, 0, cfg->block_count * sizeof(*lost));
   bool changed;
   do {
      changed = false;
      for (size_t b = 0; b < cfg->block_count; ++b) {
         if (!cfg->reachable[b] || !lco_liveness_live_out(live, b, temp))
            continue;
         bool overwritten = b == range->def_block ? writes[b].last > range->def_instr :
                            lost[b] || writes[b].last != SIZE_MAX;
         if (!overwritten)
            continue;
         for (unsigned arm = 0; arm < 2; ++arm) {
            uint32_t next = cfg->succ[arm][b];
            if (next != UINT32_MAX && !lost[next] && lco_liveness_live_in(live, next, temp)) {
               changed = true;
               lost[next] = true;
            }
         }
      }
   } while (changed);
}

/* Meet at the common dominator of reads that can see a clobber. Prefer
 * the cheapest legal transfer on its dominator chain, then the latest. */
bool
lco_live_range_plan_save(const struct lco_program *program, const struct lco_cfg *cfg,
                         const struct lco_liveness *live, const struct lco_live_range *range,
                         uint32_t temp, const struct lco_block_clobbers *writes, bool *lost,
                         struct lco_split_site *site, bool *needed)
{
   clobbered_entries(cfg, live, writes, range, temp, lost);
   size_t common = SIZE_MAX;
   for (size_t b = 0; b < cfg->block_count; ++b) {
      if (!cfg->reachable[b] || (b != range->def_block && !lco_liveness_live_in(live, b, temp)))
         continue;
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *ins = block->instructions[i];
         for (unsigned k = 0; k < ins->num_srcs; ++k) {
            struct lco_index src = ins->srcs[k];
            if (src.kind != LCO_INDEX_TEMP || src.value != temp)
               continue;
            if (range->def_block == b ? range->def_instr >= i : !lco_cfg_dominates(cfg, range->def_block, b))
               return false;
            /* In the defining block the fallback precedes the first kill
             * after the definition (or the terminator, which reads first). */
            bool overwritten = b == range->def_block ? i > site->at :
                               lost[b] || i > writes[b].first;
            if (overwritten)
               common = common == SIZE_MAX ? b : lco_cfg_common_dominator(cfg, common, b);
         }
      }
   }
   *needed = common != SIZE_MAX;
   if (!*needed)
      return true;
   uint32_t best_cost = save_cost(cfg, site->block, site->restore);
   for (size_t b = common; b != range->def_block; b = cfg->idom[b]) {
      if (!lco_liveness_live_in(live, b, temp) || lost[b] || writes[b].first == SIZE_MAX)
         continue;
      uint32_t cost = save_cost(cfg, b, writes[b].restore_first);
      if (cost < best_cost || (cost == best_cost && site->block == range->def_block)) {
         *site = (struct lco_split_site){b, writes[b].first, writes[b].restore_first};
         best_cost = cost;
      }
   }
   return true;
}

bool
lco_ir_spill_select(const struct lco_program *program,
                    const struct lco_cfg *cfg,
                    const struct lco_liveness *liveness,
                    const struct lco_live_ranges *ranges,
                    enum lco_reg_class reg_class, unsigned limit,
                    unsigned want, uint32_t spare_from,
                    uint32_t at_block, uint32_t at_instr,
                    const uint32_t *rejected, unsigned rejected_count,
                    const uint8_t *dockable,
                    const uint8_t *dock_reasons,
                    struct lco_spill_selection *out)
{
   if (!program || !ranges || !out)
      return false;
   memset(out, 0, sizeof(*out));
   const size_t blocks = program->block_count;
   const uint32_t temp_count = ranges->temp_count;
   uint32_t *base = calloc(blocks + 1, sizeof(*base));
   int *delta = NULL;
   unsigned *live = NULL;
   uint32_t *over = NULL;
   uint8_t *grouped = NULL;
   /* Reads left at or after the point being decided, and where the next one
    * is.  A value's worth is the register-time it frees per reload it costs,
    * so the count is the reads *remaining*: a value read twice before the
    * point and once after costs one reload, not three. */
   uint32_t *next_use = NULL, *reload_cost = NULL;
   uint32_t *last_def = NULL;
   uint8_t *taken = NULL;
   uint32_t scanned_at = UINT32_MAX;
   bool ok = false;

   if (!base)
      return false;
   for (size_t b = 0; b < blocks; ++b)
      base[b + 1] = base[b] + program->blocks[b]->instruction_count;
   const uint32_t total = base[blocks];
   /* A named instruction becomes the whole objective (see the header).  A
    * position outside the program is a caller bug, not a selection result, so
    * treat it as "no target" rather than silently relieving nothing. */
   const bool targeted = at_block != UINT32_MAX && at_block < blocks &&
                         at_instr < program->blocks[at_block]->instruction_count;
   const uint32_t target =
      targeted ? base[at_block] + at_instr : 0;
   const struct lco_ra_conflicts *conflicts =
      targeted && program->ra.conflicts.valid && program->ra.conflicts.file == reg_class
         ? &program->ra.conflicts : NULL;
   out->targeted = targeted;
   /* A targeted selection relieves one instruction, so it measures that
    * instruction: the exact live set before it (liveness, walked back over the
    * block's own instructions) and the pin intervals the allocator will use.
    * Both are only needed in that mode; the untargeted objective is the global
    * peak. The loop pins must describe the current batch for a targeted decision. */
   uint64_t *at_live = NULL;
   uint32_t *pin_end = NULL;
   uint32_t pin_temps = 0;
   if (targeted) {
      if (liveness->resolvable && liveness->temp_count == temp_count && liveness->words) {
         at_live = calloc(liveness->words, sizeof(*at_live));
         if (!at_live)
            goto done;
         memcpy(at_live, liveness->live_out + (size_t)at_block * liveness->words,
                liveness->words * sizeof(*at_live));
         const struct lco_block *point = program->blocks[at_block];
         for (size_t i = point->instruction_count; i-- > at_instr;) {
            const struct lco_instr *instr = point->instructions[i];
            for (unsigned d = 0; d < instr->num_defs; ++d) {
               const struct lco_index def = instr->defs[d];
               if (def.kind == LCO_INDEX_TEMP && def.value < temp_count)
                  at_live[def.value >> 6] &=
                     ~(UINT64_C(1) << (def.value & 63));
            }
            for (unsigned s = 0; s < instr->num_srcs; ++s) {
               const struct lco_index src = instr->srcs[s];
               if (src.kind == LCO_INDEX_TEMP && src.value < temp_count)
                  at_live[src.value >> 6] |= UINT64_C(1) << (src.value & 63);
            }
            const struct lco_index domain = instr->gate;
            if (domain.kind == LCO_INDEX_TEMP && domain.value < temp_count)
               at_live[domain.value >> 6] |= UINT64_C(1) << (domain.value & 63);
         }
      }
      pin_end = lco_live_range_pin_ends(program, ranges);
      if (temp_count && !pin_end)
         goto done;
      pin_temps = temp_count;
   }
   if (total == 0) {
      ok = true;
      goto done;
   }
   delta = calloc((size_t)total + 1, sizeof(*delta));
   live = calloc(total, sizeof(*live));
   over = malloc((size_t)total * sizeof(*over));
   grouped = lco_ir_spill_grouped_flags(program, ranges);
   next_use = malloc((size_t)temp_count * sizeof(*next_use));
   reload_cost = calloc(temp_count ? temp_count : 1, sizeof(*reload_cost));

   unsigned capacity = 16;
   out->items = lco_malloc(capacity * sizeof(*out->items));
   if (!delta || !live || !over || !grouped || !next_use || !reload_cost ||
       !out->items)
      goto done;

   /* Only the program's own values are pressure this pass can relieve.  A
    * temporary at or above the caller's watermark belongs to the spiller - the
    * carrier's descriptor, its block base, the address and result of every
    * reload it has already emitted - and counting those made the measurement
    * depend on the rewrite's own footprint: each attempt added a register the
    * model then reported as pressure, so the peak rose by one per attempt and
    * the pass spilled more to chase a target it was itself moving.  Measured on
    * the 300-value vertex fixture: peak 303 -> 304 -> ... -> 313 over ten
    * attempts while the model had just "freed" 55 registers per attempt. */
   /* Only a targeted selection pays for this: it is the mode that has to
    * describe what the allocator is holding at one instruction, and the
    * half of that description the read-based hull cannot express is the
    * tail of a redefined value (see lco_spill_last_def_pos).  The
    * untargeted objective is the program peak, which the read-based hull
    * already answers, and keeping it there leaves the proactive pass and
    * its budget baseline alone. */
   if (targeted) {
      last_def = lco_spill_last_def_pos(program, base, temp_count);
      if (!last_def)
         goto done;
   }
   for (uint32_t t = 0; t < temp_count && t < spare_from; ++t) {
      for (uint32_t d = 0; d < ranges->count[t]; ++d) {
         const struct lco_live_range *range =
            &ranges->ranges[ranges->start[t] + d];
         if (range->reg_class != reg_class)
            continue;
         uint32_t begin =
            lco_spill_position(base, range->def_block, range->def_instr);
         uint32_t end =
            lco_spill_position(base, range->end_block, range->end_instr);
         /* The register is held to the last definition (see
          * lco_spill_last_def_pos). */
         if (last_def && last_def[t] != UINT32_MAX && last_def[t] > end)
            end = last_def[t];
         if (end >= total)
            end = total - 1;
         if (begin > end || begin >= total)
            continue;
         ++delta[begin];
         --delta[end + 1];
      }
   }

   /* Which temporaries are already chosen or already refused.  The candidate
    * loop asks both questions once per temporary; answered by scanning the
    * lists it costs the temporary count times the set size per round, which is
    * the largest single item in this search on the heaviest corpus shader and
    * grows with every round.  One byte per temporary answers it in a load. */
   taken = calloc(temp_count ? temp_count : 1, sizeof(*taken));
   if (!taken)
      goto done;

   for (;;) {
      unsigned running = 0, peak = 0, over_count = 0;
      memset(taken, 0, temp_count);
      for (unsigned r = 0; r < rejected_count; ++r)
         if (rejected[r] < temp_count)
            taken[rejected[r]] = 1;
      for (uint32_t i = 0; i < out->count; ++i)
         if (out->items[i].temp < temp_count)
            taken[out->items[i].temp] = 1;
      for (uint32_t p = 0; p < total; ++p) {
         running += (unsigned)delta[p];
         live[p] = running;
         if (running > peak)
            peak = running;
         if (running > limit)
            over[over_count++] = p;
      }
      if (out->count == 0) {
         out->peak_before = peak;
         out->point_before = targeted ? live[target] : peak;
         if (targeted) {
            out->point_before = lco_spill_count_held(
               ranges, base, reg_class, grouped, dockable, dock_reasons,
               conflicts, spare_from, at_live,
               pin_end, pin_temps, at_block, target, total, &out->held_total,
               &out->held_live, &out->held_pinned);
            out->held_parkable = out->point_before;
         }
      }
      out->peak_after = peak;
      out->point_after = targeted ? live[target] : peak;
      out->unresolved = over_count;
      if (targeted) {
         /* Two conditions, because the caller's number is a floor and the point
          * is the objective.  The floor exists because a post-RA retry knows a
          * shape this model cannot see (tuples, fixed registers, the retry's own
          * reserve).  The objective exists because parking the requested number
          * does not by itself make the refusal fit: the batch keeps going while
          * the point is still over the file, instead of spending one allocator
          * round per few registers - measured on matmul_q8_0_q8_1_s as 3 values
          * per attempt against 99 registers of over-subscription, which the
          * retry loop's 24 attempts could not close. */
         /* The objective carries a margin: the allocator refused a request for
          * a register *group* (matmul_q8_0_q8_1_s refuses while asking for the
          * nine registers of a p_parallelcopy9), so "one free slot" is not the
          * answer - the batch has to leave room for the widest request at the
          * point.  The margin is the retry's own spill reserve, which is already
          * subtracted from the limit, so this only widens the target by that
          * much again. */
         const unsigned margin = limit > 16u ? 16u : limit / 2u;
         const unsigned objective = limit - margin;
         /* Mask backing values and scalar tuples occupy this physical file
          * even when this carrier can only park ordinary single-word values. */
         const unsigned words = conflicts ? conflicts->words : out->held_total;
         const unsigned still_held = words > out->count ? words - out->count : 0;
         if (out->count >= want && still_held <= objective)
            break;
      } else if (!over_count && out->count >= want) {
         break;
      }

      uint32_t at;
      if (targeted) {
         at = target;
      } else if (over_count) {
         at = over[0];
      } else {
         /* Nothing is over the limit and the caller still wants values (a
          * post-RA retry knows a shape this model cannot see).  Park at the
          * peak, which is where a value is worth the least code. */
         unsigned best = 0;
         at = 0;
         for (uint32_t p = 0; p < total; ++p)
            if (live[p] > best) {
               best = live[p];
               at = p;
            }
         if (!best)
            break;
      }

      if (at != scanned_at) {
         for (uint32_t t = 0; t < temp_count; ++t) {
            next_use[t] = UINT32_MAX;
            reload_cost[t] = 0;
         }
         for (size_t b = blocks; b-- > 0;) {
            const struct lco_block *blk = program->blocks[b];
            if (base[b] + blk->instruction_count <= at)
               break;
            for (size_t i = blk->instruction_count; i-- > 0;) {
               const uint32_t pos = base[b] + (uint32_t)i;
               if (pos < at)
                  break;
               const struct lco_instr *instr = blk->instructions[i];
               /* Weight each distinct reader by loop nesting. This is a
                * static ordering preference. No trip count or instruction
                * latency is known for this shader. */
               for (unsigned s = 0; s <= instr->num_srcs; ++s) {
                  const struct lco_index src =
                     s == instr->num_srcs ? instr->gate : instr->srcs[s];
                  if (src.kind != LCO_INDEX_TEMP || src.value >= temp_count ||
                      next_use[src.value] == pos)
                     continue;
                  reload_cost[src.value] =
                     lco_spill_charge_transfer(reload_cost[src.value], cfg, b);
                  next_use[src.value] = pos;
               }
            }
         }
         scanned_at = at;
      }

      /* Whether the hull already fits: the pin reserve is then the only
       * thing the allocator is short of (see the candidate test). */
      const bool hull_fits = peak <= limit;
      uint32_t best_temp = UINT32_MAX, best_range = 0;
      uint32_t best_begin = 0, best_end = 0;
      uint32_t best_span = 0, best_cost = 1;
      for (uint32_t t = 0; t < temp_count && t < spare_from; ++t) {
         /* LCO_IR_SPILL_STATS3: why a value at the over-point is not a
          * candidate.  "stuck" says the search found nothing, not what it
          * refused, and a mask or a fixture value refused by the wrong test
          * reads identically to a program with nothing left to park. */
         const char *why = NULL;
         if (taken[t])
            continue;
         if (grouped[t]) {
            why = "grouped";
            goto rejected_candidate;
         }
         /* The caller decided once which values it can actually park (their
          * readers are dominated, a use exists, the wait lands before the
          * first read).  Choosing outside that set only costs a liveness
          * rebuild and a rejection. */
         if (dockable && !dockable[t]) {
            why = "dockable";
            goto rejected_candidate;
         }
         /* A conflicting segmented interval may outlive its last local use. */
         const bool in_held_set =
            conflicts ? lco_spill_held_member(conflicts->temps, conflicts->count, t)
                       : lco_spill_held_at(at_live, pin_end, t, pin_temps,
                                           at_block, 0, at);
         for (uint32_t d = 0; d < ranges->count[t]; ++d) {
            const struct lco_live_range *range =
               &ranges->ranges[ranges->start[t] + d];
            if (range->reg_class != reg_class) {
               why = "class";
               goto rejected_candidate;
            }
            const uint32_t begin =
               lco_spill_position(base, range->def_block, range->def_instr);
            uint32_t end =
               lco_spill_position(base, range->end_block, range->end_instr);
            /* The allocator keeps a pinned value's register past its last read,
             * so the register-time this value frees is measured to where the pin
             * releases it, not to its last use.  Without this a loop-carried
             * value looked dead across the whole loop body it was holding a
             * register through. */
            if (pin_end && t < pin_temps && pin_end[t] != UINT32_MAX &&
                pin_end[t] < blocks) {
               const struct lco_block *pin_block = program->blocks[pin_end[t]];
               const uint32_t last = pin_block->instruction_count
                                        ? pin_block->instruction_count - 1u
                                        : 0u;
               const uint32_t pinned = lco_spill_position(base, pin_end[t], last);
               if (pinned > end)
                  end = pinned;
            }
            if (last_def && last_def[t] != UINT32_MAX && last_def[t] > end)
               end = last_def[t];
            if (end >= total)
               end = total - 1;
            /* Must be live at this point: a value defined later, or already
             * dead, frees nothing here. */
            if (begin >= total || begin > at ||
                (end < at && !in_held_set)) {
               why = "window";
               goto rejected_candidate;
            }
            if (targeted && !in_held_set) {
               why = "not-held";
               goto rejected_candidate;
            }
            /* When the hull already fits the file, the registers the
             * allocator cannot place are the ones a pin reserves: the
             * walk keeps every loop-carried value until its loop ends,
             * which the hull sweep does not model at all.  Parking a
             * merely live value then frees a register the model already
             * counts as available and spends an LDS slot doing it - on
             * matmul_q8_0_q8_1_s that filled the whole 128 KiB window
             * (896 slots, 153 values per batch) while the carried set
             * only fell from 303 to 121.  So when the hull fits, only a
             * value the pin holds is worth a slot. */
            const bool pinned_here =
               pin_end && t < pin_temps && pin_end[t] != UINT32_MAX;
            if (targeted && !conflicts && hull_fits && !pinned_here) {
               why = "not-pinned";
               goto rejected_candidate;
            }
            /* A value *defined at* the point is not live before it, so parking
             * it frees nothing there - the store lands behind the definition,
             * which is behind the point.  The rewrite rejects exactly this shape
             * later ("spilling it would only reinsert another reload at the same
             * point and never lower the peak"), so proposing it can only waste a
             * batch: measured on the spill-selection fixture, it displaced a
             * value that the point actually reads (at_reads 1 where 2 values are
             * read there). */
            if (targeted && begin == at) {
               why = "def-at-point";
               goto rejected_candidate;
            }
            /* The register stays free from here to the next read, and every
             * read after that pays one reload.  This is the average-use-
             * distance rule ACO uses (aco_spill.cpp use_info::score) and the
             * rule this pass applied before, except that the effect is now
             * measured rather than predicted. */
            const uint32_t next = next_use[t];
            const uint32_t span = next != UINT32_MAX ? next - at : end - at;
            const uint32_t cost = lco_spill_charge_transfer(reload_cost[t], cfg, range->def_block);
            const bool better =
               best_temp == UINT32_MAX ||
               lco_spill_score_better(span, cost, end, best_span, best_cost, best_end);
            if (better) {
               best_temp = t;
               best_range = d;
               best_begin = begin;
               best_end = end;
               best_span = span;
               best_cost = cost;
            }
         }
         /* The candidate passed every test. */
         continue;
      rejected_candidate:
         if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS3))
            fprintf(stderr, "ir-spill: candidate t%u rejected: %s%c",
                    t, why ? why : "?", 10);
      }
      if (best_temp == UINT32_MAX) {
         out->stuck = true;
         break;
      }
      if (out->count == capacity) {
         capacity *= 2;
         struct lco_spill_choice *grown =
            lco_realloc(out->items, capacity * sizeof(*grown));
         if (!grown)
            goto done;
         out->items = grown;
      }
      out->items[out->count].temp = best_temp;
      out->items[out->count].range = best_range;
      ++out->count;
      --delta[best_begin];
      /* A value the point itself reads is reloaded *at* the point, so it still
       * occupies a register there: its range ends at the point after the
       * rewrite, not at its last use.  Closing it at best_end + 1 would report a
       * fall the rewrite cannot deliver - the shape the review measured as "24
       * attempts, the failure point never moved" - because every later decision
       * in this batch is taken on that claimed fall. */
      const uint32_t range_end =
         next_use[best_temp] == at && at <= best_end ? at : best_end + 1;
      ++delta[range_end];
   }
   if (want > out->count)
      out->shortfall = want - out->count;
   /* Two measurements the callers report and the plan has to answer for: how
    * much of this set could ever share a slot, and how much of it is read at the
    * point the caller named (which frees nothing there).  Both are properties of
    * the set, not of the search, so they are computed once at the end. */
   if (out->count) {
      /* The exact depth: how many of the chosen ranges contain the position
       * where the worst one begins.  Intersecting "my range" pairwise would
       * over-count a chain (A-B-C where A and C are disjoint), and an upper
       * bound on the saving is the wrong direction for a decision like this
       * one. */
      /* Counted with a difference array over positions rather than pairwise:
       * the pairwise form is the square of the number of parked values and
       * each of those steps recomputes two positions from block and index,
       * which on the heaviest corpus shader is the largest single item in
       * this search.  Both forms count the same thing - how many of the
       * chosen ranges contain a given position - so the answer is identical
       * and the cost is linear in the program plus the set. */
      unsigned best_overlap = 0;
      unsigned *cover = calloc(total + 1, sizeof(*cover));
      if (cover) {
         for (uint32_t j = 0; j < out->count; ++j) {
            const struct lco_spill_choice *other = &out->items[j];
            if (other->temp >= temp_count ||
                other->range >= ranges->count[other->temp])
               continue;
            const struct lco_live_range *peer =
               &ranges->ranges[ranges->start[other->temp] + other->range];
            const uint32_t peer_begin =
               lco_spill_position(base, peer->def_block, peer->def_instr);
            uint32_t peer_end =
               lco_spill_position(base, peer->end_block, peer->end_instr);
            if (peer_end >= total)
               peer_end = total - 1;
            if (peer_begin > peer_end)
               continue;
            ++cover[peer_begin];
            --cover[peer_end + 1];
         }
         unsigned running = 0;
         for (uint32_t p = 0; p < total; ++p) {
            running += cover[p];
            cover[p] = running;
         }
         for (uint32_t i = 0; i < out->count; ++i) {
            const struct lco_spill_choice *item = &out->items[i];
            if (item->temp >= temp_count ||
                item->range >= ranges->count[item->temp])
               continue;
            const struct lco_live_range *range =
               &ranges->ranges[ranges->start[item->temp] + item->range];
            const uint32_t at_begin =
               lco_spill_position(base, range->def_block, range->def_instr);
            if (at_begin >= total)
               continue;
            if (cover[at_begin] > best_overlap)
               best_overlap = cover[at_begin];
         }
         free(cover);
      }
      out->overlap = best_overlap;
      if (targeted) {
         for (uint32_t i = 0; i < out->count; ++i) {
            const struct lco_spill_choice *item = &out->items[i];
            if (item->temp < temp_count && next_use[item->temp] == target)
               ++out->reads_at_point;
         }
         /* What the batch actually bought at the point: every parked value
          * stops holding a register there, except the one the point itself
          * reads - its reload is live at the same instruction. */
         const unsigned freed = out->count > out->reads_at_point
                                   ? out->count - out->reads_at_point
                                   : 0u;
         out->point_after =
            out->point_before > freed ? out->point_before - freed : 0u;
      }
   }
   /* LCO_IR_SPILL_STATS3: the numbers the incremental bookkeeping has to
    * reproduce exactly.  The selection changes no IR by itself, so comparing the
    * IR of two implementations is necessary but not sufficient; these three are
    * the observable state the search ends on. */
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS3))
      fprintf(stderr, "SPILLSEL peak_before=%u peak_after=%u unresolved=%u\n",
              out->peak_before, out->peak_after, out->unresolved);
   /* Reached only when the search finished: every "goto done" above leaves this
    * false and reports the allocation failure that sent it there. */
   ok = true;
done:
   free(taken);
   free(base);
   free(delta);
   free(live);
   free(over);
   free(grouped);
   free(next_use);
   free(reload_cost);
   free(last_def);
   free(at_live);
   lco_free(pin_end);
   if (!ok)
      lco_ir_spill_selection_finish(out);
   return ok;
}

bool
lco_ir_spill_pick_victim(const struct lco_live_ranges *ranges,
                         const struct lco_program *program, uint32_t block,
                         uint32_t instr, uint32_t spare_from,
                         const uint32_t *rejected, unsigned rejected_count,
                         const uint8_t *dockable, uint32_t *victim,
                         uint32_t *victim_def)
{
   return lco_ir_spill_class_pick_victim(
      ranges, program, LCO_REG_VGPR, block, instr, spare_from, rejected,
      rejected_count, dockable, victim, victim_def);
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

static void
index_count_use(void *data, struct lco_index src, uint32_t b, uint32_t i)
{
   struct lco_range_index *index = data;
   ++index->use_start[b + 1];
}

static void
index_add_use(void *data, struct lco_index src, uint32_t b, uint32_t i)
{
   struct lco_range_index *index = data;
   index->uses[index->scratch[b]++] = (struct lco_range_index_entry){src.value, i};
}

static bool
lco_range_index_build(const struct lco_program *program, const struct lco_cfg *cfg,
                      struct lco_range_index *index)
{
   const size_t blocks = cfg->block_count;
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
         if (!visit_temp_uses(program, cfg, instr, b, i, index_count_use, index))
            return false;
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
         visit_temp_uses(program, cfg, instr, b, i, index_add_use, index);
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


/* All destinations of a simultaneous transfer must interfere until its last
 * write. The group stays on one edge, but later passes can insert instructions
 * between its members. The first scratch temp identifies it even if the
 * instruction defining that scratch was eliminated. */
static void
lco_live_ranges_separate_phi_swap_groups(const struct lco_program *program,
                                         struct lco_live_ranges *ranges,
                                         uint32_t *end)
{
   memset(end, 0, ranges->temp_count * sizeof(*end));
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = block->instruction_count; i-- > 0;) {
         const struct lco_instr *instr = block->instructions[i];
         if (!instr->phi_swap_bundle)
            continue;
         const uint32_t group = instr->phi_swap_bundle - 1;
         if (group >= ranges->temp_count) {
            ranges->resolvable = false;
            continue;
         }
         if (!end[group])
            end[group] = i + 1;
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind != LCO_INDEX_TEMP || def.value >= ranges->temp_count)
               continue;
            for (uint32_t r = ranges->start[def.value];
                 r < ranges->start[def.value + 1]; ++r) {
               struct lco_live_range *range = &ranges->ranges[r];
               if (range->def_block != b || range->def_instr != i || range->end_block > b)
                  continue;
               const uint32_t last = end[group] - 1;
               if (range->end_block < b || range->end_instr < last) {
                  range->end_block = b;
                  range->end_instr = last;
               }
            }
         }
      }
   }
}

/* The liveness solution the range build remembers: either the caller's or the
 * one this call builds and owns.  Same for the CFG.  Keeping the ownership in
 * two flags means the error paths can clean up unconditionally. */
struct lco_range_inputs {
   const struct lco_cfg *cfg;
   const struct lco_liveness *live;
   struct lco_cfg owned_cfg;
   struct lco_liveness owned_live;
   bool cfg_owned;
   bool live_owned;
};

static bool
lco_range_inputs_build(const struct lco_program *program,
                       struct lco_range_inputs *in,
                       const struct lco_cfg *cfg,
                       const struct lco_liveness *live)
{
   memset(in, 0, sizeof(*in));
   if (cfg) {
      in->cfg = cfg;
   } else {
      if (!lco_cfg_build(program, &in->owned_cfg))
         return false;
      in->cfg = &in->owned_cfg;
      in->cfg_owned = true;
   }
   if (live) {
      in->live = live;
      return true;
   }
   if (!lco_liveness_build_with_cfg(program, in->cfg, &in->owned_live)) {
      if (in->cfg_owned)
         lco_cfg_finish(&in->owned_cfg);
      return false;
   }
   in->live = &in->owned_live;
   in->live_owned = true;
   return true;
}

static void
lco_range_inputs_finish(struct lco_range_inputs *in)
{
   if (in->live_owned)
      lco_liveness_finish(&in->owned_live);
   if (in->cfg_owned)
      lco_cfg_finish(&in->owned_cfg);
}

bool
lco_live_ranges_build_with(const struct lco_program *program,
                           struct lco_live_ranges *ranges,
                           const struct lco_cfg *cfg,
                           const struct lco_liveness *live)
{
   if (!ranges)
      return false;
   memset(ranges, 0, sizeof(*ranges));
   if (!program)
      return false;
   ranges->temp_count = program->next_temp;
   if (!program->next_temp)
      return true;
   struct lco_range_inputs inputs;
   if (!lco_range_inputs_build(program, &inputs, cfg, live))
      return false;

   /* LCO_TIME_STAGES: where the range build spends its time.  The phase
    * breakdown is what to read before touching a structure the allocator
    * depends on. */
   const bool range_time = lco_debug_enabled(LCO_DEBUG_TIME);
   struct timespec range_mark = {0};
   if (range_time)
      clock_gettime(CLOCK_MONOTONIC, &range_mark);
#define LCO_RANGE_TIME(label)                                                      do {                                                                               if (range_time) {                                                                  struct timespec range_now;                                                      clock_gettime(CLOCK_MONOTONIC, &range_now);                                     fprintf(stderr, "  ranges: %-12s %7.2f ms\n", label,                                   (range_now.tv_sec - range_mark.tv_sec) * 1e3 +                                     (range_now.tv_nsec - range_mark.tv_nsec) / 1e6);                     range_mark = range_now;                                                      }                                                                            } while (0)

   LCO_RANGE_TIME("cfg");
   /* The CFG and the liveness solution may both come from the caller: an
    * allocator that already built them for its pin pass and its verifier must
    * not pay for a second copy (RA-011). */
   const bool cfg_ok = inputs.cfg->resolvable && inputs.live->resolvable;
   ranges->resolvable = cfg_ok;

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
      lco_range_inputs_finish(&inputs);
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
      lco_range_inputs_finish(&inputs);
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
            range->start_instr = lco_opcode_infos[instr->opcode].is_phi ? 0 : (uint32_t)i;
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
      lco_range_inputs_finish(&inputs);
      return true;
   }

   LCO_RANGE_TIME("pass1");
   /* The walk below asks "where are this temporary's uses in this block, and
    * which definition kills the path" once per visited block; the index answers
    * both with a binary search instead of a scan of the block. */
   struct lco_range_index index;
   if (!lco_range_index_build(program, inputs.cfg, &index)) {
      free(counts);
      free(cursor);
      free(visit);
      free(stack);
      lco_range_inputs_finish(&inputs);
      lco_live_ranges_finish(ranges);
      return false;
   }

   ranges->resolvable &= inputs.live->resolvable;

   /* Bitmap rewrite of pass 2.  A temporary with exactly one definition does
    * not need the CFG walk: its uses are a list, its end is the last block where
    * the value leaves a block alive, and its start is the first block the
    * definition can reach.  The walk stays for the rest.
    *
    * Reachability matters for the start: a loop-carried value defined inside a
    * loop is live-in at the entry block, but the walk never visits the entry
    * from the definition, so the start is the first *reachable* live block.  One
    * bitset per definition block, filled by a DFS, answers that. */
   uint32_t *use_off = calloc(temp_count + 1, sizeof(*use_off));
   uint32_t *use_cursor = calloc(temp_count + 1, sizeof(*use_cursor));
   uint8_t *def_count = calloc(temp_count ? temp_count : 1, sizeof(*def_count));
   uint32_t *live_max_block = malloc(temp_count * sizeof(*live_max_block));
   uint32_t *live_max_instr = malloc(temp_count * sizeof(*live_max_instr));
   uint32_t *live_min_block = malloc(temp_count * sizeof(*live_min_block));
   uint32_t *def_block_of = malloc(temp_count * sizeof(*def_block_of));
   const size_t blocks_n = program->block_count;
   const size_t reach_words = ((blocks_n + 63u) / 64u) ? ((blocks_n + 63u) / 64u) : 1u;
   uint64_t *reach_bits = calloc((blocks_n ? blocks_n : 1) * reach_words,
                                 sizeof(*reach_bits));
   uint32_t *dfs_stack = malloc((blocks_n ? blocks_n : 1) * sizeof(*dfs_stack));
   uint64_t *use_at = NULL;
   const bool fast_ok = use_off && use_cursor && def_count && live_max_block &&
                        live_max_instr && live_min_block && def_block_of &&
                        reach_bits && dfs_stack;
   if (fast_ok) {
      for (uint32_t t = 0; t < temp_count; ++t) {
         live_max_block[t] = UINT32_MAX;
         live_max_instr[t] = 0;
         live_min_block[t] = UINT32_MAX;
         def_block_of[t] = UINT32_MAX;
      }
      for (size_t b = 0; b < blocks_n; ++b) {
         for (size_t e = index.def_start[b]; e < index.def_start[b + 1]; ++e) {
            const uint32_t t = index.defs[e].temp;
            if (t >= temp_count)
               continue;
            ++def_count[t];
            if (def_block_of[t] == UINT32_MAX)
               def_block_of[t] = (uint32_t)b;
         }
         for (size_t e = index.use_start[b]; e < index.use_start[b + 1]; ++e)
            if (index.uses[e].temp < temp_count)
               ++use_off[index.uses[e].temp + 1];
      }
      for (uint32_t t = 0; t < temp_count; ++t)
         use_off[t + 1] += use_off[t];
      use_at = malloc((use_off[temp_count] ? use_off[temp_count] : 1) * sizeof(*use_at));
      if (use_at) {
         memcpy(use_cursor, use_off, (temp_count + 1) * sizeof(*use_cursor));
         for (size_t b = 0; b < blocks_n; ++b)
            for (size_t e = index.use_start[b]; e < index.use_start[b + 1]; ++e) {
               const uint32_t t = index.uses[e].temp;
               use_at[use_cursor[t]++] = ((uint64_t)b << 32) | index.uses[e].instr;
            }
      }
      /* Reachability per definition block (one DFS each). */
      for (size_t b = 0; b < blocks_n; ++b) {
         const uint64_t *row = reach_bits + b * reach_words;
         bool any = false;
         for (size_t w = 0; w < reach_words; ++w)
            any = any || row[w] != 0;
         if (any)
            continue;
         uint32_t top = 0;
         dfs_stack[top++] = (uint32_t)b;
         reach_bits[b * reach_words + (b >> 6)] |= UINT64_C(1) << (b & 63u);
         while (top) {
            const uint32_t cur = dfs_stack[--top];
            for (unsigned k = 0; k < 2; ++k) {
               const uint32_t succ = inputs.cfg->succ[k][cur];
               if (succ == UINT32_MAX || succ >= blocks_n)
                  continue;
               uint64_t *word = reach_bits + b * reach_words + (succ >> 6);
               if (*word & (UINT64_C(1) << (succ & 63u)))
                  continue;
               *word |= UINT64_C(1) << (succ & 63u);
               if (top < blocks_n)
                  dfs_stack[top++] = succ;
            }
         }
      }
      /* Live span per temporary: max from live_out, min from the reachable
       * part of live_in | live_out. */
      for (size_t b = 0; b < blocks_n; ++b) {
         const uint32_t last = program->blocks[b]->instruction_count
                                  ? program->blocks[b]->instruction_count - 1u
                                  : 0u;
         for (size_t w = 0; w < inputs.live->words; ++w) {
            const uint64_t out_bits =
               inputs.live->live_out[b * inputs.live->words + w];
            uint64_t bits = out_bits;
            while (bits) {
               const uint32_t t = (uint32_t)(w * 64 + __builtin_ctzll(bits));
               bits &= bits - 1;
               if (t >= temp_count)
                  continue;
               if (live_max_block[t] == UINT32_MAX || b > live_max_block[t]) {
                  live_max_block[t] = (uint32_t)b;
                  live_max_instr[t] = last;
               } else if (b == live_max_block[t] && last > live_max_instr[t]) {
                  live_max_instr[t] = last;
               }
            }
            uint64_t min_bits = out_bits |
                                inputs.live->live_in[b * inputs.live->words + w];
            while (min_bits) {
               const uint32_t t = (uint32_t)(w * 64 + __builtin_ctzll(min_bits));
               min_bits &= min_bits - 1;
               if (t >= temp_count)
                  continue;
               if (live_min_block[t] != UINT32_MAX && b >= live_min_block[t])
                  continue;
               const uint32_t def = def_block_of[t];
               if (def == UINT32_MAX)
                  continue;
               if (!(reach_bits[def * reach_words + (b >> 6)] &
                     (UINT64_C(1) << (b & 63u))))
                  continue;
               live_min_block[t] = (uint32_t)b;
            }
         }
      }
   }

   /* Pass 2: from each definition, walk forward until another definition of
    * the same temporary kills the path.  A block is visited at most once per
    * definition, so a use is assigned once even when two paths reach it. */
   const uint32_t blocks = (uint32_t)program->block_count;
   uint32_t generation = 0;
   for (uint32_t t = 0; t < temp_count; ++t) {
      for (uint32_t r = ranges->start[t]; r < ranges->start[t + 1]; ++r) {
         struct lco_live_range *range = &ranges->ranges[r];
         if (fast_ok && use_at && def_count[t] == 1) {
            for (uint32_t u = use_off[t]; u < use_off[t + 1]; ++u) {
               const uint32_t ub = (uint32_t)(use_at[u] >> 32);
               const uint32_t ui = (uint32_t)(use_at[u] & 0xffffffffu);
               if (ub == range->def_block && ui == range->def_instr)
                  continue;
               lco_live_range_note_use(range, ub, ui);
            }
            if (live_max_block[t] != UINT32_MAX &&
                (live_max_block[t] > range->end_block ||
                 (live_max_block[t] == range->end_block &&
                  live_max_instr[t] > range->end_instr))) {
               range->end_block = live_max_block[t];
               range->end_instr = live_max_instr[t];
            }
            if (live_min_block[t] != UINT32_MAX &&
                live_min_block[t] < range->start_block) {
               range->start_block = live_min_block[t];
               range->start_instr = 0;
               range->wraps = true;
            }
            continue;
         }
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
            if (lco_liveness_live_out(inputs.live, b, t)) {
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
               const uint32_t succ = inputs.cfg->succ[s][b];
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
         if (reached_header && range->def_instr)
            lco_range_index_scan(range, &index, range->def_block, t, 0, range->def_instr - 1);
      }
   }

   LCO_RANGE_TIME("pass2-walk");
   lco_range_index_finish(&index);
   for (uint32_t r = 0; r < total; ++r) {
      struct lco_live_range *range = &ranges->ranges[r];
      /* last_use retains the edge position. Register demand and interference
       * use inclusive instruction positions, ending at the predecessor tail. */
      size_t length = program->blocks[range->end_block]->instruction_count;
      if (range->end_instr == length && length)
         --range->end_instr;
      if (!range->has_use) {
         range->last_use_block = range->def_block;
         range->last_use_instr = range->def_instr;
      }
   }

   /* A phi swap chain has to survive allocation: see the helper above. */
   lco_live_ranges_separate_phi_swap_groups(program, ranges, counts);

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
   free(use_off);
   free(use_cursor);
   free(def_count);
   free(live_max_block);
   free(live_max_instr);
   free(live_min_block);
   free(def_block_of);
   free(reach_bits);
   free(dfs_stack);
   free(use_at);
   free(visit);
   free(stack);
   lco_range_inputs_finish(&inputs);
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

/* The standalone entry point: build the CFG and the liveness solution, then the
 * ranges.  A caller that already has one of them calls
 * lco_live_ranges_build_with() instead and pays for neither. */
bool
lco_live_ranges_build(const struct lco_program *program,
                      struct lco_live_ranges *ranges)
{
   return lco_live_ranges_build_with(program, ranges, NULL, NULL);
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

/* Release the pressure sweep's own liveness solution, if it built one. */
static void
lco_pressure_release(const struct lco_liveness *given,
                     struct lco_liveness *owned)
{
   if (!given)
      lco_liveness_finish(owned);
}

bool
lco_live_pressure_build_with(const struct lco_program *program,
                             struct lco_live_pressure *pressure,
                             const struct lco_liveness *given)
{
   if (!pressure)
      return false;
   memset(pressure, 0, sizeof(*pressure));
   if (!program)
      return false;

   /* The pressure sweep is a *query* over the bitset solution, not a second
    * liveness model: every number below is read out of live_in/live_out/gen/
    * kill.  A caller that already has the solution passes it and pays for one
    * build instead of two (RA-011's shape, on the spill side). */
   struct lco_liveness owned;
   const struct lco_liveness *live = given;
   if (!live) {
      if (!lco_liveness_build(program, &owned))
         return false;
      live = &owned;
   }
   pressure->block_count = (uint32_t)live->block_count;
   pressure->temp_count = live->temp_count;
   pressure->resolvable = live->resolvable;
   if (!live->block_count || !live->temp_count) {
      if (!given)
         lco_liveness_finish(&owned);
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
         lco_pressure_release(given, &owned);
         return false;
      }
      total += count;
      if (count > max_instrs)
         max_instrs = count;
   }
   if (total > UINT32_MAX) {
      lco_pressure_release(given, &owned);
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
   uint32_t *touched_use = malloc(((size_t)temps ? (size_t)temps : 1) * sizeof(uint32_t));
   uint32_t *bucket_head =
      malloc((max_instrs ? max_instrs : 1) * sizeof(*bucket_head));
   if (!pressure->instr_offset || (total && (!pressure->before ||
                                              !pressure->after)) ||
       !pressure->block_peak || !last_use || !next || !live_now ||
       !bucket_head || !touched_use) {
      free(last_use);
      free(next);
      free(live_now);
      free(bucket_head);
      free(touched_use);
      lco_pressure_release(given, &owned);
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
      uint32_t touched_count = 0;
      uint32_t counts[LCO_REG_CLASS_COUNT] = {0};
      memset(live_now, 0, (size_t)temps * sizeof(*live_now));
      memset(last_use, 0xff, (size_t)temps * sizeof(*last_use));
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind == LCO_INDEX_TEMP && src.value < temps) {
               if (last_use[src.value] == UINT32_MAX)
                  touched_use[touched_count++] = src.value;
               last_use[src.value] = (uint32_t)i;
            }
         }
         const struct lco_index domain = instr->gate;
         if (domain.kind == LCO_INDEX_TEMP && domain.value < temps) {
            if (last_use[domain.value] == UINT32_MAX)
               touched_use[touched_count++] = domain.value;
            last_use[domain.value] = (uint32_t)i;
         }
      }
      for (size_t i = 0; i < block->instruction_count; ++i)
         bucket_head[i] = UINT32_MAX;
      for (uint32_t k = 0; k < touched_count; ++k) {
         const uint32_t t = touched_use[k];
         next[t] = bucket_head[last_use[t]];
         bucket_head[last_use[t]] = t;
      }
      for (size_t w = 0; w < live->words; ++w) {
         uint64_t bits = live->live_in[(size_t)b * live->words + w];
         while (bits) {
            const uint32_t t = (uint32_t)(w * 64 + __builtin_ctzll(bits));
            bits &= bits - 1;
            if (t >= temps)
               continue;
            const uint8_t cls = live->temp_class[t];
            if (cls >= classes)
               continue;
            live_now[t] = true;
            ++counts[cls];
         }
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
            const uint8_t cls = live->temp_class[def.value];
            if (cls >= classes)
               continue;
            const bool out = lco_liveness_live_out(live, b, def.value);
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
            if (!live_now[t] || lco_liveness_live_out(live, b, t))
               continue;
            const uint8_t cls = live->temp_class[t];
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
   free(touched_use);
   lco_pressure_release(given, &owned);
   return true;
}

bool
lco_live_pressure_build(const struct lco_program *program,
                        struct lco_live_pressure *pressure)
{
   return lco_live_pressure_build_with(program, pressure, NULL);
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
         if (instr->gate.kind == LCO_INDEX_TEMP) {
            if (instr->gate.value >= temp_count) {
               lco_def_use_finish(out);
               return false;
            }
            ++out->use_start[instr->gate.value + 1];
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
         if (instr->gate.kind == LCO_INDEX_TEMP) {
            out->uses[use_write[instr->gate.value]++] =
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
