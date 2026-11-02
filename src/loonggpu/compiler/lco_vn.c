/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Dominator-scoped structural value numbering.
 *
 * A value number is the identity of a computation: the opcode plus the value
 * numbers of its sources.  The table is scoped to the dominator tree - an
 * expression is available in a block only while the block that computed it
 * dominates the use - which makes a global answer sound without a dataflow
 * fixpoint (Cooper/Simpson).
 *
 * LCO's IR is not in SSA form, so "the value of temporary 7" is not a property
 * of 7: every definition gets its own value number, and the key of an
 * instruction names the definition each source currently reads, pushed and
 * popped along the dominator walk.  Only temporaries with a single definition
 * in the whole program are folded, so the rewrite stays a pure substitution.
 *
 * An expression is folded only once it has been recomputed: folding a pair of
 * duplicates perturbs tuple materialisation more than it saves. */

#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_liveness.h"
#include "lco_passes.h"

#include <stdlib.h>
#include <string.h>

/* A scoped hash entry: one expression, its representative, and the bucket
 * links that let the scope exit unlink it in O(1). */
struct lco_vn_entry {
   uint64_t key;
   uint32_t temp;
   uint32_t count;
   /* Where the representative is defined, so a fold can be refused when it
    * would keep a value live for a long time: folding extends the
    * representative's live range across every use it replaces, and a pass
    * with no cost model can trade one instruction for a spill.  The ordinal
    * measures distance in the walk order; (block, instr) is the position the
    * live ranges are keyed by. */
   uint32_t ordinal;
   uint32_t block;
   uint32_t instr;
   uint32_t next;
   uint32_t prev;
   /* The representative's register class.  The rewrite copies the destination
    * index into the operand, so it has to carry the class the operand had -
    * a temporary's class is a property of the index, not of its number. */
   uint8_t reg_class;
};

enum lco_vn_undo_kind {
   LCO_VN_UNDO_ENTRY,
   LCO_VN_UNDO_TEMP,
   LCO_VN_UNDO_FIXED,
};

struct lco_vn_undo {
   uint8_t kind;
   uint8_t reg_class;
   uint32_t index;
   uint32_t old;
};

struct lco_vn_state {
   struct lco_vn_entry *entries;
   size_t entry_count;
   size_t entry_capacity;
   uint32_t *buckets;
   size_t bucket_count;

   /* The definition each temporary currently reads inside the scope. */
   uint32_t *temp_vn;
   uint32_t temp_count;
   /* The same for the fixed register files the scheduler and the mask emitter
    * write.  A fixed register is a machine resource, not a value: it is keyed
    * by (class, number). */
   uint32_t vgpr_vn[256];
   uint32_t sgpr_vn[128];
   uint32_t mask_vn[4];
   uint32_t scc_vn;

   struct lco_vn_undo *undo;
   size_t undo_count;
   size_t undo_capacity;

   /* Folded (from, to) pairs, applied after the walk. */
   uint32_t *fold_from;
   uint32_t *fold_to;
   uint8_t *fold_class;
   size_t fold_count;
   size_t fold_capacity;

   /* Borrowed, may be NULL: the live ranges the pipeline already built.
    * With them a fold is free when the representative is still live past
    * the use it would replace. */
   const struct lco_live_ranges *ranges;
   /* Refuse a fold in a block whose vector demand is already near the file:
    * the fold itself would not add a register, but the pass runs before
    * allocation and a block at the ceiling has no slack for the copy the new
    * use can force. */
   unsigned max_demand;
   unsigned min_occurrences;
   unsigned max_distance;
   unsigned folds;
   uint32_t next_ordinal;
   /* LCO_VN_STATS: the three things the per-instruction loop does that can
    * grow with block size, namely hash bucket steps, liveness queries and key
    * computations. */
   size_t stat_lookups;
   size_t stat_chain_steps;
   size_t stat_live_probes;
};

static bool
vn_reserve_undo(struct lco_vn_state *state, size_t want)
{
   if (want <= state->undo_capacity)
      return true;
   size_t capacity = state->undo_capacity ? state->undo_capacity * 2 : 256;
   while (capacity < want)
      capacity *= 2;
   struct lco_vn_undo *grown =
      realloc(state->undo, capacity * sizeof(*grown));
   if (!grown)
      return false;
   state->undo = grown;
   state->undo_capacity = capacity;
   return true;
}

static bool
vn_push_undo(struct lco_vn_state *state, enum lco_vn_undo_kind kind,
             uint8_t reg_class, uint32_t index, uint32_t old)
{
   if (!vn_reserve_undo(state, state->undo_count + 1))
      return false;
   state->undo[state->undo_count++] = (struct lco_vn_undo){
      .kind = (uint8_t)kind,
      .reg_class = reg_class,
      .index = index,
      .old = old,
   };
   return true;
}

static uint32_t *
vn_fixed_slot(struct lco_vn_state *state, struct lco_index index)
{
   if (index.kind != LCO_INDEX_FIXED)
      return NULL;
   switch (index.reg_class) {
   case LCO_REG_VGPR:
      return index.value < 256 ? &state->vgpr_vn[index.value] : NULL;
   case LCO_REG_SGPR:
      return index.value < 128 ? &state->sgpr_vn[index.value] : NULL;
   case LCO_REG_LANE_MASK:
      /* The four predicate registers (p0-p3) are the mask registers the
       * emitter installs and reads; every other lane mask is an ordinary SGPR
       * slot handed out by the allocator, so it shares the SGPR value
       * numbers. */
      if (index.value >= LCO_PREDICATE_BASE &&
          index.value < LCO_PREDICATE_END)
         return &state->mask_vn[index.value - LCO_PREDICATE_BASE];
      return index.value < 128 ? &state->sgpr_vn[index.value] : NULL;
   case LCO_REG_SCC:
      return index.value == 0 ? &state->scc_vn : NULL;
   default:
      return NULL;
   }
}

/* The value number of what this operand reads right now. */
static uint32_t
vn_source(const struct lco_vn_state *state, struct lco_index index)
{
   if (index.kind == LCO_INDEX_TEMP)
      return index.value < state->temp_count ? state->temp_vn[index.value] : 0;
   if (index.kind == LCO_INDEX_FIXED) {
      uint32_t *slot =
         vn_fixed_slot((struct lco_vn_state *)state, index);
      return slot ? *slot : 0;
   }
   return 0;
}

/* One operand's contribution to the key: what it is (kind, class, number,
 * modifiers) and which definition it currently reads. */
static uint64_t
vn_source_hash(const struct lco_instr *instr, unsigned s,
               const struct lco_vn_state *state)
{
   uint64_t hash = UINT64_C(1469598103934665603);
#define LCO_VN_MIX_SRC(value)                                                     do {                                                                              hash ^= (uint64_t)(value);                                                     hash *= UINT64_C(1099511628211);                                            } while (0)
   LCO_VN_MIX_SRC(instr->srcs[s].kind);
   LCO_VN_MIX_SRC(instr->srcs[s].reg_class);
   LCO_VN_MIX_SRC(instr->srcs[s].value);
   LCO_VN_MIX_SRC(instr->srcs[s].modifiers);
   LCO_VN_MIX_SRC(vn_source(state, instr->srcs[s]));
#undef LCO_VN_MIX_SRC
   return hash;
}

static uint64_t
vn_key(const struct lco_instr *instr, const struct lco_opcode_info *info,
       const struct lco_vn_state *state)
{
   uint64_t hash = UINT64_C(1469598103934665603);
#define LCO_VN_MIX(value)                                                         do {                                                                              hash ^= (uint64_t)(value);                                                     hash *= UINT64_C(1099511628211);                                            } while (0)
   LCO_VN_MIX(instr->opcode);
   LCO_VN_MIX(instr->defs[0].reg_class);
   LCO_VN_MIX(instr->unnormalized_coords);
   LCO_VN_MIX(instr->dmask);
   LCO_VN_MIX(instr->pj2);
   LCO_VN_MIX(instr->num_srcs);
   /* A commutative opcode's operands are unordered: a + b and b + a are the
    * same computation, so the two hashes are mixed low-then-high. */
   if (info->is_commutative && instr->num_srcs == 2) {
      const uint64_t first = vn_source_hash(instr, 0, state);
      const uint64_t second = vn_source_hash(instr, 1, state);
      LCO_VN_MIX(first < second ? first : second);
      LCO_VN_MIX(first < second ? second : first);
   } else {
      for (unsigned s = 0; s < instr->num_srcs; ++s)
         LCO_VN_MIX(vn_source_hash(instr, s, state));
   }
#undef LCO_VN_MIX
   return hash ? hash : 1;
}

static bool
vn_entry_reserve(struct lco_vn_state *state)
{
   if (state->entry_count < state->entry_capacity)
      return true;
   size_t capacity = state->entry_capacity ? state->entry_capacity * 2 : 256;
   struct lco_vn_entry *grown = realloc(state->entries, capacity * sizeof(*grown));
   if (!grown)
      return false;
   state->entries = grown;
   state->entry_capacity = capacity;
   return true;
}

static void
vn_unlink(struct lco_vn_state *state, size_t entry_index)
{
   struct lco_vn_entry *entry = &state->entries[entry_index];
   if (entry->prev != UINT32_MAX)
      state->entries[entry->prev].next = entry->next;
   else
      state->buckets[entry->key & (state->bucket_count - 1)] = entry->next;
   if (entry->next != UINT32_MAX)
      state->entries[entry->next].prev = entry->prev;
}

/* Record that @index now holds @value, remembering what it held before. */
static bool
vn_set_temp(struct lco_vn_state *state, uint32_t temp, uint32_t value)
{
   if (temp >= state->temp_count)
      return true;
   if (!vn_push_undo(state, LCO_VN_UNDO_TEMP, 0, temp, state->temp_vn[temp]))
      return false;
   state->temp_vn[temp] = value;
   return true;
}

static bool
vn_set_fixed(struct lco_vn_state *state, struct lco_index index, uint32_t value)
{
   if (index.kind != LCO_INDEX_FIXED)
      return true;
   uint32_t *slot = vn_fixed_slot(state, index);
   if (!slot)
      return true;
   if (!vn_push_undo(state, LCO_VN_UNDO_FIXED, (uint8_t)index.reg_class,
                     index.value, *slot))
      return false;
   *slot = value;
   return true;
}

static void
vn_undo_to(struct lco_vn_state *state, size_t mark)
{
   while (state->undo_count > mark) {
      const struct lco_vn_undo record = state->undo[--state->undo_count];
      switch (record.kind) {
      case LCO_VN_UNDO_ENTRY:
         vn_unlink(state, record.index);
         break;
      case LCO_VN_UNDO_TEMP:
         state->temp_vn[record.index] = record.old;
         break;
      case LCO_VN_UNDO_FIXED: {
         struct lco_index index = {
            .kind = LCO_INDEX_FIXED,
            .reg_class = (enum lco_reg_class)record.reg_class,
            .value = record.index,
         };
         uint32_t *slot = vn_fixed_slot(state, index);
         if (slot)
            *slot = record.old;
         break;
      }
      }
   }
}

static bool
vn_record_fold(struct lco_vn_state *state, uint32_t from, uint32_t to,
               uint8_t reg_class)
{
   if (state->fold_count == state->fold_capacity) {
      size_t capacity = state->fold_capacity ? state->fold_capacity * 2 : 64;
      uint32_t *grown_from = realloc(state->fold_from, capacity * sizeof(uint32_t));
      if (!grown_from)
         return false;
      state->fold_from = grown_from;
      uint32_t *grown_to = realloc(state->fold_to, capacity * sizeof(uint32_t));
      if (!grown_to)
         return false;
      state->fold_to = grown_to;
      uint8_t *grown_class =
         realloc(state->fold_class, capacity * sizeof(uint8_t));
      if (!grown_class)
         return false;
      state->fold_class = grown_class;
      state->fold_capacity = capacity;
   }
   state->fold_from[state->fold_count] = from;
   state->fold_to[state->fold_count] = to;
   state->fold_class[state->fold_count] = reg_class;
   ++state->fold_count;
   return true;
}

static bool vn_visit_block(struct lco_vn_state *state,
                           const struct lco_program *program,
                           const struct lco_cfg *cfg, uint32_t block,
                           const uint32_t *children_start,
                           const uint32_t *children, const uint32_t *def_count);

/* Whether this instruction is a value the pass may fold: an eliminable,
 * side-effect-free instruction with one temporary VGPR/SGPR definition that is
 * defined exactly once in the program. */
static bool
vn_candidate(const struct lco_instr *instr, const struct lco_opcode_info *info,
             const uint32_t *def_count)
{
   if (!info->can_eliminate || info->is_pseudo || info->is_terminator ||
       info->is_parallel_copy || instr->num_defs != 1 ||
       instr->check_domain != 0 || instr->defs[0].kind != LCO_INDEX_TEMP ||
       instr->num_srcs == 0 || instr->opcode == LCO_OPCODE_V_FIRSTV2S_B32)
      return false;
   const struct lco_index def = instr->defs[0];
   if (def.reg_class != LCO_REG_VGPR && def.reg_class != LCO_REG_SGPR)
      return false;
   /* Constant materialisations are folded as well.  Sharing a register between
    * two identical immediates can cost a tuple copy when an export needs four
    * consecutive slots, but the export writes the shared value once and copies
    * it, which is smaller than materialising the same immediate per channel. */
   return def_count[def.value] == 1;
}

/* Whether the definition in @entry is still needed after position
 * (@block, @instr): if it is, folding a use here adds no live range at all,
 * which is the cheap case the distance budget exists to approximate. */
static bool
vn_still_live_after(const struct lco_live_ranges *ranges, uint32_t temp,
                    uint32_t block, uint32_t instr, uint32_t def_block,
                    uint32_t def_instr)
{
   if (!ranges || !ranges->resolvable || temp >= ranges->temp_count)
      return false;
   for (uint32_t r = 0; r < ranges->count[temp]; ++r) {
      const struct lco_live_range *range =
         &ranges->ranges[ranges->start[temp] + r];
      if (range->def_block != def_block || range->def_instr != def_instr)
         continue;
      if (range->end_block > block)
         return true;
      return range->end_block == block && range->end_instr > instr;
   }
   return false;
}

static bool
vn_visit_block(struct lco_vn_state *state, const struct lco_program *program,
               const struct lco_cfg *cfg, uint32_t block,
               const uint32_t *children_start, const uint32_t *children,
               const uint32_t *def_count)
{
   const size_t mark = state->undo_count;
   const struct lco_block *blk = program->blocks[block];

   for (size_t i = 0; i < blk->instruction_count; ++i) {
      const struct lco_instr *instr = blk->instructions[i];
      const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
      const uint32_t ordinal = state->next_ordinal++;

      if (vn_candidate(instr, info, def_count)) {
         const uint64_t key = vn_key(instr, info, state);
         const size_t bucket = (size_t)(key & (state->bucket_count - 1));
         uint32_t entry_index = state->buckets[bucket];
         bool matched = false;
         ++state->stat_lookups;
         while (entry_index != UINT32_MAX) {
            struct lco_vn_entry *entry = &state->entries[entry_index];
            ++state->stat_chain_steps;
            if (entry->key == key) {
               ++entry->count;
               const bool near =
                  ordinal - entry->ordinal <= state->max_distance;
               /* A fold that adds no live range is free, however far away the
                * representative is: it is already live here. */
               ++state->stat_live_probes;
               const bool free_fold = vn_still_live_after(
                  state->ranges, entry->temp, block, (uint32_t)i,
                  entry->block, entry->instr);
               const bool demand_ok =
                  !state->ranges ||
                  lco_live_ranges_block_demand(state->ranges, block) + 1 <=
                     state->max_demand;
               /* The budget bounds the live ranges a fold creates, so it
                * only applies to a fold that creates one: a free fold is
                * taken however tight the block is. */
               /* A fold whose representative is defined in this same block
                * keeps the extension inside the block: the block's demand
                * already counts the representative's original definition, so
                * reusing it here cannot raise this block's pressure, while
                * the definition it removes lowers it. */
               const bool local =
                  entry->block == (uint32_t)block && state->ranges;
               const bool worth_folding =
                  free_fold || (near && (demand_ok || local));
               if (entry->count >= state->min_occurrences && worth_folding) {
                  if (!vn_record_fold(state, instr->defs[0].value, entry->temp,
                                      entry->reg_class))
                     return false;
                  ++state->folds;
                  matched = true;
               }
               break;
            }
            entry_index = entry->next;
         }
         if (!matched) {
            if (!vn_entry_reserve(state))
               return false;
            const size_t index = state->entry_count++;
            state->entries[index] = (struct lco_vn_entry){
               .key = key,
               .temp = instr->defs[0].value,
               .count = 1,
               .next = state->buckets[bucket],
               .prev = UINT32_MAX,
               .reg_class = (uint8_t)instr->defs[0].reg_class,
               .ordinal = ordinal,
               .block = block,
               .instr = (uint32_t)i,
            };
            if (state->buckets[bucket] != UINT32_MAX)
               state->entries[state->buckets[bucket]].prev = (uint32_t)index;
            state->buckets[bucket] = (uint32_t)index;
            if (!vn_push_undo(state, LCO_VN_UNDO_ENTRY, 0, (uint32_t)index, 0))
               return false;
         }
      }

      /* Every definition starts a new value number, whatever it defines. */
      const uint32_t vn = (uint32_t)(i + 1) | ((uint32_t)block << 20);
      for (unsigned d = 0; d < instr->num_defs; ++d) {
         const struct lco_index def = instr->defs[d];
         if (def.kind == LCO_INDEX_TEMP) {
            if (!vn_set_temp(state, def.value, vn))
               return false;
         } else if (def.kind == LCO_INDEX_FIXED) {
            if (!vn_set_fixed(state, def, vn))
               return false;
         }
      }
   }

   for (uint32_t c = children_start[block]; c < children_start[block + 1]; ++c) {
      if (!vn_visit_block(state, program, cfg, children[c], children_start,
                          children, def_count))
         return false;
   }

   vn_undo_to(state, mark);
   return true;
}

bool
lco_vn_program_with_liveness(struct lco_program *program,
                            const struct lco_live_ranges *ranges)
{
   if (!program || !program->block_count || !program->next_temp)
      return true;

   uint32_t *def_count = calloc(program->next_temp, sizeof(*def_count));
   uint32_t *fold_from = NULL, *fold_to = NULL;
   struct lco_vn_state state = {0};
   struct lco_cfg cfg = {0};
   uint32_t *children_start = NULL, *children = NULL;
   const char *min_env = lco_flag_value(LCO_FLAG_VN_MIN);
   bool ok = def_count != NULL;

   state.ranges = ranges;
   const char *demand_env = lco_flag_value(LCO_FLAG_VN_MAX_DEMAND);
   state.max_demand =
      demand_env ? (unsigned)strtoul(demand_env, NULL, 10) : 200;
   if (!state.max_demand)
      state.max_demand = 200;
   state.min_occurrences = min_env ? (unsigned)strtoul(min_env, NULL, 10) : 2;
   const char *distance_env = lco_flag_value(LCO_FLAG_VN_MAX_DISTANCE);
   state.max_distance =
      distance_env ? (unsigned)strtoul(distance_env, NULL, 10) : 1000;
   if (!state.max_distance)
      state.max_distance = 1000;
   if (!state.min_occurrences)
      state.min_occurrences = 2;

   if (ok) {
      for (size_t b = 0; b < program->block_count && ok; ++b) {
         const struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i)
            for (unsigned d = 0; d < block->instructions[i]->num_defs; ++d)
               if (block->instructions[i]->defs[d].kind == LCO_INDEX_TEMP)
                  ++def_count[block->instructions[i]->defs[d].value];
      }
   }

   /* A CFG the builder cannot resolve (an undecodable terminator, a missing
    * exit) means "no dominator tree", not "out of memory": the pass has to be a
    * no-op there rather than fail the compile. */
   bool have_cfg = ok;
   if (have_cfg && !lco_cfg_build(program, &cfg))
      have_cfg = false;
   if (have_cfg && (!cfg.resolvable || !lco_cfg_compute_idom(&cfg)))
      have_cfg = false;
   if (ok && !have_cfg) {
      /* Nothing can be proved without dominators; leave the program alone. */
      free(def_count);
      lco_cfg_finish(&cfg);
      return true;
   }

   if (ok) {
      state.bucket_count = 1;
      while (state.bucket_count < program->block_count * 64 + 64)
         state.bucket_count *= 2;
      state.buckets = malloc(state.bucket_count * sizeof(*state.buckets));
      state.temp_count = program->next_temp;
      state.temp_vn = calloc(state.temp_count, sizeof(*state.temp_vn));
      children_start = calloc(program->block_count + 1, sizeof(*children_start));
      children = calloc(program->block_count, sizeof(*children));
      ok = state.buckets && state.temp_vn && children_start && children;
      if (ok) {
         for (size_t i = 0; i < state.bucket_count; ++i)
            state.buckets[i] = UINT32_MAX;
         /* Dominator-tree children: idom[child] is the parent. */
         for (size_t b = 1; b < program->block_count; ++b) {
            const uint32_t parent = cfg.idom[b];
            if (parent < program->block_count)
               ++children_start[parent + 1];
         }
         for (size_t b = 0; b + 1 < program->block_count + 1; ++b)
            children_start[b + 1] += children_start[b];
         uint32_t *cursor = calloc(program->block_count, sizeof(*cursor));
         ok = cursor != NULL;
         if (ok) {
            for (size_t b = 1; b < program->block_count; ++b) {
               const uint32_t parent = cfg.idom[b];
               if (parent < program->block_count)
                  children[children_start[parent] + cursor[parent]++] = (uint32_t)b;
            }
            free(cursor);
         }
      }
   }

   if (ok)
      ok = vn_visit_block(&state, program, &cfg, 0, children_start, children,
                          def_count);

   if (ok && lco_flag_value(LCO_FLAG_VN_STATS) && state.fold_count)
      fprintf(stderr, "VN: folded %zu expressions\n", state.fold_count);
   if (ok && lco_flag_value(LCO_FLAG_VN_STATS))
      fprintf(stderr,
              "VN: lookups=%zu chain_steps=%zu live_probes=%zu buckets=%zu\n",
              state.stat_lookups, state.stat_chain_steps, state.stat_live_probes,
              state.bucket_count);

   if (ok && state.fold_count) {
      /* One batched rewrite instead of a full program scan per fold: a block
       * with thousands of folds would otherwise rescan the whole program for
       * each one. */
      struct lco_index *from = malloc(state.fold_count * sizeof(*from));
      struct lco_index *to = malloc(state.fold_count * sizeof(*to));
      if (from && to) {
         for (size_t i = 0; i < state.fold_count; ++i) {
            from[i] = (struct lco_index){
               .kind = LCO_INDEX_TEMP,
               .value = state.fold_from[i],
            };
            to[i] = (struct lco_index){
               .kind = LCO_INDEX_TEMP,
               .reg_class = (enum lco_reg_class)state.fold_class[i],
               .value = state.fold_to[i],
            };
         }
         (void)lco_program_replace_temp_uses_many(program, from, to,
                                                 state.fold_count);
      } else {
         ok = false;
      }
      free(from);
      free(to);
   }

   if (!ok)
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;

   free(def_count);
   free(fold_from);
   free(fold_to);
   free(state.entries);
   free(state.buckets);
   free(state.temp_vn);
   free(state.undo);
   free(state.fold_from);
   free(state.fold_to);
   free(state.fold_class);
   free(children_start);
   free(children);
   lco_cfg_finish(&cfg);
   return ok;
}

bool
lco_vn_program(struct lco_program *program)
{
   return lco_vn_program_with_liveness(program, NULL);
}
