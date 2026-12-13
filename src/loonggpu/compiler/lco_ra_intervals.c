/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_ra_intervals.h"

#include <stdlib.h>
#include <string.h>

#include "lco_liveness.h"
#include "lco_effects.h"
#include "lco_resource_ssa.h"
#include "lco_ra_internal.h"

#include "lco_alloc_override.h"

struct lco_ra_order {
   bool required_predicate;
   uint32_t start;
   uint32_t end;
   uint32_t index;
};

struct placement {
   const struct lco_ra_interval *ranges;
   struct lco_ra_interval_assignment *homes;
   size_t *occupied;
   size_t count;
};

static int
segment_start_cmp(const void *left, const void *right)
{
   const struct lco_ra_segment *a = left, *b = right;
   return a->first < b->first ? -1 : a->first > b->first;
}

static bool
intervals_overlap(const struct lco_ra_interval *a, const struct lco_ra_interval *b)
{
   const size_t first = MAX2(a->start, b->start), last = MIN2(a->end, b->end);
   if (first > last)
      return false;
   if (!a->segment_count && !b->segment_count)
      return true;
   const struct lco_ra_segment hull = {first, last};
   const struct lco_ra_segment *left = a->segment_count ? a->segments : &hull;
   const struct lco_ra_segment *right = b->segment_count ? b->segments : &hull;
   size_t i = 0, j = 0;
   while (i < MAX2(a->segment_count, 1) && j < MAX2(b->segment_count, 1)) {
      if (left[i].first > left[i].last) {
         ++i;
         continue;
      }
      if (right[j].first > right[j].last) {
         ++j;
         continue;
      }
      if (MAX2(first, MAX2(left[i].first, right[j].first)) <=
          MIN2(last, MIN2(left[i].last, right[j].last)))
         return true;
      if (left[i].last < right[j].last)
         ++i;
      else
         ++j;
   }
   return false;
}

/* All fixed and live interference has already been projected onto this
 * interval's physical file. Keep the widest remaining holes for tuples. */
static uint32_t
choose_run(const bool *blocked, const struct lco_ra_pool *pool,
           uint32_t size, uint32_t alignment)
{
   uint32_t best = UINT32_MAX, best_width = UINT32_MAX;
   const uint32_t capacity = pool->limit - pool->base;
   for (uint32_t at = 0; at < capacity;) {
      if (blocked[at]) {
         ++at;
         continue;
      }
      const uint32_t start = at;
      while (at < capacity && !blocked[at])
         ++at;
      const uint32_t width = at - start;
      const uint32_t padding = (0u - (pool->base + start)) & (alignment - 1);
      if (width >= size && padding <= width - size && (best == UINT32_MAX || width < best_width)) {
         best = pool->base + start + padding;
         best_width = width;
      }
   }
   return best;
}

static int
lco_ra_order_cmp(const void *a, const void *b)
{
   const struct lco_ra_order *x = a;
   const struct lco_ra_order *y = b;
   if (x->required_predicate != y->required_predicate)
      return x->required_predicate ? -1 : 1;
   if (x->start != y->start)
      return x->start < y->start ? -1 : 1;
   if (x->end != y->end)
      return x->end < y->end ? -1 : 1;
   return x->index < y->index ? -1 : x->index > y->index;
}

static bool
lco_ra_pool_valid(const struct lco_ra_pool *pool)
{
   return pool->limit >= pool->base;
}

static void
lco_ra_failure_set(struct lco_ra_interval_failure *failure, bool valid,
                   bool out_of_memory, uint32_t interval, uint32_t required,
                   uint32_t alignment, uint32_t available,
                   uint32_t largest_run)
{
   if (!failure)
      return;
   *failure = (struct lco_ra_interval_failure){
      .valid = valid,
      .out_of_memory = out_of_memory,
      .interval = interval,
      .required = required,
      .alignment = alignment,
      .available = available,
      .largest_run = largest_run,
   };
}

/* Largest run of free slots that starts at a register satisfying p alignment;
 * this is the number the allocator actually needs, so a diagnostic can say
 * "required 2, largest aligned run 1" instead of only "no space". */
static uint32_t
lco_ra_largest_aligned_run(const bool *used, uint32_t base, uint32_t capacity,
                           uint32_t alignment, uint32_t *available)
{
   uint32_t free_slots = 0, largest = 0;
   for (uint32_t offset = 0; offset < capacity; ++offset) {
      if (used[offset])
         continue;
      ++free_slots;
   }
   for (uint32_t offset = 0; offset < capacity; ++offset) {
      /* Alignment is on the physical register number, so the pool base takes
       * part in the test. */
      if (used[offset] || (base + offset) % alignment)
         continue;
      uint32_t run = 0;
      for (uint32_t i = offset; i < capacity && !used[i]; ++i)
         ++run;
      if (run > largest)
         largest = run;
   }
   if (available)
      *available = free_slots;
   return largest;
}

void
lco_ra_init_interval_pools(const struct lco_program *program, const bool *reserved_sgpr,
                           const bool *reserved_vgpr, struct lco_ra_pool pools[LCO_REG_CLASS_COUNT])
{
   pools[LCO_REG_SGPR] = (struct lco_ra_pool){0, LCO_ABI_ORDINARY_SGPR_COUNT, reserved_sgpr};
   pools[LCO_REG_VGPR] = (struct lco_ra_pool){0, lco_vgpr_limit(program), reserved_vgpr};
   pools[LCO_REG_LANE_MASK] = (struct lco_ra_pool){LCO_PREDICATE_BASE, LCO_PREDICATE_END, NULL};
   pools[LCO_REG_SCC] = (struct lco_ra_pool){LCO_SCC_REGISTER, LCO_SCC_REGISTER + 1, NULL};
}

static void
init_blocked_words(bool *map, const struct lco_ra_pool *pool, uint32_t excluded)
{
   const unsigned capacity = pool->limit - pool->base;
   if (pool->reserved)
      memcpy(map, pool->reserved, capacity * sizeof(*map));
   else
      memset(map, 0, capacity * sizeof(*map));
   while (excluded) {
      const unsigned slot = u_bit_scan(&excluded);
      if (slot < capacity)
         map[slot] = true;
   }
}

/* Every placement, including a proposed long-lived residence, observes
 * interference with the assigned words in the same physical register file. */
static void
block_interference(bool *map, const struct lco_ra_pool *pool,
                   const struct lco_ra_interval *request, const struct lco_ra_interval *assigned,
                   uint32_t reg, enum lco_reg_class file)
{
   if (file == lco_ra_assigned_file(assigned, reg) &&
       intervals_overlap(request, assigned))
      memset(map + (reg - pool->base), true, assigned->size * sizeof(*map));
}

static uint32_t
place_interval(const struct lco_ra_interval *intervals, size_t count,
               const struct lco_ra_interval *interval, const struct lco_ra_interval_assignment *out,
               const bool *map, const struct lco_ra_pool *pool)
{
   const uint32_t capacity = pool->limit - pool->base;
   bool placed = false;
   uint32_t reg = pool->base;
   if (interval->size > capacity)
      return UINT32_MAX;

   /* The hint is tried once, before first-fit: a preferred register that is
    * already taken (or cannot hold the run) must not turn into a failure, it
    * only loses its preference. */
   if (interval->has_prefer_interval &&
       interval->prefer_interval < count &&
       out[interval->prefer_interval].assigned) {
      const int64_t candidate = (int64_t)out[interval->prefer_interval].reg +
                                interval->prefer_offset;
      if (candidate >= pool->base &&
          candidate + interval->size <= pool->limit &&
          candidate % interval->alignment == 0) {
         if (!memchr(map + (candidate - pool->base), true, interval->size)) {
            reg = candidate;
            placed = true;
         }
      }
   }
   /* A tuple can overlap several correctly placed input words. Score
    * every feasible input-derived base by the number of moves it removes.
    * Keep the original preference on a tie. */
   if (interval->copy_sources && (interval->size == 3 || intervals[interval->copy_sources - 1].next_copy_source)) {
      unsigned votes[LCO_ABI_VISIBLE_VGPR_COUNT] = {0};
      for (uint32_t link = interval->copy_sources; link; ) {
         const uint32_t src = link - 1;
         link = intervals[src].next_copy_source;
         if (!out[src].assigned)
            continue;
         const int64_t base = (int64_t)out[src].reg + intervals[src].copy_offset;
         if (base >= pool->base && base + interval->size <= pool->limit &&
             base < ARRAY_SIZE(votes) && base % interval->alignment == 0)
            ++votes[base];
      }
      unsigned best = placed && reg < ARRAY_SIZE(votes) ? votes[reg] : 0;
      for (uint32_t base = pool->base; base < ARRAY_SIZE(votes) && base <= pool->limit - interval->size; ++base) {
         if (votes[base] <= best || memchr(map + (base - pool->base), true, interval->size))
            continue;
         reg = base;
         placed = true;
         best = votes[base];
      }
   }
   /* Place the first dying scalar in a free six-word sampler window.
    * Later producers can follow its relative offsets without a shuffle. */
   if (!placed && interval->size == 1 && interval->copy_offset <= 0 &&
       interval->copy_offset >= -5 && interval->sampler_input) {
      uint32_t base = choose_run(map, pool, 6, 1);
      if (base != UINT32_MAX)
         return base - interval->copy_offset;
   }
   if (!placed && interval->has_prefer && interval->prefer_reg >= pool->base &&
       (uint64_t)interval->prefer_reg + interval->size <= pool->limit &&
       interval->prefer_reg % interval->alignment == 0) {
      const uint32_t candidate = interval->prefer_reg;
      if (!memchr(map + (candidate - pool->base), true, interval->size)) {
         reg = candidate;
         placed = true;
      }
   }
   return placed ? reg : choose_run(map, pool, interval->size, interval->alignment);
}

static void
record_home(struct placement *state, size_t index, uint32_t reg)
{
   state->homes[index] = (struct lco_ra_interval_assignment){.assigned = true, .reg = reg};
   state->occupied[state->count++] = index;
}

/* Residency candidates arrive in cost order. Instruction-ordered requests
 * can discard expired occupancies while retaining their homes for copy ties. */
static uint32_t
assign_interval(struct placement *state, size_t count, size_t index, const struct lco_ra_pool *pool,
                uint32_t excluded, bool ordered, bool *blocked, enum lco_reg_class file)
{
   const struct lco_ra_interval *request = &state->ranges[index];
   init_blocked_words(blocked, pool, excluded);
   size_t keep = 0;
   for (size_t i = 0; i < state->count; ++i) {
      size_t other = state->occupied[i];
      if (ordered && state->ranges[other].end < request->start)
         continue;
      block_interference(blocked, pool, request, &state->ranges[other], state->homes[other].reg, file);
      state->occupied[keep++] = other;
   }
   state->count = keep;
   uint32_t reg = place_interval(state->ranges, count, request, state->homes, blocked, pool);
   if (reg != UINT32_MAX)
      record_home(state, index, reg);
   return reg;
}

/* Preserve the before/after occupancy of the same slot across instructions. */
static size_t
fixed_predicate_intervals(const uint8_t *occupied, size_t count, struct lco_ra_interval *out)
{
   size_t written = 0;
   for (unsigned slot = 0; slot < LCO_PREDICATE_COUNT; ++slot) {
      size_t start = 0;
      bool live = false;
      for (size_t phase = 0; phase <= 2 * count; ++phase) {
         unsigned bit = 1u << (slot + (phase % 2) * 4);
         bool busy = phase < 2 * count && (occupied[phase / 2] & bit);
         if (busy && !live)
            start = phase;
         bool ended = live && !busy;
         live = busy;
         if (!ended)
            continue;
         if (out)
            out[written] = (struct lco_ra_interval){
               .id = UINT32_MAX, .start = start, .end = phase - 1,
               .reg_class = LCO_REG_LANE_MASK, .predicate_resident = true,
               .size = 1, .alignment = 1, .fixed = true, .fixed_reg = LCO_PREDICATE_BASE + slot,
            };
         ++written;
      }
   }
   return written;
}

bool
lco_ra_allocate_intervals(const struct lco_ra_interval *intervals,
                          size_t count, const struct lco_ra_pool *pools,
                          struct lco_ra_interval_assignment *out,
                          struct lco_ra_interval_failure *failure)
{
   if (failure)
      memset(failure, 0, sizeof(*failure));
   if (count && (!intervals || !pools || !out)) {
      lco_ra_failure_set(failure, false, false, 0, 0, 0, 0, 0);
      return false;
   }
   /* Interval identities and the active list are uint32_t. */
   if (count > UINT32_MAX) {
      lco_ra_failure_set(failure, false, false, 0, 0, 0, 0, 0);
      return false;
   }
   if (!count)
      return true;
   memset(out, 0, count * sizeof(*out));

   struct lco_ra_order *order = calloc(count, sizeof(*order));
   struct placement state = {intervals, out, calloc(count, sizeof(size_t)), 0};
   bool *map = NULL;
   if (!order || !state.occupied) {
      free(order);
      free(state.occupied);
      lco_ra_failure_set(failure, false, true, 0, 0, 0, 0, 0);
      return false;
   }

   bool ok = true;
   for (size_t i = 0; i < count; ++i) {
      const struct lco_ra_interval *interval = &intervals[i];
      if (interval->reg_class >= LCO_REG_CLASS_COUNT ||
          interval->end < interval->start || !interval->size ||
          !interval->alignment ||
          (interval->alignment & (interval->alignment - 1))) {
         ok = false;
         lco_ra_failure_set(failure, false, false, (uint32_t)i,
                            interval->size, interval->alignment, 0, 0);
      } else if (!lco_ra_pool_valid(
                    &pools[lco_ra_interval_file(interval)])) {
         ok = false;
         lco_ra_failure_set(failure, false, false, (uint32_t)i,
                            interval->size, interval->alignment, 0, 0);
      } else if (interval->fixed &&
                 (interval->fixed_reg <
                      pools[lco_ra_interval_file(interval)].base ||
                  (uint64_t)interval->fixed_reg + interval->size >
                     pools[lco_ra_interval_file(interval)].limit)) {
         ok = false;
         lco_ra_failure_set(failure, false, false, (uint32_t)i,
                            interval->size, interval->alignment, 0, 0);
      }
      for (size_t j = 0; ok && j < interval->segment_count; ++j) {
         const struct lco_ra_segment *segments = interval->segments;
         if (!segments || segments[j].first > segments[j].last ||
             (j && segments[j].first <= segments[j - 1].last)) {
            ok = false;
            lco_ra_failure_set(failure, false, false, i, interval->size, interval->alignment, 0, 0);
         }
      }
      if (!ok)
         goto done;
      order[i] = (struct lco_ra_order){
         .required_predicate = interval->predicate_resident && !interval->fixed,
         .start = interval->start,
         .end = interval->end,
         .index = (uint32_t)i,
      };
   }
   qsort(order, count, sizeof(*order), lco_ra_order_cmp);

   for (size_t i = 0; i < count; ++i)
      if (intervals[i].fixed)
         record_home(&state, i, intervals[i].fixed_reg);

   uint32_t max_capacity = 0;
   for (size_t i = 0; i < count; ++i) {
      const struct lco_ra_pool *pool = &pools[lco_ra_interval_file(&intervals[i])];
      max_capacity = MAX2(max_capacity, pool->limit - pool->base);
   }
   map = calloc(MAX2(max_capacity, 1), sizeof(*map));
   if (!map) {
      ok = false;
      lco_ra_failure_set(failure, false, true, 0, 0, 0, 0, 0);
      goto done;
   }

   unsigned refused_pool = LCO_REG_CLASS_COUNT;
   for (size_t o = 0; o < count; ++o) {
      const struct lco_ra_interval *interval = &intervals[order[o].index];
      const unsigned pool_index = lco_ra_interval_file(interval);
      const struct lco_ra_pool *pool = &pools[pool_index];
      const uint32_t capacity = pool->limit - pool->base;
      /* Gather independent predicate or SCC conflicts in the same scan. */
      if (interval->fixed || (!ok && pool_index != refused_pool))
         continue;
      uint32_t reg = UINT32_MAX;
      if (interval->can_use_predicate) {
         const struct lco_ra_pool *pred = &pools[LCO_REG_LANE_MASK];
         bool busy[LCO_PREDICATE_COUNT];
         if (pred->base == LCO_PREDICATE_BASE && pred->limit == LCO_PREDICATE_END)
            reg = assign_interval(&state, count, order[o].index, pred, 0, true, busy, LCO_REG_LANE_MASK);
      }
      if (reg == UINT32_MAX)
         reg = assign_interval(&state, count, order[o].index, pool, interval->excluded_slots, !order[o].required_predicate, map, pool_index);
      if (reg == UINT32_MAX) {
         if (ok) {
            uint32_t available = 0;
            const uint32_t largest = lco_ra_largest_aligned_run(
               map, pool->base, capacity, interval->alignment, &available);
            lco_ra_failure_set(failure, true, false, order[o].index,
                               interval->size, interval->alignment, available, largest);
         }
         refused_pool = pool_index;
         const uint32_t group = order[o].index + 1;
         bool shared_blocker = false;
         for (size_t i = 0; i < state.count; ++i) {
            size_t idx = state.occupied[i];
            const struct lco_ra_interval *live = &intervals[idx];
            if (!live->fixed && lco_ra_assigned_file(live, out[idx].reg) == pool_index &&
                intervals_overlap(interval, live)) {
               if (pool_index == LCO_REG_LANE_MASK && out[idx].split_group)
                  shared_blocker = true;
               out[idx].conflicts = true;
               if (ok && failure)
                  failure->live_words += live->size;
            }
         }
         ok = false;
         if (pool_index == LCO_REG_LANE_MASK) {
            if (shared_blocker)
               continue;
            out[order[o].index].split_group = group;
            for (size_t i = 0; i < state.count; ++i) {
               size_t idx = state.occupied[i];
               const struct lco_ra_interval *live = &intervals[idx];
               if (!live->fixed && lco_ra_assigned_file(live, out[idx].reg) == pool_index &&
                   intervals_overlap(interval, live))
                  out[idx].split_group = group;
            }
         } else if (pool_index != LCO_REG_SCC)
            goto done;
         out[order[o].index].conflicts = true;
      }
   }

   if (ok)
      ok = lco_ra_verify_interval_homes(intervals, count, 0, pools, out, failure);
done:
   free(map);
   free(order);
   free(state.occupied);
   if (!ok)
      for (size_t i = 0; i < count; ++i)
         out[i] = (struct lco_ra_interval_assignment){.conflicts = out[i].conflicts, .split_group = out[i].split_group};
   return ok;
}

static int
lco_ra_range_interval_cmp(const void *a, const void *b)
{
   const struct lco_ra_interval *x = a;
   const struct lco_ra_interval *y = b;
   if (x->start != y->start)
      return x->start < y->start ? -1 : 1;
   if (x->end != y->end)
      return x->end < y->end ? -1 : 1;
   return x->id < y->id ? -1 : x->id > y->id;
}


static uint32_t
lco_ra_uf_find(uint32_t *parent, uint32_t value)
{
   uint32_t root = value;
   while (parent[root] != root)
      root = parent[root];
   while (parent[value] != root) {
      const uint32_t next = parent[value];
      parent[value] = root;
      value = next;
   }
   return root;
}

static void
lco_ra_uf_union(uint32_t *parent, uint32_t *align, uint32_t a, uint32_t b,
                uint32_t group_align)
{
   const uint32_t ra = lco_ra_uf_find(parent, a);
   const uint32_t rb = lco_ra_uf_find(parent, b);
   uint32_t merged = align[ra] > align[rb] ? align[ra] : align[rb];
   if (group_align > merged)
      merged = group_align;
   if (ra != rb)
      parent[rb] = ra;
   align[ra] = merged;
}
bool
lco_ra_intervals_from_ranges(const struct lco_program *program,
                             const uint8_t *classes,
                             const struct lco_live_ranges *ranges,
                             const uint32_t *pin_end,
                             struct lco_ra_interval **out,
                             size_t *out_count)
{
   return lco_ra_intervals_from_ranges_ex(program, classes, ranges, pin_end,
                                          true, false, out, out_count);
}

/* A split or collect reads its sources before publishing any destination.
 * When a complete source interval dies here its last word can share a
 * destination word. Use the two offsets to propose a base, subject to the
 * usual free-run, fixed-register and alignment checks. */
static void
prefer_copy_locations(const struct lco_program *program,
                    const struct lco_ra_group_member *groups,
                    struct lco_ra_interval *intervals, size_t count,
                    uint32_t *by_root, uint32_t *phi_parent)
{
   for (uint32_t t = 0; t < program->next_temp; ++t) {
      by_root[t] = UINT32_MAX;
      phi_parent[t] = t;
   }
   for (size_t i = 0; i < count; ++i)
      if (!intervals[i].fixed && intervals[i].id < program->next_temp)
         by_root[intervals[i].id] = i;
   uint32_t pos = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i, pos += 2) {
         const struct lco_instr *ins = block->instructions[i];
         if (lco_opcode_infos[ins->opcode].is_phi && ins->defs[0].kind == LCO_INDEX_TEMP) {
            const struct lco_index def = ins->defs[0];
            struct lco_ra_group_member dst = groups[def.value];
            uint32_t di = by_root[dst.root];
            for (unsigned s = 0; di != UINT32_MAX && s < ins->num_srcs; ++s) {
               const struct lco_index arg = ins->srcs[s];
               if (arg.kind != LCO_INDEX_TEMP || arg.reg_class != def.reg_class || arg.modifiers)
                  continue;
               struct lco_ra_group_member src = groups[arg.value];
               uint32_t si = by_root[src.root];
               if (si == UINT32_MAX || si == di)
                  continue;
               /* Single-word phis give all arms a common preference, even
                * across nested joins. Keep the member intervals separate so
                * intervening fixed uses, loops and overlapping inputs still
                * participate in ordinary interference checks. */
               if (intervals[si].size == 1 && intervals[di].size == 1) {
                  uint32_t x = lco_ra_uf_find(phi_parent, src.root);
                  uint32_t y = lco_ra_uf_find(phi_parent, dst.root);
                  if (by_root[x] < by_root[y])
                     phi_parent[y] = x;
                  else
                     phi_parent[x] = y;
                  continue;
               }
               /* The later interval can request the earlier one's slot on
                * either a forward edge or a latch. Interference stays intact. */
               uint32_t early = si, late = di;
               int32_t offset = (int32_t)src.offset - (int32_t)dst.offset;
               if (intervals[di].end < intervals[si].start) {
                  early = di;
                  late = si;
                  offset = -offset;
               }
               if (intervals[early].end < intervals[late].start && !intervals[late].has_prefer_interval) {
                  intervals[late].has_prefer_interval = true;
                  intervals[late].prefer_interval = early;
                  intervals[late].prefer_offset = offset;
               }
            }
            continue;
         }
         /* Keep both request tuples distinct until the second issue.
          * Reusing even one pending input forces an early VM drain. */
         if ((ins->opcode == LCO_OPCODE_SAMP_D_W6 || ins->opcode == LCO_OPCODE_SAMP) &&
             ins->srcs[0].kind == LCO_INDEX_TEMP) {
            uint32_t tuple = by_root[groups[ins->srcs[0].value].root];
            if (tuple != UINT32_MAX && intervals[tuple].end == pos + 1) {
               for (size_t j = i + 1; j < block->instruction_count && j <= i + 8; ++j) {
                  const struct lco_instr *next = block->instructions[j];
                  if (next->opcode == ins->opcode) {
                     intervals[tuple].end = pos + 2 * (j - i) + 1;
                     break;
                  }
                  if (next->opcode != LCO_OPCODE_P_PARALLELCOPY6 &&
                      next->opcode != LCO_OPCODE_P_PARALLELCOPY3 &&
                      next->opcode != LCO_OPCODE_V_ADD_F32 &&
                      next->opcode != LCO_OPCODE_P_QUAD_PERM &&
                      next->opcode != LCO_OPCODE_P_QUAD_SUB &&
                      next->opcode != LCO_OPCODE_V_FMA_F32 &&
                      next->opcode != LCO_OPCODE_V_MOV_IMM_B32)
                     break;
               }
            }
         }
         if (!lco_opcode_infos[ins->opcode].is_value_copy || ins->is_phi_transfer ||
             ins->num_srcs != ins->num_defs)
            continue;
         for (unsigned word = 0; word < ins->num_defs; ++word) {
            const struct lco_index d = ins->defs[word], s = ins->srcs[word];
            if (d.kind != LCO_INDEX_TEMP || s.kind != LCO_INDEX_TEMP ||
                s.reg_class != d.reg_class || s.modifiers ||
                (d.reg_class != LCO_REG_VGPR && d.reg_class != LCO_REG_SGPR))
               continue;
            const struct lco_ra_group_member dst = groups[d.value], src = groups[s.value];
            if (dst.root == src.root || (dst.size <= 1 && src.size <= 1))
               continue;
            const uint32_t di = by_root[dst.root], si = by_root[src.root];
            if (di == UINT32_MAX || si == UINT32_MAX ||
                intervals[di].start != pos || intervals[si].start >= pos ||
                intervals[si].end != pos + 1)
               continue;
            intervals[si].end = pos - 1;
            /* Anchor the later producer to the earlier one even when their
             * order in the sampler tuple is reversed. */
            if (dst.size >= 6 && src.size == 1 && d.reg_class == LCO_REG_VGPR) {
               intervals[si].sampler_input = dst.size == 6 && intervals[si].alignment == 1;
               for (uint32_t link = intervals[di].copy_sources; link; ) {
                  const uint32_t other = link - 1;
                  link = intervals[other].next_copy_source;
                  if (intervals[other].size != 1)
                     continue;
                  const bool forward = intervals[other].start < intervals[si].start;
                  struct lco_ra_interval *later = &intervals[forward ? si : other];
                  if (later->has_prefer_interval)
                     continue;
                  const int32_t delta = intervals[other].copy_offset + (int32_t)dst.offset;
                  later->has_prefer_interval = true;
                  later->prefer_interval = forward ? other : si;
                  later->prefer_offset = forward ? delta : -delta;
               }
            }
            intervals[si].copy_offset = (int32_t)src.offset - (int32_t)dst.offset;
            intervals[si].next_copy_source = intervals[di].copy_sources;
            intervals[di].copy_sources = si + 1;
            if (!intervals[di].has_prefer_interval) {
               intervals[di].has_prefer_interval = true;
               intervals[di].prefer_interval = si;
               intervals[di].prefer_offset = (int32_t)src.offset - (int32_t)dst.offset;
            }
         }
      }
   }
   /* The representative is the first interval in allocation order. A
    * conflicting member can use another register without breaking the
    * preference shared by the remaining incoming edges. */
   for (uint32_t t = 0; t < program->next_temp; ++t) {
      if (phi_parent[t] == t)
         continue;
      uint32_t member = by_root[t];
      uint32_t first = by_root[lco_ra_uf_find(phi_parent, t)];
      if (!intervals[member].has_prefer_interval) {
         intervals[member].has_prefer_interval = true;
         intervals[member].prefer_interval = first;
      }
   }

}

/* A data bitmap may use either file when its producer and every consumer
 * encode a predicate operand. An instruction reads before it writes, so a
 * dying source can hand its word to the destination in the same instruction. */
static void
mark_predicate_alternatives(const struct lco_program *program, struct lco_ra_interval *intervals,
                            size_t count, const struct lco_live_ranges *ranges,
                            const uint32_t *pin_end, uint32_t *by_temp)
{
   for (uint32_t t = 0; t < ranges->temp_count; ++t)
      by_temp[t] = UINT32_MAX;
   for (size_t i = 0; i < count; ++i) {
      struct lco_ra_interval *r = &intervals[i];
      if (r->fixed || r->reg_class != LCO_REG_LANE_MASK || r->size != 1 || !ranges->count[r->id])
         continue;
      bool legal = true;
      for (uint32_t k = 0; k < ranges->count[r->id] && legal; ++k) {
         const struct lco_live_range *range = &ranges->ranges[ranges->start[r->id] + k];
         const struct lco_instr *def = program->blocks[range->def_block]->instructions[range->def_instr];
         legal = lco_ra_def_accepts_predicate(def) && (ranges->count[r->id] == 1 || def->is_gate_fill);
      }
      if (legal) {
         r->can_use_predicate = true;
         by_temp[r->id] = i;
      }
   }
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *ins = block->instructions[i];
         for (unsigned s = 0; s < ins->num_srcs; ++s) {
            struct lco_index op = ins->srcs[s];
            if (op.kind != LCO_INDEX_TEMP || op.value >= ranges->temp_count || by_temp[op.value] == UINT32_MAX)
               continue;
            /* RD8 also writes its incoming carry. Keep that version in its
             * original class until both sides of the tie can be placed. */
            if ((s == 2 && lco_instr_writes_carry(ins)) || !lco_ra_source_accepts_predicate(ins, s))
               intervals[by_temp[op.value]].can_use_predicate = false;
         }
      }
   }
   for (size_t i = 0; i < count; ++i) {
      struct lco_ra_interval *r = &intervals[i];
      if (!r->can_use_predicate || ranges->count[r->id] != 1)
         continue;
      const struct lco_live_range *range = &ranges->ranges[ranges->start[r->id]];
      if (range->wraps)
         continue;
      if (range->start_block == range->def_block && range->start_instr == range->def_instr &&
          !(r->start & 1) && r->start < r->end)
         ++r->start;
      /* A phi can read on an edge after the last physical instruction. A
       * live-through block or a pinned latch also owns the write phase. */
      if (range->has_use && (!pin_end || pin_end[r->id] == UINT32_MAX) &&
          range->last_use_block == range->end_block && range->last_use_instr == range->end_instr &&
          (r->end & 1) && r->start < r->end)
         --r->end;
   }
}

bool
lco_ra_intervals_from_ranges_convex(const struct lco_program *program,
                                    const uint8_t *classes,
                                    const struct lco_live_ranges *ranges,
                                    const uint32_t *pin_end,
                                    const struct lco_ra_group_member *groups,
                                    struct lco_ra_interval **out,
                                    size_t *out_count)
{
   struct lco_ra_interval *per_def = NULL;
   size_t per_def_count = 0;
   if (!lco_ra_intervals_from_ranges_ex(program, classes, ranges, pin_end,
                                        false, true, &per_def, &per_def_count))
      return false;
   if (!out || !out_count) {
      free(per_def);
      return false;
   }
   *out = NULL;
   *out_count = 0;

   const uint32_t temp_count = ranges->temp_count;
   uint32_t *start = malloc(temp_count * sizeof(*start));
   uint32_t *end = malloc(temp_count * sizeof(*end));
   uint32_t *size = calloc(temp_count, sizeof(*size));
   uint32_t *alignment = calloc(temp_count, sizeof(*alignment));
   uint8_t *cls = calloc(temp_count, sizeof(*cls));
   if (temp_count && (!start || !end || !size || !alignment || !cls)) {
      free(start);
      free(end);
      free(size);
      free(alignment);
      free(cls);
      free(per_def);
      return false;
   }
   for (uint32_t t = 0; t < temp_count; ++t) {
      start[t] = UINT32_MAX;
      end[t] = 0;
   }
   size_t fixed_count = 0;
   for (size_t i = 0; i < per_def_count; ++i) {
      const struct lco_ra_interval *interval = &per_def[i];
      if (interval->fixed || interval->id == UINT32_MAX) {
         ++fixed_count;
         continue;
      }
      const uint32_t t = interval->id;
      if (t >= temp_count)
         continue;
      if (start[t] == UINT32_MAX || interval->start < start[t])
         start[t] = interval->start;
      if (interval->end > end[t])
         end[t] = interval->end;
      if (size[t] < interval->size)
         size[t] = interval->size;
      if (alignment[t] < interval->alignment)
         alignment[t] = interval->alignment;
      cls[t] = (uint8_t)interval->reg_class;
   }

   if (groups) {
      /* Fold every tuple group into its leader's interval.  Without this the
       * scan allocates the members independently and the packer then sees a
       * pair that is neither consecutive nor aligned; the linear path can skip
       * this because it materializes parallel copies itself, the convex path
       * cannot. */
      for (uint32_t t = 0; t < temp_count; ++t) {
         const uint32_t root = groups[t].root;
         if (root == t || root >= temp_count || start[t] == UINT32_MAX)
            continue;
         if (start[root] == UINT32_MAX || start[t] < start[root])
            start[root] = start[t];
         if (end[t] > end[root])
            end[root] = end[t];
         cls[root] = cls[t];
         start[t] = UINT32_MAX; /* owned by the leader now */
      }
      for (uint32_t t = 0; t < temp_count; ++t) {
         if (start[t] == UINT32_MAX || groups[t].root != t)
            continue;
         if (groups[t].size > 1) {
            /* The convex group model is authoritative for its runs: the bridge
             * below unions descriptor windows by temporary number, which does
             * not hold for a tuple built from interleaved temporaries, and its
             * width need not match the members the allocator rewrites. */
            size[t] = groups[t].size;
            alignment[t] = groups[t].alignment ? groups[t].alignment : 1;
         } else {
            if (size[t] < groups[t].size)
               size[t] = groups[t].size;
            if (alignment[t] < groups[t].alignment)
               alignment[t] = groups[t].alignment;
         }
      }
   }

   size_t temp_intervals = 0;
   for (uint32_t t = 0; t < temp_count; ++t)
      if (start[t] != UINT32_MAX)
         ++temp_intervals;
   /* Per-definition intervals already include live-through blocks and loop
    * pins. Union them by temporary after grouping the physical tuples. */
   /* Count the actual spans of each scalar-file home, including all words
    * of a tuple. A parked lane bitmap uses exactly the same physical file. */
   size_t segment_count = 0;
   for (size_t i = 0; i < per_def_count; ++i) {
      const struct lco_ra_interval *def = &per_def[i];
      if (!def->fixed && lco_ra_interval_file(def) == LCO_REG_SGPR)
         ++segment_count;
   }
   const size_t merged_count = temp_intervals + fixed_count;
   struct lco_ra_interval *merged = calloc(1, merged_count * sizeof(*merged) +
                                               segment_count * sizeof(struct lco_ra_segment));
   if (!merged && temp_intervals + fixed_count) {
      free(start);
      free(end);
      free(size);
      free(alignment);
      free(cls);
      free(per_def);
      return false;
   }
   struct lco_ra_segment *segments = merged ? (void *)(merged + merged_count) : NULL;
   size_t w = 0;
   for (uint32_t t = 0; t < temp_count; ++t) {
      if (start[t] == UINT32_MAX)
         continue;
      merged[w++] = (struct lco_ra_interval){
         .id = t,
         .start = start[t],
         .end = end[t],
         .reg_class = (enum lco_reg_class)cls[t],
         .size = size[t] ? size[t] : 1,
         .alignment = alignment[t] ? alignment[t] : 1,
      };
      start[t] = w - 1; /* temporary -> merged interval, until the sort below */
   }
   /* Resolve each member to the leader that owns its physical run. Reuse
    * the alignment scratch to size the leader's slice of segment storage. */
   for (uint32_t t = 0; t < temp_count; ++t) {
      if (groups && groups[t].root < temp_count)
         start[t] = start[groups[t].root];
      alignment[t] = 0;
   }
   for (size_t i = 0; i < per_def_count; ++i) {
      const struct lco_ra_interval *def = &per_def[i];
      if (!def->fixed && def->id < temp_count && start[def->id] != UINT32_MAX &&
          lco_ra_interval_file(def) == LCO_REG_SGPR)
         ++alignment[start[def->id]];
   }
   for (size_t i = 0; i < w; ++i) {
      if (alignment[i] > 1) {
         merged[i].segments = segments;
         segments += alignment[i];
      }
   }
   for (size_t i = 0; i < per_def_count; ++i) {
      const struct lco_ra_interval *def = &per_def[i];
      if (def->fixed || def->id == UINT32_MAX) {
         merged[w++] = *def;
         continue;
      }
      if (def->id >= temp_count || start[def->id] == UINT32_MAX)
         continue;
      struct lco_ra_interval *home = &merged[start[def->id]];
      if (!home->segments)
         continue;
      /* The bridge orders definitions by flattened start. Merge overlapping
       * reaching versions and adjacent writes, retaining every actual gap. */
      struct lco_ra_segment *parts = (struct lco_ra_segment *)home->segments;
      size_t n = home->segment_count;
      if (n && (uint64_t)def->start <= (uint64_t)parts[n - 1].last + 1)
         parts[n - 1].last = MAX2(parts[n - 1].last, def->end);
      else
         parts[home->segment_count++] = (struct lco_ra_segment){def->start, def->end};
   }
   qsort(merged, w, sizeof(*merged), lco_ra_range_interval_cmp);
   if (groups)
      prefer_copy_locations(program, groups, merged, w, start, end);
   mark_predicate_alternatives(program, merged, w, ranges, pin_end, start);
   free(start);
   free(end);
   free(size);
   free(alignment);
   free(cls);
   free(per_def);
   *out = merged;
   *out_count = w;
   return true;
}

/* A named definition requests the singleton itself. An anonymous writer
 * reserves its write phase. Raw reads observe the current owner's value. */
static bool
anonymous_condition_write(const struct lco_instr *instr)
{
   if (!lco_instr_defines_scc(instr))
      return false;
   for (unsigned d = 0; d < instr->num_defs; ++d)
      if (instr->defs[d].kind == LCO_INDEX_TEMP && instr->defs[d].reg_class == LCO_REG_SCC)
         return false;
   return true;
}

bool
lco_ra_intervals_from_ranges_ex(const struct lco_program *program,
                                const uint8_t *classes,
                                const struct lco_live_ranges *ranges,
                                const uint32_t *pin_end,
                                bool descriptor_windows,
                                bool dead_definitions,
                                struct lco_ra_interval **out,
                                size_t *out_count)
{
   if (!out || !out_count)
      return false;
   *out = NULL;
   *out_count = 0;
   if (!program || !classes || !ranges ||
       ranges->temp_count != program->next_temp)
      return false;

   const size_t blocks = program->block_count;
   size_t *base = calloc(blocks + 1, sizeof(*base));
   if (!base)
      return false;
   for (size_t b = 0; b < blocks; ++b) {
      size_t instructions = program->blocks[b]->instruction_count;
      if (instructions > UINT32_MAX / 2 - base[b]) {
         free(base);
         return false;
      }
      base[b + 1] = base[b] + instructions;
   }

   const uint32_t temp_count = ranges->temp_count;
   uint32_t *parent = temp_count ? malloc(temp_count * sizeof(*parent)) : NULL;
   uint32_t *align = temp_count ? calloc(temp_count, sizeof(*align)) : NULL;
   if (temp_count && (!parent || !align)) {
      free(parent);
      free(align);
      free(base);
      return false;
   }
   for (uint32_t t = 0; t < temp_count; ++t) {
      parent[t] = t;
      align[t] = 1;
   }
   /* A group is one allocator interval: its members must receive consecutive,
    * equally aligned physical registers.  Union the explicit source and
    * definition groups here; descriptor tails are added below when the caller
    * asks for them. */
   for (size_t b = 0; b < blocks; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (info->def_group_size > 1 && info->two_address_src < 0 &&
             !info->is_parallel_copy && info->def_group_size <= instr->num_defs) {
            bool valid = true;
            const enum lco_reg_class cls = instr->defs[0].reg_class;
            for (unsigned d = 0; d < info->def_group_size; ++d) {
               const struct lco_index def = instr->defs[d];
               if (def.kind != LCO_INDEX_TEMP || def.value >= temp_count ||
                   def.reg_class != cls ||
                   (cls != LCO_REG_VGPR && cls != LCO_REG_SGPR))
                  valid = false;
            }
            for (unsigned d = 1; valid && d < info->def_group_size; ++d)
               lco_ra_uf_union(parent, align, instr->defs[0].value,
                              instr->defs[d].value,
                              lco_operand_group_alignment(program, instr, true));
         }
         if (info->src_group_size > 1 && info->src_group_size <= instr->num_srcs) {
            bool valid = true;
            const enum lco_reg_class cls = instr->srcs[0].reg_class;
            for (unsigned s = 0; s < info->src_group_size; ++s) {
               const struct lco_index src = instr->srcs[s];
               if (src.kind != LCO_INDEX_TEMP || src.value >= temp_count ||
                   src.reg_class != cls ||
                   (cls != LCO_REG_VGPR && cls != LCO_REG_SGPR))
                  valid = false;
            }
            for (unsigned s = 1; valid && s < info->src_group_size; ++s)
               lco_ra_uf_union(parent, align, instr->srcs[0].value,
                              instr->srcs[s].value,
                              lco_operand_group_alignment(program, instr, false));
         }
         /* The wide formats read a 64-bit source as an aligned VGPR pair,
          * but the opcode declares no src_group_size: the two halves are
          * ordinary source slots.  Union them so the interval view gives the
          * pair one consecutive, 2-aligned run. */
         /* The table says whether the opcode carries a wide value; how many
          * wide sources it carries is half its source list, because each pair
          * occupies two ordinary source slots.  Checked against the format
          * table when the hand-written switch was removed: one pair for the
          * vop1 wide forms and the mixed vop2 form (2 or 3 slots), two for
          * vop2_wide and vop2_wide_compare (4 slots), three for vop3_wide
          * (6 slots).  vop1_wide_dst is in the same format set but has one
          * source slot - its pair is the destination - so the division yields
          * zero pairs, which is what the switch did too. */
         const unsigned wide_pairs =
            info->has_wide_value ? instr->num_srcs / 2 : 0;
         for (unsigned pair = 0; pair < wide_pairs; ++pair) {
            const unsigned s = pair * 2;
            if (s + 1 >= instr->num_srcs)
               break;
            const struct lco_index a = instr->srcs[s];
            const struct lco_index b = instr->srcs[s + 1];
            if (a.kind != LCO_INDEX_TEMP || b.kind != LCO_INDEX_TEMP ||
                a.value >= temp_count || b.value >= temp_count ||
                a.reg_class != LCO_REG_VGPR || b.reg_class != LCO_REG_VGPR)
               continue;
            lco_ra_uf_union(parent, align, a.value, b.value, 2);
         }
         /* Descriptor windows are addressed by their base SGPR but the
          * hardware reads base+1..base+width-1; those tails are implicit temp
          * ids, not operands. */
         for (unsigned s = 0; descriptor_windows && s < instr->num_srcs; ++s) {
            const unsigned width = lco_descriptor_width(instr, s);
            const struct lco_index base_index = instr->srcs[s];
            if (width <= 1 || base_index.kind != LCO_INDEX_TEMP ||
                base_index.value >= temp_count ||
                base_index.value + width > temp_count)
               continue;
            bool valid = true;
            for (unsigned tail = 0; tail < width; ++tail)
               if (classes[base_index.value + tail] != LCO_REG_SGPR)
                  valid = false;
            for (unsigned tail = 1; valid && tail < width; ++tail)
               lco_ra_uf_union(parent, align, base_index.value,
                              base_index.value + tail, 1);
         }
      }
   }
   uint32_t *members = calloc(temp_count ? temp_count : 1, sizeof(*members));
   if (!members) {
      free(parent);
      free(align);
      free(base);
      return false;
   }
   for (uint32_t t = 0; t < temp_count; ++t)
      ++members[lco_ra_uf_find(parent, t)];
   size_t count = 0;
   for (uint32_t t = 0; t < ranges->temp_count; ++t) {
      if (classes[t] != LCO_REG_VGPR && classes[t] != LCO_REG_SGPR &&
          classes[t] != LCO_REG_LANE_MASK && classes[t] != LCO_REG_SCC)
         continue;
      for (uint32_t r = ranges->start[t];
           r < ranges->start[t] + ranges->count[t]; ++r) {
         const struct lco_live_range *range = &ranges->ranges[r];
         if ((!range->has_use && !dead_definitions) ||
             range->def_block == UINT32_MAX)
            continue;
         ++count;
      }
   }
   /* Fixed ABI operands are precolored one-instruction spans: the register is
    * occupied where the instruction reads or writes it, not for the whole
    * program. */
   size_t fixed_count = 0;
   bool has_conditions = false;
   for (uint32_t t = 0; t < ranges->temp_count; ++t)
      has_conditions |= classes[t] == LCO_REG_SCC;
   bool has_predicates = false;
   for (size_t b = 0; b < blocks; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         fixed_count += has_conditions && anonymous_condition_write(instr);
         has_predicates |= lco_instr_predicate_reads(instr) || lco_instr_predicate_writes(instr);
         for (unsigned d = 0; d < instr->num_defs + instr->num_srcs; ++d) {
            const struct lco_index index =
               d < instr->num_defs ? instr->defs[d]
                                   : instr->srcs[d - instr->num_defs];
            if (index.kind == LCO_INDEX_FIXED && index.reg_class < LCO_REG_CLASS_COUNT && index.reg_class != LCO_REG_SCC && !lco_fixed_predicate_bit(index))
               ++fixed_count;
         }
      }
   }
   uint8_t *occupied = NULL;
   if (has_predicates) {
      struct lco_cfg cfg = {0};
      occupied = malloc(base[blocks]);
      bool ok = occupied && lco_cfg_build(program, &cfg) && lco_predicate_occupancy(program, &cfg, occupied);
      lco_cfg_finish(&cfg);
      if (!ok) {
         free(occupied);
         free(parent);
         free(align);
         free(members);
         free(base);
         return false;
      }
      fixed_count += fixed_predicate_intervals(occupied, base[blocks], NULL);
   }
   if (!count && !fixed_count) {
      free(parent);
      free(align);
      free(members);
      free(base);
      return true;
   }

   struct lco_ra_interval *list =
      malloc((count + fixed_count) * sizeof(*list));
   if (!list) {
      free(occupied);
      free(parent);
      free(align);
      free(members);
      free(base);
      return false;
   }
   size_t w = occupied ? fixed_predicate_intervals(occupied, base[blocks], list) : 0;
   free(occupied);
   /* One bucket per union-find root.  The group walk below used to scan every
    * temporary for every root, which is O(temps^2) and dominated interval
    * construction once the file is wide (the 4191-instruction spill entry has
    * over a thousand).  The buckets are built once and freed after the two
    * walks that read them; nothing between the allocation and the frees can
    * return. */
   const uint32_t bucket_count = temp_count ? temp_count : 1;
   uint32_t *group_head = malloc(bucket_count * sizeof(*group_head));
   uint32_t *group_next = malloc(bucket_count * sizeof(*group_next));
   if (!group_head || !group_next) {
      free(group_head);
      free(group_next);
      free(list);
      free(parent);
      free(align);
      free(members);
      free(base);
      return false;
   }
   memset(group_head, 0xff, bucket_count * sizeof(*group_head));
   for (uint32_t m = 0; m < temp_count; ++m) {
      const uint32_t root = lco_ra_uf_find(parent, m);
      group_next[m] = group_head[root];
      group_head[root] = m;
   }
   /* One interval per tuple component, covering every member's ranges. */
   for (uint32_t t = 0; t < temp_count; ++t) {
      if (lco_ra_uf_find(parent, t) != t || members[t] <= 1)
         continue;
      enum lco_reg_class cls = LCO_REG_CLASS_COUNT;
      uint32_t start = UINT32_MAX, end = 0;
      bool any = false, class_conflict = false;
      for (uint32_t m = group_head[t]; m != UINT32_MAX; m = group_next[m]) {
         if (cls == LCO_REG_CLASS_COUNT)
            cls = (enum lco_reg_class)classes[m];
         else if (cls != (enum lco_reg_class)classes[m])
            class_conflict = true;
         for (uint32_t r = ranges->start[m];
              r < ranges->start[m] + ranges->count[m]; ++r) {
            const struct lco_live_range *range = &ranges->ranges[r];
            if ((!range->has_use && !dead_definitions) ||
                range->def_block == UINT32_MAX ||
                range->start_block >= blocks || range->end_block >= blocks)
               continue;
            const uint32_t s =
               (uint32_t)(base[range->start_block] + range->start_instr);
            uint32_t e = (uint32_t)(base[range->end_block] + range->end_instr);
            if (pin_end && pin_end[m] != UINT32_MAX && pin_end[m] < blocks) {
               const size_t pin_base = base[pin_end[m]];
               const size_t pin_count =
                  program->blocks[pin_end[m]]->instruction_count;
               const size_t pin_last =
                  pin_base + (pin_count ? pin_count - 1 : 0);
               if (pin_last > e)
                  e = (uint32_t)pin_last;
            }
            if (s < start)
               start = s;
            if (e > end)
               end = e;
            any = true;
         }
      }
      if (!any || class_conflict ||
          (cls != LCO_REG_VGPR && cls != LCO_REG_SGPR))
         continue;
      if (end < start)
         end = start;
      list[w++] = (struct lco_ra_interval){
         .id = t,
         .start = 2 * start,
         .end = 2 * end + 1,
         .reg_class = cls,
         .size = members[t],
         .alignment = align[t] ? align[t] : 1,
      };
   }
   free(group_head);
   free(group_next);
   for (uint32_t t = 0; t < ranges->temp_count; ++t) {
      if (classes[t] != LCO_REG_VGPR && classes[t] != LCO_REG_SGPR &&
          classes[t] != LCO_REG_LANE_MASK && classes[t] != LCO_REG_SCC)
         continue;
      if (members[lco_ra_uf_find(parent, t)] > 1)
         continue;
      for (uint32_t r = ranges->start[t];
           r < ranges->start[t] + ranges->count[t]; ++r) {
         const struct lco_live_range *range = &ranges->ranges[r];
         if ((!range->has_use && !dead_definitions) ||
             range->def_block == UINT32_MAX ||
             range->start_block >= blocks || range->end_block >= blocks)
            continue;
         const size_t start = base[range->start_block] + range->start_instr;
         size_t end = base[range->end_block] + range->end_instr;
         /* A loop-carried value must survive to the end of the outermost loop
          * the allocator would pin it to; the per-definition range alone ends
          * at the last textual use and would release the slot before the back
          * edge. */
         if (pin_end && pin_end[t] != UINT32_MAX && pin_end[t] < blocks) {
            const size_t pin_base = base[pin_end[t]];
            const size_t pin_count =
               program->blocks[pin_end[t]]->instruction_count;
            const size_t pin_last = pin_base + (pin_count ? pin_count - 1 : 0);
            if (pin_last > end)
               end = pin_last;
         }
         if (end < start)
            end = start;
         list[w++] = (struct lco_ra_interval){
            .id = t,
            .start = 2 * start,
            .end = 2 * end + 1,
            .reg_class = (enum lco_reg_class)classes[t],
            .size = 1,
            .alignment = 1,
         };
      }
   }
   for (size_t b = 0; b < blocks; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (has_conditions && anonymous_condition_write(instr)) {
            const uint32_t phase = 2 * (base[b] + i) + 1;
            list[w++] = (struct lco_ra_interval){
               .id = UINT32_MAX, .start = phase, .end = phase, .reg_class = LCO_REG_SCC,
               .size = 1, .alignment = 1, .fixed = true, .fixed_reg = LCO_SCC_REGISTER,
            };
         }
         for (unsigned d = 0; d < instr->num_defs + instr->num_srcs; ++d) {
            const struct lco_index index =
               d < instr->num_defs ? instr->defs[d]
                                   : instr->srcs[d - instr->num_defs];
            if (index.kind != LCO_INDEX_FIXED || index.reg_class >= LCO_REG_CLASS_COUNT || index.reg_class == LCO_REG_SCC || lco_fixed_predicate_bit(index))
               continue;
            const uint32_t pos = (uint32_t)(base[b] + i);
            list[w++] = (struct lco_ra_interval){
               .id = UINT32_MAX,
               .start = 2 * pos,
               .end = 2 * pos + 1,
               .reg_class = (enum lco_reg_class)index.reg_class,
               .size = 1,
               .alignment = 1,
               .fixed = true,
               .fixed_reg = index.value,
            };
         }
      }
   }
   qsort(list, w, sizeof(*list), lco_ra_range_interval_cmp);
   *out = list;
   *out_count = w;
   free(parent);
   free(align);
   free(members);
   free(base);
   return true;
}
