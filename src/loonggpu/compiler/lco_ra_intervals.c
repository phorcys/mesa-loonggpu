/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_ra_intervals.h"

#include <stdlib.h>
#include <string.h>

#include "lco_liveness.h"
#include "lco_ra_internal.h"

#include "lco_alloc_override.h"

struct lco_ra_order {
   uint32_t start;
   uint32_t end;
   uint32_t index;
};

struct lco_ra_active {
   uint32_t reg;
   uint32_t size;
   uint32_t end;
   uint32_t index;
   enum lco_reg_class reg_class;
};

struct lco_ra_fixed_span {
   uint32_t start;
   uint32_t end;
   uint32_t reg;
   uint32_t size;
   enum lco_reg_class reg_class;
};

static bool
lco_ra_fixed_conflict(const struct lco_ra_fixed_span *spans, size_t count,
                      enum lco_reg_class reg_class, uint32_t reg,
                      uint32_t size, uint32_t start, uint32_t end)
{
   for (size_t i = 0; i < count; ++i) {
      const struct lco_ra_fixed_span *span = &spans[i];
      if (span->reg_class != reg_class || start > span->end ||
          end < span->start)
         continue;
      if (reg + size <= span->reg || span->reg + span->size <= reg)
         continue;
      return true;
   }
   return false;
}

static int
lco_ra_order_cmp(const void *a, const void *b)
{
   const struct lco_ra_order *x = a;
   const struct lco_ra_order *y = b;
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
   struct lco_ra_active *active = calloc(count, sizeof(*active));
   struct lco_ra_fixed_span *fixed = NULL;
   bool *used[LCO_REG_CLASS_COUNT] = {0};
   if (!order || !active) {
      free(order);
      free(active);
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
      } else if (!lco_ra_pool_valid(&pools[interval->reg_class])) {
         ok = false;
         lco_ra_failure_set(failure, false, false, (uint32_t)i,
                            interval->size, interval->alignment, 0, 0);
      } else if (interval->fixed &&
                 (interval->fixed_reg < pools[interval->reg_class].base ||
                  interval->fixed_reg + interval->size >
                     pools[interval->reg_class].limit)) {
         ok = false;
         lco_ra_failure_set(failure, false, false, (uint32_t)i,
                            interval->size, interval->alignment, 0, 0);
      }
      if (!ok)
         goto done;
      order[i] = (struct lco_ra_order){
         .start = interval->start,
         .end = interval->end,
         .index = (uint32_t)i,
      };
   }
   qsort(order, count, sizeof(*order), lco_ra_order_cmp);

   fixed = calloc(count, sizeof(*fixed));
   if (!fixed) {
      ok = false;
      lco_ra_failure_set(failure, false, true, 0, 0, 0, 0, 0);
      goto done;
   }
   size_t fixed_count = 0;
   for (size_t i = 0; i < count; ++i) {
      const struct lco_ra_interval *interval = &intervals[i];
      if (!interval->fixed)
         continue;
      fixed[fixed_count++] = (struct lco_ra_fixed_span){
         .start = interval->start,
         .end = interval->end,
         .reg = interval->fixed_reg,
         .size = interval->size,
         .reg_class = interval->reg_class,
      };
      out[i].assigned = true;
      out[i].reg = interval->fixed_reg;
   }

   /* One used map per class that appears in the input. */
   for (size_t c = 0; c < LCO_REG_CLASS_COUNT; ++c) {
      const uint32_t capacity = pools[c].limit - pools[c].base;
      if (!capacity)
         continue;
      used[c] = calloc(capacity, sizeof(*used[c]));
      if (!used[c]) {
         ok = false;
         lco_ra_failure_set(failure, false, true, 0, 0, 0, 0, 0);
         goto done;
      }
      if (pools[c].reserved) {
         for (uint32_t offset = 0; offset < capacity; ++offset)
            if (pools[c].reserved[offset])
               used[c][offset] = true;
      }
   }

   size_t active_count = 0;
   for (size_t o = 0; o < count; ++o) {
      const struct lco_ra_interval *interval = &intervals[order[o].index];
      const struct lco_ra_pool *pool = &pools[interval->reg_class];
      const uint32_t capacity = pool->limit - pool->base;
      bool *map = used[interval->reg_class];
      if (interval->fixed)
         continue;

      /* Expire everything whose last use is strictly before this start. */
      size_t keep = 0;
      for (size_t a = 0; a < active_count; ++a) {
         if (active[a].end < interval->start) {
            const struct lco_ra_pool *expired_pool =
               &pools[active[a].reg_class];
            for (uint32_t s = 0; s < active[a].size; ++s) {
               const uint32_t offset = active[a].reg + s - expired_pool->base;
               if (!expired_pool->reserved || !expired_pool->reserved[offset])
                  used[active[a].reg_class][offset] = false;
            }
            continue;
         }
         active[keep++] = active[a];
      }
      active_count = keep;

      if (interval->size > capacity) {
         lco_ra_failure_set(failure, true, false, order[o].index,
                            interval->size, interval->alignment, 0, 0);
         ok = false;
         goto done;
      }

      bool placed = false;
      uint32_t reg = pool->base;
      /* The hint is tried once, before first-fit: a preferred register that is
       * already taken (or cannot hold the run) must not turn into a failure, it
       * only loses its preference. */
      if (interval->has_prefer_interval &&
          interval->prefer_interval < count &&
          out[interval->prefer_interval].assigned) {
         const uint32_t candidate = out[interval->prefer_interval].reg;
         if (candidate >= pool->base &&
             candidate + interval->size <= pool->limit &&
             candidate % interval->alignment == 0) {
            bool free_run = true;
            for (uint32_t s = 0; s < interval->size; ++s) {
               if (map[candidate + s - pool->base]) {
                  free_run = false;
                  break;
               }
            }
            if (free_run &&
                !lco_ra_fixed_conflict(fixed, fixed_count, interval->reg_class,
                                       candidate, interval->size,
                                       interval->start, interval->end)) {
               reg = candidate;
               placed = true;
            }
         }
      }
      if (!placed && interval->has_prefer && interval->prefer_reg >= pool->base &&
          interval->prefer_reg + interval->size <= pool->limit &&
          interval->prefer_reg % interval->alignment == 0) {
         const uint32_t candidate = interval->prefer_reg;
         bool free_run = true;
         for (uint32_t s = 0; s < interval->size; ++s) {
            if (map[candidate + s - pool->base]) {
               free_run = false;
               break;
            }
         }
         if (free_run &&
             !lco_ra_fixed_conflict(fixed, fixed_count, interval->reg_class,
                                    candidate, interval->size, interval->start,
                                    interval->end)) {
            reg = candidate;
            placed = true;
         }
      }
      for (; !placed && reg + interval->size <= pool->limit; ++reg) {
         if (reg % interval->alignment)
            continue;
         bool free_run = true;
         for (uint32_t s = 0; s < interval->size; ++s) {
            if (map[reg + s - pool->base]) {
               free_run = false;
               break;
            }
         }
         if (free_run &&
             !lco_ra_fixed_conflict(fixed, fixed_count, interval->reg_class,
                                    reg, interval->size, interval->start,
                                    interval->end)) {
            placed = true;
            break;
         }
      }
      if (!placed) {
         /* Fixed operands are real occupants at this point; include them in
          * the free-run diagnostic even though they are not on the active
          * list (their register is free again after their short span). */
         for (size_t f = 0; f < fixed_count; ++f) {
            if (fixed[f].reg_class != interval->reg_class ||
                interval->start > fixed[f].end ||
                interval->end < fixed[f].start)
               continue;
            for (uint32_t s = 0; s < fixed[f].size; ++s)
               map[fixed[f].reg + s - pool->base] = true;
         }
         uint32_t available = 0;
         const uint32_t largest = lco_ra_largest_aligned_run(
            map, pool->base, capacity, interval->alignment, &available);
         lco_ra_failure_set(failure, true, false, order[o].index,
                            interval->size, interval->alignment, available,
                            largest);
         ok = false;
         goto done;
      }

      for (uint32_t s = 0; s < interval->size; ++s)
         map[reg + s - pool->base] = true;
      out[order[o].index].assigned = true;
      out[order[o].index].reg = reg;
      active[active_count++] = (struct lco_ra_active){
         .reg = reg,
         .size = interval->size,
         .end = interval->end,
         .index = order[o].index,
         .reg_class = interval->reg_class,
      };
   }

done:
   for (size_t c = 0; c < LCO_REG_CLASS_COUNT; ++c)
      free(used[c]);
   free(order);
   free(active);
   free(fixed);
   if (!ok)
      memset(out, 0, count * sizeof(*out));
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

   /* Keep a memory operation's destination busy until its wait.
    *
    * Two memory operations that write one register cannot both be in flight:
    * each writes its result there when it completes, and the hardware completes
    * them in no order, so lco_insert_alias_drains() puts a drain between them
    * after allocation.  Reusing a load's destination for the next load is
    * therefore not free even when the first value is dead: it costs a check.
    *
    * The deadline is the next CHECK in the block; a check drains everything, so
    * the destination is free again after it.  A block with no check has nothing
    * to wait for and nothing to extend. */
   {
      uint32_t *keep_until = calloc(temp_count ? temp_count : 1,
                                    sizeof(*keep_until));
      if (!keep_until) {
         free(start);
         free(end);
         free(size);
         free(alignment);
         free(cls);
         free(per_def);
         return false;
      }
      uint32_t ordinal = 0;
      for (size_t b = 0; b < program->block_count; ++b) {
         const struct lco_block *block = program->blocks[b];
         const uint32_t block_end =
            ordinal + (uint32_t)block->instruction_count;
         uint32_t deadline = block_end; /* block_end means "no check here" */
         for (size_t i = block->instruction_count; i-- > 0;) {
            const struct lco_instr *instr = block->instructions[i];
            if (instr->opcode == LCO_OPCODE_CHECK) {
               deadline = ordinal + (uint32_t)i;
               continue;
            }
            const struct lco_opcode_info *info =
               &lco_opcode_infos[instr->opcode];
            if (info->wait_class == LCO_WAIT_NONE || !instr->num_defs ||
                deadline == block_end)
               continue;
            for (unsigned d = 0; d < instr->num_defs; ++d) {
               const struct lco_index def = instr->defs[d];
               if (def.kind != LCO_INDEX_TEMP || def.value >= temp_count)
                  continue;
               if (keep_until[def.value] < deadline)
                  keep_until[def.value] = deadline;
            }
         }
         ordinal = block_end;
      }
      for (uint32_t t = 0; t < temp_count; ++t)
         if (keep_until[t] > end[t])
            end[t] = keep_until[t];
      free(keep_until);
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
   struct lco_ra_interval *merged =
      calloc(temp_intervals + fixed_count, sizeof(*merged));
   if (!merged && temp_intervals + fixed_count) {
      free(start);
      free(end);
      free(size);
      free(alignment);
      free(cls);
      free(per_def);
      return false;
   }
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
   }
   for (size_t i = 0; i < per_def_count; ++i)
      if (per_def[i].fixed || per_def[i].id == UINT32_MAX)
         merged[w++] = per_def[i];
   qsort(merged, w, sizeof(*merged), lco_ra_range_interval_cmp);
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
   for (size_t b = 0; b < blocks; ++b)
      base[b + 1] = base[b] + program->blocks[b]->instruction_count;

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
                              info->def_group_alignment ?
                                 info->def_group_alignment : 1);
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
                              info->src_group_alignment ?
                                 info->src_group_alignment : 1);
         }
         /* The wide formats read a 64-bit source as an aligned VGPR pair,
          * but the opcode declares no src_group_size: the two halves are
          * ordinary source slots.  Union them so the interval view gives the
          * pair one consecutive, 2-aligned run. */
         unsigned wide_pairs = 0;
         switch (info->format) {
         case LCO_FORMAT_VOP1_WIDE:
         case LCO_FORMAT_VOP1_WIDE_SRC:
         case LCO_FORMAT_VOP2_WIDE_MIXED:
            wide_pairs = 1;
            break;
         case LCO_FORMAT_VOP2_WIDE:
         case LCO_FORMAT_VOP2_WIDE_COMPARE:
            wide_pairs = 2;
            break;
         case LCO_FORMAT_VOP3_WIDE:
            wide_pairs = 3;
            break;
         default:
            break;
         }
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
          classes[t] != LCO_REG_LANE_MASK)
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
   for (size_t b = 0; b < blocks; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs + instr->num_srcs; ++d) {
            const struct lco_index index =
               d < instr->num_defs ? instr->defs[d]
                                   : instr->srcs[d - instr->num_defs];
            if (index.kind == LCO_INDEX_FIXED &&
                (index.reg_class == LCO_REG_VGPR ||
                 index.reg_class == LCO_REG_SGPR))
               ++fixed_count;
         }
      }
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
      free(parent);
      free(align);
      free(members);
      free(base);
      return false;
   }
   size_t w = 0;
   /* One interval per tuple component, covering every member's ranges. */
   for (uint32_t t = 0; t < temp_count; ++t) {
      if (lco_ra_uf_find(parent, t) != t || members[t] <= 1)
         continue;
      enum lco_reg_class cls = LCO_REG_CLASS_COUNT;
      uint32_t start = UINT32_MAX, end = 0;
      bool any = false, class_conflict = false;
      for (uint32_t m = 0; m < temp_count; ++m) {
         if (lco_ra_uf_find(parent, m) != t)
            continue;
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
         .start = start,
         .end = end,
         .reg_class = cls,
         .size = members[t],
         .alignment = align[t] ? align[t] : 1,
      };
   }
   for (uint32_t t = 0; t < ranges->temp_count; ++t) {
      if (classes[t] != LCO_REG_VGPR && classes[t] != LCO_REG_SGPR &&
          classes[t] != LCO_REG_LANE_MASK)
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
            .start = (uint32_t)start,
            .end = (uint32_t)end,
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
         for (unsigned d = 0; d < instr->num_defs + instr->num_srcs; ++d) {
            const struct lco_index index =
               d < instr->num_defs ? instr->defs[d]
                                   : instr->srcs[d - instr->num_defs];
            if (index.kind != LCO_INDEX_FIXED ||
                (index.reg_class != LCO_REG_VGPR &&
                 index.reg_class != LCO_REG_SGPR))
               continue;
            const uint32_t pos = (uint32_t)(base[b] + i);
            list[w++] = (struct lco_ra_interval){
               .id = UINT32_MAX,
               .start = pos,
               .end = pos,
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
