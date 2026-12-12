/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_RA_INTERVALS_H
#define LCO_RA_INTERVALS_H

#include "lco_ir.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Linear-scan allocation over per-definition live intervals.
 *
 * A slot allocator that frees a register when its remaining-use count reaches
 * zero cannot answer "how many values are alive at this instruction", so the
 * scan works from intervals instead.  This module is independent of the IR so
 * the policy (active list, free runs, tuples, alignment, structured failure)
 * can be exercised on its own.
 *
 * Positions are inclusive instruction phases (read at 2*i, write at 2*i+1).  Two intervals whose ranges
 * overlap must not share a register; intervals that merely touch (one ends at
 * p, the next starts at p + 1) may reuse it.  A tuple is one interval with
 * size > 1: the whole group is allocated as one aligned run. */

struct lco_ra_segment {
   size_t first, last;
};

struct lco_ra_interval {
   uint32_t id;
   uint32_t start;
   uint32_t end;
   /* Optional ordered live segments, clipped to [start, end] by copy ties. */
   const struct lco_ra_segment *segments;
   size_t segment_count;
   enum lco_reg_class reg_class;
   /* A logical lane bitmap can occupy an SGPR or a PJ2-addressable slot. */
   bool predicate_resident;
   bool can_use_predicate; /* An ordinary bitmap may also occupy an unused PJ2 slot. */
   /* Forbidden words among the first 32 slots relative to the pool base. */
   uint32_t excluded_slots;
   /* Number of consecutive physical registers the value occupies. */
   uint32_t size;
   /* Physical-register alignment: reg % alignment == 0.  Must be a power of
    * two; zero is invalid. */
   uint32_t alignment;
   /* Precolored interval (a fixed ABI operand): it occupies p fixed_reg for
    * [start, end] and the allocator assigns it that register verbatim.  A
    * normal interval may still reuse the register outside that span. */
   bool fixed;
   uint32_t fixed_reg;
   /* A hint, never a requirement: try this physical register first and fall
    * back to the ordinary first-fit scan when it is occupied, misaligned or
    * pinned.  This is how a two-address tie keeps both values in one register;
    * without it the allocator is free to pick two and the compiler pays a copy.
    * Zero means "no preference", so a zero-initialised interval is
    * unaffected. */
   bool has_prefer;
   uint32_t prefer_reg;
   /* The same hint expressed relative to another interval: "prefer whatever
    * interval N got".  Used by a two-address tie, where the register is only
    * known once the tied operand's own interval has been placed - which the
    * scan guarantees, because that interval ends before this one starts. */
   bool has_prefer_interval;
   uint32_t prefer_interval;
   int32_t prefer_offset; /* Source word offset minus destination word offset. */
   /* Dying source intervals of a parallel copy, linked by one-based index.
    * Each source ends at exactly one transfer. */
   uint32_t copy_sources, next_copy_source;
   int32_t copy_offset;
   bool sampler_input;
};

static inline enum lco_reg_class
lco_ra_interval_file(const struct lco_ra_interval *interval)
{
   if (interval->reg_class == LCO_REG_LANE_MASK && !interval->predicate_resident)
      return LCO_REG_SGPR;
   return interval->reg_class;
}

static inline enum lco_reg_class
lco_ra_assigned_file(const struct lco_ra_interval *r, uint32_t reg)
{
   if (r->can_use_predicate && reg >= LCO_PREDICATE_BASE && reg < LCO_PREDICATE_END)
      return LCO_REG_LANE_MASK;
   return lco_ra_interval_file(r);
}

/* One register file.  p reserved is optional and indexed from p base: a
 * set entry is permanently unavailable (fixed ABI slots, group-id window). */
struct lco_ra_pool {
   uint32_t base;
   uint32_t limit; /* exclusive physical register number */
   const bool *reserved;
};

void lco_ra_init_interval_pools(const struct lco_program *program,
                                const bool *reserved_sgpr, const bool *reserved_vgpr,
                                struct lco_ra_pool pools[LCO_REG_CLASS_COUNT]);

struct lco_ra_interval_assignment {
   bool conflicts; /* On exhaustion, this virtual home interfered with the refused request. */
   bool assigned;
   uint32_t split_group; /* Disjoint gate conflict set, keyed by request index + 1. */
   uint32_t reg;
};

/* Structured reason a set of intervals does not fit.  p valid is false only
 * when the allocator itself could not run (out of memory / invalid input);
 * p available and p largest_run describe the pool at p interval. */
struct lco_ra_interval_failure {
   bool valid;
   bool out_of_memory;
   bool invalid_home;
   uint32_t interval;
   uint32_t required;
   uint32_t alignment;
   uint32_t available;
   uint32_t largest_run;
   uint32_t live_words; /* active virtual intervals in the failing file */
};

/* True when a failed request is a layout problem rather than a capacity one:
 * the file has at least as many free slots as the request needs, but not in one
 * aligned run.  Nothing can be spilled to fix it, so a caller that reacts to a
 * failure has to react differently - the placement policy is what has to
 * change. */
static inline bool
lco_ra_failure_is_fragmented(const struct lco_ra_interval_failure *failure)
{
   return failure && failure->valid && !failure->out_of_memory &&
          failure->largest_run < failure->required &&
          failure->available >= failure->required;
}

/* Allocate every interval, or none of them.  p pools is indexed by
 * enum lco_reg_class; a class with limit == base is unavailable.  Returns
 * false and fills p failure on failure; on exhaustion only the conflict bits in out are meaningful. */
bool lco_ra_allocate_intervals(const struct lco_ra_interval *intervals,
                               size_t count,
                               const struct lco_ra_pool *pools,
                               struct lco_ra_interval_assignment *out,
                               struct lco_ra_interval_failure *failure);

/* Replay assigned physical words independently of placement order. The first
 * optional_count split candidates may have their required reads filled instead. */
bool lco_ra_verify_interval_homes(const struct lco_ra_interval *ranges, size_t count,
                                  size_t optional_count, const struct lco_ra_pool *pools,
                                  const struct lco_ra_interval_assignment *homes,
                                  struct lco_ra_interval_failure *failure);

struct lco_live_ranges;

bool lco_ra_intervals_from_ranges(const struct lco_program *program,
                                  const uint8_t *classes,
                                  const struct lco_live_ranges *ranges,
                                  const uint32_t *pin_end,
                                  struct lco_ra_interval **out,
                                  size_t *out_count);

/* Same view, with the descriptor-window union and the dead-definition ranges
 * switchable.  The window union treats the words a descriptor base reads as the
 * implicit temporary ids base+1..base+width-1, which only holds when a tuple's
 * words are consecutive temporaries; a tuple built from interleaved temporaries
 * needs the group model instead.  The convex allocator has its own group model
 * and passes false. */
bool lco_ra_intervals_from_ranges_ex(const struct lco_program *program,
                                     const uint8_t *classes,
                                     const struct lco_live_ranges *ranges,
                                     const uint32_t *pin_end,
                                     bool descriptor_windows,
                                     bool dead_definitions,
                                     struct lco_ra_interval **out,
                                     size_t *out_count);

/* Membership of one temporary in a convex tuple group (a definition or source
 * group whose members must land in consecutive, aligned registers).  The
 * allocator builds this from the opcode table; the interval view folds each
 * group into the leader's interval so the scan never splits a pair. */
struct lco_ra_group_member {
   uint32_t root;      /* leader temporary; equal to the index when not grouped */
   uint32_t offset;    /* position inside the group's register run */
   uint32_t size;      /* group width in registers (1 when not grouped) */
   uint32_t alignment; /* group alignment (1 when not grouped) */
};

bool lco_ra_build_groups(const struct lco_program *program, const uint8_t *classes,
                    uint32_t *parent, uint32_t *offset,
                    struct lco_ra_group_member *groups, char *error,
                    size_t error_size);

/* Same view, but every non-fixed temporary is one convex interval spanning all
 * of its definitions - the shape a one-register-per-temporary linear scan
 * consumes.  The per-definition entry above remains the bridge for the existing
 * allocator.
 *
 * p groups, when non-NULL, has one entry per temporary and folds grouped
 * temporaries into their leader: the leader's interval covers the union of the
 * members' spans and reserves the whole run.  Parallel-copy groups only appear
 * here; the linear path materializes those copies itself, so its bridge skips
 * them. */
bool lco_ra_intervals_from_ranges_convex(const struct lco_program *program,
                                         const uint8_t *classes,
                                         const struct lco_live_ranges *ranges,
                                         const uint32_t *pin_end,
                                         const struct lco_ra_group_member *groups,
                                         struct lco_ra_interval **out,
                                         size_t *out_count);

#endif
