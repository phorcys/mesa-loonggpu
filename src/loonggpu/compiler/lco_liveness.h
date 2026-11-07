/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_LIVENESS_H
#define LCO_LIVENESS_H

#include "lco_resource_ssa.h"
#include "lco_ir.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* CFG liveness for LCO IR.
 *
 * The single CFG-accurate answer to "which values are live where": use/def per
 * block and a backward dataflow fixed point producing live-in and live-out
 * sets, shared by every pass that needs them.
 *
 * The IR is not pure SSA: a temporary may be defined in several blocks (a phi
 * lowered to per-predecessor copies) or read before its in-block definition on
 * a loop-carried path.  A gated vector write can only kill the incoming value
 * when there is no previous definition on any path into the block. */
struct lco_liveness {
   struct lco_resource_live *resources;
   size_t block_count;
   uint32_t temp_count;
   size_t words;
   /* live_in[b] / live_out[b] are temp_count-bit sets, stride words. */
   uint64_t *live_in;
   uint64_t *live_out;
   /* Up-exposed uses (gen) and definitions that kill the incoming value
    * (kill = def & ~gen) per block.  These are the two sets the backward
    * equation is made of: live_in = gen | (live_out & ~kill).  Exposing them
    * lets the spill/RA work ask "does this block kill the value" without
    * re-walking the instructions. */
   uint64_t *gen;
   uint64_t *kill;
   /* Register class of each temporary (LCO_REG_CLASS_COUNT when the temporary
    * never appears in the program).  Fixed and constant operands do not
    * participate in liveness. */
   uint8_t *temp_class;
   /* False when the CFG could not decode every edge.  The sets are then only
    * an approximation and must not be used for correctness decisions. */
   bool resolvable;
};

void lco_solve_live_sets(const struct lco_cfg *cfg, size_t words, const uint64_t *gen,
                         const uint64_t *kill, const uint64_t *edge_uses,
                         uint64_t *in, uint64_t *out);
bool lco_liveness_build(const struct lco_program *program,
                        struct lco_liveness *liveness);
/* Borrow the decoded edges of the same IR snapshot for the entire solve. */
bool lco_liveness_build_with_cfg(const struct lco_program *program, const struct lco_cfg *cfg,
                                 struct lco_liveness *liveness);
void lco_liveness_finish(struct lco_liveness *liveness);

bool lco_liveness_live_in(const struct lco_liveness *liveness, size_t block,
                          uint32_t temp);
bool lco_liveness_live_out(const struct lco_liveness *liveness, size_t block,
                           uint32_t temp);
/* True when the block reads the temporary before defining it (gen) or defines
 * it before any read (kill).  A value can be both live-in and killed in
 * different bytes: the two queries answer separate questions. */
bool lco_liveness_gen(const struct lco_liveness *liveness, size_t block,
                      uint32_t temp);
bool lco_liveness_kill(const struct lco_liveness *liveness, size_t block,
                       uint32_t temp);

/* First definition of each temporary: the defining instruction (\p def_instr
 * may be NULL) and its block (\p def_block may be NULL, and receives
 * UINT32_MAX when the temporary is never defined).  This is the definition side
 * of the liveness view: the allocator's pin pass and the loop-constant
 * rematerializer both need exactly it, and answering it once keeps them from
 * disagreeing about which definition is "the" one.  The caller owns the arrays
 * (temp_count entries each).
 *
 * \p multi_block_def, when non-NULL, also reports whether the temporary is
 * defined in more than one block (the loop-load hoist needs it: a value
 * defined in several blocks is not loop-invariant).  It requires \p def_block
 * to be non-NULL. */
bool lco_first_defs(const struct lco_program *program,
                    const struct lco_instr **def_instr, uint32_t *def_block,
                    bool *multi_block_def);

/* Per-temporary definition/use summary: the live-interval data register
 * allocation needs to reason about a value's extent, built in one program scan.
 *
 *   reg_class        LCO_REG_CLASS_COUNT when the temporary is never referenced
 *   def_block        first defining block, UINT32_MAX when never defined
 *   def_instr        index of that definition in its block, UINT32_MAX if none
 *   multi_block_def  defined in more than one block
 *   use_count        number of source references (saturates at UINT32_MAX)
 *   last_use_block   block of the last source reference, UINT32_MAX if none
 *   last_use_instr   index of that reference, or instruction_count for an edge use
 *
 * The definition side follows the same rule as lco_first_defs(), so a consumer
 * may take either. */
struct lco_live_intervals {
   bool has_phis;
   uint32_t temp_count;
   uint8_t *reg_class;
   uint32_t *def_block;
   uint32_t *def_instr;
   bool *multi_block_def;
   uint32_t *use_count;
   uint32_t *last_use_block;
   uint32_t *last_use_instr;
};

bool lco_live_intervals_build(const struct lco_program *program,
                              struct lco_live_intervals *intervals);
void lco_live_intervals_finish(struct lco_live_intervals *intervals);

/* The allocator must retain a value across @block when it is live out there
 * but its last textual use is in an earlier block.  Shared with spill
 * prediction so the two agree on these layout-order pins. */
bool lco_live_out_requires_pin(const struct lco_liveness *liveness,
                               const struct lco_live_intervals *intervals,
                               size_t block, uint32_t temp);

/* Per-definition live ranges.
 *
 * lco_live_intervals above is the convex hull: one [first def, last use] per
 * temporary, which is wrong once a value is defined more than once (the two
 * definitions get one interval that starts at the first and ends at the last,
 * so the second definition appears live before it exists).  This service
 * keeps one range per definition and assigns each reachable use to the
 * definition that reaches it before another definition of the same temporary:
 * a forward walk from the definition over the CFG that stops at a
 * redefinition.  A use reached through the back edge (a block at or before the
 * definition, or an earlier instruction in the same block) sets `wraps` and
 * makes `start_block` the earlier block, so a consumer cannot miss the loop
 * body by looking only at `[def_block, last_use_block]`.
 *
 * The range is deliberately a block/instruction span, not a list of use
 * sites: linear scan and the pin pass need a start/end, and a full site list
 * would duplicate the instruction stream.  `use_count` counts reached sites
 * for diagnostics.  The service is exact for acyclic code and conservative
 * around a loop (the walk visits each block once); it is not a replacement for
 * SSA phi webs. */
struct lco_live_range {
   uint32_t def_block;
   uint32_t def_instr;
   /* Register class of the definition.  The pressure model and the IR spill
    * only consider VGPRs: that is the file the spill relieves, and counting a
    * shader's scalars against the vector file misreported the pressure. */
   uint8_t reg_class;
   uint32_t start_block;
   uint32_t start_instr;
   uint32_t last_use_block;
   uint32_t last_use_instr;
   /* Last point in layout order that must hold this definition, including
    * blocks that carry it to a successor without reading it.  For a latch
    * definition read in the header, the span covers the back edge even
    * though the textual last use is earlier. */
   uint32_t end_block;
   uint32_t end_instr;
   uint32_t use_count;
   bool has_use;
   /* A reached use precedes the definition in program order (a back edge or a
    * read-before-write in the defining block). */
   bool wraps;
};

/* A loop-carried value whose reads all sit before its own definition inside the
 * defining block.
 *
 * Parking one is sound for the same reason the register was: the read sees what
 * the last execution of the store left behind, which is the previous
 * iteration's value - exactly what the register held.  What made the spill
 * refuse these was the *rewrite*, not the semantics: it reloaded the defining
 * block from def + 1 onwards, so the earlier reads kept naming a temporary
 * nothing defines any more.  The spill now reloads those blocks from the top and
 * lets the slot table keep another value out of the slot while the wrapped read
 * is reachable from its store.  A wrap into an *earlier block* is a different
 * shape (the read may sit on a path the store never ran on) and stays refused. */
static inline bool
lco_live_range_wraps_in_def_block(const struct lco_live_range *range)
{
   return range->wraps && range->start_block == range->def_block;
}

struct lco_live_ranges {
   uint32_t temp_count;
   /* Definition ranges of temporary t are
    * ranges[start[t] .. start[t]+count[t]).  `start` has temp_count + 1
    * entries. */
   uint32_t *start;
   uint32_t *count;
   struct lco_live_range *ranges;
   /* Peak demand of the vector file per block: how many VGPR definitions
    * are live somewhere in the block, from the same ranges the spill plan
    * reads.  A pass that is about to add a live range (value numbering
    * folding a distant expression) asks this instead of guessing.  It
    * counts a range for every block its span covers, which is an upper bound
    * inside a block and exact across blocks. */
   uint32_t *block_demand;
   uint32_t block_count;
   bool resolvable;
};

/* Build the per-definition ranges.
 *
 * The build needs two things that other consumers build anyway: the CFG and the
 * bitset liveness solution.  Passing them in makes the ranges a *query* on those
 * two rather than a fourth place that rebuilds them: lco_live_ranges_build()
 * builds both and is the convenience entry point, this one takes the caller's.
 * A NULL argument means "build it for me"; whatever this function builds is
 * released before it returns, so the caller's objects are never touched.
 *
 * This is the call an allocator should make once per compile: RA used to build
 * the ranges twice (the pre-assign step and the LCO_RA_VERIFY replay) and the
 * liveness solution a third time, each build repeating the CFG decode
 * (RA-011). */
/* Build the live ranges from inputs the caller already has.  The cfg and the
 * liveness solution are used as given - they are NOT re-derived, so a caller
 * that passes a solution describing an older program gets ranges for that
 * older program.  That is why the range construction cannot lean on them for
 * anything it would otherwise have to prove itself: an experiment that
 * pruned its per-definition walk with live_out() lost uses whenever the
 * caller-supplied solution was stale (caught by LCO_DUMP_INTERVALS, WP-19
 * S8).  The liveness is an input here, not a guarantee. */
/* One endpoint per temporary, released with lco_free. UINT32_MAX means unpinned. */
uint32_t *lco_live_range_pin_ends(const struct lco_program *program, const struct lco_live_ranges *ranges);
bool lco_live_ranges_build_with(const struct lco_program *program,
                                struct lco_live_ranges *ranges,
                                const struct lco_cfg *cfg,
                                const struct lco_liveness *live);
bool lco_live_ranges_build(const struct lco_program *program,
                           struct lco_live_ranges *ranges);
/* The first point where more definitions are live than `limit`.  False
 * when the program never exceeds it. */
bool lco_ir_spill_first_over(const struct lco_program *program,
                             const struct lco_live_ranges *ranges,
                             unsigned limit, uint32_t *at_block,
                             uint32_t *at_instr);
/* The point of maximum simultaneous definitions (the spill has to free
 * this many minus the file).  Returns false for an empty program. */
bool lco_ir_spill_pressure(const struct lco_program *program,
                           const struct lco_live_ranges *ranges,
                           unsigned *max_live, uint32_t *at_block,
                           uint32_t *at_instr);
/* Why the caller's dockable set refused a value.  The set is the pass's
 * legality proof - a value it marks is one whose store and reloads are sound -
 * and the reason a value is missing answers "is the remaining pressure a
 * property of the program or a gap in the proof".  matmul_q8_0_q8_1_s is the
 * case that made the difference worth printing: 175 values held at the refused
 * instruction and 8 of them parkable, which is a proof gap, not a shader that
 * cannot be spilled. */
enum lco_spill_dock_reason {
   /* Parkable.  Every other code means "not parkable" and says why. */
   LCO_SPILL_DOCK_OK = 0,
   /* Several definitions and no must-defined proof: some read can run on a path
    * where none of them executed. */
   LCO_SPILL_DOCK_MULTI_NOT_MUST_DEFINED,
   /* Several definitions and no read at all: nothing to reload. */
   LCO_SPILL_DOCK_MULTI_NO_USE,
   /* Several definitions of fewer than two instructions. */
   LCO_SPILL_DOCK_MULTI_FEW_DEFS,
   /* A multi-definition query that could not be answered (no CFG). */
   LCO_SPILL_DOCK_MULTI_OTHER,
   /* A reader the definition does not dominate. */
   LCO_SPILL_DOCK_NOT_DOMINATED,
   /* A loop-carried value whose block can be entered without the definition. */
   LCO_SPILL_DOCK_WRAP_ENTRY,
   /* A memory definition with no wait before its first read. */
   /* A lane mask used as the execution domain of an instruction that cannot
    * rebuild it. */
   LCO_SPILL_DOCK_LANE_DOMAIN,
};

/* The definition to spill at (block, instr): the live one whose range ends
 * farthest in program order.  Returns false when nothing is live.  `excluded`
 * names temporaries the caller refuses to park (a member of a descriptor tuple,
 * whose words are read as one contiguous window, and the caller's own spill
 * temporaries); only VGPR definitions are eligible. */
bool lco_ir_spill_pick_victim(const struct lco_live_ranges *ranges,
                              const struct lco_program *program,
                              uint32_t block, uint32_t instr,
                              uint32_t spare_from,
                              const uint32_t *rejected,
                              unsigned rejected_count,
                              const uint8_t *dockable, uint32_t *victim,
                              uint32_t *victim_def);
/* The same queries for one allocator class.  Lane-mask values use the
 * compute scalar window but can be parked through the LDS carrier. */
bool lco_ir_spill_class_first_over(const struct lco_program *program,
                                   const struct lco_live_ranges *ranges,
                                   enum lco_reg_class reg_class,
                                   unsigned limit, uint32_t *at_block,
                                   uint32_t *at_instr);
bool lco_ir_spill_class_pressure(const struct lco_program *program,
                                 const struct lco_live_ranges *ranges,
                                 enum lco_reg_class reg_class,
                                 unsigned *max_live, uint32_t *at_block,
                                 uint32_t *at_instr);
/* The same measurement for a caller that already holds the liveness solution.
 *
 * The compute path answers from the bitset solution (live_in/live_out/gen/kill)
 * and \p live is that solution, so a caller that just built it - the spill retry
 * loop, which needs the ranges anyway - pays for one solve instead of two.  Pass
 * NULL to let this function build its own; the non-compute VGPR path reads the
 * ranges instead and ignores \p live either way. */
/* The parking entry the convex allocator drives (WP-16 S2b / WP-19 S4).
 *
 * lco_ir_spill_program chooses which values to park; the convex allocator knows
 * better - it has the interval that failed - and the rewrite has to stay in
 * lco_spill.c, where the LDS/scratch carrier, the slot table and the lifetime
 * rules live.  This entry takes the caller's list and applies that same rewrite.
 *
 * \p victims are temporaries, all of \p reg_class; duplicates count once.  A
 * value the rewrite refuses is skipped and counted in \p result->skipped rather
 * than failing the call, so the caller can pick again instead of guessing.
 * \p result->slots is what the parking added to the carrier, which is what the
 * caller's re-plan needs.
 *
 * Returns true when at least one value was parked: \p program is modified and
 * \p *changed is set.  False means nothing was parked, \p *changed is clear,
 * and \p error carries the structured reason.
 *
 * Status: wired.  The body runs the same rewrite the selection path runs, with
 * the caller's list forced into the candidate set, so it returns true with
 * parked >= 1 on success and false only when nothing could be parked. */
uint8_t *lco_ir_spill_dockable_set(const struct lco_program *program,
                                   enum lco_reg_class reg_class, uint32_t spare_from,
                                   struct lco_cfg *cfg, const struct lco_live_ranges *ranges,
                                   uint8_t **reasons_out, char *error, size_t error_size);

struct lco_ir_spill_park_result {
   unsigned parked;
   unsigned skipped;
   unsigned slots;
};

bool lco_ir_spill_program_victims(struct lco_program *program,
                                  enum lco_reg_class reg_class,
                                  const uint32_t *victims, unsigned victim_count,
                                  unsigned local_size,
                                  uint32_t scratch_descriptor_offset,
                                  struct lco_ir_spill_park_result *result,
                                  bool *changed, char *error,
                                  size_t error_size);

bool lco_ir_spill_class_pressure_with(
   const struct lco_program *program, const struct lco_live_ranges *ranges,
   const struct lco_liveness *live, enum lco_reg_class reg_class,
   unsigned *max_live, uint32_t *at_block, uint32_t *at_instr);
/* Test hook: whether a window read pins \p temp's group, i.e. whether the pass
 * refuses to park it on its own. */
bool lco_ir_spill_grouped_temp(const struct lco_program *program,
                               const struct lco_live_ranges *ranges,
                               uint32_t temp);

bool lco_ir_spill_class_pick_victim(
   const struct lco_live_ranges *ranges, const struct lco_program *program,
   enum lco_reg_class reg_class, uint32_t block, uint32_t instr,
   uint32_t spare_from, const uint32_t *rejected, unsigned rejected_count,
   const uint8_t *dockable, uint32_t *victim, uint32_t *victim_def);

/* Compare register lifetime freed per weighted transfer. */
static inline bool
lco_spill_score_better(uint32_t span, uint32_t cost, uint32_t end,
                       uint32_t best_span, uint32_t best_cost, uint32_t best_end)
{
   uint64_t gain = (uint64_t)span * best_cost;
   uint64_t best = (uint64_t)best_span * cost;
   return gain > best || (gain == best && end > best_end);
}

/* For a value constrained to a physical word, the target supplies writer
 * sites and whether a transfer before the first writer must restore the word.
 * The caller supplies the legal fallback in the defining block. */
struct lco_block_clobbers {
   size_t first, last; /* SIZE_MAX for a block without writers */
   bool restore_first;
};
struct lco_split_site {
   size_t block, at;
   bool restore;
};
bool lco_live_range_plan_save(const struct lco_program *program, const struct lco_cfg *cfg,
                              const struct lco_liveness *live, const struct lco_live_range *range,
                              uint32_t temp, const struct lco_block_clobbers *writes, bool *lost,
                              struct lco_split_site *site, bool *needed);

uint32_t lco_spill_charge_transfer(uint32_t cost, const struct lco_cfg *cfg, size_t block);

/* One value a spill set parks, and the live range that made it a candidate.
 * A value with several definitions is one entry: the pass stores every
 * definition into the same slot. */
struct lco_spill_choice {
   uint32_t temp;
   uint32_t range; /* index inside the temporary's range array */
};

/* A chosen spill set and its measured effect.
 *
 * Choosing victims one at a time at a point that was itself guessed could not
 * answer the only question that matters - did parking these values lower the
 * pressure - so the leak showed up as a peak that never fell while the pass
 * spilled value after value up to its slot cap.  A selection is therefore made
 * as a set, on a pressure function that is re-measured after every choice, and
 * it reports what it achieved: peak_before, peak_after, and how many positions
 * are still over the limit.  c stuck says the search stopped with positions
 * over the limit and no eligible value covering any of them, which is a
 * property of the program (everything live there is a tuple member, a
 * wrapped range or the caller's own temporary), not of the search. */
struct lco_spill_selection {
   struct lco_spill_choice *items;
   unsigned count;
   unsigned peak_before;
   unsigned peak_after;
   /* Pressure at the instruction the caller named, when it named one.  A
    * rewrite aimed at the allocator's failure point is progress only if it
    * lowers the pressure *there*: the sweep counts convex hulls, so its global
    * peak sits somewhere else and the reloads the rewrite adds are live
    * somewhere else again.  Measured on the 300-value vertex fixture before
    * this existed: 55 values parked per attempt, the allocator's own live
    * count unchanged at 254, and the model peak rising by one per attempt. */
   unsigned point_before;
   unsigned point_after;
   /* How the refusal point's held set splits: everything the allocator holds
    * there (live or pinned), the part of it this pass can actually park, and the
    * pinned-but-dead part - a register the allocator keeps for a value with no
    * read left in it.  The three numbers decide what to do next: a held set far
    * above the parkable one is a dockable-set question, while a large pinned-dead
    * count with a small held set would mean the pin model is wrong. */
   unsigned held_total;
   unsigned held_parkable;
   unsigned held_live;
   unsigned held_pinned;
   bool targeted;
   /* Positions still over the limit when the search stopped. */
   unsigned unresolved;
   /* How many of the caller's requested values the program could not supply. */
   unsigned shortfall;
   bool stuck;
   /* How many of the chosen values are live at the same time.  This is the lower
    * bound a slot colouring could reach (P5): slots can only be shared by values
    * whose ranges do not overlap, so "parked - overlap" is the most a colouring
    * would ever save.  Every value chosen in one iteration contains the point of
    * that iteration, so a single batch measures equal to its own size; the number
    * exists to measure whether a later batch ever could reuse an earlier one. */
   unsigned overlap;
   /* Chosen values that are *read at* the instruction the caller named.  Each of
    * those frees nothing there: the reload that replaces the read is live at the
    * same instruction, so the point's pressure is unchanged by parking it.  A
    * targeted selection that keeps picking these cannot lower the point no matter
    * how many rounds the caller runs, which is exactly what the demotion did on
    * mask_depth200.comp (96 -> 95 on every one of twenty-four attempts). */
   unsigned reads_at_point;
};

/* Choose the values to park for one register class.
 *
 * Walks the same per-position pressure sweep the plan uses, but picks e sets:
 * the first position over p limit names the values that can lower it, each is
 * scored by the register-time it frees per reload it costs, the winner is
 * subtracted from the sweep, and the sweep is re-measured before the next
 * choice.  p want is a lower bound (a post-RA retry knows the
 * allocator refused a shape this model cannot see); the limit is the objective.
 * p rejected names values the caller already failed to rewrite, p dockable
 * the ones it can, p grouped is computed here.  Returns false only when the
 * analysis cannot run (allocation failure); a selection that cannot reach the
 * limit is a true result with c stuck or c unresolved set.
 *
 * p at_block and p at_instr turn the objective around.  When they name an
 * instruction the selection relieves *that* instruction and stops at p want
 * values, instead of driving the global peak under the limit.  That is the
 * shape the post-RA retry needs: it knows exactly where the allocator gave up,
 * and that point is not this model's peak - the sweep counts each range's
 * convex hull, the allocator counts interference, and the two disagree by
 * dozens of registers on a shader that keeps 300 results alive.  Relieving the
 * peak instead of the failure point parks values the allocator never
 * complained about, which is why it reported the same demand for ten attempts.
 * UINT32_MAX in either field means "no target" and keeps the old objective.
 */
bool lco_ir_spill_select(const struct lco_program *program,
                         const struct lco_cfg *cfg,
                         const struct lco_liveness *liveness,
                         const struct lco_live_ranges *ranges,
                         enum lco_reg_class reg_class, unsigned limit,
                         unsigned want, uint32_t spare_from,
                         uint32_t at_block, uint32_t at_instr,
                         const uint32_t *rejected, unsigned rejected_count,
                         const uint8_t *dockable,
                         const uint8_t *dock_reasons,
                         struct lco_spill_selection *out);
void lco_ir_spill_selection_finish(struct lco_spill_selection *selection);
/* Live VGPR definitions in this block (0 when the ranges are unknown). */
uint32_t lco_live_ranges_block_demand(const struct lco_live_ranges *ranges,
                                      uint32_t block);
void lco_live_ranges_finish(struct lco_live_ranges *ranges);

/* The program's cached live ranges: built on the first call, returned
 * unchanged until the program changes, NULL when they cannot be built.
 * Every pass that mutates the IR has to invalidate them (the optimize
 * pipeline does it between passes); a stale cache is worse than none,
 * which is why the invalidation is a call and not a version counter.
 */
const struct lco_live_ranges *lco_program_live_ranges(
   struct lco_program *program);
void lco_program_invalidate_live_ranges(struct lco_program *program);

/* Definition/use summary built in one O(I + U) scan.
 *
 * Answers "where is t defined / used" and "how many temporaries does this block
 * define" without rescanning the program.  Uses are listed per temporary;
 * attributing a use to its reaching definition is a separate layer built on
 * this data. */
struct lco_def_use_ref {
   uint32_t block;
   uint32_t instr;
};

struct lco_def_use {
   uint32_t temp_count;
   /* Definitions of temporary t are defs[def_start[t] .. def_start[t+1]). */
   uint32_t *def_start;
   struct lco_def_use_ref *defs;
   /* Uses of temporary t are uses[use_start[t] .. use_start[t+1]). */
   uint32_t *use_start;
   struct lco_def_use_ref *uses;
   /* Per block: number of temporary definitions and uses. */
   uint32_t *block_defs;
   uint32_t *block_uses;
};

/* Returns false on a malformed temporary index or allocation failure; the
 * latter also sets *out_of_memory (when non-NULL) so the caller can keep the
 * fail-closed OOM classification. */
bool lco_def_use_build(const struct lco_program *program,
                       struct lco_def_use *out, bool *out_of_memory);
void lco_def_use_finish(struct lco_def_use *du);

/* Reaching definitions over the def/use summary.
 *
 * A definition is identified by its index in the summary's flattened def
 * array.  lco_reaching_at() answers "how many definitions of temporary t can
 * reach this use, and which one if unique": 1 means a per-definition
 * register can be used directly, 2 or more is a merge that needs a phi-web /
 * parallel copy.  The build fails closed when the CFG is not resolvable. */
struct lco_reaching_defs {
   uint32_t temp_count;
   uint32_t def_count;
   uint32_t block_count;
   size_t words;
   uint64_t *in;
   uint64_t *out;
   const struct lco_def_use *du;
   struct lco_cfg cfg;
};

bool lco_reaching_build(const struct lco_program *program,
                        const struct lco_def_use *du,
                        struct lco_reaching_defs *out, bool *out_of_memory);
void lco_reaching_finish(struct lco_reaching_defs *rd);

/* Number of definitions of temp reaching instruction instr of block;
 * when exactly one reaches, *def_index (if non-NULL) receives its index. */
unsigned lco_reaching_at(const struct lco_reaching_defs *rd, uint32_t temp,
                         uint32_t block, uint32_t instr, uint32_t *def_index);

/* Collect up to capacity reaching definition indices into defs; returns the
 * total count (which may exceed capacity). */
unsigned lco_reaching_collect(const struct lco_reaching_defs *rd, uint32_t temp,
                              uint32_t block, uint32_t instr, uint32_t *defs,
                              unsigned capacity);

/* Per-instruction register demand.
 *
 * A spiller needs the number of live values per register class before and
 * after every instruction, not just the block's peak.  This service walks the
 * liveness solution in block order: live_in seeds the counters, a definition
 * adds a value the first time it appears, a use that is the last use in the
 * block retires it unless the block's live_out still needs it, and the
 * post-instruction counters include a redefinition.  The result is an upper
 * bound for a block whose CFG is not resolvable, and exact for the same IR the
 * allocator sees. */
struct lco_live_pressure {
   uint32_t block_count;
   uint32_t temp_count;
   size_t instruction_count;
   /* Offset of each block's first instruction in before[]/after[]; block_count
    * + 1 entries. */
   uint32_t *instr_offset;
   /* [instruction_count][LCO_REG_CLASS_COUNT] counters. */
   uint32_t *before;
   uint32_t *after;
   /* Maximum of before/after for every block and class. */
   uint32_t *block_peak;
   bool resolvable;
};

/* Build the per-instruction pressure table.
 *
 * Every number in it is read out of the bitset solution's live_in/live_out/gen/
 * kill, so this is a projection of lco_liveness and not a second model.  The
 * `with` form takes the caller's solution and skips the build it would
 * otherwise do itself; a NULL argument builds and releases one internally. */
bool lco_live_pressure_build_with(const struct lco_program *program,
                                  struct lco_live_pressure *pressure,
                                  const struct lco_liveness *live);
bool lco_live_pressure_build(const struct lco_program *program,
                             struct lco_live_pressure *pressure);
void lco_live_pressure_finish(struct lco_live_pressure *pressure);

/* Pointers to the class vector for one instruction, or NULL when out of
 * range. */
const uint32_t *lco_live_pressure_before(
   const struct lco_live_pressure *pressure, size_t block, size_t instr);
const uint32_t *lco_live_pressure_after(
   const struct lco_live_pressure *pressure, size_t block, size_t instr);

#endif /* LCO_LIVENESS_H */
