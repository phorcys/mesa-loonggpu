/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_LIVENESS_H
#define LCO_LIVENESS_H

#include "lco_cfg.h"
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
 * a loop-carried path.  Liveness is therefore the classic de-SSA formulation
 * (any definition kills), which is conservative in the direction allocation and
 * pressure questions need.  A definition in a block that dominates a use is not
 * "live-in" to that use. */
struct lco_liveness {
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

bool lco_liveness_build(const struct lco_program *program,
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
 *   last_use_instr   index of that reference in its block
 *
 * The definition side follows the same rule as lco_first_defs(), so a consumer
 * may take either. */
struct lco_live_intervals {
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

bool lco_live_ranges_build(const struct lco_program *program,
                           struct lco_live_ranges *ranges);
/* What the spill would do, decided before any instruction is touched. */
struct lco_ir_spill_plan_result {
   bool needed;
   unsigned peak;        /* simultaneously live definitions at the peak */
   unsigned slots;       /* slots that must be freed to fit the file */
   unsigned base;        /* LDS byte offset of the spill region */
   unsigned bytes;       /* size of the region */
   uint32_t at_block;
   uint32_t at_instr;
};
/* Fill *out with the spill decision for this program.  Returns false
 * when the program cannot be measured or the region does not fit (error then
 * carries the reason); out->needed says whether a spill is necessary. */
bool lco_ir_spill_plan(struct lco_program *program, unsigned reserve_vgprs,
                       unsigned local_size,
                       struct lco_ir_spill_plan_result *out, char *error,
                       size_t error_size);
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
