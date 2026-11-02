/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_MASK_H
#define LCO_MASK_H

#include "lco_ir.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "compiler/nir/nir.h"

/* The four-mask model, analysis half: which lane-mask value gates each block.
 *
 * A mask value is the existing lane-mask temporary (LCO_REG_LANE_MASK) that
 * carries the meaning of the mask at that point, not a new SSA universe: the
 * selector already produces them (S_MOV/S_AND for a region entry, S_ANDN2 for
 * the complement, the header test for a loop body).  Register allocation maps
 * them to p0..p3 (or a spill slot) and the packer turns the allocation into
 * each instruction's PJ2.
 *
 * The structure comes from the canonicalized NIR CF tree, not from the LCO IR's
 * CFG: with the predication layout the then arm falls into the else entry, so
 * every path from the branch to the exit passes through the else entry, and the
 * post-dominator (or dominator) of the branch is the else entry - never the
 * merge.  Where a region ends is a property of the syntax tree, not of the
 * graph.
 *
 * Equations:
 *
 *   if branch, parent P, branch condition T (the then mask, already P & cond):
 *      then arm  = T
 *      else arm  = the S_ANDN2 complement the branch block computes
 *      merge     = P
 *   loop header H, value entering P:
 *      header    = P
 *      exit      = P
 *      back edge = the mask at the latch (P narrowed by every break so far)
 *   break with removed lanes r, at the loop value L:
 *      every value V from the current one down to L: V' = S_ANDN2(V, r)
 *
 * A uniform (SCC) branch changes control flow but not the mask: both arms keep
 * the current value and no region is counted. */

#define LCO_MASK_MAX_DEPTH 64
#define LCO_MASK_MAX_LOOPS 16
/* How many mask *values* one program may name.  Nesting depth and value count
 * are different bounds: a region names its parent, a condition copy, its own
 * value (and a loop adds the pending/exit/latch ones), so a program that nests
 * a handful deep can still name hundreds of values, and the values nest, so
 * only three are ever live - the value table is not the slot count. */
#define LCO_MASK_MAX_VALUES 512

struct lco_mask_block {
   /* Temporary that gates the block.  Undefined for an unreachable block. */
   struct lco_index mask;
   /* Innermost value after the block's break narrowing; undefined when the
    * block does not break. */
   struct lco_index out;
   uint32_t depth;
   bool break_block;
};

struct lco_mask_loop {
   uint32_t header;
   uint32_t exit;
   uint32_t latch;
   struct lco_index parent;
   struct lco_index back;
   bool needs_phi;
};

struct lco_mask_plan {
   struct lco_mask_block *blocks;
   size_t block_count;
   struct lco_mask_loop *loops;
   size_t loop_count;
   size_t loop_capacity;
};

struct lco_mask_stats {
   unsigned blocks;
   unsigned regions;
   unsigned uniform_branches;
   unsigned loops;
   unsigned breaks;
   unsigned phis;
   unsigned max_depth;
};

/* Walk the canonical NIR tree and record the mask each LCO block runs under.
 * `nir` must be the same shader `program` was selected from: block indices
 * are the same domain, and the branch blocks' terminators carry the mask
 * temporaries.  Returns false with a message when a block's mask cannot be
 * derived (a missing complement, a break that does not narrow, ...). */
bool lco_mask_analyze(nir_shader *nir, const struct lco_program *program,
                      struct lco_mask_plan *plan,
                      struct lco_mask_stats *stats,
                      char *error, size_t error_size);

void lco_mask_plan_finish(struct lco_mask_plan *plan);

/* Re-derive the plan from the tree and compare.  A single mutated block value
 * must fail: the comparison happens against what the equations give, not
 * against the plan itself. */
bool lco_mask_verify(nir_shader *nir, const struct lco_program *program,
                     const struct lco_mask_plan *plan,
                     char *error, size_t error_size);

/* Emission half: replace the selector's per-region mask installs with
 * per-instruction PJ2 selectors.
 *
 * The selector installs a region's mask into p0 and every instruction in the
 * region runs under it.  This pass keeps the mask values in p0..p3 instead:
 * each value is copied into its own predicate register once, right after its
 * definition, and each vector instruction names the value that governs it.
 *
 * Input is the program the selector produced (the installs are the record of
 * which value governed where); output is the same program without the
 * installs, with the value copies added and instr->pj2 filled in.  A shape the
 * emitter does not describe fails before anything is modified, with a message
 * naming the construct; it is a compile error, not a fallback. */
struct lco_mask_emit_stats {
   unsigned blocks;
   /* "p0 = s_mov_b32 V" installs: the copy is replaced by one emitted where
    * the value is first needed. */
   unsigned installs;
   /* Instructions that recompute the live mask in place instead of copying a
    * value into it: the whole-quad entry and the discard narrowing.  These
    * stay in the stream, so everything after them runs under p0. */
   unsigned computed_installs;
   /* Installs whose source is an ordinary register rather than a mask value
    * ("p0 = s_mov_b32 s11"): the register is physical state the value model
    * cannot name, so the write stays and everything after it runs under p0. */
   unsigned physical_installs;
   unsigned values;
   /* Lane-mask registers the allocation used: pj2 never reaches past it. */
   unsigned slots;
   /* Values the four registers could not hold: each of their uses copies the
    * value into a register no live value holds there. */
   unsigned spilled_values;
   /* "pN = s_mov_b32 V" copies the emission wrote: one per place a value has to
    * be put into its register (one per definition, one per block a split range
    * flows into, one per gated instruction for a value with no register). */
   unsigned fills;
   /* Some block holds more live values than the file has registers, so every
    * gated instruction copies its own value first. */
   bool fallback;
   unsigned gated;
   unsigned copies_removed;
   /* The largest number of values live in one block.  The file has four
    * registers, so this is the pressure a program puts on it; it is reported
    * rather than only turned into a failure when it exceeds four. */
   unsigned peak_live_values;
};

bool lco_mask_emit(struct lco_program *program, struct lco_mask_emit_stats *stats,
                   char *error, size_t error_size);

#endif
