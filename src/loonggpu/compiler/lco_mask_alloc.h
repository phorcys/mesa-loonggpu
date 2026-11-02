/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_MASK_ALLOC_H
#define LCO_MASK_ALLOC_H

#include "lco_ir.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* The four lane-mask registers p0..p3 are a register class like any other.
 *
 * The hardware keeps them at the ordinary scalar numbers 0x7c..0x7f, every
 * instruction names the one it runs under through PJ2, and the same registers
 * are ordinary scalar operands, so a lane mask that gates instructions is a
 * value with a register: pj2 is that register's number minus
 * LCO_PREDICATE_BASE.  This file allocates those registers by colouring the
 * live ranges of the values, computed from the backward dataflow over the
 * control-flow graph; two values interfere when their spans overlap in a block.
 *
 * Where a value is filled is part of the allocation.  A value defined once is
 * filled as late as the control flow allows, at the nearest common dominator of
 * the instructions it gates, so one register can serve the two arms of an if
 * that never run together.  A value defined more than once (the loop's pending
 * mask) is filled after each definition.
 *
 * When the four registers cannot hold everything a value is spilled: it keeps
 * no register, and each instruction it gates gets a register that no live value
 * holds at that point, filled right before it.  Consecutive uses that can share
 * a register share one fill.
 *
 * The lane-mask temporary that carries the value is still allocated by
 * lco_register_allocation.c like every other scalar; this allocation only
 * decides which of the four registers the value is copied into. */

#define LCO_MASK_REG_COUNT LCO_PREDICATE_COUNT
/* No register: the value is copied right before every instruction it gates. */
#define LCO_MASK_REG_PER_USE LCO_MASK_REG_COUNT

/* One place a register is filled: right before an instruction (the value is
 * already computed and flows in) or right after it (that instruction defines
 * the value). */
struct lco_mask_reg_point {
   uint32_t block;
   size_t position;
   bool before;
};

struct lco_mask_reg_assignment {
   /* LCO_PREDICATE_BASE + phys is the register the value lives in, or
    * LCO_MASK_REG_PER_USE when it has none.  A spilled value reports
    * LCO_MASK_REG_COUNT here and its register per use in gate_phys[]. */
   uint8_t phys;
   /* The value could not keep one register and was split at its uses: every
    * instruction it gates gets a register that no live value holds there. */
   bool spilled;
   /* The value is computed straight into its register: the instruction that
    * produces it writes the register instead of a temporary, so there is
    * nothing to copy (lco_mask_emit rewrites it). */
   bool writes_register;
   /* [gate_count] entries, valid when spilled: the register the value occupies
    * at that use, and the use's position, both in the order the uses appear in
    * the stream. */
   uint8_t *gate_phys;
   size_t *gate_positions;
   unsigned gate_count;
   /* Where the register is filled, in flattened positions. */
   struct lco_mask_reg_point *emit;
   unsigned emit_count;
   /* The value's live span over the flattened stream, for statistics. */
   size_t begin;
   size_t end;
   /* At least one gated instruction runs under the value. */
   bool needed;
   /* The value already lives in a register the selector named (a predicate
    * register): phys is its register and nothing is filled. */
   bool fixed;
};

struct lco_mask_reg_stats {
   /* Registers the allocation used (highest register + 1). */
   unsigned registers;
   /* Values that had to be split at their uses. */
   unsigned spilled;
   /* Largest number of values live in one block. */
   unsigned peak_live;
   /* Not even the use had a register free: every gated instruction in the
    * program copies its own value first.  Correct, and expensive. */
   bool fallback;
   /* The register that fallback copies into: one no mask the selector named
    * holds. */
   uint8_t per_use_register;
};

struct lco_mask_reg_input {
   const struct lco_program *program;
   size_t flat_count;
   size_t block_count;
   /* First flattened position of every block, then one past the last:
    * block_count + 1 entries. */
   const size_t *block_first;
   /* Flattened stream: the block of every position, its instruction, and the
    * value that gates it (UINT32_MAX for a position that gates nothing). */
   const uint32_t *flat_block;
   struct lco_instr *const *flat_instr;
   const uint32_t *governing;
   unsigned value_count;
   const struct lco_index *values;
   /* Per value: whether the instruction that produces it can write a
    * lane-mask register instead of a temporary (a scalar instruction whose
    * only result is the mask, and whose uses can all read a register). */
   const bool *can_write_register;
};

/* Allocate up to LCO_MASK_REG_COUNT registers for the values the emission
 * gathered.  Returns false only when the program cannot be described at all (a
 * value that gates instructions but is neither a temporary nor a predicate, a
 * value whose definition does not dominate the point it has to be filled, or
 * out of memory).  Running out of registers is not a failure: the values come
 * back spilled. */
bool lco_mask_reg_allocate(const struct lco_mask_reg_input *input,
                           struct lco_mask_reg_assignment *assignment,
                           struct lco_mask_reg_stats *stats,
                           char *error, size_t error_size);

#endif
