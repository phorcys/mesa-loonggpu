/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_RA_PREDICATES_H
#define LCO_RA_PREDICATES_H

#include "lco_ir.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Predicate placement maps selected gate values to physical register uses
 * and fill points. Flat positions refer to the IR before materialization. */
#define LCO_MASK_REG_COUNT LCO_PREDICATE_COUNT
enum lco_mask_alloc_failure {
   LCO_MASK_ALLOC_FAILURE_NONE = 0,
   LCO_MASK_ALLOC_FAILURE_GENERIC,
   LCO_MASK_ALLOC_FAILURE_EXHAUSTED,
   LCO_MASK_ALLOC_FAILURE_OUT_OF_MEMORY,
   /* A value's selected fill point does not dominate one of its gates. */
   LCO_MASK_ALLOC_FAILURE_NON_DOMINATING,
};

/* One place a register is filled: right before an instruction (the value is
 * already computed and flows in) or right after it (that instruction defines
 * the value). */
struct lco_mask_reg_point {
   uint32_t block;
   size_t position;
   bool before;
};

struct lco_mask_reg_assignment {
   /* The value is computed straight into its register: the instruction that
    * produces it writes the register instead of a temporary, so there is
    * nothing to copy (lco_mask_emit rewrites it). */
   bool writes_register;
   /* Where the register is filled, in flattened positions. */
   struct lco_mask_reg_point *emit;
   unsigned emit_count;
   /* At least one gated instruction runs under the value. */
   bool needed;
   /* The value already lives in a register the selector named (a predicate
    * register), so it needs no fill. */
   bool fixed;
};

struct lco_mask_reg_stats {
   /* Largest number of values live in one block. */
   unsigned peak_live;
   enum lco_mask_alloc_failure failure;
};

struct lco_mask_reg_input {
   /* Resolved graph and dominators shared with fixed-resource liveness. */
   const struct lco_cfg *cfg;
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
   /* Fixed slots live before/after an instruction, in its low/high nibble.
    * The high nibble also reserves dead fixed destinations. */
   const uint8_t *occupied;
   unsigned value_count;
   const struct lco_index *values;
   /* Per value: whether the instruction that produces it can write a
    * lane-mask register instead of a temporary (a scalar instruction whose
    * only result is the mask, and whose uses can all read a register). */
   const bool *can_write_register;
};

bool lco_ra_place_predicates(const struct lco_mask_reg_input *input,
                           struct lco_mask_reg_assignment *assignment,
                           struct lco_mask_reg_stats *stats,
                           char *error, size_t error_size);

#endif
