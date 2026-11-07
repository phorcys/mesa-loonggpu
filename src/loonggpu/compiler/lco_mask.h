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

#define LCO_MASK_MAX_VALUES 4096

struct lco_mask_emit_stats {
   unsigned blocks;
   unsigned values;
   /* "pN = s_mov_b32 V" copies the emission wrote: one per place a value has to
    * be put into its register (one per definition, one per block a split range
    * flows into, one per gated instruction for a value with no register). */
   unsigned fills;
   unsigned gated;
   unsigned copies_removed;
   bool changed_instructions;
   /* The largest number of values live in one block.  The file has four
    * registers, so this is the pressure a program puts on it; it is reported
    * rather than only turned into a failure when it exceeds four. */
   unsigned peak_live_values;
};

#endif
