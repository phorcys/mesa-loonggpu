/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_RA_INTERNAL_H
#define LCO_RA_INTERNAL_H

#include "lco_ir.h"

bool
lco_block_insert_at(struct lco_block *block, size_t at,
                    struct lco_instr *instr);

/* Lane-mask slots the stage's pool can really hand out.  Shared with the
 * spill pass so both agree on when a save is needed. */
uint32_t
lco_lane_mask_capacity(const struct lco_program *program);

/* Width of the descriptor tuple a source names (0 when it is not a descriptor
 * base).  Shared with the interval bridge so both model the same implicit
 * base+1.. window. */
unsigned
lco_descriptor_width(const struct lco_instr *instr, unsigned source);

#endif
