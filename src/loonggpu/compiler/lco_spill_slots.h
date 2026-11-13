/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_SPILL_SLOTS_H
#define LCO_SPILL_SLOTS_H

#include "lco_cfg.h"

/* Slots one spill rewrite may use.  It is the same limit lco_spill.c's
 * LCO_IR_SPILL_MAX_SLOTS puts on the LDS/scratch window. */
#define LCO_SPILL_SLOT_SLOTS 896u

/* Reader sites the slot table records per slot.  A value that is read in more
 * blocks than this is not offered for reuse (see lco_spill.c
 * lco_spill_slot_pick): reader tracking stays bounded independently of shader size. */
#define LCO_SPILL_SLOT_READERS 2u

struct lco_spill_slot_table {
   uint32_t slot_epoch[LCO_SPILL_SLOT_SLOTS];
   const struct lco_instr *slot_read_use[LCO_SPILL_SLOT_SLOTS][LCO_SPILL_SLOT_READERS];
   uint32_t slot_read_block[LCO_SPILL_SLOT_SLOTS][LCO_SPILL_SLOT_READERS];
   unsigned slot_read_count[LCO_SPILL_SLOT_SLOTS];
};

bool lco_spill_prologue_clone(const struct lco_spill_prologue *src, struct lco_spill_prologue *dst);
void lco_spill_prologue_finish(struct lco_spill_prologue *spill);
size_t lco_spill_prologue_heap_bytes(const struct lco_spill_prologue *spill);

void lco_spill_slot_reset(struct lco_spill_prologue *prologue, uint32_t base);
void lco_spill_slot_begin(struct lco_spill_prologue *prologue, unsigned slot);
void lco_spill_slot_add(struct lco_spill_prologue *prologue, unsigned slot,
                   uint32_t block, const struct lco_instr *last_use);
unsigned lco_spill_slot_take_fresh(struct lco_spill_prologue *prologue);
unsigned lco_spill_slot_pick(const struct lco_spill_prologue *prologue,
                    const struct lco_cfg *cfg, bool *seen, uint32_t *stack,
                    uint32_t block_index, const struct lco_block *block,
                    size_t store_at);

#endif
