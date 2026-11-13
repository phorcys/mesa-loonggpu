/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_spill_slots.h"
#include "lco_flags.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lco_alloc_override.h"

bool
lco_spill_prologue_clone(const struct lco_spill_prologue *src, struct lco_spill_prologue *dst)
{
   *dst = *src;
   if (!src->slots)
      return true;
   dst->slots = malloc(sizeof(*dst->slots));
   if (!dst->slots)
      return false;
   *dst->slots = *src->slots;
   /* Block numbers survive a clone. Reader pointers belong to the source IR. */
   memset(dst->slots->slot_read_use, 0, sizeof(dst->slots->slot_read_use));
   return true;
}

void
lco_spill_prologue_finish(struct lco_spill_prologue *spill)
{
   free(spill->slots);
   *spill = (struct lco_spill_prologue){0};
}

size_t
lco_spill_prologue_heap_bytes(const struct lco_spill_prologue *spill)
{
   return spill->slots ? sizeof(*spill->slots) : 0;
}

/* The region reserves one slot per simultaneously parked value, measured by
 * slot_count. Reuse requires every read of the previous value to precede the
 * new store on every reachable path. The program allocates the slot table
 * on demand and owns it across retries. Clones copy block numbers, and a
 * new rewrite epoch limits reuse of instruction pointers to their owner. */
/* Give every slot of @base back: a new region means new addresses, so the
 * numbers recorded for the old one describe nothing. */
void
lco_spill_slot_reset(struct lco_spill_prologue *prologue, uint32_t base)
{
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS2))
      fprintf(stderr, "slot-reset base=%u (slot_count was %u)%c", base,
              prologue->slot_count, 10);
   prologue->slot_count = 0;
   prologue->slot_base = base;
   prologue->slot_base_valid = true;
   if (!prologue->slots)
      return;
   for (unsigned s = 0; s < LCO_SPILL_SLOT_SLOTS; ++s) {
      prologue->slots->slot_epoch[s] = 0;
      prologue->slots->slot_read_count[s] = 0;
      for (unsigned r = 0; r < LCO_SPILL_SLOT_READERS; ++r) {
         prologue->slots->slot_read_use[s][r] = NULL;
         prologue->slots->slot_read_block[s][r] = UINT32_MAX;
      }
   }
}

/* True when nothing reads what @slot holds at or after @store_at in @block, and
 * no read of it can be reached from @block at all: the two values' lifetimes do
 * not overlap, so the store may overwrite the slot.
 *
 * The same-block case needs the order of two reads, which only the epoch that
 * wrote the slot can answer (instruction pointers do not survive a clone).  The
 * cross-block case is answered by reachability and survives any clone, which is
 * why a slot an earlier rewrite filled is still reusable when its readers sit in
 * blocks this store cannot run before. */
static bool
lco_spill_slot_free(const struct lco_spill_prologue *prologue,
                    const struct lco_cfg *cfg, const bool *reach,
                    unsigned slot, uint32_t block_index,
                    const struct lco_block *block, size_t store_at)
{
   if (slot >= LCO_SPILL_SLOT_SLOTS)
      return false;
   if (prologue->slots->slot_epoch[slot] == 0)
      return true;
   const unsigned readers = prologue->slots->slot_read_count[slot];
   if (readers > LCO_SPILL_SLOT_READERS)
      return false;
   for (unsigned r = 0; r < readers; ++r) {
      const uint32_t reader = prologue->slots->slot_read_block[slot][r];
      if (reader == UINT32_MAX)
         continue;
      if (reader == block_index) {
         if (prologue->slots->slot_epoch[slot] != prologue->slot_epoch_current)
            return false;
         const struct lco_instr *use = prologue->slots->slot_read_use[slot][r];
         if (!use || !block)
            return false;
         size_t at = SIZE_MAX;
         for (size_t i = 0; i < block->instruction_count; ++i)
            if (block->instructions[i] == use) {
               at = i;
               break;
            }
         /* Not found: the read is the block's detached terminator, which sits
          * behind every instruction the store could be placed at. */
         if (at == SIZE_MAX || at >= store_at)
            return false;
      } else if (!reach || reader >= cfg->block_count || reach[reader]) {
         /* The caller computed the whole reachable set of this block once
          * (lco_cfg_reachable_set): a store cannot go here when the block may
          * run before any reader.  No set means the graph could not answer, and
          * then the conservative "may reach" answer keeps the slot busy. */
         return false;
      }
   }
   return true;
}

/* Start recording what @slot holds from now on: the previous value's readers
 * were proved to be out of the way, so its record is replaced rather than
 * merged. */
void
lco_spill_slot_begin(struct lco_spill_prologue *prologue, unsigned slot)
{
   if (slot >= LCO_SPILL_SLOT_SLOTS)
      return;
   prologue->slots->slot_epoch[slot] = prologue->slot_epoch_current;
   prologue->slots->slot_read_count[slot] = 0;
   for (unsigned r = 0; r < LCO_SPILL_SLOT_READERS; ++r) {
      prologue->slots->slot_read_use[slot][r] = NULL;
      prologue->slots->slot_read_block[slot][r] = UINT32_MAX;
   }
}

/* Add one reader block to the slot's record: @last_use is the read that runs
 * last in @block, or NULL when that read is the block's detached terminator. */
void
lco_spill_slot_add(struct lco_spill_prologue *prologue, unsigned slot,
                   uint32_t block, const struct lco_instr *last_use)
{
   if (slot >= LCO_SPILL_SLOT_SLOTS)
      return;
   const unsigned count = prologue->slots->slot_read_count[slot];
   if (count > LCO_SPILL_SLOT_READERS)
      return;
   for (unsigned r = 0; r < count; ++r)
      if (prologue->slots->slot_read_block[slot][r] == block) {
         /* Same block twice: keep the later read. */
         prologue->slots->slot_read_use[slot][r] = last_use;
         return;
      }
   if (count == LCO_SPILL_SLOT_READERS) {
      /* The reader set no longer fits: mark the slot permanently taken rather
       * than guess which readers matter. */
      prologue->slots->slot_read_count[slot] = LCO_SPILL_SLOT_READERS + 1u;
      return;
   }
   prologue->slots->slot_read_use[slot][count] = last_use;
   prologue->slots->slot_read_block[slot][count] = block;
   prologue->slots->slot_read_count[slot] = count + 1;
}

/* A slot that is never shared: for the shapes whose store sites the lifetime
 * test cannot describe (a phi value stores behind every definition).  Returns
 * LCO_SPILL_SLOT_SLOTS when the table is full. */
unsigned
lco_spill_slot_take_fresh(struct lco_spill_prologue *prologue)
{
   const unsigned slot = prologue->slot_count;
   if (slot >= LCO_SPILL_SLOT_SLOTS)
      return LCO_SPILL_SLOT_SLOTS;
   lco_spill_slot_begin(prologue, slot);
   prologue->slots->slot_read_count[slot] = LCO_SPILL_SLOT_READERS + 1u;
   prologue->slot_count = slot + 1;
   return slot;
}

/* The lowest slot whose stored value is dead at this store.  Returns
 * LCO_SPILL_SLOT_SLOTS when every slot is still live, which is the caller's
 * signal to refuse the victim instead of growing the table past its bound. */
unsigned
lco_spill_slot_pick(const struct lco_spill_prologue *prologue,
                    const struct lco_cfg *cfg, bool *seen, uint32_t *stack,
                    uint32_t block_index, const struct lco_block *block,
                    size_t store_at)
{
   /* One traversal for the whole pick: every query below is "does block
    * block_index reach this reader", and the answer does not depend on the slot.
    * This used to be a DFS per (slot, reader) - 23 ms on mask_depth200. */
   const bool have_reach =
      lco_cfg_reachable_set(cfg, block_index, seen, stack);
   for (unsigned s = 0; s < LCO_SPILL_SLOT_SLOTS; ++s) {
      const bool free = lco_spill_slot_free(prologue, cfg,
                                            have_reach ? seen : NULL, s,
                                            block_index, block, store_at);
      if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS2))
         fprintf(stderr,
                 "slot-pick block=%u store_at=%zu slot=%u free=%d epoch=%u/%u"
                 " readers=%u first_block=%d first_use=%p%c",
                 block_index, store_at, s, (int)free,
                 prologue->slots->slot_epoch[s], prologue->slot_epoch_current,
                 prologue->slots->slot_read_count[s],
                 prologue->slots->slot_read_count[s]
                    ? (int)prologue->slots->slot_read_block[s][0]
                    : -1,
                 prologue->slots->slot_read_count[s]
                    ? (void *)prologue->slots->slot_read_use[s][0]
                    : NULL,
                 10);
      if (free)
         return s;
   }
   return LCO_SPILL_SLOT_SLOTS;
}
