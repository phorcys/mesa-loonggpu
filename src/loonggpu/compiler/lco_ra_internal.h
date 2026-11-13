/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_RA_INTERNAL_H
#define LCO_RA_INTERNAL_H

#include "lco_ir.h"
#include "lco_abi.h"

bool lco_ra_state_clone(const struct lco_ra_state *src, struct lco_ra_state *dst);
void lco_ra_state_finish(struct lco_ra_state *state);

bool lco_ra_source_accepts_predicate(const struct lco_instr *instr, unsigned s);
bool lco_ra_def_accepts_predicate(const struct lco_instr *instr);
bool lco_program_has_virtual_gates(const struct lco_program *program);
bool lco_prepare_instruction_gates(struct lco_program *program, bool *changed, char *error, size_t error_size);
bool lco_assign_gated_registers(struct lco_program *program,
                                unsigned *sgprs, unsigned *vgprs, char *error, size_t error_size);
bool lco_validate_instruction_bounds(const struct lco_program *program, char *error, size_t error_size);
bool lco_ra_check_selected_scc(struct lco_program *program, const bool *selected, char *error, size_t error_size);

static inline bool
lco_ra_check_scc(struct lco_program *program, char *error, size_t error_size)
{
   return lco_ra_check_selected_scc(program, NULL, error, error_size);
}


static inline unsigned
lco_vgpr_limit(const struct lco_program *program)
{
   return program && program->stage == MESA_SHADER_COMPUTE
             ? LCO_ABI_COMPUTE_VGPR_COUNT
             : LCO_ABI_VISIBLE_VGPR_COUNT;
}

/* A capacity refusal leaves virtual operands at the recorded demand. */
bool lco_ra_place_prepared(struct lco_program *program,
                           unsigned *num_sgprs, unsigned *num_vgprs,
                           char *error, size_t error_size);

/* Adds ABI and operand reservations to the two files and returns the stage
 * mask-window size for allocators that use a separate mask pool. */
unsigned lco_ra_mark_abi_registers(const struct lco_program *program, bool *sgpr, bool *vgpr);

unsigned
lco_ra_mark_fixed_registers(const struct lco_program *program, bool *sgpr,
                            bool *vgpr);

bool
lco_block_insert_at(struct lco_block *block, size_t at,
                    struct lco_instr *instr);

/* Free-slot statistics of one register file at one point in the program: how
 * many slots are free, and the longest free run that starts at a physical
 * register satisfying \p alignment.
 *
 * Free slots and the largest aligned run distinguish insufficient capacity
 * from tuple fragmentation. */
static inline void
lco_ra_free_run_stats(const bool *used, uint32_t base, uint32_t capacity,
                      uint32_t alignment, uint32_t *free_slots,
                      uint32_t *largest_run)
{
   if (!alignment)
      alignment = 1;
   uint32_t free_count = 0, largest = 0;
   for (uint32_t offset = 0; offset < capacity; ++offset)
      if (!used[offset])
         ++free_count;
   for (uint32_t offset = 0; offset < capacity; ++offset) {
      /* Alignment is on the physical register number, so the pool base takes
       * part in the test. */
      if (used[offset] || (base + offset) % alignment)
         continue;
      uint32_t run = 0;
      for (uint32_t i = offset; i < capacity && !used[i]; ++i)
         ++run;
      if (run > largest)
         largest = run;
   }
   if (free_slots)
      *free_slots = free_count;
   if (largest_run)
      *largest_run = largest;
}

/* Lane-mask slots the stage's pool can really hand out.  Shared with the
 * spill pass so both agree on when a save is needed. */
uint32_t
lco_lane_mask_capacity(const struct lco_program *program);

/* Width of the descriptor tuple a source names (0 when it is not a descriptor
 * base). Allocation, scheduling, wait placement and hazard verification must
 * model the same implicit base+1.. window. */
unsigned
lco_descriptor_width(const struct lco_instr *instr, unsigned source);

#endif
