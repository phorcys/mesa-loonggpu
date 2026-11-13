/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_RA_PLACE_H
#define LCO_RA_PLACE_H

#include "lco_cfg.h"
#include "lco_ir.h"
#include "lco_liveness.h"
#include "lco_ra_intervals.h"

#include <stdbool.h>
#include <stddef.h>

/* One global interval placement, including fixed ABI registers, tuples and
 * loop-carried values. The production allocator uses the same placement with
 * a victim list when it can retry through the spill carrier. */
bool lco_ra_place_intervals(struct lco_program *program,
                            unsigned *num_sgprs, unsigned *num_vgprs,
                            char *error, size_t error_size);

/* One placement attempt produces edits against its original virtual stream.
 * Emitters may use these until the first rewrite changes interval positions. */
struct lco_condition_plan;
enum lco_ra_edit {
   LCO_RA_NO_EDIT,
   LCO_RA_SPLIT_GATE,
   LCO_RA_SAVE_SCC,
   LCO_RA_PARK_SCALAR,
   LCO_RA_SPILL_VECTOR,
};
struct lco_ra_split_plan {
   enum lco_ra_edit edit;
   bool plan_scalar;
   union {
      struct lco_spill_selection victims;
      struct lco_condition_plan *conditions;
      struct lco_scalar_plan *scalar;
   };
};

void lco_condition_plan_destroy(struct lco_condition_plan *plan);
void lco_scalar_plan_destroy(struct lco_scalar_plan *plan);
bool lco_plan_scalar_splits(struct lco_program *program, const struct lco_cfg *cfg,
                            const struct lco_liveness *live, const struct lco_live_ranges *ranges,
                            unsigned target_sgprs, uint32_t at_block, uint32_t at_instr,
                            unsigned want, struct lco_scalar_plan **out);
bool lco_apply_scalar_splits(struct lco_program *program, const struct lco_scalar_plan *plan,
                             bool *changed, char *error, size_t error_size);
bool lco_ra_place_with_scalar_plan(struct lco_program *program, unsigned *num_sgprs, unsigned *num_vgprs,
                                   struct lco_scalar_plan **scalar, char *error, size_t error_size);

void lco_ra_split_plan_finish(struct lco_ra_split_plan *plan);
enum lco_failure_reason lco_plan_scc_splits(const struct lco_program *program, const struct lco_cfg *cfg,
                                            const struct lco_liveness *live, const struct lco_live_ranges *ranges,
                                            struct lco_condition_plan **out, char *error, size_t error_size);
bool lco_apply_scc_splits(struct lco_program *program, struct lco_condition_plan *plan,
                          char *error, size_t error_size);

bool lco_ra_plan_intervals(struct lco_program *program,
                                 unsigned *num_sgprs, unsigned *num_vgprs,
                           unsigned spill_round,
                           struct lco_ra_split_plan *plan,
                           char *error, size_t error_size);

/* The rewrite reports how much carrier space it consumed and whether it
 * changed the program. A retry must start with fresh intervals. */
struct lco_ra_spill_round {
   unsigned parked;
   unsigned skipped;
   unsigned slots;
   bool changed;
};

bool lco_ra_park_vector_victims(struct lco_program *program,
                               const struct lco_spill_selection *victims,
                               unsigned local_size,
                               struct lco_ra_spill_round *round_out,
                               char *error, size_t error_size);

#endif
