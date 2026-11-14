/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_WAIT_MODEL_H
#define LCO_WAIT_MODEL_H

#include "lco_ir.h"
#include "lco_wait_class.h"

#include <stdint.h>

/* Dirty-class model.  A producer marks its class dirty; a check drains only
 * the classes in its domain, so a scalar-domain check intentionally leaves
 * vector memory pending for a later check. */
struct lco_wait_model {
   uint8_t pending;
};

void lco_wait_model_init(struct lco_wait_model *model);
void lco_wait_model_producer(struct lco_wait_model *model, uint8_t producer_class);
void lco_wait_model_producer_format(struct lco_wait_model *model,
                                    enum lco_format format);
void lco_wait_model_check(struct lco_wait_model *model, uint8_t domain);
uint8_t lco_wait_model_pending(const struct lco_wait_model *model);
bool lco_wait_model_consumer_ready(const struct lco_wait_model *model,
                                   uint8_t producer_class);

enum lco_pending_work {
   LCO_PENDING_ALL,
   LCO_PENDING_WRITES,
   LCO_PENDING_SPILL_WRITES,
};

struct lco_block_wait_state {
   uint8_t in, out;
};

/* Reaching domains on each edge, including back edges. Release with lco_free(). */
bool lco_wait_model_compute_cfg(const struct lco_program *program,
                                enum lco_pending_work work, struct lco_block_wait_state **pending);

/* Block-local consumer check: every use of a wait-class producer's temporary
 * must follow a check whose domain drained that class.  A diagnostic: the
 * caller decides whether to run it on the default path. */
bool lco_wait_model_validate_block(const struct lco_program *program,
                                   size_t block, char *error,
                                   size_t error_size);

/* Program form: the same consumer check started from the may-pending entry
 * state of every block, so a class left dirty by a predecessor is visible.
 * Subsumes the block form for blocks that have predecessors; the caller
 * decides whether to run it. */
bool lco_wait_model_validate_program(const struct lco_program *program,
                                     bool *resource_failure, char *error,
                                     size_t error_size);

#endif
