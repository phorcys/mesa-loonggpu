/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_SCHEDULE_POST_RA_H
#define LCO_SCHEDULE_POST_RA_H

#include "lco_ir.h"

#include <stdbool.h>
#include <stddef.h>

/* ILP scheduling on the final code.
 *
 * The pre-allocation scheduler sinks loads toward their uses, because every
 * value it keeps alive costs a register and the file is finite.  After
 * allocation that trade is gone: the registers are fixed, so moving a load
 * *earlier* costs nothing and buys overlap - the load issues while the
 * instructions in front of its use run, and the wait that covers it is the one
 * the placement already put there.  This hoists each load to the earliest
 * legal point inside its region, the instructions between two waits.  Returns
 * false only on an internal error. */
bool lco_schedule_post_ra(struct lco_program *program, char *error,
                          size_t error_size);

#endif /* LCO_SCHEDULE_POST_RA_H */