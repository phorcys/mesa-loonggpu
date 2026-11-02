/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_RA_CONVEX_H
#define LCO_RA_CONVEX_H

#include "lco_ir.h"

#include <stdbool.h>
#include <stddef.h>

/* Restricted full-interval allocator.
 *
 * One convex interval per temporary, allocated with the linear-scan module and
 * rewritten to fixed operands.  It refuses loops, tuples, two-address forms and
 * descriptor windows rather than guessing at them.  It is not part of the
 * default compile pipeline; the tests call it directly. */
bool lco_assign_registers_convex(struct lco_program *program,
                                 unsigned *num_sgprs, unsigned *num_vgprs,
                                 char *error, size_t error_size);

#endif
