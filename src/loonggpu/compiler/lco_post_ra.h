/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_POST_RA_H
#define LCO_POST_RA_H

#include "lco_ir.h"

#include <stdbool.h>
#include <stddef.h>

/* Post-register-allocation cleanup.  Register allocation and SSA destruction
 * leave moves that no longer do anything: a parallel-copy lane that maps a
 * register to itself becomes a real move, and a block that ends with an
 * unconditional branch to the block that follows it in program order is a
 * fallthrough.  Both are pure deletions.  Returns false only on an internal
 * error. */
bool lco_post_ra_simplify(struct lco_program *program, bool optimize_copies,
                          char *error, size_t error_size);

#endif /* LCO_POST_RA_H */
