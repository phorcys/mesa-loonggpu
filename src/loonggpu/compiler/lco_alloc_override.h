/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_ALLOC_OVERRIDE_H
#define LCO_ALLOC_OVERRIDE_H

#include "lco_alloc.h"

/* Redirect a translation unit's allocation calls to the accounted wrappers.
 * Include this after the system headers and never in a header that Mesa code
 * outside the LCO compiler includes. */
#define malloc(size) lco_malloc(size)
#define calloc(count, size) lco_calloc(count, size)
#define realloc(ptr, size) lco_realloc(ptr, size)
#define free(ptr) lco_free(ptr)

#endif
