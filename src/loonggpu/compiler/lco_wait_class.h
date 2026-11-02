/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_WAIT_CLASS_H
#define LCO_WAIT_CLASS_H

#include "lco_opcodes.h"

#include <stdint.h>

/* Wait-producer class: bit 0 scalar/kernel, bit 1 vector load, bit 2 vector
 * store, bit 3 shared.  0 means the class is not established. */
uint8_t lco_check_class_for_format(enum lco_format format);

#endif
