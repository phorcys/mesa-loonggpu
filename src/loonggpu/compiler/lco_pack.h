/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_PACK_H
#define LCO_PACK_H

#include "lg200_isa.h"

#include <stdbool.h>
#include <stddef.h>

struct lco_instr;

enum { LCO_INSTRUCTION_DWORDS = 2 };

bool lco_pack_instruction(const struct lco_instr *instr,
                          struct lg200_instruction *instruction, char *error,
                          size_t error_size);

#endif
