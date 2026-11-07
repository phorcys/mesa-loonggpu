/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_DISASM_H
#define LCO_DISASM_H

#include "lco_opcodes.h"

#include <stddef.h>
#include <stdio.h>

/* The packer knows the row it emitted even when two formats overlap. */
void
lco_disasm_row(enum lg200_opcode opcode,
               const struct lg200_instruction *instruction, FILE *fp);

/* Producer-aware dump identifies the reserved bits explicitly set by this variant. */
void lco_disasm_packed(enum lco_opcode opcode, const struct lg200_instruction *word, FILE *fp);

/* Without a format, report every matching reading of an ambiguous word. */
void
lco_disasm_instruction(const struct lg200_instruction *instruction, FILE *fp);

/* The same text in a caller buffer.  Returns the length of the line, like
 * snprintf: a result >= size means it was truncated.  Never writes outside
 * [buffer, buffer + size). */
size_t
lco_disasm_text(const struct lg200_instruction *instruction, char *buffer,
                size_t size);

#endif /* LCO_DISASM_H */
