/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_DISASM_H
#define LCO_DISASM_H

#include "lg200_isa.h"

#include <stdio.h>

/* Final-assembly view of an encoded LG200 instruction: the unique opcode
 * mnemonic followed by every field the opcode defines, as name=value in
 * instruction order.  Field values print raw; the operand encodings for each
 * field are defined by the ISA. */
void
lco_disasm_instruction(const struct lg200_instruction *instruction, FILE *fp);

#endif /* LCO_DISASM_H */
