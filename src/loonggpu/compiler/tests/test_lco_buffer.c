/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_ir.h"
#include "lco_pack.h"
#include "lco_test_util.h"

#include <stdlib.h>

void
test_buffer_atomic_operand_refusals(void)
{
   char error[160];
   struct lg200_instruction encoding;
   struct lco_instr *bad = lco_instr_create(LCO_OPCODE_ATOMIC_V_BUFF_ADD_I32);
   expect(bad && lco_instr_set_def(bad, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(bad, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(bad, 1, lco_fixed(LCO_REG_SGPR, 0)) &&
             lco_instr_set_src(bad, 2, lco_fixed(LCO_REG_SGPR, 1)) &&
             lco_instr_set_src(bad, 3, lco_fixed(LCO_REG_SGPR, 2)) &&
             lco_instr_set_src(bad, 4, lco_fixed(LCO_REG_SGPR, 4)) &&
             lco_instr_set_src(bad, 5, lco_fixed(LCO_REG_SGPR, 6)) &&
             lco_instr_set_src(bad, 6, lco_constant(0)) &&
             !lco_pack_instruction(bad, &encoding, error, sizeof(error)),
          "buffer atomics reject a split descriptor tuple");
   free(bad);

   bad = lco_instr_create(LCO_OPCODE_ATOMIC_V_BUFF_ADD_I32);
   expect(bad && lco_instr_set_def(bad, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(bad, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(bad, 1, lco_fixed(LCO_REG_SGPR, 0)) &&
             lco_instr_set_src(bad, 2, lco_fixed(LCO_REG_SGPR, 1)) &&
             lco_instr_set_src(bad, 3, lco_fixed(LCO_REG_SGPR, 2)) &&
             lco_instr_set_src(bad, 4, lco_fixed(LCO_REG_SGPR, 3)) &&
             lco_instr_set_src(bad, 5, lco_fixed(LCO_REG_SGPR, 6)) &&
             lco_instr_set_src(bad, 6, lco_constant(0x1000)) &&
             !lco_pack_instruction(bad, &encoding, error, sizeof(error)),
          "buffer atomics reject an out-of-range UO12");
   free(bad);
}
