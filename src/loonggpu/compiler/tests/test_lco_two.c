/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_ir.h"
#include "lco_pack.h"
#include "lco_test_util.h"

#include <stdlib.h>

void
test_split_two_address_refused(void)
{
   char error[160];
   struct lg200_instruction encoding;

   struct lco_instr *bitset_mismatch = lco_instr_create(LCO_OPCODE_S_BITSET1_B32);
   expect(bitset_mismatch &&
              lco_instr_set_def(bitset_mismatch, 0, lco_fixed(LCO_REG_SGPR, 4)) &&
              lco_instr_set_src(bitset_mismatch, 0, lco_fixed(LCO_REG_SGPR, 5)) &&
              lco_instr_set_src(bitset_mismatch, 1, lco_fixed(LCO_REG_SGPR, 6)) &&
              !lco_pack_instruction(bitset_mismatch, &encoding, error,
                                    sizeof(error)),
          "two-address bit-set rejects a split destination and source");
   free(bitset_mismatch);
}

void
test_rd8_scalar_word(void)
{
   char error[160];
   struct lg200_instruction encoding;

   /* RD8 names a word in scalar storage. Each lane reads its own bit. */
   struct lco_instr *uniform_gate = lco_instr_create(LCO_OPCODE_V_ADDC_U32);
   expect(uniform_gate &&
              lco_instr_set_def(uniform_gate, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
              lco_instr_set_src(uniform_gate, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
              lco_instr_set_src(uniform_gate, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
              lco_instr_set_src(uniform_gate, 2, lco_fixed(LCO_REG_SGPR, 5)) &&
              lco_pack_instruction(uniform_gate, &encoding, error,
                                    sizeof(error)),
          "RD8 accepts a bitmap in an ordinary SGPR");
   free(uniform_gate);
}
