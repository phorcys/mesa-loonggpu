/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_ir.h"
#include "lco_pack.h"

#include "lg200_isa.h"

#include "lco_test_util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static struct lco_index
fixed(enum lco_reg_class reg_class, uint32_t value)
{
   return (struct lco_index){ .kind = LCO_INDEX_FIXED,
                              .reg_class = reg_class,
                              .value = value };
}

/* Pack one instruction of a layout with the given selector and return whether
 * the pack succeeded.  The instruction is otherwise identical between calls, so
 * the difference between two encodings is exactly the selector. */
static bool
pack_with_pj2(enum lco_opcode opcode, const struct lco_index *defs,
              unsigned ndefs, const struct lco_index *srcs, unsigned nsrcs,
              unsigned pj2, struct lg200_instruction *encoding, char *error,
              size_t error_size)
{
   struct lco_instr instr = {
      .opcode = opcode,
      .num_defs = ndefs,
      .num_srcs = nsrcs,
      .gate = lco_predicate(pj2),
   };
   for (unsigned d = 0; d < ndefs; ++d)
      instr.defs[d] = defs[d];
   for (unsigned s = 0; s < nsrcs; ++s)
      instr.srcs[s] = srcs[s];
   return lco_pack_instruction(&instr, encoding, error, error_size);
}

/* Refusals.  A selector is two bits wide, and a format without the field
 * cannot carry one at all. */
void
test_pj2_selector_refusals(void)
{
   const struct lco_index defs[] = { fixed(LCO_REG_VGPR, 0) };
   const struct lco_index srcs[] = { fixed(LCO_REG_VGPR, 1) };
   char error[160] = {0};
   struct lg200_instruction encoding = {0};

   expect(!pack_with_pj2(LCO_OPCODE_V_MOV_B32, defs, 1, srcs, 1, 4, &encoding,
                         error, sizeof(error)),
          "a selector wider than two bits is rejected");

   /* s_mov_b32 s0, s1: a scalar SOP1 form.  It has no PJ2 field, so it must
    * stay encodable with the zero selector and must refuse a non-zero one. */
   const struct lco_index scalar_defs[] = { fixed(LCO_REG_SGPR, 0) };
   const struct lco_index scalar_srcs[] = { fixed(LCO_REG_SGPR, 1) };
   error[0] = '\0';
   encoding = (struct lg200_instruction){0};
   expect(pack_with_pj2(LCO_OPCODE_S_MOV_B32, scalar_defs, 1, scalar_srcs, 1,
                        0, &encoding, error, sizeof(error)),
          "a format without PJ2 still packs with the zero selector");
   error[0] = '\0';
   encoding = (struct lg200_instruction){0};
   expect(!pack_with_pj2(LCO_OPCODE_S_MOV_B32, scalar_defs, 1, scalar_srcs, 1,
                         1, &encoding, error, sizeof(error)),
          "a format without PJ2 refuses a non-zero selector");
}
