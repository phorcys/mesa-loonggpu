/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_pack_internal.h"

/* Interpolation encodings. */
bool
lco_pack_interp(const struct lco_instr *instr,
      const struct lco_opcode_info *info,
      struct lg200_instruction *instruction, char *error,
      size_t error_size)
{
   uint32_t a = 0, b = 0, c = 0, d = 0, e = 0;
   switch (info->format) {
   case LCO_FORMAT_V_INTERP_1_F32:
      if (!lco_pack_reg(&instr->defs[0], LCO_REG_VGPR, &a) ||
          !lco_pack_reg(&instr->srcs[0], LCO_REG_VGPR, &b) ||
          !lco_pack_reg(&instr->srcs[1], LCO_REG_VGPR, &c))
         return lco_pack_error(error, error_size,
                               "%s requires 8-bit VGPR operands", info->name);
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(GJ11, UINT32_C(0x100) | b);
      LCO_PACK_FIELD(GK11, UINT32_C(0x100) | c);
      break;
   case LCO_FORMAT_V_INTERP_2_F32:
      if (!lco_pack_reg(&instr->srcs[0], LCO_REG_VGPR, &a) ||
          !lco_pack_reg(&instr->srcs[1], LCO_REG_VGPR, &b) ||
          !lco_pack_reg(&instr->srcs[2], LCO_REG_VGPR, &c))
         return lco_pack_error(error, error_size,
                               "%s requires 8-bit VGPR operands", info->name);
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(GJ11, UINT32_C(0x100) | b);
      LCO_PACK_FIELD(GK11, UINT32_C(0x100) | c);
      break;
   case LCO_FORMAT_V_INTERP_MOV_B32:
      if (!lco_pack_reg(&instr->srcs[0], LCO_REG_VGPR, &a) ||
          !lco_pack_reg(&instr->srcs[1], LCO_REG_SGPR, &b) ||
          !lco_pack_reg(&instr->srcs[2], LCO_REG_VGPR, &c) || a != c)
         return lco_pack_error(
            error, error_size,
            "%s requires an in-place VGPR coefficient and an 8-bit SGPR selector",
            info->name);
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(GJ11, b);
      LCO_PACK_FIELD(GK11, UINT32_C(0x100) | c);
      break;
   default:
      return false;
   }
   return true;
}
