/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_pack_internal.h"

/* Scalar ALU encodings. */
bool
lco_pack_scalar_alu(const struct lco_instr *instr,
      const struct lco_opcode_info *info,
      struct lg200_instruction *instruction, char *error,
      size_t error_size)
{
   uint32_t a = 0, b = 0, c = 0, d = 0, e = 0;
   switch (info->format) {
   case LCO_FORMAT_SOP1:
      if (!lco_pack_sop_selector(&instr->defs[0], &a) ||
          !lco_pack_sop_selector(&instr->srcs[0], &b))
         return lco_pack_error(error, error_size,
                               "%s requires an SGPR or the p0 execution mask",
                               info->name);
      LCO_PACK_FIELD(RD8, a);
      LCO_PACK_FIELD(GJ8, b);
      break;
   case LCO_FORMAT_SOP2:
      if (!lco_pack_sop_selector(&instr->defs[0], &a) ||
          !lco_pack_sop_selector(&instr->srcs[0], &b) ||
          !lco_pack_sop_selector(&instr->srcs[1], &c))
         return lco_pack_error(error, error_size,
                               "%s requires scalar register operands",
                               info->name);
      LCO_PACK_FIELD(RD8, a);
      LCO_PACK_FIELD(GJ8, b);
      LCO_PACK_FIELD(RK8, c);
      break;
   case LCO_FORMAT_SOP3:
      if (!lco_pack_sop_selector(&instr->defs[0], &a) ||
          !lco_pack_sop_selector(&instr->srcs[0], &b) ||
          !lco_pack_sop_selector(&instr->srcs[1], &c) ||
          !lco_pack_sop_selector(&instr->srcs[2], &d))
         return lco_pack_error(error, error_size,
                               "%s requires scalar or inline operands",
                               info->name);
      LCO_PACK_FIELD(RD8, a);
      LCO_PACK_FIELD(GJ8, b);
      LCO_PACK_FIELD(RK8, c);
      LCO_PACK_FIELD(RA8, d);
      break;
   case LCO_FORMAT_SOP_IMM_B32:
      if (!lco_pack_sop_selector(&instr->defs[0], &a) ||
          instr->srcs[0].kind != LCO_INDEX_CONSTANT ||
          instr->srcs[0].modifiers)
         return lco_pack_error(error, error_size,
                               "%s requires a scalar destination and 32-bit immediate",
                               info->name);
      LCO_PACK_FIELD(RD8, a);
      LCO_PACK_FIELD(IJ32, instr->srcs[0].value);
      break;
   case LCO_FORMAT_SOP_IMM_BINARY:
      if (!lco_pack_reg(&instr->defs[0], LCO_REG_SGPR, &a) ||
          !lco_pack_reg(&instr->srcs[0], LCO_REG_SGPR, &b) ||
          instr->srcs[1].kind != LCO_INDEX_CONSTANT ||
          instr->srcs[1].modifiers)
         return lco_pack_error(
            error, error_size,
            "%s requires an SGPR destination/source and a 32-bit immediate",
            info->name);
      LCO_PACK_FIELD(RD8, a);
      LCO_PACK_FIELD(RJ8, b);
      LCO_PACK_FIELD(IK32, instr->srcs[1].value);
      break;
   case LCO_FORMAT_SOP_IMM_COMPARE:
      if (!lco_pack_reg(&instr->defs[0], LCO_REG_SCC, &a) || a != LCO_SCC_REGISTER ||
          !lco_pack_reg(&instr->srcs[0], LCO_REG_SGPR, &b) ||
          instr->srcs[1].kind != LCO_INDEX_CONSTANT ||
          instr->srcs[1].modifiers)
         return lco_pack_error(
            error, error_size,
            "%s requires SCC, an SGPR source, and a 32-bit immediate",
            info->name);
      LCO_PACK_FIELD(RJ8, b);
      LCO_PACK_FIELD(IK32, instr->srcs[1].value);
      break;
   default:
      return false;
   }
   return true;
}

/* Two-address encodings. */
bool
lco_pack_two_address(const struct lco_instr *instr,
      const struct lco_opcode_info *info,
      struct lg200_instruction *instruction, char *error,
      size_t error_size)
{
   uint32_t a = 0, b = 0, c = 0, d = 0, e = 0;
   switch (info->format) {
    case LCO_FORMAT_SOP2_TWO_ADDRESS:
       if (!lco_pack_sop_selector(&instr->srcs[0], &b) ||
           !lco_pack_reg(&instr->defs[0], LCO_REG_SGPR, &a) ||
           !lco_pack_reg(&instr->srcs[1], LCO_REG_SGPR, &c) || a != c)
          return lco_pack_error(
             error, error_size,
             "%s requires a bit source and a two-address SGPR operand",
             info->name);
       LCO_PACK_FIELD(GJ8, b);
       LCO_PACK_FIELD(RD8, a);
       break;
    case LCO_FORMAT_VOP2_TWO_ADDRESS:
       if (!lco_pack_reg(&instr->defs[0], LCO_REG_VGPR, &a) ||
           !lco_pack_vop_selector(&instr->srcs[0], &b) ||
           !lco_pack_vop_selector(&instr->srcs[1], &c) ||
           !lco_pack_reg(&instr->srcs[2], LCO_REG_VGPR, &d) || a != d)
          return lco_pack_error(
             error, error_size,
             "%s requires a two-address VGPR addend", info->name);
       LCO_PACK_FIELD(VD8, a);
       LCO_PACK_FIELD(GJ11, b);
       LCO_PACK_FIELD(GK11, c);
       break;
    case LCO_FORMAT_VOP_IMM_TWO_ADDRESS:
       if (!lco_pack_reg(&instr->defs[0], LCO_REG_VGPR, &a) ||
           !lco_pack_reg(&instr->srcs[0], LCO_REG_VGPR, &b) ||
           instr->srcs[1].kind != LCO_INDEX_CONSTANT ||
           instr->srcs[1].modifiers ||
           !lco_pack_reg(&instr->srcs[2], LCO_REG_VGPR, &d) || a != d)
          return lco_pack_error(
             error, error_size,
             "%s requires a VGPR source, immediate, and two-address addend",
             info->name);
       LCO_PACK_FIELD(VJ8, b);
       LCO_PACK_FIELD(IK32, instr->srcs[1].value);
       LCO_PACK_FIELD(VD8, a);
       break;
   default:
      return false;
   }
   return true;
}

/* Scalar load encodings. */
bool
lco_pack_scalar_load(const struct lco_instr *instr,
      const struct lco_opcode_info *info,
      struct lg200_instruction *instruction, char *error,
      size_t error_size)
{
   uint32_t a = 0, b = 0, c = 0, d = 0, e = 0;
   switch (info->format) {
   case LCO_FORMAT_PREFIX_TP4:
      if (instr->srcs[0].kind != LCO_INDEX_CONSTANT)
         return lco_pack_error(error, error_size,
                               "%s requires a 32-bit lane selector",
                               info->name);
      LCO_PACK_FIELD(IJ32, instr->srcs[0].value);
      break;
   case LCO_FORMAT_LOAD_S_FLAT_W4:
      if (!lco_pack_aligned_consecutive(instr->defs, 4, 4, LCO_REG_SGPR,
                                        &a) ||
          !lco_pack_aligned_consecutive(instr->srcs, 2, 2, LCO_REG_SGPR,
                                        &b) ||
          !lco_pack_constant(&instr->srcs[2], LCO_SCALAR_MEMORY_OFFSET_MAX,
                             &c))
         return lco_pack_error(error, error_size,
                               "%s requires naturally aligned s[0:3]/s[addr:addr+1] and a 20-bit offset",
                               info->name);
      LCO_PACK_FIELD(RD8, a);
      LCO_PACK_FIELD(RJ8, b);
      LCO_PACK_FIELD(UO20, c);
      LCO_PACK_FIELD(GK8, UINT32_C(0x66));
      break;
   case LCO_FORMAT_LOAD_S_FLAT_W8:
      if (!lco_pack_aligned_consecutive(instr->defs, 8, 8, LCO_REG_SGPR,
                                        &a) ||
          !lco_pack_aligned_consecutive(instr->srcs, 2, 2, LCO_REG_SGPR,
                                        &b) ||
          !lco_pack_constant(&instr->srcs[2], LCO_SCALAR_MEMORY_OFFSET_MAX,
                             &c))
         return lco_pack_error(error, error_size,
                               "%s requires aligned s[0:7]/s[addr:addr+1] and a 20-bit offset",
                               info->name);
      LCO_PACK_FIELD(RD8, a);
      LCO_PACK_FIELD(RJ8, b);
      LCO_PACK_FIELD(UO20, c);
      LCO_PACK_FIELD(GK8, UINT32_C(0x66));
      break;
   case LCO_FORMAT_LOAD_S_BUFF:
      if (!((instr->num_defs == 1 &&
             lco_pack_reg(&instr->defs[0], LCO_REG_SGPR, &a)) ||
            (instr->num_defs > 1 &&
             lco_pack_aligned_consecutive(instr->defs, instr->num_defs,
                                          instr->num_defs, LCO_REG_SGPR,
                                          &a))) ||
          !lco_pack_aligned_consecutive(instr->srcs, 4, 4, LCO_REG_SGPR,
                                        &b) ||
          !lco_pack_constant(&instr->srcs[4], LCO_SCALAR_MEMORY_OFFSET_MAX,
                             &c))
         return lco_pack_error(error, error_size,
                               "%s requires a naturally aligned scalar destination group, descriptor group, and 20-bit offset",
                               info->name);
      LCO_PACK_FIELD(RD8, a);
      LCO_PACK_FIELD(RJ8, b);
      LCO_PACK_FIELD(UO20, c);
      LCO_PACK_FIELD(GK8, UINT32_C(0x66));
      break;
   default:
      return false;
   }
   return true;
}
