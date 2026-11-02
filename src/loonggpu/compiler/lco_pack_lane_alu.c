/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_pack_internal.h"

bool
lco_pack_lane_alu(const struct lco_instr *instr,
      const struct lco_opcode_info *info,
      struct lg200_instruction *instruction, char *error,
      size_t error_size)
{
   uint32_t a = 0, b = 0, c = 0, d = 0, e = 0;
   switch (info->format) {
   case LCO_FORMAT_VOP0:
      if (!lco_pack_reg(&instr->defs[0], LCO_REG_VGPR, &a))
         return lco_pack_error(error, error_size,
                               "%s requires an 8-bit VGPR destination",
                               info->name);
      /* The PS tuple carries zero-selector and predicate seed bits that are
       * not printed as operands. */
      LCO_PACK_FIELD(VD8, a);
      break;
   case LCO_FORMAT_VOP1:
      if (!lco_pack_reg(&instr->defs[0], LCO_REG_VGPR, &a) ||
          !lco_pack_vop_selector(&instr->srcs[0], &b)) {
         return lco_pack_error(error, error_size,
                               "%s requires an 8-bit VGPR destination and VOP source",
                               info->name);
      }
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(GJ11, b);
      break;
   case LCO_FORMAT_VOP1_SGPR_DST:
      if (!lco_pack_reg(&instr->defs[0], LCO_REG_SGPR, &a) ||
          !lco_pack_reg(&instr->srcs[0], LCO_REG_VGPR, &b))
         return lco_pack_error(
            error, error_size,
            "%s requires an 8-bit SGPR destination and VGPR source",
            info->name);
      /* HI[3] belongs to the PS form's canonical predicate/ignored-bit
       * pattern. */
      b |= UINT32_C(0x100);
      LCO_PACK_FIELD(RD8, a);
      LCO_PACK_FIELD(GJ11, b);
      break;
   case LCO_FORMAT_VOP2:
      if (!lco_pack_reg(&instr->defs[0], LCO_REG_VGPR, &a))
         return lco_pack_error(error, error_size,
                               "%s destination is not an 8-bit VGPR (class %u reg %u)",
                               info->name, instr->defs[0].reg_class,
                               instr->defs[0].value);
      if (!lco_pack_vop_selector(&instr->srcs[0], &b))
         return lco_pack_error(error, error_size,
                               "%s source 0 is not a VOP selector (class %u reg %u kind %u)",
                               info->name, instr->srcs[0].reg_class,
                               instr->srcs[0].value, instr->srcs[0].kind);
      if (!lco_pack_vop_selector(&instr->srcs[1], &c))
         return lco_pack_error(error, error_size,
                               "%s source 1 is not a VOP selector (class %u reg %u kind %u)",
                               info->name, instr->srcs[1].reg_class,
                               instr->srcs[1].value, instr->srcs[1].kind);
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(GJ11, b);
      LCO_PACK_FIELD(GK11, c);
      /* The dot-product rows carry a fourth, unnamed source in LO[23:16]:
       * the hardware adds the scalar register it selects to the result, and
       * template 0 names s0.  The row describes no field for it, so clearing
       * the bits pins the selector to s0, which the compute entry zeroes
       * (lco_emit_dp4a_zero_slot) and the allocator keeps out of every
       * temporary (lco_ra_init_pools). */
      switch (instr->opcode) {
      case LCO_OPCODE_V_DP4A_I8_I8_I32:
      case LCO_OPCODE_V_DP4A_I8_U8_I32:
      case LCO_OPCODE_V_DP4A_U8_I8_I32:
      case LCO_OPCODE_V_DP4A_U8_U8_I32:
         instruction->inst_lo &= ~(UINT32_C(0xff) << 16);
         break;
      default:
         break;
      }
      break;
   case LCO_FORMAT_VOP2_CARRY:
      if (!lco_pack_reg(&instr->defs[0], LCO_REG_VGPR, &a) ||
          !lco_pack_reg(&instr->defs[1], LCO_REG_LANE_MASK, &b) ||
          !lco_pack_vop_selector(&instr->srcs[0], &c) ||
          !lco_pack_vop_selector(&instr->srcs[1], &d))
         return lco_pack_error(error, error_size,
                               "%s requires 8-bit VGPR/lane-mask operands"
                               " (d0=%d/%u d1=%d/%u s0=%d/%u s1=%d/%u)",
                               info->name,
                               (int)instr->defs[0].kind, instr->defs[0].value,
                               (int)instr->defs[1].kind, instr->defs[1].value,
                               (int)instr->srcs[0].kind, instr->srcs[0].value,
                               (int)instr->srcs[1].kind, instr->srcs[1].value);
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(X0_8, b);
      LCO_PACK_FIELD(GJ11, c);
      LCO_PACK_FIELD(GK11, d);
      break;
   case LCO_FORMAT_VOP2_CARRY_IN:
      /* The same four-register layout, but LO[23:16] (X0_8) is the carry gate
       * operand rather than a side output.  The gate is a lane mask, so it
       * packs through the ordinary VOP selector path, exactly like the compare
       * form's condition destination. */
      if (!lco_pack_reg(&instr->defs[0], LCO_REG_VGPR, &a) ||
          !lco_pack_vop_selector(&instr->srcs[0], &b) ||
          !lco_pack_vop_selector(&instr->srcs[1], &c) ||
          instr->srcs[2].reg_class != LCO_REG_LANE_MASK ||
          !lco_pack_vop_selector(&instr->srcs[2], &d))
         return lco_pack_error(error, error_size,
                               "%s requires an 8-bit VGPR destination, two VOP"
                               " sources and a lane-mask carry gate"
                               " (d0=%d/%u s0=%d/%u s1=%d/%u s2=%d/%d/%u)",
                               info->name,
                               (int)instr->defs[0].kind, instr->defs[0].value,
                               (int)instr->srcs[0].kind, instr->srcs[0].value,
                               (int)instr->srcs[1].kind, instr->srcs[1].value,
                               (int)instr->srcs[2].kind,
                               (int)instr->srcs[2].reg_class,
                               instr->srcs[2].value);
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(GJ11, b);
      LCO_PACK_FIELD(GK11, c);
      LCO_PACK_FIELD(X0_8, d);
      break;
   case LCO_FORMAT_VOP2_COMPARE:
      /* An SGPR destination materializes the 32-bit lane mask (the native
       * ballot); a lane-mask register is the ordinary predicate form. */
      if (!(instr->defs[0].reg_class == LCO_REG_SGPR
               ? lco_pack_reg(&instr->defs[0], LCO_REG_SGPR, &a)
               : lco_pack_reg(&instr->defs[0], LCO_REG_LANE_MASK, &a)) ||
          !lco_pack_vop_selector(&instr->srcs[0], &b) ||
          !lco_pack_vop_selector(&instr->srcs[1], &c))
         return lco_pack_error(error, error_size,
                               "%s requires 8-bit lane-mask/SGPR and VOP operands",
                               info->name);
      LCO_PACK_FIELD(RD8, a);
      LCO_PACK_FIELD(GJ11, b);
      LCO_PACK_FIELD(GK11, c);
      break;
   case LCO_FORMAT_VOP3:
      if (!lco_pack_reg(&instr->defs[0], LCO_REG_VGPR, &a) ||
          !lco_pack_vop_selector(&instr->srcs[0], &b) ||
          !lco_pack_vop_selector(&instr->srcs[1], &c) ||
          !lco_pack_vop_selector(&instr->srcs[2], &d))
         return lco_pack_error(error, error_size,
                               "%s requires an 8-bit VGPR destination and three VOP sources",
                               info->name);
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(GJ11, b);
      LCO_PACK_FIELD(GK11, c);
      LCO_PACK_FIELD(GA11, d);
      break;
    case LCO_FORMAT_VOP3_SELECT:
       if (!lco_pack_reg(&instr->defs[0], LCO_REG_VGPR, &a) ||
           !lco_pack_vop_selector(&instr->srcs[0], &b) ||
           !lco_pack_vop_selector(&instr->srcs[1], &c) ||
           !lco_pack_reg(&instr->srcs[2], LCO_REG_LANE_MASK, &d))
          return lco_pack_error(error, error_size,
                                "%s requires 8-bit VGPR/lane-mask operands "
                                "(d0=%d/%d/%u s0=%d/%d/%u s1=%d/%d/%u "
                                "s2=%d/%d/%u)",
                                info->name, (int)instr->defs[0].kind,
                                (int)instr->defs[0].reg_class,
                                instr->defs[0].value,
                                (int)instr->srcs[0].kind,
                                (int)instr->srcs[0].reg_class,
                                instr->srcs[0].value,
                                (int)instr->srcs[1].kind,
                                (int)instr->srcs[1].reg_class,
                                instr->srcs[1].value,
                                (int)instr->srcs[2].kind,
                                (int)instr->srcs[2].reg_class,
                                instr->srcs[2].value);
       LCO_PACK_FIELD(VD8, a);
       LCO_PACK_FIELD(GJ11, b);
       LCO_PACK_FIELD(GK11, c);
       LCO_PACK_FIELD(GA11, d);
       break;
    case LCO_FORMAT_VOP1_WIDE:
       if (!lco_pack_aligned_consecutive(instr->defs, 2, 2, LCO_REG_VGPR,
                                         &a) ||
           !lco_pack_wide_selector(instr->srcs, &b))
          return lco_pack_error(
             error, error_size,
             "%s requires aligned VGPR pair operands", info->name);
       LCO_PACK_FIELD(VD8, a);
       LCO_PACK_FIELD(GJ11, b);
       break;
    case LCO_FORMAT_VOP1_WIDE_DST:
       if (!lco_pack_aligned_consecutive(instr->defs, 2, 2, LCO_REG_VGPR,
                                         &a) ||
           !lco_pack_vop_selector(&instr->srcs[0], &b))
          return lco_pack_error(
             error, error_size,
             "%s requires an aligned VGPR pair destination and one VOP source",
             info->name);
       LCO_PACK_FIELD(VD8, a);
       LCO_PACK_FIELD(GJ11, b);
       break;
    case LCO_FORMAT_VOP1_WIDE_SRC:
       if (!lco_pack_reg(&instr->defs[0], LCO_REG_VGPR, &a) ||
           !lco_pack_wide_selector(instr->srcs, &b))
          return lco_pack_error(
             error, error_size,
             "%s requires a VGPR destination and an aligned VGPR pair source",
             info->name);
       LCO_PACK_FIELD(VD8, a);
       LCO_PACK_FIELD(GJ11, b);
       break;
    case LCO_FORMAT_VOP2_WIDE:
       if (!lco_pack_aligned_consecutive(instr->defs, 2, 2, LCO_REG_VGPR,
                                         &a) ||
           !lco_pack_wide_selector(instr->srcs, &b) ||
           !lco_pack_wide_selector(instr->srcs + 2, &c))
          return lco_pack_error(
             error, error_size,
             "%s requires aligned VGPR pair operands", info->name);
       LCO_PACK_FIELD(VD8, a);
       LCO_PACK_FIELD(GJ11, b);
       LCO_PACK_FIELD(GK11, c);
       break;
    case LCO_FORMAT_VOP2_WIDE_MIXED:
       if (!lco_pack_aligned_consecutive(instr->defs, 2, 2, LCO_REG_VGPR,
                                         &a) ||
           !lco_pack_wide_selector(instr->srcs, &b) ||
           !lco_pack_vop_selector(&instr->srcs[2], &c))
          return lco_pack_error(
             error, error_size,
             "%s requires an aligned VGPR pair value, a single count, "
             "and a pair result", info->name);
       LCO_PACK_FIELD(VD8, a);
       LCO_PACK_FIELD(GJ11, b);
       LCO_PACK_FIELD(GK11, c);
       break;
    case LCO_FORMAT_VOP3_WIDE:
       if (!lco_pack_aligned_consecutive(instr->defs, 2, 2, LCO_REG_VGPR,
                                         &a) ||
           !lco_pack_wide_selector(instr->srcs, &b) ||
           !lco_pack_wide_selector(instr->srcs + 2, &c) ||
           !lco_pack_wide_selector(instr->srcs + 4, &d))
          return lco_pack_error(
             error, error_size,
             "%s requires aligned VGPR pair operands", info->name);
       LCO_PACK_FIELD(VD8, a);
       LCO_PACK_FIELD(GJ11, b);
       LCO_PACK_FIELD(GK11, c);
       LCO_PACK_FIELD(GA11, d);
       break;
     case LCO_FORMAT_VOP2_WIDE_COMPARE:
       if (!lco_pack_reg(&instr->defs[0], LCO_REG_LANE_MASK, &a) ||
            !lco_pack_wide_selector(instr->srcs, &b) ||
            !lco_pack_wide_selector(instr->srcs + 2, &c))
          return lco_pack_error(
             error, error_size,
             "%s requires a lane-mask result and aligned VGPR pair sources",
             info->name);
       LCO_PACK_FIELD(RD8, a);
       LCO_PACK_FIELD(GJ11, b);
       LCO_PACK_FIELD(GK11, c);
       break;
    case LCO_FORMAT_VOP_IMM_B32:
      if (!lco_pack_reg(&instr->defs[0], LCO_REG_VGPR, &a) ||
          instr->srcs[0].kind != LCO_INDEX_CONSTANT)
         return lco_pack_error(error, error_size,
                               "%s requires an 8-bit VGPR and 32-bit immediate",
                               info->name);
      /* The literal selector bits are neither fields nor modifiers. */
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(IJ32, instr->srcs[0].value);
      break;
   case LCO_FORMAT_VOP_IMM_BINARY:
      if (!lco_pack_reg(&instr->defs[0], LCO_REG_VGPR, &a) ||
          !lco_pack_reg(&instr->srcs[0], LCO_REG_VGPR, &b) ||
          instr->srcs[1].kind != LCO_INDEX_CONSTANT ||
          instr->srcs[1].modifiers)
         return lco_pack_error(
            error, error_size,
            "%s requires a VGPR destination/source and a 32-bit immediate",
            info->name);
      /* The literal routing bits (HI[30,28]) are format-wide. */
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(VJ8, b);
      LCO_PACK_FIELD(IK32, instr->srcs[1].value);
      break;
   case LCO_FORMAT_VOP_IMM_COMPARE:
      if (!lco_pack_reg(&instr->defs[0], LCO_REG_LANE_MASK, &a) ||
          !lco_pack_reg(&instr->srcs[0], LCO_REG_VGPR, &b) ||
          instr->srcs[1].kind != LCO_INDEX_CONSTANT ||
          instr->srcs[1].modifiers)
         return lco_pack_error(
            error, error_size,
            "%s requires a lane-mask result, VGPR source, and 32-bit immediate",
            info->name);
      LCO_PACK_FIELD(RD8, a);
      LCO_PACK_FIELD(VJ8, b);
      LCO_PACK_FIELD(IK32, instr->srcs[1].value);
      break;
   default:
      return false;
   }
   return true;
}
