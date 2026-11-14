/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_pack_internal.h"

/* SIO, emit and stream encodings. */
bool
lco_pack_sio(const struct lco_instr *instr,
      const struct lco_opcode_info *info,
      struct lg200_instruction *instruction, char *error,
      size_t error_size)
{
   uint32_t a = 0, b = 0, c = 0, d = 0, e = 0;
   switch (info->format) {
   case LCO_FORMAT_SIOWRROT_IMM_C4:
      if (!lco_pack_aligned_consecutive(instr->srcs, 4, 4, LCO_REG_VGPR,
                                        &a) ||
          !lco_pack_constant(&instr->srcs[4], 1, &b) ||
          !lco_pack_constant(&instr->srcs[5], 0xfff, &c) ||
          !lco_pack_constant(&instr->srcs[6], UINT16_MAX, &d) ||
          instr->srcs[7].kind != LCO_INDEX_CONSTANT ||
          /* M.chan12 is a 12-bit field. */
          instr->srcs[7].value > 0xfff)
         return lco_pack_error(error, error_size,
                               "%s requires four aligned VGPRs and a 12-bit "
                               "SIO selector (srcs[7] must not exceed 0xfff)",
                               info->name);
      /* The SIO id and channel number are modifier fields of the encoding,
       * not operands: the instruction selects a stream window, it does not
       * read a value from one. */
      LCO_PACK_FIELD(VJ8, a);
      LCO_PACK_FIELD(M_SIOID1, b);
      LCO_PACK_FIELD(M_CHANNUM12, c);
      LCO_PACK_FIELD(IK16, d);
      LCO_PACK_FIELD(M_CHAN12, instr->srcs[7].value);
      break;
   case LCO_FORMAT_SIORDROT_ID_C4:
      if (!lco_pack_aligned_consecutive(instr->defs, 4, 4, LCO_REG_VGPR,
                                        &a) ||
          !lco_pack_reg(&instr->srcs[0], LCO_REG_VGPR, &b) ||
          !lco_pack_reg(&instr->srcs[1], LCO_REG_VGPR, &c) ||
          !lco_pack_constant(&instr->srcs[2], UINT16_MAX, &d))
         return lco_pack_error(
            error, error_size,
            "%s requires aligned vec4 results, two VGPR IDs and a 16-bit offset",
            info->name);
      uint32_t e;
      if (!lco_pack_constant(&instr->srcs[3], 0xfff, &e))
         return lco_pack_error(error, error_size,
                               "%s channum exceeds the reviewed field",
                               info->name);
      /* The SIO selector and rotate window are format-wide mode bits, not
       * operand fields. */
      LCO_PACK_FIELD(VJ8, a);
      LCO_PACK_FIELD(VA8, b);
      LCO_PACK_FIELD(VK8, c);
      LCO_PACK_FIELD(IA16, d);
      LCO_PACK_FIELD(M_CHANNUM12, e);
      LCO_PACK_FIELD(M_SIOID1, 0);
      break;
   case LCO_FORMAT_SIOWRROT:
      if (!lco_pack_reg(&instr->srcs[0], LCO_REG_VGPR, &a) ||
          !lco_pack_constant(&instr->srcs[1], 1, &b) ||
          !lco_pack_constant(&instr->srcs[2], 0xfff, &c) ||
          !lco_pack_constant(&instr->srcs[3], UINT16_MAX, &d) ||
          !lco_pack_constant(&instr->srcs[4], UINT8_MAX, &a))
         return lco_pack_error(
            error, error_size,
            "%s operands exceed the reviewed fields", info->name);
      /* The rotate window and the SIO selector are format-wide mode bits,
       * not operand fields.  The data source goes in VJ8 and the channel
       * slot in VK8, the inverse of the immediate SIO form. */
      LCO_PACK_FIELD(VK8, instr->srcs[4].value);
      LCO_PACK_FIELD(M_SIOID1, b);
      LCO_PACK_FIELD(M_CHANNUM12, c);
      LCO_PACK_FIELD(IA16, d);
      LCO_PACK_FIELD(VJ8, instr->srcs[0].value);
      break;
   case LCO_FORMAT_V_EMIT2:
   case LCO_FORMAT_V_EMIT3:
      if (!lco_pack_vop_selector(&instr->srcs[0], &a) ||
          !lco_pack_reg(&instr->srcs[1], LCO_REG_SGPR, &b))
         return lco_pack_error(
            error, error_size,
            "%s requires a VGPR index selector, an SGPR primitive id, and a chunk size",
            info->name);
      /* GK is an 11-bit VOP selector, while VJ is an 8-bit raw field.  The
       * second source is either a physical VGPR number or a raw chunk
       * immediate. */
      if (instr->srcs[2].kind == LCO_INDEX_FIXED &&
          instr->srcs[2].reg_class == LCO_REG_VGPR &&
          !instr->srcs[2].modifiers) {
         if (!lco_pack_reg(&instr->srcs[2], LCO_REG_VGPR, &c))
            return lco_pack_error(error, error_size,
                                  "%s VJ VGPR exceeds the 8-bit field",
                                  info->name);
      } else if (!lco_pack_constant(&instr->srcs[2], UINT8_MAX, &c)) {
         return lco_pack_error(
            error, error_size,
            "%s VJ requires a raw VGPR number or chunk constant", info->name);
      }
      LCO_PACK_FIELD(GK11, a);
      LCO_PACK_FIELD(GA11, b);
      LCO_PACK_FIELD(VJ8, c);
      LCO_PACK_FIELD(M_MOD2, 0);
      LCO_PACK_FIELD(M_CLMP1, 0);
      break;
   case LCO_FORMAT_SIOEXPORT:
      if (!lco_pack_constant(&instr->srcs[0], 1, &a) ||
          !lco_pack_constant(&instr->srcs[1], 0xfff, &b))
         return lco_pack_error(error, error_size,
                               "%s operands exceed the reviewed fields",
                               info->name);
      /* The export form names its window through the same two modifier
       * fields; neither is an operand. */
      LCO_PACK_FIELD(M_SIOID1, a);
      LCO_PACK_FIELD(M_CHANNUM12, b);
      break;
   default:
      return false;
   }
   return true;
}
