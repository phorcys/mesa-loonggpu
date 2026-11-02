/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_pack_internal.h"

bool
lco_pack_sampler(const struct lco_instr *instr,
      const struct lco_opcode_info *info,
      struct lg200_instruction *instruction, char *error,
      size_t error_size)
{
   uint32_t a = 0, b = 0, c = 0, d = 0, e = 0;
   switch (info->format) {
   case LCO_FORMAT_SAMP:
   case LCO_FORMAT_SAMP_B:
   case LCO_FORMAT_SAMP_C:
      /* The source window is 3-5 consecutive VGPRs: {x,y[,...]}, widened by
       * the compare, bias and offset variants.  The machine opcode field
       * selects the variant; the packing contract is only the window. */
      if (!lco_pack_aligned_consecutive(instr->defs, 4, 4, LCO_REG_VGPR,
                                        &a) ||
          !((info->src_group_size >= 3 && info->src_group_size <= 5) ||
            /* samp_c_d_o (shadow gradients with an offset) carries an
             * eight-slot {offset, compare, ddx, ddy, coord} window. */
            info->src_group_size == 8) ||
          !lco_pack_consecutive(instr->srcs, info->src_group_size,
                                LCO_REG_VGPR, &b) ||
          !lco_pack_reg(&instr->srcs[info->src_group_size], LCO_REG_SGPR,
                        &c) || c % 8 ||
          c > UINT8_MAX - 7 ||
          !lco_pack_reg(&instr->srcs[info->src_group_size + 1], LCO_REG_SGPR,
                        &d) || d % 4 ||
          d > UINT8_MAX - 3)
         return lco_pack_error(
            error, error_size,
            "%s requires aligned vec4 result, 3-5 consecutive VGPR tuple values, an s8 image and an s4 sampler tuple",
            info->name);
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(VJ8, b);
      LCO_PACK_FIELD(RK9, c);
      LCO_PACK_FIELD(RA8, d);
      if (info->format == LCO_FORMAT_SAMP_C &&
          (!instr->dmask || (instr->dmask & ~0xf)))
         return lco_pack_error(error, error_size,
                               "%s requires a valid 4-bit dmask",
                               info->name);
      LCO_PACK_FIELD(X0_4, info->format == LCO_FORMAT_SAMP_C
                              ? instr->dmask : UINT32_C(0xf));
      if (instr->unnormalized_coords)
         instruction->inst_hi |= LCO_PACK_FIXED_UNNORMALIZED;
      break;
   case LCO_FORMAT_SAMP_D:
      /* The gradient/offset tuple is four to ten VGPRs: {offset, ddx.xyz,
       * ddy.xyz, coord.xyz} in the widest form.  Both forms keep the machine
       * opcode's VJ8 base plus the s8 image / s4 sampler descriptor pair. */
      if (!lco_pack_aligned_consecutive(instr->defs, 4, 4, LCO_REG_VGPR,
                                        &a) ||
          (info->src_group_size != 4 && info->src_group_size != 5 &&
           info->src_group_size != 6 && info->src_group_size != 7 &&
           info->src_group_size != 8 && info->src_group_size != 9 &&
           info->src_group_size != 10) ||
          !lco_pack_consecutive(instr->srcs, info->src_group_size,
                                LCO_REG_VGPR, &b) ||
          !lco_pack_reg(&instr->srcs[info->src_group_size], LCO_REG_SGPR,
                        &c) || c % 8 ||
          c > UINT8_MAX - 7 ||
          !lco_pack_reg(&instr->srcs[info->src_group_size + 1], LCO_REG_SGPR,
                        &d) || d % 4 ||
          d > UINT8_MAX - 3)
         return lco_pack_error(
            error, error_size,
            "%s requires aligned vec4 result and a reviewed consecutive VGPR gradient/coordinate tuple",
            info->name);
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(VJ8, b);
      LCO_PACK_FIELD(RK9, c);
      LCO_PACK_FIELD(RA8, d);
      if (!instr->dmask || (instr->dmask & ~0xf))
         return lco_pack_error(error, error_size,
                               "%s requires a valid 4-bit dmask",
                               info->name);
      LCO_PACK_FIELD(X0_4, instr->dmask);
      if (instr->unnormalized_coords)
         instruction->inst_hi |= LCO_PACK_FIXED_UNNORMALIZED;
      break;
   case LCO_FORMAT_SAMP_L:
      /* samp_c_l_2d_array shares the samp_c_l encoding and adds one slot:
       * {compare,x,y,layer,lod}.  The extra VGPR has to sit immediately
       * after the aligned four-register source base. */
      if ((info->src_group_size < 3 || info->src_group_size > 5) ||
          !lco_pack_aligned_consecutive(instr->defs, 4, 4, LCO_REG_VGPR,
                                        &a) ||
          !lco_pack_aligned_consecutive(instr->srcs, info->src_group_size, 4,
                                        LCO_REG_VGPR, &b) ||
          (info->src_group_size == 5 &&
           (!lco_pack_reg(&instr->srcs[4], LCO_REG_VGPR, &e) || e != b + 4)) ||
          !lco_pack_reg(&instr->srcs[info->src_group_size], LCO_REG_SGPR, &c) ||
          c % 8 ||
          c > UINT8_MAX - 7 ||
          !lco_pack_reg(&instr->srcs[info->src_group_size + 1], LCO_REG_SGPR,
                        &d) || d % 4 ||
          d > UINT8_MAX - 3)
         return lco_pack_error(
            error, error_size,
            "%s requires aligned vec4 result, a consecutive 3/4/5-VGPR tuple, an s8 image and an s4 sampler tuple",
            info->name);
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(VJ8, b);
      LCO_PACK_FIELD(RK9, c);
      LCO_PACK_FIELD(RA8, d);
      LCO_PACK_FIELD(X0_4, UINT32_C(0xf));
      if (instr->unnormalized_coords)
         instruction->inst_hi |= LCO_PACK_FIXED_UNNORMALIZED;
      break;
   case LCO_FORMAT_GATHER:
      if (!lco_pack_aligned_consecutive(instr->defs, 4, 4, LCO_REG_VGPR,
                                        &a) ||
          !lco_pack_consecutive(instr->srcs, info->src_group_size,
                                LCO_REG_VGPR, &b) ||
          !lco_pack_reg(&instr->srcs[info->src_group_size], LCO_REG_SGPR,
                        &c) || c % 8 || c > UINT8_MAX - 7 ||
          !lco_pack_reg(&instr->srcs[info->src_group_size + 1],
                        LCO_REG_SGPR, &d) || d % 4 || d > UINT8_MAX - 3 ||
          !instr->dmask || (instr->dmask & ~0xf))
         return lco_pack_error(
            error, error_size,
            "%s requires aligned vec4 result, a consecutive VGPR coordinate tuple, an s8 image, an s4 sampler, and a 4-bit dmask",
            info->name);
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(VJ8, b);
      LCO_PACK_FIELD(RK9, c);
      LCO_PACK_FIELD(RA8, d);
      LCO_PACK_FIELD(X0_4, instr->dmask);
      if (instr->unnormalized_coords)
         instruction->inst_hi |= LCO_PACK_FIXED_UNNORMALIZED;
      break;
    case LCO_FORMAT_LOAD_V_TEX_MIP:
       if (!lco_pack_aligned_consecutive(instr->defs, 4, 4, LCO_REG_VGPR,
                                         &a) ||
           !lco_pack_aligned_consecutive(instr->srcs, 4, 4, LCO_REG_VGPR,
                                         &b) ||
           !lco_pack_reg(&instr->srcs[4], LCO_REG_SGPR, &c) || c % 8 ||
           c > UINT8_MAX - 7)
          return lco_pack_error(
             error, error_size,
             "%s requires aligned vec4 result, four VGPR coordinates and an s8 image tuple",
             info->name);
       LCO_PACK_FIELD(VD8, a);
       LCO_PACK_FIELD(VJ8, b);
       LCO_PACK_FIELD(RK9, c);
       LCO_PACK_FIELD(X0_4, UINT32_C(0xf));
       /* Texel fetch sets unnormalized-coordinate mode and the texture-load
        * bit.  Bit 11 is RK9[8], not a fixed mode bit. */
       instruction->inst_hi |= (LCO_PACK_FIXED_OFFEN_BL1 | LCO_PACK_FIXED_UNNORMALIZED);
       break;
    case LCO_FORMAT_SIOWRROT_IMM:
       if (!lco_pack_reg(&instr->srcs[0], LCO_REG_VGPR, &a) ||
          !lco_pack_constant(&instr->srcs[1], 1, &b) ||
          !lco_pack_constant(&instr->srcs[2], 0xfff, &c) ||
          !lco_pack_constant(&instr->srcs[3], UINT16_MAX, &d) ||
          instr->srcs[4].kind != LCO_INDEX_CONSTANT ||
          /* X2_12 is a 12-bit field. */
          instr->srcs[4].value > 0xfff)
         return lco_pack_error(error, error_size,
                               "%s requires a 12-bit SIO selector (srcs[4] "
                               "must not exceed 0xfff)",
                               info->name);
      /* The SIO selector is a format-wide mode bit, not an operand field. */
      LCO_PACK_FIELD(VJ8, a);
      LCO_PACK_FIELD(X1_1, b);
      LCO_PACK_FIELD(X0_12, c);
      LCO_PACK_FIELD(IK16, d);
      LCO_PACK_FIELD(X2_12, instr->srcs[4].value);
      break;
   default:
      return false;
   }
   return true;
}
