/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_pack_internal.h"

/* Branch and check encodings. */
bool
lco_pack_branch(const struct lco_instr *instr,
      const struct lco_opcode_info *info,
      struct lg200_instruction *instruction, char *error,
      size_t error_size)
{
   uint32_t a = 0, b = 0, c = 0, d = 0, e = 0;
   switch (info->format) {
   case LCO_FORMAT_FIXED:
      break;
   case LCO_FORMAT_BRANCH_X32: {
      /* The layout stores the signed *instruction* offset (8-byte units,
       * not bytes) relative to the instruction after the branch, and has
       * already checked that it fits the field.  This second check catches
       * an offset that reached packing without going through the layout. */
      uint64_t offset;
      if (instr->srcs[0].kind != LCO_INDEX_CONSTANT ||
          instr->srcs[0].modifiers ||
          !lco_pack_branch_offset(&instr->srcs[0], 32, &offset))
         return lco_pack_error(error, error_size,
                               "%s requires an instruction offset", info->name);
      instruction->inst_lo = (uint32_t)offset;
      break;
   }
   case LCO_FORMAT_BRANCH_X40: {
      /* LO[31:0] = the instruction offset; HI[7:0] = the condition
       * register (an SGPR boolean or the p0 lane mask). */
      uint64_t offset;
      if (!lco_pack_sop_selector(&instr->srcs[0], &a) ||
          instr->srcs[1].kind != LCO_INDEX_CONSTANT ||
          instr->srcs[1].modifiers ||
          !lco_pack_branch_offset(&instr->srcs[1], 32, &offset))
         return lco_pack_error(
            error, error_size,
            "%s requires a condition register and an instruction offset",
            info->name);
      instruction->inst_lo = (uint32_t)offset;
      instruction->inst_hi |= (uint32_t)a;
      break;
   }
   case LCO_FORMAT_CHECK: {
      /* The four domain bits are the only parameter of the encoding, and
       * the default domain is the full k|vm|vs|sm fence (lco_check_domain()).
       * A domain the IR carries explicitly wins over that default. */
      const uint32_t check_domain =
         instr->check_domain ? instr->check_domain : lco_check_domain();
      LCO_PACK_FIELD(X0_1, check_domain & 1);
      LCO_PACK_FIELD(M_VM1, (check_domain >> 1) & 1);
      LCO_PACK_FIELD(X1_2, (check_domain >> 2) & 3);
      break;
   }
   default:
      return false;
   }
   (void)b;
   (void)c;
   (void)d;
   (void)e;
   return true;
}
