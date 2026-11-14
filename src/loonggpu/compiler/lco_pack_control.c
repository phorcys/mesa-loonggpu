/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_branch.h"

#include "lco_pack_internal.h"

/* Branch and check encodings are not field tables (WP-27b).
 *
 * Every field written here comes from a computed value rather than an operand:
 * a branch displacement (the layout backfills it, and packing re-checks that it
 * fits), the condition register's SOP selector, and the check domain's four
 * bits, which are one number split across three fields.  A row of struct
 * lco_pack_field_spec names a def or a source; there is no def or source to
 * name for any of these, so the switch stays and this note is the record.
 */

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
   case LCO_FORMAT_BRANCH_X32:
   case LCO_FORMAT_BRANCH_X40: {
      /* Which source holds the target and how wide the displacement is comes
       * from the branch spec, the same description the layout pass uses.  The
       * layout stores the signed *instruction* offset (8-byte units, not
       * bytes) relative to the instruction after the branch and has already
       * checked the range; this check catches an offset that reached packing
       * without going through the layout. */
      const struct lco_branch_spec *branch = lco_branch_spec(info->format);
      const unsigned slot = branch ? branch->target_src : 0;
      const unsigned width = branch ? branch->offset_bits : 32;
      uint64_t offset;
      if (info->format == LCO_FORMAT_BRANCH_X40 &&
          !lco_pack_sop_selector(&instr->srcs[0], &a))
         return lco_pack_error(
            error, error_size,
            "%s requires a condition register and an instruction offset",
            info->name);
      if (instr->srcs[slot].kind != LCO_INDEX_CONSTANT ||
          instr->srcs[slot].modifiers ||
          !lco_pack_branch_offset(&instr->srcs[slot], width, &offset))
         return lco_pack_error(error, error_size,
                               "%s requires an instruction offset", info->name);
      LCO_PACK_FIELD(IO32, offset);
      if (info->format == LCO_FORMAT_BRANCH_X40)
         LCO_PACK_FIELD(GJ8, a);
      break;
   }
   case LCO_FORMAT_CHECK: {
      /* The four domain bits are the only parameter of the encoding, and
       * the default domain is the full k|vm|vs|sm fence (lco_check_domain()).
       * A domain the IR carries explicitly wins over that default. */
      const uint32_t check_domain =
         lco_effective_check_domain(instr->check_domain);
      if (check_domain & ~0xfu)
         return lco_pack_error(error, error_size, "invalid check domain %#x", check_domain);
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
