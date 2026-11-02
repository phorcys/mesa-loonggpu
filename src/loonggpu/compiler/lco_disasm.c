/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_disasm.h"

#include <inttypes.h>

/* Display names are the ISA document's field identifiers; the enum spelling
 * normalizes them (M.mod2 -> M_MOD2).  X* fields are per-format immediates,
 * so several widths share one encoding slot per format.
 *
 * This is a raw-field dumper: it names every field, PJ2 included.  PJ2 is the
 * per-instruction mask selector over p0..p3, not an operand, and the dumper
 * claims nothing about operands. */
static const struct {
   enum lg200_field field;
   const char *name;
} lg200_disasm_fields[] = {
   { LG200_FIELD_GA11, "GA11" },
   { LG200_FIELD_GJ11, "GJ11" },
   { LG200_FIELD_GJ8, "GJ8" },
   { LG200_FIELD_GK11, "GK11" },
   { LG200_FIELD_GK8, "GK8" },
   { LG200_FIELD_IA16, "IA16" },
   { LG200_FIELD_IJ16, "IJ16" },
   { LG200_FIELD_IJ32, "IJ32" },
   { LG200_FIELD_IK16, "IK16" },
   { LG200_FIELD_IK32, "IK32" },
   { LG200_FIELD_M_BL11, "M.bl11" },
   { LG200_FIELD_M_BL21, "M.bl21" },
   { LG200_FIELD_M_CLMP1, "M.clmp1" },
   { LG200_FIELD_M_IDXEN1, "M.idxen1" },
   { LG200_FIELD_M_MOD2, "M.mod2" },
   { LG200_FIELD_M_OFFEN1, "M.offen1" },
   { LG200_FIELD_M_VM1, "M.vm1" },
   { LG200_FIELD_PJ2, "PJ2" },
   { LG200_FIELD_RA8, "RA8" },
   { LG200_FIELD_RA9, "RA9" },
   { LG200_FIELD_RD8, "RD8" },
   { LG200_FIELD_RJ8, "RJ8" },
   { LG200_FIELD_RK8, "RK8" },
   { LG200_FIELD_RK9, "RK9" },
   { LG200_FIELD_UO12, "UO12" },
   { LG200_FIELD_UO20, "UO20" },
   { LG200_FIELD_UO8, "UO8" },
   { LG200_FIELD_VA8, "VA8" },
   { LG200_FIELD_VD8, "VD8" },
   { LG200_FIELD_VJ8, "VJ8" },
   { LG200_FIELD_VK8, "VK8" },
   { LG200_FIELD_VQ8, "VQ8" },
   { LG200_FIELD_X0_1, "X0[1]" },
   { LG200_FIELD_X0_12, "X0[12]" },
   { LG200_FIELD_X0_16, "X0[16]" },
   { LG200_FIELD_X0_32, "X0[32]" },
   { LG200_FIELD_X0_4, "X0[4]" },
   { LG200_FIELD_X0_8, "X0[8]" },
   { LG200_FIELD_X1_1, "X1[1]" },
   { LG200_FIELD_X1_2, "X1[2]" },
   { LG200_FIELD_X1_8, "X1[8]" },
   { LG200_FIELD_X2_12, "X2[12]" },
   { LG200_FIELD_X2_16, "X2[16]" },
   { LG200_FIELD_X2_23, "X2[23]" },
};

static enum lg200_opcode
lco_disasm_find_opcode(const struct lg200_instruction *instruction)
{
   enum lg200_opcode match = LG200_OPCODE_INVALID;

   for (enum lg200_format format = 0; format < LG200_FORMAT_COUNT;
        ++format) {
      enum lg200_opcode opcode = LG200_OPCODE_INVALID;

      if (lg200_unpack_raw(format, instruction, &opcode, NULL) !=
          LG200_DECODE_UNIQUE)
         continue;
      if (match != LG200_OPCODE_INVALID && opcode != match)
         return LG200_OPCODE_INVALID;
      match = opcode;
   }
   return match;
}

void
lco_disasm_instruction(const struct lg200_instruction *instruction, FILE *fp)
{
   enum lg200_opcode opcode = lco_disasm_find_opcode(instruction);

   if (opcode == LG200_OPCODE_INVALID) {
      fprintf(fp, "(undecoded)");
      return;
   }
   fprintf(fp, "%s", lg200_opcode_infos[opcode].name);
   for (size_t i = 0; i < sizeof(lg200_disasm_fields) /
                         sizeof(lg200_disasm_fields[0]);
        ++i) {
      uint64_t value = 0;

      if (!lg200_extract_field(opcode, lg200_disasm_fields[i].field,
                               instruction, &value))
         continue;
      fprintf(fp, " %s=0x%" PRIx64, lg200_disasm_fields[i].name, value);
   }
}
