/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_effects.h"
#include "lco_flags.h"
#include "lco_ra_internal.h"

static bool
overlap(struct lco_index a, unsigned width, struct lco_index b)
{
   if (a.kind != b.kind || lco_storage_class(a) != lco_storage_class(b))
      return false;
   if (a.kind == LCO_INDEX_TEMP)
      return a.value == b.value;
   return a.kind == LCO_INDEX_FIXED && b.value >= a.value && b.value - a.value < width;
}

/* Grouped results and sources enumerate every word. A physical descriptor
 * base additionally reads the implicit tail of its SGPR window. Temporary
 * numbers have no arithmetic relationship before allocation. */
static bool
reads_written_register(const struct lco_instr *reader, const struct lco_instr *writer)
{
   if (reader->gate.kind != LCO_INDEX_UNDEF) {
      for (unsigned d = 0; d < lco_instr_write_count(writer); ++d)
         if (overlap(reader->gate, 1, lco_instr_write_operand(writer, d)))
            return true;
   }
   for (unsigned s = 0; s < reader->num_srcs; ++s) {
      struct lco_index src = lco_instr_read_operand(reader, s);
      unsigned width = 1;
      if (src.kind == LCO_INDEX_FIXED && src.reg_class == LCO_REG_SGPR &&
          lco_opcode_infos[reader->opcode].mem_kind != LCO_MEM_NONE)
         width = MAX2(1, lco_descriptor_width(reader, s));
      for (unsigned d = 0; d < lco_instr_write_count(writer); ++d)
         if (overlap(src, width, lco_instr_write_operand(writer, d)))
            return true;
   }
   return false;
}

bool
lco_registers_conflict(const struct lco_instr *a, const struct lco_instr *b)
{
   if (reads_written_register(a, b) || reads_written_register(b, a))
      return true;
   for (unsigned i = 0; i < lco_instr_write_count(a); ++i)
      for (unsigned j = 0; j < lco_instr_write_count(b); ++j)
         if (overlap(lco_instr_write_operand(a, i), 1, lco_instr_write_operand(b, j)))
            return true;
   return false;
}
