/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_disasm.h"
#include "lco_opcodes.h"
#include "util/macros.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum print_kind {
   PRINT_VECTOR, PRINT_SCALAR, PRINT_SELECTOR, PRINT_STREAM, PRINT_HEX,
   PRINT_SIGNED, PRINT_DECIMAL, PRINT_DOMAINS, PRINT_SCC, PRINT_MOD,
   PRINT_FLAG, PRINT_PJ,
};

struct print_operand {
   enum lg200_field field;
   enum print_kind kind;
   unsigned width;
   bool optional;
   const char *label;
   unsigned high_word, shift, raw_bits;
};

struct print_row {
   const struct print_operand *operands;
   unsigned count;
   bool prefix_mask;
};

#include "lco_disasm_table.h"

static void
print_reg(FILE *fp, char file, unsigned base, unsigned width)
{
   if (width > 1)
      fprintf(fp, "%c[%u:%u]", file, base, base + width - 1);
   else
      fprintf(fp, "%c%u", file, base);
}

static void
print_source(FILE *fp, unsigned value, unsigned width, bool allow_constant)
{
   const unsigned base = value & 255;
   if (value & 0x400)
      fputc('-', fp);
   if (value & 0x200)
      fputc('|', fp);
   if (value > 255 && !allow_constant)
      fprintf(fp, "selector(0x%x)", value);
   else if (value & 0x100)
      print_reg(fp, 'v', base, width);
   else if (base <= 101)
      print_reg(fp, 's', base, width);
   else if (base >= 124 && base <= 127)
      fprintf(fp, "p%u", base - 124);
   else if (base == 128)
      fputs("scc", fp);
   else if (allow_constant && base == 0x66)
      fputs("0", fp);
   else if (allow_constant && base >= 0xa0 && base <= 0xdf)
      fprintf(fp, "%u", base - 0x9f);
   else if (allow_constant && base >= 0xe0 && base <= 0xef)
      fprintf(fp, "-%u", base - 0xdf);
   else if (allow_constant && base >= 0xf0 && base <= 0xfa) {
      static const char *const constants[] = {
         "0.5", "-0.5", "1.0", "-1.0", "2.0", "-2.0", "4.0", "-4.0",
         "pi", "e", "1/(2*pi)",
      };
      fputs(constants[base - 0xf0], fp);
   } else {
      fprintf(fp, "selector(0x%x)", base);
   }
   if (value & 0x200)
      fputc('|', fp);
}

static void
print_domains(FILE *fp, unsigned mask)
{
   static const char *const names[] = {"k", "vm", "vs", "sm"};
   bool first = true;
   for (unsigned i = 0; i < 4; ++i) {
      if (mask & (1u << i)) {
         fprintf(fp, "%s%s", first ? "" : "|", names[i]);
         first = false;
      }
   }
   fprintf(fp, "(%u)", mask);
}

static void
print_row(enum lg200_opcode opcode, const struct lg200_instruction *instruction,
          const struct lg200_instruction *overrides, FILE *fp)
{
   if ((unsigned)opcode >= LG200_OPCODE_COUNT ||
       !lg200_validate_encoding(opcode, instruction)) {
      fputs("UNRESOLVED (row does not match word)", fp);
      return;
   }
   const struct print_row *row = &print_rows[opcode];
   if (row->prefix_mask) {
      uint64_t pj;
      if (!lg200_extract_field(opcode, LG200_FIELD_PJ2, instruction, &pj))
         UNREACHABLE("generated predicate has no field");
      fprintf(fp, "@p%u ", (unsigned)pj);
   }
   fputs(lg200_opcode_infos[opcode].mnemonic, fp);
   for (unsigned i = 0; i < row->count; ++i) {
      const struct print_operand *op = &row->operands[i];
      uint64_t bits = 0;
      if (op->raw_bits) {
         uint32_t word = op->high_word ? instruction->inst_hi : instruction->inst_lo;
         bits = (word >> op->shift) & ((UINT64_C(1) << op->raw_bits) - 1);
      } else if (op->kind == PRINT_DOMAINS) {
         bits = instruction->inst_lo & 15;
      } else if (op->field != LG200_FIELD_COUNT &&
                 !lg200_extract_field(opcode, op->field, instruction, &bits)) {
         UNREACHABLE("generated operand has no field");
      }
      if (!bits && op->optional)
         continue;
      const unsigned v = bits;
      fputs(i && !op->label[0] ? ", " : " ", fp);
      switch (op->kind) {
      case PRINT_VECTOR: print_reg(fp, 'v', v, op->width); break;
      case PRINT_SELECTOR:
      case PRINT_SCALAR:
         print_source(fp, v, op->width, op->kind == PRINT_SELECTOR);
         break;
      case PRINT_SCC: fputs("scc", fp); break;
      case PRINT_STREAM: fprintf(fp, "SIO%u", v); break;
      case PRINT_HEX: fprintf(fp, "0x%x", v); break;
      case PRINT_SIGNED: fprintf(fp, "%" PRId32, (int32_t)v); break;
      case PRINT_DECIMAL: fprintf(fp, "%u", v); break;
      case PRINT_DOMAINS: print_domains(fp, v); break;
      case PRINT_PJ: fprintf(fp, "pj(p%u)", v); break;
      case PRINT_MOD: fprintf(fp, "%s(%u)", op->label, v); break;
      case PRINT_FLAG: fputs(op->label, fp); break;
      }
   }

   /* Bits the ISA table marks undefined: the word carries them, the table does
    * not say what they mean, so they are reported as such (never as a field
    * with an invented meaning, and never silently dropped). */
   const struct lg200_instruction *undefined =
      &lg200_opcode_infos[opcode].undefined_mask;
   const uint32_t undefined_lo = instruction->inst_lo & undefined->inst_lo;
   const uint32_t undefined_hi = instruction->inst_hi & undefined->inst_hi;

   const uint32_t known_hi = overrides ? undefined_hi & overrides->inst_hi : 0;
   const uint32_t known_lo = overrides ? undefined_lo & overrides->inst_lo : 0;
   if (known_hi || known_lo)
      fprintf(fp, " ; LCO reserved bits hi=%08" PRIx32 " lo=%08" PRIx32, known_hi, known_lo);
   if ((undefined_hi ^ known_hi) || (undefined_lo ^ known_lo))
      fprintf(fp, " ; UNRESOLVED undefined bits hi=%08" PRIx32 " lo=%08" PRIx32,
              undefined_hi ^ known_hi, undefined_lo ^ known_lo);
}

void
lco_disasm_row(enum lg200_opcode opcode, const struct lg200_instruction *word, FILE *fp)
{
   print_row(opcode, word, NULL, fp);
}

void
lco_disasm_packed(enum lco_opcode opcode, const struct lg200_instruction *word, FILE *fp)
{
   print_row(lco_opcode_infos[opcode].machine_opcode, word, &lco_pack_overrides[opcode], fp);
}

static void
print_reading(FILE *fp, enum lg200_opcode opcode)
{
   const struct lg200_opcode_info *row = &lg200_opcode_infos[opcode];
   fprintf(fp, " %s[%s]", row->mnemonic, lg200_format_infos[row->format].name);
}

void
lco_disasm_instruction(const struct lg200_instruction *instruction, FILE *fp)
{
   enum lg200_opcode opcode = LG200_OPCODE_INVALID;
   unsigned count = 0;
   /* The format is absent from a bare word. Print matching rows in format
    * order, including every reading when their fixed masks overlap. */
   for (enum lg200_format format = 0; format < LG200_FORMAT_COUNT; ++format) {
      enum lg200_opcode row;
      if (lg200_unpack_raw(format, instruction, &row, NULL) != LG200_DECODE_UNIQUE)
         continue;
      if (count == 0) {
         opcode = row;
      } else {
         if (count == 1) {
            fputs("UNRESOLVED (readings:", fp);
            print_reading(fp, opcode);
         }
         print_reading(fp, row);
      }
      ++count;
   }
   if (count == 0) {
      fputs("UNRESOLVED (undecoded)", fp);
      return;
   }
   if (count > 1) {
      fputc(')', fp);
      return;
   }
   lco_disasm_row(opcode, instruction, fp);
}

size_t
lco_disasm_text(const struct lg200_instruction *instruction, char *buffer,
                size_t size)
{
   if (!buffer || !size)
      return 0;
   buffer[0] = '\0';

   char *line = NULL;
   size_t length = 0;
   FILE *stream = open_memstream(&line, &length);

   if (!stream)
      return 0;
   lco_disasm_instruction(instruction, stream);
   fclose(stream);

   const size_t written = length < size ? length : size - 1;

   if (written)
      memcpy(buffer, line, written);
   buffer[written] = '\0';
   free(line);
   return length;
}
