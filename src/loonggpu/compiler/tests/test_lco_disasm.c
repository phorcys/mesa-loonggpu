/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_disasm.h"
#include "lco_ir.h"
#include "lco_pack.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The raw fields deliberately name different registers so swapping two
 * operand roles cannot accidentally reproduce the reference assembly. */
static bool
check_row(enum lg200_opcode opcode, uint32_t lo, uint32_t hi, const char *expected)
{
   struct lg200_instruction word = lg200_opcode_infos[opcode].value;
   word.inst_lo |= lo;
   word.inst_hi |= hi;
   char *text = NULL;
   size_t length = 0;
   FILE *stream = open_memstream(&text, &length);
   if (!stream)
      return false;
   lco_disasm_row(opcode, &word, stream);
   fclose(stream);
   bool ok = !strcmp(text, expected);
   if (!ok)
      fprintf(stderr, "expected '%s', got '%s'\n", expected, text);
   free(text);
   return ok;
}

static bool
check_seed_readings(void)
{
   unsigned ambiguous = 0;
   for (enum lg200_opcode opcode = 0; opcode < LG200_OPCODE_COUNT; opcode++) {
      const struct lg200_instruction *word = &lg200_opcode_infos[opcode].seed;
      const struct lg200_opcode_info *readings[LG200_FORMAT_COUNT] = {0};
      unsigned count = 0;
      for (enum lg200_opcode other = 0; other < LG200_OPCODE_COUNT; other++) {
         const struct lg200_opcode_info *row = &lg200_opcode_infos[other];
         if ((word->inst_lo & row->fixed_mask.inst_lo) != row->value.inst_lo ||
             (word->inst_hi & row->fixed_mask.inst_hi) != row->value.inst_hi)
            continue;
         if (readings[row->format]) {
            fprintf(stderr, "overlapping rows in one format for seed %s\n",
                    lg200_opcode_infos[opcode].mnemonic);
            return false;
         }
         readings[row->format] = row;
         count++;
      }

      if (count <= 1)
         continue;
      ambiguous++;
      char text[512];
      size_t length = lco_disasm_text(word, text, sizeof(text));
      const char *prefix = "UNRESOLVED (readings:";
      if (length >= sizeof(text) || strncmp(text, prefix, strlen(prefix)))
         goto bad_readings;

      const char *cursor = text + strlen(prefix);
      for (enum lg200_format format = 0; format < LG200_FORMAT_COUNT; format++) {
         if (!readings[format])
            continue;
         char expected[128];
         int size = snprintf(expected, sizeof(expected), " %s[%s]",
                             readings[format]->mnemonic, lg200_format_infos[format].name);
         if (size < 0 || (size_t)size >= sizeof(expected) ||
             strncmp(cursor, expected, size))
            goto bad_readings;
         cursor += size;
      }
      if (!strcmp(cursor, ")"))
         continue;

bad_readings:
      fprintf(stderr, "unexpected raw readings for seed %s: %s\n",
              lg200_opcode_infos[opcode].mnemonic, text);
      return false;
   }
   printf("%u of %u seeds have cross-format readings\n", ambiguous, LG200_OPCODE_COUNT);
   return true;
}

int
main(void)
{
   if (!check_seed_readings())
      return 1;
   const struct lg200_instruction *word = &lg200_opcode_infos[LG200_OPCODE_EXIT].seed;
   char buffer[3];
   memset(buffer, '!', sizeof(buffer));
   size_t length = lco_disasm_text(word, &buffer[1], 1);
   if (!length || buffer[0] != '!' || buffer[1] != '\0' || buffer[2] != '!') {
      fprintf(stderr, "truncation wrote outside the caller buffer or lost the length\n");
      return 1;
   }
   /* basic:fs, PC 6. GJ11 and GK11 are v2 and v0 in the VOP
    * interpretation. The same low word is the immediate in VOP-IMM. */
   const struct lg200_instruction overlap = {.inst_lo = 0x01000002, .inst_hi = 0x10154009};
   char text[160];
   const char *readings = "UNRESOLVED (readings: v_interp_1.f32[vop] v_mul.imm.u32[vop-imm])";
   if (lco_disasm_text(&overlap, text, sizeof(text)) != strlen(readings) ||
       strcmp(text, readings)) {
      fprintf(stderr, "unexpected raw readings: %s\n", text);
      return 1;
   }
   const struct lco_instr interp = {
      .opcode = LCO_OPCODE_V_INTERP_1_F32, .num_defs = 1, .num_srcs = 2,
      .defs = {lco_fixed(LCO_REG_VGPR, 1)},
      .srcs = {lco_fixed(LCO_REG_VGPR, 2), lco_fixed(LCO_REG_VGPR, 0)},
   };
   struct lg200_instruction packed;
   char error[160] = {0};
   if (!lco_pack_instruction(&interp, &packed, error, sizeof(error)) ||
       packed.inst_lo != overlap.inst_lo || packed.inst_hi != overlap.inst_hi) {
      fprintf(stderr, "interpolation operands did not pack to the reference word: %s\n", error);
      return 1;
   }
   enum lg200_opcode op = LG200_OPCODE_INVALID;
   if (lg200_unpack_raw(LG200_FORMAT_VOP, &packed, &op, NULL) != LG200_DECODE_UNIQUE ||
       op != LG200_OPCODE_V_INTERP_1_F32 ||
       lg200_unpack_raw(LG200_FORMAT_VOP_IMM, &packed, &op, NULL) != LG200_DECODE_UNIQUE ||
       op != LG200_OPCODE_V_MUL_IMM_U32) {
      fprintf(stderr, "the specified format did not select its unique row\n");
      return 1;
   }
   if (!check_row(LG200_OPCODE_ATOMIC_SM_CMPSWAP_EQ_U32, 0x0a1c0908, 0,
                  "@p0 atomic.sm.cmpswap.eq.u32 v10, v28, v8, v9") ||
       !check_row(LG200_OPCODE_V_INTERP_1_F32, overlap.inst_lo, overlap.inst_hi,
                  "@p0 v_interp_1.f32 v1, v2, v0") ||
       !check_row(LG200_OPCODE_S_BFE_I32, 0x08201810, 0,
                  "s_bfe.i32 s8, s16, s24, s32, scc") ||
       !check_row(LG200_OPCODE_LOAD_S_BUFF_W4, 16, 0x818,
                  "load.s.buff.w4 s[8:11], s[16:19], s24, 0x0") ||
       !check_row(LG200_OPCODE_B, UINT32_MAX, 0, "b -1") ||
       !check_row(LG200_OPCODE_CHECK, 15, 0, "check k|vm|vs|sm(15)") ||
       !check_row(LG200_OPCODE_SIOEXPORT, 0, (3u << 20) | 4,
                  "sioexport SIO0 channum(4) pj(p3)") ||
       !check_row(LG200_OPCODE_V_ADD_F32, 0x08001810, 0x3b09,
                  "@p3 v_add.f32 v8, v16, v24 mod(1) clmp(1)") ||
       !check_row(LG200_OPCODE_V_MOV_IMM_B32, 0x3f800000, 0x0800 | (1u << 16),
                  "@p1 v_mov.imm.b32 v8, 0x3f800000") ||
       !check_row(LG200_OPCODE_S_CMP_IMM, 4, 16, "s_cmp.imm scc, s16, 0x4") ||
       !check_row(LG200_OPCODE_V_CMP_LT_F32, 0x7d000504, 0x2009,
                  "@p2 v_cmp.lt.f32 p1, v4, v5"))
      return 1;
   return 0;
}
