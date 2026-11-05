/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lg200_isa.h"

#include <stdio.h>
#include <stdlib.h>

static void
expect(bool condition, const char *message, const char *opcode)
{
   if (condition)
      return;
   fprintf(stderr, "FAIL: %s%s%s\n", message, opcode ? ": " : "",
           opcode ? opcode : "");
   exit(1);
}

static void
expect_mask_partition(uint32_t fixed, uint32_t parameter,
                      uint32_t print_ignored, uint32_t undefined,
                      const char *opcode)
{
   expect((fixed | parameter | print_ignored | undefined) == UINT32_MAX,
          "candidate masks cover the instruction half", opcode);
   expect(!(fixed & parameter) && !(fixed & print_ignored) &&
             !(fixed & undefined) && !(parameter & print_ignored) &&
             !(parameter & undefined) && !(print_ignored & undefined),
          "candidate masks are disjoint", opcode);
}

int
main(void)
{
   struct lg200_instruction generated_vop = {0};
   const struct lg200_instruction no_variable_bits = {0};
   expect(lg200_pack_raw(LG200_OPCODE_V_ADD_F32, &no_variable_bits,
                         &generated_vop) &&
             lg200_insert_field(LG200_OPCODE_V_ADD_F32, LG200_FIELD_GJ11,
                                0x103, &generated_vop) &&
             lg200_insert_field(LG200_OPCODE_V_ADD_F32, LG200_FIELD_GK11,
                                0x105, &generated_vop) &&
             lg200_insert_field(LG200_OPCODE_V_ADD_F32, LG200_FIELD_VD8,
                                7, &generated_vop) &&
             generated_vop.inst_lo == 0x07000503 &&
             generated_vop.inst_hi == 0x10104009,
          "XML field emitter packs split VOP fields", "v_add_f32");
   expect(!lg200_insert_field(LG200_OPCODE_V_ADD_F32, LG200_FIELD_GJ11,
                              0x800, &generated_vop),
          "XML field emitter rejects overflow", "v_add_f32");
   expect(!lg200_insert_field(LG200_OPCODE_V_ADD_F32, LG200_FIELD_IJ32,
                              0, &generated_vop),
          "XML field emitter rejects absent fields", "v_add_f32");

   for (enum lg200_opcode opcode = 0; opcode < LG200_OPCODE_COUNT; opcode++) {
      const struct lg200_opcode_info *info = &lg200_opcode_infos[opcode];
      const char *name = info->name;
      expect(name && name[0], "opcode has a name", name);
      expect(info->format < LG200_FORMAT_COUNT, "opcode has a format", name);
      expect(info->signature && info->field_layout && info->seed_assembly,
             "opcode carries candidate field metadata", name);

      enum lg200_opcode found = LG200_OPCODE_INVALID;
      expect(lg200_find_opcode(name, &found) && found == opcode,
             "identifier lookup is exact", name);
      found = LG200_OPCODE_INVALID;
      expect(lg200_find_opcode(info->mnemonic, &found) && found == opcode,
             "assembly mnemonic lookup is exact", info->mnemonic);
      found = LG200_OPCODE_INVALID;
      expect(lg200_find_seed(&info->seed, &found) && found == opcode,
             "exact seed lookup is unique", name);
      expect(lg200_validate_encoding(opcode, &info->seed),
             "seed matches candidate fixed fields", name);

      struct lg200_instruction covered = {0};
      for (enum lg200_field field = 0; field < LG200_FIELD_COUNT; field++) {
         uint64_t max_value;
         if (!lg200_extract_field(opcode, field, &info->parameter_mask, &max_value))
            continue;
         struct lg200_instruction bits = {0};
         expect(max_value && lg200_insert_field(opcode, field, max_value, &bits),
                "active field writes its full width", name);
         expect(!(bits.inst_lo & covered.inst_lo) && !(bits.inst_hi & covered.inst_hi),
                "writing one operand leaves the other operands intact", name);
         covered.inst_lo |= bits.inst_lo;
         covered.inst_hi |= bits.inst_hi;
         uint64_t value;
         expect(lg200_extract_field(opcode, field, &info->seed, &value),
                "read seed operand", name);
         struct lg200_instruction field_roundtrip = info->seed;
         expect(lg200_insert_field(opcode, field, 0, &field_roundtrip) &&
                   lg200_insert_field(opcode, field, value,
                                      &field_roundtrip) &&
                   field_roundtrip.inst_lo == info->seed.inst_lo &&
                   field_roundtrip.inst_hi == info->seed.inst_hi,
                "XML field extract/insert is lossless", name);
      }
      expect(covered.inst_lo == info->parameter_mask.inst_lo &&
                covered.inst_hi == info->parameter_mask.inst_hi,
             "accessors cover exactly the writable operand bits", name);

      struct lg200_instruction variable_bits = {
         .inst_lo = info->seed.inst_lo & ~info->fixed_mask.inst_lo,
         .inst_hi = info->seed.inst_hi & ~info->fixed_mask.inst_hi,
      };
      struct lg200_instruction packed = {0};
      expect(lg200_pack_raw(opcode, &variable_bits, &packed) &&
                packed.inst_lo == info->seed.inst_lo &&
                packed.inst_hi == info->seed.inst_hi,
             "raw emitter reproduces exact seed", name);

      enum lg200_opcode decoded = LG200_OPCODE_INVALID;
      struct lg200_instruction unpacked = {0};
      expect(lg200_unpack_raw(info->format, &info->seed, &decoded, &unpacked) ==
                LG200_DECODE_UNIQUE && decoded == opcode &&
                unpacked.inst_lo == variable_bits.inst_lo &&
                unpacked.inst_hi == variable_bits.inst_hi,
             "format-aware unpack is unique and lossless", name);

      expect_mask_partition(info->fixed_mask.inst_lo,
                            info->parameter_mask.inst_lo,
                            info->print_ignored_mask.inst_lo,
                            info->undefined_mask.inst_lo, name);
      expect_mask_partition(info->fixed_mask.inst_hi,
                            info->parameter_mask.inst_hi,
                            info->print_ignored_mask.inst_hi,
                            info->undefined_mask.inst_hi, name);

      struct lg200_instruction invalid_bits = {0};
      if (info->fixed_mask.inst_lo)
         invalid_bits.inst_lo =
            info->fixed_mask.inst_lo & -info->fixed_mask.inst_lo;
      else
         invalid_bits.inst_hi =
            info->fixed_mask.inst_hi & -info->fixed_mask.inst_hi;
      expect(!lg200_pack_raw(opcode, &invalid_bits, &packed),
             "raw emitter rejects fixed-field override", name);
   }

   expect(!lg200_find_opcode("not_an_lg200_opcode", NULL),
          "unknown mnemonic is rejected", NULL);

   /* The flat rows pin M.bl11 (INST_LO[30]) in the base word.  u-l-i-g's
    * table carries that bit in value, fixed and opcode at once, and the memory
    * family page says a flat access whose M.bl11 is clear is a word that does
    * not perform the access.  The XML generator therefore drops the declared
    * field from the operand view instead of clearing the bit (see
    * snapshot_lg200_table.py), and this is the check that the encoder
    * still emits it: a format-aware pack of zero variable bits must produce the
    * bit, and no operand field may be able to overwrite it. */
   for (enum lg200_opcode opcode = 0; opcode < LG200_OPCODE_COUNT; opcode++) {
      const struct lg200_opcode_info *info = &lg200_opcode_infos[opcode];
      if (info->format != LG200_FORMAT_FLAT)
         continue;
      expect((info->value.inst_lo & UINT32_C(0x40000000)) &&
                (info->fixed_mask.inst_lo & UINT32_C(0x40000000)),
             "flat row pins M.bl11 in the base word", info->name);
      struct lg200_instruction word = {0};
      expect(lg200_pack_raw(opcode, &no_variable_bits, &word) &&
                (word.inst_lo & UINT32_C(0x40000000)),
             "flat word encodes M.bl11 set", info->name);
      expect(!lg200_insert_field(opcode, LG200_FIELD_M_BL11, 1, &word),
             "flat row has no M.bl11 operand field", info->name);
   }
   /* These named slots are inactive on the exact published rows. */
   uint64_t unused;
   struct lg200_instruction word = {0};
   const struct {
      enum lg200_opcode opcode;
      enum lg200_field field;
   } inactive[] = {
      { LG200_OPCODE_ATOMIC_V_BUFF_ADD_I64, LG200_FIELD_VQ8 },
      { LG200_OPCODE_S_CMP_IMM, LG200_FIELD_IK32 },
      { LG200_OPCODE_S_CMP_IMM, LG200_FIELD_RJ8 },
   };
   for (size_t i = 0; i < sizeof(inactive) / sizeof(inactive[0]); i++) {
      expect(!lg200_insert_field(inactive[i].opcode, inactive[i].field, 1, &word) &&
             !lg200_extract_field(inactive[i].opcode, inactive[i].field, &word, &unused),
             "inactive operand has no accessor", lg200_opcode_infos[inactive[i].opcode].name);
   }
   return 0;
}
