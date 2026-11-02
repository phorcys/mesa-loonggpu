/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lg200_isa.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
   expect(LG200_FORMAT_COUNT == 12, "complete format count", NULL);
   expect(LG200_OPCODE_COUNT == 768, "complete opcode count", NULL);
   expect(LG200_FIELD_COUNT == 44, "complete XML field class count", NULL);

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

   unsigned undefined_signatures = 0;
   unsigned field_instances = 0;

   for (enum lg200_opcode opcode = 0; opcode < LG200_OPCODE_COUNT; opcode++) {
      const struct lg200_opcode_info *info = &lg200_opcode_infos[opcode];
      const char *name = info->name;
      expect(name && name[0], "opcode has a name", name);
      expect(info->format < LG200_FORMAT_COUNT, "opcode has a format", name);
      expect(info->signature && info->field_layout && info->seed_assembly,
             "opcode carries candidate field metadata", name);

      enum lg200_opcode found = LG200_OPCODE_INVALID;
      expect(lg200_find_opcode(name, &found) && found == opcode,
             "mnemonic lookup is exact", name);
      found = LG200_OPCODE_INVALID;
      expect(lg200_find_seed(&info->seed, &found) && found == opcode,
             "exact seed lookup is unique", name);
      expect(lg200_validate_encoding(opcode, &info->seed),
             "seed matches candidate fixed fields", name);

      for (enum lg200_field field = 0; field < LG200_FIELD_COUNT; field++) {
         uint64_t value;
         if (!lg200_extract_field(opcode, field, &info->seed, &value))
            continue;
         struct lg200_instruction field_roundtrip = info->seed;
         expect(lg200_insert_field(opcode, field, 0, &field_roundtrip) &&
                   lg200_insert_field(opcode, field, value,
                                      &field_roundtrip) &&
                   field_roundtrip.inst_lo == info->seed.inst_lo &&
                   field_roundtrip.inst_hi == info->seed.inst_hi,
                "XML field extract/insert is lossless", name);
         field_instances++;
      }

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

      undefined_signatures += strchr(info->signature, 'X') != NULL;
   }

   expect(!lg200_find_opcode("not_an_lg200_opcode", NULL),
          "unknown mnemonic is rejected", NULL);
   expect(undefined_signatures == 170, "undefined-field signature count", NULL);
   expect(field_instances == 4280, "complete XML field instance count", NULL);
   return 0;
}
