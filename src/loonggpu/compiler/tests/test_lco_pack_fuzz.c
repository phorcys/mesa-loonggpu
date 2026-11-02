/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Deterministic pack/round-trip fuzz over the whole opcode model.
 *
 * The unit tests pin hand-chosen encodings.  This walks every packable opcode
 * and, for a fixed-seed sequence of operand choices, builds an instruction,
 * packs it and disassembles the result.  The contract is:
 *
 *   - the packer never crashes and never leaves the encoding undefined: it
 *     either packs or returns false with an error;
 *   - a packed instruction disassembles without crashing;
 *   - the same seed produces the same sequence (the RNG and the opcode order
 *     are the only inputs).
 *
 * Operand values are drawn from the opcode's own def/src type masks, so the
 * generator does not have to know the formats; an out-of-range value is a
 * clean pack failure, which is exactly what the fuzzer is allowed to see. */

#include "lco_disasm.h"
#include "lco_pack.h"
#include "lco_ir.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rng_state = 0x9e3779b9u;

static uint32_t
rng_next(void)
{
   /* xorshift32. */
   uint32_t x = rng_state;
   x ^= x << 13;
   x ^= x >> 17;
   x ^= x << 5;
   rng_state = x;
   return x;
}

static struct lco_index
pick_operand(uint32_t mask, bool definition)
{
   const uint32_t r = rng_next();
   if (!definition && (mask & LCO_OPERAND_CONSTANT) && (r & 1))
      return lco_constant(r & 0x1ff);
   if (mask & LCO_OPERAND_VGPR)
      return lco_fixed(LCO_REG_VGPR, r & 0xff);
   if (mask & LCO_OPERAND_SGPR)
      return lco_fixed(LCO_REG_SGPR, (r >> 3) & 0x7f);
   if (mask & LCO_OPERAND_LANE_MASK)
      return lco_fixed(LCO_REG_LANE_MASK, 0x7c + (r & 3));
   if (mask & LCO_OPERAND_SCC)
      return lco_fixed(LCO_REG_SCC, 0x80);
   return lco_constant(r & 0xff);
}

/* FNV-1a over what the sweep produced, for the determinism check. */
static uint64_t
hash_step(uint64_t hash, uint32_t value)
{
   for (unsigned byte = 0; byte < 4; ++byte) {
      hash ^= (value >> (byte * 8)) & 0xff;
      hash *= UINT64_C(0x100000001b3);
   }
   return hash;
}

struct sweep {
   unsigned packed;
   unsigned rejected;
   unsigned disassembled;
   uint64_t hash;
};

static void
sweep_opcodes(struct sweep *out, FILE *sink)
{
   char error[160];
   for (unsigned op = 0; op < LCO_OPCODE_COUNT; ++op) {
      const struct lco_opcode_info *info = &lco_opcode_infos[op];
      if (!info->can_pack || info->is_pseudo)
         continue;
      for (unsigned variant = 0; variant < 8; ++variant) {
         struct lco_instr *instr = lco_instr_create((enum lco_opcode)op);
         if (!instr)
            continue;
         bool built = true;
         for (unsigned d = 0; d < info->num_defs && built; ++d)
            built = lco_instr_set_def(instr, d,
                                      pick_operand(info->def_types[d], true));
         for (unsigned s = 0; s < info->num_srcs && built; ++s)
            built = lco_instr_set_src(instr, s,
                                      pick_operand(info->src_types[s], false));
         if (!built) {
            free(instr);
            continue;
         }
         if (info->format == LCO_FORMAT_CHECK)
            instr->check_domain = 0xf;

         struct lg200_instruction encoding = {0};
         error[0] = '\0';
         const bool ok = lco_pack_instruction(instr, &encoding, error,
                                              sizeof(error));
         if (ok) {
            ++out->packed;
            lco_disasm_instruction(&encoding, sink);
            ++out->disassembled;
            out->hash = hash_step(out->hash, (uint32_t)op);
            out->hash = hash_step(out->hash, encoding.inst_lo);
            out->hash = hash_step(out->hash, encoding.inst_hi);
         } else {
            ++out->rejected;
            if (!error[0]) {
               fprintf(stderr,
                       "FAIL: opcode %s rejected without an error message\n",
                       info->name);
               exit(1);
            }
         }
         free(instr);
      }
   }
}

int
main(void)
{
   FILE *sink = tmpfile();
   if (!sink) {
      fprintf(stderr, "FAIL: could not open the disassembly sink\n");
      return 1;
   }

   rng_state = 0x9e3779b9u;
   struct sweep first = {0};
   sweep_opcodes(&first, sink);

   rng_state = 0x9e3779b9u;
   struct sweep second = {0};
   sweep_opcodes(&second, sink);
   fclose(sink);

   if (first.packed != second.packed ||
       first.rejected != second.rejected || first.hash != second.hash) {
      fprintf(stderr,
              "FAIL: the sweep is not deterministic (%u/%u/%016llx vs "
              "%u/%u/%016llx)\n",
              first.packed, first.rejected,
              (unsigned long long)first.hash, second.packed, second.rejected,
              (unsigned long long)second.hash);
      return 1;
   }
   if (!first.packed || !first.rejected) {
      fprintf(stderr,
              "FAIL: the sweep produced no %s instruction\n",
              first.packed ? "rejected" : "packed");
      return 1;
   }

   printf("lco_pack_fuzz: ok (%u packed, %u rejected, %u disassembled, "
          "hash %016llx)\n",
          first.packed, first.rejected, first.disassembled,
          (unsigned long long)first.hash);
   return 0;
}
