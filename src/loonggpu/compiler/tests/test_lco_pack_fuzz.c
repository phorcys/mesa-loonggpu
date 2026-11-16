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
 *   - each packed instruction satisfies the ISA fixed bits of its machine row;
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

/* Give every registered machine variant a legal tuple before varying the
 * operands. A missing or swapped family must fail even when the random
 * cases for that opcode happen to contain only invalid tuples. */
static struct lco_index
fixture_operand(unsigned types, unsigned reg)
{
   if (types & LCO_OPERAND_VGPR)
      return lco_fixed(LCO_REG_VGPR, reg);
   if (types & LCO_OPERAND_SGPR)
      return lco_fixed(LCO_REG_SGPR, reg);
   if (types & LCO_OPERAND_LANE_MASK)
      return lco_fixed(LCO_REG_LANE_MASK, 0x7c);
   if (types & LCO_OPERAND_SCC)
      return lco_fixed(LCO_REG_SCC, 0x80);
   return lco_constant(0);
}

static bool
check_registered_rows(void)
{
   bool ok = true;
   for (unsigned op = 0; op < LCO_OPCODE_COUNT; ++op) {
      const struct lco_opcode_info *info = &lco_opcode_infos[op];
      if (info->is_pseudo)
         continue;
      struct lco_instr instr = {.opcode = op, .num_defs = info->num_defs,
                                .num_srcs = info->num_srcs, .dmask = 0xf};
      for (unsigned i = 0; i < instr.num_defs; ++i)
         instr.defs[i] = fixture_operand(info->def_types[i], i);
      unsigned scalar = 0;
      for (unsigned i = 0; i < instr.num_srcs; ++i) {
         instr.srcs[i] = fixture_operand(info->src_types[i], i);
         if (instr.srcs[i].kind == LCO_INDEX_FIXED && instr.srcs[i].reg_class == LCO_REG_SGPR)
            instr.srcs[i].value = scalar++;
      }
      if (info->two_address_src >= 0)
         instr.srcs[info->two_address_src] = instr.defs[0];
      switch (info->format) {
      case LCO_FORMAT_SAMP:
      case LCO_FORMAT_SAMP_B:
      case LCO_FORMAT_SAMP_C:
      case LCO_FORMAT_SAMP_D:
      case LCO_FORMAT_SAMP_L:
      case LCO_FORMAT_GATHER:
         /* Image and sampler operands name separate aligned descriptor bases. */
         instr.srcs[info->src_group_size + 1] = lco_fixed(LCO_REG_SGPR, 8);
         break;
      case LCO_FORMAT_ATOMIC_V_FLAT:
      case LCO_FORMAT_STORE_V_FLAT: {
         unsigned address = instr.num_srcs - 4;
         instr.srcs[address] = lco_fixed(LCO_REG_VGPR, 8);
         instr.srcs[address + 1] = lco_fixed(LCO_REG_VGPR, 9);
         break;
      }
      case LCO_FORMAT_V_INTERP_MOV_B32:
         instr.srcs[2] = instr.srcs[0];
         break;
      default:
         break;
      }
      struct lg200_instruction encoding;
      char error[192] = {0};
      if (!lco_pack_instruction(&instr, &encoding, error, sizeof(error))) {
         fprintf(stderr, "%s (format %u): %s\n", info->name, info->format, error);
         ok = false;
         continue;
      }
      enum lg200_opcode decoded;
      enum lg200_format format = lg200_opcode_infos[info->machine_opcode].format;
      struct lg200_instruction variable, raw;
      if (lg200_unpack_raw(format, &encoding, &decoded, &variable) != LG200_DECODE_UNIQUE ||
          decoded != info->machine_opcode || !lg200_pack_raw(decoded, &variable, &raw) ||
          raw.inst_lo != encoding.inst_lo || raw.inst_hi != encoding.inst_hi) {
         fprintf(stderr, "%s did not decode to its registered row\n", info->name);
         ok = false;
      }
   }
   return ok;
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
            if (!lg200_validate_encoding(info->machine_opcode, &encoding)) {
               fprintf(stderr, "FAIL: %s variant %u packed %08x %08x outside its ISA row\n",
                       info->name, variant, encoding.inst_lo, encoding.inst_hi);
               exit(1);
            }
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
   if (!check_registered_rows())
      return 1;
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
