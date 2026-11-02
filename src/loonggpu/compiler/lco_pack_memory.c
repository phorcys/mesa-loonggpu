/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_pack_internal.h"

bool
lco_pack_flat_memory(const struct lco_instr *instr,
                     const struct lco_opcode_info *info,
                     struct lg200_instruction *instruction, char *error,
                     size_t error_size)
{
   uint32_t a = 0, b = 0, c = 0, d = 0;

   switch (info->format) {
   case LCO_FORMAT_LOAD_V_FLAT: {
      const unsigned alignment =
         instr->num_defs == 2 || instr->num_defs == 4 ? instr->num_defs : 1;
      if (!lco_pack_aligned_consecutive(instr->defs, instr->num_defs,
                                        alignment, LCO_REG_VGPR, &a) ||
          !lco_pack_aligned_consecutive(instr->srcs, 2, 2,
                                        LCO_REG_VGPR, &b) ||
          !lco_pack_aligned_consecutive(instr->srcs + 2, 2, 2,
                                        LCO_REG_SGPR, &c))
         return lco_pack_error(
            error, error_size,
            "%s requires an aligned VGPR result group, absolute VGPR address pair, and zero SGPR pair",
            info->name);
      /* The PS form's selector is HI[29:28]=3.  Depending on width, the
       * machine row leaves bit 28 alone or both bits outside the opcode
       * mask. */
      LCO_PACK_FIELD(RK8, c);
      LCO_PACK_FIELD(VJ8, b);
      LCO_PACK_FIELD(VD8, a);
      break;
   }
   case LCO_FORMAT_ATOMIC_V_FLAT:
      if (!lco_pack_reg(&instr->defs[0], LCO_REG_VGPR, &a) ||
          !lco_pack_reg(&instr->srcs[0], LCO_REG_VGPR, &b) ||
          !lco_pack_aligned_consecutive(instr->srcs + 1, 2, 2,
                                        LCO_REG_VGPR, &c) ||
          !lco_pack_aligned_consecutive(instr->srcs + 3, 2, 2,
                                        LCO_REG_SGPR, &d))
         return lco_pack_error(
            error, error_size,
            "%s requires a VGPR result/data, absolute VGPR address pair, and zero SGPR pair",
            info->name);
      LCO_PACK_FIELD(VA8, b);
      LCO_PACK_FIELD(RK8, d);
      LCO_PACK_FIELD(VJ8, c);
      LCO_PACK_FIELD(VD8, a);
      break;
   case LCO_FORMAT_ATOMIC_V_FLAT_CMPSWAP:
      if (!lco_pack_reg(&instr->defs[0], LCO_REG_VGPR, &a) ||
          !lco_pack_aligned_consecutive(instr->srcs, 2, 2, LCO_REG_VGPR,
                                        &b) ||
          !lco_pack_aligned_consecutive(instr->srcs + 2, 2, 2,
                                        LCO_REG_VGPR, &c) ||
          !lco_pack_aligned_consecutive(instr->srcs + 4, 2, 2,
                                        LCO_REG_SGPR, &d))
         return lco_pack_error(
            error, error_size,
            "%s requires a VGPR result, compare/replacement pair, absolute VGPR address pair, and zero SGPR pair",
            info->name);
      LCO_PACK_FIELD(VA8, b);
      LCO_PACK_FIELD(RK8, d);
      LCO_PACK_FIELD(VJ8, c);
      LCO_PACK_FIELD(VD8, a);
      break;
   case LCO_FORMAT_ATOMIC_V_FLAT_WIDE:
      if (!lco_pack_aligned_consecutive(instr->defs, 2, 2, LCO_REG_VGPR,
                                        &a) ||
          !lco_pack_aligned_consecutive(instr->srcs, 2, 2, LCO_REG_VGPR,
                                        &b) ||
          !lco_pack_aligned_consecutive(instr->srcs + 2, 2, 2,
                                        LCO_REG_VGPR, &c) ||
          !lco_pack_aligned_consecutive(instr->srcs + 4, 2, 2,
                                        LCO_REG_SGPR, &d))
         return lco_pack_error(
            error, error_size,
            "%s requires VGPR result/data pairs, an absolute VGPR address pair, and zero SGPR pair",
            info->name);
      LCO_PACK_FIELD(VA8, b);
      LCO_PACK_FIELD(RK8, d);
      LCO_PACK_FIELD(VJ8, c);
      LCO_PACK_FIELD(VD8, a);
      break;
   case LCO_FORMAT_ATOMIC_V_FLAT_CMPSWAP_WIDE:
      if (!lco_pack_aligned_consecutive(instr->defs, 2, 2, LCO_REG_VGPR,
                                        &a) ||
          !lco_pack_aligned_consecutive(instr->srcs, 4, 4, LCO_REG_VGPR,
                                        &b) ||
          !lco_pack_aligned_consecutive(instr->srcs + 4, 2, 2,
                                        LCO_REG_VGPR, &c) ||
          !lco_pack_aligned_consecutive(instr->srcs + 6, 2, 2,
                                        LCO_REG_SGPR, &d))
         return lco_pack_error(
            error, error_size,
            "%s requires a VGPR result pair, compare/replacement quad, absolute VGPR address pair, and zero SGPR pair",
            info->name);
      LCO_PACK_FIELD(VA8, b);
      LCO_PACK_FIELD(RK8, d);
      LCO_PACK_FIELD(VJ8, c);
      LCO_PACK_FIELD(VD8, a);
      break;
   case LCO_FORMAT_STORE_V_FLAT: {
      const unsigned components = instr->num_srcs - 4;
      const unsigned alignment =
         components == 2 || components == 4 ? components : 1;
      if (!components || components > 4 ||
          !lco_pack_aligned_consecutive(instr->srcs, components, alignment,
                                        LCO_REG_VGPR, &a) ||
          !lco_pack_aligned_consecutive(instr->srcs + components, 2, 2,
                                        LCO_REG_VGPR, &b) ||
          !lco_pack_aligned_consecutive(instr->srcs + components + 2, 2, 2,
                                        LCO_REG_SGPR, &c))
         return lco_pack_error(
            error, error_size,
            "%s requires an aligned VGPR data group, absolute VGPR address pair, and zero SGPR pair",
            info->name);
      LCO_PACK_FIELD(VJ8, a);
      LCO_PACK_FIELD(RA8, c);
      LCO_PACK_FIELD(VK8, b);
      break;
   }
   default:
      return false;
   }
   return true;
}

bool
lco_pack_buffer_memory(const struct lco_instr *instr,
                       const struct lco_opcode_info *info,
                       struct lg200_instruction *instruction,
                       char *error, size_t error_size)
{
   uint32_t a = 0, b = 0, c = 0, d = 0, e = 0;
   switch (info->format) {
   case LCO_FORMAT_LOAD_V_BUFF: {
      const unsigned alignment =
         instr->num_defs == 2 || instr->num_defs == 4 ? instr->num_defs : 1;
      if (!lco_pack_aligned_consecutive(instr->defs, instr->num_defs,
                                        alignment, LCO_REG_VGPR, &a) ||
          !lco_pack_reg(&instr->srcs[0], LCO_REG_VGPR, &b) ||
          !lco_pack_reg(&instr->srcs[1], LCO_REG_SGPR, &c) ||
          c > UINT8_MAX - 3 || c % 4 ||
          !lco_pack_constant(&instr->srcs[2], 0xfff, &d))
         return lco_pack_error(error, error_size,
                               "%s requires aligned VGPR results, a byte-offset VGPR, and a four-SGPR descriptor",
                               info->name);
      /* The PS form uses the byte-offset source with offen and bl1.
       * Omitting bl1 produces an encodable but non-working instruction. */
      instruction->inst_lo |= b << 16;
      LCO_PACK_FIELD(M_OFFEN1, 1);
      LCO_PACK_FIELD(M_BL11, 1);
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(RJ8, c);
      LCO_PACK_FIELD(RK8, UINT32_C(0x66));
      LCO_PACK_FIELD(UO12, d);
      break;
   }
   case LCO_FORMAT_LOAD_V_BUFF_SUBWORD: {
      /* Sub-word access: RK8 + RJ8x4 + VD8 + UO12 and no index operand.  RK8
       * is the zero source (as in the 32-bit load), the descriptor base sits
       * in RJ8 (four consecutive SGPRs, dword aligned) and the constant offset
       * in UO12; offen is set because the UO12 offset operand is used. */
      if (!lco_pack_reg(&instr->defs[0], LCO_REG_VGPR, &a) ||
          !lco_pack_reg(&instr->srcs[0], LCO_REG_SGPR, &c) ||
          c > UINT8_MAX - 3 || c % 4 ||
          !lco_pack_constant(&instr->srcs[1], 0xfff, &d))
         return lco_pack_error(
            error, error_size,
            "%s requires a VGPR result, a four-SGPR descriptor, and a 12-bit offset",
            info->name);
      LCO_PACK_FIELD(RK8, UINT32_C(0x66));
      LCO_PACK_FIELD(RJ8, c);
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(UO12, d);
      LCO_PACK_FIELD(M_OFFEN1, 1);
      /* The 16/32-bit buffer loads carry bl1 alongside offen, and the
       * sub-word load needs the same tuple. */
      LCO_PACK_FIELD(M_BL11, 1);
      break;
   }
   case LCO_FORMAT_ATOMIC_V_BUFF:
      if (!lco_pack_reg(&instr->defs[0], LCO_REG_VGPR, &a) ||
          !lco_pack_reg(&instr->srcs[0], LCO_REG_VGPR, &e) || a != e ||
          !lco_pack_aligned_consecutive(instr->srcs + 1, 4, 4, LCO_REG_SGPR,
                                        &b) ||
          !lco_pack_reg(&instr->srcs[5], LCO_REG_SGPR, &c) ||
          !lco_pack_constant(&instr->srcs[6], 0xfff, &d))
         return lco_pack_error(
            error, error_size,
            "%s requires a two-address VGPR VD, four-SGPR descriptor, scalar offset, and UO12",
            info->name);
      /* The PS tuple is a scalar-address, two-address RMW: VD supplies both
       * the incoming data and the returned old value; VQ is the architectural
       * zero source, and bl1 selects the RMW return. */
      LCO_PACK_FIELD(RK8, c);
      LCO_PACK_FIELD(RJ8, b);
      LCO_PACK_FIELD(VQ8, UINT32_C(0x66));
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(UO12, d);
      LCO_PACK_FIELD(M_BL11, 1);
      break;
   case LCO_FORMAT_ATOMIC_V_BUFF_CMPSWAP:
      if (!lco_pack_aligned_consecutive(instr->defs, 2, 2, LCO_REG_VGPR,
                                        &a) ||
          !lco_pack_aligned_consecutive(instr->srcs, 2, 2, LCO_REG_VGPR,
                                        &e) || a != e ||
          !lco_pack_aligned_consecutive(instr->srcs + 2, 4, 4, LCO_REG_SGPR,
                                        &b) ||
          !lco_pack_reg(&instr->srcs[6], LCO_REG_SGPR, &c) ||
          !lco_pack_constant(&instr->srcs[7], 0xfff, &d))
         return lco_pack_error(
            error, error_size,
            "%s requires a two-address aligned VGPR compare/replacement pair, four-SGPR descriptor, scalar offset, and UO12",
            info->name);
      LCO_PACK_FIELD(RK8, c);
      LCO_PACK_FIELD(RJ8, b);
      LCO_PACK_FIELD(VQ8, UINT32_C(0x66));
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(UO12, d);
      LCO_PACK_FIELD(M_BL11, 1);
      break;
   case LCO_FORMAT_ATOMIC_V_BUFF_WIDE:
      if (!lco_pack_aligned_consecutive(instr->defs, 2, 2, LCO_REG_VGPR,
                                        &a) ||
          !lco_pack_aligned_consecutive(instr->srcs, 2, 2, LCO_REG_VGPR,
                                        &e) || a != e ||
          !lco_pack_aligned_consecutive(instr->srcs + 2, 4, 4,
                                        LCO_REG_SGPR, &b) ||
          !lco_pack_reg(&instr->srcs[6], LCO_REG_SGPR, &c) ||
          !lco_pack_constant(&instr->srcs[7], 0xfff, &d))
         return lco_pack_error(
            error, error_size,
            "%s requires a two-address aligned VGPR pair, four-SGPR descriptor, scalar offset, and UO12",
            info->name);
      LCO_PACK_FIELD(RK8, c);
      LCO_PACK_FIELD(RJ8, b);
      LCO_PACK_FIELD(VQ8, UINT32_C(0x66));
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(UO12, d);
      LCO_PACK_FIELD(M_BL11, 1);
      break;
   case LCO_FORMAT_ATOMIC_V_BUFF_CMPSWAP_WIDE:
      if (!lco_pack_aligned_consecutive(instr->defs, 4, 4, LCO_REG_VGPR,
                                        &a) ||
          !lco_pack_aligned_consecutive(instr->srcs, 4, 4, LCO_REG_VGPR,
                                        &e) || a != e ||
          !lco_pack_aligned_consecutive(instr->srcs + 4, 4, 4,
                                        LCO_REG_SGPR, &b) ||
          !lco_pack_reg(&instr->srcs[8], LCO_REG_SGPR, &c) ||
          !lco_pack_constant(&instr->srcs[9], 0xfff, &d))
         return lco_pack_error(
            error, error_size,
            "%s requires a two-address aligned VGPR compare/replacement quad, four-SGPR descriptor, scalar offset, and UO12",
            info->name);
      LCO_PACK_FIELD(RK8, c);
      LCO_PACK_FIELD(RJ8, b);
      /* cmpswap_b64 carries zero in the print-ignored VQ byte; do not
       * synthesize the ordinary atomic zero selector here. */
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(UO12, d);
      LCO_PACK_FIELD(M_BL11, 1);
      break;
   default:
      return false;
   }
   return true;
}

bool
lco_pack_buffer_store(const struct lco_instr *instr,
      const struct lco_opcode_info *info,
      struct lg200_instruction *instruction, char *error,
      size_t error_size)
{
   uint32_t a = 0, b = 0, c = 0, d = 0, e = 0;
   switch (info->format) {
   case LCO_FORMAT_STORE_V_BUFF_BL: {
      const unsigned components = instr->num_srcs - 3;
      const unsigned alignment =
         components == 2 || components == 4 ? components : 1;
      if (!lco_pack_aligned_consecutive(instr->srcs, components, alignment,
                                        LCO_REG_VGPR, &a) ||
          !lco_pack_reg(&instr->srcs[components], LCO_REG_VGPR, &b) ||
          !lco_pack_reg(&instr->srcs[components + 1], LCO_REG_SGPR, &c) ||
          c > UINT8_MAX - 3 || c % 4 ||
          !lco_pack_constant(&instr->srcs[components + 2], 0xfff, &d))
         return lco_pack_error(
            error, error_size,
            "%s requires aligned VGPR data, a byte-offset VGPR, and a four-SGPR descriptor",
            info->name);
      /* The xfb store form: offen + bl1 + bl2. */
      instruction->inst_lo |= b << 16;
      LCO_PACK_FIELD(M_OFFEN1, 1);
      LCO_PACK_FIELD(M_BL11, 1);
      LCO_PACK_FIELD(M_BL21, 1);
      LCO_PACK_FIELD(VJ8, a);
      LCO_PACK_FIELD(RK8, c);
      LCO_PACK_FIELD(RA8, UINT32_C(0x66));
      LCO_PACK_FIELD(UO12, d);
      break;
   }
   case LCO_FORMAT_STORE_V_BUFF: {
      const unsigned components = instr->num_srcs - 3;
      const unsigned alignment =
         components == 2 || components == 4 ? components : 1;
      if (!lco_pack_aligned_consecutive(instr->srcs, components, alignment,
                                        LCO_REG_VGPR, &a) ||
          !lco_pack_reg(&instr->srcs[components], LCO_REG_VGPR, &b) ||
          !lco_pack_reg(&instr->srcs[components + 1], LCO_REG_SGPR, &c) ||
          c > UINT8_MAX - 3 || c % 4 ||
          !lco_pack_constant(&instr->srcs[components + 2], 0xfff, &d))
         return lco_pack_error(
            error, error_size,
            "%s requires aligned VGPR data, a byte-offset VGPR, and a four-SGPR descriptor",
            info->name);
      /* The PS form carries vaddr in the otherwise hidden byte and requires
       * the same offen + bl1 tuple as the loads. */
      instruction->inst_lo |= b << 16;
      LCO_PACK_FIELD(M_OFFEN1, 1);
      LCO_PACK_FIELD(M_BL11, 1);
      LCO_PACK_FIELD(VJ8, a);
      LCO_PACK_FIELD(RK8, c);
      LCO_PACK_FIELD(RA8, UINT32_C(0x66));
      LCO_PACK_FIELD(UO12, d);
      break;
   }
   case LCO_FORMAT_STORE_V_BUFF_SUBWORD: {
      /* The 8-bit store names its byte offset in RA8, not in the VQ8 field
       * the wider stores use.  Shape: data VGPR, byte-offset VGPR, four-SGPR
       * descriptor, 12-bit constant offset. */
      if (!lco_pack_reg(&instr->srcs[0], LCO_REG_VGPR, &b) ||
          !lco_pack_reg(&instr->srcs[1], LCO_REG_VGPR, &e) ||
          !lco_pack_reg(&instr->srcs[2], LCO_REG_SGPR, &c) ||
          c > UINT8_MAX - 3 || c % 4 ||
          !lco_pack_constant(&instr->srcs[3], 0xfff, &d))
         return lco_pack_error(
            error, error_size,
            "%s requires a data VGPR, a byte-offset VGPR, a four-SGPR descriptor, and a 12-bit offset",
            info->name);
      LCO_PACK_FIELD(RA8, e);
      LCO_PACK_FIELD(RK8, c);
      LCO_PACK_FIELD(VJ8, b);
      LCO_PACK_FIELD(UO12, d);
      LCO_PACK_FIELD(M_OFFEN1, 1);
      /* The RA8/UO12 address semantics of this 8-bit store are not
       * established, so the width pass never widens an 8-bit store to this
       * form (lco_narrow_mem_access_size_align); the default path keeps the
       * 32-bit compare-swap.  The packer stays for the format and for the
       * selector unit test. */
      break;
   }
   case LCO_FORMAT_LOAD_V_BUFF_FMTDESC: {
      const unsigned alignment =
         instr->num_defs == 2 || instr->num_defs == 4 ? instr->num_defs : 1;
      if (!lco_pack_aligned_consecutive(instr->defs, instr->num_defs,
                                        alignment, LCO_REG_VGPR, &a) ||
          !lco_pack_reg(&instr->srcs[0], LCO_REG_VGPR, &b) ||
          !lco_pack_reg(&instr->srcs[1], LCO_REG_SGPR, &c) ||
          c > UINT8_MAX - 3 || c % 4 ||
          !lco_pack_constant(&instr->srcs[2], 0xfff, &d))
         return lco_pack_error(error, error_size,
                               "%s requires aligned VGPR results and a four-SGPR descriptor",
                               info->name);
      /* Formatted loads require bit 27 and use VQ8 as the element index. */
      instruction->inst_lo |= b << 16;
      LCO_PACK_FIELD(M_IDXEN1, 1);
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(RJ8, c);
      LCO_PACK_FIELD(RK8, UINT32_C(0x66));
      LCO_PACK_FIELD(UO12, d);
      break;
   }
   default:
      return false;
   }
   return true;
}

bool
lco_pack_scalar_memory(const struct lco_instr *instr,
      const struct lco_opcode_info *info,
      struct lg200_instruction *instruction, char *error,
      size_t error_size)
{
   uint32_t a = 0, b = 0, c = 0, d = 0;
   switch (info->format) {
   case LCO_FORMAT_LOAD_SM_INTERP:
      if (!lco_pack_reg(&instr->defs[0], LCO_REG_VGPR, &a) ||
          !lco_pack_reg(&instr->srcs[0], LCO_REG_SGPR, &b) ||
          !lco_pack_constant(&instr->srcs[1], UINT8_MAX, &c))
         return lco_pack_error(error, error_size,
                               "%s operands exceed the reviewed 8-bit fields",
                               info->name);
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(RJ8, b);
      LCO_PACK_FIELD(UO8, c);
      break;
   case LCO_FORMAT_SM_PERM:
      if (!lco_pack_reg(&instr->defs[0], LCO_REG_VGPR, &a) ||
          !lco_pack_reg(&instr->srcs[0], LCO_REG_VGPR, &b) ||
          !lco_pack_reg(&instr->srcs[1], LCO_REG_VGPR, &c))
         return lco_pack_error(
            error, error_size,
            "%s requires an 8-bit VGPR destination, data source, and byte-address source",
            info->name);
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(VK8, b);
      LCO_PACK_FIELD(VJ8, c);
      break;
   case LCO_FORMAT_SM_MEM: {
      /* Shared-memory load/store.  A load writes VD8 from the VJ8 byte
       * address; a store reads VJ8 data at the VK8 byte address; PJ2 is the
       * execution-mask register index.  The address is an ordinary byte
       * offset in a VGPR - the compiler scales a dword index by 4 - and there
       * is no shared base register: the launch supplies the segment. */
      if (info->num_defs > 0) {
         const unsigned width = info->num_defs;
         if (!lco_pack_consecutive(instr->defs, width, LCO_REG_VGPR, &a) ||
             !lco_pack_reg(&instr->srcs[0], LCO_REG_VGPR, &b))
            return lco_pack_error(
               error, error_size,
               "%s requires a VGPR result and a byte-address VGPR", info->name);
         LCO_PACK_FIELD(VD8, a);
         LCO_PACK_FIELD(VJ8, b);
      } else {
         const unsigned width = info->num_srcs - 1;
         if (!lco_pack_consecutive(instr->srcs, width, LCO_REG_VGPR, &b) ||
             !lco_pack_reg(&instr->srcs[width], LCO_REG_VGPR, &c))
            return lco_pack_error(
               error, error_size,
               "%s requires a data VGPR and a byte-address VGPR", info->name);
         LCO_PACK_FIELD(VJ8, b);
         LCO_PACK_FIELD(VK8, c);
      }
      break;
   }
   case LCO_FORMAT_SM_ATOMIC: {
      /* Shared-memory atomic.  The first source is the data group and the one
       * after it is the byte address, the opposite of sm_mem's convention, and
       * the field names do not help because VJ8/VK8 land differently here
       * than in the shared-memory store.  The operand slots map to fields as
       * slot1 -> VD8 (old value), slot2 -> VJ8, slot3 -> VK8, so VJ8 holds
       * the address and VK8 the data. */
      const unsigned width = info->num_defs;
      if (!lco_pack_consecutive(instr->defs, width, LCO_REG_VGPR, &a) ||
          !lco_pack_consecutive(instr->srcs, width, LCO_REG_VGPR, &b) ||
          !lco_pack_reg(&instr->srcs[width], LCO_REG_VGPR, &c))
         return lco_pack_error(
            error, error_size,
            "%s requires consecutive VGPR result/data groups and a byte-address VGPR",
            info->name);
      LCO_PACK_FIELD(VD8, a);
      LCO_PACK_FIELD(VJ8, c);   /* byte address */
      LCO_PACK_FIELD(VK8, b);   /* data */
      break;
   }
   case LCO_FORMAT_SM_ATOMIC_CMPSWAP: {
      /* Shared-memory compare-swap.  Sources are (expected, desired, address)
       * and the layout is the sm_atomic one plus VA8, which holds the EXPECTED
       * value; VK8 holds the desired one.
       *
       * The width comes from the result: one VGPR for the 32-bit form, a pair
       * for the 64-bit one, with the expected/desired pairs following and a
       * single address VGPR at the end. */
      const unsigned width = info->num_defs;
      if (!lco_pack_consecutive(instr->defs, width, LCO_REG_VGPR, &a) ||
          !lco_pack_consecutive(instr->srcs, width, LCO_REG_VGPR, &b) ||
          !lco_pack_consecutive(&instr->srcs[width], width, LCO_REG_VGPR, &c) ||
          !lco_pack_reg(&instr->srcs[width * 2], LCO_REG_VGPR, &d))
         return lco_pack_error(
            error, error_size,
            "%s requires VGPR expected/desired groups and a byte-address VGPR",
            info->name);
      LCO_PACK_FIELD(VD8, a);   /* old value out */
      LCO_PACK_FIELD(VJ8, d);   /* byte address */
      LCO_PACK_FIELD(VA8, b);   /* expected */
      LCO_PACK_FIELD(VK8, c);   /* desired */
      break;
   }
   default:
      return false;
   }
   return true;
}
