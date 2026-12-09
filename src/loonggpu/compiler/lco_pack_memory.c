/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_pack_internal.h"

#include "lco_debug.h"

/* Memory formats are not field tables (WP-27b).
 *
 * The lane-ALU formats became data because each operand is one register or
 * constant in one field.  A memory format is the opposite shape: the address is
 * an aligned VGPR pair, the descriptor a pair of SGPRs, the result group one,
 * two or four consecutive VGPRs depending on the opcode, and the alignment
 * requirement follows the width (a b128 load needs 4-alignment, a b32 load
 * does not).  None of that is expressible as a row of
 * struct lco_pack_field_spec, which names one def or source, one field and one
 * operand class: 40 of this file's field values come out of
 * lco_pack_aligned_consecutive()/lco_pack_consecutive(), not out of an operand.
 *
 * What the table would need first: a tuple kind that takes its length and its
 * alignment from the opcode info (def_group_size/src_group_size,
 * def_group_alignment/src_group_alignment) rather than from the row, and a
 * validation hook that reports the whole group when one element is wrong.
 * That is a change to lco_pack_fields() and to the row struct, and it belongs
 * with whoever owns the model, so the format bodies stay hand-written and are
 * documented here instead of being half-converted.
 */

/* sm_perm: VD8 result, VK8 data, VJ8 byte address - three single VGPRs. */
static const struct lco_pack_field_spec sm_perm_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_D8, 0, true, 0 },
   { LG200_FIELD_VK8, LCO_PACK_OP_VGPR_SRC, 0, false, 0 },
   { LG200_FIELD_VJ8, LCO_PACK_OP_VGPR_SRC, 1, false, 0 },
};

static const struct lco_pack_format_table sm_perm_table = {
   sm_perm_fields,
   sizeof(sm_perm_fields) / sizeof(sm_perm_fields[0]),
   NULL,
};

/* The flat-memory formats as field tables (WP-27c).  Each is a result group
 * plus an absolute address pair plus the zero selector pair, in the order the
 * ISA row lays them out; the widths and the alignment come from the
 * instruction (a b128 load writes four consecutive, four-aligned VGPRs, a b32
 * load one), which is the tuple extension this file asked for in WP-27b. */
static const struct lco_pack_field_spec load_v_flat_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_RUN, 0, true, 0, 0, LCO_PACK_ALIGN_WIDTH,
     true },
   { LG200_FIELD_VJ8, LCO_PACK_OP_VGPR_RUN, 0, false, 0, 2, 2, false },
   /* Constant zero selector: addressing.md (Flat) requires the architectural
    * zero selector 0x66 when no base is used.  The IR operand stays (a future
    * base form flips this field back to SGPR_RUN); the selector is encoding,
    * not a value. */
   { LG200_FIELD_RK8, LCO_PACK_OP_CONSTANT, 0, false, LCO_PACK_FIXED_ZERO_SELECTOR, 0, 0,
     false },
};

static const struct lco_pack_field_spec atomic_v_flat_fields[] = {
   { LG200_FIELD_VA8, LCO_PACK_OP_VGPR_SRC, 0, false, 0, 0, 0, false },
   { LG200_FIELD_VJ8, LCO_PACK_OP_VGPR_RUN, 1, false, 0, 2, 2, false },
   { LG200_FIELD_RK8, LCO_PACK_OP_CONSTANT, 0, false, LCO_PACK_FIXED_ZERO_SELECTOR, 0, 0, false },
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_D8, 0, true, 0, 0, 0, false },
};

static const struct lco_pack_field_spec atomic_v_flat_cmpswap_fields[] = {
   { LG200_FIELD_VA8, LCO_PACK_OP_VGPR_SRC, 0, false, 0, 0, 0, false },
   { LG200_FIELD_VJ8, LCO_PACK_OP_VGPR_RUN, 2, false, 0, 2, 2, false },
   { LG200_FIELD_RK8, LCO_PACK_OP_CONSTANT, 0, false, LCO_PACK_FIXED_ZERO_SELECTOR, 0, 0, false },
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_D8, 0, true, 0, 0, 0, false },
};

static const struct lco_pack_field_spec atomic_v_flat_wide_fields[] = {
   { LG200_FIELD_VA8, LCO_PACK_OP_VGPR_RUN, 0, false, 0, 2, 2, false },
   { LG200_FIELD_VJ8, LCO_PACK_OP_VGPR_RUN, 2, false, 0, 2, 2, false },
   { LG200_FIELD_RK8, LCO_PACK_OP_CONSTANT, 0, false, LCO_PACK_FIXED_ZERO_SELECTOR, 0, 0, false },
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_RUN, 0, true, 0, 2, 2, false },
};

static const struct lco_pack_field_spec atomic_v_flat_cmpswap_wide_fields[] = {
   { LG200_FIELD_VA8, LCO_PACK_OP_VGPR_RUN, 0, false, 0, 4, 4, false },
   { LG200_FIELD_VJ8, LCO_PACK_OP_VGPR_RUN, 4, false, 0, 2, 2, false },
   { LG200_FIELD_RK8, LCO_PACK_OP_CONSTANT, 0, false, LCO_PACK_FIXED_ZERO_SELECTOR, 0, 0, false },
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_RUN, 0, true, 0, 2, 2, false },
};

static const struct lco_pack_format_table load_v_flat_table = {
   load_v_flat_fields,
   sizeof(load_v_flat_fields) / sizeof(load_v_flat_fields[0]),
   NULL,
};
static const struct lco_pack_format_table atomic_v_flat_table = {
   atomic_v_flat_fields,
   sizeof(atomic_v_flat_fields) / sizeof(atomic_v_flat_fields[0]),
   NULL,
};
static const struct lco_pack_format_table atomic_v_flat_cmpswap_table = {
   atomic_v_flat_cmpswap_fields,
   sizeof(atomic_v_flat_cmpswap_fields) / sizeof(atomic_v_flat_cmpswap_fields[0]),
   NULL,
};
static const struct lco_pack_format_table atomic_v_flat_wide_table = {
   atomic_v_flat_wide_fields,
   sizeof(atomic_v_flat_wide_fields) / sizeof(atomic_v_flat_wide_fields[0]),
   NULL,
};
static const struct lco_pack_format_table atomic_v_flat_cmpswap_wide_table = {
   atomic_v_flat_cmpswap_wide_fields,
   sizeof(atomic_v_flat_cmpswap_wide_fields) /
      sizeof(atomic_v_flat_cmpswap_wide_fields[0]),
   NULL,
};

bool
lco_pack_flat_memory(const struct lco_instr *instr,
                     const struct lco_opcode_info *info,
                     struct lg200_instruction *instruction, char *error,
                     size_t error_size)
{
   switch (info->format) {
   case LCO_FORMAT_LOAD_V_FLAT:
      return lco_pack_fields(instr, info, &load_v_flat_table, instruction,
                             error, error_size);
   case LCO_FORMAT_ATOMIC_V_FLAT:
      return lco_pack_fields(instr, info, &atomic_v_flat_table, instruction,
                             error, error_size);
   case LCO_FORMAT_ATOMIC_V_FLAT_CMPSWAP:
      return lco_pack_fields(instr, info, &atomic_v_flat_cmpswap_table,
                             instruction, error, error_size);
   case LCO_FORMAT_ATOMIC_V_FLAT_WIDE:
      return lco_pack_fields(instr, info, &atomic_v_flat_wide_table,
                             instruction, error, error_size);
   case LCO_FORMAT_ATOMIC_V_FLAT_CMPSWAP_WIDE:
      return lco_pack_fields(instr, info, &atomic_v_flat_cmpswap_wide_table,
                             instruction, error, error_size);
   case LCO_FORMAT_STORE_V_FLAT: {
      uint32_t data, address;
      const unsigned components = instr->num_srcs - 4;
      const unsigned alignment =
         components == 2 || components == 4 ? components : 1;
      if (!components || components > 4 ||
          !lco_pack_aligned_consecutive(instr->srcs, components, alignment,
                                        LCO_REG_VGPR, &data) ||
          !lco_pack_aligned_consecutive(instr->srcs + components, 2, 2,
                                        LCO_REG_VGPR, &address))
         return lco_pack_error(
            error, error_size,
            "%s requires an aligned VGPR data group, absolute VGPR address pair, and zero SGPR pair",
            info->name);
      LCO_PACK_FIELD(VJ8, data);
      LCO_PACK_FIELD(RA8, LCO_PACK_FIXED_ZERO_SELECTOR);
      LCO_PACK_FIELD(VK8, address);
      return true;
   }
   default:
      return false;
   }
}

/* The element index occupies VQ8 on c1. The wider legacy carriers put the
 * same register in a print-ignored byte. RJ8 names the four-aligned base
 * of a four-SGPR descriptor. */
static const struct lco_pack_field_spec load_v_buff_fmtdesc_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_RUN, 0, true, 0, 0, LCO_PACK_ALIGN_WIDTH,
     true },
   { LG200_FIELD_VQ8, LCO_PACK_OP_VGPR_SRC, 0, false, 0, 0, 0, false },
   { LG200_FIELD_RJ8, LCO_PACK_OP_SGPR_D4, 1, false, 0, 0, 0, false },
   { LG200_FIELD_RK8, LCO_PACK_OP_CONSTANT, 0, false, UINT32_C(0x66), 0, 0,
     false },
   { LG200_FIELD_UO12, LCO_PACK_OP_IMM12, 2, false, 0, 0, 0, false },
   { LG200_FIELD_M_IDXEN1, LCO_PACK_OP_CONSTANT, 0, false, 1, 0, 0, false },
};
static const struct lco_pack_format_table load_v_buff_fmtdesc_table = {
   load_v_buff_fmtdesc_fields,
   sizeof(load_v_buff_fmtdesc_fields) / sizeof(load_v_buff_fmtdesc_fields[0]),
   NULL,
};

/* store_v_buff_subword: data, byte offset, descriptor base, twelve-bit offset,
 * offen.  Same descriptor rule as above. */
static const struct lco_pack_field_spec store_v_buff_subword_fields[] = {
   { LG200_FIELD_VJ8, LCO_PACK_OP_VGPR_SRC, 0, false, 0, 0, 0, false },
   { LG200_FIELD_RA8, LCO_PACK_OP_VGPR_SRC, 1, false, 0, 0, 0, false },
   { LG200_FIELD_RK8, LCO_PACK_OP_SGPR_D4, 2, false, 0, 0, 0, false },
   { LG200_FIELD_UO12, LCO_PACK_OP_IMM12, 3, false, 0, 0, 0, false },
   { LG200_FIELD_M_OFFEN1, LCO_PACK_OP_CONSTANT, 0, false, 1, 0, 0, false },
};
static const struct lco_pack_format_table store_v_buff_subword_table = {
   store_v_buff_subword_fields,
   sizeof(store_v_buff_subword_fields) / sizeof(store_v_buff_subword_fields[0]),
   NULL,
};

/* load_v_buff: an aligned result run, the byte-offset register in VQ8, the
 * descriptor base and the twelve-bit offset.  The 0x66 zero selector and the offen/bl1 modifier
 * bits are constants the encoding requires.  The descriptor is ONE register
 * that must be four-aligned with room for three more (SGPR_D4), not a run. */
static const struct lco_pack_field_spec load_v_buff_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_RUN, 0, true, 0, 0, LCO_PACK_ALIGN_WIDTH,
     true, 0, 0 },
   { LG200_FIELD_VQ8, LCO_PACK_OP_VGPR_SRC, 0, false, 0, 0, 0, false, 0, 0 },
   { LG200_FIELD_RJ8, LCO_PACK_OP_SGPR_D4, 1, false, 0, 0, 0, false, 0, 0 },
   { LG200_FIELD_RK8, LCO_PACK_OP_CONSTANT, 0, false, UINT32_C(0x66), 0, 0,
     false, 0, 0 },
   { LG200_FIELD_UO12, LCO_PACK_OP_IMM12, 2, false, 0, 0, 0, false, 0, 0 },
   { LG200_FIELD_M_OFFEN1, LCO_PACK_OP_CONSTANT, 0, false, 1, 0, 0, false, 0,
     0 },
   { LG200_FIELD_M_BL11, LCO_PACK_OP_CONSTANT, 0, false, 1, 0, 0, false, 0, 0 },
};
static const struct lco_pack_format_table load_v_buff_table = {
   load_v_buff_fields,
   sizeof(load_v_buff_fields) / sizeof(load_v_buff_fields[0]),
   NULL,
};

/* load_v_buff_subword: no index operand, so the descriptor is RJ8 and the
 * offset UO12; the same selector and modifier bits. */
static const struct lco_pack_field_spec load_v_buff_subword_fields[] = {
   { LG200_FIELD_RK8, LCO_PACK_OP_CONSTANT, 0, false, UINT32_C(0x66), 0, 0,
     false, 0, 0 },
   { LG200_FIELD_RJ8, LCO_PACK_OP_SGPR_D4, 0, false, 0, 0, 0, false, 0, 0 },
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_D8, 0, true, 0, 0, 0, false, 0, 0 },
   { LG200_FIELD_UO12, LCO_PACK_OP_IMM12, 1, false, 0, 0, 0, false, 0, 0 },
   { LG200_FIELD_M_OFFEN1, LCO_PACK_OP_CONSTANT, 0, false, 1, 0, 0, false, 0,
     0 },
   { LG200_FIELD_M_BL11, LCO_PACK_OP_CONSTANT, 0, false, 1, 0, 0, false, 0, 0 },
};
static const struct lco_pack_format_table load_v_buff_subword_table = {
   load_v_buff_subword_fields,
   sizeof(load_v_buff_subword_fields) / sizeof(load_v_buff_subword_fields[0]),
   NULL,
};

/* The buffer atomics (WP-27d).  All four are two-address: the definition's
 * register is also the inbound data register, so the row that would name the
 * source is a NO_FIELD validation whose value must equal the definition's
 * (equals_row = 1 + 0).  None of them has a VA8 field, and all four write the
 * family's architectural zero selector 0x66 into low-word bits 23:16. */
static const struct lco_pack_field_spec atomic_v_buff_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_D8, 0, true, 0, 0, 0, false, 0, 0, 0 },
   { LCO_PACK_NO_FIELD, LCO_PACK_OP_VGPR_SRC, 0, false, 0, 0, 0, false, 0, 0, 1 },
   { LG200_FIELD_RJ8, LCO_PACK_OP_SGPR_RUN, 1, false, 0, 4, 4, false, 0, 0, 0 },
   { LG200_FIELD_RK8, LCO_PACK_OP_SGPR_D8, 5, false, 0, 0, 0, false, 0, 0, 0 },
   { LG200_FIELD_UO12, LCO_PACK_OP_IMM12, 6, false, 0, 0, 0, false, 0, 0, 0 },
   { LG200_FIELD_VQ8, LCO_PACK_OP_CONSTANT, 0, false,
     UINT32_C(0x66), 0, 0, false, 0, 0, 0 },
   { LG200_FIELD_M_BL11, LCO_PACK_OP_CONSTANT, 0, false, 1, 0, 0, false, 0, 0,
     0 },
};
static const struct lco_pack_format_table atomic_v_buff_table = {
   atomic_v_buff_fields,
   sizeof(atomic_v_buff_fields) / sizeof(atomic_v_buff_fields[0]),
   NULL,
};

static const struct lco_pack_field_spec atomic_v_buff_cmpswap_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_RUN, 0, true, 0, 2, 2, false, 0, 0, 0 },
   { LCO_PACK_NO_FIELD, LCO_PACK_OP_VGPR_RUN, 0, false, 0, 2, 2, false, 0, 0,
     1 },
   { LG200_FIELD_RJ8, LCO_PACK_OP_SGPR_RUN, 2, false, 0, 4, 4, false, 0, 0, 0 },
   { LG200_FIELD_RK8, LCO_PACK_OP_SGPR_D8, 6, false, 0, 0, 0, false, 0, 0, 0 },
   { LG200_FIELD_UO12, LCO_PACK_OP_IMM12, 7, false, 0, 0, 0, false, 0, 0, 0 },
   { LG200_FIELD_VQ8, LCO_PACK_OP_CONSTANT, 0, false,
     UINT32_C(0x66), 0, 0, false, 0, 0, 0 },
   { LG200_FIELD_M_BL11, LCO_PACK_OP_CONSTANT, 0, false, 1, 0, 0, false, 0, 0,
     0 },
};
static const struct lco_pack_format_table atomic_v_buff_cmpswap_table = {
   atomic_v_buff_cmpswap_fields,
   sizeof(atomic_v_buff_cmpswap_fields) /
      sizeof(atomic_v_buff_cmpswap_fields[0]),
   NULL,
};

static const struct lco_pack_field_spec atomic_v_buff_wide_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_RUN, 0, true, 0, 2, 2, false, 0, 0, 0 },
   { LCO_PACK_NO_FIELD, LCO_PACK_OP_VGPR_RUN, 0, false, 0, 2, 2, false, 0, 0,
     1 },
   { LG200_FIELD_RJ8, LCO_PACK_OP_SGPR_RUN, 2, false, 0, 4, 4, false, 0, 0, 0 },
   { LG200_FIELD_RK8, LCO_PACK_OP_SGPR_D8, 6, false, 0, 0, 0, false, 0, 0, 0 },
   { LG200_FIELD_UO12, LCO_PACK_OP_IMM12, 7, false, 0, 0, 0, false, 0, 0, 0 },
   { LG200_FIELD_VQ8, LCO_PACK_OP_CONSTANT, 0, false,
     UINT32_C(0x66), 0, 0, false, 0, 0, 0 },
   { LG200_FIELD_M_BL11, LCO_PACK_OP_CONSTANT, 0, false, 1, 0, 0, false, 0, 0,
     0 },
};
static const struct lco_pack_format_table atomic_v_buff_wide_table = {
   atomic_v_buff_wide_fields,
   sizeof(atomic_v_buff_wide_fields) / sizeof(atomic_v_buff_wide_fields[0]),
   NULL,
};

static const struct lco_pack_field_spec atomic_v_buff_cmpswap_wide_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_RUN, 0, true, 0, 4, 4, false, 0, 0, 0 },
   { LCO_PACK_NO_FIELD, LCO_PACK_OP_VGPR_RUN, 0, false, 0, 4, 4, false, 0, 0,
     1 },
   { LG200_FIELD_RJ8, LCO_PACK_OP_SGPR_RUN, 4, false, 0, 4, 4, false, 0, 0, 0 },
   { LG200_FIELD_RK8, LCO_PACK_OP_SGPR_D8, 8, false, 0, 0, 0, false, 0, 0, 0 },
   { LG200_FIELD_UO12, LCO_PACK_OP_IMM12, 9, false, 0, 0, 0, false, 0, 0, 0 },
   /* No 0x66 here: the 64-bit compare-swap carries zero in the print-ignored
    * VQ byte, unlike the rest of the family (the hand-written path said so in a
    * comment, and test_buffer_atomic_forms pins the exact word). */
   { LG200_FIELD_M_BL11, LCO_PACK_OP_CONSTANT, 0, false, 1, 0, 0, false, 0, 0,
     0 },
};
static const struct lco_pack_format_table atomic_v_buff_cmpswap_wide_table = {
   atomic_v_buff_cmpswap_wide_fields,
   sizeof(atomic_v_buff_cmpswap_wide_fields) /
      sizeof(atomic_v_buff_cmpswap_wide_fields[0]),
   NULL,
};

bool
lco_pack_buffer_memory(const struct lco_instr *instr,
                       const struct lco_opcode_info *info,
                       struct lg200_instruction *instruction,
                       char *error, size_t error_size)
{
   uint32_t a = 0, b = 0, c = 0, d = 0, e = 0;
   switch (info->format) {
   case LCO_FORMAT_LOAD_V_BUFF:
      return lco_pack_fields(instr, info, &load_v_buff_table, instruction,
                             error, error_size);
   case LCO_FORMAT_LOAD_V_BUFF_SUBWORD:
      /* Sub-word access: RK8 + RJ8 + VD8 + UO12 and no index operand. */
      return lco_pack_fields(instr, info, &load_v_buff_subword_table,
                             instruction, error, error_size);
   case LCO_FORMAT_ATOMIC_V_BUFF:
      return lco_pack_fields(instr, info, &atomic_v_buff_table, instruction,
                             error, error_size);

   case LCO_FORMAT_ATOMIC_V_BUFF_CMPSWAP:
      return lco_pack_fields(instr, info, &atomic_v_buff_cmpswap_table, instruction,
                             error, error_size);

   case LCO_FORMAT_ATOMIC_V_BUFF_WIDE:
      return lco_pack_fields(instr, info, &atomic_v_buff_wide_table, instruction,
                             error, error_size);

   case LCO_FORMAT_ATOMIC_V_BUFF_CMPSWAP_WIDE:
      return lco_pack_fields(instr, info, &atomic_v_buff_cmpswap_wide_table, instruction,
                             error, error_size);

   default:
      return false;
   }
   return true;
}

/* store_v_buff / store_v_buff_bl: a run of data registers whose length is
 * num_srcs-3, then the byte-offset register (low word bits 23:16), the
 * descriptor base and the twelve-bit offset.  This is what the dynamic-index
 * rows are for: the three trailing operands have no compile-time slot. */
static const struct lco_pack_field_spec store_v_buff_fields[] = {
   { LG200_FIELD_VJ8, LCO_PACK_OP_VGPR_RUN, 0, false, 0, 0, LCO_PACK_ALIGN_WIDTH,
     true, 0, -3 },
   { LG200_FIELD_VQ8, LCO_PACK_OP_VGPR_SRC, 0, false, 0, 0, 0, false, -3, 0 },
   { LG200_FIELD_RK8, LCO_PACK_OP_SGPR_D4, 0, false, 0, 0, 0, false, -2, 0 },
   { LG200_FIELD_UO12, LCO_PACK_OP_IMM12, 0, false, 0, 0, 0, false, -1, 0 },
   { LG200_FIELD_RA8, LCO_PACK_OP_CONSTANT, 0, false, UINT32_C(0x66), 0, 0,
     false, 0, 0 },
   { LG200_FIELD_M_OFFEN1, LCO_PACK_OP_CONSTANT, 0, false, 1, 0, 0, false, 0,
     0 },
   { LG200_FIELD_M_BL11, LCO_PACK_OP_CONSTANT, 0, false, 1, 0, 0, false, 0, 0 },
};
static const struct lco_pack_format_table store_v_buff_table = {
   store_v_buff_fields,
   sizeof(store_v_buff_fields) / sizeof(store_v_buff_fields[0]),
   NULL,
};

/* The xfb form: the same shape plus bl2. */
static const struct lco_pack_field_spec store_v_buff_bl_fields[] = {
   { LG200_FIELD_VJ8, LCO_PACK_OP_VGPR_RUN, 0, false, 0, 0, LCO_PACK_ALIGN_WIDTH,
     true, 0, -3 },
   { LG200_FIELD_VQ8, LCO_PACK_OP_VGPR_SRC, 0, false, 0, 0, 0, false, -3, 0 },
   { LG200_FIELD_RK8, LCO_PACK_OP_SGPR_D4, 0, false, 0, 0, 0, false, -2, 0 },
   { LG200_FIELD_UO12, LCO_PACK_OP_IMM12, 0, false, 0, 0, 0, false, -1, 0 },
   { LG200_FIELD_RA8, LCO_PACK_OP_CONSTANT, 0, false, UINT32_C(0x66), 0, 0,
     false, 0, 0 },
   { LG200_FIELD_M_OFFEN1, LCO_PACK_OP_CONSTANT, 0, false, 1, 0, 0, false, 0,
     0 },
   { LG200_FIELD_M_BL11, LCO_PACK_OP_CONSTANT, 0, false, 1, 0, 0, false, 0, 0 },
   { LG200_FIELD_M_BL21, LCO_PACK_OP_CONSTANT, 0, false, 1, 0, 0, false, 0, 0 },
};
static const struct lco_pack_format_table store_v_buff_bl_table = {
   store_v_buff_bl_fields,
   sizeof(store_v_buff_bl_fields) / sizeof(store_v_buff_bl_fields[0]),
   NULL,
};

bool
lco_pack_buffer_store(const struct lco_instr *instr,
      const struct lco_opcode_info *info,
      struct lg200_instruction *instruction, char *error,
      size_t error_size)
{
   uint32_t a = 0, b = 0, c = 0, d = 0, e = 0;
   switch (info->format) {
   case LCO_FORMAT_STORE_V_BUFF_BL:
      /* The xfb store form: offen + bl1 + bl2. */
      return lco_pack_fields(instr, info, &store_v_buff_bl_table, instruction,
                             error, error_size);
   case LCO_FORMAT_STORE_V_BUFF:
      /* The PS form carries vaddr in VQ8 and enables offen and bl1. */
      return lco_pack_fields(instr, info, &store_v_buff_table, instruction,
                             error, error_size);
   case LCO_FORMAT_STORE_V_BUFF_SUBWORD:
      /* The 8-bit store names its byte offset in RA8, not in the VQ8 field the
       * wider stores use; the shape is data VGPR, byte-offset VGPR, descriptor
       * base, twelve-bit offset, offen. */
      return lco_pack_fields(instr, info, &store_v_buff_subword_table,
                             instruction, error, error_size);
   case LCO_FORMAT_LOAD_V_BUFF_FMTDESC:
      /* Formatted loads use an element index. */
      return lco_pack_fields(instr, info, &load_v_buff_fmtdesc_table,
                             instruction, error, error_size);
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
      /* This one is a field table: three single VGPR operands, no tuple and no
       * attribute, which is everything struct lco_pack_field_spec can express
       * (see the file comment for why its neighbours are not). */
      return lco_pack_fields(instr, info, &sm_perm_table, instruction, error,
                             error_size);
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
      /* A bare false here reaches the driver as "compile failed" with no
       * reason: the caller copies the error buffer and it stays empty. */
      return lco_pack_error(error, error_size,
                            "%s has no memory encoding", info->name);
   }
   return true;
}
