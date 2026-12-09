/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_pack_internal.h"

/* The lane-ALU formats as field tables (WP-27 / ENC-003).
 *
 * Each row is one operand: the field it occupies, the class it must pack as,
 * which def/source supplies it, and any constant bits the field value carries.
 * The emitter in lco_pack_common.c validates the operand and inserts the
 * field, so a format is data: the eighteen cases below used to be eighteen
 * chains of if/else, each with its own six-operand diagnostic string, and the
 * five VOP2-shaped ones were textually almost identical.
 */

static const struct lco_pack_field_spec vop0_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_D8, 0, true, 0 },
};

static const struct lco_pack_field_spec vop1_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_D8, 0, true, 0 },
   { LG200_FIELD_GJ11, LCO_PACK_OP_VOP_SRC, 0, false, 0 },
};

/* HI[3] belongs to the PS form's canonical predicate/ignored-bit pattern. */
static const struct lco_pack_field_spec vop1_sgpr_dst_fields[] = {
   { LG200_FIELD_RD8, LCO_PACK_OP_SGPR_D8, 0, true, 0 },
   { LG200_FIELD_GJ11, LCO_PACK_OP_VGPR_SRC, 0, false, UINT32_C(0x100) },
};

static const struct lco_pack_field_spec vop2_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_D8, 0, true, 0 },
   { LG200_FIELD_GJ11, LCO_PACK_OP_VOP_SRC, 0, false, 0 },
   { LG200_FIELD_GK11, LCO_PACK_OP_VOP_SRC, 1, false, 0 },
};

static const struct lco_pack_field_spec vop2_carry_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_D8, 0, true, 0 },
   { LG200_FIELD_RD8, LCO_PACK_OP_SGPR_OR_LANE_MASK_D8, 1, true, 0 },
   { LG200_FIELD_GJ11, LCO_PACK_OP_VOP_SRC, 0, false, 0 },
   { LG200_FIELD_GK11, LCO_PACK_OP_VOP_SRC, 1, false, 0 },
};

/* RD8 reads the incoming lane bitmap and overwrites the same word. */
static const struct lco_pack_field_spec vop2_carry_in_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_D8, 0, true, 0 },
   { LG200_FIELD_GJ11, LCO_PACK_OP_VOP_SRC, 0, false, 0 },
   { LG200_FIELD_GK11, LCO_PACK_OP_VOP_SRC, 1, false, 0 },
   { LG200_FIELD_RD8, LCO_PACK_OP_SGPR_OR_LANE_MASK_D8, 2, false, 0 },
};

/* An SGPR destination materializes the 32-bit lane mask (the native ballot); a
 * lane-mask register is the ordinary predicate form. */
static const struct lco_pack_field_spec vop2_compare_fields[] = {
   { LG200_FIELD_RD8, LCO_PACK_OP_SGPR_OR_LANE_MASK_D8, 0, true, 0 },
   { LG200_FIELD_GJ11, LCO_PACK_OP_VOP_SRC, 0, false, 0 },
   { LG200_FIELD_GK11, LCO_PACK_OP_VOP_SRC, 1, false, 0 },
};

static const struct lco_pack_field_spec vop3_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_D8, 0, true, 0 },
   { LG200_FIELD_GJ11, LCO_PACK_OP_VOP_SRC, 0, false, 0 },
   { LG200_FIELD_GK11, LCO_PACK_OP_VOP_SRC, 1, false, 0 },
   { LG200_FIELD_GA11, LCO_PACK_OP_VOP_SRC, 2, false, 0 },
};

static const struct lco_pack_field_spec vop3_select_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_D8, 0, true, 0 },
   { LG200_FIELD_GJ11, LCO_PACK_OP_VOP_SRC, 0, false, 0 },
   { LG200_FIELD_GK11, LCO_PACK_OP_VOP_SRC, 1, false, 0 },
   { LG200_FIELD_GA11, LCO_PACK_OP_LANE_MASK_SRC, 2, false, 0 },
};

static const struct lco_pack_field_spec vop1_wide_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_PAIR_D8, 0, true, 0 },
   { LG200_FIELD_GJ11, LCO_PACK_OP_WIDE_SRC, 0, false, 0 },
};

static const struct lco_pack_field_spec vop1_wide_dst_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_PAIR_D8, 0, true, 0 },
   { LG200_FIELD_GJ11, LCO_PACK_OP_VOP_SRC, 0, false, 0 },
};

static const struct lco_pack_field_spec vop1_wide_src_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_D8, 0, true, 0 },
   { LG200_FIELD_GJ11, LCO_PACK_OP_WIDE_SRC, 0, false, 0 },
};

static const struct lco_pack_field_spec vop2_wide_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_PAIR_D8, 0, true, 0 },
   { LG200_FIELD_GJ11, LCO_PACK_OP_WIDE_SRC, 0, false, 0 },
   { LG200_FIELD_GK11, LCO_PACK_OP_WIDE_SRC, 2, false, 0 },
};

static const struct lco_pack_field_spec vop2_wide_mixed_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_PAIR_D8, 0, true, 0 },
   { LG200_FIELD_GJ11, LCO_PACK_OP_WIDE_SRC, 0, false, 0 },
   { LG200_FIELD_GK11, LCO_PACK_OP_VOP_SRC, 2, false, 0 },
};

static const struct lco_pack_field_spec mma_8816_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_PAIR_D8, 0, true, 0 },
   { LG200_FIELD_GJ11, LCO_PACK_OP_VGPR_SRC, 2, false, 0x100 },
   { LG200_FIELD_GK11, LCO_PACK_OP_VGPR_SRC, 3, false, 0x100 },
   { LG200_FIELD_GA11, LCO_PACK_OP_VGPR_RUN, 0, false, 0x100, .count = 2 },
};

static const struct lco_pack_field_spec mma_323216_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_RUN, 0, true, 0, .count = 32, .alignment = 4 },
   { LG200_FIELD_GJ11, LCO_PACK_OP_VGPR_RUN, 32, false, 0x100, .count = 4, .alignment = 4 },
   { LG200_FIELD_GK11, LCO_PACK_OP_VGPR_RUN, 36, false, 0x100, .count = 4, .alignment = 4 },
   { LG200_FIELD_GA11, LCO_PACK_OP_VGPR_RUN, 0, false, 0x100, .count = 32, .alignment = 4 },
};

static const struct lco_pack_field_spec vop3_wide_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_PAIR_D8, 0, true, 0 },
   { LG200_FIELD_GJ11, LCO_PACK_OP_WIDE_SRC, 0, false, 0 },
   { LG200_FIELD_GK11, LCO_PACK_OP_WIDE_SRC, 2, false, 0 },
   { LG200_FIELD_GA11, LCO_PACK_OP_WIDE_SRC, 4, false, 0 },
};

static const struct lco_pack_field_spec vop2_wide_compare_fields[] = {
   { LG200_FIELD_RD8, LCO_PACK_OP_LANE_MASK_D8, 0, true, 0 },
   { LG200_FIELD_GJ11, LCO_PACK_OP_WIDE_SRC, 0, false, 0 },
   { LG200_FIELD_GK11, LCO_PACK_OP_WIDE_SRC, 2, false, 0 },
};

/* The literal selector bits are neither fields nor modifiers. */
static const struct lco_pack_field_spec vop_imm_b32_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_D8, 0, true, 0 },
   { LG200_FIELD_IJ32, LCO_PACK_OP_IMM32, 0, false, 0 },
};

static const struct lco_pack_field_spec vop_imm_binary_fields[] = {
   { LG200_FIELD_VD8, LCO_PACK_OP_VGPR_D8, 0, true, 0 },
   { LG200_FIELD_VJ8, LCO_PACK_OP_VGPR_SRC, 0, false, 0 },
   { LG200_FIELD_IK32, LCO_PACK_OP_IMM32_PLAIN, 1, false, 0 },
};

static const struct lco_pack_field_spec vop_imm_compare_fields[] = {
   { LG200_FIELD_RD8, LCO_PACK_OP_LANE_MASK_D8, 0, true, 0 },
   { LG200_FIELD_VJ8, LCO_PACK_OP_VGPR_SRC, 0, false, 0 },
   { LG200_FIELD_IK32, LCO_PACK_OP_IMM32_PLAIN, 1, false, 0 },
};

#define LCO_PACK_FIELDS(fields)                                              \
   {                                                                         \
      fields, ARRAY_SIZE(fields), NULL                                       \
   }

/* One row per format: which field list it uses and whether it needs a fixup. */
static const struct lco_pack_format_table lane_alu_formats[LCO_FORMAT_COUNT] = {
   [LCO_FORMAT_VOP0] = LCO_PACK_FIELDS(vop0_fields),
   [LCO_FORMAT_VOP1] = LCO_PACK_FIELDS(vop1_fields),
   [LCO_FORMAT_VOP1_SGPR_DST] = LCO_PACK_FIELDS(vop1_sgpr_dst_fields),
   [LCO_FORMAT_VOP2] = LCO_PACK_FIELDS(vop2_fields),
   [LCO_FORMAT_VOP2_DP4A] = LCO_PACK_FIELDS(vop2_fields),
   [LCO_FORMAT_VOP2_CARRY] = LCO_PACK_FIELDS(vop2_carry_fields),
   [LCO_FORMAT_VOP2_CARRY_IN] = LCO_PACK_FIELDS(vop2_carry_in_fields),
   [LCO_FORMAT_VOP2_COMPARE] = LCO_PACK_FIELDS(vop2_compare_fields),
   [LCO_FORMAT_VOP3] = LCO_PACK_FIELDS(vop3_fields),
   [LCO_FORMAT_VOP3_SELECT] = LCO_PACK_FIELDS(vop3_select_fields),
   [LCO_FORMAT_VOP1_WIDE] = LCO_PACK_FIELDS(vop1_wide_fields),
   [LCO_FORMAT_VOP1_WIDE_DST] = LCO_PACK_FIELDS(vop1_wide_dst_fields),
   [LCO_FORMAT_VOP1_WIDE_SRC] = LCO_PACK_FIELDS(vop1_wide_src_fields),
   [LCO_FORMAT_VOP2_WIDE] = LCO_PACK_FIELDS(vop2_wide_fields),
   [LCO_FORMAT_VOP2_WIDE_MIXED] = LCO_PACK_FIELDS(vop2_wide_mixed_fields),
   [LCO_FORMAT_VOP3_WIDE] = LCO_PACK_FIELDS(vop3_wide_fields),
   [LCO_FORMAT_MMA_8816] = LCO_PACK_FIELDS(mma_8816_fields),
   [LCO_FORMAT_MMA_323216] = LCO_PACK_FIELDS(mma_323216_fields),
   [LCO_FORMAT_VOP2_WIDE_COMPARE] = LCO_PACK_FIELDS(vop2_wide_compare_fields),
   [LCO_FORMAT_VOP_IMM_B32] = LCO_PACK_FIELDS(vop_imm_b32_fields),
   [LCO_FORMAT_VOP_IMM_BINARY] = LCO_PACK_FIELDS(vop_imm_binary_fields),
   [LCO_FORMAT_VOP_IMM_COMPARE] = LCO_PACK_FIELDS(vop_imm_compare_fields),
};

bool
lco_pack_lane_alu(const struct lco_instr *instr,
                  const struct lco_opcode_info *info,
                  struct lg200_instruction *instruction, char *error,
                  size_t error_size)
{
   /* Every lane-ALU format has a row; a miss here is a table that lost an
    * entry, and a bare false would reach the driver as "compile failed" with
    * no reason at all. */
   if (info->format >= LCO_FORMAT_COUNT ||
       !lane_alu_formats[info->format].fields)
      return lco_pack_error(error, error_size,
                            "%s has no lane-ALU operand table for format %d",
                            info->name, (int)info->format);
   if (info->format == LCO_FORMAT_VOP2_DP4A) {
      uint32_t reg;
      if (!lco_pack_reg(&instr->srcs[2], LCO_REG_SGPR, &reg) || reg != 0)
         return lco_pack_error(error, error_size, "packed dot product requires s0");
      instruction->inst_lo &= ~(UINT32_C(0xff) << 16);
   }
   return lco_pack_fields(instr, info, &lane_alu_formats[info->format],
                          instruction, error, error_size);
}
