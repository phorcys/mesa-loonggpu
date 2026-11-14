/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_pack.h"

#include "lco_pack_internal.h"


#include "lg200_isa.h"
#include "lco_flags.h"
#include "lco_ir.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

/* One packer per format.  A format with no row here cannot be encoded. */
typedef bool (*lco_pack_fn)(const struct lco_instr *instr,
                            const struct lco_opcode_info *info,
                            struct lg200_instruction *instruction,
                            char *error, size_t error_size);

static const lco_pack_fn lco_pack_table[LCO_FORMAT_COUNT] = {
   [LCO_FORMAT_LOAD_V_FLAT] = lco_pack_flat_memory,
   [LCO_FORMAT_ATOMIC_V_FLAT] = lco_pack_flat_memory,
   [LCO_FORMAT_ATOMIC_V_FLAT_CMPSWAP] = lco_pack_flat_memory,
   [LCO_FORMAT_ATOMIC_V_FLAT_WIDE] = lco_pack_flat_memory,
   [LCO_FORMAT_ATOMIC_V_FLAT_CMPSWAP_WIDE] = lco_pack_flat_memory,
   [LCO_FORMAT_STORE_V_FLAT] = lco_pack_flat_memory,
   [LCO_FORMAT_LOAD_V_BUFF] = lco_pack_buffer_memory,
   [LCO_FORMAT_LOAD_V_BUFF_SUBWORD] = lco_pack_buffer_memory,
   [LCO_FORMAT_ATOMIC_V_BUFF] = lco_pack_buffer_memory,
   [LCO_FORMAT_ATOMIC_V_BUFF_CMPSWAP] = lco_pack_buffer_memory,
   [LCO_FORMAT_ATOMIC_V_BUFF_WIDE] = lco_pack_buffer_memory,
   [LCO_FORMAT_ATOMIC_V_BUFF_CMPSWAP_WIDE] = lco_pack_buffer_memory,
   [LCO_FORMAT_STORE_V_BUFF_BL] = lco_pack_buffer_store,
   [LCO_FORMAT_STORE_V_BUFF] = lco_pack_buffer_store,
   [LCO_FORMAT_STORE_V_BUFF_SUBWORD] = lco_pack_buffer_store,
   [LCO_FORMAT_LOAD_V_BUFF_FMTDESC] = lco_pack_buffer_store,
   [LCO_FORMAT_LOAD_SM_INTERP] = lco_pack_scalar_memory,
   [LCO_FORMAT_SM_PERM] = lco_pack_scalar_memory,
   [LCO_FORMAT_SM_MEM] = lco_pack_scalar_memory,
   [LCO_FORMAT_SM_ATOMIC] = lco_pack_scalar_memory,
   [LCO_FORMAT_SM_ATOMIC_CMPSWAP] = lco_pack_scalar_memory,
   [LCO_FORMAT_SAMP] = lco_pack_sampler,
   [LCO_FORMAT_SAMP_B] = lco_pack_sampler,
   [LCO_FORMAT_SAMP_C] = lco_pack_sampler,
   [LCO_FORMAT_SAMP_D] = lco_pack_sampler,
   [LCO_FORMAT_SAMP_L] = lco_pack_sampler,
   [LCO_FORMAT_GATHER] = lco_pack_sampler,
   [LCO_FORMAT_LOAD_V_TEX_MIP] = lco_pack_sampler,
   [LCO_FORMAT_SIOWRROT_IMM] = lco_pack_sampler,
   [LCO_FORMAT_FIXED] = lco_pack_branch,
   [LCO_FORMAT_BRANCH_X32] = lco_pack_branch,
   [LCO_FORMAT_BRANCH_X40] = lco_pack_branch,
   [LCO_FORMAT_CHECK] = lco_pack_branch,
   [LCO_FORMAT_SOP1] = lco_pack_scalar_alu,
   [LCO_FORMAT_SOP2] = lco_pack_scalar_alu,
   [LCO_FORMAT_SOP3] = lco_pack_scalar_alu,
   [LCO_FORMAT_SOP_IMM_B32] = lco_pack_scalar_alu,
   [LCO_FORMAT_SOP_IMM_BINARY] = lco_pack_scalar_alu,
   [LCO_FORMAT_SOP_IMM_COMPARE] = lco_pack_scalar_alu,
   [LCO_FORMAT_SOP2_TWO_ADDRESS] = lco_pack_two_address,
   [LCO_FORMAT_VOP2_TWO_ADDRESS] = lco_pack_two_address,
   [LCO_FORMAT_VOP_IMM_TWO_ADDRESS] = lco_pack_two_address,
   [LCO_FORMAT_VOP0] = lco_pack_lane_alu,
   [LCO_FORMAT_VOP1] = lco_pack_lane_alu,
   [LCO_FORMAT_VOP1_SGPR_DST] = lco_pack_lane_alu,
   [LCO_FORMAT_VOP2] = lco_pack_lane_alu,
   [LCO_FORMAT_VOP2_DP4A] = lco_pack_lane_alu,
   [LCO_FORMAT_VOP2_CARRY] = lco_pack_lane_alu,
   [LCO_FORMAT_VOP2_CARRY_IN] = lco_pack_lane_alu,
   [LCO_FORMAT_VOP2_COMPARE] = lco_pack_lane_alu,
   [LCO_FORMAT_VOP3] = lco_pack_lane_alu,
   [LCO_FORMAT_VOP3_SELECT] = lco_pack_lane_alu,
   [LCO_FORMAT_VOP1_WIDE] = lco_pack_lane_alu,
   [LCO_FORMAT_VOP1_WIDE_DST] = lco_pack_lane_alu,
   [LCO_FORMAT_VOP1_WIDE_SRC] = lco_pack_lane_alu,
   [LCO_FORMAT_VOP2_WIDE] = lco_pack_lane_alu,
   [LCO_FORMAT_VOP2_WIDE_MIXED] = lco_pack_lane_alu,
   [LCO_FORMAT_VOP3_WIDE] = lco_pack_lane_alu,
   [LCO_FORMAT_MMA_8816] = lco_pack_lane_alu,
   [LCO_FORMAT_MMA_323216] = lco_pack_lane_alu,
   [LCO_FORMAT_VOP2_WIDE_COMPARE] = lco_pack_lane_alu,
   [LCO_FORMAT_VOP_IMM_B32] = lco_pack_lane_alu,
   [LCO_FORMAT_VOP_IMM_BINARY] = lco_pack_lane_alu,
   [LCO_FORMAT_VOP_IMM_COMPARE] = lco_pack_lane_alu,
   [LCO_FORMAT_PREFIX_TP4] = lco_pack_scalar_load,
   [LCO_FORMAT_LOAD_S_FLAT_W4] = lco_pack_scalar_load,
   [LCO_FORMAT_LOAD_S_FLAT_W8] = lco_pack_scalar_load,
   [LCO_FORMAT_LOAD_S_BUFF] = lco_pack_scalar_load,
   [LCO_FORMAT_V_INTERP_1_F32] = lco_pack_interp,
   [LCO_FORMAT_V_INTERP_2_F32] = lco_pack_interp,
   [LCO_FORMAT_V_INTERP_MOV_B32] = lco_pack_interp,
   [LCO_FORMAT_SIOWRROT_IMM_C4] = lco_pack_sio,
   [LCO_FORMAT_SIORDROT_ID_C4] = lco_pack_sio,
   [LCO_FORMAT_SIOWRROT] = lco_pack_sio,
   [LCO_FORMAT_V_EMIT2] = lco_pack_sio,
   [LCO_FORMAT_V_EMIT3] = lco_pack_sio,
   [LCO_FORMAT_SIOEXPORT] = lco_pack_sio,
};

bool
lco_validate_packed_bits(const struct lco_instr *instr,
                         const struct lg200_instruction *word,
                         char *error, size_t error_size)
{
   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   const struct lg200_opcode_info *row = &lg200_opcode_infos[info->machine_opcode];
   struct lg200_instruction expected = lco_pack_overrides[instr->opcode];
   expected.inst_lo |= row->value.inst_lo;
   expected.inst_hi |= row->value.inst_hi;
   if (lco_pack_legacy_buffer_index(info))
      expected.inst_lo |= instr->srcs[0].value << 16;

   if (!lco_result_modifiers_valid(instr))
      return lco_pack_error(error, error_size, "%s has invalid result modifiers", info->name);
   if (row->format == LG200_FORMAT_VOP) {
      uint64_t scale = 0, clamp = 0;
      lg200_extract_field(info->machine_opcode, LG200_FIELD_M_MOD2, word, &scale);
      lg200_extract_field(info->machine_opcode, LG200_FIELD_M_CLMP1, word, &clamp);
      if (scale != instr->result_scale || clamp != instr->clamp_result)
         return lco_pack_error(error, error_size, "%s packed incorrect result modifiers", info->name);
   }
   const uint32_t lo_error = (word->inst_lo ^ expected.inst_lo) & ~row->parameter_mask.inst_lo;
   const uint32_t hi_error = (word->inst_hi ^ expected.inst_hi) & ~row->parameter_mask.inst_hi;
   if (lo_error || hi_error)
      return lco_pack_error(error, error_size,
                            "%s violates its packing constraints (HI %08x, LO %08x)",
                            info->name, hi_error, lo_error);
   return true;
}

bool
lco_pack_instruction_for_file(const struct lco_instr *instr, unsigned vgpr_count,
                              struct lg200_instruction *instruction, char *error,
                              size_t error_size)
{
   if (!instr || !instruction || instr->opcode >= LCO_OPCODE_COUNT)
      return false;

   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   if (!info->can_pack || info->is_pseudo) {
      if (error && error_size)
         snprintf(error, error_size, "%s is not a hardware instruction",
                  info->name);
      return false;
   }

   if (instr->num_defs != info->num_defs || instr->num_srcs != info->num_srcs) {
      if (error && error_size) {
         snprintf(error, error_size, "%s expects %u defs/%u srcs", info->name,
                  info->num_defs, info->num_srcs);
      }
      return false;
   }

   if (!lg200_pack_raw(info->machine_opcode, &lco_pack_overrides[instr->opcode], instruction))
      return lco_pack_error(error, error_size,
                            "%s has no LG200 XML machine opcode", info->name);

   /* Builder, validator and packer use the same opcode operand classes.
    * At packing every register must also have a physical assignment. */
   for (unsigned k = 0; k < instr->num_defs + instr->num_srcs; ++k) {
      const bool def = k < instr->num_defs;
      const unsigned i = def ? k : k - instr->num_defs;
      const struct lco_index index = def ? instr->defs[i] : instr->srcs[i];
      const unsigned types = def ? info->def_types[i] : info->src_types[i];
      if ((index.kind != LCO_INDEX_FIXED && index.kind != LCO_INDEX_CONSTANT) ||
          !(lco_index_operand_type(index) & types) ||
          !lco_index_modifiers_valid(index, def, info->format))
         return lco_pack_error(error, error_size, "%s has an invalid %s %u",
                               info->name, def ? "definition" : "source", i);
      if (index.kind != LCO_INDEX_FIXED)
         continue;
      if (!lco_vop_register_selector(index.reg_class, index.value, NULL) ||
          (index.reg_class == LCO_REG_VGPR && index.value >= vgpr_count))
         return lco_pack_error(error, error_size, "%s %s %u cannot encode register %u",
                               info->name, def ? "definition" : "source", i, index.value);
   }
   if ((info->def_group_alignment > 1 &&
        instr->defs[0].value % info->def_group_alignment) ||
       (info->src_group_alignment > 1 &&
        instr->srcs[0].value % info->src_group_alignment))
      return lco_pack_error(error, error_size, "%s has a misaligned register group", info->name);

   const lco_pack_fn family = lco_pack_table[info->format];
   if (family) {
      if (!family(instr, info, instruction, error, error_size))
         return false;
   } else {
      return lco_pack_error(error, error_size, "%s has an unknown format",
                            info->name);
   }

   if ((instr->result_scale && !lg200_insert_field(info->machine_opcode, LG200_FIELD_M_MOD2,
                                                  instr->result_scale, instruction)) ||
       (instr->clamp_result && !lg200_insert_field(info->machine_opcode, LG200_FIELD_M_CLMP1,
                                                  1, instruction)))
      return lco_pack_error(error, error_size, "%s cannot encode its result modifiers", info->name);

   /* The execution-mask selector.  PJ2 is a per-instruction field whose bit
    * position follows the layout (vop HI[13:12], most others HI[17:16], sio
    * HI[21:20]), so it is written through the opcode's own field description
    * rather than a hand-computed offset here.  Zero selects p0.  A format
    * without the field (the SOP scalar forms) cannot be gated: dropping a
    * requested selector would run the instruction under p0 and write lanes
    * the mask excluded, so that is a pack error. */
   if (lco_gate_selector(instr) > 3)
      return lco_pack_error(error, error_size,
                            "%s has an out-of-range PJ2 selector %u",
                            info->name, lco_gate_selector(instr));
   if (!lg200_insert_field(info->machine_opcode, LG200_FIELD_PJ2, lco_gate_selector(instr),
                           instruction) &&
       lco_gate_selector(instr) != 0)
      return lco_pack_error(
         error, error_size,
         "%s has no PJ2 field, so it cannot be gated by p%u", info->name,
         lco_gate_selector(instr));

   if (!lco_validate_packed_bits(instr, instruction, error, error_size))
      return false;

   if (error && error_size)
      error[0] = '\0';
   return true;
}

bool
lco_pack_instruction(const struct lco_instr *instr,
                     struct lg200_instruction *instruction, char *error,
                     size_t error_size)
{
   return lco_pack_instruction_for_file(instr, LCO_ABI_VISIBLE_VGPR_COUNT,
                                        instruction, error, error_size);
}
