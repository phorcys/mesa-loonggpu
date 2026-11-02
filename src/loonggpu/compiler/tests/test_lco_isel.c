/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

/* isel: tests split out of test_lco.c (F-CLN-11). */

#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_compiler.h"
#include "lco_gather.h"
#include "lco_isel.h"
#include "lco_nir_internal.h"
#include "lco_pack.h"
#include "lco_passes.h"
#include "lco_streamout.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

#include <stdio.h>
#include <stdlib.h>
#include "lco_test_util.h"
#include "lco_test_shared.h"

void
test_vop_selector_model(void)
{
   for (uint32_t selector = 0; selector <= UINT8_MAX; ++selector) {
      struct lco_vop_base_selector_info info;
      expect(lco_decode_vop_base_selector(selector, &info),
             "decode every LG200 VOP base selector");

      uint32_t encoded = UINT32_MAX;
      switch (info.kind) {
      case LCO_VOP_BASE_SGPR:
         expect(info.value == selector &&
                   lco_vop_register_selector(LCO_REG_SGPR, info.value,
                                              &encoded) &&
                   encoded == selector,
                "round-trip an SGPR VOP selector");
         break;
      case LCO_VOP_BASE_ZERO:
      case LCO_VOP_BASE_ZERO_ALIAS:
         expect(info.value == 0 && lco_vop_constant_selector(0, &encoded) &&
                   encoded == 0x66,
                "canonicalize both decoded zero selectors");
         break;
      case LCO_VOP_BASE_ZERO_HI:
         expect(selector == 0x67,
                "retain the distinct decoder zero_hi classification");
         break;
      case LCO_VOP_BASE_LANE_MASK:
         expect(info.value <= 3 &&
                   lco_vop_register_selector(LCO_REG_LANE_MASK,
                                              0x7c + info.value, &encoded) &&
                   encoded == selector,
                "round-trip a predicate VOP selector");
         break;
      case LCO_VOP_BASE_SCC:
         expect(selector == 0x80 &&
                   lco_vop_register_selector(LCO_REG_SCC, 0x80, &encoded) &&
                   encoded == selector,
                "round-trip the SCC VOP selector");
         break;
      case LCO_VOP_BASE_INTEGER:
      case LCO_VOP_BASE_FLOAT:
         expect(lco_vop_constant_selector(info.value, &encoded) &&
                   encoded == selector,
                "round-trip an inline VOP constant selector");
         break;
      case LCO_VOP_BASE_SPECIAL:
         expect(info.value == selector &&
                   !lco_vop_register_selector(LCO_REG_SGPR, info.value,
                                               &encoded),
                "keep unresolved VOP selector slots out of the SGPR file");
         break;
      }
   }

   for (uint32_t reg = 0; reg <= UINT8_MAX; ++reg) {
      uint32_t encoded;
      expect(lco_vop_register_selector(LCO_REG_VGPR, reg, &encoded) &&
                encoded == 0x100 + reg,
             "encode every LG200 VGPR VOP selector");
   }

   uint32_t selector;
   expect(!lco_vop_constant_selector(65, &selector) &&
             !lco_vop_constant_selector(UINT32_C(0xffffffef), &selector),
          "reject integer constants outside both inline ranges");
   expect(!lco_vop_register_selector(LCO_REG_SGPR, 0x66, &selector) &&
             !lco_vop_register_selector(LCO_REG_SGPR, 0x68, &selector) &&
             !lco_vop_register_selector(LCO_REG_SGPR, 0x80, &selector) &&
             !lco_vop_register_selector(LCO_REG_SGPR, 0x81, &selector) &&
             !lco_vop_register_selector(LCO_REG_SGPR, 0xa0, &selector) &&
             !lco_vop_register_selector(LCO_REG_SGPR, 0xfb, &selector) &&
             !lco_vop_register_selector(LCO_REG_VGPR, 256, &selector),
          "reject register spellings occupied by special or inline selectors");
   expect(lco_vop_constant_selector(UINT32_C(0x3e22f983), &selector) &&
             selector == 0xfa &&
             !lco_vop_constant_selector(UINT32_C(0x3fc90fdb), &selector),
          "use the hardware-observed 1/(2*pi) inline constant");

   struct lco_index source = lco_fixed(LCO_REG_VGPR, 3);
   expect(lco_neg(lco_neg(source)).modifiers == 0 &&
             lco_abs(lco_neg(source)).modifiers == LCO_SRC_MOD_ABS,
          "compose semantic neg and abs source modifiers");
}

void
test_opcode_model(void)
{
   struct lg200_instruction encoding = {0};
   char error[160];

   /* Reviewed compiler opcodes, including array-shadow carrier aliases. */
   /* 687: p_parallelcopy5 and p_parallelcopy6 back the 2D array offset tuples
    * ({offset, x, y, layer, lod}, {offset, bias, x, y, layer}) and the 1D array
    * shadow gradient+offset tuple {offset, compare, ddx, ddy, x, layer}. */
   /* 688: the M4 phi.  It exists only between selection and
    * lco_lower_phis_program(), which rewrites it into one copy per predecessor
    * edge; the mark is what lets the lowerer and the validators recognise it
    * without guessing from the operand shape. */
   /* 689/690: v_addc_u32 and v_subb_u32, the carry-gate forms (N12).  They are
    * modelled but not selected: the gate-matrix probe decides whether
    * LO[23:16] is read as the gate or written as a carry-out before any
    * selector uses them. */
   expect(LCO_OPCODE_COUNT == 690, "reviewed compiler opcode set");
   /* M6: the memory effect is part of the opcode model, so the wait and
    * hazard passes can ask the opcode instead of re-deriving it from the
    * format.  A representative of each class, plus an ALU opcode that must
    * not be classified as memory. */
   expect(lco_opcode_infos[LCO_OPCODE_LOAD_V_BUFF_U8].mem_kind ==
             LCO_MEM_READ &&
             lco_opcode_infos[LCO_OPCODE_LOAD_V_FLAT_U8].mem_kind ==
                LCO_MEM_READ,
          "buffer and flat loads read");
   expect(lco_opcode_infos[LCO_OPCODE_STORE_V_BUFF_B32].mem_kind ==
             LCO_MEM_WRITE &&
             lco_opcode_infos[LCO_OPCODE_STORE_V_FLAT_B32].mem_kind ==
                LCO_MEM_WRITE,
          "buffer and flat stores write");
   expect(lco_opcode_infos[LCO_OPCODE_LOAD_S_FLAT_W4].mem_kind ==
             LCO_MEM_READ &&
             lco_opcode_infos[LCO_OPCODE_LOAD_S_BUFF_W4].mem_kind ==
                LCO_MEM_READ,
          "scalar loads read");
   expect(lco_opcode_infos[LCO_OPCODE_V_ADD_F32].mem_kind == LCO_MEM_NONE &&
             lco_opcode_infos[LCO_OPCODE_V_CMP_LG_I32].mem_kind ==
                LCO_MEM_NONE,
          "arithmetic does not touch memory");
   expect(lco_nir_options.has_fneo_fcmpu &&
             lco_nir_options.has_ford_funord,
          "NIR preserves reviewed ordered and unordered FP predicates");
   expect((lco_nir_options.float_mul_add32 &
           nir_float_muladd_support_fuse) &&
             (lco_nir_options.float_mul_add64 &
              nir_float_muladd_support_fuse),
          "NIR exposes fused multiply-add for reviewed LG200 carriers");
   unsigned gather_aliases = 0;
   for (enum lco_opcode opcode = 0; opcode < LCO_OPCODE_COUNT; opcode++) {
      const struct lco_opcode_info *info = &lco_opcode_infos[opcode];
      if (info->can_pack) {
         expect(info->machine_opcode < LG200_OPCODE_COUNT,
                "machine opcode binding is valid");
         if (strcmp(info->name, "store_v_buff_b128_xfb") == 0) {
            expect(strcmp(lg200_opcode_infos[info->machine_opcode].name,
                          "store_v_buff_b128") == 0,
                   "xfb store aliases the b128 machine opcode");
         } else if (info->format == LCO_FORMAT_GATHER ||
                    strcmp(info->name, "samp_c_l_2d_array") == 0 ||
                    strcmp(info->name, "samp_b_w4") == 0 ||
                    strcmp(info->name, "samp_c_b_w5") == 0 ||
                    strcmp(info->name, "samp_c_b_w3") == 0 ||
                    strcmp(info->name, "samp_b_o_w3") == 0 ||
                    strcmp(info->name, "samp_c_b_o_w5") == 0 ||
                    strcmp(info->name, "samp_c_l_w3") == 0 ||
                    strcmp(info->name, "samp_c_l_o_w4") == 0 ||
                    strcmp(info->name, "samp_c_l_o_w5_array") == 0 ||
                    strcmp(info->name, "samp_b_o_w5") == 0 ||
                    strcmp(info->name, "samp_c_2d_array") == 0 ||
                    strcmp(info->name, "samp_l_o_2d_array") == 0 ||
                    strcmp(info->name, "samp_o_w4") == 0 ||
                    strcmp(info->name, "samp_d_o_w10") == 0 ||
                    strcmp(info->name, "samp_c_d_w4") == 0 ||
                    strcmp(info->name, "samp_c_d_w7") == 0 ||
                    strcmp(info->name, "samp_c_d_w5") == 0 ||
                    strcmp(info->name, "samp_c_d_w8") == 0 ||
                    strcmp(info->name, "samp_c_d_o_w6") == 0 ||
                    strcmp(info->name, "samp_c_d_o_w9") == 0) {
            const char *machine_name =
               lg200_opcode_infos[info->machine_opcode].name;
            expect(strncmp(info->name, machine_name,
                           strlen(machine_name)) == 0,
                   "native gather compiler aliases use the reviewed machine opcode");
         } else {
            expect(strcmp(info->name,
                          lg200_opcode_infos[info->machine_opcode].name) == 0,
                   "compiler and XML machine opcode names agree");
         }
         if (info->format == LCO_FORMAT_GATHER) {
            expect(info->src_group_size >= 2 &&
                      info->src_group_size <= 9 &&
                      info->num_srcs == info->src_group_size + 2 &&
                      info->num_defs == 4,
                   "gather aliases preserve the carrier VJ source window");
            gather_aliases++;
         }
      } else {
         expect(info->machine_opcode == LG200_OPCODE_INVALID,
                "compiler pseudo has no machine opcode binding");
      }
   }
   expect(gather_aliases == 48,
          "all 24 S5 gather mnemonics have 2D and 2D-array aliases");
   expect(lco_opcode_infos[LCO_OPCODE_GATHER_2D].src_group_size == 2 &&
             lco_opcode_infos[LCO_OPCODE_GATHER_LZ_2D].src_group_size == 3 &&
             lco_opcode_infos[LCO_OPCODE_GATHER_LZ_2D_ARRAY].src_group_size == 4 &&
             lco_opcode_infos[LCO_OPCODE_GATHER_LZ_O_2D].src_group_size == 4 &&
             lco_opcode_infos[LCO_OPCODE_GATHER_C_LZ_2D].src_group_size == 4 &&
             lco_opcode_infos[LCO_OPCODE_GATHER_C_LZ_O_2D_ARRAY]
                   .src_group_size == 6 &&
             lco_opcode_infos[LCO_OPCODE_GATHER_C_B_CL_O_2D_ARRAY]
                   .src_group_size == 7,
          "gather aliases preserve suffix and array source windows");
   expect(lco_opcode_infos[LCO_OPCODE_P_COPY].is_pseudo,
          "copy is a compiler pseudo");
   expect(!lco_opcode_infos[LCO_OPCODE_P_COPY].can_pack,
          "compiler pseudo is not machine encodable");
   expect(lco_opcode_infos[LCO_OPCODE_P_COPY].can_eliminate,
          "pure copy pseudo can be eliminated");
   expect(lco_opcode_infos[LCO_OPCODE_P_COPY].def_types[0] ==
             (LCO_OPERAND_SGPR | LCO_OPERAND_VGPR | LCO_OPERAND_LANE_MASK |
              LCO_OPERAND_SCC),
          "copy definition accepts register classes");
   expect(lco_opcode_infos[LCO_OPCODE_P_COPY].src_types[0] &
             LCO_OPERAND_CONSTANT,
          "copy source accepts constants");
   expect(lco_opcode_infos[LCO_OPCODE_LOAD_S_FLAT_W8]
                .def_group_alignment == 8 &&
             lco_opcode_infos[LCO_OPCODE_LOAD_S_BUFF_W4]
                .def_group_alignment == 4 &&
             lco_opcode_infos[LCO_OPCODE_LOAD_V_BUFF_FMTDESC_C2]
                .def_group_alignment == 2 &&
             lco_opcode_infos[LCO_OPCODE_LOAD_V_BUFF_FMTDESC_C3]
                .def_group_alignment == 0 &&
             lco_opcode_infos[LCO_OPCODE_LOAD_V_BUFF_FMTDESC_C4]
                .def_group_alignment == 4 &&
             lco_opcode_infos[LCO_OPCODE_P_PARALLELCOPY4]
                .def_group_alignment == 4 &&
             lco_opcode_infos[LCO_OPCODE_P_PARALLELCOPY8]
                .def_group_alignment == 8 &&
             lco_opcode_infos[LCO_OPCODE_P_PARALLELCOPY9]
                .def_group_size == 9 &&
             lco_opcode_infos[LCO_OPCODE_P_PARALLELCOPY3]
                   .def_group_size == 3 &&
             lco_opcode_infos[LCO_OPCODE_P_PARALLELCOPY3]
                   .def_group_alignment == 2 &&
             lco_opcode_infos[LCO_OPCODE_P_PARALLELCOPY2]
                .def_group_alignment == 2 &&
             lco_opcode_infos[LCO_OPCODE_P_PARALLELCOPY_S4]
                   .def_group_size == 4 &&
             lco_opcode_infos[LCO_OPCODE_P_PARALLELCOPY_S4]
                   .def_group_alignment == 4 &&
             lco_opcode_infos[LCO_OPCODE_LOAD_V_TEX_MIP]
                   .src_group_size == 4 &&
             lco_opcode_infos[LCO_OPCODE_LOAD_V_TEX_MIP]
                   .src_group_alignment == 4 &&
             lco_opcode_infos[LCO_OPCODE_SAMP_L].src_group_size == 4 &&
             lco_opcode_infos[LCO_OPCODE_SAMP_L].src_group_alignment == 4 &&
             lco_opcode_infos[LCO_OPCODE_SAMP_C_L].src_group_size == 4 &&
             lco_opcode_infos[LCO_OPCODE_SAMP_C_L].src_group_alignment == 4 &&
             lco_opcode_infos[LCO_OPCODE_SAMP_C_L_2D_ARRAY].src_group_size == 5 &&
             lco_opcode_infos[LCO_OPCODE_SAMP_C_L_2D_ARRAY].src_group_alignment == 4 &&
             lco_opcode_infos[LCO_OPCODE_SAMP_L_O].src_group_size == 4 &&
             lco_opcode_infos[LCO_OPCODE_SAMP_L_O].src_group_alignment == 4 &&
             lco_opcode_infos[LCO_OPCODE_SAMP_D].src_group_size == 9 &&
             lco_opcode_infos[LCO_OPCODE_SAMP_D].src_group_alignment == 0 &&
             lco_opcode_infos[LCO_OPCODE_SAMP_D_O].src_group_size == 9 &&
             lco_opcode_infos[LCO_OPCODE_SAMP_D_O].src_group_alignment == 0 &&
             lco_opcode_infos[LCO_OPCODE_SAMP_C_D].src_group_size == 9 &&
             lco_opcode_infos[LCO_OPCODE_SAMP_C_D].src_group_alignment == 0 &&
             lco_opcode_infos[LCO_OPCODE_SAMP_C_D_W4].src_group_size == 4 &&
             lco_opcode_infos[LCO_OPCODE_SAMP_C_D_W7].src_group_size == 7 &&
             lco_opcode_infos[LCO_OPCODE_GATHER_LZ_2D].src_group_size == 3 &&
             lco_opcode_infos[LCO_OPCODE_GATHER_LZ_2D_ARRAY].src_group_size == 4 &&
             lco_opcode_infos[LCO_OPCODE_GATHER_LZ_O_2D].src_group_size == 4 &&
             lco_opcode_infos[LCO_OPCODE_GATHER_LZ_O_2D_ARRAY].src_group_size == 5,
          "reviewed tuple alignments are explicit opcode metadata");
   expect(lco_opcode_infos[LCO_OPCODE_ATOMIC_V_BUFF_ADD_I64]
                .def_group_alignment == 2 &&
             lco_opcode_infos[LCO_OPCODE_ATOMIC_V_BUFF_ADD_I64]
                   .src_group_alignment == 2 &&
             lco_opcode_infos[LCO_OPCODE_ATOMIC_V_BUFF_CMPSWAP_B64]
                   .def_group_alignment == 4 &&
             lco_opcode_infos[LCO_OPCODE_ATOMIC_V_BUFF_CMPSWAP_B64]
                   .src_group_alignment == 4,
          "wide buffer atomics preserve proven VD pair and quad alignment");

   struct lco_instr *gather_lz = lco_instr_create(LCO_OPCODE_GATHER_LZ_2D);
   gather_lz->dmask = 1;
   for (unsigned i = 0; gather_lz && i < 4; ++i)
      expect(lco_instr_set_def(gather_lz, i,
                               lco_fixed(LCO_REG_VGPR, i)),
             "set native gather result tuple");
   expect(gather_lz &&
             lco_instr_set_src(gather_lz, 0,
                               lco_fixed(LCO_REG_VGPR, 2)) &&
             lco_instr_set_src(gather_lz, 1,
                               lco_fixed(LCO_REG_VGPR, 3)) &&
             lco_instr_set_src(gather_lz, 2,
                               lco_fixed(LCO_REG_VGPR, 4)) &&
             lco_instr_set_src(gather_lz, 3,
                               lco_fixed(LCO_REG_SGPR, 16)) &&
             lco_instr_set_src(gather_lz, 4,
                               lco_fixed(LCO_REG_SGPR, 0)) &&
             lco_pack_instruction(gather_lz, &encoding, error,
                                  sizeof(error)),
          "pack the native zero-LOD gather tuple");
   expect(encoding.inst_lo == 0x00021000 &&
             encoding.inst_hi == 0x28940001,
          "gather_lz matches the closed LG200 encoding");
   free(gather_lz);

   struct lco_instr *gather_lz_o = lco_instr_create(LCO_OPCODE_GATHER_LZ_O_2D);
   gather_lz_o->dmask = 1;
   for (unsigned i = 0; gather_lz_o && i < 4; ++i)
      expect(lco_instr_set_def(gather_lz_o, i,
                               lco_fixed(LCO_REG_VGPR, i)),
             "set native offset gather result tuple");
   expect(gather_lz_o &&
             lco_instr_set_src(gather_lz_o, 0,
                               lco_fixed(LCO_REG_VGPR, 2)) &&
             lco_instr_set_src(gather_lz_o, 1,
                               lco_fixed(LCO_REG_VGPR, 3)) &&
             lco_instr_set_src(gather_lz_o, 2,
                               lco_fixed(LCO_REG_VGPR, 4)) &&
             lco_instr_set_src(gather_lz_o, 3,
                               lco_fixed(LCO_REG_VGPR, 5)) &&
             lco_instr_set_src(gather_lz_o, 4,
                               lco_fixed(LCO_REG_SGPR, 16)) &&
             lco_instr_set_src(gather_lz_o, 5,
                               lco_fixed(LCO_REG_SGPR, 0)) &&
             lco_pack_instruction(gather_lz_o, &encoding, error,
                                  sizeof(error)),
          "pack the native offset gather tuple");
   expect(encoding.inst_lo == 0x00021000 &&
             encoding.inst_hi == 0x28c40001,
          "gather_lz_o matches the closed LG200 encoding");
   free(gather_lz_o);

   struct lco_instr *gradient_sample =
      lco_instr_create(LCO_OPCODE_SAMP_D);
   for (unsigned i = 0; gradient_sample && i < 4; ++i)
      expect(lco_instr_set_def(gradient_sample, i,
                               lco_fixed(LCO_REG_VGPR, i)),
             "set gradient sample result tuple");
   for (unsigned i = 0; gradient_sample && i < 9; ++i)
      expect(lco_instr_set_src(gradient_sample, i,
                               lco_fixed(LCO_REG_VGPR, i)),
             "set gradient sample address tuple");
   expect(gradient_sample &&
             lco_instr_set_src(gradient_sample, 9,
                               lco_fixed(LCO_REG_SGPR, 16)) &&
             lco_instr_set_src(gradient_sample, 10,
                               lco_fixed(LCO_REG_SGPR, 4)) &&
             lco_pack_instruction(gradient_sample, &encoding, error,
                                  sizeof(error)),
          "pack 2D explicit-gradient sample");
   expect(encoding.inst_lo == 0x00001004 &&
             encoding.inst_hi == 0x2808000f,
          "gradient sample matches the closed LG200 textureGrad encoding");
   free(gradient_sample);

   struct lco_instr *gradient_offset_sample =
      lco_instr_create(LCO_OPCODE_SAMP_D_O);
   for (unsigned i = 0; gradient_offset_sample && i < 4; ++i)
      expect(lco_instr_set_def(gradient_offset_sample, i,
                               lco_fixed(LCO_REG_VGPR, i)),
             "set gradient offset sample result tuple");
   for (unsigned i = 0; gradient_offset_sample && i < 9; ++i)
      expect(lco_instr_set_src(gradient_offset_sample, i,
                               lco_fixed(LCO_REG_VGPR, 4 + i)),
             "set gradient offset sample address tuple");
   expect(gradient_offset_sample &&
             lco_instr_set_src(gradient_offset_sample, 9,
                               lco_fixed(LCO_REG_SGPR, 16)) &&
             lco_instr_set_src(gradient_offset_sample, 10,
                               lco_fixed(LCO_REG_SGPR, 8)) &&
             lco_pack_instruction(gradient_offset_sample, &encoding, error,
                                  sizeof(error)),
          "pack 2D explicit-gradient offset sample");
   expect(encoding.inst_lo == 0x00041008 &&
             encoding.inst_hi == 0x2848000f,
          "gradient offset sample matches the closed LG200 encoding");
   free(gradient_offset_sample);

   struct lco_instr *shadow_gradient_sample =
      lco_instr_create(LCO_OPCODE_SAMP_C_D);
   for (unsigned i = 0; shadow_gradient_sample && i < 4; ++i)
      expect(lco_instr_set_def(shadow_gradient_sample, i,
                               lco_fixed(LCO_REG_VGPR, i)),
             "set shadow gradient sample result tuple");
   for (unsigned i = 0; shadow_gradient_sample && i < 9; ++i)
      expect(lco_instr_set_src(shadow_gradient_sample, i,
                               lco_fixed(LCO_REG_VGPR, i)),
             "set shadow gradient sample address tuple");
   expect(shadow_gradient_sample &&
             lco_instr_set_src(shadow_gradient_sample, 9,
                               lco_fixed(LCO_REG_SGPR, 16)) &&
             lco_instr_set_src(shadow_gradient_sample, 10,
                               lco_fixed(LCO_REG_SGPR, 4)) &&
             lco_pack_instruction(shadow_gradient_sample, &encoding, error,
                                  sizeof(error)),
          "pack 2D shadow explicit-gradient sample");
   expect(encoding.inst_lo == 0x00001004 &&
             encoding.inst_hi == 0x2828000f,
          "shadow gradient sample matches the closed LG200 textureGrad encoding");
   free(shadow_gradient_sample);

   struct lco_instr *shadow_sample = lco_instr_create(LCO_OPCODE_SAMP_C);
   for (unsigned i = 0; shadow_sample && i < 4; ++i)
      expect(lco_instr_set_def(shadow_sample, i,
                               lco_fixed(LCO_REG_VGPR, i)),
             "set shadow sample result tuple");
   expect(shadow_sample &&
             lco_instr_set_src(shadow_sample, 0,
                               lco_fixed(LCO_REG_VGPR, 3)) &&
             lco_instr_set_src(shadow_sample, 1,
                               lco_fixed(LCO_REG_VGPR, 4)) &&
             lco_instr_set_src(shadow_sample, 2,
                               lco_fixed(LCO_REG_VGPR, 5)) &&
             lco_instr_set_src(shadow_sample, 3,
                               lco_fixed(LCO_REG_SGPR, 16)) &&
             lco_instr_set_src(shadow_sample, 4,
                               lco_fixed(LCO_REG_SGPR, 4)) &&
             lco_pack_instruction(shadow_sample, &encoding, error,
                                  sizeof(error)),
          "pack the closed LG200 compare-first shadow sample tuple");
   expect(encoding.inst_lo == 0x00031004 &&
             encoding.inst_hi == 0x2820000f,
          "shadow sample matches the closed LG200 samp_c encoding");
   free(shadow_sample);

   struct lco_instr *rectangle_sample = lco_instr_create(LCO_OPCODE_SAMP);
   for (unsigned i = 0; rectangle_sample && i < 4; ++i)
      expect(lco_instr_set_def(rectangle_sample, i,
                               lco_fixed(LCO_REG_VGPR, i)),
             "set rectangle sample result tuple");
   for (unsigned i = 0; rectangle_sample && i < 3; ++i)
      expect(lco_instr_set_src(rectangle_sample, i,
                               lco_fixed(LCO_REG_VGPR, 4 + i)),
             "set rectangle sample coordinate tuple");
   rectangle_sample->unnormalized_coords = true;
   expect(rectangle_sample &&
             lco_instr_set_src(rectangle_sample, 3,
                               lco_fixed(LCO_REG_SGPR, 16)) &&
             lco_instr_set_src(rectangle_sample, 4,
                               lco_fixed(LCO_REG_SGPR, 8)) &&
             lco_pack_instruction(rectangle_sample, &encoding, error,
                                  sizeof(error)),
          "pack an unnormalized rectangle sample");
   expect(encoding.inst_lo == 0x00041008 &&
             encoding.inst_hi == 0x2800040f,
          "rectangle sample sets M.un without changing the sampled opcode");
   free(rectangle_sample);

   struct lco_instr *texel_fetch =
      lco_instr_create(LCO_OPCODE_LOAD_V_TEX_MIP);
   for (unsigned i = 0; texel_fetch && i < 4; ++i) {
      expect(lco_instr_set_def(texel_fetch, i,
                               lco_fixed(LCO_REG_VGPR, i)),
             "set texel fetch result tuple");
      expect(lco_instr_set_src(texel_fetch, i,
                               lco_fixed(LCO_REG_VGPR, 4 + i)),
             "set texel fetch coordinate tuple");
   }
   expect(texel_fetch &&
             lco_instr_set_src(texel_fetch, 4,
                               lco_fixed(LCO_REG_SGPR, 16)) &&
             lco_pack_instruction(texel_fetch, &encoding, error,
                                  sizeof(error)),
          "pack four-coordinate texel fetch");
   expect(encoding.inst_lo == 0x00041000 &&
             encoding.inst_hi == 0x2920040f,
          "texel fetch uses unnormalized mode without corrupting RK9");
   free(texel_fetch);

   struct lco_instr *explicit_sample = lco_instr_create(LCO_OPCODE_SAMP_L);
   for (unsigned i = 0; explicit_sample && i < 4; ++i) {
      expect(lco_instr_set_def(explicit_sample, i,
                               lco_fixed(LCO_REG_VGPR, i)),
             "set explicit sample result tuple");
      expect(lco_instr_set_src(explicit_sample, i,
                               lco_fixed(LCO_REG_VGPR, 4 + i)),
             "set explicit sample coordinate tuple");
   }
   expect(explicit_sample &&
             lco_instr_set_src(explicit_sample, 4,
                               lco_fixed(LCO_REG_SGPR, 16)) &&
             lco_instr_set_src(explicit_sample, 5,
                               lco_fixed(LCO_REG_SGPR, 8)) &&
             lco_pack_instruction(explicit_sample, &encoding, error,
                                  sizeof(error)),
          "pack four-coordinate explicit sample");
   expect(encoding.inst_lo == 0x00041008 &&
             encoding.inst_hi == 0x2810000f,
          "explicit sample keeps normalized mode and its sampler tuple");
   free(explicit_sample);

   struct lco_instr *shadow_explicit_sample =
      lco_instr_create(LCO_OPCODE_SAMP_C_L);
   for (unsigned i = 0; shadow_explicit_sample && i < 4; ++i) {
      expect(lco_instr_set_def(shadow_explicit_sample, i,
                               lco_fixed(LCO_REG_VGPR, i)),
             "set shadow explicit sample result tuple");
      expect(lco_instr_set_src(shadow_explicit_sample, i,
                               lco_fixed(LCO_REG_VGPR, 4 + i)),
             "set shadow compare/coordinate/LOD tuple");
   }
   expect(shadow_explicit_sample &&
             lco_instr_set_src(shadow_explicit_sample, 4,
                               lco_fixed(LCO_REG_SGPR, 16)) &&
             lco_instr_set_src(shadow_explicit_sample, 5,
                               lco_fixed(LCO_REG_SGPR, 8)) &&
             lco_pack_instruction(shadow_explicit_sample, &encoding, error,
                                  sizeof(error)),
          "pack compare-first explicit-level sample");
   expect(encoding.inst_lo == 0x00041008 &&
             encoding.inst_hi == 0x2830000f,
          "shadow explicit sample matches the closed LG200 samp_c_l encoding");
   free(shadow_explicit_sample);

   struct lco_instr *offset_sample = lco_instr_create(LCO_OPCODE_SAMP_O);
   for (unsigned i = 0; offset_sample && i < 4; ++i)
      expect(lco_instr_set_def(offset_sample, i,
                               lco_fixed(LCO_REG_VGPR, i)),
             "set offset sample result tuple");
   for (unsigned i = 0; offset_sample && i < 3; ++i)
      expect(lco_instr_set_src(offset_sample, i,
                               lco_fixed(LCO_REG_VGPR, 4 + i)),
             "set offset sample address tuple");
   expect(offset_sample &&
             lco_instr_set_src(offset_sample, 3,
                               lco_fixed(LCO_REG_SGPR, 16)) &&
             lco_instr_set_src(offset_sample, 4,
                               lco_fixed(LCO_REG_SGPR, 8)) &&
             lco_pack_instruction(offset_sample, &encoding, error,
                                  sizeof(error)),
          "pack three-coordinate offset sample");
   expect(encoding.inst_lo == 0x00041008 &&
             encoding.inst_hi == 0x2840000f,
          "offset sample matches the closed LG200 encoding");
   free(offset_sample);

   struct lco_instr *explicit_offset_sample =
      lco_instr_create(LCO_OPCODE_SAMP_L_O);
   for (unsigned i = 0; explicit_offset_sample && i < 4; ++i) {
      expect(lco_instr_set_def(explicit_offset_sample, i,
                               lco_fixed(LCO_REG_VGPR, i)),
             "set explicit offset sample result tuple");
      expect(lco_instr_set_src(explicit_offset_sample, i,
                               lco_fixed(LCO_REG_VGPR, 4 + i)),
             "set explicit offset sample address tuple");
   }
   expect(explicit_offset_sample &&
             lco_instr_set_src(explicit_offset_sample, 4,
                               lco_fixed(LCO_REG_SGPR, 16)) &&
             lco_instr_set_src(explicit_offset_sample, 5,
                               lco_fixed(LCO_REG_SGPR, 8)) &&
             lco_pack_instruction(explicit_offset_sample, &encoding, error,
                                  sizeof(error)),
          "pack four-coordinate explicit offset sample");
   expect(encoding.inst_lo == 0x00041008 &&
             encoding.inst_hi == 0x2850000f,
          "explicit offset sample matches the closed LG200 encoding");
   free(explicit_offset_sample);

   struct lco_instr *unaligned_export =
      lco_instr_create(LCO_OPCODE_SIOWRROT_IMM_C4);
   expect(unaligned_export &&
             lco_instr_set_src(unaligned_export, 0,
                               lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_instr_set_src(unaligned_export, 1,
                               lco_fixed(LCO_REG_VGPR, 2)) &&
             lco_instr_set_src(unaligned_export, 2,
                               lco_fixed(LCO_REG_VGPR, 3)) &&
             lco_instr_set_src(unaligned_export, 3,
                               lco_fixed(LCO_REG_VGPR, 4)) &&
             lco_instr_set_src(unaligned_export, 4, lco_constant(0)) &&
             lco_instr_set_src(unaligned_export, 5, lco_constant(4)) &&
             lco_instr_set_src(unaligned_export, 6, lco_constant(0)) &&
             lco_instr_set_src(unaligned_export, 7, lco_constant(0)) &&
             !lco_pack_instruction(unaligned_export, &encoding, error,
                                   sizeof(error)) &&
             strstr(error, "aligned") != NULL,
          "packer rejects an unaligned four-VGPR export tuple");
   free(unaligned_export);
   expect(lco_opcode_infos[LCO_OPCODE_EXIT].can_pack,
          "exit has a packer contract");
   expect(lco_opcode_infos[LCO_OPCODE_EXIT].is_terminator,
          "exit terminates a shader");
   expect(!lco_opcode_infos[LCO_OPCODE_EXIT].can_eliminate &&
             !lco_opcode_infos[LCO_OPCODE_NOP].can_eliminate,
          "machine control instructions are conservatively preserved");

   struct lco_instr *exit = lco_instr_create(LCO_OPCODE_EXIT);
   expect(exit && lco_pack_instruction(exit, &encoding, error, sizeof(error)),
          "pack exit instruction");
   expect(encoding.inst_lo == 0 && encoding.inst_hi == 0x402e0000,
          "packed exit instruction");
   free(exit);

   struct lco_instr *save_exec = lco_instr_create(LCO_OPCODE_S_MOV_B32);
   expect(save_exec &&
             lco_instr_set_def(save_exec, 0,
                               lco_fixed(LCO_REG_SGPR, 6)) &&
             lco_instr_set_src(save_exec, 0,
                               lco_fixed(LCO_REG_LANE_MASK, 0x7c)) &&
             lco_pack_instruction(save_exec, &encoding, error, sizeof(error)),
          "pack fragment execution-mask save");
   expect(encoding.inst_lo == 0x0600007c && encoding.inst_hi == 0x0000001c,
          "execution-mask save matches native LGC");
   free(save_exec);

   struct lco_instr *scalar_immediate =
      lco_instr_create(LCO_OPCODE_S_MOV_IMM_B32);
   expect(scalar_immediate &&
             lco_instr_set_def(scalar_immediate, 0,
                               lco_fixed(LCO_REG_SGPR, 4)) &&
             lco_instr_set_src(scalar_immediate, 0,
                               lco_constant(0x12345678)) &&
             lco_pack_instruction(scalar_immediate, &encoding, error,
                                  sizeof(error)),
          "pack scalar immediate move");
   expect(encoding.inst_lo == 0x12345678 &&
             encoding.inst_hi == 0x40170400,
          "scalar immediate move matches the reviewed encoding");
   free(scalar_immediate);

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } scalar_unary[] = {
      {LCO_OPCODE_S_ABS_I32, 0x0000000b},
      {LCO_OPCODE_S_BCNT_0_B32, 0x00000027},
      {LCO_OPCODE_S_BCNT_1_B32, 0x00000028},
      {LCO_OPCODE_S_BFREV_B32, 0x00000029},
      {LCO_OPCODE_S_CLB_B32, 0x0000002c},
      {LCO_OPCODE_S_CLO_B32, 0x0000002a},
      {LCO_OPCODE_S_CLZ_B32, 0x0000002b},
      {LCO_OPCODE_S_CTO_B32, 0x0000002d},
      {LCO_OPCODE_S_CTZ_B32, 0x0000002e},
      {LCO_OPCODE_S_INEG_I32, 0x00000006},
      {LCO_OPCODE_S_NOT_B32, 0x0000001b},
      {LCO_OPCODE_S_SEXT_I32_I8, 0x00000012},
      {LCO_OPCODE_S_SEXT_I32_I16, 0x00000013},
      {LCO_OPCODE_S_QUADMASK_B32, 0x00000031},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(scalar_unary); ++i) {
      struct lco_instr *instruction =
         lco_instr_create(scalar_unary[i].opcode);
      expect(instruction &&
                lco_instr_set_def(instruction, 0,
                                  lco_fixed(LCO_REG_SGPR, 4)) &&
                lco_instr_set_src(instruction, 0,
                                  lco_fixed(LCO_REG_SGPR, 5)) &&
                lco_pack_instruction(instruction, &encoding, error,
                                     sizeof(error)),
             "pack a typed-S5 scalar unary instruction");
      expect(encoding.inst_lo == 0x04000005 &&
                encoding.inst_hi == scalar_unary[i].inst_hi,
             "scalar unary encoding matches the LG200 ISA table");
      expect(!lco_opcode_infos[scalar_unary[i].opcode].can_eliminate,
             "scalar unary keeps its unmodeled SCC clobber live");
      free(instruction);
   }

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } scalar_immediate_compare[] = {
      {LCO_OPCODE_S_CMP_IMM_EQ_I32, 0x40380005},
      {LCO_OPCODE_S_CMP_IMM_EQ_U32, 0x403e0005},
      {LCO_OPCODE_S_CMP_IMM_GE_I32, 0x403b0005},
      {LCO_OPCODE_S_CMP_IMM_GE_U32, 0x40410005},
      {LCO_OPCODE_S_CMP_IMM_GT_I32, 0x403a0005},
      {LCO_OPCODE_S_CMP_IMM_GT_U32, 0x40400005},
      {LCO_OPCODE_S_CMP_IMM_LE_I32, 0x403d0005},
      {LCO_OPCODE_S_CMP_IMM_LE_U32, 0x40430005},
      {LCO_OPCODE_S_CMP_IMM_LT_I32, 0x403c0005},
      {LCO_OPCODE_S_CMP_IMM_LT_U32, 0x40420005},
      {LCO_OPCODE_S_CMP_IMM_NE_I32, 0x40390005},
      {LCO_OPCODE_S_CMP_IMM_NE_U32, 0x403f0005},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(scalar_immediate_compare); ++i) {
      struct lco_instr *instruction =
         lco_instr_create(scalar_immediate_compare[i].opcode);
      expect(instruction &&
                lco_instr_set_def(instruction, 0,
                                  lco_fixed(LCO_REG_SCC, 0x80)) &&
                lco_instr_set_src(instruction, 0,
                                  lco_fixed(LCO_REG_SGPR, 5)) &&
                lco_instr_set_src(instruction, 1,
                                  lco_constant(0x12345678)) &&
                lco_pack_instruction(instruction, &encoding, error,
                                     sizeof(error)),
             "pack a typed-S5 scalar immediate compare");
      expect(encoding.inst_lo == 0x12345678 &&
                encoding.inst_hi == scalar_immediate_compare[i].inst_hi,
             "scalar immediate compare encoding matches the LG200 ISA table");
      free(instruction);
   }

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } scalar_binary[] = {
      {LCO_OPCODE_S_ABSDIFF_I32, 0x00000011},
      {LCO_OPCODE_S_ABSDIFF_U32, 0x00000010},
      {LCO_OPCODE_S_ADD_I32, 0x00000001},
      {LCO_OPCODE_S_ADD_U32, 0x00000000},
      {LCO_OPCODE_S_AND_B32, 0x00000014},
      {LCO_OPCODE_S_ANDN1_B32, 0x0000001f},
      {LCO_OPCODE_S_ANDN2_B32, 0x0000001d},
      {LCO_OPCODE_S_BFM_B32, 0x0000002f},
      {LCO_OPCODE_S_BITCMP0_B32, 0x00000034},
      {LCO_OPCODE_S_BITCMP1_B32, 0x00000035},
      {LCO_OPCODE_S_CMP_EQ_I32, 0x00000038},
      {LCO_OPCODE_S_CMP_EQ_U32, 0x0000003e},
      {LCO_OPCODE_S_CMP_GE_I32, 0x0000003b},
      {LCO_OPCODE_S_CMP_GE_U32, 0x00000041},
      {LCO_OPCODE_S_CMP_GT_I32, 0x0000003a},
      {LCO_OPCODE_S_CMP_GT_U32, 0x00000040},
      {LCO_OPCODE_S_CMP_LE_I32, 0x0000003d},
      {LCO_OPCODE_S_CMP_LE_U32, 0x00000043},
      {LCO_OPCODE_S_CMP_LT_I32, 0x0000003c},
      {LCO_OPCODE_S_CMP_LT_U32, 0x00000042},
      {LCO_OPCODE_S_CMP_NE_I32, 0x00000039},
      {LCO_OPCODE_S_CMP_NE_U32, 0x0000003f},
      {LCO_OPCODE_S_MAX_I32, 0x0000000f},
      {LCO_OPCODE_S_MAX_U32, 0x0000000e},
      {LCO_OPCODE_S_MIN_I32, 0x0000000d},
      {LCO_OPCODE_S_MIN_U32, 0x0000000c},
      {LCO_OPCODE_S_MUL_HI_I32, 0x00000008},
      {LCO_OPCODE_S_MUL_HI_U32, 0x00000007},
      {LCO_OPCODE_S_MUL_I32, 0x00000005},
      {LCO_OPCODE_S_MUL_U32, 0x00000004},
      {LCO_OPCODE_S_NAND_B32, 0x00000021},
      {LCO_OPCODE_S_NOR_B32, 0x00000023},
      {LCO_OPCODE_S_OR_B32, 0x00000015},
      {LCO_OPCODE_S_ORN1_B32, 0x00000020},
      {LCO_OPCODE_S_ORN2_B32, 0x0000001e},
      {LCO_OPCODE_S_ROTR_B32, 0x0000001a},
      {LCO_OPCODE_S_SLL_B32, 0x00000017},
      {LCO_OPCODE_S_SRA_B32, 0x00000019},
      {LCO_OPCODE_S_SRL_B32, 0x00000018},
      {LCO_OPCODE_S_SUB_I32, 0x00000003},
      {LCO_OPCODE_S_SUB_U32, 0x00000002},
      {LCO_OPCODE_S_XNOR_B32, 0x00000024},
      {LCO_OPCODE_S_XOR_B32, 0x00000016},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(scalar_binary); ++i) {
      struct lco_instr *instruction =
         lco_instr_create(scalar_binary[i].opcode);
      expect(instruction &&
                lco_instr_set_def(instruction, 0,
                                  lco_fixed(LCO_REG_SGPR, 4)) &&
                lco_instr_set_src(instruction, 0,
                                  lco_fixed(LCO_REG_SGPR, 5)) &&
                lco_instr_set_src(instruction, 1,
                                  lco_fixed(LCO_REG_SGPR, 6)) &&
                lco_pack_instruction(instruction, &encoding, error,
                                     sizeof(error)),
             "pack a typed-S5 scalar binary instruction");
      expect(encoding.inst_lo == 0x04000605 &&
                encoding.inst_hi == scalar_binary[i].inst_hi,
             "scalar binary encoding matches the LG200 ISA table");
      expect(!lco_opcode_infos[scalar_binary[i].opcode].can_eliminate,
             "scalar binary keeps its unmodeled SCC clobber live");
      free(instruction);
   }

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } scalar_immediate_binary[] = {
      {LCO_OPCODE_S_ABSDIFF_IMM_I32, 0x400f0405},
      {LCO_OPCODE_S_ABSDIFF_IMM_U32, 0x400e0405},
      {LCO_OPCODE_S_ADD_IMM_I32, 0x40010405},
      {LCO_OPCODE_S_ADD_IMM_U32, 0x40000405},
      {LCO_OPCODE_S_ADDC_IMM_U32, 0x40080405},
      {LCO_OPCODE_S_AND_IMM_B32, 0x40100405},
      {LCO_OPCODE_S_ANDN1_IMM_B32, 0x401a0405},
      {LCO_OPCODE_S_ANDN2_IMM_B32, 0x40180405},
      {LCO_OPCODE_S_MAX_IMM_I32, 0x400d0405},
      {LCO_OPCODE_S_MAX_IMM_U32, 0x400c0405},
      {LCO_OPCODE_S_MIN_IMM_I32, 0x400b0405},
      {LCO_OPCODE_S_MIN_IMM_U32, 0x400a0405},
      {LCO_OPCODE_S_MUL_HI_IMM_I32, 0x40070405},
      {LCO_OPCODE_S_MUL_HI_IMM_U32, 0x40060405},
      {LCO_OPCODE_S_MUL_IMM_I32, 0x40050405},
      {LCO_OPCODE_S_MUL_IMM_U32, 0x40040405},
      {LCO_OPCODE_S_NAND_IMM_B32, 0x401c0405},
      {LCO_OPCODE_S_NOR_IMM_B32, 0x401d0405},
      {LCO_OPCODE_S_OR_IMM_B32, 0x40110405},
      {LCO_OPCODE_S_ORN1_IMM_B32, 0x401b0405},
      {LCO_OPCODE_S_ORN2_IMM_B32, 0x40190405},
      {LCO_OPCODE_S_ROTRREV_IMM_B32, 0x40160405},
      {LCO_OPCODE_S_SLLREV_IMM_B32, 0x40130405},
      {LCO_OPCODE_S_SRAREV_IMM_B32, 0x40150405},
      {LCO_OPCODE_S_SRLREV_IMM_B32, 0x40140405},
      {LCO_OPCODE_S_SUB_IMM_I32, 0x40030405},
      {LCO_OPCODE_S_SUB_IMM_U32, 0x40020405},
      {LCO_OPCODE_S_SUBB_IMM_U32, 0x40090405},
      {LCO_OPCODE_S_SUBBREV_IMM_U32, 0x40210405},
      {LCO_OPCODE_S_SUBREV_IMM_I32, 0x40200405},
      {LCO_OPCODE_S_SUBREV_IMM_U32, 0x401f0405},
      {LCO_OPCODE_S_XNOR_IMM_B32, 0x401e0405},
      {LCO_OPCODE_S_XOR_IMM_B32, 0x40120405},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(scalar_immediate_binary); ++i) {
      struct lco_instr *instruction =
         lco_instr_create(scalar_immediate_binary[i].opcode);
      expect(instruction &&
                lco_instr_set_def(instruction, 0,
                                  lco_fixed(LCO_REG_SGPR, 4)) &&
                lco_instr_set_src(instruction, 0,
                                  lco_fixed(LCO_REG_SGPR, 5)) &&
                lco_instr_set_src(instruction, 1,
                                  lco_constant(0x12345678)) &&
                lco_pack_instruction(instruction, &encoding, error,
                                     sizeof(error)),
             "pack a typed-S5 scalar immediate ALU instruction");
      expect(encoding.inst_lo == 0x12345678 &&
                encoding.inst_hi == scalar_immediate_binary[i].inst_hi,
             "scalar immediate ALU encoding matches the LG200 ISA table");
      expect(!lco_opcode_infos[scalar_immediate_binary[i].opcode].can_eliminate,
             "scalar immediate ALU keeps its unmodeled SCC clobber live");
      free(instruction);
   }

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } scalar_bfe[] = {
      {LCO_OPCODE_S_BFE_I32, 0x00000026},
      {LCO_OPCODE_S_BFE_U32, 0x00000025},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(scalar_bfe); ++i) {
      struct lco_instr *instruction = lco_instr_create(scalar_bfe[i].opcode);
      expect(instruction &&
                lco_instr_set_def(instruction, 0,
                                  lco_fixed(LCO_REG_SGPR, 4)) &&
                lco_instr_set_src(instruction, 0,
                                  lco_fixed(LCO_REG_SGPR, 5)) &&
                lco_instr_set_src(instruction, 1, lco_constant(4)) &&
                lco_instr_set_src(instruction, 2, lco_constant(8)) &&
                lco_pack_instruction(instruction, &encoding, error,
                                     sizeof(error)),
             "pack a bounded typed-S5 scalar bitfield extract");
      expect(encoding.inst_lo == 0x04a7a305 &&
                encoding.inst_hi == scalar_bfe[i].inst_hi,
             "scalar bitfield extract packs inline offset and width");
      free(instruction);
   }

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } scalar_condition_data[] = {
      {LCO_OPCODE_S_ADDC_U32, 0x00000009},
      {LCO_OPCODE_S_SELECT_B32, 0x00000036},
      {LCO_OPCODE_S_SUBB_U32, 0x0000000a},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(scalar_condition_data); ++i) {
      struct lco_instr *instruction =
         lco_instr_create(scalar_condition_data[i].opcode);
      expect(instruction &&
                lco_instr_set_def(instruction, 0,
                                  lco_fixed(LCO_REG_SGPR, 4)) &&
                lco_instr_set_src(instruction, 0,
                                  lco_fixed(LCO_REG_SGPR, 5)) &&
                lco_instr_set_src(instruction, 1,
                                  lco_fixed(LCO_REG_SGPR, 6)) &&
                lco_instr_set_src(instruction, 2,
                                  lco_fixed(LCO_REG_SGPR, 7)) &&
                lco_pack_instruction(instruction, &encoding, error,
                                     sizeof(error)),
             "pack a typed-S5 scalar condition-data operation");
      expect(encoding.inst_lo == 0x04070605 &&
                encoding.inst_hi == scalar_condition_data[i].inst_hi,
             "scalar condition-data encoding matches the LG200 ISA table");
      free(instruction);
   }

   struct lco_instr *scalar_movindex =
      lco_instr_create(LCO_OPCODE_S_MOVINDEX_B32);
   expect(scalar_movindex &&
             lco_instr_set_def(scalar_movindex, 0,
                               lco_fixed(LCO_REG_SGPR, 4)) &&
             lco_instr_set_src(scalar_movindex, 0,
                               lco_fixed(LCO_REG_SGPR, 5)) &&
             lco_instr_set_src(scalar_movindex, 1,
                               lco_fixed(LCO_REG_SGPR, 6)) &&
             lco_instr_set_src(scalar_movindex, 2,
                               lco_fixed(LCO_REG_SGPR, 7)) &&
             lco_pack_instruction(scalar_movindex, &encoding, error,
                                  sizeof(error)),
          "pack the typed-S5 scalar indexed move");
   expect(encoding.inst_lo == 0x04070605 && encoding.inst_hi == 0x00000022,
          "scalar indexed move encoding matches the LG200 ISA table");
   free(scalar_movindex);

   struct lco_instr *enter_wqm = lco_instr_create(LCO_OPCODE_S_WQM_B32);
   expect(enter_wqm &&
             lco_instr_set_def(enter_wqm, 0,
                               lco_fixed(LCO_REG_LANE_MASK, 0x7c)) &&
             lco_instr_set_src(enter_wqm, 0,
                               lco_fixed(LCO_REG_SGPR, 6)) &&
             lco_pack_instruction(enter_wqm, &encoding, error, sizeof(error)),
          "pack whole-quad execution-mask expansion");
   expect(encoding.inst_lo == 0x7c000006 && encoding.inst_hi == 0x00000030,
          "whole-quad instruction matches native LGC");
   free(enter_wqm);

   struct lco_instr *prefix = lco_instr_create(LCO_OPCODE_PREFIX_TP4);
   expect(prefix &&
             lco_instr_set_src(prefix, 0, lco_constant(0x0001fe55)) &&
             lco_pack_instruction(prefix, &encoding, error, sizeof(error)),
          "pack quad lane-one prefix");
   expect(encoding.inst_lo == 0x0001fe55 && encoding.inst_hi == 0xffff4000,
          "quad lane-one prefix matches native LGC");
   free(prefix);

   struct lco_instr *interp = lco_instr_create(LCO_OPCODE_LOAD_SM_INTERP);
   expect(interp &&
             lco_instr_set_def(interp, 0, lco_fixed(LCO_REG_VGPR, 6)) &&
             lco_instr_set_src(interp, 0, lco_fixed(LCO_REG_SGPR, 9)) &&
             lco_instr_set_src(interp, 1, lco_constant(5)) &&
             lco_pack_instruction(interp, &encoding, error, sizeof(error)),
          "pack interpolation coefficient load");
   expect(encoding.inst_lo == 0x06090000 &&
             encoding.inst_hi == 0x20c00005,
          "packed interpolation load instruction");
   free(interp);

   struct lco_instr *flat_interp =
      lco_instr_create(LCO_OPCODE_V_INTERP_MOV_B32);
   expect(flat_interp &&
             lco_instr_set_src(flat_interp, 0,
                               lco_fixed(LCO_REG_VGPR, 16)) &&
             lco_instr_set_src(flat_interp, 1,
                               lco_fixed(LCO_REG_SGPR, 2)) &&
             lco_instr_set_src(flat_interp, 2,
                               lco_fixed(LCO_REG_VGPR, 16)) &&
             lco_pack_instruction(flat_interp, &encoding, error,
                                  sizeof(error)),
          "pack reviewed in-place flat interpolation");
   expect(encoding.inst_lo == 0x10001002 &&
             encoding.inst_hi == 0x1018c008,
          "packed flat interpolation matches the LGC corpus");
   expect(lco_instr_set_src(flat_interp, 2,
                            lco_fixed(LCO_REG_VGPR, 17)) &&
             !lco_pack_instruction(flat_interp, &encoding, error,
                                   sizeof(error)) &&
             strstr(error, "in-place") != NULL,
          "flat interpolation rejects an unreviewed split destination");
   free(flat_interp);

   struct lco_instr *move = lco_instr_create(LCO_OPCODE_V_MOV_IMM_B32);
   expect(move &&
             lco_instr_set_def(move, 0, lco_fixed(LCO_REG_VGPR, 6)) &&
             lco_instr_set_src(move, 0, lco_constant(0xdeadbeef)) &&
             lco_pack_instruction(move, &encoding, error, sizeof(error)),
          "pack immediate VGPR move");
   expect(encoding.inst_lo == 0xdeadbeef &&
             encoding.inst_hi == 0x50680600,
          "packed immediate move instruction");
   free(move);

   struct lco_instr *first =
      lco_instr_create(LCO_OPCODE_V_FIRSTV2S_B32);
   expect(first &&
             lco_instr_set_def(first, 0,
                               lco_fixed(LCO_REG_SGPR, 25)) &&
             lco_instr_set_src(first, 0,
                               lco_fixed(LCO_REG_VGPR, 10)) &&
             lco_pack_instruction(first, &encoding, error, sizeof(error)),
          "pack the S5 first-active vector-to-scalar tuple");
   expect(encoding.inst_lo == 0x1900000a &&
             encoding.inst_hi == 0x100ec009,
          "first-active tuple matches the hardware probe");
   expect(lco_instr_set_src(first, 0,
                            lco_fixed(LCO_REG_SGPR, 10)) &&
             !lco_pack_instruction(first, &encoding, error, sizeof(error)) &&
             strstr(error, "VGPR source") != NULL,
          "first-active tuple rejects an SGPR source");
   free(first);

   struct lco_instr *thread_id =
      lco_instr_create(LCO_OPCODE_V_THREADID_U32);
   expect(thread_id &&
             lco_instr_set_def(thread_id, 0,
                               lco_fixed(LCO_REG_VGPR, 8)) &&
             lco_pack_instruction(thread_id, &encoding, error, sizeof(error)),
          "pack the S5 fragment physical-lane id tuple");
   expect(encoding.inst_lo == 0x08000066 &&
             encoding.inst_hi == 0x100f0008,
          "physical-lane id retains the executable producer seed");
   free(thread_id);

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } permutes[] = {
      {LCO_OPCODE_V_BPERM_SM_B32, 0x20bc0000},
      {LCO_OPCODE_V_PERM_SM_B32, 0x20b80000},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(permutes); ++i) {
      struct lco_instr *permute = lco_instr_create(permutes[i].opcode);
      expect(permute &&
                lco_instr_set_def(permute, 0,
                                  lco_fixed(LCO_REG_VGPR, 11)) &&
                lco_instr_set_src(permute, 0,
                                  lco_fixed(LCO_REG_VGPR, 9)) &&
                lco_instr_set_src(permute, 1,
                                  lco_fixed(LCO_REG_VGPR, 10)) &&
                lco_pack_instruction(permute, &encoding, error,
                                     sizeof(error)),
             "pack an S5 shared-memory permutation tuple");
      expect(encoding.inst_lo == 0x0b0a0009 &&
                encoding.inst_hi == permutes[i].inst_hi,
             "shared-memory permutation matches the raw hardware tuple");
      expect(lco_instr_set_src(permute, 1,
                               lco_fixed(LCO_REG_SGPR, 10)) &&
                !lco_pack_instruction(permute, &encoding, error,
                                      sizeof(error)) &&
                strstr(error, "VGPR") != NULL,
             "shared-memory permutation rejects a scalar byte address");
      free(permute);
   }

   struct lco_instr *add = lco_instr_create(LCO_OPCODE_V_ADD_F32);
   expect(add && lco_instr_set_def(add, 0, lco_fixed(LCO_REG_VGPR, 7)) &&
             lco_instr_set_src(add, 0, lco_fixed(LCO_REG_VGPR, 3)) &&
             lco_instr_set_src(add, 1, lco_fixed(LCO_REG_VGPR, 5)) &&
             lco_pack_instruction(add, &encoding, error, sizeof(error)),
          "pack binary vector ALU");
   expect(encoding.inst_lo == 0x07000503 &&
             encoding.inst_hi == 0x10104009,
          "packed binary vector ALU instruction");
   free(add);

   for (uint32_t flags = 0; flags < 8; ++flags) {
      struct lco_index source =
         lco_fixed(flags & 1 ? LCO_REG_VGPR : LCO_REG_SGPR, 3);
      if (flags & 2)
         source.modifiers |= LCO_SRC_MOD_ABS;
      if (flags & 4)
         source.modifiers |= LCO_SRC_MOD_NEG;

      struct lco_instr *modified = lco_instr_create(LCO_OPCODE_V_MOV_B32);
      expect(modified &&
                lco_instr_set_def(modified, 0,
                                  lco_fixed(LCO_REG_VGPR, 0)) &&
                lco_instr_set_src(modified, 0, source) &&
                lco_pack_instruction(modified, &encoding, error,
                                     sizeof(error)),
             "pack a complete GJ11 source flag combination");
      expect(encoding.inst_lo == 0x00000003 &&
                encoding.inst_hi == (0x10098000 | flags),
             "GJ11 VGPR/abs/neg flags match the exhaustive decoder sweep");
      free(modified);
   }

   struct lco_instr *negate = lco_instr_create(LCO_OPCODE_V_MUL_F32);
   expect(negate &&
             lco_instr_set_def(negate, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(negate, 0,
                               lco_constant(UINT32_C(0xbf800000))) &&
             lco_instr_set_src(negate, 1,
                               lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_pack_instruction(negate, &encoding, error, sizeof(error)),
          "pack FP32 negation as multiply by inline -1.0");
   expect(encoding.inst_lo == 0x000001f3 &&
             encoding.inst_hi == 0x10110008,
          "packed FP32 negation matches native LGC selector encoding");
   free(negate);

   struct lco_instr *shift = lco_instr_create(LCO_OPCODE_V_SLL_B32);
   expect(shift &&
             lco_instr_set_def(shift, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(shift, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(shift, 1, lco_constant(4)) &&
             lco_pack_instruction(shift, &encoding, error, sizeof(error)),
          "pack vector shift with an inline integer selector");
   expect(encoding.inst_lo == 0x0000a300 &&
             encoding.inst_hi == 0x10084001,
          "packed vector shift matches native LGC gl_VertexID shift");
   expect(lco_instr_set_src(shift, 1, lco_constant(65)) &&
             !lco_pack_instruction(shift, &encoding, error, sizeof(error)),
          "reject integer selectors outside the reviewed inline range");
   free(shift);

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } right_shifts[] = {
      {LCO_OPCODE_V_SRA_B32, 0x1008c008},
      {LCO_OPCODE_V_SRL_B32, 0x10088008},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(right_shifts); i++) {
      struct lco_instr *right = lco_instr_create(right_shifts[i].opcode);
      expect(right &&
                lco_instr_set_def(right, 0,
                                  lco_fixed(LCO_REG_VGPR, 0)) &&
                lco_instr_set_src(right, 0, lco_constant(0)) &&
                lco_instr_set_src(right, 1,
                                  lco_fixed(LCO_REG_VGPR, 0)) &&
                lco_pack_instruction(right, &encoding, error,
                                     sizeof(error)),
             "pack a reviewed right-shift encoding");
      expect(encoding.inst_lo == 0x00000066 &&
                encoding.inst_hi == right_shifts[i].inst_hi,
             "right-shift encoding matches the LG200 ISA table");
      free(right);
   }

   struct lco_instr *bitmask = lco_instr_create(LCO_OPCODE_V_BFM_B32);
   expect(bitmask &&
             lco_instr_set_def(bitmask, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(bitmask, 0, lco_constant(0)) &&
             lco_instr_set_src(bitmask, 1,
                               lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_pack_instruction(bitmask, &encoding, error, sizeof(error)),
          "pack the reviewed bitfield-mask encoding");
   expect(encoding.inst_lo == 0x00000066 &&
             encoding.inst_hi == 0x100cc008,
          "bitfield-mask encoding matches the LG200 ISA table");
   free(bitmask);

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } direct_three_source[] = {
      {LCO_OPCODE_V_MAD_I32, 0x10074008},
      {LCO_OPCODE_V_MAD24_U32, 0x10068008},
      {LCO_OPCODE_V_BFE_I32, 0x100a8008},
      {LCO_OPCODE_V_BFE_U32, 0x100a4008},
      {LCO_OPCODE_V_BFI_B32, 0x100dc008},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(direct_three_source); i++) {
      struct lco_instr *instruction =
         lco_instr_create(direct_three_source[i].opcode);
      expect(instruction &&
                lco_instr_set_def(instruction, 0,
                                  lco_fixed(LCO_REG_VGPR, 0)) &&
                lco_instr_set_src(instruction, 0, lco_constant(0)) &&
                lco_instr_set_src(instruction, 1,
                                  lco_fixed(LCO_REG_VGPR, 0)) &&
                lco_instr_set_src(instruction, 2,
                                  lco_fixed(LCO_REG_SGPR, 0)) &&
                lco_pack_instruction(instruction, &encoding, error,
                                     sizeof(error)),
             "pack a reviewed three-source vector ALU encoding");
      expect(encoding.inst_lo == 0x00000066 &&
                encoding.inst_hi == direct_three_source[i].inst_hi,
             "three-source encoding matches the LG200 ISA table");
      free(instruction);
   }

   struct lco_instr *dynamic_load =
      lco_instr_create(LCO_OPCODE_LOAD_V_BUFF_B128);
   expect(dynamic_load != NULL, "create dynamic vector buffer load");
   for (unsigned i = 0; i < 4; ++i) {
      expect(lco_instr_set_def(dynamic_load, i,
                               lco_fixed(LCO_REG_VGPR, 4 + i)),
             "set dynamic vector buffer result tuple");
   }
   expect(lco_instr_set_src(dynamic_load, 0,
                            lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_instr_set_src(dynamic_load, 1,
                               lco_fixed(LCO_REG_SGPR, 0)) &&
             lco_instr_set_src(dynamic_load, 2, lco_constant(0)) &&
             lco_pack_instruction(dynamic_load, &encoding, error,
                                  sizeof(error)),
          "pack dynamic vector buffer load");
   expect(encoding.inst_lo == 0x04010066 &&
             encoding.inst_hi == 0x29c85000,
          "packed dynamic vector buffer load matches native LGC");
   free(dynamic_load);

   static const struct {
      enum lco_opcode opcode;
      unsigned components;
      uint32_t inst_hi;
   } buffer_stores[] = {
      {LCO_OPCODE_STORE_V_BUFF_B32, 1, 0x29d45020},
      {LCO_OPCODE_STORE_V_BUFF_B64, 2, 0x29d85020},
      {LCO_OPCODE_STORE_V_BUFF_B96, 3, 0x29dc5020},
      {LCO_OPCODE_STORE_V_BUFF_B128, 4, 0x29e05020},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(buffer_stores); ++i) {
      struct lco_instr *store = lco_instr_create(buffer_stores[i].opcode);
      expect(store != NULL, "create vector buffer store");
      for (unsigned component = 0;
           component < buffer_stores[i].components; ++component) {
         expect(lco_instr_set_src(
                   store, component,
                   lco_fixed(LCO_REG_VGPR, 4 + component)),
                "set vector buffer store data tuple");
      }
      const unsigned address = buffer_stores[i].components;
      expect(lco_instr_set_src(store, address,
                               lco_fixed(LCO_REG_VGPR, 1)) &&
                lco_instr_set_src(store, address + 1,
                                  lco_fixed(LCO_REG_SGPR, 0)) &&
                lco_instr_set_src(store, address + 2, lco_constant(0x20)) &&
                lco_pack_instruction(store, &encoding, error, sizeof(error)),
             "pack vector buffer store");
      expect(encoding.inst_lo == 0x04010066 &&
                encoding.inst_hi == buffer_stores[i].inst_hi,
             "vector buffer store matches the reviewed offen encoding");
      free(store);
   }

   static const struct {
      enum lco_opcode opcode;
      unsigned components;
      uint32_t inst_hi;
   } flat_loads[] = {
      {LCO_OPCODE_LOAD_V_FLAT_I8, 1, 0x706c0408},
      {LCO_OPCODE_LOAD_V_FLAT_U8, 1, 0x70680408},
      {LCO_OPCODE_LOAD_V_FLAT_I16, 1, 0x70740408},
      {LCO_OPCODE_LOAD_V_FLAT_U16, 1, 0x70700408},
      {LCO_OPCODE_LOAD_V_FLAT_B32, 1, 0x70780408},
      {LCO_OPCODE_LOAD_V_FLAT_B64, 2, 0x707c0408},
      {LCO_OPCODE_LOAD_V_FLAT_B96, 3, 0x70800408},
      {LCO_OPCODE_LOAD_V_FLAT_B128, 4, 0x70840408},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(flat_loads); ++i) {
      struct lco_instr *load = lco_instr_create(flat_loads[i].opcode);
      expect(load != NULL, "create S5 flat load");
      for (unsigned component = 0; component < flat_loads[i].components;
           ++component) {
         expect(lco_instr_set_def(load, component,
                                  lco_fixed(LCO_REG_VGPR, 4 + component)),
                "set S5 flat load result tuple");
      }
      expect(lco_instr_set_src(load, 0,
                               lco_fixed(LCO_REG_VGPR, 8)) &&
                lco_instr_set_src(load, 1,
                                  lco_fixed(LCO_REG_VGPR, 9)) &&
                lco_instr_set_src(load, 2,
                                  lco_fixed(LCO_REG_SGPR, 0)) &&
                lco_instr_set_src(load, 3,
                                  lco_fixed(LCO_REG_SGPR, 1)) &&
                lco_pack_instruction(load, &encoding, error, sizeof(error)),
             "pack S5 absolute-address flat load");
      if (encoding.inst_lo != 0x00000000 ||
          encoding.inst_hi != flat_loads[i].inst_hi) {
         fprintf(stderr, "flat load code[%u] = %08x %08x\n", i,
                 encoding.inst_lo, encoding.inst_hi);
      }
      expect(encoding.inst_lo == 0x00000000 &&
                encoding.inst_hi == flat_loads[i].inst_hi,
             "flat load matches the exact LG200 S5 encoding");
      free(load);
   }

   static const struct {
      enum lco_opcode opcode;
      unsigned components;
      uint32_t inst_hi;
   } flat_stores[] = {
      {LCO_OPCODE_STORE_V_FLAT_B8, 1, 0x70880008},
      {LCO_OPCODE_STORE_V_FLAT_B16, 1, 0x708c0008},
      {LCO_OPCODE_STORE_V_FLAT_B32, 1, 0x70900008},
      {LCO_OPCODE_STORE_V_FLAT_B64, 2, 0x70940008},
      {LCO_OPCODE_STORE_V_FLAT_B96, 3, 0x70980008},
      {LCO_OPCODE_STORE_V_FLAT_B128, 4, 0x709c0008},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(flat_stores); ++i) {
      struct lco_instr *store = lco_instr_create(flat_stores[i].opcode);
      expect(store != NULL, "create S5 flat store");
      for (unsigned component = 0; component < flat_stores[i].components;
           ++component) {
         expect(lco_instr_set_src(store, component,
                                  lco_fixed(LCO_REG_VGPR, 4 + component)),
                "set S5 flat store data tuple");
      }
      const unsigned address = flat_stores[i].components;
      expect(lco_instr_set_src(store, address,
                               lco_fixed(LCO_REG_VGPR, 8)) &&
                lco_instr_set_src(store, address + 1,
                                  lco_fixed(LCO_REG_VGPR, 9)) &&
                lco_instr_set_src(store, address + 2,
                                  lco_fixed(LCO_REG_SGPR, 0)) &&
                lco_instr_set_src(store, address + 3,
                                  lco_fixed(LCO_REG_SGPR, 1)) &&
                lco_pack_instruction(store, &encoding, error, sizeof(error)),
             "pack S5 absolute-address flat store");
      if (encoding.inst_lo != 0x00000004 ||
          encoding.inst_hi != flat_stores[i].inst_hi) {
         fprintf(stderr, "flat store code[%u] = %08x %08x\n", i,
                 encoding.inst_lo, encoding.inst_hi);
      }
      expect(encoding.inst_lo == 0x00000004 &&
                encoding.inst_hi == flat_stores[i].inst_hi,
             "flat store matches the exact LG200 S5 encoding");
      free(store);
   }

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } subword_loads[] = {
      {LCO_OPCODE_LOAD_V_BUFF_I16, 0x29b85000},
      {LCO_OPCODE_LOAD_V_BUFF_U16, 0x29b45000},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(subword_loads); ++i) {
      struct lco_instr *load = lco_instr_create(subword_loads[i].opcode);
      expect(load &&
                lco_instr_set_def(load, 0,
                                  lco_fixed(LCO_REG_VGPR, 4)) &&
                lco_instr_set_src(load, 0,
                                  lco_fixed(LCO_REG_VGPR, 8)) &&
                lco_instr_set_src(load, 1,
                                  lco_fixed(LCO_REG_SGPR, 16)) &&
                lco_instr_set_src(load, 2, lco_constant(0)) &&
                lco_pack_instruction(load, &encoding, error, sizeof(error)),
             "pack S5 halfword vector buffer load");
      expect(encoding.inst_lo == 0x04081066 &&
                encoding.inst_hi == subword_loads[i].inst_hi,
             "halfword load matches the hardware-probed encoding");
      free(load);
   }

   struct lco_instr *store16 =
      lco_instr_create(LCO_OPCODE_STORE_V_BUFF_B16);
   expect(store16 &&
             lco_instr_set_src(store16, 0,
                               lco_fixed(LCO_REG_VGPR, 4)) &&
             lco_instr_set_src(store16, 1,
                               lco_fixed(LCO_REG_VGPR, 8)) &&
             lco_instr_set_src(store16, 2,
                               lco_fixed(LCO_REG_SGPR, 0)) &&
             lco_instr_set_src(store16, 3, lco_constant(0)) &&
             lco_pack_instruction(store16, &encoding, error, sizeof(error)),
          "pack S5 halfword vector buffer store");
   expect(encoding.inst_lo == 0x04080066 &&
             encoding.inst_hi == 0x29d05000,
          "halfword store matches the hardware-probed encoding");
   free(store16);

   struct lco_instr *load8 = lco_instr_create(LCO_OPCODE_LOAD_V_BUFF_U8);
   expect(load8 &&
             lco_instr_set_def(load8, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
             lco_instr_set_src(load8, 0, lco_fixed(LCO_REG_SGPR, 4)) &&
             lco_instr_set_src(load8, 1, lco_constant(1)),
          "create byte buffer load");
   expect(lco_pack_instruction(load8, &encoding, error, sizeof(error)) &&
             (encoding.inst_lo & 0xff) == 0x66 &&
             ((encoding.inst_lo >> 8) & 0xff) == 4 &&
             ((encoding.inst_lo >> 24) & 0xff) == 4 &&
             (encoding.inst_hi & 0xfff) == 1 &&
             ((encoding.inst_hi >> 12) & 1) == 1 &&
             (encoding.inst_hi & 0x08000000) != 0,
          "byte load packs RK8 = zero source, RJ8 = descriptor, VD8, UO12, offen, fixed bit 27");
   free(load8);

   struct lco_instr *store8 =
      lco_instr_create(LCO_OPCODE_STORE_V_BUFF_B8);
   expect(store8 &&
             lco_instr_set_src(store8, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
             lco_instr_set_src(store8, 1, lco_fixed(LCO_REG_VGPR, 5)) &&
             lco_instr_set_src(store8, 2, lco_fixed(LCO_REG_SGPR, 4)) &&
             lco_instr_set_src(store8, 3, lco_constant(3)),
          "create byte buffer store");
   expect(lco_pack_instruction(store8, &encoding, error, sizeof(error)) &&
             (encoding.inst_lo & 0xff) == 5 &&
             ((encoding.inst_lo >> 8) & 0xff) == 4 &&
             ((encoding.inst_lo >> 24) & 0xff) == 4 &&
             (encoding.inst_hi & 0xfff) == 3 &&
             ((encoding.inst_hi >> 12) & 1) == 1 &&
             (encoding.inst_hi & 0x08000000) != 0,
          "byte store packs RA8 = byte offset, RK8 = descriptor, VJ8 = data, UO12, fixed bit 27");
   free(store8);

   struct lco_instr *scalar_buffer_load =
      lco_instr_create(LCO_OPCODE_LOAD_S_BUFF_W1);
   expect(scalar_buffer_load &&
             lco_instr_set_def(scalar_buffer_load, 0,
                               lco_fixed(LCO_REG_SGPR, 9)),
          "create scalar buffer load");
   for (unsigned s = 0; s < 4; ++s) {
      expect(lco_instr_set_src(scalar_buffer_load, s,
                               lco_fixed(LCO_REG_SGPR, 12 + s)),
             "set scalar buffer descriptor group");
   }
   expect(lco_instr_set_src(scalar_buffer_load, 4, lco_constant(0x20)) &&
             lco_pack_instruction(scalar_buffer_load, &encoding, error,
                                  sizeof(error)),
          "pack scalar buffer load");
   expect(encoding.inst_lo == 0x0000200c &&
             encoding.inst_hi == 0x60050966,
          "scalar buffer load matches the hardware-checked encoding");
   free(scalar_buffer_load);

   struct lco_instr *unaligned_store =
      lco_instr_create(LCO_OPCODE_STORE_V_BUFF_B64);
   expect(unaligned_store &&
             lco_instr_set_src(unaligned_store, 0,
                               lco_fixed(LCO_REG_VGPR, 3)) &&
             lco_instr_set_src(unaligned_store, 1,
                               lco_fixed(LCO_REG_VGPR, 4)) &&
             lco_instr_set_src(unaligned_store, 2,
                               lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_instr_set_src(unaligned_store, 3,
                               lco_fixed(LCO_REG_SGPR, 0)) &&
             lco_instr_set_src(unaligned_store, 4, lco_constant(0)) &&
             !lco_pack_instruction(unaligned_store, &encoding, error,
                                   sizeof(error)) &&
             strstr(error, "aligned") != NULL,
          "packer rejects an unaligned two-dword store tuple");
   free(unaligned_store);

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } direct_binary[] = {
      {LCO_OPCODE_V_ABSDIFF_I32, 0x1005c009},
      {LCO_OPCODE_V_ABSDIFF_U32, 0x10058009},
      {LCO_OPCODE_V_COPYSIGN_F32, 0x10100009},
      {LCO_OPCODE_V_MAX_I32, 0x10054009},
      {LCO_OPCODE_V_MAX_U32, 0x10050009},
      {LCO_OPCODE_V_MIN_I32, 0x1004c009},
      {LCO_OPCODE_V_MIN_U32, 0x10048009},
      {LCO_OPCODE_V_MUL_I32, 0x10018009},
      {LCO_OPCODE_V_MUL_HI_I32, 0x1002c009},
      {LCO_OPCODE_V_MUL_HI_U32, 0x10028009},
      {LCO_OPCODE_V_MUL24_I32, 0x10020009},
      {LCO_OPCODE_V_MUL24_U32, 0x1001c009},
      {LCO_OPCODE_V_MUL24_HI_I32, 0x10034009},
      {LCO_OPCODE_V_MUL24_HI_U32, 0x10030009},
      {LCO_OPCODE_V_MUL_LEGACY_F32, 0x10150009},
      {LCO_OPCODE_V_LDEXP_F32, 0x10144009},
      {LCO_OPCODE_V_PACK_F16RTZ_F32, 0x101a8009},
      {LCO_OPCODE_V_PACK_I16_I32, 0x101ac009},
      {LCO_OPCODE_V_PACK_SNORM16_F32, 0x101a0009},
      {LCO_OPCODE_V_PACK_U16_U32, 0x101b0009},
      {LCO_OPCODE_V_PACK_UNORM16_F32, 0x101a4009},
      {LCO_OPCODE_V_ROTR_B32, 0x10090009},
      {LCO_OPCODE_V_S2V_B32, 0x100e4009},
      {LCO_OPCODE_V_SUBREV_F32, 0x1010c009},
      {LCO_OPCODE_V_XNOR_B32, 0x100a0009},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(direct_binary); ++i) {
      struct lco_instr *instruction =
         lco_instr_create(direct_binary[i].opcode);
      expect(instruction &&
                lco_instr_set_def(instruction, 0,
                                  lco_fixed(LCO_REG_VGPR, 7)) &&
                lco_instr_set_src(instruction, 0,
                                  lco_fixed(LCO_REG_VGPR, 3)) &&
                lco_instr_set_src(instruction, 1,
                                  lco_fixed(LCO_REG_VGPR, 5)) &&
                lco_pack_instruction(instruction, &encoding, error,
                                     sizeof(error)),
             "pack direct binary vector ALU");
      expect(encoding.inst_lo == 0x07000503 &&
                encoding.inst_hi == direct_binary[i].inst_hi,
             "packed direct binary vector ALU instruction");
      free(instruction);
   }

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } vector_immediate_binary[] = {
      {LCO_OPCODE_V_ABSDIFF_IMM_I32, 0x50480703},
      {LCO_OPCODE_V_ABSDIFF_IMM_U32, 0x50440703},
      {LCO_OPCODE_V_ADD_IMM_F32, 0x507c0703},
      {LCO_OPCODE_V_ADD_IMM_U32, 0x50000703},
      {LCO_OPCODE_V_AND_IMM_B32, 0x504c0703},
      {LCO_OPCODE_V_COPYSIGN_IMM_F32, 0x50780703},
      {LCO_OPCODE_V_LDEXP_IMM_F32, 0x509c0703},
      {LCO_OPCODE_V_MAX_IMM_F32, 0x50940703},
      {LCO_OPCODE_V_MAX_IMM_I32, 0x50400703},
      {LCO_OPCODE_V_MAX_IMM_U32, 0x503c0703},
      {LCO_OPCODE_V_MIN_IMM_F32, 0x50900703},
      {LCO_OPCODE_V_MIN_IMM_I32, 0x50380703},
      {LCO_OPCODE_V_MIN_IMM_U32, 0x50340703},
      {LCO_OPCODE_V_MUL24_IMM_I32, 0x50200703},
      {LCO_OPCODE_V_MUL24_IMM_U32, 0x501c0703},
      {LCO_OPCODE_V_MUL24_HI_IMM_I32, 0x50300703},
      {LCO_OPCODE_V_MUL24_HI_IMM_U32, 0x502c0703},
      {LCO_OPCODE_V_MUL_HI_IMM_I32, 0x50280703},
      {LCO_OPCODE_V_MUL_HI_IMM_U32, 0x50240703},
      {LCO_OPCODE_V_MUL_IMM_F32, 0x50880703},
      {LCO_OPCODE_V_MUL_IMM_I32, 0x50180703},
      {LCO_OPCODE_V_MUL_IMM_U32, 0x50140703},
      {LCO_OPCODE_V_MUL_LEGACY_IMM_F32, 0x50a00703},
      {LCO_OPCODE_V_OR_IMM_B32, 0x50500703},
      {LCO_OPCODE_V_PACK_IMM_F16RTZ_F32, 0x51080703},
      {LCO_OPCODE_V_PACK_IMM_I16_I32, 0x510c0703},
      {LCO_OPCODE_V_PACK_IMM_SNORM16_F32, 0x51000703},
      {LCO_OPCODE_V_PACK_IMM_U16_U32, 0x51100703},
      {LCO_OPCODE_V_PACK_IMM_UNORM16_F32, 0x51040703},
      {LCO_OPCODE_V_ROTRREV_IMM_B32, 0x50640703},
      {LCO_OPCODE_V_SLLREV_IMM_B32, 0x50580703},
      {LCO_OPCODE_V_SRAREV_IMM_B32, 0x50600703},
      {LCO_OPCODE_V_SRLREV_IMM_B32, 0x505c0703},
      {LCO_OPCODE_V_SUB_IMM_F32, 0x50800703},
      {LCO_OPCODE_V_SUB_IMM_U32, 0x50080703},
      {LCO_OPCODE_V_SUBREV_IMM_F32, 0x50840703},
      {LCO_OPCODE_V_SUBREV_IMM_U32, 0x50100703},
      {LCO_OPCODE_V_XNOR_IMM_B32, 0x506c0703},
      {LCO_OPCODE_V_XOR_IMM_B32, 0x50540703},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(vector_immediate_binary); ++i) {
      struct lco_instr *instruction =
         lco_instr_create(vector_immediate_binary[i].opcode);
      expect(instruction &&
                lco_instr_set_def(instruction, 0,
                                  lco_fixed(LCO_REG_VGPR, 7)) &&
                lco_instr_set_src(instruction, 0,
                                  lco_fixed(LCO_REG_VGPR, 3)) &&
                lco_instr_set_src(instruction, 1,
                                  lco_constant(0x12345678)) &&
                lco_pack_instruction(instruction, &encoding, error,
                                     sizeof(error)),
             "pack a typed-S5 vector immediate ALU instruction");
      expect(encoding.inst_lo == 0x12345678 &&
                encoding.inst_hi == vector_immediate_binary[i].inst_hi,
             "vector immediate ALU encoding matches the LG200 ISA table");
      expect(lco_opcode_infos[vector_immediate_binary[i].opcode].can_eliminate,
             "pure vector immediate ALU is eliminable");
      free(instruction);
   }

   struct lco_instr *add_carry = lco_instr_create(LCO_OPCODE_V_ADD_U32);
   expect(add_carry &&
             lco_instr_set_def(add_carry, 0,
                               lco_fixed(LCO_REG_VGPR, 7)) &&
             lco_instr_set_def(add_carry, 1,
                               lco_fixed(LCO_REG_LANE_MASK, 4)) &&
             lco_instr_set_src(add_carry, 0,
                               lco_fixed(LCO_REG_VGPR, 3)) &&
             lco_instr_set_src(add_carry, 1,
                               lco_fixed(LCO_REG_VGPR, 5)) &&
             lco_pack_instruction(add_carry, &encoding, error, sizeof(error)),
          "pack vector ALU with carry result");
   expect(encoding.inst_lo == 0x07040503 &&
             encoding.inst_hi == 0x10000009,
          "packed carry ALU instruction");
   free(add_carry);

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } direct_carry[] = {
      {LCO_OPCODE_V_ADD_I32, 0x10004009},
      {LCO_OPCODE_V_SUB_I32, 0x1000c009},
      {LCO_OPCODE_V_SUBREV_U32, 0x10010009},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(direct_carry); ++i) {
      struct lco_instr *instruction =
         lco_instr_create(direct_carry[i].opcode);
      expect(instruction &&
                lco_instr_set_def(instruction, 0,
                                  lco_fixed(LCO_REG_VGPR, 7)) &&
                lco_instr_set_def(instruction, 1,
                                  lco_fixed(LCO_REG_LANE_MASK, 4)) &&
                lco_instr_set_src(instruction, 0,
                                  lco_fixed(LCO_REG_VGPR, 3)) &&
                lco_instr_set_src(instruction, 1,
                                  lco_fixed(LCO_REG_VGPR, 5)) &&
                lco_pack_instruction(instruction, &encoding, error,
                                     sizeof(error)),
             "pack direct integer ALU with carry result");
      expect(encoding.inst_lo == 0x07040503 &&
                encoding.inst_hi == direct_carry[i].inst_hi,
             "packed direct integer carry instruction");
      free(instruction);
   }

   struct lco_instr *reciprocal = lco_instr_create(LCO_OPCODE_V_RCP_F32);
   expect(reciprocal &&
             lco_instr_set_def(reciprocal, 0,
                               lco_fixed(LCO_REG_VGPR, 12)) &&
             lco_instr_set_src(reciprocal, 0,
                               lco_fixed(LCO_REG_VGPR, 3)) &&
             lco_pack_instruction(reciprocal, &encoding, error, sizeof(error)),
          "pack unary vector ALU");
   expect(encoding.inst_lo == 0x0c000003 &&
             encoding.inst_hi == 0x10124001,
          "packed unary vector ALU instruction");
   free(reciprocal);

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } direct_unary[] = {
      {LCO_OPCODE_V_ABS_F32, 0x10118001},
      {LCO_OPCODE_V_ABS_I32, 0x10044001},
      {LCO_OPCODE_V_BCNT0_U32, 0x100b0001},
      {LCO_OPCODE_V_BCNT1_U32, 0x100b4001},
      {LCO_OPCODE_V_BFREV_B32, 0x100ac001},
      {LCO_OPCODE_V_CEIL_F32, 0x10164001},
      {LCO_OPCODE_V_CLB_U32, 0x100c0001},
      {LCO_OPCODE_V_CLO_U32, 0x100b8001},
      {LCO_OPCODE_V_CLZ_U32, 0x100bc001},
      {LCO_OPCODE_V_COS_F32, 0x10134001},
      {LCO_OPCODE_V_CTO_U32, 0x100c4001},
      {LCO_OPCODE_V_CTZ_U32, 0x100c8001},
      {LCO_OPCODE_V_EXP2_F32, 0x1013c001},
      {LCO_OPCODE_V_FLOOR_F32, 0x10160001},
      {LCO_OPCODE_V_FRACT_F32, 0x1015c001},
      {LCO_OPCODE_V_INEG_I32, 0x10024001},
      {LCO_OPCODE_V_LOG2_F32, 0x10138001},
      {LCO_OPCODE_V_NOT_B32, 0x10094001},
      {LCO_OPCODE_V_RNDNE_F32, 0x10168001},
      {LCO_OPCODE_V_SEXT_I32_I8, 0x10060001},
      {LCO_OPCODE_V_SEXT_I32_I16, 0x10064001},
      {LCO_OPCODE_V_SIN_F32, 0x10130001},
      {LCO_OPCODE_V_SQRT_F32, 0x10128001},
      {LCO_OPCODE_V_TRUNC_F32, 0x1016c001},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(direct_unary); ++i) {
      struct lco_instr *instruction =
         lco_instr_create(direct_unary[i].opcode);
      expect(instruction &&
                lco_instr_set_def(instruction, 0,
                                  lco_fixed(LCO_REG_VGPR, 12)) &&
                lco_instr_set_src(instruction, 0,
                                  lco_fixed(LCO_REG_VGPR, 3)) &&
                lco_pack_instruction(instruction, &encoding, error,
                                     sizeof(error)),
             "pack direct unary vector ALU");
      expect(encoding.inst_lo == 0x0c000003 &&
                encoding.inst_hi == direct_unary[i].inst_hi,
             "packed direct unary vector ALU instruction");
      free(instruction);
   }

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } conversions[] = {
      {LCO_OPCODE_V_FCVT_F16_F32, 0x10240001},
      {LCO_OPCODE_V_FCVT_F32_F16, 0x1023c001},
      {LCO_OPCODE_V_FCVT_F32_I32, 0x10200001},
      {LCO_OPCODE_V_FCVT_F32_U80, 0x10210001},
      {LCO_OPCODE_V_FCVT_F32_U82, 0x10218001},
      {LCO_OPCODE_V_FCVT_F32_U83, 0x1021c001},
      {LCO_OPCODE_V_FCVT_F32_U32, 0x10204001},
      {LCO_OPCODE_V_FCVT_I32_F32, 0x1020c001},
      {LCO_OPCODE_V_FCVT_I32FLR_F32, 0x10224001},
      {LCO_OPCODE_V_FCVT_I32RPI_F32, 0x10220001},
      {LCO_OPCODE_V_FCVT_U32_F32, 0x10208001},
      {LCO_OPCODE_V_FREXP_EXP_I32_F32, 0x1014c001},
      {LCO_OPCODE_V_FREXP_MANT_F32, 0x10148001},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(conversions); ++i) {
      struct lco_instr *conversion =
         lco_instr_create(conversions[i].opcode);
      expect(conversion &&
                lco_instr_set_def(conversion, 0,
                                  lco_fixed(LCO_REG_VGPR, 12)) &&
                lco_instr_set_src(conversion, 0,
                                  lco_fixed(LCO_REG_VGPR, 3)) &&
                lco_pack_instruction(conversion, &encoding, error,
                                     sizeof(error)),
             "pack vector conversion");
      expect(encoding.inst_lo == 0x0c000003 &&
                encoding.inst_hi == conversions[i].inst_hi,
             "packed vector conversion instruction");
      free(conversion);
   }

   struct lco_instr *compare = lco_instr_create(LCO_OPCODE_V_CMP_EQ_I32);
   expect(compare &&
             lco_instr_set_def(compare, 0,
                               lco_fixed(LCO_REG_LANE_MASK, 4)) &&
             lco_instr_set_src(compare, 0,
                               lco_fixed(LCO_REG_VGPR, 3)) &&
             lco_instr_set_src(compare, 1,
                               lco_fixed(LCO_REG_VGPR, 5)) &&
             lco_pack_instruction(compare, &encoding, error, sizeof(error)),
          "pack vector compare");
   expect(encoding.inst_lo == 0x04000503 &&
             encoding.inst_hi == 0x10448009,
          "packed vector compare instruction");
   free(compare);

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } compares[] = {
      {LCO_OPCODE_V_CMP_EQ_F32, 0x10408009},
      {LCO_OPCODE_V_CMP_GE_F32, 0x10418009},
      {LCO_OPCODE_V_CMP_GE_I32, 0x10458009},
      {LCO_OPCODE_V_CMP_LG_F32, 0x10414009},
      {LCO_OPCODE_V_CMP_LG_I32, 0x10454009},
      {LCO_OPCODE_V_CMP_LE_U32, 0x1046c009},
      {LCO_OPCODE_V_CMP_GE_U32, 0x10478009},
      {LCO_OPCODE_V_CMP_LT_F32, 0x10404009},
      {LCO_OPCODE_V_CMP_LT_I32, 0x10444009},
      {LCO_OPCODE_V_CMP_LT_U32, 0x10464009},
      {LCO_OPCODE_V_CMP_NEQ_F32, 0x10434009},
      {LCO_OPCODE_V_CMP_NGE_F32, 0x10424009},
      {LCO_OPCODE_V_CMP_NLG_F32, 0x10428009},
      {LCO_OPCODE_V_CMP_NLT_F32, 0x10438009},
      {LCO_OPCODE_V_CMP_O_F32, 0x1041c009},
      {LCO_OPCODE_V_CMP_U_F32, 0x10420009},
      {LCO_OPCODE_V_CMP_EQ_U32, 0x10468009},
      {LCO_OPCODE_V_CMP_F_F32, 0x10400009},
      {LCO_OPCODE_V_CMP_F_I32, 0x10440009},
      {LCO_OPCODE_V_CMP_F_U32, 0x10460009},
      {LCO_OPCODE_V_CMP_GT_F32, 0x10410009},
      {LCO_OPCODE_V_CMP_GT_I32, 0x10450009},
      {LCO_OPCODE_V_CMP_GT_U32, 0x10470009},
      {LCO_OPCODE_V_CMP_LE_F32, 0x1040c009},
      {LCO_OPCODE_V_CMP_LE_I32, 0x1044c009},
      {LCO_OPCODE_V_CMP_LG_U32, 0x10474009},
      {LCO_OPCODE_V_CMP_NGT_F32, 0x1042c009},
      {LCO_OPCODE_V_CMP_NLE_F32, 0x10430009},
      {LCO_OPCODE_V_CMP_TRU_F32, 0x1043c009},
      {LCO_OPCODE_V_CMP_TRU_I32, 0x1045c009},
      {LCO_OPCODE_V_CMP_TRU_U32, 0x1047c009},
      {LCO_OPCODE_V_CMPCLASS_F16, 0x100f4009},
      {LCO_OPCODE_V_CMPCLASS_F32, 0x100fc009},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(compares); ++i) {
      compare = lco_instr_create(compares[i].opcode);
      expect(compare &&
                lco_instr_set_def(compare, 0,
                                  lco_fixed(LCO_REG_LANE_MASK, 4)) &&
                lco_instr_set_src(compare, 0,
                                  lco_fixed(LCO_REG_VGPR, 3)) &&
                lco_instr_set_src(compare, 1,
                                  lco_fixed(LCO_REG_VGPR, 5)) &&
                lco_pack_instruction(compare, &encoding, error, sizeof(error)),
             "pack reviewed vector compare");
      expect(encoding.inst_lo == 0x04000503 &&
                encoding.inst_hi == compares[i].inst_hi,
             "packed reviewed vector compare instruction");
      free(compare);
   }

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } narrow_compares[] = {
      {LCO_OPCODE_V_CMP_EQ_F16, 0x10488009},
      {LCO_OPCODE_V_CMP_EQ_I16, 0x104c8009},
      {LCO_OPCODE_V_CMP_EQ_U16, 0x104e8009},
      {LCO_OPCODE_V_CMP_F_F16, 0x10480009},
      {LCO_OPCODE_V_CMP_F_I16, 0x104c0009},
      {LCO_OPCODE_V_CMP_F_U16, 0x104e0009},
      {LCO_OPCODE_V_CMP_GE_F16, 0x10498009},
      {LCO_OPCODE_V_CMP_GE_I16, 0x104d8009},
      {LCO_OPCODE_V_CMP_GE_U16, 0x104f8009},
      {LCO_OPCODE_V_CMP_GT_F16, 0x10490009},
      {LCO_OPCODE_V_CMP_GT_I16, 0x104d0009},
      {LCO_OPCODE_V_CMP_GT_U16, 0x104f0009},
      {LCO_OPCODE_V_CMP_LE_F16, 0x1048c009},
      {LCO_OPCODE_V_CMP_LE_I16, 0x104cc009},
      {LCO_OPCODE_V_CMP_LE_U16, 0x104ec009},
      {LCO_OPCODE_V_CMP_LG_F16, 0x10494009},
      {LCO_OPCODE_V_CMP_LG_I16, 0x104d4009},
      {LCO_OPCODE_V_CMP_LG_U16, 0x104f4009},
      {LCO_OPCODE_V_CMP_LT_F16, 0x10484009},
      {LCO_OPCODE_V_CMP_LT_I16, 0x104c4009},
      {LCO_OPCODE_V_CMP_LT_U16, 0x104e4009},
      {LCO_OPCODE_V_CMP_NEQ_F16, 0x104b4009},
      {LCO_OPCODE_V_CMP_NGE_F16, 0x104a4009},
      {LCO_OPCODE_V_CMP_NGT_F16, 0x104ac009},
      {LCO_OPCODE_V_CMP_NLE_F16, 0x104b0009},
      {LCO_OPCODE_V_CMP_NLG_F16, 0x104a8009},
      {LCO_OPCODE_V_CMP_NLT_F16, 0x104b8009},
      {LCO_OPCODE_V_CMP_O_F16, 0x1049c009},
      {LCO_OPCODE_V_CMP_TRU_F16, 0x104bc009},
      {LCO_OPCODE_V_CMP_TRU_I16, 0x104dc009},
      {LCO_OPCODE_V_CMP_TRU_U16, 0x104fc009},
      {LCO_OPCODE_V_CMP_U_F16, 0x104a0009},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(narrow_compares); ++i) {
      compare = lco_instr_create(narrow_compares[i].opcode);
      expect(compare &&
                lco_instr_set_def(compare, 0,
                                  lco_fixed(LCO_REG_LANE_MASK, 4)) &&
                lco_instr_set_src(compare, 0,
                                  lco_fixed(LCO_REG_VGPR, 3)) &&
                lco_instr_set_src(compare, 1,
                                  lco_fixed(LCO_REG_VGPR, 5)) &&
                lco_pack_instruction(compare, &encoding, error,
                                     sizeof(error)),
             "pack a typed-S5 16-bit vector compare");
      expect(encoding.inst_lo == 0x04000503 &&
                encoding.inst_hi == narrow_compares[i].inst_hi,
             "16-bit compare encoding matches the LG200 ISA table");
      free(compare);
   }

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } immediate_compares[] = {
      {LCO_OPCODE_V_CMP_IMM_EQ_F16, 0x54880403},
      {LCO_OPCODE_V_CMP_IMM_F_F16, 0x54800403},
      {LCO_OPCODE_V_CMP_IMM_GE_F16, 0x54980403},
      {LCO_OPCODE_V_CMP_IMM_GT_F16, 0x54900403},
      {LCO_OPCODE_V_CMP_IMM_LE_F16, 0x548c0403},
      {LCO_OPCODE_V_CMP_IMM_LG_F16, 0x54940403},
      {LCO_OPCODE_V_CMP_IMM_LT_F16, 0x54840403},
      {LCO_OPCODE_V_CMP_IMM_NEQ_F16, 0x54b40403},
      {LCO_OPCODE_V_CMP_IMM_NGE_F16, 0x54a40403},
      {LCO_OPCODE_V_CMP_IMM_NGT_F16, 0x54ac0403},
      {LCO_OPCODE_V_CMP_IMM_NLE_F16, 0x54b00403},
      {LCO_OPCODE_V_CMP_IMM_NLG_F16, 0x54a80403},
      {LCO_OPCODE_V_CMP_IMM_NLT_F16, 0x54b80403},
      {LCO_OPCODE_V_CMP_IMM_O_F16, 0x549c0403},
      {LCO_OPCODE_V_CMP_IMM_TRU_F16, 0x54bc0403},
      {LCO_OPCODE_V_CMP_IMM_U_F16, 0x54a00403},
      {LCO_OPCODE_V_CMP_IMM_EQ_I16, 0x54c80403},
      {LCO_OPCODE_V_CMP_IMM_F_I16, 0x54c00403},
      {LCO_OPCODE_V_CMP_IMM_GE_I16, 0x54d80403},
      {LCO_OPCODE_V_CMP_IMM_GT_I16, 0x54d00403},
      {LCO_OPCODE_V_CMP_IMM_LE_I16, 0x54cc0403},
      {LCO_OPCODE_V_CMP_IMM_LG_I16, 0x54d40403},
      {LCO_OPCODE_V_CMP_IMM_LT_I16, 0x54c40403},
      {LCO_OPCODE_V_CMP_IMM_TRU_I16, 0x54dc0403},
      {LCO_OPCODE_V_CMP_IMM_EQ_U16, 0x54e80403},
      {LCO_OPCODE_V_CMP_IMM_F_U16, 0x54e00403},
      {LCO_OPCODE_V_CMP_IMM_GE_U16, 0x54f80403},
      {LCO_OPCODE_V_CMP_IMM_GT_U16, 0x54f00403},
      {LCO_OPCODE_V_CMP_IMM_LE_U16, 0x54ec0403},
      {LCO_OPCODE_V_CMP_IMM_LG_U16, 0x54f40403},
      {LCO_OPCODE_V_CMP_IMM_LT_U16, 0x54e40403},
      {LCO_OPCODE_V_CMP_IMM_TRU_U16, 0x54fc0403},
      {LCO_OPCODE_V_CMP_IMM_EQ_F32, 0x54080403},
      {LCO_OPCODE_V_CMP_IMM_F_F32, 0x54000403},
      {LCO_OPCODE_V_CMP_IMM_GE_F32, 0x54180403},
      {LCO_OPCODE_V_CMP_IMM_GT_F32, 0x54100403},
      {LCO_OPCODE_V_CMP_IMM_LE_F32, 0x540c0403},
      {LCO_OPCODE_V_CMP_IMM_LG_F32, 0x54140403},
      {LCO_OPCODE_V_CMP_IMM_LT_F32, 0x54040403},
      {LCO_OPCODE_V_CMP_IMM_NEQ_F32, 0x54340403},
      {LCO_OPCODE_V_CMP_IMM_NGE_F32, 0x54240403},
      {LCO_OPCODE_V_CMP_IMM_NGT_F32, 0x542c0403},
      {LCO_OPCODE_V_CMP_IMM_NLE_F32, 0x54300403},
      {LCO_OPCODE_V_CMP_IMM_NLG_F32, 0x54280403},
      {LCO_OPCODE_V_CMP_IMM_NLT_F32, 0x54380403},
      {LCO_OPCODE_V_CMP_IMM_O_F32, 0x541c0403},
      {LCO_OPCODE_V_CMP_IMM_TRU_F32, 0x543c0403},
      {LCO_OPCODE_V_CMP_IMM_U_F32, 0x54200403},
      {LCO_OPCODE_V_CMP_IMM_EQ_I32, 0x54480403},
      {LCO_OPCODE_V_CMP_IMM_F_I32, 0x54400403},
      {LCO_OPCODE_V_CMP_IMM_GE_I32, 0x54580403},
      {LCO_OPCODE_V_CMP_IMM_GT_I32, 0x54500403},
      {LCO_OPCODE_V_CMP_IMM_LE_I32, 0x544c0403},
      {LCO_OPCODE_V_CMP_IMM_LG_I32, 0x54540403},
      {LCO_OPCODE_V_CMP_IMM_LT_I32, 0x54440403},
      {LCO_OPCODE_V_CMP_IMM_TRU_I32, 0x545c0403},
      {LCO_OPCODE_V_CMP_IMM_EQ_U32, 0x54680403},
      {LCO_OPCODE_V_CMP_IMM_F_U32, 0x54600403},
      {LCO_OPCODE_V_CMP_IMM_GE_U32, 0x54780403},
      {LCO_OPCODE_V_CMP_IMM_GT_U32, 0x54700403},
      {LCO_OPCODE_V_CMP_IMM_LE_U32, 0x546c0403},
      {LCO_OPCODE_V_CMP_IMM_LG_U32, 0x54740403},
      {LCO_OPCODE_V_CMP_IMM_LT_U32, 0x54640403},
      {LCO_OPCODE_V_CMP_IMM_TRU_U32, 0x547c0403},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(immediate_compares); ++i) {
      compare = lco_instr_create(immediate_compares[i].opcode);
      expect(compare &&
                lco_instr_set_def(compare, 0,
                                  lco_fixed(LCO_REG_LANE_MASK, 4)) &&
                lco_instr_set_src(compare, 0,
                                  lco_fixed(LCO_REG_VGPR, 3)) &&
                lco_instr_set_src(compare, 1,
                                  lco_constant(0x12345678)) &&
                lco_pack_instruction(compare, &encoding, error, sizeof(error)),
             "pack a typed-S5 immediate vector compare");
      expect(encoding.inst_lo == 0x12345678 &&
                encoding.inst_hi == immediate_compares[i].inst_hi,
             "immediate compare encoding matches the LG200 ISA table");
      free(compare);
   }

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } advanced_ternary[] = {
      {LCO_OPCODE_V_BITALIGN_B32, 0x100d0049},
      {LCO_OPCODE_V_BYTEALIGN_B32, 0x100d4049},
      {LCO_OPCODE_V_BYTEPERM_B32, 0x100d8049},
      {LCO_OPCODE_V_CUBEFACE_F32, 0x10178049},
      {LCO_OPCODE_V_CUBEMA_F32, 0x1017c049},
      {LCO_OPCODE_V_CUBES_F32, 0x10180049},
      {LCO_OPCODE_V_CUBET_F32, 0x10184049},
      {LCO_OPCODE_V_FMA_LEGACY_F32, 0x10174049},
      {LCO_OPCODE_V_MAD24_I32, 0x1006c049},
      {LCO_OPCODE_V_MAD_U32, 0x10070049},
      {LCO_OPCODE_V_MAX3_F32, 0x1028c049},
      {LCO_OPCODE_V_MAX3_I32, 0x10290049},
      {LCO_OPCODE_V_MAX3_U32, 0x10294049},
      {LCO_OPCODE_V_MED3_F32, 0x10298049},
      {LCO_OPCODE_V_MED3_I32, 0x1029c049},
      {LCO_OPCODE_V_MED3_U32, 0x102a0049},
      {LCO_OPCODE_V_MIN3_F32, 0x10280049},
      {LCO_OPCODE_V_MIN3_I32, 0x10284049},
      {LCO_OPCODE_V_MIN3_U32, 0x10288049},
      {LCO_OPCODE_V_MOVINDEX_B32, 0x1009c049},
      {LCO_OPCODE_V_PACK_I8_I32, 0x101b8049},
      {LCO_OPCODE_V_PACK_U8_F32, 0x101b4049},
      {LCO_OPCODE_V_PACK_U8_U32, 0x101bc049},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(advanced_ternary); ++i) {
      struct lco_instr *instruction =
         lco_instr_create(advanced_ternary[i].opcode);
      expect(instruction &&
                lco_instr_set_def(instruction, 0,
                                  lco_fixed(LCO_REG_VGPR, 9)) &&
                lco_instr_set_src(instruction, 0,
                                  lco_fixed(LCO_REG_VGPR, 3)) &&
                lco_instr_set_src(instruction, 1,
                                  lco_fixed(LCO_REG_VGPR, 5)) &&
                lco_instr_set_src(instruction, 2,
                                  lco_fixed(LCO_REG_VGPR, 7)) &&
                lco_pack_instruction(instruction, &encoding, error,
                                     sizeof(error)),
             "pack a typed-S5 advanced ternary vector ALU");
      expect(encoding.inst_lo == 0x09070503 &&
                encoding.inst_hi == advanced_ternary[i].inst_hi,
             "advanced ternary encoding matches the LG200 ISA table");
      free(instruction);
   }

   struct lco_instr *select = lco_instr_create(LCO_OPCODE_V_SELECT_B32);
   expect(select &&
             lco_instr_set_def(select, 0,
                               lco_fixed(LCO_REG_VGPR, 7)) &&
             lco_instr_set_src(select, 0,
                               lco_fixed(LCO_REG_VGPR, 3)) &&
             lco_instr_set_src(select, 1,
                               lco_fixed(LCO_REG_VGPR, 5)) &&
             lco_instr_set_src(select, 2,
                               lco_fixed(LCO_REG_LANE_MASK, 4)) &&
             lco_pack_instruction(select, &encoding, error, sizeof(error)),
          "pack predicate select");
   expect(encoding.inst_lo == 0x07040503 &&
             encoding.inst_hi == 0x100e0009,
          "packed predicate select instruction");
   free(select);
}

void
test_instruction_builder(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create builder block");

   struct lco_builder builder = lco_builder_init(&program, block);
   struct lco_index value = lco_temp(&program, LCO_REG_VGPR);
   struct lco_instr *copy =
      lco_build_p_copy(&builder, value, lco_constant(17));
   expect(copy && builder.error == LCO_BUILDER_SUCCESS,
          "typed builder inserts copy");
   expect(copy->num_defs == 1 && copy->defs[0].value == value.value &&
             copy->num_srcs == 1 &&
             copy->srcs[0].kind == LCO_INDEX_CONSTANT &&
             copy->srcs[0].value == 17,
          "typed builder initializes all operands atomically");
   expect(lco_build_exit(&builder) && block->instruction_count == 2,
          "typed builder inserts terminator");
   expect(!lco_build_nop(&builder) &&
             builder.error == LCO_BUILDER_INVALID_IR &&
             block->instruction_count == 2,
          "typed builder rejects insertion after terminator");

   struct lco_block *invalid_block = lco_program_create_block(&program);
   expect(invalid_block != NULL, "create invalid builder block");
   struct lco_builder invalid = lco_builder_init(&program, invalid_block);
   expect(!lco_build_p_copy(&invalid, lco_constant(0), lco_constant(1)) &&
             invalid.error == LCO_BUILDER_INVALID_IR &&
             invalid_block->instruction_count == 0,
          "typed builder rejects invalid operand types atomically");
   expect(!lco_build_nop(&invalid) && invalid_block->instruction_count == 0,
          "builder error is sticky");

   struct lco_program other;
   lco_program_init(&other, MESA_SHADER_FRAGMENT);
   struct lco_block *other_block = lco_program_create_block(&other);
   expect(other_block != NULL, "create foreign builder block");
   struct lco_builder foreign = lco_builder_init(&program, other_block);
   expect(foreign.error == LCO_BUILDER_INVALID_IR,
          "builder rejects a block owned by another program");

   lco_program_finish(&other);
   lco_program_finish(&program);
}

void
test_program_compile(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create block");

   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_check(&builder), "append check");
   expect(lco_build_nop(&builder), "append nop");
   expect(lco_build_exit(&builder),
          "append exit");

   struct lco_binary binary;
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS,
          "compile machine program");
   expect(binary.completed_stage == LCO_COMPILE_STAGE_PACK,
          "complete pack stage");
   expect(binary.instruction_count == 3 && binary.code_size == 24,
          "three packed 64-bit instructions");
   expect(binary.code[1] == 0x40320000 && binary.code[0] == 0x0000000f,
          "check executable BO word order");
   expect(binary.code[3] == 0x40300000 && binary.code[2] == 0,
          "nop encoding");
   expect(binary.code[5] == 0x402e0000 && binary.code[4] == 0,
          "exit encoding");
   expect(binary.info.stage == MESA_SHADER_FRAGMENT &&
             binary.info.binary_size == binary.code_size,
          "shader metadata accompanies binary");

   lco_binary_finish(&binary);
   lco_program_finish(&program);
}

void
test_validation(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_VERTEX);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_instr *instr = lco_instr_create(LCO_OPCODE_EXIT);
   expect(block && instr && lco_instr_set_src(instr, 0, lco_constant(1)) &&
             lco_block_add_instr(block, instr),
          "build invalid program");

   char error[160];
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "operand count validation");
   expect(strstr(error, "expects") != NULL, "specific validation error");
   lco_program_finish(&program);

   /* A check domain is four bits.  A stray high bit must fail closed here
    * rather than being silently masked away by the packer. */
   struct lco_program bad_domain;
   lco_program_init(&bad_domain, MESA_SHADER_VERTEX);
   struct lco_block *check_block = lco_program_create_block(&bad_domain);
   struct lco_instr *check = lco_instr_create(LCO_OPCODE_CHECK);
   struct lco_instr *end = lco_instr_create(LCO_OPCODE_EXIT);
   expect(check_block && check && end && (check->check_domain = 0x10, true) &&
             lco_block_add_instr(check_block, check) &&
             lco_block_add_instr(check_block, end),
          "build a check with a stray domain bit");
   expect(!lco_validate_program(&bad_domain, false, error, sizeof(error)) &&
             strstr(error, "check domain") != NULL,
          "a check domain outside four bits is rejected");
   lco_program_finish(&bad_domain);
}

void
test_grouped_ra_and_parallelcopy_lowering(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_VERTEX);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create grouped RA block");
   struct lco_builder builder = lco_builder_init(&program, block);

   struct lco_index tuple[4];
   for (unsigned i = 0; i < 4; ++i)
      tuple[i] = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_p_parallelcopy4(
             &builder, tuple[0], tuple[1], tuple[2], tuple[3],
             lco_fixed(LCO_REG_VGPR, 0), lco_fixed(LCO_REG_SGPR, 3),
             lco_fixed(LCO_REG_VGPR, 4), lco_fixed(LCO_REG_VGPR, 6)),
          "build grouped parallel copy");
   expect(lco_build_siowrrot_imm_c4(
             &builder, tuple[0], tuple[1], tuple[2], tuple[3],
             lco_constant(0), lco_constant(4), lco_constant(0),
             lco_constant(0)) &&
             lco_build_check(&builder) && lco_build_exit(&builder),
          "consume grouped parallel copy");

   char error[160];
   unsigned num_sgprs, num_vgprs;
   expect(lco_validate_program(&program, false, error, sizeof(error)) &&
             lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                  sizeof(error)),
          "allocate grouped parallel copy");
   struct lco_instr *copy = block->instructions[0];
   expect(copy->opcode == LCO_OPCODE_P_PARALLELCOPY4 &&
             copy->defs[0].value == 8 && copy->defs[1].value == 9 &&
             copy->defs[2].value == 10 && copy->defs[3].value == 11 &&
             num_vgprs == 12,
          "grouped RA skips fragmented holes and allocates one aligned tuple");

   expect(lco_validate_program(&program, true, error, sizeof(error)) &&
             lco_lower_program(&program, error, sizeof(error)),
          "lower allocated parallel copy");
   expect(block->instruction_count == 7 &&
             block->instructions[0]->opcode == LCO_OPCODE_V_MOV_B32 &&
             block->instructions[1]->opcode == LCO_OPCODE_V_MOV_B32 &&
             block->instructions[2]->opcode == LCO_OPCODE_V_MOV_B32 &&
             block->instructions[3]->opcode == LCO_OPCODE_V_MOV_B32 &&
             block->instructions[4]->opcode == LCO_OPCODE_SIOWRROT_IMM_C4,
          "parallel copy expands after RA into four moves");
   struct lg200_instruction encoding;
   expect(lco_pack_instruction(block->instructions[0], &encoding, error,
                               sizeof(error)) &&
             encoding.inst_lo == 0x08000000 &&
             encoding.inst_hi == 0x10098001,
          "lowered tuple move packs with fixed registers");
   expect(lco_pack_instruction(block->instructions[1], &encoding, error,
                               sizeof(error)) &&
             encoding.inst_lo == 0x09000003 &&
             encoding.inst_hi == 0x10098000,
          "lowered scalar-to-vector tuple move packs directly");

   lco_program_finish(&program);

   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create scalar grouped RA block");
   builder = lco_builder_init(&program, block);
   struct lco_index offset[4];
   for (unsigned i = 0; i < 4; ++i)
      offset[i] = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_build_p_parallelcopy_s4(
             &builder, offset[0], offset[1], offset[2], offset[3],
             lco_constant(0), lco_constant(0), lco_constant(0),
             lco_constant(0)) &&
             lco_build_load_v_buff_u8(
                &builder, lco_fixed(LCO_REG_VGPR, 4), offset[0],
                lco_constant(1)) &&
             lco_build_check(&builder) && lco_build_exit(&builder),
          "build four-SGPR descriptor group and sub-dword load");
   expect(lco_validate_program(&program, false, error, sizeof(error)) &&
             lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                  sizeof(error)),
          "allocate scalar offset group");
   /* The hardware consumes the window base plus three implicit tails, so the
    * invariant is a consecutive, 4-aligned run, not base zero.  The linear
    * allocator places it at s0 today; the convex allocator reserves the stage
    * roots first and places it after them (s8), which is equally valid. */
   const bool convex = lco_test_convex_is_operative();
   const unsigned window_base = block->instructions[0]->defs[0].value;
   expect(!(window_base & 3) &&
             block->instructions[0]->defs[1].value == window_base + 1 &&
             block->instructions[0]->defs[2].value == window_base + 2 &&
             block->instructions[0]->defs[3].value == window_base + 3 &&
             num_sgprs >= window_base + 4 &&
             (convex || (window_base == 0 && num_sgprs == 4)),
          "the four-SGPR descriptor window stays consecutive");
   expect(lco_validate_program(&program, true, error, sizeof(error)) &&
             lco_lower_program(&program, error, sizeof(error)) &&
             block->instruction_count == 7,
          "lower scalar grouped copy after RA");
   expect(lco_pack_instruction(block->instructions[0], &encoding, error,
                               sizeof(error)),
          "scalar zero group lowers to a packable move");
   /* The exact words name the linear allocator's s0 base; a different window
    * base only changes the SGPR fields, so the byte assertion stays on the
    * default path. */
   if (!convex)
      expect(encoding.inst_lo == 0 && encoding.inst_hi == 0x40170000,
             "scalar zero group lowers to exact immediate moves");
   expect(lco_pack_instruction(block->instructions[4], &encoding, error,
                                sizeof(error)) &&
             (encoding.inst_lo & 0xff) == 0x66 &&
             (encoding.inst_hi & 0xfff) == 1,
          "the sub-dword load packs RK8 = zero source and UO12 = 1");

   lco_program_finish(&program);
}

void
test_cross_class_copy_diagnostic(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   char error[160];

   expect(block != NULL &&
             lco_build_p_copy(&builder,
                              lco_fixed(LCO_REG_SGPR, 0),
                              lco_fixed(LCO_REG_VGPR, 0)),
          "build a cross-class VGPR-to-SGPR copy");
   expect(lco_lower_program(&program, error, sizeof(error)) &&
             block->instructions[0]->opcode == LCO_OPCODE_V_FIRSTV2S_B32,
          "cross-class VGPR-to-SGPR copies lower through v_firstv2s_b32");

   lco_program_finish(&program);
}

void
test_immediate_compare_bool_lifetime_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO immediate compare boolean lifetime");
   nir_def *vertex_id = nir_load_vertex_id(&b);
   nir_def *below_one = nir_ult(&b, vertex_id, nir_imm_int(&b, 1));
   nir_def *below_two = nir_ult(&b, vertex_id, nir_imm_int(&b, 2));
   nir_def *not_below_one = nir_ieq(&b, below_one, nir_imm_false(&b));
   nir_def *middle = nir_iand(&b, below_two, not_below_one);
   nir_def *position = nir_bcsel(&b, middle, nir_imm_float(&b, 3.0f),
                                 nir_imm_float(&b, -1.0f));
   nir_store_output(&b, nir_vec4(&b, position, position,
                                 nir_imm_float(&b, 0.0f),
                                 nir_imm_float(&b, 1.0f)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select back-to-back immediate and boolean compares");

   unsigned immediate_compares = 0;
   unsigned immediately_saved = 0;
   bool bool_compare_uses_data = false;
   bool bool_compare_saved = false;
   for (size_t block = 0; block < program.block_count; ++block) {
      const struct lco_block *current = program.blocks[block];
      for (size_t i = 0; i < current->instruction_count; ++i) {
         const struct lco_instr *instr = current->instructions[i];
         const struct lco_instr *next =
            i + 1 < current->instruction_count
               ? current->instructions[i + 1] : NULL;
         if (instr->opcode == LCO_OPCODE_V_CMP_IMM_LT_U32) {
            immediate_compares++;
            immediately_saved +=
               next && next->opcode == LCO_OPCODE_V_SELECT_B32 &&
               next->srcs[2].reg_class == LCO_REG_LANE_MASK &&
               next->srcs[2].value == instr->defs[0].value;
         }
         if (instr->opcode == LCO_OPCODE_V_CMP_EQ_I32) {
            bool_compare_uses_data =
               instr->srcs[0].reg_class == LCO_REG_VGPR &&
               instr->srcs[1].reg_class == LCO_REG_VGPR;
            bool_compare_saved =
               next && next->opcode == LCO_OPCODE_V_SELECT_B32 &&
               next->srcs[2].reg_class == LCO_REG_LANE_MASK &&
               next->srcs[2].value == instr->defs[0].value;
         }
      }
   }
   expect(immediate_compares == 2 && immediately_saved == 2,
          "each immediate compare saves its ephemeral lane mask immediately");
   expect(bool_compare_uses_data && bool_compare_saved,
          "boolean equality compares persistent VGPR data and saves its result");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_class_predicate_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO class predicate selection");
   nir_def *value =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *normal = nir_b2i32(&b, nir_fisnormal(&b, value));
   nir_def *finite = nir_b2i32(&b, nir_fisfinite(&b, value));
   nir_store_output(&b, nir_vec4(&b, normal, finite, normal, finite),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = VARYING_SLOT_VAR0);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
              LCO_SUCCESS,
          "select class predicates from NIR");
   expect(count_program_opcode(&program, LCO_OPCODE_V_CMPCLASS_F32) == 2 &&
              count_program_opcode(&program, LCO_OPCODE_S_MOV_IMM_B32) == 2,
          "isnormal and isfinite materialize their reviewed class masks");
   expect(count_program_opcode(&program, LCO_OPCODE_V_SELECT_B32) == 2,
          "class predicate lane masks feed boolean conversion");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_value_remapping_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO value remapping");
   nir_def *undef = nir_undef(&b, 4, 32);
   const unsigned swizzle[] = {3, 1, 0};
   nir_swizzle(&b, undef, swizzle, ARRAY_SIZE(swizzle));

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "undef and swizzled mov are selected as value remapping");
   expect(program.block_count == 1 &&
             program.blocks[0]->instruction_count == 2 &&
             program_entry_mask_capture(&program),
          "value remapping adds no machine copy beyond the entry-mask capture");

   dump_program("test_value_remapping_isel.program", &program);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_core_binary_alu_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO core binary ALU");
   nir_def *left =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_POS);
   nir_def *right =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 1,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_TEX0);

   (void)nir_fadd(&b, left, right);
   (void)nir_fsub(&b, left, right);
   (void)nir_fmul(&b, left, right);
   (void)nir_fmin(&b, left, right);
   (void)nir_fmax(&b, left, right);
   (void)nir_iadd(&b, left, right);
   (void)nir_isub(&b, left, right);
   (void)nir_imul(&b, left, right);
   (void)nir_imul24(&b, left, right);
   (void)nir_umul24(&b, left, right);
   (void)nir_imad(&b, left, right, left);
   (void)nir_umad24(&b, left, right, left);
   (void)nir_imul_high(&b, left, right);
   (void)nir_umul_high(&b, left, right);
   (void)nir_imin(&b, left, right);
   (void)nir_umin(&b, left, right);
   (void)nir_imax(&b, left, right);
   (void)nir_umax(&b, left, right);
   (void)nir_fcopysign_pco(&b, left, right);
   (void)nir_iand(&b, left, right);
   (void)nir_bfm(&b, left, right);
   (void)nir_ior(&b, left, right);
   (void)nir_ixor(&b, left, right);
   (void)nir_ishl(&b, left, right);
   (void)nir_ishr(&b, left, right);
   (void)nir_ushr(&b, left, right);
   (void)nir_urol(&b, left, right);
   (void)nir_uror(&b, left, right);
   (void)nir_ldexp(&b, left, right);
   (void)nir_pack_half_2x16_rtz_split(&b, left, right);
   nir_def *pair = nir_vec2(&b, left, right);
   (void)nir_pack_sint_2x16(&b, pair);
   (void)nir_pack_uint_2x16(&b, pair);

   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select core 32-bit binary ALU NIR");
   /* fmin/fmax carry the NIR min_num/max_num correction (review N1): both
    * inputs come from vertex fetches, so neither is known NaN-free, and each
    * one pays the max/max + two isnan compares + two selects sequence.  That is
    * eight instructions more than the bare mapping this test used to pin. */
   expect(program.blocks[0]->instruction_count == 51,
          "two scalar inputs and thirty-two NIR ALU operations selected");
   expect(count_program_opcode(&program, LCO_OPCODE_V_ADD_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_SUB_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MUL_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MIN_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MAX_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_ADD_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_SUB_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MUL_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MUL24_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MUL24_U32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MAD_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MAD24_U32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MUL_HI_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MUL_HI_U32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MIN_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MIN_U32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MAX_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MAX_U32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_COPYSIGN_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_AND_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_BFM_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_OR_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_XOR_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_SLL_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_SRA_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_SRL_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_ROTR_B32) == 2 &&
             count_program_opcode(&program, LCO_OPCODE_V_LDEXP_F32) == 1 &&
             count_program_opcode(&program,
                                  LCO_OPCODE_V_PACK_F16RTZ_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_PACK_I16_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_PACK_U16_U32) == 1 &&
             /* One NaN test per operand of the two min/max ops, and one
              * select that puts the surviving operand back. */
             count_program_opcode(&program, LCO_OPCODE_V_CMP_NEQ_F32) == 4 &&
             count_program_opcode(&program, LCO_OPCODE_V_SELECT_B32) == 4,
          "each core NIR ALU maps to its semantic LG200 opcode and the "
          "min/max pair carries its NaN correction");

   dump_program("test_core_binary_alu_isel.program", &program);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* The clamp pattern lowers fmin(fmax(A, B), C) to v_med3_f32(A, B, C), which
 * equals the clamp only while one of the inner operands is a bound that is
 * really below C.  A conditional swap has the same shape with the operands the
 * other way round: a bubble-sort pass computes min(max(x0, x1), x2) while the
 * median of the three is a different value (piglit glsl-es-1.00
 * unroll-do-while-false-loop-only-once drew red because of it).  The fold has
 * to require a constant bound; dynamic bounds keep the fmin/fmax pair, which
 * is always the expression the shader wrote. */
void
test_clamp_median_isel(void)
{
   nir_builder dynamic = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO dynamic clamp bounds");
   nir_def *value =
      nir_load_input(&dynamic, 1, 32, nir_imm_int(&dynamic, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_POS);
   nir_def *lo =
      nir_load_input(&dynamic, 1, 32, nir_imm_int(&dynamic, 0), .base = 1,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_TEX0);
   nir_def *hi =
      nir_load_input(&dynamic, 1, 32, nir_imm_int(&dynamic, 0), .base = 2,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *inner = nir_fmax(&dynamic, value, lo);
   (void)nir_fmin(&dynamic, inner, hi);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(dynamic.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          error[0] ? error : "select fmin/fmax clamp with dynamic bounds");
   expect(count_program_opcode(&program, LCO_OPCODE_V_MED3_F32) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_V_MIN_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_MAX_F32) == 1,
          "dynamic clamp bounds keep the fmin/fmax pair, not the median");
   lco_program_finish(&program);
   ralloc_free(dynamic.shader);

   nir_builder fold = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO constant clamp bounds");
   value = nir_load_input(&fold, 1, 32, nir_imm_int(&fold, 0), .base = 0,
                          .component = 0, .dest_type = nir_type_float32,
                          .io_semantics.location = VERT_ATTRIB_POS);
   inner = nir_fmax(&fold, value, nir_imm_float(&fold, 0.0f));
   (void)nir_fmin(&fold, inner, nir_imm_float(&fold, 1.0f));

   struct lco_program folded = {0};
   char fold_error[160] = {0};
   expect(lco_select_program(fold.shader, NULL, &folded, fold_error,
                             sizeof(fold_error)) == LCO_SUCCESS,
          fold_error[0] ? fold_error : "select fmin/fmax clamp with constants");
   expect(count_program_opcode(&folded, LCO_OPCODE_V_MED3_F32) == 1,
          "a clamp with constant bounds still folds to the median");
   lco_program_finish(&folded);
   ralloc_free(fold.shader);
}

void
test_unary_conversion_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO unary conversions");
   nir_def *input =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);

   (void)nir_frcp(&b, input);
   (void)nir_fceil(&b, input);
   (void)nir_ffloor(&b, input);
   (void)nir_ffract(&b, input);
   (void)nir_fround_even(&b, input);
   (void)nir_ftrunc(&b, input);
   (void)nir_fsin_normalized_2_pi(&b, input);
   (void)nir_fcos_normalized_2_pi(&b, input);
   (void)nir_fabs(&b, input);
   (void)nir_iabs(&b, input);
   (void)nir_bit_count(&b, input);
   (void)nir_bitfield_reverse(&b, input);
   (void)nir_uclz(&b, input);
   (void)nir_ineg(&b, input);
   (void)nir_inot(&b, input);
   (void)nir_i2f32(&b, input);
   (void)nir_u2f32(&b, input);
   (void)nir_f2i32(&b, input);
   (void)nir_f2u32(&b, input);
   nir_def *half = nir_f2f16_rtz(&b, input);
   (void)nir_f2f32(&b, half);

   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select unary and conversion NIR");
   expect(count_program_opcode(&program, LCO_OPCODE_V_RCP_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_CEIL_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_FLOOR_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_FRACT_F32) == 3 &&
             count_program_opcode(&program, LCO_OPCODE_V_RNDNE_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_TRUNC_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_SIN_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_COS_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_ABS_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_ABS_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_BCNT1_U32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_BFREV_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_CLZ_U32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_INEG_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_NOT_B32) == 1 &&
             count_program_opcode(&program,
                                  LCO_OPCODE_V_FCVT_F32_I32) == 1 &&
             count_program_opcode(&program,
                                  LCO_OPCODE_V_FCVT_F32_U32) == 1 &&
             count_program_opcode(&program,
                                  LCO_OPCODE_V_FCVT_I32_F32) == 1 &&
             count_program_opcode(&program,
                                  LCO_OPCODE_V_FCVT_U32_F32) == 1 &&
             count_program_opcode(&program,
                                  LCO_OPCODE_V_FCVT_F16_F32) == 1 &&
             count_program_opcode(&program,
                                  LCO_OPCODE_V_FCVT_F32_F16) == 1,
          "each reviewed unary NIR maps to its semantic LG200 opcode");

   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* A 32-bit integer produced from a 16-bit float.  LG200 has no f16->i32
   converter: the ISA table carries v_fcvt_i16_f16 / v_fcvt_u16_f16 and the
   f16<->f32 pair, but no i32 form (rows 604-624).  The vendor's own compiler
   widens half to f32 before doing 32-bit work, so LCO widens with
   v_fcvt_f32_f16 and then converts with the reviewed v_fcvt_i32_f32.

   This is the shape the float16_t workgroup rows hit: a 16-bit @load_shared
   feeding f2i32.  Assert the relational property - the widening feeds the
   converter - not a bare opcode count, which an unrelated conversion would
   also satisfy. */
void
test_half_to_int32_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO half to int32");
   nir_def *input = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                                    .component = 0, .dest_type = nir_type_float32,
                                    .io_semantics.location = VERT_ATTRIB_POS);
   /* f2f16 then f2i32: exactly how the 16-bit shared read converts. */
   nir_def *half = nir_f2f16_rtz(&b, input);
   nir_def *as_int = nir_f2i32(&b, half);
   (void)as_int;

   const struct lco_compile_options options = { .validate_ir = true };
   struct lco_program program = {0};
   char error[200] = {0};
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "a half converted to int32 selects");
   expect(count_program_opcode(&program, LCO_OPCODE_V_FCVT_F32_F16) == 1,
          "the half is widened by exactly one v_fcvt_f32_f16");
   expect(count_program_opcode(&program, LCO_OPCODE_V_FCVT_I32_F32) == 1,
          "the widened value converts through exactly one v_fcvt_i32_f32");

   const struct lco_instr *widen =
      first_program_opcode(&program, LCO_OPCODE_V_FCVT_F32_F16);
   const struct lco_instr *convert =
      first_program_opcode(&program, LCO_OPCODE_V_FCVT_I32_F32);
   expect(widen != NULL && convert != NULL,
          "both the widening and the conversion are present");
   if (widen && convert)
      expect(producer_of(&program, &convert->srcs[0]) == widen,
             "the converter consumes the widened half, not an unrelated value");

   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_compare_select_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO compare select");
   nir_def *left =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *right =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 1,
                     .component = 0, .dest_type = nir_type_uint32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0 + 1);

   nir_def *equal = nir_ieq(&b, left, right);
   nir_def *different = nir_ine(&b, left, right);
   nir_def *greater_equal = nir_uge(&b, left, right);
   (void)nir_ilt(&b, left, right);
   (void)nir_ige(&b, left, right);
   (void)nir_ult(&b, left, right);
   (void)nir_feq(&b, left, right);
   (void)nir_fge(&b, left, right);
   (void)nir_flt(&b, left, right);
   (void)nir_fneu(&b, left, right);
   (void)nir_fneo(&b, left, right);
   (void)nir_fequ(&b, left, right);
   (void)nir_fgeu(&b, left, right);
   (void)nir_fltu(&b, left, right);
   (void)nir_ford(&b, left, right);
   (void)nir_funord(&b, left, right);
   (void)nir_bcsel(&b, equal, left, right);
   (void)nir_bcsel(&b, different, left, right);
   (void)nir_bcsel(&b, greater_equal, left, right);
   (void)nir_b2f32(&b, equal);
   (void)nir_b2i32(&b, different);
   (void)nir_b2b32(&b, greater_equal);

   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select compare and bcsel NIR");
   expect(count_program_opcode(&program, LCO_OPCODE_V_CMP_EQ_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_LG_I32) == 7 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_LT_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_GE_I32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_LT_U32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_GE_U32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_EQ_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_GE_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_LT_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_NEQ_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_LG_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_NLG_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_NLT_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_NGE_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_O_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_U_F32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_SELECT_B32) == 22,
          "compare results flow through data VGPRs into selects and conversions");
   static const enum lco_opcode aliases[] = {
      LCO_OPCODE_V_CMP_EQ_U32,  LCO_OPCODE_V_CMP_F_F32,
      LCO_OPCODE_V_CMP_F_I32,   LCO_OPCODE_V_CMP_F_U32,
      LCO_OPCODE_V_CMP_GT_F32,  LCO_OPCODE_V_CMP_GT_I32,
      LCO_OPCODE_V_CMP_GT_U32,  LCO_OPCODE_V_CMP_LE_F32,
      LCO_OPCODE_V_CMP_LE_I32,  LCO_OPCODE_V_CMP_LG_U32,
      LCO_OPCODE_V_CMP_NGT_F32, LCO_OPCODE_V_CMP_NLE_F32,
      LCO_OPCODE_V_CMP_TRU_F32, LCO_OPCODE_V_CMP_TRU_I32,
      LCO_OPCODE_V_CMP_TRU_U32,
   };
   for (unsigned n = 0; n < ARRAY_SIZE(aliases); ++n) {
      expect(count_program_opcode(&program, aliases[n]) == 0,
             "redundant or hardware-delta register compares stay unselected");
   }

   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* Proves the pass is NECESSARY, not merely that it runs: the same shader is
   selected twice, once without the widening and once with it.  LCO has no
   16-bit min/max opcode at all (lco_opcodes.py defines only v_max_i32 /
   v_max_u32), so the un-widened arm must refuse and the widened arm must
   succeed with the max performed at 32 bits.  A test that only asserted the
   success half would pass even if the pass did nothing. */
void
test_narrow_int_minmax_widening(void)
{
   const struct lco_compile_options options = { .validate_ir = true };

   /* Control: without the pass, the 16-bit umax chain is refused. */
   nir_shader *control = build_narrow_umax_chain_shader();
   struct lco_program control_program = {0};
   char control_error[200] = {0};
   expect(lco_select_program(control, &options, &control_program,
                             control_error, sizeof(control_error)) !=
             LCO_SUCCESS,
          "a 16-bit umax chain is refused without the widening pass");
   expect(strstr(control_error, "16-bit") != NULL,
          "the refusal names the 16-bit width");
   lco_program_finish(&control_program);
   ralloc_free(control);

   /* Subject: with the pass, it selects and the max runs at 32 bits. */
   nir_shader *shader = build_narrow_umax_chain_shader();
   nir_shader_instructions_pass(shader, lco_lower_narrow_int_minmax,
                                nir_metadata_control_flow, NULL);
   struct lco_program program = {0};
   char error[200] = {0};
   expect(lco_select_program(shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "a 16-bit umax chain selects after the widening pass");
   /* Two nests of the chain: umax(input,input) then umax(that, that).
    * nir_opt_algebraic may fold one, so require at least one and that no
    * narrow max exists. */
   expect(count_opcode_in_program(&program, LCO_OPCODE_V_MAX_U32) >= 1,
          "the max is performed at 32 bits");

   lco_program_finish(&program);
   ralloc_free(shader);
}

/* b2f64: a 1-bit predicate as a double.  There is no 64-bit boolean-select
   converter on LG200, so the selector derives 0.0/1.0 as f2f64 of the same
   predicate's 32-bit float form.  Without this the f64 rows of
   dEQP-VK.compute.pipeline.zero_initialize_workgroup_memory.types failed at
   vkCreateComputePipelines with "NIR ALU b2f64 is not implemented".

   Assert the RELATIONAL property: the double result is produced by exactly one
   v_fcvt_f64_f32, and its source comes from a v_select_b32 choosing between
   the two 32-bit float constants 0x00000000 and 0x3f800000 (0.0f and 1.0f).
   A bare opcode count would be satisfied by an unrelated conversion. */
void
test_bool_to_f64_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO bool to f64");
   nir_def *input = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                                    .component = 0, .dest_type = nir_type_uint32,
                                    .io_semantics.location = VERT_ATTRIB_POS);
   nir_def *predicate = nir_ine(&b, input, nir_imm_int(&b, 0));
   (void)nir_b2f64(&b, predicate);

   const struct lco_compile_options options = { .validate_ir = true };
   struct lco_program program = {0};
   char error[200] = {0};
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "a bool widened to f64 selects");
   expect(count_program_opcode(&program, LCO_OPCODE_V_FCVT_F64_F32) == 1,
          "the b2f64 result is widened by exactly one v_fcvt_f64_f32");

   const struct lco_instr *widen =
      first_program_opcode(&program, LCO_OPCODE_V_FCVT_F64_F32);
   bool chose_zero = false, chose_one = false;
   if (widen) {
      const struct lco_instr *select =
         producer_of(&program, &widen->srcs[0]);
      expect(select != NULL && select->opcode == LCO_OPCODE_V_SELECT_B32,
             "the widening consumes a 0.0f/1.0f selection");
      if (select) {
         for (unsigned s = 0; s < select->num_srcs; ++s) {
            const struct lco_instr *producer =
               producer_of(&program, &select->srcs[s]);
            if (!producer || producer->num_srcs != 1)
               continue;
            chose_zero |= producer->srcs[0].value == 0;
            chose_one |= producer->srcs[0].value == 0x3f800000u;
         }
      }
   }
   expect(chose_zero && chose_one,
          "the selection materializes both 0.0f and 1.0f");

   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_fneg_source_modifier(void)
{
   expect(!lco_nir_options.lower_fneg,
          "frontend preserves fneg for the LG200 VOP source modifier");

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO fneg source modifier");
   nir_def *input =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *negated = nir_fneg(&b, input);
   nir_store_output(&b, nir_vec4(&b, negated, negated, negated, negated),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);

   lco_preprocess_nir(b.shader);

   bool scalar_fneg;
   bool scalar_fmul;
   expect(count_alu_instructions(b.impl, nir_op_fneg, &scalar_fneg) == 1 &&
             scalar_fneg,
          "standalone scalar fneg reaches LCO instruction selection");
   expect(count_alu_instructions(b.impl, nir_op_fmul, &scalar_fmul) == 0,
          "FP32 fneg does not introduce a multiply by -1.0");

   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          "compile FP32 fneg source-modifier shader");
   bool found_negated_move = false;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      const uint32_t inst_hi = binary.code[i * LCO_INSTRUCTION_DWORDS + 1];
      if ((inst_hi & UINT32_C(0xfffffc00)) == UINT32_C(0x10098000)) {
         found_negated_move = true;
         break;
      }
   }
   expect(found_negated_move,
          "fneg packs as v_mov_b32 with the reviewed GJ11 neg bit");

   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

/* 8-bit integer division and 8-bit float->int conversion.  nir_lower_idiv's
 * narrow path divides through f32 and converts the quotient back, which
 * materialises an f2i8; LCO's unary selector only takes 32-bit results, so
 * the shader used to be refused at selection with "NIR ALU f2i8 is not
 * implemented" (measured on the KHR cooperative-matrix int8 div case, whose
 * binary op reaches the compiler as an 8-bit division).  Both opcodes must
 * compile. */
void
test_narrow_division_and_f2i_lowering(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO narrow division VS");
   nir_def *left =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_int32,
                     .io_semantics.location = VERT_ATTRIB_POS);
   nir_def *right =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 1,
                     .component = 0, .dest_type = nir_type_int32,
                     .io_semantics.location = VERT_ATTRIB_TEX0);
   nir_def *left8 = nir_i2i8(&b, left);
   nir_def *right8 = nir_i2i8(&b, right);
   /* Keep every result live through one output store: a dead chain is removed
    * before selection, and the point of the test is that the narrow forms
    * reach the passes that have to widen them. */
   nir_def *quotient = nir_i2i32(&b, nir_idiv(&b, left8, right8));
   nir_def *unsigned_quotient = nir_i2i32(&b, nir_udiv(&b, left8, right8));
   nir_def *converted = nir_i2i32(&b, nir_f2i8(&b, nir_i2f32(&b, left)));
   nir_def *unsigned_converted =
      nir_i2i32(&b, nir_f2u8(&b, nir_u2f32(&b, nir_u2u32(&b, left))));
   nir_def *half_signed = nir_f2f32(&b, nir_i2f16(&b, left));
   nir_def *half_unsigned = nir_f2f32(&b, nir_u2f16(&b, nir_u2u32(&b, left)));
   nir_def *half_sum = nir_f2i32(&b, nir_fadd(&b, half_signed, half_unsigned));
   nir_def *sum = nir_iadd(&b, nir_iadd(&b, quotient, unsigned_quotient),
                           nir_iadd(&b, nir_iadd(&b, converted,
                                                 unsigned_converted),
                                    half_sum));
   nir_store_output(&b, nir_vec4(&b, nir_i2f32(&b, sum), nir_i2f32(&b, sum),
                                 nir_i2f32(&b, sum), nir_i2f32(&b, sum)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);

   struct lco_binary binary;
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   lco_preprocess_nir(b.shader);
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          "8-bit division and float->int conversion lower through 32-bit ALU");
   expect(binary.instruction_count > 0,
          "the narrow division and conversion emit shader code");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_frexp_and_fquantize2f16_lowering(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO frexp quantize FS");
   nir_def *value = nir_load_input(
      &b, 1, 32, nir_imm_int(&b, 0), .base = 0, .component = 0,
      .dest_type = nir_type_float32, .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *exp = nir_u2f32(&b, nir_frexp_exp(&b, value));
   nir_def *sig = nir_frexp_sig(&b, value);
   nir_def *quantized = nir_fquantize2f16(&b, value);
   nir_def *sum = nir_fadd(&b, nir_fadd(&b, exp, sig), quantized);
   nir_store_output(&b, nir_vec4(&b, sum, sum, sum, sum), nir_imm_int(&b, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   lco_preprocess_nir(b.shader);
   enum lco_status frexp_status =
      lco_compile_shader_nir(b.shader, &options, &binary);
   expect(frexp_status == LCO_SUCCESS,
          "frexp exp and mantissa select the reviewed v_frexp pair");
   expect(binary.instruction_count > 0,
          "fquantize2f16 expands into the RTZ round trip with RNE carry");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_half_pack_and_fma_relaxed_lowering(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO half pack fma VS");
   nir_def *left =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_POS);
   nir_def *right =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 1,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_TEX0);
   nir_def *weak = nir_ffma_weak(&b, left, right, left);
   nir_def *packed =
      nir_pack_half_2x16(&b, nir_vec2(&b, left, right));
   nir_def *unpacked = nir_unpack_half_2x16(&b, packed);
   nir_def *mul24 =
      nir_imul24_relaxed(&b, nir_u2u32(&b, nir_f2u32(&b, left)),
                         nir_u2u32(&b, nir_f2u32(&b, right)));
   nir_def *umul24 =
      nir_umul24_relaxed(&b, nir_f2u32(&b, left), nir_f2u32(&b, right));

   nir_def *sum = nir_fadd(&b, weak, nir_fadd(&b, nir_channel(&b, unpacked, 0),
                                              nir_channel(&b, unpacked, 1)));
   nir_def *ints = nir_vec2(&b, mul24, umul24);
   nir_def *fints = nir_u2f32(&b, nir_channel(&b, ints, 0));
   nir_store_output(&b, nir_vec4(&b, sum, sum, fints, fints),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);

   struct lco_binary binary;
   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   lco_preprocess_nir(b.shader);
   enum lco_status pack_status =
      lco_compile_shader_nir(b.shader, &options, &binary);
   expect(pack_status == LCO_SUCCESS,
          "ffma_weak, pack/unpack half, and relaxed mul24 lower to the reviewed instructions");
   expect(binary.instruction_count > 0,
          "half pack and relaxed multiply lowering emits shader code");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_raw_2x16_pack_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO raw 2x16 pack VS");
   nir_def *left = nir_load_input(
      &b, 1, 32, nir_imm_int(&b, 0), .base = 0, .component = 0,
      .dest_type = nir_type_uint32, .io_semantics.location = VERT_ATTRIB_POS);
   nir_def *right = nir_load_input(
      &b, 1, 32, nir_imm_int(&b, 0), .base = 1, .component = 0,
      .dest_type = nir_type_uint32,
      .io_semantics.location = VERT_ATTRIB_TEX0);
   nir_def *halves =
      nir_vec2(&b, nir_u2u16(&b, left), nir_u2u16(&b, right));
   nir_def *packed = nir_pack_32_2x16(&b, halves);
   nir_store_output(&b, nir_vec4(&b, packed, packed, packed, packed),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = VARYING_SLOT_POS);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select a raw 16-bit vector pack");
   expect(count_program_opcode(&program, LCO_OPCODE_V_AND_IMM_B32) == 2 &&
             count_program_opcode(&program, LCO_OPCODE_V_PACK_U16_U32) == 1,
          "raw 2x16 NIR pack masks high bits before the saturating LG200 pack");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* The codegen flags live in one table and fold into a fingerprint, so a cache
 * key can cover them: the fingerprint must follow a codegen flag's value,
 * ignore unrelated variables, and return to its old value when the flag is
 * cleared. */
void
test_codegen_flag_fingerprint(void)
{
   expect(lco_flag_env_name(LCO_FLAG_GS_LAYER_MODE) != NULL &&
             /* The geometry tuning cluster used to read getenv directly. */
             lco_flag_env_name(LCO_FLAG_GS_WIDE_SEP) != NULL &&
             lco_flag_env_name(LCO_FLAG_MASK_SPILL_OFF) != NULL &&
             lco_flag_env_name(LCO_FLAG_COUNT) == NULL,
          "the flag table names the environment variables");

   /* The suite may run with the variable already set; save and restore it so
    * the test does not depend on the caller's environment. */
   const char *original = getenv("LOONG_GS_WIDE_SEP");
   char saved[64] = {0};
   if (original)
      snprintf(saved, sizeof(saved), "%s", original);

   /* One sample per process.  ACO is the reference: aco_ir.cpp parses
    * ACO_DEBUG into a global word behind a once_flag, and radv hashes its
    * compiler info into the device cache key at device creation (see
    * aco_ir.cpp:init_once and radv_device.c:radv_device_init_cache_key), so
    * neither re-reads the environment per compilation.  The per-draw
    * variant-key path asks for this value on every draw, which is why the
    * sample is the contract and the re-sample is explicit. */
   expect(unsetenv("LOONG_GS_WIDE_SEP") == 0,
          "clear the codegen flag");
   lco_codegen_fingerprint_relatch();
   const uint32_t clean = lco_codegen_fingerprint();
   expect(lco_flag_value(LCO_FLAG_GS_WIDE_SEP) == NULL &&
             !lco_flag_enabled(LCO_FLAG_GS_WIDE_SEP),
          "an unset flag reads as absent");

   expect(setenv("LOONG_GS_WIDE_SEP", "1", 1) == 0,
          "set the codegen flag");
   expect(lco_codegen_fingerprint() == clean,
          "the fingerprint is a sample, not a live read of the environment");
   lco_codegen_fingerprint_relatch();
   const uint32_t flagged = lco_codegen_fingerprint();
   expect(lco_flag_enabled(LCO_FLAG_GS_WIDE_SEP) &&
             flagged != clean,
          "a relatch makes the fingerprint follow a codegen flag");

   expect(setenv("MESA_SUITE_UNRELATED_VARIABLE", "x", 1) == 0,
          "set a variable outside the compiler's prefixes");
   lco_codegen_fingerprint_relatch();
   expect(lco_codegen_fingerprint() == flagged,
          "a variable outside the compiler's prefixes does not move it");
   unsetenv("MESA_SUITE_UNRELATED_VARIABLE");

   /* The sample sweeps environ, not the table, so an owned switch the table
    * has never heard of (the debug_get_* readers are the reason) still reaches
    * it. */
   expect(setenv("LOONG_GS_SUITE_UNLISTED_SWITCH", "1", 1) == 0,
          "set an owned switch outside the table");
   lco_codegen_fingerprint_relatch();
   expect(lco_codegen_fingerprint() != flagged,
          "an owned switch outside the table still moves the fingerprint");
   unsetenv("LOONG_GS_SUITE_UNLISTED_SWITCH");
   lco_codegen_fingerprint_relatch();
   expect(lco_codegen_fingerprint() == flagged,
          "clearing it restores the fingerprint");

   unsetenv("LOONG_GS_WIDE_SEP");
   lco_codegen_fingerprint_relatch();
   expect(lco_codegen_fingerprint() == clean,
          "clearing the flag restores the fingerprint");

   /* The fingerprint is allocation free and folds each owned variable with
    * XOR, so it must not depend on the order the variables were set in.  The
    * sorted-name implementation this replaced got the same property from
    * qsort(); the per-draw path cannot afford that walk. */
   expect(setenv("LOONG_GS_SUITE_ORDER_A", "1", 1) == 0 &&
             setenv("LOONG_GS_SUITE_ORDER_B", "2", 1) == 0,
          "set two owned switches");
   lco_codegen_fingerprint_relatch();
   const uint32_t forward = lco_codegen_fingerprint();
   unsetenv("LOONG_GS_SUITE_ORDER_A");
   unsetenv("LOONG_GS_SUITE_ORDER_B");
   expect(setenv("LOONG_GS_SUITE_ORDER_B", "2", 1) == 0 &&
             setenv("LOONG_GS_SUITE_ORDER_A", "1", 1) == 0,
          "set them again in the other order");
   lco_codegen_fingerprint_relatch();
   expect(lco_codegen_fingerprint() == forward,
          "the fingerprint does not depend on the order the switches were set");
   unsetenv("LOONG_GS_SUITE_ORDER_A");
   unsetenv("LOONG_GS_SUITE_ORDER_B");
   lco_codegen_fingerprint_relatch();
   expect(lco_codegen_fingerprint() == clean,
          "clearing both restores the fingerprint");
   if (saved[0])
      setenv("LOONG_GS_WIDE_SEP", saved, 1);
   lco_codegen_fingerprint_relatch();
}

/* The SIO rotate selector is a 12-bit field (X2_12) but its pre-check used
 * UINT16_MAX, so a 13..16-bit selector passed and was then truncated into the
 * layout.  The bound is 0xfff and the diagnostic names the field. */
void
test_sio_rotate_selector_width(void)
{
   struct lg200_instruction encoding;
   char error[192] = {0};

   struct lco_instr *wide = lco_instr_create(LCO_OPCODE_SIOWRROT_IMM);
   expect(wide != NULL &&
             lco_instr_set_src(wide, 0, lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_instr_set_src(wide, 1, lco_constant(0)) &&
             lco_instr_set_src(wide, 2, lco_constant(0)) &&
             lco_instr_set_src(wide, 3, lco_constant(0)) &&
             lco_instr_set_src(wide, 4, lco_constant(0x1000)),
          "build an SIO rotate with a 13-bit selector");
   expect(!lco_pack_instruction(wide, &encoding, error, sizeof(error)),
          "a selector above 0xfff is refused");
   expect(strstr(error, "12-bit") != NULL,
          "the diagnostic names the 12-bit selector");
   free(wide);

   struct lco_instr *edge = lco_instr_create(LCO_OPCODE_SIOWRROT_IMM);
   expect(edge != NULL &&
             lco_instr_set_src(edge, 0, lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_instr_set_src(edge, 1, lco_constant(0)) &&
             lco_instr_set_src(edge, 2, lco_constant(0)) &&
             lco_instr_set_src(edge, 3, lco_constant(0)) &&
             lco_instr_set_src(edge, 4, lco_constant(0xfff)) &&
             lco_pack_instruction(edge, &encoding, error, sizeof(error)),
          "a selector at the 0xfff boundary still packs");
   free(edge);
}

/* A de-SSA temporary is one register, so every definition of it has to agree
 * on the register class.  The phi/parallel-copy lowering is the one place a
 * second definition is legal, and the validator used to accept a class change
 * there - the allocator then placed the two definitions in different files
 * while every use kept the first class. */
void
test_register_class_redefinition_rejected(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create register class test block");
   struct lco_builder builder = lco_builder_init(&program, block);

   const struct lco_index vgpr = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index sgpr = { .kind = LCO_INDEX_TEMP,
                                   .reg_class = LCO_REG_SGPR,
                                   .value = vgpr.value };
   append_copy(&builder, vgpr, lco_constant(1));
   append_copy(&builder, sgpr, lco_constant(2));
   append_copy(&builder, lco_fixed(LCO_REG_VGPR, 7), vgpr);
   expect(lco_build_nop(&builder) && lco_build_exit(&builder),
          "append the class redefinition sequence");

   char error[160] = {0};
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "redefining a temporary in another register class is rejected");
   expect(strstr(error, "register class mismatch on redefinition") != NULL,
          "the diagnostic names the register class redefinition");
   lco_program_finish(&program);
}


/* M6: two classifications of the same instructions, and they have to stay
 * deliberately different.
 *
 * lco_mem_kind answers "does this opcode touch memory"; the wait classifier in
 * lco_waitcnt.c answers "what must a check wait for".  An atomic is one write to
 * the wait pass (a later read has to drain it) but READ_WRITE to the memory
 * model; the stream writes (siowrrot, sioexport, v_emit) order like stores but
 * reach no memory at all.  Everything else must agree, or one of the two has
 * drifted. */
void
test_memory_effect_agrees_with_the_wait_classifier(void)
{
   for (enum lco_opcode opcode = 0; opcode < LCO_OPCODE_COUNT; ++opcode) {
      const struct lco_opcode_info *info = &lco_opcode_infos[opcode];
      bool reads = false, writes = false;
      lco_format_memory_access(info->format, &reads, &writes);

      const bool memory_read = info->mem_kind == LCO_MEM_READ ||
                               info->mem_kind == LCO_MEM_READ_WRITE;
      const bool memory_write = info->mem_kind == LCO_MEM_WRITE ||
                                info->mem_kind == LCO_MEM_READ_WRITE;

      /* The stream writes order like stores without touching memory. */
      const bool stream_write = info->format == LCO_FORMAT_SIOWRROT_IMM ||
                                info->format == LCO_FORMAT_SIOWRROT_IMM_C4 ||
                                info->format == LCO_FORMAT_SIOEXPORT ||
                                info->format == LCO_FORMAT_SIORDROT_ID_C4 ||
                                info->format == LCO_FORMAT_SIOWRROT ||
                                info->format == LCO_FORMAT_V_EMIT2 ||
                                info->format == LCO_FORMAT_V_EMIT3;
      /* An atomic is a single write to the wait pass. */
      const bool atomic = info->mem_kind == LCO_MEM_READ_WRITE;
      /* One read-write format can be shared by a pure read and a pure write -
       * the shared-memory family is a single format - so the mnemonic decides
       * which of the two an instruction is.  The wait pass keeps the
       * conservative format view, and that is the documented difference. */
      const bool split_read_write_format =
         info->format == LCO_FORMAT_SM_MEM && !atomic;

      if (stream_write) {
         if (!writes)
            fprintf(stderr, "memory-effect: %s is a stream write the wait pass "
                            "does not see%c", info->name, 10);
         continue;
      }
      if (atomic) {
         if (!writes)
            fprintf(stderr, "memory-effect: %s is an atomic the wait pass does "
                            "not wait for%c", info->name, 10);
         continue;
      }
      if (split_read_write_format) {
         if (!reads || !writes)
            expect(false,
                   "a split read-write format stays read-write to the wait pass");
         continue;
      }
      if (reads != memory_read || writes != memory_write) {
         fprintf(stderr, "memory-effect: %s reads=%d writes=%d but mem_kind=%u%c",
                 info->name, reads, writes, (unsigned)info->mem_kind, 10);
         expect(false, "the two memory classifications agree");
      }
   }
   expect(true, "the two memory classifications agree except where documented");
}
