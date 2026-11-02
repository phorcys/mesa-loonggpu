/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* The per-instruction execution-mask selector (PJ2) has exactly one encoding
 * path.
 *
 * PJ2 is not at a fixed bit position.  It follows the layout: vop puts it at
 * HI[13:12], while vop-imm, smem, flat, tex and the shared-memory atomics put
 * it at HI[17:16] and the sio forms at HI[21:20] (LG200 format table).  A
 * second hand-written offset per packer would therefore be wrong for some
 * family, so lco_pack_instruction() inserts the field through the opcode's own
 * LG200 description; these tests pin the resulting words for one instruction of
 * each layout family, including the expected encoding for smem
 * (load.sm.b32 p2, v17, v16 -> 0x11100000 0x20920000).
 *
 * The two refusals matter as much as the encoding: a selector wider than two
 * bits cannot be encoded, and a format without the field (the scalar SOP forms,
 * which are wave-wide and cannot be gated) must fail the pack instead of
 * silently running under p0 and writing lanes the mask excluded. */

#include "lco_ir.h"
#include "lco_pack.h"

#include "lg200_isa.h"

#include "lco_test_util.h"

#include <stdio.h>
#include <string.h>

static struct lco_index
fixed(enum lco_reg_class reg_class, uint32_t value)
{
   return (struct lco_index){ .kind = LCO_INDEX_FIXED,
                              .reg_class = reg_class,
                              .value = value };
}

static struct lco_index
immediate(uint32_t value)
{
   return (struct lco_index){ .kind = LCO_INDEX_CONSTANT, .value = value };
}

/* Pack one instruction of a layout with the given selector and return whether
 * the pack succeeded.  The instruction is otherwise identical between calls, so
 * the difference between two encodings is exactly the selector. */
static bool
pack_with_pj2(enum lco_opcode opcode, const struct lco_index *defs,
              unsigned ndefs, const struct lco_index *srcs, unsigned nsrcs,
              unsigned pj2, struct lg200_instruction *encoding, char *error,
              size_t error_size)
{
   struct lco_instr instr = {
      .opcode = opcode,
      .num_defs = ndefs,
      .num_srcs = nsrcs,
      .pj2 = pj2,
   };
   for (unsigned d = 0; d < ndefs; ++d)
      instr.defs[d] = defs[d];
   for (unsigned s = 0; s < nsrcs; ++s)
      instr.srcs[s] = srcs[s];
   return lco_pack_instruction(&instr, encoding, error, error_size);
}

/* The common assertion set: the base encoding is pinned, selector 2 and 3 land
 * only in the layout's PJ2 bits, and the field reads back. */
static void
expect_pj2_layout(const char *layout, enum lco_opcode opcode,
                  const struct lco_index *defs, unsigned ndefs,
                  const struct lco_index *srcs, unsigned nsrcs,
                  uint32_t expected_lo, uint32_t expected_hi,
                  uint32_t pj2_mask)
{
   char error[160] = {0};
   struct lg200_instruction base = {0};
   expect(pack_with_pj2(opcode, defs, ndefs, srcs, nsrcs, 0, &base, error,
                        sizeof(error)),
          layout);
   expect(base.inst_lo == expected_lo && base.inst_hi == expected_hi,
          layout);

   for (unsigned pj2 = 2; pj2 <= 3; ++pj2) {
      error[0] = '\0';
      struct lg200_instruction gated = {0};
      expect(pack_with_pj2(opcode, defs, ndefs, srcs, nsrcs, pj2, &gated,
                           error, sizeof(error)),
             layout);
      expect(gated.inst_lo == expected_lo,
             layout);
      expect(gated.inst_hi ==
                (expected_hi | (pj2 << __builtin_ctz(pj2_mask))),
             layout);
      /* Only the selector bits moved: the same claim from the other side, which
       * catches a packer that resets an unrelated field while inserting PJ2. */
      expect((gated.inst_hi & ~pj2_mask) == (expected_hi & ~pj2_mask),
             layout);
      uint64_t readback = 0;
      expect(lg200_extract_field(lco_opcode_infos[opcode].machine_opcode,
                                 LG200_FIELD_PJ2, &gated, &readback) &&
                readback == pj2,
             layout);
   }
}

/* vop: HI[13:12].  v_mov_b32 v0, v1 is pinned by the selector tests
 * (0x10098001), so the base here is the same word the suite sees. */
void
test_pj2_encoding_vop(void)
{
   const struct lco_index defs[] = { fixed(LCO_REG_VGPR, 0) };
   const struct lco_index srcs[] = { fixed(LCO_REG_VGPR, 1) };
   expect_pj2_layout("pack a vop instruction with a PJ2 selector",
                     LCO_OPCODE_V_MOV_B32, defs, 1, srcs, 1,
                     UINT32_C(0x00000001), UINT32_C(0x10098001),
                     UINT32_C(0x00003000));
}

/* vop-imm: HI[17:16].  v_mov_imm_b32 v5, 0x1234. */
void
test_pj2_encoding_vop_imm(void)
{
   const struct lco_index defs[] = { fixed(LCO_REG_VGPR, 5) };
   const struct lco_index srcs[] = { immediate(UINT32_C(0x1234)) };
   expect_pj2_layout("pack a vop-imm instruction with a PJ2 selector",
                     LCO_OPCODE_V_MOV_IMM_B32, defs, 1, srcs, 1,
                     UINT32_C(0x00001234), UINT32_C(0x50680500),
                     UINT32_C(0x00030000));
}

/* smem: HI[17:16].  load_sm_b32 v17, v16 encodes as 0x11100000 0x20900000 for
 * load.sm.b32 p0, v17, v16, and as 0x11100000 0x20920000 for
 * load.sm.b32 p2, v17, v16. */
void
test_pj2_encoding_smem(void)
{
   const struct lco_index defs[] = { fixed(LCO_REG_VGPR, 17) };
   const struct lco_index srcs[] = { fixed(LCO_REG_VGPR, 16) };
   expect_pj2_layout("pack a smem instruction with a PJ2 selector",
                     LCO_OPCODE_LOAD_SM_B32, defs, 1, srcs, 1,
                     UINT32_C(0x11100000), UINT32_C(0x20900000),
                     UINT32_C(0x00030000));
}

/* flat: HI[17:16].  load_v_flat_b32 v0, v2-v3, s4-s5. */
void
test_pj2_encoding_flat(void)
{
   const struct lco_index defs[] = { fixed(LCO_REG_VGPR, 0) };
   const struct lco_index srcs[] = {
      fixed(LCO_REG_VGPR, 2), fixed(LCO_REG_VGPR, 3),
      fixed(LCO_REG_SGPR, 4), fixed(LCO_REG_SGPR, 5),
   };
   expect_pj2_layout("pack a flat instruction with a PJ2 selector",
                     LCO_OPCODE_LOAD_V_FLAT_B32, defs, 1, srcs, 4,
                     UINT32_C(0x00000400), UINT32_C(0x70780002),
                     UINT32_C(0x00030000));
}

/* Refusals.  A selector is two bits wide, and a format without the field
 * cannot carry one at all. */
void
test_pj2_selector_refusals(void)
{
   const struct lco_index defs[] = { fixed(LCO_REG_VGPR, 0) };
   const struct lco_index srcs[] = { fixed(LCO_REG_VGPR, 1) };
   char error[160] = {0};
   struct lg200_instruction encoding = {0};

   expect(!pack_with_pj2(LCO_OPCODE_V_MOV_B32, defs, 1, srcs, 1, 4, &encoding,
                         error, sizeof(error)),
          "a selector wider than two bits is rejected");
   expect(strstr(error, "PJ2") != NULL,
          "the rejection names PJ2");

   /* s_mov_b32 s0, s1: a scalar SOP1 form.  It has no PJ2 field, so it must
    * stay encodable with the zero selector and must refuse a non-zero one. */
   const struct lco_index scalar_defs[] = { fixed(LCO_REG_SGPR, 0) };
   const struct lco_index scalar_srcs[] = { fixed(LCO_REG_SGPR, 1) };
   error[0] = '\0';
   encoding = (struct lg200_instruction){0};
   expect(pack_with_pj2(LCO_OPCODE_S_MOV_B32, scalar_defs, 1, scalar_srcs, 1,
                        0, &encoding, error, sizeof(error)),
          "a format without PJ2 still packs with the zero selector");
   error[0] = '\0';
   encoding = (struct lg200_instruction){0};
   expect(!pack_with_pj2(LCO_OPCODE_S_MOV_B32, scalar_defs, 1, scalar_srcs, 1,
                         1, &encoding, error, sizeof(error)),
          "a format without PJ2 refuses a non-zero selector");
   expect(strstr(error, "PJ2") != NULL,
          "the rejection says the instruction has no PJ2 field");
}
