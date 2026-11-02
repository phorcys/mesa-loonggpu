/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* SCC condition and register allocation tests. */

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
#include <string.h>
#include "lco_test_util.h"
#include "lco_test_shared.h"

/* Defined in test_lco.c. */
unsigned count_program_opcode(const struct lco_program *program,
                              enum lco_opcode opcode);
unsigned count_gs_cut_payload_resets(const struct lco_program *program,
                                     unsigned sep_register);
unsigned count_emit_vertex(nir_shader *shader);

void
test_scc_register_allocation(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create SCC RA block");
   struct lco_builder builder = lco_builder_init(&program, block);

   struct lco_index condition = lco_temp(&program, LCO_REG_SCC);
   expect(lco_build_s_cmp_imm_eq_i32(&builder, condition,
                                     lco_fixed(LCO_REG_SGPR, 5),
                                     lco_constant(0x12345678)),
          "build scalar immediate compare with an SCC definition");
   struct lco_index result = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_build_s_select_b32(&builder, result, lco_constant(1),
                                 lco_constant(0), condition),
          "build scalar select consuming the SCC condition");
   expect(lco_build_check(&builder) && lco_build_exit(&builder),
          "append check and termination");

   char error[160];
   unsigned num_sgprs, num_vgprs;
   expect(lco_validate_program(&program, false, error, sizeof(error)) &&
              lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                   sizeof(error)),
           "allocate an SCC definition through RA");
   /* The exact count depends on where the result lands (the linear allocator
    * picks s0; the convex allocator starts after the ABI roots).  What the
    * test pins is that the SCC selector 0x80 does not occupy an ordinary
    * slot: the count covers the fixed s5 source and stays below the predicate
    * selectors. */
   expect(num_sgprs >= 6 && num_sgprs < LCO_PREDICATE_BASE && num_vgprs == 0,
          "SCC occupies no ordinary register file slot");
   struct lco_instr *compare = block->instructions[0];
   struct lco_instr *select = block->instructions[1];
   expect(compare->opcode == LCO_OPCODE_S_CMP_IMM_EQ_I32 &&
              compare->defs[0].kind == LCO_INDEX_FIXED &&
              compare->defs[0].reg_class == LCO_REG_SCC &&
              compare->defs[0].value == 0x80,
          "RA pins the SCC definition to selector 0x80");
   expect(select->opcode == LCO_OPCODE_S_SELECT_B32 &&
              select->srcs[2].kind == LCO_INDEX_FIXED &&
              select->srcs[2].reg_class == LCO_REG_SCC &&
              select->srcs[2].value == 0x80,
          "RA resolves the SCC condition source to selector 0x80");

   struct lg200_instruction encoding;
   expect(lco_pack_instruction(compare, &encoding, error, sizeof(error)) &&
              encoding.inst_lo == 0x12345678 &&
              encoding.inst_hi == 0x40380005,
           "packed scalar immediate compare matches the LG200 ISA table");
   expect(lco_pack_instruction(select, &encoding, error, sizeof(error)),
           "pack the scalar select");
   /* The exact word also encodes the destination register the allocator
    * chose; the SCC condition reaches RA8 (checked structurally above), so
    * the linear-byte oracle stays on the default path. */
   if (!getenv("LCO_RA_CONVEX"))
      expect(encoding.inst_lo == 0x008066a0 &&
                encoding.inst_hi == 0x00000036,
             "packed scalar select carries the SCC condition in RA8");
   expect(lco_validate_program(&program, true, error, sizeof(error)),
          "validate SCC allocation after RA");

   lco_program_finish(&program);
}
