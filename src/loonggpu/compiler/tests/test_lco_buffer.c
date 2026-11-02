/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Buffer and atomic selection tests. */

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
test_buffer_atomic_forms(void)
{
   char error[160];
   struct lg200_instruction encoding;
   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_lo;
      uint32_t inst_hi;
      uint8_t data_registers;
   } forms[] = {
      {LCO_OPCODE_ATOMIC_V_BUFF_SWAP_B32, 0x00660006, 0x29444000, 1},
      {LCO_OPCODE_ATOMIC_V_BUFF_CMPSWAP_B32, 0x00660006, 0x29484000, 2},
      {LCO_OPCODE_ATOMIC_V_BUFF_ADD_I32, 0x00660006, 0x294c4000, 1},
      {LCO_OPCODE_ATOMIC_V_BUFF_SUB_I32, 0x00660006, 0x29504000, 1},
      {LCO_OPCODE_ATOMIC_V_BUFF_MIN_I32, 0x00660006, 0x29544000, 1},
      {LCO_OPCODE_ATOMIC_V_BUFF_MIN_U32, 0x00660006, 0x29584000, 1},
      {LCO_OPCODE_ATOMIC_V_BUFF_MAX_I32, 0x00660006, 0x295c4000, 1},
      {LCO_OPCODE_ATOMIC_V_BUFF_MAX_U32, 0x00660006, 0x29604000, 1},
      {LCO_OPCODE_ATOMIC_V_BUFF_AND_B32, 0x00660006, 0x29644000, 1},
      {LCO_OPCODE_ATOMIC_V_BUFF_OR_B32, 0x00660006, 0x29684000, 1},
      {LCO_OPCODE_ATOMIC_V_BUFF_XOR_B32, 0x00660006, 0x296c4000, 1},
      {LCO_OPCODE_ATOMIC_V_BUFF_INC_U32, 0x00660006, 0x29704000, 1},
      {LCO_OPCODE_ATOMIC_V_BUFF_DEC_U32, 0x00660006, 0x29744000, 1},
      {LCO_OPCODE_ATOMIC_V_BUFF_SWAP_B64, 0x00660006, 0x29784000, 2},
      {LCO_OPCODE_ATOMIC_V_BUFF_CMPSWAP_B64, 0x00000006, 0x297c4000, 4},
      {LCO_OPCODE_ATOMIC_V_BUFF_ADD_I64, 0x00660006, 0x29804000, 2},
      {LCO_OPCODE_ATOMIC_V_BUFF_SUB_I64, 0x00660006, 0x29844000, 2},
      {LCO_OPCODE_ATOMIC_V_BUFF_MIN_I64, 0x00660006, 0x29884000, 2},
      {LCO_OPCODE_ATOMIC_V_BUFF_MIN_U64, 0x00660006, 0x298c4000, 2},
      {LCO_OPCODE_ATOMIC_V_BUFF_MAX_I64, 0x00660006, 0x29904000, 2},
      {LCO_OPCODE_ATOMIC_V_BUFF_MAX_U64, 0x00660006, 0x29944000, 2},
      {LCO_OPCODE_ATOMIC_V_BUFF_AND_B64, 0x00660006, 0x29984000, 2},
      {LCO_OPCODE_ATOMIC_V_BUFF_OR_B64, 0x00660006, 0x299c4000, 2},
      {LCO_OPCODE_ATOMIC_V_BUFF_XOR_B64, 0x00660006, 0x29a04000, 2},
      {LCO_OPCODE_ATOMIC_V_BUFF_INC_U64, 0x00660006, 0x29a44000, 2},
      {LCO_OPCODE_ATOMIC_V_BUFF_DEC_U64, 0x00660006, 0x29a84000, 2},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(forms); ++i) {
      struct lco_instr *instruction = lco_instr_create(forms[i].opcode);
      expect(instruction != NULL, "create a reviewed LG200 buffer atomic");
      for (unsigned r = 0; r < forms[i].data_registers; ++r) {
         expect(lco_instr_set_def(instruction, r,
                                  lco_fixed(LCO_REG_VGPR, r)) &&
                   lco_instr_set_src(instruction, r,
                                     lco_fixed(LCO_REG_VGPR, r)),
                "set two-address buffer atomic VD tuple");
      }
      const unsigned descriptor_src = forms[i].data_registers;
      for (unsigned s = 0; s < 4; ++s)
         expect(lco_instr_set_src(instruction, descriptor_src + s,
                                  lco_fixed(LCO_REG_SGPR, s)),
                "set buffer atomic descriptor tuple");
      expect(lco_instr_set_src(instruction, descriptor_src + 4,
                               lco_fixed(LCO_REG_SGPR, 6)) &&
                lco_instr_set_src(instruction, descriptor_src + 5,
                                  lco_constant(0)) &&
                lco_pack_instruction(instruction, &encoding, error,
                                     sizeof(error)),
             "pack the canonical PS buffer atomic tuple");
      expect(encoding.inst_lo == forms[i].inst_lo &&
                encoding.inst_hi == forms[i].inst_hi,
             "buffer atomic encoding preserves canonical hexadecimal words");
      free(instruction);
   }

   struct lco_instr *bad = lco_instr_create(LCO_OPCODE_ATOMIC_V_BUFF_ADD_I32);
   expect(bad && lco_instr_set_def(bad, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(bad, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(bad, 1, lco_fixed(LCO_REG_SGPR, 0)) &&
             lco_instr_set_src(bad, 2, lco_fixed(LCO_REG_SGPR, 1)) &&
             lco_instr_set_src(bad, 3, lco_fixed(LCO_REG_SGPR, 2)) &&
             lco_instr_set_src(bad, 4, lco_fixed(LCO_REG_SGPR, 4)) &&
             lco_instr_set_src(bad, 5, lco_fixed(LCO_REG_SGPR, 6)) &&
             lco_instr_set_src(bad, 6, lco_constant(0)) &&
             !lco_pack_instruction(bad, &encoding, error, sizeof(error)),
          "buffer atomics reject a split descriptor tuple");
   free(bad);

   bad = lco_instr_create(LCO_OPCODE_ATOMIC_V_BUFF_ADD_I32);
   expect(bad && lco_instr_set_def(bad, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(bad, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(bad, 1, lco_fixed(LCO_REG_SGPR, 0)) &&
             lco_instr_set_src(bad, 2, lco_fixed(LCO_REG_SGPR, 1)) &&
             lco_instr_set_src(bad, 3, lco_fixed(LCO_REG_SGPR, 2)) &&
             lco_instr_set_src(bad, 4, lco_fixed(LCO_REG_SGPR, 3)) &&
             lco_instr_set_src(bad, 5, lco_fixed(LCO_REG_SGPR, 6)) &&
             lco_instr_set_src(bad, 6, lco_constant(0x1000)) &&
             !lco_pack_instruction(bad, &encoding, error, sizeof(error)),
          "buffer atomics reject an out-of-range UO12");
   free(bad);
}

void
test_buffer_size_descriptor_loads(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO buffer descriptor size loads");
   nir_def *ubo_size = nir_get_ubo_size(&b, 32, nir_imm_int(&b, 0x40));
   nir_def *ssbo_size = nir_get_ssbo_size(&b, 32, nir_imm_int(&b, 0x80));
   (void)nir_iadd(&b, ubo_size, ssbo_size);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select reviewed UBO and SSBO descriptor byte-size loads");
   const uint32_t expected_offsets[] = {0x40, 0x80};
   unsigned loads = 0;
   for (size_t block = 0; block < program.block_count; block++) {
      for (size_t i = 0; i < program.blocks[block]->instruction_count; i++) {
         const struct lco_instr *instr =
            program.blocks[block]->instructions[i];
         if (instr->opcode != LCO_OPCODE_LOAD_S_FLAT_W4)
            continue;
         expect(loads < ARRAY_SIZE(expected_offsets) &&
                   instr->srcs[2].kind == LCO_INDEX_CONSTANT &&
                   instr->srcs[2].value == expected_offsets[loads],
                "buffer size uses the exact descriptor root offset");
         loads++;
      }
   }
   expect(program.uses_ubo && program.uses_ssbo &&
             loads == ARRAY_SIZE(expected_offsets),
          "descriptor size loads use one S5 scalar descriptor read each");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}
