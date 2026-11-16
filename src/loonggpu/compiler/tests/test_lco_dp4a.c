/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* dp4a selection tests. */

#include "lco_builder.h"
#include "lco_eval.h"
#include "lco_compiler.h"
#include "lco_isel.h"
#include "lco_nir_internal.h"
#include "lco_pack.h"
#include "lco_passes.h"

#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

#include <stdlib.h>
#include "lco_test_util.h"

void
test_dp4a_isel(void)
{
   static const struct {
      uint32_t a, b, addend;
      uint32_t expected[4]; /* signed/signed, unsigned/unsigned, mixed both ways */
   } cases[] = {
      {0xff, 0x80, 0, {0x80, 0x7f80, 0xffffff80, 0xffff8080}},
      {0x01807fff, 0xff037f80, 0x7ffffffd, {0x3e00, 0xc100, 0x80003dfd, 0x7fffc0fd}},
      {0x7ffc0280, 0x8401f0ff, 0xfffffff1, {0xffffc2d8, 0xc3d8, 0xffffc3c9, 0xffffc2c9}},
      {0x01010101, 0x01010101, UINT32_MAX, {4, 4, 3, 3}},
   };
   const mesa_shader_stage stages[] = {MESA_SHADER_VERTEX, MESA_SHADER_COMPUTE};
   for (unsigned stage = 0; stage < ARRAY_SIZE(stages); ++stage) {
      nir_builder b = nir_builder_init_simple_shader(stages[stage], &lco_nir_options,
                                                    "LCO packed byte dot results");
      if (stages[stage] == MESA_SHADER_COMPUTE)
         b.shader->info.workgroup_size[0] = b.shader->info.workgroup_size[1] =
            b.shader->info.workgroup_size[2] = 1;
      nir_def *buffer = nir_imm_int(&b, 0);
      nir_def *inputs[3];
      for (unsigned i = 0; i < ARRAY_SIZE(inputs); ++i)
         inputs[i] = nir_load_ssbo(&b, 1, 32, buffer, nir_imm_int(&b, 16 + 4 * i),
                                   .align_mul = 4);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *outputs[] = {
         nir_sdot_4x8_iadd(&b, inputs[0], inputs[1], zero),
         nir_udot_4x8_uadd(&b, inputs[0], inputs[1], zero),
         nir_sudot_4x8_iadd(&b, inputs[0], inputs[1], inputs[2]),
         nir_sudot_4x8_iadd(&b, inputs[1], inputs[0], inputs[2]),
      };
      for (unsigned i = 0; i < ARRAY_SIZE(outputs); ++i)
         nir_store_ssbo(&b, outputs[i], buffer, nir_imm_int(&b, 4 * i),
                        .write_mask = 1, .align_mul = 4);
      /* The saturation expansion needs both the plain dot and the sum. */
      nir_store_ssbo(&b, nir_sudot_4x8_iadd(&b, inputs[0], inputs[1], zero),
                     buffer, nir_imm_int(&b, 28), .write_mask = 1, .align_mul = 4);
      lco_preprocess_nir(b.shader);
      struct lco_program program = {0};
      char error[160] = {0};
      expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
                LCO_SUCCESS, error);
      struct lco_binary binary = {0};
      expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
      for (unsigned n = 0; n < ARRAY_SIZE(cases); ++n) {
         struct lco_eval state;
         lco_eval_init(&state, 0);
         state.sgpr[0] = 0xdecafbad;
         for (unsigned i = 0; i < ARRAY_SIZE(outputs); ++i)
            state.memory[i] = ~cases[n].expected[i];
         state.memory[4] = cases[n].a;
         state.memory[5] = cases[n].b;
         state.memory[6] = cases[n].addend;
         state.memory[7] = ~(cases[n].expected[2] - cases[n].addend);
         expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
         expect(state.memory[7] == cases[n].expected[2] - cases[n].addend, "shared plain dot");
         for (unsigned i = 0; i < ARRAY_SIZE(outputs); ++i)
            expect(state.memory[i] == cases[n].expected[i], "packed dot result and addend");
      }
      lco_binary_finish(&binary);
      lco_program_finish(&program);
      expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS, binary.error);
      unsigned mixed_dots = 0;
      for (size_t i = 0; i < binary.instruction_count; i++) {
         struct lg200_instruction insn = {binary.code[2 * i], binary.code[2 * i + 1]};
         mixed_dots += lg200_validate_encoding(LG200_OPCODE_V_DP4A_I8_U8_I32, &insn);
      }
      expect(mixed_dots == 2, "reuse each ordered mixed dot across distinct addends");
      lco_binary_finish(&binary);
      ralloc_free(b.shader);
   }
}
