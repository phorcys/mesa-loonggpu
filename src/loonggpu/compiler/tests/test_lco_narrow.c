/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Narrowing conversion selection tests. */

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
test_narrow_integer_conversion_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO narrow integer conversion selection");
   nir_def *value8 = nir_imm_intN_t(&b, 0x80, 8);
   nir_def *value16 = nir_imm_intN_t(&b, 0x8000, 16);
   (void)nir_i2i32(&b, value8);
   (void)nir_u2u32(&b, value8);
   (void)nir_i2i32(&b, value16);
   (void)nir_u2u32(&b, value16);
   (void)nir_u2u8(&b, nir_imm_int(&b, 0x12345678));
   (void)nir_i2i16(&b, nir_imm_int(&b, 0x87654321));

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select 8/16-bit integer extensions and truncations");
   expect(count_program_opcode(&program, LCO_OPCODE_V_SEXT_I32_I8) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_SEXT_I32_I16) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_AND_B32) == 2,
          "signed and unsigned narrow extensions use reviewed machine paths");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}
