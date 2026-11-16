/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* f64 selection tests. */

#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_compile.h"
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

void
test_f64_compile(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO f64 compile");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 1, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *wide = nir_f2f64(&b, input);
   nir_def *sum = nir_fadd(&b, wide, nir_imm_double(&b, 1.5));
   nir_def *narrow = nir_f2f32(&b, sum);
   nir_store_output(&b, nir_vec4(&b, narrow, narrow, narrow, narrow),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_binary binary;
   const enum lco_status compile_status =
      lco_compile_shader_nir(b.shader, NULL, &binary);
   if (compile_status != LCO_SUCCESS)
      fprintf(stderr, "F64-COMPILE failed: %s (stage %d, failure %d)\n",
              binary.error, (int)binary.completed_stage, (int)binary.failure);
   expect(compile_status == LCO_SUCCESS,
          "compile f64 conversion and arithmetic to fragment export");
   expect(binary.info.export_channels == 2,
          "f64 shader declares its fragment export");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_f64_unary_compile(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO f64 unary compile");
   nir_def *barycentric = nir_load_barycentric_pixel(
      &b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 1, 32, barycentric, nir_imm_int(&b, 0), .base = 0,
      .component = 0, .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_COL0);
   nir_def *wide = nir_f2f64(&b, input);
   nir_def *root = nir_fsqrt(&b, wide);
   nir_def *inverse_root = nir_frsq(&b, wide);
   nir_def *quotient = nir_fdiv(&b, nir_imm_double(&b, 0x1p1023), wide);
   nir_def *remainder = nir_fmod(&b, nir_imm_double(&b, 0x1p1023), wide);
   nir_store_output(&b, nir_vec4(&b, nir_f2f32(&b, root),
                                 nir_f2f32(&b, inverse_root),
                                 nir_f2f32(&b, quotient),
                                 nir_f2f32(&b, remainder)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   expect(lco_preprocess_vulkan_nir(b.shader, false), "preprocess Vulkan fp64 math");
   bool approximate = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         const nir_alu_instr *alu = nir_instr_as_alu(instr);
         approximate |= alu->def.bit_size == 64 &&
            (alu->op == nir_op_frcp || alu->op == nir_op_fsqrt || alu->op == nir_op_frsq);
      }
   }
   expect(!approximate, "Vulkan fp64 math refines the native estimates");

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile f64 unary math to fragment export");
   expect(binary.info.export_channels == 2,
          "f64 unary compile retains fragment ABI metadata");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}
