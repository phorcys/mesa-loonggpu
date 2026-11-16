/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Exercise compute LDS spilling and structured allocation refusals through NIR. */

#include "lco_abi.h"
#include "lco_compile.h"
#include "lco_compiler.h"
#include "lco_ir.h"
#include "lco_isel.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lco_test_util.h"

void test_park_ir_spill_parks_pressure(void);
void test_park_unparkable_shape_fails_structured(void);

/* 260 simultaneously-live vector values: more than the VGPR file. */
static nir_shader *
park_vgpr_pressure_nir(unsigned count)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO parked-path pressure");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 4096;

   nir_def **values = calloc(count, sizeof(*values));
   assert(values);
   for (unsigned i = 0; i < count; ++i)
      values[i] = nir_load_shared(&b, 1, 32, nir_imm_int(&b, (int)(i * 4)),
                                  .align_mul = 4, .align_offset = 0);
   nir_def *sum = values[0];
   nir_def *xor = nir_imm_int(&b, 0);
   for (unsigned i = 1; i < count; ++i) {
      sum = nir_iadd(&b, sum, values[i]);
      xor = nir_ixor(&b, xor, values[i]);
   }
   nir_store_shared(&b, nir_iadd(&b, sum, xor), nir_imm_int(&b, 0),
                    .align_mul = 4, .align_offset = 0);
   free(values);
   return b.shader;
}

/* Scalar pressure the parking carrier cannot help with.  Copied from
 * tests/test_lco_nir.c, including the store between the loads and their uses:
 * without it the scalar load sink walks the loads down to the add and the same
 * 200 rows fit in 15 SGPRs. */
static nir_shader *
park_sgpr_pressure_nir(unsigned loads)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO unparkable SGPR pressure");
   nir_def **values = calloc(loads, sizeof(*values));
   assert(values);
   for (unsigned i = 0; i < loads; ++i)
      values[i] = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0),
                               nir_imm_int(&b, i * 4), .align_mul = 4,
                               .range = 4);
   nir_store_ssbo(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                  nir_imm_int(&b, 0), .write_mask = 1, .align_mul = 4);
   nir_def *sum = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < loads; ++i)
      sum = nir_iadd(&b, sum, values[i]);
   free(values);
   nir_store_output(&b, sum, nir_imm_int(&b, 0), .write_mask = 1,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   return b.shader;
}

void
test_park_ir_spill_parks_pressure(void)
{
   const struct lco_compile_options options = {
      .validate_ir = true,
      .abi.cs_implicit_arg_staged = true,
      /* The scratch base lives in the staged push-constant window. */
      .abi.cs_push_constant_staged = true,
   };

   nir_shader *nir = park_vgpr_pressure_nir(260);
   struct lco_binary binary = {0};
   const enum lco_status status =
      lco_compile_shader_nir(nir, &options, &binary);
   expect(status == LCO_SUCCESS && binary.code_size && binary.code,
          "the vector pressure shader produces code");
   expect(binary.info.shared_size > nir->info.shared_size,
          "the launch reserves spill storage beyond the shader's user LDS");
   expect(binary.info.num_vgprs <= LCO_ABI_COMPUTE_VGPR_COUNT,
          "the register allocation fits the compute launch record");
   lco_binary_finish(&binary);
   ralloc_free(nir);
}

void
test_park_unparkable_shape_fails_structured(void)
{
   const struct lco_compile_options options = {
      .validate_ir = true,
      .abi.cs_implicit_arg_staged = true,
      .abi.cs_push_constant_staged = true,
   };

   /* An unparkable scalar demand must reach the caller with its pressure point. */
   nir_shader *nir = park_sgpr_pressure_nir(200);
   struct lco_binary binary = {0};
   const enum lco_status status = lco_compile_shader_nir(nir, &options, &binary);
   expect(status != LCO_SUCCESS && binary.failure == LCO_FAILURE_SGPR_EXHAUSTED &&
             binary.ra_demand.valid && binary.ra_demand.reg_class == LCO_REG_SGPR &&
             !binary.code,
          "the unparkable scalar demand reaches the caller without a binary");
   lco_binary_finish(&binary);
   ralloc_free(nir);
}

/* With both spill carriers disabled the same vector pressure must be refused. */
void
test_park_disabled_carriers(void)
{
   const struct lco_compile_options options = {
      .validate_ir = true,
      .abi.cs_implicit_arg_staged = true,
      .abi.cs_push_constant_staged = true,
   };

   setenv("LCO_RA_IR_SPILL", "0", 1);
   setenv("LOONG_SCRATCH_SPILL", "0", 1);
   nir_shader *nir = park_vgpr_pressure_nir(260);
   struct lco_binary binary = {0};
   const enum lco_status status =
      lco_compile_shader_nir(nir, &options, &binary);
   unsetenv("LOONG_SCRATCH_SPILL");
   unsetenv("LCO_RA_IR_SPILL");
   expect(status != LCO_SUCCESS && binary.failure == LCO_FAILURE_VGPR_EXHAUSTED &&
             binary.ra_demand.valid && binary.ra_demand.reg_class == LCO_REG_VGPR &&
             !binary.code,
          "disabling the carriers reports the unserved vector demand");
   lco_binary_finish(&binary);
   ralloc_free(nir);
}

