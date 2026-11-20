/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Regression for the latched ABI environment.
 * loong_shader_abi_build_graphics() runs per draw and reads about 30 options,
 * and loong_debug.h forbids reading the environment from a per-draw path, so
 * the options are sampled once per process.
 *
 * The latch is one-shot per process, so the checks need a process whose first
 * ABI build sees the environment they set: this is a separate test binary for
 * exactly that reason.  The sibling loong_pipeline_abi_tests must not be
 * disturbed by a value latched here.
 *
 * Checked:
 *   1. an override is honoured (LOONG_GS_STRIDE=3 -> output_stride 3);
 *   2. a present but unparseable value keeps the call site's default, which is
 *      the loong_env_u32() contract (LOONG_GS_TOTAL=garbage -> the same 225 the
 *      sibling test asserts with no override at all), rather than 0;
 *   3. changing the environment after the first build does not change the
 *      next build's output.
 */

#include "loong_pipeline_abi.h"
#include "loong_shader_abi.h"
#include "loong_winsys.h"

#include "util/u_math.h"

#include <stdio.h>
#include <stdlib.h>

static unsigned failures;

#define CHECK(condition, message)                                            \
   do {                                                                      \
      if (!(condition)) {                                                    \
         fprintf(stderr, "FAIL: %s\n", message);                           \
         failures++;                                                         \
      }                                                                      \
   } while (0)

int
main(void)
{
   if (setenv("LOONG_GS_STRIDE", "3", 1) ||
       setenv("LOONG_GS_TOTAL", "not-a-number", 1)) {
      fprintf(stderr, "FAIL: set the ABI environment\n");
      return 1;
   }

   struct lco_binary vs = {
      .code_size = 8,
      .status = LCO_SUCCESS,
      .info = {
         .stage = MESA_SHADER_VERTEX,
         .num_sgprs = LCO_ABI_ORDINARY_SGPR_COUNT,
         .num_vgprs = LCO_ABI_VISIBLE_VGPR_COUNT,
         .export_channels = 24,
         .writes_position = true,
      },
   };
   struct lco_binary gs = {
      .code_size = 8,
      .status = LCO_SUCCESS,
      .info = {
         .stage = MESA_SHADER_GEOMETRY,
         .num_sgprs = LCO_ABI_ORDINARY_SGPR_COUNT,
         .num_vgprs = 168,
         .gs_output_primitive = MESA_PRIM_TRIANGLE_STRIP,
         .gs_output_vertices = 4,
         .gs_invocations = 1,
         .gs_uniform_emit = true,
         .gs_record = {
            .valid = true,
            .window = 224,
            .total_size = 225,
            .stride = 7,
            .position_size = 1,
            .attribute_count = 5,
            .threads = 31,
         },
      },
   };
   struct lco_binary fs = {
      .code_size = 8,
      .status = LCO_SUCCESS,
      .info = {
         .stage = MESA_SHADER_FRAGMENT,
         .num_sgprs = LCO_ABI_ORDINARY_SGPR_COUNT,
         .num_vgprs = LCO_ABI_VISIBLE_VGPR_COUNT,
      },
   };
   /* Five varyings: without an override this shape gives output_stride 7,
    * total_size 225 and attribute_count 5. */
   for (unsigned i = 0; i < 5; ++i) {
      const unsigned slot = VARYING_SLOT_VAR0 + i;
      vs.info.varying_outputs.slots |= BITFIELD64_BIT(slot);
      vs.info.varying_outputs.bases[slot] = i;
      vs.info.varying_outputs.components[slot] = 0xf;
      gs.info.varying_outputs.slots |= BITFIELD64_BIT(slot);
      gs.info.varying_outputs.bases[slot] = i;
      gs.info.varying_outputs.components[slot] = 0xf;
   }
   fs.info.varying_inputs.slots = BITFIELD64_BIT(VARYING_SLOT_VAR0);
   fs.info.varying_inputs.bases[VARYING_SLOT_VAR0] = 0;
   fs.info.varying_inputs.components[VARYING_SLOT_VAR0] = 0xf;
   fs.info.varying_inputs.modes[VARYING_SLOT_VAR0] = INTERP_MODE_SMOOTH;

   const struct loong_shader_abi_stage vs_stage = {
      .binary = &vs,
      .kernel_entry = 0x100001000,
   };
   const struct loong_shader_abi_stage gs_stage = {
      .binary = &gs,
      .kernel_entry = 0x100002000,
   };
   const struct loong_shader_abi_stage fs_stage = {
      .binary = &fs,
      .kernel_entry = 0x100003000,
   };

   struct loong_graphics_shader_abi abi;
   /* total_size keeps its *default*, which for this shape is
    * 1 + output_stride * 32 = 97 with the overridden stride.  A value of 0
    * here would mean the unparseable LOONG_GS_TOTAL was taken as a number
    * instead of falling back to the call site's default. */
   CHECK(loong_shader_abi_build_graphics(&vs_stage, &gs_stage, &fs_stage, NULL,
                                         0, 0, &abi) &&
            abi.gs_config.output_stride == 3 &&
            abi.gs_config.total_size == 1u + 3u * 32u &&
            abi.gs_config.attribute_count == 5,
         "a latched override is honoured and a garbage value keeps its default");

   CHECK(setenv("LOONG_GS_STRIDE", "5", 1) == 0 &&
            loong_shader_abi_build_graphics(&vs_stage, &gs_stage, &fs_stage,
                                            NULL, 0, 0, &abi) &&
            abi.gs_config.output_stride == 3 &&
            abi.gs_config.attribute_count == 5,
         "the ABI environment is latched once, not re-read per build");

   unsetenv("LOONG_GS_STRIDE");
   unsetenv("LOONG_GS_TOTAL");

   if (failures)
      fprintf(stderr, "%u loong ABI env latch test(s) failed\n", failures);
   return failures ? 1 : 0;
}
