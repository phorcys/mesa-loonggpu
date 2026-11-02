/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loong_pipeline_abi.h"
#include "loong_shader_abi.h"
#include "loong_winsys.h"

#include "util/u_math.h"

#include <math.h>
#include <stdio.h>

static unsigned failures;

#define CHECK(condition, message)                                            \
   do {                                                                      \
      if (!(condition)) {                                                    \
         fprintf(stderr, "FAIL: %s\n", message);                           \
         failures++;                                                         \
      }                                                                      \
   } while (0)

static void
test_depth_stencil(void)
{
   const struct loong_depth_stencil_abi abi = {
      .offset_units = 1.5f,
      .offset_factor = -2.0f,
      .offset_clamp = 0.25f,
      .depth_enable = true,
      .depth_write = true,
      .depth_clamp_near = true,
      .depth_function = LOONG_COMPARE_GEQUAL,
      .front = {
         .enable = true,
         .function = LOONG_COMPARE_LESS,
         .fail_op = LOONG_STENCIL_INCREMENT_CLAMP,
         .depth_pass_op = LOONG_STENCIL_INVERT,
         .depth_fail_op = LOONG_STENCIL_DECREMENT_WRAP,
         .value_mask = 0x5a,
         .write_mask = 0x3c,
         .reference = 0x42,
      },
      .back = {
         .enable = true,
         .function = LOONG_COMPARE_GREATER,
         .fail_op = LOONG_STENCIL_REPLACE,
         .depth_pass_op = LOONG_STENCIL_INCREMENT_WRAP,
         .depth_fail_op = LOONG_STENCIL_DECREMENT_CLAMP,
         .value_mask = 0xa5,
         .write_mask = 0xc3,
         .reference = 0x24,
      },
   };
   struct loong_depth_stencil_hw_state hw;
   CHECK(loong_pipeline_abi_build_depth_stencil(&abi, &hw),
         "depth/stencil ABI builds");
   CHECK(hw.depth.offset_units_bits == fui(1.5f) &&
            hw.depth.offset_factor_bits == fui(-2.0f) &&
            hw.depth.offset_clamp_bits == fui(0.25f),
         "depth bias preserves all three float fields");
   CHECK(hw.depth.depth_enable && hw.depth.depth_write &&
            hw.depth.depth_clamp_near && !hw.depth.depth_clamp_far &&
            hw.depth.depth_function ==
               LG200_COMPARE_FUNCTION_GREATER_OR_EQUAL,
         "depth control uses typed compare and enable fields");
   CHECK(hw.depth.front_stencil_reference == 0x42 &&
            hw.depth.back_stencil_reference == 0x24,
         "front and back stencil references remain distinct");
   CHECK(hw.front.enable &&
            hw.front.function == LG200_COMPARE_FUNCTION_LESS &&
            hw.front.fail_operation ==
               LG200_STENCIL_OPERATION_INCREMENT_CLAMP &&
            hw.front.depth_pass_operation ==
               LG200_STENCIL_OPERATION_INVERT &&
            hw.front.depth_fail_operation ==
               LG200_STENCIL_OPERATION_DECREMENT_WRAP &&
            hw.front.value_mask == 0x5a && hw.front.write_mask == 0x3c,
         "front stencil roles map independently");
   CHECK(hw.back.enable &&
            hw.back.function == LG200_COMPARE_FUNCTION_GREATER &&
            hw.back.fail_operation == LG200_STENCIL_OPERATION_REPLACE &&
            hw.back.depth_pass_operation ==
               LG200_STENCIL_OPERATION_INCREMENT_WRAP &&
            hw.back.depth_fail_operation ==
               LG200_STENCIL_OPERATION_DECREMENT_CLAMP &&
            hw.back.value_mask == 0xa5 && hw.back.write_mask == 0xc3,
         "back stencil roles map independently");

   struct loong_depth_stencil_abi disabled = {0};
   disabled.depth_write = true;
   CHECK(loong_pipeline_abi_build_depth_stencil(&disabled, &hw) &&
            !hw.depth.depth_write && !hw.front.enable && !hw.back.enable,
         "disabled depth suppresses writes and disabled stencil packs zero");
   disabled.depth_function = (enum loong_compare_func)99;
   CHECK(!loong_pipeline_abi_build_depth_stencil(&disabled, &hw),
         "invalid depth compare is rejected");
   disabled.depth_function = LOONG_COMPARE_NEVER;
   disabled.offset_units = NAN;
   CHECK(!loong_pipeline_abi_build_depth_stencil(&disabled, &hw),
         "non-finite depth bias is rejected");
}

static void
test_stencil_operation_table(void)
{
   const enum LG200_STENCIL_OPERATION expected[] = {
      LG200_STENCIL_OPERATION_KEEP,
      LG200_STENCIL_OPERATION_ZERO,
      LG200_STENCIL_OPERATION_REPLACE,
      LG200_STENCIL_OPERATION_INCREMENT_CLAMP,
      LG200_STENCIL_OPERATION_DECREMENT_CLAMP,
      LG200_STENCIL_OPERATION_INCREMENT_WRAP,
      LG200_STENCIL_OPERATION_DECREMENT_WRAP,
      LG200_STENCIL_OPERATION_INVERT,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(expected); i++) {
      struct loong_depth_stencil_abi abi = {
         .front = {
            .enable = true,
            .fail_op = (enum loong_stencil_op)i,
         },
      };
      struct loong_depth_stencil_hw_state hw;
      CHECK(loong_pipeline_abi_build_depth_stencil(&abi, &hw) &&
               hw.front.fail_operation == expected[i],
            "all stencil operations map to the typed LG200 enum");
   }
}

static struct loong_blend_abi
blend_abi(void)
{
   return (struct loong_blend_abi) {
      .rt_count = 1,
      .rt[0] = {
         .blend_enable = true,
         .rgb_function = PIPE_BLEND_ADD,
         .rgb_source_factor = PIPE_BLENDFACTOR_ONE,
         .rgb_destination_factor = PIPE_BLENDFACTOR_ZERO,
         .alpha_function = PIPE_BLEND_ADD,
         .alpha_source_factor = PIPE_BLENDFACTOR_ONE,
         .alpha_destination_factor = PIPE_BLENDFACTOR_ZERO,
         .color_mask = 0xf,
      },
   };
}

static bool
dual_source_factor(enum pipe_blendfactor factor)
{
   return factor == PIPE_BLENDFACTOR_SRC1_COLOR ||
          factor == PIPE_BLENDFACTOR_SRC1_ALPHA ||
          factor == PIPE_BLENDFACTOR_INV_SRC1_COLOR ||
          factor == PIPE_BLENDFACTOR_INV_SRC1_ALPHA;
}

static void
test_blend_factor_table(void)
{
   static const struct {
      enum pipe_blendfactor pipe;
      enum LG200_BLEND_FACTOR hardware;
   } cases[] = {
      {PIPE_BLENDFACTOR_ONE, LG200_BLEND_FACTOR_ONE},
      {PIPE_BLENDFACTOR_SRC_COLOR, LG200_BLEND_FACTOR_SOURCE_COLOR},
      {PIPE_BLENDFACTOR_SRC_ALPHA, LG200_BLEND_FACTOR_SOURCE_ALPHA},
      {PIPE_BLENDFACTOR_DST_ALPHA, LG200_BLEND_FACTOR_DESTINATION_ALPHA},
      {PIPE_BLENDFACTOR_DST_COLOR, LG200_BLEND_FACTOR_DESTINATION_COLOR},
      {PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE,
       LG200_BLEND_FACTOR_SOURCE_ALPHA_SATURATE},
      {PIPE_BLENDFACTOR_CONST_COLOR, LG200_BLEND_FACTOR_CONSTANT_COLOR},
      {PIPE_BLENDFACTOR_CONST_ALPHA, LG200_BLEND_FACTOR_CONSTANT_ALPHA},
      {PIPE_BLENDFACTOR_SRC1_COLOR, LG200_BLEND_FACTOR_SOURCE_1_COLOR},
      {PIPE_BLENDFACTOR_SRC1_ALPHA, LG200_BLEND_FACTOR_SOURCE_1_ALPHA},
      {PIPE_BLENDFACTOR_ZERO, LG200_BLEND_FACTOR_ZERO},
      {PIPE_BLENDFACTOR_INV_SRC_COLOR,
       LG200_BLEND_FACTOR_ONE_MINUS_SOURCE_COLOR},
      {PIPE_BLENDFACTOR_INV_SRC_ALPHA,
       LG200_BLEND_FACTOR_ONE_MINUS_SOURCE_ALPHA},
      {PIPE_BLENDFACTOR_INV_DST_ALPHA,
       LG200_BLEND_FACTOR_ONE_MINUS_DESTINATION_ALPHA},
      {PIPE_BLENDFACTOR_INV_DST_COLOR,
       LG200_BLEND_FACTOR_ONE_MINUS_DESTINATION_COLOR},
      {PIPE_BLENDFACTOR_INV_CONST_COLOR,
       LG200_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR},
      {PIPE_BLENDFACTOR_INV_CONST_ALPHA,
       LG200_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA},
      {PIPE_BLENDFACTOR_INV_SRC1_COLOR,
       LG200_BLEND_FACTOR_ONE_MINUS_SOURCE_1_COLOR},
      {PIPE_BLENDFACTOR_INV_SRC1_ALPHA,
       LG200_BLEND_FACTOR_ONE_MINUS_SOURCE_1_ALPHA},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      struct loong_blend_abi abi = blend_abi();
      abi.dual_source = dual_source_factor(cases[i].pipe);
      abi.rt[0].rgb_source_factor = cases[i].pipe;
      struct loong_blend_hw_state hw;
      CHECK(loong_pipeline_abi_build_blend(&abi, &hw) &&
               hw.rt[0].rgb_source_factor == cases[i].hardware,
            "all blend factors map to the typed LG200 enum");
   }

   struct loong_blend_abi abi = blend_abi();
   abi.rt[0].rgb_source_factor = PIPE_BLENDFACTOR_ZERO;
   struct loong_blend_hw_state hw;
   uint32_t packed[LG200_BLEND_RT_WORDS];
   CHECK(loong_pipeline_abi_build_blend(&abi, &hw) &&
            hw.rt[0].rgb_source_factor == 17 &&
            LG200_BLEND_RT_pack(packed, &hw.rt[0]) &&
            ((packed[0] >> 4) & 0x1f) == 17,
         "ZERO is explicitly encoded as the verified selector 17");
}

static void
test_blend_functions_and_logic(void)
{
   const enum LG200_BLEND_FUNCTION blend_functions[] = {
      LG200_BLEND_FUNCTION_ADD,
      LG200_BLEND_FUNCTION_SUBTRACT,
      LG200_BLEND_FUNCTION_REVERSE_SUBTRACT,
      LG200_BLEND_FUNCTION_MINIMUM,
      LG200_BLEND_FUNCTION_MAXIMUM,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(blend_functions); i++) {
      struct loong_blend_abi abi = blend_abi();
      abi.rt[0].rgb_function = (enum pipe_blend_func)i;
      struct loong_blend_hw_state hw;
      CHECK(loong_pipeline_abi_build_blend(&abi, &hw) &&
               hw.rt[0].rgb_function == blend_functions[i],
            "all blend functions map to the typed LG200 enum");
   }

   for (unsigned i = 0; i <= PIPE_LOGICOP_SET; i++) {
      struct loong_blend_abi abi = blend_abi();
      abi.logic_operation_enable = true;
      abi.logic_operation = (enum pipe_logicop)i;
      struct loong_blend_hw_state hw;
      CHECK(loong_pipeline_abi_build_blend(&abi, &hw) &&
               hw.control.logic_operation_enable &&
               hw.control.logic_operation == (enum LG200_LOGIC_OPERATION)i &&
               !hw.rt[0].blend_enable,
            "all logic operations map and override blending");
   }
}

static void
test_blend_validation(void)
{
   struct loong_blend_abi abi = blend_abi();
   struct loong_blend_hw_state hw;
   abi.constants[0] = 0.25f;
   abi.constants[1] = -1.0f;
   abi.constants[2] = INFINITY;
   abi.constants[3] = NAN;
   CHECK(loong_pipeline_abi_build_blend(&abi, &hw) &&
            hw.constants.red_bits == fui(0.25f) &&
            hw.constants.green_bits == fui(-1.0f) &&
            hw.constants.blue_bits == fui(INFINITY),
         "blend constants preserve raw IEEE values");

   abi = blend_abi();
   abi.rt[0].rgb_source_factor = PIPE_BLENDFACTOR_SRC1_COLOR;
   CHECK(!loong_pipeline_abi_build_blend(&abi, &hw),
         "dual-source factor requires the dual-source ABI");
   abi.dual_source = true;
   CHECK(loong_pipeline_abi_build_blend(&abi, &hw),
         "dual-source factor is legal when explicitly enabled");
   abi.rt_count = 2;
   CHECK(!loong_pipeline_abi_build_blend(&abi, &hw),
         "dual-source mode is restricted to render target zero");

   abi = blend_abi();
   abi.rt[0].rgb_source_factor = (enum pipe_blendfactor)0;
   CHECK(!loong_pipeline_abi_build_blend(&abi, &hw),
         "unknown blend factor is rejected when blending is enabled");
   abi.rt[0].blend_enable = false;
   CHECK(loong_pipeline_abi_build_blend(&abi, &hw),
         "ignored blend fields need not encode a hardware selector");
   uint32_t packed[LG200_BLEND_RT_WORDS];
   CHECK(LG200_BLEND_RT_pack(packed, &hw.rt[0]) &&
            packed[0] == UINT32_C(0x78000000),
         "disabled blend preserves the established color-mask packet");
}

static void
test_shader_resource_bounds(void)
{
   struct lco_binary vs = {
      .code_size = 8,
      .status = LCO_SUCCESS,
      .info = {
         .stage = MESA_SHADER_VERTEX,
         .num_sgprs = LCO_ABI_ORDINARY_SGPR_COUNT,
         .num_vgprs = LCO_ABI_VISIBLE_VGPR_COUNT,
         .export_channels = 4,
         .writes_position = true,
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
   const struct loong_shader_abi_stage vs_stage = {
      .binary = &vs,
      .kernel_entry = 0x100001000, /* >= LOONG_GPU_VA_BASE */
   };
   const struct loong_shader_abi_stage fs_stage = {
      .binary = &fs,
      .kernel_entry = 0x100002000, /* >= LOONG_GPU_VA_BASE */
   };
   const uint64_t varyings = BITFIELD64_BIT(VARYING_SLOT_VAR0) |
                              BITFIELD64_BIT(VARYING_SLOT_VAR1);
   vs.info.varying_outputs.slots = varyings;
   vs.info.varying_outputs.bases[VARYING_SLOT_VAR0] = 0;
   vs.info.varying_outputs.bases[VARYING_SLOT_VAR1] = 1;
   vs.info.varying_outputs.components[VARYING_SLOT_VAR0] = 0xf;
   vs.info.varying_outputs.components[VARYING_SLOT_VAR1] = 0xf;
   fs.info.varying_inputs.slots = varyings;
   fs.info.varying_inputs.bases[VARYING_SLOT_VAR0] = 0;
   fs.info.varying_inputs.bases[VARYING_SLOT_VAR1] = 1;
   fs.info.varying_inputs.components[VARYING_SLOT_VAR0] = 0x3;
   fs.info.varying_inputs.components[VARYING_SLOT_VAR1] = 0xf;
   fs.info.varying_inputs.modes[VARYING_SLOT_VAR0] = INTERP_MODE_SMOOTH;
   fs.info.varying_inputs.modes[VARYING_SLOT_VAR1] = INTERP_MODE_SMOOTH;
   struct loong_graphics_shader_abi abi;
   CHECK(loong_shader_abi_build_graphics(&vs_stage, NULL, &fs_stage, NULL, 0, 0, &abi) &&
            abi.ds.sgpr_size == LCO_ABI_ORDINARY_SGPR_COUNT &&
            abi.ps.sgpr_size == LCO_ABI_ORDINARY_SGPR_COUNT &&
            abi.ds.vgpr_size == UINT8_MAX && abi.ps.vgpr_size == UINT8_MAX &&
            abi.fragment_attribute_mask == (BITFIELD_BIT(0) | BITFIELD_BIT(1)) &&
            abi.fragment_attributes[0].attribute_id == 0 &&
            abi.fragment_attributes[1].attribute_id == 1 &&
            abi.fragment_input.coefficient_count == 2,
         "Shader Info and linked fragment attributes preserve reviewed bounds");

   /* A narrow FS consumer must still reserve the complete physical GS output
    * span.  Five dense vec4 planes select the generic LG200 ring shape. */
   struct lco_binary gs_vs = {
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
      },
   };
   struct lco_binary gs_fs = {
      .code_size = 8,
      .status = LCO_SUCCESS,
      .info = {
         .stage = MESA_SHADER_FRAGMENT,
         .num_sgprs = LCO_ABI_ORDINARY_SGPR_COUNT,
         .num_vgprs = LCO_ABI_VISIBLE_VGPR_COUNT,
      },
   };
   for (unsigned i = 0; i < 5; ++i) {
      const unsigned slot = VARYING_SLOT_VAR0 + i;
      gs_vs.info.varying_outputs.slots |= BITFIELD64_BIT(slot);
      gs_vs.info.varying_outputs.bases[slot] = i;
      gs_vs.info.varying_outputs.components[slot] = 0xf;
      gs.info.varying_outputs.slots |= BITFIELD64_BIT(slot);
      gs.info.varying_outputs.bases[slot] = i;
      gs.info.varying_outputs.components[slot] = 0xf;
   }
   gs_fs.info.varying_inputs.slots = BITFIELD64_BIT(VARYING_SLOT_VAR0);
   gs_fs.info.varying_inputs.bases[VARYING_SLOT_VAR0] = 0;
   gs_fs.info.varying_inputs.components[VARYING_SLOT_VAR0] = 0xf;
   gs_fs.info.varying_inputs.modes[VARYING_SLOT_VAR0] = INTERP_MODE_SMOOTH;
   const struct loong_shader_abi_stage gs_vs_stage = {
      .binary = &gs_vs,
      .kernel_entry = 0x100003000, /* >= LOONG_GPU_VA_BASE */
   };
   const struct loong_shader_abi_stage gs_stage = {
      .binary = &gs,
      .kernel_entry = 0x100004000, /* >= LOONG_GPU_VA_BASE */
   };
   const struct loong_shader_abi_stage gs_fs_stage = {
      .binary = &gs_fs,
      .kernel_entry = 0x100005000, /* >= LOONG_GPU_VA_BASE */
   };
   CHECK(loong_shader_abi_build_graphics(&gs_vs_stage, &gs_stage,
                                         &gs_fs_stage, NULL, 0, 0, &abi) &&
            abi.fragment_input.coefficient_count == 5 &&
            abi.gs_config.output_stride == 7 &&
            abi.gs_config.total_size == 225 &&
            abi.gs_config.attribute_count == 5 &&
            abi.fragment_attributes[0].attribute_id == 0,
         "five GS varying planes reserve the full coefficient and ring span");

   /* Layered geometry: one varying plus the special (layer) chunk.  The
    * hardware numbers pinned here are the GEOMETRY_STAGE_CONFIG of
    * dEQP-VK.geometry.layered.2d_array.64_64_4.render_to_all (pos_size=2,
    * total=129, attr=1, stride=4 with verts=24) and are the same for the 28-
    * and 50-declared render_different_content shapes, so the host window does
    * not follow the declared count once a special chunk is present.
    * lco_gs_plan_host_window derives stride 3 / total 97 / position_size 1 for
    * one varying and has no special-chunk term, which is why
    * lco_gs_plan_shape still refuses layer-writing stages. */
   const uint64_t saved_gs_vs_slots = gs_vs.info.varying_outputs.slots;
   const uint64_t saved_gs_slots = gs.info.varying_outputs.slots;
   gs.info.writes_layer = true;
   gs.info.writes_position = true;
   gs.info.gs_output_vertices = 24;
   gs_vs.info.varying_outputs.slots = BITFIELD64_BIT(VARYING_SLOT_VAR0);
   gs.info.varying_outputs.slots = BITFIELD64_BIT(VARYING_SLOT_VAR0);
   CHECK(loong_shader_abi_build_graphics(&gs_vs_stage, &gs_stage,
                                         &gs_fs_stage, NULL, 0, 0, &abi),
         "a layered geometry record builds");
   fprintf(stderr,
           "layered gs record: pos_size=%u stride=%u total=%u attr=%u\n",
           (unsigned)abi.gs_config.position_size,
           (unsigned)abi.gs_config.output_stride,
           (unsigned)abi.gs_config.total_size,
           (unsigned)abi.gs_config.attribute_count);
   CHECK(abi.gs_config.position_size == 2 &&
            abi.gs_config.output_stride == 4 &&
            abi.gs_config.total_size == 129 &&
            abi.gs_config.attribute_count == 1,
         "a layered one-varying record keeps the measured host window");
   gs.info.writes_layer = false;
   gs.info.gs_output_vertices = 4;
   gs_vs.info.varying_outputs.slots = saved_gs_vs_slots;
   gs.info.varying_outputs.slots = saved_gs_slots;

   const unsigned fifth_slot = VARYING_SLOT_VAR0 + 4;
   gs_vs.info.varying_outputs.slots &= ~BITFIELD64_BIT(fifth_slot);
   gs.info.varying_outputs.slots &= ~BITFIELD64_BIT(fifth_slot);
   CHECK(loong_shader_abi_build_graphics(&gs_vs_stage, &gs_stage,
                                         &gs_fs_stage, NULL, 0, 0, &abi) &&
            abi.fragment_input.coefficient_count == 5 &&
            abi.gs_config.output_stride == 6 &&
            abi.gs_config.total_size == 193 &&
            abi.gs_config.attribute_count == 4,
         "four GS varying planes initialize the complete coefficient span");

   /* The compiler's record plan owns the four GEOMETRY_STAGE_CONFIG numbers
    * when its info says so: the host programs them instead of recomputing
    * them, because the record's channum and these fields are one decision.
    * The values below are deliberately ones no formula produces, so the flag
    * is the only thing they can come from. */
   gs.info.gs_record.valid = true;
   gs.info.gs_record.plan = true;
   gs.info.gs_record.window = 64;
   gs.info.gs_record.total_size = 65;
   gs.info.gs_record.stride = 2;
   gs.info.gs_record.position_size = 1;
   gs.info.gs_record.attribute_count = 1;
   gs.info.gs_record.threads = 7;
   CHECK(loong_shader_abi_build_graphics(&gs_vs_stage, &gs_stage,
                                         &gs_fs_stage, NULL, 0, 0, &abi) &&
            abi.gs_config.total_size == 65 &&
            abi.gs_config.output_stride == 2 &&
            abi.gs_config.attribute_count == 1 &&
            abi.gs_config.position_size == 1 &&
            abi.gs_config.maximum_threads == 7,
         "the compiler publishes both layout and scheduling to the shared ABI");
   const unsigned saved_input_window = gs_vs.info.export_channels;
   gs_vs.info.export_channels = 20;
   CHECK(loong_shader_abi_build_graphics(&gs_vs_stage, &gs_stage,
                                         &gs_fs_stage, NULL, 0, 0, &abi) &&
            abi.ds_config.total_size == 20 &&
            abi.ds_config.attribute_count == 5,
         "the domain record follows the compiled SIO0 window, including payloads");
   gs_vs.info.export_channels = saved_input_window;
   gs.info.gs_record.valid = false;
   gs.info.gs_record.plan = false;

   /* The coverage export is what arms Sample Mask Output: the compiler's own
    * report makes the hardware take the per-sample mask from the shader's
    * export.  It keeps the compiler's own fragment-input window and the
    * ordinary 16-VGPR floor; a 0x20 coverage window belongs to a layout
    * compiled with one, and forcing it onto an ordinary-window shader corrupts
    * the coordinate stream. */
   fs.info.uses_sample_mask = true;
   fs.info.exports_coverage = true;
   fs.info.num_vgprs = 4;
   fs.info.fragment_output_slots = 1;
   fs.info.export_channels = 3;
   CHECK(loong_shader_abi_build_graphics(&vs_stage, NULL, &fs_stage, NULL, 0, 0, &abi) &&
            abi.ps.vgpr_size == 16 /* the ordinary fragment VGPR floor */ &&
            abi.ps.vgpr_initial_count == 15 &&
            abi.fragment_input.sample_mask_output &&
            abi.fragment_input.input_address == fs.info.ps_input_addr &&
            abi.fragment_input.input_enable == fs.info.ps_input_ena,
         "a fragment shader that exports coverage arms Sample Mask Output and keeps its own input window");
   /* A four-channel attachment (RGBA32F) exports four channels and no
    * coverage channel.  A "2 * slots + 1" channel count cannot tell the two
    * apart: it takes an RGBA32F export for a coverage shader and misses a real
    * coverage export.  The flag separates them; without it a masked per-sample
    * draw into an RGBA32F 4x surface writes nothing. */
   fs.info.exports_coverage = false;
   fs.info.export_channels = 4;
   CHECK(loong_shader_abi_build_graphics(&vs_stage, NULL, &fs_stage, NULL, 0, 0, &abi) &&
            !abi.fragment_input.sample_mask_output,
         "a four-channel attachment without a coverage export keeps Sample Mask Output clear");
   fs.info.export_channels = 3;
   fs.info.exports_coverage = true;
   /* A fragment shader reading gl_FrontFacing gets the face stream after the
    * position tuple; the input window is nonzero in its high nibble.  The
    * count is 17 (v0..v16), not the ordinary 16-register floor. */
   fs.info.uses_front_face = true;
   fs.info.ps_input_addr = 0x100;
   fs.info.num_vgprs = 4;
   CHECK(loong_shader_abi_build_graphics(&vs_stage, NULL, &fs_stage, NULL, 0, 0, &abi) &&
            abi.ps.vgpr_size == 20 && abi.ps.vgpr_initial_count == 15,
         "a front-facing fragment shader reserves the v16 face slot, rounded "
         "to four VGPRs (U-7)");
   /* The face minimum is overridable; an unset variable keeps the shipped 17,
    * which is what the front-facing stream counts. */
   setenv("LOONG_FS_FACE_VGPRS", "20", 1);
   CHECK(loong_shader_abi_build_graphics(&vs_stage, NULL, &fs_stage, NULL, 0, 0, &abi) &&
            abi.ps.vgpr_size == 20,
         "the U-7 probe can request a four-aligned face minimum");
   setenv("LOONG_FS_FACE_VGPRS", "16", 1);
   CHECK(loong_shader_abi_build_graphics(&vs_stage, NULL, &fs_stage, NULL, 0, 0, &abi) &&
            abi.ps.vgpr_size == 16,
         "the U-7 probe can lower the face minimum below the slot");
   unsetenv("LOONG_FS_FACE_VGPRS");
   fs.info.uses_front_face = false;
   fs.info.ps_input_addr = 0;
   fs.info.num_vgprs = 17;
   CHECK(loong_shader_abi_build_graphics(&vs_stage, NULL, &fs_stage, NULL, 0, 0, &abi) &&
            abi.ps.vgpr_size == 20,
         "fragment Shader Info rounds allocation to four-VGPR groups");
   fs.info.num_vgprs = LCO_ABI_VISIBLE_VGPR_COUNT;
   fs.info.fragment_output_slots = 0;
   fs.info.export_channels = 0;

   struct loong_cmd_draw_state state;
   loong_cmd_draw_state_init(&state);
   const struct LG200_FRAGMENT_ATTRIBUTE_MAP_ENTRY stale = {
      .attribute_id = 7,
      .sprite_texture = true,
   };
   CHECK(loong_cmd_set_fragment_attribute(&state, 2, &stale) &&
            loong_shader_abi_set_draw_state(&state, &abi) &&
            state.words[316] == UINT32_C(0x00010000) &&
            state.words[317] == 0 &&
            state.words[318] == 0,
         "shader ABI writes active mappings and clears stale inactive entries");

   /* The Shader Info records are a second address surface: the hardware takes
    * the kernel entry for instruction fetches, so a sub-VA-base entry (zero
    * included) is an unmapped address and loong_shader_abi_set_draw_state()
    * has to refuse the draw.  The stages below therefore carry real
    * (>= LOONG_GPU_VA_BASE) kernel entries. */
   {
      struct loong_graphics_shader_abi bad_abi = abi;
      bad_abi.ps.kernel_entry = 0;
      CHECK(!loong_shader_abi_set_draw_state(&state, &bad_abi),
            "the draw-state audit refuses a Shader Info record with a zero kernel entry");
   }

   vs.info.num_sgprs = LCO_ABI_ORDINARY_SGPR_COUNT + 1;
   CHECK(!loong_shader_abi_build_graphics(&vs_stage, NULL, &fs_stage, NULL, 0, 0, &abi),
         "Shader Info rejects s102 as an ordinary graphics SGPR");
   vs.info.num_sgprs = LCO_ABI_ORDINARY_SGPR_COUNT;
   fs.info.num_vgprs = LCO_ABI_VISIBLE_VGPR_COUNT + 1;
   CHECK(!loong_shader_abi_build_graphics(&vs_stage, NULL, &fs_stage, NULL, 0, 0, &abi),
         "Shader Info rejects v256 outside the visible graphics VGPR file");

   fs.info.num_vgprs = LCO_ABI_VISIBLE_VGPR_COUNT;
   fs.info.varying_inputs.bases[VARYING_SLOT_VAR1] = 32;
   CHECK(!loong_shader_abi_build_graphics(&vs_stage, NULL, &fs_stage, NULL, 0, 0, &abi),
         "fragment linkage rejects attribute IDs outside the 32-entry map");
}

int
main(void)
{
   CHECK(LOONG_CS_IP_GFX == 0 && LOONG_CS_IP_COMPUTE == 1 &&
            LOONG_CS_IP_DMA == 2,
         "winsys keeps graphics, compute, and DMA IP identities distinct");
   test_depth_stencil();
   test_stencil_operation_table();
   test_blend_factor_table();
   test_blend_functions_and_logic();
   test_blend_validation();
   test_shader_resource_bounds();

   if (failures)
      fprintf(stderr, "%u loong pipeline ABI test(s) failed\n", failures);
   return failures ? 1 : 0;
}
