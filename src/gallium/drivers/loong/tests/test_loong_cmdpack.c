/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

/* Command-packing subsystem tests (gallium_review_02 Phase 3 item 5): the
 * 528-dword draw-state encoder and the descriptor records it embeds, driven
 * without a context, a screen or a GPU.  Split out of the monolithic suite so
 * a packing change runs only the packing checks. */

#include "loonggpu/common/loong_cmd.h"
#include "loonggpu/common/loong_descriptor.h"
#include "loonggpu/common/loong_pipeline_abi.h"
#include "loonggpu/common/loong_shader_abi.h"
#include "loong_shader_cache.h"
#include "loong_state.h"
#include "loong_draw.h"
#include "loong_resource.h"
#include "loong_test_mock.h"

#include "util/u_math.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static bool
test_address_contains(void *data, uint64_t address, uint64_t size)
{
   (void)data;
   const uint64_t base = UINT64_C(0x100000000), length = UINT64_C(0x100000000);
   return address >= base && address - base < length &&
          size <= length - (address - base);
}
static const struct loong_address_space test_space = {test_address_contains, NULL};

static void
test_command_packing(void)
{
   struct loong_cmd_draw_state state;
   loong_cmd_draw_state_init(&state);

   const struct LG200_DRAW_INFO draw = {
      .primitive_type = LG200_PRIMITIVE_TYPE_TRIANGLE_LIST,
      .count = 3,
      .instance_count = 1,
      .vertices_per_patch = 3,
   };
   const struct LG200_PIPE_ENABLES pipe = {
      .front_ccw = true,
      .fixed_point_size_enable = true,
      .raster_scan = 1,
   };
   const struct loong_viewport_abi viewport_abi = {
      .scale = {2.0f, 2.0f, 0.5f},
      .translate = {2.0f, 2.0f, 0.5f},
      .scissor_max_x = 4,
      .scissor_max_y = 4,
      .depth_max = 1.0f,
   };
   struct LG200_VIEWPORT viewport;
   struct LG200_GUARDBAND guardband;
   const struct LG200_LINE_RASTER line = {
      .stipple_pattern = 0xffff,
      .point_size_quarter_pixels = 4,
      .line_width_quarter_pixels = 4,
   };
   const struct LG200_BLEND_RT blend = {
      .color_mask = 0xf,
   };
   const struct LG200_COLOR_BUFFER color = {
      .base = UINT64_C(0x100060000),
      .tiling_mode = 2,
      .swizzle = 0x688,
      .width = 4,
      .height = 4,
      .depth = 1,
      .pitch = 64,
      .alignment = 6,
   };
   const struct LG200_FRAGMENT_OUTPUT_CONFIG fragment_output = {
      .mrt_format = 9,
   };
   const struct lco_binary vs_binary = {
      .code_size = 104,
      .status = LCO_SUCCESS,
      .info = {
         .stage = MESA_SHADER_VERTEX,
         .export_channels = 4,
      },
   };
   const struct lco_binary fs_binary = {
      .code_size = 128,
      .status = LCO_SUCCESS,
      .info = {
         .stage = MESA_SHADER_FRAGMENT,
         .ps_input_addr = 0xf077,
         .ps_input_ena = 0x20,
      },
   };
   const struct loong_shader_abi_stage vs_stage = {
      .binary = &vs_binary,
      .kernel_entry = UINT64_C(0x10006c000),
      .roots = {
         .rw_buffer = UINT64_C(0x100035620),
         .const_buffer = UINT64_C(0x100020000),
         .constant = UINT64_C(0x100020000),
         .resource_sampler_descriptors = UINT64_C(0x100020200),
         .attributes = UINT64_C(0x100035610),
      },
   };
   const struct loong_shader_abi_stage fs_stage = {
      .binary = &fs_binary,
      .kernel_entry = UINT64_C(0x100070000),
      .roots = {
         .rw_buffer = UINT64_C(0x100035620),
         .const_buffer = UINT64_C(0x100023800),
         .constant = UINT64_C(0x100023800),
         .resource_sampler_descriptors = UINT64_C(0x100023a00),
      },
   };
   struct loong_graphics_shader_abi shader_abi;

   CHECK(loong_pipeline_abi_build_viewport(&viewport_abi, &viewport,
                                           &guardband) &&
            loong_shader_abi_build_graphics(&vs_stage, NULL, &fs_stage, NULL, 0, 0,
                                         &shader_abi) &&
            loong_cmd_set_draw_info(&state, &draw) &&
            loong_cmd_set_pipe_enables(&state, &pipe) &&
            loong_cmd_set_viewport(&state, 0, &viewport) &&
            loong_cmd_set_guardband(&state, &guardband) &&
            loong_cmd_set_line_raster(&state, &line) &&
            loong_cmd_set_blend_rt(&state, 0, &blend) &&
            loong_cmd_set_color_buffer(&state, 0, &color) &&
            loong_cmd_set_fragment_output(&state, &fragment_output) &&
            loong_shader_abi_set_draw_state(&state, &shader_abi),
         "pack reviewed LG200 draw-state fields");
   CHECK(state.words[0] == 0x00000400 && state.words[1] == 3 &&
            state.words[2] == 1 && state.words[3] == 3,
         "draw info matches the captured triangle payload");
   static const struct {
      enum mesa_prim mesa;
      enum LG200_PRIMITIVE_TYPE hardware;
   } primitive_types[] = {
      {MESA_PRIM_POINTS, LG200_PRIMITIVE_TYPE_POINT_LIST},
      {MESA_PRIM_LINES, LG200_PRIMITIVE_TYPE_LINE_LIST},
      {MESA_PRIM_LINE_LOOP, LG200_PRIMITIVE_TYPE_LINE_LOOP},
      {MESA_PRIM_LINE_STRIP, LG200_PRIMITIVE_TYPE_LINE_STRIP},
      {MESA_PRIM_TRIANGLES, LG200_PRIMITIVE_TYPE_TRIANGLE_LIST},
      {MESA_PRIM_TRIANGLE_STRIP, LG200_PRIMITIVE_TYPE_TRIANGLE_STRIP},
      {MESA_PRIM_TRIANGLE_FAN, LG200_PRIMITIVE_TYPE_TRIANGLE_FAN},
      {MESA_PRIM_QUADS, LG200_PRIMITIVE_TYPE_QUAD_LIST},
      {MESA_PRIM_QUAD_STRIP, LG200_PRIMITIVE_TYPE_QUAD_STRIP},
      {MESA_PRIM_POLYGON, LG200_PRIMITIVE_TYPE_POLYGON},
      {MESA_PRIM_LINES_ADJACENCY,
       LG200_PRIMITIVE_TYPE_LINE_LIST_ADJACENCY},
      {MESA_PRIM_LINE_STRIP_ADJACENCY,
       LG200_PRIMITIVE_TYPE_LINE_STRIP_ADJACENCY},
      {MESA_PRIM_TRIANGLES_ADJACENCY,
       LG200_PRIMITIVE_TYPE_TRIANGLE_LIST_ADJACENCY},
      {MESA_PRIM_TRIANGLE_STRIP_ADJACENCY,
       LG200_PRIMITIVE_TYPE_TRIANGLE_STRIP_ADJACENCY},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(primitive_types); i++) {
      enum LG200_PRIMITIVE_TYPE hardware = 0;
      CHECK(loong_pipeline_abi_primitive_type(primitive_types[i].mesa,
                                              &hardware) &&
               hardware == primitive_types[i].hardware,
            "map a reviewed Mesa primitive to the LG200 draw ABI");
   }
   uint32_t topology_words[LG200_DRAW_INFO_WORDS];
   struct LG200_DRAW_INFO topology_draw = draw;
   struct LG200_DRAW_INFO topology_roundtrip = {0};
   topology_draw.count = 4;
   topology_draw.primitive_type = LG200_PRIMITIVE_TYPE_TRIANGLE_STRIP;
   CHECK(LG200_DRAW_INFO_pack(topology_words, &topology_draw) &&
            topology_words[0] == 0x00000500 &&
            LG200_DRAW_INFO_unpack(topology_words, &topology_roundtrip) &&
            topology_roundtrip.primitive_type ==
               LG200_PRIMITIVE_TYPE_TRIANGLE_STRIP,
         "triangle-strip topology round-trips through the packet codec");
   topology_draw.primitive_type = LG200_PRIMITIVE_TYPE_TRIANGLE_FAN;
   CHECK(LG200_DRAW_INFO_pack(topology_words, &topology_draw) &&
            topology_words[0] == 0x00000600 &&
            LG200_DRAW_INFO_unpack(topology_words, &topology_roundtrip) &&
            topology_roundtrip.primitive_type ==
               LG200_PRIMITIVE_TYPE_TRIANGLE_FAN,
         "triangle-fan topology round-trips through the packet codec");
   topology_draw.index_size = LG200_INDEX_SIZE_16_BITS;
   CHECK(LG200_DRAW_INFO_pack(topology_words, &topology_draw) &&
            topology_words[0] == 0x00000602 &&
            LG200_DRAW_INFO_unpack(topology_words, &topology_roundtrip) &&
            topology_roundtrip.index_size == LG200_INDEX_SIZE_16_BITS,
         "U16 index size round-trips as the verified value 2");
   topology_draw.index_size = LG200_INDEX_SIZE_32_BITS;
   CHECK(LG200_DRAW_INFO_pack(topology_words, &topology_draw) &&
            topology_words[0] == 0x00000604 &&
            LG200_DRAW_INFO_unpack(topology_words, &topology_roundtrip) &&
            topology_roundtrip.index_size == LG200_INDEX_SIZE_32_BITS,
         "U32 index size round-trips as the verified value 4");
   CHECK(state.words[12] == 0x04000100 &&
            state.words[13] == 0x00100000,
         "pipe enables match the captured triangle payload");
   struct LG200_PIPE_ENABLES clip_pipe = pipe;
   struct LG200_PIPE_ENABLES clip_pipe_roundtrip = {0};
   uint32_t clip_pipe_words[LG200_PIPE_ENABLES_WORDS];
   clip_pipe.clip_plane_enable = 0xa5;
   CHECK(LG200_PIPE_ENABLES_pack(clip_pipe_words, &clip_pipe) &&
            clip_pipe_words[1] == 0x001000a5 &&
            LG200_PIPE_ENABLES_unpack(clip_pipe_words,
                                      &clip_pipe_roundtrip) &&
            clip_pipe_roundtrip.clip_plane_enable == 0xa5,
         "clip-plane enable mask round-trips through the LG200 pipe state");
   CHECK(state.words[18] == 0x40000000 &&
            state.words[21] == 0x40000000 &&
            state.words[22] == 0x3f000000 &&
            state.words[24] == 0x00040000 &&
            state.words[25] == 0x00040000 &&
            state.words[27] == 0x3f800000 &&
            state.words[194] == 0x45fff400 &&
            state.words[197] == 0x45fff400 &&
            state.words[199] == 0xffff &&
            state.words[200] == 0x00040004 &&
            state.words[208] == 0x78000000,
         "viewport, guardband, line, and color-mask state match capture");
   CHECK(state.words[220] == 0x00060000 && state.words[221] == 1 &&
            state.words[222] == 0x06882000 &&
            state.words[223] == 0x00040004 &&
            state.words[224] == 0x00400001 &&
            state.words[226] == 0x00000060,
         "RGBA8 color-buffer descriptor matches the captured payload");
   CHECK(state.words[304] == 0x24 && state.words[310] == 0 &&
            state.words[311] == 0x404 &&
            state.words[332] == 0x0020f077 && state.words[334] == 9,
         "shader and fragment-input config match the captured payload");
   /* Input Instance ID is bit 2, enabled only when consumed by the VS.
    * Keep both cases: the non-instanced fixture above must leave it clear. */
   struct lco_binary instanced_binary = vs_binary;
   instanced_binary.info.uses_instance_id = true;
   struct loong_shader_abi_stage instanced_stage = vs_stage;
   instanced_stage.binary = &instanced_binary;
   struct loong_graphics_shader_abi instanced_abi;
   struct loong_cmd_draw_state instanced_state;
   loong_cmd_draw_state_init(&instanced_state);
   CHECK(loong_shader_abi_build_graphics(&instanced_stage, NULL, &fs_stage,
                                        NULL, 0, 0, &instanced_abi) &&
         loong_shader_abi_set_draw_state(&instanced_state, &instanced_abi) &&
         instanced_state.words[310] == 4 &&
         instanced_state.words[311] == state.words[311],
         "instance input changes only the declared DS input field");
   CHECK(state.words[384] == 0x00000810 &&
            state.words[385] == 0x00680403 &&
            state.words[388] == 0x0006c000 && state.words[389] == 1 &&
            state.words[392] == 0x00035620 && state.words[393] == 1 &&
            state.words[394] == 0x00020000 && state.words[395] == 1 &&
            state.words[398] == 0x00020200 && state.words[399] == 1 &&
            state.words[400] == 0x00035610 && state.words[401] == 1 &&
            state.words[456] == 0x00001010 &&
            state.words[457] == 0x00800f05 &&
            state.words[460] == 0x00070000 && state.words[461] == 1 &&
            state.words[464] == 0x00035620 && state.words[465] == 1 &&
            state.words[466] == 0x00023800 && state.words[467] == 1 &&
            state.words[470] == 0x00023a00 && state.words[471] == 1,
         "complete DS-as-VS and PS launch records match the capture");

   struct lco_binary edge_vs_binary = vs_binary;
   edge_vs_binary.info.export_channels = 12;
   edge_vs_binary.info.writes_edge_flag = true;
   edge_vs_binary.info.varying_outputs.slots =
      BITFIELD64_BIT(VARYING_SLOT_VAR0);
   edge_vs_binary.info.varying_outputs.components[VARYING_SLOT_VAR0] = 0xf;
   struct loong_shader_abi_stage edge_vs_stage = vs_stage;
   edge_vs_stage.binary = &edge_vs_binary;
   struct loong_graphics_shader_abi edge_abi;
   struct loong_cmd_draw_state edge_state;
   loong_cmd_draw_state_init(&edge_state);
   CHECK(loong_shader_abi_build_graphics(&edge_vs_stage, NULL, &fs_stage, NULL, 0, 0,
                                         &edge_abi) &&
            edge_abi.ds_config.output_edge_flag &&
            edge_abi.ds_config.position_size == 8 &&
            edge_abi.ds_config.total_size == 12 &&
            edge_abi.ds_config.attribute_count == 1 &&
            loong_shader_abi_set_draw_state(&edge_state, &edge_abi) &&
            edge_state.words[310] == 0x100 &&
            edge_state.words[311] == 0x00010c08,
         "edge flag uses the complete LG200 DS-as-VS stage config");

   struct lco_binary clip_vs_binary = vs_binary;
   clip_vs_binary.info.export_channels = 16;
   clip_vs_binary.info.clip_distance_count = 8;
   struct loong_shader_abi_stage clip_vs_stage = vs_stage;
   clip_vs_stage.binary = &clip_vs_binary;
   struct loong_graphics_shader_abi clip_abi;
   struct loong_cmd_draw_state clip_state;
   loong_cmd_draw_state_init(&clip_state);
   CHECK(loong_shader_abi_build_graphics(&clip_vs_stage, NULL, &fs_stage, NULL, 0, 0,
                                         &clip_abi) &&
            clip_abi.ds_config.output_clip_distance_count == 8 &&
            clip_abi.ds_config.position_size == 16 &&
            clip_abi.ds_config.total_size == 16 &&
            clip_abi.ds_config.attribute_count == 0 &&
            loong_shader_abi_set_draw_state(&clip_state, &clip_abi) &&
            clip_state.words[310] == 0x80 &&
            clip_state.words[311] == 0x00001010,
         "clip distances use the native LG200 DS position payload");

   struct lco_binary linked_clip_vs_binary = clip_vs_binary;
   linked_clip_vs_binary.info.export_channels = 32;
   linked_clip_vs_binary.info.varying_outputs.slots =
      BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST0) |
      BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST1) |
      BITFIELD64_BIT(VARYING_SLOT_VAR0);
   linked_clip_vs_binary.info.varying_outputs
      .bases[VARYING_SLOT_CLIP_DIST1] = 1;
   linked_clip_vs_binary.info.varying_outputs.bases[VARYING_SLOT_VAR0] = 2;
   linked_clip_vs_binary.info.varying_outputs
      .components[VARYING_SLOT_CLIP_DIST0] = 0xf;
   linked_clip_vs_binary.info.varying_outputs
      .components[VARYING_SLOT_CLIP_DIST1] = 0xf;
   linked_clip_vs_binary.info.varying_outputs.components[VARYING_SLOT_VAR0] =
      0xf;
   struct lco_binary linked_clip_fs_binary = fs_binary;
   linked_clip_fs_binary.info.varying_inputs =
      linked_clip_vs_binary.info.varying_outputs;
   struct loong_shader_abi_stage linked_clip_vs_stage = vs_stage;
   linked_clip_vs_stage.binary = &linked_clip_vs_binary;
   struct loong_shader_abi_stage linked_clip_fs_stage = fs_stage;
   linked_clip_fs_stage.binary = &linked_clip_fs_binary;
   struct loong_graphics_shader_abi linked_clip_abi;
   CHECK(loong_shader_abi_build_graphics(&linked_clip_vs_stage, NULL, &linked_clip_fs_stage, NULL, 0, 0,
                                         &linked_clip_abi) &&
            linked_clip_abi.ds_config.position_size == 16 &&
            linked_clip_abi.ds_config.total_size == 32 &&
            linked_clip_abi.ds_config.attribute_count == 3 &&
            linked_clip_abi.fragment_attributes[0].attribute_id == 0 &&
            linked_clip_abi.fragment_attributes[1].attribute_id == 1 &&
            linked_clip_abi.fragment_attributes[2].attribute_id == 2,
         "clip-distance varying padding does not inflate the DS attribute count");

   struct lco_binary discard_fs_binary = fs_binary;
   discard_fs_binary.info.uses_discard = true;
   struct loong_shader_abi_stage discard_fs_stage = fs_stage;
   discard_fs_stage.binary = &discard_fs_binary;
   struct loong_graphics_shader_abi discard_abi;
   struct loong_cmd_draw_state discard_state;
   loong_cmd_draw_state_init(&discard_state);
   CHECK(loong_shader_abi_build_graphics(&vs_stage, NULL, &discard_fs_stage, NULL, 0, 0,
                                         &discard_abi) &&
            discard_abi.fragment_input.vmask_output &&
            loong_shader_abi_set_draw_state(&discard_state, &discard_abi) &&
            discard_state.words[333] == 0x8,
         "fragment discard enables LG200 VMask output consumption");

   struct lco_binary point_fs_binary = fs_binary;
   point_fs_binary.info.varying_inputs.slots =
      BITFIELD64_BIT(VARYING_SLOT_PNTC) |
      BITFIELD64_BIT(VARYING_SLOT_VAR0);
   point_fs_binary.info.varying_inputs.components[VARYING_SLOT_PNTC] = 0x3;
   point_fs_binary.info.varying_inputs.bases[VARYING_SLOT_VAR0] = 1;
   point_fs_binary.info.varying_inputs.components[VARYING_SLOT_VAR0] = 0xf;
   point_fs_binary.info.varying_inputs.modes[VARYING_SLOT_PNTC] =
      INTERP_MODE_SMOOTH;
   point_fs_binary.info.varying_inputs.modes[VARYING_SLOT_VAR0] =
      INTERP_MODE_SMOOTH;
   point_fs_binary.info.ps_input_addr = 0xf077;
   point_fs_binary.info.ps_input_ena = 0x2;
   struct lco_binary point_vs_binary = vs_binary;
   point_vs_binary.info.writes_position = true;
   point_vs_binary.info.export_channels = 12;
   point_vs_binary.info.varying_outputs.slots =
      BITFIELD64_BIT(VARYING_SLOT_VAR0);
   point_vs_binary.info.varying_outputs.bases[VARYING_SLOT_VAR0] = 1;
   point_vs_binary.info.varying_outputs.components[VARYING_SLOT_VAR0] = 0xf;
   point_vs_binary.info.varying_outputs.modes[VARYING_SLOT_VAR0] =
      INTERP_MODE_SMOOTH;
   struct loong_shader_abi_stage point_vs_stage = vs_stage;
   point_vs_stage.binary = &point_vs_binary;
   struct loong_shader_abi_stage point_fs_stage = fs_stage;
   point_fs_stage.binary = &point_fs_binary;
   struct loong_graphics_shader_abi point_abi;
   struct loong_cmd_draw_state point_state;
   loong_cmd_draw_state_init(&point_state);
   CHECK(loong_shader_abi_validate_graphics_link(
            &point_vs_binary.info, &point_fs_binary.info, NULL, 0) &&
            loong_shader_abi_build_graphics(&point_vs_stage, NULL, &point_fs_stage, NULL, 0, 0, &point_abi) &&
            point_abi.fragment_attributes[0].sprite_texture &&
            point_abi.fragment_attributes[1].attribute_id == 1 &&
            !point_abi.fragment_attributes[1].sprite_texture &&
            point_abi.fragment_input.coefficient_count == 2 &&
            loong_shader_abi_set_draw_state(&point_state, &point_abi) &&
            (point_state.words[316] & 0xffff) == 0x40,
         "point coordinates link as a generated LG200 fragment attribute");

   const struct LG200_FRAGMENT_ATTRIBUTE_MAP_ENTRY fragment_attribute = {
      .attribute_id = 2,
      .sprite_texture = true,
   };
   CHECK(loong_cmd_set_fragment_attribute(&state, 1, &fragment_attribute) &&
            state.words[316] == UINT32_C(0x00420000),
         "pack a reviewed 16-bit fragment attribute-map entry");

   uint32_t ib[LOONG_FULL_STATE_IB_DWORDS];
   size_t ib_dwords = 0;
   CHECK(loong_cmd_emit_full_state(&state, ib, ARRAY_SIZE(ib), &ib_dwords) &&
            ib_dwords == LOONG_FULL_STATE_IB_DWORDS,
         "emit bounded full-state IB envelope");
   CHECK(ib[0] == 0x00000f04 && ib[1] == 10 &&
            ib[2] == 0x20000001 &&
            memcmp(&ib[3], state.words, sizeof(state.words)) == 0 &&
            ib[515] == 3 && ib[516] == 0x00000f05,
         "full-state envelope matches the captured packet contract");
   uint32_t variant_terminator[LG200_STATE_TERMINATOR_WORDS];
   const struct LG200_STATE_TERMINATOR terminator = {
      .variant_flags = 1,
   };
   CHECK(LG200_STATE_TERMINATOR_pack(variant_terminator, &terminator) &&
            variant_terminator[0] == 0x00000103,
         "state terminator preserves the observed variant flag");
   bool zero_tail = true;
   for (unsigned i = 517; i < ARRAY_SIZE(ib); i++)
      zero_tail &= ib[i] == 0;
   CHECK(zero_tail, "full-state envelope padding is deterministic");
   CHECK(loong_cmd_prepend_border_table_preamble(
            ib, ARRAY_SIZE(ib), &ib_dwords, LOONG_BORDER_TABLE_ADDRESS) &&
            ib_dwords == LOONG_FULL_STATE_IB_DWORDS &&
            ib[0] == UINT32_C(0x000000a1) &&
            ib[1] == UINT32_C(0x001a8000) && ib[2] == 8 &&
            ib[3] == UINT32_C(0x00000f05) && ib[4] == 0 && ib[5] == 0 &&
            ib[6] == UINT32_C(0x00000f04) &&
            ib[521] == UINT32_C(0x00000003) &&
            ib[522] == UINT32_C(0x00000f05) && ib[527] == 0,
         "first-submit preamble programs the captured fixed border-table base");

   /* The packet carries an address, including both halves; it does not
    * select a hard-coded singleton. Rebuild a fresh envelope for each VA. */
   const uint64_t border_addresses[] = {
      UINT64_C(0x04004000), UINT64_C(0x123456000),
   };
   for (unsigned i = 0; i < ARRAY_SIZE(border_addresses); ++i) {
      CHECK(loong_cmd_emit_full_state(&state, ib, ARRAY_SIZE(ib), &ib_dwords) &&
            loong_cmd_prepend_border_table_preamble(
               ib, ARRAY_SIZE(ib), &ib_dwords, border_addresses[i]) &&
            ib[0] == 0xa1 && ib[1] == (uint32_t)border_addresses[i] &&
            ib[2] == (uint32_t)(border_addresses[i] >> 32) &&
            memcmp(&ib[9], state.words, sizeof(state.words)) == 0,
            "relocated border preamble preserves address and following state");
   }

   uint32_t query_ib[LOONG_FULL_STATE_IB_DWORDS + 4];
   memcpy(query_ib, ib, sizeof(ib));
   const uint64_t query_address = UINT64_C(0x0000000123456000);
   const struct loong_draw_query samples = {0x4000, query_address, true, true};
   CHECK(!loong_cmd_embed_queries(query_ib, ARRAY_SIZE(query_ib) - 1, &ib_dwords,
                               &samples, 1) &&
            ib_dwords == LOONG_FULL_STATE_IB_DWORDS &&
            memcmp(query_ib, ib, sizeof(ib)) == 0,
         "insufficient query space preserves the complete original envelope");
   CHECK(loong_cmd_embed_queries(query_ib, ARRAY_SIZE(query_ib), &ib_dwords,
                              &samples, 1) &&
            ib_dwords == ARRAY_SIZE(query_ib) &&
            memcmp(query_ib, ib, LOONG_BORDER_TABLE_PREAMBLE_DWORDS * 4) == 0 &&
            query_ib[6] == 0x0040000d && query_ib[7] == 0xf04 &&
            query_ib[522] == 3 && query_ib[523] == 0x0040000c &&
            query_ib[524] == 0x23456000 && query_ib[525] == 1 &&
            query_ib[526] == 0xf05,
         "query packets surround the draw after the border-table preamble");

   uint32_t both_ib[LOONG_FULL_STATE_IB_DWORDS + 8];
   memcpy(both_ib, ib, sizeof(ib));
   ib_dwords = LOONG_FULL_STATE_IB_DWORDS;
   const struct loong_draw_query both[] = {
      {0x400000, query_address, true, true}, {0x2000, query_address + 8, true, true},
   };
   CHECK(loong_cmd_embed_queries(both_ib, ARRAY_SIZE(both_ib), &ib_dwords, both, ARRAY_SIZE(both)) &&
         ib_dwords == ARRAY_SIZE(both_ib) && both_ib[6] == 0x4000000d && both_ib[7] == 0x0020000d &&
         both_ib[523] == 3 && both_ib[524] == 0x4000000c && both_ib[525] == 0x23456000 &&
         both_ib[526] == 1 && both_ib[527] == 0x0020000c && both_ib[528] == 0x23456008 &&
         both_ib[529] == 1 && both_ib[530] == 0xf05,
         "sample and generated primitive queries surround the same draw with distinct writebacks");

   struct LG200_DRAW_INFO invalid = draw;
   invalid.primitive_type = 16;
   CHECK(!loong_cmd_set_draw_info(&state, &invalid),
         "command packer rejects an overflowing field");
   CHECK(!loong_cmd_set_color_buffer(&state, 8, &color) &&
            !loong_cmd_set_viewport(&state, 16, &viewport) &&
            !loong_cmd_set_blend_rt(&state, 8, &blend) &&
            !loong_cmd_set_fragment_attribute(&state, 32,
                                              &fragment_attribute) &&
            !loong_cmd_set_shader_info(
               &state, (enum loong_shader_slot)99, &shader_abi.ds),
         "command packer rejects invalid array and stage selectors");

   struct loong_viewport_abi invalid_viewport = viewport_abi;
   invalid_viewport.scissor_min_x = invalid_viewport.scissor_max_x + 1;
   CHECK(!loong_pipeline_abi_build_viewport(&invalid_viewport, &viewport,
                                            &guardband),
         "viewport ABI rejects inverted scissor bounds");

   struct lco_binary oversized_vs = vs_binary;
   oversized_vs.info.num_sgprs = 256;
   struct loong_shader_abi_stage invalid_stage = vs_stage;
   invalid_stage.binary = &oversized_vs;
   CHECK(!loong_shader_abi_build_graphics(&invalid_stage, NULL, &fs_stage, NULL, 0, 0,
                                          &shader_abi),
         "shader ABI rejects resource counts outside the packet fields");

   struct lco_binary oversized_fs = fs_binary;
   oversized_fs.info.varying_inputs.slots = BITFIELD64_BIT(VARYING_SLOT_VAR0);
   oversized_fs.info.varying_inputs.components[VARYING_SLOT_VAR0] = 1;
   oversized_fs.info.varying_inputs.bases[VARYING_SLOT_VAR0] = 63;
   invalid_stage = fs_stage;
   invalid_stage.binary = &oversized_fs;
   CHECK(!loong_shader_abi_build_graphics(&vs_stage, NULL, &invalid_stage, NULL, 0, 0,
                                          &shader_abi),
         "shader ABI rejects interpolation counts outside the packet field");
}

/* The write log (loong_cmd.h): the block is the shadow, every write compares
 * the dword it stores and logs the change, and the emitter turns the log into
 * windows.  These checks pin the four properties correctness rests on: the
 * first record re-establishes the whole block, a delta replays to exactly the
 * block the draw was built from, a field rewritten with its current value is
 * free, and an overflowed log falls back to the block instead of losing a
 * write. */
static void
test_state_write_log(void)
{
   struct loong_cmd_draw_state state;
   loong_cmd_draw_state_init(&state);

   const struct LG200_DRAW_INFO draw = {
      .primitive_type = LG200_PRIMITIVE_TYPE_TRIANGLE_LIST,
      .count = 3,
      .instance_count = 1,
      .vertices_per_patch = 3,
   };
   CHECK(loong_cmd_set_draw_info(&state, &draw),
         "the write log accepts a draw-info record");

   uint32_t stream[LOONG_BATCH_STATE_DWORDS * 2];
   size_t dwords = 0;
   unsigned windows = 0;
   CHECK(loong_cmd_emit_state_record(&state, stream, ARRAY_SIZE(stream),
                                     &dwords, &windows) &&
            dwords == LOONG_BATCH_STATE_DWORDS && windows == 1 &&
            stream[0] == LOONG_STATE_RECORD_OPCODE &&
            stream[1] == LOONG_STATE_RECORD_FULL_MODE &&
            stream[2] == LOONG_STATE_RECORD_FULL_RANGE &&
            stream[dwords - 1] == LOONG_STATE_RECORD_TERMINATOR,
         "an unsynced block emits the full block");
   const size_t full_dwords = dwords;
   loong_cmd_state_commit(&state);

   /* One changed field is one window, and replaying the batch reproduces the
    * block this draw was built from - the condition the hardware needs. */
   struct LG200_DRAW_INFO changed = draw;
   changed.count = 6;
   CHECK(loong_cmd_set_draw_info(&state, &changed) && state.log_count == 1,
         "one changed field logs one run");
   CHECK(loong_cmd_emit_state_record(&state, &stream[full_dwords],
                                     ARRAY_SIZE(stream) - full_dwords, &dwords,
                                     &windows) &&
            windows == 1 && dwords <= 1 + LG200_DRAW_INFO_LENGTH + 1 &&
            (stream[full_dwords + 1] & 0xffu) == LOONG_STATE_WINDOW_OPCODE &&
            ((stream[full_dwords + 1] >> 8) & 0xfffu) < 12 &&
            stream[full_dwords + dwords - 1] == LOONG_STATE_RECORD_TERMINATOR,
         "a delta record carries the changed run as one window");
   loong_cmd_state_commit(&state);

   uint32_t replayed[LOONG_DRAW_STATE_DWORDS];
   size_t consumed = 0;
   CHECK(loong_test_replay_state(stream, full_dwords + dwords, replayed,
                                 &consumed) &&
            consumed == full_dwords + dwords &&
            memcmp(replayed, state.words, sizeof(replayed)) == 0,
         "replaying the batch reproduces the state block");

   /* Rewriting the value the block already holds is not a change.  With an
    * empty log the record falls back to the full block: the closed blob never
    * emits an empty record (22339 records measured), so the proven form wins
    * over the smaller guess. */
   CHECK(loong_cmd_set_draw_info(&state, &changed) && state.log_count == 0,
         "rewriting the current value does not log");
   CHECK(loong_cmd_emit_state_record(&state, stream, ARRAY_SIZE(stream),
                                     &dwords, &windows) &&
            dwords == LOONG_BATCH_STATE_DWORDS,
         "an unchanged state falls back to the full block");
   loong_cmd_state_commit(&state);

   /* A sub-dword field (the fragment attribute map packs two entries per
    * dword) logs the dword it lands in, because a record carries dwords. */
   const struct LG200_FRAGMENT_ATTRIBUTE_MAP_ENTRY attribute = {
      .attribute_id = 2,
      .sprite_texture = true,
   };
   CHECK(loong_cmd_set_fragment_attribute(&state, 1, &attribute) &&
            state.log_count == 1,
         "a 16-bit field logs the dword that holds it");
   CHECK(loong_cmd_emit_state_record(&state, stream, ARRAY_SIZE(stream),
                                     &dwords, &windows) &&
            windows == 1 && dwords == 4 &&
            (stream[1] & 0xffu) == LOONG_STATE_WINDOW_OPCODE &&
            ((stream[1] >> 8) & 0xfffu) == 316 &&
            (stream[1] >> 20) == 1,
         "the window covers the fragment attribute-map dword");
   loong_cmd_state_commit(&state);

   /* A short output buffer must not partially write the delta or advance
    * the hardware shadow, so the caller can retry with enough space. */
   loong_cmd_set_draw_info(&state, &draw);
   state.words[64]++;
   loong_cmd_note_write(&state, 64);
   uint32_t short_stream[LOONG_STATE_RECORD_MIN_DWORDS] = {0};
   CHECK(!loong_cmd_emit_state_record(&state, short_stream,
                                      ARRAY_SIZE(short_stream), &dwords,
                                      &windows) &&
            dwords == 0 && short_stream[0] == 0 &&
            memcmp(state.hw, state.words, sizeof(state.hw)) != 0,
         "a delta too large for the output leaves the record and shadow alone");
   CHECK(loong_cmd_emit_state_record(&state, stream, ARRAY_SIZE(stream),
                                     &dwords, &windows) &&
            dwords < LOONG_BATCH_STATE_DWORDS,
         "a delta can be retried with a larger output");
   loong_cmd_state_commit(&state);

   /* Check leading, interior and trailing gaps independently. An unlogged
    * change in any gap requires a full record and a refreshed shadow. */
   const unsigned gaps[] = {0, 255, LOONG_DRAW_STATE_DWORDS - 1};
   for (unsigned i = 0; i < ARRAY_SIZE(gaps); ++i) {
      state.words[64]++;
      loong_cmd_note_write(&state, 64);
      state.words[384]++;
      loong_cmd_note_write(&state, 384);
      state.words[gaps[i]]++;
      CHECK(loong_cmd_emit_state_record(&state, stream, ARRAY_SIZE(stream),
                                        &dwords, &windows) &&
               dwords == LOONG_BATCH_STATE_DWORDS &&
               memcmp(state.hw, state.words, sizeof(state.hw)) == 0,
            "an unlogged change in a gap emits the full block");
      loong_cmd_state_commit(&state);
   }

   /* A log that cannot hold the changes fails open to the block, never to a
    * partial write list. */
   for (unsigned i = 0; i < LOONG_STATE_LOG_MAX + 8; ++i)
      loong_cmd_note_write(&state, 4 * i);
   CHECK(state.log_full, "an overflowing log marks itself full");
   CHECK(loong_cmd_emit_state_record(&state, stream, ARRAY_SIZE(stream),
                                     &dwords, &windows) &&
            dwords == LOONG_BATCH_STATE_DWORDS && windows == 1,
         "an overflowed log emits the full block");
   loong_cmd_state_commit(&state);
}

/*
 * The five per-draw argument bases are 64-bit addresses whose low and high
 * words a draw may write separately.  The audit has to see the composed value:
 * a low word that lands with a dropped high word spells an address below the
 * client VM's base, and 0 is the spelling that costs the device a reset.
 */
static void
test_argument_site_audit(void)
{
   struct loong_cmd_draw_state state;
   const unsigned sites[5] = { 0x18c, 0x18e, 0x190, 0x1d4, 0x1d6 };

   loong_cmd_draw_state_init(&state);
   for (unsigned i = 0; i < 5; ++i) {
      state.words[sites[i]] = 0x00001b80u + i * 0x1000u;
      state.words[sites[i] + 1] = 0x00000001u;
   }
   CHECK(loong_cmd_audit_addresses(&state, test_space) == 0,
         "argument sites above the VA base are clean");

   /* The mixed-word shape: the high word never arrived. */
   state.words[0x18d] = 0;
   CHECK(loong_cmd_audit_addresses(&state, test_space) == 1,
         "an argument site below the VA base is reported");
}

/* The record audit must parse the state envelope before looking for packets in
 * its tail.  A state dword may happen to equal the first two words of a query
 * packet; that is data, not a GPU address. */
static void
test_record_tail_audit(void)
{
   struct loong_cmd_draw_state state;
   uint32_t ib[LOONG_FULL_STATE_IB_DWORDS + 8] = {0};
   size_t dwords = 0;

   loong_cmd_draw_state_init(&state);
   CHECK(loong_cmd_emit_full_state(&state, ib, ARRAY_SIZE(ib), &dwords),
         "emit a full record for the tail audit");

   /* This is deliberately inside the 512-dword state payload.  The old
    * scanner reported it as a query result at record dword 12. */
   ib[3 + 12] = UINT32_C(0x00000003);
   ib[3 + 13] = UINT32_C(0x0000000c);
   ib[3 + 14] = 0;
   ib[3 + 15] = 0;
   CHECK(loong_cmd_audit_record(ib, dwords, state.words, test_space) == 0,
         "state payload patterns are not query packets");

   /* A valid sample in the actual tail is accepted, while a zero result VA
    * is rejected. */
   ib[517] = UINT32_C(0x00000003);
   ib[518] = UINT32_C(0x0000000c);
   ib[519] = (uint32_t)UINT64_C(0x100000000);
   ib[520] = (uint32_t)(UINT64_C(0x100000000) >> 32);
   CHECK(loong_cmd_audit_record(ib, 521, state.words, test_space) == 0,
         "a query packet after the state terminator is accepted");
   ib[519] = 0;
   ib[520] = 0;
   CHECK(loong_cmd_audit_record(ib, 521, state.words, test_space) == 1,
         "a query packet with VA zero is rejected");

   /* Streamout uses its own four-dword footer at the old end-command slot. */
   ib[516] = UINT32_C(0x0200000c);
   ib[517] = (uint32_t)UINT64_C(0x100000000);
   ib[518] = (uint32_t)(UINT64_C(0x100000000) >> 32);
   ib[519] = UINT32_C(0x16);
   CHECK(loong_cmd_audit_record(ib, 520, state.words, test_space) == 0,
         "a streamout footer after the state terminator is accepted");
   ib[517] = 0;
   ib[518] = 0;
   CHECK(loong_cmd_audit_record(ib, 520, state.words, test_space) == 1,
         "a streamout footer with VA zero is rejected");
}

static void
test_index_address_bounds(void)
{
   struct loong_context ctx = {0};
   struct loong_cmd_draw_state state;
   struct loong_resource resource = {.gpu_address = 0x4008000, .alloc_size = 4096};
   resource.bo = (struct loong_bo *)&resource;
   struct pipe_draw_info info = {.index_size = 2, .instance_count = 1,
                                .index.resource = &resource.base};
   struct pipe_draw_start_count_bias draw = {.start = 3, .count = 3};
   loong_cmd_draw_state_init(&state);
   CHECK(loong_draw_state_patch_draw_info(&ctx, &state, &info, &draw,
              LG200_PRIMITIVE_TYPE_TRIANGLE_LIST, LG200_INDEX_SIZE_16_BITS),
         "indexed draw accepts a low address in its own allocation");
   resource.offset = UINT64_MAX - 3;
   CHECK(!loong_draw_state_patch_draw_info(&ctx, &state, &info, &draw,
              LG200_PRIMITIVE_TYPE_TRIANGLE_LIST, LG200_INDEX_SIZE_16_BITS),
         "index address arithmetic cannot wrap back into the valid allocation");
   resource.offset = 0;
   draw.start = 2048;
   CHECK(!loong_draw_state_patch_draw_info(&ctx, &state, &info, &draw,
              LG200_PRIMITIVE_TYPE_TRIANGLE_LIST, LG200_INDEX_SIZE_16_BITS),
         "indexed draw rejects a base one past its allocation");
}

int
main(void)
{
   test_command_packing();
   test_state_write_log();
   test_index_address_bounds();
   test_argument_site_audit();
   test_record_tail_audit();
   if (loong_test_failures) {
      fprintf(stderr, "%u loong command-packing checks failed\n",
              loong_test_failures);
      return 1;
   }
   printf("loong command-packing checks passed\n");
   return 0;
}
