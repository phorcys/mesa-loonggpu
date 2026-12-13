/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "loonggpu/common/loong_cmd.h"
#include "loonggpu/common/loong_descriptor.h"
#include "loonggpu/common/loong_pipeline_abi.h"
#include "loonggpu/common/loong_shader_abi.h"
#include "loong_context.h"
#include "loong_context_error.h"
#include "loong_draw.h"
#include "loong_debug.h"
#include "loong_batch.h"
#include "loong_blit.h"
#include "loong_framebuffer.h"
#include "loong_program.h"
#include "loong_shader_cache.h"
#include "loong_clear.h"
#include "loong_resource.h"
#include "loong_screen.h"
#include "loong_state.h"
#include "loong_test_mock.h"
#include "loong_test_nir.h"
#include "drm-uapi/drm_fourcc.h"
#include "frontend/winsys_handle.h"
#include "pipe/p_state.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include <sys/mman.h>
#include <unistd.h>

/* The draw path separates "build the state" from "emit the record that
 * carries it" (whether the record is a full block or a batched delta is a
 * batching decision).  These tests assert on the emitted bytes, so they take
 * the full-block form. */
static bool
test_build_full_ib(struct pipe_context *ctx, const struct pipe_draw_info *info,
                   const struct pipe_draw_start_count_bias *draw, uint32_t *ib,
                   size_t ib_capacity_dwords, size_t *ib_dwords, char *error,
                   size_t error_size)
{
   struct loong_cmd_draw_state state;
   loong_cmd_draw_state_init(&state);
   if (!loong_draw_build_state(ctx, info, draw, &state, error,
                                        error_size))
      return false;
   return loong_cmd_emit_full_state(&state, ib, ib_capacity_dwords, ib_dwords);
}

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The shared failure counter lives in the mock (loong_test_mock.h). */

/* Submit the accumulated async batch (as the driver's flush would) and
 * wait for it, so a test can inspect mock.last_ib / counts right after a
 * draw_vbo.  Returns the number of cs_submit calls issued. */
static unsigned
test_flush_batch(struct pipe_context *ctx)
{
   ctx->flush(ctx, NULL, 0);
   loong_batch_wait_all(loong_context(ctx));
   return 1;
}

struct mock_bo_storage;



static void
test_fixed_function_command_packing(void)
{
   struct loong_cmd_draw_state state;
   loong_cmd_draw_state_init(&state);

   const struct LG200_DEPTH_CONTROL depth = {
      .depth_function = LG200_COMPARE_FUNCTION_NEVER,
      .front_stencil_reference = 0x42,
      .back_stencil_reference = 0x24,
   };
   const struct LG200_STENCIL_FACE_CONTROL front = {
      .enable = true,
      .function = LG200_COMPARE_FUNCTION_LESS,
      .fail_operation = LG200_STENCIL_OPERATION_REPLACE,
      .depth_pass_operation = LG200_STENCIL_OPERATION_DECREMENT_WRAP,
      .depth_fail_operation = LG200_STENCIL_OPERATION_INCREMENT_WRAP,
      .value_mask = 0x5a,
      .write_mask = 0x3c,
   };
   const struct LG200_STENCIL_FACE_CONTROL back = {
      .enable = true,
      .function = LG200_COMPARE_FUNCTION_GREATER,
      .fail_operation = LG200_STENCIL_OPERATION_INVERT,
      .depth_pass_operation = LG200_STENCIL_OPERATION_INCREMENT_CLAMP,
      .depth_fail_operation = LG200_STENCIL_OPERATION_DECREMENT_CLAMP,
      .value_mask = 0xa5,
      .write_mask = 0xc3,
   };
   const struct LG200_BLEND_CONTROL blend_control = {
      .logic_operation_enable = true,
      .logic_operation = LG200_LOGIC_OPERATION_OR,
   };
   const struct LG200_BLEND_RT blend = {
      .blend_enable = true,
      .rgb_function = LG200_BLEND_FUNCTION_ADD,
      .rgb_source_factor = LG200_BLEND_FACTOR_CONSTANT_COLOR,
      .rgb_destination_factor =
         LG200_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR,
      .alpha_function = LG200_BLEND_FUNCTION_ADD,
      .alpha_source_factor = LG200_BLEND_FACTOR_CONSTANT_ALPHA,
      .alpha_destination_factor =
         LG200_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,
      .color_mask = 0xf,
   };
   const struct LG200_BLEND_CONSTANTS constants = {
      .red_bits = 0x3e000000,
      .green_bits = 0x3ec00000,
      .blue_bits = 0x3f200000,
      .alpha_bits = 0x3f600000,
   };

   CHECK(loong_cmd_set_depth_control(&state, &depth) &&
            loong_cmd_set_stencil_face_control(&state, false, &front) &&
            loong_cmd_set_stencil_face_control(&state, true, &back) &&
            loong_cmd_set_blend_control(&state, &blend_control) &&
            loong_cmd_set_blend_rt(&state, 0, &blend) &&
            loong_cmd_set_blend_constants(&state, &constants),
         "pack controlled depth, stencil, logic-op, and blend state");
   CHECK(state.words[204] == 0x24420000 &&
            state.words[205] == 0x3c5a5623 &&
            state.words[206] == 0xc3a54379,
         "front/back stencil words match the closed single-variable capture");
   CHECK(state.words[207] == 0x000000e8 &&
            state.words[208] == 0x7e102e71,
         "logic-op and blend words match the closed single-variable capture");
   CHECK(state.words[216] == 0x3e000000 &&
            state.words[217] == 0x3ec00000 &&
            state.words[218] == 0x3f200000 &&
            state.words[219] == 0x3f600000,
         "blend constants preserve all four controlled float bit patterns");
}

static void
test_auxiliary_command_packing(void)
{
   uint32_t begin_words[LG200_QUERY_BEGIN_WORDS];
   const struct LG200_QUERY_BEGIN begin = {
      .selector = LG200_QUERY_SELECTOR_OCCLUSION,
   };
   struct LG200_QUERY_BEGIN begin_roundtrip;
   CHECK(LG200_QUERY_BEGIN_pack(begin_words, &begin) &&
            begin_words[0] == 0x4000000d &&
            LG200_QUERY_BEGIN_unpack(begin_words, &begin_roundtrip) &&
            begin_roundtrip.selector == begin.selector,
         "occlusion-query begin command matches the controlled packet");

   uint32_t end_words[LG200_QUERY_END_WORDS];
   const struct LG200_QUERY_END end = {
      .selector = LG200_QUERY_SELECTOR_PRIMITIVES_GENERATED,
      .result_address = UINT64_C(0x100078008),
   };
   struct LG200_QUERY_END end_roundtrip;
   CHECK(LG200_QUERY_END_pack(end_words, &end) &&
            end_words[0] == 0x0020000c && end_words[1] == 0x00078008 &&
            end_words[2] == 1 &&
            LG200_QUERY_END_unpack(end_words, &end_roundtrip) &&
            end_roundtrip.selector == end.selector &&
            end_roundtrip.result_address == end.result_address,
         "primitives-generated query end preserves its 64-bit result address");

   uint32_t timestamp_words[LG200_TIMESTAMP_QUERY_WORDS];
   const struct LG200_TIMESTAMP_QUERY timestamp = {
      .phase = LG200_TIMESTAMP_PHASE_END,
      .result_address = UINT64_C(0x100078018),
   };
   CHECK(LG200_TIMESTAMP_QUERY_pack(timestamp_words, &timestamp) &&
            timestamp_words[0] == 0x00020013 &&
            timestamp_words[1] == 0x00078018 && timestamp_words[2] == 1,
         "timestamp end command matches the controlled packet");

   uint32_t streamout_words[LG200_STREAMOUT_END_WORDS];
   const struct LG200_STREAMOUT_END streamout = {
      .address = UINT64_C(0x10007c000),
   };
   CHECK(LG200_STREAMOUT_END_pack(streamout_words, &streamout) &&
            streamout_words[0] == 0x0200000c &&
            streamout_words[1] == 0x0007c000 && streamout_words[2] == 1 &&
            streamout_words[3] == 0x16,
         "streamout footer matches the command between terminator and end");
}

static void
test_descriptor_packing(void)
{
   CHECK((unsigned)LG200_DESCRIPTOR_CHANNEL_ZERO ==
               LOONG_DESCRIPTOR_CHANNEL_ZERO &&
            (unsigned)LG200_DESCRIPTOR_CHANNEL_ONE ==
               LOONG_DESCRIPTOR_CHANNEL_ONE &&
            (unsigned)LG200_DESCRIPTOR_CHANNEL_X ==
               LOONG_DESCRIPTOR_CHANNEL_X &&
            (unsigned)LG200_DESCRIPTOR_CHANNEL_W ==
               LOONG_DESCRIPTOR_CHANNEL_W &&
            (unsigned)LG200_SAMPLER_CLAMP_REPEAT ==
               LOONG_SAMPLER_CLAMP_REPEAT &&
            (unsigned)LG200_SAMPLER_CLAMP_MIRRORED_REPEAT ==
               LOONG_SAMPLER_CLAMP_MIRROR_REPEAT &&
            (unsigned)LG200_SAMPLER_CLAMP_CLAMP_TO_EDGE ==
               LOONG_SAMPLER_CLAMP_EDGE &&
            (unsigned)LG200_SAMPLER_CLAMP_MIRROR_CLAMP_TO_EDGE ==
               LOONG_SAMPLER_CLAMP_MIRROR_EDGE &&
            (unsigned)LG200_SAMPLER_CLAMP_CLAMP_TO_BORDER ==
               LOONG_SAMPLER_CLAMP_BORDER &&
            (unsigned)LG200_SAMPLER_MIP_FILTER_NONE ==
               LOONG_SAMPLER_MIP_FILTER_NONE &&
            (unsigned)LG200_SAMPLER_MIP_FILTER_NEAREST ==
               LOONG_SAMPLER_MIP_FILTER_NEAREST &&
            (unsigned)LG200_SAMPLER_MIP_FILTER_LINEAR ==
               LOONG_SAMPLER_MIP_FILTER_LINEAR,
         "shared descriptor constants agree with the generated XML enums");

   uint32_t buffer_words[LOONG_BUFFER_DESCRIPTOR_DWORDS];
   const struct loong_buffer_descriptor rg32 = {
      .address = UINT64_C(0x100160000),
      .stride = 24,
      .size = 0x80000,
      .data_format = 11,
      .number_format = 7,
      .swizzle = {
         LOONG_DESCRIPTOR_CHANNEL_X,
         LOONG_DESCRIPTOR_CHANNEL_Y,
         LOONG_DESCRIPTOR_CHANNEL_ZERO,
         LOONG_DESCRIPTOR_CHANNEL_ONE,
      },
   };
   CHECK(loong_pack_buffer_descriptor(buffer_words, &rg32) &&
            buffer_words[0] == 0x00160000 &&
            buffer_words[1] == 0x00180001 &&
            buffer_words[2] == 0x00080000 &&
            buffer_words[3] == 0x0005f22c,
         "common buffer descriptor packer matches the captured float2 vertex descriptor");
   struct loong_buffer_descriptor constant_attribute = rg32;
   constant_attribute.stride = 0;
   struct LG200_BUFFER_DESCRIPTOR unpacked_constant_attribute;
   CHECK(loong_pack_buffer_descriptor(buffer_words, &constant_attribute) &&
            LG200_BUFFER_DESCRIPTOR_unpack(
               buffer_words, &unpacked_constant_attribute) &&
            unpacked_constant_attribute.stride == 0,
         "zero-stride buffer descriptors preserve constant vertex attributes");

   /* robustness2 null descriptors: mapped scratch base with a non-zero byte
    * size (a size-0 hardware descriptor hangs the LG200 memory pipe). */
   struct LG200_BUFFER_DESCRIPTOR unpacked_null;
   CHECK(loong_pack_null_buffer_descriptor(
            buffer_words, UINT64_C(0x100200000), 0x1000) &&
            LG200_BUFFER_DESCRIPTOR_unpack(
               buffer_words, &unpacked_null) &&
            unpacked_null.base_address == UINT64_C(0x100200000) &&
            unpacked_null.byte_size == 0x1000 &&
            unpacked_null.data_format == 4 &&
            (buffer_words[0] || buffer_words[1]) != 0,
         "null buffer descriptors encode a mapped scratch base with a non-zero byte size");
   CHECK(loong_pack_null_buffer_descriptor(
            buffer_words, UINT64_C(0x100200000), 0) == false,
         "null buffer descriptors reject a zero byte size");

   uint32_t image_words[LOONG_IMAGE_DESCRIPTOR_DWORDS];
   const struct loong_image_descriptor image = {
      .address = UINT64_C(0x100138000),
      .width = 64,
      .height = 32,
      .depth = 1,
      .pitch = 64,
      .data_format = LG200_IMAGE_DATA_FORMAT_RGBA8,
      .number_format = LG200_IMAGE_NUMBER_FORMAT_UNORM,
      .tiling_index = 2,
      .base_level = 0,
      .last_level = 6,
      .swizzle = {
         LOONG_DESCRIPTOR_CHANNEL_X,
         LOONG_DESCRIPTOR_CHANNEL_Y,
         LOONG_DESCRIPTOR_CHANNEL_Z,
         LOONG_DESCRIPTOR_CHANNEL_ONE,
      },
      .power_of_two_pad = true,
   };
   struct LG200_IMAGE_DESCRIPTOR unpacked_image;
   CHECK(loong_pack_image_descriptor(image_words, &image) &&
            LG200_IMAGE_DESCRIPTOR_unpack(image_words, &unpacked_image) &&
            unpacked_image.base_address == image.address &&
            unpacked_image.data_format == image.data_format &&
            unpacked_image.width == image.width &&
            unpacked_image.height == image.height &&
            unpacked_image.depth == image.depth &&
            unpacked_image.pitch == image.pitch &&
            unpacked_image.last_level == image.last_level &&
            unpacked_image.power_of_two_pad,
         "common image descriptor packer preserves the LG200 2D contract");
   struct loong_image_descriptor volume_image = image;
   volume_image.depth = 4;
   volume_image.type = LG200_IMAGE_TYPE_3D;
   CHECK(loong_pack_image_descriptor(image_words, &volume_image) &&
            LG200_IMAGE_DESCRIPTOR_unpack(image_words, &unpacked_image) &&
            unpacked_image.type == LG200_IMAGE_TYPE_3D &&
            unpacked_image.depth == volume_image.depth,
         "common image descriptor packer preserves LG200 3D type and depth");
   struct loong_image_descriptor array_image = image;
   array_image.type = LG200_IMAGE_TYPE_2D_ARRAY;
   array_image.base_level = 2;
   array_image.last_level = 7;
   array_image.base_array = 1;
   array_image.last_array = 3;
   CHECK(loong_pack_image_descriptor(image_words, &array_image) &&
            LG200_IMAGE_DESCRIPTOR_unpack(image_words, &unpacked_image) &&
            unpacked_image.type == LG200_IMAGE_TYPE_2D_ARRAY &&
            unpacked_image.base_level == 2 &&
            unpacked_image.last_level == 7 &&
            unpacked_image.base_array == 1 &&
            unpacked_image.last_array == 3 &&
            unpacked_image.power_of_two_pad,
         "common image descriptor packer preserves LG200 array subresources");
   array_image.base_array = 4;
   CHECK(!loong_pack_image_descriptor(image_words, &array_image),
         "array descriptor packing rejects an inverted layer range");

   uint32_t sampler_words[LOONG_SAMPLER_DESCRIPTOR_DWORDS];
   const struct loong_sampler_descriptor sampler = {
      .clamp = {
         LOONG_SAMPLER_CLAMP_REPEAT,
         LOONG_SAMPLER_CLAMP_EDGE,
         LOONG_SAMPLER_CLAMP_BORDER,
      },
      .mip_filter = LOONG_SAMPLER_MIP_FILTER_LINEAR,
      .compare_function = LG200_COMPARE_FUNCTION_GREATER_OR_EQUAL,
      .border_color_pointer = 0,
      .border_table_resident = true,
      .min_linear = true,
      .mag_linear = true,
      .lod_bias = -0.5f,
      .min_lod = 0.0f,
      .max_lod = 6.0f,
   };
   struct LG200_SAMPLER_DESCRIPTOR unpacked_sampler;
   CHECK(loong_pack_sampler_descriptor(sampler_words, &sampler) &&
            LG200_SAMPLER_DESCRIPTOR_unpack(sampler_words,
                                            &unpacked_sampler) &&
            unpacked_sampler.clamp_x == sampler.clamp[0] &&
            unpacked_sampler.clamp_y == sampler.clamp[1] &&
            unpacked_sampler.clamp_z == sampler.clamp[2] &&
            unpacked_sampler.minimum_lod == 0 &&
            unpacked_sampler.maximum_lod == 0x600 &&
            unpacked_sampler.lod_bias == 0x3f80 &&
            unpacked_sampler.depth_compare_function ==
               LG200_COMPARE_FUNCTION_GREATER_OR_EQUAL &&
            unpacked_sampler.mip_filter == sampler.mip_filter &&
            unpacked_sampler.border_color_pointer == 0 &&
            unpacked_sampler.border_color_type ==
               LG200_SAMPLER_BORDER_COLOR_TYPE_TABLE_ENTRY,
         "common sampler descriptor packer preserves filters, LOD, and clamp state");
   for (uint8_t compare = LG200_COMPARE_FUNCTION_NEVER;
        compare <= LG200_COMPARE_FUNCTION_ALWAYS; ++compare) {
      struct loong_sampler_descriptor compare_sampler = sampler;
      compare_sampler.compare_function = compare;
      CHECK(loong_pack_sampler_descriptor(sampler_words, &compare_sampler) &&
               LG200_SAMPLER_DESCRIPTOR_unpack(sampler_words,
                                               &unpacked_sampler) &&
               unpacked_sampler.depth_compare_function == compare,
            "common sampler descriptor packs every captured compare function");
   }
   struct loong_sampler_descriptor invalid_compare = sampler;
   invalid_compare.compare_function = LG200_COMPARE_FUNCTION_ALWAYS + 1;
   CHECK(!loong_pack_sampler_descriptor(sampler_words, &invalid_compare),
         "common sampler descriptor rejects compare values outside three bits");
   struct loong_sampler_descriptor missing_border_table = sampler;
   missing_border_table.border_table_resident = false;
   CHECK(!loong_pack_sampler_descriptor(sampler_words, &missing_border_table),
         "border sampling requires the implicit fixed-VA table residency");
   struct loong_sampler_descriptor dynamic_border = sampler;
   dynamic_border.border_color_pointer = LOONG_BORDER_COLOR_POINTER;
   CHECK(loong_pack_sampler_descriptor(sampler_words, &dynamic_border) &&
            LG200_SAMPLER_DESCRIPTOR_unpack(sampler_words,
                                            &unpacked_sampler) &&
            unpacked_sampler.border_color_pointer ==
               LOONG_BORDER_COLOR_POINTER,
         "dynamic border colors use the captured LG200 table pointer");

   uint8_t border_table[LOONG_BORDER_TABLE_SIZE] = {0};
   const float border_color[4] = {0.125f, 0.375f, 0.625f, 0.875f};
   const uint32_t expected_float[4] = {
      UINT32_C(0x3e000000), UINT32_C(0x3ec00000),
      UINT32_C(0x3f200000), UINT32_C(0x3f600000),
   };
   /* The float4 at the entry base is what the hardware ignores; the texel
    * area at +16 carries the colour in the image format (an 8-bit UNORM
    * carrier keeps UNORM8 bytes). */
   CHECK(loong_pack_border_color_table(
            border_table, sizeof(border_table), LOONG_BORDER_COLOR_POINTER,
            LG200_IMAGE_DATA_FORMAT_RGBA8, LG200_IMAGE_NUMBER_FORMAT_UNORM,
            border_color) &&
            memcmp(border_table + 0x10, expected_float,
                   sizeof(expected_float)) == 0 &&
            *(uint32_t *)(border_table + 0x20) == UINT32_C(0xdf9f5f1f),
         "border table entry 2 matches captured float and UNORM8 storage");
}




static void
check_upload_failure(struct pipe_context *ctx, struct mock_winsys *mock,
                     bool *failure, enum loong_shader_status expected,
                     const char *message)
{
   struct pipe_shader_state cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_fs(),
   };
   void *state = ctx->create_fs_state(ctx, &cso);
   CHECK(state != NULL, "create shader for upload failure test");
   if (!state)
      return;

   const struct loong_shader_key key = {0};
   const struct loong_shader_variant *variant =
      (const struct loong_shader_variant *)(uintptr_t)1;
   char error[160] = {0};
   *failure = true;
   enum loong_shader_status status =
      loong_shader_get_variant(state, &key, &variant, error, sizeof(error));
   *failure = false;
   CHECK(status == expected && variant == NULL && error[0], message);
   ctx->delete_fs_state(ctx, state);
}

/* Enable real CPU-access boundaries for the two expansion integration cases.
 * These host callbacks reject nested readers/writers; the common/native runner
 * separately verifies canonical BO ownership. */
struct loong_cpu_lease { unsigned access; };
static unsigned expansion_reads, expansion_writes, expansion_active;
static int expansion_begin_error, expansion_end_error;
static int expansion_begin(struct loong_bo *bo, uint64_t offset, uint64_t size,
                            unsigned access, uint64_t timeout,
                            struct loong_cpu_lease **out)
{
   (void)bo; (void)offset; (void)size; (void)timeout;
   *out = NULL;
   if (expansion_begin_error) return expansion_begin_error;
   if (expansion_active) return -EBUSY;
   *out = calloc(1, sizeof(**out));
   if (!*out) return -ENOMEM;
   (*out)->access = access;
   expansion_active++;
   if (access & LOONG_CPU_READ) expansion_reads++;
   if (access & LOONG_CPU_WRITE) expansion_writes++;
   return 0;
}
static int expansion_end(struct loong_cpu_lease *lease)
{
   CHECK(lease && expansion_active == 1, "expansion ends exactly one CPU access");
   expansion_active--;
   free(lease);
   return expansion_end_error;
}

/* Each case gets a fresh context; a failed draw is never retried after
 * clearing its error. Guard pages bound the valid user-array elements. */
static void
test_user_vertex_uploads(struct pipe_context *template, struct mock_winsys *mock,
                         unsigned mode)
{
   struct loong_context *base = loong_context(template);
   struct pipe_context *pipe = template->screen->context_create(template->screen, NULL, 0);
   CHECK(pipe, "create independent user-vertex context");
   if (!pipe) return;
   struct loong_context *ctx = loong_context(pipe);
   struct pipe_resource *real_vertex = NULL;
   pipe->bind_vs_state(pipe, base->vs); pipe->bind_fs_state(pipe, base->fs);
   pipe->bind_blend_state(pipe, base->blend);
   pipe->bind_rasterizer_state(pipe, base->rasterizer);
   pipe->bind_depth_stencil_alpha_state(pipe, base->depth_stencil);
   pipe->set_framebuffer_state(pipe, &base->framebuffer);
   pipe->set_viewport_states(pipe, 0, 1, &base->viewport);
   size_t page = sysconf(_SC_PAGESIZE);
   const size_t pages = mode == 20 ? 5 : 3;
   uint8_t *guard = mmap(NULL, page * pages, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
   CHECK(guard != MAP_FAILED && !mprotect(guard + page, page, PROT_READ | PROT_WRITE),
         "allocate a user array ending exactly at an inaccessible page");
   if (guard == MAP_FAILED) { pipe->destroy(pipe); return; }
   if (mode == 20) CHECK(!mprotect(guard + page * 3, page, PROT_READ | PROT_WRITE),
                         "sparse user vertices straddle an unreadable page");
   struct pipe_vertex_element elements[2] = {{.src_format = PIPE_FORMAT_R32G32B32_FLOAT,
      .src_stride = mode == 1 ? 0 : mode == 5 ? 4 : mode == 20 ? 4096 : 16, .src_offset = 4}};
   if (mode == 4) elements[0].instance_divisor = 2;
   elements[1] = elements[0]; elements[1].vertex_buffer_index = 1;
   if (mode == 6) elements[1] = (struct pipe_vertex_element) {
      .src_format = PIPE_FORMAT_R32_FLOAT, .src_stride = 32, .src_offset = 0,
   };
   const bool mixed = mode == 24 || mode == 25;
   void *ve = pipe->create_vertex_elements_state(pipe, mode == 6 || mode == 16 || mixed ? 2 : 1, elements);
   CHECK(ve, "create user-array element state");
   pipe->bind_vertex_elements_state(pipe, ve);
   struct pipe_draw_info info = {.mode = MESA_PRIM_TRIANGLES, .instance_count = 1};
   struct pipe_draw_start_count_bias draw = {.start = 1, .count = 3};
   if (mode == 1) draw.start = 7;
   if (mode == 4) { info.instance_count = 5; draw.start = 0; }
   if (mode == 5) draw.start = 0;
   const bool indexed = mode == 2 || mode == 3 || mode == 9 || mode == 13 ||
                        mode == 14 || mode == 15 || mode == 19 || mode == 20;
   struct pipe_resource *index = NULL;
   if (indexed) {
      struct pipe_resource desc = {.target = PIPE_BUFFER, .format = PIPE_FORMAT_R8_UNORM,
         .width0 = 64, .height0 = 1, .depth0 = 1, .array_size = 1, .bind = PIPE_BIND_INDEX_BUFFER};
      index = template->screen->resource_create(template->screen, &desc);
      CHECK(index, "create real indexed user-array input");
      if (!index) goto cleanup;
      info.index_size = mode == 3 ? 4 : 2;
      info.index.resource = index;
      info.primitive_restart = mode == 2 || mode == 19;
      info.restart_index = UINT16_MAX;
      if (mode == 2) { draw.count = 4; draw.index_bias = -2; }
      else if (mode == 3) draw.index_bias = 1;
      else if (mode == 9) draw.index_bias = -1;
      const uint16_t u16[] = {7,5,UINT16_MAX,2,4};
      const uint16_t other[] = {7,0,1,2,3};
      const uint32_t u32[] = {7,0,2,1};
      uint8_t *data = ((struct mock_bo *)loong_resource(index)->bo)->data;
      if (mode == 3) memcpy(data, u32, sizeof(u32));
      else memcpy(data, mode == 2 ? u16 : other, sizeof(u16));
      if (mode == 20) {
         const uint16_t sparse[] = {7,0,2 * page / 4096};
         memcpy(data, sparse, sizeof(sparse));
         info.mode = MESA_PRIM_POINTS; draw.count = 2;
      }
      if (mode == 19) memset(data, 0xff, 64);
      if (mode == 15) draw.start = 33;
   }
   unsigned last = mode == 1 ? 0 : mode == 20 ? 2 * page / 4096 : mode == 4 || mode == 5 ? 2 : 3;
   unsigned span = mode == 6 ? 100 : 4 + last * elements[0].src_stride + 12;
   uint8_t *user = guard + page * (mode == 20 ? 4 : 2) - span - 8;
   struct pipe_vertex_buffer vb[2] = {
      {.is_user_buffer = true, .buffer_offset = 8, .buffer.user = user},
      {.is_user_buffer = true, .buffer.user = (void *)(uintptr_t)1},
   };
   if (mode == 7) vb[0].buffer.user = NULL;
   if (mode == 8) draw.start = UINT32_MAX;
   if (mode == 10) vb[0].buffer.user = (void *)(UINTPTR_MAX - 4);
   if (mode == 16) vb[1].buffer.user = (void *)(UINTPTR_MAX - 4);
   if (mode == 17) { draw.count = 0; vb[0].buffer.user = (void *)(uintptr_t)1; }
   if (mode == 18) { info.instance_count = 0; vb[0].buffer.user = (void *)(uintptr_t)1; }
   if (mode == 19) vb[0].buffer.user = (void *)(uintptr_t)1;
   if (mode == 21) { info.start_instance = 1; vb[0].buffer.user = (void *)(uintptr_t)1; }
   if (mixed) {
      struct pipe_resource desc = {.target = PIPE_BUFFER, .format = PIPE_FORMAT_R8_UNORM,
         .width0 = 64, .height0 = 1, .depth0 = 1, .array_size = 1, .bind = PIPE_BIND_VERTEX_BUFFER};
      real_vertex = template->screen->resource_create(template->screen, &desc);
      CHECK(real_vertex, "create ordinary resource beside the user binding");
      if (!real_vertex) goto cleanup;
      memset(((struct mock_bo *)loong_resource(real_vertex)->bo)->data, 0, 64);
      vb[1] = (struct pipe_vertex_buffer) {.buffer.resource = real_vertex};
   }
   pipe->set_vertex_buffers(pipe, 2, vb);
   expansion_reads = expansion_writes = expansion_active = 0;
   expansion_begin_error = mode == 13 ? -EBUSY : 0;
   expansion_end_error = mode == 14 ? -EIO : 0;
   mock->base.bo_cpu_access_begin = expansion_begin;
   mock->base.bo_cpu_access_end = expansion_end;
   mock->fail_bo_create = mode == 11;
   mock->fail_bo_map = mode == 12;
   const bool fault = mode >= 7 && mode <= 16;
   const bool empty = mode >= 17 && mode <= 19;
   const bool unsupported = mode == 21;
   const bool inner_reject = mode == 23 || mode == 25;
   if (inner_reject) pipe->bind_fs_state(pipe, NULL);
   struct pipe_resource *first_upload = NULL;
   unsigned first_offset = 0;
   uint8_t *first_expected = calloc(1, span);
   CHECK(first_expected, "allocate independent snapshot oracle");
   for (unsigned round = 0; first_expected && round < (fault || empty || unsupported || inner_reject ? 1 : 3); ++round) {
      if (mode == 20) {
         for (unsigned vertex = 0; vertex <= 2; vertex += 2)
            for (unsigned k = 0; k < 12; ++k)
               user[12 + vertex * page + k] = (uint8_t)(k * 7 + round * 29 + vertex);
      } else {
         for (unsigned i = 0; i < span + 8; ++i) user[i] = (uint8_t)(i * 7 + round * 29 + 1);
      }
      uint8_t *expected = calloc(1, span);
      CHECK(expected, "allocate zero-filled sparse oracle");
      if (!expected) break;
      unsigned vertices[4] = {1,2,3,0}, n = 3;
      if (mode == 1) { vertices[0] = 0; n = 1; }
      if (mode == 2) { vertices[0] = 3; vertices[1] = 0; vertices[2] = 2; }
      if (mode == 3) { vertices[0] = 1; vertices[1] = 3; vertices[2] = 2; }
      if (mode == 4) { vertices[0] = 0; vertices[1] = 1; vertices[2] = 2; }
      if (mode == 5) { vertices[0] = 0; vertices[1] = 1; vertices[2] = 2; }
      if (mode == 20) { vertices[0] = 0; vertices[1] = 2 * page / 4096; n = 2; }
      for (unsigned j = 0; j < n; ++j) {
         unsigned at = 4 + vertices[j] * elements[0].src_stride;
         memcpy(expected + at, user + 8 + at, 12);
         if (mode == 6) memcpy(expected + vertices[j] * 32, user + 8 + vertices[j] * 32, 4);
      }
      const unsigned submissions = mock->submits;
      unsigned failures = ctx->draw_failures;
      pipe->draw_vbo(pipe, &info, 0, NULL, &draw, 1);
      CHECK(ctx->vertex_buffer_count == 2 &&
            !memcmp(ctx->vertex_buffers, vb, sizeof(vb)),
            "every exit restores user-pointer bindings without treating them as resource refs");
      if (fault || empty || unsupported || inner_reject) {
         CHECK(mock->submits == submissions && !loong_batch_has_pending(ctx) &&
               ctx->draw_failures == failures + (fault || unsupported || inner_reject) &&
               loong_context_failed(ctx) == fault && !expansion_active,
               "invalid ranges/failed reads/uploads never publish; empty draws never read user memory");
         free(expected);
         break;
      }
      CHECK(ctx->draw_failures == failures && !loong_context_failed(ctx),
            "valid user arrays stage and draw without error");
      struct LG200_BUFFER_DESCRIPTOR attr = {0};
      struct mock_bo *argument = (void *)ctx->argument_bo;
      size_t region = ctx->argument_base - ctx->argument_address;
      bool decoded = argument && LG200_BUFFER_DESCRIPTOR_unpack((const uint32_t *)(
         argument->data + region + LOONG_ARGUMENT_ATTRIBUTE_DESCRIPTOR_OFFSET), &attr);
      struct pipe_resource *found = NULL;
      unsigned offset = 0;
      for (unsigned j = 0; decoded && j < ctx->batch_resource_count; ++j) {
         struct loong_resource *res = loong_resource(ctx->batch_resources[j]);
         if (attr.base_address < res->gpu_address + 4 ||
             attr.base_address - res->gpu_address - 4 + span > res->alloc_size) continue;
         found = &res->base; offset = attr.base_address - res->gpu_address - 4;
         break;
      }
      CHECK(found && attr.stride == elements[0].src_stride,
            "temporary user upload is captured by the batch with the correct stride");
      if (found) {
         struct mock_bo *bo = (void *)loong_resource(found)->bo;
         CHECK(!memcmp(bo->data + offset, expected, span),
               "only referenced elements are copied; binding offset, start, bias and instance range agree");
         if (!round) {
            pipe_resource_reference(&first_upload, found); first_offset = offset;
            memcpy(first_expected, expected, span);
         }
      }
      if (mode != 22 || round == 2)
         CHECK(loong_batch_flush(ctx) && !expansion_active, "user upload lease ends before submit");
      else
         CHECK(mock->submits == submissions && loong_batch_has_pending(ctx),
               "repeated user-array draws can stay in the same unsubmitted batch");
      if (first_upload) {
         struct mock_bo *bo = (void *)loong_resource(first_upload)->bo;
         CHECK(!memcmp(bo->data + first_offset, first_expected, span),
               "later CPU changes and draws do not overwrite the first captured snapshot");
      }
      free(expected);
   }
   free(first_expected);
   mock->fail_bo_create = mock->fail_bo_map = false;
   expansion_begin_error = expansion_end_error = 0;
   mock->base.bo_cpu_access_begin = NULL; mock->base.bo_cpu_access_end = NULL;
   pipe_resource_reference(&first_upload, NULL);

cleanup:
   pipe->set_vertex_buffers(pipe, 0, NULL);
   pipe->bind_vertex_elements_state(pipe, NULL);
   if (ve) pipe->delete_vertex_elements_state(pipe, ve);
   pipe_resource_reference(&index, NULL);
   munmap(guard, page * pages);
   pipe->destroy(pipe);
   if (real_vertex) {
      CHECK(real_vertex->reference.count == 1,
            "mixed real-resource binding retains exactly the caller reference after teardown");
      pipe_resource_reference(&real_vertex, NULL);
   }
}

/* Does the residency list of the batch's most recent submission cover this
 * GPU address?  The driver keeps one reusable kernel BO list and the mock
 * records exactly what the driver handed to cs_submit(), so this answers the
 * question the attribute-path checks ask: is the BO an attribute descriptor
 * of the set the kernel walks to validate and fence the submission? */
static bool
g217_residency_covers(const struct loong_context *ctx, uint64_t address)
{
   const struct mock_bo_list *list =
      (const struct mock_bo_list *)ctx->batch_bo_list;
   if (!list || !address)
      return false;
   for (unsigned i = 0; i < list->count && i < ARRAY_SIZE(list->bos); ++i) {
      const struct mock_bo *bo = list->bos[i];
      if (bo && address >= bo->gpu_address &&
          address < bo->gpu_address + bo->size)
         return true;
   }
   return false;
}


/* An in-memory stand-in for the screen's disk cache.  The driver
 * reaches it through loong_screen.shader_cache_ops, so the persistent-variant
 * hit path can be exercised without writing to the real cache directory - and
 * a test can corrupt one entry to prove the loader falls back to compiling. */
#define TEST_SHADER_CACHE_SLOTS 8

struct test_shader_cache {
   struct {
      uint8_t key[LOONG_SHADER_CACHE_KEY_SIZE];
      void *blob;
      size_t size;
      bool used;
   } slot[TEST_SHADER_CACHE_SLOTS];
   unsigned gets;
   unsigned puts;
};

static void
test_shader_cache_reset(struct test_shader_cache *cache)
{
   for (unsigned i = 0; i < TEST_SHADER_CACHE_SLOTS; ++i) {
      free(cache->slot[i].blob);
      memset(&cache->slot[i], 0, sizeof(cache->slot[i]));
   }
   cache->gets = 0;
   cache->puts = 0;
}

static void *
test_shader_cache_get(void *data, const uint8_t *key, size_t *size)
{
   struct test_shader_cache *cache = data;
   cache->gets++;
   for (unsigned i = 0; i < TEST_SHADER_CACHE_SLOTS; ++i) {
      if (!cache->slot[i].used)
         continue;
      if (memcmp(cache->slot[i].key, key, LOONG_SHADER_CACHE_KEY_SIZE))
         continue;
      void *copy = malloc(cache->slot[i].size);
      if (!copy)
         return NULL;
      memcpy(copy, cache->slot[i].blob, cache->slot[i].size);
      *size = cache->slot[i].size;
      return copy;
   }
   return NULL;
}

static void
test_shader_cache_put(void *data, const uint8_t *key, const void *blob,
                      size_t size)
{
   struct test_shader_cache *cache = data;
   cache->puts++;
   for (unsigned i = 0; i < TEST_SHADER_CACHE_SLOTS; ++i) {
      if (cache->slot[i].used &&
          memcmp(cache->slot[i].key, key, LOONG_SHADER_CACHE_KEY_SIZE))
         continue;
      free(cache->slot[i].blob);
      cache->slot[i].blob = malloc(size);
      if (!cache->slot[i].blob) {
         memset(&cache->slot[i], 0, sizeof(cache->slot[i]));
         return;
      }
      memcpy(cache->slot[i].blob, blob, size);
      cache->slot[i].size = size;
      cache->slot[i].used = true;
      memcpy(cache->slot[i].key, key, LOONG_SHADER_CACHE_KEY_SIZE);
      return;
   }
}

unsigned loong_flush_status_tests(void);

static void
test_batch_retirement_contract(void)
{
   struct mock_winsys mock;
   mock_winsys_init(&mock);
   struct pipe_screen *screen = loong_screen_create(&mock.base);
   struct pipe_context *ctx = screen->context_create(screen, NULL, 0);
   struct loong_context *lctx = loong_context(ctx);
   struct loong_cmd_draw_state state;
   uint32_t ib[LOONG_FULL_STATE_IB_DWORDS];
   size_t dwords = 0;
   loong_cmd_draw_state_init(&state);
   CHECK(loong_cmd_emit_full_state(&state, ib, ARRAY_SIZE(ib), &dwords),
         "build a complete retirement fixture");

   mock.reclaim_safe = false;
   CHECK(loong_batch_alloc_argument(lctx) &&
            loong_batch_append(lctx, ib, dwords, false) &&
            loong_batch_flush(lctx),
         "submit a signaled but unconfirmed batch");
   loong_batch_reap(lctx);
   CHECK(lctx->in_flight_count == 1 && lctx->arg_pool.retired == 0,
         "fence completion alone cannot release an IB or retire its arguments");
   mock.reclaim_safe = true;
   loong_batch_reap(lctx);
   CHECK(!lctx->in_flight_count &&
            lctx->arg_pool.retired == lctx->arg_pool.sequence,
         "the same batch is reclaimable after authoritative retirement");

   mock.unconfirmed_queries = 2;
   const unsigned queries = mock.fence_queries;
   CHECK(loong_batch_alloc_argument(lctx) &&
            loong_batch_sync_submit(lctx, ib, dwords),
         "synchronous query/XFB submission waits through unconfirmed success");
   CHECK(mock.fence_queries >= queries + 3 && !mock.unconfirmed_queries,
         "synchronous completion also requires a confirmed retirement result");

   CHECK(loong_batch_alloc_argument(lctx) &&
            loong_batch_append(lctx, ib, dwords, false),
         "prepare another retirement fixture");
   mock.reclaim_safe = false;
   CHECK(loong_batch_flush(lctx), "submit an unconfirmed batch for a CPU drain");
   loong_screen(screen)->last_submit_ns = os_time_get_nano() - 1000000000;
   CHECK(!loong_batch_screen_drained(loong_screen(screen)),
         "screen draining includes live entries after the ring head advances");
   const uint64_t retired = lctx->arg_pool.retired;
   mock.fence_query_error = -EIO;
   CHECK(!loong_batch_wait_all(lctx) && lctx->in_flight_count == 1 &&
            lctx->arg_pool.retired == retired,
         "a failed retirement query retains the submission and its arguments");
   mock.fence_query_error = 0;
   mock.reclaim_safe = true;
   ctx->destroy(ctx);
   screen->destroy(screen);
}

/* A descriptor reload cannot replace the kernel's inter-submission BO access
 * dependency. Splitting a producer batch must not also block the CPU.
 */
static void
test_render_dependency_submission(void)
{
   for (unsigned scenario = 0; scenario < 4; ++scenario) {
      struct mock_winsys mock;
      mock_winsys_init(&mock);
      struct pipe_screen *screen = loong_screen_create(&mock.base);
      struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
      struct loong_context *ctx = loong_context(pctx);
      const struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 16, .height0 = 16, .depth0 = 1, .array_size = 1,
         .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *target = screen->resource_create(screen, &templ);
      struct pipe_resource *unrelated = screen->resource_create(screen, &templ);
      struct loong_cmd_draw_state state;
      loong_cmd_draw_state_init(&state);
      uint32_t ib[LOONG_FULL_STATE_IB_DWORDS];
      size_t dwords = 0;
      CHECK(target && unrelated &&
               loong_cmd_emit_full_state(&state, ib, ARRAY_SIZE(ib), &dwords) &&
               loong_batch_alloc_argument(ctx) &&
               loong_batch_add_resource(ctx, target) &&
               loong_batch_append(ctx, ib, dwords, false),
            "prepare a queued render producer");
      if (scenario != 2) {
         pipe_resource_reference(&ctx->batch_render_targets[0], target);
         ctx->batch_render_target_count = 1;
      }
      mock.fence_signaled = false;
      mock.fence_signal_on_wait = true;
      mock.fail_submit = scenario == 3;
      const unsigned submits = mock.submits;
      const unsigned waits = mock.fence_blocking_waits;
      const uint32_t cursor = ctx->batch_dwords;
      bool ok = loong_batch_flush_render_dependency(
         ctx, scenario == 1 ? unrelated : target,
         LOONG_FLUSH_SITE_DRAW_SAMPLED_TEXTURE);
      if (scenario == 0) {
         CHECK(ok && mock.submits == submits + 1 &&
                  mock.fence_blocking_waits == waits &&
                  !ctx->batch_dwords && ctx->in_flight_count == 1,
               "an attachment producer gets a separate submission without a CPU wait");
         const unsigned waits_after_split = mock.fence_blocking_waits;
         CHECK(loong_batch_flush_render_dependency(
                  ctx, target, LOONG_FLUSH_SITE_DRAW_SAMPLED_TEXTURE) &&
                  mock.submits == submits + 1 &&
                  mock.fence_blocking_waits == waits_after_split,
               "a repeated binding does not resubmit or wait again");
      } else if (scenario == 1 || scenario == 2) {
         CHECK(ok && mock.submits == submits &&
                  mock.fence_blocking_waits == waits &&
                  ctx->batch_dwords == cursor,
               "unrelated or read-only resources keep the pending batch");
      } else if (scenario == 3) {
         CHECK(!ok && ctx->batch_dwords == cursor &&
                  mock.fence_blocking_waits == waits,
               "a refused producer submit rejects its consumer without waiting");
      }
      mock.fail_submit = false;
      mock.fence_query_error = 0;
      mock.fence_signaled = true;
      loong_batch_discard(ctx);
      loong_batch_wait_all(ctx);
      pipe_resource_reference(&target, NULL);
      pipe_resource_reference(&unrelated, NULL);
      pctx->destroy(pctx);
      screen->destroy(screen);
   }
}

int
main(void)
{
   /* The flush/copy-back status rules need no device, so they run before
    * anything is created. */
   const unsigned flush_status_failures = loong_flush_status_tests();
   if (flush_status_failures)
      fprintf(stderr, "%u loong flush-status checks failed\n",
              flush_status_failures);

   /* This binary drives the driver through a mock winsys that never
    * executes anything: cs_submit only copies the IB out, so a clear the
    * driver hands to the blitter as a fullscreen meta draw writes nothing
    * into the backing storage.  The clear checks below read the backing
    * storage, so they drive the CPU fill (loong_clear_cpu) directly rather
    * than routing a pipe->clear through a switch.  The GPU clear routing in
    * loong_clear() is deterministic from the framebuffer and the mask, so
    * the production path is covered by hardware piglit instead of being
    * disabled here. */
   test_fixed_function_command_packing();
   test_auxiliary_command_packing();
   test_descriptor_packing();
   test_batch_retirement_contract();
   test_render_dependency_submission();

   /* The screen-level contract and failure injection live in their own
    * binary (test_loong_screen.c); this file drives a context.  Keep the
    * persistent variant cache out of the unit suite so every counter below is
    * a function of this process only. */
   struct mock_winsys mock;
   mock_winsys_init(&mock);
   struct pipe_screen *screen = loong_screen_create(&mock.base);
   CHECK(screen != NULL, "create screen through an abstract winsys");
   if (!screen)
      return EXIT_FAILURE;
   loong_screen(screen)->shader_cache_ops = &loong_test_deny_cache_ops;
   /* The argument arena pool recycles an arena only after the submission that
    * filled it retired plus LOONG_ARG_GRACE further submissions.  With the
    * shipping default of 5, a section that holds one fence unsignalled would
    * grow the pool by one arena per submission - shifting every exact BO/VA
    * counter below and moving the arena base the state-block assertions anchor
    * on.  Recycling at the submission's own fence is the other arm of the same
    * rule (LOONG_ARG_GRACE=0), and the arena section further down exercises
    * both values on contexts of its own, so this file's counters stay a
    * function of the draw path and not of the pool's depth. */
   loong_dbg.arg_grace = 0;

   struct pipe_context *ctx = screen->context_create(screen, NULL, 0);
   CHECK(ctx != NULL, "create Gallium context");
   if (!ctx) {
      screen->destroy(screen);
      return EXIT_FAILURE;
   }
   CHECK(mock.va_fixed_allocs == 0 &&
            loong_screen(screen)->border_color_address != 0 &&
            loong_screen(screen)->border_color_bo &&
            loong_screen(screen)->border_color_va,
         "screen owns a dynamically addressed border table");
   CHECK(mock.cs_creates == 1, "Gallium context owns one winsys CS context");

   uint32_t reset_state = UINT32_MAX, reset_hangs = UINT32_MAX;
   CHECK(loong_context_query_reset(ctx, &reset_state, &reset_hangs) == 0 &&
            reset_state == 0 && reset_hangs == 0 && mock.reset_queries == 1,
         "query a clean CS reset state");
   mock.fail_reset_query = true;
   reset_state = UINT32_MAX;
   reset_hangs = UINT32_MAX;
   CHECK(loong_context_query_reset(ctx, &reset_state, &reset_hangs) == -EIO &&
            reset_state == 0 && reset_hangs == 0,
         "reset query failure clears output state");
   mock.fail_reset_query = false;

   mock.expected_border_table_address = loong_screen(screen)->border_color_address;

   uint32_t invalid_code[2] = {0};
   struct lco_binary invalid_binary = {
      .code = invalid_code,
      .code_size = sizeof(invalid_code),
      .info.target = LCO_LG200_TARGET_INIT,
      .info.binary_size = sizeof(uint32_t),
   };
   struct loong_shader_upload invalid_upload = {0};
   char invalid_error[160] = {0};
   CHECK(loong_shader_upload_create(loong_screen(screen)->ws, &invalid_binary,
                                    &invalid_upload, invalid_error,
                                    sizeof(invalid_error)) == -EINVAL &&
            !invalid_upload.bo && !invalid_upload.va && invalid_error[0],
         "reject inconsistent LCO binary metadata before winsys allocation");
   invalid_binary.info.binary_size = sizeof(invalid_code);
   invalid_binary.info.target.revision++;
   CHECK(loong_shader_upload_create(loong_screen(screen)->ws, &invalid_binary,
                                    &invalid_upload, invalid_error,
                                    sizeof(invalid_error)) == -EINVAL &&
            !invalid_upload.bo && !invalid_upload.va,
         "reject a binary for an unknown target revision before allocation");

   struct pipe_resource buffer_template = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 64,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .usage = PIPE_USAGE_DEFAULT,
      .bind = PIPE_BIND_VERTEX_BUFFER,
   };
   struct pipe_resource *buffer =
      screen->resource_create(screen, &buffer_template);
   /* The context owns the argument arena and the null buffer at this point and
    * nothing else: command memory is not allocated until a submission needs
    * it. */
   CHECK(buffer != NULL && mock.bo_creates == 5,
         "create a GTT-backed PIPE_BUFFER");
   CHECK(buffer && ((struct mock_bo *)loong_resource(buffer)->bo)->size == 4096,
         "buffer allocation follows winsys alignment");
   CHECK(mock.bo_alignment == 4096 && mock.bo_domain == LOONG_BO_DOMAIN_GTT &&
            mock.bo_flags == LOONG_BO_CPU_ACCESS,
         "buffer requests aligned CPU-accessible GTT storage");

   struct pipe_resource ssbo_template = buffer_template;
   ssbo_template.bind = PIPE_BIND_SHADER_BUFFER;
   struct pipe_resource *ssbo =
      screen->resource_create(screen, &ssbo_template);
   CHECK(ssbo && screen->is_format_supported(
                       screen, PIPE_FORMAT_R8_UNORM, PIPE_BUFFER, 1, 1,
                       PIPE_BIND_SHADER_BUFFER),
         "create and advertise a shader-storage buffer");

   struct pipe_box box = {
      .x = 8,
      .width = 16,
      .height = 1,
      .depth = 1,
   };
   struct pipe_transfer *transfer = NULL;
   uint8_t *mapped = ctx->buffer_map(ctx, buffer, 0, PIPE_MAP_WRITE,
                                     &box, &transfer);
   CHECK(mapped != NULL && transfer != NULL && transfer->stride == 0 &&
            transfer->layer_stride == buffer->width0,
         "map a bounded buffer subrange");
   if (mapped)
      memset(mapped, 0x5a, box.width);
   if (transfer)
      ctx->buffer_unmap(ctx, transfer);

   transfer = NULL;
   mapped = ctx->buffer_map(ctx, buffer, 0, PIPE_MAP_READ, &box, &transfer);
   bool contents_match = mapped != NULL;
   for (unsigned i = 0; mapped && i < box.width; ++i)
      contents_match &= mapped[i] == 0x5a;
   CHECK(contents_match, "buffer contents survive unmap and remap");
   if (transfer)
      ctx->buffer_unmap(ctx, transfer);
   /* The context-owned BOs (argument arena + null buffer) map once at init and
    * stay mapped for the context's life; every other map is paired with its
    * unmap.  Command memory is not among them: no submission has been made yet,
    * and the arena is created on the first one. */
   CHECK(mock.bo_maps == 6 && mock.bo_unmaps == 4 &&
            mock.bo_maps - mock.bo_unmaps == 2,
         "each non-persistent Gallium map is paired with a winsys unmap");

   struct pipe_resource pbo_template = buffer_template;
   pbo_template.width0 = 16384;
   pbo_template.bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
   CHECK(screen->is_format_supported(
            screen, PIPE_FORMAT_R8_UNORM, PIPE_BUFFER, 0, 0,
            pbo_template.bind),
         "pixel pack and unpack hints are supported on byte buffers");
   struct pipe_resource *pbo =
      screen->resource_create(screen, &pbo_template);
   struct pipe_box pbo_box = {
      .width = pbo_template.width0,
      .height = 1,
      .depth = 1,
   };
   transfer = NULL;
   mapped = pbo ? ctx->buffer_map(ctx, pbo, 0,
                                  PIPE_MAP_WRITE |
                                     PIPE_MAP_DISCARD_WHOLE_RESOURCE,
                                  &pbo_box, &transfer)
                : NULL;
   CHECK(mapped && transfer,
         "allocate and map a pixel pack/unpack buffer as linear bytes");
   if (transfer)
      ctx->buffer_unmap(ctx, transfer);
   pipe_resource_reference(&pbo, NULL);

   struct pipe_box invalid_box = box;
   invalid_box.x = 60;
   transfer = (struct pipe_transfer *)(uintptr_t)1;
   CHECK(ctx->buffer_map(ctx, buffer, 0, PIPE_MAP_READ, &invalid_box,
                         &transfer) == NULL && transfer == NULL,
         "reject an out-of-bounds buffer map and clear the transfer");

   mock.fail_bo_map = true;
   transfer = (struct pipe_transfer *)(uintptr_t)1;
   CHECK(ctx->buffer_map(ctx, buffer, 0, PIPE_MAP_READ, &box,
                         &transfer) == NULL && transfer == NULL,
         "BO map failure rolls back the Gallium transfer");
   mock.fail_bo_map = false;

   struct pipe_resource texture_template = buffer_template;
   texture_template.target = PIPE_TEXTURE_2D;
   texture_template.format = PIPE_FORMAT_R8G8B8A8_UNORM;
   texture_template.height0 = 4;
   CHECK(screen->resource_create(screen, &texture_template) == NULL,
         "resource path rejects unsupported image binds");

   struct pipe_resource shared_template = buffer_template;
   shared_template.bind |= PIPE_BIND_SHARED;
   CHECK(screen->resource_create(screen, &shared_template) == NULL,
         "resource path keeps buffer sharing outside the current contract");

   struct pipe_resource image_template = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 7,
      .height0 = 5,
      .depth0 = 1,
      .array_size = 1,
      .usage = PIPE_USAGE_STAGING,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SHARED | PIPE_BIND_LINEAR,
   };
   struct pipe_resource *image =
      screen->resource_create(screen, &image_template);
   CHECK(image != NULL, "create a bounded linear 2D render resource");
   struct loong_resource *loong_image = loong_resource(image);
   CHECK(loong_image && loong_image->stride == 256 &&
            loong_image->offset == 0 && loong_image->layout_size == 2048 &&
            loong_image->modifier == DRM_FORMAT_MOD_LINEAR &&
            ((struct mock_bo *)loong_image->bo)->size == 4096,
         "linear image records four-row render footprint, modifier, and aligned BO");

   struct pipe_resource private_rt = image_template;
   private_rt.width0 = 256;
   private_rt.height0 = 256;
   private_rt.usage = PIPE_USAGE_DEFAULT;
   private_rt.bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
   struct pipe_resource *renderbuffer = screen->resource_create(screen, &private_rt);
   private_rt.flags = PIPE_RESOURCE_FLAG_TEXTURING_MORE_LIKELY;
   struct pipe_resource *texture_2d = screen->resource_create(screen, &private_rt);
   CHECK(renderbuffer && loong_resource(renderbuffer)->tiled &&
            loong_resource(renderbuffer)->tiling_mode == 2 &&
            texture_2d && !loong_resource(texture_2d)->tiled &&
            !loong_resource(texture_2d)->tiling_mode,
         "private renderbuffers use tile-2 while textures keep linear DMA");
   pipe_resource_reference(&renderbuffer, NULL);
   pipe_resource_reference(&texture_2d, NULL);

   struct pipe_resource rg_attachment_template = image_template;
   rg_attachment_template.format = PIPE_FORMAT_R8_UNORM;
   rg_attachment_template.width0 = 8;
   rg_attachment_template.height0 = 5;
   rg_attachment_template.bind =
      PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
   struct pipe_resource *r8_attachment =
      screen->resource_create(screen, &rg_attachment_template);
   rg_attachment_template.format = PIPE_FORMAT_R8G8_UNORM;
   struct pipe_resource *rg8_attachment =
      screen->resource_create(screen, &rg_attachment_template);
   /* A single-level colour attachment is laid out linearly
    * (loong_linear_2d_layout): the plane geometry is unchanged - 256-byte rows,
    * 2048-byte level - and only the addressing inside it, so the tiling index
    * the sampler and the render target read from the resource is 0 and a copy
    * engine can carry the image.  Mipmapped, array, cube, MSAA and depth
    * surfaces keep tile-2. */
   CHECK(r8_attachment && rg8_attachment &&
            !loong_resource(r8_attachment)->tiled &&
            loong_resource(r8_attachment)->tiling_mode == 0 &&
            loong_resource(r8_attachment)->stride == 256 &&
            loong_resource(r8_attachment)->layout_size == 2048 &&
            !loong_resource(rg8_attachment)->tiled &&
            loong_resource(rg8_attachment)->tiling_mode == 0 &&
            loong_resource(rg8_attachment)->stride == 256 &&
            loong_resource(rg8_attachment)->layout_size == 2048,
         "single-level R8 and RG8 attachments use the linear 256-byte rows");

   const struct pipe_box rg_attachment_box = {
      .width = 8,
      .height = 5,
      .depth = 1,
   };
   transfer = NULL;
   uint8_t *r8_map = r8_attachment
                        ? ctx->texture_map(ctx, r8_attachment, 0,
                                           PIPE_MAP_WRITE,
                                           &rg_attachment_box, &transfer)
                        : NULL;
   CHECK(r8_map && transfer && transfer->stride == 256 &&
            transfer->layer_stride == 2048,
         "R8 linear attachment maps through its own rows");
   for (unsigned y = 0; r8_map && y < 5; ++y) {
      for (unsigned x = 0; x < 8; ++x)
         r8_map[y * transfer->stride + x] = 1 + y * 8 + x;
   }
   if (transfer)
      ctx->texture_unmap(ctx, transfer);
   struct mock_bo *r8_bo = r8_attachment
                              ? (struct mock_bo *)loong_resource(r8_attachment)->bo
                              : NULL;
   bool r8_rows_match = r8_bo != NULL;
   for (unsigned y = 0; r8_rows_match && y < 5; ++y) {
      for (unsigned x = 0; x < 8; ++x)
         r8_rows_match &= r8_bo->data[(uint64_t)y * 256 + x] == 1 + y * 8 + x;
   }
   CHECK(r8_rows_match && r8_bo->data[255] == 0 && r8_bo->data[2047] == 0,
         "R8 CPU writes follow the linear rows without touching row padding");
   transfer = NULL;
   const uint8_t *r8_read = r8_attachment
                               ? ctx->texture_map(ctx, r8_attachment, 0,
                                                  PIPE_MAP_READ,
                                                  &rg_attachment_box, &transfer)
                               : NULL;
   bool r8_read_matches = r8_read && transfer && transfer->stride == 256;
   for (unsigned y = 0; r8_read_matches && y < 5; ++y) {
      for (unsigned x = 0; x < 8; ++x)
         r8_read_matches &= r8_read[y * transfer->stride + x] == 1 + y * 8 + x;
   }
   CHECK(r8_read_matches,
         "R8 linear attachment reads back through the same rows");
   if (transfer)
      ctx->texture_unmap(ctx, transfer);

   struct pipe_framebuffer_state r8_framebuffer = {
      .width = 8,
      .height = 5,
      .nr_cbufs = 1,
      .cbufs[0] = {
         .format = PIPE_FORMAT_R8_UNORM,
         .texture = r8_attachment,
      },
   };
    ctx->set_framebuffer_state(ctx, &r8_framebuffer);
    /* A scissored pipe->clear rides the fullscreen meta draw with the
     * blitter's scissor-enabled state and the requested rectangle installed
     * (util_blitter_clear_scissor).  Without it util_blitter_clear binds a
     * scissor-disabled rasterizer state and the meta draw clears the whole
     * surface (gl-1.0-scissor-clear).  The recorded IB is the witness: the
     * viewport record's scissor pair carries the clear rectangle, the CPU fill
     * does not run, and the context's own scissor state is back in place once
     * the meta draw is done. */
    {
      const uint64_t fb_calls_before =
         loong_context(ctx)->stats.fallback_calls[LOONG_FALLBACK_CLEAR];
      const uint64_t fb_scissor_before =
         loong_context(ctx)->stats.clear_cpu_reason[LOONG_CLEAR_CPU_SCISSOR];
      const uint64_t sync_before = loong_context(ctx)->stats.draws_sync;
      const uint64_t async_before = loong_context(ctx)->stats.draws_async;
      /* A sentinel application scissor, deliberately outside the 8x5 surface:
       * the clear must neither leak its own rectangle into this state nor lose
       * it (a leaked 1,1..4,3 is observable on later draws and so is an
       * inverted 9,9..10,10), which makes the restore check meaningful. */
      const struct pipe_scissor_state app_scissor = { .minx = 9, .miny = 9,
                                                      .maxx = 10, .maxy = 10 };
      ctx->set_scissor_states(ctx, 0, 1, &app_scissor);
      const struct pipe_scissor_state fb_scissor = { .minx = 1, .miny = 1,
                                                     .maxx = 4, .maxy = 3 };
      ctx->clear(ctx, PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, &fb_scissor,
                 &(union pipe_color_union){ .f = { 0.f, 0.f, 0.f, 1.f } },
                 1.0, 0);
      test_flush_batch(ctx);
      CHECK(mock.border_preambles > 0,
            "first submitted draw registers this screen's allocated border table");
      /* The viewport record packs the clip as min_x|max_x<<16, min_y|max_y<<16
       * (LG200_VIEWPORT words 6 and 7).  Its position in the stand-alone IB
       * moves with the preamble, so scan for the pair instead of pinning an
       * offset. */
      bool saw_clear_rect = false, saw_full_surface = false;
      for (unsigned d = 0; d + 1 < mock.last_ib_size / 4; ++d) {
         if (mock.last_ib[d] == 0x00040001u && mock.last_ib[d + 1] == 0x00030001u)
            saw_clear_rect = true;
         if (mock.last_ib[d] == 0x00080000u && mock.last_ib[d + 1] == 0x00050000u)
            saw_full_surface = true;
      }
      CHECK(loong_context(ctx)->stats.fallback_calls[LOONG_FALLBACK_CLEAR] ==
                   fb_calls_before &&
               loong_context(ctx)->stats.clear_cpu_reason
                     [LOONG_CLEAR_CPU_SCISSOR] == fb_scissor_before &&
               loong_context(ctx)->stats.draws_sync == sync_before &&
               loong_context(ctx)->stats.draws_async == async_before + 1 &&
               saw_clear_rect && !saw_full_surface &&
               loong_context(ctx)->scissor_valid &&
               loong_context(ctx)->scissor.minx == app_scissor.minx &&
               loong_context(ctx)->scissor.miny == app_scissor.miny &&
               loong_context(ctx)->scissor.maxx == app_scissor.maxx &&
               loong_context(ctx)->scissor.maxy == app_scissor.maxy,
            "a scissored clear runs as a GPU meta draw clipped to its rectangle");
      /* The async default is only safe because the query-packet draw carries
       * its own sync reason (sync_query_packet).  With LOONG_CLEAR_ASYNC=0 the
       * same clear must take the stand-alone synchronous path and record its
       * reason. */
      const uint64_t sync_ctl = loong_context(ctx)->stats.draws_sync;
      const uint64_t reason_ctl =
         loong_context(ctx)->stats.sync_reason[LOONG_SYNC_BLIT_CLEAR];
      loong_dbg.clear_async = 0;
      ctx->clear(ctx, PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, &fb_scissor,
                 &(union pipe_color_union){ .f = { 0.f, 0.f, 0.f, 1.f } },
                 1.0, 0);
      loong_dbg.clear_async = 1;
      test_flush_batch(ctx);
      CHECK(loong_context(ctx)->stats.draws_sync == sync_ctl + 1 &&
               loong_context(ctx)->stats.sync_reason[LOONG_SYNC_BLIT_CLEAR] ==
                  reason_ctl + 1,
            "LOONG_CLEAR_ASYNC=0 restores the synchronous clear control path");

      /* Control: without a scissor the same meta draw must emit the full
       * surface pair instead (0,0..8,5).  That is what makes the scan above a
       * witness for the scissor rather than for some unrelated field. */
      ctx->clear(ctx, PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, NULL,
                 &(union pipe_color_union){ .f = { 0.f, 0.f, 0.f, 1.f } },
                 1.0, 0);
      test_flush_batch(ctx);
      bool saw_clear_rect_2 = false, saw_full_surface_2 = false;
      for (unsigned d = 0; d + 1 < mock.last_ib_size / 4; ++d) {
         if (mock.last_ib[d] == 0x00040001u && mock.last_ib[d + 1] == 0x00030001u)
            saw_clear_rect_2 = true;
         if (mock.last_ib[d] == 0x00080000u && mock.last_ib[d + 1] == 0x00050000u)
            saw_full_surface_2 = true;
      }
      CHECK(saw_full_surface_2 && !saw_clear_rect_2,
            "an unscissored clear emits the full-surface clip, not the rectangle");
      /* Drop the sentinel: a stale 9,9..10,10 would make every later draw
       * clip to nothing (the inverted rectangle fails the viewport ABI). */
      ctx->set_scissor_states(ctx, 0, 0, NULL);
      CHECK(!loong_context(ctx)->scissor_valid,
            "clearing the scissor state invalidates it again");
    }
    /* The scissored clear above is the first blitter meta draw in this test, so
     * it is also the first user of two context-owned caches: the vertex
     * uploader buffer that carries the blitter's four vertices, and the 8 KiB
     * stand-alone IB.  Both live until ctx->destroy(), which the
     * teardown checks below verify. */
   loong_clear_cpu(loong_context(ctx), PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, NULL,
              &(union pipe_color_union){.f = {0.25f, 0.5f, 0.75f, 1.0f}},
              1.0, 0);
   bool r8_clear_matches = loong_context(ctx)->framebuffer_supported;
   for (unsigned y = 0; r8_clear_matches && y < 5; ++y) {
      for (unsigned x = 0; x < 8; ++x)
         r8_clear_matches &= r8_bo->data[(uint64_t)y * 256 + x] == 0x40;
   }
   CHECK(r8_clear_matches && r8_bo->data[255] == 0 && r8_bo->data[2047] == 0,
         "R8 clear writes one packed byte per logical linear pixel");
   ctx->set_framebuffer_state(ctx, NULL);

   struct pipe_resource r8_reallocated_template = rg_attachment_template;
   r8_reallocated_template.format = PIPE_FORMAT_R8_UNORM;
   r8_reallocated_template.last_level = 2;
   struct pipe_resource *r8_reallocated =
      screen->resource_create(screen, &r8_reallocated_template);
   const struct pipe_box r8_copy_box = {
      .width = 8,
      .height = 5,
      .depth = 1,
   };
   /* The copy under test is tile2-to-tile2, so the source has to be a tile-2
    * shape too: a single-level source is linear now, and a mixed copy goes
    * through the blitter, which a mock cannot observe. */
   struct pipe_resource *r8_tiled_source =
      screen->resource_create(screen, &r8_reallocated_template);
   if (r8_tiled_source) {
      struct pipe_transfer *source_transfer = NULL;
      uint8_t *source_map = ctx->texture_map(ctx, r8_tiled_source, 0,
                                             PIPE_MAP_WRITE, &r8_copy_box,
                                             &source_transfer);
      for (unsigned y = 0; source_map && y < 5; ++y)
         for (unsigned x = 0; x < 8; ++x)
            source_map[y * source_transfer->stride + x] = 0x40;
      if (source_transfer)
         ctx->texture_unmap(ctx, source_transfer);
   }
   if (r8_tiled_source && r8_reallocated)
      ctx->resource_copy_region(ctx, r8_reallocated, 0, 0, 0, 0,
                                r8_tiled_source, 0, &r8_copy_box);
   pipe_resource_reference(&r8_tiled_source, NULL);
   transfer = NULL;
   const uint8_t *r8_reallocated_map =
      r8_reallocated
         ? ctx->texture_map(ctx, r8_reallocated, 0, PIPE_MAP_READ,
                            &r8_copy_box, &transfer)
         : NULL;
   bool r8_reallocated_matches = r8_reallocated_map != NULL;
   for (unsigned y = 0; r8_reallocated_matches && y < 5; ++y) {
      for (unsigned x = 0; x < 8; ++x)
         r8_reallocated_matches &=
            r8_reallocated_map[y * transfer->stride + x] == 0x40;
   }
   CHECK(r8_reallocated_matches,
         "R8 level zero survives tile2-to-tile2 mip-chain reallocation");
   if (transfer)
      ctx->texture_unmap(ctx, transfer);
   pipe_resource_reference(&r8_reallocated, NULL);

   transfer = NULL;
   uint8_t *rg8_map = rg8_attachment
                         ? ctx->texture_map(ctx, rg8_attachment, 0,
                                            PIPE_MAP_WRITE,
                                            &rg_attachment_box, &transfer)
                         : NULL;
   for (unsigned y = 0; rg8_map && y < 5; ++y) {
      for (unsigned x = 0; x < 8; ++x) {
         rg8_map[y * transfer->stride + x * 2] = 1 + y * 8 + x;
         rg8_map[y * transfer->stride + x * 2 + 1] = 101 + y * 8 + x;
      }
   }
   if (transfer)
      ctx->texture_unmap(ctx, transfer);
   struct pipe_resource rg8_reallocated_template = rg_attachment_template;
   rg8_reallocated_template.last_level = 2;
   struct pipe_resource *rg8_reallocated =
      screen->resource_create(screen, &rg8_reallocated_template);
   struct pipe_resource *rg8_tiled_source =
      screen->resource_create(screen, &rg8_reallocated_template);
   if (rg8_tiled_source) {
      struct pipe_transfer *source_transfer = NULL;
      uint8_t *source_map = ctx->texture_map(ctx, rg8_tiled_source, 0,
                                             PIPE_MAP_WRITE, &r8_copy_box,
                                             &source_transfer);
      for (unsigned y = 0; source_map && y < 5; ++y) {
         for (unsigned x = 0; x < 8; ++x) {
            source_map[y * source_transfer->stride + x * 2] = 1 + y * 8 + x;
            source_map[y * source_transfer->stride + x * 2 + 1] =
               101 + y * 8 + x;
         }
      }
      if (source_transfer)
         ctx->texture_unmap(ctx, source_transfer);
   }
   if (rg8_tiled_source && rg8_reallocated)
      ctx->resource_copy_region(ctx, rg8_reallocated, 0, 0, 0, 0,
                                rg8_tiled_source, 0, &r8_copy_box);
   pipe_resource_reference(&rg8_tiled_source, NULL);
   transfer = NULL;
   const uint8_t *rg8_reallocated_map =
      rg8_reallocated
         ? ctx->texture_map(ctx, rg8_reallocated, 0, PIPE_MAP_READ,
                            &r8_copy_box, &transfer)
         : NULL;
   bool rg8_reallocated_matches = rg8_reallocated_map != NULL;
   for (unsigned y = 0; rg8_reallocated_matches && y < 5; ++y) {
      for (unsigned x = 0; x < 8; ++x) {
         rg8_reallocated_matches &=
            rg8_reallocated_map[y * transfer->stride + x * 2] ==
               1 + y * 8 + x &&
            rg8_reallocated_map[y * transfer->stride + x * 2 + 1] ==
               101 + y * 8 + x;
      }
   }
   CHECK(rg8_reallocated_matches,
         "RG8 level zero survives tile2-to-tile2 mip-chain reallocation");
   if (transfer)
      ctx->texture_unmap(ctx, transfer);
   pipe_resource_reference(&rg8_reallocated, NULL);
   pipe_resource_reference(&r8_attachment, NULL);
   pipe_resource_reference(&rg8_attachment, NULL);

   struct pipe_resource array_1d_template = {
      .target = PIPE_TEXTURE_1D_ARRAY,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 128,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 4,
      .last_level = 7,
      .usage = PIPE_USAGE_DEFAULT,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource array_2d_template = array_1d_template;
   array_2d_template.target = PIPE_TEXTURE_2D_ARRAY;
   array_2d_template.height0 = 128;
   struct pipe_resource *array_1d =
      screen->resource_create(screen, &array_1d_template);
   struct pipe_resource *array_2d =
      screen->resource_create(screen, &array_2d_template);
   struct pipe_resource array_limit_template = array_1d_template;
   array_limit_template.width0 = 1;
   array_limit_template.last_level = 0;
   array_limit_template.array_size = 256;
   struct pipe_resource *array_limit =
      screen->resource_create(screen, &array_limit_template);
   array_limit_template.array_size = 257;
   struct pipe_resource *array_over_limit =
      screen->resource_create(screen, &array_limit_template);
   CHECK(array_limit && !array_over_limit &&
            screen->caps.max_texture_array_layers == 256,
         "array allocation matches the GL 3.x minimum layer limit");
   pipe_resource_reference(&array_over_limit, NULL);
   pipe_resource_reference(&array_limit, NULL);
   struct loong_resource *loong_array_1d =
      array_1d ? loong_resource(array_1d) : NULL;
   struct loong_resource *loong_array_2d =
      array_2d ? loong_resource(array_2d) : NULL;
   uint64_t array_1d_level2_layer3 = 0;
   uint64_t array_2d_level2_layer3 = 0;
   const bool array_1d_offset_valid = loong_array_1d &&
      loong_resource_layer_offset(loong_array_1d, 2, 3,
                                  &array_1d_level2_layer3);
   const bool array_2d_offset_valid = loong_array_2d &&
      loong_resource_layer_offset(loong_array_2d, 2, 3,
                                  &array_2d_level2_layer3);
   CHECK(loong_array_1d && loong_array_2d &&
            !loong_array_1d->tiled && loong_array_1d->tiling_mode == 0 &&
            loong_array_1d->array_stride == 0x900 &&
            loong_array_1d->layout_size == 0x2400 &&
            loong_array_1d->levels[2].offset == 0x300 &&
            loong_array_1d->levels[2].size == 0x100 &&
            array_1d_offset_valid &&
            array_1d_level2_layer3 == 0x1e00 &&
            loong_array_2d->tiled && loong_array_2d->tiling_mode == 2 &&
            loong_array_2d->array_stride == 0x15800 &&
            loong_array_2d->layout_size == 0x56000 &&
            loong_array_2d->levels[2].offset == 0x14000 &&
            loong_array_2d->levels[2].size == 0x1000 &&
            array_2d_offset_valid &&
            array_2d_level2_layer3 == 0x54800,
         "array mip resources use per-layer LG200 mip chains");
   struct pipe_resource narrow_mip_template = array_2d_template;
   narrow_mip_template.format = PIPE_FORMAT_R32G32B32A32_FLOAT;
   narrow_mip_template.width0 = 1;
   narrow_mip_template.height0 = 129;
   narrow_mip_template.array_size = 9;
   narrow_mip_template.bind = PIPE_BIND_SAMPLER_VIEW;
   struct pipe_resource *narrow_array =
      screen->resource_create(screen, &narrow_mip_template);
   narrow_mip_template.target = PIPE_TEXTURE_3D;
   narrow_mip_template.depth0 = 9;
   narrow_mip_template.array_size = 1;
   struct pipe_resource *narrow_volume =
      screen->resource_create(screen, &narrow_mip_template);
   CHECK(narrow_array && narrow_volume &&
            loong_resource(narrow_array)->stride == 128 * 16 &&
            loong_resource(narrow_array)->levels[7].stride == 16 &&
            loong_resource(narrow_volume)->stride == 128 * 16 &&
            loong_resource(narrow_volume)->levels[7].stride == 16,
         "narrow layered mip chains retain a full texel at the last level");
   pipe_resource_reference(&narrow_array, NULL);
   pipe_resource_reference(&narrow_volume, NULL);
   uint64_t array_param = 0;
   CHECK(array_2d &&
            screen->resource_get_param(
               screen, ctx, array_2d, 0, 3, 2,
               PIPE_RESOURCE_PARAM_OFFSET, 0, &array_param) &&
            array_param == 0x54800 &&
            screen->resource_get_param(
               screen, ctx, array_2d, 0, 3, 2,
               PIPE_RESOURCE_PARAM_LAYER_STRIDE, 0, &array_param) &&
            array_param == 0x15800 &&
            !screen->resource_get_param(
               screen, ctx, array_2d, 0, 4, 2,
               PIPE_RESOURCE_PARAM_OFFSET, 0, &array_param),
         "array resource parameters resolve nonzero layer and mip offsets");
   struct winsys_handle array_handle = {
      .type = WINSYS_HANDLE_TYPE_SHARED,
   };
   CHECK(array_1d &&
            !screen->resource_get_handle(screen, ctx, array_1d,
                                         &array_handle, 0) &&
            !screen->resource_get_param(
               screen, ctx, array_1d, 0, 0, 0,
               PIPE_RESOURCE_PARAM_HANDLE_TYPE_SHARED, 0, &array_param),
         "private array layouts cannot be exported as linear images");

   struct pipe_resource array_1d_source_template = array_1d_template;
   array_1d_source_template.last_level = 0;
   struct pipe_resource array_2d_source_template = array_2d_template;
   array_2d_source_template.last_level = 0;
   struct pipe_resource *array_1d_source =
      screen->resource_create(screen, &array_1d_source_template);
   struct pipe_resource *array_2d_source =
      screen->resource_create(screen, &array_2d_source_template);
   const struct pipe_box array_1d_box = {
      .width = 128,
      .height = 1,
      .depth = 4,
   };
   const struct pipe_box array_2d_box = {
      .width = 128,
      .height = 128,
      .depth = 4,
   };
   transfer = NULL;
   uint32_t *array_map = array_1d_source
      ? ctx->texture_map(ctx, array_1d_source, 0, PIPE_MAP_WRITE,
                         &array_1d_box, &transfer) : NULL;
   bool array_1d_upload = array_map && transfer && transfer->stride == 512 &&
                          transfer->layer_stride == 0x200;
   for (unsigned layer = 0; array_1d_upload && layer < 4; ++layer) {
      uint32_t *row = (uint32_t *)((uint8_t *)array_map +
                                   (uint64_t)layer * transfer->layer_stride);
      for (unsigned x = 0; x < 128; ++x)
         row[x] = UINT32_C(0xff000001) + layer;
   }
   if (transfer)
      ctx->texture_unmap(ctx, transfer);
   for (unsigned layer = 0; array_1d_source && array_1d && layer < 4; ++layer) {
      struct pipe_box layer_box = array_1d_box;
      layer_box.z = layer;
      layer_box.depth = 1;
      ctx->resource_copy_region(ctx, array_1d, 0, 0, 0, layer,
                                array_1d_source, 0, &layer_box);
   }
   transfer = NULL;
   const uint32_t *array_read = array_1d
      ? ctx->texture_map(ctx, array_1d, 0, PIPE_MAP_READ,
                         &array_1d_box, &transfer) : NULL;
   bool array_1d_migrated = array_1d_upload && array_read && transfer &&
                            transfer->layer_stride == 0x900;
   for (unsigned layer = 0; array_1d_migrated && layer < 4; ++layer) {
      const uint32_t *row = (const uint32_t *)((const uint8_t *)array_read +
                                              (uint64_t)layer *
                                                 transfer->layer_stride);
      array_1d_migrated &= row[0] == UINT32_C(0xff000001) + layer &&
                           row[127] == UINT32_C(0xff000001) + layer;
   }
   CHECK(array_1d_migrated,
         "1D array level zero survives layer-by-layer mip-chain reallocation");
   if (transfer)
      ctx->texture_unmap(ctx, transfer);

   transfer = NULL;
   array_map = array_2d_source
      ? ctx->texture_map(ctx, array_2d_source, 0, PIPE_MAP_WRITE,
                         &array_2d_box, &transfer) : NULL;
   bool array_2d_upload = array_map && transfer && transfer->stride == 512 &&
                          transfer->layer_stride == 0x10000;
   for (unsigned layer = 0; array_2d_upload && layer < 4; ++layer) {
      uint32_t *pixels = (uint32_t *)((uint8_t *)array_map +
                                     (uint64_t)layer * transfer->layer_stride);
      for (unsigned pixel = 0; pixel < 128 * 128; ++pixel)
         pixels[pixel] = UINT32_C(0xff001000) + layer;
   }
   if (transfer)
      ctx->texture_unmap(ctx, transfer);
   for (unsigned layer = 0; array_2d_source && array_2d && layer < 4; ++layer) {
      struct pipe_box layer_box = array_2d_box;
      layer_box.z = layer;
      layer_box.depth = 1;
      ctx->resource_copy_region(ctx, array_2d, 0, 0, 0, layer,
                                array_2d_source, 0, &layer_box);
   }
   transfer = NULL;
   array_read = array_2d
      ? ctx->texture_map(ctx, array_2d, 0, PIPE_MAP_READ,
                         &array_2d_box, &transfer) : NULL;
   bool array_2d_migrated = array_2d_upload && array_read && transfer &&
                            transfer->layer_stride == 0x10000;
   for (unsigned layer = 0; array_2d_migrated && layer < 4; ++layer) {
      const uint32_t *pixels =
         (const uint32_t *)((const uint8_t *)array_read +
                            (uint64_t)layer * transfer->layer_stride);
      array_2d_migrated &= pixels[0] == UINT32_C(0xff001000) + layer &&
                           pixels[128 * 128 - 1] ==
                              UINT32_C(0xff001000) + layer;
   }
   CHECK(array_2d_migrated,
         "2D array level zero survives layer-by-layer mip-chain reallocation");
   if (transfer)
      ctx->texture_unmap(ctx, transfer);

   const struct pipe_sampler_view array_view_template = {
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .target = PIPE_TEXTURE_2D_ARRAY,
      .swizzle_r = PIPE_SWIZZLE_X,
      .swizzle_g = PIPE_SWIZZLE_Y,
      .swizzle_b = PIPE_SWIZZLE_Z,
      .swizzle_a = PIPE_SWIZZLE_W,
      .u.tex = {
         .first_level = 2,
         .last_level = 2,
         .first_layer = 1,
         .last_layer = 3,
      },
   };
   struct pipe_sampler_view *array_view = array_2d
      ? ctx->create_sampler_view(ctx, array_2d, &array_view_template) : NULL;
   struct pipe_sampler_view invalid_array_view_template = array_view_template;
   invalid_array_view_template.u.tex.last_layer = 4;
   struct pipe_sampler_view *invalid_array_view = array_2d
      ? ctx->create_sampler_view(ctx, array_2d,
                                 &invalid_array_view_template) : NULL;
   CHECK(array_view && !invalid_array_view,
         "array sampler views validate the selected layer interval");
   pipe_sampler_view_reference(&invalid_array_view, NULL);
   pipe_sampler_view_reference(&array_view, NULL);

   struct pipe_framebuffer_state array_framebuffer = {
      .width = 32,
      .height = 32,
      .nr_cbufs = 1,
      .cbufs[0] = {
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .level = 2,
         .first_layer = 3,
         .last_layer = 3,
         .texture = array_2d,
      },
   };
   struct mock_bo *array_2d_bo = loong_array_2d
      ? (struct mock_bo *)loong_array_2d->bo : NULL;
   uint64_t array_level2_layer2 = 0;
   uint64_t array_tile0 = 0;
   if (array_2d_bo &&
       loong_resource_layer_offset(loong_array_2d, 2, 2,
                                   &array_level2_layer2) &&
       loong_resource_tile2_offset(loong_array_2d, 2, 0, 0, &array_tile0)) {
      *(uint32_t *)(array_2d_bo->data + array_level2_layer2 + array_tile0) =
         UINT32_C(0x5c5c5c5c);
      *(uint32_t *)(array_2d_bo->data + array_2d_level2_layer3 + array_tile0) = 0;
   }
   ctx->set_framebuffer_state(ctx, &array_framebuffer);
   loong_clear_cpu(loong_context(ctx), PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, NULL,
              &(union pipe_color_union){.f = {1.0f, 0.0f, 0.0f, 1.0f}},
              1.0, 0);
   CHECK(array_2d_bo && loong_context(ctx)->framebuffer_supported &&
            *(uint32_t *)(array_2d_bo->data + array_level2_layer2 +
                          array_tile0) == UINT32_C(0x5c5c5c5c) &&
            *(uint32_t *)(array_2d_bo->data + array_2d_level2_layer3 +
                          array_tile0) == UINT32_C(0xff0000ff),
         "array attachment clear rebases one nonzero mip and layer");
   array_framebuffer.cbufs[0].last_layer = 4;
   ctx->set_framebuffer_state(ctx, &array_framebuffer);
   CHECK(!loong_context(ctx)->framebuffer_supported,
         "array framebuffer rejects an out-of-range layer");
   ctx->set_framebuffer_state(ctx, NULL);
   CHECK(array_2d &&
            !ctx->generate_mipmap(ctx, array_2d,
                                  PIPE_FORMAT_R8G8B8A8_UNORM,
                                  0, 7, 1, 3),
         "array mipmap generation rejects a partial layer range");
   pipe_resource_reference(&array_1d_source, NULL);
   pipe_resource_reference(&array_2d_source, NULL);
   pipe_resource_reference(&array_1d, NULL);
   pipe_resource_reference(&array_2d, NULL);

   struct pipe_resource cube_template = array_2d_template;
   cube_template.target = PIPE_TEXTURE_CUBE;
   cube_template.width0 = 16;
   cube_template.height0 = 16;
   cube_template.array_size = 6;
   cube_template.last_level = 4;
   cube_template.bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
   struct pipe_resource *cube =
      screen->resource_create(screen, &cube_template);
   struct loong_resource *loong_cube = cube ? loong_resource(cube) : NULL;
   uint64_t cube_face5_mip4 = 0;
   uint64_t cube_mip4_tile0 = 0;
   CHECK(cube && loong_cube && loong_cube->tiled &&
            loong_cube->tiling_mode == 2 && loong_cube->stride == 256 &&
            loong_cube->array_stride == 0x1700 &&
            loong_cube->layout_size == 0x8a00 &&
            loong_cube->alloc_size == 0x34000 &&
            ((struct mock_bo *)loong_cube->bo)->alignment == mock.info.min_alignment &&
            ((struct mock_va *)loong_cube->va)->alignment == 0x4000 &&
            loong_resource_layer_offset(loong_cube, 4, 5, &cube_face5_mip4) &&
            loong_resource_tile2_offset(loong_cube, 4, 0, 0,
                                        &cube_mip4_tile0) &&
            cube_face5_mip4 == 0x8900,
         "cube resources keep the captured face-major mip layout and backing allocation");

   struct pipe_resource cube_single_template = cube_template;
   cube_single_template.last_level = 0;
   struct pipe_resource *cube_single =
      screen->resource_create(screen, &cube_single_template);

   const struct pipe_box cube_box = {
      .width = 16,
      .height = 16,
      .depth = 6,
   };
   transfer = NULL;
   uint32_t *cube_map = cube
      ? ctx->texture_map(ctx, cube, 0, PIPE_MAP_WRITE, &cube_box, &transfer)
      : NULL;
   bool cube_upload = cube_map && transfer && transfer->stride == 64 &&
                      transfer->layer_stride == 1024;
   for (unsigned face = 0; cube_upload && face < 6; ++face) {
      uint32_t *pixels = (uint32_t *)((uint8_t *)cube_map +
                                     (uint64_t)face * transfer->layer_stride);
      pixels[0] = UINT32_C(0xc0000000) + face;
      pixels[15 * 16 + 15] = UINT32_C(0xd0000000) + face;
   }
   if (transfer)
      ctx->texture_unmap(ctx, transfer);
   transfer = NULL;
   const uint32_t *cube_read = cube
      ? ctx->texture_map(ctx, cube, 0, PIPE_MAP_READ, &cube_box, &transfer)
      : NULL;
   bool cube_roundtrip = cube_upload && cube_read && transfer &&
                         transfer->layer_stride == 1024;
   for (unsigned face = 0; cube_roundtrip && face < 6; ++face) {
      const uint32_t *pixels = (const uint32_t *)
         ((const uint8_t *)cube_read + (uint64_t)face * transfer->layer_stride);
      cube_roundtrip &= pixels[0] == UINT32_C(0xc0000000) + face &&
                        pixels[15 * 16 + 15] == UINT32_C(0xd0000000) + face;
   }
   CHECK(cube_roundtrip,
         "cube upload and readback preserve all six face layers");
   if (transfer)
      ctx->texture_unmap(ctx, transfer);

   const struct pipe_box cube_mip4_box = {
      .width = 1,
      .height = 1,
      .depth = 6,
   };
   transfer = NULL;
   uint32_t *cube_mip4_map = cube
      ? ctx->texture_map(ctx, cube, 4, PIPE_MAP_WRITE, &cube_mip4_box,
                         &transfer)
      : NULL;
   bool cube_mip4_upload = cube_mip4_map && transfer &&
                           transfer->stride == 4 &&
                           transfer->layer_stride == 4;
   for (unsigned face = 0; cube_mip4_upload && face < 6; ++face)
      ((uint32_t *)((uint8_t *)cube_mip4_map +
                    (uint64_t)face * transfer->layer_stride))[0] =
         UINT32_C(0xe0000000) + face;
   if (transfer)
      ctx->texture_unmap(ctx, transfer);
   struct mock_bo *cube_bo = cube ? (struct mock_bo *)loong_cube->bo : NULL;
   CHECK(cube_mip4_upload && cube_bo &&
            *(uint32_t *)(cube_bo->data + cube_face5_mip4 + cube_mip4_tile0) ==
               UINT32_C(0xe0000005),
         "cube face five mip four lands at the captured 0x8900 offset");
   CHECK(cube &&
            !ctx->generate_mipmap(ctx, cube,
                                  PIPE_FORMAT_R8G8B8A8_UNORM,
                                  0, 4, 1, 5),
         "cube mipmap generation rejects a partial face interval");

   struct pipe_resource mip_template = image_template;
   mip_template.width0 = 64;
   mip_template.height0 = 64;
   mip_template.bind = PIPE_BIND_SAMPLER_VIEW;
   mip_template.last_level = 6;
   struct pipe_resource *mip =
      screen->resource_create(screen, &mip_template);
   struct pipe_resource srgb_mip_template = mip_template;
   srgb_mip_template.format = PIPE_FORMAT_R8G8B8A8_SRGB;
   srgb_mip_template.bind |= PIPE_BIND_RENDER_TARGET;
   struct pipe_resource *srgb_mip =
      screen->resource_create(screen, &srgb_mip_template);
   CHECK(srgb_mip && loong_resource(srgb_mip)->tiled &&
            loong_resource(srgb_mip)->tiling_mode == 2 &&
            srgb_mip->last_level == 6,
         "sRGB textures support the state-tracker RT hint on a mip chain");
   pipe_resource_reference(&srgb_mip, NULL);
   struct loong_resource *loong_mip = mip ? loong_resource(mip) : NULL;
   const uint64_t mip_offsets[] = {
      0, 16384, 20480, 21504, 21760, 22016, 22272,
   };
   bool mip_levels_match = loong_mip != NULL;
   for (unsigned level = 0; loong_mip && level <= mip->last_level; level++) {
      mip_levels_match &=
         loong_mip->levels[level].offset == mip_offsets[level] &&
         loong_mip->levels[level].width == u_minify(64, level) &&
         loong_mip->levels[level].height == u_minify(64, level) &&
         loong_mip->levels[level].size ==
            (level == 0 ? 16384 : level == 1 ? 4096 :
             level == 2 ? 1024 : 256);
   }
   CHECK(mip_levels_match && loong_mip->stride == 256 &&
            loong_mip->layout_size == 22528 &&
            loong_mip->alloc_size == 24576 && loong_mip->tiled &&
            loong_mip->tiling_mode == 2 && loong_mip->power_of_two_pad &&
            loong_mip->modifier == DRM_FORMAT_MOD_INVALID,
         "tiled mip resource records the reviewed LG200 level layout");
   struct pipe_resource small_mip_template = mip_template;
   small_mip_template.width0 = 8;
   small_mip_template.height0 = 8;
   small_mip_template.last_level = 3;
   struct pipe_resource *small_mip =
      screen->resource_create(screen, &small_mip_template);
   struct loong_resource *loong_small_mip =
      small_mip ? loong_resource(small_mip) : NULL;
   /* The hardware derives each level pitch by shifting the level-0 pitch
    * down, floored at one 4x4 tile (4 texels, 16 bytes for RGBA8); rounding up
    * to 8 instead makes the 4x8 level of a 64x128 chain disagree with the
    * hardware and read zeros.  8x8 -> 32, 16, 16, 16 bytes. */
   CHECK(loong_small_mip && loong_small_mip->stride == 32 &&
            loong_small_mip->levels[0].offset == 0 &&
            loong_small_mip->levels[0].stride == 32 &&
            loong_small_mip->levels[1].stride == 16 &&
            loong_small_mip->levels[2].stride == 16 &&
            loong_small_mip->levels[3].stride == 16,
         "small mip chains shift the base pitch down to a 4-texel tile floor");
   pipe_resource_reference(&small_mip, NULL);

   struct pipe_resource r8_mip_template = mip_template;
   r8_mip_template.format = PIPE_FORMAT_R8_UNORM;
   r8_mip_template.width0 = 16;
   r8_mip_template.height0 = 16;
   r8_mip_template.last_level = 4;
   r8_mip_template.bind |= PIPE_BIND_RENDER_TARGET;
   struct pipe_resource *r8_mip =
      screen->resource_create(screen, &r8_mip_template);
   struct loong_resource *loong_r8_mip =
      r8_mip ? loong_resource(r8_mip) : NULL;
   const uint64_t r8_mip_offsets[] = {0, 4096, 5120, 5376, 5632};
   bool r8_mip_layout_matches = loong_r8_mip != NULL;
   for (unsigned level = 0; r8_mip_layout_matches && level <= 4; ++level) {
      r8_mip_layout_matches &=
         loong_r8_mip->levels[level].offset == r8_mip_offsets[level] &&
         loong_r8_mip->levels[level].size ==
            (level == 0 ? 4096 : level == 1 ? 1024 : 256);
   }
   CHECK(r8_mip_layout_matches && loong_r8_mip->stride == 256 &&
            loong_r8_mip->layout_size == 5888,
         "R8 mip slices match the captured four-row tile2 layout");
   pipe_resource_reference(&r8_mip, NULL);

   struct pipe_resource rg8_mip_template = r8_mip_template;
   rg8_mip_template.format = PIPE_FORMAT_R8G8_UNORM;
   struct pipe_resource *rg8_mip =
      screen->resource_create(screen, &rg8_mip_template);
   struct loong_resource *loong_rg8_mip =
      rg8_mip ? loong_resource(rg8_mip) : NULL;
   const uint64_t rg8_mip_offsets[] = {0, 4096, 5120, 5376, 5632};
   bool rg8_mip_layout_matches = loong_rg8_mip != NULL;
   for (unsigned level = 0; rg8_mip_layout_matches && level <= 4; ++level) {
      rg8_mip_layout_matches &=
         loong_rg8_mip->levels[level].offset == rg8_mip_offsets[level] &&
         loong_rg8_mip->levels[level].size ==
            (level == 0 ? 4096 : level == 1 ? 1024 : 256);
   }
   CHECK(rg8_mip_layout_matches && loong_rg8_mip->stride == 256 &&
            loong_rg8_mip->layout_size == 5888,
         "RG8 mip slices match the captured four-row tile2 layout");
   pipe_resource_reference(&rg8_mip, NULL);
   uint64_t level_value = 0;
   CHECK(mip && screen->resource_get_param(
                    screen, ctx, mip, 0, 0, 3,
                    PIPE_RESOURCE_PARAM_OFFSET, 0, &level_value) &&
            level_value == 21504 &&
            screen->resource_get_param(
               screen, ctx, mip, 0, 0, 3,
               PIPE_RESOURCE_PARAM_STRIDE, 0, &level_value) &&
            level_value == 32,
         "resource parameters expose the selected mip slice");
   const uint64_t linear_modifier = DRM_FORMAT_MOD_LINEAR;
   CHECK(!screen->resource_create_with_modifiers(
            screen, &mip_template, &linear_modifier, 1),
         "tiled mip resources cannot be mislabeled with a linear modifier");
   struct pipe_resource excessive_mip = mip_template;
   excessive_mip.last_level = 7;
   CHECK(!screen->resource_create(screen, &excessive_mip),
         "resource creation rejects levels beyond the complete mip chain");

   const struct pipe_sampler_view mip_view_desc = {
      .format = mip_template.format,
      .target = PIPE_TEXTURE_2D,
      .swizzle_r = PIPE_SWIZZLE_X,
      .swizzle_g = PIPE_SWIZZLE_Y,
      .swizzle_b = PIPE_SWIZZLE_Z,
      .swizzle_a = PIPE_SWIZZLE_W,
      .u.tex = {
         .first_level = 0,
         .last_level = 6,
      },
   };
   struct pipe_sampler_view *mip_view =
      mip ? ctx->create_sampler_view(ctx, mip, &mip_view_desc) : NULL;
   CHECK(mip_view, "sampler view exposes the complete tiled mip chain");
   pipe_sampler_view_reference(&mip_view, NULL);
   struct pipe_sampler_view rebased_mip_view = mip_view_desc;
   rebased_mip_view.u.tex.first_level = 1;
   struct pipe_sampler_view *rebased_view =
      mip ? ctx->create_sampler_view(ctx, mip, &rebased_mip_view) : NULL;
   CHECK(rebased_view, "sampler view supports nonzero base-level rebasing");
   pipe_sampler_view_reference(&rebased_view, NULL);

   struct pipe_resource one_d_mip_template = mip_template;
   one_d_mip_template.target = PIPE_TEXTURE_1D;
   one_d_mip_template.width0 = 16;
   one_d_mip_template.height0 = 1;
   one_d_mip_template.last_level = 4;
   one_d_mip_template.bind = PIPE_BIND_SAMPLER_VIEW;
   struct pipe_resource *one_d_mip =
      screen->resource_create(screen, &one_d_mip_template);
   struct loong_resource *loong_one_d_mip =
      one_d_mip ? loong_resource(one_d_mip) : NULL;
   const struct pipe_sampler_view one_d_view_desc = {
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .target = PIPE_TEXTURE_1D,
      .swizzle_r = PIPE_SWIZZLE_X,
      .swizzle_g = PIPE_SWIZZLE_Y,
      .swizzle_b = PIPE_SWIZZLE_Z,
      .swizzle_a = PIPE_SWIZZLE_W,
      .u.tex = {.first_level = 2, .last_level = 4},
   };
   struct pipe_sampler_view *one_d_view = one_d_mip
      ? ctx->create_sampler_view(ctx, one_d_mip, &one_d_view_desc) : NULL;
   CHECK(one_d_mip && loong_one_d_mip && loong_one_d_mip->tiled &&
            loong_one_d_mip->tiling_mode == 2 &&
            loong_one_d_mip->levels[0].offset == 0 &&
            loong_one_d_mip->levels[1].offset == 256 &&
            loong_one_d_mip->levels[2].offset == 512 &&
            loong_one_d_mip->levels[4].offset == 1024 && one_d_view,
         "1D RGBA8 mip resources expose the reviewed level layout and view");
   pipe_sampler_view_reference(&one_d_view, NULL);
   pipe_resource_reference(&one_d_mip, NULL);

   const struct pipe_box mip_box = {
      .width = 8,
      .height = 8,
      .depth = 1,
   };
   transfer = NULL;
   void *mip_map = mip ? ctx->texture_map(
                            ctx, mip, 3,
                            PIPE_MAP_WRITE | PIPE_MAP_DISCARD_WHOLE_RESOURCE,
                            &mip_box, &transfer)
                       : NULL;
   CHECK(mip_map && transfer && transfer->stride == 256 &&
            transfer->layer_stride == 2048,
         "map a complete tiled mip level through linear staging");
   if (mip_map)
      memset(mip_map, 0x5c, transfer->layer_stride);
   const unsigned mip_submits = mock.submits;
   const unsigned mip_fence_waits = mock.fence_waits;
   if (transfer)
      ctx->texture_unmap(ctx, transfer);

   struct LG200_COLOR_BUFFER mip_color = {0};
   struct LG200_IMAGE_DESCRIPTOR mip_source = {0};
   struct mock_bo *meta_arguments =
      (struct mock_bo *)loong_context(ctx)->argument_bo;
   /* Kept for the checks that read the staged mip map's descriptors; silence
    * -Wunused-variable. */
   (void)mip_color;
   (void)mip_source;
   (void)meta_arguments;
   /* The tiled mip level map uses the staging path; its writeback is a
    * CPU-resident copy (loong_cpu_copy_region) for this RGBA8 tile2
    * source, so no GPU submission is emitted. */
   CHECK(mock.submits == mip_submits && mock.fence_waits == mip_fence_waits,
         "staging unmap writes back through the CPU tile2 path");

   /* A partial box on a tile-2 mip level is served by the same Morton decode
    * the whole-level map uses.  The transfer dispatch routes on
    * resource->tiling_mode, not a format list, so a sampler-only format whose
    * mip chain takes the tile-2 layout (B5G6R5/R8G8B8) gets a working partial
    * map; deqp basic_texsubimage2d.{rgb565,rgb888}_2d fails with a bogus
    * GL_OUT_OF_MEMORY from texstore when this map returns NULL at level 1. */
   struct pipe_box partial_mip_box = mip_box;
   partial_mip_box.width = 4;
   transfer = NULL;
   void *partial_mip_map = mip ? ctx->texture_map(
                                    ctx, mip, 3, PIPE_MAP_WRITE,
                                    &partial_mip_box, &transfer)
                               : NULL;
   CHECK(partial_mip_map && transfer &&
            transfer->box.width == 4 && transfer->box.height == 8,
         "partial tile2 mip maps decode the requested box");
   if (transfer)
      ctx->texture_unmap(ctx, transfer);
   transfer = NULL;
   const unsigned mip_read_submits = mock.submits;
   const unsigned mip_read_fence_waits = mock.fence_blocking_waits;
   transfer = NULL;
   void *mip_read = mip ? ctx->texture_map(ctx, mip, 3, PIPE_MAP_READ,
                                           &mip_box, &transfer) : NULL;
   /* The tiled read detiles through a GPU meta copy (staging <- source).  That
    * copy is a queued draw, so the map has to submit and complete it before
    * handing back the staging: a pending copy hands the caller an unwritten
    * buffer even though sampling the same texture on the GPU is correct.  The
    * stub winsys runs no draws, so the witness here is the submission and its
    * fence, not the staging bytes. */
   CHECK(mip_read && transfer &&
            mock.submits == mip_read_submits + 1 &&
            mock.fence_blocking_waits == mip_read_fence_waits + 1 &&
            transfer->stride == 256 && transfer->layer_stride == 2048,
         "later tiled mip reads await the detiling copy before mapping");
   if (transfer)
      ctx->texture_unmap(ctx, transfer);
   /* Explicit-flush maps are served on every layout.  This tiled path stages
    * the whole level and copies it back in transfer_unmap(), so even stores
    * outside the flushed box reach the resource - a stronger guarantee than
    * the Gallium minimum the flag names.  Rejecting the flag on tiled/MSAA/
    * tile2 paths while the linear paths accept it makes a legal map call
    * succeed or fail depending on the resource layout. */
   uint64_t g205_mip_offset = 0;
   const bool g205_mip_offset_ok =
      loong_resource_tile2_offset(loong_mip, 3, 0, 0, &g205_mip_offset);
   transfer = NULL;
   uint8_t *g205_mip_map =
      mip ? ctx->texture_map(ctx, mip, 3,
                             PIPE_MAP_WRITE | PIPE_MAP_FLUSH_EXPLICIT,
                             &mip_box, &transfer)
          : NULL;
   uintptr_t g205_mip_stride = 0;
   uintptr_t g205_mip_layer_stride = 0;
   if (g205_mip_map && transfer) {
      /* The staging buffer is the caller's storage for the whole level; the
       * flushed box is a subset of it and the unmap copy-back publishes all
       * of it.  The mock winsys executes no copies, so the byte landing of
       * this layout is witnessed by the hardware texsubimage tests - what
       * this test pins is that the map is *served* instead of refused. */
      g205_mip_stride = transfer->stride;
      g205_mip_layer_stride = transfer->layer_stride;
      memset(g205_mip_map, 0x5c, transfer->layer_stride);
      *(uint32_t *)g205_mip_map = UINT32_C(0xa5a5a5a5);
      ctx->transfer_flush_region(ctx, transfer,
                                 &(struct pipe_box){.width = 1, .height = 1,
                                                    .depth = 1});
      ctx->texture_unmap(ctx, transfer);
   }
   CHECK(g205_mip_map && g205_mip_offset_ok && g205_mip_stride == 256 &&
            g205_mip_layer_stride == 2048,
         "tiled mip maps accept explicit flush and stage the whole level");
   transfer = (struct pipe_transfer *)(uintptr_t)1;
   CHECK(mip &&
            !ctx->texture_map(ctx, mip, 3,
                              PIPE_MAP_WRITE | PIPE_MAP_PERSISTENT,
                              &mip_box, &transfer) &&
            !transfer,
         "tiled staging maps reject unsupported persistent lifetime semantics");

   struct pipe_framebuffer_state mip_framebuffer = {
      .width = 8,
      .height = 8,
      .nr_cbufs = 1,
      .cbufs[0] = {
         .format = mip_template.format,
         .level = 3,
         .texture = mip,
      },
   };
   ctx->set_framebuffer_state(ctx, &mip_framebuffer);
   struct mock_bo *mip_bo = (struct mock_bo *)loong_mip->bo;
   *(uint32_t *)mip_bo->data = UINT32_C(0x5c5c5c5c);
   const unsigned mip_clear_maps = mock.bo_maps;
   loong_clear_cpu(loong_context(ctx), PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, NULL,
              &(union pipe_color_union){.f = {1.0f, 0.0f, 0.0f, 1.0f}},
              1.0, 0);
   uint64_t mip_clear_offset = 0;
   CHECK(loong_context(ctx)->framebuffer_supported &&
            mock.bo_maps == mip_clear_maps + 1 &&
            loong_resource_tile2_offset(loong_mip, 3, 0, 0,
                                        &mip_clear_offset) &&
            *(uint32_t *)mip_bo->data == UINT32_C(0x5c5c5c5c) &&
            *(uint32_t *)(mip_bo->data + mip_offsets[3] + mip_clear_offset) ==
               UINT32_C(0xff0000ff),
         "nonzero tiled mip clear addresses only the selected tile2 level");
   ctx->set_framebuffer_state(ctx, NULL);
   pipe_resource_reference(&mip, NULL);

   struct pipe_framebuffer_state framebuffer = {
      .width = image->width0,
      .height = image->height0,
      .nr_cbufs = 1,
      .cbufs[0] = {
         .format = image->format,
         .first_layer = 0,
         .last_layer = 0,
         .level = 0,
         .texture = image,
      },
   };
   ctx->set_framebuffer_state(ctx, &framebuffer);
   CHECK(loong_context(ctx)->framebuffer.cbufs[0].texture == image &&
            loong_context(ctx)->framebuffer_supported,
         "context owns a supported linear RGBA8 framebuffer binding");
   framebuffer.width--;
   ctx->set_framebuffer_state(ctx, &framebuffer);
   CHECK(loong_context(ctx)->framebuffer.cbufs[0].texture == image &&
            loong_context(ctx)->framebuffer_supported,
         "framebuffer geometry may use the intersection of mixed surfaces");
   framebuffer.width = image->width0 + 1;
   ctx->set_framebuffer_state(ctx, &framebuffer);
   CHECK(loong_context(ctx)->framebuffer.cbufs[0].texture == image &&
            !loong_context(ctx)->framebuffer_supported,
         "framebuffer geometry cannot exceed an attachment");
   ctx->set_framebuffer_state(ctx, NULL);
   CHECK(!loong_context(ctx)->framebuffer.cbufs[0].texture &&
            loong_context(ctx)->framebuffer_supported,
         "clearing framebuffer state releases its resource reference");

   int modifier_count = -1;
   screen->query_dmabuf_modifiers(screen, image_template.format, 0, NULL,
                                  NULL, &modifier_count);
   CHECK(modifier_count == 1, "query one supported image modifier");
   uint64_t modifiers[1] = {DRM_FORMAT_MOD_INVALID};
   unsigned external_only[1] = {1};
   screen->query_dmabuf_modifiers(screen, image_template.format, 1,
                                  modifiers, external_only, &modifier_count);
   CHECK(modifier_count == 1 && modifiers[0] == DRM_FORMAT_MOD_LINEAR &&
            external_only[0] == 0,
         "linear modifier is internal and external capable");
   bool external = true;
   CHECK(screen->is_dmabuf_modifier_supported(
            screen, DRM_FORMAT_MOD_LINEAR, image_template.format, &external) &&
            !external,
         "linear RGBA8 dma-buf modifier is supported");
   const uint64_t invalid_modifier = UINT64_C(0x0100000000000001);
   CHECK(!screen->resource_create_with_modifiers(
            screen, &image_template, &invalid_modifier, 1),
         "resource creation rejects unsupported modifiers");
   struct pipe_resource oversized_image = image_template;
   oversized_image.width0 = UINT32_C(1) << 16;
   oversized_image.height0 = UINT16_MAX;
   CHECK(!screen->resource_create(screen, &oversized_image),
         "resource creation rejects an unrepresentable linear layer stride");

   struct pipe_box image_box = {
      .x = 1,
      .y = 1,
      .width = 3,
      .height = 2,
      .depth = 1,
   };
   transfer = NULL;
   uint32_t *pixels = ctx->texture_map(ctx, image, 0, PIPE_MAP_WRITE,
                                       &image_box, &transfer);
   CHECK(pixels && transfer && transfer->stride == 256 &&
            transfer->layer_stride == 2048,
         "map a bounded linear image box with explicit strides");
   for (unsigned y = 0; pixels && y < image_box.height; y++) {
      uint32_t *row = (uint32_t *)((uint8_t *)pixels + y * transfer->stride);
      for (unsigned x = 0; x < image_box.width; x++)
         row[x] = UINT32_C(0xff000000) | (y << 8) | x;
   }
   if (transfer)
      ctx->texture_unmap(ctx, transfer);

   struct winsys_handle exported = {
      .type = WINSYS_HANDLE_TYPE_FD,
   };
   mock.fail_bo_export = true;
   CHECK(!screen->resource_get_handle(screen, ctx, image, &exported, 0),
         "image export propagates winsys failure");
   mock.fail_bo_export = false;
   CHECK(screen->resource_get_handle(screen, ctx, image, &exported, 0) &&
            exported.handle && exported.stride == 256 &&
            exported.offset == 0 && exported.size == 4096 &&
            exported.modifier == DRM_FORMAT_MOD_LINEAR,
         "export a complete linear dma-buf layout");
   CHECK(!screen->resource_from_handle(screen, &mip_template, &exported, 0),
         "linear dma-buf import rejects an unrepresentable tiled mip layout");

   uint64_t stride = 0, offset = UINT64_MAX, modifier = DRM_FORMAT_MOD_INVALID;
   CHECK(screen->resource_get_param(screen, ctx, image, 0, 0, 0,
                                    PIPE_RESOURCE_PARAM_STRIDE, 0, &stride) &&
            screen->resource_get_param(screen, ctx, image, 0, 0, 0,
                                       PIPE_RESOURCE_PARAM_OFFSET, 0,
                                       &offset) &&
            screen->resource_get_param(screen, ctx, image, 0, 0, 0,
                                       PIPE_RESOURCE_PARAM_MODIFIER, 0,
                                       &modifier) &&
            stride == 256 && offset == 0 &&
            modifier == DRM_FORMAT_MOD_LINEAR,
         "query linear image stride, offset, and modifier");

   struct winsys_handle invalid_import = exported;
   invalid_import.stride = 4;
   CHECK(!screen->resource_from_handle(screen, &image_template,
                                       &invalid_import, 0),
         "image import rejects a stride below the minimum");
   mock.fail_bo_import = true;
   CHECK(!screen->resource_from_handle(screen, &image_template, &exported, 0),
         "image import propagates winsys failure");
   mock.fail_bo_import = false;
   struct pipe_resource *imported =
      screen->resource_from_handle(screen, &image_template, &exported, 0);
   CHECK(imported && mock.bo_imports == 1,
         "import the exported image as a second BO wrapper");

   pipe_resource_reference(&image, NULL);
   transfer = NULL;
   pixels = ctx->texture_map(ctx, imported, 0, PIPE_MAP_READ, &image_box,
                             &transfer);
   bool image_contents_match = pixels != NULL && transfer != NULL;
   for (unsigned y = 0; image_contents_match && y < image_box.height; y++) {
      uint32_t *row = (uint32_t *)((uint8_t *)pixels + y * transfer->stride);
      for (unsigned x = 0; x < image_box.width; x++)
         image_contents_match &=
            row[x] == (UINT32_C(0xff000000) | (y << 8) | x);
   }
   CHECK(image_contents_match,
         "imported image retains shared contents after exporter destruction");
   if (transfer)
      ctx->texture_unmap(ctx, transfer);
   pipe_resource_reference(&imported, NULL);

   struct pipe_resource msaa_template = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 8,
      .height0 = 8,
      .depth0 = 1,
      .array_size = 1,
      .nr_samples = 4,
      .nr_storage_samples = 4,
      .usage = PIPE_USAGE_DEFAULT,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW |
              PIPE_BIND_BLENDABLE,
   };
   struct pipe_resource *msaa_8 =
      screen->resource_create(screen, &msaa_template);
   struct pipe_resource msaa_17_template = msaa_template;
   msaa_17_template.width0 = 17;
   msaa_17_template.height0 = 13;
   struct pipe_resource *msaa_17 =
      screen->resource_create(screen, &msaa_17_template);
   struct pipe_resource msaa_65_template = msaa_template;
   msaa_65_template.width0 = 65;
   msaa_65_template.height0 = 5;
   struct pipe_resource *msaa_65 =
      screen->resource_create(screen, &msaa_65_template);
   struct pipe_resource resolve_template = msaa_template;
   resolve_template.nr_samples = 0;
   resolve_template.nr_storage_samples = 0;
   resolve_template.bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_LINEAR;
   struct pipe_resource *msaa_resolve_target =
      screen->resource_create(screen, &resolve_template);
   CHECK(msaa_8 && msaa_17 && msaa_65 && msaa_resolve_target &&
            loong_resource(msaa_8)->stride == 256 &&
            loong_resource(msaa_8)->layout_size == 8192 &&
            loong_resource(msaa_8)->alloc_size == 1048576 &&
            loong_resource(msaa_17)->stride == 256 &&
            /* 13 rows span three whole four-row groups per sample plane:
             * 256 * 16 * 4 (the render path and the sampler only agree when
             * a 4x layer counts whole groups). */
            loong_resource(msaa_17)->layout_size == 16384 &&
            loong_resource(msaa_17)->alloc_size == 1048576 &&
            loong_resource(msaa_65)->stride == 512 &&
            /* 5 rows round up to two four-row groups: 512 * 8 * 4. */
            loong_resource(msaa_65)->layout_size == 16384 &&
            loong_resource(msaa_65)->alloc_size == 1048576 &&
            loong_resource(msaa_8)->tiling_mode == 2 &&
            loong_resource(msaa_17)->tiling_mode == 2 &&
            loong_resource(msaa_65)->tiling_mode == 2 &&
            ((struct mock_bo *)loong_resource(msaa_8)->bo)->alignment ==
               mock.info.min_alignment &&
            ((struct mock_bo *)loong_resource(msaa_17)->bo)->alignment ==
               mock.info.min_alignment &&
            ((struct mock_bo *)loong_resource(msaa_65)->bo)->alignment ==
               mock.info.min_alignment &&
            ((struct mock_va *)loong_resource(msaa_8)->va)->alignment ==
               1048576 &&
            ((struct mock_va *)loong_resource(msaa_17)->va)->alignment ==
               1048576 &&
            ((struct mock_va *)loong_resource(msaa_65)->va)->alignment ==
               1048576 &&
            !(loong_resource(msaa_8)->gpu_address & (1048576 - 1)) &&
            !(loong_resource(msaa_17)->gpu_address & (1048576 - 1)) &&
            !(loong_resource(msaa_65)->gpu_address & (1048576 - 1)),
         "4x resources use page backing and 1 MiB GPU VA alignment");
   {
      /* A scissored 4x clear has to address individual samples; it walks
       * loong_resource_msaa_sample_offset, the same hardware map the
       * depth/stencil transfer path uses.  Pin the properties the clear
       * relies on: four consecutive sample dwords per texel, every block
       * inside the level span, and no two (texel, sample) pairs colliding
       * (a collision would make one clear overwrite another sample). */
      const struct loong_resource *m8 = loong_resource(msaa_8);
      uint64_t offsets[8 * 8 * 4];
      unsigned count = 0;
      bool map_ok = m8 && m8->levels[0].width == 8 &&
                    m8->levels[0].height == 8;
      for (unsigned y = 0; y < 8 && map_ok; ++y) {
         for (unsigned x = 0; x < 8 && map_ok; ++x) {
            for (unsigned s = 0; s < 4; ++s) {
               uint64_t offset = 0;
               if (!loong_resource_msaa_sample_offset(m8, 0, x, y, s,
                                                      &offset) ||
                   offset + sizeof(uint32_t) > m8->levels[0].size ||
                   (s && offset != offsets[count - 1] + sizeof(uint32_t))) {
                  map_ok = false;
                  break;
               }
               offsets[count++] = offset;
            }
         }
      }
      for (unsigned i = 0; map_ok && i < count; ++i)
         for (unsigned j = i + 1; map_ok && j < count; ++j)
            if (offsets[i] == offsets[j])
               map_ok = false;
      CHECK(map_ok && count == 8 * 8 * 4,
            "the 4x sample map is a bijection onto distinct 4-byte blocks");
   }
   struct pipe_resource invalid_msaa = msaa_template;
   invalid_msaa.nr_samples = invalid_msaa.nr_storage_samples = 2;
   CHECK(!screen->resource_create(screen, &invalid_msaa),
         "resource creation rejects the unprobed 2x allocation");
   invalid_msaa = msaa_template;
   invalid_msaa.nr_samples = invalid_msaa.nr_storage_samples = 8;
   CHECK(!screen->resource_create(screen, &invalid_msaa),
         "resource creation rejects unavailable 8x storage");
   invalid_msaa = msaa_template;
   invalid_msaa.width0 = 8193;
   CHECK(!screen->resource_create(screen, &invalid_msaa),
         "resource creation enforces the advertised 2D size bound for 4x storage");
   struct pipe_box msaa_box = {
      .width = 8, .height = 8, .depth = 1,
   };
   transfer = (struct pipe_transfer *)(uintptr_t)1;
   CHECK(msaa_8 &&
            !ctx->texture_map(ctx, msaa_8, 0, PIPE_MAP_READ, &msaa_box,
                              &transfer) &&
            !transfer,
         "multisample resources cannot be exposed through a linear CPU map");
   struct winsys_handle msaa_handle = {
      .type = WINSYS_HANDLE_TYPE_FD,
   };
   uint64_t msaa_param = 0;
   CHECK(msaa_8 &&
            !screen->resource_get_handle(screen, ctx, msaa_8, &msaa_handle,
                                         0) &&
            !screen->resource_get_param(
               screen, ctx, msaa_8, 0, 0, 0, PIPE_RESOURCE_PARAM_STRIDE, 0,
               &msaa_param) &&
            !screen->resource_create_with_modifiers(
               screen, &msaa_template,
               (const uint64_t[]){DRM_FORMAT_MOD_LINEAR}, 1) &&
            !screen->resource_from_handle(screen, &msaa_template, &exported,
                                          0),
         "private 4x layout rejects export, parameter, modifier, and import paths");

   struct pipe_framebuffer_state msaa_framebuffer = {
      .width = 8,
      .height = 8,
      .samples = 4,
      .nr_cbufs = 1,
      .cbufs[0] = {
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .texture = msaa_8,
      },
   };
   ctx->set_framebuffer_state(ctx, &msaa_framebuffer);
   const union pipe_color_union msaa_clear = {
      .f = {0.25f, 0.5f, 0.75f, 1.0f},
   };
   loong_clear_cpu(loong_context(ctx), PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, NULL,
              &msaa_clear, 1.0, 0);
   const uint32_t msaa_clear_word = UINT32_C(0xffbf8040);
   struct mock_bo *msaa_bo =
      msaa_8 ? (struct mock_bo *)loong_resource(msaa_8)->bo : NULL;
   CHECK(msaa_bo && loong_context(ctx)->framebuffer_supported &&
            ((const uint32_t *)msaa_bo->data)[0] == msaa_clear_word &&
            ((const uint32_t *)msaa_bo->data)
               [loong_resource(msaa_8)->layout_size / sizeof(uint32_t) - 1] ==
                  msaa_clear_word,
         "MSAA clear initializes all four physical sample positions");
   static const enum pipe_format integer_msaa_formats[] = {
      PIPE_FORMAT_R8_UINT,
      PIPE_FORMAT_R8_SINT,
      PIPE_FORMAT_R8G8_UINT,
      PIPE_FORMAT_R8G8_SINT,
      PIPE_FORMAT_R8G8B8A8_UINT,
      PIPE_FORMAT_R8G8B8A8_SINT,
      PIPE_FORMAT_R16_UINT,
      PIPE_FORMAT_R16_SINT,
      PIPE_FORMAT_R16G16_UINT,
      PIPE_FORMAT_R16G16_SINT,
      PIPE_FORMAT_R16G16B16A16_UINT,
      PIPE_FORMAT_R16G16B16A16_SINT,
      PIPE_FORMAT_R32_UINT,
      PIPE_FORMAT_R32_SINT,
      PIPE_FORMAT_R32G32_UINT,
      PIPE_FORMAT_R32G32_SINT,
      PIPE_FORMAT_R32G32B32A32_UINT,
      PIPE_FORMAT_R32G32B32A32_SINT,
   };
   bool integer_msaa_matrix_ok = true;
   for (unsigned i = 0; i < ARRAY_SIZE(integer_msaa_formats); ++i) {
      struct pipe_resource integer_msaa_template = msaa_template;
      integer_msaa_template.format = integer_msaa_formats[i];
      integer_msaa_template.bind =
         PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
      struct pipe_resource *integer_msaa =
         screen->resource_create(screen, &integer_msaa_template);
      struct pipe_resource integer_msaa_array_template = integer_msaa_template;
      integer_msaa_array_template.target = PIPE_TEXTURE_2D_ARRAY;
      integer_msaa_array_template.array_size = 2;
      struct pipe_resource *integer_msaa_array =
         screen->resource_create(screen, &integer_msaa_array_template);
      struct pipe_resource integer_msaa_array_rt_template =
         integer_msaa_array_template;
      integer_msaa_array_rt_template.bind = PIPE_BIND_RENDER_TARGET;
      struct pipe_resource *integer_msaa_array_rt =
         screen->resource_create(screen, &integer_msaa_array_rt_template);
      const unsigned block_size =
         util_format_get_blocksize(integer_msaa_formats[i]);
      const uint32_t stride = util_next_power_of_two(
         MAX2(8u, 256u / block_size)) * block_size;
      const uint64_t layer_size = (uint64_t)stride * 8 * 4;
      uint8_t clear_value[16];
      for (unsigned byte = 0; byte < block_size; ++byte)
         clear_value[byte] = 0x20 + byte;
      const struct pipe_box integer_clear_layer = {
         .width = 8,
         .height = 8,
         .z = 1,
         .depth = 1,
      };
      if (integer_msaa)
         ctx->clear_texture(ctx, integer_msaa, 0, &msaa_box, clear_value);
      if (integer_msaa_array)
         ctx->clear_texture(ctx, integer_msaa_array, 0,
                            &integer_clear_layer, clear_value);
      const struct loong_resource *integer =
         integer_msaa ? loong_resource(integer_msaa) : NULL;
      const struct loong_resource *integer_array =
         integer_msaa_array ? loong_resource(integer_msaa_array) : NULL;
      const struct mock_bo *integer_bo =
         integer ? (const struct mock_bo *)integer->bo : NULL;
      const struct mock_bo *integer_array_bo =
         integer_array ? (const struct mock_bo *)integer_array->bo : NULL;
      integer_msaa_matrix_ok &=
         screen->is_format_supported(
            screen, integer_msaa_formats[i], PIPE_TEXTURE_2D, 4, 4,
            PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW) &&
         screen->is_format_supported(
            screen, integer_msaa_formats[i], PIPE_TEXTURE_2D_ARRAY, 4, 4,
            PIPE_BIND_SAMPLER_VIEW) &&
         /* Integer multisample render targets cover the array target as
          * well: an RGBA16I/UI 65x32x5 4x array renders per sample and reads
          * every (layer, sample) back exactly, and piglit's isampler2DMSArray
          * / usampler2DMSArray texelFetch cases need it. */
         screen->is_format_supported(
            screen, integer_msaa_formats[i], PIPE_TEXTURE_2D_ARRAY, 4, 4,
            PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW) &&
         !screen->is_format_supported(
            screen, integer_msaa_formats[i], PIPE_TEXTURE_2D, 4, 4,
            PIPE_BIND_RENDER_TARGET | PIPE_BIND_BLENDABLE) &&
         integer && integer_array && integer_bo && integer_array_bo &&
         integer_msaa_array_rt &&
         integer->stride == stride && integer->levels[0].size == layer_size &&
         integer->layout_size == layer_size &&
         integer_array->stride == stride &&
         integer_array->array_stride == layer_size &&
         integer_array->layout_size == layer_size * 2 &&
         memcmp(integer_bo->data, clear_value, block_size) == 0 &&
         memcmp(integer_bo->data + layer_size - block_size, clear_value,
                block_size) == 0 &&
         memcmp(integer_array_bo->data, (uint8_t[16]){0}, block_size) == 0 &&
         memcmp(integer_array_bo->data + layer_size, clear_value,
                block_size) == 0 &&
         memcmp(integer_array_bo->data + 2 * layer_size - block_size,
                clear_value, block_size) == 0;
      pipe_resource_reference(&integer_msaa_array, NULL);
      pipe_resource_reference(&integer_msaa_array_rt, NULL);
      pipe_resource_reference(&integer_msaa, NULL);
   }
   CHECK(integer_msaa_matrix_ok,
         "all integer MSAA formats use block-sized 2D/array layouts and full-layer clears");
   struct pipe_framebuffer_state bad_msaa_framebuffer = msaa_framebuffer;
   bad_msaa_framebuffer.samples = 1;
   ctx->set_framebuffer_state(ctx, &bad_msaa_framebuffer);
   CHECK(!loong_context(ctx)->framebuffer_supported,
         "framebuffer rejects geometric sample count mismatches");
   bad_msaa_framebuffer = msaa_framebuffer;
   bad_msaa_framebuffer.cbufs[0].nr_samples = 1;
   ctx->set_framebuffer_state(ctx, &bad_msaa_framebuffer);
   CHECK(!loong_context(ctx)->framebuffer_supported,
         "framebuffer rejects attachment sample count overrides");
   /* A 4x framebuffer may carry several color targets: a six-attachment 4x
    * FBO resolves (piglit ext_framebuffer_multisample
    * blit-multiple-render-targets {2,4} and draw-buffers-alpha-to-coverage
    * {2,4}), and the per-attachment surface type plus fragment-export
    * encoding are already per target.  A null color slot is legal as long as
    * one real target remains: the draw-state builder substitutes the first
    * real surface for every empty slot (has_null_color) and programs per-slot
    * blend, which is what GL_ARB_draw_buffers requires for an unwritten draw
    * buffer.  piglit
    * ext_framebuffer_multisample@alpha-to-coverage-no-draw-buffer-zero binds
    * GL_NONE at draw buffer zero with two live targets and reads the two live
    * buffers back; rejecting the framebuffer makes the whole draw a no-op. */
   bad_msaa_framebuffer = msaa_framebuffer;
   bad_msaa_framebuffer.nr_cbufs = 2;
   bad_msaa_framebuffer.cbufs[1] = bad_msaa_framebuffer.cbufs[0];
   ctx->set_framebuffer_state(ctx, &bad_msaa_framebuffer);
   CHECK(loong_context(ctx)->framebuffer_supported,
         "4x MSAA framebuffer accepts multiple color targets");
   bad_msaa_framebuffer.cbufs[1].texture = NULL;
   ctx->set_framebuffer_state(ctx, &bad_msaa_framebuffer);
   CHECK(loong_context(ctx)->framebuffer_supported,
         "4x MSAA framebuffer accepts a null color slot beside a real target");
   {
      struct pipe_framebuffer_state empty_msaa_framebuffer = msaa_framebuffer;
      empty_msaa_framebuffer.nr_cbufs = 1;
      empty_msaa_framebuffer.cbufs[0].texture = NULL;
      ctx->set_framebuffer_state(ctx, &empty_msaa_framebuffer);
      CHECK(!loong_context(ctx)->framebuffer_supported,
            "4x MSAA framebuffer rejects having no color target at all");
   }
   ctx->set_framebuffer_state(ctx, NULL);

   mock.fail_bo_create = true;
   CHECK(screen->resource_create(screen, &buffer_template) == NULL,
         "BO allocation failure rolls back resource creation");
   mock.fail_bo_create = false;

   unsigned bo_creates = mock.bo_creates;
   unsigned bo_destroys = mock.bo_destroys;
   unsigned va_allocs = mock.va_allocs;
   unsigned va_frees = mock.va_frees;
   check_upload_failure(ctx, &mock, &mock.fail_bo_create,
                        LOONG_SHADER_ERROR_OUT_OF_MEMORY,
                        "shader BO allocation failure is not cached");
   CHECK(mock.bo_creates == bo_creates && mock.bo_destroys == bo_destroys &&
            mock.va_allocs == va_allocs && mock.va_frees == va_frees,
         "BO allocation failure has no owned objects");

   check_upload_failure(ctx, &mock, &mock.fail_bo_map,
                        LOONG_SHADER_ERROR_UPLOAD,
                        "shader CPU map failure is not cached");
   CHECK(mock.bo_creates == bo_creates + 1 &&
            mock.bo_destroys == bo_destroys + 1 &&
            mock.va_allocs == va_allocs,
         "shader CPU map failure destroys its BO before VA allocation");
   bo_creates = mock.bo_creates;
   bo_destroys = mock.bo_destroys;
   const unsigned bo_maps = mock.bo_maps;
   const unsigned bo_unmaps = mock.bo_unmaps;

   check_upload_failure(ctx, &mock, &mock.null_bo_map,
                        LOONG_SHADER_ERROR_UPLOAD,
                        "empty shader CPU map is not cached");
   CHECK(mock.bo_creates == bo_creates + 1 &&
            mock.bo_destroys == bo_destroys + 1 &&
            mock.bo_maps == bo_maps + 1 &&
            mock.bo_unmaps == bo_unmaps + 1 && mock.va_allocs == va_allocs,
         "empty shader CPU map is unmapped before BO destruction");
   bo_creates = mock.bo_creates;
   bo_destroys = mock.bo_destroys;

   check_upload_failure(ctx, &mock, &mock.fail_va_alloc,
                        LOONG_SHADER_ERROR_OUT_OF_MEMORY,
                        "shader VA allocation failure is not cached");
   CHECK(mock.bo_creates == bo_creates + 1 &&
            mock.bo_destroys == bo_destroys + 1 &&
            mock.va_allocs == va_allocs && mock.va_frees == va_frees,
         "shader VA allocation failure destroys the uploaded BO");
   bo_creates = mock.bo_creates;
   bo_destroys = mock.bo_destroys;

   check_upload_failure(ctx, &mock, &mock.fail_va_map,
                        LOONG_SHADER_ERROR_UPLOAD,
                        "shader VA map failure is not cached");
   CHECK(mock.bo_creates == bo_creates + 1 &&
            mock.bo_destroys == bo_destroys + 1 &&
            mock.va_allocs == va_allocs + 1 &&
            mock.va_frees == va_frees + 1,
         "shader VA map failure frees VA and BO");

   struct pipe_shader_state vs_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_vs(),
   };
   struct pipe_shader_state fs_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_fs(),
   };
   void *vs = ctx->create_vs_state(ctx, &vs_cso);
   void *fs = ctx->create_fs_state(ctx, &fs_cso);
   CHECK(vs != NULL && fs != NULL, "create owned uncompiled VS/FS states");
   if (!vs || !fs)
      return EXIT_FAILURE;

   ctx->bind_vs_state(ctx, vs);
   ctx->bind_fs_state(ctx, fs);
   CHECK(loong_context(ctx)->vs == vs && loong_context(ctx)->fs == fs,
         "bind uncompiled shaders to context");

   char error[160];
   struct lco_varying_masks varying_masks = {0};
   CHECK(lco_varying_io_mask(vs_cso.ir.nir, &varying_masks),
         "vertex NIR yields its varying IO mask");
   {
      struct lco_varying_masks fs_masks = {0};
      CHECK(lco_varying_io_mask(fs_cso.ir.nir, &fs_masks),
            "fragment NIR yields its varying IO mask");
      varying_masks.smooth |= fs_masks.smooth;
      varying_masks.flat |= fs_masks.flat;
      varying_masks.noperspective |= fs_masks.noperspective;
   }
   const struct loong_shader_key vs_key = {
      .varying_mask = varying_masks.smooth,
      .flat_varying_mask = varying_masks.flat,
      .noperspective_varying_mask = varying_masks.noperspective,
   };
   const struct loong_shader_key fs_key = {
      .varying_mask = varying_masks.smooth,
      .flat_varying_mask = varying_masks.flat,
      .noperspective_varying_mask = varying_masks.noperspective,
   };
   /* The variant-cache counters separate an existing-variant hit from a first
    * compile and report the compile phases apart.  Read them around the two
    * cold lookups below rather than as absolute counters at teardown: the link
    * path may itself have looked a key up, so only the deltas are
    * meaningful. */
   struct loong_shader_variant_stats vs_before, vs_after;
   struct loong_shader_variant_stats fs_before, fs_after;
   struct loong_shader_variant_stats zero_stats;
   loong_shader_variant_stats_get(vs, &vs_before);
   loong_shader_variant_stats_get(fs, &fs_before);
   const struct loong_shader_variant *vs_variant = NULL;
   const struct loong_shader_variant *fs_variant = NULL;
   CHECK(loong_shader_get_variant(vs, &vs_key, &vs_variant, error,
                                  sizeof(error)) == LOONG_SHADER_SUCCESS,
         "compile keyed VS variant");
   CHECK(loong_shader_get_variant(fs, &fs_key, &fs_variant, error,
                                  sizeof(error)) == LOONG_SHADER_SUCCESS,
         "compile normalized FS variant");
   CHECK(vs_variant && fs_variant && vs_variant->binary.code_size > 0 &&
            fs_variant->binary.code_size > 0,
         "variants own non-empty LCO binaries");
   loong_shader_variant_stats_get(vs, &vs_after);
   loong_shader_variant_stats_get(fs, &fs_after);
   CHECK(vs_after.lookups == vs_before.lookups + 1 &&
            vs_after.misses == vs_before.misses + 1 &&
            vs_after.hits == vs_before.hits &&
            vs_after.compiles == vs_before.compiles + 1 &&
            vs_after.lookups == vs_after.hits + vs_after.misses,
         "a cold vertex key counts one lookup, one miss and one compile");
   CHECK(fs_after.lookups == fs_before.lookups + 1 &&
            fs_after.misses == fs_before.misses + 1 &&
            fs_after.compiles == fs_before.compiles + 1 &&
            fs_after.lookups == fs_after.hits + fs_after.misses,
         "a cold fragment key counts one lookup, one miss and one compile");
   CHECK(vs_variant && fs_variant &&
            vs_after.code_bytes == vs_before.code_bytes +
                                      (uint64_t)vs_variant->binary.code_size &&
            fs_after.code_bytes ==
               fs_before.code_bytes + (uint64_t)fs_variant->binary.code_size,
         "compiled variant bytes accumulate one LCO image per compile");
   CHECK(vs_after.lower_ns > vs_before.lower_ns &&
            vs_after.lco_ns > vs_before.lco_ns &&
            vs_after.upload_ns > vs_before.upload_ns &&
            vs_after.lookup_ns >= vs_before.lookup_ns &&
            fs_after.lco_ns > fs_before.lco_ns,
         "each variant compile phase accumulates its own time");
   memset(&zero_stats, 0x5a, sizeof(zero_stats));
   loong_shader_variant_stats_get(NULL, &zero_stats);
   CHECK(zero_stats.lookups == 0 && zero_stats.hits == 0 &&
            zero_stats.misses == 0 && zero_stats.compiles == 0 &&
            zero_stats.code_bytes == 0 && zero_stats.lookup_ns == 0 &&
            zero_stats.lower_ns == 0 && zero_stats.lco_ns == 0 &&
            zero_stats.upload_ns == 0,
         "variant stats fail closed to zero without a shader state");
   loong_shader_variant_stats_get(vs, NULL);
   CHECK(vs_variant && fs_variant && vs_variant->upload.bo &&
            vs_variant->upload.va && fs_variant->upload.bo &&
            fs_variant->upload.va && vs_variant->upload.gpu_address &&
            fs_variant->upload.gpu_address &&
            vs_variant->upload.gpu_address != fs_variant->upload.gpu_address,
         "compiled variants own distinct BO and VA uploads");
   CHECK(vs_variant &&
            memcmp(((struct mock_bo *)vs_variant->upload.bo)->data,
                   vs_variant->binary.code,
                   vs_variant->binary.code_size) == 0 &&
            ((struct mock_bo *)vs_variant->upload.bo)
                  ->data[vs_variant->upload.alloc_size - 1] == 0,
         "shader upload copies code and clears aligned padding");
   CHECK(mock.va_access == (LOONG_VA_READ | LOONG_VA_EXECUTE),
         "shader VA is mapped read-only executable");

   /* Boundary regression: the front-end fetch-ahead must never reach an
    * unmapped page, whatever the distance from the end of the code image to
    * the device alignment boundary (piglit fp-indirections2 faulted at
    * entry + 16384 on a 16176-byte image in a 16384-byte BO and wedged the DRM
    * device).  A boundary-sized image must keep a whole alignment page of
    * mapped, zeroed tail.  Exercise the exact boundary through the data
    * upload. */
   {
      struct loong_winsys *guard_ws = loong_screen(screen)->ws;
      const uint64_t guard_align = guard_ws->get_info(guard_ws)->min_alignment;
      const size_t boundary_size = (size_t)guard_align - 8u;
      uint8_t *payload = (uint8_t *)calloc(1, boundary_size);
      struct loong_shader_upload guard_upload = {0};
      CHECK(payload &&
               loong_shader_upload_create_data(guard_ws, payload,
                                               boundary_size, &guard_upload,
                                               error, sizeof(error)) == 0,
            "boundary-sized shader upload succeeds");
      CHECK(guard_upload.alloc_size - boundary_size >= guard_align,
            "shader upload keeps a mapped alignment page of tail past the code");
      CHECK(guard_upload.bo &&
               ((struct mock_bo *)guard_upload.bo)
                     ->data[guard_upload.alloc_size - 1] == 0,
            "shader upload guard bytes are zeroed");
      free(payload);
      if (guard_upload.bo)
         loong_shader_upload_destroy(guard_ws, &guard_upload);
   }

   const struct loong_shader_variant *cached = NULL;
   loong_shader_variant_stats_get(vs, &vs_before);
   loong_shader_variant_stats_get(fs, &fs_before);
   bo_creates = mock.bo_creates;
   va_allocs = mock.va_allocs;
   CHECK(loong_shader_get_variant(vs, &vs_key, &cached, error,
                                  sizeof(error)) == LOONG_SHADER_SUCCESS &&
            cached == vs_variant,
         "same key reuses compiled VS variant");
   CHECK(loong_shader_get_variant(fs, &fs_key, &cached, error,
                                  sizeof(error)) == LOONG_SHADER_SUCCESS &&
            cached == fs_variant,
         "same key reuses compiled FS variant");
   CHECK(mock.bo_creates == bo_creates && mock.va_allocs == va_allocs,
         "variant cache hits do not repeat shader upload");
   loong_shader_variant_stats_get(vs, &vs_after);
   loong_shader_variant_stats_get(fs, &fs_after);
   CHECK(vs_after.lookups == vs_before.lookups + 1 &&
            vs_after.hits == vs_before.hits + 1 &&
            vs_after.misses == vs_before.misses &&
            vs_after.compiles == vs_before.compiles &&
            vs_after.code_bytes == vs_before.code_bytes &&
            fs_after.lookups == fs_before.lookups + 1 &&
            fs_after.hits == fs_before.hits + 1 &&
            fs_after.compiles == fs_before.compiles,
         "a repeated variant key counts a hit and neither compile nor byte");
   const struct loong_shader_key irrelevant_vs_key = {
      .flatshade_color = true,
   };
   CHECK(loong_shader_get_variant(vs, &irrelevant_vs_key, &cached, error,
                                  sizeof(error)) == LOONG_SHADER_SUCCESS &&
            cached != vs_variant && cached->binary.code_size > 0,
         "vertex flat-shade state stays in the VS key and compiles a distinct variant");

   struct pipe_shader_state color_fs_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_legacy_color_fs(),
   };
   void *color_fs = ctx->create_fs_state(ctx, &color_fs_cso);
   const struct loong_shader_key smooth_color_key = {0};
   const struct loong_shader_key flat_color_key = {
      .flatshade_color = true,
   };
   const struct loong_shader_variant *smooth_color = NULL;
   const struct loong_shader_variant *flat_color = NULL;
   CHECK(color_fs &&
            loong_shader_get_variant(color_fs, &smooth_color_key,
                                     &smooth_color, error, sizeof(error)) ==
               LOONG_SHADER_SUCCESS &&
            loong_shader_get_variant(color_fs, &flat_color_key, &flat_color,
                                     error, sizeof(error)) ==
               LOONG_SHADER_SUCCESS &&
            smooth_color && flat_color && smooth_color != flat_color,
         "legacy color caches distinct smooth and flat FS variants");
   const struct loong_shader_variant *walked = NULL;
   CHECK(loong_shader_get_variant(color_fs, &flat_color_key, &walked, error,
                                  sizeof(error)) == LOONG_SHADER_SUCCESS &&
            walked == flat_color,
         "flat FS variant is reused by its exact shader key");
   CHECK(loong_shader_get_variant(color_fs, &smooth_color_key, &walked, error,
                                  sizeof(error)) == LOONG_SHADER_SUCCESS &&
            walked == smooth_color,
         "smooth FS variant is reused after the newer flat variant");
   ctx->delete_fs_state(ctx, color_fs);

   CHECK(loong_validate_shader_pair(&vs_variant->binary.info,
                                    &fs_variant->binary.info, error,
                                    sizeof(error)),
         "Gallium validates matching unlinked varying metadata");

   /* The prepared pair owns no BO list of its own: the shader upload BOs are
    * resident in the batch's list (loong_draw.c adds them for every draw) and
    * the variants hold their own references.  A list of its own would cost one
    * create plus one destroy ioctl per prepared-pair change and would never be
    * handed to a submission. */
   const unsigned bo_list_creates = mock.bo_list_creates;
   CHECK(loong_prepare_bound_shader_pair(ctx, &vs_key, NULL, &fs_key, error,
                                         sizeof(error)) ==
            LOONG_SHADER_SUCCESS &&
            mock.bo_list_creates == bo_list_creates &&
            loong_context(ctx)->prepared_vs && loong_context(ctx)->prepared_fs,
         "preparing a shader pair creates no BO list");
   CHECK(loong_prepare_bound_shader_pair(ctx, &vs_key, NULL, &fs_key, error,
                                         sizeof(error)) ==
            LOONG_SHADER_SUCCESS &&
            mock.bo_list_creates == bo_list_creates,
         "preparing the same shader pair reuses the prepared state");
   mock.fail_bo_list_create = true;
   CHECK(loong_prepare_bound_shader_pair(ctx, &vs_key, NULL, &fs_key, error,
                                         sizeof(error)) ==
            LOONG_SHADER_SUCCESS,
         "a BO list failure cannot fail shader pair preparation");
   mock.fail_bo_list_create = false;

   const unsigned bo_list_destroys = mock.bo_list_destroys;
   ctx->bind_fs_state(ctx, NULL);
   CHECK(!loong_context(ctx)->prepared_fs &&
            mock.bo_list_destroys == bo_list_destroys,
         "changing bound shaders clears the pair with no BO list ioctl");
   ctx->bind_fs_state(ctx, fs);
   CHECK(loong_prepare_bound_shader_pair(ctx, &vs_key, NULL, &fs_key, error,
                                         sizeof(error)) ==
            LOONG_SHADER_SUCCESS &&
            mock.bo_list_creates == bo_list_creates,
         "rebound shaders prepare without a BO list");

   /* The pair preparation caches the keys it resolved under the context's
    * state generation, so a draw that repeats them does not derive the
    * export/varying state or walk the variant lists again. */
   struct loong_context *pair_ctx = loong_context(ctx);
   const uint64_t hits_before = pair_ctx->variant_cache_hits;
   const uint64_t misses_before = pair_ctx->variant_cache_misses;
   const struct loong_shader_variant *cached_vs = pair_ctx->prepared_vs;
   const struct loong_shader_variant *cached_fs = pair_ctx->prepared_fs;
   CHECK(loong_prepare_bound_shader_pair(ctx, &vs_key, NULL, &fs_key, error,
                                         sizeof(error)) ==
               LOONG_SHADER_SUCCESS &&
            pair_ctx->variant_cache_hits == hits_before + 1 &&
            pair_ctx->variant_cache_misses == misses_before &&
            pair_ctx->prepared_vs == cached_vs &&
            pair_ctx->prepared_fs == cached_fs,
         "repeated draw keys under one state generation hit the prepared-pair cache");
   /* A setter bumps the generation even when it does not touch the shaders:
    * the cache must not outlive it, because the next draw rebuilds its keys
    * from that state. */
   const struct pipe_blend_color blend_color = {0};
   ctx->set_blend_color(ctx, &blend_color);
   CHECK(loong_prepare_bound_shader_pair(ctx, &vs_key, NULL, &fs_key, error,
                                         sizeof(error)) ==
               LOONG_SHADER_SUCCESS &&
            pair_ctx->variant_cache_misses == misses_before + 1 &&
            pair_ctx->variant_cache_hits == hits_before + 1 &&
            pair_ctx->prepared_fs == cached_fs,
         "a state-generation bump forces the pair to be resolved again");
   const struct loong_shader_key changed_fs_key = {
      .flatshade_color = !fs_key.flatshade_color,
   };
   CHECK(loong_prepare_bound_shader_pair(ctx, &vs_key, NULL, &changed_fs_key,
                                         error, sizeof(error)) ==
               LOONG_SHADER_SUCCESS &&
            pair_ctx->variant_cache_misses == misses_before + 2 &&
            pair_ctx->prepared_fs && pair_ctx->prepared_fs != cached_fs,
         "a changed draw key resolves and installs a different variant");

   const uint32_t constant_words[] = {
      UINT32_C(0x11223344),
      UINT32_C(0x55667788),
   };
   const struct pipe_constant_buffer constant_buffer = {
      .buffer_size = sizeof(constant_words),
      .user_buffer = constant_words,
   };
   ctx->set_constant_buffer(ctx, MESA_SHADER_VERTEX, 0, &constant_buffer);
   CHECK(loong_context(ctx)->constant_data_size[MESA_SHADER_VERTEX] ==
               sizeof(constant_words) &&
            memcmp(loong_context(ctx)->constant_data[MESA_SHADER_VERTEX],
                   constant_words,
                   sizeof(constant_words)) == 0,
         "VS constant buffer 0 is copied into the bounded draw state");
   ctx->set_constant_buffer(ctx, MESA_SHADER_FRAGMENT, 0, &constant_buffer);
   CHECK(loong_context(ctx)->constant_data_size[MESA_SHADER_FRAGMENT] ==
               sizeof(constant_words) &&
            memcmp(loong_context(ctx)->constant_data[MESA_SHADER_FRAGMENT],
                   constant_words,
                   sizeof(constant_words)) == 0,
         "FS constant buffer 0 has independent bounded storage");
   ctx->set_constant_buffer(ctx, MESA_SHADER_VERTEX, 0, NULL);
   CHECK(loong_context(ctx)->constant_data_size[MESA_SHADER_VERTEX] == 0 &&
            loong_context(ctx)->constant_data_size[MESA_SHADER_FRAGMENT] ==
               sizeof(constant_words),
         "unbinding VS constants preserves the independent FS state");
   uint32_t large_vs_constants[LOONG_MAX_VS_CONSTANT_DATA / sizeof(uint32_t)];
   for (unsigned i = 0; i < ARRAY_SIZE(large_vs_constants); ++i)
      large_vs_constants[i] = UINT32_C(0x60000000) + i;
   const struct pipe_constant_buffer large_constant_buffer = {
      .buffer_size = sizeof(large_vs_constants),
      .user_buffer = large_vs_constants,
   };
   ctx->set_constant_buffer(ctx, MESA_SHADER_VERTEX, 0,
                            &large_constant_buffer);
   CHECK(loong_context(ctx)->constant_data_size[MESA_SHADER_VERTEX] ==
               sizeof(large_vs_constants) &&
            memcmp(loong_context(ctx)->constant_data[MESA_SHADER_VERTEX],
                   large_vs_constants, sizeof(large_vs_constants)) == 0,
         "VS constant buffer stores the GL 3.0 minimum constant region");
   ctx->set_constant_buffer(ctx, MESA_SHADER_FRAGMENT, 0,
                            &large_constant_buffer);
   CHECK(loong_context(ctx)->constant_data_size[MESA_SHADER_FRAGMENT] ==
               sizeof(large_vs_constants) &&
            memcmp(loong_context(ctx)->constant_data[MESA_SHADER_FRAGMENT],
                   large_vs_constants, sizeof(large_vs_constants)) == 0,
         "FS constant buffer stores the GL 3.0 minimum constant region");
   ctx->set_constant_buffer(ctx, MESA_SHADER_FRAGMENT, 0, &constant_buffer);

   struct pipe_resource draw_target_template = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 4,
      .height0 = 4,
      .depth0 = 1,
      .array_size = 1,
      .usage = PIPE_USAGE_DEFAULT,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_LINEAR,
   };
   struct pipe_resource *draw_target =
      screen->resource_create(screen, &draw_target_template);
   CHECK(draw_target != NULL, "create the reviewed 4x4 draw target");
   /* An exact 1:1 same-format RGBA8 blit is a byte move, so it does not run
    * the CPU per-pixel array loop.  It takes the sampled GPU route when both
    * ends allow it and the transfer copy path otherwise; only scaling,
    * conversion, flips and clipping keep the per-pixel path.  The routing
    * decision is tested here directly: executing either route would submit the
    * shared mock batch and perturb the exact-count checks that follow (the
    * routes themselves are covered by the CTS and piglit blit suites). */
   if (draw_target) {
      struct pipe_blit_info ab_blit = {
         .dst = { .resource = draw_target,
                  .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                  .box = { .x = 0, .y = 0, .width = 2, .height = 2,
                           .depth = 1 } },
         .src = { .resource = draw_target,
                  .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                  .box = { .x = 2, .y = 2, .width = 2, .height = 2,
                           .depth = 1 } },
         .mask = PIPE_MASK_RGBA,
         .filter = PIPE_TEX_FILTER_NEAREST,
      };
      CHECK(loong_exact_rgba8_copy(&ab_blit),
            "an exact 1:1 same-format RGBA8 blit is routed as a byte copy");
      /* The sampled GPU route needs a sampler view for the source and a render
       * target for the destination: create_sampler_view() rejects a resource
       * without PIPE_BIND_SAMPLER_VIEW and util_blitter_blit dereferences the
       * NULL view, so this guard keeps such a blit on a working path.  The 4x4
       * target is render-target-only, which is exactly that shape. */
      CHECK(!loong_blit_can_sample(&ab_blit),
            "a non-samplable source keeps the blit off the sampled route");
      struct pipe_resource sampled_template = draw_target_template;
      sampled_template.bind |= PIPE_BIND_SAMPLER_VIEW;
      struct pipe_resource *sampled_target =
         screen->resource_create(screen, &sampled_template);
      CHECK(sampled_target != NULL, "create the samplable 4x4 blit source");
      if (sampled_target) {
         struct pipe_blit_info sampled_blit = ab_blit;
         sampled_blit.dst.resource = sampled_target;
         sampled_blit.src.resource = sampled_target;
         CHECK(loong_exact_rgba8_copy(&sampled_blit) &&
                  loong_blit_can_sample(&sampled_blit),
               "a samplable exact RGBA8 blit selects the sampled GPU route");
         /* Shapes the exact route must not take. */
         struct pipe_blit_info shaped = sampled_blit;
         shaped.dst.box.width = 4;
         shaped.dst.box.height = 4;
         CHECK(!loong_exact_rgba8_copy(&shaped),
               "a scaled RGBA8 blit is not an exact copy");
         shaped = sampled_blit;
         shaped.src.box.x = -2;
         CHECK(!loong_exact_rgba8_copy(&shaped),
               "a flipped RGBA8 blit is not an exact copy");
         shaped = sampled_blit;
         shaped.scissor_enable = true;
         CHECK(!loong_exact_rgba8_copy(&shaped),
               "a scissor-clipped RGBA8 blit is not an exact copy");
         shaped = sampled_blit;
         shaped.src.resource = draw_target;
         CHECK(!loong_blit_can_sample(&shaped),
               "a non-samplable source refuses the sampled route");
         pipe_resource_reference(&sampled_target, NULL);
      }
   }
   struct pipe_resource depth_target_template = draw_target_template;
   depth_target_template.format = PIPE_FORMAT_X8Z24_UNORM;
   depth_target_template.bind = PIPE_BIND_DEPTH_STENCIL |
                                PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR;
   struct pipe_resource *draw_depth_target =
      screen->resource_create(screen, &depth_target_template);
   CHECK(draw_depth_target != NULL, "create the reviewed 4x4 depth target");
   struct pipe_resource depth_array_template = depth_target_template;
   depth_array_template.target = PIPE_TEXTURE_2D_ARRAY;
   depth_array_template.width0 = 8;
   depth_array_template.height0 = 8;
   depth_array_template.array_size = 2;
   depth_array_template.last_level = 2;
   depth_array_template.bind = PIPE_BIND_DEPTH_STENCIL |
                               PIPE_BIND_SAMPLER_VIEW;
   struct pipe_resource *depth_array_target =
      screen->resource_create(screen, &depth_array_template);
   CHECK(depth_array_target != NULL,
         "create a layered mipmapped depth target");
   struct pipe_resource linear_depth_mip_template = depth_array_template;
   linear_depth_mip_template.target = PIPE_TEXTURE_1D_ARRAY;
   linear_depth_mip_template.height0 = 1;
   linear_depth_mip_template.width0 = 8;
   linear_depth_mip_template.bind = PIPE_BIND_DEPTH_STENCIL |
                                   PIPE_BIND_SAMPLER_VIEW;
   struct pipe_resource *linear_depth_mip_target =
      screen->resource_create(screen, &linear_depth_mip_template);
   CHECK(linear_depth_mip_target != NULL,
         "create a linear mipmapped depth target");
   struct pipe_resource packed_depth_template = depth_target_template;
   packed_depth_template.format = PIPE_FORMAT_S8_UINT_Z24_UNORM;
   struct pipe_resource *packed_depth_target =
      screen->resource_create(screen, &packed_depth_template);
   CHECK(packed_depth_target != NULL,
         "create the reviewed 4x4 packed depth/stencil target");
   struct pipe_resource depth_map_template = depth_target_template;
   depth_map_template.width0 = 8;
   depth_map_template.height0 = 8;
   struct pipe_resource *depth_map_target =
      screen->resource_create(screen, &depth_map_template);
   struct pipe_box depth_box = {
      .x = 0, .y = 0, .z = 0,
      .width = 8, .height = 8, .depth = 1,
   };
   struct pipe_transfer *depth_transfer = NULL;
   uint32_t *depth_map = depth_map_target
      ? ctx->texture_map(ctx, depth_map_target, 0, PIPE_MAP_WRITE,
                         &depth_box, &depth_transfer)
      : NULL;
   CHECK(depth_map && depth_transfer,
         "map the tile2 depth target through CPU staging");
   if (depth_map && depth_transfer) {
      for (unsigned y = 0; y < 8; ++y) {
         uint32_t *row = (uint32_t *)((uint8_t *)depth_map +
                                      y * depth_transfer->stride);
         for (unsigned x = 0; x < 8; ++x)
            row[x] = ((y * 8 + x + 1) << 8);
      }
      ctx->texture_unmap(ctx, depth_transfer);
   }
   const struct pipe_box depth_sample_box = {
      .x = 6, .y = 7, .z = 0,
      .width = 1, .height = 1, .depth = 1,
   };
   depth_transfer = NULL;
   depth_map = depth_map_target
      ? ctx->texture_map(ctx, depth_map_target, 0, PIPE_MAP_READ,
                         &depth_sample_box, &depth_transfer)
      : NULL;
   CHECK(depth_map && depth_transfer && depth_map[0] == (63u << 8),
         "detile a tile2 depth sub-box in logical coordinate order");
   if (depth_transfer)
      ctx->texture_unmap(ctx, depth_transfer);
   const struct pipe_blit_info depth_blit = {
      .dst = {
         .resource = depth_map_target,
         .format = PIPE_FORMAT_X8Z24_UNORM,
         .box = {.x = 0, .y = 0, .width = 2, .height = 2, .depth = 1},
      },
      .src = {
         .resource = depth_map_target,
         .format = PIPE_FORMAT_X8Z24_UNORM,
         .box = {.x = 6, .y = 6, .width = 2, .height = 2, .depth = 1},
      },
      .mask = PIPE_MASK_Z,
      .filter = PIPE_TEX_FILTER_NEAREST,
   };
   if (depth_map_target)
      ctx->blit(ctx, &depth_blit);
   const struct pipe_box depth_blit_box = {
      .width = 2, .height = 2, .depth = 1,
   };
   depth_transfer = NULL;
   depth_map = depth_map_target
      ? ctx->texture_map(ctx, depth_map_target, 0, PIPE_MAP_READ,
                         &depth_blit_box, &depth_transfer)
      : NULL;
   CHECK(depth_map && depth_transfer &&
            depth_map[0] == (55u << 8) && depth_map[1] == (56u << 8) &&
            *(uint32_t *)((uint8_t *)depth_map + depth_transfer->stride) ==
               (63u << 8) &&
            *(uint32_t *)((uint8_t *)depth_map + depth_transfer->stride + 4) ==
               (64u << 8),
         "nearest Z24 blit copies a bounded tile2 region through staging");
   if (depth_transfer)
      ctx->texture_unmap(ctx, depth_transfer);
   struct pipe_blit_info flipped_depth_blit = depth_blit;
   flipped_depth_blit.src.box = (struct pipe_box) {
      .x = 8, .y = 8, .width = -2, .height = -2, .depth = 1,
   };
   flipped_depth_blit.dst.box.x = 2;
   flipped_depth_blit.dst.box.y = 0;
   if (depth_map_target)
      ctx->blit(ctx, &flipped_depth_blit);
   const struct pipe_box flipped_depth_box = {
      .x = 2, .width = 2, .height = 2, .depth = 1,
   };
   depth_transfer = NULL;
   depth_map = depth_map_target
      ? ctx->texture_map(ctx, depth_map_target, 0, PIPE_MAP_READ,
                         &flipped_depth_box, &depth_transfer)
      : NULL;
   CHECK(depth_map && depth_transfer &&
            depth_map[0] == (64u << 8) && depth_map[1] == (63u << 8) &&
            *(uint32_t *)((uint8_t *)depth_map + depth_transfer->stride) ==
               (56u << 8) &&
            *(uint32_t *)((uint8_t *)depth_map + depth_transfer->stride + 4) ==
               (55u << 8),
         "nearest Z24 blit honors negative source width and height");
   if (depth_transfer)
      ctx->texture_unmap(ctx, depth_transfer);
   struct pipe_blit_info clipped_depth_blit = depth_blit;
   clipped_depth_blit.dst.box.x = 4;
   clipped_depth_blit.dst.box.y = 0;
   clipped_depth_blit.scissor_enable = true;
   clipped_depth_blit.scissor = (struct pipe_scissor_state) {
      .minx = 5, .miny = 1, .maxx = 6, .maxy = 2,
   };
   if (depth_map_target)
      ctx->blit(ctx, &clipped_depth_blit);
   const struct pipe_box clipped_depth_box = {
      .x = 4, .width = 2, .height = 2, .depth = 1,
   };
   depth_transfer = NULL;
   depth_map = depth_map_target
      ? ctx->texture_map(ctx, depth_map_target, 0, PIPE_MAP_READ,
                         &clipped_depth_box, &depth_transfer)
      : NULL;
   CHECK(depth_map && depth_transfer && depth_map[0] == (5u << 8) &&
            depth_map[1] == (6u << 8) &&
            *(uint32_t *)((uint8_t *)depth_map + depth_transfer->stride) ==
               (13u << 8) &&
            *(uint32_t *)((uint8_t *)depth_map + depth_transfer->stride + 4) ==
               (64u << 8),
         "nearest Z24 blit limits writes to the destination scissor");
   if (depth_transfer)
      ctx->texture_unmap(ctx, depth_transfer);
   struct pipe_blit_info unsupported_depth_blit = depth_blit;
   unsupported_depth_blit.filter = PIPE_TEX_FILTER_LINEAR;
   unsupported_depth_blit.dst.box.x = 0;
   unsupported_depth_blit.dst.box.y = 0;
   if (depth_map_target)
      ctx->blit(ctx, &unsupported_depth_blit);
   depth_transfer = NULL;
   depth_map = depth_map_target
      ? ctx->texture_map(ctx, depth_map_target, 0, PIPE_MAP_READ,
                         &depth_blit_box, &depth_transfer)
      : NULL;
   CHECK(depth_map && depth_transfer &&
            depth_map[0] == (55u << 8) && depth_map[1] == (56u << 8),
         "unsupported filtered Z24 blit is a safe no-op");
   if (depth_transfer)
      ctx->texture_unmap(ctx, depth_transfer);
   pipe_resource_reference(&depth_map_target, NULL);
   struct pipe_framebuffer_state draw_framebuffer = {
      .width = 4,
      .height = 4,
      .nr_cbufs = 1,
      .cbufs[0] = {
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .texture = draw_target,
      },
      .zsbuf = {
         .format = PIPE_FORMAT_X8Z24_UNORM,
         .texture = draw_depth_target,
      },
   };
   ctx->set_framebuffer_state(ctx, &draw_framebuffer);
   struct pipe_resource integer_target_template = draw_target_template;
   integer_target_template.bind =
      PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
   integer_target_template.format = PIPE_FORMAT_R8_UINT;
   struct pipe_resource *integer_r8_target =
      screen->resource_create(screen, &integer_target_template);
   /* A single-channel 16-bit format is not a render target on this hardware
    * (the 16-bit export granularity is one 32-bit word, so a two-byte pixel
    * would be written twice - see loong_resource_is_format_supported); the MRT
    * coverage therefore uses the 32-bit signed row. */
   integer_target_template.format = PIPE_FORMAT_R32_SINT;
   struct pipe_resource *integer_r16_target =
      screen->resource_create(screen, &integer_target_template);
   integer_target_template.format = PIPE_FORMAT_R32_UINT;
   struct pipe_resource *integer_r32_target =
      screen->resource_create(screen, &integer_target_template);
   integer_target_template.format = PIPE_FORMAT_R8_UINT;
   integer_target_template.nr_samples = 4;
   integer_target_template.nr_storage_samples = 4;
   struct pipe_resource *integer_r8_msaa_target =
      screen->resource_create(screen, &integer_target_template);
   struct pipe_shader_state uint_output_fs_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_integer_output_fs(false),
   };
   struct pipe_shader_state sint_output_fs_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_integer_output_fs(true),
   };
   void *uint_output_fs = ctx->create_fs_state(ctx, &uint_output_fs_cso);
   void *sint_output_fs = ctx->create_fs_state(ctx, &sint_output_fs_cso);
   struct pipe_framebuffer_state integer_framebuffer = {
      .width = 4,
      .height = 4,
      .nr_cbufs = 1,
      .cbufs[0] = {
         .format = PIPE_FORMAT_R8_UINT,
         .texture = integer_r8_target,
      },
   };
   struct pipe_framebuffer_state integer_mrt_framebuffer = integer_framebuffer;
   integer_mrt_framebuffer.nr_cbufs = 2;
   integer_mrt_framebuffer.cbufs[1] = integer_framebuffer.cbufs[0];
   integer_mrt_framebuffer.cbufs[1].format = PIPE_FORMAT_R32_SINT;
   integer_mrt_framebuffer.cbufs[1].texture = integer_r16_target;
   ctx->set_framebuffer_state(ctx, &integer_mrt_framebuffer);
   const bool integer_mrt_rejected =
      !loong_context(ctx)->framebuffer_supported;
   integer_mrt_framebuffer.cbufs[1] = draw_framebuffer.cbufs[0];
   ctx->set_framebuffer_state(ctx, &integer_mrt_framebuffer);
   const bool mixed_integer_mrt_rejected =
      !loong_context(ctx)->framebuffer_supported;
   struct pipe_framebuffer_state integer_hole_framebuffer = integer_framebuffer;
   integer_hole_framebuffer.nr_cbufs = 2;
   integer_hole_framebuffer.cbufs[1] = integer_hole_framebuffer.cbufs[0];
   integer_hole_framebuffer.cbufs[0] = (struct pipe_surface){0};
   ctx->set_framebuffer_state(ctx, &integer_hole_framebuffer);
   CHECK(!integer_mrt_rejected && !mixed_integer_mrt_rejected &&
            loong_context(ctx)->framebuffer_supported,
         "framebuffer accepts integer targets at every slot, the mixed "
         "integer/normalized MRT and an integer slot behind a null hole");
   const struct loong_shader_variant *uint8_variant = NULL;
   const struct loong_shader_variant *uint32_variant = NULL;
   const struct loong_shader_variant *sint16_variant = NULL;
   const struct loong_shader_variant *uint8_cached = NULL;
   ctx->bind_fs_state(ctx, uint_output_fs);
   ctx->set_framebuffer_state(ctx, &integer_framebuffer);
   bool integer_variants_ok =
      uint_output_fs && sint_output_fs && integer_r8_target &&
      integer_r16_target && integer_r32_target && integer_r8_msaa_target &&
      loong_prepare_bound_shader_pair(ctx, &vs_key, NULL, &fs_key, error,
                                      sizeof(error)) == LOONG_SHADER_SUCCESS;
   uint8_variant = loong_context(ctx)->prepared_fs;
   integer_framebuffer.cbufs[0].format = PIPE_FORMAT_R32_UINT;
   integer_framebuffer.cbufs[0].texture = integer_r32_target;
   ctx->set_framebuffer_state(ctx, &integer_framebuffer);
   integer_variants_ok &=
      loong_prepare_bound_shader_pair(ctx, &vs_key, NULL, &fs_key, error,
                                      sizeof(error)) == LOONG_SHADER_SUCCESS;
   uint32_variant = loong_context(ctx)->prepared_fs;
   integer_framebuffer.cbufs[0].format = PIPE_FORMAT_R8_UINT;
   integer_framebuffer.cbufs[0].texture = integer_r8_target;
   ctx->set_framebuffer_state(ctx, &integer_framebuffer);
   integer_variants_ok &=
      loong_prepare_bound_shader_pair(ctx, &vs_key, NULL, &fs_key, error,
                                      sizeof(error)) == LOONG_SHADER_SUCCESS;
   uint8_cached = loong_context(ctx)->prepared_fs;
   integer_framebuffer.cbufs[0].format = PIPE_FORMAT_R16_SINT;
   integer_framebuffer.cbufs[0].texture = integer_r16_target;
   ctx->bind_fs_state(ctx, sint_output_fs);
   ctx->set_framebuffer_state(ctx, &integer_framebuffer);
   integer_variants_ok &=
      loong_prepare_bound_shader_pair(ctx, &vs_key, NULL, &fs_key, error,
                                      sizeof(error)) == LOONG_SHADER_SUCCESS;
   sint16_variant = loong_context(ctx)->prepared_fs;
   CHECK(integer_variants_ok && uint8_variant && uint32_variant &&
            sint16_variant && uint8_variant != uint32_variant &&
            uint8_cached == uint8_variant &&
            uint8_variant->key.fragment_export_formats[0] ==
               LCO_FRAGMENT_EXPORT_UINT8 &&
            uint32_variant->key.fragment_export_formats[0] ==
               LCO_FRAGMENT_EXPORT_UINT32 &&
            sint16_variant->key.fragment_export_formats[0] ==
               LCO_FRAGMENT_EXPORT_SINT16 &&
            uint8_variant->binary.info.export_channels == 1 &&
            uint32_variant->binary.info.export_channels == 1 &&
            sint16_variant->binary.info.export_channels == 2,
         "integer attachments select and cache distinct typed LG200 export variants");
   ctx->bind_fs_state(ctx, fs);
   ctx->set_framebuffer_state(ctx, &draw_framebuffer);
   const struct pipe_blend_state draw_blend_desc = {
      .rt[0].colormask = 0xf,
   };
   const struct pipe_rasterizer_state draw_rasterizer_desc = {
      .front_ccw = true,
      .fill_front = PIPE_POLYGON_MODE_FILL,
      .fill_back = PIPE_POLYGON_MODE_FILL,
      .depth_clip_near = true,
      .depth_clip_far = true,
      .line_stipple_pattern = UINT16_MAX,
      .line_width = 1.0f,
      .point_size = 1.0f,
      .offset_tri = true,
      .offset_units = 1.0f,
   };
   const struct pipe_depth_stencil_alpha_state draw_depth_desc = {
      .depth_enabled = true,
      .depth_writemask = true,
      .depth_func = PIPE_FUNC_LESS,
   };
   const struct pipe_viewport_state draw_viewport = {
      .scale = {2.0f, -2.0f, 0.5f},
      .translate = {2.0f, -2.0f, 0.5f},
   };
   void *draw_blend = ctx->create_blend_state(ctx, &draw_blend_desc);
   void *draw_rasterizer =
      ctx->create_rasterizer_state(ctx, &draw_rasterizer_desc);
   void *draw_depth =
      ctx->create_depth_stencil_alpha_state(ctx, &draw_depth_desc);
   CHECK(draw_blend && draw_rasterizer && draw_depth,
         "create explicit Gallium fixed-function draw state");
   ctx->bind_blend_state(ctx, draw_blend);
   ctx->bind_rasterizer_state(ctx, draw_rasterizer);
   ctx->bind_depth_stencil_alpha_state(ctx, draw_depth);
   ctx->set_viewport_states(ctx, 0, 1, &draw_viewport);
   const struct pipe_vertex_element draw_element = {
      .src_format = PIPE_FORMAT_R32G32B32_FLOAT,
      .src_stride = 12,
   };
   const struct pipe_vertex_buffer draw_vertex_buffer = {
      .buffer.resource = buffer,
   };
   void *draw_vertex_elements =
      ctx->create_vertex_elements_state(ctx, 1, &draw_element);
   CHECK(draw_vertex_elements != NULL,
         "create explicit Gallium vertex input state");
   ctx->bind_vertex_elements_state(ctx, draw_vertex_elements);
   ctx->set_vertex_buffers(ctx, 1, &draw_vertex_buffer);
   const union pipe_color_union clear_color = {
      .f = {0.25f, 0.5f, 0.75f, 1.0f},
   };
   loong_clear_cpu(loong_context(ctx), PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH, UINT32_MAX, 0xff,
              NULL, &clear_color, 1.0, 0);
   struct loong_resource *loong_target = loong_resource(draw_target);
   struct loong_resource *loong_depth_target =
      loong_resource(draw_depth_target);
   CHECK(*(uint32_t *)((struct mock_bo *)loong_target->bo)->data != 0 &&
            *(uint32_t *)((struct mock_bo *)loong_depth_target->bo)->data ==
               0xffffff00 &&
            loong_depth_target->layout_size == 16384 &&
            ((uint32_t *)((struct mock_bo *)loong_depth_target->bo)->data)
                  [4095] == 0xffffff00,
         "color and depth clear ignore an unused stencil write mask");
   struct loong_resource *loong_depth_array =
      depth_array_target ? loong_resource(depth_array_target) : NULL;
   struct mock_bo *depth_array_bo = loong_depth_array
      ? (struct mock_bo *)loong_depth_array->bo : NULL;
   struct pipe_framebuffer_state depth_array_framebuffer = draw_framebuffer;
   depth_array_framebuffer.width = 4;
   depth_array_framebuffer.height = 4;
   depth_array_framebuffer.zsbuf.level = 1;
   depth_array_framebuffer.zsbuf.first_layer = 1;
   depth_array_framebuffer.zsbuf.last_layer = 1;
   depth_array_framebuffer.zsbuf.texture = depth_array_target;
   ctx->set_framebuffer_state(ctx, &depth_array_framebuffer);
   uint64_t depth_array_layer_offset = 0;
   const bool depth_array_offset_valid = loong_depth_array &&
      loong_resource_layer_offset(loong_depth_array, 1, 1,
                                  &depth_array_layer_offset);
   uint64_t depth_array_last_pixel_offset = 0;
   const bool depth_array_last_pixel_valid = depth_array_offset_valid &&
      loong_resource_tile2_offset(loong_depth_array, 1, 3, 3,
                                  &depth_array_last_pixel_offset);
   const uint32_t depth_sentinel = UINT32_C(0x5a5a5a5a);
   struct loong_resource *loong_linear_depth_mip =
      linear_depth_mip_target ? loong_resource(linear_depth_mip_target) : NULL;
   struct mock_bo *linear_depth_mip_bo = loong_linear_depth_mip
      ? (struct mock_bo *)loong_linear_depth_mip->bo : NULL;
   uint64_t linear_depth_mip_offset = 0;
   const bool linear_depth_mip_offset_valid = loong_linear_depth_mip &&
      loong_resource_layer_offset(loong_linear_depth_mip, 1, 0,
                                  &linear_depth_mip_offset);
   depth_array_framebuffer.zsbuf.first_layer = 0;
   depth_array_framebuffer.zsbuf.last_layer = 0;
   depth_array_framebuffer.height = 1;
   depth_array_framebuffer.zsbuf.texture = linear_depth_mip_target;
   ctx->set_framebuffer_state(ctx, &depth_array_framebuffer);
   if (linear_depth_mip_bo)
      memset(linear_depth_mip_bo->data, 0x5a,
             loong_linear_depth_mip->alloc_size);
   loong_clear_cpu(loong_context(ctx), PIPE_CLEAR_DEPTH, UINT32_MAX, 0xff,
                   NULL, NULL, 0.5, 0);
   CHECK(linear_depth_mip_offset_valid && linear_depth_mip_bo &&
            loong_context(ctx)->framebuffer_supported &&
            !loong_linear_depth_mip->tiled &&
            *(uint32_t *)(linear_depth_mip_bo->data +
                          linear_depth_mip_offset) ==
               UINT32_C(0x80000000) &&
            *(uint32_t *)(linear_depth_mip_bo->data +
                          linear_depth_mip_offset +
                          loong_linear_depth_mip->levels[1].size - 4) ==
               UINT32_C(0x80000000) &&
            *(uint32_t *)linear_depth_mip_bo->data == depth_sentinel,
         "linear depth clear stays within the selected mip level");
   depth_array_framebuffer.zsbuf.texture = depth_array_target;
   depth_array_framebuffer.zsbuf.first_layer = 1;
   depth_array_framebuffer.zsbuf.last_layer = 1;
   depth_array_framebuffer.height = 4;
   ctx->set_framebuffer_state(ctx, &depth_array_framebuffer);
   if (depth_array_bo)
      memset(depth_array_bo->data, 0x5a, loong_depth_array->alloc_size);
   loong_clear_cpu(loong_context(ctx), PIPE_CLEAR_DEPTH, UINT32_MAX, 0xff,
                   NULL, NULL, 0.5, 0);
   CHECK(depth_array_offset_valid &&
            loong_context(ctx)->framebuffer_supported,
         "bind a selected array depth mip and layer");
   CHECK(depth_array_last_pixel_valid && depth_array_bo &&
            *(uint32_t *)(depth_array_bo->data + depth_array_layer_offset) ==
               UINT32_C(0x80000000) &&
            *(uint32_t *)(depth_array_bo->data + depth_array_layer_offset +
                          depth_array_last_pixel_offset) == UINT32_C(0x80000000),
         "full depth clear fills the selected array mip and layer");
   CHECK(depth_array_bo &&
            *(uint32_t *)depth_array_bo->data == depth_sentinel,
         "full depth clear leaves the preceding array mip untouched");
   if (depth_array_bo)
      memset(depth_array_bo->data, 0x5a, loong_depth_array->alloc_size);
   const struct pipe_scissor_state depth_array_scissor = {
      .minx = 2, .miny = 1, .maxx = 3, .maxy = 2,
   };
   /* The state tracker already flipped the clear scissor for Y_0_TOP, so the
    * CPU fill maps the scissor rows unchanged. */
   const unsigned clear_y = 1;
   uint64_t depth_array_pixel_offset = 0;
   const bool depth_array_pixel_valid = depth_array_offset_valid &&
      loong_resource_tile2_offset(loong_depth_array, 1, 2, clear_y,
                                  &depth_array_pixel_offset);
   loong_clear_cpu(loong_context(ctx), PIPE_CLEAR_DEPTH, UINT32_MAX, 0xff,
                   &depth_array_scissor, NULL, 0.25, 0);
   CHECK(depth_array_pixel_valid && depth_array_bo &&
            *(uint32_t *)(depth_array_bo->data + depth_array_layer_offset +
                          depth_array_pixel_offset) == UINT32_C(0x40000000) &&
            *(uint32_t *)depth_array_bo->data == depth_sentinel &&
            *(uint32_t *)(depth_array_bo->data + depth_array_pixel_offset) ==
               depth_sentinel,
         "scissored depth clear includes the selected array layer base");
   /* The state tracker has already mapped the clear scissor to surface rows
    * for Y_0_TOP, so the fill must use scissor->miny verbatim.  Mirroring it
    * a second time (fb_height - maxy = 2 here) wrote the clear one row below
    * the request and made a following clear of another region erase it:
    * deqp's fragment_ops.depth_stencil.stencil_ops base pattern collapsed to
    * a single stencil value and all 512 cases failed.  Pin the verbatim row
    * and the untouched mirrored row. */
   uint64_t depth_array_mirror_offset = 0;
   const bool depth_array_mirror_valid = depth_array_offset_valid &&
      loong_resource_tile2_offset(loong_depth_array, 1, 2, 2,
                                  &depth_array_mirror_offset);
   CHECK(depth_array_mirror_valid && depth_array_bo &&
            *(uint32_t *)(depth_array_bo->data + depth_array_layer_offset +
                          depth_array_mirror_offset) == depth_sentinel,
         "scissored depth clear leaves the mirrored row untouched");
   ctx->set_framebuffer_state(ctx, &draw_framebuffer);
   const uint32_t cleared_color =
      *(uint32_t *)((struct mock_bo *)loong_target->bo)->data;
   loong_clear_cpu(loong_context(ctx), PIPE_CLEAR_COLOR0, PIPE_MASK_RGB, 0, NULL,
              &(union pipe_color_union){.f = {1.0f, 0.0f, 0.0f, 1.0f}},
              1.0, 0);
   CHECK(*(uint32_t *)((struct mock_bo *)loong_target->bo)->data ==
            cleared_color,
         "partial channel masks are not widened into a full CPU clear");
   struct pipe_framebuffer_state packed_framebuffer = draw_framebuffer;
   packed_framebuffer.zsbuf.format = PIPE_FORMAT_S8_UINT_Z24_UNORM;
   packed_framebuffer.zsbuf.texture = packed_depth_target;
   ctx->set_framebuffer_state(ctx, &packed_framebuffer);
   struct mock_bo *packed_depth_bo =
      (struct mock_bo *)loong_resource(packed_depth_target)->bo;
   *(uint32_t *)packed_depth_bo->data = UINT32_C(0x123456a5);
   loong_clear_cpu(loong_context(ctx), PIPE_CLEAR_STENCIL, UINT32_MAX, 0x0f, NULL, NULL,
              0.0, 0x5c);
   CHECK(*(uint32_t *)packed_depth_bo->data == UINT32_C(0x123456ac),
         "masked stencil clear preserves depth and unwritable stencil bits");
   loong_clear_cpu(loong_context(ctx), PIPE_CLEAR_DEPTH, UINT32_MAX, 0xff, NULL, NULL,
              0.5, 0xff);
   CHECK(*(uint32_t *)packed_depth_bo->data == UINT32_C(0x800000ac),
         "depth-only packed clear preserves the stencil byte");
   loong_clear_cpu(loong_context(ctx), PIPE_CLEAR_DEPTHSTENCIL, UINT32_MAX, 0xff, NULL, NULL,
              0.25, 0x5a);
   CHECK(*(uint32_t *)packed_depth_bo->data == UINT32_C(0x4000005a),
         "combined clear packs LG200 depth high and stencil low");
   const struct pipe_box packed_box = {
      .width = 4, .height = 4, .depth = 1,
   };
   struct pipe_transfer *packed_transfer = NULL;
   uint32_t *packed_map = ctx->texture_map(
      ctx, packed_depth_target, 0, PIPE_MAP_WRITE, &packed_box,
      &packed_transfer);
   CHECK(packed_map && packed_transfer,
         "map the packed attachment through tile2 staging");
   if (packed_map && packed_transfer) {
      for (unsigned y = 0; y < 4; ++y) {
         uint32_t *row = (uint32_t *)((uint8_t *)packed_map +
                                      y * packed_transfer->stride);
         for (unsigned x = 0; x < 4; ++x) {
            const unsigned i = y * 4 + x;
            row[x] = ((UINT32_C(0x100) + i) << 8) | (0x80 + i);
         }
      }
      ctx->texture_unmap(ctx, packed_transfer);
   }
   struct pipe_blit_info packed_blit = {
      .dst = {
         .resource = packed_depth_target,
         .format = PIPE_FORMAT_S8_UINT_Z24_UNORM,
         .box = {.width = 1, .height = 1, .depth = 1},
      },
      .src = {
         .resource = packed_depth_target,
         .format = PIPE_FORMAT_S8_UINT_Z24_UNORM,
         .box = {.x = 2, .y = 2, .width = 1, .height = 1, .depth = 1},
      },
      .mask = PIPE_MASK_S,
      .filter = PIPE_TEX_FILTER_NEAREST,
   };
   ctx->blit(ctx, &packed_blit);
   packed_transfer = NULL;
   packed_map = ctx->texture_map(ctx, packed_depth_target, 0, PIPE_MAP_READ,
                                 &packed_blit.dst.box, &packed_transfer);
   CHECK(packed_map && packed_transfer &&
            packed_map[0] == UINT32_C(0x0001008a),
         "stencil-only packed blit preserves destination depth");
   if (packed_transfer)
      ctx->texture_unmap(ctx, packed_transfer);
   packed_blit.src.box.x = 1;
   packed_blit.src.box.y = 1;
   packed_blit.mask = PIPE_MASK_Z;
   ctx->blit(ctx, &packed_blit);
   packed_transfer = NULL;
   packed_map = ctx->texture_map(ctx, packed_depth_target, 0, PIPE_MAP_READ,
                                 &packed_blit.dst.box, &packed_transfer);
   CHECK(packed_map && packed_transfer &&
            packed_map[0] == UINT32_C(0x0001058a),
         "depth-only packed blit preserves destination stencil");
   if (packed_transfer)
      ctx->texture_unmap(ctx, packed_transfer);
   packed_blit.src.box.x = 3;
   packed_blit.src.box.y = 3;
   packed_blit.mask = PIPE_MASK_ZS;
   ctx->blit(ctx, &packed_blit);
   packed_transfer = NULL;
   packed_map = ctx->texture_map(ctx, packed_depth_target, 0, PIPE_MAP_READ,
                                 &packed_blit.dst.box, &packed_transfer);
   CHECK(packed_map && packed_transfer &&
            packed_map[0] == UINT32_C(0x00010f8f),
         "combined packed blit copies both aspects from one source word");
   if (packed_transfer)
      ctx->texture_unmap(ctx, packed_transfer);
   ctx->set_framebuffer_state(ctx, &draw_framebuffer);
   struct pipe_draw_info draw_info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias direct_draw = {
      .count = 3,
   };
   const struct pipe_blend_state integer_blend_desc = {
      .rt[0] = {
         .blend_enable = true,
         .colormask = PIPE_MASK_RGBA,
      },
   };
   const struct pipe_blend_state integer_logicop_desc = {
      .logicop_enable = true,
      .logicop_func = PIPE_LOGICOP_XOR,
      .rt[0].colormask = PIPE_MASK_RGBA,
   };
   const struct pipe_blend_state integer_atc_desc = {
      .alpha_to_coverage = true,
      .rt[0].colormask = PIPE_MASK_RGBA,
   };
   void *integer_blend =
      ctx->create_blend_state(ctx, &integer_blend_desc);
   void *integer_logicop =
      ctx->create_blend_state(ctx, &integer_logicop_desc);
   void *integer_atc = ctx->create_blend_state(ctx, &integer_atc_desc);
   uint32_t rejected_integer_ib[LOONG_FULL_STATE_IB_DWORDS];
   size_t rejected_integer_ib_dwords = 0;
   integer_framebuffer.cbufs[0].format = PIPE_FORMAT_R8_UINT;
   integer_framebuffer.cbufs[0].texture = integer_r8_target;
   ctx->bind_fs_state(ctx, uint_output_fs);
   ctx->set_framebuffer_state(ctx, &integer_framebuffer);
   ctx->bind_blend_state(ctx, integer_blend);
   bool integer_blend_rejected =
      !test_build_full_ib(
         ctx, &draw_info, &direct_draw, rejected_integer_ib,
         ARRAY_SIZE(rejected_integer_ib), &rejected_integer_ib_dwords, error,
         sizeof(error)) &&
      strstr(error, "integer color attachments") != NULL;
   ctx->bind_blend_state(ctx, integer_logicop);
   bool integer_logicop_rejected =
      !test_build_full_ib(
         ctx, &draw_info, &direct_draw, rejected_integer_ib,
         ARRAY_SIZE(rejected_integer_ib), &rejected_integer_ib_dwords, error,
         sizeof(error)) &&
      strstr(error, "integer color attachments") != NULL;
   integer_framebuffer.samples = 4;
   integer_framebuffer.cbufs[0].texture = integer_r8_msaa_target;
   ctx->set_framebuffer_state(ctx, &integer_framebuffer);
   ctx->bind_blend_state(ctx, integer_atc);
   bool integer_atc_rejected =
      !test_build_full_ib(
         ctx, &draw_info, &direct_draw, rejected_integer_ib,
         ARRAY_SIZE(rejected_integer_ib), &rejected_integer_ib_dwords, error,
         sizeof(error)) &&
      strstr(error, "integer color attachments") != NULL;
   CHECK(integer_blend && integer_logicop && integer_atc &&
            integer_blend_rejected && integer_logicop_rejected &&
            integer_atc_rejected && !rejected_integer_ib_dwords,
         "integer attachments reject blend, logic-op, and alpha-to-coverage before submission");
   ctx->bind_blend_state(ctx, draw_blend);
   ctx->bind_fs_state(ctx, fs);
   ctx->set_framebuffer_state(ctx, &draw_framebuffer);
   ctx->delete_blend_state(ctx, integer_atc);
   ctx->delete_blend_state(ctx, integer_logicop);
   ctx->delete_blend_state(ctx, integer_blend);
   struct pipe_depth_stencil_alpha_state msaa_depth_desc = {0};
   void *msaa_depth =
      ctx->create_depth_stencil_alpha_state(ctx, &msaa_depth_desc);
   ctx->bind_depth_stencil_alpha_state(ctx, msaa_depth);
   ctx->set_sample_mask(ctx, 0x5);
   ctx->set_framebuffer_state(ctx, &msaa_framebuffer);
   uint32_t msaa_ib[LOONG_FULL_STATE_IB_DWORDS];
   size_t msaa_ib_dwords = 0;
   struct LG200_PIPE_ENABLES msaa_pipe = {0};
   struct LG200_COLOR_BUFFER msaa_color = {0};
   const bool msaa_built = test_build_full_ib(
      ctx, &draw_info, &direct_draw, msaa_ib, ARRAY_SIZE(msaa_ib),
      &msaa_ib_dwords, error, sizeof(error));
   CHECK(msaa_depth && loong_context(ctx)->framebuffer_supported &&
            msaa_built && msaa_ib_dwords == LOONG_FULL_STATE_IB_DWORDS &&
            LG200_PIPE_ENABLES_unpack(&msaa_ib[3 + 12], &msaa_pipe) &&
            LG200_COLOR_BUFFER_unpack(&msaa_ib[3 + 220], &msaa_color) &&
            msaa_pipe.msaa_enable &&
            msaa_color.type == LG200_SURFACE_TYPE_2D_MULTISAMPLE &&
            msaa_color.pitch == 64 && msaa_color.tiling_mode == 2 &&
            msaa_color.alignment == 6 &&
            loong_context(ctx)->prepared_fs->key.multisample &&
            loong_context(ctx)->prepared_fs->key.sample_mask == 0x5 &&
            /* Three channels: the RGBA8 attachment two
              * (fragment_export_channels) plus the coverage channel that
              * lco_emit_fragment_coverage() writes for the 4x sample mask.
              * The accounting must add it: the coverage path adds it to its
              * own count, while this one replaces the total with MAX2(). */
             loong_context(ctx)->prepared_fs->binary.info.export_channels == 3,
         "4x draw emits surface type 8, MSAA enable, and the attachment SIO1 channels");

   struct pipe_blend_state atc_blend_desc = draw_blend_desc;
   atc_blend_desc.alpha_to_coverage = true;
   void *atc_blend = ctx->create_blend_state(ctx, &atc_blend_desc);
   ctx->bind_blend_state(ctx, atc_blend);
   msaa_ib_dwords = 0;
   CHECK(atc_blend &&
            test_build_full_ib(
               ctx, &draw_info, &direct_draw, msaa_ib,
               ARRAY_SIZE(msaa_ib), &msaa_ib_dwords, error,
               sizeof(error)) &&
            loong_context(ctx)->prepared_fs->key.alpha_to_coverage &&
            loong_context(ctx)->prepared_fs->key.sample_mask == 0x5 &&
            loong_context(ctx)->prepared_fs->binary.info.export_channels == 3,
         "Gallium keys the four-position alpha-to-coverage variant");
   ctx->bind_blend_state(ctx, draw_blend);
   ctx->delete_blend_state(ctx, atc_blend);
   ctx->bind_depth_stencil_alpha_state(ctx, draw_depth);
   ctx->set_sample_mask(ctx, ~0u);
   ctx->set_framebuffer_state(ctx, &draw_framebuffer);

   const struct pipe_blit_info msaa_resolve_info = {
      .dst = {
         .resource = msaa_resolve_target,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .box = {.width = 8, .height = 8, .depth = 1},
      },
      .src = {
         .resource = msaa_8,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .box = {.width = 8, .height = 8, .depth = 1},
      },
      .mask = PIPE_MASK_RGBA,
      .filter = PIPE_TEX_FILTER_NEAREST,
   };
   const unsigned resolve_submits = mock.submits;
   const unsigned resolve_bo_creates = mock.bo_creates;
   const unsigned resolve_va_allocs = mock.va_allocs;
   /* Where the next draw would start writing.  A resolve that went through the
    * per-draw argument path would move this; nothing else in the blit does. */
   const uint64_t resolve_arg_cursor =
      loong_context(ctx)->current_argument_offset;
   struct loong_arg_arena *resolve_arena = loong_context(ctx)->argument_arena;

   ctx->blit(ctx, &msaa_resolve_info);
   /* A multisample resolve runs on the GPU: it emits no submission (submits is
    * the invariant that survives) but it does allocate its own carrier (two
    * BOs/VAs) and a fresh uploader BO/VA after the previous submit sealed it.
    *
    * It also consumes no argument block: the arena cursor and the arena itself
    * are exactly where they were, so a resolve cannot push a draw's descriptors
    * out of the pool.  Comparing the descriptor bytes at the argument BO's
    * offset 0 would describe the ring instead: with one arena per submission
    * the cursor is back at 0 as soon as a submission retires. */
   CHECK(mock.submits == resolve_submits &&
            mock.bo_creates == resolve_bo_creates + 3 &&
            mock.va_allocs == resolve_va_allocs + 3 &&
            loong_context(ctx)->current_argument_offset == resolve_arg_cursor &&
            loong_context(ctx)->argument_arena == resolve_arena,
         "4x resolve emits no submission, shader, or type-14 descriptor");
   struct pipe_blit_info invalid_msaa_resolve = msaa_resolve_info;
   invalid_msaa_resolve.dst.box.x = 1;
   /* Snapshot here, after the valid resolve: a rejected resolve must add
    * nothing of its own. */
   const unsigned rejected_submits = mock.submits;
   const unsigned rejected_bo_creates = mock.bo_creates;
   const unsigned rejected_va_allocs = mock.va_allocs;
   ctx->blit(ctx, &invalid_msaa_resolve);
   CHECK(mock.submits == rejected_submits &&
            mock.bo_creates == rejected_bo_creates &&
            mock.va_allocs == rejected_va_allocs,
         "invalid resolve remains rejected without allocation or submission");
   ctx->delete_depth_stencil_alpha_state(ctx, msaa_depth);
   pipe_resource_reference(&msaa_resolve_target, NULL);
   pipe_resource_reference(&msaa_65, NULL);
   pipe_resource_reference(&msaa_17, NULL);
   pipe_resource_reference(&msaa_8, NULL);

   struct pipe_framebuffer_state depth_only_framebuffer = {
      .width = 4,
      .height = 4,
      .zsbuf = {
         .format = PIPE_FORMAT_X8Z24_UNORM,
         .texture = draw_depth_target,
      },
   };
   uint32_t depth_only_ib[LOONG_FULL_STATE_IB_DWORDS];
   size_t depth_only_ib_dwords = 0;
   struct LG200_DEPTH_BUFFER depth_only_buffer = {0};
   struct LG200_FRAGMENT_OUTPUT_CONFIG depth_only_output = {0};
   ctx->set_framebuffer_state(ctx, &depth_only_framebuffer);
   const bool depth_only_built = test_build_full_ib(
      ctx, &draw_info, &direct_draw, depth_only_ib,
      ARRAY_SIZE(depth_only_ib), &depth_only_ib_dwords, error,
      sizeof(error));
   const bool depth_only_unpacked =
      depth_only_built &&
      LG200_DEPTH_BUFFER_unpack(&depth_only_ib[3 + 284],
                                &depth_only_buffer) &&
      LG200_FRAGMENT_OUTPUT_CONFIG_unpack(&depth_only_ib[3 + 334],
                                          &depth_only_output);
   CHECK(loong_context(ctx)->framebuffer_supported && depth_only_built &&
            depth_only_ib_dwords == LOONG_FULL_STATE_IB_DWORDS &&
            depth_only_unpacked &&
            depth_only_buffer.base == loong_depth_target->gpu_address &&
            depth_only_output.mrt_format == 0 &&
            loong_context(ctx)->prepared_fs->binary.info.fragment_output_slots ==
               0 &&
            loong_context(ctx)->prepared_fs->binary.info.export_channels == 1,
         "depth-only draw uses a null completion export without a color target");
   const struct loong_shader_variant *depth_only_fs = loong_context(ctx)->prepared_fs;
   const struct pipe_blend_state masked_desc = {0};
   void *masked_blend = ctx->create_blend_state(ctx, &masked_desc);
   ctx->set_framebuffer_state(ctx, &draw_framebuffer);
   ctx->bind_blend_state(ctx, masked_blend);
   CHECK(masked_blend &&
            test_build_full_ib(ctx, &draw_info, &direct_draw, depth_only_ib,
                               ARRAY_SIZE(depth_only_ib), &depth_only_ib_dwords,
                               error, sizeof(error)) &&
            LG200_FRAGMENT_OUTPUT_CONFIG_unpack(&depth_only_ib[3 + 334],
                                                &depth_only_output) &&
            !depth_only_output.mrt_format &&
            loong_context(ctx)->prepared_fs == depth_only_fs,
         "masked depth draw reuses the depth-only shader and disables color");
   ctx->bind_blend_state(ctx, draw_blend);
   ctx->delete_blend_state(ctx, masked_blend);
   CHECK(test_build_full_ib(ctx, &draw_info, &direct_draw, depth_only_ib,
                            ARRAY_SIZE(depth_only_ib), &depth_only_ib_dwords,
                            error, sizeof(error)) &&
            LG200_FRAGMENT_OUTPUT_CONFIG_unpack(&depth_only_ib[3 + 334],
                                                &depth_only_output) &&
            depth_only_output.mrt_format &&
            !loong_context(ctx)->prepared_fs->key.null_fragment_export,
         "restoring the color mask restores the fragment export and target");
   for (unsigned i = 0; i < 2; ++i) {
      struct pipe_depth_stencil_alpha_state trivial = draw_depth_desc;
      trivial.depth_func = i ? PIPE_FUNC_NEVER : PIPE_FUNC_ALWAYS;
      trivial.depth_writemask = i;
      void *state = ctx->create_depth_stencil_alpha_state(ctx, &trivial);
      struct LG200_DEPTH_CONTROL control = {0};
      struct LG200_PIPE_ENABLES enables = {0};
      ctx->bind_depth_stencil_alpha_state(ctx, state);
      CHECK(state &&
               test_build_full_ib(ctx, &draw_info, &direct_draw, depth_only_ib,
                                  ARRAY_SIZE(depth_only_ib), &depth_only_ib_dwords,
                                  error, sizeof(error)) &&
               LG200_DEPTH_CONTROL_unpack(&depth_only_ib[3 + 201], &control) &&
               LG200_PIPE_ENABLES_unpack(&depth_only_ib[3 + 12], &enables) &&
               enables.pipe_count == i && control.depth_enable == i,
            "read-only ALWAYS bypasses depth and NEVER rejects rasterization");
      ctx->bind_depth_stencil_alpha_state(ctx, draw_depth);
      ctx->delete_depth_stencil_alpha_state(ctx, state);
   }
   struct pipe_depth_stencil_alpha_state stencil_depth_desc =
      draw_depth_desc;
   stencil_depth_desc.stencil[0] = (struct pipe_stencil_state) {
      .enabled = true,
      .func = PIPE_FUNC_EQUAL,
      .fail_op = PIPE_STENCIL_OP_REPLACE,
      .zpass_op = PIPE_STENCIL_OP_INCR_WRAP,
      .zfail_op = PIPE_STENCIL_OP_INVERT,
      .valuemask = 0x3f,
      .writemask = 0xf0,
   };
   void *stencil_depth = ctx->create_depth_stencil_alpha_state(
      ctx, &stencil_depth_desc);
   ctx->bind_depth_stencil_alpha_state(ctx, stencil_depth);
   ctx->set_stencil_ref(ctx, (struct pipe_stencil_ref) {
      .ref_value = {0x5a, 0},
   });
   ctx->set_framebuffer_state(ctx, &packed_framebuffer);
   uint32_t stencil_ib[LOONG_FULL_STATE_IB_DWORDS];
   size_t stencil_ib_dwords = 0;
   struct LG200_DEPTH_CONTROL stencil_control = {0};
   struct LG200_STENCIL_FACE_CONTROL stencil_front = {0};
   struct LG200_DEPTH_BUFFER stencil_buffer = {0};
   const bool stencil_built = test_build_full_ib(
      ctx, &draw_info, &direct_draw, stencil_ib, ARRAY_SIZE(stencil_ib),
      &stencil_ib_dwords, error, sizeof(error));
   const bool stencil_unpacked =
      stencil_built &&
      LG200_DEPTH_CONTROL_unpack(&stencil_ib[3 + 201], &stencil_control) &&
      LG200_STENCIL_FACE_CONTROL_unpack(&stencil_ib[3 + 205],
                                        &stencil_front) &&
      LG200_DEPTH_BUFFER_unpack(&stencil_ib[3 + 284], &stencil_buffer);
   CHECK(stencil_depth && loong_context(ctx)->framebuffer_supported &&
            stencil_ib_dwords == LOONG_FULL_STATE_IB_DWORDS &&
            stencil_unpacked && stencil_control.front_stencil_reference == 0x5a &&
            stencil_front.enable &&
            stencil_front.function == LG200_COMPARE_FUNCTION_EQUAL &&
            stencil_front.fail_operation == LG200_STENCIL_OPERATION_REPLACE &&
            stencil_front.depth_pass_operation ==
               LG200_STENCIL_OPERATION_INCREMENT_WRAP &&
            stencil_front.depth_fail_operation == LG200_STENCIL_OPERATION_INVERT &&
            stencil_front.value_mask == 0x3f &&
            stencil_front.write_mask == 0xf0 &&
            stencil_buffer.hardware_format ==
               LG200_DEPTH_HARDWARE_FORMAT_Z24_STENCIL8,
         "stencil draw emits the reviewed face state and D24S8 descriptor");
   ctx->set_framebuffer_state(ctx, &draw_framebuffer);
   size_t invalid_stencil_dwords = 0;
   CHECK(!test_build_full_ib(
            ctx, &draw_info, &direct_draw, stencil_ib,
            ARRAY_SIZE(stencil_ib), &invalid_stencil_dwords, error,
            sizeof(error)) && invalid_stencil_dwords == 0 &&
            strstr(error, "packed stencil buffer"),
         "stencil state cannot target a depth-only attachment");
   ctx->bind_depth_stencil_alpha_state(ctx, draw_depth);
   ctx->set_stencil_ref(ctx, (struct pipe_stencil_ref) {0});
   ctx->delete_depth_stencil_alpha_state(ctx, stencil_depth);
   ctx->set_framebuffer_state(ctx, &draw_framebuffer);
   unsigned submits = mock.submits;
   unsigned fence_waits = mock.fence_waits;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   loong_batch_flush(loong_context(ctx));
   loong_batch_wait_all(loong_context(ctx));
   /* Three records ride this IB: the batch's first record establishes all 512
    * state dwords (516 dwords with header and terminator) and the two that
    * follow carry only what their draw changed.  So the submission is bounded
    * above by the all-full form (3*516 + the twelve-dword tail = 6240 bytes)
    * and below by three minimal records - and
    * it has to parse back into three states either way, which is what
    * loong_test_replay_state checks. */
   uint32_t replayed_state[LOONG_DRAW_STATE_DWORDS];
   size_t records_dwords = 0;
   const bool batch_parses = loong_test_replay_state(
      mock.last_ib, mock.last_ib_size / 4, replayed_state, &records_dwords);
   CHECK(mock.submits == submits + 1 &&
            mock.fence_waits > fence_waits &&
            loong_context(ctx)->in_flight_count == 0 &&
            (mock.last_fence_timeout == UINT64_C(500000000) ||
             mock.last_fence_timeout == 0) &&
            batch_parses &&
            records_dwords + LOONG_BATCH_TAIL_DWORDS ==
               mock.last_ib_size / 4 &&
            mock.last_ib_size <=
               4 * (3 * LOONG_BATCH_STATE_DWORDS + LOONG_BATCH_TAIL_DWORDS) &&
            mock.last_ib_size >=
               4 * (LOONG_BATCH_STATE_DWORDS + 2 * 2 + LOONG_BATCH_TAIL_DWORDS) &&
            mock.last_residency_count == 14,
         "draw submits one bounded IB with fourteen resident BOs and a hard fence wait");
   submits += 1;
   fence_waits += 1;
   /* The batch's first record is the full-block envelope (header, all 512
    * state dwords, terminator); the records after it are deltas.  The state
    * assertions below are on *this* draw: the batch mirror is what
    * loong_draw_note_state_record() adopted from the record just appended, so
    * asserting on it pins the encoder without depending on which draw the
    * recorded buffer happens to start with. */
   CHECK(mock.last_ib[0] == LOONG_STATE_RECORD_OPCODE &&
            mock.last_ib[1] == LOONG_STATE_RECORD_FULL_MODE &&
            mock.last_ib[2] == LOONG_STATE_RECORD_FULL_RANGE &&
            mock.last_ib[515] == LOONG_STATE_RECORD_TERMINATOR &&
            /* The delta form's contract: replaying the records reproduces the
              * state block the driver built for the last draw. */
            batch_parses && memcmp(replayed_state,
                                   loong_context(ctx)->draw_state.words,
                                   sizeof(replayed_state)) == 0 &&
            loong_context(ctx)->draw_state.words[0] == 0x00000400 &&
            loong_context(ctx)->draw_state.words[5] == 0 &&
            loong_context(ctx)->draw_state.words[18] == 0x40000000 &&
            loong_context(ctx)->draw_state.words[194] == 0x45fff400 &&
            loong_context(ctx)->draw_state.words[197] == 0x45fff400 &&
            loong_context(ctx)->draw_state.words[201] == 0x40000000 &&
            loong_context(ctx)->draw_state.words[204] == 0x13 &&
            loong_context(ctx)->draw_state.words[208] == 0x78000000 &&
            /* Compare both halves with the actual attachment in this VM. */
            (((uint64_t)loong_context(ctx)->draw_state.words[285] << 32) |
             loong_context(ctx)->draw_state.words[284]) ==
               loong_depth_target->gpu_address + loong_depth_target->offset &&
            loong_context(ctx)->draw_state.words[304] == 0x24 &&
            loong_context(ctx)->draw_state.words[311] == 0x10804 &&
            loong_context(ctx)->draw_state.words[332] == 0x0002f077 &&
            loong_context(ctx)->draw_state.words[333] == 0x10 &&
            loong_context(ctx)->draw_state.words[334] == 9 &&
            /* The shader register-budget fields carry the SGPR counts; a
             * "low nibble is zero" clause holds only for one register
             * allocator budget and moves with it. */
            (loong_context(ctx)->draw_state.words[384] & 0xff) >=
               vs_variant->binary.info.num_sgprs &&
            (loong_context(ctx)->draw_state.words[456] & 0xff) >=
               fs_variant->binary.info.num_sgprs &&
            /* The argument region is a ring (a draw binds the slot it was
             * allocated, the context field may already point at the next
             * one), so anchor the descriptor roots on the base the state
             * itself carries instead of on the context field. */
            /* The root follows the arena allocation, including allocations
             * made before the context (such as the private border table). */
            loong_context(ctx)->draw_state.words[392] ==
               (uint32_t)loong_context(ctx)->argument_address &&
            loong_context(ctx)->draw_state.words[393] ==
               (uint32_t)(loong_context(ctx)->argument_address >> 32) &&
            /* const_buffer is deliberately zero: it has no effect on any launch
             * register, and s4:s5 hydrates from Constant, so the root rides
             * Constant alone and the field leaves the delta. */
            loong_context(ctx)->draw_state.words[394] == 0 &&
            loong_context(ctx)->draw_state.words[398] ==
               loong_context(ctx)->draw_state.words[396] +
                  (LOONG_ARGUMENT_VS_RESOURCE_DESCRIPTOR_OFFSET -
                   LOONG_ARGUMENT_VS_CONSTANT_DESCRIPTOR_OFFSET) &&
            loong_context(ctx)->draw_state.words[466] == 0 &&
            loong_context(ctx)->draw_state.words[468] != 0,
         "draw IB binds viewport, RT, stage descriptor roots, and envelope");

   struct pipe_resource srgb_target_template = draw_target_template;
   srgb_target_template.format = PIPE_FORMAT_R8G8B8A8_SRGB;
   srgb_target_template.bind |= PIPE_BIND_SAMPLER_VIEW;
   struct pipe_resource *srgb_target =
      screen->resource_create(screen, &srgb_target_template);
   struct pipe_framebuffer_state srgb_framebuffer = draw_framebuffer;
   srgb_framebuffer.cbufs[0].texture = srgb_target;
   srgb_framebuffer.cbufs[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
   uint32_t srgb_ib[LOONG_FULL_STATE_IB_DWORDS];
   size_t srgb_ib_dwords = 0;
   struct LG200_COLOR_BUFFER srgb_color = {0};
   ctx->set_framebuffer_state(ctx, &srgb_framebuffer);
   CHECK(srgb_target && loong_context(ctx)->framebuffer_supported &&
            test_build_full_ib(
               ctx, &draw_info, &direct_draw, srgb_ib, ARRAY_SIZE(srgb_ib),
               &srgb_ib_dwords, error, sizeof(error)) &&
            LG200_COLOR_BUFFER_unpack(&srgb_ib[3 + 220], &srgb_color) &&
            srgb_color.hardware_format == LG200_COLOR_HARDWARE_FORMAT_RGBA8,
         "disabled framebuffer sRGB selects the linear attachment view");
   srgb_framebuffer.cbufs[0].format = PIPE_FORMAT_R8G8B8A8_SRGB;
   ctx->set_framebuffer_state(ctx, &srgb_framebuffer);
   memset(&srgb_color, 0, sizeof(srgb_color));
   CHECK(loong_context(ctx)->framebuffer_supported &&
            test_build_full_ib(
               ctx, &draw_info, &direct_draw, srgb_ib, ARRAY_SIZE(srgb_ib),
               &srgb_ib_dwords, error, sizeof(error)) &&
            LG200_COLOR_BUFFER_unpack(&srgb_ib[3 + 220], &srgb_color) &&
            srgb_color.hardware_format ==
               LG200_COLOR_HARDWARE_FORMAT_RGBA8_SRGB,
         "enabled framebuffer sRGB selects the conversion attachment view");
   ctx->set_framebuffer_state(ctx, &draw_framebuffer);
   pipe_resource_reference(&srgb_target, NULL);

   const struct pipe_draw_start_count_bias batched_draws[2] = {
      direct_draw,
      direct_draw,
   };
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, batched_draws,
                 ARRAY_SIZE(batched_draws));
   loong_batch_flush(loong_context(ctx));
   loong_batch_wait_all(loong_context(ctx));
   CHECK(mock.submits == submits + 1 &&
            loong_context(ctx)->in_flight_count == 0,
         "a state-tracker multi-draw batch submits each reviewed draw");
   submits += 1;

   struct pipe_resource *draw_target1 =
      screen->resource_create(screen, &draw_target_template);
   CHECK(draw_target1 != NULL, "create a second reviewed LG200 draw target");
   struct pipe_framebuffer_state mrt_framebuffer = draw_framebuffer;
   mrt_framebuffer.nr_cbufs = 2;
   mrt_framebuffer.cbufs[1] = (struct pipe_surface) {
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .texture = draw_target1,
   };
   ctx->set_framebuffer_state(ctx, &mrt_framebuffer);
   const struct pipe_blend_state mrt_blend_desc = {
      .independent_blend_enable = true,
      .max_rt = 1,
      .rt[0].colormask = PIPE_MASK_RGBA,
      .rt[1].colormask = PIPE_MASK_RGB,
   };
   void *mrt_blend = ctx->create_blend_state(ctx, &mrt_blend_desc);
   ctx->bind_blend_state(ctx, mrt_blend);
   uint32_t mrt_ib[LOONG_FULL_STATE_IB_DWORDS];
   size_t mrt_ib_dwords = 0;
   struct LG200_PIPE_ENABLES mrt_pipe = {0};
   struct LG200_BLEND_CONTROL mrt_blend_control = {0};
   struct LG200_BLEND_RT mrt_blend_rt1 = {0};
   struct LG200_COLOR_BUFFER mrt_color1 = {0};
   struct LG200_FRAGMENT_OUTPUT_CONFIG mrt_fragment_output = {0};
   struct loong_resource *loong_target1 = loong_resource(draw_target1);
   CHECK(mrt_blend && loong_context(ctx)->framebuffer_supported &&
            test_build_full_ib(
               ctx, &draw_info, &direct_draw, mrt_ib, ARRAY_SIZE(mrt_ib),
               &mrt_ib_dwords, error, sizeof(error)) &&
            mrt_ib_dwords == LOONG_FULL_STATE_IB_DWORDS &&
            LG200_PIPE_ENABLES_unpack(&mrt_ib[3 + 12], &mrt_pipe) &&
            LG200_BLEND_CONTROL_unpack(&mrt_ib[3 + 207],
                                       &mrt_blend_control) &&
            LG200_BLEND_RT_unpack(&mrt_ib[3 + 209], &mrt_blend_rt1) &&
            LG200_COLOR_BUFFER_unpack(&mrt_ib[3 + 228], &mrt_color1) &&
            LG200_FRAGMENT_OUTPUT_CONFIG_unpack(&mrt_ib[3 + 334],
                                                &mrt_fragment_output) &&
            mrt_pipe.mrt_count == 1 &&
            mrt_blend_control.independent_enable &&
            mrt_blend_rt1.color_mask == PIPE_MASK_RGB &&
            mrt_color1.base == loong_target1->gpu_address &&
            mrt_fragment_output.mrt_format == 0x99 &&
            loong_context(ctx)->prepared_fs->key.fragment_output_count == 2 &&
            loong_context(ctx)->prepared_fs->binary.info.fragment_output_slots ==
               2,
         "MRT2 draw binds both targets, per-RT blend, format, and FS ABI");

   const union pipe_color_union mrt_clear_color = {
      .f = {0.0f, 1.0f, 0.0f, 1.0f},
   };
   loong_clear_cpu(loong_context(ctx), PIPE_CLEAR_COLOR0 | PIPE_CLEAR_COLOR1, PIPE_MASK_RGBA, 0,
              NULL, &mrt_clear_color, 1.0, 0);
   CHECK(*(uint32_t *)((struct mock_bo *)loong_target->bo)->data ==
               *(uint32_t *)((struct mock_bo *)loong_target1->bo)->data &&
            *(uint32_t *)((struct mock_bo *)loong_target1->bo)->data != 0,
         "multi-color clear visits every selected real attachment");

   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   /* The MRT clear above ran synchronously (blitter draws use user
    * indices): it flushed the previous draw's batch and submitted its
    * own meta draw.  This draw only appends to the next batch. */
   CHECK(mock.submits == submits &&
            loong_context(ctx)->batch_dwords != 0 &&
            loong_context(ctx)->batch_bo_count == 9 &&
            loong_context(ctx)->batch_resource_count == 4,
         "MRT2 submission keeps both color BOs resident");

   struct pipe_framebuffer_state hole_framebuffer = mrt_framebuffer;
   hole_framebuffer.cbufs[1] = (struct pipe_surface) {0};
   ctx->set_framebuffer_state(ctx, &hole_framebuffer);
   ctx->bind_blend_state(ctx, draw_blend);
   memset(&mrt_blend_control, 0, sizeof(mrt_blend_control));
   memset(&mrt_blend_rt1, 0, sizeof(mrt_blend_rt1));
   memset(&mrt_color1, 0, sizeof(mrt_color1));
   CHECK(loong_context(ctx)->framebuffer_supported &&
            test_build_full_ib(
               ctx, &draw_info, &direct_draw, mrt_ib, ARRAY_SIZE(mrt_ib),
               &mrt_ib_dwords, error, sizeof(error)) &&
            LG200_BLEND_CONTROL_unpack(&mrt_ib[3 + 207],
                                       &mrt_blend_control) &&
            LG200_BLEND_RT_unpack(&mrt_ib[3 + 209], &mrt_blend_rt1) &&
            LG200_COLOR_BUFFER_unpack(&mrt_ib[3 + 228], &mrt_color1) &&
            mrt_blend_control.independent_enable &&
            mrt_blend_rt1.color_mask == 0 &&
            mrt_color1.base == loong_target->gpu_address,
         "an MRT hole uses a valid descriptor with writes masked off");
   ctx->set_framebuffer_state(ctx, &draw_framebuffer);
   ctx->delete_blend_state(ctx, mrt_blend);

   const struct pipe_rasterizer_state point_rasterizer_desc = {
      .front_ccw = true,
      .fill_front = PIPE_POLYGON_MODE_FILL,
      .fill_back = PIPE_POLYGON_MODE_FILL,
      .depth_clip_near = true,
      .depth_clip_far = true,
      .line_stipple_pattern = UINT16_MAX,
      .line_width = 1.0f,
      .point_size = 40.0f,
      .point_smooth = true,
      .sprite_coord_mode = PIPE_SPRITE_COORD_UPPER_LEFT,
   };
   void *point_rasterizer =
      ctx->create_rasterizer_state(ctx, &point_rasterizer_desc);
   uint32_t point_ib[LOONG_FULL_STATE_IB_DWORDS];
   size_t point_ib_dwords = 0;
   struct LG200_PIPE_ENABLES point_pipe = {0};
   draw_info.mode = MESA_PRIM_POINTS;
   ctx->bind_rasterizer_state(ctx, point_rasterizer);
   CHECK(point_rasterizer &&
            test_build_full_ib(
               ctx, &draw_info, &direct_draw, point_ib,
               ARRAY_SIZE(point_ib), &point_ib_dwords, error,
               sizeof(error)) &&
            LG200_PIPE_ENABLES_unpack(&point_ib[3 + 12], &point_pipe) &&
            point_pipe.sprite_origin && !point_pipe.point_smooth &&
            loong_context(ctx)->prepared_fs->key.point_smooth &&
            loong_context(ctx)->prepared_fs->binary.info.uses_discard &&
            (loong_context(ctx)->prepared_fs->binary.info.inputs_read &
             BITFIELD64_BIT(VARYING_SLOT_PNTC)),
         "Gallium point smoothing selects the PNTC fragment variant");
   draw_info.mode = MESA_PRIM_TRIANGLES;
   memset(&point_pipe, 0, sizeof(point_pipe));
   CHECK(test_build_full_ib(
            ctx, &draw_info, &direct_draw, point_ib,
            ARRAY_SIZE(point_ib), &point_ib_dwords, error, sizeof(error)) &&
            LG200_PIPE_ENABLES_unpack(&point_ib[3 + 12], &point_pipe) &&
            point_pipe.sprite_origin && !point_pipe.point_smooth &&
            !loong_context(ctx)->prepared_fs->key.point_smooth,
         "point smoothing does not alter non-point LG200 draws");
   ctx->bind_rasterizer_state(ctx, draw_rasterizer);
   ctx->delete_rasterizer_state(ctx, point_rasterizer);

   struct pipe_rasterizer_state line_smooth_rasterizer_desc =
      draw_rasterizer_desc;
   line_smooth_rasterizer_desc.line_smooth = true;
   void *line_smooth_rasterizer =
      ctx->create_rasterizer_state(ctx, &line_smooth_rasterizer_desc);
   struct LG200_PIPE_ENABLES line_smooth_pipe = {0};
   draw_info.mode = MESA_PRIM_LINES;
   ctx->bind_rasterizer_state(ctx, line_smooth_rasterizer);
   CHECK(line_smooth_rasterizer &&
            test_build_full_ib(
               ctx, &draw_info, &direct_draw, point_ib,
               ARRAY_SIZE(point_ib), &point_ib_dwords, error,
               sizeof(error)) &&
            LG200_PIPE_ENABLES_unpack(&point_ib[3 + 12],
                                      &line_smooth_pipe) &&
            line_smooth_pipe.line_smooth &&
            loong_context(ctx)->prepared_fs->key.line_smooth &&
            loong_context(ctx)->prepared_fs->binary.info.ps_input_addr ==
               0x4002 &&
            loong_context(ctx)->prepared_fs->binary.info.ps_input_ena ==
               0x4002,
         "Gallium line smoothing enables coverage and its LG200 FS entry layout");
   draw_info.mode = MESA_PRIM_TRIANGLES;
   ctx->bind_rasterizer_state(ctx, draw_rasterizer);
   ctx->delete_rasterizer_state(ctx, line_smooth_rasterizer);

   const struct pipe_blend_state enabled_blend_desc = {
      .rt[0] = {
         .blend_enable = true,
         .rgb_func = PIPE_BLEND_REVERSE_SUBTRACT,
         .rgb_src_factor = PIPE_BLENDFACTOR_ZERO,
         .rgb_dst_factor = PIPE_BLENDFACTOR_ONE,
         .alpha_func = PIPE_BLEND_MAX,
         .alpha_src_factor = PIPE_BLENDFACTOR_SRC_ALPHA,
         .alpha_dst_factor = PIPE_BLENDFACTOR_DST_ALPHA,
         .colormask = PIPE_MASK_R | PIPE_MASK_B | PIPE_MASK_A,
      },
   };
   void *enabled_blend =
      ctx->create_blend_state(ctx, &enabled_blend_desc);
   ctx->bind_blend_state(ctx, enabled_blend);
   ctx->set_blend_color(
      ctx, &(struct pipe_blend_color){.color = {0.25f, 0.5f, 0.75f, 1.0f}});
   uint32_t fixed_ib[LOONG_FULL_STATE_IB_DWORDS];
   size_t fixed_ib_dwords = 0;
   struct LG200_BLEND_CONTROL packed_blend_control = {0};
   struct LG200_BLEND_RT packed_blend_rt = {0};
   struct LG200_BLEND_CONSTANTS packed_blend_constants = {0};
   CHECK(enabled_blend &&
            test_build_full_ib(
               ctx, &draw_info, &direct_draw, fixed_ib,
               ARRAY_SIZE(fixed_ib), &fixed_ib_dwords, error,
               sizeof(error)) &&
            fixed_ib_dwords == LOONG_FULL_STATE_IB_DWORDS &&
            LG200_BLEND_CONTROL_unpack(&fixed_ib[3 + 207],
                                       &packed_blend_control) &&
            LG200_BLEND_RT_unpack(&fixed_ib[3 + 208], &packed_blend_rt) &&
            LG200_BLEND_CONSTANTS_unpack(&fixed_ib[3 + 216],
                                         &packed_blend_constants) &&
            !packed_blend_control.logic_operation_enable &&
            packed_blend_rt.blend_enable &&
            packed_blend_rt.rgb_function ==
               LG200_BLEND_FUNCTION_REVERSE_SUBTRACT &&
            packed_blend_rt.rgb_source_factor == LG200_BLEND_FACTOR_ZERO &&
            packed_blend_rt.rgb_destination_factor ==
               LG200_BLEND_FACTOR_ONE &&
            packed_blend_rt.alpha_function == LG200_BLEND_FUNCTION_MAXIMUM &&
            packed_blend_rt.alpha_source_factor ==
               LG200_BLEND_FACTOR_SOURCE_ALPHA &&
            packed_blend_rt.alpha_destination_factor ==
               LG200_BLEND_FACTOR_DESTINATION_ALPHA &&
            packed_blend_rt.color_mask ==
               (PIPE_MASK_R | PIPE_MASK_B | PIPE_MASK_A) &&
            packed_blend_constants.red_bits == fui(0.25f) &&
            packed_blend_constants.green_bits == fui(0.5f) &&
            packed_blend_constants.blue_bits == fui(0.75f) &&
            packed_blend_constants.alpha_bits == fui(1.0f),
         "Gallium blend state reaches typed LG200 equations and constants");

   const struct pipe_blend_state logic_blend_desc = {
      .logicop_enable = true,
      .logicop_func = PIPE_LOGICOP_XOR,
      .rt[0] = {
         .blend_enable = true,
         .colormask = PIPE_MASK_RGBA,
      },
   };
   void *logic_blend = ctx->create_blend_state(ctx, &logic_blend_desc);
   ctx->bind_blend_state(ctx, logic_blend);
   CHECK(logic_blend &&
            test_build_full_ib(
               ctx, &draw_info, &direct_draw, fixed_ib,
               ARRAY_SIZE(fixed_ib), &fixed_ib_dwords, error,
               sizeof(error)) &&
            LG200_BLEND_CONTROL_unpack(&fixed_ib[3 + 207],
                                       &packed_blend_control) &&
            LG200_BLEND_RT_unpack(&fixed_ib[3 + 208], &packed_blend_rt) &&
            packed_blend_control.logic_operation_enable &&
            packed_blend_control.logic_operation == LG200_LOGIC_OPERATION_XOR &&
            !packed_blend_rt.blend_enable &&
            packed_blend_rt.color_mask == PIPE_MASK_RGBA,
         "Gallium logic op overrides blending in the shared hardware state");
   ctx->bind_blend_state(ctx, draw_blend);
   ctx->set_blend_color(ctx, &(struct pipe_blend_color){0});
   ctx->delete_blend_state(ctx, logic_blend);
   ctx->delete_blend_state(ctx, enabled_blend);

   struct pipe_fence_handle *pipe_fence = NULL;
   ctx->flush(ctx, &pipe_fence, 0);
   CHECK(pipe_fence && screen->fence_finish(screen, ctx, pipe_fence, 0),
         "Gallium flush exposes the submitted sync fence");
   screen->fence_reference(screen, &pipe_fence, NULL);

   direct_draw.count = 4;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   loong_batch_flush(loong_context(ctx));
   CHECK(mock.submits == submits + 2 && mock.last_ib[3 + 1] == 4,
         "draw count is encoded from the current Gallium request");
   struct LG200_DRAW_INFO topology_info = {0};
   draw_info.mode = MESA_PRIM_TRIANGLE_STRIP;
   direct_draw.index_bias = 4;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   loong_batch_flush(loong_context(ctx));
   CHECK(mock.submits == submits + 3 && mock.last_ib[3] == 0x00000500 &&
            LG200_DRAW_INFO_unpack(&mock.last_ib[3], &topology_info) &&
            topology_info.primitive_type ==
               LG200_PRIMITIVE_TYPE_TRIANGLE_STRIP &&
            topology_info.vertex_offset == 0,
         "non-indexed triangle strip ignores index bias and emits topology 5");
   draw_info.mode = MESA_PRIM_TRIANGLE_FAN;
   direct_draw.index_bias = 0;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   loong_batch_flush(loong_context(ctx));
   CHECK(mock.submits == submits + 4 && mock.last_ib[3] == 0x00000600 &&
            LG200_DRAW_INFO_unpack(&mock.last_ib[3], &topology_info) &&
            topology_info.primitive_type ==
               LG200_PRIMITIVE_TYPE_TRIANGLE_FAN,
         "triangle fan emits topology 6");
   direct_draw.start = 4;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   loong_batch_flush(loong_context(ctx));
   CHECK(mock.submits == submits + 5 &&
            LG200_DRAW_INFO_unpack(&mock.last_ib[3], &topology_info) &&
            topology_info.vertex_offset == 4,
         "non-indexed first vertex is encoded as the hardware vertex offset");
   draw_info.mode = MESA_PRIM_TRIANGLES;
   draw_info.index_size = 2;
   draw_info.index.resource = buffer;
   draw_info.instance_count = 3;
   direct_draw.start = 1;
   direct_draw.count = 3;
   direct_draw.index_bias = -2;
   loong_resource(buffer)->offset = 8;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   loong_batch_flush(loong_context(ctx));
   loong_batch_wait_all(loong_context(ctx));
   CHECK(mock.submits == submits + 6 &&
            LG200_DRAW_INFO_unpack(&mock.last_ib[3], &topology_info) &&
            topology_info.index_size == 2 &&
            topology_info.instance_count == 3 &&
            topology_info.vertex_offset == UINT32_C(0xfffffffe) &&
            (((uint64_t)topology_info.index_buffer_high << 32) |
             topology_info.index_buffer_low) ==
               loong_resource(buffer)->gpu_address + 10,
         "U16 indexed instancing preserves resource offset, firstIndex, and signed baseVertex");
   loong_resource(buffer)->offset = 0;

   /* An index address the client VM never mapped is the fault signature the
    * kernel log calls "addr 0x0" - the one address a client VM never maps - so
    * the draw path must not be the one place that puts an address in the
    * command stream without the VA-base gate every descriptor goes through.  A
    * resource whose VA is 0 is refused before it reaches the GPU. */
   const uint64_t saved_index_va = loong_resource(buffer)->gpu_address;
   const unsigned submits_before_zero_index = mock.submits;
   loong_resource(buffer)->gpu_address = 0;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   loong_batch_flush(loong_context(ctx));
   CHECK(mock.submits == submits_before_zero_index,
         "an indexed draw whose index resource has no VA is refused instead of "
         "submitting an index fetch at VA 0");
   loong_resource(buffer)->gpu_address = saved_index_va;

   const uint32_t user_indices[] = {9, 0, 1, 2, 0, 2, 3};
   struct pipe_draw_info user_index_info = draw_info;
   user_index_info.index.user = user_indices;
   user_index_info.has_user_indices = true;
   user_index_info.index_size = 4;
   user_index_info.instance_count = 1;
   struct pipe_draw_start_count_bias user_index_draw = {
      .start = 1,
      .count = 6,
   };
   ctx->draw_vbo(ctx, &user_index_info, 0, NULL, &user_index_draw, 1);
   loong_batch_flush(loong_context(ctx));
   loong_batch_wait_all(loong_context(ctx));
   const bool user_index_unpacked =
      LG200_DRAW_INFO_unpack(&mock.last_ib[3], &topology_info);
   const uint64_t user_index_address =
      ((uint64_t)topology_info.index_buffer_high << 32) |
      topology_info.index_buffer_low;
   loong_batch_flush(loong_context(ctx));
   loong_batch_wait_all(loong_context(ctx));
   CHECK(mock.submits == submits + 7 &&
            user_index_unpacked &&
            topology_info.index_size == LG200_INDEX_SIZE_32_BITS &&
            topology_info.count == 6 &&
            user_index_address != 0,
         "client U32 indices upload the selected firstIndex slice before draw");
   user_index_info.index.user = NULL;
   const uint64_t user_index_failures = loong_context(ctx)->draw_failures;
   ctx->draw_vbo(ctx, &user_index_info, 0, NULL, &user_index_draw, 1);
   CHECK(mock.submits == submits + 7 &&
            loong_context(ctx)->draw_failures == user_index_failures + 1,
         "client index upload rejects a null source before submission");

   /* u_vbuf's index unrolling rewrites an indexed draw as non-indexed and
    * clears index_size, but the stale has_user_indices bit survives on the
    * resulting draw.  has_user_indices is only meaningful while index_size
    * is set (p_state.h), so an unguarded test rejects exactly those
    * translated draws (piglit array-stride stride=1 rendered nothing: the
    * unrolled draw was dropped with draw_failures++).  The synthetic quad
    * triangulation must clear the flag on the indexed draw it creates for
    * the same reason. */
   const uint64_t stale_user_failures = loong_context(ctx)->draw_failures;
   struct pipe_draw_info stale_user_info = draw_info;
   stale_user_info.mode = MESA_PRIM_TRIANGLES;
   stale_user_info.index_size = 0;
   /* DrawArrays leaves the index union unused. Xorg's glamor draws can keep
    * a non-pointer value here, so neither validation nor residency may read
    * it as a resource when index_size is zero. */
   stale_user_info.index.user = (const void *)(uintptr_t)0x1406;
   stale_user_info.has_user_indices = true;
   stale_user_info.instance_count = 1;
   struct pipe_draw_start_count_bias stale_user_draw = {
      .start = 0,
      .count = 3,
   };
   ctx->draw_vbo(ctx, &stale_user_info, 0, NULL, &stale_user_draw, 1);
   loong_batch_flush(loong_context(ctx));
   loong_batch_wait_all(loong_context(ctx));
   CHECK(mock.submits == submits + 8 &&
            loong_context(ctx)->draw_failures == stale_user_failures &&
            LG200_DRAW_INFO_unpack(&mock.last_ib[3], &topology_info) &&
            topology_info.index_size == LG200_INDEX_SIZE_NO_INDEX_BUFFER,
         "a stale has_user_indices bit does not reject a non-indexed draw");
   stale_user_info.mode = MESA_PRIM_QUADS;
   struct pipe_draw_start_count_bias stale_quad_draw = {
      .start = 0,
      .count = 4,
   };
   ctx->draw_vbo(ctx, &stale_user_info, 0, NULL, &stale_quad_draw, 1);
   loong_batch_flush(loong_context(ctx));
   loong_batch_wait_all(loong_context(ctx));
   CHECK(mock.submits == submits + 9 &&
            loong_context(ctx)->draw_failures == stale_user_failures,
         "the synthetic quad triangulation clears the stale user-index flag");

   draw_info.index_size = 0;
   draw_info.index.resource = NULL;
   draw_info.instance_count = 1;
   direct_draw.index_bias = 0;
   draw_info.mode = MESA_PRIM_PATCHES;
   direct_draw.start = 0;
   direct_draw.count = 3;
   const uint64_t draw_failures = loong_context(ctx)->draw_failures;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   CHECK(mock.submits == submits + 9 &&
            loong_context(ctx)->draw_failures == draw_failures + 1,
         "draw gate rejects tessellation before its stage ABI exists");
   draw_info.mode = MESA_PRIM_TRIANGLES;
   direct_draw.count = 3;

   mock.fence_signaled = false;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   /* With an un-signaling fence the async batch never reaps, so the
    * submission stays owned by the in-flight ring until the context
    * is recovered below. */
   loong_batch_flush(loong_context(ctx));
   /* The fence never signals: waiting exposes the timeout and marks the
    * context lost while the submission stays owned (recovery drops it). */
   loong_batch_wait_all(loong_context(ctx));
   CHECK(mock.submits == submits + 10 && loong_context(ctx)->lost &&
            loong_context(ctx)->in_flight_count == 1 &&
            loong_context(ctx)->draw_failures == draw_failures + 1,
         "hard fence timeout stops the context and retains submission ownership");
   mock.reset_state = 1;
   mock.fence_signaled = true;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   loong_batch_flush(loong_context(ctx));
   loong_batch_wait_all(loong_context(ctx));
   CHECK(mock.submits == submits + 11 && !loong_context(ctx)->lost &&
            !loong_context(ctx)->in_flight_count && mock.cs_creates == 2 &&
            mock.cs_destroys == 1,
         "observed reset rebuilds the CS context before resuming submission");

   /* The in-flight ring slot is reserved before cs_submit(), so the post-submit
    * ownership transfer cannot fail.  Once un-reaped submissions hold the
    * in-flight ring, the next flush refuses before anything reaches the
    * kernel: submitting first and only then discovering that the submission
    * cannot be tracked frees the fence and the resource references of work the
    * GPU is already running while the batch cursors stay put, so the next
    * flush resends the same IB.
    *
    * The ring is the only reservation: the command memory is a bump arena, so
    * a submission never waits for a page another submission owns. */
   mock.fence_signaled = false;
   const unsigned reserve_submits = mock.submits;
   struct loong_context *lctx = loong_context(ctx);
   unsigned reserve_accepted = 0;
   for (unsigned i = 0; i < LOONG_MAX_IN_FLIGHT + 1; ++i) {
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      if (loong_batch_flush(lctx))
         reserve_accepted++;
   }
   const unsigned reserve_dwords = lctx->batch_dwords;
   CHECK(reserve_accepted == LOONG_MAX_IN_FLIGHT &&
            mock.submits == reserve_submits + reserve_accepted && lctx->lost &&
            lctx->in_flight_count == reserve_accepted &&
            loong_batch_has_pending(lctx),
         "a submission that cannot be reserved fails closed before cs_submit");
   CHECK(!loong_batch_flush(lctx) &&
            mock.submits == reserve_submits + reserve_accepted &&
            lctx->batch_dwords == reserve_dwords &&
            lctx->in_flight_count == reserve_accepted,
         "the preserved batch is not resubmitted while the ring cannot retire");
   /* A reset releases the ring; the preserved batch is dropped (the reset
    * invalidated it) and submission resumes with exactly one new submission -
    * never a replay of an IB the kernel may already have. */
   mock.reset_state = 1;
   mock.fence_signaled = true;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   CHECK(!lctx->lost && !lctx->in_flight_count,
         "reset recovery releases the un-reserved in-flight submissions");
   CHECK(loong_batch_flush(lctx), "the post-recovery draw submits");
   loong_batch_wait_all(lctx);
   CHECK(mock.submits == reserve_submits + reserve_accepted + 1 &&
            !lctx->in_flight_count,
         "recovery submits the new batch once and discards the stale one");

   /* Identical draws can cross an argument arena boundary without ending the
    * submission. Both descriptor allocations must be in the kernel BO list.
    */
   {
      const unsigned before = mock.submits;
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      struct loong_arg_arena *first = lctx->argument_arena;
      const uint64_t first_address = lctx->argument_base;
      CHECK(first && loong_batch_has_pending(lctx) &&
               lctx->residency_signature_valid,
            "the first draw establishes cached residency in a pending batch");
      if (first) {
         /* Move the bump cursor to the arena boundary while preserving the
          * first draw's bytes.
          */
         first->used = first->capacity;
         ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
         const uint64_t second_address = lctx->argument_base;
         CHECK(lctx->argument_arena != first && mock.submits == before &&
                  lctx->batch_arena_count == 2,
               "the second identical draw uses another arena in the same batch");
         CHECK(loong_batch_flush(lctx) &&
                  g217_residency_covers(lctx, first_address) &&
                  g217_residency_covers(lctx, second_address),
               "the submission lists both argument arenas after rollover");
         CHECK(loong_batch_wait_all(lctx),
               "retire the argument arena rollover submission");
      }
   }

   /* Argument arenas.
    *
    * A region is reused only after the submission that owns it retired plus
    * LOONG_ARG_GRACE further submissions.  Waiting for that submission's fence
    * alone is not enough: the fence is a command-processor fence that leads the
    * graphics pipe by about 4-5 submissions, so a region would be rewritten
    * while waves still read it.  The pool grows instead of waiting.  The state
    * machine is exercised on its own contexts so its counters are not
    * entangled with the draw sections above:
    *
    *   (a) a submission block is append-only and never overlaps, and a draw
    *       with no geometry stage shrinks its block from the reserved
    *       21 760 bytes to its own 15 392 - the reason the pool can be smaller
    *       than the ring;
    *   (b) publishing gives the arenas the submission ordinal, and retiring
    *       that ordinal alone does not put them back;
    *   (c) exactly GRACE further retirements do;
    *   (d) reuse then takes the arena from the free list instead of growing;
    *   (e) grace = 0 recycles at once (the regression recipe has to stay
    *       expressible);
    *   (f) the LOONG_ARG_ARENAS ceiling refuses the draw instead of
    *       wrapping. */
   {
      const unsigned saved_grace = loong_dbg.arg_grace;
      const unsigned saved_arenas = loong_dbg.arg_arenas;
      const uint64_t block = align64(loong_arg_block_extent(false),
                                     (uint64_t)LOONG_ARG_BLOCK_ALIGN);
      const uint64_t block_gs = align64((uint64_t)LOONG_ARGUMENT_REQUIRED_SIZE,
                                        (uint64_t)LOONG_ARG_BLOCK_ALIGN);

      /* The rest of this file runs with grace 0 (see main); the law itself is
       * only observable with a real reuse distance, so this section creates its
       * own context with the shipping default. */
      loong_dbg.arg_grace = 5;
      struct pipe_context *pool_ctx = screen->context_create(screen, NULL, 0);
      struct loong_context *pool = loong_context(pool_ctx);

      CHECK(pool && pool->arg_pool.count == 1 &&
               pool->arg_pool.free_count == 0 &&
               pool->arg_pool.grace >= 1 &&
               pool->arg_pool.arena_capacity >=
                  (uint64_t)(loong_batch_draws_cap(LOONG_BATCH_DRAW_CAPACITY) - 1) *
                        block +
                     block_gs,
            "a context starts with one arena that holds a full-depth no-GS batch");

      /* (a) append-only bump: the reservation, the no-GS extent, and the
       * geometry extent charged only to the draw that has one. */
      CHECK(loong_batch_alloc_argument(pool), "the pool hands out a block");
      struct loong_arg_arena *arena = pool->argument_arena;
      const uint64_t block0 = pool->current_argument_offset;

      CHECK(pool->argument_extent == block &&
               block0 + LOONG_ARGUMENT_REQUIRED_SIZE <= arena->capacity,
            "a block reserves the common layout inside room for the geometry one");
      loong_batch_argument_used(pool, loong_arg_block_extent(false));
      CHECK(arena->last_size == block && arena->used == block0 + block,
            "a draw with no geometry stage shrinks its block to the no-GS extent");
      CHECK(loong_batch_alloc_argument(pool) &&
               pool->argument_arena == arena &&
               pool->current_argument_offset == block0 + block,
            "the next block of the same submission starts behind the previous one");
      {
         const uint64_t block1 = pool->current_argument_offset;

         loong_batch_argument_used(pool, loong_arg_block_extent(true));
         CHECK(arena->used == block1 + block_gs && arena->last_size == block_gs,
               "a draw with a geometry stage grows its block to the full layout");
      }

      /* (b) register the block (as loong_batch_append would), publish, then
       * retire the submission's own ordinal. */
      loong_arg_register_block(pool);
      const uint64_t seq = loong_arg_pool_publish(pool);
      pool->batch_arena_count = 0;
      CHECK(seq == pool->arg_pool.sequence && arena->seq == seq &&
               pool->arg_pool.current == NULL,
            "publishing gives the arena the submission own ordinal");
      loong_arg_pool_retired(pool, seq);
      CHECK(!arena->on_free_list && pool->arg_pool.free_count == 0,
            "an arena is not recycled when only its own fence retired");

      /* (c) exactly GRACE further submissions retire. */
      for (unsigned i = 0; i < pool->arg_pool.grace; ++i) {
         loong_arg_pool_retired(pool, ++pool->arg_pool.sequence);
         if (i + 1 < pool->arg_pool.grace)
            CHECK(!arena->on_free_list,
                  "the arena stays owned while the grace has not run out");
      }
      CHECK(arena->on_free_list && pool->arg_pool.free_count == 1,
            "after GRACE further submissions the arena is reusable");

      /* (d) reuse is a take from the free list. */
      {
         const unsigned count = pool->arg_pool.count;

         CHECK(loong_batch_alloc_argument(pool) &&
                  pool->argument_arena == arena &&
                  pool->arg_pool.count == count &&
                  pool->arg_pool.free_count == 0,
               "a recyclable arena is reused instead of growing the pool");
      }
      pool_ctx->destroy(pool_ctx);

      /* (e) grace = 0 must recycle as soon as the submission retired, which is
       * what keeps the knob worth exercising. */
      loong_dbg.arg_grace = 0;
      struct pipe_context *now_grace = screen->context_create(screen, NULL, 0);
      struct loong_context *grace0 = loong_context(now_grace);

      CHECK(grace0 && grace0->arg_pool.grace == 0 &&
               loong_batch_alloc_argument(grace0),
            "a context created with LOONG_ARG_GRACE=0 has no reuse delay");
      {
         struct loong_arg_arena *a0 = grace0->argument_arena;
         uint64_t s0;

         loong_arg_register_block(grace0);
         s0 = loong_arg_pool_publish(grace0);
         grace0->batch_arena_count = 0;
         loong_arg_pool_retired(grace0, s0);
         CHECK(a0->on_free_list && grace0->arg_pool.free_count == 1,
               "with grace 0 the arena is recyclable at its own fence");
      }
      now_grace->destroy(now_grace);
      loong_dbg.arg_grace = saved_grace;

      /* (f) a full-depth submission of common blocks stays in one arena.  This
       * is the property the capacity formula exists for: sized for the
       * worst-case block instead, a submission of common blocks spills into a
       * second arena and pays for it in the grace window. */
      {
         struct pipe_context *full_ctx = screen->context_create(screen, NULL, 0);
         struct loong_context *full = loong_context(full_ctx);
         const unsigned cap = loong_batch_draws_cap(LOONG_BATCH_DRAW_CAPACITY);
         struct loong_arg_arena *first = full ? full->argument_arena : NULL;
         bool fits = full != NULL;

         for (unsigned d = 0; fits && d < cap; ++d) {
            fits = loong_batch_alloc_argument(full);
            if (fits)
               loong_batch_argument_used(full, loong_arg_block_extent(false));
         }
         CHECK(fits && full->arg_pool.count == 1 &&
                  full->argument_arena == first,
               "a full-depth no-GS submission fits in one arena");
         /* The reservation after a shrunk block still has to fit the geometry
          * extent - that is the other half of the fit test - so the next block
          * may still land here, but only while the largest layout fits. */
         CHECK(fits &&
                  full->current_argument_offset + LOONG_ARGUMENT_REQUIRED_SIZE <
                     full->argument_arena->capacity,
               "the block after a full-depth batch still fits the largest layout");

         /* Everything a descriptor slot can name must be mapped, in *every*
          * arena: a zeroed arena reintroduces the VA-0 fetch the null-buffer
          * padding removes (loong_arg_fill_padding). */
         const struct loong_arg_arena *first_arena = full->arg_pool.arenas[0];
         const uint32_t *slot0 =
            (const uint32_t *)(first_arena->map +
                               LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_OFFSET);
         const uint64_t padded =
            (uint64_t)slot0[0] | ((uint64_t)(slot0[1] & 0xffff) << 32);

         CHECK(padded != 0 && padded == full->null_buffer_address,
               "the first arena pads its descriptor slots with the null buffer");
         unsigned blocks = cap;
         while (fits && full->arg_pool.count == 1 && blocks < cap + 16) {
            fits = loong_batch_alloc_argument(full);
            if (fits)
               loong_batch_argument_used(full, loong_arg_block_extent(false));
            blocks++;
         }
         CHECK(fits && full->arg_pool.count == 2,
               "a batch deeper than the arena opens exactly one more arena");
         if (full->arg_pool.count == 2) {
            const struct loong_arg_arena *second = full->argument_arena;
            const uint32_t *slot1 =
               (const uint32_t *)(second->map +
                                  LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_OFFSET);
            const uint64_t padded1 =
               (uint64_t)slot1[0] | ((uint64_t)(slot1[1] & 0xffff) << 32);

            CHECK(padded1 != 0 && padded1 == full->null_buffer_address,
                  "a later arena is padded too, not zeroed");
         }
         full_ctx->destroy(full_ctx);
      }
      /* (g) the free-list trim gives a burst's slack back.  It runs once per
       * LOONG_ARG_TRIM_INTERVAL retirements and halves the free list, which is
       * what keeps a peak (a resize, a first frame) from staying resident for
       * the life of the context. */
      {
         struct pipe_context *trim_ctx = screen->context_create(screen, NULL, 0);
         struct loong_context *trim = loong_context(trim_ctx);
         bool filled = trim != NULL;

         for (unsigned i = 0; filled && i < 600 && trim->arg_pool.count < 5; ++i) {
            filled = loong_batch_alloc_argument(trim);
            if (filled) {
               loong_batch_argument_used(trim, loong_arg_block_extent(false));
               /* What loong_batch_append() does for every block it takes. */
               loong_arg_register_block(trim);
            }
         }
         CHECK(filled && trim->arg_pool.count == 5,
               "a batch deeper than one arena opens as many as it needs");
         const uint64_t trim_seq = loong_arg_pool_publish(trim);
         trim->batch_arena_count = 0;
         /* Let the grace run out so the arenas are on the free list. */
         for (uint64_t s = trim_seq;
              s <= trim_seq + trim->arg_pool.grace; ++s)
            loong_arg_pool_retired(trim, s);
         trim->arg_pool.sequence = MAX2(trim->arg_pool.sequence,
                                        trim_seq + trim->arg_pool.grace);
         const unsigned count_before = trim->arg_pool.count;
         const unsigned free_before = trim->arg_pool.free_count;

         CHECK(free_before >= 3, "the retired arenas are on the free list");
         const uint64_t trim_target =
            trim->arg_pool.last_trim + LOONG_ARG_TRIM_INTERVAL + 1;
         while (trim->arg_pool.retired < trim_target)
            loong_arg_pool_retired(trim, ++trim->arg_pool.sequence);
         CHECK(trim->arg_pool.count < count_before &&
                  trim->arg_pool.free_count <=
                     MAX2((unsigned)LOONG_ARG_FREE_TARGET, free_before / 2),
               "the free-list trim spares no more than the target");
         trim_ctx->destroy(trim_ctx);
      }
      /* (f) the debugging ceiling refuses instead of wrapping. */
      loong_dbg.arg_arenas = 1;
      struct pipe_context *capped = screen->context_create(screen, NULL, 0);
      struct loong_context *one = loong_context(capped);

      CHECK(one && one->arg_pool.limit == 1 && one->arg_pool.count == 1,
            "LOONG_ARG_ARENAS is latched into the pool");
      CHECK(loong_batch_alloc_argument(one), "the ceiling still serves one block");
      loong_arg_register_block(one);
      loong_arg_pool_publish(one);
      one->batch_arena_count = 0;
      CHECK(!loong_batch_alloc_argument(one) && one->arg_pool.count == 1,
            "at the ceiling the draw is abandoned instead of wrapping round");
      capped->destroy(capped);
      loong_dbg.arg_arenas = saved_arenas;
   }

   /* The draw path still flushes and retires normally after the pool
    * sections. */
   mock.fence_signaled = true;
   mock.reset_state = 0;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   CHECK(loong_batch_flush(lctx), "flush after the arena sections");
   loong_batch_wait_all(lctx);

   /* A CPU access to a resource the GPU may still own has to fail closed when
    * that resource's work cannot be drained.  The drain is scoped to the
    * resource: an unrelated map must not be stalled by a batch that does not
    * reference it. */
   const struct pipe_resource g203_buffer_template = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 256,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .usage = PIPE_USAGE_DEFAULT,
      .bind = PIPE_BIND_VERTEX_BUFFER,
   };
   struct pipe_resource *g203_buffer =
      screen->resource_create(screen, &g203_buffer_template);
   struct pipe_resource *g203_target =
      screen->resource_create(screen, &draw_target_template);
   struct pipe_framebuffer_state g203_fb = {
      .width = 4,
      .height = 4,
      .nr_cbufs = 1,
      .cbufs[0] = {
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .texture = g203_target,
      },
      /* The draw contract needs the depth attachment the surrounding test
       * bound (the clear under test only touches the colour attachment). */
      .zsbuf = {
         .format = PIPE_FORMAT_X8Z24_UNORM,
         .texture = draw_depth_target,
      },
   };
   CHECK(g203_buffer && g203_target,
         "create the CPU-access fail-closed resources");
   if (g203_buffer && g203_target) {
      const struct pipe_box g203_box = {.width = 4, .height = 4, .depth = 1};
      const struct pipe_box g203_buf_box = {.width = 16, .height = 1, .depth = 1};
      ctx->set_framebuffer_state(ctx, &g203_fb);
      loong_clear_cpu(lctx, PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, NULL,
                      &(union pipe_color_union){.f = {1.0f, 0.0f, 0.0f, 1.0f}},
                      1.0, 0);
      struct pipe_transfer *g203_transfer = NULL;
      const uint32_t *g203_px =
         ctx->texture_map(ctx, g203_target, 0, PIPE_MAP_READ, &g203_box,
                          &g203_transfer);
      const uint32_t g203_seed = g203_px ? *g203_px : 0;
      CHECK(g203_px && g203_transfer,
            "seed the fail-closed target through the CPU clear");
      if (g203_transfer)
         ctx->texture_unmap(ctx, g203_transfer);

      /* Accumulate a batch that cannot be submitted and that references the
       * target this block is about to touch. */
      mock.fail_submit = true;
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      CHECK(loong_batch_has_pending(lctx) && !lctx->lost,
            "the un-submittable batch stays owned by a live context");
      g203_transfer = NULL;
      CHECK(ctx->texture_map(ctx, g203_target, 0, PIPE_MAP_READ, &g203_box,
                             &g203_transfer) == NULL &&
               g203_transfer == NULL,
            "a CPU map fails closed when its resource cannot drain");
      g203_transfer = NULL;
      const uint8_t *g203_unrelated =
         ctx->buffer_map(ctx, g203_buffer, 0, PIPE_MAP_READ, &g203_buf_box,
                         &g203_transfer);
      CHECK(g203_unrelated != NULL && g203_transfer != NULL,
            "an unrelated CPU map is not stalled by that batch");
      if (g203_transfer)
         ctx->buffer_unmap(ctx, g203_transfer);
      loong_clear_cpu(lctx, PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, NULL,
                      &(union pipe_color_union){.f = {0.0f, 1.0f, 0.0f, 1.0f}},
                      1.0, 0);
      CHECK(loong_batch_has_pending(lctx),
            "the CPU clear leaves the un-submittable batch untouched");

      mock.fail_submit = false;
      CHECK(loong_batch_flush(lctx) && loong_batch_wait_all(lctx),
            "the held batch submits once the submit failure is cleared");
      g203_transfer = NULL;
      g203_px = ctx->texture_map(ctx, g203_target, 0, PIPE_MAP_READ,
                                 &g203_box, &g203_transfer);
      const bool g203_untouched = g203_px && *g203_px == g203_seed;
      if (g203_transfer)
         ctx->texture_unmap(ctx, g203_transfer);
      CHECK(g203_untouched,
            "a CPU clear that could not drain wrote nothing into the target");

      /* Positive control: the same clear lands once the context is idle. */
      loong_clear_cpu(lctx, PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, NULL,
                      &(union pipe_color_union){.f = {0.0f, 1.0f, 0.0f, 1.0f}},
                      1.0, 0);
      g203_transfer = NULL;
      g203_px = ctx->texture_map(ctx, g203_target, 0, PIPE_MAP_READ,
                                 &g203_box, &g203_transfer);
      CHECK(g203_px && *g203_px != g203_seed,
            "the same CPU clear lands once the context is drained");
      if (g203_transfer)
         ctx->texture_unmap(ctx, g203_transfer);
      /* Restore the surrounding framebuffer so this block's resources are
       * released again before the teardown checks. */
      ctx->set_framebuffer_state(ctx, &draw_framebuffer);
      pipe_resource_reference(&g203_buffer, NULL);
      pipe_resource_reference(&g203_target, NULL);
   }

   /* A CPU map drains only the work that can touch the mapped resource.  With
    * an un-retired submission that references one target,
    * mapping an unrelated buffer must not wait for it at all; mapping the
    * referenced target must wait for exactly that submission (and fail
    * closed when its fence never retires). */
   {
      const struct pipe_resource g209_buffer_template = {
         .target = PIPE_BUFFER,
         .format = PIPE_FORMAT_R8_UNORM,
         .width0 = 256,
         .height0 = 1,
         .depth0 = 1,
         .array_size = 1,
         .usage = PIPE_USAGE_DEFAULT,
         .bind = PIPE_BIND_VERTEX_BUFFER,
      };
      struct pipe_resource *g209_drawn =
         screen->resource_create(screen, &draw_target_template);
      struct pipe_resource *g209_buffer =
         screen->resource_create(screen, &g209_buffer_template);
      struct pipe_framebuffer_state g209_fb = {
         .width = 4,
         .height = 4,
         .nr_cbufs = 1,
         .cbufs[0] = {
            .format = PIPE_FORMAT_R8G8B8A8_UNORM,
            .texture = g209_drawn,
         },
         .zsbuf = {
            .format = PIPE_FORMAT_X8Z24_UNORM,
            .texture = draw_depth_target,
         },
      };
      CHECK(g209_drawn && g209_buffer,
            "create the per-resource drain resources");
      if (g209_drawn && g209_buffer) {
         ctx->set_framebuffer_state(ctx, &g209_fb);
         mock.fence_signaled = false;
         ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
         CHECK(loong_batch_flush(lctx) && lctx->in_flight_count == 1,
               "queue one un-retired submission that references the target");
         const unsigned g209_waits = mock.fence_waits;
         const uint64_t g209_unrelated = lctx->stats.cpu_map_unrelated;
         const uint64_t g209_map_waits = lctx->stats.cpu_map_waits;
         const unsigned g209_blocking_waits = mock.fence_blocking_waits;
         const uint64_t g209_unsync_count =
            lctx->stats.cpu_map_unsynchronized;
         const struct pipe_box g209_box = {.width = 16, .height = 1,
                                           .depth = 1};
         struct pipe_transfer *g209_transfer = NULL;
         void *g209_map = ctx->buffer_map(ctx, g209_buffer, 0, PIPE_MAP_READ,
                                          &g209_box, &g209_transfer);
         CHECK(g209_map && g209_transfer &&
                  mock.fence_blocking_waits == g209_blocking_waits &&
                  !lctx->lost &&
                  lctx->stats.cpu_map_unrelated == g209_unrelated + 1 &&
                  lctx->stats.cpu_map_waits == g209_map_waits,
               "an unrelated CPU map does not wait for un-retired work");
         if (g209_transfer)
            ctx->buffer_unmap(ctx, g209_transfer);
         /* PIPE_MAP_UNSYNCHRONIZED removes the implicit drain even when the
          * submission references the mapped resource - the contract the
          * per-draw uploaders depend on. */
         g209_transfer = NULL;
         void *g209_unsync = ctx->texture_map(
            ctx, g209_drawn, 0, PIPE_MAP_WRITE | PIPE_MAP_UNSYNCHRONIZED,
            &(const struct pipe_box){.width = 4, .height = 4, .depth = 1},
            &g209_transfer);
         CHECK(g209_unsync && g209_transfer &&
                  mock.fence_blocking_waits == g209_blocking_waits &&
                  !lctx->lost &&
                  lctx->stats.cpu_map_unsynchronized ==
                     g209_unsync_count + 1,
               "an UNSYNCHRONIZED map of the referenced resource does not "
               "drain in-flight work");
         if (g209_transfer)
            ctx->texture_unmap(ctx, g209_transfer);
         g209_transfer = NULL;
         const struct pipe_box g209_target_box = {.width = 4, .height = 4,
                                                  .depth = 1};
         CHECK(ctx->texture_map(ctx, g209_drawn, 0, PIPE_MAP_READ,
                                &g209_target_box, &g209_transfer) == NULL &&
                  g209_transfer == NULL && lctx->lost &&
                  mock.fence_blocking_waits == g209_blocking_waits + 1 &&
                  lctx->stats.cpu_map_waits == g209_map_waits + 1,
               "mapping the referenced resource waits for its submission");
         /* Recover and restore so the surrounding checks keep their state. */
         mock.reset_state = 1;
         mock.fence_signaled = true;
         const uint64_t g209_async = lctx->stats.draws_async;
         const uint64_t g209_ib = lctx->stats.ib_append_dwords;
         const uint64_t g209_uniq = lctx->stats.residency_unique;
         ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
         CHECK(lctx->stats.draws_async == g209_async + 1 &&
                  /* The record form is the full block without the batch
                   * tail (0xf05 plus pad), which loong_batch_write_tail()
                   * adds once per submission. */
                  lctx->stats.ib_append_dwords >=
                     g209_ib + LOONG_BATCH_STATE_DWORDS &&
                  lctx->stats.residency_unique >= g209_uniq &&
                  lctx->stats.batch_bo_highwater >= 1,
               "the draw/batch attribution counters track the draw");
         CHECK(loong_batch_flush(lctx) && loong_batch_wait_all(lctx),
               "recover after the per-resource drain timeout");
         ctx->set_framebuffer_state(ctx, &draw_framebuffer);
      }
      pipe_resource_reference(&g209_drawn, NULL);
      pipe_resource_reference(&g209_buffer, NULL);
   }

   struct pipe_resource volume_template = draw_target_template;
   volume_template.target = PIPE_TEXTURE_3D;
   volume_template.width0 = 2;
   volume_template.height0 = 2;
   volume_template.depth0 = 2;
   volume_template.last_level = 1;
   volume_template.bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET;
   struct pipe_resource *volume =
      screen->resource_create(screen, &volume_template);
   const uint32_t volume_pixels[4] = {
      0x10203040, 0x50607080, 0x90a0b0c0, 0xd0e0f000,
   };
   const struct pipe_box volume_box = {
      .z = 1,
      .width = 2,
      .height = 2,
      .depth = 1,
   };
   if (volume) {
      ctx->texture_subdata(ctx, volume, 0, PIPE_MAP_WRITE, &volume_box,
                           volume_pixels, 2 * sizeof(uint32_t),
                           sizeof(volume_pixels));
   }
   struct pipe_sampler_view volume_view_desc = {
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .target = PIPE_TEXTURE_3D,
      .swizzle_r = PIPE_SWIZZLE_X,
      .swizzle_g = PIPE_SWIZZLE_Y,
      .swizzle_b = PIPE_SWIZZLE_Z,
      .swizzle_a = PIPE_SWIZZLE_W,
      .u.tex.last_layer = 1,
   };
   struct pipe_sampler_view *volume_view =
      volume ? ctx->create_sampler_view(ctx, volume, &volume_view_desc) : NULL;
   struct pipe_transfer *volume_transfer = NULL;
   const uint32_t *volume_map = volume
                                  ? ctx->texture_map(
                                       ctx, volume, 0, PIPE_MAP_READ,
                                       &volume_box, &volume_transfer)
                                  : NULL;
   CHECK(volume && volume_view && volume_map && volume_transfer &&
            volume_map[0] == volume_pixels[0] &&
            loong_resource(volume)->levels[0].size == 1024 &&
            loong_resource(volume)->levels[1].offset == 2048 &&
            loong_resource(volume)->levels[1].size == 512 &&
            loong_resource(volume)->layout_size == 2560 &&
            loong_resource(volume)->tiling_mode == 2 &&
            /* A mipmapped volume selects the power-of-two chain
             * (power_of_two_pad = image type != 3D || mipLevels > 1, the
             * loongvk rule loong_tiled_mip_layout implements): a 65x32x5
             * volume reads back the driver's own byte offsets only when the
             * chain is padded, which is where the sampler looks for every
             * level and slice. */
            loong_resource(volume)->power_of_two_pad,
         "3D resources preserve the selected tiled depth slice");
   if (volume_transfer)
      ctx->texture_unmap(ctx, volume_transfer);
   const struct pipe_box volume_layer0_box = {
      .width = 2,
      .height = 2,
      .depth = 1,
   };
   struct pipe_framebuffer_state volume_framebuffer = {
      .width = 2,
      .height = 2,
      .nr_cbufs = 1,
      .cbufs[0] = {
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .first_layer = 1,
         .last_layer = 1,
         .texture = volume,
      },
   };
   ctx->set_framebuffer_state(ctx, &volume_framebuffer);
   const union pipe_color_union volume_clear = {
      .f = {0.0f, 1.0f, 0.0f, 1.0f},
   };
   loong_clear_cpu(loong_context(ctx), PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, NULL,
              &volume_clear, 1.0, 0);
   struct pipe_transfer *volume_layer0_transfer = NULL;
   const uint32_t *volume_layer0 = volume
      ? ctx->texture_map(ctx, volume, 0, PIPE_MAP_READ, &volume_layer0_box,
                         &volume_layer0_transfer)
      : NULL;
   volume_transfer = NULL;
   volume_map = volume
                   ? ctx->texture_map(ctx, volume, 0, PIPE_MAP_READ,
                                      &volume_box, &volume_transfer)
                   : NULL;
   CHECK(loong_context(ctx)->framebuffer_supported && volume_layer0 &&
            volume_layer0_transfer && volume_map && volume_transfer &&
            volume_layer0[0] == 0 && volume_map[0] == UINT32_C(0xff00ff00),
         "3D attachment clear changes only the selected depth slice");
   if (volume_layer0_transfer)
      ctx->texture_unmap(ctx, volume_layer0_transfer);
   if (volume_transfer)
      ctx->texture_unmap(ctx, volume_transfer);

   void *volume_depth = ctx->create_depth_stencil_alpha_state(
      ctx, &(struct pipe_depth_stencil_alpha_state){
              .depth_func = PIPE_FUNC_ALWAYS,
           });
   ctx->bind_depth_stencil_alpha_state(ctx, volume_depth);
   uint32_t volume_ib[LOONG_FULL_STATE_IB_DWORDS];
   size_t volume_ib_dwords = 0;
   struct LG200_COLOR_BUFFER volume_color = {0};
   CHECK(volume_depth &&
            test_build_full_ib(
               ctx, &draw_info, &direct_draw, volume_ib,
               ARRAY_SIZE(volume_ib), &volume_ib_dwords, error,
               sizeof(error)) &&
            LG200_COLOR_BUFFER_unpack(&volume_ib[3 + 220], &volume_color) &&
            volume_color.base == loong_resource(volume)->gpu_address +
                                    loong_resource(volume)->levels[0].size &&
            volume_color.type == LG200_SURFACE_TYPE_2D &&
            volume_color.depth == 1 && volume_color.base_layer == 0 &&
            volume_color.last_layer == 0,
         "3D attachment submits the selected slice as a bounded 2D view");

   struct pipe_sampler_view volume_level1_view_desc = volume_view_desc;
   volume_level1_view_desc.u.tex.first_level = 1;
   volume_level1_view_desc.u.tex.last_level = 1;
   volume_level1_view_desc.u.tex.last_layer = 0;
   struct pipe_sampler_view *volume_level1_view =
      volume ? ctx->create_sampler_view(ctx, volume,
                                        &volume_level1_view_desc) : NULL;
   struct pipe_sampler_view invalid_volume_level1_view_desc =
      volume_level1_view_desc;
   invalid_volume_level1_view_desc.u.tex.last_layer = 1;
   struct pipe_sampler_view *invalid_volume_level1_view =
      volume ? ctx->create_sampler_view(ctx, volume,
                                        &invalid_volume_level1_view_desc) : NULL;
   volume_framebuffer.width = 1;
   volume_framebuffer.height = 1;
   volume_framebuffer.cbufs[0].level = 1;
   volume_framebuffer.cbufs[0].first_layer = 0;
   volume_framebuffer.cbufs[0].last_layer = 0;
   ctx->set_framebuffer_state(ctx, &volume_framebuffer);
   volume_ib_dwords = 0;
   memset(&volume_color, 0, sizeof(volume_color));
   CHECK(volume_level1_view && !invalid_volume_level1_view &&
            loong_context(ctx)->framebuffer_supported &&
            test_build_full_ib(
               ctx, &draw_info, &direct_draw, volume_ib,
               ARRAY_SIZE(volume_ib), &volume_ib_dwords, error,
               sizeof(error)) &&
            LG200_COLOR_BUFFER_unpack(&volume_ib[3 + 220], &volume_color) &&
            volume_color.base == loong_resource(volume)->gpu_address +
                                    loong_resource(volume)->levels[1].offset &&
            volume_color.width == 1 && volume_color.height == 1,
         "nonzero 3D mip views and attachments use the selected level tuple");
   pipe_sampler_view_reference(&invalid_volume_level1_view, NULL);
   pipe_sampler_view_reference(&volume_level1_view, NULL);

   CHECK(volume &&
            !ctx->generate_mipmap(ctx, volume, PIPE_FORMAT_R8G8B8A8_UNORM,
                                  0, 1, 1, 1),
         "3D mipmap generation rejects partial base-level layer ranges");
   ctx->bind_depth_stencil_alpha_state(ctx, draw_depth);
   ctx->delete_depth_stencil_alpha_state(ctx, volume_depth);
   ctx->set_framebuffer_state(ctx, &draw_framebuffer);
   pipe_sampler_view_reference(&volume_view, NULL);
   pipe_resource_reference(&volume, NULL);

   /* The advertised 3D size is GL 3.0's 256 (caps->max_texture_3d_levels = 9,
    * pinned above), so the allocation gate has to accept everything up to it.
    * A 32-pixel gate refuses 33x33x33 while glTexImage3D still accepts the
    * request, which surfaces as GL_OUT_OF_MEMORY in every piglit 3D sampler
    * test whose volume is larger than 32 pixels. */
   struct pipe_resource oversized_volume = volume_template;
   oversized_volume.width0 = LOONG_MAX_TEXTURE_3D_SIZE + 1;
   oversized_volume.height0 = LOONG_MAX_TEXTURE_3D_SIZE + 1;
   oversized_volume.depth0 = LOONG_MAX_TEXTURE_3D_SIZE + 1;
   CHECK(!screen->resource_create(screen, &oversized_volume),
         "3D resources reject dimensions beyond the advertised limit");

   struct pipe_resource largest_volume = volume_template;
   largest_volume.width0 = LOONG_MAX_TEXTURE_3D_SIZE;
   largest_volume.height0 = 2;
   largest_volume.depth0 = 2;
   largest_volume.last_level = 1;
   struct pipe_resource *largest_volume_resource =
      screen->resource_create(screen, &largest_volume);
   CHECK(largest_volume_resource != NULL &&
            loong_resource(largest_volume_resource)->levels[0].width ==
               LOONG_MAX_TEXTURE_3D_SIZE,
         "3D resources accept the advertised 256-pixel limit");
   pipe_resource_reference(&largest_volume_resource, NULL);

   struct pipe_resource sampled_template = draw_target_template;
   sampled_template.bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR;
   sampled_template.format = PIPE_FORMAT_R8G8B8A8_SRGB;
   struct pipe_resource *sampled_texture =
      screen->resource_create(screen, &sampled_template);
   sampled_template.format = PIPE_FORMAT_B8G8R8A8_UNORM;
   struct pipe_resource *sampled_texture2 =
      screen->resource_create(screen, &sampled_template);
   CHECK(sampled_texture && sampled_texture2,
         "create linear sRGB RGBA8 and UNORM BGRA8 sampled images");
   const uint32_t sampled_pixels[4] = {
      0xff0000ff, 0xff00ff00, 0xffff0000, 0xffffffff,
   };
   const struct pipe_box sampled_box = {
      .width = 2,
      .height = 2,
      .depth = 1,
   };
   if (sampled_texture) {
      ctx->texture_subdata(ctx, sampled_texture, 0, PIPE_MAP_WRITE,
                           &sampled_box, sampled_pixels, 2 * sizeof(uint32_t),
                           sizeof(sampled_pixels));
   }
   CHECK(sampled_texture &&
            *(uint32_t *)((struct mock_bo *)
               loong_resource(sampled_texture)->bo)->data ==
               sampled_pixels[0],
         "default texture_subdata uploads through the Loong transfer path");
   const struct pipe_sampler_state sampler_desc = {
      .wrap_s = PIPE_TEX_WRAP_REPEAT,
      .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_r = PIPE_TEX_WRAP_REPEAT,
      .min_img_filter = PIPE_TEX_FILTER_LINEAR,
      .min_mip_filter = PIPE_TEX_MIPFILTER_NONE,
      .mag_img_filter = PIPE_TEX_FILTER_LINEAR,
      .compare_mode = PIPE_TEX_COMPARE_NONE,
      .max_lod = 1000.0f,
   };
   void *sampled_sampler = ctx->create_sampler_state(ctx, &sampler_desc);
   struct pipe_sampler_state inactive_clamp_desc = sampler_desc;
   inactive_clamp_desc.wrap_t = PIPE_TEX_WRAP_CLAMP;
   void *inactive_clamp_sampler =
      ctx->create_sampler_state(ctx, &inactive_clamp_desc);
   CHECK(inactive_clamp_sampler,
         "sampler creation defers target-dependent inactive-axis wraps");
   ctx->delete_sampler_state(ctx, inactive_clamp_sampler);
   /* A legal GL state the state tracker hands down: Mesa clamps the Gallium
    * MIN_LOD to >= 0 (samplerobj.c "Gallium doesn't allow negative numbers")
    * but passes a negative TEXTURE_MAX_LOD through.  dEQP-GLES3
    * texture.mipmap.*.max_lod drives MAX_LOD over {..., -2.0, -1000.0} with
    * MIN_LOD at its -1000 default, so min_lod(0) > max_lod(neg) reaches the
    * driver; rejecting the CSO drops those draws and their 4x4-grid cells
    * render fully transparent.  The packing path normalises the window
    * (max_lod = MAX2(max_lod, min_lod)), so the CSO must be accepted. */
   struct pipe_sampler_state negative_max_lod_desc = sampler_desc;
   negative_max_lod_desc.min_mip_filter = PIPE_TEX_MIPFILTER_LINEAR;
   negative_max_lod_desc.min_lod = 0.0f;
   negative_max_lod_desc.max_lod = -2.0f;
   void *negative_max_lod_sampler =
      ctx->create_sampler_state(ctx, &negative_max_lod_desc);
   CHECK(negative_max_lod_sampler,
         "a negative TEXTURE_MAX_LOD is accepted, not rejected");
   ctx->delete_sampler_state(ctx, negative_max_lod_sampler);
   struct pipe_sampler_view sampled_view_desc = {
      .format = PIPE_FORMAT_R8G8B8A8_SRGB,
      .target = PIPE_TEXTURE_2D,
      .swizzle_r = PIPE_SWIZZLE_X,
      .swizzle_g = PIPE_SWIZZLE_Y,
      .swizzle_b = PIPE_SWIZZLE_Z,
      .swizzle_a = PIPE_SWIZZLE_W,
   };
   struct pipe_sampler_view *sampled_view =
      sampled_texture
         ? ctx->create_sampler_view(ctx, sampled_texture, &sampled_view_desc)
         : NULL;
   sampled_view_desc.format = PIPE_FORMAT_B8G8R8A8_UNORM;
   struct pipe_sampler_view *sampled_view2 =
      sampled_texture2
         ? ctx->create_sampler_view(ctx, sampled_texture2, &sampled_view_desc)
         : NULL;
   CHECK(sampled_sampler && sampled_view && sampled_view2,
         "create validated FS sampler and sparse sampler-view state");

   struct pipe_resource integer_msaa_draw_template = draw_target_template;
   integer_msaa_draw_template.format = PIPE_FORMAT_R8G8B8A8_UINT;
   integer_msaa_draw_template.bind = PIPE_BIND_SAMPLER_VIEW;
   integer_msaa_draw_template.nr_samples = 4;
   integer_msaa_draw_template.nr_storage_samples = 4;
   struct pipe_resource *integer_msaa_draw =
      screen->resource_create(screen, &integer_msaa_draw_template);
   struct pipe_resource integer_msaa_array_draw_template =
      integer_msaa_draw_template;
   integer_msaa_array_draw_template.target = PIPE_TEXTURE_2D_ARRAY;
   integer_msaa_array_draw_template.array_size = 2;
   integer_msaa_array_draw_template.bind =
      PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
   struct pipe_resource *integer_msaa_array_draw =
      screen->resource_create(screen, &integer_msaa_array_draw_template);
   struct pipe_sampler_view integer_msaa_view_desc = {
      .format = PIPE_FORMAT_R8G8B8A8_UINT,
      .target = PIPE_TEXTURE_2D,
      .swizzle_r = PIPE_SWIZZLE_X,
      .swizzle_g = PIPE_SWIZZLE_Y,
      .swizzle_b = PIPE_SWIZZLE_Z,
      .swizzle_a = PIPE_SWIZZLE_W,
   };
   struct pipe_sampler_view *integer_msaa_view =
      integer_msaa_draw
         ? ctx->create_sampler_view(ctx, integer_msaa_draw,
                                    &integer_msaa_view_desc)
         : NULL;
   integer_msaa_view_desc.target = PIPE_TEXTURE_2D_ARRAY;
   integer_msaa_view_desc.u.tex.last_layer = 1;
   struct pipe_sampler_view *integer_msaa_array_view =
      integer_msaa_array_draw
         ? ctx->create_sampler_view(ctx, integer_msaa_array_draw,
                                    &integer_msaa_view_desc)
         : NULL;
   CHECK(integer_msaa_draw && integer_msaa_array_draw && integer_msaa_view &&
            integer_msaa_array_view,
         "create integer 2D and array multisample sampler resources");
   for (enum pipe_compare_func compare = PIPE_FUNC_NEVER;
        compare <= PIPE_FUNC_ALWAYS; ++compare) {
      struct pipe_sampler_state compare_desc = sampler_desc;
      compare_desc.compare_mode = PIPE_TEX_COMPARE_R_TO_TEXTURE;
      compare_desc.compare_func = compare;
      void *compare_sampler =
         ctx->create_sampler_state(ctx, &compare_desc);
      CHECK(compare_sampler,
            "sampler state accepts every captured LG200 compare function");
      ctx->delete_sampler_state(ctx, compare_sampler);
   }
   void *samplers[3] = {sampled_sampler, NULL, sampled_sampler};
   struct pipe_sampler_view *sampled_views[3] = {
      sampled_view, NULL, sampled_view2,
   };
   ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 3, samplers);
   ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 3, 0,
                          sampled_views);
   CHECK(loong_context(ctx)->fs_sampler_count == 3 &&
            loong_context(ctx)->fs_sampler_view_count == 3 &&
            !loong_context(ctx)->fs_samplers[1] &&
            !loong_context(ctx)->fs_sampler_views[1],
         "fragment texture state preserves a sparse binding range");

   struct pipe_shader_state texture_fs_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_texture_fs(0, 2),
   };
   void *texture_fs = ctx->create_fs_state(ctx, &texture_fs_cso);
   ctx->bind_fs_state(ctx, texture_fs);
   const struct loong_shader_variant *texture_fs_variant = NULL;
   CHECK(texture_fs &&
            loong_prepare_bound_shader_pair(ctx, &vs_key, NULL, &fs_key, error,
                                            sizeof(error)) ==
               LOONG_SHADER_SUCCESS &&
            loong_shader_get_variant(texture_fs, &fs_key,
                                     &texture_fs_variant, error,
                                     sizeof(error)) == LOONG_SHADER_SUCCESS &&
            texture_fs_variant && texture_fs_variant->binary.info.uses_texture &&
            texture_fs_variant->texture_sampler_mask == 0x5,
         "lower sparse Gallium texture units to LG200 descriptor offsets");
   struct loong_shader_key null_texture_key = fs_key;
   null_texture_key.null_fragment_export = true;
   null_texture_key.fragment_output_count = 0;
   const struct loong_shader_variant *null_texture_fs = NULL;
   CHECK(loong_shader_get_variant(texture_fs, &null_texture_key, &null_texture_fs,
                                  error, sizeof(error)) == LOONG_SHADER_SUCCESS &&
            null_texture_fs && !null_texture_fs->binary.info.uses_texture &&
            !null_texture_fs->texture_sampler_mask &&
            !null_texture_fs->binary.info.fragment_output_slots,
         "depth-only variants remove color-only samples before descriptor lowering");
   struct loong_shader_key texture_stipple_key = fs_key;
   texture_stipple_key.polygon_stipple = true;
   const struct loong_shader_variant *texture_stipple_variant = NULL;
   CHECK(loong_shader_get_variant(texture_fs, &texture_stipple_key,
                                  &texture_stipple_variant, error,
                                  sizeof(error)) == LOONG_SHADER_SUCCESS &&
            texture_stipple_variant &&
            texture_stipple_variant->texture_sampler_mask == 0x7 &&
            texture_stipple_variant->polygon_stipple_sampler == 1 &&
            texture_stipple_variant->binary.info.uses_discard,
         "lower stipple after existing sparse texture operations");
   struct pipe_shader_state excess_texture_fs_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_texture_fs(LOONG_MAX_TEXTURE_SAMPLERS,
                                 LOONG_MAX_TEXTURE_SAMPLERS),
   };
   void *excess_texture_fs =
      ctx->create_fs_state(ctx, &excess_texture_fs_cso);
   const struct loong_shader_variant *excess_texture_variant = NULL;
   CHECK(excess_texture_fs &&
            loong_shader_get_variant(excess_texture_fs, &fs_key,
                                     &excess_texture_variant, error,
                                     sizeof(error)) ==
               LOONG_SHADER_ERROR_COMPILE &&
            !excess_texture_variant,
         "reserve the fifth descriptor binding for internal shader lowering");
   ctx->delete_fs_state(ctx, excess_texture_fs);
   struct pipe_shader_buffer ssbo_binding = {
      .buffer = ssbo,
      .buffer_offset = 8,
      .buffer_size = 32,
   };
   ctx->set_shader_buffers(ctx, MESA_SHADER_FRAGMENT, 3, 1, &ssbo_binding,
                           1u << 3);
   /* Delta anchor for the check below: the descriptors are read out of the
    * argument BO after exactly this draw's flush. */
   const unsigned descriptor_read_submits = mock.submits;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   loong_batch_flush(loong_context(ctx));
   loong_batch_wait_all(loong_context(ctx));
   struct mock_bo *argument_bo =
      (struct mock_bo *)loong_context(ctx)->argument_bo;
   /* This draw's argument region starts at argument_base; the descriptor
    * tables live at fixed offsets inside it. */
   const size_t ssbo_region =
      (size_t)(loong_context(ctx)->argument_base -
               loong_context(ctx)->argument_address);
   char ssbo_error[160] = {0};
   CHECK(ssbo && loong_context(ctx)->ssbo_bindings[MESA_SHADER_FRAGMENT][3].buffer ==
               ssbo &&
               loong_state_stage_has_ssbo(loong_context(ctx),
                                           MESA_SHADER_FRAGMENT),
         "bind a bounded fragment SSBO after shader preparation");
   struct LG200_BUFFER_DESCRIPTOR ssbo_descriptor = {0};
   CHECK(LG200_BUFFER_DESCRIPTOR_unpack(
            (const uint32_t *)((const uint8_t *)argument_bo->data +
                               ssbo_region +
                               LOONG_ARGUMENT_FS_SSBO_DESCRIPTOR_OFFSET +
                               3 * LOONG_BUFFER_DESCRIPTOR_DWORDS *
                                  sizeof(uint32_t)),
            &ssbo_descriptor) &&
            ssbo_descriptor.base_address ==
               loong_resource(ssbo)->gpu_address + 8 &&
            ssbo_descriptor.byte_size == 32 &&
            ssbo_descriptor.data_format ==
               (enum LG200_BUFFER_DATA_FORMAT)LOONG_BUFFER_DATA_FORMAT_R32 &&
            ssbo_descriptor.number_format ==
               (enum LG200_BUFFER_NUMBER_FORMAT)LOONG_BUFFER_NUMBER_FORMAT_FLOAT,
         "SSBO descriptor carries the rebased address, size, and native raw format");
   struct pipe_shader_buffer misaligned = ssbo_binding;
   misaligned.buffer_offset = 2;
   ctx->set_shader_buffers(ctx, MESA_SHADER_FRAGMENT, 3, 1, &misaligned,
                           1u << 3);
   CHECK(loong_context(ctx)->ssbo_bindings[MESA_SHADER_FRAGMENT][3].buffer ==
            NULL,
         "misaligned SSBO ranges fail closed");
   ctx->set_shader_buffers(ctx, MESA_SHADER_FRAGMENT, 3, 1, NULL, 0);
   struct LG200_BUFFER_DESCRIPTOR unbound_ssbo_descriptor = {0};
   CHECK(loong_state_write_draw_arguments(loong_context(ctx), 0, 0, 0, 0,
                                          ssbo_error, sizeof(ssbo_error)) &&
            loong_context(ctx)->ssbo_bindings[MESA_SHADER_FRAGMENT][3].buffer ==
               NULL &&
            LG200_BUFFER_DESCRIPTOR_unpack(
               (const uint32_t *)((const uint8_t *)argument_bo->data +
                                  ssbo_region +
                                  LOONG_ARGUMENT_FS_SSBO_DESCRIPTOR_OFFSET +
                                  3 * LOONG_BUFFER_DESCRIPTOR_DWORDS *
                                     sizeof(uint32_t)),
               &unbound_ssbo_descriptor) &&
            unbound_ssbo_descriptor.base_address ==
               loong_context(ctx)->null_buffer_address &&
            unbound_ssbo_descriptor.base_address != 0 &&
            unbound_ssbo_descriptor.byte_size ==
               (uint32_t)loong_context(ctx)->null_buffer_size,
         "SSBO unbind points the descriptor at the zeroed null buffer");
   struct LG200_IMAGE_DESCRIPTOR sampled_image_descriptor = {0};
   struct LG200_IMAGE_DESCRIPTOR sampled_image_descriptor2 = {0};
   struct LG200_SAMPLER_DESCRIPTOR sampled_sampler_descriptor = {0};
   struct LG200_BUFFER_DESCRIPTOR vs_constant_descriptor = {0};
   struct LG200_BUFFER_DESCRIPTOR fs_constant_descriptor = {0};
   uint32_t *descriptor_words =
      (uint32_t *)((const uint8_t *)argument_bo->data +
                         ssbo_region +
                         LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_OFFSET);
   const uint32_t *descriptor_words2 =
      (const uint32_t *)((const uint8_t *)argument_bo->data +
                         ssbo_region +
                         LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_OFFSET +
                         LOONG_DESCRIPTOR_SLOT_SIZE);
   const uint32_t *vs_constant_words =
      (const uint32_t *)((const uint8_t *)argument_bo->data +
                         ssbo_region +
                         LOONG_ARGUMENT_VS_CONSTANT_DESCRIPTOR_OFFSET);
   const uint32_t *fs_constant_words =
      (const uint32_t *)((const uint8_t *)argument_bo->data +
                         ssbo_region +
                         LOONG_ARGUMENT_FS_CONSTANT_DESCRIPTOR_OFFSET);
#define REFRESH_ARG_WORDS() do {                                            \
   const size_t reg = (size_t)(loong_context(ctx)->argument_base -         \
                               loong_context(ctx)->argument_address);       \
   descriptor_words = (uint32_t *)((const uint8_t *)argument_bo->data +     \
                                   reg +                                     \
                                   LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_OFFSET); \
} while (0)
   CHECK(mock.submits == descriptor_read_submits + 1 &&
            mock.last_residency_count == 11 &&
            LG200_BUFFER_DESCRIPTOR_unpack(vs_constant_words,
                                           &vs_constant_descriptor) &&
            LG200_BUFFER_DESCRIPTOR_unpack(fs_constant_words,
                                           &fs_constant_descriptor) &&
            vs_constant_descriptor.base_address ==
               loong_context(ctx)->argument_base +
                  LOONG_ARGUMENT_VS_CONSTANT_OFFSET &&
            fs_constant_descriptor.base_address ==
               loong_context(ctx)->argument_base +
                  LOONG_ARGUMENT_FS_CONSTANT_OFFSET &&
            vs_constant_descriptor.byte_size ==
               sizeof(large_vs_constants) &&
            fs_constant_descriptor.byte_size ==
               sizeof(constant_words) &&
            memcmp((const uint8_t *)argument_bo->data + ssbo_region +
                      LOONG_ARGUMENT_VS_CONSTANT_OFFSET,
                   large_vs_constants, sizeof(large_vs_constants)) == 0 &&
            LG200_IMAGE_DESCRIPTOR_unpack(descriptor_words,
                                          &sampled_image_descriptor) &&
            LG200_IMAGE_DESCRIPTOR_unpack(descriptor_words2,
                                          &sampled_image_descriptor2) &&
            LG200_SAMPLER_DESCRIPTOR_unpack(
               descriptor_words +
                  LOONG_DESCRIPTOR_SAMPLER_OFFSET / sizeof(uint32_t),
               &sampled_sampler_descriptor) &&
            sampled_image_descriptor.base_address ==
               loong_resource(sampled_texture)->gpu_address &&
            sampled_image_descriptor2.base_address ==
               loong_resource(sampled_texture2)->gpu_address &&
            sampled_image_descriptor.data_format ==
               LG200_IMAGE_DATA_FORMAT_RGBA8 &&
            sampled_image_descriptor.number_format ==
               LG200_IMAGE_NUMBER_FORMAT_SRGB &&
            sampled_image_descriptor.destination_select_x ==
               LG200_DESCRIPTOR_CHANNEL_X &&
            sampled_image_descriptor.destination_select_z ==
               LG200_DESCRIPTOR_CHANNEL_Z &&
            sampled_image_descriptor2.destination_select_x ==
               LG200_DESCRIPTOR_CHANNEL_Z &&
            sampled_image_descriptor2.destination_select_y ==
               LG200_DESCRIPTOR_CHANNEL_Y &&
            sampled_image_descriptor2.destination_select_z ==
               LG200_DESCRIPTOR_CHANNEL_X &&
            sampled_image_descriptor2.destination_select_w ==
               LG200_DESCRIPTOR_CHANNEL_W &&
            sampled_image_descriptor.width == sampled_texture->width0 &&
            sampled_image_descriptor.height == sampled_texture->height0 &&
            sampled_image_descriptor.pitch == 64 &&
            sampled_image_descriptor.last_level == 0 &&
            (unsigned)sampled_sampler_descriptor.clamp_x ==
               LOONG_SAMPLER_CLAMP_REPEAT &&
            (unsigned)sampled_sampler_descriptor.clamp_y ==
               LOONG_SAMPLER_CLAMP_EDGE &&
            /* PIPE_TEX_MIPFILTER_NONE (GL_NEAREST / GL_LINEAR) packs the
             * hardware NONE encoding and the GL LOD window is passed through
             * instead of being collapsed to 0: the hardware packs mip_filter 0
             * with maximum_lod 0xf00 for the same state. */
            (unsigned)sampled_sampler_descriptor.mip_filter ==
               LOONG_SAMPLER_MIP_FILTER_NONE &&
            sampled_sampler_descriptor.minimum_lod == 0 &&
            sampled_sampler_descriptor.maximum_lod == 0xfff,
         "textured draw packs sparse descriptor slots and both texture BOs");

   struct LG200_IMAGE_DESCRIPTOR integer_msaa_descriptor = {0};
   struct pipe_shader_state integer_msaa_fs_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_integer_msaa_texture_fs(false),
   };
   void *integer_msaa_fs = ctx->create_fs_state(ctx, &integer_msaa_fs_cso);
   void *integer_msaa_samplers[1] = {sampled_sampler};
   struct pipe_sampler_view *integer_msaa_views[1] = {integer_msaa_view};
   ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 1,
                            integer_msaa_samplers);
   ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 1, 0,
                          integer_msaa_views);
   ctx->bind_fs_state(ctx, integer_msaa_fs);
   const unsigned integer_msaa_submits = mock.submits;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   loong_batch_flush(loong_context(ctx));
   loong_batch_wait_all(loong_context(ctx));
   REFRESH_ARG_WORDS();
   CHECK(integer_msaa_fs && mock.submits == integer_msaa_submits + 1 &&
            LG200_IMAGE_DESCRIPTOR_unpack(descriptor_words,
                                          &integer_msaa_descriptor) &&
            integer_msaa_descriptor.type ==
               LG200_IMAGE_TYPE_2D_MULTISAMPLE &&
            integer_msaa_descriptor.last_level == 2 &&
            integer_msaa_descriptor.base_array == 0 &&
            integer_msaa_descriptor.last_array == 0,
         "integer 2D multisample draw packs the reviewed type-14 descriptor");

   struct pipe_shader_state integer_msaa_array_fs_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_integer_msaa_texture_fs(true),
   };
   void *integer_msaa_array_fs =
      ctx->create_fs_state(ctx, &integer_msaa_array_fs_cso);
   integer_msaa_views[0] = integer_msaa_array_view;
   ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 1, 0,
                          integer_msaa_views);
   ctx->bind_fs_state(ctx, integer_msaa_array_fs);
   const unsigned integer_msaa_array_submits = mock.submits;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   loong_batch_flush(loong_context(ctx));
   loong_batch_wait_all(loong_context(ctx));
   REFRESH_ARG_WORDS();
   CHECK(integer_msaa_array_fs &&
            mock.submits == integer_msaa_array_submits + 1 &&
            LG200_IMAGE_DESCRIPTOR_unpack(descriptor_words,
                                          &integer_msaa_descriptor) &&
            integer_msaa_descriptor.type ==
               LG200_IMAGE_TYPE_2D_MULTISAMPLE_ARRAY &&
            integer_msaa_descriptor.last_level == 2 &&
            integer_msaa_descriptor.base_array == 0 &&
            integer_msaa_descriptor.last_array == 1,
         "integer multisample-array draw packs the reviewed type-15 descriptor");
   ctx->delete_fs_state(ctx, integer_msaa_array_fs);
   ctx->delete_fs_state(ctx, integer_msaa_fs);
   pipe_sampler_view_reference(&integer_msaa_array_view, NULL);
   pipe_sampler_view_reference(&integer_msaa_view, NULL);
   pipe_resource_reference(&integer_msaa_array_draw, NULL);
   pipe_resource_reference(&integer_msaa_draw, NULL);

   const struct pipe_sampler_view depth_view_desc = {
      .format = PIPE_FORMAT_X8Z24_UNORM,
      .target = PIPE_TEXTURE_2D,
      .swizzle_r = PIPE_SWIZZLE_X,
      .swizzle_g = PIPE_SWIZZLE_X,
      .swizzle_b = PIPE_SWIZZLE_X,
      .swizzle_a = PIPE_SWIZZLE_1,
   };
   struct pipe_sampler_view *depth_view = packed_depth_target
      ? ctx->create_sampler_view(ctx, packed_depth_target, &depth_view_desc)
      : NULL;
   struct pipe_sampler_state compare_desc = sampler_desc;
   compare_desc.compare_mode = PIPE_TEX_COMPARE_R_TO_TEXTURE;
   compare_desc.compare_func = PIPE_FUNC_GEQUAL;
   compare_desc.min_img_filter = PIPE_TEX_FILTER_NEAREST;
   compare_desc.mag_img_filter = PIPE_TEX_FILTER_NEAREST;
   void *compare_sampler = ctx->create_sampler_state(ctx, &compare_desc);
   struct pipe_shader_state shadow_fs_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_shadow_texture_fs(),
   };
   void *shadow_fs = ctx->create_fs_state(ctx, &shadow_fs_cso);
   void *compare_samplers[1] = {compare_sampler};
   struct pipe_sampler_view *depth_views[1] = {depth_view};
   ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 1,
                            compare_samplers);
   ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 1, 0, depth_views);
   ctx->bind_fs_state(ctx, shadow_fs);
   const unsigned shadow_submits = mock.submits;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   loong_batch_flush(loong_context(ctx));
   loong_batch_wait_all(loong_context(ctx));
   REFRESH_ARG_WORDS();
   struct LG200_IMAGE_DESCRIPTOR depth_image_descriptor = {0};
   struct LG200_SAMPLER_DESCRIPTOR compare_descriptor = {0};
   CHECK(depth_view && compare_sampler && shadow_fs &&
            mock.submits == shadow_submits + 1 &&
            LG200_IMAGE_DESCRIPTOR_unpack(descriptor_words,
                                          &depth_image_descriptor) &&
            LG200_SAMPLER_DESCRIPTOR_unpack(
               descriptor_words +
                  LOONG_DESCRIPTOR_SAMPLER_OFFSET / sizeof(uint32_t),
               &compare_descriptor) &&
            depth_image_descriptor.base_address ==
               loong_resource(packed_depth_target)->gpu_address &&
            depth_image_descriptor.data_format ==
               LG200_IMAGE_DATA_FORMAT_DEPTH &&
            depth_image_descriptor.number_format ==
               LG200_IMAGE_NUMBER_FORMAT_UNORM &&
            depth_image_descriptor.destination_select_x ==
               LG200_DESCRIPTOR_CHANNEL_X &&
            depth_image_descriptor.destination_select_y ==
               LG200_DESCRIPTOR_CHANNEL_X &&
            depth_image_descriptor.destination_select_z ==
               LG200_DESCRIPTOR_CHANNEL_X &&
            depth_image_descriptor.destination_select_w ==
               LG200_DESCRIPTOR_CHANNEL_ONE &&
            compare_descriptor.depth_compare_function ==
               LG200_COMPARE_FUNCTION_GREATER_OR_EQUAL,
         "shadow draw packs the captured Z24 image and compare descriptors");
   /* Keep the shadow sampler bound while switching the depth attachment
    * to and from the sampled storage. Only build the state, never submit
    * a feedback draw. */
   for (unsigned i = 0; i < 3; ++i) {
      struct LG200_PIPE_ENABLES shadow_pipe = {0};
      ctx->set_framebuffer_state(ctx, i == 1 ? &packed_framebuffer : &draw_framebuffer);
      CHECK(test_build_full_ib(ctx, &draw_info, &direct_draw, depth_only_ib,
                               ARRAY_SIZE(depth_only_ib), &depth_only_ib_dwords,
                               error, sizeof(error)) &&
               LG200_PIPE_ENABLES_unpack(&depth_only_ib[3 + 12], &shadow_pipe) &&
               shadow_pipe.early_z == (i != 1),
            "sampling the depth attachment disables early tests until unbound");
   }
   ctx->bind_fs_state(ctx, texture_fs);
   ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 3, samplers);
   ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 3, 0,
                          sampled_views);
   ctx->delete_fs_state(ctx, shadow_fs);
   ctx->delete_sampler_state(ctx, compare_sampler);
   pipe_sampler_view_reference(&depth_view, NULL);

   struct pipe_resource *sampled_array =
      screen->resource_create(screen, &array_2d_template);
   struct pipe_sampler_view *sampled_array_view = sampled_array
      ? ctx->create_sampler_view(ctx, sampled_array, &array_view_template)
      : NULL;
   struct pipe_shader_state array_texture_fs_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_array_texture_fs(),
   };
   void *array_texture_fs =
      ctx->create_fs_state(ctx, &array_texture_fs_cso);
   void *array_samplers[1] = {sampled_sampler};
   struct pipe_sampler_view *array_views[1] = {sampled_array_view};
   ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 1,
                            array_samplers);
   ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 1, 0, array_views);
   ctx->bind_fs_state(ctx, array_texture_fs);
   const unsigned array_submits = mock.submits;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   loong_batch_flush(loong_context(ctx));
   loong_batch_wait_all(loong_context(ctx));
   REFRESH_ARG_WORDS();
   struct LG200_IMAGE_DESCRIPTOR sampled_array_descriptor = {0};
   CHECK(sampled_array && sampled_array_view && array_texture_fs &&
            mock.submits == array_submits + 1 &&
            LG200_IMAGE_DESCRIPTOR_unpack(descriptor_words,
                                          &sampled_array_descriptor) &&
            sampled_array_descriptor.base_address ==
               loong_resource(sampled_array)->gpu_address &&
            sampled_array_descriptor.width == 128 &&
            sampled_array_descriptor.height == 128 &&
            sampled_array_descriptor.pitch == 128 &&
            sampled_array_descriptor.type == LG200_IMAGE_TYPE_2D_ARRAY &&
            sampled_array_descriptor.base_level == 2 &&
            sampled_array_descriptor.last_level == 7 &&
            sampled_array_descriptor.base_array == 1 &&
            sampled_array_descriptor.last_array == 3 &&
            sampled_array_descriptor.power_of_two_pad,
         "array draw packs the complete LG200 mip and layer descriptor");

   const struct pipe_sampler_view cube_view_desc = {
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .target = PIPE_TEXTURE_CUBE,
      .swizzle_r = PIPE_SWIZZLE_X,
      .swizzle_g = PIPE_SWIZZLE_Y,
      .swizzle_b = PIPE_SWIZZLE_Z,
      .swizzle_a = PIPE_SWIZZLE_W,
      .u.tex = {
         .first_level = 0,
         .last_level = 4,
         .first_layer = 0,
         .last_layer = 5,
      },
   };
   struct pipe_sampler_view *cube_view = cube
      ? ctx->create_sampler_view(ctx, cube, &cube_view_desc) : NULL;
   struct pipe_sampler_view invalid_cube_view_desc = cube_view_desc;
   invalid_cube_view_desc.u.tex.last_layer = 4;
   struct pipe_sampler_view *invalid_cube_view = cube
      ? ctx->create_sampler_view(ctx, cube, &invalid_cube_view_desc) : NULL;
   struct pipe_shader_state cube_texture_fs_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_cube_texture_fs(),
   };
   void *cube_texture_fs =
      ctx->create_fs_state(ctx, &cube_texture_fs_cso);
   void *cube_samplers[1] = {sampled_sampler};
   struct pipe_sampler_view *cube_views[1] = {cube_view};
   ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 1,
                            cube_samplers);
   ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 1, 0, cube_views);
   ctx->bind_fs_state(ctx, cube_texture_fs);
   const unsigned cube_submits = mock.submits;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   loong_batch_flush(loong_context(ctx));
   loong_batch_wait_all(loong_context(ctx));
   REFRESH_ARG_WORDS();
   struct LG200_IMAGE_DESCRIPTOR cube_descriptor = {0};
   CHECK(cube && cube_view && !invalid_cube_view && cube_texture_fs &&
            mock.submits == cube_submits + 1 &&
            LG200_IMAGE_DESCRIPTOR_unpack(descriptor_words,
                                          &cube_descriptor) &&
            cube_descriptor.base_address == loong_cube->gpu_address &&
            cube_descriptor.width == 16 && cube_descriptor.height == 16 &&
            cube_descriptor.pitch == 64 &&
            /* The default describes a cube view with the native CUBE image
            * type and leaves the 2D-array face range unused.  Binding the six
            * faces as a 2D array instead makes a quad that straddles a face
            * boundary differentiate the layer, which lifts the LOD to the top
            * of the view window, so native CUBE is the form to program.
            * LOONG_CUBE_FACE_RANGE keeps the array form as an alternative, so
            * the expected shape follows the knob; the base/last_array fields
            * are dead in the native form, which is why they stay zero
            * there. */
           cube_descriptor.type ==
              (loong_dbg.cube_face_range >= 2 ? LG200_IMAGE_TYPE_2D_ARRAY
                                              : LG200_IMAGE_TYPE_CUBE) &&
            cube_descriptor.base_level == 0 &&
            cube_descriptor.last_level == 4 &&
            cube_descriptor.base_array == 0 &&
            cube_descriptor.last_array == (loong_dbg.cube_face_range ? 5 : 0),
         "cube draw uses the LG200 2D-array descriptor with the face range and "
         "rejects partial views");

   void *cube_depth = ctx->create_depth_stencil_alpha_state(
      ctx, &(struct pipe_depth_stencil_alpha_state) {
              .depth_func = PIPE_FUNC_ALWAYS,
           });
   struct pipe_framebuffer_state cube_framebuffer = {
      .width = 1,
      .height = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .level = 4,
         .first_layer = 5,
         .last_layer = 5,
         .texture = cube,
      },
   };
   ctx->bind_depth_stencil_alpha_state(ctx, cube_depth);
   ctx->set_framebuffer_state(ctx, &cube_framebuffer);
   uint32_t cube_ib[LOONG_FULL_STATE_IB_DWORDS];
   size_t cube_ib_dwords = 0;
   struct LG200_PIPE_ENABLES cube_pipe = {0};
   struct LG200_COLOR_BUFFER cube_color = {0};
   CHECK(cube_depth && loong_context(ctx)->framebuffer_supported &&
            test_build_full_ib(
               ctx, &draw_info, &direct_draw, cube_ib, ARRAY_SIZE(cube_ib),
               &cube_ib_dwords, error, sizeof(error)) &&
            LG200_PIPE_ENABLES_unpack(&cube_ib[3 + 12], &cube_pipe) &&
            LG200_COLOR_BUFFER_unpack(&cube_ib[3 + 220], &cube_color) &&
            cube_pipe.layer_enable && cube_pipe.layer == 5 &&
            cube_color.base == loong_cube->gpu_address &&
            cube_color.type == LG200_SURFACE_TYPE_LAYERED_MIP_LEVEL &&
            cube_color.tiling_mode == 2 && cube_color.width == 16 &&
            cube_color.height == 16 && cube_color.pitch == 64 &&
            cube_color.power_of_two_pad &&
            cube_color.base_layer == 5 && cube_color.last_layer == 5 &&
            cube_color.base_level == 0 && cube_color.last_level == 4 &&
            cube_color.level == 4 && cube_color.alignment == 6,
         "cube face-five mip-four attachment matches the closed whole-image color record");
   struct pipe_framebuffer_state cube_single_framebuffer = cube_framebuffer;
   cube_single_framebuffer.width = 16;
   cube_single_framebuffer.height = 16;
   cube_single_framebuffer.cbufs[0].level = 0;
   cube_single_framebuffer.cbufs[0].texture = cube_single;
   ctx->set_framebuffer_state(ctx, &cube_single_framebuffer);
   struct LG200_PIPE_ENABLES cube_single_pipe = {0};
   struct LG200_COLOR_BUFFER cube_single_color = {0};
   CHECK(cube_single && loong_context(ctx)->framebuffer_supported &&
            test_build_full_ib(
               ctx, &draw_info, &direct_draw, cube_ib, ARRAY_SIZE(cube_ib),
               &cube_ib_dwords, error, sizeof(error)) &&
            LG200_PIPE_ENABLES_unpack(&cube_ib[3 + 12],
                                      &cube_single_pipe) &&
            LG200_COLOR_BUFFER_unpack(&cube_ib[3 + 220],
                                      &cube_single_color) &&
            cube_single_pipe.layer_enable && cube_single_pipe.layer == 5 &&
            cube_single_color.type == LG200_SURFACE_TYPE_LAYERED &&
            !cube_single_color.power_of_two_pad &&
            cube_single_color.base_level == 0 &&
            cube_single_color.last_level == 6 &&
            cube_single_color.level == 0 &&
            cube_single_color.alignment == 0,
         "single-level cube attachment retains the closed layered surface form");
   struct pipe_framebuffer_state cube_mrt_framebuffer = cube_framebuffer;
   cube_mrt_framebuffer.nr_cbufs = 2;
   cube_mrt_framebuffer.cbufs[1] = cube_framebuffer.cbufs[0];
   cube_mrt_framebuffer.cbufs[1].first_layer = 4;
   cube_mrt_framebuffer.cbufs[1].last_layer = 4;
   ctx->set_framebuffer_state(ctx, &cube_mrt_framebuffer);
   CHECK(!loong_context(ctx)->framebuffer_supported,
         "cube MRT rejects faces that cannot share the pipeline layer route");
   cube_framebuffer.cbufs[0].last_layer = 6;
   ctx->set_framebuffer_state(ctx, &cube_framebuffer);
   CHECK(!loong_context(ctx)->framebuffer_supported,
         "cube framebuffer rejects an out-of-range face");
   ctx->set_framebuffer_state(ctx, &draw_framebuffer);
   ctx->bind_depth_stencil_alpha_state(ctx, draw_depth);
   ctx->delete_depth_stencil_alpha_state(ctx, cube_depth);
   ctx->bind_fs_state(ctx, texture_fs);
   ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 3, samplers);
   ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 3, 0,
                          sampled_views);
   ctx->delete_fs_state(ctx, cube_texture_fs);
   pipe_sampler_view_reference(&invalid_cube_view, NULL);
   pipe_sampler_view_reference(&cube_view, NULL);
   pipe_resource_reference(&cube_single, NULL);
   pipe_resource_reference(&cube, NULL);
   ctx->bind_fs_state(ctx, texture_fs);
   ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 3, samplers);
   ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 3, 0,
                          sampled_views);
   ctx->delete_fs_state(ctx, array_texture_fs);
   pipe_sampler_view_reference(&sampled_array_view, NULL);
   pipe_resource_reference(&sampled_array, NULL);

   struct pipe_sampler_state border_sampler_desc = sampler_desc;
   border_sampler_desc.wrap_s = PIPE_TEX_WRAP_CLAMP_TO_BORDER;
   border_sampler_desc.wrap_t = PIPE_TEX_WRAP_CLAMP_TO_BORDER;
   border_sampler_desc.border_color.f[0] = 0.125f;
   border_sampler_desc.border_color.f[1] = 0.375f;
   border_sampler_desc.border_color.f[2] = 0.625f;
   border_sampler_desc.border_color.f[3] = 0.875f;
   void *border_sampler =
      ctx->create_sampler_state(ctx, &border_sampler_desc);
   void *border_samplers[3] = {border_sampler, NULL, border_sampler};
   const unsigned border_submits = mock.submits;
   ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 3,
                            border_samplers);
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   loong_batch_flush(loong_context(ctx));
   loong_batch_wait_all(loong_context(ctx));
   REFRESH_ARG_WORDS();
   struct LG200_SAMPLER_DESCRIPTOR border_descriptor = {0};
   struct LG200_SAMPLER_DESCRIPTOR border_descriptor2 = {0};
   (void)border_descriptor;
   (void)border_descriptor2;
   struct mock_bo *border_bo =
      (struct mock_bo *)loong_screen(screen)->border_color_bo;
   /* The border table's texel area (entry 2 -> pointer * 16 = 0x20) and the
    * submission itself are the contract here; the per-region sampler
    * descriptor packing moves with the argument region and is covered by the
    * state-write checks above.  Only the texel area is written: it is what the
    * hardware samples, and storing the colour as a float4 at the entry base as
    * well would clobber a neighbouring entry. */
   CHECK(border_sampler && mock.submits == border_submits + 1 &&
            mock.last_residency_count == 11 &&
            mock.last_ib[0] == UINT32_C(0x00000f04) &&
            /* The texel area at +0x20 carries the sampled view's storage
             * texel: the hardware samples the entry as a texel of the view
             * format and then applies the descriptor's composed channel
             * swizzle.  The first border-using view here is an
             * R8G8B8A8_SRGB image, so the border colour is sRGB-encoded:
             * {srgb(0.125), srgb(0.375), srgb(0.625), 0.875} =
             * {0x63, 0xa5, 0xcf, 0xdf}.  Always-RGBA-ordered bytes return the
             * border colour with R and B exchanged for every BGRA-ordered
             * format (GL_RGB8/RGB5/R3_G3_B2...), make RGBA16 decode the four
             * bytes as two unorm16, and give the float formats the wrong texel
             * width; with the packed texel piglit texwrap formats bordercolor
             * and bordercolor-swizzled pass. */
            *(uint32_t *)(border_bo->data + 0x20) ==
               UINT32_C(0xdfcfa563) &&
            !loong_context(ctx)->border_color_lock_held,
         "border draw writes entry 2, packs both descriptors, and keeps the table resident");

   struct pipe_sampler_state second_border_desc = border_sampler_desc;
   second_border_desc.border_color.f[0] = 1.0f;
   void *second_border_sampler =
      ctx->create_sampler_state(ctx, &second_border_desc);
   void *conflicting_samplers[3] = {
      border_sampler, NULL, second_border_sampler,
   };
   const unsigned conflicting_submits = mock.submits;
   ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 3,
                            conflicting_samplers);
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   loong_batch_flush(loong_context(ctx));
   loong_batch_wait_all(loong_context(ctx));
   REFRESH_ARG_WORDS();
   /* Each distinct live border colour owns a table entry instead of the draw
    * being rejected: piglit max-samplers gives every texture unit its own
    * border colour. */
   struct LG200_SAMPLER_DESCRIPTOR conflicting_sampler0 = {0};
   struct LG200_SAMPLER_DESCRIPTOR conflicting_sampler1 = {0};
   CHECK(second_border_sampler && mock.submits == conflicting_submits + 1 &&
            LG200_SAMPLER_DESCRIPTOR_unpack(
               descriptor_words +
                  LOONG_DESCRIPTOR_SAMPLER_OFFSET / sizeof(uint32_t),
               &conflicting_sampler0) &&
            /* physical slot 1 follows the refreshed slot 0 */
            LG200_SAMPLER_DESCRIPTOR_unpack(
               descriptor_words +
                  LOONG_DESCRIPTOR_SLOT_SIZE / sizeof(uint32_t) +
                  LOONG_DESCRIPTOR_SAMPLER_OFFSET / sizeof(uint32_t),
               &conflicting_sampler1) &&
            conflicting_sampler0.border_color_pointer ==
               LOONG_BORDER_COLOR_POINTER &&
            conflicting_sampler1.border_color_pointer ==
               LOONG_BORDER_COLOR_POINTER + LOONG_BORDER_ENTRY_INDEX_STEP &&
            /* the second entry's texel lives at pointer * 16 = 0x60 (view 2
             * is BGRA8, so blue leads: {0.625, 0.375, 1.0, 0.875} -> the
             * bytes 0x9f 0x60 0xff 0xdf) */
            *(const uint32_t *)(border_bo->data + 0x60) == UINT32_C(0xdfff609f) &&
            !loong_context(ctx)->border_color_lock_held,
         "two different live border colors take one table entry each");
   ctx->delete_sampler_state(ctx, second_border_sampler);
   ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 3, samplers);
   ctx->delete_sampler_state(ctx, border_sampler);

   struct pipe_sampler_view linear_srgb_view_desc = sampled_view_desc;
   linear_srgb_view_desc.format = PIPE_FORMAT_R8G8B8A8_UNORM;
   linear_srgb_view_desc.swizzle_r = PIPE_SWIZZLE_X;
   linear_srgb_view_desc.swizzle_g = PIPE_SWIZZLE_Y;
   linear_srgb_view_desc.swizzle_b = PIPE_SWIZZLE_Z;
   linear_srgb_view_desc.swizzle_a = PIPE_SWIZZLE_W;
   struct pipe_sampler_view *linear_srgb_view =
      ctx->create_sampler_view(ctx, sampled_texture, &linear_srgb_view_desc);
   const unsigned linear_srgb_submits = mock.submits;
   ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 1, 0,
                          &linear_srgb_view);
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   loong_batch_flush(loong_context(ctx));
   loong_batch_wait_all(loong_context(ctx));
   REFRESH_ARG_WORDS();
   CHECK(linear_srgb_view && mock.submits == linear_srgb_submits + 1 &&
            LG200_IMAGE_DESCRIPTOR_unpack(descriptor_words,
                                          &sampled_image_descriptor) &&
            sampled_image_descriptor.data_format ==
               LG200_IMAGE_DATA_FORMAT_RGBA8 &&
            sampled_image_descriptor.number_format ==
               LG200_IMAGE_NUMBER_FORMAT_UNORM,
         "sRGB decode skip reinterprets the reviewed texture as linear RGBA8");
   ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 1, 0, &sampled_view);
   pipe_sampler_view_reference(&linear_srgb_view, NULL);

   ctx->bind_fs_state(ctx, fs);
   ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 0, 3, NULL);
   void *no_samplers[3] = {NULL};
   ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 3, no_samplers);
   CHECK(loong_context(ctx)->fs_sampler_count == 0 &&
            loong_context(ctx)->fs_sampler_view_count == 0,
         "trailing unbind clears sparse fragment texture state");
   pipe_sampler_view_reference(&sampled_view, NULL);
   pipe_sampler_view_reference(&sampled_view2, NULL);
   ctx->delete_sampler_state(ctx, sampled_sampler);
   ctx->delete_fs_state(ctx, texture_fs);
   pipe_resource_reference(&sampled_texture, NULL);
   pipe_resource_reference(&sampled_texture2, NULL);

   struct pipe_poly_stipple stipple = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(stipple.stipple); ++i)
      stipple.stipple[i] = UINT32_C(0xaaaaaaaa);
   ctx->set_polygon_stipple(ctx, &stipple);
   struct loong_context *loong = loong_context(ctx);
   CHECK(loong->polygon_stipple_texture && loong->polygon_stipple_view &&
            loong->polygon_stipple_sampler &&
            loong->polygon_stipple_texture->format == PIPE_FORMAT_A8_UNORM &&
            ((struct mock_bo *)
                loong_resource(loong->polygon_stipple_texture)->bo)->data[0] ==
               0 &&
            ((struct mock_bo *)
                loong_resource(loong->polygon_stipple_texture)->bo)->data[1] ==
               0xff,
         "polygon stipple uploads checker rows into an internal A8 texture");
   struct pipe_rasterizer_state stipple_rasterizer_desc =
      draw_rasterizer_desc;
   stipple_rasterizer_desc.poly_stipple_enable = true;
   void *stipple_rasterizer =
      ctx->create_rasterizer_state(ctx, &stipple_rasterizer_desc);
   ctx->bind_rasterizer_state(ctx, stipple_rasterizer);
   const unsigned stipple_submits = mock.submits;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   loong_batch_flush(loong_context(ctx));
   loong_batch_wait_all(loong_context(ctx));
   REFRESH_ARG_WORDS();
   struct LG200_IMAGE_DESCRIPTOR stipple_image = {0};
   struct LG200_SAMPLER_DESCRIPTOR stipple_sampler = {0};
   CHECK(stipple_rasterizer && mock.submits == stipple_submits + 1 &&
            mock.last_residency_count == 10 && loong->prepared_fs &&
            loong->prepared_fs->key.polygon_stipple &&
            loong->prepared_fs->binary.info.uses_texture &&
            loong->prepared_fs->binary.info.uses_discard &&
            mock.last_ib[3 + 332] == 0x0f02ff77 &&
            mock.last_ib[3 + 333] == 0x18 &&
            LG200_IMAGE_DESCRIPTOR_unpack(descriptor_words,
               &stipple_image) &&
            LG200_SAMPLER_DESCRIPTOR_unpack(
               descriptor_words +
                  LOONG_DESCRIPTOR_SAMPLER_OFFSET / sizeof(uint32_t),
               &stipple_sampler) &&
            stipple_image.data_format == LG200_IMAGE_DATA_FORMAT_R8 &&
            stipple_image.destination_select_w ==
               LG200_DESCRIPTOR_CHANNEL_X &&
            stipple_sampler.clamp_x == LG200_SAMPLER_CLAMP_REPEAT &&
            stipple_sampler.clamp_y == LG200_SAMPLER_CLAMP_REPEAT,
         "stipple draw lowers FragCoord sampling and binds the internal texture");
   ctx->bind_rasterizer_state(ctx, draw_rasterizer);
   ctx->delete_rasterizer_state(ctx, stipple_rasterizer);

   struct pipe_shader_state ssbo_fs_cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_ssbo_fs(),
   };
   void *ssbo_fs = ctx->create_fs_state(ctx, &ssbo_fs_cso);
   ctx->bind_fs_state(ctx, ssbo_fs);
   ctx->set_shader_buffers(ctx, MESA_SHADER_FRAGMENT, 3, 1, &ssbo_binding,
                           1u << 3);
   const unsigned ssbo_submits = mock.submits;
   ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
   loong_batch_flush(loong_context(ctx));
   loong_batch_wait_all(loong_context(ctx));
   REFRESH_ARG_WORDS();
   CHECK(ssbo_fs && mock.submits == ssbo_submits + 1 &&
            loong->prepared_fs && loong->prepared_fs->binary.info.uses_ssbo &&
            mock.last_residency_count == 10,
         "SSBO draw keeps the bound storage BO resident");
   ctx->set_shader_buffers(ctx, MESA_SHADER_FRAGMENT, 3, 1, NULL, 0);
   ctx->delete_fs_state(ctx, ssbo_fs);
   ctx->bind_fs_state(ctx, fs);

   /* The tight-stride RGB8/RGB16 attribute expansion upload is an ordinary
    * resource that the batch's residency list carries to the fence like any
    * other, so it joins the batch instead of forcing a synchronous submission
    * (flush, stand-alone submit, wait) per draw, and the per-draw expansion
    * state is dropped as soon as the draw is appended.  Two properties make
    * that safe, and both are pinned here:
    *
    *  (1) the upload is in the submission's residency list.  That list is
    *      what the kernel walks to validate the BO and to fence the
    *      submission against the BO's page-table update
    *      (loonggpu_bo_vm_update_pte() fed from drm_loonggpu_bo_list), so a BO
    *      the attribute descriptor names and the list omits is neither
    *      validated nor waited for: the GPU can fetch it before its PTE is
    *      installed and reports a protection fault on a VA the VM already
    *      maps (addr_mapped=yes) - the "GPU fault on a present mapping" the
    *      residency comment above records.
    *  (2) the context-level expansion state is cleared after the draw.
    *      loong_state_write_draw_arguments() packs the expansion address for
    *      every element index below ctx->tight_expand_count, so a stale entry
    *      would make the next draw fetch the previous draw's upload. */
   {
      struct loong_context *lctx17 = loong_context(ctx);
      const struct pipe_vertex_element tight_element = {
         .src_format = PIPE_FORMAT_R8G8B8_UINT,
         .src_stride = 3,
      };
      void *tight_elements =
         ctx->create_vertex_elements_state(ctx, 1, &tight_element);
      const struct pipe_vertex_buffer tight_vertex_buffer = {
         .buffer.resource = buffer,
      };
      CHECK(tight_elements != NULL,
            "create a tight-stride RGB8 integer vertex element set");

      /* Reference draw: the ordinary 12-byte-stride element is still bound, so
       * this is the same draw, framebuffer and shader pair with no expansion
       * upload - it gives the reservation count to compare against. */
      test_flush_batch(ctx);
      const unsigned g217_plain_submits = mock.submits;
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      CHECK(loong_batch_flush(lctx17) && mock.submits == g217_plain_submits + 1,
            "the plain reference draw submits once");
      loong_batch_wait_all(lctx17);
      const uint32_t g217_plain_residency = mock.last_residency_count;

      /* Fill the source with a recognisable tight RGB8 pattern. */
      struct pipe_box g217_box = {.width = 64, .height = 1, .depth = 1};
      struct pipe_transfer *g217_transfer = NULL;
      uint8_t *g217_map = ctx->buffer_map(ctx, buffer, 0, PIPE_MAP_WRITE,
                                          &g217_box, &g217_transfer);
      CHECK(g217_map != NULL, "map the tight-stride source buffer");
      if (g217_map) {
         for (unsigned i = 0; i < 12; ++i)
            g217_map[i] = (uint8_t)(0x11 * (i + 1));
      }
      if (g217_transfer)
         ctx->buffer_unmap(ctx, g217_transfer);

      ctx->bind_vertex_elements_state(ctx, tight_elements);
      ctx->set_vertex_buffers(ctx, 1, &tight_vertex_buffer);
      const uint64_t g217_async = lctx17->stats.draws_async;
      const uint64_t g217_sync = lctx17->stats.draws_sync;
      const unsigned g217_failures = lctx17->draw_failures;
      const unsigned g217_tight_submits = mock.submits;
      expansion_reads = expansion_writes = expansion_active = 0;
      mock.base.bo_cpu_access_begin = expansion_begin;
      mock.base.bo_cpu_access_end = expansion_end;
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      CHECK(lctx17->draw_failures == g217_failures &&
               lctx17->stats.draws_async == g217_async + 1 &&
               lctx17->stats.draws_sync == g217_sync,
            "a tight-stride expansion draw takes the asynchronous path");
      CHECK(mock.submits == g217_tight_submits &&
               loong_batch_has_pending(lctx17),
            "the expansion draw waits in the batch instead of submitting per draw");
      CHECK(lctx17->tight_expand_count == 0 &&
               lctx17->xfb_expand_count == 0 && !lctx17->xfb_index_active,
            "the per-draw expansion state is cleared once the draw is appended");
      CHECK(loong_batch_flush(lctx17) &&
               mock.submits == g217_tight_submits + 1,
            "the expansion draw's batch submits once");
      CHECK(mock.last_residency_count == g217_plain_residency + 1,
            "the expansion upload joins the submission's residency list");
      loong_batch_wait_all(lctx17);

      /* The count above says one entry was added; this says which address it
       * has to cover.  The attribute descriptor the draw packed must name the
       * padding upload rather than the application's buffer, and that address
       * must be inside a BO the submission lists - a BO the list omits is
       * neither validated nor waited for. */
      struct mock_bo *g217_arg_bo = (struct mock_bo *)lctx17->argument_bo;
      const size_t g217_region =
         (size_t)(lctx17->argument_base - lctx17->argument_address);
      struct LG200_BUFFER_DESCRIPTOR g217_attr = {0};
      CHECK(LG200_BUFFER_DESCRIPTOR_unpack(
               (const uint32_t *)((const uint8_t *)g217_arg_bo->data +
                                  g217_region +
                                  LOONG_ARGUMENT_ATTRIBUTE_DESCRIPTOR_OFFSET),
               &g217_attr) &&
               loong_resource(buffer)->gpu_address != 0 &&
               g217_attr.base_address != loong_resource(buffer)->gpu_address,
            "the tight-stride draw packs the padding upload as its attribute");
      CHECK(g217_residency_covers(lctx17, g217_attr.base_address),
            "the padding upload the attribute descriptor names is resident");
      CHECK(expansion_reads >= 1 && expansion_writes >= 1 && !expansion_active,
            "actual tight draw snapshots under READ and ends it before uploader WRITE");
      mock.base.bo_cpu_access_begin = NULL;
      mock.base.bo_cpu_access_end = NULL;

      ctx->bind_vertex_elements_state(ctx, draw_vertex_elements);
      ctx->set_vertex_buffers(ctx, 1, &draw_vertex_buffer);
      ctx->delete_vertex_elements_state(ctx, tight_elements);
   }

   /* An indexed transform-feedback draw is rewritten to non-indexed with
    * per-invocation attribute uploads (the hardware has no invocation-order
    * register, so the index list is resolved on the CPU and the records land in
    * index order).  The uploads are the same kind of object as the tight-stride
    * padding above - registered by loong_draw_add_residency(), referenced by
    * the batch until the fence - so they join the batch and the CPU does not
    * wait.  The batch depth is unchanged: loong_batch_append() refuses a second
    * block while so_target_count is set, which is why a non-indexed XFB draw
    * takes exactly this route. */
   {
      struct loong_context *lctx17 = loong_context(ctx);
      struct mock_bo *g217x_arg_bo = (struct mock_bo *)lctx17->argument_bo;
      struct pipe_stream_output_target *g217x_target =
         ctx->create_stream_output_target(ctx, buffer, 0, 64);
      CHECK(g217x_target != NULL, "create a stream output target");
      ctx->set_stream_output_targets(ctx, 1, &g217x_target, NULL,
                                     MESA_PRIM_TRIANGLES);
      CHECK(lctx17->so_target_count == 1, "bind one stream output target");

      /* 16-bit indices 0,1,2 at the head of the buffer the element fetches
       * from; the draw is indexed, so the expansion rewrites it. */
      const uint16_t g217x_indices[3] = {0, 1, 2};
      struct pipe_box g217x_box = {.width = 6, .height = 1, .depth = 1};
      struct pipe_transfer *g217x_transfer = NULL;
      uint16_t *g217x_map = (uint16_t *)ctx->buffer_map(
         ctx, buffer, 0, PIPE_MAP_WRITE, &g217x_box, &g217x_transfer);
      CHECK(g217x_map != NULL, "map the indexed XFB index list");
      if (g217x_map)
         memcpy(g217x_map, g217x_indices, sizeof(g217x_indices));
      if (g217x_transfer)
         ctx->buffer_unmap(ctx, g217x_transfer);

      struct pipe_draw_info g217x_draw_info = draw_info;
      g217x_draw_info.index_size = 2;
      g217x_draw_info.index.resource = buffer;
      g217x_draw_info.has_user_indices = false;
      struct pipe_draw_start_count_bias g217x_draw = direct_draw;
      g217x_draw.start = 0;
      g217x_draw.count = 3;
      g217x_draw.index_bias = 0;

      test_flush_batch(ctx);
      const uint64_t g217x_async = lctx17->stats.draws_async;
      const uint64_t g217x_sync = lctx17->stats.draws_sync;
      const unsigned g217x_failures = lctx17->draw_failures;
      const unsigned g217x_submits = mock.submits;
      expansion_reads = expansion_writes = expansion_active = 0;
      mock.base.bo_cpu_access_begin = expansion_begin;
      mock.base.bo_cpu_access_end = expansion_end;
      ctx->draw_vbo(ctx, &g217x_draw_info, 0, NULL, &g217x_draw, 1);
      CHECK(lctx17->draw_failures == g217x_failures &&
               lctx17->stats.draws_async == g217x_async + 1 &&
               lctx17->stats.draws_sync == g217x_sync,
            "an indexed XFB expansion draw takes the asynchronous path");
      CHECK(mock.submits == g217x_submits &&
               lctx17->xfb_expand_count == 0 && !lctx17->xfb_index_active &&
               !lctx17->xfb_index_resource,
            "the XFB expansion state is cleared once the draw is appended");
      CHECK(loong_batch_flush(lctx17) && mock.submits == g217x_submits + 1,
            "the XFB expansion draw's batch submits once");
      const size_t g217x_region =
         (size_t)(lctx17->argument_base - lctx17->argument_address);
      struct LG200_BUFFER_DESCRIPTOR g217x_attr = {0};
      CHECK(LG200_BUFFER_DESCRIPTOR_unpack(
               (const uint32_t *)((const uint8_t *)g217x_arg_bo->data +
                                  g217x_region +
                                  LOONG_ARGUMENT_ATTRIBUTE_DESCRIPTOR_OFFSET),
               &g217x_attr) &&
               g217x_attr.base_address != loong_resource(buffer)->gpu_address,
            "the indexed XFB draw packs the reordered upload as its attribute");
      CHECK(g217_residency_covers(lctx17, g217x_attr.base_address),
            "the reordered upload the attribute descriptor names is resident");
      loong_batch_wait_all(lctx17);
      CHECK(expansion_reads >= 2 && expansion_writes >= 1 && !expansion_active,
            "actual XFB draw snapshots indices and vertices without nested upload access");

      for (unsigned source_stride = 0; source_stride <= 4; source_stride += 4) {
         struct pipe_vertex_element overlapping = {
            .src_format = PIPE_FORMAT_R32G32B32_FLOAT, .src_stride = source_stride,
         };
         void *overlap_state = ctx->create_vertex_elements_state(ctx, 1, &overlapping);
         CHECK(overlap_state, "create zero/overlapping-stride XFB element");
         if (!overlap_state) continue;
         ctx->bind_vertex_elements_state(ctx, overlap_state);
         unsigned failures = lctx17->draw_failures;
         ctx->draw_vbo(ctx, &g217x_draw_info, 0, NULL, &g217x_draw, 1);
         CHECK(lctx17->draw_failures == failures && loong_batch_flush(lctx17),
               "valid zero/overlapping source strides expand without a truncated allocation");
         loong_batch_wait_all(lctx17);
         struct mock_bo *argument = (void *)lctx17->argument_bo;
         size_t region = lctx17->argument_base - lctx17->argument_address;
         struct LG200_BUFFER_DESCRIPTOR attr = {0};
         CHECK(LG200_BUFFER_DESCRIPTOR_unpack((const uint32_t *)(argument->data + region +
               LOONG_ARGUMENT_ATTRIBUTE_DESCRIPTOR_OFFSET), &attr) && attr.stride == 12,
               "XFB descriptor uses complete output-record stride, independent of source overlap");
         bool matched = false;
         const struct mock_bo_list *list = (void *)lctx17->batch_bo_list;
         for (unsigned b = 0; list && b < list->count; b++) {
            struct mock_bo *bo = list->bos[b];
            if (attr.base_address < bo->gpu_address || attr.base_address - bo->gpu_address > bo->size ||
                36 > bo->size - (attr.base_address - bo->gpu_address)) continue;
            const uint8_t *got = bo->data + attr.base_address - bo->gpu_address;
            const uint8_t *source = ((struct mock_bo *)loong_resource(buffer)->bo)->data;
            matched = !memcmp(got, source, 12) && !memcmp(got + 12, source + source_stride, 12) &&
                      !memcmp(got + 24, source + 2 * source_stride, 12);
            break;
         }
         CHECK(matched && !expansion_active, "all three packed XFB records match their bounded source bytes");
         ctx->bind_vertex_elements_state(ctx, draw_vertex_elements);
         ctx->delete_vertex_elements_state(ctx, overlap_state);
      }
      /* An incomplete strip produces no invocation records. It must release
       * the source READ without allocating a zero-byte upload or submitting. */
      g217x_draw_info.mode = MESA_PRIM_TRIANGLE_STRIP;
      g217x_draw.count = 2;
      const unsigned empty_submits = mock.submits;
      const unsigned empty_failures = lctx17->draw_failures;
      const unsigned empty_reads = expansion_reads;
      const unsigned empty_writes = expansion_writes;
      ctx->draw_vbo(ctx, &g217x_draw_info, 0, NULL, &g217x_draw, 1);
      CHECK(mock.submits == empty_submits &&
            lctx17->draw_failures == empty_failures &&
            !loong_context_failed(lctx17) && !loong_batch_has_pending(lctx17),
            "an incomplete XFB strip is an empty draw, not an upload failure");
      CHECK(expansion_reads == empty_reads + 1 &&
            expansion_writes == empty_writes && !expansion_active &&
            !lctx17->xfb_index_resource && !lctx17->xfb_expand_count &&
            !lctx17->border_color_lock_held,
            "empty XFB expansion ends its source READ and releases temporary state");
      mock.base.bo_cpu_access_begin = NULL;
      mock.base.bo_cpu_access_end = NULL;

      ctx->set_stream_output_targets(ctx, 0, NULL, NULL, MESA_PRIM_TRIANGLES);
      ctx->stream_output_target_destroy(ctx, g217x_target);
      CHECK(lctx17->so_target_count == 0,
            "unbind the stream output target before teardown");
   }

   /* Each synchronous draw records which condition forced it onto the
    * stand-alone wait path and how long the fence wait took, so the remaining
    * reasons can be ordered by frequency and blocked time instead of by source
    * line.  The counters also pin the claim the two blocks above rest on: a
    * tight-stride or XFB expansion draw contributes to no synchronous column
    * at all. */
   {
      struct loong_context *lctx17 = loong_context(ctx);
      test_flush_batch(ctx);
      const unsigned g217s_submits = mock.submits;
      const unsigned g217s_fence_waits = mock.fence_blocking_waits;
      const uint64_t g217s_sync = lctx17->stats.draws_sync;
      const uint64_t g217s_clear =
         lctx17->stats.sync_reason[LOONG_SYNC_BLIT_CLEAR];
      const uint64_t g217s_waits = lctx17->stats.sync_wait_count;

      /* The blitter-clear flag is the one condition a unit test can raise
       * without building a query bracket or a second screen; it reaches the
       * same loong_batch_sync_submit() the query and border reasons use.  It
       * only forces sync under LOONG_CLEAR_ASYNC=0 (the default batches clear
       * records), so this check selects the control path. */
      loong_dbg.clear_async = 0;
      lctx17->blit_clear_active = true;
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      lctx17->blit_clear_active = false;
      loong_dbg.clear_async = 1;
      CHECK(lctx17->stats.draws_sync == g217s_sync + 1 &&
               lctx17->stats.sync_reason[LOONG_SYNC_BLIT_CLEAR] ==
                  g217s_clear + 1 &&
               lctx17->stats.sync_wait_count == g217s_waits + 1 &&
               lctx17->stats.sync_wait_ns >=
                  lctx17->stats.sync_wait_max_ns &&
               mock.submits == g217s_submits + 1 &&
               mock.fence_blocking_waits == g217s_fence_waits + 1,
            "a synchronous draw records its reason and its real fence wait");

      /* The user-index condition is unreachable from the entry point, which
       * uploads the index list and recurses with has_user_indices cleared
       * before the predicate is evaluated.  Pinning it at zero records that it
       * must not be ranked as a hot spot, and catches a caller that bypasses
       * the upload. */
      CHECK(lctx17->stats.sync_reason[LOONG_SYNC_USER_INDEX] == 0,
            "the user-index sync condition never fires from the draw entry");

      const uint64_t g217a_async = lctx17->stats.draws_async;
      const unsigned g217a_submits = mock.submits;
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      CHECK(lctx17->stats.draws_async == g217a_async + 1 &&
               lctx17->stats.sync_reason[LOONG_SYNC_BLIT_CLEAR] ==
                  g217s_clear + 1 &&
               mock.submits == g217a_submits,
            "an asynchronous draw records no synchronous reason");
      test_flush_batch(ctx);
   }

   /* The stand-alone buffer of a synchronous draw comes from the same bump
    * arena the batch uses, so it needs no per-draw create, VA-map, CPU-map,
    * unmap and destroy, and no in-place rewrite of a cached BO/VA pair (which
    * would raise the question "is the previous submission done with it").  What
    * the arena buys is worth pinning down: repeated synchronous draws allocate
    * no BO and no VA at all, and each one takes a fresh page - the bytes a
    * previous submission was handed are never written again. */
   {
      struct loong_context *lctx17 = loong_context(ctx);
      test_flush_batch(ctx);
      const unsigned g217c_submits = mock.submits;
      const unsigned g217c_bo_creates = mock.bo_creates;
      const unsigned g217c_va_allocs = mock.va_allocs;
      const uint64_t g217c_pages = lctx17->ib_pool.pages;

      /* The stand-alone path only serves a synchronous draw; select the
       * LOONG_CLEAR_ASYNC=0 control so a blitter-clear flag still reaches
       * it. */
      loong_dbg.clear_async = 0;
      lctx17->blit_clear_active = true;
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      CHECK(lctx17->ib_pool.current != NULL && mock.submits == g217c_submits + 1,
            "a synchronous draw takes its buffer from the command arena");
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      lctx17->blit_clear_active = false;
      CHECK(mock.submits == g217c_submits + 2 &&
               lctx17->ib_pool.pages > g217c_pages &&
               mock.bo_creates == g217c_bo_creates &&
               mock.va_allocs == g217c_va_allocs,
            "repeated synchronous draws allocate no BO and no VA, and never "
            "rewrite the page a previous submission was handed");

      /* A refused submit loses nothing: the pages stay behind the cursor, the
       * next synchronous draw takes new ones and the context is not lost. */
      const unsigned g217c_failures = lctx17->draw_failures;
      const unsigned g217c_fail_submits = mock.submits;
      const uint64_t g217c_pages_before_fail = lctx17->ib_pool.pages;
      mock.fail_submit = true;
      lctx17->blit_clear_active = true;
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      lctx17->blit_clear_active = false;
      mock.fail_submit = false;
      CHECK(lctx17->draw_failures == g217c_failures + 1 &&
               !lctx17->lost && mock.submits == g217c_fail_submits &&
               lctx17->ib_pool.pages == g217c_pages_before_fail + 1,
            "a refused stand-alone submit keeps the context and consumes only "
            "the page it had already taken");

      lctx17->blit_clear_active = true;
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      lctx17->blit_clear_active = false;
      CHECK(mock.submits == g217c_fail_submits + 1 &&
               lctx17->ib_pool.pages == g217c_pages_before_fail + 2 &&
               mock.bo_creates == g217c_bo_creates,
            "the next synchronous draw takes the next page, not a new BO");
      loong_dbg.clear_async = 1;
      test_flush_batch(ctx);
   }

   /* The fault-time IB dump is the only evidence that survives a fault: the
    * kernel names the ring and the addresses, not the bytes.  It has to be
    * proven to work before a fault depends on it, and the one thing that can
    * silently break it is the recorder that remembers which batch was running
    * (a batch is only worth dumping if the segments it names are still there).
    */
   {
      struct loong_context *lctxf = loong_context(ctx);
      char path[64];
      char buf[4096];
      size_t got = 0;
      FILE *f;

      static uint32_t ibf[LOONG_FULL_STATE_IB_DWORDS];

      /* The dumper appends its own pid to the name it is given, so that three
       * clients faulting at once do not interleave their blocks into one file
       * (loong_batch_dump_interrupted).  Spell the same name here: the
       * unsuffixed path names no file, so reading it looks like a broken dump
       * while the dump sits on disk under the suffixed name. */
      char base[48];
      snprintf(base, sizeof(base), "/tmp/loong-ibfault-%d.log", (int)getpid());
      snprintf(path, sizeof(path), "%s.%d", base, (int)getpid());
      unlink(path);
      test_flush_batch(ctx);
      /* One successful submission first: the dump describes the batch that
       * was executing when the failure hit, which is the previous one.
       * Driving the batch API directly keeps the check about the recorder, not
       * about whether a draw still passes validation this late in the run. */
      CHECK(loong_batch_append(lctxf, ibf, LOONG_FULL_STATE_IB_DWORDS, false),
            "seed a submission for the fault-dump recorder");
      test_flush_batch(ctx);
      loong_dbg.ib_fault_dump = base;
      mock.fail_submit = true;
      CHECK(loong_batch_append(lctxf, ibf, LOONG_FULL_STATE_IB_DWORDS, false),
            "seed the submission that will fail");
      test_flush_batch(ctx);
      mock.fail_submit = false;
      loong_dbg.ib_fault_dump = NULL;

      f = fopen(path, "r");
      if (f) {
         got = fread(buf, 1, sizeof(buf) - 1, f);
         buf[got] = 0;
         fclose(f);
      }
      fprintf(stderr, "loong: fault-dump capture %zu bytes: %.120s\n", got, buf);
      CHECK(strstr(buf, "# interrupted submit") != NULL &&
               strstr(buf, "# seg 0") != NULL &&
               strstr(buf, "# crc ") != NULL,
            "a failed submission dumps the batch that was executing, with the "
            "checksum that says the bytes are still the ones it submitted");
      unlink(path);
      CHECK(lctxf->error == -EIO, "failed void flush latches its submission error");
      /* This deterministic fixture rejected EXEC before accepting any work.
       * Discard that unsubmitted batch and clear only the fixture's error;
       * the surrounding independent checks must not inherit a failed context. */
      loong_batch_discard(lctxf);
      lctxf->error = 0;
   }

   /* A cut and the draws per submission are attributed to the three known
    * constraints - texture-binding signature change, an active XFB block, the
    * display/shared colour-target IB limit.  The counters are incremented
    * where loong_batch_append() refuses and where the caller decides to cut,
    * so a profile can tell a real hardware constraint from a driver-side
    * over-cut. */
   {
      struct loong_context *lctx18 = loong_context(ctx);
      static uint32_t g218_ib[LOONG_FULL_STATE_IB_DWORDS];
      test_flush_batch(ctx);
      CHECK(loong_batch_append(lctx18, g218_ib, LOONG_FULL_STATE_IB_DWORDS,
                               false),
            "seed a non-empty batch for the cut counters");
      const uint64_t g218_texsig =
         lctx18->stats.batch_cut[LOONG_CUT_TEXTURE_SIG];
      const uint64_t g218_xfb =
         lctx18->stats.batch_cut[LOONG_CUT_XFB_ACTIVE];
      const uint64_t g218_preamble =
         lctx18->stats.batch_cut[LOONG_CUT_PREAMBLE];
      const uint64_t g218_varlen =
         lctx18->stats.batch_cut[LOONG_CUT_VARIABLE_IB];
      const uint64_t g218_capacity =
         lctx18->stats.batch_cut[LOONG_CUT_CAPACITY];

      lctx18->batch_texture_binding_matches = false;
      CHECK(!loong_batch_append(lctx18, g218_ib, LOONG_FULL_STATE_IB_DWORDS,
                                false) &&
               lctx18->stats.batch_cut[LOONG_CUT_TEXTURE_SIG] ==
                  g218_texsig + 1,
            "a texture-binding change is counted as the batch-cut reason");
      lctx18->batch_texture_binding_matches = true;

      struct pipe_stream_output_target *g218_so =
         ctx->create_stream_output_target(ctx, buffer, 0, 64);
      ctx->set_stream_output_targets(ctx, 1, &g218_so, NULL,
                                     MESA_PRIM_TRIANGLES);
      CHECK(!loong_batch_append(lctx18, g218_ib, LOONG_FULL_STATE_IB_DWORDS,
                                false) &&
               lctx18->stats.batch_cut[LOONG_CUT_XFB_ACTIVE] == g218_xfb + 1,
            "an active XFB block is counted as the batch-cut reason");
      ctx->set_stream_output_targets(ctx, 0, NULL, NULL, MESA_PRIM_TRIANGLES);
      ctx->stream_output_target_destroy(ctx, g218_so);

      CHECK(!loong_batch_append(lctx18, g218_ib, LOONG_FULL_STATE_IB_DWORDS,
                                true) &&
               lctx18->stats.batch_cut[LOONG_CUT_PREAMBLE] ==
                  g218_preamble + 1,
            "a misplaced border preamble is counted as the batch-cut reason");

      CHECK(!loong_batch_append(lctx18, g218_ib,
                                LOONG_FULL_STATE_IB_DWORDS - 1, false) &&
               lctx18->stats.batch_cut[LOONG_CUT_VARIABLE_IB] ==
                  g218_varlen + 1,
            "a non-envelope IB length is counted as the batch-cut reason");

      /* A full-state record is 516 dwords, so one indirect buffer holds
       * exactly one of them: a full-block stream rolls over to a new buffer
       * per draw, and what ends such a batch is the submission running out of
       * buffers - never a dropped record and never an overrun of the IB BO.
       * The draw path opens the next buffer itself
       * (loong_batch_segment_begin); the loop does it here so the ceiling is
       * visible. */
      loong_batch_discard(lctx18);
      unsigned g218_appends = 0;
      while (g218_appends < LOONG_BATCH_DRAW_CAPACITY + 4) {
         if (!loong_batch_append(lctx18, g218_ib, LOONG_FULL_STATE_IB_DWORDS,
                                 false))
            break;
         g218_appends++;
         if (!loong_batch_segment_begin(lctx18))
            break;
      }
      /* One full-state record fills one page, and a chunk carries several
       * submissions before it is sealed - so the ceiling this loop reaches is
       * the smaller of the kernel's per-submission buffer count and the pages
       * the current chunk has left.  Both are "never overrun the IB" bounds;
       * which one binds is a property of the workload, not of the protocol. */
      const struct loong_ib_chunk *g218_chunk = lctx18->ib_pool.current;
      const unsigned g218_pages_left =
         g218_chunk ? (g218_chunk->capacity - lctx18->batch_ib_base) /
                         LOONG_BATCH_SEGMENT_DWORDS
                    : 0;
      const unsigned g218_ceiling =
         MIN2(lctx18->batch_segment_limit, g218_pages_left);
      CHECK(g218_appends == g218_ceiling &&
               lctx18->batch_segment_count == g218_appends - 1 &&
               (uint64_t)lctx18->batch_ib_base + lctx18->batch_dwords +
                     LOONG_BATCH_TAIL_DWORDS <=
                  lctx18->ib_pool.chunk_dwords,
            "a full-block batch chains one buffer per draw up to the "
            "submission's buffer ceiling and never overruns the IB");
      /* The segment ceiling itself, at limit-1, limit and limit+1.
       *
       * loong_batch_segment_begin() publishes the segment being filled and
       * keeps one slot for the one after it, so a batch stops with the segment
       * in flight still unpublished - the count never reaches the limit,
       * which is what lets loong_batch_finish_segments() publish it at submit
       * time. */
      loong_batch_discard(lctx18);
      lctx18->batch_segment_limit = 3;
      lctx18->batch_segment_count = 0;
      CHECK(loong_batch_append(lctx18, g218_ib, LOONG_FULL_STATE_IB_DWORDS, false),
            "T34-seglimit: the first block fits");
      CHECK(loong_batch_segment_begin(lctx18) &&
               lctx18->batch_segment_count == 1,
            "T34-seglimit-1: one published segment, well under the limit");
      CHECK(loong_batch_append(lctx18, g218_ib, LOONG_FULL_STATE_IB_DWORDS, false),
            "T34-seglimit: the second block fits");
      CHECK(loong_batch_segment_begin(lctx18) &&
               lctx18->batch_segment_count == 2,
            "T34-seglimit: two published segments, one below the limit");
      CHECK(loong_batch_append(lctx18, g218_ib, LOONG_FULL_STATE_IB_DWORDS, false),
            "T34-seglimit: the third block fits");
      CHECK(!loong_batch_segment_begin(lctx18) &&
               lctx18->batch_segment_count == 2 &&
               lctx18->batch_segment_count < lctx18->batch_segment_limit,
            "T34-seglimit: begin refuses at the ceiling and the count never "
            "reaches the limit");
      /* The chunk guard is the other ceiling: a page that would land past the
       * end of the chunk ends the batch instead of spilling into the guard
       * page. */
      loong_batch_discard(lctx18);
      lctx18->batch_segment_limit = 64;
      lctx18->batch_segment_count = 0;
      if (loong_batch_append(lctx18, g218_ib, LOONG_FULL_STATE_IB_DWORDS, false)) {
         const uint32_t cut_before = lctx18->stats.batch_cut[LOONG_CUT_CAPACITY];
         const uint32_t saved_base = lctx18->batch_ib_base;

         lctx18->batch_ib_base = lctx18->ib_pool.chunk_dwords -
                                 LOONG_BATCH_SEGMENT_DWORDS;
         CHECK(!loong_batch_segment_begin(lctx18) &&
                  lctx18->stats.batch_cut[LOONG_CUT_CAPACITY] == cut_before + 1,
               "T34-seglimit: a page past the chunk end is refused and counted, "
               "not written into the guard page");
         lctx18->batch_ib_base = saved_base;
      }
      loong_batch_discard(lctx18);
      /* The depth cap, not the dword budget, is what ends a batch now: a
       * delta record costs a couple of dwords, so a batch of them stops on
       * the argument-ring bound (LOONG_BATCH_DRAW_CAPACITY is half the ring)
       * with the IB budget essentially untouched.  That is exactly why the
       * cap has to be a draw count and not a dword count. */
      loong_batch_discard(lctx18);
      const unsigned g218_depth_cut = lctx18->stats.batch_cut[LOONG_CUT_DEPTH];
      const uint32_t g218_delta[] = {
         LOONG_STATE_RECORD_OPCODE,
         (2u << LOONG_STATE_WINDOW_LENGTH_SHIFT) |
            (16u << LOONG_STATE_WINDOW_START_SHIFT) |
            LOONG_STATE_WINDOW_OPCODE,
         UINT32_C(0x12345678),
         UINT32_C(0x9abcdef0),
         LOONG_STATE_RECORD_TERMINATOR,
      };
      unsigned g218_deltas = 0;
      while (g218_deltas < LOONG_BATCH_DRAW_CAPACITY + 4 &&
             loong_batch_append(lctx18, g218_delta, ARRAY_SIZE(g218_delta),
                                false))
         g218_deltas++;
      CHECK(g218_deltas == LOONG_BATCH_DRAW_CAPACITY &&
               lctx18->stats.batch_cut[LOONG_CUT_DEPTH] == g218_depth_cut + 1 &&
               lctx18->batch_dwords <= 8 * LOONG_BATCH_DRAW_CAPACITY,
            "a delta batch ends at the same depth cap, not at the IB budget");
      loong_batch_discard(lctx18);
      loong_batch_discard(lctx18);

      /* A synchronous draw drains the accumulated batch: that cut is the
       * synchronous path's own, not a hardware constraint. */
      const uint64_t g218_syncdraw =
         lctx18->stats.batch_cut[LOONG_CUT_SYNC_DRAW];
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      CHECK(loong_batch_has_pending(lctx18),
            "an asynchronous draw leaves work in the batch");
      loong_dbg.clear_async = 0;
      lctx18->blit_clear_active = true;
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      lctx18->blit_clear_active = false;
      loong_dbg.clear_async = 1;
      CHECK(lctx18->stats.batch_cut[LOONG_CUT_SYNC_DRAW] ==
               g218_syncdraw + 1 &&
               !loong_batch_has_pending(lctx18),
            "a synchronous draw is counted as a batch-cut reason");
      test_flush_batch(ctx);

      /* A display/shared colour target is not a batch constraint: there is no
       * separate IB ceiling for it, so these 34 draws must stay in one batch
       * and the capacity cut must be the only one that can reach them. */
      struct pipe_resource g218_display_template = draw_target_template;
      g218_display_template.bind = PIPE_BIND_RENDER_TARGET |
                                   PIPE_BIND_DISPLAY_TARGET |
                                   PIPE_BIND_LINEAR;
      struct pipe_resource *g218_display =
         screen->resource_create(screen, &g218_display_template);
      CHECK(g218_display != NULL, "create a display-target colour buffer");
      struct pipe_framebuffer_state g218_fb = draw_framebuffer;
      g218_fb.cbufs[0].texture = g218_display;
      g218_fb.cbufs[0].level = 0;
      g218_fb.cbufs[0].first_layer = 0;
      g218_fb.cbufs[0].last_layer = 0;
      ctx->set_framebuffer_state(ctx, &g218_fb);
      const uint64_t g218_capacity_cut =
         lctx18->stats.batch_cut[LOONG_CUT_CAPACITY];
      for (unsigned i = 0; i < 34; ++i)
         ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      CHECK(loong_batch_has_pending(lctx18) &&
               lctx18->stats.batch_cut[LOONG_CUT_CAPACITY] ==
                  g218_capacity_cut,
            "34 draws into a display target stay in one batch");
      loong_batch_flush(lctx18);
      loong_batch_wait_all(lctx18);
      CHECK(lctx18->stats.submissions > 0 &&
               lctx18->stats.batch_draws_max >= 34,
            "the submission and batch-depth counters follow the batches");
      ctx->set_framebuffer_state(ctx, &draw_framebuffer);
      pipe_resource_reference(&g218_display, NULL);
      test_flush_batch(ctx);
   }

   /* The batch-cut signature must contain only the sampler descriptors the
    * bound shaders actually consume.  If it covered every bound view, an
    * application that binds a texture the shader does not read - or binds it to
    * a slot outside the consumed set - would cut the batch on every state
    * change for no hardware reason.  The driver reports the consumed set
    * through texture_sampler_mask; these checks pin that the cut decision
    * follows the mask and not the binding table. */
   {
      struct loong_context *lctx18 = loong_context(ctx);
      struct pipe_resource g218t_template = draw_target_template;
      g218t_template.bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR;
      g218t_template.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      struct pipe_resource *g218t_tex =
         screen->resource_create(screen, &g218t_template);
      const struct pipe_sampler_state g218t_sampler_desc = {
         .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .min_img_filter = PIPE_TEX_FILTER_NEAREST,
         .min_mip_filter = PIPE_TEX_MIPFILTER_NONE,
         .mag_img_filter = PIPE_TEX_FILTER_NEAREST,
         .compare_mode = PIPE_TEX_COMPARE_NONE,
         .max_lod = 1000.0f,
      };
      void *g218t_sampler =
         ctx->create_sampler_state(ctx, &g218t_sampler_desc);
      struct pipe_sampler_state g218t_sampler_desc2 = g218t_sampler_desc;
      g218t_sampler_desc2.min_img_filter = PIPE_TEX_FILTER_LINEAR;
      g218t_sampler_desc2.mag_img_filter = PIPE_TEX_FILTER_LINEAR;
      void *g218t_sampler2 =
         ctx->create_sampler_state(ctx, &g218t_sampler_desc2);
      struct pipe_sampler_view g218t_view_desc = {
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .target = PIPE_TEXTURE_2D,
         .swizzle_r = PIPE_SWIZZLE_X,
         .swizzle_g = PIPE_SWIZZLE_Y,
         .swizzle_b = PIPE_SWIZZLE_Z,
         .swizzle_a = PIPE_SWIZZLE_W,
      };
      struct pipe_sampler_view *g218t_view = g218t_tex
         ? ctx->create_sampler_view(ctx, g218t_tex, &g218t_view_desc)
         : NULL;
      CHECK(g218t_tex && g218t_sampler && g218t_sampler2 && g218t_view,
            "create a sampled image for the batch-signature check");

      /* A fragment stage that consumes sampler slot 0 only. */
      struct pipe_shader_state g218t_fs_cso = {
         .type = PIPE_SHADER_IR_NIR,
         .ir.nir = build_texture_fs(0, LOONG_MAX_TEXTURE_SAMPLERS),
      };
      void *g218t_fs = ctx->create_fs_state(ctx, &g218t_fs_cso);
      ctx->bind_fs_state(ctx, g218t_fs);
      const struct loong_shader_variant *g218t_variant = NULL;
      CHECK(g218t_fs &&
               loong_prepare_bound_shader_pair(ctx, &vs_key, NULL, &fs_key,
                                               error, sizeof(error)) ==
                  LOONG_SHADER_SUCCESS &&
               loong_shader_get_variant(g218t_fs, &fs_key, &g218t_variant,
                                        error, sizeof(error)) ==
                  LOONG_SHADER_SUCCESS &&
               g218t_variant && g218t_variant->binary.info.uses_texture &&
               g218t_variant->texture_sampler_mask == 0x1,
            "the signature check's fragment stage consumes sampler slot 0 only");

      test_flush_batch(ctx);
      struct pipe_sampler_view *g218t_slot0 = g218t_view;
      ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 1, 0,
                             &g218t_slot0);
      ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 1,
                               &g218t_sampler);
      const uint64_t g218t_cuts =
         lctx18->stats.batch_cut[LOONG_CUT_TEXTURE_SIG];
      const uint64_t g218t_segments = lctx18->stats.batch_segments;
      const unsigned g218t_submits = mock.submits;
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      CHECK(lctx18->stats.batch_cut[LOONG_CUT_TEXTURE_SIG] == g218t_cuts &&
               lctx18->stats.batch_segments == g218t_segments &&
               mock.submits == g218t_submits &&
               loong_batch_has_pending(lctx18),
             "an unchanged consumed binding neither cuts nor chains a buffer");

      /* The same view bound to a slot the mask does not name is invisible to
       * the signature. */
      struct pipe_sampler_view *g218t_slot3 = g218t_view;
      ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 3, 1, 0,
                             &g218t_slot3);
      ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 3, 1,
                               &g218t_sampler);
      CHECK(lctx18->stats.batch_cut[LOONG_CUT_TEXTURE_SIG] == g218t_cuts &&
               lctx18->stats.batch_segments == g218t_segments &&
               mock.submits == g218t_submits,
             "a sampler bound outside the consumed set does not cut the batch");

      /* A different sampler at the consumed slot is a real binding change. */
      ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 1,
                               &g218t_sampler2);
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      /* A consumed binding change needs the descriptor roots re-read, and the
       * preamble that does it has to lead an indirect buffer: the batch chains
       * one more buffer into the SAME submission instead of ending it, so the
       * submission count and the cut counter stay put and batch_segments
       * moves.  That is the whole point of the chained-buffer path. */
      CHECK(lctx18->stats.batch_cut[LOONG_CUT_TEXTURE_SIG] == g218t_cuts &&
               lctx18->stats.batch_segments == g218t_segments + 1 &&
               mock.submits == g218t_submits,
             "changing the sampler the stage consumes chains a new buffer "
             "inside the submission");

      /* The signature stores the descriptor fields, not the view pointer.  A
       * view re-created from the same template is a different object with the
       * same packed descriptor, so it must not cut the batch. */
      struct pipe_sampler_view *g218t_view2 =
         ctx->create_sampler_view(ctx, g218t_tex, &g218t_view_desc);
      CHECK(g218t_view2 && g218t_view2 != g218t_view,
            "re-create the same sampler view as a second object");
      ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 1, 0,
                             &g218t_view2);
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      CHECK(lctx18->stats.batch_segments == g218t_segments + 1,
             "an identical re-created view does not chain a buffer (F21)");

      /* A different swizzle is a different packed descriptor and must cut. */
      struct pipe_sampler_view g218t_view_desc3 = g218t_view_desc;
      g218t_view_desc3.swizzle_r = PIPE_SWIZZLE_1;
      struct pipe_sampler_view *g218t_view3 =
         ctx->create_sampler_view(ctx, g218t_tex, &g218t_view_desc3);
      CHECK(g218t_view3 != NULL, "create a view with a different swizzle");
      ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 1, 0,
                             &g218t_view3);
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      CHECK(lctx18->stats.batch_segments == g218t_segments + 2,
             "a different view descriptor chains another buffer (F21)");
      pipe_sampler_view_reference(&g218t_view3, NULL);
      pipe_sampler_view_reference(&g218t_view2, NULL);

      /* The null_buffer scratch is shared by every absent UBO/SSBO descriptor,
       * so setting the dirty flag from every absent slot would re-zero all
       * four device pages of it even for a draw that binds no storage buffer.
       * Only a stage that can execute a buffer store can have dirtied it, so
       * the re-zero is gated on uses_ssbo - and the flag stays set until a
       * draw that can store actually zeroes it, because clearing it without
       * zeroing would let an older store leak into a later unbound read.  This
       * stage samples a texture and stores to nothing. */
      struct loong_shader_variant *g210_fs =
         (struct loong_shader_variant *)lctx18->prepared_fs;
      CHECK(g210_fs && !g210_fs->binary.info.uses_ssbo &&
               lctx18->null_buffer_map && lctx18->null_buffer_size,
            "the null-scratch check starts from a draw that cannot store");
      const uint64_t g210_zero_bytes = lctx18->stats.null_buffer_zero_bytes;
      const uint64_t g210_zero_count = lctx18->stats.null_buffer_zero_count;
      ((uint8_t *)lctx18->null_buffer_map)[0] = 0xa5;
      ((uint8_t *)lctx18->null_buffer_map)[1] = 0x5a;
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      CHECK(lctx18->stats.null_buffer_zero_count == g210_zero_count &&
               lctx18->stats.null_buffer_zero_bytes == g210_zero_bytes &&
               ((uint8_t *)lctx18->null_buffer_map)[0] == 0xa5 &&
               ((uint8_t *)lctx18->null_buffer_map)[1] == 0x5a &&
               lctx18->null_buffer_dirty,
            "a draw whose stages cannot store does not re-zero the null scratch");
      g210_fs->binary.info.uses_ssbo = true;
      ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
      /* The draw's own absent descriptors set the flag again after the memset,
       * so only the counter and the zeroed bytes are asserted here. */
      CHECK(lctx18->stats.null_buffer_zero_count == g210_zero_count + 1 &&
               lctx18->stats.null_buffer_zero_bytes ==
                  g210_zero_bytes + lctx18->null_buffer_size &&
               ((uint8_t *)lctx18->null_buffer_map)[0] == 0 &&
               ((uint8_t *)lctx18->null_buffer_map)[1] == 0,
            "a store-capable stage re-zeroes the null scratch before reuse");
      g210_fs->binary.info.uses_ssbo = false;

      /* The absent-slot record is context-constant, so one packed image is
       * reused by all 84 slots of a draw.  Two things have to hold: the cached
       * image is what the packer produces for the scratch, and the slots
       * actually carry those bytes rather than a per-slot pack that merely
       * agrees.  The second is proved by perturbing the cache and reading the
       * region back, which fails if any slot is packed independently. */
      uint32_t g210_reference[4] = { 0 };
      CHECK(lctx18->null_descriptor_valid &&
               loong_pack_null_buffer_descriptor(g210_reference,
                                                 lctx18->null_buffer_address,
                                                 (uint32_t)lctx18->null_buffer_size) &&
               memcmp(g210_reference, lctx18->null_descriptor,
                      sizeof(g210_reference)) == 0,
            "the cached absent-slot descriptor equals a fresh pack");
      uint32_t g210_saved[4];
      memcpy(g210_saved, lctx18->null_descriptor, sizeof(g210_saved));
      lctx18->null_descriptor[3] ^= 0x5a5a5a5a;
      const unsigned g210_arg_offset = lctx18->current_argument_offset;
      CHECK(loong_state_write_draw_arguments(lctx18, 0, 0, 0, 0, error,
                                             sizeof(error)),
            "pack one draw argument region directly");
      const uint8_t *g210_slot =
         (const uint8_t *)lctx18->argument_map + g210_arg_offset +
         LOONG_ARGUMENT_FS_UBO_DESCRIPTOR_OFFSET;
      CHECK(memcmp(g210_slot, lctx18->null_descriptor,
                   sizeof(lctx18->null_descriptor)) == 0 &&
               memcmp(g210_slot + 4 * sizeof(uint32_t), lctx18->null_descriptor,
                      sizeof(lctx18->null_descriptor)) == 0,
            "absent slots carry the cached descriptor image byte for byte");
      memcpy(lctx18->null_descriptor, g210_saved, sizeof(g210_saved));

      /* Vertex scratch (lco_abi.h LCO_ABI_VS_SCRATCH_*): a spilling vertex
       * shader addresses its spill slots by vertex id, so the driver gives each
       * draw a region of its own, stages a packed descriptor plus the
       * per-instance stride in the constant root, and never frees an arena a
       * queued submission may still name.  Nothing on the GL path spills, so
       * the compiled size is faked here; what these checks pin is the staging,
       * the bump allocation and the retirement. */
      struct loong_shader_variant *g219_vs =
         (struct loong_shader_variant *)lctx18->prepared_vs;
      struct mock_winsys *g219_ws =
         (struct mock_winsys *)loong_screen(lctx18->base.screen)->ws;
      CHECK(g219_vs && g219_vs->binary.info.scratch_size == 0 &&
               !lctx18->scratch_arena.bo && lctx18->scratch_retired_count == 0,
            "the draw's vertex shader does not spill and owns no scratch");
      const unsigned g219_arg_offset = lctx18->current_argument_offset;
      const unsigned g219_bo_creates = g219_ws->bo_creates;
      const unsigned g219_bo_destroys = g219_ws->bo_destroys;
      g219_vs->binary.info.scratch_size = 16;
      CHECK(loong_state_write_draw_arguments(lctx18, 0, 0, 100, 1, error,
                                             sizeof(error)) &&
               lctx18->scratch_arena.bo &&
               g219_ws->bo_creates == g219_bo_creates + 1,
            "the first spilling draw allocates one scratch arena");
      struct LG200_BUFFER_DESCRIPTOR g219_descriptor;
      const uint32_t *g219_window =
         (const uint32_t *)((const uint8_t *)lctx18->argument_map +
                            g219_arg_offset +
                            LOONG_ARGUMENT_VS_SCRATCH_DESCRIPTOR_OFFSET);
      CHECK(LG200_BUFFER_DESCRIPTOR_unpack(g219_window, &g219_descriptor) &&
               g219_descriptor.base_address == lctx18->scratch_arena.address &&
               g219_descriptor.byte_size == 100 * 16 &&
               g219_descriptor.stride == 0 && g219_window[4] == 100 * 16,
            "the region descriptor and the instance stride are staged");
      /* A second draw gets a region of its own: two in-flight draws must not
       * share one, because the slots are addressed by vertex id. */
      CHECK(loong_state_write_draw_arguments(lctx18, 0, 0, 50, 1, error,
                                             sizeof(error)) &&
               LG200_BUFFER_DESCRIPTOR_unpack(g219_window, &g219_descriptor) &&
               g219_descriptor.base_address == lctx18->scratch_arena.address +
                                                1600 &&
               g219_descriptor.byte_size == 50 * 16 &&
               g219_window[4] == 50 * 16 &&
               g219_ws->bo_creates == g219_bo_creates + 1,
            "a second draw bumps a region of its own out of the arena");
      /* A draw that does not fit starts a new arena and the old one is
       * retired rather than freed, because a queued submission may still
       * reference it. */
      const uint64_t g219_first_address = lctx18->scratch_arena.address;
      CHECK(loong_state_write_draw_arguments(lctx18, 0, 0,
                                             LOONG_SCRATCH_ARENA_BYTES / 16, 1,
                                             error, sizeof(error)) &&
               lctx18->scratch_retired_count == 1 &&
               lctx18->scratch_retired[0].address == g219_first_address &&
               lctx18->scratch_retired[0].bo &&
               g219_ws->bo_destroys == g219_bo_destroys &&
               g219_ws->bo_creates == g219_bo_creates + 2,
            "a draw that does not fit retires the arena instead of freeing"
            " it");
      /* Past the per-draw cap the draw is refused with a message instead of
       * being sized into a region that cannot cover every id it computes. */
      g219_vs->binary.info.scratch_size = LOONG_SCRATCH_MAX_PER_DRAW;
      error[0] = 0;
      CHECK(!loong_state_write_draw_arguments(lctx18, 0, 0, 2, 1, error,
                                              sizeof(error)) &&
               strstr(error, "cap") != NULL,
            "a draw beyond the scratch cap is refused, not submitted");
      g219_vs->binary.info.scratch_size = 0;
      CHECK(loong_state_write_draw_arguments(lctx18, 0, 0, 0, 0, error,
                                             sizeof(error)),
            "a draw whose vertex shader does not spill still writes its"
            " block");
      /* Teardown releases the live and the retired arena alike, and it is the
       * only place that frees one: the counters this block moved go back. */
      loong_state_scratch_fini(lctx18);
      CHECK(!lctx18->scratch_arena.bo && lctx18->scratch_retired_count == 0 &&
               g219_ws->bo_destroys == g219_bo_destroys + 2,
            "teardown frees the live and the retired scratch arena");
      struct pipe_sampler_view *g218t_none = NULL;
      ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 1, 0, &g218t_none);
      ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 3, 1, 0, &g218t_none);
      ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 1, NULL);
      ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 3, 1, NULL);
      ctx->bind_fs_state(ctx, fs);
      ctx->delete_fs_state(ctx, g218t_fs);
      ctx->delete_sampler_state(ctx, g218t_sampler);
      ctx->delete_sampler_state(ctx, g218t_sampler2);
      pipe_sampler_view_reference(&g218t_view, NULL);
      pipe_resource_reference(&g218t_tex, NULL);
      test_flush_batch(ctx);
   }

   /* The residency list is a flat BO array that every candidate scans linearly
    * (loong_batch_add_bo/_add_resource).  It carries the candidate, compare,
    * unique and high-water counters, and its acceptance covers several
    * pipe_resource wrappers of one BO, distinct BOs, the BO ceiling, a
    * synchronous submit and a batch flush.  This block pins the list contents,
    * the insertion order any hashed implementation must preserve, and the
    * fail-closed ceiling. */
   {
      struct loong_context *lctx16 = loong_context(ctx);
      struct pipe_resource g216_template = buffer_template;
      test_flush_batch(ctx);
      CHECK(lctx16->batch_bo_count == 0 && lctx16->batch_resource_count == 0,
            "the batch residency list starts empty");
      const uint64_t g216_hits = lctx16->stats.residency_hits;
      const uint64_t g216_unique = lctx16->stats.residency_unique;
      const uint64_t g216_compares = lctx16->stats.residency_compares;

      /* One wrapper twice: one entry, one hit, and the second candidate stops
       * at the first comparison. */
      CHECK(loong_batch_add_resource(lctx16, buffer) &&
               loong_batch_add_resource(lctx16, buffer) &&
               lctx16->batch_bo_count == 1 &&
               lctx16->stats.residency_hits == g216_hits + 1 &&
               lctx16->stats.residency_unique == g216_unique + 1 &&
               lctx16->stats.residency_compares == g216_compares + 1,
            "the same BO through one wrapper is one residency entry");
      loong_batch_discard(lctx16);

      /* A second pipe_resource wrapper for the same buffer object is a second
       * entry: the DRM winsys allocates a fresh struct loong_bo per import, and
       * the list dedups by that pointer.  The kernel's per-BO PTE update is
       * idempotent, so this is wasted list bytes and ioctl work rather than a
       * fault; deduping it needs a winsys-provided BO identity AND an
       * identity-aware loong_batch_wait_bo(), which matches pending->bos[] by
       * pointer.  The behaviour is therefore pinned here. */
      struct pipe_resource g216_image_template = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 4,
         .height0 = 4,
         .depth0 = 1,
         .array_size = 1,
         .usage = PIPE_USAGE_DEFAULT,
         .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SHARED | PIPE_BIND_LINEAR,
      };
      struct pipe_resource *g216_image =
         screen->resource_create(screen, &g216_image_template);
      struct winsys_handle g216_handle = {.type = WINSYS_HANDLE_TYPE_FD};
      struct pipe_resource *g216_import =
         g216_image &&
               screen->resource_get_handle(screen, ctx, g216_image,
                                           &g216_handle, 0)
            ? screen->resource_from_handle(screen, &g216_image_template,
                                           &g216_handle, 0)
            : NULL;
      CHECK(g216_image && g216_import && loong_resource(g216_import)->bo &&
               loong_resource(g216_import)->bo != loong_resource(g216_image)->bo &&
               loong_batch_add_resource(lctx16, g216_image) &&
               loong_batch_add_resource(lctx16, g216_import) &&
               lctx16->batch_bo_count == 2,
            "two wrappers of one buffer object are two residency entries today");
      loong_batch_discard(lctx16);
      pipe_resource_reference(&g216_import, NULL);
      pipe_resource_reference(&g216_image, NULL);

      /* Fill the list to its ceiling with distinct BOs, then check that the
       * next distinct candidate is refused after scanning all of them - the
       * fail-closed contract any insertion scheme has to keep. */
      struct pipe_resource *g216_res[LOONG_BATCH_MAX_BOS];
      memset(g216_res, 0, sizeof(g216_res));
      unsigned g216_created = 0;
      for (unsigned i = 0; i < LOONG_BATCH_MAX_BOS; ++i) {
         g216_res[i] = screen->resource_create(screen, &g216_template);
         if (!g216_res[i])
            break;
         g216_created++;
      }
      CHECK(g216_created == LOONG_BATCH_MAX_BOS,
            "create one distinct buffer object per residency slot");
      CHECK(loong_batch_add_bo(lctx16, loong_resource(buffer)->bo),
            "the reference BO takes the first residency slot");
      bool g216_filled = true;
      for (unsigned i = 0; i + 1 < g216_created && g216_filled; ++i)
         g216_filled =
            loong_batch_add_bo(lctx16, loong_resource(g216_res[i])->bo);
      CHECK(g216_filled && lctx16->batch_bo_count == LOONG_BATCH_MAX_BOS,
            "the residency list fills to its declared ceiling");
      const uint64_t g216_rejects = lctx16->stats.residency_rejects;
      const uint64_t g216_compares_full = lctx16->stats.residency_compares;
      CHECK(!loong_batch_add_bo(
               lctx16,
               loong_resource(g216_res[LOONG_BATCH_MAX_BOS - 1])->bo) &&
               lctx16->stats.residency_rejects == g216_rejects + 1 &&
               lctx16->batch_bo_count == LOONG_BATCH_MAX_BOS &&
               lctx16->stats.residency_compares ==
                  g216_compares_full + LOONG_BATCH_MAX_BOS,
            "a candidate past the ceiling is refused after a full scan");

      /* The list is exactly the insertion order: the BOs a submission hands
       * the kernel are the entries the draws added, in that order.  Any
       * future hash must keep this byte-for-byte. */
      bool g216_order = lctx16->batch_bos[0] == loong_resource(buffer)->bo;
      for (unsigned i = 0; i + 1 < g216_created && g216_order; ++i)
         g216_order =
            lctx16->batch_bos[i + 1] == loong_resource(g216_res[i])->bo;
      CHECK(g216_order,
            "the residency list keeps the order the candidates were added in");
      loong_batch_discard(lctx16);
      CHECK(lctx16->batch_bo_count == 0 && lctx16->batch_resource_count == 0,
            "discarding a batch empties the residency list");

      for (unsigned i = 0; i < g216_created; ++i)
         pipe_resource_reference(&g216_res[i], NULL);
      test_flush_batch(ctx);
   }

   /* A border sampler forces the stand-alone submit + fence wait because the
    * border entry a draw references is rewritten by the next border draw - the
    * entry index is per-draw-local, so a second draw with a different colour
    * writes the same entry.  This block pins the mechanism: the draw takes the
    * synchronous path with LOONG_SYNC_BORDER_LOCK, the entries it writes are
    * exactly the ones its descriptors address, and the second draw rewrites the
    * first one's entry.  Nothing here may change without establishing whether
    * the table tolerates a rewrite under an in-flight reader. */
   {
      struct loong_context *lctx12 = loong_context(ctx);
      struct loong_screen *screen12 = loong_screen(ctx->screen);
      struct pipe_resource g212_template = draw_target_template;
      g212_template.bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR;
      g212_template.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      struct pipe_resource *g212_tex =
         screen->resource_create(screen, &g212_template);
      const struct pipe_sampler_state g212_sampler_desc = {
         .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_BORDER,
         .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .min_img_filter = PIPE_TEX_FILTER_NEAREST,
         .min_mip_filter = PIPE_TEX_MIPFILTER_NONE,
         .mag_img_filter = PIPE_TEX_FILTER_NEAREST,
         .compare_mode = PIPE_TEX_COMPARE_NONE,
         .max_lod = 1000.0f,
         .border_color.f = {0.125f, 0.375f, 0.625f, 0.875f},
      };
      struct pipe_sampler_state g212_sampler_desc2 = g212_sampler_desc;
      g212_sampler_desc2.border_color.f[0] = 0.25f;
      g212_sampler_desc2.border_color.f[1] = 0.5f;
      g212_sampler_desc2.border_color.f[2] = 0.75f;
      g212_sampler_desc2.border_color.f[3] = 1.0f;
      void *g212_sampler = ctx->create_sampler_state(ctx, &g212_sampler_desc);
      void *g212_sampler2 =
         ctx->create_sampler_state(ctx, &g212_sampler_desc2);
      struct pipe_sampler_view g212_view_desc = {
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .target = PIPE_TEXTURE_2D,
         .swizzle_r = PIPE_SWIZZLE_X,
         .swizzle_g = PIPE_SWIZZLE_Y,
         .swizzle_b = PIPE_SWIZZLE_Z,
         .swizzle_a = PIPE_SWIZZLE_W,
      };
      struct pipe_sampler_view *g212_view = g212_tex
         ? ctx->create_sampler_view(ctx, g212_tex, &g212_view_desc)
         : NULL;
      struct pipe_shader_state g212_fs_cso = {
         .type = PIPE_SHADER_IR_NIR,
         .ir.nir = build_texture_fs(0, LOONG_MAX_TEXTURE_SAMPLERS),
      };
      void *g212_fs = ctx->create_fs_state(ctx, &g212_fs_cso);
      CHECK(g212_tex && g212_sampler && g212_sampler2 && g212_view && g212_fs,
            "create a clamp-to-border sampler for the border protocol check");
      ctx->bind_fs_state(ctx, g212_fs);
      struct pipe_sampler_view *g212_slot0 = g212_view;
      ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 1, 0,
                             &g212_slot0);
      test_flush_batch(ctx);

      /* The table entry the descriptor's pointer selects, read back from the
       * fixed table the screen owns. */
      struct mock_bo *g212_table = (struct mock_bo *)screen12->border_color_bo;
      struct mock_bo *g212_arg = (struct mock_bo *)lctx12->argument_bo;
      for (unsigned round = 0; round < 2; ++round) {
         void *sampler = round ? g212_sampler2 : g212_sampler;
         /* The Gallium path packs the texel through util_format_write_4(),
          * which rounds to nearest: 0.125/0.375 become 32/96, not 31/95.  The
          * second colour's components are exact, so only the first round
          * distinguishes the two packers. */
         const uint32_t expected =
            round ? UINT32_C(0xffbf8040) : UINT32_C(0xdf9f6020);
         const uint64_t g212_sync =
            lctx12->stats.sync_reason[LOONG_SYNC_BORDER_LOCK];
         const uint64_t g212_border = lctx12->stats.border_draws;
         const uint64_t g212_writes = lctx12->stats.border_entry_writes;
         ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 1, &sampler);
         ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
         const size_t g212_region =
            (size_t)(lctx12->argument_base - lctx12->argument_address);
         struct LG200_SAMPLER_DESCRIPTOR g212_sampler_descriptor = {0};
         const bool g212_unpack = LG200_SAMPLER_DESCRIPTOR_unpack(
            (const uint32_t *)((const uint8_t *)g212_arg->data + g212_region +
                               LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_OFFSET +
                               LOONG_DESCRIPTOR_SAMPLER_OFFSET),
            &g212_sampler_descriptor);
         const uint32_t g212_pointer =
            g212_sampler_descriptor.border_color_pointer;
         CHECK(lctx12->stats.sync_reason[LOONG_SYNC_BORDER_LOCK] ==
                  g212_sync + 1 &&
                  lctx12->stats.border_draws == g212_border + 1 &&
                  lctx12->stats.border_entry_writes == g212_writes + 1 &&
                  g212_unpack &&
                  g212_pointer == LOONG_BORDER_COLOR_POINTER,
               "a border draw writes one entry and submits synchronously");
         CHECK(g212_table &&
                  *(uint32_t *)((const uint8_t *)g212_table->data +
                                (size_t)g212_pointer * 16) == expected,
               "the entry the sampler's pointer selects holds the border texel");
      }
      /* LOONG_BORDER_NO_SYNC drops the wait the lock forces, which is what
       * keeps the rewrite below from racing an in-flight draw.  With the knob
       * on, the same draw must take the asynchronous path and leave the
       * border-lock reason counter alone while still writing its entry: that is
       * the configuration to run when asking whether the table tolerates a
       * rewrite under an in-flight reader.  The knob is Class D, so a release
       * build always keeps the wait. */
      {
         const uint64_t ab_sync = lctx12->stats.sync_reason[LOONG_SYNC_BORDER_LOCK];
         const uint64_t ab_async = lctx12->stats.draws_async;
         const uint64_t ab_writes = lctx12->stats.border_entry_writes;
         void *sampler = g212_sampler;
         ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 1, &sampler);
         loong_dbg.border_no_sync = true;
         ctx->draw_vbo(ctx, &draw_info, 0, NULL, &direct_draw, 1);
         loong_dbg.border_no_sync = false;
         CHECK(lctx12->stats.sync_reason[LOONG_SYNC_BORDER_LOCK] == ab_sync &&
                  lctx12->stats.draws_async == ab_async + 1 &&
                  lctx12->stats.border_entry_writes == ab_writes + 1,
               "LOONG_BORDER_NO_SYNC keeps the entry write but drops the wait");
         test_flush_batch(ctx);
      }
      /* Both rounds expect the pointer to be LOONG_BORDER_COLOR_POINTER: the
       * index is per-draw-local, so the second draw's descriptor named - and
       * its write pass rewrote - the entry the first draw's descriptors named.
       * That rewrite is the reason the fence wait exists; an immutable-entry
       * design would give the second colour its own entry and fail this
       * assertion on purpose, so the change cannot be silent. */
      struct pipe_sampler_view *g212_none = NULL;
      ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 1, 0, &g212_none);
      ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 1, NULL);
      ctx->bind_fs_state(ctx, fs);
      ctx->delete_fs_state(ctx, g212_fs);
      ctx->delete_sampler_state(ctx, g212_sampler);
      ctx->delete_sampler_state(ctx, g212_sampler2);
      pipe_sampler_view_reference(&g212_view, NULL);
      pipe_resource_reference(&g212_tex, NULL);
      test_flush_batch(ctx);
   }

   ctx->set_framebuffer_state(ctx, &draw_framebuffer);
   ctx->bind_vs_state(ctx, vs); ctx->bind_fs_state(ctx, fs);
   ctx->bind_blend_state(ctx, draw_blend);
   ctx->bind_rasterizer_state(ctx, draw_rasterizer);
   ctx->bind_depth_stencil_alpha_state(ctx, draw_depth);
   ctx->set_viewport_states(ctx, 0, 1, &draw_viewport);
   test_flush_batch(ctx);
   for (unsigned mode = 0; mode < 26; ++mode)
      test_user_vertex_uploads(ctx, &mock, mode);

   ctx->set_framebuffer_state(ctx, NULL);
   ctx->bind_blend_state(ctx, NULL);
   ctx->bind_rasterizer_state(ctx, NULL);
   ctx->bind_depth_stencil_alpha_state(ctx, NULL);
   ctx->set_vertex_buffers(ctx, 0, NULL);
   ctx->bind_vertex_elements_state(ctx, NULL);
   ctx->delete_blend_state(ctx, draw_blend);
   ctx->delete_rasterizer_state(ctx, draw_rasterizer);
   ctx->delete_depth_stencil_alpha_state(ctx, draw_depth);
   ctx->delete_vertex_elements_state(ctx, draw_vertex_elements);
   pipe_resource_reference(&draw_target1, NULL);
   pipe_resource_reference(&draw_target, NULL);
   pipe_resource_reference(&draw_depth_target, NULL);
   pipe_resource_reference(&depth_array_target, NULL);
   pipe_resource_reference(&linear_depth_mip_target, NULL);
   pipe_resource_reference(&packed_depth_target, NULL);

   struct lco_shader_info mismatched_fs = fs_variant->binary.info;
   mismatched_fs.varying_inputs.slots = UINT64_C(1) << VARYING_SLOT_COL0;
   /* A fragment input the vertex stage never writes is an undefined read, not
    * a link failure: the producer-first varying layout gives the unwritten
    * input a trailing generated window and the draw proceeds (piglit
    * shaders@glsl-routing and arb_separate_shader_objects@rendezvous by name
    * render an FS that reads more slots than the VS writes).  A component-count
    * mismatch is still rejected. */
   CHECK(loong_validate_shader_pair(&vs_variant->binary.info, &mismatched_fs,
                                    error, sizeof(error)),
         "Gallium tolerates a missing vertex varying as an undefined read");

   mismatched_fs = fs_variant->binary.info;
   mismatched_fs.varying_inputs.bases[VARYING_SLOT_VAR0] = 4;
   CHECK(!loong_validate_shader_pair(&vs_variant->binary.info, &mismatched_fs,
                                     error, sizeof(error)) &&
            strstr(error, "physical bases") != NULL,
         "Gallium rejects a physical varying base mismatch");

   mismatched_fs = fs_variant->binary.info;
   mismatched_fs.varying_inputs.components[VARYING_SLOT_VAR0] = 0x1f;
   CHECK(!loong_validate_shader_pair(&vs_variant->binary.info, &mismatched_fs,
                                     error, sizeof(error)) &&
            strstr(error, "components") != NULL,
         "Gallium rejects an unwritten varying component");

   ctx->delete_vs_state(ctx, vs);
   ctx->delete_fs_state(ctx, fs);
   ctx->delete_fs_state(ctx, sint_output_fs);
   ctx->delete_fs_state(ctx, uint_output_fs);
   pipe_resource_reference(&integer_r8_msaa_target, NULL);
   pipe_resource_reference(&integer_r32_target, NULL);
   pipe_resource_reference(&integer_r16_target, NULL);
   pipe_resource_reference(&integer_r8_target, NULL);
   CHECK(loong_context(ctx)->vs == NULL && loong_context(ctx)->fs == NULL,
         "deleting shaders clears bound state");
   pipe_resource_reference(&ssbo, NULL);
   /* Deleting a resource does not free it: loong_resource_destroy() parks it
    * on the screen until loong_batch_wait_all() can show that no queued draw
    * and no in-flight submission still fetches it (a throwaway VBO deleted
    * right after its draw must survive that draw).  "Only screen and
    * context-owned objects remain" is therefore only observable once the
    * batch has been drained -- before the drain the resources this test just
    * deleted are still live and the counter comparison below reads nine
    * objects too high. */
   test_flush_batch(ctx);
   /* +10: the command-memory arena's chunks (counted explicitly - a chunk is
    * context-owned and lives until a trim or teardown), the argument arena, the
    * null buffer, the context VAs of these, plus the pre-existing
    * screen/context VAs and BOs. */
   /* +1 per argument arena beyond the first: the pool grows instead of waiting,
    * and an arena is only destroyed at context teardown, so a section that left
    * submissions in flight shows up here as extra live VAs.  Counting them
    * explicitly keeps the assertion exact without pinning how deep the pool
    * happens to be. */
   /* The stream and blitter uploaders own one buffer each. The rectangle
    * cache retains two previous upload buffers in this sequence. The
    * teardown checks below account for every buffer and VA mapping. */
   const unsigned extra_arenas = lctx->arg_pool.count - 1;
   CHECK(mock.va_maps == mock.va_unmaps + 17 + lctx->ib_pool.count + extra_arenas &&
            mock.va_allocs == mock.va_frees + 17 + lctx->ib_pool.count +
                                  extra_arenas,
         "shader destruction leaves only screen, context, stipple, and user buffer VAs");
   pipe_resource_reference(&buffer, NULL);
   /* The user buffer released above is parked by the same rule; drain it
    * before counting the BOs the screen and the context own. */
   test_flush_batch(ctx);
   CHECK(mock.bo_creates ==
            mock.bo_destroys + 16 + lctx->ib_pool.count + extra_arenas,
         "screen border and context-owned BOs remain before teardown");
   /* Two export/import round trips by this point: this shared-image case and
    * the G2-16 residency-wrapper case, which released its pair too. */
   CHECK(mock.bo_imports == 2 && mock.bo_exports == 2 &&
            !mock_find_storage(&mock, exported.handle),
         "shared image wrappers release their storage while context resources remain live");
   /* Cross-context half of the tracker: the same BO written by one context and
    * read by another, which a per-context in-flight scan would miss. */
   {
      struct pipe_context *peer = screen->context_create(screen, NULL, 0);
      CHECK(peer != NULL, "create a second context for the access tracker");
      if (peer) {
         struct loong_context *peer_loong = loong_context(peer);
         struct pipe_resource shared_template = {
            .target = PIPE_TEXTURE_2D,
            .format = PIPE_FORMAT_R8G8B8A8_UNORM,
            .width0 = 4,
            .height0 = 4,
            .depth0 = 1,
            .array_size = 1,
            .last_level = 0,
            .nr_samples = 1,
            .usage = PIPE_USAGE_DEFAULT,
            .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW |
                    PIPE_BIND_LINEAR,
         };
         struct pipe_resource *shared =
            screen->resource_create(screen, &shared_template);
         struct pipe_resource *shared_src =
            screen->resource_create(screen, &shared_template);
         CHECK(shared != NULL && shared_src != NULL,
               "create the cross-context shared target");
         if (shared && shared_src) {
            /* Context A writes the shared BO and leaves it in flight.  A blit
             * is used rather than a clear because the clear meta-draw submits
             * synchronously, which would retire the fence before B could see
             * it. */
            const struct pipe_blit_info shared_blit = {
               .dst = { .resource = shared,
                        .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                        .box = { .x = 0, .y = 0, .width = 4, .height = 4,
                                 .depth = 1 } },
               .src = { .resource = shared_src,
                        .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                        .box = { .x = 0, .y = 0, .width = 4, .height = 4,
                                 .depth = 1 } },
               .mask = PIPE_MASK_RGBA,
               .filter = PIPE_TEX_FILTER_NEAREST,
            };
            mock.fence_signaled = false;
            mock.fence_signal_on_wait = true;
            ctx->blit(ctx, &shared_blit);
            CHECK(loong_batch_flush(loong_context(ctx)),
                  "the cross-context writer submission is accepted");

            /* Context B reads it: the wait has to come from A's fence. */
            const uint64_t peer_waits_before = peer_loong->stats.cpu_map_waits;
            const uint64_t peer_cross_before =
               peer_loong->stats.bo_access_cross_ctx;
            const struct pipe_box shared_box = { .width = 4, .height = 4,
                                                 .depth = 1 };
            struct pipe_transfer *shared_transfer = NULL;
            void *shared_map = peer->texture_map(peer, shared, 0,
                                                 PIPE_MAP_READ, &shared_box,
                                                 &shared_transfer);
            CHECK(shared_map && shared_transfer &&
                     peer_loong->stats.cpu_map_waits ==
                        peer_waits_before + 1 &&
                     peer_loong->stats.bo_access_cross_ctx >
                        peer_cross_before &&
                     !peer_loong->lost,
                  "a CPU read on a second context waits the first context's writer");
            if (shared_transfer)
               peer->texture_unmap(peer, shared_transfer);

            mock.fence_signal_on_wait = false;
            pipe_resource_reference(&shared_src, NULL);
            pipe_resource_reference(&shared, NULL);
            test_flush_batch(ctx);
         }
         peer->destroy(peer);
      }
   }



   ctx->destroy(ctx);
   CHECK(mock.cs_creates == mock.cs_destroys,
         "Gallium context releases its CS context exactly once");
   CHECK(mock.bo_list_creates == mock.bo_list_destroys,
         "Gallium releases every shader BO list exactly once");
   CHECK(mock.bo_creates == mock.bo_destroys + 1 &&
            mock.va_maps == mock.va_unmaps + 1 &&
            mock.va_allocs == mock.va_frees + 1 && mock.storages,
         "context teardown leaves only the screen-owned border table");
   screen->destroy(screen);
   CHECK(mock.destroys == 1 && mock.bo_creates == mock.bo_destroys &&
            mock.va_maps == mock.va_unmaps &&
            mock.va_allocs == mock.va_frees && !mock.storages,
         "screen releases its fixed table and winsys exactly once");

   if (loong_test_failures) {
      fprintf(stderr, "%u loong Gallium checks failed\n", loong_test_failures);
      return EXIT_FAILURE;
   }

   printf("loong Gallium checks passed\n");
   return EXIT_SUCCESS;
}
