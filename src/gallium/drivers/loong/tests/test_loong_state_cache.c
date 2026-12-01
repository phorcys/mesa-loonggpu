/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loong_context.h"
#include "loong_debug.h"
#include "loong_draw.h"
#include "loong_batch.h"
#include "loong_resource.h"
#include "loong_program.h"
#include "loong_screen.h"
#include "loong_shader_cache.h"
#include "loong_test_mock.h"
#include "loong_test_nir.h"
#include "util/u_inlines.h"

static nir_shader *
build_gs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &lco_nir_options, "cached geometry state");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_POINTS;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 1;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   nir_def *value = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f);
   nir_store_output(&b, value, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_store_output(&b, value, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);
   nir_emit_vertex(&b, 0);
   nir_end_primitive(&b, 0);
   return b.shader;
}

int
main(void)
{
   struct mock_winsys mock;
   mock_winsys_init(&mock);
   struct pipe_screen *screen = loong_screen_create(&mock.base);
   loong_screen(screen)->shader_cache_ops = &loong_test_deny_cache_ops;
   /* Mock submissions retire immediately; reuse the arena deterministically. */
   loong_dbg.arg_grace = 0;
   loong_dbg.audit_sample = 0;
   struct pipe_context *ctx = screen->context_create(screen, NULL, 0);
   struct loong_context *lctx = loong_context(ctx);
   struct pipe_shader_state vs_desc = {
      .type = PIPE_SHADER_IR_NIR, .ir.nir = build_vs(),
   };
   struct pipe_shader_state gs_desc = {
      .type = PIPE_SHADER_IR_NIR, .ir.nir = build_gs(),
   };
   struct pipe_shader_state fs_desc = {
      .type = PIPE_SHADER_IR_NIR, .ir.nir = build_fs(),
   };
   void *vs = ctx->create_vs_state(ctx, &vs_desc);
   void *gs = ctx->create_gs_state(ctx, &gs_desc);
   void *fs = ctx->create_fs_state(ctx, &fs_desc);
   ctx->bind_vs_state(ctx, vs);
   ctx->bind_gs_state(ctx, gs);
   ctx->bind_fs_state(ctx, fs);
   struct pipe_resource image_desc = {
      .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 4, .height0 = 4, .depth0 = 1, .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *image = screen->resource_create(screen, &image_desc);
   struct pipe_framebuffer_state fb = {
      .width = 4, .height = 4, .nr_cbufs = 1,
      .cbufs[0] = {.texture = image, .format = image_desc.format},
   };
   ctx->set_framebuffer_state(ctx, &fb);
   struct pipe_blend_state blend_desc = {.rt[0].colormask = PIPE_MASK_RGBA};
   struct pipe_rasterizer_state rasterizer_desc = {
      .depth_clip_near = true, .depth_clip_far = true,
      .line_width = 1.0f, .point_size = 1.0f,
   };
   struct pipe_depth_stencil_alpha_state depth_desc = {0};
   void *blend = ctx->create_blend_state(ctx, &blend_desc);
   void *rasterizer = ctx->create_rasterizer_state(ctx, &rasterizer_desc);
   void *depth = ctx->create_depth_stencil_alpha_state(ctx, &depth_desc);
   ctx->bind_blend_state(ctx, blend);
   ctx->bind_rasterizer_state(ctx, rasterizer);
   ctx->bind_depth_stencil_alpha_state(ctx, depth);
   struct pipe_viewport_state viewport = {
      .scale = {2, 2, 0.5}, .translate = {2, 2, 0.5},
   };
   ctx->set_viewport_states(ctx, 0, 1, &viewport);
   struct pipe_resource buffer_desc = {
      .target = PIPE_BUFFER, .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 48, .height0 = 1, .depth0 = 1, .array_size = 1,
      .bind = PIPE_BIND_VERTEX_BUFFER,
   };
   struct pipe_resource *buffer = screen->resource_create(screen, &buffer_desc);
   CHECK(image && buffer && vs && gs && fs, "create the geometry cache fixture");
   struct pipe_vertex_buffer vb = {.buffer.resource = buffer};
   struct pipe_vertex_element element = {
      .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT, .src_stride = 16,
   };
   void *elements = ctx->create_vertex_elements_state(ctx, 1, &element);
   ctx->bind_vertex_elements_state(ctx, elements);
   ctx->set_vertex_buffers(ctx, 1, &vb);
   struct pipe_draw_info info = {.mode = MESA_PRIM_TRIANGLES, .instance_count = 1};
   struct pipe_draw_start_count_bias draw = {.count = 3};

   /* Verification runs before append, including before the first IB exists. */
   const uint64_t flags = loong_dbg.flags;
   loong_dbg.flags |= UINT64_C(1) << LOONG_DBG_VERIFY_STATE;
   ctx->draw_vbo(ctx, &info, 0, NULL, &draw, 1);
   CHECK(lctx->draw_count == 1 && !lctx->draw_failures,
         "state verification accepts a first draw before an IB is allocated");
   loong_dbg.flags = flags;

   ctx->draw_vbo(ctx, &info, 0, NULL, &draw, 1);
   const uint64_t hits = lctx->state_object_hits;
   ctx->draw_vbo(ctx, &info, 0, NULL, &draw, 1);
   CHECK(lctx->state_object_hits == hits + 1,
         "successive geometry draws exercise cached state adoption");
   struct loong_cmd_draw_state expected;
   loong_cmd_draw_state_init(&expected);
   CHECK(loong_build_draw_state(lctx, &info, &draw,
                                LG200_PRIMITIVE_TYPE_TRIANGLE_LIST,
                                LG200_INDEX_SIZE_NO_INDEX_BUFFER, &expected),
         "rebuild the same geometry draw independently");
   const unsigned first = (LOONG_DRAW_STATE_VS_SHADER_INFO_OFFSET +
      2 * LOONG_DRAW_STATE_SHADER_INFO_STRIDE) / 4;
   for (unsigned i = first; i < LOONG_DRAW_STATE_DWORDS; ++i)
      if (expected.words[i] != lctx->draw_state.words[i])
         fprintf(stderr, "geometry cache dword %u: expected %08x got %08x\n",
                 i, expected.words[i], lctx->draw_state.words[i]);
   CHECK(memcmp(&expected.words[first], &lctx->draw_state.words[first],
                (LOONG_DRAW_STATE_DWORDS - first) * sizeof(uint32_t)) == 0,
         "adopted geometry roots, flags and disabled fields equal a rebuild");

   /* API callers may ask for a separate block; adoption must write that block. */
   struct loong_cmd_draw_state snapshot = lctx->draw_state;
   struct loong_cmd_draw_state output;
   output = snapshot;
   output.synced = false;
   char error[160];
   CHECK(loong_batch_alloc_argument(lctx) &&
            loong_draw_build_state(ctx, &info, &draw, &output, error, sizeof(error)),
         "build cached geometry state into an independent output block");
   CHECK(lctx->state_object_hits == hits + 2,
         "independent output also exercises cache adoption");
   CHECK(memcmp(&snapshot, &lctx->draw_state, sizeof(snapshot)) == 0,
         "building an independent block preserves the live draw state");
   loong_cmd_draw_state_init(&expected);
   CHECK(loong_build_draw_state(lctx, &info, &draw,
                                LG200_PRIMITIVE_TYPE_TRIANGLE_LIST,
                                LG200_INDEX_SIZE_NO_INDEX_BUFFER, &expected) &&
            memcmp(&expected.words[first], &output.words[first],
                   (LOONG_DRAW_STATE_DWORDS - first) * sizeof(uint32_t)) == 0,
         "independent cached output contains the current argument roots");

   const unsigned vs_first = LOONG_DRAW_STATE_VS_SHADER_INFO_OFFSET / 4;
   const unsigned ds_first = vs_first +
      2 * LOONG_DRAW_STATE_SHADER_INFO_STRIDE / 4;
   const uint32_t disabled_vs[LOONG_DRAW_STATE_SHADER_INFO_STRIDE / 4] = {0};
   CHECK(memcmp(&output.words[vs_first], disabled_vs, sizeof(disabled_vs)) == 0,
         "a fresh cached block keeps the unused VS slot disabled");

   for (unsigned geometry = 0; geometry < 2; ++geometry) {
      uint32_t previous_program[2];
      struct loong_bo *previous_bo = lctx->prepared_vs->upload.bo;
      memcpy(previous_program, &lctx->draw_state.words[ds_first + 4],
             sizeof(previous_program));
      ctx->bind_gs_state(ctx, geometry ? gs : NULL);
      ctx->draw_vbo(ctx, &info, 0, NULL, &draw, 1);
      CHECK(memcmp(disabled_vs, &lctx->draw_state.words[vs_first],
                   sizeof(disabled_vs)) == 0,
            "switching pipelines inside a batch keeps the unused VS slot disabled");
      CHECK(memcmp(previous_program, &lctx->draw_state.words[ds_first + 4],
                   sizeof(previous_program)) != 0,
            "the switched pipeline has a distinct vertex program");
      const uint64_t in_batch_hits = lctx->state_object_hits;
      ctx->draw_vbo(ctx, &info, 0, NULL, &draw, 1);
      CHECK(lctx->state_object_hits == in_batch_hits + 1 &&
               memcmp(disabled_vs, &lctx->draw_state.words[vs_first],
                      sizeof(disabled_vs)) == 0,
            "cached in-batch draws keep the unused VS slot disabled");

      ctx->flush(ctx, NULL, 0);
      CHECK(loong_batch_wait_all(lctx) && !lctx->draw_state.synced,
            "retiring the batch invalidates the command processor's state");
      const uint64_t restarted_hits = lctx->state_object_hits;
      ctx->draw_vbo(ctx, &info, 0, NULL, &draw, 1);
      CHECK(lctx->state_object_hits == restarted_hits + 1,
            "the next batch starts by adopting the switched pipeline's cache entry");
      bool previous_resident = false, current_resident = false;
      for (unsigned i = 0; i < lctx->batch_bo_count; ++i) {
         previous_resident |= lctx->batch_bos[i] == previous_bo;
         current_resident |= lctx->batch_bos[i] == lctx->prepared_vs->upload.bo;
      }
      CHECK(current_resident && !previous_resident,
            "the new batch lists its current vertex program without the old donor");
      CHECK(memcmp(&lctx->draw_state.words[vs_first],
                   disabled_vs, sizeof(disabled_vs)) == 0,
            "a cached batch start preserves the ABI disabled VS slot");
      ctx->flush(ctx, NULL, 0);
      uint32_t replay[LOONG_DRAW_STATE_DWORDS] = {0};
      size_t consumed;
      CHECK(loong_test_replay_state(mock.last_ib, mock.last_ib_size / 4, replay,
                                    &consumed) &&
               memcmp(&replay[vs_first], disabled_vs, sizeof(disabled_vs)) == 0,
            "the submitted batch encodes a disabled VS slot on the wire");
      CHECK(loong_batch_wait_all(lctx), "retire the cached batch-start control");
      /* Leave a live batch for the next pipeline transition. */
      ctx->draw_vbo(ctx, &info, 0, NULL, &draw, 1);
   }

   struct pipe_stream_output_target *target =
      ctx->create_stream_output_target(ctx, buffer, 0, buffer->width0);
   CHECK(target != NULL, "create a target for query draw shader transitions");
   if (target) {
      const unsigned offset = 0;
      for (unsigned geometry = 0; geometry < 2; ++geometry) {
         ctx->bind_gs_state(ctx, geometry ? gs : NULL);
         ctx->set_stream_output_targets(ctx, 1, &target, &offset,
                                        MESA_PRIM_POINTS);
         CHECK(loong_draw_build_state(ctx, &info, &draw, &output,
                                       error, sizeof(error)) &&
                  lctx->prepared_vs->key.xfb_active &&
                  (!geometry || lctx->prepared_gs->key.xfb_active),
               "prepare feedback shaders before an internal query draw");

         /* Query drain draws hide targets without calling a state setter. */
         const uint64_t generation = lctx->draw_state_generation;
         lctx->so_target_count = 0;
         CHECK(loong_draw_build_state(ctx, &info, &draw, &output,
                                       error, sizeof(error)) &&
                  !lctx->prepared_vs->key.xfb_active &&
                  (!geometry || !lctx->prepared_gs->key.xfb_active),
               "an internal query draw selects shaders without feedback");
         lctx->so_target_count = 1;
         CHECK(loong_draw_build_state(ctx, &info, &draw, &output,
                                       error, sizeof(error)) &&
                  lctx->prepared_vs->key.xfb_active &&
                  (!geometry || lctx->prepared_gs->key.xfb_active),
               "the application draw restores feedback shader selection");
         CHECK(lctx->draw_state_generation == generation,
               "target visibility changes need no bound-state mutation");
      }
      ctx->set_stream_output_targets(ctx, 0, NULL, NULL, MESA_PRIM_POINTS);
      pipe_so_target_reference(&target, NULL);
   }

   ctx->flush(ctx, NULL, 0);
   loong_batch_wait_all(lctx);
   ctx->delete_vs_state(ctx, vs);
   ctx->delete_gs_state(ctx, gs);
   ctx->delete_fs_state(ctx, fs);
   ctx->delete_blend_state(ctx, blend);
   ctx->delete_rasterizer_state(ctx, rasterizer);
   ctx->delete_depth_stencil_alpha_state(ctx, depth);
   ctx->delete_vertex_elements_state(ctx, elements);
   pipe_resource_reference(&image, NULL);
   pipe_resource_reference(&buffer, NULL);
   ctx->destroy(ctx);
   screen->destroy(screen);
   return loong_test_failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
