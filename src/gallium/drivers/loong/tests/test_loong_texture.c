/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Gallium texture sampling test: a 2x2 texture with four distinct colours, a
 * nearest/clamp sampler, one screen-sized triangle whose FS samples the texture
 * at the interpolated coordinate, and a readback that checks all four texels.
 */
#include "compiler/nir/nir_builder.h"
#include "loong_context.h"
#include "loong_program.h"
#include "loong_screen.h"
#include "loong/drm/loong_drm_public.h"
#include "pipe/p_state.h"
#include "util/u_inlines.h"

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <xf86drm.h>

#define WIDTH 64
#define HEIGHT 64

static nir_def *
sample_texture(nir_builder *b, nir_def *coords)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 1);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = false;
   tex->dest_type = nir_type_float32;
   tex->coord_components = coords->num_components;
   tex->texture_index = 0;
   tex->sampler_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coords);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static nir_shader *
build_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "loong texture VS");
   nir_def *input =
      nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_def *position = nir_vec4(&b, nir_channel(&b, input, 0),
                                nir_channel(&b, input, 1),
                                nir_imm_float(&b, 0.0f),
                                nir_imm_float(&b, 1.0f));
   nir_def *texcoord = nir_vec4(&b, nir_channel(&b, input, 2),
                                nir_channel(&b, input, 3),
                                nir_imm_float(&b, 0.0f),
                                nir_imm_float(&b, 1.0f));
   nir_store_output(&b, position, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_store_output(&b, texcoord, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_VAR0);
   return b.shader;
}

static nir_shader *
build_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "loong texture FS");
   nir_def *barycentric =
      nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *input = nir_load_interpolated_input(
      &b, 4, 32, barycentric, nir_imm_int(&b, 0), .base = 0, .component = 0,
      .dest_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_VAR0);
   nir_def *color = sample_texture(&b, nir_trim_vector(&b, input, 2));
   nir_store_output(&b, color, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   return b.shader;
}

int main(int argc, char **argv)
{
   const char *render_node = argc == 2 ? argv[1] : getenv("LOONG_RENDER_NODE");
   if (argc > 2 || !render_node || !render_node[0]) {
      fprintf(stderr, "SKIP: pass a render node argument or set LOONG_RENDER_NODE\n");
      return 77;
   }

   int fd = open(render_node, O_RDWR | O_CLOEXEC);
   if (fd < 0) {
      perror("open render node");
      return 1;
   }
   struct pipe_screen *screen = loong_drm_screen_create(fd, NULL);
   close(fd);
   if (!screen) {
      fprintf(stderr, "failed to create screen\n");
      return 1;
   }
   struct pipe_context *ctx = screen->context_create(screen, NULL, 0);
   if (!ctx) {
      fprintf(stderr, "failed to create context\n");
      screen->destroy(screen);
      return 1;
   }

   /* Render target. */
   struct pipe_resource target_tmpl = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = WIDTH, .height0 = HEIGHT, .depth0 = 1, .array_size = 1,
      .usage = PIPE_USAGE_DEFAULT,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_LINEAR,
   };
   struct pipe_resource *target = screen->resource_create(screen, &target_tmpl);
   /* Sampled 2x2 texture: red, green / blue, white. */
   struct pipe_resource texture_tmpl = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 2, .height0 = 2, .depth0 = 1, .array_size = 1,
      .usage = PIPE_USAGE_DEFAULT,
      .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR,
   };
   struct pipe_resource *texture = screen->resource_create(screen, &texture_tmpl);
   if (!target || !texture) {
      fprintf(stderr, "failed to create resources\n");
      goto fail;
   }
   const uint32_t texels[4] = {0xff0000ffu, 0xff00ff00u, 0xffff0000u, 0xffffffffu};
   const struct pipe_box texture_box = {.width = 2, .height = 2, .depth = 1};
   ctx->texture_subdata(ctx, texture, 0, PIPE_MAP_WRITE, &texture_box, texels,
                        2 * sizeof(uint32_t), sizeof(texels));

   /* Vertex buffer: x, y, u, v per vertex (screen-sized triangle). */
   /* A screen-covering triangle: NDC (-1..3) keeps the edge outside the
    * viewport, so every pixel is shaded; the texture coordinate spans 0..2 and
    * clamp-to-edge turns the halves into the four texels. */
   const float vertices[12] = {
      -1.0f, -1.0f, 0.0f, 0.0f,
       3.0f, -1.0f, 2.0f, 0.0f,
      -1.0f,  3.0f, 0.0f, 2.0f,
   };
   struct pipe_resource vertex_tmpl = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = sizeof(vertices), .height0 = 1, .depth0 = 1, .array_size = 1,
      .usage = PIPE_USAGE_STAGING,
      .bind = PIPE_BIND_VERTEX_BUFFER,
   };
   struct pipe_resource *vertex_buffer = screen->resource_create(screen, &vertex_tmpl);
   if (!vertex_buffer) {
      fprintf(stderr, "failed to create vertex buffer\n");
      goto fail;
   }
   struct pipe_box vb_box = {.width = sizeof(vertices), .height = 1, .depth = 1};
   struct pipe_transfer *vb_transfer = NULL;
   void *vb_map = ctx->buffer_map(ctx, vertex_buffer, 0, PIPE_MAP_WRITE, &vb_box,
                                  &vb_transfer);
   if (!vb_map) {
      fprintf(stderr, "failed to map vertex buffer\n");
      goto fail;
   }
   memcpy(vb_map, vertices, sizeof(vertices));
   ctx->buffer_unmap(ctx, vb_transfer);

   struct pipe_shader_state vs_cso = {.type = PIPE_SHADER_IR_NIR, .ir.nir = build_vs()};
   struct pipe_shader_state fs_cso = {.type = PIPE_SHADER_IR_NIR, .ir.nir = build_fs()};
   void *vs = ctx->create_vs_state(ctx, &vs_cso);
   void *fs = ctx->create_fs_state(ctx, &fs_cso);
   if (!vs || !fs) {
      fprintf(stderr, "failed to create shader states\n");
      goto fail;
   }
   ctx->bind_vs_state(ctx, vs);
   ctx->bind_fs_state(ctx, fs);

   const struct loong_shader_key key = {0};
   char error[160] = {0};
   if (loong_prepare_bound_shader_pair(ctx, &key, NULL, &key, error,
                                       sizeof(error)) != LOONG_SHADER_SUCCESS) {
      fprintf(stderr, "failed to prepare shader pair: %s\n", error);
      goto fail;
   }

   const struct pipe_framebuffer_state fb = {
      .width = WIDTH, .height = HEIGHT, .nr_cbufs = 1,
      .cbufs[0] = {.format = PIPE_FORMAT_R8G8B8A8_UNORM, .texture = target},
   };
   ctx->set_framebuffer_state(ctx, &fb);

   const struct pipe_blend_state blend = {.rt[0].colormask = 0xf};
   const struct pipe_rasterizer_state rasterizer = {
      .front_ccw = true,
      .fill_front = PIPE_POLYGON_MODE_FILL,
      .fill_back = PIPE_POLYGON_MODE_FILL,
      .depth_clip_near = true,
      .depth_clip_far = true,
      .line_stipple_pattern = UINT16_MAX,
      .line_width = 1.0f,
      .point_size = 1.0f,
   };
   const struct pipe_depth_stencil_alpha_state depth_stencil = {0};
   const struct pipe_viewport_state viewport = {
      .scale = {WIDTH / 2.0f, HEIGHT / 2.0f, 0.5f},
      .translate = {WIDTH / 2.0f, HEIGHT / 2.0f, 0.5f},
   };
   void *blend_cso = ctx->create_blend_state(ctx, &blend);
   void *raster_cso = ctx->create_rasterizer_state(ctx, &rasterizer);
   void *dsa_cso = ctx->create_depth_stencil_alpha_state(ctx, &depth_stencil);
   if (!blend_cso || !raster_cso || !dsa_cso) {
      fprintf(stderr, "failed to create pipeline state\n");
      goto fail;
   }
   ctx->bind_blend_state(ctx, blend_cso);
   ctx->bind_rasterizer_state(ctx, raster_cso);
   ctx->bind_depth_stencil_alpha_state(ctx, dsa_cso);
   ctx->set_viewport_states(ctx, 0, 1, &viewport);

   struct pipe_vertex_element element = {
      .src_offset = 0,
      .vertex_buffer_index = 0,
      .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
      .src_stride = 16,
   };
   void *elements = ctx->create_vertex_elements_state(ctx, 1, &element);
   struct pipe_vertex_buffer vbuf = {
      .buffer_offset = 0,
      .buffer.resource = vertex_buffer,
   };
   if (!elements) {
      fprintf(stderr, "failed to create vertex elements\n");
      goto fail;
   }
   ctx->bind_vertex_elements_state(ctx, elements);
   ctx->set_vertex_buffers(ctx, 1, &vbuf);

   const struct pipe_sampler_state sampler_desc = {
      .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .min_img_filter = PIPE_TEX_FILTER_NEAREST,
      .min_mip_filter = PIPE_TEX_MIPFILTER_NONE,
      .mag_img_filter = PIPE_TEX_FILTER_NEAREST,
      .compare_mode = PIPE_TEX_COMPARE_NONE,
      .max_lod = 1000.0f,
   };
   void *sampler = ctx->create_sampler_state(ctx, &sampler_desc);
   struct pipe_sampler_view view_desc = {
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .target = PIPE_TEXTURE_2D,
      .swizzle_r = PIPE_SWIZZLE_X,
      .swizzle_g = PIPE_SWIZZLE_Y,
      .swizzle_b = PIPE_SWIZZLE_Z,
      .swizzle_a = PIPE_SWIZZLE_W,
   };
   struct pipe_sampler_view *view = ctx->create_sampler_view(ctx, texture, &view_desc);
   if (!sampler || !view) {
      fprintf(stderr, "failed to create sampler state\n");
      goto fail;
   }
   ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 1, &sampler);
   ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 1, 0, &view);

   const union pipe_color_union clear = {.f = {0.0f, 0.0f, 0.0f, 1.0f}};
   ctx->clear(ctx, PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, NULL, &clear, 0.0, 0);

   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias draw = {.count = 3};
   ctx->draw_vbo(ctx, &info, 0, NULL, &draw, 1);
   struct pipe_fence_handle *fence = NULL;
   ctx->flush(ctx, &fence, 0);
   struct loong_winsys *ws = loong_screen(screen)->ws;
   int peer = open(render_node, O_RDWR | O_CLOEXEC);
   int snapshot = -1;
   uint32_t handle = 0;
   bool isolated = fence && peer >= 0 &&
      !ws->fence_export_fd((struct loong_fence *)fence, LOONG_FENCE_FD_SYNCOBJ,
                           &snapshot) &&
      !drmSyncobjFDToHandle(peer, snapshot, &handle) &&
      screen->fence_finish(screen, ctx, fence, 2000000000ull) &&
      !drmSyncobjWait(peer, &handle, 1, 0, 0, NULL) &&
      !drmSyncobjReset(peer, &handle, 1);
   screen->fence_reference(screen, &fence, NULL);
   /* A recycled snapshot would be signalled by a subsequent submission. */
   for (unsigned i = 0; isolated && i < 3; ++i) {
      ctx->draw_vbo(ctx, &info, 0, NULL, &draw, 1);
      ctx->flush(ctx, &fence, 0);
      isolated = fence && screen->fence_finish(screen, ctx, fence, 2000000000ull);
      screen->fence_reference(screen, &fence, NULL);
   }
   isolated = isolated && drmSyncobjWait(peer, &handle, 1, 0, 0, NULL) != 0 &&
              !drmSyncobjSignal(peer, &handle, 1) &&
              !drmSyncobjWait(peer, &handle, 1, 0, 0, NULL);
   if (handle)
      drmSyncobjDestroy(peer, handle);
   if (snapshot >= 0)
      close(snapshot);
   if (peer >= 0)
      close(peer);
   if (!isolated) {
      fprintf(stderr, "external syncobj isolation failed\n");
      goto fail;
   }
   if (loong_context(ctx)->lost) {
      fprintf(stderr, "context lost during draw\n");
      goto fail;
   }

   struct pipe_box box = {.width = WIDTH, .height = HEIGHT, .depth = 1};
   struct pipe_transfer *transfer = NULL;
   uint8_t *map = ctx->texture_map(ctx, target, 0, PIPE_MAP_READ, &box, &transfer);
   if (!map || !transfer) {
      fprintf(stderr, "failed to map render target\n");
      goto fail;
   }
   /* Texel index = floor((x + 0.5) / 16), clamped to 1: the first half of each
    * axis samples texel 0, the second half texel 1. */
   const uint8_t *red = map + 8 * transfer->stride + 8 * 4;
   const uint8_t *green = map + 8 * transfer->stride + 40 * 4;
   const uint8_t *blue = map + 40 * transfer->stride + 8 * 4;
   const uint8_t *white = map + 40 * transfer->stride + 40 * 4;
   printf("red   rgba %u %u %u %u\n", red[0], red[1], red[2], red[3]);
   printf("green rgba %u %u %u %u\n", green[0], green[1], green[2], green[3]);
   printf("blue  rgba %u %u %u %u\n", blue[0], blue[1], blue[2], blue[3]);
   printf("white rgba %u %u %u %u\n", white[0], white[1], white[2], white[3]);
   bool ok = red[0] >= 250 && red[1] <= 5 && red[2] <= 5 &&
             green[0] <= 5 && green[1] >= 250 && green[2] <= 5 &&
             blue[0] <= 5 && blue[1] <= 5 && blue[2] >= 250 &&
             white[0] >= 250 && white[1] >= 250 && white[2] >= 250;
   ctx->texture_unmap(ctx, transfer);

   pipe_resource_reference(&target, NULL);
   pipe_resource_reference(&texture, NULL);
   pipe_resource_reference(&vertex_buffer, NULL);
   ctx->delete_vertex_elements_state(ctx, elements);
   ctx->delete_blend_state(ctx, blend_cso);
   ctx->delete_rasterizer_state(ctx, raster_cso);
   ctx->delete_depth_stencil_alpha_state(ctx, dsa_cso);
   ctx->delete_sampler_state(ctx, sampler);
   pipe_sampler_view_reference(&view, NULL);
   ctx->delete_vs_state(ctx, vs);
   ctx->delete_fs_state(ctx, fs);
   ctx->destroy(ctx);
   screen->destroy(screen);

   if (!ok) {
      fprintf(stderr, "textured pixels are wrong\n");
      return 1;
   }
   printf("PASS: Gallium texture sampling via a 2x2 sampler\n");
   return 0;

fail:
   ctx->destroy(ctx);
   screen->destroy(screen);
   return 1;
}
