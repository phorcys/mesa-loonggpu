/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * The smallest real Gallium rendering test: a 64x64 linear RGBA8 render
 * target, a reviewed NIR VS/FS pair, one triangle from a vertex buffer, a red
 * clear, and a readback that checks the triangle centre and the cleared
 * corner.  It needs a render node and is never part of an automatic suite.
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

#define WIDTH 64
#define HEIGHT 64

static nir_shader *
build_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "loong render VS");
   nir_def *position =
      nir_load_input(&b, 4, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);
   nir_store_output(&b, position, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   return b.shader;
}

static nir_shader *
build_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "loong render FS");
   nir_def *color = nir_imm_vec4(&b, 0.125, 0.25, 0.5, 1.0);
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

   struct pipe_resource target_tmpl = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = WIDTH, .height0 = HEIGHT, .depth0 = 1, .array_size = 1,
      .usage = PIPE_USAGE_DEFAULT,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_LINEAR,
   };
   struct pipe_resource *target = screen->resource_create(screen, &target_tmpl);
   if (!target) {
      fprintf(stderr, "failed to create render target\n");
      goto fail_ctx;
   }

   const float vertices[12] = {
      -0.8f, -0.8f, 0.0f, 1.0f,
       0.8f, -0.8f, 0.0f, 1.0f,
       0.0f,  0.8f, 0.0f, 1.0f,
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
      goto fail_target;
   }
   struct pipe_box vb_box = {.width = sizeof(vertices), .height = 1, .depth = 1};
   struct pipe_transfer *vb_transfer = NULL;
   void *vb_map = ctx->buffer_map(ctx, vertex_buffer, 0, PIPE_MAP_WRITE, &vb_box,
                                  &vb_transfer);
   if (!vb_map) {
      fprintf(stderr, "failed to map vertex buffer\n");
      goto fail_vb;
   }
   memcpy(vb_map, vertices, sizeof(vertices));
   ctx->buffer_unmap(ctx, vb_transfer);

   struct pipe_shader_state vs_cso = {.type = PIPE_SHADER_IR_NIR, .ir.nir = build_vs()};
   struct pipe_shader_state fs_cso = {.type = PIPE_SHADER_IR_NIR, .ir.nir = build_fs()};
   void *vs = ctx->create_vs_state(ctx, &vs_cso);
   void *fs = ctx->create_fs_state(ctx, &fs_cso);
   if (!vs || !fs) {
      fprintf(stderr, "failed to create shader states\n");
      goto fail_vb;
   }
   ctx->bind_vs_state(ctx, vs);
   ctx->bind_fs_state(ctx, fs);

   const struct loong_shader_key key = {0};
   char error[160] = {0};
   if (loong_prepare_bound_shader_pair(ctx, &key, NULL, &key, error,
                                       sizeof(error)) != LOONG_SHADER_SUCCESS) {
      fprintf(stderr, "failed to prepare shader pair: %s\n", error);
      goto fail_shaders;
   }
   if (loong_context(ctx)->lost) {
      fprintf(stderr, "context lost while preparing shaders\n");
      goto fail_shaders;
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
      goto fail_shaders;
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
      goto fail_states;
   }
   ctx->bind_vertex_elements_state(ctx, elements);
   ctx->set_vertex_buffers(ctx, 1, &vbuf);

   const union pipe_color_union clear = {.f = {1.0f, 0.0f, 0.0f, 1.0f}};
   ctx->clear(ctx, PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, NULL, &clear, 0.0, 0);

   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias draw = {.count = 3};
   ctx->draw_vbo(ctx, &info, 0, NULL, &draw, 1);
   ctx->flush(ctx, NULL, 0);

   if (loong_context(ctx)->lost) {
      fprintf(stderr, "context lost during draw\n");
      goto fail_states;
   }

   struct pipe_box box = {.width = WIDTH, .height = HEIGHT, .depth = 1};
   struct pipe_transfer *transfer = NULL;
   uint8_t *map = ctx->texture_map(ctx, target, 0, PIPE_MAP_READ, &box, &transfer);
   if (!map || !transfer) {
      fprintf(stderr, "failed to map render target\n");
      goto fail_states;
   }
   const uint8_t *centre = map + (HEIGHT / 2) * transfer->stride + (WIDTH / 2) * 4;
   const uint8_t *corner = map + 2 * transfer->stride + 2 * 4;
   printf("centre rgba %u %u %u %u\n", centre[0], centre[1], centre[2], centre[3]);
   printf("corner rgba %u %u %u %u\n", corner[0], corner[1], corner[2], corner[3]);
   /* The FS writes 32/64/128/255; the clear is red. */
   bool ok = abs((int)centre[0] - 32) <= 2 && abs((int)centre[1] - 64) <= 2 &&
             abs((int)centre[2] - 128) <= 2 && centre[3] >= 250 &&
             corner[0] >= 250 && corner[1] <= 5 && corner[2] <= 5;
   ctx->texture_unmap(ctx, transfer);

   pipe_resource_reference(&target, NULL);
   pipe_resource_reference(&vertex_buffer, NULL);
   ctx->delete_vertex_elements_state(ctx, elements);
   ctx->delete_blend_state(ctx, blend_cso);
   ctx->delete_rasterizer_state(ctx, raster_cso);
   ctx->delete_depth_stencil_alpha_state(ctx, dsa_cso);
   ctx->delete_vs_state(ctx, vs);
   ctx->delete_fs_state(ctx, fs);
   ctx->destroy(ctx);
   screen->destroy(screen);

   if (!ok) {
      fprintf(stderr, "rendered pixels are wrong\n");
      return 1;
   }
   printf("PASS: Gallium clear, triangle draw and readback\n");
   return 0;

fail_states:
   ctx->destroy(ctx);
   screen->destroy(screen);
   return 1;
fail_shaders:
   ctx->destroy(ctx);
   screen->destroy(screen);
   return 1;
fail_vb:
   pipe_resource_reference(&vertex_buffer, NULL);
   pipe_resource_reference(&target, NULL);
   ctx->destroy(ctx);
   screen->destroy(screen);
   return 1;
fail_target:
   pipe_resource_reference(&target, NULL);
   ctx->destroy(ctx);
   screen->destroy(screen);
   return 1;
fail_ctx:
   ctx->destroy(ctx);
   screen->destroy(screen);
   return 1;
}
