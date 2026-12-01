/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Gallium depth-test and blending smoke test: a 64x64 RGBA8 colour target with
 * a Z32_FLOAT depth buffer, four draws (red far, green near on the left half,
 * blue farther over the whole target, half-alpha white over the centre) and a
 * readback.  It needs a render node and is never part of an automatic suite.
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
      MESA_SHADER_VERTEX, &lco_nir_options, "loong state VS");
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
build_fs(float r, float g, float bl, float a, const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "%s", name);
   nir_def *color = nir_imm_vec4(&b, r, g, bl, a);
   nir_store_output(&b, color, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   return b.shader;
}

static bool
draw(struct pipe_context *ctx, void *vs, nir_shader *fs_nir, void *blend_cso,
     struct pipe_vertex_buffer *vbuf, unsigned first, unsigned count,
     char *error, size_t error_size)
{
   struct pipe_shader_state fs_cso = {.type = PIPE_SHADER_IR_NIR, .ir.nir = fs_nir};
   void *fs = ctx->create_fs_state(ctx, &fs_cso);

   if (!fs) {
      snprintf(error, error_size, "failed to create a fragment state");
      return false;
   }
   ctx->bind_vs_state(ctx, vs);
   ctx->bind_fs_state(ctx, fs);
   ctx->bind_blend_state(ctx, blend_cso);
   ctx->set_vertex_buffers(ctx, 1, vbuf);

   const struct loong_shader_key key = {0};
   enum loong_shader_status status =
      loong_prepare_bound_shader_pair(ctx, &key, NULL, &key, error, error_size);
   if (status != LOONG_SHADER_SUCCESS)
      return false;

   const struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   const struct pipe_draw_start_count_bias d = {.start = first, .count = count};
   ctx->draw_vbo(ctx, &info, 0, NULL, &d, 1);
   return true;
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
   struct pipe_resource depth_tmpl = target_tmpl;
   depth_tmpl.format = PIPE_FORMAT_Z32_FLOAT;
   depth_tmpl.bind = PIPE_BIND_DEPTH_STENCIL;
   struct pipe_resource *depth = screen->resource_create(screen, &depth_tmpl);
   if (!target || !depth) {
      fprintf(stderr, "failed to create render target or depth buffer\n");
      return 1;
   }

   /* Red full screen at z=0.75; green left half at z=0.25; blue full screen at
    * z=0.90 (behind both, so it must be rejected); white centre quad at z=0.10. */
   const float vertices[] = {
      -1.0f, -1.0f, 0.75f, 1.0f,  3.0f, -1.0f, 0.75f, 1.0f, -1.0f, 3.0f, 0.75f, 1.0f,
      -1.0f, -1.0f, 0.25f, 1.0f,  0.0f, -1.0f, 0.25f, 1.0f, -1.0f, 1.0f, 0.25f, 1.0f,
      -1.0f,  1.0f, 0.25f, 1.0f,  0.0f,  1.0f, 0.25f, 1.0f,  0.0f, -1.0f, 0.25f, 1.0f,
      -1.0f, -1.0f, 0.90f, 1.0f,  3.0f, -1.0f, 0.90f, 1.0f, -1.0f, 3.0f, 0.90f, 1.0f,
      -0.5f, -0.5f, 0.10f, 1.0f,  0.5f, -0.5f, 0.10f, 1.0f,  0.5f, 0.5f, 0.10f, 1.0f,
      -0.5f, -0.5f, 0.10f, 1.0f,  0.5f,  0.5f, 0.10f, 1.0f, -0.5f, 0.5f, 0.10f, 1.0f,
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
      return 1;
   }
   struct pipe_box vb_box = {.width = sizeof(vertices), .height = 1, .depth = 1};
   struct pipe_transfer *vb_transfer = NULL;
   void *vb_map = ctx->buffer_map(ctx, vertex_buffer, 0, PIPE_MAP_WRITE, &vb_box,
                                  &vb_transfer);
   if (!vb_map) {
      fprintf(stderr, "failed to map vertex buffer\n");
      return 1;
   }
   memcpy(vb_map, vertices, sizeof(vertices));
   ctx->buffer_unmap(ctx, vb_transfer);

   struct pipe_shader_state vs_cso = {.type = PIPE_SHADER_IR_NIR, .ir.nir = build_vs()};
   void *vs = ctx->create_vs_state(ctx, &vs_cso);
   if (!vs) {
      fprintf(stderr, "failed to create vertex state\n");
      return 1;
   }

   const struct pipe_framebuffer_state fb = {
      .width = WIDTH, .height = HEIGHT, .nr_cbufs = 1,
      .cbufs[0] = {.format = PIPE_FORMAT_R8G8B8A8_UNORM, .texture = target},
      .zsbuf = {.format = PIPE_FORMAT_Z32_FLOAT, .texture = depth},
   };
   ctx->set_framebuffer_state(ctx, &fb);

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
   ctx->bind_vertex_elements_state(ctx, elements);

   const struct pipe_blend_state blend_opaque = {.rt[0].colormask = 0xf};
   struct pipe_blend_state blend_alpha = {.rt[0].colormask = 0xf};
   blend_alpha.rt[0].blend_enable = true;
   blend_alpha.rt[0].rgb_src_factor = PIPE_BLENDFACTOR_SRC_ALPHA;
   blend_alpha.rt[0].rgb_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA;
   blend_alpha.rt[0].rgb_func = PIPE_BLEND_ADD;
   blend_alpha.rt[0].alpha_src_factor = PIPE_BLENDFACTOR_ONE;
   blend_alpha.rt[0].alpha_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA;
   blend_alpha.rt[0].alpha_func = PIPE_BLEND_ADD;
   void *opaque_cso = ctx->create_blend_state(ctx, &blend_opaque);
   void *alpha_cso = ctx->create_blend_state(ctx, &blend_alpha);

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
   const struct pipe_depth_stencil_alpha_state dsa = {
      .depth_enabled = true,
      .depth_writemask = true,
      .depth_func = PIPE_FUNC_LESS,
   };
   void *raster_cso = ctx->create_rasterizer_state(ctx, &rasterizer);
   void *dsa_cso = ctx->create_depth_stencil_alpha_state(ctx, &dsa);
   ctx->bind_rasterizer_state(ctx, raster_cso);
   ctx->bind_depth_stencil_alpha_state(ctx, dsa_cso);

   const struct pipe_viewport_state viewport = {
      .scale = {WIDTH / 2.0f, HEIGHT / 2.0f, 0.5f},
      .translate = {WIDTH / 2.0f, HEIGHT / 2.0f, 0.5f},
   };
   ctx->set_viewport_states(ctx, 0, 1, &viewport);

   const union pipe_color_union clear = {.f = {0.0f, 0.0f, 0.0f, 1.0f}};
   ctx->clear(ctx, PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH, PIPE_MASK_RGBA, 0,
              NULL, &clear, 1.0, 0);

   char error[200] = {0};
   nir_shader *red = build_fs(1.0f, 0.0f, 0.0f, 1.0f, "state red");
   nir_shader *green = build_fs(0.0f, 1.0f, 0.0f, 1.0f, "state green");
   nir_shader *blue = build_fs(0.0f, 0.0f, 1.0f, 1.0f, "state blue");
   nir_shader *white_half = build_fs(1.0f, 1.0f, 1.0f, 0.5f, "state white");

   bool drawn = draw(ctx, vs, red, opaque_cso, &vbuf, 0, 3, error, sizeof(error)) &&
                draw(ctx, vs, green, opaque_cso, &vbuf, 3, 6, error, sizeof(error)) &&
                draw(ctx, vs, blue, opaque_cso, &vbuf, 9, 3, error, sizeof(error)) &&
                draw(ctx, vs, white_half, alpha_cso, &vbuf, 12, 6, error, sizeof(error));
   if (!drawn) {
      fprintf(stderr, "draw failed: %s\n", error);
      return 1;
   }
   ctx->flush(ctx, NULL, 0);
   if (loong_context(ctx)->lost) {
      fprintf(stderr, "context lost during draws\n");
      return 1;
   }

   struct pipe_box box = {.width = WIDTH, .height = HEIGHT, .depth = 1};
   struct pipe_transfer *transfer = NULL;
   uint8_t *map = ctx->texture_map(ctx, target, 0, PIPE_MAP_READ, &box, &transfer);
   if (!map || !transfer) {
      fprintf(stderr, "failed to map render target\n");
      return 1;
   }
   const uint8_t *left = map + 32 * transfer->stride + 8 * 4;
   const uint8_t *centre = map + 32 * transfer->stride + 32 * 4;
   const uint8_t *right = map + 32 * transfer->stride + 56 * 4;
   printf("left   rgba %u %u %u %u\n", left[0], left[1], left[2], left[3]);
   printf("centre rgba %u %u %u %u\n", centre[0], centre[1], centre[2], centre[3]);
   printf("right  rgba %u %u %u %u\n", right[0], right[1], right[2], right[3]);
   /* Left is the near green; right is the far red the blue could not replace;
    * the centre is half-alpha white over red, so R stays 255 and G/B are ~128. */
   bool ok = left[1] >= 250 && left[0] <= 5 && left[2] <= 5 &&
             right[0] >= 250 && right[1] <= 5 && right[2] <= 5 &&
             centre[0] >= 250 && centre[1] >= 120 && centre[1] <= 135 &&
             centre[2] >= 120 && centre[2] <= 135;
   ctx->texture_unmap(ctx, transfer);

   pipe_resource_reference(&target, NULL);
   pipe_resource_reference(&depth, NULL);
   pipe_resource_reference(&vertex_buffer, NULL);
   ctx->delete_vertex_elements_state(ctx, elements);
   ctx->delete_blend_state(ctx, opaque_cso);
   ctx->delete_blend_state(ctx, alpha_cso);
   ctx->delete_rasterizer_state(ctx, raster_cso);
   ctx->delete_depth_stencil_alpha_state(ctx, dsa_cso);
   ctx->delete_vs_state(ctx, vs);
   ctx->destroy(ctx);
   screen->destroy(screen);

   if (!ok) {
      fprintf(stderr, "depth/blend pixels are wrong\n");
      return 1;
   }
   printf("PASS: Gallium depth test and alpha blending\n");
   return 0;
}
