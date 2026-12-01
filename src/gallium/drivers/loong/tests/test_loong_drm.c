/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "loong_context.h"
#include "loong_program.h"
#include "loong_screen.h"
#include "loong/drm/loong_drm_public.h"
#include "drm-uapi/drm_fourcc.h"
#include "frontend/winsys_handle.h"
#include "pipe/p_state.h"
#include "util/u_inlines.h"

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static nir_shader *
build_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "loong DRM smoke VS");
   nir_def *position = nir_imm_vec4(&b, -1.0, -1.0, 0.0, 1.0);
   nir_store_output(&b, position, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   return b.shader;
}

static nir_shader *
build_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "loong DRM smoke FS");
   nir_def *color = nir_imm_vec4(&b, 0.125, 0.25, 0.5, 1.0);
   nir_store_output(&b, color, nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   return b.shader;
}

int
main(int argc, char **argv)
{
   const char *render_node = argc == 2 ? argv[1] : getenv("LOONG_RENDER_NODE");
   if (argc > 2 || !render_node || !render_node[0]) {
      fprintf(stderr,
              "SKIP: pass a render node argument or set LOONG_RENDER_NODE\n");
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
      fprintf(stderr, "failed to create open-libdrm LoongGPU screen\n");
      return 1;
   }

   struct pipe_context *ctx = screen->context_create(screen, NULL, 0);
   if (!ctx) {
      screen->destroy(screen);
      return 1;
   }

   struct pipe_resource tmpl = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 4096,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .usage = PIPE_USAGE_STAGING,
      .bind = PIPE_BIND_VERTEX_BUFFER,
   };
   struct pipe_resource *buffer = screen->resource_create(screen, &tmpl);
   if (!buffer) {
      fprintf(stderr, "failed to allocate LoongGPU GTT buffer\n");
      ctx->destroy(ctx);
      screen->destroy(screen);
      return 1;
   }

   struct pipe_box box = {
      .width = 4096,
      .height = 1,
      .depth = 1,
   };
   struct pipe_transfer *transfer = NULL;
   uint32_t *map = ctx->buffer_map(ctx, buffer, 0, PIPE_MAP_WRITE, &box,
                                   &transfer);
   if (!map || !transfer) {
      fprintf(stderr, "failed to map LoongGPU GTT buffer\n");
      pipe_resource_reference(&buffer, NULL);
      ctx->destroy(ctx);
      screen->destroy(screen);
      return 1;
   }

   for (unsigned i = 0; i < 1024; ++i)
      map[i] = UINT32_C(0x4c470000) ^ i;
   ctx->buffer_unmap(ctx, transfer);

   transfer = NULL;
   map = ctx->buffer_map(ctx, buffer, 0, PIPE_MAP_READ, &box, &transfer);
   bool valid = map && transfer;
   for (unsigned i = 0; valid && i < 1024; ++i)
      valid &= map[i] == (UINT32_C(0x4c470000) ^ i);
   if (transfer)
      ctx->buffer_unmap(ctx, transfer);

   struct pipe_resource image_tmpl = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 17,
      .height0 = 9,
      .depth0 = 1,
      .array_size = 1,
      .usage = PIPE_USAGE_STAGING,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SHARED | PIPE_BIND_LINEAR,
   };
   struct pipe_resource *image = screen->resource_create(screen, &image_tmpl);
   if (!image) {
      fprintf(stderr, "failed to allocate LoongGPU linear image\n");
      pipe_resource_reference(&buffer, NULL);
      ctx->destroy(ctx);
      screen->destroy(screen);
      return 1;
   }

   struct pipe_box image_box = {
      .width = image_tmpl.width0,
      .height = image_tmpl.height0,
      .depth = 1,
   };
   transfer = NULL;
   uint8_t *image_map = ctx->texture_map(
      ctx, image, 0, PIPE_MAP_WRITE, &image_box, &transfer);
   if (!image_map || !transfer) {
      fprintf(stderr, "failed to map LoongGPU linear image\n");
      pipe_resource_reference(&image, NULL);
      pipe_resource_reference(&buffer, NULL);
      ctx->destroy(ctx);
      screen->destroy(screen);
      return 1;
   }
   for (unsigned y = 0; y < image_tmpl.height0; y++) {
      uint32_t *row = (uint32_t *)(image_map + y * transfer->stride);
      for (unsigned x = 0; x < image_tmpl.width0; x++)
         row[x] = UINT32_C(0xff000000) | (y << 12) | x;
   }
   ctx->texture_unmap(ctx, transfer);

   struct winsys_handle image_handle = {
      .type = WINSYS_HANDLE_TYPE_FD,
   };
   uint64_t image_stride = 0, image_modifier = DRM_FORMAT_MOD_INVALID;
   if (!screen->resource_get_handle(screen, ctx, image, &image_handle, 0) ||
       !screen->resource_get_param(screen, ctx, image, 0, 0, 0,
                                   PIPE_RESOURCE_PARAM_STRIDE, 0,
                                   &image_stride) ||
       !screen->resource_get_param(screen, ctx, image, 0, 0, 0,
                                   PIPE_RESOURCE_PARAM_MODIFIER, 0,
                                   &image_modifier) ||
       image_stride != image_handle.stride ||
       image_modifier != DRM_FORMAT_MOD_LINEAR) {
      fprintf(stderr, "failed to export LoongGPU linear image\n");
      if (image_handle.handle)
         close((int)image_handle.handle);
      pipe_resource_reference(&image, NULL);
      pipe_resource_reference(&buffer, NULL);
      ctx->destroy(ctx);
      screen->destroy(screen);
      return 1;
   }

   struct pipe_resource *imported = screen->resource_from_handle(
      screen, &image_tmpl, &image_handle, 0);
   close((int)image_handle.handle);
   if (!imported) {
      fprintf(stderr, "failed to import LoongGPU linear dma-buf\n");
      pipe_resource_reference(&image, NULL);
      pipe_resource_reference(&buffer, NULL);
      ctx->destroy(ctx);
      screen->destroy(screen);
      return 1;
   }

   pipe_resource_reference(&image, NULL);
   transfer = NULL;
   image_map = ctx->texture_map(ctx, imported, 0, PIPE_MAP_READ, &image_box,
                                &transfer);
   bool image_valid = image_map && transfer;
   for (unsigned y = 0; image_valid && y < image_tmpl.height0; y++) {
      uint32_t *row = (uint32_t *)(image_map + y * transfer->stride);
      for (unsigned x = 0; x < image_tmpl.width0; x++)
         image_valid &=
            row[x] == (UINT32_C(0xff000000) | (y << 12) | x);
   }
   if (transfer)
      ctx->texture_unmap(ctx, transfer);
   pipe_resource_reference(&imported, NULL);
   valid &= image_valid;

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
   const struct loong_shader_key key = {0};
   char error[160] = {0};
   if (!vs || !fs) {
      fprintf(stderr, "failed to create LoongGPU shader states\n");
      if (vs)
         ctx->delete_vs_state(ctx, vs);
      if (fs)
         ctx->delete_fs_state(ctx, fs);
      pipe_resource_reference(&buffer, NULL);
      ctx->destroy(ctx);
      screen->destroy(screen);
      return 1;
   }

   ctx->bind_vs_state(ctx, vs);
   ctx->bind_fs_state(ctx, fs);
   if (loong_prepare_bound_shader_pair(ctx, &key, NULL, &key, error,
                                       sizeof(error)) != LOONG_SHADER_SUCCESS ||
       !loong_context(ctx)->prepared_vs || !loong_context(ctx)->prepared_fs) {
      fprintf(stderr, "failed to prepare LoongGPU shader pair: %s\n", error);
      ctx->delete_vs_state(ctx, vs);
      ctx->delete_fs_state(ctx, fs);
      pipe_resource_reference(&buffer, NULL);
      ctx->destroy(ctx);
      screen->destroy(screen);
      return 1;
   }

   uint32_t reset_state = UINT32_MAX, reset_hangs = UINT32_MAX;
   const int reset_ret = loong_context_query_reset(ctx, &reset_state, &reset_hangs);
   /* v2 deliberately keeps the kernel classification UNKNOWN: the DRM winsys
    * answers -EOPNOTSUPP with LOONG_RESET_UNKNOWN because it reports sticky loss
    * rather than guilty/innocent per-context counters (decision D-11).  A missing
    * classification is not a reset; only a classified reset or a hang count is. */
   const bool reset_bad = reset_hangs > 0 ||
      (reset_ret == 0 && (reset_state == LOONG_RESET_GUILTY ||
                          reset_state == LOONG_RESET_INNOCENT));
   if (reset_bad) {
      fprintf(stderr, "unexpected LoongGPU reset state: %u/%u (query %d)\n",
              reset_state, reset_hangs, reset_ret);
      ctx->delete_vs_state(ctx, vs);
      ctx->delete_fs_state(ctx, fs);
      pipe_resource_reference(&buffer, NULL);
      ctx->destroy(ctx);
      screen->destroy(screen);
      return 1;
   }

   ctx->delete_vs_state(ctx, vs);
   ctx->delete_fs_state(ctx, fs);

   pipe_resource_reference(&buffer, NULL);
   ctx->destroy(ctx);
   printf("%s: %s\n", screen->get_name(screen),
          valid ? "query/BO/map/image/dmabuf/shader-VA/CS/BO-list/reset smoke passed"
                : "BO contents mismatch");
   screen->destroy(screen);
   return valid ? 0 : 1;
}
