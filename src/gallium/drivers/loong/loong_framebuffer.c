/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loong_framebuffer.h"

#include "loonggpu/common/loong_pipeline_abi.h"
#include "loong_context.h"
#include "loong_debug.h"
#include "loong_resource.h"
#include "loong_state.h"
#include "pipe/p_context.h"
#include "pipe/p_state.h"
#include "util/format/u_format.h"
#include "util/u_framebuffer.h"
#include "util/u_math.h"

bool
loong_framebuffer_state_supported(const struct pipe_framebuffer_state *state)
{
#define FB_NO(...)                                                          \
   do {                                                                    \
      if (LOONG_DBG(LOONG_DBG_DUMP_FB))                                          \
         fprintf(stderr, "loong: fb-unsupported: " __VA_ARGS__);           \
      return false;                                                        \
   } while (0)

   if (!state)
      return true;
   /* state->resolve is the single-sample buffer a multisampled window
    * system framebuffer is resolved into.  The DRI frontend performs that
    * resolve itself (dri_drawable.c notify_before_flush_cb ->
    * dri_pipe_blit(pipe, textures[BACK_LEFT], msaa_textures[BACK_LEFT]))
    * and still hands the driver the multisampled attachment as cbufs[0],
    * so the field is informational here. */
   if (state->nr_cbufs > LOONG_MAX_RENDER_TARGETS ||
       state->pls_enabled || state->viewmask)
      FB_NO("nr_cbufs=%u resolve=%d pls=%d viewmask=%u\n", state->nr_cbufs,
            state->resolve != NULL, state->pls_enabled, state->viewmask);
   if (!state->width || !state->height ||
       (state->samples > 1 && state->samples != 4))
      FB_NO("width=%u height=%u samples=%u layers=%u\n", state->width,
            state->height, state->samples, state->layers);

   bool has_color = false;
   unsigned color_count = 0;
   unsigned attachment_samples = 0;
   bool color_layer_route_set = false;
   bool color_layer_route = false;
   unsigned color_layer = 0;
   for (unsigned i = 0; i < state->nr_cbufs; ++i) {
      const struct pipe_surface *surface = &state->cbufs[i];
      if (!surface->texture)
         continue;
      has_color = true;
      /* An integer target may sit at any slot, including an all-integer
       * MRT: the draw state and the fragment-export key carry a per-target
       * encoding, and the all-integer case is the same machinery with no
       * normalized target present.  The export path is format-driven and
       * the blend unit leaves integer carriers unblended, so no restriction
       * is needed here. */
      color_count++;
      const struct pipe_resource *resource = surface->texture;
      if (!resource || surface->level > resource->last_level)
         FB_NO("bad resource/level slot %u\n", i);
      const unsigned layers = resource->target == PIPE_TEXTURE_3D
                                 ? u_minify(resource->depth0, surface->level)
                                 : (resource->target == PIPE_TEXTURE_1D_ARRAY ||
                                    resource->target == PIPE_TEXTURE_2D_ARRAY ||
                                    resource->target == PIPE_TEXTURE_CUBE)
                                      ? resource->array_size : 1;
      const unsigned surface_samples = surface->nr_samples
                                          ? surface->nr_samples
                                          : MAX2(resource->nr_samples, 1);
      if (surface->first_layer > surface->last_layer ||
          surface->first_layer >= layers || surface->last_layer >= layers ||
          (surface_samples != 1 && surface_samples != 4) ||
          (surface->nr_samples &&
           surface->nr_samples != MAX2(resource->nr_samples, 1)) ||
          (state->samples && state->samples != surface_samples) ||
          (attachment_samples && attachment_samples != surface_samples) ||
          state->width > u_minify(resource->width0, surface->level) ||
          state->height > u_minify(resource->height0, surface->level) ||
          !loong_resource_view_format_compatible(resource->format,
                                                  surface->format) ||
          !loong_resource_is_format_supported(
             surface->format, resource->target, resource->nr_samples,
             resource->nr_storage_samples, PIPE_BIND_RENDER_TARGET))
         FB_NO("cbuf[%u] first_layer=%u last_layer=%u layers=%u samples=%u/%u/%u "
               "size=%ux%u vs %ux%u lvl%u fmt=%s/%s resfmt=%s\n",
               i, surface->first_layer, surface->last_layer, layers,
               surface_samples, surface->nr_samples, state->samples,
               state->width, state->height, u_minify(resource->width0, surface->level),
               u_minify(resource->height0, surface->level), surface->level,
               util_format_short_name(surface->format),
               util_format_short_name(resource->format),
               resource->target == PIPE_TEXTURE_CUBE ? "cube" :
               resource->target == PIPE_TEXTURE_3D ? "3d" : "2d");
      const bool cube = resource->target == PIPE_TEXTURE_CUBE;
      if (color_layer_route_set &&
          (cube != color_layer_route ||
           (cube && surface->first_layer != color_layer)))
         FB_NO("mixed cube/other layer route slot %u\n", i);
      color_layer_route_set = true;
      color_layer_route = cube;
      color_layer = surface->first_layer;
      attachment_samples = surface_samples;
   }

   if (state->zsbuf.texture) {
      const struct pipe_surface *surface = &state->zsbuf;
      const struct pipe_resource *resource = surface->texture;
      const unsigned z_layers =
         resource->target == PIPE_TEXTURE_3D
            ? u_minify(resource->depth0, surface->level)
            : (resource->target == PIPE_TEXTURE_1D_ARRAY ||
               resource->target == PIPE_TEXTURE_2D_ARRAY ||
               resource->target == PIPE_TEXTURE_CUBE)
                 ? resource->array_size : 1;
      if (!resource || surface->level > resource->last_level ||
          surface->first_layer > surface->last_layer ||
          surface->first_layer >= z_layers ||
          surface->last_layer >= z_layers ||
          (surface->nr_samples && surface->nr_samples != 4) ||
          (resource->nr_samples > 1 && resource->nr_samples != 4) ||
          (attachment_samples > 1 && attachment_samples != 4) ||
          (state->samples > 1 && state->samples != 4) ||
          state->width > u_minify(resource->width0, surface->level) ||
          state->height > u_minify(resource->height0, surface->level) ||
          surface->format != resource->format ||
          !loong_resource_is_format_supported(
             surface->format, resource->target, resource->nr_samples,
             resource->nr_storage_samples, PIPE_BIND_DEPTH_STENCIL))
         FB_NO("zsbuf first_layer=%u last_layer=%u nr_samples=%u res_samples=%u "
               "size=%ux%u vs %ux%u fmt=%s/%s\n",
               surface->first_layer, surface->last_layer,
               surface->nr_samples, resource->nr_samples, state->width,
               state->height, u_minify(resource->width0, surface->level),
               u_minify(resource->height0, surface->level),
               util_format_short_name(surface->format),
               util_format_short_name(resource->format));
   }

   /* A 4-sample framebuffer may carry several color targets: the
    * per-attachment surface type and fragment-export encoding are already
    * per target, and each cbuf went through the validation loop above.  A
    * depth/stencil attachment still rides its own 2D_MULTISAMPLE surface
    * (loong_build_draw_state picks that type from the attachment's sample
    * count).
    *
    * A null color slot is legal whenever one real target remains.  GL binds
    * GL_NONE to a draw buffer to disable output to that attachment without
    * disturbing the others (GL_ARB_draw_buffers), and the draw-state builder
    * implements exactly that: loong_build_draw_state() substitutes the first
    * real surface for every empty slot (has_null_color), packs a per-slot
    * blend/mask word, and programs the MRT count from the shader's slot
    * count.  Only an entirely color-less 4x framebuffer is rejected. */
   if (attachment_samples == 4 && !has_color)
      FB_NO("4-sample framebuffer without a color target\n");
   if (!(has_color || state->zsbuf.texture))
      FB_NO("no color or depth attachment\n");
   return true;
#undef FB_NO
}

static void
loong_set_framebuffer_state(struct pipe_context *pctx,
                            const struct pipe_framebuffer_state *state)
{
   struct loong_context *ctx = loong_context(pctx);
   loong_state_generation_bump(ctx);

   util_copy_framebuffer_state(&ctx->framebuffer, state);
   ctx->framebuffer_supported = loong_framebuffer_state_supported(state);
   if (LOONG_DBG(LOONG_DBG_DUMP_FB) && state)
      fprintf(stderr,
              "loong: fb set w=%u h=%u samples=%u layers=%u nr_cbufs=%u supported=%d\n",
              state->width, state->height, state->samples, state->layers,
              state->nr_cbufs, ctx->framebuffer_supported);
   /* The stipple pattern orientation tracks the Flip Coordinate Y
    * state, which follows the viewport scale; a fresh framebuffer may
    * come with its own scale. */
   if (ctx->polygon_stipple_texture)
      loong_stipple_update(ctx, pctx);
}

void
loong_framebuffer_init(struct pipe_context *pctx)
{
   pctx->set_framebuffer_state = loong_set_framebuffer_state;
}
