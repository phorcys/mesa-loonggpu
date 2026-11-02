/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loong_context.h"
#include "loong_debug.h"

#include "loong_batch.h"
#include "loong_blit.h"
#include "loong_framebuffer.h"
#include "loong_draw.h"
#include "loong_program.h"
#include "loong_resource.h"
#include "loong_screen.h"
#include "loong_state.h"
#include "loong_transfer.h"
#include "util/u_memory.h"
#include "util/u_framebuffer.h"
#include "util/u_inlines.h"
#include "util/u_upload_mgr.h"

#include <errno.h>
#include <loonggpu_drm.h>
#include <stdio.h>

void
loong_context_clear_shader_pair(struct loong_context *ctx)
{
   if (!ctx)
      return;

   ctx->prepared_vs = NULL;
   ctx->prepared_gs = NULL;
   ctx->prepared_fs = NULL;
   /* Dropping the pair must also drop the cache that says which keys produced
    * it (loong_prepared_pair_cache): the generation counter alone cannot see
    * a clear, because a shader deleted while bound clears the pair without
    * touching any setter. */
   if (ctx->prepared_cache)
      ctx->prepared_cache->valid = false;
}

int
loong_context_query_reset(struct pipe_context *pctx, uint32_t *state,
                          uint32_t *hangs)
{
   if (state)
      *state = 0;
   if (hangs)
      *hangs = 0;
   if (!pctx)
      return -EINVAL;

   struct loong_context *ctx = loong_context(pctx);
   struct loong_screen *screen = loong_screen(pctx->screen);
   return screen->ws->cs_context_query_reset(ctx->cs, state, hangs);
}

/* Gallium's device-reset query.  The kernel reports per-context reset status
 * (LOONGGPU_CTX_*_RESET) and the winsys forwards it; a driver that exposes a
 * reset status is allowed to advertise GLX_ARB_create_context_robustness and
 * accept GLX_CONTEXT_RESET_NOTIFICATION_STRATEGY_ARB, or a robust context
 * request is refused with BadValue (dri_context.c checks
 * screen->has_reset_status_query, which mirrors
 * caps->device_reset_status_query). */
static enum pipe_reset_status
loong_get_device_reset_status(struct pipe_context *pctx)
{
   /* A local submission/cache-access failure is sticky even when the legacy
    * kernel query reports no reset.  Do not hide loss from the state tracker.
    */
   struct loong_context *ctx = loong_context(pctx);
   if (ctx->lost || ctx->acceptance_unknown)
      return PIPE_UNKNOWN_CONTEXT_RESET;
   uint32_t state = LOONGGPU_CTX_NO_RESET;
   uint32_t hangs = 0;
   if (loong_context_query_reset(pctx, &state, &hangs) != 0)
      return PIPE_UNKNOWN_CONTEXT_RESET;

   switch (state) {
   case LOONGGPU_CTX_GUILTY_RESET:
      return PIPE_GUILTY_CONTEXT_RESET;
   case LOONGGPU_CTX_INNOCENT_RESET:
      return PIPE_INNOCENT_CONTEXT_RESET;
   case LOONGGPU_CTX_UNKNOWN_RESET:
      return PIPE_UNKNOWN_CONTEXT_RESET;
   case LOONGGPU_CTX_NO_RESET:
   default:
      return PIPE_NO_RESET;
   }
}

/* Remove a context from the screen's context list.
 * loong_screen_has_queued_work() walks that list and reads each context's batch
 * state, so a context must be unlinked before it is freed - both on the normal
 * teardown path and on the create-time failure paths. */
static void
loong_context_unlink(struct loong_screen *screen, struct loong_context *ctx)
{
   simple_mtx_lock(&screen->context_lock);
   for (struct loong_context **link = &screen->contexts; *link;
        link = &(*link)->next_context) {
      if (*link == ctx) {
         *link = ctx->next_context;
         break;
      }
   }
   simple_mtx_unlock(&screen->context_lock);
}

static void
loong_context_destroy(struct pipe_context *pctx)
{
   free(loong_context(pctx)->state_objects);

   struct loong_context *ctx = loong_context(pctx);
   struct loong_screen *screen = loong_screen(pctx->screen);

   if (!loong_draw_fini(ctx))
      return;
   loong_blit_fini(ctx);
   loong_transfer_context_fini(pctx);
   loong_state_fini(ctx);
   u_upload_destroy(ctx->base.stream_uploader);
   util_unreference_framebuffer_state(&ctx->framebuffer);
   loong_context_clear_shader_pair(ctx);
   for (unsigned stage = 0; stage < MESA_SHADER_STAGES; ++stage) {
      for (unsigned slot = 0; slot < LOONG_MAX_UBO_BINDINGS; ++slot)
         pipe_resource_reference(
            &ctx->ubo_bindings[stage][slot].buffer, NULL);
      for (unsigned slot = 0; slot < LOONG_MAX_SHADER_BUFFERS; ++slot)
         pipe_resource_reference(
            &ctx->ssbo_bindings[stage][slot].buffer, NULL);
      /* The mirror the blitter saves and restores around its clear passes
       * takes a reference per bound constant buffer (loong_state.c); without
       * this release one BO and its VA stay alive per still-bound slot for the
       * life of the process. */
      for (unsigned slot = 0; slot < LOONG_MAX_CONSTANT_BUFFERS; ++slot)
         pipe_resource_reference(
            &ctx->constant_buffers[stage][slot].buffer, NULL);
   }
   /* Leave the screen's context list BEFORE the final drain: this context
    * has just been flushed, waited for and torn down, so it must not hold
    * its own parked resources back. */
   loong_context_unlink(screen, ctx);
   int ret = screen->ws->cs_context_destroy(ctx->cs);
   if (ret)
      loong_loge("CS context destroy failed (%d)", ret);
   /* Nothing can queue or read a buffer any more: loong_draw_fini() flushed
    * and waited for every submission, and the stream uploader, the framebuffer
    * state, the shader pair and the UBO/SSBO bindings released just above were
    * the last holders of resources whose destruction loong_resource_destroy()
    * parks on the screen.  The drain therefore runs after those releases: a
    * resource released afterwards stays parked until the screen goes away, one
    * leaked BO and VA mapping per destroyed context. */
   if (!screen->contexts) {
      /* The last context just left: no submission can reference anything now,
       * so the retirement grace that protects a running pipe is moot. */
      loong_screen_release_parked(screen);
   } else {
      loong_screen_drain_pending_destroy(screen);
   }
   FREE(ctx->prepared_cache);
   FREE(ctx);
}

/* The LG200 rasteriser uses one fixed four-position pattern for every
 * multisample attachment (2x exposes the first two).  Without the callback the
 * GL frontend reports (0.5, 0.5) for every sample. */
static void
loong_get_sample_position(struct pipe_context *pctx, unsigned samples,
                          unsigned index, float *out_value)
{
   /* The four points are the ones the rasteriser covers; the order is the one
    * the coverage read-back reports, not the order a sorting of the coordinates
    * suggests.  A fragment rendered under sample-mask bit i lands on
    * positions[(1,3,0,2)[i]], so the sample-mask mapping and this table are
    * inconsistent unless the permutation is applied.  The 2x pattern is the
    * first two entries in the same order. */
   static const float positions[4][2] = {
      { 0.375f, 0.84375f },
      { 0.875f, 0.59375f },
      { 0.125f, 0.34375f },
      { 0.625f, 0.09375f },
   };
   if (index < ARRAY_SIZE(positions) && index < samples) {
      out_value[0] = positions[index][0];
      out_value[1] = positions[index][1];
   } else {
      out_value[0] = out_value[1] = 0.5f;
   }
}

struct pipe_context *
loong_context_create(struct pipe_screen *screen, void *priv, unsigned flags)
{
   struct loong_context *ctx = CALLOC_STRUCT(loong_context);
   if (!ctx)
      return NULL;
   ctx->prepared_cache = CALLOC_STRUCT(loong_prepared_pair_cache);
   if (!ctx->prepared_cache) {
      FREE(ctx);
      return NULL;
   }

   struct loong_screen *lscreen = loong_screen(screen);
   int ret = lscreen->ws->cs_context_create(lscreen->ws, &ctx->cs);
   if (ret || !ctx->cs) {
      FREE(ctx->prepared_cache);
      FREE(ctx);
      return NULL;
   }

   ctx->base.screen = screen;
   ctx->base.priv = priv;
   ctx->is_gles = (flags & PIPE_CONTEXT_NO_LOD_BIAS) != 0;
   ctx->base.destroy = loong_context_destroy;
   ctx->state_objects =
      calloc(LOONG_STATE_OBJECT_SLOTS, sizeof(*ctx->state_objects));
   if (!ctx->state_objects) {
      ralloc_free(ctx);
      return NULL;
   }
   ctx->base.get_sample_position = loong_get_sample_position;
   ctx->base.get_device_reset_status = loong_get_device_reset_status;
   ctx->framebuffer_supported = true;
   ctx->sample_mask = ~0u;
   loong_framebuffer_init(&ctx->base);
   loong_program_init(&ctx->base);
   loong_resource_context_init(&ctx->base);
   loong_state_init(ctx);
   loong_query_init(ctx);
   ret = loong_draw_init(ctx);
   if (ret) {
      loong_loge("draw init failed (%d)", ret);
      lscreen->ws->cs_context_destroy(ctx->cs);
      FREE(ctx);
      return NULL;
   }
   ctx->base.stream_uploader = u_upload_create_default(&ctx->base);
   if (!ctx->base.stream_uploader) {
      loong_draw_fini(ctx);
      lscreen->ws->cs_context_destroy(ctx->cs);
      FREE(ctx);
      return NULL;
   }
   ctx->base.const_uploader = ctx->base.stream_uploader;
   /* Publish this context on the screen before it can queue anything: the
    * screen-wide drain has to see it (see loong_screen_has_queued_work). */
   simple_mtx_lock(&lscreen->context_lock);
   ctx->next_context = lscreen->contexts;
   lscreen->contexts = ctx;
   simple_mtx_unlock(&lscreen->context_lock);
   if (!loong_blit_init(ctx)) {
      /* The context is already on the screen's list, so unlink it before
       * freeing: otherwise a later loong_screen_has_queued_work() walk
       * dereferences freed memory.  The two failures above run before
       * publication and do not need this. */
      loong_context_unlink(lscreen, ctx);
      u_upload_destroy(ctx->base.stream_uploader);
      loong_draw_fini(ctx);
      lscreen->ws->cs_context_destroy(ctx->cs);
      FREE(ctx);
      return NULL;
   }

   return &ctx->base;
}
