/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

/* Clear subsystem tests (gallium_review_02 G2-11 / Phase 3 item 5).
 *
 * The clear path has three routes and one oracle:
 *   - a full-surface colour clear rides the blitter's meta draw;
 *   - a scissored clear uses the same meta draw with the blitter's
 *     scissor-enabled state and the requested rectangle (util_blitter_clear_
 *     scissor) - it used to fall back to the CPU per-pixel fill and clear the
 *     whole surface (piglit gl-1.0-scissor-clear);
 *   - the shapes the meta draw cannot represent (integer attachments, a
 *     partial colour mask, layered/mipmapped depth) go to the CPU fill, which
 *     is also the correctness oracle for the two above.
 *
 * The checks below drive all three on the mock winsys and read the captured IB
 * (the scissor pair must be the clear rectangle, never the full surface), the
 * fallback counters (the CPU fill must not have run), and the mock's storage
 * (the CPU fill's tile-2 addressing). */

#include "loong_batch.h"
#include "loong_clear.h"
#include "loong_context.h"
#include "loong_debug.h"
#include "loong_resource.h"
#include "loong_screen.h"
#include "loong_resource_format.h"
#include "loong_transfer.h"
#include "loong_test_mock.h"

#include "pipe/p_state.h"
#include "util/format/u_format.h"
#include "util/u_inlines.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CLEAR_W 8
#define CLEAR_H 5

struct clear_fixture {
   struct loong_context *lctx;
   struct pipe_context *ctx;
   struct pipe_screen *screen;
   struct pipe_resource *target;
   struct pipe_framebuffer_state fb;
};

/* last_level 0 is the linear single-level layout a colour attachment gets now;
 * 1..n keeps the tile-2 plane so the tile-2 CPU clear path stays covered. */
static bool
clear_fixture_init(struct loong_test_env *env, struct clear_fixture *fx,
                   unsigned last_level)
{
   fx->lctx = loong_context(env->ctx);
   fx->ctx = env->ctx;
   fx->screen = env->screen;
   const struct pipe_resource template = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = CLEAR_W,
      .height0 = CLEAR_H,
      .depth0 = 1,
      .array_size = 1,
      .last_level = last_level,
      .nr_samples = 1,
      .usage = PIPE_USAGE_DEFAULT,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   fx->target = fx->screen->resource_create(fx->screen, &template);
   if (!fx->target)
      return false;
   fx->fb = (struct pipe_framebuffer_state){
      .width = CLEAR_W,
      .height = CLEAR_H,
      .nr_cbufs = 1,
      .cbufs[0] = {.format = PIPE_FORMAT_R8_UNORM, .texture = fx->target},
   };
   fx->ctx->set_framebuffer_state(fx->ctx, &fx->fb);
   return fx->lctx->framebuffer_supported;
}

static void
clear_fixture_fini(struct clear_fixture *fx)
{
   if (!fx->screen)
      return;
   fx->ctx->set_framebuffer_state(fx->ctx, NULL);
   pipe_resource_reference(&fx->target, NULL);
   fx->screen = NULL;
}

/* The mock BO's bytes behind a resource, for checking the CPU fill byte for
 * byte (tile-2 addressing means a pixel is not at a linear offset). */
static uint8_t *
clear_bo_bytes(struct loong_resource *resource)
{
   struct mock_bo *bo = (struct mock_bo *)resource->bo;
   return bo ? bo->data : NULL;
}

static void
test_cpu_fill_tile2(struct clear_fixture *fx, struct mock_winsys *mock)
{
   struct loong_resource *resource = loong_resource(fx->target);
   memset(clear_bo_bytes(resource), 0, resource->alloc_size);
   const union pipe_color_union color = {.f = {0.5f, 0, 0, 1}};
   loong_clear_cpu(fx->lctx, PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, NULL,
                   &color, 0.0, 0);
   uint8_t *bytes = clear_bo_bytes(resource);
   const bool tiled = resource->tiled;
   bool fill_ok = bytes != NULL;
   for (unsigned y = 0; fill_ok && y < CLEAR_H; ++y) {
      for (unsigned x = 0; x < CLEAR_W; ++x) {
         uint64_t offset = (uint64_t)y * resource->levels[0].stride + x;
         if (tiled)
            fill_ok &= loong_resource_tile2_offset(resource, 0, x, y, &offset);
         fill_ok &= bytes[offset] == 0x80;
      }
   }
   CHECK(fill_ok,
         tiled ? "the CPU clear writes one packed byte per logical tile-2 pixel"
               : "the CPU clear writes one packed byte per logical linear pixel");
   /* The first row is CLEAR_W bytes and the level row is stride bytes: the tail
    * of it is padding the clear must not touch, in either layout. */
   CHECK(bytes && bytes[resource->levels[0].stride - 1] == 0,
         "the CPU clear leaves the level's row padding untouched");
}

bool loong_transfer_box_valid(const struct pipe_resource *resource,
                             unsigned level, unsigned usage,
                             const struct pipe_box *box);

static bool
ib_has_pair(const struct mock_winsys *mock, uint32_t a, uint32_t b)
{
   for (unsigned d = 0; d + 1 < mock->last_ib_size / 4; ++d)
      if (mock->last_ib[d] == a && mock->last_ib[d + 1] == b)
         return true;
   return false;
}

static void
test_scissored_clear(struct clear_fixture *fx, struct mock_winsys *mock)
{
   const uint64_t cpu_calls =
      fx->lctx->stats.fallback_calls[LOONG_FALLBACK_CLEAR];
   const uint64_t cpu_scissor =
      fx->lctx->stats.clear_cpu_reason[LOONG_CLEAR_CPU_SCISSOR];
   const uint64_t sync_before = fx->lctx->stats.draws_sync;
   const uint64_t async_before = fx->lctx->stats.draws_async;

   /* A sentinel application scissor outside the surface: the clear must not
    * leak its rectangle into this state, and an inverted rectangle would be
    * equally observable on later draws. */
   const struct pipe_scissor_state app_scissor = {.minx = 9, .miny = 9,
                                                  .maxx = 10, .maxy = 10};
   fx->ctx->set_scissor_states(fx->ctx, 0, 1, &app_scissor);
   const struct pipe_scissor_state clear_rect = {.minx = 1, .miny = 1,
                                                 .maxx = 4, .maxy = 3};
   const union pipe_color_union color = {.f = {0, 0, 0, 1}};
   fx->ctx->clear(fx->ctx, PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, &clear_rect,
                  &color, 1.0, 0);
   loong_test_flush_batch(fx->ctx);

   /* The viewport record packs the clip as min_x|max_x<<16,
    * min_y|max_y<<16 in words 6 and 7. */
   const bool saw_rect = ib_has_pair(mock, 0x00040001u, 0x00030001u);
   const bool saw_full = ib_has_pair(mock, 0x00080000u, 0x00050000u);
   CHECK(fx->lctx->stats.fallback_calls[LOONG_FALLBACK_CLEAR] == cpu_calls &&
            fx->lctx->stats.clear_cpu_reason[LOONG_CLEAR_CPU_SCISSOR] ==
               cpu_scissor,
         "a scissored clear does not fall back to the CPU fill");
   CHECK(fx->lctx->stats.draws_async == async_before + 1 &&
            fx->lctx->stats.draws_sync == sync_before,
         "the scissored clear runs as one asynchronous meta draw by default");
   CHECK(saw_rect && !saw_full,
         "the clear meta draw carries the scissor rectangle, not the full "
         "surface");
   CHECK(fx->lctx->scissor_valid &&
            fx->lctx->scissor.minx == app_scissor.minx &&
            fx->lctx->scissor.miny == app_scissor.miny &&
            fx->lctx->scissor.maxx == app_scissor.maxx &&
            fx->lctx->scissor.maxy == app_scissor.maxy,
         "the meta draw restores the application's scissor state");

   /* Control: without a scissor the same meta draw emits the full-surface
    * pair, which is what makes the scan above a witness for the scissor. */
   fx->ctx->clear(fx->ctx, PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, NULL, &color,
                  1.0, 0);
   loong_test_flush_batch(fx->ctx);
   CHECK(ib_has_pair(mock, 0x00080000u, 0x00050000u) &&
            !ib_has_pair(mock, 0x00040001u, 0x00030001u),
         "an unscissored clear emits the full-surface clip");

   /* LOONG_CLEAR_ASYNC=0 keeps the previous synchronous control path; the A/B
    * switch is what the measured decision in Phase 2 item 6 rests on. */
   const uint64_t sync_ctl = fx->lctx->stats.draws_sync;
   const uint64_t reason_ctl =
      fx->lctx->stats.sync_reason[LOONG_SYNC_BLIT_CLEAR];
   loong_dbg.clear_async = 0;
   fx->ctx->clear(fx->ctx, PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, &clear_rect,
                  &color, 1.0, 0);
   loong_dbg.clear_async = 1;
   loong_test_flush_batch(fx->ctx);
   CHECK(fx->lctx->stats.draws_sync == sync_ctl + 1 &&
            fx->lctx->stats.sync_reason[LOONG_SYNC_BLIT_CLEAR] ==
               reason_ctl + 1,
         "LOONG_CLEAR_ASYNC=0 restores the synchronous clear control path");
   fx->ctx->set_scissor_states(fx->ctx, 0, 0, NULL);
}

static void
test_clear_texture(struct clear_fixture *fx, struct mock_winsys *mock)
{
   /* pipe->clear_texture takes the value in the resource's format, so an
    * R8 UNORM clear is one packed byte (0.25 -> 64), not a float colour. */
   const uint8_t value = 0x40;
   const struct pipe_box box = {.width = CLEAR_W, .height = CLEAR_H,
                                .depth = 1};
   fx->ctx->clear_texture(fx->ctx, fx->target, 0, &box, &value);
   loong_test_flush_batch(fx->ctx);

   struct pipe_transfer *transfer = NULL;
   const uint8_t *map = fx->ctx->texture_map(fx->ctx, fx->target, 0,
                                             PIPE_MAP_READ, &box, &transfer);
   const struct loong_resource *resource = loong_resource(fx->target);
   bool matches = map && transfer &&
                  transfer->stride == resource->levels[0].stride;
   for (unsigned y = 0; matches && y < CLEAR_H; ++y)
      for (unsigned x = 0; x < CLEAR_W; ++x)
         matches &= map[y * transfer->stride + x] == 0x40;
   CHECK(matches, "clear_texture writes the requested value into the level");
   if (transfer)
      fx->ctx->texture_unmap(fx->ctx, transfer);
}

int
main(void)
{
   struct loong_test_env env;
   if (!loong_test_env_init(&env)) {
      fprintf(stderr, "FAIL: create the mock screen and context\n");
      return 1;
   }
   struct clear_fixture fx = {0};
   if (!clear_fixture_init(&env, &fx, 0)) {
      fprintf(stderr, "FAIL: set up the clear render target\n");
      loong_test_env_fini(&env);
      return 1;
   }

   test_cpu_fill_tile2(&fx, &env.mock);
   test_scissored_clear(&fx, &env.mock);
   test_clear_texture(&fx, &env.mock);

   clear_fixture_fini(&fx);

   /* The same CPU fill on a tile-2 plane (a mip chain keeps tile-2): the
    * addressing rule is what this test is about, and both layouts must write
    * exactly one byte per logical pixel. */
   struct clear_fixture tiled_fx = {0};
   if (!clear_fixture_init(&env, &tiled_fx, 1)) {
      fprintf(stderr, "FAIL: set up the tile-2 clear render target\n");
      loong_test_env_fini(&env);
      return 1;
   }
   test_cpu_fill_tile2(&tiled_fx, &env.mock);
   clear_fixture_fini(&tiled_fx);
   loong_test_env_fini(&env);
   if (loong_test_failures) {
      fprintf(stderr, "%u loong clear checks failed\n", loong_test_failures);
      return 1;
   }
   printf("loong clear checks passed\n");
   return 0;
}
