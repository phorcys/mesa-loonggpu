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
#include "loong_context_error.h"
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
#include <errno.h>
#include <stdlib.h>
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

static void
test_cpu_clear_spans(struct loong_test_env *env)
{
   struct pipe_resource tmpl = {
      .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 303, .height0 = 4, .depth0 = 1, .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_LINEAR,
   };
   struct pipe_resource *target = env->screen->resource_create(env->screen, &tmpl);
   CHECK(target, "create padded colour target");
   if (!target)
      return;
   struct pipe_framebuffer_state fb = {
      .width = tmpl.width0, .height = tmpl.height0, .nr_cbufs = 1,
      .cbufs[0] = {.texture = target, .format = tmpl.format},
   };
   env->ctx->set_framebuffer_state(env->ctx, &fb);
   struct loong_resource *r = loong_resource(target);
   uint32_t *data = (uint32_t *)clear_bo_bytes(r);
   memset(data, 0x55, r->alloc_size);
   const struct pipe_scissor_state scissor = {
      .minx = 3, .miny = 1, .maxx = 302, .maxy = 3,
   };
   const union pipe_color_union color = {.f = {1, 0, 1, 1}};
   loong_clear_cpu(loong_context(env->ctx), PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA,
                   0, &scissor, &color, 0, 0);
   const unsigned pitch = r->levels[0].stride / 4;
   bool ok = true;
   for (unsigned i = 0; i < r->alloc_size / 4; ++i) {
      bool inside = i / pitch >= 1 && i / pitch < 3 &&
                    i % pitch >= 3 && i % pitch < 302;
      ok &= data[i] == (inside ? 0xffff00ffu : 0x55555555u);
   }
   CHECK(ok, "pattern tail and scissor preserve row padding and neighbours");
   env->ctx->set_framebuffer_state(env->ctx, NULL);
   pipe_resource_reference(&target, NULL);

   tmpl.format = PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
   tmpl.bind = PIPE_BIND_DEPTH_STENCIL;
   tmpl.width0 = tmpl.height0 = 64;
   target = env->screen->resource_create(env->screen, &tmpl);
   CHECK(target, "create Z32F_S8 target");
   if (!target)
      return;
   fb = (struct pipe_framebuffer_state) {
      .width = 64, .height = 64,
      .zsbuf = {.texture = target, .format = tmpl.format},
   };
   env->ctx->set_framebuffer_state(env->ctx, &fb);
   r = loong_resource(target);
   data = (uint32_t *)clear_bo_bytes(r);
   memset(data, 0x55, r->alloc_size);
   loong_clear_cpu(loong_context(env->ctx), PIPE_CLEAR_DEPTH, 0, 0,
                   NULL, NULL, 0.5, 0);
   ok = true;
   for (unsigned y = 0; y < 64; ++y) {
      for (unsigned x = 0; x < 64; ++x) {
         uint64_t offset;
         ok &= loong_resource_tile2_offset(r, 0, x, y, &offset) &&
               data[offset / 4] == 0x3f000000u &&
               data[offset / 4 + 1] == 0x55555555u;
      }
   }
   CHECK(ok, "Z32F_S8 depth clear preserves every stencil word");
   env->ctx->set_framebuffer_state(env->ctx, NULL);
   pipe_resource_reference(&target, NULL);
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
test_packed_depth_stencil(struct clear_fixture *fx)
{
   const struct pipe_resource tmpl = {
      .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_S8_UINT_Z24_UNORM,
      .width0 = CLEAR_W, .height0 = CLEAR_H, .depth0 = 1, .array_size = 1,
      .bind = PIPE_BIND_DEPTH_STENCIL,
   };
   struct pipe_resource *zs = fx->screen->resource_create(fx->screen, &tmpl);
   CHECK(zs && loong_resource(zs)->tiling_mode == 2, "create tiled D24S8");
   if (!zs)
      return;
   struct pipe_framebuffer_state fb = fx->fb;
   fb.zsbuf = (struct pipe_surface){.texture = zs, .format = tmpl.format};
   fx->ctx->set_framebuffer_state(fx->ctx, &fb);
   struct loong_context *ctx = fx->lctx;
   const unsigned failures = ctx->draw_failures;
   fx->ctx->clear(fx->ctx, PIPE_CLEAR_DEPTHSTENCIL, 0, 0xff, NULL, NULL, 0.5, 0xab);
   CHECK(ctx->batch_render_target_count == 1 && ctx->batch_render_targets[0] == zs &&
         ctx->draw_failures == failures, "packed clear targets only the depth BO");
   CHECK(ctx->framebuffer.nr_cbufs == 1 && ctx->framebuffer.cbufs[0].texture == fx->target &&
         ctx->framebuffer.zsbuf.texture == zs && ctx->framebuffer.zsbuf.format == tmpl.format,
         "packed clear restores color and depth attachments");
   loong_test_flush_batch(fx->ctx);
   fx->ctx->set_framebuffer_state(fx->ctx, &fx->fb);
   pipe_resource_reference(&zs, NULL);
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

/* These callbacks model the exclusion interval, not a replacement backend.
 * Mapping user storage outside START/END, reversed acquisition/cleanup and
 * lost failure propagation are independently observable. */
struct loong_cpu_lease { struct loong_bo *bo; unsigned access; };
static struct {
   struct loong_cpu_lease leases[2];
   unsigned active, begins, ends, maps;
   unsigned fail_begin, fail_map, null_map, fail_end;
   bool fail_unmap;
   struct loong_bo *dst;
   int (*map)(struct loong_bo *, void **);
   int (*unmap)(struct loong_bo *);
   struct loong_winsys *ws;
   int (*create)(struct loong_winsys *, uint64_t, uint64_t,
                 enum loong_bo_domain, unsigned, struct loong_bo **);
} cpu;

static int
fallback_create(struct loong_winsys *ws, uint64_t size, uint64_t alignment,
                 enum loong_bo_domain domain, unsigned flags, struct loong_bo **out)
{
   CHECK(alignment <= ws->get_info(ws)->min_alignment,
         "surface GPU alignment is not requested for physical BO backing");
   return cpu.create(ws, size, alignment, domain, flags, out);
}

static int
fallback_begin(struct loong_bo *bo, uint64_t offset, uint64_t size,
                unsigned access, uint64_t timeout, struct loong_cpu_lease **out)
{
   *out = NULL;
   cpu.begins++;
   CHECK(offset == 0 && size == cpu.ws->bo_get_size(bo) && timeout > 0,
         "fallback START covers whole canonical BO with bounded local wait");
   const unsigned expected = bo == cpu.dst ? LOONG_CPU_READ | LOONG_CPU_WRITE
                                           : LOONG_CPU_READ;
   CHECK(access == expected, "fallback preserves destination bytes under RW lease");
   if (cpu.active)
      CHECK(cpu.ws->bo_get_id(cpu.leases[cpu.active - 1].bo) <
            cpu.ws->bo_get_id(bo), "two BO leases acquire in stable identity order");
   if (cpu.fail_begin == cpu.begins) return -EBUSY;
   CHECK(cpu.active < 2, "aliases never take a second lease");
   if (cpu.active >= 2) return -EDEADLK;
   *out = &cpu.leases[cpu.active++];
   **out = (struct loong_cpu_lease){bo, access};
   return 0;
}

static int
fallback_end(struct loong_cpu_lease *lease)
{
   CHECK(cpu.active && lease == &cpu.leases[cpu.active - 1],
         "fallback END releases in reverse acquisition order");
   if (cpu.active) cpu.active--;
   cpu.ends++;
   return cpu.ends == cpu.fail_end ? -EIO : 0;
}

static int
fallback_map(struct loong_bo *bo, void **ptr)
{
   bool leased = false;
   for (unsigned i = 0; i < cpu.active; i++)
      leased |= cpu.leases[i].bo == bo;
   CHECK(leased, "CPU mapping only occurs inside its access lease");
   cpu.maps++;
   *ptr = NULL;
   if (cpu.maps == cpu.fail_map) return -EIO;
   int ret = cpu.map(bo, ptr);
   if (cpu.maps == cpu.null_map) *ptr = NULL;
   return ret;
}

static int
fallback_unmap(struct loong_bo *bo)
{
   bool leased = false;
   for (unsigned i = 0; i < cpu.active; i++)
      leased |= cpu.leases[i].bo == bo;
   CHECK(leased, "mapping is released before END");
   int ret = cpu.unmap(bo);
   return cpu.fail_unmap ? -EIO : ret;
}

static void
fallback_reset(struct loong_test_env *env, struct loong_bo *dst)
{
   CHECK(!cpu.active, "previous fallback leaves no stack lease");
   cpu.active = cpu.begins = cpu.ends = cpu.maps = 0;
   cpu.fail_begin = cpu.fail_map = cpu.null_map = cpu.fail_end = 0;
   cpu.fail_unmap = false;
   cpu.dst = dst;
   /* This fixture never submits GPU work. Clear the injected failure only
    * between independent host cases; production contexts remain latched. */
   loong_context(env->ctx)->error = 0;
   loong_context(env->ctx)->lost = false;
}

static void
test_cpu_fallback_leases(void)
{
   struct loong_test_env env = {0};
   CHECK(loong_test_env_init(&env), "create isolated CPU fallback fixture");
   if (!env.ctx) return;
   cpu.ws = &env.mock.base;
   cpu.create = cpu.ws->bo_create;
   cpu.ws->bo_create = fallback_create;
   struct clear_fixture fx = {0};
   CHECK(clear_fixture_init(&env, &fx, 0), "create leased clear surface");
   if (!fx.target) { loong_test_env_fini(&env); return; }
   struct loong_resource *res = loong_resource(fx.target);
   cpu.ws = &env.mock.base;
   cpu.map = cpu.ws->bo_map;
   cpu.unmap = cpu.ws->bo_unmap;
   cpu.ws->bo_cpu_access_begin = fallback_begin;
   cpu.ws->bo_cpu_access_end = fallback_end;
   cpu.ws->bo_map = fallback_map;
   cpu.ws->bo_unmap = fallback_unmap;
   const union pipe_color_union color = {.f = {0.5, 0, 0, 1}};
   for (unsigned fault = 0; fault < 6; fault++) {
      fallback_reset(&env, res->bo);
      if (fault == 1) cpu.fail_begin = 1;
      if (fault == 2) cpu.fail_map = 1;
      if (fault == 3) cpu.null_map = 1;
      if (fault == 4) cpu.fail_end = 1;
      if (fault == 5) cpu.fail_unmap = true;
      memset(clear_bo_bytes(res), 0x29, res->alloc_size);
      unsigned unmaps = env.mock.bo_unmaps;
      loong_clear_cpu(fx.lctx, PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, NULL,
                     &color, 0, 0);
      CHECK(cpu.begins == 1 && cpu.ends == (fault == 1 ? 0 : 1) && !cpu.active,
            "clear pairs access on success, rejection, map and END errors");
      CHECK(env.mock.bo_unmaps - unmaps == (fault == 1 || fault == 2 ? 0 : 1),
            "clear balances successful map including NULL mapping");
      CHECK(!!loong_context_error(fx.lctx) == !!fault &&
            fx.lctx->lost == (fault >= 4), "clear failure is visible to later flush");
      CHECK(clear_bo_bytes(res)[0] == (fault >= 1 && fault <= 3 ? 0x29 : 0x80),
            "failed admission or mapping never writes clear bytes");
      if (fault) {
         unsigned calls = cpu.begins;
         loong_clear_cpu(fx.lctx, PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, NULL,
                        &color, 0, 0);
         CHECK(cpu.begins == calls, "latched clear error prevents retry");
      }
   }
   fallback_reset(&env, res->bo);
   test_cpu_fill_tile2(&fx, &env.mock);
   CHECK(cpu.begins == 1 && cpu.ends == 1, "normal clear oracle runs with lease");
   /* Force the checked layout failure after mapping and verify its cleanup. */
   fallback_reset(&env, res->bo);
   const uint64_t saved_size = res->layout_size;
   res->layout_size = 0;
   loong_clear_cpu(fx.lctx, PIPE_CLEAR_COLOR0, PIPE_MASK_RGBA, 0, NULL,
                  &color, 0, 0);
   res->layout_size = saved_size;
   CHECK(cpu.begins == 1 && cpu.ends == 1 && !cpu.active,
         "layout rejection also ends clear access");

   /* Allocate before installing map instrumentation for the new resources. */
   cpu.ws->bo_map = cpu.map;
   cpu.ws->bo_unmap = cpu.unmap;
   struct pipe_resource desc = {.target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_S8_UINT_Z24_UNORM, .width0 = 8, .height0 = 8,
      .depth0 = 1, .array_size = 1, .nr_samples = 4,
      .nr_storage_samples = 4, .bind = PIPE_BIND_DEPTH_STENCIL};
   struct pipe_resource *src = env.screen->resource_create(env.screen, &desc);
   struct pipe_resource *dst = env.screen->resource_create(env.screen, &desc);
   CHECK(src && dst, "create per-sample copy resources");
   cpu.ws->bo_map = fallback_map;
   cpu.ws->bo_unmap = fallback_unmap;
   if (src && dst) {
      struct loong_resource *sr = loong_resource(src), *dr = loong_resource(dst);
      CHECK(!(sr->gpu_address % (1024 * 1024)) &&
            !(dr->gpu_address % (1024 * 1024)), "MSAA GPU VA keeps 1 MiB alignment");
      struct loong_msaa_sample_copy copy = {.src = src, .dst = dst,
         .src_box = {.width = 8, .height = 8, .depth = 1},
         .dst_box = {.width = 8, .height = 8, .depth = 1}, .aspect_mask = 0xffffff00};
      for (unsigned fault = 0; fault < 8; fault++) {
         fallback_reset(&env, dr->bo);
         if (fault == 1 || fault == 2) cpu.fail_begin = fault;
         if (fault == 3 || fault == 4) cpu.fail_map = fault - 2;
         if (fault == 5 || fault == 6) cpu.fail_end = fault - 4;
         if (fault == 7) cpu.null_map = 2;
         uint32_t *s = (uint32_t *)clear_bo_bytes(sr);
         uint32_t *d = (uint32_t *)clear_bo_bytes(dr);
         for (unsigned i = 0; i < sr->alloc_size / 4; i++) s[i] = (i << 8) | 0xab;
         memset(d, 0x35, dr->alloc_size);
         bool ok = loong_msaa_depth_copy_samples(env.ctx, &copy);
         CHECK(ok == !fault && !cpu.active, "copy reports failure and releases all leases");
         CHECK(cpu.ends == (fault == 1 ? 0 : fault == 2 || fault == 3 ? 1 : 2),
               "copy cleans first lease when second acquisition or mapping fails");
         bool bytes_ok = true;
         for (unsigned i = 0; i < dr->alloc_size / 4; i++) {
            /* 8x8 has two 4-row groups, each two 256-byte tiles.
             * The padded pitch separates the groups; the gap is a canary. */
            const unsigned group_words = dr->levels[0].stride * 4;
            bool visible = i < 128 || (i >= group_words && i < group_words + 128);
            bool copied = (!fault || fault == 5 || fault == 6) && visible;
            uint32_t expected = copied ? (i << 8) | 0x35 : 0x35353535;
            bytes_ok &= d[i] == expected;
         }
         CHECK(bytes_ok, "copy preserves stencil, per-sample words and allocation canary");
         CHECK(!!loong_context_error(fx.lctx) == !!fault,
               "copy failure propagates to context");
      }
      fallback_reset(&env, sr->bo);
      copy.src = dst; copy.dst = src;
      CHECK(loong_msaa_depth_copy_samples(env.ctx, &copy) && cpu.begins == 2 &&
            cpu.ends == 2, "reverse copy uses same stable BO acquisition order");
      fallback_reset(&env, sr->bo);
      struct loong_resource alias = *sr; /* borrowed resource view, no new owner */
      copy.src = &alias.base; copy.dst = src;
      CHECK(loong_msaa_depth_copy_samples(env.ctx, &copy) && cpu.begins == 1 &&
            cpu.ends == 1 && cpu.maps == 1, "same-BO copy takes exactly one RW lease");
   }
   cpu.ws->bo_map = cpu.map;
   cpu.ws->bo_unmap = cpu.unmap;
   cpu.ws->bo_cpu_access_begin = NULL;
   cpu.ws->bo_cpu_access_end = NULL;
   pipe_resource_reference(&src, NULL);
   pipe_resource_reference(&dst, NULL);
   clear_fixture_fini(&fx);
   loong_test_env_fini(&env);
}

static void
test_depth_tile_batch(struct loong_test_env *env)
{
   const struct pipe_resource tmpl = {
      .target = PIPE_TEXTURE_2D_ARRAY, .format = PIPE_FORMAT_Z32_FLOAT,
      .width0 = 128, .height0 = 64, .depth0 = 1, .array_size = 4,
      .bind = PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *res = env->screen->resource_create(env->screen, &tmpl);
   CHECK(res, "create layered D32 clear target");
   if (!res)
      return;
   struct loong_context *ctx = loong_context(env->ctx);
   const bool saved = env->mock.info.has_bpipe_queue;
   env->mock.info.has_bpipe_queue = true;
   const struct pipe_box box = {
      .x = 4, .y = 8, .z = 1, .width = 120, .height = 52, .depth = 2,
   };
   const float value = 0.5f;
   env->ctx->clear_texture(env->ctx, res, 0, &box, &value);
   CHECK(ctx->batch_bpipe && ctx->batch_draw_count == 2,
         "two tile-aligned depth slices share a BPIPE batch");
   CHECK(loong_batch_flush_sync(ctx), "retire the layered fill");
   env->mock.info.has_bpipe_queue = saved;
   pipe_resource_reference(&res, NULL);
}

int
main(void)
{
   test_cpu_fallback_leases();
   struct loong_test_env env = {0};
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
   test_packed_depth_stencil(&fx);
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
   test_cpu_clear_spans(&env);
   test_depth_tile_batch(&env);
   loong_test_env_fini(&env);
   if (loong_test_failures) {
      fprintf(stderr, "%u loong clear checks failed\n", loong_test_failures);
      return 1;
   }
   printf("loong clear checks passed\n");
   return 0;
}
