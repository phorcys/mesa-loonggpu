/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

/* Resource access / transfer subsystem tests (gallium_review_02 Phase 1 items
 * 1 and 3, Phase 3 item 5): the screen-wide BO access tracker (a CPU read of
 * a GPU-read resource does not wait, a CPU write of it does, a CPU read of a
 * GPU-written one does) and the whole-resource discard rename, which swaps the
 * BO/VA pair instead of waiting and keeps the old pair mapped until the
 * submissions that name it retire.  Runs on the mock winsys with an
 * unsignalled fence, which is what makes each wait observable. */

#include "loong_batch.h"
#include "loong_context.h"
#include "loong_resource.h"
#include "loong_screen.h"
#include "loong_test_mock.h"

#include "pipe/p_state.h"
#include "util/u_inlines.h"

#include <stdint.h>

#include "util/half_float.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

struct loong_cpu_lease { struct loong_bo *bo; unsigned access; };
static unsigned cpu_begins, cpu_ends;
static int cpu_begin_error;
static int cpu_end_result;
static int test_cpu_begin(struct loong_bo *bo, uint64_t offset, uint64_t size,
                           unsigned access, uint64_t timeout,
                           struct loong_cpu_lease **lease)
{
   (void)timeout;
   *lease = NULL;
   if (cpu_begin_error) return cpu_begin_error;
   CHECK(bo && !offset && size && (access & (LOONG_CPU_READ | LOONG_CPU_WRITE)),
         "CPU access carries its BO, checked range and direction");
   *lease = calloc(1, sizeof(**lease));
   if (!*lease) return -ENOMEM;
   **lease = (struct loong_cpu_lease){.bo = bo, .access = access};
   cpu_begins++;
   return 0;
}
static int test_cpu_end(struct loong_cpu_lease *lease)
{
   CHECK(lease && lease->bo, "CPU end retains the exact access owner");
   free(lease);
   cpu_ends++;
   return cpu_end_result;
}

static void test_transfer_cpu_lease(struct loong_test_env *env)
{
   env->mock.base.bo_cpu_access_begin = test_cpu_begin;
   env->mock.base.bo_cpu_access_end = test_cpu_end;
   struct pipe_resource desc = {.target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM, .width0 = 4096, .height0 = 1,
      .depth0 = 1, .array_size = 1, .bind = PIPE_BIND_VERTEX_BUFFER};
   struct pipe_resource *resource = env->screen->resource_create(env->screen, &desc);
   CHECK(resource != NULL, "create CPU lease transfer resource");
   if (!resource) return;
   struct pipe_box box = {.width = 16, .height = 1, .depth = 1};
   struct pipe_transfer *transfer = NULL;
   cpu_begin_error = -EBUSY;
   unsigned maps = env->mock.bo_maps;
   CHECK(!env->ctx->buffer_map(env->ctx, resource, 0, PIPE_MAP_READ, &box, &transfer) &&
         env->mock.bo_maps == maps && !cpu_begins,
         "rejected lease stops before mapping");
   cpu_begin_error = 0;
   env->mock.fail_bo_map = true;
   CHECK(!env->ctx->buffer_map(env->ctx, resource, 0, PIPE_MAP_READ, &box, &transfer) &&
         cpu_begins == 1 && cpu_ends == 1, "map failure releases CPU lease");
   env->mock.fail_bo_map = false;
   void *map = env->ctx->buffer_map(env->ctx, resource, 0, PIPE_MAP_READ, &box, &transfer);
   CHECK(map && transfer && cpu_begins == 2 && cpu_ends == 1,
         "map owns lease through user access");
   if (map && transfer) env->ctx->buffer_unmap(env->ctx, transfer);
   CHECK(cpu_begins == cpu_ends, "unmap ends CPU access once");
   cpu_end_result = -EIO;
   map = env->ctx->buffer_map(env->ctx, resource, 0, PIPE_MAP_READ, &box, &transfer);
   if (map && transfer) env->ctx->buffer_unmap(env->ctx, transfer);
   CHECK(loong_context(env->ctx)->lost && cpu_begins == cpu_ends,
         "failed CPU cache end latches context loss and transfers ownership");
   cpu_end_result = 0;
   loong_context(env->ctx)->lost = false; /* fixture submitted no GPU work */
   pipe_resource_reference(&resource, NULL);
   env->mock.base.bo_cpu_access_begin = NULL;
   env->mock.base.bo_cpu_access_end = NULL;
}

static int unknown_submit(struct loong_cs_context *context,
                           const struct loong_cs_submit *submit,
                           struct loong_fence **fence)
{
   (void)context;
   *fence = NULL;
   CHECK(submit->receipt != NULL, "standalone submit always requests a receipt");
   *submit->receipt = (struct loong_submit_receipt){
      .acceptance = LOONG_SUBMIT_ACCEPTANCE_UNKNOWN, .error = -EFAULT};
   return -EFAULT;
}

static void test_standalone_retention(bool unknown)
{
   struct loong_test_env env;
   CHECK(loong_test_env_init(&env), "create standalone failure fixture");
   if (!env.ctx) return;
   struct loong_context *ctx = loong_context(env.ctx);
   struct pipe_resource desc = {.target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM, .width0 = 4096, .height0 = 1,
      .depth0 = 1, .array_size = 1, .bind = PIPE_BIND_VERTEX_BUFFER};
   struct pipe_resource *resource = env.screen->resource_create(env.screen, &desc);
   CHECK(resource && loong_batch_add_resource(ctx, resource),
         "standalone batch holds the resource before publication");
   if (!resource) { loong_test_env_fini(&env); return; }
   env.mock.fence_signaled = false;
   env.mock.reclaim_safe = false;
   if (unknown) env.mock.base.cs_submit = unknown_submit;
   const uint32_t ib[] = {0xf05};
   const bool accepted = loong_batch_sync_submit(ctx, ib, ARRAY_SIZE(ib));
   struct loong_ib_chunk *chunk = ctx->ib_pool.current;
   CHECK(!accepted && ctx->lost &&
         ctx->batch_resource_count == 1 && resource->reference.count == 2 &&
         chunk && ctx->ib_pool.pages == 1,
         "timeout/unknown acceptance retains resource refs and its IB page");
   const uint32_t before = chunk ? *(uint32_t *)chunk->map : 0;
   const uint64_t pages_before = ctx->ib_pool.pages;
   const uint32_t different[] = {0x12345};
   unsigned creates = env.mock.bo_creates;
   CHECK(before == 0xf05 &&
         !loong_batch_sync_submit(ctx, different, ARRAY_SIZE(different)) &&
         *(uint32_t *)chunk->map == before && env.mock.bo_creates == creates &&
         ctx->ib_pool.pages == pages_before,
         "lost standalone context cannot rewrite or extend its accepted IB");
   if (unknown) {
      CHECK(ctx->acceptance_unknown && !loong_batch_can_reclaim(ctx),
            "unknown acceptance has no reclaim disposition");
   } else {
      env.mock.reset_state = 1;
      uint32_t state, hangs;
      env.mock.base.cs_context_query_reset(ctx->cs, &state, &hangs);
      ctx->reset_observed = true;
      CHECK(!loong_batch_can_reclaim(ctx) && resource->reference.count == 2,
            "reset health without quiescence cannot release the old owners");
      env.mock.reclaim_safe = true;
      CHECK(loong_batch_can_reclaim(ctx), "explicit mock quiescence permits teardown");
   }
   /* Mock fixtures never executed an IB; supply an explicit no-access
    * disposition so test cleanup does not intentionally quarantine storage. */
   ctx->acceptance_unknown = false;
   ctx->lost = false;
   loong_batch_discard(ctx);
   pipe_resource_reference(&resource, NULL);
   loong_test_env_fini(&env);
}

static void
test_tracker_writer_and_capacity(struct pipe_screen *screen,
                                 struct mock_winsys *mock)
{
   struct pipe_resource desc = {
      .target = PIPE_BUFFER, .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 4096, .height0 = 1, .depth0 = 1, .array_size = 1,
      .bind = PIPE_BIND_VERTEX_BUFFER,
   };
   struct pipe_resource *resource = screen->resource_create(screen, &desc);
   CHECK(resource != NULL, "create tracker hazard resource");
   if (!resource)
      return;
   struct loong_screen *ls = loong_screen(screen);
   struct loong_bo *bo = loong_resource(resource)->bo;
   struct mock_fence *fences[7] = {0};
   for (unsigned i = 0; i < 7; ++i) {
      fences[i] = calloc(1, sizeof(*fences[i]));
      CHECK(fences[i] != NULL, "allocate tracker fence");
      if (!fences[i])
         goto finish;
      fences[i]->ws = mock;
      fences[i]->references = 1;
   }

   const struct loong_context *owner1 =
      (const struct loong_context *)(uintptr_t)1;
   CHECK(loong_screen_bo_access_prepare(ls, bo, owner1),
         "prepare writer slot before publication");
   loong_screen_bo_access_record(ls, bo, (struct loong_fence *)fences[0],
                                 owner1, true);
   loong_screen_bo_access_record(ls, bo, (struct loong_fence *)fences[1],
                                 owner1, false);
   struct loong_bo_access_result result;
   CHECK(loong_screen_bo_access_wait(ls, bo, NULL, true, 0, &result) == -1 &&
            result.waited == 1 && loong_screen_bo_access_count(ls, bo) == 2,
         "W then R retains unsignalled writer for CPU read");
   fences[0]->signaled = true;
   CHECK(loong_screen_bo_access_wait(ls, bo, NULL, true, 0, &result) == 1 &&
            loong_screen_bo_access_count(ls, bo) == 1,
         "completed writer clears without erasing later reader");

   for (unsigned i = 2; i < 7; ++i) {
      const struct loong_context *owner =
         (const struct loong_context *)(uintptr_t)(i + 1);
      CHECK(loong_screen_bo_access_prepare(ls, bo, owner),
            "prepare an additional context slot");
      loong_screen_bo_access_record(ls, bo, (struct loong_fence *)fences[i],
                                    owner, false);
   }
   CHECK(loong_screen_bo_access_count(ls, bo) == 6,
         "five additional contexts retain all live references");
   CHECK(loong_screen_bo_access_wait(ls, bo, NULL, false, 0, &result) == -1 &&
            loong_screen_bo_access_count(ls, bo) == 6,
         "failed wait does not evict a capacity-overflow dependency");

   uint32_t shared = 0;
   struct loong_bo *alias = NULL;
   uint64_t imported_size = 0;
   CHECK(mock->base.bo_export(bo, LOONG_BO_HANDLE_SHARED, &shared) == 0 &&
            mock->base.bo_import(&mock->base, LOONG_BO_HANDLE_SHARED, shared,
                                 &alias, &imported_size) == 0 && alias,
         "create a second wrapper for the same backing");
   if (alias) {
      CHECK(loong_screen_bo_access_count(ls, alias) == 6,
            "alias wrapper finds the canonical BO access record");
      loong_screen_bo_access_forget(ls, bo);
      CHECK(loong_screen_bo_access_count(ls, alias) == 6,
            "forgetting one alias retains another alias's live fences");
      mock->base.bo_destroy(alias);
   }

finish:
   loong_screen_bo_access_forget(ls, bo);
   for (unsigned i = 0; i < 7; ++i) {
      struct loong_fence *f = (struct loong_fence *)fences[i];
      mock->base.fence_reference(&f, NULL);
   }
   pipe_resource_reference(&resource, NULL);
}


/* A 16-bit-per-channel colour format rides the RGBA8 carrier (see
 * loong_packed16_convert): a CPU write through transfer_map must round-trip
 * through that conversion.  This is the shape a PBO upload takes -- st maps the
 * destination and texstores into it -- so a broken conversion here is what
 * makes dEQP's texsubimage2d_pbo / teximage3d_pbo 16-bit cases compare wrong.
 * Runs on the mock winsys, so it needs no GPU. */
static void
test_carrier16_roundtrip(struct pipe_context *ctx, struct pipe_screen *screen)
{
   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R16_FLOAT,
      .width0 = 4,
      .height0 = 4,
      .depth0 = 1,
      .array_size = 1,
      .last_level = 0,
      .nr_samples = 1,
      .usage = PIPE_USAGE_DEFAULT,
      .bind = PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *res = screen->resource_create(screen, &templ);
   CHECK(res, "create an R16F 2D texture on the RGBA8 carrier");
   if (!res)
      return;
   const struct pipe_box box = { .width = 4, .height = 4, .depth = 1 };
   struct pipe_transfer *t = NULL;
   uint16_t *map = ctx->texture_map(ctx, res, 0, PIPE_MAP_WRITE, &box, &t);
   CHECK(map && t, "map R16F for write");
   if (map && t) {
      for (unsigned i = 0; i < 16; i++)
         map[i] = _mesa_float_to_half((float)i / 16.0f);
      ctx->texture_unmap(ctx, t);
   }
   t = NULL;
   const uint16_t *rd = ctx->texture_map(ctx, res, 0, PIPE_MAP_READ, &box, &t);
   CHECK(rd && t, "map R16F for read");
   if (rd && t) {
      unsigned bad = 0;
      for (unsigned i = 0; i < 16; i++) {
         const float want = (float)i / 16.0f;
         const float got = _mesa_half_to_float(rd[i]);
         if (fabsf(got - want) > 1.0f / 255.0f)
            bad++;
      }
      CHECK(bad == 0, "R16F round-trips through the RGBA8 carrier");
      ctx->texture_unmap(ctx, t);
   }
   pipe_resource_reference(&res, NULL);
}


/* glTexSubImage3D on an R16F 3D texture: the client writes only a sub-box, so
 * the map/unmap pair must convert exactly that box and leave the rest of the
 * carrier untouched.  A copy-back that uses the whole level (rather than the
 * box) corrupts the neighbouring texels, which is the shape dEQP's
 * teximage3d_pbo / texsubimage2d_pbo 16-bit cases exercise. */
static void
test_carrier16_subbox(struct pipe_context *ctx, struct pipe_screen *screen)
{
   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_3D,
      .format = PIPE_FORMAT_R16_FLOAT,
      .width0 = 8,
      .height0 = 8,
      .depth0 = 2,
      .array_size = 1,
      .last_level = 0,
      .nr_samples = 1,
      .usage = PIPE_USAGE_DEFAULT,
      .bind = PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *res = screen->resource_create(screen, &templ);
   CHECK(res, "create an R16F 3D texture");
   if (!res)
      return;
   /* Fill the whole texture with 0.5 first. */
   const struct pipe_box full = { .width = 8, .height = 8, .depth = 2 };
   struct pipe_transfer *t = NULL;
   uint16_t *p = ctx->texture_map(ctx, res, 0, PIPE_MAP_WRITE, &full, &t);
   CHECK(p && t, "map the whole R16F 3D texture");
   if (p && t) {
      for (unsigned i = 0; i < 8 * 8 * 2; i++)
         p[i] = _mesa_float_to_half(0.5f);
      ctx->texture_unmap(ctx, t);
   }
   /* Now write a 4x4x1 sub-box at (2,2,1) with 0.25. */
   const struct pipe_box sub = { .x = 2, .y = 2, .z = 1,
                                 .width = 4, .height = 4, .depth = 1 };
   t = NULL;
   p = ctx->texture_map(ctx, res, 0, PIPE_MAP_WRITE, &sub, &t);
   CHECK(p && t, "map an R16F 3D sub-box");
   if (p && t) {
      for (unsigned i = 0; i < 4 * 4; i++)
         p[i] = _mesa_float_to_half(0.25f);
      ctx->texture_unmap(ctx, t);
   }
   /* Read everything back and check the box and its neighbours. */
   t = NULL;
   const uint16_t *rd = ctx->texture_map(ctx, res, 0, PIPE_MAP_READ, &full, &t);
   CHECK(rd && t, "read the R16F 3D texture back");
   if (rd && t) {
      unsigned bad_box = 0, bad_rest = 0;
      for (unsigned z = 0; z < 2; z++)
         for (unsigned y = 0; y < 8; y++)
            for (unsigned x = 0; x < 8; x++) {
               const bool in = z == 1 && x >= 2 && x < 6 && y >= 2 && y < 6;
               const float got = _mesa_half_to_float(rd[(z * 8 + y) * 8 + x]);
               const float want = in ? 0.25f : 0.5f;
               if (fabsf(got - want) > 1.0f / 255.0f)
                  in ? bad_box++ : bad_rest++;
            }
      CHECK(bad_box == 0, "the R16F 3D sub-box holds the written texels");
      CHECK(bad_rest == 0, "the R16F 3D sub-box leaves its neighbours alone");
      ctx->texture_unmap(ctx, t);
   }
   pipe_resource_reference(&res, NULL);
}

static void
test_access_tracker(struct pipe_context *ctx, struct pipe_screen *screen,
                    struct mock_winsys *mock_ptr)
{
/* Phase 1 item 1 (gallium_review_02): the screen-wide resource access
    * tracker.  An exact-shape blit is the cheapest way to queue one submission
    * that both reads (source texture) and writes (render-target destination),
    * and leaving its fence unsignalled lets the two CPU directions be
    * distinguished:
    *   - a CPU read of the source must NOT wait (the GPU only reads it),
    *   - a CPU write of the source must wait (a reader conflicts with a
    *     writer),
    *   - a CPU read of the destination must wait (the GPU writes it). */
   {
      struct pipe_resource access_template = {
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
      struct pipe_resource *access_src =
         screen->resource_create(screen, &access_template);
      struct pipe_resource *access_dst =
         screen->resource_create(screen, &access_template);
      CHECK(access_src && access_dst,
            "create the resource-access-tracker blit pair");
      if (access_src && access_dst) {
         const struct pipe_box access_box = { .width = 4, .height = 4,
                                              .depth = 1 };
         struct pipe_blit_info access_blit = {
            .dst = { .resource = access_dst,
                     .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                     .box = { .x = 0, .y = 0, .width = 4, .height = 4,
                              .depth = 1 } },
            .src = { .resource = access_src,
                     .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                     .box = { .x = 0, .y = 0, .width = 4, .height = 4,
                              .depth = 1 } },
            .mask = PIPE_MASK_RGBA,
            .filter = PIPE_TEX_FILTER_NEAREST,
         };
         const uint64_t records_before =
            loong_context(ctx)->stats.bo_access_records;
         mock_ptr->fence_signaled = false;
         mock_ptr->fence_signal_on_wait = true;
         ctx->blit(ctx, &access_blit);
         CHECK(loong_batch_flush(loong_context(ctx)),
               "the tracker probe submission is accepted");
         CHECK(loong_context(ctx)->stats.bo_access_records > records_before,
               "the submission publishes its BO touches to the tracker");

         /* Read of a reader-only BO: no wait, and the skip is counted. */
         const uint64_t map_waits_before =
            loong_context(ctx)->stats.cpu_map_waits;
         const uint64_t skips_before =
            loong_context(ctx)->stats.bo_access_read_skips;
         const unsigned fence_waits_before = mock_ptr->fence_waits;
         const uint64_t map_calls_before =
            loong_context(ctx)->stats.map_calls;
         const uint64_t direct_before =
            loong_context(ctx)->stats.map_path[LOONG_MAP_PATH_DIRECT];
         const uint64_t map_bytes_before =
            loong_context(ctx)->stats.map_bytes;
         const uint64_t map_read_before =
            loong_context(ctx)->stats.map_read;
         const uint64_t map_write_before =
            loong_context(ctx)->stats.map_write;
         struct pipe_transfer *transfer = NULL;
         void *map = ctx->texture_map(ctx, access_src, 0, PIPE_MAP_READ,
                                      &access_box, &transfer);
         CHECK(map && transfer &&
                  loong_context(ctx)->stats.cpu_map_waits == map_waits_before &&
                  loong_context(ctx)->stats.bo_access_read_skips > skips_before,
               "a CPU read of a BO the GPU only read does not wait");
         if (transfer)
            ctx->texture_unmap(ctx, transfer);

         /* Write of the same BO: the GPU reader conflicts, so it waits. */
         transfer = NULL;
         map = ctx->texture_map(ctx, access_src, 0, PIPE_MAP_WRITE,
                                &access_box, &transfer);
         CHECK(map && transfer &&
                  loong_context(ctx)->stats.cpu_map_waits > map_waits_before &&
                  mock_ptr->fence_waits > fence_waits_before,
               "a CPU write of a BO the GPU still reads waits for the reader");
         if (transfer)
            ctx->texture_unmap(ctx, transfer);

         /* Map-path attribution (Phase 1 item 6): the two maps above went
          * through the direct path and their direction is recorded. */
         CHECK(loong_context(ctx)->stats.map_calls == map_calls_before + 2 &&
                  loong_context(ctx)->stats.map_path[LOONG_MAP_PATH_DIRECT] ==
                     direct_before + 2 &&
                  loong_context(ctx)->stats.map_bytes ==
                     map_bytes_before + 2 * 4 * 4 * 4 &&
                  loong_context(ctx)->stats.map_read == map_read_before + 1 &&
                  loong_context(ctx)->stats.map_write == map_write_before + 1,
               "transfer maps are attributed to their path, direction and bytes");
         /* A tiled render target takes the tile-2 CPU decode, which is the
          * CPU conversion the counters have to separate from a direct map.  A
          * single-level colour image is linear now, so the fixture carries a
          * mip chain: the shapes that keep tile-2 are the multi-level, array,
          * cube, MSAA and depth ones. */
         struct pipe_resource tiled_template = access_template;
         tiled_template.bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
         tiled_template.last_level = 1;
         struct pipe_resource *tiled_src =
            screen->resource_create(screen, &tiled_template);
         CHECK(tiled_src != NULL, "create the tile-2 map source");
         if (tiled_src) {
            const uint64_t tile2_before =
               loong_context(ctx)->stats.map_path[LOONG_MAP_PATH_TILE2];
            const uint64_t conv_before =
               loong_context(ctx)->stats.map_conversion_bytes;
            const struct pipe_box tiled_box = { .width = 4, .height = 4,
                                                .depth = 1 };
            struct pipe_transfer *tiled_transfer = NULL;
            void *tiled_map = ctx->texture_map(ctx, tiled_src, 0,
                                               PIPE_MAP_WRITE, &tiled_box,
                                               &tiled_transfer);
            CHECK(tiled_map && tiled_transfer &&
                     loong_context(ctx)->stats.map_path[LOONG_MAP_PATH_TILE2] >
                        tile2_before &&
                     loong_context(ctx)->stats.map_conversion_bytes >
                        conv_before,
                  "a tile-2 map is attributed with its CPU conversion bytes");
            if (tiled_transfer)
               ctx->texture_unmap(ctx, tiled_transfer);
            pipe_resource_reference(&tiled_src, NULL);
         }

         /* Read of the destination: the GPU writes it, so it waits. */
         const uint64_t map_waits_before2 =
            loong_context(ctx)->stats.cpu_map_waits;
         transfer = NULL;
         map = ctx->texture_map(ctx, access_dst, 0, PIPE_MAP_READ,
                                &access_box, &transfer);
         CHECK(map && transfer &&
                  loong_context(ctx)->stats.cpu_map_waits > map_waits_before2,
               "a CPU read of a GPU-written BO waits for the writer");
         if (transfer)
            ctx->texture_unmap(ctx, transfer);

         /* Discard-write half: a write over contents the caller discarded
          * (PIPE_MAP_DISCARD_WHOLE_RESOURCE) still conflicts with a GPU
          * reader, because that reader is consuming those bytes right now:
          * the discard promise is that the *caller* will not read the old
          * contents, not that an in-flight draw may be handed the new ones.
          * piglit spec/arb_map_buffer_range/map_invalidate_range_bit
          * offset=0 (map slot 0 of a VBO with GL_MAP_INVALIDATE_RANGE_BIT and
          * draw from it 700 times) fails on exactly this if readers are
          * skipped.  A second blit re-arms a reader-only touch because the
          * checks above consumed the first. */
         struct pipe_resource *discard_src =
            screen->resource_create(screen, &access_template);
         struct pipe_resource *discard_dst =
            screen->resource_create(screen, &access_template);
         if (discard_src && discard_dst) {
            struct pipe_blit_info discard_blit = access_blit;
            discard_blit.src.resource = discard_src;
            discard_blit.dst.resource = discard_dst;
            ctx->blit(ctx, &discard_blit);
            CHECK(loong_batch_flush(loong_context(ctx)),
                  "the discard-write probe submission is accepted");
            const uint64_t discard_waits =
               loong_context(ctx)->stats.cpu_map_waits;
            const uint64_t discard_skips =
               loong_context(ctx)->stats.bo_access_read_skips;
            struct pipe_transfer *discard_transfer = NULL;
            void *discard_map = ctx->texture_map(
               ctx, discard_src, 0,
               PIPE_MAP_WRITE | PIPE_MAP_DISCARD_WHOLE_RESOURCE, &access_box,
               &discard_transfer);
            CHECK(discard_map && discard_transfer &&
                     loong_context(ctx)->stats.cpu_map_waits ==
                        discard_waits + 1 &&
                     loong_context(ctx)->stats.bo_access_read_skips ==
                        discard_skips,
                  "a discard write of a reader-only BO waits for the reader");
            if (discard_transfer)
               ctx->texture_unmap(ctx, discard_transfer);
         }
         pipe_resource_reference(&discard_dst, NULL);
         pipe_resource_reference(&discard_src, NULL);

         /* The discard map above deliberately did not wait, so its fence is
          * still unsignalled: keep the mock's signal-on-wait in place until the
          * final drain has retired it. */
         pipe_resource_reference(&access_src, NULL);
         pipe_resource_reference(&access_dst, NULL);
         loong_test_flush_batch(ctx);
         mock_ptr->fence_signal_on_wait = false;
      }
   }
}

static void
test_discard_rename(struct pipe_context *ctx, struct pipe_screen *screen,
                    struct mock_winsys *mock_ptr)
{
/* Phase 1 item 3, step 2: a whole-resource discard renames the buffer's
    * BO/VA pair instead of waiting, and the old pair stays mapped until the
    * submissions that name its address retire. */
   {
      struct loong_context *rename_ctx = loong_context(ctx);
      struct loong_screen *rename_screen = loong_screen(screen);
      struct pipe_resource rename_template = {
         .target = PIPE_BUFFER,
         .format = PIPE_FORMAT_R8_UNORM,
         .width0 = 256,
         .height0 = 1,
         .depth0 = 1,
         .array_size = 1,
         .last_level = 0,
         .nr_samples = 1,
         .usage = PIPE_USAGE_DEFAULT,
         .bind = PIPE_BIND_VERTEX_BUFFER,
      };
      struct pipe_resource *renamed =
         screen->resource_create(screen, &rename_template);
      CHECK(renamed != NULL, "create the discard-rename buffer");
      if (renamed) {
         struct loong_resource *lres = loong_resource(renamed);
         const struct loong_bo *old_bo = lres->bo;
         const uint64_t old_address = lres->gpu_address;
         /* Queue a submission that references the buffer. */
         static uint32_t rename_block[LOONG_FULL_STATE_IB_DWORDS];
         memset(rename_block, 0, sizeof(rename_block));
         mock_ptr->fence_signaled = false;
         mock_ptr->fence_signal_on_wait = true;
         CHECK(loong_batch_add_resource(rename_ctx, renamed) &&
                  loong_batch_append(rename_ctx, rename_block,
                                     LOONG_FULL_STATE_IB_DWORDS, false) &&
                  loong_batch_flush(rename_ctx),
               "the rename source is referenced by an in-flight submission");
         CHECK(loong_screen_bo_access_count(rename_screen, lres->bo) > 0,
               "the tracker records the submission's reference");
         const unsigned destroys_before = mock_ptr->bo_destroys;
         CHECK(loong_resource_rename_bo(rename_ctx, lres) &&
                  lres->bo != old_bo &&
                  lres->gpu_address != old_address &&
                  mock_ptr->bo_destroys == destroys_before,
               "a discard rename gives the buffer a fresh BO and pins the old one");
         /* The old pair is released only once the referencing fence retires. */
         loong_resource_retired_drain(rename_screen, lres, false);
         CHECK(lres->retired != NULL,
               "an unsignalled submission keeps the old BO pinned");
         loong_resource_retired_drain(rename_screen, lres, true);
         CHECK(lres->retired == NULL &&
                  mock_ptr->bo_destroys == destroys_before + 1,
               "the old BO is released once its fence retires");
         pipe_resource_reference(&renamed, NULL);
         loong_test_flush_batch(ctx);
      }

      /* The map path itself: with an in-flight reference, a
       * PIPE_MAP_WRITE|DISCARD_WHOLE_RESOURCE buffer map renames the BO and
       * returns without waiting for that reference. */
      struct pipe_resource *mapped =
         screen->resource_create(screen, &rename_template);
      CHECK(mapped != NULL, "create the discard-mapped buffer");
      if (mapped) {
         struct loong_resource *lmap = loong_resource(mapped);
         const struct loong_bo *map_old_bo = lmap->bo;
         static uint32_t map_block[LOONG_FULL_STATE_IB_DWORDS];
         memset(map_block, 0, sizeof(map_block));
         CHECK(loong_batch_add_resource(rename_ctx, mapped) &&
                  loong_batch_append(rename_ctx, map_block,
                                     LOONG_FULL_STATE_IB_DWORDS, false) &&
                  loong_batch_flush(rename_ctx),
               "the discard-mapped buffer is referenced by a submission");
         const uint64_t renames_before = rename_ctx->stats.discard_renames;
         const uint64_t waits_before = rename_ctx->stats.cpu_map_waits;
         const struct pipe_box map_box = { .width = 256, .height = 1,
                                           .depth = 1 };
         struct pipe_transfer *map_transfer = NULL;
         void *discard_map = ctx->buffer_map(
            ctx, mapped, 0, PIPE_MAP_WRITE | PIPE_MAP_DISCARD_WHOLE_RESOURCE,
            &map_box, &map_transfer);
         CHECK(discard_map && map_transfer &&
                  rename_ctx->stats.discard_renames == renames_before + 1 &&
                  lmap->bo != map_old_bo &&
                  rename_ctx->stats.cpu_map_waits == waits_before,
               "a discard-whole buffer map renames instead of waiting");
         if (map_transfer)
            ctx->buffer_unmap(ctx, map_transfer);
         loong_resource_retired_drain(rename_screen, lmap, true);
         CHECK(lmap->retired == NULL,
               "the retired pair is released after its fence retires");
         pipe_resource_reference(&mapped, NULL);
         loong_test_flush_batch(ctx);
      }
      mock_ptr->fence_signal_on_wait = false;
   }
}

int
main(void)
{
   test_standalone_retention(false);
   test_standalone_retention(true);
   struct loong_test_env env;
   if (!loong_test_env_init(&env)) {
      fprintf(stderr, "FAIL: create the mock screen and context\n");
      return 1;
   }
   /* Acceptance-unknown IB/argument bytes stay immutable, including when a
    * pool still has room. Do not touch cursor state or allocate replacements. */
   struct loong_context *guard_ctx = loong_context(env.ctx);
   const unsigned creates = env.mock.bo_creates;
   const uint32_t words[] = {0};
   guard_ctx->acceptance_unknown = true;
   CHECK(!loong_batch_alloc_argument(guard_ctx) &&
         !loong_batch_append(guard_ctx, words, 1, false) &&
         !loong_batch_sync_submit(guard_ctx, words, 1) &&
         env.mock.bo_creates == creates,
         "unknown acceptance stops private IB/arena mutation before allocation");
   guard_ctx->acceptance_unknown = false; /* Test fixture never submitted work. */
   test_transfer_cpu_lease(&env);
   test_carrier16_roundtrip(env.ctx, env.screen);
   test_carrier16_subbox(env.ctx, env.screen);
   test_access_tracker(env.ctx, env.screen, &env.mock);
   test_tracker_writer_and_capacity(env.screen, &env.mock);
   test_discard_rename(env.ctx, env.screen, &env.mock);
   loong_test_env_fini(&env);
   if (loong_test_failures) {
      fprintf(stderr, "%u loong transfer checks failed\n", loong_test_failures);
      return 1;
   }
   printf("loong transfer checks passed\n");
   return 0;
}
