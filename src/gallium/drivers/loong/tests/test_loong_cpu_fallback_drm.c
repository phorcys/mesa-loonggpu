/* SPDX-License-Identifier: MIT */
/* Opt-in CPU fallback integration through real Gallium/common/KMD. No shader,
 * drawing IB, display change or external dma-buf ownership is exercised. */
#include "loong_context.h"
#include "loong_context_error.h"
#include "loong_resource.h"
#include "loong_screen.h"
#include "loong_transfer.h"
#include "loong_state.h"
#include "loong_query.h"
#include "util/u_upload_mgr.h"
#include "loong/drm/loong_drm_public.h"
#include "util/u_inlines.h"
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define REQUIRE(c) do { if (!(c)) { \
   fprintf(stderr, "FAIL line %d: %s errno=%d\n", __LINE__, #c, errno); exit(1); \
} } while (0)

static void check_constant_upload(struct pipe_context *ctx, struct loong_winsys *ws)
{
   struct loong_context *lctx = loong_context(ctx);
   REQUIRE(!ctx->screen->caps.buffer_map_persistent_coherent);
   uint8_t data[13];
   for (unsigned i = 0; i < sizeof(data); i++) data[i] = 0x80 + i;
   unsigned offset = 0;
   struct pipe_resource *upload = NULL;
   u_upload_data_ref(ctx->stream_uploader, 256, sizeof(data), 4, data, &offset, &upload);
   REQUIRE(upload && offset >= 256);
   struct pipe_constant_buffer cb = {.buffer = upload, .buffer_offset = offset,
                                     .buffer_size = sizeof(data)};
   ctx->set_constant_buffer(ctx, MESA_SHADER_VERTEX, 0, &cb);
   REQUIRE(!lctx->constant_data_size[MESA_SHADER_VERTEX]);
   /* This must end the still-open uploader write lease before reading it. */
   REQUIRE(loong_refresh_constant_buffers(lctx));
   REQUIRE(lctx->constant_data_size[MESA_SHADER_VERTEX] == sizeof(data) &&
           !memcmp(lctx->constant_data[MESA_SHADER_VERTEX], data, sizeof(data)));
   uint64_t generation = lctx->state_generation;
   struct loong_resource *res = loong_resource(upload);
   data[12] ^= 0xff;
   ctx->buffer_subdata(ctx, upload, 0, offset, sizeof(data), data);
   REQUIRE(!loong_context_failed(lctx) && !lctx->lost);
   REQUIRE(loong_refresh_constant_buffers(lctx) && lctx->state_generation > generation);
   REQUIRE(!memcmp(lctx->constant_data[MESA_SHADER_VERTEX], data, sizeof(data)));
   /* Capture the uploaded BO via the actual managed submit path. Zero IB
    * checks ownership/admission only, with no shader or drawing command. */
   struct loong_bo_list *list = NULL;
   REQUIRE(!ws->bo_list_create(ws, 1, &res->bo, NULL, &list));
   struct loong_submit_receipt receipt = {0};
   struct loong_cs_submit submit = {.receipt = &receipt, .ip_type = LOONG_CS_IP_GFX,
                                    .resources = list};
   struct loong_fence *done = NULL;
   REQUIRE(!ws->cs_submit(lctx->cs, &submit, &done) && done &&
           receipt.acceptance == LOONG_SUBMIT_ACCEPTED);
   ws->bo_list_destroy(list);
   bool signaled = false;
   REQUIRE(!ws->fence_wait(done, UINT64_C(5000000000), &signaled) && signaled);
   ws->fence_reference(&done, NULL);
   ctx->set_constant_buffer(ctx, MESA_SHADER_VERTEX, 0, NULL);
   pipe_resource_reference(&upload, NULL);
   puts("PASS: uploader END; resource constant snapshot updates without rebind; zero-IB BO capture and exact retirement");
}

static void check_vertex_snapshot(struct pipe_context *ctx)
{
   struct loong_context *lctx = loong_context(ctx);
   const uint8_t source_bytes[] = {11,12,13,21,22,23,31,32,33};
   struct pipe_resource *source = NULL, *dest = NULL;
   unsigned source_offset = 0, dest_offset = 0;
   u_upload_data_ref(ctx->stream_uploader, 256, sizeof(source_bytes), 4, source_bytes,
                     &source_offset, &source);
   REQUIRE(source);
   const uint32_t indices[] = {2,0,1};
   uint8_t *snapshot = loong_vertex_buffer_snapshot(lctx, loong_resource(source),
      source_offset, 3, 3, 4, 3, indices, 0);
   const uint8_t expected[] = {31,32,33,0,11,12,13,0,21,22,23,0};
   REQUIRE(snapshot && !memcmp(snapshot, expected, sizeof(expected)));
   /* The uploader deliberately reuses the same BO. This succeeds only after
    * its original WRITE and the source READ have both ended. */
   u_upload_data_ref(ctx->stream_uploader, 0, sizeof(expected), 4, snapshot,
                     &dest_offset, &dest);
   free(snapshot);
   REQUIRE(dest == source && loong_uploads_end(lctx));
   struct loong_cpu_map map;
   REQUIRE(loong_cpu_map_begin(lctx, loong_resource(source), LOONG_CPU_READ, &map));
   REQUIRE(!memcmp((uint8_t *)map.ptr + source_offset, source_bytes, sizeof(source_bytes)) &&
           !memcmp((uint8_t *)map.ptr + dest_offset, expected, sizeof(expected)));
   REQUIRE(loong_cpu_map_end(lctx, &map));
   const uint32_t biased[] = {0,1,3,UINT32_MAX};
   snapshot = loong_vertex_buffer_snapshot(lctx, loong_resource(source),
      source_offset, 3, 3, 4, 4, biased, -1);
   const uint8_t expected_biased[] = {0,0,0,0,11,12,13,0,31,32,33,0,0,0,0,0};
   REQUIRE(snapshot && !memcmp(snapshot, expected_biased, sizeof(expected_biased)));
   free(snapshot);
   pipe_resource_reference(&source, NULL); pipe_resource_reference(&dest, NULL);
   puts("PASS: native vertex READ snapshot, uploader/source same-BO reuse, signed index bias and zero padding; no drawing IB");
}

/* Exercise query storage and CPU publication, without submitting query
 * packets or claiming hardware counter/timestamp accuracy. */
static void check_query_storage(struct pipe_context *ctx, struct loong_winsys *ws)
{
   struct loong_context *lctx = loong_context(ctx);
   struct pipe_query *handle = ctx->create_query(ctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   REQUIRE(handle);
   struct loong_query *query = (struct loong_query *)handle;
   const uint64_t values[3] = {110, 140, 80};
   struct loong_cpu_map map;
   REQUIRE(loong_cpu_bo_map_begin(lctx, query->bo, LOONG_CPU_WRITE,
                                  UINT64_C(5000000000), &map));
   memset(map.ptr, 0xa7, ws->bo_get_size(query->bo));
   memcpy(map.ptr, values, sizeof(values));
   REQUIRE(loong_cpu_map_end(lctx, &map));
   struct loong_bo_list *list = NULL;
   REQUIRE(!ws->bo_list_create(ws, 1, &query->bo, NULL, &list));
   struct loong_submit_receipt receipt = {0};
   struct loong_cs_submit submit = {.receipt = &receipt, .ip_type = LOONG_CS_IP_GFX,
                                    .resources = list};
   struct loong_fence *done = NULL;
   REQUIRE(!ws->cs_submit(lctx->cs, &submit, &done) && done &&
           receipt.acceptance == LOONG_SUBMIT_ACCEPTED);
   ws->bo_list_destroy(list);
   bool signaled = false;
   REQUIRE(!ws->fence_wait(done, UINT64_C(5000000000), &signaled) && signaled);
   ws->fence_reference(&done, NULL);
   query->begun = query->ended = query->begin_sample_pending = true;
   query->partial = 3;
   lctx->pending_begin[0] = lctx->pending_end[0] = query;
   lctx->pending_begin_count = lctx->pending_end_count = 1;
   REQUIRE(loong_query_readback(lctx) && query->complete && query->result == 33);
   union pipe_query_result result;
   REQUIRE(ctx->get_query_result(ctx, handle, false, &result) && result.u64 == 33);
   REQUIRE(ctx->get_query_result(ctx, handle, true, &result) && result.u64 == 33);
   REQUIRE(loong_cpu_bo_map_begin(lctx, query->bo, LOONG_CPU_READ,
                                  UINT64_C(5000000000), &map));
   REQUIRE(!memcmp(map.ptr, values, sizeof(values)));
   for (uint64_t i = sizeof(values); i < ws->bo_get_size(query->bo); i++)
      REQUIRE(((const uint8_t *)map.ptr)[i] == 0xa7);
   REQUIRE(loong_cpu_map_end(lctx, &map));
   ctx->destroy_query(ctx, handle);

   struct pipe_query *gen = ctx->create_query(ctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   struct pipe_query *emit = ctx->create_query(ctx, PIPE_QUERY_PRIMITIVES_EMITTED, 0);
   REQUIRE(gen && emit);
   ((struct loong_query *)gen)->ended = ((struct loong_query *)gen)->complete = true;
   ((struct loong_query *)emit)->ended = ((struct loong_query *)emit)->complete = true;
   ((struct loong_query *)gen)->result = ((struct loong_query *)emit)->result = 5;
   REQUIRE(loong_cpu_bo_map_begin(lctx, lctx->gs_stats_bo, LOONG_CPU_WRITE,
                                  UINT64_C(5000000000), &map));
   const uint32_t vertices = 30;
   memset(map.ptr, 0xa7, lctx->gs_stats_size);
   memcpy(map.ptr, &vertices, sizeof(vertices));
   REQUIRE(loong_cpu_map_end(lctx, &map));
   lctx->gs_stats_pending = true; lctx->gs_stats_read = false;
   lctx->gs_stats_vpp = 3; lctx->gs_stats_capacity = 6;
   REQUIRE(ctx->get_query_result(ctx, gen, true, &result) && result.u64 == 15);
   REQUIRE(ctx->get_query_result(ctx, gen, false, &result) && result.u64 == 15);
   REQUIRE(ctx->get_query_result(ctx, emit, false, &result) && result.u64 == 11);
   REQUIRE(ctx->get_query_result(ctx, emit, true, &result) && result.u64 == 11);
   REQUIRE(loong_cpu_bo_map_begin(lctx, lctx->gs_stats_bo, LOONG_CPU_READ,
                                  UINT64_C(5000000000), &map));
   for (uint64_t i = 0; i < lctx->gs_stats_size; i++) REQUIRE(((const uint8_t *)map.ptr)[i] == 0);
   REQUIRE(loong_cpu_map_end(lctx, &map));
   lctx->gs_stats_pending = false;
   ctx->destroy_query(ctx, gen); ctx->destroy_query(ctx, emit);
   puts("PASS: query storage leases, zero-IB ownership, 16384-byte read canary and 16384-byte stats clear; repeated results stable; no query packets");
}

int main(int argc, char **argv)
{
   if (argc != 2) { fprintf(stderr, "usage: %s render-node\n", argv[0]); return 2; }
   alarm(30);
   int fd = open(argv[1], O_RDWR | O_CLOEXEC);
   REQUIRE(fd >= 0);
   struct loong_winsys *ws = loong_drm_winsys_create(fd);
   close(fd); REQUIRE(ws);
   struct pipe_screen *screen = loong_screen_create(ws);
   REQUIRE(screen);
   struct pipe_context *ctx = screen->context_create(screen, NULL, 0);
   REQUIRE(ctx);
   struct loong_context *lctx = loong_context(ctx);
   check_constant_upload(ctx, ws);
   check_vertex_snapshot(ctx);
   check_query_storage(ctx, ws);
   struct pipe_resource desc = {.target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8_UNORM, .width0 = 64, .height0 = 4,
      .depth0 = 1, .array_size = 1, .bind = PIPE_BIND_SAMPLER_VIEW};
   struct pipe_resource *color = screen->resource_create(screen, &desc);
   REQUIRE(color);
   struct loong_resource *cr = loong_resource(color);
   REQUIRE(!cr->tiled);
   struct loong_cpu_map map;
   REQUIRE(loong_cpu_map_begin(lctx, cr, LOONG_CPU_WRITE, &map));
   memset(map.ptr, 0x5a, cr->alloc_size);
   REQUIRE(loong_cpu_map_end(lctx, &map));
   struct pipe_box box = {.x = 3, .y = 1, .width = 17, .height = 2, .depth = 1};
   const uint8_t clear = 0xb7;
   ctx->clear_texture(ctx, color, 0, &box, &clear);
   REQUIRE(!loong_context_failed(lctx) && !lctx->lost);
   REQUIRE(loong_cpu_map_begin(lctx, cr, LOONG_CPU_READ, &map));
   for (uint64_t i = 0; i < cr->alloc_size; i++) {
      bool touched = false;
      for (unsigned y = 1; y < 3; y++) {
         uint64_t row = cr->offset + y * cr->levels[0].stride;
         touched |= i >= row + 3 && i < row + 20;
      }
      REQUIRE(((uint8_t *)map.ptr)[i] == (touched ? clear : 0x5a));
   }
   REQUIRE(loong_cpu_map_end(lctx, &map));
   uint64_t checked = cr->alloc_size;
   desc.format = PIPE_FORMAT_S8_UINT_Z24_UNORM;
   desc.width0 = desc.height0 = 8;
   desc.nr_samples = desc.nr_storage_samples = 4;
   desc.bind = PIPE_BIND_DEPTH_STENCIL;
   struct pipe_resource *src = screen->resource_create(screen, &desc);
   struct pipe_resource *dst = screen->resource_create(screen, &desc);
   REQUIRE(src && dst);
   struct loong_resource *sr = loong_resource(src), *dr = loong_resource(dst);
   REQUIRE(sr->alloc_size == dr->alloc_size && !sr->offset && !dr->offset);
   REQUIRE(!(sr->gpu_address % (1024 * 1024)) &&
           !(dr->gpu_address % (1024 * 1024)));
   REQUIRE(loong_cpu_map_begin(lctx, sr, LOONG_CPU_WRITE, &map));
   for (unsigned i = 0; i < sr->alloc_size / 4; i++)
      ((uint32_t *)map.ptr)[i] = (i << 8) | 0xab;
   REQUIRE(loong_cpu_map_end(lctx, &map));
   REQUIRE(loong_cpu_map_begin(lctx, dr, LOONG_CPU_WRITE, &map));
   memset(map.ptr, 0x35, dr->alloc_size);
   REQUIRE(loong_cpu_map_end(lctx, &map));
   struct loong_msaa_sample_copy copy = {.src = src, .dst = dst,
      .src_box = {.width = 8, .height = 8, .depth = 1},
      .dst_box = {.width = 8, .height = 8, .depth = 1}, .aspect_mask = 0xffffff00};
   REQUIRE(loong_msaa_depth_copy_samples(ctx, &copy));
   /* Same allocation alias must not recursively acquire a second lease. */
   copy.src = dst;
   REQUIRE(loong_msaa_depth_copy_samples(ctx, &copy));
   REQUIRE(loong_cpu_map_begin(lctx, dr, LOONG_CPU_READ, &map));
   const unsigned group_words = dr->levels[0].stride * 4;
   for (unsigned i = 0; i < dr->alloc_size / 4; i++) {
      bool touched = i < 128 || (i >= group_words && i < group_words + 128);
      REQUIRE(((uint32_t *)map.ptr)[i] == (touched ? (i << 8) | 0x35 : 0x35353535));
   }
   REQUIRE(loong_cpu_map_end(lctx, &map));
   checked += dr->alloc_size;
   REQUIRE(!loong_context_failed(lctx) && !lctx->lost);
   pipe_resource_reference(&color, NULL);
   pipe_resource_reference(&src, NULL);
   pipe_resource_reference(&dst, NULL);
   ctx->destroy(ctx);
   screen->destroy(screen);
   printf("PASS: native CPU subrect clear, masked per-sample copy, same-BO copy; %llu bytes including canaries; cleanup; no drawing IB\n",
          (unsigned long long)checked);
   return 0;
}
