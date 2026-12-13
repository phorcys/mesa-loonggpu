/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* CPU transfer ownership: pipe->buffer_map / texture_map / unmap /
 * transfer_flush_region / flush_resource and buffer_subdata, together with
 * the three map paths the layouts need:
 *
 *  - direct: a linear buffer or a tile-2 surface mapped through its own BO;
 *  - tile2/staging: a tiled surface mapped through a staging copy that
 *    detiles on map and retiles on unmap (with the carrier conversions the
 *    depth/stencil formats need);
 *  - msaa: per-sample depth/stencil carriers.
 *
 * The map paths also own the per-resource CPU-access drain (the discard
 * rename included) and the map census counters, because both are properties
 * of the mapping, not of the allocation. */

#include "loong_transfer.h"

#include "loong_batch.h"
#include "loong_bpipe.h"
#include "loong_context.h"
#include "loong_context_error.h"
#include "loong_debug.h"
#include "loong_resource.h"
#include "loong_resource_format.h"
#include "loong_screen.h"
#include "loong_xdma.h"
#include "util/format/u_format.h"
#include "util/log.h"
#include "util/u_blitter.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_transfer.h"
#include "util/u_upload_mgr.h"

#include <stdlib.h>
#include <string.h>

#define LOONG_CPU_ACCESS_TIMEOUT_NS UINT64_C(5000000000)

bool
loong_cpu_map_end(struct loong_context *ctx, struct loong_cpu_map *map)
{
   struct loong_winsys *ws = loong_screen(ctx->base.screen)->ws;
   int ret = map->bo ? ws->bo_unmap(map->bo) : 0;
   if (map->lease) {
      /* Even if unmap failed, END must run. A failed END transfers the
       * cache/exclusion owner to common quarantine; never retry it here. */
      int end_ret = ws->bo_cpu_access_end(map->lease);
      if (!ret) ret = end_ret;
   }
   *map = (struct loong_cpu_map){0};
   if (ret) {
      ctx->lost = true;
      loong_context_latch_error(ctx, ret, "CPU fallback end");
   }
   return !ret;
}

bool
loong_cpu_bo_map_begin(struct loong_context *ctx, struct loong_bo *bo,
                        unsigned access, uint64_t timeout_ns,
                        struct loong_cpu_map *map)
{
   struct loong_winsys *ws = loong_screen(ctx->base.screen)->ws;
   *map = (struct loong_cpu_map){0};
   if (ctx->lost || loong_context_failed(ctx)) return false;
   int ret = 0;
   if (ws->bo_cpu_access_begin) {
      if (!ws->bo_cpu_access_end) ret = -EOPNOTSUPP;
      else ret = ws->bo_cpu_access_begin(bo, 0, ws->bo_get_size(bo),
                                        access, timeout_ns, &map->lease);
      /* A nonblocking ownership poll may be retried; exporter or map errors
       * below are actual failures, not evidence of a pending GPU producer. */
      if (!timeout_ns && (ret == -ETIME || ret == -EBUSY)) return false;
   }
   if (!ret) {
      ret = ws->bo_map(bo, &map->ptr);
      if (!ret) {
         map->bo = bo;
         if (!map->ptr) ret = -EFAULT;
      }
   }
   if (!ret) return true;
   loong_context_latch_error(ctx, ret, "CPU fallback begin/map");
   loong_cpu_map_end(ctx, map);
   return false;
}

bool
loong_cpu_map_begin(struct loong_context *ctx,
                     struct loong_resource *resource, unsigned access,
                     struct loong_cpu_map *map)
{
   return loong_cpu_bo_map_begin(ctx, resource->bo, access,
                                 LOONG_CPU_ACCESS_TIMEOUT_NS, map);
}

static int
loong_transfer_access_begin(struct loong_screen *screen,
                             struct loong_resource *resource, unsigned usage,
                             struct loong_transfer *transfer)
{
   if (!screen->ws->bo_cpu_access_begin) return 0;
   unsigned access = (usage & PIPE_MAP_READ ? LOONG_CPU_READ : 0) |
                     (usage & PIPE_MAP_WRITE ? LOONG_CPU_WRITE : 0) |
                     (usage & PIPE_MAP_UNSYNCHRONIZED
                        ? LOONG_CPU_UNSYNCHRONIZED : 0);
   /* An imported dma-buf has users outside this winsys by construction: whoever
    * imported it (Vulkan's dma-buf/WSI path, a GL EGL image) owns the external
    * synchronisation, and pipe_transfer carries no sync of its own.  Without
    * this flag the lease refuses the map with -EOPNOTSUPP and every readback of
    * a shared image fails.  The lease still excludes concurrent internal GPU
    * writers through the resource conflict machinery. */
   if (resource->imported)
      access |= LOONG_CPU_EXTERNAL_SYNC;
   /* Whole-BO exclusion until all producer use ranges are authoritative.
    * A disjoint unsynchronized map (e.g. glamor's streaming VBO) may race
    * a GPU reader of a different range. If the winsys cannot prove that
    * range is idle, fall back to a bounded drain for blocking maps. */
   uint64_t timeout = usage & PIPE_MAP_DONTBLOCK ? 0 : LOONG_CPU_ACCESS_TIMEOUT_NS;
   int ret = screen->ws->bo_cpu_access_begin(resource->bo, 0, resource->alloc_size,
      access, timeout, &transfer->cpu_access);
   if (ret == -EBUSY && (access & LOONG_CPU_UNSYNCHRONIZED) &&
       !(usage & PIPE_MAP_DONTBLOCK))
      ret = screen->ws->bo_cpu_access_begin(resource->bo, 0, resource->alloc_size,
         access & ~LOONG_CPU_UNSYNCHRONIZED, timeout, &transfer->cpu_access);
   return ret;
}

static int
loong_transfer_access_end(struct loong_context *ctx,
                           struct loong_transfer *transfer)
{
   if (!transfer->cpu_access) return 0;
   struct loong_winsys *ws = loong_screen(ctx->base.screen)->ws;
   int ret = ws->bo_cpu_access_end(transfer->cpu_access);
   transfer->cpu_access = NULL;
   if (ret) {
      ctx->lost = true;
      loong_context_latch_error(ctx, ret, "transfer access end");
   }
   return ret;
}

bool
loong_uploads_end(struct loong_context *ctx)
{
   /* The nonpersistent Gallium uploaders hold a CPU write lease between
    * allocations. Finish their writes before a CPU snapshot or GPU capture.
    * Const and stream uploader are normally the same object. */
   if (ctx->blitter && ctx->blitter->vertex_uploader)
      u_upload_unmap(ctx->blitter->vertex_uploader);
   if (ctx->base.stream_uploader) u_upload_unmap(ctx->base.stream_uploader);
   if (ctx->base.const_uploader && ctx->base.const_uploader != ctx->base.stream_uploader)
      u_upload_unmap(ctx->base.const_uploader);
   return !ctx->lost && !loong_context_failed(ctx);
}

bool
loong_uploads_seal(struct loong_context *ctx)
{
   if (!loong_uploads_end(ctx)) return false;
   if (ctx->blitter && ctx->blitter->vertex_uploader)
      u_upload_seal(ctx->blitter->vertex_uploader);
   if (ctx->base.stream_uploader) u_upload_seal(ctx->base.stream_uploader);
   if (ctx->base.const_uploader && ctx->base.const_uploader != ctx->base.stream_uploader)
      u_upload_seal(ctx->base.const_uploader);
   return true;
}

uint8_t *
loong_vertex_buffer_snapshot(struct loong_context *ctx,
   struct loong_resource *resource, uint64_t offset, unsigned source_stride,
   unsigned element_bytes, unsigned output_stride, uint64_t count,
   const uint32_t *indices, int32_t index_bias)
{
   if (!resource || resource->base.target != PIPE_BUFFER || !count ||
       !element_bytes || output_stride < element_bytes ||
       count > UINT32_MAX / output_stride || offset > resource->base.width0 ||
       resource->offset > resource->alloc_size ||
       resource->base.width0 > resource->alloc_size - resource->offset) {
      loong_context_latch_error(ctx, -EINVAL, "vertex snapshot range");
      return NULL;
   }
   uint8_t *snapshot = calloc((size_t)count, output_stride);
   if (!snapshot) {
      loong_context_latch_error(ctx, -ENOMEM, "vertex snapshot allocation");
      return NULL;
   }
   if (!loong_uploads_end(ctx) ||
       !loong_batch_sync_bo_for_cpu_access(ctx, resource->bo, LOONG_CPU_ACCESS_READ)) {
      free(snapshot);
      return NULL;
   }
   struct loong_cpu_map map;
   if (!loong_cpu_map_begin(ctx, resource, LOONG_CPU_READ, &map)) {
      free(snapshot);
      return NULL;
   }
   const uint8_t *src = (const uint8_t *)map.ptr + resource->offset + offset;
   const uint64_t available = resource->base.width0 - offset;
   for (uint64_t i = 0; i < count; i++) {
      const int64_t vertex = (int64_t)(indices ? indices[i] : i) + index_bias;
      /* Check before multiplying: negative baseVertex and large indices must
       * not wrap into an unrelated valid byte range. Stride zero repeats one
       * element; an unavailable element retains the zero-initialized output. */
      if (vertex < 0 || element_bytes > available ||
          (source_stride && (uint64_t)vertex > (available - element_bytes) / source_stride))
         continue;
      memcpy(snapshot + i * output_stride,
             src + (uint64_t)vertex * source_stride, element_bytes);
   }
   if (!loong_cpu_map_end(ctx, &map)) {
      free(snapshot);
      return NULL;
   }
   return snapshot;
}

static bool
loong_transfer_box_valid(const struct pipe_resource *resource, unsigned level,
                         unsigned usage, const struct pipe_box *box)
{
   if (!resource || level > resource->last_level || !box ||
       !(usage & (PIPE_MAP_READ | PIPE_MAP_WRITE)) ||
       box->x < 0 || box->y < 0 || box->z < 0 || box->width <= 0 ||
       box->height <= 0 || box->depth <= 0)
      return false;
   if (resource->target == PIPE_BUFFER)
      return level == 0 && box->y == 0 && box->z == 0 &&
             box->height == 1 && box->depth == 1 &&
             (uint64_t)box->x + box->width <= resource->width0;
   const unsigned width = u_minify(resource->width0, level);
   const unsigned height = u_minify(resource->height0, level);
   const unsigned depth = loong_resource_level_layers(resource, level);
   return loong_image_target_supported(resource->target) &&
          (uint64_t)box->x + box->width <= width &&
          (uint64_t)box->y + box->height <= height &&
          (uint64_t)box->z + box->depth <= depth;
}

static inline unsigned
loong_block_bits(const struct loong_resource *resource)
{
   return util_format_get_blocksizebits(
      loong_storage_format(resource->base.format));
}

/* Map one texel of a tile-2 resource to its byte offset.  @offset may be
 * NULL when the caller only needs the bounds predicate (the staging path
 * validates its far corner this way). */
bool
loong_resource_tile2_offset(const struct loong_resource *resource,
                            unsigned level, unsigned x, unsigned y,
                            uint64_t *offset)
{
   if (!resource || level > resource->base.last_level ||
       x >= u_minify(resource->base.width0, level) ||
       y >= u_minify(resource->base.height0, level))
      return false;
   /* util_format_get_blocksize walks a table of structs per call; hoist it
    * to the bits lookup which compiles to a shift of the block-bits
    * power-of-two sizes this driver allocates with. */
   const unsigned block_bits = loong_block_bits(resource);
   if (!block_bits || (block_bits & 7))
      return false;
   const struct loong_resource_level *layout = &resource->levels[level];
   if (layout->stride % (block_bits / 8))
      return false;

   const unsigned pitch = layout->stride * 8 / block_bits;
   /* A mip level of a layered image can be narrower than one 4x4 tile: the
    * hardware derives each level's pitch by shifting the level-0 pitch down
    * (see loong_array_mip_layout), so the deepest levels of a large texture
    * end at 2 or 1 texel rows.  The Morton arithmetic below still describes
    * them - with pitch < 4 there is a single tile column, so every texel
    * lives in tile 0 - and refusing them here turns those levels into a
    * failed transfer map (GL_OUT_OF_MEMORY in glGetTexImage).  Only the
    * element bound can actually be exceeded. */
   if (!pitch || layout->size < block_bits / 8)
      return false;

   const uint64_t tile = (uint64_t)(y >> 2) * (pitch >> 2) + (x >> 2);
   /* Tile mode 2 stores 4x4 blocks in Morton order. */
   const unsigned intra = ((y & 2) << 2) | ((x & 2) << 1) |
                          ((y & 1) << 1) | (x & 1);
   if (tile > (UINT64_MAX - intra) / 16)
      return false;
   const uint64_t element = tile * 16 + intra;
   if (element > (layout->size - block_bits / 8) / (block_bits / 8))
      return false;
   const uint64_t tiled = element * (block_bits / 8);
   if (offset)
      *offset = tiled;
   return true;
}

bool
loong_resource_layer_offset(const struct loong_resource *resource,
                            unsigned level, unsigned layer, uint64_t *offset)
{
   if (!resource || !offset || level > resource->base.last_level ||
       layer >= loong_resource_level_layers(&resource->base, level))
      return false;

   const bool array = loong_layered_target(resource->base.target);
   const uint64_t layer_stride =
      array ? resource->array_stride : resource->levels[level].size;
   if (!layer_stride ||
       layer > (UINT64_MAX - resource->levels[level].offset) / layer_stride)
      return false;
   *offset = resource->levels[level].offset + (uint64_t)layer * layer_stride;
   return *offset < resource->layout_size;
}

/* LOONG_DUMP_BO=<path>: raw BO readback for layout debugging.  Appends one
 * header line and then the first `bytes` bytes of the BO as
 * "<byte-offset> <dword>" lines.  A no-op unless the variable is set. */
void
loong_dump_bo(struct loong_screen *screen, struct loong_resource *resource,
              const char *why, uint64_t bytes)
{
   if (!LOONG_DBG(LOONG_DBG_DUMP_BO) || !loong_dbg.dump_bo_path || !screen ||
       !resource || !resource->bo)
      return;
   void *map = NULL;
   if (screen->ws->bo_map(resource->bo, &map) || !map)
      return;
   FILE *f = fopen(loong_dbg.dump_bo_path, "a");
   if (f) {
      fprintf(f,
              "== %s gpu=%llx off=%llu stride=%u lvl0=%llu lvl0stride=%u "
              "alloc=%llu layout=%llu fmt=%s w=%u h=%u samples=%u arr=%u "
              "tiled=%d tilemode=%u\n",
              why ? why : "-", (unsigned long long)resource->gpu_address,
              (unsigned long long)resource->offset, resource->stride,
              (unsigned long long)resource->levels[0].size,
              resource->levels[0].stride,
              (unsigned long long)resource->alloc_size,
              (unsigned long long)resource->layout_size,
              util_format_short_name(resource->base.format),
              resource->base.width0, resource->base.height0,
              resource->base.nr_samples, resource->base.array_size,
              resource->tiled ? 1 : 0, resource->tiling_mode);
      const uint32_t *words = (const uint32_t *)map;
      const uint64_t avail = resource->alloc_size / sizeof(uint32_t);
      const uint64_t count = MIN2(bytes / sizeof(uint32_t), avail);
      for (uint64_t i = 0; i < count; ++i)
         fprintf(f, "%08llx %08x\n", (unsigned long long)(i * 4), words[i]);
      fclose(f);
   }
   screen->ws->bo_unmap(resource->bo);
}

/* D16 <-> Z32_FLOAT-carrier conversion: 16->32 packs the exact UNORM
 * value as float bits (v / 65535); 32->16 rounds back to the nearest
 * 16-bit UNORM (exact for values the CPU uploaded). */
static void
loong_z16_convert(const void *src, void *dst, size_t pixels, bool to_z16)
{
   if (to_z16) {
      const uint32_t *in = src;
      uint16_t *out = dst;
      for (size_t i = 0; i < pixels; ++i)
         out[i] = (uint16_t)CLAMP((int)lroundf(uif(in[i]) * 65535.0f),
                                  0, 65535);
   } else {
      const uint16_t *in = src;
      uint32_t *out = dst;
      for (size_t i = 0; i < pixels; ++i)
         out[i] = fui((float)in[i] / 65535.0f);
   }
}

/* 16-bit packed colour <-> RGBA8 carrier: LG200 has no native 16-bit packed
 * image tuple, so the exposed format rides the RGBA8 tile-2 surface exactly
 * as D16 rides Z32_FLOAT.  The CPU staging holds the exposed-format texels;
 * loong_storage_format() supplies the carrier geometry and this converts
 * between the two. */
static void
loong_packed16_convert(enum pipe_format exposed, const void *src, void *dst,
                       size_t pixels, bool to_exposed)
{
   const unsigned packed_block = util_format_get_blocksize(exposed);
   const unsigned carrier_block =
      util_format_get_blocksize(loong_storage_format(exposed));
   for (size_t i = 0; i < pixels; ++i) {
      union pipe_color_union color;
      if (to_exposed) {
         util_format_unpack_rgba(PIPE_FORMAT_R8G8B8A8_UNORM, &color,
                                 (const uint8_t *)src + i * carrier_block, 1);
         util_format_pack_rgba(exposed, (uint8_t *)dst + i * packed_block,
                               &color, 1);
      } else {
         util_format_unpack_rgba(exposed, &color,
                                 (const uint8_t *)src + i * packed_block, 1);
         util_format_pack_rgba(PIPE_FORMAT_R8G8B8A8_UNORM,
                               (uint8_t *)dst + i * carrier_block, &color, 1);
      }
   }
}

static void
loong_carrier_convert(enum pipe_format format, const void *src, void *dst,
                      size_t pixels, bool to_exposed)
{
   if (format == PIPE_FORMAT_Z16_UNORM)
      loong_z16_convert(src, dst, pixels, to_exposed);
   else
      loong_packed16_convert(format, src, dst, pixels, to_exposed);
}

static bool
loong_tile2_transfer_copy(struct loong_resource *resource, unsigned level,
                          const struct pipe_box *box, uint8_t *raw,
                          uint8_t *linear, unsigned stride,
                          unsigned layer_stride, bool to_linear)
{
   const unsigned block_size =
      util_format_get_blocksize(loong_storage_format(resource->base.format));
   if (LOONG_DBG(LOONG_DBG_DUMP_CLEAR) && box->width <= 64 && box->height <= 64)
      fprintf(stderr,
              "loong: tile2-copy fmt=%s stride=%u box=%ux%u@(%d,%d) bo=%p "
              "gpu=%llx to_linear=%d\n",
              util_format_name(resource->base.format), stride, box->width,
              box->height, box->x, box->y, (void *)resource->bo,
              (unsigned long long)resource->gpu_address, (int)to_linear);
   /* The tile-2 address is arithmetic, and the layer offset is constant
    * across a layer: calling loong_resource_tile2_offset() and
    * loong_resource_layer_offset() per *texel* puts several divisions and two
    * non-inlined calls into the innermost loop.  The caller has already
    * validated the box through loong_resource_tile2_offset (the last element
    * of the box is the highest tile), so the loop computes the offsets
    * directly. */
   const unsigned block_bits = loong_block_bits(resource);
   if (!block_bits)
      return false;
   const unsigned pitch =
      resource->levels[level].stride * 8 / block_bits;
   const unsigned tiles_per_row = pitch >> 2;
   const bool trace = LOONG_DBG(LOONG_DBG_DUMP_CLEAR) && box->width <= 64 &&
                      box->height <= 64;
   /* The loop below walks z as the layer and y as the row inside it.  For
    * PIPE_TEXTURE_1D_ARRAY the caller's box holds the layer run in y and each
    * layer is a single row, so read the same box through that mapping instead
    * of requiring every caller to reshape it: the staging buffer keeps the
    * application's shape (one contiguous row per layer), which is also what
    * transfer->layer_stride = stride * height describes.
    *
    * Only a box that actually carries several layers in y is the reshaped
    * form; a one-row box names its layer in z like every other target.
    * Treating every 1D-array box as layer-in-y makes the per-layer sub-image
    * copies land on layer 0 for every layer: the transfer maps are issued as
    * box=0,0,<layer> 32x1x1, so box->y is 0 and every layer of the texture
    * aliases layer 0. */
   const bool layer_in_y = resource->base.target == PIPE_TEXTURE_1D_ARRAY &&
                           box->height > 1 && box->depth == 1;
   const unsigned layer_count = layer_in_y ? box->height : box->depth;
   const unsigned row_count = layer_in_y ? 1 : box->height;
   for (unsigned z = 0; z < layer_count; ++z) {
      uint64_t layer_offset;
      if (!loong_resource_layer_offset(resource, level,
                                       (layer_in_y ? box->y : box->z) + z,
                                       &layer_offset))
         return false;
      uint8_t *raw_layer = raw + layer_offset;
      uint8_t *linear_layer = linear + (uint64_t)z * layer_stride;
      for (unsigned y = 0; y < row_count; ++y) {
         const unsigned py = (layer_in_y ? 0 : box->y) + y;
         const uint64_t tile_row = (uint64_t)(py >> 2) * tiles_per_row;
         const unsigned intra_y = ((py & 2) << 2) | ((py & 1) << 1);
         uint8_t *linear_row = linear_layer + (uint64_t)y * stride;
         unsigned x = 0;
         /* Morton order keeps an even x pair consecutive: the x part
          * contributes ((x & 2) << 1) | (x & 1), which is 0,1,4,5 for
          * x = 0..3 - so the texels of an even-aligned pair sit 8 bytes
          * apart on the linear side and back to back inside the tile, and
          * one 8-byte copy replaces two 4-byte ones. */
         if (block_size == 4 && (box->x & 1) == 0 && (box->width & 1) == 0 &&
             box->width >= 2) {
            for (; x + 2 <= box->width; x += 2) {
               const unsigned px = box->x + x;
               const uint64_t element =
                  (tile_row + (px >> 2)) * 16 + intra_y +
                  (((px & 2) << 1) | (px & 1));
               uint8_t *tiled_pair = raw_layer + element * 4;
               uint8_t *linear_pair = linear_row + (uint64_t)x * 4;
               if (trace && x == 0 && box->z + z == 0 &&
                   (y == 0 || y == 4))
                  fprintf(stderr, "loong: tile2-copy px(0,%u) tiled=%llu\n", y,
                          (unsigned long long)(element * 4));
               if (to_linear)
                  memcpy(linear_pair, tiled_pair, 8);
               else
                  memcpy(tiled_pair, linear_pair, 8);
            }
         }
         for (; x < box->width; ++x) {
            const unsigned px = box->x + x;
            const uint64_t element =
               (tile_row + (px >> 2)) * 16 + intra_y;
            const unsigned intra = ((px & 2) << 1) | (px & 1);
            if (trace && x == 0 && box->z + z == 0 && (y == 0 || y == 4))
               fprintf(stderr, "loong: tile2-copy px(0,%u) tiled=%llu\n", y,
                       (unsigned long long)((element + intra) * block_size));
            uint8_t *tiled_pixel =
               raw_layer + (element + intra) * block_size;
            uint8_t *linear_pixel = linear_row + (uint64_t)x * block_size;
            if (to_linear)
               memcpy(linear_pixel, tiled_pixel, block_size);
            else
               memcpy(tiled_pixel, linear_pixel, block_size);
         }
      }
   }
   return true;
}

/*
 * A transfer map that returns NULL reaches the caller as a failed operation it
 * can only report as GL_OUT_OF_MEMORY (u_default_texture_subdata, and
 * _mesa_map_renderbuffer for a readback), with nothing that says which check
 * refused or what the request was.  Say it once per reason: the failure path is
 * exceptional, so this costs nothing on the maps that succeed.
 */
static void
loong_map_refused(struct pipe_context *pctx, struct pipe_resource *pres,
                  unsigned level, const struct pipe_box *box, unsigned usage,
                  const char *reason)
{
   static unsigned logged;
   struct loong_context *ctx;

   if (!pctx || !pres)
      return;
   ctx = loong_context(pctx);
   ctx->stats.map_refused++;
   if (logged++ >= 8)
      return;
   mesa_loge(
           "loong: transfer map refused (%s): target %u %s level %u %ux%ux%u"
           " at %d,%d,%d usage %#x samples %u\n",
           reason, (unsigned)pres->target, util_format_short_name(pres->format),
           level, box ? box->width : 0, box ? box->height : 0,
           box ? box->depth : 0, box ? box->x : 0, box ? box->y : 0,
           box ? box->z : 0, usage, pres->nr_samples);
}

#define LOONG_MAP_REFUSE(why)                                                \
   do {                                                                      \
      loong_map_refused(pctx, pres, level, box, usage, (why));                \
      return NULL;                                                           \
   } while (0)

/*
 * Map a staged resource's BO for the CPU, returning the reason the map has to
 * fail or NULL when it succeeded.
 *
 * Mesa maps the same BO twice for a packed depth/stencil surface: glReadPixels
 * reads the depth attachment and the stencil attachment, and an application
 * that attached one texture to both (readpix.c,
 * fast_read_depth_stencil_pixels_separate) makes those the same buffer.  The
 * second map cannot take a second whole-BO CPU lease while the first one holds
 * it.  The outer map has already drained the batch and proved that no GPU work
 * can be using the BO, so the nested map inherits that guarantee and takes no
 * lease of its own - leaving cpu_access NULL is also what keeps its unmap from
 * releasing the outer lease, exactly as the direct path below does it for the
 * same reason.
 */
static const char *
loong_transfer_map_bo(struct loong_screen *screen,
                      struct loong_resource *resource, unsigned usage,
                      struct loong_transfer *transfer)
{
   int lease = loong_transfer_access_begin(screen, resource, usage, transfer);
   int ret;

   if (lease && !resource->map_count)
      return "cpu access lease";
   ret = screen->ws->bo_map(resource->bo, &transfer->map);
   if (ret || !transfer->map) {
      if (!ret)
         screen->ws->bo_unmap(resource->bo);
      return "bo map";
   }
   return NULL;
}

static void *
loong_tile2_transfer_map(struct pipe_context *pctx,
                         struct pipe_resource *pres, unsigned level,
                         unsigned usage, const struct pipe_box *box,
                         struct pipe_transfer **out_transfer)
{
   const bool read = usage & PIPE_MAP_READ;
   const bool write = usage & PIPE_MAP_WRITE;
   /* Explicit-flush maps are accepted on every layout: this path stages the
    * whole box and copies it back in transfer_unmap(), so every CPU store
    * reaches the resource - a stronger guarantee than the
    * PIPE_MAP_FLUSH_EXPLICIT minimum (loong_transfer_flush_region has
    * nothing to publish).  Only the flags this staging shape cannot serve
    * are refused. */
   if ((!read && !write) ||
       (usage & (PIPE_MAP_DIRECTLY | PIPE_MAP_PERSISTENT |
                 PIPE_MAP_COHERENT)))
      LOONG_MAP_REFUSE("flags");

   /* D16 is stored on the 4-byte Z24 carrier: the GPU-side tile pass runs
    * in carrier pixels, then the staging converts widths 32<->16. */
   const bool z16 = pres->format == PIPE_FORMAT_Z16_UNORM;
   const unsigned carrier_block =
      util_format_get_blocksize(loong_storage_format(pres->format));
   if (!carrier_block || box->width > UINT_MAX / carrier_block)
      LOONG_MAP_REFUSE("carrier block size");
   const unsigned carrier_stride = box->width * carrier_block;
   if ((uint64_t)carrier_stride * box->height > UINT_MAX ||
       (uint64_t)carrier_stride * box->height * box->depth > SIZE_MAX)
      LOONG_MAP_REFUSE("carrier staging size");
   const unsigned carrier_layer_stride = carrier_stride * box->height;
   const size_t carrier_size = (size_t)carrier_layer_stride * box->depth;

   const unsigned block_size = util_format_get_blocksize(pres->format);
   if (!block_size || box->width > UINT_MAX / block_size)
      LOONG_MAP_REFUSE("pixel block size");
   const unsigned stride = box->width * block_size;
   if ((uint64_t)stride * box->height > UINT_MAX ||
       (uint64_t)stride * box->height * box->depth > SIZE_MAX)
      LOONG_MAP_REFUSE("staging size");
   const unsigned layer_stride = stride * box->height;
   const size_t size = (size_t)layer_stride * box->depth;
   /* A format stored on a wider carrier (D16 on Z32_FLOAT, packed 16-bit
    * colour on RGBA8) stages in carrier pixels and converts widths. */
   const bool carrier = carrier_block != block_size;
   struct loong_resource *resource = loong_resource(pres);
   /* Validate the far corner of the box: this call IS the bounds check for
    * the staging path (loong_tile2_transfer_copy relies on it), so it is a
    * predicate, not a value computation.  Passing NULL for the offset keeps
    * that intent visible instead of computing and dropping a value.
    *
    * PIPE_TEXTURE_1D_ARRAY keeps its layer run in y while height0 is 1, so
    * the far corner of the box is (x, layer) and the row bound does not
    * apply.  Checking it as a row rejects every 1D-array sub-image upload:
    * the map returns NULL, glTexSubImage1D reports GL_OUT_OF_MEMORY and the
    * texture keeps its old contents. */
   const bool layer_in_y = pres->target == PIPE_TEXTURE_1D_ARRAY;
   if (!loong_resource_tile2_offset(resource, level, box->x + box->width - 1,
                                    layer_in_y ? 0
                                               : box->y + box->height - 1,
                                    NULL) ||
       (layer_in_y &&
        box->y + box->height > loong_resource_level_layers(pres, level)))
      LOONG_MAP_REFUSE("tile-2 offset");

   struct loong_transfer *transfer = CALLOC_STRUCT(loong_transfer);
   if (!transfer)
      LOONG_MAP_REFUSE("transfer allocation");
   const int64_t alloc_t0 = os_time_get_nano();
   transfer->cpu_staging = MALLOC(size);
   loong_context(pctx)->stats.scratch_alloc_ns +=
      (uint64_t)(os_time_get_nano() - alloc_t0);
   if (!transfer->cpu_staging) {
      FREE(transfer);
      return NULL;
   }

   void *staging = transfer->cpu_staging;
   unsigned copy_stride = stride;
   unsigned copy_layer_stride = layer_stride;
   if (carrier) {
      transfer->carrier = MALLOC(carrier_size);
      if (!transfer->carrier)
         goto fail;
      staging = transfer->carrier;
      copy_stride = carrier_stride;
      copy_layer_stride = carrier_layer_stride;
   }

   struct loong_screen *screen = loong_screen(pctx->screen);
   const char *map_refused = loong_transfer_map_bo(screen, resource, usage,
                                                   transfer);
   if (map_refused) {
      loong_map_refused(pctx, pres, level, box, usage, map_refused);
      goto fail;
   }

   uint8_t *raw = (uint8_t *)transfer->map + resource->offset;
   if (LOONG_DBG(LOONG_DBG_DUMP_CLEAR) && z16) {
      for (unsigned off = 0; off < 16384; off += 1024)
         fprintf(stderr, "loong: z16 raw[%5u]=%08x %08x %08x %08x\n", off,
                 *(const uint32_t *)(raw + off),
                 *(const uint32_t *)(raw + off + 4),
                 *(const uint32_t *)(raw + off + 8),
                 *(const uint32_t *)(raw + off + 12));
   }
   if (read && !loong_tile2_transfer_copy(
                  resource, level, box, raw, staging, copy_stride,
                  copy_layer_stride, true)) {
      screen->ws->bo_unmap(resource->bo);
      goto fail;
   }
   if (carrier) {
      const size_t pixels = (size_t)box->width * box->height * box->depth;
      if (read)
         loong_carrier_convert(pres->format, transfer->carrier,
                               transfer->cpu_staging, pixels, true);
   }

   pipe_resource_reference(&transfer->base.resource, pres);
   transfer->base.level = level;
   transfer->base.usage = usage;
   transfer->base.box = *box;
   transfer->base.stride = stride;
   transfer->base.layer_stride = layer_stride;
   *out_transfer = &transfer->base;
   return transfer->cpu_staging;

fail:
   if (transfer->cpu_access)
      loong_transfer_access_end(loong_context(pctx), transfer);
   FREE(transfer->carrier);
   FREE(transfer->cpu_staging);
   FREE(transfer);
   return NULL;
}

/* Hardware tile address, relative to the level, of sample \`sample\` of
 * pixel (x, y) on a 4x depth/stencil surface.  Derived in loong_msaa_layout.
 * Only carriers up to two 4-byte words are described (the carrier of every
 * depth/stencil format this path accepts). */
static bool
loong_msaa_depth_offset(const struct loong_resource *resource, unsigned level,
                        unsigned x, unsigned y, unsigned sample,
                        uint64_t *offset)
{
   if (!resource || !offset || level > resource->base.last_level ||
       sample > 3)
      return false;
   const struct loong_resource_level *layout = &resource->levels[level];
   const unsigned block = util_format_get_blocksize(
      loong_storage_format(resource->base.format));
   /* The map is described for carriers up to two 4-byte words (the 8-byte
    * Z32_FLOAT_S8X24 depth/stencil carrier included); every term below is
    * scaled by the carrier width. */
   if (!block || block > 2 * sizeof(uint32_t) || layout->stride % block ||
       !layout->width || !layout->height || x >= layout->width ||
       y >= layout->height)
      return false;
   /* One four-row group per (pitch/4) 256-byte tiles, in the hardware's
    * row order: Mesa hands a renderbuffer map the row index in the
    * resource's own (top-down) order after flipping the framebuffer's
    * bottom-up window row, so the transfer row is used as it stands. */
   const uint64_t tile = 64u * block;
   const uint64_t group = (uint64_t)(layout->stride / block / 4) * tile;
   const unsigned h = y;
   const unsigned xm = x % 4;
   *offset = (uint64_t)(h / 4) * group +
             (uint64_t)((h >> 1) & 1) * (32u * block) +
             (uint64_t)(h & 1) * (8u * block) +
             (uint64_t)(x / 4) * tile +
             (uint64_t)(xm >= 2 ? 16u * block : 0u) +
             (uint64_t)((x & 1) ? 4u * block : 0u) +
             (uint64_t)sample * block;
   return true;
}

/* Move a box between the hardware 4x depth/stencil map and a linear
 * staging buffer of \`block_size\`-byte carrier words.  A read takes
 * sample 0 (the resolve's SAMPLE_ZERO contract); a write stores the same
 * value in all four sample words, which is what a full-coverage draw
 * writes as well. */
bool
loong_resource_msaa_sample_offset(const struct loong_resource *resource,
                                  unsigned level, unsigned x, unsigned y,
                                  unsigned sample, uint64_t *offset)
{
   return loong_msaa_depth_offset(resource, level, x, y, sample, offset);
}

static bool
loong_msaa_transfer_copy(const struct loong_resource *resource, unsigned level,
                         const struct pipe_box *box, const uint8_t *raw,
                         uint8_t *linear, unsigned stride,
                         unsigned layer_stride, unsigned block_size,
                         bool to_linear)
{
   for (unsigned z = 0; z < box->depth; ++z) {
      uint64_t layer_offset;
      if (!loong_resource_layer_offset(resource, level, box->z + z,
                                       &layer_offset))
         return false;
      for (unsigned y = 0; y < box->height; ++y) {
         for (unsigned x = 0; x < box->width; ++x) {
            uint8_t *linear_pixel = linear + (uint64_t)z * layer_stride +
                                    (uint64_t)y * stride +
                                    (uint64_t)x * block_size;
            for (unsigned s = 0; s < 4; ++s) {
               uint64_t offset;
               if (!loong_msaa_depth_offset(resource, level, box->x + x,
                                            box->y + y, s, &offset))
                  return false;
               uint8_t *tiled_pixel = (uint8_t *)raw + layer_offset + offset;
               if (to_linear) {
                  if (s == 0)
                     memcpy(linear_pixel, tiled_pixel, block_size);
               } else {
                  memcpy(tiled_pixel, linear_pixel, block_size);
               }
            }
         }
      }
   }
   return true;
}

/* A 4x -> 4x depth/stencil blit must keep every sample, which the staging
 * map above cannot do: it stages sample 0 on a read and stores one value in
 * all four sample words on a write.  That collapse is the resolve/expand
 * contract, but applied to a same-count copy it overwrites samples 1..3 with
 * sample 0, and a multisampled manifest that draws through the copied
 * stencil then resolves the wrong coverage.  Both BOs are mapped at once -
 * libdrm keeps a refcounted CPU map per BO - and the aspect mask of a packed
 * Z+S carrier is applied word by word, exactly as the staging path does. */
bool
loong_msaa_depth_copy_samples(struct pipe_context *pctx,
                              const struct loong_msaa_sample_copy *copy)
{
   if (!pctx || !copy || !copy->src || !copy->dst ||
       copy->src->nr_samples < 2 || copy->dst->nr_samples < 2 ||
       copy->src->nr_samples != copy->dst->nr_samples ||
       copy->dst_box.width <= 0 || copy->dst_box.height <= 0 ||
       copy->dst_box.depth <= 0 || copy->src_box.width <= 0 ||
       copy->src_box.height <= 0 || copy->src_box.depth <= 0 ||
       copy->dst_box.depth != copy->src_box.depth ||
       copy->dst_box.width != copy->src_box.width ||
       copy->dst_box.height != copy->src_box.height ||
       copy->dst_box.x < 0 || copy->dst_box.y < 0 ||
       copy->src_box.x < 0 || copy->src_box.y < 0 ||
       copy->dst_box.z < 0 || copy->src_box.z < 0)
      return false;

   struct loong_resource *sres = loong_resource(copy->src);
   struct loong_resource *dres = loong_resource(copy->dst);
   if (util_format_get_blocksize(loong_storage_format(copy->src->format)) !=
          sizeof(uint32_t) ||
       util_format_get_blocksize(loong_storage_format(copy->dst->format)) !=
          sizeof(uint32_t) ||
       !(copy->src->format == copy->dst->format ||
         (copy->src->format == PIPE_FORMAT_X8Z24_UNORM &&
          copy->dst->format == PIPE_FORMAT_S8_UINT_Z24_UNORM) ||
         (copy->src->format == PIPE_FORMAT_S8_UINT_Z24_UNORM &&
          copy->dst->format == PIPE_FORMAT_X8Z24_UNORM)))
      return false;

   /* Same submission barrier as the staging map, but scoped to the two
    * resources this copy touches: the GPU may still be writing the source
    * of an application that blits right after a draw, while unrelated
    * in-flight work must not stall the CPU read.  A drain that did not
    * complete returns no copy. */
   struct loong_context *ctx = loong_context(pctx);
   if (!loong_batch_sync_bo_for_cpu_access(ctx, sres->bo,
                                          LOONG_CPU_ACCESS_READ) ||
       !loong_batch_sync_bo_for_cpu_access(ctx, dres->bo,
                                          LOONG_CPU_ACCESS_WRITE))
      return false;

   struct loong_winsys *ws = loong_screen(pctx->screen)->ws;
   const uint64_t sid = ws->bo_get_id(sres->bo);
   const uint64_t did = ws->bo_get_id(dres->bo);
   const bool alias = sid == did;
   struct loong_resource *first = sid < did ? sres : dres;
   struct loong_resource *second = sid < did ? dres : sres;
   struct loong_cpu_map maps[2] = {0};
   const unsigned rw = LOONG_CPU_READ | LOONG_CPU_WRITE;
   if (!loong_cpu_map_begin(ctx, first,
                            first == dres ? rw : LOONG_CPU_READ, &maps[0]))
      return false;
   if (!alias && !loong_cpu_map_begin(ctx, second,
                      second == dres ? rw : LOONG_CPU_READ, &maps[1])) {
      loong_cpu_map_end(ctx, &maps[0]);
      return false;
   }
   const unsigned si = alias || first == sres ? 0 : 1;
   const unsigned di = alias || first == dres ? 0 : 1;
   const uint8_t *sraw = (const uint8_t *)maps[si].ptr + sres->offset;
   uint8_t *draw = (uint8_t *)maps[di].ptr + dres->offset;

   bool ok = true;
   for (unsigned z = 0; ok && z < (unsigned)copy->dst_box.depth; ++z) {
      uint64_t s_layer = 0, d_layer = 0;
      if (!loong_resource_layer_offset(sres, copy->src_level,
                                       copy->src_box.z + z, &s_layer) ||
          !loong_resource_layer_offset(dres, copy->dst_level,
                                       copy->dst_box.z + z, &d_layer)) {
         ok = false;
         break;
      }
      for (unsigned y = 0; ok && y < (unsigned)copy->dst_box.height; ++y) {
         const unsigned logical_y = copy->logical_y + y;
         const unsigned read_y =
            copy->flip_y ? (unsigned)copy->src_box.height - 1 - logical_y
                         : logical_y;
         for (unsigned x = 0; ok && x < (unsigned)copy->dst_box.width; ++x) {
            const unsigned logical_x = copy->logical_x + x;
            const unsigned read_x =
               copy->flip_x ? (unsigned)copy->src_box.width - 1 - logical_x
                            : logical_x;
            for (unsigned s = 0; s < 4; ++s) {
               uint64_t s_offset = 0, d_offset = 0;
               if (!loong_msaa_depth_offset(
                      sres, copy->src_level, copy->src_box.x + read_x,
                      copy->src_box.y + read_y, s, &s_offset) ||
                   !loong_msaa_depth_offset(
                      dres, copy->dst_level, copy->dst_box.x + x,
                      copy->dst_box.y + y, s, &d_offset)) {
                  ok = false;
                  break;
               }
               uint32_t word;
               memcpy(&word, sraw + s_layer + s_offset, sizeof(word));
               if (copy->aspect_mask != UINT32_MAX) {
                  uint32_t keep;
                  memcpy(&keep, draw + d_layer + d_offset, sizeof(keep));
                  word = (keep & ~copy->aspect_mask) |
                         (word & copy->aspect_mask);
               }
               memcpy(draw + d_layer + d_offset, &word, sizeof(word));
            }
         }
      }
   }
   if (!alias && !loong_cpu_map_end(ctx, &maps[1])) ok = false;
   if (!loong_cpu_map_end(ctx, &maps[0])) ok = false;
   return ok;
}

/* The implicit CPU-access drain, with the one flag that removes it:
 * PIPE_MAP_UNSYNCHRONIZED means the caller owns the hazard and the driver
 * must not sync.  Honoring it is what keeps the per-draw uploaders cheap:
 * u_upload_mgr maps its buffer with WRITE|UNSYNCHRONIZED|FLUSH_EXPLICIT
 * whenever the screen does not advertise buffer_map_persistent_coherent
 * (this driver does not), allocates regions monotonically inside the
 * buffer, and on exhaustion creates a fresh buffer and drops its own
 * reference - so no region it handed out is ever rewritten, and the BO
 * survives on the submission's pipe_resource reference until its fence
 * signals.  App mappings that pass GL_MAP_UNSYNCHRONIZED_BIT promise the
 * same thing.  Every other map keeps the per-resource drain.  Returning
 * true here does NOT excuse the separate waits a layout path performs for
 * work it queued itself (the tiled read's detile copy still waits for its
 * staging). */
static bool
loong_transfer_sync_for_cpu(struct pipe_context *pctx,
                            struct pipe_resource *pres, unsigned usage)
{
   if (usage & PIPE_MAP_UNSYNCHRONIZED) {
      struct loong_context *ctx = loong_context(pctx);
      ctx->stats.cpu_map_unsynchronized++;
      /* A later map of another BO can submit this batch while the CPU
       * still owns the write lease. Publish pending readers first, since
       * the winsys tracks leases at BO granularity even for disjoint ranges. */
      const bool uploader = pres->usage == PIPE_USAGE_STREAM &&
                            (pres->flags & PIPE_RESOURCE_FLAG_SINGLE_THREAD_USE) &&
                            (usage & PIPE_MAP_FLUSH_EXPLICIT);
      if (!uploader && (usage & PIPE_MAP_WRITE) && pres->target == PIPE_BUFFER &&
          loong_batch_has_pending(ctx) &&
          loong_batch_pending_references_bo(ctx, loong_resource(pres)->bo)) {
         if (usage & PIPE_MAP_DONTBLOCK)
            return false;
         return loong_batch_flush_site(ctx, LOONG_FLUSH_SITE_TRANSFER_UNMAP);
      }
      return true;
   }
   /* Even a fresh discard allocation follows an explicit server wait. */
   if (!loong_batch_wait_server_sync(loong_context(pctx),
         usage & PIPE_MAP_DONTBLOCK ? 0 : LOONG_CPU_ACCESS_TIMEOUT_NS))
      return false;
   enum loong_cpu_access access = LOONG_CPU_ACCESS_READ;
   const bool discard_write =
      usage & (PIPE_MAP_DISCARD_WHOLE_RESOURCE | PIPE_MAP_DISCARD_RANGE);
   if (discard_write)
      access = LOONG_CPU_ACCESS_DISCARD_WRITE;
   else if (usage & PIPE_MAP_WRITE)
      access = LOONG_CPU_ACCESS_WRITE;
   /* A whole-resource discard does not have to wait for anything: give the
    * CPU a fresh BO and let the in-flight command streams finish on the old
    * one.  Everything the rename cannot serve - a partial discard, an
    * imported/shared or currently mapped resource, a failed allocation -
    * falls through to the discard-write drain below. */
   if ((usage & PIPE_MAP_DISCARD_WHOLE_RESOURCE) &&
       (usage & PIPE_MAP_WRITE) && pres->target == PIPE_BUFFER) {
      struct loong_context *ctx = loong_context(pctx);
      struct loong_screen *screen = loong_screen(pctx->screen);
      struct loong_resource *resource = loong_resource(pres);
      /* The pending batch's state blocks already name the old address, so it
       * has to become a submission before the tracker can account for it.
       * This is a submit, not a wait. */
      if (loong_batch_has_pending(ctx) &&
          !loong_batch_flush_site(ctx, LOONG_FLUSH_SITE_TRANSFER_UNMAP))
         return false;
      if (!loong_screen_bo_access_count(screen, resource->bo))
         return true; /* nothing in flight: no drain and no rename churn */
      if (loong_resource_rename_bo(ctx, resource))
         return true;
   }
   struct loong_context *ctx = loong_context(pctx);
   const uint64_t waits = ctx->stats.cpu_map_waits;
   bool ready = loong_batch_sync_bo_for_cpu_access(ctx, loong_resource(pres)->bo, access);
   if (ready && access == LOONG_CPU_ACCESS_WRITE && pres->target == PIPE_BUFFER &&
       (pres->bind & PIPE_BIND_VERTEX_BUFFER) && ctx->stats.cpu_map_waits != waits)
      ctx->vertex_map_waited = true;
   return ready;
}

static void *
loong_msaa_transfer_map(struct pipe_context *pctx, struct pipe_resource *pres,
                        unsigned level, unsigned usage,
                        const struct pipe_box *box,
                        struct pipe_transfer **out_transfer)
{
   const bool read = usage & PIPE_MAP_READ;
   const bool write = usage & PIPE_MAP_WRITE;
   /* READ_WRITE is a real request (glDrawPixels(GL_STENCIL_INDEX) into a
    * combined depth/stencil attachment maps the surface to read the depth
    * half, keeps it, and writes the stencil half back), so only a map with
    * no access at all is refused here. */
   /* Explicit flush is served by the same staging copy-back as the other
    * layouts (see loong_tile2_transfer_map). */
   if ((!read && !write) ||
       (usage & (PIPE_MAP_DIRECTLY | PIPE_MAP_PERSISTENT |
                 PIPE_MAP_COHERENT)) ||
       !loong_transfer_box_valid(pres, level, usage, box))
      return NULL;
   /* Carriers up to two 4-byte words have a decoded map (the 8-byte
    * Z32_FLOAT_S8X24 depth/stencil surface included). */
   const unsigned msaa_carrier_block = util_format_get_blocksize(
      loong_storage_format(pres->format));
   if (msaa_carrier_block != sizeof(uint32_t) &&
       msaa_carrier_block != 2 * sizeof(uint32_t))
      return NULL;

   /* D16 rides the Z32_FLOAT carrier: the tile pass moves carrier words and
    * the staging converts widths 32<->16, exactly as the tile2 path does. */
   const bool z16 = pres->format == PIPE_FORMAT_Z16_UNORM;
   const unsigned carrier_block =
      util_format_get_blocksize(loong_storage_format(pres->format));
   const unsigned carrier_stride = box->width * carrier_block;
   const unsigned carrier_layer_stride = carrier_stride * box->height;
   const size_t carrier_size = (size_t)carrier_layer_stride * box->depth;
   const unsigned block_size = util_format_get_blocksize(pres->format);
   if (!block_size || box->width > UINT_MAX / block_size)
      return NULL;
   const unsigned stride = box->width * block_size;
   if ((uint64_t)stride * box->height > UINT_MAX ||
       (uint64_t)stride * box->height * box->depth > SIZE_MAX)
      return NULL;
   const unsigned layer_stride = stride * box->height;
   const size_t size = (size_t)layer_stride * box->depth;
   const bool carrier = carrier_block != block_size;
   struct loong_resource *resource = loong_resource(pres);

   struct loong_transfer *transfer = CALLOC_STRUCT(loong_transfer);
   if (!transfer)
      return NULL;
   transfer->cpu_staging = MALLOC(size);
   if (!transfer->cpu_staging) {
      FREE(transfer);
      return NULL;
   }

   void *staging = transfer->cpu_staging;
   unsigned copy_stride = stride;
   unsigned copy_layer_stride = layer_stride;
   if (carrier) {
      transfer->carrier = MALLOC(carrier_size);
      if (!transfer->carrier)
         goto fail;
      staging = transfer->carrier;
      copy_stride = carrier_stride;
      copy_layer_stride = carrier_layer_stride;
   }

   /* With asynchronous submissions the GPU may still be writing this
    * surface: an application reads it back right after the draw that
    * produced the pattern.  A CPU map must not race that, so the
    * accumulated batch and the in-flight submissions that reference this
    * BO are drained - unrelated work is left alone.  When the drain fails
    * the map fails with it. */
   if (!loong_transfer_sync_for_cpu(pctx, pres, usage))
      goto fail;

   struct loong_screen *screen = loong_screen(pctx->screen);
   const char *map_refused = loong_transfer_map_bo(screen, resource, usage,
                                                   transfer);
   if (map_refused) {
      loong_map_refused(pctx, pres, level, box, usage, map_refused);
      goto fail;
   }

   {
      uint8_t *raw = (uint8_t *)transfer->map + resource->offset;
      if (read && !loong_msaa_transfer_copy(
                     resource, level, box, raw, staging, copy_stride,
                     copy_layer_stride,
                     carrier ? carrier_block : block_size, true)) {
         screen->ws->bo_unmap(resource->bo);
         goto fail;
      }
   }
   if (carrier) {
      const size_t pixels = (size_t)box->width * box->height * box->depth;
      if (read)
         loong_carrier_convert(pres->format, transfer->carrier,
                               transfer->cpu_staging, pixels, true);
   }

   pipe_resource_reference(&transfer->base.resource, pres);
   transfer->base.level = level;
   transfer->base.usage = usage;
   transfer->base.box = *box;
   transfer->base.stride = stride;
   transfer->base.layer_stride = layer_stride;
   *out_transfer = &transfer->base;
   return transfer->cpu_staging;

fail:
   if (transfer->cpu_access)
      loong_transfer_access_end(loong_context(pctx), transfer);
   FREE(transfer->carrier);
   FREE(transfer->cpu_staging);
   FREE(transfer);
   return NULL;
}

static void *
loong_tiled_transfer_map(struct pipe_context *pctx,
                         struct pipe_resource *pres, unsigned level,
                         unsigned usage, const struct pipe_box *box,
                         struct pipe_transfer **out_transfer)
{
   const unsigned width = u_minify(pres->width0, level);
   const unsigned height = u_minify(pres->height0, level);
   const bool read = usage & PIPE_MAP_READ;
   const bool write = usage & PIPE_MAP_WRITE;
   /* Explicit flush is served by this path's staging copy-back: the whole
    * box returns to the resource in transfer_unmap(), so no flushed-box
    * bookkeeping is needed (see loong_tile2_transfer_map). */
   if (read == write ||
       (usage & (PIPE_MAP_DIRECTLY | PIPE_MAP_PERSISTENT |
                 PIPE_MAP_COHERENT)) ||
       box->x || box->y || box->width != width || box->height != height)
      return NULL;

   const struct pipe_resource staging_template = {
      .target = PIPE_TEXTURE_2D,
      .format = pres->format,
      .width0 = width,
      .height0 = height,
      .depth0 = 1,
      .array_size = 1,
      .usage = PIPE_USAGE_STAGING,
      .bind = read ? PIPE_BIND_RENDER_TARGET | PIPE_BIND_LINEAR
                   : PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR,
   };
   struct pipe_resource *staging =
      pctx->screen->resource_create(pctx->screen, &staging_template);
   if (!staging)
      return NULL;

   struct loong_transfer *transfer = CALLOC_STRUCT(loong_transfer);
   if (!transfer) {
      pipe_resource_reference(&staging, NULL);
      return NULL;
   }

   struct loong_screen *screen = loong_screen(pctx->screen);
   struct loong_resource *staging_resource = loong_resource(staging);
   if (read && pctx->resource_copy_region) {
      pctx->resource_copy_region(pctx, staging, 0, 0, 0, 0, pres, level,
                                 box);
      /* The copy above is a queued draw for every format this staging path
       * serves: it must be submitted and completed before the BO is mapped,
       * or the caller reads a staging the copy has not written yet.  The
       * wait is scoped to the staging BO (the copy's destination): the
       * source's own in-flight work does not have to retire for this read.
       * A drain that cannot complete fails the map instead of handing back
       * the staging. */
      if (!loong_batch_sync_bo_for_cpu_access(loong_context(pctx),
                                             staging_resource->bo,
                                             LOONG_CPU_ACCESS_READ)) {
         pipe_resource_reference(&staging, NULL);
         FREE(transfer);
         return NULL;
      }
   }
   int ret = loong_transfer_access_begin(screen, staging_resource, usage, transfer);
   if (!ret) ret = screen->ws->bo_map(staging_resource->bo, &transfer->map);
   if (ret || !transfer->map) {
      if (!ret)
         screen->ws->bo_unmap(staging_resource->bo);
      loong_transfer_access_end(loong_context(pctx), transfer);
      pipe_resource_reference(&staging, NULL);
      FREE(transfer);
      return NULL;
   }

   pipe_resource_reference(&transfer->base.resource, pres);
   transfer->base.level = level;
   transfer->base.usage = usage;
   transfer->base.box = *box;
   transfer->base.stride = staging_resource->stride;
   transfer->base.layer_stride = staging_resource->layout_size;
   transfer->staging = staging;
   *out_transfer = &transfer->base;
   return (uint8_t *)transfer->map + staging_resource->offset;
}

/* Aggregate map-path attribution: which path the map took, what the caller
 * asked for, how many bytes it covers and how much of that the CPU had to
 * decode/encode.  Printed on the 1024-map cadence rather than per map, so a
 * readback-heavy workload reports the distribution without a hot-path
 * fprintf. */
static void
loong_map_stat(struct loong_context *ctx, enum loong_map_path path,
               unsigned usage, struct pipe_resource *pres,
               const struct pipe_box *box)
{
   ctx->stats.map_calls++;
   ctx->stats.map_path[path]++;
   if ((usage & PIPE_MAP_READ) && (usage & PIPE_MAP_WRITE))
      ctx->stats.map_read_write++;
   else if (usage & PIPE_MAP_WRITE)
      ctx->stats.map_write++;
   else
      ctx->stats.map_read++;
   if (usage & PIPE_MAP_UNSYNCHRONIZED)
      ctx->stats.map_unsynchronized++;
   if (usage & PIPE_MAP_DISCARD_WHOLE_RESOURCE)
      ctx->stats.map_discard_whole++;
   else if (usage & PIPE_MAP_DISCARD_RANGE)
      ctx->stats.map_discard_range++;
   const unsigned block = util_format_get_blocksize(pres->format);
   const uint64_t bytes = (uint64_t)box->width * box->height * box->depth *
                          MAX2(block, 1u);
   ctx->stats.map_bytes += bytes;
   if (path == LOONG_MAP_PATH_TILE2 || path == LOONG_MAP_PATH_MSAA)
      ctx->stats.map_conversion_bytes += bytes;
   if (LOONG_DBG(LOONG_DBG_STAT_DRAW) && (ctx->stats.map_calls & 0x3ff) == 0) {
      fprintf(stderr,
              "loong: map-stat calls=%llu direct=%llu tile2=%llu staged=%llu"
              " msaa=%llu read=%llu write=%llu rw=%llu unsync=%llu"
              " disc=%llu/%llu renames=%llu bytes=%llu conv_bytes=%llu"
              " drain_ns=%llu scratch_ns=%llu\n",
              (unsigned long long)ctx->stats.map_calls,
              (unsigned long long)ctx->stats.map_path[LOONG_MAP_PATH_DIRECT],
              (unsigned long long)ctx->stats.map_path[LOONG_MAP_PATH_TILE2],
              (unsigned long long)ctx->stats.map_path[LOONG_MAP_PATH_STAGED],
              (unsigned long long)ctx->stats.map_path[LOONG_MAP_PATH_MSAA],
              (unsigned long long)ctx->stats.map_read,
              (unsigned long long)ctx->stats.map_write,
              (unsigned long long)ctx->stats.map_read_write,
              (unsigned long long)ctx->stats.map_unsynchronized,
              (unsigned long long)ctx->stats.map_discard_whole,
              (unsigned long long)ctx->stats.map_discard_range,
              (unsigned long long)ctx->stats.discard_renames,
              (unsigned long long)ctx->stats.map_bytes,
              (unsigned long long)ctx->stats.map_conversion_bytes,
              (unsigned long long)ctx->stats.map_drain_ns,
              (unsigned long long)ctx->stats.scratch_alloc_ns);
   }
}

static void *
loong_transfer_map_inner(struct pipe_context *pctx,
                         struct pipe_resource *pres, unsigned level,
                         unsigned usage, const struct pipe_box *box,
                         struct pipe_transfer **out_transfer)
{
   if (out_transfer)
      *out_transfer = NULL;
   if (usage & (PIPE_MAP_PERSISTENT | PIPE_MAP_COHERENT))
      LOONG_MAP_REFUSE("persistent CPU/GPU access unsupported");
   if (!out_transfer ||
       !loong_transfer_box_valid(pres, level, usage, box))
      LOONG_MAP_REFUSE("request");
   if (pres->nr_samples > 1) {
      /* 4x depth/stencil surfaces are exactly what the depth unit and the
       * resolve fetch walk, so a CPU map has to compose/decompose that map
       * (loong_msaa_transfer_map).  Nothing else multisampled can be
       * mapped on the CPU. */
      if (pres->nr_samples == 4 &&
          util_format_is_depth_or_stencil(pres->format)) {
         loong_map_stat(loong_context(pctx), LOONG_MAP_PATH_MSAA, usage,
                        pres, box);
         return loong_msaa_transfer_map(pctx, pres, level, usage, box,
                                        out_transfer);
      }
      LOONG_MAP_REFUSE("multisample layout");
   }

   struct loong_screen *screen = loong_screen(pctx->screen);
   struct loong_resource *resource = loong_resource(pres);
   /* With asynchronous submissions the GPU may still be reading or writing
    * this resource.  A CPU map (read or write) must not race it, but it
    * must not wait for the whole context either: only the accumulated batch
    * and the in-flight submissions that reference THIS BO are drained, and a
    * drain that did not complete returns no mapping at all.
    *
    * The map flags are decision inputs, not decoration:
    *   - UNSYNCHRONIZED removes the drain (caller owns the hazard, see
    *     loong_transfer_sync_for_cpu);
    *   - PERSISTENT|COHERENT|WRITE|UNSYNCHRONIZED selects the cached
    *     mapping below;
    *   - DISCARD_WHOLE_RESOURCE / DISCARD_RANGE mean the previous contents
    *     are undefined, so the staging layouts below can skip reading them
    *     back. */
   const int64_t drain_start = os_time_get_nano();
   const bool drained = loong_transfer_sync_for_cpu(pctx, pres, usage);
   loong_context(pctx)->stats.map_drain_ns +=
      (uint64_t)(os_time_get_nano() - drain_start);
   if (!drained && (usage & PIPE_MAP_DONTBLOCK))
      return NULL;
   if (!drained)
      LOONG_MAP_REFUSE("cpu drain");
   if (LOONG_DBG(LOONG_DBG_DUMP_XFER))
      fprintf(stderr, "loong: xfer map synced fmt=%s tiled=%d\n",
              util_format_short_name(pres->format), resource->tiled);
   if (LOONG_DBG(LOONG_DBG_DUMP_XFER))
      fprintf(stderr, "loong: xfer map res=%p w=%u h=%u lvl=%u box=%u,%u,%ux%u usage=%u tiled=%d fmt=%s stride=%u off=%llu\n",
              (void *)resource, pres->width0, pres->height0, level,
              box->x, box->y, box->width, box->height, usage,
              resource->tiled, util_format_short_name(pres->format),
              resource->levels[level].stride,
              (unsigned long long)resource->levels[level].offset);
   if (loong_depth_format_supported(pres->format) ||
       (resource->tiled &&
        (loong_color_tile2_format(pres->format) ||
         (loong_color_tile2_render_format(pres->format) &&
          (pres->bind & PIPE_BIND_RENDER_TARGET)) ||
         pres->target == PIPE_TEXTURE_3D ||
         loong_layered_target(pres->target)))) {
      loong_map_stat(loong_context(pctx), LOONG_MAP_PATH_TILE2, usage,
                     pres, box);
      return loong_tile2_transfer_map(pctx, pres, level, usage, box,
                                      out_transfer);
   }
   /* A plain 2D mip chain also carries Morton tile-2 planes
    * (loong_tiled_mip_layout sets tiling_mode 2), but a *whole-level* map of
    * one keeps the GPU-staged linear path below, whose stride and layer
    * length its staging layout fixes.  That path only accepts a whole level,
    * so a partial box must go to the CPU Morton decode, which addresses the
    * planes the same way loong_resource_tile2_offset does; otherwise the map
    * comes back NULL, which texstore reports as GL_OUT_OF_MEMORY. */
   const bool partial_box =
      box->x || box->y ||
      box->width != u_minify(pres->width0, level) ||
      box->height != u_minify(pres->height0, level);
   if (resource->tiled && resource->tiling_mode == 2 && partial_box) {
      loong_map_stat(loong_context(pctx), LOONG_MAP_PATH_TILE2, usage,
                     pres, box);
      return loong_tile2_transfer_map(pctx, pres, level, usage, box,
                                      out_transfer);
   }
   if (resource->tiled) {
      loong_map_stat(loong_context(pctx), LOONG_MAP_PATH_STAGED, usage,
                     pres, box);
      return loong_tiled_transfer_map(pctx, pres, level, usage, box,
                                      out_transfer);
   }
   loong_map_stat(loong_context(pctx), LOONG_MAP_PATH_DIRECT, usage,
                  pres, box);

   struct loong_transfer *transfer = CALLOC_STRUCT(loong_transfer);
   if (!transfer)
      return NULL;

   if (loong_transfer_access_begin(screen, resource, usage, transfer)) {
      /* A second map of a resource that already has one open: the CPU lease
       * is whole-BO and refuses a nested writer, but Mesa maps a range of a
       * buffer the application already has mapped (glClearBufferSubData's
       * software path maps the clear range with INVALIDATE_RANGE while the
       * client's glMapBufferRange is live).  The BO is already CPU-mapped in
       * this process and the outer map established that no GPU work can be
       * using it, so serve the nested map from that mapping with no second
       * lease: bo_map() is reference counted and the unmap path pairs it. */
      if (!resource->map_count) {
         FREE(transfer);
         LOONG_MAP_REFUSE("cpu access lease");
      }
   }

   int ret = screen->ws->bo_map(resource->bo, &transfer->map);
   if (ret || !transfer->map) {
      if (!ret)
         screen->ws->bo_unmap(resource->bo);
      loong_transfer_access_end(loong_context(pctx), transfer);
      FREE(transfer);
      LOONG_MAP_REFUSE("bo map");
   }
   pipe_resource_reference(&transfer->base.resource, pres);
   transfer->base.level = level;
   transfer->base.usage = usage;
   transfer->base.box = *box;
   transfer->base.stride = resource->levels[level].stride;
   transfer->base.layer_stride = loong_layered_target(pres->target)
                                    ? resource->array_stride
                                    : resource->levels[level].size;
   *out_transfer = &transfer->base;
   if (pres->target == PIPE_BUFFER)
      return (uint8_t *)transfer->map + box->x;
   const unsigned block_size = util_format_get_blocksize(pres->format);
   if (LOONG_DBG(LOONG_DBG_DUMP_CB) && (usage & PIPE_MAP_READ) &&
       pres->format == PIPE_FORMAT_B8G8R8A8_UNORM) {
      fprintf(stderr, "loong: READ map res=%p w=%u h=%u box=%ux%u@%u,%u\n",
              (void *)resource, pres->width0, pres->height0,
              box->width, box->height, box->x, box->y);
      const uint8_t *d = (const uint8_t *)transfer->map + resource->offset +
                         resource->levels[level].offset;
      const unsigned ry = box->y ? box->y - 1 : 0;
      const unsigned c0 = box->x >= 60 ? box->x - 10 : 0;
      for (unsigned r = ry; r < ry + 3; r++) {
         fprintf(stderr, "q%03u:", r);
         for (unsigned c = c0; c < MIN2(c0 + 48, pres->width0); c++) {
            const uint8_t *p = d + (uint64_t)r * resource->levels[level].stride +
                               (uint64_t)c * block_size;
            fprintf(stderr, "%02x%02x%02x ", p[0], p[1], p[2]);
         }
         fprintf(stderr, "\n");
      }
   }
   uint64_t layer_offset;
   if (!loong_resource_layer_offset(resource, level, box->z, &layer_offset)) {
      screen->ws->bo_unmap(resource->bo);
      loong_transfer_access_end(loong_context(pctx), transfer);
      pipe_resource_reference(&transfer->base.resource, NULL);
      FREE(transfer);
      *out_transfer = NULL;
      return NULL;
   }
   /* Block-compressed formats carry box->x/box->y in texels while a level
    * stride advances one row of blocks, so both offsets must be converted
    * to block indices.  Multiplying the raw texel y by the stride puts the
    * mapping four rows of blocks too far out - past the end of the level and
    * often past the end of the BO, so a software texstore writes the encoded
    * blocks into a foreign mapping. */
   const unsigned block_width = util_format_get_blockwidth(pres->format);
   const unsigned block_height = util_format_get_blockheight(pres->format);
   uint8_t *map_ptr =
      (uint8_t *)transfer->map + resource->offset + layer_offset +
      (uint64_t)(box->y / block_height) * resource->levels[level].stride +
      (uint64_t)(box->x / block_width) * block_size;
   return map_ptr;
}

/* A transfer names the BO it was taken on; the discard rename refuses to
 * replace a BO while a mapping of it is open, so the pairing stays valid. */
static void *
loong_transfer_map(struct pipe_context *pctx, struct pipe_resource *pres,
                   unsigned level, unsigned usage, const struct pipe_box *box,
                   struct pipe_transfer **out_transfer)
{
   /* Entry-level trace: the inner dump is only reached by paths that get as far
    * as the map machinery, and a readback whose submit faults never does. */
   if (LOONG_DBG(LOONG_DBG_DUMP_XFER) && pres && box)
      fprintf(stderr,
              "loong: xfer enter res=%p target=%u fmt=%s w=%u h=%u lvl=%u "
              "box=%u,%u,%u %ux%ux%u usage=%#x\n",
              (void *)loong_resource(pres), (unsigned)pres->target,
              util_format_short_name(pres->format), pres->width0, pres->height0,
              level, box->x, box->y, box->z, box->width, box->height,
              box->depth, usage);
   void *map = loong_transfer_map_inner(pctx, pres, level, usage, box,
                                        out_transfer);
   if (map && pres)
      loong_resource(pres)->map_count++;
   return map;
}


static void
loong_transfer_flush_region(struct pipe_context *pctx,
                            struct pipe_transfer *transfer,
                            const struct pipe_box *box)
{
   /* PIPE_MAP_FLUSH_EXPLICIT hands the driver the sub-box that became dirty.
    * loong_write_transfer() writes with plain CPU stores into either the
    * resource's own mapping or a staging buffer that transfer_unmap() copies
    * back, so there is no per-box GPU-visible state to publish at this
    * point; the CPU stores are drained for the GPU by the
    * __sync_synchronize() in loong_batch_submit_current().  Kept as an
    * explicit callback so the contract is not silently absent.
    *
    * Every map shape either maps the resource's own storage (linear buffer /
    * linear texture: stores are in the resource as they happen) or stages
    * the whole box and copies it back in transfer_unmap() (tile2, MSAA,
    * tiled).  Both are stronger than the Gallium minimum - only the boxes
    * passed here are guaranteed to be visible, and here *everything* the
    * caller stored is - so the flag is accepted uniformly instead of
    * failing per layout, and no flushed-box list has to be maintained.  The
    * alternative (staging every explicit-flush map) would put the per-draw
    * u_upload_mgr writes through an extra copy; u_upload_mgr maps its
    * buffer with PIPE_MAP_WRITE|UNSYNCHRONIZED|FLUSH_EXPLICIT whenever the
    * screen does not advertise buffer_map_persistent_coherent, which this
    * driver does not. */
   (void)pctx;
   (void)transfer;
   (void)box;
}

static void
loong_flush_resource(struct pipe_context *pctx,
                     struct pipe_resource *resource)
{
   struct loong_context *ctx = loong_context(pctx);
   if (ctx->lost || ctx->acceptance_unknown || loong_context_failed(ctx)) return;
   if (resource && loong_batch_pending_references_bo(ctx, loong_resource(resource)->bo) &&
       loong_batch_has_pending(ctx) &&
       !loong_batch_flush_site(ctx, LOONG_FLUSH_SITE_TRANSFER_MAP))
      loong_context_latch_error(ctx, -EIO, "flush_resource: batch submission");
}

static void
loong_transfer_unmap(struct pipe_context *pctx,
                      struct pipe_transfer *ptransfer)
{
   struct loong_screen *screen = loong_screen(pctx->screen);
   struct loong_transfer *transfer = (struct loong_transfer *)ptransfer;
   if (ptransfer->resource &&
       loong_resource(ptransfer->resource)->map_count)
      loong_resource(ptransfer->resource)->map_count--;
   if (transfer->cpu_staging) {
      struct loong_resource *resource = loong_resource(ptransfer->resource);
      if (ptransfer->usage & PIPE_MAP_WRITE) {
         uint8_t *raw = (uint8_t *)transfer->map + resource->offset;
         void *staging = transfer->cpu_staging;
         unsigned stride = ptransfer->stride;
         unsigned layer_stride = ptransfer->layer_stride;
         if (transfer->carrier) {
            loong_carrier_convert(
               ptransfer->resource->format, transfer->cpu_staging,
               transfer->carrier,
               (size_t)ptransfer->box.width * ptransfer->box.height *
                  ptransfer->box.depth,
               false);
            staging = transfer->carrier;
            stride = ptransfer->box.width *
                     util_format_get_blocksize(loong_storage_format(
                        ptransfer->resource->format));
            layer_stride = stride * ptransfer->box.height;
         }
         /* A copy the detiler cannot serve would leave the client's pixels in
          * the staging buffer and the resource untouched, so the failure is
          * latched: the next flush then reports the context instead of
          * handing out a fence. */
         bool copied;
         if (ptransfer->resource->nr_samples == 4) {
            copied = loong_msaa_transfer_copy(
               resource, ptransfer->level, &ptransfer->box, raw, staging,
               stride, layer_stride,
               transfer->carrier
                  ? util_format_get_blocksize(
                       loong_storage_format(ptransfer->resource->format))
                  : util_format_get_blocksize(ptransfer->resource->format),
               false);
         } else {
            copied = loong_tile2_transfer_copy(
               resource, ptransfer->level, &ptransfer->box, raw,
               staging, stride, layer_stride, false);
         }
         if (!copied)
            loong_context_latch_error(loong_context(pctx), -EIO,
                                      "transfer unmap: tile write-back");
      }
      screen->ws->bo_unmap(resource->bo);
      FREE(transfer->carrier);
      FREE(transfer->cpu_staging);
   } else if (transfer->staging) {
      struct loong_resource *staging = loong_resource(transfer->staging);
      int ret = screen->ws->bo_unmap(staging->bo);
      int end_ret = loong_transfer_access_end(loong_context(pctx), transfer);
      if (!ret) ret = end_ret;
      if (!ret && (ptransfer->usage & PIPE_MAP_WRITE) &&
          pctx->resource_copy_region) {
         const struct pipe_box src_box = {
            .width = ptransfer->box.width,
            .height = ptransfer->box.height,
            .depth = 1,
         };
         pctx->resource_copy_region(
            pctx, ptransfer->resource, ptransfer->level,
            ptransfer->box.x, ptransfer->box.y, ptransfer->box.z,
            transfer->staging, 0, &src_box);
      }
      pipe_resource_reference(&transfer->staging, NULL);
   } else {
      struct loong_resource *resource = loong_resource(ptransfer->resource);
      screen->ws->bo_unmap(resource->bo);
   }
   loong_transfer_access_end(loong_context(pctx), transfer);
   pipe_resource_reference(&ptransfer->resource, NULL);
   FREE(transfer);
}

static void
loong_buffer_subdata(struct pipe_context *pctx, struct pipe_resource *pres,
                     unsigned usage, unsigned offset, unsigned size,
                     const void *data)
{
   if (!size) return;
   struct loong_context *ctx = loong_context(pctx);
   struct loong_resource *resource = loong_resource(pres);
   /* Keep offsets unsigned: pipe_box.x cannot express the upper half of a
    * large buffer. Common already keeps the mmap, so a second resource-owned
    * mapping cache is neither needed nor an access/retirement contract. */
   if (!pres || pres->target != PIPE_BUFFER || !data ||
       offset > pres->width0 || size > pres->width0 - offset ||
       resource->offset > resource->alloc_size ||
       offset > resource->alloc_size - resource->offset ||
       size > resource->alloc_size - resource->offset - offset) {
      loong_context_latch_error(ctx, -EINVAL, "buffer_subdata range");
      return;
   }
   bool unsync = usage & PIPE_MAP_UNSYNCHRONIZED;
   if (!unsync && !loong_batch_sync_bo_for_cpu_access(ctx, resource->bo,
                                                     LOONG_CPU_ACCESS_WRITE))
      return;
   struct loong_cpu_map map;
   if (!loong_cpu_map_begin(ctx, resource, LOONG_CPU_WRITE |
                            (unsync ? LOONG_CPU_UNSYNCHRONIZED : 0), &map))
      return;
   memcpy((uint8_t *)map.ptr + resource->offset + offset, data, size);
   loong_cpu_map_end(ctx, &map);
}

/* Transfer the data behind GL's buffer objects
 * (pipe_context::image_copy_buffer).
 *
 * glTexImage and glTexSubImage with a pixel-buffer-object bound,
 * glGetTexImage and glReadPixels into a PBO are all one operation: a strided
 * copy between a linear buffer and an image box.  The state tracker serves
 * them with a fragment-shader draw (st_pbo_draw: sample a texture buffer,
 * store into the image); this part has a DMA engine, so the copy needs no
 * shader, no render target and no framebuffer state, and cannot interact
 * with whatever the application has bound.
 *
 * The engine describes a copy as two addresses plus a pitch (LG200_XDMA_COPY:
 * width in elements, height in lines, source/destination pitch), i.e. it can
 * only walk linear-to-linear.  A tile-2 image is Morton-swizzled - no row of
 * it is a run of texels - so those copies take the CPU path at the bottom,
 * which is the same staging/detile machinery every other upload uses.  Both
 * paths are correct; the DMA path additionally avoids touching the pixels
 * with the CPU. */

#define LOONG_XDMA_TIMEOUT_NS UINT64_C(5000000000)

static const struct loong_xdma_ib *
loong_xdma_copy_ib(struct loong_context *ctx);

static bool
loong_bpipe_available(struct loong_context *ctx)
{
   struct loong_winsys *ws = loong_screen(ctx->base.screen)->ws;
   return ctx->cs && ws->get_info(ws)->has_bpipe_queue;
}

static bool
loong_bpipe_layout(struct pipe_resource *res, unsigned level, unsigned layer,
                   struct loong_bpipe_surface *surface)
{
   if (!res || res->target == PIPE_BUFFER || level > res->last_level ||
       res->nr_samples > 1 || res->nr_storage_samples > 1 ||
       (res->format != PIPE_FORMAT_B8G8R8A8_UNORM &&
        res->format != PIPE_FORMAT_B8G8R8X8_UNORM &&
        res->format != PIPE_FORMAT_R8G8B8A8_UNORM &&
        res->format != PIPE_FORMAT_R8G8B8X8_UNORM))
      return false;

   struct loong_resource *r = loong_resource(res);
   uint64_t offset;
   unsigned stride = r->levels[level].stride;
   if (!r->bo || !r->gpu_address || r->tiled || r->tiling_mode ||
       stride < 256 || !util_is_power_of_two_nonzero(stride) ||
       !loong_resource_layer_offset(r, level, layer, &offset) ||
       r->offset >= r->alloc_size || offset >= r->alloc_size - r->offset)
      return false;

   offset += r->offset;
   *surface = (struct loong_bpipe_surface) {
      .addr = r->gpu_address + offset, .size = r->alloc_size - offset,
      .width = u_minify(res->width0, level), .height = u_minify(res->height0, level),
      .pitch = stride / 4,
   };
   return true;
}

static bool
loong_bpipe_run(struct loong_context *ctx, struct pipe_resource *dst,
                struct pipe_resource *src, const uint32_t *packet, unsigned dw)
{
   if (!dw || !ctx->cs)
      return false;
   struct loong_winsys *ws = loong_screen(ctx->base.screen)->ws;
   struct loong_bo *bos[] = {loong_resource(dst)->bo, src ? loong_resource(src)->bo : NULL};
   if (src && ws->bo_get_id(bos[0]) == ws->bo_get_id(bos[1]))
      return false;

   return loong_batch_bpipe(ctx, dst, src, packet, dw);
}

bool
loong_bpipe_fill_rect(struct loong_context *ctx, struct pipe_resource *dst,
                      unsigned level, const struct pipe_box *box, const void *pixel)
{
   struct loong_bpipe_fill fill;
   if (!loong_bpipe_available(ctx) || !box || box->depth != 1 || !pixel ||
       !loong_bpipe_layout(dst, level, box->z, &fill.dst))
      return false;
   fill.x = box->x;
   fill.y = box->y;
   fill.width = box->width;
   fill.height = box->height;
   memcpy(&fill.pixel, pixel, sizeof(fill.pixel));
   uint32_t packet[LOON_BPIPE_FILL_DW];
   unsigned dw = loong_bpipe_fill_pack(packet, ARRAY_SIZE(packet), &fill);
   return loong_bpipe_run(ctx, dst, NULL, packet, dw);
}

bool
loong_bpipe_copy_rect(struct loong_context *ctx, struct pipe_resource *dst,
                      unsigned level, unsigned x, unsigned y, unsigned z,
                      struct pipe_resource *src, unsigned src_level,
                      const struct pipe_box *box)
{
   struct loong_bpipe_copy copy;
   if (!loong_bpipe_available(ctx) || !src || !dst || src == dst ||
       src->format != dst->format ||
       !box || box->depth != 1 ||
       !loong_bpipe_layout(src, src_level, box->z, &copy.src) ||
       !loong_bpipe_layout(dst, level, z, &copy.dst))
      return false;
   copy.src_x = box->x;
   copy.src_y = box->y;
   copy.dst_x = x;
   copy.dst_y = y;
   copy.width = box->width;
   copy.height = box->height;
   uint32_t packet[LOON_BPIPE_FILL_DW];
   unsigned dw = loong_bpipe_copy_pack(packet, ARRAY_SIZE(packet), &copy);
   return loong_bpipe_run(ctx, dst, src, packet, dw);
}

/* Where the box origin of a linear image sits, and how its rows and layers
 * advance. */
struct loong_image_span {
   uint64_t address;      /* byte offset from resource->gpu_address */
   uint32_t stride;       /* row pitch, bytes */
   uint32_t layer_stride; /* layer pitch, bytes */
};

static bool
loong_linear_image_span(const struct loong_resource *image, unsigned level,
                        const struct pipe_box *box, struct loong_image_span *span)
{
   if (!image || !span || image->tiled || image->tiling_mode != 0)
      return false;
   /* A format stored on a wider carrier (D16 on Z32_FLOAT, packed 16-bit
    * colour on RGBA8) needs a per-texel conversion, and block-compressed rows
    * are block indices rather than texel runs.  Neither is a byte copy. */
   if (loong_storage_format(image->base.format) != image->base.format ||
       util_format_is_compressed(image->base.format))
      return false;
   const unsigned block = util_format_get_blocksize(image->base.format);
   if (!block || !box->width || !box->height)
      return false;
   const struct loong_resource_level *layout = &image->levels[level];
   uint64_t layer_offset;
   if (!loong_resource_layer_offset(image, level, box->z, &layer_offset))
      return false;
   span->address = image->offset + layer_offset +
                   (uint64_t)box->y * layout->stride + (uint64_t)box->x * block;
   span->stride = layout->stride;
   span->layer_stride = loong_layered_target(image->base.target)
                          ? image->array_stride
                          : layout->size;
   if (!span->stride || !span->layer_stride)
      return false;
   return true;
}

/* Returns false when the copy is not expressible as DMA packets, so the caller
 * runs the CPU path instead. */
static bool
loong_image_copy_buffer_xdma(struct loong_context *ctx,
                             struct loong_resource *image,
                             struct loong_resource *buffer, unsigned level,
                             unsigned buffer_offset, unsigned buffer_stride,
                             unsigned buffer_layer_stride,
                             const struct pipe_box *box, bool to_image)
{
   struct loong_image_span span;
   if (!ctx || !image || !buffer || !image->bo || !buffer->bo ||
       LOONG_DBG_VALUE(xdma_copy, 1) <= 0)
      return false;
   if (!loong_linear_image_span(image, level, box, &span))
      return false;

   const unsigned block = util_format_get_blocksize(image->base.format);
   const uint32_t row_bytes = box->width * block;
   const uint32_t rows = box->height;
   const uint32_t buffer_pitch = buffer_stride ? buffer_stride : row_bytes;
   const uint64_t buffer_layer =
      buffer_layer_stride ? buffer_layer_stride
                          : (uint64_t)buffer_pitch * rows;
   /* The run must fit in the buffer: last layer, last row, last byte.
    * Testing one whole layer stride per layer instead (depth * buffer_layer)
    * refuses a buffer bound exactly as large as the sub-image, which is the
    * common shape for a tight PBO. */
   const uint64_t end = (uint64_t)(box->depth - 1) * buffer_layer +
                        (uint64_t)(rows - 1) * buffer_pitch + row_bytes;
   if (row_bytes > buffer_pitch || row_bytes > span.stride ||
       buffer_offset > buffer->base.width0 ||
       end > buffer->base.width0 - buffer_offset)
      return false;

   /* Every earlier submission that may have written the source has to retire
    * before the engine reads it, and a pending reader of the destination has
    * to retire before the engine overwrites it.  One drain covers both
    * directions, the same way the CPU map paths drain before touching a
    * resource. */
   if (!loong_batch_flush_sync(ctx))
      return false;

   struct loong_screen *screen = loong_screen(ctx->base.screen);
   struct loong_bo *bos[2] = {buffer->bo, image->bo};
   for (unsigned z = 0; z < box->depth; ++z) {
      const uint64_t image_address =
         image->gpu_address + span.address + (uint64_t)z * span.layer_stride;
      const uint64_t buffer_address =
         buffer->gpu_address + buffer_offset + (uint64_t)z * buffer_layer;
      int error = 0;
      if (LOONG_DBG(LOONG_DBG_DUMP_XFER))
         fprintf(stderr,
                 "loong: xdma image copy %s row_bytes=%u rows=%u src_pitch=%u "
                 "dst_pitch=%u src=0x%llx dst=0x%llx\n",
                 to_image ? "buffer->image" : "image->buffer", row_bytes, rows,
                 to_image ? buffer_pitch : span.stride,
                 to_image ? span.stride : buffer_pitch,
                 (unsigned long long)(to_image ? buffer_address : image_address),
                 (unsigned long long)(to_image ? image_address : buffer_address));
      if (!loong_xdma_copy(screen->ws, ctx->cs, loong_xdma_copy_ib(ctx),
                           to_image ? buffer_address : image_address,
                           to_image ? image_address : buffer_address,
                           row_bytes, rows,
                           to_image ? buffer_pitch : span.stride,
                           to_image ? span.stride : buffer_pitch,
                           bos, 2, LOONG_XDMA_TIMEOUT_NS, &error)) {
         if (LOONG_DBG(LOONG_DBG_DEBUG_FORMAT))
            fprintf(stderr,
                    "loong: image-buffer DMA copy refused errno=%d "
                    "row_bytes=%u rows=%u src_pitch=%u dst_pitch=%u\n",
                    error, row_bytes, rows,
                    to_image ? buffer_pitch : span.stride,
                    to_image ? span.stride : buffer_pitch);
         return false;
      }
   }
   return true;
}

/* CPU copy of the same operation, through the map paths: the image side gets
 * its staging/detile treatment and the buffer side its linear mapping. */
static void
loong_image_copy_buffer_cpu(struct pipe_context *pctx, struct pipe_resource *image,
                            struct pipe_resource *buffer, unsigned level,
                            unsigned buffer_offset, unsigned buffer_stride,
                            unsigned buffer_layer_stride, const struct pipe_box *box,
                            bool to_image)
{
   const unsigned block = util_format_get_blocksize(image->format);
   const unsigned row_bytes =
      util_format_get_nblocksx(image->format, box->width) * block;
   const unsigned rows = util_format_get_nblocksy(image->format, box->height);
   const unsigned pitch = buffer_stride ? buffer_stride : row_bytes;
   const uint64_t layer_pitch =
      buffer_layer_stride ? buffer_layer_stride : (uint64_t)pitch * rows;
   if (!row_bytes || !rows || row_bytes > pitch)
      return;
   /* End offset of the run inside the buffer; the mapping is the run itself,
    * so its length is the difference.  Using the end offset as the length
    * maps past the end of the buffer for every copy whose start is not zero,
    * so the map fails and the texels keep their old contents. */
   const uint64_t end = (uint64_t)buffer_offset +
                        (uint64_t)(box->depth - 1) * layer_pitch +
                        (uint64_t)(rows - 1) * pitch + row_bytes;
   if (end <= buffer_offset || end > buffer->width0)
      return;

   struct pipe_box buffer_box = {
      .x = (int)buffer_offset,
      .y = 0,
      .z = 0,
      .width = (int)(end - buffer_offset),
      .height = 1,
      .depth = 1,
   };
   struct pipe_transfer *buffer_xfer = NULL;
   void *buffer_map =
      pctx->buffer_map(pctx, buffer, 0,
                       to_image ? PIPE_MAP_READ : PIPE_MAP_WRITE, &buffer_box,
                       &buffer_xfer);
   if (!buffer_map)
      return;
   struct pipe_transfer *image_xfer = NULL;
   void *image_map = pctx->texture_map(
      pctx, image, level, to_image ? (PIPE_MAP_WRITE | PIPE_MAP_READ)
                                   : PIPE_MAP_READ,
      box, &image_xfer);
   if (!image_map) {
      pctx->buffer_unmap(pctx, buffer_xfer);
      return;
   }

   const unsigned image_pitch = image_xfer->stride;
   const unsigned image_layer = image_xfer->layer_stride;
   for (unsigned z = 0; z < box->depth; ++z) {
      for (unsigned y = 0; y < rows; ++y) {
         const uint64_t image_row =
            (uint64_t)z * image_layer + (uint64_t)y * image_pitch;
         const uint64_t buffer_row =
            (uint64_t)z * layer_pitch + (uint64_t)y * pitch;
         if (to_image)
            memcpy((uint8_t *)image_map + image_row,
                   (const uint8_t *)buffer_map + buffer_row, row_bytes);
         else
            memcpy((uint8_t *)buffer_map + buffer_row,
                   (const uint8_t *)image_map + image_row, row_bytes);
      }
   }
   pctx->texture_unmap(pctx, image_xfer);
   pctx->buffer_unmap(pctx, buffer_xfer);
}

/* Copy a byte range between two buffers with the copy engine: no mapping, no
 * CPU traffic, one packet per 64 KiB-scale chunk.  This is what
 * glCopyBufferSubData becomes, and it is also the cheapest form of the
 * staging copies the driver does for itself.
 *
 * Two shapes stay on the caller's path: an overlapping range inside one buffer
 * (the engine's contract for a self-overlapping copy is not established, while
 * the CPU path copies through a temporary and is) and a range whose offsets or
 * length are not a whole number of elements. */
bool
loong_buffer_copy_xdma(struct loong_context *ctx, struct loong_resource *dst,
                       uint64_t dst_offset, struct loong_resource *src,
                       uint64_t src_offset, uint32_t size)
{
   if (!ctx || !dst || !src || !dst->bo || !src->bo || !size ||
       LOONG_DBG_VALUE(xdma_copy, 1) <= 0)
      return false;
   if (dst == src) {
      const uint64_t a = MIN2(src_offset, dst_offset);
      const uint64_t b = MAX2(src_offset, dst_offset);
      if (b < a + size)
         return false;
   }
   const uint64_t src_address = src->gpu_address + src_offset;
   const uint64_t dst_address = dst->gpu_address + dst_offset;
   if (!loong_xdma_element_size(size, src_address, dst_address, size, size))
      return false;
   /* The source may be the tail of a submission still in flight (a shader
    * wrote it, a previous copy produced it), so retire the batch first - the
    * same drain a CPU map of the same range would do. */
   if (!loong_batch_flush_sync(ctx))
      return false;

   struct loong_screen *screen = loong_screen(ctx->base.screen);
   struct loong_bo *bos[2] = {src->bo, dst->bo};
   int error = 0;
   if (!loong_xdma_copy(screen->ws, ctx->cs, loong_xdma_copy_ib(ctx),
                        src_address, dst_address, size, 1, size, size, bos, 2,
                        LOONG_XDMA_TIMEOUT_NS, &error))
      return false;
   return true;
}

void
loong_image_copy_buffer(struct pipe_context *pctx, struct pipe_resource *pdst,
                        struct pipe_resource *psrc, unsigned buffer_offset,
                        unsigned buffer_stride, unsigned buffer_layer_stride,
                        unsigned level, const struct pipe_box *box)
{
   if (!pctx || !pdst || !psrc || !box)
      return;
   /* Exactly one side is the buffer; the other names the image. */
   struct pipe_resource *image = pdst->target != PIPE_BUFFER ? pdst : psrc;
   struct pipe_resource *buffer = image == pdst ? psrc : pdst;
   if (image->target == PIPE_BUFFER || buffer->target != PIPE_BUFFER)
      return;
   const bool to_image = image == pdst;

   if (loong_image_copy_buffer_xdma(loong_context(pctx), loong_resource(image),
                                    loong_resource(buffer), level, buffer_offset,
                                    buffer_stride, buffer_layer_stride, box,
                                    to_image))
      return;
   loong_image_copy_buffer_cpu(pctx, image, buffer, level, buffer_offset,
                               buffer_stride, buffer_layer_stride, box,
                               to_image);
}

/* Register the transfer callbacks (called from loong_resource_context_init so
 * the ownership stays visible in one place per file). */
void
loong_transfer_context_init(struct pipe_context *pctx)
{
   pctx->buffer_map = loong_transfer_map;
   pctx->texture_map = loong_transfer_map;
   pctx->buffer_unmap = loong_transfer_unmap;
   pctx->texture_unmap = loong_transfer_unmap;
   pctx->transfer_flush_region = loong_transfer_flush_region;
   pctx->buffer_subdata = loong_buffer_subdata;
   pctx->flush_resource = loong_flush_resource;
   pctx->image_copy_buffer = loong_image_copy_buffer;
}

/* Release the copy engine's indirect buffer (context teardown).  It is a BO
 * plus a VA mapping, so it has to go before the context's own drain runs. */
void
loong_transfer_context_fini(struct pipe_context *pctx)
{
   struct loong_context *ctx = loong_context(pctx);
   if (!ctx->xdma_ib_valid)
      return;
   struct loong_screen *screen = loong_screen(pctx->screen);
   loong_xdma_ib_destroy(screen->ws, &ctx->xdma_ib);
   ctx->xdma_ib_valid = false;
}

/* The (cached) indirect buffer a copy-engine submission runs from, or NULL
 * when the context has none.  Built on first use: a context that never copies
 * pays nothing. */
static const struct loong_xdma_ib *
loong_xdma_copy_ib(struct loong_context *ctx)
{
   if (!ctx->xdma_ib_valid && !ctx->xdma_ib_tried) {
      struct loong_screen *screen = loong_screen(ctx->base.screen);
      ctx->xdma_ib_tried = true;
      ctx->xdma_ib_valid = loong_xdma_ib_create(screen->ws, 4096, &ctx->xdma_ib);
      if (!ctx->xdma_ib_valid)
         fprintf(stderr, "loong: copy-engine indirect buffer unavailable; "
                         "buffer and image copies stay on the CPU path\n");
   }
   return ctx->xdma_ib_valid ? &ctx->xdma_ib : NULL;
}
