/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Clear: the pipe->clear and pipe->clear_texture callbacks, the CPU per-pixel
 * fill that serves as the fallback for the shapes the GPU meta draw cannot
 * take, and the packed-value resource clear those two share.
 *
 * Everything here is independent of the CSO state file: the only inputs are
 * the bound framebuffer, the resource and the clear value, which is what lets
 * the unit tests drive loong_clear_cpu() directly. */

#include "loong_clear.h"

#include "loong_batch.h"
#include "loong_bpipe.h"
#include "loong_blit.h"
#include "loong_context.h"
#include "loong_debug.h"
#include "loong_resource.h"
#include "loong_screen.h"
#include "loong_transfer.h"
#include "util/format/u_format.h"
#include "util/u_framebuffer.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/u_pack_color.h"

#include <string.h>

/* Copy from cached memory. Reading a previous span of the mapped surface
 * back to replicate it can cost more than the entire write. */
static void
loong_fill_rows(uint8_t *dst, size_t stride, size_t bytes, unsigned rows,
                const void *pixel, unsigned size)
{
   uint8_t pattern[1024];
   size_t span = MIN2(bytes, sizeof(pattern));
   if (!span || !size || size > sizeof(pattern))
      return;
   span = MAX2(size, span - span % size);
   memcpy(pattern, pixel, size);
   for (size_t n = size; n < span; n *= 2)
      memcpy(pattern + n, pattern, MIN2(n, span - n));
   for (unsigned y = 0; y < rows; ++y) {
      uint8_t *row = dst + y * stride;
      for (size_t x = 0; x < bytes; x += span)
         memcpy(row + x, pattern, MIN2(span, bytes - x));
   }
}

static bool
loong_clear_resource_masked(struct loong_context *ctx,
                            struct pipe_resource *pres, unsigned level,
                            unsigned layer, const void *packed,
                            unsigned packed_size, uint64_t mask,
                            const struct pipe_scissor_state *scissor)
{
   /* A 4-byte packed clear covers its unit with the low mask word; the
    * 8-byte Z32_FLOAT_S8X24_UINT block carries depth in word 0 and
    * X24S8 in word 1, so the mask spans both words. */
   const uint32_t word_mask[2] = { (uint32_t)mask,
                                   (uint32_t)(mask >> 32) };
   const unsigned packed_words = packed_size / sizeof(uint32_t);
   if (!pres || !packed || (pres->target != PIPE_TEXTURE_1D &&
                 pres->target != PIPE_TEXTURE_2D &&
                 pres->target != PIPE_TEXTURE_3D &&
                 pres->target != PIPE_TEXTURE_RECT &&
                 pres->target != PIPE_TEXTURE_CUBE &&
                 pres->target != PIPE_TEXTURE_1D_ARRAY &&
                 pres->target != PIPE_TEXTURE_2D_ARRAY))
      return false;

   struct loong_resource *resource = loong_resource(pres);
   if (level > pres->last_level)
      return false;
   const unsigned layers = pres->target == PIPE_TEXTURE_3D
                              ? u_minify(pres->depth0, level)
                              : (pres->target == PIPE_TEXTURE_1D_ARRAY ||
                                 pres->target == PIPE_TEXTURE_2D_ARRAY ||
                                 pres->target == PIPE_TEXTURE_CUBE)
                                   ? pres->array_size : 1;
   if (layer >= layers)
      return false;

   struct loong_cpu_map access;
   if (!loong_cpu_map_begin(ctx, resource, LOONG_CPU_READ | LOONG_CPU_WRITE,
                            &access))
      return false;
   void *map = access.ptr;
   /* Repeating a whole pixel is independent of the tile order. A low-word
    * depth mask does not cover the stencil word of a Z32F_S8 pixel. */
   const bool full = mask == UINT64_MAX ||
                     (mask == UINT32_MAX && packed_size != 2 * sizeof(uint32_t));
   if (!scissor && full && !resource->power_of_two_pad) {
      uint64_t layer_offset;
      if (loong_resource_layer_offset(resource, level, layer,
                                      &layer_offset)) {
         uint8_t *base = (uint8_t *)map + resource->offset + layer_offset;
         /* levels[level].size is this (level, layer) slice's byte span in
          * every layout (single-level linear sets it to layout_size). */
         const uint64_t level_size = resource->levels[level].size;
         if (LOONG_DBG(LOONG_DBG_DUMP_CLEAR))
            fprintf(stderr,
                    "loong: clear-fast fmt=%s lvl=%u size=%llu off=%llu "
                    "packed=%08x\n",
                    util_format_name(pres->format), level,
                    (unsigned long long)level_size,
                    (unsigned long long)layer_offset,
                    packed_size ? *(const uint32_t *)packed : 0);
         if (packed_size && level_size >= packed_size) {
            loong_fill_rows(base, 0, level_size, 1, packed, packed_size);
            return loong_cpu_map_end(ctx, &access);
         }
      }
   }
   if ((pres->bind & PIPE_BIND_DEPTH_STENCIL) && !resource->tiled) {
      uint32_t value[2];
      uint64_t layer_offset;
      if ((packed_size != 2 * sizeof(uint32_t) &&
           packed_size != sizeof(uint32_t)) ||
          packed_size % sizeof(uint32_t) ||
          !loong_resource_layer_offset(resource, level, layer,
                                       &layer_offset) ||
          resource->levels[level].size >
             resource->layout_size - layer_offset) {
         loong_cpu_map_end(ctx, &access);
         return false;
      }
      memcpy(value, packed, packed_size);
      uint8_t *base = (uint8_t *)map + resource->offset + layer_offset;
      if (!scissor) {
         /* Clear only the bound mip and layer, including its padded rows. */
         uint32_t *words = (uint32_t *)base;
         const uint64_t count =
            resource->levels[level].size / sizeof(*words);
         if (full) {
            loong_fill_rows(base, 0, count * 4, 1, value, packed_size);
            return loong_cpu_map_end(ctx, &access);
         }
         for (uint64_t i = 0; i + packed_words <= count;
              i += packed_words) {
            for (unsigned w = 0; w < packed_words; ++w) {
               if (word_mask[w])
                  words[i + w] = (words[i + w] & ~word_mask[w]) |
                                 (value[w] & word_mask[w]);
            }
         }
      } else {
         /* The scissored clear writes the tile-2 addresses the GPU
          * depth/stencil unit reads. */
         const unsigned width = u_minify(pres->width0, level);
         const unsigned height = u_minify(pres->height0, level);
         /* The scissor arrives already in surface-row space: the state
          * tracker flips it for Y_0_TOP framebuffers (st_cb_clear.c), which
          * is exactly the orientation this surface is stored in.  Flipping it
          * a second time here writes every scissored clear to the mirrored
          * rows, so a later clear of one region erases the earlier ones. */
         const unsigned minx = scissor->minx;
         const unsigned maxx = scissor->maxx;
         const unsigned miny = scissor->miny;
         const unsigned maxy = scissor->maxy;
         /* The scissor is exclusive at max. */
         if (maxx > width || maxy > height) {
            loong_cpu_map_end(ctx, &access);
            return false;
         }
         /* The GPU depth/stencil unit addresses the surface with the
          * tile-2 layout (the readback path detiles the same way), so the
          * CPU clear must write the tiled addresses, not linear rows. */
         for (unsigned y = miny; y < maxy; ++y) {
            for (unsigned x = minx; x < maxx; ++x) {
               uint64_t offset;
               if (!loong_resource_tile2_offset(resource, level, x, y,
                                                &offset)) {
                  loong_cpu_map_end(ctx, &access);
                  return false;
               }
               uint32_t *pixel =
                  (uint32_t *)(base + offset);
               for (unsigned w = 0; w < packed_words; ++w) {
                  if (word_mask[w])
                     pixel[w] = (pixel[w] & ~word_mask[w]) |
                                (value[w] & word_mask[w]);
               }
            }
         }
      }
   } else if (pres->nr_samples == 4) {
      uint64_t layer_offset;
      /* Compare and step with the *storage* carrier width, exactly like the
       * depth/stencil and single-sample branches below.  A D16 depth
       * attachment rides the 4-byte Z32_FLOAT carrier, so the exposed 2-byte
       * block would make packed_size(4) != block_size(2) reject the whole
       * clear.  The MSAA layout sizes its sample rows from the same storage
       * block, so the flat per-sample stepping below needs that width too.  A
       * 16-bit packed colour (B5G5R5A1) has the same exposed-vs-storage
       * mismatch. */
      const unsigned block_size = util_format_get_blocksize(
         loong_storage_format(pres->format));
      const uint64_t full_mask =
         packed_size == 2 * sizeof(uint32_t) ? UINT64_MAX : UINT32_MAX;
      if (level || !block_size || packed_size != block_size ||
          !loong_resource_layer_offset(resource, level, layer,
                                       &layer_offset)) {
         loong_cpu_map_end(ctx, &access);
         return false;
      }
      /* A 4x surface is a flat sequence of block_size-byte sample blocks,
       * so writing every block clears every sample regardless of the
       * interleave.  A *partial* mask must stay partial: a depth-only
       * clear of a combined Z24S8 multisample attachment carries
       * mask = 0xffffff00 and a stencil-only one mask = 0xff.  Rejecting a
       * partial mask would drop those clears entirely. */
      uint8_t *bytes = (uint8_t *)map + resource->offset + layer_offset;
      const uint64_t size = resource->levels[level].size;
      if (scissor) {
         /* A scissored 4x clear has to address the sample interleave, so it
          * writes one block per (texel, sample) through the hardware map the
          * transfer path uses (loong_msaa_depth_offset: Morton 4x4 tiles with
          * one block per texel and four samples per texel - the same layout
          * loong_msaa_layout sizes).  The map is block-size-generic, so the
          * 1- and 2-byte colour carriers (GL_R8 and friends) are described
          * too.  A partial mask stays confined to a whole 4-byte word;
          * sub-word carriers carry the full mask. */
         const unsigned width = resource->levels[level].width;
         const unsigned height = resource->levels[level].height;
         /* Scissor rows are already in surface space (see the note in the
          * non-multisample branch above). */
         const unsigned sy = scissor->miny;
         const unsigned sx = scissor->minx;
         const unsigned sw = scissor->maxx - scissor->minx;
         const unsigned sh = scissor->maxy - scissor->miny;
         if (!block_size || !sw || !sh ||
             sx + sw > width || sy + sh > height) {
            loong_cpu_map_end(ctx, &access);
            return false;
         }
         for (unsigned y = sy; y < sy + sh; ++y) {
            for (unsigned x = sx; x < sx + sw; ++x) {
               for (unsigned s = 0; s < 4; ++s) {
                  uint64_t offset;
                  uint8_t *pixel;
                  if (!loong_resource_msaa_sample_offset(resource, level, x,
                                                         y, s, &offset) ||
                      offset + block_size > size) {
                     loong_cpu_map_end(ctx, &access);
                     return false;
                  }
                  pixel = bytes + offset;
                  if (mask == full_mask ||
                      block_size < sizeof(uint32_t)) {
                     /* Sub-word colour carriers only arrive with a full
                      * mask: the colour clear path requires PIPE_MASK_RGBA
                      * (loong_clear_cpu), and every partial mask belongs to
                      * a 4-byte depth/stencil carrier.  Copy the whole
                      * carrier; the word-wise path below would read and
                      * write four bytes and spill into the neighbouring
                      * sample. */
                     memcpy(pixel, packed, block_size);
                  } else if (block_size == 2 * sizeof(uint32_t)) {
                     /* The 8-byte Z32_FLOAT_S8X24 carrier keeps depth in
                      * word 0 and X24S8 in word 1, so a depth-only (or
                      * stencil-only) clear has to merge both words: the
                      * single-word path below would leave the other
                      * aspect's word untouched and, for a stencil-only
                      * clear on a 4x D32FS8 attachment, write nothing at
                      * all (word_mask[0] == 0). */
                     uint32_t value[2], word[2];
                     memcpy(value, packed, sizeof(value));
                     memcpy(word, pixel, sizeof(word));
                     for (unsigned w = 0; w < 2; ++w) {
                        if (word_mask[w])
                           word[w] = (word[w] & ~word_mask[w]) |
                                     (value[w] & word_mask[w]);
                     }
                     memcpy(pixel, word, sizeof(word));
                  } else {
                     uint32_t value, word;
                     memcpy(&value, packed, sizeof(value));
                     memcpy(&word, pixel, sizeof(word));
                     word = (word & ~word_mask[0]) | (value & word_mask[0]);
                     memcpy(pixel, &word, sizeof(word));
                  }
               }
            }
         }
         return loong_cpu_map_end(ctx, &access);
      }
      for (uint64_t offset = 0; offset < size; offset += block_size) {
         if (mask == full_mask) {
            memcpy(bytes + offset, packed, block_size);
         } else if (block_size == sizeof(uint32_t)) {
            uint32_t value, word;
            memcpy(&value, packed, sizeof(value));
            memcpy(&word, bytes + offset, sizeof(word));
            word = (word & ~word_mask[0]) | (value & word_mask[0]);
            memcpy(bytes + offset, &word, sizeof(word));
         } else if (block_size == 2 * sizeof(uint32_t)) {
            uint32_t value[2], word[2];
            memcpy(value, packed, sizeof(value));
            memcpy(word, bytes + offset, sizeof(word));
            for (unsigned w = 0; w < 2; ++w) {
               if (word_mask[w])
                  word[w] = (word[w] & ~word_mask[w]) |
                            (value[w] & word_mask[w]);
            }
            memcpy(bytes + offset, word, sizeof(word));
         } else {
            loong_cpu_map_end(ctx, &access);
            return false;
         }
      }
   } else {
      /* D16 clears pack a 4-byte carrier value; compare against the
       * storage width, not the exposed 16-bit format. */
      const unsigned block_size =
         util_format_get_blocksize(loong_storage_format(pres->format));
      const unsigned width = u_minify(pres->width0, level);
      const unsigned height = u_minify(pres->height0, level);
      if (!block_size || packed_size != block_size) {
         loong_cpu_map_end(ctx, &access);
         return false;
      }
      uint64_t layer_offset;
      if (!loong_resource_layer_offset(resource, level, layer,
                                       &layer_offset)) {
         loong_cpu_map_end(ctx, &access);
         return false;
      }
      uint8_t *base = (uint8_t *)map + resource->offset + layer_offset;
      /* Scissor rows are already in surface space (see the note in the
       * depth/stencil branch above). */
      const unsigned sy = scissor ? scissor->miny : 0;
      const unsigned sx = scissor ? scissor->minx : 0;
      const unsigned sh = scissor ? scissor->maxy - scissor->miny : height;
      const unsigned sw = scissor ? scissor->maxx - scissor->minx : width;
      if (sx + sw > width || sy + sh > height) {
         loong_cpu_map_end(ctx, &access);
         return false;
      }
      /* Leave row padding and pixels outside the scissor untouched. */
      const unsigned stride = resource->levels[level].stride;
      if (!resource->tiled && full && sw && sh) {
         loong_fill_rows(base + (uint64_t)sy * stride + (uint64_t)sx * block_size,
                         stride, (size_t)sw * block_size, sh, packed, block_size);
         return loong_cpu_map_end(ctx, &access);
      }
      for (unsigned y = sy; y < sy + sh; ++y) {
         for (unsigned x = sx; x < sx + sw; ++x) {
            uint64_t offset = (uint64_t)y * resource->levels[level].stride +
                              (uint64_t)x * block_size;
            if (LOONG_DBG(LOONG_DBG_DUMP_CLEAR) && x == sx && y == sy)
               fprintf(stderr,
                       "loong: clear-texel (%u,%u) tiled=%d stride=%u "
                       "off=%llu block=%u\n",
                       x, y, (int)resource->tiled,
                       resource->levels[level].stride,
                       (unsigned long long)offset, block_size);
            if (resource->tiled &&
                !loong_resource_tile2_offset(resource, level, x, y, &offset)) {
               loong_cpu_map_end(ctx, &access);
               return false;
            }
            if (full) {
               memcpy(base + offset, packed, block_size);
            } else if (block_size == sizeof(uint32_t)) {
               uint32_t value;
               uint32_t word;
               memcpy(&value, packed, sizeof(value));
               memcpy(&word, base + offset, sizeof(word));
               word = (word & ~word_mask[0]) | (value & word_mask[0]);
               memcpy(base + offset, &word, sizeof(word));
            } else if (block_size == 2 * sizeof(uint32_t)) {
               uint32_t value[2];
               uint32_t word[2];
               memcpy(value, packed, sizeof(value));
               memcpy(word, base + offset, sizeof(word));
               for (unsigned w = 0; w < 2; ++w) {
                  if (word_mask[w])
                     word[w] = (word[w] & ~word_mask[w]) |
                               (value[w] & word_mask[w]);
               }
               memcpy(base + offset, word, sizeof(word));
            } else {
               loong_cpu_map_end(ctx, &access);
               return false;
            }
         }
      }
   }
   return loong_cpu_map_end(ctx, &access);
}

/* Each row of tile-2 blocks is four scanlines of contiguous dwords. Only
 * whole tiles can use a plain fill, except for padding at the level edge. */
static bool
loong_fill_depth_tiles(struct loong_context *ctx, struct pipe_resource *res,
                       unsigned level, const struct pipe_box *box, uint32_t pixel)
{
   struct loong_resource *r = loong_resource(res);
   if (!ctx->cs || !r->bo || !r->gpu_address ||
       !(res->bind & PIPE_BIND_DEPTH_STENCIL) ||
       (res->target != PIPE_TEXTURE_2D && res->target != PIPE_TEXTURE_2D_ARRAY) ||
       res->nr_samples > 1 || res->nr_storage_samples > 1 ||
       (res->format != PIPE_FORMAT_Z32_FLOAT &&
        res->format != PIPE_FORMAT_S8_UINT_Z24_UNORM &&
        res->format != PIPE_FORMAT_X8Z24_UNORM) ||
       level > res->last_level || box->x < 0 || box->y < 0 || box->z < 0 ||
       box->width <= 0 || box->height <= 0 || box->depth <= 0)
      return false;

   struct loong_winsys *ws = loong_screen(ctx->base.screen)->ws;
   if (!ws->get_info(ws)->has_bpipe_queue)
      return false;
   const unsigned w = u_minify(res->width0, level);
   const unsigned h = u_minify(res->height0, level);
   const unsigned right = (unsigned)box->x + box->width;
   const unsigned bottom = (unsigned)box->y + box->height;
   const struct loong_resource_level *layout = &r->levels[level];
   if (right > w || bottom > h || ((box->x | box->y) & 3) ||
       ((right & 3) && right != w) || ((bottom & 3) && bottom != h) ||
       layout->stride < 64 || layout->stride > UINT16_MAX ||
       !util_is_power_of_two_nonzero(layout->stride))
      return false;

   struct loong_bpipe_fill fill = {
      .dst = {.pitch = layout->stride, .width = align(w, 4) * 4,
              .height = DIV_ROUND_UP(h, 4), .size = layout->size},
      .x = box->x * 4, .y = box->y / 4,
      .width = align(box->width, 4) * 4,
      .height = DIV_ROUND_UP(box->height, 4), .pixel = pixel,
   };
   for (unsigned i = 0; i < (unsigned)box->depth; i++) {
      uint64_t offset;
      if (!loong_resource_layer_offset(r, level, box->z + i, &offset) ||
          r->offset > r->alloc_size || offset > r->alloc_size - r->offset ||
          layout->size > r->alloc_size - r->offset - offset)
         return false;
      fill.dst.addr = r->gpu_address + r->offset + offset;
      uint32_t packet[LOON_BPIPE_FILL_DW];
      unsigned dw = loong_bpipe_fill_pack(packet, ARRAY_SIZE(packet), &fill);
      if (!dw || !loong_batch_bpipe(ctx, res, NULL, packet, dw))
         return false;
   }
   return true;
}

static void
loong_clear_texture(struct pipe_context *pctx, struct pipe_resource *resource,
                    unsigned level, const struct pipe_box *box,
                    const void *data)
{
   if (!resource || !box || !data || level > resource->last_level ||
       box->z < 0 || box->depth <= 0)
      return;
   const unsigned clear_layers =
      resource->target == PIPE_TEXTURE_3D
         ? u_minify(resource->depth0, level) : resource->array_size;
   if ((uint64_t)box->z + box->depth > clear_layers)
      return;
   const unsigned width = u_minify(resource->width0, level);
   const unsigned height = u_minify(resource->height0, level);
   if (box->x > width || box->y > height || box->width > width - box->x ||
       box->height > height - box->y)
      return;

   struct loong_context *ctx = loong_context(pctx);
   if (loong_bpipe_fill_rect(ctx, resource, level, box, data))
      return;
   if ((resource->bind & PIPE_BIND_DEPTH_STENCIL) &&
       util_format_get_blocksize(resource->format) == 4) {
      uint32_t pixel;
      memcpy(&pixel, data, sizeof(pixel));
      if (loong_fill_depth_tiles(ctx, resource, level, box, pixel))
         return;
   }
   /* The clear below writes the storage from the CPU, so the GPU must not be
    * reading or writing the same bytes while it does.  Without this a clear
    * silently loses to work that has been accumulated but not submitted yet:
    * a deferred GPU clear of the whole surface is followed by a CPU write of a
    * sub-region, and the GPU clear overwrites the sub-region again when the
    * batch submits.  Refuse the clear when the drain cannot be made safe
    * rather than tear data. */
   if (!loong_batch_sync_bo_for_cpu_access(ctx, loong_resource(resource)->bo,
                                           LOONG_CPU_ACCESS_WRITE))
      return;
   if (LOONG_DBG(LOONG_DBG_DUMP_CLEAR))
      fprintf(stderr,
              "loong: clear_texture fmt=%s lvl=%u box=%ux%u@(%d,%d) depth=%d "
              "z=%d partial=%d bo=%p gpu=%llx stride=%u\n",
              util_format_name(resource->format), level, box->width, box->height,
              box->x, box->y, box->depth, box->z,
              (int)(box->x || box->y || box->width != width ||
                    box->height != height),
              (void *)loong_resource(resource)->bo,
              (unsigned long long)loong_resource(resource)->gpu_address,
              loong_resource(resource)->levels[level].stride);
   /* D16 rides the 4-byte Z32_FLOAT carrier while the pipe resource keeps
    * the exposed Z16 format, so pipe->clear_texture hands over a 2-byte
    * UNORM16 clear value (the interface is "data in the resource's format").
    * Widen it to the carrier's IEEE float bits, exactly like the attachment
    * clear path packs its depth: the exposed 2-byte size makes
    * loong_clear_resource_masked reject the clear (packed_size != storage
    * block size). */
   uint32_t d16_carrier;
   const void *packed = data;
   if (resource->format == PIPE_FORMAT_Z16_UNORM) {
      uint16_t z16;
      float zf;
      memcpy(&z16, data, sizeof(z16));
      zf = (float)z16 / 65535.0f;
      memcpy(&d16_carrier, &zf, sizeof(d16_carrier));
      packed = &d16_carrier;
   }
   const unsigned block_size =
      util_format_get_blocksize(loong_storage_format(resource->format));
   if (!block_size)
      return;

   /* Partial clears (glClearTexSubImage) ride the same scissor path the
    * attachment clears use; sRGB data is copied byte-exact, never
    * converted. */
   const bool partial =
      box->x || box->y || box->width != width || box->height != height;
   const struct pipe_scissor_state scissor = {
      .minx = box->x,
      .miny = box->y,
      .maxx = box->x + box->width,
      .maxy = box->y + box->height,
   };
   for (unsigned layer = box->z; layer < (unsigned)(box->z + box->depth);
        ++layer) {
      if (!loong_clear_resource_masked(ctx, resource, level, layer, packed,
                                       block_size,
                                       block_size == 2 * sizeof(uint32_t)
                                          ? UINT64_MAX
                                          : UINT32_MAX,
                                       partial ? &scissor : NULL))
         return;
   }
}

/**
 * The CPU fallback for the clears loong_clear() cannot hand to the GPU
 * blitter: a pure-integer colour attachment, a partial colour mask, and a
 * layered depth attachment.  A scissored clear is normally served by the
 * blitter meta draw.  It is part of the clear contract rather than a
 * diagnostic, so it is compiled in every build and exported so the unit tests
 * can drive it directly.  The pending-batch flush and wait keep a still-queued
 * GPU clear (the blitter meta clear) from landing after the CPU write and
 * erasing it.
 */
void
loong_clear_cpu(struct loong_context *ctx, unsigned buffers,
                uint32_t color_clear_mask, uint8_t stencil_clear_mask,
                const struct pipe_scissor_state *scissor,
                const union pipe_color_union *color, double depth,
                unsigned stencil)
{
   /* The CPU write path must not race a still-queued GPU clear (the
    * dispatcher's blitter full-surface clear) nor an in-flight draw that
    * writes the same attachment, or the queued write lands after the CPU
    * scissored clear and erases it.  Drain only the attachments this clear
    * touches, not the whole context; if any of those cannot be drained the
    * storage is still GPU-owned, so skip the clear instead of writing it. */
   for (unsigned i = 0; i < ctx->framebuffer.nr_cbufs; ++i) {
      const struct pipe_surface *surface = &ctx->framebuffer.cbufs[i];
      if (!(buffers & (PIPE_CLEAR_COLOR0 << i)) || !surface->texture)
         continue;
      if (!loong_batch_sync_bo_for_cpu_access(
             ctx, loong_resource(surface->texture)->bo,
             LOONG_CPU_ACCESS_WRITE))
         return;
   }
   if ((buffers & (PIPE_CLEAR_DEPTH | PIPE_CLEAR_STENCIL)) &&
       ctx->framebuffer.zsbuf.texture &&
       !loong_batch_sync_bo_for_cpu_access(
          ctx, loong_resource(ctx->framebuffer.zsbuf.texture)->bo,
          LOONG_CPU_ACCESS_WRITE))
      return;
   if (color &&
       (color_clear_mask & PIPE_MASK_RGBA) == PIPE_MASK_RGBA) {
      for (unsigned i = 0; i < ctx->framebuffer.nr_cbufs; ++i) {
         const struct pipe_surface *surface = &ctx->framebuffer.cbufs[i];
         if (!(buffers & (PIPE_CLEAR_COLOR0 << i)) || !surface->texture)
            continue;
         /* Pack the *storage* format, not the exposed one.  A 16-bit
          * packed colour (B5G5R5A1/GL_RGB5_A1) has no native image tuple and
          * rides the 4-byte RGBA8 carrier, so the exposed 2-byte pattern would
          * hand loong_clear_resource_masked a packed_size(2) != block_size(4)
          * and it would refuse the whole clear. */
         const enum pipe_format storage = loong_storage_format(surface->format);
         union util_color packed;
         util_pack_color_union(storage, &packed, color);
         /* A layered attachment clears every layer (GL 3.2 clear-color). */
         const unsigned first = surface->first_layer;
         const unsigned last =
            MAX2(surface->first_layer, surface->last_layer);
         const unsigned layers =
            surface->texture->target == PIPE_TEXTURE_3D
               ? u_minify(surface->texture->depth0, surface->level)
               : surface->texture->array_size;
         if (last >= layers)
            continue;
         for (unsigned layer = first; layer <= last; ++layer) {
            const unsigned block = util_format_get_blocksize(storage);
            loong_clear_resource_masked(
               ctx, surface->texture, surface->level, layer, &packed,
               block,
               block == 2 * sizeof(uint32_t) ? UINT64_MAX : UINT32_MAX,
               scissor);
         }
      }
   }
   if ((buffers & PIPE_CLEAR_DEPTHSTENCIL) &&
       ctx->framebuffer.zsbuf.texture) {
      const enum pipe_format format = ctx->framebuffer.zsbuf.format;
      /* Z32_FLOAT_S8X24_UINT carries an 8-byte block: word 0 holds the
       * float depth, word 1 the X24S8 stencil byte. */
      const bool z32f_s8 = format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
      uint64_t packed = 0;
      uint64_t mask = 0;
      if (buffers & PIPE_CLEAR_DEPTH) {
         /* D16 is carried on 4-byte Z32_FLOAT storage: pack the carrier
          * width, not the exposed 16-bit pattern.  The float carriers
          * (Z32_FLOAT, Z32_FLOAT_S8X24_UINT, and the D16 carrier) store
          * the IEEE bits of the float depth; util_pack_z only knows the
          * unorm integer depths and asserts on anything else. */
         if (format == PIPE_FORMAT_Z16_UNORM ||
             format == PIPE_FORMAT_Z32_FLOAT || z32f_s8) {
            packed |= fui((float)depth);
         } else {
            packed |= util_pack_z(format, depth);
         }
         /* Mask only the depth bits: the Z32F_S8 stencil byte and the
          * S8Z24 stencil byte must survive a depth-only clear. */
         mask |= format == PIPE_FORMAT_S8_UINT_Z24_UNORM
                    ? UINT64_C(0xffffff00)
                    : z32f_s8 ? UINT64_C(0xffffffff) : UINT64_MAX;
      }
      if (buffers & PIPE_CLEAR_STENCIL) {
         if (z32f_s8) {
            packed |= (uint64_t)(stencil & stencil_clear_mask) << 32;
            mask |= (uint64_t)stencil_clear_mask << 32;
         } else if (format == PIPE_FORMAT_S8_UINT_Z24_UNORM) {
            packed |= stencil & stencil_clear_mask;
            mask |= stencil_clear_mask;
         }
      }
      if (mask) {
         const struct pipe_surface *surface = &ctx->framebuffer.zsbuf;
         const unsigned first = surface->first_layer;
         const unsigned last = surface->last_layer;
         const unsigned z_layers =
            surface->texture->target == PIPE_TEXTURE_3D
               ? u_minify(surface->texture->depth0, surface->level)
               : (surface->texture->target == PIPE_TEXTURE_1D_ARRAY ||
                  surface->texture->target == PIPE_TEXTURE_2D_ARRAY ||
                  surface->texture->target == PIPE_TEXTURE_CUBE)
                    ? surface->texture->array_size : 1;
         if (last >= z_layers)
            return;
         for (unsigned layer = first; layer <= last; ++layer)
            loong_clear_resource_masked(
               ctx, surface->texture, surface->level, layer, &packed,
               z32f_s8 ? 2 * sizeof(uint32_t) : sizeof(uint32_t), mask,
               scissor);
      }
   }
}

/* Single-sample tile-2 stores both RGBA8 and D24S8 in 4x4 Morton blocks.
 * A full overwrite needs neither depth comparison nor stencil merging.
 * Keep the private view local so the application cannot bind arbitrary
 * depth resources as color targets. */
static bool
loong_clear_packed_zs(struct loong_context *ctx, double depth, uint8_t stencil,
                      const struct pipe_scissor_state *scissor)
{
   const struct pipe_surface *zs = &ctx->framebuffer.zsbuf;
   struct pipe_resource *tex = zs->texture;
   if (!tex || tex->target != PIPE_TEXTURE_2D || tex->last_level ||
       zs->format != PIPE_FORMAT_S8_UINT_Z24_UNORM || tex->format != zs->format ||
       tex->nr_samples > 1 || tex->nr_storage_samples > 1 ||
       loong_resource(tex)->tiling_mode != 2 || !ctx->blitter ||
       (scissor && !LOONG_DBG_VALUE(scissor_gpu_clear, 1)))
      return false;

   const uint32_t word = util_pack_z_stencil(zs->format, depth, stencil);
   union pipe_color_union color;
   for (unsigned i = 0; i < 4; i++)
      color.f[i] = ubyte_to_float((word >> (8 * i)) & 0xff);

   /* The saved framebuffer holds the attachment references across the draw. */
   struct pipe_framebuffer_state saved = ctx->framebuffer;
   ctx->framebuffer = (struct pipe_framebuffer_state) {
      .width = saved.width, .height = saved.height, .nr_cbufs = 1,
      .cbufs[0] = { .texture = tex, .format = PIPE_FORMAT_R8G8B8A8_UNORM },
   };
   loong_state_generation_bump(ctx);
   bool ok = loong_blitter_clear(&ctx->base, PIPE_CLEAR_COLOR0, &color, 0, 0, scissor);
   ctx->framebuffer = saved;
   loong_state_generation_bump(ctx);
   return ok;
}

static bool
loong_clear_depth_layers(struct loong_context *ctx, unsigned buffers,
                         const struct pipe_scissor_state *scissor,
                         double depth, unsigned stencil)
{
   struct pipe_framebuffer_state saved = {0};
   util_copy_framebuffer_state(&saved, &ctx->framebuffer);
   struct pipe_framebuffer_state single = {
      .width = saved.width, .height = saved.height, .zsbuf = saved.zsbuf,
   };
   bool ok = true;
   for (unsigned i = saved.zsbuf.first_layer; i <= saved.zsbuf.last_layer; i++) {
      single.zsbuf.first_layer = single.zsbuf.last_layer = i;
      ctx->base.set_framebuffer_state(&ctx->base, &single);
      if (!ctx->framebuffer_supported ||
          !loong_blitter_clear(&ctx->base, buffers, NULL, depth, stencil, scissor)) {
         ok = false;
         break;
      }
   }
   ctx->base.set_framebuffer_state(&ctx->base, &saved);
   util_unreference_framebuffer_state(&saved);
   return ok;
}

static void
loong_trace_clear(const struct loong_context *ctx, unsigned buffers,
                  const char *path)
{
   if (!LOONG_DBG(LOONG_DBG_DUMP_CLEAR))
      return;
   const struct pipe_framebuffer_state *fb = &ctx->framebuffer;
   fprintf(stderr, "loong: clear path=%s mask=%#x fb=%ux%u rt0=%s zs=%s\n",
           path, buffers, fb->width, fb->height,
           fb->nr_cbufs ? util_format_name(fb->cbufs[0].format) : "-",
           fb->zsbuf.texture ? util_format_name(fb->zsbuf.format) : "-");
}

static void
loong_clear(struct pipe_context *pctx, unsigned buffers,
            uint32_t color_clear_mask, uint8_t stencil_clear_mask,
            const struct pipe_scissor_state *scissor,
            const union pipe_color_union *color, double depth,
            unsigned stencil)
{
   struct loong_context *ctx = loong_context(pctx);
   /* Conditional render discards clears too (GL spec). */
   if (!loong_render_condition_active(pctx))
      return;
   if (!ctx->framebuffer_supported ||
       (buffers & ~(PIPE_CLEAR_COLOR | PIPE_CLEAR_DEPTHSTENCIL)))
      return;

   const struct pipe_surface *zs = &ctx->framebuffer.zsbuf;
   if (buffers == PIPE_CLEAR_DEPTHSTENCIL && stencil_clear_mask == 0xff &&
       loong_clear_packed_zs(ctx, depth, stencil, scissor)) {
      loong_trace_clear(ctx, buffers, "gpipe-packed");
      return;
   }
   if (zs->texture && zs->first_layer < zs->last_layer &&
       zs->format == zs->texture->format && (buffers & PIPE_CLEAR_DEPTH) &&
       (zs->format == PIPE_FORMAT_Z32_FLOAT || zs->format == PIPE_FORMAT_X8Z24_UNORM ||
        (zs->format == PIPE_FORMAT_S8_UINT_Z24_UNORM &&
         (buffers & PIPE_CLEAR_STENCIL) && stencil_clear_mask == 0xff))) {
      const unsigned x = scissor ? scissor->minx : 0;
      const unsigned y = scissor ? scissor->miny : 0;
      const struct pipe_box box = {
         .x = x, .y = y, .z = zs->first_layer,
         .width = scissor ? scissor->maxx - x : ctx->framebuffer.width,
         .height = scissor ? scissor->maxy - y : ctx->framebuffer.height,
         .depth = zs->last_layer - zs->first_layer + 1,
      };
      uint32_t pixel = zs->format == PIPE_FORMAT_Z32_FLOAT ?
                       fui((float)depth) : util_pack_z(zs->format, depth);
      if (zs->format == PIPE_FORMAT_S8_UINT_Z24_UNORM)
         pixel |= stencil & 0xff;
      if (loong_fill_depth_tiles(ctx, zs->texture, zs->level, &box, pixel)) {
         loong_trace_clear(ctx, buffers & PIPE_CLEAR_DEPTHSTENCIL, "bpipe-depth");
         buffers &= ~PIPE_CLEAR_DEPTHSTENCIL;
         if (!buffers)
            return;
      }
   }

   const unsigned ds = buffers & PIPE_CLEAR_DEPTHSTENCIL;
   if (ds && zs->texture && zs->first_layer < zs->last_layer &&
       zs->texture->target == PIPE_TEXTURE_2D_ARRAY &&
       zs->texture->nr_samples <= 1 && zs->format == zs->texture->format &&
       (zs->format == PIPE_FORMAT_S8_UINT_Z24_UNORM ||
        zs->format == PIPE_FORMAT_Z32_FLOAT) &&
       (!(ds & PIPE_CLEAR_STENCIL) || stencil_clear_mask == 0xff) &&
       (!scissor || LOONG_DBG_VALUE(scissor_gpu_clear, 1)) &&
       loong_clear_depth_layers(ctx, ds, scissor, depth, stencil)) {
      loong_trace_clear(ctx, ds, "gpipe-layers");
      buffers &= ~ds;
      if (!buffers)
         return;
   }

   const struct pipe_surface *rt = &ctx->framebuffer.cbufs[0];
   if (buffers == PIPE_CLEAR_COLOR0 && color && rt->texture &&
       (color_clear_mask & PIPE_MASK_RGBA) == PIPE_MASK_RGBA &&
       rt->first_layer == rt->last_layer && rt->format == rt->texture->format) {
      int x = scissor ? scissor->minx : 0;
      int y = scissor ? scissor->miny : 0;
      int right = ctx->framebuffer.width;
      int bottom = ctx->framebuffer.height;
      if (scissor) {
         right = MIN2(right, scissor->maxx);
         bottom = MIN2(bottom, scissor->maxy);
      }
      if (right <= x || bottom <= y)
         return;
      struct pipe_box box = {
         .x = x, .y = y, .z = rt->first_layer,
         .width = right - x, .height = bottom - y, .depth = 1,
      };
      union util_color packed;
      util_pack_color_union(rt->format, &packed, color);
      if (loong_bpipe_fill_rect(ctx, rt->texture, rt->level, &box, &packed)) {
         loong_trace_clear(ctx, buffers, "bpipe");
         return;
      }
   }

   /* Whole-surface, unmasked, unscissored color clear: run it on the GPU as a
    * fullscreen meta draw instead of the CPU per-pixel tile2 fill.  The state
    * tracker only calls pipe->clear for the buffers it cannot quad-clear
    * itself (full RGBA, no window rects, no partial color mask); everything
    * else already goes through the GPU clear_with_quad path.
    * Depth/stencil clears ride the same meta draw.  The blitter binds an
    * empty FS for them (the depth comes from the rasterised quad's Z), so the
    * driver asks LCO for the null fragment export whenever a shader writes no
    * colour: without that export the hardware drops the fragments before the
    * DS update and the clear writes nothing.
    *
    * The CPU fill is the fallback for the cases the blitter cannot serve
    * (listed at each gate), so it is compiled in unconditionally and the unit
    * tests call loong_clear_cpu() directly to keep it covered. */
   /* The blitter clear is a fullscreen meta draw whose fragment shader writes
    * float constants into every colour target it was bound with, so it cannot
    * serve a pure-integer attachment: the export-type check rejects the whole
    * draw ("fragment output type does not match the LG200 attachment format")
    * and then no attachment of that framebuffer is cleared at all.  Integer
    * clears go through the CPU fill below, which packs each attachment with
    * util_pack_color_union (the union carries the integer clear value that
    * glClearBufferiv/uiv installs). */
   bool integer_attachment = false;
   for (unsigned i = 0; i < ctx->framebuffer.nr_cbufs; ++i) {
      const struct pipe_surface *surface = &ctx->framebuffer.cbufs[i];
      if (surface->texture && util_format_is_pure_integer(surface->format))
         integer_attachment = true;
   }
   /* A scissored clear rides the same meta draw: util_blitter_clear_scissor
    * binds the blitter's scissor-enabled rasterizer state and installs the
    * rectangle for the duration of the draw, so only the requested pixels are
    * written.  The meta draw must bind the scissor-enabled rasterizer state
    * for the duration of the draw, or it clears the whole surface. */
   const bool gpu_clear_allowed =
      !integer_attachment && (!scissor || LOONG_DBG_VALUE(scissor_gpu_clear, 1));
   const bool gpu_color_ok =
      !(buffers & PIPE_CLEAR_COLOR) ||
      (color && (color_clear_mask & PIPE_MASK_RGBA) == PIPE_MASK_RGBA);
   /* A layered depth attachment keeps the CPU fill; a single-layer one may go
    * to the blitter, which rejects the shapes it cannot serve and lets the
    * caller fall back. */
   const bool gpu_ds_ok =
      !(buffers & PIPE_CLEAR_DEPTHSTENCIL) ||
      (ctx->framebuffer.zsbuf.texture &&
       ctx->framebuffer.zsbuf.first_layer ==
          ctx->framebuffer.zsbuf.last_layer);
   if (gpu_clear_allowed && gpu_color_ok && gpu_ds_ok &&
       loong_blitter_clear(pctx, buffers, color, depth, stencil, scissor)) {
      loong_trace_clear(ctx, buffers, "gpipe");
      return;
   }

   /* Attribute the fallback before the fill: the aggregate count alone cannot
    * tell a scissored clear from an integer attachment, so each gate below has
    * its own counter. */
   enum loong_clear_cpu_reason reason;
   if (scissor && !LOONG_DBG_VALUE(scissor_gpu_clear, 1))
      reason = LOONG_CLEAR_CPU_SCISSOR;
   else if (integer_attachment)
      reason = LOONG_CLEAR_CPU_INTEGER;
   else if (!gpu_color_ok)
      reason = LOONG_CLEAR_CPU_COLOR_MASK;
   else if (!gpu_ds_ok)
      reason = LOONG_CLEAR_CPU_DEPTH_SHAPE;
   else
      reason = LOONG_CLEAR_CPU_BLITTER_REJECTED;
   ctx->stats.clear_cpu_reason[reason]++;
   loong_trace_clear(ctx, buffers, "cpu");

   /* Count the fallback request, the pixels it had to pack, and the time it
    * spent draining plus filling. */
   const int64_t fallback_start = os_time_get_nano();
   loong_clear_cpu(ctx, buffers, color_clear_mask, stencil_clear_mask,
                   scissor, color, depth, stencil);
   loong_fallback_note(ctx, LOONG_FALLBACK_CLEAR,
                       (uint64_t)ctx->framebuffer.width *
                          (uint64_t)ctx->framebuffer.height,
                       fallback_start);
}


/* Register the clear callbacks. */
void
loong_clear_init(struct pipe_context *pctx)
{
   pctx->clear = loong_clear;
   pctx->clear_texture = loong_clear_texture;
}
