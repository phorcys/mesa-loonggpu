/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loong_blit.h"
#include "loong_batch.h"
#include "util/u_gen_mipmap.h"

#include "loong_context.h"
#include "loong_debug.h"
#include "loong_query.h"
#include "loong_framebuffer.h"
#include "loong_resource.h"
#include "loong_screen.h"
#include "loong_transfer.h"
#include "pipe/p_context.h"
#include "tgsi/tgsi_ureg.h"
#include "util/u_debug.h"
#include "util/u_blitter.h"
#include "util/u_framebuffer.h"
#include "util/format/u_format.h"
#include "util/u_inlines.h"
#include "util/os_time.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_simple_shaders.h"
#include "util/u_upload_mgr.h"

static void *
loong_create_meta_copy_vs(struct pipe_context *pctx)
{
   struct ureg_program *ureg = ureg_create(MESA_SHADER_VERTEX);
   if (!ureg)
      return NULL;

   const struct ureg_src position = ureg_DECL_vs_input(ureg, 0);
   const struct ureg_dst position_out =
      ureg_DECL_output(ureg, TGSI_SEMANTIC_POSITION, 0);
   const struct ureg_dst texcoord_out =
      ureg_DECL_output(ureg, TGSI_SEMANTIC_GENERIC, 0);
   ureg_MOV(ureg, position_out, position);
   ureg_MAD(ureg, texcoord_out, position, ureg_imm1f(ureg, 0.5f),
            ureg_imm1f(ureg, 0.5f));
   ureg_END(ureg);
   return ureg_create_shader_and_destroy(ureg, pctx);
}

static void *
loong_create_meta_copy_fs(struct pipe_context *pctx)
{
   struct ureg_program *ureg = ureg_create(MESA_SHADER_FRAGMENT);
   if (!ureg)
      return NULL;

   const struct ureg_src sampler = ureg_DECL_sampler(ureg, 0);
   ureg_DECL_sampler_view(ureg, 0, TGSI_TEXTURE_2D,
                          TGSI_RETURN_TYPE_FLOAT, TGSI_RETURN_TYPE_FLOAT,
                          TGSI_RETURN_TYPE_FLOAT, TGSI_RETURN_TYPE_FLOAT);
   const struct ureg_src coord =
      ureg_DECL_fs_input(ureg, TGSI_SEMANTIC_GENERIC, 0,
                         TGSI_INTERPOLATE_PERSPECTIVE);
   const struct ureg_dst out =
      ureg_DECL_output(ureg, TGSI_SEMANTIC_COLOR, 0);
   const struct ureg_dst packed_coord = ureg_DECL_temporary(ureg);
   ureg_MOV(ureg, packed_coord, coord);
   ureg_MOV(ureg, ureg_writemask(packed_coord, TGSI_WRITEMASK_W),
            ureg_imm1f(ureg, 0.0f));
   ureg_TXL(ureg, out, TGSI_TEXTURE_2D, ureg_src(packed_coord), sampler);
   ureg_END(ureg);
   return ureg_create_shader_and_destroy(ureg, pctx);
}

static void *
loong_create_meta_copy_sampler(struct pipe_context *pctx, unsigned level)
{
   const struct pipe_sampler_state sampler = {
      .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .min_img_filter = PIPE_TEX_FILTER_NEAREST,
      .mag_img_filter = PIPE_TEX_FILTER_NEAREST,
      .min_mip_filter = PIPE_TEX_MIPFILTER_NEAREST,
      .min_lod = 0,
      .max_lod = level ? 1000.0f : 0,
      .max_anisotropy = 1,
   };
   return pctx->create_sampler_state(pctx, &sampler);
}

static const char *const loong_fallback_names[LOONG_FALLBACK_KIND_COUNT] = {
   [LOONG_FALLBACK_ARRAY_BLIT] = "array-blit",
   [LOONG_FALLBACK_COPY_REGION] = "copy-region",
   [LOONG_FALLBACK_CLEAR] = "clear-cpu",
};

/* Fallback attribution (see enum loong_fallback_kind).  The dump is printed
 * whenever any kind reaches a 1024-call boundary, so a workload that only
 * blits reports too. */
void
loong_fallback_note(struct loong_context *ctx, unsigned kind, uint64_t work,
                    int64_t start_ns)
{
   if (!ctx || kind >= LOONG_FALLBACK_KIND_COUNT)
      return;
   ctx->stats.fallback_calls[kind]++;
   ctx->stats.fallback_work[kind] += work;
   if (start_ns)
      ctx->stats.fallback_ns[kind] +=
         (uint64_t)(os_time_get_nano() - start_ns);
   if ((ctx->stats.fallback_calls[kind] & 0x3ff) == 0)
      loong_fallback_dump(ctx);
}

void
loong_fallback_dump(struct loong_context *ctx)
{
   if (!ctx || !LOONG_DBG(LOONG_DBG_STAT_DRAW))
      return;
   fprintf(stderr, "loong: fallback");
   for (unsigned k = 0; k < LOONG_FALLBACK_KIND_COUNT; ++k)
      fprintf(stderr, " %s=%llu/%llu/%llu", loong_fallback_names[k],
              (unsigned long long)ctx->stats.fallback_calls[k],
              (unsigned long long)ctx->stats.fallback_work[k],
              (unsigned long long)ctx->stats.fallback_ns[k]);
   /* The clear total splits by the gate that sent it to the CPU. */
   fprintf(stderr, " clear-cpu:");
   for (unsigned k = 0; k < LOONG_CLEAR_CPU_REASON_COUNT; ++k)
      fprintf(stderr, "%s%llu", k ? "/" : "",
              (unsigned long long)ctx->stats.clear_cpu_reason[k]);
   fprintf(stderr, " (kind=calls/work/ns; work is pixels except copy=bytes;"
                   " clear-cpu order=scissor/integer/color-mask/depth-shape/"
                   "blitter-rejected)\n");
}

static void
loong_blitter_save(struct loong_context *ctx)
{
   struct blitter_context *blitter = ctx->blitter;
   util_blitter_save_vertex_buffers(blitter, ctx->vertex_buffers,
                                    ctx->vertex_buffer_count);
   util_blitter_save_vertex_elements(blitter, ctx->vertex_elements);
   util_blitter_save_vertex_shader(blitter, ctx->vs);
   util_blitter_save_geometry_shader(blitter, ctx->gs);
   util_blitter_save_rasterizer(blitter, ctx->rasterizer);
   util_blitter_save_viewport(blitter, &ctx->viewport);
   /* Needed by the scissored clear: util_blitter_clear_scissor installs the
    * clear rectangle for the meta draw and restores this saved state. */
   util_blitter_save_scissor(blitter, &ctx->scissor);
   util_blitter_save_blend(blitter, ctx->blend);
   util_blitter_save_depth_stencil_alpha(blitter, ctx->depth_stencil);
   util_blitter_save_stencil_ref(blitter, &ctx->stencil_ref);
   util_blitter_save_fragment_shader(blitter, ctx->fs);
   util_blitter_save_framebuffer(blitter, &ctx->framebuffer);
   util_blitter_save_fragment_sampler_states(
      blitter, ctx->fs_sampler_count, (void **)ctx->fs_samplers);
   util_blitter_save_fragment_sampler_views(
      blitter, ctx->fs_sampler_view_count, ctx->fs_sampler_views);
   util_blitter_save_sample_mask(blitter, ctx->sample_mask, 1);
   util_blitter_save_so_targets(blitter, ctx->so_target_count,
                                ctx->so_targets, MESA_PRIM_POINTS);
   /* The clear FS reads its color from FS constant-buffer slot 0; save
    * the application's binding so util_blitter_clear can overwrite and
    * restore it (svga/r600 pattern). */
   util_blitter_save_fragment_constant_buffer_slot(
      blitter, ctx->constant_buffers[MESA_SHADER_FRAGMENT]);
}

/* GPU clear: clear the bound framebuffer's color/depth/stencil by drawing a
 * full-viewport quad with a dedicated clear FS that writes the constant clear
 * color (or nothing for depth), through the blitter.  Avoids the CPU
 * per-pixel tile2 write path.  The state tracker routes whole-surface unmasked
 * clears here via pipe->clear, so this serves the per-frame clear.
 *
 * A scissored clear rides the same meta draw with the blitter's
 * scissor-enabled rasterizer state and the requested rectangle installed for
 * the duration of the draw: the quad still covers the surface, the rasterizer
 * drops the fragments outside the rectangle, and the driver's own scissor
 * state is restored before returning so the next application draw sees the
 * scissor it had set.  @scissor is the pipe->clear rectangle, i.e. already in
 * the pipe_scissor_state space (Y=0=top, as set_scissor_states). */
bool
loong_blitter_clear(struct pipe_context *pctx, unsigned buffers,
                    const union pipe_color_union *color, double depth,
                    unsigned stencil,
                    const struct pipe_scissor_state *scissor)
{
   struct loong_context *ctx = loong_context(pctx);
   if (!ctx->blitter || !buffers ||
       !(buffers & (PIPE_CLEAR_COLOR | PIPE_CLEAR_DEPTHSTENCIL)))
      return false;

   /* Only for a bound framebuffer with color attachment(s) whose whole
    * surface is cleared: util_blitter_clear draws into the currently
    * bound framebuffer. */
   if (!ctx->framebuffer.width || !ctx->framebuffer.height)
      return false;
   if ((buffers & PIPE_CLEAR_COLOR) && !ctx->framebuffer.nr_cbufs)
      return false;
   /* Layered framebuffers: util_blitter asserts without has_layered (its
    * layered clear needs a gl_Layer-writing VS); the CPU path in
    * loong_clear walks every layer itself. */
   if (util_framebuffer_get_num_layers(&ctx->framebuffer) > 1)
      return false;

   loong_blitter_save(ctx);
   /* The blitter issues set_scissor_states() for the meta draw and then
    * restores its saved copy, which cannot represent "no scissor" (the
    * driver would keep scissor_valid set).  Restore the context's own state
    * explicitly once the meta draw is done. */
   const struct pipe_scissor_state saved_scissor = ctx->scissor;
   const bool saved_scissor_valid = ctx->scissor_valid;
   if (scissor) {
      ctx->scissor = *scissor;
      ctx->scissor_valid = true;
   }
   /* util_blitter_clear_custom performs the matching state restore
    * (vertex/fragment/constant buffers, render condition, running flag)
    * itself before returning.  The clear meta-draws must not join a
    * multi-record batch (see loong_context.h blit_clear_active): mark the
    * draws so loong_draw_vbo submits them standalone. */
   ctx->blit_clear_active = true;
   ctx->meta_draw_depth++;
   if (scissor)
      util_blitter_clear_scissor(ctx->blitter, ctx->framebuffer.width,
                                 ctx->framebuffer.height,
                                 util_framebuffer_get_num_layers(
                                    &ctx->framebuffer),
                                 buffers, color, depth, stencil, scissor,
                                 util_framebuffer_get_num_samples(
                                    &ctx->framebuffer) > 1);
   else
      util_blitter_clear(ctx->blitter, ctx->framebuffer.width,
                         ctx->framebuffer.height,
                         util_framebuffer_get_num_layers(&ctx->framebuffer),
                         buffers, color, depth, stencil,
                         util_framebuffer_get_num_samples(
                            &ctx->framebuffer) > 1);
   ctx->meta_draw_depth--;
   ctx->blit_clear_active = false;
   ctx->scissor = saved_scissor;
   ctx->scissor_valid = saved_scissor_valid;
   return true;
}

static bool
loong_buffer_copy_supported(struct pipe_resource *dst, unsigned dst_level,
                            unsigned dstx, unsigned dsty, unsigned dstz,
                            struct pipe_resource *src, unsigned src_level,
                            const struct pipe_box *src_box)
{
   if (!dst || !src || !src_box || dst->target != PIPE_BUFFER ||
       src->target != PIPE_BUFFER || dst_level || src_level || dsty || dstz ||
       src_box->x < 0 || src_box->y != 0 || src_box->z != 0 ||
       src_box->width <= 0 || src_box->height != 1 ||
       src_box->depth != 1 ||
       (uint64_t)dstx + src_box->width > dst->width0 ||
       (uint64_t)src_box->x + src_box->width > src->width0)
      return false;
   return true;
}

static void
loong_buffer_copy_region(struct pipe_context *pctx,
                         struct pipe_resource *dst, unsigned dstx,
                         struct pipe_resource *src,
                         const struct pipe_box *src_box)
{
   /* The copy engine moves the range without touching the CPU; the map path
    * below stays for the shapes it cannot express (see
    * loong_buffer_copy_xdma). */
   if (loong_buffer_copy_xdma(loong_context(pctx), loong_resource(dst), dstx,
                              loong_resource(src), src_box->x,
                              (uint32_t)src_box->width))
      return;

   struct pipe_transfer *src_transfer = NULL;
   const struct pipe_box src_box_copy = *src_box;
   uint8_t *src_map =
      pctx->buffer_map(pctx, src, 0, PIPE_MAP_READ, &src_box_copy,
                       &src_transfer);
   if (!src_map || !src_transfer) {
      if (src_transfer)
         pctx->buffer_unmap(pctx, src_transfer);
      return;
   }

   const size_t size = src_box->width;
   uint8_t *copy = MALLOC(size);
   if (copy) {
      memcpy(copy, src_map, size);
      pctx->buffer_unmap(pctx, src_transfer);
   }

   const struct pipe_box dst_box = {
      .x = dstx,
      .y = 0,
      .z = 0,
      .width = src_box->width,
      .height = 1,
      .depth = 1,
   };
   struct pipe_transfer *dst_transfer = NULL;
   uint8_t *dst_map =
      pctx->buffer_map(pctx, dst, 0,
                       PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE, &dst_box,
                       &dst_transfer);
   if (dst_map && dst_transfer) {
      if (copy)
         memcpy(dst_map, copy, size);
      else
         memmove(dst_map, src_map, size);
   }
   if (dst_transfer)
      pctx->buffer_unmap(pctx, dst_transfer);
   if (!copy && src_transfer)
      pctx->buffer_unmap(pctx, src_transfer);
   FREE(copy);
}

static bool
loong_cpu_copy_supported(struct pipe_resource *dst, unsigned dst_level,
                         unsigned dstx, unsigned dsty, unsigned dstz,
                         struct pipe_resource *src, unsigned src_level,
                         const struct pipe_box *src_box)
{
   const bool array = dst && src &&
      (dst->target == PIPE_TEXTURE_1D_ARRAY ||
       dst->target == PIPE_TEXTURE_2D_ARRAY ||
       dst->target == PIPE_TEXTURE_CUBE) &&
      src->target == dst->target;
   const bool rg_tile2 = dst && src && dst->target == PIPE_TEXTURE_2D &&
      src->target == PIPE_TEXTURE_2D &&
      (src->format == PIPE_FORMAT_R8_UNORM ||
       src->format == PIPE_FORMAT_R8G8_UNORM ||
       util_format_is_rgba8_variant(util_format_description(src->format)));
   const bool convert_2d = dst && src &&
      dst->target == PIPE_TEXTURE_2D && src->target == PIPE_TEXTURE_2D &&
      dst->format != src->format;
   /* Same-format depth/stencil copies ride the transfer paths
    * (both sides map with the resource format, tile2 included); the meta
    * draw path cannot run because the depth destination would have to
    * bind as a color surface, which the draw contract rejects. */
   const bool depth_same_2d = dst && src &&
      dst->target == PIPE_TEXTURE_2D && src->target == PIPE_TEXTURE_2D &&
      dst->format == src->format &&
      util_format_is_depth_or_stencil(dst->format);
   /* Same-format integer 2D copies: the GPU path cannot serve them (see
    * loong_blit), so the transfer maps have to.  Both sides carry the
    * integer format itself, exactly like the depth pair above. */
   const bool integer_same_2d = dst && src &&
      dst->target == PIPE_TEXTURE_2D && src->target == PIPE_TEXTURE_2D &&
      dst->format == src->format && util_format_is_pure_integer(dst->format);
   /* Same-format 2D copies whose two sides share one layout (both tile-2 or
    * both linear).  The GPU meta copy needs a tiling difference to be
    * selected at all and the both-linear pair matches no other predicate, so
    * resource_copy_region() would drop it: st hands every level of a freshly
    * defined texture to the final mip-chain resource this way, and for float
    * textures -- whose mip chains are linear, see loong_resource.c's float mip
    * branch -- that empties the whole texture. */
   const bool same_layout_2d = dst && src &&
      dst->target == PIPE_TEXTURE_2D && src->target == PIPE_TEXTURE_2D &&
      dst->format == src->format &&
      loong_resource(src)->tiled == loong_resource(dst)->tiled;
   /* A volume upload is copied one slice at a time (src_box->depth == 1),
    * which is exactly what the transfer maps below express.  Dropping it
    * leaves the first level of every uploaded 3D texture empty: st copies the
    * level-0 image through resource_copy_region slice by slice, so levels
    * 1..N are sampled from a volume whose level 0 was never written. */
   const bool volume = dst && src &&
      dst->target == PIPE_TEXTURE_3D && src->target == PIPE_TEXTURE_3D &&
      dst->format == src->format;
   /* A 2D source image merged into one layer of a cube or array destination.
    * st_CopyTexSubImage() blits a read framebuffer (or a 2D renderbuffer
    * texture) into a single face image and st_texture_image_copy() merges a
    * temporary 2D image into the final layered resource with dst.box.z ==
    * face.  Neither side matches the matching-target array predicate nor the
    * 2D/2D pairs.  The layer is a plain 2D image
    * (loong_resource_level_layers indexes the face), so the transfer maps
    * address it exactly like the 2D case. */
   const bool layered_2d = dst && src &&
      (dst->target == PIPE_TEXTURE_1D_ARRAY ||
       dst->target == PIPE_TEXTURE_2D_ARRAY ||
       dst->target == PIPE_TEXTURE_CUBE) &&
      src->target == PIPE_TEXTURE_2D;
   if (!dst || !src || !src_box ||
       (!array && !rg_tile2 && !convert_2d && !depth_same_2d && !volume &&
        !integer_same_2d && !same_layout_2d && !layered_2d) ||
       dst_level > dst->last_level || src_level > src->last_level ||
       dstx > INT_MAX || dsty > INT_MAX ||
       src_box->z < 0 || src_box->depth != 1 ||
       src_box->x < 0 || src_box->y < 0 ||
       src_box->width <= 0 || src_box->height <= 0)
      return false;

   const unsigned src_width = u_minify(src->width0, src_level);
   const unsigned src_height = u_minify(src->height0, src_level);
   const unsigned dst_width = u_minify(dst->width0, dst_level);
   const unsigned dst_height = u_minify(dst->height0, dst_level);
   const unsigned src_layers = array ? src->array_size
                                     : volume ? u_minify(src->depth0, src_level)
                                              : 1;
   const unsigned dst_layers = array ? dst->array_size
                                     : volume ? u_minify(dst->depth0, dst_level)
                                     : layered_2d ? dst->array_size
                                                  : 1;
   if ((unsigned)src_box->z >= src_layers || dstz >= dst_layers ||
       (unsigned)src_box->x > src_width || (unsigned)src_box->y > src_height ||
       dstx > dst_width || dsty > dst_height ||
       (unsigned)src_box->width > src_width - (unsigned)src_box->x ||
       (unsigned)src_box->height > src_height - (unsigned)src_box->y ||
       (unsigned)src_box->width > dst_width - dstx ||
       (unsigned)src_box->height > dst_height - dsty)
      return false;
   if (convert_2d) {
      /* Run the generic translator on a single pixel so unsupported format
       * pairs keep falling through to the meta path. */
      const unsigned sb = util_format_get_blocksize(src->format);
      const unsigned db = util_format_get_blocksize(dst->format);
      if (!sb || !db || sb > 64 || db > 64)
         return false;
      uint8_t src_pixel[64] = {0};
      uint8_t dst_pixel[64] = {0};
      if (!util_format_translate(dst->format, dst_pixel, db, 0, 0,
                                 src->format, src_pixel, sb, 0, 0, 1, 1))
         return false;
   }
   if (!convert_2d)
      return array || volume || depth_same_2d || integer_same_2d ||
             same_layout_2d || layered_2d ||
             (loong_resource(src)->tiled && loong_resource(dst)->tiled);
   return true;
}

static bool
loong_cpu_copy_region(struct pipe_context *pctx,
                      struct pipe_resource *dst, unsigned dst_level,
                      unsigned dstx, unsigned dsty, unsigned dstz,
                      struct pipe_resource *src, unsigned src_level,
                      const struct pipe_box *src_box)
{
   const int64_t fallback_start = os_time_get_nano();
   const unsigned src_block_size = util_format_get_blocksize(src->format);
   const unsigned dst_block_size = util_format_get_blocksize(dst->format);
   /* Mesa hands a block-compressed box in texels while a level stride
    * advances one row of blocks, so the copy is expressed in blocks: the
    * transfer map already converts the box origin (loong_transfer_map's
    * linear path divides by the block size), and the row length and row count
    * must use the same unit.  Multiplying the texel width by the block size
    * would copy four rows of blocks per row and walk past the BO. */
   const bool compressed = util_format_is_compressed(src->format) ||
                           util_format_is_compressed(dst->format);
   if (compressed && src->format != dst->format)
      return false;
   const unsigned copy_width =
      DIV_ROUND_UP((unsigned)src_box->width,
                   util_format_get_blockwidth(src->format));
   const unsigned copy_height =
      DIV_ROUND_UP((unsigned)src_box->height,
                   util_format_get_blockheight(src->format));
   if (!src_block_size || !dst_block_size ||
       (size_t)copy_width > SIZE_MAX / src_block_size ||
       (size_t)copy_width > SIZE_MAX / dst_block_size)
      return false;
   const size_t src_row_size = (size_t)copy_width * src_block_size;
   const size_t dst_row_size = (size_t)copy_width * dst_block_size;
   if (copy_height > SIZE_MAX / src_row_size ||
       copy_height > SIZE_MAX / dst_row_size)
      return false;

   struct pipe_transfer *src_transfer = NULL;
   const uint8_t *src_map = pctx->texture_map(
      pctx, src, src_level, PIPE_MAP_READ, src_box, &src_transfer);
   if (!src_map || !src_transfer) {
      if (src_transfer)
         pctx->texture_unmap(pctx, src_transfer);
      return false;
   }

   const int64_t copy_alloc_t0 = os_time_get_nano();
   uint8_t *copy = MALLOC(src_row_size * copy_height);
   loong_context(pctx)->stats.scratch_alloc_ns +=
      (uint64_t)(os_time_get_nano() - copy_alloc_t0);
   if (!copy) {
      pctx->texture_unmap(pctx, src_transfer);
      return false;
   }
   for (unsigned y = 0; y < copy_height; ++y)
      memcpy(copy + (size_t)y * src_row_size,
             src_map + (uint64_t)y * src_transfer->stride, src_row_size);
   pctx->texture_unmap(pctx, src_transfer);

   uint8_t *converted = NULL;
   if (src->format != dst->format) {
      converted = MALLOC(dst_row_size * copy_height);
      if (!converted) {
         FREE(copy);
         return false;
      }
      if (!util_format_translate(dst->format, converted, dst_row_size, 0, 0,
                                 src->format, copy, src_row_size, 0, 0,
                                 copy_width, copy_height)) {
         FREE(converted);
         FREE(copy);
         return false;
      }
      FREE(copy);
      copy = converted;
   }

   const struct pipe_box dst_box = {
      .x = dstx,
      .y = dsty,
      .z = dstz,
      .width = src_box->width,
      .height = src_box->height,
      .depth = 1,
   };
   struct pipe_transfer *dst_transfer = NULL;
   uint8_t *dst_map = pctx->texture_map(
      pctx, dst, dst_level, PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE,
      &dst_box, &dst_transfer);
   /* A tiled resource whose transfer map only linearises a whole level
    * (the non tile-2 formats) cannot be mapped for a sub-box: report the
    * miss so the caller can fall back instead of silently keeping the old
    * destination contents. */
   bool copied = false;
   if (dst_map && dst_transfer) {
      for (unsigned y = 0; y < copy_height; ++y)
         memcpy(dst_map + (uint64_t)y * dst_transfer->stride,
                copy + (size_t)y * dst_row_size, dst_row_size);
      copied = true;
   }
   if (dst_transfer)
      pctx->texture_unmap(pctx, dst_transfer);
   FREE(copy);
   /* Work unit is the CPU bytes moved (the row copies and, for a format
    * change, the translate pass); the timing covers the maps, the temporary
    * allocation and both copies, i.e. everything the staging pool would
    * remove. */
   loong_fallback_note(loong_context(pctx), LOONG_FALLBACK_COPY_REGION,
                       (uint64_t)src_row_size * copy_height *
                          (src->format != dst->format ? 2u : 1u),
                       fallback_start);
   return copied;
}

static bool
loong_meta_copy_supported(struct pipe_resource *dst, unsigned dst_level,
                          unsigned dstx, unsigned dsty, unsigned dstz,
                          struct pipe_resource *src, unsigned src_level,
                          const struct pipe_box *src_box)
{
   if (!dst || !src || !src_box || dst->target != PIPE_TEXTURE_2D ||
       src->target != PIPE_TEXTURE_2D || dst->format != src->format ||
       dst_level > dst->last_level || src_level > src->last_level ||
       dstx || dsty || dstz ||
       src_box->x || src_box->y || src_box->z || src_box->depth != 1)
      return false;

   const struct loong_resource *dst_resource = loong_resource(dst);
   const struct loong_resource *src_resource = loong_resource(src);
   const unsigned dst_width = u_minify(dst->width0, dst_level);
   const unsigned dst_height = u_minify(dst->height0, dst_level);
   const unsigned src_width = u_minify(src->width0, src_level);
   const unsigned src_height = u_minify(src->height0, src_level);
   return dst_resource->tiled != src_resource->tiled &&
          src_box->width == src_width && src_box->height == src_height &&
          dst_width == src_width && dst_height == src_height;
}

static void
loong_resource_copy_region(struct pipe_context *pctx,
                           struct pipe_resource *dst, unsigned dst_level,
                           unsigned dstx, unsigned dsty, unsigned dstz,
                           struct pipe_resource *src, unsigned src_level,
                           const struct pipe_box *src_box)
{
   if (loong_buffer_copy_supported(dst, dst_level, dstx, dsty, dstz, src,
                                    src_level, src_box)) {
      loong_buffer_copy_region(pctx, dst, dstx, src, src_box);
      return;
   }
   if (loong_bpipe_copy_rect(loong_context(pctx), dst, dst_level, dstx, dsty,
                             dstz, src, src_level, src_box))
      return;
   if (loong_cpu_copy_supported(dst, dst_level, dstx, dsty, dstz, src,
                                src_level, src_box) &&
       loong_cpu_copy_region(pctx, dst, dst_level, dstx, dsty, dstz, src,
                             src_level, src_box))
      return;
   if (!loong_meta_copy_supported(dst, dst_level, dstx, dsty, dstz, src,
                                  src_level, src_box)) {
      /* The meta path above is a whole-level upload and the CPU path could
       * not map a sub-box (a tiled non tile-2 resource only linearises a
       * whole level), so run the rectangle as a 1:1 blit instead of dropping
       * it.  The blitter is called directly rather than through pctx->blit so
       * loong_blit's own raw-copy short cuts cannot re-enter
       * resource_copy_region. */
      struct loong_context *ctx = loong_context(pctx);
      struct pipe_blit_info blit_info;
      memset(&blit_info, 0, sizeof(blit_info));
      blit_info.src.resource = src;
      blit_info.src.level = src_level;
      blit_info.src.format = src->format;
      blit_info.src.box = *src_box;
      blit_info.dst.resource = dst;
      blit_info.dst.level = dst_level;
      blit_info.dst.format = dst->format;
      blit_info.dst.box.x = dstx;
      blit_info.dst.box.y = dsty;
      blit_info.dst.box.z = dstz;
      blit_info.dst.box.width = src_box->width;
      blit_info.dst.box.height = src_box->height;
      blit_info.dst.box.depth = src_box->depth;
      blit_info.mask = util_format_is_depth_or_stencil(src->format)
                          ? PIPE_MASK_ZS
                          : PIPE_MASK_RGBA;
      blit_info.filter = PIPE_TEX_FILTER_NEAREST;
      if (util_blitter_is_blit_supported(ctx->blitter, &blit_info)) {
         loong_blitter_save(ctx);
         ctx->meta_draw_depth++;
         util_blitter_blit(ctx->blitter, &blit_info, NULL);
         ctx->meta_draw_depth--;
         return;
      }
      if (LOONG_DBG(LOONG_DBG_DEBUG_FORMAT))
         fprintf(stderr,
                 "loong: copy-region dropped dst=%u/%u src=%u/%u "
                 "box=%ux%ux%d@(%d,%d,%d)\n",
                 dst ? dst->target : 0, dst_level, src ? src->target : 0,
                 src_level, src_box ? src_box->width : 0,
                 src_box ? src_box->height : 0, src_box ? src_box->depth : 0,
                 src_box ? src_box->x : 0, src_box ? src_box->y : 0,
                 src_box ? src_box->z : 0);
      return;
   }

   struct loong_context *ctx = loong_context(pctx);
   const bool rebase_view = src_level && loong_resource(src)->tiled;
   struct pipe_sampler_view view_template = {
      .format = src->format,
      .target = PIPE_TEXTURE_2D,
      .swizzle_r = PIPE_SWIZZLE_X,
      .swizzle_g = PIPE_SWIZZLE_Y,
      .swizzle_b = PIPE_SWIZZLE_Z,
      .swizzle_a = PIPE_SWIZZLE_W,
      .u.tex = {
         .first_level = rebase_view ? src_level : 0,
         .last_level = src->last_level,
         .first_layer = 0,
         .last_layer = 0,
      },
   };
   struct pipe_sampler_view *src_view =
      pctx->create_sampler_view(pctx, src, &view_template);
   if (!src_view)
      return;

   void *sampler = src_level
                      ? loong_create_meta_copy_sampler(pctx, src_level)
                      : ctx->meta_copy_sampler;
   if (!sampler) {
      pipe_sampler_view_reference(&src_view, NULL);
      return;
   }

   loong_blitter_save(ctx);
   pctx->set_sampler_views(pctx, MESA_SHADER_FRAGMENT, 0, 1, 0, &src_view);
   void *samplers[1] = {sampler};
   pctx->bind_sampler_states(pctx, MESA_SHADER_FRAGMENT, 0, 1, samplers);

   struct pipe_surface dst_surface = {
      .format = dst->format,
      .level = dst_level,
      .first_layer = 0,
      .last_layer = 0,
      .texture = dst,
   };
   const unsigned width = u_minify(dst->width0, dst_level);
   const unsigned height = u_minify(dst->height0, dst_level);
   ctx->meta_draw_depth++;
   util_blitter_custom_shader(ctx->blitter, &dst_surface, width, height,
                              ctx->meta_copy_vs, ctx->meta_copy_fs);
   ctx->meta_draw_depth--;
   util_blitter_restore_textures(ctx->blitter);
   pipe_sampler_view_reference(&src_view, NULL);
   if (sampler != ctx->meta_copy_sampler)
      pctx->delete_sampler_state(pctx, sampler);
}

/* GL maps a destination pixel to the CENTRE of its source footprint
 * (GL 3.0 spec 4.3.2: src = srcBox.x + (dstFrac + 0.5) * scale), i.e.
 * floor((i + 0.5) * src_size / dst_size).  The fixed-point form is exact
 * for the 1:1 case, which every depth/stencil copy path must keep
 * bit-exact; it is the same mapping loong_cpu_array_blit uses for colour. */
static unsigned
loong_blit_scale_index(unsigned dst_index, unsigned dst_size,
                       unsigned src_size)
{
   if (!dst_size)
      return 0;
   return (unsigned)(((uint64_t)dst_index * 2 + 1) * src_size /
                     (2 * (uint64_t)dst_size));
}

/* Read one box of res into host memory, tight (width*block per row), and
 * release the transfer before the caller maps anything else.
 *
 * A transfer map takes a whole-BO CPU lease, and the winsys refuses a write
 * map while any read map of the same BO is live
 * (loong_drm_bo_cpu_access_begin(): cpu_readers blocks a writer).  A copy
 * whose two ends are the SAME resource therefore cannot hold both maps at
 * once: a self-blit (glBlitFramebuffer on one FBO attachment) and mipmap
 * generation from level N-1 into level N are both that shape.  Staging the
 * source first costs one allocation per layer and keeps every transfer map
 * non-overlapping.
 *
 * Returns NULL when the map or the allocation fails; the caller must not
 * write the destination in that case. */
static uint8_t *
loong_read_box(struct pipe_context *pctx, struct pipe_resource *res,
               unsigned level, const struct pipe_box *box)
{
   if (!pctx || !res || !box || box->width <= 0 || box->height <= 0 ||
       box->depth <= 0)
      return NULL;
   const unsigned block = util_format_get_blocksize(res->format);
   if (!block || (uint64_t)box->width * box->height * box->depth >
                    SIZE_MAX / block)
      return NULL;
   struct pipe_transfer *t = NULL;
   const uint8_t *src =
      pctx->texture_map(pctx, res, level, PIPE_MAP_READ, box, &t);
   if (!src || !t) {
      if (t)
         pctx->texture_unmap(pctx, t);
      return NULL;
   }
   const size_t row_bytes = (size_t)box->width * block;
   uint8_t *copy = MALLOC(row_bytes * box->height * box->depth);
   if (copy) {
      for (unsigned z = 0; z < (unsigned)box->depth; ++z) {
         for (unsigned y = 0; y < (unsigned)box->height; ++y) {
            const uint8_t *row = src + (size_t)z * t->layer_stride +
                                 (size_t)y * t->stride;
            memcpy(copy + ((size_t)z * box->height + y) * row_bytes, row,
                   row_bytes);
         }
      }
   }
   pctx->texture_unmap(pctx, t);
   return copy;
}

static void
loong_depth_stencil_blit(struct pipe_context *pctx,
                         const struct pipe_blit_info *info)
{
   /* Mesa sets render_condition_enable whenever the screen advertises
    * conditional render, so it means "apply the active render condition", not
    * "unsupported": rejecting the blit would drop every application blit. */
   if (info && info->render_condition_enable &&
       !loong_render_condition_active(pctx))
      return;
   const bool packed =
      info && info->src.format == PIPE_FORMAT_S8_UINT_Z24_UNORM;
   const bool z16 = info && info->src.format == PIPE_FORMAT_Z16_UNORM;

   const unsigned allowed_mask = packed ? PIPE_MASK_ZS : PIPE_MASK_Z;
   if (!info || !info->src.resource || !info->dst.resource ||
       !(info->mask & allowed_mask) || (info->mask & ~allowed_mask) ||
       !(info->src.format == info->dst.format ||
         (info->src.format == PIPE_FORMAT_X8Z24_UNORM &&
          info->dst.format == PIPE_FORMAT_S8_UINT_Z24_UNORM) ||
         (info->src.format == PIPE_FORMAT_S8_UINT_Z24_UNORM &&
          info->dst.format == PIPE_FORMAT_X8Z24_UNORM)) ||
       info->src.resource->format != info->src.format ||
       info->dst.resource->format != info->dst.format ||
       (info->src.format != PIPE_FORMAT_X8Z24_UNORM && !packed && !z16) ||
       info->src.level > info->src.resource->last_level ||
       info->dst.level > info->dst.resource->last_level ||
       /* A 4x depth/stencil blit cannot use util_blitter: it refuses a
        * stencil copy unless the screen exports stencil from a shader, which
        * this driver does not.  The CPU word copy below runs through
        * loong_msaa_transfer_map instead, which reads sample 0 and writes
        * every sample, so a resolve (4x -> single sample) and an expand
        * (single sample -> 4x) work through the same transfer maps; only
        * sample counts this driver never allocates are refused. */
       (info->src.resource->nr_samples > 1 &&
        info->src.resource->nr_samples != 4 &&
        info->src.resource->nr_samples != 2) ||
       (info->dst.resource->nr_samples > 1 &&
        info->dst.resource->nr_samples != 4 &&
        info->dst.resource->nr_samples != 2) ||
       info->filter != PIPE_TEX_FILTER_NEAREST || info->swizzle_enable ||
       info->alpha_blend ||
       info->num_window_rectangles || info->dst_sample ||
       info->sample0_only || info->src.box.depth != 1 ||
       info->dst.box.depth != 1 ||
       /* Layers are carried through the transfer boxes: a layered depth copy
        * copies one layer at a time, so every layer keeps its own content. */
       info->src.box.z < 0 || info->dst.box.z < 0 ||
       info->dst.box.width <= 0 || info->dst.box.height <= 0 ||
       !info->src.box.width || !info->src.box.height)
      return;

   const int64_t src_x64 =
      (int64_t)info->src.box.x +
      (info->src.box.width < 0 ? info->src.box.width : 0);
   const int64_t src_y64 =
      (int64_t)info->src.box.y +
      (info->src.box.height < 0 ? info->src.box.height : 0);
   if (src_x64 < 0 || src_x64 > INT_MAX ||
       src_y64 < 0 || src_y64 > INT_MAX)
      return;
   const int src_x = src_x64;
   const int src_y = src_y64;
   const unsigned width = info->dst.box.width;
   const unsigned height = info->dst.box.height;
   /* The decoded source rectangle keeps its own size: a scaled blit maps each
    * destination pixel to the centre of its source footprint below. */
   const unsigned src_box_w =
      (unsigned)llabs((long long)info->src.box.width);
   const unsigned src_box_h =
      (unsigned)llabs((long long)info->src.box.height);
   const unsigned src_width =
      u_minify(info->src.resource->width0, info->src.level);
   const unsigned src_height =
      u_minify(info->src.resource->height0, info->src.level);
   const unsigned dst_width =
      u_minify(info->dst.resource->width0, info->dst.level);
   const unsigned dst_height =
      u_minify(info->dst.resource->height0, info->dst.level);
   if (info->dst.box.x < 0 || info->dst.box.y < 0 ||
       (unsigned)src_x > src_width ||
       (unsigned)src_y > src_height ||
       (unsigned)info->dst.box.x > dst_width ||
       (unsigned)info->dst.box.y > dst_height ||
       src_box_w > src_width - (unsigned)src_x ||
       src_box_h > src_height - (unsigned)src_y ||
       width > dst_width - (unsigned)info->dst.box.x ||
       height > dst_height - (unsigned)info->dst.box.y ||
       width > SIZE_MAX / sizeof(uint32_t) ||
       height > SIZE_MAX / (width * sizeof(uint32_t)))
      return;

   int dst_x = info->dst.box.x;
   int dst_y = info->dst.box.y;
   unsigned copy_width = width;
   unsigned copy_height = height;
   unsigned dst_offset_x = 0;
   unsigned dst_offset_y = 0;
   if (info->scissor_enable) {
      const int clipped_x = MAX2(dst_x, (int)info->scissor.minx);
      const int clipped_y = MAX2(dst_y, (int)info->scissor.miny);
      const int clipped_x2 =
         MIN2(dst_x + (int)width, (int)info->scissor.maxx);
      const int clipped_y2 =
         MIN2(dst_y + (int)height, (int)info->scissor.maxy);
      if (clipped_x >= clipped_x2 || clipped_y >= clipped_y2)
         return;
      dst_offset_x = clipped_x - dst_x;
      dst_offset_y = clipped_y - dst_y;
      dst_x = clipped_x;
      dst_y = clipped_y;
      copy_width = clipped_x2 - clipped_x;
      copy_height = clipped_y2 - clipped_y;
   }

   /* A 4x -> 4x copy has to keep every sample.  The staging map below stages
    * sample 0 on a read and stores that one value in all four sample words on
    * a write - the resolve/expand contract - so it cannot serve a same-count
    * copy, which would collapse samples 1..3 onto sample 0. */
   if (info->src.resource->nr_samples > 1 &&
       info->src.resource->nr_samples == info->dst.resource->nr_samples &&
       src_box_w == width && src_box_h == height) {
      const uint32_t aspect_mask =
         packed && info->mask != PIPE_MASK_ZS
            ? (info->mask & PIPE_MASK_Z ? UINT32_C(0xffffff00)
                                        : UINT32_C(0x000000ff))
            : UINT32_MAX;
      const struct loong_msaa_sample_copy copy = {
         .dst = info->dst.resource,
         .dst_level = info->dst.level,
         .dst_box = { .x = dst_x,
                      .y = dst_y,
                      .width = (int)copy_width,
                      .height = (int)copy_height,
                      .depth = 1 },
         .src = info->src.resource,
         .src_level = info->src.level,
         .src_box = { .x = src_x,
                      .y = src_y,
                      .width = (int)width,
                      .height = (int)height,
                      .depth = 1 },
         .logical_x = dst_offset_x,
         .logical_y = dst_offset_y,
         .flip_x = info->src.box.width < 0,
         .flip_y = info->src.box.height < 0,
         .aspect_mask = aspect_mask,
      };
      loong_msaa_depth_copy_samples(pctx, &copy);
      return;
   }

   const struct pipe_box src_box = {
      .x = src_x,
      .y = src_y,
      .z = info->src.box.z,
      .width = (int)src_box_w,
      .height = (int)src_box_h,
      .depth = 1,
   };
   struct pipe_transfer *src_transfer = NULL;
   const uint8_t *src = pctx->texture_map(
      pctx, info->src.resource, info->src.level, PIPE_MAP_READ, &src_box,
      &src_transfer);
   if (!src || !src_transfer)
      return;

   const unsigned px_size = z16 ? sizeof(uint16_t) : sizeof(uint32_t);
   const size_t row_size = copy_width * px_size;
   uint8_t *copy = MALLOC(row_size * copy_height);
   if (!copy) {
      pctx->texture_unmap(pctx, src_transfer);
      return;
   }
   for (unsigned y = 0; y < copy_height; ++y) {
      const unsigned logical_y = dst_offset_y + y;
      const unsigned sel_y =
         loong_blit_scale_index(logical_y, height, src_box_h);
      const unsigned read_y = info->src.box.height < 0
                                 ? src_box_h - 1 - sel_y
                                 : sel_y;
      uint8_t *write = copy + (uint64_t)y * row_size;
      for (unsigned x = 0; x < copy_width; ++x) {
         const unsigned logical_x = dst_offset_x + x;
         const unsigned sel_x =
            loong_blit_scale_index(logical_x, width, src_box_w);
         const unsigned read_x = info->src.box.width < 0
                                    ? src_box_w - 1 - sel_x
                                    : sel_x;
         memcpy(write + (uint64_t)x * px_size,
                src + (uint64_t)read_y * src_transfer->stride +
                   (uint64_t)read_x * px_size,
                px_size);
      }
   }
   pctx->texture_unmap(pctx, src_transfer);

   struct pipe_transfer *dst_transfer = NULL;
   const struct pipe_box dst_box = {
      .x = dst_x,
      .y = dst_y,
      .z = info->dst.box.z,
      .width = copy_width,
      .height = copy_height,
      .depth = 1,
   };
   uint8_t *dst = pctx->texture_map(
      pctx, info->dst.resource, info->dst.level,
      info->mask == allowed_mask
         ? PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE
         : PIPE_MAP_READ | PIPE_MAP_WRITE,
      &dst_box,
      &dst_transfer);
   if (dst && dst_transfer) {
      uint32_t aspect_mask = UINT32_MAX;
      if (packed && info->mask != PIPE_MASK_ZS)
         aspect_mask = info->mask & PIPE_MASK_Z ? UINT32_C(0xffffff00)
                                                : UINT32_C(0x000000ff);
      for (unsigned y = 0; y < copy_height; ++y) {
         uint8_t *write = dst + (uint64_t)y * dst_transfer->stride;
         const uint8_t *read = copy + (uint64_t)y * row_size;
         if (aspect_mask == UINT32_MAX) {
            memcpy(write, read, row_size);
            continue;
         }
         uint32_t *write32 = (uint32_t *)write;
         const uint32_t *read32 = (const uint32_t *)read;
         for (unsigned x = 0; x < copy_width; ++x)
            write32[x] =
               (write32[x] & ~aspect_mask) | (read32[x] & aspect_mask);
      }
      pctx->texture_unmap(pctx, dst_transfer);
   }
   FREE(copy);
}

static bool
loong_cpu_array_blit_supported(const struct pipe_blit_info *info)
{
   if (!info || !info->src.resource || !info->dst.resource ||
       info->src.resource->nr_samples > 1 ||
       info->dst.resource->nr_samples > 1 ||
       info->filter != PIPE_TEX_FILTER_NEAREST ||
       !util_format_is_rgba8_variant(
          util_format_description(info->src.format)) ||
       !util_format_is_rgba8_variant(
          util_format_description(info->dst.format)) ||
       info->src.level > info->src.resource->last_level ||
       info->dst.level > info->dst.resource->last_level ||
       info->src.box.depth != 1 || info->dst.box.depth != 1 ||
       info->src.box.width <= 0 || info->src.box.height <= 0 ||
       info->dst.box.width <= 0 || info->dst.box.height <= 0 ||
       info->dst.box.x < 0 || info->dst.box.y < 0 ||
       info->src.box.x < 0 || info->src.box.y < 0 ||
       info->src.box.z < 0 || info->dst.box.z < 0 ||
       info->alpha_blend || info->num_window_rectangles ||
       (info->scissor_enable &&
        (info->scissor.minx > info->dst.box.x ||
         info->scissor.miny > info->dst.box.y ||
         info->scissor.maxx < info->dst.box.x + info->dst.box.width ||
         info->scissor.maxy < info->dst.box.y + info->dst.box.height)))
      return false;

   const enum pipe_texture_target src_target = info->src.resource->target;
   return (src_target == PIPE_TEXTURE_1D ||
           src_target == PIPE_TEXTURE_2D ||
           src_target == PIPE_TEXTURE_RECT ||
           src_target == PIPE_TEXTURE_1D_ARRAY ||
           src_target == PIPE_TEXTURE_2D_ARRAY ||
           src_target == PIPE_TEXTURE_CUBE) &&
          info->dst.resource->target == PIPE_TEXTURE_2D;
}

static bool
loong_blit_bgra_rgba(enum pipe_format src, enum pipe_format dst)
{
   return (src == PIPE_FORMAT_B8G8R8A8_UNORM && dst == PIPE_FORMAT_R8G8B8A8_UNORM) ||
          (src == PIPE_FORMAT_R8G8B8A8_UNORM && dst == PIPE_FORMAT_B8G8R8A8_UNORM);
}

static void
loong_cpu_array_blit_pixels(const struct pipe_blit_info *info,
                            uint8_t *dst, unsigned dst_stride,
                            const uint8_t *src, unsigned src_stride)
{
   const unsigned width = info->dst.box.width;
   const unsigned height = info->dst.box.height;
   if (width == info->src.box.width && height == info->src.box.height) {
      /* For this UNORM pair the RGBA byte representation is already one of
       * the endpoints, so the packer can write directly into the mapped
       * destination without an intermediate pixel or row. */
      if (info->src.format == PIPE_FORMAT_B8G8R8A8_UNORM &&
          info->dst.format == PIPE_FORMAT_R8G8B8A8_UNORM) {
         util_format_read_4ub(info->src.format, dst, dst_stride, src,
                              src_stride, 0, 0, width, height);
         return;
      }
      if (info->src.format == PIPE_FORMAT_R8G8B8A8_UNORM &&
          info->dst.format == PIPE_FORMAT_B8G8R8A8_UNORM) {
         util_format_write_4ub(info->dst.format, src, src_stride, dst,
                               dst_stride, 0, 0, width, height);
         return;
      }
      if (info->src.format == info->dst.format) {
         util_copy_rect(dst, info->dst.format, dst_stride, 0, 0,
                        width, height, src, src_stride, 0, 0);
         return;
      }
   }

   const unsigned src_width = info->src.box.width;
   const unsigned src_height = info->src.box.height;
   const unsigned block_size = info->src.format == info->dst.format
      ? util_format_get_blocksize(info->src.format) : 0;
   for (unsigned y = 0; y < height; ++y) {
      const unsigned src_y = loong_blit_scale_index(y, height, src_height);
      for (unsigned x = 0; x < width; ++x) {
         const unsigned src_x = loong_blit_scale_index(x, width, src_width);
         if (block_size) {
            memcpy(dst + (uint64_t)y * dst_stride + (uint64_t)x * block_size,
                   src + (uint64_t)src_y * src_stride + (uint64_t)src_x * block_size,
                   block_size);
         } else {
            uint8_t rgba[4];
            util_format_read_4ub(info->src.format, rgba, sizeof(rgba), src,
                                 src_stride, src_x, src_y, 1, 1);
            util_format_write_4ub(info->dst.format, rgba, sizeof(rgba), dst,
                                   dst_stride, x, y, 1, 1);
         }
      }
   }
}

static void
loong_cpu_array_blit(struct pipe_context *pctx,
                     const struct pipe_blit_info *info)
{
   if (info->render_condition_enable &&
       !loong_render_condition_active(pctx))
      return;

   struct pipe_transfer *src_transfer = NULL;
   const uint8_t *src = pctx->texture_map(
      pctx, info->src.resource, info->src.level, PIPE_MAP_READ,
      &info->src.box, &src_transfer);
   if (!src || !src_transfer) {
      if (LOONG_DBG(LOONG_DBG_DUMP_BLIT) || getenv("LOONG_DUMP_BLIT"))
         fprintf(stderr, "loong: cpu array blit: src map failed\n");
      return;
   }

   struct pipe_transfer *dst_transfer = NULL;
   uint8_t *dst = pctx->texture_map(
      pctx, info->dst.resource, info->dst.level,
      PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE, &info->dst.box,
      &dst_transfer);
   if (LOONG_DBG(LOONG_DBG_DUMP_BLIT) || getenv("LOONG_DUMP_BLIT"))
      fprintf(stderr,
              "loong: cpu array blit %dx%d at %d,%d -> %dx%d at %d,%d "
              "mapped src=%d dst=%d\n",
              info->src.box.width, info->src.box.height, info->src.box.x,
              info->src.box.y, info->dst.box.width, info->dst.box.height,
              info->dst.box.x, info->dst.box.y, src ? 1 : 0, dst ? 1 : 0);
   if (dst && dst_transfer) {
      loong_cpu_array_blit_pixels(info, dst, dst_transfer->stride,
                                  src, src_transfer->stride);
      pctx->texture_unmap(pctx, dst_transfer);
   }
   pctx->texture_unmap(pctx, src_transfer);
}

/* D16 surfaces live on the 4-byte Z24 carrier, so the GPU cannot sample or
 * render them through a 2-byte view (u_blitter picks R16-style views whose
 * addressing disagrees with the carrier storage).  Run Z16-involving blits
 * on the CPU through the transfer path, converting via float depth. */
/* Z32_FLOAT_S8X24_UINT blits run on the CPU transfer path: a DS pixel is
 * { float depth, X24S8 }, and the GPU blitter would have to sample the
 * combined depth carrier, while the tile2 readback and the transfer maps are
 * the primitives this driver already uses for depth.  The other side may be a
 * 4-byte Z24 carrier (S8_UINT_Z24_UNORM / X8Z24_UNORM: the window
 * depth-stencil surface, 24-bit depth in the high bits and the stencil in the
 * low byte) or a bare Z32_FLOAT; the aspects are converted through float depth
 * and a stencil byte, never as raw words. */
static bool
loong_z32f_s8_blit(struct pipe_context *pctx,
                   const struct pipe_blit_info *info)
{
   if (!info || !info->src.resource || !info->dst.resource ||
       !(info->mask & PIPE_MASK_ZS) || (info->mask & ~PIPE_MASK_ZS) ||
       info->filter != PIPE_TEX_FILTER_NEAREST ||
       info->alpha_blend || info->num_window_rectangles ||
       info->scissor_enable || info->swizzle_enable ||
       (info->src.resource->nr_samples > 1 &&
        info->src.resource->nr_samples != 4) ||
       (info->dst.resource->nr_samples > 1 &&
        info->dst.resource->nr_samples != 4) ||
       info->src.box.depth != 1 || info->dst.box.depth != 1 ||
       /* A window-framebuffer source arrives bottom-up: the box keeps its
        * unflipped top row in .y and a negative height.  A layered copy
        * carries its layer in box.z. */
       info->src.box.z < 0 || info->dst.box.z < 0 ||
       info->src.box.width <= 0 || info->src.box.height == 0 ||
       info->dst.box.width <= 0 || info->dst.box.height <= 0)
      return false;

   /* Decide by RESOURCE format: the declared blit format may be narrowed
    * to S8_UINT for stencil-only copies while the pixels stay 8 bytes. */
   const enum pipe_format sfmt = info->src.resource->format;
   const enum pipe_format dfmt = info->dst.resource->format;
   const bool src_ds = sfmt == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
   const bool dst_ds = dfmt == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
   /* The 4-byte Z24 carriers are depth sources/destinations too, and
    * S8_UINT_Z24_UNORM carries a stencil byte; the window depth-stencil
    * buffer is one of them, so glCopyTexImage2D into a float DS texture
    * arrives as S8_UINT_Z24_UNORM -> Z32_FLOAT_S8X24_UINT. */
   const bool src_z24 = sfmt == PIPE_FORMAT_S8_UINT_Z24_UNORM ||
                        sfmt == PIPE_FORMAT_X8Z24_UNORM;
   const bool dst_z24 = dfmt == PIPE_FORMAT_S8_UINT_Z24_UNORM ||
                        dfmt == PIPE_FORMAT_X8Z24_UNORM;
   const bool src_s8 = sfmt == PIPE_FORMAT_S8_UINT || src_ds ||
                       sfmt == PIPE_FORMAT_S8_UINT_Z24_UNORM;
   const bool dst_s8 = dfmt == PIPE_FORMAT_S8_UINT || dst_ds ||
                       dfmt == PIPE_FORMAT_S8_UINT_Z24_UNORM;
   const bool src_z = sfmt == PIPE_FORMAT_Z32_FLOAT || src_ds || src_z24;
   const bool dst_z = dfmt == PIPE_FORMAT_Z32_FLOAT || dst_ds || dst_z24;
   if (!(src_ds || dst_ds) ||
       ((info->mask & PIPE_MASK_Z) && !(src_z && dst_z)) ||
       ((info->mask & PIPE_MASK_S) && !(src_s8 && dst_s8)))
      return false;

   const bool flip_y = info->src.box.height < 0;
   const unsigned rows = (unsigned)info->dst.box.height;
   const unsigned src_rows = (unsigned)llabs((long long)info->src.box.height);
   const struct pipe_box src_box = {
      .x = info->src.box.x,
      .y = info->src.box.y + (flip_y ? info->src.box.height : 0),
      .z = info->src.box.z,
      .width = info->src.box.width,
      .height = (int)src_rows,
      .depth = 1,
   };

   /* Read the source box out before the destination map: a same-resource
    * blit (or a depth-stencil copy inside one attachment) cannot hold a read
    * map and a write map of the same BO, and the winsys refuses the second
    * one. */
   const unsigned sblock = util_format_get_blocksize(sfmt);
   uint8_t *src_copy =
      loong_read_box(pctx, info->src.resource, info->src.level, &src_box);
   if (!src_copy)
      return false;

   struct pipe_transfer *dst_t = NULL;
   /* The DS destination keeps its other aspect word, so read-modify-write
    * instead of discard. */
   uint8_t *dst = pctx->texture_map(
      pctx, info->dst.resource, info->dst.level,
      dst_ds ? (unsigned)(PIPE_MAP_READ | PIPE_MAP_WRITE)
             : (unsigned)(PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE),
      &info->dst.box, &dst_t);
   if (dst && dst_t) {
      const unsigned width = (unsigned)info->dst.box.width;
      const bool want_z = (info->mask & PIPE_MASK_Z) != 0;
      const bool want_s = (info->mask & PIPE_MASK_S) != 0;
      /* The aspects cannot travel as raw words between carriers: the Z24
       * formats keep the 24-bit depth in the HIGH bits of a 32-bit word
       * with the stencil in the low byte, while the 8-byte carrier holds a
       * float depth word plus an X24S8 word.  Let u_format own the
       * conversions; both packers write only their own aspect, so the
       * read-modify-write semantics of the DS destination survive. */
      const unsigned src_w = (unsigned)info->src.box.width;
      float *zsrc = want_z ? MALLOC(src_w * sizeof(float)) : NULL;
      uint8_t *ssrc8 = want_s ? MALLOC(src_w) : NULL;
      float *zrow = want_z ? MALLOC(width * sizeof(float)) : NULL;
      uint8_t *srow8 = want_s ? MALLOC(width) : NULL;
      if ((!want_z || (zrow && zsrc)) && (!want_s || (srow8 && ssrc8))) {
         for (unsigned y = 0; y < rows; ++y) {
            const unsigned sel_y =
               loong_blit_scale_index(y, rows, src_rows);
            const unsigned read_y = flip_y ? src_rows - 1 - sel_y : sel_y;
            const uint8_t *srow =
               src_copy + (size_t)read_y * (unsigned)info->src.box.width * sblock;
            uint8_t *drow = dst + (uint64_t)y * dst_t->stride;
            if (zrow) {
               util_format_unpack_z_float(sfmt, zsrc, srow, src_w);
               for (unsigned x = 0; x < width; ++x)
                  zrow[x] = zsrc[loong_blit_scale_index(x, width, src_w)];
               util_format_pack_z_float(dfmt, drow, zrow, width);
            }
            if (srow8) {
               util_format_unpack_s_8uint(sfmt, ssrc8, srow, src_w);
               for (unsigned x = 0; x < width; ++x)
                  srow8[x] = ssrc8[loong_blit_scale_index(x, width, src_w)];
               util_format_pack_s_8uint(dfmt, drow, srow8, width);
            }
         }
      }
      FREE(zsrc);
      FREE(ssrc8);
      FREE(zrow);
      FREE(srow8);
      pctx->texture_unmap(pctx, dst_t);
   }
   FREE(src_copy);
   return true;
}

static void
loong_z16_blit(struct pipe_context *pctx, const struct pipe_blit_info *info)
{
   if (!info || !info->src.resource || !info->dst.resource ||
       !(info->mask & PIPE_MASK_Z) || (info->mask & ~PIPE_MASK_Z) ||
       info->filter != PIPE_TEX_FILTER_NEAREST ||
       info->alpha_blend || info->num_window_rectangles ||
       info->scissor_enable || info->swizzle_enable ||
       /* The same 4x sample counts loong_depth_stencil_blit accepts: the
        * multi-sample transfer map resolves a 4x depth surface to sample 0
        * and expands a single sample into all four, which is the contract a
        * copy out of the multisampled window needs. */
       (info->src.resource->nr_samples > 1 &&
        info->src.resource->nr_samples != 4) ||
       (info->dst.resource->nr_samples > 1 &&
        info->dst.resource->nr_samples != 4) ||
       info->src.box.depth != info->dst.box.depth ||
       info->src.box.depth < 1 ||
       info->src.box.z < 0 || info->dst.box.z < 0 ||
       /* A window-framebuffer source arrives bottom-up (negative height,
        * unflipped top row in .y); a depth readback from the window has
        * exactly that shape. */
       info->src.box.width <= 0 || info->src.box.height == 0 ||
       info->dst.box.width <= 0 || info->dst.box.height <= 0)
      return;

   /* A layered depth readback arrives as one blit per level with
    * box.depth = the layer count: st_GetTexSubImage copies the whole Z16
    * level into a Z32_FLOAT staging through st_pbo_get_src_format, and that
    * staging is then read back.  Convert one layer per map instead, so the box
    * handed to the transfer is the depth-1 box the tile-2 decoder is built
    * for, and the layer rides box.z. */
   const unsigned layers = (unsigned)info->src.box.depth;
   const bool zs_dst = info->dst.format == PIPE_FORMAT_S8_UINT_Z24_UNORM;
   const bool flip_y = info->src.box.height < 0;
   const unsigned rows = (unsigned)info->dst.box.height;
   const unsigned w = rows > 0 ? (unsigned)info->dst.box.width : 0;
   const unsigned src_w = (unsigned)info->src.box.width;
   const unsigned src_rows =
      (unsigned)llabs((long long)info->src.box.height);
   float *src_row = (src_w && rows) ? MALLOC(src_w * sizeof(float)) : NULL;
   float *row = w ? MALLOC(w * sizeof(float)) : NULL;
   uint32_t *keep = zs_dst && w ? MALLOC(w * sizeof(uint32_t)) : NULL;
   for (unsigned z = 0; z < layers && row && src_row; ++z) {
      struct pipe_box src_box = info->src.box;
      struct pipe_box dst_box = info->dst.box;
      src_box.y += flip_y ? info->src.box.height : 0;
      src_box.height = (int)src_rows;
      src_box.z = info->src.box.z + z;
      src_box.depth = 1;
      dst_box.z = info->dst.box.z + z;
      dst_box.depth = 1;

      /* The same-resource shape - glBlitFramebuffer inside one FBO, or a
       * window copy whose source is the destination - must not hold a read
       * map and a write map of one BO at the same time: the winsys refuses
       * the writer, and the blit then silently copied nothing. */
      const unsigned src_block =
         util_format_get_blocksize(info->src.resource->format);
      uint8_t *src_copy = loong_read_box(pctx, info->src.resource,
                                         info->src.level, &src_box);
      if (!src_copy)
         continue;

      struct pipe_transfer *dst_t = NULL;
      uint8_t *dst = pctx->texture_map(
         pctx, info->dst.resource, info->dst.level,
         zs_dst ? (unsigned)(PIPE_MAP_READ | PIPE_MAP_WRITE)
                : (unsigned)(PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE),
         &dst_box, &dst_t);
      if (dst && dst_t) {
         for (unsigned y = 0; y < rows; ++y) {
            const unsigned sel_y =
               loong_blit_scale_index(y, rows, src_rows);
            const unsigned read_y = flip_y ? src_rows - 1 - sel_y : sel_y;
            uint8_t *dst_row = dst + (uint64_t)y * dst_t->stride;
            if (keep)
               memcpy(keep, dst_row, w * sizeof(uint32_t));
            util_format_unpack_z_float(
               info->src.format, src_row,
               src_copy + (size_t)read_y * src_w * src_block, src_w);
            for (unsigned x = 0; x < w; ++x)
               row[x] = src_row[loong_blit_scale_index(x, w, src_w)];
            util_format_pack_z_float(info->dst.format, dst_row, row, w);
            if (keep) {
               /* pack_z_float clobbers the stencil byte (bits 24..31 of
                * S8_UINT_Z24_UNORM); restore it from the pre-pack row. */
               uint32_t *words = (uint32_t *)dst_row;
               for (unsigned x = 0; x < w; ++x)
                  words[x] = (words[x] & UINT32_C(0x00ffffff)) |
                             (keep[x] & UINT32_C(0xff000000));
            }
         }
         pctx->texture_unmap(pctx, dst_t);
      } else if (dst_t) {
         pctx->texture_unmap(pctx, dst_t);
      }
      FREE(src_copy);
   }
   FREE(src_row);
   FREE(row);
   FREE(keep);
}

/* st decompresses a compressed texture for glGetTexImage with a blit, which
 * samples through the hardware RGTC/LATC decoder.  That decoder selects the
 * BC4 interpolator with an unsigned endpoint compare and interpolates in the
 * byte domain, so every signed RGTC/LATC readback returns the wrong ramp.
 * Decode such a blit on the CPU through util_format_translate instead: the
 * source blocks are read straight out of the resource and the destination is
 * written with its own packer. */
static bool
loong_compressed_blit(struct pipe_context *pctx,
                      const struct pipe_blit_info *info)
{
   if (!info || !info->src.resource || !info->dst.resource ||
       !util_format_is_compressed(info->src.format) ||
       util_format_is_compressed(info->dst.format) ||
       info->src.box.depth != 1 || info->dst.box.depth != 1 ||
       info->src.box.width != info->dst.box.width ||
       info->src.box.height != info->dst.box.height ||
       info->src.box.width <= 0 || info->src.box.height <= 0 ||
       info->src.box.x < 0 || info->src.box.y < 0 ||
       info->dst.box.x < 0 || info->dst.box.y < 0 ||
       !(info->mask & PIPE_MASK_RGBA) || (info->mask & ~PIPE_MASK_RGBA))
      return false;

   struct pipe_transfer *src_t = NULL;
   const uint8_t *src_map =
      pctx->texture_map(pctx, info->src.resource, info->src.level,
                        PIPE_MAP_READ, &info->src.box, &src_t);
   if (!src_map || !src_t) {
      if (src_t)
         pctx->texture_unmap(pctx, src_t);
      return false;
   }
   struct pipe_transfer *dst_t = NULL;
   uint8_t *dst_map = pctx->texture_map(
      pctx, info->dst.resource, info->dst.level,
      (unsigned)(PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE), &info->dst.box,
      &dst_t);
   if (!dst_map || !dst_t) {
      if (dst_t)
         pctx->texture_unmap(pctx, dst_t);
      pctx->texture_unmap(pctx, src_t);
      return false;
   }

   const bool ok = util_format_translate(
      info->dst.format, dst_map, dst_t->stride, 0, 0, info->src.format,
      src_map, src_t->stride, 0, 0, info->src.box.width,
      info->src.box.height);
   pctx->texture_unmap(pctx, dst_t);
   pctx->texture_unmap(pctx, src_t);
   return ok;
}

/* The sampled route needs a source the driver can build a sampler view for and
 * a destination the blitter can bind as a render target.  loong_create_sampler
 * _view() rejects a resource without PIPE_BIND_SAMPLER_VIEW (or a depth
 * resource, for the readback paths), and util_blitter_blit does not check the
 * view for NULL before it dereferences it -- a render-target-only RGBA8
 * texture is exactly such a source.  The copy path serves those blits exactly,
 * so they stay on it. */
bool
loong_blit_can_sample(const struct pipe_blit_info *info)
{
   return (info->src.resource->bind & PIPE_BIND_SAMPLER_VIEW) != 0 &&
          (info->dst.resource->bind & PIPE_BIND_RENDER_TARGET) != 0;
}

/* An exact 1:1 same-format RGBA8 blit is a byte move, not a per-pixel
 * resample: it must not run the CPU array blit's 4-byte-at-a-time loop.  The
 * predicate is deliberately narrower than loong_cpu_array_blit_supported():
 * scaling, format conversion, negative (flipped) source boxes, partial scissor
 * clipping and layered sources keep the per-pixel path, which therefore stays
 * the correctness oracle for this one.
 *
 * Two routes serve it, both byte-exact:
 *   - sampled GPU blit (util_blitter_blit), the default;
 *   - transfer/meta copy (loong_resource_copy_region), which detiles both
 *     sides through CPU mappings on every call.
 * sRGB is excluded from the sampled route on purpose -- the sampler linearises
 * an sRGB fetch and the render target re-encodes it, which is not guaranteed to
 * reproduce the stored 8-bit value, while the raw copy is byte-exact by
 * construction. */
bool
loong_exact_rgba8_copy(const struct pipe_blit_info *info)
{
   if (!info || !info->src.resource || !info->dst.resource)
      return false;
   if (info->src.resource->nr_samples > 1 ||
       info->dst.resource->nr_samples > 1 ||
       info->src.resource->target != PIPE_TEXTURE_2D ||
       info->dst.resource->target != PIPE_TEXTURE_2D)
      return false;
   if (info->src.format != info->dst.format ||
       !util_format_is_rgba8_variant(
          util_format_description(info->src.format)))
      return false;
   if (info->filter != PIPE_TEX_FILTER_NEAREST || info->mask != PIPE_MASK_RGBA ||
       info->alpha_blend || info->num_window_rectangles ||
       info->scissor_enable || info->sample0_only || info->swizzle_enable)
      return false;
   if (info->src.level > info->src.resource->last_level ||
       info->dst.level > info->dst.resource->last_level)
      return false;
   if (info->src.box.depth != 1 || info->dst.box.depth != 1 ||
       info->src.box.x < 0 || info->src.box.y < 0 ||
       info->dst.box.x < 0 || info->dst.box.y < 0 ||
       info->src.box.width <= 0 || info->src.box.height <= 0 ||
       info->src.box.width != info->dst.box.width ||
       info->src.box.height != info->dst.box.height)
      return false;
   /* Only claim the shape when one of the copy routes can actually serve it.
    * The CPU copy moves the resource's own texel words, so it is exact for
    * every format that reaches this predicate.  The GPU meta copy samples
    * through the texture unit, which is only guaranteed bit-exact for UNORM8,
    * so an sRGB pair keeps the per-pixel path rather than risk a
    * linearise/re-encode round trip. */
   if (loong_cpu_copy_supported(info->dst.resource, info->dst.level,
                                info->dst.box.x, info->dst.box.y,
                                info->dst.box.z, info->src.resource,
                                info->src.level, &info->src.box))
      return true;
   if (util_format_description(info->src.format)->colorspace ==
       UTIL_FORMAT_COLORSPACE_SRGB)
      return false;
   return loong_meta_copy_supported(info->dst.resource, info->dst.level,
                                    info->dst.box.x, info->dst.box.y,
                                    info->dst.box.z, info->src.resource,
                                    info->src.level, &info->src.box);
}

/* Convert a 24-bit fixed-point depth copy into a 32-bit float one.
 *
 * The 1:1 blit does the conversion in hardware with the wrong scale: the
 * 24-bit value arrives shifted right by two bits on the way into the D32F
 * face (0.75 * 2^24 = 0xC00000 -> 0x300000 = 0.1875).  The window's own depth
 * clear and readback are bit exact, so only the carrier change is wrong, and
 * this path does it with the correct divisor.
 *
 * Only the pair this needs is accepted; everything else keeps the generic
 * path.  LOONG_DBG_COPY prints the first source words, which tells a wrong
 * source mapping (words == 0) apart from a wrong scale (words == 0xC00000).
 */
static bool
loong_depth24_to_float_blit(struct pipe_context *pctx,
                            const struct pipe_blit_info *info)
{
   if (!info || !info->src.resource || !info->dst.resource)
      return false;
   const bool src24 = info->src.format == PIPE_FORMAT_S8_UINT_Z24_UNORM ||
                      info->src.format == PIPE_FORMAT_X8Z24_UNORM ||
                      info->src.format == PIPE_FORMAT_Z24_UNORM_S8_UINT;
   const bool dst32f = info->dst.format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT ||
                       info->dst.format == PIPE_FORMAT_Z32_FLOAT;
   if (!src24 || !dst32f || info->src.format == info->dst.format)
      return false;
   if (!(info->mask & PIPE_MASK_Z) ||
       (info->mask & ~(PIPE_MASK_Z | PIPE_MASK_S)) != 0)
      return false;
   /* A multisampled depth source is a legal glCopyTexImage2D source: GL
    * resolves it.  The transfer map of an MSAA depth resource hands over
    * sample 0 of each texel, which is the sample the resolve picks. */
   if (info->src.resource->nr_samples > 4 ||
       info->dst.resource->nr_samples > 1 ||
       info->src.box.depth != 1 || info->dst.box.depth != 1 ||
       info->filter != PIPE_TEX_FILTER_NEAREST || info->alpha_blend ||
       info->num_window_rectangles || info->scissor_enable ||
       info->src.resource->target == PIPE_TEXTURE_3D ||
       info->dst.resource->target == PIPE_TEXTURE_3D ||
       info->src.resource->target == PIPE_BUFFER ||
       info->dst.resource->target == PIPE_BUFFER)
      return false;

   const bool flip_y = info->src.box.height < 0;
   const unsigned height = flip_y ? (unsigned)-info->src.box.height
                                  : (unsigned)info->src.box.height;
   const unsigned width = (unsigned)info->src.box.width;
   if (!height || info->src.box.width <= 0 ||
       (unsigned)info->dst.box.width != width ||
       (unsigned)info->dst.box.height != height)
      return false;

   struct pipe_box src_box = info->src.box;

   if (flip_y) {
      /* A flipped box names its bottom row and extends upwards, so the covered
       * rows are [y + height, y); the first mapped row is y + height.  Adding
       * one would map past the region, and past the resource for a box that
       * covers the whole image. */
      src_box.y = info->src.box.y + info->src.box.height;
      src_box.height = (int)height;
   }
   const struct pipe_box dst_box = {
      .x = info->dst.box.x,
      .y = info->dst.box.y,
      .z = info->dst.box.z,
      .width = info->dst.box.width,
      .height = info->dst.box.height,
      .depth = 1,
   };
   struct pipe_transfer *src_transfer = NULL;
   const uint8_t *src = pctx->texture_map(pctx, info->src.resource,
                                          info->src.level, PIPE_MAP_READ,
                                          &src_box, &src_transfer);
   unsigned src_x0 = 0, src_y0 = 0;
   bool whole_level = false;

   if (!src || !src_transfer) {
      /* The window's depth only linearises as a whole level, so retry with the
       * level and index the rectangle by hand. */
      if (src_transfer)
         pctx->texture_unmap(pctx, src_transfer);
      const struct pipe_box level_box = {
         .x = 0,
         .y = 0,
         .z = src_box.z,
         .width = (int)u_minify(info->src.resource->width0, info->src.level),
         .height = (int)u_minify(info->src.resource->height0, info->src.level),
         .depth = 1,
      };
      src = pctx->texture_map(pctx, info->src.resource, info->src.level,
                              PIPE_MAP_READ, &level_box, &src_transfer);
      if (src && src_transfer) {
         src_x0 = (unsigned)src_box.x;
         src_y0 = (unsigned)src_box.y;
         whole_level = true;
      }
   }
   if (!src || !src_transfer) {
      if (src_transfer)
         pctx->texture_unmap(pctx, src_transfer);
      return false;
   }
   if (getenv("LOONG_DBG_COPY")) {
      const unsigned row = src_y0 + (flip_y ? height - 1 : 0);
      const uint32_t *first = (const uint32_t *)(src +
                                                 (uint64_t)row *
                                                    src_transfer->stride +
                                                 (uint64_t)src_x0 * 4u);
      fprintf(stderr,
              "loong: depth-convert %s -> %s %ux%u whole=%u img=%ux%u "
              "stride=%u x0=%u y0=%u words=%08x %08x %08x %08x\n",
              util_format_short_name(info->src.format),
              util_format_short_name(info->dst.format), width, height,
              whole_level, info->src.resource->width0,
              info->src.resource->height0, src_transfer->stride, src_x0, src_y0,
              first[0], first[1], first[2], first[3]);
   }
   struct pipe_transfer *dst_transfer = NULL;
   uint8_t *dst = pctx->texture_map(pctx, info->dst.resource, info->dst.level,
                                    PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE,
                                    &dst_box, &dst_transfer);
   bool done = false;

   if (dst && dst_transfer) {
      /* Walk carrier pixels: Z32_FLOAT_S8X24 is stored on the 4-byte Z32_FLOAT
       * carrier, so its 8-byte exposed size must not be used as the step. */
      const unsigned src_texel =
         util_format_get_blocksize(loong_storage_format(info->src.format));
      const unsigned dst_texel =
         util_format_get_blocksize(loong_storage_format(info->dst.format));

      done = src_texel == 4u && dst_texel >= 4u;
      for (unsigned y = 0; done && y < height; ++y) {
         const unsigned src_row = src_y0 + (flip_y ? height - 1 - y : y);
         const uint8_t *s = src + (uint64_t)src_row * src_transfer->stride +
                            (uint64_t)src_x0 * src_texel;
         uint8_t *d = dst + (uint64_t)y * dst_transfer->stride;
         for (unsigned x = 0; x < width; ++x) {
            uint32_t word;
            memcpy(&word, s + (uint64_t)x * src_texel, sizeof(word));
            const float depth = (float)((word >> 8) & 0xffffffu) / 16777215.0f;
            memcpy(d + (uint64_t)x * dst_texel, &depth, sizeof(depth));
         }
      }
   }
   if (dst_transfer)
      pctx->texture_unmap(pctx, dst_transfer);
   pctx->texture_unmap(pctx, src_transfer);
   return done;
}

static void
loong_blit_inner(struct pipe_context *pctx, const struct pipe_blit_info *info)
{
   struct loong_context *ctx = loong_context(pctx);
   /* An application blit flagged conditional (glBlitFramebuffer sets
    * render_condition_enable from the screen capability) is discarded as a
    * whole when the predicate is false.  The blitter's meta-draws are exempt
    * from the condition (see loong_context.h meta_draw_depth), so the flag has
    * to be honoured here. */
   if ((LOONG_DBG(LOONG_DBG_DUMP_BLIT) || getenv("LOONG_DUMP_BLIT")))
      fprintf(stderr,
              "loong: blit enter t=%lld.%06ld src=%p target=%u fmt=%s box=%d,%d,%d %ux%ux%u "
              "-> dst=%p target=%u fmt=%s box=%d,%d,%d %ux%u mask=%#x "
              "sva=%llx/%llu dva=%llx/%llu\n",
              (long long)(os_time_get_nano() / 1000000000LL),
              (long)((os_time_get_nano() / 1000LL) % 1000000LL),
              info ? (void *)info->src.resource : NULL,
              info ? (unsigned)info->src.resource->target : 0u,
              info ? util_format_short_name(info->src.format) : "-",
              info ? info->src.box.x : 0, info ? info->src.box.y : 0,
              info ? info->src.box.z : 0, info ? info->src.box.width : 0,
              info ? info->src.box.height : 0, info ? info->src.box.depth : 0,
              info ? (void *)info->dst.resource : NULL,
              info ? (unsigned)info->dst.resource->target : 0u,
              info ? util_format_short_name(info->dst.format) : "-",
              info ? info->dst.box.x : 0, info ? info->dst.box.y : 0,
              info ? info->dst.box.z : 0, info ? info->dst.box.width : 0,
              info ? info->dst.box.height : 0, info ? info->mask : 0u,
              info && info->src.resource
                 ? (unsigned long long)loong_resource(info->src.resource)
                      ->gpu_address : 0ull,
              info && info->src.resource
                 ? (unsigned long long)loong_resource(info->src.resource)
                      ->alloc_size
                 : 0ull,
              info && info->dst.resource
                 ? (unsigned long long)loong_resource(info->dst.resource)
                      ->gpu_address : 0ull,
              info && info->dst.resource
                 ? (unsigned long long)loong_resource(info->dst.resource)
                      ->alloc_size
                 : 0ull);
   /* LOONG_BLIT_FLUSH=1: a blit starts its own submission.
    *
    * Two blits in one submission can read uninitialised staging memory back
    * through their per-level readbacks and fault the GPU; with this switch a
    * blit never shares a submission with anything. */
   {
      static int blit_flush = -1;

      if (blit_flush < 0)
         blit_flush = getenv("LOONG_BLIT_FLUSH") != NULL;
      if (blit_flush && loong_batch_has_pending(ctx) &&
          !loong_batch_flush(ctx))
         return;
   }
   if (info && info->render_condition_enable &&
       !loong_render_condition_active(pctx))
      return;
   if (info && info->src.resource && info->dst.resource &&
       info->src.format == info->src.resource->format &&
       info->dst.format == info->dst.resource->format &&
       !info->alpha_blend && !info->scissor_enable && !info->swizzle_enable &&
       !info->num_window_rectangles && info->mask == PIPE_MASK_RGBA &&
       info->filter == PIPE_TEX_FILTER_NEAREST &&
       info->src.box.width == info->dst.box.width &&
       info->src.box.height == info->dst.box.height && info->dst.box.depth == 1 &&
       loong_bpipe_copy_rect(ctx, info->dst.resource, info->dst.level,
                             info->dst.box.x, info->dst.box.y, info->dst.box.z,
                             info->src.resource, info->src.level, &info->src.box))
      return;
   if (loong_compressed_blit(pctx, info))
      return;
   if (loong_depth24_to_float_blit(pctx, info))
      return;
   if ((LOONG_DBG(LOONG_DBG_DUMP_BLIT) || getenv("LOONG_DUMP_BLIT")) && info) {
      fprintf(stderr,
              "  cpu_array=%u srcfmt=%s dstfmt=%s\n",
              loong_cpu_array_blit_supported(info),
              util_format_short_name(info->src.format),
              util_format_short_name(info->dst.format));
   }
   if (LOONG_DBG(LOONG_DBG_DUMP_BLIT) || getenv("LOONG_DUMP_BLIT"))
      fprintf(stderr,
              "loong: dst resource %ux%u level=%u..%u box=%d,%d %ux%u | "
              "src resource %ux%u\n",
              info->dst.resource->width0, info->dst.resource->height0,
              info->dst.level, info->dst.resource->last_level,
              info->dst.box.x, info->dst.box.y, info->dst.box.width,
              info->dst.box.height, info->src.resource->width0,
              info->src.resource->height0);
   if (LOONG_DBG(LOONG_DBG_DUMP_BLIT) || getenv("LOONG_DUMP_BLIT"))
      fprintf(stderr,
              "loong: blit route exact=%d exact_cpu=%d exact_meta=%d "
              "can_sample=%d blitter_ok=%d scissor_en=%d sample0=%d swizzle=%d"
              " mask=%#x samples=%u->%u\n",
              (int)loong_exact_rgba8_copy(info),
              (int)loong_cpu_copy_supported(
                 info->dst.resource, info->dst.level, info->dst.box.x,
                 info->dst.box.y, info->dst.box.z, info->src.resource,
                 info->src.level, &info->src.box),
              (int)loong_meta_copy_supported(
                 info->dst.resource, info->dst.level, info->dst.box.x,
                 info->dst.box.y, info->dst.box.z, info->src.resource,
                 info->src.level, &info->src.box),
              (int)loong_blit_can_sample(info),
              (int)util_blitter_is_blit_supported(ctx->blitter, info),
              (int)info->scissor_enable, (int)info->sample0_only,
              (int)info->swizzle_enable, info->mask,
              (unsigned)info->src.resource->nr_samples,
              (unsigned)info->dst.resource->nr_samples);
   if (loong_exact_rgba8_copy(info)) {
      if (info->render_condition_enable &&
          !loong_render_condition_active(pctx))
         return;
      /* The sampled route is the default: the copy path detiles both sides
       * through CPU mappings on every call.  LOONG_BLIT_GPU_COPY=0 forces the
       * copy path instead.  sRGB is refused: the sampler linearises an sRGB
       * fetch and the render target re-encodes it, which is not guaranteed to
       * reproduce the stored 8-bit value, while the raw copy is byte-exact by
       * construction. */
      const struct util_format_description *desc =
         util_format_description(info->src.format);
      if (LOONG_DBG(LOONG_DBG_DUMP_BLIT) || getenv("LOONG_DUMP_BLIT"))
         fprintf(stderr,
                 "loong: exact copy dst=%dx%d at %d,%d can_sample=%d "
                 "blitter_supported=%d\n",
                 info->dst.box.width, info->dst.box.height, info->dst.box.x,
                 info->dst.box.y, loong_blit_can_sample(info),
                 util_blitter_is_blit_supported(ctx->blitter, info));
      if (LOONG_DBG_VALUE(blit_gpu_copy, 1) &&
          desc->colorspace != UTIL_FORMAT_COLORSPACE_SRGB &&
          loong_blit_can_sample(info) &&
          util_blitter_is_blit_supported(ctx->blitter, info)) {
         loong_blitter_save(ctx);
         ctx->meta_draw_depth++;
         util_blitter_blit(ctx->blitter, info, NULL);
         ctx->meta_draw_depth--;
         return;
      }
      loong_resource_copy_region(pctx, info->dst.resource, info->dst.level,
                                 info->dst.box.x, info->dst.box.y,
                                 info->dst.box.z, info->src.resource,
                                 info->src.level, &info->src.box);
      return;
   }
   /* GL texture uploads with a different channel order arrive as a linear
    * staging texture. Let the texture unit and color export apply their
    * format swizzles during the copy into the destination. */
   if (info->src.resource->usage == PIPE_USAGE_STAGING &&
       info->src.resource->target == PIPE_TEXTURE_2D &&
       !loong_resource(info->src.resource)->tiled &&
       loong_resource(info->src.resource)->bo != loong_resource(info->dst.resource)->bo &&
       info->src.resource->format == info->src.format &&
       info->dst.resource->format == info->dst.format &&
       loong_blit_bgra_rgba(info->src.format, info->dst.format) &&
       info->src.box.width == info->dst.box.width &&
       info->src.box.height == info->dst.box.height &&
       info->mask == PIPE_MASK_RGBA && !info->scissor_enable &&
       !info->swizzle_enable && !info->sample0_only &&
       loong_cpu_array_blit_supported(info) &&
       loong_blit_can_sample(info) &&
       util_blitter_is_blit_supported(ctx->blitter, info)) {
      loong_blitter_save(ctx);
      ctx->meta_draw_depth++;
      util_blitter_blit(ctx->blitter, info, NULL);
      ctx->meta_draw_depth--;
      return;
   }
   /* The array path maps both sides at once; when they are the same buffer
    * object the CPU lease refuses the second map, so the copy keeps the old
    * destination contents.  Fall through to the blitter, which names each
    * side's level. */
   if (loong_cpu_array_blit_supported(info) &&
       info->src.resource != info->dst.resource) {
      const int64_t fallback_start = os_time_get_nano();
      loong_cpu_array_blit(pctx, info);
      loong_fallback_note(ctx, LOONG_FALLBACK_ARRAY_BLIT,
                          (uint64_t)info->dst.box.width *
                             (uint64_t)info->dst.box.height *
                             (uint64_t)MAX2(info->dst.box.depth, 1u),
                          fallback_start);
      return;
   }
   if ((LOONG_DBG(LOONG_DBG_DUMP_BLIT) || getenv("LOONG_DUMP_BLIT")) && info) {
      fprintf(stderr,
              "loong: blit src=%p target=%u box=%d,%d,%d %ux%ux%u dst target=%u box=%d,%d,%d %ux%u\n",
              info->src.resource, info->src.resource->target, info->src.box.x,
              info->src.box.y, info->src.box.z, info->src.box.width,
              info->src.box.height, info->src.box.depth,
              info->dst.resource->target, info->dst.box.x, info->dst.box.y,
              info->dst.box.z, info->dst.box.width, info->dst.box.height);
   }
   const bool multisample =
      info && info->src.resource && info->dst.resource &&
      (info->src.resource->nr_samples > 1 ||
       info->dst.resource->nr_samples > 1);
   if ((LOONG_DBG(LOONG_DBG_DUMP_BLIT) || getenv("LOONG_DUMP_BLIT")) && info)
      fprintf(stderr, "  samples src=%u dst=%u multi=%u\n",
              info->src.resource->nr_samples, info->dst.resource->nr_samples,
              multisample);
   /* Multisample resolves always run on the GPU through util_blitter's
    * txf_ms path.  The colour export slot makes the hardware write the
    * canonical 4x layout, so the texture unit reads every sample from the right
    * pixel. */
   if (multisample && (LOONG_DBG(LOONG_DBG_DUMP_BLIT) || getenv("LOONG_DUMP_BLIT")))
      fprintf(stderr, "  4x resolve via util_blitter txf_ms\n");
   if (info && (info->mask & PIPE_MASK_ZS) &&
       !(info->mask & ~PIPE_MASK_ZS) &&
       ((info->src.resource &&
         info->src.resource->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) ||
        (info->dst.resource &&
         info->dst.resource->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT))) {
      if (loong_z32f_s8_blit(pctx, info))
         return;
      /* The CPU path rejected the request: the GPU cannot sample the combined
       * carrier, so drop the blit rather than read zeros through it. */
      if ((LOONG_DBG(LOONG_DBG_DUMP_BLIT) || getenv("LOONG_DUMP_BLIT")))
         fprintf(stderr,
                 "loong: z32f_s8 blit rejected mask=%u src=%s dst=%s\n",
                 info->mask, util_format_short_name(info->src.format),
                 util_format_short_name(info->dst.format));
      return;
   }
   if (info && (info->src.format == PIPE_FORMAT_Z16_UNORM ||
                info->dst.format == PIPE_FORMAT_Z16_UNORM)) {
      loong_z16_blit(pctx, info);
      return;
   }
   const bool z24_pair =
      info && ((info->src.format == PIPE_FORMAT_X8Z24_UNORM &&
                info->dst.format == PIPE_FORMAT_S8_UINT_Z24_UNORM) ||
               (info->src.format == PIPE_FORMAT_S8_UINT_Z24_UNORM &&
                info->dst.format == PIPE_FORMAT_X8Z24_UNORM));
   if (info && (info->src.format == info->dst.format || z24_pair) &&
       (info->src.format == PIPE_FORMAT_X8Z24_UNORM ||
        info->src.format == PIPE_FORMAT_S8_UINT_Z24_UNORM) &&
       (info->mask & PIPE_MASK_ZS)) {
      loong_depth_stencil_blit(pctx, info);
      return;
   }
   const bool simple_shape =
      info && info->src.resource && info->dst.resource &&
      info->src.resource->nr_samples <= 1 &&
      info->dst.resource->nr_samples <= 1 &&
      info->src.resource->target == PIPE_TEXTURE_2D &&
      info->dst.resource->target == PIPE_TEXTURE_2D &&
      info->filter == PIPE_TEX_FILTER_NEAREST &&
      (info->mask & PIPE_MASK_RGBA) && !(info->mask & ~PIPE_MASK_RGBA) &&
      !info->alpha_blend && !info->num_window_rectangles &&
      !info->scissor_enable && !info->sample0_only &&
      info->src.level <= info->src.resource->last_level &&
      info->dst.level <= info->dst.resource->last_level &&
      info->src.box.depth == 1 && info->dst.box.depth == 1 &&
      info->src.box.x >= 0 && info->src.box.y >= 0 &&
      info->dst.box.x >= 0 && info->dst.box.y >= 0 &&
      info->src.box.width == info->dst.box.width &&
      info->src.box.height == info->dst.box.height;
   /* An integer destination cannot go through util_blitter: its texfetch
    * fragment shaders always declare the COLOR output as float (TGSI output
    * declarations carry no type, and tgsi_to_nir models every untyped
    * output as a float vec4), so the LG200 export-type check rejects the
    * whole draw and the destination silently keeps its stale contents.  st
    * hands an uploaded image to a staging resource and copies it in with
    * pipe->blit, after which the sampler reads zeros.  A one-to-one copy runs
    * on the transfer path instead, which moves the words the format itself
    * describes. */
   const bool simple_integer_copy =
      simple_shape && info->src.format != info->dst.format &&
      util_format_is_pure_integer(info->src.format) &&
      util_format_is_pure_integer(info->dst.format) &&
      loong_cpu_copy_supported(info->dst.resource, info->dst.level,
                               info->dst.box.x, info->dst.box.y,
                               info->dst.box.z, info->src.resource,
                               info->src.level, &info->src.box);
   if ((LOONG_DBG(LOONG_DBG_DUMP_BLIT) || getenv("LOONG_DUMP_BLIT")) && info)
      fprintf(stderr, "  integer_copy=%u\n", simple_integer_copy);
   /* A packed 16-bit colour blit cannot go through util_blitter:
    * is_format_supported keeps PIPE_FORMAT_B5G5R5A1_UNORM out of the sampler
    * set (it must not become an st fallback for the legacy GL_RGB5/GL_R3_G3_B2
    * rows), so the blitter's support check rejects it and the copy would be
    * dropped.  A one-to-one copy runs on the transfer path, which already
    * converts the RGBA8 tile-2 carrier. */
   /* B5G5R5A1_UNORM is kept out of the sampler set on purpose (see
    * loong_resource_is_format_supported: as a sampler it hijacks the legacy
    * GL_RGB5 / GL_R3_G3_B2 fallback rows), so util_blitter cannot fetch it and
    * every blit whose source is that carrier would be dropped outright.  The
    * transfer path converts it exactly (util_format_translate), so route the
    * whole carrier there and let loong_cpu_copy_supported decide.  This is what
    * st_CopyTexSubImage() hands glCopyTexImage2D() when the read source is a
    * GL_RGB5_A1 renderbuffer: the destination may be any of GL_RGB5_A1,
    * GL_RGB565, GL_RGBA4, ... and may be a cube face, whose layer dst.box.z
    * carries.  The transfer maps address a cube face exactly like a 2D image.
    * Hence a shape test that accepts the layered destination for this carrier
    * only. */
   const bool packed_shape =
      info && info->src.resource && info->dst.resource &&
      info->src.resource->nr_samples <= 1 &&
      info->dst.resource->nr_samples <= 1 &&
      info->src.resource->target == PIPE_TEXTURE_2D &&
      info->filter == PIPE_TEX_FILTER_NEAREST &&
      (info->mask & PIPE_MASK_RGBA) && !(info->mask & ~PIPE_MASK_RGBA) &&
      !info->alpha_blend && !info->num_window_rectangles &&
      !info->scissor_enable && !info->sample0_only &&
      info->src.level <= info->src.resource->last_level &&
      info->dst.level <= info->dst.resource->last_level &&
      info->src.box.depth == 1 && info->dst.box.depth == 1 &&
      info->src.box.x >= 0 && info->src.box.y >= 0 &&
      info->dst.box.x >= 0 && info->dst.box.y >= 0 &&
      info->src.box.width == info->dst.box.width &&
      info->src.box.height == info->dst.box.height;
   const bool simple_packed_copy =
      packed_shape && info->src.format == PIPE_FORMAT_B5G5R5A1_UNORM &&
      loong_cpu_copy_supported(info->dst.resource, info->dst.level,
                               info->dst.box.x, info->dst.box.y,
                               info->dst.box.z, info->src.resource,
                               info->src.level, &info->src.box);
   if (simple_integer_copy || simple_packed_copy) {
      if (info->render_condition_enable &&
          !loong_render_condition_active(pctx))
         return;
      loong_resource_copy_region(pctx, info->dst.resource, info->dst.level,
                                 info->dst.box.x, info->dst.box.y,
                                 info->dst.box.z, info->src.resource,
                                 info->src.level, &info->src.box);
      return;
   }
   if (!info || !util_blitter_is_blit_supported(ctx->blitter, info)) {
      if ((LOONG_DBG(LOONG_DBG_DUMP_BLIT) || getenv("LOONG_DUMP_BLIT")) && info)
         fprintf(stderr,
                 "loong: blit unsupported mask=%u srcfmt=%s dstfmt=%s\n",
                 info->mask, util_format_short_name(info->src.format),
                 util_format_short_name(info->dst.format));
      return;
   }
   loong_blitter_save(ctx);
   ctx->meta_draw_depth++;
   util_blitter_blit(ctx->blitter, info, NULL);
   ctx->meta_draw_depth--;
}

/* LOONG_BLIT_FLUSH=1: a blit owns its submission, both ways.
 *
 * Flushing only on entry is not enough: the blitter's draw then opens the next
 * submission and the *client's* next draw rides behind it, so the pairing just
 * flips.  A blitter draw and a client draw must never share a submission. */
static void
loong_blit(struct pipe_context *pctx, const struct pipe_blit_info *info)
{
   struct loong_context *ctx = loong_context(pctx);
   static int blit_flush = -1;

   if (blit_flush < 0)
      blit_flush = getenv("LOONG_BLIT_FLUSH") != NULL;
   if (blit_flush && loong_batch_has_pending(ctx) &&
       !loong_batch_flush(ctx))
      return;
   loong_blit_inner(pctx, info);
   if (blit_flush && loong_batch_has_pending(ctx) &&
       !loong_batch_flush(ctx))
      return;
}

static bool
loong_mipmap_supported(struct pipe_context *pctx, struct pipe_resource *tex,
                       enum pipe_format format, unsigned base_level,
                       unsigned last_level, unsigned first_layer,
                       unsigned last_layer)
{
   struct loong_format_info format_info;
   if (!tex || base_level >= last_level || last_level > tex->last_level ||
       tex->nr_samples > 1 || tex->nr_storage_samples > 1 ||
       !(tex->bind & PIPE_BIND_SAMPLER_VIEW) ||
       !(tex->bind & PIPE_BIND_RENDER_TARGET) ||
       !loong_resource_view_format_compatible(tex->format, format) ||
       !loong_resource_get_format_info(format, &format_info) ||
       !format_info.color || !format_info.sampled ||
       !loong_resource_is_format_supported(
          format, tex->target, tex->nr_samples, tex->nr_storage_samples,
          PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET))
      return false;

   if (tex->target == PIPE_TEXTURE_3D) {
      if (first_layer ||
          last_layer + 1 != u_minify(tex->depth0, base_level))
         return false;
   } else if (tex->target == PIPE_TEXTURE_1D_ARRAY ||
              tex->target == PIPE_TEXTURE_2D_ARRAY ||
              tex->target == PIPE_TEXTURE_CUBE) {
      if (first_layer || last_layer + 1 != tex->array_size)
         return false;
   } else if ((tex->target != PIPE_TEXTURE_1D &&
               tex->target != PIPE_TEXTURE_2D) ||
              first_layer || last_layer) {
      return false;
   }

   for (unsigned src_level = base_level; src_level < last_level; ++src_level) {
      struct pipe_sampler_view view_template = {
         .format = format,
         .target = tex->target,
         .swizzle_r = PIPE_SWIZZLE_X,
         .swizzle_g = PIPE_SWIZZLE_Y,
         .swizzle_b = PIPE_SWIZZLE_Z,
         .swizzle_a = PIPE_SWIZZLE_W,
         .u.tex = {
            .first_level = src_level,
            .last_level = src_level,
            .last_layer = tex->target == PIPE_TEXTURE_3D
                             ? u_minify(tex->depth0, src_level) - 1
                             : (tex->target == PIPE_TEXTURE_1D_ARRAY ||
                                tex->target == PIPE_TEXTURE_2D_ARRAY ||
                                tex->target == PIPE_TEXTURE_CUBE)
                                  ? tex->array_size - 1 : 0,
         },
      };
      struct pipe_sampler_view *view =
         pctx->create_sampler_view(pctx, tex, &view_template);
      if (!view)
         return false;
      pipe_sampler_view_reference(&view, NULL);

      const unsigned dst_level = src_level + 1;
      const unsigned dst_layers = tex->target == PIPE_TEXTURE_3D
                                     ? u_minify(tex->depth0, dst_level)
                                     : (tex->target == PIPE_TEXTURE_1D_ARRAY ||
                                        tex->target == PIPE_TEXTURE_2D_ARRAY ||
                                        tex->target == PIPE_TEXTURE_CUBE)
                                          ? tex->array_size : 1;
      for (unsigned layer = 0; layer < dst_layers; ++layer) {
         const struct pipe_framebuffer_state framebuffer = {
            .width = u_minify(tex->width0, dst_level),
            .height = u_minify(tex->height0, dst_level),
            .nr_cbufs = 1,
            .cbufs[0] = {
               .format = format,
               .level = dst_level,
               .first_layer = layer,
               .last_layer = layer,
               .texture = tex,
            },
         };
         if (!loong_framebuffer_state_supported(&framebuffer))
            return false;
      }
   }
   return true;
}

/* CPU box-filter mipmap generation for the depth/stencil carriers: the
 * blitter path would have to render into a depth surface bound as a color
 * target, which the draw contract rejects, and util_gen_mipmap's rejected
 * draws leave stale levels.  The transfer maps handle tile-2 detile/retile;
 * GL leaves generated stencil content undefined, so the X24S8 word is
 * zeroed. */
static bool
loong_generate_mipmap_depth(struct pipe_context *pctx,
                            struct pipe_resource *tex, unsigned base_level,
                            unsigned last_level, unsigned first_layer,
                            unsigned last_layer)
{
   const enum pipe_format fmt = tex->format;
   if (tex->target != PIPE_TEXTURE_2D && tex->target != PIPE_TEXTURE_RECT)
      return false;
   const bool f32 = fmt == PIPE_FORMAT_Z32_FLOAT ||
                    fmt == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
   const bool u16 = fmt == PIPE_FORMAT_Z16_UNORM;
   const bool z24 = fmt == PIPE_FORMAT_X8Z24_UNORM ||
                    fmt == PIPE_FORMAT_S8_UINT_Z24_UNORM;
   if (!f32 && !u16 && !z24)
      return false;
   const unsigned block = util_format_get_blocksize(fmt);
   /* X8Z24/S8Z24 keep the 24-bit unorm depth in the high bits (the low
    * byte carries X or stencil, matching the 0xffffff00 clear mask). */
   const uint32_t z24_mask = UINT32_C(0xffffff00);

   for (unsigned layer = first_layer; layer <= last_layer; ++layer) {
      for (unsigned level = base_level + 1; level <= last_level; ++level) {
         struct pipe_box src_box, dst_box;
         u_box_3d(0, 0, layer, u_minify(tex->width0, level - 1),
                  u_minify(tex->height0, level - 1), 1, &src_box);
         u_box_3d(0, 0, layer, u_minify(tex->width0, level),
                  u_minify(tex->height0, level), 1, &dst_box);
         /* Source level first, then release the map: level N-1 and level N
          * are the same BO, and a write map is refused while a read map of
          * that BO is live, so holding both maps copied nothing. */
         uint8_t *src_copy = loong_read_box(pctx, tex, level - 1, &src_box);
         if (!src_copy)
            return false;
         struct pipe_transfer *dst_t = NULL;
         uint8_t *dst = pctx->texture_map(
            pctx, tex, level,
            (unsigned)(PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE),
            &dst_box, &dst_t);
         if (!dst || !dst_t) {
            if (dst_t)
               pctx->texture_unmap(pctx, dst_t);
            FREE(src_copy);
            return false;
         }
         const unsigned sw = dst_box.width, sh = dst_box.height;
         const unsigned ssw = src_box.width, ssh = src_box.height;
         for (unsigned y = 0; y < sh; ++y) {
            const unsigned sy0 = MIN2(2 * y, ssh - 1);
            const unsigned sy1 = MIN2(2 * y + 1, ssh - 1);
            const uint8_t *srow0 = src_copy + (size_t)sy0 * ssw * block;
            const uint8_t *srow1 = src_copy + (size_t)sy1 * ssw * block;
            uint8_t *drow = dst + (uint64_t)y * dst_t->stride;
            for (unsigned x = 0; x < sw; ++x) {
               const unsigned sx0 = MIN2(2 * x, ssw - 1);
               const unsigned sx1 = MIN2(2 * x + 1, ssw - 1);
               if (f32) {
                  const uint32_t *p[4] = {
                     (const uint32_t *)(srow0 + (size_t)sx0 * block),
                     (const uint32_t *)(srow0 + (size_t)sx1 * block),
                     (const uint32_t *)(srow1 + (size_t)sx0 * block),
                     (const uint32_t *)(srow1 + (size_t)sx1 * block),
                  };
                  float sum = uif(p[0][0]) + uif(p[1][0]) +
                              uif(p[2][0]) + uif(p[3][0]);
                  float avg = sum * 0.25f;
                  uint32_t out[2] = { *(uint32_t *)(void *)&avg, 0 };
                  memcpy(drow + (size_t)x * block, out, block);
               } else if (u16) {
                  const uint16_t *p[4] = {
                     (const uint16_t *)(srow0 + (size_t)sx0 * block),
                     (const uint16_t *)(srow0 + (size_t)sx1 * block),
                     (const uint16_t *)(srow1 + (size_t)sx0 * block),
                     (const uint16_t *)(srow1 + (size_t)sx1 * block),
                  };
                  const unsigned avg =
                     ((unsigned)p[0][0] + p[1][0] + p[2][0] + p[3][0] + 2) >> 2;
                  uint16_t out = (uint16_t)avg;
                  memcpy(drow + (size_t)x * block, &out, sizeof(out));
               } else {
                  const uint32_t *p[4] = {
                     (const uint32_t *)(srow0 + (size_t)sx0 * block),
                     (const uint32_t *)(srow0 + (size_t)sx1 * block),
                     (const uint32_t *)(srow1 + (size_t)sx0 * block),
                     (const uint32_t *)(srow1 + (size_t)sx1 * block),
                  };
                  const uint64_t sum =
                     (uint64_t)(p[0][0] & z24_mask) +
                     (p[1][0] & z24_mask) +
                     (p[2][0] & z24_mask) +
                     (p[3][0] & z24_mask);
                  const uint32_t avg =
                     (uint32_t)((sum >> 2) & z24_mask);
                  uint32_t out = z24 ? avg : 0;
                  memcpy(drow + (size_t)x * block, &out, sizeof(out));
               }
            }
         }
         pctx->texture_unmap(pctx, dst_t);
         FREE(src_copy);
      }
   }
   return true;
}

/* CPU box-filter mipmap generation for block-compressed carriers.  The state
 * tracker's generic software path (st_generate_mipmap -> util_gen_mipmap ->
 * _mesa_generate_mipmap) is reached for RGTC/LATC but re-uploads the generated
 * levels through st_TexSubImage, and the levels still read back solid black.
 * Decode, filter and re-encode straight through the resource transfer maps
 * instead, the same way the depth/stencil carrier is handled above. */
static bool
loong_generate_mipmap_compressed(struct pipe_context *pctx,
                                 struct pipe_resource *tex,
                                 unsigned base_level, unsigned last_level,
                                 unsigned first_layer, unsigned last_layer)
{
   const enum pipe_format fmt = tex->format;
   const struct util_format_unpack_description *unpack =
      util_format_unpack_description(fmt);
   const struct util_format_pack_description *pack =
      util_format_pack_description(fmt);
   if (!util_format_is_compressed(fmt) || !unpack->unpack_rgba_rect ||
       !pack->pack_rgba_float)
      return false;
   const unsigned bw = util_format_get_blockwidth(fmt);
   const unsigned bh = util_format_get_blockheight(fmt);
   if (!bw || !bh)
      return false;

   for (unsigned layer = first_layer; layer <= last_layer; ++layer) {
      for (unsigned level = base_level + 1; level <= last_level; ++level) {
         const unsigned sw = u_minify(tex->width0, level - 1);
         const unsigned sh = u_minify(tex->height0, level - 1);
         const unsigned dw = u_minify(tex->width0, level);
         const unsigned dh = u_minify(tex->height0, level);
         struct pipe_box src_box, dst_box;
         u_box_3d(0, 0, layer, sw, sh, 1, &src_box);
         u_box_3d(0, 0, layer, dw, dh, 1, &dst_box);

         struct pipe_transfer *src_t = NULL;
         const uint8_t *src = pctx->texture_map(pctx, tex, level - 1,
                                                PIPE_MAP_READ, &src_box,
                                                &src_t);
         if (!src || !src_t) {
            if (src_t)
               pctx->texture_unmap(pctx, src_t);
            return false;
         }
         struct pipe_transfer *dst_t = NULL;
         uint8_t *dst = pctx->texture_map(
            pctx, tex, level,
            (unsigned)(PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE), &dst_box,
            &dst_t);
         if (!dst || !dst_t) {
            if (dst_t)
               pctx->texture_unmap(pctx, dst_t);
            pctx->texture_unmap(pctx, src_t);
            return false;
         }

         /* pack/unpack_rgba_float walk whole 4x4 blocks, so the scratch
          * buffers must be padded out to a block boundary. */
         const unsigned swb = util_format_get_nblocksx(fmt, sw) * bw;
         const unsigned shb = util_format_get_nblocksy(fmt, sh) * bh;
         const unsigned dwb = util_format_get_nblocksx(fmt, dw) * bw;
         const unsigned dhb = util_format_get_nblocksy(fmt, dh) * bh;
         float *sbuf = calloc((size_t)swb * shb * 4, sizeof(float));
         float *dbuf = calloc((size_t)dwb * dhb * 4, sizeof(float));
         if (!sbuf || !dbuf) {
            free(sbuf);
            free(dbuf);
            pctx->texture_unmap(pctx, dst_t);
            pctx->texture_unmap(pctx, src_t);
            return false;
         }

         unpack->unpack_rgba_rect(sbuf, swb * 4 * sizeof(float), src,
                                  src_t->stride, swb, shb);
         for (unsigned y = 0; y < dh; ++y) {
            const unsigned sy0 = MIN2(2 * y, sh - 1);
            const unsigned sy1 = MIN2(2 * y + 1, sh - 1);
            for (unsigned x = 0; x < dw; ++x) {
               const unsigned sx0 = MIN2(2 * x, sw - 1);
               const unsigned sx1 = MIN2(2 * x + 1, sw - 1);
               const float *p00 = &sbuf[((size_t)sy0 * swb + sx0) * 4];
               const float *p10 = &sbuf[((size_t)sy0 * swb + sx1) * 4];
               const float *p01 = &sbuf[((size_t)sy1 * swb + sx0) * 4];
               const float *p11 = &sbuf[((size_t)sy1 * swb + sx1) * 4];
               float *o = &dbuf[((size_t)y * dwb + x) * 4];
               for (unsigned c = 0; c < 4; ++c)
                  o[c] = (p00[c] + p10[c] + p01[c] + p11[c]) * 0.25f;
            }
         }
         pack->pack_rgba_float(dst, dst_t->stride, dbuf,
                               dwb * 4 * sizeof(float), dwb, dhb);
         free(sbuf);
         free(dbuf);
         pctx->texture_unmap(pctx, dst_t);
         pctx->texture_unmap(pctx, src_t);
      }
   }
   return true;
}

/* CPU box-filter mipmap generation for packed colour carriers that neither
 * the blitter nor the state tracker's software fallback fills in.  RGB9_E5 is
 * the case: util_gen_mipmap cannot render it, and _mesa_generate_mipmap leaves
 * every generated level black (or rejects the NPOT sizes with
 * GL_OUT_OF_MEMORY).  Decode through u_format, box filter, encode back; the
 * target shapes are 1D/2D/array/cube (one source slice per layer) and 3D (two
 * source slices per destination slice). */
static bool
loong_generate_mipmap_packed(struct pipe_context *pctx,
                             struct pipe_resource *tex, unsigned base_level,
                             unsigned last_level, unsigned first_layer,
                             unsigned last_layer)
{
   const enum pipe_format fmt = tex->format;
   const struct util_format_unpack_description *unpack =
      util_format_unpack_description(fmt);
   const struct util_format_pack_description *pack =
      util_format_pack_description(fmt);
   const unsigned block = util_format_get_blocksize(fmt);
   /* Packed integer-word formats such as R9G9B9E5 only carry the row-wise
    * unpacker, not the rect one, so accept either and drive the row loop
    * below. */
   const bool unpack_rect = unpack && unpack->unpack_rgba_rect;
   const bool unpack_rows = unpack && unpack->unpack_rgba;
   if ((!unpack_rect && !unpack_rows) || !pack || !pack->pack_rgba_float ||
       !block || util_format_get_blockwidth(fmt) != 1 ||
       util_format_get_blockheight(fmt) != 1)
      return false;

   const bool is_3d = tex->target == PIPE_TEXTURE_3D;
   for (unsigned layer = first_layer; layer <= last_layer; ++layer) {
      for (unsigned level = base_level + 1; level <= last_level; ++level) {
         const unsigned sw = MAX2(u_minify(tex->width0, level - 1), 1);
         const unsigned sh = MAX2(u_minify(tex->height0, level - 1), 1);
         const unsigned sd =
            is_3d ? MAX2(u_minify(tex->depth0, level - 1), 1) : 1;
         const unsigned dw = MAX2(u_minify(tex->width0, level), 1);
         const unsigned dh = MAX2(u_minify(tex->height0, level), 1);
         const unsigned dd = is_3d ? MAX2(u_minify(tex->depth0, level), 1) : 1;
         const unsigned slices = is_3d ? dd : 1;
         const unsigned nsrc = is_3d ? 2 : 1;

         float *sbuf = MALLOC((size_t)nsrc * sw * sh * 4 * sizeof(float));
         float *dbuf = MALLOC((size_t)dw * dh * 4 * sizeof(float));
         if (!sbuf || !dbuf) {
            FREE(sbuf);
            FREE(dbuf);
            return false;
         }
         for (unsigned z = 0; z < slices; ++z) {
            bool ok = true;
            for (unsigned s = 0; s < nsrc && ok; ++s) {
               const unsigned slice = is_3d ? MIN2(2 * z + s, sd - 1) : layer;
               const struct pipe_box sbox = {
                  .x = 0,
                  .y = 0,
                  .z = (int)slice,
                  .width = (int)sw,
                  .height = (int)sh,
                  .depth = 1,
               };
               uint8_t *src = loong_read_box(pctx, tex, level - 1, &sbox);
               if (!src) {
                  ok = false;
                  break;
               }
               float *splane = sbuf + (size_t)s * sw * sh * 4;
               if (unpack_rect) {
                  unpack->unpack_rgba_rect(splane, sw * 4 * sizeof(float), src,
                                           sw * block, sw, sh);
               } else {
                  for (unsigned y = 0; y < sh; ++y)
                     unpack->unpack_rgba(
                        (uint8_t *)splane + (size_t)y * sw * 4 * sizeof(float),
                        src + (size_t)y * sw * block, sw);
               }
               FREE(src);
            }
            if (!ok) {
               FREE(sbuf);
               FREE(dbuf);
               return false;
            }
            const float inv = 1.0f / (float)(4 * nsrc);
            for (unsigned y = 0; y < dh; ++y) {
               const unsigned sy0 = MIN2(2 * y, sh - 1);
               const unsigned sy1 = MIN2(2 * y + 1, sh - 1);
               for (unsigned x = 0; x < dw; ++x) {
                  const unsigned sx0 = MIN2(2 * x, sw - 1);
                  const unsigned sx1 = MIN2(2 * x + 1, sw - 1);
                  float *o = &dbuf[((size_t)y * dw + x) * 4];
                  for (unsigned c = 0; c < 4; ++c)
                     o[c] = 0.0f;
                  for (unsigned s = 0; s < nsrc; ++s) {
                     const float *b = sbuf + (size_t)s * sw * sh * 4;
                     const float *p00 = &b[((size_t)sy0 * sw + sx0) * 4];
                     const float *p10 = &b[((size_t)sy0 * sw + sx1) * 4];
                     const float *p01 = &b[((size_t)sy1 * sw + sx0) * 4];
                     const float *p11 = &b[((size_t)sy1 * sw + sx1) * 4];
                     for (unsigned c = 0; c < 4; ++c)
                        o[c] += p00[c] + p10[c] + p01[c] + p11[c];
                  }
                  for (unsigned c = 0; c < 4; ++c)
                     o[c] *= inv;
               }
            }
            const struct pipe_box dbox = {
               .x = 0,
               .y = 0,
               .z = (int)(is_3d ? z : layer),
               .width = (int)dw,
               .height = (int)dh,
               .depth = 1,
            };
            struct pipe_transfer *dst_t = NULL;
            uint8_t *dst = pctx->texture_map(
               pctx, tex, level,
               (unsigned)(PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE), &dbox,
               &dst_t);
            if (!dst || !dst_t) {
               if (dst_t)
                  pctx->texture_unmap(pctx, dst_t);
               FREE(sbuf);
               FREE(dbuf);
               return false;
            }
            pack->pack_rgba_float(dst, dst_t->stride, dbuf,
                                  dw * 4 * sizeof(float), dw, dh);
            pctx->texture_unmap(pctx, dst_t);
         }
         FREE(sbuf);
         FREE(dbuf);
      }
   }
   return true;
}

static bool
loong_generate_mipmap(struct pipe_context *pctx, struct pipe_resource *tex,
                      enum pipe_format format, unsigned base_level,
                      unsigned last_level, unsigned first_layer,
                      unsigned last_layer)
{
   /* NOTE: mipmap generation is intentionally NOT gated on the render
    * condition -- the NV_conditional_render spec does not list GenerateMipmap
    * among the discarded commands. */
   if (getenv("LOONG_MIPMAP_TRACE"))
      fprintf(stderr,
              "loong: generate_mipmap tex_fmt=%s blit_fmt=%s target=%u "
              "levels=%u..%u layers=%u..%u\n",
              tex ? util_format_short_name(tex->format) : "null",
              util_format_short_name(format), tex ? tex->target : 0,
              base_level, last_level, first_layer, last_layer);
   if (tex && util_format_is_depth_or_stencil(tex->format) &&
       format == tex->format) {
      return loong_generate_mipmap_depth(pctx, tex, base_level, last_level,
                                         first_layer, last_layer);
   }
   if (tex && format == tex->format && util_format_is_compressed(tex->format)) {
      return loong_generate_mipmap_compressed(pctx, tex, base_level,
                                              last_level, first_layer,
                                              last_layer);
   }
   /* Packed carriers the blitter cannot generate: RGB9_E5 has no renderable
    * path here, and the state tracker's software fallback leaves the levels
    * black (see loong_generate_mipmap_packed). */
   if (tex && format == tex->format &&
       tex->format == PIPE_FORMAT_R9G9B9E5_FLOAT)
      return loong_generate_mipmap_packed(pctx, tex, base_level, last_level,
                                          first_layer, last_layer);
   if (!loong_mipmap_supported(pctx, tex, format, base_level, last_level,
                               first_layer, last_layer))
      return false;

   struct loong_context *ctx = loong_context(pctx);
   if (tex->target == PIPE_TEXTURE_2D && format == tex->format &&
       (format == PIPE_FORMAT_R8G8B8A8_UNORM || format == PIPE_FORMAT_B8G8R8X8_UNORM) &&
       !ctx->mipmap_chain && !LOONG_DBG(LOONG_DBG_NO_TEXSIG_FLUSH) &&
       !LOONG_DBG_VALUE(mipmap_blit, 0)) {
      if (!loong_batch_flush_render_dependency(ctx, tex, LOONG_FLUSH_SITE_DRAW_SAMPLED_TEXTURE))
         return false;
      const uint64_t failures = ctx->draw_failures;
      ctx->mipmap_chain = tex;
      ctx->mipmap_levels = last_level - base_level;
      bool ok = util_gen_mipmap(pctx, tex, format, base_level, last_level,
                                first_layer, last_layer, PIPE_TEX_FILTER_LINEAR);
      ctx->mipmap_chain = NULL;
      ctx->mipmap_levels = 0;
      return ok && ctx->draw_failures == failures && !ctx->lost;
   }

   /* The shapes left here are generated by util_blitter_generate_mipmap.  A
    * "no draw failed and the context is alive" success test cannot see a blit
    * that ran and produced the wrong texels: a plain RGBA8 chain comes out grey
    * while every draw succeeded, so the callback must not claim these levels.
    * Returning false makes the state tracker generate them with
    * _mesa_generate_mipmap (st_gen_mipmap.c:144-150), which is correct and
    * merely slower.  The driver's own CPU paths (depth/stencil and compressed,
    * above) stay: they compare every texel by construction.
    *
    * LOONG_MIPMAP_BLIT=1 takes this path anyway. */
   if (!LOONG_DBG_VALUE(mipmap_blit, 0))
      return false;

   const uint64_t draw_failures = ctx->draw_failures;
   loong_blitter_save(ctx);
   ctx->meta_draw_depth++;
   util_blitter_generate_mipmap(ctx->blitter, tex, format, base_level,
                                last_level, first_layer, last_layer);
   ctx->meta_draw_depth--;
   return ctx->draw_failures == draw_failures && !ctx->lost;
}

bool
loong_blit_init(struct loong_context *ctx)
{
   struct pipe_context *pctx = &ctx->base;
   pctx->set_active_query_state = loong_set_active_query_state;
   pctx->resource_copy_region = loong_resource_copy_region;

   ctx->blitter = util_blitter_create(pctx);
   if (!ctx->blitter)
      return false;

   /* Submitting a batch seals its upload buffers for whole-BO exclusion.
    * Rectangle vertices usually occupy only a small part of one page. */
   struct loong_winsys *ws = loong_screen(pctx->screen)->ws;
   ctx->blitter->vertex_uploader =
      u_upload_create(pctx, ws->get_info(ws)->min_alignment,
                      PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_STREAM, 0);
   if (!ctx->blitter->vertex_uploader) {
      loong_blit_fini(ctx);
      return false;
   }
   /* MSAA resolves go through util_blitter's txf_ms fetch shaders; the
    * constant-color-only CPU resolve cannot resolve drawn content. */
   util_blitter_set_texture_multisample(ctx->blitter, true);
   /* LCO has no LG200 TXQ instruction. */
   util_blitter_set_txf_txq(ctx->blitter, false);

   pctx->blit = loong_blit;
   pctx->generate_mipmap = loong_generate_mipmap;

   ctx->meta_copy_vs = loong_create_meta_copy_vs(pctx);
   ctx->meta_copy_fs = loong_create_meta_copy_fs(pctx);
   ctx->meta_copy_sampler = loong_create_meta_copy_sampler(pctx, 0);
   if (!ctx->meta_copy_vs || !ctx->meta_copy_fs || !ctx->meta_copy_sampler) {
      loong_blit_fini(ctx);
      return false;
   }
   return true;
}

void
loong_blit_fini(struct loong_context *ctx)
{
   struct pipe_context *pctx = &ctx->base;
   if (ctx->meta_copy_sampler)
      pctx->delete_sampler_state(pctx, ctx->meta_copy_sampler);
   if (ctx->meta_copy_fs)
      pctx->delete_fs_state(pctx, ctx->meta_copy_fs);
   if (ctx->meta_copy_vs)
      pctx->delete_vs_state(pctx, ctx->meta_copy_vs);
   if (ctx->blitter) {
      if (ctx->blitter->vertex_uploader)
         u_upload_destroy(ctx->blitter->vertex_uploader);
      util_blitter_destroy(ctx->blitter);
   }
   ctx->meta_copy_sampler = NULL;
   ctx->meta_copy_fs = NULL;
   ctx->meta_copy_vs = NULL;
   ctx->blitter = NULL;
}
