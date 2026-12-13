/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loong_resource.h"
#include "loong_resource_format.h"
#include "loong_transfer.h"
#include "loong_debug.h"

#include "loong_batch.h"
#include "loong_context.h"
#include "loong_context_error.h"
#include "loonggpu/common/loong_descriptor.h"
#include "loonggpu/common/loong_cmd.h"
#include "loong_screen.h"
#include "drm-uapi/drm_fourcc.h"
#include "frontend/winsys_handle.h"
#include "util/format/u_format.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_transfer.h"

#include <limits.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>

#define LOONG_TILE2_HEIGHT 4
#define LOONG_TILE2_LEVEL_ALIGNMENT 256
#define LOONG_TILE2_MINIMUM_ROW_BYTES 256

static bool
loong_align_allocation(uint64_t size, uint64_t alignment, uint64_t *aligned)
{
   if (!size || !alignment || (alignment & (alignment - 1)) ||
       size > UINT64_MAX - (alignment - 1))
      return false;
   *aligned = (size + alignment - 1) & ~(alignment - 1);
   return true;
}

static bool
loong_linear_image_layout(const struct pipe_resource *tmpl, uint32_t stride,
                          uint64_t offset, uint64_t *size)
{
   const unsigned block_size =
      util_format_get_blocksize(loong_storage_format(tmpl->format));
   if (!block_size)
      return false;

   /* Block-compressed formats (RGTC/LATC) carry width0 in texels while the
    * stride advances whole blocks; util_format_get_stride converts. */
   const uint32_t minimum_stride =
      util_format_get_stride(loong_storage_format(tmpl->format),
                             tmpl->width0);
   if (!minimum_stride || stride < minimum_stride || stride % block_size ||
       tmpl->height0 > UINT64_MAX / stride)
      return false;

   const uint64_t layer_size = (uint64_t)stride * tmpl->height0;
   const uint64_t depth =
      tmpl->target == PIPE_TEXTURE_3D ? tmpl->depth0 : 1;
   if (layer_size > UINT_MAX || layer_size > UINT64_MAX / depth)
      return false;
   const uint64_t image_size = layer_size * depth;
   if (offset > UINT64_MAX - image_size)
      return false;
   *size = offset + image_size;
   return true;
}

/* Keep ordinary single-level textures linear for XDMA transfers. The state
 * tracker also sets RENDER_TARGET on textures, but marks them TEXTURING_MORE_LIKELY
 * while leaving private renderbuffers unflagged. */
static bool
loong_linear_2d_layout(const struct pipe_resource *tmpl)
{
   const int linear = LOONG_DBG_VALUE(linear_2d, -1);
   if (linear == 0)
      return false;
   if (tmpl->target != PIPE_TEXTURE_2D || tmpl->last_level != 0 ||
       tmpl->nr_samples > 1 || tmpl->depth0 > 1 || tmpl->array_size > 1)
      return false;
   if (loong_depth_format_supported(tmpl->format) ||
       loong_storage_format(tmpl->format) != tmpl->format ||
       util_format_is_compressed(tmpl->format))
      return false;
   if (tmpl->bind & (PIPE_BIND_SCANOUT | PIPE_BIND_SHARED | PIPE_BIND_LINEAR |
                     PIPE_BIND_CURSOR))
      return false;
   /* Tile-2 improves GPIPE color writes and blending. Keep small surfaces
    * linear where transfer and setup costs can dominate. */
   if (linear < 0 && tmpl->usage == PIPE_USAGE_DEFAULT && !tmpl->flags &&
       tmpl->bind == (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW) &&
       (tmpl->format == PIPE_FORMAT_R8G8B8A8_UNORM ||
        tmpl->format == PIPE_FORMAT_B8G8R8A8_UNORM) &&
       (uint64_t)tmpl->width0 * tmpl->height0 >= 256 * 256)
      return false;
   return true;
}

static bool
loong_tiled_mip_layout(const struct pipe_resource *tmpl,
                       struct loong_resource *resource)
{
   const bool linear = loong_linear_2d_layout(tmpl);
   const unsigned block_size =
      util_format_get_blocksize(loong_storage_format(tmpl->format));
   if (!block_size)
      return false;
   const uint32_t minimum_pitch =
      ((loong_color_tile2_render_format(tmpl->format) &&
        (tmpl->bind & PIPE_BIND_RENDER_TARGET)) ||
       tmpl->target == PIPE_TEXTURE_3D)
         ? LOONG_TILE2_MINIMUM_ROW_BYTES / block_size
         : 1;
   /* The descriptor shifts the base pitch for each volume mip.  Keep the
    * final row at least one texel wide; 1x129x9 otherwise loses levels 4-7. */
   const uint32_t mip_pitch = tmpl->target == PIPE_TEXTURE_3D &&
                              tmpl->last_level ? 1u << tmpl->last_level : 1;
   const uint32_t pitch =
      util_next_power_of_two(MAX3(tmpl->width0, minimum_pitch, mip_pitch));
   const uint32_t base_physical_width = ALIGN_POT(pitch, 8);
   const uint32_t padded_height = util_next_power_of_two(tmpl->height0);
   if (!pitch || !base_physical_width || !padded_height ||
       base_physical_width > UINT32_MAX / block_size)
      return false;
   /* A volume's slice step is implicit: the descriptor carries no
    * slice-stride field, so the hardware derives it from the level row pitch
    * and the level height rounded up to the tile height.  A single-level
    * volume is packed with POW2_PAD clear (power_of_two_pad = image type !=
    * 3D || mipLevels > 1), and its slice step follows that *logical* height:
    * padding the slice to the next power of two misplaces every slice but
    * the first.  Mipmapped volumes keep the power-of-two chain that POW2_PAD
    * selects. */
   const bool volume_levels =
      tmpl->target == PIPE_TEXTURE_3D && tmpl->last_level == 0;

   /* A mipmapped volume carries a *power-of-two* chain: the descriptor's
    * POW2_PAD bit (set below for exactly this case) makes the sampler derive
    * every level from one padded chain, so the slice count of a level is
    * pow2_up(depth0) >> level - not u_minify(depth0, level).  With POW2_PAD
    * clear the sampler puts level 1 at the power-of-two floor of the level-0
    * slice count while an odd depth puts it later, so the tail slices and
    * every later level are read from the wrong place.  Depths 1, 2, 4 and 8
    * are powers of two and match either rule, which is why only the odd
    * depths are affected.  The chain also shifts the level pitch down rather
    * than rounding each level's pitch up, like a layered image's. */
   const bool volume_chain =
      tmpl->target == PIPE_TEXTURE_3D && tmpl->last_level != 0;
   const unsigned volume_depth =
      volume_chain ? util_next_power_of_two(tmpl->depth0) : 0;

   uint64_t layout_size = 0;
   for (unsigned level = 0; level <= tmpl->last_level; level++) {
      const uint32_t level_width = u_minify(tmpl->width0, level);
      const uint32_t level_height = u_minify(tmpl->height0, level);
      /* The descriptor carries the level-0 pitch and the hardware derives
       * every deeper level by shifting it down (the POW2_PAD contract the
       * array layout already documents).  Rounding each level's minified
       * pitch up to 8 texels makes the planes wider than the hardware's from
       * the first level whose pitch drops below 8, so the level offset and
       * every row past the first tile column land late.  The minimum row is
       * one tile (4 texels), not 8: MAX2(pitch >> level, 4) matches the
       * hardware for every chain shape. */
      const uint32_t level_stride = volume_chain
         ? (pitch * block_size) >> level
         : MAX2(u_minify(pitch, level), 4u) * block_size;
      const uint32_t physical_height =
         ALIGN_POT(volume_levels ? level_height
                                 : u_minify(padded_height, level),
                   LOONG_TILE2_HEIGHT);
      if (!level_stride || level_stride > UINT32_MAX / physical_height)
         return false;
      const uint64_t level_size =
         ALIGN_POT((uint64_t)level_stride * physical_height,
                   LOONG_TILE2_LEVEL_ALIGNMENT);
      const unsigned layers = volume_chain
         ? MAX2(volume_depth >> level, 1u)
         : loong_resource_level_layers(tmpl, level);
      if (!level_size || !layers || level_size > UINT64_MAX / layers ||
          layout_size > UINT64_MAX - level_size * layers)
         return false;

      resource->levels[level] = (struct loong_resource_level) {
         .offset = layout_size,
         .size = level_size,
         .stride = level_stride,
         .width = level_width,
         .height = level_height,
      };
      layout_size += level_size * layers;
   }

   if (!layout_size || layout_size > UINT_MAX)
      return false;
   resource->stride = base_physical_width * block_size;
   resource->layout_size = layout_size;
   /* The plane geometry is the same either way - only the addressing inside a
    * plane changes - so the descriptor pitch and the level offsets stay as
    * computed and a linear plane is simply one whose rows are back to back. */
   resource->tiling_mode = linear ? 0 : 2;
   resource->power_of_two_pad = tmpl->target != PIPE_TEXTURE_3D ||
                                tmpl->last_level != 0;
   resource->tiled = !linear;
   return true;
}

static bool
loong_array_mip_layout(const struct pipe_resource *tmpl,
                       struct loong_resource *resource)
{
   const unsigned block_size =
      util_format_get_blocksize(loong_storage_format(tmpl->format));
   if (!block_size || !tmpl->array_size)
      return false;

   const bool tiled = tmpl->target == PIPE_TEXTURE_2D_ARRAY ||
                      tmpl->target == PIPE_TEXTURE_CUBE;
   /* A depth image always lives in the tile-2 image-data class: the depth
    * unit decodes 4x4 Morton tiles even out of the tiling-0 allocations the
    * single-level fallback hands out, which is why loong_transfer_map routes
    * every depth format through loong_tile2_transfer_map.  A 1D array is the
    * only layered depth target that is not tiled, so it inherits neither
    * half of the plain 1D depth layout: a one-row level fails the tile-2
    * decoder (loong_resource_tile2_offset runs past the end of a 64 element
    * level, so glTexSubImage2D returns NULL and the application sees
    * GL_OUT_OF_MEMORY) and tiling_index 0 makes the sampler read zeros from
    * a plane that was uploaded as tile-2.  Take both halves of the plain 1D
    * depth rule: level planes rounded up to the tile height (the geometry
    * loong_tiled_mip_layout gives a mipmapped 1D depth texture) and the
    * tile-2 tiling index. */
   const bool depth_tile2 = loong_depth_format_supported(tmpl->format);
   const bool tile2_plane = tiled || depth_tile2;
   /* Array sampling also derives every mip pitch from level zero, so the
    * base pitch has to cover the deepest level: a base pitch below
    * 2^last_level makes a 1x129x9 chain read subsequent layers eight rows
    * late. */
   const uint32_t pitch =
      util_next_power_of_two(MAX3(tmpl->width0,
                                  LOONG_TILE2_MINIMUM_ROW_BYTES / block_size,
                                  1u << tmpl->last_level));
   /* A single-level image is NOT power-of-two padded: the descriptor tells
    * the hardware power_of_two_pad = (last_level != 0), and the hardware
    * derives the layer stride from the image geometry it is given.  Padding
    * the height to a power of two anyway makes the two disagree whenever the
    * height is not already one, so a layer is then read one row group early
    * from the first layer that exceeds the unpadded height. */
   const uint32_t padded_height = tmpl->last_level
                                     ? util_next_power_of_two(tmpl->height0)
                                     : (uint32_t)ALIGN_POT(tmpl->height0,
                                                           LOONG_TILE2_HEIGHT);
   if (!pitch || !padded_height || pitch > UINT32_MAX / block_size)
      return false;

   uint64_t array_stride = 0;
   for (unsigned level = 0; level <= tmpl->last_level; ++level) {
      const uint32_t width = u_minify(tmpl->width0, level);
      const uint32_t height = u_minify(tmpl->height0, level);
      /* The hardware derives the whole chain of a layered image from the
       * descriptor: it carries one row pitch (the level-0 pitch) plus
       * base/last level, and the sampler shifts that pitch down per level
       * instead of rounding each level's pitch up.  Rounding the minified
       * pitch up to 8 texels (the rule the plain 2D layout uses, where the
       * descriptor addresses one level at a time and no chain is derived)
       * makes the level planes wider than the hardware's from the first
       * level whose pitch drops below 8 texels, so every level offset and
       * the layer stride drift.  A (level, slice) then reads the address
       *     slice * sum(planes) + plane_offset(level)
       * with plane(l) = ALIGN_POT((pitch0 * block_size >> l)
       *                            * ALIGN_POT(padded_height >> l, 4), 256),
       * i.e. a pure shift on the pitch - not the rounded one - and the
       * first divergent level makes every later slice read the previous
       * one. */
      const uint32_t stride = (pitch * block_size) >> level;
      const uint32_t physical_height = tile2_plane
         ? ALIGN_POT(u_minify(padded_height, level), LOONG_TILE2_HEIGHT) : 1;
      if (!stride || !physical_height)
         return false;
      const uint64_t size = ALIGN_POT((uint64_t)stride * physical_height,
                                      LOONG_TILE2_LEVEL_ALIGNMENT);
      if (!size || array_stride > UINT64_MAX - size)
         return false;
      resource->levels[level] = (struct loong_resource_level) {
         .offset = array_stride,
         .size = size,
         .stride = stride,
         .width = width,
         .height = height,
      };
      array_stride += size;
   }

   if (!array_stride || array_stride > UINT64_MAX / tmpl->array_size)
      return false;
   const uint64_t layout_size = array_stride * tmpl->array_size;
   if (layout_size > UINT_MAX)
      return false;
   resource->stride = pitch * block_size;
   resource->layout_size = layout_size;
   resource->array_stride = array_stride;
   resource->tiling_mode = tile2_plane ? 2 : 0;
   resource->power_of_two_pad = tmpl->last_level != 0;
   resource->tiled = tiled;
   return true;
}

static bool
loong_msaa_layout(const struct pipe_resource *tmpl,
                  struct loong_resource *resource)
{
   const unsigned block_size =
      util_format_get_blocksize(loong_storage_format(tmpl->format));
   if (!block_size)
      return false;
   const uint32_t pitch = util_next_power_of_two(
      MAX2(tmpl->width0, LOONG_TILE2_MINIMUM_ROW_BYTES / block_size));
   if (!pitch || pitch > UINT32_MAX / block_size ||
       tmpl->height0 > UINT64_MAX / (pitch * block_size) / 4)
      return false;

   const uint32_t stride = pitch * block_size;
   /* The four sample planes are counted in whole four-row groups, exactly
    * like the depth map below: a layer spans stride * ceil(height/4) * 4
    * rows of bytes, not stride * height * 4.  The render path adds that span
    * in software while the sampler lets the hardware derive the layer from
    * base_array, so a height that is not a multiple of four puts the two
    * paths in different places and the later layers are read as
    * uninitialised memory.  The sample positions themselves are
    * block-size-aware interleaved rows. */
   const uint64_t msaa_rows = (tmpl->height0 + 3) / 4 * 4; /* whole 4-row groups */
   uint64_t layer_size = (uint64_t)stride * msaa_rows * 4;
   /* A 4x DEPTH/STENCIL surface does not use those interleaved sample rows:
    * the depth unit walks the hardware's own MSAA depth map, in which every
    * four window rows live in one (pitch/4)*0x100-byte group and the row
    * order is inverted (window row y sits at hardware row height-1-y).  The
    * per-(x, y, sample) word is:
    *   h = height-1-y
    *   offset = (h/4)*group + ((h>>1)&1)*0x80 + (h&1)*0x20
    *          + (x/4)*0x100 + ((x%4)>=2 ? 0x40 : 0) + ((x&1) ? 0x10 : 0)
    *          + sample*4,   group = (pitch/4)*0x100
    * so the layer span is ceil(height/4) groups.  stride*height*4 matches
    * that only when the height is a multiple of four; a taller surface
    * leaves the last rows of a CPU clear untouched. */
   if (tmpl->bind & PIPE_BIND_DEPTH_STENCIL)
      layer_size = (uint64_t)((tmpl->height0 + 3) / 4) *
                   ((uint64_t)(pitch / 4) * 64u * block_size);
   if (!layer_size || layer_size > UINT_MAX ||
       layer_size > UINT64_MAX / tmpl->array_size)
      return false;
   const uint64_t layout_size = layer_size * tmpl->array_size;
   if (layout_size > UINT_MAX)
      return false;
   resource->stride = stride;
   resource->layout_size = layout_size;
   resource->levels[0] = (struct loong_resource_level) {
      .offset = 0,
      .size = layer_size,
      .stride = stride,
      .width = tmpl->width0,
      .height = tmpl->height0,
   };
   resource->tiling_mode = 2;
   resource->array_stride = layer_size;
   resource->tiled = true;
   return true;
}

static bool
loong_cacheable_resource(const struct pipe_resource *res, uint64_t size)
{
   /* Stream uploads can retain their VA and backing after the same
    * reference and retirement checks as private render targets. */
   if (res->target == PIPE_BUFFER)
      return res->usage == PIPE_USAGE_STREAM && size <= 2 * 1024 * 1024 &&
             (res->flags & PIPE_RESOURCE_FLAG_SINGLE_THREAD_USE) &&
             !(res->flags & ~(PIPE_RESOURCE_FLAG_SINGLE_THREAD_USE |
                              PIPE_RESOURCE_FLAG_MAP_PERSISTENT |
                              PIPE_RESOURCE_FLAG_MAP_COHERENT)) &&
             !(res->bind & ~(PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_INDEX_BUFFER |
                             PIPE_BIND_CONSTANT_BUFFER));

   return res->target == PIPE_TEXTURE_2D && !res->last_level &&
          res->nr_samples <= 1 && res->nr_storage_samples <= 1 &&
          res->array_size == 1 && size <= 2 * 1024 * 1024 &&
          res->bind == (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW) &&
          !(res->flags & ~PIPE_RESOURCE_FLAG_TEXTURING_MORE_LIKELY);
}

static struct pipe_resource *
loong_resource_allocate(struct pipe_screen *pscreen,
                        const struct pipe_resource *tmpl, uint32_t stride,
                        uint64_t layout_size, uint64_t modifier)
{
   struct loong_screen *screen = loong_screen(pscreen);
   const struct loong_winsys_info *info = screen->ws->get_info(screen->ws);
   uint64_t alloc_size;
   uint64_t backing_size = layout_size;
   if (tmpl->target == PIPE_TEXTURE_CUBE) {
      /* The allocation holds six logical cube images while the descriptor
       * and transfer layout remain one face-major six-layer image. */
      if (layout_size > UINT64_MAX / 6)
         return NULL;
      backing_size = layout_size * 6;
   }
   uint64_t allocation_alignment =
      tmpl->nr_samples == 4
         ? MAX2(info->min_alignment, 1024 * 1024)
         : tmpl->target == PIPE_TEXTURE_CUBE
              ? MAX2(info->min_alignment, 16 * 1024)
              : info->min_alignment;
   /* The window-system buffer is the one render target this driver hands the
    * GPU as a *linear* surface, and a linear surface has no tile grid to hide
    * an address mistake in, so its base alignment is the first thing to vary.
    * LOONG_DISPLAY_ALIGN_KB raises it in KiB; 0 keeps the default
    * alignment. */
   if ((tmpl->bind & PIPE_BIND_DISPLAY_TARGET) != 0) {
      const unsigned align_kb =
         (unsigned)debug_get_num_option("LOONG_DISPLAY_ALIGN_KB", 0);

      if (align_kb)
         allocation_alignment = MAX2(allocation_alignment,
                                     (uint64_t)align_kb * 1024);
   }
   if (!loong_align_allocation(backing_size, allocation_alignment,
                               &alloc_size))
      return NULL;

   if (info->has_bpipe_queue && loong_cacheable_resource(tmpl, alloc_size)) {
      simple_mtx_lock(&screen->pending_destroy_lock);
      for (unsigned i = 0; i < ARRAY_SIZE(screen->resource_cache); i++) {
         struct loong_resource *cached = screen->resource_cache[i];
         if (!cached || cached->base.target != tmpl->target ||
             cached->alloc_size != alloc_size ||
             cached->alloc_alignment != allocation_alignment ||
             cached->base.width0 != tmpl->width0 || cached->base.height0 != tmpl->height0 ||
             cached->base.format != tmpl->format || cached->base.bind != tmpl->bind ||
             cached->base.flags != tmpl->flags ||
             cached->base.usage != tmpl->usage || cached->modifier != modifier ||
             cached->stride != stride || cached->layout_size != layout_size)
            continue;
         screen->resource_cache[i] = NULL;
         simple_mtx_unlock(&screen->pending_destroy_lock);
         cached->base = *tmpl;
         cached->base.screen = pscreen;
         pipe_reference_init(&cached->base.reference, 1);
         cached->park_seq = 0;
         cached->pending_destroy_next = NULL;
         return &cached->base;
      }
      simple_mtx_unlock(&screen->pending_destroy_lock);
   }

   struct loong_resource *resource = CALLOC_STRUCT(loong_resource);
   if (!resource)
      return NULL;

   /* CPU cache policy belongs to common/KMD; CPU access still requires a
    * lease independently of the mapping type. The v2 adapter maps the USWC
    * hint to its default mapping rather than using vendor GEM flags. */
   const unsigned bo_flags =
      LOONG_BO_CPU_ACCESS |
      (tmpl->nr_samples == 4 && !LOONG_DBG(LOONG_DBG_NO_USWC)
          ? LOONG_BO_USWC : 0);
   resource->alloc_alignment = allocation_alignment;
   /* Surface alignment constrains GPU VA, not physical backing pages. The
    * v2 GEM allocator exposes page-granular backing; va_alloc below enforces
    * the larger MSAA/display alignment without requesting contiguous pages. */
   /* Linear staging images are CPU-mappable in VRAM. A few concurrent
    * full-screen uploads would otherwise consume the GART aperture that
    * command and argument buffers also need. */
   enum loong_bo_domain domain =
      tmpl->target == PIPE_BUFFER ||
      tmpl->usage == PIPE_USAGE_STREAM ? LOONG_BO_DOMAIN_GTT : LOONG_BO_DOMAIN_VRAM;
   int ret = screen->ws->bo_create(screen->ws, alloc_size,
                                   info->min_alignment, domain,
                                   bo_flags, &resource->bo);
   /* A busy desktop can fill the GART aperture with staging uploads.
    * LG200's device-local resources also support CPU mappings. */
   if (ret == -ENOSPC && domain == LOONG_BO_DOMAIN_GTT)
      ret = screen->ws->bo_create(screen->ws, alloc_size, info->min_alignment,
                                  LOONG_BO_DOMAIN_VRAM, bo_flags, &resource->bo);
   if (ret || !resource->bo ||
       screen->ws->bo_get_size(resource->bo) < alloc_size) {
      if (resource->bo)
         screen->ws->bo_destroy(resource->bo);
      FREE(resource);
      return NULL;
   }
   loong_bo_alloc_trace(tmpl->target == PIPE_BUFFER ? "resource-buffer"
                                                    : "resource-image",
                        alloc_size, resource->bo);

   ret = screen->ws->va_alloc(screen->ws, alloc_size, allocation_alignment,
                              &resource->va, &resource->gpu_address);
   if (ret || !resource->va)
      goto fail_bo;
   ret = screen->ws->bo_va_map(resource->bo, 0, alloc_size, resource->va,
                               LOONG_VA_READ | LOONG_VA_WRITE);
   if (ret)
      goto fail_va;

   if (tmpl->nr_samples == 4) {
      void *zero_map = NULL;
      if (!screen->ws->bo_map(resource->bo, &zero_map) && zero_map) {
         memset(zero_map, 0, alloc_size);
         screen->ws->bo_unmap(resource->bo);
      }
   }

   resource->base = *tmpl;
   resource->base.screen = pscreen;
   pipe_reference_init(&resource->base.reference, 1);
   resource->modifier = modifier;
   resource->stride = stride;
   resource->layout_size = layout_size;
   resource->alloc_size = alloc_size;
   {
      /* LOONG_DBG_ALLOC=1: one line per image allocation.  A blit
       * destination whose allocation is smaller than the extent its tiled
       * layout needs faults the GPU just past the end of the BO. */
      static int trace = -1;

      if (trace < 0)
         trace = getenv("LOONG_DBG_ALLOC") != NULL;
      if (trace && tmpl->target != PIPE_BUFFER)
         fprintf(stderr,
                 "loong: alloc target=%u %s %ux%u lv=%u-%u layers=%u samples=%u "
                 "tiled=%d tiling=%d stride=%u layout=%llu alloc=%llu "
                 "align=%llu level0=%llu\n",
                 (unsigned)tmpl->target,
                 util_format_short_name(tmpl->format), tmpl->width0,
                 tmpl->height0, tmpl->last_level, tmpl->last_level + 1,
                 tmpl->array_size, tmpl->nr_samples, resource->tiled,
                 resource->tiling_mode, resource->stride,
                 (unsigned long long)layout_size,
                 (unsigned long long)alloc_size,
                 (unsigned long long)allocation_alignment,
                 (unsigned long long)resource->levels[0].size);
   }
   resource->levels[0] = (struct loong_resource_level) {
      .offset = 0,
      .size = (tmpl->target == PIPE_TEXTURE_3D ||
               loong_layered_target(tmpl->target))
                 ? layout_size / loong_resource_level_layers(tmpl, 0)
                 : layout_size,
      .stride = stride,
      .width = tmpl->width0,
      .height = tmpl->height0,
   };
   return &resource->base;

fail_va:
   screen->ws->va_free(resource->va);
fail_bo:
   screen->ws->bo_destroy(resource->bo);
   FREE(resource);
   return NULL;
}

static struct pipe_resource *
loong_resource_create(struct pipe_screen *pscreen,
                      const struct pipe_resource *tmpl)
{
   if (LOONG_DBG(LOONG_DBG_DEBUG_FORMAT))
      fprintf(stderr,
              "loong: res-create fmt=%s target=%u samples=%u/%u w=%u h=%u d=%u "
              "arr=%u ll=%u bind=%x\n",
              util_format_short_name(tmpl->format), tmpl->target,
              tmpl->nr_samples, tmpl->nr_storage_samples, tmpl->width0,
              tmpl->height0, tmpl->depth0, tmpl->array_size, tmpl->last_level,
              tmpl->bind);
   if (loong_buffer_template_supported(tmpl))
      return loong_resource_allocate(pscreen, tmpl, 0, tmpl->width0,
                                     DRM_FORMAT_MOD_LINEAR);
   if (!loong_image_template_supported(tmpl))
      return NULL;
   if (tmpl->nr_samples == 4) {
      struct loong_resource layout = {0};
      if (!loong_msaa_layout(tmpl, &layout))
         return NULL;
      struct pipe_resource *pres = loong_resource_allocate(
         pscreen, tmpl, layout.stride, layout.layout_size,
         DRM_FORMAT_MOD_INVALID);
      if (!pres)
         return NULL;
      struct loong_resource *resource = loong_resource(pres);
      resource->tiling_mode = layout.tiling_mode;
      resource->array_stride = layout.array_stride;
      resource->tiled = true;
      memcpy(resource->levels, layout.levels, sizeof(resource->levels));
      if (LOONG_DBG(LOONG_DBG_DEBUG_FORMAT))
         fprintf(stderr,
                 "loong: res-msaa gpu=%llx off=%llu stride=%u size=%llu\n",
                 (unsigned long long)resource->gpu_address,
                 (unsigned long long)resource->offset,
                 resource->levels[0].stride,
                 (unsigned long long)resource->layout_size);
      return pres;
   }
   if (loong_layered_target(tmpl->target)) {
      struct loong_resource layout = {0};
      if (!loong_array_mip_layout(tmpl, &layout))
         return NULL;
      struct pipe_resource *pres = loong_resource_allocate(
         pscreen, tmpl, layout.stride, layout.layout_size,
         DRM_FORMAT_MOD_INVALID);
      if (!pres)
         return NULL;
      struct loong_resource *resource = loong_resource(pres);
      resource->tiling_mode = layout.tiling_mode;
      resource->power_of_two_pad = layout.power_of_two_pad;
      resource->tiled = layout.tiled;
      resource->array_stride = layout.array_stride;
      memcpy(resource->levels, layout.levels, sizeof(resource->levels));
      return pres;
   }
   if (util_format_is_compressed(tmpl->format)) {
      /* Block-compressed textures stay linear even when mipmapped (tiling 0
       * for RGTC mip chains).  The tiling-0 chain follows the same hardware
       * rule the float linear mips do below: the level pitch is the padded
       * level-0 byte pitch shifted down one bit per level (floored at four
       * storage blocks) and the level planes accumulate.  Giving every level
       * the level-0 stride makes the sampler walk level 1 with half the
       * pitch the CPU wrote it with, so every generated mip samples black. */
      const enum pipe_format cformat = tmpl->format;
      const unsigned cblock_size =
         util_format_get_blocksize(loong_storage_format(cformat));
      const unsigned cblock_height = util_format_get_blockheight(cformat);
      if (!cblock_size || !cblock_height || !tmpl->width0 || !tmpl->height0)
         return NULL;
      const uint32_t base_blocks = util_next_power_of_two(
         MAX2(util_format_get_nblocksx(cformat, tmpl->width0), 64));
      if (base_blocks > UINT32_MAX / cblock_size)
         return NULL;
      const uint32_t padded_pitch0 = base_blocks * cblock_size;
      const uint32_t chain_bh0 =
         DIV_ROUND_UP(util_next_power_of_two(tmpl->height0), cblock_height);
      struct loong_resource layout = {0};
      uint64_t layout_size = 0;
      for (unsigned level = 0; level <= tmpl->last_level; level++) {
         /* The hardware's implicit chain floors the level pitch at four
          * texels; one 4x4 block is four texels, so the byte floor is the
          * storage block size, not four blocks. */
         const uint32_t level_stride =
            MAX2(padded_pitch0 >> level, cblock_size);
         const uint32_t level_bh = MAX2(chain_bh0 >> level, 1);
         /* Same rule the float chain below documents: the 256-byte floor
          * applies to the level *size*, not to the pitch. */
         const uint64_t level_size =
            MAX2((uint64_t)level_stride * level_bh, 256);
         layout.levels[level] = (struct loong_resource_level) {
            .offset = layout_size,
            .size = level_size,
            .stride = level_stride,
            .width = u_minify(tmpl->width0, level),
            .height = level_bh * cblock_height,
         };
         layout_size += level_size;
      }
      if (!layout_size || layout_size > UINT_MAX)
         return NULL;
      struct pipe_resource *pres = loong_resource_allocate(
         pscreen, tmpl, layout.levels[0].stride, layout_size,
         DRM_FORMAT_MOD_LINEAR);
      if (pres) {
         struct loong_resource *resource = loong_resource(pres);
         resource->power_of_two_pad = tmpl->last_level != 0;
         memcpy(resource->levels, layout.levels,
                sizeof(resource->levels));
      }
      return pres;
   }
   if ((tmpl->target == PIPE_TEXTURE_3D || tmpl->last_level ||
        (loong_color_tile2_render_format(tmpl->format) &&
         ((tmpl->bind & PIPE_BIND_RENDER_TARGET) ||
          (LOONG_DBG_VALUE(tile2_sampled, 0) &&
           (tmpl->bind & PIPE_BIND_SAMPLER_VIEW))) &&
         !(tmpl->bind & (PIPE_BIND_DISPLAY_TARGET | PIPE_BIND_SCANOUT |
                         PIPE_BIND_SHARED | PIPE_BIND_LINEAR)))) &&
       !(tmpl->last_level && tmpl->target != PIPE_TEXTURE_3D &&
         (util_format_is_float(tmpl->format) ||
          util_format_is_pure_integer(tmpl->format)) &&
         !util_format_is_depth_or_stencil(tmpl->format))) {
      struct loong_resource layout = {0};
      if (!loong_tiled_mip_layout(tmpl, &layout))
         return NULL;
      struct pipe_resource *pres = loong_resource_allocate(
         pscreen, tmpl, layout.stride, layout.layout_size,
         DRM_FORMAT_MOD_INVALID);
      if (!pres)
         return NULL;
      struct loong_resource *resource = loong_resource(pres);
      resource->tiling_mode = layout.tiling_mode;
      resource->power_of_two_pad = layout.power_of_two_pad;
      resource->tiled = layout.tiled;
      memcpy(resource->levels, layout.levels, sizeof(resource->levels));
      return pres;
   }
   if (tmpl->last_level && tmpl->target != PIPE_TEXTURE_3D &&
       (util_format_is_float(tmpl->format) ||
        util_format_is_pure_integer(tmpl->format)) &&
       !util_format_is_depth_or_stencil(tmpl->format)) {
      /* Mipmapped float textures read zeros from the tile-2 mip layout: a 2D
       * RGBA32F fetch and sampling return the correct texels only on a linear
       * chain.  The tiling-0 mip chain follows the same linear rule as the
       * 8-bit tiled mips: the level pitch is the padded level-0 byte width,
       * halved per level with a 256-byte floor, and the level offsets
       * accumulate those sizes.
       *
       * The pitch is derived from the *base* width, not from each level's own
       * width: the hardware halves the padded level-0 pitch, so an odd base
       * such as 65 puts level 1 at 2048, level 2 at 3072 and level 3 at 3584
       * (RGBA32F), while padding every level's own byte width would place them
       * at 2048/2560/2816 - level 2 would then read level 4's data. */
      const unsigned fblock_size =
         util_format_get_blocksize(loong_storage_format(tmpl->format));
      if (!fblock_size || !tmpl->width0 || !tmpl->height0)
         return NULL;
      const uint32_t padded_pitch0 = MAX2(
         util_next_power_of_two(tmpl->width0 * fblock_size), 256);
      /* The hardware's implicit-LOD chain sizes each level as
       * pow2_floor(height0) >> level, which cannot cover a non-power-of-two
       * height: the rows beyond the floored height would overlap the next
       * level.  Pad the chain height up to a power of two and declare a pow2
       * chain in the image descriptor (power_of_two_pad); the sampler then
       * walks the padded heights and every row of the real texture fits.  A
       * power-of-two base height is unchanged.  levels[].height records the
       * padded chain height that the level storage actually covers. */
      const uint32_t chain_height0 = util_next_power_of_two(tmpl->height0);
      uint64_t layout_size = 0;
      struct loong_resource layout = {0};
      for (unsigned level = 0; level <= tmpl->last_level; level++) {
         const uint32_t level_width =
            u_minify(tmpl->width0, level);
         const uint32_t level_height = MAX2(chain_height0 >> level, 1);
         /* The hardware's own mip-chain walk floors the row stride at four
          * texels: the implicit-LOD path reads levels 0..N-1 at the layout's
          * offsets but addresses a 2-texel-wide level with stride 4*blocksize
          * instead of block_size, so the last 2x2 level of an R16F chain
          * reads the zero padding.  Levels that narrow only occur below four
          * texels, where the 256-byte level-size floor already dominates, so
          * the level offsets are unchanged. */
         const uint32_t level_stride =
            MAX2(padded_pitch0 >> level, 4 * fblock_size);
         /* The 256-byte floor applies to the level *size*, not to its
          * pitch: a 64x32 chain keeps the halved pitch at level 3 (128
          * bytes) and only the 1-row levels below it round up, which is
          * what puts level 4 at 43520 rather than 44032. */
         const uint64_t level_size = MAX2(
            (uint64_t)level_stride * level_height, 256);
         layout.levels[level] = (struct loong_resource_level) {
            .offset = layout_size,
            .size = level_size,
            .stride = level_stride,
            .width = level_width,
            .height = level_height,
         };
         layout_size += level_size;
      }
      if (!layout_size || layout_size > UINT_MAX)
         return NULL;
      struct pipe_resource *pres = loong_resource_allocate(
         pscreen, tmpl, layout.levels[0].stride, layout_size,
         DRM_FORMAT_MOD_LINEAR);
      if (pres) {
         struct loong_resource *resource = loong_resource(pres);
         resource->power_of_two_pad = true;
         memcpy(resource->levels, layout.levels,
                sizeof(resource->levels));
      }
      return pres;
   }

   if (tmpl->format == PIPE_FORMAT_Z16_UNORM &&
       tmpl->target == PIPE_TEXTURE_2D && !tmpl->last_level &&
       tmpl->nr_samples <= 1) {
      /* D16 has no native carrier; keep it on the tile-2 pow2-padded Z24
       * layout (the depth image layout) instead of the linear 2D path:
       * linear D16-carrier surfaces drop GPU depth writes. */
      struct loong_resource layout = {0};
      struct pipe_resource arr_tmpl = *tmpl;
      arr_tmpl.target = PIPE_TEXTURE_2D_ARRAY;
      if (loong_array_mip_layout(&arr_tmpl, &layout)) {
         struct pipe_resource *pres = loong_resource_allocate(
            pscreen, tmpl, layout.stride, layout.layout_size,
            DRM_FORMAT_MOD_INVALID);
         if (pres) {
            struct loong_resource *resource = loong_resource(pres);
            resource->tiling_mode = layout.tiling_mode;
            resource->power_of_two_pad = layout.power_of_two_pad;
            resource->tiled = layout.tiled;
            resource->array_stride = layout.array_stride;
            memcpy(resource->levels, layout.levels,
                   sizeof(resource->levels));
            return pres;
         }
      }
   }

   const unsigned block_size =
      util_format_get_blocksize(loong_storage_format(tmpl->format));
   if (!block_size || tmpl->width0 > UINT32_MAX / 2)
      return NULL;
   const uint32_t pitch = util_next_power_of_two(MAX2(tmpl->width0, 64));
   if (pitch > UINT32_MAX / block_size)
      return NULL;
   const uint32_t stride = pitch * block_size;
   struct pipe_resource layout_template = *tmpl;
   if (loong_depth_format_supported(tmpl->format)) {
      layout_template.height0 =
         util_next_power_of_two(MAX2(tmpl->height0, 64));
      if (!layout_template.height0)
         return NULL;
   } else {
      /* LOONG_ALLOC_TILE_PAD (default 1): a colour image that is used as a
       * render target - every blit destination is - is written a 4-row tile
       * at a time, so a one-row image has to own the tile it is written
       * through.  The pitch here is the power-of-two one (513 -> 1024 texels
       * = a 16 KB row for RGBA32F), so a one-row allocation is exactly one
       * row and a write to y=1 lands past the end of the BO, which faults
       * the GPU.  0 restores the unpadded height. */
      static int tile_pad = -1;

      if (tile_pad < 0)
         tile_pad = debug_get_bool_option("LOONG_ALLOC_TILE_PAD", true) ? 1 : 0;
      /* Only the plain 2D image: a layered target derives its slice stride
       * from the level size, so growing the height there moves every
       * slice. */
      if (tile_pad && tmpl->target == PIPE_TEXTURE_2D && tmpl->array_size == 1 &&
          tmpl->depth0 == 1)
         layout_template.height0 =
            ALIGN_POT(MAX2(tmpl->height0, 1), LOONG_TILE2_HEIGHT);
   }
   uint64_t layout_size;
   if (!loong_linear_image_layout(&layout_template, stride, 0, &layout_size))
      return NULL;
   struct pipe_resource *pres = loong_resource_allocate(
      pscreen, tmpl, stride, layout_size, DRM_FORMAT_MOD_LINEAR);
   if (pres) {
      struct loong_format_info format;
      if (loong_resource_get_format_info(tmpl->format, &format))
         loong_resource(pres)->tiling_mode = format.tiling_mode;
   }
   return pres;
}

static struct pipe_resource *
loong_resource_create_with_modifiers(struct pipe_screen *pscreen,
                                     const struct pipe_resource *tmpl,
                                     const uint64_t *modifiers, int count)
{
   if (!modifiers)
      return loong_resource_create(pscreen, tmpl);
   if (!tmpl || tmpl->nr_samples > 1 || tmpl->last_level ||
       tmpl->array_size != 1 || count <= 0)
      return NULL;
   for (int i = 0; i < count; i++) {
      if (modifiers[i] == DRM_FORMAT_MOD_LINEAR)
         return loong_resource_create(pscreen, tmpl);
   }
   return NULL;
}

static struct pipe_resource *
loong_resource_from_handle(struct pipe_screen *pscreen,
                           const struct pipe_resource *tmpl,
                           struct winsys_handle *handle, unsigned usage)
{
   /* LOONG_TRACE_FROM_HANDLE names the gate that refused an import: an
    * EGL_BAD_ALLOC from eglCreateImageKHR is otherwise indistinguishable from
    * a format the driver never accepted (ext_image_dma_buf_import-sample_xyuv
    * and its family failed exactly that way). */
   if (loong_dbg.trace_from_handle) {
      fprintf(stderr,
              "loong: from_handle fmt=%s target=%u array=%u last=%u samples=%u "
              "template_ok=%d format_ok=%d handle=%d plane=%u layer=%u type=%u "
              "mod=%llu\n",
              util_format_short_name(tmpl->format), (unsigned)tmpl->target,
              tmpl->array_size, tmpl->last_level, tmpl->nr_samples,
              (int)loong_image_template_supported(tmpl),
              (int)loong_color_format_supported(tmpl->format),
              handle != NULL, handle ? handle->plane : 0,
              handle ? handle->layer : 0, handle ? handle->type : 0,
              (unsigned long long)(handle ? handle->modifier : 0));
   }
   if (!loong_image_template_supported(tmpl) ||
       tmpl->nr_samples > 1 ||
       tmpl->target == PIPE_TEXTURE_3D || tmpl->array_size != 1 ||
       tmpl->last_level ||
       !loong_color_format_supported(tmpl->format) || !handle || handle->plane ||
       handle->layer ||
       (handle->type != WINSYS_HANDLE_TYPE_SHARED &&
        handle->type != WINSYS_HANDLE_TYPE_FD &&
        handle->type != WINSYS_HANDLE_TYPE_KMS) ||
       (handle->modifier != DRM_FORMAT_MOD_INVALID &&
        handle->modifier != DRM_FORMAT_MOD_LINEAR))
      return NULL;

   uint64_t layout_size;
   if (!loong_linear_image_layout(tmpl, handle->stride, handle->offset,
                                  &layout_size)) {
      if (loong_dbg.trace_from_handle)
         fprintf(stderr, "loong: from_handle layout rejected stride=%u off=%llu\n",
                 handle->stride, (unsigned long long)handle->offset);
      return NULL;
   }

   struct loong_screen *screen = loong_screen(pscreen);
   struct loong_resource *resource = CALLOC_STRUCT(loong_resource);
   if (!resource)
      return NULL;
   /* The application's handle names the imported BO: never replace it. */
   resource->imported = true;

   enum loong_bo_handle_type type =
      handle->type == WINSYS_HANDLE_TYPE_FD ? LOONG_BO_HANDLE_FD
      : handle->type == WINSYS_HANDLE_TYPE_KMS ? LOONG_BO_HANDLE_KMS
                                               : LOONG_BO_HANDLE_SHARED;
   uint64_t bo_size = 0;
   int ret = screen->ws->bo_import(screen->ws, type, handle->handle,
                                   handle->size,
                                   &resource->bo, &bo_size);
   if (ret || !resource->bo || bo_size < layout_size) {
      if (resource->bo)
         screen->ws->bo_destroy(resource->bo);
      FREE(resource);
      return NULL;
   }

   const struct loong_winsys_info *info = screen->ws->get_info(screen->ws);
   ret = screen->ws->va_alloc(screen->ws, bo_size, info->min_alignment,
                              &resource->va, &resource->gpu_address);
   if (ret || !resource->va)
      goto fail_imported_bo;
   ret = screen->ws->bo_va_map(resource->bo, 0, bo_size, resource->va,
                               LOONG_VA_READ | LOONG_VA_WRITE);
   if (ret)
      goto fail_imported_va;

   resource->base = *tmpl;
   resource->base.screen = pscreen;
   resource->base.bind |= PIPE_BIND_SHARED | PIPE_BIND_LINEAR;
   pipe_reference_init(&resource->base.reference, 1);
   resource->modifier = DRM_FORMAT_MOD_LINEAR;
   resource->offset = handle->offset;
   resource->stride = handle->stride;
   resource->layout_size = layout_size;
   resource->alloc_size = bo_size;
   /* The imported buffer keeps the tiling mode of its format.  The handle
    * names memory somebody else allocated, and the modifier check above
    * accepts only DRM_FORMAT_MOD_LINEAR, but the render-target and image
    * descriptors (loong_state_abi.c: tiling_index) take the shape from here,
    * and describing a window buffer as linear makes the driver's address
    * arithmetic disagree with what the GPU is told. */
   struct loong_format_info format;
   if (loong_resource_get_format_info(tmpl->format, &format))
      resource->tiling_mode = format.tiling_mode;
   resource->levels[0] = (struct loong_resource_level) {
      .offset = 0,
      .size = layout_size - handle->offset,
      .stride = handle->stride,
      .width = tmpl->width0,
      .height = tmpl->height0,
   };
   return &resource->base;

fail_imported_va:
   screen->ws->va_free(resource->va);
fail_imported_bo:
   screen->ws->bo_destroy(resource->bo);
   FREE(resource);
   return NULL;
}

/* The current adapter requires local producers to be idle at first export.
 * Submit the caller's relevant pending batch and wait recorded accesses only;
 * unrelated queued work stays deferred. NULL context and EXPLICIT_FLUSH leave
 * producer synchronization to the caller. The latter is metadata export, not
 * permission to use the contents before flush_resource and external handoff. */
static bool
loong_resource_prepare_export(struct pipe_screen *screen, struct pipe_context *pctx,
                               struct pipe_resource *resource, unsigned usage)
{
   if (resource->screen != screen || (pctx && pctx->screen != screen)) return false;
   if (!pctx) return true;
   struct loong_context *ctx = loong_context(pctx);
   if (ctx->lost || ctx->acceptance_unknown || loong_context_failed(ctx)) return false;
   if (usage & PIPE_HANDLE_USAGE_EXPLICIT_FLUSH) return true;
   if (!loong_batch_wait_server_sync(ctx, UINT64_C(5000000000))) return false;
   struct loong_bo *bo = loong_resource(resource)->bo;
   if (loong_batch_has_pending(ctx) && loong_batch_pending_references_bo(ctx, bo) &&
       !loong_batch_flush_site(ctx, LOONG_FLUSH_SITE_RESOURCE)) return false;
   struct loong_bo_access_result result;
   return loong_screen_bo_access_wait(loong_screen(screen), bo, ctx, false,
                                       UINT64_C(5000000000), &result) >= 0;
}

static bool
loong_resource_get_handle(struct pipe_screen *pscreen,
                          struct pipe_context *pctx,
                          struct pipe_resource *pres,
                          struct winsys_handle *handle, unsigned usage)
{
   if (!pres || !loong_image_target_supported(pres->target) ||
       pres->target == PIPE_TEXTURE_3D || loong_layered_target(pres->target) ||
       pres->nr_samples > 1 || loong_resource(pres)->tiled || !handle ||
       handle->plane ||
       handle->layer ||
       (handle->type != WINSYS_HANDLE_TYPE_SHARED &&
        handle->type != WINSYS_HANDLE_TYPE_FD &&
        handle->type != WINSYS_HANDLE_TYPE_KMS))
      return false;

   struct loong_screen *screen = loong_screen(pscreen);
   struct loong_resource *resource = loong_resource(pres);
   enum loong_bo_handle_type type =
      handle->type == WINSYS_HANDLE_TYPE_FD ? LOONG_BO_HANDLE_FD
      : handle->type == WINSYS_HANDLE_TYPE_KMS ? LOONG_BO_HANDLE_KMS
                                               : LOONG_BO_HANDLE_SHARED;
   uint32_t exported = 0;
   /* A KMS handle is local to this DRM file.  It is consumed by the
    * framebuffer path, which supplies its own reservation/fence handoff;
    * it is not a dma-buf export and must not wait on persistent VM_BIND
    * residency.  Shared/FD handles still use the external ownership path. */
   if ((type != LOONG_BO_HANDLE_KMS &&
        !loong_resource_prepare_export(pscreen, pctx, pres, usage)) ||
       screen->ws->bo_export(resource->bo, type, &exported))
      return false;
   resource->base.bind |= PIPE_BIND_SHARED;

   handle->handle = exported;
   handle->stride = resource->stride;
   handle->array_stride = resource->layout_size - resource->offset;
   handle->image_stride = resource->layout_size - resource->offset;
   handle->offset = resource->offset;
   handle->format = pres->format;
   handle->modifier = resource->modifier;
   handle->size = screen->ws->bo_get_size(resource->bo);
   return true;
}

static bool
loong_resource_get_param(struct pipe_screen *pscreen,
                         struct pipe_context *pctx,
                         struct pipe_resource *pres, unsigned plane,
                         unsigned layer, unsigned level,
                         enum pipe_resource_param param, unsigned usage,
                         uint64_t *value)
{
   if (!pres || !value || plane || level > pres->last_level ||
       pres->nr_samples > 1 || !loong_image_target_supported(pres->target))
      return false;

   struct loong_resource *resource = loong_resource(pres);
   uint64_t layer_offset;
   if (!loong_resource_layer_offset(resource, level, layer, &layer_offset))
      return false;
   switch (param) {
   case PIPE_RESOURCE_PARAM_NPLANES:
      *value = 1;
      return true;
   case PIPE_RESOURCE_PARAM_STRIDE:
      *value = resource->levels[level].stride;
      return true;
   case PIPE_RESOURCE_PARAM_OFFSET:
      *value = resource->offset + layer_offset;
      return true;
   case PIPE_RESOURCE_PARAM_MODIFIER:
      *value = resource->modifier;
      return true;
   case PIPE_RESOURCE_PARAM_LAYER_STRIDE:
      *value = loong_layered_target(pres->target)
                  ? resource->array_stride : resource->levels[level].size;
      return true;
   case PIPE_RESOURCE_PARAM_HANDLE_TYPE_SHARED:
   case PIPE_RESOURCE_PARAM_HANDLE_TYPE_FD: {
      if (resource->tiled || loong_layered_target(pres->target))
         return false;
      struct loong_screen *screen = loong_screen(pscreen);
      enum loong_bo_handle_type type =
         param == PIPE_RESOURCE_PARAM_HANDLE_TYPE_FD
            ? LOONG_BO_HANDLE_FD
            : LOONG_BO_HANDLE_SHARED;
      uint32_t exported = 0;
      if (!loong_resource_prepare_export(pscreen, pctx, pres, usage) ||
          screen->ws->bo_export(resource->bo, type, &exported))
         return false;
      resource->base.bind |= PIPE_BIND_SHARED;
      *value = exported;
      return true;
   }
   default:
      return false;
   }
}

static void
loong_query_dmabuf_modifiers(struct pipe_screen *screen,
                             enum pipe_format format, int max,
                             uint64_t *modifiers,
                             unsigned int *external_only, int *count)
{
   if (!count)
      return;
   *count = 0;
   if (!loong_color_format_supported(format))
      return;
   if (max == 0) {
      *count = 1;
      return;
   }
   if (max < 0 || !modifiers)
      return;
   modifiers[0] = DRM_FORMAT_MOD_LINEAR;
   if (external_only)
      external_only[0] = 0;
   *count = 1;
}

static bool
loong_is_dmabuf_modifier_supported(struct pipe_screen *screen,
                                   uint64_t modifier,
                                   enum pipe_format format,
                                   bool *external_only)
{
   if (external_only)
      *external_only = false;
   return modifier == DRM_FORMAT_MOD_LINEAR &&
          loong_color_format_supported(format);
}

static void
loong_resource_free(struct loong_screen *screen,
                    struct loong_resource *resource)
{
   /* The fence a submission carries is a command-processor event and retires
    * ahead of the graphics pipe, so "fence signalled" is not "done reading".
    * LOONG_FREE_GRACE_US delays the VA unmap by that many microseconds to
    * measure that window; 0 (the default) unmaps immediately. */
   const unsigned grace_us =
      (unsigned)debug_get_num_option("LOONG_FREE_GRACE_US", 0);
   if (grace_us)
      os_time_sleep(grace_us);

   int ret = screen->ws->bo_va_unmap(resource->bo, 0,
                                     resource->alloc_size, resource->va);
   if (ret) {
      loong_loge("resource VA unmap failed (%d); retaining BO and VA", ret);
      FREE(resource);
      return;
   }
   ret = screen->ws->va_free(resource->va);
   if (ret) {
      loong_loge("resource VA free failed (%d); retaining BO", ret);
      FREE(resource);
      return;
   }
   /* Pairs replaced by a discard rename are still mapped for the in-flight
    * command streams that name their address; wait them out, then free. */
   loong_resource_retired_drain(screen, resource, true);
   /* The BO address dies here; drop its access record so a later allocation
    * that reuses the address does not inherit fences from this one. */
   loong_screen_bo_access_forget(screen, resource->bo);
   screen->ws->bo_destroy(resource->bo);
   FREE(resource);
}

/* Free every resource whose destruction was parked.  The caller must have
 * established that no pending batch and no in-flight submission can still
 * read them (loong_batch_wait_all does exactly that). */
/* Free one retired BO/VA pair.  The VA was mapped for the whole allocation at
 * creation, exactly like the current pair. */
static void
loong_retired_alloc_free(struct loong_screen *screen,
                         struct loong_retired_alloc *retired)
{
   struct loong_winsys *ws = screen->ws;
   for (unsigned i = 0; i < retired->fence_count; ++i)
      ws->fence_reference(&retired->fence[i], NULL);
   ws->bo_va_unmap(retired->bo, 0, retired->size, retired->va);
   ws->va_free(retired->va);
   loong_screen_bo_access_forget(screen, retired->bo);
   ws->bo_destroy(retired->bo);
   FREE(retired);
}

void
loong_resource_retired_drain(struct loong_screen *screen,
                             struct loong_resource *resource, bool wait)
{
   if (!resource)
      return;
   struct loong_retired_alloc **link = &resource->retired;
   while (*link) {
      struct loong_retired_alloc *retired = *link;
      bool ready = true;
      for (unsigned i = 0; i < retired->fence_count && ready; ++i) {
         bool signaled = false;
         if (screen->ws->fence_wait(retired->fence[i],
                                    wait ? UINT64_C(500000000) : 0,
                                    &signaled) ||
             !signaled)
            ready = false;
      }
      if (!ready) {
         link = &retired->next;
         continue;
      }
      *link = retired->next;
      loong_retired_alloc_free(screen, retired);
   }
}

/* Write-discard rename.  Give the buffer a fresh BO/VA pair so a CPU write
 * over contents the caller discarded does not have to wait for anything:
 * in-flight command streams keep naming (and reading/writing) the old
 * address, which stays mapped until their fences signal.  The resource's own
 * layout metadata (level offsets, strides, tile2 shape) is
 * address-independent, so only bo/va/gpu_address change. */
bool
loong_resource_rename_bo(struct loong_context *ctx,
                         struct loong_resource *resource)
{
   if (!ctx || !resource || resource->base.target != PIPE_BUFFER ||
       resource->imported || (resource->base.bind & PIPE_BIND_SHARED) ||
       resource->map_count || !resource->bo ||
       !resource->alloc_size)
      return false;
   struct loong_screen *screen = loong_screen(ctx->base.screen);
   struct loong_winsys *ws = screen->ws;

   /* The pending batch may already carry the old address in its state blocks;
    * submit it first so the tracker (and therefore the retired entry) covers
    * it.  This is a submit, not a wait - that is the whole point. */
   if (loong_batch_has_pending(ctx) &&
       !loong_batch_flush_site(ctx, LOONG_FLUSH_SITE_RESOURCE))
      return false;

   /* Retire what is already done, and bound the number of pinned pairs: each
    * one costs a VA until its fences signal. */
   loong_resource_retired_drain(screen, resource, false);
   unsigned pinned = 0;
   for (struct loong_retired_alloc *r = resource->retired; r; r = r->next)
      pinned++;
   if (pinned >= 8)
      loong_resource_retired_drain(screen, resource, true);

   struct loong_retired_alloc *retired = CALLOC_STRUCT(loong_retired_alloc);
   if (!retired)
      return false;
   retired->fence_count = loong_screen_bo_access_retain(
      screen, resource->bo, retired->fence, ARRAY_SIZE(retired->fence));
   if (retired->fence_count > ARRAY_SIZE(retired->fence)) {
      /* Never rename with only a truncated subset of still-live readers.
       * They may keep using the old VA long after this resource moves. */
      for (unsigned i = 0; i < ARRAY_SIZE(retired->fence); ++i)
         ws->fence_reference(&retired->fence[i], NULL);
      FREE(retired);
      return false;
   }

   const unsigned bo_flags =
      LOONG_BO_CPU_ACCESS |
      (resource->base.nr_samples == 4 && !LOONG_DBG(LOONG_DBG_NO_USWC)
          ? LOONG_BO_USWC : 0);
   struct loong_bo *new_bo = NULL;
   struct loong_va *new_va = NULL;
   uint64_t new_address = 0;
   if (ws->bo_create(ws, resource->alloc_size, ws->get_info(ws)->min_alignment,
                     LOONG_BO_DOMAIN_GTT, bo_flags, &new_bo) ||
       !new_bo || ws->bo_get_size(new_bo) < resource->alloc_size)
      goto fail_bo;
   if (ws->va_alloc(ws, resource->alloc_size, resource->alloc_alignment,
                    &new_va, &new_address) ||
       !new_va)
      goto fail_va;
   if (ws->bo_va_map(new_bo, 0, resource->alloc_size, new_va,
                     LOONG_VA_READ | LOONG_VA_WRITE))
      goto fail_va;

   retired->bo = resource->bo;
   retired->va = resource->va;
   retired->gpu_address = resource->gpu_address;
   retired->size = resource->alloc_size;
   retired->next = resource->retired;
   resource->retired = retired;
   resource->bo = new_bo;
   resource->va = new_va;
   resource->gpu_address = new_address;
   ctx->stats.discard_renames++;
   ctx->stats.discard_rename_bytes += resource->alloc_size;
   return true;

fail_va:
   if (new_va)
      ws->va_free(new_va);
fail_bo:
   if (new_bo)
      ws->bo_destroy(new_bo);
   for (unsigned i = 0; i < retired->fence_count; ++i)
      ws->fence_reference(&retired->fence[i], NULL);
   FREE(retired);
   return false;
}

void
loong_screen_park_alloc(struct loong_screen *screen, struct loong_bo *bo,
                        struct loong_va *va, uint64_t size)
{
   if (!screen || (!bo && !va))
      return;
   struct loong_parked_alloc *parked = CALLOC_STRUCT(loong_parked_alloc);

   if (!parked) {
      /* Out of memory is not a reason to free something the GPU may still
       * name: leak it rather than fault. */
      return;
   }
   parked->bo = bo;
   parked->va = va;
   parked->size = size;
   parked->mapped = bo && va;
   parked->park_seq = screen->submit_seq;
   simple_mtx_lock(&screen->parked_alloc_lock);
   parked->next = screen->parked_allocs;
   screen->parked_allocs = parked;
   simple_mtx_unlock(&screen->parked_alloc_lock);
}

/* Release the parked BO/VA pairs whose retirement grace has run.  Same clock
 * and same distance as a parked resource: the fence signals on the command
 * processor, the pipe lags it, and the packets/IB that name this VA are still
 * in the pipe for that long. */
static void
loong_screen_drain_parked_allocs(struct loong_screen *screen, bool force)
{
   simple_mtx_lock(&screen->parked_alloc_lock);
   struct loong_parked_alloc *list = screen->parked_allocs;
   screen->parked_allocs = NULL;
   simple_mtx_unlock(&screen->parked_alloc_lock);
   if (!list)
      return;

   struct loong_winsys *ws = screen->ws;
   struct loong_parked_alloc *keep_head = NULL, *keep_tail = NULL;

   while (list) {
      struct loong_parked_alloc *next = list->next;

      list->next = NULL;
      if (!force && screen->retired_seq < list->park_seq + loong_dbg.arg_grace) {
         if (keep_tail)
            keep_tail->next = list;
         else
            keep_head = list;
         keep_tail = list;
         list = next;
         continue;
      }
      if (list->mapped) {
         if (ws->bo_va_unmap(list->bo, 0, list->size, list->va))
            goto keep;
         list->mapped = false;
      }
      if (list->va) {
         if (ws->va_free(list->va))
            goto keep;
         list->va = NULL;
      }
      if (list->bo)
         ws->bo_destroy(list->bo);
      FREE(list);
      list = next;
      continue;

   keep:
      /* A failed UNMAP or VA release cannot turn into BO close.  Retain the
       * complete node so a later drain retries without a dangling VA/BO. */
      if (keep_tail)
         keep_tail->next = list;
      else
         keep_head = list;
      keep_tail = list;
      list = next;
   }
   if (keep_head) {
      simple_mtx_lock(&screen->parked_alloc_lock);
      keep_tail->next = screen->parked_allocs;
      screen->parked_allocs = keep_head;
      simple_mtx_unlock(&screen->parked_alloc_lock);
   }
}

static void
loong_screen_release_locked(struct loong_screen *screen, bool force);

void
loong_screen_release_parked(struct loong_screen *screen)
{
   if (!screen)
      return;
   loong_screen_release_locked(screen, true);
}

void
loong_screen_drain_pending_destroy(struct loong_screen *screen)
{
   if (!screen)
      return;
   loong_screen_release_locked(screen, false);
}

/* One release pass.  @force skips the retirement grace: the only caller that
 * sets it is the last context leaving the screen (and the screen destroy that
 * follows), where no submission exists any more - loong_draw_fini() flushed and
 * waited, and there is no context left to queue another one. */
static void
loong_screen_release_locked(struct loong_screen *screen, bool force)
{
   /* Batch residency and in-flight records are inspected under context_lock.
    * Resource references keep the exact VA alive through retirement. */
   /* The parked BO/VA pairs use the same clock and the same distance, and
    * they are drained first: they are the ones a submission still names by
    * address. */
   loong_screen_drain_parked_allocs(screen, force);

   simple_mtx_lock(&screen->pending_destroy_lock);
   struct loong_resource *resource = screen->pending_destroy;
   if (force) {
      for (unsigned i = 0; i < ARRAY_SIZE(screen->resource_cache); i++) {
         struct loong_resource *cached = screen->resource_cache[i];
         if (cached) {
            screen->resource_cache[i] = NULL;
            cached->pending_destroy_next = resource;
            resource = cached;
         }
      }
   }
   screen->pending_destroy = NULL;
   simple_mtx_unlock(&screen->pending_destroy_lock);
   if (!resource)
      return;

   struct loong_resource *keep_head = NULL, *keep_tail = NULL;
   /* An idle client never runs the submission grace out, so its imported
    * (dma-buf) resources are released on a drained screen instead.  The X
    * server is that shape: it holds one imported window pixmap, destroys it
    * while the client exits, and then submits nothing for a long time. */
   const bool drained = loong_batch_screen_drained(screen);
   simple_mtx_lock(&screen->context_lock);
   while (resource) {
      struct loong_resource *next = resource->pending_destroy_next;
      bool referenced = false;
      if (resource->bo) {
         /* A batch that has not been submitted owns a reference no fence
          * covers yet, and a submitted one is covered by the fence the
          * submission carries - loong_batch_bo_referenced asks both. */
         for (struct loong_context *ctx = screen->contexts; ctx;
              ctx = ctx->next_context) {
            if (loong_batch_bo_referenced(ctx, resource->bo)) {
               referenced = true;
               break;
            }
         }
      }
      /* A signalled fence is not "the pipe is done with it".  The LG200 fence
       * is a command-processor fence and leads the graphics pipe by several
       * submissions, so a BO freed the moment its fence signals can still be
       * read - the kernel then reports "fault vmid N has no submission in
       * this ring's log" right after the fence.  Freeing it only after
       * LOONG_ARG_GRACE further submissions have retired is the distance the
       * arena pool uses.
       *
       * The cost is bounded: the clock advances on every submission, so a
       * workload keeps draining the list, and a client that goes idle leaves a
       * few BOs parked until its next submission - which is memory, not a
       * fault. */
      if (!force && !referenced && resource->park_seq &&
          !(drained && resource->imported) &&
          screen->retired_seq < resource->park_seq + loong_dbg.arg_grace)
         referenced = true;
      if (referenced) {
         resource->pending_destroy_next = NULL;
         if (keep_tail)
            keep_tail->pending_destroy_next = resource;
         else
            keep_head = resource;
         keep_tail = resource;
      } else {
         /* Drop the context lock while tearing the resource down: the BO
          * destroy waits for the GPU, and no context walk needs to see this
          * resource again. */
         simple_mtx_unlock(&screen->context_lock);
         if (!force && screen->ws->get_info(screen->ws)->has_bpipe_queue &&
             !resource->imported && !resource->retired && !resource->map_count &&
             loong_cacheable_resource(&resource->base, resource->alloc_size)) {
            loong_screen_bo_access_forget(screen, resource->bo);
            simple_mtx_lock(&screen->pending_destroy_lock);
            for (unsigned i = 0; i < ARRAY_SIZE(screen->resource_cache); i++) {
               if (!screen->resource_cache[i]) {
                  screen->resource_cache[i] = resource;
                  resource = NULL;
                  break;
               }
            }
            simple_mtx_unlock(&screen->pending_destroy_lock);
         }
         if (resource)
            loong_resource_free(screen, resource);
         simple_mtx_lock(&screen->context_lock);
      }
      resource = next;
   }
   simple_mtx_unlock(&screen->context_lock);

   /* Whatever a submission still references stays parked for a later drain;
    * that drain runs on every submission, so the list cannot grow while a
    * workload keeps submitting. */
   if (keep_head) {
      simple_mtx_lock(&screen->pending_destroy_lock);
      keep_tail->pending_destroy_next = screen->pending_destroy;
      screen->pending_destroy = keep_head;
      simple_mtx_unlock(&screen->pending_destroy_lock);
   }
}

static void
loong_resource_destroy(struct pipe_screen *pscreen,
                       struct pipe_resource *pres)
{
   struct loong_screen *screen = loong_screen(pscreen);
   struct loong_resource *resource = loong_resource(pres);

   /* Every queued draw retains its resource until submission retirement.
    * Destruction must not submit work on another context's thread. Park
    * the dying resource and let the owning contexts advance retirement. */
   simple_mtx_lock(&screen->pending_destroy_lock);
   /* The drain counts the retirement grace from here, not from "the fence
    * signalled": the submission that names this BO is already in flight, and
    * its fence leads the graphics pipe by a few submissions. */
   resource->park_seq = screen->submit_seq;
   resource->pending_destroy_next = screen->pending_destroy;
   screen->pending_destroy = resource;
   simple_mtx_unlock(&screen->pending_destroy_lock);

   /* Try to release it (and everything else waiting) right away: a client that
    * only destroys and never submits - the X server dropping one imported
    * window pixmap per test - has no other drain trigger. */
   loong_screen_drain_pending_destroy(screen);
}


void
loong_resource_screen_init(struct pipe_screen *screen)
{
   screen->resource_create = loong_resource_create;
   screen->resource_create_with_modifiers =
      loong_resource_create_with_modifiers;
   screen->resource_from_handle = loong_resource_from_handle;
   screen->resource_destroy = loong_resource_destroy;
   screen->resource_get_handle = loong_resource_get_handle;
   screen->resource_get_param = loong_resource_get_param;
   screen->query_dmabuf_modifiers = loong_query_dmabuf_modifiers;
   screen->is_dmabuf_modifier_supported =
      loong_is_dmabuf_modifier_supported;
}

void
loong_resource_context_init(struct pipe_context *pctx)
{
   pctx->texture_subdata = u_default_texture_subdata;
   pctx->resource_release = u_default_resource_release;
   loong_transfer_context_init(pctx);
}
