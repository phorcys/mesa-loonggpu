/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loong_draw.h"

#include "loong_batch.h"
#include "loong_xfb.h"
#include "loong_blit.h"
#include "loonggpu/common/loong_cmd.h"
#include "loonggpu/common/loong_descriptor.h"
#include "loonggpu/common/loong_pipeline_abi.h"
#include "loonggpu/compiler/lco_flags.h"
#include "loonggpu/common/loong_shader_abi.h"
#include "loong_context.h"
#include "loong_context_error.h"
#include "loong_debug.h"
#include "loong_program.h"
#include "loong_resource.h"
#include "loong_screen.h"
#include "loong_transfer.h"
#include "loong_state.h"
#include "util/u_debug.h"
#include "util/u_dual_blend.h"
#include "util/u_framebuffer.h"
#include "util/u_helpers.h"
#include "util/u_inlines.h"
#include "util/u_prim.h"
#include "util/format/u_format.h"
#include "util/u_math.h"
#include "util/u_pack_color.h"
#include "util/u_memory.h"
#include "util/u_call_once.h"
#include "util/u_upload_mgr.h"
#include "util/os_time.h"

#include <errno.h>
#include <stdatomic.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

/* LOONG_RT_DEPTH overrides the attachment depth field.  It is a debug
 * override, latched once by loong_debug_init() at screen creation; the draw
 * path only reads loong_dbg.rt_depth. */


/* GL counts PRIMITIVES_GENERATED after quads/polygon tessellation and
 * with the line-loop closing segment: 2 quads generate 4 triangles, a
 * line loop of n vertices generates n lines. */
static uint64_t
loong_tessellated_prim_count(enum mesa_prim mode, uint64_t vertices)
{
   switch (mode) {
   case MESA_PRIM_QUADS:
      return vertices / 4 * 2;
   case MESA_PRIM_QUAD_STRIP:
      return vertices >= 4 ? (vertices / 2 - 1) * 2 : 0;
   case MESA_PRIM_POLYGON:
      return vertices >= 3 ? vertices - 2 : 0;
   case MESA_PRIM_LINE_LOOP:
      return vertices >= 2 ? vertices : 0;
   default:
      return u_prims_for_vertices(mode, (unsigned)vertices);
   }
}


static unsigned
loong_vertices_for_prim_count(enum mesa_prim mode, unsigned prims)
{
   const struct u_prim_vertex_count *info = u_prim_vertex_count(mode);
   if (!info || !prims)
      return 0;
   unsigned vertices = info->min + (prims - 1) * info->incr;
   if (mode == MESA_PRIM_LINE_LOOP && prims > 1)
      vertices++;
   return vertices;
}

/* Restart readers check the range before acquiring storage. End
 * this lease before recursive draws/uploads or acquiring another resource. */
static bool
loong_map_indices(struct loong_context *ctx, const struct pipe_draw_info *info,
                   const struct pipe_draw_start_count_bias *draw,
                   struct loong_cpu_map *map, const uint8_t **bytes)
{
   struct loong_resource *resource = loong_resource(info->index.resource);
   const uint64_t start = (uint64_t)draw->start * info->index_size;
   const uint64_t size = (uint64_t)draw->count * info->index_size;
   if (!resource || resource->base.target != PIPE_BUFFER ||
       (info->index_size != 2 && info->index_size != 4) ||
       start > resource->base.width0 || size > resource->base.width0 - start ||
       resource->offset > resource->alloc_size ||
       start > resource->alloc_size - resource->offset ||
       size > resource->alloc_size - resource->offset - start) {
      loong_context_latch_error(ctx, -EINVAL, "CPU index range");
      return false;
   }
   if (!loong_uploads_end(ctx) ||
       !loong_batch_sync_bo_for_cpu_access(ctx, resource->bo, LOONG_CPU_ACCESS_READ) ||
       !loong_cpu_map_begin(ctx, resource, LOONG_CPU_READ, map)) return false;
   *bytes = (const uint8_t *)map->ptr + resource->offset + start;
   return true;
}

/* Count real input primitives in an indexed draw whose restart index is
 * handled by the hardware (native GS-XFB restart path). */
static bool
loong_count_restart_primitives(struct loong_context *ctx,
                               const struct pipe_draw_info *info,
                               const struct pipe_draw_start_count_bias *draw,
                               unsigned *primitive_count)
{
   struct loong_cpu_map map;
   const uint8_t *base;
   if (!loong_map_indices(ctx, info, draw, &map, &base)) return false;

   unsigned primitives = 0;
   unsigned run = 0;
   for (unsigned i = 0; i < draw->count; ++i) {
      uint64_t index;
      if (info->index_size == 2)
         index = ((const uint16_t *)base)[i];
      else if (info->index_size == 4)
         index = ((const uint32_t *)base)[i];
      else {
         loong_cpu_map_end(ctx, &map);
         return false;
      }
      if (index == info->restart_index) {
         primitives += u_prims_for_vertices(info->mode, run);
         run = 0;
      } else {
         run++;
      }
   }
   primitives += u_prims_for_vertices(info->mode, run);
   if (!loong_cpu_map_end(ctx, &map)) return false;
   *primitive_count = primitives;
   return true;
}

/* Fixed-index primitive restart is split CPU-side into one ordinary
 * submission per restart-free segment (the draw path has no restart
 * packet). */
static void
loong_emit_primitive_restart_segments(struct pipe_context *pctx,
                                      const struct pipe_draw_info *info,
                                      const struct pipe_draw_start_count_bias *draw)
{
   struct loong_context *ctx = loong_context(pctx);
   /* The segment walk below reads the indices itself, so it accepts only the
    * widths it can read; the count path refuses the same set. */
   if (info->index_size != 2 && info->index_size != 4) {
      ctx->draw_failures++;
      return;
   }

   struct loong_cpu_map map;
   const uint8_t *base;
   if (!loong_map_indices(ctx, info, draw, &map, &base)) {
      ctx->draw_failures++;
      return;
   }
   /* At most count restart-free segments; use size_t before arithmetic. */
   struct pipe_draw_start_count_bias *segments =
      calloc((size_t)draw->count + 1, sizeof(*segments));
   if (!segments) {
      loong_cpu_map_end(ctx, &map);
      loong_context_latch_error(ctx, -ENOMEM, "restart segments");
      ctx->draw_failures++;
      return;
   }
   unsigned segment_count = 0;
   unsigned segment_start = draw->start;
   for (unsigned i = 0; i < draw->count; ++i) {
      uint64_t index;
      if (info->index_size == 2)
         index = ((const uint16_t *)base)[i];
      else
         index = ((const uint32_t *)base)[i];
      if (index != info->restart_index)
         continue;

      if (i > segment_start - draw->start) {
         segments[segment_count++] = (struct pipe_draw_start_count_bias) {
            .start = segment_start,
            .count = i - (segment_start - draw->start),
         };
      }
      segment_start = draw->start + i + 1;
   }
   if (segment_start - draw->start < draw->count) {
      segments[segment_count++] = (struct pipe_draw_start_count_bias) {
         .start = segment_start,
         .count = draw->count - (segment_start - draw->start),
      };
   }
   if (!loong_cpu_map_end(ctx, &map)) {
      free(segments);
      ctx->draw_failures++;
      return;
   }

   struct pipe_draw_info segment_info = *info;
   segment_info.primitive_restart = false;
   for (unsigned i = 0; i < segment_count; ++i) {
      struct pipe_draw_start_count_bias segment_draw = *draw;
      segment_draw.start = segments[i].start;
      segment_draw.count = segments[i].count;
      loong_draw_vbo(pctx, &segment_info, 0, NULL, &segment_draw, 1);
   }
   free(segments);
}

/* Capture the compare function of every unit the stage may read a cube
 * shadow from; the variant compiles the comparison in (see
 * loong_shader_key.shadow_compare).  Only PIPE_TEXTURE_CUBE units are
 * captured: loong_emulate_cube_shadow() is the only consumer and it only runs
 * when every shadow sample of the shader is a cube, so array/1D/2D shadows
 * keep the hardware comparison and never read this key.  Both the vertex and
 * the fragment key are filled (the emulation covers both stages). */
static void
loong_key_fill_shadow_compare(struct loong_context *ctx,
                              enum mesa_shader_stage stage,
                              struct loong_shader_key *key)
{
   key->shadow_float_mask = 0;
   for (unsigned i = 0; i < LOONG_MAX_TEXTURE_SAMPLERS; ++i) {
      const struct pipe_sampler_view *view = NULL;
      const struct pipe_sampler_state *sampler = NULL;
      if (!loong_program_get_texture_binding(ctx, stage, i, &view,
                                             &sampler) ||
          !view->texture || view->texture->target != PIPE_TEXTURE_CUBE)
         continue;
      key->shadow_compare[i] = (uint8_t)sampler->compare_func;
      /* Fixed-point depth clamps the reference in the emulated comparison;
       * a float depth must not (loong_shader_key.shadow_float_mask). */
      if (loong_depth_format_is_float(view->texture->format))
         key->shadow_float_mask |= 1u << i;
   }
}

/* Capture the per-unit sampler LOD state the explicit-LOD (textureLod)
 * mip-load lowering must fold into the shader: the LG200 mip load bypasses
 * the sampler unit, so its bias and LOD clamps have to be compiled in and
 * keyed (the variant rebuilds when the state changes). */
static void
loong_key_fill_sampler_lod(struct loong_context *ctx,
                           enum mesa_shader_stage stage,
                           struct loong_shader_key *key)
{
   for (unsigned i = 0; i < LOONG_MAX_TEXTURE_SAMPLERS; ++i) {
      const struct pipe_sampler_view *view = NULL;
      const struct pipe_sampler_state *sampler = NULL;
      if (!loong_program_get_texture_binding(ctx, stage, i, &view,
                                             &sampler) ||
          !view->texture || view->texture->target == PIPE_BUFFER)
         continue;
      if (stage == MESA_SHADER_FRAGMENT && view->target == PIPE_TEXTURE_2D &&
          (view->u.tex.last_level == view->u.tex.first_level ||
           sampler->min_mip_filter == PIPE_TEX_MIPFILTER_NONE) &&
          sampler->min_img_filter == sampler->mag_img_filter &&
          sampler->max_anisotropy <= 1)
         key->native_implicit_sampler_mask |= BITFIELD_BIT(i);
      key->sampler_lod[i].fold = true;
      key->sampler_lod[i].bias = sampler->lod_bias;
      const bool cube_view = view->target == PIPE_TEXTURE_CUBE ||
                             view->target == PIPE_TEXTURE_CUBE_ARRAY;
      /* A cube with different min/mag filters uses the clamped LOD even
       * when both filters read the base level. */
      const bool needs_lod = sampler->min_mip_filter != PIPE_TEX_MIPFILTER_NONE ||
                             (cube_view && sampler->min_img_filter != sampler->mag_img_filter);
      key->sampler_lod[i].min_lod = needs_lod ? sampler->min_lod : 0.0f;
      key->sampler_lod[i].max_lod = needs_lod ? sampler->max_lod : 0.0f;
      key->sampler_lod[i].mip_filter_none =
         sampler->min_mip_filter == PIPE_TEX_MIPFILTER_NONE;
      key->sampler_lod[i].last_level_rel =
         (uint8_t)MIN2(view->u.tex.last_level - view->u.tex.first_level, 255);
      /* Cube seamlessness: the 2D-array rewrite makes the array sampler clamp
       * the bilinear footprint at the layer edge, while GLES3 (always) and GL
       * with GL_TEXTURE_CUBE_MAP_SEAMLESS require it to continue onto the
       * adjacent face.  Only a LINEAR filter shows the difference, so the
       * lowering needs the bound sampler's modes as key bits. */
      key->sampler_lod[i].cube_filter_flags = 0;
      if (cube_view) {
         if (sampler->min_mip_filter == PIPE_TEX_MIPFILTER_LINEAR)
            key->sampler_lod[i].cube_filter_flags |=
               LCO_CUBE_FILTER_MIP_LINEAR;
         if (sampler->min_img_filter == PIPE_TEX_FILTER_LINEAR)
            key->sampler_lod[i].cube_filter_flags |=
               LCO_CUBE_FILTER_MIN_LINEAR;
         if (sampler->mag_img_filter == PIPE_TEX_FILTER_LINEAR)
            key->sampler_lod[i].cube_filter_flags |=
               LCO_CUBE_FILTER_MAG_LINEAR;
      }
   }
}

/* What the 512-word state object is a function of: the draw state (not the
 * constants), the resolved variants, and the per-draw inputs that land outside
 * the draw-info record. */
static uint64_t
loong_draw_object_key(struct loong_context *ctx, unsigned primitive_type,
                      unsigned index_size)
{
   uint64_t key = ctx->draw_state_generation * UINT64_C(0x9e3779b97f4a7c15);
   key = (key ^ (uint64_t)(uintptr_t)ctx->prepared_vs) * UINT64_C(0x9e3779b97f4a7c15);
   key = (key ^ (uint64_t)(uintptr_t)ctx->prepared_gs) * UINT64_C(0x9e3779b97f4a7c15);
   key = (key ^ (uint64_t)(uintptr_t)ctx->prepared_fs) * UINT64_C(0x9e3779b97f4a7c15);
   /* Only what the builder reads: framebuffer, viewport, scissor, rasterizer,
    * blend, depth-stencil, stencil_ref, blend_color and
    * polygon_point_extra_cull are all setter-driven, argument_base is patched,
    * the variants are above, and these three are driver-internal per-draw
    * flags.  The xfb record mirrors are NOT part of the object (they live in
    * the argument region): the non-xfb draw path stores the draw's first
    * vertex there. */
   key = (key ^ ((uint64_t)primitive_type << 8) ^ ((uint64_t)index_size << 4) ^
          ((uint64_t)ctx->xfb_record_pass << 2) ^
          ((uint64_t)ctx->query_flush << 1)) *
         UINT64_C(0x9e3779b97f4a7c15);
   /* The layer a layered draw renders into can come from a geometry-shader
    * uniform (loong_draw_layer_select), so it moves per draw WITHOUT moving the
    * draw-state generation - constant binds are deliberately excluded from that
    * generation, which is what makes the cache work for uniform-heavy scenes.
    * PIPE_ENABLES carries the layer (bits 64..75 plus layer_enable), so it is
    * part of the object: a draw that moves the layer has to rebuild, or the
    * cached block would render into the previous layer.  For a geometry shader
    * that does not take the layer from a uniform the value is the attachment's
    * last_layer, which is constant per framebuffer, so the key does not
    * move. */
   key = (key ^ (uint64_t)loong_draw_layer_select(ctx)) *
         UINT64_C(0x9e3779b97f4a7c15);
   return key ? key : 1;
}

/* Device address the builder puts in a colour or depth record for this surface:
 * the resource base plus the level/layer offset, mirroring
 * loong_cmd_color_buffer() in loong_draw_state.c.  The cache key has to carry
 * this, not the pipe_resource pointer: a texture that is destroyed and
 * recreated comes back at the same pointer with different memory, and the
 * block carries the address. */
static uint64_t
loong_draw_surface_address(const struct pipe_surface *surface)
{
   if (!surface || !surface->texture)
      return 0;
   const struct loong_resource *target = loong_resource(surface->texture);
   uint64_t layer_offset = 0;
   const bool cube = surface->texture->target == PIPE_TEXTURE_CUBE;
   if (!loong_resource_layer_offset(target, surface->level,
                                    surface->first_layer, &layer_offset))
      layer_offset = 0;
   return target->gpu_address + target->offset + (cube ? 0 : layer_offset);
}

/* Fingerprint of everything the block is a function of.  Two draws with the
 * same fingerprint must produce byte-identical blocks (up to the
 * argument-region addresses and the draw-info record, both of which the adopt
 * path rewrites). */
static uint64_t
loong_draw_state_fingerprint(struct loong_context *ctx, unsigned primitive_type,
                             unsigned index_size)
{
   uint64_t h = UINT64_C(0xcbf29ce484222325);
   const void *objects[] = { ctx->rasterizer, ctx->depth_stencil, ctx->blend,
                             ctx->vertex_elements };
   const size_t sizes[] = {
      ctx->rasterizer ? sizeof(*ctx->rasterizer) : 0,
      ctx->depth_stencil ? sizeof(*ctx->depth_stencil) : 0,
      ctx->blend ? sizeof(*ctx->blend) : 0,
      ctx->vertex_elements ? sizeof(*ctx->vertex_elements) : 0,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(objects); ++i)
      h = (h ^ (objects[i] ? UINT64_C(0x9e3779b97f4a7c15) : 0)) *
          UINT64_C(0x100000001b3);
   /* Word at a time: the fingerprint runs on every draw, and a byte loop over
    * ~1.3 KB cost more than the rebuild it was saving. */
   /* The four bound state objects go in by digest: a CSO is immutable once
    * created, so the setters can hash it once at bind time instead of the draw
    * path hashing ~600 bytes per draw. */
   (void)objects;
   (void)sizes;
   h = (h ^ ctx->cso_digest) * UINT64_C(0x100000001b3);
   const void *variants[] = { ctx->prepared_vs, ctx->prepared_gs,
                              ctx->prepared_fs };
   for (unsigned i = 0; i < ARRAY_SIZE(variants); ++i)
      h = (h ^ (uint64_t)(uintptr_t)variants[i]) * UINT64_C(0x100000001b3);
   /* The variant pointer is not enough: the shader code lives in an upload BO
    * whose device address the stage records carry as kernel_entry, and a
    * re-upload moves it while the variant stays put; the self-check catches
    * that as a kernel_entry mismatch. */
   h = (h ^ ctx->prepared_vs->upload.gpu_address) * UINT64_C(0x100000001b3);
   if (ctx->prepared_gs)
      h = (h ^ ctx->prepared_gs->upload.gpu_address) *
          UINT64_C(0x100000001b3);
   h = (h ^ ctx->prepared_fs->upload.gpu_address) * UINT64_C(0x100000001b3);
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->framebuffer.cbufs) + 1; ++i) {
      const struct pipe_surface *surface =
         i < ARRAY_SIZE(ctx->framebuffer.cbufs) ? &ctx->framebuffer.cbufs[i]
                                                : &ctx->framebuffer.zsbuf;
      h = (h ^ loong_draw_surface_address(surface)) *
          UINT64_C(0x100000001b3);
      h = (h ^ (uint64_t)(surface->texture ? 1 : 0)) * UINT64_C(0x100000001b3);
      h = (h ^ (uint64_t)(unsigned)surface->format) * UINT64_C(0x100000001b3);
   }
   const unsigned scalars[] = {
      ctx->framebuffer.nr_cbufs, ctx->framebuffer.width, ctx->framebuffer.height,
      ctx->sample_mask, primitive_type, index_size, ctx->xfb_record_pass,
      ctx->query_flush, ctx->so_target_count, ctx->xfb_index_active,
      /* PIPE_ENABLES reads these, and they are not part of any CSO: the stipple
       * emulation pass, the point/line extra cull bits, the sample count the
       * framebuffer resolves to, and the argument block base itself (it moves
       * with every draw - a new block inside the same arena, or a new arena
       * altogether).  Leaving the last one out makes the rw root of the stage
       * records differ between two draws with the same key; the first three
       * make PIPE_ENABLES differ. */
      ctx->stipple_measure_pass, ctx->polygon_point_extra_cull,
      util_framebuffer_get_num_samples(&ctx->framebuffer),
      loong_draw_layer_select(ctx),
   };
   for (unsigned i = 0; i < ARRAY_SIZE(scalars); ++i)
      h = (h ^ (uint64_t)scalars[i]) * UINT64_C(0x100000001b3);
   h = (h ^ ctx->argument_address) * UINT64_C(0x100000001b3);
   const uint8_t *raw[] = { (const uint8_t *)&ctx->viewport,
                            (const uint8_t *)&ctx->scissor,
                            (const uint8_t *)&ctx->stencil_ref,
                            (const uint8_t *)&ctx->blend_color };
   const size_t raw_sizes[] = { sizeof(ctx->viewport), sizeof(ctx->scissor),
                                sizeof(ctx->stencil_ref),
                                sizeof(ctx->blend_color) };
   for (unsigned i = 0; i < ARRAY_SIZE(raw); ++i) {
      size_t j = 0;
      for (; j + sizeof(uint64_t) <= raw_sizes[i]; j += sizeof(uint64_t)) {
         uint64_t word;
         memcpy(&word, raw[i] + j, sizeof(word));
         h = (h ^ word) * UINT64_C(0x100000001b3);
      }
      for (; j < raw_sizes[i]; ++j)
         h = (h ^ raw[i][j]) * UINT64_C(0x100000001b3);
   }
   return h ? h : 1;
}

/* Only descriptor roots may be relative to the argument region.  Stage
 * records also contain adjacent 32-bit fields whose combined value can look
 * like an address, so use the ABI offsets rather than scanning the block. */
static void
loong_state_object_find_sites(struct loong_context *ctx, unsigned slot,
                              const struct loong_cmd_draw_state *state)
{
   const uint64_t base = ctx->state_objects[slot].base;
   /* The reservation is initially sized for a draw without GS.  The caller
    * accounts for the geometry tail after building the state, so the current
    * reservation extent does not yet include the GS resource table. */
   const uint64_t end = base + loong_arg_block_extent(ctx->prepared_gs != NULL);
   static const unsigned stage_slots[] = {
      LOONG_DRAW_STATE_VS_SHADER_INFO_OFFSET + LOONG_DRAW_STATE_SHADER_INFO_STRIDE,
      LOONG_DRAW_STATE_VS_SHADER_INFO_OFFSET +
         2 * LOONG_DRAW_STATE_SHADER_INFO_STRIDE,
      LOONG_DRAW_STATE_VS_SHADER_INFO_OFFSET +
         3 * LOONG_DRAW_STATE_SHADER_INFO_STRIDE,
      LOONG_DRAW_STATE_VS_SHADER_INFO_OFFSET +
         4 * LOONG_DRAW_STATE_SHADER_INFO_STRIDE,
      LOONG_DRAW_STATE_VS_SHADER_INFO_OFFSET +
         5 * LOONG_DRAW_STATE_SHADER_INFO_STRIDE,
   };
   /* +0x20 rw, +0x28 const_buffer, +0x30 constant, +0x38 resource, +0x40
    * attributes: the five 64-bit roots of a stage record. The VS slot is
    * disabled by the ABI; vertex execution uses the DS slot. */
   static const unsigned root_offsets[] = { 0x20, 0x28, 0x30, 0x38, 0x40 };
   unsigned count = 0;
   for (unsigned s_ = 0; s_ < ARRAY_SIZE(stage_slots); ++s_) {
      if (stage_slots[s_] >= LOONG_DRAW_STATE_DWORDS * sizeof(uint32_t))
         continue;
      /* Two roots are pinned by the builder rather than made relative to this
       * draw's region: the rw root of a draw with no streamout and no indexed
       * XFB expansion, and the fragment record's attribute root.  Both point at
       * region 0, so on a draw that happens to use region 0 they look like they
       * were inside [base, base + stride) and would be moved by the delta. */
      const bool ps_slot = s_ + 1 == ARRAY_SIZE(stage_slots);
      const bool rw_live = ctx->so_target_count > 0 || ctx->xfb_index_active;
      for (unsigned r_ = 0; r_ < ARRAY_SIZE(root_offsets); ++r_) {
         if (root_offsets[r_] == 0x20 && !rw_live)
            continue;
         if (root_offsets[r_] == 0x40 && ps_slot)
            continue;
         const unsigned dword =
            (stage_slots[s_] + root_offsets[r_]) / sizeof(uint32_t);
         if (dword + 1 >= LOONG_DRAW_STATE_DWORDS)
            continue;
         const uint64_t value = (uint64_t)state->words[dword] |
                                ((uint64_t)state->words[dword + 1] << 32);
         /* The geometry resource root carries a stage flag in bit 62.
          * Compare its address with the region while retaining the flag in
          * the cached word and subsequent relocation. */
         const uint64_t address =
            s_ == 2 && root_offsets[r_] == 0x38
               ? value & ~BITFIELD64_BIT(62) : value;
         if (address < base || address >= end)
            continue;
         if (count == ARRAY_SIZE(ctx->state_objects[slot].sites))
            break;
         ctx->state_objects[slot].sites[count++] = (uint16_t)dword;
      }
   }
   ctx->state_objects[slot].site_count = count;
}

/* Relocate argument roots and restore the remaining cached fields.  The
 * fixed roots already have the right value: argument_address is part of the
 * cache key, and find_sites excludes roots pinned to that address. Disabled
 * shader slots follow the producer exactly, just like other cached fields. */
static bool
loong_state_object_adopt(struct loong_context *ctx, unsigned slot,
                         struct loong_cmd_draw_state *state)
{
   const struct loong_state_object_entry *entry = &ctx->state_objects[slot];
   const int64_t delta = (int64_t)(ctx->argument_base - entry->base);
   uint32_t *const words = state->words;
   /* The words this adopt touches: the ones that are non-zero in the entry or
    * in the live block (a word that is zero in both already holds the entry's
    * value), plus the overrides below.  512 dwords are ~15% live, so the union
    * is a fraction of the block. */
   const unsigned nwords = LOONG_DRAW_STATE_DWORDS / 64;
   uint64_t bits[LOONG_DRAW_STATE_DWORDS / 64];
   uint64_t ov_bits[LOONG_DRAW_STATE_DWORDS / 64] = { 0 };
   if (state == &ctx->draw_state) {
      for (unsigned w = 0; w < nwords; ++w)
         bits[w] = entry->live[w] | ctx->live_block[w];
   } else {
      memcpy(bits, entry->live, sizeof(bits));
      for (unsigned i = 0; i < LOONG_DRAW_STATE_DWORDS; ++i)
         if (words[i])
            bits[i / 64] |= BITFIELD64_BIT(i % 64);
   }
   /* find_sites lists roots in increasing word order, as required by
    * the sparse write log and the override walk below. */
   unsigned ov_dword[ARRAY_SIZE(entry->sites)];
   uint32_t ov_value[ARRAY_SIZE(entry->sites)];
   unsigned ov_count = 0;
   for (unsigned i = 0; i < entry->site_count; ++i) {
      const unsigned site = entry->sites[i];
      const uint64_t value = (uint64_t)entry->words[site] |
                             ((uint64_t)entry->words[site + 1] << 32);
      const uint64_t patched = value + delta;
      if ((uint32_t)(patched >> 32) != (uint32_t)(value >> 32))
         return false;                       /* the high word would move too */
      /* This path patches only low halves.  Rebuild if the existing high
       * half disagrees with the cached address. */
      if (state->words[site + 1] != (uint32_t)(value >> 32))
         return false;
      ov_dword[ov_count] = site;
      ov_value[ov_count] = (uint32_t)patched;
      ov_count++;
      bits[site / 64] |= UINT64_C(1) << (site % 64);
      ov_bits[site / 64] |= UINT64_C(1) << (site % 64);
   }
   /* One pass in increasing word order: the write log only merges a run with
    * the one before it, so the notes have to arrive sorted.  The overrides are
    * consumed by index as the walk reaches them. */
   unsigned k = 0;
   for (unsigned w = 0; w < nwords; ++w) {
      uint64_t b = bits[w];
      uint64_t live = 0;

      while (b) {
         const unsigned i = w * 64 + (unsigned)__builtin_ctzll(b);
         const uint64_t bit = UINT64_C(1) << (i % 64);

         b &= b - 1;
         uint32_t value = entry->words[i];
         /* Two branches per word just to ask "is this an override?" would be
          * the hottest thing in this loop. */
         if (ov_bits[w] & (UINT64_C(1) << (i % 64))) {
            while (k < ov_count && ov_dword[k] < i)
               ++k;
            while (k < ov_count && ov_dword[k] == i) {
               value = ov_value[k];
               ++k;
            }
         }
         if (words[i] != value) {
            words[i] = value;
            loong_cmd_note_write(state, i);
         }
         live |= words[i] ? bit : 0;
      }
      /* The live block is the entry plus the overrides, so its non-zero words
       * are exactly the union bits whose value is not zero.  Computed inside
       * the walk above: a second pass over the same bits would cost as much as
       * the walk. */
      if (state == &ctx->draw_state)
         ctx->live_block[w] = live;
   }

   return true;
}

/* Build the 512-dword state block this draw would submit.  The record that
 * carries it (full block or sparse delta against the batch's mirror) is the
 * batching decision and belongs to the caller: this function only produces
 * the state. */
bool
loong_draw_build_state(
   struct pipe_context *pctx, const struct pipe_draw_info *info,
   const struct pipe_draw_start_count_bias *draw,
   struct loong_cmd_draw_state *state_out, char *error, size_t error_size)
{
   if (!pctx || !info || !draw || !state_out) {
      if (error && error_size)
         snprintf(error, error_size, "invalid draw-state build request");
      return false;
   }

   struct loong_context *ctx = loong_context(pctx);
   int64_t phase = loong_phase_begin();
   enum LG200_PRIMITIVE_TYPE primitive_type = 0;
   enum LG200_INDEX_SIZE index_size = LG200_INDEX_SIZE_NO_INDEX_BUFFER;
   if (!loong_draw_info_supported(info, draw, &primitive_type, &index_size,
                                  error, error_size) ||
       !loong_fixed_function_state_supported(ctx, error, error_size))
      return false;
   if (!ctx->framebuffer_supported ||
       (!ctx->framebuffer.nr_cbufs && !ctx->framebuffer.zsbuf.texture) ||
       ctx->framebuffer.nr_cbufs > LOONG_MAX_RENDER_TARGETS) {
      if (error && error_size)
         snprintf(error, error_size, "framebuffer is outside the supported draw contract");
      return false;
   }
   if (ctx->depth_stencil->depth_enabled &&
       !ctx->framebuffer.zsbuf.texture) {
      if (error && error_size)
         snprintf(error, error_size,
                  "depth testing requires a bound depth buffer");
      return false;
   }
   if ((ctx->depth_stencil->stencil[0].enabled ||
        ctx->depth_stencil->stencil[1].enabled) &&
       (!ctx->framebuffer.zsbuf.texture ||
        (ctx->framebuffer.zsbuf.format != PIPE_FORMAT_S8_UINT_Z24_UNORM &&
         ctx->framebuffer.zsbuf.format !=
            PIPE_FORMAT_Z32_FLOAT_S8X24_UINT))) {
      if (error && error_size)
         snprintf(error, error_size,
                  "stencil testing requires a packed stencil buffer");
      return false;
   }

   /* Reuse shader selection while the bound state and per-draw inputs match.
    * Query drain draws temporarily hide feedback targets without a state
    * setter, so feedback activity must be checked independently of the
    * generation. Line stipple embeds a per-draw phase and always rebuilds. */
   const bool key_reuse =
      ctx->draw_keys_valid &&
      ctx->draw_keys_generation == ctx->draw_state_generation &&
      ctx->draw_keys_xfb_active == (ctx->so_target_count > 0) &&
      ctx->draw_keys_xfb_index == ctx->xfb_index_active &&
      ctx->draw_keys_measure == ctx->stipple_measure_pass &&
      ctx->draw_keys_primitive == (unsigned)primitive_type &&
      ctx->draw_keys_mode == (unsigned)info->mode &&
      !ctx->rasterizer->line_stipple_enable;
   if (!key_reuse) {
      /* One sample per draw would be a walk over environ; the value cannot
       * change inside a draw, and all three keys must agree with the
       * compiler's. */
      const uint32_t codegen_fingerprint = lco_codegen_fingerprint();
      struct loong_shader_key vs_key = {
         .codegen_fingerprint = codegen_fingerprint,
         .flatshade_color = ctx->rasterizer->flatshade,
         .xfb_active = ctx->so_target_count > 0,
         .xfb_index_expansion = ctx->xfb_index_active,
      };
      const struct loong_vertex_elements *velements = ctx->vertex_elements;
      if (LOONG_DBG(LOONG_DBG_DUMP_CLEAR) && velements)
         fprintf(stderr, "loong: velems count=%u fmt0=%s fmt1=%s\n",
                 velements->count,
                 velements->count ? util_format_name(velements->elements[0].src_format) : "-",
                 velements->count > 1 ? util_format_name(velements->elements[1].src_format) : "-");
      if (velements) {
         for (unsigned i = 0; i < velements->count && i < VERT_ATTRIB_MAX; ++i) {
            const struct pipe_vertex_element *element =
               &velements->elements[i];
            vs_key.vertex_components[i] =
               util_format_get_nr_components(element->src_format);
            vs_key.vertex_instance_divisors[i] = element->instance_divisor;
            vs_key.vertex_packed_formats[i] =
               loong_vertex_packed_format(element->src_format);
         }
      }
      const bool line_rasterization =
         primitive_type == LG200_PRIMITIVE_TYPE_LINE_LIST ||
         primitive_type == LG200_PRIMITIVE_TYPE_LINE_LOOP ||
         primitive_type == LG200_PRIMITIVE_TYPE_LINE_STRIP ||
         ctx->rasterizer->fill_front == PIPE_POLYGON_MODE_LINE ||
         ctx->rasterizer->fill_back == PIPE_POLYGON_MODE_LINE;
      const struct loong_shader_key gs_key = {
         .codegen_fingerprint = codegen_fingerprint,
         .flatshade_color = ctx->rasterizer->flatshade,
         .xfb_active = ctx->so_target_count > 0,
      };
      /* GL stipples polygons only: GL_POLYGON_STIPPLE must not touch a
       * GL_LINES/GL_POINTS draw, and the driver lowers the stipple into a
       * fragment shader that kills fragments, so the key has to follow the
       * primitive rather than the enable alone: an all-zero stipple must not
       * stop lines and points from being drawn. */
      const bool polygon_primitive =
         primitive_type == LG200_PRIMITIVE_TYPE_TRIANGLE_LIST ||
         primitive_type == LG200_PRIMITIVE_TYPE_TRIANGLE_STRIP ||
         primitive_type == LG200_PRIMITIVE_TYPE_TRIANGLE_FAN ||
         primitive_type == LG200_PRIMITIVE_TYPE_QUAD_LIST ||
         primitive_type == LG200_PRIMITIVE_TYPE_QUAD_STRIP ||
         primitive_type == LG200_PRIMITIVE_TYPE_POLYGON;
      /* The rasterizer mirrors y (Flip Coordinate Y below) whenever the GL
       * viewport is not inverted, so the fragment coordinates the shader sees
       * are mirrored too and the exported segment start has to follow. */
      const bool stipple_flip_y = ctx->viewport.scale[1] >= 0.0f;
      const bool stipple_line_primitive =
         primitive_type == LG200_PRIMITIVE_TYPE_LINE_LIST ||
         primitive_type == LG200_PRIMITIVE_TYPE_LINE_LOOP ||
         primitive_type == LG200_PRIMITIVE_TYPE_LINE_STRIP;
      /* The hardware ignores Stipple Factor, so any line stipple with a repeat
       * factor is computed in the fragment shader.  A single segment starts its
       * pattern at the first vertex; longer paths are drawn one segment at a
       * time with the consumed phase in stipple_offset. */
      const bool stipple_emu =
         ctx->rasterizer->line_stipple_enable &&
         ctx->rasterizer->line_stipple_factor > 0 && stipple_line_primitive &&
         (ctx->stipple_measured ||
          (info->index_size == 0 && draw->count <= 2));
      /* GL front-facing rule: every fragment of a line or point primitive, and
       * of a polygon the rasterizer draws as lines or points, is front-facing;
       * only a polygon drawn as a fill reports its geometric face. */
      const bool face_primitive_line_or_point =
         info->mode == MESA_PRIM_POINTS || info->mode == MESA_PRIM_LINES ||
         info->mode == MESA_PRIM_LINE_STRIP || info->mode == MESA_PRIM_LINE_LOOP;
      struct loong_shader_key fs_key = {
         .codegen_fingerprint = codegen_fingerprint,
         .face_rules_keyed = true,
         .face_always_front = face_primitive_line_or_point,
         .flatshade_color = ctx->rasterizer->flatshade,
         .polygon_stipple =
            ctx->rasterizer->poly_stipple_enable && polygon_primitive,
         .point_smooth =
            ctx->rasterizer->point_smooth &&
            primitive_type == LG200_PRIMITIVE_TYPE_POINT_LIST,
         .line_smooth =
            ctx->rasterizer->line_smooth && line_rasterization,
         .multisample =
            util_framebuffer_get_num_samples(&ctx->framebuffer) == 4,
         .sample_mask = ctx->sample_mask & 0xf,
         .alpha_to_coverage = ctx->blend->alpha_to_coverage,
         /* GL's multisample fragment operations only run with SAMPLE_BUFFERS
          * one; with a single-sample framebuffer SAMPLE_ALPHA_TO_ONE is
          * ignored, so the export stays untouched. */
         .alpha_to_one = ctx->blend->alpha_to_one &&
                         util_framebuffer_get_num_samples(&ctx->framebuffer) == 4,
      };
      if (stipple_emu) {
         vs_key.line_stipple_emu = true;
         fs_key.line_stipple_emu = true;
         vs_key.stipple_factor = fs_key.stipple_factor =
            (uint8_t) MIN2(ctx->rasterizer->line_stipple_factor + 1, 255u);
         vs_key.stipple_pattern = fs_key.stipple_pattern =
            (uint16_t) (ctx->rasterizer->line_stipple_pattern & 0xffffu);
         vs_key.window_flip_y = fs_key.window_flip_y = stipple_flip_y;
         vs_key.stipple_smooth = fs_key.stipple_smooth =
            ctx->rasterizer->line_smooth;
         vs_key.stipple_major = fs_key.stipple_major = ctx->stipple_major;
         vs_key.stipple_offset[0] = ctx->stipple_offset[0];
         vs_key.stipple_offset[1] = ctx->stipple_offset[1];
         vs_key.window_half[0] = fs_key.window_half[0] = ctx->viewport.scale[0];
         vs_key.window_half[1] = fs_key.window_half[1] = ctx->viewport.scale[1];
         vs_key.window_center[0] = fs_key.window_center[0] =
            ctx->viewport.translate[0];
         vs_key.window_center[1] = fs_key.window_center[1] =
            ctx->viewport.translate[1];
      }
      if (ctx->stipple_measure_pass) {
         vs_key.stipple_measure = true;
         /* The captured varying only reaches the streamout buffer when the
          * variant is compiled with the XFB payload, which normally follows the
          * application's transform-feedback state. */
         vs_key.xfb_active = true;
         vs_key.window_flip_y = stipple_flip_y;
         vs_key.window_half[0] = ctx->viewport.scale[0];
         vs_key.window_half[1] = ctx->viewport.scale[1];
         vs_key.window_center[0] = ctx->viewport.translate[0];
         vs_key.window_center[1] = ctx->viewport.translate[1];
      }
      loong_key_fill_sampler_lod(ctx, MESA_SHADER_VERTEX, &vs_key);
      loong_key_fill_sampler_lod(ctx, MESA_SHADER_FRAGMENT, &fs_key);
      /* The vertex stage needs the same shadow-compare state as the fragment
       * stage because loong_emulate_cube_shadow() also runs for vertex shaders:
       * it reads key->shadow_compare[] for the in-shader compare, and
       * loong_shadow_preclamp() reads key->shadow_float_mask to decide the fsat
       * on the reference.  A zeroed vertex key selects COMPARE_FUNC_NEVER (the
       * enum's 0) and skips the fixed-point clamp. The geometry stage stays out
       * together with the emulation. */
      loong_key_fill_shadow_compare(ctx, MESA_SHADER_VERTEX, &vs_key);
      loong_key_fill_shadow_compare(ctx, MESA_SHADER_FRAGMENT, &fs_key);
      /* A stippled draw is the one consumer of the pattern texture: settle a
       * deferred upload (the viewport/framebuffer hooks only mark it dirty so
       * a disabled POLYGON_STIPPLE never pays a texture map plus the full
       * in-flight wait that a CPU map performs). */
      if (fs_key.polygon_stipple)
         loong_stipple_update(ctx, pctx);
      if (fs_key.polygon_stipple &&
          (!ctx->polygon_stipple_texture || !ctx->polygon_stipple_view ||
           !ctx->polygon_stipple_sampler)) {
         if (error && error_size)
            snprintf(error, error_size,
                     "polygon stipple resources are unavailable");
         return false;
      }
      loong_phase_note(ctx, LOONG_DRAW_PHASE_VALIDATE, phase, &phase);
      if (loong_prepare_bound_shader_pair(pctx, &vs_key, &gs_key, &fs_key,
                                          error, error_size) != LOONG_SHADER_SUCCESS)
         return false;
      loong_phase_note(ctx, LOONG_DRAW_PHASE_VARIANT, phase, &phase);
      ctx->draw_keys_generation = ctx->draw_state_generation;
      ctx->draw_keys_primitive = (unsigned)primitive_type;
      ctx->draw_keys_mode = (unsigned)info->mode;
      ctx->draw_keys_xfb_active = ctx->so_target_count > 0;
      ctx->draw_keys_xfb_index = ctx->xfb_index_active;
      ctx->draw_keys_measure = ctx->stipple_measure_pass;
      ctx->draw_keys_valid = true;
   } else {
      /* Both phases are one comparison each on this path; note them so the
       * attribution keeps its shape instead of loading the next phase. */
      loong_phase_note(ctx, LOONG_DRAW_PHASE_VALIDATE, phase, &phase);
      loong_phase_note(ctx, LOONG_DRAW_PHASE_VARIANT, phase, &phase);
   }
   if (ctx->prepared_vs->binary.info.uses_ubo &&
       !ctx->constant_data_size[MESA_SHADER_VERTEX] &&
       !loong_state_stage_has_ubo(ctx, MESA_SHADER_VERTEX)) {
      if (error && error_size)
         snprintf(error, error_size,
                  "vertex shader requires a constant buffer");
      return false;
   }
   if (ctx->prepared_fs->binary.info.uses_ubo &&
       !ctx->constant_data_size[MESA_SHADER_FRAGMENT] &&
       !loong_state_stage_has_ubo(ctx, MESA_SHADER_FRAGMENT)) {
      if (error && error_size)
         snprintf(error, error_size,
                  "fragment shader requires a constant buffer");
      return false;
   }
   /* The geometry stage has its own UBO table (LOONG_ARGUMENT_GS_UBO_*), so
    * a GS declaring load_ubo with nothing bound must fail closed exactly
    * like VS/FS: without this the draw was accepted and the shader read the
    * GS constant window as a descriptor table. */
   if (ctx->prepared_gs && ctx->prepared_gs->binary.info.uses_ubo &&
       !ctx->constant_data_size[MESA_SHADER_GEOMETRY] &&
       !loong_state_stage_has_ubo(ctx, MESA_SHADER_GEOMETRY)) {
      if (error && error_size)
         snprintf(error, error_size,
                  "geometry shader requires a constant buffer");
      return false;
   }
   /* Vertex scratch (lco_abi.h LCO_ABI_VS_SCRATCH_*): a spilling vertex shader
    * addresses its slots by vertex id, so the draw's highest id sizes its
    * region.  An indexed draw's ids are only knowable by reading the indices,
    * and the scan is paid only when the shader reports scratch at all. */
   uint64_t scratch_vertices = 0;
   const uint64_t scratch_instances =
      info->instance_count ? (uint64_t)info->instance_count : UINT64_C(1);
   if (ctx->prepared_vs && ctx->prepared_vs->binary.info.scratch_size) {
      if (info->index_size) {
         const void *indices = NULL;
         struct pipe_transfer *xfer = NULL;
         if (info->has_user_indices && info->index.user)
            indices = (const uint8_t *)info->index.user +
                      (uint64_t)draw->start * info->index_size;
         else if (info->index.resource)
            indices = pipe_buffer_map_range(
               pctx, info->index.resource, draw->start * info->index_size,
               draw->count * info->index_size, PIPE_MAP_READ, &xfer);
         if (!indices) {
            if (error && error_size)
               snprintf(error, error_size,
                        "the vertex scratch needs the draw's index range");
            return false;
         }
         uint32_t max_index = 0;
         if (info->index_size == 2) {
            const uint16_t *u = indices;
            for (unsigned k = 0; k < draw->count; ++k)
               max_index = MAX2(max_index, u[k]);
         } else {
            const uint32_t *u = indices;
            for (unsigned k = 0; k < draw->count; ++k)
               max_index = MAX2(max_index, u[k]);
         }
         if (xfer)
            pipe_buffer_unmap(pctx, xfer);
         scratch_vertices = (uint64_t)max_index + 1;
      } else {
         scratch_vertices = (uint64_t)draw->start + draw->count;
      }
      /* The initial vertex id has the draw-state bias applied (lco_abi.h).
       * Only an indexed draw has one: gallium documents index_bias as "a bias
       * to be added to each index" and leaves it undefined for a non-indexed
       * draw, where the caller's struct can carry anything.  Reading it there
       * sizes the region by a stale value, which refuses the draw for scratch
       * it does not need. */
      if (info->index_size) {
         if (draw->index_bias > 0)
            scratch_vertices += (uint64_t)draw->index_bias;
         else if (draw->index_bias < 0 &&
                  scratch_vertices > (uint64_t)(-(int64_t)draw->index_bias))
            scratch_vertices -= (uint64_t)(-(int64_t)draw->index_bias);
      }
      if (LOONG_DBG(LOONG_DBG_DUMP_SCRATCH))
         fprintf(stderr,
                 "loong: scratch draw start=%u count=%u bias=%d"
                 " index_size=%u instances=%llu vertices=%llu\n",
                 draw->start, draw->count, draw->index_bias, info->index_size,
                 (unsigned long long)scratch_instances,
                 (unsigned long long)scratch_vertices);
   }
   if (!loong_state_write_draw_arguments(ctx, 0, 0, scratch_vertices,
                                         scratch_instances, error, error_size))
      return false;
   loong_phase_note(ctx, LOONG_DRAW_PHASE_ARGUMENTS, phase, &phase);

   struct loong_cmd_draw_state *const state = state_out;
   /* The slot is resolved once and the same pointer is used for the key check,
    * the adopt and the publish. */
   const uint64_t object_key =
      loong_draw_state_fingerprint(ctx, (unsigned)primitive_type,
                                   (unsigned)index_size);
   const unsigned slot =
      (unsigned)((object_key >> 7) % LOONG_STATE_OBJECT_SLOTS);
   /* Blitter-driven and transform-feedback draws carry addresses the block does
    * not derive from the argument region (the blitter binds its own surfaces,
    * the xfb path points the rw root at a per-draw upload buffer), so those
    * words move with a different stride than the region and the adopt path
    * cannot follow them.  They are a minority of the draws a frame issues, so
    * they rebuild and publish nothing. */
   /* A draw whose stages can reach a buffer descriptor is left out: its block
    * carries the rw root's state of the world in a way the self-check catches
    * (PIPE_ENABLES word 0 differs), and buffer draws are a small minority of a
    * frame.  So are blitter draws (their own surfaces) and streamout draws (a
    * per-draw upload buffer in the rw root). */
   const bool uses_buffers =
      (ctx->prepared_vs && ctx->prepared_vs->binary.info.uses_ssbo) ||
      (ctx->prepared_fs && ctx->prepared_fs->binary.info.uses_ssbo) ||
      (ctx->prepared_gs && ctx->prepared_gs->binary.info.uses_ssbo);
   const bool cacheable = !ctx->so_target_count && !ctx->xfb_index_active &&
                          !ctx->blit_clear_active && !uses_buffers;
   /* LOONG_NO_STATE_ADOPT=1: never adopt a cached block.  The adopt path's own
    * self-check compares the adopted block against a rebuild that gets the same
    * draw-info patch, so a fault in the patch itself cancels out of that
    * comparison; this switch is how "adopt" is taken out of the picture
    * entirely. */
   static int no_state_adopt = -1;

   if (no_state_adopt < 0)
      no_state_adopt = getenv("LOONG_NO_STATE_ADOPT") != NULL;

   bool reused = false;
   if (!no_state_adopt && cacheable && ctx->state_objects[slot].valid &&
       ctx->state_objects[slot].key == object_key &&
       loong_state_object_adopt(ctx, slot, state)) {
      if (!loong_draw_state_patch_draw_info(ctx, state, info, draw,
                                            primitive_type, index_size)) {
         if (error && error_size)
            snprintf(error, error_size, "failed to patch the draw-info record");
         return false;
      }
      if (LOONG_DBG(LOONG_DBG_VERIFY_STATE)) {
         /* The safety net: build the same state into a zeroed block, apply the
          * same draw-info patch and compare every word the adopt path owns.  A
          * mismatch drops the entry, so a key that misses an input can only
          * cost time. */
         static struct loong_cmd_draw_state probe;
         memset(&probe, 0, sizeof(probe));
         probe.synced = false;
         if (loong_build_draw_state(ctx, info, draw, primitive_type, index_size,
                                    &probe) &&
             loong_draw_state_patch_draw_info(ctx, &probe, info, draw,
                                              primitive_type, index_size)) {
            for (unsigned i = LG200_DRAW_INFO_WORDS;
                 i < LOONG_DRAW_STATE_DWORDS; ++i) {
               if (probe.words[i] == state->words[i])
                  continue;
               static unsigned reported;
               if (reported++ < 8)
                  fprintf(stderr,
                          "loong: ADOPT MISMATCH key=%016llx slot=%u dword %u:"
                          " cached 0x%08x rebuild 0x%08x\n",
                          (unsigned long long)object_key, slot, i,
                          state->words[i], probe.words[i]);
               ctx->state_objects[slot].valid = false;
               break;
            }
         }
      }
      if (ctx->state_objects[slot].valid) {
         ctx->state_object_hits++;
         reused = true;
      }
   }
   if (!reused) {
      /* A rebuild writes every field of the block.  When the command
       * processor does not hold it (fresh block, or the batch was flushed) the
       * block starts from zero and the record that follows is the full block,
       * so the log has nothing to say - skip recording it. */
      if (!state->synced) {
         loong_cmd_state_reset(state);
         state->log_full = true;
      }
      if (!loong_build_draw_state(ctx, info, draw, primitive_type, index_size,
                                  state)) {
         if (error && error_size)
            snprintf(error, error_size, "failed to encode reviewed draw state");
         return false;
      }
      ctx->state_object_misses++;
      /* Publish from this full rebuild only, into the slot this draw already
       * resolved; a draw the adopt path cannot serve publishes nothing, so the
       * slot never holds a block whose addresses came from another draw. */
      /* The live set of the freshly built block: a 512-word scan, but this is
       * the rare path. */
      uint64_t live[LOONG_DRAW_STATE_DWORDS / 64] = { 0 };
      for (unsigned i = 0; i < LOONG_DRAW_STATE_DWORDS; ++i) {
         if (state->words[i])
            live[i / 64] |= UINT64_C(1) << (i % 64);
      }
      if (state == &ctx->draw_state)
         memcpy(ctx->live_block, live, sizeof(live));
      if (cacheable) {
         ctx->state_objects[slot].key = object_key;
         ctx->state_objects[slot].base = ctx->argument_base;
         memcpy(ctx->state_objects[slot].words, state->words,
                sizeof(ctx->state_objects[slot].words));
         memcpy(ctx->state_objects[slot].live, live, sizeof(live));
         loong_state_object_find_sites(ctx, slot, state);
         ctx->state_objects[slot].valid = true;
      } else {
         ctx->state_objects[slot].valid = false;
      }
   }
   loong_phase_note(ctx, LOONG_DRAW_PHASE_STATE, phase, &phase);
   if (error && error_size)
      error[0] = '\0';
   return true;
}

/* Adopt the record that was just appended: it is what the command processor's
 * state block now holds, so the next draw's record may be a delta against it.
 * The record form is also the only place that knows what a delta cost on the
 * wire, so the statistics are collected here. */
static void
loong_draw_note_state_record(struct loong_context *ctx,
                             const struct loong_cmd_draw_state *state,
                             size_t ib_dwords, unsigned windows)
{
   if (ib_dwords == LOONG_FULL_STATE_IB_DWORDS ||
       (windows == 1 && ib_dwords == LOONG_BATCH_STATE_DWORDS)) {
      ctx->stats.full_records++;
      return;
   }
   ctx->stats.delta_records++;
   ctx->stats.delta_dwords += ib_dwords;
   ctx->stats.delta_windows += windows;
   if (windows > ctx->stats.delta_window_max)
      ctx->stats.delta_window_max = windows;
}

/* Re-establish the whole state block inside the record buffer, keeping the
 * border-table preamble (six dwords, present only on a block that starts an
 * indirect buffer) in front of it.  Needed whenever the batch empties after the
 * record was built - a render-dependency flush inside the draw does exactly
 * that - because a delta may only extend a batch that already holds a record:
 * the command processor has no reason to still hold this block once the buffer
 * it was established in has been submitted, and on an interleaved client (the
 * onscreen path, where the display server submits between the driver's frames)
 * it does not. */
static bool
loong_draw_reemit_full_record(struct loong_context *ctx, uint32_t *ib,
                              size_t ib_capacity_dwords, bool has_preamble,
                              size_t *ib_dwords, unsigned *windows)
{
   const size_t preamble_dwords =
      has_preamble ? LOONG_BORDER_TABLE_PREAMBLE_DWORDS : 0;
   size_t record_dwords = 0;
   loong_cmd_state_unsync(&ctx->draw_state);
   if (!loong_cmd_emit_state_record(&ctx->draw_state, ib + preamble_dwords,
                                    ib_capacity_dwords - preamble_dwords,
                                    &record_dwords, windows))
      return false;
   *ib_dwords = record_dwords + preamble_dwords;
   return true;
}

/* Replay everything this submission will carry - the records the batch already
 * holds, then the record about to be appended - and compare it with the block
 * the draw was built from.  The two have to be identical: the command
 * processor is told exactly this, so a record that omits a changed dword is
 * silently wrong on the wire and no CPU-side test can see it.  Debug-only
 * (LOONG_VERIFY_STATE); a mismatch refuses the draw instead of submitting
 * it. */
static bool
loong_draw_verify_state(struct loong_context *ctx, const uint32_t *ib,
                        size_t ib_dwords, bool has_preamble,
                        unsigned windows)
{
   static uint32_t replayed[LOONG_DRAW_STATE_DWORDS];
   memset(replayed, 0, sizeof(replayed));
   size_t consumed = 0;
   /* The batch may chain several indirect buffers.  Each one is replayed on
    * its own: a chained buffer starts with a full block, and the pad between
    * two buffers is not a record. */
   uint32_t *map = loong_batch_ib_base_map(ctx);
   /* The first record is checked before append allocates an IB chunk. */
   if (!map && (ctx->batch_dwords || ctx->batch_segment_count))
      return false;
   for (unsigned i = 0; i < ctx->batch_segment_count; ++i) {
      const struct loong_batch_segment *seg = &ctx->batch_segments[i];
      if (!loong_cmd_replay_state(map + seg->start, seg->dwords, replayed,
                                  &consumed)) {
         fprintf(stderr,
                 "loong: VERIFY: segment %u (dwords %u) does not parse\n", i,
                 seg->dwords);
         return false;
      }
   }
   const uint64_t open_dwords = ctx->batch_dwords - ctx->batch_segment_start;
   if (open_dwords &&
       !loong_cmd_replay_state(map + ctx->batch_segment_start, open_dwords,
                               replayed, &consumed)) {
      fprintf(stderr, "loong: VERIFY: the batch's records do not parse\n");
      return false;
   }
   /* ib_dwords is the record's length in both forms: the border preamble is
    * inserted in front of it and does not change it (loong_cmd_prepend_border
    * _table_preamble keeps *ib_dwords), so the record starts at ib + preamble
    * and still spans ib_dwords dwords. */
   const size_t preamble =
      has_preamble ? LOONG_BORDER_TABLE_PREAMBLE_DWORDS : 0;
   if (ib_dwords < LOONG_STATE_RECORD_MIN_DWORDS ||
       !loong_cmd_replay_state(ib + preamble, ib_dwords, replayed, &consumed)) {
      fprintf(stderr,
              "loong: VERIFY: the new record does not parse (dwords %zu, "
              "preamble %zu, first %08x %08x %08x %08x, last %08x)\n",
              ib_dwords, preamble, ib[0], ib[1], ib[2], ib[3],
              ib_dwords ? ib[ib_dwords - 1] : 0);
      return false;
   }
   for (unsigned i = 0; i < LOONG_DRAW_STATE_DWORDS; ++i) {
      if (replayed[i] == ctx->draw_state.words[i])
         continue;
      fprintf(stderr,
              "loong: VERIFY: state mismatch at dword %u: the stream says "
              "0x%08x, the block says 0x%08x (%zu dwords, %u windows, "
              "batch %llu dwords)\n",
              i, replayed[i], ctx->draw_state.words[i], ib_dwords, windows,
              (unsigned long long)ctx->batch_dwords);
      return false;
   }
   return true;
}

static bool
loong_try_recover_context(struct loong_context *ctx)
{
   if (ctx->acceptance_unknown)
      return false;
   if (!ctx->lost)
      return true;

   struct loong_winsys *ws = loong_screen(ctx->base.screen)->ws;
   uint32_t state = 0, hangs = 0;
   if (!ctx->reset_observed &&
       (!ws->cs_context_query_reset(ctx->cs, &state, &hangs) &&
        (state || hangs)))
      ctx->reset_observed = true;
   if (!ctx->reset_observed)
      return false;
   if (!loong_batch_can_reclaim(ctx))
      return false;

   struct loong_cs_context *replacement = NULL;
   if (ws->cs_context_create(ws, &replacement) || !replacement)
      return false;

   /* The GPU reset invalidates every in-flight submission: drop the
    * batch contents and the pending fences.  The IB BO ring stays (it is
    * reused after the reset). */
   loong_batch_discard(ctx);
   ctx->border_table_preamble_emitted = false;
   ws->fence_reference(&ctx->last_fence, NULL);
   ws->fence_reference(&ctx->server_fence, NULL);
   loong_batch_drop_in_flight(ctx);
   ws->cs_context_destroy(ctx->cs);
   ctx->cs = replacement;
   ctx->lost = false;
   ctx->reset_observed = false;
   return true;
}

/* Release the per-draw xfb index expansion state (idempotent).  The
 * uploader's own reference keeps the buffer for reuse; the expansion's
 * extra references would otherwise pin retired buffers across draws.
 * Called only after the draw's fence (or on paths where the GPU never
 * saw the buffers). */
static void
loong_xfb_expansion_clear(struct loong_context *ctx)
{
   for (unsigned i = 0; i < ctx->xfb_expand_count; ++i) {
      pipe_resource_reference(&ctx->xfb_expand_resources[i], NULL);
      ctx->xfb_expand_addresses[i] = 0;
      ctx->xfb_expand_sizes[i] = 0;
      ctx->xfb_expand_strides[i] = 0;
   }
   ctx->xfb_expand_count = 0;
   pipe_resource_reference(&ctx->xfb_index_resource, NULL);
   ctx->xfb_index_address = 0;
   ctx->xfb_index_size = 0;
   ctx->xfb_index_active = false;
   ctx->xfb_record_base = 0;
   for (unsigned i = 0; i < ctx->tight_expand_count; ++i) {
      pipe_resource_reference(&ctx->tight_expand_resources[i], NULL);
      ctx->tight_expand_addresses[i] = 0;
      ctx->tight_expand_sizes[i] = 0;
      ctx->tight_expand_strides[i] = 0;
   }
   ctx->tight_expand_count = 0;
}

/* Indexed xfb draws reorder the vertex elements into invocation order.
 * The hardware resolves the index list into the per-lane v0 (the index
 * value), which both the attribute fetch and the xfb record address
 * consume; no invocation-order register exists, so the record placement would
 * follow the index values.  The expansion copies each vertex element per the
 * index list into upload
 * buffers and rewrites the draw as non-indexed: per-lane v0 then equals
 * the invocation id and the records land sequentially.  Out-of-range
 * indices read as zero components (the hardware fetch clamps to the
 * descriptor size). */
static bool
loong_xfb_expand_indices(struct loong_context *ctx,
                         const struct pipe_draw_info *info,
                         const struct pipe_draw_start_count_bias *draw,
                         struct pipe_draw_info *out_info,
                         struct pipe_draw_start_count_bias *out_draw,
                         char *error, size_t error_size)
{
   const uint64_t count = draw->count;
   const int32_t index_bias = draw->index_bias;

   if (!count) {
      *out_info = *info;
      out_info->index_size = 0;
      out_info->index.resource = NULL;
      *out_draw = *draw;
      out_draw->start = 0;
      out_draw->index_bias = 0;
      return true;
   }

   /* Preserve the original per-lane index values for gl_VertexID after the
    * draw is rewritten to non-indexed.  GL XFB records follow list-form
    * primitive order (a strip's odd triangle rotates its first two
    * vertices), so strip/fan/loop/quad inputs are converted to the
    * equivalent list here; otherwise the record order and the primitive
    * count both drift from the GL contract. */
   unsigned index_offset = 0;
   uint32_t *lane = NULL;
   uint64_t lane_count = 0;
   if (count <= UINT32_MAX / 4) {
      uint32_t *indices = malloc((size_t)count * sizeof(*indices));
      if (indices) {
         struct loong_cpu_map map;
         const uint8_t *index_bytes;
         if (!loong_map_indices(ctx, info, draw, &map, &index_bytes)) {
            free(indices);
            snprintf(error, error_size, "failed index snapshot");
            return false;
         }
         for (uint64_t j = 0; j < count; ++j) {
            if (info->index_size == 2) {
               uint16_t index;
               memcpy(&index, index_bytes + j * 2, sizeof(index));
               indices[j] = index;
            } else {
               memcpy(&indices[j], index_bytes + j * 4, sizeof(indices[j]));
            }
         }
         if (!loong_cpu_map_end(ctx, &map)) {
            free(indices);
            snprintf(error, error_size, "index snapshot END failed");
            return false;
         }
         lane = indices;
         lane_count = count;
         switch (info->mode) {
         case MESA_PRIM_TRIANGLE_STRIP:
         case MESA_PRIM_TRIANGLE_FAN:
         case MESA_PRIM_POLYGON:
         case MESA_PRIM_QUADS:
         case MESA_PRIM_QUAD_STRIP:
         case MESA_PRIM_LINE_STRIP:
         case MESA_PRIM_LINE_LOOP: {
            const bool lines = info->mode == MESA_PRIM_LINE_STRIP ||
                               info->mode == MESA_PRIM_LINE_LOOP;
            const uint64_t max_lanes =
               lines ? count * 2 : count * 3 + 8;
            uint32_t *expanded = max_lanes <= UINT32_MAX / sizeof(*expanded)
               ? malloc((size_t)max_lanes * sizeof(*expanded)) : NULL;
            if (!expanded) {
               free(lane);
               lane = NULL;
               break;
            }
            uint64_t p = 0;
            const uint32_t restart = info->primitive_restart
                                        ? info->restart_index
                                        : UINT32_MAX;
            if (info->mode == MESA_PRIM_TRIANGLE_STRIP) {
               uint64_t run_start = 0;
               bool odd = false;
               for (uint64_t j = 0; j <= count; ++j) {
                  if (j == count || indices[j] == restart) {
                     for (uint64_t k = run_start; k + 2 < j; ++k) {
                        if (odd) {
                           expanded[p++] = indices[k + 1];
                           expanded[p++] = indices[k];
                           expanded[p++] = indices[k + 2];
                        } else {
                           expanded[p++] = indices[k];
                           expanded[p++] = indices[k + 1];
                           expanded[p++] = indices[k + 2];
                        }
                        odd = !odd;
                     }
                     run_start = j + 1;
                     odd = false;
                  }
               }
            } else if (info->mode == MESA_PRIM_TRIANGLE_FAN ||
                       info->mode == MESA_PRIM_POLYGON) {
               uint64_t run_start = 0;
               for (uint64_t j = 0; j <= count; ++j) {
                  if (j == count || indices[j] == restart) {
                     for (uint64_t k = run_start + 1; k + 1 < j; ++k) {
                        expanded[p++] = indices[run_start];
                        expanded[p++] = indices[k];
                        expanded[p++] = indices[k + 1];
                     }
                     run_start = j + 1;
                  }
               }
            } else if (info->mode == MESA_PRIM_QUADS) {
               /* v1-v3 diagonal: see the synthetic quads list note. */
               for (uint64_t j = 0; j + 3 < count; j += 4) {
                  if (indices[j] == restart || indices[j + 1] == restart ||
                      indices[j + 2] == restart ||
                      indices[j + 3] == restart)
                     continue;
                  expanded[p++] = indices[j];
                  expanded[p++] = indices[j + 1];
                  expanded[p++] = indices[j + 3];
                  expanded[p++] = indices[j + 1];
                  expanded[p++] = indices[j + 2];
                  expanded[p++] = indices[j + 3];
               }
            } else if (info->mode == MESA_PRIM_QUAD_STRIP) {
               for (uint64_t j = 0; j + 3 < count; j += 2) {
                  if (indices[j] == restart || indices[j + 1] == restart ||
                      indices[j + 2] == restart ||
                      indices[j + 3] == restart)
                     continue;
                  expanded[p++] = indices[j];
                  expanded[p++] = indices[j + 1];
                  expanded[p++] = indices[j + 3];
                  expanded[p++] = indices[j + 1];
                  expanded[p++] = indices[j + 2];
                  expanded[p++] = indices[j + 3];
               }
            } else if (info->mode == MESA_PRIM_LINE_STRIP) {
               uint64_t run_start = 0;
               for (uint64_t j = 0; j <= count; ++j) {
                  if (j == count || indices[j] == restart) {
                     for (uint64_t k = run_start; k + 1 < j; ++k) {
                        expanded[p++] = indices[k];
                        expanded[p++] = indices[k + 1];
                     }
                     run_start = j + 1;
                  }
               }
            } else { /* LINE_LOOP */
               uint64_t run_start = 0;
               for (uint64_t j = 0; j <= count; ++j) {
                  if (j == count || indices[j] == restart) {
                     for (uint64_t k = run_start; k + 1 < j; ++k) {
                        expanded[p++] = indices[k];
                        expanded[p++] = indices[k + 1];
                     }
                     if (j - run_start >= 3) {
                        expanded[p++] = indices[j - 1];
                        expanded[p++] = indices[run_start];
                     }
                     run_start = j + 1;
                  }
               }
            }
            free(lane);
            lane = expanded;
            lane_count = p;
            break;
         }
         default:
            break;
         }
         if (lane && lane_count)
            u_upload_data_ref(ctx->base.stream_uploader, 0,
                              (unsigned)(lane_count * sizeof(*lane)), 4, lane,
                              &index_offset, &ctx->xfb_index_resource);
      }
   }
   if (lane && !lane_count) {
      *out_info = *info;
      out_info->index_size = 0;
      out_info->index.resource = NULL;
      out_info->primitive_restart = false;
      *out_draw = *draw;
      out_draw->start = out_draw->count = 0;
      out_draw->index_bias = 0;
      free(lane);
      return true;
   }
   if (!ctx->xfb_index_resource) {
      free(lane);
      loong_context_latch_error(ctx, -ENOMEM, "xfb index upload");
      snprintf(error, error_size, "xfb index upload failed");
      return false;
   }
   ctx->xfb_index_address =
      loong_resource(ctx->xfb_index_resource)->gpu_address + index_offset;
   ctx->xfb_index_size = lane_count * sizeof(uint32_t);
   ctx->xfb_index_active = true;

   bool ok = true;
   if (ctx->vertex_elements && ctx->vertex_elements->count &&
       ctx->vertex_buffer_count) {
      for (unsigned i = 0; i < ctx->vertex_elements->count && ok; ++i) {
         const struct pipe_vertex_element *element = &ctx->vertex_elements->elements[i];
         const unsigned buffer = element->vertex_buffer_index;
         if (buffer >= ctx->vertex_buffer_count || ctx->vertex_buffers[buffer].is_user_buffer) {
            loong_context_latch_error(ctx, -EINVAL, "xfb vertex binding");
            ok = false;
            break;
         }
         const struct pipe_vertex_buffer *vb = &ctx->vertex_buffers[buffer];
         struct loong_resource *resource = loong_resource(vb->buffer.resource);
         const unsigned element_bytes = util_format_get_blocksize(element->src_format);
         const unsigned output_stride = MAX2(element->src_stride, element_bytes);
         uint8_t *snapshot = loong_vertex_buffer_snapshot(ctx, resource,
            (uint64_t)vb->buffer_offset + element->src_offset, element->src_stride,
            element_bytes, output_stride, lane_count, lane, index_bias);
         if (!snapshot) { ok = false; break; }
         const unsigned total = (unsigned)(lane_count * output_stride);
         unsigned out_offset = 0;
         struct pipe_resource *outbuf = NULL;
         /* All source leases have ended before the uploader can reuse an
          * alias of the index or vertex BO. The binding takes its own ref. */
         u_upload_data_ref(ctx->base.stream_uploader, 0, total, 64,
                           snapshot, &out_offset, &outbuf);
         free(snapshot);
         if (!outbuf) {
            loong_context_latch_error(ctx, -ENOMEM, "xfb vertex upload");
            ok = false;
            break;
         }
         pipe_resource_reference(&ctx->xfb_expand_resources[i], outbuf);
         ctx->xfb_expand_addresses[i] = loong_resource(outbuf)->gpu_address + out_offset;
         ctx->xfb_expand_sizes[i] = total;
         ctx->xfb_expand_strides[i] = output_stride;
         ctx->xfb_expand_count = i + 1;
         pipe_resource_reference(&outbuf, NULL);
      }
   }
   if (!ok) {
      free(lane);
      loong_xfb_expansion_clear(ctx);
      snprintf(error, error_size, "xfb index expansion failed");
      return false;
   }
   *out_info = *info;
   out_info->index_size = 0;
   out_info->index.resource = NULL;
   out_info->primitive_restart = false;
   if (lane_count != count) {
      if (info->mode == MESA_PRIM_LINE_STRIP ||
          info->mode == MESA_PRIM_LINE_LOOP)
         out_info->mode = MESA_PRIM_LINES;
      else
         out_info->mode = MESA_PRIM_TRIANGLES;
   }
   *out_draw = *draw;
   out_draw->start = 0;
   out_draw->count = (unsigned)lane_count;
   out_draw->index_bias = 0;
   free(lane);
   return true;
}

/* Tight-stride RGB8/RGB16 integer elements: the hardware buffer fetch
 * mis-reads the 3-byte/6-byte strides, so expand the source into a
 * padded (4-byte/8-byte) upload before the draw.  The descriptor packer
 * then sees the regular RGBA8/RGBA16 layout it already handles. */
static bool
loong_expand_tight_vertex_buffers(struct loong_context *ctx,
                                  const struct pipe_draw_info *info,
                                  const struct pipe_draw_start_count_bias *draw)
{
   if (!ctx->vertex_elements)
      return true;
   for (unsigned i = 0; i < ctx->vertex_elements->count; ++i) {
      const struct pipe_vertex_element *element =
         &ctx->vertex_elements->elements[i];
      const unsigned components =
         util_format_get_nr_components(element->src_format);
      const bool tight8 = components == 3 && element->src_stride == 3 &&
         (element->src_format == PIPE_FORMAT_R8G8B8_UINT ||
          element->src_format == PIPE_FORMAT_R8G8B8_SINT);
      const bool tight16 = components == 3 && element->src_stride == 6 &&
         (element->src_format == PIPE_FORMAT_R16G16B16_UINT ||
          element->src_format == PIPE_FORMAT_R16G16B16_SINT);
      if (!tight8 && !tight16)
         continue;
      const unsigned new_stride = tight8 ? 4 : 8;
      const unsigned buffer = element->vertex_buffer_index;
      if (buffer >= ctx->vertex_buffer_count || ctx->vertex_buffers[buffer].is_user_buffer) {
         loong_context_latch_error(ctx, -EINVAL, "tight vertex binding");
         return false;
      }
      const struct pipe_vertex_buffer *vb = &ctx->vertex_buffers[buffer];
      struct loong_resource *res = loong_resource(vb->buffer.resource);
      if (!res || res->base.target != PIPE_BUFFER) {
         loong_context_latch_error(ctx, -EINVAL, "tight vertex resource");
         return false;
      }
      const uint64_t offset = (uint64_t)vb->buffer_offset + element->src_offset;
      const uint64_t total_vertices = info->index_size
         ? (offset <= res->base.width0 ? (res->base.width0 - offset) / element->src_stride : 0)
         : (uint64_t)draw->start + draw->count;
      uint8_t *snapshot = loong_vertex_buffer_snapshot(ctx, res, offset,
         element->src_stride, element->src_stride, new_stride, total_vertices, NULL, 0);
      if (!snapshot) return false;
      const unsigned total = (unsigned)(total_vertices * new_stride);
      unsigned out_offset = 0;
      struct pipe_resource *outbuf = NULL;
      u_upload_data_ref(ctx->base.stream_uploader, 0, total, 4,
                        snapshot, &out_offset, &outbuf);
      free(snapshot);
      if (!outbuf) {
         loong_context_latch_error(ctx, -ENOMEM, "tight vertex upload");
         return false;
      }
      pipe_resource_reference(&ctx->tight_expand_resources[i], outbuf);
      ctx->tight_expand_addresses[i] =
         loong_resource(outbuf)->gpu_address + out_offset;
      ctx->tight_expand_sizes[i] = total;
      ctx->tight_expand_strides[i] = new_stride;
      ctx->tight_expand_count = i + 1;
      pipe_resource_reference(&outbuf, NULL);
      if (LOONG_DBG(LOONG_DBG_DUMP_VB)) {
         fprintf(stderr, "loong: tight expand i=%u buf=%u verts=%llu stride=%u->%u\n",
                 i, buffer, (unsigned long long)total_vertices,
                 element->src_stride, new_stride);
      }
   }
   return true;
}

/* Line stipple with a repeat factor needs the phase accumulated across the
 * primitive's segments, i.e. the window-space length of every segment, which
 * only the vertex stage can produce.  The driver runs the application's draw
 * once more with the injected window-position output captured through
 * transform feedback, computes each segment's cumulative phase and then draws
 * every segment with its own phase shifted into the injected start varying.
 * Gated on the emulation having no simpler answer (factor >= 2 on a line
 * primitive) and only for small vertex counts. */
#define LOONG_STIPPLE_MEASURE_MAX_VERTICES 256

static void
loong_stipple_measure_vertices(struct loong_context *ctx,
                               const struct pipe_draw_info *info,
                               unsigned start, unsigned count,
                               float *positions)
{
   struct pipe_context *pctx = &ctx->base;
   struct pipe_screen *screen = pctx->screen;
   struct pipe_stream_output_target *target = NULL;
   struct pipe_stream_output_target *saved[PIPE_MAX_SO_BUFFERS];
   struct pipe_transfer *transfer = NULL;
   struct pipe_draw_start_count_bias scb = { .start = start, .count = count };
   /* Measure through a point list: strip/loop assembly can duplicate or
    * reorder the vertex sequence, while a point list runs the vertex stage
    * exactly once per vertex in order. */
   struct pipe_draw_info minfo = *info;
   minfo.mode = MESA_PRIM_POINTS;
   minfo.index_size = 0;
   struct pipe_resource *buffer;
   struct pipe_fence_handle *fence = NULL;
   const unsigned saved_count = ctx->so_target_count;
   const unsigned size = count * 8;
   unsigned offset = 0, i;
   void *mapped = NULL;

   if (!count || info->index_size)
      return;

   buffer = pipe_buffer_create(screen, 0, PIPE_USAGE_STAGING, size);
   if (!buffer)
      return;
   target = pctx->create_stream_output_target(pctx, buffer, 0, size);
   if (!target) {
      pipe_resource_reference(&buffer, NULL);
      return;
   }
   memcpy(saved, ctx->so_targets, sizeof(saved));

   pctx->set_stream_output_targets(pctx, 1, &target, &offset,
                                   MESA_PRIM_POINTS);
   ctx->stipple_measure_pass = true;
   loong_draw_vbo(pctx, &minfo, 0, NULL, &scb, 1);
   ctx->stipple_measure_pass = false;
   pctx->set_stream_output_targets(pctx, saved_count, saved, NULL,
                                   MESA_PRIM_POINTS);

   pctx->flush(pctx, &fence, PIPE_FLUSH_END_OF_FRAME);
   if (fence) {
      screen->fence_finish(screen, pctx, fence, OS_TIMEOUT_INFINITE);
      screen->fence_reference(screen, &fence, NULL);
   }

   mapped = pipe_buffer_map(pctx, buffer, PIPE_MAP_READ, &transfer);
   if (mapped) {
      const float *v = (const float *) mapped;
      for (i = 0; i < count; ++i) {
         positions[i * 2] = v[i * 2];
         positions[i * 2 + 1] = v[i * 2 + 1];
      }
      pipe_buffer_unmap(pctx, transfer);
   }

   pctx->stream_output_target_destroy(pctx, target);
   pipe_resource_reference(&buffer, NULL);
}

/* PRIMITIVES_GENERATED / PRIMITIVES_EMITTED are accumulated once per
 * submission from the draw's vertex count, so a draw the driver submits in
 * more than one piece would count twice; the (POINT, POINT) workaround below
 * therefore stands down while one of them is running. */
/* With fill_front = fill_back = POINT the rasterizer silently culls the
 * back-facing polygons of any draw that mixes facings: a CCW (front) and a CW
 * (back) quad in one GL_QUADS submission leaves the back one without a single
 * fragment - in either vertex order, for quads and for a triangle list - while
 * the same polygon on its own rasterizes its four corner points.  With both
 * polygons wound the same way both are drawn, and every other fill-mode pair
 * (FILL/POINT, POINT/LINE, LINE/LINE, ...) keeps the geometric face.  No
 * documented raster-config field restores it either (Raster Scan, Raster
 * Order, Bottom Edge Rule, Integer Coordinates, Edge Flag and Sample Rate all
 * leave the frame unchanged).  Culling itself works in that state, so the draw
 * is submitted twice, once with the front faces culled and once with the back
 * faces culled: each pass holds a single facing, the rasterizer draws it, and
 * the face the fragment shader sees is unchanged.  The passes reorder the
 * primitives, so overlapping front- and back-facing polygons reach an
 * order-dependent blend in the two-pass order instead of submission order. */
static bool
loong_polygon_point_fill_split(struct pipe_context *pctx,
                               const struct pipe_draw_info *info,
                               const struct pipe_draw_start_count_bias *draws)
{
   struct loong_context *ctx = loong_context(pctx);
   if (ctx->polygon_point_split_active || !ctx->rasterizer || !draws ||
       !draws[0].count)
      return false;
   if (ctx->rasterizer->fill_front != PIPE_POLYGON_MODE_POINT ||
       ctx->rasterizer->fill_back != PIPE_POLYGON_MODE_POINT)
      return false;
   /* Only the polygon primitives consult the fill mode. */
   switch (info->mode) {
   case MESA_PRIM_TRIANGLES:
   case MESA_PRIM_TRIANGLE_STRIP:
   case MESA_PRIM_TRIANGLE_FAN:
   case MESA_PRIM_QUADS:
   case MESA_PRIM_QUAD_STRIP:
   case MESA_PRIM_POLYGON:
      break;
   default:
      return false;
   }
   /* Both faces culled: the application draws nothing either way. */
   if ((ctx->rasterizer->cull_face & (PIPE_FACE_FRONT | PIPE_FACE_BACK)) ==
       (PIPE_FACE_FRONT | PIPE_FACE_BACK))
      return false;
   /* Transform feedback records follow submission order and the two passes
    * reorder the primitives; the stipple measurement pass is an internal XFB
    * draw as well.  A primitives query would be counted once per pass. */
   if (ctx->so_target_count || ctx->stipple_measure_pass ||
       loong_primitives_query_active(ctx))
      return false;

   ctx->polygon_point_split_active = true;
   ctx->polygon_point_extra_cull = PIPE_FACE_FRONT;
   loong_draw_vbo(pctx, info, 0, NULL, draws, 1);
   ctx->polygon_point_extra_cull = PIPE_FACE_BACK;
   loong_draw_vbo(pctx, info, 0, NULL, draws, 1);
   ctx->polygon_point_extra_cull = 0;
   ctx->polygon_point_split_active = false;
   return true;
}

/* Register every BO the IB this draw is about to append will reference in
 * the batch residency list.  That list is exactly what the kernel receives
 * as the submission's resources, and loonggpu_cs.c's
 * loonggpu_bo_vm_update_pte() syncs the submission against the page-table
 * update fence of precisely the BOs in it.  Page-table updates are
 * asynchronous on this part (vm_manager.vm_update_mode == 0 -> XDMA ring
 * jobs), so a BO the IB references but the list omits can be read by the GPU
 * while its PTE write is still queued: VM_CONTEXT1_PROTECTION_FAULT at the
 * first page whose PTE is still missing - the "resource base + 0x4000"
 * signature.  The list must therefore exist for the submission that actually
 * carries the IB, which is why loong_draw_vbo() calls this again after every
 * in-draw flush: a flush hands the list to the submission it just created and
 * clears the batch's copy, leaving any IB appended afterwards with no
 * residency at all.
 *
 * Idempotent: loong_batch_add_bo()/loong_batch_add_resource() ignore entries
 * that are already present (and the raw BOs are owned by their state
 * objects), so re-running it for one draw costs nothing. */
/* Diagnostic (LOONG_TRACE_MASK=1): every sampler slot that is *bound* but that
 * the compiler's texture_sampler_mask does not name.  If the residency loop
 * were gated on that mask, these would be exactly the textures a submission
 * could sample while holding no pipe_resource reference - which lets the
 * application's glDeleteTextures() (or the transfer layer's own staging
 * release) free and unmap the BO while the fetching draw is still queued.  Read
 * unconditionally (not behind LOONG_DBG) so it also works in a release
 * build. */
static void
loong_draw_trace_texture_mask(struct loong_context *ctx)
{
   if (!loong_dbg.trace_mask)
      return;

   for (unsigned s = 0; s < MESA_SHADER_STAGES; ++s) {
      if (s != MESA_SHADER_VERTEX && s != MESA_SHADER_GEOMETRY &&
          s != MESA_SHADER_FRAGMENT)
         continue;
      const struct loong_shader_variant *prog =
         s == MESA_SHADER_VERTEX     ? ctx->prepared_vs
         : s == MESA_SHADER_FRAGMENT ? ctx->prepared_fs
                                     : ctx->prepared_gs;
      if (!prog || !prog->binary.info.uses_texture)
         continue;
      const uint32_t mask = prog->texture_sampler_mask;
      for (unsigned slot = 0; slot < LOONG_MAX_TEXTURE_BINDINGS; ++slot) {
         const struct pipe_sampler_view *view;
         const struct pipe_sampler_state *sampler;
         if (!loong_program_get_texture_binding(ctx, s, slot, &view, &sampler))
            continue;
         if (!view || !view->texture || (mask & (1u << slot)))
            continue;
         fprintf(stderr,
                 "loong: BOUND-UNNAMED stage=%u slot=%u mask=0x%x bo=%p "
                 "w=%u h=%u d=%u samples=%u fmt=%u target=%u strided=%u\n",
                 s, slot, mask, (void *)loong_resource(view->texture)->bo,
                 view->texture->width0, view->texture->height0,
                 view->texture->depth0, view->texture->nr_samples,
                 (unsigned)view->texture->format,
                 (unsigned)view->texture->target,
                 (unsigned)loong_resource(view->texture)->stride);
      }
   }
}

/* The render-target set of the pending batch: one entry per resource, no
 * matter how many draws render to it.  A log instead of a set would make the
 * render-dependency scan walk LOONG_BATCH_MAX_BOS duplicates per sampled
 * texture and hold a reference per duplicate. */
static void
loong_batch_note_render_target(struct loong_context *ctx,
                               struct pipe_resource *res)
{
   if (!res)
      return;
   for (unsigned i = 0; i < ctx->batch_render_target_count; ++i) {
      if (ctx->batch_render_targets[i] == res)
         return;
   }
   if (ctx->batch_render_target_count >= LOONG_BATCH_MAX_BOS)
      return;
   pipe_resource_reference(
      &ctx->batch_render_targets[ctx->batch_render_target_count], res);
   ctx->batch_render_target_count++;
}

/* Buffer identity of @res for the residency signature: the GPU address its
 * command-stream references land on, 0 for "no buffer".
 *
 * The signature has to identify the *buffers* a draw references, not the
 * objects that own them.  The application frees and recreates those objects
 * continuously - a variant per program, a texture per case, an upload per
 * compile - and the allocator hands a freed address straight to the next one,
 * so the same pointer set can describe two draws whose buffers have nothing in
 * common.  Hashing the buffer's own address makes that read as a change, which
 * is what keeps a draw from riding the residency list built for its
 * predecessor.  The list is what the kernel walks to publish and fence the
 * page-table entries of the BOs it names (loonggpu_bo_vm_update_pte() in
 * loonggpu_cs.c, fed from this list), so a BO missing from it is fetched from a
 * translation that has not been written yet: a protection fault on the first
 * page of a mapping whose update was still queued behind the submission.
 *
 * An address is stronger than a pointer here in one more way: the VA allocator
 * never hands out a range that is still mapped, so two live buffers cannot
 * carry the same address. */
static uint64_t
loong_res_identity(struct pipe_resource *res)
{
   return res ? loong_resource(res)->gpu_address : 0;
}

/* Resident buffers one draw can add on top of an existing list: the stage
 * uploads, the argument block, the border table, the null scratch, every colour
 * attachment, the depth surface, the index buffer, the streamout targets, the
 * expansions, the sampled views and the uniform/storage blocks.  The batch ends
 * while this much room is left in the kernel's per-submission list. */
#define LOONG_RESIDENCY_BOS_HEADROOM (LOONG_BATCH_MAX_BOS / 2)

static bool
loong_draw_add_residency(struct loong_context *ctx,
                         const struct pipe_draw_info *draw_info)
{
   struct loong_screen *screen = loong_screen(ctx->base.screen);
   /*
    * The kernel accepts at most LOONG_BATCH_MAX_BOS resident buffers per
    * submission (the BO list loonggpu_cs.c parses) and a draw cannot know in
    * advance how many it will add, so the batch ends while a whole draw's worth
    * of headroom is left.  Overflowing the list instead refuses the
    * submission: the draw in progress is dropped, and - because a CPU map
    * drains the batch - the failure surfaces as GL_OUT_OF_MEMORY from
    * glReadPixels or glTexSubImage, an operation that has nothing to do with
    * the cause.
    */
   if (ctx->batch_bo_count + LOONG_RESIDENCY_BOS_HEADROOM > LOONG_BATCH_MAX_BOS &&
       loong_batch_has_pending(ctx) &&
       !loong_batch_flush_site(ctx, LOONG_FLUSH_SITE_DRAW_RESIDENCY))
      return false;
   /* The inputs of this block change rarely (attachments, vertex buffers,
    * streamout targets, the bound variants' upload buffers). When they have not
    * changed and the batch still holds its list, everything below is already in
    * it: adding a BO twice is a no-op, so skipping the adds is equivalent.
    *
    * "Have not changed" is decided on buffer identity (loong_res_identity), not
    * on object pointers, for the reason stated there.
    *
    * "Still holds its list" is the epoch comparison below, not a guess from the
    * inputs: the block is not the only writer.  The submit adds the command
    * memory and the marker, a query begin adds its query buffer, and a flush, a
    * discard or a lost context empties the list - all of them move
    * batch_bo_epoch, so a list this block did not build can never be mistaken
    * for one it did. */
   uint64_t signature = UINT64_C(0xcbf29ce484222325);
   signature = (signature ^ (uint64_t)(uintptr_t)ctx->prepared_vs) *
               UINT64_C(0x100000001b3);
   signature = (signature ^
                (ctx->prepared_vs ? ctx->prepared_vs->upload.gpu_address : 0)) *
               UINT64_C(0x100000001b3);
   signature = (signature ^ (uint64_t)(uintptr_t)ctx->prepared_gs) *
               UINT64_C(0x100000001b3);
   signature = (signature ^
                (ctx->prepared_gs ? ctx->prepared_gs->upload.gpu_address : 0)) *
               UINT64_C(0x100000001b3);
   signature = (signature ^ (uint64_t)(uintptr_t)ctx->prepared_fs) *
               UINT64_C(0x100000001b3);
   signature = (signature ^
                (ctx->prepared_fs ? ctx->prepared_fs->upload.gpu_address : 0)) *
               UINT64_C(0x100000001b3);
   signature = (signature ^ (uint64_t)ctx->framebuffer.nr_cbufs) *
               UINT64_C(0x100000001b3);
   for (unsigned i = 0; i < ctx->framebuffer.nr_cbufs; ++i)
      signature = (signature ^
                   loong_res_identity(ctx->framebuffer.cbufs[i].texture)) *
                  UINT64_C(0x100000001b3);
   signature = (signature ^
                loong_res_identity(ctx->framebuffer.zsbuf.texture)) *
               UINT64_C(0x100000001b3);
   signature = (signature ^ (uint64_t)ctx->vertex_buffer_count) *
               UINT64_C(0x100000001b3);
   for (unsigned i = 0; i < ctx->vertex_buffer_count; ++i) {
      signature = (signature ^
                   loong_res_identity(
                      ctx->vertex_buffers[i].buffer.resource)) *
                  UINT64_C(0x100000001b3);
      signature = (signature ^ (uint64_t)ctx->vertex_buffers[i].buffer_offset) *
                  UINT64_C(0x100000001b3);
   }
   signature = (signature ^ (uint64_t)ctx->so_target_count) *
               UINT64_C(0x100000001b3);
   for (unsigned i = 0; i < ctx->so_target_count; ++i)
      signature = (signature ^
                   loong_res_identity(ctx->so_targets[i]
                                         ? ctx->so_targets[i]->buffer
                                         : NULL)) *
                  UINT64_C(0x100000001b3);
   /*
    * The two per-draw expansions register themselves further down
    * (xfb_expand_resources/_releases and tight_expand_resources/_releases).
    * They are rebuilt from the stream uploader on every draw that needs them,
    * so a fresh allocation appears exactly when the application repeats the
    * same indexed streamout or tight-stride draw.  The rule the block below
    * states - everything it registers has to be in this hash - covers them.
    */
   signature = (signature ^ (uint64_t)ctx->xfb_expand_count) *
               UINT64_C(0x100000001b3);
   for (unsigned i = 0; i < ctx->xfb_expand_count; ++i)
      signature = (signature ^
                   loong_res_identity(ctx->xfb_expand_resources[i])) *
                  UINT64_C(0x100000001b3);
   signature = (signature ^ (uint64_t)ctx->tight_expand_count) *
               UINT64_C(0x100000001b3);
   for (unsigned i = 0; i < ctx->tight_expand_count; ++i)
      signature = (signature ^
                   loong_res_identity(ctx->tight_expand_resources[i])) *
                  UINT64_C(0x100000001b3);
   signature = (signature ^ loong_res_identity(ctx->xfb_index_resource)) *
               UINT64_C(0x100000001b3);
   signature = (signature ^ (uint64_t)draw_info->index_size) *
               UINT64_C(0x100000001b3);
   /* The index union is undefined for non-indexed draws. User indices have
    * already been uploaded before reaching this resource-only path. */
   if (draw_info->index_size)
      signature = (signature ^ loong_res_identity(draw_info->index.resource)) *
                  UINT64_C(0x100000001b3);
   signature = (signature ^ (uint64_t)ctx->pending_end_count) *
               UINT64_C(0x100000001b3);
   signature = (signature ^ (uint64_t)ctx->pending_partial_count) *
               UINT64_C(0x100000001b3);
   for (unsigned i = 0; i < ctx->pending_partial_count; ++i)
      signature = (signature ^ ctx->pending_partial[i]->va) *
                  UINT64_C(0x100000001b3);
   /* The ends are the same list from the other side: the count alone does not
    * name them, and two draws that end one query each can hold the same count
    * with different buffers.  A hit here has to mean "the list below is
    * already in the submission", so the buffer identity is what is hashed. */
   for (unsigned i = 0; i < ctx->pending_end_count; ++i)
      signature = (signature ^ (uint64_t)(uintptr_t)ctx->pending_end[i]->bo) *
                  UINT64_C(0x100000001b3);
   /* The begins are registered further down (pending_begin[i]->bo) but were
    * the one member of that list this hash did not name: a draw that starts a
    * query and ends none has the same attachments, variants, bindings and
    * end/partial counts as the draw before it, so it took the fast path and the
    * begin's query buffer never joined the submission - while the draw's record
    * still carries the begin packet naming that buffer's GPU address.  That is
    * the "address the state block names, buffer the submission does not list"
    * shape the rest of this hash exists to prevent. */
   signature = (signature ^ (uint64_t)ctx->pending_begin_count) *
               UINT64_C(0x100000001b3);
   for (unsigned i = 0; i < ctx->pending_begin_count; ++i)
      signature = (signature ^ (uint64_t)(uintptr_t)ctx->pending_begin[i]->bo) *
                  UINT64_C(0x100000001b3);
   /* The vertex scratch arena is bump-allocated per draw and a new arena can
    * start between two otherwise identical draws (loong_state_abi.c retires the
    * old one when the draw does not fit).  The arena BO is what a spilling
    * vertex stage writes and what the submission has to list, so a draw that
    * begins a new arena must not take the fast path. */
   signature = (signature ^ (uint64_t)(uintptr_t)ctx->scratch_arena.bo) *
               UINT64_C(0x100000001b3);
   signature = (signature ^ (uint64_t)ctx->scratch_retired_count) *
               UINT64_C(0x100000001b3);
   /*
    * Everything the block below registers has to be in this hash.  The
    * framebuffer, the vertex buffers, the streamout targets and the shader
    * variants are in it already; the sampled textures, the uniform blocks and
    * the shader storage buffers are added here.  Without them a draw that keeps
    * the same attachments and variants while sampling a *different* texture
    * takes the fast path, that texture never joins the batch's residency list,
    * and nothing keeps it alive: the application deletes it, the VA is
    * unmapped, and the queued draw fetches from a translation that no longer
    * exists (kernel: fault type 4, "an address nothing maps").  The set is
    * bounded, so hashing it costs a loop, not a submission.
    */
   {
      static const enum mesa_shader_stage stages[3] = {
         MESA_SHADER_VERTEX, MESA_SHADER_GEOMETRY, MESA_SHADER_FRAGMENT };
      const struct loong_shader_variant *prepared[3] = {
         ctx->prepared_vs, ctx->prepared_gs, ctx->prepared_fs };

      for (unsigned s = 0; s < 3; ++s) {
         if (!prepared[s])
            continue;
         if (prepared[s]->binary.info.uses_texture) {
            for (unsigned slot = 0; slot < LOONG_MAX_TEXTURE_BINDINGS; ++slot) {
               const struct pipe_sampler_view *view;
               const struct pipe_sampler_state *sampler;

               if (!loong_program_get_texture_binding(ctx, stages[s], slot,
                                                      &view, &sampler))
                  continue;
               signature = (signature ^ (uint64_t)(uintptr_t)view) *
                           UINT64_C(0x100000001b3);
               signature = (signature ^
                            loong_res_identity(view ? view->texture : NULL)) *
                           UINT64_C(0x100000001b3);
            }
         }
         if (prepared[s]->binary.info.uses_ubo) {
            for (unsigned slot = 0; slot < LOONG_MAX_UBO_BINDINGS; ++slot)
               signature = (signature ^
                            loong_res_identity(
                               ctx->ubo_bindings[stages[s]][slot].buffer)) *
                           UINT64_C(0x100000001b3);
         }
         if (prepared[s]->binary.info.uses_ssbo) {
            for (unsigned slot = 0; slot < LOONG_MAX_SHADER_BUFFERS; ++slot)
               signature = (signature ^
                            loong_res_identity(
                               ctx->ssbo_bindings[stages[s]][slot].buffer)) *
                           UINT64_C(0x100000001b3);
         }
      }
   }
   if (ctx->residency_signature_valid &&
       ctx->residency_signature == signature &&
       ctx->residency_epoch == ctx->batch_bo_epoch)
      return true;
   bool residency_ok =
      loong_batch_add_bo(ctx, ctx->prepared_vs->upload.bo) &&
      (!ctx->prepared_gs ||
       loong_batch_add_bo(ctx, ctx->prepared_gs->upload.bo)) &&
      loong_batch_add_bo(ctx, ctx->prepared_fs->upload.bo) &&
      loong_batch_add_bo(ctx, ctx->argument_bo) &&
      loong_batch_add_bo(ctx, screen->border_color_bo) &&
      /* The descriptor of an absent UBO/SSBO binding is not empty: it points
       * at this scratch range (loong_context.h, null_buffer_bo), so the shader
       * dereferences it and the submission has to name it. */
      (!ctx->null_buffer_bo || loong_batch_add_bo(ctx, ctx->null_buffer_bo));
   if (ctx->xfb_index_active && ctx->xfb_index_resource)
      residency_ok &= loong_batch_add_resource(ctx, ctx->xfb_index_resource);
   for (unsigned i = 0; i < ctx->framebuffer.nr_cbufs; ++i) {
      if (ctx->framebuffer.cbufs[i].texture) {
         residency_ok &= loong_batch_add_resource(
            ctx, ctx->framebuffer.cbufs[i].texture);
         /* Track it as written by this batch (feedback-loop barrier). */
         loong_batch_note_render_target(ctx, ctx->framebuffer.cbufs[i].texture);
      }
   }
   if (ctx->framebuffer.zsbuf.texture) {
      residency_ok &= loong_batch_add_resource(
         ctx, ctx->framebuffer.zsbuf.texture);
      loong_batch_note_render_target(ctx, ctx->framebuffer.zsbuf.texture);
   }
   /* The streamout stores write their target buffers, so a later draw
    * that fetches one needs the same barrier a render-target read gets. */
   for (unsigned i = 0; i < ctx->so_target_count; ++i) {
      struct pipe_resource *res =
         ctx->so_targets[i] ? ctx->so_targets[i]->buffer : NULL;
      if (!res)
         continue;
      residency_ok &= loong_batch_add_resource(ctx, res);
      loong_batch_note_render_target(ctx, res);
   }
   if (ctx->prepared_vs->binary.info.uses_vertex_inputs) {
      if (ctx->xfb_expand_count) {
         for (unsigned i = 0; i < ctx->xfb_expand_count; ++i) {
            residency_ok &= loong_batch_add_resource(
               ctx, ctx->xfb_expand_resources[i]);
         }

      } else {
         for (unsigned i = 0; i < ctx->vertex_elements->count; ++i) {
            const unsigned buffer =
               ctx->vertex_elements->elements[i].vertex_buffer_index;
            residency_ok &= loong_batch_add_resource(
               ctx, ctx->vertex_buffers[buffer].buffer.resource);
         }
      }
      /* Tight-stride RGB8/RGB16 integer attributes are *not* fetched from
       * the application's vertex buffer: loong_expand_tight_vertex_buffers()
       * copies them into a padded staging upload, and loong_state.c points
       * the vertex-element descriptor at that upload instead - the exact
       * shape the xfb expansion above has, which is why the two lists look
       * alike.
       *
       * The uploads therefore have to join the residency list exactly like
       * the xfb expansion's.  Leaving them out is not a performance question:
       * the list is what the kernel walks to update and fence a BO's
       * page-table entries (loonggpu_bo_vm_update_pte() in loonggpu_cs.c, fed
       * from this list through drm_loonggpu_bo_list), so a BO the descriptors
       * name and the list omits is neither validated nor waited for and the
       * GPU can fetch from it before its page-table update has retired.  The
       * kernel reports that as a protection fault on a VA the VM tree already
       * maps ("GPU fault on a present mapping", addr_mapped=yes - GEM_VA MAP
       * inserted the mapping, the submission that lists the BO writes the
       * PTEs), and its flush-TLB-and-retry path cannot clear it because the
       * page-table entry itself is not there yet: the engine stays stalled
       * until its ring times out, which quarantines CPIPE, resets the GPU and
       * ends in "[CRTC:40:crtc-0] flip_done timed out" - the frozen desktop.
       *
       * Each expansion owns a resource reference, so uploader rollover does
       * not require a second list retaining the same allocations. */
      for (unsigned i = 0; i < ctx->tight_expand_count; ++i) {
         if (ctx->tight_expand_resources[i])
            residency_ok &= loong_batch_add_resource(
               ctx, ctx->tight_expand_resources[i]);
      }

   }
   /* Vertex-stage scratch (lco_abi.h LCO_ABI_VS_SCRATCH_*): a shader that
    * spills writes the arena through the descriptor the argument block stages,
    * and it is the submission's buffer list that makes the kernel write that
    * BO's page-table entries and fence them.  Nothing named it, so the first
    * draw whose spilling vertex stage touched a freshly created arena was a
    * fetch and a store into a translation the hardware had not been given -
    * the same shape the tight-expansion arm above describes.  Retired arenas
    * stay listed as long as the batch lives: the draws already queued in it
    * name them through their argument blocks, even though the current draw's
    * shader sees only the current one. */
   if (ctx->prepared_vs && ctx->prepared_vs->binary.info.scratch_size) {
      if (ctx->scratch_arena.bo)
         residency_ok &= loong_batch_add_bo(ctx, ctx->scratch_arena.bo);
      for (unsigned i = 0; i < ctx->scratch_retired_count; ++i) {
         if (ctx->scratch_retired[i].bo)
            residency_ok &=
               loong_batch_add_bo(ctx, ctx->scratch_retired[i].bo);
      }
   }
   /* The GS constant root carries a buffer descriptor for the GS stats
    * counter whenever a geometry stage is bound (loong_state.c packs it
    * under write_gs_mirrors, i.e. ctx->prepared_gs, with ctx->gs_stats_bo);
    * the dynamic-emitter arm adds the BO for the draws that publish to it,
    * but the descriptor exists for every GS draw, so the BO is listed here
    * for every GS draw.  Same rule as the uploads above: an address the
    * state object names must be a buffer the submission lists. */
   if (ctx->prepared_gs && ctx->gs_stats_bo)
      residency_ok &= loong_batch_add_bo(ctx, ctx->gs_stats_bo);
   /* Register every sampler view the stage has *actually bound*, not the
    * subset the compiler's texture_sampler_mask happens to name.  The mask
    * proves which descriptors the shader reads; the residency list is what
    * keeps the BO alive and what the kernel uses to synchronise the submission
    * against the BO's page-table update (loonggpu_cs.c
    * loonggpu_bo_vm_update_pte() walks exactly this list).  A texture the mask
    * misses is therefore held by nobody: the application's glDeleteTextures()
    * frees it as soon as the state tracker drops it, while the submission that
    * samples it is still executing - the VM mapping is cleared under a live
    * fetch, the still-warm TLB entry covers the first 16 KiB page and the next
    * page raises the protection fault that kills the device. */
   if (ctx->prepared_fs->binary.info.uses_texture) {
      for (unsigned slot = 0; slot < LOONG_MAX_TEXTURE_BINDINGS; ++slot) {
         const struct pipe_sampler_view *view;
         const struct pipe_sampler_state *sampler;
         if (!loong_program_get_texture_binding(ctx, MESA_SHADER_FRAGMENT,
                                            slot, &view, &sampler))
            continue;
         if (!view || !view->texture)
            continue;
         residency_ok &= loong_batch_add_resource(ctx, view->texture);
      }
   }
   /* Same rule for the vertex stage as for the fragment arm above. */
   if (ctx->prepared_vs->binary.info.uses_texture) {
      for (unsigned slot = 0; slot < LOONG_MAX_TEXTURE_BINDINGS; ++slot) {
         const struct pipe_sampler_view *view;
         const struct pipe_sampler_state *sampler;
         if (!loong_program_get_texture_binding(ctx, MESA_SHADER_VERTEX,
                                                slot, &view, &sampler))
            continue;
         if (!view || !view->texture)
            continue;
         residency_ok &= loong_batch_add_resource(ctx, view->texture);
      }
   }
   /* Same rule for the geometry stage as for the fragment arm above. */
   if (ctx->prepared_gs && ctx->prepared_gs->binary.info.uses_texture) {
      for (unsigned slot = 0; slot < LOONG_MAX_TEXTURE_BINDINGS; ++slot) {
         const struct pipe_sampler_view *view;
         const struct pipe_sampler_state *sampler;
         if (!loong_program_get_texture_binding(ctx, MESA_SHADER_GEOMETRY,
                                                slot, &view, &sampler))
            continue;
         if (!view || !view->texture)
            continue;
         residency_ok &= loong_batch_add_resource(ctx, view->texture);
      }
   }
   /* UBO buffers are read by the deferred draws through their packed
    * descriptors, exactly like SSBOs: they must join the batch residency list.
    * Without this the buffer is neither kept alive for the submission nor
    * recognised by loong_batch_flush_read_dependency(), so a glBufferSubData()
    * between two batched draws lands under the earlier one. */
   if (ctx->prepared_vs->binary.info.uses_ubo) {
      for (unsigned slot = 0; slot < LOONG_MAX_UBO_BINDINGS; ++slot) {
         const struct loong_ubo_binding *binding =
            &ctx->ubo_bindings[MESA_SHADER_VERTEX][slot];
         if (binding->buffer)
            residency_ok &= loong_batch_add_resource(ctx, binding->buffer);
      }
   }
   if (ctx->prepared_fs->binary.info.uses_ubo) {
      for (unsigned slot = 0; slot < LOONG_MAX_UBO_BINDINGS; ++slot) {
         const struct loong_ubo_binding *binding =
            &ctx->ubo_bindings[MESA_SHADER_FRAGMENT][slot];
         if (binding->buffer)
            residency_ok &= loong_batch_add_resource(ctx, binding->buffer);
      }
   }
   if (ctx->prepared_gs && ctx->prepared_gs->binary.info.uses_ubo) {
      for (unsigned slot = 0; slot < LOONG_MAX_UBO_BINDINGS; ++slot) {
         const struct loong_ubo_binding *binding =
            &ctx->ubo_bindings[MESA_SHADER_GEOMETRY][slot];
         if (binding->buffer)
            residency_ok &= loong_batch_add_resource(ctx, binding->buffer);
      }
   }
   /* Each stage's SSBO descriptor table points at that stage's bindings, so
    * every stage that declares an SSBO keeps its own buffers resident. */
   if (ctx->prepared_vs->binary.info.uses_ssbo) {
      for (unsigned slot = 0; slot < LOONG_MAX_SHADER_BUFFERS; ++slot) {
         const struct loong_ubo_binding *binding =
            &ctx->ssbo_bindings[MESA_SHADER_VERTEX][slot];
         if (binding->buffer) {
            loong_batch_add_shader_write(ctx, binding->buffer);
            residency_ok &= loong_batch_add_resource(ctx, binding->buffer);
         }
      }
   }
   if (ctx->prepared_gs && ctx->prepared_gs->binary.info.uses_ssbo) {
      for (unsigned slot = 0; slot < LOONG_MAX_SHADER_BUFFERS; ++slot) {
         const struct loong_ubo_binding *binding =
            &ctx->ssbo_bindings[MESA_SHADER_GEOMETRY][slot];
         if (binding->buffer) {
            loong_batch_add_shader_write(ctx, binding->buffer);
            residency_ok &= loong_batch_add_resource(ctx, binding->buffer);
         }
      }
   }
   if (ctx->prepared_fs->binary.info.uses_ssbo) {
      for (unsigned slot = 0; slot < LOONG_MAX_SHADER_BUFFERS; ++slot) {
         const struct loong_ubo_binding *binding =
            &ctx->ssbo_bindings[MESA_SHADER_FRAGMENT][slot];
         if (binding->buffer) {
            loong_batch_add_shader_write(ctx, binding->buffer);
            residency_ok &= loong_batch_add_resource(ctx, binding->buffer);
         }
      }
   }
   if (draw_info->index_size) {
      residency_ok &= loong_batch_add_resource(
         ctx, draw_info->index.resource);
   }
   /* The query packets ride this draw's record: the end and partial samples
    * always, and a begin sample that was still queued when the record was built
    * (loong_draw_vbo appends them next to the state block).  Every one of them
    * names the query's GPU address, so the query buffer belongs in the list
    * exactly like the buffers the state block names. */
   for (unsigned i = 0; i < ctx->pending_begin_count; i++) {
      residency_ok &= loong_batch_add_bo(ctx, ctx->pending_begin[i]->bo);
   }
   for (unsigned i = 0; i < ctx->pending_end_count; i++) {
      residency_ok &= loong_batch_add_bo(ctx, ctx->pending_end[i]->bo);
   }
   for (unsigned i = 0; i < ctx->pending_partial_count; i++) {
      residency_ok &= loong_batch_add_bo(ctx, ctx->pending_partial[i]->bo);
   }
   loong_draw_trace_texture_mask(ctx);
   if (residency_ok) {
      ctx->residency_signature = signature;
      ctx->residency_epoch = ctx->batch_bo_epoch;
      ctx->residency_signature_valid = true;
   } else {
      ctx->residency_signature_valid = false;
   }
   return residency_ok;
}

/* Stage user memory for this draw only. The binding union never owns the
 * caller's pointer; temporary uploads own references until the inner draw has
 * captured them. Restore bindings even when preparation or submission fails.
 * Instance ranges follow u_vbuf; nonzero baseInstance remains unsupported. */
static void
loong_draw_user_vertices(struct loong_context *ctx,
                         const struct pipe_draw_info *info,
                         const struct pipe_draw_start_count_bias *draw)
{
   if (!draw->count || !info->instance_count) return;
   /* Match the existing direct-draw gate before reading client memory. */
   if (info->start_instance) { ctx->draw_failures++; return; }
   uint32_t *indices = NULL;
   struct pipe_resource *uploads[LOONG_MAX_VERTEX_BUFFERS] = {0};
   unsigned offsets[LOONG_MAX_VERTEX_BUFFERS] = {0};
   uint64_t needed[LOONG_MAX_VERTEX_BUFFERS] = {0};
   struct pipe_vertex_buffer saved[LOONG_MAX_VERTEX_BUFFERS];
   const unsigned count = ctx->vertex_buffer_count;
   memcpy(saved, ctx->vertex_buffers, count * sizeof(*saved));
   int64_t min_vertex = draw->start;
   int64_t max_vertex = (uint64_t)draw->start + draw->count - 1;
   if (info->index_size) {
      struct loong_cpu_map map;
      const uint8_t *data;
      if ((uint64_t)draw->count * sizeof(*indices) > SIZE_MAX) goto invalid;
      if (!loong_map_indices(ctx, info, draw, &map, &data)) goto fail;
      indices = malloc((size_t)draw->count * sizeof(*indices));
      if (!indices) {
         loong_cpu_map_end(ctx, &map);
         goto oom;
      }
      uint32_t smallest = UINT32_MAX, largest = 0;
      bool any = false;
      for (unsigned i = 0; i < draw->count; ++i) {
         if (info->index_size == 2) {
            uint16_t index;
            memcpy(&index, data + (size_t)i * 2, sizeof(index));
            indices[i] = index;
         } else {
            memcpy(&indices[i], data + (size_t)i * 4, sizeof(indices[i]));
         }
         if (info->primitive_restart && indices[i] == info->restart_index) continue;
         smallest = MIN2(smallest, indices[i]);
         largest = MAX2(largest, indices[i]);
         any = true;
      }
      if (!loong_cpu_map_end(ctx, &map)) goto fail;
      if (!any) { free(indices); return; }
      min_vertex = (int64_t)smallest + draw->index_bias;
      max_vertex = (int64_t)largest + draw->index_bias;
   }

   /* Gallium transfer boxes have signed dimensions. Leave room for the
    * uploader's page rounding and validate multiplication before doing it. */
   const uint64_t limit = INT_MAX - 4095u;
   for (unsigned i = 0; ctx->vertex_elements && i < ctx->vertex_elements->count; ++i) {
      const struct pipe_vertex_element *e = &ctx->vertex_elements->elements[i];
      const unsigned slot = e->vertex_buffer_index;
      if (slot >= count) goto invalid;
      if (!saved[slot].is_user_buffer) continue;
      const unsigned bytes = util_format_get_blocksize(e->src_format);
      if (!saved[slot].buffer.user || !bytes || e->src_stride > UINT16_MAX) goto invalid;
      uint64_t last = 0;
      if (e->src_stride) {
         if (e->instance_divisor)
            last = (uint64_t)info->start_instance + (info->instance_count - 1) / e->instance_divisor;
         else {
            if (min_vertex < 0) goto invalid;
            last = max_vertex;
         }
      }
      if (e->src_offset + (uint64_t)bytes > limit ||
          (e->src_stride && last > (limit - e->src_offset - bytes) / e->src_stride))
         goto invalid;
      needed[slot] = MAX2(needed[slot], e->src_offset + last * e->src_stride + bytes);
   }
   for (unsigned slot = 0; slot < count; ++slot) {
      if (!needed[slot]) continue;
      const uintptr_t base = (uintptr_t)saved[slot].buffer.user;
      if (saved[slot].buffer_offset > UINTPTR_MAX - base ||
          needed[slot] > UINTPTR_MAX - base - saved[slot].buffer_offset) goto invalid;
      void *map = NULL;
      u_upload_alloc_ref(ctx->base.stream_uploader, 0, (unsigned)needed[slot], 4,
                         &offsets[slot], &uploads[slot], &map);
      if (!map || !uploads[slot]) goto oom;
      memset(map, 0, (size_t)needed[slot]);
      const uint8_t *source = (const uint8_t *)saved[slot].buffer.user + saved[slot].buffer_offset;
      for (unsigned i = 0; i < ctx->vertex_elements->count; ++i) {
         const struct pipe_vertex_element *e = &ctx->vertex_elements->elements[i];
         if (e->vertex_buffer_index != slot) continue;
         const unsigned bytes = util_format_get_blocksize(e->src_format);
         const uint64_t elements = !e->src_stride ? 1 : e->instance_divisor
            ? (uint64_t)(info->instance_count - 1) / e->instance_divisor + 1 : draw->count;
         for (uint64_t j = 0; j < elements; ++j) {
            uint64_t vertex = 0;
            if (e->src_stride) {
               if (e->instance_divisor) vertex = (uint64_t)info->start_instance + j;
               else if (indices) {
                  if (info->primitive_restart && indices[j] == info->restart_index) continue;
                  vertex = (int64_t)indices[j] + draw->index_bias;
               } else vertex = (uint64_t)draw->start + j;
            }
            const uint64_t offset = e->src_offset + vertex * e->src_stride;
            /* Copy only referenced elements, never user padding or the old
             * unconditional extra four bytes after the final element. */
            memcpy((uint8_t *)map + offset, source + offset, bytes);
         }
      }
   }
   free(indices);
   indices = NULL;
   /* uploads[] owns the temporary binding references for this synchronous
    * inner draw. Leave real-resource bindings and their references untouched;
    * no reference helper may interpret a saved user pointer as a resource. */
   for (unsigned i = 0; i < count; ++i) {
      if (!saved[i].is_user_buffer) continue;
      ctx->vertex_buffers[i] = (struct pipe_vertex_buffer) {
         .buffer.resource = uploads[i], .buffer_offset = offsets[i],
      };
   }
   loong_state_generation_bump(ctx);
   loong_draw_vbo(&ctx->base, info, 0, NULL, draw, 1);
   /* Only borrowed user bindings were replaced. The batch retained every
    * resource it used before any temporary reference is released here. */
   memcpy(ctx->vertex_buffers, saved, count * sizeof(*saved));
   ctx->vertex_buffer_count = count;
   loong_state_generation_bump(ctx);
   goto cleanup;
invalid:
   loong_context_latch_error(ctx, -EINVAL, "user vertex range");
   goto fail;
oom:
   loong_context_latch_error(ctx, -ENOMEM, "user vertex upload");
fail:
   /* A later slot can fail after earlier uploads opened the manager's WRITE.
    * End it before releasing temporaries or returning a failed context. */
   loong_uploads_end(ctx);
   ctx->draw_failures++;
cleanup:
   free(indices);
   for (unsigned i = 0; i < count; ++i) pipe_resource_reference(&uploads[i], NULL);
}

static bool
loong_rect_vertices(struct loong_context *ctx, unsigned attr, bool instance,
                    unsigned count, void *data)
{
   const struct pipe_vertex_element *el = &ctx->vertex_elements->elements[attr];
   if (el->src_format != (attr ? PIPE_FORMAT_R16G16_USCALED : PIPE_FORMAT_R16G16_SSCALED) ||
       el->instance_divisor != instance || el->src_stride != (instance ? 8 : 4) ||
       el->vertex_buffer_index >= ctx->vertex_buffer_count)
      return false;

   const struct pipe_vertex_buffer *vb = &ctx->vertex_buffers[el->vertex_buffer_index];
   uint64_t offset = (uint64_t)vb->buffer_offset + el->src_offset;
   if (vb->is_user_buffer || !vb->buffer.resource ||
       offset + count * 4 > vb->buffer.resource->width0)
      return false;
   uint8_t *bytes = loong_vertex_buffer_snapshot(ctx, loong_resource(vb->buffer.resource),
                                                offset, 4, 4, 4, count, NULL, 0);
   if (!bytes)
      return false;
   memcpy(data, bytes, count * 4);
   free(bytes);
   return true;
}

static bool
loong_rect_draw(struct loong_context *ctx, const struct pipe_draw_info *info,
                const struct pipe_draw_start_count_bias *draw)
{
   if (ctx->meta_draw_depth || ctx->gs || ctx->so_target_count ||
       ctx->active_query_count || ctx->pending_begin_count || ctx->pending_end_count ||
       ctx->pending_partial_count || info->index_size || info->instance_count != 1 ||
       info->start_instance || draw->start || draw->count != 4 ||
       !ctx->framebuffer_supported || ctx->framebuffer.nr_cbufs != 1 ||
       ctx->framebuffer.samples > 1 || !ctx->viewport_valid ||
       !ctx->vertex_elements || !ctx->rasterizer || !ctx->blend ||
       !loong_screen(ctx->base.screen)->ws->get_info(loong_screen(ctx->base.screen)->ws)->has_bpipe_queue)
      return false;

   enum loong_rect_shader kind = loong_rect_shader_pair(ctx->vs, ctx->fs);
   if (kind == LOONG_RECT_NONE)
      return false;
   const bool copy = kind == LOONG_RECT_COPY;
   const struct pipe_surface *rt = &ctx->framebuffer.cbufs[0];
   const struct pipe_rasterizer_state *rs = ctx->rasterizer;
   const struct pipe_depth_stencil_alpha_state *ds = ctx->depth_stencil;
   if (!rt->texture || rt->format != rt->texture->format || rt->level ||
       rt->texture->target != PIPE_TEXTURE_2D || rt->nr_samples > 1 ||
       rs->cull_face || rs->rasterizer_discard || rs->poly_smooth ||
       rs->poly_stipple_enable || rs->clip_plane_enable || !rs->half_pixel_center ||
       rs->fill_front != PIPE_POLYGON_MODE_FILL || rs->fill_back != PIPE_POLYGON_MODE_FILL ||
       ctx->blend->logicop_enable || ctx->blend->rt[0].blend_enable ||
       ctx->blend->rt[0].colormask != PIPE_MASK_RGBA ||
       ctx->blend->alpha_to_coverage || ctx->blend->alpha_to_one ||
       (ds && (ds->depth_enabled || ds->alpha_enabled ||
               ds->stencil[0].enabled || ds->stencil[1].enabled)) ||
       info->mode != (copy ? MESA_PRIM_TRIANGLE_FAN : MESA_PRIM_TRIANGLE_STRIP) ||
       ctx->vertex_elements->count != (copy ? 1 : 2) ||
       ctx->constant_data_size[MESA_SHADER_VERTEX] != (copy ? 48 : 16) ||
       ctx->constant_buffers[MESA_SHADER_VERTEX][0].buffer ||
       ctx->constant_buffers[MESA_SHADER_FRAGMENT][0].buffer)
      return false;

   float constants[12] = {0};
   memcpy(constants, ctx->constant_data[MESA_SHADER_VERTEX], copy ? 48 : 16);
   const float *matrix = constants + (copy ? 8 : 0);
   int16_t v[8];
   int size[2];
   if (!loong_rect_vertices(ctx, 0, !copy, copy ? 4 : 1, v))
      return false;
   if (copy) {
      if (v[0] != v[2] || v[3] != v[5] || v[4] != v[6] || v[1] != v[7])
         return false;
      size[0] = v[4] - v[0];
      size[1] = v[5] - v[1];
   } else {
      uint16_t extent[2];
      if (!loong_rect_vertices(ctx, 1, true, 1, extent))
         return false;
      size[0] = extent[0];
      size[1] = extent[1];
   }
   int origin[2], start[2], end[2];
   for (unsigned i = 0; i < 2; i++) {
      int length = i ? ctx->framebuffer.height : ctx->framebuffer.width;
      float scale = ctx->viewport.scale[i];
      float bias = matrix[2*i+1] * scale + ctx->viewport.translate[i];
      if (size[i] <= 0 || length <= 0 || length > 16384 ||
          scale != length * 0.5f || ctx->viewport.translate[i] != scale ||
          matrix[2*i] != 2.0f / length || !(fabsf(bias) <= 32768) ||
          fabsf(bias - roundf(bias)) > 0.01f)
         return false;
      origin[i] = v[i] + (int)roundf(bias);
      start[i] = MAX2(origin[i], 0);
      end[i] = MIN2(origin[i] + size[i], length);
      if (rs->scissor) {
         int low = i ? ctx->scissor.miny : ctx->scissor.minx;
         int high = i ? ctx->scissor.maxy : ctx->scissor.maxx;
         start[i] = MAX2(start[i], low);
         end[i] = MIN2(end[i], high);
      }
      if (end[i] <= start[i])
         return true;
   }

   struct pipe_box box = {
      .x = start[0], .y = start[1], .width = end[0] - start[0],
      .height = end[1] - start[1], .depth = 1,
   };
   if (!copy) {
      if (ctx->constant_data_size[MESA_SHADER_FRAGMENT] != 16)
         return false;
      union pipe_color_union color;
      memcpy(&color, ctx->constant_data[MESA_SHADER_FRAGMENT], sizeof(color));
      for (unsigned i = 0; i < 4; i++) {
         float value = color.f[i] * 255.0f;
         if (!(value >= 0 && value <= 255) || fabsf(roundf(value) - value) > 0.001f)
            return false;
      }
      union util_color pixel;
      util_pack_color_union(rt->format, &pixel, &color);
      return loong_bpipe_fill_rect(ctx, rt->texture, 0, &box, &pixel);
   }

   /* Large two-pass copies are bandwidth bound on the 2D ring. */
   if ((uint64_t)box.width * box.height > 128 * 128)
      return false;

   const struct pipe_sampler_view *view = ctx->fs_sampler_views[0];
   const struct pipe_sampler_state *sampler = ctx->fs_samplers[0];
   if (!view || !sampler || !view->texture || view->target != PIPE_TEXTURE_2D ||
       view->texture->target != PIPE_TEXTURE_2D || view->format != rt->format ||
       view->texture->format != view->format || view->u.tex.first_level ||
       view->u.tex.last_level || view->swizzle_r != PIPE_SWIZZLE_X ||
       view->swizzle_g != PIPE_SWIZZLE_Y || view->swizzle_b != PIPE_SWIZZLE_Z ||
       (view->swizzle_a != PIPE_SWIZZLE_W && util_format_has_alpha(rt->format)) ||
       sampler->min_img_filter != PIPE_TEX_FILTER_NEAREST ||
       sampler->mag_img_filter != PIPE_TEX_FILTER_NEAREST ||
       sampler->compare_mode || sampler->unnormalized_coords || sampler->max_anisotropy > 1)
      return false;

   for (unsigned i = 0; i < 2; i++) {
      unsigned length = i ? view->texture->height0 : view->texture->width0;
      if (!length || constants[4+i] != 1.0f / length ||
          !(fabsf(constants[i]) <= 65536) || constants[i] != roundf(constants[i]))
         return false;
   }
   box.x += v[0] + (int)constants[0] - origin[0];
   box.y += v[1] + (int)constants[1] - origin[1];
   return loong_bpipe_copy_rect(ctx, rt->texture, 0, start[0], start[1], 0,
                                view->texture, 0, &box);
}

/* Restrict in-stream SYNC/CINV to distinct, single-sample color images. */
static bool
loong_can_chain_color_read(struct loong_context *ctx, struct pipe_resource *src)
{
   const struct pipe_framebuffer_state *fb = &ctx->framebuffer;
   if (!ctx->batch_dwords || ctx->batch_bpipe || ctx->batch_shader_write_count ||
       ctx->meta_draw_depth || ctx->so_target_count || fb->nr_cbufs != 1 ||
       !fb->cbufs[0].texture || fb->cbufs[0].texture->target != PIPE_TEXTURE_2D ||
       fb->cbufs[0].texture->nr_samples > 1 || fb->cbufs[0].texture->nr_storage_samples > 1 ||
       src->target != PIPE_TEXTURE_2D ||
       src->nr_samples > 1 || src->nr_storage_samples > 1 ||
       !(src->bind & PIPE_BIND_RENDER_TARGET) ||
       (src->bind & PIPE_BIND_DEPTH_STENCIL) || LOONG_DBG(LOONG_DBG_NO_TEXSIG_FLUSH))
      return false;

   struct loong_bo *bo = loong_resource(src)->bo;
   if (!bo || loong_resource(fb->cbufs[0].texture)->bo == bo ||
       (fb->zsbuf.texture && loong_resource(fb->zsbuf.texture)->bo == bo))
      return false;
   bool found = false;
   for (unsigned i = 0; i < ctx->batch_render_target_count; ++i) {
      struct pipe_resource *writer = ctx->batch_render_targets[i];
      if (loong_resource(writer)->bo == bo) {
         if (writer != src)
            return false;
         found = true;
      }
   }
   return found;
}

void
loong_draw_vbo(struct pipe_context *pctx,
               const struct pipe_draw_info *info, unsigned drawid_offset,
               const struct pipe_draw_indirect_info *indirect,
               const struct pipe_draw_start_count_bias *draws,
               unsigned num_draws)
{
   struct loong_context *ctx = loong_context(pctx);
   struct loong_screen *screen = loong_screen(pctx->screen);
   struct loong_winsys *ws = screen->ws;
   /* GL_PRIMITIVES_GENERATED counts what the API draw would generate,
    * independent of XFB record-capacity clipping below. */
   const uint64_t generated_vertices = draws ? draws[0].count : 0;
   const enum mesa_prim generated_mode =
      info ? info->mode : MESA_PRIM_POINTS;
   /* Conditional render: discard the whole submission when the predicate
    * is false (GL semantics: no vertices, no fragments, no side effects;
    * an active query's packets stay pending and ride the next draw). */
   if (!ctx->meta_draw_depth && !loong_render_condition_active(pctx))
      return;

   /* A begun occlusion bracket defers its start sample to here: the drain and
    * the sample have to be submitted before this draw's own packets, or the
    * sample would ride the end of this submission and count this draw's
    * fragments into the bracket's start. */
   if (info && draws && num_draws == 1 && !indirect && !drawid_offset &&
       loong_rect_draw(ctx, info, draws))
      return;
   if (ctx->batch_bpipe && !loong_batch_flush(ctx))
      return;
   loong_query_flush_pending_begin(ctx);
   /* LOONG_DUMP_FB's framebuffer sequence says which state was set; this says
    * which target each draw actually lands on.  A reference pattern drawn after
    * a blit left GL_DRAW_FRAMEBUFFER pointing elsewhere differs only there: the
    * framebuffer log alone cannot tell a stale draw target from a correct
    * one. */
   if (LOONG_DBG(LOONG_DBG_DUMP_FB))
      fprintf(stderr,
              "loong: draw mode=%u count=%u fb=%ux%u samples=%u cbufs=%u "
              "meta=%u\n",
              (unsigned)(info ? info->mode : 0),
              (unsigned)(draws ? draws[0].count : 0), ctx->framebuffer.width,
              ctx->framebuffer.height,
              ctx->framebuffer.nr_cbufs ? ctx->framebuffer.cbufs[0].nr_samples
                                        : ctx->framebuffer.samples,
              ctx->framebuffer.nr_cbufs, (unsigned)ctx->meta_draw_depth);
   /* A blitter (meta) draw since the last client draw installed its own
    * descriptor roots - the source and destination surfaces it bound - and the
    * hardware keeps them for the next state record of the same submission.  A
    * new indirect buffer with the border-table preamble is NOT enough to make
    * it re-read them, and neither is a full state block nor syncing the blits.
    * Ending the batch is what works: one draw per submission reads every level
    * back correctly.
    *
    * So a client draw that follows a meta draw starts its own submission.  The
    * cost is one submission per draw that follows a clear or a blit. */
   if (!ctx->meta_draw_depth && ctx->batch_texture_binding_dirty &&
       loong_batch_has_pending(ctx) &&
       !loong_batch_flush_site(ctx, LOONG_FLUSH_SITE_DRAW_SAMPLED_TEXTURE)) {
      loong_xfb_expansion_clear(ctx);
      ctx->draw_failures++;
      return;
   }
   {
      /* LOONG_DBG_DRAW=1: one line per draw, so a submission's composition can
       * be read off the log next to the submit lines. */
      static int trace = -1;

      if (trace < 0)
         trace = getenv("LOONG_DBG_DRAW") != NULL;
      if (trace)
         fprintf(stderr,
                 "loong: draw cbuf=%llx mode=%u count=%u meta=%d blitclear=%d "
                 "idx=%d batch=%u fb=%ux%u vp=%.0f,%.0f pct=%.0fx%.0f scissor=%d "
                 "sig=%d seg=%u\n",
                 (unsigned long long)(ctx->framebuffer.cbufs[0].texture
                    ? loong_resource(ctx->framebuffer.cbufs[0].texture)
                         ->gpu_address : 0ull),

                 info ? (unsigned)info->mode : 0u,
                 (info && draws) ? draws[0].count : 0u, ctx->meta_draw_depth,
                 ctx->blit_clear_active ? 1 : 0,
                 info ? (int)info->index_size : 0, ctx->batch_draw_count,
                 (unsigned)ctx->framebuffer.width,
                 (unsigned)ctx->framebuffer.height, ctx->viewport.scale[0],
                 ctx->viewport.translate[0], (double)ctx->viewport.scale[2],
                 (double)ctx->viewport.scale[3], ctx->scissor_valid ? 1 : 0,
                 ctx->batch_texture_binding_matches ? 1 : 0,
                 ctx->batch_segment_count);
      if (trace)
         fprintf(stderr,
                 "loong:   mask=%#x rs_scissor=%d scissor_valid=%d scissor=%u,%u"
                 "-%u,%u blend=%p dsa=%p\n",
                 ctx->sample_mask, ctx->rasterizer ? (int)ctx->rasterizer->scissor : -1,
                 ctx->scissor_valid ? 1 : 0, ctx->scissor.minx, ctx->scissor.miny,
                 ctx->scissor.maxx, ctx->scissor.maxy, (void *)ctx->blend,
                 (void *)ctx->depth_stencil);
   }
   if (LOONG_DBG(LOONG_DBG_DUMP_CLEAR) && info && draws)
      fprintf(stderr,
              "loong: draw mode=%u count=%u depth=%d zsfmt=%s\n",
              info->mode, draws[0].count,
              ctx->framebuffer.zsbuf.texture != NULL,
              ctx->framebuffer.zsbuf.texture
                 ? util_format_name(ctx->framebuffer.zsbuf.texture->format)
                 : "none");
   if (!loong_try_recover_context(ctx) || !info || !draws || indirect ||
       !num_draws || drawid_offset) {
      ctx->draw_failures++;
      return;
   }
   ctx->xfb_index_active = false;

   if (num_draws > 1) {
      /* The drawid (gl_DrawID) only matters when a shader reads it; the
       * GL 3.0 subset has no gl_DrawID consumer, so the increment flag
       * is safe to ignore here.  Each sub-draw re-enters with its own
       * start/count and drawid 0. */
      for (unsigned i = 0; i < num_draws; ++i)
         loong_draw_vbo(pctx, info, 0, NULL, &draws[i], 1);
      return;
   }
   if (loong_polygon_point_fill_split(pctx, info, draws))
      return;

   /* GL transform feedback records a quad as two triangles, while a LINE or
    * POINT polygon mode rasterizes the native four-edge outline.  The expansion
    * that makes the record count right adds the internal diagonal to the line
    * raster, which the non-feedback reference draw cannot reproduce.  Run the
    * native draw first with feedback disabled (raster, no queries), then the
    * expanded draw with the rasterizer discarded so the records still land in
    * list form but no pixel is written. */
   if (ctx->so_target_count && !ctx->xfb_native_raster_pass &&
       !ctx->xfb_record_pass &&
       (info->mode == MESA_PRIM_QUADS ||
        info->mode == MESA_PRIM_QUAD_STRIP ||
        info->mode == MESA_PRIM_POLYGON) &&
       !(ctx->rasterizer->fill_front == PIPE_POLYGON_MODE_FILL &&
         ctx->rasterizer->fill_back == PIPE_POLYGON_MODE_FILL)) {
      const unsigned saved_so_count = ctx->so_target_count;
      ctx->so_target_count = 0;
      ctx->xfb_native_raster_pass = true;
      loong_draw_vbo(pctx, info, 0, NULL, draws, 1);
      ctx->xfb_native_raster_pass = false;
      ctx->so_target_count = saved_so_count;
      ctx->xfb_record_pass = true;
      loong_draw_vbo(pctx, info, 0, NULL, draws, 1);
      ctx->xfb_record_pass = false;
      return;
   }

   /* has_user_indices is only meaningful for an indexed draw (p_state.h:
    * "index_size: if 0, the draw is not indexed").  u_vbuf's index
    * unrolling rewrites an indexed draw as non-indexed and clears
    * index_size while leaving the stale has_user_indices bit set, so an
    * unguarded test rejects exactly the translated draws. */
   if (info->has_user_indices && info->index_size) {
      if (!draws[0].count || !info->index.user ||
          (info->index_size != 2 && info->index_size != 4) ||
          draws[0].start > UINT_MAX / info->index_size ||
          draws[0].count > UINT_MAX / info->index_size ||
          draws[0].start >
             UINT_MAX / info->index_size - draws[0].count) {
         ctx->draw_failures++;
         return;
      }

      struct pipe_resource *index_buffer = NULL;
      unsigned index_offset = 0;
      if (!util_upload_index_buffer(pctx, info, &draws[0], &index_buffer,
                                    &index_offset, 4)) {
         ctx->draw_failures++;
         return;
      }

      struct pipe_draw_info uploaded_info = *info;
      struct pipe_draw_start_count_bias uploaded_draw = draws[0];
      uploaded_info.index.resource = index_buffer;
      uploaded_info.has_user_indices = false;
      if (index_offset % info->index_size ||
          uploaded_draw.start >
             UINT_MAX - index_offset / info->index_size) {
         pipe_resource_reference(&index_buffer, NULL);
         ctx->draw_failures++;
         return;
      }
      uploaded_draw.start += index_offset / info->index_size;
      loong_draw_vbo(pctx, &uploaded_info, 0, NULL, &uploaded_draw, 1);
      pipe_resource_reference(&index_buffer, NULL);
      return;
   }

   /* Draws without any attachment have no observable effect for the subset
    * exposed by this driver.  The state tracker can issue these while
    * preparing display lists before a drawable framebuffer is validated.
    */
   if (!ctx->framebuffer.nr_cbufs && !ctx->framebuffer.zsbuf.texture)
      return;

   for (unsigned i = 0; i < ctx->vertex_buffer_count; ++i) {
      if (ctx->vertex_buffers[i].is_user_buffer) {
         loong_draw_user_vertices(ctx, info, &draws[0]);
         return;
      }
   }

   if (info->primitive_restart && info->index_size &&
       info->index.resource &&
       !(ctx->gs && loong_program_streamout_active(ctx->gs))) {
      loong_emit_primitive_restart_segments(pctx, info, &draws[0]);
      return;
   }

   if (!loong_refresh_constant_buffers(ctx)) {
      ctx->draw_failures++;
      return;
   }

   /* Take the screen-wide border table lock for the whole draw, but only if
    * this context does not already own it: the line-stipple measurement pass
    * below re-enters loong_draw_vbo() once per segment, and the inner calls
    * must not relock a non-recursive mutex.  loong_state.c already follows the
    * same rule when it writes border entries (`lock_here =
    * !ctx->border_color_lock_held`), so nesting stays single-lock. */
   if (!ctx->border_color_lock_held &&
       loong_state_bound_sampler_uses_border(ctx)) {
      simple_mtx_lock(screen->border_color_lock);
      ctx->border_color_lock_held = true;
      /* Cost of the border protocol: this draw will write table entries and
       * hold the lock until its submission's fence signals. */
      ctx->stats.border_draws++;
   }

   char error[160] = {0};
   /* Indexed transform feedback: the per-lane v0 carries the index value,
    * which misplaces the records; expand the vertex elements into invocation
    * order and draw non-indexed. */
   struct pipe_draw_info draw_info = *info;
   struct pipe_draw_start_count_bias draw_scb = draws[0];
   /* A line stipple with a repeat factor is computed per fragment; a strip,
    * loop or multi-line draw also needs the phase accumulated across its
    * segments.  Measure the vertex window positions once, then draw every
    * segment separately with the already consumed phase folded into the
    * injected segment start (loong_stipple_measure_vertices).  A single
    * segment does not need the measurement: its phase starts at the first
    * vertex and the fragment shader computes the pattern by itself.
    * Multi-segment lines whose vertices cannot be replayed through the
    * measurement pass - an indexed draw (the pass draws the vertex elements
    * directly) or more than LOONG_STIPPLE_MEASURE_MAX_VERTICES vertices - keep
    * the per-primitive phase, which is correct for independent lines but
    * restarts the pattern at every segment of a strip or loop. */
   if (!ctx->stipple_measure_pass &&
       !ctx->stipple_measured &&
       ctx->rasterizer->line_stipple_enable &&
       ctx->rasterizer->line_stipple_factor > 0 && !info->index_size &&
       draw_scb.count > 2 &&
       draw_scb.count <= LOONG_STIPPLE_MEASURE_MAX_VERTICES &&
       (info->mode == MESA_PRIM_LINES || info->mode == MESA_PRIM_LINE_STRIP ||
        info->mode == MESA_PRIM_LINE_LOOP)) {
      float positions[LOONG_STIPPLE_MEASURE_MAX_VERTICES * 2];
      const unsigned n = draw_scb.count;
      const bool list = info->mode == MESA_PRIM_LINES;
      const unsigned segments = list ? n / 2 :
         (info->mode == MESA_PRIM_LINE_LOOP ? n : n - 1);
      unsigned s, k;

      loong_stipple_measure_vertices(ctx, info, draw_scb.start, n,
                                     positions);
      ctx->stipple_measured = true;
      for (s = 0; s < segments; ++s) {
         struct pipe_draw_info sinfo = *info;
         struct pipe_draw_start_count_bias seg;
         /* One segment per sub-draw: keeping the strip/loop mode would make
          * the two-vertex range emit the segment twice (a loop closes). */
         sinfo.mode = MESA_PRIM_LINES;
         const unsigned i0 = list ? 2 * s : s;
         const unsigned i1 = list ? 2 * s + 1 : (s + 1) % n;
         float phase = 0.0f;

         for (k = 0; k < s; ++k) {
            const unsigned a = list ? 2 * k : k;
            const unsigned b = list ? 2 * k + 1 : (k + 1) % n;
            phase += MAX2(fabsf(positions[b * 2] - positions[a * 2]),
                          fabsf(positions[b * 2 + 1] - positions[a * 2 + 1]));
         }
         /* Shift the exported start backwards along the segment by the phase
          * the pattern has already consumed; the fragment shader measures the
          * Chebyshev distance from it, which adds exactly that much. */
         ctx->stipple_major =
            fabsf(positions[i1 * 2] - positions[i0 * 2]) >=
                  fabsf(positions[i1 * 2 + 1] - positions[i0 * 2 + 1])
               ? 0 : 1;
         ctx->stipple_offset[0] = positions[i1 * 2] > positions[i0 * 2]
                                     ? -phase
                                     : (positions[i1 * 2] < positions[i0 * 2]
                                           ? phase : 0.0f);
         ctx->stipple_offset[1] = positions[i1 * 2 + 1] > positions[i0 * 2 + 1]
                                     ? -phase
                                     : (positions[i1 * 2 + 1] <
                                           positions[i0 * 2 + 1] ? phase
                                                                 : 0.0f);
         seg.start = 0;
         seg.count = 2;
         seg.index_bias = 0;
         if (info->mode == MESA_PRIM_LINE_LOOP && i1 == 0) {
            /* The closing segment wraps around the vertex list. */
            struct pipe_resource *ib =
               pipe_buffer_create(pctx->screen, 0, PIPE_USAGE_IMMUTABLE, 4);
            if (ib) {
               const uint16_t idx[2] = { (uint16_t) (n - 1), 0 };
               pipe_buffer_write(pctx, ib, 0, sizeof(idx), idx);
               sinfo.index_size = 2;
               sinfo.index.resource = ib;
               loong_draw_vbo(pctx, &sinfo, 0, NULL, &seg, 1);
               pipe_resource_reference(&ib, NULL);
            }
         } else {
            seg.start = draw_scb.start + MIN2(i0, i1);
            loong_draw_vbo(pctx, &sinfo, 0, NULL, &seg, 1);
         }
      }
      ctx->stipple_offset[0] = 0.0f;
      ctx->stipple_offset[1] = 0.0f;
      ctx->stipple_measured = false;
      /* The measurement pass re-entered this function once per segment; the
       * border table lock the outer call took must not stay held after this
       * return, or every later border-colour draw on the screen deadlocks. */
      if (ctx->border_color_lock_held) {
         simple_mtx_unlock(screen->border_color_lock);
         ctx->border_color_lock_held = false;
      }
      return;
   }
   /* GL transform feedback counts primitives in the list form, while this
    * driver rasterizes strips/fans/loops/quads natively (one VS
    * invocation per vertex).  Expand them with a synthetic index list so
    * the record count matches the converted primitives; the expansion
    * then reorders the vertex elements per the list. */
   struct pipe_resource *synthetic_indices = NULL;
   /* Quads, quad strips and polygons expand to a synthetic triangle list
    * only when GL semantics diverge from the hardware's native quad raster.
    * XFB needs the list-form record count (GL converts a quad to two
    * triangles), and the expanded raster must then also be used for the
    * matching non-XFB FILL/FILL draws of the same geometry, because the native
    * quad raster differs from the triangle pair even when smooth-shaded.  Draws
    * involving LINE or POINT polygon modes without XFB keep the native quad:
    * the hardware outlines the four boundary edges without the v1-v3 diagonal
    * that a LINE-rasterized triangle pair would add, and POINT mode hits the
    * same four corners.  A wireframe XFB capture forces a triangle-list raster
    * that its non-XFB reference render cannot reproduce. */
   const bool quad_fill_fill =
      ctx->rasterizer->fill_front == PIPE_POLYGON_MODE_FILL &&
      ctx->rasterizer->fill_back == PIPE_POLYGON_MODE_FILL;
   if (!info->index_size &&
       ((ctx->so_target_count &&
         (info->mode == MESA_PRIM_TRIANGLE_STRIP ||
          info->mode == MESA_PRIM_TRIANGLE_FAN ||
          info->mode == MESA_PRIM_LINE_STRIP ||
          info->mode == MESA_PRIM_LINE_LOOP)) ||
        ((info->mode == MESA_PRIM_QUADS ||
          info->mode == MESA_PRIM_QUAD_STRIP ||
          info->mode == MESA_PRIM_POLYGON) &&
         (ctx->so_target_count || quad_fill_fill)))) {
      if (LOONG_DBG(LOONG_DBG_DUMP_XFB))
         fprintf(stderr, "loong: quadpath mode=%u EXPAND count=%u so=%u fill=%d/%d\n",
                 info->mode, (unsigned)draw_scb.count,
                 (unsigned)ctx->so_target_count,
                 (int)ctx->rasterizer->fill_front,
                 (int)ctx->rasterizer->fill_back);
      const uint64_t vertex_count = draw_scb.count;
      const bool lines = info->mode == MESA_PRIM_LINE_STRIP ||
                         info->mode == MESA_PRIM_LINE_LOOP;
      uint64_t primitive_count = 0;
      if (info->mode == MESA_PRIM_QUADS)
         primitive_count = vertex_count / 4;
      else if (info->mode == MESA_PRIM_QUAD_STRIP)
         primitive_count = vertex_count >= 4 ? vertex_count / 2 - 1 : 0;
      else if (info->mode == MESA_PRIM_POLYGON ||
               info->mode == MESA_PRIM_TRIANGLE_FAN)
         primitive_count = vertex_count >= 3 ? vertex_count - 2 : 0;
      else if (info->mode == MESA_PRIM_TRIANGLE_STRIP)
         primitive_count = vertex_count >= 3 ? vertex_count - 2 : 0;
      else if (info->mode == MESA_PRIM_LINE_STRIP)
         primitive_count = vertex_count >= 2 ? vertex_count - 1 : 0;
      else if (info->mode == MESA_PRIM_LINE_LOOP)
         primitive_count = vertex_count >= 2 ? vertex_count : 0;
      const uint64_t vertices_per_primitive = lines ? 2 : 3;
      const bool quad_list =
         info->mode == MESA_PRIM_QUADS ||
         info->mode == MESA_PRIM_QUAD_STRIP;
      /* primitive_count holds the quad count for the quad modes (each
       * expands to two triangles = six indices) and the triangle/line
       * primitive count everywhere else. */
      const uint64_t indices_per_primitive =
         quad_list ? 6 : vertices_per_primitive;
      if (primitive_count &&
          primitive_count <= UINT32_MAX / indices_per_primitive) {
         const uint64_t index_count =
            primitive_count * indices_per_primitive;
         if (index_count <= UINT32_MAX) {
            uint32_t *indices = malloc(index_count * sizeof(*indices));
            if (indices) {
               uint64_t p = 0;
               /* A flat-shaded quad takes its colour from one vertex of the
                * quad - the last under GL_LAST_VERTEX_CONVENTION, the first
                * under GL_FIRST_VERTEX_CONVENTION - while the hardware picks
                * the provoking vertex of each rasterized *triangle*. The splits
                * below put the quad's provoking vertex at the head or the
                * tail of both triangles, as the bound convention requires;
                * both triangles keep the quad's winding. */
               const bool flat_active =
                  ctx->rasterizer->flatshade ||
                  (ctx->prepared_fs &&
                   ctx->prepared_fs->binary.info.uses_flat_input);
               const bool provoking_first = ctx->rasterizer->flatshade_first;
               if (info->mode == MESA_PRIM_QUADS) {
                  /* Without flat shading the split is free; keep the
                   * hardware's native v1-v3 diagonal, which the XFB re-render
                   * reproduces exactly. */
                  const bool quad_first = flat_active && provoking_first;
                  for (uint64_t q = 0; q < vertex_count / 4; ++q) {
                     if (quad_first) {
                        /* v0-v2 diagonal: both triangles start at v0. */
                        indices[p++] = (uint32_t)(4 * q);
                        indices[p++] = (uint32_t)(4 * q + 1);
                        indices[p++] = (uint32_t)(4 * q + 2);
                        indices[p++] = (uint32_t)(4 * q);
                        indices[p++] = (uint32_t)(4 * q + 2);
                        indices[p++] = (uint32_t)(4 * q + 3);
                     } else {
                        indices[p++] = (uint32_t)(4 * q);
                        indices[p++] = (uint32_t)(4 * q + 1);
                        indices[p++] = (uint32_t)(4 * q + 3);
                        indices[p++] = (uint32_t)(4 * q + 1);
                        indices[p++] = (uint32_t)(4 * q + 2);
                        indices[p++] = (uint32_t)(4 * q + 3);
                     }
                  }
               } else if (info->mode == MESA_PRIM_QUAD_STRIP) {
                  /* GL quad_strip quad q covers buffer vertices
                   * (p0,p1,p2,p3) = (2q,2q+1,2q+2,2q+3) as the ordered
                   * quad (p0,p1,p3,p2); GL triangulates it along the
                   * p0-p3 diagonal: (p0,p1,p3),(p0,p3,p2).  Both
                   * triangles are CCW - the (p1,p2,p3) split along the
                   * p1-p2 diagonal makes the second triangle CW, which face
                   * culling drops and leaves half the quad unrasterized. */
                  /* The quad strip's provoking vertex is buffer vertex
                   * p3 = 2q+3 under the last-vertex convention and p0 = 2q
                   * under the first.  The first triangle (p0,p1,p3) already
                   * carries both; the second is rotated to (p2,p0,p3) so it
                   * ends at p3 as well (a cyclic rotation keeps the winding
                   * the comment above depends on). */
                  const bool strip_last = flat_active && !provoking_first;
                  for (uint64_t q = 0; q < vertex_count / 2 - 1; ++q) {
                     indices[p++] = (uint32_t)(2 * q);
                     indices[p++] = (uint32_t)(2 * q + 1);
                     indices[p++] = (uint32_t)(2 * q + 3);
                     if (strip_last) {
                        indices[p++] = (uint32_t)(2 * q + 2);
                        indices[p++] = (uint32_t)(2 * q);
                        indices[p++] = (uint32_t)(2 * q + 3);
                     } else {
                        indices[p++] = (uint32_t)(2 * q);
                        indices[p++] = (uint32_t)(2 * q + 3);
                        indices[p++] = (uint32_t)(2 * q + 2);
                     }
                  }
               } else if (info->mode == MESA_PRIM_POLYGON ||
                          info->mode == MESA_PRIM_TRIANGLE_FAN) {
                  /* A GL flat-shaded polygon takes the colour of its
                   * first vertex, while the fan triangles the hardware
                   * rasterizes pick the provoking (last) vertex per
                   * triangle - vertices k and k+1, black when only v0 is
                   * coloured.  Rotate each fan triangle to (k,k+1,0) under flat
                   * shading so the provoking vertex is v0 for every triangle;
                   * the rotation preserves winding and coverage. */
                  const bool flat_poly =
                     ctx->rasterizer->flatshade ||
                     (ctx->prepared_fs &&
                      ctx->prepared_fs->binary.info.uses_flat_input);
                  for (uint64_t k = 1; k + 1 < vertex_count; ++k) {
                     if (provoking_first &&
                         info->mode == MESA_PRIM_TRIANGLE_FAN) {
                        /* GL_FIRST_VERTEX_CONVENTION provokes the fan
                         * triangle's ring vertex v_k, while the natural
                         * order (v0,v_k,v_{k+1}) leads with v0.  A cyclic
                         * rotation leads with v_k and keeps the winding. */
                        indices[p++] = (uint32_t)k;
                        indices[p++] = (uint32_t)(k + 1);
                        indices[p++] = 0;
                     } else if (flat_poly && !provoking_first &&
                                info->mode == MESA_PRIM_POLYGON) {
                        indices[p++] = (uint32_t)k;
                        indices[p++] = (uint32_t)(k + 1);
                        indices[p++] = 0;
                     } else {
                        indices[p++] = 0;
                        indices[p++] = (uint32_t)k;
                        indices[p++] = (uint32_t)(k + 1);
                     }
                  }
               } else if (info->mode == MESA_PRIM_TRIANGLE_STRIP) {
                  for (uint64_t k = 0; k + 2 < vertex_count; ++k) {
                     if (k & 1) {
                        if (provoking_first) {
                           /* GL_FIRST_VERTEX_CONVENTION provokes the older
                            * strip vertex v_k, but the winding-corrected
                            * order (v_{k+1},v_k,v_{k+2}) leads with
                            * v_{k+1}.  A cyclic rotation leads with v_k and
                            * keeps the winding. */
                           indices[p++] = (uint32_t)k;
                           indices[p++] = (uint32_t)(k + 2);
                           indices[p++] = (uint32_t)(k + 1);
                        } else {
                           indices[p++] = (uint32_t)(k + 1);
                           indices[p++] = (uint32_t)k;
                           indices[p++] = (uint32_t)(k + 2);
                        }
                     } else {
                        indices[p++] = (uint32_t)k;
                        indices[p++] = (uint32_t)(k + 1);
                        indices[p++] = (uint32_t)(k + 2);
                     }
                  }
               } else if (info->mode == MESA_PRIM_LINE_STRIP) {
                  for (uint64_t k = 0; k + 1 < vertex_count; ++k) {
                     indices[p++] = (uint32_t)k;
                     indices[p++] = (uint32_t)(k + 1);
                  }
               } else {
                  for (uint64_t k = 0; k + 1 < vertex_count; ++k) {
                     indices[p++] = (uint32_t)k;
                     indices[p++] = (uint32_t)(k + 1);
                  }
                  indices[p++] = (uint32_t)(vertex_count - 1);
                  indices[p++] = 0;
               }
               unsigned out_offset = 0;
               u_upload_data_ref(ctx->base.stream_uploader, 0,
                                 (unsigned)(index_count * 4), 4, indices,
                                 &out_offset, &synthetic_indices);
               free(indices);
               if (synthetic_indices) {
                  draw_info.mode =
                     lines ? MESA_PRIM_LINES : MESA_PRIM_TRIANGLES;
                  draw_info.index_size = 4;
                  draw_info.index.resource = synthetic_indices;
                  /* The synthetic list is a real buffer, so the draw is no
                   * longer a user-index draw. u_vbuf's index unrolling leaves a
                   * stale has_user_indices bit on the non-indexed draw it
                   * produces; without this the new indexed draw is rejected by
                   * loong_draw_info_supported. */
                  draw_info.has_user_indices = false;
                  /* The upload suballocation offset rides the index
                   * start: the expansion maps the index buffer at
                   * index_res->offset + start * index_size.  Dropping it
                   * reads the uploader BO's stale head and feeds the raster
                   * garbage positions. */
                  draw_scb.start = out_offset / 4;
                  draw_scb.count = index_count;
                  /* The list is relative to the original first vertex. */
                  draw_scb.index_bias = (uint32_t)draws[0].start;
               }
            }
         }
      }
   } else if ((info->mode == MESA_PRIM_QUADS ||
               info->mode == MESA_PRIM_QUAD_STRIP ||
               info->mode == MESA_PRIM_POLYGON) &&
              LOONG_DBG(LOONG_DBG_DUMP_XFB)) {
      fprintf(stderr, "loong: quadpath mode=%u NATIVE count=%u so=%u fill=%d/%d\n",
              info->mode, (unsigned)draw_scb.count,
              (unsigned)ctx->so_target_count,
              (int)ctx->rasterizer->fill_front,
              (int)ctx->rasterizer->fill_back);
   }
   if (ctx->so_target_count && draw_info.index_size &&
       !(draw_info.primitive_restart && ctx->gs &&
         loong_program_streamout_active(ctx->gs))) {
      if (!loong_xfb_expand_indices(ctx, &draw_info, &draw_scb, &draw_info,
                                    &draw_scb, error, sizeof(error))) {
         loong_loge("xfb index expansion failed: %s", error);
         pipe_resource_reference(&synthetic_indices, NULL);
         if (ctx->border_color_lock_held) {
            simple_mtx_unlock(screen->border_color_lock);
            ctx->border_color_lock_held = false;
         }
         ctx->draw_failures++;
         return;
      }
   }
   if (!draw_scb.count) {
      pipe_resource_reference(&synthetic_indices, NULL);
      loong_xfb_expansion_clear(ctx);
      if (ctx->border_color_lock_held) {
         simple_mtx_unlock(screen->border_color_lock);
         ctx->border_color_lock_held = false;
      }
      return;
   }
   /* The synthetic triangulation list was consumed CPU-side by the
    * expansion. */
   pipe_resource_reference(&synthetic_indices, NULL);
   /* Clip the transform-feedback *records* to the whole-primitive record
    * capacity: GL drops a partial trailing primitive on buffer overflow.
    * Rasterization is unaffected by the feedback bound - a pixel covered only
    * by the primitive whose records no longer fit still renders - so only the
    * GS arm clips the draw itself, because its emit records are derived from
    * the launched input primitives.  The vertex arm keeps the full raster and
    * lets the compiled store guard drop the out-of-range records. */
   const bool gs_xfb = loong_gs_streamout_active(ctx);
   /* gs_xfb is "streamout is active" and is also true for a VS-only
    * feedback draw (ctx->gs then holds the vertex shader); the geometry
    * stage's record shape only applies when a geometry shader owns the
    * feedback.  ctx->prepared_gs can still be NULL on the draw that first
    * prepares the geometry program, so key on the record shape itself. */
   const bool gs_owns_xfb = loong_gs_owns_xfb(ctx);
   const bool native_restart = info->primitive_restart && gs_xfb;
   unsigned xfb_record_capacity = draw_scb.count;
   /* GS arm: output records that fit, already clamped to whole output
    * primitives (UINT64_MAX = unbounded). */
   uint64_t gs_record_capacity = UINT64_MAX;
   unsigned native_primitives = 0;
   if (native_restart &&
       !loong_count_restart_primitives(ctx, info, &draw_scb,
                                       &native_primitives)) {
      loong_loge("native restart primitive count failed");
      ctx->draw_failures++;
      /* Same contract as the other failure exits below: never return while
       * this context still owns the screen-wide border table lock. */
      if (ctx->border_color_lock_held) {
         simple_mtx_unlock(screen->border_color_lock);
         ctx->border_color_lock_held = false;
      }
      return;
   }
   if (ctx->so_target_count && !native_restart) {
      if (LOONG_DBG(LOONG_DBG_DUMP_XFB))
         fprintf(stderr, "loong: xfb clip before mode=%u start=%u count=%u bias=%d stride=%u size0=%llu gs_xfb=%u\n",
                 draw_info.mode, draw_scb.start, draw_scb.count, draw_scb.index_bias,
                 loong_xfb_stride(ctx),
                 ctx->so_targets[0] ? (unsigned long long)ctx->so_targets[0]->buffer_size : 0,
                 gs_xfb);
      if (loong_xfb_stride(ctx)) {
         const unsigned gs_records_per_primitive =
            gs_xfb ? loong_gs_streamout_records(ctx) : 0;
         const unsigned gs_out_vpp =
            gs_owns_xfb ? loong_gs_output_vpp(ctx) : 0;
         unsigned vertices_per_primitive = 1;
         if (draw_info.mode == MESA_PRIM_TRIANGLES)
            vertices_per_primitive = 3;
         else if (draw_info.mode == MESA_PRIM_LINES)
            vertices_per_primitive = 2;
         for (unsigned b = 0; b < ctx->so_target_count; ++b) {
            const struct pipe_stream_output_target *target =
               ctx->so_targets[b];
            if (!target)
               continue;
            /* SEPARATE_ATTRIBS gives every buffer its own record stride;
             * the packed single-buffer mode keeps buffer 0 as the
             * authoritative stride. */
            const uint64_t stride = loong_xfb_stride_for_buffer(ctx, b);
            if (!stride)
               continue;
            const uint64_t remaining = target->buffer_size;
            uint64_t capacity_vertices;
            if (gs_xfb) {
               if (!gs_records_per_primitive)
                  continue;
               /* Records that fit this target's remaining range, clamped to
                * whole geometry output primitives: an output-primitive
                * boundary can fall inside one invocation, so a partial
                * invocation is allowed and the store guard (masked by the
                * same budget) keeps only the fitting records.  The clamp must
                * NOT depend on gs_owns_xfb: when the ownership check misses a
                * geometry shader that really does own the feedback, this loop
                * falls through to the vertex arm, which only clips the drawn
                * vertex count - and a GS invocation cannot be split, so the
                * surplus records land past the target range and wedge the gfx
                * ring. */
               const uint64_t records_fit = remaining / stride;
               const uint64_t whole = gs_out_vpp
                  ? records_fit / gs_out_vpp * gs_out_vpp : records_fit;
               if (whole < gs_record_capacity)
                  gs_record_capacity = whole;
               if (!gs_owns_xfb) {
                  /* Still clip the launch: GL drops a partial trailing
                   * primitive from the feedback stream, which for a
                   * non-owning geometry stage means launching fewer input
                   * primitives. */
                  const uint64_t capacity_prims =
                     remaining / stride / gs_records_per_primitive;
                  capacity_vertices =
                     loong_vertices_for_prim_count(draw_info.mode,
                                                   capacity_prims);
                  if (capacity_vertices < xfb_record_capacity)
                     xfb_record_capacity = (unsigned)capacity_vertices;
               }
               continue;
            } else {
               capacity_vertices =
                  remaining / stride / vertices_per_primitive *
                  vertices_per_primitive;
            }
            if (capacity_vertices < xfb_record_capacity)
               xfb_record_capacity = (unsigned)capacity_vertices;
         }
      }
      if (gs_xfb && !gs_owns_xfb && xfb_record_capacity < draw_scb.count)
         draw_scb.count = xfb_record_capacity;
      /* Only drop the launch when not even one whole output primitive's
       * records fit; otherwise the store guard clamps the records. */
      /* A draw whose whole output primitives do not fit the remaining
       * buffer still has to run: GL counts the primitives the geometry
       * shader emits (PRIMITIVES_GENERATED) regardless of the feedback
       * capacity, and only the record stores are capacity-clipped (the
       * compiled store guard redirects the out-of-range lanes to a safe
       * address).  Dropping the launch reported zero generated.
       * LOONG_GS_DROP_EMPTY_LAUNCH=1 drops the launch instead. */
      if (gs_owns_xfb && gs_record_capacity == 0 &&
          debug_get_bool_option("LOONG_GS_DROP_EMPTY_LAUNCH", false))
         draw_scb.count = 0;
   }
   /* The compiled xfb store guard reads this from the argument BO
    * (const root + 0x160): the padded wave's out-of-range lanes then
    * redirect to a safe address instead of faulting the GPU. */
   if (native_restart) {
      ctx->xfb_record_count =
         native_primitives * loong_gs_streamout_records(ctx);
      ctx->xfb_record_base = 0;
      /* LINE_LOOP + native restart intermittently delivers
       * primitive id == record_count for its first primitive; the shader
       * maps that value back to zero (the normal ids are 1..N-1, so the
       * fixup is unambiguous). */
      ctx->primitive_id_fixup =
         info->mode == MESA_PRIM_LINE_LOOP ? native_primitives : 0;
   } else if (gs_xfb) {
      ctx->primitive_id_fixup = 0;
      const unsigned input_prims =
         u_prims_for_vertices(draw_info.mode, draw_scb.count);
      const uint64_t wanted =
         (uint64_t)input_prims * loong_gs_streamout_records(ctx);
      /* The store guard is per record, so clamp the budget to the whole
       * output primitives that fit this draw's remaining buffer. */
      /* The record budget is a store bound, so it is always the smaller of what
       * this draw wants and what the targets hold - independent of gs_owns_xfb.
       * Leaving it unclamped for the non-owning arm lets the overflow case
       * above store past its 4-byte target. */
      ctx->xfb_record_count = (unsigned)MIN2(wanted, gs_record_capacity);
      /* GS records are primitive_id * static emits + emit index; the
       * primitive-id lane starts at zero for every draw. */
      ctx->xfb_record_base = 0;
   } else {
      /* Complete primitives only (see loong_xfb_complete_vertices).  Two
       * numbers, because one field was doing two jobs: the SS kernel gates the
       * vertex fetch with the record count in its control dwords, while the
       * compiled store guard bounds the stores with the value at
       * const_root + 0x160.  Sharing one value breaks the range case: a capped
       * count makes the surplus vertices fetch clamped data and drop a
       * triangle, whereas an uncapped one lets the stores run past the range.
       * So the fetch gate keeps the draw's own record count and the store
       * budget keeps the capacity clamp. */
      ctx->xfb_record_count =
         MIN2(xfb_record_capacity,
              loong_xfb_complete_vertices(draw_info.mode, draw_scb.count));
      ctx->xfb_record_base = draw_scb.start;
      ctx->primitive_id_fixup = 0;
   }
   /* While the fetch gate and the store bound are still the same number, assign
    * it in one place: the native-restart and GS arms above set the record count
    * themselves, and leaving the budget to the arms that remember it hands
    * those draws the previous draw's budget. */
   /* No bound target means the whole feedback stream is discarded (GL keeps
    * counting generated primitives).  The per-buffer VS/GS-direct descriptors
    * are packed as zeros in that case, so they name address 0 - and an
    * unbounded budget makes the compiled store guard store there, which wedges
    * the gfx ring until reset.  The record *count* keeps its value: the vertex
    * arm uses it as the vertex-fetch gate, which must not change here. */
   ctx->xfb_store_budget =
      ctx->so_target_count ? ctx->xfb_record_count : 0;
   /* LOONG_DUMP_XFB also works in a release build: the range/offset variants
    * differ only in the target's buffer_size, and the numbers are what tells
    * the two apart. */
   if (LOONG_DBG(LOONG_DBG_DUMP_XFB) || getenv("LOONG_DUMP_XFB"))
      fprintf(stderr,
              "loong: xfb clip start=%u count=%u record_count=%u budget=%u base=%u "
              "target_off=%u target_size=%u stride=%u targets=%u\n",
              draw_scb.start, draw_scb.count, ctx->xfb_record_count,
              ctx->xfb_store_budget,
              ctx->xfb_record_base,
              ctx->so_targets[0] ? ctx->so_targets[0]->buffer_offset : 0,
              ctx->so_targets[0] ? ctx->so_targets[0]->buffer_size : 0,
              loong_xfb_stride(ctx), ctx->so_target_count);

   int64_t vbo_phase = loong_phase_begin();
   if (!loong_expand_tight_vertex_buffers(ctx, &draw_info, &draw_scb)) {
      loong_xfb_expansion_clear(ctx);
      if (ctx->border_color_lock_held) {
         simple_mtx_unlock(screen->border_color_lock);
         ctx->border_color_lock_held = false;
      }
      ctx->draw_failures++;
      return;
   }
   loong_phase_note(ctx, LOONG_DRAW_PHASE_XFB, vbo_phase, &vbo_phase);

   /* Reserve append-only argument storage before building the IB that names
    * it. A full arena switches to unused or retired storage without waiting.
    * Allocation failure must abandon the draw before writing its arguments.
    */
   if (!loong_batch_alloc_argument(ctx)) {
      fprintf(stderr, "loong: draw skipped: argument allocation failed\n");
      loong_xfb_expansion_clear(ctx);
      if (ctx->border_color_lock_held) {
         simple_mtx_unlock(screen->border_color_lock);
         ctx->border_color_lock_held = false;
      }
      ctx->draw_failures++;
      return;
   }

   /* Sized for the 528-dword envelope, the border preamble and the worst case
    * query packet footprint: every begin entry takes at most three dwords
    * (time-elapsed/timestamp), every end and every suspended-partial entry
    * four, and the three lists are independent. */
   uint32_t ib[LOONG_FULL_STATE_IB_DWORDS +
               LOONG_BORDER_TABLE_PREAMBLE_DWORDS + 48 +
               LOONG_QUERY_LIST_MAX * (3 + 4 + 4)];
   size_t ib_dwords = 0;
   /* Query packets ride this submission: begin = bare dword at the absolute IB
    * start; end = [0x3, selector|0x0c, va_lo, va_hi] at the absolute IB end,
    * after the [0x3, 0xf05] state terminator/end command so the sample sees the
    * drained pipeline.  Suspended queries additionally sample their
    * pre-suspension count into the second slot (va + 8) with the same packet
    * form.
    *
    * Only the sizes are counted here: their offsets are offsets into the
    * emitted record, so the packets are written in the synchronous branch
    * below, after loong_cmd_emit_state_record() has filled the buffer. */
   unsigned begin_dwords = 0;
   for (unsigned i = 0; i < ctx->pending_begin_count; i++)
      begin_dwords +=
         (ctx->pending_begin[i]->type == PIPE_QUERY_TIME_ELAPSED ||
          ctx->pending_begin[i]->type == PIPE_QUERY_TIMESTAMP) ? 3
         : (ctx->pending_begin[i]->type == PIPE_QUERY_PRIMITIVES_EMITTED ||
            ctx->pending_begin[i]->type == PIPE_QUERY_PRIMITIVES_GENERATED)
              ? 0
              /* The counter start is a *sample* written into the third slot
               * (va + 16) and it goes where the end packets go, after the
               * record's terminator, so its value is drained like the end's
               * and the bracket needs no reset (loong_query.h). */
         : ctx->pending_begin[i]->begin_sample_pending ? 0
                                                       : 1;
   /* PRIMITIVES_GENERATED is accumulated CPU-side (like EMITTED): the hardware
    * primitive counter is unreliable for the padded wave (3 points count 7), so
    * it emits no packets. */
   unsigned end_dwords = 0;
   for (unsigned i = 0; i < ctx->pending_begin_count; i++)
      if (ctx->pending_begin[i]->begin_sample_pending)
         end_dwords += 4;
   for (unsigned i = 0; i < ctx->pending_end_count; i++)
      if (ctx->pending_end[i]->type != PIPE_QUERY_PRIMITIVES_GENERATED)
         end_dwords += 4;
   end_dwords += ctx->pending_partial_count * 4;
   if (LOONG_DBG(LOONG_DBG_DUMP_IB)) {
      FILE *f = fopen(loong_dbg.dump_ib_path, "ab");
      if (f) {
         fwrite(ib, sizeof(uint32_t), ib_dwords, f);
         fclose(f);
      }
   }
   if (screen->no_submit) {
      loong_xfb_expansion_clear(ctx);
      if (ctx->border_color_lock_held) {
         simple_mtx_unlock(screen->border_color_lock);
         ctx->border_color_lock_held = false;
      }
      ctx->draw_failures++;
      return;
   }

   /* Draws that need synchronous completion (query packets, border-table
    * writes) flush any accumulated batch first and submit this draw standalone
    * with a wait, preserving their single-shot semantics.  Border draws are
    * single-state submissions so the 0xa1 preamble keeps its envelope alignment
    * and the border-color table write is fenced before the lock releases.
    * Ordinary draws append to the shared batch, including the per-draw
    * vertex-input expansions: the tight-stride padding and the XFB
    * index/attribute reorder both write their sources into uploads that
    * loong_draw_add_residency() registers in the submission's residency list,
    * and the batch holds the resource references until the fence.  An XFB draw
    * still ends up as the only block of its submission, because
    * loong_batch_append() refuses a second block while so_target_count is set -
    * but that is a batch-depth limit, not a reason to block the CPU on the
    * fence.
    *
    * Query packets make the IB longer than the 528-dword envelope, which the
    * compact batch cannot hold (loong_batch_append refuses a block whose length
    * differs).  A pending begin packet (0x0d) is emitted by this draw, so it
    * must take the synchronous path too -- otherwise the append is refused
    * twice, the draw is dropped and the bracket reports the untouched counter.
    * PRIMITIVES_EMITTED/GENERATED emit no packet and contribute no dwords, so
    * they keep the batched path. */
   const bool sync_debug_all = LOONG_DBG(LOONG_DBG_SYNC_ALL);
   /* Blitter clear meta-draws batch (LOONG_CLEAR_ASYNC=1).  They must not
    * share a submission with the occlusion-query packets that bracket them:
    * that combination raises VM_CONTEXT1_PROTECTION_FAULT and a ring timeout.
    * What keeps them apart is sync_query_packet below - the draw that carries a
    * query packet is standalone, so a clear record can no longer share a
    * submission with one.  LOONG_CLEAR_ASYNC=0 keeps the synchronous control
    * path. */
   const bool sync_blit_clear =
      ctx->blit_clear_active && !LOONG_DBG_VALUE(clear_async, 1);
   const bool sync_query_flush = ctx->query_flush;
   /* The entry point above uploads user indices and recurses with
    * has_user_indices cleared, so this guard is expected never to fire; it
    * is kept (and counted) so a future caller that skips the upload still
    * fails closed instead of drawing from an unmapped user pointer. */
   const bool sync_user_index = info->index_size && info->has_user_indices;
   /* Diagnostic: does dropping the fence wait the border lock forces corrupt a
    * draw that samples an entry while the CPU rewrites the table for the next
    * one?  The lock is still taken, so cross-screen exclusion is unchanged;
    * only the wait is skipped.  Debug-only, so a release build keeps the
    * wait. */
   const bool sync_border_lock =
      ctx->border_color_lock_held &&
      !LOONG_DBG_VALUE(border_no_sync, false);
   const bool sync_query_packet = begin_dwords != 0 || end_dwords != 0;
   /* LOONG_BLIT_SYNC=1: a blitter (meta) draw gets its own submission.
    *
    * The blitter draws with its own surfaces and re-establishes the state block
    * for each of them; two of those in one submission can read uninitialised
    * staging memory back and fault the GPU. */
   static int blit_sync = -1;

   if (blit_sync < 0)
      blit_sync = getenv("LOONG_BLIT_SYNC") != NULL;

   const bool sync_meta = blit_sync && ctx->meta_draw_depth > 0;
   const bool synchronous = sync_debug_all || sync_meta || sync_blit_clear ||
                            sync_query_flush || sync_user_index ||
                            sync_border_lock || sync_query_packet;

   /* Build the state this draw submits, then the record that carries it.
    * Only a batch that already holds a record may extend it with a sparse
    * delta: the first record of a submission has to establish all 512 state
    * dwords, which is also why the border-table preamble (once per command
    * context) always rides a full block. */
   struct loong_cmd_draw_state *const state = &ctx->draw_state;
   if (!loong_draw_build_state(pctx, &draw_info, &draw_scb, state,
                                        error, sizeof(error))) {
      loong_loge("draw preparation failed: %s", error);
      /* Shader/ABI failures would otherwise be visible only as a stderr line
       * and a dropped draw. Report them through the pipe debug callback as well
       * so an API-level debug messenger classifies the cause. */
      util_debug_message(&ctx->base.debug, ERROR,
                         "draw preparation failed: %s", error);
      loong_xfb_expansion_clear(ctx);
      if (ctx->border_color_lock_held) {
         simple_mtx_unlock(screen->border_color_lock);
         ctx->border_color_lock_held = false;
      }
      ctx->draw_failures++;
      return;
   }
   unsigned record_windows = 0;
   /* A record is a delta only while the command processor still holds this
    * block from a record this batch already carried.  Every batch flush and
    * discard calls loong_cmd_state_unsync(), so a delta can never be the first
    * record of an indirect buffer. */
   /* A delta is legal only while the command processor holds this block from
    * a record the current indirect buffer already carried: the batch cursor
    * being non-zero is not enough, because a barrier may have just opened a
    * buffer whose first record this is (loong_batch_segment_begin). */
   /*
    * Sparse deltas by default: the record stream is
    *
    *   0xf04 10 0x20000001 <512 dwords> 0x03      once per buffer, record 0
    *   0xf04 <window> <data> ... 0x03             every record after it
    *   0xf05                                      once per buffer, at its end
    *
    * A window record carries no 0x0a token and records are not separated by
    * 0xf05: a buffer has one full block and one end command.
    *
    * The two record forms differ in redundancy, not legality: a full block
    * re-asserts all 512 dwords on every draw, so any disagreement between this
    * driver's bookkeeping and the command processor's block is erased by the
    * next draw; a window record carries the assumption forward and an existing
    * disagreement persists.
    *
    * Correctness nets that make the delta path self-checking: loong_cmd.c
    * refuses a delta whose write log does not cover every dword that differs
    * from the block the hardware is believed to hold (full record instead), and
    * LOONG_VERIFY_STATE replays what each submission carries and compares it
    * with the block the draw was built from.
    *
    * LOONG_FORCE_FULL_STATE=1 forces whole blocks; LOONG_FULL_EVERY=N
    * re-asserts a whole block every Nth record of a batch.
    */
   static int force_full_state = -1;

   if (force_full_state < 0)
      force_full_state =
         debug_get_bool_option("LOONG_FORCE_FULL_STATE", false) ? 1 : 0;
   /*
    * DIAGNOSTIC: LOONG_FULL_EVERY=N emits a whole block for every Nth record of
    * a batch and a window record for the rest.  A full block re-asserts all 512
    * dwords while a window record costs ~25 dwords in total.  Re-establishing
    * the block every Nth record is the one instrument that can tell "the
    * command processor keeps what the records told it" from "something perturbs
    * the block".
    */
   static int full_every = -1;
   bool want_full = force_full_state != 0;

   if (full_every < 0)
      full_every = (int)debug_get_num_option("LOONG_FULL_EVERY", 0);
   if (full_every > 0)
      want_full = (ctx->batch_draw_count % (unsigned)full_every) == 0;
   bool delta_record = !want_full && !synchronous &&
                       ctx->batch_dwords != 0 &&
                       ctx->batch_dwords != ctx->batch_segment_start &&
                       state->synced;
   /*
    * EXPERIMENT: is the first record of an indirect buffer really not allowed
    * to be a delta?  LOONG_DELTA_FIRST=1 lets the record that opens a buffer be
    * a delta against the state the previous buffer left in the command
    * processor, which is what the write log already tracks.  If the hardware
    * keeps that state, every submission stops re-sending 512 mostly-unchanged
    * dwords.  If
    * it does not, the first draw of each buffer renders with stale state - the
    * failure is silent, and the emitter's own log cross-check (loong_cmd.c)
    * catches only the writes the log missed, not state the hardware dropped.
    */
   {
      static int delta_first = -1;

      if (delta_first < 0)
         delta_first =
            debug_get_bool_option("LOONG_DELTA_FIRST", false) ? 1 : 0;
      if (delta_first && state->synced &&
          ctx->batch_dwords == ctx->batch_segment_start)
         delta_record = true;
   }
   if (!delta_record)
      loong_cmd_state_unsync(state);
   const bool record_ok =
      loong_cmd_emit_state_record(state, ib, ARRAY_SIZE(ib), &ib_dwords,
                                  &record_windows);
   if (!record_ok) {
      loong_loge("draw preparation failed: state record does not fit");
      loong_xfb_expansion_clear(ctx);
      if (ctx->border_color_lock_held) {
         simple_mtx_unlock(screen->border_color_lock);
         ctx->border_color_lock_held = false;
      }
      ctx->draw_failures++;
      return;
   }
   const bool prepend_preamble = !ctx->border_table_preamble_emitted;
   bool record_has_preamble = false;
   if (prepend_preamble &&
       !loong_cmd_prepend_border_table_preamble(
          ib, ARRAY_SIZE(ib), &ib_dwords, screen->border_color_address)) {
      loong_loge("draw preparation failed: invalid border-table preamble");
      loong_xfb_expansion_clear(ctx);
      if (ctx->border_color_lock_held) {
         simple_mtx_unlock(screen->border_color_lock);
         ctx->border_color_lock_held = false;
      }
      ctx->draw_failures++;
      return;
   }
   record_has_preamble = prepend_preamble;

   if (synchronous) {
      ctx->stats.draws_sync++;
      /* Record which conditions forced this draw onto the wait path: one draw
       * can trip several, and each is counted once. */
      const bool sync_hit[LOONG_SYNC_REASON_COUNT] = {
         [LOONG_SYNC_DEBUG_ALL] = sync_debug_all,
         [LOONG_SYNC_BLIT_CLEAR] = sync_blit_clear,
         [LOONG_SYNC_QUERY_FLUSH] = sync_query_flush,
         [LOONG_SYNC_USER_INDEX] = sync_user_index,
         [LOONG_SYNC_BORDER_LOCK] = sync_border_lock,
         [LOONG_SYNC_QUERY_PACKET] = sync_query_packet,
      };
      for (unsigned reason = 0; reason < LOONG_SYNC_REASON_COUNT; ++reason)
         if (sync_hit[reason])
            ctx->stats.sync_reason[reason]++;
   } else {
      ctx->stats.draws_async++;
   }
   if (LOONG_DBG(LOONG_DBG_STAT_DRAW) &&
       ((ctx->stats.draws_async + ctx->stats.draws_sync) & 0x3ff) == 0) {
      /* Aggregated attribution, printed once per 1024 draws: IB copy volume,
       * residency scan cost, CPU-map waits, standalone submissions and
       * argument-region stalls, without a per-draw fprintf.  See struct
       * loong_stats. */
      fprintf(stderr,
              "loong: draw-stat draws=%llu/%llu ib_dw=%llu resid=%llu/%llu/%llu"
              " hits=%llu rej=%llu hi=%llu maps=%llu/%llu/%llu arena=%llu/%llu"
              " oneoff=%llu nullzero=%llu/%llu bacc=%llu/%llu/%llu"
              " vary=%llu/%llu arenas=%llu/%llu/%llu ifhigh=%llu\n",
              (unsigned long long)ctx->stats.draws_async,
              (unsigned long long)ctx->stats.draws_sync,
              (unsigned long long)ctx->stats.ib_append_dwords,
              (unsigned long long)ctx->stats.residency_candidates,
              (unsigned long long)ctx->stats.residency_compares,
              (unsigned long long)ctx->stats.residency_unique,
              (unsigned long long)ctx->stats.residency_hits,
              (unsigned long long)ctx->stats.residency_rejects,
              (unsigned long long)ctx->stats.batch_bo_highwater,
              (unsigned long long)ctx->stats.cpu_map_waits,
              (unsigned long long)ctx->stats.cpu_map_unrelated,
              (unsigned long long)ctx->stats.cpu_map_unsynchronized,
              (unsigned long long)ctx->stats.arena_reused,
              (unsigned long long)ctx->stats.arena_grown,
              (unsigned long long)ctx->stats.standalone_ib_allocs,
              (unsigned long long)ctx->stats.null_buffer_zero_count,
              (unsigned long long)ctx->stats.null_buffer_zero_bytes,
              (unsigned long long)ctx->stats.bo_access_records,
              (unsigned long long)ctx->stats.bo_access_cross_ctx,
              (unsigned long long)ctx->stats.bo_access_read_skips,
              (unsigned long long)ctx->variant_cache_hits,
              (unsigned long long)ctx->variant_cache_misses,
              (unsigned long long)ctx->stats.arena_created,
              (unsigned long long)ctx->stats.arena_retained,
              (unsigned long long)ctx->stats.arena_high_water,
              (unsigned long long)ctx->stats.in_flight_high);

      /* Per-draw stage split: the fixed cost of a draw by stage, as per-draw
       * nanoseconds.  The stages are measured intervals,
       * not a partition of the whole draw - argument-region allocation,
       * preamble/query packet emission and the trailing xfb bookkeeping are
       * outside them. */
      {
         const uint64_t draws = ctx->stats.draws_async + ctx->stats.draws_sync;
         if (draws) {
            fprintf(stderr,
                    "loong: draw-phases ns/draw validate=%llu variant=%llu"
                    " args=%llu state=%llu xfb=%llu residency=%llu"
                    " submit=%llu pack_values=%llu pack_address=%llu"
                    " setup=%llu abi=%llu\n",
                    (unsigned long long)(ctx->stats.draw_phase_ns
                                            [LOONG_DRAW_PHASE_VALIDATE] /
                                         draws),
                    (unsigned long long)(ctx->stats.draw_phase_ns
                                            [LOONG_DRAW_PHASE_VARIANT] /
                                         draws),
                    (unsigned long long)(ctx->stats.draw_phase_ns
                                            [LOONG_DRAW_PHASE_ARGUMENTS] /
                                         draws),
                    (unsigned long long)(ctx->stats.draw_phase_ns
                                            [LOONG_DRAW_PHASE_STATE] /
                                         draws),
                    (unsigned long long)(ctx->stats.draw_phase_ns
                                            [LOONG_DRAW_PHASE_XFB] /
                                         draws),
                    (unsigned long long)(ctx->stats.draw_phase_ns
                                            [LOONG_DRAW_PHASE_RESIDENCY] /
                                         draws),
                    (unsigned long long)(ctx->stats.draw_phase_ns
                                            [LOONG_DRAW_PHASE_SUBMIT] /
                                         draws),
                    (unsigned long long)(ctx->stats.draw_phase_ns
                                            [LOONG_DRAW_PHASE_PACK_VALUES] /
                                         draws),
                    (unsigned long long)(ctx->stats.draw_phase_ns
                                            [LOONG_DRAW_PHASE_PACK_ADDRESS] /
                                         draws),
                    (unsigned long long)(ctx->stats.draw_phase_ns
                                            [LOONG_DRAW_PHASE_SETUP] /
                                         draws),
                    (unsigned long long)(ctx->stats.draw_phase_ns
                                            [LOONG_DRAW_PHASE_ABI] /
                                         draws));
         }
      }
      /* Sync reason breakdown and the real fence wait.  Printed on the same
       * cadence so a workload reports both halves: how often each
       * condition fires, and how much of the frame the CPU actually spent
       * blocked.  sync_user_index is expected to stay zero - the entry point
       * uploads user indices and recurses before this predicate, see the
       * enum in loong_context.h. */
      fprintf(stderr,
              "loong: draw-sync dbg=%llu clear=%llu qflush=%llu uidx=%llu"
              " border=%llu qpkt=%llu waits=%llu wait_ns=%llu max_ns=%llu"
              " border_draws=%llu border_writes=%llu\n",
              (unsigned long long)ctx->stats.sync_reason[LOONG_SYNC_DEBUG_ALL],
              (unsigned long long)ctx->stats.sync_reason[LOONG_SYNC_BLIT_CLEAR],
              (unsigned long long)ctx->stats.sync_reason[LOONG_SYNC_QUERY_FLUSH],
              (unsigned long long)ctx->stats.sync_reason[LOONG_SYNC_USER_INDEX],
              (unsigned long long)ctx->stats.sync_reason[LOONG_SYNC_BORDER_LOCK],
              (unsigned long long)ctx->stats.sync_reason[LOONG_SYNC_QUERY_PACKET],
              (unsigned long long)ctx->stats.sync_wait_count,
              (unsigned long long)ctx->stats.sync_wait_ns,
              (unsigned long long)ctx->stats.sync_wait_max_ns,
              (unsigned long long)ctx->stats.border_draws,
              (unsigned long long)ctx->stats.border_entry_writes);
      /* Batch-cut attribution on the same cadence: which constraint ended each
       * batch, how many submissions carried blocks, and the deepest batch seen.
       * draws/submit = ib_append_dwords /
       * LOONG_FULL_STATE_IB_DWORDS / submissions. */
      fprintf(stderr,
              "loong: state-object hits=%llu misses=%llu sites=%u\n",
              (unsigned long long)ctx->state_object_hits,
              (unsigned long long)ctx->state_object_misses,
              ctx->state_objects[0].site_count);
      fprintf(stderr,
              "loong: batch-cut subs=%llu texsig=%llu xfb=%llu cap=%llu"
              " preamble=%llu varlen=%llu syncdraw=%llu depth=%llu"
              " max_draws=%llu\n",
              (unsigned long long)ctx->stats.submissions,
              (unsigned long long)ctx->stats.batch_cut[LOONG_CUT_TEXTURE_SIG],
              (unsigned long long)ctx->stats.batch_cut[LOONG_CUT_XFB_ACTIVE],
              (unsigned long long)ctx->stats.batch_cut[LOONG_CUT_CAPACITY],
              (unsigned long long)ctx->stats.batch_cut[LOONG_CUT_PREAMBLE],
              (unsigned long long)ctx->stats.batch_cut[LOONG_CUT_VARIABLE_IB],
              (unsigned long long)ctx->stats.batch_cut[LOONG_CUT_SYNC_DRAW],
              (unsigned long long)ctx->stats.batch_cut[LOONG_CUT_DEPTH],
              (unsigned long long)ctx->stats.batch_draws_max);
      fprintf(stderr,
              "loong: hazard flush=%llu segments=%llu\n",
              (unsigned long long)ctx->stats.batch_hazard_flush,
              (unsigned long long)ctx->stats.batch_segments);

      /* Which call site caused those submissions (loong_flush_site).  A
       * workload at one draw per submission names its reason here. */
      {
         static const char *const names[LOONG_FLUSH_SITE_COUNT] = {
            [LOONG_FLUSH_SITE_OTHER] = "other",
            [LOONG_FLUSH_SITE_DRAW_SAMPLED_TEXTURE] = "draw-tex",
            [LOONG_FLUSH_SITE_DRAW_SSBO] = "draw-ssbo",
            [LOONG_FLUSH_SITE_DRAW_UBO] = "draw-ubo",
            [LOONG_FLUSH_SITE_DRAW_VERTEX] = "draw-vtx",
            [LOONG_FLUSH_SITE_DRAW_INDEX] = "draw-idx",
            [LOONG_FLUSH_SITE_DRAW_XFB] = "draw-xfb",
            [LOONG_FLUSH_SITE_DRAW_CAPACITY] = "draw-cap",
            [LOONG_FLUSH_SITE_DRAW_SYNC] = "draw-sync",
            [LOONG_FLUSH_SITE_TRANSFER_MAP] = "xfer-map",
            [LOONG_FLUSH_SITE_TRANSFER_UNMAP] = "xfer-unmap",
            [LOONG_FLUSH_SITE_QUERY] = "query",
            [LOONG_FLUSH_SITE_RESOURCE] = "resource",
            [LOONG_FLUSH_SITE_STATE] = "state",
            [LOONG_FLUSH_SITE_PROGRAM] = "program",
         };
         fprintf(stderr, "loong: flush-site");
         for (unsigned i = 0; i < LOONG_FLUSH_SITE_COUNT; ++i) {
            if (!ctx->stats.flush_site[i])
               continue;
            fprintf(stderr, " %s=%llu", names[i] ? names[i] : "?",
                    (unsigned long long)ctx->stats.flush_site[i]);
         }
         fprintf(stderr, "\n");
      }

      /* Record form: what the batch actually paid for state.  full + delta are
       * its draws; the delta group says how
       * many windows those needed, so a diff that needed one window per dword
       * is visible as such. */
      fprintf(stderr,
              "loong: state-record full=%llu delta=%llu dwords=%llu"
              " windows=%llu max_windows=%llu\n",
              (unsigned long long)ctx->stats.full_records,
              (unsigned long long)ctx->stats.delta_records,
              (unsigned long long)ctx->stats.delta_dwords,
              (unsigned long long)ctx->stats.delta_windows,
              (unsigned long long)ctx->stats.delta_window_max);

      /* Variant-cache attribution on the same cadence.  Reported per bound
       * stage as lookups/hits/misses/compiles: a hit is a linear walk that
       * matched an existing variant, a miss that did not, and compiles is the
       * subset of misses that also paid an LCO compile plus upload.  The ns
       * groups accumulate the per-phase cost of those compiles (key
       * normalization + walk / NIR clone and lowering / LCO / upload) for the
       * vertex, fragment and geometry state, so a workload can tell whether its
       * draw CPU time is lookup churn or first-compile latency.  The trailing
       * disk group is the persistent LCO variant cache: hits per stage, then
       * misses, bytes read and the cache get/put time summed over the three
       * stages, kept apart from the compile phases.  These are phase sums, not
       * a frame time, and no FPS is derived from them. */
      {
         struct loong_shader_variant_stats vs, fs, gs;
         loong_shader_variant_stats_get(ctx->vs, &vs);
         loong_shader_variant_stats_get(ctx->fs, &fs);
         loong_shader_variant_stats_get(ctx->gs, &gs);
         fprintf(stderr,
                 "loong: variant-stat"
                 " vs=%llu/%llu/%llu/%llu fs=%llu/%llu/%llu/%llu"
                 " gs=%llu/%llu/%llu/%llu"
                 " bytes=%llu/%llu/%llu"
                 " walk=%llu/%llu/%llu max=%llu/%llu/%llu"
                 " lookup_ns=%llu/%llu/%llu lower_ns=%llu/%llu/%llu"
                 " lco_ns=%llu/%llu/%llu upload_ns=%llu/%llu/%llu"
                 " disk=%llu/%llu/%llu/%llu/%llu/%llu\n",
                 (unsigned long long)vs.lookups,
                 (unsigned long long)vs.hits,
                 (unsigned long long)vs.misses,
                 (unsigned long long)vs.compiles,
                 (unsigned long long)fs.lookups,
                 (unsigned long long)fs.hits,
                 (unsigned long long)fs.misses,
                 (unsigned long long)fs.compiles,
                 (unsigned long long)gs.lookups,
                 (unsigned long long)gs.hits,
                 (unsigned long long)gs.misses,
                 (unsigned long long)gs.compiles,
                 (unsigned long long)vs.code_bytes,
                 (unsigned long long)fs.code_bytes,
                 (unsigned long long)gs.code_bytes,
                 (unsigned long long)vs.walk_compares,
                 (unsigned long long)fs.walk_compares,
                 (unsigned long long)gs.walk_compares,
                 (unsigned long long)vs.walk_max,
                 (unsigned long long)fs.walk_max,
                 (unsigned long long)gs.walk_max,
                 (unsigned long long)vs.lookup_ns,
                 (unsigned long long)fs.lookup_ns,
                 (unsigned long long)gs.lookup_ns,
                 (unsigned long long)vs.lower_ns,
                 (unsigned long long)fs.lower_ns,
                 (unsigned long long)gs.lower_ns,
                 (unsigned long long)vs.lco_ns,
                 (unsigned long long)fs.lco_ns,
                 (unsigned long long)gs.lco_ns,
                 (unsigned long long)vs.upload_ns,
                 (unsigned long long)fs.upload_ns,
                 (unsigned long long)gs.upload_ns,
                 (unsigned long long)vs.disk_hits,
                 (unsigned long long)fs.disk_hits,
                 (unsigned long long)gs.disk_hits,
                 (unsigned long long)(vs.disk_misses + fs.disk_misses +
                                      gs.disk_misses),
                 (unsigned long long)(vs.disk_bytes_read +
                                      fs.disk_bytes_read +
                                      gs.disk_bytes_read),
                 (unsigned long long)(vs.disk_ns + fs.disk_ns + gs.disk_ns));
      }
      /* The CPU blit/clear/copy fallbacks ride the same cadence, so a
       * workload's fallback count, work volume and CPU time appear next to the
       * draw counters.  They also print on their own 1024-call boundary, which
       * covers a workload that only blits. */
      loong_fallback_dump(ctx);
   }

   /* Residency: every BO this draw references must be in the batch list
    * before the batch is submitted.  Shader uploads and the argument BO
    * were added when the batch began or on shader change; add the
    * per-draw resources (vertex buffers, textures, SSBOs, index buffer,
    * framebuffer attachments). */

   /* Force a new IB even when the sampled bindings match. A full segment
    * list falls back to the normal flush and residency rebuild. */
   bool chain_color_read = false;
   if (ctx->prepared_fs->binary.info.uses_texture) {
      for (unsigned slot = 0; slot < LOONG_MAX_TEXTURE_BINDINGS; ++slot) {
         const struct pipe_sampler_view *view;
         const struct pipe_sampler_state *sampler;
         if (!loong_program_get_texture_binding(ctx, MESA_SHADER_FRAGMENT,
                                                slot, &view, &sampler))
            continue;
         /* util_gen_mipmap reads only the preceding level. Each level
          * gets a separate IB below, preserving the producer's SYNC
          * and the consumer's CINV plus full descriptor reload. */
         if (!synchronous && view && view->texture &&
             loong_can_chain_color_read(ctx, view->texture)) {
            chain_color_read = true;
            continue;
         }
         if (view && view->texture && view->texture != ctx->mipmap_chain &&
             !loong_batch_flush_render_dependency(
                ctx, view->texture, LOONG_FLUSH_SITE_DRAW_SAMPLED_TEXTURE)) {
            loong_xfb_expansion_clear(ctx);
            if (ctx->border_color_lock_held) {
               simple_mtx_unlock(screen->border_color_lock);
               ctx->border_color_lock_held = false;
            }
            ctx->draw_failures++;
            return;
         }
      }
   }
   /* Vertex and geometry texture reads need the same attachment dependency
    * as fragment reads.
    */
   for (unsigned stage_i = 0; stage_i < 2; ++stage_i) {
      const enum mesa_shader_stage stage =
         stage_i == 0 ? MESA_SHADER_VERTEX : MESA_SHADER_GEOMETRY;
      const struct loong_shader_variant *prog =
         stage == MESA_SHADER_VERTEX ? ctx->prepared_vs : ctx->prepared_gs;
      if (!prog || !prog->binary.info.uses_texture)
         continue;
      for (unsigned slot = 0; slot < LOONG_MAX_TEXTURE_BINDINGS; ++slot) {
         const struct pipe_sampler_view *view;
         const struct pipe_sampler_state *sampler;
         if (!loong_program_get_texture_binding(ctx, stage, slot, &view,
                                                &sampler))
            continue;
         if (view && view->texture &&
             !loong_batch_flush_render_dependency(
                ctx, view->texture, LOONG_FLUSH_SITE_DRAW_SAMPLED_TEXTURE)) {
            loong_xfb_expansion_clear(ctx);
            if (ctx->border_color_lock_held) {
               simple_mtx_unlock(screen->border_color_lock);
               ctx->border_color_lock_held = false;
            }
            ctx->draw_failures++;
            return;
         }
      }
   }
   for (unsigned stage = 0; stage < MESA_SHADER_STAGES; ++stage) {
      if (stage != MESA_SHADER_VERTEX && stage != MESA_SHADER_GEOMETRY &&
          stage != MESA_SHADER_FRAGMENT)
         continue;
      for (unsigned slot = 0; slot < LOONG_MAX_SHADER_BUFFERS; ++slot) {
         if (ctx->ssbo_bindings[stage][slot].buffer &&
             !loong_batch_flush_render_dependency(
                ctx, ctx->ssbo_bindings[stage][slot].buffer,
                LOONG_FLUSH_SITE_DRAW_SSBO)) {
            loong_xfb_expansion_clear(ctx);
            if (ctx->border_color_lock_held) {
               simple_mtx_unlock(screen->border_color_lock);
               ctx->border_color_lock_held = false;
            }
            ctx->draw_failures++;
            return;
         }
      }
   }
   /* Streamout-then-fetch hazard: a draw accumulated in the batch may
    * write one of this draw's vertex or index buffers through its
    * transform-feedback targets - the transform-feedback ping-pong where each
    * draw consumes what the previous one captured.  Draws inside one
    * submission do not synchronise, so the batch has to be flushed
    * between the write and the fetch, exactly like the render-target
    * feedback case above. */
   {
      bool hazard = false;
      if (ctx->prepared_vs->binary.info.uses_vertex_inputs) {
         if (ctx->xfb_expand_count) {
            for (unsigned i = 0; i < ctx->xfb_expand_count && !hazard; ++i) {
               struct pipe_resource *res = ctx->xfb_expand_resources[i];
               hazard = res && !loong_batch_flush_render_dependency(
                                 ctx, res, LOONG_FLUSH_SITE_DRAW_XFB);
            }
         } else {
            for (unsigned i = 0; i < ctx->vertex_elements->count && !hazard;
                 ++i) {
               const unsigned buffer =
                  ctx->vertex_elements->elements[i].vertex_buffer_index;
               struct pipe_resource *res =
                  ctx->vertex_buffers[buffer].buffer.resource;
               hazard = res && !loong_batch_flush_render_dependency(
                                    ctx, res, LOONG_FLUSH_SITE_DRAW_VERTEX);
            }
         }
      }
      if (!hazard && draw_info.index_size && draw_info.index.resource)
         hazard = !loong_batch_flush_render_dependency(
            ctx, draw_info.index.resource, LOONG_FLUSH_SITE_DRAW_INDEX);
      /* A uniform block may be the capture target of the previous draw too:
       * the application re-binds the captured block as the VS uniform
       * buffer. */
      if (!hazard) {
         for (unsigned s = 0; s < MESA_SHADER_STAGES && !hazard; ++s) {
            for (unsigned b = 0; b < LOONG_MAX_UBO_BINDINGS && !hazard; ++b) {
               struct pipe_resource *res =
                  ctx->ubo_bindings[s][b].buffer;
               if (res)
                  hazard = !loong_batch_flush_render_dependency(
                              ctx, res, LOONG_FLUSH_SITE_DRAW_UBO);
            }
         }
      }
      if (hazard) {
         loong_xfb_expansion_clear(ctx);
         if (ctx->border_color_lock_held) {
            simple_mtx_unlock(screen->border_color_lock);
            ctx->border_color_lock_held = false;
         }
         ctx->draw_failures++;
         return;
      }
   }
   vbo_phase = loong_phase_begin();
   if (!loong_draw_add_residency(ctx, &draw_info)) {
      loong_xfb_expansion_clear(ctx);
      if (ctx->border_color_lock_held) {
         simple_mtx_unlock(screen->border_color_lock);
         ctx->border_color_lock_held = false;
      }
      ctx->draw_failures++;
      return;
   }
   loong_phase_note(ctx, LOONG_DRAW_PHASE_RESIDENCY, vbo_phase, &vbo_phase);
   vbo_phase = loong_phase_begin();

   if (synchronous) {
      /* First submit whatever accumulated (async), then this draw as its
       * own standalone submission and wait.  Query/xfb packets extend the
       * state block past the 528-dword envelope, so the IB cannot join a
       * compact batch: loong_batch_sync_submit handles the exact dwords
       * built above (preamble + state block + query packets). */
      /* This draw ends the accumulated batch: the flush below is caused by the
       * synchronous path itself, not by a batch constraint. */
      if (loong_batch_has_pending(ctx))
         ctx->stats.batch_cut[LOONG_CUT_SYNC_DRAW]++;
      if (!loong_batch_flush_site(ctx, LOONG_FLUSH_SITE_DRAW_SYNC)) {
         loong_xfb_expansion_clear(ctx);
         ctx->draw_failures++;
         return;
      }
      /* loong_batch_flush() handed the residency list to the submission it just
       * created and cleared the batch's copy; this draw's IB is appended to the
       * next batch (or becomes its own standalone submission), so its BOs have
       * to be registered again or the kernel will not sync that submission
       * against their page-table update fences. */
      if (!loong_draw_add_residency(ctx, &draw_info)) {
         loong_xfb_expansion_clear(ctx);
         if (ctx->border_color_lock_held) {
            simple_mtx_unlock(screen->border_color_lock);
            ctx->border_color_lock_held = false;
         }
         ctx->draw_failures++;
         return;
      }
      /* Time the standalone submission so the counters report the real fence
       * wait rather than the number of reasons a draw took that path.  Two vDSO
       * clock reads per synchronous draw; synchronous draws are the minority
       * the counters above track. */
      if (LOONG_DBG(LOONG_DBG_VERIFY_STATE) &&
          !loong_draw_verify_state(ctx, ib, ib_dwords, record_has_preamble,
                                   record_windows)) {
         loong_xfb_expansion_clear(ctx);
         ctx->draw_failures++;
         return;
      }
      /* A batch gets its end command from loong_batch_add_record(): the last
       * record of a segment has 0xf05 written past its terminator.  A
       * standalone submission has no batch to do that, so a window record -
       * which ends on its own 0x03 - would go out with no end command at all
       * and the command processor would never retire it, so its fence never
       * signals.  The 528-dword envelope's record already carries the end word;
       * only the window form needs it appended.  The border preamble is part of
       * the submitted stream but not of the record, so the record length alone
       * is also six dwords short. */
      /* Where a query end packet goes: immediately past the record's own end
       * command, so the sample is the last thing the command processor reads.
       * The 528-dword envelope carries that command at
       * LOONG_FULL_STATE_USED_DWORDS - 1 and pads after it, so "past the end
       * command" is inside the envelope, not at its end - appending after the
       * pad puts the sample past the 0xf05 the parser stops on, and the sample
       * never executes. */
      size_t query_tail_offset = 0;
      {
         const size_t preamble_dwords =
            record_has_preamble ? LOONG_BORDER_TABLE_PREAMBLE_DWORDS : 0;
         if (ib_dwords != LOONG_FULL_STATE_IB_DWORDS) {
            size_t at = preamble_dwords + ib_dwords;
            ib[at++] = UINT32_C(0xf05);
            query_tail_offset = at;
            for (unsigned pad = 0; pad < LOONG_BATCH_TAIL_DWORDS; ++pad)
               ib[at++] = 0;
            ib_dwords = at;
         } else {
            ib_dwords += preamble_dwords;
            query_tail_offset =
               preamble_dwords + LOONG_FULL_STATE_USED_DWORDS;
         }
      }
      /* Query packets ride this draw's own submission (see sync_query_packet
       * above): begin = bare dword at the absolute IB start, end packets past
       * the record's own end command so the sample sees the drained pipeline.
       * They are written HERE, once the record, its border preamble and its
       * 0xf05 tail exist, because every offset below is an offset into that
       * record.  Writing them where the sizes are counted - before
       * loong_cmd_emit_state_record() filled the buffer - puts the begin packet
       * under the record that then overwrites it, and makes
       * (ib_dwords - tail_offset) underflow for a pending end packet: the draw
       * dies in memmove and the GPU is left holding a submission nothing
       * retires (fault + reset). */
      if (begin_dwords) {
         memmove(ib + begin_dwords, ib, ib_dwords * sizeof(uint32_t));
         unsigned p = 0;
         for (unsigned i = 0; i < ctx->pending_begin_count; i++) {
            const struct loong_query *query = ctx->pending_begin[i];
            if (query->type == PIPE_QUERY_TIME_ELAPSED ||
                query->type == PIPE_QUERY_TIMESTAMP) {
               /* begin timestamp: [selector 1<<8 | 0x13, va_lo,
                * va_hi]. */
               ib[p++] = (LOONG_QUERY_SELECTOR_TIMESTAMP_BEGIN << 8) |
                         LOONG_QUERY_TIMESTAMP_OPCODE;
               ib[p++] = (uint32_t)query->va;
               ib[p++] = (uint32_t)(query->va >> 32);
            } else if (query->type == PIPE_QUERY_PRIMITIVES_EMITTED) {
               /* No begin packet: the Streamout End footer samples the
                * per-draw count. */
            } else if (query->type == PIPE_QUERY_PRIMITIVES_GENERATED) {
               /* No packet: the count is accumulated CPU-side. */
            } else if (!query->begin_sample_pending) {
               /* Re-opening after a blitter suspension still uses the reset
                * form: that bracket restarts the count and its result is
                * partial + post-resume (loong_query.h reset_semantics). */
               ib[p++] =
                  (loong_query_selector(query->type) << 8) | UINT32_C(0x0d);
            }
         }
         ib_dwords += begin_dwords;
      }
      if (end_dwords) {
         /* The begin packets were prepended, so the record - and with it the
          * end command - moved by begin_dwords. */
         const unsigned tail_offset = query_tail_offset + begin_dwords;
         memmove(ib + tail_offset + end_dwords, ib + tail_offset,
                 (ib_dwords - tail_offset) * sizeof(uint32_t));
         /* The Streamout End footer rides the state's own [0x3] header:
          * inserted between the header and the 0xf05 terminator (state
          * terminator, streamout command, then the final 0xf05).  The other
          * query ends go after the terminator. */
         unsigned p = 0;
         unsigned q = tail_offset - 1;
         /* Occlusion start samples first: same packet shape as the end, with
          * the value landing in the third slot (va + 16). */
         for (unsigned i = 0; i < ctx->pending_begin_count; ++i) {
            const struct loong_query *query = ctx->pending_begin[i];
            if (!query->begin_sample_pending)
               continue;
            uint32_t *end = ib + tail_offset + p;
            p += 4;
            end[0] = UINT32_C(0x3);
            end[1] =
               (loong_query_selector(query->type) << 8) | UINT32_C(0x0c);
            end[2] = (uint32_t)(query->va + 16);
            end[3] = (uint32_t)((query->va + 16) >> 32);
         }
         for (unsigned i = 0; i < ctx->pending_end_count; ++i) {
            const struct loong_query *query = ctx->pending_end[i];
            if (query->type == PIPE_QUERY_PRIMITIVES_EMITTED) {
               uint32_t *cmd = ib + q;
               cmd[0] = UINT32_C(0x0200000c);
               cmd[1] = (uint32_t)query->va;
               cmd[2] = (uint32_t)(query->va >> 32);
               cmd[3] = UINT32_C(0x16);
               q += 4;
               continue;
            }
            if (query->type == PIPE_QUERY_PRIMITIVES_GENERATED)
               continue;
            uint32_t *end = ib + tail_offset + p;
            p += 4;
            end[0] = UINT32_C(0x3);
            if (query->type == PIPE_QUERY_TIME_ELAPSED ||
                query->type == PIPE_QUERY_TIMESTAMP) {
               /* end timestamp at the second slot:
                * [0x3, selector 0x200<<8 | 0x13, va_lo, va_hi] at va + 8. */
               end[1] = (LOONG_QUERY_SELECTOR_TIMESTAMP_END << 8) |
                        LOONG_QUERY_TIMESTAMP_OPCODE;
               end[2] = (uint32_t)(query->va + 8);
               end[3] = (uint32_t)((query->va + 8) >> 32);
            } else {
               end[1] =
                  (loong_query_selector(query->type) << 8) | UINT32_C(0x0c);
               end[2] = (uint32_t)query->va;
               end[3] = (uint32_t)(query->va >> 32);
            }
         }
         for (unsigned i = 0; i < ctx->pending_partial_count; i++, p += 4) {
            const struct loong_query *query = ctx->pending_partial[i];
            uint32_t *end = ib + tail_offset + p;
            end[0] = UINT32_C(0x3);
            end[1] = (loong_query_selector(query->type) << 8) | UINT32_C(0x0c);
            end[2] = (uint32_t)(query->va + 8);
            end[3] = (uint32_t)((query->va + 8) >> 32);
         }
         ib_dwords += end_dwords;
      }
      if ((begin_dwords || end_dwords) && getenv("LOONG_DUMP_QUERY")) {
         /* Which submission carries the bracket: the begin rides the first
          * draw after glBeginQuery, the end rides the small flush draw. */
         fprintf(stderr,
                 "loong: query packets on draw ib=%zu dwords beg_dw=%u end_dw=%u"
                 " beg=%u end=%u partial=%u\n",
                 ib_dwords, begin_dwords, end_dwords, ctx->pending_begin_count,
                 ctx->pending_end_count, ctx->pending_partial_count);
         for (unsigned i = 0; i < ctx->pending_begin_count; i++)
            fprintf(stderr, "loong:   begin[%u] type=%u va=%llx\n", i,
                    (unsigned)ctx->pending_begin[i]->type,
                    (unsigned long long)ctx->pending_begin[i]->va);
         for (unsigned i = 0; i < ctx->pending_end_count; i++)
            fprintf(stderr, "loong:   end[%u] type=%u va=%llx\n", i,
                    (unsigned)ctx->pending_end[i]->type,
                    (unsigned long long)ctx->pending_end[i]->va);
      }
      const int64_t sync_start_ns = os_time_get_nano();
      /* A buffer that opens an occlusion bracket carries the counter reset
       * (0x0d): retire the earlier submissions first, or their fragments are
       * added to the bracket this draw opens. */
      const bool sync_ok = begin_dwords
                              ? loong_batch_sync_submit_reset(ctx, ib, ib_dwords)
                              : loong_batch_sync_submit(ctx, ib, ib_dwords);
      const int64_t sync_end_ns = os_time_get_nano();
      {
         const uint64_t waited_ns = (uint64_t)(sync_end_ns - sync_start_ns);
         ctx->stats.sync_wait_count++;
         ctx->stats.sync_wait_ns += waited_ns;
         if (waited_ns > ctx->stats.sync_wait_max_ns)
            ctx->stats.sync_wait_max_ns = waited_ns;
      }
      if (!sync_ok) {
         loong_xfb_expansion_clear(ctx);
         ctx->draw_failures++;
         return;
      }
      ctx->border_table_preamble_emitted = true;
      loong_xfb_expansion_clear(ctx);
      if (!ctx->query_flush)
         ++ctx->draw_count;
   } else {
      /* Ordinary draw: append to the batch.  The callers' contract makes
       * ib_dwords exactly the 528-dword full-state envelope here
       * (query/xfb packets force the synchronous path above). */
      /* The hardware does not rehydrate a changed texture binding
       * between consecutive state records of one batch (the record's
       * sampler descriptors are cached per state block); flush the
       * batch when this draw samples a different texture set than the
       * draws already accumulated, so repeated draws of the same
       * binding stay batched. */
      /* Cache the texture-signature match for batch_append: a mismatching
       * draw is appended after a standalone 0xa1 preamble block (which forces
       * the hardware to reload the descriptor roots) instead of flushing the
       * whole batch.  LOONG_NO_TEXSIG_FLUSH=1 disables the preamble. */
      ctx->batch_texture_binding_matches =
         LOONG_DBG(LOONG_DBG_NO_TEXSIG_FLUSH) ||
         (!chain_color_read && !ctx->mipmap_chain && loong_batch_texture_binding_matches(ctx));
      if (ctx->prepared_fs->binary.info.uses_texture ||
          ctx->prepared_vs->binary.info.uses_texture)
         loong_batch_record_texture_binding(ctx);
      else if (ctx->meta_draw_depth > 0 || ctx->blit_clear_active)
         /* A blitter or blit-clear draw binds its own surfaces, so the roots
          * the hardware holds after it are not the ones any signature
          * describes.  Mark them unknown: the next client draw then opens a new
          * indirect buffer and its preamble re-reads the roots.  Otherwise that
          * draw is emitted as a delta against the blit's descriptors. */
         ctx->batch_texture_binding_dirty = true;
      /* Two things need a new indirect buffer rather than more of the current
       * one: a changed texture binding (the descriptor roots have to be
       * re-read, and only the preamble that leads a buffer does that) and a
       * buffer that is simply full.  Chaining one more buffer into this
       * submission is the cheap way to get one: no kernel round trip, no new
       * fence, and the batch keeps its residency list.  Only when the
       * submission is out of buffers - or the draw cap is reached, which is
       * the argument ring's bound and not a buffer's - does the batch end. */
      bool opened_segment = false;
      if (ctx->batch_dwords &&
          ctx->batch_draw_count <
             loong_batch_draws_cap(LOONG_BATCH_DRAW_CAPACITY) &&
          (!ctx->batch_texture_binding_matches ||
           !loong_batch_segment_fits(ctx, ib_dwords, prepend_preamble)))
         opened_segment = loong_batch_segment_begin(ctx);
      if (opened_segment) {
         /* Each IB head reloads descriptor roots and establishes a complete
          * state block; a delta cannot depend on the previous IB's state.
          */
         if (!loong_draw_reemit_full_record(ctx, ib, ARRAY_SIZE(ib), false,
                                            &ib_dwords, &record_windows) ||
             !loong_cmd_prepend_border_table_preamble(
                ib, ARRAY_SIZE(ib), &ib_dwords, screen->border_color_address)) {
            loong_xfb_expansion_clear(ctx);
            ctx->draw_failures++;
            return;
         }
         record_has_preamble = true;
      }
      const bool needs_preamble = prepend_preamble || opened_segment;
      /* A render dependency may submit the batch after this record was built.
       * Re-establish the full state when it becomes a new submission's head.
       */
      if (delta_record && ctx->batch_dwords == 0 &&
          (!loong_draw_reemit_full_record(ctx, ib, ARRAY_SIZE(ib), false,
                                          &ib_dwords, &record_windows) ||
           (needs_preamble &&
                                           !loong_cmd_prepend_border_table_preamble(
                                              ib, ARRAY_SIZE(ib), &ib_dwords,
                                              screen->border_color_address)))) {
         loong_xfb_expansion_clear(ctx);
         ctx->draw_failures++;
         return;
      }
      if (LOONG_DBG(LOONG_DBG_VERIFY_STATE) &&
          !loong_draw_verify_state(ctx, ib, ib_dwords, record_has_preamble,
                                   record_windows)) {
         loong_xfb_expansion_clear(ctx);
         ctx->draw_failures++;
         return;
      }
      if (loong_batch_append(ctx, ib, ib_dwords, needs_preamble)) {
         /* Appended; the batch now holds the border-table preamble if
          * this was the context's first draw. */
         if (needs_preamble)
            ctx->border_table_preamble_emitted = true;
         loong_draw_note_state_record(ctx, state, ib_dwords, record_windows);
         loong_cmd_state_commit(state);
         ++ctx->draw_count;
      } else {
         /* Batch full: flush, then append. */
         static _Atomic uint64_t full_flushes;
         if (LOONG_DBG(LOONG_DBG_STAT_TEXSIG) &&
             (atomic_fetch_add_explicit(&full_flushes, 1,
                                        memory_order_relaxed) & 0xff) == 0)
            fprintf(stderr, "loong: batch-full flushes=%llu\n",
                    (unsigned long long)full_flushes);
         if (!loong_batch_flush_site(ctx, LOONG_FLUSH_SITE_DRAW_CAPACITY)) {
            loong_xfb_expansion_clear(ctx);
            ctx->draw_failures++;
            return;
         }
         /* loong_batch_flush() handed the residency list to the submission it
          * just created and cleared the batch's copy; this draw's IB is
          * appended to the next batch (or becomes its own standalone
          * submission), so its BOs have to be registered again or the kernel
          * will not sync that submission against their page-table update
          * fences. */
         if (!loong_draw_add_residency(ctx, &draw_info)) {
            loong_xfb_expansion_clear(ctx);
            if (ctx->border_color_lock_held) {
               simple_mtx_unlock(screen->border_color_lock);
               ctx->border_color_lock_held = false;
            }
            ctx->draw_failures++;
            return;
         }
         /* The flush just emptied the batch, so a delta record is no longer
          * legal: the new batch's first record has to establish the whole
          * state block.  `ib` still holds exactly this draw's record (a
          * delta never carries a border preamble or query packets), so
          * re-emitting over it is safe. */
         /* Build the record exactly like the branch above - the full record at
          * ib[0] and the preamble inserted in front of it afterwards.  Passing
          * has_preamble to the re-emit instead leaves the six preamble dwords
          * to whatever ib[0..5] hold; for a delta record that never got a
          * preamble prepended those six dwords are the old record's header, so
          * the submission begins with six stale dwords followed by the real
          * record and its length is six dwords too long. */
         if (!loong_draw_reemit_full_record(ctx, ib, ARRAY_SIZE(ib), false,
                                            &ib_dwords, &record_windows) ||
                                            (needs_preamble &&
                                             !loong_cmd_prepend_border_table_preamble(
                                                ib, ARRAY_SIZE(ib), &ib_dwords,
                                                screen->border_color_address))) {
            loong_xfb_expansion_clear(ctx);
            ctx->draw_failures++;
            return;
         }
         if (!loong_batch_append(ctx, ib, ib_dwords, needs_preamble)) {
            loong_xfb_expansion_clear(ctx);
            ctx->draw_failures++;
            return;
         }
         if (needs_preamble)
            ctx->border_table_preamble_emitted = true;
         loong_draw_note_state_record(ctx, state, ib_dwords, record_windows);
         loong_cmd_state_commit(state);
         ++ctx->draw_count;
      }
      /* The per-draw expansion state must not survive into the next draw:
       * loong_state_write_draw_arguments() repacks the attribute descriptors
       * for every element index below *_expand_count, so a stale entry would
       * make the next draw fetch the previous draw's upload at its address -
       * and that upload is not promised to still hold this draw's data once
       * the uploader moves on.  Dropping the context's references here is
       * safe: loong_draw_add_residency() registered every expansion upload in
       * the batch and loong_batch_add_resource() holds its own pipe_resource
       * reference, which the submission keeps until its fence signals
       * (loong_batch_submit_current).  A later draw that re-expands allocates
       * a fresh suballocation from u_upload_alloc()'s monotonic cursor, so it
       * cannot overwrite data this submission still reads. */
      loong_xfb_expansion_clear(ctx);
      /* Opportunistically reap completed submissions. */
      loong_batch_reap(ctx);
      if (LOONG_DBG(LOONG_DBG_FLUSH_EVERY))
         loong_batch_flush(ctx);
   }
   loong_phase_note(ctx, LOONG_DRAW_PHASE_SUBMIT, vbo_phase, &vbo_phase);
   /* Transform-feedback records append across draws: advance the target's write
    * offset by this draw's records (one per vertex invocation), clamped to the
    * buffer end.  The per-draw descriptor then rebases the VS-direct stores
    * past the previous draws' records (st splits a quad into two 3-vertex draws
    * whose per-lane v0 restarts at 0).  Instanced record placement is not
    * covered by this accounting. */
   if (ctx->so_target_count) {
      const uint64_t stride = loong_xfb_stride(ctx);
      uint64_t records;
      if (native_restart) {
         records = (uint64_t)native_primitives *
                   loong_gs_streamout_records(ctx);
      } else if (gs_xfb) {
         records =
            (uint64_t)u_prims_for_vertices(draw_info.mode,
                                           draw_scb.count) *
            loong_gs_streamout_records(ctx);
      } else {
         /* Only the records that fit are written (the compiled store guard
          * drops the rest), so the write offset advances by those -- and not by
          * the buffer capacity, which would push the next draw's records past
          * the client's expected range and read as an overrun. */
         records = MIN2((uint64_t)xfb_record_capacity,
                        (uint64_t)loong_xfb_complete_vertices(draw_info.mode,
                                                              draw_scb.count));
      }
      records *= draw_info.instance_count;
      /* Pre-draw allowance of the query target, captured before the
       * offset advance below consumes it. */
      const struct pipe_stream_output_target *qtarget =
         ctx->so_targets[0];
      const uint64_t query_remaining =
         qtarget ? qtarget->buffer_size : 0;
      for (unsigned b = 0; b < ctx->so_target_count; ++b) {
         struct pipe_stream_output_target *target = ctx->so_targets[b];
         if (!target)
            continue;
         const uint64_t stride_b = loong_xfb_stride_for_buffer(ctx, b);
         /* buffer_size is the write allowance from the current offset
          * (p_state.h: pipe_stream_output_target). */
         const uint64_t remaining = target->buffer_size;
         if (stride_b && records <= UINT64_MAX / stride_b) {
            target->buffer_offset += MIN2(records * stride_b, remaining);
            target->buffer_size -= MIN2(records * stride_b, remaining);
         }
      }
      /* PRIMITIVES_EMITTED (GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN) is
       * accumulated CPU-side: the hardware's Streamout End footer counts its
       * own streamout completions, which the VS-direct xfb does not feed, so
       * the per-draw primitive count rides the driver's own bookkeeping. */
      if (stride) {
         /* The XFB index expansion keeps strip/fan modes as-is, so the
          * per-mode constant division is wrong for them (a 4-vertex strip
          * is 2 primitives, not 4).  u_prims_for_vertices handles every mode,
          * including the list forms the synthetic expansion below produces.
          *
          * The geometry stage emits its own record count per input primitive,
          * so its output primitive count comes from the record span and the
          * declared output topology, not the input assembly. */
         const unsigned gs_out_vpp =
            gs_owns_xfb ? MAX2(loong_gs_output_vpp(ctx), 1u) : 0;
         /* Loop-carried geometry shaders publish their executed vertex
          * count to the stats counter; the query flush derives both
          * PRIMITIVES_GENERATED and PRIMITIVES_EMITTED from it. */
         const struct lco_shader_info *gs_stats_info =
            ctx->prepared_gs ? &ctx->prepared_gs->binary.info : NULL;
         const bool gs_stats_dynamic =
            gs_owns_xfb && gs_stats_info && !gs_stats_info->gs_emit_sites &&
            ctx->gs_stats_bo;
         /* A static geometry emitter knows its own complete primitive count:
          * the compiler sums the EndPrimitive-delimited runs into
          * gs_emit_primitives.  PRIMITIVES_GENERATED below already uses it;
          * TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN must use the same number
          * instead of dividing the emitted *vertex* sites by the output
          * topology's vertices-per-primitive, which floors a triangle strip to
          * the wrong answer - a 4-vertex strip is 2 triangles, not 4/3 = 1.  A
          * loop-carried emitter has no static count and keeps the record-span
          * division below, with the stats counter supplying the dynamic number
          * at flush time. */
         const bool gs_static_emitter =
            gs_owns_xfb && gs_stats_info && gs_stats_info->gs_emit_sites;
         const uint64_t primitives =
            gs_stats_dynamic ? 0
            : native_restart
               ? (uint64_t)native_primitives
               : gs_static_emitter
                    ? (uint64_t)gs_stats_info->gs_emit_primitives *
                         (uint64_t)MAX2((unsigned)gs_stats_info->gs_invocations, 1u) *
                         (uint64_t)u_prims_for_vertices(draw_info.mode,
                                                        draw_scb.count) *
                         (uint64_t)draw_info.instance_count
                    : gs_out_vpp
                         ? (uint64_t)(loong_gs_streamout_records(ctx) /
                                      gs_out_vpp) *
                              (uint64_t)u_prims_for_vertices(draw_info.mode,
                                                             draw_scb.count) *
                              (uint64_t)draw_info.instance_count
                         : (uint64_t)u_prims_for_vertices(draw_info.mode,
                                                          draw_scb.count) *
                              (uint64_t)draw_info.instance_count;
         /* Clip to the pre-draw remaining record capacity: a mid-xfb
          * resize shrinks the buffer and only the fitting primitives
          * count. */
         const unsigned capacity_vpp =
            gs_out_vpp ? gs_out_vpp
            : draw_info.mode == MESA_PRIM_TRIANGLES ? 3
            : draw_info.mode == MESA_PRIM_LINES ? 2 : 1;
         const uint64_t capacity_primitives =
            (query_remaining / stride) / capacity_vpp;
         if (gs_stats_dynamic) {
            ctx->gs_stats_pending = true;
            ctx->gs_stats_read = false;
            ctx->gs_stats_vpp = capacity_vpp;
            ctx->gs_stats_capacity = capacity_primitives;
            /* The atomic target must be resident for the submission that
             * carries this draw.  This runs after the draw was appended (and
             * after any in-draw flush), so the entry joins exactly that
             * batch's residency list. */
            loong_batch_add_bo(ctx, ctx->gs_stats_bo);
         }
         const uint64_t written = MIN2(primitives, capacity_primitives);
         /* The measurement draw the driver issues for a multi-segment line
          * stipple is its own draw: it must not feed the application's
          * queries. */
         for (unsigned i = 0; !ctx->stipple_measure_pass &&
                              i < ctx->active_query_count; ++i) {
            struct loong_query *query = ctx->active_queries[i];
            if (query->type == PIPE_QUERY_PRIMITIVES_EMITTED &&
                !query->suspended)
               query->result += written;
         }
      }
   }

   /* PRIMITIVES_GENERATED is accumulated CPU-side as well: the hardware
    * primitive counter is unreliable for the padded wave launch (3 points count
    * 7), and the drawn primitive count is known here exactly. */
   {
      uint64_t generated;
      if (gs_owns_xfb && !native_restart) {
         /* A geometry shader is active ("gs_owns_xfb" is really "the bound
          * program has a geometry stage that emits": the record shape is
          * nonzero for any GS, with or without a feedback target), so GL
          * counts the primitives the GS *emitted*, not the input primitives
          * the vertex stage fed it.
          *
          * Dividing the per-primitive record count by the output topology's
          * vertices-per-primitive is wrong twice over:
          *   - the record count is the *declared* max_vertices, but a static
          *     shader can emit fewer, in which case GL counts 0;
          *   - a TRIANGLE_STRIP of n emitted vertices yields n-2 complete
          *     triangles (a LINE_STRIP n-1 lines), not floor(n/3) or
          *     floor(n/2), and EndPrimitive restarts the run.
          * The compiler sums those runs into gs_emit_primitives (see
          * lco_gs_cf_count_emits); a loop-carried emitter has no static count
          * and keeps the declared-budget division. */
         const struct lco_shader_info *gs_info =
            ctx->prepared_gs ? &ctx->prepared_gs->binary.info : NULL;
         uint64_t prims_per_invocation = 0;
         if (gs_info && gs_info->gs_emit_sites) {
            /* Static emitter (gs_emit_sites is nonzero): use the complete
             * primitive count the compiler summed over EndPrimitive-delimited
             * runs.  That count is legitimately zero - a shader that emits too
             * few vertices for one primitive generates nothing - so the *sites*
             * field, not the primitive count, selects this arm.  The driver
             * cannot derive the count here: the declared max_vertices is an
             * upper bound and only the shader knows where EndPrimitive
             * closes a run. */
            prims_per_invocation =
               (uint64_t)gs_info->gs_emit_primitives *
               (uint64_t)MAX2((unsigned)gs_info->gs_invocations, 1u);
         } else if (gs_owns_xfb && gs_info && !gs_info->gs_emit_sites &&
                    ctx->gs_stats_bo) {
            ctx->gs_stats_pending = true;
            ctx->gs_stats_vpp = MAX2(loong_gs_output_vpp(ctx), 1u);
         } else {
            /* A GS whose program was not prepared: fall back to the
             * declared-budget division (records per output primitive). */
            const unsigned gs_gen_vpp = MAX2(loong_gs_output_vpp(ctx), 1u);
            prims_per_invocation =
               (uint64_t)(loong_gs_streamout_records(ctx) / gs_gen_vpp);
         }
         generated =
            prims_per_invocation *
            loong_tessellated_prim_count(generated_mode, generated_vertices) *
            (uint64_t)draw_info.instance_count;
      } else {
         generated =
            native_restart
               ? (uint64_t)native_primitives *
                    (uint64_t)draw_info.instance_count
               : loong_tessellated_prim_count(generated_mode,
                                              generated_vertices) *
                    (uint64_t)draw_info.instance_count;
      }
      for (unsigned i = 0; !ctx->stipple_measure_pass &&
                           !ctx->xfb_native_raster_pass &&
                           i < ctx->active_query_count; ++i) {
         struct loong_query *query = ctx->active_queries[i];
         if (query->type == PIPE_QUERY_PRIMITIVES_GENERATED &&
             !query->suspended)
            query->result += generated;
      }
   }

   if (LOONG_DBG(LOONG_DBG_DUMP_XFB)) {
      void *map = NULL;
      if (!ws->bo_map(ctx->argument_bo, &map) && map) {
         /* The draw's arguments live at the current region offset inside
          * the BO; dumping from the BO base always showed region 0 and made
          * an active XFB descriptor look absent (this cost a diagnosis
          * round on arb_texture_multisample@sample-position). */
         const uint32_t *words =
            (const uint32_t *)((const uint8_t *)map +
                               ctx->current_argument_offset);
         fprintf(stderr, "loong: xfb arg dump slot2=%08x %08x %08x %08x\n",
                 words[0x20 / 4], words[0x24 / 4], words[0x28 / 4],
                 words[0x2c / 4]);
         fprintf(stderr, "loong: xfb arg dump payloaddesc=%08x %08x %08x %08x\n",
                 words[0x470 / 4], words[0x474 / 4], words[0x478 / 4],
                 words[0x47c / 4]);
         fprintf(stderr, "loong: xfb arg dump gsdesc=%08x %08x %08x %08x count=%08x base=%08x fixup=%08x\n",
                 words[(LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET + 0x120) / 4],
                 words[(LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET + 0x124) / 4],
                 words[(LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET + 0x128) / 4],
                 words[(LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET + 0x12c) / 4],
                 words[(LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET + 0x160) / 4],
                 words[(LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET + 0x178) / 4],
                 words[(LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET + 0x188) / 4]);
         for (unsigned r = 0; r < 4; ++r)
            fprintf(stderr, "loong: xfb arg record%u=%08x %08x %08x %08x\n",
                    r, words[0xf00 / 4 + r * 4], words[0xf04 / 4 + r * 4],
                    words[0xf08 / 4 + r * 4], words[0xf0c / 4 + r * 4]);
         ws->bo_unmap(ctx->argument_bo);
      }
      if (ctx->so_targets[0] && ctx->so_targets[0]->buffer) {
         struct loong_resource *xres =
            loong_resource(ctx->so_targets[0]->buffer);
         void *xmap = NULL;
         if (!ws->bo_map(xres->bo, &xmap) && xmap) {
            const uint32_t *xw = xmap;
            for (unsigned r = 0; r < 8; ++r)
               fprintf(stderr, "loong: xfb target rec%u=%08x %08x %08x %08x\n",
                       r, xw[4*r], xw[4*r+1], xw[4*r+2], xw[4*r+3]);
            ws->bo_unmap(xres->bo);
         }
      }
   }

   /* Both carried and standalone query packets publish through the same
    * CPU lease/snapshot boundary after their submission has completed. */
   if (!loong_query_readback(ctx)) ctx->draw_failures++;
   /* The border-color table was locked for this draw's descriptor
    * build; release it now that the draw has been submitted (the
    * table's BO stays resident for the batch). */
   if (ctx->border_color_lock_held) {
      simple_mtx_unlock(screen->border_color_lock);
      ctx->border_color_lock_held = false;
   }

   if (LOONG_DBG(LOONG_DBG_DUMP_CB)) {
      const struct pipe_surface *cb = &ctx->framebuffer.cbufs[0];
      if (cb && cb->texture) {
         struct loong_resource *res = loong_resource(cb->texture);
         void *map = NULL;
         if (!ws->bo_map(res->bo, &map)) {
            unsigned bpp = util_format_get_blocksize(res->base.format);
            unsigned w = MIN2(ctx->framebuffer.width, 64);
            fprintf(stderr,
                    "loong: CB dump w=%u h=%u fmt=%s res=%p off=%llu\n",
                    ctx->framebuffer.width, ctx->framebuffer.height,
                    util_format_name(res->base.format), (void *)res,
                    (unsigned long long)res->offset);
            for (unsigned r = 8; r < ctx->framebuffer.height; r++) {
               fprintf(stderr, "r%03u:", r);
               for (unsigned c = 0; c < w; c++) {
                  const uint8_t *p = (const uint8_t *)map + res->offset +
                     (uint64_t)r * res->stride + (uint64_t)c * bpp;
                  char ch = (p[2] && !p[1] && !p[0]) ? 'R' :
                            (!p[2] && p[1] && !p[0]) ? 'G' :
                            (!p[2] && !p[1] && p[0]) ? 'B' :
                            (p[2] && p[1] && p[0]) ? 'W' : '.';
                  fprintf(stderr, "%c", ch);
               }
               fprintf(stderr, "\n");
            }
            ws->bo_unmap(res->bo);
         }
      }
   }
}

static void
loong_flush(struct pipe_context *pctx, struct pipe_fence_handle **out,
            unsigned flags)
{
   struct loong_context *ctx = loong_context(pctx);
   struct loong_winsys *ws = loong_screen(pctx->screen)->ws;
   if (ctx->lost || ctx->acceptance_unknown || loong_context_failed(ctx)) {
      if (out) ws->fence_reference((struct loong_fence **)out, NULL);
      return;
   }
   /* Submit any accumulated (unflushed) draws so the fence returned below
    * covers all previously issued work.  PIPE_FLUSH_ASYNC callers still
    * get a valid fence (radeonsi behaviour: async only skips waiting).
    *
    * A failed submission must not hand out the fence of the *previous* one: a
    * client would wait on a fence that had already signalled and read a surface
    * the GPU had never been told about.  A failed flush therefore latches the
    * error and returns no fence at all. */
   const bool had_pending = loong_batch_has_pending(ctx);
   const bool submitted = had_pending ? loong_batch_flush(ctx) : true;

   switch (loong_flush_decide(submitted, had_pending)) {
   case LOONG_FLUSH_FAILED:
      loong_context_latch_error(ctx, -EIO, "flush: batch submission");
      if (out)
         ws->fence_reference((struct loong_fence **)out, NULL);
      return;
   case LOONG_FLUSH_OK:
   case LOONG_FLUSH_NOTHING:
      break;
   }

   if (loong_context_failed(ctx)) {
      /* An earlier void entry point already failed; submitting more work would
       * only make the client's view worse.  No fence means "nothing to wait
       * for", which is the truth. */
      if (out)
         ws->fence_reference((struct loong_fence **)out, NULL);
      return;
   }
   if (LOONG_DBG(LOONG_DBG_DUMP_BO) && ctx->framebuffer.zsbuf.texture &&
       ctx->framebuffer.zsbuf.texture->nr_samples == 4 &&
       ctx->last_fence) {
      /* Depth layout dump: the draw that wrote this surface has been submitted,
       * so the BO now holds the hardware's own word placement. */
      loong_batch_wait_all(ctx);
      loong_dump_bo(loong_screen(pctx->screen),
                    loong_resource(ctx->framebuffer.zsbuf.texture),
                    "flush-4x-depth", 256 * 1024);
   }
   if (out && !ctx->last_fence) {
      /* Nothing has been submitted by this context yet, so there is no fence
       * to return - but a caller that asked for one (EGL's dri_create_fence)
       * treats NULL as failure and EGL then reports EGL_BAD_ALLOC.  Submit one
       * end command to obtain a real, already signalled fence.  This is the
       * first-flush path of a fresh context, so the extra submission and its
       * wait are not on a hot path. */
      if (!loong_batch_submit_empty(ctx)) {
         loong_context_latch_error(ctx, -EIO, "flush: empty submission");
         ws->fence_reference((struct loong_fence **)out, NULL);
         return;
      }
   }
   if (out)
      ws->fence_reference((struct loong_fence **)out, ctx->last_fence);
}

static void
loong_create_fence_fd(struct pipe_context *pctx,
                      struct pipe_fence_handle **out, int fd,
                      enum pipe_fd_type type)
{
   struct loong_winsys *ws = loong_screen(pctx->screen)->ws;
   enum loong_fence_fd_type loong_type =
      type == PIPE_FD_TYPE_SYNCOBJ ? LOONG_FENCE_FD_SYNCOBJ
                                   : LOONG_FENCE_FD_SYNC_FILE;
   struct loong_fence *fence = NULL;
   if (type != PIPE_FD_TYPE_NATIVE_SYNC && type != PIPE_FD_TYPE_SYNCOBJ)
      return;
   if (ws->fence_import_fd(ws, fd, loong_type, &fence))
      return;
   ws->fence_reference((struct loong_fence **)out, fence);
   ws->fence_reference(&fence, NULL);
}

static void
loong_fence_server_sync(struct pipe_context *pctx,
                        struct pipe_fence_handle *fence,
                        uint64_t timeline_value)
{
   struct loong_context *ctx = loong_context(pctx);
   /* Imported fences are immutable binary snapshots. A nonzero timeline
    * point cannot be implemented by waiting an unrelated binary payload. */
   if (timeline_value || !fence ||
       !loong_batch_server_sync(ctx, (struct loong_fence *)fence)) {
      loong_context_latch_error(ctx, timeline_value ? -EOPNOTSUPP : -EIO,
                                "fence_server_sync");
   }
}

int
loong_draw_init(struct loong_context *ctx)
{
   struct loong_screen *screen = loong_screen(ctx->base.screen);
   struct loong_winsys *ws = screen->ws;
   const struct loong_winsys_info *info = ws->get_info(ws);
   /* Argument memory is a pool of arenas, not a ring.
    *
    * Each submission fills its own arena BO append-only and the pool recycles
    * an arena only after the submission that filled it retired plus
    * LOONG_ARG_GRACE further submissions - because the fence is a command
    * processor fence that leads the graphics pipe by 4-5 submissions.  The pool
    * starts with one arena (draw cap x one full argument layout, ~1.66 MiB) and
    * grows on demand, so a context that draws a little pays one arena.  Size is
    * not a correctness parameter. */
   int ret = loong_arg_pool_init(ctx) ? 0 : -ENOMEM;

   if (ret)
      return ret;
   ctx->current_argument_offset = 0;
   ctx->argument_base = ctx->argument_address;

   /* GS stats counter (see loong_context.h): a zeroed BO the argument
    * packer publishes to the GS constant root and the query flush reads
    * back after the fence.  Allocation follows the winsys alignment. */
   ctx->gs_stats_size = info->min_alignment;
   ret = ws->bo_create(ws, ctx->gs_stats_size, info->min_alignment,
                       LOONG_BO_DOMAIN_GTT, LOONG_BO_CPU_ACCESS,
                       &ctx->gs_stats_bo);
   if (ret)
      goto fail_va;
   loong_bo_alloc_trace("gs-stats", ctx->gs_stats_size, ctx->gs_stats_bo);
   ret = ws->va_alloc(ws, ctx->gs_stats_size, info->min_alignment,
                      &ctx->gs_stats_va, &ctx->gs_stats_address);
   if (ret) {
      ws->bo_destroy(ctx->gs_stats_bo);
      ctx->gs_stats_bo = NULL;
      goto fail_va;
   }
   ret = ws->bo_va_map(ctx->gs_stats_bo, 0, ctx->gs_stats_size,
                       ctx->gs_stats_va, LOONG_VA_READ | LOONG_VA_WRITE);
   if (ret)
      goto fail_stats_va;
   {
      void *stats_map = NULL;
      if (!ws->bo_map(ctx->gs_stats_bo, &stats_map) && stats_map) {
         memset(stats_map, 0, ctx->gs_stats_size);
         ws->bo_unmap(ctx->gs_stats_bo);
      }
   }

   /* Zeroed scratch for the descriptors of absent UBO/SSBO bindings and for
    * texture units whose texel buffer has no buffer attached (see
    * loong_context.h).  The descriptor contract asks for a zeroed range
    * "large enough for any access the shader can make": a texel-buffer fetch
    * addresses this scratch directly, and the conformance shaders fetch up to
    * texel 4096 (texelFetch(s, 4096) in
    * arb_texture_buffer_object@render-no-bo is 16 KiB at the R32 fallback
    * shape), so keep four device pages of headroom.  The scratch stays
    * mapped so the descriptor writer can re-zero it. */
   ctx->null_buffer_size = 4 * (uint64_t)info->min_alignment;
   ret = ws->bo_create(ws, ctx->null_buffer_size, info->min_alignment,
                       LOONG_BO_DOMAIN_GTT, LOONG_BO_CPU_ACCESS,
                       &ctx->null_buffer_bo);
   if (ret)
      goto fail_stats_va;
   loong_bo_alloc_trace("null-buffer", ctx->null_buffer_size,
                        ctx->null_buffer_bo);
   ret = ws->bo_map(ctx->null_buffer_bo, &ctx->null_buffer_map);
   if (ret || !ctx->null_buffer_map) {
      ret = ret ? ret : -EIO;
      goto fail_null_buffer;
   }
   memset(ctx->null_buffer_map, 0, ctx->null_buffer_size);
   ret = ws->va_alloc(ws, ctx->null_buffer_size, info->min_alignment,
                      &ctx->null_buffer_va, &ctx->null_buffer_address);
   if (ret)
      goto fail_null_buffer;
   ret = ws->bo_va_map(ctx->null_buffer_bo, 0, ctx->null_buffer_size,
                       ctx->null_buffer_va, LOONG_VA_READ | LOONG_VA_WRITE);
   if (ret)
      goto fail_null_buffer;

   /*
    * Point every descriptor slot no draw packed at the null buffer before any
    * draw can run.
    *
    * The packer writes the slots a draw actually uses; the rest of the arena
    * stays zero, and a zero descriptor is a fetch at VA 0 - a device fault with
    * no producer to point at, because the packet that issued it named an index
    * the driver believes is unused.  Padding every descriptor slot with the
    * null-buffer descriptor makes every slot the hardware can reach name a
    * mapped page, so the worst case is a defined read of zeroes instead of a
    * protection fault.
    *
    * The padding itself lives in the arena layer (loong_arg_fill_padding): with
    * one arena per submission, padding only the arena this context was created
    * with would leave every later arena full of zero descriptors - exactly the
    * hazard this block exists to remove.  It is called here because the null
    * buffer only exists now, and at creation time for every later arena.
    *
    * The audit still owns the truth about the slots a draw claims: it checks
    * the packed records, not this padding.
    */
   loong_arg_fill_padding(ctx, ctx->argument_arena);

   /* Per-draw progress marker (LOONG_DRAW_MARK, loong_debug.h): a GTT BO the
    * command processor stores each draw's ordinal into.  Allocated only when
    * the option is on - the default submission shape must not change - and GTT
    * rather than VRAM so the CPU mapping is still readable after a reset. */
   if (loong_dbg.draw_mark) {
      ctx->marker_size = info->min_alignment;
      ret = ws->bo_create(ws, ctx->marker_size, info->min_alignment,
                          LOONG_BO_DOMAIN_GTT, LOONG_BO_CPU_ACCESS,
                          &ctx->marker_bo);
      if (ret)
         goto fail_null_buffer;
      loong_bo_alloc_trace("draw-mark", ctx->marker_size, ctx->marker_bo);
      ret = ws->bo_map(ctx->marker_bo, &ctx->marker_map);
      if (ret || !ctx->marker_map) {
         ret = ret ? ret : -EIO;
         goto fail_null_buffer;
      }
      /* 0xff, not 0: "no draw has run yet" has to be distinguishable from a
       * marker a draw actually wrote (submission 0, draw 0). */
      memset(ctx->marker_map, 0xff, ctx->marker_size);
      ret = ws->va_alloc(ws, ctx->marker_size, info->min_alignment,
                         &ctx->marker_va, &ctx->marker_address);
      if (ret)
         goto fail_null_buffer;
      ret = ws->bo_va_map(ctx->marker_bo, 0, ctx->marker_size,
                          ctx->marker_va, LOONG_VA_READ | LOONG_VA_WRITE);
      if (ret)
         goto fail_null_buffer;
      fprintf(stderr, "loong: draw marker BO 0x%llx (%llu bytes)\n",
              (unsigned long long)ctx->marker_address,
              (unsigned long long)ctx->marker_size);
   }

   if (!loong_batch_init(ctx)) {
      ret = -EIO;
      goto fail_null_buffer;
   }

   ctx->base.draw_vbo = loong_draw_vbo;
   ctx->base.flush = loong_flush;
   ctx->base.create_fence_fd = loong_create_fence_fd;
   ctx->base.fence_server_sync = loong_fence_server_sync;
   return 0;

fail_null_buffer:
   if (ctx->marker_va) {
      ws->bo_va_unmap(ctx->marker_bo, 0, ctx->marker_size, ctx->marker_va);
      ws->va_free(ctx->marker_va);
      ctx->marker_va = NULL;
   }
   if (ctx->marker_map) {
      ws->bo_unmap(ctx->marker_bo);
      ctx->marker_map = NULL;
   }
   if (ctx->marker_bo) {
      ws->bo_destroy(ctx->marker_bo);
      ctx->marker_bo = NULL;
   }
   if (ctx->null_buffer_va) {
      ws->bo_va_unmap(ctx->null_buffer_bo, 0, ctx->null_buffer_size,
                      ctx->null_buffer_va);
      ws->va_free(ctx->null_buffer_va);
      ctx->null_buffer_va = NULL;
   }
   if (ctx->null_buffer_map) {
      ws->bo_unmap(ctx->null_buffer_bo);
      ctx->null_buffer_map = NULL;
   }
   if (ctx->null_buffer_bo) {
      ws->bo_destroy(ctx->null_buffer_bo);
      ctx->null_buffer_bo = NULL;
   }
fail_stats_va:
   /* A BO that reached bo_va_map() must be *unmapped* before its VA is
    * released and the BO destroyed.  va_free() + bo_destroy() alone leave the
    * kernel's per-VM mapping tree holding this range: the address is handed
    * out again, the next GEM_VA MAP conflicts with the stale entry ("bo ...
    * va ... conflict with ..." in dmesg), and the BO that wanted that VA is
    * left unmapped - a GPU access there is an unresolvable graphics fault,
    * which this kernel answers by quarantining CPIPE and parking every ring
    * (device dead until reboot).  loong_draw_fini() unmaps in this order; the
    * failure paths do the same. */
   if (ctx->gs_stats_va) {
      ws->bo_va_unmap(ctx->gs_stats_bo, 0, ctx->gs_stats_size,
                      ctx->gs_stats_va);
      ws->va_free(ctx->gs_stats_va);
      ctx->gs_stats_va = NULL;
   }
   if (ctx->gs_stats_bo) {
      ws->bo_destroy(ctx->gs_stats_bo);
      ctx->gs_stats_bo = NULL;
   }
fail_va:
   /* The pool owns every argument arena (BO, VA mapping and mapping order); a
    * failure after it exists tears all of them down here. */
   loong_arg_pool_fini(ctx);
   return ret;
}

bool
loong_draw_fini(struct loong_context *ctx)
{
   struct loong_winsys *ws = loong_screen(ctx->base.screen)->ws;
   /* A batch still queued at teardown is real GPU work.  loong_batch_wait_all()
    * below deliberately does not submit it, and loong_batch_fini() then clears
    * the IB text and releases the batch's resource references - so the queued
    * draws were silently dropped and the resources they address were freed.
    * Submit and wait for the batch first, so nothing is freed while a
    * submission that writes it can still be executing. */
   if (loong_batch_has_pending(ctx) && !loong_batch_flush(ctx)) {
      fprintf(stderr,
              "loong: retaining context because the queued batch could not be submitted\n");
      return false;
   }
   if (!loong_batch_wait_all(ctx)) {
      fprintf(stderr,
              "loong: retaining context because submission retirement is unconfirmed\n");
      return false;
   }
   /* CPU access failure can mark an otherwise unsubmitted context lost.
    * Check exact accepted-work ownership before dropping the fence evidence.
    * Common still retains failed DMA/cache owners independently of these
    * frontend references; this does not certify hardware quiescence. */
   if (!loong_batch_can_reclaim(ctx)) {
      fprintf(stderr, "loong: retaining context with unconfirmed submission ownership\n");
      return false;
   }
   loong_batch_fini(ctx);
   ws->fence_reference(&ctx->last_fence, NULL);
   ws->fence_reference(&ctx->server_fence, NULL);
   /* Vertex scratch arenas (lco_abi.h LCO_ABI_VS_SCRATCH_*).  Retired arenas
    * were kept alive exactly for this moment: the batch above has been waited
    * for, so no submission can name them any more. */
   loong_state_scratch_fini(ctx);
   if (ctx->null_buffer_va) {
      ws->bo_va_unmap(ctx->null_buffer_bo, 0, ctx->null_buffer_size,
                      ctx->null_buffer_va);
      ws->va_free(ctx->null_buffer_va);
      ctx->null_buffer_va = NULL;
   }
   if (ctx->null_buffer_map) {
      ws->bo_unmap(ctx->null_buffer_bo);
      ctx->null_buffer_map = NULL;
   }
   if (ctx->null_buffer_bo) {
      ws->bo_destroy(ctx->null_buffer_bo);
      ctx->null_buffer_bo = NULL;
   }
   if (ctx->gs_stats_va) {
      ws->bo_va_unmap(ctx->gs_stats_bo, 0, ctx->gs_stats_size,
                      ctx->gs_stats_va);
      ws->va_free(ctx->gs_stats_va);
      ctx->gs_stats_va = NULL;
   }
   if (ctx->gs_stats_bo) {
      ws->bo_destroy(ctx->gs_stats_bo);
      ctx->gs_stats_bo = NULL;
   }
   if (ctx->marker_va) {
      ws->bo_va_unmap(ctx->marker_bo, 0, ctx->marker_size, ctx->marker_va);
      ws->va_free(ctx->marker_va);
      ctx->marker_va = NULL;
   }
   if (ctx->marker_map) {
      ws->bo_unmap(ctx->marker_bo);
      ctx->marker_map = NULL;
   }
   if (ctx->marker_bo) {
      ws->bo_destroy(ctx->marker_bo);
      ctx->marker_bo = NULL;
   }
   /* Accepted submissions have a reclaim disposition, so private arenas may
    * release their frontend BO/VA references even after a CPU-only error. */
   loong_arg_pool_fini(ctx);
   return true;
}
