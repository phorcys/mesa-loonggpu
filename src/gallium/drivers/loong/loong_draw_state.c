/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Fixed-function encoding: the pipe-state -> LG200 mapping tables
 * (fill/compare/stencil), the draw-contract predicates a draw is validated
 * against, the colour-buffer and layer-select records, and the 528-dword state
 * build (setup -> ABI -> value groups -> address groups).
 *
 * It is separate from loong_draw.c so the encoding can be changed without
 * reading the dispatch/batching path; the phase timers are the only thing the
 * two files share. */

#include "loong_draw.h"

#include "loong_batch.h"
#include "loong_border.h"
#include "loong_context.h"
#include "loong_debug.h"
#include "loong_descriptor.h"
#include "lco_abi.h"
#include "loonggpu/common/loong_cmd.h"
#include "loonggpu/common/loong_pipeline_abi.h"
#include "loonggpu/common/loong_shader_abi.h"
#include "loong_program.h"
#include "loong_resource.h"
#include "loong_screen.h"
#include "loong_state.h"
#include "util/format/u_format.h"
#include "util/u_inlines.h"
#include "util/u_dual_blend.h"
#include "util/u_framebuffer.h"
#include "util/u_math.h"

#include <stdio.h>
#include <string.h>

/* Views of the same backing may overlap across levels or layers. Keep
 * depth writes late unless the fragment stage samples disjoint storage. */
static bool
loong_samples_depth_attachment(const struct loong_context *ctx)
{
   const struct loong_bo *depth = loong_resource(ctx->framebuffer.zsbuf.texture)->bo;
   for (unsigned i = 0; i < ctx->fs_sampler_view_count; ++i) {
      const struct pipe_sampler_view *view = ctx->fs_sampler_views[i];
      if (view && view->texture && loong_resource(view->texture)->bo == depth)
         return true;
   }
   return false;
}

static uint32_t
loong_rt_depth_override(void)
{
   return LOONG_DBG_VALUE(rt_depth, 1);
}

bool
loong_u16_fits(unsigned value)
{
   return value <= UINT16_MAX;
}

static bool
loong_fill_mode(unsigned mode, enum LG200_FILL_MODE *hardware)
{
   switch (mode) {
   case PIPE_POLYGON_MODE_FILL:
      *hardware = LG200_FILL_MODE_FILL;
      return true;
   case PIPE_POLYGON_MODE_LINE:
      *hardware = LG200_FILL_MODE_LINE;
      return true;
   case PIPE_POLYGON_MODE_POINT:
      *hardware = LG200_FILL_MODE_POINT;
      return true;
   default:
      return false;
   }
}

static bool
loong_compare_function(enum pipe_compare_func function,
                       enum loong_compare_func *canonical)
{
   switch (function) {
   case PIPE_FUNC_NEVER:
      *canonical = LOONG_COMPARE_NEVER;
      return true;
   case PIPE_FUNC_LESS:
      *canonical = LOONG_COMPARE_LESS;
      return true;
   case PIPE_FUNC_EQUAL:
      *canonical = LOONG_COMPARE_EQUAL;
      return true;
   case PIPE_FUNC_LEQUAL:
      *canonical = LOONG_COMPARE_LEQUAL;
      return true;
   case PIPE_FUNC_GREATER:
      *canonical = LOONG_COMPARE_GREATER;
      return true;
   case PIPE_FUNC_NOTEQUAL:
      *canonical = LOONG_COMPARE_NOTEQUAL;
      return true;
   case PIPE_FUNC_GEQUAL:
      *canonical = LOONG_COMPARE_GEQUAL;
      return true;
   case PIPE_FUNC_ALWAYS:
      *canonical = LOONG_COMPARE_ALWAYS;
      return true;
   }
   return false;
}

static bool
loong_stencil_operation(enum pipe_stencil_op operation,
                        enum loong_stencil_op *canonical)
{
   switch (operation) {
   case PIPE_STENCIL_OP_KEEP:
      *canonical = LOONG_STENCIL_KEEP;
      return true;
   case PIPE_STENCIL_OP_ZERO:
      *canonical = LOONG_STENCIL_ZERO;
      return true;
   case PIPE_STENCIL_OP_REPLACE:
      *canonical = LOONG_STENCIL_REPLACE;
      return true;
   case PIPE_STENCIL_OP_INCR:
      *canonical = LOONG_STENCIL_INCREMENT_CLAMP;
      return true;
   case PIPE_STENCIL_OP_DECR:
      *canonical = LOONG_STENCIL_DECREMENT_CLAMP;
      return true;
   case PIPE_STENCIL_OP_INCR_WRAP:
      *canonical = LOONG_STENCIL_INCREMENT_WRAP;
      return true;
   case PIPE_STENCIL_OP_DECR_WRAP:
      *canonical = LOONG_STENCIL_DECREMENT_WRAP;
      return true;
   case PIPE_STENCIL_OP_INVERT:
      *canonical = LOONG_STENCIL_INVERT;
      return true;
   }
   return false;
}

bool
loong_fixed_function_state_supported(const struct loong_context *ctx,
                                     char *error, size_t error_size)
{
   const struct pipe_blend_state *blend = ctx->blend;
   const struct pipe_rasterizer_state *rasterizer = ctx->rasterizer;
   const struct pipe_depth_stencil_alpha_state *depth = ctx->depth_stencil;
   if (!blend || !rasterizer || !depth || !ctx->viewport_valid) {
      snprintf(error, error_size,
               "blend, rasterizer, depth, and viewport state must be bound");
      return false;
   }
   bool dual_source = false;
   if (blend->max_rt < LOONG_MAX_RENDER_TARGETS) {
      for (unsigned i = 0; i <= blend->max_rt; ++i)
         dual_source |= util_blend_state_is_dual(blend, i);
   }
   const unsigned framebuffer_samples =
      util_framebuffer_get_num_samples(&ctx->framebuffer);
   if (blend->alpha_to_coverage && framebuffer_samples != 4) {
      snprintf(error, error_size,
               "alpha-to-coverage needs a 4x framebuffer (have %u)",
               framebuffer_samples);
      return false;
   }
   if (blend->max_rt >= LOONG_MAX_RENDER_TARGETS) {
      snprintf(error, error_size, "blend state drives %u targets (max %u)",
               blend->max_rt + 1, LOONG_MAX_RENDER_TARGETS);
      return false;
   }
   if (blend->advanced_blend_func) {
      snprintf(error, error_size, "advanced blend equation is not supported");
      return false;
   }
   if (blend->blend_coherent) {
      snprintf(error, error_size, "coherent blend state is not supported");
      return false;
   }
   for (unsigned i = 0; i < ctx->framebuffer.nr_cbufs; ++i) {
      const struct pipe_surface *surface = &ctx->framebuffer.cbufs[i];
      if (!surface->texture || !util_format_is_pure_integer(surface->format))
         continue;
      const unsigned blend_index = blend->independent_blend_enable ? i : 0;
      if (blend->rt[blend_index].blend_enable || blend->logicop_enable ||
          blend->alpha_to_coverage) {
         snprintf(error, error_size,
                  "integer color attachments do not support blending or alpha-to-coverage");
         return false;
      }
   }
   /* Line stipple is not rejected: the rasterizer emits the pattern and the
    * Line Stipple enable, which is what makes a stippled line render at all.
    * The Stipple Factor register is inert on this hardware - every factor
    * renders the unit factor's dash length - so a factor above one is emulated
    * in the fragment shader. */
   /* GL_MULTISAMPLE is a no-op on a framebuffer that has no samples: GL says
    * the enable only selects between per-sample coverage and pixel centres, and
    * with one sample both are the same point.
    *
    * Multi-sample framebuffers stay restricted to the 4x layout this driver
    * implements: the sample positions are calibrated for it
    * (loong_get_sample_position) and there is no 2x path. */
   if (rasterizer->poly_smooth ||
       (rasterizer->multisample && framebuffer_samples > 1 &&
        framebuffer_samples != 4)) {
      snprintf(error, error_size, "rasterizer state is not supported");
      return false;
   }
   /* rasterizer_discard is the transform-feedback capture shape: the
    * vertex stage and the streamout kernel still run, only the
    * rasterizer/FS is skipped. */
   if (depth->alpha_enabled || depth->depth_bounds_test ||
       depth->depth_func > PIPE_FUNC_ALWAYS) {
      snprintf(error, error_size, "depth/stencil state is not supported");
      return false;
   }
   if (!isfinite(ctx->viewport.scale[0]) ||
       !isfinite(ctx->viewport.scale[1]) ||
       !isfinite(ctx->viewport.scale[2]) ||
       !isfinite(ctx->viewport.translate[0]) ||
       !isfinite(ctx->viewport.translate[1]) ||
       !isfinite(ctx->viewport.translate[2])) {
      snprintf(error, error_size, "viewport contains a non-finite value");
      return false;
   }
   return true;
}

bool
loong_draw_info_supported(const struct pipe_draw_info *info,
                          const struct pipe_draw_start_count_bias *draw,
                          enum LG200_PRIMITIVE_TYPE *primitive_type,
                          enum LG200_INDEX_SIZE *index_size, char *error,
                          size_t error_size)
{
   if (!info || !draw ||
       !loong_pipeline_abi_primitive_type(info->mode, primitive_type) ||
       (info->index_size != 0 && info->index_size != 2 &&
        info->index_size != 4) ||
       (info->index_size && info->has_user_indices) ||
       (info->primitive_restart &&
        (!info->index_size || !info->index.resource)) ||
       info->start_instance || !info->instance_count) {
      snprintf(error, error_size, "draw is outside the supported direct-draw contract");
      return false;
   }
   *index_size = info->index_size == 2 ?  LG200_INDEX_SIZE_16_BITS :
                 info->index_size == 4 ? LG200_INDEX_SIZE_32_BITS :
                                         LG200_INDEX_SIZE_NO_INDEX_BUFFER;
   if (info->index_size) {
      if (!info->index.resource || info->index.resource->target != PIPE_BUFFER ||
          draw->start > UINT32_MAX / info->index_size ||
          draw->count > (info->index.resource->width0 -
                         MIN2(info->index.resource->width0,
                              draw->start * info->index_size)) /
                           info->index_size) {
         snprintf(error, error_size, "index buffer range is invalid");
         return false;
      }
   }
   return true;
}

/* GL line stipple carries a repeat factor: every pattern bit covers `factor`
 * fragments, so the effective pattern is the 16*factor-bit expansion of the
 * 16-bit pattern.  This rasterizer applies the programmed pattern one bit per
 * fragment and ignores Line Raster.Stipple Factor (no value yields a factor
 * above 1, and large ones merely switch stippling off), so a factor can only be
 * honoured when the expansion is still 16-bit periodic - which happens exactly
 * when the pattern is (16/factor)-periodic.  Rewrite that case as factor 1 with
 * the expanded pattern; anything else keeps the hardware's factor-1 pattern.
 *
 * The Gallium rasterizer state carries the GL factor minus one. */
static void
loong_expand_line_stipple(const struct pipe_rasterizer_state *rasterizer,
                          unsigned *pattern, unsigned *factor)
{
   const unsigned gl_factor = rasterizer->line_stipple_factor + 1;
   const unsigned p = rasterizer->line_stipple_pattern & 0xffffu;

   *pattern = p;
   *factor = rasterizer->line_stipple_factor;
   if (!rasterizer->line_stipple_enable || gl_factor < 2 || gl_factor > 16 ||
       (16 % gl_factor) != 0)
      return;

   const unsigned period = 16 / gl_factor;
   for (unsigned bit = period; bit < 16; ++bit) {
      if (((p >> bit) & 1u) != ((p >> (bit - period)) & 1u))
         return;
   }

   unsigned expanded = 0;
   for (unsigned bit = 0; bit < 16; ++bit) {
      if ((p >> (bit / gl_factor)) & 1u)
         expanded |= 1u << bit;
   }
   *pattern = expanded;
   *factor = 0;
}

static bool
loong_build_color_buffer(const struct pipe_surface *surface, unsigned width,
                         unsigned height, bool mixed_integer_normalized,
                         struct loong_format_info *format,
                         struct LG200_COLOR_BUFFER *color)
{
   if (!surface || !surface->texture || !format || !color)
      return false;

   struct loong_resource *target = loong_resource(surface->texture);
   const unsigned pixel_size =
      util_format_get_blocksize(loong_storage_format(surface->format));
   const struct loong_resource_level *level =
      &target->levels[surface->level];
   const bool cube = surface->texture->target == PIPE_TEXTURE_CUBE;
   const bool cube_mip_chain = cube && target->power_of_two_pad;
   const bool array_layered =
      (surface->texture->target == PIPE_TEXTURE_1D_ARRAY ||
       surface->texture->target == PIPE_TEXTURE_2D_ARRAY ||
       surface->texture->target == PIPE_TEXTURE_3D) &&
      surface->first_layer < surface->last_layer;
   const bool msaa_array =
      surface->texture->target == PIPE_TEXTURE_2D_ARRAY &&
      surface->texture->nr_samples == 4;
   const unsigned pitch = pixel_size
                             ? (cube ? target->stride : level->stride) /
                                  pixel_size
                             : 0;
   uint64_t layer_offset;
   if (!pixel_size || (cube ? target->stride : level->stride) % pixel_size ||
       !loong_u16_fits(pitch) ||
       !loong_resource_get_framebuffer_format_info(
          surface->format, mixed_integer_normalized, format) ||
       !format->color ||
       !loong_resource_layer_offset(target, surface->level,
                                    surface->first_layer, &layer_offset)) {
      if (LOONG_DBG(LOONG_DBG_DUMP_CLEAR))
         fprintf(stderr,
                 "loong: color-buffer reject fmt=%s w=%u h=%u lvl=%u "
                 "stride=%u px=%u layers=%u..%u\n",
                 util_format_name(surface->format), width, height,
                 surface->level, level->stride, pixel_size,
                 surface->first_layer, surface->last_layer);
      return false;
   }
   if (LOONG_DBG(LOONG_DBG_DUMP_CLEAR))
      fprintf(stderr,
              "loong: color-buffer fmt=%s %ux%u layers=%u..%u base=%llx "
              "type=%d pitch=%u\n",
              util_format_name(surface->format), width, height,
              surface->first_layer, surface->last_layer,
              (unsigned long long)(target->gpu_address + target->offset +
                                   (cube ? 0 : layer_offset)),
              (int)(array_layered ? LG200_SURFACE_TYPE_LAYERED
                                  : LG200_SURFACE_TYPE_2D),
              pitch);

   /* The RTV base is the one pipeline address the descriptor audit does not
    * cover, and every fragment store goes through it.  A base below the VA
    * base (or below the resource's own mapping) is a torn attachment and would
    * have the GPIPE write to an unmapped address, so refuse the draw. */
   if (!loong_descriptor_address_usable(target,
                                        target->gpu_address + target->offset +
                                           (cube ? 0 : layer_offset),
                                        0)) {
      static unsigned reported;
      if (reported++ < 8)
         fprintf(stderr,
                 "loong: unusable colour target base=0x%llx res=0x%llx off=%llu "
                 "level=%u (stale or torn colour attachment)\n",
                 (unsigned long long)(target->gpu_address + target->offset +
                                      (cube ? 0 : layer_offset)),
                 (unsigned long long)target->gpu_address,
                 (unsigned long long)target->offset, surface->level);
      return false;
   }
   /*
    * Describe an imported render target once per process.
    *
    * The one surface the audit cannot see is the window system buffer: it is
    * imported, and its range is the only one nobody checked against the
    * mapping.  Print what the descriptor claims and what the buffer actually
    * is, so the two can be compared: needed = the last byte this surface can
    * write, alloc = the mapping the import created.
    */
   if (loong_dbg.dump_imported) {
      static unsigned reported;

      static uint64_t seen[16];
      static unsigned seen_tiled[16];
      const uint64_t key = target->gpu_address + target->offset;
      bool known = false;

      for (unsigned k = 0; k < reported && k < 16; ++k)
         if (seen[k] == key && seen_tiled[k] == target->tiling_mode)
            known = true;
      if (!known && reported < 16) {
         seen[reported] = key;
         seen_tiled[reported] = target->tiling_mode;
         reported++;
      }
      if (!known) {
         /* The last byte the surface can write: every row but the last at the
          * full stride, then the visible width of the last row.  Counting a
          * whole stride for the last row reports an overrun on every buffer
          * whose size is exactly rows x stride - which is all of them. */
         const uint64_t h = cube ? surface->texture->height0 : height;
         const uint64_t w = cube ? surface->texture->width0 : width;
         const uint64_t st = cube ? target->stride : level->stride;
         const uint64_t needed = (h ? (h - 1) * st : 0) + w * pixel_size;

         fprintf(stderr,
                 "loong: imported CB %s %ux%u stride=%u px=%u pitch=%u "
                 "tiling=%u base=0x%llx off=%llu needed=%llu alloc=%llu "
                 "layout=%llu%s\n",
                 util_format_name(surface->format),
                 cube ? surface->texture->width0 : width,
                 cube ? surface->texture->height0 : height,
                 cube ? target->stride : level->stride, pixel_size, pitch,
                 target->tiling_mode,
                 (unsigned long long)target->gpu_address,
                 (unsigned long long)target->offset,
                 (unsigned long long)needed,
                 (unsigned long long)target->alloc_size,
                 (unsigned long long)target->layout_size,
                 needed > target->alloc_size ? " OVERRUN" : "");
      }
   }

   /* A single 3D slice is described as a rebased 2D render surface.
    * A truly layered array/3D attachment uses the Layered surface type
    * with its layer range; sampling still uses the image descriptor. */
   *color = (struct LG200_COLOR_BUFFER) {
      .tiling_mode = (uint32_t)LOONG_DBG_VALUE(tiling_mode, 0),
      .base = target->gpu_address + target->offset +
              (cube ? 0 : layer_offset),
      .hardware_format = format->hardware_format,
      .type = cube
                 ? cube_mip_chain ? LG200_SURFACE_TYPE_LAYERED_MIP_LEVEL
                                  : LG200_SURFACE_TYPE_LAYERED
                 : msaa_array
                 ? LG200_SURFACE_TYPE_2D_MULTISAMPLE_ARRAY
                 : surface->texture->nr_samples == 4
                 ? LG200_SURFACE_TYPE_2D_MULTISAMPLE
                 : array_layered
                 ? LG200_SURFACE_TYPE_LAYERED
                 : LG200_SURFACE_TYPE_2D,
      .tiling_mode = target->tiling_mode,
      .swizzle = format->swizzle,
      .power_of_two_pad = cube_mip_chain,
      .width = cube ? surface->texture->width0 : width,
      .height = cube ? surface->texture->height0 : height,
      .depth = loong_rt_depth_override(),
      .pitch = pitch,
      /* A single-layer attachment is addressed by rebasing the base onto
       * that layer above; the layer fields stay zero so the hardware cannot
       * apply the layer twice.  A truly layered attachment (or a cube face
       * range) names its range here instead. */
      .base_layer = (cube || array_layered ||
                     (msaa_array && surface->first_layer < surface->last_layer))
                       ? surface->first_layer
                       : 0,
      .last_layer = (cube || array_layered ||
                     (msaa_array && surface->first_layer < surface->last_layer))
                       ? surface->last_layer
                       : 0,
      .base_level = 0,
      .last_level = cube_mip_chain ? surface->texture->last_level :
                    cube ? util_logbase2(pitch) : 0,
      .level = cube_mip_chain ? surface->level : 0,
      .alignment = cube_mip_chain ? util_logbase2(pitch) :
                   surface->texture->nr_samples == 4 ? 6 : 0,
   };
   return true;
}

/* The draw-info record (state offset 0x000, 36 bytes) is the part of the state
 * object that always belongs to one draw: the index address and the counts.
 * The draw path's cache hit rewrites exactly this record and patches the
 * argument-base words (loong_context.h state_object). */
static bool
loong_draw_info_init(struct loong_context *ctx,
                     const struct pipe_draw_info *info,
                     const struct pipe_draw_start_count_bias *draw,
                     enum LG200_PRIMITIVE_TYPE primitive_type,
                     enum LG200_INDEX_SIZE index_size, uint64_t index_address,
                     struct LG200_DRAW_INFO *out)
{
   const struct loong_shader_variant *gs = ctx->prepared_gs;
   const bool gs_primitive_id_input =
      gs && (gs->binary.info.uses_primitive_id || gs->binary.info.uses_xfb);
   *out = (struct LG200_DRAW_INFO){
      .index_size = index_size,
      .primitive_type = primitive_type,
      /* A GS draw that reads the primitive id raises the reset-PID and
       * PID-input side-bands together with the GS Input Primitive ID stage
       * bit. */
      .primitive_restart = info->primitive_restart,
      .reset_primitive_id = gs_primitive_id_input,
      .primitive_start_offset = gs_primitive_id_input,
      .primitive_id_input = 0,
      .count = draw->count,
      .instance_count = info->instance_count,
      .vertices_per_patch = 3,
      .vertex_offset =
         info->index_size ? (uint32_t)draw->index_bias : draw->start,
      .restart_index = info->index_size ? info->restart_index : 0,
      .index_buffer_low = index_address,
      .index_buffer_high = index_address >> 32,
   };
   return true;
}

/* The index address is the one address the draw path puts in the command
 * stream without the VA-base gate every descriptor goes through.  An index
 * fetch at a VA the client VM never mapped is a protection fault; when the
 * resource has no VA yet the arithmetic below yields exactly 0, and VA 0 is
 * the one address a client VM never maps.  The kernel's answer to it is a pipe
 * quarantine and a device reset that takes every other client (the compositor
 * included) down with it, so refuse the draw here instead: one dropped draw
 * costs one frame of one app, a fault costs the machine.
 *
 * A zero VA is reachable: a resource is created with its VA assigned in the
 * winsys and a declined discard rename keeps the old (non-zero) address, so the
 * remaining way to get here with 0 is a resource whose storage the driver never
 * mapped.  This gate keeps that from becoming a device fault. */
static bool
loong_draw_index_address(const struct pipe_draw_info *info,
                         const struct pipe_draw_start_count_bias *draw,
                         uint64_t *out)
{
   *out = 0;
   if (!info->index_size)
      return true;
   if (!info->index.resource)
      return false;
   const struct loong_resource *index = loong_resource(info->index.resource);
   uint64_t address;
   if (__builtin_add_overflow(index->gpu_address, index->offset, &address) ||
       __builtin_add_overflow(address, (uint64_t)draw->start * info->index_size,
                              &address))
      return false;
   if (!loong_descriptor_address_usable(index, address, info->index_size)) {
      static unsigned reported;
      if (reported++ < 8)
         fprintf(stderr,
                 "loong: refusing an indexed draw whose index address is "
                 "0x%llx: resource VA 0x%llx, offset %llu, start %u, index "
                 "size %u: base is outside the index allocation\n",
                 (unsigned long long)address,
                 (unsigned long long)index->gpu_address,
                 (unsigned long long)index->offset,
                 draw->start, info->index_size);
      return false;
   }
   *out = address;
   return true;
}

bool
loong_draw_state_patch_draw_info(struct loong_context *ctx,
                                 struct loong_cmd_draw_state *state,
                                 const struct pipe_draw_info *info,
                                 const struct pipe_draw_start_count_bias *draw,
                                 enum LG200_PRIMITIVE_TYPE primitive_type,
                                 enum LG200_INDEX_SIZE index_size)
{
   uint64_t index_address = 0;
   if (!loong_draw_index_address(info, draw, &index_address))
      return false;
   struct LG200_DRAW_INFO draw_info;
   if (!loong_draw_info_init(ctx, info, draw, primitive_type, index_size,
                             index_address, &draw_info))
      return false;
   return loong_cmd_set_draw_info(state, &draw_info);
}

bool
loong_build_draw_state(struct loong_context *ctx,
                       const struct pipe_draw_info *info,
                       const struct pipe_draw_start_count_bias *draw,
                       enum LG200_PRIMITIVE_TYPE primitive_type,
                       enum LG200_INDEX_SIZE index_size,
                       struct loong_cmd_draw_state *state)
{
   /* The caller times the state stage as a whole; these two sub-intervals split
    * it into the descriptor setup (address math + per-target format lookups)
    * and the shader ABI build. */
   int64_t setup_phase = loong_phase_begin();
   const struct loong_shader_variant *vs = ctx->prepared_vs;
   const struct loong_shader_variant *gs = ctx->prepared_gs;
   const struct loong_shader_variant *fs = ctx->prepared_fs;
   enum LG200_FILL_MODE fill_front, fill_back;
   enum loong_compare_func depth_function, stencil_function[2];
   enum loong_stencil_op stencil_fail[2], stencil_zpass[2],
      stencil_zfail[2];
   const unsigned rt_count = ctx->framebuffer.nr_cbufs;
   const bool has_depth_target =
      ctx->framebuffer.zsbuf.texture != NULL;
   const bool framebuffer_layered =
      ctx->framebuffer.nr_cbufs &&
      ctx->framebuffer.cbufs[0].texture &&
      ctx->framebuffer.cbufs[0].first_layer <
         ctx->framebuffer.cbufs[0].last_layer;
   const bool gs_layer_active =
      gs && gs->binary.info.writes_layer && framebuffer_layered;
   /* With no color attachment, the GL state tracker can report a 1x1
    * framebuffer even though the bound depth renderbuffer defines the raster
    * extent.  Use the depth surface dimensions for the scissor and null
    * color-record extents in that case. */
   const unsigned depth_level =
      has_depth_target ? ctx->framebuffer.zsbuf.level : 0;
   const unsigned depth_width =
      has_depth_target
         ? MAX2(ctx->framebuffer.zsbuf.texture->width0 >> depth_level, 1)
         : 0;
   const unsigned depth_height =
      has_depth_target
         ? MAX2(ctx->framebuffer.zsbuf.texture->height0 >> depth_level, 1)
         : 0;
   const unsigned width =
      !rt_count && has_depth_target ? depth_width : ctx->framebuffer.width;
   const unsigned height =
      !rt_count && has_depth_target ? depth_height : ctx->framebuffer.height;
   /* The SIO1 export always carries every slot the shader writes; when the
    * state tracker trims trailing GL_NONE draw buffers (nr_cbufs < slots)
    * the hardware routes the stream from the end, so keep one masked fallback
    * record per shader slot and program the MRT count from the shader's slot
    * count. */
   const unsigned fs_slots =
      fs ? fs->binary.info.fragment_output_slots : 0;
   bool blend_dual_source = false;
   for (unsigned i = 0; i <= ctx->blend->max_rt; ++i)
      blend_dual_source |= util_blend_state_is_dual(ctx->blend, i);
   /* The dual-source index-1 output rides the next SIO1 export slot, not a
    * second color target: keep the MRT count at the framebuffer's target count
    * and let the blend-control dual bit consume the extra export. */
   const bool fs_dual_source =
      blend_dual_source && fs_slots > rt_count;
   /* GL_RASTERIZER_DISCARD keeps the vertex stage and the xfb stores but
    * must not produce pixels: pack no color targets so the fragment
    * exports ride the depth-only null-export path.  The record
    * pass of the quad-line transform-feedback split discards its raster
    * the same way, so it cannot add the expanded list's internal triangle
    * edges over the native outline. */
   const bool discard_raster =
      ctx->rasterizer->rasterizer_discard || ctx->xfb_record_pass;
   /* Match the compiled depth-only variant even when masked attachments
    * still define the framebuffer extent and layer selection. */
   const bool null_target = fs && fs->key.null_fragment_export &&
                            !fs->key.fragment_output_count;
   const unsigned export_slots =
      !discard_raster && rt_count && !null_target
         ? (fs_dual_source ? rt_count : MAX2(rt_count, fs_slots))
         : 0;
   const struct pipe_surface *fallback = NULL;
   for (unsigned i = 0; i < rt_count; ++i) {
      if (ctx->framebuffer.cbufs[i].texture) {
         fallback = &ctx->framebuffer.cbufs[i];
         break;
      }
   }
   if ((rt_count && !fallback) ||
       !loong_u16_fits(width) || !loong_u16_fits(height) ||
       !loong_fill_mode(ctx->rasterizer->fill_front, &fill_front) ||
       !loong_fill_mode(ctx->rasterizer->fill_back, &fill_back) ||
       !loong_compare_function(ctx->depth_stencil->depth_func,
                               &depth_function))
      return false;

   struct LG200_COLOR_BUFFER colors[LOONG_MAX_RENDER_TARGETS];
   struct loong_format_info color_formats[LOONG_MAX_RENDER_TARGETS];
   uint32_t mrt_format = 0;
   bool has_null_color = false;
   bool mixed_integer_normalized = false;
   for (unsigned i = 0; i < rt_count; ++i) {
      if (!ctx->framebuffer.cbufs[i].texture)
         continue;
      for (unsigned j = i + 1; j < rt_count; ++j) {
         if (ctx->framebuffer.cbufs[j].texture &&
             util_format_is_pure_integer(
                ctx->framebuffer.cbufs[i].format) !=
                util_format_is_pure_integer(
                   ctx->framebuffer.cbufs[j].format)) {
            mixed_integer_normalized = true;
            break;
         }
      }
   }
   for (unsigned i = 0; i < export_slots; ++i) {
      const struct pipe_surface *surface =
         i < rt_count ? &ctx->framebuffer.cbufs[i] : NULL;
      if (!surface || !surface->texture) {
         surface = fallback;
         has_null_color = true;
      }
      if (!loong_build_color_buffer(surface, width, height,
                                    mixed_integer_normalized,
                                    &color_formats[i], &colors[i]))
         return false;
      if (LOONG_DBG(LOONG_DBG_DUMP_CB))
         fprintf(stderr, "loong: color[%u] fmt=%s hw=%u mrt=%x exp=%d ch=%u sw=%x\n",
                 i, util_format_short_name(surface->format),
                 color_formats[i].hardware_format,
                 color_formats[i].fragment_output_format,
                 color_formats[i].fragment_export_format,
                 color_formats[i].fragment_export_channels,
                 color_formats[i].swizzle);
      if (export_slots == 1 && !fs_dual_source)
         mrt_format = color_formats[i].fragment_output_format;
      else
         mrt_format |= (color_formats[i].fragment_output_format & 0xf)
                       << (i * 4);
   }
   if (fs_dual_source && export_slots == 1) {
      /* index-1 shares RT0's attachment format in the SIO1 sink's second
       * export slot; the dual bit turns it into SRC1 for the blend unit. */
      mrt_format = color_formats[0].fragment_output_format |
                   (color_formats[0].fragment_output_format << 4);
   }

   for (unsigned i = 0; i < 2; i++) {
      const struct pipe_stencil_state *stencil =
         &ctx->depth_stencil->stencil[i];
      if (!loong_compare_function(stencil->func, &stencil_function[i]) ||
          !loong_stencil_operation(stencil->fail_op, &stencil_fail[i]) ||
          !loong_stencil_operation(stencil->zpass_op, &stencil_zpass[i]) ||
          !loong_stencil_operation(stencil->zfail_op, &stencil_zfail[i]))
         return false;
   }

   uint64_t index_address = 0;
   if (!loong_draw_index_address(info, draw, &index_address))
      return false;

   struct LG200_DRAW_INFO draw_info;
   if (!loong_draw_info_init(ctx, info, draw, primitive_type, index_size,
                             index_address, &draw_info))
      return false;
   const struct pipe_rasterizer_state *rasterizer = ctx->rasterizer;
   /* The state tracker never sends the degenerate (0,0,0,0) scissor: its
    * own initial scissor state equals the null-space encoding, so the
    * update is deduplicated before it reaches the driver.  scissor_valid
    * staying false while the rasterizer reports an enabled scissor means
    * the app's scissor is exactly the null space, which must clip
    * everything (gl-1.0-scissor-offscreen). */
   const bool scissor_degenerate =
      rasterizer->scissor &&
      (!ctx->scissor_valid ||
       ctx->scissor.minx == ctx->scissor.maxx ||
       ctx->scissor.miny == ctx->scissor.maxy);
   /* The state tracker inverts the window viewport itself (negative
    * scale.y); for FBO draws (positive scale.y) the rasterizer already
    * places NDC bottom at surface row 0, which is GL-native, so neither
    * case needs the pipeline's own Y inversion.  The rasterizer still
    * derives triangle winding from that sign, so the front-face convention
    * below has to invert with it. */
   const bool flip_winding = ctx->viewport.scale[1] >= 0.0f;
   /* The rasterizer only honors the provoking-vertex selector when the legacy
    * flat-shade enable is raised.  Every fragment shader that reads a
    * flat-qualified varying needs it, not just GL_SMOOTH-off draws or adjacency
    * primitives: without it the selector is inert and the hardware picks its
    * own vertex, so the strip/fan provoking vertex only matches GL with it
    * raised. */
   const bool fs_flat_input = fs && fs->binary.info.uses_flat_input;
   /* Line stipple with a repeat factor: the rasterizer walks the 16-bit
    * pattern one bit per fragment and ignores Line Raster.Stipple Factor, so
    * a smooth line primitive with GL factor >= 2 is stippled in the fragment
    * shader instead.  GL stipples line primitives only: polygon-mode lines
    * stay on the hardware path. */
   const bool line_primitive =
      primitive_type == LG200_PRIMITIVE_TYPE_LINE_LIST ||
      primitive_type == LG200_PRIMITIVE_TYPE_LINE_LOOP ||
      primitive_type == LG200_PRIMITIVE_TYPE_LINE_STRIP;
   /* Same scope as the shader key: any line primitive with a repeat factor,
    * smooth or not (the fragment shader owns the pattern in both cases). */
   const bool line_stipple_emu =
      ctx->rasterizer->line_stipple_enable &&
      ctx->rasterizer->line_stipple_factor > 0 && line_primitive;
   /* The emulation injects a flat varying of its own, which raises
    * uses_flat_input; only the APPLICATION's flat inputs must block forcing
    * the provoking-vertex convention the injected varying needs. */
   bool fs_app_flat_input = false;
   if (fs && fs->binary.info.uses_flat_input) {
      const struct lco_varying_layout *vi = &fs->binary.info.varying_inputs;
      for (unsigned sl = 0; sl < VARYING_SLOT_MAX; ++sl) {
         if (!(vi->slots & BITFIELD64_BIT(sl)) ||
             vi->modes[sl] != INTERP_MODE_FLAT)
            continue;
         if (line_stipple_emu && sl == fs->key.stipple_slot)
            continue;
         fs_app_flat_input = true;
         break;
      }
   }
   const struct pipe_depth_stencil_alpha_state *ds = ctx->depth_stencil;
   const bool simple_depth = has_depth_target && ds->depth_enabled &&
      !ds->stencil[0].enabled && !ds->stencil[1].enabled &&
      util_framebuffer_get_num_samples(&ctx->framebuffer) == 1;
   /* An unconditional read-only pass has no dependency on stored depth.
    * NEVER can use the empty-scissor path while keeping primitive processing,
    * transform feedback and query packets in the draw. */
   const bool bypass_depth = simple_depth && !ds->depth_writemask &&
                             ds->depth_func == PIPE_FUNC_ALWAYS;
   const bool reject_all = simple_depth && ds->depth_func == PIPE_FUNC_NEVER &&
                           !ctx->stipple_measure_pass && fs &&
                           !fs->binary.info.uses_ssbo &&
                           loong_fragment_can_skip(ctx->fs);
   /* Reject occluded texture work before executing the fragment shader.
    * Late depth, coverage changes and memory effects require normal ordering. */
   const bool early_texture = simple_depth && fs && fs->binary.info.uses_texture &&
      ds->depth_func != PIPE_FUNC_ALWAYS && ds->depth_func != PIPE_FUNC_NEVER &&
      !fs->binary.info.writes_depth && !fs->binary.info.uses_discard &&
      !fs->binary.info.exports_coverage && !fs->binary.info.uses_ssbo &&
      !ctx->stipple_measure_pass && loong_fragment_can_skip(ctx->fs) &&
      !loong_samples_depth_attachment(ctx);
   const struct LG200_PIPE_ENABLES pipe = {
      .flat_shade = rasterizer->flatshade || fs_flat_input,
      /* The injected segment-start varying must come from the primitive's
       * first vertex; forcing the convention is only safe when the shader has
       * no flat input of its own to disturb. */
      .flat_shade_first =
         rasterizer->flatshade_first || (line_stipple_emu && !fs_app_flat_input),
      /* The fragment shader owns the pattern while it emulates the stipple;
       * leaving the hardware stipple on would apply the pattern twice. */
      .line_stipple = rasterizer->line_stipple_enable && !line_stipple_emu,
      .front_face_cull = !!(rasterizer->cull_face & PIPE_FACE_FRONT) ||
                         !!(ctx->polygon_point_extra_cull & PIPE_FACE_FRONT),
      .back_face_cull = !!(rasterizer->cull_face & PIPE_FACE_BACK) ||
                        !!(ctx->polygon_point_extra_cull & PIPE_FACE_BACK),
      .front_ccw = rasterizer->front_ccw ^ (ctx->viewport.scale[1] < 0.0f) ^
                   flip_winding,
      .bottom_edge_rule = rasterizer->bottom_edge_rule,
      .fill_front = fill_front,
      .fill_back = fill_back,
      .sprite_origin =
         rasterizer->sprite_coord_mode == PIPE_SPRITE_COORD_UPPER_LEFT,
      .offset_point = rasterizer->offset_point,
      .offset_line = rasterizer->offset_line,
      .offset_fill = rasterizer->offset_tri,
      /* The fixed size makes the rasterizer use LINE_RASTER.point_size_
       * quarter_pixels instead of the stream's gl_PointSize.  A vertex or
       * geometry stage that exports a point size through the miscellaneous
       * carrier needs the stream value, so the bit follows those shaders
       * (lco_gs_emit_point_size_slot / the vertex PSIZ store). */
      .fixed_point_size_enable =
         !((vs && vs->binary.info.writes_point_size) ||
           (gs && gs->binary.info.writes_point_size)),
      .clip_plane_enable = rasterizer->clip_plane_enable,
      /* The field stores count - 1.  A depth-only draw still uses one
       * disabled logical target for the required SIO1 null export. */
      .mrt_count = export_slots ? export_slots - 1 : 0,
      .line_smooth = rasterizer->line_smooth,
      .point_smooth = false,
      .msaa_enable = util_framebuffer_get_num_samples(&ctx->framebuffer) == 4,
      .raster_scan = 1,
      .early_z = early_texture,
      /* "Flip Coordinate Y" (bit 17) is deliberately left clear.  It makes
       * the rasterizer emit a TOP-DOWN fragment coordinate and a top-down
       * interpolant Y, whereas the screen advertises
       * caps.fs_coord_origin_upper_left so the state tracker supplies its
       * own y transform.  With the bit set the FBO draw applied the state
       * tracker's transform on top of an already-inverted coordinate and
       * gl_FragCoord comes out vertically mirrored; with it clear both the
       * window and the FBO deliver GL's lower-left convention.
       * The bit is NOT what inverts the geometry: the rasterizer is
       * GL-native, the state tracker owns the window inversion, and the
       * winding follows flip_winding above. */
      .pipe_count = scissor_degenerate || ctx->query_flush || reject_all,
      /* A layered attachment takes its layer from the geometry stage; a
       * cube attachment that is NOT layered (first_layer == last_layer, the
       * glFramebufferTexture2D-per-face case) selects that face statically.
       * The cube branch must not win unconditionally: a cube framebuffer
       * attached with glFramebufferTexture would otherwise render every draw
       * into face 0 and leave the other five faces black. */
      .layer = gs_layer_active
                  ? loong_draw_layer_select(ctx)
               : fallback && fallback->texture &&
                       fallback->texture->target == PIPE_TEXTURE_CUBE
                  ? fallback->first_layer
                  : 0,
      .layer_enable =
         (gs_layer_active && LOONG_DBG_VALUE(gs_layer_en, 1)) ||
         (fallback && fallback->texture &&
          fallback->texture->target == PIPE_TEXTURE_CUBE),
   };
   const unsigned scissor_min_x =
      rasterizer->scissor && ctx->scissor_valid ? ctx->scissor.minx : 0;
   const unsigned scissor_min_y =
      rasterizer->scissor && ctx->scissor_valid ? ctx->scissor.miny : 0;
   const unsigned scissor_max_x =
      rasterizer->scissor && ctx->scissor_valid ? ctx->scissor.maxx : width;
   const unsigned scissor_max_y =
      rasterizer->scissor && ctx->scissor_valid ? ctx->scissor.maxy : height;
   const float depth_a = ctx->viewport.translate[2] - ctx->viewport.scale[2];
   const float depth_b = ctx->viewport.translate[2] + ctx->viewport.scale[2];
   const struct loong_viewport_abi viewport_abi = {
      .scale = {
         ctx->viewport.scale[0],
         ctx->viewport.scale[1],
         ctx->viewport.scale[2],
      },
      .translate = {
         ctx->viewport.translate[0],
         ctx->viewport.translate[1],
         ctx->viewport.translate[2],
      },
      .scissor_min_x = scissor_min_x,
      .scissor_max_x = MIN2(scissor_max_x, width),
      .scissor_min_y = scissor_min_y,
      .scissor_max_y = MIN2(scissor_max_y, height),
      .depth_min = CLAMP(MIN2(depth_a, depth_b), 0.0f, 1.0f),
      .depth_max = CLAMP(MAX2(depth_a, depth_b), 0.0f, 1.0f),
   };
   if (LOONG_DBG(LOONG_DBG_DUMP_VP))
      fprintf(stderr, "loong: vp scale=(%g,%g,%g) trans=(%g,%g,%g) scissor=(%d,%d,%d,%d) fb=%dx%d rt=%u\n",
              viewport_abi.scale[0], viewport_abi.scale[1],
              viewport_abi.scale[2], viewport_abi.translate[0],
              viewport_abi.translate[1], viewport_abi.translate[2],
              scissor_min_x, scissor_min_y, MIN2(scissor_max_x, width),
              MIN2(scissor_max_y, height), width, height, rt_count);
   struct LG200_VIEWPORT viewport;
   struct LG200_GUARDBAND guardband;
   if (!loong_pipeline_abi_build_viewport(&viewport_abi, &viewport,
                                          &guardband))
      return false;
   unsigned stipple_factor, stipple_pattern;
   loong_expand_line_stipple(rasterizer, &stipple_pattern, &stipple_factor);
   const struct LG200_LINE_RASTER line = {
      .stipple_factor = stipple_factor,
      .stipple_pattern = stipple_pattern,
      .point_size_quarter_pixels =
         CLAMP((unsigned)(rasterizer->point_size * 4.0f), 1, UINT16_MAX),
      .line_width_quarter_pixels =
         CLAMP((unsigned)(rasterizer->line_width * 4.0f), 1, UINT16_MAX),
   };
   /* The blend unit indexes the fixed-function constant file by the
    * attachment's channel order.  Unorm/legacy targets take R,G,B,A;
    * float targets take R,B,G,A, so G and B must be packed swapped for a
    * float attachment or CONSTANT_COLOR reads the B constant for G.  The swap
    * is gated on the attachment's number format, not applied globally. */
   const enum pipe_format blend_target_format =
      ctx->framebuffer.nr_cbufs && ctx->framebuffer.cbufs[0].texture
         ? ctx->framebuffer.cbufs[0].format
         : PIPE_FORMAT_NONE;
   const bool blend_target_is_float =
      blend_target_format != PIPE_FORMAT_NONE &&
      util_format_is_float(blend_target_format);
   struct loong_blend_abi blend_abi = {
      .rt_count = export_slots,
      .independent_enable =
         ctx->blend->independent_blend_enable || has_null_color,
      .dual_source = blend_dual_source,
      .logic_operation_enable = ctx->blend->logicop_enable,
      .logic_operation = ctx->blend->logicop_func,
      .constants = {
         ctx->blend_color.color[0],
         blend_target_is_float ? ctx->blend_color.color[2]
                               : ctx->blend_color.color[1],
         blend_target_is_float ? ctx->blend_color.color[1]
                               : ctx->blend_color.color[2],
         ctx->blend_color.color[3],
      },
   };
   for (unsigned i = 0; i < export_slots; ++i) {
      const unsigned blend_index =
         ctx->blend->independent_blend_enable ? i : 0;
      const struct pipe_rt_blend_state *rt = &ctx->blend->rt[blend_index];
      blend_abi.rt[i] = (struct loong_blend_rt_abi) {
         .blend_enable = rt->blend_enable,
         .rgb_function = rt->rgb_func,
         .rgb_source_factor = rt->rgb_src_factor,
         .rgb_destination_factor = rt->rgb_dst_factor,
         .alpha_function = rt->alpha_func,
         .alpha_source_factor = rt->alpha_src_factor,
         .alpha_destination_factor = rt->alpha_dst_factor,
         .color_mask = (i < rt_count &&
                        ctx->framebuffer.cbufs[i].texture)
                          ? rt->colormask
                          : 0,
      };
   }
   /* A fully masked color write (all RT colormasks zero) makes the hardware
    * kill the fragment before the depth unit commits, losing the draw's
    * depth/stencil updates.  When nothing can be written AND the draw can still
    * commit depth/stencil, swap in a keep-destination blend (dst*1 + src*0):
    * the color result is bit-exact unchanged and the depth/stencil state stays
    * live.
    *
    * The swap is only for that depth/stencil hazard, and it is only applied
    * when the draw really has depth or stencil to write.  A color-only
    * all-masked draw loses nothing when the fragment is dropped: leaving the
    * true color mask in place is what GL requires, and the hardware honors it
    * -- masks 1..15 take the plain mask path on every attachment format.  The
    * swap must not be used as the general "write nothing" mechanism, because it
    * is a blend and the hardware ignores blending on the integer carriers:
    * R16_UNORM and R16G16_UNORM have no native UNORM color format and ride
    * LG200_COLOR_HARDWARE_FORMAT_R16_UINT/RG16_UINT (loong_resource.c), where
    * (ZERO src, ONE dst) does not hold the destination and the source color
    * lands anyway. */
   {
      bool all_masked = true;
      for (unsigned i = 0; i < export_slots; ++i) {
         if (i < rt_count && ctx->framebuffer.cbufs[i].texture &&
             (blend_abi.rt[i].color_mask & 0xf))
            all_masked = false;
      }
      const bool depth_stencil_write =
         ctx->framebuffer.zsbuf.texture &&
         ((ds->depth_enabled && ds->depth_writemask) ||
          (ds->stencil[0].enabled && ds->stencil[0].writemask) ||
          (ds->stencil[1].enabled && ds->stencil[1].writemask));
      if (LOONG_DBG(LOONG_DBG_DUMP_CLEAR))
         fprintf(stderr,
                 "loong: blend all_masked=%d slots=%u rt_count=%u ds_write=%d\n",
                 all_masked, export_slots, rt_count, depth_stencil_write);
      if (all_masked && export_slots && depth_stencil_write) {
         blend_abi.logic_operation_enable = false;
         for (unsigned i = 0; i < export_slots; ++i) {
            if (!(i < rt_count && ctx->framebuffer.cbufs[i].texture))
               continue;
            blend_abi.rt[i].color_mask = 0xf;
            blend_abi.rt[i].blend_enable = true;
            blend_abi.rt[i].rgb_function = PIPE_BLEND_ADD;
            blend_abi.rt[i].rgb_source_factor = PIPE_BLENDFACTOR_ZERO;
            blend_abi.rt[i].rgb_destination_factor = PIPE_BLENDFACTOR_ONE;
            blend_abi.rt[i].alpha_function = PIPE_BLEND_ADD;
            blend_abi.rt[i].alpha_source_factor = PIPE_BLENDFACTOR_ZERO;
            blend_abi.rt[i].alpha_destination_factor = PIPE_BLENDFACTOR_ONE;
         }
      }
   }
   /* GL defines the polygon-offset unit as 2^-n for an n-bit fixed-point
    * depth buffer: 2^-16 for the 16-bit depth buffer GLES2 defaults to,
    * 2^-24 for the 24-bit ones.  The hardware field counts a single unit, so
    * the scale has to follow the bound depth format -- a constant factor
    * doubles the offset on 16-bit depth and puts the wrong pixels outside the
    * offset polygon. */
   unsigned depth_bits = 24;
   /* The surface may already be the 24-bit carrier this driver stores a
    * 16-bit depth buffer on, so the logical format comes from the resource. */
   if (ctx->framebuffer.zsbuf.texture &&
       ctx->framebuffer.zsbuf.texture->format == PIPE_FORMAT_Z16_UNORM)
      depth_bits = 16;
   const float offset_unit_scale = (float)(1u << (25 - depth_bits));
   const struct loong_depth_stencil_abi depth_stencil_abi = {
      .offset_units = rasterizer->offset_units * offset_unit_scale,
      .offset_factor = rasterizer->offset_scale,
      .offset_clamp = rasterizer->offset_clamp,
      .depth_enable = ds->depth_enabled && !bypass_depth,
      .depth_write = ctx->depth_stencil->depth_writemask,
      /* LG200's depth fields are clamp enables.  Preserve Gallium's
       * independent near/far clip state by clamping each disabled plane. */
      .depth_clamp_near = rasterizer->depth_clamp ||
                          !rasterizer->depth_clip_near,
      .depth_clamp_far = rasterizer->depth_clamp ||
                         !rasterizer->depth_clip_far,
      .depth_function = depth_function,
      .front = {
         .enable = ctx->depth_stencil->stencil[0].enabled,
         .function = stencil_function[0],
         .fail_op = stencil_fail[0],
         .depth_pass_op = stencil_zpass[0],
         .depth_fail_op = stencil_zfail[0],
         .value_mask = ctx->depth_stencil->stencil[0].valuemask,
         .write_mask = ctx->depth_stencil->stencil[0].writemask,
         .reference = ctx->stencil_ref.ref_value[0],
      },
      .back = {
         .enable = ctx->depth_stencil->stencil[1].enabled,
         .function = stencil_function[1],
         .fail_op = stencil_fail[1],
         .depth_pass_op = stencil_zpass[1],
         .depth_fail_op = stencil_zfail[1],
         .value_mask = ctx->depth_stencil->stencil[1].valuemask,
         .write_mask = ctx->depth_stencil->stencil[1].writemask,
         .reference = ctx->stencil_ref.ref_value[1],
      },
   };
   struct loong_depth_stencil_hw_state depth_stencil;
   struct loong_blend_hw_state blend;
   if (!loong_pipeline_abi_build_depth_stencil(&depth_stencil_abi,
                                                &depth_stencil) ||
       !loong_pipeline_abi_build_blend(&blend_abi, &blend))
      return false;
   const struct LG200_FRAGMENT_OUTPUT_CONFIG fragment_output = {
      .mrt_format = mrt_format,
   };
   const uint64_t vs_constant_root =
      ctx->argument_base + LOONG_ARGUMENT_VS_CONSTANT_DESCRIPTOR_OFFSET;
   const uint64_t fs_constant_root =
      ctx->argument_base + LOONG_ARGUMENT_FS_CONSTANT_DESCRIPTOR_OFFSET;
   const uint64_t descriptors =
      ctx->argument_base + LOONG_ARGUMENT_RESOURCE_DESCRIPTOR_OFFSET;
   /* The only reader of the rw root in this ABI is the transform-feedback
    * descriptor at rw_root + 0x20 (loong_state_abi.c); the SSBO tables live
    * under the constant root.  A draw that neither captures streamout nor
    * expands an indexed XFB draw therefore never dereferences it, so it can
    * name region 0 - mapped for the context's lifetime and draw-invariant -
    * instead of this draw's region, which takes the word out of every delta. */
   const bool rw_root_live =
      ctx->so_target_count > 0 || ctx->xfb_index_active;
   /* Region 0 of the ring: mapped for the context's lifetime.  A context whose
    * argument BO is not set up (unit-test mocks build records without one)
    * keeps the per-draw base instead of emitting a zero root. */
   const uint64_t static_argument_base =
      ctx->argument_address ? ctx->argument_address : ctx->argument_base;
   const uint64_t rw_root =
      rw_root_live ? ctx->argument_base : static_argument_base;
   const struct loong_shader_abi_stage vs_stage = {
      .binary = &vs->binary,
      .kernel_entry = vs->upload.gpu_address,
      .roots = {
         .rw_buffer = rw_root,
         /* const_buffer carries nothing: s4:s5 hydrates from Constant, and no
          * value of this field reaches a launch register.  Writing it with the
          * same rotating root as Constant would be a second copy of one address
          * per stage record and a third address word per record in every delta.
          * Zero is draw-invariant, so the word leaves the delta entirely.  The
          * launch audit treats 0 as "no such root" (loong_shader_abi.c). */
         .const_buffer = 0,
         .constant = vs_constant_root,
         .resource_sampler_descriptors =
            ctx->argument_base + LOONG_ARGUMENT_VS_RESOURCE_DESCRIPTOR_OFFSET,
         .attributes = ctx->argument_base +
                       LOONG_ARGUMENT_ATTRIBUTE_DESCRIPTOR_OFFSET,
      },
   };
   struct loong_shader_abi_stage fs_stage = {
      .binary = &fs->binary,
      .kernel_entry = fs->upload.gpu_address,
      .roots = {
         .rw_buffer = rw_root,
         .const_buffer = 0, /* see the vertex record above */
         .constant = fs_constant_root,
         .resource_sampler_descriptors = descriptors,
         /* Leave no zero in the record.  A zero Attributes field is the one
          * 64-bit address this driver would hand the GPU for a live draw that
          * cannot name anything the client VM has mapped - any fetch the
          * hardware makes through it lands below the VA base and raises a GPIPE
          * protection fault that quarantines the pipe.  So it has to name a
          * mapped, well-formed attribute-descriptor table - but it does not
          * have to be *this draw's* table: the field is inert unless the
          * hardware fetches through it.  Region 0 of the argument ring is
          * mapped for the context's lifetime and holds a real attribute table,
          * and it is draw-invariant, so the word leaves every delta. */
         .attributes = static_argument_base +
                       LOONG_ARGUMENT_ATTRIBUTE_DESCRIPTOR_OFFSET,
      },
   };
   /* VS-direct xfb: the vertex stage writes the streamout records straight
    * into the target buffer; no SS record is installed (the SS copy loop hits
    * the scalar-load-in-loop ring hang). */
   struct loong_shader_abi_stage gs_stage = {0};
   if (gs) {
      const uint64_t gs_constant_root =
         ctx->argument_base + LOONG_ARGUMENT_GS_CONSTANT_DESCRIPTOR_OFFSET;
      gs_stage = (struct loong_shader_abi_stage) {
         .binary = &gs->binary,
         .kernel_entry = gs->upload.gpu_address,
         .roots = {
            /* A GS record leaves the rw root empty and hydrates only the
             * constant and resource roots. */
            .const_buffer = 0, /* see the vertex record above */
            .constant = gs_constant_root,
            /* A GS record marks the resource root with the high bit-30
             * flag.  The GS owns a descriptor table of its own: aliasing the
             * fragment one makes every GS textureSize/texelFetch read the FS's
             * binding (or the black-texel fallback). */
            .resource_sampler_descriptors =
               (ctx->argument_base +
                LOONG_ARGUMENT_GS_RESOURCE_DESCRIPTOR_OFFSET) |
               (UINT64_C(0x40000000) << 32),
         },
      };
   }
   /*
    * The launch record's code address is a GPU address the CP jumps to.  A
    * zero there is an instruction fetch at VA 0 - the one address a client VM
    * never has mapped - and the kernel's answer is a pipe quarantine and a
    * reset, with the whole frame lost.  Say which stage did it.
    */
   loong_report_null_address("vs.kernel_entry", vs_stage.kernel_entry);
   loong_report_null_address("fs.kernel_entry", fs_stage.kernel_entry);
   if (gs)
      loong_report_null_address("gs.kernel_entry", gs_stage.kernel_entry);

   /*
    * LOONG_PROBE_FAULT: give exactly one draw of this process an address that
    * nothing maps, of a named kind, and let it reach the GPU.
    *
    * An entry naming an unmapped address faults as an instruction fetch by
    * construction; a constant-root naming the same address faults as a data
    * access.  The address that comes back shows whether the vector decode
    * (src_data[0] and src_data[1]'s low half) reports what was planted.
    *
    * Applied after the null-address report and before the ABI is packed, and it
    * disables the below-base refusal below.
    */
   static bool fault_probe_spent;
   bool fault_probe = false;
   /* Modes 1 and 2 plant a root here; mode 3 plants a colour-buffer base lower
    * down (it must not also touch a root, or the two probes mix). */
   if ((loong_dbg.fault_probe_mode == 1 || loong_dbg.fault_probe_mode == 2) &&
       !fault_probe_spent) {
      fault_probe_spent = true;
      fault_probe = true;
      if (loong_dbg.fault_probe_mode == 1)
         fs_stage.kernel_entry = loong_dbg.fault_probe_addr;
      else
         fs_stage.roots.constant = loong_dbg.fault_probe_addr;
      fprintf(stderr,
              "loong: fault probe: %s root 0x%llx (nothing maps it)\n",
              loong_dbg.fault_probe_mode == 1 ? "fragment entry" : "fragment constant",
              (unsigned long long)loong_dbg.fault_probe_addr);
   }

   loong_phase_note(ctx, LOONG_DRAW_PHASE_SETUP, setup_phase, &setup_phase);
   struct loong_graphics_shader_abi shader_abi;
   /* GL_COORD_REPLACE: the rasterizer supplies the point sprite coordinate
    * for the enabled texture coordinate sets instead of a vertex varying. */
   const uint32_t sprite_coord_enable =
      ctx->rasterizer ? ctx->rasterizer->sprite_coord_enable : 0;
   if (!loong_shader_abi_build_graphics(&vs_stage, gs ? &gs_stage : NULL,
                                        &fs_stage, NULL, 0,
                                        sprite_coord_enable, &shader_abi)) {
      return false;
   }
   /* Every root the Shader Info record hands the GPU is dereferenced by the
    * stage: the kernel entry for instruction fetches, the constant root for
    * the constant descriptor, the resource root for image/sampler records and
    * the attribute root for vertex fetches. Check membership in this screen's
    * VM, independently of address magnitude or other devices. Optional roots
    * may be absent; the code entry must be present. */
   if (!fault_probe) {
      const struct loong_shader_abi_stage *stages[] = {
         &vs_stage, gs ? &gs_stage : NULL, &fs_stage,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(stages); ++i) {
         const struct loong_shader_abi_stage *stage = stages[i];
         if (!stage)
            continue;
         const uint64_t roots[] = {
            stage->kernel_entry,
            stage->roots.rw_buffer,
            stage->roots.const_buffer,
            stage->roots.constant,
            stage->roots.resource_sampler_descriptors,
            stage->roots.attributes,
         };
         for (unsigned r = 0; r < ARRAY_SIZE(roots); ++r) {
            uint64_t address = roots[r];
            /* The GS resource root includes the producer's non-address flag. */
            if (stage == &gs_stage && r == 4)
               address &= ~(UINT64_C(0x40000000) << 32);
            if ((!address && r != 0) ||
                loong_address_contains(loong_screen(ctx->base.screen)->ws->address_space,
                                       address, 1))
               continue;
            static unsigned reported;
            if (reported++ < 8)
               fprintf(stderr,
                       "loong: refusing a draw whose shader root %u for stage "
                       "type %u is 0x%llx outside this VM\n",
                       r, (unsigned)stage->binary->info.stage,
                       (unsigned long long)roots[r]);
            return false;
         }
      }
   }
   if (LOONG_DBG(LOONG_DBG_DUMP_CB))
      fprintf(stderr,
              "loong: fraginput addr=0x%x ena=0x%x coeff=%u\n",
              shader_abi.fragment_input.input_address,
              shader_abi.fragment_input.input_enable,
              shader_abi.fragment_input.coefficient_count);

   struct LG200_DEPTH_BUFFER depth_buffer = {0};
   bool has_depth = ctx->framebuffer.zsbuf.texture != NULL;
   if (has_depth) {
      struct loong_resource *depth =
         loong_resource(ctx->framebuffer.zsbuf.texture);
      struct loong_format_info depth_format;
      /* D16 rides the 4-byte Z24 carrier: the hardware pitch counts
       * carrier pixels, not the exposed 16-bit ones. */
      const unsigned depth_pixel_size =
         util_format_get_blocksize(loong_storage_format(depth->base.format));
      /* The pitch is the *level's* stride, exactly like the colour path
       * (loong_build_color_buffer): the tiled mip layout halves
       * levels[level].stride at every level, so the resource's base stride
       * describes level 0 only and every mipmapped depth attachment's GPU
       * clear writes with the wrong pitch. */
      const struct loong_resource_level *depth_level =
         &depth->levels[ctx->framebuffer.zsbuf.level];
      const unsigned depth_level_stride = depth_level->stride;
      const unsigned depth_pitch =
         depth_pixel_size ? depth_level_stride / depth_pixel_size : 0;
      if (!depth_pixel_size || depth_level_stride % depth_pixel_size ||
          !loong_u16_fits(depth_pitch) ||
          !loong_resource_get_format_info(depth->base.format, &depth_format) ||
          !depth_format.depth)
         return false;
      /* A depth attachment that names one layer of an array/3D image
       * (glFramebufferTextureLayer) is a plain 2D surface rebased onto that
       * layer, exactly like the colour path above; a truly layered one
       * (first_layer < last_layer) selects the hardware's Layered type with its
       * layer range.  Without the rebase every depth draw lands in layer 0. */
      uint64_t depth_layer_offset = 0;
      const bool depth_layered =
         ctx->framebuffer.zsbuf.first_layer < ctx->framebuffer.zsbuf.last_layer;
      if (!depth_layered &&
          !loong_resource_layer_offset(depth, ctx->framebuffer.zsbuf.level,
                                       ctx->framebuffer.zsbuf.first_layer,
                                       &depth_layer_offset))
         return false;
      /* Same torn-attachment guard as the colour path: every depth test and
       * store dereferences this base. */
      if (!loong_descriptor_address_usable(
             depth, depth->gpu_address + depth->offset + depth_layer_offset,
             0)) {
         static unsigned reported;
         if (reported++ < 8)
            fprintf(stderr,
                    "loong: unusable depth target base=0x%llx res=0x%llx "
                    "off=%llu level=%u (stale or torn depth attachment)\n",
                    (unsigned long long)(depth->gpu_address + depth->offset +
                                         depth_layer_offset),
                    (unsigned long long)depth->gpu_address,
                    (unsigned long long)depth->offset,
                    ctx->framebuffer.zsbuf.level);
         return false;
      }
      depth_buffer = (struct LG200_DEPTH_BUFFER){
         .base = depth->gpu_address + depth->offset + depth_layer_offset,
         .hardware_format = depth_format.hardware_format,
         .type = depth->base.nr_samples == 4
                   ? LG200_SURFACE_TYPE_2D_MULTISAMPLE
                   : depth_layered ? LG200_SURFACE_TYPE_LAYERED
                                   : LG200_SURFACE_TYPE_2D,
         .tiling_mode = depth->tiling_mode,
         .power_of_two_pad = depth->power_of_two_pad,
         .width = width,
         .height = height,
         .depth = 1,
         .pitch = depth_pitch,
         .base_layer = depth_layered ? ctx->framebuffer.zsbuf.first_layer : 0,
         .last_layer = depth_layered ? ctx->framebuffer.zsbuf.last_layer : 0,
         .base_level = 0,
         .last_level = depth->base.last_level,
         .level = ctx->framebuffer.zsbuf.level,
         .alignment = 6,
      };
      if (LOONG_DBG(LOONG_DBG_DUMP_CLEAR))
         fprintf(stderr,
                 "loong: depth-buf base=%llx hw=%d tile=%d potpad=%d "
                 "pitch=%u w=%u h=%u lvl=%u stride=%u\n",
                 (unsigned long long)depth_buffer.base,
                 (int)depth_buffer.hardware_format,
                 (int)depth_buffer.tiling_mode,
                 depth_buffer.power_of_two_pad, depth_buffer.pitch,
                 depth_buffer.width, depth_buffer.height,
                 depth_buffer.level, depth_level_stride);
   }

   loong_phase_note(ctx, LOONG_DRAW_PHASE_ABI, setup_phase, &setup_phase);
   int64_t pack_phase = loong_phase_begin();
   /* The block is the persistent shadow, not a scratch build: the caller has
    * already zeroed it when the command processor does not hold it
    * (loong_draw.c), so every field below has to be written unconditionally -
    * a field this draw disables must be written as its disabled value, or the
    * previous draw's value would survive in the block and in the record. */
   if (!loong_cmd_set_draw_info(state, &draw_info) ||
       !loong_cmd_set_pipe_enables(state, &pipe) ||
       !loong_cmd_set_viewport(state, 0, &viewport) ||
       !loong_cmd_set_guardband(state, &guardband) ||
       !loong_cmd_set_line_raster(state, &line) ||
       !loong_cmd_set_depth_control(state, &depth_stencil.depth) ||
       !loong_cmd_set_stencil_face_control(state, false,
                                           &depth_stencil.front) ||
       !loong_cmd_set_stencil_face_control(state, true,
                                           &depth_stencil.back) ||
       !loong_cmd_set_blend_control(state, &blend.control) ||
       !loong_cmd_set_blend_constants(state, &blend.constants))
      return false;
   loong_phase_note(ctx, LOONG_DRAW_PHASE_PACK_VALUES, pack_phase, &pack_phase);
   /* Every target slot is written on every draw, including the ones this draw
    * does not use: their disabled records have to overwrite whatever the
    * previous draw left in the block.  Depth-only draws still install one null
    * color record at slot 0 (hardware format 0, width/height = framebuffer
    * extent), which is what carries a fragment-written depth export to the
    * depth surface while mrt_count stays zero. */
   const bool depth_only_null_color = has_depth_target && !discard_raster &&
                                      !export_slots;
   /*
    * The null colour record must name a *mapped* address.
    *
    * A depth-only draw installs one colour record at slot 0 with hardware
    * format 0 and a zero blend mask, so that the fragment-written depth export
    * has a slot to land in.  Base 0 is not an address any VM maps: if the
    * hardware ever writes that slot - a mask the encoder does not honour on
    * some path, a resolve, a fast clear, an export the shader still performs -
    * the write goes to virtual address 0 and the MMU raises a protection fault
    * with the write bit set and addr_mapped=no.  Pointing it at the depth
    * surface this draw already writes keeps the record harmless (the mask is
    * still zero) while turning an unmapped write into a mapped one.
    *
    * LOONG_NULL_CB_ZERO=1 puts base 0 back.
    */
   const bool null_cb_mapped =
      !debug_get_bool_option("LOONG_NULL_CB_ZERO", false);
   /*
    * LOONG_PROBE_FAULT=write:<hex>: a colour-buffer base is written *by the
    * fragment stage*, so pointing it at an address nothing maps makes the probe
    * draw a write fault at a known address.  Applied after the record is built
    * and only for the first draw of the process, like the other two modes.
    */
   {
      static bool write_probe_spent;
      if (loong_dbg.fault_probe_mode == 3 && !write_probe_spent &&
          colors[0].base) {
         write_probe_spent = true;
         colors[0].base = loong_dbg.fault_probe_addr;
         fprintf(stderr,
                 "loong: fault probe: colour buffer 0 base 0x%llx (a write, "
                 "nothing maps it)\n",
                 (unsigned long long)loong_dbg.fault_probe_addr);
      }
   }
   const struct LG200_COLOR_BUFFER null_color = {
      .base = null_cb_mapped ? depth_buffer.base : 0,
      .width = width,
      .height = height,
   };
   const struct LG200_BLEND_RT disabled_blend = {0};
   const struct LG200_COLOR_BUFFER disabled_color = {0};
   for (unsigned i = 0; i < LOONG_MAX_RENDER_TARGETS; ++i) {
      const struct LG200_BLEND_RT *rt =
         i < export_slots ? &blend.rt[i] : &disabled_blend;
      const struct LG200_COLOR_BUFFER *cb =
         i < export_slots ? &colors[i]
         : (i == 0 && depth_only_null_color) ? &null_color
                                             : &disabled_color;
      if (!loong_cmd_set_blend_rt(state, i, rt) ||
          !loong_cmd_set_color_buffer(state, i, cb))
         return false;
   }
   if (!gs_layer_active)
      shader_abi.gs_config.output_layer = false;
   const struct LG200_DEPTH_BUFFER disabled_depth = {0};
   const bool abi_ok =
      loong_cmd_set_depth_buffer(state, has_depth ? &depth_buffer
                                                  : &disabled_depth) &&
      loong_cmd_set_fragment_output(state, &fragment_output) &&
      loong_shader_abi_set_draw_state(state, &shader_abi);
   loong_phase_note(ctx, LOONG_DRAW_PHASE_PACK_ADDRESS, pack_phase,
                    &pack_phase);
   /* State-image dump: the packed block, as the GPU reads it. */
   if (abi_ok && LOONG_DBG(LOONG_DBG_DUMP_STATE)) {
      FILE *gl_state_file = fopen(loong_dbg.dump_state_path, "wb");
      if (gl_state_file) {
         (void)fwrite(state->words, sizeof(state->words), 1, gl_state_file);
         fclose(gl_state_file);
      }
   }
   return abi_ok;
}

/* The rasterizer's layer routing comes from the pipe state's layer select
 * (the GS ring gl_Layer value is not consumed), so a GS that writes
 * gl_Layer from a uniform gets that uniform read here per draw. */
unsigned
loong_draw_layer_select(struct loong_context *ctx)
{
   if (LOONG_DBG_VALUE(gs_pipe_layer, -1) >= 0)
      return (unsigned)LOONG_DBG_VALUE(gs_pipe_layer, -1);
   const struct loong_shader_variant *gs = ctx->prepared_gs;
   const struct pipe_surface *cbuf = &ctx->framebuffer.cbufs[0];
   const unsigned last =
      ctx->framebuffer.nr_cbufs && cbuf->texture
         ? cbuf->last_layer
         : 0;
   if (gs && gs->layer_from_uniform) {
      const unsigned offset = gs->layer_uniform_offset;
      if (offset + 4 <= sizeof(ctx->constant_data[MESA_SHADER_GEOMETRY]) &&
          offset + 4 <= ctx->constant_data_size[MESA_SHADER_GEOMETRY]) {
         int value;
         memcpy(&value, ctx->constant_data[MESA_SHADER_GEOMETRY] + offset,
                sizeof(value));
         if (value < 0)
            return 0;
         return last ? MIN2((unsigned)value, last) : (unsigned)value;
      }
      return 0;
   }
   return last;
}
