/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loong_state.h"
#include "loong_clear.h"
#include "loong_xfb.h"

#include "loong_batch.h"
#include "loong_blit.h"
#include "loong_context.h"
#include "loong_debug.h"
#include "loong_query.h"
#include "loong_descriptor.h"
#include "lco_abi.h"
#include "loonggpu/common/loong_cmd.h"
#include "loong_program.h"
#include "loong_resource.h"
#include "loong_screen.h"
#include "loong_transfer.h"
#include "loong_context_error.h"
#include "util/format/u_format.h"
#include "util/u_call_once.h"
#include "util/u_helpers.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/u_pack_color.h"
#include "util/u_pstipple.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

bool
loong_state_error(char *error, size_t error_size, const char *message)
{
   if (error && error_size)
      snprintf(error, error_size, "%s", message);
   return false;
}

static void *
loong_create_state(const void *state, size_t size)
{
   return state ? mem_dup(state, size) : NULL;
}

static void
loong_delete_state(struct pipe_context *pctx, void *state)
{
   FREE(state);
}

#define LOONG_CSO(name, type, member)                                          \
   static void *loong_create_##name##_state(                                  \
      struct pipe_context *pctx, const struct type *state)                    \
   {                                                                           \
      return loong_create_state(state, sizeof(*state));                       \
   }                                                                           \
   static void loong_bind_##name##_state(struct pipe_context *pctx,            \
                                          void *state)                         \
   {                                                                           \
      struct loong_context *ctx = loong_context(pctx);                        \
      if (ctx->member == state)                                               \
         return;                                                              \
      ctx->member = state;                                                    \
      loong_state_generation_bump(ctx);                                       \
      loong_state_cso_digest_update(ctx);                                     \
   }

LOONG_CSO(blend, pipe_blend_state, blend)
LOONG_CSO(rasterizer, pipe_rasterizer_state, rasterizer)
LOONG_CSO(depth_stencil_alpha, pipe_depth_stencil_alpha_state, depth_stencil)

bool
loong_sampler_compare_function(enum pipe_compare_func function,
                               uint8_t *hardware)
{
   switch (function) {
   case PIPE_FUNC_NEVER:
      *hardware = LG200_COMPARE_FUNCTION_NEVER;
      return true;
   case PIPE_FUNC_LESS:
      *hardware = LG200_COMPARE_FUNCTION_LESS;
      return true;
   case PIPE_FUNC_EQUAL:
      *hardware = LG200_COMPARE_FUNCTION_EQUAL;
      return true;
   case PIPE_FUNC_LEQUAL:
      *hardware = LG200_COMPARE_FUNCTION_LESS_OR_EQUAL;
      return true;
   case PIPE_FUNC_GREATER:
      *hardware = LG200_COMPARE_FUNCTION_GREATER;
      return true;
   case PIPE_FUNC_NOTEQUAL:
      *hardware = LG200_COMPARE_FUNCTION_NOT_EQUAL;
      return true;
   case PIPE_FUNC_GEQUAL:
      *hardware = LG200_COMPARE_FUNCTION_GREATER_OR_EQUAL;
      return true;
   case PIPE_FUNC_ALWAYS:
      *hardware = LG200_COMPARE_FUNCTION_ALWAYS;
      return true;
   }
   return false;
}

static void *
loong_create_sampler_state(struct pipe_context *pctx,
                           const struct pipe_sampler_state *state)
{
   if (!state ||
       (state->compare_mode != PIPE_TEX_COMPARE_NONE &&
        state->compare_mode != PIPE_TEX_COMPARE_R_TO_TEXTURE) ||
       state->max_anisotropy > 16 ||
       state->min_mip_filter > PIPE_TEX_MIPFILTER_NONE ||
       /* An integer border colour (glTexParameterIiv/Iuiv on an integer
        * texture) is carried in the same pipe_color_union, in .i/.ui rather
        * than .f; loong_pack_border_entry hands the union to
        * util_format_write_4, which dispatches to pack_rgba_uint/sint for a
        * pure integer view format and reads those members.  Rejecting the
        * sampler here would drop the draw and leave every integer border texel
        * reading zero. */
       state->reduction_mode != PIPE_TEX_REDUCTION_WEIGHTED_AVERAGE ||
       !isfinite(state->lod_bias) || !isfinite(state->min_lod) ||
       !isfinite(state->max_lod))
      return NULL;
   /* Do NOT reject min_lod > max_lod.  Mesa's state tracker clamps the Gallium
    * min_lod to >= 0 but passes a negative TEXTURE_MAX_LOD through unchanged
    * (samplerobj.c: "Gallium doesn't allow negative numbers" for MIN_LOD,
    * while MAX_LOD keeps its signed value).  GL allows exactly that
    * combination - dEQP drives MIN_LOD at its -1000 default and MAX_LOD over
    * {..., -2.0, -1000.0} - and the effective clamp is clamp(lod, min_lod,
    * max_lod), which for max < min pins the level to min_lod (the base level).
    * The window is normalised before packing (max_lod = MAX2(max_lod, min_lod)
    * below), which is the same result. */
   if (state->compare_mode == PIPE_TEX_COMPARE_R_TO_TEXTURE) {
      uint8_t compare_function;
      if (!loong_sampler_compare_function(state->compare_func,
                                          &compare_function))
         return NULL;
   }

   const unsigned wraps[] = {state->wrap_s, state->wrap_t, state->wrap_r};
   for (unsigned i = 0; i < ARRAY_SIZE(wraps); ++i) {
      switch (wraps[i]) {
      case PIPE_TEX_WRAP_REPEAT:
      case PIPE_TEX_WRAP_CLAMP:
      case PIPE_TEX_WRAP_MIRROR_REPEAT:
      case PIPE_TEX_WRAP_MIRROR_CLAMP:
      case PIPE_TEX_WRAP_CLAMP_TO_EDGE:
      case PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE:
      case PIPE_TEX_WRAP_CLAMP_TO_BORDER:
      case PIPE_TEX_WRAP_MIRROR_CLAMP_TO_BORDER:
         break;
      default:
         return NULL;
      }
   }
   return loong_create_state(state, sizeof(*state));
}

static void
loong_bind_sampler_states(struct pipe_context *pctx, mesa_shader_stage shader,
                          unsigned start, unsigned count, void **states)
{
   if ((shader != MESA_SHADER_FRAGMENT && shader != MESA_SHADER_VERTEX &&
        shader != MESA_SHADER_GEOMETRY) ||
       start > LOONG_MAX_TEXTURE_SAMPLERS ||
       count > LOONG_MAX_TEXTURE_SAMPLERS - start)
      return;

   struct loong_context *ctx = loong_context(pctx);
   loong_state_generation_bump(ctx);
   struct pipe_sampler_state **samplers =
      shader == MESA_SHADER_FRAGMENT
         ? ctx->fs_samplers
         : shader == MESA_SHADER_GEOMETRY ? ctx->gs_samplers : ctx->vs_samplers;
   if (LOONG_DBG(LOONG_DBG_DUMP_VB))
      fprintf(stderr, "loong: bind samplers stage=%u start=%u count=%u\n",
              (unsigned)shader, start, count);
   for (unsigned i = 0; i < count; ++i)
      samplers[start + i] = states ? states[i] : NULL;

   ctx->fs_sampler_count = 0;
   ctx->vs_sampler_count = 0;
   ctx->gs_sampler_count = 0;
   for (unsigned i = 0; i < LOONG_MAX_TEXTURE_SAMPLERS; ++i) {
      if (ctx->fs_samplers[i])
         ctx->fs_sampler_count = i + 1;
      if (ctx->vs_samplers[i])
         ctx->vs_sampler_count = i + 1;
      if (ctx->gs_samplers[i])
         ctx->gs_sampler_count = i + 1;
   }
}

static bool
loong_sampler_view_swizzle_supported(unsigned swizzle)
{
   return swizzle == PIPE_SWIZZLE_X || swizzle == PIPE_SWIZZLE_Y ||
          swizzle == PIPE_SWIZZLE_Z || swizzle == PIPE_SWIZZLE_W ||
          swizzle == PIPE_SWIZZLE_0 || swizzle == PIPE_SWIZZLE_1;
}

static struct pipe_sampler_view *
loong_create_sampler_view(struct pipe_context *pctx,
                          struct pipe_resource *texture,
                          const struct pipe_sampler_view *cso)
{
   struct loong_format_info format;
   const bool valid_3d_level =
      texture && cso && texture->target == PIPE_TEXTURE_3D &&
      cso->u.tex.first_level <= texture->last_level;
   const unsigned first_level_depth =
      valid_3d_level ? u_minify(texture->depth0, cso->u.tex.first_level) : 0;
   const bool full_3d_view =
      valid_3d_level &&
      cso->u.tex.first_layer == 0 &&
      cso->u.tex.last_layer + 1 == first_level_depth;
   const bool array_view =
      texture && cso &&
      (texture->target == PIPE_TEXTURE_1D_ARRAY ||
       texture->target == PIPE_TEXTURE_2D_ARRAY) &&
      cso->u.tex.first_layer <= cso->u.tex.last_layer &&
      cso->u.tex.last_layer < texture->array_size;
   const bool cube_view =
      texture && cso && texture->target == PIPE_TEXTURE_CUBE &&
      cso->u.tex.first_layer == 0 && cso->u.tex.last_layer == 5;
   const bool buffer_view =
      texture && cso && texture->target == PIPE_BUFFER &&
      cso->u.buf.size && cso->u.buf.offset <= texture->width0 &&
      cso->u.buf.size <= texture->width0 - cso->u.buf.offset;
   if (!texture || !cso || cso->target != texture->target ||
       (texture->target != PIPE_TEXTURE_1D &&
        texture->target != PIPE_TEXTURE_2D &&
        texture->target != PIPE_TEXTURE_3D &&
        texture->target != PIPE_TEXTURE_RECT &&
        texture->target != PIPE_TEXTURE_CUBE &&
        texture->target != PIPE_TEXTURE_1D_ARRAY &&
        texture->target != PIPE_TEXTURE_2D_ARRAY &&
        texture->target != PIPE_BUFFER) ||
       (!buffer_view &&
        !loong_resource_view_format_compatible(texture->format, cso->format)) ||
       /* A depth-stencil resource may not carry PIPE_BIND_SAMPLER_VIEW: the
        * window-system depth buffer is created with the depth bind alone
        * (frontends/dri/dri_drawable.c: "XXX sampler?"), yet the blitter
        * samples it through create_sampler_view for every depth readback
        * (st_cb_readpixels.c blit_to_staging).  Rejecting it makes
        * util_blitter_blit dereference the NULL view - the SIGSEGV behind
        * piglit masked-clear / gl30basic / getteximage-formats and the
        * depthstencil-default_fb cluster. */
       (!(texture->bind &
          (PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_DEPTH_STENCIL)) &&
        texture->target != PIPE_BUFFER) ||
       /* A texture buffer may be handed to glTexBuffer[Range] after it was
        * created as an array/uniform buffer: Mesa's buffer object only
        * derives PIPE_BIND_SAMPLER_VIEW from the binding used at
        * glBufferData time, so the flag the driver would otherwise demand is
        * simply absent (piglit arb_texture_buffer_range@ranges-2 binds the
        * TBO as GL_ARRAY_BUFFER first).  PIPE_BUFFER resources are only ever
        * sampled through a buffer view, so accept them here. */
       (!buffer_view && cso->u.tex.first_level > cso->u.tex.last_level) ||
       (!buffer_view && cso->u.tex.last_level > texture->last_level) ||
       (!buffer_view && !full_3d_view && !array_view && !cube_view &&
        (cso->u.tex.first_layer != 0 || cso->u.tex.last_layer != 0)) ||
       (!buffer_view && cso->u.tex.min_lod_clamp != 0.0f) ||
       !loong_resource_get_format_info(cso->format, &format) ||
       !format.sampled ||
       !loong_sampler_view_swizzle_supported(cso->swizzle_r) ||
       !loong_sampler_view_swizzle_supported(cso->swizzle_g) ||
       !loong_sampler_view_swizzle_supported(cso->swizzle_b) ||
       !loong_sampler_view_swizzle_supported(cso->swizzle_a))
      return NULL;

   struct pipe_sampler_view *view = CALLOC_STRUCT(pipe_sampler_view);
   if (!view)
      return NULL;
   *view = *cso;
   pipe_reference(NULL, &texture->reference);
   view->texture = texture;
   view->reference.count = 1;
   view->context = pctx;
   return view;
}

static void
loong_sampler_view_destroy(struct pipe_context *pctx,
                           struct pipe_sampler_view *view)
{
   if (!view)
      return;
   pipe_resource_reference(&view->texture, NULL);
   FREE(view);
}

static void
loong_set_blend_color(struct pipe_context *pctx,
                      const struct pipe_blend_color *color)
{
   if (color) {
   struct loong_context *ctx = loong_context(pctx);
   loong_state_generation_bump(ctx);
      ctx->blend_color = *color;
   }
}

static void
loong_set_stencil_ref(struct pipe_context *pctx,
                      struct pipe_stencil_ref reference)
{
   struct loong_context *ctx = loong_context(pctx);
   loong_state_generation_bump(ctx);
   ctx->stencil_ref = reference;
}

static void
loong_set_sample_mask(struct pipe_context *pctx, unsigned sample_mask)
{
   struct loong_context *ctx = loong_context(pctx);
   loong_state_generation_bump(ctx);
   ctx->sample_mask = sample_mask;
}

/* The stipple pattern texture is indexed by gl_FragCoord.  The pipeline leaves
 * "Flip Coordinate Y" clear, so the shader's fragment coordinate is GL's
 * lower-left convention for window and FBO draws alike (the state tracker's
 * wpos y-transform covers the window).  The pattern therefore uploads in its
 * natural bottom-up row order; a row rotation would make the fragment stage
 * index the pattern mirrored. */
void
loong_stipple_update(struct loong_context *ctx, struct pipe_context *pctx)
{
   if (!ctx->polygon_stipple_texture)
      return;

   /* The pattern texture is only sampled while POLYGON_STIPPLE is enabled, so
    * the upload waits until then.  Uploading eagerly makes every viewport flip
    * that accompanies a blitter state restore map the texture, and every CPU
    * map drains the whole in-flight batch (loong_batch_wait_all) - a full GPU
    * sync per clear on the present path. */
   if (!ctx->stipple_dirty)
      return;
   if (!ctx->rasterizer || !ctx->rasterizer->poly_stipple_enable)
      return;
   ctx->stipple_dirty = false;

   util_pstipple_update_stipple_texture(pctx, ctx->polygon_stipple_texture,
                                        ctx->polygon_stipple.stipple);
}

static void
loong_set_polygon_stipple(struct pipe_context *pctx,
                          const struct pipe_poly_stipple *stipple)
{
   if (!stipple)
      return;

   struct loong_context *ctx = loong_context(pctx);
   loong_state_generation_bump(ctx);
   ctx->polygon_stipple = *stipple;
   if (ctx->polygon_stipple_texture) {
      ctx->stipple_dirty = true;
      loong_stipple_update(ctx, pctx);
      return;
   }

   ctx->polygon_stipple_texture =
      util_pstipple_create_stipple_texture(pctx, stipple->stipple);
   if (ctx->polygon_stipple_texture) {
      ctx->polygon_stipple_view = util_pstipple_create_sampler_view(
         pctx, ctx->polygon_stipple_texture);
      ctx->polygon_stipple_sampler = util_pstipple_create_sampler(pctx);
      loong_stipple_update(ctx, pctx);
   }
   if (!ctx->polygon_stipple_texture || !ctx->polygon_stipple_view ||
       !ctx->polygon_stipple_sampler) {
      if (ctx->polygon_stipple_sampler)
         pctx->delete_sampler_state(pctx, ctx->polygon_stipple_sampler);
      pipe_sampler_view_reference(&ctx->polygon_stipple_view, NULL);
      pipe_resource_reference(&ctx->polygon_stipple_texture, NULL);
      ctx->polygon_stipple_sampler = NULL;
   }
}

static void
loong_set_sampler_views(struct pipe_context *pctx, mesa_shader_stage shader,
                        unsigned start, unsigned count,
                        unsigned unbind_num_trailing_slots,
                        struct pipe_sampler_view **views)
{
   if ((shader != MESA_SHADER_FRAGMENT && shader != MESA_SHADER_VERTEX &&
        shader != MESA_SHADER_GEOMETRY) ||
       start > LOONG_MAX_TEXTURE_SAMPLERS ||
       count > LOONG_MAX_TEXTURE_SAMPLERS - start)
      return;

   struct loong_context *ctx = loong_context(pctx);
   loong_state_generation_bump(ctx);
   struct pipe_sampler_view **sampler_views =
      shader == MESA_SHADER_FRAGMENT
         ? ctx->fs_sampler_views
         : shader == MESA_SHADER_GEOMETRY ? ctx->gs_sampler_views
                                          : ctx->vs_sampler_views;
   if (LOONG_DBG(LOONG_DBG_DUMP_VB)) {
      fprintf(stderr, "loong: set views stage=%u start=%u count=%u unbind=%u\n",
              (unsigned)shader, start, count, unbind_num_trailing_slots);
      for (unsigned i = 0; i < count; ++i) {
         const struct pipe_sampler_view *v = views ? views[i] : NULL;
         if (v)
            fprintf(stderr,
                    "  view[%u] target=%u tex=%p fmt=%s tex_target=%u first=%u last=%u level=%u\n",
                    i, v->target, (void *)v->texture,
                    util_format_short_name(v->format),
                    v->texture ? v->texture->target : 0,
                    v->u.tex.first_layer, v->u.tex.last_layer,
                    v->u.tex.first_level);
      }
   }
   for (unsigned i = 0; i < count; ++i) {
      pipe_sampler_view_reference(&sampler_views[start + i],
                                  views ? views[i] : NULL);
   }

   const unsigned trailing_start = start + count;
   unsigned trailing_end = trailing_start + unbind_num_trailing_slots;
   if (trailing_end < trailing_start ||
       trailing_end > LOONG_MAX_TEXTURE_SAMPLERS)
      trailing_end = LOONG_MAX_TEXTURE_SAMPLERS;
   for (unsigned i = trailing_start; i < trailing_end; ++i)
      pipe_sampler_view_reference(&sampler_views[i], NULL);

   ctx->fs_sampler_view_count = 0;
   for (unsigned i = 0; i < LOONG_MAX_TEXTURE_SAMPLERS; ++i) {
      if (ctx->fs_sampler_views[i])
         ctx->fs_sampler_view_count = i + 1;
      if (ctx->gs_sampler_views[i])
         ctx->gs_sampler_view_count = i + 1;
   }
}

static void *
loong_create_vertex_elements_state(struct pipe_context *pctx,
                                   unsigned count,
                                   const struct pipe_vertex_element *elements)
{
   if (!elements || !count || count > LOONG_MAX_VERTEX_ELEMENTS)
      return NULL;

   struct loong_vertex_elements *state =
      CALLOC_STRUCT(loong_vertex_elements);
   if (!state)
      return NULL;

   for (unsigned i = 0; i < count; ++i) {
      if (elements[i].vertex_buffer_index >= LOONG_MAX_VERTEX_BUFFERS ||
          elements[i].dual_slot ||
          !loong_vertex_element_format_supported(elements[i].src_format)) {
         if (LOONG_DBG(LOONG_DBG_DUMP_VB))
            fprintf(stderr, "loong: velem reject i=%u fmt=%s buf=%u div=%u\n",
                    i, util_format_short_name(elements[i].src_format),
                    elements[i].vertex_buffer_index,
                    elements[i].instance_divisor);
         FREE(state);
         return NULL;
      }
   }

   state->count = count;
   memcpy(state->elements, elements, count * sizeof(*elements));
   return state;
}

/* Digest of the four bound state objects.  Called by the bind setters, so the
 * draw path can mix one word instead of hashing ~600 bytes of CSO per draw. */
void
loong_state_cso_digest_update(struct loong_context *ctx)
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
   for (unsigned i = 0; i < ARRAY_SIZE(objects); ++i) {
      const uint8_t *b = (const uint8_t *)objects[i];
      size_t j = 0;
      for (; j + sizeof(uint64_t) <= sizes[i]; j += sizeof(uint64_t)) {
         uint64_t word;
         memcpy(&word, b + j, sizeof(word));
         h = (h ^ word) * UINT64_C(0x100000001b3);
      }
      for (; j < sizes[i]; ++j)
         h = (h ^ b[j]) * UINT64_C(0x100000001b3);
   }
   ctx->cso_digest = h ? h : 1;
}

static void
loong_bind_vertex_elements_state(struct pipe_context *pctx, void *state)
{
   struct loong_context *ctx = loong_context(pctx);
   if (ctx->vertex_elements == state)
      return;
   loong_state_generation_bump(ctx);
   ctx->vertex_elements = state;
   loong_state_cso_digest_update(ctx);
}

static void
loong_set_vertex_buffers(struct pipe_context *pctx, unsigned count,
                         const struct pipe_vertex_buffer *buffers)
{
   struct loong_context *ctx = loong_context(pctx);
   /* The fetch descriptor is emitted into each argument block. Its
    * address is also part of the residency signature. Only the vertex
    * elements affect shader selection and the fixed state block. */
   loong_state_generation_bump_constants(ctx);

   if (count > LOONG_MAX_VERTEX_BUFFERS) {
      util_set_vertex_buffers_count(ctx->vertex_buffers,
                                    &ctx->vertex_buffer_count, NULL, 0);
      return;
   }
   util_set_vertex_buffers_count(ctx->vertex_buffers,
                                 &ctx->vertex_buffer_count, buffers, count);
}

static void
loong_set_viewport_states(struct pipe_context *pctx, unsigned start_slot,
                          unsigned count,
                          const struct pipe_viewport_state *states)
{
   struct loong_context *ctx = loong_context(pctx);
   loong_state_generation_bump(ctx);

   if (start_slot != 0 || count != 1 || !states) {
      ctx->viewport_valid = false;
      return;
   }
   ctx->viewport = states[0];
   ctx->viewport_valid = true;
   if (ctx->polygon_stipple_texture)
      loong_stipple_update(ctx, pctx);
}

static void
loong_set_scissor_states(struct pipe_context *pctx, unsigned start_slot,
                         unsigned count,
                         const struct pipe_scissor_state *states)
{
   struct loong_context *ctx = loong_context(pctx);
   loong_state_generation_bump(ctx);

   if (start_slot != 0 || count != 1 || !states) {
      ctx->scissor_valid = false;
      return;
   }
   ctx->scissor = states[0];
   ctx->scissor_valid = true;
}

static void
loong_dump_constant_snapshot(struct loong_context *ctx, mesa_shader_stage stage)
{
   if (!LOONG_DBG(LOONG_DBG_DUMP_CONSTS)) return;
   const unsigned size = ctx->constant_data_size[stage];
   fprintf(stderr, "loong: consts stage=%u size=%u snapshot:\n", stage, size);
   for (unsigned i = 0; i + sizeof(uint32_t) <= size; i += sizeof(uint32_t)) {
      uint32_t word;
      memcpy(&word, ctx->constant_data[stage] + i, sizeof(word));
      fprintf(stderr, "  [%3u] %08x\n", i, word);
   }
}

bool
loong_refresh_constant_buffers(struct loong_context *ctx)
{
   if (!loong_uploads_end(ctx)) return false;
   static const mesa_shader_stage stages[] = {
      MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT, MESA_SHADER_GEOMETRY,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(stages); i++) {
      mesa_shader_stage stage = stages[i];
      const struct pipe_constant_buffer *buffer = &ctx->constant_buffers[stage][0];
      if (!buffer->buffer || buffer->user_buffer || !buffer->buffer_size) continue;
      struct loong_resource *resource = loong_resource(buffer->buffer);
      const unsigned size = buffer->buffer_size;
      const unsigned limit = stage == MESA_SHADER_GEOMETRY ? LOONG_MAX_GS_CONSTANT_DATA
         : stage == MESA_SHADER_FRAGMENT ? LOONG_MAX_FS_CONSTANT_DATA
                                        : LOONG_MAX_VS_CONSTANT_DATA;
      if (buffer->buffer->target != PIPE_BUFFER || size > limit ||
          buffer->buffer_offset > resource->base.width0 ||
          size > resource->base.width0 - buffer->buffer_offset ||
          resource->offset > resource->alloc_size ||
          buffer->buffer_offset > resource->alloc_size - resource->offset ||
          size > resource->alloc_size - resource->offset - buffer->buffer_offset) {
         loong_context_latch_error(ctx, -EINVAL, "constant snapshot range");
         return false;
      }
      if (!loong_batch_sync_bo_for_cpu_access(ctx, resource->bo, LOONG_CPU_ACCESS_READ))
         return false;
      struct loong_cpu_map map;
      if (!loong_cpu_map_begin(ctx, resource, LOONG_CPU_READ, &map)) return false;
      const uint8_t *data = (const uint8_t *)map.ptr + resource->offset + buffer->buffer_offset;
      bool changed = size != ctx->constant_data_size[stage] ||
                     memcmp(ctx->constant_data[stage], data, size);
      if (changed) memcpy(ctx->constant_data[stage], data, size);
      if (!loong_cpu_map_end(ctx, &map)) {
         ctx->constant_data_size[stage] = 0;
         return false;
      }
      ctx->constant_data_size[stage] = size;
      if (changed) loong_state_generation_bump_constants(ctx);
      loong_dump_constant_snapshot(ctx, stage);
   }
   return true;
}

static void
loong_set_constant_buffer(struct pipe_context *pctx, mesa_shader_stage shader,
                          unsigned index,
                          const struct pipe_constant_buffer *buffer)
{
   struct loong_context *ctx = loong_context(pctx);
   /* Uniform data only: the draw state object does not carry it. */
   loong_state_generation_bump_constants(ctx);

   if ((shader != MESA_SHADER_VERTEX && shader != MESA_SHADER_FRAGMENT &&
        shader != MESA_SHADER_GEOMETRY) ||
       index >= LOONG_MAX_CONSTANT_BUFFERS)
      return;

   /* Mirror the binding for the blitter's clear-pass save/restore. */
   pipe_resource_reference(&ctx->constant_buffers[shader][index].buffer,
                           buffer ? buffer->buffer : NULL);
   if (buffer)
      ctx->constant_buffers[shader][index] = *buffer;
   else
      memset(&ctx->constant_buffers[shader][index], 0,
             sizeof(ctx->constant_buffers[shader][index]));

   if (index == 0) {
      ctx->constant_data_size[shader] = 0;
      const unsigned limit = shader == MESA_SHADER_VERTEX
                                ? LOONG_MAX_VS_CONSTANT_DATA
                                : shader == MESA_SHADER_GEOMETRY
                                   ? LOONG_MAX_GS_CONSTANT_DATA
                                   : LOONG_MAX_FS_CONSTANT_DATA;
      if (!buffer || !buffer->buffer_size ||
          buffer->buffer_size > limit)
         return;

      if (buffer->user_buffer) {
         memcpy(ctx->constant_data[shader], buffer->user_buffer,
                buffer->buffer_size);
         ctx->constant_data_size[shader] = buffer->buffer_size;
         loong_dump_constant_snapshot(ctx, shader);
         return;
      }
      if (!buffer->buffer ||
          buffer->buffer_offset > buffer->buffer->width0 ||
          buffer->buffer_size >
             buffer->buffer->width0 - buffer->buffer_offset)
         return;

      /* Resource storage can change after this binding call. Snapshot it
       * at draw time after producer ordering and CPU cache ownership. */
      return;
   }

   /* UBO slots 1..12 stay resource-backed: the state packer writes a
    * descriptor directly at the buffer's GPU address (16 KiB maximum per
    * block, no copy). */
   struct loong_ubo_binding *binding =
      &ctx->ubo_bindings[shader][index - 1];
   pipe_resource_reference(&binding->buffer, NULL);
   binding->offset = 0;
   binding->size = 0;
   if (!buffer || !buffer->buffer_size || buffer->user_buffer)
      return;
   if (!buffer->buffer || buffer->buffer->target != PIPE_BUFFER ||
       buffer->buffer_offset > buffer->buffer->width0 ||
       buffer->buffer_size >
          buffer->buffer->width0 - buffer->buffer_offset)
      return;

   pipe_resource_reference(&binding->buffer, buffer->buffer);
   binding->offset = buffer->buffer_offset;
   binding->size = buffer->buffer_size;
}

static void
loong_set_shader_buffers(struct pipe_context *pctx, mesa_shader_stage shader,
                         unsigned start_slot, unsigned count,
                         const struct pipe_shader_buffer *buffers,
                         unsigned writable_bitmask)
{
   struct loong_context *ctx = loong_context(pctx);
   loong_state_generation_bump(ctx);
   (void)writable_bitmask;
   /* Storage blocks are carried per stage; the compiler hydrates each stage
    * from its own descriptor table.  Compute stays unsupported. */
   if ((shader != MESA_SHADER_FRAGMENT && shader != MESA_SHADER_VERTEX &&
        shader != MESA_SHADER_GEOMETRY) ||
       start_slot >= LOONG_MAX_SHADER_BUFFERS)
      return;

   const unsigned end = MIN2(start_slot + count, LOONG_MAX_SHADER_BUFFERS);
   for (unsigned slot = start_slot; slot < end; ++slot) {
      struct loong_ubo_binding *binding = &ctx->ssbo_bindings[shader][slot];
      pipe_resource_reference(&binding->buffer, NULL);
      binding->offset = 0;
      binding->size = 0;
      if (!buffers)
         continue;
      const struct pipe_shader_buffer *buffer = &buffers[slot - start_slot];
      if (!buffer->buffer || buffer->buffer->target != PIPE_BUFFER ||
          (buffer->buffer_offset & 3) ||
          buffer->buffer_offset > buffer->buffer->width0 ||
          buffer->buffer_size >
             buffer->buffer->width0 - buffer->buffer_offset)
         continue;
      pipe_resource_reference(&binding->buffer, buffer->buffer);
      binding->offset = buffer->buffer_offset;
      binding->size = buffer->buffer_size;
   }
}

bool
loong_state_stage_has_ssbo(const struct loong_context *ctx,
                           mesa_shader_stage stage)
{
   if (!ctx || (stage != MESA_SHADER_FRAGMENT &&
                stage != MESA_SHADER_VERTEX &&
                stage != MESA_SHADER_GEOMETRY))
      return false;
   for (unsigned i = 0; i < LOONG_MAX_SHADER_BUFFERS; ++i) {
      if (ctx->ssbo_bindings[stage][i].buffer)
         return true;
   }
   return false;
}

static void
loong_memory_barrier(struct pipe_context *pctx, unsigned flags)
{
   struct loong_context *ctx = loong_context(pctx);
   (void)flags;
   /* Draws are batched and submitted asynchronously, so when the client asks
    * for a barrier the current batch may still hold writes (SSBO/image stores,
    * render-to-texture results) that work enqueued after the barrier must
    * observe.  Ending the batch here makes the barrier a real submission
    * boundary: submissions on one context are chained (each cs_submit depends
    * on the previous fence) and LCO emits its coherence check around every
    * SSBO access, so the pre-barrier stores are ordered ahead of anything
    * submitted later.  Read-side cache invalidation is not exposed by this
    * hardware; the fence chain is the ordering the driver controls. */
   if (loong_batch_has_pending(ctx))
      loong_batch_flush_site(ctx, LOONG_FLUSH_SITE_STATE);
}

bool
loong_state_stage_has_ubo(const struct loong_context *ctx,
                          mesa_shader_stage stage)
{
   if (!ctx || (stage != MESA_SHADER_VERTEX &&
                stage != MESA_SHADER_FRAGMENT &&
                stage != MESA_SHADER_GEOMETRY))
      return false;
   for (unsigned i = 0; i < LOONG_MAX_UBO_BINDINGS; ++i) {
      if (ctx->ubo_bindings[stage][i].buffer)
         return true;
   }
   return false;
}

void
loong_state_init(struct loong_context *ctx)
{
   struct pipe_context *pctx = &ctx->base;

   pctx->create_blend_state = loong_create_blend_state;
   pctx->bind_blend_state = loong_bind_blend_state;
   pctx->delete_blend_state = loong_delete_state;
   pctx->create_sampler_state = loong_create_sampler_state;
   pctx->bind_sampler_states = loong_bind_sampler_states;
   pctx->delete_sampler_state = loong_delete_state;
   pctx->create_rasterizer_state = loong_create_rasterizer_state;
   pctx->bind_rasterizer_state = loong_bind_rasterizer_state;
   pctx->delete_rasterizer_state = loong_delete_state;
   pctx->create_depth_stencil_alpha_state =
      loong_create_depth_stencil_alpha_state;
   pctx->bind_depth_stencil_alpha_state =
      loong_bind_depth_stencil_alpha_state;
   pctx->delete_depth_stencil_alpha_state = loong_delete_state;
   pctx->create_vertex_elements_state = loong_create_vertex_elements_state;
   pctx->bind_vertex_elements_state = loong_bind_vertex_elements_state;
   pctx->delete_vertex_elements_state = loong_delete_state;
   pctx->set_blend_color = loong_set_blend_color;
   pctx->set_stencil_ref = loong_set_stencil_ref;
   pctx->set_sample_mask = loong_set_sample_mask;
   pctx->set_polygon_stipple = loong_set_polygon_stipple;
   pctx->set_vertex_buffers = loong_set_vertex_buffers;
   loong_xfb_init(pctx);
   pctx->set_viewport_states = loong_set_viewport_states;
   pctx->set_scissor_states = loong_set_scissor_states;
   pctx->set_constant_buffer = loong_set_constant_buffer;
   pctx->set_shader_buffers = loong_set_shader_buffers;
   pctx->memory_barrier = loong_memory_barrier;
   pctx->texture_barrier = loong_memory_barrier;
   pctx->create_sampler_view = loong_create_sampler_view;
   pctx->sampler_view_destroy = loong_sampler_view_destroy;
   pctx->set_sampler_views = loong_set_sampler_views;
   pctx->sampler_view_release = u_default_sampler_view_release;
   loong_clear_init(pctx);
}

void
loong_state_fini(struct loong_context *ctx)
{
   if (ctx->polygon_stipple_sampler)
      ctx->base.delete_sampler_state(&ctx->base,
                                     ctx->polygon_stipple_sampler);
   pipe_sampler_view_reference(&ctx->polygon_stipple_view, NULL);
   pipe_resource_reference(&ctx->polygon_stipple_texture, NULL);
   /* All three graphics stages take a view reference in
    * loong_set_sampler_views(); releasing only the fragment stage would leak
    * every bound VS/GS sampler view, and the texture reference it owns. */
   for (unsigned i = 0; i < LOONG_MAX_TEXTURE_SAMPLERS; ++i) {
      pipe_sampler_view_reference(&ctx->fs_sampler_views[i], NULL);
      pipe_sampler_view_reference(&ctx->vs_sampler_views[i], NULL);
      pipe_sampler_view_reference(&ctx->gs_sampler_views[i], NULL);
   }
   ctx->fs_sampler_view_count = 0;
   ctx->gs_sampler_view_count = 0;
   util_set_vertex_buffers_count(ctx->vertex_buffers,
                                 &ctx->vertex_buffer_count, NULL, 0);
   for (unsigned i = 0; i < ctx->so_target_count; ++i)
      pipe_so_target_reference(&ctx->so_targets[i], NULL);
   ctx->so_target_count = 0;
}

