/**************************************************************************
 *
 * Copyright 2026 Mesa authors
 * All Rights Reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sub license, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice (including the
 * next paragraph) shall be included in all copies or substantial portions
 * of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT.
 * IN NO EVENT SHALL VMWARE AND/OR ITS SUPPLIERS BE LIABLE FOR
 * ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 **************************************************************************/

/**
 * Software texture sampling for the TGSI interpreter used by the draw module.
 *
 * The state tracker runs the vertex shader through the draw module for
 * glRasterPos and for GL_SELECT/GL_FEEDBACK, and it maps the sampler views it
 * needs (draw_set_mapped_texture()). Without a tgsi_sampler the interpreter
 * skips every texture instruction and leaves the destination register
 * untouched, so a shader that fetches a texel produces stale values.
 *
 * This sampler reads the mapped texels directly. It is installed as the
 * default when the driver doesn't provide its own (a driver that has real
 * sampler state, such as softpipe, calls draw_texture_sampler() and replaces
 * it).
 *
 * Filtering is limited on purpose: texel fetch is exact, and sampling rounds
 * to the nearest texel. No mipmap selection, anisotropy or shadow comparison
 * is performed here; those shaders are not what this path exists for.
 */

#include <math.h>
#include <string.h>

#include "pipe/p_context.h"
#include "pipe/p_defines.h"
#include "pipe/p_state.h"
#include "util/format/u_format.h"
#include "util/u_math.h"
#include "util/u_memory.h"

#include "tgsi/tgsi_exec.h"

#include "draw_private.h"

struct draw_tex_sample {
   struct tgsi_sampler base;
   struct draw_context *draw;
   mesa_shader_stage stage;
};

static inline struct draw_tex_sample *
draw_tex_sample_of(struct tgsi_sampler *sampler)
{
   return (struct draw_tex_sample *) sampler;
}

/**
 * Size of a mip level of the mapped texture, in texels.
 */
static void
draw_tex_level_size(const struct draw_mapped_texture *mt, unsigned level,
                    unsigned size[3])
{
   size[0] = u_minify(mt->width0, level);
   size[1] = u_minify(mt->height0, level);
   size[2] = u_minify(mt->depth0, level);
}

/**
 * Number of layers (or faces) of the view at the given level.
 */
static unsigned
draw_view_layers(const struct pipe_sampler_view *view)
{
   switch (view->target) {
   case PIPE_TEXTURE_1D_ARRAY:
   case PIPE_TEXTURE_2D_ARRAY:
   case PIPE_TEXTURE_CUBE:
   case PIPE_TEXTURE_CUBE_ARRAY:
      return view->u.tex.last_layer - view->u.tex.first_layer + 1;
   case PIPE_TEXTURE_3D:
      return u_minify(view->texture->depth0, 0);
   default:
      return 1;
   }
}

/**
 * Translate texture coordinates to a texel address within the mapped image.
 *
 * Returns NULL when the fetch is out of range; the caller then resolves the
 * texel from the sampler state's border colour.
 */
static const uint8_t *
draw_texel_address(struct draw_context *draw,
                   const struct draw_mapped_texture *mt,
                   const struct pipe_sampler_view *view,
                   int x, int y, int z, int level)
{
   const unsigned blocksize = util_format_get_blocksize(view->format);
   unsigned size[3];
   unsigned layer = 0;
   unsigned xx, yy;

   if (!mt->valid || !mt->base)
      return NULL;

   if (view->target == PIPE_BUFFER) {
      if (x < 0 || (uint32_t) x >= mt->width0)
         return NULL;
      return mt->base + (uintptr_t) x * blocksize;
   }

   if (level < (int) mt->first_level || level > (int) mt->last_level)
      return NULL;

   draw_tex_level_size(mt, level, size);

   switch (view->target) {
   case PIPE_TEXTURE_1D:
      xx = x;
      yy = 0;
      break;
   case PIPE_TEXTURE_1D_ARRAY:
      xx = x;
      yy = 0;
      layer = y;
      break;
   case PIPE_TEXTURE_3D:
      xx = x;
      yy = y;
      layer = z;
      break;
   case PIPE_TEXTURE_2D_ARRAY:
   case PIPE_TEXTURE_CUBE:
   case PIPE_TEXTURE_CUBE_ARRAY:
      xx = x;
      yy = y;
      layer = z;
      break;
   default:
      xx = x;
      yy = y;
      break;
   }

   if (xx >= size[0] || yy >= size[1] || layer >= size[2])
      return NULL;

   /* The mapping starts at the view's first layer, so the layer the view
    * covers has to be made relative to it before it indexes img_stride. */
   switch (view->target) {
   case PIPE_TEXTURE_1D_ARRAY:
   case PIPE_TEXTURE_2D_ARRAY:
   case PIPE_TEXTURE_CUBE:
   case PIPE_TEXTURE_CUBE_ARRAY:
      if (layer < view->u.tex.first_layer ||
          layer > view->u.tex.last_layer)
         return NULL;
      layer -= view->u.tex.first_layer;
      break;
   default:
      break;
   }

   return mt->base
        + mt->mip_offset[level]
        + (uintptr_t) layer * mt->img_stride[level]
        + (uintptr_t) yy * mt->row_stride[level]
        + (uintptr_t) xx * blocksize;
}

static void
draw_decode_texel(enum pipe_format format, const uint8_t *src, float out[4])
{
   union {
      float f[4];
      uint32_t u[4];
      int32_t i[4];
   } tmp;
   unsigned c;

   util_format_unpack_rgba(format, &tmp, src, 1);

   if (util_format_is_pure_integer(format)) {
      if (util_format_is_pure_sint(format)) {
         for (c = 0; c < 4; c++)
            out[c] = (float) tmp.i[c];
      } else {
         for (c = 0; c < 4; c++)
            out[c] = (float) tmp.u[c];
      }
   } else {
      for (c = 0; c < 4; c++)
         out[c] = tmp.f[c];
   }
}

static void
draw_tex_border_color(struct draw_context *draw, mesa_shader_stage stage,
                      unsigned sampler_index, float rgba[4])
{
   if (sampler_index < draw->num_samplers[stage] &&
       draw->samplers[stage][sampler_index]) {
      const struct pipe_sampler_state *state = draw->samplers[stage][sampler_index];
      rgba[0] = state->border_color.f[0];
      rgba[1] = state->border_color.f[1];
      rgba[2] = state->border_color.f[2];
      rgba[3] = state->border_color.f[3];
      return;
   }

   rgba[0] = rgba[1] = rgba[2] = 0.0f;
   rgba[3] = 1.0f;
}

static void
draw_tex_sample_clear(float rgba[TGSI_NUM_CHANNELS][TGSI_QUAD_SIZE],
                      unsigned channel, unsigned lane, const float color[4])
{
   rgba[channel][lane] = color[channel];
}

static void
draw_tgsi_get_texel(struct tgsi_sampler *sampler,
                    const unsigned sview_index,
                    const int i[TGSI_QUAD_SIZE],
                    const int j[TGSI_QUAD_SIZE],
                    const int k[TGSI_QUAD_SIZE],
                    const int lod[TGSI_QUAD_SIZE],
                    const int8_t offset[3],
                    float rgba[TGSI_NUM_CHANNELS][TGSI_QUAD_SIZE])
{
   struct draw_tex_sample *ts = draw_tex_sample_of(sampler);
   struct draw_context *draw = ts->draw;
   const struct draw_mapped_texture *mt;
   const struct pipe_sampler_view *view;
   float border[4];
   unsigned lane, c;

   if (sview_index >= PIPE_MAX_SHADER_SAMPLER_VIEWS) {
      for (c = 0; c < TGSI_NUM_CHANNELS; c++)
         for (lane = 0; lane < TGSI_QUAD_SIZE; lane++)
            rgba[c][lane] = 0.0f;
      return;
   }

   view = draw->sampler_views[ts->stage][sview_index];
   mt = &draw->mapped_texture[ts->stage][sview_index];
   draw_tex_border_color(draw, ts->stage, sview_index, border);

   for (lane = 0; lane < TGSI_QUAD_SIZE; lane++) {
      const uint8_t *addr;

      if (!view || !mt->valid) {
         for (c = 0; c < TGSI_NUM_CHANNELS; c++)
            draw_tex_sample_clear(rgba, c, lane, border);
         continue;
      }

      addr = draw_texel_address(draw, mt, view,
                                i[lane] + offset[0],
                                j[lane] + offset[1],
                                k[lane] + offset[2],
                                lod[lane]);
      if (addr) {
         float texel[4];
         draw_decode_texel(view->format, addr, texel);
         for (c = 0; c < TGSI_NUM_CHANNELS; c++)
            rgba[c][lane] = texel[c];
      } else {
         for (c = 0; c < TGSI_NUM_CHANNELS; c++)
            draw_tex_sample_clear(rgba, c, lane, border);
      }
   }
}

static void
draw_tgsi_get_dims(struct tgsi_sampler *sampler,
                   const unsigned sview_index,
                   int level, int dims[4])
{
   struct draw_tex_sample *ts = draw_tex_sample_of(sampler);
   struct draw_context *draw = ts->draw;
   const struct draw_mapped_texture *mt;
   const struct pipe_sampler_view *view;
   unsigned size[3];

   dims[0] = dims[1] = dims[2] = 0;
   dims[3] = 1;

   if (sview_index >= PIPE_MAX_SHADER_SAMPLER_VIEWS)
      return;

   view = draw->sampler_views[ts->stage][sview_index];
   mt = &draw->mapped_texture[ts->stage][sview_index];
   if (!view || !mt->valid)
      return;

   if (view->target == PIPE_BUFFER) {
      dims[0] = mt->width0;
      return;
    }

   level = CLAMP(level, (int) mt->first_level, (int) mt->last_level);
   draw_tex_level_size(mt, level, size);
   dims[0] = size[0];
   dims[1] = view->target == PIPE_TEXTURE_1D ||
             view->target == PIPE_TEXTURE_1D_ARRAY ? 0 : size[1];
   dims[2] = draw_view_layers(view);
   dims[3] = MAX2(view->texture->nr_samples, 1);
}

/**
 * Round a normalized coordinate to a texel index, applying the sampler's
 * address mode.
 */
static int
draw_wrap_coord(enum pipe_tex_wrap mode, float coord, int size, bool *out_of_range)
{
   int i;

   *out_of_range = false;

   if (size <= 0)
      return 0;

   switch (mode) {
   case PIPE_TEX_WRAP_REPEAT:
      coord = coord - floorf(coord);
      i = (int) floorf(coord * size);
      return CLAMP(i, 0, size - 1);
   case PIPE_TEX_WRAP_MIRROR_REPEAT: {
      float t = coord - floorf(coord * 0.5f) * 2.0f;
      if (t > 1.0f)
         t = 2.0f - t;
      i = (int) floorf(t * size);
      return CLAMP(i, 0, size - 1);
   }
   case PIPE_TEX_WRAP_CLAMP_TO_EDGE:
   case PIPE_TEX_WRAP_CLAMP_TO_BORDER:
   case PIPE_TEX_WRAP_CLAMP:
   case PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE:
   case PIPE_TEX_WRAP_MIRROR_CLAMP:
   case PIPE_TEX_WRAP_MIRROR_CLAMP_TO_BORDER:
   default:
      i = (int) floorf(coord * size);
      if (i < 0 || i >= size) {
         *out_of_range = true;
         return CLAMP(i, 0, size - 1);
      }
      return i;
   }
}

static void
draw_tgsi_get_samples(struct tgsi_sampler *sampler,
                      const unsigned sview_index,
                      const unsigned sampler_index,
                      const float s[TGSI_QUAD_SIZE],
                      const float t[TGSI_QUAD_SIZE],
                      const float r[TGSI_QUAD_SIZE],
                      const float c0[TGSI_QUAD_SIZE],
                      const float c1[TGSI_QUAD_SIZE],
                      float derivs[3][2][TGSI_QUAD_SIZE],
                      const int8_t offset[3],
                      enum tgsi_sampler_control control,
                      float rgba[TGSI_NUM_CHANNELS][TGSI_QUAD_SIZE])
{
   struct draw_tex_sample *ts = draw_tex_sample_of(sampler);
   struct draw_context *draw = ts->draw;
   const struct draw_mapped_texture *mt;
   const struct pipe_sampler_view *view;
   const struct pipe_sampler_state *state = NULL;
   float border[4];
   unsigned lane, c;

   if (sview_index >= PIPE_MAX_SHADER_SAMPLER_VIEWS)
      return;

   view = draw->sampler_views[ts->stage][sview_index];
   mt = &draw->mapped_texture[ts->stage][sview_index];
   if (sampler_index < draw->num_samplers[ts->stage])
      state = draw->samplers[ts->stage][sampler_index];

   draw_tex_border_color(draw, ts->stage, sampler_index, border);

   for (lane = 0; lane < TGSI_QUAD_SIZE; lane++) {
      enum pipe_tex_wrap wrap_s, wrap_t, wrap_r;
      const uint8_t *addr;
      unsigned size[3];
      int level = 0;
      int xi, yi, zi;
      bool out_of_range;

      if (!view || !mt->valid) {
         for (c = 0; c < TGSI_NUM_CHANNELS; c++)
            draw_tex_sample_clear(rgba, c, lane, border);
         continue;
      }

      level = CLAMP(mt->first_level, 0, (int) mt->last_level);
      draw_tex_level_size(mt, level, size);

      wrap_s = state ? state->wrap_s : PIPE_TEX_WRAP_REPEAT;
      wrap_t = state ? state->wrap_t : PIPE_TEX_WRAP_REPEAT;
      wrap_r = state ? state->wrap_r : PIPE_TEX_WRAP_REPEAT;

      if (view->target == PIPE_BUFFER) {
         int idx = (int) floorf(s[lane]);
         addr = draw_texel_address(draw, mt, view, idx, 0, 0, 0);
      } else {
         bool oor_s, oor_t, oor_r;

         xi = draw_wrap_coord(wrap_s, s[lane], size[0], &oor_s);
         yi = draw_wrap_coord(wrap_t, t[lane], size[1], &oor_t);
         zi = draw_wrap_coord(wrap_r, r[lane], size[2], &oor_r);

         /* Only the border modes resolve an out-of-range fetch to the border
          * colour; the CLAMP modes clamp to the edge texel. */
         out_of_range =
            (oor_s && wrap_s == PIPE_TEX_WRAP_CLAMP_TO_BORDER) ||
            (oor_t && wrap_t == PIPE_TEX_WRAP_CLAMP_TO_BORDER) ||
            (oor_r && wrap_r == PIPE_TEX_WRAP_CLAMP_TO_BORDER);

         addr = out_of_range ? NULL
                             : draw_texel_address(draw, mt, view, xi, yi, zi, level);
      }

      if (addr) {
         float texel[4];
         draw_decode_texel(view->format, addr, texel);
         for (c = 0; c < TGSI_NUM_CHANNELS; c++)
            rgba[c][lane] = texel[c];
      } else {
         for (c = 0; c < TGSI_NUM_CHANNELS; c++)
            draw_tex_sample_clear(rgba, c, lane, border);
      }
   }
}

static void
draw_tgsi_query_lod(const struct tgsi_sampler *sampler,
                    const unsigned sview_index,
                    const unsigned sampler_index,
                    const float s[TGSI_QUAD_SIZE],
                    const float t[TGSI_QUAD_SIZE],
                    const float p[TGSI_QUAD_SIZE],
                    const float c0[TGSI_QUAD_SIZE],
                    const enum tgsi_sampler_control control,
                    float mipmap[TGSI_QUAD_SIZE],
                    float lod[TGSI_QUAD_SIZE])
{
   unsigned lane;

   for (lane = 0; lane < TGSI_QUAD_SIZE; lane++) {
      mipmap[lane] = 0.0f;
      lod[lane] = 0.0f;
   }
}

struct tgsi_sampler *
draw_create_tex_sample(struct draw_context *draw, mesa_shader_stage stage)
{
   struct draw_tex_sample *ts = CALLOC_STRUCT(draw_tex_sample);

   if (!ts)
      return NULL;

   ts->draw = draw;
   ts->stage = stage;

   ts->base.get_texel = draw_tgsi_get_texel;
   ts->base.get_dims = draw_tgsi_get_dims;
   ts->base.get_samples = draw_tgsi_get_samples;
   ts->base.query_lod = draw_tgsi_query_lod;

   return &ts->base;
}
