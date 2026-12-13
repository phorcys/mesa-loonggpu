/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Texture-binding batch signature: the per-batch record of which (view,
 * sampler) pairs the accumulated draws consume, and the comparison that
 * decides whether the next draw may append to the same submission.
 *
 * The signature is keyed on the descriptors the compiled stages actually read
 * (texture_sampler_mask), not on the binding table, so a slot no shader reads
 * cannot cut a batch.  Descriptor roots can only be re-read by a preamble and
 * a preamble is only legal at the head of a buffer, so a real change costs one
 * submission boundary - counted as LOONG_CUT_TEXTURE_SIG rather than assumed
 * away. */

#include "loong_batch.h"

#include "loong_context.h"
#include "loong_program.h"

/* Compare this draw's texture binding against the signature recorded for the
 * batch's accumulated texture-sampling draws.
 *
 * The comparison is driven by texture_sampler_mask, i.e. the descriptors the
 * compiled stages actually consume, not by the binding table: a view or
 * sampler bound to a slot no shader reads cannot cut the batch, so an
 * application that leaves spare texture units bound does not pay a submission
 * boundary for them.  Per consumed slot the signature is the (view, sampler)
 * pair that loong_pack_bound_texture() keys every image and sampler descriptor
 * field on.
 *
 * The stored keys are the descriptor-relevant fields of the view and the
 * sampler state, not their pointers: util_blitter creates and destroys a
 * sampler view per blit, so a pointer could dangle, and the allocator reusing
 * a freed view's address could make two different descriptors compare equal.
 * Copies are compared field by field, which also stops a view re-created from
 * the same template from cutting the batch.
 *
 * A view re-created with a template that packs to a byte-identical descriptor
 * still cuts the batch: comparing packed descriptors would mean re-packing on
 * the hot state path.  A cut costs one submission boundary and never
 * describes wrong state. */

#include <string.h>

/* pipe_sampler_state has no refcount, so the signature keeps a by-value copy.
 * Copy field by field into a zeroed destination: the padding is then
 * deterministic, which is what makes the memcmp in the comparison
 * meaningful. */
static void
copy_sampler_state(struct pipe_sampler_state *dst,
                   const struct pipe_sampler_state *src)
{
   memset(dst, 0, sizeof(*dst));
   dst->wrap_s = src->wrap_s;
   dst->wrap_t = src->wrap_t;
   dst->wrap_r = src->wrap_r;
   dst->min_img_filter = src->min_img_filter;
   dst->min_mip_filter = src->min_mip_filter;
   dst->mag_img_filter = src->mag_img_filter;
   dst->compare_mode = src->compare_mode;
   dst->compare_func = src->compare_func;
   dst->unnormalized_coords = src->unnormalized_coords;
   dst->max_anisotropy = src->max_anisotropy;
   dst->seamless_cube_map = src->seamless_cube_map;
   dst->border_color_is_integer = src->border_color_is_integer;
   dst->reduction_mode = src->reduction_mode;
   dst->lod_bias = src->lod_bias;
   dst->min_lod = src->min_lod;
   dst->max_lod = src->max_lod;
   dst->border_color = src->border_color;
   dst->border_color_format = src->border_color_format;
}

/* Copy the fields loong_pack_bound_texture() reads.  The destination is zeroed
 * first so fields the union does not use compare deterministically. */
static void
fill_view_key(struct loong_texture_view_key *key,
              const struct pipe_sampler_view *view)
{
   memset(key, 0, sizeof(*key));
   key->texture = view->texture;
   key->format = view->format;
   key->target = view->target;
   key->astc_decode_format = view->astc_decode_format;
   key->is_tex2d_from_buf = view->is_tex2d_from_buf;
   key->swizzle_r = view->swizzle_r;
   key->swizzle_g = view->swizzle_g;
   key->swizzle_b = view->swizzle_b;
   key->swizzle_a = view->swizzle_a;
   if (view->texture && view->texture->target == PIPE_BUFFER) {
      key->buffer_offset = view->u.buf.offset;
      key->buffer_size = view->u.buf.size;
   } else {
      key->first_layer = view->u.tex.first_layer;
      key->last_layer = view->u.tex.last_layer;
      key->first_level = view->u.tex.first_level;
      key->last_level = view->u.tex.last_level;
      key->min_lod_clamp = view->u.tex.min_lod_clamp;
   }
   if (view->is_tex2d_from_buf)
      key->tex2d_from_buf = view->u.tex2d_from_buf;
}

static bool
view_key_equal(const struct loong_texture_view_key *a,
               const struct loong_texture_view_key *b)
{
   return a->texture == b->texture && a->format == b->format &&
          a->target == b->target &&
          a->astc_decode_format == b->astc_decode_format &&
          a->is_tex2d_from_buf == b->is_tex2d_from_buf &&
          a->swizzle_r == b->swizzle_r && a->swizzle_g == b->swizzle_g &&
          a->swizzle_b == b->swizzle_b && a->swizzle_a == b->swizzle_a &&
          a->first_layer == b->first_layer &&
          a->last_layer == b->last_layer &&
          a->first_level == b->first_level &&
          a->last_level == b->last_level &&
          a->min_lod_clamp == b->min_lod_clamp &&
          a->buffer_offset == b->buffer_offset &&
          a->buffer_size == b->buffer_size &&
          memcmp(&a->tex2d_from_buf, &b->tex2d_from_buf,
                 sizeof(a->tex2d_from_buf)) == 0;
}

bool
loong_batch_texture_binding_matches(struct loong_context *ctx)
{
   /* A meta (blitter) draw has been appended since the signature was recorded:
    * the roots the hardware holds describe that draw's own surfaces, so this
    * draw cannot be a delta behind them whatever it binds. */
   if (ctx->batch_texture_binding_dirty)
      return false;

   /* A draw that samples nothing has no sampler descriptor of its own to
    * rehydrate, so appending it cannot resurrect a stale binding: it must not
    * be treated as a binding change.  Without this a plain draw that follows a
    * textured one in the same batch reads as "wanted != recorded" for every
    * slot and forces a pointless descriptor-root re-read (and, since the
    * mid-batch preamble is illegal, a pointless batch flush). */
   const uint32_t incoming_mask =
      ctx->prepared_fs->texture_sampler_mask |
      (ctx->prepared_vs->binary.info.uses_texture
          ? ctx->prepared_vs->texture_sampler_mask
          : 0) |
      ((ctx->prepared_gs && ctx->prepared_gs->binary.info.uses_texture)
          ? ctx->prepared_gs->texture_sampler_mask
          : 0);
   if (!incoming_mask)
      return true;

   if (!ctx->batch_texture_slot_mask)
      return true; /* first texture draw of the batch */
   bool any = false;
   for (unsigned slot = 0; slot < LOONG_MAX_TEXTURE_BINDINGS; ++slot) {
      const bool fs_wanted =
         ctx->prepared_fs->texture_sampler_mask & (1u << slot);
      const bool vs_wanted =
         ctx->prepared_vs->binary.info.uses_texture &&
         (ctx->prepared_vs->texture_sampler_mask & (1u << slot));
      const bool gs_wanted =
         ctx->prepared_gs && ctx->prepared_gs->binary.info.uses_texture &&
         (ctx->prepared_gs->texture_sampler_mask & (1u << slot));
      const bool wanted = fs_wanted || vs_wanted || gs_wanted;
      const bool recorded = ctx->batch_texture_slot_mask & (1u << slot);
      if (wanted != recorded)
         return false;
      if (!wanted)
         continue;
      any = true;
      const struct pipe_sampler_view *view;
      const struct pipe_sampler_state *sampler;
      const enum mesa_shader_stage stage =
         fs_wanted   ? MESA_SHADER_FRAGMENT
         : vs_wanted ? MESA_SHADER_VERTEX
                     : MESA_SHADER_GEOMETRY;
      if (!loong_program_get_texture_binding(ctx, stage, slot, &view,
                                             &sampler))
         continue;
      struct loong_texture_view_key incoming_view;
      fill_view_key(&incoming_view, view);
      struct pipe_sampler_state incoming;
      if (sampler)
         copy_sampler_state(&incoming, sampler);
      else
         memset(&incoming, 0, sizeof(incoming));
      if (!view_key_equal(&incoming_view, &ctx->batch_texture_views[slot]) ||
          memcmp(&incoming, &ctx->batch_texture_samplers[slot],
                 sizeof(incoming)) != 0)
         return false;
   }
   return any;
}

/* Record this draw's texture binding as the batch's signature. */
void
loong_batch_record_texture_binding(struct loong_context *ctx)
{
   ctx->batch_texture_binding_dirty = false;
   ctx->batch_after_clear = false;
   const uint32_t fs_mask = ctx->prepared_fs->texture_sampler_mask;
   const uint32_t vs_mask =
      ctx->prepared_vs->binary.info.uses_texture
         ? ctx->prepared_vs->texture_sampler_mask
         : 0;
   const uint32_t gs_mask =
      ctx->prepared_gs && ctx->prepared_gs->binary.info.uses_texture
         ? ctx->prepared_gs->texture_sampler_mask
         : 0;
   ctx->batch_texture_slot_mask = fs_mask | vs_mask | gs_mask;
   for (unsigned slot = 0; slot < LOONG_MAX_TEXTURE_BINDINGS; ++slot) {
      if (!(ctx->batch_texture_slot_mask & (1u << slot))) {
         memset(&ctx->batch_texture_views[slot], 0,
                sizeof(ctx->batch_texture_views[slot]));
         memset(&ctx->batch_texture_samplers[slot], 0,
                sizeof(ctx->batch_texture_samplers[slot]));
         continue;
      }
      const enum mesa_shader_stage stage =
         (fs_mask & (1u << slot))   ? MESA_SHADER_FRAGMENT
         : (vs_mask & (1u << slot)) ? MESA_SHADER_VERTEX
                                    : MESA_SHADER_GEOMETRY;
      const struct pipe_sampler_view *view;
      const struct pipe_sampler_state *sampler;
      if (loong_program_get_texture_binding(ctx, stage, slot, &view,
                                            &sampler)) {
         fill_view_key(&ctx->batch_texture_views[slot], view);
         if (sampler)
            copy_sampler_state(&ctx->batch_texture_samplers[slot], sampler);
         else
            memset(&ctx->batch_texture_samplers[slot], 0,
                   sizeof(ctx->batch_texture_samplers[slot]));
      } else {
         memset(&ctx->batch_texture_views[slot], 0,
                sizeof(ctx->batch_texture_views[slot]));
         memset(&ctx->batch_texture_samplers[slot], 0,
                sizeof(ctx->batch_texture_samplers[slot]));
      }
   }
}

void
loong_batch_clear_texture_binding(struct loong_context *ctx)
{
   for (unsigned slot = 0; slot < LOONG_MAX_TEXTURE_BINDINGS; ++slot) {
      memset(&ctx->batch_texture_views[slot], 0,
             sizeof(ctx->batch_texture_views[slot]));
      memset(&ctx->batch_texture_samplers[slot], 0,
             sizeof(ctx->batch_texture_samplers[slot]));
   }
   ctx->batch_texture_slot_mask = 0;
   /* The batch is new (this runs when one is started or ended), so nothing
    * in it has bound anything yet. */
   ctx->batch_texture_binding_dirty = false;
   ctx->batch_after_clear = false;
}
