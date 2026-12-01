/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Transform feedback: the stream-output target lifecycle (create/destroy/set,
 * with the hardware descriptor's offset folding and the (unsigned)-1 append
 * convention) and the XFB accounting the draw path asks for - is a streamout
 * active, which binary owns the varying strides, how many records one
 * invocation emits, how many vertices complete a primitive.
 *
 * The index expansion stays in the draw path: it allocates uploads whose
 * residency belongs to the draw's submission. */

#include "loong_xfb.h"

#include "loong_batch.h"
#include "loong_context.h"
#include "loong_program.h"
#include "loong_resource.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/u_prim.h"

#include "pipe/p_context.h"

#include <string.h>

/* Streamout record strides belong to the GS binary when a geometry shader
 * owns the transform-feedback varyings; otherwise they belong to the VS
 * shader state. */
bool
loong_gs_streamout_active(const struct loong_context *ctx)
{
   if (ctx->prepared_gs && ctx->prepared_gs->binary.info.uses_xfb)
      return true;
   return loong_program_streamout_active(ctx->gs);
}

/* GL captures one record per vertex of the draw's *complete* primitives: an
 * odd trailing vertex of GL_LINES, or an incomplete GL_TRIANGLES tail, forms
 * no primitive and therefore no record.  The client sizes the feedback buffer
 * for exactly those records plus a guard band, so writing the trailing vertex
 * overruns the buffer. */
unsigned
loong_xfb_complete_vertices(enum mesa_prim mode, uint64_t count)
{
   const unsigned n = (unsigned)MIN2(count, (uint64_t)UINT_MAX);
   switch (mode) {
   case MESA_PRIM_LINES:
      return n - (n % 2);
   case MESA_PRIM_TRIANGLES:
      return n - (n % 3);
   case MESA_PRIM_LINE_STRIP:
      return n > 1 ? (n - 1) * 2 : 0;
   case MESA_PRIM_LINE_LOOP:
      return n > 1 ? n * 2 : 0;
   case MESA_PRIM_TRIANGLE_STRIP:
   case MESA_PRIM_TRIANGLE_FAN:
      return n > 2 ? (n - 2) * 3 : 0;
   default:
      return n;
   }
}

uint16_t
loong_xfb_stride_for_buffer(const struct loong_context *ctx, unsigned buffer)
{
   if (loong_gs_streamout_active(ctx)) {
      if (ctx->prepared_gs && ctx->prepared_gs->binary.info.uses_xfb)
         return ctx->prepared_gs->binary.info.xfb_stride[buffer];
      return loong_program_streamout_stride_for_buffer(ctx->gs, buffer);
   }
   return loong_program_streamout_stride_for_buffer(ctx->vs, buffer);
}

uint16_t
loong_xfb_stride(const struct loong_context *ctx)
{
   return loong_xfb_stride_for_buffer(ctx, 0);
}

/* Records one geometry-shader invocation addresses, as the *compiled*
 * shader lays them out: primitive_id * span + record offset.  A GL
 * transform-feedback geometry emitter assembles its emitted vertices into
 * the output primitives and records those (a 4-vertex triangle_strip is
 * six records), so the host accounting uses the compiler's assembled span;
 * the Vulkan frontend and every non-GS emitter keep the raw per-site
 * layout. */
unsigned
loong_gs_streamout_records(const struct loong_context *ctx)
{
   if (ctx->prepared_gs && ctx->prepared_gs->binary.info.uses_xfb) {
      const struct lco_shader_info *info =
         &ctx->prepared_gs->binary.info;
      if (info->gs_xfb_assembled)
         return info->gs_xfb_record_span;
      return info->gs_emit_sites ? info->gs_emit_sites
                                 : info->gs_output_vertices;
   }
   /* The record budget for a draw is computed before the shader pair is
    * prepared, so on a shader's first draw there is no variant yet: derive
    * the assembled span from the bound NIR (a loop-carried emitter reports
    * zero and keeps the declared-vertex fallback). */
   const unsigned span = loong_program_geometry_xfb_records(ctx->gs);
   if (span)
      return span;
   return loong_program_geometry_streamout_vertices(ctx->gs);
}

/* Whether the record *shape* says a geometry stage owns this feedback draw.
 * Keyed on the raw static emit count, not the assembled span: a shader whose
 * emitted vertices never close a complete output primitive has a zero
 * assembled span but is still the geometry stage that owns the draw's
 * primitive accounting. */
bool
loong_gs_owns_xfb(const struct loong_context *ctx)
{
   /* The compiled GS addresses its transform-feedback records as
    * primitive_id * sites + emit_index, where "sites" is the static
    * EmitVertex count per invocation (the declared max_vertices only
    * when the emit count is not static).  The host-side record
    * accounting must use the same value: the declared max_vertices
    * over-counts the records per input primitive and clips the draw's
    * input primitives too early. */
   if (ctx->prepared_gs && ctx->prepared_gs->binary.info.uses_xfb) {
      const struct lco_shader_info *info =
         &ctx->prepared_gs->binary.info;
      return (info->gs_emit_sites ? info->gs_emit_sites
                                  : info->gs_output_vertices) != 0;
   }
   if (loong_program_geometry_streamout_vertices(ctx->gs))
      return true;
   /* A static GS whose emitted vertices never close a complete output
    * primitive has a zero assembled span and zero declared vertices on the
    * raw path but still owns the draw's primitive accounting. */
   return loong_program_geometry_xfb_records(ctx->gs) != 0;
}

/* Vertices in one output primitive of the geometry shader's declared output
 * topology.  The transform-feedback record budget is clamped to whole
 * primitives: GL drops a partial trailing primitive on buffer overflow. */
unsigned
loong_gs_output_vpp(const struct loong_context *ctx)
{
   enum mesa_prim prim;
   if (ctx->prepared_gs)
      prim = ctx->prepared_gs->binary.info.gs_output_primitive;
   else if (loong_gs_streamout_active(ctx))
      prim = loong_program_geometry_output_primitive(ctx->gs);
   else
      return 3;
   switch (prim) {
   case MESA_PRIM_POINTS:
      return 1;
   case MESA_PRIM_LINES:
   case MESA_PRIM_LINE_STRIP:
   case MESA_PRIM_LINE_LOOP:
      return 2;
   default:
      return 3;
   }
}

static struct pipe_stream_output_target *
loong_create_stream_output_target(struct pipe_context *pctx,
                                  struct pipe_resource *prsc,
                                  unsigned buffer_offset,
                                  unsigned buffer_size)
{
   struct pipe_stream_output_target *target =
      CALLOC_STRUCT(pipe_stream_output_target);
   if (!target)
      return NULL;

   pipe_reference_init(&target->reference, 1);
   pipe_resource_reference(&target->buffer, prsc);
   target->context = pctx;
   target->buffer_offset = buffer_offset;
   target->buffer_size = buffer_size;
   return target;
}

static void
loong_stream_output_target_destroy(struct pipe_context *pctx,
                                   struct pipe_stream_output_target *state)
{
   pipe_resource_reference(&state->buffer, NULL);
   FREE(state);
}

static void
loong_set_stream_output_targets(struct pipe_context *pctx,
                                unsigned num_targets,
                                struct pipe_stream_output_target **targets,
                                const unsigned *offsets,
                                enum mesa_prim output_prim)
{
   struct loong_context *ctx = loong_context(pctx);
   loong_state_generation_bump(ctx);
   unsigned i;
   /* One output buffer: only slot 0 is consumed, extra slots are ignored. */
   unsigned count = MIN2(num_targets, PIPE_MAX_SO_BUFFERS);
   for (i = 0; i < count && i < PIPE_MAX_SO_BUFFERS; ++i) {
      pipe_so_target_reference(&ctx->so_targets[i], targets[i]);
      /* The hardware descriptor packs the whole target size; the offset
       * folds into the base address (no per-draw offset word exists in
       * the slot-2 descriptor contract).  pipe's convention is that
       * (unsigned)-1 means "append" - keep the current offset (llvmpipe
       * lp_state_so.c does exactly this).  util_blitter uses it when it
       * restores the stream-out targets after a blit or a clear, so
       * (unsigned)-1 must not be folded into the descriptor address: the
       * pack fails and every XFB store of the following draw is dropped. */
      if (offsets && offsets[i] && offsets[i] != (unsigned)-1)
         ctx->so_targets[i]->buffer_offset = offsets[i];
   }
   for (; i < ctx->so_target_count; ++i)
      pipe_so_target_reference(&ctx->so_targets[i], NULL);
   ctx->so_target_count = count;
   ctx->so_dirty = true;
}


/* Register the stream-output target callbacks. */
void
loong_xfb_init(struct pipe_context *pctx)
{
   pctx->create_stream_output_target = loong_create_stream_output_target;
   pctx->stream_output_target_destroy = loong_stream_output_target_destroy;
   pctx->set_stream_output_targets = loong_set_stream_output_targets;
}
