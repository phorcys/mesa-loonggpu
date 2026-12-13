/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "loong_program.h"
#include "loong_batch.h"
#include "loong_shader_cache.h"
#include "loong_debug.h"

#include "loong_context.h"
#include "loong_descriptor.h"
#include "loong_resource.h"
#include "loong_screen.h"
#include "loonggpu/common/loong_shader_abi.h"
#include "loonggpu/compiler/lco_abi.h"
#include "loonggpu/compiler/lco_flags.h"
#include "loonggpu/compiler/lco_streamout.h"
#include "loonggpu/compiler/instruction_selection/lco_instruction_selection.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_xfb_info.h"
#include "nir/tgsi_to_nir.h"
#include "pipe/p_state.h"
#include "util/os_misc.h"
#include "util/os_time.h"
#include "util/ralloc.h"
#include "util/u_memory.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>

struct loong_shader_state {
   struct loong_screen *screen;
   mesa_shader_stage stage;
   nir_shader *nir;
   enum loong_rect_shader rect;
   struct loong_shader_variant *variants;
   /* Cached per-shader NIR walk results: the draw loop recomputed the
    * varying-IO mask (a full instruction walk) and the dual-source-blend
    * scan on every draw; the NIR is immutable once bound, so both are
    * latched here on first use. */
   struct lco_varying_masks varying_masks;
   bool varying_masks_valid;
   bool uses_dual_source_blend;
   bool fs_outputs_valid;
   bool writes_color;
   /* Texture units the shader reads with an explicit LOD (textureLod).
    * The sampler-state LOD fold only keys these units, so state changes
    * on other units cannot force a variant recompile. */
   uint32_t explicit_lod_mask;
   uint32_t projected_sample_mask;
   uint32_t implicit_gradient_mask;
   bool lod_masks_valid;
   /* G2-13: digest of the *unmodified* program NIR, part of the persistent
    * variant cache key.  Latched on the first variant miss: nir_serialize plus
    * blake3 over it is a per-program cost, not a per-draw one. */
   uint8_t nir_digest[32];
   bool nir_digest_valid;
   /* Doc 74 C.3.2: the lazily compiled streamout kernel (memory-payload
    * SS program) plus its upload.  Only vertex states with a streamout
    * output list ever populate these. */
   struct lco_binary ss_binary;
   struct loong_shader_upload ss_upload;
   bool ss_ready;
   bool ss_failed;
   /* G2-13 measurement (see loong_program.h for the field contract).  Kept in
    * the state, not in loong_stats: the lookup happens before any context is
    * involved and has to survive across draws of one shader state. */
   struct loong_shader_variant_stats variant_stats;
};

bool
loong_program_can_follow_clear(const struct loong_shader_state *shader)
{
   if (!shader || !shader->nir)
      return false;

   const struct shader_info *info = &shader->nir->info;
   return !info->uses_bindless && !info->num_images && !info->num_ssbos &&
          !info->num_abos && !BITSET_COUNT(info->images_used) &&
          !BITSET_COUNT(info->textures_used) && !BITSET_COUNT(info->samplers_used);
}

bool
loong_fragment_can_skip(const struct loong_shader_state *shader)
{
   if (!shader || !shader->nir || shader->stage != MESA_SHADER_FRAGMENT)
      return false;

   const struct shader_info *info = &shader->nir->info;
   return !info->writes_memory && !info->uses_memory_barrier &&
          !info->uses_bindless && !info->num_images && !info->num_ssbos &&
          !info->num_abos && !BITSET_COUNT(info->images_used);
}

static bool
loong_drop_color_store(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   const unsigned loc = nir_intrinsic_io_semantics(intr).location;
   if (loc != FRAG_RESULT_COLOR &&
       (loc < FRAG_RESULT_DATA0 || loc > FRAG_RESULT_DATA7))
      return false;

   nir_instr_remove(&intr->instr);
   return true;
}

struct loong_texture_lowering {
   bool failed;
   bool collect_only;
   unsigned binding_limit;
   uint32_t texture_sampler_mask;
   uint32_t texture_buffer_mask;
   char error[160];
};

static void
loong_set_error(char *error, size_t error_size, const char *message)
{
   if (error && error_size)
      snprintf(error, error_size, "%s", message);
}

static bool
loong_lower_texture(nir_builder *b, nir_tex_instr *tex, void *data)
{
   struct loong_texture_lowering *ctx = data;
   if (ctx->failed)
      return false;

   if (tex->texture_index >= ctx->binding_limit ||
       tex->sampler_index >= ctx->binding_limit ||
       tex->texture_index != tex->sampler_index ||
       nir_tex_instr_src_index(tex, nir_tex_src_texture_deref) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_texture_offset) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_offset) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0) {
      snprintf(ctx->error, sizeof(ctx->error),
               "texture operation exceeds the available static binding range");
      ctx->failed = true;
      return false;
   }

   if (ctx->collect_only) {
      ctx->texture_sampler_mask |= 1u << tex->texture_index;
      /* Texel-buffer samplers are read through the slot's buffer
       * descriptor, not the image descriptor: remember the units so the
       * draw path can hand an unbound one a buffer-shaped zeroed
       * descriptor instead of the 1x1 image fallback. */
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF)
         ctx->texture_buffer_mask |= 1u << tex->texture_index;
      return false;
   }

   unsigned physical_slot = 0;
   for (unsigned i = 0; i < tex->texture_index; ++i) {
      if (ctx->texture_sampler_mask & (1u << i))
         physical_slot++;
   }
   b->cursor = nir_before_instr(&tex->instr);
   nir_tex_instr_add_src(
      tex, nir_tex_src_texture_handle,
      nir_imm_int(b, physical_slot * LOONG_DESCRIPTOR_SLOT_SIZE));
   if (tex->op != nir_texop_txf && tex->op != nir_texop_txf_ms) {
      nir_tex_instr_add_src(
         tex, nir_tex_src_sampler_handle,
         nir_imm_int(b, physical_slot * LOONG_DESCRIPTOR_SLOT_SIZE));
   }
   return true;
}

static bool
loong_collect_texture_mask(nir_shader *nir, unsigned binding_limit,
                           uint32_t *texture_sampler_mask,
                           uint32_t *texture_buffer_mask, char *error,
                           size_t error_size)
{
   struct loong_texture_lowering ctx = {
      .collect_only = true,
      .binding_limit = binding_limit,
   };
   nir_shader_tex_pass(nir, loong_lower_texture, nir_metadata_control_flow,
                       &ctx);
   if (ctx.failed) {
      loong_set_error(error, error_size, ctx.error);
      return false;
   }

   *texture_sampler_mask = ctx.texture_sampler_mask;
   if (texture_buffer_mask)
      *texture_buffer_mask = ctx.texture_buffer_mask;
   return true;
}

static bool
loong_lower_texture_descriptors(nir_shader *nir, unsigned binding_limit,
                                uint32_t *texture_sampler_mask,
                                uint32_t *texture_buffer_mask, char *error,
                                size_t error_size)
{
   if (!loong_collect_texture_mask(nir, binding_limit, texture_sampler_mask,
                                   texture_buffer_mask, error, error_size))
      return false;

   struct loong_texture_lowering ctx = {
      .binding_limit = binding_limit,
      .texture_sampler_mask = *texture_sampler_mask,
   };
   ctx.collect_only = false;
   nir_shader_tex_pass(nir, loong_lower_texture, nir_metadata_control_flow,
                       &ctx);
   if (ctx.failed) {
      loong_set_error(error, error_size, ctx.error);
      return false;
   }
   return true;
}

static nir_cursor
loong_polygon_stipple_cursor(nir_function_impl *impl)
{
   /* Unlike ACO, LCO cannot yet reopen a separate helper mask after a
    * terminate.  Keep all existing texture and derivative instructions
    * before the stipple kill, but still kill before the first export. */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_op op =
            nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_terminate ||
             op == nir_intrinsic_terminate_if ||
             op == nir_intrinsic_store_output)
            return nir_before_instr(instr);
      }
   }
   return nir_after_impl(impl);
}

static bool
loong_lower_polygon_stipple(nir_shader *nir, unsigned sampler)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl || nir->info.stage != MESA_SHADER_FRAGMENT)
      return false;

   nir_builder b = nir_builder_create(impl);
   b.cursor = loong_polygon_stipple_cursor(impl);
   nir_def *coord = nir_fmul(
      &b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2),
      nir_imm_vec2(&b, 1.0f / 32.0f, 1.0f / 32.0f));
   nir_tex_instr *tex = nir_tex_instr_create(nir, 1);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->texture_index = sampler;
   tex->sampler_index = sampler;
   tex->can_speculate = true;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_terminate_if(&b, nir_fneu_imm(&b, nir_channel(&b, &tex->def, 3),
                                     0.0f));
   BITSET_SET(nir->info.textures_used, sampler);
   BITSET_SET(nir->info.samplers_used, sampler);
   nir->info.fs.uses_discard = true;
   nir_progress(true, impl, nir_metadata_none);
   return true;
}

/* ---------------------------------------------------------------- line
 * stipple emulation.  The rasterizer walks the programmed 16-bit pattern one
 * bit per fragment and ignores Line Raster.Stipple Factor, so a factor above
 * 1 cannot come from the pattern walk.  For smooth line primitives the driver
 * computes the stipple in the fragment shader instead: the vertex stage
 * exports the segment start in window coordinates as a flat varying and the
 * fragment stage box-filters the pattern over the fragment's along-line
 * interval, which also reproduces the reference implementation's fractional
 * pattern edges.  Both stages carry the same injected slot.
 */

/* The vertex stage writes gl_Position through a store_output. */
static nir_instr *
loong_vs_position_store(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_output)
               continue;
            if (nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_POS)
               continue;
            return instr;
         }
      }
   }
   return NULL;
}

/* GL allows a vertex shader that never writes gl_Position: rasterization
 * still runs with an undefined position.  The LG200 rasterizer needs a
 * position in the stage payload, so seed a constant one when the shader
 * omits the store; the rasterized result is undefined by spec either way. */
static void
loong_inject_missing_vertex_position(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_VERTEX ||
       (nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_POS)) ||
       loong_vs_position_store(nir))
      return;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return;
   nir_builder b = nir_builder_create(impl);
   b.cursor = nir_before_cf_list(&impl->body);
   nir_store_output(&b, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f),
                    nir_imm_int(&b, 0),
                    .io_semantics.location = VARYING_SLOT_POS,
                    .io_semantics.num_slots = 1);
   nir->info.outputs_written |= BITFIELD64_BIT(VARYING_SLOT_POS);
   nir_progress(true, impl, nir_metadata_none);
}

static void
loong_inject_xfb_capture(nir_shader *nir, unsigned slot)
{
   /* Capture the injected varying through transform feedback: the measure
    * pass runs the application's draw with the window position exported and
    * reads the per-vertex values back on the CPU. */
   nir_xfb_info *xfb = rzalloc_size(nir, sizeof(nir_xfb_info) +
                                        sizeof(nir_xfb_output_info));
   xfb->buffers[0].stride = 8;
   xfb->buffers_written = 1;
   xfb->streams_written = 1;
   xfb->output_count = 1;
   xfb->outputs[0].buffer = 0;
   xfb->outputs[0].offset = 0;
   xfb->outputs[0].location = (uint8_t) slot;
   xfb->outputs[0].component_mask = 0x3;
   xfb->outputs[0].component_offset = 0;
   nir->xfb_info = xfb;
}

static bool
loong_inject_stipple_start(nir_shader *nir, unsigned slot,
                           const float half[2], const float center[2],
                           bool flip_y, const float offset[2], bool measure)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl || nir->info.stage != MESA_SHADER_VERTEX)
      return false;
   nir_instr *store = loong_vs_position_store(nir);
   if (!store)
      return false;
   nir_def *pos = nir_instr_as_intrinsic(store)->src[0].ssa;
   if (!pos || pos->num_components < 4)
      return false;

   nir_variable *out = nir_variable_create(nir, nir_var_shader_out,
                                           glsl_vec2_type(),
                                           "loong_stipple_start");
   out->data.location = slot;
   out->data.interpolation = INTERP_MODE_FLAT;

   nir_builder b = nir_builder_create(impl);
   b.cursor = nir_after_instr(store);
   nir_def *w = nir_frcp(&b, nir_channel(&b, pos, 3));
   nir_def *ndc = nir_fmul(&b, nir_trim_vector(&b, pos, 2), w);
   /* The rasterizer's y flip mirrors the fragment coordinates the shader
    * sees, so the exported start has to be mirrored identically. */
   if (flip_y) {
      ndc = nir_vec2(&b, nir_channel(&b, ndc, 0), nir_fneg(&b, nir_channel(&b, ndc, 1)));
   }
   nir_def *win = nir_ffma(&b, ndc, nir_imm_vec2(&b, half[0], half[1]),
                           nir_imm_vec2(&b, center[0], center[1]));
   /* Shift the exported start backwards along the segment by the phase the
    * pattern has already consumed, so the fragment shader's distance-to-start
    * phase continues across the primitive's segments. */
   if (LOONG_DBG(LOONG_DBG_STIPPLE_CONST))
      win = nir_imm_vec2(&b, 12.5f, 3.5f);
   if (offset && (offset[0] != 0.0f || offset[1] != 0.0f))
      win = nir_fadd(&b, win, nir_imm_vec2(&b, offset[0], offset[1]));
   nir_store_output(&b, win, nir_imm_int(&b, 0),
                    .io_semantics.location = slot,
                    .io_semantics.num_slots = 1);
   nir->info.outputs_written |= BITFIELD64_BIT(slot);
   if (measure)
      loong_inject_xfb_capture(nir, slot);
   nir_progress(true, impl, nir_metadata_none);
   return true;
}

/* Box filter: overlap of [lo, hi] with the pattern slot's unit interval. */
static nir_def *
loong_stipple_slot_overlap(nir_builder *b, nir_def *base, nir_def *lo,
                           nir_def *hi, unsigned pattern, unsigned slot_index)
{
   nir_def *zero = nir_imm_float(b, 0.0f);
   nir_def *k = nir_fadd_imm(b, base, (float)slot_index);
   nir_def *k1 = nir_fadd_imm(b, k, 1.0f);
   nir_def *lo_o = nir_fmax(b, k, lo);
   nir_def *hi_o = nir_fmin(b, k1, hi);
   nir_def *ov = nir_fmax(b, nir_fsub(b, hi_o, lo_o), zero);
   nir_def *idx = nir_iand_imm(b, nir_f2i32(b, k), 15);
   nir_def *shifted = nir_ishr(b, nir_imm_int(b, (int)pattern), idx);
   nir_def *on = nir_ine_imm(b, nir_iand_imm(b, shifted, 1), 0);
   return nir_bcsel(b, on, ov, zero);
}

static bool
loong_inject_stipple_coverage(nir_shader *nir, unsigned slot,
                              unsigned factor, unsigned pattern,
                              bool smooth, unsigned major)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl || nir->info.stage != MESA_SHADER_FRAGMENT || factor < 2)
      return false;

   /* The varying needs an input variable as well: the fragment varying mask
    * is scanned from the shader's input variables. */
   nir_variable *in = nir_variable_create(nir, nir_var_shader_in,
                                          glsl_vec2_type(),
                                          "loong_stipple_start");
   in->data.location = slot;
   in->data.interpolation = INTERP_MODE_FLAT;
   nir->info.inputs_read |= BITFIELD64_BIT(slot);

   nir_builder b = nir_builder_create(impl);
   b.cursor = nir_before_cf_list(&impl->body);
   nir_def *bary = nir_load_barycentric(
      &b, nir_intrinsic_load_barycentric_pixel, INTERP_MODE_SMOOTH);
   nir_def *start = nir_load_interpolated_input(
      &b, 2, 32, bary, nir_imm_int(&b, 0), .component = 0,
      .io_semantics.location = slot, .io_semantics.num_slots = 1);
   nir_def *frag = nir_trim_vector(&b, nir_load_frag_coord(&b), 2);
   nir_def *delta = nir_fsub(&b, frag, start);
   /* GL's stipple counter advances once per rasterized fragment, i.e. once
    * per pixel step along the segment's major axis, so the phase is the
    * Chebyshev distance from the segment start. */
   nir_def *adx = nir_fabs(&b, nir_channel(&b, delta, 0));
   nir_def *ady = nir_fabs(&b, nir_channel(&b, delta, 1));
   /* GL's counter advances once per pixel step along the segment's major
    * axis; measure that axis only. */
   nir_def *phase = major ? ady : adx;
   nir_def *u = nir_fmul_imm(&b, phase, 1.0f / (float)factor);
   nir_def *halfw = nir_imm_float(&b, 0.5f / (float)factor);
   nir_def *lo = nir_fsub(&b, u, halfw);
   nir_def *hi = nir_fadd(&b, u, halfw);
   nir_def *base = nir_ffloor(&b, lo);
   nir_def *cov = loong_stipple_slot_overlap(&b, base, lo, hi, pattern, 0);
   cov = nir_fadd(&b, cov, loong_stipple_slot_overlap(&b, base, lo, hi,
                                                     pattern, 1));
   cov = nir_fmul_imm(&b, cov, (float)factor);
   cov = nir_fmin(&b, nir_fmax(&b, cov, nir_imm_float(&b, 0.0f)),
                  nir_imm_float(&b, 1.0f));
   if (!smooth) {
      /* Plain stipple: the pattern is boolean, the fragment's bit index is
       * the integer fragment count divided by the factor. */
      /* The fragment's distance along the major axis is an exact integer in
       * GL (fragment and segment centres are both half-integers), so round it
       * before the division: truncating a value that lands exactly on an
       * integer makes the pattern index depend on the last bits of the
       * interpolated start (observed as a one-pixel pattern shift between
       * two viewport mappings). */
      nir_def *phase_r = nir_ffloor(&b, nir_fadd(&b, phase,
                                                 nir_imm_float(&b, 0.5f)));
      nir_def *u_int = nir_f2i32(&b, nir_fmul(&b, phase_r,
                                              nir_imm_float(&b, 1.0f / (float)factor)));
      nir_def *slot_idx = nir_iand_imm(&b, u_int, 15);
      nir_def *bit = nir_iand_imm(
         &b, nir_ishr(&b, nir_imm_int(&b, (int)pattern), slot_idx), 1);
      /* Place the kill where the polygon-stipple path places its own: after
       * the application's texture and derivative instructions, before the
       * first export.  LCO cannot reopen a helper mask after a terminate
       * (loong_polygon_stipple_cursor), and a shader whose texture fetch sits
       * after a terminate is rejected outright by lco_select_nir_tex.c, which
       * turns into "draw preparation failed" and a silently skipped draw for
       * every segment of the measurement pass.  The pattern value above is
       * computed at the top of the shader and dominates this point. */
      nir_builder kill_b = nir_builder_create(impl);
      kill_b.cursor = loong_polygon_stipple_cursor(impl);
      nir_terminate_if(&kill_b, nir_ieq_imm(&kill_b, bit, 0));
      nir->info.fs.uses_discard = true;
   }

   bool scaled = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output)
            continue;
         const unsigned loc = nir_intrinsic_io_semantics(intr).location;
         if (loc != FRAG_RESULT_COLOR && loc < FRAG_RESULT_DATA0)
            continue;
         nir_def *value = intr->src[0].ssa;
         if (value->num_components < 4)
            continue;
         nir_builder sb = nir_builder_at(nir_before_instr(instr));
         nir_def *rgb = nir_trim_vector(&sb, value, 3);
         nir_def *alpha = nir_channel(&sb, value, 3);
         nir_def *scaled_rgba = nir_vec4(
            &sb, nir_channel(&sb, rgb, 0), nir_channel(&sb, rgb, 1),
            nir_channel(&sb, rgb, 2), nir_fmul(&sb, alpha, cov));
         nir_src_rewrite(&intr->src[0], scaled_rgba);
         scaled = true;
      }
   }
   if (!scaled)
      return false;
   nir_progress(true, impl, nir_metadata_none);
   return true;
}

static bool
loong_lower_point_smooth_intrinsic(nir_builder *b,
                                   nir_intrinsic_instr *intrinsic,
                                   void *data)
{
   switch (intrinsic->intrinsic) {
   case nir_intrinsic_load_point_coord_maybe_flipped: {
      b->cursor = nir_before_instr(&intrinsic->instr);
      nir_def *point_coord = nir_load_interpolated_input(
         b, 2, 32, intrinsic->src[0].ssa, nir_imm_int(b, 0),
         .component = 0,
         .io_semantics.location = VARYING_SLOT_PNTC,
         .io_semantics.num_slots = 1);
      nir_def_rewrite_uses(&intrinsic->def, point_coord);
      nir_instr_remove(&intrinsic->instr);
      nir_instr_free(&intrinsic->instr);
      return true;
   }
   default:
      return false;
   }
}

static bool
loong_emulate_point_smooth(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT ||
       !nir_lower_point_smooth(nir, true))
      return false;

   nir_shader_intrinsics_pass(nir, loong_lower_point_smooth_intrinsic,
                              nir_metadata_control_flow, NULL);
   nir->info.inputs_read |= UINT64_C(1) << VARYING_SLOT_PNTC;
   nir->info.fs.uses_discard = true;
   return true;
}

static bool
loong_lower_line_smooth_enabled(nir_builder *b,
                                nir_intrinsic_instr *intrinsic, void *data)
{
   if (intrinsic->intrinsic !=
       nir_intrinsic_load_poly_line_smooth_enabled)
      return false;

   b->cursor = nir_before_instr(&intrinsic->instr);
   nir_def_replace(&intrinsic->def, nir_imm_true(b));
   return true;
}

static bool
loong_emulate_line_smooth(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT ||
       !nir_lower_poly_line_smooth(nir, 4))
      return false;

   nir_shader_intrinsics_pass(nir, loong_lower_line_smooth_enabled,
                              nir_metadata_control_flow, NULL);
   return true;
}

/* Report whether this shader reads a shadow sampler and whether every
 * shadow sample it reads is a cube. */
static void
loong_shadow_sample_scan(nir_shader *nir, bool *any, bool *all_cube)
{
   *any = false;
   *all_cube = true;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (!tex->is_shadow)
               continue;
            *any = true;
            if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE)
               *all_cube = false;
         }
      }
   }
}

/* GL clamps the comparison reference to [0,1] before the depth comparison
 * only when the depth texture's internal format is fixed-point; a
 * floating-point depth texture compares the raw reference
 * (tcuTexCompareVerifier.cpp:58, the CTS reference model this driver is
 * verified against).  nir_lower_tex_shadow() can only apply one rule to every
 * shadow sample of the shader, so the clamp is applied here per texture unit,
 * from the key the draw filled out of the bound sampler views, and the
 * lowering is told the format is not fixed-point.
 *
 * Measured (ES3 texture.shadow.cube.nearest.equal_depth_component32f and the
 * other 33 *_depth_component32f cases): with the clamp applied
 * unconditionally, every case whose reference leaves [0,1] failed (log:
 * "Compare reference value =  1.1" and "= -0.1", ~400 invalid pixels per
 * face), while the identical geometry with depth_component16 and
 * depth24_stencil8 passed - those formats are the ones the clamp is for. */
static bool
loong_shadow_preclamp(nir_shader *nir, const struct loong_shader_key *key)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            nir_tex_instr *tex;
            unsigned binding;
            int comp_index, sampler_index;

            if (instr->type != nir_instr_type_tex)
               continue;
            tex = nir_instr_as_tex(instr);
            if (!tex->is_shadow)
               continue;

            comp_index = nir_tex_instr_src_index(tex, nir_tex_src_comparator);
            if (comp_index < 0)
               continue;

            /* Same binding resolution nir_lower_tex_shadow_impl() uses for
             * its per-unit state (the sampler deref's binding wins over the
             * texture index). */
            binding = tex->texture_index;
            sampler_index =
               nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
            if (sampler_index >= 0) {
               nir_deref_instr *deref =
                  nir_def_as_deref(tex->src[sampler_index].src.ssa);
               nir_variable *sampler = nir_deref_instr_get_variable(deref);

               binding = sampler ? sampler->data.binding : 0;
            }
            if (key->shadow_float_mask & (1u << binding))
               continue;

            nir_builder b = nir_builder_at(nir_before_instr(instr));
            nir_def *cmp = tex->src[comp_index].src.ssa;
            nir_def *clamped = nir_fsat(&b, cmp);

            /* nir_src_rewrite(), not an assignment to src.ssa and not
             * nir_instr_init_src(): assigning leaves the comparator in the old
             * def's use list with a stale use_link and never registers the new
             * def, and the lowering's own nir_tex_instr_remove_src() then
             * list_del()s that stale link (measured: SIGSEGV writing to 0x8,
             * inside nir_tex_instr_remove_src called from
             * nir_lower_tex_shadow_impl, on the first fixed-point cube shadow
             * draw).  nir_instr_init_src()'s own documentation says it
             * corrupts the use lists of a live source. */
            nir_src_rewrite(&tex->src[comp_index].src, clamped);
            progress = true;
         }
      }
   }

   return progress;
}

/* The reviewed hardware shadow form covers 1D/2D/RECT only (see the texture
 * form table in the instruction selection), so a cube shadow sample is
 * lowered to a plain cube sample plus an in-shader compare.  Only shaders
 * whose shadow samples are *all* cubes are lowered: that keeps the
 * hardware-verified 1D/2D/RECT comparison (which filters comparisons rather
 * than depths) untouched, and a shader mixing both kinds stays fail-closed
 * exactly as before. */
static bool
loong_emulate_cube_shadow(nir_shader *nir,
                          const struct loong_shader_key *key)
{
   /* Fragment and vertex stages: the lowering and the pre-clamp are stage
    * agnostic (they key off the sampler binding), and the hardware cube form
    * is missing in both.  Only the fragment stage used to be covered, so a
    * vertex-shader cube shadow sample kept the (absent) hardware compare and
    * deqp shaders.texture_functions.texture.samplercubeshadow_vertex rendered
    * garbage (image difference 1665.91 against a 0.07 threshold).  The one
    * other non-negative vertex cube-shadow case in the ES3 mustpass is
    * texturesize.samplercubeshadow_vertex, a size query the tex-shadow filter
    * does not touch (it lowers only txb/txl/txd/tex), so the blast radius is
    * the single failing case.  Geometry shaders stay out until measured. */
   if (nir->info.stage != MESA_SHADER_FRAGMENT &&
       nir->info.stage != MESA_SHADER_VERTEX)
      return false;
   bool any = false, all_cube = true;
   loong_shadow_sample_scan(nir, &any, &all_cube);
   if (!any || !all_cube)
      return false;

   enum compare_func funcs[LOONG_MAX_TEXTURE_SAMPLERS];
   nir_lower_tex_shadow_swizzle swz[LOONG_MAX_TEXTURE_SAMPLERS];
   for (unsigned i = 0; i < LOONG_MAX_TEXTURE_SAMPLERS; ++i) {
      funcs[i] = (enum compare_func)key->shadow_compare[i];
      /* Swizzle 0 selects the comparison result in every channel. */
      swz[i] = (nir_lower_tex_shadow_swizzle){0, 0, 0, 0};
   }
   /* Fixed-point units get their clamp from loong_shadow_preclamp(); the
    * lowering must not add a second, unconditional one. */
   loong_shadow_preclamp(nir, key);

   return nir_lower_tex_shadow(nir, LOONG_MAX_TEXTURE_SAMPLERS, funcs, swz,
                               false);
}

/* Recognize the complete SSA graph, independently of shader names or hashes.
 * A single block and a whitelist of operations exclude extra side effects. */
static bool
rect_const(nir_def *def, unsigned value)
{
   return def->num_components == 1 && def->bit_size == 32 &&
          nir_def_is_const(def) && nir_scalar_as_uint(nir_get_scalar(def, 0)) == value;
}

static bool
rect_op(nir_def *def, nir_op op)
{
   nir_scalar s = nir_get_scalar(def, 0);
   return nir_scalar_is_alu(s) && nir_scalar_as_alu(s)->op == op;
}

static nir_scalar
rect_src(nir_def *def, unsigned i)
{
   return nir_scalar_chase_alu_src(nir_get_scalar(def, 0), i);
}

static bool
rect_component(nir_def *def, unsigned i, nir_def *src, unsigned component)
{
   nir_scalar s = rect_src(def, i);
   return s.def == src && s.comp == component;
}

static bool
rect_axis(nir_def *pos, nir_def *uv, nir_def **input, nir_def **ubo,
          nir_def *id, unsigned axis)
{
   nir_def *p = rect_src(pos, axis).def;
   if (!rect_op(p, nir_op_ffma) ||
       !rect_component(p, 1, ubo[uv ? 2 : 0], 2 * axis) ||
       !rect_component(p, 2, ubo[uv ? 2 : 0], 2 * axis + 1))
      return false;

   if (uv) {
      nir_def *tex = rect_src(uv, axis).def;
      if (!rect_component(p, 0, input[0], axis) ||
          !rect_op(tex, nir_op_fmul) || !rect_component(tex, 1, ubo[1], axis))
         return false;
      nir_def *sum = rect_src(tex, 0).def;
      return rect_op(sum, nir_op_fadd) && rect_component(sum, 0, ubo[0], axis) &&
             rect_component(sum, 1, input[0], axis);
   }

   nir_def *corner = rect_src(p, 0).def;
   if (!rect_op(corner, nir_op_ffma) || !rect_component(corner, 0, input[1], axis) ||
       !rect_component(corner, 2, input[0], axis))
      return false;
   nir_def *bit = rect_src(corner, 1).def;
   if (!rect_op(bit, nir_op_i2f32))
      return false;
   bit = rect_src(bit, 0).def;
   if (axis) {
      if (!rect_op(bit, nir_op_ishr) || !rect_const(rect_src(bit, 1).def, 1))
         return false;
      bit = rect_src(bit, 0).def;
   }
   return rect_op(bit, nir_op_iand) && rect_component(bit, 0, id, 0) &&
          rect_const(rect_src(bit, 1).def, 1u << axis);
}

static enum loong_rect_shader
loong_classify_rect(nir_shader *nir)
{
   bool vs = nir->info.stage == MESA_SHADER_VERTEX;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if ((!vs && nir->info.stage != MESA_SHADER_FRAGMENT) ||
       !impl || !exec_list_is_singular(&impl->body) || nir->xfb_info)
      return LOONG_RECT_NONE;

   nir_def *input[2] = {0}, *ubo[3] = {0}, *pos = NULL, *uv = NULL;
   nir_def *id = NULL, *color = NULL, *bary = NULL, *sample = NULL;
   nir_foreach_instr(instr, nir_start_block(impl)) {
      if (instr->type == nir_instr_type_load_const)
         continue;
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (!vs || alu->def.bit_size != 32 ||
             (alu->def.num_components != 1 && alu->op != nir_op_vec4))
            return LOONG_RECT_NONE;
         continue;
      }
      if (instr->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (vs || sample || !uv || tex->op != nir_texop_tex ||
             tex->sampler_dim != GLSL_SAMPLER_DIM_2D || tex->is_array ||
             tex->is_shadow || tex->texture_index || tex->sampler_index ||
             tex->num_srcs != 1 || tex->src[0].src_type != nir_tex_src_coord ||
             tex->src[0].src.ssa != uv || tex->dest_type != nir_type_float32)
            return LOONG_RECT_NONE;
         sample = &tex->def;
         continue;
      }
      if (instr->type != nir_instr_type_intrinsic)
         return LOONG_RECT_NONE;
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
      if (nir_intrinsic_infos[in->intrinsic].has_dest && in->def.bit_size != 32)
         return LOONG_RECT_NONE;
      switch (in->intrinsic) {
      case nir_intrinsic_load_input: {
         unsigned base = nir_intrinsic_base(in);
         if (!vs || base > 1 || input[base] || nir_intrinsic_component(in) ||
             !rect_const(in->src[0].ssa, 0) || nir_intrinsic_dest_type(in) != nir_type_float32 ||
             nir_intrinsic_io_semantics(in).location != VERT_ATTRIB_GENERIC0 + base)
            return LOONG_RECT_NONE;
         input[base] = &in->def;
         break;
      }
      case nir_intrinsic_load_vertex_id:
         id = &in->def;
         break;
      case nir_intrinsic_load_ubo: {
         if (!nir->info.first_ubo_is_default_ubo || !rect_const(in->src[0].ssa, 0) ||
             !nir_src_is_const(in->src[1]))
            return LOONG_RECT_NONE;
         unsigned off = nir_src_as_uint(in->src[1]);
         if (off % 16 || off > 32 || ubo[off / 16])
            return LOONG_RECT_NONE;
         ubo[off / 16] = &in->def;
         break;
      }
      case nir_intrinsic_load_barycentric_pixel:
         if (vs || nir_intrinsic_interp_mode(in) != INTERP_MODE_SMOOTH)
            return LOONG_RECT_NONE;
         bary = &in->def;
         break;
      case nir_intrinsic_load_interpolated_input:
         if (vs || in->src[0].ssa != bary || !rect_const(in->src[1].ssa, 0) ||
             nir_intrinsic_component(in) || in->def.num_components != 2 ||
             nir_intrinsic_io_semantics(in).location != VARYING_SLOT_VAR0)
            return LOONG_RECT_NONE;
         uv = &in->def;
         break;
      case nir_intrinsic_store_output: {
         unsigned loc = nir_intrinsic_io_semantics(in).location;
         if (nir_intrinsic_component(in) || nir_intrinsic_write_mask(in) != 15 ||
             !rect_const(in->src[1].ssa, 0) || in->src[0].ssa->num_components != 4 ||
             nir_intrinsic_src_type(in) != nir_type_float32)
            return LOONG_RECT_NONE;
         nir_def *value = in->src[0].ssa;
         if (vs && loc == VARYING_SLOT_POS && !pos)
            pos = value;
         else if (vs && loc == VARYING_SLOT_VAR0 && !uv)
            uv = value;
         else if (!vs && (loc == FRAG_RESULT_COLOR || loc == FRAG_RESULT_DATA0) && !color)
            color = value;
         else
            return LOONG_RECT_NONE;
         break;
      }
      default:
         return LOONG_RECT_NONE;
      }
   }
   if (!vs) {
      if (color && color == sample)
         return LOONG_RECT_COPY;
      return color && color == ubo[0] && !sample ? LOONG_RECT_FILL : LOONG_RECT_NONE;
   }
   if (!input[0] || !ubo[0] || !pos || !rect_op(pos, nir_op_vec4) ||
       !rect_const(rect_src(pos, 2).def, 0) || !rect_const(rect_src(pos, 3).def, 0x3f800000) ||
       (uv ? (!rect_op(uv, nir_op_vec4) || !ubo[1] || !ubo[2] || input[1] || id) :
             (!input[1] || !id)))
      return LOONG_RECT_NONE;
   for (unsigned axis = 0; axis < 2; axis++)
      if (!rect_axis(pos, uv, input, ubo, id, axis))
         return LOONG_RECT_NONE;
   return uv ? LOONG_RECT_COPY : LOONG_RECT_FILL;
}

enum loong_rect_shader
loong_rect_shader_pair(const struct loong_shader_state *vs,
                       const struct loong_shader_state *fs)
{
   return vs && fs && vs->rect == fs->rect ? vs->rect : LOONG_RECT_NONE;
}

static void *
loong_create_shader_state(struct pipe_context *pctx,
                          const struct pipe_shader_state *cso,
                          mesa_shader_stage stage)
{
   if (!cso)
      return NULL;

   nir_shader *nir = NULL;
   if (cso->type == PIPE_SHADER_IR_NIR)
      nir = cso->ir.nir;
   else if (cso->type == PIPE_SHADER_IR_TGSI)
      nir = tgsi_to_nir(cso->tokens, pctx->screen, false);
   if (!nir || nir->info.stage != stage) {
      if (cso->type == PIPE_SHADER_IR_TGSI)
         ralloc_free(nir);
      return NULL;
   }

   struct loong_shader_state *shader = CALLOC_STRUCT(loong_shader_state);
   if (!shader) {
      if (cso->type == PIPE_SHADER_IR_TGSI)
         ralloc_free(nir);
      return NULL;
   }

   shader->stage = stage;
   shader->screen = loong_screen(pctx->screen);
   shader->nir = nir;
   loong_inject_missing_vertex_position(shader->nir);
   /* The implicit-gradient promotion is per variant (see
    * loong_shader_get_variant): it depends on whether the stage's samplers have
    * mip chains. */
   if (!lco_preprocess_nir_gradients(shader->nir, false)) {
      if (cso->type == PIPE_SHADER_IR_TGSI)
         ralloc_free(nir);
      FREE(shader);
      return NULL;
   }
   shader->rect = loong_classify_rect(nir);
   return shader;
}

static void *
loong_create_vs_state(struct pipe_context *pctx,
                      const struct pipe_shader_state *cso)
{
   return loong_create_shader_state(pctx, cso, MESA_SHADER_VERTEX);
}

static void *
loong_create_fs_state(struct pipe_context *pctx,
                      const struct pipe_shader_state *cso)
{
   return loong_create_shader_state(pctx, cso, MESA_SHADER_FRAGMENT);
}

static void *
loong_create_gs_state(struct pipe_context *pctx,
                      const struct pipe_shader_state *cso)
{
   return loong_create_shader_state(pctx, cso, MESA_SHADER_GEOMETRY);
}

static void
loong_bind_vs_state(struct pipe_context *pctx, void *state)
{
   struct loong_context *ctx = loong_context(pctx);
   loong_state_generation_bump(ctx);
   if (ctx->vs != state)
      loong_context_clear_shader_pair(ctx);
   ctx->vs = state;
}

static void
loong_bind_fs_state(struct pipe_context *pctx, void *state)
{
   struct loong_context *ctx = loong_context(pctx);
   loong_state_generation_bump(ctx);
   if (ctx->fs != state)
      loong_context_clear_shader_pair(ctx);
   ctx->fs = state;
}

static void
loong_bind_gs_state(struct pipe_context *pctx, void *state)
{
   struct loong_context *ctx = loong_context(pctx);
   loong_state_generation_bump(ctx);
   if (ctx->gs != state)
      loong_context_clear_shader_pair(ctx);
   ctx->gs = state;
}

static void
loong_delete_shader_state(struct pipe_context *pctx, void *state)
{
   struct loong_shader_state *shader = state;
   if (!shader)
      return;

   struct loong_context *ctx = loong_context(pctx);
   if (ctx->vs == shader || ctx->fs == shader || ctx->gs == shader)
      loong_context_clear_shader_pair(ctx);
   /* The pending batch's residency list holds *raw* pointers to the shader
    * upload BOs (loong_draw.c registers vs/gs/fs->upload.bo).  An async
    * flush only queues the IB, so releasing a variant immediately after it
    * unmaps its shader BO while the GPU may still fetch it.  Firefox's
    * WebRender shader churn reproduced this as protection faults at the end
    * of the unmapped 16 KiB pages.  Submit, then wait only for submissions
    * whose residency snapshot contains an upload owned by this shader. */
   if (!loong_batch_flush_site(ctx, LOONG_FLUSH_SITE_PROGRAM))
      return;
   if (ctx->vs == shader)
      ctx->vs = NULL;
   if (ctx->fs == shader)
      ctx->fs = NULL;
   if (ctx->gs == shader)
      ctx->gs = NULL;

   if (shader->ss_ready) {
      if (!loong_batch_wait_bo(ctx, shader->ss_upload.bo))
         return;
      loong_shader_upload_destroy(shader->screen->ws, &shader->ss_upload);
   }
   if (shader->ss_ready || shader->ss_failed)
      lco_binary_finish(&shader->ss_binary);
   while (shader->variants) {
      struct loong_shader_variant *variant = shader->variants;
      if (!loong_batch_wait_bo(ctx, variant->upload.bo))
         return;
      shader->variants = variant->next;
      loong_shader_upload_destroy(shader->screen->ws, &variant->upload);
      lco_binary_finish(&variant->binary);
      FREE(variant);
   }

   ralloc_free(shader->nir);
   FREE(shader);
}

enum loong_shader_status
loong_program_prepare_streamout(void *shader_state, bool *ready, char *error,
                                size_t error_size)
{
   struct loong_shader_state *shader = shader_state;
   if (ready)
      *ready = false;
   if (!shader || !shader->nir->xfb_info ||
       !shader->nir->xfb_info->output_count)
      return LOONG_SHADER_SUCCESS;
   if (shader->ss_ready) {
      if (ready)
         *ready = true;
      return LOONG_SHADER_SUCCESS;
   }
   if (shader->ss_failed) {
      loong_set_error(error, error_size,
                      "streamout kernel compile already failed");
      return LOONG_SHADER_ERROR_COMPILE;
   }
   struct lco_streamout_options options = {
      .target = LCO_LG200_TARGET_INIT,
      .payload_offset = LOONG_ARGUMENT_XFB_PAYLOAD_OFFSET,
      .slot2_offset = LOONG_ARGUMENT_SLOT2_OFFSET,
      .control_offset = LOONG_ARGUMENT_XFB_CONTROL_OFFSET,
       /* LCO_DUMP_IR also works in a release build (the same contract as the
        * LOONG_DUMP_XFB trace): an IR-level miscompile is diagnosed from the
        * dump, and a release build has no LOONG_DBG() diagnostics at all.  One
        * getenv per compile, never on a per-draw path. */
       .dump_ir = LOONG_DBG(LOONG_DBG_DUMP_ASM) != 0 || getenv("LCO_DUMP_IR"),
   };
   if (lco_compile_streamout(&options, &shader->ss_binary) != LCO_SUCCESS) {
      char reason[192];
      lco_binary_error_with_reason(&shader->ss_binary, reason, sizeof(reason));
      loong_set_error(error, error_size, reason);
      shader->ss_failed = true;
      return LOONG_SHADER_ERROR_COMPILE;
   }
   int ret = loong_shader_upload_create(shader->screen->ws,
                                        &shader->ss_binary,
                                        &shader->ss_upload, error,
                                        error_size);
   if (ret) {
      lco_binary_finish(&shader->ss_binary);
      shader->ss_failed = true;
      return ret == -ENOMEM ? LOONG_SHADER_ERROR_OUT_OF_MEMORY
                            : LOONG_SHADER_ERROR_UPLOAD;
   }
   shader->ss_ready = true;
   if (ready)
      *ready = true;
   return LOONG_SHADER_SUCCESS;
}

const struct lco_binary *
loong_program_streamout_binary(void *shader_state)
{
   struct loong_shader_state *shader = shader_state;
   return shader && shader->ss_ready ? &shader->ss_binary : NULL;
}

const struct loong_shader_upload *
loong_program_streamout_upload(void *shader_state)
{
   struct loong_shader_state *shader = shader_state;
   return shader && shader->ss_ready ? &shader->ss_upload : NULL;
}

uint16_t
loong_program_streamout_stride(void *shader_state)
{
   struct loong_shader_state *shader = shader_state;
   if (!shader || !shader->nir->xfb_info)
      return 0;
   return shader->nir->xfb_info->buffers[0].stride;
}

uint16_t
loong_program_streamout_stride_for_buffer(void *shader_state,
                                          unsigned buffer)
{
   struct loong_shader_state *shader = shader_state;
   if (!shader || !shader->nir->xfb_info ||
       buffer >= NIR_MAX_XFB_BUFFERS)
      return 0;
   return shader->nir->xfb_info->buffers[buffer].stride;
}

bool
loong_program_streamout_active(void *shader_state)
{
   struct loong_shader_state *shader = shader_state;
   return shader && shader->nir && shader->nir->xfb_info &&
          shader->nir->xfb_info->output_count;
}

unsigned
loong_program_geometry_streamout_vertices(void *shader_state)
{
   struct loong_shader_state *shader = shader_state;
   if (!shader || !shader->nir ||
       shader->nir->info.stage != MESA_SHADER_GEOMETRY)
      return 0;
   return shader->nir->info.gs.vertices_out *
          MAX2(shader->nir->info.gs.invocations, 1u);
}

/* GL transform-feedback records one geometry-shader invocation stores, with
 * the emitted vertices assembled into output primitives.  The record budget
 * is computed before the shader pair is prepared, so this derives the span
 * from the NIR rather than from the prepared variant.  A loop-carried
 * emitter has no static span (zero), and the caller keeps its runtime
 * accounting for that case. */
unsigned
loong_program_geometry_xfb_records(void *shader_state)
{
   struct loong_shader_state *shader = shader_state;
   if (!shader || !shader->nir ||
       shader->nir->info.stage != MESA_SHADER_GEOMETRY)
      return 0;
   return lco_gs_xfb_record_span_from_nir(shader->nir) *
          MAX2(shader->nir->info.gs.invocations, 1u);
}

enum mesa_prim
loong_program_geometry_output_primitive(void *shader_state)
{
   struct loong_shader_state *shader = shader_state;
   if (!shader || !shader->nir ||
       shader->nir->info.stage != MESA_SHADER_GEOMETRY)
      return MESA_PRIM_TRIANGLES;
   return shader->nir->info.gs.output_primitive;
}

void
loong_program_init(struct pipe_context *pctx)
{
   pctx->create_vs_state = loong_create_vs_state;
   pctx->bind_vs_state = loong_bind_vs_state;
   pctx->delete_vs_state = loong_delete_shader_state;
   pctx->create_fs_state = loong_create_fs_state;
   pctx->bind_fs_state = loong_bind_fs_state;
   pctx->delete_fs_state = loong_delete_shader_state;
   pctx->create_gs_state = loong_create_gs_state;
   pctx->bind_gs_state = loong_bind_gs_state;
   pctx->delete_gs_state = loong_delete_shader_state;
}

/* Report whether a fragment shader reads gl_FrontFacing.  The face arrives as
 * a load_input at VARYING_SLOT_FACE (the GLSL front end declares
 * gl_FrontFacing as a bool input at that location), which is also how the
 * instruction selection recognises it. */
static bool
loong_fragment_reads_front_face(nir_shader *nir)
{
   bool reads = false;
   if (!nir || nir->info.stage != MESA_SHADER_FRAGMENT)
      return false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_front_face ||
                (intr->intrinsic == nir_intrinsic_load_input &&
                 nir_intrinsic_io_semantics(intr).location ==
                    VARYING_SLOT_FACE))
               reads = true;
         }
      }
   }
   return reads;
}

static void
loong_collect_lod_masks(struct loong_shader_state *shader)
{
   if (!shader->nir)
      return;
   nir_foreach_function_impl(impl, shader->nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            const nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->texture_index >= LOONG_MAX_TEXTURE_SAMPLERS)
               continue;
            uint32_t bit = 1u << tex->texture_index;
            if (tex->op == nir_texop_txl)
               shader->explicit_lod_mask |= bit;
            if (shader->stage == MESA_SHADER_FRAGMENT &&
                lco_can_promote_implicit_sample(tex))
               shader->implicit_gradient_mask |= bit;
            if (tex->sampler_dim == GLSL_SAMPLER_DIM_2D && tex->is_array &&
                !tex->is_shadow && !tex->is_sparse &&
                (tex->op == nir_texop_tex || tex->op == nir_texop_txd))
               shader->projected_sample_mask |= bit;
         }
      }
   }
}

/* lco_sampler_lod_state packs 3 floats + 4 bytes into a 16-byte struct, so
 * there is no tail padding to compare - but memcmp() over the array would
 * still fold unrelated neighbouring bytes in if the layout ever grows.
 * Compare field by field, bit-exactly (the fields are key bits, not
 * arithmetic values). */
static bool
loong_sampler_lod_key_equal(const struct lco_sampler_lod_state *a,
                            const struct lco_sampler_lod_state *b)
{
   return memcmp(&a->bias, &b->bias, sizeof(a->bias)) == 0 &&
          memcmp(&a->min_lod, &b->min_lod, sizeof(a->min_lod)) == 0 &&
          memcmp(&a->max_lod, &b->max_lod, sizeof(a->max_lod)) == 0 &&
          a->last_level_rel == b->last_level_rel &&
          a->cube_filter_flags == b->cube_filter_flags &&
          a->mip_filter_none == b->mip_filter_none &&
          a->fold == b->fold;
}

static bool
loong_sampler_lod_table_equal(const struct lco_sampler_lod_state *a,
                              const struct lco_sampler_lod_state *b,
                              unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      if (!loong_sampler_lod_key_equal(&a[i], &b[i]))
         return false;
   }
   return true;
}

void
loong_shader_variant_stats_get(const void *shader_state,
                               struct loong_shader_variant_stats *out)
{
   if (!out)
      return;
   memset(out, 0, sizeof(*out));
   const struct loong_shader_state *shader = shader_state;
   if (!shader)
      return;
   *out = shader->variant_stats;
}

/* G2-13: consult the persistent variant cache for one key.  On a hit the
 * variant is complete except for the upload and list insertion, so the caller
 * skips the NIR clone, every specialization pass and the LCO compile - which is
 * the whole point (a compile measured ~600 us, an in-memory hit 0.4-0.6 us).
 * Returns NULL on any miss, including a corrupt or foreign entry: compiling is
 * always a safe response, so no entry is ever trusted without validation. */
static struct loong_shader_variant *
loong_shader_variant_from_cache(struct loong_shader_state *shader,
                                const struct loong_shader_key *key,
                                bool *layer_from_uniform,
                                unsigned *layer_uniform_offset)
{
   struct loong_screen *screen = shader->screen;
   if (!screen->shader_cache_ops && !screen->disk_shader_cache)
      return NULL;

   if (!shader->nir_digest_valid) {
      loong_shader_nir_digest(shader->nir, shader->nir_digest);
      shader->nir_digest_valid = true;
   }

   struct loong_shader_cache_payload payload;
   size_t bytes = 0;
   const int64_t start = os_time_get_nano();
   const bool loaded =
      loong_shader_cache_load(screen, shader->nir_digest, shader->stage, key,
                              &payload, &bytes);
   shader->variant_stats.disk_ns +=
      (uint64_t)(os_time_get_nano() - start);
   if (!loaded) {
      shader->variant_stats.disk_misses++;
      return NULL;
   }

   /* The payload must describe this stage and this code size; anything else is
    * an entry from another build that happened to collide, and must not be
    * installed. */
   if (payload.info.stage != shader->stage ||
       payload.info.binary_size != payload.code_size) {
      free(payload.code_owned);
      shader->variant_stats.disk_misses++;
      return NULL;
   }

   struct loong_shader_variant *variant = CALLOC_STRUCT(loong_shader_variant);
   if (!variant) {
      free(payload.code_owned);
      shader->variant_stats.disk_misses++;
      return NULL;
   }
   variant->binary.code = payload.code_owned;
   variant->binary.code_size = payload.code_size;
   variant->binary.instruction_count = payload.instruction_count;
   variant->binary.info = payload.info;
   variant->binary.status = LCO_SUCCESS;
   variant->binary.completed_stage = LCO_COMPILE_STAGE_PACK;
   variant->texture_sampler_mask = payload.texture_sampler_mask;
   variant->texture_buffer_mask = payload.texture_buffer_mask;
   variant->polygon_stipple_sampler = payload.polygon_stipple_sampler;
   *layer_from_uniform = payload.layer_from_uniform;
   *layer_uniform_offset = payload.layer_uniform_offset;
   shader->variant_stats.disk_hits++;
   shader->variant_stats.disk_bytes_read += bytes;
   return variant;
}

/* Store one freshly compiled variant.  Called after the compile succeeded and
 * before the upload, so a transient upload failure does not throw away the
 * expensive part; the entry carries the ABI metadata and the driver-side
 * fields derived from NIR, because a load skips the passes that derive them. */
static void
loong_shader_variant_to_cache(struct loong_shader_state *shader,
                              const struct loong_shader_key *key,
                              const struct loong_shader_variant *variant,
                              bool layer_from_uniform,
                              unsigned layer_uniform_offset)
{
   struct loong_screen *screen = shader->screen;
   if (!screen->shader_cache_ops && !screen->disk_shader_cache)
      return;
   if (!shader->nir_digest_valid) {
      loong_shader_nir_digest(shader->nir, shader->nir_digest);
      shader->nir_digest_valid = true;
   }

   const struct loong_shader_cache_payload payload = {
      .code = variant->binary.code,
      .code_size = variant->binary.code_size,
      .instruction_count = (uint32_t)variant->binary.instruction_count,
      .info = variant->binary.info,
      .texture_sampler_mask = variant->texture_sampler_mask,
      .texture_buffer_mask = variant->texture_buffer_mask,
      .polygon_stipple_sampler = variant->polygon_stipple_sampler,
      .writes_layer = variant->writes_layer,
      .layer_from_uniform = layer_from_uniform,
      .layer_uniform_offset = layer_uniform_offset,
   };
   size_t bytes = 0;
   const int64_t start = os_time_get_nano();
   loong_shader_cache_store(screen, shader->nir_digest, shader->stage, key,
                            &payload, &bytes);
   shader->variant_stats.disk_ns +=
      (uint64_t)(os_time_get_nano() - start);
   if (bytes) {
      shader->variant_stats.disk_stores++;
      shader->variant_stats.disk_bytes_written += bytes;
   }
}

enum loong_shader_status
loong_shader_get_variant(void *shader_state,
                         const struct loong_shader_key *key,
                         const struct loong_shader_variant **out,
                         char *error, size_t error_size)
{
   struct loong_shader_state *shader = shader_state;
   if (out)
      *out = NULL;
   if (!shader || !key || !out) {
      loong_set_error(error, error_size, "invalid shader variant request");
      return LOONG_SHADER_ERROR_INVALID_ARGUMENT;
   }

   /* G2-13: the walk and the first compile are timed apart, and a hit is
    * counted separately from a miss, so the draw loop can report how much of
    * Ndraw * T_variant_lookup is an existing-variant match and how much is a
    * cold LCO compile.  The rejected calls above are deliberately not
    * counted: they never touch the variant list. */
   const int64_t lookup_start = os_time_get_nano();

   struct loong_shader_key normalized = *key;

   /* Forced gradients use the mipmapped variant even with single-level views.
    * Keep the legacy leading-'1' switch and its process-wide first value. */
   if (normalized.native_implicit_sampler_mask) {
      const char *force = os_get_option_cached("LOONG_FORCE_GRADIENT_PROMOTION");
      if (force && force[0] == '1')
         normalized.native_implicit_sampler_mask = 0;
   }

   /* gl_FrontFacing and the sample mask cannot be read by the same fragment
    * shader: the alpha-coverage emulation selects the fixed coverage window
    * (barycentrics v0/v1, gl_FragCoord v2..v5, mask in v2/v6), and that
    * window does not deliver the primitive-face stream.  Raising the
    * documented face enable (fs_config0.in_enable bit 0x1000, doc 25) inside
    * it changes nothing at any of v0..v20 ([HW] 2026-09-16: with the bit
    * raised, sweeping LOONG_FACE_SLOT over 0..20 on the piglit
    * polygon-mode-facing shader produced no combination that reports the
    * geometric face, while every slot in the ordinary window's layout
    * reproduces it).  A fragment shader that reads the face therefore keeps
    * the ordinary window and gives up the coverage alpha, which only changes
    * colour where the application blends - correctness of gl_FrontFacing
    * (two-sided colouring, per-face lighting) outranks a smoothing hint. */
   if (normalized.line_smooth &&
       loong_fragment_reads_front_face(shader->nir))
      normalized.line_smooth = false;

   /* Explicit levels use the sampler clamps. Projected cube filtering also
    * uses the mip range and clamps when its level comes from gradients. */
   if (!shader->lod_masks_valid) {
      loong_collect_lod_masks(shader);
      shader->lod_masks_valid = true;
   }
   normalized.native_implicit_sampler_mask &= shader->implicit_gradient_mask;
   for (unsigned i = 0; i < LOONG_MAX_TEXTURE_SAMPLERS; ++i) {
      const uint32_t bit = 1u << i;
      if (shader->explicit_lod_mask & bit)
         continue;
      if ((shader->projected_sample_mask & bit) && normalized.sampler_lod[i].cube_filter_flags)
         continue;
      memset(&normalized.sampler_lod[i], 0, sizeof(normalized.sampler_lod[i]));
   }
   /* DIAGNOSTIC (temporary): dump the normalized variant key. */
   if (LOONG_DBG(LOONG_DBG_KEY_TRACE)) {
      fprintf(stderr, "loong: keytrace stage=%u lod_mask=%08x",
              (unsigned)shader->stage, shader->explicit_lod_mask);
      for (unsigned i = 0; i < 4; ++i)
         fprintf(stderr, " s%u[fold=%d bias=%g min=%g max=%g mipnone=%d last=%u]",
                 i, (int)normalized.sampler_lod[i].fold,
                 (double)normalized.sampler_lod[i].bias,
                 (double)normalized.sampler_lod[i].min_lod,
                 (double)normalized.sampler_lod[i].max_lod,
                 (int)normalized.sampler_lod[i].mip_filter_none,
                 (unsigned)normalized.sampler_lod[i].last_level_rel);
      fprintf(stderr, " shadow=%d vt=%d\n",
              (int)normalized.shadow_compare[0], (int)normalized.varying_mask);
   }

   /* The codegen switches change the emitted code without changing any key
    * field.  The disk cache folds the fingerprint into its key; the in-memory
    * variant list has to compare it too, or a process that changes a switch
    * and rebinds the same shader state keeps the old binary. */
   const uint32_t codegen_fingerprint = lco_codegen_fingerprint();
   unsigned walk_depth = 0;
   for (struct loong_shader_variant *variant = shader->variants; variant;
        variant = variant->next) {
      walk_depth++;
      if (variant->codegen_fingerprint == codegen_fingerprint &&
          loong_shader_key_equal(&variant->key, &normalized)) {
         shader->variant_stats.lookups++;
         shader->variant_stats.hits++;
         shader->variant_stats.walk_compares += walk_depth;
         if (walk_depth > shader->variant_stats.walk_max)
            shader->variant_stats.walk_max = walk_depth;
         shader->variant_stats.lookup_ns +=
            (uint64_t)(os_time_get_nano() - lookup_start);
         *out = variant;
         if (error && error_size)
            error[0] = '\0';
         return LOONG_SHADER_SUCCESS;
      }
   }


   shader->variant_stats.lookups++;
   shader->variant_stats.misses++;
   shader->variant_stats.walk_compares += walk_depth;
   if (walk_depth > shader->variant_stats.walk_max)
      shader->variant_stats.walk_max = walk_depth;
   shader->variant_stats.lookup_ns +=
      (uint64_t)(os_time_get_nano() - lookup_start);
   const int64_t lower_start = os_time_get_nano();
   bool layer_from_uniform = false;
   unsigned layer_uniform_offset = 0;
   /* The persistent cache is consulted before the clone: a hit skips the
    * clone, every specialization pass and the LCO compile.  The layer-scan
    * results it would produce come from the payload instead. */
   struct loong_shader_variant *from_cache =
      loong_shader_variant_from_cache(shader, &normalized,
                                      &layer_from_uniform,
                                      &layer_uniform_offset);
   const bool cache_hit = from_cache != NULL;
   struct loong_shader_variant *variant = from_cache;
   if (cache_hit)
      goto publish;

   nir_shader *nir = nir_shader_clone(NULL, shader->nir);
   if (!nir) {
      loong_set_error(error, error_size, "failed to clone shader NIR");
      return LOONG_SHADER_ERROR_OUT_OF_MEMORY;
   }

   /* Seamless cube filtering.  The shader state was projected to 2D-array
    * fetches when it was created, before any sampler was bound; the bound
    * sampler's filter modes only exist as this variant's key bits, so the
    * footprint rebuild belongs here. */
   lco_nir_lower_cube_seamless(nir, normalized.sampler_lod, ARRAY_SIZE(normalized.sampler_lod));

   if (shader->stage == MESA_SHADER_GEOMETRY ||
       shader->stage == MESA_SHADER_VERTEX) {
      /* Locate the gl_Layer source: a load_uniform def means the layer is
       * a uniform the draw can read to program the layer select. */
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
               if (st->intrinsic != nir_intrinsic_store_output ||
                   nir_intrinsic_io_semantics(st).location !=
                      VARYING_SLOT_LAYER)
                  continue;
               nir_src *def_src = &st->src[0];
               nir_instr *def_instr =
                  nir_def_instr_nonconst(def_src->ssa);
               /* Peek through movs (the GS pattern is
                * gl_Layer = mov(ubo_load).x). */
               while (def_instr->type == nir_instr_type_alu) {
                  nir_alu_instr *mov = nir_instr_as_alu(def_instr);
                  if (mov->op != nir_op_mov)
                     break;
                  nir_instr *next =
                     nir_def_instr_nonconst(mov->src[0].src.ssa);
                  if (next == def_instr)
                     break;
                  def_instr = next;
               }
               if (def_instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *ld = nir_instr_as_intrinsic(def_instr);
               /* Default uniforms arrive as load_uniform or as
                * load_ubo_vec4 on constant buffer 0 (the st uploads the
                * packed uniforms there); both name a byte offset in the
                * stage's constant data. */
               if (ld->intrinsic == nir_intrinsic_load_uniform) {
                  layer_from_uniform = true;
                  layer_uniform_offset =
                     nir_intrinsic_base(ld) + nir_src_as_uint(ld->src[0]) +
                     nir_intrinsic_component(st) * 4;
               } else if (ld->intrinsic == nir_intrinsic_load_ubo_vec4 &&
                          nir_src_is_const(ld->src[0]) &&
                          nir_src_as_uint(ld->src[0]) == 0) {
                  layer_from_uniform = true;
                  layer_uniform_offset =
                     nir_intrinsic_base(ld) + nir_src_as_uint(ld->src[1]) +
                     nir_intrinsic_component(st) * 4;
               } else if (ld->intrinsic == nir_intrinsic_load_ubo &&
                          nir_src_is_const(ld->src[0]) &&
                          nir_src_is_const(ld->src[1]) &&
                          nir_src_as_uint(ld->src[1]) == 0) {
                  /* A scalar default uniform reaches the backend as a plain
                   * load_ubo from constant buffer 0 (st packs the default
                   * block into a UBO when the program declares one).  Its
                   * offset lives in src[0] and the buffer index in src[1],
                   * the reverse of load_ubo_vec4; missing this arm left
                   * gl_Layer = <uniform-int> with layer_from_uniform=false,
                   * so loong_draw_layer_select() fell back to the
                   * framebuffer's last layer: every piglit
                   * layered-rendering gl-layer-render* case wrote all six
                   * draws into the last layer and layer 0 probed black. */
                  layer_from_uniform = true;
                  /* load_ubo has no BASE index: the byte offset is src[0]
                   * alone (the buffer index is src[1]). */
                  layer_uniform_offset =
                     nir_src_as_uint(ld->src[0]) +
                     nir_intrinsic_component(st) * 4;
               }
            }
         }
      }
   }

   if (LOONG_DBG(LOONG_DBG_DUMP_ASM) && shader->stage == MESA_SHADER_GEOMETRY) {
      FILE *nf = fopen("/tmp/dbg-test/gs.nir", "w");
      if (nf) {
         nir_print_shader(nir, nf);
         fclose(nf);
      }
   }
   if (LOONG_DBG(LOONG_DBG_DUMP_ASM)) {
      unsigned ncrc = 0, count = 0;
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               ++count;
               ncrc = ncrc * 33 + instr->type;
            }
         }
      }
      fprintf(stderr, "loong: clone nir stage=%u instrs=%u crc=%08x\n",
              (unsigned)shader->stage, count, ncrc);
      if (count == 192 && shader->stage == MESA_SHADER_VERTEX) {
         FILE *nf = fopen("/tmp/dbg-test/ffvs-bad.nir", "w");
         if (nf) {
            nir_print_shader(nir, nf);
            fclose(nf);
         }
      }
      if (count == 247 && shader->stage == MESA_SHADER_VERTEX) {
         FILE *nf = fopen("/tmp/dbg-test/ffvs-good.nir", "w");
         if (nf) {
            nir_print_shader(nir, nf);
            fclose(nf);
         }
      }
   }

   variant = CALLOC_STRUCT(loong_shader_variant);
   if (!variant) {
      ralloc_free(nir);
      loong_set_error(error, error_size, "failed to allocate shader variant");
      return LOONG_SHADER_ERROR_OUT_OF_MEMORY;
   }

   variant->polygon_stipple_sampler = UINT8_MAX;
   /* The rasterizer does not clamp shader point sizes to the advertised GL
    * range. XFB must capture the original value, so captured stores stay raw
    * in NIR and LCO clamps only their raster copy. Other stores can be lowered
    * directly in NIR.
    */
   bool psiz_captured = false;
   if (nir->xfb_info) {
      for (unsigned o = 0; o < nir->xfb_info->output_count; ++o) {
         if (nir->xfb_info->outputs[o].location == VARYING_SLOT_PSIZ) {
            psiz_captured = true;
            break;
         }
      }
   }
   if (((shader->stage == MESA_SHADER_VERTEX && !normalized.geometry_pipeline) ||
        shader->stage == MESA_SHADER_GEOMETRY) &&
       !psiz_captured)
      nir_lower_point_size(nir, 0.125f, 2048.0f);
   if (normalized.line_smooth && !loong_emulate_line_smooth(nir)) {
      ralloc_free(nir);
      FREE(variant);
      loong_set_error(error, error_size,
                      "line smoothing requires a fragment alpha output");
      return LOONG_SHADER_ERROR_COMPILE;
   }
   if (normalized.stipple_measure) {
      if (shader->stage != MESA_SHADER_VERTEX ||
          !loong_inject_stipple_start(nir, normalized.stipple_slot,
                                      normalized.window_half,
                                      normalized.window_center,
                                      normalized.window_flip_y, NULL, true)) {
         ralloc_free(nir);
         FREE(variant);
         loong_set_error(error, error_size,
                         "stipple measure needs a vertex position store");
         return LOONG_SHADER_ERROR_COMPILE;
      }
   } else if (normalized.line_stipple_emu) {
      const bool ok = shader->stage == MESA_SHADER_VERTEX
         ? loong_inject_stipple_start(nir, normalized.stipple_slot,
                                      normalized.window_half,
                                      normalized.window_center,
                                      normalized.window_flip_y,
                                      normalized.stipple_offset, false)
         : shader->stage == MESA_SHADER_FRAGMENT
              ? loong_inject_stipple_coverage(nir, normalized.stipple_slot,
                                              normalized.stipple_factor,
                                              normalized.stipple_pattern,
                                              normalized.stipple_smooth,
                                              normalized.stipple_major)
              : false;
      if (!ok) {
         ralloc_free(nir);
         FREE(variant);
         loong_set_error(error, error_size,
                         "line stipple emulation needs a position store and "
                         "a fragment color output");
         return LOONG_SHADER_ERROR_COMPILE;
      }
   }

   if (normalized.point_smooth && !loong_emulate_point_smooth(nir)) {
      ralloc_free(nir);
      FREE(variant);
      loong_set_error(error, error_size,
                      "point smoothing requires a fragment color output");
      return LOONG_SHADER_ERROR_COMPILE;
   }

   loong_emulate_cube_shadow(nir, &normalized);

   if (normalized.polygon_stipple) {
      uint32_t used = 0;
      if (shader->stage != MESA_SHADER_FRAGMENT ||
          !loong_collect_texture_mask(nir, LOONG_MAX_TEXTURE_SAMPLERS,
                                      &used, NULL, error, error_size)) {
         ralloc_free(nir);
         FREE(variant);
         return LOONG_SHADER_ERROR_COMPILE;
      }
      unsigned sampler = 0;
      while (sampler < LOONG_MAX_TEXTURE_BINDINGS &&
             (used & BITFIELD_BIT(sampler)))
         sampler++;
      if (sampler == LOONG_MAX_TEXTURE_BINDINGS ||
          !loong_lower_polygon_stipple(nir, sampler)) {
         ralloc_free(nir);
         FREE(variant);
         loong_set_error(error, error_size,
                         "polygon stipple has no internal texture slot");
         return LOONG_SHADER_ERROR_COMPILE;
      }
      variant->polygon_stipple_sampler = sampler;
   }

   /* Coverage emulation has consumed color by now. Drop unused stores before
    * collecting sampler bindings so depth passes do not issue dead fetches. */
   if (shader->stage == MESA_SHADER_FRAGMENT && normalized.null_fragment_export &&
       !normalized.multisample &&
       nir_shader_intrinsics_pass(nir, loong_drop_color_store,
                                  nir_metadata_control_flow, NULL)) {
      nir_opt_dce(nir);
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   }

   const unsigned texture_binding_limit =
      normalized.polygon_stipple ? LOONG_MAX_TEXTURE_BINDINGS
                                 : LOONG_MAX_TEXTURE_SAMPLERS;
   if (!loong_lower_texture_descriptors(
          nir, texture_binding_limit, &variant->texture_sampler_mask,
          &variant->texture_buffer_mask, error, error_size)) {
      ralloc_free(nir);
      FREE(variant);
      return LOONG_SHADER_ERROR_COMPILE;
   }

   if (LOONG_DBG(LOONG_DBG_DUMP_XFB) && shader->stage == MESA_SHADER_GEOMETRY)
      fprintf(stderr, "loong: gs variant xfb_active=%u nir_xfb=%p outputs=%u\n",
              normalized.xfb_active, (void *)nir->xfb_info,
              nir->xfb_info ? nir->xfb_info->output_count : 0);
   /* Debug probe (P0-R10): only the user shaders compiled here pick the shrink
    * up, so the driver's internal meta shaders keep the real window. */
   const char *mask_shrink_env = getenv("LOONG_MASK_SPILL_FORCE");
   struct lco_compile_options options = {
      .target = LCO_LG200_TARGET_INIT,
      .pipeline.point_size_min = psiz_captured ? 0.125f : 0,
      .pipeline.point_size_max = psiz_captured ? 2048.0f : 0,
      .validate_ir = true,
      .mask_window_shrink =
         mask_shrink_env ? (uint32_t)strtoul(mask_shrink_env, NULL, 10) : 0,
      .pipeline.geometry_pipeline = normalized.geometry_pipeline,
       /* GL transform feedback captures the vertices of the geometry
        * shader's output primitives (see lco_compile.h). */
       .frontend.gs_assemble_output_stream = true,
       /* LCO_DUMP_IR also works in a release build (the same contract as the
        * LOONG_DUMP_XFB trace): an IR-level miscompile is diagnosed from the
        * dump, and a release build has no LOONG_DBG() diagnostics at all.  One
        * getenv per compile, never on a per-draw path. */
       .dump_ir = LOONG_DBG(LOONG_DBG_DUMP_ASM) != 0 || getenv("LCO_DUMP_IR"),
      .frontend.ubo_descriptor_indices_are_slots = true,
      .frontend.ssbo_descriptor_indices_are_slots = true,
       /* GL sample i is hardware slot i: glGetMultisamplefv is calibrated to
        * the slots (loong_get_sample_position), so the Vulkan sample-order
        * translation must not run here.  Measured with
        * arb_texture_multisample@texelfetch (the 4-sample sampler2dms/2dmsarray
        * cases): with the translation 0 pass / 43 fail, without it 42 pass /
        * 1 fail / 72 skip - and with the translation every read came back as
        * the value written under sample-mask bit (2,0,3,1)[i], i.e. exactly the
        * table lco_ms_slot_of_sample applies, which is the signature of a
        * double correction.
        *
        * LOONG_MS_GL_SAMPLE_INDEX=1 keeps the old translation as an A/B arm for
        * anything that turns out to depend on it (the SAMPLE_ZERO resolve rows
        * were the reason it existed; they pass with the identity mapping in the
        * ext_framebuffer_multisample and blit rows of the same runs). */
       .frontend.ms_sample_slots_are_vulkan_order =
         debug_get_bool_option("LOONG_MS_GL_SAMPLE_INDEX", false),
      .pipeline.face_rules_keyed = normalized.face_rules_keyed,
      .pipeline.face_always_front = normalized.face_always_front,
      .pipeline.flatshade_color = normalized.flatshade_color,
      .frontend.use_linked_varying_masks = normalized.use_linked_varying_masks,
      .pipeline.fragment_output_count = normalized.fragment_output_count,
      .pipeline.multisample = normalized.multisample,
      .pipeline.sample_mask = normalized.sample_mask,
      .pipeline.alpha_to_coverage = normalized.multisample && normalized.alpha_to_coverage,
      .pipeline.alpha_to_one_mask =
         normalized.alpha_to_one ? BITFIELD_MASK(LCO_FRAGMENT_OUTPUTS) : 0,
      .pipeline.null_fragment_export = normalized.null_fragment_export,
      .abi.xfb_vertex_id_descriptor_offset =
         normalized.xfb_index_expansion
            ? LCO_ABI_XFB_INDEX_DESCRIPTOR_OFFSET : 0,
      .frontend.vertex_components = normalized.vertex_components,
      .frontend.vertex_attribute_count = ARRAY_SIZE(normalized.vertex_components),
      .frontend.vertex_instance_divisors = normalized.vertex_instance_divisors,
      .frontend.vertex_packed_formats = normalized.vertex_packed_formats,
      .abi.xfb_payload_offset =
         !normalized.xfb_active &&
            (shader->stage == MESA_SHADER_GEOMETRY ||
             shader->stage == MESA_SHADER_VERTEX)
            ? 0 : LOONG_ARGUMENT_XFB_PAYLOAD_OFFSET,
      .abi.gs_stats_descriptor_offset =
         shader->stage == MESA_SHADER_GEOMETRY && normalized.xfb_active
            ? LCO_ABI_GS_STATS_DESCRIPTOR_OFFSET : 0,
       /* A vertex shader over the register file parks its spill slots in the
        * driver's scratch arena; the draw path stages that region's descriptor
        * and the per-instance stride (lco_abi.h LCO_ABI_VS_SCRATCH_*) whenever
        * the compiled shader reports a scratch size. */
       .abi.graphics_scratch_staged = shader->stage == MESA_SHADER_VERTEX,
      .frontend.varying_masks = {
         .smooth = normalized.varying_mask,
         .flat = normalized.flat_varying_mask,
         .noperspective = normalized.noperspective_varying_mask,
      },
      .frontend.producer_varying_slots = normalized.producer_varying_mask,
      .frontend.consumer_varying_slots = normalized.consumer_varying_mask,
      .frontend.consumer_varying_slots_valid = normalized.consumer_varying_mask_valid,
       .abi.producer_clip_count = normalized.producer_clip_count,
      .abi.producer_distance_payload = normalized.producer_distance_payload,
      .abi.producer_distance_valid = shader->stage == MESA_SHADER_GEOMETRY,
      .abi.producer_writes_point_size = normalized.producer_writes_point_size,
      .abi.producer_writes_position_misc = normalized.producer_writes_position_misc,
   };
   memcpy(options.pipeline.fragment_export_formats,
          normalized.fragment_export_formats,
          sizeof(options.pipeline.fragment_export_formats));
   memcpy(options.pipeline.fragment_export_channels,
          normalized.fragment_export_channels,
          sizeof(options.pipeline.fragment_export_channels));
   options.pipeline.fragment_export_untyped = normalized.fragment_export_untyped;
   options.frontend.sampler_lod = normalized.sampler_lod;
   options.frontend.sampler_lod_count = ARRAY_SIZE(normalized.sampler_lod);

   /* LCO only branches on a uniform SCC/SGPR condition.  Flatten vertex
    * stage if/else control flow into bcsel chains before isel so divergent
    * GLSL branches (piglit ext_transform_feedback-order) still compile. */
   if (shader->stage == MESA_SHADER_VERTEX) {
      const nir_opt_peephole_select_options select_options = {
         .limit = UINT_MAX,
         .indirect_load_ok = true,
         .expensive_alu_ok = true,
         .discard_ok = false,
      };
      nir_opt_peephole_select(nir, &select_options);
   }

   /* DIAGNOSTIC (temporary): dump the exact NIR handed to LCO. */
   if (LOONG_DBG(LOONG_DBG_NIR_DUMP)) {
      FILE *nf = fopen(loong_dbg.nir_dump_path, "a");
      if (nf) {
         fprintf(nf, "==== stage=%u ====\n", (unsigned)shader->stage);
         nir_print_shader(nir, nf);
         fclose(nf);
      }
   }
   const int64_t lco_start = os_time_get_nano();
   shader->variant_stats.lower_ns += (uint64_t)(lco_start - lower_start);
   /* The compiler's IR/asm dumps carry no stage, so a reader cannot tell which
    * shader a block of asm[] lines belongs to (PERF_CAMPAIGN 56).  Mark the
    * extent of this stage's dump. */
   if (LOONG_DBG(LOONG_DBG_DUMP_ASM)) {
      fprintf(stderr, "=== stage=%d begin ===\n", (int)shader->stage);
      /* The NIR the selection sees: whether a texture op already carries
       * gradients decides samp vs samp_d (PERF_CAMPAIGN 72). */
      if (shader->stage == MESA_SHADER_FRAGMENT)
         nir_print_shader(nir, stderr);
   }
   if (shader->stage == MESA_SHADER_FRAGMENT) {
      uint32_t native_samplers = normalized.native_implicit_sampler_mask;
      if (variant->polygon_stipple_sampler < 32)
         native_samplers |= BITFIELD_BIT(variant->polygon_stipple_sampler);
      lco_promote_implicit_gradients(nir, native_samplers);
   }
   enum lco_status status =
      lco_compile_shader_nir(nir, &options, &variant->binary);
   if (LOONG_DBG(LOONG_DBG_DUMP_ASM))
      fprintf(stderr, "=== stage=%d end ===\n", (int)shader->stage);
   shader->variant_stats.lco_ns +=
      (uint64_t)(os_time_get_nano() - lco_start);
   /* DIAGNOSTIC (temporary): hash the compiled binary. */
   if (LOONG_DBG(LOONG_DBG_KEY_TRACE) && status == LCO_SUCCESS) {
      uint32_t bh = 2166136261u;
      for (size_t i = 0; i < variant->binary.code_size / 4; ++i) {
         const uint32_t w = variant->binary.code[i];
         for (unsigned b = 0; b < 4; ++b)
            bh = (bh ^ ((w >> (8 * b)) & 0xff)) * 16777619u;
      }
      fprintf(stderr, "loong: binhash stage=%u instrs=%zu bytes=%zu hash=%08x\n",
              (unsigned)shader->stage, variant->binary.instruction_count,
              variant->binary.code_size, bh);
   }
   if (getenv("LOONGVK_DUMP_SHADER_INFO") && status == LCO_SUCCESS) {
      uint32_t hash = 2166136261u;
      for (size_t i = 0; i < variant->binary.code_size / 4; ++i) {
         const uint32_t w = variant->binary.code[i];
         for (unsigned b = 0; b < 4; ++b)
            hash = (hash ^ ((w >> (8 * b)) & 0xff)) * 16777619u;
      }
      fprintf(stderr,
              "GAL shader stage=%u instrs=%zu bytes=%zu hash=%08x "
              "export_channels=%u vary_slots=%llx var0_base=%u "
              "ps_input_ena=0x%x\n",
              (unsigned)shader->stage, variant->binary.instruction_count,
              variant->binary.code_size, hash,
              variant->binary.info.export_channels,
              (unsigned long long)variant->binary.info.varying_outputs.slots,
              (unsigned)variant->binary.info.varying_outputs
                 .bases[VARYING_SLOT_VAR0],
              variant->binary.info.ps_input_ena);
   }
   if (getenv("LOONGVK_DUMP_SHADER_DIR")) {
      char path[512];
      snprintf(path, sizeof(path), "%s/gal-%u-%s.bin",
               getenv("LOONGVK_DUMP_SHADER_DIR"), (unsigned)shader->stage,
               shader->stage == MESA_SHADER_VERTEX ? "vs" : "fs");
      FILE *fp = fopen(path, "wb");
      if (fp) {
         fwrite(variant->binary.code, 1, variant->binary.code_size, fp);
         fclose(fp);
      }
   }
   ralloc_free(nir);

   if (status != LCO_SUCCESS) {
      char reason[192];
      lco_binary_error_with_reason(&variant->binary, reason, sizeof(reason));
      loong_set_error(error, error_size, reason);
      lco_binary_finish(&variant->binary);
      FREE(variant);
      return status == LCO_ERROR_OUT_OF_MEMORY
                ? LOONG_SHADER_ERROR_OUT_OF_MEMORY
                : status == LCO_ERROR_UNSUPPORTED
                     ? LOONG_SHADER_ERROR_UNSUPPORTED
                     : LOONG_SHADER_ERROR_COMPILE;
   }

   /* Cache the compile product before the upload: the machine code and its
    * ABI metadata are the expensive part, and a transient upload failure must
    * not throw them away. */
   loong_shader_variant_to_cache(shader, &normalized, variant,
                                 layer_from_uniform, layer_uniform_offset);
publish:
   ;
   const int64_t upload_start = os_time_get_nano();
   int ret = loong_shader_upload_create(shader->screen->ws, &variant->binary,
                                        &variant->upload, error, error_size);
   shader->variant_stats.upload_ns +=
      (uint64_t)(os_time_get_nano() - upload_start);
   if (ret) {
      lco_binary_finish(&variant->binary);
      FREE(variant);
      return ret == -ENOMEM ? LOONG_SHADER_ERROR_OUT_OF_MEMORY
                            : LOONG_SHADER_ERROR_UPLOAD;
   }
   /* Only a variant that reached this point is a compile the draw loop can
    * reuse; a failed lowering/compile/upload above is a miss that will be paid
    * again, which the counters keep distinguishable (misses > compiles). */
   if (!cache_hit) {
      shader->variant_stats.compiles++;
      shader->variant_stats.code_bytes += variant->binary.code_size;
   }

   if (LOONG_DBG(LOONG_DBG_DUMP_ASM) && (shader->stage == MESA_SHADER_GEOMETRY ||
                              shader->stage == MESA_SHADER_VERTEX))
      fprintf(stderr,
              "loong: layer-src stage=%u writes=%d from_uniform=%d off=%u\n",
              (unsigned)shader->stage, variant->writes_layer,
              layer_from_uniform, layer_uniform_offset);
   variant->key = normalized;
   variant->codegen_fingerprint = codegen_fingerprint;
   variant->writes_layer = layer_from_uniform || (shader->nir->info.outputs_written &
       BITFIELD64_BIT(VARYING_SLOT_LAYER)) != 0;
   variant->layer_from_uniform = layer_from_uniform;
   variant->layer_uniform_offset = layer_uniform_offset;
   variant->next = shader->variants;
   shader->variants = variant;
   *out = variant;
   /* LOONG_ASM_BIN=<prefix>: write the compiled stage's machine code to
    * <prefix>.stage<N> so it can be disassembled offline.  Deliberately not
    * behind LOONG_DBG(): the bring-up builds are release builds, where every
    * LOONG_DBG() block is dead-stripped, and this instrument is what reads
    * the closed compiler's captured BOs back.  The option is latched once by
    * loong_debug_init() (Class R), like every other driver option. */
   {
      const char *asm_dump_prefix = loong_dbg.asm_bin_prefix;
      if (asm_dump_prefix && *asm_dump_prefix) {
         char asm_path[4096];
         if (snprintf(asm_path, sizeof(asm_path), "%s.stage%u",
                      asm_dump_prefix, (unsigned)shader->stage) <
             (int)sizeof(asm_path)) {
            FILE *asm_file = fopen(asm_path, "wb");
            if (asm_file) {
               (void)fwrite(variant->binary.code, 1,
                            variant->binary.code_size, asm_file);
               fclose(asm_file);
               fprintf(stderr, "loong: wrote stage=%u code=%u bytes to %s\n",
                       (unsigned)shader->stage,
                       (unsigned)variant->binary.code_size, asm_path);
            }
         }
      }
   }
   if (LOONG_DBG(LOONG_DBG_DUMP_ASM)) {
      unsigned crc = 0;
      const unsigned words = variant->binary.code_size / 4;
      const uint32_t *w = variant->binary.code;
      for (unsigned i = 0; i < words; ++i)
         crc = crc * 31 + w[i];
      fprintf(stderr,
              "loong: variant stage=%u crc=%08x words=%u flat=%u stipple=%u "
              "varying=%llx flat_v=%llx comp0=%x geopipe=%p "
              "psmooth=%u lsmooth=%u linked=%u xfb=%u/%u msaa=%u mask=%u "
              "div0=%u packed0=%u comp=[%x %x %x] npersp=%llx\n",
              (unsigned)shader->stage, crc, words,
              normalized.flatshade_color, normalized.polygon_stipple,
              (unsigned long long)normalized.varying_mask,
              (unsigned long long)normalized.flat_varying_mask,
              normalized.vertex_components[0],
              (void *)normalized.geometry_pipeline,
              normalized.point_smooth, normalized.line_smooth,
              normalized.use_linked_varying_masks, normalized.xfb_active,
              normalized.xfb_index_expansion, normalized.multisample,
              normalized.sample_mask,
              normalized.vertex_instance_divisors[0],
              normalized.vertex_packed_formats[0],
              normalized.vertex_components[1],
              normalized.vertex_components[2],
              normalized.vertex_components[3],
              (unsigned long long)normalized.noperspective_varying_mask);
   }
   if (error && error_size)
      error[0] = '\0';
   return LOONG_SHADER_SUCCESS;
}

bool
loong_program_get_texture_binding(
   const struct loong_context *ctx, enum mesa_shader_stage stage,
   unsigned slot, const struct pipe_sampler_view **view,
   const struct pipe_sampler_state **sampler)
{
   if (view)
      *view = NULL;
   if (sampler)
      *sampler = NULL;
   if (!ctx || !view || !sampler || slot >= LOONG_MAX_TEXTURE_BINDINGS)
      return false;

   if (stage == MESA_SHADER_FRAGMENT && ctx->prepared_fs &&
       ctx->prepared_fs->key.polygon_stipple &&
       ctx->prepared_fs->polygon_stipple_sampler == slot) {
      *view = ctx->polygon_stipple_view;
      *sampler = ctx->polygon_stipple_sampler;
   } else if (slot < LOONG_MAX_TEXTURE_SAMPLERS) {
      if (stage == MESA_SHADER_VERTEX) {
         *view = ctx->vs_sampler_views[slot];
         *sampler = ctx->vs_samplers[slot];
      } else if (stage == MESA_SHADER_GEOMETRY) {
         *view = ctx->gs_sampler_views[slot];
         *sampler = ctx->gs_samplers[slot];
      } else {
         *view = ctx->fs_sampler_views[slot];
         *sampler = ctx->fs_samplers[slot];
      }
   }
   return *view && ((*view)->texture->target == PIPE_BUFFER || *sampler);
}

uint32_t
loong_program_get_texture_buffer_mask(const struct loong_context *ctx,
                                      enum mesa_shader_stage stage)
{
   if (!ctx)
      return 0;
   const struct loong_shader_variant *variant =
      stage == MESA_SHADER_VERTEX     ? ctx->prepared_vs
      : stage == MESA_SHADER_GEOMETRY ? ctx->prepared_gs
                                      : ctx->prepared_fs;
   return variant ? variant->texture_buffer_mask : 0;
}

static bool
loong_nir_uses_dual_source_blend(const nir_shader *nir)
{
   if (!nir || nir->info.stage != MESA_SHADER_FRAGMENT)
      return false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *intrinsic =
               nir_instr_as_intrinsic(instr);
            if (intrinsic->intrinsic == nir_intrinsic_store_output &&
                nir_intrinsic_io_semantics(intrinsic).dual_source_blend_index)
               return true;
         }
      }
   }
   return false;
}

/* Does the fragment shader write any colour output?  A shader that writes
 * none (the empty FS util_blitter binds for a depth/stencil-only clear)
 * still has to reach the depth/stencil unit, which needs LCO's null export;
 * without it the compiled program ends without an export and the hardware
 * drops the fragments before the DS update, so the meta clear wrote
 * nothing (piglit gl-1.0-readpixsanity read back 0 for every value). */
static bool
loong_nir_fs_writes_color(const nir_shader *nir)
{
   if (!nir || nir->info.stage != MESA_SHADER_FRAGMENT)
      return true;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_output)
               continue;
            const unsigned loc = nir_intrinsic_io_semantics(intr).location;
            if (loc == FRAG_RESULT_COLOR || loc >= FRAG_RESULT_DATA0)
               return true;
         }
      }
   }
   return false;
}

/* Record the keys a successful preparation resolved under, so the next draw
 * with the same keys and the same state generation can return the installed
 * pair without resolving it again.  Called only after the pair is complete: a
 * failed preparation must leave the previous cache entry alone, because the
 * installed pair is still the one that entry describes. */
static void
loong_prepared_pair_cache_store(struct loong_context *ctx,
                                const struct loong_shader_key *vs_key,
                                const struct loong_shader_key *gs_key,
                                const struct loong_shader_key *fs_key)
{
   if (!ctx->prepared_cache)
      return;
   ctx->prepared_cache->vs_key = *vs_key;
   ctx->prepared_cache->gs_key = *gs_key;
   ctx->prepared_cache->fs_key = *fs_key;
   /* draw_state_generation, not state_generation: a constant-buffer bind moves
    * the uniform data and nothing the variant is a function of, and the state
    * object cache is keyed the same way for the same reason
    * (loong_state_generation_bump_constants).  Keying the pair on the full
    * counter made it miss on every draw of a scene that updates uniforms per
    * object - glmark2 ideas does that hundreds of times per frame. */
   ctx->prepared_cache->generation = ctx->draw_state_generation;
   ctx->prepared_cache->stipple_measure = ctx->stipple_measure_pass;
   ctx->prepared_cache->xfb_index_active = ctx->xfb_index_active;
   ctx->prepared_cache->valid = true;
}

enum loong_shader_status
loong_prepare_bound_shader_pair(struct pipe_context *pctx,
                                const struct loong_shader_key *vs_key_arg,
                                const struct loong_shader_key *gs_key_arg,
                                const struct loong_shader_key *fs_key_arg,
                                char *error, size_t error_size)
{
   if (!pctx || !vs_key_arg || !fs_key_arg) {
      loong_set_error(error, error_size, "invalid bound shader request");
      return LOONG_SHADER_ERROR_INVALID_ARGUMENT;
   }

   struct loong_context *ctx = loong_context(pctx);
   if (!ctx->vs || !ctx->fs) {
      loong_set_error(error, error_size,
                      "vertex and fragment shaders must be bound");
      return LOONG_SHADER_ERROR_INVALID_ARGUMENT;
   }

   /* Phase 2 item 2 (per-group state shadow): everything below reads only the
    * bound state and the three keys, so a draw that repeats them under an
    * unchanged state generation resolves to the pair that is still installed.
    * Returning here skips the varying-mask union, the render-target export
    * derivation and the three variant-list walks; the bound-shader check above
    * still fails closed when a shader was deleted while bound. */
   struct loong_prepared_pair_cache *cache = ctx->prepared_cache;
   const struct loong_shader_key *gs_key_cmp = gs_key_arg ? gs_key_arg
                                                          : vs_key_arg;
   if (cache && LOONG_DBG_VALUE(pair_cache, 1) &&
       cache->valid &&
       cache->generation == ctx->draw_state_generation &&
       cache->stipple_measure == ctx->stipple_measure_pass &&
       cache->xfb_index_active == ctx->xfb_index_active &&
       /* Compare the canonical serialization, not the struct bytes: the
        * structure has padding between its bool/uint8 and uint32 members, so
        * a raw memcmp reads bytes the initializer never had to define (and a
        * padding difference is a spurious miss).  Same single source of
        * truth as the variant list. */
       loong_shader_key_equal(&cache->vs_key, vs_key_arg) &&
       loong_shader_key_equal(&cache->gs_key, gs_key_cmp) &&
       loong_shader_key_equal(&cache->fs_key, fs_key_arg)) {
      ctx->variant_cache_hits++;
      if (error && error_size)
         error[0] = '\0';
      return LOONG_SHADER_SUCCESS;
   }
   ctx->variant_cache_misses++;

   const struct loong_shader_variant *vs = NULL, *gs = NULL, *fs = NULL;
   struct lco_varying_masks varying_masks = {0};
   uint64_t vs_output_slots = 0, gs_output_slots = 0;
   if (ctx->vs->nir) {
      if (!ctx->vs->varying_masks_valid) {
         lco_varying_io_mask(ctx->vs->nir, &ctx->vs->varying_masks);
         ctx->vs->varying_masks_valid = true;
      }
      const uint64_t clip_distances =
         VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1;
      varying_masks.smooth |=
         ctx->vs->varying_masks.smooth & ~clip_distances;
      varying_masks.flat |= ctx->vs->varying_masks.flat & ~clip_distances;
      varying_masks.noperspective |=
         ctx->vs->varying_masks.noperspective & ~clip_distances;
      vs_output_slots = ctx->vs->varying_masks.smooth |
                        ctx->vs->varying_masks.flat |
                        ctx->vs->varying_masks.noperspective;
   }
   if (ctx->gs && ctx->gs->nir) {
      if (!ctx->gs->varying_masks_valid) {
         lco_varying_io_mask(ctx->gs->nir, &ctx->gs->varying_masks);
         ctx->gs->varying_masks_valid = true;
      }
      varying_masks.smooth |= ctx->gs->varying_masks.smooth;
      varying_masks.flat |= ctx->gs->varying_masks.flat;
      varying_masks.noperspective |=
         ctx->gs->varying_masks.noperspective;
      gs_output_slots = ctx->gs->varying_masks.smooth |
                        ctx->gs->varying_masks.flat |
                        ctx->gs->varying_masks.noperspective;
   }
   if (ctx->fs->nir) {
      if (!ctx->fs->varying_masks_valid) {
         lco_varying_io_mask(ctx->fs->nir, &ctx->fs->varying_masks);
         ctx->fs->varying_masks_valid = true;
      }
      varying_masks.smooth |= ctx->fs->varying_masks.smooth;
      varying_masks.flat |= ctx->fs->varying_masks.flat;
      varying_masks.noperspective |=
         ctx->fs->varying_masks.noperspective;
   }
   if (fs_key_arg->point_smooth)
      varying_masks.smooth |= UINT64_C(1) << VARYING_SLOT_PNTC;
   if (!ctx->fs->fs_outputs_valid) {
      ctx->fs->uses_dual_source_blend =
         loong_nir_uses_dual_source_blend(ctx->fs->nir);
      ctx->fs->writes_color = loong_nir_fs_writes_color(ctx->fs->nir);
      ctx->fs->fs_outputs_valid = true;
   }
   const bool fs_dual_source = ctx->fs->uses_dual_source_blend;
   struct loong_shader_key vs_key = *vs_key_arg;
   struct loong_shader_key gs_key =
      gs_key_arg ? *gs_key_arg : *vs_key_arg;
   struct loong_shader_key fs_key = *fs_key_arg;
   const bool empty_linked_varyings =
      !(varying_masks.smooth || varying_masks.flat ||
        varying_masks.noperspective);
   vs_key.use_linked_varying_masks = empty_linked_varyings;
   gs_key.use_linked_varying_masks = empty_linked_varyings;
   fs_key.use_linked_varying_masks = empty_linked_varyings;
   vs_key.geometry_pipeline = ctx->gs != NULL;
   gs_key.geometry_pipeline = true;
   gs_key.consumer_varying_mask_valid = ctx->fs->nir != NULL;
   gs_key.consumer_varying_mask = ctx->fs->varying_masks.smooth |
                                 ctx->fs->varying_masks.flat |
                                 ctx->fs->varying_masks.noperspective;
   /* Masked depth passes can use the same SIO1 completion as a depth-only
    * FBO. Keep the shader live for discard, depth and memory side effects.
    * Leave multisample coverage and dual-source routing unchanged. */
   bool masked_depth = ctx->framebuffer.zsbuf.texture && ctx->blend &&
                       !fs_key.multisample && !fs_dual_source;
   for (unsigned i = 0; masked_depth && i < ctx->framebuffer.nr_cbufs; ++i) {
      unsigned rt = ctx->blend->independent_blend_enable ? i : 0;
      if (ctx->framebuffer.cbufs[i].texture && ctx->blend->rt[rt].colormask)
         masked_depth = false;
   }
   fs_key.fragment_output_count = masked_depth ? 0 : ctx->framebuffer.nr_cbufs;
   fs_key.null_fragment_export =
      fs_key.fragment_output_count == 0 || ctx->stipple_measure_pass ||
      !ctx->fs->writes_color;
   const struct pipe_surface *fallback = NULL;
   for (unsigned i = 0; i < fs_key.fragment_output_count; ++i) {
      if (ctx->framebuffer.cbufs[i].texture) {
         fallback = &ctx->framebuffer.cbufs[i];
         break;
      }
   }
   bool mixed_integer_normalized = false;
   for (unsigned i = 0; i < fs_key.fragment_output_count; ++i) {
      const struct pipe_surface *surface = ctx->framebuffer.cbufs[i].texture
                                              ? &ctx->framebuffer.cbufs[i]
                                              : fallback;
      if (!surface || !surface->texture)
         continue;
      for (unsigned j = i + 1; j < fs_key.fragment_output_count; ++j) {
         const struct pipe_surface *other =
            ctx->framebuffer.cbufs[j].texture ? &ctx->framebuffer.cbufs[j]
                                              : fallback;
         if (other && other->texture &&
             util_format_is_pure_integer(surface->format) !=
                util_format_is_pure_integer(other->format)) {
            mixed_integer_normalized = true;
            break;
         }
      }
   }
   for (unsigned i = 0; i < fs_key.fragment_output_count; ++i) {
      const struct pipe_surface *surface = ctx->framebuffer.cbufs[i].texture
                                              ? &ctx->framebuffer.cbufs[i]
                                              : fallback;
      struct loong_format_info format;
      if (!surface || !surface->texture ||
          !loong_resource_get_framebuffer_format_info(
             surface->format, mixed_integer_normalized, &format) ||
          !format.color) {
         loong_set_error(error, error_size,
                         "color attachment has no reviewed LG200 export format");
         return LOONG_SHADER_ERROR_COMPILE;
      }
      fs_key.fragment_export_formats[i] = format.fragment_export_format;
      fs_key.fragment_export_channels[i] = format.fragment_export_channels;
      /* A null draw buffer carries a masked copy of the fallback record, so
       * its export format says nothing about the shader's output type. */
      if (!ctx->framebuffer.cbufs[i].texture)
         fs_key.fragment_export_untyped |= (uint8_t)(1u << i);
   }
   if (fs_dual_source && fs_key.fragment_output_count &&
       fs_key.fragment_export_formats[0] != LCO_FRAGMENT_EXPORT_UNSPECIFIED) {
      /* The index-1 output rides the next SIO1 render-target export slot
       * with the blend-control dual bit ([HW] doc 61 recapture). */
      fs_key.fragment_export_formats[1] =
         fs_key.fragment_export_formats[0];
      fs_key.fragment_export_channels[1] =
         fs_key.fragment_export_channels[0];
   }
   /* Line stipple emulation: pick one generic varying slot both stages carry
    * and add it to the flat mask so the shared layout allocates it.  Without
    * a free slot (or with a geometry stage in between, which would have to
    * pass it on) fall back to the hardware pattern walk. */
   if (vs_key.stipple_measure) {
      const uint64_t used = varying_masks.smooth | varying_masks.flat |
                            varying_masks.noperspective;
      unsigned slot = VARYING_SLOT_VAR0;
      while (slot < VARYING_SLOT_VAR0 + MAX_VARYING &&
             (used & BITFIELD64_BIT(slot)))
         ++slot;
      if (slot >= VARYING_SLOT_VAR0 + MAX_VARYING) {
         fs_key.stipple_measure = vs_key.stipple_measure = false;
      } else {
         varying_masks.flat |= BITFIELD64_BIT(slot);
         vs_key.stipple_slot = (uint8_t) slot;
      }
   }
   if (vs_key.line_stipple_emu && ctx->gs)
      vs_key.line_stipple_emu = gs_key.line_stipple_emu =
         fs_key.line_stipple_emu = false;
   if (vs_key.line_stipple_emu) {
      const uint64_t used = varying_masks.smooth | varying_masks.flat |
                            varying_masks.noperspective;
      unsigned slot = VARYING_SLOT_VAR0;
      while (slot < VARYING_SLOT_VAR0 + MAX_VARYING &&
             (used & BITFIELD64_BIT(slot)))
         ++slot;
      if (slot >= VARYING_SLOT_VAR0 + MAX_VARYING) {
         vs_key.line_stipple_emu = gs_key.line_stipple_emu =
            fs_key.line_stipple_emu = false;
      } else {
         varying_masks.flat |= BITFIELD64_BIT(slot);
         vs_key.stipple_slot = gs_key.stipple_slot = fs_key.stipple_slot =
            (uint8_t) slot;
      }
   }
   vs_key.varying_mask = varying_masks.smooth;
   vs_key.flat_varying_mask = varying_masks.flat;
   vs_key.noperspective_varying_mask = varying_masks.noperspective;
   gs_key.varying_mask = varying_masks.smooth;
   gs_key.flat_varying_mask = varying_masks.flat;
   gs_key.noperspective_varying_mask = varying_masks.noperspective;
   fs_key.varying_mask = varying_masks.smooth;
   fs_key.flat_varying_mask = varying_masks.flat;
   fs_key.noperspective_varying_mask = varying_masks.noperspective;
   /* Producer-first numbering anchors a consumer's dense varying bases, and the
    * geometry stage sizes its SIO input window from the same set, so both sides
    * of an edge must key the same slots.  Keying the whole chain with 0 when a
    * GS exists made each stage use its own used set: the vertex stage sized its
    * ring from the three varyings it writes (20 channels) while the geometry
    * stage sized its input window from the two it reads (16), and the mismatch
    * dropped every geometry input one channel group.  Measured on
    * arb_separate_shader_objects@rendezvous_by_location-3-stages: 20/16 fails
    * with (0.212,1.0,0.071,0.0) while both aligned pairs (20/20 and 16/16, via
    * LOONG_GS_INPUT_CHANNELS / LOONG_GS_RING_WINDOW) pass. */
   const bool has_gs = ctx->gs && ctx->gs->nir;
   vs_key.producer_varying_mask = vs_output_slots;
   gs_key.producer_varying_mask = vs_output_slots;
   if (has_gs && ctx->vs && ctx->vs->nir) {
      gs_key.producer_clip_count = ctx->vs->nir->info.clip_distance_array_size;
      const bool merged_cull = ctx->vs->nir->info.cull_distance_array_size &&
                               !(ctx->vs->nir->info.outputs_written &
                                 (BITFIELD64_BIT(VARYING_SLOT_CULL_DIST0) |
                                  BITFIELD64_BIT(VARYING_SLOT_CULL_DIST1)));
      gs_key.producer_distance_payload =
          gs_key.producer_clip_count +
          (merged_cull ? ctx->vs->nir->info.cull_distance_array_size : 0);
   }
   fs_key.producer_varying_mask = has_gs ? gs_output_slots : vs_output_slots;
   enum loong_shader_status status =
      loong_shader_get_variant(ctx->vs, &vs_key, &vs, error, error_size);
   if (status != LOONG_SHADER_SUCCESS)
      return status;
   if (ctx->gs) {
      gs_key.producer_writes_point_size = vs->binary.info.writes_point_size;
      gs_key.producer_writes_position_misc =
         gs_key.producer_writes_point_size || vs->binary.info.writes_edge_flag;
      status = loong_shader_get_variant(ctx->gs, &gs_key, &gs, error,
                                        error_size);
      if (status != LOONG_SHADER_SUCCESS)
         return status;
   }
   status = loong_shader_get_variant(ctx->fs, &fs_key, &fs, error, error_size);
   if (status != LOONG_SHADER_SUCCESS)
      return status;

   /* Texture coordinate sets with GL_COORD_REPLACE are generated by the
    * rasterizer, so the fragment stage may read one the vertex stage does not
    * write. */
   const uint32_t sprite_coord_enable =
      ctx->rasterizer ? ctx->rasterizer->sprite_coord_enable : 0;
   if (!loong_shader_abi_validate_graphics_link_sprite(
          &vs->binary.info,
          gs ? &gs->binary.info : &fs->binary.info,
          sprite_coord_enable, error, error_size))
      return LOONG_SHADER_ERROR_LINK;
   if (gs &&
       !loong_shader_abi_validate_graphics_link_sprite(
          &gs->binary.info, &fs->binary.info, sprite_coord_enable, error,
          error_size))
      return LOONG_SHADER_ERROR_LINK;

   if (ctx->prepared_vs == vs && ctx->prepared_gs == gs &&
       ctx->prepared_fs == fs) {
      loong_prepared_pair_cache_store(ctx, vs_key_arg, gs_key_cmp, fs_key_arg);
      if (error && error_size)
         error[0] = '\0';
      return LOONG_SHADER_SUCCESS;
   }

   /* No BO list of its own: the shader upload BOs are already resident in the
    * batch's list (loong_draw.c adds prepared_{vs,gs,fs}->upload.bo to it for
    * every draw), and the variants hold their own references.  The list this
    * used to build cost one create plus one destroy ioctl per prepared-pair
    * change - measured with tmp/iocsnoop.so on glmark2 ideas: 52.8 BO_LIST
    * ioctls per frame against the closed driver's 5.2, and it was never handed
    * to a submission. */
   loong_context_clear_shader_pair(ctx);
   ctx->prepared_vs = vs;
   ctx->prepared_gs = gs;
   ctx->prepared_fs = fs;
   loong_prepared_pair_cache_store(ctx, vs_key_arg, gs_key_cmp, fs_key_arg);
   if (error && error_size)
      error[0] = '\0';
   return LOONG_SHADER_SUCCESS;
}

bool
loong_validate_shader_pair(const struct lco_shader_info *vs,
                           const struct lco_shader_info *fs,
                           char *error, size_t error_size)
{
   return loong_shader_abi_validate_graphics_link(vs, fs, error, error_size);
}
