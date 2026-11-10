/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_flags.h"
#include "lco_debug.h"
#include "lco_instruction_selection.h"

/* What the geometry input ring can answer for one load. */
enum lco_gs_input_answer {
   /* The vertex stage did not write gl_PointSize. */
   LCO_GS_INPUT_PSIZ,
   /* Semantic the producer never declared: Vulkan leaves the value
    * undefined, so answer zero without touching the ring. */
   LCO_GS_INPUT_ZERO,
   /* The ring channel carries the value. */
   LCO_GS_INPUT_READ,
};

/* The single source of truth for the geometry input ring channel.  The
 * ascending-read prologue and the load site must agree on it, so both call
 * this.  The plain "mapped -> 4 + 4b + c" form is not enough: the producer
 * exports the clip/cull payload position-adjacent, and a cull slot the
 * producer never wrote must fall through to the undefined branch. */
static enum lco_gs_input_answer
lco_gs_input_channel(struct lco_isel_context *ctx,
                     const nir_io_semantics semantics, unsigned component,
                     unsigned *channel)
{
   const unsigned channel_base =
       (unsigned)lco_flag_number(LCO_FLAG_GS_IN_CH_BASE);
   const bool producer_misc = ctx->options &&
                              ctx->options->abi.producer_writes_position_misc;
   if (semantics.location == VARYING_SLOT_PSIZ) {
      if (!ctx->options || !ctx->options->abi.producer_writes_point_size)
         return LCO_GS_INPUT_PSIZ;
      *channel = channel_base + 4;
      return LCO_GS_INPUT_READ;
   }
   if (semantics.location == VARYING_SLOT_POS) {
      *channel = channel_base + component;
      return LCO_GS_INPUT_READ;
   }
   if (semantics.location >= VARYING_SLOT_CLIP_DIST0 &&
       semantics.location <= VARYING_SLOT_CULL_DIST1 &&
       !(semantics.location >= VARYING_SLOT_CULL_DIST0 &&
         (!ctx->options || ctx->options->abi.producer_distance_payload <=
                               ctx->options->abi.producer_clip_count))) {
      const unsigned clip_count =
          ctx->options && ctx->options->abi.producer_clip_count
              ? ctx->options->abi.producer_clip_count
              : ctx->nir->info.clip_distance_array_size;
      const bool clip_slot = semantics.location <= VARYING_SLOT_CLIP_DIST1;
      const bool cull_packed = !(ctx->program->varying_inputs.slots &
                                 (BITFIELD64_BIT(VARYING_SLOT_CULL_DIST0) |
                                  BITFIELD64_BIT(VARYING_SLOT_CULL_DIST1)));
      const unsigned group = clip_slot
                                 ? semantics.location - VARYING_SLOT_CLIP_DIST0
                                 : semantics.location - VARYING_SLOT_CULL_DIST0;
      unsigned element = group * 4 + component;
      const unsigned slot = (clip_slot || cull_packed)
                                ? VARYING_SLOT_CLIP_DIST0
                                : VARYING_SLOT_CULL_DIST0;
      if (!clip_slot && cull_packed)
         element = clip_count + element;
      const unsigned base = ctx->program->varying_inputs.bases[slot];
      const unsigned producer_payload =
          ctx->options ? ctx->options->abi.producer_distance_payload : 0;

      (void)base;
      *channel = channel_base +
                 lco_clip_distance_position_base(producer_payload, producer_misc) +
                 element;
      return LCO_GS_INPUT_READ;
   }
   if (lco_varying_is_mapped(semantics.location)) {
      const unsigned producer_payload =
          ctx->options ? ctx->options->abi.producer_distance_payload : 0;
      const unsigned posch = lco_vertex_position_channels(
          producer_payload, producer_misc);
      *channel = channel_base +
                 lco_geometry_varying_channel(&ctx->geometry_varyings, posch,
                                               semantics.location) + component;
      return LCO_GS_INPUT_READ;
   }
   return LCO_GS_INPUT_ZERO;
}

unsigned
lco_select_gs_input_channel(struct lco_isel_context *ctx,
                            const nir_intrinsic_instr *load)
{
   unsigned channel = UINT32_MAX;
   lco_gs_input_channel(ctx, nir_intrinsic_io_semantics(load),
                        nir_intrinsic_component(load), &channel);
   return channel;
}

/* SIO0 reads must issue in ascending channel order. Plan their fixed
 * destination windows independently of the order of NIR input loads. */
static bool
lco_gs_plan_input_windows(struct lco_isel_context *ctx)
{
   if (ctx->gs_window_plan || !ctx->impl)
      return true;

   /* Both spellings of a geometry input read the same per-vertex ring, and
    * both reach lco_select_gs_load_input(), which advances the plan index once
    * per load.  Counting only load_per_vertex_input left the plan shorter than
    * the number of indices taken from it. */
   unsigned load_count = 0;
   nir_foreach_function_impl(impl, ctx->nir)
   {
      nir_foreach_block(block, impl)
      {
         nir_foreach_instr(instr, block)
         {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_op op =
                nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_load_input ||
                op == nir_intrinsic_load_per_vertex_input)
               ++load_count;
         }
      }
   }
   if (!load_count)
      return true;

   uint32_t *channels = calloc(load_count, sizeof(*channels));
   unsigned *order = calloc(load_count, sizeof(*order));
   uint8_t *issues = calloc(load_count, sizeof(*issues));
   uint16_t *vertex_ids = calloc(load_count, sizeof(*vertex_ids));
   uint16_t *locations = calloc(load_count, sizeof(*locations));
   ctx->gs_window_plan = calloc(load_count, sizeof(*ctx->gs_window_plan));
   if (!channels || !order || !issues || !vertex_ids ||
       !locations || !ctx->gs_window_plan) {
      free(channels);
      free(order);
      free(issues);
      free(vertex_ids);
      free(locations);
      free(ctx->gs_window_plan);
      ctx->gs_window_plan = NULL;
      return false;
   }
   bool success = true;
   ctx->gs_window_plan_count = load_count;
   const char *ascend_env = lco_flag_value(LCO_FLAG_GS_READ_ASCEND);
   /* Ascending is the default: u-l-i-g's SIO chapter documents that a read
    * which does not move forward in the ring stalls every later export of the
    * stage, and that stall has no fault interrupt behind it - the command
    * processor just stops fetching, which is the ring-timeout class that costs
    * a reboot. The old per-site order stays reachable for A/B through
    * LOONG_GS_NO_READ_ASCEND=1. */
   const bool ascend_requested = !lco_flag_enabled(LCO_FLAG_GS_NO_READ_ASCEND);
   /* LOONG_GS_READ_ASCEND=1 sorts every read by ring channel (u-l-i-g
    * docs/gpu/shader/sio.md); =2 instead walks one input vertex at a time,
    * channels ascending inside each vertex, for the A/B on which order the
    * SIO0 ring actually advances on. */
   const bool ascend_per_vertex =
       ascend_env && ascend_env[0] == '2' && ascend_env[1] == '\0';
   bool ascend_ok = ascend_requested;

   unsigned n = 0;
   nir_foreach_function_impl(impl, ctx->nir)
   {
      nir_foreach_block(block, impl)
      {
         nir_foreach_instr(instr, block)
         {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_op op =
                nir_instr_as_intrinsic(instr)->intrinsic;
            if (op != nir_intrinsic_load_input &&
                op != nir_intrinsic_load_per_vertex_input)
               continue;
            const nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
            const nir_io_semantics semantics = nir_intrinsic_io_semantics(load);
            const unsigned num_components = load->def.num_components;
            unsigned channel = UINT32_MAX;
            const enum lco_gs_input_answer answer = lco_gs_input_channel(
                ctx, semantics, nir_intrinsic_component(load), &channel);
            const bool is_read = answer == LCO_GS_INPUT_READ;
            const nir_const_value *const vertex_index =
                nir_src_as_const_value(load->src[0]);
            channels[n] = is_read ? channel : UINT32_MAX;
            issues[n] = is_read;
            locations[n] = (uint16_t)semantics.location;
            vertex_ids[n] = is_read && vertex_index
                                ? (uint16_t)vertex_index[0].u32
                                : UINT16_MAX;
            if (is_read) {
               /* The ascending route issues every read from the shader
                * prologue under one lane mask, so a vertex index defined
                * between two loads (non-constant), an out-of-range index, or
                * a channel outside the declared ring makes the plan fall
                * back to per-site reads - the static path keeps its own
                * diagnostics for those. */
               if (!vertex_index || vertex_index[0].u32 > 5)
                  ascend_ok = false;
               if ((channel & ~3u) + 4 > ctx->gs_input_channels ||
                   num_components > 4 - (channel & 3u))
                  ascend_ok = false;
            }
            ++n;
         }
      }
   }

   if (ascend_ok) {
      /* u-l-i-g docs/gpu/shader/sio.md: a read that does not move forward in
       * the ring stalls every later export of the stage, so the reads are
       * issued in ascending channel order even when the program loads its
       * inputs in another order.  Collect the read-issuing loads and sort
       * them by channel; the prologue then issues them in this order and the
       * load sites take the cached copies by load index. */
      unsigned read_total = 0;
      for (unsigned i = 0; i < load_count; ++i) {
         if (issues[i])
            order[read_total++] = i;
      }
      for (unsigned i = 1; i < read_total; ++i) {
         const unsigned idx = order[i];
         const unsigned quad = channels[idx] & ~3u;
         const uint32_t key = ascend_per_vertex
                                 ? ((uint32_t)vertex_ids[idx] << 16) | quad
                                 : (quad << 16) | vertex_ids[idx];
         unsigned j = i;
         while (j > 0) {
            const unsigned prev = order[j - 1];
            const unsigned prev_quad = channels[prev] & ~3u;
            const uint32_t prev_key =
                ascend_per_vertex
                   ? ((uint32_t)vertex_ids[prev] << 16) | prev_quad
                   : (prev_quad << 16) | vertex_ids[prev];
            if (prev_key <= key)
               break;
            order[j] = prev;
            --j;
         }
         order[j] = idx;
      }
      unsigned unique_total = 0;
      for (unsigned i = 0; i < read_total; ++i) {
         const unsigned load = order[i];
         if (!unique_total ||
             vertex_ids[order[unique_total - 1]] != vertex_ids[load] ||
             (channels[order[unique_total - 1]] & ~3u) !=
                (channels[load] & ~3u))
            order[unique_total++] = load;
         ctx->gs_window_plan[load] = unique_total - 1;
      }
      read_total = unique_total;
      ctx->gs_input_temps =
          calloc((size_t)MAX2(read_total, 1) * 4, sizeof(*ctx->gs_input_temps));
      ctx->gs_input_load_channel =
          calloc(load_count, sizeof(*ctx->gs_input_load_channel));
      ctx->gs_input_load_issues =
          calloc(load_count, sizeof(*ctx->gs_input_load_issues));
      ctx->gs_input_load_vertex_id =
          calloc(load_count, sizeof(*ctx->gs_input_load_vertex_id));
      ctx->gs_input_load_location =
          calloc(load_count, sizeof(*ctx->gs_input_load_location));
      ctx->gs_input_order =
          calloc(read_total ? read_total : 1, sizeof(*ctx->gs_input_order));
      if (!ctx->gs_input_temps || !ctx->gs_input_load_channel ||
          !ctx->gs_input_load_issues ||
          !ctx->gs_input_load_vertex_id || !ctx->gs_input_load_location ||
          !ctx->gs_input_order) {
         free(ctx->gs_input_temps);
         free(ctx->gs_input_load_channel);
         free(ctx->gs_input_load_issues);
         free(ctx->gs_input_load_vertex_id);
         free(ctx->gs_input_load_location);
         free(ctx->gs_input_order);
         ctx->gs_input_temps = NULL;
         ctx->gs_input_load_channel = NULL;
         ctx->gs_input_load_issues = NULL;
         ctx->gs_input_load_vertex_id = NULL;
         ctx->gs_input_load_location = NULL;
         ctx->gs_input_order = NULL;
         ctx->gs_input_ascend = false;
         success = false;
      } else {
         for (unsigned i = 0; i < load_count; ++i) {
            ctx->gs_input_load_channel[i] = channels[i];
            ctx->gs_input_load_issues[i] = issues[i];
            ctx->gs_input_load_vertex_id[i] = vertex_ids[i];
            ctx->gs_input_load_location[i] = locations[i];
         }
         for (unsigned i = 0; i < read_total; ++i)
            ctx->gs_input_order[i] = order[i];
         ctx->gs_input_read_count = read_total;
         ctx->gs_input_ascend = true;
      }
   }

   free(channels);
   free(order);
   free(issues);
   free(vertex_ids);
   free(locations);
   return success;
}

/* SIO0 c4 destinations cycle through fifteen fixed register quads. */
static unsigned
lco_gs_read_base(unsigned ordinal)
{
   if (lco_flag_enabled(LCO_FLAG_GS_READ_BASES_LINEAR))
      return ordinal == 0 ? 4u : 8u + 4u * ordinal;
   ordinal %= 15;
   return ordinal == 0 ? 4 : ordinal == 14 ? 8 : 8 + 4 * ordinal;
}

/* Read the complete aligned input quad. Partial vectors select their lanes
 * from the copy, rather than issuing one c4 request per component. Besides
 * wasting reads, the latter makes channel order regress when the next vertex
 * reads the same varying. Copy before another read reuses the fixed window.
 */
static enum lco_status
lco_gs_issue_input_read(struct lco_isel_context *ctx, gl_varying_slot location,
                        unsigned channel, unsigned components,
                        struct lco_index selector, unsigned ordinal,
                        struct lco_index copied[4], char *error,
                        size_t error_size)
{
   const unsigned quad_channel = channel & ~3u;
   if (!components || components > 4 - (channel & 3u) ||
       quad_channel + 4 > ctx->gs_input_channels)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "geometry input exceeds its SIO quad");
   unsigned read_base = lco_gs_read_base(ordinal);
   const char *read_override = lco_flag_value(LCO_FLAG_GS_READ_BASES);
   if (read_override && *read_override) {
      const char *cursor = read_override;
      for (unsigned n = 0; n <= ordinal; ++n) {
         char *end = NULL;
         unsigned long parsed = strtoul(cursor, &end, 0);
         if (!end || end == cursor || parsed > 60 || (parsed & 3))
            break;
         if (n == ordinal) {
            read_base = (unsigned)parsed;
            break;
         }
         if (*end != 0x2c)
            break;
         cursor = end + 1;
      }
   }
   struct lco_index channel_reg = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mov_imm_b32(&ctx->builder, channel_reg,
                                lco_constant(quad_channel)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to materialize the geometry channel");
   ctx->gs_read_count++;
   if (lco_debug_enabled(LCO_DEBUG_GSREAD))
      fprintf(stderr, "GSREAD n=%u loc=%d ch=%u comp=%u in_ch=%u\n",
              ctx->gs_read_count, (int)location, quad_channel, channel & 3u,
              ctx->gs_input_channels);

   /* On-demand reads can target the separator register after the prologue
    * has initialized it. Preserve the strip state across that read.
    */
   const bool preserve_separator = ctx->gs_separator.kind == LCO_INDEX_FIXED &&
      ctx->gs_separator.value >= read_base &&
      ctx->gs_separator.value < read_base + 4;
   struct lco_index separator;
   if (preserve_separator) {
      separator = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_mov_b32(&ctx->builder, separator, ctx->gs_separator))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to save the geometry separator");
   }

   struct lco_index read_dest[4];
   for (unsigned j = 0; j < 4; ++j) {
      read_dest[j] = lco_fixed(LCO_REG_VGPR, read_base + j);
      copied[j] = lco_temp(ctx->program, LCO_REG_VGPR);
   }
   /* The producer's input records occupy plane zero. */
   struct lco_instr *read = lco_build_siordrot_id_c4(
       &ctx->builder, read_dest[0], read_dest[1], read_dest[2], read_dest[3],
       channel_reg, selector, lco_constant(0),
       lco_constant(ctx->gs_input_channels));
   if (!read)
      return lco_isel_error(error, error_size,
                            lco_builder_failure(ctx),
                            "failed to build the geometry input read");
   for (unsigned j = 0; j < 4; ++j) {
      if (!lco_build_v_mov_b32(&ctx->builder, copied[j], read_dest[j]))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to copy the geometry input read");
   }
   if (preserve_separator &&
       !lco_build_v_mov_b32(&ctx->builder, ctx->gs_separator, separator))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to restore the geometry separator");
   return LCO_SUCCESS;
}

static enum lco_status
lco_gs_emit_planned_input(struct lco_isel_context *ctx, unsigned ordinal,
                          char *error, size_t error_size)
{
   const unsigned load_index = ctx->gs_input_order[ordinal];
   const unsigned channel = ctx->gs_input_load_channel[load_index];
   const unsigned vertex_id = ctx->gs_input_load_vertex_id[load_index];
   const gl_varying_slot location = ctx->gs_input_load_location[load_index];
   struct lco_index selector = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_bfe_u32(&ctx->builder, selector, ctx->gs_vertex_id,
                            lco_constant(vertex_id * 5), lco_constant(5)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to build the geometry vertex selector");
   return lco_gs_issue_input_read(ctx, location, channel & ~3u, 4, selector, ordinal,
                                  &ctx->gs_input_temps[ordinal * 4], error, error_size);
}

/* Emit the input plan once, before selecting the shader body. */
enum lco_status
lco_select_gs_prepare_input_reads(struct lco_isel_context *ctx, char *error,
                                  size_t error_size)
{
   if (lco_flag_enabled(LCO_FLAG_GS_NO_READ_ASCEND))
      return LCO_SUCCESS;
   if (!lco_gs_plan_input_windows(ctx))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to plan geometry input windows");
   if (!ctx->gs_input_ascend || ctx->gs_input_streaming ||
       ctx->gs_input_prologue_done)
      return LCO_SUCCESS;
   ctx->gs_input_prologue_done = true;
   for (unsigned i = 0; i < ctx->gs_input_read_count; ++i) {
      enum lco_status status = lco_gs_emit_planned_input(ctx, i, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }
   return LCO_SUCCESS;
}

/* Build the five-bit geometry vertex selector: constant indices fold at
 * compile time, dynamic ones clamp to the six entry-register vertices. */
static enum lco_status
lco_gs_input_selector(struct lco_isel_context *ctx,
                      nir_intrinsic_instr *intrinsic,
                      const nir_const_value *vertex_index,
                      struct lco_index *selector, char *error,
                      size_t error_size)
{
   if (vertex_index) {
      if (vertex_index[0].u32 > 5)
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "geometry input vertex index exceeds 0..5");
      (*selector) = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_bfe_u32(&ctx->builder, (*selector), ctx->gs_vertex_id,
                               lco_constant(vertex_index[0].u32 * 5),
                               lco_constant(5)))
         return lco_isel_error(
             error, error_size, lco_builder_failure(ctx),
             "failed to build the geometry vertex (*selector)");
   } else {
      struct lco_isel_value index_value;
      if (!lco_get_ssa(ctx, intrinsic->src[0].ssa, &index_value) ||
          index_value.num_components != 1 || index_value.bit_size != 32)
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "geometry input vertex index must be scalar");
      struct lco_index dynamic_index;
      enum lco_status index_status = lco_materialize_vgpr(
          ctx, index_value.components[0], &dynamic_index, error, error_size);
      if (index_status != LCO_SUCCESS)
         return index_status;
      struct lco_index bounded = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_min_u32(&ctx->builder, bounded, dynamic_index,
                               lco_constant(5)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to clamp the geometry vertex index");
      struct lco_index bit_offset = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_mul_u32(&ctx->builder, bit_offset, bounded,
                               lco_constant(5)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to scale the geometry vertex index");
      (*selector) = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_bfe_u32(&ctx->builder, (*selector), ctx->gs_vertex_id,
                               bit_offset, lco_constant(5)))
         return lco_isel_error(
             error, error_size, lco_builder_failure(ctx),
             "failed to build the dynamic vertex (*selector)");
   }
   return LCO_SUCCESS;
}

enum lco_status
lco_select_gs_load_input(struct lco_isel_context *ctx,
                         nir_intrinsic_instr *intrinsic, char *error,
                         size_t error_size)
{
   if (ctx->program->stage != MESA_SHADER_GEOMETRY)
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "geometry load_input stage mismatch");
   if (!lco_gs_plan_input_windows(ctx))
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to plan geometry input windows");
   const unsigned plan_load = ctx->gs_window_plan_load++;
   const unsigned components = intrinsic->def.num_components;
   if (!components || components > 4 || intrinsic->def.bit_size != 32) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "geometry input must be 1-4 32-bit components");
   }

   const nir_io_semantics semantics = nir_intrinsic_io_semantics(intrinsic);
   unsigned channel = 0;
   const enum lco_gs_input_answer answer = lco_gs_input_channel(
       ctx, semantics, nir_intrinsic_component(intrinsic), &channel);

   if (answer == LCO_GS_INPUT_PSIZ) {
      struct lco_isel_value value = {
          .num_components = (uint8_t)components,
          .bit_size = 32,
      };
      for (unsigned i = 0; i < components; ++i)
         value.components[i] = lco_constant(0x3f800000);
      if (!lco_set_ssa(ctx, &intrinsic->def, value))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid geometry point-size SSA definition");
      return LCO_SUCCESS;
   }

   /* The prologue caches all planned reads up front. A scheduled capture
    * issues each quad at first use, in the same order, and reuses its lanes
    * for the other components before moving on. */
   if (ctx->gs_input_ascend &&
       (!ctx->gs_input_streaming || (ctx->options && ctx->options->frontend.gs_disjoint_capture_stores)) &&
       plan_load < ctx->gs_window_plan_count &&
       ctx->gs_input_load_issues[plan_load]) {
      struct lco_isel_value value = {
          .num_components = (uint8_t)components,
          .bit_size = 32,
      };
      const unsigned quad = ctx->gs_window_plan[plan_load];
      if (ctx->gs_input_streaming && quad >= ctx->gs_read_count) {
         if (quad != ctx->gs_read_count)
            return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                                  "capture inputs are out of ring order");
         enum lco_status status = lco_gs_emit_planned_input(ctx, quad, error, error_size);
         if (status != LCO_SUCCESS)
            return status;
      }
      for (unsigned i = 0; i < components; ++i)
         value.components[i] = ctx->gs_input_temps[quad * 4 + (channel & 3u) + i];
      if (!lco_set_ssa(ctx, &intrinsic->def, value))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid geometry input SSA definition");
      return LCO_SUCCESS;
   }

   /* The vertex index rides src[0] (the per-vertex array index after
    * nir_lower_io).  Constant indices use the compact immediate bitfield
    * form.  Dynamic indices stay in the loop and are clamped to the six
    * vertices represented by the LG200 entry register before extracting the
    * five-bit selector. */
   const nir_const_value *const vertex_index =
       nir_src_as_const_value(intrinsic->src[0]);
   struct lco_index selector;
   enum lco_status selector_status = lco_gs_input_selector(
       ctx, intrinsic, vertex_index, &selector, error, error_size);
   if (selector_status != LCO_SUCCESS)
      return selector_status;

   const unsigned channel_base =
       (unsigned)lco_flag_number(LCO_FLAG_GS_IN_CH_BASE);
   if (answer == LCO_GS_INPUT_ZERO) {
      /* The preceding stage did not declare this semantic, so Vulkan leaves
       * its value undefined.  A producer that writes a dynamically indexed
       * clip/cull distance array makes the consumer enumerate the whole slot
       * chain, including slots no stage ever wrote (PRIMITIVE_ID and LAYER
       * follow CULL_DIST1).  Those loads are unreachable for a well-defined
       * shader but must still compile: answer zero rather than refusing the
       * pipeline (14 of the 66 dEQP-VK.clipping failures were
       * VK_ERROR_UNKNOWN here). */
      struct lco_isel_value value = {
          .num_components = (uint8_t)components,
          .bit_size = 32,
      };
      for (unsigned i = 0; i < components; ++i)
         value.components[i] = lco_constant(0);
      if (!lco_set_ssa(ctx, &intrinsic->def, value))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "invalid geometry input SSA definition");
      return LCO_SUCCESS;
   }

   if (lco_debug_enabled(LCO_DEBUG_GSIN))
      fprintf(stderr, "TRACE gsin loc=%d comp=%u ch=%u in_ch=%u base=%u\n",
              (int)semantics.location, nir_intrinsic_component(intrinsic),
              channel, ctx->gs_input_channels, channel_base);
   if (channel >= ctx->gs_input_channels) {

      if (lco_debug_enabled(LCO_DEBUG_GSIN))
         fprintf(stderr,
                 "TRACE gs overflow loc=%d comp=%u ch=%u in_ch=%u slots=%u "
                 "producer_clip=%u producer_payload=%u\n",
                 (int)semantics.location, nir_intrinsic_component(intrinsic),
                 channel, ctx->gs_input_channels,
                 (unsigned)util_bitcount64(ctx->program->varying_inputs.slots),
                 ctx->options ? ctx->options->abi.producer_clip_count : 0,
                 ctx->options ? ctx->options->abi.producer_distance_payload
                              : 0);
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "geometry input channel exceeds the DS ring");
   }

   struct lco_index loaded[4];

   const unsigned ordinal = ctx->gs_read_count;
   enum lco_status read_status = lco_gs_issue_input_read(
      ctx, semantics.location, channel, components, selector, ordinal, loaded,
      error, error_size);
   if (read_status != LCO_SUCCESS)
      return read_status;

   struct lco_isel_value value = {
       .num_components = components,
       .bit_size = 32,
   };
   for (unsigned i = 0; i < components; ++i)
      value.components[i] = loaded[(channel & 3u) + i];
   if (!lco_set_ssa(ctx, &intrinsic->def, value))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid geometry input SSA definition");
   return LCO_SUCCESS;
}
