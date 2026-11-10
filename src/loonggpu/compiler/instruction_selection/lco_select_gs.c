/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_exec_lower.h"
#include "lco_flags.h"
#include "lco_debug.h"
#include "lco_gs_plan.h"
#include "lco_instruction_selection.h"

/* Trace output stores, emits and cuts in block order across NIR passes. */
void lco_gs_trace_emit_order(nir_shader *nir, const char *tag);

void
lco_gs_trace_emit_order(nir_shader *nir, const char *tag)
{
   if (!nir || nir->info.stage != MESA_SHADER_GEOMETRY ||
       !lco_flag_enabled(LCO_FLAG_GS_TRACE_ORDER))
      return;

   fprintf(stderr, "ORDER %-24s ", tag);
   nir_foreach_function_impl(impl, nir)
   {
      nir_foreach_block(block, impl)
      {
         nir_foreach_instr(instr, block)
         {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
            switch (intrinsic->intrinsic) {
            case nir_intrinsic_emit_vertex:
            case nir_intrinsic_emit_vertex_with_counter:
               fputc('E', stderr);
               break;
            case nir_intrinsic_end_primitive:
            case nir_intrinsic_end_primitive_with_counter:
               fputc('X', stderr);
               break;
            case nir_intrinsic_store_output:
               /* P marks a gl_Position store: the layered shapes lose their
                * position when the store order moves it past the emits, and
                * the emit trace cannot show that without it. */
               if (nir_intrinsic_io_semantics(intrinsic).location ==
                   VARYING_SLOT_LAYER)
                  fputc('L', stderr);
               else if (nir_intrinsic_io_semantics(intrinsic).location ==
                        VARYING_SLOT_POS)
                  fputc('P', stderr);
               break;
            default:
               break;
            }
         }
      }
   }
   fputc('\n', stderr);
}

#define LCO_GS_COUNTER_VGPR 33u
#define LCO_GS_SIO1_OFFSET 0x80

static unsigned
lco_gs_varying_count(const struct lco_isel_context *ctx)
{
   return util_bitcount64(ctx->program->varying_outputs.slots);
}

static bool
lco_gs_varying_slot(const struct lco_isel_context *ctx, unsigned attribute,
                    unsigned *slot)
{

   unsigned ordinal = 0;
   for (unsigned candidate = 0; candidate < VARYING_SLOT_MAX; ++candidate) {
      if (!(ctx->program->varying_outputs.slots & BITFIELD64_BIT(candidate)))
         continue;
      if (ordinal == attribute) {
         *slot = candidate;
         return true;
      }
      ++ordinal;
   }
   return false;
}

/* Whether the varying attribute with this dense ordinal is a merged
 * clip/cull distance slot. */
static bool
lco_gs_varying_is_distance(const struct lco_isel_context *ctx,
                           unsigned attribute)
{
   unsigned slot = 0;
   if (!lco_gs_varying_slot(ctx, attribute, &slot))
      return false;
   return slot >= VARYING_SLOT_CLIP_DIST0 && slot <= VARYING_SLOT_CULL_DIST1;
}

/* Distance payload ordinals exclude ordinary varying slots. */
static unsigned
lco_gs_distance_component(const struct lco_isel_context *ctx,
                           unsigned attribute, unsigned component)
{
   unsigned slot = 0;
   const bool found = lco_gs_varying_slot(ctx, attribute, &slot);
   assert(found && lco_gs_varying_is_distance(ctx, attribute));
   const uint64_t distances = VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1 |
                              VARYING_BIT_CULL_DIST0 | VARYING_BIT_CULL_DIST1;
   return 4 * util_bitcount64(ctx->program->varying_outputs.slots & distances &
                              BITFIELD64_MASK(slot)) + component;
}

/* Distance payloads follow the position quad unless explicitly overridden. */
static bool
lco_gs_position_adjacent_distances(const struct lco_isel_context *ctx)
{

   (void)ctx;

   if (lco_flag_enabled(LCO_FLAG_GS_DIST_VARYING_PLANE))
      return false;
   return true;
}

bool
lco_gs_layer_disabled(void)
{
   const char *value = lco_flag_value(LCO_FLAG_GS_LAYER_MODE);
   return value && !strcmp(value, "none");
}

bool
lco_gs_layer_base_imm(void)
{
   const char *value = lco_flag_value(LCO_FLAG_GS_LAYER_MODE);
   return value && !strcmp(value, "baseimm");
}

#define LCO_GS_DYN_PID_SLOT 32u

/* The slot the emit names.  48 is outside the record's own channels; the
 * descriptor side band overwrites the VGPR whose number equals the slot, so
 * the trace value must be a register the recipe does not otherwise keep. */
#define LCO_GS_POINT_SIZE_SLOT 48

static enum lco_status
lco_gs_emit_point_size_slot(struct lco_isel_context *ctx,
                            char *error, size_t error_size)
{
   if (!ctx->gs_output_valid[VARYING_SLOT_PSIZ][0])
      return LCO_SUCCESS;

   /* Point size occupies the miscellaneous quad at position offset four.
    * Distance payloads must start after it, including in runtime records.
    */
   if (ctx->program->geometry_output_vertices > 1 && ctx->gs_position_quads < 2)
      return LCO_SUCCESS;

   const unsigned slot = LCO_GS_POINT_SIZE_SLOT;
   if (slot >= LCO_ABI_VISIBLE_VGPR_COUNT)
      return lco_isel_error(
          error, error_size, LCO_ERROR_UNSUPPORTED,
          "geometry point-size slot exceeds the register file");

   /* The value is copied out of the way first: the descriptor side-band
    * overwrites the VGPR whose number equals the physical slot, which may be
    * the register holding the point size itself. */
   struct lco_index raster_size;
   enum lco_status status = lco_raster_point_size(
      ctx, ctx->gs_outputs[VARYING_SLOT_PSIZ][0], &raster_size, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   struct lco_index point_size = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mov_b32(&ctx->builder, point_size, raster_size))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to copy the geometry point size");

   const unsigned psiz_block = 4 * ctx->gs_position_quads;
   const unsigned base = ctx->gs_position_descriptor_base + 4;
   struct lco_index offset = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mul_u32(&ctx->builder, offset, ctx->gs_emit_index,
                            lco_constant(psiz_block)) ||
       !lco_build_v_add_imm_u32(&ctx->builder, offset, offset,
                                lco_constant(base)) ||
       !lco_build_v_mov_b32(&ctx->builder, lco_fixed(LCO_REG_VGPR, slot),
                            offset) ||
       !lco_build_siowrrot(&ctx->builder, point_size, lco_constant(1),
                           lco_constant(ctx->gs_sio1_size - 1),
                           lco_constant(LCO_GS_SIO1_OFFSET),
                           lco_constant(slot)))
      return lco_isel_error(
          error, error_size, lco_builder_failure(ctx),
          "failed to build the runtime geometry point-size slot");
   return LCO_SUCCESS;
}

enum lco_status
lco_get_gs_primitive_id(struct lco_isel_context *ctx, struct lco_index *result,
                        bool add_segment_base, char *error, size_t error_size)
{
   if (ctx->gs_primitive_id_valid) {
      *result = ctx->gs_primitive_id;
      return LCO_SUCCESS;
   }

   const unsigned pid_vgpr =
       (unsigned)lco_flag_number(LCO_FLAG_GS_PID_VGPR);
   struct lco_index captured = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mov_b32(&ctx->builder, captured,
                            lco_fixed(LCO_REG_VGPR, pid_vgpr)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to capture the GS primitive id");
   struct lco_index fixup_dummy[3];
   struct lco_index fixup = lco_temp(ctx->program, LCO_REG_SGPR);
   for (unsigned d = 0; d < 3; ++d)
      fixup_dummy[d] = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_load_s_flat_w4(
           &ctx->builder, fixup, fixup_dummy[0], fixup_dummy[1], fixup_dummy[2],
           lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO),
           lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO + 1),
           lco_constant(LCO_ABI_GS_PRIMITIVE_ID_FIXUP_OFFSET)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to load the GS primitive-id fixup");
   struct lco_index fixup_vgpr = lco_temp(ctx->program, LCO_REG_VGPR);
   enum lco_status fixup_status =
       lco_materialize_vgpr(ctx, fixup, &fixup_vgpr, error, error_size);
   if (fixup_status != LCO_SUCCESS)
      return fixup_status;
   struct lco_index fixup_hit = lco_temp(ctx->program, LCO_REG_LANE_MASK);
   if (!lco_build_v_cmp_eq_u32(&ctx->builder, fixup_hit, captured,
                               fixup_vgpr))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to test the GS primitive-id fixup");
   struct lco_index zero_id = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mov_b32(&ctx->builder, zero_id, lco_constant(0)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to build the GS primitive-id zero");
   struct lco_index fixed = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_select_b32(&ctx->builder, fixed, zero_id, captured,
                               fixup_hit))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to fix the GS primitive id");
   if (add_segment_base) {
      /* Primitive restart is emulated by splitting the draw into one
       * submission per restart segment (loongvk_split_primitive_restart),
       * so the hardware counter restarts at every segment while Vulkan
       * numbers primitives since the start of the DRAW.  The driver packs
       * the running ordinal of the segment's first primitive into the
       * second dword of the fixup vector (0x18c) and the shader adds it
       * back.  The fixup load above already fetched that dword as the
       * first scratch output, so no extra constant load is needed. */
      struct lco_index base = lco_temp(ctx->program, LCO_REG_VGPR);
      enum lco_status base_status =
          lco_materialize_vgpr(ctx, fixup_dummy[0], &base, error, error_size);
      if (base_status != LCO_SUCCESS)
         return base_status;
      struct lco_index carry = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      struct lco_index summed = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_add_u32(&ctx->builder, summed, carry, fixed, base))
         return lco_isel_error(
             error, error_size, lco_builder_failure(ctx),
             "failed to add the GS primitive-id segment base");
      fixed = summed;
   }
   ctx->gs_primitive_id = fixed;
   ctx->gs_primitive_id_valid = true;
   *result = fixed;
   return LCO_SUCCESS;
}

/* Capture a complete GL line or triangle from the per-lane strip history.
 * The two retained vertices are ordered from newest to oldest. */
static unsigned
lco_gs_xfb_vertices_per_primitive(const struct lco_isel_context *ctx)
{
   if (!ctx->gs_xfb_assemble)
      return 1;
   switch (ctx->nir->info.gs.output_primitive) {
   case MESA_PRIM_LINE_STRIP: return 2;
   case MESA_PRIM_TRIANGLE_STRIP: return 3;
   default: return 1;
   }
}

enum lco_status
lco_gs_xfb_init(struct lco_isel_context *ctx, char *error, size_t error_size)
{
   const struct nir_xfb_info *xfb = ctx->nir->xfb_info;
   if (!xfb || !xfb->output_count || !ctx->options ||
       !ctx->options->abi.xfb_payload_offset)
      return LCO_SUCCESS;

   struct lco_index primitive_id;
   enum lco_status status =
       lco_get_gs_primitive_id(ctx, &primitive_id, false, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   /* Every emit path can use the descriptor, even if an earlier emit was
    * skipped. Load it in the prologue before any emit changes control flow.
    */
   for (unsigned o = 0; o < xfb->output_count; ++o) {
      const nir_xfb_output_info *out = &xfb->outputs[o];
      if (out->data_is_16bit)
         continue;
      struct lco_index descriptor[4];
      status = lco_xfb_payload_descriptor(ctx, out->buffer, descriptor,
                                          error, error_size);
      if (status != LCO_SUCCESS)
         return status;
   }

   const unsigned vertices = lco_gs_xfb_vertices_per_primitive(ctx);
   if (vertices == 1)
      return LCO_SUCCESS;

   struct lco_index zero = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mov_b32(&ctx->builder, zero, lco_constant(0)))
      goto failure;
   ctx->gs_xfb_run_length = zero;
   ctx->gs_xfb_record = zero;

   for (unsigned o = 0; o < xfb->output_count; ++o) {
      const nir_xfb_output_info *out = &xfb->outputs[o];
      if (out->data_is_16bit)
         continue;
      unsigned components = out->component_mask;
      while (components) {
         const unsigned c = u_bit_scan(&components);
         struct lco_index *history = ctx->gs_xfb_history[out->location][c];
         for (unsigned v = 0; v < vertices - 1; ++v)
            history[v] = zero;
      }
   }
   return LCO_SUCCESS;

failure:
   return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                         "failed to initialize geometry transform feedback");
}

static enum lco_status
lco_emit_gs_xfb_stores(struct lco_isel_context *ctx, char *error,
                       size_t error_size)
{
   const struct nir_xfb_info *xfb = ctx->nir->xfb_info;
   if (!xfb || !xfb->output_count || !ctx->options ||
       !ctx->options->abi.xfb_payload_offset || !ctx->gs_xfb_record_span)
      return LCO_SUCCESS;

   const unsigned span = ctx->gs_xfb_record_span;
   const unsigned vertices = lco_gs_xfb_vertices_per_primitive(ctx);
   struct lco_index primitive_id;
   enum lco_status status =
       lco_get_gs_primitive_id(ctx, &primitive_id, false, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   struct lco_index sites;
   status =
       lco_materialize_vgpr(ctx, lco_constant(span), &sites, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   struct lco_index scaled = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_mul_u32(&ctx->builder, scaled, primitive_id, sites))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to build the xfb primitive base");

   struct lco_index ready = {0};
   struct lco_index odd = {0};
   struct lco_index record = vertices == 1 ? ctx->gs_emit_index
                                          : ctx->gs_xfb_record;
   if (vertices > 1) {
      ready = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      if (!lco_build_v_cmp_ge_u32(&ctx->builder, ready, ctx->gs_xfb_run_length,
                                  lco_constant(vertices - 1)))
         goto failure;
   }
   if (vertices == 3) {
      struct lco_index parity = lco_temp(ctx->program, LCO_REG_VGPR);
      odd = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      if (!lco_build_v_and_b32(&ctx->builder, parity, ctx->gs_xfb_run_length,
                               lco_constant(1)) ||
          !lco_build_v_cmp_gt_u32(&ctx->builder, odd, parity, lco_constant(0)))
         goto failure;
   }

   struct lco_index first = lco_temp(ctx->program, LCO_REG_VGPR);
   struct lco_index last = first;
   if (!lco_build_v_add_u32(&ctx->builder, first,
                            lco_temp(ctx->program, LCO_REG_LANE_MASK),
                            scaled, record))
      goto failure;
   if (vertices > 1) {
      last = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_add_imm_u32(&ctx->builder, last, first,
                                   lco_constant(vertices - 1)))
         goto failure;
   }
   for (unsigned rec = 0; rec < vertices; ++rec) {
      struct lco_index record_id = first;
      if (vertices == 3 && rec < 2) {
         struct lco_index second = lco_temp(ctx->program, LCO_REG_VGPR);
         record_id = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_add_imm_u32(&ctx->builder, second, first,
                                      lco_constant(1)) ||
             !lco_build_v_select_b32(&ctx->builder, record_id,
                                     rec ? first : second,
                                     rec ? second : first, odd))
            goto failure;
      } else if (rec) {
         record_id = last;
      }

      struct lco_index descriptor[4];
      struct lco_index address = {0};
      bool address_built = false;
      unsigned address_buffer = 0;
      /* Record-budget predicate shared by every buffer's store block: an
       * out-of-range record's guard redirect points at address 0, so storing
       * it would rewrite record 0 with this emit's data.  The stores are
       * masked with an EXEC narrowing, like the vertex-path xfb stores. */
      struct lco_index xfb_lane_ok = {0};
      bool xfb_lane_ok_valid = false;
      for (unsigned o = 0; o < xfb->output_count; ++o) {
         const nir_xfb_output_info *out = &xfb->outputs[o];
         if (out->data_is_16bit)
            continue;
         if (!address_built || out->buffer != address_buffer) {
            const uint32_t stride_bytes =
                (uint32_t)xfb->buffers[out->buffer].stride;
            struct lco_index stride;
            status = lco_materialize_vgpr(ctx, lco_constant(stride_bytes),
                                          &stride, error, error_size);
            if (status != LCO_SUCCESS)
               return status;
            address = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_mul_u32(&ctx->builder, address, record_id,
                                     stride))
               return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                     "failed to build the xfb address");
            struct lco_index count_dummy[3];
            struct lco_index count = lco_temp(ctx->program, LCO_REG_SGPR);
            for (unsigned d = 0; d < 3; ++d)
               count_dummy[d] = lco_temp(ctx->program, LCO_REG_SGPR);
            if (!lco_build_load_s_flat_w4(
                    &ctx->builder, count, count_dummy[0], count_dummy[1],
                    count_dummy[2],
                    lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO),
                    lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO + 1),
                    lco_constant(LCO_ABI_XFB_RECORD_COUNT_OFFSET)))
               return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                     "failed to load the xfb record count");
            struct lco_index lane_ok =
                lco_temp(ctx->program, LCO_REG_LANE_MASK);
            if (!lco_build_v_cmp_lt_u32(&ctx->builder, lane_ok, last, count))
               return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                     "failed to build the xfb lane guard");
            if (vertices > 1) {
               struct lco_index complete = lco_temp(ctx->program, LCO_REG_LANE_MASK);
               if (!lco_build_s_and_b32(&ctx->builder, complete, lane_ok, ready))
                  goto failure;
               lane_ok = complete;
            }
            struct lco_index safe = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_mov_imm_b32(&ctx->builder, safe,
                                         lco_constant(0)))
               return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                     "failed to build the xfb safe address");
            struct lco_index selected = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_select_b32(&ctx->builder, selected, address, safe,
                                        lane_ok))
               return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                     "failed to select the xfb address");
            address = selected;
            xfb_lane_ok = lane_ok;
            xfb_lane_ok_valid = true;

            status = lco_xfb_payload_descriptor(ctx, out->buffer, descriptor,
                                                error, error_size);
            if (status != LCO_SUCCESS)
               return status;
            address_buffer = out->buffer;
            address_built = true;
         }
         unsigned component_mask = out->component_mask;
         struct lco_index store_data[4];
         uint32_t store_imm[4];
         unsigned store_count = 0;
         while (component_mask) {
            const unsigned c = u_bit_scan(&component_mask);
            struct lco_index data;
            if (rec + 1 < vertices) {
               data = ctx->gs_xfb_history[out->location][c][vertices - rec - 2];
            } else {
               if (!ctx->gs_output_valid[out->location][c])
                  continue;
               status = lco_materialize_vgpr(
                   ctx, ctx->gs_outputs[out->location][c], &data, error,
                   error_size);
               if (status != LCO_SUCCESS)
                  return status;
            }
            store_data[store_count] = data;
            store_imm[store_count] =
                (uint32_t)out->offset + (c - out->component_offset) * 4u;
            store_count++;
         }
         /* Everything is materialized above, before EXEC narrows, so no lazily
          * emitted definition is computed for a subset of the lanes. */
         struct lco_index saved_exec = {0};
         if (xfb_lane_ok_valid && !lco_lower_restrict_members(&ctx->builder, xfb_lane_ok, &saved_exec))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to narrow the xfb store mask");
         for (unsigned s = 0; s < store_count; ++s) {
            if (!lco_build_store_v_buff_b32(&ctx->builder, store_data[s],
                                            address, descriptor[0],
                                            lco_constant(store_imm[s])))
               return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                     "failed to build the xfb store");
         }
         if (xfb_lane_ok_valid && !lco_lower_restore_members(&ctx->builder, saved_exec))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to restore the xfb store mask");
      }
   }

   if (vertices > 1) {
      struct lco_index next = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index next_length = lco_temp(ctx->program, LCO_REG_VGPR);
      struct lco_index advance = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_add_imm_u32(&ctx->builder, next, record,
                                   lco_constant(vertices)) ||
          !lco_build_v_select_b32(&ctx->builder, advance, next, record, ready) ||
          !lco_build_v_add_imm_u32(&ctx->builder, next_length, ctx->gs_xfb_run_length,
                                   lco_constant(1)))
         goto failure;
      ctx->gs_xfb_record = advance;
      ctx->gs_xfb_run_length = next_length;

      for (unsigned slot = 0; slot < VARYING_SLOT_MAX; ++slot) {
         for (unsigned c = 0; c < 4; ++c) {
            struct lco_index *history = ctx->gs_xfb_history[slot][c];
            if (history[0].kind == LCO_INDEX_UNDEF)
               continue;
            if (vertices == 3)
               history[1] = history[0];
            struct lco_index value = ctx->gs_output_valid[slot][c]
               ? ctx->gs_outputs[slot][c] : lco_constant(0);
            struct lco_index vgpr;
            status = lco_materialize_vgpr(ctx, value, &vgpr, error, error_size);
            if (status != LCO_SUCCESS)
               return status;
            history[0] = vgpr;
         }
      }
   }
   return LCO_SUCCESS;

failure:
   return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                         "failed to assemble geometry transform feedback");
}

/* The descriptor bases are per stage. The shader computes the position,
 * varying and separator addresses for each emitted vertex at runtime. */
#define LCO_GS_DYN_GA_SGPR 0u  /* v_emit GA window selector      */
#define LCO_GS_DYN_GK_VGPR 45u /* v_emit emit-index VGPR */
/* Per-emit cut state.  Stage-1 hardware A/B (analysis/lg200_gs_dev.md 21:05)
 * proved v_emit3's VJ operand must name the VGPR carrying the separator
 * payload written after the emit: VJ=34 with the separator staged in v35
 * renders black.  The separator descriptor advances for each completed primitive. */
#define LCO_GS_DYN_SEP_SLOT 33u /* separator descriptor VGPR + slot */
/* LCO_GS_DYN_SEP_VGPR lives in lco_instruction_selection.h: the block-0
 * prologue seeds it once for the whole shader. */
#define LCO_GS_DYN_SEP_SLOT_OPT                                                \
   ((unsigned)lco_flag_number_or(LCO_FLAG_GS_DYN_SEP_SLOT,                    \
                                   LCO_GS_DYN_SEP_SLOT))

/* LCO_GS_DYN_PID_SLOT (primitive-id descriptor VGPR) is defined next to the
 * layer machine constants above: the layer special-payload probe uses it. */

static unsigned
lco_gs_distance_slot(unsigned distance)
{
   return 2 * (4 + distance);
}

static unsigned
lco_gs_dyn_channel(const struct lco_isel_context *ctx, unsigned group,
                   unsigned component)
{
   /* Keep ordinary output descriptors separate from the position-adjacent
    * distance descriptors and the stream control registers. */
   const unsigned descriptor_quads = 16;
   const unsigned ordinal = (group % descriptor_quads) * 4 + component % 4;
   const unsigned distance_end = lco_gs_position_adjacent_distances(ctx)
      ? lco_gs_distance_slot(4 * ctx->gs_distance_groups)
      : lco_gs_distance_slot(0);
   unsigned usable = 0;
   for (unsigned slot = 9; slot < LCO_ABI_VISIBLE_VGPR_COUNT; ++slot) {
      const bool distance_slot = slot < distance_end && !(slot & 1);
      const bool control_slot =
         slot >= LCO_GS_DYN_SEP_SLOT && slot <= LCO_GS_POINT_SIZE_SLOT;
      if (distance_slot || control_slot)
         continue;
      if (usable == ordinal)
         return slot;
      ++usable;
   }
   return UINT_MAX;
}

/* Layer replay retains some nonmatching records to maintain the output stream.
 * Give those records a null homogeneous position. A Cartesian origin with
 * w = 1 can form a visible triangle with vertices retained by the strip window.
 */
static enum lco_status
lco_gs_dynamic_recipe_cull(struct lco_isel_context *ctx,
                           unsigned count, const struct lco_index *write_values,
                           struct lco_index *cull_values, bool *culled,
                           char *error, size_t error_size)
{
   *culled = false;

   if (ctx->options && ctx->options->abi.layer_filter_offset != 0 &&
       lco_flag_number(LCO_FLAG_GS_LAYER_GUARD_LEVEL) >= 1 &&
       lco_flag_number(LCO_FLAG_GS_LAYER_CULL) != 0 &&
       ctx->gs_output_valid[VARYING_SLOT_LAYER][0]) {
      struct lco_index zero = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_mov_b32(&ctx->builder, zero, lco_constant(0)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build the dynamic layer fallback");
      struct lco_index filter = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index scratch_s[3];
      for (unsigned i = 0; i < ARRAY_SIZE(scratch_s); ++i)
         scratch_s[i] = lco_temp(ctx->program, LCO_REG_SGPR);
      struct lco_index filter_vgpr, layer_vgpr;
      struct lco_index keep = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      if (!lco_build_load_s_flat_w4(
              &ctx->builder, scratch_s[0], scratch_s[1], scratch_s[2], filter,
              lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO),
              lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO + 1),
              lco_constant(LCO_ABI_LAYER_FILTER_QUAD_OFFSET)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to load the dynamic layer filter");
      enum lco_status cull_status =
          lco_materialize_vgpr(ctx, filter, &filter_vgpr, error, error_size);
      if (cull_status == LCO_SUCCESS)
         cull_status =
             lco_materialize_vgpr(ctx, ctx->gs_outputs[VARYING_SLOT_LAYER][0],
                                  &layer_vgpr, error, error_size);
      if (cull_status != LCO_SUCCESS)
         return cull_status;
      if (!lco_build_v_cmp_eq_u32(&ctx->builder, keep, layer_vgpr, filter_vgpr))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build the dynamic layer compare");
      for (unsigned component = 0; component < count; ++component) {
         if (component >= 4) {
            cull_values[component] = write_values[component];
            continue;
         }
         struct lco_index culled = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_select_b32(&ctx->builder, culled,
                                     write_values[component],
                                     zero, keep))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to build the dynamic layer cull");
         cull_values[component] = culled;
      }
      *culled = true;
   }
   return LCO_SUCCESS;
}

/* Close the dynamic emit recipe: the GA argument, the point-size slot, the
 * per-emit index publication, v_emit2/3, the separator cut, the optional
 * probe padding and the counter advance. */
static enum lco_status
lco_gs_dynamic_recipe_finish(struct lco_isel_context *ctx,
                             unsigned dyn_varying_count,
                             struct lco_index vary_quad_s, char *error,
                             size_t error_size)
{
   /* GA addresses the final varying component in the runtime record row. */
   const unsigned ga_value =
       ctx->gs_varying_descriptor_base +
       4 * (dyn_varying_count ? dyn_varying_count - 1 : 0) + 3;
   if (!lco_build_s_add_imm_u32(&ctx->builder,
                                lco_fixed(LCO_REG_SGPR, LCO_GS_DYN_GA_SGPR),
                                vary_quad_s, lco_constant(ga_value)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to build the dynamic emit argument");

   /* Point size rides the same record as the position vector, so its
    * write belongs next to the position descriptors and ahead of the
    * emit.  This recipe serves every emit ordinal, so the descriptor is
    * derived from the runtime counter. */
   enum lco_status psize_status = lco_gs_emit_point_size_slot(
       ctx, error, error_size);
   if (psize_status != LCO_SUCCESS)
      return psize_status;

   /* Publish the per-emit index in the GK register (closed captures
    * place the emit index in a low VGPR before every emit). */
   if (!lco_build_v_mov_b32(&ctx->builder,
                            lco_fixed(LCO_REG_VGPR, LCO_GS_DYN_GK_VGPR),
                            ctx->gs_emit_index))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to publish the dynamic emit index");

   const unsigned sep_slot = ctx->gs_separator.value == LCO_GS_DYN_SEP_VGPR
                                ? LCO_GS_DYN_SEP_SLOT_OPT : 0u;
   struct lco_instr *emit =
       (ctx->nir->info.gs.output_primitive == MESA_PRIM_TRIANGLE_STRIP
            ? lco_build_v_emit3
            : lco_build_v_emit2)(
           &ctx->builder, lco_fixed(LCO_REG_VGPR, LCO_GS_DYN_GK_VGPR),
           lco_fixed(LCO_REG_SGPR, LCO_GS_DYN_GA_SGPR), ctx->gs_separator);
   if (!emit)
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to build the dynamic emit");

   /* v_emit returns the lanes with a complete primitive in GA. Their
    * connectivity records are dense even when a strip starts or restarts.
    * Vertex attributes still use the per-invocation vertex ordinal. */
   const bool strip = ctx->nir->info.gs.output_primitive != MESA_PRIM_POINTS;
   const struct lco_index exec = ctx->program->selection_exec;
   const struct lco_index saved_exec = lco_fixed(LCO_REG_SGPR, 11);
   /* This constant dies at the AND. Pinning s10 for it also removes that
    * register from lane-mask allocation across surrounding NIR branches.
    */
   struct lco_index separator_mask = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_mov_imm_b32(&ctx->builder, separator_mask,
                                lco_constant(0xfcffffff)) ||
       !lco_build_v_and_b32(&ctx->builder, ctx->gs_separator,
                            ctx->gs_separator,
                            separator_mask))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to mask the dynamic emit separator");
   if (strip &&
       (!lco_build_s_mov_b32(&ctx->builder, saved_exec, exec) ||
        !lco_build_s_and_b32(&ctx->builder, exec,
                             lco_fixed(LCO_REG_SGPR, LCO_GS_DYN_GA_SGPR), exec)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to gate the dynamic emit separator");
   if (!lco_build_v_mov_b32(&ctx->builder, lco_fixed(LCO_REG_VGPR, sep_slot),
                            ctx->gs_primitive_count) ||
       !lco_build_siowrrot(&ctx->builder, ctx->gs_separator,
                           lco_constant(1), lco_constant(ctx->gs_sio1_size - 1),
                           lco_constant(LCO_GS_SIO1_OFFSET),
                           lco_constant(sep_slot)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to write the dynamic emit separator");
   if (strip &&
       (!lco_build_v_add_imm_u32(&ctx->builder, ctx->gs_primitive_count,
                                 ctx->gs_primitive_count, lco_constant(1)) ||
        !lco_build_s_mov_b32(&ctx->builder, exec, saved_exec)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to restore the dynamic emit mask");

   /* Advance the counter: emit_index = emit_index + 1. */
   struct lco_index next = lco_temp(ctx->program, LCO_REG_VGPR);
   if (!lco_build_v_add_imm_u32(&ctx->builder, next, ctx->gs_emit_index,
                                lco_constant(1)) ||
       !lco_build_p_copy(&ctx->builder, ctx->gs_emit_index, next))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to advance the dynamic emit index");

   return LCO_SUCCESS;
}

/* An unconditional emit site has a fixed ordinal within the invocation,
 * including across strip cuts. Its SIO1 channel fits the immediate form
 * whenever the window fits the 12-bit channel field. */
static bool
lco_gs_write_channel(struct lco_isel_context *ctx, struct lco_index value,
                     struct lco_index row, unsigned stride, unsigned offset, unsigned slot)
{
   struct lco_index channels = lco_constant(ctx->gs_sio1_size - 1);
   struct lco_index stream_offset = lco_constant(LCO_GS_SIO1_OFFSET);
   unsigned channel = ctx->gs_emit_count * stride + offset;
   if (ctx->program->geometry_static_emit && channel <= 0xfff) {
      return lco_build_siowrrot_imm(&ctx->builder, value, lco_constant(1),
                                    channels, stream_offset, lco_constant(channel));
   }

   struct lco_index desc = lco_temp(ctx->program, LCO_REG_SGPR);
   return lco_build_s_add_imm_u32(&ctx->builder, desc, row, lco_constant(offset)) &&
          lco_build_v_mov_b32(&ctx->builder, lco_fixed(LCO_REG_VGPR, slot), desc) &&
          lco_build_siowrrot(&ctx->builder, value, lco_constant(1), channels,
                             stream_offset, lco_constant(slot));
}

/* Write one ordinal under the mask of lanes that own this record row. */
static enum lco_status
lco_gs_write_vertex(struct lco_isel_context *ctx, const struct lco_index *values,
                    unsigned count, struct lco_index ordinal_s,
                    char *error, size_t error_size)
{
   struct lco_index quad_s = lco_temp(ctx->program, LCO_REG_SGPR);
   if (!lco_build_s_mul_i32(&ctx->builder, quad_s, ordinal_s,
                            lco_constant(4 * ctx->gs_position_quads)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to scale the dynamic emit index");

   const unsigned dyn_varying_count = (count - 4) / 4;
   struct lco_index vary_quad_s = quad_s;
   if (ctx->gs_varying_row != 4 * ctx->gs_position_quads) {
      vary_quad_s = lco_temp(ctx->program, LCO_REG_SGPR);
      const struct lco_index stride = lco_constant(ctx->gs_varying_row);
      /* A wide varying plane needs a stride beyond the inline selector. */
      struct lco_instr *scale = ctx->gs_varying_row > 64
         ? lco_build_s_mul_imm_i32(&ctx->builder, vary_quad_s, ordinal_s, stride)
         : lco_build_s_mul_i32(&ctx->builder, vary_quad_s, ordinal_s, stride);
      if (!scale)
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to scale the dynamic varying quad");
   }

   const struct lco_index *write_values = values;

   /* Layer replay keeps the record stream dense and clips vertices on
    * other framebuffer layers through their homogeneous position. */
   struct lco_index cull_values[4 + 4 * LCO_GS_MAX_VARYINGS];
   bool culled = false;
   enum lco_status cull_status =
       lco_gs_dynamic_recipe_cull(ctx, count, write_values,
                                  cull_values, &culled, error, error_size);
   if (cull_status != LCO_SUCCESS)
      return cull_status;
   if (culled)
      write_values = cull_values;

   const unsigned depth_mask = lco_depth_plane_mask(lco_clip_cull_payload_count(ctx->nir),
      lco_appended_depth_planes(ctx->nir, ctx->options), ctx->program->reused_depth_plane_mask);
   const unsigned distance_base = ctx->gs_position_descriptor_base +
      ((ctx->gs_distance_groups == 1 && ctx->gs_position_quads > 2)
         ? 8 : lco_gs_distance_offset(ctx->gs_distance_groups));
   u_foreach_bit(channel, depth_mask) {
      const bool far = channel != (unsigned)ffs(depth_mask) - 1;
      struct lco_index scaled;
      enum lco_status status = lco_build_depth_distance(ctx, write_values[3], write_values[2],
                                                       far, &scaled, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      if (!lco_gs_write_channel(ctx, scaled, quad_s, 4 * ctx->gs_position_quads,
                                distance_base + channel, lco_gs_distance_slot(channel)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to export geometry depth-plane distance");
   }

   for (unsigned component = 0; component < count; ++component) {
      const bool position = component < 4;
      const unsigned varying_component = component - 4;

      const unsigned varying_index = varying_component / 4;

      /* Stage this descriptor in the VGPR named by the SIO1 write. */
      const unsigned slot =
          lco_gs_dyn_channel(ctx, position ? 0 : 1 + varying_index,
                             position ? component : varying_component);
      if (slot == UINT_MAX)
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "geometry output descriptor pool is exhausted");

      /* Semantic descriptor written to the side-band VGPR (the VGPR
       * whose number equals the physical slot): position =
       * gs_position_descriptor_base + 4*emit + c, varying =
       * descriptor_base + 4*N*emit + 4*attribute + c.  VOP inline
       * constants only encode 0..64 (lco_vop_constant_selector), so the
       * per-emit base is computed once per plane in a VGPR and each
       * component adds its small compile-time offset (0..3). */
      const unsigned base = position ? ctx->gs_position_descriptor_base
                                     : ctx->gs_varying_descriptor_base;
      const unsigned component_offset =
          position ? component
                   : 4 * varying_index + (unsigned)(varying_component % 4);
      /* Trace runtime payload channels and descriptor offsets. */
      if (lco_flag_number(LCO_FLAG_GS_TRACE_EMIT3))
         fprintf(stderr,
                 "loongc: dyn emit site=%u comp=%u slot=%u payload=t%u/%d "
                 "desc_offset=%u culled=%d\n",
                 (unsigned)ctx->gs_emit_count, component, slot,
                 write_values[component].value,
                 (int)write_values[component].reg_class,
                 base + component_offset, (int)culled);
      /* Clipping consumes the position-adjacent distance payload.  Emit it
       * before the ordinary varying copy, matching the static record route.
       * SIO1 consumes descriptor writes asynchronously, so this order keeps
       * the fixed-function distance slot ahead of the interpolation copy
       * when both copies share the same dynamic recipe. */
      if (!position && lco_gs_position_adjacent_distances(ctx) &&
          lco_gs_varying_is_distance(ctx, varying_index)) {
         const unsigned distance = lco_gs_distance_component(
            ctx, varying_index, varying_component % 4);
         const unsigned distance_slot = lco_gs_distance_slot(distance);
         struct lco_index raster_value = ctx->gs_clip_distance_mask & BITFIELD_BIT(distance)
            ? ctx->gs_clip_distances[distance] : write_values[component];
         if (!(depth_mask & BITFIELD_BIT(distance)) &&
             !lco_gs_write_channel(ctx, raster_value, quad_s, 4 * ctx->gs_position_quads,
                                   distance_base + distance, distance_slot))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to export runtime geometry distances");
      }

      /* Interpolation consumes the ordinary varying copy as well as the
       * position-adjacent distance payload above. */
      if (!lco_gs_write_channel(ctx, write_values[component], position ? quad_s : vary_quad_s,
                                position ? 4 * ctx->gs_position_quads : ctx->gs_varying_row,
                                base + component_offset, slot))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build the dynamic output slot");

      if (component == 3 &&
          ctx->gs_output_valid[VARYING_SLOT_PRIMITIVE_ID][0] &&
          lco_flag_value(LCO_FLAG_GS_PID)) {
         struct lco_index pid_desc = lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_build_s_mov_imm_b32(&ctx->builder, pid_desc,
                                      lco_constant(0)) ||
             !lco_build_v_mov_b32(&ctx->builder,
                                  lco_fixed(LCO_REG_VGPR, LCO_GS_DYN_PID_SLOT),
                                  pid_desc) ||
             !lco_build_siowrrot(
                 &ctx->builder, ctx->gs_outputs[VARYING_SLOT_PRIMITIVE_ID][0],
                 lco_constant(1), lco_constant(ctx->gs_sio1_size - 1),
                 lco_constant(LCO_GS_SIO1_OFFSET | 0x20),
                 lco_constant(LCO_GS_DYN_PID_SLOT)))
            return lco_isel_error(
                error, error_size, lco_builder_failure(ctx),
                "failed to build the dynamic primitive-id write");
      }
   }

   return lco_gs_dynamic_recipe_finish(ctx, dyn_varying_count, vary_quad_s,
                                       error, error_size);
}

/* Select the nonempty group matching the first participating lane. */
static bool
lco_gs_group_by(struct lco_isel_context *ctx, struct lco_index key,
                struct lco_index first)
{
   /* firstv2s and the compare read the same gate. The compare already
    * clears every non-participating lane, including on the second key. */
   struct lco_index matches = lco_temp(ctx->program, LCO_REG_LANE_MASK);
   struct lco_index exec = ctx->program->selection_exec;
   return lco_build_v_firstv2s_b32(&ctx->builder, first, key) &&
          lco_build_v_cmp_eq_u32(&ctx->builder, matches, first, key) &&
          lco_build_s_mov_b32(&ctx->builder, exec, matches);
}

static enum lco_status
lco_gs_emit_dynamic_recipe(struct lco_isel_context *ctx,
                           const struct lco_index *values, unsigned count,
                           char *error, size_t error_size)
{
   const unsigned declared = ctx->program->geometry_output_vertices;
   if (lco_flag_enabled(LCO_FLAG_GS_TRACE_ROUTE))
      fprintf(stderr,
              "loongc: gs route=dynamic-recipe varying=%u sites=%u declared=%u "
              "vin=%u\n",
              lco_gs_varying_count(ctx), ctx->gs_emit_sites, declared,
              ctx->nir->info.gs.vertices_in);
   const bool grouped = !ctx->program->geometry_uniform_emit;
   struct lco_index exec = ctx->program->selection_exec;
   struct lco_index saved = {0}, pending = {0};
   struct lco_block *loop = NULL, *join = NULL;
   const bool needs_clamp = !ctx->program->geometry_static_emit ||
                            ctx->gs_emit_sites > declared;
   if (needs_clamp) {
      struct lco_block *check = lco_program_create_block(ctx->program);
      struct lco_block *body = lco_program_create_block(ctx->program);
      if (grouped)
         loop = lco_program_create_block(ctx->program);
      join = lco_program_create_block(ctx->program);
      if (!check || !body || !join || (grouped && !loop))
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to allocate the dynamic emit blocks");

      /* Branch the current block into the clamp-check block; the
       * check block falls through into the recipe body block. */
      if (!lco_build_b(&ctx->builder, lco_constant(check->index)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to enter the dynamic emit recipe");
      ctx->builder = lco_builder_init(ctx->program, check);

      if (grouped) {
         saved = lco_temp(ctx->program, LCO_REG_SGPR);
         pending = lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_build_s_mov_b32(&ctx->builder, saved, exec))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to save the geometry emit mask");
      }

      struct lco_index under = lco_temp(ctx->program, LCO_REG_LANE_MASK);
      struct lco_index declared_reg = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_mov_imm_b32(&ctx->builder, declared_reg,
                                   lco_constant(declared)) ||
          !lco_build_v_cmp_lt_u32(&ctx->builder, under, ctx->gs_emit_index,
                                  declared_reg) ||
          (grouped && !lco_build_p_copy(&ctx->builder, pending, under)) ||
          !lco_build_czb(&ctx->builder, under,
                         lco_constant(join->index))) {
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to build the dynamic emit clamp");
      }
      ctx->builder = lco_builder_init(ctx->program, body);
      if (grouped && !lco_build_s_mov_b32(&ctx->builder, exec, pending))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to apply the geometry emit budget");
   }

   /* Transform-feedback records belong inside the clamp: skipped emits
    * (emit ordinal >= declared) must not touch the XFB ring, and their
    * record id keys off the runtime emit ordinal. */
   enum lco_status status = lco_emit_gs_xfb_stores(ctx, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   struct lco_index ordinal_s = lco_temp(ctx->program, LCO_REG_SGPR);
   if (grouped) {
      if (!lco_build_b(&ctx->builder, lco_constant(loop->index)))
         goto group_failure;
      ctx->builder = lco_builder_init(ctx->program, loop);
      if (!lco_build_s_mov_b32(&ctx->builder, exec, pending) ||
          !lco_gs_group_by(ctx, ctx->gs_emit_index, ordinal_s))
         goto group_failure;
      if (ctx->nir->info.gs.output_primitive != MESA_PRIM_POINTS) {
         struct lco_index first = lco_temp(ctx->program, LCO_REG_SGPR);
         if (!lco_gs_group_by(ctx, ctx->gs_separator, first))
            goto group_failure;
      }
      /* Remove the group while its predicate is current. v_emit and the
       * separator recipe can subsequently modify their operands. */
      struct lco_index remaining = lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_andn2_b32(&ctx->builder, remaining, pending, exec) ||
          !lco_build_p_copy(&ctx->builder, pending, remaining))
         goto group_failure;
   } else if (!lco_build_v_firstv2s_b32(&ctx->builder, ordinal_s, ctx->gs_emit_index)) {
      goto group_failure;
   }
   status = lco_gs_write_vertex(ctx, values, count, ordinal_s, error, error_size);
   if (status != LCO_SUCCESS)
      return status;
   if (grouped) {
      if (!lco_build_cb(&ctx->builder, pending, lco_constant(loop->index)))
         goto group_failure;
   } else if (join && !lco_build_b(&ctx->builder, lco_constant(join->index))) {
      goto group_failure;
   }
   if (join)
      ctx->builder = lco_builder_init(ctx->program, join);
   if (grouped && !lco_build_s_mov_b32(&ctx->builder, exec, saved))
      goto group_failure;
   return LCO_SUCCESS;

group_failure:
   return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                         "failed to select the geometry emit group");
}

enum lco_status
lco_select_gs_emit_vertex(struct lco_isel_context *ctx, char *error,
                          size_t error_size)
{
   const unsigned varying_count = lco_gs_varying_count(ctx);
   struct lco_index values[4 + 4 * LCO_GS_MAX_VARYINGS];
   struct lco_index zero = {0};
   bool have_zero = false;
   for (unsigned i = 0; i < 4; ++i) {
      if (ctx->gs_output_valid[VARYING_SLOT_POS][i]) {
         values[i] = ctx->gs_outputs[VARYING_SLOT_POS][i];
         continue;
      }
      /* GL leaves gl_Position undefined when a shader emits without
       * writing it.  The transform-feedback path needs a real value and
       * the XFB tests rely on zeros; when the emit can rasterize, the
       * substitute has to sit OUTSIDE the clip volume instead: measured on
       * dEQP-VK.geometry.layered.2d_array.12_36_6.render_different_content,
       * whose layer 0 must stay empty - with zeros the two-primitive
       * prefix put a point at the origin there (R530).  x = y = 2 with
       * w = 1 is outside -w <= x,y <= w, so nothing rasterizes. */
      if (lco_flag_enabled(LCO_FLAG_GS_OFFSCREEN_POS) &&
          !ctx->nir->xfb_info) {
         static const uint32_t offscreen[4] = {0x40000000u, 0x40000000u, 0u,
                                               0x3f800000u};
         values[i] = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_mov_b32(&ctx->builder, values[i],
                                  lco_constant(offscreen[i])))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to build the offscreen position");
         continue;
      }
      if (!have_zero) {
         zero = lco_temp(ctx->program, LCO_REG_VGPR);
         if (!lco_build_v_mov_b32(&ctx->builder, zero, lco_constant(0)))
            return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                                  "failed to build the geometry zero");
         have_zero = true;
      }
      values[i] = zero;
   }
   for (unsigned attribute = 0; attribute < varying_count; ++attribute) {
      unsigned varying_slot;
      if (!lco_gs_varying_slot(ctx, attribute, &varying_slot))
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "geometry varying bases are not dense");
      for (unsigned i = 0; i < 4; ++i) {
         if (ctx->gs_output_valid[varying_slot][i]) {
            values[4 + attribute * 4 + i] = ctx->gs_outputs[varying_slot][i];
            continue;
         }
         if (!have_zero) {
            zero = lco_temp(ctx->program, LCO_REG_VGPR);
            if (!lco_build_v_mov_b32(&ctx->builder, zero, lco_constant(0)))
               return lco_isel_error(error, error_size,
                                     lco_builder_failure(ctx),
                                     "failed to build the geometry zero");
            have_zero = true;
         }
         values[4 + attribute * 4 + i] = zero;
      }
   }
   if (lco_flag_enabled(LCO_FLAG_GS_TRACE_SITES)) {
      fprintf(stderr,
              "gsdyn site=%u pos_valid=%d%d%d%d varyings=%u kinds=%c%c%c%c",
              ctx->gs_emit_count, ctx->gs_output_valid[VARYING_SLOT_POS][0],
              ctx->gs_output_valid[VARYING_SLOT_POS][1],
              ctx->gs_output_valid[VARYING_SLOT_POS][2],
              ctx->gs_output_valid[VARYING_SLOT_POS][3], varying_count,
              values[0].kind == LCO_INDEX_TEMP ? 't' : 'c',
              values[1].kind == LCO_INDEX_TEMP ? 't' : 'c',
              values[2].kind == LCO_INDEX_TEMP ? 't' : 'c',
              values[3].kind == LCO_INDEX_TEMP ? 't' : 'c');
      fputc(10, stderr);
   }
   enum lco_status status = lco_gs_emit_dynamic_recipe(
       ctx, values, 4 + 4 * varying_count, error, error_size);
   if (status == LCO_SUCCESS)
      ctx->gs_emit_count++;
   return status;
}

enum lco_status
lco_select_gs_end_primitive(struct lco_isel_context *ctx, char *error,
                            size_t error_size)
{
   if (ctx->nir->info.gs.output_primitive == MESA_PRIM_POINTS)
      return LCO_SUCCESS;

   if (!lco_build_v_mov_b32(&ctx->builder, ctx->gs_separator, lco_constant(0)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to reset the geometry cut payload");
   if (ctx->gs_xfb_run_length.kind != LCO_INDEX_UNDEF) {
      struct lco_index zero = lco_temp(ctx->program, LCO_REG_VGPR);
      if (!lco_build_v_mov_b32(&ctx->builder, zero, lco_constant(0)))
         return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                               "failed to reset the transform feedback strip");
      ctx->gs_xfb_run_length = zero;
   }
   return LCO_SUCCESS;
}

/* Complete output primitives produced by `n` vertices of one
 * EndPrimitive-delimited run of `prim`.  A run closes at EndPrimitive and at
 * the end of the invocation, so a strip of n vertices is n-2 triangles
 * (n-1 lines) rather than floor(n/3); the list topologies are not valid GS
 * outputs but are handled for completeness.  Kept local so the shared
 * compiler does not depend on the gallium u_prim helper (loongvk links this
 * code too). */
unsigned
lco_gs_run_primitives(enum mesa_prim prim, unsigned n)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return n;
   case MESA_PRIM_LINES:
      return n / 2;
   case MESA_PRIM_LINE_LOOP:
      return n >= 2 ? n : 0;
   case MESA_PRIM_LINE_STRIP:
      return n >= 2 ? n - 1 : 0;
   default:
      return n >= 3 ? n - 2 : 0;
   }
}

/* Transform-feedback records one closed run of `n` emitted vertices of
 * `prim` consumes once the vertices are assembled into output primitives:
 * every output primitive contributes one record per vertex. */
static unsigned
lco_gs_run_records(enum mesa_prim prim, unsigned n)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return n;
   case MESA_PRIM_LINE_STRIP:
      return n >= 2 ? 2 * (n - 1) : 0;
   case MESA_PRIM_TRIANGLE_STRIP:
      return n >= 3 ? 3 * (n - 2) : 0;
   default:
      /* Not a valid geometry output topology; the raw per-site order is
       * kept, so one record per emitted vertex. */
      return n;
   }
}

/* Account for the complete primitives in the current strip. */
void
lco_gs_close_run(struct lco_gs_emit_count *count)
{
   count->primitives +=
       lco_gs_run_primitives(count->output_primitive, count->run_vertices);
   count->records += count->assemble
      ? lco_gs_run_records(count->output_primitive, count->run_vertices)
      : count->run_vertices;
   count->run_vertices = 0;
}

/* Records one geometry-shader invocation stores with its emitted vertices
 * assembled into output primitives.  Mirrors the counting walk the compile
 * path uses, so a caller that has not prepared the variant yet still derives
 * the same span. */
unsigned
lco_gs_xfb_record_span_from_nir(nir_shader *nir)
{
   if (!nir || nir->info.stage != MESA_SHADER_GEOMETRY)
      return 0;
   struct lco_gs_emit_count count = {0};
   count.output_primitive = nir->info.gs.output_primitive;
   count.assemble = true;
   lco_gs_cf_count_emits(&nir_shader_get_entrypoint(nir)->body, false, false, &count);
   lco_gs_close_run(&count);
   return count.dynamic || count.conditional ? 0 : count.records;
}

void
lco_gs_cf_count_emits(struct exec_list *cf_list, bool in_loop, bool in_if,
                      struct lco_gs_emit_count *count)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list)
   {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block)
         {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
            count->reads_primitive_id |= intrinsic->intrinsic == nir_intrinsic_load_primitive_id;
            if (intrinsic->intrinsic != nir_intrinsic_emit_vertex &&
                intrinsic->intrinsic !=
                    nir_intrinsic_emit_vertex_with_counter &&
                intrinsic->intrinsic != nir_intrinsic_end_primitive &&
                intrinsic->intrinsic !=
                    nir_intrinsic_end_primitive_with_counter)
               continue;
            count->conditional |= in_if;
            if (in_loop) {
               count->dynamic = true;
            } else if (intrinsic->intrinsic == nir_intrinsic_emit_vertex ||
                       intrinsic->intrinsic ==
                           nir_intrinsic_emit_vertex_with_counter) {
               count->sites++;
               count->run_vertices++;
            } else {
               /* EndPrimitive closes the current strip/fan: bank its
                * complete primitives and its assembled records, then start
                * a new run (lco_gs_close_run does both). */
               lco_gs_close_run(count);
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         lco_gs_cf_count_emits(&nif->then_list, in_loop, true, count);
         lco_gs_cf_count_emits(&nif->else_list, in_loop, true, count);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         lco_gs_cf_count_emits(&loop->body, true, in_if, count);
         /* A continue construct can change the emitted stream per iteration
          * even when the loop body has no emits or cuts. */
         lco_gs_cf_count_emits(&loop->continue_list, true, in_if, count);
         break;
      }
      default:
         break;
      }
   }
}

/* Channel zero tells the consumer how many primitive records to read. */
enum lco_status
lco_select_gs_emit_header(struct lco_isel_context *ctx, char *error,
                          size_t error_size)
{
   struct lco_index header = lco_fixed(LCO_REG_VGPR, LCO_GS_COUNTER_VGPR);
   if (!lco_build_v_mov_b32(&ctx->builder, header, ctx->gs_primitive_count) ||
       !lco_build_siowrrot_imm(&ctx->builder, header, lco_constant(1),
                               lco_constant(1), lco_constant(0),
                               lco_constant(0)))
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to append the geometry stream header");
   return LCO_SUCCESS;
}
