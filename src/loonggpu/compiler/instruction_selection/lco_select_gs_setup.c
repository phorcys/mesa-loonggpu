/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_exec_lower.h"
#include "lco_flags.h"
#include "lco_debug.h"
#include "lco_instruction_selection.h"

#include "lco_gs_plan.h"

/* A draw-constant layer requires every store to write the same constant.
 * Individually constant stores can still address different layers. */
struct lco_gs_layer_constant {
   bool store_seen;
   bool all_constant;
   uint32_t value;
};

static struct lco_gs_layer_constant
lco_gs_layer_constant_scan(nir_shader *nir)
{
   struct lco_gs_layer_constant out = {false, true, 0};
   bool first_constant = false;
   nir_foreach_function_impl(impl, nir)
   {
      nir_foreach_block(block, impl)
      {
         nir_foreach_instr(instr, block)
         {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
            if (intrinsic->intrinsic != nir_intrinsic_store_output)
               continue;
            if (nir_intrinsic_io_semantics(intrinsic).location !=
                VARYING_SLOT_LAYER)
               continue;
            out.store_seen = true;
            if (!nir_src_is_const(intrinsic->src[0])) {
               out.all_constant = false;
               continue;
            }
            const uint32_t value = nir_src_comp_as_uint(intrinsic->src[0], 0);
            if (!first_constant) {
               first_constant = true;
               out.value = value;
            } else if (value != out.value) {
               out.all_constant = false;
            }
         }
      }
   }
   return out;
}

/* An emit in either arm of a divergent branch can change the ordinal
 * seen by a later, reconverged emit. Check the entire stream, including
 * cuts, regardless of the divergence of the vertex payload itself.
 * NIR marks blocks under divergent loop exits and after divergent continues.
 */
static bool
lco_gs_wave_uniform_stream(nir_function_impl *impl)
{
   nir_metadata_require(impl, nir_metadata_divergence);
   nir_foreach_block(block, impl) {
      if (!block->divergent)
         continue;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         switch (nir_instr_as_intrinsic(instr)->intrinsic) {
         case nir_intrinsic_emit_vertex:
         case nir_intrinsic_emit_vertex_with_counter:
         case nir_intrinsic_end_primitive:
         case nir_intrinsic_end_primitive_with_counter:
            return false;
         default:
            break;
         }
      }
   }
   return true;
}

enum lco_status
lco_select_program_gs_setup(nir_shader *nir, unsigned gs_quirk_prefix,
                            const struct lco_compile_options *options,
                            struct lco_program *program,
                            struct lco_gs_setup_out *out, char *error,
                            size_t error_size)
{
   struct lco_gs_emit_count gs_emit_count_state = {0};
   unsigned gs_emit_sites = 0;
   unsigned gs_export_channels = 0;
   unsigned gs_position_descriptor_base = 32;
   unsigned gs_sio1_size = 97;
   unsigned gs_varying_descriptor_base = 64;
   bool gs_xfb_assembled = false;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   const unsigned gs_varying_count =
       util_bitcount64(program->varying_outputs.slots);
   if (gs_varying_count > LCO_GS_MAX_VARYINGS) {
      lco_program_finish(program);
      return lco_isel_error(
          error, error_size, LCO_ERROR_UNSUPPORTED,
          "geometry varying count exceeds the LG200 SIO1 ring limit");
   }
   const uint64_t gs_distance_slots = BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST0) |
                                      BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST1) |
                                      BITFIELD64_BIT(VARYING_SLOT_CULL_DIST0) |
                                      BITFIELD64_BIT(VARYING_SLOT_CULL_DIST1);
   const unsigned gs_own_distance_groups = MAX2(
       (unsigned)util_bitcount64(nir->info.outputs_written & gs_distance_slots),
       DIV_ROUND_UP(nir->info.clip_distance_array_size +
                        lco_appended_depth_planes(nir, options) +
                        nir->info.cull_distance_array_size,
                    4u));
   /* Lowering can remove unit PointSize writes. Reserve the miscellaneous
    * quad only when the remaining stores can populate it. */
   const unsigned gs_psiz_group = lco_writes_point_size(impl);
   const unsigned gs_distance_groups = gs_own_distance_groups;
   /* Point size shares the miscellaneous quad that precedes two distance
    * groups. With one distance group it creates that quad explicitly.
    */
   const unsigned position_quads = util_next_power_of_two(gs_distance_groups
      ? MAX2(lco_gs_distance_offset(gs_distance_groups) / 4,
             1 + gs_psiz_group) + gs_distance_groups
      : 1 + gs_psiz_group);
   out->gs_distance_groups = gs_distance_groups;
   /* Count unconditional emits and cuts for launch and XFB accounting. */
   gs_emit_count_state.output_primitive = nir->info.gs.output_primitive;
   gs_emit_count_state.assemble =
       options && options->frontend.gs_assemble_output_stream;
   lco_gs_cf_count_emits(&impl->body, false, false, &gs_emit_count_state);
   program->uses_primitive_id = gs_emit_count_state.reads_primitive_id;
   /* Shader exit implicitly ends the last strip. */
   lco_gs_close_run(&gs_emit_count_state);
   gs_emit_sites = gs_emit_count_state.sites;
   const bool dynamic_emit = gs_emit_count_state.dynamic;
   const bool static_emit = !dynamic_emit && !gs_emit_count_state.conditional;
   /* A site after a conditional or a loop is only part of the stream. */
   program->geometry_emit_sites = static_emit ? MIN2(gs_emit_sites, UINT16_MAX) : 0;

   const bool replay = options && options->frontend.gs_layer_replay;
   const bool record_special =
       (nir->info.outputs_written & VARYING_BIT_VIEWPORT) ||
       ((nir->info.outputs_written & VARYING_BIT_LAYER) && !replay &&
        !lco_gs_layer_disabled() && !lco_gs_layer_base_imm());

   struct lco_gs_layer_constant layer = lco_gs_layer_constant_scan(nir);
   unsigned declared_out = nir->info.gs.vertices_out;
   if (declared_out > LCO_GS_DYNAMIC_MAX_VERTICES) {
      lco_program_finish(program);
      return lco_isel_errorf(
          error, error_size, LCO_ERROR_UNSUPPORTED,
          "geometry declared output vertices (%u, including %u priming vertices) "
          "exceed the runtime capacity (%u)",
          declared_out, gs_quirk_prefix, LCO_GS_DYNAMIC_MAX_VERTICES);
   }
   const bool allow_wide_special =
       record_special && lco_flag_enabled(LCO_FLAG_GS_WIDE_LAYER) &&
       !lco_flag_enabled(LCO_FLAG_GS_COMPACT_LAYER) &&
       (dynamic_emit || (declared_out > LCO_GS_COMPACT_RING_RECORDS &&
                         lco_flag_enabled(LCO_FLAG_GS_WIDE_LAYER_ANY)));
   {
      const int cap = (int)lco_flag_number(LCO_FLAG_GS_DECLARED_CAP);
      if (cap > 0 && declared_out > (unsigned)cap)
         declared_out = (unsigned)cap;
   }
   struct lco_gs_record record;
   lco_gs_record_decide(gs_varying_count, declared_out, record_special,
                        position_quads, allow_wide_special, &record);
   const bool wide_special = record.cls == LCO_GS_RECORD_WIDE && record.special;
   out->gs_varying_row = record.varying_row;
   out->gs_position_quads = position_quads;
   if (lco_flag_enabled(LCO_FLAG_GS_RECORD_TRACE))
      fprintf(stderr,
              "GSDBG N=%u decl=%u pq=%u cls=%s special=%d cut=%u slots=%u "
              "win=%u stride=%u total=%u pos_size=%u posbase=%u spbase=%u "
              "vbase=%u row=%u threads=%u wide_special=%d\n",
              gs_varying_count, declared_out, position_quads,
              record.cls == LCO_GS_RECORD_WIDE ? "wide" : "compact",
              (int)record.special, record.cut, record.slots, record.channum,
              record.stride, record.total_size, record.position_size,
              record.position_desc_base, record.special_desc_base,
              record.varying_desc_base, record.varying_row, record.threads,
              (int)wide_special);
   gs_sio1_size = record.channum + 1;
   gs_export_channels = record.export_channels;
   gs_position_descriptor_base = record.position_desc_base;
   gs_varying_descriptor_base = record.varying_desc_base;
   const unsigned sio1_override =
       lco_flag_number_or(LCO_FLAG_GS_SIO1_SIZE, gs_sio1_size);
   gs_sio1_size = sio1_override;
   gs_export_channels = lco_flag_number_or(LCO_FLAG_GS_EXPORT_SIZE,
       gs_export_channels ? gs_export_channels : gs_sio1_size);
   /* Publish the compiler record so both APIs program the same host layout. */
   program->gs_record_valid = true;
   program->gs_record_window = (uint16_t)(gs_sio1_size - 1);
   program->gs_record_total_size = (uint16_t)gs_export_channels;
   program->gs_record_stride = (uint8_t)record.stride;
   program->gs_record_position_size = (uint8_t)record.position_size;
   program->gs_record_attribute_count = (uint8_t)record.attribute_count;
   program->gs_record_threads = (uint8_t)record.threads;
   program->export_channels = gs_export_channels;
   program->geometry_output_primitive = (uint8_t)nir->info.gs.output_primitive;
   /* The producer budget and consumer record use the same declared count. */
   program->geometry_output_vertices = declared_out;
   if (lco_flag_enabled(LCO_FLAG_GS_TRACE_DECLARED))
      fprintf(stderr,
              "DECLARED seen=%d allconst=%d layer=%u before=%u after=%u "
              "record(window=%u total=%u stride=%u attrs=%u)\n",
              (int)layer.store_seen, (int)layer.all_constant, layer.value,
              nir->info.gs.vertices_out, declared_out, record.channum,
              record.total_size, record.stride, record.attribute_count);
   program->geometry_invocations = nir->info.gs.invocations;

   if (lco_flag_enabled(LCO_FLAG_GS_ROUTE_TRACE))
      fprintf(stderr,
              "loongc: gs route sites=%u dynamic=%d declared=%u "
              "(user=%u quirk_prefix=%u) record=%s special=%d wide=%d\n",
              gs_emit_sites, (int)dynamic_emit,
              (unsigned)nir->info.gs.vertices_out,
              (unsigned)nir->info.gs.vertices_out - gs_quirk_prefix,
              gs_quirk_prefix,
              record.cls == LCO_GS_RECORD_WIDE ? "wide" : "compact",
              (int)record_special, (int)wide_special);
   const unsigned gs_emit_primitives =
       static_emit ? gs_emit_count_state.primitives : 0;
   program->geometry_emit_primitives = gs_emit_primitives;
   if (dynamic_emit && record_special && record.cls != LCO_GS_RECORD_WIDE &&
       !lco_flag_enabled(LCO_FLAG_ALLOW_DYNAMIC_LAYER_GS)) {
      lco_program_finish(program);
      return lco_isel_error(
          error, error_size, LCO_ERROR_UNSUPPORTED,
          "geometry shader emits from a loop with a compact special record");
   }
   program->geometry_static_emit = static_emit;
   program->geometry_uniform_emit = static_emit || lco_gs_wave_uniform_stream(impl);
   gs_xfb_assembled = gs_emit_count_state.assemble && static_emit &&
                      gs_emit_sites <= declared_out;
   program->geometry_xfb_assembled = gs_xfb_assembled;
   program->geometry_xfb_record_span =
       gs_xfb_assembled ? gs_emit_count_state.records
                        : static_emit ? gs_emit_sites : declared_out;
   out->gs_emit_sites = gs_emit_sites;
   out->gs_position_descriptor_base = gs_position_descriptor_base;
   out->gs_sio1_size = gs_sio1_size;
   out->gs_varying_descriptor_base = gs_varying_descriptor_base;
   out->gs_xfb_assembled = gs_xfb_assembled;
   return LCO_SUCCESS;
}

/* The geometry prologue for the first block: seed the emit index, the
 * vertex and invocation ids, the separator payload and the input-read plan. */
enum lco_status
lco_select_program_gs_prologue(struct lco_isel_context *ctx, char *error,
                               size_t error_size)
{
   struct lco_program *program = ctx->program;
   ctx->gs_emit_index = lco_temp(program, LCO_REG_VGPR);
   const bool strip = ctx->nir->info.gs.output_primitive != MESA_PRIM_POINTS;
   ctx->gs_primitive_count = strip ? lco_temp(program, LCO_REG_VGPR)
                                   : ctx->gs_emit_index;
   ctx->gs_vertex_id = lco_temp(program, LCO_REG_VGPR);
   /* Entry v0 carries the vertex ID. Enabled primitive and invocation IDs
    * follow in that order. XFB also requests the primitive ID stream. */
   const unsigned invocation_vgpr = (program->uses_primitive_id || program->uses_xfb) ? 2 : 1;
   ctx->gs_invocation_id_valid = !lco_flag_value(LCO_FLAG_GS_SW_INVOC_UNROLL) &&
                                 ctx->nir->info.gs.invocations > 1;
   if (ctx->gs_invocation_id_valid)
      ctx->gs_invocation_id = lco_temp(program, LCO_REG_VGPR);
   struct lco_index stream_header = lco_temp(program, LCO_REG_VGPR);
   struct lco_index gs_predicate = lco_temp(program, LCO_REG_LANE_MASK);
   struct lco_index gs_lane = lco_temp(program, LCO_REG_VGPR);
   if (!lco_build_v_mov_b32(&ctx->builder, ctx->gs_emit_index,
                            lco_constant(0)) ||
       (strip && !lco_build_v_mov_b32(&ctx->builder, ctx->gs_primitive_count,
                                     lco_constant(0))) ||
       !lco_build_v_mov_b32(&ctx->builder, ctx->gs_vertex_id,
                            lco_fixed(LCO_REG_VGPR, 0)) ||
       (ctx->gs_invocation_id_valid &&
        !lco_build_v_mov_b32(
           &ctx->builder, ctx->gs_invocation_id,
           lco_fixed(LCO_REG_VGPR, invocation_vgpr))) ||
       !lco_build_v_mov_b32(&ctx->builder, stream_header, lco_constant(0)) ||
       !lco_build_siowrrot_imm(&ctx->builder, stream_header, lco_constant(1),
                               lco_constant(1), lco_constant(0),
                               lco_constant(0)) ||
       /* Closed GS prologue: guard the SIO ring against
        * out-of-range lanes and materialize the low vertex id. */
       !lco_build_v_cmp_gt_i32(&ctx->builder, gs_predicate, lco_constant(0),
                               ctx->gs_vertex_id) ||
       !lco_lower_geometry_entry(&ctx->builder, gs_predicate, &ctx->region_mask) ||
       !lco_build_v_and_b32(&ctx->builder, gs_lane, ctx->gs_vertex_id,
                            lco_constant(31))) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to initialize the geometry stream");
   }
   enum lco_status status = lco_gs_xfb_init(ctx, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   /* Read the inputs under the entry mask. The SIO0 destination windows
    * include the fixed separator register, so seed it after these reads.
    */
   status = lco_select_gs_prepare_input_reads(ctx, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   /* The same per-lane state feeds lane election, v_emit and strip cuts. */
   const bool wide_sep = lco_flag_value(LCO_FLAG_GS_WIDE_SEP) &&
                         program->geometry_output_vertices > 8;
   ctx->gs_separator = lco_fixed(LCO_REG_VGPR, wide_sep ? 1u : LCO_GS_DYN_SEP_VGPR);
   if (!lco_build_v_mov_imm_b32(&ctx->builder,
                                ctx->gs_separator,
                                lco_constant(0))) {
      return lco_isel_error(error, error_size, lco_builder_failure(ctx),
                            "failed to seed the dynamic separator payload");
   }
   return LCO_SUCCESS;
}
