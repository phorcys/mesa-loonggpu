/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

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

enum lco_status
lco_select_program_gs_setup(nir_shader *nir,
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
   /* Layer and viewport output reserve the special record chunk. */
   const bool writes_special =
       (!lco_gs_layer_disabled() && !lco_gs_layer_base_imm() &&
        (nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_LAYER))) ||
       (nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_VIEWPORT));

   const bool record_special = writes_special;

   const uint64_t gs_distance_slots = BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST0) |
                                      BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST1) |
                                      BITFIELD64_BIT(VARYING_SLOT_CULL_DIST0) |
                                      BITFIELD64_BIT(VARYING_SLOT_CULL_DIST1);
   const unsigned gs_own_distance_groups = MAX2(
       (unsigned)util_bitcount64(nir->info.outputs_written & gs_distance_slots),
       DIV_ROUND_UP(nir->info.clip_distance_array_size +
                        nir->info.cull_distance_array_size,
                    4u));
   /* A point size written by a multi-vertex stage rides a payload group of its
    * own, after any distance groups. */
   const unsigned gs_psiz_group =
       (nir->info.gs.vertices_out > 1 &&
        (nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_PSIZ)) != 0)
           ? 1u
           : 0u;
   const unsigned gs_distance_groups = gs_own_distance_groups;
   /* Point size shares the miscellaneous quad that precedes two distance
    * groups. With one distance group it creates that quad explicitly.
    */
   const unsigned position_quads = util_next_power_of_two(gs_distance_groups
      ? MAX2(lco_gs_distance_offset(gs_distance_groups) / 4,
             1 + gs_psiz_group) + gs_distance_groups
      : 1 + gs_psiz_group);
   out->gs_distance_groups = gs_distance_groups;
   out->gs_record_special = record_special;
   struct lco_gs_record record;
   lco_gs_record_decide(gs_varying_count, nir->info.gs.vertices_out,
                        record_special, position_quads, &record);
   out->gs_position_quads = position_quads;
   gs_sio1_size = record.channum + 1;
   gs_export_channels = record.export_channels;
   gs_position_descriptor_base = record.position_desc_base;
   gs_varying_descriptor_base = record.varying_desc_base;
   const unsigned sio1_override =
       debug_get_num_option("LOONG_GS_SIO1_SIZE", gs_sio1_size);
   gs_sio1_size = sio1_override;
   gs_export_channels = debug_get_num_option(
       "LOONG_GS_EXPORT_SIZE",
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
   program->geometry_output_vertices = nir->info.gs.vertices_out;
   /* Layer replay currently limits dynamic-layer launches to 32 vertices.
    * UNRESOLVED: this does not cover arbitrary output counts within one layer.
    */
   {
      struct lco_gs_layer_constant layer = lco_gs_layer_constant_scan(nir);
      if (lco_flag_enabled(LCO_FLAG_GS_TRACE_DECLARED))
         fprintf(stderr, "DECLARED seen=%d allconst=%d layer=%u before=%u\n",
                 (int)layer.store_seen, (int)layer.all_constant, layer.value,
                 program->geometry_output_vertices);
      if (layer.store_seen && !layer.all_constant &&
          program->geometry_output_vertices > LCO_GS_COMPACT_RING_RECORDS)
         program->geometry_output_vertices = LCO_GS_COMPACT_RING_RECORDS;
      const int cap = (int)debug_get_num_option("LOONG_GS_DECLARED_CAP", 0);
      if (cap > 0 && program->geometry_output_vertices > (unsigned)cap)
         program->geometry_output_vertices = (unsigned)cap;
   }
   program->geometry_invocations = nir->info.gs.invocations;
   bool dynamic_emit = false;

   gs_emit_count_state.output_primitive = nir->info.gs.output_primitive;
   /* GL transform feedback counts the vertices of the assembled output
    * primitives, not the raw EmitVertex order, so the walk also banks
    * each site's record offsets.  The Vulkan frontend has no GL xfb and
    * keeps the raw per-site layout. */
   gs_emit_count_state.assemble =
       options && options->frontend.gs_assemble_output_stream;
   lco_gs_cf_count_emits(&impl->body, false, &gs_emit_count_state);
   /* Bank the run left open at the end of the shader: an invocation
    * closes its last strip/fan implicitly, whether or not it called
    * EndPrimitive.  The count is only meaningful for the static
    * emitter, so a loop-carried shader reports zero.  */
   lco_gs_close_run(&gs_emit_count_state);
   gs_emit_sites = gs_emit_count_state.sites;
   program->geometry_emit_sites = MIN2(gs_emit_sites, UINT16_MAX);
   dynamic_emit = gs_emit_count_state.dynamic;
   if (lco_flag_enabled(LCO_FLAG_GS_ROUTE_TRACE))
      fprintf(stderr, "loongc: gs route sites=%u dynamic=%d declared=%u\n",
              gs_emit_sites, (int)dynamic_emit,
              (unsigned)nir->info.gs.vertices_out);
   const unsigned gs_emit_primitives =
       dynamic_emit ? 0 : gs_emit_count_state.primitives;
   program->geometry_emit_primitives = gs_emit_primitives;
   const unsigned gs_declared_vertices = nir->info.gs.vertices_out;
   /* Diagnostic route overrides retain the explicit static preference. */
   const bool gs_static_override =
       debug_get_bool_option(lco_flag_env_name(LCO_FLAG_GS_STATIC_EMIT), false);
   const bool gs_dynamic_path =
       !gs_static_override &&
       (debug_get_bool_option(lco_flag_env_name(LCO_FLAG_GS_FORCE_DYNAMIC),
                              false) ||
        dynamic_emit || gs_declared_vertices > LCO_GS_MAX_EMITS ||
        gs_emit_sites > LCO_GS_MAX_EMITS);
   if (dynamic_emit && !gs_dynamic_path) {
      lco_program_finish(program);
      return lco_isel_error(
          error, error_size, LCO_ERROR_UNSUPPORTED,
          "dynamic geometry emission (EmitVertex in a loop) exceeds the "
          "reviewed static-emission contract");
   }
   if (!gs_dynamic_path) {
      if (program->geometry_output_vertices > LCO_GS_MAX_EMITS) {
         lco_program_finish(program);
         return lco_isel_error(
             error, error_size, LCO_ERROR_UNSUPPORTED,
             "geometry shader output vertices exceed the reviewed "
             "sixteen-emission LG200 template boundary");
      }
      if (gs_emit_sites > LCO_GS_MAX_EMITS) {
         lco_program_finish(program);
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "geometry shader exceeds the reviewed "
                               "sixteen-emission LG200 template boundary");
      }
   } else {
      /* Runtime emission is bounded by the declared per-invocation vertex
       * count. */
      if (gs_declared_vertices > LCO_GS_DYNAMIC_MAX_VERTICES) {
         lco_program_finish(program);
         return lco_isel_errorf(
             error, error_size, LCO_ERROR_UNSUPPORTED,
             "geometry declared output vertices (%u x %u invocations) exceed "
             "the dynamic route capacity (%u)",
             gs_declared_vertices, nir->info.gs.invocations,
             LCO_GS_DYNAMIC_MAX_VERTICES);
      }
   }
   program->geometry_dynamic_emit = gs_dynamic_path;
   /* Only the static emitter assembles: the dynamic route keys its
    * records off the runtime emit ordinal and keeps the raw per-emit
    * layout, whose span is the static emit count. */
   gs_xfb_assembled = gs_emit_count_state.assemble && !gs_dynamic_path;
   program->geometry_xfb_assembled = gs_xfb_assembled;
   program->geometry_xfb_record_span =
       gs_xfb_assembled ? gs_emit_count_state.records : (uint32_t)gs_emit_sites;
   out->gs_emit_sites = gs_emit_sites;
   out->gs_export_channels = gs_export_channels;
   out->gs_position_descriptor_base = gs_position_descriptor_base;
   out->gs_sio1_size = gs_sio1_size;
   out->gs_varying_descriptor_base = gs_varying_descriptor_base;
   out->gs_xfb_assembled = gs_xfb_assembled;
   if (gs_xfb_assembled) {
      for (unsigned s = 0; s < LCO_GS_MAX_EMITS; ++s) {
         out->gs_xfb_site_record_count[s] =
             gs_emit_count_state.site_record_count[s];
         for (unsigned k = 0; k < gs_emit_count_state.site_record_count[s]; ++k)
            out->gs_xfb_site_records[s][k] =
                gs_emit_count_state.site_records[s][k];
      }
   }
   return LCO_SUCCESS;
}
