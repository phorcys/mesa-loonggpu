/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_compile.h"
#include "lco_flags.h"

/* Project the selected program onto the binary shader info.  The register
 * counts, stage and binary size are not here: the pipeline fills them from
 * the allocation and pack results. */
void
lco_shader_info_from_program(struct lco_shader_info *info,
                             const struct lco_program *program)
{
   info->target = (struct lco_target_id)LCO_LG200_TARGET_INIT;
   info->ps_input_addr = program->ps_input_addr;
   info->ps_input_ena = program->ps_input_ena;
   info->uses_front_face = program->uses_front_face;
   info->exports_coverage = program->exports_coverage;
   info->export_channels = program->export_channels;
   info->fragment_output_slots = program->fragment_output_slots;
   info->varying_inputs = program->varying_inputs;
   if (lco_flag_enabled(LCO_FLAG_GS_TRACE_ROUTE) && program->gs_record_valid)
      fprintf(stderr, "gsrec window=%u total=%u stride=%u pos=%u attrs=%u%c",
              program->gs_record_window,
              program->gs_record_total_size, program->gs_record_stride,
              program->gs_record_position_size,
              program->gs_record_attribute_count, 10);
   info->varying_outputs = program->varying_outputs;
   info->reused_depth_plane_mask = program->reused_depth_plane_mask;
   info->uses_vertex_inputs = program->uses_vertex_inputs;
   info->uses_ubo = program->uses_ubo;
   info->uses_ssbo = program->uses_ssbo;
   info->uses_shared = program->uses_shared;
   info->shared_size = program->shared_size;
   info->scratch_size = program->scratch_size;
   info->uses_texture = program->uses_texture;
   info->uses_sample_mask = program->uses_sample_mask;
   info->uses_instance_id = program->uses_instance_id;
   info->uses_interpolation = program->uses_interpolation;
   info->uses_flat_input = program->uses_flat_input;
   info->uses_wqm = program->uses_wqm;
   info->uses_discard = program->uses_discard;
   info->uses_primitive_id = program->uses_primitive_id;
   info->uses_xfb = program->uses_xfb;
   info->writes_position = program->writes_position;
   info->writes_depth = program->writes_depth;
   info->writes_layer = program->writes_layer;
   info->layer_is_constant =
      program->layer_store_seen && program->layer_all_constant;
   info->layer_constant = program->layer_constant;
   info->writes_primitive_id = program->writes_primitive_id;
   info->writes_viewport_index = program->writes_viewport_index;
   info->writes_edge_flag = program->writes_edge_flag;
   info->writes_point_size = program->writes_point_size;
   info->gs_output_primitive = program->geometry_output_primitive;
   info->gs_output_vertices = program->geometry_output_vertices;
   info->gs_emit_sites = program->geometry_emit_sites;
   info->gs_emit_primitives = program->geometry_emit_primitives;
   info->gs_xfb_record_span = program->geometry_xfb_record_span;
   info->gs_xfb_assembled = program->geometry_xfb_assembled;
   info->gs_invocations = program->geometry_invocations;
   info->gs_uniform_emit = program->geometry_uniform_emit;
   info->gs_record.valid = program->gs_record_valid;
   info->gs_record.window = program->gs_record_window;
   info->gs_record.total_size = program->gs_record_total_size;
   info->gs_record.stride = program->gs_record_stride;
   info->gs_record.position_size = program->gs_record_position_size;
   info->gs_record.attribute_count = program->gs_record_attribute_count;
   info->gs_record.threads = program->gs_record_threads;
   for (unsigned b = 0; b < 4; ++b)
      info->xfb_stride[b] = program->xfb_stride[b];
}
