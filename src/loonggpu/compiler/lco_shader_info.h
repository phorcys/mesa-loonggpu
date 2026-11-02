/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_SHADER_INFO_H
#define LCO_SHADER_INFO_H

#include "compiler/nir/nir.h"
#include "lco_abi.h"
#include "lco_ir.h"

#include <stdbool.h>
#include <stdint.h>


/* Backend-private NIR access markers.  They preserve the API access width
 * while a narrow SSBO store is legalized to a 32-bit compare-swap loop. */
#define LCO_ACCESS_NARROW_STORE_8  (1u << 29)
#define LCO_ACCESS_NARROW_STORE_16 (1u << 30)

struct lco_shader_info {
   mesa_shader_stage stage;
   uint32_t binary_size;
   uint64_t inputs_read;
   uint64_t outputs_written;
   uint16_t num_sgprs;
   uint16_t num_vgprs;
   uint16_t ps_input_addr;
   uint16_t ps_input_ena;
   /* The shader reads gl_FrontFacing: fs_config0.in_enable gains the
    * 0x1000 face stream and the selector reads the packed window slot. */
   bool uses_front_face;
   uint16_t export_channels;
   /* Position-adjacent clip/cull channels the VS exports: the clip distances
    * plus the cull distances when Vulkan packed them into the CLIP_DIST
    * slots, plus the synthetic near-plane channel.  This is the payload size
    * the VS stage config advertises (Output Clip Distance Count and Position
    * Size), so it is a channel count and not the clip plane count. */
   uint8_t clip_distance_count;
   uint8_t cull_distance_count;
   /* Clip planes the rasterizer raises (clip_plane_enable bits): the user
    * clip distances plus the synthetic near-plane channel.  It equals
    * clip_distance_count only while no cull distance rides the clip slots. */
   uint8_t clip_plane_count;
   /* The clip count includes a synthetic near-plane value: the VS exports
    * NDC z as the last clip channel and the driver raises one more clip
    * plane bit, because the LG200 rasterizer clips only the far side of
    * the viewport z range. */
   bool near_plane;
   /* Reserved serialized byte; geometry distances belong to the GS record. */
   bool reserved_distance_forward;
   uint8_t fragment_output_slots;
   struct lco_varying_layout varying_inputs;
   struct lco_varying_layout varying_outputs;
   bool uses_vertex_inputs;
   bool uses_ubo;
   bool uses_ssbo;
   /* The shader accesses workgroup shared memory (LDS). */
   bool uses_shared;
   /* Workgroup shared bytes the launch must reserve (LDS size).  This is the
    * value the kernel descriptor's shared_segment_size and the resource word's
    * granulated-shared field are built from. */
   uint32_t shared_size;
   bool uses_texture;
   bool uses_sample_mask;
   /* The shader writes a per-sample coverage/mask export (SIO1 channel 0). */
   bool exports_coverage;
   bool uses_interpolation;
   bool uses_flat_input;
   bool uses_wqm;
   bool uses_discard;
   bool uses_primitive_id;
   bool uses_xfb;
   /* Fragment shader declared layout(early_fragment_tests): the
    * rasterizer must run the depth/stencil test before the shader
    * (LG200 Pipe Enables.Early Z, bit 6). */
   bool early_fragment_tests;
   /* Static EmitVertex site count (0 = geometry shader emits nothing). */
   uint16_t gs_emit_sites;
   /* Complete output primitives one static geometry-shader invocation emits,
    * summed over EndPrimitive-delimited runs; zero when the emitter is
    * loop-carried (there is no static count then). */
   uint32_t gs_emit_primitives;
   /* Transform-feedback records one static GS invocation stores, after
    * assembling the emitted vertices into output primitives (zero when the
    * emitter closes no complete primitive).  gs_xfb_assembled says the
    * frontend asked for that layout; otherwise the span is gs_emit_sites. */
   bool gs_xfb_assembled;
   uint32_t gs_xfb_record_span;
   bool writes_position;
   bool writes_depth;
   bool writes_layer;
   bool writes_primitive_id;
   bool writes_viewport_index;
   bool writes_edge_flag;
   /* Geometry stage: EVERY store_output to gl_Layer wrote the same
    * compile-time constant, so the whole draw lands in one layer and the
    * frontend can route it with the per-draw layer machine instead of
    * replaying the draw once per layer.  layer_constant is the GLSL gl_Layer
    * value (the framebuffer-relative layer index). */
   bool layer_is_constant;
   uint32_t layer_constant;
   /* The shader writes gl_PointSize: the value rides the position record's
    * miscellaneous vector, so the host declares Output Point Size in the
    * stage config and the rasterizer takes the size from the stream. */
   bool writes_point_size;
   /* Geometry stage: GL output topology and declared max vertices. */
   uint8_t gs_output_primitive;
   uint16_t gs_output_vertices;
   uint16_t gs_invocations;
   /* Emit sites compile as one runtime-counter-keyed dynamic recipe
    * instead of the per-site static SIO1 templates. */
   bool gs_dynamic_emit;
   /* The geometry record's own numbers, from lco_gs_record_decide().  valid is
    * set for every geometry stage: window is the channum the shader addresses,
    * total_size is GEOMETRY_STAGE_CONFIG's Total Size for it, and stride /
    * position_size / attribute_count are the other three fields of that
    * record.  plan only reports whether the plan owns the channel placement;
    * the numbers are the host's either way. */
   struct {
      bool valid;
      bool plan;
      uint16_t window;
      uint16_t total_size;
      uint8_t stride;
      uint8_t position_size;
      uint8_t attribute_count;
      uint8_t threads;
   } gs_record;
   uint16_t xfb_stride[4];
   uint32_t scratch_size;
};

/* Copy the program's shader-shape fields onto the binary info.  The register
 * counts, stage and binary size are filled by the pipeline from the
 * allocation and pack results, so this leaves them alone. */
void lco_shader_info_from_program(struct lco_shader_info *info,
                                  const struct lco_program *program);

#endif
