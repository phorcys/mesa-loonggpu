/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_OPTIONS_H
#define LCO_OPTIONS_H

#include "lco_abi.h"
#include "lco_stats.h"

#include <stdbool.h>
#include <stdint.h>
#include <string.h>


/* Varying-slot masks partitioned by GLSL interpolation mode.  The vertex and
 * fragment stages of an unlinked pair must assign the same physical slots, so
 * the driver ORs the stage masks and passes the union through
 * lco_compile_options.frontend.varying_masks. */
struct lco_varying_masks {
   uint64_t smooth;
   uint64_t flat;
   uint64_t noperspective;
};
#define LCO_FRAGMENT_OUTPUTS 8
enum lco_fragment_export_format {
   LCO_FRAGMENT_EXPORT_UNSPECIFIED,
   LCO_FRAGMENT_EXPORT_FLOAT16,
   LCO_FRAGMENT_EXPORT_UINT8,
   LCO_FRAGMENT_EXPORT_SINT8,
   /* Signed-normalized 8-bit render target: LG200 has no native SNORM
    * colour attachment, so the output is scaled by 127, rounded, converted
    * and packed through the SINT8 carrier (siowrrot channum(1)). */
   LCO_FRAGMENT_EXPORT_SNORM8,
   /* Signed-normalized 16-bit render target: the float output is packed
    * with the native v_pack_snorm16_f32 (siowrrot channum(2)) and stored
    * through the SINT16 carrier. */
   LCO_FRAGMENT_EXPORT_SNORM16,
   LCO_FRAGMENT_EXPORT_UINT16,
   LCO_FRAGMENT_EXPORT_SINT16,
   /* Float sources round to UNORM16 before export in two packed channel
    * pairs. Native normalized attachments can blend them directly. */
   LCO_FRAGMENT_EXPORT_UNORM16,
   /* Native RGB10A2 color buffers consume two packed UNORM16 source pairs;
    * the color unit converts those four normalized channels to 10:10:10:2. */
   LCO_FRAGMENT_EXPORT_RGB10A2,
   /* Raw uvec4 sources are masked, shifted, and packed into the
    * A2B10G10R10 word for the RGB10_A2UI integer color path. */
   LCO_FRAGMENT_EXPORT_RGB10A2_UINT,
   LCO_FRAGMENT_EXPORT_UINT32,
   LCO_FRAGMENT_EXPORT_SINT32,
   /* Float attachments export the raw four f32 channels; the FLOAT16
    * packing is only for the fixed formats. */
   LCO_FRAGMENT_EXPORT_FLOAT32,
};

enum lco_fragment_alpha_format {
   LCO_FRAGMENT_ALPHA_UNCHANGED,
   LCO_FRAGMENT_ALPHA_OPAQUE,
   LCO_FRAGMENT_ALPHA_UNORM1,
   LCO_FRAGMENT_ALPHA_UNORM4,
};
/* Per-texture-unit sampler state that the explicit-LOD (textureLod)
 * mip-load lowering folds into the shader.  The LG200 load_v_tex_mip form
 * bypasses the sampler unit, so the sampler state's LOD bias and clamps
 * are invisible to it; the lowering compiles them into the emitted level
 * computation instead.  fold=false keeps the raw NIR LOD (units without a
 * bound mipmapped view pair). */
struct lco_sampler_lod_state {
   float bias;
   float min_lod;
   float max_lod;
   uint8_t last_level_rel;
   /* Bound cube sampler's filter modes, so the cube lowering can emit the
    * seamless (cross-face) tap path at compile time.  The 2D-array rewrite
    * makes the array sampler clamp the footprint at the layer edge, while
    * GLES3 (and GL with GL_TEXTURE_CUBE_MAP_SEAMLESS) requires the footprint
    * to continue onto the adjacent face; only a LINEAR filter shows the
    * difference.  bit0 = mipmap filter LINEAR, bit1 = min filter LINEAR,
    * bit2 = mag filter LINEAR.  Only the units the shader samples as a cube
    * carry a nonzero value (the driver zeroes the rest), so a filter change
    * on an unrelated sampler cannot churn this shader's variants. */
   uint8_t cube_filter_flags;
   bool mip_filter_none;
   bool fold;
};
/* Bit positions of lco_sampler_lod_state::cube_filter_flags. */
#define LCO_CUBE_FILTER_MIP_LINEAR (1u << 0)
#define LCO_CUBE_FILTER_MIN_LINEAR (1u << 1)
#define LCO_CUBE_FILTER_MAG_LINEAR (1u << 2)
/* Compiler inputs only, split by concern: the codegen/target choices, the
 * driver-computed stage ABI, and the frontend-specific keys.
 * Every field here has to be read by the compiler; driver-internal state
 * belongs in the driver, not in this struct. */
struct lco_pipeline_specialization {
   /* Raster-only point-size clamp; zero maximum leaves the value unchanged.
    * Capture stores always observe the original shader output.
    */
   float point_size_min;
   float point_size_max;
   /* Halvings to apply to the exported vertex position.  The LG200 only
    * accepts a bounded range of clip-space magnitudes, so a perspective WVP
    * with w ~1e3 has to be scaled before the export.  Frontends set this for
    * application pipelines only: the driver's own meta/clear shaders keep 0,
    * because their position is already window-space and scaling it there
    * breaks device initialisation. */
   unsigned position_scale_steps;
   /* Return zero for UBO components whose complete dword is outside
    * descriptor word 2.  LG200 scalar-buffer loads ignore that bound, so the
    * Vulkan robust path uses individually checked vector-buffer loads. */
   bool robust_ubo_access;
   /* Discard SSBO writes whose complete byte range is outside descriptor
    * word 2.  LG200 bounds vector loads but not vector stores in hardware,
    * so Vulkan robustBufferAccess masks p0 around the memory operation. */
   bool robust_ssbo_access;
   /* Check the Vulkan per-attribute element count before formatted fetch. */
   bool robust_vertex_access;
   /* Clamp image texel-fetch coordinates to the descriptor bound and fill
    * out-of-bounds lanes with (0,0,0,1): the LG200 texture unit performs no
    * robust fill, so the Vulkan robustImageAccess path must mask in the LCO.
    */
   bool robust_image_access;
   /* The DS-as-VS shader feeds a geometry stage: the vertex stage writes
    * the GS input ring on SIO0 without a final sioexport. */
   bool geometry_pipeline;
   /* gl_FrontFacing rules.  The hardware reports the geometric face of the
    * polygon, but GL requires every fragment of a line or point primitive -
    * and every fragment of a polygon rasterised as lines or points - to be
    * front-facing; only polygons rasterised as fills report their geometric
    * face.  The driver keys the draw's primitive kind and the per-face
    * polygon modes, and the front-face read combines them:
    *   front = face_always_front || !fill_of_this_face || geometric_face */
   bool face_rules_keyed;
   bool face_always_front;
   /* Legacy color interpolation follows the keyed GL flat-shade state. */
   bool flatshade_color;
   /* Number of active color buffers for legacy gl_FragColor broadcast.
    * Zero selects the standalone single-target default. */
   uint8_t fragment_output_count;
   /* Attachment-selected LG200 SIO packing for DATA0..DATA3. */
   enum lco_fragment_export_format
      fragment_export_formats[LCO_FRAGMENT_OUTPUTS];
   uint8_t fragment_export_channels[LCO_FRAGMENT_OUTPUTS];
   /* Targets whose color-buffer routing takes green and blue in reverse order. */
   uint8_t fragment_export_swap_green_blue;
   /* Bitmask of targets whose draw buffer is GL_NONE.  The driver still
    * programs a masked fallback color record for those slots so the SIO1
    * export layout keeps one channel record per shader output, but there is
    * no attachment format for the shader output type to match, so the
    * export-type contract must not reject the draw for those targets. */
   uint8_t fragment_export_untyped;
   /* LG200 multisample color writes reserve SIO1 channel 0 for the four-bit
    * coverage mask and route target 0 color through the following window. */
   bool multisample;
   /* FragCoord.w comes from interpolation, leaving the native inputs for XYZ. */
   bool reconstructed_frag_coord_w;
   uint8_t sample_mask;
   /* The pipeline disables its sole sample, even if the shader writes a mask. */
   bool single_sample_mask_empty;
   bool alpha_to_coverage;
   bool count_fragment_samples;
   bool count_vertex_invocations;
   /* Quantize attachment zero's alpha after computing coverage. */
   enum lco_fragment_alpha_format fragment_alpha_format;
   /* Targets whose exported alpha is replaced after coverage uses the
    * shader's original alpha. */
   uint8_t alpha_to_one_mask;
   /* Emit the LG200 colorless-PS completion sequence: no SIO1 writes and a
    * one-channel SIO1 export. */
   bool null_fragment_export;
   /* Export the Vulkan near and far planes for rasterization. */
   bool depth_plane_clip;
   /* The outline replay GS supplies separate sysval-only and varying-only
    * stores for the same distance. Other producers share the normal value. */
   bool separate_clip_distances;
   bool negative_one_to_one;
};


struct lco_stage_abi {
   /* Distance payload the linked producer (vertex) stage exports into the
    * position-adjacent channels, as a geometry stage sees it: the user clip
    * distances plus the cull distances when Vulkan packed them into the
    * CLIP_DIST slots.  The geometry
    * stage's varyings follow this payload in the SIO0 export plane
    * (lco_select_gs.c) and its input ring has to cover payload + varyings
    * (lco_select_nir.c), so both need the producer's sizes rather than the
    * geometry shader's own. */
   unsigned producer_clip_count;
   unsigned producer_distance_payload;
   /* Distinguish a linked producer with no payload from standalone NIR. */
   bool producer_distance_valid;
   bool producer_writes_point_size;
   bool producer_writes_position_misc;
   /* Nonzero const-root byte offset of frontend draw parameters. */
   uint32_t draw_params_offset;
   /* Byte offset of the compute implicit-argument block (HSA-style dispatch
    * geometry) from the KERNARG POINTER the hardware supplies in s[6:7].
    *
    * The block does NOT live in a constant root: compute has no constant-root
    * register (the .kd flags enable en_sgpr_kernarg_ptr and no const-root
    * source).  Every hidden-argument address is
    * `kernarg_ptr + (user-argument size + field offset)`, so this value is
    * the size of the kernel's user arguments, rounded up to the kernarg
    * segment alignment (8).
    *
    * Zero means "the kernel has no arguments", which is a legal staging at
    * kernarg_ptr + 0; a driver that has not staged anything must instead not
    * request these intrinsics at all.  The block layout is in lco_abi.h (u32
    * block counts, u16 group sizes at 2-byte alignment, i64 global offsets).
    * Graphics never sets this. */
   uint32_t cs_implicit_arg_offset;
   /* True when the driver has staged the compute implicit-argument block at
    * kernarg_ptr + cs_implicit_arg_offset.  This is separate from the offset
    * because offset 0 is a legitimate base (a Vulkan compute shader has no HSA
    * user arguments, so the block IS at the kernarg base), yet "not staged" is
    * a different state that must be refused rather than read as a real block. */
   bool cs_implicit_arg_staged;
   /* True when the implicit-argument block's i64 global_offset fields hold the
    * vkCmdDispatchBase base group, so load_workgroup_id must report
    * hardware_group_id + global_offset instead of the raw hardware id.
    *
    * The hardware hands the shader only its own local group id (s11/s12/s13)
    * and has no register for a base; the base reaches the shader solely through
    * this block, which is why a dispatch base that is recorded but never read
    * silently runs the unposed grid.  The driver sets this for every compute
    * shader it stages a block for; a shader compiled without it keeps the raw
    * id, so graphics and the standalone compiler are unaffected. */
   bool cs_global_offset_staged;
   /* Byte offset from the kernarg pointer where the driver staged the
    * application's push-constant window, and whether it did so at all.
    *
    * Compute has no constant-root register, so push constants cannot ride the
    * graphics path (lco_abi.h LCO_ABI_PUSH_CONSTANT_OFFSET).  The driver copies
    * them into the same staging buffer the kernarg pointer already names,
    * which is why this is an offset from s[6:7] rather than a root.  A shader
    * compiled without the flag keeps refusing push-constant loads, so graphics
    * and the standalone compiler are unaffected. */
   uint32_t cs_push_constant_offset;
   bool cs_push_constant_staged;
   /* Maximum total workgroup LDS that the driver can launch, including
    * compiler spill slots. Zero selects the LG200 layout limit. */
   uint32_t cs_lds_limit;
   /* True when the driver stages the vertex stage's scratch window
    * (lco_abi.h LCO_ABI_VS_SCRATCH_*).  A vertex shader whose live values
    * exceed the register file then parks them in that buffer instead of
    * failing to compile; without the flag it refuses with the exhaustion
    * reason, because a shader that read an unstaged descriptor would fault. */
   bool graphics_scratch_staged;
   /* Memory-payload xfb: the argument-BO byte offset of the
    * per-vertex streamout payload region.  Nonzero enables the vertex
    * stage's xfb store emission (nir->xfb_info driven). */
   uint32_t xfb_payload_offset;
   /* Constant-root byte offset of the indexed-XFB expansion's original
    * index upload.  Nonzero makes load_vertex_id fetch the API index
    * value from that buffer instead of returning the (now sequential)
    * hardware vertex id. */
   uint32_t xfb_vertex_id_descriptor_offset;
   /* Constant-root byte offset of the driver's GS stats counter descriptor
    * (LCO_ABI_GS_STATS_DESCRIPTOR_OFFSET).  Nonzero makes a loop-carried
    * geometry shader publish its per-invocation emitted-vertex count with
    * one buffer atomic add at exit. */
   uint32_t gs_stats_descriptor_offset;
   /* Frontend per-layer replay filter.  Nonzero (LCO_ABI_LAYER_FILTER_OFFSET)
    * asks the geometry stage to keep only the primitives whose gl_Layer equals
    * the staged value, so the frontend can replay one draw per framebuffer
    * layer.  The guard is only built for a shader that writes gl_Layer; a zero
    * value leaves every previous pipeline byte-identical. */
   uint32_t layer_filter_offset;
};


struct lco_frontend_key {
   /* Gallium passes UBO bindings as slots 0..12.  Other frontends pass
    * const-root byte offsets directly. */
   bool ubo_descriptor_indices_are_slots;
   /* Gallium passes fragment SSBO bindings as slots 0..15.  Other frontends
    * pass const-root byte offsets directly. */
   bool ssbo_descriptor_indices_are_slots;
   /* Vulkan descriptor handles carry a set id and an offset into a per-draw
    * resource-root pointer table.  Gallium and legacy callers keep the
    * original constant-root byte-offset contract. */
   bool vulkan_descriptor_handles_are_indirect;
   /* The Vulkan frontend has no driver input ordinal in the NIR base
    * (nir_lower_io leaves a load_input base of 0), so its vertex-input
    * descriptor slot comes from the io_semantics location
    * (VERT_ATTRIB_GENERIC0 + VkVertexInputAttributeDescription::location),
    * which is also the index of the driver's attribute descriptor table.
    * Gallium keys the slot by the TGSI input index (base) instead: the two
    * diverge for the fixed-function vertex program, where gl_MultiTexCoord0
    * is TGSI input 1 but semantic location 6. */
   bool vertex_input_ordinal_is_location;
   /* The hardware numbers its four 4x sample slots differently from the
    * Vulkan standard positions, so the Vulkan frontend translates every API
    * sample index into a slot (lco_vulkan_sample_slot).  Gallium must not: GL
    * reports its own pattern through pipe_context::get_sample_position, which
    * this driver calibrates to the hardware slots, so GL sample index i *is*
    * slot i and the translation would permute every per-sample read. */
   bool ms_sample_slots_are_vulkan_order;
   /* The Vulkan draw state applies the effective depth clamp range. */
   bool export_raw_fragment_depth;
   /* GL transform feedback captures the vertices of the geometry shader's
    * *output primitives*, so a strip emitter's records are the assembled
    * primitive sequence (a 4-vertex triangle_strip is 6 records:
    * v0 v1 v2 / v2 v1 v3), not the raw EmitVertex order.  The Vulkan
    * frontend has no GL xfb and keeps the raw per-site layout. */
   bool gs_assemble_output_stream;
   /* The two halves of the geometry frontend contract, declared by every
    * frontend that compiles a geometry stage:
    *
    * gs_layer_replay: this frontend replays the stage once per framebuffer
    * layer and keeps only that layer's vertices (Vulkan layered rendering).
    * The compiler turns it into the ABI's layer-filter offset, which is what
    * the keep guard, the gl_Layer lowering and the layer cull read.
    *
    * gs_assemble_output_stream: transform feedback captures the vertices of
    * the stage's *output primitives*, so a strip emitter's records are the
    * assembled sequence (a 4-vertex triangle_strip is 6 records) rather than
    * the raw EmitVertex order.  GL says true, Vulkan has no xfb and says
    * false. */
   bool gs_layer_replay;
   /* A generated passthrough GS writes each private record field once.
    * Its independent stores may consume the corresponding SIO input early. */
   bool gs_disjoint_capture_stores;
   /* Use varying_masks even when all masks are zero.  Linked drivers need
    * to distinguish "the consumer reads no varyings" from standalone
    * per-stage layout discovery. */
   bool use_linked_varying_masks;
   /* Number of entries in each supplied per-attribute array. */
   unsigned vertex_attribute_count;
   /* Per-attribute bound component count for the vertex input fetch. */
   const uint8_t *vertex_components;
   /* Per-attribute GL instancing divisor: an attribute whose
    * vertex_instance_zero_mask bit is clear and whose divisor is 0 fetches by
    * vertex id, divisor 1 by the raw instance id, and n > 1 lowers the
    * instance id division by n into the multiply-high sequence. */
   const uint32_t *vertex_instance_divisors;
   /* The frontend uses the hardware instance counter within each draw. */
   bool native_instance_id;
   /* Instance-rate attributes whose Vulkan divisor is 0 (broadcast): their
    * fetch index is a constant zero because the descriptor base already names
    * the element.  Kept beside the divisor array rather than inside it so the
    * legal divisor UINT32_MAX stays expressible. */
   uint32_t vertex_instance_zero_mask;
   /* Every instance-rate attribute, for any divisor (including 0).  The
    * submit path replays a multi-instance draw once per instance and bakes
    * the selected element into that binding's buffer descriptor
    * (loongvk_vertex_instance_offset in loongvk_submit.c), so the hardware
    * fetch index is a constant zero for all of them - deriving a nonzero
    * index here (instance id / divisor, or the raw vertex id for divisor 0)
    * would add the element a second time and walk the fetch out of the
    * descriptor window.  The element comes from the descriptor, never from
    * the index. */
   uint32_t vertex_instance_rate_mask;
   /* Attributes whose descriptor base already names the selected element.
    * Their formatted buffer fetch uses a zero index while retaining a valid
    * nonzero descriptor stride. */
   uint32_t vertex_fetch_zero_mask;
   bool dynamic_vertex_stride;
   /* Per-attribute packed vertex input lowering mode (default = hardware
    * descriptor conversion). */
   const uint8_t *vertex_packed_formats;
   /* Per-texture-unit explicit-LOD sampler state for the textureLod
    * mip-load fold (may be NULL; indexed by the NIR texture unit). */
   const struct lco_sampler_lod_state *sampler_lod;
   unsigned sampler_lod_count;
   /* Shared varying IO mask for a linked VS/FS pair.  When nonzero the
    * varying layout is allocated from this union of vertex outputs and
    * fragment inputs, so both stages assign the same physical channels even
    * when one stage consumes a subset of the varyings.  Zero keeps the
    * per-stage allocation. */
   struct lco_varying_masks varying_masks;
   /* Slots the producing stage writes; the linked layout numbers these
    * first so the producer's export windows stay inside its attribute
    * count.  Zero keeps the semantic-priority order. */
   uint64_t producer_varying_slots;
   /* Linked consumer inputs, independent of XFB capture outputs. Zero is a
    * known empty interface only when consumer_varying_slots_valid is set.
    */
   uint64_t consumer_varying_slots;
   bool consumer_varying_slots_valid;
};


struct lco_compile_options {
   /* A work unit admits one selection, machine pipeline, allocation engine
    * or spill rewrite attempt. Zero selects the compiler's default limit.
    * Cancellation is polled on the compiling thread between passes/attempts. */
   uint32_t attempt_limit;
   bool (*is_cancelled)(void *data);
   void *cancel_data;
   struct lco_compile_stats *stats;
   struct lco_target_id target;
   struct lco_pipeline_specialization pipeline;
   struct lco_stage_abi abi;
   struct lco_frontend_key frontend;

   bool dump_ir;
   bool dump_asm;
   /* Offline comparison with Gallium's single-level implicit sampling path. */
   bool native_implicit_gradients;
   bool validate_ir;
   const struct lco_test_options *test_options;
   /* Emit each 32-bit constant-buffer row as four scalar load_s_buff_w1
    * operations instead of one four-register load_s_buff_w4 group.  The wide
    * form needs a 4-aligned four-slot group, but a component-major consumer
    * reads the four words of a row far apart, so every row holds three extra
    * slots for that whole span and the 102-slot file fragments until no
    * aligned group fits.  The scalar form needs neither group nor alignment,
    * and the scalar-load sink places each word next to its reader.  This is a
    * register-pressure retry (see lco_compile_shader_nir) used only for a
    * shader that failed with LCO_FAILURE_SGPR_EXHAUSTED, not a default: it
    * multiplies the row count by four. */
   bool scalar_ubo_rows;
   /* 0 keeps the compiler's escalating defaults.  Non-zero is a hard cap on
    * the spill slots the post-RA recovery may use and gets exactly one
    * attempt; an insufficient budget fails as LCO_FAILURE_SCRATCH_BUDGET. */
   uint32_t scratch_spill_budget;
   /* 0 means "no limit".  Non-zero is the total per-invocation scratch the
    * driver is prepared to bind.  The compiled shader's reported
    * scratch_size must fit, whether the slots came from the pre-selection
    * spiller or the post-RA retry, so a driver with a fixed allocation gets a
    * refusal instead of a shader that writes past it. */
   uint32_t scratch_bytes_budget;
   /* Debug: shrink the lane-mask window by this many slots so a small shader
    * is forced through the mask spill path.  Zero everywhere in production;
    * the window can only be lowered, never raised. */
   uint32_t mask_window_shrink;
   /* Run the rematerializer with pressure marking forced on.  The
    * post-RA retry sets this for its second attempt; a first compile leaves it
    * false so success paths keep their bytes.  Unlike LOONG_SCRATCH_SPILL this
    * needs no private-segment carrier, so it also covers graphics stages. */
   bool enable_pressure_remat;

};

#endif
