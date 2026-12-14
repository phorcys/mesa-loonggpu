/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_NIR_INTERNAL_H
#define LCO_NIR_INTERNAL_H

#include "lco_compile.h"

#include "lco_compiler.h"
#include "lco_isel.h"


#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "compiler/nir/nir_loop_analyze.h"
#include "nir_intrinsics.h"

#include <stdio.h>
#include <string.h>

bool
lco_flip_sample_v(nir_builder *b, nir_instr *instr, void *data);

bool
lco_round_array_coord(nir_builder *b, nir_instr *instr, void *data);

bool
lco_vulkan_lower_texture_query_lod(nir_builder *b, nir_instr *instr, void *data);

nir_def *
lco_vulkan_query_lod_footprint(nir_builder *b, const nir_tex_instr *tex,
                              nir_def *size, nir_def *dx, nir_def *dy,
                              nir_def *isotropic);

nir_def *
lco_cube_project_footprint(nir_builder *b, nir_def *direction, nir_def **face,
                           nir_def **dx, nir_def **dy);

nir_def *
lco_cube_unproject(nir_builder *b, nir_def *face, nir_def *a, nir_def *c);

nir_def *
lco_vulkan_sample_bias(nir_builder *b, nir_def *filters, nir_def *shader_bias);

bool
lco_vulkan_lower_reduction(nir_builder *b, nir_tex_instr *tex, void *data);

bool
lco_vulkan_lower_sample_lod(nir_builder *b, nir_tex_instr *tex, void *data);

bool
lco_vulkan_lower_snorm8_volume(nir_builder *b, nir_tex_instr *tex, void *data);

nir_def *
lco_vulkan_sampler_descriptor(nir_builder *b, nir_def *handle);

bool
lco_has_narrow_memory_access(nir_shader *nir);

/* VK_KHR_16bit_storage storageInputOutput16: widen 16-bit load_input /
 * store_output to 32-bit (values convert at the boundary).  No-op unless the
 * shader really declares narrow IO, which needs the feature advertised. */
bool
lco_lower_narrow_io(nir_builder *b, nir_intrinsic_instr *intrin, void *data);

bool
lco_lower_narrow_combine(nir_builder *b, nir_instr *instr, void *data);

void
lco_hoist_fragment_depth_stores(nir_shader *nir);

unsigned
lco_io_type_size(const struct glsl_type *type, bool bindless);

bool
lco_lower_64bit_pack(nir_builder *b, nir_instr *instr, void *data);

bool
lco_lower_fquantize2f16_instr(nir_builder *b, nir_instr *instr, void *data);

/* The directed f32->f16 modes the single hardware carrier cannot produce
 * (f2f16_rtz/rd/ru), built from the round-to-nearest conversion plus a half
 * grid step.  Runs in preprocessing, before selection. */
bool
lco_lower_f2f16_instr(nir_builder *b, nir_instr *instr, void *data);

void
lco_lower_gs_instancing(nir_shader *gs);

bool
lco_lower_int64_to_f64(nir_builder *b, nir_instr *instr, void *data);

bool
lco_lower_point_size(nir_builder *b, nir_instr *instr, void *data);

/* Drop a vertex shader's PointSize store when nothing can observe its value. */
bool
lco_lower_unobservable_vertex_point_size(nir_builder *b, nir_instr *instr,
                                         void *data);

bool
lco_merge_outputs_in_block(nir_builder *b, nir_block *block);

bool
lco_narrow_atomic_supported(const nir_instr *instr, const void *data);

nir_mem_access_size_align
lco_narrow_mem_access_size_align(nir_intrinsic_op intrin, uint8_t bytes,
                                 uint8_t bit_size, uint32_t align_mul,
                                 uint32_t align_offset, bool offset_is_const,
                                 enum gl_access_qualifier access,
                                 const void *cb_data);

/* Upper bound on the implicit samples one fragment shader may promote to
 * explicit gradients.  The promotion adds a gradient plus a LOD
 * normalization sequence per sample, and the Shader Info code_size field is
 * 16 bits wide, so a shader with many implicit samples has to keep the
 * native implicit metric.  A shader that needs the alignment has a handful
 * of samples, so 32 leaves the bulk of the field to the rest of the shader. */
#define LCO_MAX_PROMOTED_IMPLICIT_SAMPLES 32

unsigned
lco_count_promotable_implicit_samples(nir_shader *nir, uint32_t native_samplers);

bool
lco_flushes_f32_result(nir_scalar value);

bool
lco_explicit_implicit_gradients(nir_builder *b, nir_instr *instr, void *data);

bool
lco_normalize_txd_gradients(nir_builder *b, nir_instr *instr, void *data);

bool
lco_rewrite_invocation_id_zero(nir_builder *b, nir_intrinsic_instr *intr,
                               void *data);

bool
lco_lower_fp64_controls(nir_shader *nir);

bool lco_opt_fragment_loop_survivors(nir_shader *nir);

void
lco_scalarize_nir(nir_shader *nir);

void
lco_nir_invert_if(nir_if *nif);

void
lco_convert_loop_to_lcssa(nir_loop *loop);

/* Rewrite a divergent loop terminator of the form
 * "if (live) { body } else { break }" into "if (!live) break; else body" so
 * the divergent-loop plan can select it (the plan requires the break block to
 * follow the branch and the continue arm to follow the break). */
bool
lco_canonicalize_divergent_terminators(nir_shader *nir);

bool
lco_lower_vulkan_loop_tail_tests(nir_shader *shader);

/* Prove (and, for a mirrored loop terminator, repair) the CFG shapes the
 * mask equations assume.  See lco_nir_canonicalize_cf.c for the exact
 * properties; a shape outside them is refused with a message naming the
 * block, because no single mask value describes it.  Runs only under
 * LCO_CF_CANON, so the default pipeline is unchanged. */
struct lco_cf_canon_stats {
   unsigned ifs;
   unsigned loops;
   unsigned terminators;
   unsigned breaks;
   unsigned continues;
   unsigned repairs;
};

unsigned lco_nir_flatten_switch_loops(nir_function_impl *impl);

bool
lco_nir_canonicalize_cf(nir_shader *nir, struct lco_cf_canon_stats *stats,
                        char *error, size_t error_size);

void
lco_nir_canonicalize_cf_stats_print(const struct lco_cf_canon_stats *stats,
                                    FILE *fp);

/* Lower a per-lane bounded geometry-emit loop into a wave-uniform loop with
 * the original per-lane condition moved onto an inner guard.  A per-lane loop
 * carrying EmitVertex wedges the LG200 gfx ring (see the pass body). */
bool
lco_uniformize_emit_loops(nir_shader *nir);

void
lco_sink_alu_below_reads(nir_shader *nir, bool narrow_ubo);

bool
lco_split_wide_ubo_loads(nir_builder *b, nir_instr *instr, void *data);

bool
lco_fold_ubo_table(nir_builder *b, nir_alu_instr *alu, void *data);

/* Merge constant-offset UBO loads that share the same 16-byte window into a
 * single load_ubo_vec4.  LG200's constant-buffer reads are vec4-wide and
 * scalarized, so repeated whole-window descriptor loads waste the small
 * ordinary SGPR window.  Only 32-bit single loads are merged; everything
 * else keeps its original lowering. */
void
lco_merge_ubo_vec4_loads(nir_shader *nir);

/* Cube sampling as a 2D-array fetch: rewrites a cube sample into a 2D-array
 * sample whose third coordinate is the projected face index.  Opt-in through
 * LOONG_CUBE_PROJECT=1; see lco_nir_lower_cube.c. */
bool lco_cube_project_enabled(void);
bool lco_nir_lower_cube_to_array(nir_shader *shader, bool vulkan, bool sampler_minmax);

/* Report an unsupported matrix operation before changing any variable type. */
bool lco_lower_cooperative_matrix(nir_shader *shader, bool *supported);

#endif /* LCO_NIR_INTERNAL_H */
