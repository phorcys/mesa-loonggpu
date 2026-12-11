/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_COMPILE_H
#define LCO_COMPILE_H

#include "compiler/nir/nir.h"
#include "lco_abi.h"
#include "lco_error.h"
#include "lco_ir.h"
#include "lco_shader_info.h"
#include "lco_options.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* The GS-to-fragment attribute map has 32 entries. Individual shaders
 * must also fit their position and varying records in the SIO1 window. */
#define LCO_GS_MAX_VARYINGS 32

/* API vertex limit per invocation. The host encodes 256 as zero in its
 * eight-bit output count; record capacity is validated separately. */
#define LCO_GS_DYNAMIC_MAX_VERTICES 256

/* options.frontend.vertex_instance_zero_mask names the instance-rate attributes whose
 * Vulkan divisor is 0 (instance broadcast): the descriptor base already names
 * the selected element, so the fetch index is a constant zero.  The divisor
 * itself is carried as its real value in vertex_instance_divisors[]; a sentinel
 * there would be indistinguishable from the legal divisor UINT32_MAX. */

/* Packed 32-bit 10_10_10_2 vertex inputs.  The LG200 buffer descriptor table
 * has no RGB10A2 tuple, so the driver selects an R32_UINT descriptor and the
 * backend fetches the raw word, extracts the 10/2-bit channels, and converts
 * them to the GL vertex-attribute semantics. */
enum lco_vertex_input_packed {
   LCO_VERTEX_INPUT_DEFAULT,
   LCO_VERTEX_INPUT_RGB10A2_USCALED,
   LCO_VERTEX_INPUT_RGB10A2_SSCALED,
   LCO_VERTEX_INPUT_RGB10A2_UNORM,
   LCO_VERTEX_INPUT_RGB10A2_SNORM,
   LCO_VERTEX_INPUT_BGR10A2_USCALED,
   LCO_VERTEX_INPUT_BGR10A2_SSCALED,
   LCO_VERTEX_INPUT_BGR10A2_UNORM,
   LCO_VERTEX_INPUT_BGR10A2_SNORM,
   /* Three consecutive channels, each read through an R descriptor. */
   LCO_VERTEX_INPUT_RGB8,
   LCO_VERTEX_INPUT_RGB16,
   /* Half-float channels fetched as unsigned 16-bit words. */
   LCO_VERTEX_INPUT_FLOAT16_R,
   LCO_VERTEX_INPUT_FLOAT16_RG,
   LCO_VERTEX_INPUT_FLOAT16_RGB,
   LCO_VERTEX_INPUT_FLOAT16_RGBA,
   /* 64-bit components fetched as pairs of unsigned 32-bit words. */
   LCO_VERTEX_INPUT_64BIT_R,
   LCO_VERTEX_INPUT_64BIT_RG,
   LCO_VERTEX_INPUT_64BIT_RGB,
   LCO_VERTEX_INPUT_64BIT_RGBA,
};



void
lco_scale_vertex_position_nir(nir_shader *nir, unsigned steps);

/* Threading and lifetime contract.
 *
 * Different shaders may be compiled concurrently in one process: the compiler
 * keeps no mutable file-scope state, every pass receives its IR explicitly,
 * and the scratch-spill budget is an argument.  A `struct lco_program` and
 * all pass state belong to the caller for the duration of one call; on
 * failure the program may only be finished, not reused or inspected as if the
 * pipeline had completed.  `lco_binary` is owned by the caller and must be
 * released with lco_binary_finish().  Shared driver caches (the Gallium disk
 * cache and the Vulkan pipeline cache) are the caller's responsibility to
 * lock.
 */
/* The rescue paths an exhausted compile can try after its first attempt.  They
 * are invisible from outside - a shader that only compiles on the third attempt
 * is indistinguishable from one that compiled first time - so the binary
 * records what was tried and what worked.  A driver log can then say
 * "sgpr-exhausted, retried with scalar UBO rows and pressure rematerialization,
 * the second one produced a binary". */
enum lco_rescue {
   LCO_RESCUE_NONE = 0,
   /* Compute only: NIR scratch spilling into the private segment. */
   LCO_RESCUE_SCRATCH_SPILL = 1u << 0,
   /* Emit each constant-buffer row as four scalar load_s_buff_w1 rows. */
   LCO_RESCUE_SCALAR_UBO_ROWS = 1u << 1,
   /* Force the IR pressure rematerializer on. */
   LCO_RESCUE_PRESSURE_REMAT = 1u << 2,
};

struct lco_binary {
   uint32_t *code;
   size_t code_size;
   size_t instruction_count;
   struct lco_shader_info info;
   enum lco_status status;
   enum lco_compile_stage completed_stage;
   /* Structured reason for status != LCO_SUCCESS.  Callers branch on this
    * rather than on the human-readable error string.  It describes the last
    * attempt, so a failure that every rescue path also hit keeps its reason and
    * a rescued failure reports LCO_FAILURE_NONE; the history is in
    * rescues_attempted/rescues_succeeded. */
   enum lco_failure_reason failure;
   /* Present when failure is one of the LCO_FAILURE_*_EXHAUSTED reasons. */
   struct lco_ra_demand ra_demand;
   /* Which rescue paths ran, and which of them produced this binary. */
   enum lco_rescue rescues_attempted;
   enum lco_rescue rescues_succeeded;
   char error[160];
};

extern const nir_shader_compiler_options lco_nir_options;
const nir_shader_compiler_options *lco_get_nir_options(mesa_shader_stage stage);

/* Structured reason a status maps to.  Every failure path stores this on the
 * binary so the driver branches on an enum instead of an error string; a path
 * that fills the binary itself (lco_nir_fail) uses the same mapping. */
enum lco_failure_reason lco_failure_reason_for_status(enum lco_status status);

/* Format "<diagnostic> (reason: <reason-name>)" into buf for driver logs.  A
 * NULL binary or an empty diagnostic still names the reason. */
void lco_binary_error_with_reason(const struct lco_binary *binary, char *buf,
                                  size_t size);

/* Standalone GL NIR and replay can complete both steps in one request.
 * Drivers specialize preprocessed variants before lco_compile_shader_nir. */
enum lco_status lco_preprocess_and_compile_nir(nir_shader *nir,
                                               const struct lco_compile_options *options,
                                               struct lco_binary *out);

/* Run before cloning and specializing shader variants. False means that
 * target legalization could not complete. Discard that NIR on failure. */
bool lco_preprocess_nir(nir_shader *nir);

enum {
   /* Compiler-private marker: prevents repeated preprocessing from applying
    * the LG200 gradient correction more than once. */
   LCO_TEX_BACKEND_GRADIENT_NORMALIZED = 1u << 0,
   LCO_TEX_BACKEND_LINEAR_SLICE = 1u << 1,
   LCO_TEX_BACKEND_VOLUME_FALLBACK = 1u << 2,
   LCO_TEX_BACKEND_CUBE_SAMPLER_STATE = 1u << 3,
   LCO_TEX_BACKEND_CUBE_SELECTED_IMAGE = 1u << 4,
   LCO_TEX_BACKEND_BIAS_APPLIED = 1u << 5,
   LCO_TEX_BACKEND_POINT_TAP = 1u << 6,
   LCO_TEX_BACKEND_REDUCTION = 1u << 7,
   LCO_TEX_BACKEND_SAMPLER_METADATA = 1u << 8,
   LCO_TEX_BACKEND_IMMUTABLE_ISOTROPIC = 1u << 9,
   LCO_TEX_BACKEND_FACE_GRADIENT = 1u << 10,
   LCO_TEX_BACKEND_PREFETCHED_DESCRIPTORS = 1u << 11,
   /* A floating-point Vulkan LOD query whose sampler can enable multiple taps. */
   LCO_TEX_BACKEND_ANISOTROPIC_LOD_QUERY = 1u << 12,
};

/* Vulkan color cube views use a 2D-array descriptor over their faces. */
void lco_lower_fp16_rounding(nir_shader *nir);
void lco_lower_vulkan_non_seamless_cube(nir_shader *nir);
void lco_lower_vulkan_anisotropy(nir_shader *nir, bool sampler_minmax);
bool lco_preprocess_vulkan_nir(nir_shader *nir, bool sampler_minmax);
/* A non-NULL output enables early private-array unrolling for compute and
 * reports whether the caller needs to retry without it on compile failure. */
bool lco_preprocess_vulkan_nir_with_scratch(nir_shader *nir, bool sampler_minmax,
                                           bool spill_small_arrays,
                                           bool *attempted_private_unroll);

/* As lco_preprocess_nir(), with control over the implicit-gradient promotion:
 * promoting a texture sample to explicit gradients duplicates derivative work
 * per sample.  A stage whose samplers are all bound to single-level views has
 * no LOD metric to honour, so the promotion is unnecessary there. */
bool lco_preprocess_nir_gradients(nir_shader *nir, bool promote_implicit);

/* Seamless cube filtering (GLES3 always; GL through
 * GL_TEXTURE_CUBE_MAP_SEAMLESS).  Runs per variant, after the shader state's
 * projection turned a cube sample into a 2D-array fetch, and rebuilds the
 * bilinear footprint from four level-explicit fetches whose out-of-face taps
 * are re-projected onto the neighbour face, because the array sampler clamps
 * the footprint at the layer edge.  sampler_lod is the frontend's
 * per-texture-unit table; a unit whose cube_filter_flags is zero is left
 * alone. */
bool lco_nir_lower_cube_seamless(
   nir_shader *shader, const struct lco_sampler_lod_state *sampler_lod, unsigned count);

/* Rewrite this shader's implicit-LOD 2D/cube samples into explicit-gradient
 * ones so both paths share a LOD metric.  Applied by the frontend per variant,
 * because a stage whose samplers are all single-level has no metric to honour
 * and should keep the cheaper native form. */
void lco_promote_implicit_gradients(nir_shader *nir);
/* The early scratch-spill budget is per call; zero falls back to the
 * LCO_FLAG_SCRATCH_SPILL environment value.  It is not process/thread state,
 * so two concurrent pipeline compilations cannot observe each other's
 * retry budget. */
bool lco_preprocess_nir_with_sample_v_flip(nir_shader *nir, bool sample_v_flip,
                                           unsigned scratch_spill_budget,
                                           bool promote_implicit_gradients);
/* Vulkan frontends only, after the shared preprocessing: drop a vertex
 * shader's gl_PointSize store when nothing can observe its value.  Vulkan
 * advertises the fixed pointSizeRange [1, 1] with largePoints off, so every
 * value the shader writes clamps onto the same 1.0 the fixed-function
 * rasterizer uses and the store is dead.  Gallium/GL keeps the store: GL's
 * point size range is not fixed, and the vertex point size rides the
 * miscellaneous vector of the position record.  A transform-feedback capture
 * keeps the store in both frontends. */
void lco_drop_unobservable_vertex_point_size(nir_shader *nir);

void lco_binary_finish(struct lco_binary *binary);

/* Select up to two always-inside channels when appended planes do not fit. */
unsigned lco_reusable_depth_planes(nir_function_impl *impl, unsigned payload);

/* Physical varying-slot masks of one NIR stage (vertex outputs / fragment
 * inputs), partitioned by interpolation mode.  The driver ORs the masks of a
 * linked pair and passes the union through
 * lco_compile_options.frontend.varying_masks. */
bool lco_varying_io_mask(nir_shader *nir, struct lco_varying_masks *masks);

/* Compiles and may optimize the specialized NIR in place. */
struct lco_work_budget {
   const struct lco_compile_options *options;
   unsigned used;
   enum lco_status status;
};

/* Use the same work counter and cancellation callback for alternative
 * lowerings of one driver request. Each attempt consumes its NIR input. */
enum lco_status lco_compile_shader_nir_with_budget(
   nir_shader *nir, struct lco_work_budget *work, struct lco_binary *out);

enum lco_status lco_compile_shader_nir(
   nir_shader *nir, const struct lco_compile_options *options,
   struct lco_binary *out);

#endif
