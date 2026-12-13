/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_PROGRAM_H
#define LOONG_PROGRAM_H

#include "lco_compile.h"
#include "loong_shader_upload.h"
#include "loong_state.h"
#include "pipe/p_context.h"

#include <stdbool.h>
#include <stddef.h>

struct loong_context;

struct loong_shader_key {
   /* Units where the LOD metric cannot change filtering or mip selection. */
   uint32_t native_implicit_sampler_mask;
   bool geometry_pipeline;
   bool flatshade_color;
   bool polygon_stipple;
   bool point_smooth;
   bool line_smooth;
   /* Line stipple emulation: the rasterizer applies the programmed 16-bit
    * pattern one bit per fragment and ignores Line Raster.Stipple Factor, so
    * a factor above 1 is computed in the fragment shader instead.  That needs
    * the fragment's along-line phase, so the vertex stage exports the segment
    * start in window coordinates as a flat varying at stipple_slot (part of
    * the key so both stages agree); window_half/window_center carry the
    * viewport and window_flip_y the driver's y flip. */
   bool line_stipple_emu;
   bool window_flip_y;
   uint8_t stipple_slot;
   uint8_t stipple_factor;
   uint16_t stipple_pattern;
   float window_half[2];
   float window_center[2];
   /* Measure pass: the vertex stage exports each vertex's window position
    * through transform feedback so the driver can materialise the stipple
    * path lengths (a repeat factor needs the phase accumulated across the
    * primitive's segments).  stipple_offset shifts the exported segment start
    * backwards along the segment by the phase already consumed, which makes
    * the fragment shader's distance-to-start phase cumulative. */
   bool stipple_measure;
   float stipple_offset[2];
   /* Smooth lines combine the pattern with the line's alpha coverage; plain
    * stippled lines keep the boolean pattern and discard the off fragments. */
   bool stipple_smooth;
   /* Which window axis the stipple counter advances along (0 = x, 1 = y):
    * the phase is the absolute distance along that axis, so a perpendicular
    * offset of the two coordinate spaces cannot pollute it. */
   uint8_t stipple_major;
   /* gl_FrontFacing rules (fragment stage only): GL requires the fragments of
    * line and point primitives - and of polygons the rasterizer draws as
    * lines or points - to be front-facing, while a polygon drawn as a fill
    * reports its geometric face.  Keyed from the draw's primitive kind and
    * the per-face polygon modes so the fragment shader can select. */
   bool face_rules_keyed;
   bool face_always_front;
   bool use_linked_varying_masks;
   bool consumer_varying_mask_valid;
   uint8_t fragment_output_count;
   enum lco_fragment_export_format
      fragment_export_formats[LCO_FRAGMENT_OUTPUTS];
   uint8_t fragment_export_channels[LCO_FRAGMENT_OUTPUTS];
   /* Bitmask of targets with no attachment (GL_NONE draw buffer); the
    * fragment-export type contract is skipped for them. */
   uint8_t fragment_export_untyped;
   bool multisample;
   uint8_t sample_mask;
   bool alpha_to_coverage;
   /* GL_SAMPLE_ALPHA_TO_ONE: replace the exported colour alpha with one
    * after alpha-to-coverage has consumed the shader's original alpha
    * (lco_compile.h alpha_to_one; the Vulkan driver already keys it). */
   bool alpha_to_one;
   bool null_fragment_export;
   /* GS streamout stores are only compiled into the bound-during-xfb
    * variant; outside BeginTransformFeedback the same GS runs with the
    * zero descriptor dropped by construction instead of by store gating. */
   bool xfb_active;
   /* Indexed XFB draws are rewritten to non-indexed; the vertex stage then
    * loads the original index values from the expansion upload instead of
    * using the sequential hardware vertex id for gl_VertexID. */
   bool xfb_index_expansion;
   /* Per-attribute component count for the vertex input fetch.  The GLSL
    * shader declares vec4 inputs, but the bound vertex element may provide
    * fewer components; the backend fetches min(declared, element) and pads
    * the rest so a c4 fetch never reads past a partial stride. */
   uint8_t vertex_components[VERT_ATTRIB_MAX];
   /* Per-attribute GL vertex-attribute divisor (0 = per-vertex fetch). */
   uint32_t vertex_instance_divisors[VERT_ATTRIB_MAX];
   /* Per-attribute packed 10_10_10_2 lowering mode. */
   uint8_t vertex_packed_formats[VERT_ATTRIB_MAX];
   /* Union of the linked VS/FS varying slots, so both stages allocate the
    * same physical channels even when one stage consumes a subset.  The
    * masks are partitioned by interpolation mode so the fragment input
    * configuration and dense attribute-window order agree between the
    * unlinked stages. */
   uint64_t varying_mask;
   uint64_t flat_varying_mask;
   uint64_t noperspective_varying_mask;
   /* Slots the *producer* stage writes.  The linked union is allocated
    * producer-first so a vertex stage that writes only a subset still
    * exports into the dense windows 0..producer_count-1 that the LG200
    * fragment attribute map can address. */
   uint64_t producer_varying_mask;
   /* Fragment inputs used to omit GS outputs that only feed XFB. */
   uint64_t consumer_varying_mask;
   /* VS position payload read by the GS, independent of GS outputs. */
   uint8_t producer_clip_count;
   uint8_t producer_distance_payload;
   bool producer_writes_point_size;
   bool producer_writes_position_misc;
   /* Per-unit sampler LOD state the textureLod mip-load lowering folds in
    * (the mip load bypasses the sampler unit).  Only the units a shader
    * actually reads with an explicit LOD are keyed; the rest are zeroed in
    * loong_shader_get_variant so unrelated state changes cannot churn
    * variants. */
   struct lco_sampler_lod_state sampler_lod[LOONG_MAX_TEXTURE_SAMPLERS];
   /* Per-unit sampler compare function, captured for the units the fragment
    * stage reads a CUBE shadow sample from.  The hardware shadow form the
    * instruction selection knows covers 1D/2D/RECT only, so a cube shadow is
    * lowered to a plain cube sample plus an in-shader compare, which needs
    * the comparison function at compile time.  Units without a cube shadow
    * read stay zeroed so unrelated sampler changes cannot churn variants. */
   uint8_t shadow_compare[LOONG_MAX_TEXTURE_SAMPLERS];
   /* Bit i set: texture unit i reads a CUBE shadow from a *floating-point*
    * depth texture (Z32_FLOAT / Z32_FLOAT_S8X24).  GL clamps the comparison
    * reference to [0,1] only for fixed-point depth formats; a float depth
    * compares the raw reference, so the emulated comparison must skip the
    * saturate for exactly those units.  The CTS reference model states the rule
    * (tcuTexCompareVerifier.cpp:58: "if comparing against a floating point
    * texture, ref (and value) is not clamped"). */
   uint32_t shadow_float_mask;
   /* LCO codegen fingerprint of the switches (LCO_/LOONG_/LOONGVK_) in force
    * when the variant was compiled.  The in-memory variant list compares only
    * the serialized key, so a switch flip has to be part of the key or the
    * list hands back machine code compiled under the other configuration (the
    * disk key already folds the fingerprint; this is the second cache level).
    * loong_draw.c fills it at every key construction from
    * lco_codegen_fingerprint(). */
   uint32_t codegen_fingerprint;
};

/* The resolved shader pair is a function of the bound state plus the three draw
 * keys.  Every pipe_context setter bumps ctx->state_generation and every path
 * that drops the pair marks this cache invalid, so a draw that repeats the same
 * keys under an unchanged generation resolves to exactly the variants that are
 * still installed and can return without walking the variant lists.
 *
 * The keys are stored in full and compared with memcmp rather than by hash: a
 * collision here would run the wrong program, and the struct is small enough
 * that the comparison stays far below the three variant-list walks it replaces.
 * The two per-draw flags are validated separately because the pair preparation
 * reads them from the context (null_fragment_export, xfb payload) in addition
 * to their presence in the keys. */
struct loong_prepared_pair_cache {
   struct loong_shader_key vs_key;
   struct loong_shader_key gs_key;
   struct loong_shader_key fs_key;
   uint64_t generation;
   bool stipple_measure;
   bool xfb_index_active;
   bool valid;
};

/* GL clamps the shadow-compare reference (and the compared depth) to [0,1]
 * only for fixed-point depth formats; a floating-point depth texture compares
 * the raw values. */
static inline bool
loong_depth_format_is_float(enum pipe_format format)
{
   return format == PIPE_FORMAT_Z32_FLOAT ||
          format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
}

struct loong_shader_variant {
   struct loong_shader_key key;
   /* LCO codegen-switch fingerprint at the time this variant was compiled;
    * the in-memory lookup compares it (the disk key has its own copy). */
   uint32_t codegen_fingerprint;
   struct lco_binary binary;
   struct loong_shader_upload upload;
   uint32_t texture_sampler_mask;
   /* Texture units the shader reads through a texel-buffer (samplerBuffer)
    * descriptor.  A buffer load reinterprets the slot's 16 descriptor bytes
    * as {base, stride, size}, so an unbound unit needs a buffer-shaped
    * zero-filled descriptor; the 1x1 image fallback used for image samplers
    * would be read as a base/stride pair and dereferenced. */
   uint32_t texture_buffer_mask;
   uint8_t polygon_stipple_sampler;
   /* gl_Layer source tracking: when the shader writes gl_Layer from a
    * uniform, layer_uniform_offset holds the byte offset inside the
    * stage's constant data and the draw reads it to program the hardware
    * layer select (the ring route is not consumed by the rasterizer). */
   bool writes_layer;
   bool layer_from_uniform;
   unsigned layer_uniform_offset;
   struct loong_shader_variant *next;
};

struct loong_shader_state;
enum loong_rect_shader {
   LOONG_RECT_NONE,
   LOONG_RECT_FILL,
   LOONG_RECT_COPY,
};

enum loong_rect_shader loong_rect_shader_pair(const struct loong_shader_state *vs,
                                              const struct loong_shader_state *fs);

enum loong_shader_status {
   LOONG_SHADER_SUCCESS,
   LOONG_SHADER_ERROR_INVALID_ARGUMENT,
   LOONG_SHADER_ERROR_OUT_OF_MEMORY,
   /* The shader uses a feature this backend does not implement.  Kept apart
    * from COMPILE so an API-level debug consumer can classify it as a
    * capability answer instead of a compiler failure. */
   LOONG_SHADER_ERROR_UNSUPPORTED,
   LOONG_SHADER_ERROR_COMPILE,
   LOONG_SHADER_ERROR_UPLOAD,
   LOONG_SHADER_ERROR_LINK,
   LOONG_SHADER_ERROR_RESOURCE,
};

void loong_program_init(struct pipe_context *pctx);
bool loong_program_can_follow_clear(const struct loong_shader_state *shader);
bool loong_fragment_can_skip(const struct loong_shader_state *shader);

enum loong_shader_status
loong_shader_get_variant(void *shader_state,
                         const struct loong_shader_key *key,
                         const struct loong_shader_variant **out,
                         char *error, size_t error_size);

/* Variant-cache activity for one shader state, reported per phase.  The lookup
 * cost is separable from the first-compile cost, so a hit and a compile are
 * never folded into one number:
 *
 *   lookups - every accepted loong_shader_get_variant() call;
 *   hits    - the linear walk matched an existing variant;
 *   misses  - the walk matched nothing (so miss = lookup - hit);
 *   compiles- a variant was compiled *and* uploaded successfully;
 *   code_bytes - accumulated LCO code size of those successful compiles.
 *
 * miss > compile means the walk discarded a key that could not be compiled
 * (lowering/upload failure), which is paid again on the next draw: that is a
 * different defect from cache churn and stays visible.
 *
 * The four ns fields accumulate os_time_get_nano() deltas over successful
 * compiles only - lookup covers key normalization plus the whole walk, lower
 * covers the NIR clone and lowering, lco the compiler call, upload the BO
 * create/map/copy.  A failed compile therefore leaves its partial phase out, so
 * these are per-phase costs, not a wall-clock total.
 *
 * walk_compares/walk_max size the linear walk itself: every variant the
 * conjunction was evaluated against, and the deepest walk seen.  The list is
 * head-inserted, so a repeat of the key compiled last costs one comparison
 * while the oldest variant costs one per entry - these two numbers decide
 * whether an index is worth its slower insert/miss path. */
struct loong_shader_variant_stats {
   uint64_t lookups;
   uint64_t hits;
   uint64_t misses;
   uint64_t compiles;
   uint64_t code_bytes;
   uint64_t walk_compares;
   uint64_t walk_max;
   uint64_t lookup_ns;
   uint64_t lower_ns;
   uint64_t lco_ns;
   uint64_t upload_ns;
   /* Persistent variant cache.  disk_hits are variants that came from the
    * cache instead of a compile, disk_misses are lookups that reached the
    * cache and found nothing usable (absent, corrupt or foreign), and
    * disk_stores are the entries written after a successful compile.  The byte
    * counters are the payload sizes, and disk_ns is the time spent in the
    * cache get/put itself, kept apart from the compile phases above so a
    * cold-start improvement cannot be confused with a steady-state one. */
   uint64_t disk_hits;
   uint64_t disk_misses;
   uint64_t disk_stores;
   uint64_t disk_bytes_read;
   uint64_t disk_bytes_written;
   uint64_t disk_ns;
};

/* Copies the counters of one shader state.  Fails closed: a NULL output is
 * ignored, and a NULL/unknown state yields an all-zero record, so a caller can
 * report unconditionally. */
void loong_shader_variant_stats_get(const void *shader_state,
                                    struct loong_shader_variant_stats *out);

bool loong_validate_shader_pair(const struct lco_shader_info *vs,
                                const struct lco_shader_info *fs,
                                char *error, size_t error_size);

bool loong_program_get_texture_binding(
   const struct loong_context *ctx, enum mesa_shader_stage stage,
   unsigned slot, const struct pipe_sampler_view **view,
   const struct pipe_sampler_state **sampler);

/* Texture units the stage's current variant reads through a texel-buffer
 * descriptor (bit per logical unit; 0 when the stage has no variant). */
uint32_t loong_program_get_texture_buffer_mask(const struct loong_context *ctx,
                                               enum mesa_shader_stage stage);

/* Lazily compile and upload the memory-payload SS kernel for a vertex shader
 * state with a streamout output list.  Returns LOONG_SHADER_SUCCESS with
 * ready=false when the shader has no streamout. */
enum loong_shader_status
loong_program_prepare_streamout(void *shader_state, bool *ready, char *error,
                                size_t error_size);

/* The prepared SS binary/upload and the record stride (dwords), valid when
 * loong_program_prepare_streamout returned ready=true. */
const struct lco_binary *loong_program_streamout_binary(void *shader_state);
const struct loong_shader_upload *loong_program_streamout_upload(void *shader_state);
uint16_t loong_program_streamout_stride(void *shader_state);
uint16_t loong_program_streamout_stride_for_buffer(void *shader_state,
                                                   unsigned buffer);
/* True when the shader state carries a non-empty transform-feedback output
 * list. */
bool loong_program_streamout_active(void *shader_state);
/* Static geometry-stage XFB record count per input primitive (declared
 * vertices_out times software invocations); zero for a non-GS state. */
unsigned loong_program_geometry_streamout_vertices(void *shader_state);

/* GL transform-feedback records one geometry-shader invocation stores with
 * the emitted vertices assembled into output primitives, derived from the
 * bound NIR.  Zero for a non-GS state or a loop-carried emitter. */
unsigned loong_program_geometry_xfb_records(void *shader_state);
/* Declared output topology of a geometry-stage shader state (the record
 * budget needs the vertices per output primitive); triangles when the state
 * is not a geometry shader. */
enum mesa_prim loong_program_geometry_output_primitive(void *shader_state);

enum loong_shader_status
loong_prepare_bound_shader_pair(struct pipe_context *pctx,
                                const struct loong_shader_key *vs_key,
                                const struct loong_shader_key *gs_key,
                                const struct loong_shader_key *fs_key,
                                char *error, size_t error_size);

#endif
