/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#ifndef LCO_INSTRUCTION_SELECTION_H
#define LCO_INSTRUCTION_SELECTION_H

/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_isel.h"
#include "lco_exec_plan.h"
#include "compiler/nir/nir_xfb_info.h"

#include "lco_builder.h"

#include "compiler/nir/nir_loop_analyze.h"
#include "util/bitscan.h"
#include "util/fast_idiv_by_const.h"
#include "util/u_debug.h"
#include "util/u_math.h"

#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>

/* Root records and descriptors in submission-private tables stay immutable
 * throughout the draw or dispatch. The table pointer may itself be a record. */
static inline struct lco_instr *
lco_load_private_record(struct lco_builder *builder, const struct lco_index defs[4],
                        struct lco_index lo, struct lco_index hi, struct lco_index offset)
{
   struct lco_instr *load = lco_build_load_s_flat_w4(builder, defs[0], defs[1], defs[2],
                                                     defs[3], lo, hi, offset);
   if (load)
      load->is_invariant_load = true;
   return load;
}

static inline struct lco_instr *
lco_load_root_record(struct lco_builder *builder, const struct lco_index defs[4],
                     unsigned root_lo, uint32_t offset)
{
   return lco_load_private_record(builder, defs, lco_fixed(LCO_REG_SGPR, root_lo),
                                  lco_fixed(LCO_REG_SGPR, root_lo + 1), lco_constant(offset));
}

/* Slot capacity of struct lco_isel_value, counted in 32-bit slots: a 64-bit
 * component occupies two.  Four slots covers any 32-bit vector NIR can build
 * (vec4) and two 64-bit lanes, but NOT a 64x4 shared access, which is a
 * perfectly ordinary aligned 32-byte LDS read (zero_initialize_workgroup_memory
 * and the explicit-layout tests both produce one).  Eight slots covers four
 * 64-bit lanes as well.
 *
 * NOTE: this constant is BOTH the per-vector component cap and the capacity of
 * components[].  The two must move together - an earlier attempt that relaxed
 * only the shared-memory gate in lco_select_nir_intrinsics.c kept the array at
 * four entries and wrote components[7], which smashed the stack.  Raising this
 * one constant grows the array with the cap, so the slots a caller may index
 * and the slots that exist stay in step.  Every selector guards with
 * "num_components * (bit_size == 64 ? 2 : 1) > LCO_ISEL_MAX_COMPONENTS", so
 * this only admits the 64-bit vectors that need it. */
#define LCO_ISEL_MAX_COMPONENTS LCO_MAX_VALUE_COMPONENTS
#define LCO_GENERIC_VARYINGS 32
#define LCO_TEXTURE_VARYINGS 8
#define LCO_CLIP_DISTANCES 8
/* One cached eight-dword image descriptor per texture handle, per basic block.
 * Eight entries covered the classic single-digit unit counts, but a fragment
 * shader that samples every one of the 16 texture units an ES3 context
 * advertises (deqp texture.units.all_units.*) reloaded the descriptors of
 * units 8..15 on every use: the extra scalar loads pushed the 102-SGPR file
 * past its limit and the whole draw was dropped with "SGPR register file
 * exhausted", which the CTS reports as a black frame.  32 entries cover the
 * 16 fragment units with room for the split uses a single texture() produces
 * (deqp's texture.units shader needs ~3 descriptor loads per unit when the
 * cache is too small). */
#define LCO_ISEL_IMAGE_CACHE_SIZE 32
/* Emitted vertices the compact SIO1 ring holds before its window starts to
 * rotate, and the rotation clobbers the leading records (the counter-prefix
 * quirk compensates for exactly that).  A layered stage whose gl_Layer is not
 * constant is replayed per layer and only carries one layer's vertices per
 * launch, so its declared count - and the record window with it - is sized to
 * this instead of max_vertices. */
#define LCO_GS_COMPACT_RING_RECORDS 32
/* Separator payload VGPR (= the v_emit3 VJ selector) shared by the
 * dynamic recipe and the block-0 prologue seed; the closed loop
 * producers mask this register in place after every emit and seed it
 * exactly once before the emit loop (d=33 capture offset 448). */
#define LCO_GS_DYN_SEP_VGPR 35u

enum lco_isel_contiguity {
   LCO_ISEL_CONTIGUITY_UNSET,
   LCO_ISEL_CONTIGUITY_LINEAR,
   LCO_ISEL_CONTIGUITY_SCATTERED,
};

struct lco_isel_value {
   uint8_t num_components;
   uint8_t bit_size;
   /* Whether the slots must be allocated contiguously.
    *
    * Three states, because "nobody said" is not "no": a value the selector
    * did not classify is derived from the defining instruction's opcode
    * contract (a load_s_buff_w4 definition group is four consecutive slots by
    * definition), while a producer that knows says so explicitly.  Deleting a
    * producer's statement turns it into UNSET, which is how the flag is
    * retired one shape at a time.
    */
   enum lco_isel_contiguity contiguity;
   /* The program-level row this value was recorded as (M1 step 1), or 0 when it
    * is an intermediate that never became an SSA definition.  Consumers that ask
    * "is this a contiguous tuple, and how wide" read the row: the answer then
    * belongs to the IR instead of dying with the selector. */
   uint32_t value_id;
   /* The value is known to be exactly zero or one.  The selector sets this
    * when it has already extracted a bit (s_bfe), so a consumer that only asks
    * "is it zero?" - a boolean test, or the boolean-to-data conversion - can
    * use the value directly instead of re-deriving a predicate from it. */
   bool zero_one;
   struct lco_index components[LCO_ISEL_MAX_COMPONENTS];
};

struct lco_phi_entry;
struct lco_block_phis;

struct lco_phi_plan {
   struct lco_phi_entry *entries;
   unsigned count;
   unsigned capacity;
   struct lco_block_phis *by_block;
   unsigned block_count;
};

struct lco_block_phis {
   struct lco_block_phi_src *srcs;
   unsigned count;
   unsigned capacity;
};

struct lco_block_phi_src {
   unsigned entry;
   unsigned src_index;
};

struct lco_phi_entry {
   nir_phi_instr *phi;
   nir_block *block;
   struct lco_index temp;
   /* The high 32-bit word of a 64-bit phi; unused otherwise. */
   struct lco_index temp_hi;
   /* Resolve sources using sorted NIR predecessor indices, then reorder the
    * operands by the selected predecessor blocks for CFG-based phi lowering.
    * Selection can split a NIR block when it inserts an emit recipe.
    */
   uint32_t pred_index[LCO_MAX_SRCS];
   struct lco_block *selected_pred[LCO_MAX_SRCS];
   unsigned edge_count;
   /* One block parameter per machine word, populated on incoming edges. */
   struct lco_instr *words[2];
   /* A divergent join whose incoming words are both available at the split. */
   struct lco_index select_srcs[3];
   /* Materialised per lane (a break or early-exit arm): it can never be a
    * uniform definition, so it never becomes an instruction. */
   bool per_lane;
};

struct lco_image_cache_entry {
   struct lco_index handle;
   struct lco_index descriptor[8];
};

/* Descriptor loads are pure reads of a window the driver fills before the
 * shader runs, so the copy loaded for one offset can serve every later
 * access in the same block.  Each load costs a four-register aligned SGPR
 * group, and the DXSDK Instancing vertex shader issues four scalar loads per
 * uniform row: without reuse, fifteen back-to-back uniform accesses held 62
 * of the 63 live scalar registers. */
#define LCO_ISEL_DESCRIPTOR_CACHE_SIZE 16
#define LCO_ISEL_VERTEX_DESCRIPTOR_PREFETCH 4

struct lco_isel_descriptor_cache_entry {
   const struct lco_block *block;
   uint32_t offset;
   struct lco_index descriptor[4];
};

struct lco_isel_vertex_descriptor_entry {
   unsigned slot;
   struct lco_index descriptor[4];
};


struct lco_isel_context {
   struct lco_block **selected_blocks;
   /* Exact lanes of the structured region being selected. */
   struct lco_index region_mask;
   nir_shader *nir;
   nir_function_impl *impl;
   const struct lco_compile_options *options;
   struct lco_program *program;
   struct lco_isel_descriptor_cache_entry
      descriptor_cache[LCO_ISEL_DESCRIPTOR_CACHE_SIZE];
   unsigned descriptor_cache_count;
   /* A small vertex-input prologue keeps several descriptor windows live so
    * independent formatted fetches can issue without reusing SGPRs in flight. */
   struct lco_isel_vertex_descriptor_entry
      vertex_descriptors[LCO_ISEL_VERTEX_DESCRIPTOR_PREFETCH];
   unsigned vertex_descriptor_count;
   /* A dynamic handle can name several records in the same descriptor slot. */
   const struct lco_block *descriptor_pointer_block;
   struct lco_index descriptor_pointer_handle;
   struct lco_index descriptor_set_pointer[2];
   struct lco_index descriptor_slot_offset;
   struct lco_builder builder;
   /* Phi plan: one entry per phi, with a per-predecessor copy emitted at
    * the end of the predecessor block. */
   struct lco_phi_plan phi_plan;
   struct lco_divergent_if_plan divergent_if_plan;
   struct lco_divergent_loop_plan divergent_loop_plan;
   struct lco_isel_value *ssa_values;
   struct lco_instr **mma_323216_defs;
   bool *ssa_mapped;
   /* A direct gather can reuse lane << 2 when the defining block and
    * the NIR source lane match. shuffle_xor computes a derived index. */
   struct lco_index shuffle_byte_addr;
   const nir_def *shuffle_addr_lane;
   const struct lco_block *shuffle_addr_block;
   struct lco_index subgroup_byte_addr;
   const struct lco_block *subgroup_byte_addr_block;
   /* The flat tuple's scalar offset field is the architectural zero source, so
    * every global access needs a zero SGPR pair.  A pair per access is two real
    * moves after SSA elimination, and subgroupbroadcast_bvec3 (8613
    * instructions against the 8191 limit) carries 160 of them.  The value is a
    * constant, so one pair per block serves every access that follows it; the
    * scope is the block, like the descriptor cache, because only a definition
    * in this block is known to dominate the uses here. */
   struct lco_block *global_zero_base_block;
   struct lco_index global_zero_base[2];
   bool global_zero_base_valid;
   bool output_written;
   bool position_written;
   bool shader_writes_edge_flag;
   /* R3-19: the vendor's compute lowering fronts the FIRST workgroup
    * barrier of a kernel with one extra barrier word preceded by a
    * full-domain check (n+1 words for n calls, measured with the
    * closed LLVM backend on llvm.lggpu.barrier()).  This flag records
    * that the fronting pair has been emitted for this shader. */
   bool workgroup_barrier_fronted;
   /* Fixed-function depth channels relative to the VS distance payload. */
   unsigned depth_plane_mask;
   /* VS gl_Layer rides position channel Z with DS-config Output Layer=1
    * ([HW] lg200-vs-layer-capture); the position store skips Z. */
   bool vertex_writes_layer;
   unsigned distance_base;
   struct lco_index position_z;
   struct lco_index position_w;
   bool edge_flag_written;
   bool edge_flag_pending;
   struct lco_index edge_flag_value;
   bool point_size_written;
   bool point_size_pending;
   struct lco_index point_size_value;
   unsigned vertex_position_channels;
   unsigned vertex_varying_channels;
   unsigned vertex_varying_offset;
   unsigned vertex_geometry_channels;
   uint8_t fragment_output_mask;
   bool fragment_coverage_written;
   struct lco_index fragment_exported_mask;
   struct lco_index fragment_shader_mask;
   struct lco_index fragment_alpha_mask;
   /* Fragment depth export: the closed producer materializes the value
    * in VGPR4 and writes one SIO1 channel at slot base 0 before the
    * color channels ([HW] lg200-fragdepth-transport capture). */
   struct lco_index fragment_depth_value;
   bool fragment_depth_written;
   bool has_terminate;
   struct lco_index debug_coords[4];
   struct lco_index xfb_descriptors[4][4];
   uint8_t xfb_descriptor_loaded_mask;

   /* Cache uniform sampler descriptors within their defining block. Entry
    * block loads can also be reused in dominated blocks. */
   struct lco_index sampler_descriptors[16][4];
   struct lco_index sampler_descriptor_handle[16];
   unsigned sampler_descriptor_block[16];
   uint16_t sampler_descriptor_loaded_mask;
   /* Final sampler tuple for repeated accesses to one array view. */
   const struct lco_block *array_sampler_block;
   struct lco_index array_sampler_image[8];
   struct lco_index array_sampler_input[4];
   struct lco_index array_sampler_result[4];
   uint32_t array_sampler_view;
   uint32_t array_sampler_flags;
   bool array_sampler_same_slot;
   bool debug_coords_valid;
   /* Tri-state debug env latches (-1 unset): getenv() walks the whole
    * environment and these were sampled per instruction in the ISel. */
   int8_t debug_coords_wanted;
   int8_t xfb_diag_wanted;
   /* VS-direct xfb: the per-lane vertex id captured from v0 at the VS
    * entry ([HW] xfb_probe round 41: one padded wave launch, per-lane
    * v0 = vertex id, scalar s1 = launch index).  The capture is kept
    * before the first instruction because the attribute fetch and later
    * address math reference v0 and the register must survive untouched.
    * The xfb_s1_diag capture feeds the LOONG_XFB_DIAG dump. */
   struct lco_index xfb_vertex_id;
   bool xfb_vertex_id_valid;
   struct lco_index xfb_s1_diag;
   /* Geometry stage: current per-vertex output values, recorded by
    * store_output and flushed by emit_vertex. */
   struct lco_index gs_outputs[VARYING_SLOT_MAX][4];
   /* A GS may store different values for fixed clipping and FS interpolation. */
   struct lco_index gs_clip_distances[8];
   uint8_t gs_clip_distance_mask;
   bool gs_output_valid[VARYING_SLOT_MAX][4];
   struct lco_index gs_emit_index;
   struct lco_index gs_primitive_count;
   struct lco_index gs_separator;
   /* GS stats counter descriptor loaded once in the entry block; the
    * shader's exit publishes its executed vertex count with one buffer
    * atomic add against it (see gs_stats_descriptor_offset). */
   struct lco_index gs_stats_desc[4];
   bool gs_stats_desc_valid;
   struct lco_index gs_vertex_id;
   struct lco_index gs_invocation_id;
   struct lco_index gs_primitive_id;
   bool gs_invocation_id_valid;
   bool gs_primitive_id_valid;
   unsigned gs_emit_count;
   unsigned gs_emit_sites;
   bool gs_xfb_assemble;
   unsigned gs_xfb_record_span;
   struct lco_index gs_xfb_run_length;
   struct lco_index gs_xfb_record;
   struct lco_index gs_xfb_history[VARYING_SLOT_MAX][4][2];
   unsigned gs_read_count;
   /* Input quad index for each load in NIR program order. */
   uint16_t *gs_window_plan;
   unsigned gs_window_plan_count;
   unsigned gs_window_plan_load;
   /* Constant entry-block inputs can stream in channel order, interleaving
    * their consumers with reads. Other constant inputs use prologue reads
    * and copied values indexed by the original load order. Dynamic vertex
    * indices retain per-site selection.
    */
   /* Unfiltered linked layout: unread inputs still occupy producer slots. */
   struct lco_varying_layout geometry_varyings;
   struct lco_index *gs_input_temps;
   uint32_t *gs_input_load_channel;
   uint8_t *gs_input_load_issues;
   uint16_t *gs_input_load_vertex_id;
   uint16_t *gs_input_load_location;
   unsigned *gs_input_order;
   unsigned gs_input_read_count;
   bool gs_input_ascend;
   bool gs_input_streaming;
   bool gs_input_prologue_done;
   unsigned gs_input_channels;
   unsigned gs_sio1_size;
   unsigned gs_varying_descriptor_base;
   /* Closed dynamic-window layout (tmp/gs-closed-tri-dense-20260909):
    * the position plane starts at the aligned cut-chunk size, not at the
    * fixed 32-channel control chunk of the <=8-vertex reviewed route. */
   unsigned gs_position_descriptor_base;
   /* The record's position quads (position + one per payload group): the stride
    * every position-adjacent write walks, from the one record decision. */
   unsigned gs_position_quads;
   unsigned gs_distance_groups;
   unsigned gs_varying_row;
   struct lco_index draw_params[4];
   struct lco_block *draw_params_block;
   struct lco_index view_params[4];
   struct lco_block *view_params_block;
   /* Compute implicit-argument block (dispatch geometry): the eight u32 words
    * read from lco_compile_options::cs_implicit_arg_offset by the
    * num-workgroups / workgroup-size selectors.  Loaded once per program. */
   /* The staged compute implicit-argument block, one entry per 4-byte word.
    * Sixteen words cover everything the selectors read, including the i64
    * global_offset_x/y/z at +32/+40/+48: the block is loaded as 16-byte scalar
    * vectors, so the last vector is words 12..15 and the third i64's low word
    * (+48) is the last word that exists.  Reading only the first 32 bytes (as
    * an earlier revision did) left the dispatch base group unreachable. */
#define LCO_CS_IMPLICIT_WORD_COUNT 16
   struct lco_index cs_implicit_words[LCO_CS_IMPLICIT_WORD_COUNT];
   bool cs_implicit_loaded;
   /* Fragment gl_Layer: the frontend-staged replay layer (already masked to
    * LCO_ABI_LAYER_FILTER_LAYER_MASK). */
   struct lco_index layer_param;
   bool layer_params_loaded;
   struct lco_image_cache_entry image_cache[LCO_ISEL_IMAGE_CACHE_SIZE];
   unsigned image_cache_count;
};

/* NIR numbering indexes this selection map only. Auxiliary machine blocks
 * may move the selected block to a different position in the LCO layout. */
static inline struct lco_block *
lco_selected_block(const struct lco_isel_context *ctx, const nir_block *block)
{
   assert(block->index <= ctx->impl->num_blocks);
   struct lco_block *selected = ctx->selected_blocks[block->index];
   assert(selected && ctx->program->blocks[selected->index] == selected);
   return selected;
}

enum lco_immediate_side {
   LCO_IMMEDIATE_NONE,
   LCO_IMMEDIATE_LEFT,
   LCO_IMMEDIATE_RIGHT,
};

/* Geometry setup for the selected program: descriptor bases, sizes and
 * the emit/state flags. */
struct lco_gs_setup_out {
   unsigned gs_emit_sites;
   /* The record's position quads (position + one per payload group), which is
    * the stride every position-adjacent write walks: the emitter's per-vertex
    * point size needs it, and it comes from the one record decision. */
   unsigned gs_position_quads;
   unsigned gs_distance_groups;
   unsigned gs_varying_row;
   unsigned gs_position_descriptor_base;
   unsigned gs_sio1_size;
   unsigned gs_varying_descriptor_base;
   bool gs_xfb_assembled;
};

enum lco_status
lco_select_program_gs_setup(nir_shader *nir, unsigned gs_quirk_prefix,
                            const struct lco_compile_options *options,
                            struct lco_program *program,
                            struct lco_gs_setup_out *out,
                            char *error, size_t error_size);

enum lco_status
lco_gs_xfb_init(struct lco_isel_context *ctx, char *error, size_t error_size);

enum lco_status
lco_select_program_gs_prologue(struct lco_isel_context *ctx,
                               char *error, size_t error_size);

struct lco_gs_emit_count {
   bool reads_primitive_id;
   unsigned sites;
   bool dynamic;
   bool conditional;
   /* Complete output primitives the *static* emitter produces, summed over
    * EndPrimitive-delimited runs.  A run of n strip vertices yields n-2
    * triangles (n-1 lines) because EndPrimitive closes the strip; treating
    * every emitted vertex as one strip over-counts a shader that emits
    * several primitives per invocation (piglit intervening-read prims_generated
    * emits two 3-vertex strips and expects 2, not 4).  Only the emit
    * topology plus the EndPrimitive positions are known here, so this is the
    * only layer that can count it exactly. */
   unsigned primitives;
   /* Vertices emitted since the last EndPrimitive in the run currently
    * being counted (an internal accumulator). */
   unsigned run_vertices;
   /* Output topology the runs are counted in. */
   enum mesa_prim output_primitive;
   bool assemble;
   unsigned records;
};


/* Allocate one dense physical attribute window per varying.  Closed LG200
 * two/three-varying captures program fragment-map entries 0/1/2 and load
 * coefficient slots at base*4+component, even when multiple attributes use
 * the same interpolation mode.  The vertex and fragment stages walk the same
 * semantic priority, so their dense bases and absolute SIO channels agree.
 * modes[] independently records which barycentric stream each window uses. */
void
lco_allocate_varying_layout(struct lco_varying_layout *layout,
                            const struct lco_varying_masks *masks,
                            bool flat_color, uint64_t producer_slots,
                            bool distance_last);


/* Boolean values carry the predicate class they came from: a lane mask is
 * 0xffff/0, an SGPR boolean is 0xffffffff/0, and an SCC value is a raw
 * condition.  Normalize to the 0xffff/0 lane-mask model for VOP data paths. */
enum lco_status
lco_bool_to_lane_mask(struct lco_isel_context *ctx, struct lco_index value,
                      struct lco_index *result, char *error,
                      size_t error_size);


/* Produce a stable VGPR boolean for the complete byte range.  LG200 compare
 * results are transient lane masks, so each condition is materialized before
 * the next vector instruction can overwrite it. */
enum lco_status
lco_build_robust_buffer_access_valid(
   struct lco_isel_context *ctx, struct lco_index address,
   uint32_t imm_offset, unsigned access_size,
   const struct lco_index descriptor[4], struct lco_index *valid_out,
   char *error, size_t error_size);


enum lco_status
lco_build_buffer_byte_load(struct lco_isel_context *ctx, struct lco_index address,
                           struct lco_index descriptor, struct lco_index result,
                           char *error, size_t error_size);

enum lco_status
lco_build_robust_buffer_load(struct lco_isel_context *ctx,
                             struct lco_index address, uint32_t imm_offset,
                             unsigned access_size,
                             const struct lco_index descriptor[4],
                             struct lco_index *result, char *error,
                             size_t error_size);



enum lco_status
lco_build_robust_fetch_mask(struct lco_isel_context *ctx,
                            const struct lco_index *coord,
                            const struct lco_index *limits,
                            unsigned dims, const struct lco_index *lod,
                            const struct lco_index *last_level,
                            struct lco_index *result,
                            char *error, size_t error_size);


unsigned
lco_clip_distance_position_base(unsigned count, bool writes_edge_flag);


/* Status for a failed builder call in `ctx`: out of memory only when the
 * builder really ran out, unencodable when the format has no field for the
 * operand, invalid IR otherwise (WP-08 / WP-08b). */
enum lco_status lco_builder_failure(const struct lco_isel_context *ctx);


/* The same mapping for a builder that is not ctx->builder (a local one built on
 * a temporary block).  NULL maps to invalid IR. */
enum lco_status lco_builder_status(const struct lco_builder *builder);


enum lco_status
lco_emit_phi_copies(struct lco_isel_context *ctx, nir_block *block,
                    struct lco_phi_plan *plan, char *error, size_t error_size);


enum lco_status
lco_emit_shader_export(struct lco_isel_context *ctx, char *error,
                       size_t error_size);


enum lco_status
lco_emit_vertex_output(struct lco_isel_context *ctx,
                       struct lco_isel_value value, unsigned channel_count,
                       uint16_t offset, unsigned first_channel,
                       unsigned scale_steps, char *error, size_t error_size);

/* Halvings to apply to the exported vertex position: the LG200 accepts only
 * a bounded range of clip-space magnitudes, so a perspective WVP whose w is
 * ~1e3 must be scaled before the export.  See lco_emit_vertex_output. */
unsigned
lco_position_scale_steps(void);


enum lco_status
lco_emit_vertex_scalar_output(struct lco_isel_context *ctx,
                              struct lco_index value,
                              unsigned channel_count, uint16_t offset,
                              unsigned first_channel, char *error,
                              size_t error_size);


/* VS-direct xfb (doc 74 C.3, LOONGGPU_DELTA): for every nir->xfb_info
 * output matching this store_output, emit store_v_buff_b32 of the
 * component into the transform-feedback buffer itself (the per-buffer
 * descriptors at the VS const-table xfb slots) at vertex_id * stride +
 * record offset.  The SS-stage copy loop is not used: scalar flat loads
 * inside a loop hang the ring ([HW] xfb_probe round 38), and the vertex
 * stage's own stores are proven, so the open driver writes the records
 * directly. */
enum lco_status
lco_emit_xfb_stores(struct lco_isel_context *ctx, unsigned location,
                    unsigned component, unsigned write_mask,
                    const struct lco_isel_value *value, char *error,
                    size_t error_size);


void
lco_filter_varying_layout(struct lco_varying_layout *layout,
                          const struct lco_varying_masks *stage_masks);


void
lco_fs_varying_mask(nir_function_impl *impl, struct lco_varying_masks *masks);


bool
lco_get_alu_src(struct lco_isel_context *ctx, const nir_alu_src *alu_src,
                unsigned num_components, struct lco_isel_value *value);


/* The GS primitive-id lane is VGPR1 only at entry.  The strip emit recipe
 * reuses VGPR1 as position payload, so capture it once and add the packed
 * restart-segment base.  Both gl_PrimitiveIDIn loads and the GS-direct xfb
 * record address consume this value; add_segment_base requests the driver
 * programmed restart-segment base (gl_PrimitiveIDIn numbers primitives
 * since the start of the draw, the per-segment hardware counter does not). */
enum lco_status
lco_get_gs_primitive_id(struct lco_isel_context *ctx,
                        struct lco_index *result, bool add_segment_base,
                        char *error, size_t error_size);


bool
lco_get_ssa(struct lco_isel_context *ctx, nir_def *def,
            struct lco_isel_value *value);


void
lco_gs_cf_count_emits(struct exec_list *cf_list, bool in_loop, bool in_if,
                      struct lco_gs_emit_count *count);

/* Complete output primitives of one EndPrimitive-delimited run of \`n\`
 * emitted vertices of \`prim\`.  Exposed so the caller can bank the run left
 * open at the end of the shader. */
unsigned
lco_gs_run_primitives(enum mesa_prim prim, unsigned n);

/* Close the run currently open in `count`: bank its complete primitives and
 * (when assembling) append an assembled transform-feedback record
 * assignment for its sites. */
void
lco_gs_close_run(struct lco_gs_emit_count *count);

/* Transform-feedback records one geometry-shader invocation stores, with the
 * emitted vertices assembled into output primitives.  Callers that need the
 * span before the shader variant is prepared (the Gallium draw path computes
 * its record budget before it prepares the shader pair) can derive it from
 * the NIR; the result matches the compiled gs_xfb_record_span. */
unsigned
lco_gs_xfb_record_span_from_nir(nir_shader *nir);






/* gl_PointSize rides the position record's miscellaneous vector; see the
 * carrier note in lco_select_gs.c. */


bool
lco_gs_layer_base_imm(void);


bool
lco_gs_layer_disabled(void);





/* Position-vector layer transport, recovered from the positive closed
 * AMD_vertex_shader_layer capture (lg200-vs-layer-capture-20260816): the
 * layer value rides component Z of the position export, Output Layer=1,
 * and PIPE_ENABLES2.layer_en=0 / layer=0. */










void
lco_gs_varying_mask(nir_shader *shader, nir_variable_mode mode,
                    struct lco_varying_masks *masks);


bool
lco_is_clip_distance(gl_varying_slot location);


bool
lco_is_cull_distance(gl_varying_slot location);


bool
lco_is_plain_constant(struct lco_index value);


bool
lco_is_sgpr_value(struct lco_index value);


bool
lco_is_uniform_value(struct lco_index value);


bool
lco_is_vgpr_value(struct lco_index value);


bool
lco_is_vop_source(struct lco_index value);


bool
lco_is_zero_offset(nir_src src);


/* A short name for whatever produced \p def, for diagnostics: a refusal that
 * names only the opcode and widths cannot say which pass reintroduced the shape. */
const char *
lco_nir_producer_name(nir_function_impl *impl, const nir_def *def);


enum lco_status
lco_isel_error(char *error, size_t error_size, enum lco_status status,
               const char *message);


enum lco_status
lco_isel_errorf(char *error, size_t error_size, enum lco_status status,
                const char *format, ...);


enum lco_status
lco_load_buffer_descriptor(struct lco_isel_context *ctx,
                           uint32_t descriptor_offset,
                           struct lco_index descriptor[4], char *error,
                           size_t error_size);


enum lco_status
lco_load_texture_buffer_descriptor(struct lco_isel_context *ctx,
                                   uint32_t descriptor_offset,
                                   struct lco_index descriptor[4], char *error,
                                   size_t error_size);


enum lco_status
lco_load_texture_buffer_descriptor_dynamic(struct lco_isel_context *ctx,
                                           struct lco_index descriptor_index,
                                           struct lco_index descriptor[4],
                                           char *error, size_t error_size);


enum lco_status
lco_prepare_vop_immediate_source(struct lco_isel_context *ctx, struct lco_index value,
                                 struct lco_index *result, char *error, size_t error_size);

enum lco_status
lco_materialize_vgpr(struct lco_isel_context *ctx, struct lco_index value,
                     struct lco_index *result, char *error, size_t error_size);


enum lco_status
lco_materialize_wide_vgpr_pair(struct lco_isel_context *ctx,
                               const struct lco_isel_value *value,
                               unsigned first, struct lco_index pair[2],
                               char *error, size_t error_size);


bool
lco_phi_plan_build(struct lco_phi_plan *plan, nir_function_impl *impl,
                   char *error, size_t error_size);


void
lco_phi_plan_finish(struct lco_phi_plan *plan);

enum lco_status
lco_phi_plan_bind_edges(struct lco_isel_context *ctx, char *error, size_t error_size);


enum lco_status
lco_phi_preallocate_temps(struct lco_isel_context *ctx,
                          struct lco_phi_plan *plan, char *error,
                          size_t error_size);


enum lco_status
lco_bool_operand_to_vgpr(struct lco_isel_context *ctx, struct lco_index value,
                         struct lco_index *result, char *error,
                         size_t error_size);

enum lco_status
lco_prepare_sop_source(struct lco_isel_context *ctx, struct lco_index value,
                       struct lco_index *result, char *error,
                       size_t error_size);


enum lco_status
lco_build_depth_distance(struct lco_isel_context *ctx, struct lco_index w,
                         struct lco_index z, bool far, struct lco_index *scaled,
                         char *error, size_t error_size);

enum lco_status
lco_prepare_vop_source(struct lco_isel_context *ctx, struct lco_index value,
                       struct lco_index *result, char *error,
                       size_t error_size);


enum lco_status
lco_resolve_vulkan_descriptor_address(struct lco_isel_context *ctx,
                                      struct lco_index handle,
                                      uint32_t extra_offset,
                                      struct lco_index base[2],
                                      struct lco_index *imm_offset,
                                      char *error, size_t error_size);


enum lco_status
lco_restore_wqm(struct lco_isel_context *ctx, char *error, size_t error_size);


enum lco_status
lco_select_64_pack_unpack(struct lco_isel_context *ctx, nir_alu_instr *alu,
                          char *error, size_t error_size);


enum lco_status
lco_select_barycentric_pixel(struct lco_isel_context *ctx,
                             nir_intrinsic_instr *intrinsic, char *error,
                             size_t error_size);


enum lco_status
lco_select_bcsel(struct lco_isel_context *ctx, nir_alu_instr *alu,
                 char *error, size_t error_size);


enum lco_status
lco_try_select_clamp(struct lco_isel_context *ctx, nir_alu_instr *alu,
                     bool *matched, char *error, size_t error_size);
enum lco_status
lco_select_binary_alu(struct lco_isel_context *ctx, nir_alu_instr *alu,
                      char *error, size_t error_size);


enum lco_status
lco_select_bool_to_1(struct lco_isel_context *ctx, nir_alu_instr *alu,
                     char *error, size_t error_size);


enum lco_status
lco_select_bool_to_32(struct lco_isel_context *ctx, nir_alu_instr *alu,
                      char *error, size_t error_size);


enum lco_status
lco_select_bool_to_16(struct lco_isel_context *ctx, nir_alu_instr *alu,
                      char *error, size_t error_size);


enum lco_status
lco_select_bool_to_f64(struct lco_isel_context *ctx, nir_alu_instr *alu,
                       char *error, size_t error_size);


nir_op
lco_inverse_comparison(nir_op op);

enum lco_status
lco_select_continue_condition(struct lco_isel_context *ctx, nir_if *nif,
                              bool invert, struct lco_index *result);

enum lco_status
lco_select_compare(struct lco_isel_context *ctx, nir_alu_instr *alu,
                   char *error, size_t error_size);


bool
lco_derivative_swizzles(nir_intrinsic_op op, unsigned *lower_lanes, unsigned *upper_lanes);

enum lco_status
lco_select_derivative(struct lco_isel_context *ctx,
                      nir_intrinsic_instr *intrinsic, char *error,
                      size_t error_size);


enum lco_status
lco_select_get_buffer_size(struct lco_isel_context *ctx,
                           nir_intrinsic_instr *intrinsic, bool storage,
                           char *error, size_t error_size);


enum lco_status
lco_select_gs_emit_header(struct lco_isel_context *ctx,
                           char *error, size_t error_size);

enum lco_status
lco_select_gs_emit_vertex(struct lco_isel_context *ctx, char *error,
                          size_t error_size);


enum lco_status
lco_select_gs_end_primitive(struct lco_isel_context *ctx, char *error,
                            size_t error_size);


enum lco_status
lco_select_gs_load_input(struct lco_isel_context *ctx,
                         nir_intrinsic_instr *intrinsic, char *error,
                         size_t error_size);


/* Return the physical channel, or UINT32_MAX for an input without a read. */
unsigned
lco_select_gs_input_channel(struct lco_isel_context *ctx,
                            const nir_intrinsic_instr *load);

void
lco_select_gs_schedule_inputs(struct lco_isel_context *ctx);

/* Plan ascending reads before selecting block 0. Eligible entry-block loads
 * stream at their sites; other constant loads use prologue copies so that
 * divergent control flow cannot mask the reads. Dynamic inputs use per-site
 * selection.
 */
enum lco_status
lco_select_gs_prepare_input_reads(struct lco_isel_context *ctx, char *error,
                                  size_t error_size);

enum lco_status
lco_select_integer_conversion(struct lco_isel_context *ctx,
                              nir_alu_instr *alu, char *error,
                              size_t error_size);


enum lco_status
lco_select_interpolated_input(struct lco_isel_context *ctx,
                              nir_intrinsic_instr *intrinsic, char *error,
                              size_t error_size);


enum lco_status
lco_select_jump(struct lco_isel_context *ctx, nir_block *block,
                nir_jump_instr *jump, bool *terminated, char *error,
                size_t error_size);


enum lco_status
lco_select_load_base_instance(struct lco_isel_context *ctx,
                              nir_intrinsic_instr *intrinsic, char *error,
                              size_t error_size);


enum lco_status
lco_select_load_base_vertex(struct lco_isel_context *ctx,
                            nir_intrinsic_instr *intrinsic, char *error,
                            size_t error_size);


enum lco_status
lco_select_load_color0(struct lco_isel_context *ctx,
                       nir_intrinsic_instr *intrinsic, char *error,
                       size_t error_size);


enum lco_status
lco_select_load_draw_id(struct lco_isel_context *ctx,
                        nir_intrinsic_instr *intrinsic, char *error,
                        size_t error_size);


enum lco_status
lco_select_load_frag_coord(struct lco_isel_context *ctx,
                           nir_intrinsic_instr *intrinsic, char *error,
                           size_t error_size);




enum lco_status
lco_select_load_global(struct lco_isel_context *ctx,
                       nir_intrinsic_instr *intrinsic, char *error,
                       size_t error_size);


enum lco_status
lco_select_shared_memory(struct lco_isel_context *ctx, nir_intrinsic_instr *intrinsic,
                         char *error, size_t error_size);

enum lco_status
lco_select_load_input(struct lco_isel_context *ctx,
                      nir_intrinsic_instr *intrinsic, char *error,
                      size_t error_size);
enum lco_status
lco_preload_vertex_input_descriptors(struct lco_isel_context *ctx,
                                     nir_function_impl *impl, char *error,
                                     size_t error_size);


enum lco_status
lco_select_fragment_front_face(struct lco_isel_context *ctx,
                               nir_intrinsic_instr *intrinsic, char *error,
                               size_t error_size);


enum lco_status
lco_select_pack_unorm_4x8(struct lco_isel_context *ctx, nir_alu_instr *alu,
                          char *error, size_t error_size);

enum lco_status
lco_select_pack_uvec_to_uint(struct lco_isel_context *ctx, nir_alu_instr *alu,
                             char *error, size_t error_size);


enum lco_status
lco_select_load_instance_id(struct lco_isel_context *ctx,
                            nir_intrinsic_instr *intrinsic, char *error,
                            size_t error_size);


enum lco_status
lco_select_load_push_constant(struct lco_isel_context *ctx,
                              nir_intrinsic_instr *intrinsic, char *error,
                              size_t error_size);


enum lco_status
lco_remap_vulkan_sample(struct lco_isel_context *ctx, struct lco_index index,
                        bool from_slot, struct lco_index *result,
                        char *error, size_t error_size);

enum lco_status
lco_select_load_sample_id(struct lco_isel_context *ctx,
                          nir_intrinsic_instr *intrinsic, char *error,
                          size_t error_size);


unsigned
lco_coverage_mask_vgpr(const struct lco_program *program);

enum lco_status
lco_select_load_sample_mask(struct lco_isel_context *ctx,
                            nir_intrinsic_instr *intrinsic, char *error,
                            size_t error_size);


enum lco_status
lco_select_load_ssbo(struct lco_isel_context *ctx,
                     nir_intrinsic_instr *intrinsic, char *error,
                     size_t error_size);


enum lco_status
lco_select_graphics_load_constant(struct lco_isel_context *ctx,
                                  nir_intrinsic_instr *intrinsic,
                                  char *error, size_t error_size);

enum lco_status
lco_select_load_ubo(struct lco_isel_context *ctx,
                    nir_intrinsic_instr *intrinsic, char *error,
                    size_t error_size);


enum lco_status
lco_select_load_ubo_vec4(struct lco_isel_context *ctx,
                         nir_intrinsic_instr *intrinsic, char *error,
                         size_t error_size);


enum lco_status
lco_select_load_vertex_id(struct lco_isel_context *ctx,
                          nir_intrinsic_instr *intrinsic, char *error,
                          size_t error_size);


enum lco_status
lco_select_load_view_index(struct lco_isel_context *ctx,
                           nir_intrinsic_instr *intrinsic, char *error,
                           size_t error_size);


/* Compute dispatch ids, from the measured hardware ABI (lco_abi.h). */
enum lco_status
lco_select_load_workgroup_id(struct lco_isel_context *ctx,
                             nir_intrinsic_instr *intrinsic, char *error,
                             size_t error_size);


enum lco_status
lco_select_load_local_invocation_id(struct lco_isel_context *ctx,
                                    nir_intrinsic_instr *intrinsic,
                                    char *error, size_t error_size);


/*
 * Subgroup (wave) system values.  The wave size is LCO_ABI_WAVE_SIZE (32),
 * measured two independent ways - see that constant's comment.  Compute and
 * fragment stages are implemented; other stages report unsupported rather
 * than inventing a value.
 *
 * A lane-mask register is 32 bits, so one register covers exactly one wave,
 * which is why these masks are single 32-bit values on this part.
 */
enum lco_status
lco_select_load_subgroup_size(struct lco_isel_context *ctx,
                              nir_intrinsic_instr *intrinsic, char *error,
                              size_t error_size);

enum lco_status
lco_select_load_subgroup_mask(struct lco_isel_context *ctx,
                              nir_intrinsic_instr *intrinsic, char *error,
                              size_t error_size);


enum lco_status
lco_select_load_num_workgroups(struct lco_isel_context *ctx,
                               nir_intrinsic_instr *intrinsic, char *error,
                               size_t error_size);


enum lco_status
lco_select_load_workgroup_size(struct lco_isel_context *ctx,
                               nir_intrinsic_instr *intrinsic, char *error,
                               size_t error_size);


/* Fragment gl_Layer: reads the frontend-staged per-layer replay value. */
enum lco_status
lco_select_load_layer_id(struct lco_isel_context *ctx,
                         nir_intrinsic_instr *intrinsic, char *error,
                         size_t error_size);


enum lco_status
lco_select_pack_2x16(struct lco_isel_context *ctx, nir_alu_instr *alu,
                     char *error, size_t error_size);


enum lco_status
lco_select_phi(struct lco_isel_context *ctx, nir_phi_instr *phi,
               struct lco_phi_entry *entry, char *error, size_t error_size);


enum lco_status
lco_select_atomic_exact(struct lco_isel_context *ctx,
                             nir_intrinsic_instr *intrinsic, char *error,
                             size_t error_size);


enum lco_status
lco_select_store_global(struct lco_isel_context *ctx,
                        nir_intrinsic_instr *intrinsic, char *error,
                        size_t error_size);


enum lco_status
lco_select_store_ssbo_exact(struct lco_isel_context *ctx,
                            nir_intrinsic_instr *intrinsic, char *error,
                            size_t error_size);


enum lco_status
lco_select_ternary_alu(struct lco_isel_context *ctx, nir_alu_instr *alu,
                       char *error, size_t error_size);

enum lco_status
lco_select_texture(struct lco_isel_context *ctx, nir_tex_instr *tex,
                   char *error, size_t error_size);


enum lco_status
lco_select_unary_alu(struct lco_isel_context *ctx, nir_alu_instr *alu,
                     char *error, size_t error_size);


enum lco_status
lco_select_unpack_unorm_4x8(struct lco_isel_context *ctx,
                             nir_alu_instr *alu, char *error,
                             size_t error_size);

enum lco_status
lco_select_unpack_half_2x16(struct lco_isel_context *ctx,
                            nir_alu_instr *alu, char *error,
                            size_t error_size);


bool
lco_set_ssa(struct lco_isel_context *ctx, nir_def *def,
            struct lco_isel_value value);
/* Whether a value's slots must be contiguous, answered from the program's value
 * table when the selector recorded it (M1 step 1). */
bool
lco_isel_value_is_linear(const struct lco_isel_context *ctx,
                         const struct lco_isel_value *value);


bool
lco_shader_needs_wqm(nir_shader *nir, nir_function_impl *impl,
                     bool include_helper_queries);


bool
lco_shader_uses_demote(nir_function_impl *impl);

bool
lco_shader_uses_terminate(nir_function_impl *impl);


unsigned
lco_varying_channel(const struct lco_varying_layout *layout,
                    gl_varying_slot location);


bool
lco_varying_is_mapped(gl_varying_slot location);


enum lco_status
lco_select_fragment_primitive_id(struct lco_isel_context *ctx,
                                 struct lco_index *result, char *error,
                                 size_t error_size);


unsigned
lco_vertex_position_channels(unsigned clip_distance_count,
                             bool writes_edge_flag);

/* The SIO0 vertex->geometry ring window in channels.  Both sides of the
 * boundary call this with the producer's numbers: the vertex stage to size what
 * it exports, the geometry stage to size what it may read.  See the definition
 * for why one formula is not a style choice. */
unsigned
lco_geometry_ring_channels(unsigned position_channels, unsigned varying_count);

unsigned
lco_geometry_varying_channel(const struct lco_varying_layout *layout,
                             unsigned position_channels,
                             gl_varying_slot location);


unsigned
lco_vertex_varying_channels(const struct lco_varying_layout *layout);


void
lco_vs_varying_mask(nir_function_impl *impl, struct lco_varying_masks *masks);


bool
lco_vs_writes_edge_flag(nir_function_impl *impl);

bool
lco_writes_point_size(nir_function_impl *impl);

enum lco_status
lco_raster_point_size(struct lco_isel_context *ctx, struct lco_index source,
                      struct lco_index *result, char *error, size_t error_size);

bool
lco_vs_writes_position_misc(nir_function_impl *impl);


enum lco_status
lco_xfb_payload_descriptor(struct lco_isel_context *ctx, unsigned buffer,
                           struct lco_index descriptor[4], char *error,
                           size_t error_size);

#endif /* LCO_INSTRUCTION_SELECTION_H */
