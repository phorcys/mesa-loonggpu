/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_IR_H
#define LCO_IR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* Internal invariant check.  Compiled out when the build keeps the standard
 * assertions off, so it can sit on paths that are too hot for a validator
 * call; a violation means the compiler produced IR that its own passes
 * cannot handle, which is worth stopping on rather than miscompiling. */
void lco_assert_failed(const char *expression, const char *file, unsigned line,
                       const char *function);

#ifdef NDEBUG
#define LCO_ASSERT(expression) ((void)0)
#else
#define LCO_ASSERT(expression)                                                 \
   do {                                                                        \
      if (!(expression))                                                       \
         lco_assert_failed(#expression, __FILE__, __LINE__, __func__);          \
   } while (0)
#endif

#include "lco_abi.h"
#include "lco_error.h"
#include "lco_opcodes.h"

enum lco_reg_class {
   LCO_REG_SGPR,
   LCO_REG_VGPR,
   LCO_REG_LANE_MASK,
   LCO_REG_SCC,
   LCO_REG_CLASS_COUNT,
};

/* The four hardware predicate / exec-mask registers (p0-p3).  They live in the
 * ordinary scalar file but take a distinguished selector encoding; every site
 * that asks "is this a predicate" must use the same range.  LCO_PREDICATE_END
 * is exclusive. */
/* LG200 scalar operand selectors, u-l-i-g ISA, Operands and registers. */
#define LCO_SCC_REGISTER 0x80u
#define LCO_PREDICATE_BASE 0x7cu
#define LCO_PREDICATE_COUNT 4u
#define LCO_PREDICATE_END (LCO_PREDICATE_BASE + LCO_PREDICATE_COUNT)

/* The ABI supplies the launch mask in p0. PJ2 names the gate thereafter. */
#define LCO_EXEC_MASK_REGISTER LCO_PREDICATE_BASE

enum lco_index_kind {
   LCO_INDEX_UNDEF,
   LCO_INDEX_TEMP,
   LCO_INDEX_FIXED,
   LCO_INDEX_CONSTANT,
};

enum lco_source_modifier {
   LCO_SRC_MOD_ABS = 1 << 0,
   LCO_SRC_MOD_NEG = 1 << 1,
};

/* Whether a value is known to hold one word for the whole wave.  UNKNOWN is the
 * safe default (not yet proven either way); NO means a per-lane producer, which
 * makes a VGPR->SGPR narrowing a miscompile. */
enum lco_uniform_state {
   LCO_UNIFORM_UNKNOWN = 0,
   LCO_UNIFORM_YES,
   LCO_UNIFORM_NO,
};

struct lco_index {
   enum lco_index_kind kind : 8;
   enum lco_reg_class reg_class : 8;
   uint8_t modifiers;
   uint8_t uniformity;
   uint32_t value;
   /* Stable row in program->values, including after placement. A zero
    * denotes an operand without a recorded logical value. */
   uint32_t value_id;
};

enum lco_vop_base_selector_kind {
   LCO_VOP_BASE_SGPR,
   LCO_VOP_BASE_ZERO,
   LCO_VOP_BASE_ZERO_HI,
   LCO_VOP_BASE_LANE_MASK,
   LCO_VOP_BASE_SCC,
   LCO_VOP_BASE_INTEGER,
   LCO_VOP_BASE_FLOAT,
   /* Encodable source slots with a value but no stable ABI role. */
   LCO_VOP_BASE_SPECIAL,
   LCO_VOP_BASE_ZERO_ALIAS,
};

struct lco_vop_base_selector_info {
   enum lco_vop_base_selector_kind kind;
   uint32_t value;
};

enum lco_result_scale {
   LCO_SCALE_ONE, LCO_SCALE_MUL2, LCO_SCALE_MUL4, LCO_SCALE_DIV2,
};

enum lco_merge_form {
   LCO_MERGE_NONE,
   LCO_MERGE_EDGE,
   LCO_MERGE_UPDATE,
   LCO_MERGE_ARM,
   LCO_MERGE_SELECT,
};

struct lco_instr {
   enum lco_opcode opcode;
   uint8_t num_defs;
   uint8_t num_srcs;
   bool unnormalized_coords;
   /* Component mask for native image gathers.  New instructions initialize
    * this to the ordinary all-components mask; gather validation narrows it
    * to a non-zero four-bit selection. */
   uint8_t dmask;
   /* `check` domain bits (k|vm|vs|sm), or 0 for the packer's default.
    * The wait placement pass sets this. */
   uint8_t check_domain;
   /* A shader memory barrier orders independent accesses across invocations. */
   bool is_memory_fence : 1;
   uint8_t result_scale; /* enum lco_result_scale, applied before the clamp */
   bool clamp_result : 1;
   /* This instruction is the entry lane-mask capture built by
    * lco_emit_entry_mask.  The mark survives register allocation and scheduling
    * because instruction objects keep their identity, which is what lets the
    * after-RA validator find the capture at all: the temporary index recorded
    * in lco_program is gone by then, and identifying the capture by position or
    * by "the first mask read" both misfire. */
   bool is_entry_capture;
   /* A store or reload the IR spill created, so the pass contract can say what
    * it did without guessing from the address arithmetic.  A spill store and
    * the reload that reads it are an ordinary memory hazard and need a wait
    * between them, and that is what the contract checks. */
   bool is_spill_access : 1;
   /* The slot verifier checked the reaching LDS store and its p0 version. */
   bool same_domain_lds_reload : 1;
   /* Selection proved this scalar fetch reads a driver-private immutable record. */
   bool is_invariant_load;
   /* Attribution survives physical lowering, including tuple and cycle moves. */
   bool is_phi_transfer : 1;
   /* Edge of a two-way exact divergent join. Both gates partition the parent. */
   enum lco_merge_form merge_form : 3;
   bool is_gate_fill : 1;
   /* The operands of this phi live on predecessor edges (exit_gate). */
   bool is_gate_phi : 1;
   bool is_coverage_phi : 1;
   /* The lane bitmap read by this operation. A virtual operand is replaced
    * by its assigned predicate at allocation. An omitted operand uses the
    * ABI/default p0 for lane operations; scalar operations have no gate. */
   struct lco_index gate;
   /* Original temporary plus one, shared by its spill stores and reloads. */
   uint32_t spill_origin;
   /* Workgroup-relative byte interval touched across all invocations.
    * Zero size denotes an unknown address. */
   uint32_t lds_offset, lds_bytes;
   /* Possible byte positions modulo 16 across all invocations. Zero leaves
    * all positions possible. */
   uint16_t lds_byte_mask;
   /* One-based position in the logical block for optional allocation replay.
    * Zero identifies an instruction inserted during predicate placement. */
   uint32_t mask_origin;
   /* Sources saved and destinations published by one simultaneous edge
    * transfer share an ID (its first scratch temp + 1). A wait or spill
    * between them must not shorten their mutual interference interval. */
   uint32_t phi_swap_bundle;
   struct lco_index defs[LCO_MAX_DEFS];
   struct lco_index srcs[LCO_MAX_SRCS];
};

/* Single-word edge definitions can be folded independently once the sources
 * of the transfer have been checked. Keep the members of a cycle together. */
static inline bool
lco_is_independent_edge_copy(const struct lco_instr *instr)
{
   return instr->is_phi_transfer && instr->opcode == LCO_OPCODE_P_COPY &&
          !instr->phi_swap_bundle;
}

/* These FP32 ALU rows expose the VOP result-modifier fields. */
static inline bool
lco_result_modifiers_valid(const struct lco_instr *instr)
{
   return (!instr->result_scale && !instr->clamp_result) ||
          ((instr->opcode == LCO_OPCODE_V_ADD_F32 ||
            instr->opcode == LCO_OPCODE_V_MUL_F32 ||
            instr->opcode == LCO_OPCODE_V_FMA_F32) &&
           instr->result_scale <= LCO_SCALE_DIV2);
}

/* Each branch arm feeding a prepared join owns one phi argument. Block
 * renumbering does not change either component of this identity. */
struct lco_phi_edge {
   uint32_t join;
   uint32_t argument;
};

struct lco_block {
   uint32_t phi_join;
   uint32_t phi_arguments;
   struct lco_phi_edge phi_edge[2];
   unsigned index;
   /* Diagnostic origin, one plus the selected NIR block, zero for auxiliary blocks. */
   uint32_t selection_origin;
   /* Argument passed on outgoing edges until phi lowering. */
   struct lco_index exit_gate;
   struct lco_index exit_coverage;
   size_t layout_start;
   struct lco_instr **instructions;
   size_t instruction_count;
   size_t instruction_capacity;
};

/* Why register allocation ran out of a register file.  The failing allocation
 * reports what it needed and where, so a scratch-spill retry can be sized from
 * the deficit instead of from a constant. */
struct lco_ra_demand {
   bool valid;
   enum lco_reg_class reg_class;
   uint32_t required;       /* occupied slots plus request width */
   uint32_t request_width;
   uint32_t available;      /* slots the file offers before spilling */
   uint32_t live;           /* live temporaries at the failure */
   /* Free slots in the failing file, the longest free run that starts at a
    * register satisfying the request's alignment, and whether the request was a
    * layout failure: the file had at least as many free slots as the request
    * needed, but not in one aligned run.  "Exhausted" and "fragmented" need
    * opposite reactions - spilling relieves the first and cannot help the
    * second - so the retry reads these rather than the message text.  Measured
    * on the vertex fixture that reported "exhausted" for months: free 2,
    * largest run 2, request count 4, i.e. it was genuinely out of room. */
   uint32_t free_slots;
   uint32_t largest_run;
   bool fragmented;
   uint32_t pressure_block; /* where the allocation failed */
   uint32_t pressure_instr;
};


/* One SSA value the selector produced, recorded in the program instead of in
 * the selector's own arrays.
 *
 * A wide value is a fact about the IR, not about the instruction selection that
 * produced it: "is this a pair / a tuple / contiguous" has to outlive
 * selection, and the requirements a consumer has (a 64-bit operand needs an
 * even pair, a load_s_buff_w4 needs four consecutive 4-aligned slots) belong to
 * the operand and the instruction contract, not to the value.
 *
 * temp[] holds the slots the value is carried in once the selector has
 * materialised them (a 64-bit component is two slots, a vec4 is four); a value
 * whose components are not contiguous has linear == false and align == 1. */
#define LCO_MAX_VALUE_COMPONENTS 8
struct lco_value {
   uint8_t file;        /* enum lco_reg_class of the slots */
   uint8_t bits;        /* per component: 32 or 64 */
   uint8_t components;
   uint8_t align;       /* power-of-two base alignment for a linear view */
   bool linear;         /* the slots must be allocated consecutively */
   uint32_t temp[LCO_MAX_VALUE_COMPONENTS]; /* first slot of each component */
};

/* The spill carrier's invariant setup (see lco_program.spill_prologue).
 *
 * The scalar fields are temporary numbers, 0 meaning "not established" (temporary
 * 0 is the entry capture, which no spill carrier can claim). */
struct lco_spill_prologue {
   /* The first temporary the spiller owns.  Everything at or above it is spill
    * bookkeeping: never a victim, in this rewrite or a later one. */
   uint32_t watermark;
   /* Slots reclaimed from mask backing to relieve scalar pressure. */
   uint32_t mask_window_shrink;
   /* Scratch carrier: the packed descriptor's first word (four consecutive
    * scalar registers) and the invocation's block base in a vector register,
    * i.e. vertex_id * stride_bytes + instance_id * stride.  The per-instance
    * stride is read from the word right behind the descriptor by the load that
    * builds the base, so it needs no field of its own; the four registers that
    * load defines stay live for the shader, which is what the load form costs
    * (lco_ir_spill_prepare_scratch). */
   uint32_t descriptor;
   uint32_t block_base;
   /* Which staged window the descriptor was loaded from, and the
    * per-invocation byte stride the addresses were frozen against. */
   uint32_t descriptor_offset;
   unsigned stride_bytes;
   /* Slot numbers are program-wide, so a later rewrite appends instead of
    * reusing an offset an earlier one already stored something at. */
   unsigned next_slot;
   /* LDS carrier: the invocation's lane word, and the width it was built for
    * (the lane-mask class uses one byte per lane, a value four). */
   uint32_t lane_word;
   unsigned lane_bytes;
   bool lane_valid;
   /* Slot colouring (lco_spill.c lco_spill_slot_pick).  A slot may host a second
    * value once every read of the first one is out of the way, which is what
    * lets the table be sized by the values that are live at the same time
    * instead of by the number of values parked.
    *
    * Per slot: the epoch it was written in, the blocks that still read what it
    * holds, and the use that performs the last read in each of them.  The use
    * pointers are only valid while slot_epoch[s] == slot_epoch_current, because
    * lco_program_clone copies this structure: a pointer from an earlier epoch
    * names an instruction of the program the rewrite ran on.  The block numbers
    * survive a clone, so the freedom test keeps its reachability half for slots
    * an earlier call wrote.  slot_read_count[s] > LCO_SPILL_SLOT_READERS marks a
    * slot whose reader set did not fit: it is never reused. */
   struct lco_spill_slot_table *slots;
   /* Slot numbers are relative to the region they were issued for. */
   uint32_t slot_base;
   /* Always established: an offset of zero is a valid region. */
   bool slot_base_valid;
   /* One LDS region per spill class, allocated once and then kept.  The slot
    * numbers are relative to the region, so a rewrite that re-based it would
    * move every slot and throw away the reuse the slot table just recorded:
    * the retry loop runs the spill again and again, and each new region put the
    * new slots somewhere else.  A class whose region is already there parks into
    * it until it is full; only then does it take a fresh region at the top. */
   uint32_t lds_base[LCO_REG_CLASS_COUNT];
   unsigned lds_slots[LCO_REG_CLASS_COUNT];
   /* Bytes the region currently reserves, which is what tells the next rewrite
    * whether anything was laid out behind it (base + bytes == shared_size) and
    * it may therefore grow in place. */
   unsigned lds_bytes[LCO_REG_CLASS_COUNT];
   bool lds_region_valid[LCO_REG_CLASS_COUNT];
   /* Slots in use, i.e. the high-water mark of the colouring: this - not the
    * number of values parked - is how many slots the carrier region has to
    * hold. */
   unsigned slot_count;
   /* Bumped by every rewrite, so an instruction pointer from an earlier one is
    * never dereferenced (the program it named may be gone). */
   unsigned slot_epoch_current;
};

/* Belongs to one RA candidate. A clone inherits its placement until it runs
 * placement again. Only the packed candidate publishes these counters. */
struct lco_gate_stats {
   unsigned values, fills, spills, peak_live;
};

/* Sorted temporary IDs of the assigned virtual intervals interfering with a
 * refused request. For SCC the set includes all refused requests and their
 * virtual blockers from this scan. */
struct lco_ra_conflicts {
   uint32_t request_temp; /* Identity of the interval that could not be placed. */
   unsigned words; /* Physical words across all blocking intervals in this file. */
   uint32_t *temps;
   unsigned count;
   enum lco_reg_class file;
   bool valid;
};

/* Facts about the most recent placement on this virtual stream. */
struct lco_ra_state {
   struct lco_ra_demand demand;
   struct lco_ra_conflicts conflicts;
};

struct lco_program {
   struct lco_gate_stats gate_stats;
   struct lco_work_budget *work; /* borrowed across allocation and spill clones */
   struct lco_compile_stats *stats; /* borrowed while compiling */
   mesa_shader_stage stage;
   /* Entry capture and exact-mask storage used by the fragment ABI. */
   struct lco_index saved_exec;
   /* Logical variable used while constructing the CFG. Selection seals each
    * use to its reaching definition before publishing the program. */
   bool exec_ssa_sealed; /* Gated operations must name their execution word. */
   struct lco_index selection_exec;
   struct lco_index selection_coverage;
   struct lco_index entry_exec;
   /* Geometry shader lanes remaining after the SIO entry guard. */
   struct lco_index gs_body_exec;
   bool wqm_restored;
   /* The ABI entry mask is a debt while it has not been emitted: selection
    * sets this, pays it with lco_emit_entry_setup() once the CFG and the entry
    * block's contents are final, and the compile pipeline pays any debt a
    * frontend leaves behind before the post-selection validation (which needs
    * the capture to be defined).  A program built by hand leaves this false
    * and supplies its own setup, so the validator still pins the entry shape
    * for those callers. */
   bool entry_mask_pending;
   /* CPIPE zeros and reserves the s0 accumulator used by the dp4a encoding.
    * Graphics preserves its ABI value and subtracts it from the result. */
   bool needs_dp4a_zero_slot;
   struct lco_block **blocks;
   size_t block_count;
   size_t block_capacity;
   uint32_t last_phi_join;
   uint32_t next_temp;
   /* Branches retain block IDs. Packing resolves their displacements from
    * the verified block starts and final instruction count. */
   size_t layout_instructions;
   bool laid_out;
   /* Every SSA value the selector produced, in creation order.  The selector
    * still hands lco_index slots around; this table is what the width and
    * contiguity questions are answered from, and lco_value.temp[] is how a row
    * is tied back to those slots until operands carry value ids. */
   /* Cached live-range facts, built on demand by
    * lco_program_live_ranges() and dropped by
    * lco_program_invalidate_live_ranges().  The passes that need liveness
    * (value numbering, the spill plan) share one build per program state
    * instead of each deriving its own. */
   struct lco_live_ranges *live_ranges;
   struct lco_value *values;
   size_t value_count;
   size_t value_capacity;
   uint16_t ps_input_addr;
   uint16_t ps_input_ena;
   uint16_t export_channels;
   /* Geometry stage only: the record numbers lco_gs_record_decide() derived
    * from the stage shape.  They travel to the host because the compiler's
    * channum/export and GEOMETRY_STAGE_CONFIG are one decision: a host that
    * recomputes them from its own table can silently disagree with the record
    * the shader writes. */
   bool gs_record_valid;
   uint8_t reused_depth_plane_mask;
   uint16_t gs_record_window;
   uint16_t gs_record_total_size;
   uint8_t gs_record_stride;
   uint8_t gs_record_position_size;
   uint8_t gs_record_attribute_count;
   uint8_t gs_record_threads;
   uint8_t fragment_output_slots;
   struct lco_varying_layout varying_inputs;
   struct lco_varying_layout varying_outputs;
   bool uses_vertex_inputs;
   bool uses_ubo;
   bool uses_ssbo;
   /* The shader accesses workgroup shared memory (LDS). */
   bool uses_shared;
   /* LDS bytes the launch must reserve, from the shader's own shared_size. */
   uint32_t shared_size;
   uint32_t lds_limit;
   /* Workgroup size of a compute shader, from nir->info.workgroup_size.  The
    * LDS spill needs it to size its per-invocation slot table. */
   uint16_t local_size[3];
   /* Bytes of private (scratch) memory one invocation needs, mirrored from
    * nir->scratch_size so lco_shader_info can report it instead of leaving the
    * field at zero. */
   uint32_t scratch_size;
   bool uses_texture;
   bool uses_interpolation;
   bool uses_flat_input;
   bool uses_wqm;
   bool uses_discard;
   bool uses_sample_mask;
   /* The vertex shader reads gl_InstanceID.  GS fusion feeds the vertex
    * shader through the domain-stage slot, so the host must raise the
    * domain Input Instance ID bit when this is true. */
   bool uses_instance_id;
   bool uses_frag_coord;
   uint8_t frag_coord_input_mask;
   bool uses_front_face;
   /* Barycentric stream requests seen while selecting the fragment shader.
    * The interpolator computes the perspective pair v2/v3, the perspective
    * centroid pair v4/v5, the linear pair v8/v9, and the linear centroid pair
    * v10/v11, and fs_config0.in_enable carries one bit per stream
    * (0x2/0x4/0x20/0x40).  A shader that only asks for the centroid stream gets
    * the centroid bit instead of the plain one, so the plain flags track
    * ordinary requests and the centroid flags track qualified ones. */
   bool uses_plain_persp;
   bool uses_centroid_persp;
   bool uses_plain_linear;
   bool uses_centroid_linear;
   /* The fragment shader exports the per-sample coverage mask (an explicit
    * gl_SampleMask store, the GL_SAMPLE_MASK state, or alpha-to-coverage).
    * That export owns SIO1 channel 0, so the hardware must be told to take
    * the per-sample mask from the shader (Sample Mask Output). */
   bool exports_coverage;
   /* Driver-keyed gl_FrontFacing rules (see lco_compile_options). */
   bool face_rules_keyed;
   bool face_always_front;
   bool uses_primitive_id;
   bool uses_xfb;
   bool writes_position;
   bool writes_depth;
   bool writes_layer;
   bool writes_primitive_id;
   bool writes_viewport_index;
   bool writes_edge_flag;
   /* gl_Layer constant analysis (geometry stage): layer_store_seen records
    * that at least one store_output to VARYING_SLOT_LAYER was selected,
    * layer_all_constant that every one of them carried the same
    * compile-time constant, and layer_constant holds that value.  A draw
    * whose gl_Layer is one constant for every emit needs no per-layer
    * replay in the frontend: the per-draw layer machine routes the whole
    * draw on its own. */
   bool layer_store_seen;
   bool layer_all_constant;
   uint32_t layer_constant;
   /* gl_PointSize rides the position record's miscellaneous vector rather
    * than the varying ring, so the host has to declare it in the stage
    * config before the rasterizer consumes it. */
   bool writes_point_size;
   uint8_t geometry_output_primitive;
   uint16_t geometry_output_vertices;
   uint16_t geometry_emit_sites;
   /* Complete output primitives one *static* invocation emits, summed over
    * EndPrimitive-delimited runs (see lco_gs_cf_count_emits). */
   uint32_t geometry_emit_primitives;
   /* Transform-feedback records one static GS invocation stores after the
    * emitted vertices are assembled into output primitives (GL counts the
    * vertices of the output primitives, not the raw EmitVertex order). */
   uint32_t geometry_xfb_record_span;
   /* The span above is an assembled output-primitive record count (as
    * opposed to the raw per-site layout). */
   bool geometry_xfb_assembled;
   uint16_t geometry_invocations;
   /* Counts and strip lengths are known at compile time. */
   bool geometry_static_emit;
   /* Every active lane executes the same sequence of emits and cuts. */
   bool geometry_uniform_emit;
   uint16_t xfb_stride[4];
   uint16_t vgpr_count;
   uint16_t sgpr_count;
   /* Structured reason the last pass refused this program
    * (LCO_FAILURE_NONE while it is still valid).  Passes that can tell an
    * allocation failure from an IR violation record it here; the pipeline
    * maps it onto lco_binary.failure so callers never match error strings. */
   enum lco_failure_reason failure;
   /* Populated alongside LCO_FAILURE_*_EXHAUSTED. */
   struct lco_ra_state ra;
   /* The spill carrier's invariant setup, established by the first rewrite and
    * reused by every later one.  The post-RA retry runs the rewrite up to 24
    * times on the same program, and anything the setup emits has to be paid
    * once: a per-call setup charges the shader four scalar registers for the
    * scratch descriptor and one vector register for the lane word *per
    * attempt*, so the rescuer grew the pressure it was called to relieve.
    * Measured on the 300-value vertex fixture before this existed: eleven
    * attempts left 22 descriptor loads (88 live SGPRs) at the entry, and the
    * compile died of scalar exhaustion while rescuing a vector-pressure
    * shader. */
   struct lco_spill_prologue spill_prologue;

};

/* Dense id of "the location a value lives in", for the analyses that track a
 * wait across definitions.  A temporary keeps its number.  A fixed register
 * gets an id of its own, because the register allocator rewrites every operand
 * into a fixed register and two different temporaries can then share one, which
 * an analysis that only understood temporaries would miss.  Constants and undef
 * operands name no location and map to -1; the arrays these ids index are sized
 * by lco_program_value_slots(). */
#define LCO_FIXED_REGISTER_SLOTS 512u

/* Allocated lane masks below the predicate range use ordinary SGPR storage. */
static inline enum lco_reg_class
lco_storage_class(struct lco_index index)
{
   if (index.kind == LCO_INDEX_FIXED && index.reg_class == LCO_REG_LANE_MASK &&
       index.value < LCO_ABI_ORDINARY_SGPR_COUNT)
      return LCO_REG_SGPR;
   return index.reg_class;
}

static inline unsigned
lco_program_value_slots(const struct lco_program *program)
{
   return program->next_temp +
          (unsigned)LCO_REG_CLASS_COUNT * LCO_FIXED_REGISTER_SLOTS;
}

static inline int
lco_index_value_slot(struct lco_index index, unsigned temp_count)
{
   switch (index.kind) {
   case LCO_INDEX_TEMP:
      return index.value < temp_count ? (int)index.value : -1;
   case LCO_INDEX_FIXED:
      if ((unsigned)index.reg_class >= (unsigned)LCO_REG_CLASS_COUNT ||
          index.value >= LCO_FIXED_REGISTER_SLOTS)
         return -1;
      return (int)(temp_count +
                   (unsigned)lco_storage_class(index) * LCO_FIXED_REGISTER_SLOTS +
                   index.value);
   default:
      return -1;
   }
}

void lco_program_init(struct lco_program *program, mesa_shader_stage stage);
void lco_program_finish(struct lco_program *program);
/* Deep copy of a program (blocks and instructions, scalar fields).  The source
 * stays untouched; the copy must be released with lco_program_finish. */
bool lco_program_clone(const struct lco_program *src,
                       struct lco_program *dst);
struct lco_block *lco_program_create_block(struct lco_program *program);

/* Insert an empty block at an index, renumbering the blocks from there on and
 * bumping every terminator whose target is at or after the insertion point.
 * The layout order (and therefore the fall-through order) changes.  Returns
 * NULL on allocation failure. */
struct lco_block *lco_program_insert_block_at(struct lco_program *program,
                                              size_t at);

/* Split a block at an instruction index: the tail moves into a new block put
 * right after it and the head ends with an unconditional branch there.
 * Entries to the original block are unchanged.  Returns false on allocation
 * failure or an out-of-range split point. */
bool lco_block_split_at(struct lco_program *program, size_t block_index,
                        size_t at, bool *out_of_memory);
struct lco_instr *lco_instr_create(enum lco_opcode opcode);
bool lco_block_add_instr(struct lco_block *block, struct lco_instr *instr);
bool lco_block_insert_instr_at(struct lco_block *block, size_t at,
                               struct lco_instr *instr);

/* Emit dsts[i] = srcs[i] as parallel copies at a position of a block, breaking
 * cycles through scratch (a temporary of the same class).  Self-copies are
 * dropped.  On allocation failure returns false and sets *out_of_memory. */
bool lco_parallel_copy(struct lco_program *program, struct lco_block *block,
                       size_t at, const struct lco_index *dsts,
                       const struct lco_index *srcs, size_t count,
                       struct lco_index scratch, bool *out_of_memory);
void lco_block_remove_instr_at(struct lco_block *block, size_t at);

struct lco_index lco_temp(struct lco_program *program,
                          enum lco_reg_class reg_class);
/* Rewrite every source that reads temp `from` so it reads `to` instead;
 * definitions are untouched.  Returns the number of sources changed. */
/* The scalar-memory rows take a 20-bit constant offset: the field is UO20,
 * "20-bit unsigned offset (scalar memory addressing)", and the
 * load_s_{flat,buff}_w{1,4,8} rows add it to the base.  This bound is shared by
 * the selector and the packer. */
#define LCO_SCALAR_MEMORY_OFFSET_MAX UINT32_C(0xfffff)

/* True when the program contains any of the four packed dot-product forms.
 * They are the only rows whose encoding carries an extra scalar selector
 * (LO[23:16]) that the hardware adds to the result, so the compiler has to
 * reserve a zero register for it. */
/* Record one selected value; returns its id, or 0 when out of memory (which the
 * selector treats as a hard failure).  The row is copied in. */
uint32_t lco_program_create_value(struct lco_program *program,
                                  const struct lco_value *value);
const struct lco_value *lco_program_value(const struct lco_program *program,
                                          uint32_t id);
/* The value a temporary slot belongs to (the first row that names it), or NULL. */
/* The slot a value's component occupies: a 32-bit component owns one slot, a
 * 64-bit component a pair, so slot index s maps to temp[s / pair] + s % pair. */
uint32_t lco_value_slot(const struct lco_value *value, unsigned index);
unsigned lco_operand_group_alignment(const struct lco_program *program,
                                     const struct lco_instr *instr, bool defs);
const struct lco_value *lco_program_value_of_temp(const struct lco_program *program,
                                                  uint32_t temp);

bool lco_record_operand_values(struct lco_program *program);
bool lco_program_uses_dp4a(const struct lco_program *program);

/* Check the packed dot product's implicit zero slot against what selection
 * recorded: a compute program that contains a dot product must also carry
 * needs_dp4a_zero_slot, or the entry will not zero the selector in LO[23:16]
 * and the allocator may hand s0 to a temporary (ENG-007).  The reverse
 * direction is deliberately allowed: a pass that removes the last dot product
 * leaves the record set, and paying one instruction plus one SGPR is correct
 * where skipping the zeroing would not be.  Returns false with a message in
 * @error when the record is missing. */
bool lco_verify_dp4a_zero_slot(const struct lco_program *program, char *error,
                               size_t error_size);

unsigned lco_program_replace_temp_uses(struct lco_program *program,
                                       struct lco_index from,
                                       struct lco_index to);

/* Replace each mapped temporary with its final representative. Unmapped
 * entries are UNDEF. The caller owns next_temp entries for this program. */
void lco_program_apply_temp_replacements(struct lco_program *program,
                                         const struct lco_index *replacement);
struct lco_index lco_fixed(enum lco_reg_class reg_class, uint32_t reg);

static inline struct lco_index
lco_predicate(unsigned slot)
{
   return lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE + slot);
}

/* A virtual gate has no encoding. Return the out-of-range selector so
 * packing or post-allocation verification diagnoses an unassigned use. */
static inline unsigned
lco_gate_selector(const struct lco_instr *instr)
{
   struct lco_index gate = instr->gate;
   if (gate.kind == LCO_INDEX_UNDEF)
      return 0;
   if (gate.kind != LCO_INDEX_FIXED || gate.reg_class != LCO_REG_LANE_MASK ||
       gate.modifiers || gate.value < LCO_PREDICATE_BASE ||
       gate.value >= LCO_PREDICATE_END)
      return LCO_PREDICATE_COUNT;
   return gate.value - LCO_PREDICATE_BASE;
}

static inline struct lco_index
lco_scc(void)
{
   return lco_fixed(LCO_REG_SCC, LCO_SCC_REGISTER);
}

struct lco_index lco_constant(uint32_t value);
struct lco_index lco_abs(struct lco_index value);
struct lco_index lco_neg(struct lco_index value);
bool lco_index_modifiers_valid(struct lco_index index, bool definition,
                               enum lco_format format);
bool lco_decode_vop_base_selector(
   uint8_t selector, struct lco_vop_base_selector_info *info);
bool lco_vop_constant_selector(uint32_t value, uint32_t *selector);
bool lco_vop_register_selector(enum lco_reg_class reg_class, uint32_t reg,
                               uint32_t *selector);
uint8_t lco_index_operand_type(struct lco_index index);
bool lco_instr_set_def(struct lco_instr *instr, unsigned index,
                       struct lco_index value);
bool lco_instr_set_src(struct lco_instr *instr, unsigned index,
                       struct lco_index value);

/* Successors of a block under this compiler's control-flow encoding; UINT32_MAX
 * marks a missing edge.  Returns false when an edge cannot be decoded, in
 * which case successors[] is not complete. */
bool lco_block_successors(const struct lco_program *program, size_t block,
                          uint32_t successors[2]);

/* True when every path from the program entry into the block assigns the
 * temporary on the way, i.e. the value is defined on entry to that block.  A
 * definition walk that visits blocks in index order cannot see that by itself:
 * a loop header reads the value its latch and its preheader both write, and
 * both of those blocks sit at higher indices. */
bool lco_program_temp_defined_on_entry(const struct lco_program *program,
                                       uint32_t temp, size_t block);

/* The same query against an already-built control-flow graph (lco_cfg.h), for
 * a caller that answers several of them. */
struct lco_cfg;
bool lco_program_temp_defined_on_entry_cfg(const struct lco_cfg *cfg,
                                           const struct lco_program *program,
                                           uint32_t temp, size_t block);

/* What each validation tier checks.
 *
 * Full (lco_validate_program): the structural checks plus a CFG and a
 * must-definition dataflow, so every temporary read sees a definition on every
 * path that reaches it, plus the rule that a live temporary is not written
 * twice (relaxed by LCO_ALLOW_MIXED_DEFS).
 *
 * Structural (lco_validate_program_fast): table and range checks only, no CFG.
 * This is the tier a pass boundary can afford on every pass.
 *
 * The packer is the third tier: shapes whose legality depends on the encoded
 * bits - register pairs and tuple alignment, immediate forms, a lane-mask
 * source outside 0x7c..0x7f, a program whose last block has no terminator - are
 * judged there, because that is where the contract becomes bytes.
 */
/* The same query for every block at once, so a caller that asks about the same
 * temporary in several blocks pays for one dataflow instead of one per query.
 * \p defined_out must hold cfg->block_count entries. */
bool lco_program_temp_defined_on_entry_all_cfg(const struct lco_cfg *cfg,
                                               const struct lco_program *program,
                                               uint32_t temp,
                                               bool *defined_out);

bool lco_validate_program(const struct lco_program *program, bool after_ra,
                          char *error, size_t error_size);
/* Same validation, but \p resource_failure (when non-NULL) is set when the
 * failure was an allocation failure inside the validator rather than invalid
 * IR.  The CFG build and the two caches the full tier allocates can fail on
 * memory alone, and a caller that maps every failure to INVALID_IR turns an
 * out-of-memory compile into a compiler-bug report. */
bool lco_validate_program_classified(const struct lco_program *program,
                                     bool after_ra, bool *resource_failure,
                                     char *error, size_t error_size);
/* Same validation, handing the graph it built to the caller instead of freeing
 * it, so the dominance check that follows the same boundary does not rebuild
 * it.  On a return that did not build one, shared_cfg->block_count is 0 and
 * the caller must not finish it. */
struct lco_cfg;
bool lco_validate_program_classified_shared(const struct lco_program *program,
                                            bool after_ra,
                                            bool *resource_failure,
                                            struct lco_cfg *shared_cfg,
                                            char *error, size_t error_size);
/* Structural-only tier used by pass boundaries when LCO_VALIDATE_FAST is set;
 * it skips the CFG and the definition-on-entry dataflow. */
bool lco_validate_program_fast(const struct lco_program *program, bool after_ra,
                               char *error, size_t error_size);
/* Structural tier with the resource-failure report, for the same reason as
 * lco_validate_program_classified(): the tier still allocates its temporary
 * state map and the aliasing tables. */
bool lco_validate_program_fast_classified(const struct lco_program *program,
                                          bool after_ra, bool *resource_failure,
                                          char *error, size_t error_size);
bool lco_rematerialize_loop_constants(struct lco_program *program);
/* Same rewrite with the pressure marking forced on; used by the allocator's
 * exhaustion retry, which must not depend on an environment variable. */
bool lco_rematerialize_pressure(struct lco_program *program);
bool lco_spill_lane_masks(struct lco_program *program, char *error,
                          size_t error_size);
/* Can a definition in `from_block` reach any block of [lo_block, hi_block]?
 * This is the exact form of the lane-mask slot reuse rule; the cheap form
 * compares layout intervals plus a span-local back-edge test, which misses a
 * path that leaves the span and comes back through a later block.  The spiller
 * checks reachability before reusing a slot across blocks. */
bool lco_spill_block_reaches_range(const struct lco_program *program,
                                   size_t from_block, size_t lo_block,
                                   size_t hi_block);
bool lco_assign_registers(struct lco_program *program, unsigned *num_sgprs,
                          unsigned *num_vgprs, char *error,
                          size_t error_size);
void lco_print_program(const struct lco_program *program, FILE *fp);
/* LCO_DUMP_PJ2: every instruction's execution-mask selector, per block. */
void lco_dump_pj2(const struct lco_program *program, FILE *fp);

/* A pass-local definition->uses index.  Build it when the pass starts and drop
 * it before the pass returns: dozens of passes rewrite sources and definitions
 * directly, so a program-cached index would be one forgotten invalidate away
 * from a silent miscompile.  The index is how a pass rewrites the uses of one
 * temporary without rescanning the whole program.
 */
struct lco_defuse_ref {
   struct lco_instr *instr;
   uint16_t slot;
   uint32_t next;
   uint32_t prev;
};

struct lco_defuse {
   struct lco_defuse_ref *uses;
   size_t count;
   size_t capacity;
   uint32_t *head;   /* per temporary, UINT32_MAX ends the list */
   size_t temp_count;
};

bool lco_defuse_build(struct lco_defuse *index, struct lco_program *program);
void lco_defuse_finish(struct lco_defuse *index);
/* Rewrite every use of `from` to `to` and return how many were rewritten.  A
 * temporary target keeps the rewritten uses in its own list, so replacing it
 * later behaves the way sequential single-use calls did. */
unsigned lco_defuse_replace(struct lco_defuse *index, struct lco_index from,
                             struct lco_index to);
/* Drop the entries of an instruction that is about to be freed. */
void lco_defuse_forget(struct lco_defuse *index, const struct lco_instr *instr);

#endif
