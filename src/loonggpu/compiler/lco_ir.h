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
#define LCO_PREDICATE_BASE 0x7cu
#define LCO_PREDICATE_COUNT 4u
#define LCO_PREDICATE_END (LCO_PREDICATE_BASE + LCO_PREDICATE_COUNT)

/* The register this compiler keeps the mask in effect in.  The selector enters
 * an arm by writing the arm's mask here and restores the parent mask the same
 * way, and every gated instruction names it through PJ2.
 *
 * This is a convention of this compiler, not a hardware requirement: PJ2
 * selects which of the four mask registers an instruction reads, so correctness
 * does not depend on any register being privileged.  The emitter parks values
 * in the registers it does not keep the mask in, and how many that is comes
 * from LCO_PREDICATE_COUNT here. */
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
   enum lco_index_kind kind;
   enum lco_reg_class reg_class;
   uint8_t modifiers;
   uint8_t uniformity;
   uint32_t value;
   /* The program-level value this slot belongs to, or 0.
    *
    * The selector stamps it when it records a value (lco_set_ssa), so an
    * operand that reads one of that value's slots names the value without a
    * lookup.  It
    * is a *selection-time* fact: the register allocator rewrites the temporary
    * numbering and turns temporaries into fixed registers, so a pass that
    * rewrites an operand must clear the id (lco_program_replace_temp_uses does)
    * and the validator only checks it before allocation. */
   uint16_t value_id;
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

struct lco_instr {
   enum lco_opcode opcode;
   uint8_t num_defs;
   uint8_t num_srcs;
   bool unnormalized_coords;
   /* Component mask for native image gathers.  New instructions initialize
    * this to the ordinary all-components mask; gather validation narrows it
    * to a non-zero four-bit selection. */
   uint8_t dmask;
   /* `check` domain bits (k|vm|vs|sm), or 0 to use the pack-time default
    * from lco_pack.c lco_check_domain().  The wait placement pass sets this. */
   uint8_t check_domain;
   /* The execution-mask selector of this instruction (PJ2): the lane-mask
    * register p0..p3 the hardware gates it by.  Zero is p0, the ordinary full
    * execution mask.  The field's bit position depends on the layout (vop
    * HI[13:12], most other layouts HI[17:16], sio HI[21:20]), so
    * lco_pack_instruction() inserts it through the opcode's own LG200 field
    * description instead of an offset here; a format without the field (the
    * scalar SOP forms) cannot be gated and the packer rejects a non-zero
    * selector rather than dropping it.  The mask model (lco_mask_*) owns the
    * values this selector names; the packer only encodes it. */
   uint8_t pj2;
   /* The execution domain this instruction runs under, as a *value*
    * (LCO_INDEX_LANE_MASK or UNDEF when the instruction is not gated).
    * pj2 is where that value happened to land in the predicate file; naming
    * the value as well is what lets a later allocator move it, and what lets
    * a validator say "this instruction is gated by that mask" without
    * reconstructing the emitter's state. */
   struct lco_index exec_domain;
   /* This instruction is the entry lane-mask capture built by
    * lco_emit_entry_mask.  The mark survives register allocation and scheduling
    * because instruction objects keep their identity, which is what lets the
    * after-RA validator find the capture at all: the temporary index recorded
    * in lco_program is gone by then, and identifying the capture by position or
    * by "the first mask read" both misfire. */
   bool is_entry_capture;
   /* This check was inserted by the IR spill as the wait for a reload.  The
    * pass must not treat its own waits as "the definition's wait" when it
    * places a store: doing so pushes the store past the value's first use and
    * undoes the relief. */
   bool is_spill_wait;
   /* A store or reload the IR spill created, so the pass contract can say what
    * it did without guessing from the address arithmetic.  A spill store and
    * the reload that reads it are an ordinary memory hazard and need a wait
    * between them, and that is what the contract checks. */
   bool is_spill_access;
   /* A copy the selector emitted to implement a phi edge.  The mark
    * lets a later phi-web pass coalesce the copies of one phi across its
    * predecessors without mistaking a source copy for an edge copy. */
   bool is_phi_copy;
   struct lco_index defs[LCO_MAX_DEFS];
   struct lco_index srcs[LCO_MAX_SRCS];
};

struct lco_block {
   unsigned index;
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
   uint32_t required;       /* slots the failing request needed */
   uint32_t available;      /* slots the file offers before spilling */
   uint32_t live;           /* live temporaries at the failure */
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
struct lco_value {
   uint8_t file;        /* enum lco_reg_class of the slots */
   uint8_t bits;        /* per component: 32 or 64 */
   uint8_t components;  /* 1..4 */
   uint8_t align;       /* required slot alignment when linear: 1, 2 or 4 */
   bool linear;         /* the slots must be allocated consecutively */
   uint16_t temp[4];    /* first slot of each component, when materialised */
};

/* One value the mask emission allocated a lane-mask register to: the value and
 * the register's number (0..3), or LCO_PREDICATE_COUNT for a value that was
 * spilled - its uses name different registers by design, so the validator only
 * requires that they name a mask register at all.
 *
 * The emission decides the register and pj2 only restates it; recording the
 * decision in the program is what lets a validator check the restatement
 * instead of trusting it. */
struct lco_mask_register {
   struct lco_index value;
   uint8_t reg;
};

struct lco_program {
   mesa_shader_stage stage;
   /* Helper-lane (exec/WQM) mask state the exec-mask pass owns.  saved_exec
    * is the full entry mask, logical_exec the current per-instruction lane
    * mask; wqm_restored says the helper-lane mask was already put back. */
   struct lco_index saved_exec;
   struct lco_index logical_exec;
   /* Where the entry lane mask is captured.  logical_exec starts out as this
    * register but the selector rewrites it while selecting a block to track
    * the mask currently installed (every divergent-if entry/merge updates it),
    * so the entry setup needs its own record: it is emitted after selection,
    * when logical_exec already names a mask temporary that other instructions
    * in the entry block define. */
   struct lco_index entry_exec;
   bool wqm_restored;
   /* The ABI entry mask is a debt while it has not been emitted: selection
    * sets this, pays it with lco_emit_entry_setup() once the CFG and the entry
    * block's contents are final, and the compile pipeline pays any debt a
    * frontend leaves behind before the post-selection validation (which needs
    * the capture to be defined).  A program built by hand leaves this false
    * and supplies its own setup, so the validator still pins the entry shape
    * for those callers. */
   bool entry_mask_pending;
   /* The lane-mask register every value the mask emission allocated lives in.
    * Only the emission fills it and only the validator reads it; a program that
    * never went through the emission leaves it empty and the check that uses it
    * is skipped. */
   struct lco_mask_register *mask_registers;
   size_t mask_register_count;
   struct lco_block **blocks;
   size_t block_count;
   size_t block_capacity;
   uint32_t next_temp;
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
    * the shader writes.  gs_record_plan only records that the plan owns the
    * channel placement; the numbers are published for every geometry stage. */
   bool gs_record_valid;
   bool gs_record_plan;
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
   bool uses_frag_coord;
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
   /* Emit sites compile as one runtime-counter-keyed recipe (see
    * lco_select_gs.c lco_gs_emit_dynamic_output_slot). */
   bool geometry_dynamic_emit;
   uint16_t xfb_stride[4];
   uint16_t vgpr_count;
   uint16_t sgpr_count;
   bool parallel_copy_scratch_used;
   /* Structured reason the last pass refused this program
    * (LCO_FAILURE_NONE while it is still valid).  Passes that can tell an
    * allocation failure from an IR violation record it here; the pipeline
    * maps it onto lco_binary.failure so callers never match error strings. */
   enum lco_failure_reason failure;
   /* Populated alongside LCO_FAILURE_*_EXHAUSTED. */
   struct lco_ra_demand ra_demand;
   /* LCO_DUMP_LM pass delimiter.  The pipeline re-runs register allocation for
    * every lane-mask spill round, and the counter has to survive those calls,
    * so it lives on the program rather than in a file static. */
   unsigned ra_dump_pass;
   /* Shrink the lane-mask window by this many slots so a small shader can be
    * forced through the mask spill path.  Zero in every production path; it
    * only ever lowers the window, never raises it. */
   uint32_t mask_window_shrink;
};

/* Dense id of "the location a value lives in", for the analyses that track a
 * wait across definitions.  A temporary keeps its number.  A fixed register
 * gets an id of its own, because the register allocator rewrites every operand
 * into a fixed register and two different temporaries can then share one, which
 * an analysis that only understood temporaries would miss.  Constants and undef
 * operands name no location and map to -1; the arrays these ids index are sized
 * by lco_program_value_slots(). */
#define LCO_FIXED_REGISTER_SLOTS 512u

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
                   (unsigned)index.reg_class * LCO_FIXED_REGISTER_SLOTS +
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
uint16_t lco_program_create_value(struct lco_program *program,
                                  const struct lco_value *value);
const struct lco_value *lco_program_value(const struct lco_program *program,
                                          uint16_t id);
/* The value a temporary slot belongs to (the first row that names it), or NULL. */
/* The slot a value's component occupies: a 32-bit component owns one slot, a
 * 64-bit component a pair, so slot index s maps to temp[s / pair] + s % pair. */
uint32_t lco_value_slot(const struct lco_value *value, unsigned index);
const struct lco_value *lco_program_value_of_temp(const struct lco_program *program,
                                                  uint32_t temp);

bool lco_program_uses_dp4a(const struct lco_program *program);

unsigned lco_program_replace_temp_uses(struct lco_program *program,
                                       struct lco_index from,
                                       struct lco_index to);

/* The same rewrite for a batch of folds, in one scan.  The per-fold form is a full
 * program scan per call, which is quadratic for a pass that folds thousands of
 * expressions (lco_vn.c); this keeps the sequential meaning exactly. */
unsigned lco_program_replace_temp_uses_many(struct lco_program *program,
                                            const struct lco_index *from,
                                            const struct lco_index *to,
                                            size_t count);
struct lco_index lco_fixed(enum lco_reg_class reg_class, uint32_t reg);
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
 * consults this under LCO_SPILL_SLOT_CHECK=warn|exact. */
bool lco_spill_block_reaches_range(const struct lco_program *program,
                                   size_t from_block, size_t lo_block,
                                   size_t hi_block);
bool lco_assign_registers(struct lco_program *program, unsigned *num_sgprs,
                          unsigned *num_vgprs, char *error,
                          size_t error_size);
void lco_print_program(const struct lco_program *program, FILE *fp);
/* LCO_DUMP_PJ2: every instruction's execution-mask selector, per block. */
void lco_dump_pj2(const struct lco_program *program, FILE *fp);

#endif
