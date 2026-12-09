/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_PASSES_H
#define LCO_PASSES_H

#include "lco_compile.h"
#include "lco_ir.h"

/* The emitter takes a builder; a forward declaration keeps this header free of
 * lco_builder.h.  It must come before the first use: the spill-address helper
 * below names it. */
struct lco_builder;
struct lco_cfg;
bool lco_insert_phi_refill(struct lco_program *program, const struct lco_cfg *cfg,
                           size_t join, struct lco_instr *phi, unsigned edge,
                           enum lco_opcode opcode, struct lco_index source);

/* What one invocation may park in the vertex scratch buffer.  The driver
 * allocates invocation_count * this, so the cap keeps one draw's allocation
 * bounded (4 KiB per invocation is 4 MiB for a million-vertex draw). */
#define LCO_SCRATCH_MAX_BYTES 4096u
/* Check the reaching slot owner on every executable CFG path. Count reloads
 * separated from a reaching store by an explicit write to the logical p0:
 * these need separate evidence for per-lane coverage. Record a successful
 * same-domain word reload on the instruction for late uniform narrowing. */
enum lco_status lco_ir_spill_verify_lds_slots(struct lco_program *program, unsigned invocations,
                                              unsigned *cross_domain_reloads,
                                              char *error, size_t size);

/* Apply the spill: store victims at their definitions, reload before
 * their uses and grow the region they live in.
 *
 * A compute program parks values in LDS and the growth shows up in
 * shared_size; a vertex program has no workgroup, so it parks them in the
 * driver's scratch buffer (lco_abi.h LCO_ABI_VS_SCRATCH_*) when
 * scratch_descriptor_offset names a staged window, and the growth shows up in
 * scratch_size.  Zero scratch_descriptor_offset keeps the vertex stage on the
 * LDS-only path, i.e. without a carrier it refuses instead of spilling. */
bool lco_ir_spill_program(struct lco_program *program, unsigned reserve_vgprs,
                          unsigned local_size, uint32_t at_block,
                          uint32_t at_instr, unsigned slots_wanted,
                          uint32_t scratch_descriptor_offset, bool *changed,
                          char *error, size_t error_size);
/* Park scalar lane-mask values in LDS as one bit per invocation, using
 * xlane to select the bit belonging to each lane. */
bool lco_ir_spill_lane_masks(struct lco_program *program,
                             unsigned available_sgpr_slots,
                             unsigned local_size, bool skip_if_lds_full,
                             bool *changed, char *error, size_t error_size);
/* Emit the LDS byte address of spill slot `slot` into `addr`:
 *     base + slot * (invocations * 4) + invocation_index * 4
 * i.e. every slot is a layer of one word per invocation, and the invocation
 * picks its own word.  `local` is the workgroup's three dimensions: the index
 * is the flattened local invocation id v0 + local_x*(v1 + local_y*v2).  False
 * when the immediate would not fit. */
bool lco_ir_spill_emit_address(struct lco_builder *builder,
                               struct lco_index addr, unsigned base,
                               const unsigned local[3], unsigned slot);
enum lco_status lco_optimize_program(struct lco_program *program);
bool lco_copy_propagate_program(struct lco_program *program);
/* Share pure computations with a dominating representative when their
 * operands and execution masks agree on every incoming path. */
bool lco_vn_program(struct lco_program *program);
/* Phi coalescing: a selected phi whose every incoming edge copies the
 * same value is an alias for that value, so the copies are dropped and the
 * uses rewritten.  Loop headers are left alone (their back edge means the
 * *previous* iteration's value, not the preheader's). */
bool lco_phi_coalesce_program(struct lco_program *program);
/* Incoming words of one phi on one edge. A two-word vector result must
 * retain its aligned destination pair. */
struct lco_phi_transfer {
   unsigned words;
   bool partition;
   struct lco_index dst[2], src[2];
};

bool lco_emit_physical_transfers(struct lco_builder *builder, size_t at,
                                 struct lco_phi_transfer *moves, unsigned count,
                                 struct lco_index gate, bool phi);
bool lco_prepare_phi_edges(struct lco_program *program);
bool lco_lower_physical_phis(struct lco_program *program);
bool lco_emit_phi_transfers(struct lco_builder *builder, size_t at,
                            struct lco_phi_transfer *moves, unsigned count);
/* Build virtual edge transfers for lane validation and direct IR callers. */
bool lco_lower_phis_program(struct lco_program *program);
/* v_select_b32(0xffffffff, 0, mask) whose only use is "data != 0" is the mask
 * itself, and nested ifs are built out of exactly that round trip. */
bool lco_fold_lane_mask_round_trip_program(struct lco_program *program);

/* The descriptor fetches all read the driver-built resource root, which no
 * shader store can write; two of them are one value (lco_abi.h). */
bool lco_cse_pure_loads(struct lco_program *program);
/* Move a constant addend of a buffer access's address register into the
 * access's twelve-bit displacement, so `v[i + k]` costs one word instead of
 * two and leaves no address temporary behind for the allocator to reuse. */
bool lco_fold_buffer_displacements(struct lco_program *program);
/* Every read of a temporary has a definition that dominates it (or precedes it
 * in the same block): the de-SSA form of the property SSA provides.  A
 * loop-carried value without a phi fails it. */
bool lco_validate_dominance(const struct lco_program *program, bool *oom,
                            char *error, size_t error_size);
/* The same check with a graph the caller already built and still owns; NULL
 * asks for the standalone form.  The def-use index is always built here: it is
 * O(instructions), while rebuilding the graph is O(blocks^2). */
struct lco_cfg;
bool lco_validate_dominance_with_cfg(const struct lco_program *program,
                                     const struct lco_cfg *cfg, bool *oom,
                                     char *error, size_t error_size);
/* The same pass with the live ranges the pipeline already built: a fold
 * that reuses a representative which is still live past the use adds no
 * live range, so it is taken even at a distance. */
struct lco_live_ranges;
bool lco_vn_program_with_liveness(struct lco_program *program,
                                 const struct lco_live_ranges *ranges);
bool lco_dce_program(struct lco_program *program);
/* CFG-liveness dead-code elimination with a conservative linear fallback
 * for programs with unresolved successors. */
bool lco_dce_liveness_program(struct lco_program *program);
bool lco_program_indices_are_valid(const struct lco_program *program);
enum lco_status lco_schedule_program(struct lco_program *program);
/* Sink uniform loads and preserve their completion waits before allocation. */
bool lco_sink_loads(struct lco_program *program);
bool lco_hoist_loop_loads(struct lco_program *program);
bool lco_layout_program(struct lco_program *program, char *error,
                        size_t error_size);
/* SSA destruction: turn p_copy / p_parallelcopyN into real moves.  Runs
 * after register allocation, before the remaining pseudo lowering. */
bool lco_eliminate_ssa(struct lco_program *program, char *error,
                       size_t error_size);
/* After SSA elimination. A fully lowered program can be passed again. */
bool lco_lower_machine_pseudos(struct lco_program *program, char *error,
                              size_t error_size);
/* Standalone entry accepts allocated copy pseudos as well. */
bool lco_lower_program(struct lco_program *program, char *error,
                       size_t error_size);
bool lco_program_mark_uniform(struct lco_program *program);
bool lco_check_uniform_copies(struct lco_program *program, char *error, size_t size);
/* True when the format is a lane ALU row (no memory side effects). */
bool lco_format_is_lane_alu(enum lco_format format);

/* Place missing waits from the final physical register and memory accesses. */
bool lco_place_physical_waits(struct lco_program *program, char *error, size_t size);

/* The runner checks these properties at the corresponding pass boundary. */
uint64_t lco_pass_instruction_multiset(const struct lco_program *program);
bool lco_validate_physical_operands(const struct lco_program *program,
                                    char *error, size_t size);
bool lco_validate_no_phis(const struct lco_program *program,
                          char *error, size_t size);
bool lco_validate_check_domains(const struct lco_program *program,
                                char *error, size_t size);
bool lco_validate_lowered_operands(const struct lco_program *program,
                                   char *error, size_t size);
bool lco_validate_spill_waits(const struct lco_program *program,
                              char *error, size_t size);

/* True for a row with no memory access, no side effect and no control flow:
 * what a wait - or a load being hoisted past it - may cross. */
bool lco_format_is_wait_transparent(enum lco_format format);

bool lco_verify_hazard_waits(struct lco_program *program, char *error,
                             size_t error_size);

/* Emit one entry mask setup into a block builder.  lco_emit_entry_setup() is
 * the wrapper both producers use: it pays the debt a program records in
 * program->entry_mask_pending and puts the setup at the top of the entry
 * block (lco_select_program, then the compile pipeline before validation). */
bool lco_emit_entry_mask(struct lco_program *program, struct lco_block *block,
                         struct lco_builder *builder, char *error,
                         size_t error_size);
bool lco_emit_entry_setup(struct lco_program *program, char *error,
                          size_t error_size);

/* Whether the phi-web pass runs.  Opt-in; only the exact value "0" keeps it
 * off (see the note at the definition: the pass has no candidate on selector
 * output). */
bool lco_phi_web_enabled(void);

/* Re-assemble parked members into one contiguous group.
 *
 * The wide consumers on this ISA (the 64-bit pairs, the wide buffer loads and
 * stores) read their operands as one aligned window, so a value the spill parked
 * member by member has to be put back together before such a read.  The
 * allocator places a group pseudo's definitions consecutively - that is what the
 * p_parallelcopyN family exists for - so the assembly goes through one of those
 * rather than through N separate copies, which the allocator would be free to
 * spread out.  \p values holds \p count members in order; the assembled
 * definitions are written to \p group and the inserted pseudo is returned. */
struct lco_instr *lco_ir_spill_assemble_group(struct lco_program *program,
                                              struct lco_block *block, size_t at,
                                              struct lco_index gate,
                                              const struct lco_index *values,
                                              unsigned count,
                                              struct lco_index *group);

#endif
