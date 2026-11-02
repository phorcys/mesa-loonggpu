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

/* LDS layout for the IR scratch spill (see lco_spill.c).  Returns false
 * when the region does not fit the driver's 16 KiB shared-memory limit or the
 * request is meaningless; base/bytes are optional outputs. */
bool lco_ir_spill_lds_layout(unsigned shared_bytes, unsigned slots,
                             unsigned local_size, unsigned *base,
                             unsigned *bytes);
/* What one invocation may park in the vertex scratch buffer.  The driver
 * allocates invocation_count * this, so the cap keeps one draw's allocation
 * bounded (4 KiB per invocation is 4 MiB for a million-vertex draw). */
#define LCO_SCRATCH_MAX_BYTES 4096u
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
/* Dominator-scoped structural value numbering.  The key is built from value
 * numbers, which change with every definition, so two expressions whose source
 * was redefined in between never compare equal.  Folds an expression into the
 * representative the dominator computed; the now-dead instructions are left to
 * DCE. */
bool lco_vn_program(struct lco_program *program);
/* Phi coalescing: a selected phi whose every incoming edge copies the
 * same value is an alias for that value, so the copies are dropped and the
 * uses rewritten.  Loop headers are left alone (their back edge means the
 * *previous* iteration's value, not the preheader's). */
bool lco_phi_coalesce_program(struct lco_program *program);
/* Rewrite every phi into one copy per predecessor edge.  Run right after
 * selection: no pass below may see a phi. */
bool lco_lower_phis_program(struct lco_program *program);
/* v_select_b32(0xffffffff, 0, mask) whose only use is "data != 0" is the mask
 * itself, and nested ifs are built out of exactly that round trip. */
bool lco_fold_lane_mask_round_trip_program(struct lco_program *program);

/* The descriptor fetches all read the driver-built resource root, which no
 * shader store can write; two of them are one value (lco_abi.h). */
bool lco_cse_pure_loads(struct lco_program *program);
/* Every read of a temporary has a definition that dominates it (or precedes it
 * in the same block): the de-SSA form of the property SSA provides.  A
 * loop-carried value without a phi fails it. */
bool lco_validate_dominance(const struct lco_program *program, char *error,
                           size_t error_size);
/* The same pass with the live ranges the pipeline already built: a fold
 * that reuses a representative which is still live past the use adds no
 * live range, so it is taken even at a distance. */
struct lco_live_ranges;
bool lco_vn_program_with_liveness(struct lco_program *program,
                                 const struct lco_live_ranges *ranges);
bool lco_dce_program(struct lco_program *program);
/* CFG-liveness dead-code elimination, the default.  The linear-approximation
 * lco_dce_program() remains behind LCO_LEGACY_DCE; same contract. */
bool lco_dce_liveness_program(struct lco_program *program);
bool lco_program_indices_are_valid(const struct lco_program *program);
enum lco_status lco_schedule_program(struct lco_program *program);
bool lco_hoist_loop_loads(struct lco_program *program);
bool lco_layout_program(struct lco_program *program, char *error,
                        size_t error_size);
/* SSA destruction: turn p_copy / p_parallelcopyN into real moves.  Runs
 * after register allocation, before the remaining pseudo lowering. */
bool lco_eliminate_ssa(struct lco_program *program, char *error,
                       size_t error_size);
bool lco_lower_program(struct lco_program *program, char *error,
                       size_t error_size);
bool lco_program_mark_uniform(struct lco_program *program);
/* True when the format is a lane ALU row (no memory side effects). */
bool lco_format_is_lane_alu(enum lco_format format);

/* Wait placement: move a memory check down over independent lane-ALU work,
 * drop a check an earlier one already satisfied, and narrow it to the pending
 * classes.  On by default; LCO_LEGACY_CHECKS restores the full-domain check. */
bool lco_defer_checks(struct lco_program *program);

/* The same placement run on the final code: insert what the register reuse
 * needs and move waits toward their readers, but never delete one. */
bool lco_defer_checks_repair(struct lco_program *program);

/* Per-pass postconditions: the property a pass promises about the program it
 * leaves behind, as opposed to the generic "the IR is well formed" check every
 * boundary already gets.  An unknown pass name has no contract and passes. */
/* The per-block instruction multiset, order-independent: the runner snapshots
 * it around a pass that is only allowed to reorder ("schedule",
 * "schedule-post-ra") and reports a difference as a compiler bug. */
uint64_t lco_pass_instruction_multiset(const struct lco_program *program);

/* The contract table: every pass in the pipeline has an entry saying what it
 * guarantees, or why it guarantees nothing machine-checkable. */
struct lco_contract;
const struct lco_contract *lco_pass_contract_for(const char *pass);
size_t lco_pass_contract_count(void);
const char *lco_pass_contract_name(size_t index);
const char *lco_pass_contract_note(const char *pass);

bool lco_pass_postcondition(const char *pass, const struct lco_program *program,
                            char *error, size_t error_size);
/* True for a row with no memory access, no side effect and no control flow:
 * what a wait - or a load being hoisted past it - may cross. */
bool lco_format_is_wait_transparent(enum lco_format format);

void lco_format_memory_access(enum lco_format format, bool *reads,
                             bool *writes);

bool lco_verify_hazard_waits(struct lco_program *program, char *error,
                             size_t error_size);

/* Fold the int64 carry chain into one v_addc_u32 (LCO_ADDC_GATE).  Returns
 * whether the program changed; the pipeline entry only reports success. */
bool lco_lower_carry_gate(struct lco_program *program);

/* Own the helper-lane (exec/WQM) mask setup.  The pass normalizes the entry
 * pair selection installed and owns the rest of the mask discipline. */
bool lco_insert_exec_mask(struct lco_program *program, char *error,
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

/* Read-only exec-mask facts.  A pass asks these instead of hand-scanning
 * operands for LCO_REG_LANE_MASK; nothing here mutates the IR.
 * lco_instr_writes_lane_mask() also reports the hardware mask clobbers the IR
 * cannot name (the generated lane_mask_clobber column), so it answers "does
 * this instruction disturb the mask", not only "does it define a mask
 * temporary". */
bool lco_instr_reads_lane_mask(const struct lco_instr *instr);
bool lco_instr_writes_lane_mask(const struct lco_instr *instr);

#endif
