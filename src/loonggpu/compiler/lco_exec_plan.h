/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_EXEC_PLAN_H
#define LCO_EXEC_PLAN_H

#include "compiler/nir/nir.h"
#include "lco_error.h"
#include "lco_ir.h"

struct lco_divergent_loop_entry {
   nir_loop *loop;
   nir_if *nif;
   nir_block *preheader;
   nir_block *branch;
   nir_block *break_block;
   nir_block *continue_block;
   nir_block *exit_block;
   /* Per-lane exit results updated by successive visits to the break edge. */
   struct lco_index *exit_words;
   size_t exit_word_count;
   bool snapshot_at_header;
   bool branch_to_break;
   bool break_on_true;
   struct lco_index parent_source;
   struct lco_index restore_mask;
   struct lco_index pending_mask;
   struct lco_index break_mask;
   struct lco_index continue_mask;
};

/* Each block may bind one owner per loop role. */
enum lco_divloop_role {
   LCO_DIVLOOP_ROLE_PREHEADER = 0,
   LCO_DIVLOOP_ROLE_BRANCH,
   LCO_DIVLOOP_ROLE_BREAK,
   LCO_DIVLOOP_ROLE_CONTINUE,
   LCO_DIVLOOP_ROLE_EXIT,
   LCO_DIVLOOP_ROLE_HEADER,
   LCO_DIVLOOP_ROLE_CONTINUE_JOIN,
   LCO_DIVLOOP_ROLE_COUNT,
};

/* An ordinary WQM loop exits with the enclosing region from its preheader.
 * Consecutive loops can use the same block as an exit and a preheader. */
struct lco_wqm_loop_block {
   struct lco_wqm_loop_block *exit;
   bool restores_parent;
   struct lco_index parent;
};

struct lco_divergent_loop_plan {
   nir_block **masked_exits;
   struct lco_wqm_loop_block *wqm_blocks;
   struct lco_divergent_loop_entry *entries;
   unsigned count;
   unsigned block_count;
   struct lco_divergent_loop_entry *(*roles)[LCO_DIVLOOP_ROLE_COUNT];
};

/* The region that owns p role on p block, or NULL. */
struct lco_divergent_loop_entry *lco_divloop_role(
   const struct lco_divergent_loop_plan *plan, size_t block,
   enum lco_divloop_role role);
/* Bind p entry to p role on p block; false when that role already has an
 * owner.  The loop planner skips a region whose
 * role is taken (it does not reject the program). */
bool lco_divloop_claim(struct lco_divergent_loop_plan *plan, size_t block,
                       enum lco_divloop_role role,
                       struct lco_divergent_loop_entry *entry);
/* The plan entry that owns p loop, or NULL when the loop plan does not own it.
 * The divergent-if planner needs this to decide whether a per-lane break can
 * narrow the loop's pending mask (P4) or has to keep the old wave-wide exit. */
struct lco_divergent_loop_entry *lco_divloop_for_loop(
   const struct lco_divergent_loop_plan *plan, const nir_loop *loop);

enum lco_status
lco_early_exit_phi_sources(nir_phi_instr *phi, nir_block *break_pred,
                           const nir_src **taken, const nir_src **other,
                           char *error, size_t error_size);

struct lco_exit_phi {
   nir_phi_instr *phi;
   const nir_src *taken, *other;
};

struct lco_divergent_if_entry {
   struct lco_exit_phi *exit_phis;
   unsigned exit_phi_count;
   nir_if *nif;
   nir_block *header;
   nir_block *then_entry;
   nir_block *then_exit;
   nir_block *else_entry;
   nir_block *merge;
   /* Tail-of-loop per-lane divergent break ("if (match) break;" as the whole
    * then arm).  No lane leaves the loop early: the header accumulates the
    * matching lanes in found_mask, the arm falls through to the else entry,
    * the loop exits once through its uniform terminator, and exit_block
    * materialises its phis per lane from found_mask. */
   bool early_exit;
   /* The else arm breaks and the empty then arm continues. */
   bool mirror;
   nir_block *exit_block;
   nir_block *preheader;
   struct lco_index found_mask;
   /* Scratch for the per-iteration flag update; found_mask itself is updated
    * through p_copy so the IR keeps a single SSA definition per instruction
    * while still accumulating across loop iterations. */
   struct lco_index flag_tmp;
   struct lco_index restore_mask;
   struct lco_index parent_mask;
   /* The value region_mask named *before* this region installed its
    * masks, i.e. the mask of the enclosing region.  The merge restores p0 from
    * restore_mask, a copy of exactly this value, so the tracked mask has to go
    * back to it as well: parent_mask is defined at the region head, and a point
    * that the region's head does not dominate (the loop-exit edge of a
    * non-divergent loop that contains the if) cannot name it.  Recorded because
    * the head overwrites region_mask with parent_mask and the pre-region value
    * is gone from the program under that name by the time the merge is
    * selected. */
   struct lco_index parent_source;
   struct lco_index then_mask;
   struct lco_index else_mask;
   struct lco_index merge_mask;
   /* Loop membership after a per-lane break nested inside either arm. */
   struct lco_index surviving_lanes;
   /* The loop plan owns this break. Its edge publishes the exit phis and
    * removes the matching lanes from pending_mask. The other arm runs the
    * rest of the iteration. */
   const struct lco_divergent_loop_entry *break_loop;
   /* Both incoming edges of an exact break join carry this loop membership. */
   struct lco_index continuing_members;
};

struct lco_divergent_loop_plan;
struct lco_divergent_if_plan;
/* P3-3: which shape tables a selected program populated (LCO_SHAPE_CENSUS=1).
 * Declared here because the census reads both plans. */
struct lco_branch_plan {
   nir_if *condition;
   nir_block *taken, *otherwise;
   struct lco_divergent_loop_entry *loop;
   struct lco_divergent_if_entry *fork;
   bool masked_exit, break_on_true;
};

bool lco_plan_branch(const struct lco_divergent_loop_plan *loops, const struct lco_divergent_if_plan *ifs,
                     nir_block *block, struct lco_branch_plan *edge);

enum lco_status lco_exec_plan_build(struct lco_divergent_loop_plan *loops, struct lco_divergent_if_plan *ifs,
                                    nir_shader *nir, nir_function_impl *impl, struct lco_program *program,
                                    char *error, size_t error_size);

void lco_divergent_shape_census(const struct lco_divergent_if_plan *ifs,
                                const struct lco_divergent_loop_plan *loops);

/* Different regions may occupy different roles on the same block. */
enum lco_divif_role {
   LCO_DIVIF_ROLE_HEADER = 0,
   LCO_DIVIF_ROLE_THEN_ENTRY,
   LCO_DIVIF_ROLE_THEN_EXIT,
   LCO_DIVIF_ROLE_ELSE_ENTRY,
   LCO_DIVIF_ROLE_MERGE,
   LCO_DIVIF_ROLE_EXIT,
   LCO_DIVIF_ROLE_PREHEADER,
   LCO_DIVIF_ROLE_COUNT,
};

struct lco_divergent_if_plan {
   struct lco_divergent_if_entry *entries;
   unsigned count;
   unsigned block_count;
   struct lco_divergent_if_entry *(*roles)[LCO_DIVIF_ROLE_COUNT];
   /* Why the plan was rejected, for the compile error: which block a previous
    * region already owns and which region that is.  Empty on success. */
   char conflict[192];
};

/* The region that owns p role on p block, or NULL. */
bool lco_exec_phi_is_per_lane(const struct lco_divergent_if_plan *ifs,
                              const struct lco_divergent_loop_plan *loops, const nir_block *block);

const struct lco_divergent_if_entry *
lco_exec_phi_partition(const struct lco_divergent_if_plan *ifs, const struct lco_program *program,
                       const nir_block *block, unsigned edge_count);

struct lco_divergent_if_entry *lco_divif_role(
   const struct lco_divergent_if_plan *plan, size_t block,
   enum lco_divif_role role);
/* Bind p entry to p role on p block.  False when the role already has an
 * owner or the block or role is out of bounds. */
bool lco_divif_claim(struct lco_divergent_if_plan *plan, size_t block,
                     enum lco_divif_role role,
                     struct lco_divergent_if_entry *entry);

/* LCO_ERROR_OUT_OF_MEMORY when the plan's index tables cannot be allocated,
 * LCO_ERROR_UNSUPPORTED when two divergent ifs claim the same block (a shape
 * the planner cannot represent - the caller must not report it as OOM). */
enum lco_status
lco_divergent_if_plan_build(struct lco_divergent_if_plan *plan,
                            nir_shader *nir, nir_function_impl *impl,
                            struct lco_program *program,
                            const struct lco_divergent_loop_plan *loops);


void
lco_divergent_if_plan_finish(struct lco_divergent_if_plan *plan);


enum lco_status
lco_divergent_loop_plan_build(struct lco_divergent_loop_plan *plan,
                              nir_shader *nir, nir_function_impl *impl,
                              struct lco_program *program);


void
lco_divergent_loop_plan_finish(struct lco_divergent_loop_plan *plan);


/* A deferred exit materialises phi values at the loop exit. Every other
 * jump transfers its phi inputs on the outgoing edge before lowering. */
struct lco_loop_jump {
   nir_block *target;
   bool deferred_exit;
   bool exit_when_empty;
   const struct lco_divergent_loop_entry *loop;
   struct lco_divergent_if_entry *split;
};

enum lco_status
lco_plan_loop_jump(const struct lco_divergent_if_plan *ifs,
                   const struct lco_divergent_loop_plan *loops,
                   nir_block *block, nir_jump_type type,
                   struct lco_loop_jump *jump);

struct lco_index
lco_plan_break_members(struct lco_divergent_if_plan *plan,
                       const struct lco_loop_jump *jump, struct lco_index active,
                       const struct lco_program *program);

#endif
