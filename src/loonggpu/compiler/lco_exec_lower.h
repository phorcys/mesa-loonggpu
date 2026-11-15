/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_EXEC_LOWER_H
#define LCO_EXEC_LOWER_H

#include "lco_builder.h"

struct lco_index lco_lower_entry_members(struct lco_program *program, bool uses_demote);

bool lco_lower_geometry_entry(struct lco_builder *builder, struct lco_index retired, struct lco_index *region);

struct lco_loop_jump;
struct lco_divergent_if_plan;

/* Publish the planned edge after its phi copies have captured the outgoing lanes. */
bool lco_lower_loop_jump(struct lco_builder *builder, struct lco_divergent_if_plan *ifs,
                         const struct lco_loop_jump *edge, struct lco_index *region,
                         const struct lco_block *exit);

bool lco_lower_branch_pair(struct lco_builder *builder, struct lco_index condition,
                           const struct lco_block *taken, const struct lco_block *otherwise);

bool lco_lower_uniform_branch(struct lco_builder *builder, struct lco_index condition, bool uniform,
                              const struct lco_block *taken, const struct lco_block *otherwise);

bool
lco_lower_masked_loop_branch(struct lco_builder *builder, struct lco_index condition,
                             bool break_on_true, const struct lco_block *continuing, const struct lco_block *breaking);

/* Complete a break edge after all selected blocks have their terminators. */
bool
lco_lower_loop_dispatch(struct lco_builder *builder,
                        const struct lco_block *continuing, const struct lco_block *exit,
                        struct lco_index pending);

struct lco_divergent_loop_plan;
struct lco_divergent_loop_entry;
bool lco_lower_loop_preheader(struct lco_builder *builder, struct lco_divergent_loop_plan *loops,
                              unsigned block, struct lco_index region);
bool lco_lower_loop_exit(struct lco_builder *builder, const struct lco_divergent_loop_plan *loops,
                         unsigned block, struct lco_index *region);
bool lco_lower_loop_condition(struct lco_builder *builder, struct lco_divergent_loop_entry *loop,
                              struct lco_index *region, struct lco_index predicate,
                              const struct lco_block *breaking);
/* Exit phis observe entry membership before a backedge installs its header lanes. */
bool lco_lower_block_entry(struct lco_builder *builder, const struct lco_divergent_loop_plan *loops,
                           const struct lco_divergent_if_plan *ifs, unsigned block, struct lco_index *region);
bool lco_lower_loop_header(struct lco_builder *builder, const struct lco_divergent_loop_plan *loops,
                           unsigned block, struct lco_index *region);

struct lco_divergent_if_entry;

bool lco_lower_if_fork(struct lco_builder *builder, struct lco_divergent_if_entry *region,
                       struct lco_index *members, struct lco_index predicate,
                       const struct lco_block *then_block, const struct lco_block *else_block);
bool lco_lower_else_dispatch(struct lco_builder *builder, const struct lco_divergent_if_entry *region,
                             const struct lco_block *otherwise, const struct lco_block *merge,
                             bool has_phi_copies);
struct nir_block;

bool lco_lower_restore_exact(struct lco_builder *builder, struct lco_index region);

bool lco_lower_restrict_members(struct lco_builder *builder, struct lco_index members,
                                struct lco_index *saved);

/* Temporarily restrict a WQM operation to surviving invocations in its region. */
bool lco_lower_begin_exact(struct lco_builder *builder, struct lco_index region,
                           struct lco_index *saved);
bool lco_lower_restore_members(struct lco_builder *builder, struct lco_index saved);
bool lco_lower_helper_mask(struct lco_builder *builder, struct lco_index region,
                           struct lco_index *helper);
bool lco_lower_demote(struct lco_builder *builder, struct lco_index region,
                      struct lco_index condition);

/* An undefined condition terminates every exact lane in the region. */
bool lco_lower_terminate(struct lco_builder *builder, const struct lco_divergent_loop_plan *loops,
                         const struct nir_block *block, struct lco_index region, struct lco_index condition);

#endif
