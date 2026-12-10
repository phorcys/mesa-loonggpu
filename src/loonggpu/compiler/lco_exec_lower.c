/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_exec_lower.h"
#include "lco_liveness.h"
#include "lco_exec_plan.h"

/* Freeze the launch mask before any region installs a new one. The capture
 * instruction is inserted at the start of the entry block once CFG construction
 * finishes. Sealing then names the reaching exact and helper masks separately. */
struct lco_index
lco_lower_entry_members(struct lco_program *program, bool uses_demote)
{
   program->entry_exec = lco_temp(program, LCO_REG_SGPR);
   if (program->uses_wqm || program->uses_discard) {
      program->saved_exec = program->entry_exec;
      if (program->uses_discard || uses_demote)
         program->selection_coverage = program->saved_exec;
   }
   program->selection_exec = lco_temp(program, LCO_REG_LANE_MASK);
   program->entry_mask_pending = true;
   return program->entry_exec;
}

/* A GS entry guard retires lanes for the whole body. Every later region
 * restore must inherit this restriction, including a divergent loop exit. */
bool
lco_lower_geometry_entry(struct lco_builder *builder, struct lco_index retired, struct lco_index *region)
{
   struct lco_program *program = builder->program;
   const struct lco_index exec = program->selection_exec;
   const struct lco_index members = lco_temp(program, LCO_REG_SGPR);
   if (!lco_build_s_andn2_b32(builder, exec, exec, retired) ||
       !lco_build_s_andn2_b32(builder, members, *region, retired))
      return false;
   *region = program->gs_body_exec = members;
   return true;
}

bool
lco_lower_loop_jump(struct lco_builder *builder, struct lco_divergent_if_plan *ifs,
                    const struct lco_loop_jump *edge, struct lco_index *region,
                    const struct lco_block *exit)
{
   struct lco_index target = lco_constant(exit->index);
   if (!edge->loop)
      return lco_build_b(builder, target) != NULL;

   struct lco_index members = edge->loop->pending_mask;
   struct lco_index surviving = lco_plan_break_members(ifs, edge, *region, builder->program);
   if (surviving.kind == LCO_INDEX_UNDEF) {
      surviving = lco_temp(builder->program, LCO_REG_SGPR);
      if (!lco_build_s_andn2_b32(builder, surviving, members, *region))
         return false;
   }
   if (!lco_build_p_copy(builder, members, surviving))
      return false;

   *region = members;
   if (!edge->exit_when_empty)
      return lco_build_b(builder, target) != NULL;
   return lco_build_czb(builder, members, target) != NULL;
}

/* Preserve both logical successors when selection appends a stage-specific
 * block beyond the original NIR layout. */
bool
lco_lower_branch_pair(struct lco_builder *builder, struct lco_index condition,
                      const struct lco_block *taken, const struct lco_block *otherwise)
{
   unsigned next = builder->block->index + 1;
   if (next == taken->index)
      return lco_build_czb(builder, condition, lco_constant(otherwise->index)) != NULL;
   if (next == otherwise->index)
      return lco_build_cb(builder, condition, lco_constant(taken->index)) != NULL;
   if (next != builder->program->block_count) {
      builder->error = LCO_BUILDER_INVALID_IR;
      return false;
   }
   struct lco_block *fallthrough = lco_program_create_block(builder->program);
   if (!fallthrough) {
      builder->error = LCO_BUILDER_OUT_OF_MEMORY;
      return false;
   }
   if (!lco_build_cb(builder, condition, lco_constant(taken->index)))
      return false;
   *builder = lco_builder_init(builder->program, fallthrough);
   return lco_build_b(builder, lco_constant(otherwise->index)) != NULL;
}

/* A uniform vector boolean can be read from any active lane. Scalar and SCC
 * conditions already carry a wave result. A uniform mask can be tested directly. */
bool
lco_lower_uniform_branch(struct lco_builder *builder, struct lco_index condition, bool uniform,
                         const struct lco_block *taken, const struct lco_block *otherwise)
{
   if (condition.reg_class == LCO_REG_VGPR && uniform) {
      struct lco_index scalar = lco_temp(builder->program, LCO_REG_SGPR);
      if (!lco_build_v_firstv2s_b32(builder, scalar, condition))
         return false;
      condition = scalar;
   } else if (condition.reg_class != LCO_REG_SGPR && condition.reg_class != LCO_REG_SCC &&
              !(condition.reg_class == LCO_REG_LANE_MASK && uniform)) {
      return false;
   }
   return lco_lower_branch_pair(builder, condition, taken, otherwise);
}

bool
lco_lower_masked_loop_branch(struct lco_builder *builder, struct lco_index condition,
                             bool break_on_true, const struct lco_block *continuing, const struct lco_block *breaking)
{
   struct lco_index live = builder->program->selection_exec;
   struct lco_index running = lco_temp(builder->program, LCO_REG_LANE_MASK);
   if (break_on_true) {
      if (!lco_build_s_andn2_b32(builder, running, live, condition))
         return false;
   } else if (!lco_build_s_and_b32(builder, running, live, condition)) {
      return false;
   }
   return lco_lower_branch_pair(builder, running, continuing, breaking);
}

bool
lco_lower_loop_dispatch(struct lco_builder *builder,
                        const struct lco_block *continuing, const struct lco_block *exit,
                        struct lco_index pending)
{
   struct lco_program *program = builder->program;
   struct lco_block *breaking = builder->block;
   size_t end = breaking->instruction_count;
   struct lco_instr *branch = end ? breaking->instructions[end - 1] : NULL;
   if (!branch || branch->opcode != LCO_OPCODE_B || branch->num_srcs != 1 ||
       branch->srcs[0].kind != LCO_INDEX_CONSTANT || branch->srcs[0].value != exit->index) {
      builder->error = LCO_BUILDER_INVALID_IR;
      return false;
   }

   const unsigned next = breaking->index + 1;
   const bool exit_follows = exit->index == next;
   if (!exit_follows && continuing->index != next) {
      /* Only the break arm may fall through to this new edge block. Explicit
       * branches to the old successor still go there after insertion. */
      struct lco_block *edge = lco_program_insert_block_at(program, next);
      if (!edge) {
         builder->error = LCO_BUILDER_OUT_OF_MEMORY;
         return false;
      }
      struct lco_builder edge_builder = lco_builder_init(program, edge);
      if (!lco_build_b(&edge_builder, lco_constant(continuing->index))) {
         builder->error = edge_builder.error;
         return false;
      }
   }

   branch->opcode = exit_follows ? LCO_OPCODE_CB : LCO_OPCODE_CZB;
   lco_instr_set_src(branch, 0, pending);
   lco_instr_set_src(branch, 1, lco_constant(exit_follows ? continuing->index : exit->index));
   lco_program_invalidate_live_ranges(program);
   return true;
}

bool
lco_lower_restore_exact(struct lco_builder *builder, struct lco_index region)
{
   struct lco_program *program = builder->program;
   if (!program->uses_wqm || program->wqm_restored)
      return true;
   if (!lco_build_s_and_b32(builder, program->selection_exec, region, program->saved_exec))
      return false;
   program->wqm_restored = true;
   return true;
}

bool
lco_lower_restrict_members(struct lco_builder *builder, struct lco_index members, struct lco_index *saved)
{
   struct lco_index exec = builder->program->selection_exec;
   *saved = lco_temp(builder->program, LCO_REG_SGPR);
   return lco_build_s_mov_b32(builder, *saved, exec) &&
          lco_build_s_and_b32(builder, exec, exec, members);
}

bool
lco_lower_begin_exact(struct lco_builder *builder, struct lco_index region, struct lco_index *saved)
{
   struct lco_program *program = builder->program;
   struct lco_index exec = program->selection_exec;
   return lco_lower_restrict_members(builder, region, saved) &&
          lco_build_s_and_b32(builder, exec, exec, program->saved_exec);
}

bool
lco_lower_restore_members(struct lco_builder *builder, struct lco_index saved)
{
   return lco_build_s_mov_b32(builder, builder->program->selection_exec, saved) != NULL;
}

bool
lco_lower_helper_mask(struct lco_builder *builder, struct lco_index region, struct lco_index *helper)
{
   struct lco_program *program = builder->program;
   struct lco_index active = lco_temp(program, LCO_REG_LANE_MASK);
   *helper = lco_temp(program, LCO_REG_LANE_MASK);
   return lco_build_s_and_b32(builder, active, region, program->saved_exec) &&
          lco_build_s_andn2_b32(builder, *helper, program->selection_exec, active);
}

static bool
region_condition(struct lco_builder *builder, struct lco_index region, struct lco_index condition,
                 struct lco_index *members)
{
   if (condition.kind == LCO_INDEX_UNDEF) {
      *members = region;
      return true;
   }
   *members = lco_temp(builder->program, LCO_REG_LANE_MASK);
   return lco_build_s_and_b32(builder, *members, region, condition) != NULL;
}

bool
lco_lower_demote(struct lco_builder *builder, struct lco_index region, struct lco_index condition)
{
   struct lco_program *program = builder->program;
   struct lco_index demoted;
   /* Demoted lanes continue helper computation under the current WQM gate. */
   if (!region_condition(builder, region, condition, &demoted) ||
       !lco_build_s_andn2_b32(builder, program->saved_exec, program->saved_exec, demoted))
      return false;
   program->wqm_restored = false;
   program->uses_discard = true;
   return true;
}

static bool
same_mask(struct lco_index a, struct lco_index b)
{
   return a.kind == b.kind && a.reg_class == b.reg_class && a.value == b.value;
}

bool
lco_lower_terminate(struct lco_builder *builder, const struct lco_divergent_loop_plan *loops,
                    const nir_block *block, struct lco_index region, struct lco_index condition)
{
   struct lco_program *program = builder->program;
   const struct lco_index exec = program->selection_exec;
   const struct lco_index coverage = program->saved_exec;
   const bool conditional = condition.kind != LCO_INDEX_UNDEF;

   if (block->cf_node.parent->type == nir_cf_node_function && same_mask(region, coverage)) {
      struct lco_instr *update = conditional
         ? lco_build_s_andn2_b32(builder, coverage, coverage, condition)
         : lco_build_s_mov_imm_b32(builder, coverage, lco_constant(0));
      if (!update || !lco_build_s_mov_b32(builder, exec, coverage))
         return false;
      program->wqm_restored = true;
   } else {
      if (!lco_lower_restore_exact(builder, region))
         return false;
      struct lco_index killed;
      if (!region_condition(builder, region, condition, &killed))
         return false;

      /* Retired lanes leave every enclosing loop. Preserve the killed set if
       * it aliases a pending mask that is about to be overwritten. */
      for (nir_cf_node *node = block->cf_node.parent; node; node = node->parent) {
         if (node->type != nir_cf_node_loop)
            continue;
         const struct lco_divergent_loop_entry *loop = lco_divloop_for_loop(loops, nir_cf_node_as_loop(node));
         if (!loop)
            continue;
         if (same_mask(killed, loop->pending_mask)) {
            struct lco_index saved = lco_temp(program, LCO_REG_SGPR);
            if (!lco_build_s_mov_b32(builder, saved, killed))
               return false;
            killed = saved;
         }
         struct lco_index remaining = lco_temp(program, LCO_REG_LANE_MASK);
         if (!lco_build_s_andn2_b32(builder, remaining, loop->pending_mask, killed) ||
             !lco_build_p_copy(builder, loop->pending_mask, remaining))
            return false;
      }
      if (!lco_build_s_andn2_b32(builder, coverage, coverage, killed))
         return false;
      if (!(conditional ? lco_build_s_andn2_b32(builder, exec, exec, killed)
                        : lco_build_s_mov_imm_b32(builder, exec, lco_constant(0))))
         return false;
   }
   program->uses_discard = true;
   return true;
}

static bool
lco_lower_region_mask(struct lco_builder *builder, struct lco_index region)
{
   struct lco_program *program = builder->program;
   if (program->uses_discard && !program->uses_wqm)
      return lco_build_s_and_b32(builder, program->selection_exec, region, program->saved_exec) != NULL;
   return lco_build_s_mov_b32(builder, program->selection_exec, region) != NULL;
}

static bool
install_execution_lanes(struct lco_builder *builder, struct lco_index mask)
{
   struct lco_program *program = builder->program;
   if (!program->uses_wqm)
      return lco_lower_region_mask(builder, mask);
   program->wqm_restored = false;
   return lco_build_s_wqm_b32(builder, program->selection_exec, mask) != NULL;
}

static bool
lco_lower_arm_mask(struct lco_builder *builder, struct lco_index *members, struct lco_index mask)
{
   *members = mask;
   return install_execution_lanes(builder, mask);
}

bool
lco_lower_if_fork(struct lco_builder *builder, struct lco_divergent_if_entry *region,
                  struct lco_index *members, struct lco_index predicate,
                  const struct lco_block *then_block, const struct lco_block *else_block)
{
   struct lco_program *program = builder->program;
   region->parent_source = *members;
   const bool exact = !program->uses_wqm && !program->uses_discard;
   const bool entry = members->kind == LCO_INDEX_TEMP && members->value == program->entry_exec.value;
   if (exact && !region->early_exit && (entry || region->break_loop)) {
      region->parent_mask = region->restore_mask = *members;
   } else {
      if (exact)
         region->restore_mask = region->parent_mask;
      if (!program->uses_wqm && (exact || !region->early_exit) &&
          !lco_build_s_mov_b32(builder, region->restore_mask, *members))
         return false;
      if (!exact && !lco_build_s_and_b32(builder, region->parent_mask, *members, program->saved_exec))
         return false;
   }
   if (!lco_build_s_and_b32(builder, region->then_mask, region->parent_mask, predicate))
      return false;
   if ((!region->early_exit || region->mirror) &&
       !lco_build_s_andn2_b32(builder, region->else_mask, region->parent_mask, predicate))
      return false;

   /* Deferred breaks keep all members executing until the uniform exit. */
   if (!region->early_exit)
      return install_execution_lanes(builder, region->then_mask) &&
             lco_lower_branch_pair(builder, region->then_mask, then_block, else_block);
   struct lco_index breaking = region->mirror ? region->else_mask : region->then_mask;
   return lco_lower_arm_mask(builder, members, region->parent_mask) &&
          lco_build_s_or_b32(builder, region->flag_tmp, region->found_mask, breaking) &&
          lco_build_p_copy(builder, region->found_mask, region->flag_tmp);
}

/* Enter the serialized else arm only when it has members. An adjacent empty
 * arm with no outgoing phi copies needs no guard. */
bool
lco_lower_else_dispatch(struct lco_builder *builder, const struct lco_divergent_if_entry *region,
                        const struct lco_block *otherwise, const struct lco_block *merge,
                        bool has_phi_copies)
{
   if (builder->block->index + 1 == otherwise->index && !region->early_exit &&
       !region->break_loop && !has_phi_copies && nir_cf_list_is_empty_block(&region->nif->else_list))
      return true;
   return lco_lower_branch_pair(builder, region->else_mask, otherwise, merge);
}

static bool
lco_lower_if_join(struct lco_builder *builder, const struct lco_divergent_if_entry *region,
                  struct lco_index *members)
{
   if (region->break_loop) {
      if (region->mirror)
         return lco_lower_arm_mask(builder, members, region->then_mask);
      *members = region->else_mask;
      return true;
   }
   struct lco_index surviving = region->surviving_lanes;
   if (surviving.kind != LCO_INDEX_UNDEF) {
      if (!same_mask(region->parent_source, surviving)) {
         if (!lco_build_s_and_b32(builder, region->merge_mask, region->parent_mask, surviving))
            return false;
         surviving = region->merge_mask;
      }
      return lco_lower_arm_mask(builder, members, surviving);
   }
   struct lco_program *program = builder->program;
   if (program->uses_wqm) {
      /* Only quads containing surviving lanes from this fork can consume
       * its results. Keep naming the enclosing region after restoring its
       * execution mask, since a surrounding uniform branch can bypass this
       * join. Exact consumers intersect that region with saved coverage. */
      if (!lco_build_s_and_b32(builder, region->merge_mask, region->parent_mask, program->saved_exec) ||
          !install_execution_lanes(builder, region->merge_mask))
         return false;
      *members = region->parent_source;
   } else {
      if (!lco_lower_region_mask(builder, region->restore_mask))
         return false;
      /* The original enclosing value dominates users outside this region. */
      *members = region->parent_source.kind == LCO_INDEX_UNDEF ? region->parent_mask : region->parent_source;
   }
   return true;
}

/* Termination removes lanes from both saved coverage and every enclosing
 * loop. A pending set initialized from exact coverage stays a subset. */
static bool
lco_loop_pending_is_exact(const struct lco_program *program, const struct lco_divergent_loop_entry *loop)
{
   return program->uses_discard && !program->uses_wqm &&
          loop->parent_source.kind == LCO_INDEX_TEMP && same_mask(loop->parent_source, program->saved_exec);
}

/* At loop entry LCSSA and scalarization have established the exit phis,
 * and the parent lane set is known. Continuing lanes may overwrite their
 * header snapshot next iteration. Retired lanes keep their last value. */
static bool
can_snapshot_loop_exit(const struct lco_program *program, const struct lco_divergent_loop_entry *loop)
{
   if (program->uses_wqm || (program->uses_discard && !lco_loop_pending_is_exact(program, loop)) ||
       loop->branch_to_break || loop->branch != nir_loop_first_block(loop->loop) ||
       nir_block_num_preds(loop->exit_block) != 1 ||
       loop->break_block->successors[0] != loop->exit_block || loop->break_block->successors[1])
      return false;
   nir_foreach_instr(instr, loop->break_block) {
      if (instr->type == nir_instr_type_jump)
         continue;
      if (instr->type != nir_instr_type_alu)
         return false;
      nir_op op = nir_instr_as_alu(instr)->op;
      if (op != nir_op_mov && !nir_op_is_vec(op))
         return false;
   }
   /* The loop plan owns the unique exit. Its phis are per-lane, including
    * uniform loop-carried values whose final iteration varies by lane. */
   nir_foreach_instr(instr, loop->exit_block) {
      if (instr->type != nir_instr_type_phi)
         continue;
      nir_phi_src *src = nir_phi_get_src_from_block(nir_instr_as_phi(instr), loop->break_block);
      nir_instr *def = nir_def_instr(nir_scalar_resolved(src->src.ssa, 0).def);
      if (def->type != nir_instr_type_phi || def->block != loop->branch)
         return false;
   }
   return true;
}

bool
lco_lower_loop_preheader(struct lco_builder *builder, struct lco_divergent_loop_plan *loops,
                         unsigned block, struct lco_index parent)
{
   if (loops->wqm_blocks && loops->wqm_blocks[block].exit)
      loops->wqm_blocks[block].exit->parent = parent;
   struct lco_divergent_loop_entry *loop = lco_divloop_role(loops, block, LCO_DIVLOOP_ROLE_PREHEADER);
   if (!loop)
      return true;
   /* A break may publish only a subset of the pending lanes, including
    * when the exit has a single NIR predecessor. */
   for (size_t i = 0; i < loop->exit_word_count; ++i)
      if (!lco_build_p_copy(builder, loop->exit_words[i], lco_constant(0)))
         return false;
   loop->parent_source = parent;
   loop->snapshot_at_header = can_snapshot_loop_exit(builder->program, loop);
   return lco_build_s_mov_b32(builder, loop->restore_mask, parent) &&
          lco_build_p_copy(builder, loop->pending_mask, parent);
}

bool
lco_lower_loop_exit(struct lco_builder *builder, const struct lco_divergent_loop_plan *loops,
                    unsigned block, struct lco_index *region)
{
   const struct lco_divergent_loop_entry *loop = lco_divloop_role(loops, block, LCO_DIVLOOP_ROLE_EXIT);
   if (loop) {
      if (!lco_lower_arm_mask(builder, region, loop->restore_mask))
         return false;
      /* The preheader copy may not dominate a later enclosing join. */
      *region = loop->parent_source;
   } else if (loops->wqm_blocks && loops->wqm_blocks[block].restores_parent) {
      *region = loops->wqm_blocks[block].parent;
      builder->program->wqm_restored = false;
   }
   return true;
}

static bool
lco_lower_loop_iteration(struct lco_builder *builder, const struct lco_divergent_loop_entry *loop,
                         struct lco_index *region, bool at_header)
{
   /* The forward edge can consume the current ballot directly. The back
    * edge enters the header with the accumulated pending membership. */
   struct lco_index members = !at_header && loop->continue_mask.kind == LCO_INDEX_TEMP ?
                              loop->continue_mask : loop->pending_mask;
   if (!lco_loop_pending_is_exact(builder->program, loop))
      return lco_lower_arm_mask(builder, region, members);
   *region = members;
   return lco_build_s_mov_b32(builder, builder->program->selection_exec, members) != NULL;
}

bool
lco_lower_loop_condition(struct lco_builder *builder, struct lco_divergent_loop_entry *loop,
                         struct lco_index *region, struct lco_index predicate,
                         const struct lco_block *breaking)
{
   struct lco_index finished = lco_temp(builder->program, LCO_REG_LANE_MASK);
   if (!(loop->break_on_true ? lco_build_s_and_b32(builder, finished, loop->pending_mask, predicate)
                             : lco_build_s_andn2_b32(builder, finished, loop->pending_mask, predicate)))
      return false;
   if (lco_loop_pending_is_exact(builder->program, loop)) {
      if (!lco_build_s_mov_b32(builder, builder->program->selection_exec, finished))
         return false;
   } else if (!lco_lower_region_mask(builder, finished)) {
      return false;
   }
   if (loop->branch_to_break && !lco_build_cb(builder, finished, lco_constant(breaking->index)))
      return false;
   loop->break_mask = *region = finished;
   return true;
}

bool
lco_lower_block_entry(struct lco_builder *builder, const struct lco_divergent_loop_plan *loops,
                      const struct lco_divergent_if_plan *ifs, unsigned block, struct lco_index *region)
{
   /* An arm can start at an enclosing loop's exit or continue edge. Resolve
    * loop membership before applying the local fork's partition. */
   if (!lco_lower_loop_exit(builder, loops, block, region))
      return false;
   const struct lco_divergent_loop_entry *continuing = lco_divloop_role(loops, block, LCO_DIVLOOP_ROLE_CONTINUE);
   if (!continuing)
      continuing = lco_divloop_role(loops, block, LCO_DIVLOOP_ROLE_CONTINUE_JOIN);
   if (continuing && !lco_lower_loop_iteration(builder, continuing, region, false))
      return false;

   const struct lco_divergent_loop_entry *breaking = lco_divloop_role(loops, block, LCO_DIVLOOP_ROLE_BREAK);
   if (breaking && breaking->branch_to_break) {
      if (!lco_lower_region_mask(builder, breaking->break_mask))
         return false;
      *region = breaking->break_mask;
   }

   const struct lco_divergent_if_entry *then_arm = lco_divif_role(ifs, block, LCO_DIVIF_ROLE_THEN_ENTRY);
   const struct lco_divergent_if_entry *else_arm = lco_divif_role(ifs, block, LCO_DIVIF_ROLE_ELSE_ENTRY);
   if (then_arm)
      *region = then_arm->early_exit ? then_arm->parent_mask : then_arm->then_mask;
   if (else_arm) {
      if (else_arm->early_exit)
         *region = else_arm->parent_mask;
      else if (!lco_lower_arm_mask(builder, region, else_arm->else_mask))
         return false;
   }
   const struct lco_divergent_if_entry *join = lco_divif_role(ifs, block, LCO_DIVIF_ROLE_MERGE);
   if (join && !lco_lower_if_join(builder, join, region))
      return false;
   const struct lco_divergent_if_entry *preheader = lco_divif_role(ifs, block, LCO_DIVIF_ROLE_PREHEADER);
   return !preheader || lco_build_s_mov_imm_b32(builder, preheader->found_mask, lco_constant(0));
}

bool
lco_lower_loop_header(struct lco_builder *builder, const struct lco_divergent_loop_plan *loops,
                      unsigned block, struct lco_index *region)
{
   const struct lco_divergent_loop_entry *header = lco_divloop_role(loops, block, LCO_DIVLOOP_ROLE_HEADER);
   return !header || lco_lower_loop_iteration(builder, header, region, true);
}
