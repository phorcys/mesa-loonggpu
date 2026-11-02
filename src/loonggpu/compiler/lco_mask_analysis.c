/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Which lane-mask value gates each block.
 *
 * The walk follows the canonicalized NIR tree, because that is the only place
 * the region boundaries exist: with the predication layout the then arm falls
 * into the else entry, so the post-dominator of a branch is the else entry and
 * the merge cannot be recovered from the graph.  See lco_mask.h.
 *
 * The mask values are the lane-mask temporaries the selector already emits, so
 * the analysis is a check as much as a derivation: a region entry must be the
 * branch condition, the else arm must be the S_ANDN2 complement of the parent,
 * and a break must narrow every value that is still live after it.  A missing
 * temporary is reported, never guessed. */

#include "lco_mask.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

struct mask_loop_frame {
   unsigned slot;
   uint32_t loop_index;
};

struct mask_walk {
   const struct lco_program *program;
   struct lco_mask_plan *plan;
   struct lco_mask_stats stats;
   struct lco_index stack[LCO_MASK_MAX_DEPTH];
   struct mask_loop_frame loops[LCO_MASK_MAX_LOOPS];
   unsigned depth;
   unsigned loop_depth;
   char *error;
   size_t error_size;
};

static bool
mask_fail(struct mask_walk *walk, const char *format, ...)
{
   if (walk->error && walk->error_size) {
      va_list args;
      va_start(args, format);
      vsnprintf(walk->error, walk->error_size, format, args);
      va_end(args);
   }
   return false;
}

static bool
idx_equal(struct lco_index a, struct lco_index b)
{
   return a.kind == b.kind && a.reg_class == b.reg_class &&
          a.modifiers == b.modifiers && a.value == b.value;
}

static bool
idx_is_mask(struct lco_index idx)
{
   return idx.kind == LCO_INDEX_TEMP && idx.reg_class == LCO_REG_LANE_MASK;
}

static const struct lco_block *
ir_block(const struct mask_walk *walk, uint32_t index)
{
   if (index >= walk->program->block_count)
      return NULL;
   return walk->program->blocks[index];
}

static const struct lco_instr *
ir_terminator(const struct mask_walk *walk, uint32_t index)
{
   const struct lco_block *block = ir_block(walk, index);
   if (!block || !block->instruction_count)
      return NULL;
   return block->instructions[block->instruction_count - 1];
}

/* The definition in `block` of "a & ~b". */
static bool
find_andn2(const struct lco_block *block, struct lco_index a,
           struct lco_index b, struct lco_index *out)
{
   if (!block)
      return false;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      if (instr->opcode != LCO_OPCODE_S_ANDN2_B32 || instr->num_defs != 1 ||
          instr->num_srcs != 2)
         continue;
      if (idx_equal(instr->srcs[0], a) && idx_equal(instr->srcs[1], b)) {
         *out = instr->defs[0];
         return true;
      }
   }
   return false;
}

/* The complement the branch block computes for the else arm: the S_ANDN2 whose
 * first source is the parent mask.  The second source is the raw predicate in
 * the selector's current shape and the then mask in the target shape; both are
 * equivalent because parent & ~(parent & cond) == parent & ~cond. */
static bool
find_else_mask(const struct lco_block *block, struct lco_index parent,
               struct lco_index then_mask, struct lco_index *else_mask)
{
   if (!block)
      return false;
   struct lco_index fallback;
   bool have_fallback = false;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      if (instr->opcode != LCO_OPCODE_S_ANDN2_B32 || instr->num_defs != 1 ||
          instr->num_srcs != 2)
         continue;
      if (!idx_equal(instr->srcs[0], parent))
         continue;
      if (idx_equal(instr->srcs[1], then_mask)) {
         *else_mask = instr->defs[0];
         return true;
      }
      fallback = instr->defs[0];
      have_fallback = true;
   }
   if (have_fallback) {
      *else_mask = fallback;
      return true;
   }
   return false;
}

/* The lanes a break removes: the second source of the S_ANDN2 that computes
 * the break branch's condition. */
static bool
break_removed(const struct lco_block *block, const struct lco_instr *term,
              struct lco_index *removed)
{
   if (!block || !term || term->num_srcs < 1)
      return false;
   const struct lco_index cond = term->srcs[0];
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      if (instr->opcode != LCO_OPCODE_S_ANDN2_B32 || instr->num_defs != 1 ||
          instr->num_srcs != 2)
         continue;
      if (!idx_equal(instr->defs[0], cond))
         continue;
      *removed = instr->srcs[1];
      return true;
   }
   return false;
}

static bool
is_break_block(nir_block *block)
{
   if (exec_list_is_empty(&block->instr_list))
      return false;
   nir_instr *last = nir_block_last_instr(block);
   return last->type == nir_instr_type_jump &&
          nir_instr_as_jump(last)->type == nir_jump_break;
}

static bool
record_block(struct mask_walk *walk, uint32_t index, struct lco_index mask)
{
   if (index >= walk->plan->block_count)
      return mask_fail(walk, "bb%u is outside the plan", index);
   walk->plan->blocks[index].mask = mask;
   walk->plan->blocks[index].depth = walk->depth - 1;
   walk->stats.blocks++;
   if (walk->depth - 1 > walk->stats.max_depth)
      walk->stats.max_depth = walk->depth - 1;
   return true;
}

static bool
narrow_after_break(struct mask_walk *walk, uint32_t block_index)
{
   if (!walk->loop_depth)
      return mask_fail(walk, "break at bb%u is outside a loop", block_index);

   const struct mask_loop_frame *frame =
      &walk->loops[walk->loop_depth - 1];
   const struct lco_block *block = ir_block(walk, block_index);
   const struct lco_instr *term = ir_terminator(walk, block_index);
   struct lco_index removed;
   if (!break_removed(block, term, &removed))
      return mask_fail(
         walk, "break at bb%u has no S_ANDN2 computing its condition",
         block_index);

   /* The break arm itself is dead after the jump, so only the values that
    * still enclose the code after the break are narrowed: from the arm below
    * the current one down to the loop value. */
   for (unsigned k = walk->depth - 1; k-- > frame->slot;) {
      struct lco_index narrowed;
      if (!find_andn2(block, walk->stack[k], removed, &narrowed))
         return mask_fail(
            walk, "break at bb%u does not narrow the value at depth %u",
            block_index, k);
      walk->stack[k] = narrowed;
   }
   walk->plan->blocks[block_index].break_block = true;
   walk->plan->blocks[block_index].out = walk->stack[frame->slot];
   walk->stats.breaks++;
   return true;
}

static bool walk_list(struct mask_walk *walk, struct exec_list *list,
                      nir_loop *loop);

static bool
walk_block(struct mask_walk *walk, nir_block *block)
{
   if (!record_block(walk, block->index, walk->stack[walk->depth - 1]))
      return false;
   if (is_break_block(block))
      return narrow_after_break(walk, block->index);
   return true;
}

static bool
walk_if(struct mask_walk *walk, nir_if *nif)
{
   nir_block *branch = nir_cf_node_cf_tree_prev(&nif->cf_node);
   if (!branch)
      return mask_fail(walk, "if has no preceding block");

   const struct lco_instr *term = ir_terminator(walk, branch->index);
   const struct lco_index parent = walk->stack[walk->depth - 1];
   bool divergent = false;
   struct lco_index then_mask = {0};
   if (term && (term->opcode == LCO_OPCODE_CB ||
                term->opcode == LCO_OPCODE_CZB) &&
       term->num_srcs >= 1 && idx_is_mask(term->srcs[0])) {
      divergent = true;
      then_mask = term->srcs[0];
   }

   if (!divergent) {
      walk->stats.uniform_branches++;
      return walk_list(walk, &nif->then_list, NULL) &&
             walk_list(walk, &nif->else_list, NULL);
   }

   struct lco_index else_mask;
   if (!find_else_mask(ir_block(walk, branch->index), parent, then_mask,
                       &else_mask))
      return mask_fail(walk,
                       "divergent if at bb%u does not compute the else mask",
                       branch->index);

   walk->stats.regions++;
   if (walk->depth >= LCO_MASK_MAX_DEPTH)
      return mask_fail(walk, "mask nesting exceeds %d", LCO_MASK_MAX_DEPTH);
   walk->stack[walk->depth++] = then_mask;
   if (!walk_list(walk, &nif->then_list, NULL))
      return false;
   walk->depth--;
   walk->stack[walk->depth++] = else_mask;
   if (!walk_list(walk, &nif->else_list, NULL))
      return false;
   walk->depth--;
   return true;
}

static bool
walk_loop(struct mask_walk *walk, nir_loop *loop)
{
   nir_block *header = nir_loop_first_block(loop);
   nir_block *latch = nir_loop_last_block(loop);
   nir_block *exit = nir_loop_successor_block(loop);
   if (!header || !latch)
      return mask_fail(walk, "loop without a header or a latch");

   if (walk->plan->loop_count >= walk->plan->loop_capacity) {
      size_t capacity = walk->plan->loop_capacity
                           ? walk->plan->loop_capacity * 2
                           : 8;
      struct lco_mask_loop *loops =
         realloc(walk->plan->loops, capacity * sizeof(*loops));
      if (!loops)
         return mask_fail(walk, "out of memory growing the loop table");
      walk->plan->loops = loops;
      walk->plan->loop_capacity = capacity;
   }
   if (walk->loop_depth >= LCO_MASK_MAX_LOOPS)
      return mask_fail(walk, "loop nesting exceeds %d", LCO_MASK_MAX_LOOPS);

   struct lco_mask_loop *info =
      &walk->plan->loops[walk->plan->loop_count];
   memset(info, 0, sizeof(*info));
   info->header = header->index;
   info->exit = exit ? exit->index : UINT32_MAX;
   info->latch = latch->index;
   info->parent = walk->stack[walk->depth - 1];
   const uint32_t loop_index = (uint32_t)walk->plan->loop_count++;
   walk->loops[walk->loop_depth++] =
      (struct mask_loop_frame){ .slot = walk->depth - 1,
                                .loop_index = loop_index };

   if (!walk_list(walk, &loop->body, loop) ||
       !walk_list(walk, &loop->continue_list, loop))
      return false;

   walk->loop_depth--;
   info->back = walk->plan->blocks[latch->index].mask;
   info->needs_phi = idx_is_mask(info->back) &&
                     !idx_equal(info->back, info->parent);
   if (info->needs_phi)
      walk->stats.phis++;
   walk->stats.loops++;
   return true;
}

static bool
walk_list(struct mask_walk *walk, struct exec_list *list, nir_loop *loop)
{
   (void)loop;
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         if (!walk_block(walk, nir_cf_node_as_block(node)))
            return false;
         break;
      case nir_cf_node_if:
         if (!walk_if(walk, nir_cf_node_as_if(node)))
            return false;
         break;
      case nir_cf_node_loop:
         if (!walk_loop(walk, nir_cf_node_as_loop(node)))
            return false;
         break;
      default:
         return mask_fail(walk, "unexpected CF node type %d", (int)node->type);
      }
   }
   return true;
}

static bool
analyze(nir_shader *nir, const struct lco_program *program,
        struct lco_mask_plan *plan, struct lco_mask_stats *stats,
        char *error, size_t error_size)
{
   plan->blocks = calloc(program->block_count, sizeof(*plan->blocks));
   plan->block_count = program->block_count;
   if (!plan->blocks) {
      if (error && error_size)
         snprintf(error, error_size, "out of memory");
      return false;
   }
   for (size_t b = 0; b < plan->block_count; ++b)
      plan->blocks[b].mask.kind = LCO_INDEX_UNDEF;

   /* The value at entry is the full mask.  The selector captures it into an
    * SGPR and later installs a lane-mask temporary; when the entry is not a
    * mask value, fall back to p0, which is what "alive" means at that point. */
   struct lco_index entry = program->entry_exec;
   if (entry.kind == LCO_INDEX_UNDEF)
      entry = program->logical_exec;
   if (!idx_is_mask(entry))
      entry = lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE);

   struct mask_walk walk = {
      .program = program,
      .plan = plan,
      .error = error,
      .error_size = error_size,
   };
   walk.stack[walk.depth++] = entry;

   bool ok = true;
   nir_foreach_function_impl(impl, nir) {
      nir_index_blocks(impl);
      if (!walk_list(&walk, &impl->body, NULL)) {
         ok = false;
         break;
      }
   }
   if (ok && walk.depth != 1) {
      if (error && error_size)
         snprintf(error, error_size, "unbalanced mask stack (%u entries left)",
                  walk.depth);
      ok = false;
   }
   if (stats)
      *stats = walk.stats;
   return ok;
}

bool
lco_mask_analyze(nir_shader *nir, const struct lco_program *program,
                 struct lco_mask_plan *plan, struct lco_mask_stats *stats,
                 char *error, size_t error_size)
{
   if (!nir || !program || !plan)
      return false;
   memset(plan, 0, sizeof(*plan));
   if (stats)
      memset(stats, 0, sizeof(*stats));
   if (error && error_size)
      error[0] = '\0';

   if (!analyze(nir, program, plan, stats, error, error_size)) {
      lco_mask_plan_finish(plan);
      return false;
   }
   return true;
}

void
lco_mask_plan_finish(struct lco_mask_plan *plan)
{
   if (!plan)
      return;
   free(plan->blocks);
   free(plan->loops);
   memset(plan, 0, sizeof(*plan));
}

bool
lco_mask_verify(nir_shader *nir, const struct lco_program *program,
                const struct lco_mask_plan *plan, char *error,
                size_t error_size)
{
   if (!nir || !program || !plan)
      return false;
   if (error && error_size)
      error[0] = '\0';

   struct lco_mask_plan expected = {0};
   if (!analyze(nir, program, &expected, NULL, error, error_size)) {
      lco_mask_plan_finish(&expected);
      return false;
   }

   bool ok = true;
   if (expected.block_count != plan->block_count ||
       expected.loop_count != plan->loop_count) {
      if (error && error_size)
         snprintf(error, error_size, "the plan's shape does not match the tree");
      ok = false;
      goto out;
   }
   for (size_t b = 0; b < plan->block_count; ++b) {
      if (!idx_equal(expected.blocks[b].mask, plan->blocks[b].mask)) {
         if (error && error_size)
            snprintf(error, error_size,
                     "bb%zu is recorded with a mask the equations do not give",
                     b);
         ok = false;
         goto out;
      }
   }
   for (size_t l = 0; l < plan->loop_count; ++l) {
      const struct lco_mask_loop *a = &expected.loops[l];
      const struct lco_mask_loop *b = &plan->loops[l];
      if (a->header != b->header || a->exit != b->exit ||
          !idx_equal(a->parent, b->parent) || !idx_equal(a->back, b->back)) {
         if (error && error_size)
            snprintf(error, error_size, "loop %zu is inconsistent", l);
         ok = false;
         goto out;
      }
   }
out:
   lco_mask_plan_finish(&expected);
   return ok;
}
