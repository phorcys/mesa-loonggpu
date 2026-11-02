/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Canonical CFG shapes for the four-mask model.
 *
 * The mask model gives every block a lane-mask value and every instruction a
 * selector, which has a solution only when each edge carries one mask
 * equation: an if contributes "then = parent & cond" and "else = parent &
 * ~cond", a loop carries its entry value around the back edge, and a break or
 * continue leaves the region with the value it had.  A shape that hides an
 * edge - two exits merging before the loop exit, an if arm that enters the
 * other arm, an unstructured back edge - has no such equations, so it is
 * refused at compile time.
 *
 * The pass is a proof with one repair: a loop terminator keeps its break in
 * the then arm, so the emitter's "czb pT, exit" sequence is the same for
 * every loop.  The mirror form "if (live) body else break" is swapped and its
 * condition inverted, which is exactly equivalent.
 *
 * Trampolines are deliberately not inserted.  A shape that fails these checks
 * means an assumption elsewhere is wrong, and papering over it here would
 * move the failure to a lane mask that silently means something else.
 * Merging the two exits of a "while" with a body break is not in scope: two
 * breaks narrowing two masks is a shape the model expresses directly. */

#include "lco_nir_internal.h"

#include <stdarg.h>
#include <stdio.h>

/* The walker's state: the counters reported to the caller and the buffer the
 * first refusal is written to. */
struct lco_cf_canon {
   struct lco_cf_canon_stats stats;
   char *error;
   size_t error_size;
   /* Whether nir_loop_analyze ran for the function being walked.  It refuses
    * loops that still have a continue construct, and a front end can leave one
    * behind in a shape that never reaches selection; in that case the loop's
    * terminator list is not available and only the structural checks run. */
   bool analyzed;
};

void
lco_nir_canonicalize_cf_stats_print(const struct lco_cf_canon_stats *stats,
                                    FILE *fp)
{
   if (!stats || !fp)
      return;
   fprintf(fp,
           "cf-canon: ifs=%u loops=%u terminators=%u breaks=%u continues=%u "
           "repairs=%u\n",
           stats->ifs, stats->loops, stats->terminators, stats->breaks,
           stats->continues, stats->repairs);
}

static bool
cf_fail(struct lco_cf_canon *canon, const char *format, ...)
{
   if (canon->error && canon->error_size) {
      va_list args;
      va_start(args, format);
      vsnprintf(canon->error, canon->error_size, format, args);
      va_end(args);
   }
   return false;
}

static bool
cf_block_ends_in(nir_block *block, nir_jump_type type)
{
   if (!block || exec_list_is_empty(&block->instr_list))
      return false;
   nir_instr *instr = nir_block_last_instr(block);
   return instr->type == nir_instr_type_jump &&
          nir_instr_as_jump(instr)->type == type;
}

static bool
cf_block_is_break(nir_block *block)
{
   return cf_block_ends_in(block, nir_jump_break);
}

static bool
cf_block_is_continue(nir_block *block)
{
   return cf_block_ends_in(block, nir_jump_continue);
}

static bool
cf_block_is_return(nir_block *block)
{
   return cf_block_ends_in(block, nir_jump_return) ||
          cf_block_ends_in(block, nir_jump_halt);
}

/* The mask equations need one edge out of an arm: the merge, or the edge that
 * leaves the region.  Anything else means the arm can reach two different
 * blocks, which no single mask value describes. */
static bool
cf_check_arm_exit(struct lco_cf_canon *canon, const nir_block *exit,
                  nir_block *merge, nir_block *loop_exit,
                  nir_block *continue_target, const char *arm,
                  const char *what)
{
   nir_block *target = exit->successors[0];
   if (exit->successors[1])
      return cf_fail(canon, "%s of %s has two successors (bb%u)", arm, what,
                     exit->index);
   if (target == merge)
      return true;
   if (target == NULL && cf_block_is_return(exit))
      return true;
   if (loop_exit && target == loop_exit && cf_block_is_break(exit))
      return true;
   if (continue_target && target == continue_target &&
       cf_block_is_continue(exit))
      return true;
   return cf_fail(canon,
                  "%s of %s leaves bb%u for %s instead of the merge%s%s",
                  arm, what, exit->index,
                  target ? "another block" : "no block",
                  cf_block_is_break(exit) ? " [ends in break]"
                                          : cf_block_is_continue(exit)
                                               ? " [ends in continue]"
                                               : "",
                  target ? "" : " [ends in return]");
}

static bool cf_check_list(struct lco_cf_canon *canon, struct exec_list *list,
                          nir_loop *loop);

static bool
cf_check_if(struct lco_cf_canon *canon, nir_if *nif, nir_loop *loop)
{
   canon->stats.ifs++;

   nir_block *then_first = nir_if_first_then_block(nif);
   nir_block *then_last = nir_if_last_then_block(nif);
   nir_block *else_first = nir_if_first_else_block(nif);
   nir_block *else_last = nir_if_last_else_block(nif);
   if (!then_first || !then_last || !else_first || !else_last)
      return cf_fail(canon, "if %p has an empty arm", (void *)nif);

   /* The emitter lays the arms out in CF-tree order and branches with one
    * fall-through, so the two arm exits must be adjacent. */
   if (nir_cf_node_cf_tree_next(&then_last->cf_node) != else_first)
      return cf_fail(canon,
                     "if %p: then exit bb%u is not adjacent to else entry "
                     "bb%u",
                     (void *)nif, then_last->index, else_first->index);

   nir_block *loop_exit = loop ? nir_loop_successor_block(loop) : NULL;
   nir_block *continue_target =
      loop && nir_loop_has_continue_construct(loop)
         ? nir_loop_first_continue_block(loop)
         : loop ? nir_loop_first_block(loop) : NULL;

   nir_block *then_target = then_last->successors[0];
   nir_block *else_target = else_last->successors[0];
   const bool then_leaves = cf_block_is_break(then_last) ||
                            cf_block_is_continue(then_last) ||
                            cf_block_is_return(then_last);
   const bool else_leaves = cf_block_is_break(else_last) ||
                            cf_block_is_continue(else_last) ||
                            cf_block_is_return(else_last);

   /* The merge is where the arm that stays in the region continues.  Both arms
    * agreeing is the ordinary diamond; exactly one leaving (break, continue,
    * return) is the region-exit form, and the merge is the other arm's target;
    * an empty then arm falling into the else entry is the same edge.  Both arms
    * leaving agrees on null only when they both return. */
   nir_block *merge = NULL;
   if (then_target == else_target) {
      merge = then_target;
   } else if (then_leaves && !else_leaves) {
      merge = else_target;
   } else if (else_leaves && !then_leaves) {
      merge = then_target;
   } else if (then_last == else_first && !then_leaves) {
      merge = else_target;
   }

   /* Two arm exits with no agreed destination: some path between the branch
    * and the merge is not one of the edges the equations describe. */
   if (then_target != else_target && !merge)
      return cf_fail(canon,
                     "if %p: arms do not converge (bb%u -> bb%u, bb%u -> bb%u)",
                     (void *)nif, then_last->index,
                     then_target ? then_target->index : UINT32_MAX,
                     else_last->index,
                     else_target ? else_target->index : UINT32_MAX);

   char what[32];
   snprintf(what, sizeof(what), "if %p", (void *)nif);
   if (!cf_check_arm_exit(canon, then_last, merge, loop_exit, continue_target,
                          "then arm", what))
      return false;
   if (!cf_check_arm_exit(canon, else_last, merge, loop_exit, continue_target,
                          "else arm", what))
      return false;

   return cf_check_list(canon, &nif->then_list, loop) &&
          cf_check_list(canon, &nif->else_list, loop);
}

/* Swap the arms of a terminator if and invert its condition, so the break arm
 * is the then arm.  Equivalent to the original program and the form the emitter
 * branches on. */
static bool
cf_parse_terminator(struct lco_cf_canon *canon, nir_loop_terminator *terminator)
{
   canon->stats.terminators++;
   nir_if *nif = terminator->nif;
   if (!nif)
      return cf_fail(canon, "loop terminator without an if");

   if (terminator->continue_from_then) {
      nir_function_impl *impl = nir_cf_node_get_function(&nif->cf_node);
      nir_builder b = nir_builder_create(impl);
      b.cursor = nir_before_cf_node(&nif->cf_node);
      nir_def *inverted = nir_inot(&b, nif->condition.ssa);
      if (!inverted)
         return cf_fail(canon, "cannot invert a loop terminator condition");
      nir_src_rewrite(&nif->condition, inverted);

      struct exec_list then_list, else_list;
      exec_list_move_nodes_to(&nif->then_list, &then_list);
      exec_list_move_nodes_to(&nif->else_list, &else_list);
      exec_list_move_nodes_to(&else_list, &nif->then_list);
      exec_list_move_nodes_to(&then_list, &nif->else_list);
      terminator->continue_from_then = false;
      terminator->break_block = nir_if_first_then_block(nif);
      terminator->continue_from_block = nir_if_first_else_block(nif);
      canon->stats.repairs++;
   }

   if (!terminator->break_block ||
       !cf_block_is_break(terminator->break_block))
      return cf_fail(canon, "loop terminator has no break block");
   return true;
}

static bool
cf_check_loop(struct lco_cf_canon *canon, nir_loop *loop)
{
   canon->stats.loops++;
   nir_block *header = nir_loop_first_block(loop);
   nir_block *exit_block = nir_loop_successor_block(loop);
   /* The back edge is the last block of the continue construct when the loop
    * has one: the body's last block then falls into that construct rather than
    * to the header. */
   const bool has_continue = nir_loop_has_continue_construct(loop);
   nir_block *continue_target =
      has_continue ? nir_loop_first_continue_block(loop) : header;
   nir_block *latch =
      has_continue ? nir_loop_last_continue_block(loop) : nir_loop_last_block(loop);
   if (!header || !exit_block || !latch)
      return cf_fail(canon, "loop %p is missing its header, latch or exit",
                     (void *)loop);

   /* One back edge: the latch hands control to the header and nothing else in
    * the region targets the header except a continue (which lands on the
    * continue target, not on the header, when the loop has one). */
   if (latch->successors[0] != header || latch->successors[1])
      return cf_fail(canon, "loop %p: latch bb%u does not jump to header bb%u",
                     (void *)loop, latch->index, header->index);

   if (canon->analyzed && loop->info) {
      list_for_each_entry(nir_loop_terminator, terminator,
                          &loop->info->loop_terminator_list,
                          loop_terminator_link) {
         if (!cf_parse_terminator(canon, terminator))
            return false;
      }
   }

   /* Every break and continue inside the region must leave it (or re-enter the
    * header) directly; a break that stops at an intermediate block would need
    * a mask merge between the break point and the loop exit. */
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      if (cf_block_is_break(block)) {
         canon->stats.breaks++;
         if (block->successors[0] != exit_block || block->successors[1])
            return cf_fail(canon,
                           "loop %p: break at bb%u targets bb%u, not the "
                           "loop exit bb%u",
                           (void *)loop, block->index,
                           block->successors[0] ? block->successors[0]->index
                                                : UINT32_MAX,
                           exit_block->index);
      } else if (cf_block_is_continue(block)) {
         canon->stats.continues++;
         if (block->successors[0] != continue_target ||
             block->successors[1])
            return cf_fail(canon,
                           "loop %p: continue at bb%u targets bb%u, not the "
                           "continue target bb%u",
                           (void *)loop, block->index,
                           block->successors[0] ? block->successors[0]->index
                                                : UINT32_MAX,
                           continue_target->index);
      }
   }

   if (!cf_check_list(canon, &loop->body, loop))
      return false;
   return cf_check_list(canon, &loop->continue_list, loop);
}

/* True when any loop under p list still carries a continue construct.
 * nir_loop_analyze() asserts on those, and the front end normally lowers them
 * away before this point, so this is the exception path rather than the rule. */
static bool
cf_list_has_continue_construct(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_continue_construct(&nif->then_list) ||
             cf_list_has_continue_construct(&nif->else_list))
            return true;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (nir_loop_has_continue_construct(loop) ||
             cf_list_has_continue_construct(&loop->body) ||
             cf_list_has_continue_construct(&loop->continue_list))
            return true;
      }
   }
   return false;
}

static bool
cf_check_list(struct lco_cf_canon *canon, struct exec_list *list,
              nir_loop *loop)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         break;
      case nir_cf_node_if:
         if (!cf_check_if(canon, nir_cf_node_as_if(node), loop))
            return false;
         break;
      case nir_cf_node_loop:
         if (!cf_check_loop(canon, nir_cf_node_as_loop(node)))
            return false;
         break;
      default:
         return cf_fail(canon, "unexpected CF node type %d",
                        (int)node->type);
      }
   }
   return true;
}

bool
lco_nir_canonicalize_cf(nir_shader *nir, struct lco_cf_canon_stats *stats,
                        char *error, size_t error_size)
{
   struct lco_cf_canon canon = {
      .error = error,
      .error_size = error_size,
   };
   if (stats)
      *stats = (struct lco_cf_canon_stats){0};
   if (error && error_size)
      error[0] = '\0';

   /* No nir_divergence_analysis() here: it asserts that a loop has no
    * continue construct, and by this point the front end has already created
    * them.  The checks below read successors and terminator lists, not
    * divergence, so the analysis is not needed. */
   bool ok = true;
   /* Helpers are checked too: selection lowers them into the same program, and
    * a shape that cannot be expressed must be refused before that. */
   nir_foreach_function_impl(impl, nir) {
      canon.analyzed = !cf_list_has_continue_construct(&impl->body);
      if (canon.analyzed)
         nir_loop_analyze_impl(impl, nir_var_all, false);
      if (!cf_check_list(&canon, &impl->body, NULL))
         ok = false;
   }

   if (stats)
      *stats = canon.stats;
   return ok;
}
