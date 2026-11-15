/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_exec_plan.h"

#include "compiler/nir/nir_loop_analyze.h"
#include "lco_debug.h"
#include "lco_flags.h"
#include "lco_nir_internal.h"

/* Terminator type of a basic block, or -1 when it has none.  The planner's
 * diagnostic must not call nir_block_last_instr() blindly: that helper
 * dereferences the list tail, and NIR leaves blocks with an empty instruction
 * list, where exec_list_get_tail() returns NULL. */
static int
lco_divif_term_type(nir_block *block)
{
   if (!block || exec_list_is_empty(&block->instr_list))
      return -1;
   return (int)nir_block_last_instr(block)->type;
}


static bool
lco_divif_ends_in_break(nir_block *block)
{
   if (!block || exec_list_is_empty(&block->instr_list))
      return false;
   nir_instr *last = nir_block_last_instr(block);
   return last->type == nir_instr_type_jump &&
          nir_instr_as_jump(last)->type == nir_jump_break;
}


/* The loop's own back-edge test, or NULL when no terminator has that shape.
 * A loop may carry further per-lane breaks, which are not this block: the
 * early-exit plan owns those. */
static nir_loop_terminator *
lco_loop_condition_terminator(nir_loop *loop)
{
   if (!loop || !loop->info)
      return NULL;
   list_for_each_entry(nir_loop_terminator, terminator,
                       &loop->info->loop_terminator_list,
                       loop_terminator_link) {
      nir_if *nif = terminator->nif;
      nir_block *break_block = terminator->break_block;
      /* The loop analyzer can report a nested else-arm break as a loop
       * terminator when the actual header condition is non-trivial.  The
       * structural header matcher handles a real else-arm header test; this
       * list-based fallback is for the canonical then-break form only. */
      if (terminator->continue_from_then || !nif || !break_block ||
          !nir_is_trivial_loop_if(nif, break_block) ||
          !nif->condition.ssa->divergent)
         continue;
      return terminator;
   }
   return NULL;
}


/* Whether the loop body carries a per-lane break of its own - the "if (c)
 * break; rest;" diamond - besides its header test.  Only that shape needs the
 * header test normalized and the loop plan's trivial-if requirement relaxed;
 * a plain do-while/trap loop keeps the behaviour it already had. */
static bool
lco_list_has_inner_break(struct exec_list *list, nir_cf_node *skip,
                         nir_block *exit_block)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(node);
      if (&nif->cf_node != skip) {
         nir_block *then_last = nir_if_last_then_block(nif);
         nir_block *else_last = nir_if_last_else_block(nif);
         if ((then_last && nir_block_ends_in_break(then_last) &&
              then_last->successors[0] == exit_block) ||
             (else_last && nir_block_ends_in_break(else_last) &&
              else_last->successors[0] == exit_block))
            return true;
      }
      if (lco_list_has_inner_break(&nif->then_list, skip, exit_block) ||
          lco_list_has_inner_break(&nif->else_list, skip, exit_block))
         return true;
   }
   return false;
}

/* The loop's own header test, found structurally.  `loop->info`
 * ->loop_terminator_list is unusable here: Mesa's loop analysis only records a
 * terminator when the condition if is a leaf, and the shape a per-lane break
 * produces (the body sitting inside the condition's then arm) reports no
 * terminators at all. */
struct lco_loop_condition {
   nir_if *nif;
   nir_block *break_block;
   nir_block *continue_block;
   bool continue_from_then;
};

static bool
lco_loop_condition(nir_loop *loop, struct lco_loop_condition *out)
{
   if (!loop || !out)
      return false;
   nir_block *header = nir_loop_first_block(loop);
   nir_block *exit_block = nir_loop_successor_block(loop);
   if (!header || !exit_block)
      return false;
   /* Follow diamonds whose continuing lanes reach the next test. */
   for (nir_if *nif = nir_block_get_following_if(header); nif; ) {
      nir_block *then_last = nir_if_last_then_block(nif);
      nir_block *else_last = nir_if_last_else_block(nif);
      const bool then_breaks = nir_block_ends_in_break(then_last) &&
                               then_last->successors[0] == exit_block;
      const bool else_breaks = nir_block_ends_in_break(else_last) &&
                               else_last->successors[0] == exit_block;
      if (then_breaks != else_breaks) {
         out->nif = nif;
         out->continue_from_then = else_breaks;
         out->break_block = then_breaks ? then_last : else_last;
         out->continue_block = then_breaks ? else_last : then_last;
         return true;
      }
      nir_block *join = nir_cf_node_cf_tree_next(&nif->cf_node);
      if (!join || then_last->successors[0] != join || else_last->successors[0] != join)
         break;
      /* A uniform break in a preceding diamond leaves the loop for the
       * entire remaining wave. A per-lane jump needs its own mask route. */
      nir_foreach_block_in_cf_node(block, &nif->cf_node) {
         if (!nir_block_ends_in_jump(block))
            continue;
         if (!nir_block_ends_in_break(block) || block->successors[0] != exit_block)
            return false;
         for (nir_cf_node *parent = block->cf_node.parent; parent != &loop->cf_node;
              parent = parent->parent) {
            if (parent->type != nir_cf_node_if ||
                nir_cf_node_as_if(parent)->condition.ssa->divergent)
               return false;
         }
      }
      nif = nir_block_get_following_if(join);
   }
   return false;
}


/* Depth-first reachability over a visited set; the graph is a few hundred
 * blocks and each block is entered once. */
static bool
lco_divif_reaches(nir_block *from, nir_block *target, bool *visited,
                  unsigned block_count)
{
   if (!from || from->index >= block_count || visited[from->index])
      return false;
   if (from == target)
      return true;
   visited[from->index] = true;
   for (unsigned s = 0; s < 2; ++s)
      if (lco_divif_reaches(from->successors[s], target, visited, block_count))
         return true;
   return false;
}


/* True when the else arm reaches the loop's own last block (the latch or its
 * uniform terminator) without leaving the loop.  The else's successor need not
 * be that block and the path can branch, so walk the whole else arm. */
static bool
lco_divif_falls_to_loop_last(const struct lco_divergent_if_plan *plan,
                             nir_loop *loop, nir_block *from)
{
   nir_block *last = nir_loop_last_block(loop);
   if (!last || !from || !plan->block_count)
      return false;
   bool *visited = calloc(plan->block_count, sizeof(*visited));
   if (!visited)
      return false;
   const bool reached =
      lco_divif_reaches(from, last, visited, plan->block_count);
   free(visited);
   return reached;
}


static void
lco_divif_note_conflict(struct lco_divergent_if_plan *plan, nir_block *header,
                        nir_block *then_exit, nir_block *else_entry,
                        nir_block *merge, nir_block *exit_block,
                        nir_block *preheader, bool early_exit);

static bool
lco_divergent_if_plan_visit(struct lco_divergent_if_plan *plan,
                            struct exec_list *list, nir_loop *loop,
                            const struct lco_divergent_loop_plan *loops,
                            struct lco_program *program)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *inner = nir_cf_node_as_loop(node);
         if (!lco_divergent_if_plan_visit(plan, &inner->body, inner, loops,
                                          program) ||
             !lco_divergent_if_plan_visit(plan, &inner->continue_list, inner,
                                          loops, program))
            return false;
         continue;
      }
      if (node->type != nir_cf_node_if)
         continue;

      nir_if *nif = nir_cf_node_as_if(node);
      if (!lco_divergent_if_plan_visit(plan, &nif->then_list, loop, loops,
                                       program) ||
          !lco_divergent_if_plan_visit(plan, &nif->else_list, loop, loops,
                                       program))
         return false;
      if (!nif->condition.ssa->divergent)
         continue;

      nir_cf_node *previous = nir_cf_node_prev(&nif->cf_node);
      nir_block *then_exit = nir_if_last_then_block(nif);
      nir_block *else_entry = nir_if_first_else_block(nif);
      nir_block *else_exit = nir_if_last_else_block(nif);
      nir_block *merge = else_exit->successors[0];
      /* The then arm either branches straight to the merge or falls through
       * into the else entry (an empty then arm reaches the else without an
       * explicit branch; 59 of the graphicsfuzz "two-way branches" skips are
       * exactly that shape).  The emitter already skips the else arm when its
       * mask is empty, so accept both. */
      /* then_exit is the if's last then block and else_entry its first else
       * block, so they are consecutive in source order.  Ask the CF-tree order
       * directly instead of trusting the numeric block index, which only
       * encodes the same adjacency through nir_foreach_block_unstructured. */
      const bool arms_adjacent =
         nir_block_cf_tree_next(then_exit) == else_entry;
      bool canonical =
         previous && previous->type == nir_cf_node_block && merge &&
         !else_exit->successors[1] && !then_exit->successors[1] &&
         (then_exit->successors[0] == merge ||
          then_exit->successors[0] == else_entry) &&
         arms_adjacent;
      /* A per-lane break whose arm leaves the loop while the rest of the body
       * continues ("if (c) break; rest;") is a divergent diamond whose merge is
       * the loop's exit: the taking lanes branch there under the then mask, the
       * others run the rest of the body under the else mask, and the exit's
       * phis are copied at each predecessor.  No lane flag is needed: the lanes
       * that break leave the loop's mask, so nothing overwrites their
       * break-point values.  Only a loop with a header test of its own can be
       * handled this way. */
      nir_block *loop_exit = loop ? nir_loop_successor_block(loop) : NULL;
      struct lco_loop_condition header_condition;
      const bool structural_header_if =
         loop && lco_loop_condition(loop, &header_condition) &&
         header_condition.nif == nif;
      const struct lco_divergent_loop_entry *break_loop = NULL;
      if (!canonical && !structural_header_if && loop_exit && previous &&
          previous->type == nir_cf_node_block &&
          nir_if_first_then_block(nif) == then_exit &&
          lco_divif_ends_in_break(then_exit) &&
          then_exit->successors[0] == loop_exit &&
          !then_exit->successors[1] && !else_exit->successors[1] &&
          arms_adjacent && else_exit->successors[0] != loop_exit) {
         break_loop = lco_divloop_for_loop(loops, loop);
         if (break_loop) {
            /* The loop plan owns this loop, so it already carries the loop's
             * mask in a value (pending_mask).  The break narrows that value by
             * the lanes that broke and the wave keeps iterating for the rest;
             * only a czb to the loop exit leaves it.  The block after the if is
             * therefore the merge, not the loop exit, and the merge installs
             * nothing because the else entry installs the narrowed value.
             * Routing the then arm at the loop exit instead makes the break
             * wave-wide: the first lane to break takes every other lane out of
             * the loop with it. */
            merge = else_exit->successors[0];
            canonical = true;
         } else {
            /* A per-lane break whose arm leaves the loop while the rest of the
             * body continues ("if (c) break; rest;") is a divergent diamond
             * whose merge is the loop's exit: the taking lanes branch there
             * under the then mask, the others run the rest of the body under
             * the else mask, and the exit's phis are copied at each
             * predecessor. */
            merge = loop_exit;
            canonical = true;
         }
      }
      bool early_exit = false;
      bool mirror = false;
      nir_block *exit_block = NULL;
      /* The early-exit fallback banks the loop's preheader, and a loop whose
       * entry is not a single block has none: nir_loop_predecessor_block
       * returns NULL and every use below would dereference it. */
      nir_block *preheader = NULL;
      if (!canonical && loop) {
         /* Tail-of-loop divergent break: "if (match) break;" as the whole then
          * arm of an if that ends a loop body.  The arm leaves through the
          * loop's break target instead of a local merge, so the canonical
          * diamond above rejects it even though both arms have a single
          * successor.  NIR only materialises this shape when the loop carries a
          * second (divergent) break, which keeps lco_divergent_loop_plan from
          * owning the loop (its terminator list then holds two entries).
          *
          * The break is per-lane, but a shared exit block cannot be re-entered
          * per subset with the isel's single tracked mask.  The arm is
          * therefore compiled as a per-lane flag: the header accumulates the
          * matching lanes, the arm falls through so no lane leaves early, the
          * loop exits once through its uniform terminator with the full mask,
          * and the exit block materialises its phis per lane from that flag.
          * The then arm must be exactly the break and both arms the loop's own
          * successor / latch. */
         /* The loop's own condition if belongs to the loop plan: claiming it
          * here as well leaves a divergent loop with a per-lane break
          * unrepresentable (both breaks want the same exit and preheader).
          * Every other break arm is an early exit, whether the loop plan owns
          * the loop or not. */
         nir_loop_terminator *condition_terminator =
            loop ? lco_loop_condition_terminator(loop) : NULL;
         const bool loop_condition_if =
            structural_header_if ||
            (condition_terminator && condition_terminator->nif == nif);
         if (previous && previous->type == nir_cf_node_block &&
             !loop_condition_if &&
             nir_if_first_then_block(nif) == then_exit &&
             lco_divif_ends_in_break(then_exit) &&
             else_entry == else_exit &&
             exec_list_is_empty(&else_exit->instr_list) &&
             else_exit->successors[0] && !else_exit->successors[1] &&
             then_exit->successors[0] && !then_exit->successors[1] &&
             nir_loop_successor_block(loop) == then_exit->successors[0] &&
             lco_divif_falls_to_loop_last(plan, loop, else_exit->successors[0])) {
            preheader = nir_loop_predecessor_block(loop);
            if (preheader) {
               early_exit = true;
               exit_block = then_exit->successors[0];
            }
         }
         /* The mirror shape: the per-lane break is the whole else arm and the
          * empty then arm falls through to the continue ("if (c) {} else {
          * break; }").  The same single-block break arm, layout and
          * reachability requirements hold with the arms swapped, so the header
          * records the ELSE-matching lanes and the arms still run in layout
          * order. */
         if (previous && previous->type == nir_cf_node_block &&
             !loop_condition_if &&
             nir_if_first_then_block(nif) == then_exit &&
             exec_list_is_empty(&then_exit->instr_list) &&
             nir_if_first_else_block(nif) == else_exit &&
             then_exit->index + 1 == else_entry->index &&
             lco_divif_ends_in_break(else_exit) &&
             then_exit->successors[0] && !then_exit->successors[1] &&
             else_exit->successors[0] && !else_exit->successors[1] &&
             nir_loop_successor_block(loop) == else_exit->successors[0] &&
             lco_divif_falls_to_loop_last(plan, loop,
                                          then_exit->successors[0])) {
            preheader = nir_loop_predecessor_block(loop);
            mirror = true;
            const struct lco_divergent_loop_entry *owner = lco_divloop_for_loop(loops, loop);
            if (owner &&
                then_exit->successors[0]->index == else_exit->index + 1 &&
                nir_block_num_preds(loop_exit) == 2) {
               /* Capture the break edge while the matching lanes and their
                * values are live. The latch continues under the then mask. */
               canonical = true;
               break_loop = owner;
               merge = then_exit->successors[0];
            } else if (preheader) {
               early_exit = true;
               exit_block = else_exit->successors[0];
               if (lco_debug_enabled(LCO_DEBUG_DIVIF))
                  fprintf(stderr,
                          "lco: divif mirror break in else then=b%u else=b%u"
                          " exit=b%u\n",
                          then_exit->index, else_exit->index,
                          exit_block->index);
            }
         }
      }
      if ((!canonical && !early_exit) ||
          plan->count >= plan->block_count) {
         /* Diagnostic for the "two-way branches require a uniform SCC
          * condition" selection failure: the planner silently skips an if
          * whose shape it does not recognise, and isel then has no lane-mask
          * entry to branch on.  LCO_TRACE_DIVIF names the criterion. */
         if (lco_debug_enabled(LCO_DEBUG_DIVIF))
            fprintf(stderr,
                    "lco: divif skip then=b%u else=b%u merge=b%u: prev=%d"
                    " mergeOK=%d elseExitSucc1=%d thenExitSucc1=%d"
                    " thenExitToMerge=%d thenExitNextElse=%d count=%u cap=%u"
                    " thenSucc0=b%d elseSucc0=b%d mergeSucc0=b%d"
                    " thenExitLastInstr=%d thenExitEmpty=%d elseExitEmpty=%d loopLast=b%d loopSucc=b%d thenSucc0IsLoopSucc=%d\n",
                    then_exit ? then_exit->index : 0xffffffffu,
                    else_entry ? else_entry->index : 0xffffffffu,
                    merge ? merge->index : 0xffffffffu,
                    previous ? (int)previous->type : -1, merge != NULL,
                    else_exit ? (int)(else_exit->successors[1] != NULL) : -1,
                    then_exit ? (int)(then_exit->successors[1] != NULL) : -1,
                    then_exit ? (int)(then_exit->successors[0] == merge) : -1,
                    (then_exit && else_entry)
                       ? (int)(then_exit->index + 1 == else_entry->index) : -1,
                    plan->count, (unsigned)plan->block_count,
                    then_exit && then_exit->successors[0]
                       ? (int)then_exit->successors[0]->index : -1,
                    else_exit && else_exit->successors[0]
                       ? (int)else_exit->successors[0]->index : -1,
                    merge && merge->successors[0]
                       ? (int)merge->successors[0]->index : -1,
                    lco_divif_term_type(then_exit),
                    then_exit ? (int)exec_list_is_empty(&then_exit->instr_list)
                              : -1,
                    else_exit ? (int)exec_list_is_empty(&else_exit->instr_list)
                              : -1,
                    (loop && nir_loop_last_block(loop))
                       ? (int)nir_loop_last_block(loop)->index : -1,
                    (loop && nir_loop_successor_block(loop))
                       ? (int)nir_loop_successor_block(loop)->index : -1,
                    (loop && nir_loop_successor_block(loop) && then_exit &&
                     then_exit->successors[0] == nir_loop_successor_block(loop))
                       ? 1 : 0);
         if (lco_debug_enabled(LCO_DEBUG_DIVIF)) {
            fprintf(stderr, "lco:   then list:");
            foreach_list_typed(nir_cf_node, node, node, &nif->then_list) {
               if (node->type != nir_cf_node_block) {
                  fprintf(stderr, " [cf%d]", (int)node->type);
                  continue;
               }
               nir_block *blk = nir_cf_node_as_block(node);
               fprintf(stderr, " b%u->b%d/b%d", blk->index,
                       blk->successors[0] ? (int)blk->successors[0]->index : -1,
                       blk->successors[1] ? (int)blk->successors[1]->index : -1);
            }
            fprintf(stderr, " | else list:");
            foreach_list_typed(nir_cf_node, node, node, &nif->else_list) {
               if (node->type != nir_cf_node_block) {
                  fprintf(stderr, " [cf%d]", (int)node->type);
                  continue;
               }
               nir_block *blk = nir_cf_node_as_block(node);
               fprintf(stderr, " b%u->b%d/b%d", blk->index,
                       blk->successors[0] ? (int)blk->successors[0]->index : -1,
                       blk->successors[1] ? (int)blk->successors[1]->index : -1);
            }
            fprintf(stderr, "\n");
         }
         continue;
      }

      nir_block *header = nir_cf_node_as_block(previous);
      /* A second per-lane break into the same loop exit stays refused.  With
       * "if (per_lane_condition) break;" and more body work after it, the lanes
       * that do not break fail to run the rest of the body, so sharing the exit
       * is unsound until the masked exit is implemented: record the breaking
       * lanes, keep looping for the rest, and materialise the exit phis from
       * the recorded masks. */
      if (lco_divif_role(plan, header->index, LCO_DIVIF_ROLE_HEADER) ||
          lco_divif_role(plan, then_exit->index, LCO_DIVIF_ROLE_THEN_EXIT) ||
          lco_divif_role(plan, else_entry->index,
                         LCO_DIVIF_ROLE_ELSE_ENTRY) ||
          (!early_exit &&
           lco_divif_role(plan, merge->index, LCO_DIVIF_ROLE_MERGE)) ||
          (early_exit &&
           (lco_divif_role(plan, exit_block->index, LCO_DIVIF_ROLE_EXIT) ||
            lco_divif_role(plan, preheader->index,
                           LCO_DIVIF_ROLE_PREHEADER)))) {
         /* Diagnostic for the "unsupported divergent if shape (plan index
          * conflict)" failure: name the block each side of the plan already
          * owns, so the shared block is visible. */
         if (lco_debug_enabled(LCO_DEBUG_DIVIF))
            fprintf(stderr,
                    "lco: divif conflict header=b%u thenExit=b%u elseEntry=b%u"
                    " merge=b%u early=%d byHeader=%d byThenExit=%d"
                    " byElseEntry=%d byMerge=%d byExit=%d byPreheader=%d\n",
                    header->index, then_exit->index, else_entry->index,
                    merge ? merge->index : 0xffffffffu, (int)early_exit,
                    lco_divif_role(plan, header->index,
                                   LCO_DIVIF_ROLE_HEADER) != NULL,
                    lco_divif_role(plan, then_exit->index,
                                   LCO_DIVIF_ROLE_THEN_EXIT) != NULL,
                    lco_divif_role(plan, else_entry->index,
                                   LCO_DIVIF_ROLE_ELSE_ENTRY) != NULL,
                    merge && lco_divif_role(plan, merge->index,
                                            LCO_DIVIF_ROLE_MERGE) != NULL,
                    exit_block &&
                       lco_divif_role(plan, exit_block->index,
                                      LCO_DIVIF_ROLE_EXIT) != NULL,
                    preheader &&
                       lco_divif_role(plan, preheader->index,
                                      LCO_DIVIF_ROLE_PREHEADER) != NULL);
         /* Record what collided, for the compile error, and (under
          * LCO_TRACE_DIVIF) name the owners of the exit and the preheader: a
          * second early exit into the same loop exit is the shape that cannot
          * be represented yet (the exit block's phis would need one value per
          * break point). */
         lco_divif_note_conflict(plan, header, then_exit, else_entry, merge,
                                 exit_block, preheader, early_exit);
         if (lco_debug_enabled(LCO_DEBUG_DIVIF)) {
            if (early_exit && exit_block &&
                lco_divif_role(plan, exit_block->index, LCO_DIVIF_ROLE_EXIT))
               fprintf(stderr,
                       "lco:   exit b%u already owned by the early exit of"
                       " b%u\n",
                       exit_block->index,
                       lco_divif_role(plan, exit_block->index,
                                      LCO_DIVIF_ROLE_EXIT)
                          ->header->index);
            if (early_exit && preheader &&
                lco_divif_role(plan, preheader->index,
                               LCO_DIVIF_ROLE_PREHEADER))
               fprintf(stderr,
                       "lco:   preheader b%u already owned by the early exit of"
                       " b%u\n",
                       preheader->index,
                       lco_divif_role(plan, preheader->index,
                                      LCO_DIVIF_ROLE_PREHEADER)
                          ->header->index);
         }
         return false;
      }

      struct lco_divergent_if_entry *entry =
         &plan->entries[plan->count++];
      *entry = (struct lco_divergent_if_entry){
         .nif = nif,
         .header = header,
         .then_entry = nir_if_first_then_block(nif),
         .then_exit = then_exit,
         .else_entry = else_entry,
         .merge = merge,
         .early_exit = early_exit,
         .mirror = mirror,
         .break_loop = break_loop,
         .exit_block = early_exit ? exit_block : NULL,
         .preheader = early_exit ? preheader : NULL,
         .found_mask = early_exit ? lco_temp(program, LCO_REG_LANE_MASK)
                                  : (struct lco_index){0},
         /* Plain scalar scratch: only found_mask itself must be a lane mask
          * (it is the per-lane select predicate), and the four-wide lane-mask
          * file already holds the parent/then/predicate working set. */
         .flag_tmp = early_exit ? lco_temp(program, LCO_REG_SGPR)
                                : (struct lco_index){0},
         /* A lane mask, not an ordinary scalar.  The whole-quad path fills it
          * with s_wqm_b32, whose only legal destination class is LANE_MASK
          * (lco_opcodes.py: "s_wqm_b32", defs=(LANE_MASK,)); allocating it as
          * SGPR makes the builder reject the emit with
          * LCO_BUILDER_INVALID_IR and the divergent-if fails.  The
          * non-whole-quad arm already stores a lane mask here (s_mov_b32 from
          * ctx.region_mask) and s_mov_b32 accepts LANE_MASK as a
          * destination, so the class is right for both. */
         .restore_mask = lco_temp(program, LCO_REG_LANE_MASK),
         .parent_mask = lco_temp(program, LCO_REG_LANE_MASK),
         .then_mask = lco_temp(program, LCO_REG_LANE_MASK),
         .else_mask = lco_temp(program, LCO_REG_LANE_MASK),
         .merge_mask = lco_temp(program, LCO_REG_LANE_MASK),
      };
      if (lco_debug_enabled(LCO_DEBUG_DIVIF))
         fprintf(stderr,
                 "lco: divif add header=b%u then=b%u thenExit=b%u else=b%u"
                 " merge=b%u early=%d mirror=%d exit=b%u preheader=b%u\n",
                 header->index, entry->then_entry->index, then_exit->index,
                 else_entry->index,
                 merge ? merge->index : 0xffffffffu, (int)early_exit,
                 (int)mirror, early_exit ? exit_block->index : 0xffffffffu,
                 early_exit ? entry->preheader->index : 0xffffffffu);
      if (!lco_divif_claim(plan, header->index, LCO_DIVIF_ROLE_HEADER, entry) ||
          !lco_divif_claim(plan, entry->then_entry->index,
                           LCO_DIVIF_ROLE_THEN_ENTRY, entry) ||
          !lco_divif_claim(plan, then_exit->index, LCO_DIVIF_ROLE_THEN_EXIT,
                           entry) ||
          !lco_divif_claim(plan, else_entry->index,
                           LCO_DIVIF_ROLE_ELSE_ENTRY, entry))
         return false;
      if (early_exit) {
         if (!lco_divif_claim(plan, exit_block->index, LCO_DIVIF_ROLE_EXIT,
                              entry) ||
             !lco_divif_claim(plan, entry->preheader->index,
                              LCO_DIVIF_ROLE_PREHEADER, entry))
            return false;
      } else if (!lco_divif_claim(plan, merge->index, LCO_DIVIF_ROLE_MERGE,
                                  entry)) {
         return false;
      }
   }
   return true;
}



/* The per-block role list that holds a block's divergent-loop roles. */
struct lco_divergent_loop_entry *
lco_divloop_role(const struct lco_divergent_loop_plan *plan, size_t block,
                 enum lco_divloop_role role)
{
   if (!plan || !plan->roles || block >= plan->block_count || (unsigned)role >= LCO_DIVLOOP_ROLE_COUNT)
      return NULL;
   return plan->roles[block][role];
}

bool
lco_divloop_claim(struct lco_divergent_loop_plan *plan, size_t block,
                  enum lco_divloop_role role,
                  struct lco_divergent_loop_entry *entry)
{
   if (!plan || !plan->roles || block >= plan->block_count || (unsigned)role >= LCO_DIVLOOP_ROLE_COUNT ||
       !entry || plan->roles[block][role])
      return false;
   plan->roles[block][role] = entry;
   return true;
}

struct lco_divergent_loop_entry *
lco_divloop_for_loop(const struct lco_divergent_loop_plan *plan,
                     const nir_loop *loop)
{
   if (!plan || !loop)
      return NULL;
   for (unsigned i = 0; i < plan->count; ++i)
      if (plan->entries[i].loop == loop)
         return &plan->entries[i];
   return NULL;
}

/* The per-block role list that holds a block's divergent-if roles. */
struct lco_divergent_if_entry *
lco_divif_role(const struct lco_divergent_if_plan *plan, size_t block,
               enum lco_divif_role role)
{
   if (!plan || !plan->roles || block >= plan->block_count || (unsigned)role >= LCO_DIVIF_ROLE_COUNT)
      return NULL;
   return plan->roles[block][role];
}

bool
lco_divif_claim(struct lco_divergent_if_plan *plan, size_t block,
                enum lco_divif_role role, struct lco_divergent_if_entry *entry)
{
   if (!plan || !plan->roles || block >= plan->block_count || (unsigned)role >= LCO_DIVIF_ROLE_COUNT ||
       !entry || plan->roles[block][role])
      return false;
   plan->roles[block][role] = entry;
   return true;
}

/* Shape census (LCO_SHAPE_CENSUS=1): which roles the selected program
 * populated, per region kind.  The plans keep one role list per block; the
 * census reports how many blocks own each role and which blocks own roles of
 * two different regions at once.  Analysis only: nothing here changes
 * emission. */

void
lco_divergent_shape_census(const struct lco_divergent_if_plan *ifs,
                           const struct lco_divergent_loop_plan *loops)
{
   if (!lco_flag_value(LCO_FLAG_SHAPE_CENSUS))
      return;
   if (ifs) {
      static const char *const if_names[] = {
         "header", "then_entry", "then_exit", "else_entry",
         "merge",  "exit",       "preheader",
      };
      unsigned hits[LCO_DIVIF_ROLE_COUNT] = {0};
      unsigned multi = 0;
      fprintf(stderr, "shape census: if");
      for (size_t b = 0; b < ifs->block_count; ++b) {
         unsigned owned = 0;
         for (unsigned r = 0; r < LCO_DIVIF_ROLE_COUNT; ++r)
            if (lco_divif_role(ifs, b, (enum lco_divif_role)r)) {
               ++hits[r];
               ++owned;
            }
         if (owned > 1)
            ++multi;
      }
      for (unsigned r = 0; r < LCO_DIVIF_ROLE_COUNT; ++r)
         fprintf(stderr, " %s=%u", if_names[r], hits[r]);
      fprintf(stderr, " multi=%u", multi);
      for (size_t b = 0; b < ifs->block_count; ++b) {
         unsigned owned = 0;
         for (unsigned r = 0; r < LCO_DIVIF_ROLE_COUNT; ++r)
            owned += lco_divif_role(ifs, b, (enum lco_divif_role)r) != NULL;
         if (owned < 2)
            continue;
         fprintf(stderr, " bb%zu(", b);
         for (unsigned r = 0; r < LCO_DIVIF_ROLE_COUNT; ++r)
            if (lco_divif_role(ifs, b, (enum lco_divif_role)r))
               fprintf(stderr, "%s ", if_names[r]);
         fprintf(stderr, ")");
      }
      fprintf(stderr, "\n");
   }
   if (loops) {
      /* The loop plan keeps one role list per block. */
      static const char *const loop_names[] = {
         "preheader", "branch", "break", "continue", "exit", "header", "continue_join",
      };
      unsigned hits[LCO_DIVLOOP_ROLE_COUNT] = {0};
      unsigned multi = 0;
      fprintf(stderr, "shape census: loop");
      for (size_t b = 0; b < loops->block_count; ++b) {
         unsigned owned = 0;
         for (unsigned r = 0; r < LCO_DIVLOOP_ROLE_COUNT; ++r)
            if (lco_divloop_role(loops, b, (enum lco_divloop_role)r)) {
               ++hits[r];
               ++owned;
            }
         if (owned > 1)
            ++multi;
      }
      for (unsigned r = 0; r < LCO_DIVLOOP_ROLE_COUNT; ++r)
         fprintf(stderr, " %s=%u", loop_names[r], hits[r]);
      fprintf(stderr, " multi=%u", multi);
      for (size_t b = 0; b < loops->block_count; ++b) {
         unsigned owned = 0;
         for (unsigned r = 0; r < LCO_DIVLOOP_ROLE_COUNT; ++r)
            owned += lco_divloop_role(loops, b, (enum lco_divloop_role)r) != NULL;
         if (owned < 2)
            continue;
         fprintf(stderr, " bb%zu(", b);
         for (unsigned r = 0; r < LCO_DIVLOOP_ROLE_COUNT; ++r)
            if (lco_divloop_role(loops, b, (enum lco_divloop_role)r))
               fprintf(stderr, "%s ", loop_names[r]);
         fprintf(stderr, ")");
      }
      fprintf(stderr, "\n");
   }
   fprintf(stderr, "shape census: ifs=%u loops=%u\n",
           ifs ? ifs->count : 0, loops ? loops->count : 0);
}

/* Name the first block another region already owns, so a rejected shape
 * reports what it collided with instead of "plan index conflict". */
static void
lco_divif_note_conflict(struct lco_divergent_if_plan *plan, nir_block *header,
                        nir_block *then_exit, nir_block *else_entry,
                        nir_block *merge, nir_block *exit_block,
                        nir_block *preheader, bool early_exit)
{
   if (plan->conflict[0])
      return;
   struct lco_divergent_if_entry *owner = NULL;
   const char *role = NULL;
   uint32_t block = 0;
   if ((owner = lco_divif_role(plan, header->index, LCO_DIVIF_ROLE_HEADER))) {
      role = "header";
      block = header->index;
   } else if ((owner = lco_divif_role(plan, then_exit->index,
                                      LCO_DIVIF_ROLE_THEN_EXIT))) {
      role = "then exit";
      block = then_exit->index;
   } else if ((owner = lco_divif_role(plan, else_entry->index,
                                      LCO_DIVIF_ROLE_ELSE_ENTRY))) {
      role = "else entry";
      block = else_entry->index;
   } else if (!early_exit && merge &&
              (owner = lco_divif_role(plan, merge->index,
                                      LCO_DIVIF_ROLE_MERGE))) {
      role = "merge";
      block = merge->index;
   } else if (early_exit && exit_block &&
              (owner = lco_divif_role(plan, exit_block->index,
                                      LCO_DIVIF_ROLE_EXIT))) {
      role = "early exit";
      block = exit_block->index;
   } else if (early_exit && preheader &&
              (owner = lco_divif_role(plan, preheader->index,
                                      LCO_DIVIF_ROLE_PREHEADER))) {
      role = "early-exit preheader";
      block = preheader->index;
   }
   if (owner)
      snprintf(plan->conflict, sizeof(plan->conflict),
               "block %u is already the %s of the divergent if at block %u",
               block, role, owner->header->index);
}

/* Only this specialized exit encodes its incoming edge with one flag bit. */
enum lco_status
lco_early_exit_phi_sources(nir_phi_instr *phi, nir_block *break_pred,
                           const nir_src **taken, const nir_src **other,
                           char *error, size_t error_size)
{
   nir_block *block = phi->instr.block;
   unsigned count = 0;
   bool distinct_other = false;
   *taken = NULL;
   *other = NULL;
   nir_foreach_phi_src(src, phi) {
      ++count;
      if (!src->pred || !nir_block_has_pred(block, src->pred))
         goto invalid;
      nir_foreach_phi_src(prior, phi) {
         if (prior == src)
            break;
         if (prior->pred == src->pred)
            goto invalid;
      }
      if (src->pred == break_pred)
         *taken = &src->src;
      else if (!*other)
         *other = &src->src;
      else
         distinct_other |= !nir_srcs_equal(**other, src->src);
   }
   if (count != nir_block_num_preds(block) || !*taken || !*other)
      goto invalid;
   if (distinct_other) {
      if (error && error_size)
         snprintf(error, error_size,
                  "early-exit block %u phi %%%u has %u sources with distinct fallback values",
                  block->index, phi->def.index, count);
      return LCO_ERROR_UNSUPPORTED;
   }
   return LCO_SUCCESS;

invalid:
   if (error && error_size)
      snprintf(error, error_size,
               "early-exit block %u phi %%%u has invalid predecessor identities",
               block->index, phi->def.index);
   return LCO_ERROR_INVALID_IR;
}

static void
plan_break_joins(struct lco_divergent_if_plan *plan, const struct lco_divergent_if_entry *split)
{
   /* An enclosing if can reconverge after this break. Keep its original
    * region but intersect it with the membership at the join, since a
    * lane in either arm may have left this iteration in the meantime. */
   for (nir_cf_node *node = split->nif->cf_node.parent;
        node && node != &split->break_loop->loop->cf_node; node = node->parent) {
      if (node->type != nir_cf_node_if)
         continue;
      nir_block *header = nir_cf_node_as_block(nir_cf_node_prev(node));
      struct lco_divergent_if_entry *parent =
         lco_divif_role(plan, header->index, LCO_DIVIF_ROLE_HEADER);
      if (parent)
         parent->surviving_lanes = split->break_loop->pending_mask;
   }
}

enum lco_status
lco_divergent_if_plan_build(struct lco_divergent_if_plan *plan,
                            nir_shader *nir, nir_function_impl *impl,
                            struct lco_program *program,
                            const struct lco_divergent_loop_plan *loops)
{
   memset(plan, 0, sizeof(*plan));
   plan->block_count = impl->num_blocks;
   if (!impl->num_blocks)
      return LCO_SUCCESS;

   plan->entries = calloc(impl->num_blocks, sizeof(*plan->entries));
   plan->roles = calloc(impl->num_blocks, sizeof(*plan->roles));
   if (!plan->entries || !plan->roles)
      return LCO_ERROR_OUT_OF_MEMORY;

   nir_divergence_analysis(nir);
   /* The early-exit fallback needs each loop's terminator list to decide
    * whether the loop plan will own the loop, and that list is only populated
    * by loop analysis. */
   nir_loop_analyze_impl(impl, nir_var_all, false);
   /* Diagnostic (LCO_TRACE_DIVIF=1): the whole block graph at plan time.  The
    * skip line names the arm entry/exit ids, but not where a stray successor
    * (an empty arm that jumps outside both arms) leads, so the plan needs its
    * own view of the graph. */
   if (lco_debug_enabled(LCO_DEBUG_DIVIF)) {
      nir_foreach_block(blk, impl) {
         fprintf(stderr, "lco: cfg b%u -> b%d/b%d\n", blk->index,
                 blk->successors[0] ? (int)blk->successors[0]->index : -1,
                 blk->successors[1] ? (int)blk->successors[1]->index : -1);
      }
   }
   /* The visitor only fails on a shape the plan cannot represent (a block
    * already claimed by another entry), never on an allocation. */
   if (!lco_divergent_if_plan_visit(plan, &impl->body, NULL, loops, program))
      return LCO_ERROR_UNSUPPORTED;
   for (unsigned r = 0; r < plan->count; ++r) {
      struct lco_divergent_if_entry *region = &plan->entries[r];
      if (region->break_loop)
         plan_break_joins(plan, region);
      if (!region->early_exit)
         continue;
      nir_foreach_instr(instr, region->exit_block)
         region->exit_phi_count += instr->type == nir_instr_type_phi;
      if (!region->exit_phi_count)
         continue;
      region->exit_phis = calloc(region->exit_phi_count, sizeof(*region->exit_phis));
      if (!region->exit_phis)
         return LCO_ERROR_OUT_OF_MEMORY;
      unsigned index = 0;
      nir_foreach_instr(instr, region->exit_block) {
         if (instr->type != nir_instr_type_phi)
            continue;
         struct lco_exit_phi *exit_phi = &region->exit_phis[index++];
         exit_phi->phi = nir_instr_as_phi(instr);
         enum lco_status status = lco_early_exit_phi_sources(
            exit_phi->phi, region->mirror ? region->else_entry : region->then_entry,
            &exit_phi->taken, &exit_phi->other, plan->conflict, sizeof(plan->conflict));
         if (status != LCO_SUCCESS)
            return status;
      }
   }
   return LCO_SUCCESS;
}


void
lco_divergent_if_plan_finish(struct lco_divergent_if_plan *plan)
{
   for (unsigned r = 0; r < plan->count; ++r)
      free(plan->entries[r].exit_phis);
   free(plan->entries);
   free(plan->roles);
   memset(plan, 0, sizeof(*plan));
}


static bool
lco_loop_is_switch_body(nir_loop *loop)
{
   if (loop->info->limiting_terminator)
      return false;
   nir_block *header = nir_loop_first_block(loop);
   if (!header)
      return false;
   nir_cf_node *first = nir_cf_node_next(&header->cf_node);
   if (!first || first->type != nir_cf_node_if)
      return false;
   nir_if *nif = nir_cf_node_as_if(first);
   nir_block *then_arm = nir_if_first_then_block(nif);
   nir_block *then_exit = nir_if_last_then_block(nif);
   return then_arm == then_exit && exec_list_is_empty(&then_exit->instr_list) &&
          nir_if_first_else_block(nif) != nir_if_last_else_block(nif);
}

static enum lco_status
lco_plan_one_loop(struct lco_divergent_loop_plan *plan, nir_loop *loop,
                  struct lco_program *program)
{
   if (!loop->divergent_break || nir_loop_has_continue_construct(loop))
      return LCO_SUCCESS;

   /* The loop's own header test, found structurally: the analysis reports
    * no terminator at all when the body sits inside the condition's arm. */
   struct lco_loop_condition condition;
   if (!lco_loop_condition(loop, &condition))
      return LCO_SUCCESS;
   nir_if *nif = condition.nif;
   nir_block *break_block = condition.break_block;
   nir_block *continue_block = condition.continue_from_then
                                  ? nir_if_first_then_block(nif)
                                  : nir_if_first_else_block(nif);
   nir_cf_node *branch_node = nir_cf_node_prev(&nif->cf_node);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *exit_block = nir_loop_successor_block(loop);

   /* Accept either condition polarity and either adjacent block order;
    * both are emitted after loop optimization. A uniform header can
    * still enclose a per-lane break, which needs the same pending mask. */
   if (!nir_block_ends_in_break(break_block) ||
       (!lco_list_has_inner_break(&loop->body, &nif->cf_node, exit_block) &&
        !nir_is_trivial_loop_if(nif, break_block)) ||
       !branch_node ||
       branch_node->type != nir_cf_node_block || !preheader || !exit_block)
      return LCO_SUCCESS;

   nir_block *branch = nir_cf_node_as_block(branch_node);
   const bool break_falls_through =
      branch->index + 1 == break_block->index &&
      break_block->index + 1 == continue_block->index;
   const bool continue_falls_through =
      branch->index + 1 == continue_block->index &&
      continue_block->index + 1 == break_block->index;
   if ((!break_falls_through && !continue_falls_through) ||
       (branch->successors[0] != break_block &&
        branch->successors[1] != break_block) ||
       (branch->successors[0] != continue_block &&
        branch->successors[1] != continue_block) ||
       plan->count >= plan->block_count ||
       lco_divloop_role(plan, preheader->index,
                        LCO_DIVLOOP_ROLE_PREHEADER) ||
       lco_divloop_role(plan, branch->index, LCO_DIVLOOP_ROLE_BRANCH) ||
       lco_divloop_role(plan, break_block->index,
                        LCO_DIVLOOP_ROLE_BREAK) ||
       lco_divloop_role(plan, continue_block->index,
                        LCO_DIVLOOP_ROLE_CONTINUE) ||
       lco_divloop_role(plan, exit_block->index, LCO_DIVLOOP_ROLE_EXIT))
      return LCO_SUCCESS;

   struct lco_divergent_loop_entry *entry =
      &plan->entries[plan->count++];
   *entry = (struct lco_divergent_loop_entry){
      .loop = loop,
      .nif = nif,
      .preheader = preheader,
      .branch = branch,
      .break_block = break_block,
      .continue_block = continue_block,
      .exit_block = exit_block,
      .branch_to_break = continue_falls_through,
      .break_on_true = !condition.continue_from_then,
      .restore_mask = lco_temp(program, LCO_REG_SGPR),
      .pending_mask = lco_temp(program, LCO_REG_SGPR),
   };
   /* Only continuing lanes reach the join after the reversed arms. */
   nir_cf_node *join = nir_cf_node_next(&nif->cf_node);
   if (continue_falls_through && nir_if_last_else_block(nif) == break_block &&
       join && join->type == nir_cf_node_block &&
       !lco_divloop_claim(plan, nir_cf_node_as_block(join)->index,
                          LCO_DIVLOOP_ROLE_CONTINUE_JOIN, entry))
      return LCO_ERROR_INVALID_IR;
   if (!lco_divloop_claim(plan, nir_loop_first_block(loop)->index, LCO_DIVLOOP_ROLE_HEADER, entry) ||
       !lco_divloop_claim(plan, preheader->index,
                          LCO_DIVLOOP_ROLE_PREHEADER, entry) ||
       !lco_divloop_claim(plan, branch->index, LCO_DIVLOOP_ROLE_BRANCH,
                          entry) ||
       !lco_divloop_claim(plan, break_block->index,
                          LCO_DIVLOOP_ROLE_BREAK, entry) ||
       !lco_divloop_claim(plan, continue_block->index,
                          LCO_DIVLOOP_ROLE_CONTINUE, entry) ||
       !lco_divloop_claim(plan, exit_block->index, LCO_DIVLOOP_ROLE_EXIT,
                          entry))
      return LCO_ERROR_INVALID_IR;
   return LCO_SUCCESS;
}

/* A fragment terminate inside a loop lets the lane mask reach zero while the
 * loop is still running; the loop terminator then has to leave the loop
 * instead of reading its condition, because a condition evaluated under an
 * empty mask is stale (the compare writes nothing). */
static bool
lco_cf_has_terminate(struct exec_list *list)
{
   foreach_list_typed (nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (lco_cf_has_terminate(&nif->then_list) ||
             lco_cf_has_terminate(&nif->else_list))
            return true;
         continue;
      }
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (lco_cf_has_terminate(&loop->body) ||
             lco_cf_has_terminate(&loop->continue_list))
            return true;
         continue;
      }
      if (node->type != nir_cf_node_block)
         continue;
      nir_block *block = nir_cf_node_as_block(node);
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         switch (nir_instr_as_intrinsic(instr)->intrinsic) {
         case nir_intrinsic_terminate:
         case nir_intrinsic_terminate_if:
            return true;
         default:
            break;
         }
      }
   }
   return false;
}


static enum lco_status
lco_divergent_loop_plan_visit(struct lco_divergent_loop_plan *plan,
                              struct exec_list *list,
                              struct lco_program *program, bool masked_exits)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      enum lco_status status;
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         status = lco_divergent_loop_plan_visit(plan, &nif->then_list, program, masked_exits);
         if (status == LCO_SUCCESS)
            status = lco_divergent_loop_plan_visit(plan, &nif->else_list, program, masked_exits);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         status = lco_divergent_loop_plan_visit(plan, &loop->body, program,
                                                masked_exits || lco_cf_has_terminate(&loop->body));
         if (status == LCO_SUCCESS)
            status = lco_divergent_loop_plan_visit(plan, &loop->continue_list, program, masked_exits);
         if (status != LCO_SUCCESS)
            return status;
         unsigned before = plan->count;
         status = lco_plan_one_loop(plan, loop, program);
         /* A switch with fall-through can leave through only part of the
          * wave. Its break requires an owned lane set (review N29). */
         if (status == LCO_SUCCESS && plan->count == before) {
            if (loop->divergent_break && lco_loop_is_switch_body(loop))
               return LCO_ERROR_UNSUPPORTED;
            if (program->uses_wqm) {
               if (!plan->wqm_blocks) {
                  plan->wqm_blocks = calloc(plan->block_count, sizeof(*plan->wqm_blocks));
                  if (!plan->wqm_blocks)
                     return LCO_ERROR_OUT_OF_MEMORY;
               }
               unsigned preheader = nir_loop_predecessor_block(loop)->index;
               unsigned exit = nir_loop_successor_block(loop)->index;
               plan->wqm_blocks[preheader].exit = &plan->wqm_blocks[exit];
               plan->wqm_blocks[exit].restores_parent = true;
            }
         }
      } else if (masked_exits && node->type == nir_cf_node_block) {
         nir_block *branch = nir_cf_node_as_block(node);
         if (!branch->successors[0] || !branch->successors[1])
            continue;
         for (unsigned i = 0; i < 2; ++i) {
            if (!nir_block_ends_in_break(branch->successors[i]))
               continue;
            if (!plan->masked_exits) {
               plan->masked_exits = calloc(plan->block_count, sizeof(*plan->masked_exits));
               if (!plan->masked_exits)
                  return LCO_ERROR_OUT_OF_MEMORY;
            }
            plan->masked_exits[branch->index] = branch->successors[i];
            break;
         }
         continue;
      } else {
         continue;
      }
      if (status != LCO_SUCCESS)
         return status;
   }
   return LCO_SUCCESS;
}


enum lco_status
lco_divergent_loop_plan_build(struct lco_divergent_loop_plan *plan,
                              nir_shader *nir, nir_function_impl *impl,
                              struct lco_program *program)
{
   memset(plan, 0, sizeof(*plan));
   plan->block_count = impl->num_blocks;
   if (!impl->num_blocks)
      return LCO_SUCCESS;

   plan->entries = calloc(impl->num_blocks, sizeof(*plan->entries));
   plan->roles = calloc(impl->num_blocks, sizeof(*plan->roles));
   if (!plan->entries || !plan->roles)
      return LCO_ERROR_OUT_OF_MEMORY;

   nir_divergence_analysis(nir);
   nir_loop_analyze_impl(impl, nir_var_all, false);
   return lco_divergent_loop_plan_visit(plan, &impl->body, program, false);
}


void
lco_divergent_loop_plan_finish(struct lco_divergent_loop_plan *plan)
{
   for (unsigned i = 0; i < plan->count; ++i)
      free(plan->entries[i].exit_words);
   free(plan->masked_exits);
   free(plan->wqm_blocks);
   free(plan->entries);
   free(plan->roles);
   memset(plan, 0, sizeof(*plan));
}


enum lco_status
lco_plan_loop_jump(const struct lco_divergent_if_plan *ifs,
                   const struct lco_divergent_loop_plan *loops,
                   nir_block *block, nir_jump_type type,
                   struct lco_loop_jump *jump)
{
   *jump = (struct lco_loop_jump){.target = block->successors[0]};
   if (type == nir_jump_break) {
      struct lco_divergent_if_entry *split =
         lco_divif_role(ifs, block->index, LCO_DIVIF_ROLE_THEN_EXIT);
      if (!split) {
         split = lco_divif_role(ifs, block->index, LCO_DIVIF_ROLE_ELSE_ENTRY);
         if (split && !split->mirror)
            split = NULL;
      }
      if (split && split->early_exit) {
         jump->deferred_exit = true;
         return LCO_SUCCESS;
      }
      if (split && split->break_loop) {
         jump->loop = split->break_loop;
         jump->split = split;
         jump->exit_when_empty = true;
      } else {
         jump->loop = lco_divloop_role(loops, block->index, LCO_DIVLOOP_ROLE_BREAK);
         jump->exit_when_empty = jump->loop && !jump->loop->branch_to_break;
      }
      if (jump->loop)
         jump->target = jump->loop->exit_block;
   }
   return jump->target ? LCO_SUCCESS : LCO_ERROR_UNSUPPORTED;
}


struct lco_index
lco_plan_break_members(struct lco_divergent_if_plan *plan,
                       const struct lco_loop_jump *jump, struct lco_index active,
                       const struct lco_program *program)
{
   const struct lco_divergent_loop_entry *loop = jump->loop;
   struct lco_divergent_if_entry *split = jump->split;
   if (!split)
      return loop->continue_mask;

   /* When this split partitions the whole pending set, its sibling
    * already is pending minus the breaking lanes. A nested partition
    * may cover fewer lanes, so preserve the other live loop members. */
   const struct lco_index parent = split->parent_mask;
   const struct lco_index taken = split->mirror ? split->else_mask : split->then_mask;
   struct lco_index remaining = split->mirror ? split->then_mask : split->else_mask;
   const struct lco_divergent_if_entry *previous =
      lco_divif_role(plan, split->header->index, LCO_DIVIF_ROLE_MERGE);
   const bool whole_loop = parent.kind == LCO_INDEX_TEMP &&
      (parent.value == loop->pending_mask.value ||
       (previous && previous->continuing_members.kind == LCO_INDEX_TEMP &&
        previous->continuing_members.value == loop->pending_mask.value &&
        parent.value == previous->else_mask.value));
   if (!whole_loop ||
       active.kind != LCO_INDEX_TEMP || active.value != taken.value ||
       program->uses_discard || program->uses_wqm) {
      remaining = (struct lco_index){.kind = LCO_INDEX_UNDEF};
   } else if (!split->mirror && split->else_entry == nir_if_last_else_block(split->nif) &&
              exec_list_is_empty(&split->else_entry->instr_list)) {
      /* The break edge publishes its sibling. When the wave skips the
       * break, taken is empty and pending already equals that sibling. */
      split->continuing_members = loop->pending_mask;
   }
   return remaining;
}

/* True when the CF tree rooted at `list` contains a geometry emitter at all;
 * the helper is only ever called on a loop body, where finding one means the
 * emission itself is loop-carried. */
static bool
lco_gs_loop_has_emit(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_emit_vertex:
            case nir_intrinsic_emit_vertex_with_counter:
            case nir_intrinsic_end_primitive:
            case nir_intrinsic_end_primitive_with_counter:
               return true;
            default:
               break;
            }
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (lco_gs_loop_has_emit(&nif->then_list) ||
             lco_gs_loop_has_emit(&nif->else_list))
            return true;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         /* The counting walk counts emits reached only from the continue
          * construct, so this rejection scan has to see them too; missing them
          * let a divergent emitter loop hidden in a continue construct reach
          * the counter check and take the machine down. */
         if (lco_gs_loop_has_emit(&loop->body) ||
             lco_gs_loop_has_emit(&loop->continue_list))
            return true;
      }
   }
   return false;
}


/* A planned exit retires lanes through the loop pending mask. */
static bool
lco_gs_loop_has_unplanned_exit(nir_loop *loop, const struct lco_divergent_loop_plan *plan)
{
   const struct lco_divergent_loop_entry *entry = lco_divloop_for_loop(plan, loop);
   list_for_each_entry(nir_loop_terminator, terminator,
                       &loop->info->loop_terminator_list,
                       loop_terminator_link) {
      if (terminator->nif->condition.ssa->divergent &&
          (!entry || entry->nif != terminator->nif))
         return true;
   }
   return false;
}


/* Check each enclosing loop, including exits outside the canonical plan. */
static bool
lco_gs_has_unplanned_emit_loop(struct exec_list *list,
                               const struct lco_divergent_loop_plan *plan)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (lco_gs_has_unplanned_emit_loop(&nif->then_list, plan) ||
             lco_gs_has_unplanned_emit_loop(&nif->else_list, plan))
            return true;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (lco_gs_has_unplanned_emit_loop(&loop->body, plan) ||
             lco_gs_has_unplanned_emit_loop(&loop->continue_list, plan))
            return true;
         if (lco_gs_loop_has_unplanned_exit(loop, plan) &&
             (lco_gs_loop_has_emit(&loop->body) ||
              lco_gs_loop_has_emit(&loop->continue_list)))
            return true;
      }
   }
   return false;
}

/* Whether a value is (transitively) a texture fetch result produced inside
 * `body`.  This NIR revision keeps no parent pointer on nir_def, so the walk
 * goes through nir_def_instr() and the nir_foreach_src() callback.  Values
 * defined outside the loop stop the walk: a fetch the hoisting pass moved to
 * the preheader is no longer the shape this refusal is about. */
static bool lco_def_depends_on_tex(nir_def *def, struct exec_list *body,
                                   unsigned depth);

static bool lco_cf_contains_block(struct exec_list *list, nir_block *block);

struct lco_tex_dep_state {
   struct exec_list *body;
   unsigned depth;
   bool found;
};

static bool
lco_tex_dep_cb(nir_src *src, void *data)
{
   struct lco_tex_dep_state *state = data;
   if (state->found || !src->ssa)
      return !state->found;
   if (lco_def_depends_on_tex(src->ssa, state->body, state->depth + 1)) {
      state->found = true;
      return false;
   }
   return true;
}

static bool
lco_def_depends_on_tex(nir_def *def, struct exec_list *body, unsigned depth)
{
   if (!def || depth > 64)
      return false;
   nir_instr *instr = nir_def_instr(def);
   if (!instr || !instr->block || !lco_cf_contains_block(body, instr->block))
      return false;
   if (instr->type == nir_instr_type_tex)
      return true;
   struct lco_tex_dep_state state = {
      .body = body, .depth = depth, .found = false};
   nir_foreach_src(instr, lco_tex_dep_cb, &state);
   return state.found;
}


/* Whether any runtime-count loop holds a terminate whose condition depends on
 * a texture fetch.  That shape wedges the gfx ring on LG200 even though the
 * shader terminates: measured with the minimal probe
 * tmp/gl-regress-20261014/r68-discard-probe stages c1/d3 - a real 2D texture
 * sampled inside "for (i = 0; i < ui_two; i++) { if (i > 0) if
 * (texture(...).x < 0.7) discard; }" hangs the ring (ring gfx timeout, no VM
 * fault, desktop frozen after the reset), while the same loop with a
 * varying-based discard (d5), the sample outside the loop (d6), or the sample
 * without a discard (d1) all complete.  Refuse the shape instead of
 * submitting a job that never retires. */
static bool
lco_loop_has_tex_terminate(struct exec_list *list)
{
   foreach_list_typed (nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (lco_loop_has_tex_terminate(&nif->then_list) ||
             lco_loop_has_tex_terminate(&nif->else_list))
            return true;
         continue;
      }
      if (node->type != nir_cf_node_loop)
         continue;
      nir_loop *loop = nir_cf_node_as_loop(node);
      if (lco_loop_has_tex_terminate(&loop->body) ||
          lco_loop_has_tex_terminate(&loop->continue_list))
         return true;
      nir_foreach_block_in_cf_node (block, &loop->cf_node) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_terminate_if)
               continue;
            if (lco_def_depends_on_tex(intr->src[0].ssa, &loop->body, 0))
               return true;
         }
      }
   }
   return false;
}

/* Whether a CF subtree holds `block`. */
static bool
lco_cf_contains_block(struct exec_list *list, nir_block *block)
{
   foreach_list_typed (nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (lco_cf_contains_block(&nif->then_list, block) ||
             lco_cf_contains_block(&nif->else_list, block))
            return true;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (lco_cf_contains_block(&loop->body, block) ||
             lco_cf_contains_block(&loop->continue_list, block))
            return true;
      } else if (node->type == nir_cf_node_block) {
         if (nir_cf_node_as_block(node) == block)
            return true;
      }
   }
   return false;
}

enum lco_status
lco_exec_plan_build(struct lco_divergent_loop_plan *loops, struct lco_divergent_if_plan *ifs,
                    nir_shader *nir, nir_function_impl *impl, struct lco_program *program,
                    char *error, size_t error_size)
{
   enum lco_status status = lco_divergent_loop_plan_build(loops, nir, impl, program);
   if (status != LCO_SUCCESS) {
      if (status == LCO_ERROR_UNSUPPORTED && lco_flag_value(LCO_FLAG_SHAPE_CENSUS))
         fprintf(stderr, "shape census: refused switch_break\n");
      if (error && error_size)
         snprintf(error, error_size, "%s", status == LCO_ERROR_UNSUPPORTED
                  ? "a per-lane break in a switch-shaped loop is not selectable: no loop plan owns its divergent exit"
                  : status == LCO_ERROR_INVALID_IR ? "conflicting block roles in the divergent loop plan"
                                                   : "out of memory building the divergent loop plan");
      lco_divergent_loop_plan_finish(loops);
      return status;
   }
   /* Capture each escaping value on its break edge before the if planner
    * binds the exit phis. Nested loops are visited inner first. */
   if (loops->count) {
      for (unsigned i = 0; i < loops->count; ++i)
         lco_convert_loop_to_lcssa(loops->entries[i].loop);
      nir_lower_all_phis_to_scalar(nir);
      nir_index_ssa_defs(impl);
   }
   status = lco_divergent_if_plan_build(ifs, nir, impl, program, loops);
   if (status != LCO_SUCCESS) {
      if (error && error_size)
         snprintf(error, error_size, status == LCO_ERROR_OUT_OF_MEMORY
                  ? "out of memory building the divergent if plan" : "divergent if plan failed (%s)",
                  ifs->conflict[0] ? ifs->conflict : "plan index conflict");
   } else if (nir->info.stage == MESA_SHADER_GEOMETRY && !lco_flag_value(LCO_FLAG_GS_ALLOW_DIVERGENT_EMIT_LOOP) &&
              lco_gs_has_unplanned_emit_loop(&impl->body, loops)) {
      if (lco_flag_value(LCO_FLAG_SHAPE_CENSUS))
         fprintf(stderr, "shape census: refused gs_emit\n");
      if (error && error_size)
         snprintf(error, error_size, "geometry emit loop has an unplanned per-lane exit");
      status = LCO_ERROR_UNSUPPORTED;
   } else if (!lco_flag_value(LCO_FLAG_ALLOW_TEX_DISCARD_LOOP) && lco_loop_has_tex_terminate(&impl->body)) {
      if (lco_flag_value(LCO_FLAG_SHAPE_CENSUS))
         fprintf(stderr, "shape census: refused texture_discard\n");
      if (error && error_size)
         snprintf(error, error_size, "a texture fetch that feeds a discard inside a runtime-count "
                  "loop wedges the LG200 gfx ring; the shader is refused");
      status = LCO_ERROR_UNSUPPORTED;
   }
   if (status == LCO_SUCCESS)
      lco_divergent_shape_census(ifs, loops);
   else {
      lco_divergent_if_plan_finish(ifs);
      lco_divergent_loop_plan_finish(loops);
   }
   return status;
}

/* Resolve both logical successors before choosing the physical fallthrough.
 * A loop that can retire every member branches on its continuing lanes. */
bool
lco_plan_branch(const struct lco_divergent_loop_plan *loops, const struct lco_divergent_if_plan *ifs,
                nir_block *block, struct lco_branch_plan *edge)
{
   *edge = (struct lco_branch_plan){.loop = lco_divloop_role(loops, block->index, LCO_DIVLOOP_ROLE_BRANCH)};
   if (edge->loop)
      return true;
   edge->fork = lco_divif_role(ifs, block->index, LCO_DIVIF_ROLE_HEADER);
   edge->condition = nir_block_get_following_if(block);
   if (!edge->condition || (edge->fork && edge->condition != edge->fork->nif))
      return false;
   edge->taken = nir_if_first_then_block(edge->condition);
   edge->otherwise = nir_if_first_else_block(edge->condition);
   nir_block *first = block->successors[0], *second = block->successors[1];
   if (!((edge->taken == first && edge->otherwise == second) ||
         (edge->taken == second && edge->otherwise == first)))
      return false;
   nir_block *exit = loops->masked_exits ? loops->masked_exits[block->index] : NULL;
   if (!edge->fork && exit) {
      if (exit != first && exit != second)
         return false;
      edge->masked_exit = true;
      edge->break_on_true = edge->taken == exit;
      edge->taken = first == exit ? second : first;
      edge->otherwise = exit;
   }
   return true;
}

/* Each lane can reach a loop result on a different iteration even if all
 * scalar operands of the phi are uniform within each iteration. */
bool
lco_exec_phi_is_per_lane(const struct lco_divergent_if_plan *ifs,
                         const struct lco_divergent_loop_plan *loops, const nir_block *block)
{
   for (nir_cf_node *node = block->cf_node.parent; node; node = node->parent)
      if (node->type == nir_cf_node_loop && nir_cf_node_as_loop(node)->divergent_break)
         return true;
   const struct lco_divergent_if_entry *exit = lco_divif_role(ifs, block->index, LCO_DIVIF_ROLE_EXIT);
   return (exit && exit->early_exit) || lco_divloop_role(loops, block->index, LCO_DIVLOOP_ROLE_EXIT);
}

const struct lco_divergent_if_entry *
lco_exec_phi_partition(const struct lco_divergent_if_plan *ifs, const struct lco_program *program,
                       const nir_block *block, unsigned edge_count)
{
   const struct lco_divergent_if_entry *region = lco_divif_role(ifs, block->index, LCO_DIVIF_ROLE_MERGE);
   if (!region || region->early_exit || region->break_loop ||
       region->surviving_lanes.kind != LCO_INDEX_UNDEF ||
       program->uses_discard || program->uses_wqm || edge_count != 2)
      return NULL;
   return region;
}
