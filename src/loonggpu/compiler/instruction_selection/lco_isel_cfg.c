/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_flags.h"
#include "lco_instruction_selection.h"
#include "lco_debug.h"

#include <stdio.h>
#include <stdlib.h>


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
 *
 * nir_lower_atomics produces the canonical form (a divergent condition whose
 * then arm is one direct break block, branched to from the block before it),
 * and that is what the loop plan models.  A loop may carry further per-lane
 * breaks, which are not this block: the early-exit plan owns those. */
static nir_loop_terminator *
lco_loop_condition_terminator(nir_loop *loop)
{
   if (!loop || !loop->info)
      return NULL;
   nir_loop_terminator *terminator;
   list_for_each_entry(nir_loop_terminator, terminator,
                       &loop->info->loop_terminator_list,
                       loop_terminator_link) {
      if (terminator->continue_from_then)
         continue;
      nir_if *nif = terminator->nif;
      nir_block *break_block = terminator->break_block;
      if (!nif || !break_block || break_block != nir_if_first_then_block(nif) ||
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

static bool
lco_loop_has_inner_break(nir_loop *loop)
{
   nir_block *exit_block = nir_loop_successor_block(loop);
   nir_block *header = nir_loop_first_block(loop);
   if (!exit_block || !header)
      return false;
   nir_cf_node *header_if = nir_cf_node_next(&header->cf_node);
   if (header_if && header_if->type != nir_cf_node_if)
      header_if = NULL;
   return lco_list_has_inner_break(&loop->body, header_if, exit_block);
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
   nir_cf_node *node = nir_cf_node_next(&header->cf_node);
   if (!node || node->type != nir_cf_node_if)
      return false;
   nir_if *nif = nir_cf_node_as_if(node);
   nir_block *then_last = nir_if_last_then_block(nif);
   nir_block *else_last = nir_if_last_else_block(nif);
   const bool then_breaks = nir_block_ends_in_break(then_last) &&
                            then_last->successors[0] == exit_block;
   const bool else_breaks = nir_block_ends_in_break(else_last) &&
                            else_last->successors[0] == exit_block;
   if (then_breaks == else_breaks)
      return false;
   out->nif = nif;
   out->continue_from_then = else_breaks;
   out->break_block = then_breaks ? then_last : else_last;
   out->continue_block = then_breaks ? else_last : then_last;
   return true;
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
         nir_cf_node_cf_tree_next(&then_exit->cf_node) == &else_entry->cf_node;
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
         header_condition.nif == nif && !header_condition.continue_from_then;
      bool per_lane_break = false;
      nir_loop *break_loop = NULL;
      if (!canonical && !structural_header_if && loop_exit && previous &&
          previous->type == nir_cf_node_block &&
          nir_if_first_then_block(nif) == then_exit &&
          lco_divif_ends_in_break(then_exit) &&
          then_exit->successors[0] == loop_exit &&
          !then_exit->successors[1] && !else_exit->successors[1] &&
          arms_adjacent && else_exit->successors[0] != loop_exit) {
         if (loop && lco_divloop_for_loop(loops, loop)) {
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
            per_lane_break = true;
            break_loop = loop;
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
            condition_terminator && condition_terminator->nif == nif;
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
            if (preheader) {
               early_exit = true;
               mirror = true;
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
         .per_lane_break = per_lane_break,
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
          * ctx.program->logical_exec) and s_mov_b32 accepts LANE_MASK as a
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
   if (!plan || !plan->roles || block >= plan->block_count)
      return NULL;
   const struct lco_divloop_role_slot *slots =
      &plan->roles[block * LCO_DIVLOOP_SLOTS_PER_BLOCK];
   for (unsigned i = 0; i < LCO_DIVLOOP_SLOTS_PER_BLOCK; ++i)
      if (slots[i].entry && slots[i].role == (uint8_t)role)
         return slots[i].entry;
   return NULL;
}

bool
lco_divloop_claim(struct lco_divergent_loop_plan *plan, size_t block,
                  enum lco_divloop_role role,
                  struct lco_divergent_loop_entry *entry)
{
   if (!plan || !plan->roles || block >= plan->block_count || !entry)
      return false;
   struct lco_divloop_role_slot *slots =
      &plan->roles[block * LCO_DIVLOOP_SLOTS_PER_BLOCK];
   for (unsigned i = 0; i < LCO_DIVLOOP_SLOTS_PER_BLOCK; ++i) {
      if (slots[i].entry && slots[i].role == (uint8_t)role)
         return false;
      if (!slots[i].entry) {
         slots[i].entry = entry;
         slots[i].role = (uint8_t)role;
         return true;
      }
   }
   return false;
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
   if (!plan || !plan->roles || block >= plan->block_count)
      return NULL;
   const struct lco_divif_role_slot *slots =
      &plan->roles[block * LCO_DIVIF_SLOTS_PER_BLOCK];
   for (unsigned i = 0; i < LCO_DIVIF_SLOTS_PER_BLOCK; ++i)
      if (slots[i].entry && slots[i].role == (uint8_t)role)
         return slots[i].entry;
   return NULL;
}

bool
lco_divif_claim(struct lco_divergent_if_plan *plan, size_t block,
                enum lco_divif_role role, struct lco_divergent_if_entry *entry)
{
   if (!plan || !plan->roles || block >= plan->block_count || !entry)
      return false;
   struct lco_divif_role_slot *slots =
      &plan->roles[block * LCO_DIVIF_SLOTS_PER_BLOCK];
   for (unsigned i = 0; i < LCO_DIVIF_SLOTS_PER_BLOCK; ++i) {
      /* One owner per (block, role): two regions claiming the same role would
       * each emit their mask work at the same block. */
      if (slots[i].entry && slots[i].role == (uint8_t)role)
         return false;
      if (!slots[i].entry) {
         slots[i].entry = entry;
         slots[i].role = (uint8_t)role;
         return true;
      }
   }
   return false;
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
      /* The if plan keeps one role list per block now, so the census reads the
       * roles instead of seven tables. */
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
         "preheader", "branch", "break", "continue", "exit",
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
   plan->roles = calloc(impl->num_blocks * LCO_DIVIF_SLOTS_PER_BLOCK,
                        sizeof(*plan->roles));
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
   return lco_divergent_if_plan_visit(plan, &impl->body, NULL, loops, program)
             ? LCO_SUCCESS
             : LCO_ERROR_UNSUPPORTED;
}


void
lco_divergent_if_plan_finish(struct lco_divergent_if_plan *plan)
{
   free(plan->entries);
   free(plan->roles);
   memset(plan, 0, sizeof(*plan));
}


static bool
lco_divergent_loop_plan_visit(struct lco_divergent_loop_plan *plan,
                              struct exec_list *list,
                              struct lco_program *program)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (!lco_divergent_loop_plan_visit(plan, &nif->then_list, program) ||
             !lco_divergent_loop_plan_visit(plan, &nif->else_list, program))
            return false;
         continue;
      }
      if (node->type != nir_cf_node_loop)
         continue;

      nir_loop *loop = nir_cf_node_as_loop(node);
      if (!lco_divergent_loop_plan_visit(plan, &loop->body, program) ||
          !lco_divergent_loop_plan_visit(plan, &loop->continue_list, program))
         return false;

      if (!loop->divergent_break || nir_loop_has_continue_construct(loop))
         continue;

      /* The loop's own header test, found structurally: the analysis reports
       * no terminator at all when the body sits inside the condition's arm. */
      struct lco_loop_condition condition;
      if (!lco_loop_condition(loop, &condition))
         continue;
      nir_if *nif = condition.nif;
      nir_block *break_block = condition.break_block;
      nir_block *continue_block = nir_if_first_else_block(nif);
      nir_cf_node *branch_node = nir_cf_node_prev(&nif->cf_node);
      nir_block *preheader = nir_loop_predecessor_block(loop);
      nir_block *exit_block = nir_loop_successor_block(loop);

      /* This is the canonical CAS retry shape generated by
       * nir_lower_atomics: the divergent condition's then arm is one direct
       * break block and the else arm continues to the loop back edge. */
      if (condition.continue_from_then ||
          break_block != nir_if_first_then_block(nif) ||
          !nir_block_ends_in_break(break_block) ||
          (!lco_loop_has_inner_break(loop) &&
           !nir_is_trivial_loop_if(nif, break_block)) ||
          !nif->condition.ssa->divergent || !branch_node ||
          branch_node->type != nir_cf_node_block || !preheader || !exit_block)
         continue;

      nir_block *branch = nir_cf_node_as_block(branch_node);
      if (branch->index + 1 != break_block->index ||
          break_block->index + 1 != continue_block->index ||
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
         continue;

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
         .restore_mask = lco_temp(program, LCO_REG_SGPR),
         .pending_mask = lco_temp(program, LCO_REG_SGPR),
      };
      /* The conflict check above proved every role free, so a refused claim
       * here would mean the slot list is too small. */
      if (!lco_divloop_claim(plan, preheader->index,
                             LCO_DIVLOOP_ROLE_PREHEADER, entry) ||
          !lco_divloop_claim(plan, branch->index, LCO_DIVLOOP_ROLE_BRANCH,
                             entry) ||
          !lco_divloop_claim(plan, break_block->index,
                             LCO_DIVLOOP_ROLE_BREAK, entry) ||
          !lco_divloop_claim(plan, continue_block->index,
                             LCO_DIVLOOP_ROLE_CONTINUE, entry) ||
          !lco_divloop_claim(plan, exit_block->index, LCO_DIVLOOP_ROLE_EXIT,
                             entry))
         return false;
   }
   return true;
}


bool
lco_divergent_loop_plan_build(struct lco_divergent_loop_plan *plan,
                              nir_shader *nir, nir_function_impl *impl,
                              struct lco_program *program)
{
   memset(plan, 0, sizeof(*plan));
   plan->block_count = impl->num_blocks;
   if (!impl->num_blocks)
      return true;

   plan->entries = calloc(impl->num_blocks, sizeof(*plan->entries));
   plan->roles = calloc(impl->num_blocks * LCO_DIVLOOP_SLOTS_PER_BLOCK,
                        sizeof(*plan->roles));
   if (!plan->entries || !plan->roles)
      return false;

   nir_divergence_analysis(nir);
   nir_loop_analyze_impl(impl, nir_var_all, false);
   return lco_divergent_loop_plan_visit(plan, &impl->body, program);
}


void
lco_divergent_loop_plan_finish(struct lco_divergent_loop_plan *plan)
{
   free(plan->entries);
   free(plan->roles);
   memset(plan, 0, sizeof(*plan));
}


bool
lco_phi_plan_build(struct lco_phi_plan *plan, nir_function_impl *impl,
                   char *error, size_t error_size)
{
   memset(plan, 0, sizeof(*plan));
   plan->block_count = impl->num_blocks;
   plan->by_block = calloc(impl->num_blocks, sizeof(*plan->by_block));
   if (impl->num_blocks && !plan->by_block)
      return false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_phi)
            continue;
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         if (plan->count == plan->capacity) {
            unsigned capacity = plan->capacity ? plan->capacity * 2 : 8;
            struct lco_phi_entry *entries =
               realloc(plan->entries, capacity * sizeof(*entries));
            if (!entries)
               return false;
            plan->entries = entries;
            plan->capacity = capacity;
         }
         struct lco_phi_entry *entry = &plan->entries[plan->count++];
          /* realloc does not zero new entries and every plan field is read
           * before it is written. */
         memset(entry, 0, sizeof(*entry));
         entry->phi = phi;
         entry->block = block;
         /* Use NIR predecessor indices while resolving SSA sources. Selection
          * may split an edge, so order by the selected predecessors afterwards.
          */
         {
            unsigned edges = 0;
            nir_foreach_phi_src(edge_src, phi) {
               if (edges == LCO_MAX_SRCS) {
                  edges = 0;
                  break;
               }
               uint32_t at = edges;
               while (at > 0 &&
                      entry->pred_index[at - 1] > edge_src->pred->index) {
                  entry->pred_index[at] = entry->pred_index[at - 1];
                  --at;
               }
               entry->pred_index[at] = edge_src->pred->index;
               ++edges;
            }
            entry->edge_count = edges;
         }

         unsigned src_index = 0;
         nir_foreach_phi_src(phi_src, phi) {
            if (lco_debug_enabled(LCO_DEBUG_CFG))
               fprintf(stderr, "loong: phi-plan phi=%%%u src%u pred=blk%u\n",
                       phi->def.index, src_index, phi_src->pred->index);
            struct lco_block_phis *block_phis =
               &plan->by_block[phi_src->pred->index];
            if (block_phis->count == block_phis->capacity) {
               unsigned capacity =
                  block_phis->capacity ? block_phis->capacity * 2 : 4;
               struct lco_block_phi_src *srcs =
                  realloc(block_phis->srcs,
                          capacity * sizeof(*srcs));
               if (!srcs)
                  return false;
               block_phis->srcs = srcs;
               block_phis->capacity = capacity;
            }
            block_phis->srcs[block_phis->count].entry = plan->count - 1;
            block_phis->srcs[block_phis->count].src_index = src_index;
            ++block_phis->count;
            ++src_index;
         }
      }
   }
   return true;
}


void
lco_phi_plan_order_sources(struct lco_phi_plan *plan)
{
   for (unsigned p = 0; p < plan->count; ++p) {
      struct lco_phi_entry *entry = &plan->entries[p];
      if (!entry->instruction)
         continue;

      /* Emit recipes can append a continuation whose index follows a loop's
       * latch. The CFG enumerates that latch first, even though NIR lists the
       * preheader first. Keep each incoming value attached to its actual edge.
       */
      for (unsigned i = 1; i < entry->edge_count; ++i) {
         struct lco_block *pred = entry->selected_pred[i];
         struct lco_index source = entry->instruction->srcs[i];
         unsigned j = i;
         while (j && entry->selected_pred[j - 1]->index > pred->index) {
            entry->selected_pred[j] = entry->selected_pred[j - 1];
            entry->instruction->srcs[j] = entry->instruction->srcs[j - 1];
            --j;
         }
         entry->selected_pred[j] = pred;
         entry->instruction->srcs[j] = source;
      }
   }
}

void
lco_phi_plan_finish(struct lco_phi_plan *plan)
{
   free(plan->entries);
   /* block_count is set before by_block is allocated, so a failed build can
    * reach finish with by_block == NULL; the loop must not dereference it. */
   if (plan->by_block) {
      for (unsigned b = 0; b < plan->block_count; ++b)
         free(plan->by_block[b].srcs);
   }
   free(plan->by_block);
   memset(plan, 0, sizeof(*plan));
}


enum lco_status
lco_select_phi(struct lco_isel_context *ctx, nir_phi_instr *phi,
               struct lco_phi_entry *entry, char *error, size_t error_size)
{
   /* Scalar NIR (lower_alu_to_scalar) keeps phi nodes scalar. */
   if (phi->def.num_components != 1 ||
       (phi->def.bit_size != 32 && phi->def.bit_size != 64 &&
        phi->def.bit_size != 16 && phi->def.bit_size != 1)) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "phi requires a supported scalar bit size");
   }
   struct lco_isel_value value = {
      .num_components = 1,
      .bit_size = phi->def.bit_size,
      .components = {entry->temp},
   };
   if (phi->def.bit_size == 64)
      value.components[1] = entry->temp_hi;
   if (!lco_set_ssa(ctx, &phi->def, value))
      return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                            "invalid phi SSA definition");
   return LCO_SUCCESS;
}


/* NIR-level uniform analysis: a def is uniform when it can only produce a
 * single value across lanes (constants, and ALUs over uniform sources).
 * Phi nodes are resolved optimistically (assume uniform) so uniform loop
 * induction variables keep SGPR temporaries and their conditions stay
 * selectable as SCC; non-uniform sources propagate downward. */
/* Per-instruction uniformity rule, shared by the worklist below.  Float ALUs
 * always vectorize in this compiler (the FS and VS float paths emit VOP), so
 * their results must never claim an SGPR phi class; the back-edge copy of a
 * float accumulator would otherwise lower to an unencodable scalar move. */
static uint8_t
lco_instr_uniformity(nir_instr *instr, const uint8_t *uniform)
{
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (nir_op_infos[alu->op].output_type == nir_type_float)
         return LCO_UNIFORM_NO;
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         if (!alu->src[i].src.ssa)
            continue;
         if (uniform[alu->src[i].src.ssa->index] == LCO_UNIFORM_NO)
            return LCO_UNIFORM_NO;
      }
      return LCO_UNIFORM_YES;
   }
   if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      nir_foreach_phi_src(src, phi) {
         if (uniform[src->src.ssa->index] == LCO_UNIFORM_NO)
            return LCO_UNIFORM_NO;
      }
      return LCO_UNIFORM_YES;
   }
   return LCO_UNIFORM_YES;
}


/* Grow the uniformity worklist on demand.  A def can change twice
 * (UNKNOWN -> YES -> NO), so the old fixed bound of one push per use could be
 * exceeded and overflowed the heap; the crash was a later free aborting with
 * "corrupted size vs. prev_size". */
static bool
lco_uniform_work_push(unsigned **work, unsigned *capacity, unsigned *tail,
                      unsigned value)
{
   if (*tail == *capacity) {
      unsigned grown = *capacity * 2u + 1u;
      unsigned *next = realloc(*work, grown * sizeof(*next));
      if (!next)
         return false;
      *work = next;
      *capacity = grown;
   }
   (*work)[(*tail)++] = value;
   return true;
}


static void
lco_analyze_uniformity(nir_function_impl *impl, uint8_t *uniform)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         uint8_t state;
         switch (instr->type) {
         case nir_instr_type_load_const:
         case nir_instr_type_undef:
            state = LCO_UNIFORM_YES;
            break;
         case nir_instr_type_tex:
            state = LCO_UNIFORM_NO;
            break;
         case nir_instr_type_intrinsic:
            state = nir_instr_as_intrinsic(instr)->intrinsic ==
                          nir_intrinsic_read_first_invocation
                       ? LCO_UNIFORM_YES
                       : LCO_UNIFORM_NO;
            break;
         default:
            continue;
         }
         nir_def *def = NULL;
         if (instr->type == nir_instr_type_load_const)
            def = &nir_instr_as_load_const(instr)->def;
         else if (instr->type == nir_instr_type_undef)
            def = &nir_instr_as_undef(instr)->def;
         else if (instr->type == nir_instr_type_tex)
            def = &nir_instr_as_tex(instr)->def;
         else if (instr->type == nir_instr_type_intrinsic)
            /* SSA index 0 is a valid destination, so it cannot stand for
             * "no destination"; ask the instruction instead. */
            def = nir_instr_def(instr);
         if (def)
            uniform[def->index] = state;
      }
   }

   /* Worklist from each definition to its users.  A def can only move
    * UNKNOWN/YES -> NO (once), so every use edge is processed at most once
    * and the analysis is linear in instructions + uses instead of rescanning
    * every block until nothing changes (R6-05). */
   if (!impl->ssa_alloc)
      return;
   unsigned instr_count = 0;
   nir_foreach_block(block, impl)
      nir_foreach_instr(instr, block)
         ++instr_count;
   if (!instr_count)
      return;

   nir_instr **instrs = malloc(instr_count * sizeof(*instrs));
   unsigned *use_start = calloc(impl->ssa_alloc + 1, sizeof(*use_start));
   if (!instrs || !use_start) {
      free(instrs);
      free(use_start);
      return;
   }

   unsigned n = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         instrs[n++] = instr;
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
               if (alu->src[i].src.ssa)
                  ++use_start[alu->src[i].src.ssa->index + 1];
            }
         } else if (instr->type == nir_instr_type_phi) {
            nir_phi_instr *phi = nir_instr_as_phi(instr);
            nir_foreach_phi_src(src, phi)
               ++use_start[src->src.ssa->index + 1];
         }
      }
   }
   for (unsigned s = 0; s < impl->ssa_alloc; ++s)
      use_start[s + 1] += use_start[s];
   const unsigned total_uses = use_start[impl->ssa_alloc];
   unsigned *users = total_uses ? malloc(total_uses * sizeof(*users)) : NULL;
   unsigned *fill = calloc(impl->ssa_alloc, sizeof(*fill));
   unsigned work_cap = instr_count + total_uses + 1u;
   unsigned *work = malloc(work_cap * sizeof(*work));
   if ((total_uses && !users) || !fill || !work) {
      free(instrs);
      free(use_start);
      free(users);
      free(fill);
      free(work);
      return;
   }

   n = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
               nir_def *src = alu->src[i].src.ssa;
               if (src)
                  users[use_start[src->index] + fill[src->index]++] = n;
            }
         } else if (instr->type == nir_instr_type_phi) {
            nir_phi_instr *phi = nir_instr_as_phi(instr);
            nir_foreach_phi_src(phi_src, phi) {
               nir_def *phi_def = phi_src->src.ssa;
               if (phi_def)
                  users[use_start[phi_def->index] + fill[phi_def->index]++] = n;
            }
         }
         ++n;
      }
   }

   unsigned head = 0;
   unsigned tail = 0;
   for (unsigned i = 0; i < instr_count; ++i) {
      if ((instrs[i]->type == nir_instr_type_alu ||
           instrs[i]->type == nir_instr_type_phi) &&
          !lco_uniform_work_push(&work, &work_cap, &tail, i))
         goto oom;
   }
   while (head < tail) {
      nir_instr *instr = instrs[work[head++]];
      nir_def *def = instr->type == nir_instr_type_alu
                        ? &nir_instr_as_alu(instr)->def
                        : &nir_instr_as_phi(instr)->def;
      const uint8_t state = lco_instr_uniformity(instr, uniform);
      if (uniform[def->index] == state)
         continue;
      uniform[def->index] = state;
      for (unsigned u = use_start[def->index]; u < use_start[def->index + 1]; ++u)
         if (!lco_uniform_work_push(&work, &work_cap, &tail, users[u]))
            goto oom;
   }

   free(instrs);
   free(use_start);
   free(users);
   free(fill);
   free(work);
   return;

oom:
   free(instrs);
   free(use_start);
   free(users);
   free(fill);
   free(work);
}


/* Loop-header phis of a loop whose break condition is divergent must stay
 * per-lane even when every written value is uniform: lanes stop executing
 * the body at different iterations, so the value that survives the loop
 * differs per lane (a constant seed halved j times ends at 254>>j, not one
 * wave-wide word).  The generic uniformity analysis cannot see this because
 * the SSA cycle only ever mentions uniform values. */
static bool
lco_phi_in_divergent_break_loop(nir_phi_instr *phi, nir_block *block)
{
   for (nir_cf_node *node = block->cf_node.parent; node;
        node = node->parent) {
      if (node->type == nir_cf_node_loop &&
          nir_cf_node_as_loop(node)->divergent_break)
         return true;
   }
   return false;
}


/* True when `block` is the exit block of an early-exit divergent if: its phis
 * are resolved per lane by the arm the lane took. */
static bool
lco_phi_in_early_exit_exit_block(struct lco_isel_context *ctx, nir_block *block)
{
   for (unsigned i = 0; i < ctx->divergent_if_plan.count; ++i) {
      const struct lco_divergent_if_entry *entry =
         &ctx->divergent_if_plan.entries[i];
      if (entry->early_exit && entry->exit_block == block)
         return true;
   }
   return false;
}


enum lco_status
lco_phi_preallocate_temps(struct lco_isel_context *ctx,
                          struct lco_phi_plan *plan, char *error,
                          size_t error_size)
{
   uint8_t *uniform =
      calloc(ctx->impl->ssa_alloc ? ctx->impl->ssa_alloc : 1, 1);
   if (ctx->impl->ssa_alloc && !uniform)
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "out of memory analyzing uniformity");
   lco_analyze_uniformity(ctx->impl, uniform);

   for (unsigned i = 0; i < plan->count; ++i) {
      struct lco_phi_entry *entry = &plan->entries[i];
      nir_phi_instr *phi = entry->phi;
      if (phi->def.num_components != 1 ||
          (phi->def.bit_size != 32 && phi->def.bit_size != 64 &&
           phi->def.bit_size != 16 && phi->def.bit_size != 1)) {
         free(uniform);
         return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                               "phi requires a supported scalar bit size");
      }
      /* A boolean phi that survives a loop back edge must be carried in the
       * data domain: an LG200 lane mask is cleared by the next vector
       * instruction, so a mask written at the back edge is already gone by the
       * time the body re-reads it.  Loop-carried booleans use a 0/0xffffffff
       * VGPR; phis whose value is consumed inside one block keep the cheaper
       * lane mask. */
      /* A phi in an early-exit loop exit block is materialised per lane
       * (which arm a lane took decides its value), so it can never be
       * uniform even when the analysis says so.  Without this it is planned
       * as an SGPR and lco_materialize_early_exit_phis refuses it with
       * "early-exit phi requires a per-lane temporary" - 11 graphicsfuzz
       * cases failed that way. */
      const bool per_lane =
         lco_phi_in_divergent_break_loop(phi, entry->block) ||
         lco_phi_in_early_exit_exit_block(ctx, entry->block);
      const enum lco_reg_class reg_class =
         phi->def.bit_size == 1
            ? (per_lane ? LCO_REG_VGPR : LCO_REG_LANE_MASK)
            : (uniform[phi->def.index] == LCO_UNIFORM_YES &&
               !phi->def.divergent && !per_lane
                  ? LCO_REG_SGPR
                  : LCO_REG_VGPR);
      entry->per_lane = per_lane;
      entry->temp = lco_temp(ctx->program, reg_class);
      if (phi->def.bit_size == 64)
         entry->temp_hi = lco_temp(ctx->program, reg_class);
   }
   free(uniform);
   return LCO_SUCCESS;
}


/* Can this phi become an instruction instead of one copy per edge?
 *
 * One 32-bit word in a vector, scalar or lane-mask register.  64-bit pairs
 * keep their own path (a pair is two words with an alignment contract), and a
 * per-lane phi - one inside a break loop or an early-exit arm - is materialised
 * per lane with selects, which is not a copy and so not this path either. */
static bool
lco_phi_can_be_instruction(const struct lco_phi_entry *entry)
{
   if (!entry || entry->per_lane || entry->phi->def.bit_size != 32)
      return false;
   if (entry->temp.reg_class != LCO_REG_VGPR &&
       entry->temp.reg_class != LCO_REG_SGPR &&
       entry->temp.reg_class != LCO_REG_LANE_MASK)
      return false;
   if (!entry->edge_count || entry->edge_count > LCO_MAX_SRCS)
      return false;
   if (lco_debug_enabled(LCO_DEBUG_CFG))
      fprintf(stderr, "loong: phi-candidate blk=%u edges=%u last_pred=%u class=%u bit=%u lane=%d\n",
              entry->block->index, entry->edge_count,
              entry->edge_count ? entry->pred_index[entry->edge_count - 1] : 0,
              (unsigned)entry->temp.reg_class, entry->phi->def.bit_size,
              (int)entry->per_lane);
   /* Default on; LCO_ISEL_PHI=0 falls back to the copies on every edge for
    * the flag matrix and for bisecting. */
   const char *phi_env = lco_flag_value(LCO_FLAG_ISEL_PHI);
   if (phi_env && phi_env[0] == 0x30)
      return false;
    /* Loop headers are included.  A header's last predecessor is the back
     * edge, which is selected *after* the header, so the phi has to be built
     * when the first edge is filled in and completed when the body is: that is
     * why the instruction is created here and each edge then writes its own
     * rank into it, instead of emitting one copy per edge.
     * LCO_ISEL_PHI_LOOPS=0 keeps the edge-copy-only shape for bisecting a
     * loop-carried value, and LCO_ISEL_PHI_FORWARD_ONLY restores the
     * "predecessors precede the join" restriction. */
   const char *loops_env = lco_flag_value(LCO_FLAG_ISEL_PHI_LOOPS);
   if (loops_env && loops_env[0] == 0x30)
      return false;
   if (lco_flag_enabled(LCO_FLAG_ISEL_PHI_FORWARD_ONLY))
      return entry->pred_index[entry->edge_count - 1] < entry->block->index;
   return true;
}

enum lco_status
lco_emit_phi_copies(struct lco_isel_context *ctx, nir_block *block,
                    struct lco_phi_plan *plan, char *error, size_t error_size)
{
   struct lco_block_phis *block_phis = &plan->by_block[block->index];
   if (lco_debug_enabled(LCO_DEBUG_CFG))
      fprintf(stderr, "loong: phi-copies blk=%u count=%u\n", block->index,
              block_phis->count);
   struct lco_index *scratch =
      malloc(block_phis->count * sizeof(*scratch));
   bool *valid = calloc(block_phis->count, sizeof(*valid));
   struct lco_index *sources =
      malloc(block_phis->count * sizeof(*sources));
   /* Entries whose copy is already emitted (a direct copy, or nothing at
    * all when the source is the destination). */
   bool *done = calloc(block_phis->count, sizeof(*done));
   unsigned *vgpr_idx = NULL;
   if (!scratch || !valid || !sources || !done) {
      free(scratch);
      free(valid);
      free(sources);
      free(done);
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to allocate phi copy scratch");
   }

   /* VGPR phi sources are conceptually read in parallel before any
    * destination is written, so they are emitted as one p_parallelcopy and
    * lowered with a post-RA cycle-breaking scratch register.  Scalar
    * classes first copy each source into a scratch temp so RA keeps every
    * source alive until all of them have been read. */

   /* Whether any scalar phi in this block reads a temporary that another
    * scalar phi of the same block writes.  That chain is a swap (x = phi(y),
    * y = phi(x)) whose sources must all be read before any destination is
    * written, so it needs the scratch temporary; everything else can write
    * its destination directly. */
   bool scalar_swap_risk = false;
   for (unsigned i = 0; i < block_phis->count && !scalar_swap_risk; ++i) {
      const struct lco_phi_entry *entry =
         &plan->entries[block_phis->srcs[i].entry];
      if (entry->temp.reg_class == LCO_REG_VGPR ||
          entry->phi->def.bit_size == 64)
         continue;
      nir_phi_src *source_edge = NULL;
      nir_foreach_phi_src(candidate, entry->phi) {
         if (candidate->pred == block) {
            source_edge = candidate;
            break;
         }
      }
      if (!source_edge)
         continue;
      struct lco_isel_value source;
      if (!lco_get_ssa(ctx, source_edge->src.ssa, &source))
         continue;
      const struct lco_index component = source.components[0];
      if (component.kind != LCO_INDEX_TEMP)
         continue;
      for (unsigned j = 0; j < block_phis->count; ++j) {
         const struct lco_phi_entry *other =
            &plan->entries[block_phis->srcs[j].entry];
         if (other->temp.reg_class == LCO_REG_VGPR ||
             other->phi->def.bit_size == 64)
            continue;
         if (other->temp.value == component.value &&
             other->temp.reg_class == component.reg_class) {
            scalar_swap_risk = true;
            break;
         }
      }
   }

   for (unsigned i = 0; i < block_phis->count; ++i) {
      struct lco_block_phi_src *phi_src = &block_phis->srcs[i];
      struct lco_phi_entry *entry = &plan->entries[phi_src->entry];
      nir_phi_instr *phi = entry->phi;
      nir_phi_src *src = NULL;
      nir_foreach_phi_src(candidate, phi) {
         if (candidate->pred == block) {
            src = candidate;
            break;
         }
      }
      if (!src)
         continue;
      struct lco_isel_value source;
      if (!lco_get_ssa(ctx, src->src.ssa, &source)) {
         free(scratch);
         free(valid);
         free(sources);
         free(done);
         free(vgpr_idx);
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "phi source is not selected");
      }
      struct lco_index src_component;
      enum lco_status status = lco_prepare_vop_source(
         ctx, source.components[0], &src_component, error, error_size);
      if (status != LCO_SUCCESS) {
         free(scratch);
         free(valid);
         free(sources);
         free(done);
         return status;
      }
      if (lco_phi_can_be_instruction(entry)) {
         unsigned rank = 0;
         while (rank < entry->edge_count &&
                entry->pred_index[rank] != (uint32_t)block->index)
            ++rank;
         if (rank == entry->edge_count)
            return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                                  "phi edge is not in the predecessor list");
         if (!entry->instruction) {
            struct lco_block *join = ctx->program->blocks[entry->block->index];
            struct lco_instr *phi_instr = lco_instr_create(LCO_OPCODE_P_PHI);
            if (!phi_instr || !lco_instr_set_def(phi_instr, 0, entry->temp) ||
                !lco_block_insert_instr_at(join, 0, phi_instr)) {
               free(scratch);
               free(valid);
               free(sources);
               return lco_isel_error(error, error_size,
                                     LCO_ERROR_OUT_OF_MEMORY,
                                     "failed to build a phi");
            }
            entry->instruction = phi_instr;
            if (lco_debug_enabled(LCO_DEBUG_CFG))
               fprintf(stderr, "loong: phi blk=%u edges=%u\n",
                       entry->block->index, entry->edge_count);
         }
         if (lco_debug_enabled(LCO_DEBUG_CFG))
            fprintf(stderr, "loong: phi-src blk=%u rank=%u dest_class=%u src_class=%u src_kind=%u\n",
                    entry->block->index, rank,
                    (unsigned)entry->temp.reg_class,
                    (unsigned)src_component.reg_class,
                    (unsigned)src_component.kind);
         if (!lco_instr_set_src(entry->instruction, rank, src_component)) {
            free(scratch);
            free(valid);
            free(sources);
            return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                                  "failed to add a phi source");
         }
         entry->selected_pred[rank] = ctx->builder.block;
         continue;
      }
      sources[i] = src_component;
      valid[i] = true;
      if (entry->phi->def.bit_size == 64) {
         /* Carry the high word too; scratch[i] holds it.  A 64-bit phi used
          * to select only {temp}, so its high word reached every consumer as
          * undef - the 64-bit scan/reduce "materialize a 64-bit VGPR pair"
          * failure. */
         struct lco_index hi_component;
         status = lco_prepare_vop_source(ctx, source.components[1],
                                         &hi_component, error, error_size);
         if (status != LCO_SUCCESS) {
            free(scratch);
            free(valid);
            free(sources);
            free(done);
            free(vgpr_idx);
            return status;
         }
         scratch[i] = hi_component;
         continue;
      }
      if (entry->temp.reg_class == LCO_REG_VGPR) {
         /* VGPR destinations go through a p_parallelcopy whose sources are
          * read in parallel; a scratch p_copy would only add a second
          * definition of the same SSA temp. */
         continue;
      }
      /* A source that already is the destination is a self-copy: there is
       * nothing to emit. */
      if (src_component.kind == LCO_INDEX_TEMP &&
          src_component.value == entry->temp.value &&
          src_component.reg_class == entry->temp.reg_class) {
         done[i] = true;
         continue;
      }
      /* No swap in this block: write the destination straight away, one
       * instruction instead of the two the scratch chain needs. */
      if (!scalar_swap_risk) {
         struct lco_instr *copy =
            lco_build_p_copy(&ctx->builder, entry->temp, src_component);
         if (!copy) {
            free(scratch);
            free(valid);
            free(sources);
            free(done);
            return lco_isel_error(error, error_size,
                                  LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to build a phi copy");
         }
         copy->is_phi_copy = true;
         done[i] = true;
         continue;
      }
      scratch[i] = lco_temp(ctx->program, entry->temp.reg_class);
      struct lco_instr *source_copy =
         lco_build_p_copy(&ctx->builder, scratch[i], src_component);
      if (!source_copy) {
         free(scratch);
         free(valid);
         free(sources);
         free(done);
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build a phi source copy");
      }
      source_copy->is_phi_copy = true;
   }
   /* VGPR phi copies share one post-RA parallel-copy pseudo so the lowering
    * pass can break copy cycles with a scratch register.  Scalar classes are
    * kept on the p_copy path. */
   unsigned vgpr_count = 0;
   for (unsigned i = 0; i < block_phis->count; ++i) {
      struct lco_block_phi_src *phi_src = &block_phis->srcs[i];
      struct lco_phi_entry *entry = &plan->entries[phi_src->entry];
      if (entry->temp.reg_class == LCO_REG_VGPR &&
          entry->phi->def.bit_size != 64)
         ++vgpr_count;
   }

   if (vgpr_count > 1) {
      vgpr_idx = malloc(vgpr_count * sizeof(*vgpr_idx));
      if (!vgpr_idx) {
         free(scratch);
         free(valid);
         free(sources);
         free(done);
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "out of memory indexing VGPR phi copies");
      }
      unsigned n = 0;
      for (unsigned i = 0; i < block_phis->count; ++i) {
         struct lco_block_phi_src *phi_src = &block_phis->srcs[i];
         struct lco_phi_entry *entry = &plan->entries[phi_src->entry];
         if (entry->temp.reg_class == LCO_REG_VGPR &&
             entry->phi->def.bit_size != 64)
            vgpr_idx[n++] = i;
      }
   }

   if (vgpr_count == 1) {
      for (unsigned i = 0; i < block_phis->count; ++i) {
         struct lco_block_phi_src *phi_src = &block_phis->srcs[i];
         struct lco_phi_entry *entry = &plan->entries[phi_src->entry];
         if (entry->temp.reg_class != LCO_REG_VGPR ||
             entry->phi->def.bit_size == 64)
            continue;
         if (valid[i] &&
             !lco_build_p_copy(&ctx->builder, entry->temp, sources[i])) {
            free(scratch);
            free(valid);
            free(sources);
            free(done);
            return lco_isel_error(error, error_size,
                                  LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to build a phi destination copy");
         }
      }
   } else if (vgpr_count >= 2) {
      /* A loop header can carry an unbounded number of live VGPR phis (one
       * per element of an array that stays live across the backedge), so
       * emit the parallel copies in groups that each fit one of the
       * fixed-width parallelcopy opcodes instead of dropping anything past
       * the first nine.  Groups never shrink to one entry (a width-1
       * group has no opcode): ten split as 5+5, so every group here is at
       * least two. */
      unsigned vgpr_emitted = 0;
      while (vgpr_emitted < vgpr_count) {
         const unsigned remaining = vgpr_count - vgpr_emitted;
         const unsigned group = remaining <= 9 ? remaining
                              : remaining == 10 ? 5 : 9;
         /* Pad groups of five to eight with identity copies so every group
          * fits one of the fixed-width parallelcopy opcodes. */
         const unsigned width = group <= 4 ? group : group <= 8 ? 8 : 9;
         struct lco_index dests[9] = {0};
         struct lco_index srcs[9] = {0};
         struct lco_instr *parallel = NULL;
         for (unsigned g = 0; g < group; ++g) {
            const unsigned i = vgpr_idx[vgpr_emitted + g];
            struct lco_block_phi_src *phi_src = &block_phis->srcs[i];
            struct lco_phi_entry *entry = &plan->entries[phi_src->entry];
            dests[g] = entry->temp;
            srcs[g] = valid[i] ? sources[i] : dests[g];
         }
         for (unsigned g = group; g < width; ++g) {
            /* Identity padding folds away in lco_lower_program; give each slot
             * its own temp so the parallel copy keeps unique defs.  A lane
             * whose source is its own definition is rejected before that
             * folding: the pre-RA validator reports 'use before definition' and
             * the register allocator cannot assign the temp.  Feeding the lane
             * lco_constant(0) instead makes the allocator report 'invalid
             * temporary definition group'.  The padding needs a form both
             * stages accept. */
            dests[g] = lco_temp(ctx->program, LCO_REG_VGPR);
            srcs[g] = dests[g];
         }
         bool ok;
         switch (width) {
         case 2:
            parallel = lco_build_p_parallelcopy2(&ctx->builder, dests[0], dests[1],
                                           srcs[0], srcs[1]);
            break;
         case 3:
            parallel = lco_build_p_parallelcopy3(&ctx->builder, dests[0], dests[1],
                                           dests[2], srcs[0], srcs[1], srcs[2]);
            break;
         case 4:
            parallel = lco_build_p_parallelcopy4(&ctx->builder, dests[0], dests[1],
                                           dests[2], dests[3], srcs[0], srcs[1],
                                           srcs[2], srcs[3]);
            break;
         case 8:
            parallel = lco_build_p_parallelcopy8(&ctx->builder, dests[0], dests[1],
                                           dests[2], dests[3], dests[4], dests[5],
                                           dests[6], dests[7], srcs[0], srcs[1],
                                           srcs[2], srcs[3], srcs[4], srcs[5],
                                           srcs[6], srcs[7]);
            break;
         default:
            parallel = lco_build_p_parallelcopy9(&ctx->builder, dests[0], dests[1],
                                           dests[2], dests[3], dests[4], dests[5],
                                           dests[6], dests[7], dests[8],
                                           srcs[0], srcs[1], srcs[2], srcs[3],
                                           srcs[4], srcs[5], srcs[6], srcs[7],
                                           srcs[8]);
            break;
         }
         if (!parallel) {
            free(scratch);
            free(valid);
            free(sources);
            free(done);
            free(vgpr_idx);
            return lco_isel_error(error, error_size,
                                  LCO_ERROR_OUT_OF_MEMORY,
                                  "failed to build parallel phi copies");
         }
         parallel->is_phi_copy = true;
         vgpr_emitted += group;
      }
      free(vgpr_idx);
   }

   /* A 64-bit phi carries two words: copy them as one aligned pair (VGPR) or
    * as two scalar copies (uniform SGPR).  They stay out of the 32-bit groups
    * above so the pair is never split across a parallel-copy boundary. */
   for (unsigned i = 0; i < block_phis->count; ++i) {
      struct lco_block_phi_src *phi_src = &block_phis->srcs[i];
      struct lco_phi_entry *entry = &plan->entries[phi_src->entry];
      if (entry->phi->def.bit_size != 64 || !valid[i])
         continue;
      bool ok;
      if (entry->temp.reg_class == LCO_REG_VGPR) {
         ok = lco_build_p_parallelcopy2(&ctx->builder, entry->temp,
                                        entry->temp_hi, sources[i],
                                        scratch[i]) != NULL;
      } else {
         ok = lco_build_p_copy(&ctx->builder, entry->temp, sources[i]) != NULL &&
              lco_build_p_copy(&ctx->builder, entry->temp_hi, scratch[i]) != NULL;
      }
      if (!ok) {
         free(scratch);
         free(valid);
         free(sources);
         free(done);
         free(vgpr_idx);
         return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build a 64-bit phi copy");
      }
   }

   for (unsigned i = 0; i < block_phis->count; ++i) {
      struct lco_block_phi_src *phi_src = &block_phis->srcs[i];
      struct lco_phi_entry *entry = &plan->entries[phi_src->entry];
      if (entry->temp.reg_class == LCO_REG_VGPR ||
          entry->phi->def.bit_size == 64 || !valid[i] || done[i])
         continue;
      struct lco_instr *destination_copy =
         lco_build_p_copy(&ctx->builder, entry->temp, scratch[i]);
      if (!destination_copy) {
         free(scratch);
         free(valid);
         free(sources);
         free(done);
         free(vgpr_idx);
         return lco_isel_error(error, error_size,
                               LCO_ERROR_OUT_OF_MEMORY,
                               "failed to build a phi destination copy");
      }
      destination_copy->is_phi_copy = true;
   }
   free(scratch);
   free(valid);
   free(sources);
   free(done);
   return LCO_SUCCESS;
}


/* break/continue jump selection. */
static enum lco_status
lco_select_loop_jump(struct lco_isel_context *ctx, nir_block *block,
                     nir_jump_instr *jump, bool *terminated, char *error,
                     size_t error_size)
{
   struct lco_divergent_if_entry *early_exit = NULL;
   if (block->index < ctx->divergent_if_plan.block_count) {
      early_exit = lco_divif_role(&ctx->divergent_if_plan, block->index,
                                  LCO_DIVIF_ROLE_THEN_EXIT);
      /* The mirror early-exit puts the per-lane break in the else arm,
       * which the planner registers as that entry's else entry.  Only the
       * mirror owner may suppress the jump; a plain else arm keeps its
       * ordinary break/continue handling. */
      if (!early_exit) {
         struct lco_divergent_if_entry *mirror_exit =
            lco_divif_role(&ctx->divergent_if_plan, block->index,
                           LCO_DIVIF_ROLE_ELSE_ENTRY);
         if (mirror_exit && mirror_exit->early_exit && mirror_exit->mirror)
            early_exit = mirror_exit;
      }
   }
   if (jump->type == nir_jump_break && early_exit &&
       early_exit->early_exit) {
      /* The header already recorded these lanes in the early-exit flag and
       * kept the parent mask live, so nothing branches or leaves the loop:
       * the arm falls through to the else entry and the whole wave keeps
       * looping.  Marking the block terminated suppresses both the break
       * branch and the predecessor phi copies, which the exit block
       * replaces with a per-lane materialisation. */
      *terminated = true;
      return LCO_SUCCESS;
   }

   /* The CFG successor of a break/continue block is the loop exit or
    * header; emit an unconditional branch there.  Phi copies for this
    * predecessor must precede the jump. */
   enum lco_status status =
      lco_emit_phi_copies(ctx, block, &ctx->phi_plan, error, error_size);
   if (status != LCO_SUCCESS)
      return status;

   /* P4: a per-lane break inside a loop the loop plan owns.  The break removes
    * its lanes from the loop's value and the wave keeps iterating for the
    * rest; the wave leaves the loop only when no lane is left in it.  The arm
    * falls through into the else entry, which installs the narrowed value, so
    * the rest of the iteration and the next iteration never see the broken
    * lanes again. */
   if (jump->type == nir_jump_break && early_exit &&
       early_exit->per_lane_break) {
      struct lco_divergent_loop_entry *brk =
         lco_divloop_for_loop(&ctx->divergent_loop_plan,
                              early_exit->break_loop);
      if (!brk) {
         return lco_isel_error(error, error_size, LCO_ERROR_INVALID_IR,
                               "per-lane break: the divergent loop plan does "
                               "not own the enclosing loop");
      }
      const struct lco_index remaining =
         lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_andn2_b32(&ctx->builder, remaining, brk->pending_mask,
                                 ctx->program->logical_exec) ||
          !lco_build_p_copy(&ctx->builder, brk->pending_mask, remaining) ||
          !lco_build_czb(&ctx->builder, brk->pending_mask,
                         lco_constant(brk->exit_block->index))) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_OUT_OF_MEMORY,
            "failed to emit the per-lane break masking");
      }
      ctx->program->logical_exec = brk->pending_mask;
      *terminated = true;
      return LCO_SUCCESS;
   }

   struct lco_divergent_loop_entry *divergent =
      lco_divloop_role(&ctx->divergent_loop_plan, block->index,
                       LCO_DIVLOOP_ROLE_BREAK);
   if (jump->type == nir_jump_break && divergent) {
      /* The lanes still active here are the tracked logical mask; a
       * scalar read of the active-mask special register is state
       * dependent and would not return the mask this loop installed. */
      const struct lco_index remaining =
         lco_temp(ctx->program, LCO_REG_SGPR);
      if (!lco_build_s_andn2_b32(&ctx->builder, remaining,
                                 divergent->pending_mask,
                                 ctx->program->logical_exec) ||
          !lco_build_p_copy(&ctx->builder, divergent->pending_mask,
                            remaining) ||
          !lco_build_czb(&ctx->builder, divergent->pending_mask,
                         lco_constant(divergent->exit_block->index))) {
         return lco_isel_error(
            error, error_size, LCO_ERROR_OUT_OF_MEMORY,
            "failed to emit divergent loop break masking");
      }
      *terminated = true;
      return LCO_SUCCESS;
   }
   if (!block->successors[0]) {
      return lco_isel_error(error, error_size, LCO_ERROR_UNSUPPORTED,
                            "break/continue jump has no successor");
   }
   if (!lco_build_b(&ctx->builder,
                    lco_constant(block->successors[0]->index))) {
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to emit a jump branch");
   }
   *terminated = true;
   return LCO_SUCCESS;
}

enum lco_status
lco_select_jump(struct lco_isel_context *ctx, nir_block *block,
                nir_jump_instr *jump, bool *terminated, char *error,
                size_t error_size)
{
   if (jump->type == nir_jump_break || jump->type == nir_jump_continue) {
      return lco_select_loop_jump(ctx, block, jump, terminated, error,
                                 error_size);
   }
   if (jump->type == nir_jump_return) {
      enum lco_status status =
         lco_emit_shader_export(ctx, error, error_size);
      if (status != LCO_SUCCESS)
         return status;
      if (!lco_build_exit(&ctx->builder)) {
         const enum lco_status builder_status =
            ctx->builder.error == LCO_BUILDER_OUT_OF_MEMORY
               ? LCO_ERROR_OUT_OF_MEMORY
               : LCO_ERROR_INVALID_IR;
         return lco_isel_error(error, error_size, builder_status,
                               "failed to append a return exit");
      }
      *terminated = true;
      return LCO_SUCCESS;
   }
   return lco_isel_errorf(error, error_size, LCO_ERROR_UNSUPPORTED,
                          "jump type %d is not supported", jump->type);
}


nir_if *
lco_find_if_recursive(struct exec_list *list, nir_block *s0, nir_block *s1)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *ifn = nir_cf_node_as_if(node);
         if ((nir_if_first_then_block(ifn) == s0 &&
              nir_if_first_else_block(ifn) == s1) ||
             (nir_if_first_then_block(ifn) == s1 &&
              nir_if_first_else_block(ifn) == s0))
            return ifn;
         nir_if *found = lco_find_if_recursive(&ifn->then_list, s0, s1);
         if (found)
            return found;
         found = lco_find_if_recursive(&ifn->else_list, s0, s1);
         if (found)
            return found;
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         nir_if *found = lco_find_if_recursive(&loop->body, s0, s1);
         if (found)
            return found;
         found = lco_find_if_recursive(&loop->continue_list, s0, s1);
         if (found)
            return found;
      }
   }
   return NULL;
}

