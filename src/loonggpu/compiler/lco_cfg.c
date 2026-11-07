/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_cfg.h"

#include <stdlib.h>
#include <string.h>

#include "lco_alloc_override.h"

bool
lco_cfg_bind_phi_join(struct lco_program *program, const struct lco_cfg *cfg, size_t join)
{
   if (!cfg->resolvable || cfg->block_count != program->block_count || join >= cfg->block_count)
      goto invalid;
   struct lco_block *block = program->blocks[join];
   const size_t first = cfg->pred_start[join];
   const size_t count = cfg->pred_start[join + 1] - first;
   if (count > UINT32_MAX || (!block->phi_join && program->last_phi_join == UINT32_MAX) ||
       (block->phi_join && count != block->phi_arguments))
      goto invalid;
   /* Validate every arm before publishing any identity. The predecessor
    * slice of a bound join is indexed by argument, independent of layout. */
   for (size_t arg = 0; arg < count; ++arg) {
      const uint32_t pred = cfg->preds[first + arg];
      if (pred >= cfg->block_count)
         goto invalid;
      const bool taken = cfg->succ[0][pred] == join && cfg->argument[pred][0] == arg;
      const bool other = cfg->succ[1][pred] == join && cfg->argument[pred][1] == arg;
      if (taken == other)
         goto invalid;
      const struct lco_phi_edge edge = program->blocks[pred]->phi_edge[other];
      if (edge.join != block->phi_join || (edge.join && edge.argument != arg))
         goto invalid;
   }
   if (!block->phi_join) {
      block->phi_join = ++program->last_phi_join;
      block->phi_arguments = count;
      for (size_t arg = 0; arg < count; ++arg) {
         uint32_t pred = cfg->preds[first + arg];
         unsigned arm = cfg->succ[0][pred] == join && cfg->argument[pred][0] == arg ? 0 : 1;
         program->blocks[pred]->phi_edge[arm] = (struct lco_phi_edge){block->phi_join, arg};
      }
   }
   return true;

invalid:
   program->failure = LCO_FAILURE_INVALID_IR;
   return false;
}

bool
lco_cfg_build(const struct lco_program *program, struct lco_cfg *cfg)
{
   memset(cfg, 0, sizeof(*cfg));
   cfg->resolvable = true;
   if (!program || !program->block_count)
      return false;

   const size_t blocks = program->block_count;
   cfg->block_count = blocks;
   cfg->succ[0] = calloc(blocks, sizeof(*cfg->succ[0]));
   cfg->succ[1] = calloc(blocks, sizeof(*cfg->succ[1]));
   cfg->edge_kind[0] = calloc(blocks, sizeof(*cfg->edge_kind[0]));
   cfg->edge_kind[1] = calloc(blocks, sizeof(*cfg->edge_kind[1]));
   cfg->preds = calloc(2 * blocks, sizeof(*cfg->preds));
   cfg->argument = calloc(blocks, sizeof(*cfg->argument));
   cfg->pred_start = calloc(blocks + 1, sizeof(*cfg->pred_start));
   cfg->reachable = calloc(blocks, sizeof(*cfg->reachable));
   if (!cfg->succ[0] || !cfg->succ[1] || !cfg->edge_kind[0] ||
       !cfg->edge_kind[1] || !cfg->preds || !cfg->pred_start ||
       !cfg->argument || !cfg->reachable) {
      /* The caller decides whether the build failure is fatal, but it must not
       * have to know which of the five arrays were allocated: finish here so
       * every partial build leaves a zeroed, safe-to-finish structure. */
      lco_cfg_finish(cfg);
      return false;
   }

   for (size_t b = 0; b < blocks; ++b) {
      uint32_t successors[2];
      if (!lco_block_successors(program, b, successors))
         cfg->resolvable = false;
      cfg->succ[0][b] = successors[0];
      cfg->succ[1][b] = successors[1];
      const struct lco_block *block = program->blocks[b];
      const struct lco_instr *last =
         block->instruction_count
            ? block->instructions[block->instruction_count - 1]
            : NULL;
      if (successors[0] != UINT32_MAX) {
         cfg->edge_kind[0][b] =
            last && last->opcode == LCO_OPCODE_B ? LCO_CFG_EDGE_BRANCH
            : last && (last->opcode == LCO_OPCODE_CB ||
                       last->opcode == LCO_OPCODE_CZB)
               ? LCO_CFG_EDGE_BRANCH
               : LCO_CFG_EDGE_FALLTHROUGH;
      }
      if (successors[1] != UINT32_MAX)
         cfg->edge_kind[1][b] = LCO_CFG_EDGE_FALLTHROUGH;
      for (unsigned s = 0; s < 2; ++s)
         if (successors[s] != UINT32_MAX)
            ++cfg->pred_start[successors[s] + 1];
   }
   for (size_t b = 1; b <= blocks; ++b)
      cfg->pred_start[b] += cfg->pred_start[b - 1];

   for (size_t b = 0; b < blocks; ++b) {
      const struct lco_block *block = program->blocks[b];
      if (block->phi_join && block->phi_arguments != cfg->pred_start[b + 1] - cfg->pred_start[b])
         cfg->resolvable = false;
   }

   /* Fill the predecessor lists with one more edge walk plus a per-destination
    * cursor, so the build stays linear in the number of edges. */
   uint32_t *cursor = calloc(blocks, sizeof(*cursor));
   if (!cursor) {
      lco_cfg_finish(cfg);
      return false;
   }
   memset(cfg->preds, 0xff, cfg->pred_start[blocks] * sizeof(*cfg->preds));
   for (size_t b = 0; b < blocks; ++b) {
      for (unsigned s = 0; s < 2; ++s) {
         const uint32_t succ = cfg->succ[s][b];
         if (succ == UINT32_MAX)
            continue;
         LCO_ASSERT(cursor[succ] <
                    cfg->pred_start[succ + 1] - cfg->pred_start[succ]);
         uint32_t argument = cursor[succ]++;
         const uint32_t join = program->blocks[succ]->phi_join;
         if (join) {
            const struct lco_phi_edge edge = program->blocks[b]->phi_edge[s];
            if (edge.join != join ||
                edge.argument >= cfg->pred_start[succ + 1] - cfg->pred_start[succ] ||
                cfg->preds[cfg->pred_start[succ] + edge.argument] != UINT32_MAX) {
               cfg->resolvable = false;
               continue;
            }
            argument = edge.argument;
         }
         cfg->preds[cfg->pred_start[succ] + argument] = (uint32_t)b;
         cfg->argument[b][s] = argument;
      }
   }
   if (!cfg->resolvable) {
      memset(cursor, 0, blocks * sizeof(*cursor));
      for (size_t b = 0; b < blocks; ++b) {
         for (unsigned s = 0; s < 2; ++s) {
            uint32_t succ = cfg->succ[s][b];
            if (succ != UINT32_MAX) {
               cfg->argument[b][s] = cursor[succ];
               cfg->preds[cfg->pred_start[succ] + cursor[succ]++] = b;
            }
         }
      }
   }
   free(cursor);

   cfg->reachable[0] = true;
   bool changed = true;
   while (changed) {
      changed = false;
      for (size_t b = 0; b < blocks; ++b) {
         if (!cfg->reachable[b])
            continue;
         for (unsigned s = 0; s < 2; ++s) {
            const uint32_t succ = cfg->succ[s][b];
            if (succ == UINT32_MAX || cfg->reachable[succ])
               continue;
            cfg->reachable[succ] = true;
            changed = true;
         }
      }
   }
   return true;
}

bool
lco_cfg_visit_phi_exit(const struct lco_cfg *cfg, struct lco_program *program,
                       uint32_t pred, lco_phi_slot_fn visit, void *data)
{
   if (!cfg->resolvable)
      return false;
   bool gate = false, coverage = false;
   for (unsigned slot = 0; slot < 2; ++slot) {
      uint32_t succ = cfg->succ[slot][pred];
      if (succ == UINT32_MAX)
         continue;
      const size_t begin = cfg->pred_start[succ];
      const size_t count = cfg->pred_start[succ + 1] - begin;
      const uint32_t ordinal = cfg->argument[pred][slot];
      if (ordinal >= count)
         return false;
      struct lco_block *block = program->blocks[succ];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *phi = block->instructions[i];
         if (!lco_opcode_infos[phi->opcode].is_phi)
            continue;
         if (!lco_phi_has_inputs(phi, count))
            return false;
         coverage |= phi->is_coverage_phi;
         gate |= phi->is_gate_phi || phi->defs[0].reg_class == LCO_REG_VGPR;
         if (!phi->is_gate_phi && !phi->is_coverage_phi && !visit(&phi->srcs[ordinal], data))
            return false;
      }
   }
   struct lco_block *block = program->blocks[pred];
   return (!gate || visit(&block->exit_gate, data)) &&
          (!coverage || visit(&block->exit_coverage, data));
}

bool
lco_cfg_build_checked(const struct lco_program *program, struct lco_cfg *cfg,
                      bool *oom, char *error, size_t error_size)
{
   if (oom)
      *oom = false;
   if (!lco_cfg_build(program, cfg)) {
      if (oom)
         *oom = true;
      if (error && error_size)
         snprintf(error, error_size, "out of memory building the control-flow graph");
      return false;
   }
   if (cfg->resolvable)
      return true;

   /* Revisit the terminators only on failure to name the first broken edge. */
   if (error && error_size) {
      snprintf(error, error_size, "inconsistent incoming phi edge");
      uint32_t successors[2];
      for (size_t b = 0; b < cfg->block_count; ++b) {
         if (!lco_block_successors(program, b, successors)) {
            snprintf(error, error_size, "invalid control-flow successor in block %zu", b);
            break;
         }
      }
   }
   lco_cfg_finish(cfg);
   return false;
}

void
lco_cfg_finish(struct lco_cfg *cfg)
{
   if (!cfg)
      return;
   free(cfg->succ[0]);
   free(cfg->succ[1]);
   free(cfg->edge_kind[0]);
   free(cfg->edge_kind[1]);
   free(cfg->preds);
   free(cfg->argument);
   free(cfg->pred_start);
   free(cfg->reachable);
   free(cfg->idom);
   free(cfg->depth);
   free(cfg->child_start);
   free(cfg->children);
   free(cfg->loop_depth);
   free(cfg->pdom);
   free(cfg->pdepth);
   free(cfg->conditional_depth);
   free(cfg->layout_order);
   free(cfg->layout_index);
   memset(cfg, 0, sizeof(*cfg));
}


static void
lco_cfg_postorder(const struct lco_cfg *cfg, uint32_t start, uint32_t *post,
                  size_t *post_count, bool *visited, uint32_t *stack,
                  size_t *iter);

enum lco_cfg_edge_kind
lco_cfg_edge_kind(const struct lco_cfg *cfg, size_t block, unsigned slot)
{
   if (!cfg || block >= cfg->block_count || slot > 1 || !cfg->edge_kind[slot])
      return LCO_CFG_EDGE_NONE;
   return (enum lco_cfg_edge_kind)cfg->edge_kind[slot][block];
}

bool
lco_cfg_compute_layout(struct lco_cfg *cfg)
{
   if (!cfg)
      return false;
   if (cfg->layout_valid)
      return true;
   if (!cfg->block_count) {
      cfg->layout_valid = true;
      return true;
   }
   if (!cfg->resolvable)
      return false;

   const size_t blocks = cfg->block_count;
   cfg->layout_order = malloc(blocks * sizeof(*cfg->layout_order));
   cfg->layout_index = malloc(blocks * sizeof(*cfg->layout_index));
   bool *visited = calloc(blocks, sizeof(*visited));
   uint32_t *post = malloc(blocks * sizeof(*post));
   uint32_t *stack = malloc(blocks * sizeof(*stack));
   size_t *iter = malloc(blocks * sizeof(*iter));
   if (!cfg->layout_order || !cfg->layout_index || !visited || !post ||
       !stack || !iter) {
      free(cfg->layout_order);
      free(cfg->layout_index);
      free(visited);
      free(post);
      free(stack);
      free(iter);
      cfg->layout_order = NULL;
      cfg->layout_index = NULL;
      return false;
   }

   size_t post_count = 0;
   lco_cfg_postorder(cfg, 0, post, &post_count, visited, stack, iter);
   size_t position = 0;
   /* Reverse postorder: a forward edge goes to a later position, a back edge
    * to an earlier one. */
   for (size_t i = post_count; i-- > 0;)
      cfg->layout_order[position++] = post[i];
   for (size_t b = 0; b < blocks; ++b)
      if (!visited[b])
         cfg->layout_order[position++] = (uint32_t)b;
   for (size_t i = 0; i < blocks; ++i)
      cfg->layout_index[cfg->layout_order[i]] = (uint32_t)i;
   cfg->layout_valid = true;

   free(visited);
   free(post);
   free(stack);
   free(iter);
   return true;
}
bool
lco_cfg_block_defines_temp(const struct lco_block *block, uint32_t temp)
{
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      for (unsigned d = 0; d < instr->num_defs; ++d)
         if (instr->defs[d].kind == LCO_INDEX_TEMP &&
             instr->defs[d].value == temp)
            return true;
   }
   return false;
}

/* Postorder via depth-first search with an explicit stack: the recursion depth
 * is bounded by the block count, which a deeply nested shader can push past the
 * C stack.  The scratch is allocated by the caller so an allocation failure is
 * reported instead of silently truncating the order.  \p stack and \p iter
 * must each hold \p cfg->block_count entries. */
static void
lco_cfg_postorder(const struct lco_cfg *cfg, uint32_t start, uint32_t *post,
                  size_t *post_count, bool *visited, uint32_t *stack,
                  size_t *iter)
{
   size_t sp = 0;
   if (visited[start])
      return;
   visited[start] = true;
   stack[sp] = start;
   iter[sp] = 0;
   ++sp;
   while (sp) {
      const uint32_t block = stack[sp - 1];
      if (iter[sp - 1] < 2) {
         const uint32_t succ = cfg->succ[iter[sp - 1]++][block];
         if (succ != UINT32_MAX && !visited[succ]) {
            visited[succ] = true;
            stack[sp] = succ;
            iter[sp] = 0;
            ++sp;
         }
      } else {
         --sp;
         post[(*post_count)++] = block;
      }
   }
}

/* Nearest common dominator of two nodes, walking the partially built tree by
 * reverse-postorder position (the classic Cooper-Harvey-Kennedy intersect). */
static uint32_t
lco_cfg_intersect(const uint32_t *tree, const size_t *rpo, uint32_t a,
                  uint32_t b)
{
   while (a != b) {
      while (rpo[a] > rpo[b])
         a = tree[a];
      while (rpo[b] > rpo[a])
         b = tree[b];
   }
   return a;
}

bool
lco_cfg_compute_dom_children(struct lco_cfg *cfg)
{
   if (cfg->child_start)
      return true;
   if (!cfg->idom && !lco_cfg_compute_idom(cfg))
      return false;
   const size_t blocks = cfg->block_count;
   uint32_t *start = calloc(blocks + 1, sizeof(*start));
   uint32_t *children = malloc(blocks * sizeof(*children));
   if (!start || !children) {
      free(start);
      free(children);
      return false;
   }
   for (size_t b = 1; b < blocks; ++b)
      if (cfg->idom[b] != UINT32_MAX)
         ++start[cfg->idom[b]];
   for (size_t b = 1; b <= blocks; ++b)
      start[b] += start[b - 1];
   /* Fill backwards so siblings stay in program order. Each parent's end
    * cursor becomes its start, with the final sentinel left at the total. */
   for (size_t b = blocks; --b > 0;)
      if (cfg->idom[b] != UINT32_MAX)
         children[--start[cfg->idom[b]]] = b;
   cfg->child_start = start;
   cfg->children = children;
   return true;
}

bool
lco_cfg_compute_idom(struct lco_cfg *cfg)
{
   const size_t blocks = cfg->block_count;
   if (!blocks || !cfg->resolvable)
      return false;

   if (cfg->idom)
      return true;

   cfg->idom = malloc(blocks * sizeof(*cfg->idom));
   cfg->depth = malloc(blocks * sizeof(*cfg->depth));
   bool *visited = calloc(blocks, sizeof(*visited));
   uint32_t *post = malloc(blocks * sizeof(*post));
   size_t *rpo = malloc(blocks * sizeof(*rpo));
   uint32_t *stack = malloc(blocks * sizeof(*stack));
   size_t *iter = malloc(blocks * sizeof(*iter));
   if (!cfg->idom || !cfg->depth || !visited || !post || !rpo || !stack ||
       !iter) {
      free(cfg->idom);
      free(cfg->depth);
      free(visited);
      free(post);
      free(rpo);
      free(stack);
      free(iter);
      cfg->idom = NULL;
      cfg->depth = NULL;
      return false;
   }

   size_t post_count = 0;
   lco_cfg_postorder(cfg, 0, post, &post_count, visited, stack, iter);
   for (size_t i = 0; i < post_count; ++i)
      rpo[post[i]] = post_count - 1 - i;
   for (size_t b = 0; b < blocks; ++b) {
      cfg->idom[b] = UINT32_MAX;
      cfg->depth[b] = 0;
   }
   cfg->idom[0] = 0;

   bool changed = true;
   while (changed) {
      changed = false;
      for (size_t i = post_count; i-- > 0;) {
         const uint32_t b = post[i];
         if (b == 0)
            continue;
         uint32_t new_idom = UINT32_MAX;
         for (size_t p = cfg->pred_start[b]; p < cfg->pred_start[b + 1]; ++p) {
            const uint32_t pred = cfg->preds[p];
            if (cfg->idom[pred] == UINT32_MAX)
               continue;
            new_idom = new_idom == UINT32_MAX
                          ? pred
                          : lco_cfg_intersect(cfg->idom, rpo, pred, new_idom);
         }
         if (new_idom != UINT32_MAX && cfg->idom[b] != new_idom) {
            cfg->idom[b] = new_idom;
            changed = true;
         }
      }
   }

   /* Depths in reverse postorder: a dominator precedes what it dominates. */
   for (size_t i = 0; i < post_count; ++i) {
      const uint32_t b = post[post_count - 1 - i];
      cfg->depth[b] = b == 0 ? 0 : cfg->depth[cfg->idom[b]] + 1;
   }
   free(visited);
   free(post);
   free(rpo);
   free(stack);
   free(iter);
   return true;
}

bool
lco_cfg_use_is_loop_carried(const struct lco_program *program,
                            const struct lco_cfg *cfg,
                            struct lco_index value, size_t def_block,
                            size_t use_block, size_t use_index)
{
   if (!program || !cfg || !cfg->succ[0] ||
       value.kind != LCO_INDEX_TEMP || def_block == SIZE_MAX ||
       use_block >= program->block_count)
      return false;
   const struct lco_block *use = program->blocks[use_block];
   if (!use || use_index > use->instruction_count)
      return false;

   for (size_t b = 0; b < program->block_count; ++b) {
      for (unsigned s = 0; s < 2; ++s) {
         const uint32_t header = cfg->succ[s][b];
         if (header == UINT32_MAX || header >= program->block_count ||
             !cfg->reachable[header] ||
             !lco_cfg_dominates(cfg, header, b))
            continue;
         if (lco_cfg_dominates(cfg, header, def_block))
            continue;
         if (!cfg->reachable[use_block] ||
             !lco_cfg_dominates(cfg, header, use_block))
            continue;
         /* A definition earlier in the use block already provides the value
          * on this path, so the read does not carry it across the back edge.
          * The lane-mask save is that shape: after a second definition inside
          * the loop it reads the just-defined mask. */
         bool defined_here = false;
         for (size_t p = 0; p < use_index && !defined_here; ++p) {
            const struct lco_instr *prev = use->instructions[p];
            for (unsigned d = 0; d < prev->num_defs; ++d)
               if (prev->defs[d].kind == LCO_INDEX_TEMP &&
                   prev->defs[d].value == value.value &&
                   prev->defs[d].reg_class == value.reg_class) {
                  defined_here = true;
                  break;
               }
         }
         if (!defined_here)
            return true;
      }
   }
   return false;
}


/* One summary for the consumers that would otherwise run the per-use query
 * above in their inner loops (RA pinning, loop-constant rematerialization and
 * the lane-mask spiller's pin prediction): the per-use query scans every block
 * and every edge for every use, while this pass discovers the loops once and
 * then scans the instructions once, plus one dominator walk per block.
 *
 * def_block is the first-definition block per temporary (UINT32_MAX for
 * "none"), as produced by lco_first_defs().  carried receives one flag per
 * temporary: true when some use re-reads a value defined outside the loop.
 *
 * The rule is exactly the per-use one: for the innermost loop header that
 * dominates the use block, the definition must not be dominated by that header,
 * and the use block must not define the temporary before the use.
 */
bool
lco_program_mark_loop_carried(const struct lco_program *program,
                              const uint32_t *def_block, bool *carried,
                              uint32_t *pin_end)
{
   if (!program || !def_block || !carried)
      return false;
   const uint32_t temp_count = program->next_temp;
   const size_t blocks = program->block_count;
   if (pin_end)
      for (uint32_t t = 0; t < temp_count; ++t)
         pin_end[t] = UINT32_MAX;
   if (!temp_count)
      return true;
   memset(carried, 0, temp_count * sizeof(*carried));

   struct lco_cfg cfg = {0};
   uint32_t *loop_header = NULL;
   uint32_t *nearest_header = NULL;
   uint32_t *last_def = NULL;
   uint32_t *last_def_gen = NULL;
   uint32_t *extent = NULL;
   uint32_t *block_end = NULL;
   uint32_t *loop_parent = NULL;
   bool *is_header = NULL;
   bool ok = false;

   if (!lco_cfg_build(program, &cfg) || !cfg.resolvable ||
       !lco_cfg_compute_idom(&cfg))
      goto done;
   loop_header = malloc(blocks * sizeof(*loop_header));
   nearest_header = malloc(blocks * sizeof(*nearest_header));
   is_header = calloc(blocks, sizeof(*is_header));
   last_def = malloc(temp_count * sizeof(*last_def));
   last_def_gen = calloc(temp_count, sizeof(*last_def_gen));
   if (pin_end) {
      extent = malloc(blocks * sizeof(*extent));
      block_end = malloc(blocks * sizeof(*block_end));
      loop_parent = malloc(blocks * sizeof(*loop_parent));
   }
   if (!loop_header || !nearest_header || !is_header || !last_def ||
       !last_def_gen ||
       (pin_end && (!extent || !block_end || !loop_parent)))
      goto done;
   if (!lco_cfg_compute_loops(&cfg, loop_header, loop_parent))
      goto done;

   /* The per-use query does not require the use to be in the natural loop:
    * a block after the loop is still dominated by the header, and a value
    * defined before the loop is live across every iteration on the way to it.
    * The innermost header on the dominator chain is the one the query would
    * pick; headers closer to the block cannot be less precise. */
   for (size_t b = 0; b < blocks; ++b) {
      if (loop_header[b] != UINT32_MAX)
         is_header[loop_header[b]] = true;
   }

   for (size_t b = 0; b < program->block_count; ++b) {
      nearest_header[b] = UINT32_MAX;
      if (!cfg.reachable[b] || cfg.idom[b] == UINT32_MAX)
         continue;
      uint32_t h = (uint32_t)b;
      while (h != UINT32_MAX) {
         if (is_header[h]) {
            nearest_header[b] = h;
            break;
         }
         if (cfg.idom[h] == h)
            break;
         h = cfg.idom[h];
      }
   }

   uint32_t generation = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const uint32_t header = nearest_header[b];
      if (header == UINT32_MAX)
         continue;
      /* Version the per-block "defined before this use" map instead of
       * clearing it once per block: clearing costs O(blocks * temps), where the
       * caller expects O(instructions). */
      if (++generation == 0) {
         memset(last_def_gen, 0, temp_count * sizeof(*last_def_gen));
         generation = 1;
      }
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         /* A store the spill inserted is where the parking lands, not a use
          * that needs the value carried across the back edge: it sits
          * immediately behind the definition, so the only register the
          * value needs is the one from that definition to that store.
          * Counting it as a use pinned every already-parked value to its
          * loop end, which kept its register for the rest of the loop and
          * made the next spill round propose it again - 843 "no reads"
          * refusals on matmul_q8_0_q8_1_s, and a carried set that stopped
          * falling at 243.  The store is marked is_spill_access where it
          * is built (lco_spill.c). */
         const bool spill_store = instr->is_spill_access;
         for (unsigned s = 0; s <= instr->num_srcs; ++s) {
            if (spill_store && s < instr->num_srcs)
               continue;
            const struct lco_index src = s == instr->num_srcs ? instr->gate : instr->srcs[s];
            if (src.kind != LCO_INDEX_TEMP || src.value >= temp_count ||
                carried[src.value] ||
                last_def_gen[src.value] == generation)
               continue;
            const uint32_t db = def_block[src.value];
            if (db != UINT32_MAX && lco_cfg_dominates(&cfg, header, db))
               continue;
            carried[src.value] = true;
         }
         /* Definitions are recorded after the sources: an instruction defines
          * its result for later instructions, not for its own operands. */
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind == LCO_INDEX_TEMP && def.value < temp_count) {
               last_def[def.value] = (uint32_t)i;
               last_def_gen[def.value] = generation;
            }
         }
      }
   }

   /* The carried set is final now.  Only a program that actually carries a
    * value needs the loop extents; the common shader has none and skips this. */
   bool any_carried = false;
   for (uint32_t t = 0; t < temp_count; ++t)
      if (carried[t]) {
         any_carried = true;
         break;
      }
   if (pin_end && any_carried) {
      uint32_t *outer_end = malloc(blocks * sizeof(*outer_end));
      if (!outer_end)
         goto done;
      for (size_t b = 0; b < blocks; ++b) {
         extent[b] = UINT32_MAX;
         outer_end[b] = UINT32_MAX;
      }

      /* Extent of each natural loop: the highest block index it contains, so a
       * forward walk releases the value only after the whole loop.  A block
       * contributes to its innermost loop and to every enclosing one;
       * loop_parent is the nesting chain recorded by lco_cfg_compute_loops,
       * which (unlike loop_header[], where a header labels itself) terminates. */
      for (size_t b = 0; b < blocks; ++b) {
         for (uint32_t x = loop_header[b]; x != UINT32_MAX; x = loop_parent[x])
            if (extent[x] == UINT32_MAX || b > extent[x])
               extent[x] = (uint32_t)b;
      }

      /* The interval of a block inside a loop ends with the outermost loop that
       * contains it; blocks outside every loop get no interval. */
      for (size_t h = 0; h < blocks; ++h) {
         if (!is_header[h])
            continue;
         for (uint32_t x = h; x != UINT32_MAX; x = loop_parent[x])
            if (extent[x] != UINT32_MAX &&
                (outer_end[h] == UINT32_MAX || extent[x] > outer_end[h]))
               outer_end[h] = extent[x];
      }
      for (size_t b = 0; b < blocks; ++b)
         block_end[b] = loop_header[b] != UINT32_MAX
                           ? outer_end[loop_header[b]]
                           : UINT32_MAX;
      free(outer_end);
   }

   /* A second scan turns the carried uses into the last block of the outermost
    * enclosing loop. */
   if (pin_end && any_carried) {
      for (size_t b = 0; b < blocks; ++b) {
         const uint32_t end = block_end[b];
         if (end == UINT32_MAX)
            continue;
         const struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            const struct lco_instr *instr = block->instructions[i];
            for (unsigned s = 0; s <= instr->num_srcs; ++s) {
               const struct lco_index src = s == instr->num_srcs ? instr->gate : instr->srcs[s];
               if (src.kind != LCO_INDEX_TEMP || src.value >= temp_count ||
                   !carried[src.value])
                  continue;
               if (pin_end[src.value] == UINT32_MAX ||
                   end > pin_end[src.value])
                  pin_end[src.value] = end;
            }
         }
      }
   }
   ok = true;

done:
   free(loop_header);
   free(nearest_header);
   free(last_def);
   free(last_def_gen);
   free(is_header);
   free(extent);
   free(block_end);
   free(loop_parent);
   lco_cfg_finish(&cfg);
   return ok;
}

bool
lco_cfg_dominates(const struct lco_cfg *cfg, size_t a, size_t b)
{
   if (!cfg || !cfg->idom || a >= cfg->block_count || b >= cfg->block_count)
      return false;
   /* The entry block has no immediate dominator, so the walk below would
    * report "the entry does not dominate itself".  Self-dominance is part of
    * the contract, so a definition in the entry block counts as available at
    * the entry.  An unreachable block answers false: it never runs, so nothing
    * is defined on its paths. */
   if (a == b)
      return cfg->reachable ? cfg->reachable[a] : true;
   if (cfg->idom[b] == UINT32_MAX)
      return false;
   while (cfg->depth[b] > cfg->depth[a])
      b = cfg->idom[b];
   return a == b;
}

/* The nearest block that dominates both.  Walks the dominator tree from the
 * deeper block up; SIZE_MAX when the graph has no dominator tree. */
size_t
lco_cfg_common_dominator(const struct lco_cfg *cfg, size_t a, size_t b)
{
   if (!cfg || !cfg->idom || !cfg->depth || a >= cfg->block_count ||
       b >= cfg->block_count || !cfg->reachable[a] || !cfg->reachable[b])
      return SIZE_MAX;
   while (a != b) {
      if (cfg->depth[a] > cfg->depth[b])
         a = cfg->idom[a];
      else if (cfg->depth[b] > cfg->depth[a])
         b = cfg->idom[b];
      else {
         a = cfg->idom[a];
         b = cfg->idom[b];
      }
   }
   return a;
}

bool
lco_cfg_reaches_scratch(const struct lco_cfg *cfg, size_t a, size_t b,
                        bool *seen, uint32_t *stack)
{
   /* An unresolvable graph and an out-of-range block answer "reaches": every
    * caller of this query is asking whether it must be careful. */
   if (!cfg || a >= cfg->block_count || b >= cfg->block_count)
      return true;
   if (!cfg->resolvable || !cfg->succ[0] || !seen || !stack)
      return true;
   if (a == b)
      return true;
   memset(seen, 0, cfg->block_count * sizeof(*seen));
   size_t top = 0;
   stack[top++] = (uint32_t)a;
   seen[a] = true;
   while (top) {
      const uint32_t block = stack[--top];
      for (unsigned s = 0; s < 2; ++s) {
         const uint32_t next = cfg->succ[s][block];
         if (next == UINT32_MAX || next >= cfg->block_count || seen[next])
            continue;
         if (next == b)
            return true;
         seen[next] = true;
         stack[top++] = next;
      }
   }
   return false;
}

/* The whole reachable set of one block, so a caller that asks "does this block
 * reach each of these readers" pays the traversal once instead of per reader.
 *
 * The spill pass asks exactly that: for one store site it tests up to
 * LCO_SPILL_SLOT_SLOTS slots times LCO_SPILL_SLOT_READERS readers, all from the
 * same block, and each query used to be a fresh DFS plus a memset over every
 * block (23 ms on mask_depth200, 4.3% of the compile).  Returns false when the
 * graph cannot answer (unresolvable, bad index, no scratch), and the caller then
 * keeps the conservative "may reach" answer. */
bool
lco_cfg_reachable_set(const struct lco_cfg *cfg, size_t from, bool *reach,
                      uint32_t *stack)
{
   if (!cfg || !reach || !stack || from >= cfg->block_count)
      return false;
   if (!cfg->resolvable || !cfg->succ[0])
      return false;
   memset(reach, 0, cfg->block_count * sizeof(*reach));
   size_t top = 0;
   reach[from] = true;
   stack[top++] = (uint32_t)from;
   while (top) {
      const uint32_t block = stack[--top];
      for (unsigned s = 0; s < 2; ++s) {
         const uint32_t next = cfg->succ[s][block];
         if (next == UINT32_MAX || next >= cfg->block_count || reach[next])
            continue;
         reach[next] = true;
         stack[top++] = next;
      }
   }
   return true;
}

bool
lco_cfg_reaches(const struct lco_cfg *cfg, size_t a, size_t b)
{
   if (!cfg || a >= cfg->block_count || b >= cfg->block_count)
      return true;
   bool *seen = calloc(cfg->block_count ? cfg->block_count : 1, sizeof(*seen));
   uint32_t *stack =
      calloc(cfg->block_count ? cfg->block_count : 1, sizeof(*stack));
   if (!seen || !stack) {
      free(seen);
      free(stack);
      return true;
   }
   const bool reaches = lco_cfg_reaches_scratch(cfg, a, b, seen, stack);
   free(seen);
   free(stack);
   return reaches;
}

static uint32_t
lco_cfg_cond_depth_rec(const struct lco_cfg *cfg, size_t block,
                       uint32_t *out)
{
   if (block >= cfg->block_count || !cfg->idom || !cfg->pdom)
      return 0;
   if (out[block] != UINT32_MAX)
      return out[block];
   const uint32_t parent = cfg->idom[block];
   if (parent == UINT32_MAX || parent == block) {
      out[block] = 0;
      return 0;
   }
   uint32_t depth = lco_cfg_cond_depth_rec(cfg, parent, out);
   if (cfg->succ[0][parent] != UINT32_MAX &&
       cfg->succ[1][parent] != UINT32_MAX &&
       cfg->pdom[parent] != block)
      ++depth;
   out[block] = depth;
   return depth;
}

bool
lco_cfg_compute_conditional_depth(struct lco_cfg *cfg)
{
   if (!cfg || !cfg->idom || !cfg->pdom || !cfg->block_count)
      return false;
   uint32_t *depths = malloc(cfg->block_count * sizeof(*depths));
   if (!depths)
      return false;
   for (size_t b = 0; b < cfg->block_count; ++b)
      depths[b] = UINT32_MAX;
   for (size_t b = 0; b < cfg->block_count; ++b)
      lco_cfg_cond_depth_rec(cfg, b, depths);
   free(cfg->conditional_depth);
   cfg->conditional_depth = depths;
   return true;
}

uint32_t
lco_cfg_conditional_depth(const struct lco_cfg *cfg, size_t block)
{
   if (!cfg || !cfg->conditional_depth || block >= cfg->block_count)
      return 0;
   return cfg->conditional_depth[block];
}

bool
lco_cfg_compute_loop_depth(struct lco_cfg *cfg)
{
   if (!cfg || !cfg->idom || !cfg->block_count)
      return false;
   uint32_t *depths = calloc(cfg->block_count, sizeof(*depths));
   bool *visited = calloc(cfg->block_count, sizeof(*visited));
   uint32_t *stack = malloc(cfg->block_count * sizeof(*stack));
   if (!depths || !visited || !stack) {
      free(depths);
      free(visited);
      free(stack);
      return false;
   }
   for (size_t header = 0; header < cfg->block_count; ++header) {
      bool is_header = false;
      for (size_t p = cfg->pred_start[header];
           p < cfg->pred_start[header + 1]; ++p)
         if (lco_cfg_dominates(cfg, header, cfg->preds[p])) {
            is_header = true;
            break;
         }
      if (!is_header)
         continue;
      memset(visited, 0, cfg->block_count * sizeof(*visited));
      visited[header] = true;
      ++depths[header];
      size_t top = 0;
      for (size_t p = cfg->pred_start[header];
           p < cfg->pred_start[header + 1]; ++p) {
         const uint32_t latch = cfg->preds[p];
         if (!visited[latch] && lco_cfg_dominates(cfg, header, latch)) {
            visited[latch] = true;
            stack[top++] = latch;
         }
      }
      while (top) {
         const uint32_t block = stack[--top];
         ++depths[block];
         for (size_t p = cfg->pred_start[block];
              p < cfg->pred_start[block + 1]; ++p) {
            const uint32_t pred = cfg->preds[p];
            if (cfg->reachable[pred] && !visited[pred]) {
               visited[pred] = true;
               stack[top++] = pred;
            }
         }
      }
   }
   free(visited);
   free(stack);
   free(cfg->loop_depth);
   cfg->loop_depth = depths;
   return true;
}

uint32_t
lco_cfg_loop_depth(const struct lco_cfg *cfg, size_t block)
{
   if (!cfg || !cfg->loop_depth || block >= cfg->block_count)
      return 0;
   return cfg->loop_depth[block];
}

uint32_t
lco_cfg_mask_depth(const struct lco_cfg *cfg, size_t block)
{
   if (!cfg || block >= cfg->block_count)
      return 0;
   const uint32_t conditional = lco_cfg_conditional_depth(cfg, block);
   const uint32_t loop = lco_cfg_loop_depth(cfg, block);
   return conditional > UINT32_MAX - loop ? UINT32_MAX : conditional + loop;
}

uint32_t
lco_cfg_max_mask_depth(const struct lco_cfg *cfg)
{
   if (!cfg)
      return 0;
   uint32_t maximum = 0;
   for (size_t b = 0; b < cfg->block_count; ++b) {
      const uint32_t depth = lco_cfg_mask_depth(cfg, b);
      if (depth > maximum)
         maximum = depth;
   }
   return maximum;
}
enum lco_block_kind
lco_cfg_block_kind(const struct lco_cfg *cfg, size_t block)
{
   if (!cfg || !cfg->idom || !cfg->succ[0] || block >= cfg->block_count)
      return LCO_BLOCK_OTHER;
   if (block == 0)
      return LCO_BLOCK_ENTRY;
   const bool has_successor = cfg->succ[0][block] != UINT32_MAX ||
                              cfg->succ[1][block] != UINT32_MAX;
   if (!has_successor)
      return LCO_BLOCK_EXIT;

   /* A back edge is an edge whose target dominates its source. */
   for (size_t p = cfg->pred_start[block]; p < cfg->pred_start[block + 1]; ++p)
      if (lco_cfg_dominates(cfg, block, cfg->preds[p]))
         return LCO_BLOCK_LOOP_HEADER;
   for (unsigned s = 0; s < 2; ++s) {
      const uint32_t target = cfg->succ[s][block];
      if (target != UINT32_MAX && lco_cfg_dominates(cfg, target, block))
         return LCO_BLOCK_LOOP_LATCH;
   }
   if (cfg->pred_start[block + 1] - cfg->pred_start[block] > 1)
      return LCO_BLOCK_MERGE;
   return LCO_BLOCK_OTHER;
}

struct lco_cfg_back_edge {
   uint32_t latch;
   uint32_t header;
   uint32_t depth;
   uint8_t slot;
};

static int
lco_cfg_back_edge_cmp(const void *a, const void *b)
{
   const struct lco_cfg_back_edge *x = a;
   const struct lco_cfg_back_edge *y = b;
   if (x->depth != y->depth)
      return x->depth > y->depth ? -1 : 1;
   if (x->latch != y->latch)
      return x->latch < y->latch ? -1 : 1;
   return x->slot < y->slot ? -1 : x->slot > y->slot;
}

bool
lco_cfg_compute_loops(struct lco_cfg *cfg, uint32_t *loop_header,
                      uint32_t *loop_parent)
{
   if (!cfg || !loop_header || !cfg->block_count)
      return false;
   if (!cfg->idom && !lco_cfg_compute_idom(cfg))
      return false;

   const size_t blocks = cfg->block_count;
   for (size_t b = 0; b < blocks; ++b) {
      loop_header[b] = UINT32_MAX;
      if (loop_parent)
         loop_parent[b] = UINT32_MAX;
   }

   /* Collect the back edges in one pass: a chain of blocks has depth
    * O(blocks), so scanning every block at every dominator depth is quadratic
    * even when the loops are all sequential. */
   struct lco_cfg_back_edge *edges =
      malloc(blocks * 2 * sizeof(*edges));
   bool *in_loop = calloc(blocks, sizeof(*in_loop));
   uint32_t *stack = malloc(blocks * sizeof(*stack));
   if (!edges || !in_loop || !stack) {
      free(edges);
      free(in_loop);
      free(stack);
      return false;
   }
   size_t edge_count = 0;
   for (size_t b = 0; b < blocks; ++b) {
      if (cfg->idom[b] == UINT32_MAX)
         continue;
      for (unsigned s = 0; s < 2; ++s) {
         const uint32_t header = cfg->succ[s][b];
         if (header == UINT32_MAX || header >= blocks ||
             !lco_cfg_dominates(cfg, header, b))
            continue;
         edges[edge_count++] = (struct lco_cfg_back_edge){
            .latch = (uint32_t)b,
            .header = header,
            .depth = cfg->depth[header],
            .slot = (uint8_t)s,
         };
      }
   }
   qsort(edges, edge_count, sizeof(*edges), lco_cfg_back_edge_cmp);

   /* Headers are visited deepest first so an inner loop claims its blocks
    * before the outer loop that contains it would label them. */
   for (size_t e = 0; e < edge_count; ++e) {
      const uint32_t b = edges[e].latch;
      const uint32_t header = edges[e].header;

      /* Natural loop of the back edge b -> header: walk predecessors from the
       * latch and stop at the header. */
      memset(in_loop, 0, blocks * sizeof(*in_loop));
      size_t count = 0;
      in_loop[b] = true;
      in_loop[header] = true;
      stack[count++] = b;
      while (count) {
         const uint32_t node = stack[--count];
         if (node == header)
            continue;
         for (size_t p = cfg->pred_start[node];
              p < cfg->pred_start[node + 1]; ++p) {
            const uint32_t pred = cfg->preds[p];
            if (in_loop[pred])
               continue;
            in_loop[pred] = true;
            stack[count++] = pred;
         }
      }
      for (size_t n = 0; n < blocks; ++n) {
         if (!in_loop[n])
            continue;
         if (loop_header[n] == UINT32_MAX) {
            loop_header[n] = header;
         } else if (loop_parent && loop_header[n] != header &&
                    loop_parent[loop_header[n]] == UINT32_MAX) {
            /* The block belongs to an inner loop discovered earlier, so its
             * header is nested in this one.  First assignment wins: an even
             * outer loop later sees the same block and must not overwrite the
             * nearer parent. */
            loop_parent[loop_header[n]] = header;
         }
      }
   }
   free(edges);

   free(in_loop);
   free(stack);
   return true;
}

/* Number of reverse successors of \p node, and the \p idx-th one.  A node's
 * reverse successors are its forward predecessors; the virtual exit's are the
 * blocks with no forward successor.  UINT32_MAX means "no child". */
static uint32_t
lco_cfg_reverse_child(const struct lco_cfg *cfg, uint32_t node, size_t idx)
{
   if (node == (uint32_t)cfg->block_count) {
      size_t seen = 0;
      for (size_t b = 0; b < cfg->block_count; ++b) {
         if (cfg->succ[0][b] == UINT32_MAX && cfg->succ[1][b] == UINT32_MAX) {
            if (seen == idx)
               return (uint32_t)b;
            ++seen;
         }
      }
      return UINT32_MAX;
   }
   if (idx >= cfg->pred_start[node + 1] - cfg->pred_start[node])
      return UINT32_MAX;
   return cfg->preds[cfg->pred_start[node] + idx];
}

/* Postorder of the reversed CFG from the virtual exit, with an explicit stack
 * (see lco_cfg_postorder).  \p stack and \p iter must hold block_count + 1
 * entries. */
static void
lco_cfg_postorder_reverse(const struct lco_cfg *cfg, uint32_t start,
                          uint32_t *post, size_t *post_count, bool *visited,
                          uint32_t *stack, size_t *iter)
{
   size_t sp = 0;
   if (visited[start])
      return;
   visited[start] = true;
   stack[sp] = start;
   iter[sp] = 0;
   ++sp;
   while (sp) {
      const uint32_t node = stack[sp - 1];
      const uint32_t child = lco_cfg_reverse_child(cfg, node, iter[sp - 1]);
      if (child != UINT32_MAX) {
         ++iter[sp - 1];
         if (!visited[child]) {
            visited[child] = true;
            stack[sp] = child;
            iter[sp] = 0;
            ++sp;
         }
      } else {
         --sp;
         post[(*post_count)++] = node;
      }
   }
}

bool
lco_cfg_compute_postdom(struct lco_cfg *cfg)
{
   const size_t blocks = cfg->block_count;
   if (!blocks || !cfg->resolvable)
      return false;

   const size_t nodes = blocks + 1;
   const size_t exit_node = blocks;

   cfg->pdom = malloc(nodes * sizeof(*cfg->pdom));
   cfg->pdepth = malloc(nodes * sizeof(*cfg->pdepth));
   bool *visited = calloc(nodes, sizeof(*visited));
   uint32_t *post = malloc(nodes * sizeof(*post));
   size_t *rpo = malloc(nodes * sizeof(*rpo));
   uint32_t *stack = malloc(nodes * sizeof(*stack));
   size_t *iter = malloc(nodes * sizeof(*iter));
   if (!cfg->pdom || !cfg->pdepth || !visited || !post || !rpo || !stack ||
       !iter) {
      free(cfg->pdom);
      free(cfg->pdepth);
      free(visited);
      free(post);
      free(rpo);
      free(stack);
      free(iter);
      cfg->pdom = NULL;
      cfg->pdepth = NULL;
      return false;
   }

   size_t post_count = 0;
   lco_cfg_postorder_reverse(cfg, (uint32_t)exit_node, post, &post_count,
                             visited, stack, iter);
   for (size_t n = 0; n < nodes; ++n) {
      cfg->pdom[n] = UINT32_MAX;
      cfg->pdepth[n] = 0;
   }
   cfg->pdom[exit_node] = (uint32_t)exit_node;
   for (size_t i = 0; i < post_count; ++i)
      rpo[post[i]] = post_count - 1 - i;

   bool changed = true;
   while (changed) {
      changed = false;
      for (size_t i = post_count; i-- > 0;) {
         const uint32_t node = post[i];
         if (node == (uint32_t)exit_node)
            continue;

         uint32_t new_pdom = UINT32_MAX;
         for (unsigned s = 0; s < 2; ++s) {
            const uint32_t succ = cfg->succ[s][node];
            if (succ == UINT32_MAX || cfg->pdom[succ] == UINT32_MAX)
               continue;
            new_pdom = new_pdom == UINT32_MAX
                          ? succ
                          : lco_cfg_intersect(cfg->pdom, rpo, succ, new_pdom);
         }
         /* The reverse predecessor of a successor-less block is the virtual
          * exit. */
         if (cfg->succ[0][node] == UINT32_MAX && cfg->succ[1][node] == UINT32_MAX &&
             cfg->pdom[exit_node] != UINT32_MAX) {
            new_pdom =
               new_pdom == UINT32_MAX
                  ? (uint32_t)exit_node
                  : lco_cfg_intersect(cfg->pdom, rpo, (uint32_t)exit_node,
                                      new_pdom);
         }
         if (new_pdom != UINT32_MAX && cfg->pdom[node] != new_pdom) {
            cfg->pdom[node] = new_pdom;
            changed = true;
         }
      }
   }

   /* Depths down the post-dominator tree, exit first. */
   for (size_t i = 0; i < post_count; ++i) {
      const uint32_t node = post[post_count - 1 - i];
      cfg->pdepth[node] = node == (uint32_t)exit_node
                             ? 0
                             : cfg->pdepth[cfg->pdom[node]] + 1;
   }

   free(visited);
   free(post);
   free(rpo);
   free(stack);
   free(iter);
   return true;
}

bool
lco_cfg_postdominates(const struct lco_cfg *cfg, size_t a, size_t b)
{
   if (!cfg || !cfg->pdom)
      return false;
   const size_t nodes = cfg->block_count + 1;
   if (a >= nodes || b >= nodes || cfg->pdom[b] == UINT32_MAX)
      return false;
   while (cfg->pdepth[b] > cfg->pdepth[a])
      b = cfg->pdom[b];
   return a == b;
}

size_t
lco_phi_transfer_position(const struct lco_block *pred)
{
   size_t end = pred->instruction_count;
   while (end && lco_opcode_infos[pred->instructions[end - 1]->opcode].is_terminator)
      --end;
   for (size_t i = end; i-- > 0;)
      if (pred->instructions[i]->opcode == LCO_OPCODE_P_PHI_GATE)
         return i;
   return end;
}
