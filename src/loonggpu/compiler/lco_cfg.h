/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_CFG_H
#define LCO_CFG_H

#include "lco_ir.h"

/* Control-flow graph of an LCO program: successor/predecessor lists, the
 * reachable set, and (on demand) the dominator tree.  Build once per consumer
 * rather than once per query. */
enum lco_cfg_edge_kind {
   LCO_CFG_EDGE_NONE = 0,
   /* The block continues into its successor without a branch instruction. */
   LCO_CFG_EDGE_FALLTHROUGH,
   /* A B/CB/CZB terminator names the successor. */
   LCO_CFG_EDGE_BRANCH,
};

struct lco_cfg {
   size_t block_count;
   /* UINT32_MAX means "no such successor". */
   uint32_t *succ[2];
   /* How each successor is reached: fall-through or an explicit branch.
    * UINT32_MAX successors are LCO_CFG_EDGE_NONE.  The edge kind is kept
    * separate from the block index so a layout/reorder pass can move a block
    * without changing the meaning of its terminator. */
   uint8_t *edge_kind[2];
   /* Incoming predecessor at each argument index. Bound joins are ordered by
    * phi_edge.argument, including two arms from the same predecessor. */
   uint32_t *preds;
   /* Argument at the successor for each outgoing arm. */
   uint32_t (*argument)[2];
   size_t *pred_start;
   bool *reachable;
   /* False when any edge could not be decoded: nothing may then be proved
    * from this graph. */
   bool resolvable;
   /* Immediate dominators, index 0 being its own dominator.  NULL until
    * lco_cfg_compute_idom() runs. */
   uint32_t *idom;
   size_t *depth;
   /* Immediate dominator children of b occupy [child_start[b], child_start[b+1]). */
   uint32_t *child_start;
   uint32_t *children;
   /* Immediate post-dominators over a virtual exit node (index block_count,
    * which is its own post-dominator).  NULL until lco_cfg_compute_postdom()
    * runs.  Blocks that cannot reach the exit keep UINT32_MAX. */
   uint32_t *pdom;
   size_t *pdepth;
   /* Conditional nesting depth per block, derived from idom + pdom: entry is
    * 0, a branch arm is parent+1, and the merge is parent (not +1).  NULL
    * until lco_cfg_compute_conditional_depth(). */
   uint32_t *conditional_depth;
   /* Number of natural loops whose body contains the block.  NULL until
    * lco_cfg_compute_loop_depth(). */
   uint32_t *loop_depth;
   /* A stable order independent of block index: reverse postorder of the
    * reachable blocks, with unreachable blocks appended in index order.
    * layout_order[position] is the block, layout_index[block] is its position.
    * NULL until lco_cfg_compute_layout().  This is the order a reordering
    * pass may use; it is not yet the code layout. */
   uint32_t *layout_order;
   uint32_t *layout_index;
   bool layout_valid;
};

/* The edge ordinal is local to the join and includes duplicate predecessors.
 * Resource phis take their arguments from the selected predecessor exits. */
static inline bool
lco_phi_has_inputs(const struct lco_instr *phi, size_t edges)
{
   if (!edges || (phi->is_gate_phi && phi->is_coverage_phi))
      return false;
   if (phi->is_gate_phi || phi->is_coverage_phi)
      return phi->num_srcs == 0;
   return edges == phi->num_srcs && edges <= LCO_MAX_SRCS;
}

static inline struct lco_index
lco_phi_input(const struct lco_instr *phi, const struct lco_block *pred, size_t edge)
{
   if (phi->is_gate_phi)
      return pred->exit_gate;
   if (phi->is_coverage_phi)
      return pred->exit_coverage;
   return phi->srcs[edge];
}

/* Parallel phi moves read their operands at the prepared gate marker, or
 * immediately before the outgoing terminators on an unmarked edge. */
size_t lco_phi_transfer_position(const struct lco_block *pred);

/* Walk the actual operand slots consumed at this exit. An exit word shared
 * by multiple phis has a single storage slot to rewrite. */
typedef bool (*lco_phi_slot_fn)(struct lco_index *, void *);
bool lco_cfg_visit_phi_exit(const struct lco_cfg *cfg, struct lco_program *program,
                            uint32_t pred, lco_phi_slot_fn visit, void *data);

/* Publish the incoming argument identities of a join from a resolved CFG. */
bool lco_cfg_bind_phi_join(struct lco_program *program, const struct lco_cfg *cfg, size_t join);

bool lco_cfg_build(const struct lco_program *program, struct lco_cfg *cfg);
/* A validator must distinguish an incomplete graph from an allocation failure. */
bool lco_cfg_build_checked(const struct lco_program *program, struct lco_cfg *cfg,
                           bool *oom, char *error, size_t error_size);
void lco_cfg_finish(struct lco_cfg *cfg);

/* Cooper-Harvey-Kennedy on the reverse postorder.  Returns false (and leaves
 * idom NULL) when the graph is not resolvable or cannot be allocated. */
bool lco_cfg_compute_idom(struct lco_cfg *cfg);
bool lco_cfg_compute_dom_children(struct lco_cfg *cfg);

/* Edge kind for one successor slot, or LCO_CFG_EDGE_NONE when the slot is
 * absent or the block is out of range. */
enum lco_cfg_edge_kind lco_cfg_edge_kind(const struct lco_cfg *cfg,
                                         size_t block, unsigned slot);

/* Materialize the layout order/index described above.  Unreachable blocks are
 * appended in index order so every block gets a position. */
bool lco_cfg_compute_layout(struct lco_cfg *cfg);

/* True when block \p a dominates block \p b (a block dominates itself). */
bool lco_cfg_dominates(const struct lco_cfg *cfg, size_t a, size_t b);
size_t lco_cfg_common_dominator(const struct lco_cfg *cfg, size_t a, size_t b);

/* True when block \p a reaches block \p b: either a path runs from a to b, or
 * the two are the same block.  "Reaches" not "dominates" is the question a
 * consumer asks about two *uses* of a resource: a read that the writer cannot
 * run before sees the old contents, while a read the writer may run before is a
 * conflict.  An unresolvable graph answers true, so nothing is proved from it. */
bool lco_cfg_reaches(const struct lco_cfg *cfg, size_t a, size_t b);

/* The same question with the caller's scratch: \p seen needs block_count bytes
 * and \p stack block_count entries, and both are clobbered.  A rewrite that asks
 * this once per candidate slot must not allocate per query - an allocation that
 * fails in the middle of a pass is the shape the OOM injection test rejects. */
bool lco_cfg_reaches_scratch(const struct lco_cfg *cfg, size_t a, size_t b,
                             bool *seen, uint32_t *stack);

/* The reachable set of \p from in one traversal: \p reach needs block_count
 * bytes and \p stack block_count entries, and reach[from] is set.  A caller that
 * asks about many targets from one block (the spill pass asks about every
 * recorded reader of a slot) should call this once and index, instead of paying
 * a DFS and a full memset per query.  Returns false when the graph cannot
 * answer, and the caller keeps its conservative "may reach" behaviour. */
bool lco_cfg_reachable_set(const struct lco_cfg *cfg, size_t from, bool *reach,
                           uint32_t *stack);

/* Block kind: structural role used by the exec-mask stack.  Requires a
 * computed idom; without it every block is LCO_BLOCK_OTHER. */
enum lco_block_kind {
   LCO_BLOCK_ENTRY,
   LCO_BLOCK_EXIT,
   LCO_BLOCK_LOOP_HEADER,
   LCO_BLOCK_LOOP_LATCH,
   LCO_BLOCK_MERGE,
   LCO_BLOCK_OTHER,
};

enum lco_block_kind lco_cfg_block_kind(const struct lco_cfg *cfg, size_t block);

/* Compute the conditional nesting depth.  Requires idom and postdom. */
bool lco_cfg_compute_conditional_depth(struct lco_cfg *cfg);
uint32_t lco_cfg_conditional_depth(const struct lco_cfg *cfg, size_t block);

/* Compute natural-loop nesting depth.  Requires idom. */
bool lco_cfg_compute_loop_depth(struct lco_cfg *cfg);
uint32_t lco_cfg_loop_depth(const struct lco_cfg *cfg, size_t block);

/* Conditional + loop nesting: the compiler-side mask depth a structured
 * divergence stack would need at this block.  This is not a hardware limit. */
uint32_t lco_cfg_mask_depth(const struct lco_cfg *cfg, size_t block);
uint32_t lco_cfg_max_mask_depth(const struct lco_cfg *cfg);

/* True when reading \p value at (\p use_block, \p use_index) re-reads a value
 * defined outside a loop across a back edge, so the allocator has to keep it in
 * a register for the whole loop instead of releasing it at its last use.
 *
 * The rule: some edge b -> header is a back edge (header dominates b), the use
 * is inside that header loop, the definition is not (\p def_block is not
 * dominated by the header, or is SIZE_MAX for "no known definition"), and the
 * use block does not redefine the value before the use on that path.
 *
 * The lane-mask spiller uses the summary form below to predict which masks the
 * allocator will pin, and the allocator uses the same summary to decide, so the
 * two answers cannot drift apart silently. */
bool lco_cfg_use_is_loop_carried(const struct lco_program *program,
                                 const struct lco_cfg *cfg,
                                 struct lco_index value, size_t def_block,
                                 size_t use_block, size_t use_index);

/* All-temporaries form of the query above, computed in one pass.  \p def_block
 * is the first-definition block per temporary (UINT32_MAX for none), from
 * lco_first_defs(); \p carried receives one flag per temporary.
 *
 * \p pin_end is optional.  When non-NULL it receives, for every carried
 * temporary, the last block (inclusive) whose end must still hold it, or
 * UINT32_MAX for a value that is not carried: the highest block index of the
 * outermost natural loop containing a use of the value.  A linear walk over the
 * program can then release it once every block of that loop has been visited,
 * instead of holding the slot for the whole program.  Unioning every enclosing
 * loop can only lengthen a lifetime; \p carried already decides which values
 * must survive a back edge, which keeps the local-definition rule above intact.
 * A graph that cannot be resolved leaves every entry at UINT32_MAX.  The caller
 * owns \p pin_end; it must hold program->next_temp entries. */
bool lco_program_mark_loop_carried(const struct lco_program *program,
                                   const uint32_t *def_block, bool *carried,
                                   uint32_t *pin_end);

/* Compute the immediate post-dominator tree.  The graph gains a virtual exit
 * node at index block_count that every successor-less block flows into, so a
 * query never has to special-case several EXIT blocks.  The dominator
 * algorithm runs on the reversed CFG.  */
bool lco_cfg_compute_postdom(struct lco_cfg *cfg);

/* True when block \p a post-dominates block \p b (a block post-dominates
 * itself).  The virtual exit is index block_count. */
bool lco_cfg_postdominates(const struct lco_cfg *cfg, size_t a, size_t b);

/* Natural loops from the dominator tree.
 *
 * A back edge is u -> v with v dominating u; its natural loop is v plus every
 * block that reaches u without passing v.  \p loop_header must have
 * block_count entries and receives the innermost loop header each block
 * belongs to, or UINT32_MAX when the block is not in any loop.  The
 * dominator tree is computed on demand. */
/* \p loop_parent is optional and receives, for every block (including the
 * header itself), the header of the next enclosing natural loop, or UINT32_MAX
 * for an outermost loop / a block outside every loop.  Headers are visited
 * deepest first, so an inner header claims its parent before the outer loop
 * sees it.  It must have block_count entries and is ignored when NULL. */
bool lco_cfg_compute_loops(struct lco_cfg *cfg, uint32_t *loop_header,
                           uint32_t *loop_parent);

/* True when any instruction of \p block defines \p temp. */
bool lco_cfg_block_defines_temp(const struct lco_block *block, uint32_t temp);

#endif
