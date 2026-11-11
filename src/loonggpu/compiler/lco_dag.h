/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_DAG_H
#define LCO_DAG_H

#include "lco_ir.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Instruction dependency graph for one block.
 *
 * Edges point from an earlier instruction to a later one.  Register hazards
 * use the exact TEMP/FIXED location (RAW/WAR/WAW); two wait-class producers
 * are conservatively ordered against each other. */
struct lco_dependency_dag {
   size_t instruction_count;
   size_t edge_count;
   uint32_t *edge_start; /* instruction_count + 1 entries */
   uint32_t *edges;
};

bool lco_dependency_dag_build(const struct lco_program *program, size_t block,
                              struct lco_dependency_dag *dag);
/* Node indices are relative to the first instruction in the range. */
bool lco_dependency_dag_build_range(const struct lco_block *block, size_t first,
                                    size_t count, struct lco_dependency_dag *dag);

/* The permutation contract, stated as a graph property (SCHED-005).
 *
 * A reordering pass may move instructions and nothing else.  The count
 * fingerprint the pass runner used to compare ("same opcodes, same operand
 * counts") is order-insensitive, so it happily accepts a swap that puts a
 * consumer before its producer or moves an instruction across a memory
 * dependency - the very thing a scheduler must never do.
 *
 * A snapshot records, per block, the instruction *identities* and the edge set
 * of the dependency graph.  After the pass, lco_dag_isomorphic() rebuilds the
 * graph and compares the two edge sets in identity space:
 *
 *   - every instruction of the old block is still there (same object, once);
 *   - every old edge still exists and still points the same way, so every
 *     def-use, WAR, WAW and memory-ordering edge keeps its producer before its
 *     consumer;
 *   - the new graph has no edge the old one did not have, so a reorder cannot
 *     invent a dependency either.
 *
 * The validator builds a permutation once and indexes both edge sets by the
 * old instruction positions. Reversed edges may require a kill check. */
struct lco_dag_snapshot {
   size_t block_count;
   struct lco_dag_snapshot_block {
      size_t instruction_count;
      /* Instruction identities in the order they had before the pass. */
      const struct lco_instr **instructions;
      struct lco_dependency_dag dag;
   } *blocks;
};

bool lco_dag_snapshot_program(const struct lco_program *program,
                              struct lco_dag_snapshot *snapshot);
void lco_dag_snapshot_finish(struct lco_dag_snapshot *snapshot);
/* True when @p after is the same program with its blocks permuted in a way that
 * keeps the dependency graph isomorphic.  On failure the message names the
 * instruction and the edge that moved. */
bool lco_dag_isomorphic(const struct lco_dag_snapshot *before,
                        const struct lco_program *after, char *error,
                        size_t error_size);
void lco_dependency_dag_finish(struct lco_dependency_dag *dag);
bool lco_dependency_dag_has_edge(const struct lco_dependency_dag *dag,
                                 uint32_t from, uint32_t to);

/* Read-only scheduling views.  \p latency may be NULL (all one cycle).
 * Heights are latency-weighted longest paths to a sink.  The schedule is a
 * Kahn topological order that always picks the ready instruction with the
 * largest height (lowest index on ties); it never mutates the IR. */
bool lco_dependency_dag_compute_heights(
   const struct lco_dependency_dag *dag, const uint32_t *latency,
   uint32_t *height);
bool lco_dependency_dag_schedule(const struct lco_dependency_dag *dag,
                                 const uint32_t *latency, uint32_t *order);

/* The same schedule restricted to the contiguous instruction range
 * [first, first + count).  Edges that leave the range are ignored: the caller
 * only reorders a run bounded by instructions that must not move (checks,
 * memory operations, mask writes), so every outside producer still precedes
 * the run and every outside consumer still follows it.  \p order receives
 * absolute instruction indices. */
bool lco_dependency_dag_schedule_range(const struct lco_dependency_dag *dag,
                                       const uint32_t *latency, const uint32_t *issue,
                                       uint32_t first, uint32_t count, uint32_t *order);

/* Apply an order produced by lco_dependency_dag_schedule_range() to that
 * instruction range. */
bool lco_dependency_dag_apply_order_range(struct lco_program *program,
                                          size_t block, uint32_t first,
                                          uint32_t count,
                                          const uint32_t *order);

/* Unknown costs contribute no calibrated ordering weight. This is a
 * topological priority, independent of any invented latency value. */
uint32_t lco_dag_instruction_latency(const struct lco_instr *instr);

/* Rewrite the block into order[], but always keep the final instruction
 * (terminator or the pass's chosen last op) in place.  order must be a
 * permutation of all instructions. */
bool lco_dependency_dag_apply_order(struct lco_program *program, size_t block,
                                    const uint32_t *order);

#endif
