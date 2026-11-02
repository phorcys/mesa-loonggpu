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
                                       const uint32_t *latency, uint32_t first,
                                       uint32_t count, uint32_t *order);

/* Apply an order produced by lco_dependency_dag_schedule_range() to that
 * instruction range. */
bool lco_dependency_dag_apply_order_range(struct lco_program *program,
                                          size_t block, uint32_t first,
                                          uint32_t count,
                                          const uint32_t *order);

/* Relative scheduling latency class, not a hardware latency: wait-class
 * memory 8, lane-mask 4, everything else 1.  It only orders the priority
 * schedule. */
uint32_t lco_dag_instruction_latency(const struct lco_instr *instr);

/* Rewrite the block into order[], but always keep the final instruction
 * (terminator or the pass's chosen last op) in place.  order must be a
 * permutation of all instructions. */
bool lco_dependency_dag_apply_order(struct lco_program *program, size_t block,
                                    const uint32_t *order);

#endif
