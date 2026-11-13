/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_RA_VERIFY_H
#define LCO_RA_VERIFY_H

#include "lco_ir.h"
#include "lco_liveness.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* What the register allocation produced, checked as facts about the final
 * instruction stream.
 *
 * Every pass from the allocator onwards rewrites operands in place, so a
 * defect introduced after allocation - a spill that parks a value into the
 * register it is about to reload, a mask value moved outside the window the
 * allocation promised, a group whose members are no longer consecutive - does
 * not fail anything: it encodes and renders wrong.  The general validator
 * checks the operand *kind* contract; this checks the *physical* one.
 *
 * It answers only questions the stream itself can answer, so it has no false
 * positives by construction:
 *
 *   - every operand is a register or a constant (no temporary survived);
 *   - the selector is legal for the operand's class (SGPR/lane-mask inside the
 *     ordinary scalar file, VGPR inside the stage's vector file, SCC exactly at
 *     its single selector);
 *   - a definition never names the zero constant or a literal, and never
 *     writes a register the hardware provides for the stage;
 *   - an operand group the encoder sends as one base register (a width-2/4/8
 *     tuple) is consecutive and aligned, and all of its members share a file;
 *   - a 64-bit source pair is an even-based consecutive pair;
 *   - the execution-mask selector names one of the four mask registers, and a
 *     domain that *is* a predicate register agrees with it;
 *   - a spill store/reload does not name its own destination as a source.
 *
 * It does NOT prove that two values never shared a register: that is a
 * property of the allocation, not of the stream, and needs the temporary
 * identity the allocator has already erased.
 */
bool lco_ra_verify(const struct lco_program *program, char *error,
                   size_t error_size);

/* Word-level replay at the assignment boundary. Pair pre-RA logical
 * reads with post-RA physical reads and compare their explicit writers on
 * every reachable predecessor. Lane coverage and implicit machine effects
 * have separate validators. */
enum lco_failure_reason lco_verify_gate_placement(const struct lco_program *logical,
                                                 const struct lco_program *placed,
                                                 char *error, size_t error_size);
enum lco_failure_reason lco_ra_verify_values(const struct lco_program *logical,
                                             const struct lco_program *physical,
                                             char *error, size_t error_size);

struct lco_live_ranges;

/* Interference replay against the allocation's own decisions.
 *
 * Compare per-definition virtual live ranges with the register assigned to
 * each temporary. reg_of_temp has temp_count entries with UINT32_MAX for
 * values without an assignment.  A pair is
 * reported when two ranges of *different* temporaries in the same register file
 * overlap and their registers are equal.  Two ranges of one temporary are a
 * redefinition and never reported.
 *
 * Pass virtual IR so the replay can check predicate lifetimes on CFG edges.
 * Strict replay rejects unresolved ranges and overlapping assignments.
 * Measuring mode reports them and continues. Both report allocation failure.
 */
enum lco_failure_reason lco_ra_verify_interference(const struct lco_program *program,
                                const struct lco_live_ranges *ranges,
                                const uint32_t *reg_of_temp, uint32_t temp_count,
                                bool strict, unsigned *violations, char *error,
                                size_t error_size);

#endif
