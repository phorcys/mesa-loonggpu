/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_POST_RA_LIVENESS_H
#define LCO_POST_RA_LIVENESS_H

#include "lco_ir.h"

#include <stdbool.h>
#include <stddef.h>

/* One slot per (register class, register number).  After register allocation
 * every operand is a fixed register, so a slot table is all this analysis
 * needs.  The post-RA web uses the same numbering, so a slot means the same
 * register in both. */
#define LCO_POST_RA_REG_SLOTS (LCO_REG_CLASS_COUNT * 256u)

/* Register liveness over the control-flow graph, for the post-RA passes.
 *
 * "Is this register read before it is written again" cannot be answered by
 * walking blocks in index order: that misses a successor with a smaller index,
 * which is exactly the loop back edge.  This analysis answers the question from
 * the CFG: a block's live-in is its own upward-exposed uses plus what it does
 * not redefine of its successors' live-in sets.
 *
 * Masks are part of the model.  A write that runs under the ambient exec mask
 * (pj2 == 0) redefines the register; a write under a narrower mask only
 * redefines it on the lanes that mask selects, so the value survives on the
 * others and the register stays live.  That is the conservative direction:
 * it can keep a value alive that a lane-level proof would kill, never the
 * reverse. */
struct lco_post_ra_liveness;

/* True when \p instr reads \p reg without naming it as a source operand.
 *
 * Two implicit reads exist, and both are hardware contracts rather than
 * IR facts: the selector field names a lane-mask register (pj2), and an SIO
 * write reads the channel descriptor staged in the VGPR whose *number* equals
 * the channel slot.  A pass that folds or
 * drops a value has to ask this question, or it silently removes the staging
 * move and the geometry stage stops producing records. */
bool lco_post_ra_instr_reads_implicitly(const struct lco_instr *instr,
                                        struct lco_index reg);

/* Builds the facts for \p program.  Returns false with \p error set when the
 * graph cannot be built or the fixed point does not converge; a caller must
 * then not coalesce (keeping the moves is always sound). */
bool lco_post_ra_liveness_build(const struct lco_program *program,
                                struct lco_post_ra_liveness **out,
                                char *error, size_t error_size);
void lco_post_ra_liveness_finish(struct lco_post_ra_liveness *liveness);

/* True when the value \p reg holds just before instruction \p instr of \p block
 * cannot be read on any path before the register is written again.  False
 * whenever the analysis cannot prove it. */
bool lco_post_ra_liveness_reg_is_dead_after(
   const struct lco_post_ra_liveness *liveness, size_t block, size_t instr,
   struct lco_index reg);

#endif /* LCO_POST_RA_LIVENESS_H */
