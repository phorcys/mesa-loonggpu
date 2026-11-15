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

static inline unsigned
lco_post_ra_reg_slot(struct lco_index index)
{
   if (index.kind != LCO_INDEX_FIXED || index.reg_class >= LCO_REG_CLASS_COUNT ||
       index.value >= 256)
      return UINT32_MAX;
   return (unsigned)lco_storage_class(index) * 256u + index.value;
}

static inline bool
lco_post_ra_same_register(struct lco_index a, struct lco_index b)
{
   return a.kind == LCO_INDEX_FIXED && b.kind == LCO_INDEX_FIXED &&
          a.value == b.value && lco_storage_class(a) == lco_storage_class(b);
}

/* Register liveness over the control-flow graph, for the post-RA passes.
 *
 * "Is this register read before it is written again" cannot be answered by
 * walking blocks in index order: that misses a successor with a smaller index,
 * which is exactly the loop back edge.  This analysis answers the question from
 * the CFG: a block's live-in is its own upward-exposed uses plus what it does
 * not redefine of its successors' live-in sets.
 *
 * A PJ2-gated write, including p0, is a partial definition. Within a
 * block a later store or lane-local move may read only lanes overwritten under the
 * same physical mask version. */
struct lco_post_ra_liveness;

/* True for a descriptor word after the named base SGPR or the VGPR that an
 * SIO write reads by channel slot. Callers track the PJ2 predicate separately. */
bool lco_post_ra_instr_reads_implicitly(const struct lco_instr *instr,
                                        struct lco_index reg);

/* Builds the facts for \p program.  Returns false with \p error set when the
 * graph cannot be built or the fixed point does not converge; a caller must
 * then not coalesce (keeping the moves is always sound). */
bool lco_post_ra_liveness_build(const struct lco_program *program,
                                struct lco_post_ra_liveness **out,
                                char *error, size_t error_size);
bool lco_post_ra_mark_live_before(const struct lco_program *program, size_t block, size_t at,
                                 bool *sgpr, bool *vgpr);
void lco_post_ra_liveness_finish(struct lco_post_ra_liveness *liveness);

/* True when the value \p reg holds just before instruction \p instr of \p block
 * cannot be read on any path before the register is written again.  False
 * whenever the analysis cannot prove it. */
bool lco_post_ra_liveness_reg_is_dead_after(
   const struct lco_post_ra_liveness *liveness, size_t block, size_t instr,
   struct lco_index reg);

#endif /* LCO_POST_RA_LIVENESS_H */
