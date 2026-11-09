/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */
#ifndef LCO_RESOURCE_SSA_H
#define LCO_RESOURCE_SSA_H

#include "lco_cfg.h"

/* Each column names the reaching definition of one architectural word.
 * A definition is the position of an instruction, a launch input, or a
 * block parameter. The arguments of parameter (b,slot) are the predecessor
 * out[slot] values, in cfg->preds order, including loop backedges.
 * Version numbers are local to the program snapshot and the resource slot. */
enum { LCO_RESOURCE_SCC = LCO_PREDICATE_COUNT, LCO_RESOURCE_COUNT };
enum { LCO_VERSION_UNKNOWN, LCO_VERSION_LAUNCH, LCO_VERSION_UNDEFINED };

/* One bit per precoloured word. Temporaries (including scalar mask homes)
 * continue to use the ordinary SGPR/VGPR temp bitsets. */
struct lco_resource_live {
   uint8_t use, def, in, out;
};

static inline void
lco_resource_live_add(struct lco_resource_live *block, unsigned reads, unsigned writes)
{
   block->use |= reads & ~block->def;
   block->def |= writes;
}

/* Liveness of precoloured predicate and condition words. Named SCC reads
 * can move to a scalar home; fixed and implicit carry reads require SCC. */
void lco_fixed_resource_liveness(const struct lco_program *program, const struct lco_cfg *cfg,
                                 struct lco_resource_live *blocks);

/* Per flattened instruction, fixed slots busy before (low bits) and after (high bits). */
bool lco_predicate_occupancy(const struct lco_program *program, const struct lco_cfg *cfg, uint8_t *occupied);
void lco_resource_live_solve(const struct lco_cfg *cfg, struct lco_resource_live *blocks);

struct lco_resource_block {
   size_t in[LCO_RESOURCE_COUNT];
   size_t out[LCO_RESOURCE_COUNT];
   size_t last_write[LCO_RESOURCE_COUNT];
   size_t first_instruction;
   unsigned undefined_in, undefined_out; /* may be uninitialized on some edge */
};

struct lco_resource_ssa {
   struct lco_resource_block *blocks;
};

bool lco_resource_ssa_build(const struct lco_program *program,
                            const struct lco_cfg *cfg, struct lco_resource_ssa *ssa);
bool lco_check_predicate_uses(struct lco_program *program, const struct lco_cfg *cfg,
                              bool require_allocated, char *error, size_t error_size);
bool lco_verify_predicates(struct lco_program *program, char *error, size_t error_size);
bool lco_seal_exec_ssa(struct lco_program *program, char *error, size_t error_size);
void lco_resource_ssa_finish(struct lco_resource_ssa *ssa);
void lco_resource_ssa_write(const struct lco_instr *instr, size_t definition,
                            size_t versions[LCO_RESOURCE_COUNT]);

#endif
