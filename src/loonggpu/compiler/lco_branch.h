/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#ifndef LCO_BRANCH_H
#define LCO_BRANCH_H

#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

#include "lco_opcodes.h"

/* The one description of how a branch encodes its target.
 *
 * Layout checks the displacement and packing resolves it; before
 * this header each of them knew the target source slot, the field width and
 * the range separately.  That drift was not academic: the X40 range had grown
 * to 2^39-1 while the field is 32 bits for both branch formats
 * (lg200.xml: IO32@INST_LO[31:0] for b, GJ8@INST_HI[7:0];IO32@INST_LO[31:0]
 * for cb/czb), so an offset the layout accepted could be truncated by the
 * packer.  Both now ask this table. */
struct lco_branch_spec {
   /* Which source slot holds the symbolic target block. */
   unsigned target_src;
   /* Width of the signed displacement field. */
   unsigned offset_bits;
};

/* NULL when the format is not a branch. */
const struct lco_branch_spec *lco_branch_spec(enum lco_format format);

/* Both positions are instruction indices in the linearized program. */
int64_t lco_branch_offset(uint64_t target_instruction, uint64_t branch_instruction);

/* Whether @offset fits the field, counting the asymmetric negative end. */
bool lco_branch_offset_fits(const struct lco_branch_spec *spec, int64_t offset);

struct lco_program;
struct lco_instr;
bool lco_resolve_branch(const struct lco_program *program, const struct lco_instr *instr,
                        const struct lco_branch_spec *branch, size_t address,
                        uint32_t *displacement, char *error, size_t error_size);

#endif
