/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include <stddef.h>

#include "lco_branch.h"

static const struct lco_branch_spec branch_x32 = {
   .target_src = 0,
   .offset_bits = 32,
};

/* X40 puts the condition in srcs[0] and the target in srcs[1]; the
 * displacement field is the same 32-bit INST_LO[31:0] as X32. */
static const struct lco_branch_spec branch_x40 = {
   .target_src = 1,
   .offset_bits = 32,
};

const struct lco_branch_spec *
lco_branch_spec(enum lco_format format)
{
   switch (format) {
   case LCO_FORMAT_BRANCH_X32:
      return &branch_x32;
   case LCO_FORMAT_BRANCH_X40:
      return &branch_x40;
   default:
      return NULL;
   }
}

int64_t
lco_branch_offset(uint64_t target_instruction, uint64_t branch_instruction)
{
   return (int64_t)target_instruction - (int64_t)branch_instruction - 1;
}

bool
lco_branch_offset_fits(const struct lco_branch_spec *spec, int64_t offset)
{
   if (!spec || spec->offset_bits == 0 || spec->offset_bits > 32)
      return false;
   const int64_t half_range = INT64_C(1) << (spec->offset_bits - 1);
   return offset >= -half_range && offset < half_range;
}
