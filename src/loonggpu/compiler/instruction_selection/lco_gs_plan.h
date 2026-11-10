/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#ifndef LCO_GS_PLAN_H
#define LCO_GS_PLAN_H

#include <stdbool.h>
#include <stdint.h>

/* Two distance groups start after the miscellaneous quad. */
static inline unsigned
lco_gs_distance_offset(unsigned groups)
{
   return groups > 1 ? 8 : 4;
}

enum lco_gs_record_class {
   LCO_GS_RECORD_COMPACT,
   LCO_GS_RECORD_WIDE,
};

/* SIO1 record layout. The position quads include the position and its
 * payload. The special chunk reserves layer and viewport outputs.
 */
struct lco_gs_record {
   enum lco_gs_record_class cls;
   unsigned declared;
   unsigned cut;
   unsigned slots;
   unsigned channum;
   unsigned export_channels;
   unsigned stride;
   unsigned position_size;
   unsigned attribute_count;
   unsigned total_size;
   unsigned position_quads;
   unsigned position_desc_base;
   /* WIDE + special only: first descriptor of the special (layer/viewport)
    * plane.  It sits between the position plane and the varying plane, one
    * quad per declared slot, exactly like the compact record's extra row. */
   unsigned special_desc_base;
   unsigned varying_desc_base;
   unsigned varying_row;
   unsigned threads;
   bool special;
};

void lco_gs_record_decide(unsigned varying_count, unsigned declared_out,
                          bool special, unsigned position_quads,
                          bool allow_wide_special, struct lco_gs_record *out);

#endif
