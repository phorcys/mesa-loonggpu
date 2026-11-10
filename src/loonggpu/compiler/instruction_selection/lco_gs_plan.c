/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_gs_plan.h"

#include "util/macros.h"
#include "util/u_math.h"
#include <assert.h>

/* Record classes describe the host and SIO1 layout together. Dense records
 * reserve complete position and varying planes for the declared vertices.
 */
static enum lco_gs_record_class
lco_gs_record_classify(unsigned varying_count, unsigned declared_out,
                       bool special, unsigned position_quads,
                       bool allow_wide_special)
{
   /* The layer/viewport chunk used to force every special record compact,
    * because no WIDE special-plane layout existed; a stage whose declared
    * count or site count outgrew the compact 32-record ring therefore had to
    * be refused (the compact ring cannot carry a runtime emit ordinal).  The
    * WIDE special plane removes that restriction: allow_wide_special is the
    * caller's "only when the compact ring cannot serve this shape" verdict.
    */
   const bool wide = special
                        ? allow_wide_special
                        : (declared_out > 8 || varying_count > 5);
   const bool payload_wide = !special && position_quads > 1 &&
      (declared_out > 8 ||
       1 + position_quads + MAX2(varying_count, 1u) >= 8);
   /* A full pair of varying quads cannot use the single-varying compact
    * stride. Use the same dense layout as larger vertex declarations, so
    * the descriptor row, consumer stride and ring allocation agree.
    */
   const bool dense_varyings = !special && position_quads == 1 &&
                              (varying_count == 2 || varying_count == 3);
   if (wide || payload_wide || dense_varyings)
      return LCO_GS_RECORD_WIDE;
   return LCO_GS_RECORD_COMPACT;
}

void
lco_gs_record_decide(unsigned varying_count, unsigned declared_out,
                     bool special, unsigned position_quads,
                     bool allow_wide_special, struct lco_gs_record *out)
{
   const unsigned s = special ? 1u : 0u;
   out->special = special;
   out->declared = declared_out;
   out->cut = (declared_out + 31) / 32 * 32;
   out->slots = (declared_out + 7) / 8 * 8;
   out->position_quads = position_quads ? position_quads : 1;
   out->cls = lco_gs_record_classify(varying_count, declared_out, special,
                                     out->position_quads, allow_wide_special);

   out->position_desc_base = 32;
   out->special_desc_base = 0;

   out->varying_row = varying_count > 1 ? ALIGN_POT(4 * varying_count, 16) : 4;
   if (out->position_quads > 1)
      out->varying_row = 4 * util_next_power_of_two(MAX2(varying_count, 1u));

   switch (out->cls) {
   case LCO_GS_RECORD_WIDE: {
      /* Wide records store dense per-vertex varying quads. Compact records
       * retain their padded rows; the two layouts are not interchangeable.
       */
      out->varying_row = 4 * util_next_power_of_two(MAX2(varying_count, 1u));
      /* Plane order (channels), the wide form of compact's
       * control/position/special/varying rows:
       *   [cut, cut + 4*pq*slots)                    position (+payload quads)
       *   [.. , .. + 4*slots)                        special (layer/viewport)
       *   [.. , .. + varying_row*slots)              varyings
       * The special plane is one quad per declared slot, i.e. the wide
       * scaling of compact's extra 32-channel row.  Nothing in the replay
       * route writes it (Output Layer stays 0; the layer travels through the
       * host's layer filter and the keep-guard cull), but the window and the
       * consumer's plane arithmetic must reserve it or varyings would alias
       * the layer quad the record shape reserves.
       */
      const unsigned special_quads = special ? 1u : 0u;
      const unsigned position_plane =
         4 * out->position_quads * out->slots;
      const unsigned special_plane = 4 * out->slots * special_quads;
      out->position_desc_base = out->cut;
      if (special)
         out->special_desc_base = out->cut + position_plane;
      out->varying_desc_base = out->cut + position_plane + special_plane;

      /* The window covers every plane the consumer reads: position, special
       * and -- when the record carries attributes -- varyings too.  With zero
       * varyings the varying plane is empty and the window ends at
       * varying_desc_base, exactly like the non-special wide reference
       * records (the emit descriptor's GA then points just past the window;
       * compact position-only records do the same, e.g. varying base 128 with
       * channum 128).
       * Commit whole windows fitting in the 4096-channel ring. Compute the
       * export count in rows, independently of the window's channel count.
       */
      /* Descriptor rows include padding, even when not all quads are live. */
      const unsigned window = out->varying_desc_base +
         (varying_count ? out->varying_row * out->slots : 0);

      out->channum = window;
      out->export_channels = (4096 / window) * (window / 32) + 1;
      out->total_size = out->export_channels;
      out->stride = window / 32;
      /* position_size counts 32-channel rows: (position + payload + special)
       * quads per slot, 8 slots per row.  This is the same contract as
       * compact's 1 + special + payload -- the special plane is counted, not
       * a typo -- and it is what lets the consumer find the varying plane on
       * its own: varyings start at cut + 32*position_size, which is exactly
       * varying_desc_base above (compact: 32 + 32*position_size).
       */
      out->position_size = (out->position_quads + special_quads) *
                           out->slots / 8;
      out->attribute_count = MAX2(varying_count, 1u);
      /* Maximum Threads encodes the number of resident windows minus one. */
      out->threads = window <= 4096 ? MIN2(4096 / window - 1, 31u) : 0;
      break;
   }
   case LCO_GS_RECORD_COMPACT: {

      const unsigned payload = out->position_quads - 1;
      out->stride = 2 + s + payload + MAX2(varying_count, 1u);
      out->position_size = 1 + s + payload;
      out->attribute_count = MAX2(varying_count, 1u);
      out->total_size = 1 + out->stride * 32;
      out->channum = out->total_size - 1;
      out->export_channels = out->total_size;
      out->threads = 31;

      out->varying_desc_base = 64 + (s + payload) * 32;
      break;
   }
   }
}
