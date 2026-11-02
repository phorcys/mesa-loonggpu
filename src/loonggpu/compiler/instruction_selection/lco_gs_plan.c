/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_gs_plan.h"

#include "util/macros.h"
#include "util/u_math.h"
#include <assert.h>

/* Static descriptors must not cross from the position plane into varyings.
 * The window width itself is not a descriptor-address bound: compact records
 * rotate through a smaller window. Layer replay uses at most 32 vertices.
 */
bool
lco_gs_plan_shape(unsigned varying_count, unsigned emits, unsigned vertices_in,
                  unsigned declared_out, bool special, bool writes_point_size,
                  unsigned position_block)
{
   (void)writes_point_size; /* Already accounted for in position_block. */
   return varying_count <= LCO_GS_PLAN_MAX_VARYINGS && emits > 0 &&
          vertices_in >= 1 && vertices_in <= 6 &&
          (!special || declared_out <= 32) &&
          emits <= lco_gs_plan_site_capacity(varying_count, declared_out,
                                             special, position_block);
}

/* Record classes describe the host and SIO1 layout together. Small two- and
 * three-attribute records use the MULTI ABI; distance payloads use COMPACT.
 */
enum lco_gs_record_class
lco_gs_record_classify(unsigned varying_count, unsigned declared_out,
                       bool special)
{

   const bool wide = !special && (declared_out > 8 || varying_count > 5) &&
                     (varying_count >= 1 || declared_out > 32);
   if (wide)
      return LCO_GS_RECORD_WIDE;

   if (!special && (varying_count == 2 || varying_count == 3))
      return LCO_GS_RECORD_MULTI;
   return LCO_GS_RECORD_COMPACT;
}

void
lco_gs_record_decide(unsigned varying_count, unsigned declared_out,
                     bool special, unsigned position_quads,
                     struct lco_gs_record *out)
{
   const unsigned s = special ? 1u : 0u;
   out->cls = lco_gs_record_classify(varying_count, declared_out, special);
   out->special = special;
   out->declared = declared_out;
   out->cut = (declared_out + 31) / 32 * 32;
   out->slots = (declared_out + 7) / 8 * 8;
   out->position_quads = position_quads ? position_quads : 1;

   /* Payload-bearing records need the wide form once the compact position
    * plane or its eight-bit export count would overflow.
    */
   if (!special && out->position_quads > 1 &&
       (declared_out > 8 ||
        1 + out->position_quads + MAX2(varying_count, 1u) >= 8))
      out->cls = LCO_GS_RECORD_WIDE;

   out->position_desc_base = 32;

   out->varying_row = varying_count > 1 ? ALIGN_POT(4 * varying_count, 16) : 4;
   if (out->position_quads > 1)
      out->varying_row = 4 * util_next_power_of_two(MAX2(varying_count, 1u));

   if (out->cls == LCO_GS_RECORD_MULTI && out->position_quads > 1)
      out->cls = LCO_GS_RECORD_COMPACT;

   switch (out->cls) {
   case LCO_GS_RECORD_WIDE: {
      /* Wide records store dense per-vertex varying quads. Compact records
       * retain their padded rows; the two layouts are not interchangeable.
       */
      out->varying_row = 4 * util_next_power_of_two(MAX2(varying_count, 1u));
      /* Commit whole windows fitting in the 4096-channel ring. The export
       * count and channum are different units; neither is window + 1.
       */
      const unsigned window =
          out->cut + 4 * (out->position_quads + varying_count) * out->slots;

      out->channum = window;
      out->export_channels = (4096 / window) * (window / 32) + 1;
      out->total_size = out->export_channels;
      out->stride = window / 32;
      /* The consumer locates varyings after the entire position plane,
       * including distance and point-size payloads, in 32-channel units.
       */
      out->position_size = out->position_quads * out->slots / 8;
      out->attribute_count = MAX2(varying_count, 1u);
      out->threads = window <= 4096 ? 4096 / window - 1 : 0;
      out->position_desc_base = out->cut;

      out->varying_desc_base = out->cut + 4 * out->position_quads * out->slots;
      break;
   }
   case LCO_GS_RECORD_MULTI:
      /* LG200 ABI exceptions: N=2 uses window/export 96/97, N=3 128/125.
       * Attribute count is three for both shapes. These are observed layout
       * constants, not a general formula for arbitrary attribute counts.
       */

      out->channum = varying_count == 2 ? 96 : 128;
      out->export_channels = varying_count == 2 ? 97 : 125;
      out->total_size = out->export_channels;
      out->stride = varying_count == 2 ? 3 : 4;
      out->position_size = 1;
      out->attribute_count = 3;
      out->threads = varying_count == 3 ? 30 : 31;
      out->varying_desc_base = 64;
      break;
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

void
lco_gs_plan_host_window(unsigned varying_count, unsigned declared_out,
                        unsigned position_quads, bool writes_special,
                        struct lco_gs_host_window *out)
{
   struct lco_gs_record record;
   lco_gs_record_decide(varying_count, declared_out, writes_special,
                        position_quads, &record);
   out->window = record.channum;
   out->stride = record.stride;
   out->position_size = record.position_size;
   out->total_size = record.total_size;
   out->attribute_count = record.attribute_count;
}

unsigned
lco_gs_plan_site_capacity(unsigned varying_count, unsigned declared_out,
                          bool special, unsigned position_block)
{
   struct lco_gs_record record;

   if (position_block <= 4)
      position_block = 4;
   lco_gs_record_decide(varying_count, declared_out, special,
                        position_block / 4, &record);

   return (record.varying_desc_base - record.position_desc_base) /
          position_block;
}

/* Channel allocation is separate from descriptor addressing. Sites may
 * share channels, while descriptor values identify their records. Keep the
 * caller's declared count unchanged, including when CFG sites exceed it.
 */
void
lco_gs_plan_init(struct lco_gs_plan *plan, unsigned varying_count,
                 unsigned emits, unsigned max_emits, bool special,
                 unsigned position_block, unsigned distance_groups)
{
   assert(varying_count <= LCO_GS_PLAN_MAX_VARYINGS);
   assert(emits > 0);
   assert(position_block == 0 ||
          (position_block >= 4 && position_block % 4 == 0));

   plan->varying_count = varying_count;
   plan->emits = emits;
   plan->max_emits = max_emits;
   plan->header_channel = 0;
   plan->position_base = 4;

   plan->emit_stride = 4 * MAX2(varying_count, 1u);
   plan->emit_stride = ALIGN_POT(plan->emit_stride, 8);
   plan->position_block = position_block > 4 ? position_block : 4;
   plan->distance_groups = distance_groups;

   /* Multi-varying strips share even descriptor channels; one-varying
    * strips do so above four sites. This avoids overlapping
    * descriptor writes with the live separator registers.
    * Position-only records share a quad above eight sites.
    */
   plan->adjacent =
       (varying_count == 1 && emits > LCO_GS_PLAN_ADJACENT_SITES) ||
       (varying_count > 1);
   plan->shared_position = varying_count == 0 && emits > 8;
   plan->varying_base =
       plan->position_base +
       plan->position_block *
           (plan->adjacent ? LCO_GS_PLAN_ADJACENT_SITES + 1 : emits);

   struct lco_gs_record record;

   lco_gs_record_decide(varying_count, max_emits, special,
                        plan->position_block > 4 ? plan->position_block / 4 : 1,
                        &record);
   plan->channels = record.channum;
   plan->export_channels = record.export_channels;
   plan->position_descriptor_base = record.position_desc_base;
   plan->varying_descriptor_base = record.varying_desc_base;

   plan->varying_emit_stride = record.varying_row;
   plan->position_size = record.position_size;
   plan->output_stride = record.stride;
   plan->attribute_count = record.attribute_count;
   plan->total_size = record.total_size;

   plan->site_capacity = lco_gs_plan_site_capacity(
       varying_count, max_emits, special, plan->position_block);
}

unsigned
lco_gs_plan_position_channel(const struct lco_gs_plan *plan, unsigned emit,
                             unsigned component)
{

   if (plan->adjacent)
      return 2 * component;

   if (plan->shared_position)
      return 9 + component;
   return plan->position_base + 4 * emit + component;
}

unsigned
lco_gs_plan_varying_channel(const struct lco_gs_plan *plan, unsigned attribute,
                            unsigned component, unsigned emit)
{
   if (plan->adjacent)
      return 2 * (4 + 4 * attribute + component);
   (void)emit;
   return plan->varying_base + 4 * attribute + component;
}

unsigned
lco_gs_plan_position_descriptor(const struct lco_gs_plan *plan, unsigned emit,
                                unsigned component)
{
   return plan->position_descriptor_base + plan->position_block * emit +
          component;
}

unsigned
lco_gs_plan_distance_descriptor(const struct lco_gs_plan *plan, unsigned emit,
                                unsigned component)
{

   return plan->position_descriptor_base + plan->position_block * emit +
          ((plan->distance_groups == 1 && plan->position_block > 8)
              ? 8 : lco_gs_distance_offset(plan->distance_groups)) + component;
}

unsigned
lco_gs_plan_distance_channel(const struct lco_gs_plan *plan, unsigned emit,
                             unsigned component)
{

   /* Payload descriptors cannot walk through the live odd-numbered window
    * registers. Reuse the even channels corresponding to their attributes.
    */
   (void)plan;
   (void)emit;
   return 2 * (4 + component);
}

unsigned
lco_gs_plan_varying_descriptor(const struct lco_gs_plan *plan,
                               unsigned attribute, unsigned component,
                               unsigned emit)
{
   return plan->varying_descriptor_base + plan->varying_emit_stride * emit +
          4 * attribute + component;
}
