/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#ifndef LCO_GS_PLAN_H
#define LCO_GS_PLAN_H

#include <stdbool.h>
#include <stdint.h>

#define LCO_GS_PLAN_MAX_VARYINGS 5

#define LCO_GS_PLAN_SIO1_OFFSET 0x80

/* Two distance groups start after the miscellaneous quad. */
static inline unsigned
lco_gs_distance_offset(unsigned groups)
{
   return groups > 1 ? 8 : 4;
}

/* Per-stage SIO1 channel placement and descriptor arithmetic. Channel indices
 * name staging registers; descriptor values identify the emitted record.
 * Window width (channels) and commit count (export_channels) are distinct.
 * All helpers are deterministic and independent of compiler/debug state.
 */
struct lco_gs_plan {
   unsigned varying_count;
   unsigned emits;
   unsigned max_emits;
   unsigned header_channel;
   unsigned position_base;
   unsigned varying_base;
   unsigned emit_stride;
   unsigned varying_emit_stride;
   bool adjacent;

   bool shared_position;

   unsigned position_block;
   unsigned distance_groups;
   unsigned channels;

   unsigned export_channels;
   unsigned position_descriptor_base;
   unsigned varying_descriptor_base;
   unsigned position_size;
   unsigned output_stride;
   unsigned attribute_count;
   unsigned total_size;

   unsigned site_capacity;
};

struct lco_gs_host_window {
   unsigned window;
   unsigned stride;
   unsigned position_size;
   unsigned total_size;
   unsigned attribute_count;
};

void lco_gs_plan_host_window(unsigned varying_count, unsigned declared_out,
                             unsigned position_quads, bool writes_special,
                             struct lco_gs_host_window *out);

bool lco_gs_plan_shape(unsigned varying_count, unsigned emits,
                       unsigned vertices_in, unsigned declared_out,
                       bool special, bool writes_point_size,
                       unsigned position_block);

/* Position capacity = (varying base - position base) / position block.
 * This proves descriptor separation, not hardware admission of a shape.
 */
unsigned lco_gs_plan_site_capacity(unsigned varying_count,
                                   unsigned declared_out, bool special,
                                   unsigned position_block);

void lco_gs_plan_init(struct lco_gs_plan *plan, unsigned varying_count,
                      unsigned emits, unsigned max_emits, bool special,
                      unsigned position_block, unsigned distance_groups);

unsigned lco_gs_plan_position_channel(const struct lco_gs_plan *plan,
                                      unsigned emit, unsigned component);
unsigned lco_gs_plan_varying_channel(const struct lco_gs_plan *plan,
                                     unsigned attribute, unsigned component,
                                     unsigned emit);
unsigned lco_gs_plan_position_descriptor(const struct lco_gs_plan *plan,
                                         unsigned emit, unsigned component);
unsigned lco_gs_plan_varying_descriptor(const struct lco_gs_plan *plan,
                                        unsigned attribute, unsigned component,
                                        unsigned emit);

unsigned lco_gs_plan_distance_descriptor(const struct lco_gs_plan *plan,
                                         unsigned emit, unsigned component);
unsigned lco_gs_plan_distance_channel(const struct lco_gs_plan *plan,
                                      unsigned emit, unsigned component);

enum lco_gs_record_class {
   LCO_GS_RECORD_COMPACT,
   LCO_GS_RECORD_MULTI,
   LCO_GS_RECORD_WIDE,
};

/* Shared compiler/host record contract. position_quads includes the position
 * and its payload; special reserves the layer/viewport output chunk.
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
   unsigned varying_desc_base;
   unsigned varying_row;
   unsigned threads;
   bool special;
};

#define LCO_GS_PLAN_ADJACENT_SITES 4

enum lco_gs_record_class lco_gs_record_classify(unsigned varying_count,
                                                unsigned declared_out,
                                                bool special);

void lco_gs_record_decide(unsigned varying_count, unsigned declared_out,
                          bool special, unsigned position_quads,
                          struct lco_gs_record *out);

#endif
