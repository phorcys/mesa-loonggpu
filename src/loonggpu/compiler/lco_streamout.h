/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_STREAMOUT_H
#define LCO_STREAMOUT_H

#include "lco_compile.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* LG200 streamout (SS) kernel compilation.  The memory-payload xfb design: the
 * vertex stage writes per-vertex xfb payload records into the argument BO, and
 * the SS kernel copies them into the transform-feedback buffer through the
 * slot-2 descriptor.  The SS stage receives hardware-initialized v0/v1 (not the
 * vertex stage's registers), so every record address comes from memory or the
 * kernel's own loop state.
 *
 * The record loop loads the slot-2 descriptor through the hydrated rw root
 * (s0:s1), loads {record_count, stride_bytes} from control_offset, then loops
 * over the payload records at payload_offset + i*stride_bytes, storing each
 * into the xfb buffer at byte offset i*stride_bytes with store_v_buff_b128
 * (a cb/czb loop). The kernel propagates carry into the high address word. */
struct lco_streamout_options {
   /* Argument-BO offset of the first payload record (4 dwords). */
   uint32_t payload_offset;
   /* rw-root slot of the transform-feedback buffer descriptor (0x20). */
   uint32_t slot2_offset;
   /* Argument-BO offset of the control dwords {record_count, stride_bytes}
    * (two dwords, 4-byte aligned). */
   uint32_t control_offset;
   bool dump_ir;
   struct lco_target_id target;
   struct lco_compile_stats *stats;
};

enum lco_status lco_compile_streamout(const struct lco_streamout_options *options,
                                      struct lco_binary *out);

#ifdef __cplusplus
}
#endif

#endif
