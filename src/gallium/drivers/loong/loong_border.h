/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_BORDER_H
#define LOONG_BORDER_H

#include <stdbool.h>
#include <stdint.h>

#include "loong_state.h"
#include "loong_descriptor.h"
#include "pipe/p_state.h"

/* A draw may carry several distinct border colours: each distinct (colour,
 * view format) pair takes its own border table entry and each sampler
 * descriptor points at its own.  Entries are 32 bytes apart - the float4 at
 * the base, the format-typed texel area at +16 - i.e. four index units in
 * the descriptor's 8-byte addressing. */
#define LOONG_MAX_BORDER_ENTRIES (2 * LOONG_MAX_TEXTURE_BINDINGS)

struct loong_border_table {
   unsigned count;
   float color[LOONG_MAX_BORDER_ENTRIES][4];
   enum pipe_format format[LOONG_MAX_BORDER_ENTRIES];
   uint8_t texel[LOONG_MAX_BORDER_ENTRIES][LOONG_BORDER_ENTRY_TEXEL_BYTES];
   unsigned texel_size[LOONG_MAX_BORDER_ENTRIES];
};

struct loong_context;
struct loong_resource;
struct loong_screen;
struct pipe_sampler_view;

/* Sampler wrap/swizzle mapping used both by the border entry packing and by
 * the descriptor records (loong_state_abi.c). */
bool loong_pipe_swizzle(unsigned swizzle, uint8_t *selector);
bool loong_pipe_wrap(unsigned wrap, uint8_t *clamp);

/* Per-draw border entries: index (adding a new entry when needed), then install
 * the whole table into the fixed per-VM object before the draw is submitted. */
int loong_border_table_index(struct loong_border_table *table,
                             const struct pipe_sampler_view *view,
                             const float color[4]);
bool loong_border_table_write(struct loong_screen *screen,
                              const struct loong_border_table *table);

/* Report a descriptor whose address cannot name mapped memory (rate limited;
 * see loong_descriptor_address_usable). */
void loong_report_unusable_descriptor(const char *what,
                                      const struct loong_resource *resource,
                                      uint64_t address, uint64_t size);

/* Report an address field of a *live* command record that was left at 0.
 *
 * VA 0 is a hole in every client VM, so any command the GPU executes with a 0
 * address there faults immediately (protection status 0x8161 for a read,
 * 0xa161 for a write) and the kernel quarantines the pipe and resets the
 * device.  Reporting is unconditional
 * rather than behind a debug flag: the condition is a guaranteed device reset,
 * and it is one predictable compare on the path that already packs the
 * descriptor.  Rate limited so the log stays readable. */
void loong_report_null_address(const char *what, uint64_t address);

#endif /* LOONG_BORDER_H */
