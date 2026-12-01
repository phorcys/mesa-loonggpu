/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_QUERY_H
#define LOONG_QUERY_H

#include "pipe/p_context.h"

#include <stdint.h>

struct loong_context;

/* Occlusion query selector: the counter reports a covered-sample count. */
#define LOONG_QUERY_SELECTOR_OCCLUSION UINT32_C(0x400000)
/* PRIMITIVES_GENERATED selector; same 0x0c/0x0d begin/end packet form as
 * the occlusion counter. */
#define LOONG_QUERY_SELECTOR_PRIMITIVES_GENERATED UINT32_C(0x2000)
/* PRIMITIVES_EMITTED (streamout end) selector: the packet carries
 * selector 0x20000. */
#define LOONG_QUERY_SELECTOR_PRIMITIVES_EMITTED UINT32_C(0x20000)
/* The query selector for a counter query type. */
static inline uint32_t
loong_query_selector(enum pipe_query_type type)
{
   if (type == PIPE_QUERY_PRIMITIVES_GENERATED)
      return LOONG_QUERY_SELECTOR_PRIMITIVES_GENERATED;
   if (type == PIPE_QUERY_PRIMITIVES_EMITTED)
      return LOONG_QUERY_SELECTOR_PRIMITIVES_EMITTED;
   return LOONG_QUERY_SELECTOR_OCCLUSION;
}
/* Time elapsed: the begin packet is [selector 1<<8 | 0x13, va_lo, va_hi],
 * the end packet is [0x3, selector 0x200<<8 | 0x13, va_lo, va_hi] and
 * writes its timestamp at va + 8. */
#define LOONG_QUERY_SELECTOR_TIMESTAMP_BEGIN UINT32_C(1)
#define LOONG_QUERY_SELECTOR_TIMESTAMP_END UINT32_C(0x200)
#define LOONG_QUERY_TIMESTAMP_OPCODE UINT32_C(0x13)

/* The timestamp counter runs at 750 MHz, so nanoseconds = ticks * 1e9 /
 * 750e6 = ticks * 4 / 3 exactly. */
static inline uint64_t
loong_ticks_to_ns(uint64_t ticks)
{
   return (ticks / 3) * 4 + ((ticks % 3) * 4) / 3;
}

/* One hardware query object: a 16-byte GPU-writable result buffer at a
 * fixed VA.  A query packet writes an 8-byte value at the address it
 * carries.  When the blitter suspends active queries, the pre-suspension
 * count is sampled into the second 8-byte slot (va + 8) and summed back
 * in. */
struct loong_query {
   struct loong_context *ctx;
   struct loong_bo *bo;
   /* Winsys handle for the BO's VA mapping.  bo_va_unmap() requires the
    * handle that bo_va_map() returned (it validates va != NULL), and only
    * va_free() returns the VA to the allocator, so both are kept here. */
   struct loong_va *va_handle;
   uint64_t va;
   enum pipe_query_type type;
   bool begun;
   bool ended;
   bool complete;
   bool suspended;
   /* An occlusion bracket is measured as the difference of two samples of the
    * monotonic hardware counter instead of being opened with a reset.  The
    * reset (0x0d) is applied when the packet is parsed, so fragments of an
    * earlier submission that are still in flight at the counter's pipeline
    * stage are added to the bracket that was just opened.  A *sample* (0x0c)
    * placed after a real draw in the same buffer is drained, which is what
    * makes the end packet exact; taking the same sample at the start and
    * subtracting it needs no reset and can neither lose nor gain fragments.
    * begin_sample_pending: the start sample is still queued.
    * sample_base: the counter value every later sample is measured against -
    * the start sample while the bracket runs unbroken, and 0 after a blitter
    * suspension re-opened it with a reset.  partial accumulates the
    * pre-suspension counts, each already measured against its own base, so the
    * final result is (end - sample_base) + partial for every mixture. */
   bool begin_sample_pending;
   uint64_t begin_sample;
   uint64_t sample_base;
   uint64_t partial;
   uint64_t result;
   /* draw_count at glBeginQuery; used to complete empty brackets on the
    * CPU instead of submitting a bare query IB. */
   uint64_t begin_draw_count;
};

/* Caller has completed the submission carrying the pending query packets.
 * Read all results under common CPU leases before publishing any list state. */
bool loong_query_readback(struct loong_context *ctx);
void loong_query_flush(struct loong_context *ctx);

/* Issue the deferred occlusion start sample before the first draw. */
void loong_query_flush_pending_begin(struct loong_context *ctx);
void loong_render_condition(struct pipe_context *pctx,
                            struct pipe_query *query, bool condition,
                            enum pipe_render_cond_flag mode);
bool loong_render_condition_active(struct pipe_context *pctx);
void loong_set_active_query_state(struct pipe_context *pctx, bool enable);

struct pipe_query *loong_create_query(struct pipe_context *pctx,
                                      unsigned query_type,
                                      unsigned index);
void loong_destroy_query(struct pipe_context *pctx,
                         struct pipe_query *query);
bool loong_begin_query(struct pipe_context *pctx, struct pipe_query *query);
bool loong_end_query(struct pipe_context *pctx, struct pipe_query *query);
bool loong_get_query_result(struct pipe_context *pctx,
                            struct pipe_query *query, bool wait,
                            union pipe_query_result *result);
/* Query accounting shared with the draw path (loong_query.c). */
bool loong_query_begin_in_submission(const struct loong_context *ctx,
                                     const struct loong_query *query);
bool loong_primitives_query_active(struct loong_context *ctx);

void loong_query_init(struct loong_context *ctx);

#endif
