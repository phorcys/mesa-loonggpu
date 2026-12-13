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

/* Each measured draw writes two 64-bit samples to one resident BO. */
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
   unsigned pending_pairs;
   struct loong_fence *last_write;
   /* Occlusion accumulates completed, context-local draw deltas. */
   uint64_t result;
   /* draw_count at glBeginQuery; used to complete empty brackets on the
    * CPU instead of submitting a bare query IB. */
   uint64_t begin_draw_count;
};

/* Caller has completed the submission carrying the pending query packets.
 * Read all results under common CPU leases before publishing any list state. */
bool loong_query_readback(struct loong_context *ctx);
void loong_query_flush(struct loong_context *ctx);

struct loong_query *loong_query_draw_counter(struct loong_context *ctx);
bool loong_query_collect(struct loong_context *ctx, struct loong_query *query, bool wait);
void loong_query_queue_pair(struct loong_context *ctx, struct loong_query *query);
bool loong_query_finish_draw(struct loong_context *ctx, struct loong_query *counter);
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
bool loong_primitives_query_active(struct loong_context *ctx);

void loong_query_init(struct loong_context *ctx);

#endif
