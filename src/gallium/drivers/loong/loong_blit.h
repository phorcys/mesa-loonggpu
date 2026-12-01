/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_BLIT_H
#define LOONG_BLIT_H

#include <stdbool.h>
#include <stdint.h>

struct loong_context;
struct pipe_context;
struct pipe_scissor_state;
union pipe_color_union;

bool loong_blit_init(struct loong_context *ctx);
void loong_blit_fini(struct loong_context *ctx);
/* Run the clear as a meta draw on the GPU.  @scissor, when non-NULL, is the
 * pipe->clear scissor rectangle (Y=0=top); the meta draw is clipped to it and
 * the context's own scissor state is left unchanged on return. */
bool loong_blitter_clear(struct pipe_context *pctx, unsigned buffers,
                         const union pipe_color_union *color, double depth,
                         unsigned stencil,
                         const struct pipe_scissor_state *scissor);

/* Blit routing decisions, exported so unit tests can exercise them: an exact
 * 1:1 same-format RGBA8 blit is a byte copy, and it may only take the sampled
 * GPU route when the source can produce a sampler view and the destination a
 * render target. */
struct pipe_blit_info;
bool loong_exact_rgba8_copy(const struct pipe_blit_info *info);
bool loong_blit_can_sample(const struct pipe_blit_info *info);

/* Record one CPU-transform call with the work it transformed (pixels, or
 * bytes for the row copies) and the time it took, and print the aggregate
 * every 1024 calls of any kind.  @start_ns is an os_time_get_nano() taken
 * before the path ran, or 0 to count without timing. */
void loong_fallback_note(struct loong_context *ctx, unsigned kind,
                         uint64_t work, int64_t start_ns);
/* Print the aggregate: counts, work units and ns per fallback kind. */
void loong_fallback_dump(struct loong_context *ctx);

#endif
