/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_CLEAR_H
#define LOONG_CLEAR_H

#include <stdbool.h>
#include <stdint.h>

struct loong_context;
struct pipe_context;
struct pipe_scissor_state;

union pipe_color_union;

/* Register pipe->clear and pipe->clear_texture (see loong_clear.c). */
void loong_clear_init(struct pipe_context *pctx);

/* The CPU clear fallback: used for a pure-integer colour attachment, a
 * scissored clear, and a layered/depth-only/mipmapped depth attachment.
 * Exported so the unit tests can drive it without a routing override. */
void loong_clear_cpu(struct loong_context *ctx, unsigned buffers,
                     uint32_t color_clear_mask, uint8_t stencil_clear_mask,
                     const struct pipe_scissor_state *scissor,
                     const union pipe_color_union *color, double depth,
                     unsigned stencil);

#endif /* LOONG_CLEAR_H */
