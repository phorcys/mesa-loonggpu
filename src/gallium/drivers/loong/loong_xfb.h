/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_XFB_H
#define LOONG_XFB_H

#include "pipe/p_state.h"

#include <stdbool.h>
#include <stdint.h>

struct loong_context;
struct pipe_context;

/* Register the stream-output target lifecycle callbacks (loong_xfb.c). */
void loong_xfb_init(struct pipe_context *pctx);

/* XFB accounting shared with the draw path: whether a streamout is active,
 * the per-buffer/overall record strides, how many records one invocation
 * stores, and how many vertices complete a primitive.  The expansion itself
 * stays in the draw path because it also owns the uploads' residency. */
bool loong_gs_streamout_active(const struct loong_context *ctx);
unsigned loong_xfb_complete_vertices(enum mesa_prim mode, uint64_t count);
uint16_t loong_xfb_stride_for_buffer(const struct loong_context *ctx,
                                     unsigned buffer);
uint16_t loong_xfb_stride(const struct loong_context *ctx);
unsigned loong_gs_streamout_records(const struct loong_context *ctx);
bool loong_gs_owns_xfb(const struct loong_context *ctx);
unsigned loong_gs_output_vpp(const struct loong_context *ctx);

#endif /* LOONG_XFB_H */
