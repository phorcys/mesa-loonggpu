/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_TRANSFER_H
#define LOONG_TRANSFER_H

#include <stdbool.h>
#include <stdint.h>

struct loong_context;
struct loong_resource;
struct pipe_box;
struct pipe_context;
struct pipe_resource;

/* Register the pipe_context map/unmap/flush/subdata callbacks (see
 * loong_transfer.c). */
void loong_transfer_context_init(struct pipe_context *pctx);

/* Release what loong_transfer_context_init() (and the copy engine) allocated
 * for this context. */
void loong_transfer_context_fini(struct pipe_context *pctx);

/* Copy a byte range between two buffers with the copy engine.  Returns false
 * when the range is not expressible as a DMA packet (alignment, overlap) so
 * the caller runs its own path. */
bool loong_buffer_copy_xdma(struct loong_context *ctx, struct loong_resource *dst,
                            uint64_t dst_offset, struct loong_resource *src,
                            uint64_t src_offset, uint32_t size);

/* Buffer <-> image copy, the operation behind GL's pixel-buffer-object
 * transfers (see loong_transfer.c). */
void loong_image_copy_buffer(struct pipe_context *pctx, struct pipe_resource *pdst,
                             struct pipe_resource *psrc, unsigned buffer_offset,
                             unsigned buffer_stride,
                             unsigned buffer_layer_stride, unsigned level,
                             const struct pipe_box *box);

#endif /* LOONG_TRANSFER_H */
