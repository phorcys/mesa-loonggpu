/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_TRANSFER_H
#define LOONG_TRANSFER_H

#include <stdbool.h>
#include <stdint.h>

struct loong_context;
struct loong_bo;
struct loong_cpu_lease;
struct loong_resource;
struct pipe_box;
struct pipe_context;
struct pipe_resource;

bool loong_bpipe_fill_rect(struct loong_context *ctx, struct pipe_resource *dst,
                           unsigned level, const struct pipe_box *box, const void *pixel);
bool loong_bpipe_copy_rect(struct loong_context *ctx, struct pipe_resource *dst,
                           unsigned level, unsigned x, unsigned y, unsigned z,
                           struct pipe_resource *src, unsigned src_level,
                           const struct pipe_box *box);

/* Scoped CPU fallback access. Callers drain queued frontend work first and
 * must not submit while holding a map. The common lease owns exclusion/cache
 * maintenance; this stack object only pairs map/unmap and START/END. For two
 * BOs acquire in bo_get_id order, merging aliases into one read/write map. */
struct loong_cpu_map {
   struct loong_bo *bo;
   struct loong_cpu_lease *lease;
   void *ptr;
};
/* Raw private BOs (query/statistics storage) use the same lease and cleanup.
 * timeout_ns == 0 polls ownership; EBUSY/ETIME leaves the context usable. */
bool loong_cpu_bo_map_begin(struct loong_context *ctx, struct loong_bo *bo,
                            unsigned access, uint64_t timeout_ns,
                            struct loong_cpu_map *map);
bool loong_cpu_map_begin(struct loong_context *ctx,
                         struct loong_resource *resource, unsigned access,
                         struct loong_cpu_map *map);
bool loong_cpu_map_end(struct loong_context *ctx, struct loong_cpu_map *map);

/* Gather CPU vertex data into private storage before any uploader allocation.
 * Missing/out-of-range vertices are zero; output padding is initialized.
 * The caller frees the returned bytes. Failure stops subsequent drawing. */
uint8_t *loong_vertex_buffer_snapshot(struct loong_context *ctx,
   struct loong_resource *resource, uint64_t offset, unsigned source_stride,
   unsigned element_bytes, unsigned output_stride, uint64_t count,
   const uint32_t *indices, int32_t index_bias);

/* Finish uploader writes before taking CPU snapshots or publishing GPU work.
 * Does not retire jobs or release their resource ownership. */
bool loong_uploads_end(struct loong_context *ctx);

/* A submission captures whole BOs. Seal their upload storage so subsequent
 * writes use a new allocation, without waiting for or releasing old jobs. */
bool loong_uploads_seal(struct loong_context *ctx);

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
