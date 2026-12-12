/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_XDMA_H
#define LOONG_XDMA_H

#include <stdbool.h>
#include <stdint.h>

#include "loong_winsys.h"
#include "loonggpu_xdma.h"

/* One XDMA copy packet: the state-config header with its eight payload dwords
 * (LG200_XDMA_COPY in loonggpu/genxml/lg200.xml), the submit word, and the six
 * NOP words of padding the kernel encoder and loonggpu_xdma.c also write. */
#define LOONG_XDMA_COPY_DWORDS LOONGGPU_XDMA_PACKET_DW

/* The engine describes a copy as Width elements per line and a 16-bit line
 * count; the kernel splits longer transfers the same way
 * (xdma_emit_copy_buffer). */
#define LOONG_XDMA_MAX_UNITS 0xFFFFu

/* Most packets one copy may take.  The two split axes are columns (a row
 * wider than 65535 elements) and lines (more than 65535 rows); sixteen covers
 * 8 MiB rows and a million lines, far past any shape copied in one go.  A
 * shape that needs more is refused so the caller can use a path that is not
 * limited by the packet format. */
#define LOONG_XDMA_MAX_COPY_PACKETS 16

/* Pack one linear-to-linear copy.  The element size is 8 bytes when every
 * address, pitch and the row length is 8-byte aligned (the RGBA16 lane shape
 * the kernel and the Vulkan driver use), otherwise 4 bytes (the RGBA8 lane
 * shape).  Returns false when the shape is not expressible in one packet: the
 * caller splits it with loong_xdma_pack_copy_grid(). */
bool loong_xdma_pack_copy(uint32_t packet[LOONG_XDMA_COPY_DWORDS],
                          uint64_t src_address, uint64_t dst_address,
                          uint32_t row_bytes, uint32_t rows,
                          uint32_t src_stride, uint32_t dst_stride);

/* Pack a copy of rows x row_bytes as one packet per (column chunk, line
 * chunk) pair.  Returns the number of packets written, or 0 when the shape
 * cannot be expressed at all in packet_count * sizeof(packet[0]) bytes. */
unsigned loong_xdma_pack_copy_grid(uint32_t *packets, unsigned max_packets,
                                   uint64_t src_address, uint64_t dst_address,
                                   uint32_t row_bytes, uint32_t rows,
                                   uint32_t src_stride, uint32_t dst_stride);

/* Element width the packer selects for a shape: 8, 4, or 0 when neither
 * works.  Exposed for the tests and for callers that must know whether an
 * XDMA copy can express their shape before building one. */
unsigned loong_xdma_element_size(uint32_t row_bytes, uint64_t src_address,
                                 uint64_t dst_address, uint32_t src_stride,
                                 uint32_t dst_stride);

/* A reusable indirect buffer for DMA submissions.
 *
 * A caller that issues many copies keeps one instead of creating a BO and a VA
 * mapping per copy: every such pair is a page-table update plus a teardown in
 * the kernel, and a stream of them is pure VM churn.  A submission is
 * fence-waited before it returns, so one buffer serves a caller that serialises
 * its copies. */
struct loong_xdma_ib {
   struct loong_bo *bo;
   struct loong_va *va;
   uint64_t address;
   uint64_t size;
};

/* Create and map an indirect buffer of at least min_bytes. */
bool loong_xdma_ib_create(struct loong_winsys *ws, uint64_t min_bytes,
                          struct loong_xdma_ib *ib);
void loong_xdma_ib_destroy(struct loong_winsys *ws, struct loong_xdma_ib *ib);

/* Submit dwords of already-packed XDMA packets to the DMA queue with bos
 * resident and wait for the submission's fence.  ib may be NULL, in which case
 * a temporary indirect buffer is created and destroyed for this submission.
 * Shared by the Gallium and Vulkan drivers; *error receives the failing errno
 * on false. */
bool loong_transfer_submit(struct loong_winsys *ws, struct loong_cs_context *cs,
                           enum loong_cs_ip_type engine, const struct loong_xdma_ib *ib,
                           const uint32_t *packets, unsigned dwords,
                           struct loong_bo *const *bos, unsigned bo_count,
                           uint64_t timeout_ns, int *error,
                           struct loong_submit_receipt *receipt);

bool loong_xdma_submit(struct loong_winsys *ws, struct loong_cs_context *cs,
                       const struct loong_xdma_ib *ib, const uint32_t *packets,
                       unsigned dwords, struct loong_bo *const *bos,
                       unsigned bo_count, uint64_t timeout_ns, int *error);

/* Pack and submit one strided copy between two GPU addresses. */
bool loong_xdma_copy(struct loong_winsys *ws, struct loong_cs_context *cs,
                     const struct loong_xdma_ib *ib, uint64_t src_address,
                     uint64_t dst_address, uint32_t row_bytes, uint32_t rows,
                     uint32_t src_stride, uint32_t dst_stride,
                     struct loong_bo *const *bos, unsigned bo_count,
                     uint64_t timeout_ns, int *error);

#endif
