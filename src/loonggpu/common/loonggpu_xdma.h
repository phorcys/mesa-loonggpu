/* SPDX-License-Identifier: MIT */
#ifndef LOONGGPU_XDMA_H
#define LOONGGPU_XDMA_H
#include <stdbool.h>
#include <stdint.h>

/* One XDMA state-config packet: the header with its eight payload words, the
 * submit word, and six NOP words of padding.  The kernel's encoder and every
 * frontend here write the same 16-dword shape. */
#define LOONGGPU_XDMA_PACKET_DW 16u
#define LOONGGPU_XDMA_ROW_ELEMENTS 65535u
/* LG200's XDMA buffer-function contract caps one copy or fill at 0x3fffc0
 * bytes, even though the IB can hold more packet dwords. */
#define LOONGGPU_XDMA_MAX_LINEAR_BYTES 0x3fffc0u

/* Element width a shape admits: 8 bytes when the row, both addresses and both
 * pitches are 8-byte aligned, 4 bytes when they are 4-byte aligned, 0 when
 * neither holds.  Linear copies pass the row length as the pitch. */
uint32_t loonggpu_xdma_element(uint32_t row_bytes, uint64_t src, uint64_t dst,
                              uint32_t src_pitch, uint32_t dst_pitch);

/* Linear subset: no striding, one row, fill uses four-byte elements.  Copy:
 * eight-byte elements when source, destination and length are 8-byte aligned,
 * four-byte elements otherwise (4-byte aligned).  Distinct VAs may alias: the
 * frontend must also check BO offsets.  LG210 vendor provenance is not LG210
 * hardware admission. */
uint32_t loonggpu_xdma_linear_size(uint64_t src, uint64_t dst, uint64_t bytes,
                                  bool fill);
bool loonggpu_xdma_linear_pack(uint32_t *ib, uint32_t capacity,
                              uint64_t src, uint64_t dst, uint64_t bytes,
                              uint32_t value, bool fill);

/* Strided grid: @rows lines of @row_bytes, each line starting @src_pitch /
 * @dst_pitch bytes after the previous one.  A row wider than 65535 elements
 * splits into column chunks and more than 65535 lines into line chunks; every
 * packet carries the row pitch and its own line count.  The grid writes the
 * same 16-dword packets as the linear form, and for rows == 1 it is byte
 * identical to it (the cross-check in tests/verify_xdma_linear.py compares
 * both against the kernel encoder). */
uint32_t loonggpu_xdma_grid_size(uint32_t row_bytes, uint32_t rows,
                                 uint32_t src_pitch, uint32_t dst_pitch);
bool loonggpu_xdma_grid_pack(uint32_t *ib, uint32_t capacity,
                             uint64_t src, uint64_t dst, uint32_t row_bytes,
                             uint32_t rows, uint32_t src_pitch,
                             uint32_t dst_pitch);
#endif
