/* SPDX-License-Identifier: MIT */
#ifndef LOONG_BPIPE_H
#define LOONG_BPIPE_H

#include <stdbool.h>
#include <stdint.h>

/* LG200 2D ring solid-fill packet: 0x288 bytes of draw state followed by
 * DRAW/SYNC and padding (gpu/loonggpu_bpipe.h: LOONGGPU_BPIPE_COPY_DW). */
#define LOON_BPIPE_FILL_DW 168u

struct loong_bpipe_surface {
   uint64_t addr;
   uint64_t size;
   uint32_t width, height, pitch; /* pixels; linear 32-bit storage */
};

struct loong_bpipe_fill {
   struct loong_bpipe_surface dst;
   uint32_t x, y, width, height;
   /* Exact packed 32-bit pixel to write, without format conversion. */
   uint32_t pixel;
};

struct loong_bpipe_copy {
   struct loong_bpipe_surface src, dst;
   uint32_t src_x, src_y, dst_x, dst_y, width, height;
};

/* Returns the packet size in dwords, or 0 when the shape is not encodable. */
uint32_t loong_bpipe_fill_pack(uint32_t *ib, uint32_t capacity,
                               const struct loong_bpipe_fill *fill);
uint32_t loong_bpipe_copy_pack(uint32_t *ib, uint32_t capacity,
                               const struct loong_bpipe_copy *copy);

#endif
