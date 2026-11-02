/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loong_xdma.h"

#include <errno.h>
#include <string.h>

/* XDMA copy, from loonggpu/genxml/lg200.xml (struct "XDMA Copy"):
 *
 *   [0] state config, eight payload dwords      0x00800001
 *   [1] bits 0-7 element size, 8-15 operation    1 (8 bytes) / 0 (4 bytes)
 *                                                | 1 << 8 (Copy)
 *   [2] bits 0-15 width in elements, 16-31 height
 *   [3] bits 0-48 source address low/high
 *   [4] bits 32-48 source address high (+ UMAPPED in bit 49)
 *   [5] destination address low
 *   [6] destination address high (+ UMAPPED in bit 49)
 *   [7] source pitch (bytes per line)
 *   [8] destination pitch (bytes per line)
 *   [9] submit                                  0x00000003
 *
 * The packer writes the addresses, the pitches, the geometry and the
 * element-size/operation byte; every other field stays zero. */

unsigned
loong_xdma_element_size(uint32_t row_bytes, uint64_t src_address,
                        uint64_t dst_address, uint32_t src_stride,
                        uint32_t dst_stride)
{
   if (!row_bytes || src_stride < row_bytes || dst_stride < row_bytes)
      return 0;

   /* 8-byte elements (RGBA16 lanes): preferred whenever the row, both
    * pitches and both addresses are 8-byte aligned. */
   if (!(row_bytes & 7) && !(src_address & 7) && !(dst_address & 7) &&
       !(src_stride & 7) && !(dst_stride & 7))
      return 8;

   /* 4-byte elements (RGBA8 lanes).  Element size 0 is the "4 Bytes" value
    * of the enum, and it is the fallback for shapes that are only 4-byte
    * aligned. */
   if (!(row_bytes & 3) && !(src_address & 3) && !(dst_address & 3) &&
       !(src_stride & 3) && !(dst_stride & 3))
      return 4;

   return 0;
}

static void
loong_xdma_pack_one(uint32_t packet[LOONG_XDMA_COPY_DWORDS], unsigned cpp,
                    uint64_t src_address, uint64_t dst_address,
                    uint32_t units, uint32_t rows, uint32_t src_stride,
                    uint32_t dst_stride)
{
   memset(packet, 0, LOONG_XDMA_COPY_DWORDS * sizeof(packet[0]));
   packet[0] = 0x00800001;                 /* state config, 8 payload dwords */
   packet[1] = (cpp == 8 ? 1u : 0u) | 0x100u; /* element size | operation Copy */
   packet[2] = (rows << 16) | units;
   packet[3] = (uint32_t)src_address;
   packet[4] = (uint32_t)(src_address >> 32);
   packet[5] = (uint32_t)dst_address;
   packet[6] = (uint32_t)(dst_address >> 32);
   packet[7] = src_stride;
   packet[8] = dst_stride;
   packet[9] = 0x00000003;                 /* submit */
}

bool
loong_xdma_pack_copy(uint32_t packet[LOONG_XDMA_COPY_DWORDS],
                     uint64_t src_address, uint64_t dst_address,
                     uint32_t row_bytes, uint32_t rows,
                     uint32_t src_stride, uint32_t dst_stride)
{
   const unsigned cpp =
      loong_xdma_element_size(row_bytes, src_address, dst_address, src_stride,
                              dst_stride);
   if (!packet || !cpp || !rows || rows > LOONG_XDMA_MAX_UNITS ||
       row_bytes / cpp > LOONG_XDMA_MAX_UNITS)
      return false;

   loong_xdma_pack_one(packet, cpp, src_address, dst_address, row_bytes / cpp,
                       rows, src_stride, dst_stride);
   return true;
}

unsigned
loong_xdma_pack_copy_grid(uint32_t *packets, unsigned max_packets,
                          uint64_t src_address, uint64_t dst_address,
                          uint32_t row_bytes, uint32_t rows,
                          uint32_t src_stride, uint32_t dst_stride)
{
   const unsigned cpp =
      loong_xdma_element_size(row_bytes, src_address, dst_address, src_stride,
                              dst_stride);
   if (!packets || !max_packets || !cpp || !rows)
      return 0;

   const uint32_t max_units = LOONG_XDMA_MAX_UNITS;
   const uint32_t max_rows = LOONG_XDMA_MAX_UNITS;
   const uint32_t units_total = row_bytes / cpp;
   const uint32_t units_step = units_total < max_units ? units_total : max_units;
   const uint32_t rows_step = rows < max_rows ? rows : max_rows;
   const unsigned packets_needed =
      ((units_total + units_step - 1) / units_step) *
      ((rows + rows_step - 1) / rows_step);
   if (packets_needed > max_packets)
      return 0;

   unsigned count = 0;
   for (uint32_t u = 0; u < units_total; u += units_step) {
      const uint32_t remaining = units_total - u;
      const uint32_t units = remaining < units_step ? remaining : units_step;
      const uint32_t column_offset = u * cpp;
      for (uint32_t r = 0; r < rows; r += rows_step) {
         const uint32_t rows_left = rows - r;
         const uint32_t lines = rows_left < rows_step ? rows_left : rows_step;
         loong_xdma_pack_one(&packets[count * LOONG_XDMA_COPY_DWORDS], cpp,
                             src_address + column_offset + (uint64_t)r * src_stride,
                             dst_address + column_offset + (uint64_t)r * dst_stride,
                             units, lines, src_stride, dst_stride);
         count++;
      }
   }
   return count;
}

bool
loong_xdma_ib_create(struct loong_winsys *ws, uint64_t min_bytes,
                     struct loong_xdma_ib *ib)
{
   const struct loong_winsys_info *info;
   uint64_t size;

   if (!ws || !ib)
      return false;
   memset(ib, 0, sizeof(*ib));
   info = ws->get_info(ws);
   size = min_bytes < info->min_alignment ? info->min_alignment : min_bytes;
   if (ws->bo_create(ws, size, info->min_alignment, LOONG_BO_DOMAIN_GTT,
                     LOONG_BO_CPU_ACCESS, &ib->bo))
      goto fail;
   if (ws->va_alloc(ws, size, info->min_alignment, &ib->va, &ib->address))
      goto fail;
   if (ws->bo_va_map(ib->bo, 0, size, ib->va, LOONG_VA_READ | LOONG_VA_EXECUTE))
      goto fail;
   ib->size = size;
   return true;

fail:
   loong_xdma_ib_destroy(ws, ib);
   return false;
}

void
loong_xdma_ib_destroy(struct loong_winsys *ws, struct loong_xdma_ib *ib)
{
   if (!ws || !ib)
      return;
   if (ib->va) {
      if (ib->bo)
         ws->bo_va_unmap(ib->bo, 0, ib->size, ib->va);
      ws->va_free(ib->va);
   }
   if (ib->bo)
      ws->bo_destroy(ib->bo);
   memset(ib, 0, sizeof(*ib));
}

bool
loong_xdma_submit(struct loong_winsys *ws, struct loong_cs_context *cs,
                  const struct loong_xdma_ib *ib_arg, const uint32_t *packets,
                  unsigned dwords, struct loong_bo *const *bos,
                  unsigned bo_count, uint64_t timeout_ns, int *error)
{
   struct loong_xdma_ib temp = {0};
   const struct loong_xdma_ib *ib = ib_arg;
   struct loong_bo_list *resources = NULL;
   struct loong_fence *fence = NULL;
   void *map = NULL;
   int ret;

   if (error)
      *error = 0;
   if (!ws || !cs || !packets || !dwords || !bos || !bo_count ||
       (ib_arg && (!ib_arg->bo || !ib_arg->va || !ib_arg->address))) {
      if (error)
         *error = EINVAL;
      return false;
   }

   /* The ring pads an indirect buffer to eight dwords with its NOP opcode
    * (xdma_ring_pad_ib), so the submitted extent, not the packet count, is
    * what the engine executes, and the tail has to be zero to mean NOP. */
   const unsigned padded_dwords = (dwords + 7u) & ~7u;
   const uint64_t need = (uint64_t)padded_dwords * 4;

   if (!ib) {
      if (!loong_xdma_ib_create(ws, need, &temp)) {
         if (error)
            *error = ENOMEM;
         return false;
      }
      ib = &temp;
   } else if (ib->size < need) {
      if (error)
         *error = EINVAL;
      return false;
   }

   ret = ws->bo_map(ib->bo, &map);
   if (ret || !map) {
      ret = ret ? ret : -EIO;
      goto fail;
   }
   memset(map, 0, need);
   memcpy(map, packets, (size_t)dwords * sizeof(packets[0]));
   ret = ws->bo_unmap(ib->bo);
   if (ret)
      goto fail;

   struct loong_bo *list_bos[LOONG_CS_MAX_IB + 1];
   if (bo_count > LOONG_CS_MAX_IB) {
      ret = -EINVAL;
      goto fail;
   }
   list_bos[0] = ib->bo;
   for (unsigned i = 0; i < bo_count; ++i)
      list_bos[i + 1] = bos[i];
   ret = ws->bo_list_create(ws, bo_count + 1, list_bos, NULL, &resources);
   if (ret)
      goto fail;

   const struct loong_cs_submit submit = {
      .ib_address = ib->address,
      .ib_size = (uint32_t)need,
      .ip_type = LOONG_CS_IP_DMA,
      .resources = resources,
   };
   /* The packets live in a write-combined mapping: order those stores before
    * the engine is told to read them (the GFX ring does the same in
    * loong_batch.c before its cs_submit). */
   __sync_synchronize();
   ret = ws->cs_submit(cs, &submit, &fence);
   if (ret || !fence) {
      ret = ret ? ret : -EIO;
      goto fail;
   }

   bool signaled = false;
   ret = ws->fence_wait(fence, timeout_ns, &signaled);
   ws->fence_reference(&fence, NULL);
   ws->bo_list_destroy(resources);
   resources = NULL;
   if (ret || !signaled) {
      ret = ret ? ret : -ETIMEDOUT;
      goto fail;
   }

   if (ib == &temp)
      loong_xdma_ib_destroy(ws, &temp);
   return true;

fail:
   if (fence)
      ws->fence_reference(&fence, NULL);
   if (resources)
      ws->bo_list_destroy(resources);
   if (ib == &temp)
      loong_xdma_ib_destroy(ws, &temp);
   if (error)
      *error = ret < 0 ? -ret : ret;
   return false;
}

bool
loong_xdma_copy(struct loong_winsys *ws, struct loong_cs_context *cs,
                const struct loong_xdma_ib *ib, uint64_t src_address,
                uint64_t dst_address, uint32_t row_bytes, uint32_t rows,
                uint32_t src_stride, uint32_t dst_stride,
                struct loong_bo *const *bos, unsigned bo_count,
                uint64_t timeout_ns, int *error)
{
   uint32_t packets[LOONG_XDMA_MAX_COPY_PACKETS * LOONG_XDMA_COPY_DWORDS];
   const unsigned count =
      loong_xdma_pack_copy_grid(packets, LOONG_XDMA_MAX_COPY_PACKETS,
                                src_address, dst_address, row_bytes, rows,
                                src_stride, dst_stride);
   if (!count) {
      if (error)
         *error = EINVAL;
      return false;
   }
   return loong_xdma_submit(ws, cs, ib, packets, count * LOONG_XDMA_COPY_DWORDS,
                            bos, bo_count, timeout_ns, error);
}
