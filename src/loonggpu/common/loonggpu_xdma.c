/* SPDX-License-Identifier: MIT */
#include "loonggpu_xdma.h"
#include <string.h>

#include "loonggpu_spec.h"

#define XDMA_VA_LIMIT (1ull << 40)

uint32_t
loonggpu_xdma_element(uint32_t row_bytes, uint64_t src, uint64_t dst,
                      uint32_t src_pitch, uint32_t dst_pitch)
{
   if (!row_bytes || src_pitch < row_bytes || dst_pitch < row_bytes)
      return 0;
   /* 8-byte elements (RGBA16 lanes) whenever the row, both addresses and both
    * pitches are 8-byte aligned; 4-byte elements (RGBA8 lanes) when they are
    * 4-byte aligned.  The element-size field is 0 for four bytes and 1 for
    * eight, the same encoding genxml's "XDMA Copy" describes. */
   if (!(row_bytes & 7) && !(src & 7) && !(dst & 7) &&
       !(src_pitch & 7) && !(dst_pitch & 7))
      return 8;
   if (!(row_bytes & 3) && !(src & 3) && !(dst & 3) &&
       !(src_pitch & 3) && !(dst_pitch & 3))
      return 4;
   return 0;
}

/* Fill only ever uses four-byte elements. */
static uint32_t
loonggpu_xdma_fill_element(uint64_t dst, uint64_t bytes)
{
   return (dst & 3) || (bytes & 3) ? 0 : 4;
}

static uint32_t
loonggpu_xdma_packets(uint64_t elements)
{
   if (!elements)
      return 0;
   return (uint32_t)((elements / LOONGGPU_XDMA_ROW_ELEMENTS +
                      !!(elements % LOONGGPU_XDMA_ROW_ELEMENTS)) *
                     (uint64_t)LOONGGPU_XDMA_PACKET_DW);
}

uint32_t
loonggpu_xdma_linear_size(uint64_t src, uint64_t dst, uint64_t bytes, bool fill)
{
   if (!bytes || bytes > UINT32_MAX)
      return 0;
   const uint32_t element = fill ? loonggpu_xdma_fill_element(dst, bytes)
                                : loonggpu_xdma_element((uint32_t)bytes, src, dst,
                                                        (uint32_t)bytes,
                                                        (uint32_t)bytes);
   if (!element || dst >= XDMA_VA_LIMIT || bytes > XDMA_VA_LIMIT - dst)
      return 0;
   if (!fill && (src >= XDMA_VA_LIMIT || bytes > XDMA_VA_LIMIT - src ||
                 (src < dst + bytes && dst < src + bytes)))
      return 0;
   return loonggpu_xdma_packets(bytes / element);
}

bool
loonggpu_xdma_linear_pack(uint32_t *ib, uint32_t capacity,
                         uint64_t src, uint64_t dst, uint64_t bytes,
                         uint32_t value, bool fill)
{
   const uint32_t used = loonggpu_xdma_linear_size(src, dst, bytes, fill);
   const uint32_t element = fill ? loonggpu_xdma_fill_element(dst, bytes)
                                : loonggpu_xdma_element((uint32_t)bytes, src, dst,
                                                        (uint32_t)bytes,
                                                        (uint32_t)bytes);
   if (!ib || !used || capacity < used || !element)
      return false;
   memset(ib, 0, (size_t)used * sizeof(*ib));
   uint64_t elements = bytes / element;
   for (uint32_t offset = 0; elements; offset += LOONGGPU_XDMA_PACKET_DW) {
      const uint32_t width = elements < LOONGGPU_XDMA_ROW_ELEMENTS ?
                             (uint32_t)elements : LOONGGPU_XDMA_ROW_ELEMENTS;
      uint32_t *packet = ib + offset;
      packet[0] = 0x00800001; /* STSCFG, eight state words. */
      packet[1] = fill ? 0x700 : (element == 8 ? 0x101 : 0x100);
      packet[2] = (1u << 16) | width;
      packet[3] = fill ? value : (uint32_t)src;
      packet[4] = fill ? 0 : src >> 32;
      packet[5] = (uint32_t)dst;
      packet[6] = dst >> 32;
      packet[7] = fill ? 0 : width * element;
      packet[8] = width * element;
      packet[9] = 0x03; /* SBMT, then six NOPs. */
      elements -= width;
      src += (uint64_t)width * element;
      dst += (uint64_t)width * element;
   }
   return true;
}

uint32_t
loonggpu_xdma_grid_size(uint32_t row_bytes, uint32_t rows, uint32_t src_pitch,
                        uint32_t dst_pitch)
{
   /* Upper bound: the widest split uses four-byte elements. */
   if (!row_bytes || !rows || src_pitch < row_bytes || dst_pitch < row_bytes)
      return 0;
   const uint32_t units = row_bytes / 4;
   if (!units)
      return 0;
   const uint64_t columns = (units + LOONGGPU_XDMA_ROW_ELEMENTS - 1) / LOONGGPU_XDMA_ROW_ELEMENTS;
   const uint64_t lines = ((uint64_t)rows + LOONGGPU_XDMA_ROW_ELEMENTS - 1) / LOONGGPU_XDMA_ROW_ELEMENTS;
   const uint64_t packets = columns * lines;
   if (packets > UINT32_MAX / LOONGGPU_XDMA_PACKET_DW)
      return 0;
   return (uint32_t)packets * LOONGGPU_XDMA_PACKET_DW;
}

bool
loonggpu_xdma_grid_pack(uint32_t *ib, uint32_t capacity, uint64_t src,
                        uint64_t dst, uint32_t row_bytes, uint32_t rows,
                        uint32_t src_pitch, uint32_t dst_pitch)
{
   const uint32_t element = loonggpu_xdma_element(row_bytes, src, dst,
                                                  src_pitch, dst_pitch);
   if (!ib || !rows || !element)
      return false;
   const uint32_t units_total = row_bytes / element;
   if (!units_total)
      return false;
   const uint32_t units_step = units_total < LOONGGPU_XDMA_ROW_ELEMENTS ?
                               units_total : LOONGGPU_XDMA_ROW_ELEMENTS;
   const uint32_t rows_step = rows < LOONGGPU_XDMA_ROW_ELEMENTS ? rows : LOONGGPU_XDMA_ROW_ELEMENTS;
   const uint64_t columns = (units_total + units_step - 1) / units_step;
   const uint64_t lines = ((uint64_t)rows + rows_step - 1) / rows_step;
   const uint64_t packets = columns * lines;
   if (packets > UINT32_MAX / LOONGGPU_XDMA_PACKET_DW)
      return false;
   const uint32_t used = (uint32_t)packets * LOONGGPU_XDMA_PACKET_DW;
   if (capacity < used)
      return false;
   memset(ib, 0, (size_t)used * sizeof(*ib));

   unsigned count = 0;
   for (uint32_t u = 0; u < units_total; u += units_step) {
      const uint32_t remaining = units_total - u;
      const uint32_t units = remaining < units_step ? remaining : units_step;
      const uint64_t column_offset = (uint64_t)u * element;
      for (uint32_t r = 0; r < rows; r += rows_step) {
         const uint32_t rows_left = rows - r;
         const uint32_t lines = rows_left < rows_step ? rows_left : rows_step;
         uint32_t *packet = ib + count * LOONGGPU_XDMA_PACKET_DW;
         count++;
         packet[0] = 0x00800001; /* STSCFG, eight state words. */
         packet[1] = element == 8 ? 0x101 : 0x100;
         packet[2] = (lines << 16) | units;
         packet[3] = (uint32_t)(src + column_offset + (uint64_t)r * src_pitch);
         packet[4] = (uint32_t)((src + column_offset + (uint64_t)r * src_pitch) >> 32);
         packet[5] = (uint32_t)(dst + column_offset + (uint64_t)r * dst_pitch);
         packet[6] = (uint32_t)((dst + column_offset + (uint64_t)r * dst_pitch) >> 32);
         /* One line's pitch is unused by the engine, so the grid spells it
          * the way the linear form does and the two stay byte-identical. */
         packet[7] = rows == 1 ? units * element : src_pitch;
         packet[8] = rows == 1 ? units * element : dst_pitch;
         packet[9] = 0x03; /* SBMT, then six NOPs. */
      }
   }
   return true;
}

_Static_assert(XDMA_VA_LIMIT == (1ULL << LOONGGPU_SPEC_VM_VA_BITS),
               "XDMA virtual address width agreement");
