/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * LG200 AQL kernel-dispatch packet builder.
 *
 * The builder writes one 64-byte record and nothing else; publishing it (ring
 * placement, kernarg buffer, doorbell) belongs to the submit path.
 */

#include "loongvk_aql.h"

#include <string.h>

static void
put_u16(uint8_t *p, uint16_t v)
{
   /* The packet is little-endian on the wire, like every other LG200
    * descriptor this driver writes.  Write it byte-wise so the layout does not
    * depend on the host's endianness. */
   p[0] = (uint8_t)(v & 0xffu);
   p[1] = (uint8_t)((v >> 8) & 0xffu);
}

static void
put_u32(uint8_t *p, uint32_t v)
{
   p[0] = (uint8_t)(v & 0xffu);
   p[1] = (uint8_t)((v >> 8) & 0xffu);
   p[2] = (uint8_t)((v >> 16) & 0xffu);
   p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static void
put_u64(uint8_t *p, uint64_t v)
{
   put_u32(p, (uint32_t)(v & 0xffffffffu));
   put_u32(p + 4, (uint32_t)(v >> 32));
}

bool
loongvk_aql_build_dispatch(uint8_t *out, size_t out_size,
                           const struct loongvk_aql_dispatch *d)
{
   if (!out || !d || out_size < LOONGVK_AQL_PACKET_SIZE)
      return false;

   /* A zero workgroup dimension is not a 1-wide group; it is a malformed
    * dispatch.  Vulkan forbids it, and the hardware contract says the sizes
    * come from this field, so reject rather than let it become a silent
    * no-op. */
   for (unsigned i = 0; i < 3; ++i)
      if (d->workgroup_size[i] == 0)
         return false;

   /* The grid is a 32-bit count per dimension; zero means "no workgroups",
    * which Vulkan permits for a dispatch (it is a legal no-op), so accept it
    * and let the packet say so. */

   memset(out, 0, LOONGVK_AQL_PACKET_SIZE);

   put_u16(out + LOONGVK_AQL_OFF_HEADER, LOONGVK_AQL_HEADER);
   put_u16(out + LOONGVK_AQL_OFF_SETUP, LOONGVK_AQL_SETUP);

   put_u16(out + LOONGVK_AQL_OFF_WORKGROUP_X, d->workgroup_size[0]);
   put_u16(out + LOONGVK_AQL_OFF_WORKGROUP_Y, d->workgroup_size[1]);
   put_u16(out + LOONGVK_AQL_OFF_WORKGROUP_Z, d->workgroup_size[2]);
   /* reserved0 at +10 stays zero. */

   put_u32(out + LOONGVK_AQL_OFF_GRID_X, d->grid_size[0]);
   put_u32(out + LOONGVK_AQL_OFF_GRID_Y, d->grid_size[1]);
   put_u32(out + LOONGVK_AQL_OFF_GRID_Z, d->grid_size[2]);

   put_u32(out + LOONGVK_AQL_OFF_PRIVATE_SEG, d->private_segment_size);
   put_u32(out + LOONGVK_AQL_OFF_GROUP_SEG, d->group_segment_size);

   put_u64(out + LOONGVK_AQL_OFF_KERNEL_OBJECT, d->kernel_object);
   put_u64(out + LOONGVK_AQL_OFF_KERNARG, d->kernarg_address);

   /* reserved2 at +48 was zeroed above and is never written.  The completion
    * signal is written whole; zero is a valid value (completion is then
    * tracked through the CPIPE interrupt instead). */
   put_u64(out + LOONGVK_AQL_OFF_COMPLETION, d->completion_signal);

   return true;
}