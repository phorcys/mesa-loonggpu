/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loonggpu_cs_kernarg.h"

#include <string.h>

static void
put_u16(uint8_t *p, uint16_t v)
{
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
loonggpu_cs_kernarg_build(uint8_t *out, size_t out_size,
                         const struct loonggpu_cs_kernarg *args)
{
   if (!out || !args || out_size < LOONGGPU_CS_KERNARG_SIZE)
      return false;

   /* A local size of zero is not representable in the hardware field (and is
    * not a legal Vulkan workgroup size).  A grid of zero is a legal no-op, so
    * only the group size is checked non-zero. */
   for (unsigned i = 0; i < 3; ++i) {
      if (args->group_size[i] == 0 || args->group_size[i] > 0xffffu)
         return false;
   }

   memset(out, 0, LOONGGPU_CS_KERNARG_SIZE);

   for (unsigned i = 0; i < 3; ++i)
      put_u32(out + LOONGGPU_CS_KERNARG_OFF_BLOCK_COUNT + i * 4u,
              args->block_count[i]);

   /* The three u16 group sizes are packed two-per-word: x|y share +12 and z
    * is the low half of +16.  Writing them individually is still correct
    * because each u16 lies wholly inside one word (and the buffer was zeroed).
    * The high half of +16 is reserved/remainder_x and stays zero. */
   put_u16(out + LOONGGPU_CS_KERNARG_OFF_GROUP_SIZE + 0u,
           (uint16_t)args->group_size[0]);
   put_u16(out + LOONGGPU_CS_KERNARG_OFF_GROUP_SIZE + 2u,
           (uint16_t)args->group_size[1]);
   put_u16(out + LOONGGPU_CS_KERNARG_OFF_GROUP_SIZE + 4u,
           (uint16_t)args->group_size[2]);

   /* remainder_* (+18..+23) and grid_dims (+24) stay zero: nothing in this
    * driver reads them, so no value is defined for them here.  See the
    * header. */

   for (unsigned i = 0; i < 3; ++i)
      put_u64(out + LOONGGPU_CS_KERNARG_OFF_GLOBAL_OFFSET + i * 8u,
              (uint64_t)args->global_offset[i]);

   return true;
}