/* SPDX-License-Identifier: MIT
 *
 * Userspace twin of the kernel's loonggpu_bpipe_encode_fill(): the wire
 * format is frozen in gpu/loonggpu_bpipe.c and validated there by the
 * bpipe fill selftest (1288 hardware cases).  Keep the two byte-identical.
 */
#include <string.h>

#include "loong_bpipe.h"

static bool loong_bpipe_surface_valid(const struct loong_bpipe_surface *s)
{
   if (!s->width || !s->height || s->width > 65535 || s->height > 65535 ||
       s->pitch < s->width || s->pitch > 65535 || (s->addr & 3))
      return false;
   const uint64_t bytes = ((uint64_t)(s->height - 1) * s->pitch + s->width) * 4;
   return bytes <= s->size;
}

uint32_t loong_bpipe_fill_pack(uint32_t *ib, uint32_t capacity,
                               const struct loong_bpipe_fill *f)
{
   uint64_t color = 0;

   if (!ib || !f || capacity < LOON_BPIPE_FILL_DW ||
       !loong_bpipe_surface_valid(&f->dst) || !f->width || !f->height ||
       f->width > f->dst.width || f->height > f->dst.height ||
       f->x > f->dst.width - f->width || f->y > f->dst.height - f->height)
      return 0;

   memset(ib, 0, LOON_BPIPE_FILL_DW * sizeof(*ib));
   ib[0] = 0x0a; /* CTXR */
   ib[1] = 0x01 | (162u << 20); /* CFGW: index 0, 162 words */
   uint32_t *state = ib + 2;
   state[0x00 / 4] = 1u << 5; /* BE_FILL, constant fill (no texture reads) */
   state[0x08 / 4] = f->x | (f->y << 16);
   state[0x0c / 4] = (f->x + f->width - 1) | ((f->y + f->height - 1) << 16);
   state[0x30 / 4] = (uint32_t)f->dst.addr;
   state[0x34 / 4] = (uint32_t)(f->dst.addr >> 32);
   state[0x38 / 4] = 0x688u << 16; /* vendor fill uses X,Y,Z,W */
   state[0x3c / 4] = f->dst.width | (f->dst.height << 16);
   state[0x40 / 4] = 1 | (f->dst.pitch << 16);
   state[0x50 / 4] = 1 | (7u << 4) | (17u << 9) | (8u << 17) |
                      (17u << 22) | (15u << 27);
   /* Replicated 8-bit components: the LG200 fill readback contract. */
   for (unsigned i = 0; i < 4; i++)
      color |= (uint64_t)(((f->pixel >> (8 * i)) & 0xff) * 0x101) << (16 * i);
   state[0x58 / 4] = (uint32_t)color;
   state[0x5c / 4] = (uint32_t)(color >> 32);
   ib[164] = 0x03;   /* DRAW */
   ib[165] = 0x0f05; /* SYNC: reference cache flush mask */
   return LOON_BPIPE_FILL_DW;
}