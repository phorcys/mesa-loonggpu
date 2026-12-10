/* SPDX-License-Identifier: MIT
 *
 * Userspace twin of the kernel's BPIPE fill and 1:1 copy encoders. The wire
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

uint32_t loong_bpipe_copy_pack(uint32_t *ib, uint32_t capacity,
                               const struct loong_bpipe_copy *c)
{
   const uint64_t va_limit = UINT64_C(1) << 40;
   if (!c || !loong_bpipe_surface_valid(&c->src) || !loong_bpipe_surface_valid(&c->dst) ||
       c->src.addr >= va_limit || c->dst.addr >= va_limit ||
       c->src.size > va_limit - c->src.addr || c->dst.size > va_limit - c->dst.addr ||
       !c->width || !c->height ||
       c->width > c->src.width || c->width > c->dst.width ||
       c->height > c->src.height || c->height > c->dst.height ||
       c->src_x > c->src.width - c->width || c->src_y > c->src.height - c->height ||
       c->dst_x > c->dst.width - c->width || c->dst_y > c->dst.height - c->height ||
       (c->src.addr < c->dst.addr + c->dst.size &&
        c->dst.addr < c->src.addr + c->src.size))
      return 0;
   if (!ib)
      return LOON_BPIPE_FILL_DW;
   if (capacity < LOON_BPIPE_FILL_DW)
      return 0;

   memset(ib, 0, LOON_BPIPE_FILL_DW * sizeof(*ib));
   ib[0] = 0x0a;
   ib[1] = 0x01 | (162u << 20);
   uint32_t *state = ib + 2;
   state[0x00 / 4] = 2 | (0x60au << 8);
   state[0x08 / 4] = c->dst_x | (c->dst_y << 16);
   state[0x0c / 4] = (c->dst_x + c->width - 1) | ((c->dst_y + c->height - 1) << 16);
   state[0x10 / 4] = c->src_x << 15;
   state[0x14 / 4] = c->src_y << 15;
   state[0x18 / 4] = 1u << 24;
   state[0x1c / 4] = 1u << 24;
   state[0x20 / 4] = (uint32_t)c->src.addr;
   state[0x24 / 4] = (uint32_t)(c->src.addr >> 32);
   state[0x28 / 4] = c->src.width | (c->src.height << 16);
   state[0x2c / 4] = 2 | (0x0au << 8) | (c->src.pitch << 16);
   state[0x30 / 4] = (uint32_t)c->dst.addr;
   state[0x34 / 4] = (uint32_t)(c->dst.addr >> 32);
   state[0x38 / 4] = 0x60au << 16;
   state[0x3c / 4] = c->dst.width | (c->dst.height << 16);
   state[0x40 / 4] = 1 | (c->dst.pitch << 16);
   state[0x50 / 4] = (7u << 4) | (17u << 9) | (8u << 17) |
                      (17u << 22) | (15u << 27);
   ib[164] = 0x03;
   ib[165] = 0x0f05;
   return LOON_BPIPE_FILL_DW;
}
