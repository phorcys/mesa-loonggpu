/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* LG200 compute kernel descriptor (`.kd`) builder.  See loonggpu_kd.h. */

#include "loonggpu_kd.h"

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

/*
 * The granulated register packing.  Both counts round UP to their granule: a
 * granule is 4 VGPRs and 8 SGPRs, so 4/6/8/20 VGPRs encode as 1/2/2/5 and
 * 12/20 SGPRs as 2/3.
 */
bool
loonggpu_kd_register_counts_valid(uint32_t num_sgprs, uint32_t num_vgprs)
{
   /* +0x30 packs ceil(vgpr/4) in six bits and ceil(sgpr/8) in four bits.
    * The counts are not wrapped: 256 VGPRs would encode as granule 0, i.e. as
    * if the shader used none.  252 is the largest multiple of four the field
    * can name and 120 the SGPR equivalent, so a shader above the field's range
    * fails the launch instead of being described as using zero registers. */
   return num_sgprs <= 120u && num_vgprs <= 252u;
}

uint32_t
loonggpu_kd_granulated(uint32_t num_sgprs, uint32_t num_vgprs)
{
   const uint32_t gran_vgpr = (num_vgprs + 3u) / 4u;
   const uint32_t gran_sgpr = (num_sgprs + 7u) / 8u;
   return (gran_vgpr & 0x3fu) | ((gran_sgpr & 0xfu) << 6);
}

bool
loonggpu_kd_build(uint8_t *out, size_t out_size, const struct loonggpu_kd *kd)
{
   if (!out || !kd || out_size < LOONGGPU_KD_SIZE)
      return false;
   /* An entry of zero would jump nowhere. */
   if (!kd->entry)
      return false;
   if (!loonggpu_kd_register_counts_valid(kd->num_sgprs, kd->num_vgprs))
      return false;

   memset(out, 0, LOONGGPU_KD_SIZE);

   put_u32(out + LOONGGPU_KD_OFF_FLAGS, LOONGGPU_KD_FLAGS);

   /* Geometry stays zero: it is carried by the AQL packet and the
    * implicit-argument block. */

   /* +0x1c is the declared LDS window.  +0x18 private_segment_size stays
    * zero; the per-dispatch scratch segment is patched in by
    * loonggpu_mcs_patch_kd(). */
   put_u32(out + LOONGGPU_KD_OFF_SHARED_SIZE, kd->shared_segment_size);

   put_u64(out + LOONGGPU_KD_OFF_ENTRY, kd->entry);
   /* +0x28 kernelarg_address stays zero; the AQL packet carries it. */

   /* num_sgprs is the compiler's ordinary allocatable high-water and
    * deliberately excludes the hardware-provided kernarg/group-id window:
    * group_id_x lives at s11 (rsrc1's kernel_sgpr_cnt) and is not part of the
    * launch count.  The compute RA reserves s6/s7 and s11-s13, so no temporary
    * is allocated over them. */
   put_u32(out + LOONGGPU_KD_OFF_GRANULATED,
           loonggpu_kd_granulated(kd->num_sgprs, kd->num_vgprs));
   put_u32(out + LOONGGPU_KD_OFF_RSRC1, LOONGGPU_KD_RSRC1);

   return true;
}