/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * LG200 compute kernel descriptor (the `.kd` record).
 *
 * The AQL kernel-dispatch packet's `kernel_object` is the GPU virtual address
 * of this 96-byte record, not the address of the shader code; the entry
 * address is a field inside the record.
 *
 * Two layout properties:
 *
 *  1. +0x30 holds the granulated register counts, and the same dword is also
 *     read as `compute_program_rsrc0`.  Bit 6 is the granulated SGPR count.
 *  2. Geometry (+0x04..+0x14) and `kernelarg_address` (+0x28) are zero.
 *     Geometry arrives through the AQL packet and the implicit-argument block,
 *     kernarg through the packet; the fields exist but stay zero.
 */

#ifndef LOONGGPU_KD_H
#define LOONGGPU_KD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define LOONGGPU_KD_SIZE 96u

/* Absolute byte offsets within the record. */
#define LOONGGPU_KD_OFF_FLAGS            0u
#define LOONGGPU_KD_OFF_GROUP_SIZE_X     4u
#define LOONGGPU_KD_OFF_GROUP_SIZE_Y     6u
#define LOONGGPU_KD_OFF_GROUP_SIZE_Z     8u
#define LOONGGPU_KD_OFF_RESERVED2       10u
#define LOONGGPU_KD_OFF_KERNEL_SIZE_X   12u
#define LOONGGPU_KD_OFF_KERNEL_SIZE_Y   16u
#define LOONGGPU_KD_OFF_KERNEL_SIZE_Z   20u
#define LOONGGPU_KD_OFF_PRIVATE_SIZE    24u
#define LOONGGPU_KD_OFF_SHARED_SIZE     28u
#define LOONGGPU_KD_OFF_ENTRY           32u
#define LOONGGPU_KD_OFF_KERNARG         40u
#define LOONGGPU_KD_OFF_GRANULATED      48u
#define LOONGGPU_KD_OFF_RSRC1           52u

/*
 * Flags word (+0x00): 0x0fac decodes to the enable bits this record relies on.
 * It is a constant of the compute launch path.
 */
#define LOONGGPU_KD_FLAGS 0x0facu

/* rsrc1 (+0x34): kernel_sgpr_cnt at bit 1 (4 bits), group_sgpr_cnt at bit 5
 * (3 bits).  Both are constants of the compute ABI. */
#define LOONGGPU_KD_KERNEL_SGPR_CNT 11u
#define LOONGGPU_KD_GROUP_SGPR_CNT 3u
#define LOONGGPU_KD_RSRC1                                                    \
   ((LOONGGPU_KD_KERNEL_SGPR_CNT << 1) | (LOONGGPU_KD_GROUP_SGPR_CNT << 5))

/*
 * rsrc1 bits 14:21 - the floating-point execution mode.  Four 2-bit fields:
 * float_round_mode_32, float_round_mode_16_64, float_denorm_mode_32 and
 * float_denorm_mode_16_64.  Denorm flush mode: 0 flushes source and output,
 * 1 flushes output, 2 flushes source, 3 does not flush (see shape_rsrc1 in
 * loonggpu_mcs.c).
 *
 * The compute pipe cannot get DenormFlushToZero any other way: the mode is
 * per-dispatch, and the graphics pipe, which has no such field, flushes
 * natively.
 */
#define LOONGGPU_KD_DENORM_FLUSH_SOURCE_OUTPUT 0u
#define LOONGGPU_KD_DENORM_FLUSH_OUTPUT        1u
#define LOONGGPU_KD_DENORM_FLUSH_SOURCE        2u
#define LOONGGPU_KD_DENORM_NO_FLUSH            3u
#define LOONGGPU_KD_ROUND_NEAREST_EVEN         0u

/* Flush denormals on input and output, round to nearest: what Vulkan's
 * DenormFlushToZero execution mode asks for, and the value a shader that
 * requests it must get. */
#define LOONGGPU_KD_FLOAT_MODE_FLUSH                                         \
   ((LOONGGPU_KD_ROUND_NEAREST_EVEN << 14) |                                 \
    (LOONGGPU_KD_ROUND_NEAREST_EVEN << 16) |                                 \
    (LOONGGPU_KD_DENORM_FLUSH_SOURCE_OUTPUT << 18) |                         \
    (LOONGGPU_KD_DENORM_FLUSH_SOURCE_OUTPUT << 20))

/* The mode a dispatch gets when its shader declares no float controls:
 * FLUSH_NONE in both denorm fields.
 *
 * FLUSH_NONE is 3 while FLUSH_SOURCE_OUTPUT is 0, so a zero field does not
 * mean "no mode".  This is a real mode value; LOONGGPU_KD_FLOAT_MODE_UNSET is
 * the separate "caller said nothing" marker. */
#define LOONGGPU_KD_FLOAT_MODE_DEFAULT                                       \
   ((LOONGGPU_KD_ROUND_NEAREST_EVEN << 14) |                                 \
    (LOONGGPU_KD_ROUND_NEAREST_EVEN << 16) |                                 \
    (LOONGGPU_KD_DENORM_NO_FLUSH << 18) |                                    \
    (LOONGGPU_KD_DENORM_NO_FLUSH << 20))

/*
 * Fixed segment selectors used by the current compatibility MCS producer
 * (loonggpu_mcs.c, command 1). The ICD supplies these constants; v2 queue
 * creation does not return LDS/scratch apertures. GFX and COMPUTE currently
 * share GPIPE, and COMPUTE_QUEUE is reserved, not advertised by the KMD.
 *
 *   LDS (group) aperture    = 0x1 << 48
 *   scratch (private) one   = 0x2 << 48
 *
 * The producer shifts the 64-bit constants by 32 to obtain command words
 * 0x00010000/0x00020000. These selectors are not client GPUVM reservations
 * and establish no lower bound for buffer addresses. The MCS builder rejects
 * a nonzero shared-memory request with a zero group selector; this is dispatch
 * validation, not a queue-creation rule.
 *
 * Native CPIPE/MQD process/queue management and its aperture query contract
 * remain UNRESOLVED for v2. Do not infer that contract from these compatibility
 * constants or the old vendor queue API, or generalize it to LG210.
 */
#define LOONGGPU_APERTURE_GRANULE_SHIFT 32u
#define LOONGGPU_LDS_APERTURE_BASE      (1ull << 48)
#define LOONGGPU_SCRATCH_APERTURE_BASE  (2ull << 48)
#define LOONGGPU_LDS_PHYSICAL_BYTES     LCO_ABI_COMPUTE_LDS_BYTES
#define LOONGGPU_LDS_APERTURE_HI                                        \
   ((uint32_t)(LOONGGPU_LDS_APERTURE_BASE >> LOONGGPU_APERTURE_GRANULE_SHIFT))
#define LOONGGPU_SCRATCH_APERTURE_HI                                    \
   ((uint32_t)(LOONGGPU_SCRATCH_APERTURE_BASE >> LOONGGPU_APERTURE_GRANULE_SHIFT))
/* The span one aperture describes, which is also the span of a 32-bit LDS
 * byte offset. */
#define LOONGGPU_LDS_APERTURE_BYTES (1ull << LOONGGPU_APERTURE_GRANULE_SHIFT)

/*
 * granulated_shm_size (rsrc0 bits 20:10) is a 128-byte granule carrying a
 * 0x3F8 bias (see shape_rsrc0() in loonggpu_mcs.c).  Eleven bits of granules
 * name at most 2047 * 128 bytes, so a larger declared window would be encoded
 * as a SMALLER one.  That silent truncation is what this bound rejects.
 */
#define LOONGGPU_LDS_MAX_GRANULES 2047u
#define LOONGGPU_LDS_GRANULE_BYTES 128u
#define LOONGGPU_LDS_MAX_REPRESENTABLE \
   (LOONGGPU_LDS_MAX_GRANULES * LOONGGPU_LDS_GRANULE_BYTES)

_Static_assert(LOONGGPU_LDS_APERTURE_HI == 0x00010000u,
               "the compatibility group selector is 0x00010000");
_Static_assert(LOONGGPU_SCRATCH_APERTURE_HI == 0x00020000u,
               "the compatibility private selector is 0x00020000");
_Static_assert(LOONGGPU_LDS_MAX_REPRESENTABLE <= LOONGGPU_LDS_APERTURE_BYTES,
               "a representable LDS window must fit inside one aperture");

/* "This caller did not specify a mode."  A bit outside the four mode fields,
 * so it can never be mistaken for a mode value (0 is a legitimate mode).  The
 * MCS builder substitutes DEFAULT for it, which keeps hand-built descriptors
 * and positionally filled ones at the default mode. */
#define LOONGGPU_KD_FLOAT_MODE_UNSET 0x80000000u

/*
 * The kernel-descriptor fields and the compiler's compute ABI have to agree,
 * and they are declared in two different modules (this file and lco_abi.h), so
 * nothing but an assertion keeps them from drifting apart.  A descriptor that
 * tells the hardware the group ids arrive somewhere other than where the
 * shader reads them faults the GPU.
 *
 * The rule is
 *   group_id_x = s[kernel_sgpr_cnt + 0]
 * so the ordinal the compiler hardcodes must equal the count this driver
 * declares in rsrc1.  The kernarg pair is separate and needs its own room.
 */
#include "lco_abi.h"
_Static_assert(LOONGGPU_KD_KERNEL_SGPR_CNT == LCO_ABI_CS_GROUP_ID_SGPR,
               "rsrc1's kernel_sgpr_cnt must be the SGPR where the compiler "
               "reads group_id_x (LCO_ABI_CS_GROUP_ID_SGPR)");
_Static_assert(LOONGGPU_KD_GROUP_SGPR_CNT == 3u,
               "three group-id SGPRs (x/y/z) are enabled by LOONGGPU_KD_FLAGS");
_Static_assert(LOONGGPU_KD_KERNEL_SGPR_CNT > LCO_ABI_CS_KERNARG_SGPR_LO + 1,
               "the kernarg pair s[6:7] must sit below the group-id window");

struct loonggpu_kd {
   /* Register counts the compiler reports for the shader. */
   uint32_t num_sgprs;
   uint32_t num_vgprs;
   /* Declared LDS bytes.  Goes to shared_segment_size (+0x1c); it does NOT
    * change the granulated word. */
   uint32_t shared_segment_size;
   /* GPU VA of the first instruction. */
   uint64_t entry;
};

/*
 * Build the 96-byte record into @out.  @out_size must be at least
 * LOONGGPU_KD_SIZE.  Returns false on a missing argument or a zero entry, so a
 * record that could dispatch nothing is caught before it reaches the GPU.
 */
bool loonggpu_kd_build(uint8_t *out, size_t out_size, const struct loonggpu_kd *kd);

/* Exposed for tests: the granulated packing at +0x30. */
uint32_t loonggpu_kd_granulated(uint32_t num_sgprs, uint32_t num_vgprs);

/* True when both counts fit the six/four-bit granule fields at +0x30.  A
 * value outside the range is rejected, not wrapped (see loonggpu_kd.c). */
bool loonggpu_kd_register_counts_valid(uint32_t num_sgprs, uint32_t num_vgprs);

#endif /* LOONGGPU_KD_H */
