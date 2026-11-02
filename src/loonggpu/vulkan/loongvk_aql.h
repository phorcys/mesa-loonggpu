/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * LG200 CPIPE compute: the HSA AQL kernel-dispatch packet.
 *
 * On LG200 compute is a user-queue engine: there is no dispatch command on the
 * graphics ring.  Userspace writes a 64-byte AQL kernel-dispatch record into a
 * ring it owns and then rings the doorbell; the kernel maps the MQD and
 * forwards the doorbell.
 *
 * The header and setup words are properties of the packet, not values derived
 * from the dispatch.  This header defines the record and its byte layout only;
 * ring placement, the kernarg staging buffer and the doorbell belong to the
 * submit path.
 */

#ifndef LOONGVK_AQL_H
#define LOONGVK_AQL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* The record is exactly one HSA AQL kernel-dispatch packet. */
#define LOONGVK_AQL_PACKET_SIZE 64u

/*
 * Fixed header dwords for a kernel dispatch.  The header is a 16-bit value and
 * the setup dword's low 16 bits follow it; both are constants.
 */
#define LOONGVK_AQL_HEADER 0x0b02u
#define LOONGVK_AQL_SETUP  0x0001u

/* Field byte offsets inside the 64-byte record. */
#define LOONGVK_AQL_OFF_HEADER        0u
#define LOONGVK_AQL_OFF_SETUP         2u
#define LOONGVK_AQL_OFF_WORKGROUP_X   4u
#define LOONGVK_AQL_OFF_WORKGROUP_Y   6u
#define LOONGVK_AQL_OFF_WORKGROUP_Z   8u
#define LOONGVK_AQL_OFF_RESERVED0    10u
#define LOONGVK_AQL_OFF_GRID_X       12u
#define LOONGVK_AQL_OFF_GRID_Y       16u
#define LOONGVK_AQL_OFF_GRID_Z       20u
#define LOONGVK_AQL_OFF_PRIVATE_SEG  24u
#define LOONGVK_AQL_OFF_GROUP_SEG    28u
#define LOONGVK_AQL_OFF_KERNEL_OBJECT 32u
#define LOONGVK_AQL_OFF_KERNARG      40u
#define LOONGVK_AQL_OFF_RESERVED2    48u
#define LOONGVK_AQL_OFF_COMPLETION   56u

/*
 * Everything the packet needs beyond the fixed constants.
 *
 * The caller supplies GPU virtual addresses; this builder does not allocate or
 * map anything, so it stays a pure function.
 */
struct loongvk_aql_dispatch {
   uint16_t workgroup_size[3];
   uint32_t grid_size[3];
   uint32_t private_segment_size;
   /* Non-zero only when the shader declares shared memory.  This is the byte
    * size the hardware expects, not the LDS size the compiler reports in its
    * descriptor. */
   uint32_t group_segment_size;
   uint64_t kernel_object;
   uint64_t kernarg_address;
   /* Low 64 bits of the HSA completion signal.  Zero is a valid choice when
    * completion is tracked through the CPIPE interrupt instead. */
   uint64_t completion_signal;
};

/*
 * Build the 64-byte packet into @out.  @out must be at least
 * LOONGVK_AQL_PACKET_SIZE bytes.  Returns false on a missing argument or a
 * zero workgroup dimension, so a malformed dispatch cannot become a silent
 * no-op on the GPU.
 */
bool loongvk_aql_build_dispatch(uint8_t *out, size_t out_size,
                                const struct loongvk_aql_dispatch *d);

#endif /* LOONGVK_AQL_H */