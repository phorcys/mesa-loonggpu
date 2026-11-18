/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * LG200 compute implicit-argument block: the HSA-style dispatch geometry that
 * rides in the kernarg segment after the kernel's user arguments.
 *
 * A compute shader that reads get_num_groups() or get_local_size() does not get
 * those from a register: they are scalar flat loads from the KERNARG POINTER
 * (s[6:7]) plus a fixed offset.  The driver must therefore write this block
 * into the same buffer the AQL packet's kernarg_address points at, at
 * `kernarg_base + user_argument_size`.
 *
 * For a Vulkan compute shader there are no HSA user arguments - application
 * data arrives through descriptors and push constants.  The block therefore
 * follows the descriptor set-pointer table inside the same buffer (see below),
 * and the driver passes cs_implicit_arg_offset =
 * LOONGGPU_CS_IMPLICIT_ARG_OFFSET with cs_implicit_arg_staged = true.
 *
 * Layout (byte offsets relative to the block):
 *
 *    +0   u32  block_count_x      grid size in workgroups
 *    +4   u32  block_count_y
 *    +8   u32  block_count_z
 *   +12   u16  group_size_x       local size
 *   +14   u16  group_size_y
 *   +16   u16  group_size_z
 *   +18   u16  remainder_x        (see the note below)
 *   +20   u16  remainder_y
 *   +22   u16  remainder_z
 *   +24   u16  grid_dims          (see the note below)
 *   +26   2 bytes padding
 *   +32   i64  global_offset_x    base group / global offset
 *   +40   i64  global_offset_y
 *   +48   i64  global_offset_z
 *
 * Every u16 lies wholly inside one 4-byte word, which is why LCO can read the
 * block with the only scalar flat load it has (load_s_flat_w4) and extract the
 * halves with s_bfe_u32 (see lco_select_nir_compute.c).
 *
 * Which fields this driver writes:  LCO's compute selectors read only
 * block_count (for num_workgroups) and group_size (for workgroup_size).
 * global_invocation_id is derived by NIR from workgroup_id * workgroup_size +
 * local_invocation_id, and workgroup_id / local_invocation_id come from
 * hardware registers, and workgroup_id can include the staged global_offset for dispatch-base.
 *
 * remainder_* and grid_dims are therefore written as zero.  Their meaning
 * follows the HSA convention and the field names; nothing in this driver reads
 * them, so they stay zero rather than carrying a guess.
 */

#ifndef LOONGGPU_CS_KERNARG_H
#define LOONGGPU_CS_KERNARG_H

#include "loonggpu/compiler/lco_abi.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* The fields above span +0 .. +56.  64 bytes is the size the compiler's guards
 * and the staging buffer both assume. */
#define LOONGGPU_CS_KERNARG_SIZE LCO_ABI_CS_IMPLICIT_ARG_SIZE

/*
 * The compute kernarg base is ALSO the descriptor resource root.
 *
 * That is not a choice: the compiler reads both out of the same SGPR pair. The
 * indirect-descriptor resolver takes the set pointer from
 * `load_s_flat_w4(s[6:7] + set * LCO_ABI_VK_DESCRIPTOR_POINTER_STRIDE)`, and
 * the implicit-argument selectors take the geometry block from
 * `load_s_flat_w4(s[6:7] + cs_implicit_arg_offset)`.  For compute `s[6:7]` is
 * the kernarg pointer (there is no constant-root register), so a driver that
 * puts the block at offset 0 hands the shader `{block_count_x, block_count_y}`
 * to dereference as a 64-bit address, i.e. a GPU fault.
 *
 * So the buffer is laid out with the resource-root pointer table first and the
 * implicit block after it, and the block's distance from the base is published
 * to the compiler as `lco_compile_options::cs_implicit_arg_offset`.
 *
 *   +0x00  set pointer table   (LOONGGPU_CS_ROOT_POINTER_SIZE bytes)
 *   +0x50  implicit block      (LOONGGPU_CS_KERNARG_SIZE bytes)
 *
 * The table is (sets + 1) 16-byte pointer records, matching the graphics root
 * layout in loonggpu_private.h; the extra record is the driver-private
 * (advanced-blend) slot the resolver also understands.
 */
#define LOONGGPU_CS_ROOT_POINTER_STRIDE LCO_ABI_VK_DESCRIPTOR_POINTER_STRIDE
#define LOONGGPU_CS_ROOT_POINTER_SIZE LCO_ABI_VK_CS_IMPLICIT_ARG_OFFSET
#define LOONGGPU_CS_ROOT_POINTER_COUNT \
   (LOONGGPU_CS_ROOT_POINTER_SIZE / LOONGGPU_CS_ROOT_POINTER_STRIDE)
/* 16-byte aligned: the block loads are 16-byte-wide and the compiler checks
 * the alignment.  The table is 0x50, which is already a multiple of 16. */
#define LOONGGPU_CS_IMPLICIT_ARG_OFFSET LOONGGPU_CS_ROOT_POINTER_SIZE
_Static_assert(LOONGGPU_CS_IMPLICIT_ARG_OFFSET % 16u == 0u,
               "the implicit-argument block must be 16-byte aligned");
/*
 * Push constants follow the implicit-argument block in the same buffer.
 *
 * Compute has no constant-root register, so the application push-constant
 * window cannot ride the graphics path (LCO_ABI_PUSH_CONSTANT_OFFSET in the
 * hydrated constant root).  The kernarg pointer in s[6:7] is the only base this
 * stage has, so the window is staged here and the compiler reads it as
 * s[6:7] + LOONGGPU_CS_PUSH_CONSTANT_OFFSET.  The block above ends at 0x90,
 * which is already 16-byte aligned, and the scalar flat load requires the same
 * alignment, so this is a compile-time constant rather than a runtime check.
 */
#define LOONGGPU_CS_PUSH_CONSTANT_OFFSET                                  \
   (LOONGGPU_CS_IMPLICIT_ARG_OFFSET + LOONGGPU_CS_KERNARG_SIZE)
_Static_assert(LOONGGPU_CS_PUSH_CONSTANT_OFFSET % 16u == 0u,
               "the staged push-constant window must be 16-byte aligned");

/* Byte offsets within the block. */
#define LOONGGPU_CS_KERNARG_OFF_BLOCK_COUNT LCO_ABI_CS_BLOCK_COUNT_OFFSET
#define LOONGGPU_CS_KERNARG_OFF_GROUP_SIZE LCO_ABI_CS_GROUP_SIZE_OFFSET
#define LOONGGPU_CS_KERNARG_OFF_REMAINDER LCO_ABI_CS_REMAINDER_OFFSET
#define LOONGGPU_CS_KERNARG_OFF_GRID_DIMS LCO_ABI_CS_GRID_DIMS_OFFSET
#define LOONGGPU_CS_KERNARG_OFF_GLOBAL_OFFSET LCO_ABI_CS_GLOBAL_OFFSET_OFFSET

struct loonggpu_cs_kernarg {
   /* Workgroup counts (the grid size).  These are the values get_num_groups()
    * returns, i.e. ceil(global_size / group_size) per dimension. */
   uint32_t block_count[3];
   /* Local size.  The field is u16, so the builder rejects anything larger
    * rather than truncating: a truncated local size launches the wrong
    * shape. */
   uint32_t group_size[3];
   /* Base group for vkCmdDispatchBase; zero for an ordinary dispatch.  The
    * hardware field is a 64-bit signed GPU offset.  It is written because
    * vkCmdDispatchBase is a Vulkan requirement. */
   int64_t global_offset[3];
};

/*
 * Write the block into @out (@out_size >= LOONGGPU_CS_KERNARG_SIZE).
 *
 * Returns false for a missing argument, a short buffer, or a group size that
 * does not fit the u16 field.  A zero block_count is legal (a dispatch with no
 * workgroups is a Vulkan no-op); a zero group_size is not representable and is
 * refused.
 */
bool loonggpu_cs_kernarg_build(uint8_t *out, size_t out_size,
                              const struct loonggpu_cs_kernarg *args);

#endif /* LOONGGPU_CS_KERNARG_H */