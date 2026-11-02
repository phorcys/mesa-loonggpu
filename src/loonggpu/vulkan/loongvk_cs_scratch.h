/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONGVK_CS_SCRATCH_H
#define LOONGVK_CS_SCRATCH_H

#include <stdbool.h>
#include <stdint.h>

#define LOONGVK_CS_SCRATCH_SIZE_ALIGNMENT 65536u

/* Size the per-invocation scratch segment for a dispatch.
 *
 * \p base_group is the vkCmdDispatchBase offset.  The shader's scratch index
 * is derived from gl_WorkGroupID, and the selector adds the dispatch base to
 * the hardware id, so the last invocation of a base>0 dispatch lives at
 * (base + count - 1) in each dimension.  Allocating only group_count * local
 * invocations would leave the tail of every base>0 dispatch outside the
 * segment.  The extent product is an upper bound on the shader's linear index,
 * so it is safe for every dimension combination. */
static inline bool
loongvk_cs_scratch_size(uint32_t bytes_per_invocation,
                        const uint32_t base_group[3],
                        const uint32_t group_count[3],
                        const uint32_t local_size[3], uint64_t *size_out)
{
   if (!size_out)
      return false;
   *size_out = 0;

   if (!bytes_per_invocation)
      return true;
   if (!group_count || !local_size)
      return false;

   for (unsigned i = 0; i < 3; ++i) {
      if (!local_size[i])
         return false;
   }
   for (unsigned i = 0; i < 3; ++i) {
      if (!group_count[i])
         return true;
   }

   uint64_t invocations = 1;
   for (unsigned i = 0; i < 3; ++i) {
      uint64_t extent = group_count[i];
      if (base_group &&
          __builtin_add_overflow((uint64_t)base_group[i],
                                 (uint64_t)group_count[i], &extent))
         return false;
      uint64_t product;
      if (__builtin_mul_overflow(invocations, extent, &product) ||
          __builtin_mul_overflow(product, (uint64_t)local_size[i], &product))
         return false;
      invocations = product;
   }

   uint64_t raw_size;
   uint64_t aligned_size;
   if (__builtin_mul_overflow(invocations, (uint64_t)bytes_per_invocation,
                              &raw_size) ||
       __builtin_add_overflow(raw_size,
                              (uint64_t)LOONGVK_CS_SCRATCH_SIZE_ALIGNMENT - 1,
                              &aligned_size))
      return false;

   aligned_size &= ~((uint64_t)LOONGVK_CS_SCRATCH_SIZE_ALIGNMENT - 1);
   if (aligned_size > UINT32_MAX)
      return false;

   *size_out = aligned_size;
   return true;
}

#endif /* LOONGVK_CS_SCRATCH_H */
