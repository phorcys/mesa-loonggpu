/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loonggpu_cs_limits.h"

bool
loonggpu_compute_launch_valid(const uint32_t local_size[3],
                             uint32_t shared_size, uint32_t max_invocations)
{
   if (!local_size || !local_size[0] || !local_size[1] || !local_size[2])
      return false;

   if (local_size[0] > max_invocations ||
       local_size[1] > max_invocations ||
       local_size[2] > LOONGGPU_MAX_COMPUTE_WORKGROUP_Z)
      return false;

   /* CPIPE admission bounds the product of the three dimensions. */
   const uint64_t invocations = (uint64_t)local_size[0] * local_size[1] *
                                local_size[2];
   if (invocations > max_invocations)
      return false;

   return shared_size <= LOONGGPU_MAX_COMPUTE_SHARED_MEMORY;
}
