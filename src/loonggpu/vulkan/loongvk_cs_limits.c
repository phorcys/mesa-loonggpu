/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loongvk_cs_limits.h"

bool
loongvk_compute_launch_valid(const uint32_t local_size[3],
                             uint32_t shared_size)
{
   if (!local_size || !local_size[0] || !local_size[1] || !local_size[2])
      return false;

   const uint32_t max_invocations = loongvk_max_compute_workgroup_invocations();
   if (local_size[0] > max_invocations ||
       local_size[1] > max_invocations ||
       local_size[2] > LOONGVK_MAX_COMPUTE_WORKGROUP_Z)
      return false;

   /* The product is what the hardware launch fields actually bound; compare
    * it in 64 bits so a malicious three-dimensional size cannot wrap. */
   const uint64_t invocations = (uint64_t)local_size[0] * local_size[1] *
                                local_size[2];
   if (invocations > max_invocations)
      return false;

   return shared_size <= LOONGVK_MAX_COMPUTE_SHARED_MEMORY;
}
