/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loongvk_cs_order.h"

#include <errno.h>

/* Bounded so a pathological dispatch cannot turn the wait into an unbounded
 * scan; the callers pass at most LOONGVK_MAX_DESCRIPTOR_SETS * descriptors. */
#define LOONGVK_CS_ORDER_MAX_BOS 256u

VkResult
loongvk_cs_wait_producers(struct loong_bo *const *bos, unsigned count,
                          loongvk_cs_wait_fn wait, void *ctx)
{
   struct loong_bo *seen[LOONGVK_CS_ORDER_MAX_BOS];
   unsigned seen_count = 0;

   if (!count)
      return VK_SUCCESS;

   if (!bos || !wait)
      return VK_ERROR_INITIALIZATION_FAILED;

   for (unsigned i = 0; i < count; ++i) {
      struct loong_bo *bo = bos[i];
      bool duplicate = false;
      int ret;

      if (!bo)
         continue;

      for (unsigned j = 0; j < seen_count; ++j) {
         if (seen[j] == bo) {
            duplicate = true;
            break;
         }
      }
      if (duplicate)
         continue;

      if (seen_count == LOONGVK_CS_ORDER_MAX_BOS)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      seen[seen_count++] = bo;

      ret = wait(ctx, bo);
      if (ret)
         return ret == -ETIMEDOUT ? VK_TIMEOUT : VK_ERROR_DEVICE_LOST;
   }

   return VK_SUCCESS;
}
