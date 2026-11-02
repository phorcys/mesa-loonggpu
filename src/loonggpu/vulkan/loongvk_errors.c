/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * The errno table and the one place a device is latched lost.
 */

#include "loonggpu/vulkan/loongvk_errors.h"
#include "loonggpu/vulkan/loongvk_private.h"

#include <errno.h>
#include <string.h>

VkResult
loongvk_error_result(int ret, enum loongvk_error_class kind)
{
   switch (ret) {
   case 0:
      return VK_SUCCESS;

   case -ENOMEM:
      /* Where the allocation happened decides which budget ran out. */
      return kind == LOONGVK_ERROR_HOST_ALLOCATION ? VK_ERROR_OUT_OF_HOST_MEMORY
                                                   : VK_ERROR_OUT_OF_DEVICE_MEMORY;

   case -ENODEV:
   case -EIO:
   case -ECANCELED:
      /* Parked ring, failed command, reset context: retrying cannot help. */
      return VK_ERROR_DEVICE_LOST;

   case -ETIMEDOUT:
      /* A timeout says something about this operation, not about the device.
       * The submit path escalates on its own when the kernel also reports a
       * reset; keeping the two apart is what stops one slow draw from taking
       * the device down. */
      return VK_TIMEOUT;

   case -EAGAIN:
      /* Not published.  A caller that cannot retry has no better answer than
       * OUT_OF_DEVICE_MEMORY, and this must not latch the device lost. */
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   case -EINVAL:
      return kind == LOONGVK_ERROR_UNSUPPORTED ? VK_ERROR_FEATURE_NOT_PRESENT
                                              : VK_ERROR_UNKNOWN;

   case -ENOTSUP:
#ifdef EOPNOTSUPP
#if EOPNOTSUPP != ENOTSUP
   case -EOPNOTSUPP:
#endif
#endif
      return VK_ERROR_FEATURE_NOT_PRESENT;

   default:
      /* Unknown errno: name it in the message the caller prints, and do not
       * pretend it was an allocation failure. */
      return VK_ERROR_UNKNOWN;
   }
}

bool
loongvk_error_retryable_unpublished(int ret)
{
   return ret == -EAGAIN;
}

VkResult
loongvk_device_lost(struct loongvk_device *device, int ret, const char *what)
{
   /* The mirror exists so the hot paths can test a bool; the authority is the
    * runtime's state, set through the thread-safe interface, so a wait that has
    * not been told about the loss yet still finds it. */
   device->lost = true;

   if (ret)
      return vk_device_set_lost(&device->vk, "%s: %s", what, strerror(-ret));
   return vk_device_set_lost(&device->vk, "%s", what);
}
