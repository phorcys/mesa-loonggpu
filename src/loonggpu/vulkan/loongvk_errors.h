/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * One place that decides what an errno from the kernel means.
 *
 * The winsys reports failures as -errno.  Classifying them at each call site
 * folds "this device is gone" (a parked ring, a reset context) and "nothing was
 * published, you may retry" into VK_ERROR_OUT_OF_DEVICE_MEMORY, which a client
 * reads as "try again with less memory" - and retries a submission the device
 * can never complete.
 */

#ifndef LOONGVK_ERRORS_H
#define LOONGVK_ERRORS_H

#include <stdbool.h>

#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

struct loongvk_device;

/* What the failing operation was allocating or doing.  The same errno does not
 * mean the same thing in every class: -ENOMEM from a malloc is a host problem,
 * -ENOMEM from a BO allocation is a device-memory problem. */
enum loongvk_error_class {
   LOONGVK_ERROR_HOST_ALLOCATION,
   LOONGVK_ERROR_DEVICE_ALLOCATION,
   LOONGVK_ERROR_SUBMISSION,
   LOONGVK_ERROR_QUERY,
   LOONGVK_ERROR_UNSUPPORTED,
};

/* The errno -> VkResult table.  Load-bearing rules:
 *
 *  - -ENODEV/-EIO/-ECANCELED mean the ring was parked or the context reset; no
 *    retry can succeed, so they are VK_ERROR_DEVICE_LOST (and the caller latches
 *    the device through loongvk_device_lost()).
 *  - -ETIMEDOUT is a fact about this operation: VK_TIMEOUT, never a lost device.
 *    The submit path escalates deliberately when the kernel also reports a reset;
 *    an ordinary slow draw must not take the device down.
 *  - -EAGAIN means the kernel refused the submission *before* it was published.
 *    loongvk_error_retryable_unpublished() is the only thing that may act on it;
 *    when the retries are exhausted the answer is OUT_OF_DEVICE_MEMORY (the only
 *    legal retry-shaped result vkQueueSubmit has), and it must not latch lost.
 *  - -EINVAL and the "not supported" errnos are classified by @class: an
 *    unsupported operation that was never advertised reports
 *    VK_ERROR_FEATURE_NOT_PRESENT, while the same errno on an advertised
 *    operation is a driver bug and reports VK_ERROR_UNKNOWN.
 */
VkResult loongvk_error_result(int ret, enum loongvk_error_class kind);

/* True only for "refused before publication": the one errno a submit may
 * re-issue. */
bool loongvk_error_retryable_unpublished(int ret);

/* Latch the device lost through the runtime's thread-safe interface and answer
 * VK_ERROR_DEVICE_LOST.  Every lost transition goes through here: the driver's
 * own flag is a mirror, and later waits and submits read the runtime's state. */
VkResult loongvk_device_lost(struct loongvk_device *device, int ret,
                             const char *what);

#ifdef __cplusplus
}
#endif

#endif /* LOONGVK_ERRORS_H */
