/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * T29/RV-27: what each errno means.
 *
 * The table is the only place that decides, so these cases are the contract: a
 * host allocation failure is not a device-memory failure, a parked ring is not
 * something to retry, a timeout is not a lost device, and only -EAGAIN may be
 * re-issued (and it never latches the device).
 */

#include "loonggpu/vulkan/loongvk_errors.h"

#include <errno.h>
#include <stdbool.h>
#include <stdio.h>

static unsigned failures;

#define CHECK(condition, message)                                           \
   do {                                                                      \
      if (!(condition)) {                                                    \
         fprintf(stderr, "FAIL: %s\n", message);                           \
         failures++;                                                         \
      }                                                                      \
   } while (0)

unsigned loongvk_errors_tests(void);

unsigned
loongvk_errors_tests(void)
{
   failures = 0;

   CHECK(loongvk_error_result(0, LOONGVK_ERROR_SUBMISSION) == VK_SUCCESS,
         "success is success");

   /* -ENOMEM is classified by where the allocation happened. */
   CHECK(loongvk_error_result(-ENOMEM, LOONGVK_ERROR_HOST_ALLOCATION) ==
            VK_ERROR_OUT_OF_HOST_MEMORY,
         "a host allocation failure is OUT_OF_HOST_MEMORY");
   CHECK(loongvk_error_result(-ENOMEM, LOONGVK_ERROR_DEVICE_ALLOCATION) ==
            VK_ERROR_OUT_OF_DEVICE_MEMORY,
         "a device allocation failure is OUT_OF_DEVICE_MEMORY");
   CHECK(loongvk_error_result(-ENOMEM, LOONGVK_ERROR_SUBMISSION) ==
            VK_ERROR_OUT_OF_DEVICE_MEMORY,
         "a submission that ran out of memory is OUT_OF_DEVICE_MEMORY");

   /* A device that answered as parked/reset is lost, not out of memory. */
   CHECK(loongvk_error_result(-ENODEV, LOONGVK_ERROR_SUBMISSION) ==
            VK_ERROR_DEVICE_LOST,
         "-ENODEV is a lost device, not an allocation failure");
   CHECK(loongvk_error_result(-EIO, LOONGVK_ERROR_SUBMISSION) ==
            VK_ERROR_DEVICE_LOST,
         "-EIO is a lost device");
   CHECK(loongvk_error_result(-ECANCELED, LOONGVK_ERROR_SUBMISSION) ==
            VK_ERROR_DEVICE_LOST,
         "-ECANCELED is a lost device");

   /* A timeout stays a timeout in the table; the submit path escalates on its
    * own when the kernel also reports a reset, so an ordinary slow operation
    * cannot take the device down. */
   CHECK(loongvk_error_result(-ETIMEDOUT, LOONGVK_ERROR_QUERY) == VK_TIMEOUT,
         "a query timeout is VK_TIMEOUT");
   CHECK(loongvk_error_result(-ETIMEDOUT, LOONGVK_ERROR_SUBMISSION) == VK_TIMEOUT,
         "the table never turns a timeout into a lost device");

   /* Only -EAGAIN may be re-issued, and its fallback is not a loss. */
   CHECK(loongvk_error_retryable_unpublished(-EAGAIN),
         "-EAGAIN is the pre-publication answer");
   CHECK(loongvk_error_result(-EAGAIN, LOONGVK_ERROR_SUBMISSION) ==
            VK_ERROR_OUT_OF_DEVICE_MEMORY,
         "a refused submission reports OUT_OF_DEVICE_MEMORY, the only retry-shaped "
         "result vkQueueSubmit has");
   CHECK(loongvk_error_result(-EAGAIN, LOONGVK_ERROR_SUBMISSION) !=
            VK_ERROR_DEVICE_LOST,
         "a refused submission must not latch the device lost");
   CHECK(!loongvk_error_retryable_unpublished(-ETIMEDOUT),
         "a timeout may have been accepted and must not be re-issued");
   CHECK(!loongvk_error_retryable_unpublished(-EIO),
         "a device error must not be re-issued");
   CHECK(!loongvk_error_retryable_unpublished(0),
         "success is not a retry");

   /* Unsupported versus invalid input. */
   CHECK(loongvk_error_result(-EINVAL, LOONGVK_ERROR_UNSUPPORTED) ==
            VK_ERROR_FEATURE_NOT_PRESENT,
         "an unsupported operation that was never advertised reports "
         "FEATURE_NOT_PRESENT");
   CHECK(loongvk_error_result(-EINVAL, LOONGVK_ERROR_SUBMISSION) ==
            VK_ERROR_UNKNOWN,
         "the same errno on an advertised operation is a driver bug, not a "
         "capability answer");
   CHECK(loongvk_error_result(-ENOTSUP, LOONGVK_ERROR_UNSUPPORTED) ==
            VK_ERROR_FEATURE_NOT_PRESENT,
         "-ENOTSUP is a capability answer");
   CHECK(loongvk_error_result(-9999, LOONGVK_ERROR_SUBMISSION) == VK_ERROR_UNKNOWN,
         "an unknown errno is not disguised as an allocation failure");

   if (failures)
      fprintf(stderr, "loongvk error table: %u failure(s)\n", failures);
   return failures;
}
