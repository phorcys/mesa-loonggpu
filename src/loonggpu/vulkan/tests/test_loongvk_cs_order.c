/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Producer ordering for a compute dispatch (T28/RV-26).
 *
 * The dispatch publishes its stream and rings the doorbell; from then on the
 * device may fetch.  A submission returning VK_SUCCESS does not mean the work
 * that wrote the dispatch's inputs has finished, so the publish step has to wait
 * for those producers itself.  These cases pin the decision without a device:
 * what gets waited for, that a duplicate binding waits once, and that an
 * unprovable producer stops the publish instead of being published over.
 */

#include "loonggpu/vulkan/loongvk_cs_order.h"

#include <errno.h>
#include <stdio.h>

static unsigned failures;

static void
check(bool ok, const char *name, const char *detail)
{
   printf("{\"case\":\"%s\",\"result\":\"%s\"}\n", name, ok ? "pass" : "fail");
   if (!ok) {
      printf("  %s\n", detail ? detail : "");
      failures++;
   }
}

struct recorder {
   struct loong_bo *called[8];
   unsigned calls;
   int result;
};

static int
record_wait(void *ctx, struct loong_bo *bo)
{
   struct recorder *r = ctx;

   if (r->calls < 8)
      r->called[r->calls] = bo;
   r->calls++;
   return r->result;
}

unsigned loongvk_cs_order_tests(void);

unsigned
loongvk_cs_order_tests(void)
{
   /* Distinct fake BOs.  Their addresses are only identities here. */
   static int storage[4];
   struct loong_bo *a = (struct loong_bo *)&storage[0];
   struct loong_bo *b = (struct loong_bo *)&storage[1];
   struct loong_bo *bos[4];

   {
      struct recorder r = {0};
      bos[0] = a; bos[1] = b;
      check(loongvk_cs_wait_producers(bos, 2, record_wait, &r) == VK_SUCCESS &&
            r.calls == 2,
            "T28-M1-unwaited-producers",
            "two distinct producers are both waited for");
   }

   {
      struct recorder r = {0};
      bos[0] = a; bos[1] = a; bos[2] = b;
      check(loongvk_cs_wait_producers(bos, 3, record_wait, &r) == VK_SUCCESS &&
            r.calls == 2,
            "T28-M2-deduplicated",
            "a BO bound twice is waited for once");
   }

   {
      struct recorder r = {.result = -EIO};
      bos[0] = a; bos[1] = b;
      VkResult res = loongvk_cs_wait_producers(bos, 2, record_wait, &r);
      check(res == VK_ERROR_DEVICE_LOST && r.calls == 1,
            "T28-M3-failed-producer-stops",
            "a producer that cannot be proven finished stops the walk and fails");
   }

   {
      struct recorder r = {.result = -ETIMEDOUT};
      bos[0] = a;
      check(loongvk_cs_wait_producers(bos, 1, record_wait, &r) == VK_TIMEOUT,
            "T28-M4-timeout-is-not-success",
            "a wait that timed out is reported as such, never as a publishable state");
   }

   {
      struct recorder r = {0};
      check(loongvk_cs_wait_producers(NULL, 0, record_wait, &r) == VK_SUCCESS &&
            r.calls == 0,
            "T28-M5-no-producers",
            "a dispatch with no bound producers waits for nothing");
   }

   {
      struct recorder r = {0};
      bos[0] = NULL; bos[1] = a;
      check(loongvk_cs_wait_producers(bos, 2, record_wait, &r) == VK_SUCCESS &&
            r.calls == 1,
            "T28-M6-null-entry-skipped",
            "an unbound slot is skipped instead of counted as a producer");
   }

   {
      struct recorder r = {0};
      bos[0] = a;
      check(loongvk_cs_wait_producers(bos, 1, NULL, &r) == VK_ERROR_INITIALIZATION_FAILED,
            "T28-M7-missing-wait-fn",
            "without a wait function nothing can be proven, so nothing is published");
   }

   printf("{\"case\":\"T28\",\"result\":\"%s\",\"failures\":%u}\n",
          failures ? "fail" : "pass", failures);
   return failures;
}
