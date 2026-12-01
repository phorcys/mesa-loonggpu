/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* A failed flush or copy-back must be visible.
 *
 * The two rules this file pins are the ones Gallium's void signatures hide:
 * an earlier submission's fence is never handed out as proof that this work was
 * submitted, and the first failure a void entry point hit is remembered so the
 * next flush reports it instead of returning stale success.
 */

#include "loong_context.h"
#include "loong_context_error.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition, message)                                           \
   do {                                                                      \
      if (!(condition)) {                                                    \
         fprintf(stderr, "FAIL: %s\n", message);                           \
         failures++;                                                         \
      }                                                                      \
   } while (0)

unsigned loong_flush_status_tests(void);

unsigned
loong_flush_status_tests(void)
{
   unsigned failures = 0;
   static struct loong_context ctx;

   /* A healthy context reports nothing. */
   memset(&ctx, 0, sizeof(ctx));
   CHECK(loong_context_error(&ctx) == 0, "a fresh context has no latched error");
   CHECK(!loong_context_failed(&ctx), "a fresh context is not failed");

   /* The flush decision: only a failed submission with pending work refuses a
    * fence, and pending work that was submitted does hand one out. */
   CHECK(loong_flush_decide(true, true) == LOONG_FLUSH_OK,
         "a successful submission hands out its fence");
   CHECK(loong_flush_decide(false, true) == LOONG_FLUSH_FAILED,
         "a failed submission refuses the fence");
   CHECK(loong_flush_decide(true, false) == LOONG_FLUSH_NOTHING,
         "nothing pending means the last fence is still the whole truth");
   CHECK(loong_flush_decide(false, false) == LOONG_FLUSH_NOTHING,
         "a failure with nothing pending is not a submission failure");

   /* The latch keeps the first error: the later ones are usually its
    * consequences, and the client needs the one that explains the state. */
   loong_context_latch_error(&ctx, -EIO, "flush: batch submission");
   CHECK(loong_context_error(&ctx) == -EIO, "the first failure is latched");
   CHECK(loong_context_failed(&ctx), "a latched failure marks the context failed");
   loong_context_latch_error(&ctx, -ENOMEM, "transfer unmap: tile write-back");
   CHECK(loong_context_error(&ctx) == -EIO,
         "a later failure does not overwrite the first one");

   /* Zero is not a failure and must not latch. */
   memset(&ctx, 0, sizeof(ctx));
   loong_context_latch_error(&ctx, 0, "nothing");
   CHECK(loong_context_error(&ctx) == 0, "a zero error is not a failure");

   /* A null context is tolerated: the entry points that can see one are the
    * teardown paths. */
   CHECK(loong_context_error(NULL) == 0, "a null context has no error");
   CHECK(!loong_context_failed(NULL), "a null context is not failed");
   loong_context_latch_error(NULL, -EIO, "teardown");

   return failures;
}
