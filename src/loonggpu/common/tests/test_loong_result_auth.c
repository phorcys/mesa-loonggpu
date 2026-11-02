/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * One authorisation rule for "may this memory be handed to someone else".
 *
 * The truth table is small and every arm of it rejects a wrong answer: a
 * signalled fence taken as authorisation (an imported syncobj says a point in
 * another timeline was reached, not that this driver's DMA is done), a failed
 * query taken as safe (no information is not permission), and a terminal
 * failure treated as reusable because the storage is "free" - it is free of
 * the submission, not of the GPU.
 *
 * The decisive case is result SUCCESS with reclaim_safe false and a successful
 * wait behind it.  The wait answers "did it end"; it does not answer "may the
 * bytes be rewritten", and no release path may let the first answer stand in
 * for the second.
 */
#include <assert.h>
#include <stdbool.h>
#include <stdio.h>

#include "loong_winsys.h"

static void
check(bool ok, const char *name)
{
   printf("{\"case\":\"%s\",\"result\":\"%s\"}\n", name, ok ? "pass" : "fail");
   assert(ok);
}

int
main(void)
{
   struct loong_result r;

   /* Pending is neither terminal nor authorised. */
   r = (struct loong_result){LOONG_RESULT_PENDING, 0, false};
   check(!loong_result_may_reclaim(&r), "pending-is-not-authorised");
   check(!loong_result_terminal_unsafe(&r), "pending-is-not-terminal");

   /* Pending with a stale reclaim_safe bit is still not authorised: the flag
    * alone never authorises. */
   r = (struct loong_result){LOONG_RESULT_PENDING, 0, true};
   check(!loong_result_may_reclaim(&r), "pending-with-a-stale-bit");

   /* The only arm that authorises. */
   r = (struct loong_result){LOONG_RESULT_SUCCESS, 0, true};
   check(loong_result_may_reclaim(&r), "success-and-safe-authorises");
   check(!loong_result_terminal_unsafe(&r), "authorised-is-not-unsafe");

   /* The submission ended successfully and the retirement was not proven.  A
    * successful wait does not change this answer. */
   r = (struct loong_result){LOONG_RESULT_SUCCESS, 0, false};
   check(!loong_result_may_reclaim(&r), "success-without-retirement");
   check(loong_result_terminal_unsafe(&r), "success-without-retirement-is-unsafe");

   /* A failed submission is terminal and never authorises, however the storage
    * is about to be freed. */
   r = (struct loong_result){LOONG_RESULT_FAILED, -ECANCELED, false};
   check(!loong_result_may_reclaim(&r), "failed-is-not-authorised");
   check(loong_result_terminal_unsafe(&r), "failed-is-terminal-unsafe");

   /* A failed result that somehow carries the safe bit still does not
    * authorise: success is part of the rule. */
   r = (struct loong_result){LOONG_RESULT_FAILED, -EIO, true};
   check(!loong_result_may_reclaim(&r), "failed-with-the-safe-bit");

   /* An externally completed submission (an imported syncobj) is terminal but
    * says nothing about this driver's access. */
   r = (struct loong_result){LOONG_RESULT_EXTERNAL_DONE, 0, false};
   check(!loong_result_may_reclaim(&r), "external-done-is-not-authorised");
   check(loong_result_terminal_unsafe(&r), "external-done-is-terminal-unsafe");

   /* The field form must agree with the struct form - that is the whole point
    * of having one rule in one place. */
   for (int state = LOONG_RESULT_PENDING; state <= LOONG_RESULT_EXTERNAL_DONE;
        ++state) {
      for (int safe = 0; safe < 2; ++safe) {
         r = (struct loong_result){(enum loong_result_state)state, 0, safe != 0};
         assert(loong_result_may_reclaim(&r) ==
                loong_result_fields_may_reclaim(r.state, r.reclaim_safe));
      }
   }

   /* A null result is not an authorisation. */
   check(!loong_result_may_reclaim(NULL), "null-is-not-authorised");
   check(!loong_result_terminal_unsafe(NULL), "null-is-not-terminal");

   puts("{\"case\":\"T24-result-auth\",\"result\":\"pass\"}");
   return 0;
}
