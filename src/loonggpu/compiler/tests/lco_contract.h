/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_CONTRACT_H
#define LCO_CONTRACT_H

/* Contract assertions for the pass-level and numerical regressions.
 *
 * A contract case states what the compiler must preserve (a value, a
 * semantic, a wait ordering); it must not encode how the pass happens to
 * implement it.  Two rules:
 *
 *   1. an assertion says "the result equals the reference interpretation" or
 *      "this class of transformation must not happen", never "the pass emits
 *      exactly these instructions" and never a number copied from one run;
 *   2. a case that is known-broken lives in LCO_KNOWN_BUG (comma separated
 *      case names) instead of being weakened.  The list only shrinks: when a
 *      listed case starts passing the run reports XPASS and fails, so removing
 *      the entry is the only way to go green.
 *
 * Every case is reported with its own line ("PASS name", "XFAIL name",
 * "FAIL name: message", "XPASS name"), so the pass/fail distribution is
 * visible in a meson log. */

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lco_contract_run {
   const char *target;
   const char *known_bugs;
   unsigned passed;
   unsigned failed;
   unsigned xfailed;
   unsigned xpassed;
};

static inline bool
lco_contract_case_is_known_bug(const struct lco_contract_run *run,
                               const char *case_name)
{
   const char *list = run->known_bugs;
   if (!list || !*list)
      return false;
   const size_t length = strlen(case_name);
   for (const char *at = list; *at;) {
      const char *comma = strchr(at, ',');
      const size_t piece = comma ? (size_t)(comma - at) : strlen(at);
      if (piece == length && strncmp(at, case_name, length) == 0)
         return true;
      if (!comma)
         break;
      at = comma + 1;
   }
   return false;
}

static inline void
lco_contract_init(struct lco_contract_run *run, const char *target)
{
   memset(run, 0, sizeof(*run));
   run->target = target;
   run->known_bugs = getenv("LCO_KNOWN_BUG");
}

/* Record one contract case.  A known-bug case must fail: passing it means the
 * entry is stale, which is a failure of its own (the list is only allowed to
 * shrink). */
static inline void
lco_contract_check(struct lco_contract_run *run, const char *case_name,
                   bool ok, const char *message)
{
   const bool known = lco_contract_case_is_known_bug(run, case_name);
   if (ok && known) {
      fprintf(stderr, "XPASS %s: %s\n", case_name, message);
      ++run->xpassed;
   } else if (ok) {
      ++run->passed;
   } else if (known) {
      printf("XFAIL %s: %s\n", case_name, message);
      ++run->xfailed;
   } else {
      fprintf(stderr, "FAIL %s: %s\n", case_name, message);
      ++run->failed;
   }
}

static inline int
lco_contract_finish(const struct lco_contract_run *run)
{
   printf("%s: %u passed, %u failed, %u expected-failure, %u unexpected-pass\n",
          run->target, run->passed, run->failed, run->xfailed, run->xpassed);
   return (run->failed || run->xpassed) ? 1 : 0;
}

#endif /* LCO_CONTRACT_H */
