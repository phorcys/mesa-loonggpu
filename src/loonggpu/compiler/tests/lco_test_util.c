/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_test_util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *lco_test_current_name = "<startup>";

void
lco_test_expect(bool condition, const char *message)
{
   if (!condition) {
      fprintf(stderr, "FAIL: %s [%s]\n", message, lco_test_current_name);
      if (getenv("LCO_TEST_CONTINUE"))
         return;
      exit(1);
   }
}

/* Every test in this binary shares one process and several of them drive the
 * compiler through the environment (LCO_RA_IR_SPILL, LOONG_SCRATCH_SPILL,
 * LCO_RA_CONVEX, ...).  A knob a test does not put back would silently change
 * every test that follows, and the damage would surface in a later test as a
 * compiler bug.  RUN_TEST therefore restores the environment a test inherited,
 * so a knob can only affect the test that sets it. */
static char **env_snapshot;
static size_t env_snapshot_count;

bool
lco_test_convex_is_operative(void)
{
   const char *convex = getenv("LCO_RA_CONVEX");
   if (convex && *convex &&
       (strcmp(convex, "0") == 0 || strcmp(convex, "walk") == 0))
      return false;
   return true;
}

void
lco_test_env_snapshot(void)
{
   extern char **environ;
   for (char **entry = environ; entry && *entry; ++entry)
      ++env_snapshot_count;
   env_snapshot = calloc(env_snapshot_count ? env_snapshot_count : 1,
                         sizeof(*env_snapshot));
   if (!env_snapshot) {
      env_snapshot_count = 0;
      return;
   }
   size_t at = 0;
   for (char **entry = environ; entry && *entry; ++entry) {
      env_snapshot[at] = strdup(*entry);
      if (env_snapshot[at])
         ++at;
   }
   env_snapshot_count = at;
}

static bool
env_snapshot_has(const char *name, size_t name_length)
{
   for (size_t i = 0; i < env_snapshot_count; ++i) {
      const char *entry = env_snapshot[i];
      if (!entry)
         continue;
      const char *equals = strchr(entry, '=');
      if (equals && (size_t)(equals - entry) == name_length &&
          strncmp(entry, name, name_length) == 0)
         return true;
   }
   return false;
}

void
lco_test_env_restore(void)
{
   extern char **environ;
   if (!env_snapshot)
      return;
   /* Unset what the test added first, then put the inherited values back: a
    * variable that existed before the test has to keep its original value, not
    * the one the test left behind. */
   size_t count = 0;
   for (char **entry = environ; entry && *entry; ++entry)
      ++count;
   char **current = calloc(count ? count : 1, sizeof(*current));
   size_t key_count = 0;
   if (current) {
      for (char **entry = environ; entry && *entry; ++entry) {
         const char *equals = strchr(*entry, '=');
         if (!equals)
            continue;
         const size_t name_length = (size_t)(equals - *entry);
         current[key_count] = strndup(*entry, name_length);
         if (current[key_count])
            ++key_count;
      }
   }
   for (size_t i = 0; i < key_count; ++i) {
      if (!env_snapshot_has(current[i], strlen(current[i])))
         unsetenv(current[i]);
      free(current[i]);
   }
   free(current);
   for (size_t i = 0; i < env_snapshot_count; ++i) {
      const char *entry = env_snapshot[i];
      if (!entry)
         continue;
      const char *equals = strchr(entry, '=');
      if (!equals)
         continue;
      char *name = strndup(entry, (size_t)(equals - entry));
      if (name) {
         setenv(name, equals + 1, 1);
         free(name);
      }
   }
}
