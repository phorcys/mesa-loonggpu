/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loong_context.h"
#include "loong_context_error.h"

#include "util/u_debug.h"

#include <errno.h>
#include <stdio.h>

enum loong_flush_outcome
loong_flush_decide(bool submit_ok, bool had_pending)
{
   if (!had_pending)
      return LOONG_FLUSH_NOTHING;
   return submit_ok ? LOONG_FLUSH_OK : LOONG_FLUSH_FAILED;
}

void
loong_context_latch_error(struct loong_context *ctx, int err, const char *what)
{
   if (!ctx || !err)
      return;

   if (ctx->error) {
      /* Keep the first failure: it is the one that explains the state the
       * client is in, and a later one usually is its consequence. */
      return;
   }

   ctx->error = err;
   /* One line, once: the caller of a void entry point has no other way to learn
    * that the work did not happen. */
   fprintf(stderr, "loong: %s failed: %s (context now reports it)\n",
           what ? what : "operation", strerror(err < 0 ? -err : err));
}

int
loong_context_error(const struct loong_context *ctx)
{
   return ctx ? ctx->error : 0;
}

bool
loong_context_failed(const struct loong_context *ctx)
{
   return ctx && ctx->error != 0;
}
