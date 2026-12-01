/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Gallium's flush() and transfer_unmap() return void, so a failure there has
 * only two honest channels: withhold the fence that would claim the work was
 * submitted, and remember the error for the next operation to report.  This
 * module provides the second, plus the decision the flush applies to the
 * first. */

#ifndef LOONG_CONTEXT_ERROR_H
#define LOONG_CONTEXT_ERROR_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct loong_context;

/* What a flush should do about its out-fence.  The invariant: an earlier
 * submission's fence is never handed out as proof that *this* work was
 * submitted. */
enum loong_flush_outcome {
   /* New work was submitted: the context's fence covers it. */
   LOONG_FLUSH_OK,
   /* Nothing was pending: the last fence is still the whole truth. */
   LOONG_FLUSH_NOTHING,
   /* The submission failed: latch the error and hand out no fence. */
   LOONG_FLUSH_FAILED,
};

enum loong_flush_outcome loong_flush_decide(bool submit_ok, bool had_pending);

/* Remember the first error a void-returning entry point hit.  Later errors do
 * not overwrite it: the first one is the one that explains the state the
 * client is in.  Logged once, at the point of failure, by the caller. */
void loong_context_latch_error(struct loong_context *ctx, int err,
                               const char *what);

/* 0 while the context has no latched failure. */
int loong_context_error(const struct loong_context *ctx);

/* Convenience for the hot paths. */
bool loong_context_failed(const struct loong_context *ctx);

#ifdef __cplusplus
}
#endif

#endif /* LOONG_CONTEXT_ERROR_H */
