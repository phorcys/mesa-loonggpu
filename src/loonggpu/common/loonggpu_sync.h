/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * DRM syncobj wrappers used by the Vulkan frontend: a binary syncobj is a
 * binary semaphore or a fence, a timeline syncobj is a timeline semaphore.
 * The kernel executes the wait and the signal; this layer only owns the
 * handles and the payload bookkeeping.
 */
#ifndef LOONGGPU_SYNC_H
#define LOONGGPU_SYNC_H

#include <stdbool.h>
#include <stdint.h>

struct loonggpu_winsys;

struct loonggpu_sync {
	uint32_t handle;
	bool timeline;
	uint64_t payload; /* Legacy wait/signal selection, never a completion cache. */
};

/* Create/reset return zero or negative errno. */
int loonggpu_sync_create(struct loonggpu_winsys *ws, bool timeline,
			 struct loonggpu_sync **out);
void loonggpu_sync_destroy(struct loonggpu_winsys *ws, struct loonggpu_sync *sync);
/* @timeout_nsec is relative; 0 polls and UINT64_MAX waits without a timeout. */
int loonggpu_sync_wait(struct loonggpu_winsys *ws, struct loonggpu_sync *sync,
		       uint64_t timeout_nsec);
int loonggpu_sync_signal(struct loonggpu_winsys *ws, struct loonggpu_sync *sync);
int loonggpu_sync_reset(struct loonggpu_winsys *ws, struct loonggpu_sync *sync);

struct loonggpu_sync_point {
	const struct loonggpu_sync *sync;
	uint64_t point;
};
/* Explicit immutable points for host synchronization. Binary points are zero.
 * One absolute deadline and one DRM vector wait implement ALL/ANY, including
 * future publications. Timeline wait zero is already satisfied (not DRM's
 * binary-head selector). Errors are negative errno; inputs are never mutated.
 * Query returns completed progress, not the last submitted value or an exact
 * GPU-job error. Output remains unchanged on failure. */
int loonggpu_sync_wait_many(struct loonggpu_winsys *ws,
                            const struct loonggpu_sync_point *waits,
                            uint32_t count, bool wait_all, uint64_t timeout_ns);
int loonggpu_sync_query(struct loonggpu_winsys *ws,
                        const struct loonggpu_sync *sync, uint64_t *value);
int loonggpu_sync_signal_point(struct loonggpu_winsys *ws,
                               const struct loonggpu_sync *sync, uint64_t point);

/* External sync-file interop: binary objects require point == 0, timeline
 * objects require an explicit nonzero point (zero would select/replace the
 * current head in DRM).  This does not read or change sync->payload.
 *
 * The input FD is borrowed for the call and remains owned by the caller.  On export,
 * the returned FD is a new CLOEXEC descriptor owned by the caller, which must
 * close it on every path.  Failures return negative errno and leave the export
 * FD at -1.  Export snapshots an already-published point without waiting for
 * completion.  Import publishes a fence; it does not signal it on the CPU.
 * Callers serialize timeline imports with all other publishers and use strictly
 * increasing points.  A timeline chain's status reports progress, not the
 * contained payload's error.  Neither timeline export nor transfer reconstructs
 * errors from points already garbage-collected by DRM; retain an exact binary output
 * when per-job error status is required.  These helpers do not establish BO
 * ownership, dma-buf reservation ordering or DMA retirement.
 */
int loonggpu_sync_import_sync_file(struct loonggpu_winsys *ws,
                                   const struct loonggpu_sync *sync,
                                   uint64_t point,
                                   int sync_file_fd);
int loonggpu_sync_export_sync_file(struct loonggpu_winsys *ws,
                                   const struct loonggpu_sync *sync,
                                   uint64_t point,
                                   int *sync_file_fd);

/*
 * Move a signaled point: when the binary syncobj @src signals at point 0,
 * @dst is signaled at @dst_point.  This is how a timeline semaphore gets a
 * Vulkan timestamp without a second GPU-visible mechanism.
 */
int loonggpu_sync_transfer(struct loonggpu_winsys *ws, uint32_t dst_handle,
			   uint64_t dst_point, uint32_t src_handle,
			   uint64_t src_point);

#endif /* LOONGGPU_SYNC_H */
