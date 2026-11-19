/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT */
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <xf86drm.h>

#include "loonggpu_ioctl.h"
#include "loonggpu_sync.h"
#include "loonggpu_winsys.h"

int loonggpu_sync_create(struct loonggpu_winsys *ws, bool timeline,
			 struct loonggpu_sync **out)
{
	struct loonggpu_sync *sync;
	int fd = loonggpu_winsys_fd(ws);
	int ret;

	sync = calloc(1, sizeof(*sync));
	if (!sync)
		return -ENOMEM;

	sync->timeline = timeline;

	ret = drmSyncobjCreate(fd, 0, &sync->handle);
	if (ret != 0) {
		ret = -errno;
		free(sync);
		return ret;
	}

	*out = sync;

	return 0;
}

void loonggpu_sync_destroy(struct loonggpu_winsys *ws, struct loonggpu_sync *sync)
{
	if (!sync)
		return;

	drmSyncobjDestroy(loonggpu_winsys_fd(ws), sync->handle);
	free(sync);
}

int loonggpu_sync_wait(struct loonggpu_winsys *ws, struct loonggpu_sync *sync,
		       uint64_t timeout_nsec)
{
	int fd = loonggpu_winsys_fd(ws);
	int64_t abs_deadline;

	/*
	 * The kernel's timeout is an absolute CLOCK_MONOTONIC deadline; both
	 * binary and timeline waits need the same conversion the ioctl helper
	 * applies, so do not call drmSyncobjWait() with the relative value.
	 */
	abs_deadline = loonggpu_drm_timeout_to_abs(timeout_nsec);

	if (!sync->timeline)
		return drmSyncobjWait(fd, &sync->handle, 1, abs_deadline,
				      DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);

	return drmSyncobjTimelineWait(fd, &sync->handle, &sync->payload, 1,
				      abs_deadline,
				      DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
}

int loonggpu_sync_signal(struct loonggpu_winsys *ws, struct loonggpu_sync *sync)
{
	int fd = loonggpu_winsys_fd(ws);

	if (!sync->timeline)
		return drmSyncobjSignal(fd, &sync->handle, 1);

	return drmSyncobjTimelineSignal(fd, &sync->handle, &sync->payload, 1);
}

int loonggpu_sync_reset(struct loonggpu_winsys *ws, struct loonggpu_sync *sync)
{
	if (sync->timeline)
		return -EINVAL;

	return drmSyncobjReset(loonggpu_winsys_fd(ws), &sync->handle, 1) ? -errno : 0;
}

int loonggpu_sync_wait_many(struct loonggpu_winsys *ws,
                            const struct loonggpu_sync_point *waits,
                            uint32_t count, bool wait_all, uint64_t timeout_ns)
{
	uint64_t stack_points[16], *points = stack_points;
	uint32_t stack_handles[16], *handles = stack_handles, n = 0;
	bool timeline = false, ready = false;
	int ret;

	if (!ws || (count && !waits))
		return -EINVAL;
	/* Convert once, before preparation and possible interruptions. */
	int64_t deadline = loonggpu_drm_timeout_to_abs(timeout_ns);
	for (uint32_t i = 0; i < count; i++) {
		const struct loonggpu_sync *sync = waits[i].sync;
		if (!sync || !sync->handle || (!sync->timeline && waits[i].point))
			return -EINVAL;
		ready |= sync->timeline && waits[i].point == 0;
	}
	if (!count || (!wait_all && ready))
		return 0;
	if (count > 16) {
		/* calloc checks multiplication overflow, including 32-bit hosts. */
		points = calloc(count, sizeof(*points) + sizeof(*handles));
		if (!points)
			return -ENOMEM;
		handles = (uint32_t *)(points + count);
	}
	for (uint32_t i = 0; i < count; i++) {
		if (waits[i].sync->timeline && waits[i].point == 0)
			continue;
		timeline |= waits[i].sync->timeline;
		handles[n] = waits[i].sync->handle;
		points[n++] = waits[i].point;
	}
	uint32_t flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT |
		(wait_all ? DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL : 0);
	int fd = loonggpu_winsys_fd(ws);
	ret = 0;
	if (n) {
		do {
			ret = timeline ? drmSyncobjTimelineWait(fd, handles, points, n,
				deadline, flags, NULL) :
				drmSyncobjWait(fd, handles, n, deadline, flags, NULL);
			/* libdrm wait helpers already return negative errno. */
		} while (ret == -EINTR);
	}
	if (points != stack_points)
		free(points);
	return ret;
}

int loonggpu_sync_query(struct loonggpu_winsys *ws,
                        const struct loonggpu_sync *sync, uint64_t *value)
{
	uint64_t completed;
	if (!ws || !sync || !sync->handle || !sync->timeline || !value)
		return -EINVAL;
	uint32_t handle = sync->handle;
	if (drmSyncobjQuery(loonggpu_winsys_fd(ws), &handle, &completed, 1))
		return -errno;
	*value = completed;
	return 0;
}

int loonggpu_sync_signal_point(struct loonggpu_winsys *ws,
                               const struct loonggpu_sync *sync, uint64_t point)
{
	if (!ws || !sync || !sync->handle || sync->timeline != (point != 0))
		return -EINVAL;
	int fd = loonggpu_winsys_fd(ws);
	int ret = sync->timeline ?
		drmSyncobjTimelineSignal(fd, &sync->handle, &point, 1) :
		drmSyncobjSignal(fd, &sync->handle, 1);
	return ret ? -errno : 0;
}

int loonggpu_sync_import_sync_file(struct loonggpu_winsys *ws,
                                   const struct loonggpu_sync *sync,
                                   uint64_t point,
                                   int sync_file_fd)
{
	uint32_t temporary = 0;
	int ret = 0;

	if (!ws || !sync || !sync->handle || sync_file_fd < 0 ||
	    sync->timeline != (point != 0))
		return -EINVAL;
	int fd = loonggpu_winsys_fd(ws);
	if (sync->timeline && drmSyncobjCreate(fd, 0, &temporary))
		return -errno;
	uint32_t target = sync->timeline ? temporary : sync->handle;
	if (drmSyncobjImportSyncFile(fd, target, sync_file_fd))
		ret = -errno;
	else if (sync->timeline &&
	         drmSyncobjTransfer(fd, sync->handle, point, temporary, 0, 0))
		ret = -errno;
	/* Save the operation's result before cleanup can change errno.  A
	 * successful transfer owns its fence independently of this handle. */
	if (temporary)
		drmSyncobjDestroy(fd, temporary);
	return ret;
}

int loonggpu_sync_export_sync_file(struct loonggpu_winsys *ws,
                                   const struct loonggpu_sync *sync,
                                   uint64_t point,
                                   int *sync_file_fd)
{
	uint32_t temporary = 0;
	int exported = -1, ret = 0;

	if (sync_file_fd)
		*sync_file_fd = -1;
	if (!ws || !sync || !sync->handle || !sync_file_fd ||
	    sync->timeline != (point != 0))
		return -EINVAL;
	int fd = loonggpu_winsys_fd(ws);
	if (sync->timeline) {
		if (drmSyncobjCreate(fd, 0, &temporary))
			return -errno;
		if (drmSyncobjTransfer(fd, temporary, 0, sync->handle, point, 0)) {
			ret = -errno;
			goto out;
		}
	}
	if (drmSyncobjExportSyncFile(fd, sync->timeline ? temporary : sync->handle,
	                            &exported))
		ret = -errno;
	else if (exported < 0)
		ret = -EBADF;
out:
	if (temporary)
		drmSyncobjDestroy(fd, temporary);
	if (ret) {
		if (exported >= 0)
			close(exported);
	} else {
		*sync_file_fd = exported;
	}
	return ret;
}

int loonggpu_sync_transfer(struct loonggpu_winsys *ws, uint32_t dst_handle,
			   uint64_t dst_point, uint32_t src_handle,
			   uint64_t src_point)
{
	return drmSyncobjTransfer(loonggpu_winsys_fd(ws), dst_handle, dst_point,
				  src_handle, src_point, 0);
}
