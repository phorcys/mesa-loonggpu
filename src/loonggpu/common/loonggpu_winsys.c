/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */
#include <assert.h>
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/ioctl.h>
#include <linux/dma-buf.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <limits.h>
#include <time.h>

#include <xf86drm.h>

#include "loonggpu_winsys_private.h"
#include "loonggpu_spec.h"
#include "lco_abi.h"

#include "util/disk_cache.h"
#include "util/macros.h"
#include "util/mesa-blake3.h"

#define LOONGGPU_DEFAULT_GPU_PAGE_SIZE (1u << 14)
_Static_assert(LOONGGPU_DEFAULT_GPU_PAGE_SIZE == LOONGGPU_SPEC_VM_GPU_PAGE_SIZE,
               "winsys fallback page size agreement");

/* Occupied intervals own their retirement storage; freeing needs no allocation. */
struct loonggpu_va {
	struct loonggpu_va *next;
	uint64_t addr, size, range, token;
	struct loonggpu_bo *bo;
	unsigned references;
	uint32_t retire_syncobj;
	int retire_error;
	bool busy, release_requested, unmapped;
	struct loonggpu_retirement retirement;
};

struct loonggpu_resource_entry {
	struct loonggpu_resource_view key;
	struct loonggpu_va *va;
	struct loonggpu_bo *bo;
	uint32_t bind_op;
	uint32_t access;
	bool binding;
};

struct loonggpu_resources {
	struct loonggpu_resources *next;
	struct loonggpu_winsys *ws;
	struct loonggpu_completion *completion;
	uint32_t hazard_count, hazard_capacity;
	struct loonggpu_completion **hazards;
	struct loonggpu_completion *inline_hazards[LOONGGPU_WINSYS_MAX_HAZARD_INPUTS];
	uint32_t count;
	struct loonggpu_resource_entry views[];
};

struct loonggpu_winsys {
	struct loonggpu_winsys *shared_next;
	unsigned shared_users;
	bool has_replay_device;
	dev_t render_node;
	pid_t owner_pid;
	int fd;
	struct loonggpu_drm_info info;
	uint32_t vm_id;
	uint64_t va_start;
	uint64_t next_va_token;
	struct loonggpu_va *vas;
	/* Non-owning hints, read and invalidated under ws->lock. */
	struct loonggpu_va *address_cache[64];
	pthread_mutex_t lock;
	int error;
	/* One sync contract per VM: explicit dependencies and whole-BO hazard
	 * scanning encode different guarantees, and mixing them would leave neither
	 * true.  Fixed by the first accepted submission. */
	enum loonggpu_submit_sync_policy policy;
	bool policy_set;
	struct loonggpu_loss *loss;
	/* The kernel's identity window: client VA v is GPU va_gpu_base + v. */
	uint64_t va_gpu_base;
	uint64_t va_size;
	struct loonggpu_bo *bos;
	uint64_t allocated[LOONGGPU_HEAP_COUNT];
	struct loonggpu_resources *resources;
	struct loonggpu_submit *submit;
	struct loonggpu_cpu_lease *failed_cpu_leases;
	/* Monotonic condition variable for managed-resource and CPU-lease state. */
	pthread_cond_t changed;
	/* Idle caller releases never run a blocking UNMAP. Queue state is embedded
	 * in occupied BO/VA records, with no allocation on the final put path. */
	pthread_t retire_thread;
	bool retire_pending, retire_stop;
	struct loonggpu_retirement *retire_head, **retire_tail;
	/* First VM_QUERY on a kernel without the command reports EINVAL/ENOTTY;
	 * remember that so later error classification does not repeat the ioctl. */
	atomic_bool vm_query_unsupported;
	/* First observation that classified this VM as dead.  Written once under
	 * the metadata lock; a diagnostic record, never an error slot. */
	bool vm_failure_valid;
	struct loonggpu_vm_failure vm_failure;
};

/* Replay devices can request the same VA for different backing storage.
 * Each VM can host one such device plus ordinary devices, whose VAs
 * are assigned by the shared allocator. */
static pthread_mutex_t shared_lock = PTHREAD_MUTEX_INITIALIZER;
static struct loonggpu_winsys *shared_winsyses;

struct loonggpu_winsys *loonggpu_winsys_acquire_shared(int fd, bool capture_replay)
{
	struct stat st;
	struct loonggpu_winsys *ws;
	pid_t pid = getpid();

	if (fstat(fd, &st))
		return NULL;
	pthread_mutex_lock(&shared_lock);
	for (ws = shared_winsyses; ws; ws = ws->shared_next) {
		if (ws->owner_pid == pid && ws->render_node == st.st_rdev &&
		    (!capture_replay || !ws->has_replay_device) && !loonggpu_winsys_error(ws))
			break;
	}
	if (!ws) {
		ws = loonggpu_winsys_create(fd);
		if (ws) {
			ws->owner_pid = pid;
			ws->render_node = st.st_rdev;
			ws->shared_next = shared_winsyses;
			shared_winsyses = ws;
		}
	}
	if (ws) {
		ws->shared_users++;
		if (capture_replay)
			ws->has_replay_device = true;
	}
	pthread_mutex_unlock(&shared_lock);
	return ws;
}

void loonggpu_winsys_memory_usage(int fd, uint64_t used[LOONGGPU_HEAP_COUNT])
{
	struct stat st;
	pid_t pid = getpid();

	memset(used, 0, LOONGGPU_HEAP_COUNT * sizeof(*used));
	if (fstat(fd, &st))
		return;

	pthread_mutex_lock(&shared_lock);
	for (struct loonggpu_winsys *ws = shared_winsyses; ws; ws = ws->shared_next) {
		if (ws->owner_pid != pid || ws->render_node != st.st_rdev)
			continue;
		pthread_mutex_lock(&ws->lock);
		for (unsigned i = 0; i < LOONGGPU_HEAP_COUNT; i++)
			used[i] += ws->allocated[i];
		pthread_mutex_unlock(&ws->lock);
	}
	pthread_mutex_unlock(&shared_lock);
}

void loonggpu_winsys_release_shared(struct loonggpu_winsys *ws, bool capture_replay)
{
	if (!ws)
		return;

	pthread_mutex_lock(&shared_lock);
	if (capture_replay)
		ws->has_replay_device = false;
	if (--ws->shared_users) {
		pthread_mutex_unlock(&shared_lock);
		return;
	}
	struct loonggpu_winsys **link = &shared_winsyses;
	while (*link != ws)
		link = &(*link)->shared_next;
	*link = ws->shared_next;
	pthread_mutex_unlock(&shared_lock);
	loonggpu_winsys_destroy(ws);
}

static void *loonggpu_winsys_retire_idle(void *arg);

struct loonggpu_cpu_lease {
	struct loonggpu_bo *bo;
	uint64_t offset, size;
	bool write;
	int dma_buf_fd;
	unsigned sync_flags;
	struct loonggpu_cpu_lease *next;
};

static void loonggpu_completion_put_locked(struct loonggpu_winsys *ws,
                                           struct loonggpu_completion *completion)
{
	if (completion && !--completion->references) {
		loonggpu_drm_syncobj_destroy(ws->fd, completion->handle);
		free(completion);
	}
}

static void loonggpu_resources_put_completions_locked(struct loonggpu_resources *set)
{
	for (uint32_t i = 0; i < set->hazard_count; i++)
		loonggpu_completion_put_locked(set->ws, set->hazards[i]);
	loonggpu_completion_put_locked(set->ws, set->completion);
	if (set->hazards != set->inline_hazards)
		free(set->hazards);
}

void loonggpu_winsys_resources_inputs_captured(struct loonggpu_resources *set)
{
	pthread_mutex_lock(&set->ws->lock);
	for (uint32_t i = 0; i < set->hazard_count; i++)
		loonggpu_completion_put_locked(set->ws, set->hazards[i]);
	set->hazard_count = 0;
	pthread_mutex_unlock(&set->ws->lock);
}

int loonggpu_winsys_completion_create(struct loonggpu_winsys *ws,
                                      struct loonggpu_completion **out)
{
	*out = NULL;
	struct loonggpu_completion *completion = calloc(1, sizeof(*completion));
	if (!completion)
		return -ENOMEM;
	int ret = loonggpu_drm_syncobj_create(ws->fd, &completion->handle);
	if (ret) {
		free(completion);
		return ret;
	}
	completion->references = 1;
	*out = completion;
	return 0;
}

void loonggpu_winsys_completion_resolve(struct loonggpu_winsys *ws,
                                       struct loonggpu_completion *completion, int error)
{
	pthread_mutex_lock(&ws->lock);
	completion->admission_error = error;
	completion->resolved = true;
	pthread_cond_broadcast(&ws->changed);
	pthread_mutex_unlock(&ws->lock);
}

void loonggpu_winsys_completion_put(struct loonggpu_winsys *ws,
                                   struct loonggpu_completion *completion)
{
	pthread_mutex_lock(&ws->lock);
	loonggpu_completion_put_locked(ws, completion);
	pthread_mutex_unlock(&ws->lock);
}

int loonggpu_winsys_resources_wait_published(struct loonggpu_resources *set)
{
	struct loonggpu_winsys *ws = set->ws;
	int ret = 0;
	pthread_mutex_lock(&ws->lock);
	for (;;) {
		bool pending = false;

		ret = ws->error;
		if (ret)
			break;
		/* A later producer may already have rejected admission while an
		 * earlier one is still blocked. Scan every captured dependency on
		 * each wake; publication failure needs no wait for unrelated work. */
		for (uint32_t i = 0; i < set->hazard_count; i++) {
			struct loonggpu_completion *dependency = set->hazards[i];

			if (!dependency->resolved) {
				pending = true;
				continue;
			}
			if (dependency->admission_error) {
				ret = dependency->admission_error;
				goto out;
			}
		}
		if (!pending)
			break;
		int error = pthread_cond_wait(&ws->changed, &ws->lock);
		if (error) { ret = -error; break; }
	}
out:
	pthread_mutex_unlock(&ws->lock);
	return ret;
}

static int loonggpu_winsys_cond_wait(struct loonggpu_winsys *ws,
					     uint64_t timeout_ns, int64_t deadline)
{
	int error;

	if (!timeout_ns)
		return -ETIME;
	if (timeout_ns == UINT64_MAX)
		error = pthread_cond_wait(&ws->changed, &ws->lock);
	else {
		struct timespec absolute = {
			.tv_sec = deadline / 1000000000,
			.tv_nsec = deadline % 1000000000,
		};
		error = pthread_cond_timedwait(&ws->changed, &ws->lock, &absolute);
	}
	if (!error)
		return 0;
	return error == ETIMEDOUT ? -ETIME : -error;
}

struct loonggpu_winsys *loonggpu_winsys_create(int fd)
{
	struct loonggpu_winsys *ws;
	int error, ret;

	ws = calloc(1, sizeof(*ws));
	if (!ws)
		return NULL;

	ws->loss = calloc(1, sizeof(*ws->loss));
	if (!ws->loss) {
		free(ws);
		return NULL;
	}
	atomic_init(&ws->vm_query_unsupported, false);
	atomic_init(&ws->loss->references, 1);
	atomic_init(&ws->loss->error, 0);
	ws->fd = -1;
	error = pthread_mutex_init(&ws->lock, NULL);
	if (error) {
		loonggpu_winsys_loss_put(ws->loss);
		free(ws);
		errno = error;
		return NULL;
	}
	pthread_condattr_t cond_attr;
	error = pthread_condattr_init(&cond_attr);
	if (error)
		goto err_mutex;
	error = pthread_condattr_setclock(&cond_attr, CLOCK_MONOTONIC);
	if (!error)
		error = pthread_cond_init(&ws->changed, &cond_attr);
	if (error) {
		pthread_condattr_destroy(&cond_attr);
		goto err_mutex;
	}
	pthread_condattr_destroy(&cond_attr);

	/*
	 * The caller keeps its descriptor: the winsys owns its own, so a caller
	 * that closes its fd (the instance does) does not leave every later
	 * ioctl on a closed descriptor.
	 */
	ws->fd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
	if (ws->fd < 0) {
		error = errno;
		goto err_close;
	}

	ret = loonggpu_drm_query(ws->fd, &ws->info);
	if (ret) {
		error = -ret;
		goto err_close;
	}

	if (!loonggpu_winsys_supports_device(&ws->info)) {
		error = EOPNOTSUPP;
		goto err_close;
	}

	ret = loonggpu_drm_vm_create(ws->fd, 0, &ws->vm_id, &ws->va_gpu_base,
				    &ws->va_size);
	if (ret) {
		error = -ret;
		goto err_close;
	}

	/*
	 * Client VA 0 is the bottom of this VM's own window, not the GPU
	 * address: the kernel reports where the window starts (va_gpu_base) and
	 * keeps its own GART range outside it.  Everything must stay below
	 * va_size.
	 *
	 * Leave the first GPU page unallocated.  Several interfaces use 0 as
	 * "no address" and are reachable on the per-VMID path (compute entry,
	 * each graphics stage's kernel entry, descriptor-set presence); a real
	 * mapping at VA 0 would be treated as absent instead of being caught.
	 * One page of headroom keeps those sentinels exact.
	 */
	ws->va_start = ws->info.gpu_page_size ? ws->info.gpu_page_size :
					      LOONGGPU_DEFAULT_GPU_PAGE_SIZE;

	/*
	 * A/B knob: move this process's bump base.  Every process inherits the
	 * same VA sequence, so the second process binds different physical pages
	 * under exactly the addresses the first one used.  If the failure follows
	 * address reuse, a distinct base per process makes the failure disappear
	 * and the cause is a translation the engine kept from the previous VM;
	 * if it does not, placement is not what is wrong.
	 */
	{
		const char *offset = getenv("LOONGVK_VA_OFFSET");

		if (offset) {
			uint64_t base = strtoull(offset, NULL, 0);
			uint64_t page = ws->info.gpu_page_size ?
				ws->info.gpu_page_size : LOONGGPU_DEFAULT_GPU_PAGE_SIZE;

			if (base <= UINT64_MAX - (page - 1)) {
				base = (base + page - 1) & ~(page - 1);
				if (base < ws->va_size &&
				    ws->va_start < ws->va_size - base)
					ws->va_start += base;
			}
		}
	}

	ws->retire_tail = &ws->retire_head;
	error = pthread_create(&ws->retire_thread, NULL, loonggpu_winsys_retire_idle, ws);
	if (error) {
		loonggpu_drm_vm_destroy(ws->fd, ws->vm_id);
		goto err_close;
	}
	return ws;

err_close:
	if (ws->fd >= 0)
		close(ws->fd);
	pthread_cond_destroy(&ws->changed);
err_mutex:
	pthread_mutex_destroy(&ws->lock);
	loonggpu_winsys_loss_put(ws->loss);
	free(ws);
	errno = error;
	return NULL;
}

int loonggpu_winsys_error(struct loonggpu_winsys *ws)
{
	int ret;

	pthread_mutex_lock(&ws->lock);
	ret = ws->error;
	pthread_mutex_unlock(&ws->lock);
	return ret;
}

bool loonggpu_winsys_error_is_admission_retry(int error)
{
	return error == -EAGAIN || error == -ESTALE;
}

bool loonggpu_winsys_error_is_device_loss(int error)
{
	switch (error) {
	case -EIO:
	case -ENODEV:
		return true;
	default:
		/* -ETIMEDOUT is one bounded observation; the kernel's own TDR and a
		 * later device-FD failure decide whether the device is wedged.  It
		 * must not become a sticky device-loss state on its own. */
		return false;
	}
}

int loonggpu_winsys_vm_status(struct loonggpu_winsys *ws,
			      struct loonggpu_drm_vm_status *status)
{
	int ret;

	if (!ws || !status)
		return -EINVAL;
	if (atomic_load_explicit(&ws->vm_query_unsupported, memory_order_relaxed))
		return -EOPNOTSUPP;
	ret = loonggpu_drm_vm_query(ws->fd, ws->vm_id, status);
	if (ret == -EINVAL || ret == -ENOTTY) {
		/* Kernel predating DRM_LOONGGPU_VM_QUERY: absence of the command is
		 * not evidence about the VM, so report the state as unknown. */
		atomic_store_explicit(&ws->vm_query_unsupported, true, memory_order_relaxed);
		return -EOPNOTSUPP;
	}
	return ret;
}

bool loonggpu_winsys_vm_failure(struct loonggpu_winsys *ws,
                                struct loonggpu_vm_failure *failure)
{
	bool recorded;

	if (!ws || !failure)
		return false;
	pthread_mutex_lock(&ws->lock);
	recorded = ws->vm_failure_valid;
	if (recorded)
		*failure = ws->vm_failure;
	pthread_mutex_unlock(&ws->lock);
	return recorded;
}

/* A VM the kernel has retired fails every operation with the same stable
 * reason.  An -ENOENT VM_QUERY means the id this winsys owns is gone, which is
 * equally terminal for this VM (but never for the device).  @failure receives
 * the observation that decided the answer so a VM_DEAD classification can keep
 * the kernel's own reason/op id; it is filled even when the VM is alive.
 * Runs the VM_QUERY ioctl, so no metadata lock may be held here. */
static bool loonggpu_winsys_vm_is_dead(struct loonggpu_winsys *ws,
                                       struct loonggpu_vm_failure *failure)
{
	struct loonggpu_drm_vm_status status;
	int ret = loonggpu_winsys_vm_status(ws, &status);

	if (!ret) {
		*failure = (struct loonggpu_vm_failure){
			.query_error = 0, .state = status.state,
			.reason = status.reason, .last_error = status.last_error,
			.last_op_id = status.last_op_id,
		};
		return status.state == DRM_LOONGGPU_VM_STATE_DEAD ||
		       status.state == DRM_LOONGGPU_VM_STATE_RETIRED;
	}
	*failure = (struct loonggpu_vm_failure){.query_error = ret};
	return ret == -ENOENT;
}

/* Keep the first observation of a dead VM.  The metadata lock guards the copy
 * only: the ioctl that produced @failure already ran, because a VM_QUERY may
 * sleep or wait on a producer and no winsys lock may be held across it. */
static void loonggpu_winsys_vm_failure_record(struct loonggpu_winsys *ws,
					      const struct loonggpu_vm_failure *failure)
{
	pthread_mutex_lock(&ws->lock);
	if (ws->vm_failure_valid) {
		pthread_mutex_unlock(&ws->lock);
		return;
	}
	ws->vm_failure = *failure;
	ws->vm_failure_valid = true;
	pthread_mutex_unlock(&ws->lock);

	if (getenv("LOONGGPU_DEBUG")) {
		if (failure->query_error)
			fprintf(stderr, "loonggpu: pid=%d VM %u query error %d\n",
				getpid(), ws->vm_id, failure->query_error);
		else
			fprintf(stderr, "loonggpu: pid=%d VM %u state %u reason %d error %d op %" PRIu64 "\n",
				getpid(), ws->vm_id, failure->state, failure->reason,
				failure->last_error, failure->last_op_id);
	}
}

enum loonggpu_error_class
loonggpu_winsys_classify_error(struct loonggpu_winsys *ws, int error,
			       enum loonggpu_error_channel channel)
{
	struct loonggpu_vm_failure failure;
	bool probe_vm;

	if (!error)
		return LOONGGPU_ERROR_CLASS_NONE;
	if (loonggpu_winsys_error_is_admission_retry(error))
		return LOONGGPU_ERROR_CLASS_RETRY;
	/* A dead VM wins over the channel's errno: a completion -ETIMEDOUT on a
	 * retired VM is a VM error, not a device timeout.  Only errnos that can
	 * plausibly be a VM lifecycle symptom pay for the VM_QUERY ioctl. */
	probe_vm = channel == LOONGGPU_ERROR_COMPLETION_CHANNEL ||
		   error == -ENOENT || error == -EIO || error == -ECANCELED ||
		   error == -ETIMEDOUT;
	if (probe_vm && loonggpu_winsys_vm_is_dead(ws, &failure)) {
		loonggpu_winsys_vm_failure_record(ws, &failure);
		return LOONGGPU_ERROR_CLASS_VM_DEAD;
	}
	/* A single admission or operation timeout is an operation outcome.  The
	 * published fence keeps it; sticky device loss waits for EIO/ENODEV or a
	 * broken completion observation service. */
	if (error == -ETIMEDOUT || error == -ETIME)
		return LOONGGPU_ERROR_CLASS_OPERATION;
	if (loonggpu_winsys_error_is_device_loss(error))
		return LOONGGPU_ERROR_CLASS_DEVICE_LOST;
	return channel == LOONGGPU_ERROR_ADMISSION_CHANNEL ?
		LOONGGPU_ERROR_CLASS_ADMISSION : LOONGGPU_ERROR_CLASS_OPERATION;
}

int loonggpu_winsys_error_status(struct loonggpu_winsys *ws, int error,
				 enum loonggpu_error_channel channel)
{
	switch (loonggpu_winsys_classify_error(ws, error, channel)) {
	case LOONGGPU_ERROR_CLASS_NONE:
		return 0;
	case LOONGGPU_ERROR_CLASS_RETRY:
		/* Defensive: the retry loop should have consumed -EAGAIN/-ESTALE.
		 * A fence must never carry one of these internal codes. */
		return LOONGGPU_ERROR_RETRY_EXHAUSTED;
	case LOONGGPU_ERROR_CLASS_VM_DEAD:
		return LOONGGPU_ERROR_VM_DEAD;
	case LOONGGPU_ERROR_CLASS_DEVICE_LOST:
		loonggpu_winsys_set_error(ws, error);
		return error;
	case LOONGGPU_ERROR_CLASS_ADMISSION:
	case LOONGGPU_ERROR_CLASS_OPERATION:
	default:
		return error;
	}
}

int loonggpu_winsys_admission_retry(struct loonggpu_winsys *ws, unsigned attempt)
{
	struct loonggpu_vm_failure failure;
	struct timespec delay;
	int error;

	if (!ws)
		return -EINVAL;
	/* A device already known to be lost or retired cannot be retried. */
	error = loonggpu_winsys_error(ws);
	if (error)
		return error;
	/* This is the other place a dead VM ends an admission attempt; the record
	 * is the same one error_status() keeps, so a caller that retried first
	 * still learns why the VM stopped. */
	if (loonggpu_winsys_vm_is_dead(ws, &failure)) {
		loonggpu_winsys_vm_failure_record(ws, &failure);
		return LOONGGPU_ERROR_VM_DEAD;
	}
	if (attempt >= LOONGGPU_ADMISSION_RETRY_LIMIT)
		return LOONGGPU_ERROR_RETRY_EXHAUSTED;
	/* 1, 2, 4 ms: bounded, and short enough for an interactive bind. */
	delay.tv_sec = 0;
	delay.tv_nsec = (long)(1000000ull << attempt);
	while (nanosleep(&delay, &delay) && errno == EINTR)
		;
	return 0;
}

struct loonggpu_loss *loonggpu_winsys_loss_get(struct loonggpu_winsys *ws)
{
	atomic_fetch_add_explicit(&ws->loss->references, 1, memory_order_relaxed);
	return ws->loss;
}

void loonggpu_winsys_loss_put(struct loonggpu_loss *loss)
{
	if (loss && atomic_fetch_sub_explicit(&loss->references, 1,
					     memory_order_acq_rel) == 1)
		free(loss);
}

/* Metadata lock held. Publish every source of sticky error to job waiters,
 * without taking any job/service lock or changing their exact results. */
static void loonggpu_winsys_error_locked(struct loonggpu_winsys *ws, int error)
{
	if (!ws->error) {
		ws->error = error;
		atomic_store_explicit(&ws->loss->error, error, memory_order_release);
	}
	pthread_cond_broadcast(&ws->changed);
}

void loonggpu_winsys_set_error(struct loonggpu_winsys *ws, int error)
{
	pthread_mutex_lock(&ws->lock);
	loonggpu_winsys_error_locked(ws, error);
	pthread_mutex_unlock(&ws->lock);
}

struct loonggpu_submit *loonggpu_winsys_submit_context(struct loonggpu_winsys *ws)
{
	struct loonggpu_submit *submit;

	pthread_mutex_lock(&ws->lock);
	if (!ws->submit && !ws->error)
		ws->submit = loonggpu_submit_create(ws);
	submit = ws->submit;
	pthread_mutex_unlock(&ws->lock);
	return submit;
}

static int loonggpu_winsys_va_release(struct loonggpu_winsys *ws,
					    uint64_t va, uint64_t size, uint64_t token);
static int loonggpu_winsys_va_retire_locked(struct loonggpu_winsys *ws,
						  struct loonggpu_va *va);
static int loonggpu_winsys_bo_retire_locked(struct loonggpu_winsys *ws,
						  struct loonggpu_bo *bo);
static void loonggpu_winsys_bo_release_locked(struct loonggpu_winsys *ws,
						struct loonggpu_bo *bo);

/* The canonical mapping belongs to the BO, not any frontend wrapper. Called
 * only at final retirement, or after all consumers stopped for teardown. */
static void loonggpu_bo_unmap_final(struct loonggpu_bo *bo)
{
	if (bo->map) {
		munmap(bo->map, bo->size);
		bo->map = NULL;
	}
}

void loonggpu_winsys_destroy(struct loonggpu_winsys *ws)
{
	struct loonggpu_bo *bo, *next;

	if (!ws)
		return;
	pthread_mutex_lock(&ws->lock);
	ws->retire_stop = true;
	pthread_cond_broadcast(&ws->changed);
	pthread_mutex_unlock(&ws->lock);
	loonggpu_submit_destroy(ws->submit);
	pthread_join(ws->retire_thread, NULL);
	/* The caller has stopped all submitters/retirement consumers. Kernel
	 * VM/file teardown, not these host records, owns any outstanding DMA. */
	while (ws->resources) {
		struct loonggpu_resources *resources = ws->resources;

		ws->resources = resources->next;
		/* All submitters and consumers have stopped; no lock is needed. */
		loonggpu_resources_put_completions_locked(resources);
		free(resources);
	}

	/* Failed END consumes the caller's lease but retains exclusion/storage.
	 * All CPU clients are stopped at teardown.  Closing this FD is cleanup,
	 * not a claim that exporter cache maintenance or foreign DMA succeeded. */
	while (ws->failed_cpu_leases) {
		struct loonggpu_cpu_lease *lease = ws->failed_cpu_leases;
		ws->failed_cpu_leases = lease->next;
		if (lease->write)
			lease->bo->cpu_write_lease = false;
		else
			lease->bo->cpu_read_leases--;
		close(lease->dma_buf_fd);
		free(lease);
	}

	for (bo = ws->bos; bo; bo = next) {
		next = bo->next;
		loonggpu_bo_unmap_final(bo);
		if (!bo->sparse)
			loonggpu_drm_gem_close(ws->fd, bo->handle);
		free(bo);
	}

	loonggpu_drm_vm_destroy(ws->fd, ws->vm_id);
	close(ws->fd);
	while (ws->vas) {
		struct loonggpu_va *va = ws->vas;

		ws->vas = va->next;
		free(va);
	}
	pthread_cond_destroy(&ws->changed);
	pthread_mutex_destroy(&ws->lock);
	loonggpu_winsys_loss_put(ws->loss);
	free(ws);
}


/* True when no submission, CPU lease or retirement still owns @bo.  Read under
 * the winsys lock because submission owners mutate those counters there. */
bool loonggpu_winsys_bo_idle(struct loonggpu_bo *bo)
{
	bool idle;

	if (!bo || !bo->ws)
		return false;
	pthread_mutex_lock(&bo->ws->lock);
	idle = !bo->resource_references && !bo->retiring &&
	       !bo->cpu_read_leases && !bo->cpu_write_lease;
	pthread_mutex_unlock(&bo->ws->lock);
	return idle;
}

const struct loonggpu_drm_info *loonggpu_winsys_info(const struct loonggpu_winsys *ws)
{
	return &ws->info;
}

/* The UUIDs a Vulkan device reports identify the device and the driver build.
 * Both have to be stable across processes (applications keep pipeline caches
 * under them) and the labels must not collide, so each UUID is a hash of its
 * label over what the device is and what produced the driver.  PACKAGE_VERSION
 * changes with the build; the device half covers CU count, page size and the
 * queue bound the kernel reported. */
void
loonggpu_winsys_uuid(uint8_t out[16], const char *label,
                     const struct loonggpu_drm_info *info)
{
	struct mesa_blake3 hash;
	blake3_hash digest;

	assert(out && label);
	_mesa_blake3_init(&hash);
	_mesa_blake3_update(&hash, label, strlen(label));
	if (!strcmp(label, "loonggpu-device")) {
		assert(info);
		_mesa_blake3_update(&hash, &info->family, sizeof(info->family));
		_mesa_blake3_update(&hash, &info->chip_id, sizeof(info->chip_id));
		_mesa_blake3_update(&hash, &info->pci_location, sizeof(info->pci_location));
	} else {
		if (info && !strcmp(label, "loonggpu-pipeline-cache")) {
			const uint64_t target[] = {
				info->chip_id, info->core_gen, info->command_abi, info->shader_abi,
			};
			const uint32_t lco_profile[] = LCO_LG200_TARGET_INIT;
			_mesa_blake3_update(&hash, target, sizeof(target));
			_mesa_blake3_update(&hash, lco_profile, sizeof(lco_profile));
		}
		_mesa_blake3_update(&hash, PACKAGE_VERSION, sizeof(PACKAGE_VERSION) - 1);
		/* LCO is statically linked into the driver module. */
		disk_cache_get_function_identifier(loonggpu_winsys_uuid, &hash);
	}
	_mesa_blake3_final(&hash, digest);
	memcpy(out, digest, 16);
}

uint32_t loonggpu_winsys_vm(const struct loonggpu_winsys *ws)
{
	return ws->vm_id;
}

static uint64_t loonggpu_winsys_page(struct loonggpu_winsys *ws)
{
	return ws->info.gpu_page_size ? ws->info.gpu_page_size :
		LOONGGPU_DEFAULT_GPU_PAGE_SIZE;
}

static bool loonggpu_winsys_align(struct loonggpu_winsys *ws, uint64_t size,
				 uint64_t *range)
{
	uint64_t page = loonggpu_winsys_page(ws);

	if (!size || (page & (page - 1)) || size > UINT64_MAX - (page - 1))
		return false;
	*range = (size + page - 1) & ~(page - 1);
	return true;
}

struct loonggpu_bo *loonggpu_winsys_bo_create(struct loonggpu_winsys *ws,
					      uint64_t size, uint64_t flags)
{
	struct loonggpu_bo *bo;
	int ret;

	if (!ws || !size) {
		errno = EINVAL;
		return NULL;
	}
	ret = loonggpu_winsys_error(ws);
	if (ret) {
		errno = -ret;
		return NULL;
	}
	bo = calloc(1, sizeof(*bo));
	if (!bo) {
		errno = ENOMEM;
		return NULL;
	}

	/*
	 * The VM contract decides whether DEVICE_LOCAL can be honoured.  With
	 * client page tables (VA_CREATE reports va_gpu_base == 0, the kernel's
	 * per-VMID mode) a VRAM object is bindable, so the flag is passed through
	 * and the kernel either places the BO in VRAM or fails the allocation.
	 * The bring-up identity window (va_gpu_base != 0) only translates
	 * system/TT pages, so there the request is downgraded to system memory and
	 * logged once (debug builds).
	 */
	if (ws->va_gpu_base != 0 &&
	    (flags & DRM_LOONGGPU_GEM_CREATE_DEVICE_LOCAL)) {
		flags &= ~(uint64_t)DRM_LOONGGPU_GEM_CREATE_DEVICE_LOCAL;
		if (getenv("LOONGGPU_DEBUG"))
			fprintf(stderr,
				"loonggpu: real winsys: DEVICE_LOCAL falls back to system memory"
				" (identity VM cannot bind VRAM)\n");
	}

	/*
	 * A/B knob: the frozen reference allocates every client buffer in system
	 * memory (LOONG_BO_DOMAIN_GTT) and never binds VRAM; this driver asks for
	 * DEVICE_LOCAL everywhere.  Forcing the reference's placement makes the
	 * two comparable on the same kernel without a per-call-site change.
	 */
	if (getenv("LOONGVK_NO_DEVICE_LOCAL"))
		flags &= ~(uint64_t)DRM_LOONGGPU_GEM_CREATE_DEVICE_LOCAL;

	if (!loonggpu_winsys_align(ws, size, &bo->allocated_size)) {
		free(bo);
		errno = EINVAL;
		return NULL;
	}
	bo->heap = flags & (DRM_LOONGGPU_GEM_CREATE_DEVICE_LOCAL |
			    DRM_LOONGGPU_GEM_CREATE_SCANOUT) ?
		   LOONGGPU_HEAP_VRAM : LOONGGPU_HEAP_GTT;
	ret = loonggpu_drm_gem_create(ws->fd, size, flags, 0, 0, 0, &bo->handle);
	if (ret != 0) {
		free(bo);
		/* Separate backing allocation exhaustion from userspace metadata. */
		errno = ret == -ENOMEM ? ENOSPC : -ret;
		return NULL;
	}

	bo->ws = ws;
	bo->size = size;
	bo->references = 1;
	pthread_mutex_lock(&ws->lock);
	ret = ws->error;
	if (ret) {
		pthread_mutex_unlock(&ws->lock);
		/* No VA or DMA owner exists for this just-created handle. */
		loonggpu_drm_gem_close(ws->fd, bo->handle);
		free(bo);
		errno = -ret;
		return NULL;
	}
	ws->allocated[bo->heap] += bo->allocated_size;
	bo->next = ws->bos;
	ws->bos = bo;
	pthread_mutex_unlock(&ws->lock);

	return bo;
}

int loonggpu_winsys_bo_map(struct loonggpu_winsys *ws, struct loonggpu_bo *bo,
			   void **map)
{
	void *candidate = NULL;
	int ret;

	if (!ws || !bo || bo->ws != ws || !map)
		return -EINVAL;
	/* The caller holds a BO, resource or CPU-lease owner throughout this
	 * call. Publication is serialized; slow mmap never holds the metadata
	 * lock or prevents another BO from retiring. */
	pthread_mutex_lock(&ws->lock);
	if (bo->map) {
		*map = bo->map;
		pthread_mutex_unlock(&ws->lock);
		return 0;
	}
	pthread_mutex_unlock(&ws->lock);

	ret = loonggpu_drm_gem_mmap(ws->fd, bo->handle, bo->size,
				    PROT_READ | PROT_WRITE, &candidate);
	pthread_mutex_lock(&ws->lock);
	if (!bo->map && !ret) {
		bo->map = candidate;
		candidate = NULL;
	}
	/* Another caller may have succeeded while our mmap failed. Its published
	 * address is authoritative and cannot be unmapped by a frontend alias. */
	if (bo->map) {
		*map = bo->map;
		ret = 0;
	}
	pthread_mutex_unlock(&ws->lock);
	if (candidate)
		munmap(candidate, bo->size);
	return ret;
}

int loonggpu_winsys_bo_map_alias(struct loonggpu_winsys *ws,
				 struct loonggpu_bo *bo, uint64_t size,
				 void *address, void **map)
{
	if (!ws || !bo || bo->ws != ws || !size || size > bo->size ||
	    size > SIZE_MAX || !map)
		return -EINVAL;

	/* The caller owns this mapping separately from the canonical BO map. */
	return loonggpu_drm_gem_mmap_at(ws->fd, bo->handle, size,
				       PROT_READ | PROT_WRITE, address, map);
}

int loonggpu_winsys_bo_wait_cpu_idle(struct loonggpu_winsys *ws,
				     struct loonggpu_bo *bo, int64_t deadline)
{
	int ret = 0;

	pthread_mutex_lock(&ws->lock);
	while (!ws->error && (bo->cpu_read_leases || bo->cpu_write_lease) && !ret)
		ret = loonggpu_winsys_cond_wait(ws, 1, deadline);
	if (ws->error)
		ret = ws->error;
	pthread_mutex_unlock(&ws->lock);
	return ret;
}

int loonggpu_winsys_bo_wait_idle(struct loonggpu_winsys *ws,
				 struct loonggpu_bo *bo, uint64_t timeout_ns,
				 bool *busy)
{
	int64_t deadline;
	int ret = 0;

	if (!ws || !bo || bo->ws != ws || !busy)
		return -EINVAL;
	*busy = true;
	deadline = loonggpu_drm_timeout_to_abs(timeout_ns);
	pthread_mutex_lock(&ws->lock);
	while (!ret) {
		/* cond_wait drops the mutex. Revalidate before observing idle, even
		 * when the last local resource disappeared in the same wakeup. */
		if (bo->external_users)
			ret = -EOPNOTSUPP;
		else if (ws->error)
			ret = ws->error;
		else if (!bo->references || bo->retiring)
			ret = -EINVAL;
		if (ret || !bo->resource_references)
			break;
		ret = loonggpu_winsys_cond_wait(ws, timeout_ns, deadline);
	}
	if (!ret)
		*busy = false;
	pthread_mutex_unlock(&ws->lock);
	return ret;
}

/* Read-only CPU and EXEC access can coexist. Mapping changes and every
 * writer remain exclusive, including aliases with another VA. */
enum loonggpu_cpu_conflict {
	LOONGGPU_CPU_CONFLICT_BIND = 1u << 0,
	LOONGGPU_CPU_CONFLICT_DATA = 1u << 1,
};

static unsigned loonggpu_cpu_resource_conflict_locked(struct loonggpu_winsys *ws,
                                                      struct loonggpu_bo *bo,
                                                      bool write)
{
	unsigned conflict = 0;
	if (!bo->resource_references)
		return 0;
	for (struct loonggpu_resources *set = ws->resources; set; set = set->next) {
		for (uint32_t i = 0; i < set->count; i++) {
			struct loonggpu_resource_entry *entry = &set->views[i];
			if (entry->bo != bo)
				continue;
			if (entry->binding)
				conflict |= LOONGGPU_CPU_CONFLICT_BIND;
			else if (write || (entry->access & LOONGGPU_RESOURCE_ACCESS_WRITE))
				conflict |= LOONGGPU_CPU_CONFLICT_DATA;
		}
	}
	return conflict;
}

/* START can wait for implicit reservation fences inside the exporter/kernel.
 * Explicit external users must already be synchronized by the caller. */
static int loonggpu_cpu_dmabuf_sync(struct loonggpu_cpu_lease *lease, bool end)
{
	struct dma_buf_sync sync = {
		.flags = lease->sync_flags | (end ? DMA_BUF_SYNC_END : DMA_BUF_SYNC_START),
	};
	int ret;
	do {
		ret = ioctl(lease->dma_buf_fd, DMA_BUF_IOCTL_SYNC, &sync);
	} while (ret < 0 && (errno == EINTR || errno == EAGAIN));
	return ret < 0 ? -errno : 0;
}

int loonggpu_winsys_bo_cpu_access_begin(struct loonggpu_winsys *ws,
					 struct loonggpu_bo *bo, uint64_t offset,
					 uint64_t size, unsigned access,
					 uint64_t timeout_ns,
					 struct loonggpu_cpu_lease **out)
{
	struct loonggpu_cpu_lease *lease;
	unsigned rw = access & (LOONGGPU_CPU_ACCESS_READ |
				       LOONGGPU_CPU_ACCESS_WRITE);
	bool unsynchronized = access & LOONGGPU_CPU_ACCESS_UNSYNCHRONIZED;
	bool write = access & LOONGGPU_CPU_ACCESS_WRITE;
	int64_t deadline;
	int ret = 0;

	if (out)
		*out = NULL;
	if (!ws || !bo || bo->ws != ws || !out || !rw ||
	    (access & ~(LOONGGPU_CPU_ACCESS_READ |
				LOONGGPU_CPU_ACCESS_WRITE |
				LOONGGPU_CPU_ACCESS_UNSYNCHRONIZED |
				LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC)) || !size ||
	    offset > bo->size || size > bo->size - offset)
		return -EINVAL;
	lease = calloc(1, sizeof(*lease));
	if (!lease)
		return -ENOMEM;
	lease->dma_buf_fd = -1;
	deadline = loonggpu_drm_timeout_to_abs(timeout_ns);
	pthread_mutex_lock(&ws->lock);
	if (bo->external_users && !(access & LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC))
		ret = -EOPNOTSUPP;
	else if (ws->error)
		ret = ws->error;
	else if (!bo->references || bo->retiring)
		ret = -EINVAL;
	while (!ret) {
		unsigned conflict = loonggpu_cpu_resource_conflict_locked(ws, bo, write);
		if (bo->cpu_write_lease || (write && bo->cpu_read_leases))
			conflict |= LOONGGPU_CPU_CONFLICT_DATA;
		if (!conflict)
			break;
		/* Export/import broadcasts sharing changes even while local jobs
		 * stay pending. Do not wait for them to finish before refusing a
		 * lease which no longer has the required external contract. */
		if (bo->external_users && !(access & LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC)) {
			ret = -EOPNOTSUPP;
			break;
		}
		/* UNSYNCHRONIZED declines data-hazard waiting, but still needs
		 * mapping metadata to retire. In particular, a fresh uploader BO
		 * can have only its initial MAP in flight. Keep binding exclusion
		 * and the caller's deadline; do not turn this into bind_sync. */
		if (unsynchronized && (conflict & LOONGGPU_CPU_CONFLICT_DATA)) {
			ret = -EBUSY;
			break;
		}
		if (ws->error) {
			ret = ws->error;
			break;
		}
		ret = loonggpu_winsys_cond_wait(ws, timeout_ns, deadline);
	}
	/* Export may have made the BO external while the local wait dropped the
	 * mutex. Revalidate both the external contract and sticky error. */
	if (!ret && ws->error)
		ret = ws->error;
	if (!ret && bo->external_users && !(access & LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC))
		ret = -EOPNOTSUPP;
	if (!ret) {
		if (write) {
			if (bo->cpu_write_lease || bo->cpu_read_leases)
				ret = -EBUSY;
			else
				bo->cpu_write_lease = true;
		} else if (bo->cpu_write_lease) {
			ret = -EBUSY;
		} else if (bo->cpu_read_leases == UINT_MAX) {
			ret = -EOVERFLOW;
		} else {
			bo->cpu_read_leases++;
		}
	}
	if (!ret) {
		lease->bo = bo;
		lease->offset = offset;
		lease->size = size;
		lease->write = write;
		if (bo->external_users)
			lease->sync_flags = ((rw & LOONGGPU_CPU_ACCESS_READ) ? DMA_BUF_SYNC_READ : 0) |
				((rw & LOONGGPU_CPU_ACCESS_WRITE) ? DMA_BUF_SYNC_WRITE : 0);
	}
	pthread_mutex_unlock(&ws->lock);
	if (ret) {
		free(lease);
		return ret;
	}
	/* Local exclusion and BO lifetime are already held, but the metadata
	 * mutex never crosses an exporter callback or reservation wait. */
	if (lease->sync_flags) {
		if (drmPrimeHandleToFD(ws->fd, bo->handle, DRM_CLOEXEC | DRM_RDWR,
				     &lease->dma_buf_fd)) {
			ret = -errno;
			lease->dma_buf_fd = -1;
		} else {
			ret = loonggpu_cpu_dmabuf_sync(lease, false);
			if (ret) {
				close(lease->dma_buf_fd);
				lease->dma_buf_fd = -1;
			}
		}
	}
	if (!ret)
		ret = loonggpu_winsys_error(ws);
	if (ret) {
		/* If START succeeded but device loss followed, pair it with END.
		 * END failure retains the lease in quarantine. */
		loonggpu_winsys_bo_cpu_access_end(lease);
		return ret;
	}
	__sync_synchronize();
	*out = lease;
	return 0;
}

int loonggpu_winsys_bo_cpu_access_end(struct loonggpu_cpu_lease *lease)
{
	struct loonggpu_bo *bo;
	struct loonggpu_winsys *ws;
	int ret = 0;

	if (!lease || !lease->bo)
		return -EINVAL;
	bo = lease->bo;
	ws = bo->ws;
	/* Publish CPU writes before a new capture can observe the released lease. */
	__sync_synchronize();
	if (lease->dma_buf_fd >= 0) {
		ret = loonggpu_cpu_dmabuf_sync(lease, true);
		if (ret) {
			pthread_mutex_lock(&ws->lock);
			loonggpu_winsys_error_locked(ws, ret);
			lease->next = ws->failed_cpu_leases;
			ws->failed_cpu_leases = lease;
			pthread_cond_broadcast(&ws->changed);
			pthread_mutex_unlock(&ws->lock);
			return ret;
		}
		close(lease->dma_buf_fd);
	}
	pthread_mutex_lock(&ws->lock);
	if (lease->write) {
		if (!bo->cpu_write_lease)
			ret = -EINVAL;
		else
			bo->cpu_write_lease = false;
	} else {
		if (!bo->cpu_read_leases)
			ret = -EINVAL;
		else
			bo->cpu_read_leases--;
	}
	if (!ret) {
		pthread_cond_broadcast(&ws->changed);
		if (!bo->references && !bo->cpu_read_leases &&
		    !bo->cpu_write_lease)
			loonggpu_winsys_bo_release_locked(ws, bo);
	}
	pthread_mutex_unlock(&ws->lock);
	free(lease);
	return ret;
}

/* The retiring marker is already published. Only its owner enters here. */
static int loonggpu_winsys_bo_finish_locked(struct loonggpu_winsys *ws,
                                           struct loonggpu_bo *bo)
{
	struct loonggpu_bo **link;
	struct loonggpu_va *va;
	int ret;

	/* No caller remains. On failed retirement the winsys retains the BO. */
	for (;;) {
		for (va = ws->vas; va && va->bo != bo; va = va->next)
			;
		if (!va)
			break;
		ret = loonggpu_winsys_va_retire_locked(ws, va);
		if (ret) {
			bo->retire_error = ret;
			pthread_cond_broadcast(&ws->changed);
			return ret;
		}
	}
	loonggpu_bo_unmap_final(bo);
	/* Keep the object and its retiring marker if the final GEM close fails;
	 * losing the handle would make later VM teardown unable to account for it. */
	ret = bo->sparse ? 0 : loonggpu_drm_gem_close(ws->fd, bo->handle);
	if (ret) {
		loonggpu_winsys_error_locked(ws, ret);
		return ret;
	}
	for (link = &ws->bos; *link; link = &(*link)->next) {
		if (*link == bo) {
			ws->allocated[bo->heap] -= bo->allocated_size;
			*link = bo->next;
			break;
		}
	}
	pthread_cond_broadcast(&ws->changed);
	free(bo);
	return 0;
}

static bool loonggpu_winsys_bo_can_retire_locked(struct loonggpu_winsys *ws,
                                                struct loonggpu_bo *bo)
{
	if (bo->references || bo->resource_references || bo->cpu_read_leases ||
	    bo->cpu_write_lease || bo->retiring)
		return false;
	for (struct loonggpu_va *va = ws->vas; va; va = va->next)
		if (va->bo == bo && va->busy)
			return false;
	return true;
}

/* Successful resource-set retirement returns its exact final UNMAP result
 * from the reaper. Pre-admission rollback uses the idle worker instead.
 * The completion observer never enters this potentially blocking path. */
static int loonggpu_winsys_bo_retire_locked(struct loonggpu_winsys *ws,
                                          struct loonggpu_bo *bo)
{
	if (!loonggpu_winsys_bo_can_retire_locked(ws, bo))
		return 0;
	bo->retiring = true;
	return loonggpu_winsys_bo_finish_locked(ws, bo);
}

static void loonggpu_winsys_retire_enqueue_locked(struct loonggpu_winsys *ws,
                                                  struct loonggpu_retirement *work)
{
	work->next = NULL;
	*ws->retire_tail = work;
	ws->retire_tail = &work->next;
	ws->retire_pending = true;
	pthread_cond_broadcast(&ws->changed);
}

static void loonggpu_winsys_bo_release_locked(struct loonggpu_winsys *ws,
                                             struct loonggpu_bo *bo)
{
	if (!loonggpu_winsys_bo_can_retire_locked(ws, bo))
		return;
	/* Claim ownership now: PRIME import cannot revive a queued final put. */
	bo->retiring = true;
	bool needs_unmap = false;
	for (struct loonggpu_va *va = ws->vas; va; va = va->next)
		if (va->bo == bo && !va->unmapped) {
			needs_unmap = true;
			break;
		}
	if (!needs_unmap) {
		loonggpu_winsys_bo_finish_locked(ws, bo);
		return;
	}
	bo->retirement.bo = bo;
	loonggpu_winsys_retire_enqueue_locked(ws, &bo->retirement);
}

static void *loonggpu_winsys_retire_idle(void *arg)
{
	struct loonggpu_winsys *ws = arg;
	pthread_mutex_lock(&ws->lock);
	for (;;) {
		while (!ws->retire_pending && !ws->retire_stop)
			pthread_cond_wait(&ws->changed, &ws->lock);
		if (ws->retire_stop)
			break;
		struct loonggpu_retirement *work = ws->retire_head;
		if (work) {
			ws->retire_head = work->next;
			if (!ws->retire_head)
				ws->retire_tail = &ws->retire_head;
			if (work->bo) {
				loonggpu_winsys_bo_finish_locked(ws, work->bo);
			} else {
				struct loonggpu_va *va = work->va;
				struct loonggpu_bo *bo = va->bo;
				va->busy = false;
				if (!loonggpu_winsys_va_retire_locked(ws, va) && bo)
					loonggpu_winsys_bo_retire_locked(ws, bo);
			}
			continue;
		}
		ws->retire_pending = false;
		pthread_cond_broadcast(&ws->changed);
	}
	pthread_mutex_unlock(&ws->lock);
	return NULL;
}

void loonggpu_winsys_bo_destroy(struct loonggpu_winsys *ws, struct loonggpu_bo *bo)
{
	if (!bo)
		return;
	pthread_mutex_lock(&ws->lock);
	if (bo->references && !--bo->references)
		loonggpu_winsys_bo_release_locked(ws, bo);
	pthread_mutex_unlock(&ws->lock);
}

int loonggpu_winsys_bo_export(struct loonggpu_winsys *ws, struct loonggpu_bo *bo,
			      int *fd)
{
	int prime_fd = -1;

	if (!ws || !bo || !fd)
		return -EINVAL;
	/*
	 * Returns a new dma-buf file descriptor that the caller owns and must
	 * close().  The BO and its GEM handle stay with the winsys.
	 */
	if (drmPrimeHandleToFD(ws->fd, bo->handle, DRM_CLOEXEC | DRM_RDWR,
			       &prime_fd) != 0)
		return -errno;
	pthread_mutex_lock(&ws->lock);
	if (bo->cpu_read_leases || bo->cpu_write_lease) {
		pthread_mutex_unlock(&ws->lock);
		close(prime_fd);
		return -EBUSY;
	}
	bo->external_users = true;
	pthread_cond_broadcast(&ws->changed);
	pthread_mutex_unlock(&ws->lock);

	*fd = prime_fd;

	return 0;
}

/*
 * Import a dma-buf fd as a new BO of @ws.  The fd is not consumed: the caller
 * keeps ownership and closes it after the import returns.  The GEM handle the
 * import creates belongs to the winsys BO and is closed by
 * loonggpu_winsys_bo_destroy() / loonggpu_winsys_destroy().
 *
 * @size is the exact exporter object size, not the Vulkan allocation size.
 * Frontends may obtain it from dma-buf fstat metadata.  NULL sets errno;
 * existing canonical handles are never closed on an alias admission failure.
 */
static struct loonggpu_bo *loonggpu_bo_import(struct loonggpu_winsys *ws, int fd,
                                              uint64_t size, bool wait_retirement)
{
	struct loonggpu_bo *bo;
	uint32_t handle;

	if (!ws || fd < 0 || !size) {
		errno = EINVAL;
		return NULL;
	}
	int error = loonggpu_winsys_error(ws);
	if (error) {
		errno = -error;
		return NULL;
	}
	bo = calloc(1, sizeof(*bo));
	if (!bo) {
		errno = ENOMEM;
		return NULL;
	}
	pthread_mutex_lock(&ws->lock);
retry:
	if (ws->error) {
		error = -ws->error;
		goto fail;
	}
	if (drmPrimeFDToHandle(ws->fd, fd, &handle) != 0) {
		error = errno;
		goto fail;
	}
	/* PRIME import can return an existing handle; GEM_CLOSE is not refcounted. */
	for (struct loonggpu_bo *old = ws->bos; old; old = old->next) {
		if (old->handle == handle) {
			/* A wrapper cannot silently change the object-size contract.  The
			 * size is supplied by the exporter and is required for every
			 * VM_BIND range check; accepting a different value here would let
			 * a frontend describe the same GEM object inconsistently. */
			if (old->size != size) {
				error = EINVAL;
				goto fail;
			}
			/* The FD still owns the object. A pending VA release or GPU
			 * reference keeps the wrapper live until final close is claimed.
			 * Once claimed, wait for close and resolve the FD again: the
			 * kernel can assign a different GEM handle after that close. */
			if (old->retiring && wait_retirement) {
				if (old->retire_error) {
					error = -old->retire_error;
					goto fail;
				}
				pthread_cond_wait(&ws->changed, &ws->lock);
				goto retry;
			}
			if (!old->references && !wait_retirement) {
				error = ENOENT;
				goto fail;
			}
			if (old->cpu_read_leases || old->cpu_write_lease) {
				error = EBUSY;
				goto fail;
			}
			if (old->references == UINT32_MAX) {
				error = EOVERFLOW;
				goto fail;
			}
			old->references++;
			old->external_users = true;
			pthread_cond_broadcast(&ws->changed);
			pthread_mutex_unlock(&ws->lock);
			free(bo);
			return old;
		}
	}
	bo->handle = handle;
	bo->ws = ws;
	bo->size = size;
	bo->references = 1;
	bo->external_users = true;
	bo->next = ws->bos;
	ws->bos = bo;
	pthread_mutex_unlock(&ws->lock);

	return bo;

fail:
	pthread_mutex_unlock(&ws->lock);
	free(bo);
	errno = error;
	return NULL;
}

struct loonggpu_bo *loonggpu_winsys_bo_import(struct loonggpu_winsys *ws, int fd,
                                              uint64_t size)
{
	return loonggpu_bo_import(ws, fd, size, false);
}

struct loonggpu_bo *loonggpu_winsys_bo_import_memory(struct loonggpu_winsys *ws,
                                                     int fd, uint64_t size)
{
	return loonggpu_bo_import(ws, fd, size, true);
}

struct loonggpu_bo *loonggpu_winsys_bo_import_handle(struct loonggpu_winsys *ws,
						     uint32_t handle,
						     uint64_t size)
{
	int fd;
	struct loonggpu_bo *bo;

	if (!ws || !handle || !size)
		return NULL;
	if (drmPrimeHandleToFD(ws->fd, handle, DRM_CLOEXEC | DRM_RDWR, &fd))
		return NULL;
	bo = loonggpu_winsys_bo_import(ws, fd, size);
	close(fd);
	return bo;
}

int loonggpu_winsys_queue_create(struct loonggpu_winsys *ws, uint32_t type,
				 uint32_t priority, uint32_t *queue_id)
{
	return loonggpu_drm_queue_create(ws->fd, ws->vm_id, type, priority,
					 queue_id);
}

int loonggpu_winsys_queue_destroy(struct loonggpu_winsys *ws, uint32_t queue_id)
{
	return loonggpu_drm_queue_destroy(ws->fd, queue_id);
}

int loonggpu_winsys_syncobj_create(struct loonggpu_winsys *ws, uint32_t *handle)
{
	return loonggpu_drm_syncobj_create(ws->fd, handle);
}

void loonggpu_winsys_syncobj_destroy(struct loonggpu_winsys *ws, uint32_t handle)
{
	loonggpu_drm_syncobj_destroy(ws->fd, handle);
}

int loonggpu_winsys_syncobj_wait(struct loonggpu_winsys *ws, uint32_t handle,
				 uint64_t timeout_nsec)
{
	return loonggpu_drm_syncobj_wait(ws->fd, handle, timeout_nsec, true);
}

static void
loonggpu_winsys_va_trace(const char *op, uint64_t va, uint64_t size)
{
	const char *path = getenv("LOONGGPU_VA_TRACE");
	FILE *file;

	if (!path)
		return;

	file = fopen(path, "a");
	if (!file)
		return;
	fprintf(file, "va %s 0x%llx 0x%llx\n", op, (unsigned long long)va,
		(unsigned long long)size);
	fclose(file);
}

static uint64_t
loonggpu_winsys_va_alloc_range(struct loonggpu_winsys *ws, uint64_t size,
                               uint64_t alignment, uint64_t min_address)
{
	struct loonggpu_va **link, *record;
	uint64_t range, addr;
	uint64_t page = ws ? loonggpu_winsys_page(ws) : 0;
	int error = ENOSPC;

	if (!ws || !loonggpu_winsys_align(ws, size, &range) ||
	    !alignment || (alignment & (alignment - 1)) ||
	    alignment < page || alignment % page) {
		errno = EINVAL;
		return UINT64_MAX;
	}
	record = calloc(1, sizeof(*record));
	if (!record) {
		errno = ENOMEM;
		return UINT64_MAX;
	}
	pthread_mutex_lock(&ws->lock);
	if (ws->error) {
		error = -ws->error;
		goto fail;
	}
	if (ws->next_va_token == UINT64_MAX) {
		error = EOVERFLOW;
		goto fail;
	}
	uint64_t min_va = min_address > ws->va_gpu_base ?
		min_address - ws->va_gpu_base : 0;
	min_va = MAX2(ws->va_start, min_va);
	if (min_va > UINT64_MAX - (alignment - 1))
		goto fail;
	addr = (min_va + alignment - 1) & ~(alignment - 1);
	/* First fit over occupied intervals; arbitrary-order free needs no metadata. */
	for (link = &ws->vas; *link; link = &(*link)->next) {
		if (addr <= (*link)->addr && range <= (*link)->addr - addr)
			break;
		if ((*link)->addr > UINT64_MAX - (*link)->range)
			goto fail;
		uint64_t end = (*link)->addr + (*link)->range;
		/* Fixed reservations may be below the automatic allocation floor. */
		if (end <= addr)
			continue;
		if (end > UINT64_MAX - (alignment - 1))
			goto fail;
		addr = (end + alignment - 1) & ~(alignment - 1);
	}
	if (addr > ws->va_size || range > ws->va_size - addr)
		goto fail;
	*record = (struct loonggpu_va){
		.next = *link, .addr = addr, .size = size, .range = range,
		.token = ++ws->next_va_token,
	};
	*link = record;
	loonggpu_winsys_va_trace("alloc", addr, size);
	pthread_mutex_unlock(&ws->lock);
	return addr;
fail:
	pthread_mutex_unlock(&ws->lock);
	free(record);
	errno = error;
	return UINT64_MAX;
}

uint64_t loonggpu_winsys_va_alloc_aligned(struct loonggpu_winsys *ws,
                                          uint64_t size, uint64_t alignment)
{
	return loonggpu_winsys_va_alloc_range(ws, size, alignment, 0);
}

uint64_t loonggpu_winsys_va_alloc_shader_address(struct loonggpu_winsys *ws,
                                                 uint64_t size)
{
	/* LOONGGPU_DELTA: LG200 GPIPE flat vector memory accesses did not
	 * complete correctly when the address high word was zero. Keep
	 * shader-visible buffer addresses above that range on both pipes.
	 */
	return loonggpu_winsys_va_alloc_range(ws, size,
	                                     ws ? loonggpu_winsys_page(ws) : 0,
	                                     UINT64_C(1) << 32);
}

uint64_t loonggpu_winsys_va_alloc(struct loonggpu_winsys *ws, uint64_t size)
{
	if (!ws) {
		errno = EINVAL;
		return UINT64_MAX;
	}
	return loonggpu_winsys_va_alloc_aligned(ws, size,
		loonggpu_winsys_page(ws));
}

static uint64_t
loonggpu_va_alloc_fixed(struct loonggpu_winsys *ws, uint64_t size,
                        uint64_t alignment, uint64_t address, bool replay)
{
	struct loonggpu_va **link, *record;
	uint64_t range;
	uint64_t page = ws ? loonggpu_winsys_page(ws) : 0;
	int error = ENOSPC;

	if (!ws || !loonggpu_winsys_align(ws, size, &range) ||
	    !alignment || (alignment & (alignment - 1)) || alignment < page ||
	    alignment % page || address % alignment ||
	    address > ws->va_size || range > ws->va_size - address ||
	    address > UINT64_MAX - range) {
		errno = EINVAL;
		return UINT64_MAX;
	}
	record = calloc(1, sizeof(*record));
	if (!record) {
		errno = ENOMEM;
		return UINT64_MAX;
	}

	/* A just-destroyed buffer's final UNMAP may be running on the idle
	 * worker. Give it the same bounded completion window as VM_BIND. */
	const uint64_t timeout = UINT64_C(30000000000);
	int64_t deadline = replay ? loonggpu_drm_timeout_to_abs(timeout) : 0;
	pthread_mutex_lock(&ws->lock);
retry:
	if (ws->error) {
		error = -ws->error;
		goto fail;
	}
	if (ws->next_va_token == UINT64_MAX) {
		error = EOVERFLOW;
		goto fail;
	}
	for (link = &ws->vas; *link; link = &(*link)->next) {
		struct loonggpu_va *current = *link;
		if (current->addr >= address + range)
			break;
		if (current->addr + current->range <= address)
			continue;
		if (replay && current->release_requested && !current->retire_error &&
		    !loonggpu_winsys_cond_wait(ws, timeout, deadline))
			goto retry;
		goto fail;
	}
	*record = (struct loonggpu_va){
		.next = *link, .addr = address, .size = size, .range = range,
		.token = ++ws->next_va_token,
	};
	*link = record;
	loonggpu_winsys_va_trace("alloc-fixed", address, size);
	pthread_mutex_unlock(&ws->lock);
	return address;
fail:
	pthread_mutex_unlock(&ws->lock);
	free(record);
	errno = error;
	return UINT64_MAX;
}

uint64_t loonggpu_winsys_va_alloc_fixed(struct loonggpu_winsys *ws,
                                        uint64_t size, uint64_t alignment,
                                        uint64_t address)
{
	return loonggpu_va_alloc_fixed(ws, size, alignment, address, false);
}

/* Buffer capture addresses are GPU addresses. Prefer the upper half of the
 * VM during capture so unrelated allocations on the replay device are
 * unlikely to occupy the requested ranges. */
uint64_t
loonggpu_winsys_va_alloc_replay(struct loonggpu_winsys *ws, uint64_t size,
                                uint64_t address)
{
	if (address) {
		if (address < ws->va_gpu_base || address < (UINT64_C(1) << 32)) {
			errno = EINVAL;
			return UINT64_MAX;
		}
		return loonggpu_va_alloc_fixed(ws, size, loonggpu_winsys_page(ws),
		                               address - ws->va_gpu_base, true);
	}

	uint64_t floor = MAX2(ws->va_gpu_base + ws->va_size / 2, UINT64_C(1) << 32);
	uint64_t va = loonggpu_winsys_va_alloc_range(ws, size, loonggpu_winsys_page(ws), floor);
	if (va == UINT64_MAX && errno == ENOSPC)
		va = loonggpu_winsys_va_alloc_shader_address(ws, size);
	return va;
}

/* Request-level VM_BIND flags.  Asynchronous admission is a per-request choice
 * that the device query must advertise at the same time: the kernel rejects the
 * flag with -EINVAL while its async_bind module parameter is off, so this is a
 * capability gate, not a preference.  With the bit clear the request keeps the
 * synchronous contract - the ioctl returns after the PTE installation and the
 * invalidate have been reached. */
static uint32_t loonggpu_winsys_bind_flags(const struct loonggpu_winsys *ws,
					  bool request_async)
{
	return request_async && (ws->info.features & DRM_LOONGGPU_FEATURE_ASYNC_BIND) ?
		DRM_LOONGGPU_VM_BIND_ASYNC : 0;
}

/* The legacy ABI carries bare syncobj handles: no timeline point, no flags. */
static bool loonggpu_sync_legacy_compatible(const struct drm_loonggpu_sync *syncs,
                                            uint32_t count)
{
	for (uint32_t i = 0; i < count; i++)
		if (syncs[i].flags || syncs[i].point)
			return false;
	return true;
}

int loonggpu_winsys_vm_bind(struct loonggpu_winsys *ws, bool request_async,
                            const struct drm_loonggpu_vm_bind_op *ops, uint32_t op_count,
                            const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                            const struct drm_loonggpu_sync *outputs, uint32_t out_count)
{
	uint32_t in_handles[16], out_handles[16];
	uint32_t flags = loonggpu_winsys_bind_flags(ws, request_async);

	if (ws->info.features & DRM_LOONGGPU_FEATURE_TIMELINE_SYNCS)
		return loonggpu_drm_vm_bind_syncs(ws->fd, ws->vm_id, flags, ops, op_count,
						 inputs, in_count, outputs, out_count);
	/* Legacy handle arrays express no timeline and the kernel bounds each side
	 * to 16 entries.  Nothing that reaches this branch needs either today, so
	 * refuse the shape instead of dropping a dependency silently. */
	if (in_count > ARRAY_SIZE(in_handles) ||
	    out_count > ARRAY_SIZE(out_handles) ||
	    (in_count && !inputs) || (out_count && !outputs) ||
	    !loonggpu_sync_legacy_compatible(inputs, in_count) ||
	    !loonggpu_sync_legacy_compatible(outputs, out_count))
		return -EOPNOTSUPP;
	for (uint32_t i = 0; i < in_count; i++)
		in_handles[i] = inputs[i].handle;
	for (uint32_t i = 0; i < out_count; i++)
		out_handles[i] = outputs[i].handle;
	return loonggpu_drm_vm_bind(ws->fd, ws->vm_id, flags, ops, op_count,
				    in_handles, in_count, out_handles, out_count);
}

/* No winsys metadata lock is held while a kernel fence may wait on a producer. */
static int loonggpu_winsys_bind_complete(struct loonggpu_winsys *ws,
				 const struct drm_loonggpu_vm_bind_op *op,
				 bool *submitted, uint32_t *pending)
{
	/* Cover the kernel's B' owner budget with separate observation slices.
	 * A slice expiring says nothing about the fence's terminal status. */
	const uint64_t wait_slice_ns = 5000000000ull;
	const unsigned wait_slices = 6;
	enum loonggpu_error_channel channel = LOONGGPU_ERROR_ADMISSION_CHANNEL;
	uint32_t done = pending ? *pending : 0;
	bool terminal = false;
	int ret = 0;

	*submitted = !!done;
	if (!done) {
		ret = loonggpu_drm_syncobj_create(ws->fd, &done);
		if (ret)
			return loonggpu_winsys_error_status(ws, ret, channel);
		struct drm_loonggpu_sync output = {.handle = done};

		/* Final VA retirement uses synchronous UNMAP. Managed bind batches
		 * can still request asynchronous admission and export dependencies. */
		bool request_async = op->op != DRM_LOONGGPU_VM_BIND_OP_UNMAP;

		ret = loonggpu_winsys_vm_bind(ws, request_async, op, 1, NULL, 0,
					    &output, 1);
		/* Legacy synchronous failure may follow installation. */
		*submitted = ret == -EIO || ret == -ENODEV ||
			     ret == -ETIMEDOUT || ret == -ENOENT;
	}
	if (!ret) {
		*submitted = true;
		channel = LOONGGPU_ERROR_COMPLETION_CHANNEL;
		for (unsigned i = 0; i < wait_slices; i++) {
			ret = loonggpu_drm_syncobj_wait_checked(ws->fd, done,
							       wait_slice_ns, &terminal);
			if (ret != -ETIME || terminal)
				break;
		}
		if (!terminal && pending) {
			/* Retain the exact accepted output across observations. */
			*pending = done;
			return loonggpu_winsys_error_status(ws, ret, channel);
		}
	}
	if (pending)
		*pending = 0;
	loonggpu_drm_syncobj_destroy(ws->fd, done);
	return loonggpu_winsys_error_status(ws, ret, channel);
}

/* Caller owns the lock and a live VA record. No lock crosses the fence wait. */
static int loonggpu_winsys_va_retire_locked(struct loonggpu_winsys *ws,
					  struct loonggpu_va *va)
{
	struct loonggpu_va **link;
	bool submitted;
	int ret;

	if (va->references || va->busy)
		return -EBUSY;
	if (va->bo && !va->unmapped) {
		struct drm_loonggpu_vm_bind_op op = {
			.op = DRM_LOONGGPU_VM_BIND_OP_UNMAP,
			.addr = va->addr, .range = va->range,
		};

		if (ws->error)
			return ws->error;
		if (va->retire_error)
			return va->retire_error;
		uint32_t pending = va->retire_syncobj;

		va->busy = true;
		pthread_mutex_unlock(&ws->lock);
		ret = loonggpu_winsys_bind_complete(ws, &op, &submitted, &pending);
		pthread_mutex_lock(&ws->lock);
		va->busy = false;
		va->retire_syncobj = pending;
		if (ret) {
			if (submitted && !pending)
				va->retire_error = ret;
			return ret;
		}
	}
	for (link = &ws->vas; *link != va; link = &(*link)->next)
		;
	if (va->retire_syncobj)
		loonggpu_drm_syncobj_destroy(ws->fd, va->retire_syncobj);
	*link = va->next;
	for (unsigned i = 0; i < ARRAY_SIZE(ws->address_cache); i++)
		if (ws->address_cache[i] == va)
			ws->address_cache[i] = NULL;
	loonggpu_winsys_va_trace("free", va->addr, va->size);
	pthread_cond_broadcast(&ws->changed);
	free(va);
	return 0;
}

/* Release an abandoned VA without waiting for its final UNMAP. The caller
 * still owns any BO pointer it needs after this helper through its lock/ref. */
static int loonggpu_winsys_va_release_locked(struct loonggpu_winsys *ws,
                                            struct loonggpu_va *va)
{
	if (va->references || va->busy || (va->bo && va->bo->retiring))
		return 0;
	/* A VA-only reservation never submitted to VM_BIND has nothing to
	 * unmap. Retire it now so probing large memory requirements cannot
	 * exhaust VA faster than the worker drains empty unmaps. */
	if (va->bo && va->bo->sparse && !va->bo->sparse_bound)
		va->unmapped = true;
	if (va->bo && !va->unmapped) {
		va->busy = true;
		va->retirement.va = va;
		loonggpu_winsys_retire_enqueue_locked(ws, &va->retirement);
		return 0;
	}
	return loonggpu_winsys_va_retire_locked(ws, va);
}

static int loonggpu_winsys_va_release(struct loonggpu_winsys *ws,
				    uint64_t addr, uint64_t size, uint64_t token)
{
	struct loonggpu_va *va;
	int ret = 0;

	pthread_mutex_lock(&ws->lock);
	for (va = ws->vas; va && va->addr != addr; va = va->next)
		;
	if (!va || (token && va->token != token))
		goto out;
	if (va->size != size) {
		ret = -EINVAL;
		goto out;
	}
	va->release_requested = true;
	struct loonggpu_bo *bo = va->bo;
	ret = loonggpu_winsys_va_release_locked(ws, va);
	if (!ret && bo)
		loonggpu_winsys_bo_release_locked(ws, bo);
out:
	pthread_mutex_unlock(&ws->lock);
	return ret;
}

void loonggpu_winsys_va_free(struct loonggpu_winsys *ws, uint64_t va, uint64_t size)
{
	loonggpu_winsys_va_release(ws, va, size, 0);
}

uint64_t loonggpu_winsys_va_token(struct loonggpu_winsys *ws, uint64_t addr)
{
	struct loonggpu_va *va;
	uint64_t token;

	pthread_mutex_lock(&ws->lock);
	for (va = ws->vas; va && va->addr != addr; va = va->next)
		;
	token = va ? va->token : 0;
	pthread_mutex_unlock(&ws->lock);
	return token;
}

void loonggpu_winsys_va_free_token(struct loonggpu_winsys *ws, uint64_t va,
				 uint64_t size, uint64_t token)
{
	if (token)
		loonggpu_winsys_va_release(ws, va, size, token);
}

static int loonggpu_resource_view_compare(const void *a, const void *b)
{
	const struct loonggpu_resource_view *left = a, *right = b;

	if (left->va != right->va)
		return left->va < right->va ? -1 : 1;
	if (left->token != right->token)
		return left->token < right->token ? -1 : 1;
	if (left->offset != right->offset)
		return left->offset < right->offset ? -1 : 1;
	if (left->size != right->size)
		return left->size < right->size ? -1 : 1;
	return 0;
}

static uint32_t loonggpu_resource_access(uint32_t access)
{
	return access ? access :
		(LOONGGPU_RESOURCE_ACCESS_READ | LOONGGPU_RESOURCE_ACCESS_WRITE);
}

/* Byte span a view covers inside its resource; size 0 means the whole one. */
static void loonggpu_resource_span(const struct loonggpu_resource_view *view,
				   const struct loonggpu_bo *bo,
				   uint64_t *start, uint64_t *end)
{
	uint64_t size = bo ? bo->size : 0;
	uint64_t offset = view->offset;
	uint64_t length = view->size;

	/* An unknown resource size with an explicit length cannot be clamped. */
	if (size && offset > size)
		offset = size;
	if (length && size && length > size - offset)
		length = size - offset;
	*start = offset;
	if (length)
		*end = length > UINT64_MAX - offset ? UINT64_MAX : offset + length;
	else
		*end = UINT64_MAX;
}

static void loonggpu_resource_entry_span(const struct loonggpu_resource_entry *e,
					 uint64_t *start, uint64_t *end)
{
	loonggpu_resource_span(&e->key, e->bo, start, end);
}

/* Keep comparison in terms of fields so it remains independent of allocation
 * size of the flexible entry array. */
static bool loonggpu_resource_entries_conflict(
			const struct loonggpu_resources *old, uint32_t old_i,
			const struct loonggpu_resources *new_set, uint32_t new_i,
			enum loonggpu_submit_sync_policy policy)
{
	const struct loonggpu_resource_entry *a = &old->views[old_i];
	const struct loonggpu_resource_entry *b = &new_set->views[new_i];
	bool same_object = a->bo && b->bo && a->bo == b->bo;
	bool same_binding = a->key.va == b->key.va && a->key.token == b->key.token;
	uint64_t a_start, a_end, b_start, b_end;

	/* Installing/retiring a VA is a lifetime dependency, not a data hazard.
	 * A different alias of the same BO does not mutate this mapping. */
	if (a->binding || b->binding)
		return same_binding;
	if (policy == LOONGGPU_SUBMIT_EXPLICIT || !same_object)
		return false;
	if (!((a->access | b->access) & LOONGGPU_RESOURCE_ACCESS_WRITE))
		return false;
	/* Disjoint byte ranges of one buffer commute; only overlap forces order. */
	loonggpu_resource_entry_span(a, &a_start, &a_end);
	loonggpu_resource_entry_span(b, &b_start, &b_end);
	return a_start < b_end && b_start < a_end;
}

static int loonggpu_resources_collect_hazards_locked(
			struct loonggpu_winsys *ws, struct loonggpu_resources *set,
			struct loonggpu_completion *completion, uint32_t max_hazards,
			enum loonggpu_submit_sync_policy policy)
{
	struct loonggpu_resources *old;

	if (!completion)
		return 0;
	for (old = ws->resources; old; old = old->next) {
		bool conflict = false;

		if (!old->completion)
			continue;
		for (uint32_t i = 0; i < set->count && !conflict; i++) {
			if (!set->views[i].va)
				continue;
			for (uint32_t j = 0; j < old->count; j++) {
				if (loonggpu_resource_entries_conflict(old, j, set, i, policy)) {
					conflict = true;
					break;
				}
			}
		}
		if (!conflict)
			continue;
		for (uint32_t i = 0; i < set->hazard_count; i++)
			if (set->hazards[i] == old->completion)
				goto next_old;
		if (set->hazard_count == max_hazards)
			return -E2BIG;
		if (old->completion->references == UINT_MAX)
			return -EOVERFLOW;
		if (set->hazard_count == set->hazard_capacity) {
			uint32_t capacity = set->hazard_capacity > max_hazards / 2 ?
				max_hazards : set->hazard_capacity * 2;
			struct loonggpu_completion **grown = calloc(capacity, sizeof(*grown));
			if (!grown)
				return -ENOMEM;
			memcpy(grown, set->hazards, set->hazard_count * sizeof(*grown));
			if (set->hazards != set->inline_hazards)
				free(set->hazards);
			set->hazards = grown;
			set->hazard_capacity = capacity;
		}
		old->completion->references++;
		set->hazards[set->hazard_count++] = old->completion;
next_old:
		;
	}
	return 0;
}


/*
 * An IMPLICIT submit that already waits on an external producer and writes a
 * BO that an outstanding submission also writes closes the R03 cycle: the
 * older job would depend on this one only through the hazard scan, while this
 * job depends on a producer the caller never ordered against that job.  The
 * shape is refused instead of guessing which order the caller meant.
 */

bool loonggpu_winsys_policy_check(struct loonggpu_winsys *ws,
                                  enum loonggpu_submit_sync_policy policy)
{
	bool allowed;

	pthread_mutex_lock(&ws->lock);
	allowed = !ws->policy_set || ws->policy == policy;
	pthread_mutex_unlock(&ws->lock);
	return allowed;
}

void loonggpu_winsys_policy_commit(struct loonggpu_winsys *ws,
                                   enum loonggpu_submit_sync_policy policy)
{
	pthread_mutex_lock(&ws->lock);
	if (!ws->policy_set) {
		ws->policy = policy;
		ws->policy_set = true;
	}
	pthread_mutex_unlock(&ws->lock);
}

static bool loonggpu_winsys_input_is_internal_locked(
					struct loonggpu_winsys *ws, uint32_t handle)
{
	for (struct loonggpu_resources *set = ws->resources; set; set = set->next)
		if (set->completion && set->completion->handle == handle)
			return true;
	return false;
}

bool loonggpu_winsys_implicit_cycle(struct loonggpu_winsys *ws,
                                    const struct loonggpu_resource_view *views,
                                    uint32_t count,
                                    const struct drm_loonggpu_sync *inputs,
                                    uint32_t in_count)
{
	bool cycle = false;
	bool foreign_input = false;

	if (!ws || !count || !views || !in_count)
		return false;
	pthread_mutex_lock(&ws->lock);
	/* A producer this winsys already tracks is an ordered edge, not a cycle:
	 * the conflict below simply adds it as a hazard.  Only a producer from
	 * outside the VM can close a loop the hazard scan cannot see - and only
	 * through a resource that is shared outside the VM: nothing outside can
	 * block on a BO no one else holds, so a private BO plus a foreign input is
	 * still an ordinary ordered submission. */
	for (uint32_t i = 0; i < in_count && !cycle; i++) {
		if (!inputs || !loonggpu_winsys_input_is_internal_locked(ws, inputs[i].handle)) {
			foreign_input = true;
			break;
		}
	}
	for (struct loonggpu_resources *old = ws->resources;
	     old && !cycle && foreign_input; old = old->next) {
		if (!old->completion)
			continue;
		for (uint32_t i = 0; i < count && !cycle; i++) {
			if (!(views[i].access & LOONGGPU_RESOURCE_ACCESS_WRITE))
				continue;
			struct loonggpu_va *va = ws->vas;
			while (va && (va->addr != views[i].va ||
			              va->token != views[i].token))
				va = va->next;
			if (!va || !va->bo || !va->bo->external_users)
				continue;
			for (uint32_t j = 0; j < old->count; j++) {
				const struct loonggpu_resource_entry *entry = &old->views[j];
				uint64_t old_start, old_end, new_start, new_end;

				if (!entry->bo || entry->bo != va->bo)
					continue;
				if (!((entry->access | views[i].access) &
				      LOONGGPU_RESOURCE_ACCESS_WRITE))
					continue;
				/* Disjoint bytes never become a hazard, so they cannot
				 * close the loop either. */
				loonggpu_resource_entry_span(entry, &old_start, &old_end);
				loonggpu_resource_span(&views[i], va->bo,
						       &new_start, &new_end);
				if (old_start < new_end && new_start < old_end) {
					cycle = true;
					break;
				}
			}
		}
	}
	pthread_mutex_unlock(&ws->lock);
	return cycle;
}

static int loonggpu_winsys_resources_acquire_internal(
			struct loonggpu_winsys *ws,
			const struct loonggpu_resource_view *views, uint32_t count,
			struct loonggpu_completion *completion, uint32_t max_hazards,
			enum loonggpu_submit_sync_policy policy,
			uint64_t cpu_lease_timeout_ns,
			struct loonggpu_resources **out)
{
	struct loonggpu_resources *set;
	struct loonggpu_va *va;
	int64_t lease_deadline = 0;
	int ret = 0;

	if (!out)
		return -EINVAL;
	*out = NULL;
	if (!ws || (count && !views))
		return -EINVAL;
	size_t views_bytes;
	if (__builtin_mul_overflow((size_t)count, sizeof(set->views[0]),
	                           &views_bytes) ||
	    views_bytes > SIZE_MAX - sizeof(*set))
		return -EOVERFLOW;
	set = calloc(1, sizeof(*set) + views_bytes);
	if (!set)
		return -ENOMEM;
	set->ws = ws;
	set->completion = completion;
	set->hazards = set->inline_hazards;
	set->hazard_capacity = LOONGGPU_WINSYS_MAX_HAZARD_INPUTS;
	for (uint32_t i = 0; i < count; i++) {
		if (views[i].access & ~(LOONGGPU_RESOURCE_ACCESS_READ |
						LOONGGPU_RESOURCE_ACCESS_WRITE)) {
			ret = -EINVAL;
			goto fail_unlocked;
		}
		set->views[i].key = views[i];
		set->views[i].key.access = loonggpu_resource_access(views[i].access);
	}
	qsort(set->views, count, sizeof(set->views[0]), loonggpu_resource_view_compare);
	/* Coalesce duplicate views while preserving the strongest access intent. */
	uint32_t unique_count = 0;
	for (uint32_t i = 0; i < count; i++) {
		if (unique_count && !loonggpu_resource_view_compare(
				&set->views[unique_count - 1].key, &set->views[i].key)) {
			set->views[unique_count - 1].key.access |= set->views[i].key.access;
			set->views[unique_count - 1].key.allow_destroyed &= set->views[i].key.allow_destroyed;
			continue;
		}
		if (unique_count != i)
			set->views[unique_count] = set->views[i];
		unique_count++;
	}
	count = unique_count;
	pthread_mutex_lock(&ws->lock);
	if (completion)
		completion->references++;
retry:
	ret = ws->error;
	if (ret)
		goto fail;
	va = ws->vas;
	for (uint32_t i = 0; i < count; i++) {
		struct loonggpu_resource_entry *entry = &set->views[i];
		struct loonggpu_resource_view key = entry->key;

		while (va && va->addr < key.va)
			va = va->next;
		if (key.allow_destroyed && key.token &&
		    (!va || va->addr != key.va || va->token != key.token || va->release_requested)) {
			entry->va = NULL;
			continue;
		}
		if (!key.token || !va || va->addr != key.va || va->token != key.token ||
		    !va->bo || !va->bo->references || va->bo->retiring ||
		    va->release_requested || va->busy) {
			ret = -EINVAL;
			goto fail;
		}
		if (va->bo->cpu_write_lease ||
		    (va->bo->cpu_read_leases && (key.access & LOONGGPU_RESOURCE_ACCESS_WRITE))) {
			ret = -EBUSY;
			/* Wait before taking references or compacting the input views.
			 * Revalidate every mapping under the lock after waking. */
			if (cpu_lease_timeout_ns) {
				if (!lease_deadline)
					lease_deadline = loonggpu_drm_timeout_to_abs(cpu_lease_timeout_ns);
				ret = loonggpu_winsys_cond_wait(ws, cpu_lease_timeout_ns, lease_deadline);
				if (!ret)
					goto retry;
				if (ws->error)
					ret = ws->error;
			}
			goto fail;
		}
		entry->va = va;
	}
	for (uint32_t i = 0; i < count; i++) {
		struct loonggpu_resource_entry *entry = &set->views[i];

		va = entry->va;
		if (!va)
			continue;
		if (va->references == UINT_MAX || va->bo->resource_references == UINT_MAX) {
			ret = -EOVERFLOW;
			goto fail;
		}
		va->references++;
		va->bo->resource_references++;
		entry->bo = va->bo;
		entry->access = entry->key.access;
		set->views[set->count++] = *entry;
	}
	ret = loonggpu_resources_collect_hazards_locked(ws, set, completion,
							max_hazards, policy);
	if (ret)
		goto fail;
	set->next = ws->resources;
	ws->resources = set;
	pthread_mutex_unlock(&ws->lock);
	*out = set;
	return 0;
fail:
	/* No producer can observe the temporary refs while this lock is held. */
	for (uint32_t i = 0; i < set->count; i++) {
		va = set->views[i].va;
		va->references--;
		va->bo->resource_references--;
	}
	loonggpu_resources_put_completions_locked(set);
	pthread_mutex_unlock(&ws->lock);
	free(set);
	return ret;

fail_unlocked:
	free(set);
	return ret;
}

int loonggpu_winsys_resources_acquire(struct loonggpu_winsys *ws,
				    const struct loonggpu_resource_view *views,
				    uint32_t count, struct loonggpu_resources **out)
{
	return loonggpu_winsys_resources_acquire_internal(ws, views, count, 0, 0,
							LOONGGPU_SUBMIT_EXPLICIT, 0, out);
}

int loonggpu_winsys_resources_acquire_hazards(
					struct loonggpu_winsys *ws,
					const struct loonggpu_resource_view *views,
					uint32_t count, struct loonggpu_completion *completion,
					uint32_t max_hazards, enum loonggpu_submit_sync_policy policy,
					uint64_t cpu_lease_timeout_ns,
					struct loonggpu_resources **out)
{
	return loonggpu_winsys_resources_acquire_internal(ws, views, count,
							completion, max_hazards, policy,
							cpu_lease_timeout_ns, out);
}

uint32_t loonggpu_winsys_resources_hazard_count(
					const struct loonggpu_resources *resources)
{
	return resources ? resources->hazard_count : 0;
}

int loonggpu_winsys_resources_external(struct loonggpu_resources *resources,
                                      struct loonggpu_external_bo **out,
                                      uint32_t *count)
{
	*out = NULL;
	*count = 0;
	if (!resources || !resources->count)
		return 0;
	struct loonggpu_external_bo *bos = calloc(resources->count, sizeof(*bos));
	if (!bos)
		return -ENOMEM;
	pthread_mutex_lock(&resources->ws->lock);
	for (uint32_t i = 0; i < resources->count; i++) {
		struct loonggpu_resource_entry *entry = &resources->views[i];
		if (!entry->bo || !entry->bo->external_users)
			continue;
		uint32_t j;
		for (j = 0; j < *count; j++)
			if (bos[j].handle == entry->bo->handle)
				break;
		if (j == *count) {
			bos[j].handle = entry->bo->handle;
			bos[j].fd = -1;
			(*count)++;
		}
		bos[j].access |= entry->access;
	}
	pthread_mutex_unlock(&resources->ws->lock);
	*out = bos;
	return 0;
}

uint32_t loonggpu_winsys_resources_hazard_handle(
					const struct loonggpu_resources *resources, uint32_t index)
{
	return resources && index < resources->hazard_count ?
		resources->hazards[index]->handle : 0;
}

static int loonggpu_winsys_resources_put(struct loonggpu_resources *set,
                                        bool completed)
{
	if (!set)
		return 0;
	struct loonggpu_winsys *ws = set->ws;
	struct loonggpu_resources **link;
	int release_error = 0;

	pthread_mutex_lock(&ws->lock);
	for (link = &ws->resources; *link != set; link = &(*link)->next)
		;
	*link = set->next;
	for (uint32_t i = 0; i < set->count; i++) {
		struct loonggpu_va *va = set->views[i].va;

		if (!va)
			continue;
		struct loonggpu_bo *bo = va->bo;

		/* Only the exact successful UNMAP completion reaches this release.
		 * Remaining snapshots still own BO/VA metadata, not a live mapping. */
		if (completed && set->views[i].bind_op == DRM_LOONGGPU_VM_BIND_OP_UNMAP)
			va->unmapped = true;
		va->references--;
		bo->resource_references--;
		if (!va->references && va->release_requested) {
			int ret = completed ? loonggpu_winsys_va_retire_locked(ws, va) :
				loonggpu_winsys_va_release_locked(ws, va);
			if (ret) {
				if (!release_error)
					release_error = ret;
				continue;
			}
		}
		if (!completed) {
			loonggpu_winsys_bo_release_locked(ws, bo);
			continue;
		}
		int ret = loonggpu_winsys_bo_retire_locked(ws, bo);
		if (ret && !release_error)
			release_error = ret;
	}
	pthread_cond_broadcast(&ws->changed);
	loonggpu_resources_put_completions_locked(set);
	pthread_mutex_unlock(&ws->lock);
	free(set);
	return release_error;
}

int loonggpu_winsys_resources_release(struct loonggpu_resources *set)
{
	return loonggpu_winsys_resources_put(set, true);
}

void loonggpu_winsys_resources_cancel(struct loonggpu_resources *set)
{
	/* No accepted job needs a retirement result. The idle worker owns
	 * final UNMAP and retains resources if it cannot confirm retirement. */
	loonggpu_winsys_resources_put(set, false);
}

int loonggpu_winsys_bind_prepare_hazards(
				struct loonggpu_winsys *ws,
				const struct loonggpu_bind *binds, uint32_t count,
				struct drm_loonggpu_vm_bind_op *ops,
				struct loonggpu_completion *completion, uint32_t max_hazards,
				struct loonggpu_resources **out)
{
	struct loonggpu_resources *set;
	int ret;

	*out = NULL;
	if (count > LOONGGPU_WINSYS_BIND_MAX_OPS || (count && (!binds || !ops)))
		return -EINVAL;
	set = calloc(1, sizeof(*set) + (size_t)count * sizeof(set->views[0]));
	if (!set)
		return -ENOMEM;
	set->ws = ws;
	set->completion = completion;
	set->hazards = set->inline_hazards;
	set->hazard_capacity = LOONGGPU_WINSYS_MAX_HAZARD_INPUTS;
	pthread_mutex_lock(&ws->lock);
	if (completion)
		completion->references++;
	ret = ws->error;
	if (ret)
		goto fail;
	for (uint32_t i = 0; i < count; i++) {
		struct loonggpu_bo *bo = binds[i].bo;
		struct loonggpu_resource_view view = binds[i].view;
		uint64_t offset = binds[i].offset, bo_range;
		struct loonggpu_va *va;

		ret = -EINVAL;
		if (view.access & ~(LOONGGPU_RESOURCE_ACCESS_READ |
					LOONGGPU_RESOURCE_ACCESS_WRITE))
			goto fail;
		for (va = ws->vas; va && va->addr != view.va; va = va->next)
			;
		/* Busy also rejects a repeated view within this batch. */
		if (!va || !view.token || va->token != view.token || va->busy ||
		    va->release_requested || va->unmapped)
			goto fail;
		if (bo) {
			if (bo->ws != ws || !bo->references || bo->retiring || va->bo ||
			    !loonggpu_winsys_align(ws, bo->size, &bo_range) ||
			    offset % loonggpu_winsys_page(ws) || offset > bo_range ||
			    va->range > bo_range - offset)
				goto fail;
		} else if (offset || !va->bo || va->bo->retiring) {
			goto fail;
		}
		uint32_t op = bo ? DRM_LOONGGPU_VM_BIND_OP_MAP : DRM_LOONGGPU_VM_BIND_OP_UNMAP;
		if (!bo)
			bo = va->bo;
		/* Installing a fresh private VA updates page tables only. A CPU
		 * upload to the same allocation can continue. EXEC still checks
		 * both the lease and the MAP dependency under this lock. */
		if ((op == DRM_LOONGGPU_VM_BIND_OP_UNMAP || bo->external_users || !completion) &&
		    (bo->cpu_read_leases || bo->cpu_write_lease)) {
			ret = -EBUSY;
			goto fail;
		}
		if (va->references == UINT_MAX || bo->resource_references == UINT_MAX) {
			ret = -EOVERFLOW;
			goto fail;
		}
		ops[i] = (struct drm_loonggpu_vm_bind_op){
			.op = op, .addr = va->addr, .range = va->range,
		};
		if (op == DRM_LOONGGPU_VM_BIND_OP_MAP) {
			ops[i].bo_handle = bo->handle;
			ops[i].offset = offset;
			ops[i].flags = DRM_LOONGGPU_VM_BIND_READ | DRM_LOONGGPU_VM_BIND_WRITE |
				       DRM_LOONGGPU_VM_BIND_EXEC;
			va->bo = bo;
		}
		va->busy = true;
		va->references++;
		bo->resource_references++;
		set->views[i].key = view;
		set->views[i].key.access = LOONGGPU_RESOURCE_ACCESS_WRITE;
		set->views[i].va = va;
		set->views[i].bo = bo;
		set->views[i].access = LOONGGPU_RESOURCE_ACCESS_WRITE;
		set->views[i].bind_op = op;
		set->views[i].binding = true;
		set->count++;
	}
	ret = loonggpu_resources_collect_hazards_locked(ws, set, completion,
							max_hazards, LOONGGPU_SUBMIT_EXPLICIT);
	if (ret)
		goto fail;
	set->next = ws->resources;
	ws->resources = set;
	pthread_mutex_unlock(&ws->lock);
	*out = set;
	return 0;
fail:
	/* Nothing was published and no metadata lock was dropped: restore all
	 * temporary owners without attempting any kernel mapping operation. */
	for (uint32_t i = 0; i < set->count; i++) {
		struct loonggpu_va *va = set->views[i].va;
		va->busy = false;
		va->references--;
		va->bo->resource_references--;
		if (set->views[i].bind_op == DRM_LOONGGPU_VM_BIND_OP_MAP)
			va->bo = NULL;
	}
	loonggpu_resources_put_completions_locked(set);
	pthread_mutex_unlock(&ws->lock);
	free(set);
	return ret;
}

int loonggpu_winsys_bind_prepare(struct loonggpu_winsys *ws,
				const struct loonggpu_bind *binds, uint32_t count,
				struct drm_loonggpu_vm_bind_op *ops,
				struct loonggpu_resources **out)
{
	return loonggpu_winsys_bind_prepare_hazards(ws, binds, count, ops, 0, 0,
							out);
}

static void loonggpu_winsys_bind_resolve(struct loonggpu_resources *set,
                                        int error, bool attempted)
{
	struct loonggpu_winsys *ws = set->ws;
	struct loonggpu_resources **link;
	/* Classify before taking the metadata lock: a dead VM is read with a
	 * VM_QUERY ioctl, which must not run under ws->lock.  Only device loss
	 * makes the rejected MAP/UNMAP sticky; an admission error or a dead VM
	 * leaves the VM unchanged, so the temporary VA/BO owners roll back. */
	bool device_loss = attempted && error &&
		loonggpu_winsys_classify_error(ws, error,
			LOONGGPU_ERROR_ADMISSION_CHANNEL) ==
			LOONGGPU_ERROR_CLASS_DEVICE_LOST;

	pthread_mutex_lock(&ws->lock);
	for (uint32_t i = 0; i < set->count; i++) {
		struct loonggpu_va *va = set->views[i].va;
		va->busy = false;
		if (!error && set->views[i].bind_op == DRM_LOONGGPU_VM_BIND_OP_UNMAP)
			va->release_requested = true;
	}
	if (!error)
		goto out;
	/* A synchronous device-level failure has no safe reuse proof. */
	if (device_loss) {
		loonggpu_winsys_error_locked(ws, error);
		goto out;
	}
	for (link = &ws->resources; *link != set; link = &(*link)->next)
		;
	*link = set->next;
	for (uint32_t i = 0; i < set->count; i++) {
		struct loonggpu_va *va = set->views[i].va;
		struct loonggpu_bo *bo = va->bo;

		va->references--;
		bo->resource_references--;
		if (set->views[i].bind_op == DRM_LOONGGPU_VM_BIND_OP_MAP)
			va->bo = NULL;
		if (!va->references && va->release_requested)
			loonggpu_winsys_va_release_locked(ws, va);
		loonggpu_winsys_bo_release_locked(ws, bo);
	}
	pthread_cond_broadcast(&ws->changed);
	loonggpu_resources_put_completions_locked(set);
	free(set);
out:
	pthread_cond_broadcast(&ws->changed);
	pthread_mutex_unlock(&ws->lock);
}

void loonggpu_winsys_bind_admitted(struct loonggpu_resources *set, int error)
{
	loonggpu_winsys_bind_resolve(set, error, true);
}

void loonggpu_winsys_bind_cancel(struct loonggpu_resources *set)
{
	loonggpu_winsys_bind_resolve(set, -ECANCELED, false);
}

uint32_t loonggpu_winsys_resources_exec_ranges(
   const struct loonggpu_resources *set, struct drm_loonggpu_exec_range *ranges)
{
   uint32_t count = 0;
   /* Views are sorted by VA. Capture keeps both the address and the mapping
    * span stable through admission, including when destruction races us. */
   for (uint32_t i = 0; i < set->count; i++) {
      const struct loonggpu_va *va = set->views[i].va;
      if (count && va->addr <= ranges[count - 1].addr + ranges[count - 1].range) {
         const uint64_t end = va->addr + va->range;
         if (end > ranges[count - 1].addr + ranges[count - 1].range)
            ranges[count - 1].range = end - ranges[count - 1].addr;
         continue;
      }
      if (count == DRM_LOONGGPU_EXEC_SCOPE_MAX_RANGES)
         return 0;
      ranges[count++] = (struct drm_loonggpu_exec_range) {
         .addr = va->addr, .range = va->range,
      };
   }
   return count;
}

bool loonggpu_winsys_resources_cover(struct loonggpu_resources *set,
				    const struct drm_loonggpu_exec_ib *ibs, uint32_t count)
{
	if (!set || (count && !ibs))
		return false;
	for (uint32_t i = 0; i < count; i++) {
		uint64_t bytes = (uint64_t)ibs[i].size_dw * 4;
		bool found = false;

		if (!bytes || ibs[i].flags)
			return false;
		/* Captured view addresses/ranges are immutable until the set releases. */
		for (uint32_t j = 0; j < set->count; j++) {
			struct loonggpu_va *va = set->views[j].va;

			if (va && ibs[i].addr >= va->addr &&
			    ibs[i].addr - va->addr < va->range &&
			    bytes <= va->range - (ibs[i].addr - va->addr)) {
				found = true;
				break;
			}
		}
		if (!found)
			return false;
	}
	return true;
}

bool loonggpu_winsys_address_contains(struct loonggpu_winsys *ws,
                                      uint64_t address, uint64_t size)
{
   if (!ws || !size || size - 1 > UINT64_MAX - address ||
       address < ws->va_gpu_base)
      return false;
   uint64_t client = address - ws->va_gpu_base;
   const unsigned slot = ((client >> 14) ^ (client >> 20)) % ARRAY_SIZE(ws->address_cache);
   pthread_mutex_lock(&ws->lock);
   struct loonggpu_va *va = ws->address_cache[slot];
   if (!va || client < va->addr || client - va->addr >= va->size) {
      for (va = ws->vas; va && va->addr <= client; va = va->next) {
         if (client - va->addr < va->size) {
            ws->address_cache[slot] = va;
            break;
         }
      }
      if (va && va->addr > client)
         va = NULL;
   }
   bool found = !ws->error && va && va->bo && !va->unmapped &&
                !va->release_requested && size <= va->size - (client - va->addr);
   pthread_mutex_unlock(&ws->lock);
   return found;
}

uint64_t loonggpu_winsys_gpu_va(struct loonggpu_winsys *ws, uint64_t va)
{
	/* The GPU must be given the translated address inside command streams
	 * and descriptors; VM_BIND/EXEC take client VAs and the kernel adds the
	 * base itself. */
	return ws->va_gpu_base + va;
}

/* Give a sparse reservation the same capture, CPU lease and delayed UNMAP
 * lifetime as ordinary VAs. VM_BIND holds the actual backing GEM references.
 * The CPU reservation is populated with aliases of the same GEM pages. */
struct loonggpu_bo *
loonggpu_winsys_sparse_create(struct loonggpu_winsys *ws, uint64_t addr, uint64_t token)
{
	struct loonggpu_bo *bo = calloc(1, sizeof(*bo));
	if (!bo)
		return NULL;

	pthread_mutex_lock(&ws->lock);
	for (struct loonggpu_va *va = ws->vas; va; va = va->next) {
		if (va->addr != addr || va->token != token)
			continue;
		if (ws->error || va->bo || va->busy || va->release_requested)
			break;
		void *map = mmap(NULL, va->range, PROT_NONE,
		                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
		if (map == MAP_FAILED)
			break;
		*bo = (struct loonggpu_bo) {
			.ws = ws, .size = va->range, .sparse = true,
			.map = map, .references = 1, .next = ws->bos,
		};
		ws->bos = bo;
		va->bo = bo;
		pthread_mutex_unlock(&ws->lock);
		return bo;
	}
	pthread_mutex_unlock(&ws->lock);
	free(bo);
	return NULL;
}

uint64_t loonggpu_winsys_va_size(const struct loonggpu_winsys *ws)
{
	return ws->va_size;
}

#ifdef LOONGGPU_WINSYS_LIFETIME_FIXTURE
static int loonggpu_winsys_bind_fixture(struct loonggpu_winsys *ws,
				       struct loonggpu_bo *bo, uint64_t offset,
				       struct loonggpu_resource_view view)
{
	struct loonggpu_va *va;
	uint64_t range, bo_range;
	bool submitted;
	int ret;

	if (!bo || bo->ws != ws || !view.token ||
	    !loonggpu_winsys_align(ws, bo->size, &bo_range) ||
	    (offset & (loonggpu_winsys_page(ws) - 1)) ||
	    offset > bo_range)
		return -EINVAL;
	pthread_mutex_lock(&ws->lock);
	ret = ws->error;
	if (ret)
		goto out;
	for (va = ws->vas; va && va->addr != view.va; va = va->next)
		;
	if (!bo->references || bo->retiring || !va || va->token != view.token ||
	    va->bo || va->busy || va->release_requested) {
		ret = -EINVAL;
		goto out;
	}
	range = va->range;
	if (offset > bo_range || range > bo_range - offset) {
		ret = -EINVAL;
		goto out;
	}
	va->bo = bo;
	va->busy = true;
	pthread_mutex_unlock(&ws->lock);
	struct drm_loonggpu_vm_bind_op op = {
		.op = DRM_LOONGGPU_VM_BIND_OP_MAP,
		.flags = DRM_LOONGGPU_VM_BIND_READ | DRM_LOONGGPU_VM_BIND_WRITE |
			 DRM_LOONGGPU_VM_BIND_EXEC,
		.bo_handle = bo->handle, .offset = offset, .range = range, .addr = view.va,
	};

	ret = loonggpu_winsys_bind_complete(ws, &op, &submitted, NULL);
	pthread_mutex_lock(&ws->lock);
	va->busy = false;
	if (ret && !submitted)
		va->bo = NULL; /* Synchronous rejection leaves the VM unchanged. */
out:
	pthread_mutex_unlock(&ws->lock);
	return ret;
}
#endif

int loonggpu_winsys_fd(struct loonggpu_winsys *ws)
{
	return ws->fd;
}

/*
 * Single-variable knob for the graphics submission path: the tests show that
 * the engine reads a buffer the CPU wrote a moment earlier as zeros about 80%
 * of the time.  Two candidate mechanisms live here and are separable by these
 * two knobs:
 *
 *   LOONGVK_SUBMIT_BARRIER    force the CPU's stores out before the ioctl
 *   LOONGVK_SUBMIT_DELAY_US   wait N microseconds before the ioctl
 *
 * A delay that fixes it means the stores were not visible to the engine yet;
 * a barrier that fixes it means they were still in the CPU's store buffers.
 * Neither fixing it means the engine's own caches are the problem.
 */
static void loonggpu_winsys_submit_preamble(void)
{
	if (getenv("LOONGVK_SUBMIT_BARRIER"))
		__sync_synchronize();

	{
		const char *delay = getenv("LOONGVK_SUBMIT_DELAY_US");

		if (delay) {
			long us = strtol(delay, NULL, 10);

			if (us > 0 && us <= 1000000)
				usleep((useconds_t)us);
		}
	}
}

int loonggpu_winsys_exec_syncs(struct loonggpu_winsys *ws, uint32_t queue_id, uint32_t exec_flags,
                             const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
                             const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                             const struct drm_loonggpu_sync *outputs, uint32_t out_count)
{
	int ret = loonggpu_winsys_error(ws);

	if (ret)
		return ret;
	if (!(ws->info.features & DRM_LOONGGPU_FEATURE_TIMELINE_SYNCS))
		return -EOPNOTSUPP;
	ret = loonggpu_drm_syncs_validate(inputs, in_count, outputs, out_count);
	if (ret || (ib_count && !ibs))
		return ret ? ret : -EINVAL;
	loonggpu_winsys_submit_preamble();
	if (!(ws->info.features & DRM_LOONGGPU_FEATURE_EXEC_DEP_ERROR_FENCE))
		exec_flags &= ~DRM_LOONGGPU_EXEC_DEP_ERROR_FENCE;
	if ((exec_flags & DRM_LOONGGPU_EXEC_IMPLICIT_SYNC) &&
	    !(ws->info.features & DRM_LOONGGPU_FEATURE_EXEC_IMPLICIT_SYNC))
		return -EOPNOTSUPP;
	return loonggpu_drm_exec_syncs(ws->fd, queue_id, exec_flags, ibs, ib_count,
				     inputs, in_count, outputs, out_count);
}

int loonggpu_winsys_exec_syncs_scoped(struct loonggpu_winsys *ws,
					      uint32_t queue_id,
					      uint32_t exec_flags,
					      const struct drm_loonggpu_exec_ib *ibs,
					      uint32_t ib_count,
					      const struct drm_loonggpu_sync *inputs,
					      uint32_t in_count,
					      const struct drm_loonggpu_sync *outputs,
					      uint32_t out_count,
					      const struct drm_loonggpu_exec_range *ranges,
					      uint32_t range_count)
{
	int ret = loonggpu_winsys_error(ws);

	if (ret)
		return ret;
	if (!(ws->info.features & DRM_LOONGGPU_FEATURE_TIMELINE_SYNCS))
		return -EOPNOTSUPP;
	ret = loonggpu_drm_syncs_validate(inputs, in_count, outputs, out_count);
	if (ret || (ib_count && !ibs) || !ranges || !range_count)
		return ret ? ret : -EINVAL;
	loonggpu_winsys_submit_preamble();
	if (!(ws->info.features & DRM_LOONGGPU_FEATURE_EXEC_DEP_ERROR_FENCE))
		exec_flags &= ~DRM_LOONGGPU_EXEC_DEP_ERROR_FENCE;
	if ((exec_flags & DRM_LOONGGPU_EXEC_IMPLICIT_SYNC) &&
	    !(ws->info.features & DRM_LOONGGPU_FEATURE_EXEC_IMPLICIT_SYNC))
		return -EOPNOTSUPP;
	return loonggpu_drm_exec_syncs_scoped(ws->fd, queue_id, exec_flags, ibs, ib_count,
						inputs, in_count, outputs, out_count,
						ranges, range_count);
}

int loonggpu_winsys_exec_arrays(struct loonggpu_winsys *ws, uint32_t queue_id,
				const struct drm_loonggpu_exec_ib *ibs,
				uint32_t ib_count,
				const uint32_t *in_syncobjs, uint32_t in_count,
				const uint32_t *out_syncobjs, uint32_t out_count)
{
	int error = loonggpu_winsys_error(ws);

	if (error)
		return error;
	if (in_count > 16 || out_count > 16 ||
	    (in_count && !in_syncobjs) || (out_count && !out_syncobjs) ||
	    (ib_count && !ibs))
		return -EINVAL;
	/* Preserve the legacy binary ABI, including aliased output handles.
	 * Native output deduplication is an explicit exec_syncs contract. */
	loonggpu_winsys_submit_preamble();
	return loonggpu_drm_exec(ws->fd, queue_id, ibs, ib_count,
				 in_syncobjs, in_count, out_syncobjs, out_count);
}

int loonggpu_winsys_exec_arrays_scoped(struct loonggpu_winsys *ws,
					uint32_t queue_id,
					const struct drm_loonggpu_exec_ib *ibs,
					uint32_t ib_count,
					const uint32_t *in_syncobjs, uint32_t in_count,
					const uint32_t *out_syncobjs, uint32_t out_count,
					const struct drm_loonggpu_exec_range *ranges,
					uint32_t range_count)
{
	int error = loonggpu_winsys_error(ws);

	if (error)
		return error;
	if (in_count > 16 || out_count > 16 ||
	    (in_count && !in_syncobjs) || (out_count && !out_syncobjs) ||
	    (ib_count && !ibs) || !ranges || !range_count)
		return -EINVAL;
	loonggpu_winsys_submit_preamble();
	return loonggpu_drm_exec_scoped(ws->fd, queue_id, ibs, ib_count,
					in_syncobjs, in_count, out_syncobjs, out_count,
					ranges, range_count);
}
