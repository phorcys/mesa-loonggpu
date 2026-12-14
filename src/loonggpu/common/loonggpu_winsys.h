/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Winsys on top of the thin libdrm layer.  It owns exactly four things the
 * Vulkan driver should not have to: the device fd's capability snapshot, the
 * VM, the queue handles and the BO table.  It makes no allocation policy
 * decisions beyond the intent flags it is given.
 */
#ifndef LOONGGPU_WINSYS_H
#define LOONGGPU_WINSYS_H

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>

#include "drm-uapi/loonggpu_drm.h"
#include "loonggpu_ioctl.h"

/* Both frontends emit LG200 descriptors and 40-bit addresses. Check
 * compatibility at enumeration and again before allocating a VM.
 */
static inline bool
loonggpu_winsys_supports_device(const struct loonggpu_drm_info *info)
{
	const uint64_t required = DRM_LOONGGPU_FEATURE_VM_BIND |
				  DRM_LOONGGPU_FEATURE_TIMELINE_SYNCS;
	if (info->has_target &&
	    (info->chip_id != DRM_LOONGGPU_CHIP_LG200 ||
	     info->core_gen != DRM_LOONGGPU_CORE_LG200 ||
	     info->command_abi != DRM_LOONGGPU_COMMAND_ABI_LG200_V1 ||
	     info->shader_abi != DRM_LOONGGPU_SHADER_ABI_LG200_V1))
		return false;
	return info->family == DRM_LOONGGPU_FAMILY_LG200 &&
	       info->va_bits == 40 && info->gpu_page_size == 16384 &&
	       (info->features & required) == required;
}

struct loonggpu_winsys;
struct loonggpu_job;
struct loonggpu_cpu_lease;
/* Ownership and mapping-installation ordering are mandatory in both modes.
 * Data hazards are API policy: Vulkan provides them explicitly; an implicit
 * frontend may request conservative whole-BO READ/WRITE serialization. */
enum loonggpu_submit_sync_policy {
	LOONGGPU_SUBMIT_EXPLICIT,
	LOONGGPU_SUBMIT_IMPLICIT,
};
/* Resource access intent used by the managed hazard tracker.  A zero access
 * value is accepted and treated as READ|WRITE for source compatibility with
 * older callers that initialized only {va, token}. */
enum loonggpu_resource_access {
	LOONGGPU_RESOURCE_ACCESS_READ = 1u << 0,
	LOONGGPU_RESOURCE_ACCESS_WRITE = 1u << 1,
};
struct loonggpu_resource_view {
	uint64_t va, token;
	/* Byte extent the submit touches inside the resource.  A copy range or a
	 * descriptor's offset/size can name it exactly; size 0 keeps the whole
	 * mapping, so callers that only know the resource stay conservative. */
	uint64_t offset, size;
	uint32_t access;
	/* A partially bound descriptor can name a mapping already destroyed. */
	bool allow_destroyed;
};

/* Private, embedded final-release work. Queue links use the winsys lock;
 * exactly one owner is set, and enqueueing requires no allocation. */
struct loonggpu_retirement {
	struct loonggpu_retirement *next;
	struct loonggpu_bo *bo;
	struct loonggpu_va *va;
};

enum loonggpu_heap {
	LOONGGPU_HEAP_VRAM,
	LOONGGPU_HEAP_GTT,
	LOONGGPU_HEAP_COUNT,
};

struct loonggpu_bo {
	struct loonggpu_winsys *ws;
	uint32_t handle;
	uint64_t size;
	/* Page-rounded charge for a locally created BO, zero for imports. */
	uint64_t allocated_size;
	enum loonggpu_heap heap;
	/* Canonical persistent CPU mapping; publication uses the winsys lock.
	 * Use bo_map(), not this field, to obtain it during concurrent access. */
	void *map;
	struct loonggpu_bo *next;
	unsigned references;
	/* Protected by the winsys lock; submission owners are not user refs. */
	unsigned resource_references;
	/* CPU access leases exclude managed GPU captures.  A read lease may
	 * coexist with another read lease; a write lease is exclusive. */
	unsigned cpu_read_leases;
	bool cpu_write_lease;
	/* A dma-buf export/import may have users outside this winsys.  Until an
	 * explicit external synchronization is supplied by the caller, CPU access
	 * cannot claim those users are idle. */
	bool external_users;
	/* A logical VA with multiple GEM backings. Never pass it to GEM ioctls. */
	bool sparse;
	bool sparse_bound;
	bool retiring;
	int retire_error;
	struct loonggpu_retirement retirement;
};

struct loonggpu_bo *loonggpu_winsys_sparse_create(struct loonggpu_winsys *ws,
                                                 uint64_t va, uint64_t token);
struct loonggpu_winsys *loonggpu_winsys_create(int fd);
/* Logical Vulkan devices on the same render node share a process address space. */
struct loonggpu_winsys *loonggpu_winsys_acquire_shared(int fd, bool capture_replay);
void loonggpu_winsys_memory_usage(int fd, uint64_t used[LOONGGPU_HEAP_COUNT]);
void loonggpu_winsys_release_shared(struct loonggpu_winsys *ws, bool capture_replay);
void loonggpu_winsys_destroy(struct loonggpu_winsys *ws);

const struct loonggpu_drm_info *loonggpu_winsys_info(const struct loonggpu_winsys *ws);

/* Device identity follows the PCI instance. Cache compatibility follows
 * the target and build. Neither depends on mutable queue limits.
 */
void loonggpu_winsys_uuid(uint8_t out[16], const char *label,
                          const struct loonggpu_drm_info *info);
uint32_t loonggpu_winsys_vm(const struct loonggpu_winsys *ws);

/* NULL sets errno: ENOMEM for host metadata, ENOSPC for backing exhaustion
 * (including GEM_CREATE ENOMEM), otherwise the underlying error. */
struct loonggpu_bo *loonggpu_winsys_bo_create(struct loonggpu_winsys *ws,
					      uint64_t size, uint64_t flags);
/* Borrow the canonical address while holding a BO, managed resource or CPU
 * lease owner. Concurrent callers share one published mapping. Only final BO
 * retirement/teardown unmaps it; mapping alone grants no CPU/GPU synchronization
 * or cache visibility. Frontends use CPU access leases for those contracts. */
int loonggpu_winsys_bo_map(struct loonggpu_winsys *ws, struct loonggpu_bo *bo,
			   void **map);
int loonggpu_winsys_bo_map_alias(struct loonggpu_winsys *ws,
				 struct loonggpu_bo *bo, uint64_t size,
				 void *address, void **map);
int loonggpu_winsys_bo_wait_cpu_idle(struct loonggpu_winsys *ws,
				     struct loonggpu_bo *bo, int64_t deadline);

/* Wait for all managed jobs which captured @bo to retire.  This is a winsys
 * ownership observation, not a kernel GEM_WAIT_IDLE ioctl: an exported or
 * imported dma-buf has unknown users outside this winsys and returns
 * -EOPNOTSUPP until an external-fence contract is available.  @busy is set
 * true on timeout/error and false only after the managed set is empty. */
/* Cheap owner check used by BO pools: true when no submission, CPU lease or
 * retirement still references @bo.  Not a kernel idle observation. */
bool loonggpu_winsys_bo_idle(struct loonggpu_bo *bo);

int loonggpu_winsys_bo_wait_idle(struct loonggpu_winsys *ws,
				 struct loonggpu_bo *bo, uint64_t timeout_ns,
				 bool *busy);

enum loonggpu_cpu_access_flags {
	LOONGGPU_CPU_ACCESS_READ = 1u << 0,
	LOONGGPU_CPU_ACCESS_WRITE = 1u << 1,
	/* Do not wait for conflicting data accesses; return -EBUSY. A pending
	 * MAP/UNMAP still waits for metadata retirement within timeout_ns. */
	LOONGGPU_CPU_ACCESS_UNSYNCHRONIZED = 1u << 2,
	/* Caller has synchronized explicit external DMA and excludes foreign
	 * conflicting access until end. Enables dma-buf START/END cache upkeep;
	 * it is not a request to infer external idle from local resource refs. */
	LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC = 1u << 3,
};

/* Begin/end a temporary CPU access lease around reads or writes through the
 * persistent mmap.  Begin is atomic with submit capture under the winsys
 * lock.  A write lease excludes all other leases; read leases share only with
 * reads, including read-only EXEC captures. A managed MAP of a new private
 * VA can be admitted during a lease. UNMAP and external BOs stay exclusive.
 * The lease keeps a last-user BO alive until end. External objects
 * require EXTERNAL_SYNC. timeout_ns bounds the local wait only; dma-buf START
 * may block in the exporter/kernel. End consumes the lease even on failure;
 * failed END retains exclusion/FD/BO until teardown and makes winsys sticky.
 * Successful END releases the lease; any final automatic UNMAP runs in the
 * winsys worker and reports failure through winsys_error(), not this result.
 * Exporter END itself may still block. */
int loonggpu_winsys_bo_cpu_access_begin(struct loonggpu_winsys *ws,
					 struct loonggpu_bo *bo, uint64_t offset,
					 uint64_t size, unsigned access,
					 uint64_t timeout_ns,
					 struct loonggpu_cpu_lease **lease);
int loonggpu_winsys_bo_cpu_access_end(struct loonggpu_cpu_lease *lease);

/* Drop the caller owner. Final mapped BO retirement is queued without waiting
 * for UNMAP; address, CPU mapping and GEM owner survive until exact success.
 * The caller must not use @bo after dropping its last reference. */
void loonggpu_winsys_bo_destroy(struct loonggpu_winsys *ws, struct loonggpu_bo *bo);

/* Page-rounded VA reservations. Arbitrary-order releases are reusable only
 * after successful UNMAP completion. Failure returns UINT64_MAX and errno:
 * ENOMEM for metadata, ENOSPC for no available interval, EINVAL for invalid
 * requests, EOVERFLOW for token exhaustion, or the sticky winsys error.
 * A failed retirement is retained until
 * winsys teardown, and subsequent allocation/bind/EXEC return an error.
 * Resource operations require external synchronization; independent resources
 * share a mutex-protected allocator, never held while waiting for GPU work.
 */
uint64_t loonggpu_winsys_va_alloc(struct loonggpu_winsys *ws, uint64_t size);
uint64_t loonggpu_winsys_va_alloc_shader_address(struct loonggpu_winsys *ws,
                                                 uint64_t size);
uint64_t loonggpu_winsys_va_alloc_replay(struct loonggpu_winsys *ws, uint64_t size,
                                         uint64_t address);
/* Allocate a page-rounded reservation with an explicit power-of-two
 * alignment.  Alignment is part of the client-VA contract; it is not a
 * hint.  The value must be a multiple of the VM page size. */
uint64_t loonggpu_winsys_va_alloc_aligned(struct loonggpu_winsys *ws,
                                          uint64_t size, uint64_t alignment);
/* Reserve an exact client-VA interval.  The address may be zero when the
 * kernel VM permits it; the allocator still owns the interval and the later
 * VM_BIND decides whether the kernel's reserved range accepts the mapping. */
uint64_t loonggpu_winsys_va_alloc_fixed(struct loonggpu_winsys *ws,
                                        uint64_t size, uint64_t alignment,
                                        uint64_t address);
/* Request release, without waiting for a final mapped interval's UNMAP. The
 * address need not be reusable on return, even when no job still owns it. */
void loonggpu_winsys_va_free(struct loonggpu_winsys *ws, uint64_t va, uint64_t size);
/* Resource views can outlive their backing BO. A token prevents a late view
 * destructor from unbinding a newer allocation at the same numerical address. */
uint64_t loonggpu_winsys_va_token(struct loonggpu_winsys *ws, uint64_t va);
void loonggpu_winsys_va_free_token(struct loonggpu_winsys *ws, uint64_t va,
                                 uint64_t size, uint64_t token);
int loonggpu_winsys_error(struct loonggpu_winsys *ws);

/* Three error sources share one negative errno space but not one outcome:
 *
 *  admission  - the ioctl refused the request before any completion was
 *               published.  Validation, capacity and resource-conflict errors
 *               are returned to the caller; nothing becomes sticky.
 *  operation  - the request was admitted and its published completion carries
 *               a terminal error, or a bounded admission wait expired.  The
 *               error stays in the job and resource completion.
 *  VM dead    - the kernel's VM_QUERY snapshot says DEAD/RETIRED, or the VM id
 *               this winsys owns is gone.  Every operation of that VM ends
 *               with the stable LOONGGPU_ERROR_VM_DEAD status; the device is
 *               not lost.
 *  device loss- -EIO/-ENODEV from an admitted operation or a broken completion
 *               observation service.  Only this class becomes sticky winsys
 *               state.
 *
 * -EAGAIN and -ESTALE are internal admission/retry codes.  Mesa retries them
 * a bounded number of times with exponential backoff; they never reach a
 * published fence and never become the caller's final status.
 */
enum loonggpu_error_class {
   LOONGGPU_ERROR_CLASS_NONE = 0,
   LOONGGPU_ERROR_CLASS_ADMISSION,
   LOONGGPU_ERROR_CLASS_OPERATION,
   LOONGGPU_ERROR_CLASS_RETRY,
   LOONGGPU_ERROR_CLASS_VM_DEAD,
   LOONGGPU_ERROR_CLASS_DEVICE_LOST,
};
/* The two observable channels: an ioctl return before publication, and a
 * fence/completion payload after publication.  Their -ETIMEDOUT meaning is
 * deliberately different. */
enum loonggpu_error_channel {
   LOONGGPU_ERROR_ADMISSION_CHANNEL,
   LOONGGPU_ERROR_COMPLETION_CHANNEL,
};
/* Stable terminal status for an operation of a retired/dead VM.  It follows
 * the kernel's dead-VM admission errno and is never device loss. */
#define LOONGGPU_ERROR_VM_DEAD (-ENOENT)
/* Stable terminal status when a bounded admission retry budget is exhausted
 * or a retry code is observed after publication.  Never -EAGAIN/-ESTALE. */
#define LOONGGPU_ERROR_RETRY_EXHAUSTED (-ECANCELED)
/* Admission attempts after the first one (initial attempt + 3 retries). */
#define LOONGGPU_ADMISSION_RETRY_LIMIT 3

bool loonggpu_winsys_error_is_admission_retry(int error);
/* Conservative errno set for an operation-level device loss: -EIO and
 * -ENODEV.  A single -ETIMEDOUT is not proof that the device is wedged. */
bool loonggpu_winsys_error_is_device_loss(int error);

/* Read the kernel VM lifecycle snapshot.  -EOPNOTSUPP means the running
 * kernel does not implement VM_QUERY; treat VM state as unknown, not alive. */
int loonggpu_winsys_vm_status(struct loonggpu_winsys *ws,
                              struct loonggpu_drm_vm_status *status);

/* Why this winsys' VM stopped: the observation that made an error terminal
 * for the VM.  A DEAD/RETIRED VM_QUERY keeps the kernel's own reason and the
 * canonical operation id; a VM id this winsys no longer owns has no snapshot
 * and only the observation errno.  It is a diagnostic record, not an error
 * slot: recording it never becomes sticky, and it never changes the status a
 * caller publishes (a dead VM stays LOONGGPU_ERROR_VM_DEAD, not device loss). */
struct loonggpu_vm_failure {
   /* 0 when the kernel answered VM_QUERY and the fields below are its
    * snapshot; otherwise the observation errno that decided the class:
    * -ENOENT when the VM id is already gone, -EOPNOTSUPP when the running
    * kernel has no VM_QUERY and the state therefore stays unknown. */
   int query_error;
   uint32_t state;      /* DRM_LOONGGPU_VM_STATE_* */
   int32_t reason;      /* DRM_LOONGGPU_VM_DEAD_* */
   int32_t last_error;  /* 0 or a negative errno */
   uint64_t last_op_id; /* most recent failed canonical operation id, or 0 */
};

/* Copy the VM failure recorded when an error was last classified as
 * LOONGGPU_ERROR_CLASS_VM_DEAD.  Returns true and fills @failure once one was
 * recorded, false (leaving @failure untouched) before that.  The record keeps
 * the first observation: the transition is the diagnosis, and later operations
 * of the same VM fail for the same reason.  No ioctl is issued and only the
 * metadata lock is taken, so this is safe from any thread, including one that
 * already holds a job/completion lock.  A kernel without VM_QUERY never records
 * one: unknown VM state is not evidence of a dead VM. */
bool loonggpu_winsys_vm_failure(struct loonggpu_winsys *ws,
                                struct loonggpu_vm_failure *failure);

/* Classification runs the dead-VM probe, which is a VM_QUERY ioctl: callers
 * must not hold the metadata lock, and must not call this from a context that
 * cannot sleep.  Every VM_DEAD classification records the first
 * observation, including direct Vulkan admission failures. */
enum loonggpu_error_class loonggpu_winsys_classify_error(
      struct loonggpu_winsys *ws, int error, enum loonggpu_error_channel channel);
/* Convert an error from one channel into the status a caller may publish:
 * retry codes become LOONGGPU_ERROR_RETRY_EXHAUSTED, a dead VM becomes
 * LOONGGPU_ERROR_VM_DEAD, and device loss is the only class that calls
 * loonggpu_winsys_set_error().  Returns 0 for error == 0. */
int loonggpu_winsys_error_status(struct loonggpu_winsys *ws, int error,
                                 enum loonggpu_error_channel channel);
/* Sleep with exponential backoff and re-query VM/device state before another
 * admission attempt.  @attempt counts retries already performed.  Returns 0
 * when the caller may retry after re-capturing its admission dependencies;
 * otherwise returns the stable terminal status. */
int loonggpu_winsys_admission_retry(struct loonggpu_winsys *ws,
                                    unsigned attempt);
/* Record a device-level unrecoverable error.  A single job's negative status
 * belongs to its job/resource completion instead; do not pass -ETIMEDOUT,
 * -EAGAIN, -ESTALE or an admission-stage -EINVAL here. */
void loonggpu_winsys_set_error(struct loonggpu_winsys *ws, int error);
/* GPU address the hardware must see for client VA @va (from va_alloc). */
uint64_t loonggpu_winsys_gpu_va(struct loonggpu_winsys *ws, uint64_t va);
/* Diagnostic only; exact resource capture still validates VA generations. */
bool loonggpu_winsys_address_contains(struct loonggpu_winsys *ws,
                                      uint64_t address, uint64_t size);
/* Size of the client-VA window; 0 means the kernel exposed no window. */
uint64_t loonggpu_winsys_va_size(const struct loonggpu_winsys *ws);
int loonggpu_winsys_queue_create(struct loonggpu_winsys *ws, uint32_t type,
				 uint32_t priority, uint32_t *queue_id);
int loonggpu_winsys_queue_destroy(struct loonggpu_winsys *ws, uint32_t queue_id);

int loonggpu_winsys_fd(struct loonggpu_winsys *ws);

/* Export/import use the winsys' real GEM object namespace. */
int loonggpu_winsys_bo_export(struct loonggpu_winsys *ws, struct loonggpu_bo *bo,
			      int *fd);
/* Borrows fd and requires the exact exporter object size.  NULL sets errno. */
struct loonggpu_bo *loonggpu_winsys_bo_import(struct loonggpu_winsys *ws, int fd,
					      uint64_t size);
/* Vulkan FD ownership survives the last application BO reference. Resolve
 * an import racing a queued UNMAP or final GEM_CLOSE. */
struct loonggpu_bo *loonggpu_winsys_bo_import_memory(struct loonggpu_winsys *ws,
                                                     int fd, uint64_t size);
/* Import a GEM handle in this file's namespace through PRIME.  The returned
 * BO owns its imported handle; @size is the caller's exact object-size
 * contract and is never inferred from dma-buf fstat metadata. */
struct loonggpu_bo *loonggpu_winsys_bo_import_handle(struct loonggpu_winsys *ws,
						     uint32_t handle,
						     uint64_t size);

int loonggpu_winsys_exec_arrays(struct loonggpu_winsys *ws, uint32_t queue_id,
				   const struct drm_loonggpu_exec_ib *ibs,
				   uint32_t ib_count,
				   const uint32_t *in_syncobjs, uint32_t in_count,
				   const uint32_t *out_syncobjs, uint32_t out_count);
int loonggpu_winsys_exec_arrays_scoped(struct loonggpu_winsys *ws,
					uint32_t queue_id,
					const struct drm_loonggpu_exec_ib *ibs,
					uint32_t ib_count,
					const uint32_t *in_syncobjs, uint32_t in_count,
					const uint32_t *out_syncobjs, uint32_t out_count,
					const struct drm_loonggpu_exec_range *ranges,
					uint32_t range_count);

/* Native sync points, gated by FEATURE_TIMELINE_SYNCS. Signaling a timeline
 * must be externally serialized with increasing points, including aliases.
 * Inputs must already be submitted. Callers retain BOs/VA views through GPU
 * completion; this entry does not yet own asynchronous job resources.
 * Include a private binary output when exact job error status is needed:
 * timeline query/wait alone cannot recover a historical payload error. */
int loonggpu_winsys_exec_syncs(struct loonggpu_winsys *ws, uint32_t queue_id, uint32_t exec_flags,
                             const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
                             const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                             const struct drm_loonggpu_sync *outputs, uint32_t out_count);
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
					      uint32_t range_count);

/* Managed native EXEC: capture every command/data view before publishing.
 * Both policies retain BO/VA owners, respect CPU leases and order against
 * installation/retirement of the same VA/token. EXPLICIT adds no data-hazard
 * inputs: the frontend supplies queue order and application dependencies.
 * IMPLICIT additionally serializes conflicting READ/WRITE access to the same
 * canonical BO, including aliases. It is conservative over the whole BO and
 * must not be selected by an explicit API merely to keep resources alive.
 * Captured hazards own their completion handles through kernel input capture.
 * A conflicting earlier submit whose output is not yet published is waited
 * for at admission, with the metadata lock released. Its rejection propagates
 * to dependents; independent resources can still submit. This waits for ioctl
 * publication, not GPU completion, but inherits synchronous bind's admission
 * latency when that bind is a dependency and the kernel does not advertise
 * FEATURE_ASYNC_BIND.
 * At most 15 caller outputs: the sixteenth slot is a private exact completion.
 * The caller vector is bounded by the queried native capacity (16 or 4096).
 * Its union with captured hazards/external input may exceed that bound:
 * tracked zero-IB joins preserve exact descriptors and feed the final job.
 * No extra CPU completion wait or sync-file merge is used for this union.
 * Preparation/first-join failure rolls back admission; failure after any
 * accepted join loses the device without admitting application IBs/outputs.
 * Kernel admission can still contend with a synchronous VM_BIND (no
 * FEATURE_ASYNC_BIND advertised).
 * On success job has one caller reference, independently of the worker owner.
 * Destroying it early is nonblocking and does not release in-flight resources.
 */
int loonggpu_winsys_submit(struct loonggpu_winsys *ws, uint32_t queue_id,
                          enum loonggpu_submit_sync_policy policy,
                          const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
                          const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                          const struct drm_loonggpu_sync *outputs, uint32_t out_count,
                          const struct loonggpu_resource_view *views, uint32_t view_count,
                          struct loonggpu_job **job);
/* Gallium puts private binary signals from accepted local jobs first. */
int loonggpu_winsys_submit_ordered(struct loonggpu_winsys *ws, uint32_t queue,
                          uint32_t local_count,
                          const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
                          const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                          const struct drm_loonggpu_sync *outputs, uint32_t out_count,
                          const struct loonggpu_resource_view *views, uint32_t view_count,
                          struct loonggpu_job **out);
/* Vulkan's host fallback on another queue can hold a transient CPU lease.
 * Wait for conflicting local leases before capturing and submitting an EXEC.
 * Views must enumerate all mappings reachable by the IB (including indirect
 * shader accesses). A scope may include the entire captured mapping for each
 * view, including when its byte extent is unspecified. */
int loonggpu_winsys_submit_explicit(struct loonggpu_winsys *ws, uint32_t queue_id,
                          const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
                          const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                          const struct drm_loonggpu_sync *outputs, uint32_t out_count,
                          const struct loonggpu_resource_view *views, uint32_t view_count,
                          struct loonggpu_job **job);
/* IMPLICIT policy plus dma-buf reservation handoff for imported/exported BOs.
 * The caller must exclude competing external submissions/publications from
 * dependency snapshot until completion publication (including BO export).
 * No winsys-local mutex can provide that cross-process/cross-driver exclusion.
 * READ waits writers; WRITE waits readers and writers. Aliases are coalesced
 * with strongest access, and external dependencies consume one input slot.
 * Returns an admission error with *job == NULL before application submission. On accepted
 * work returns 0 and a live *job even when *publication_error is negative:
 * in that case keep external exclusion until successful job retirement or
 * independently established recovery. Never retry that accepted EXEC.
 * This bridge does not enable foreign CPU leases or prove fault DMA-stop.
 */
int loonggpu_winsys_submit_implicit(struct loonggpu_winsys *ws, uint32_t queue_id,
                          const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
                          const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                          const struct drm_loonggpu_sync *outputs, uint32_t out_count,
                          const struct loonggpu_resource_view *views, uint32_t view_count,
                          struct loonggpu_job **job, int *publication_error);
/* Bounded batch of distinct whole reservations; NULL bo selects UNMAP.
 * Empty batches are ordered sync-only jobs. No subrange or REPLACE operation.
 * The bound matches the kernel VM_BIND operation limit.
 */
#define LOONGGPU_WINSYS_BIND_MAX_OPS 1024
struct loonggpu_bind {
   struct loonggpu_bo *bo;
   uint64_t offset;
   struct loonggpu_resource_view view;
};
int loonggpu_winsys_bind_batch_submit(struct loonggpu_winsys *ws,
                                     const struct loonggpu_bind *binds, uint32_t count,
                                     const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                                     const struct drm_loonggpu_sync *outputs, uint32_t out_count,
                                     struct loonggpu_job **job);
/* Managed MAP/UNMAP (single-view wrapper and batch), using the same completion and resource owner
 * service as EXEC. A NULL BO selects UNMAP; offset must then be zero. MAP uses
 * the whole page-rounded reservation. The view token is mandatory.
 *
 * No userspace completion wait is added. Each request asks for asynchronous
 * admission (DRM_LOONGGPU_VM_BIND_ASYNC) exactly when the device query
 * advertises DRM_LOONGGPU_FEATURE_ASYNC_BIND, and otherwise keeps the
 * synchronous contract where the ioctl returns after the PTE installation. The
 * capability bit is a per-request gate, not a mode: a kernel without it rejects
 * the flag with -EINVAL, so the default kernel behaviour is unchanged. Native
 * timeline capability alone does not imply asynchronous kernel admission.
 * An accepted MAP may immediately be captured by managed EXEC, whose kernel
 * mapping dependency orders installation. Accepted UNMAP prevents new captures
 * but keeps the address occupied until exact completion and all owners retire.
 * A bind is treated as a write and is chained after conflicting managed jobs.
 * The caller retains input/output sync handles through return. At most 15
 * outputs; input-capacity overflow is rejected before ioctl admission.
 * ENOMEM denotes preparation memory exhaustion before VM_BIND admission;
 * backend VM_BIND ENOMEM is normalized to ENOSPC (binding capacity), without
 * identifying which kernel allocator failed. Other errors retain their code.
 * This applies to batch and managed MAP wrappers too, not completion payloads.
 */
int loonggpu_winsys_bind_submit(struct loonggpu_winsys *ws,
                               struct loonggpu_bo *bo, uint64_t offset,
                               struct loonggpu_resource_view view,
                               const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                               const struct drm_loonggpu_sync *outputs, uint32_t out_count,
                               struct loonggpu_job **job);
/* Admit a MAP and transfer completion observation/retirement to the winsys.
 * Success means admission only. Subsequent managed EXEC captures the exact
 * MAP dependency; late errors make winsys_error sticky and retain resources.
 * CPU mmap/initialization does not require a GPU page-table installation;
 * callers must still synchronize CPU access against actual GPU data users.
 * Releasing BO/VA owners while the MAP is pending is safe and nonblocking.
 * Kernel admission may block in the default synchronous/fallback mode.
 */
int loonggpu_winsys_bind_managed(struct loonggpu_winsys *ws,
                                struct loonggpu_bo *bo, uint64_t offset,
                                struct loonggpu_resource_view view);
/* Relative timeout; 0 polls, UINT64_MAX has no application deadline. Completion and
 * retirement are distinct: a successful execution may fail later UNMAP.
 * Failure/unknown completion preserves resources to VM/file teardown.
 * Return 0 when the observation is resolved and write its result to *status;
 * timeout/invalid arguments/winsys loss are separate return errors, leaving
 * *status alone. Pending waits recheck shared loss at most every 100 ms of
 * sleeping time (subject to host scheduling), without extending the original
 * deadline. Loss interruption does not cancel the job or retire its owners;
 * later exact completion/retirement remains queryable and takes precedence.
 * This distinguishes a payload -ETIME from a CPU wait timeout.
 * Job handles may outlive winsys teardown; stop submitters before destroying
 * winsys. Teardown cancels observation without waiting for pending producers.
 */
int loonggpu_job_wait(struct loonggpu_job *job, uint64_t timeout_ns, int *status);
int loonggpu_job_wait_retired(struct loonggpu_job *job, uint64_t timeout_ns, int *status);
void loonggpu_job_get(struct loonggpu_job *job);
void loonggpu_job_destroy(struct loonggpu_job *job);

int loonggpu_winsys_syncobj_create(struct loonggpu_winsys *ws, uint32_t *handle);
void loonggpu_winsys_syncobj_destroy(struct loonggpu_winsys *ws, uint32_t handle);
/*
 * @timeout_nsec is relative to now (Vulkan's semantics): 0 polls and
 * UINT64_MAX waits without a timeout.  The ioctl layer converts it to the
 * absolute CLOCK_MONOTONIC deadline the kernel expects.
 */
int loonggpu_winsys_syncobj_wait(struct loonggpu_winsys *ws, uint32_t handle,
				 uint64_t timeout_nsec);

#endif /* LOONGGPU_WINSYS_H */
