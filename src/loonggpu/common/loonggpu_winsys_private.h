/* SPDX-License-Identifier: MIT */
#ifndef LOONGGPU_WINSYS_PRIVATE_H
#define LOONGGPU_WINSYS_PRIVATE_H

#include "loonggpu_winsys.h"
#include <stdatomic.h>

/* Wait cancellation only, never an exact job result or DMA-retirement proof.
 * Independent storage lets caller job references outlive winsys teardown. */
struct loonggpu_loss {
   atomic_uint references;
   atomic_int error;
};
struct loonggpu_loss *loonggpu_winsys_loss_get(struct loonggpu_winsys *ws);
void loonggpu_winsys_loss_put(struct loonggpu_loss *loss);

/* Submission preparation owns complete bound views, identified by their
 * allocation token. This pins userspace owners, not kernel PTEs separately.
 * Duplicate entries are coalesced. All entries are acquired atomically. */
struct loonggpu_resources;
/* Private immutable syncobj owner; refs and publication state use ws->lock.
 * Resource dependencies may outlive the producing job's retirement. */
struct loonggpu_completion {
   uint32_t handle;
   unsigned references;
   bool resolved;
   int admission_error;
};
int loonggpu_winsys_completion_create(struct loonggpu_winsys *ws,
                                      struct loonggpu_completion **out);
void loonggpu_winsys_completion_resolve(struct loonggpu_winsys *ws,
                                       struct loonggpu_completion *completion, int error);
void loonggpu_winsys_completion_put(struct loonggpu_winsys *ws,
                                   struct loonggpu_completion *completion);
int loonggpu_winsys_resources_wait_published(struct loonggpu_resources *resources);
/* The ioctl has captured dependency fences; its input handles can be released. */
void loonggpu_winsys_resources_inputs_captured(struct loonggpu_resources *resources);
#define LOONGGPU_WINSYS_MAX_HAZARD_INPUTS 16
/* Prepare an entire batch atomically. Busy protects each distinct owned
 * interval during ioctl admission. No metadata lock crosses that ioctl. */
int loonggpu_winsys_bind_prepare(struct loonggpu_winsys *ws,
                                const struct loonggpu_bind *binds, uint32_t count,
                                struct drm_loonggpu_vm_bind_op *op,
                                struct loonggpu_resources **out);
/* Resolve admission: successful sets are consumed by completion retirement;
 * rejected sets are rolled back, uncertain failures retained until teardown. */
void loonggpu_winsys_bind_admitted(struct loonggpu_resources *resources, int error);
/* No VM_BIND ioctl was attempted: rollback without uncertain-DMA retention. */
void loonggpu_winsys_bind_cancel(struct loonggpu_resources *resources);
/* One conversion point for a VM_BIND request: the capability-gated request
 * flags plus the sync ABI choice - native drm_loonggpu_sync descriptors when
 * FEATURE_TIMELINE_SYNCS is advertised, legacy handle arrays otherwise.  A
 * descriptor set the legacy ABI cannot express (a timeline point, or more than
 * 16 entries on one side) is refused with -EOPNOTSUPP instead of being
 * silently degraded.  Managed MAP/UNMAP and retirement UNMAP both pass through
 * here, so no VM_BIND request can bypass the capability gate. */
int loonggpu_winsys_vm_bind(struct loonggpu_winsys *ws, bool request_async,
                            const struct drm_loonggpu_vm_bind_op *ops, uint32_t op_count,
                            const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                            const struct drm_loonggpu_sync *outputs, uint32_t out_count);
int loonggpu_winsys_resources_acquire(struct loonggpu_winsys *ws,
                                    const struct loonggpu_resource_view *views,
                                    uint32_t count, struct loonggpu_resources **out);
/* Production capture variant. @completion is the new job's private binary
 * completion; mapping dependencies are always captured, while data-hazard
 * inputs follow @policy. This selection never relaxes resource ownership.
 * @max_hazards bounds capture storage, independently of a single ioctl.
 * EXEC folds larger dependency unions into tracked joins; VM_BIND still
 * supplies its native bound. Growth is checked before allocation. */
/* One sync contract per winsys instance; see winsys_submit(). */
bool loonggpu_winsys_policy_check(struct loonggpu_winsys *ws,
                                  enum loonggpu_submit_sync_policy policy);
void loonggpu_winsys_policy_commit(struct loonggpu_winsys *ws,
                                   enum loonggpu_submit_sync_policy policy);

/* True when an IMPLICIT submit that also waits on an external producer writes
 * a BO an outstanding submission also writes: the R03 cycle shape. */
bool loonggpu_winsys_implicit_cycle(
                                    struct loonggpu_winsys *ws,
                                    const struct loonggpu_resource_view *views,
                                    uint32_t count,
                                    const struct drm_loonggpu_sync *inputs,
                                    uint32_t in_count);
int loonggpu_winsys_resources_acquire_hazards(
                                    struct loonggpu_winsys *ws,
                                    const struct loonggpu_resource_view *views,
                                    uint32_t count, struct loonggpu_completion *completion,
                                    uint32_t max_hazards, enum loonggpu_submit_sync_policy policy,
                                    uint64_t cpu_lease_timeout_ns,
                                    struct loonggpu_resources **out);
uint32_t loonggpu_winsys_resources_hazard_count(
                                    const struct loonggpu_resources *resources);
uint32_t loonggpu_winsys_resources_hazard_handle(
                                    const struct loonggpu_resources *resources,
                                    uint32_t index);

/* A captured resource set pins these canonical GEM handles through handoff.
 * Each external BO occurs once with the union of all alias access intents. */
struct loonggpu_external_bo {
   uint32_t handle, access;
   /* Exact exported reservation fence; owned by the handoff batch. */
   uint32_t input;
   int fd;
};
int loonggpu_winsys_resources_external(struct loonggpu_resources *resources,
                                      struct loonggpu_external_bo **bos,
                                      uint32_t *count);
struct loonggpu_dmabuf_batch {
   struct loonggpu_external_bo *bos;
   uint32_t count;
};
int loonggpu_dmabuf_prepare(struct loonggpu_winsys *ws,
                            struct loonggpu_resources *resources,
                            struct loonggpu_dmabuf_batch *batch);
int loonggpu_dmabuf_publish(struct loonggpu_winsys *ws,
                            struct loonggpu_dmabuf_batch *batch, uint32_t done);
void loonggpu_dmabuf_finish(struct loonggpu_winsys *ws,
                            struct loonggpu_dmabuf_batch *batch);

/* Internal submission-owner API. Release only after safe completion.
 * The job completion path owns this decision; no ioctl-return, elapsed-time or signaled-only inference is valid.
 * May perform blocking UNMAP: keep it off the completion notification thread.
 * After release inspect winsys_error before relying on VA reuse. All resource
 * sets must be released before winsys destruction; teardown discards leftovers.
 */
/* Return only this resource set's retirement error.  A sticky winsys error
 * from another job must not taint an otherwise successful retirement. */
int loonggpu_winsys_resources_release(struct loonggpu_resources *resources);
/* EXEC rejected before acceptance: drop capture refs and enqueue final UNMAP
 * on the idle worker. Never report enqueue as completed resource retirement.
 * VM_BIND cancellation must use bind_cancel/admitted to restore its state. */
void loonggpu_winsys_resources_cancel(struct loonggpu_resources *resources);
uint32_t loonggpu_winsys_resources_exec_ranges(
   const struct loonggpu_resources *set, struct drm_loonggpu_exec_range *ranges);
bool loonggpu_winsys_resources_cover(struct loonggpu_resources *resources,
                                    const struct drm_loonggpu_exec_ib *ibs, uint32_t count);
int loonggpu_winsys_bind_prepare_hazards(
                                struct loonggpu_winsys *ws,
                                const struct loonggpu_bind *binds, uint32_t count,
                                struct drm_loonggpu_vm_bind_op *op,
                                struct loonggpu_completion *completion, uint32_t max_hazards,
                                struct loonggpu_resources **out);
struct loonggpu_submit;
struct loonggpu_submit *loonggpu_winsys_submit_context(struct loonggpu_winsys *ws);
struct loonggpu_submit *loonggpu_submit_create(struct loonggpu_winsys *ws);
void loonggpu_submit_destroy(struct loonggpu_submit *submit);

#endif
