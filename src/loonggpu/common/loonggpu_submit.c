/* SPDX-License-Identifier: MIT */
/* Native EXEC completion and resource retirement have independent consumers. */
#include "loonggpu_winsys_private.h"
#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <time.h>
#include <unistd.h>

struct loonggpu_job {
   struct loonggpu_job *next;
   struct loonggpu_resources *resources;
   uint32_t done;
   struct loonggpu_completion *completion;
   struct loonggpu_loss *loss;
   atomic_uint references;
   pthread_mutex_t lock;
   pthread_cond_t changed;
   bool completed, retired;
   int status, retire_status;
};

struct loonggpu_submit {
   struct loonggpu_winsys *ws;
   int fd, event;
   pthread_mutex_t lock;
   pthread_cond_t changed;
   pthread_t observer, reaper;
   atomic_uint_fast64_t scans;
   bool stop;
   struct loonggpu_job *pending, *retained;
   struct loonggpu_job *retire_head, **retire_tail;
};

void loonggpu_job_get(struct loonggpu_job *job)
{
   atomic_fetch_add_explicit(&job->references, 1, memory_order_relaxed);
}

void loonggpu_job_destroy(struct loonggpu_job *job)
{
   if (!job || atomic_fetch_sub_explicit(&job->references, 1, memory_order_acq_rel) != 1)
      return;
   pthread_cond_destroy(&job->changed);
   pthread_mutex_destroy(&job->lock);
   loonggpu_winsys_loss_put(job->loss);
   free(job);
}

static void job_complete(struct loonggpu_job *job, int status)
{
   pthread_mutex_lock(&job->lock);
   if (!job->completed) {
      job->completed = true;
      job->status = status;
   }
   pthread_cond_broadcast(&job->changed);
   pthread_mutex_unlock(&job->lock);
}

static void job_retired(struct loonggpu_job *job, int status)
{
   pthread_mutex_lock(&job->lock);
   job->retired = true;
   job->retire_status = status;
   pthread_cond_broadcast(&job->changed);
   pthread_mutex_unlock(&job->lock);
}

static int job_wait(struct loonggpu_job *job, uint64_t timeout, bool retired, int *status)
{
   if (!job || !status)
      return -EINVAL;
   int ret = 0;
   int64_t ns = timeout ? loonggpu_drm_timeout_to_abs(timeout) : 0;
   pthread_mutex_lock(&job->lock);
   while (retired ? !job->retired : !job->completed) {
      ret = atomic_load_explicit(&job->loss->error, memory_order_acquire);
      if (ret) break;
      if (!timeout) { ret = -ETIME; break; }
      /* A loss source may own the metadata/service lock. Do not invert that
       * order by locking every job to wake it: bound each sleeping slice.
       * Keep the caller's original absolute deadline across all slices. */
      int64_t slice = loonggpu_drm_timeout_to_abs(100000000);
      if (slice > ns) slice = ns;
      struct timespec deadline = {.tv_sec = slice / 1000000000,
                                  .tv_nsec = slice % 1000000000};
      int error = pthread_cond_timedwait(&job->changed, &job->lock, &deadline);
      if (error && error != ETIMEDOUT) { ret = -error; break; }
      if (error == ETIMEDOUT && slice == ns) { ret = -ETIME; break; }
   }
   if (!ret)
      *status = retired ? job->retire_status : job->status;
   pthread_mutex_unlock(&job->lock);
   return ret;
}

int loonggpu_job_wait(struct loonggpu_job *job, uint64_t timeout_ns, int *status)
{ return job_wait(job, timeout_ns, false, status); }
int loonggpu_job_wait_retired(struct loonggpu_job *job, uint64_t timeout_ns, int *status)
{ return job_wait(job, timeout_ns, true, status); }

static struct loonggpu_job *job_create(struct loonggpu_winsys *ws)
{
   struct loonggpu_job *job = calloc(1, sizeof(*job));
   pthread_condattr_t attr;
   if (!job)
      return NULL;
   atomic_init(&job->references, 1);
   if (pthread_mutex_init(&job->lock, NULL)) goto free_job;
   if (pthread_condattr_init(&attr)) goto free_mutex;
   int ret = pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
   if (!ret) ret = pthread_cond_init(&job->changed, &attr);
   pthread_condattr_destroy(&attr);
   if (!ret) {
      job->loss = loonggpu_winsys_loss_get(ws);
      return job;
   }
free_mutex:
   pthread_mutex_destroy(&job->lock);
free_job:
   free(job);
   return NULL;
}

static void submit_wake(struct loonggpu_submit *submit)
{
   uint64_t value = 1;
   /* EAGAIN means the counter is already readable. This fd remains private
    * and live until both consumers have joined. */
   while (write(submit->event, &value, sizeof(value)) < 0 && errno == EINTR)
      ;
}

/* Caller holds the manager and job locks. */
static void job_retain_status_locked(struct loonggpu_submit *submit,
                                     struct loonggpu_job *job, int status)
{
   job->completed = job->retired = true;
   job->status = job->retire_status = status;
   pthread_cond_broadcast(&job->changed);
   job->next = submit->retained;
   submit->retained = job;
}

/* A retry code from an admission ioctl is internal: sleep with exponential
 * backoff, re-query VM/device state, and re-capture the publication
 * dependencies before the next attempt.  Returns 0 to retry, or the stable
 * terminal status. */
static int admission_retry_wait(struct loonggpu_winsys *ws,
                                struct loonggpu_resources *resources,
                                unsigned *attempt)
{
   int ret = loonggpu_winsys_admission_retry(ws, *attempt);

   if (ret)
      return ret;
   (*attempt)++;
   return loonggpu_winsys_resources_wait_published(resources);
}

static void *observe_jobs(void *arg)
{
   struct loonggpu_submit *submit = arg;
   for (;;) {
      struct pollfd p = {.fd = submit->event, .events = POLLIN};
      int ret;
      do { ret = poll(&p, 1, -1); } while (ret < 0 && errno == EINTR);
      int error = ret < 0 ? -errno : p.revents & (POLLERR | POLLHUP | POLLNVAL) ? -EIO : 0;
      uint64_t count;
      if (!error) {
         do { ret = read(submit->event, &count, sizeof(count)); } while (ret < 0 && errno == EINTR);
         if (ret < 0 && errno != EAGAIN) error = -errno;
      }
      pthread_mutex_lock(&submit->lock);
      if (submit->stop) {
         pthread_mutex_unlock(&submit->lock);
         break;
      }
      atomic_fetch_add_explicit(&submit->scans, 1, memory_order_relaxed);
      struct loonggpu_job **link = &submit->pending;
      while (*link) {
         struct loonggpu_job *job = *link;
         int status = 0;
         /* A notification wakes the entire list. Poll private completions
          * before exporting sync files. Inspect every terminal payload
          * (including errors) and fall back to inspection on poll failure. */
         if (!error && job->next &&
             loonggpu_drm_syncobj_wait(submit->fd, job->done, 0, false) == -ETIME) {
            link = &job->next;
            continue;
         }
         int inspection = error ? error : loonggpu_drm_syncobj_status(submit->fd, job->done, &status);
         if (!inspection && !status) { link = &job->next; continue; }
         *link = job->next;
         if (inspection || status < 0) {
            /* A waiter for this job must see its terminal status even when
             * the same observation also publishes device-wide loss. */
            pthread_mutex_lock(&job->lock);
            if (inspection) {
               status = inspection;
               loonggpu_winsys_set_error(submit->ws, inspection);
            } else {
               status = loonggpu_winsys_error_status(submit->ws, status,
                                                     LOONGGPU_ERROR_COMPLETION_CHANNEL);
            }
            job_retain_status_locked(submit, job, status);
            pthread_mutex_unlock(&job->lock);
         } else {
            job_complete(job, 0);
            job->next = NULL;
            *submit->retire_tail = job;
            submit->retire_tail = &job->next;
            pthread_cond_signal(&submit->changed);
         }
      }
      if (error) {
         /* The private completion eventfd failed: no fence can ever be
          * observed through this service again.  That is device-level loss of
          * the winsys, not a per-job operation status. */
         loonggpu_winsys_set_error(submit->ws, error);
         submit->stop = true;
         pthread_cond_broadcast(&submit->changed);
      }
      pthread_mutex_unlock(&submit->lock);
      if (error) break;
   }
   return NULL;
}

static void *retire_jobs(void *arg)
{
   struct loonggpu_submit *submit = arg;
   pthread_mutex_lock(&submit->lock);
   for (;;) {
      while (!submit->stop && !submit->retire_head)
         pthread_cond_wait(&submit->changed, &submit->lock);
      if (submit->stop) break;
      struct loonggpu_job *job = submit->retire_head;
      submit->retire_head = job->next;
      if (!submit->retire_head) submit->retire_tail = &submit->retire_head;
      pthread_mutex_unlock(&submit->lock);
      int release_status = loonggpu_winsys_resources_release(job->resources);
      job->resources = NULL;
      loonggpu_winsys_completion_put(submit->ws, job->completion);
      job->completion = NULL;
      job_retired(job, release_status);
      loonggpu_job_destroy(job); /* Consumer's reference. */
      pthread_mutex_lock(&submit->lock);
   }
   pthread_mutex_unlock(&submit->lock);
   return NULL;
}

struct loonggpu_submit *loonggpu_submit_create(struct loonggpu_winsys *ws)
{
   struct loonggpu_submit *submit = calloc(1, sizeof(*submit));
   if (!submit) return NULL;
   submit->ws = ws;
   submit->fd = loonggpu_winsys_fd(ws);
   atomic_init(&submit->scans, 0);
   submit->event = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
   if (submit->event < 0) goto free_submit;
   if (pthread_mutex_init(&submit->lock, NULL)) goto close_event;
   if (pthread_cond_init(&submit->changed, NULL)) goto free_mutex;
   submit->retire_tail = &submit->retire_head;
   if (pthread_create(&submit->observer, NULL, observe_jobs, submit)) goto free_cond;
   if (pthread_create(&submit->reaper, NULL, retire_jobs, submit)) {
      pthread_mutex_lock(&submit->lock); submit->stop = true; pthread_mutex_unlock(&submit->lock);
      submit_wake(submit);
      pthread_join(submit->observer, NULL);
      goto free_cond;
   }
   return submit;
free_cond:
   pthread_cond_destroy(&submit->changed);
free_mutex:
   pthread_mutex_destroy(&submit->lock);
close_event:
   close(submit->event);
free_submit:
   free(submit);
   return NULL;
}

void loonggpu_submit_destroy(struct loonggpu_submit *submit)
{
   if (!submit) return;
   /* Caller has stopped submitters. Unstarted work goes to VM/file cleanup.
    * An active retirement can still block in synchronous VM_BIND admission
    * behind an input producer; the later checked wait does not bound that
    * ioctl. Joining it preserves ownership until the operation returns. */
   pthread_mutex_lock(&submit->lock);
   submit->stop = true;
   pthread_cond_broadcast(&submit->changed);
   pthread_mutex_unlock(&submit->lock);
   submit_wake(submit);
   pthread_join(submit->observer, NULL);
   pthread_join(submit->reaper, NULL);
   struct loonggpu_job *lists[] = {submit->pending, submit->retire_head, submit->retained};
   for (unsigned i = 0; i < 3; i++) {
      struct loonggpu_job *job = lists[i];
      while (job) {
         struct loonggpu_job *next = job->next;
         /* The ws resource registry survives until VM/file teardown. */
         job->resources = NULL;
         loonggpu_winsys_completion_put(submit->ws, job->completion);
         job->completion = NULL;
         job_complete(job, -ECANCELED);
         if (i != 2) job_retired(job, -ECANCELED);
         loonggpu_job_destroy(job);
         job = next;
      }
   }
   close(submit->event);
   pthread_cond_destroy(&submit->changed);
   pthread_mutex_destroy(&submit->lock);
   free(submit);
}

static void job_enqueue(struct loonggpu_submit *submit, struct loonggpu_job *job,
                        uint_fast64_t scans, struct loonggpu_job **out)
{
   atomic_fetch_add_explicit(&job->references, 1, memory_order_relaxed);
   pthread_mutex_lock(&submit->lock);
   /* Only a scan between registration and publication could have consumed
    * this job's notification without seeing it. A reader still waiting
    * for this lock will see the job on its normal scan. */
   bool rescan = scans != atomic_load_explicit(&submit->scans, memory_order_relaxed);
   if (submit->stop) {
      int error = loonggpu_winsys_error(submit->ws);
      /* Submission service already stopped: no completion will be observed,
       * so publish the terminal service status directly. */
      pthread_mutex_lock(&job->lock);
      job_retain_status_locked(submit, job, error ? error : -EIO);
      pthread_mutex_unlock(&job->lock);
   } else {
      job->next = submit->pending;
      submit->pending = job;
   }
   pthread_mutex_unlock(&submit->lock);
   *out = job;
   if (rescan)
      submit_wake(submit);
}

/* The advertised limit applies to exact descriptors, never a lossy fence merge.
 * Keep small submissions on stack; larger vectors are private until ioctl capture. */
struct loonggpu_input_list {
   struct drm_loonggpu_sync small[LOONGGPU_WINSYS_MAX_HAZARD_INPUTS];
   struct drm_loonggpu_sync *data;
};
static uint32_t input_limit(struct loonggpu_winsys *ws)
{
   return (loonggpu_winsys_info(ws)->features & DRM_LOONGGPU_FEATURE_LARGE_SYNC_INPUTS) ?
      DRM_LOONGGPU_MAX_SYNC_INPUTS : LOONGGPU_WINSYS_MAX_HAZARD_INPUTS;
}
static int input_list_init(struct loonggpu_input_list *list, uint32_t count,
                           uint32_t limit)
{
   /* Raw lists may overlap. Bound storage here, then enforce the distinct
    * input limit while merging, before either ioctl can be admitted. */
   if (count > limit) count = limit;
   list->data = count > LOONGGPU_WINSYS_MAX_HAZARD_INPUTS ?
      calloc(count, sizeof(*list->data)) : list->small;
   return list->data ? 0 : -ENOMEM;
}
static void input_list_finish(struct loonggpu_input_list *list)
{
   if (list->data != list->small) free(list->data);
}

static int merge_hazard_inputs(const struct drm_loonggpu_sync *inputs,
                               uint32_t in_count,
                               const struct loonggpu_resources *resources,
                               struct drm_loonggpu_sync *merged,
                               uint32_t *merged_count, uint32_t limit)
{
   uint32_t count = 0;
   uint32_t hazards = loonggpu_winsys_resources_hazard_count(resources);

   /* Equality includes the timeline point and flags: even points on the
    * same handle may carry different errors and must remain separate. */
   for (uint32_t i = 0; i < in_count + hazards; i++) {
      struct drm_loonggpu_sync dep = i < in_count ? inputs[i] :
         (struct drm_loonggpu_sync) {
            .handle = loonggpu_winsys_resources_hazard_handle(resources, i - in_count),
         };
      bool duplicate = false;

      for (uint32_t j = 0; j < count; j++)
         if (merged[j].handle == dep.handle &&
             merged[j].flags == dep.flags && merged[j].point == dep.point) {
            duplicate = true;
            break;
         }
      if (duplicate)
         continue;
      if (count == limit)
         return -E2BIG;
      merged[count++] = dep;
   }
   *merged_count = count;
   return 0;
}

/* Each join is an ordinary tracked zero-IB job. It reads no application
 * storage and publishes only a private binary handle. Ping-pong handles keep
 * the predecessor separate from the new output; the kernel captures each
 * selected fence before a handle can be reused or destroyed. */
struct loonggpu_input_fan_in {
   uint32_t handles[2];
   bool accepted;
};

static void input_fan_in_finish(struct loonggpu_winsys *ws,
                               struct loonggpu_input_fan_in *fan_in)
{
   for (unsigned i = 0; i < 2; i++)
      if (fan_in->handles[i])
         loonggpu_winsys_syncobj_destroy(ws, fan_in->handles[i]);
}

static int winsys_submit(struct loonggpu_winsys *ws, uint32_t queue,
                          enum loonggpu_submit_sync_policy policy,
                          const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
                          const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                          const struct drm_loonggpu_sync *outputs, uint32_t out_count,
                          const struct loonggpu_resource_view *views, uint32_t view_count,
                          struct loonggpu_job **out, int *publication_error,
                          bool internal_join, bool complete_views,
                          uint64_t cpu_lease_timeout_ns, uint32_t local_count);

static int fold_resource_inputs(struct loonggpu_winsys *ws, uint32_t queue,
                                 struct drm_loonggpu_sync *inputs, uint32_t *count,
                                 struct loonggpu_input_fan_in *fan_in)
{
   const uint32_t limit = input_limit(ws);
   if (*count <= limit)
      return 0;
   for (unsigned i = 0; i < 2; i++) {
      int ret = loonggpu_winsys_syncobj_create(ws, &fan_in->handles[i]);
      if (ret) return ret;
   }
   unsigned next = 0;
   while (*count > limit) {
      struct drm_loonggpu_sync output = {.handle = fan_in->handles[next]};
      struct loonggpu_job *join = NULL;
      /* The recursive managed submit has no resource views, hence no extra
       * mapping/data hazards and no further folding. Track exact failures
       * through the same observer as any other accepted job. */
      /* The join is bookkeeping on this VM, not a frontend submission: it must
       * neither be refused by the latched policy nor latch one itself. */
      int ret = winsys_submit(ws, queue, LOONGGPU_SUBMIT_EXPLICIT,
         NULL, 0, inputs + *count - limit, limit, &output, 1, NULL, 0, &join,
         NULL, true, false, 0, 0);
      if (ret) return ret;
      fan_in->accepted = true;
      loonggpu_job_destroy(join);
      *count -= limit;
      inputs[(*count)++] = output;
      next ^= 1;
   }
   return 0;
}

/* Build an explicit EXEC scope only when every captured view names an exact
 * byte span. Older callers use size == 0 to mean the complete mapping, whose
 * extent is intentionally left on the conservative whole-VM path. The scope
 * is an admission hint and is still checked against every IB by the kernel. */
static uint32_t build_exec_scope(const struct loonggpu_resource_view *views,
					uint32_t view_count,
					uint32_t page_size,
					struct drm_loonggpu_exec_range *ranges)
{
	uint32_t count = 0;

	if (!views || !view_count || !page_size || (page_size & (page_size - 1)) ||
		(view_count > DRM_LOONGGPU_EXEC_SCOPE_MAX_RANGES))
		return 0;
	for (uint32_t i = 0; i < view_count; i++) {
		uint64_t addr, end, raw_end;

		if (!views[i].size || views[i].offset > UINT64_MAX - views[i].va ||
		    views[i].size > UINT64_MAX - (views[i].va + views[i].offset))
			return 0;
		addr = (views[i].va + views[i].offset) & ~((uint64_t)page_size - 1);
		raw_end = views[i].va + views[i].offset + views[i].size;
		if (raw_end > UINT64_MAX - (page_size - 1))
			return 0;
		end = (raw_end + page_size - 1) & ~((uint64_t)page_size - 1);
		if (end <= addr)
			return 0;
		ranges[count] = (struct drm_loonggpu_exec_range){
			.addr = addr, .range = end - addr};
		for (uint32_t j = count; j && ranges[j].addr < ranges[j - 1].addr; j--) {
			struct drm_loonggpu_exec_range tmp = ranges[j];
			ranges[j] = ranges[j - 1];
			ranges[j - 1] = tmp;
		}
		count++;
	}
	/* Merge sorted overlap/adjacency so the kernel receives a normalized set. */
	uint32_t out = 0;
	for (uint32_t i = 0; i < count; i++) {
		uint64_t end = ranges[i].addr + ranges[i].range;
		if (out && ranges[i].addr <= ranges[out - 1].addr + ranges[out - 1].range) {
			uint64_t old_end = ranges[out - 1].addr + ranges[out - 1].range;
			if (end > old_end)
				ranges[out - 1].range = end - ranges[out - 1].addr;
			continue;
		}
		ranges[out++] = ranges[i];
	}
	return out;
}

static int winsys_submit(struct loonggpu_winsys *ws, uint32_t queue,
                          enum loonggpu_submit_sync_policy policy,
                          const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
                          const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                          const struct drm_loonggpu_sync *outputs, uint32_t out_count,
                          const struct loonggpu_resource_view *views, uint32_t view_count,
                          struct loonggpu_job **out, int *publication_error,
                          bool internal_join, bool complete_views,
                          uint64_t cpu_lease_timeout_ns, uint32_t local_count)
{
   struct loonggpu_dmabuf_batch external = {0};
   struct loonggpu_input_list input_list = {0};
   bool admission_attempted = false;
   struct loonggpu_input_fan_in fan_in = {0};
	struct drm_loonggpu_exec_range exec_ranges[DRM_LOONGGPU_EXEC_SCOPE_MAX_RANGES];
	uint32_t exec_range_count = 0;
   if (publication_error) *publication_error = 0;
   if (!out) return -EINVAL;
   *out = NULL;
   if (policy != LOONGGPU_SUBMIT_EXPLICIT && policy != LOONGGPU_SUBMIT_IMPLICIT)
      return -EINVAL;
   if (!ws) return -EOPNOTSUPP;
   int ret = loonggpu_winsys_error(ws);
   if (ret) return ret;
   if (!(loonggpu_winsys_info(ws)->features & DRM_LOONGGPU_FEATURE_TIMELINE_SYNCS))
      return -EOPNOTSUPP;
   if (out_count > 15 || in_count > input_limit(ws))
      return -E2BIG;
   ret = loonggpu_drm_syncs_validate(inputs, in_count, outputs, out_count);
   if (ret || (ib_count && !ibs)) return ret ? ret : -EINVAL;
   /* The two frontends encode different sync contracts; a VM fixed to one of
    * them cannot honestly honour the other. */
   if (!internal_join && !loonggpu_winsys_policy_check(ws, policy))
      return -EINVAL;
   /* IMPLICIT plus an external producer plus a write colliding with an
    * outstanding submission is the cycle shape (see the probe). */
   /* The context predecessor also has a private completion handle.
    * Its signal alias is internal but must still reach kernel capture. */
   if (policy == LOONGGPU_SUBMIT_IMPLICIT && in_count > local_count &&
       loonggpu_winsys_implicit_cycle(ws, views, view_count,
                                     inputs + local_count, in_count - local_count))
      return -EDEADLK;
   struct loonggpu_submit *submit = loonggpu_winsys_submit_context(ws);
   if (!submit) return -ENOMEM;
   struct loonggpu_job *job = job_create(ws);
   if (!job) return -ENOMEM;
   ret = loonggpu_winsys_completion_create(ws, &job->completion);
   if (ret) goto free_job;
   job->done = job->completion->handle;
   ret = loonggpu_winsys_resources_acquire_hazards(ws, views, view_count,
                                                   job->completion,
                                                   UINT32_MAX,
                                                   policy,
                                                   cpu_lease_timeout_ns,
                                                   &job->resources);
   if (ret) goto destroy_sync;
   if (!loonggpu_winsys_resources_cover(job->resources, ibs, ib_count)) {
      ret = -EINVAL; goto destroy_sync;
   }
   uint32_t merged_count;
   uint32_t capacity;
   if (__builtin_add_overflow(in_count,
          loonggpu_winsys_resources_hazard_count(job->resources), &capacity) ||
       __builtin_add_overflow(capacity, publication_error ? view_count : 0, &capacity)) {
      ret = -EOVERFLOW; goto destroy_sync;
   }
   ret = input_list_init(&input_list, capacity, UINT32_MAX);
   if (ret) goto destroy_sync;
   struct drm_loonggpu_sync *merged_inputs = input_list.data;
   ret = merge_hazard_inputs(inputs, in_count, job->resources,
                             merged_inputs, &merged_count, capacity);
   if (ret) goto destroy_sync;
   ret = loonggpu_winsys_resources_wait_published(job->resources);
   if (ret) goto destroy_sync;
   if (publication_error) {
      ret = loonggpu_dmabuf_prepare(ws, job->resources, &external);
      if (ret) goto destroy_sync;
   }
   /* All essential ownership and completion records precede kernel admission. */
   uint_fast64_t scans = atomic_load_explicit(&submit->scans, memory_order_relaxed);
   ret = loonggpu_drm_syncobj_eventfd(submit->fd, job->done, submit->event);
   if (ret) goto destroy_sync;
   /* Canonical external BOs cannot outnumber the captured input views. */
   for (uint32_t i = 0; i < external.count; i++)
      merged_inputs[merged_count++] = (struct drm_loonggpu_sync){
         .handle = external.bos[i].input};
   /* Caller descriptors were validated before capture; additions are owned
    * binary completions. Fold their union only after all producers published. */
   ret = fold_resource_inputs(ws, queue, merged_inputs, &merged_count, &fan_in);
   if (ret) goto destroy_sync;
   ret = loonggpu_drm_syncs_validate(merged_inputs, merged_count,
                                     outputs, out_count);
   if (ret) goto destroy_sync;
   struct drm_loonggpu_sync signals[16];
   if (outputs)
      memcpy(signals, outputs, out_count * sizeof(*outputs));
   signals[out_count] = (struct drm_loonggpu_sync){.handle = job->done};
	exec_range_count = 0;
   if (loonggpu_winsys_info(ws)->features & DRM_LOONGGPU_FEATURE_EXEC_VA_SCOPE) {
      if (complete_views && ib_count) {
         exec_range_count = loonggpu_winsys_resources_exec_ranges(job->resources,
                                                                 exec_ranges);
      } else {
         exec_range_count = build_exec_scope(views, view_count,
                                             loonggpu_winsys_info(ws)->gpu_page_size,
                                             exec_ranges);
      }
   }
   uint32_t exec_flags = policy == LOONGGPU_SUBMIT_EXPLICIT
      ? DRM_LOONGGPU_EXEC_DEP_ERROR_FENCE : 0;
   if (policy == LOONGGPU_SUBMIT_IMPLICIT && !publication_error && view_count &&
       (loonggpu_winsys_info(ws)->features & DRM_LOONGGPU_FEATURE_EXEC_IMPLICIT_SYNC))
      exec_flags |= DRM_LOONGGPU_EXEC_IMPLICIT_SYNC;
   admission_attempted = true;
   unsigned admission_attempts = 0;
   for (;;) {
		if (exec_range_count)
			ret = loonggpu_winsys_exec_syncs_scoped(ws, queue, exec_flags, ibs, ib_count,
								 merged_inputs, merged_count,
								 signals, out_count + 1,
								 exec_ranges, exec_range_count);
		else
			ret = loonggpu_winsys_exec_syncs(ws, queue, exec_flags, ibs, ib_count,
							 merged_inputs, merged_count,
							 signals, out_count + 1);
      if (!loonggpu_winsys_error_is_admission_retry(ret))
         break;
      ret = admission_retry_wait(ws, job->resources, &admission_attempts);
      if (ret)
         break;
   }
   if (ret) {
      if (getenv("LOONGGPU_DEBUG")) {
         /* Only the failing call still owns these arrays. Limit output
          * even for large submissions and never retain client pointers.
          */
         fprintf(stderr, "loonggpu: pid=%d vm=%u queue=%u EXEC error=%d ibs=%u ranges=%u\n",
                 getpid(), loonggpu_winsys_vm(ws), queue, ret, ib_count, exec_range_count);
         for (uint32_t i = 0; i < ib_count && i < 4; i++)
            fprintf(stderr, "loonggpu: pid=%d ib[%u]=%#llx dw=%u\n", getpid(), i,
                    (unsigned long long)ibs[i].addr, ibs[i].size_dw);
         for (uint32_t i = 0; i < exec_range_count && i < 8; i++)
            fprintf(stderr, "loonggpu: pid=%d range[%u]=%#llx+%#llx\n", getpid(), i,
                    (unsigned long long)exec_ranges[i].addr,
                    (unsigned long long)exec_ranges[i].range);
      }
      goto destroy_sync;
   }
   /* Keep the private completion handle alive until publication has finished;
    * only enqueue makes it visible to the observer/reaper. No accepted EXEC
    * may take the pre-admission failure path, even if publication fails. */
   loonggpu_winsys_resources_inputs_captured(job->resources);
   if (publication_error)
      *publication_error = loonggpu_dmabuf_publish(ws, &external, job->done);
   loonggpu_dmabuf_finish(ws, &external);
   loonggpu_winsys_completion_resolve(ws, job->completion, 0);
   input_fan_in_finish(ws, &fan_in);
   input_list_finish(&input_list);
   if (!internal_join)
      loonggpu_winsys_policy_commit(ws, policy);
   job_enqueue(submit, job, scans, out);
   return 0;
destroy_sync:
   /* Once any join is accepted, do not report a recoverable rejection for
    * the overall submit. No application IB was admitted on this path, so
    * its unsubmitted views can still be cancelled. Accepted join jobs retain
    * their independent owners and exact completion/error observation. */
   if (fan_in.accepted) {
      /* Accepted join jobs have already published work for this caller and
       * cannot be rolled back; the submission service cannot report an exact
       * result for this request.  Device-level loss. */
      loonggpu_winsys_set_error(ws, -EIO);
      ret = -EIO;
   }
   input_fan_in_finish(ws, &fan_in);
   input_list_finish(&input_list);
   loonggpu_dmabuf_finish(ws, &external);
   if (admission_attempted)
      ret = loonggpu_winsys_error_status(ws, ret,
                                         LOONGGPU_ERROR_ADMISSION_CHANNEL);
   loonggpu_winsys_completion_resolve(ws, job->completion, ret);
   loonggpu_winsys_resources_cancel(job->resources);
   job->resources = NULL;
   loonggpu_winsys_completion_put(ws, job->completion);
   job->completion = NULL;
free_job:
   loonggpu_job_destroy(job);
   return ret;
}

int loonggpu_winsys_submit(struct loonggpu_winsys *ws, uint32_t queue,
                          enum loonggpu_submit_sync_policy policy,
                          const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
                          const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                          const struct drm_loonggpu_sync *outputs, uint32_t out_count,
                          const struct loonggpu_resource_view *views, uint32_t view_count,
                          struct loonggpu_job **out)
{
   return winsys_submit(ws, queue, policy, ibs, ib_count, inputs, in_count,
                        outputs, out_count, views, view_count, out, NULL, false, false, 0, 0);
}

int loonggpu_winsys_submit_ordered(struct loonggpu_winsys *ws, uint32_t queue,
                          uint32_t local_count,
                          const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
                          const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                          const struct drm_loonggpu_sync *outputs, uint32_t out_count,
                          const struct loonggpu_resource_view *views, uint32_t view_count,
                          struct loonggpu_job **out)
{
   if (local_count > in_count || (local_count && !inputs)) {
      if (out) *out = NULL;
      return -EINVAL;
   }
   return winsys_submit(ws, queue, LOONGGPU_SUBMIT_IMPLICIT, ibs, ib_count,
                        inputs, in_count, outputs, out_count, views, view_count,
                        out, NULL, false, false, 0, local_count);
}

int loonggpu_winsys_submit_explicit(struct loonggpu_winsys *ws, uint32_t queue,
                          const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
                          const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                          const struct drm_loonggpu_sync *outputs, uint32_t out_count,
                          const struct loonggpu_resource_view *views, uint32_t view_count,
                          struct loonggpu_job **out)
{
   return winsys_submit(ws, queue, LOONGGPU_SUBMIT_EXPLICIT, ibs, ib_count,
                        inputs, in_count, outputs, out_count, views, view_count,
                        out, NULL, false, true, 1000000000ull, 0);
}

int loonggpu_winsys_submit_implicit(struct loonggpu_winsys *ws, uint32_t queue,
                          const struct drm_loonggpu_exec_ib *ibs, uint32_t ib_count,
                          const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                          const struct drm_loonggpu_sync *outputs, uint32_t out_count,
                          const struct loonggpu_resource_view *views, uint32_t view_count,
                          struct loonggpu_job **out, int *publication_error)
{
   if (!publication_error) {
      if (out) *out = NULL;
      return -EINVAL;
   }
   return winsys_submit(ws, queue, LOONGGPU_SUBMIT_IMPLICIT, ibs, ib_count, inputs, in_count,
                        outputs, out_count, views, view_count, out, publication_error, false, false, 0, 0);
}

int loonggpu_winsys_bind_batch_submit(struct loonggpu_winsys *ws,
                                     const struct loonggpu_bind *binds, uint32_t count,
                               const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                               const struct drm_loonggpu_sync *outputs, uint32_t out_count,
                               struct loonggpu_job **out)
{
   struct loonggpu_input_list input_list = {0};
   if (!out) return -EINVAL;
   *out = NULL;
   if (!ws) return -EOPNOTSUPP;
   int ret = loonggpu_winsys_error(ws);
   if (ret) return ret;
   if (!(loonggpu_winsys_info(ws)->features & DRM_LOONGGPU_FEATURE_TIMELINE_SYNCS))
      return -EOPNOTSUPP;
   if (out_count > 15 || in_count > input_limit(ws) ||
       count > LOONGGPU_WINSYS_BIND_MAX_OPS) return -E2BIG;
   if (count && !binds) return -EINVAL;
   ret = loonggpu_drm_syncs_validate(inputs, in_count, outputs, out_count);
   if (ret) return ret;
   struct loonggpu_submit *submit = loonggpu_winsys_submit_context(ws);
   if (!submit) return -ENOMEM;
   struct loonggpu_job *job = job_create(ws);
   if (!job) return -ENOMEM;
   struct drm_loonggpu_vm_bind_op *ops = count ? calloc(count, sizeof(*ops)) : NULL;
   if (count && !ops) { ret = -ENOMEM; goto free_job; }
   ret = loonggpu_winsys_completion_create(ws, &job->completion);
   if (ret) goto free_ops;
   job->done = job->completion->handle;
   ret = loonggpu_winsys_bind_prepare_hazards(
      ws, binds, count, ops, job->completion,
      input_limit(ws), &job->resources);
   if (ret) goto destroy_sync;
   uint32_t merged_count;
   ret = input_list_init(&input_list, in_count +
      loonggpu_winsys_resources_hazard_count(job->resources),
      input_limit(ws));
   if (ret) goto reject_bind;
   struct drm_loonggpu_sync *merged_inputs = input_list.data;
   ret = merge_hazard_inputs(inputs, in_count, job->resources,
                             merged_inputs, &merged_count, input_limit(ws));
   if (ret) goto reject_bind;
   ret = loonggpu_winsys_resources_wait_published(job->resources);
   if (ret) goto reject_bind;
   uint_fast64_t scans = atomic_load_explicit(&submit->scans, memory_order_relaxed);
   ret = loonggpu_drm_syncobj_eventfd(submit->fd, job->done, submit->event);
   if (ret) goto reject_bind;
   ret = loonggpu_drm_syncs_validate(merged_inputs, merged_count,
                                     outputs, out_count);
   if (ret) goto reject_bind;
   struct drm_loonggpu_sync signals[16];
   if (outputs)
      memcpy(signals, outputs, out_count * sizeof(*outputs));
   signals[out_count] = (struct drm_loonggpu_sync){.handle = job->done};
   bool admission_attempted = true;
   unsigned admission_attempts = 0;
   for (;;) {
      /* The managed path already proved FEATURE_TIMELINE_SYNCS above, so this
       * request takes the descriptor branch of the single bind conversion
       * point; the async flag still comes from the advertised capability. */
      ret = loonggpu_winsys_vm_bind(ws, true, ops, count, merged_inputs, merged_count,
                                    signals, out_count + 1);
      if (!loonggpu_winsys_error_is_admission_retry(ret))
         break;
      ret = admission_retry_wait(ws, job->resources, &admission_attempts);
      if (ret)
         break;
   }
   /* Keep preparation ENOMEM distinct from backend binding capacity, as for
    * GEM allocation. Kernel ENOMEM does not identify its physical allocator:
    * this is the common API's resource-stage policy, not a VRAM diagnosis.
    * Normalize admission only; late completion errors remain terminal. */
   if (ret == -ENOMEM)
      ret = -ENOSPC;
   if (admission_attempted)
      ret = loonggpu_winsys_error_status(ws, ret,
                                         LOONGGPU_ERROR_ADMISSION_CHANNEL);
   if (!ret)
      loonggpu_winsys_resources_inputs_captured(job->resources);
   /* Publish VA state before the observer can consume an early notification. */
   loonggpu_winsys_bind_admitted(job->resources, ret);
   if (ret) {
      job->resources = NULL; /* Rejected or retained by the winsys registry. */
      goto destroy_sync;
   }
   free(ops);
   loonggpu_winsys_completion_resolve(ws, job->completion, 0);
   input_list_finish(&input_list);
   job_enqueue(submit, job, scans, out);
   return 0;
destroy_sync:
   input_list_finish(&input_list);
   loonggpu_winsys_completion_resolve(ws, job->completion, ret);
   loonggpu_winsys_completion_put(ws, job->completion);
   job->completion = NULL;
free_ops:
   free(ops);
free_job:
   loonggpu_job_destroy(job);
   return ret;

reject_bind:
   loonggpu_winsys_bind_cancel(job->resources);
   job->resources = NULL;
   goto destroy_sync;
}

int loonggpu_winsys_bind_submit(struct loonggpu_winsys *ws,
                               struct loonggpu_bo *bo, uint64_t offset,
                               struct loonggpu_resource_view view,
                               const struct drm_loonggpu_sync *inputs, uint32_t in_count,
                               const struct drm_loonggpu_sync *outputs, uint32_t out_count,
                               struct loonggpu_job **out)
{
   struct loonggpu_bind bind = {.bo = bo, .offset = offset, .view = view};
   return loonggpu_winsys_bind_batch_submit(ws, &bind, 1, inputs, in_count,
                                           outputs, out_count, out);
}

int loonggpu_winsys_bind_managed(struct loonggpu_winsys *ws,
                                struct loonggpu_bo *bo, uint64_t offset,
                                struct loonggpu_resource_view view)
{
   struct loonggpu_job *job = NULL;

   if (!ws || !bo || !view.token)
      return -EINVAL;
   /* Different Vulkan resources can use the same allocation. A queue's
    * transient CPU transfer lease can overlap creation of a new alias. */
   int64_t deadline = loonggpu_drm_timeout_to_abs(1000000000);
   int ret;
   do {
      ret = loonggpu_winsys_bind_submit(ws, bo, offset, view,
                                        NULL, 0, NULL, 0, &job);
      if (ret != -EBUSY || loonggpu_drm_timeout_to_abs(1) >= deadline)
         break;
      ret = loonggpu_winsys_bo_wait_cpu_idle(ws, bo, deadline);
      if (ret)
         break;
   } while (true);
   /* Admission, not GPU completion. The service keeps its own job/resource
    * references, records late errors and retires abandoned caller owners. */
   loonggpu_job_destroy(job);
   return ret;
}
