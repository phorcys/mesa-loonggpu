/* SPDX-License-Identifier: MIT */
/* Production service and waits; real threads, modeled DRM completion. */
#include <pthread.h>
#include <semaphore.h>
#include <stdlib.h>
#include <stdatomic.h>
static void *loss_calloc(size_t, size_t);
static void loss_free(void *);
#define calloc loss_calloc
#define free loss_free
static int loss_wait(pthread_cond_t *, pthread_mutex_t *);
static int loss_timedwait(pthread_cond_t *, pthread_mutex_t *, const struct timespec *);
#define pthread_cond_wait loss_wait
#define pthread_cond_timedwait loss_timedwait
#define LOONGGPU_TEST_WITH_HAZARD
int submit_fixture_main(void);
#include "test_loonggpu_submit.c"
#undef pthread_cond_wait
#undef pthread_cond_timedwait
#undef calloc
#undef free

static bool watch_constructor;
static int constructor_failure;
static unsigned constructor_allocs, constructor_frees;
static _Atomic(void *) watched_loss;
static atomic_uint loss_frees;
static void *loss_calloc(size_t count, size_t size)
{
   if (watch_constructor && !constructor_failure--)
      return NULL;
   void *ptr = calloc(count, size);
   if (watch_constructor && ptr) constructor_allocs++;
   return ptr;
}
static void loss_free(void *ptr)
{
   if (watch_constructor && ptr) constructor_frees++;
   if (ptr && ptr == atomic_load(&watched_loss)) {
      atomic_store(&watched_loss, NULL);
      atomic_fetch_add(&loss_frees, 1);
   }
   free(ptr);
}
static void constructor_failure_test(void)
{
   int fd = open("/dev/null", O_RDONLY);
   assert(fd >= 0);
   for (unsigned failure = 0; failure < 2; failure++) {
      watch_constructor = true;
      constructor_failure = failure;
      constructor_allocs = constructor_frees = 0;
      assert(!loonggpu_winsys_create(fd));
      assert(constructor_allocs == failure && constructor_frees == failure);
      watch_constructor = false;
   }
   close(fd);
   puts("PASS: winsys and independent loss-state allocation failures unwind without publishing a service");
}

static _Thread_local bool watch_wait;
static sem_t entered_wait, returned_wait;

static int loss_wait(pthread_cond_t *cond, pthread_mutex_t *lock)
{
   if (watch_wait) {
      watch_wait = false;
      assert(!sem_post(&entered_wait));
   }
   return pthread_cond_wait(cond, lock);
}
static int loss_timedwait(pthread_cond_t *cond, pthread_mutex_t *lock,
                          const struct timespec *deadline)
{
   if (watch_wait) {
      watch_wait = false;
      assert(!sem_post(&entered_wait));
   }
   return pthread_cond_timedwait(cond, lock, deadline);
}
struct waiter {
   struct loonggpu_job *job;
   bool retired;
   int result, status;
};
static void *wait_job(void *arg)
{
   struct waiter *wait = arg;
   wait->status = 54321;
   watch_wait = true;
   wait->result = wait->retired ?
      loonggpu_job_wait_retired(wait->job, UINT64_MAX, &wait->status) :
      loonggpu_job_wait(wait->job, UINT64_MAX, &wait->status);
   watch_wait = false;
   assert(!sem_post(&returned_wait));
   return NULL;
}
static void await_return(void)
{
   struct timespec deadline;
   assert(!clock_gettime(CLOCK_REALTIME, &deadline));
   deadline.tv_sec += 2;
   assert(!sem_timedwait(&returned_wait, &deadline));
}

static void pending_loss(void)
{
   /* Explicit loss, another job's failure, and failed automatic UNMAP. */
   for (unsigned origin = 0; origin < 3; origin++) {
      struct loonggpu_winsys *ws = make_submit_ws();
      atomic_store(&watched_loss, ws->loss);
      atomic_store(&loss_frees, 0);
      struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
      struct loonggpu_job *job = submit_bo(ws, bo, bind_bo(ws, bo, 0), false);
      struct loonggpu_job *peer = NULL;
      struct loonggpu_bo *other = NULL;
      uint64_t other_va = 0;
      if (origin == 1)
         assert(!loonggpu_winsys_submit(ws, 2, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0, NULL, 0, NULL, 0, NULL, 0, &peer));
      if (origin == 2) {
         other = loonggpu_winsys_bo_create(ws, 16384, 0);
         other_va = bind_bo(ws, other, 0);
      }
      assert(atomic_load(&ws->loss->references) == (peer ? 3u : 2u));
      struct waiter waiters[] = {{.job = job}, {.job = job, .retired = true}};
      pthread_t threads[2];
      for (unsigned i = 0; i < 2; i++) {
         assert(!pthread_create(&threads[i], NULL, wait_job, &waiters[i]));
         assert(!sem_wait(&entered_wait));
      }
      if (origin == 0)
         loonggpu_winsys_set_error(ws, -ENODEV);
      else if (origin == 1)
         signal_job(peer->done, -ENODEV, 0);
      else {
         bind_error = -ENODEV;
         loonggpu_winsys_va_free(ws, other_va, 1);
         drain_idle_retirement(ws);
         bind_error = 0;
      }
      for (unsigned i = 0; i < 2; i++) {
         await_return();
         assert(!pthread_join(threads[i], NULL));
         assert(waiters[i].result == -ENODEV && waiters[i].status == 54321);
      }
      /* Wait interruption changes no exact job result or ownership. */
      pthread_mutex_lock(&job->lock);
      assert(!job->completed && !job->retired);
      pthread_mutex_unlock(&job->lock);
      pthread_mutex_lock(&ws->lock);
      assert(bo->resource_references == 1 && ws->resources && !closes);
      pthread_mutex_unlock(&ws->lock);
      pthread_mutex_lock(&sync_lock);
      assert(syncs[job->done].alive && !syncs[job->done].payload);
      pthread_mutex_unlock(&sync_lock);
      /* First error is sticky; a subsequent report cannot change this wait. */
      loonggpu_winsys_set_error(ws, -EIO);
      int status = 54321;
      assert(loonggpu_job_wait(job, 0, &status) == -ENODEV && status == 54321);
      if (origin == 1) {
         assert(!loonggpu_job_wait(peer, 0, &status) && status == -ENODEV);
         loonggpu_job_destroy(peer);
      }
      if (origin == 2) loonggpu_winsys_bo_destroy(ws, other);
      loonggpu_winsys_bo_destroy(ws, bo);
      assert(!closes);
      assert(job->loss == ws->loss);
      loonggpu_winsys_destroy(ws);
      assert(!atomic_load(&loss_frees));
      assert(atomic_load(&job->loss->references) == 1);
      assert(atomic_load(&job->loss->error) == -ENODEV);
      /* Caller job references outlive winsys teardown; no raw ws pointer. */
      assert(!loonggpu_job_wait(job, 0, &status) && status == -ECANCELED);
      assert(!loonggpu_job_wait_retired(job, 0, &status) && status == -ECANCELED);
      loonggpu_job_destroy(job);
      assert(atomic_load(&loss_frees) == 1 && !atomic_load(&watched_loss));
   }
   puts("PASS: completion and retirement waits leave on explicit, peer-job and automatic-UNMAP loss without releasing pending owners");
}

static void late_completion(void)
{
   for (unsigned fail = 0; fail < 2; fail++) {
      struct loonggpu_winsys *ws = make_submit_ws();
      struct loonggpu_job *job;
      assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0, NULL, 0, NULL, 0, NULL, 0, &job));
      loonggpu_winsys_set_error(ws, -ENODEV);
      int status = 54321;
      assert(loonggpu_job_wait(job, UINT64_MAX, &status) == -ENODEV && status == 54321);
      signal_job(job->done, fail ? -EIO : 1, 0);
      /* Completion is still observed after loss. Wait for the observer/reaper
       * itself, not the now-interruptible public wait, to publish its result. */
      int64_t ns = loonggpu_drm_timeout_to_abs(2000000000);
      struct timespec deadline = {.tv_sec = ns / 1000000000, .tv_nsec = ns % 1000000000};
      pthread_mutex_lock(&job->lock);
      while (!job->retired)
         assert(!pthread_cond_timedwait(&job->changed, &job->lock, &deadline));
      pthread_mutex_unlock(&job->lock);
      assert(!loonggpu_job_wait(job, 0, &status) && status == (fail ? -EIO : 0));
      assert(!loonggpu_job_wait_retired(job, 0, &status) && status == (fail ? -EIO : 0));
      loonggpu_winsys_destroy(ws);
      assert(!loonggpu_job_wait(job, UINT64_MAX, &status) && status == (fail ? -EIO : 0));
      loonggpu_job_destroy(job);
   }
   puts("PASS: interrupted waits preserve later exact success/error and independent retirement, including queries after winsys destruction");
}

/* P5-02 first contract: a published -ETIMEDOUT is an operation error.  The
 * job keeps its exact status and owners and the VM stays usable; the same
 * channel's -ENODEV is the device-loss negative control. */
static void published_timeout_is_not_device_loss(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   struct loonggpu_job *job = submit_bo(ws, bo, bind_bo(ws, bo, 0), true);
   signal_job(job->done, -ETIMEDOUT, 0);
   int status = 54321;
   assert(!loonggpu_job_wait(job, 2000000000, &status) && status == -ETIMEDOUT);
   assert(!loonggpu_winsys_error(ws));
   assert(ws->resources && ws->bos && ws->vas && bo->resource_references == 1);
   assert(!unmaps && !closes);
   /* The same winsys still admits a later submission (the vkcore
    * loonggpu_vk_bo_create check lives in the native-queue suite). */
   struct loonggpu_job *other;
   assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0,
                                  NULL, 0, NULL, 0, NULL, 0, &other));
   signal_job(other->done, 1, 0);
   assert(!wait_result(other, 2000000000));
   assert(!wait_retired_result(other, 2000000000));
   loonggpu_job_destroy(other);
   loonggpu_winsys_destroy(ws);
   assert(closes == 1 && !unmaps);
   assert(wait_result(job, 0) == -ETIMEDOUT);
   loonggpu_job_destroy(job);

   ws = make_submit_ws();
   bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   job = submit_bo(ws, bo, bind_bo(ws, bo, 0), true);
   signal_job(job->done, -ENODEV, 0);
   assert(!loonggpu_job_wait(job, 2000000000, &status) && status == -ENODEV);
   assert(loonggpu_winsys_error(ws) == -ENODEV);
   loonggpu_winsys_destroy(ws);
   loonggpu_job_destroy(job);
   puts("PASS: published -ETIMEDOUT is an operation error (VM stays usable); -ENODEV remains device loss");
}

static void deadline_and_poll(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_job *job;
   assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0, NULL, 0, NULL, 0, NULL, 0, &job));
   int status = 54321;
   assert(loonggpu_job_wait(job, 0, &status) == -ETIME && status == 54321);
   int64_t begin = loonggpu_drm_timeout_to_abs(1);
   assert(loonggpu_job_wait_retired(job, 250000000, &status) == -ETIME && status == 54321);
   int64_t elapsed = loonggpu_drm_timeout_to_abs(1) - begin;
   assert(elapsed >= 200000000 && elapsed < 1500000000);
   signal_job(job->done, 1, 0);
   assert(!loonggpu_job_wait_retired(job, 2000000000, &status) && status == 0);
   loonggpu_winsys_destroy(ws);
   loonggpu_job_destroy(job);
   puts("PASS: healthy polling, finite absolute deadline and normal completion keep their output/timeout contract");
}
int main(void)
{
   alarm(15);
   assert(!sem_init(&entered_wait, 0, 0));
   assert(!sem_init(&returned_wait, 0, 0));
   constructor_failure_test();
   pending_loss();
   late_completion();
   published_timeout_is_not_device_loss();
   deadline_and_poll();
   assert(!sem_destroy(&entered_wait));
   assert(!sem_destroy(&returned_wait));
   return 0;
}
