/* SPDX-License-Identifier: MIT */
/* Actual concurrent capture/admission/retirement, controlled only at DRM edges
 * and the real publication condition wait. No timing sleeps or GPU model. */
#include <pthread.h>
static int observe_publication_wait(pthread_cond_t *cond, pthread_mutex_t *mutex);
static int observe_lease_wait(pthread_cond_t *cond, pthread_mutex_t *mutex,
                             const struct timespec *deadline);
#define pthread_cond_wait observe_publication_wait
#define pthread_cond_timedwait observe_lease_wait
#define LOONGGPU_TEST_WITH_HAZARD
int submit_fixture_main(void);
#include "test_loonggpu_submit.c"
#undef pthread_cond_wait
#undef pthread_cond_timedwait

static _Thread_local unsigned role;
static pthread_mutex_t admission_gate = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t admission_changed = PTHREAD_COND_INITIALIZER;
static pthread_cond_t *publication_condition;
static bool entered[4], released[4], blocked[4], finished[4], publication_waiting;
static bool lease_waiting;
static int hook_error[4];
static uint32_t observed_handle[4];
static unsigned scenarios;

static int observe_publication_wait(pthread_cond_t *cond, pthread_mutex_t *mutex)
{
   if (role == 2 && cond == publication_condition) {
      pthread_mutex_lock(&admission_gate);
      publication_waiting = true;
      pthread_cond_broadcast(&admission_changed);
      pthread_mutex_unlock(&admission_gate);
   }
   return pthread_cond_wait(cond, mutex);
}

static int observe_lease_wait(pthread_cond_t *cond, pthread_mutex_t *mutex,
                             const struct timespec *deadline)
{
   if (role == 2 && cond == publication_condition) {
      pthread_mutex_lock(&admission_gate);
      lease_waiting = true;
      pthread_cond_broadcast(&admission_changed);
      pthread_mutex_unlock(&admission_gate);
   }
   return pthread_cond_timedwait(cond, mutex, deadline);
}
static int pause_registration(uint32_t handle)
{
   if (!role || role > 3) return 0;
   pthread_mutex_lock(&admission_gate);
   observed_handle[role] = handle;
   entered[role] = true;
   pthread_cond_broadcast(&admission_changed);
   while (blocked[role] && !released[role])
      assert(!pthread_cond_wait(&admission_changed, &admission_gate));
   int error = hook_error[role];
   pthread_mutex_unlock(&admission_gate);
   return error;
}
static void await_flag(bool *flag)
{
   struct timespec deadline;
   assert(!clock_gettime(CLOCK_REALTIME, &deadline));
   deadline.tv_sec += 3;
   pthread_mutex_lock(&admission_gate);
   while (!*flag)
      assert(!pthread_cond_timedwait(&admission_changed, &admission_gate, &deadline));
   pthread_mutex_unlock(&admission_gate);
}
static void release_role(unsigned who)
{
   pthread_mutex_lock(&admission_gate);
   released[who] = true;
   pthread_cond_broadcast(&admission_changed);
   pthread_mutex_unlock(&admission_gate);
}
static void reset_gates(struct loonggpu_winsys *ws)
{
   memset(entered, 0, sizeof(entered));
   memset(released, 0, sizeof(released));
   memset(blocked, 0, sizeof(blocked));
   memset(finished, 0, sizeof(finished));
   memset(hook_error, 0, sizeof(hook_error));
   memset(observed_handle, 0, sizeof(observed_handle));
   publication_waiting = false;
   lease_waiting = false;
   publication_condition = &ws->changed;
   registration_hook = pause_registration;
}
struct request {
   struct loonggpu_winsys *ws;
   struct loonggpu_resource_view view;
   struct loonggpu_job *job;
   unsigned who;
   bool bind, explicit_sync;
   bool wait_cpu_lease;
   struct loonggpu_resource_view *views;
   uint32_t count;
   int result;
};
static void *run_request(void *data)
{
   struct request *r = data;
   role = r->who;
   struct loonggpu_resource_view *views = r->views ? r->views : &r->view;
   uint32_t count = r->views ? r->count : 1;
   if (r->bind) {
      struct loonggpu_bind binds[2] = {0};
      assert(count <= 2);
      for (uint32_t i = 0; i < count; i++) binds[i].view = views[i];
      r->result = loonggpu_winsys_bind_batch_submit(r->ws, binds, count,
                                                    NULL, 0, NULL, 0, &r->job);
   } else {
      struct drm_loonggpu_exec_ib ib = {.addr = views[0].va, .size_dw = 8};
      if (r->wait_cpu_lease) {
         r->result = loonggpu_winsys_submit_explicit(r->ws, r->who, &ib, 1,
                                                    NULL, 0, NULL, 0, views, count, &r->job);
      } else {
         r->result = loonggpu_winsys_submit(r->ws, r->who,
                                           r->explicit_sync ? LOONGGPU_SUBMIT_EXPLICIT : LOONGGPU_SUBMIT_IMPLICIT,
                                           &ib, 1, NULL, 0, NULL, 0, views, count, &r->job);
      }
   }
   pthread_mutex_lock(&admission_gate);
   finished[role] = true;
   pthread_cond_broadcast(&admission_changed);
   pthread_mutex_unlock(&admission_gate);
   return NULL;
}
static void assert_handle_alive(uint32_t handle, bool alive)
{
   pthread_mutex_lock(&sync_lock);
   assert(syncs[handle].alive == alive);
   pthread_mutex_unlock(&sync_lock);
}

static void publication_and_independent_producer(bool bind, int error)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   struct loonggpu_bo *independent = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t va = bind_bo(ws, bo, 0), vb = bind_bo(ws, independent, 0);
   struct loonggpu_resource_view key = view(ws, va), other = view(ws, vb);
   key.access = LOONGGPU_RESOURCE_ACCESS_WRITE;
   struct request first = {.ws = ws, .view = key, .who = 1};
   struct request second = {.ws = ws, .view = key, .who = 2, .bind = bind};
   pthread_t a, b;
   reset_gates(ws);
   blocked[1] = true;
   hook_error[1] = error;
   assert(!pthread_create(&a, NULL, run_request, &first));
   await_flag(&entered[1]);
   assert(!pthread_create(&b, NULL, run_request, &second));
   await_flag(&publication_waiting);
   pthread_mutex_lock(&admission_gate);
   assert(!entered[2]);
   pthread_mutex_unlock(&admission_gate);

   /* Another queue/BO can provide the awaited producer while first admission
    * is paused. A global mutex held across ioctls would deadlock here. */
   struct request producer = {.ws = ws, .view = other, .who = 3};
   run_request(&producer);
   role = 0;
   assert(!producer.result && producer.job);
   signal_job(producer.job->done, 1, 0);
   assert(!wait_retired_result(producer.job, 2000000000));
   loonggpu_job_destroy(producer.job);
   release_role(1);
   assert(!pthread_join(a, NULL) && !pthread_join(b, NULL));
   assert(first.result == error && second.result == error);
   if (!error) {
      assert(first.job && second.job);
      /* Both ioctls return while GPU completion is still pending. */
      assert(wait_result(first.job, 0) == -ETIME);
      assert(wait_result(second.job, 0) == -ETIME);
      uint32_t dependency = bind ? captured_bind_inputs[0].handle : captured_exec_inputs[0].handle;
      assert(dependency == first.job->done);
      signal_job(first.job->done, 1, 0);
      assert(!wait_retired_result(first.job, 2000000000));
      assert_handle_alive(dependency, false); /* consumer ioctl owns the fence */
      signal_job(second.job->done, 1, 0);
      assert(!wait_retired_result(second.job, 2000000000));
      assert_handle_alive(dependency, false);
      loonggpu_job_destroy(first.job);
      loonggpu_job_destroy(second.job);
   } else {
      assert(!first.job && !second.job && !entered[2]);
      assert_handle_alive(observed_handle[1], false);
      assert(!loonggpu_winsys_error(ws));
      assert(!ws->resources && !bo->resource_references && !ws->vas->busy);
   }
   loonggpu_winsys_va_free_token(ws, va, 1, key.token);
   loonggpu_winsys_va_free_token(ws, vb, 1, other.token);
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_winsys_bo_destroy(ws, independent);
   registration_hook = NULL;
   loonggpu_winsys_destroy(ws);
   scenarios++;
}

static void retirement_between_capture_and_ioctl(bool bind)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t va = bind_bo(ws, bo, 0);
   struct loonggpu_resource_view key = view(ws, va);
   key.access = LOONGGPU_RESOURCE_ACCESS_WRITE;
   struct loonggpu_job *first = submit_bo_access(ws, va, key.access);
   uint32_t original = first->done;
   reset_gates(ws);
   blocked[2] = true;
   struct request second = {.ws = ws, .view = key, .who = 2, .bind = bind};
   pthread_t b;
   assert(!pthread_create(&b, NULL, run_request, &second));
   await_flag(&entered[2]);
   signal_job(original, 1, 0);
   assert(!wait_retired_result(first, 2000000000));
   loonggpu_job_destroy(first);
   assert_handle_alive(original, true);
   release_role(2);
   assert(!pthread_join(b, NULL));
   assert(!second.result && second.job);
   assert_handle_alive(original, false);
   signal_job(second.job->done, 1, 0);
   assert(!wait_retired_result(second.job, 2000000000));
   assert_handle_alive(original, false);
   loonggpu_job_destroy(second.job);
   loonggpu_winsys_va_free_token(ws, va, 1, key.token);
   loonggpu_winsys_bo_destroy(ws, bo);
   registration_hook = NULL;
   loonggpu_winsys_destroy(ws);
   scenarios++;
}

static void dependency_overflow_and_close(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t va = bind_bo(ws, bo, 0);
   struct loonggpu_job *first = submit_bo_access(ws, va, LOONGGPU_RESOURCE_ACCESS_WRITE);
   struct loonggpu_completion *completion = first->completion;
   pthread_mutex_lock(&ws->lock);
   unsigned original = completion->references;
   completion->references = UINT_MAX;
   pthread_mutex_unlock(&ws->lock);
   struct loonggpu_job *rejected = (void *)1;
   struct loonggpu_resource_view key = view(ws, va);
   assert(loonggpu_winsys_submit(ws, 2, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0, NULL, 0, NULL, 0,
                                 &key, 1, &rejected) == -EOVERFLOW);
   assert(!rejected && completion->references == UINT_MAX);
   pthread_mutex_lock(&ws->lock);
   completion->references = original;
   pthread_mutex_unlock(&ws->lock);
   struct loonggpu_job *second = submit_bo_access(ws, va, LOONGGPU_RESOURCE_ACCESS_READ);
   uint32_t a = first->done, b = second->done;
   /* Teardown cancels observation without waiting for the pending producer.
    * Registry dependency refs must release even after job owners are gone. */
   loonggpu_winsys_destroy(ws);
   assert_handle_alive(a, false);
   assert_handle_alive(b, false);
   assert(wait_result(first, 0) == -ECANCELED);
   assert(wait_result(second, 0) == -ECANCELED);
   loonggpu_job_destroy(first);
   loonggpu_job_destroy(second);
   scenarios++;
}

static void partially_bound_buffer_capture(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t first = bind_bo(ws, bo, 0);
   uint64_t second = bind_bo(ws, bo, 0);
   struct loonggpu_resource_view refs[] = {view(ws, first), view(ws, second), view(ws, first)};
   refs[0].allow_destroyed = true;
   refs[2].allow_destroyed = true;
   loonggpu_winsys_va_free_token(ws, first, 1, refs[0].token);

   struct loonggpu_resources *set = NULL;
   assert(!loonggpu_winsys_resources_acquire(ws, refs, 3, &set));
   assert(set->count == 1 && set->views[0].key.token == refs[1].token);
   assert(!loonggpu_winsys_resources_release(set));

   /* A required reference to the same retired mapping wins during dedup. */
   refs[2].allow_destroyed = false;
   assert(loonggpu_winsys_resources_acquire(ws, refs, 3, &set) == -EINVAL);
   assert(!set);
   loonggpu_winsys_va_free_token(ws, second, 1, refs[1].token);
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_winsys_destroy(ws);
   scenarios++;
}

static void partial_capture_unwind(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t va = bind_bo(ws, bo, 0);
   struct loonggpu_job *a = submit_bo_access(ws, va, LOONGGPU_RESOURCE_ACCESS_READ);
   struct loonggpu_job *b = submit_bo_access(ws, va, LOONGGPU_RESOURCE_ACCESS_READ);
   assert(a->completion->references == 2 && b->completion->references == 2);
   struct loonggpu_resource_view key = view(ws, va);
   struct drm_loonggpu_sync inputs[15];
   for (unsigned i = 0; i < 15; i++) inputs[i] = (struct drm_loonggpu_sync){.handle = 7000 + i};
   struct loonggpu_job *job = NULL;
   /* Failure allocating either private join handle must unwind the already
    * captured producer references without admitting a frame. */
   for (unsigned allocation = 2; allocation <= 3; allocation++) {
      unsigned before = exec_calls; uint32_t first = next_sync;
      sync_create_fail_handle = first + allocation;
      assert(loonggpu_winsys_submit(ws, 2, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0, inputs, 15, NULL, 0,
                                    &key, 1, &job) == -ENOMEM);
      sync_create_fail_handle = 0;
      assert(!job && exec_calls == before && !loonggpu_winsys_error(ws));
      assert(a->completion->references == 2 && b->completion->references == 2);
      for (uint32_t h = first + 1; h <= next_sync; h++) assert_handle_alive(h, false);
   }
   /* B's ref is acquired first; failure on A must unwind that earlier ref. */
   a->completion->references = UINT_MAX;
   assert(loonggpu_winsys_submit(ws, 2, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0, NULL, 0, NULL, 0,
                                 &key, 1, &job) == -EOVERFLOW);
   assert(!job && a->completion->references == UINT_MAX && b->completion->references == 2);
   a->completion->references = 2;
   sync_create_fail_handle = next_sync + 1;
   assert(loonggpu_winsys_submit(ws, 2, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0, NULL, 0, NULL, 0,
                                 &key, 1, &job) == -ENOMEM);
   sync_create_fail_handle = 0;
   signal_job(a->done, 1, 0); signal_job(b->done, 1, 0);
   assert(!wait_retired_result(a, 2000000000) && !wait_retired_result(b, 2000000000));
   loonggpu_job_destroy(a); loonggpu_job_destroy(b);
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_winsys_destroy(ws);
   scenarios++;
}

static void retained_bind_dependency_close(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t va = bind_bo(ws, bo, 0);
   struct loonggpu_job *a = submit_bo_access(ws, va, LOONGGPU_RESOURCE_ACCESS_WRITE);
   struct loonggpu_job *b = NULL;
   struct loonggpu_resource_view key = view(ws, va);
   bind_error = -EIO;
   assert(loonggpu_winsys_bind_submit(ws, NULL, 0, key,
                                     NULL, 0, NULL, 0, &b) == -EIO);
   assert(!b && ws->resources->hazard_count == 1);
   uint32_t old = a->done, retained = ws->resources->completion->handle;
   assert_handle_alive(old, true); assert_handle_alive(retained, true);
   loonggpu_winsys_destroy(ws);
   assert_handle_alive(old, false); assert_handle_alive(retained, false);
   loonggpu_job_destroy(a);
   scenarios++;
}
static void later_publication_result(bool bind, int error)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bos[2] = {
      loonggpu_winsys_bo_create(ws, 16384, 0),
      loonggpu_winsys_bo_create(ws, 16384, 0),
   };
   uint64_t vas[2] = {bind_bo(ws, bos[0], 0), bind_bo(ws, bos[1], 0)};
   struct loonggpu_resource_view views[2] = {view(ws, vas[0]), view(ws, vas[1])};
   views[0].access = views[1].access = LOONGGPU_RESOURCE_ACCESS_WRITE;
   struct request failed = {.ws=ws, .view=views[0], .who=1};
   struct request stalled = {.ws=ws, .view=views[1], .who=3};
   struct request consumer = {.ws=ws, .views=views, .count=2, .who=2, .bind=bind};
   pthread_t a, b, c;
   reset_gates(ws);
   blocked[1] = blocked[3] = true;
   hook_error[1] = error;
   assert(!pthread_create(&a, NULL, run_request, &failed));
   await_flag(&entered[1]);
   assert(!pthread_create(&b, NULL, run_request, &stalled));
   await_flag(&entered[3]);
   assert(!pthread_create(&c, NULL, run_request, &consumer));
   await_flag(&publication_waiting);
   /* Capture order is deliberately pending first, later failed second. */
   pthread_mutex_lock(&ws->lock);
   assert(ws->resources->hazard_count == 2);
   assert(ws->resources->hazards[0]->handle == observed_handle[3]);
   assert(ws->resources->hazards[1]->handle == observed_handle[1]);
   pthread_mutex_unlock(&ws->lock);
   pthread_mutex_lock(&admission_gate);
   publication_waiting = false;
   pthread_mutex_unlock(&admission_gate);
   release_role(1);
   await_flag(&finished[1]);
   if (!error) {
      /* One published success does not satisfy the other pending producer. */
      await_flag(&publication_waiting);
      pthread_mutex_lock(&admission_gate);
      assert(!finished[2] && !entered[2]);
      pthread_mutex_unlock(&admission_gate);
      release_role(3);
      assert(!pthread_join(a, NULL) && !pthread_join(b, NULL) && !pthread_join(c, NULL));
      assert(!failed.result && !stalled.result && !consumer.result);
      signal_job(failed.job->done, 1, 0);
      signal_job(stalled.job->done, 1, 0);
      assert(!wait_retired_result(failed.job, 2000000000));
      assert(!wait_retired_result(stalled.job, 2000000000));
      signal_job(consumer.job->done, 1, 0);
      assert(!wait_retired_result(consumer.job, 2000000000));
      loonggpu_job_destroy(failed.job);
      loonggpu_job_destroy(stalled.job);
      loonggpu_job_destroy(consumer.job);
      goto cleanup;
   }
   await_flag(&finished[2]); /* Must not need the unrelated producer's return. */
   assert(!pthread_join(a, NULL) && !pthread_join(c, NULL));
   assert(failed.result == error && consumer.result == error);
   assert(!failed.job && !consumer.job && !entered[2]);
   pthread_mutex_lock(&admission_gate);
   assert(!finished[3] && !released[3]);
   pthread_mutex_unlock(&admission_gate);
   assert_handle_alive(observed_handle[3], true);
   assert_handle_alive(observed_handle[1], false);
   assert(!loonggpu_winsys_error(ws));
   release_role(3);
   assert(!pthread_join(b, NULL) && !stalled.result && stalled.job);
   signal_job(stalled.job->done, 1, 0);
   assert(!wait_retired_result(stalled.job, 2000000000));
   loonggpu_job_destroy(stalled.job);
cleanup:
   for (unsigned i = 0; i < 2; i++) {
      loonggpu_winsys_va_free_token(ws, vas[i], 1, views[i].token);
      loonggpu_winsys_bo_destroy(ws, bos[i]);
   }
   registration_hook = NULL;
   loonggpu_winsys_destroy(ws);
   scenarios++;
}

static void empty_publication_loss(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_resources *resources = NULL;
   assert(!loonggpu_winsys_resources_acquire(ws, NULL, 0, &resources));
   assert(!loonggpu_winsys_resources_wait_published(resources));
   loonggpu_winsys_set_error(ws, -ENODEV);
   assert(loonggpu_winsys_resources_wait_published(resources) == -ENODEV);
   loonggpu_winsys_resources_cancel(resources);
   loonggpu_winsys_destroy(ws);
   scenarios++;
}

static void explicit_unpublished_producer(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 32768, 0);
   uint64_t a = bind_bo(ws, bo, 0), b = bind_bo(ws, bo, 16384);
   struct loonggpu_resource_view va = view(ws, a), vb = view(ws, b);
   va.access = vb.access = LOONGGPU_RESOURCE_ACCESS_WRITE;
   reset_gates(ws);
   blocked[1] = true;
   hook_error[1] = -ENOMEM;
   struct request first = {.ws=ws, .view=va, .who=1, .explicit_sync=true};
   struct request second = {.ws=ws, .view=vb, .who=2, .explicit_sync=true};
   pthread_t one, two;
   assert(!pthread_create(&one, NULL, run_request, &first));
   await_flag(&entered[1]); /* A owns the BO but has not published an output. */
   assert(!pthread_create(&two, NULL, run_request, &second));
   await_flag(&finished[2]); /* B must not wait for A's unrelated publication. */
   assert(!pthread_join(two, NULL) && !second.result && second.job);
   assert(!publication_waiting && !exec_input_count);
   signal_job(second.job->done, 1, 0);
   assert(!wait_retired_result(second.job, 2000000000));
   release_role(1);
   assert(!pthread_join(one, NULL) && first.result == -ENOMEM && !first.job);
   assert(!loonggpu_winsys_error(ws));
   loonggpu_winsys_va_free_token(ws,a,1,va.token);
   loonggpu_winsys_va_free_token(ws,b,1,vb.token);
   loonggpu_winsys_bo_destroy(ws,bo);
   loonggpu_job_destroy(second.job);
   registration_hook = NULL;
   loonggpu_winsys_destroy(ws);
   scenarios++;
}

/* Byte ranges of one buffer commute when they do not overlap. */
static void range_scoped_hazards(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t va = bind_bo(ws, bo, 0);
   struct loonggpu_job *jobs[4];
   unsigned count = 0;
   struct loonggpu_resource_view v = view(ws, va);
   struct drm_loonggpu_exec_ib ib = {.addr = va, .size_dw = 8};

   v.access = LOONGGPU_RESOURCE_ACCESS_WRITE;
   v.offset = 0;
   v.size = 4096;
   assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1,
                                  NULL, 0, NULL, 0, &v, 1, &jobs[count]));
   count++;

   /* A disjoint read of the same buffer needs no ordering. */
   v.access = LOONGGPU_RESOURCE_ACCESS_READ;
   v.offset = 8192;
   v.size = 4096;
   assert(!loonggpu_winsys_submit(ws, 2, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1,
                                  NULL, 0, NULL, 0, &v, 1, &jobs[count]));
   assert(exec_input_count == 0);
   count++;

   /* An overlapping read must wait for the writer. */
   v.offset = 2048;
   v.size = 4096;
   assert(!loonggpu_winsys_submit(ws, 2, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1,
                                  NULL, 0, NULL, 0, &v, 1, &jobs[count]));
   assert(exec_input_count == 1);
   count++;

   /* A caller that does not know the range stays whole-mapping conservative. */
   v.offset = 0;
   v.size = 0;
   assert(!loonggpu_winsys_submit(ws, 2, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1,
                                  NULL, 0, NULL, 0, &v, 1, &jobs[count]));
   assert(exec_input_count == 1);
   count++;

   for (unsigned i = 0; i < count; i++) {
      signal_job(jobs[i]->done, 1, 0);
      assert(!wait_retired_result(jobs[i], 2000000000));
      loonggpu_job_destroy(jobs[i]);
   }
   loonggpu_winsys_va_free_token(ws, va, 16384, v.token);
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_winsys_destroy(ws);
   scenarios++;
}

static void explicit_submit_waits_for_cpu_transfer(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *first = loonggpu_winsys_bo_create(ws, 16384, 0);
   struct loonggpu_bo *second = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t retired_va = bind_bo(ws, first, 0);
   uint64_t first_va = bind_bo(ws, first, 0);
   uint64_t second_va = bind_bo(ws, second, 0);
   struct loonggpu_resource_view views[] = {
      view(ws, first_va), view(ws, second_va), view(ws, retired_va),
   };
   struct loonggpu_cpu_lease *first_lease, *second_lease;
   const unsigned write = LOONGGPU_CPU_ACCESS_WRITE;
   struct request submit = {
      .ws = ws, .who = 2, .wait_cpu_lease = true,
      .views = views, .count = ARRAY_SIZE(views),
   };
   pthread_t thread;

   assert(retired_va < first_va && first_va < second_va);
   views[2].allow_destroyed = true;
   loonggpu_winsys_va_free_token(ws, retired_va, 1, views[2].token);
   assert(!loonggpu_winsys_bo_cpu_access_begin(ws, second, 0, 4, write, 0, &second_lease));
   reset_gates(ws);
   assert(!pthread_create(&thread, NULL, run_request, &submit));
   await_flag(&lease_waiting);
   pthread_mutex_lock(&admission_gate);
   assert(!entered[2] && !finished[2]);
   pthread_mutex_unlock(&admission_gate);
   pthread_mutex_lock(&ws->lock);
   assert(!first->resource_references && !ws->resources);
   pthread_mutex_unlock(&ws->lock);
   /* The waiting submit must leave the other BO available to the CPU. */
   assert(!loonggpu_winsys_bo_cpu_access_begin(ws, first, 0, 4, write, 0, &first_lease));
   assert(!loonggpu_winsys_bo_cpu_access_end(first_lease));
   assert(!loonggpu_winsys_bo_cpu_access_end(second_lease));
   assert(!pthread_join(thread, NULL) && !submit.result && submit.job);
   pthread_mutex_lock(&ws->lock);
   assert(submit.job->resources->count == 2);
   assert(first->resource_references == 1 && second->resource_references == 1);
   pthread_mutex_unlock(&ws->lock);
   signal_job(submit.job->done, 1, 0);
   assert(!wait_retired_result(submit.job, 2000000000));
   loonggpu_job_destroy(submit.job);
   loonggpu_winsys_bo_destroy(ws, first);
   loonggpu_winsys_bo_destroy(ws, second);
   registration_hook = NULL;
   loonggpu_winsys_destroy(ws);
   scenarios++;
}

int main(void)
{
   alarm(30); unsetenv("LOONGVK_VA_OFFSET");
   const int errors[] = {0, -EINVAL, -ENOENT};
   for (unsigned bind = 0; bind < 2; bind++) {
      for (unsigned i = 0; i < sizeof(errors) / sizeof(errors[0]); i++)
         publication_and_independent_producer(bind, errors[i]);
      retirement_between_capture_and_ioctl(bind);
   }
   for (unsigned bind = 0; bind < 2; bind++) {
      later_publication_result(bind, 0);
      later_publication_result(bind, -EINVAL);
      later_publication_result(bind, -ENOMEM);
   }
   empty_publication_loss();
   dependency_overflow_and_close();
   partially_bound_buffer_capture();
   partial_capture_unwind();
   retained_bind_dependency_close();
   explicit_unpublished_producer();
   range_scoped_hazards();
   explicit_submit_waits_for_cpu_transfer();
   for (uint32_t i = 1001; i <= next_sync; i++) assert(!syncs[i].alive);
   printf("PASS: %u hazard publication/ref lifetime scenarios with real pthread admission and retirement\n", scenarios);
}
