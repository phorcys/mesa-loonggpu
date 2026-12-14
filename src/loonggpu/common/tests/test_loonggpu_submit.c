/* SPDX-License-Identifier: MIT */
/* Actual winsys + job service, real pthread/eventfd, deterministic DRM edge. */
#define LOONGGPU_TEST_WITH_SUBMIT
int lifetime_fixture_main(void);
#define main lifetime_fixture_main
#include "test_loonggpu_winsys_lifetime.c"
#undef main
#ifdef LOONGGPU_TEST_WINSYS_CALLOC
#define calloc LOONGGPU_TEST_WINSYS_CALLOC
#endif
#include "../loonggpu_submit.c"
#ifdef LOONGGPU_TEST_WINSYS_CALLOC
#undef calloc
#endif
#ifndef LOONGGPU_TEST_WITH_DMABUF
#include "../loonggpu_sync.c"
#include "../loonggpu_dmabuf.c"
#endif

struct fake_sync { bool alive, published; int event, payload, inspection; };
static struct fake_sync syncs[8192];
static uint32_t next_sync = 1000;
static uint32_t sync_create_fail_handle;
static pthread_mutex_t sync_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t sync_changed = PTHREAD_COND_INITIALIZER;
static int registration_error, admission_error;
/* Admission injectors: a non-empty sequence overrides the static error per
 * call so the bounded retry path is deterministic. */
static int exec_admission_sequence[8];
static unsigned exec_admission_sequence_count, exec_admission_next;
static int bind_admission_sequence[8];
static unsigned bind_admission_sequence_count, bind_admission_next;
static bool inline_complete;
static void (*bind_accepted_hook)(uint32_t done);
static unsigned exec_calls, batch_count;
static unsigned scoped_exec_calls;
static uint32_t scoped_exec_range_count;
static struct drm_loonggpu_exec_range scoped_exec_ranges[DRM_LOONGGPU_EXEC_SCOPE_MAX_RANGES];
static uint32_t last_exec_done;
static int (*registration_hook)(uint32_t handle);

static void check_published_inputs(const struct drm_loonggpu_sync *inputs, uint32_t count)
{
   pthread_mutex_lock(&sync_lock);
   for (uint32_t i = 0; i < count; i++) {
      uint32_t handle = inputs[i].handle;
      if (handle > 1000 && handle <= next_sync)
         assert(syncs[handle].alive && syncs[handle].published);
   }
   pthread_mutex_unlock(&sync_lock);
}
static struct drm_loonggpu_vm_bind_op captured_ops[LOONGGPU_WINSYS_BIND_MAX_OPS];
static unsigned exec_input_count, bind_input_count;
static unsigned exec_output_count;
static void (*exec_capture_hook)(uint32_t queue, uint32_t ib_count);
static void (*exec_ib_capture_hook)(const struct drm_loonggpu_exec_ib *, uint32_t);
static void (*exec_accepted_hook)(void);
static pthread_mutex_t exec_fixture_lock = PTHREAD_MUTEX_INITIALIZER;
static struct drm_loonggpu_sync captured_exec_inputs[DRM_LOONGGPU_MAX_SYNC_INPUTS];
static struct drm_loonggpu_sync captured_exec_outputs[16];
static struct drm_loonggpu_sync captured_bind_inputs[DRM_LOONGGPU_MAX_SYNC_INPUTS];
static int wait_retired_result(struct loonggpu_job *job, uint64_t timeout);

int loonggpu_drm_syncobj_create(int fd, uint32_t *handle)
{
   (void)fd;
   pthread_mutex_lock(&sync_lock);
   if (next_sync + 1 == sync_create_fail_handle) {
      pthread_mutex_unlock(&sync_lock);
      return -ENOMEM;
   }
   *handle = ++next_sync; assert(*handle < 8192);
   syncs[*handle] = (struct fake_sync){.alive = true, .event = -1};
   pthread_mutex_unlock(&sync_lock);
   return 0;
}
int loonggpu_drm_syncobj_destroy(int fd, uint32_t handle)
{
   (void)fd;
   pthread_mutex_lock(&sync_lock);
   assert(syncs[handle].alive); syncs[handle].alive = false;
   pthread_cond_broadcast(&sync_changed);
   pthread_mutex_unlock(&sync_lock);
   return 0;
}
int loonggpu_drm_syncobj_eventfd(int fd, uint32_t handle, int event)
{
   (void)fd;
   pthread_mutex_lock(&sync_lock);
   assert(syncs[handle].alive && syncs[handle].event == -1);
   if (!registration_error) syncs[handle].event = event;
   pthread_mutex_unlock(&sync_lock);
   if (!registration_error && registration_hook)
      return registration_hook(handle);
   return registration_error;
}
int loonggpu_drm_syncobj_status(int fd, uint32_t handle, int *status)
{
   (void)fd;
   pthread_mutex_lock(&sync_lock);
   assert(syncs[handle].alive);
   int ret = syncs[handle].inspection;
   if (!ret) *status = syncs[handle].payload;
   pthread_mutex_unlock(&sync_lock);
   return ret;
}
static void signal_job(uint32_t handle, int payload, int inspection)
{
   pthread_mutex_lock(&sync_lock);
   assert(syncs[handle].alive && syncs[handle].event >= 0);
   syncs[handle].published = true;
   syncs[handle].payload = payload;
   syncs[handle].inspection = inspection;
   uint64_t one = 1;
   assert(write(syncs[handle].event, &one, sizeof(one)) == sizeof(one));
   pthread_mutex_unlock(&sync_lock);
}
int loonggpu_drm_vm_bind_syncs(int fd, uint32_t vm, uint32_t flags,
                             const struct drm_loonggpu_vm_bind_op *op, uint32_t n,
                             const struct drm_loonggpu_sync *in, uint32_t ni,
                             const struct drm_loonggpu_sync *out, uint32_t no)
{
   /* Request flags never carry the sync-array format bit. */
   assert(!(flags & DRM_LOONGGPU_SUBMIT_SYNCS));
   assert(!(flags & ~DRM_LOONGGPU_VM_BIND_ASYNC));
   assert(ni <= DRM_LOONGGPU_MAX_SYNC_INPUTS);
   check_published_inputs(in, ni);
   bind_input_count = ni;
   if (ni) memcpy(captured_bind_inputs, in, ni * sizeof(*in));
   assert(no && no <= 16 && !out[no - 1].flags && !out[no - 1].point);
   uint32_t done = out[no - 1].handle;
   native_binds++;
   batch_count = n;
   assert(n <= LOONGGPU_WINSYS_BIND_MAX_OPS);
   if (n) memcpy(captured_ops, op, n * sizeof(*op));
   int injected = bind_error;
   if (bind_admission_next < bind_admission_sequence_count)
      injected = bind_admission_sequence[bind_admission_next++];
   if (injected)
      return injected;
   int ret = loonggpu_drm_vm_bind(fd, vm, flags, op, n, NULL, 0, &done, 1);
   if (!ret) {
      pthread_mutex_lock(&sync_lock);
      syncs[done].published = true;
      pthread_mutex_unlock(&sync_lock);
   }
   if (!ret && bind_accepted_hook && syncs[done].event >= 0) bind_accepted_hook(done);
   if (!ret && inline_complete && syncs[done].event >= 0) signal_job(done, 1, 0);
   return ret;
}
int loonggpu_drm_exec_syncs(int fd, uint32_t queue, uint32_t exec_flags, const struct drm_loonggpu_exec_ib *ibs,
                          uint32_t count, const struct drm_loonggpu_sync *in, uint32_t ni,
                          const struct drm_loonggpu_sync *out, uint32_t no)
{
   (void)fd; (void)queue; (void)ibs; (void)count;
   pthread_mutex_lock(&exec_fixture_lock);
   assert(ni <= DRM_LOONGGPU_MAX_SYNC_INPUTS);
   check_published_inputs(in, ni);
   exec_input_count = ni;
   if (ni) memcpy(captured_exec_inputs, in, ni * sizeof(*in));
   exec_output_count = no;
   assert(no <= sizeof(captured_exec_outputs) / sizeof(captured_exec_outputs[0]));
   if (no) memcpy(captured_exec_outputs, out, no * sizeof(*out));
   exec_calls++;
   if (exec_ib_capture_hook) exec_ib_capture_hook(ibs, count);
   if (exec_capture_hook) exec_capture_hook(queue, count);
   assert(no && no <= 16 && !out[no - 1].flags && !out[no - 1].point);
   int injected = admission_error;
   if (exec_admission_next < exec_admission_sequence_count)
      injected = exec_admission_sequence[exec_admission_next++];
   if (injected) {
      pthread_mutex_unlock(&exec_fixture_lock);
      return injected;
   }
   last_exec_done = out[no - 1].handle;
   pthread_mutex_lock(&sync_lock);
   for (uint32_t i = 0; i < no; i++)
      if (out[i].handle > 1000 && out[i].handle <= next_sync) {
         assert(syncs[out[i].handle].alive);
         syncs[out[i].handle].published = true;
      }
   syncs[last_exec_done].published = true;
   pthread_mutex_unlock(&sync_lock);
   if (exec_accepted_hook) exec_accepted_hook();
   if (inline_complete) signal_job(out[no - 1].handle, 1, 0);
   pthread_mutex_unlock(&exec_fixture_lock);
   return 0;
}

int loonggpu_drm_exec_syncs_scoped(int fd, uint32_t queue, uint32_t exec_flags,
                                   const struct drm_loonggpu_exec_ib *ibs,
                                   uint32_t count,
                                   const struct drm_loonggpu_sync *in,
                                   uint32_t ni,
                                   const struct drm_loonggpu_sync *out,
                                   uint32_t no,
                                   const struct drm_loonggpu_exec_range *ranges,
                                   uint32_t range_count)
{
   assert(ranges && range_count &&
          range_count <= DRM_LOONGGPU_EXEC_SCOPE_MAX_RANGES);
   scoped_exec_calls++;
   scoped_exec_range_count = range_count;
   memcpy(scoped_exec_ranges, ranges, range_count * sizeof(*ranges));
   return loonggpu_drm_exec_syncs(fd, queue, exec_flags, ibs, count, in, ni, out, no);
}

int loonggpu_drm_exec_scoped(int fd, uint32_t queue,
                             const struct drm_loonggpu_exec_ib *ibs,
                             uint32_t count,
                             const uint32_t *in, uint32_t ni,
                             const uint32_t *out, uint32_t no,
                             const struct drm_loonggpu_exec_range *ranges,
                             uint32_t range_count)
{
   assert(ranges && range_count &&
          range_count <= DRM_LOONGGPU_EXEC_SCOPE_MAX_RANGES);
   scoped_exec_calls++;
   scoped_exec_range_count = range_count;
   memcpy(scoped_exec_ranges, ranges, range_count * sizeof(*ranges));
   return loonggpu_drm_exec(fd, queue, ibs, count, in, ni, out, no);
}
int64_t loonggpu_drm_timeout_to_abs(uint64_t relative)
{
   struct timespec t; assert(!clock_gettime(CLOCK_MONOTONIC, &t));
   if (relative == UINT64_MAX) return INT64_MAX;
   return !relative ? 0 : (int64_t)t.tv_sec * 1000000000 + t.tv_nsec + relative;
}
static void await_destroy(uint32_t handle)
{
   struct timespec deadline; assert(!clock_gettime(CLOCK_REALTIME, &deadline));
   deadline.tv_sec += 2;
   pthread_mutex_lock(&sync_lock);
   while (syncs[handle].alive)
      assert(!pthread_cond_timedwait(&sync_changed, &sync_lock, &deadline));
   pthread_mutex_unlock(&sync_lock);
}
/* Bounded wait for the observer thread to leave a completion's job out of the
 * pending list; used where a test has no job owner but must observe the exact
 * error classification before asserting non-sticky behaviour. */
static void await_completion_observed(struct loonggpu_winsys *ws, uint32_t done)
{
   assert(ws && ws->submit);
   for (unsigned i = 0; i < 2000; i++) {
      bool pending = false;
      pthread_mutex_lock(&ws->submit->lock);
      for (struct loonggpu_job *job = ws->submit->pending; job; job = job->next)
         pending |= job->done == done;
      pthread_mutex_unlock(&ws->submit->lock);
      if (!pending)
         return;
      struct timespec slice = {.tv_nsec = 1000000};
      nanosleep(&slice, NULL);
   }
   assert(!"completion was never observed");
}

static struct loonggpu_winsys *make_submit_ws(void)
{
   registration_error = admission_error = 0; inline_complete = false; bind_accepted_hook = NULL;
   exec_input_count = bind_input_count = 0;
   exec_admission_sequence_count = exec_admission_next = 0;
   bind_admission_sequence_count = bind_admission_next = 0;
   scoped_exec_calls = 0;
   scoped_exec_range_count = 0;
   hold_wait = false;
   struct loonggpu_winsys *ws = make_ws();
   ws->info.features = DRM_LOONGGPU_FEATURE_TIMELINE_SYNCS;
   return ws;
}

static void exact_span_exec_path(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t va = bind_bo(ws, bo, 0);
   struct loonggpu_resource_view bounded = view(ws, va);
   struct drm_loonggpu_exec_ib ib = {.addr = va, .size_dw = 16};
   struct loonggpu_job *job = NULL;

   ws->info.features |= DRM_LOONGGPU_FEATURE_EXEC_VA_SCOPE;
   bounded.offset = 1024;
   bounded.size = 4096;
   assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT,
                                  &ib, 1, NULL, 0, NULL, 0,
                                  &bounded, 1, &job));
   assert(job && scoped_exec_calls == 1 && scoped_exec_range_count == 1);
   assert(scoped_exec_ranges[0].addr == va &&
          scoped_exec_ranges[0].range == 16384);
   signal_job(job->done, 1, 0);
   assert(!wait_retired_result(job, 2000000000));
   loonggpu_job_destroy(job);

   /* Unknown extent retains the conservative whole-VM wrapper. */
   bounded.offset = bounded.size = 0;
   job = NULL;
   assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT,
                                  &ib, 1, NULL, 0, NULL, 0,
                                  &bounded, 1, &job));
   assert(job && scoped_exec_calls == 1);
   signal_job(job->done, 1, 0);
   assert(!wait_retired_result(job, 2000000000));
   loonggpu_job_destroy(job);
   /* Older timeline-capable kernels receive the same bounded IB and views
    * through the legacy whole-VM EXEC. */
   ws->info.features &= ~DRM_LOONGGPU_FEATURE_EXEC_VA_SCOPE;
   bounded.size = 4096;
   job = NULL;
   assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT,
                                  &ib, 1, NULL, 0, NULL, 0,
                                  &bounded, 1, &job));
   assert(job && scoped_exec_calls == 1);
   signal_job(job->done, 1, 0);
   assert(!wait_retired_result(job, 2000000000));
   loonggpu_job_destroy(job);
   loonggpu_winsys_va_free_token(ws, va, 1, bounded.token);
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_winsys_destroy(ws);
   puts("PASS: exact resource extents use scoped EXEC and unknown extents keep whole-VM admission");
}
static void complete_mapping_exec_path(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   const uint32_t page = ws->info.gpu_page_size;
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, page, 0);
   uint64_t va = bind_bo(ws, bo, 0);
   struct drm_loonggpu_exec_ib ib = {.addr = va, .size_dw = 16};
   struct loonggpu_resource_view views[DRM_LOONGGPU_EXEC_SCOPE_MAX_RANGES + 1];
   for (unsigned i = 0; i < ARRAY_SIZE(views); i++) {
      views[i] = view(ws, va);
      views[i].offset = 4 * i;
   }

   ws->info.features |= DRM_LOONGGPU_FEATURE_EXEC_VA_SCOPE;
   struct loonggpu_job *job = NULL;
   assert(!loonggpu_winsys_submit_explicit(ws, 1, &ib, 1, NULL, 0, NULL, 0,
                                          views, ARRAY_SIZE(views), &job));
   assert(job && scoped_exec_calls == 1 && scoped_exec_range_count == 1);
   assert(scoped_exec_ranges[0].addr == va &&
          scoped_exec_ranges[0].range == page);
   signal_job(job->done, 1, 0);
   assert(!wait_retired_result(job, 2000000000));
   loonggpu_job_destroy(job);
   loonggpu_winsys_va_free_token(ws, va, 1, views[0].token);
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_winsys_destroy(ws);
}

static struct loonggpu_job *submit_bo(struct loonggpu_winsys *ws, struct loonggpu_bo *bo,
                                    uint64_t va, bool drop_owners)
{
   struct loonggpu_resource_view key = view(ws, va);
   struct drm_loonggpu_exec_ib ib = {.addr = va, .size_dw = 16};
   struct loonggpu_job *job;
   assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1, NULL, 0, NULL, 0, &key, 1, &job));
   if (drop_owners) {
      loonggpu_winsys_va_free_token(ws, va, 1, key.token);
      loonggpu_winsys_bo_destroy(ws, bo);
   }
   return job;
}

static struct loonggpu_job *submit_bo_access_policy(struct loonggpu_winsys *ws,
                                                    uint64_t va, uint32_t access,
                                                    enum loonggpu_submit_sync_policy policy)
{
   struct loonggpu_resource_view key = view(ws, va);
   struct drm_loonggpu_exec_ib ib = {.addr = va, .size_dw = 16};
   struct loonggpu_job *job;

   key.access = access;
   assert(!loonggpu_winsys_submit(ws, 1, policy, &ib, 1, NULL, 0, NULL, 0,
                                  &key, 1, &job));
   return job;
}

/* A winsys has one sync contract (MR-042), so a test that starts on the
 * explicit path keeps every later submission explicit - and, on that path, it
 * has to name the dependency the implicit scanner would have added. */
static struct loonggpu_job *submit_bo_access_explicit_wait(struct loonggpu_winsys *ws,
                                                           uint64_t va, uint32_t access,
                                                           uint32_t wait_handle)
{
   struct loonggpu_resource_view key = view(ws, va);
   struct drm_loonggpu_exec_ib ib = {.addr = va, .size_dw = 16};
   struct loonggpu_job *job;
   struct drm_loonggpu_sync in = {.handle = wait_handle};

   key.access = access;
   assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_EXPLICIT, &ib, 1, &in, 1,
                                  NULL, 0, &key, 1, &job));
   return job;
}

static struct loonggpu_job *submit_bo_access_explicit(struct loonggpu_winsys *ws,
                                                      uint64_t va, uint32_t access)
{
   return submit_bo_access_policy(ws, va, access, LOONGGPU_SUBMIT_EXPLICIT);
}

static struct loonggpu_job *submit_bo_access(struct loonggpu_winsys *ws,
                                            uint64_t va,
                                            uint32_t access)
{
   return submit_bo_access_policy(ws, va, access, LOONGGPU_SUBMIT_IMPLICIT);
}
static int wait_result(struct loonggpu_job *job, uint64_t timeout)
{
   int status = 12345, ret = loonggpu_job_wait(job, timeout, &status);
   if (ret) assert(status == 12345);
   return ret ? ret : status;
}
static int wait_retired_result(struct loonggpu_job *job, uint64_t timeout)
{
   int status = 12345, ret = loonggpu_job_wait_retired(job, timeout, &status);
   if (ret) assert(status == 12345);
   return ret ? ret : status;
}
static void delayed_and_abandoned(void)
{
   for (unsigned abandon = 0; abandon < 2; abandon++) {
      struct loonggpu_winsys *ws = make_submit_ws();
      struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
      uint64_t va = bind_bo(ws, bo, 0);
      struct loonggpu_job *job = submit_bo(ws, bo, va, true);
      uint32_t done = job->done;
      assert(wait_result(job, 0) == -ETIME);
      assert(wait_retired_result(job, 1000000) == -ETIME);
      assert(!unmaps && !closes && bo->resource_references == 1 && ws->vas);
      if (abandon) loonggpu_job_destroy(job);
      signal_job(done, 1, 0);
      if (!abandon) {
         assert(!wait_result(job, 2000000000));
         assert(!wait_retired_result(job, 2000000000));
         loonggpu_job_destroy(job);
      } else await_destroy(done);
      assert(unmaps == 1 && closes == 1 && !ws->resources && !ws->bos && !ws->vas);
      loonggpu_winsys_destroy(ws);
   }
}
static void independent_notification(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *a = loonggpu_winsys_bo_create(ws, 16384, 0);
   struct loonggpu_bo *b = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t va = bind_bo(ws, a, 0), vb = bind_bo(ws, b, 0);
   struct loonggpu_job *first = submit_bo(ws, a, va, true);
   struct loonggpu_job *second = submit_bo(ws, b, vb, true);
   pthread_mutex_lock(&gate); hold_wait = true; wait_entered = false;
   pthread_mutex_unlock(&gate);
   signal_job(first->done, 1, 0);
   pthread_mutex_lock(&gate);
   while (!wait_entered) pthread_cond_wait(&changed, &gate);
   pthread_mutex_unlock(&gate);
   assert(!wait_result(first, 0));
   assert(wait_retired_result(first, 0) == -ETIME);
   signal_job(second->done, 1, 0);
   assert(!wait_result(second, 2000000000));
   assert(wait_retired_result(second, 0) == -ETIME);
   pthread_mutex_lock(&gate); hold_wait = false;
   pthread_cond_broadcast(&changed); pthread_mutex_unlock(&gate);
   assert(!wait_retired_result(first, 2000000000));
   assert(!wait_retired_result(second, 2000000000));
   assert(closes == 2 && unmaps == 2);
   loonggpu_job_destroy(first); loonggpu_job_destroy(second);
   loonggpu_winsys_destroy(ws);
}
static void out_of_order_and_inline(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_job *first, *second;
   assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0, NULL, 0, NULL, 0, NULL, 0, &first));
   inline_complete = true;
   assert(!loonggpu_winsys_submit(ws, 2, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0, NULL, 0, NULL, 0, NULL, 0, &second));
   assert(!wait_retired_result(second, 2000000000));
   assert(wait_result(first, 0) == -ETIME);
   signal_job(first->done, 1, 0);
   assert(!wait_retired_result(first, 2000000000));
   loonggpu_job_destroy(first); loonggpu_job_destroy(second);
   loonggpu_winsys_destroy(ws);
}
static void sticky_error_does_not_taint_retirement(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_job *first, *second;

   /* Both jobs are admitted before an unrelated failure becomes sticky. */
   assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0, NULL, 0, NULL, 0,
                                  NULL, 0, &first));
   assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0, NULL, 0, NULL, 0,
                                  NULL, 0, &second));
   loonggpu_winsys_set_error(ws, -EIO);
   assert(wait_result(first, 0) == -EIO);
   assert(wait_retired_result(second, 0) == -EIO);
   signal_job(first->done, 1, 0);
   signal_job(second->done, 1, 0);
   /* Loss interrupts pending public waits, without fabricating retirement.
    * Await actual publication here to check the independent exact results. */
   struct loonggpu_job *jobs[] = {first, second};
   for (unsigned i = 0; i < 2; i++) {
      pthread_mutex_lock(&jobs[i]->lock);
      while (!jobs[i]->retired)
         assert(!pthread_cond_wait(&jobs[i]->changed, &jobs[i]->lock));
      pthread_mutex_unlock(&jobs[i]->lock);
      assert(!wait_retired_result(jobs[i], 0));
   }
   assert(loonggpu_winsys_error(ws) == -EIO);
   loonggpu_job_destroy(first);
   loonggpu_job_destroy(second);
   loonggpu_winsys_destroy(ws);
}
static void retain_errors(void)
{
   for (unsigned inspect = 0; inspect < 2; inspect++) {
      struct loonggpu_winsys *ws = make_submit_ws();
      struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
      struct loonggpu_job *job = submit_bo(ws, bo, bind_bo(ws, bo, 0), true);
      int expected = inspect ? -ENOMEM : -ETIME;
      signal_job(job->done, inspect ? 1 : expected, inspect ? expected : 0);
      int status = 12345;
      assert(!loonggpu_job_wait(job, 2000000000, &status) && status == expected);
      assert(wait_retired_result(job, 2000000000) == expected);
      assert(ws->resources && ws->bos && ws->vas && !unmaps && !closes);
      struct loonggpu_job *other;
      if (inspect) {
         assert(loonggpu_winsys_error(ws) == expected);
         assert(loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0, NULL, 0, NULL, 0, NULL, 0, &other) == expected);
      } else {
         assert(!loonggpu_winsys_error(ws));
         assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0, NULL, 0, NULL, 0, NULL, 0, &other));
         signal_job(other->done, 1, 0);
         assert(!wait_result(other, 2000000000));
         assert(!wait_retired_result(other, 2000000000));
         loonggpu_job_destroy(other);
      }
      loonggpu_winsys_destroy(ws);
      assert(closes == 1 && !unmaps);
      assert(wait_result(job, 0) == expected);
      loonggpu_job_destroy(job);
   }
}
static void shared_owners(void)
{
   /* Success, retained error, and abandoned caller handle all leave the
    * pending job as the sole owner after the independent job retires. */
   for (unsigned mode = 0; mode < 3; mode++) {
      struct loonggpu_winsys *ws = make_submit_ws();
      struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
      uint64_t va = bind_bo(ws, bo, 0);
      struct loonggpu_job *first = submit_bo(ws, bo, va, false);
      struct loonggpu_job *second = submit_bo(ws, bo, va, true);
      uint32_t done = first->done;
      assert(bo->resource_references == 2 && !unmaps && !closes);
      if (mode == 2) loonggpu_job_destroy(first);
      signal_job(second->done, 1, 0);
      assert(!wait_retired_result(second, 2000000000));
      assert(bo->resource_references == 1 && ws->vas && !unmaps && !closes);
      if (mode != 2) assert(wait_result(first, 0) == -ETIME);
      loonggpu_job_destroy(second);
      signal_job(done, mode == 1 ? -ENOENT : 1, 0);
      if (mode == 2) await_destroy(done);
      else {
         assert(wait_retired_result(first, 2000000000) == (mode == 1 ? -ENOENT : 0));
         loonggpu_job_destroy(first);
      }
      if (mode == 1) {
         assert(ws->resources && ws->vas && bo->resource_references == 1);
         assert(!unmaps && !closes);
      } else assert(!ws->resources && !ws->vas && !ws->bos && unmaps == 1 && closes == 1);
      loonggpu_winsys_destroy(ws);
      assert(closes == 1);
   }
}
static void admission_and_close(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t va = bind_bo(ws, bo, 0);
   struct loonggpu_resource_view key = view(ws, va);
   struct drm_loonggpu_exec_ib ib = {.addr = va + 16384 - 32, .size_dw = 16};
   struct loonggpu_job *job;
   unsigned before = exec_calls;
   assert(loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1, NULL, 0, NULL, 0, &key, 1, &job) == -EINVAL);
   ib.addr = va;
   assert(loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1, NULL, 0, NULL, 0, NULL, 0, &job) == -EINVAL);
   assert(loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1, NULL, 0, NULL, 16, &key, 1, &job) == -E2BIG);
   registration_error = -EMFILE;
   assert(loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1, NULL, 0, NULL, 0, &key, 1, &job) == -EMFILE);
   assert(exec_calls == before && !job && !bo->resource_references && !ws->resources);
   registration_error = 0; admission_error = -EINVAL;
   assert(loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1, NULL, 0, NULL, 0, &key, 1, &job) == -EINVAL);
   assert(!job && !bo->resource_references && !ws->resources);
   admission_error = 0;
   job = submit_bo(ws, bo, va, true);
   loonggpu_winsys_destroy(ws); /* Pending producer must not block teardown. */
   assert(wait_result(job, 0) == -ECANCELED);
   assert(wait_retired_result(job, 0) == -ECANCELED);
   assert(closes == 1 && !unmaps);
   loonggpu_job_destroy(job);
}

static struct loonggpu_job *bind_submit(struct loonggpu_winsys *ws,
                                        struct loonggpu_bo *bo, uint64_t va)
{
   struct loonggpu_job *job;
   assert(!loonggpu_winsys_bind_submit(ws, bo, 0, view(ws, va),
                                      NULL, 0, NULL, 0, &job));
   return job;
}

static void managed_bind_pipeline(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t va = loonggpu_winsys_va_alloc(ws, 1);
   struct loonggpu_resource_view key = view(ws, va);
   struct loonggpu_job *map = bind_submit(ws, bo, va);
   assert(!waits && bo->resource_references == 1 && !ws->vas->busy);
   assert(wait_result(map, 0) == -ETIME);
   struct loonggpu_job *exec = submit_bo(ws, bo, va, false);
   struct loonggpu_job *unmap = bind_submit(ws, NULL, va);
   assert(bo->resource_references == 3 && ws->vas->release_requested);
   struct loonggpu_resources *invalid;
   assert(loonggpu_winsys_resources_acquire(ws, &key, 1, &invalid) == -EINVAL);
   loonggpu_winsys_va_free_token(ws, va, 1, key.token);
   loonggpu_winsys_bo_destroy(ws, bo);
   assert(!closes && loonggpu_winsys_va_alloc(ws, 1) != va);
   signal_job(map->done, 1, 0);
   assert(!wait_retired_result(map, 2000000000));
   assert(bo->resource_references == 2 && !closes && unmaps == 1);
   /* Kernel completion can precede userspace observation of older jobs.
    * Successful UNMAP still cannot free a VA owned by the EXEC snapshot. */
   signal_job(unmap->done, 1, 0);
   assert(!wait_retired_result(unmap, 2000000000));
   assert(bo->resource_references == 1 && ws->vas->unmapped && !closes);
   assert(loonggpu_winsys_va_alloc(ws, 1) != va);
   signal_job(exec->done, 1, 0);
   assert(!wait_retired_result(exec, 2000000000));
   assert(closes == 1 && unmaps == 1 && !waits && !ws->resources);
   assert(loonggpu_winsys_va_alloc(ws, 1) == va);
   loonggpu_job_destroy(map); loonggpu_job_destroy(exec); loonggpu_job_destroy(unmap);
   loonggpu_winsys_destroy(ws);
}

static void managed_bind_errors(void)
{
   for (unsigned unmap = 0; unmap < 2; unmap++) {
      for (unsigned mode = 0; mode < 5; mode++) {
         struct loonggpu_winsys *ws = make_submit_ws();
         struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
         uint64_t va = unmap ? bind_bo(ws, bo, 0) : loonggpu_winsys_va_alloc(ws, 1);
         struct loonggpu_job *job = NULL;
         struct loonggpu_resource_view key = view(ws, va);
         if (mode == 0) {
            bind_error = -ENOMEM;
            assert(loonggpu_winsys_bind_submit(ws, unmap ? NULL : bo, 0, key,
                                               NULL, 0, NULL, 0, &job) == -ENOSPC);
            assert(!job && !ws->resources && !bo->resource_references);
            assert(!ws->vas->busy && !ws->vas->release_requested && !ws->error);
            assert(ws->vas->bo == (unmap ? bo : NULL));
            bind_error = 0;
         } else {
            job = bind_submit(ws, unmap ? NULL : bo, va);
            loonggpu_winsys_bo_destroy(ws, bo);
            loonggpu_winsys_va_free_token(ws, va, 1, key.token);
            assert(!closes);
            if (mode == 1 || mode == 4) {
               /* Allocation errors after admission are failed completions,
                * never recoverable admission ENOSPC. Keep their owners. */
               int error = mode == 1 ? -ETIME : -ENOMEM;
               signal_job(job->done, error, 0);
               assert(wait_retired_result(job, 2000000000) == error);
               assert(ws->resources && ws->vas && !closes && !ws->error);
            } else if (mode == 2) {
               uint32_t done = job->done;
               loonggpu_job_destroy(job); job = NULL;
               signal_job(done, 1, 0);
               await_destroy(done);
               assert(closes == 1 && !ws->resources && !ws->vas);
            }
         }
         loonggpu_winsys_destroy(ws);
         if (mode == 3) assert(wait_result(job, 0) == -ECANCELED);
         loonggpu_job_destroy(job);
         assert(closes == 1);
      }
   }
}

static void managed_bind_admission(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t va = loonggpu_winsys_va_alloc(ws, 1);
   struct loonggpu_resource_view key = view(ws, va), stale = key;
   struct loonggpu_job *job = NULL;
   stale.token++;
   assert(loonggpu_winsys_bind_submit(ws, bo, 0, stale, NULL, 0, NULL, 0, &job) == -EINVAL);
   assert(loonggpu_winsys_bind_submit(ws, bo, UINT64_MAX, key, NULL, 0, NULL, 0, &job) == -EINVAL);
   assert(loonggpu_winsys_bind_submit(ws, NULL, 0, key, NULL, 0, NULL, 0, &job) == -EINVAL);
   bo->resource_references = UINT_MAX;
   assert(loonggpu_winsys_bind_submit(ws, bo, 0, key, NULL, 0, NULL, 0, &job) == -EOVERFLOW);
   bo->resource_references = 0;
   registration_error = -EMFILE;
   assert(loonggpu_winsys_bind_submit(ws, bo, 0, key, NULL, 0, NULL, 0, &job) == -EMFILE);
   registration_error = 0;
   assert(!job && !maps && !ws->resources && !ws->vas->bo && !ws->vas->busy);
   inline_complete = true;
   job = bind_submit(ws, bo, va);
   assert(!wait_retired_result(job, 2000000000));
   assert(ws->vas->bo == bo && !ws->vas->busy && !bo->resource_references && !waits);
   loonggpu_job_destroy(job);
   job = bind_submit(ws, NULL, va);
   assert(!wait_retired_result(job, 2000000000));
   assert(!ws->vas && maps == 1 && unmaps == 1 && !waits);
   loonggpu_job_destroy(job);
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_winsys_destroy(ws);

   ws = make_submit_ws();
   bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   va = loonggpu_winsys_va_alloc(ws, 1);
   bind_error = -EIO;
   assert(loonggpu_winsys_bind_submit(ws, bo, 0, view(ws, va),
                                      NULL, 0, NULL, 0, &job) == -EIO);
   assert(!job && ws->error == -EIO && ws->resources && ws->vas->bo == bo);
   assert(bo->resource_references == 1 && !ws->vas->busy && !closes);
   loonggpu_winsys_destroy(ws);
}
static void batch_counts(void)
{
   const unsigned counts[] = {0, 1, 2, 16, LOONGGPU_WINSYS_BIND_MAX_OPS};
   for (unsigned c = 0; c < sizeof(counts) / sizeof(*counts); c++) {
      unsigned n = counts[c];
      struct loonggpu_winsys *ws = make_submit_ws();
      struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 32768, 0);
      struct loonggpu_bind *binds = n ? calloc(n, sizeof(*binds)) : NULL;
      for (unsigned i = 0; i < n; i++) {
         uint64_t va = loonggpu_winsys_va_alloc(ws, 1);
         assert(va != UINT64_MAX);
         binds[i] = (struct loonggpu_bind){bo, (i % 2) * 16384, view(ws, va)};
      }
      struct loonggpu_job *job;
      unsigned calls = native_binds;
      inline_complete = true;
      assert(!loonggpu_winsys_bind_batch_submit(ws, binds, n, NULL, 0, NULL, 0, &job));
      assert(native_binds == calls + 1 && batch_count == n);
      assert(!wait_retired_result(job, 2000000000));
      loonggpu_job_destroy(job);
      assert(maps == n && !unmaps && !waits && !bo->resource_references);
      for (unsigned i = 0; i < n; i++) {
         assert(captured_ops[i].op == DRM_LOONGGPU_VM_BIND_OP_MAP &&
                captured_ops[i].addr == binds[i].view.va &&
                captured_ops[i].bo_handle == bo->handle &&
                captured_ops[i].offset == binds[i].offset && captured_ops[i].range == 16384);
         binds[i].bo = NULL; binds[i].offset = 0;
      }
      assert(!loonggpu_winsys_bind_batch_submit(ws, binds, n, NULL, 0, NULL, 0, &job));
      assert(native_binds == calls + 2 && batch_count == n);
      assert(!wait_retired_result(job, 2000000000));
      loonggpu_job_destroy(job);
      assert(unmaps == n && !waits && !ws->vas && !ws->resources);
      loonggpu_winsys_bo_destroy(ws, bo);
      assert(closes == 1);
      loonggpu_winsys_destroy(ws); free(binds);
   }
}
static void batch_mixed(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *old = loonggpu_winsys_bo_create(ws, 16384, 0);
   struct loonggpu_bo *fresh = loonggpu_winsys_bo_create(ws, 16384, 0);
   struct loonggpu_bind binds[4];
   struct loonggpu_resource_view old_views[2], new_views[2];
   for (unsigned i = 0; i < 4; i++) {
      uint64_t va = i % 2 ? loonggpu_winsys_va_alloc(ws, 1) : bind_bo(ws, old, 0);
      binds[i] = (struct loonggpu_bind){i % 2 ? fresh : NULL, 0, view(ws, va)};
      if (i % 2) new_views[i / 2] = binds[i].view;
      else old_views[i / 2] = binds[i].view;
   }
   struct loonggpu_resources *old_set, *new_set;
   assert(!loonggpu_winsys_resources_acquire(ws, old_views, 2, &old_set));
   /* The two pre-existing MAPs use the checked synchronous fixture path.
    * Start the batch assertions at their own observation boundary. */
   waits = 0;
   struct loonggpu_job *job;
   unsigned calls = native_binds;
   assert(!loonggpu_winsys_bind_batch_submit(ws, binds, 4, NULL, 0, NULL, 0, &job));
   assert(native_binds == calls + 1 && batch_count == 4);
   for (unsigned i = 0; i < 4; i++)
      assert(captured_ops[i].addr == binds[i].view.va && captured_ops[i].op ==
             (i % 2 ? DRM_LOONGGPU_VM_BIND_OP_MAP : DRM_LOONGGPU_VM_BIND_OP_UNMAP));
   assert(!loonggpu_winsys_resources_acquire(ws, new_views, 2, &new_set));
   struct loonggpu_resources *invalid;
   assert(loonggpu_winsys_resources_acquire(ws, old_views, 2, &invalid) == -EINVAL);
   for (unsigned i = 0; i < 4; i++)
      loonggpu_winsys_va_free_token(ws, binds[i].view.va, 1, binds[i].view.token);
   loonggpu_winsys_bo_destroy(ws, old); loonggpu_winsys_bo_destroy(ws, fresh);
   assert(!closes && !waits);
   signal_job(job->done, 1, 0);
   assert(!wait_retired_result(job, 2000000000));
   assert(!closes && old->resource_references == 2 && fresh->resource_references == 2);
   for (unsigned i = 0; i < 2; i++) {
      assert(old_set->views[i].va->unmapped);
      assert(!new_set->views[i].va->unmapped);
   }
   loonggpu_winsys_resources_release(old_set);
   assert(unmaps == 2 && closes == 1);
   loonggpu_winsys_resources_release(new_set);
   assert(unmaps == 4 && closes == 2 && !ws->vas && !ws->resources);
   loonggpu_job_destroy(job); loonggpu_winsys_destroy(ws);
}
static void batch_rejections(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   struct loonggpu_bind binds[4];
   for (unsigned i = 0; i < 4; i++) {
      uint64_t va = i % 2 ? loonggpu_winsys_va_alloc(ws, 1) : bind_bo(ws, bo, 0);
      binds[i] = (struct loonggpu_bind){i % 2 ? bo : NULL, 0, view(ws, va)};
   }
   struct loonggpu_job *job;
   unsigned calls = native_binds;
   for (unsigned failure = 0; failure < 8; failure++) {
      struct loonggpu_bind bad[4]; memcpy(bad, binds, sizeof(bad));
      int expected = -EINVAL;
      if (failure < 4) bad[failure].view.token++;
      if (failure == 4) bad[3] = bad[1];
      if (failure == 5) { bo->resource_references = UINT_MAX - 2; expected = -EOVERFLOW; }
      if (failure == 6) { registration_error = -EMFILE; expected = -EMFILE; }
      if (failure == 7) { bind_error = -ENOMEM; expected = -ENOSPC; }
      assert(loonggpu_winsys_bind_batch_submit(ws, bad, 4, NULL, 0, NULL, 0, &job) == expected);
      assert(!job && !ws->resources && !ws->error && maps == 2 && !unmaps && !closes);
      assert(bo->resource_references == (failure == 5 ? UINT_MAX - 2 : 0));
      unsigned i = 0;
      for (struct loonggpu_va *va = ws->vas; va; va = va->next, i++)
         assert(!va->busy && !va->release_requested && !va->references &&
                va->bo == (i % 2 ? NULL : bo));
      assert(i == 4 && native_binds == calls + (failure == 7));
      bo->resource_references = 0; registration_error = bind_error = 0;
   }
   assert(loonggpu_winsys_bind_batch_submit(ws, NULL, 1, NULL, 0, NULL, 0, &job) == -EINVAL);
   assert(loonggpu_winsys_bind_batch_submit(ws, binds, LOONGGPU_WINSYS_BIND_MAX_OPS + 1,
                                           NULL, 0, NULL, 0, &job) == -E2BIG);
   assert(!job && !ws->resources);
   loonggpu_winsys_destroy(ws);
}
static void batch_errors_and_close(void)
{
   for (unsigned failure = 0; failure < 5; failure++) {
      struct loonggpu_winsys *ws = make_submit_ws();
      struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
      struct loonggpu_bind binds[3];
      for (unsigned i = 0; i < 3; i++) {
         uint64_t va = loonggpu_winsys_va_alloc(ws, 1);
         binds[i] = (struct loonggpu_bind){bo, 0, view(ws, va)};
      }
      struct loonggpu_job *job;
      if (!failure) bind_error = -EIO;
      assert(loonggpu_winsys_bind_batch_submit(ws, binds, 3, NULL, 0, NULL, 0, &job) ==
             (!failure ? -EIO : 0));
      assert(bo->resource_references == 3);
      for (unsigned i = 0; i < 3; i++)
         loonggpu_winsys_va_free_token(ws, binds[i].view.va, 1, binds[i].view.token);
      loonggpu_winsys_bo_destroy(ws, bo);
      assert(!closes && !unmaps);
      if (failure == 1 || failure == 2) {
         signal_job(job->done, failure == 1 ? -ENOENT : 0, failure == 2 ? -EIO : 0);
         assert(wait_retired_result(job, 2000000000) == (failure == 1 ? -ENOENT : -EIO));
      }
      if (failure == 4) {
         uint32_t done = job->done;
         loonggpu_job_destroy(job); job = NULL;
         signal_job(done, 1, 0); await_destroy(done);
         assert(!ws->resources && !ws->vas && closes == 1 && unmaps == 3);
      } else assert(ws->resources && !closes && !unmaps);
      loonggpu_winsys_destroy(ws);
      if (failure == 3) assert(wait_result(job, 0) == -ECANCELED);
      loonggpu_job_destroy(job); assert(closes == 1);
   }
}

static void foreign_fd_close_does_not_drop_pending_job(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   assert(bo);

   /* Model a foreign dma-buf: PRIME import aliases the one GEM owner, while
    * the exporter FD is closed before any MAP/EXEC retirement can occur. */
   int foreign_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   assert(foreign_fd >= 0);
   import_id = bo->handle;
   struct loonggpu_bo *foreign = loonggpu_winsys_bo_import(ws, foreign_fd, 16384);
   assert(foreign == bo && bo->references == 2);
   assert(!close(foreign_fd));
   bool busy = false;
   struct loonggpu_cpu_lease *lease = NULL;
   assert(loonggpu_winsys_bo_wait_idle(ws, foreign, 0, &busy) == -EOPNOTSUPP && busy);
   assert(loonggpu_winsys_bo_cpu_access_begin(
             ws, foreign, 0, 4, LOONGGPU_CPU_ACCESS_READ, 0, &lease) ==
          -EOPNOTSUPP);
   assert(!lease);

   uint64_t va = bind_bo(ws, foreign, 0);
   loonggpu_winsys_bo_destroy(ws, bo); /* the exporter wrapper is gone */
   assert(bo->references == 1);
   struct loonggpu_job *job = submit_bo(ws, foreign, va, true);
   assert(bo->references == 0 && bo->resource_references == 1);
   assert(!closes && !unmaps);

   signal_job(job->done, 1, 0);
   assert(!wait_retired_result(job, 2000000000));
   assert(closes == 1 && unmaps == 1 && !ws->bos && !ws->vas);
   loonggpu_job_destroy(job);
   loonggpu_winsys_destroy(ws);
}

static void *finish_cpu_map_bind(void *arg)
{
   struct loonggpu_job *job = arg;
   struct timespec delay = {.tv_nsec = 10000000};
   nanosleep(&delay, NULL);
   signal_job(job->done, 1, 0);
   return NULL;
}

static void cpu_initial_bind_wait(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t va = loonggpu_winsys_va_alloc(ws, 16384);
   struct loonggpu_job *map = bind_submit(ws, bo, va);
   struct loonggpu_cpu_lease *lease = NULL;
   unsigned access = LOONGGPU_CPU_ACCESS_WRITE | LOONGGPU_CPU_ACCESS_UNSYNCHRONIZED;
   /* Metadata has not retired; even UNSYNCHRONIZED must not acquire yet.
    * Zero timeout distinguishes a bounded bind wait from data -EBUSY. */
   assert(loonggpu_winsys_bo_cpu_access_begin(ws, bo, 0, bo->size, access, 0,
                                              &lease) == -ETIME);
   assert(!lease && !bo->cpu_write_lease && bo->resource_references == 1);
   pthread_t producer;
   assert(!pthread_create(&producer, NULL, finish_cpu_map_bind, map));
   assert(!loonggpu_winsys_bo_cpu_access_begin(ws, bo, 0, bo->size, access,
                                               2000000000, &lease));
   assert(!pthread_join(producer, NULL));
   assert(lease && bo->cpu_write_lease && !bo->resource_references);
   /* A new VA for the same allocation need not wait for the CPU writer.
    * Finishing its MAP must not permit EXEC or UNMAP during the lease. */
   uint64_t alias = loonggpu_winsys_va_alloc(ws, 16384);
   struct loonggpu_job *other = bind_submit(ws, bo, alias);
   signal_job(other->done, 1, 0);
   assert(!wait_retired_result(other, 2000000000));
   loonggpu_job_destroy(other);
   struct loonggpu_resource_view alias_key = view(ws, alias);
   struct loonggpu_resources *blocked = NULL;
   assert(loonggpu_winsys_resources_acquire(ws, &alias_key, 1, &blocked) == -EBUSY);
   assert(loonggpu_winsys_bind_submit(ws, NULL, 0, alias_key, NULL, 0, NULL, 0, &other) == -EBUSY);
   assert(!loonggpu_winsys_bo_cpu_access_end(lease));
   other = bind_submit(ws, NULL, alias);
   signal_job(other->done, 1, 0);
   assert(!wait_retired_result(other, 2000000000));
   loonggpu_job_destroy(other);
   struct loonggpu_job *exec = submit_bo(ws, bo, va, false);
   struct loonggpu_job *unmap = bind_submit(ws, NULL, va);
   lease = NULL;
   assert(loonggpu_winsys_bo_cpu_access_begin(ws, bo, 0, bo->size, access,
                                              1000000000, &lease) == -EBUSY);
   assert(!lease); /* Mixed bind/data ownership never becomes a hidden GPU wait. */
   signal_job(exec->done, 1, 0);
   assert(!wait_retired_result(exec, 2000000000));
   signal_job(unmap->done, 1, 0);
   assert(!wait_retired_result(unmap, 2000000000));
   loonggpu_job_destroy(unmap);
   loonggpu_job_destroy(exec);
   loonggpu_job_destroy(map);
   loonggpu_winsys_bo_destroy(ws, bo);
   drain_idle_retirement(ws);
   loonggpu_winsys_destroy(ws);
}

static void cpu_access_lease_contract(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t va = bind_bo(ws, bo, 0);
   bool busy = false;
   struct loonggpu_cpu_lease *read_a = NULL, *read_b = NULL, *write = NULL;
   struct loonggpu_job *job = submit_bo(ws, bo, va, false);

   assert(loonggpu_winsys_bo_wait_idle(ws, bo, 0, &busy) == -ETIME && busy);
   assert(loonggpu_winsys_bo_cpu_access_begin(
             ws, bo, 0, 4, LOONGGPU_CPU_ACCESS_READ |
             LOONGGPU_CPU_ACCESS_UNSYNCHRONIZED, 0, &read_a) == -EBUSY);
   assert(!read_a);
   assert(loonggpu_winsys_bo_cpu_access_begin(
             ws, bo, 0, 4, LOONGGPU_CPU_ACCESS_READ, 1000000, &read_a) == -ETIME);
   assert(!read_a);

   signal_job(job->done, 1, 0);
   assert(!wait_retired_result(job, 2000000000));
   assert(!loonggpu_winsys_bo_wait_idle(ws, bo, 0, &busy) && !busy);
   assert(!loonggpu_winsys_bo_cpu_access_begin(
             ws, bo, 0, 4, LOONGGPU_CPU_ACCESS_READ, 0, &read_a));
   assert(!loonggpu_winsys_bo_cpu_access_begin(
             ws, bo, 4, 4, LOONGGPU_CPU_ACCESS_READ, 0, &read_b));
   assert(loonggpu_winsys_bo_cpu_access_begin(
             ws, bo, 0, 4, LOONGGPU_CPU_ACCESS_WRITE |
             LOONGGPU_CPU_ACCESS_UNSYNCHRONIZED, 0, &write) == -EBUSY);
   assert(!write);
   assert(!loonggpu_winsys_bo_cpu_access_end(read_a));
   assert(!loonggpu_winsys_bo_cpu_access_end(read_b));

   assert(!loonggpu_winsys_bo_cpu_access_begin(
             ws, bo, 0, 8, LOONGGPU_CPU_ACCESS_WRITE, 0, &write));
   struct loonggpu_resource_view key = view(ws, va);
   struct loonggpu_resources *blocked_resources = NULL;
   assert(loonggpu_winsys_resources_acquire(ws, &key, 1,
                                             &blocked_resources) == -EBUSY);
   assert(!blocked_resources);
   struct drm_loonggpu_exec_ib ib = {.addr = va, .size_dw = 1};
   struct loonggpu_job *blocked = NULL;
   assert(loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1, NULL, 0, NULL, 0,
                                 &key, 1, &blocked) == -EBUSY);
   assert(!blocked);
   assert(!loonggpu_winsys_bo_cpu_access_end(write));

   /* The lease itself keeps the final BO owner alive until end. */
   assert(!loonggpu_winsys_bo_cpu_access_begin(
             ws, bo, 0, 4, LOONGGPU_CPU_ACCESS_WRITE, 0, &write));
   loonggpu_winsys_bo_destroy(ws, bo);
   assert(!closes);
   assert(!loonggpu_winsys_bo_cpu_access_end(write));
   drain_idle_retirement(ws);
   assert(closes == 1 && !ws->bos && !ws->vas);
   loonggpu_job_destroy(job);
   loonggpu_winsys_destroy(ws);
}

static void managed_hazard_ordering(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t va = bind_bo(ws, bo, 0);
   struct loonggpu_resource_view key = view(ws, va);
   struct loonggpu_job *write = submit_bo_access(
      ws, va, LOONGGPU_RESOURCE_ACCESS_WRITE);
   struct loonggpu_job *read = submit_bo_access(
      ws, va, LOONGGPU_RESOURCE_ACCESS_READ);

   assert(exec_input_count == 1 &&
          captured_exec_inputs[0].handle == write->done);
   signal_job(write->done, 1, 0);
   signal_job(read->done, 1, 0);
   assert(!wait_retired_result(write, 2000000000));
   assert(!wait_retired_result(read, 2000000000));
   loonggpu_winsys_va_free_token(ws, va, 1, key.token);
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_job_destroy(write);
   loonggpu_job_destroy(read);
   loonggpu_winsys_destroy(ws);

   ws = make_submit_ws();
   bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   va = bind_bo(ws, bo, 0);
   key = view(ws, va);
   struct loonggpu_job *read_a = submit_bo_access(
      ws, va, LOONGGPU_RESOURCE_ACCESS_READ);
   struct loonggpu_job *read_b = submit_bo_access(
      ws, va, LOONGGPU_RESOURCE_ACCESS_READ);
   assert(exec_input_count == 0);
   signal_job(read_a->done, 1, 0);
   signal_job(read_b->done, 1, 0);
   assert(!wait_retired_result(read_a, 2000000000));
   assert(!wait_retired_result(read_b, 2000000000));
   loonggpu_winsys_va_free_token(ws, va, 1, key.token);
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_job_destroy(read_a);
   loonggpu_job_destroy(read_b);
   loonggpu_winsys_destroy(ws);
}

static void managed_bind_hazard_and_capacity(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t va = bind_bo(ws, bo, 0);
   struct loonggpu_resource_view key = view(ws, va);
   struct loonggpu_job *exec = submit_bo_access(
      ws, va, LOONGGPU_RESOURCE_ACCESS_WRITE);
   struct loonggpu_job *unmap = NULL;

   assert(!loonggpu_winsys_bind_submit(ws, NULL, 0, key, NULL, 0,
                                       NULL, 0, &unmap));
   assert(bind_input_count == 1 &&
          captured_bind_inputs[0].handle == exec->done);
   loonggpu_winsys_va_free_token(ws, va, 1, key.token);
   loonggpu_winsys_bo_destroy(ws, bo);
   signal_job(exec->done, 1, 0);
   assert(!wait_retired_result(exec, 2000000000));
   signal_job(unmap->done, 1, 0);
   assert(!wait_retired_result(unmap, 2000000000));
   loonggpu_job_destroy(exec);
   loonggpu_job_destroy(unmap);
   loonggpu_winsys_destroy(ws);

   ws = make_submit_ws();
   bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   va = bind_bo(ws, bo, 0);
   key = view(ws, va);
   exec = submit_bo_access(ws, va, LOONGGPU_RESOURCE_ACCESS_WRITE);
   struct drm_loonggpu_sync inputs[LOONGGPU_WINSYS_MAX_HAZARD_INPUTS] = {0};
   for (unsigned i = 0; i < LOONGGPU_WINSYS_MAX_HAZARD_INPUTS; i++)
      inputs[i].handle = 7000 + i;
   unsigned calls = exec_calls;
   struct loonggpu_job *joined = NULL;
   key.access = LOONGGPU_RESOURCE_ACCESS_WRITE;
   inline_complete = true;
   assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0, inputs,
                                 LOONGGPU_WINSYS_MAX_HAZARD_INPUTS,
                                 NULL, 0, &key, 1, &joined));
   assert(joined && exec_calls == calls + 2);
   assert(!wait_retired_result(joined, 2000000000));
   loonggpu_job_destroy(joined); inline_complete = false;
   signal_job(exec->done, 1, 0);
   assert(!wait_retired_result(exec, 2000000000));
   loonggpu_winsys_va_free_token(ws, va, 1, key.token);
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_job_destroy(exec);
   loonggpu_winsys_destroy(ws);
}

/* A published completion only carries terminal operation status.  A timeout is
 * an operation error, internal retry codes are normalized, a dead VM yields
 * the stable VM error, and only a device-level payload is sticky. */
static void published_completion_source(void)
{
   for (unsigned mode = 0; mode < 5; mode++) {
      struct loonggpu_winsys *ws = make_submit_ws();
      struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
      struct loonggpu_job *job = submit_bo(ws, bo, bind_bo(ws, bo, 0), true);
      int payload = mode == 0 ? -ETIMEDOUT : mode == 1 ? -EAGAIN :
                    mode == 2 ? -ESTALE : -EIO;
      int expected = mode == 0 ? -ETIMEDOUT : mode <= 2 ? -ECANCELED : -EIO;
      int sticky = mode == 4 ? -EIO : 0;
      if (mode == 3) {
         /* The VM retired: its stable error wins over the payload errno. */
         vm_query_state = DRM_LOONGGPU_VM_STATE_DEAD;
         vm_query_reason = 2;
         vm_query_last_error = -EIO;
         expected = LOONGGPU_ERROR_VM_DEAD;
      }
      signal_job(job->done, payload, 0);
      int status = 1;
      assert(!loonggpu_job_wait(job, 2000000000, &status) && status == expected);
      assert(wait_retired_result(job, 2000000000) == expected);
      assert(loonggpu_winsys_error(ws) == sticky);
      assert(ws->resources && !unmaps && !closes);
      if (!sticky) {
         /* The device is still usable after a VM-local operation error. */
         struct loonggpu_job *other;
         assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0,
                                        NULL, 0, NULL, 0, NULL, 0, &other));
         signal_job(other->done, 1, 0);
         assert(!wait_retired_result(other, 2000000000));
         loonggpu_job_destroy(other);
      }
      loonggpu_winsys_destroy(ws);
      assert(wait_result(job, 0) == expected);
      loonggpu_job_destroy(job);
   }
   puts("PASS: 5 published completion sources keep timeout/retry/VM-dead as operation status and only EIO sticky");
}

/* Admission retry is bounded and never user-visible: -EAGAIN/-ESTALE are
 * retried with backoff after re-querying VM state and re-capturing publication
 * dependencies; exhaustion yields -ECANCELED.  A single -ETIMEDOUT admission
 * failure is an operation error, only -EIO is device loss. */
static void admission_retry_and_classification(void)
{
   struct loonggpu_job *job = NULL;
   struct loonggpu_vm_failure failure;

   /* Two retry codes, then success. */
   struct loonggpu_winsys *ws = make_submit_ws();
   unsigned calls = exec_calls;
   exec_admission_sequence[0] = -EAGAIN;
   exec_admission_sequence[1] = -ESTALE;
   exec_admission_sequence[2] = 0;
   exec_admission_sequence_count = 3;
   assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0,
                                  NULL, 0, NULL, 0, NULL, 0, &job));
   assert(job && exec_calls == calls + 3 && !loonggpu_winsys_error(ws));
   assert(vm_queries == 2);
   signal_job(job->done, 1, 0);
   assert(!wait_retired_result(job, 2000000000));
   loonggpu_job_destroy(job);
   loonggpu_winsys_destroy(ws);

   /* Budget exhausted: stable -ECANCELED, no sticky loss. */
   ws = make_submit_ws();
   calls = exec_calls;
   for (unsigned i = 0; i < 8; i++)
      exec_admission_sequence[i] = -EAGAIN;
   exec_admission_sequence_count = 8;
   assert(loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0,
                                 NULL, 0, NULL, 0, NULL, 0, &job) ==
          LOONGGPU_ERROR_RETRY_EXHAUSTED);
   assert(!job && exec_calls == calls + 4);
   assert(!loonggpu_winsys_error(ws));
   loonggpu_winsys_destroy(ws);

   /* VM retired during the retry window: stop with the stable VM error. */
   ws = make_submit_ws();
   calls = exec_calls;
   for (unsigned i = 0; i < 8; i++)
      exec_admission_sequence[i] = -ESTALE;
   exec_admission_sequence_count = 8;
   vm_query_state = DRM_LOONGGPU_VM_STATE_DEAD;
   vm_query_reason = 2;
   vm_query_last_error = -EIO;
   vm_query_last_op_id = 0x51;
   assert(!loonggpu_winsys_vm_failure(ws, &failure));
   assert(loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0,
                                 NULL, 0, NULL, 0, NULL, 0, &job) ==
          LOONGGPU_ERROR_VM_DEAD);
   assert(!job && exec_calls == calls + 1 && !loonggpu_winsys_error(ws));
   /* The retry probe kept the kernel's snapshot, and publishing the stable VM
    * status did not turn the record into device loss. */
   assert(loonggpu_winsys_vm_failure(ws, &failure));
   assert(!failure.query_error && failure.state == DRM_LOONGGPU_VM_STATE_DEAD);
   assert(failure.reason == 2 && failure.last_error == -EIO &&
          failure.last_op_id == 0x51);
   assert(!loonggpu_winsys_error(ws));
   loonggpu_winsys_destroy(ws);

   /* One admission timeout is not device loss; -EIO is. */
   ws = make_submit_ws();
   admission_error = -ETIMEDOUT;
   assert(loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0,
                                 NULL, 0, NULL, 0, NULL, 0, &job) == -ETIMEDOUT);
   assert(!job && !loonggpu_winsys_error(ws));
   admission_error = -EIO;
   assert(loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0,
                                 NULL, 0, NULL, 0, NULL, 0, &job) == -EIO);
   assert(!job && loonggpu_winsys_error(ws) == -EIO);
   loonggpu_winsys_destroy(ws);

   /* VM_BIND admission follows the same rules. */
   ws = make_submit_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t va = loonggpu_winsys_va_alloc(ws, 1);
   struct loonggpu_resource_view key = view(ws, va);
   unsigned binds = native_binds;
   bind_admission_sequence[0] = -EAGAIN;
   bind_admission_sequence[1] = -ESTALE;
   bind_admission_sequence[2] = 0;
   bind_admission_sequence_count = 3;
   assert(!loonggpu_winsys_bind_submit(ws, bo, 0, key, NULL, 0, NULL, 0, &job));
   assert(job && native_binds == binds + 3 && !loonggpu_winsys_error(ws));
   /* No ASYNC_BIND capability: the request stays synchronous. */
   assert(!last_bind_flags);
   signal_job(job->done, 1, 0);
   assert(!wait_retired_result(job, 2000000000));
   loonggpu_job_destroy(job);
   bind_error = -ETIMEDOUT;
   assert(loonggpu_winsys_bind_submit(ws, NULL, 0, key, NULL, 0, NULL, 0,
                                      &job) == -ETIMEDOUT);
   assert(!job && !loonggpu_winsys_error(ws));
   bind_error = 0;
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_winsys_destroy(ws);

   /* Per-request async admission is a capability gate, not a mode: with the
    * feature advertised every attempt of a retried request names it, and the
    * bounded retry still re-issues the same request shape. */
   ws = make_submit_ws();
   ws->info.features |= DRM_LOONGGPU_FEATURE_ASYNC_BIND;
   bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   va = loonggpu_winsys_va_alloc(ws, 1);
   key = view(ws, va);
   unsigned attempts = native_binds;
   bind_admission_sequence[0] = -EAGAIN;
   bind_admission_sequence[1] = 0;
   bind_admission_sequence_count = 2;
   assert(!loonggpu_winsys_bind_submit(ws, bo, 0, key, NULL, 0, NULL, 0, &job));
   /* Every admission attempt names the flag; the injected -EAGAIN never
    * reaches the ioctl stub, so only the accepted attempt lands there. */
   assert(job && native_binds == attempts + 2 && !loonggpu_winsys_error(ws));
   assert(last_bind_flags == DRM_LOONGGPU_VM_BIND_ASYNC);
   signal_job(job->done, 1, 0);
   assert(!wait_retired_result(job, 2000000000));
   loonggpu_job_destroy(job);
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_winsys_destroy(ws);
   puts("PASS: bounded admission retry (3, exponential backoff, VM recheck) keeps EAGAIN/ESTALE off the fence and ETIMEDOUT out of device loss");
}

#if defined(LOONGGPU_TEST_WITH_DMABUF) || defined(LOONGGPU_TEST_WITH_HAZARD)
int submit_fixture_main(void)
#else
int main(void)
#endif
{
   alarm(30); unsetenv("LOONGVK_VA_OFFSET");
   delayed_and_abandoned();
   independent_notification();
   out_of_order_and_inline();
   sticky_error_does_not_taint_retirement();
   retain_errors();
   shared_owners();
   admission_and_close();
   managed_bind_pipeline();
   managed_bind_errors();
   managed_bind_admission();
   batch_counts();
   batch_mixed();
   batch_rejections();
   batch_errors_and_close();
   foreign_fd_close_does_not_drop_pending_job();
   cpu_initial_bind_wait();
   cpu_access_lease_contract();
   managed_hazard_ordering();
   managed_bind_hazard_and_capacity();
   exact_span_exec_path();
   complete_mapping_exec_path();
   published_completion_source();
   admission_retry_and_classification();
   for (uint32_t i = 1001; i <= next_sync; i++) {
      assert(!syncs[i].alive);
   }
   puts("PASS: managed submission, eventfd completion, independent retirement, errors and close");
   return 0;
}
