/* SPDX-License-Identifier: MIT */
/* Actual winsys/job service; a stalled modeled UNMAP must not stall callers. */
#include <pthread.h>
#include <semaphore.h>
#include <dirent.h>
static int retirement_thread_create(pthread_t *, const pthread_attr_t *,
                                    void *(*)(void *), void *);
#define pthread_create retirement_thread_create
#define LOONGGPU_TEST_WITH_HAZARD
int submit_fixture_main(void);
#include "test_loonggpu_submit.c"
#undef pthread_create

static bool fail_thread_create;
static sem_t caller_returned;
static int retirement_thread_create(pthread_t *thread, const pthread_attr_t *attr,
                                    void *(*fn)(void *), void *arg)
{
   if (fail_thread_create) return EAGAIN;
   return pthread_create(thread, attr, fn, arg);
}
static void await_caller(void)
{
   struct timespec deadline;
   assert(!clock_gettime(CLOCK_REALTIME, &deadline));
   deadline.tv_sec += 2;
   assert(!sem_timedwait(&caller_returned, &deadline));
}
static void block_unmap(void)
{
   pthread_mutex_lock(&gate);
   hold_wait = true;
   wait_entered = false;
   pthread_mutex_unlock(&gate);
}
static void await_unmap(void)
{
   pthread_mutex_lock(&gate);
   struct timespec deadline;
   assert(!clock_gettime(CLOCK_REALTIME, &deadline));
   deadline.tv_sec += 2;
   while (!wait_entered)
      assert(!pthread_cond_timedwait(&changed, &gate, &deadline));
   pthread_mutex_unlock(&gate);
}
static void finish_unmap(void)
{
   pthread_mutex_lock(&gate);
   hold_wait = false;
   pthread_cond_broadcast(&changed);
   pthread_mutex_unlock(&gate);
}
/* Observe ownership, not elapsed time. Also works against the old source for
 * the baseline regression; no knowledge of the worker queue is required. */
static void await_empty(struct loonggpu_winsys *ws)
{
   pthread_mutex_lock(&ws->lock);
   int64_t ns = loonggpu_drm_timeout_to_abs(2000000000);
   struct timespec deadline = {.tv_sec = ns / 1000000000, .tv_nsec = ns % 1000000000};
   while (ws->bos) {
      assert(!ws->error);
      assert(!pthread_cond_timedwait(&ws->changed, &ws->lock, &deadline));
   }
   assert(!ws->vas);
   pthread_mutex_unlock(&ws->lock);
}
struct idle_release {
   struct loonggpu_winsys *ws;
   struct loonggpu_bo *bo;
   struct loonggpu_cpu_lease *lease;
   uint64_t va, token;
   unsigned mode;
};
static void *release_idle(void *arg)
{
   struct idle_release *call = arg;
   if (call->mode == 1)
      loonggpu_winsys_va_free_token(call->ws, call->va, 1, call->token);
   else if (call->mode == 2)
      assert(!loonggpu_winsys_bo_cpu_access_end(call->lease));
   else
      loonggpu_winsys_bo_destroy(call->ws, call->bo);
   assert(!sem_post(&caller_returned));
   return NULL;
}
static void releases_return_before_unmap(void)
{
   for (unsigned mode = 0; mode < 3; mode++) {
      struct loonggpu_winsys *ws = make_submit_ws();
      struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
      uint64_t va = bind_bo(ws, bo, 0);
      /* Actual CPU mapping remains readable until the last owner retires. */
      bo->map = mmap(NULL, bo->size, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      assert(bo->map != MAP_FAILED);
      memset(bo->map, 0x7a, bo->size);
      struct idle_release call = {.ws = ws, .bo = bo, .va = va,
         .token = loonggpu_winsys_va_token(ws, va), .mode = mode};
      if (mode == 2) {
         assert(!loonggpu_winsys_bo_cpu_access_begin(ws, bo, 0, 16384,
            LOONGGPU_CPU_ACCESS_READ, 0, &call.lease));
         loonggpu_winsys_bo_destroy(ws, bo);
      }
      block_unmap();
      pthread_t caller;
      assert(!pthread_create(&caller, NULL, release_idle, &call));
      await_unmap();
      await_caller(); /* Old source blocks here until the UNMAP fence. */
      assert(!pthread_join(caller, NULL));
      assert(!closes && unmaps == 1);
      assert(loonggpu_winsys_va_token(ws, va) == call.token);
      assert(loonggpu_winsys_va_alloc_fixed(ws, 1, 16384, va) == UINT64_MAX);
      for (unsigned i = 0; i < 16384; i++)
         assert(((unsigned char *)bo->map)[i] == 0x7a);
      /* A stale/duplicate release while busy must not inject EBUSY loss. */
      loonggpu_winsys_va_free_token(ws, va, 1, call.token);
      assert(!loonggpu_winsys_error(ws));
      if (mode == 1) loonggpu_winsys_bo_destroy(ws, bo);
      /* The independent completion service still handles other work. */
      struct loonggpu_job *job = NULL;
      assert(!loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, NULL, 0, NULL, 0, NULL, 0,
                                    NULL, 0, &job));
      signal_job(job->done, 1, 0);
      int status = 1;
      assert(!loonggpu_job_wait_retired(job, 1000000000, &status) && !status);
      loonggpu_job_destroy(job);
      finish_unmap();
      await_empty(ws);
      assert(closes == 1 && unmaps == 1);
      assert(loonggpu_winsys_va_alloc_fixed(ws, 1, 16384, va) == va);
      loonggpu_winsys_va_free(ws, va, 1);
      loonggpu_winsys_destroy(ws);
   }
   puts("PASS: BO/VA/last CPU-lease puts return during stalled UNMAP; exact ownership and independent job progress survive");
}
static void queued_ownership(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *first = loonggpu_winsys_bo_create(ws, 16384, 0);
   bind_bo(ws, first, 0);
   struct loonggpu_bo *second = loonggpu_winsys_bo_create(ws, 32768, 0);
   uint64_t a = bind_bo(ws, second, 0), b = bind_bo(ws, second, 16384);
   uint64_t token = loonggpu_winsys_va_token(ws, b);
   struct loonggpu_bo *third = loonggpu_winsys_bo_create(ws, 32768, 0);
   uint64_t c = bind_bo(ws, third, 0), d = bind_bo(ws, third, 16384);
   block_unmap();
   loonggpu_winsys_bo_destroy(ws, first);
   await_unmap();
   loonggpu_winsys_bo_destroy(ws, second);
   /* Queued final ownership is immutable even before the worker reaches it. */
   import_id = second->handle;
   assert(!loonggpu_winsys_bo_import(ws, 7, 32768));
   loonggpu_winsys_va_free_token(ws, a, 1, loonggpu_winsys_va_token(ws, a));
   loonggpu_winsys_va_free_token(ws, b, 1, token);
   /* Two separate VA work items protect one BO. Retiring the first must not
    * close the BO or consume the second item's embedded queue storage. */
   loonggpu_winsys_va_free(ws, c, 1);
   loonggpu_winsys_va_free(ws, d, 1);
   loonggpu_winsys_bo_destroy(ws, third);
   assert(!loonggpu_winsys_error(ws) && !closes && unmaps == 1);
   finish_unmap();
   await_empty(ws);
   assert(closes == 3 && unmaps == 5);
   loonggpu_winsys_destroy(ws);
   puts("PASS: queued final BO cannot be revived; multiple VA and duplicate frees have one UNMAP per mapping");
}
static void retirement_failures(void)
{
   for (unsigned failure = 0; failure < 3; failure++) {
      struct loonggpu_winsys *ws = make_submit_ws();
      struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
      uint64_t va = bind_bo(ws, bo, 0);
      uint64_t token = loonggpu_winsys_va_token(ws, va);
      int error = failure == 0 ? -ENOMEM : failure == 1 ? -ETIMEDOUT : -EIO;
      if (!failure) bind_error = error;
      else wait_error = error;
      loonggpu_winsys_bo_destroy(ws, bo);
      drain_idle_retirement(ws);
      assert(loonggpu_winsys_error(ws) == (failure == 2 ? -EIO : 0));
      assert(ws->bos == bo && ws->vas && !closes);
      assert(loonggpu_winsys_va_token(ws, va) == token);
      uint64_t next = loonggpu_winsys_va_alloc(ws, 1);
      assert(failure == 2 ? next == UINT64_MAX : next != va && next != UINT64_MAX);
      assert(unmaps == (failure ? 1u : 0u));
      loonggpu_winsys_destroy(ws);
      assert(closes == 1);
   }
   puts("PASS: failed UNMAP retains BO/VA, with device loss limited to EIO");
}
static void *destroy_idle(void *arg)
{
   loonggpu_winsys_destroy(arg);
   assert(!sem_post(&caller_returned));
   return NULL;
}
static void teardown_queued(void)
{
   struct loonggpu_winsys *ws = make_submit_ws();
   struct loonggpu_bo *first = loonggpu_winsys_bo_create(ws, 16384, 0);
   bind_bo(ws, first, 0);
   struct loonggpu_bo *second = loonggpu_winsys_bo_create(ws, 16384, 0);
   bind_bo(ws, second, 0);
   block_unmap();
   loonggpu_winsys_bo_destroy(ws, first);
   await_unmap();
   loonggpu_winsys_bo_destroy(ws, second);
   pthread_t thread;
   assert(!pthread_create(&thread, NULL, destroy_idle, ws));
   pthread_mutex_lock(&ws->lock);
   while (!ws->retire_stop) pthread_cond_wait(&ws->changed, &ws->lock);
   assert(ws->bos && ws->vas && !closes);
   pthread_mutex_unlock(&ws->lock);
   /* A known active UNMAP still owns the records. Teardown cannot return
    * while its worker is held at this fence; only unstarted work is canceled. */
   struct timespec deadline;
   assert(!clock_gettime(CLOCK_REALTIME, &deadline));
   deadline.tv_nsec += 100000000;
   if (deadline.tv_nsec >= 1000000000) { deadline.tv_sec++; deadline.tv_nsec -= 1000000000; }
   assert(sem_timedwait(&caller_returned, &deadline) == -1 && errno == ETIMEDOUT);
   finish_unmap();
   await_caller();
   assert(!pthread_join(thread, NULL));
   assert(unmaps == 1 && closes == 2);
   puts("PASS: teardown joins active retirement and discards unstarted work into VM/file cleanup");
}
static unsigned fd_count(void)
{
   DIR *dir = opendir("/proc/self/fd");
   assert(dir);
   unsigned count = 0;
   struct dirent *entry;
   while ((entry = readdir(dir))) if (entry->d_name[0] != '.') count++;
   closedir(dir);
   return count;
}
static void constructor_failure(void)
{
   int fd = open("/dev/null", O_RDONLY);
   assert(fd >= 0);
   unsigned before = fd_count(), created = vm_creates, destroyed = vm_destroys;
   fail_thread_create = true;
   assert(!loonggpu_winsys_create(fd));
   fail_thread_create = false;
   assert(fd_count() == before && fcntl(fd, F_GETFD) >= 0);
   assert(vm_creates == created + 1 && vm_destroys == destroyed + 1);
   close(fd);
   puts("PASS: worker creation failure unwinds private FD and leaves caller FD usable");
}
/* Owners disappear while submission still holds its capture. Model the ioctl
 * edge, not resource cancellation, so the real failure path must drop it. */
static struct idle_release rollback_call;
static void drop_rollback_owners(void)
{
   loonggpu_winsys_va_free_token(rollback_call.ws, rollback_call.va, 1,
                                 rollback_call.token);
   loonggpu_winsys_bo_destroy(rollback_call.ws, rollback_call.bo);
   assert(!unmaps && !closes);
}
static int reject_registration(uint32_t handle)
{
   (void)handle;
   drop_rollback_owners();
   return -EMFILE;
}
static void reject_exec(uint32_t queue, uint32_t count)
{
   (void)queue; (void)count;
   drop_rollback_owners();
}
static void *rollback_submit(void *arg)
{
   unsigned mode = *(unsigned *)arg;
   struct loonggpu_winsys *ws = rollback_call.ws;
   struct loonggpu_resource_view key = view(ws, rollback_call.va);
   if (mode < 2) {
      struct loonggpu_job *job = NULL;
      struct drm_loonggpu_exec_ib ib = {.addr = key.va, .size_dw = 16};
      int ret = loonggpu_winsys_submit(ws, 1, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1, NULL, 0, NULL, 0,
                                       &key, 1, &job);
      assert(ret == (mode ? -EINVAL : -EMFILE));
      assert(!job);
   } else {
      struct loonggpu_bind bind = {.view = key,
         .bo = mode >= 4 ? rollback_call.bo : NULL};
      struct drm_loonggpu_vm_bind_op op;
      struct loonggpu_resources *set;
      assert(!loonggpu_winsys_bind_prepare(ws, &bind, 1, &op, &set));
      assert(op.op == (mode >= 4 ? DRM_LOONGGPU_VM_BIND_OP_MAP :
                                  DRM_LOONGGPU_VM_BIND_OP_UNMAP));
      drop_rollback_owners();
      if (!(mode & 1)) loonggpu_winsys_bind_cancel(set);
      else loonggpu_winsys_bind_admitted(set, -ENOMEM);
   }
   assert(!sem_post(&caller_returned));
   return NULL;
}
static void rollback_returns_before_unmap(void)
{
   for (unsigned mode = 0; mode < 6; mode++) {
      struct loonggpu_winsys *ws = make_submit_ws();
      struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
      uint64_t va = bind_bo(ws, bo, 0);
      uint64_t original_va = va;
      if (mode >= 4) va = loonggpu_winsys_va_alloc(ws, 1);
      assert(va != UINT64_MAX);
      rollback_call = (struct idle_release){.ws = ws, .bo = bo, .va = va,
         .token = loonggpu_winsys_va_token(ws, va)};
      unsigned calls_before = exec_calls;
      registration_hook = mode == 0 ? reject_registration : NULL;
      exec_capture_hook = mode == 1 ? reject_exec : NULL;
      admission_error = mode == 1 ? -EINVAL : 0;
      block_unmap();
      pthread_t caller;
      assert(!pthread_create(&caller, NULL, rollback_submit, &mode));
      await_unmap();
      await_caller();
      assert(!pthread_join(caller, NULL));
      registration_hook = NULL;
      exec_capture_hook = NULL;
      admission_error = 0;
      assert(exec_calls == calls_before + (mode == 1));
      assert(!closes && unmaps == 1);
      pthread_mutex_lock(&ws->lock);
      assert(!ws->resources && ws->bos == bo && !bo->resource_references);
      assert(ws->vas && ws->vas->addr == original_va &&
             !ws->vas->unmapped && ws->vas->busy);
      pthread_mutex_unlock(&ws->lock);
      assert(!loonggpu_winsys_error(ws));
      assert(loonggpu_winsys_va_alloc_fixed(ws, 1, 16384, original_va) == UINT64_MAX);
      finish_unmap();
      await_empty(ws);
      assert(closes == 1 && unmaps == 1);
      loonggpu_winsys_destroy(ws);
   }
   puts("PASS: rejected EXEC and canceled/rejected UNMAP return before final withdrawal; no acceptance, false retirement or premature reuse");
}

int main(void)
{
   alarm(20);
   assert(!sem_init(&caller_returned, 0, 0));
   rollback_returns_before_unmap();
   releases_return_before_unmap();
   queued_ownership();
   retirement_failures();
   teardown_queued();
   constructor_failure();
   assert(!sem_destroy(&caller_returned));
   return 0;
}
