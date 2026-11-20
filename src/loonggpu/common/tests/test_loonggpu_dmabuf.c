/* SPDX-License-Identifier: MIT */
/* Actual resource capture + submit + bridge + sync wrappers. Only DRM and
 * dma-buf ioctl edges are modeled; descriptors/pthread/eventfd are real. */
#define LOONGGPU_TEST_WITH_DMABUF
#include <stdlib.h>
static void *fixture_calloc(size_t count, size_t size);
#define calloc fixture_calloc
int submit_fixture_main(void);
#include "test_loonggpu_submit.c"
#undef calloc
#include "../loonggpu_sync.c"
#include <stdarg.h>
#include <linux/sync_file.h>
static int fixture_ioctl(int fd, unsigned long request, ...);
#define ioctl fixture_ioctl
#include "../loonggpu_dmabuf.c"
#undef ioctl

enum fault { OK, STORAGE, PRIME, SNAPSHOT, SNAPSHOT_IO, INPUT_CREATE, INPUT_IMPORT,
             REGISTER, ADMISSION, COMPLETION_EXPORT, PUBLICATION, FULL_INPUT,
             HAZARD_FULL, FAILED_FENCE };
static enum fault fault;
static unsigned fail_index, prime_calls, snapshots, merges, publications, completion_exports;
static uint32_t object_handles[32], object_access[32], published_done[32];
static unsigned object_count, input_imports;
static uint64_t imported_dependencies[8192];
static struct { uint32_t object, done; uint64_t dependencies; } fd_record[8192];
static int used_fds[128];
static unsigned fd_count, checks;
static struct loonggpu_winsys *bridge_ws;
static bool retry_interrupt;
static uint64_t failed_dependencies;

static void *fixture_calloc(size_t count, size_t size)
{
   if (fault == STORAGE && count > 1 && size == sizeof(struct loonggpu_external_bo))
      return NULL;
   return calloc(count, size);
}

static int failure(int error) { errno = error; return -1; }
static int new_fd(void)
{
   int fd = open("/dev/null", O_RDWR | O_CLOEXEC);
   assert(fd >= 0 && fd < 8192 && fd_count < 128);
   memset(&fd_record[fd], 0, sizeof(fd_record[fd]));
   used_fds[fd_count++] = fd;
   return fd;
}
static unsigned object_index(uint32_t handle)
{
   for (unsigned i = 0; i < object_count; i++)
      if (object_handles[i] == handle) return i;
   assert(!"uncaptured or local BO exported");
   return 0;
}
int drmPrimeHandleToFD(int fd, uint32_t handle, uint32_t flags, int *out)
{
   assert(fd == loonggpu_winsys_fd(bridge_ws));
   assert(flags == (DRM_CLOEXEC | DRM_RDWR));
   unsigned i = object_index(handle);
   prime_calls++;
   if (fault == PRIME && i == fail_index) return failure(ENOMEM);
   *out = new_fd();
   fd_record[*out].object = handle;
   return 0;
}
static int fixture_ioctl(int fd, unsigned long request, ...)
{
   assert(fd >= 0 && fd < 8192 && fcntl(fd, F_GETFD) >= 0);
   va_list ap;
   va_start(ap, request);
   void *arg = va_arg(ap, void *);
   va_end(ap);
   if (retry_interrupt) {
      retry_interrupt = false;
      return failure(EINTR);
   }
   if (request == SYNC_IOC_MERGE) {
      struct sync_merge_data *m = arg;
      assert(!m->flags && !m->pad && m->fence == -1);
      assert(fcntl(m->fd2, F_GETFD) >= 0);
      merges++;
      m->fence = new_fd();
      fd_record[m->fence].dependencies =
         (fd_record[fd].dependencies | fd_record[m->fd2].dependencies) &
         ~failed_dependencies; /* Linux merge drops already-signaled fences. */
      return 0;
   }
   unsigned i = object_index(fd_record[fd].object);
   if (request == DMA_BUF_IOCTL_EXPORT_SYNC_FILE) {
      struct dma_buf_export_sync_file *e = arg;
      assert(e->flags == object_access[i] && e->fd == -1);
      snapshots++;
      if (fault == SNAPSHOT && i == fail_index) return failure(ENOMEM);
      if (fault == SNAPSHOT_IO && i == fail_index) return failure(EIO);
      e->fd = new_fd();
      /* One writer and one reader per object, independent of the producer's
       * descriptor formation: READ waits only writer, WRITE waits both. */
      fd_record[e->fd].dependencies = UINT64_C(1) << (2 * i);
      if (e->flags & DMA_BUF_SYNC_WRITE)
         fd_record[e->fd].dependencies |= UINT64_C(2) << (2 * i);
      return 0;
   }
   assert(request == DMA_BUF_IOCTL_IMPORT_SYNC_FILE);
   struct dma_buf_import_sync_file *e = arg;
   assert(e->flags == object_access[i] && e->fd >= 0 && e->fd < 8192);
   assert(fcntl(e->fd, F_GETFD) >= 0 && fd_record[e->fd].done);
   publications++;
   if (fault == PUBLICATION && i == fail_index) return failure(ENOMEM);
   published_done[i] = fd_record[e->fd].done;
   return 0;
}
int drmSyncobjImportSyncFile(int fd, uint32_t handle, int fence)
{
   assert(fd == loonggpu_winsys_fd(bridge_ws) && syncs[handle].alive);
   assert(fcntl(fence, F_GETFD) >= 0 && fd_record[fence].dependencies);
   if (fault == INPUT_IMPORT && input_imports++ == fail_index) return failure(EINVAL);
   imported_dependencies[handle] = fd_record[fence].dependencies;
   syncs[handle].payload = (imported_dependencies[handle] & failed_dependencies) ? -EIO : 0;
   syncs[handle].published = true;
   return 0;
}
int drmSyncobjExportSyncFile(int fd, uint32_t handle, int *fence)
{
   assert(fd == loonggpu_winsys_fd(bridge_ws));
   assert(handle == last_exec_done);
   /* The observer must not get this completion until publication finishes. */
   struct loonggpu_submit *submit = loonggpu_winsys_submit_context(bridge_ws);
   pthread_mutex_lock(&submit->lock);
   for (struct loonggpu_job *j = submit->pending; j; j = j->next)
      assert(j->done != handle);
   pthread_mutex_unlock(&submit->lock);
   pthread_mutex_lock(&sync_lock);
   assert(syncs[handle].alive && syncs[handle].event >= 0);
   pthread_mutex_unlock(&sync_lock);
   completion_exports++;
   if (fault == COMPLETION_EXPORT) return failure(EMFILE);
   *fence = new_fd();
   fd_record[*fence].done = handle;
   return 0;
}

static unsigned bridge_frames, bridge_counts[4];
static struct drm_loonggpu_sync bridge_inputs[4][16];
static uint32_t bridge_done[4];
static void bridge_capture(uint32_t queue, uint32_t ibs)
{
   (void)queue; (void)ibs;
   assert(bridge_frames < 4 && exec_input_count <= 16);
   bridge_counts[bridge_frames] = exec_input_count;
   memcpy(bridge_inputs[bridge_frames], captured_exec_inputs, exec_input_count * sizeof(*captured_exec_inputs));
   bridge_done[bridge_frames++] = captured_exec_outputs[exec_output_count - 1].handle;
   /* Internal join frames must never export/publish application completion. */
   assert(!publications && !completion_exports);
}

static void run_case(enum fault f, unsigned failed, unsigned count, bool aliases,
                     bool immediate, unsigned caller_inputs)
{
   bridge_ws = make_submit_ws();
   struct loonggpu_winsys *ws = bridge_ws;
   fault = f; fail_index = failed;
   prime_calls = snapshots = merges = publications = completion_exports = fd_count = 0;
   object_count = count; input_imports = 0;
   failed_dependencies = f == FAILED_FENCE ? UINT64_C(1) << (2 * failed) : 0;
   memset(published_done, 0, sizeof(published_done));
   memset(imported_dependencies, 0, sizeof(imported_dependencies));
   struct loonggpu_bo *bos[32];
   struct loonggpu_resource_view views[34];
   unsigned view_count = 0;
   uint64_t expected_dependencies = 0;
   for (unsigned i = 0; i < count; i++) {
      bos[i] = loonggpu_winsys_bo_create(ws, 32768, 0);
      bos[i]->external_users = true;
      object_handles[i] = bos[i]->handle;
      /* Include read-only, write-only and combined usages. */
      object_access[i] = 1 + i % 3;
      if (aliases && !i) object_access[i] = DMA_BUF_SYNC_RW;
      uint64_t va = bind_bo(ws, bos[i], 0);
      views[view_count] = view(ws, va);
      views[view_count++].access = aliases && !i ? LOONGGPU_RESOURCE_ACCESS_READ : object_access[i];
      expected_dependencies |= UINT64_C(1) << (2 * i);
      if (object_access[i] & DMA_BUF_SYNC_WRITE)
         expected_dependencies |= UINT64_C(2) << (2 * i);
   }
   if (aliases && count) {
      /* Another VA and a duplicate view must strengthen, not duplicate, BO 0. */
      uint64_t alias = bind_bo(ws, bos[0], 16384);
      views[view_count] = view(ws, alias);
      views[view_count++].access = LOONGGPU_RESOURCE_ACCESS_WRITE;
      views[view_count] = views[0];
      view_count++;
   }
   struct loonggpu_bo *local = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t local_va = bind_bo(ws, local, 0);
   views[view_count++] = view(ws, local_va);
   struct drm_loonggpu_exec_ib ib = {.addr = views[0].va, .size_dw = 8};
   struct drm_loonggpu_sync inputs[16];
   for (unsigned i = 0; i < 16; i++) inputs[i] = (struct drm_loonggpu_sync){.handle = 7000 + i};
   struct loonggpu_job *job = (void *)1;
   struct loonggpu_job *prior = NULL;
   if (f == HAZARD_FULL) {
      /* The hazard has to come from a private BO: an imported BO plus a foreign
       * input is the cycle shape MR-042 refuses, not a capacity scenario. */
      prior = submit_bo_access(ws, local_va, LOONGGPU_RESOURCE_ACCESS_WRITE);
   }
   int published = 123;
   unsigned before = exec_calls, before_waits = waits;
   if (f == INPUT_CREATE) sync_create_fail_handle = next_sync + 2 + failed;
   if (f == REGISTER) registration_error = -ENOMEM;
   if (f == ADMISSION) admission_error = -EINVAL;
   inline_complete = immediate;
   retry_interrupt = f == OK && count;
   bridge_frames = 0; exec_capture_hook = bridge_capture;
   int ret = loonggpu_winsys_submit_implicit(ws, 1, &ib, 1,
                    inputs, caller_inputs, NULL, 0, views, view_count, &job, &published);
   exec_capture_hook = NULL; sync_create_fail_handle = 0;
   unsigned total = caller_inputs + count + (prior != NULL);
   unsigned joins = total > 16 ? (total - 16 + 14) / 15 : 0;
   bool folded = joins != 0;
   bool accepted = f == OK || f == COMPLETION_EXPORT || f == PUBLICATION || f == FAILED_FENCE || folded;
   assert((ret == 0) == accepted);
   assert(waits == before_waits); /* no CPU wait for external dependencies */
   assert(exec_calls == before + (accepted || f == ADMISSION) + (accepted ? joins : 0));
   for (unsigned i = 0; i < fd_count; i++)
      assert(fcntl(used_fds[i], F_GETFD) == -1 && errno == EBADF);
   if (accepted) {
      assert(job && published == (f == COMPLETION_EXPORT ? -EMFILE :
                                  f == PUBLICATION ? -ENOMEM : 0));
      assert(prime_calls == count && snapshots == count);
      unsigned seen_inputs[16] = {0}, seen_external = 0, seen_prior = 0, seen_errors = 0;
      uint64_t seen_dependencies = 0;
      for (unsigned frame = 0; frame < bridge_frames; frame++)
         for (unsigned j = 0; j < bridge_counts[frame]; j++) {
            uint32_t h = bridge_inputs[frame][j].handle;
            for (unsigned i = 0; i < caller_inputs; i++)
               if (h == inputs[i].handle) seen_inputs[i]++;
            if (h < sizeof(imported_dependencies) / sizeof(imported_dependencies[0]) && imported_dependencies[h]) {
               assert(!(seen_dependencies & imported_dependencies[h]));
               seen_dependencies |= imported_dependencies[h];
               if (syncs[h].payload < 0) {
                  assert(syncs[h].payload == -EIO);
                  seen_errors++;
               }
               assert(!syncs[h].alive); seen_external++;
            }
            if (prior && h == prior->done) seen_prior++;
         }
      for (unsigned i = 0; i < caller_inputs; i++) assert(seen_inputs[i] == 1);
      assert(seen_external == count && seen_prior == (prior != NULL));
      assert(seen_dependencies == expected_dependencies);
      assert(seen_errors == (f == FAILED_FENCE));
      assert(bridge_frames == 1 + joins && bridge_done[bridge_frames - 1] == job->done);
      if (count) assert(completion_exports == 1);
      assert(publications == (f == COMPLETION_EXPORT ? 0 : count));
      for (unsigned i = 0; i < count; i++)
         assert(published_done[i] == ((f == COMPLETION_EXPORT ||
                 (f == PUBLICATION && i == failed)) ? 0 : job->done));
      if (!immediate) {
         assert(wait_result(job, 0) == -ETIME);
         for (unsigned i = 0; i < count; i++) assert(bos[i]->resource_references);
      }
      assert(!loonggpu_winsys_error(ws));
   } else {
      assert(ret < 0 && job == NULL && published == 0);
      assert(!publications && !completion_exports);
      assert(prior ? ws->resources == prior->resources && !ws->resources->next : !ws->resources);
      assert(!loonggpu_winsys_error(ws));
      for (unsigned i = 0; i < count; i++)
         assert(bos[i]->resource_references == (prior && i == 0));
   }
   for (unsigned i = 0; i < view_count; i++)
      loonggpu_winsys_va_free_token(ws, views[i].va, 1, views[i].token);
   for (unsigned i = 0; i < count; i++) loonggpu_winsys_bo_destroy(ws, bos[i]);
   loonggpu_winsys_bo_destroy(ws, local);
   if (f == FAILED_FENCE) {
      /* The modeled KMD returns the captured input error. Check frontend
       * retention separately from hardware propagation/drain semantics. */
      for (unsigned j = 0; j < joins; j++) signal_job(bridge_done[j], -EIO, 0);
      signal_job(job->done, -EIO, 0);
      assert(wait_retired_result(job, 2000000000) == -EIO);
      assert(loonggpu_winsys_error(ws) == -EIO && ws->resources && !closes);
      loonggpu_job_destroy(job);
      loonggpu_winsys_destroy(ws);
      assert(closes == count + 1);
      bridge_ws = NULL; checks++;
      return;
   }
   if (accepted) {
      if (!immediate) {
         for (unsigned j = 0; j < joins; j++) signal_job(bridge_done[j], 1, 0);
         assert(!closes); /* rejected publication still owns its accepted job */
         signal_job(job->done, 1, 0);
      }
      assert(!wait_retired_result(job, 2000000000));
      loonggpu_job_destroy(job);
   }
   if (prior) {
      signal_job(prior->done, 1, 0);
      assert(!wait_retired_result(prior, 2000000000));
      loonggpu_job_destroy(prior);
   }
   /* The final EXEC's retirement does not join the CPU reaper work for
    * earlier zero-IB fan-in jobs. Their private completion handles disappear
    * only after those independent resource records have been released. */
   if (accepted)
      for (unsigned j = 0; j < joins; ++j) await_destroy(bridge_done[j]);
   drain_idle_retirement(ws);
   assert(closes == count + 1 && !ws->resources && !ws->vas && !ws->bos);
   loonggpu_winsys_destroy(ws);
   bridge_ws = NULL;
   checks++;
}
int main(void)
{
   alarm(30);
   unsetenv("LOONGVK_VA_OFFSET");
   for (unsigned i = 0; i < 3; i++)
      run_case(FAILED_FENCE, i, 3, true, false, 0);
   run_case(FAILED_FENCE, 0, 20, false, false, 15);
   run_case(FAILED_FENCE, 19, 20, false, false, 15);
   run_case(OK, 0, 0, false, false, 16);
   run_case(OK, 0, 3, true, false, 2);
   run_case(OK, 0, 3, true, true, 0);
   run_case(OK, 0, 20, false, false, 15);
   run_case(HAZARD_FULL, 0, 3, true, false, 15);
   for (unsigned i = 0; i < 3; i++) {
      run_case(INPUT_CREATE, i, 3, true, false, 0);
      run_case(INPUT_IMPORT, i, 3, true, false, 0);
      run_case(PRIME, i, 3, true, false, 0);
      run_case(SNAPSHOT, i, 3, true, false, 0);
      run_case(PUBLICATION, i, 3, true, false, 0);
   }
   const enum fault faults[] = {STORAGE, SNAPSHOT_IO, REGISTER,
                               ADMISSION, COMPLETION_EXPORT, FULL_INPUT};
   for (unsigned i = 0; i < sizeof(faults) / sizeof(faults[0]); i++)
      run_case(faults[i], 0, 3, true, false, faults[i] == FULL_INPUT ? 16 : 0);
   struct loonggpu_job *job = (void *)1;
   assert(loonggpu_winsys_submit_implicit(NULL, 1, NULL, 0, NULL, 0, NULL, 0,
                                         NULL, 0, &job, NULL) == -EINVAL && !job);
   for (uint32_t i = 1001; i <= next_sync; i++) assert(!syncs[i].alive);
   printf("PASS: %u implicit handoff scenarios, actual resource/submit/bridge paths and FD cleanup\n", checks);
}
