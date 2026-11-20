/* SPDX-License-Identifier: MIT */
/* Production winsys; deterministic mmap publication and idle wakeup races. */
#include <pthread.h>
#include <semaphore.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <linux/dma-buf.h>
#include <stdarg.h>
static int lease_ioctl(int fd, unsigned long request, ...);
static int observed_unmap(void *addr, size_t size);
static int observed_wait(pthread_cond_t *cond, pthread_mutex_t *mutex);
#define ioctl lease_ioctl
#define munmap observed_unmap
#define pthread_cond_wait observed_wait
int winsys_lifetime_fixture_main(void);
#define main winsys_lifetime_fixture_main
#include "test_loonggpu_winsys_lifetime.c"
#undef main
#undef pthread_cond_wait
#undef munmap
#undef ioctl

static struct loonggpu_winsys *mapping_ws;
static sem_t first_map, second_map, finish_first, finish_second, idle_wait, idle_done;
static unsigned map_calls, cpu_unmaps;
static int map_errors[2];
static bool concurrent_map;
static _Thread_local bool watching_idle;
static unsigned lease_starts, lease_ends;
static int lease_ioctl(int fd, unsigned long request, ...)
{
   assert(fd >= 0 && request == DMA_BUF_IOCTL_SYNC);
   va_list ap;
   va_start(ap, request);
   struct dma_buf_sync *sync = va_arg(ap, struct dma_buf_sync *);
   va_end(ap);
   assert(sync->flags & (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE));
   if (sync->flags & DMA_BUF_SYNC_END) lease_ends++;
   else lease_starts++;
   return 0;
}

static int observed_unmap(void *addr, size_t size)
{
   cpu_unmaps++;
   return munmap(addr, size);
}

static int observed_wait(pthread_cond_t *cond, pthread_mutex_t *mutex)
{
   if (watching_idle && mapping_ws && mutex == &mapping_ws->lock)
      assert(!sem_post(&idle_wait));
   return pthread_cond_wait(cond, mutex);
}

static int map_backend(uint64_t size, int prot, void **out)
{
   /* No metadata lock across mmap. The idle worker may briefly acquire it;
    * a timed lock distinguishes that from the caller holding it here. */
   struct timespec deadline;
   assert(!clock_gettime(CLOCK_REALTIME, &deadline));
   deadline.tv_sec++;
   assert(!pthread_mutex_timedlock(&mapping_ws->lock, &deadline));
   assert(!pthread_mutex_unlock(&mapping_ws->lock));
   assert(!pthread_mutex_lock(&gate));
   unsigned ordinal = map_calls++;
   assert(!pthread_mutex_unlock(&gate));
   if (concurrent_map) {
      assert(ordinal < 2);
      assert(!sem_post(ordinal ? &second_map : &first_map));
      assert(!sem_wait(ordinal ? &finish_second : &finish_first));
   }
   if (ordinal < 2 && map_errors[ordinal])
      return map_errors[ordinal];
   void *addr = mmap(NULL, size, prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
   assert(addr != MAP_FAILED);
   *out = addr;
   return 0;
}

struct map_call {
   struct loonggpu_bo *bo;
   void *addr;
   int result;
};
static void *map_thread(void *arg)
{
   struct map_call *call = arg;
   call->result = loonggpu_winsys_bo_map(mapping_ws, call->bo, &call->addr);
   return NULL;
}

static void map_publication(void)
{
   /* Both succeed, either mmap fails, or both fail; retries remain usable. */
   for (unsigned errors = 0; errors < 4; errors++) {
      mapping_ws = make_ws();
      struct loonggpu_bo *bo = loonggpu_winsys_bo_create(mapping_ws, 16384, 0);
      struct map_call first = {.bo = bo}, second = {.bo = bo};
      pthread_t a, b;
      map_calls = cpu_unmaps = 0;
      map_errors[0] = errors & 1 ? -ENOMEM : 0;
      map_errors[1] = errors & 2 ? -EIO : 0;
      concurrent_map = true;
      gem_mmap_hook = map_backend;
      assert(!pthread_create(&a, NULL, map_thread, &first));
      assert(!sem_wait(&first_map));
      assert(!pthread_create(&b, NULL, map_thread, &second));
      assert(!sem_wait(&second_map));
      assert(!sem_post(&finish_first));
      assert(!pthread_join(a, NULL));
      assert(first.result == map_errors[0]);
      if (!first.result)
         memset(first.addr, 0x6b, 16384);
      assert(!sem_post(&finish_second));
      assert(!pthread_join(b, NULL));
      /* A concurrent success wins even if this caller's private mmap fails. */
      assert(second.result == (first.result ? map_errors[1] : 0));
      assert(map_calls == 2);
      if (!first.result) {
         assert(second.addr == first.addr && bo->map == first.addr);
         for (unsigned i = 0; i < 16384; i++)
            assert(((unsigned char *)second.addr)[i] == 0x6b);
      }
      assert(cpu_unmaps == (!errors ? 1u : 0u));
      concurrent_map = false;
      void *again = NULL;
      assert(!loonggpu_winsys_bo_map(mapping_ws, bo, &again));
      assert(again == bo->map && map_calls == (errors == 3 ? 3u : 2u));
      loonggpu_winsys_bo_destroy(mapping_ws, bo);
      assert(cpu_unmaps == (!errors ? 2u : 1u) && closes == 1);
      loonggpu_winsys_destroy(mapping_ws);
      mapping_ws = NULL;
   }
   puts("PASS: concurrent mmap publishes one canonical address, discards duplicate mappings, preserves errors and supports retry");
}

static void map_owners(void)
{
   for (unsigned owner = 0; owner < 4; owner++) {
      mapping_ws = make_ws();
      struct loonggpu_bo *bo = loonggpu_winsys_bo_create(mapping_ws, 16384, 0);
      map_calls = cpu_unmaps = 0;
      map_errors[0] = map_errors[1] = 0;
      gem_mmap_hook = map_backend;
      void *addr = NULL;
      assert(!loonggpu_winsys_bo_map(mapping_ws, bo, &addr));
      memset(addr, 0x9d, 16384);
      struct loonggpu_bo *alias = NULL;
      struct loonggpu_cpu_lease *lease = NULL;
      struct loonggpu_resources *resources = NULL;
      if (owner == 0) {
         import_id = bo->handle;
         alias = loonggpu_winsys_bo_import(mapping_ws, 7, 16384);
         assert(alias == bo);
      } else if (owner == 1) {
         assert(!loonggpu_winsys_bo_cpu_access_begin(mapping_ws, bo, 0, 16384,
            LOONGGPU_CPU_ACCESS_READ, 0, &lease));
      } else {
         struct loonggpu_resource_view key = view(mapping_ws, bind_bo(mapping_ws, bo, 0));
         assert(!loonggpu_winsys_resources_acquire(mapping_ws, &key, 1, &resources));
      }
      loonggpu_winsys_bo_destroy(mapping_ws, bo);
      assert(!closes && !cpu_unmaps && bo->map == addr);
      for (unsigned i = 0; i < 16384; i++)
         assert(((unsigned char *)addr)[i] == 0x9d);
      if (alias) loonggpu_winsys_bo_destroy(mapping_ws, alias);
      if (lease) assert(!loonggpu_winsys_bo_cpu_access_end(lease));
      if (owner == 3) wait_error = -EIO;
      if (resources) loonggpu_winsys_resources_release(resources);
      if (owner == 3) {
         assert(!closes && !cpu_unmaps && bo->map == addr);
         assert(loonggpu_winsys_error(mapping_ws) == -EIO);
      } else {
         assert(closes == 1 && cpu_unmaps == 1);
      }
      loonggpu_winsys_destroy(mapping_ws);
      assert(closes == 1 && cpu_unmaps == 1);
      mapping_ws = NULL;
   }
   puts("PASS: PRIME alias, CPU lease and managed resource retain mapping; failed retirement preserves it until teardown");
}

struct idle_call { struct loonggpu_bo *bo; int result; bool busy; };
static void *idle_thread(void *arg)
{
   struct idle_call *call = arg;
   watching_idle = true;
   call->result = loonggpu_winsys_bo_wait_idle(mapping_ws, call->bo, UINT64_MAX, &call->busy);
   watching_idle = false;
   assert(!sem_post(&idle_done));
   return NULL;
}
static int export_fd(uint32_t handle, uint32_t flags, int *fd)
{
   assert(handle && flags == (DRM_CLOEXEC | DRM_RDWR));
   *fd = open("/dev/null", O_RDWR | O_CLOEXEC);
   assert(*fd >= 0);
   return 0;
}
static void idle_revalidation(void)
{
   for (unsigned mode = 0; mode < 6; mode++) {
      mapping_ws = make_ws();
      struct loonggpu_bo *bo = loonggpu_winsys_bo_create(mapping_ws, 16384, 0);
      struct loonggpu_resource_view key = view(mapping_ws, bind_bo(mapping_ws, bo, 0));
      struct loonggpu_resources *resources;
      assert(!loonggpu_winsys_resources_acquire(mapping_ws, &key, 1, &resources));
      struct idle_call call = {.bo = bo};
      pthread_t thread;
      assert(!pthread_create(&thread, NULL, idle_thread, &call));
      assert(!sem_wait(&idle_wait));
      struct loonggpu_bo *alias = NULL;
      int fd = -1;
      /* Model a same-wakeup transition to external/error and the final local
       * owner retirement; the waiter cannot use its stale pre-wait checks. */
      if (mode == 0 || mode == 4) {
         prime_export_hook = export_fd;
         assert(!loonggpu_winsys_bo_export(mapping_ws, bo, &fd));
      } else if (mode == 1 || mode == 5) {
         import_id = bo->handle;
         alias = loonggpu_winsys_bo_import(mapping_ws, 7, 16384);
         assert(alias == bo);
      } else if (mode == 2) {
         /* Atomically set error and remove the last owner for this window. */
         assert(!pthread_mutex_lock(&mapping_ws->lock));
         mapping_ws->error = -ENODEV;
         assert(bo->resource_references == 1);
         bo->resource_references = 0;
         assert(!pthread_cond_broadcast(&mapping_ws->changed));
         assert(!pthread_mutex_unlock(&mapping_ws->lock));
      }
      if (mode >= 4) {
         struct timespec deadline;
         assert(!clock_gettime(CLOCK_REALTIME, &deadline));
         deadline.tv_sec += 2;
         /* Becoming external wakes an infinite idle wait even while local
          * jobs remain pending; this is not a foreign idle observation. */
         assert(!sem_timedwait(&idle_done, &deadline));
         assert(bo->resource_references == 1);
      }
      if (mode != 2) {
         loonggpu_winsys_resources_release(resources);
         resources = NULL;
      }
      assert(!pthread_join(thread, NULL));
      if (mode < 4) assert(!sem_wait(&idle_done));
      assert(call.result == (mode < 2 || mode >= 4 ? -EOPNOTSUPP : mode == 2 ? -ENODEV : 0));
      assert(call.busy == (mode != 3));
      if (mode == 2) {
         /* Restore modeled ownership solely for normal fixture cleanup. */
         bo->resource_references = 1;
         mapping_ws->error = 0;
         loonggpu_winsys_resources_release(resources);
      }
      if (fd >= 0) close(fd);
      if (alias) loonggpu_winsys_bo_destroy(mapping_ws, alias);
      loonggpu_winsys_bo_destroy(mapping_ws, bo);
      loonggpu_winsys_destroy(mapping_ws);
      mapping_ws = NULL;
      prime_export_hook = NULL;
   }
   puts("PASS: idle wakeup revalidates export/import and device loss before reporting empty local ownership");
}

struct lease_call {
   struct loonggpu_bo *bo;
   unsigned flags;
   int result;
   struct loonggpu_cpu_lease *lease;
};
static void *lease_thread(void *arg)
{
   struct lease_call *call = arg;
   watching_idle = true;
   call->result = loonggpu_winsys_bo_cpu_access_begin(mapping_ws, call->bo, 0,
                  16384, call->flags, UINT64_MAX, &call->lease);
   watching_idle = false;
   assert(!sem_post(&idle_done));
   return NULL;
}

static void lease_sharing_revalidation(void)
{
   /* Export/import while a conflicting local owner stays pending, both READ
    * and WRITE leases, with and without the caller's external contract. */
   for (unsigned mode = 0; mode < 8; mode++) {
      while (!sem_trywait(&idle_wait)) { }
      assert(errno == EAGAIN);
      mapping_ws = make_ws();
      struct loonggpu_bo *bo = loonggpu_winsys_bo_create(mapping_ws, 16384, 0);
      struct loonggpu_resource_view key = view(mapping_ws, bind_bo(mapping_ws, bo, 0));
      struct loonggpu_resources *resources = NULL;
      assert(!loonggpu_winsys_resources_acquire(mapping_ws, &key, 1, &resources));
      bool authorized = mode & 4;
      struct lease_call call = {.bo = bo, .flags =
         (mode & 2 ? LOONGGPU_CPU_ACCESS_WRITE : LOONGGPU_CPU_ACCESS_READ) |
         (authorized ? LOONGGPU_CPU_ACCESS_EXTERNAL_SYNC : 0)};
      lease_starts = lease_ends = 0;
      pthread_t thread;
      assert(!pthread_create(&thread, NULL, lease_thread, &call));
      assert(!sem_wait(&idle_wait));
      struct loonggpu_bo *alias = NULL;
      int fd = -1;
      prime_export_hook = export_fd;
      if (mode & 1) {
         import_id = bo->handle;
         alias = loonggpu_winsys_bo_import(mapping_ws, 7, 16384);
         assert(alias == bo);
      } else {
         assert(!loonggpu_winsys_bo_export(mapping_ws, bo, &fd));
      }
      struct timespec deadline;
      assert(!clock_gettime(CLOCK_REALTIME, &deadline));
      deadline.tv_sec += 2;
      if (authorized) {
         /* A valid contract does not bypass the still-conflicting owner. */
         assert(!sem_timedwait(&idle_wait, &deadline));
         assert(sem_trywait(&idle_done) == -1 && errno == EAGAIN);
      } else {
         assert(!sem_timedwait(&idle_done, &deadline));
         assert(!pthread_join(thread, NULL));
         assert(call.result == -EOPNOTSUPP && !call.lease);
      }
      assert(!pthread_mutex_lock(&mapping_ws->lock));
      assert(bo->resource_references == 1 && !bo->cpu_read_leases && !bo->cpu_write_lease);
      assert(!lease_starts && !lease_ends);
      assert(!pthread_mutex_unlock(&mapping_ws->lock));
      assert(!loonggpu_winsys_error(mapping_ws));
      assert(!loonggpu_winsys_resources_release(resources));
      if (authorized) {
         assert(!sem_wait(&idle_done));
         assert(!pthread_join(thread, NULL));
         assert(!call.result && call.lease && lease_starts == 1 && !lease_ends);
         assert(!loonggpu_winsys_bo_cpu_access_end(call.lease));
         assert(lease_ends == 1);
      }
      if (fd >= 0) assert(!close(fd));
      if (alias) loonggpu_winsys_bo_destroy(mapping_ws, alias);
      loonggpu_winsys_bo_destroy(mapping_ws, bo);
      loonggpu_winsys_destroy(mapping_ws);
      mapping_ws = NULL;
      prime_export_hook = NULL;
   }
   puts("PASS: 8 CPU lease sharing races; unauthorized export/import cancels pending wait, authorized leases preserve local exclusion and pair START/END");
}

int main(void)
{
   alarm(15);
   assert(!sem_init(&first_map, 0, 0));
   assert(!sem_init(&second_map, 0, 0));
   assert(!sem_init(&finish_first, 0, 0));
   assert(!sem_init(&finish_second, 0, 0));
   assert(!sem_init(&idle_wait, 0, 0));
   assert(!sem_init(&idle_done, 0, 0));
   if (!getenv("LOONGGPU_TEST_IDLE_ONLY")) {
      map_publication();
      map_owners();
   }
   idle_revalidation();
   lease_sharing_revalidation();
   assert(!sem_destroy(&first_map));
   assert(!sem_destroy(&second_map));
   assert(!sem_destroy(&finish_first));
   assert(!sem_destroy(&finish_second));
   assert(!sem_destroy(&idle_wait));
   assert(!sem_destroy(&idle_done));
   return 0;
}
