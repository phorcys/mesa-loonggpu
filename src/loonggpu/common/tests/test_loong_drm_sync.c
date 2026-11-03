/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Test the actual winsys fence path without opening a DRM device.  The
 * production source is included so its private fence state is exercised.
 */
#define ioctl loong_test_ioctl
#include "../loong_drm_winsys.c"
#undef ioctl

#include <assert.h>
#include <fcntl.h>
#include <stdarg.h>

static uint32_t polled_ip, polled_ring;
static unsigned raw_polls, syncobj_polls;
static int raw_error;
static _Atomic bool raw_complete;
static bool external_complete;
static uint32_t reset_flags;
static int health_error, external_error;
static int state3_error = -ENOTTY;
static unsigned state3_queries;
static uint64_t reset_epoch = 17;
static uint32_t admission_state;
static uint32_t legacy_state;
static int unmap_result;
static unsigned unmap_calls;
static int idle_result;
static _Atomic bool idle_busy;
static _Atomic unsigned positive_idle_waits;
static unsigned freed_bos, freed_vas;
static unsigned destroyed_syncobjs, exported_syncobjs;
static unsigned allocated_bos;
static loonggpu_bo_handle import_handle;
static pthread_mutex_t init_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t init_cond = PTHREAD_COND_INITIALIZER;
static bool init_gate, init_entered, init_proceed;
static int init_failure, map_failure, va_failure, bind_failure;
static unsigned fixed_maps;
static unsigned char fixed_storage[4096];
static int range_free_result, list_result;
static struct loong_drm_bo_list *idle_prepare_list;
static struct loong_cs_submit idle_prepare_submit;
static int raw_submit_result;
static unsigned raw_submits;
static unsigned syncobj_creates, timeline_destroys;
static uint32_t last_export_handle, transfer_src, transfer_dst;
static uint64_t transfer_point, last_wait_point, last_signal_point;
static int transfer_result;
static loonggpu_bo_handle shared_cpu_bo;
static _Atomic int cpu_end_error;
static unsigned cpu_starts, cpu_ends;
static struct loong_drm_bo_list *cpu_race_list;
static struct loong_cs_submit cpu_race_submit;
static int cpu_race_result;

int loong_test_ioctl(int fd, unsigned long request, ...)
{
   assert(fd >= 0 && request == DMA_BUF_IOCTL_SYNC);
   va_list args;
   va_start(args, request);
   struct dma_buf_sync *sync = va_arg(args, struct dma_buf_sync *);
   va_end(args);
   assert(sync->flags & DMA_BUF_SYNC_RW);
   if (sync->flags & DMA_BUF_SYNC_END) {
      __atomic_add_fetch(&cpu_ends, 1, __ATOMIC_RELAXED);
      if (atomic_load(&cpu_end_error)) { errno = EIO; return -1; }
   } else {
      cpu_starts++;
   }
   return 0;
}

int loonggpu_bo_export(loonggpu_bo_handle bo, enum loonggpu_bo_handle_type type,
                        uint32_t *handle)
{
   assert(bo == shared_cpu_bo && type == loonggpu_bo_handle_type_dma_buf_fd);
   int fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   assert(fd >= 0);
   *handle = fd;
   return 0;
}

int loonggpu_cs_create_syncobj(loonggpu_device_handle dev, uint32_t *handle)
{
   (void)dev;
   *handle = 100 + ++syncobj_creates;
   return 0;
}

int loonggpu_cs_syncobj_transfer(loonggpu_device_handle dev, uint32_t dst,
   uint64_t dst_point, uint32_t src, uint64_t point, uint32_t flags)
{
   (void)dev;
   assert(!dst_point && !flags);
   transfer_dst = dst; transfer_src = src; transfer_point = point;
   return transfer_result;
}

int loonggpu_cs_syncobj_export_sync_file2(loonggpu_device_handle dev,
   uint32_t handle, uint64_t point, uint32_t flags, int *fd)
{
   (void)dev;
   assert(!flags);
   transfer_src = handle; transfer_point = point;
   *fd = 42;
   return 0;
}

int loonggpu_cs_submit_raw(loonggpu_device_handle dev, loonggpu_context_handle context,
   loonggpu_bo_list_handle list, int count, struct drm_loonggpu_cs_chunk *chunks,
   uint64_t *sequence)
{
   (void)dev; (void)context;
   assert(list && count && chunks);
   raw_submits++;
   last_wait_point = last_signal_point = 0;
   for (int i = 0; i < count; ++i) {
      if (chunks[i].chunk_id == LOONGGPU_CHUNK_ID_SYNCOBJ_TIMELINE_WAIT)
         last_wait_point = ((struct drm_loonggpu_cs_chunk_syncobj *)(uintptr_t)
                           chunks[i].chunk_data)->point;
      if (chunks[i].chunk_id == LOONGGPU_CHUNK_ID_SYNCOBJ_TIMELINE_SIGNAL)
         last_signal_point = ((struct drm_loonggpu_cs_chunk_syncobj *)(uintptr_t)
                             chunks[i].chunk_data)->point;
   }
   *sequence = raw_submit_result ? 0 : 71;
   return raw_submit_result;
}

/*
 * The retirement query is a libdrm entry point like submit/bo_list/syncobj, so
 * the stub set covers it too.  The default is -ENOTTY, the answer of a kernel
 * that lacks the command: the winsys must leave reclaim_safe false and fall
 * back to waiting.  An arm that exercises the retirement path sets
 * fence_status_flags instead.
 */
int fence_status_result = -ENOTTY;
uint32_t fence_status_flags;
int fence_status_error;
uint64_t fence_status_confirmed;
uint64_t fence_status_epoch;
unsigned fence_status_calls;

int loonggpu_cs_query_fence_result(struct loonggpu_cs_fence *fence,
                                    struct loonggpu_cs_fence_result *result)
{
   (void)fence;
   memset(result, 0, sizeof(*result));
   fence_status_calls++;
   if (fence_status_result)
      return fence_status_result;
   result->flags = fence_status_flags;
   result->error = fence_status_error;
   result->confirmed = fence_status_confirmed;
   result->seq_epoch = fence_status_epoch;
   result->current_epoch = fence_status_epoch;
   return 0;
}

int loonggpu_bo_list_create(loonggpu_device_handle dev, uint32_t count,
   loonggpu_bo_handle *bos, uint8_t *priorities, loonggpu_bo_list_handle *out)
{
   (void)dev; (void)priorities;
   assert(count && bos[0]);
   if (list_result) return list_result;
   *out = (loonggpu_bo_list_handle)(uintptr_t)1;
   return 0;
}

int loonggpu_bo_list_update(loonggpu_bo_list_handle list, uint32_t count,
   loonggpu_bo_handle *bos, uint8_t *priorities)
{
   (void)list; (void)priorities;
   assert(count && bos[0]);
   return list_result;
}

int loonggpu_bo_list_destroy(loonggpu_bo_list_handle list)
{
   assert(list);
   return list_result;
}

int loonggpu_bo_alloc(loonggpu_device_handle dev,
                       struct loonggpu_bo_alloc_request *request,
                       loonggpu_bo_handle *out)
{
   (void)dev;
   assert(request->alloc_size == 4096);
   pthread_mutex_lock(&init_lock);
   if (init_gate) {
      init_entered = true;
      pthread_cond_broadcast(&init_cond);
      while (!init_proceed) pthread_cond_wait(&init_cond, &init_lock);
   }
   int ret = init_failure;
   if (!ret)
      *out = (loonggpu_bo_handle)(uintptr_t)(100 + ++allocated_bos);
   pthread_mutex_unlock(&init_lock);
   return ret;
}

int loonggpu_bo_cpu_map(loonggpu_bo_handle bo, void **map)
{
   (void)bo;
   *map = map_failure ? NULL : fixed_storage;
   return map_failure;
}

int loonggpu_bo_cpu_unmap(loonggpu_bo_handle bo)
{
   (void)bo;
   return 0;
}

int loonggpu_va_range_alloc(loonggpu_device_handle dev,
   enum loonggpu_gpu_va_range type, uint64_t size, uint64_t alignment,
   uint64_t required, uint64_t *allocated, loonggpu_va_handle *va,
   uint64_t flags)
{
   (void)dev; (void)type; (void)size; (void)alignment; (void)flags;
   if (va_failure) return va_failure;
   *allocated = required;
   *va = (loonggpu_va_handle)(uintptr_t)1;
   return 0;
}

int loonggpu_device_deinitialize(loonggpu_device_handle dev)
{
   (void)dev;
   return 0;
}

uint32_t loonggpu_bo_gem_handle(loonggpu_bo_handle bo)
{
   return (uint32_t)(uintptr_t)bo;
}

int loonggpu_bo_import(loonggpu_device_handle dev,
   enum loonggpu_bo_handle_type type, uint32_t handle,
   struct loonggpu_bo_import_result *result)
{
   (void)dev; (void)type; (void)handle;
   assert(import_handle);
   result->buf_handle = import_handle;
   result->alloc_size = 4096;
   return 0;
}

bool loonggpu_bo_is_shared(loonggpu_bo_handle bo)
{
   return bo == shared_cpu_bo;
}

int loonggpu_cs_export_syncobj(loonggpu_device_handle dev, uint32_t handle,
                               int *fd)
{
   (void)dev;
   assert(handle == 23 || handle > 100);
   last_export_handle = handle;
   exported_syncobjs++;
   *fd = 42;
   return 0;
}

int loonggpu_cs_destroy_syncobj(loonggpu_device_handle dev, uint32_t handle)
{
   (void)dev;
   if (handle == 23) destroyed_syncobjs++;
   else { assert(handle > 100); timeline_destroys++; }
   return 0;
}

int loonggpu_bo_free(loonggpu_bo_handle bo)
{
   (void)bo;
   __atomic_add_fetch(&freed_bos, 1, __ATOMIC_RELAXED);
   return 0;
}

int loonggpu_va_range_free(loonggpu_va_handle va)
{
   (void)va;
   if (range_free_result) return range_free_result;
   __atomic_add_fetch(&freed_vas, 1, __ATOMIC_RELAXED);
   return 0;
}

int loonggpu_bo_wait_for_idle(loonggpu_bo_handle bo, uint64_t timeout_ns,
                              bool *busy)
{
   (void)bo;
   if (timeout_ns) atomic_fetch_add(&positive_idle_waits, 1);
   *busy = idle_busy;
   if (cpu_race_list) {
      struct loong_drm_bo_list *list = cpu_race_list;
      cpu_race_list = NULL;
      cpu_race_result = loong_drm_submit_prepare(list, &cpu_race_submit);
      if (!cpu_race_result) loong_drm_submit_publish_end(list);
   }
   if (idle_prepare_list) {
      struct loong_drm_bo_list *list = idle_prepare_list;
      idle_prepare_list = NULL;
      /* An entire acceptance window fits after the old idle observation
       * and before UNMAP reacquires the graph lock. No timing sleeps. */
      simple_mtx_lock(&list->lock);
      assert(!loong_drm_submit_prepare(list, &idle_prepare_submit));
      loong_drm_submit_publish_end(list);
      simple_mtx_unlock(&list->lock);
   }
   return __atomic_load_n(&idle_result, __ATOMIC_RELAXED);
}

int loonggpu_bo_va_op(loonggpu_bo_handle bo, uint64_t offset, uint64_t size,
                      uint64_t addr, uint64_t flags, uint32_t ops)
{
   (void)bo;
   (void)offset;
   (void)size;
   (void)addr;
   (void)flags;
   if (ops == LOONGGPU_VA_OP_MAP) {
      __atomic_add_fetch(&fixed_maps, 1, __ATOMIC_RELAXED);
      return bind_failure;
   }
   assert(ops == LOONGGPU_VA_OP_UNMAP);
   __atomic_add_fetch(&unmap_calls, 1, __ATOMIC_RELAXED);
   return __atomic_load_n(&unmap_result, __ATOMIC_RELAXED);
}

int loonggpu_cs_query_reset_state2(loonggpu_context_handle context,
                                    uint32_t *flags, uint32_t *hangs)
{
   (void)context;
   if (flags)
      *flags = reset_flags;
   if (hangs)
      *hangs = 0;
   return health_error;
}

int loonggpu_cs_query_state3(loonggpu_context_handle context,
                             struct drm_loonggpu_ctx_state3 *state)
{
   (void)context;
   state3_queries++;
   *state = (struct drm_loonggpu_ctx_state3){
      .reset_epoch = reset_epoch, .admission_epoch = 31,
      .admission_state = admission_state, .flags = reset_flags,
   };
   return state3_error;
}

int loonggpu_cs_query_reset_state(loonggpu_context_handle context,
                                  uint32_t *state, uint32_t *hangs)
{
   (void)context;
   if (state) *state = legacy_state;
   if (hangs) *hangs = 0;
   return 0;
}

int loonggpu_cs_query_fence_status(struct loonggpu_cs_fence *fence,
                                   uint64_t timeout_ns, uint64_t flags,
                                   uint32_t *expired)
{
   (void)timeout_ns;
   (void)flags;
   raw_polls++;
   polled_ip = fence->ip_type;
   polled_ring = fence->ring;
   *expired = raw_complete;
   return raw_error;
}

int loonggpu_cs_syncobj_wait(loonggpu_device_handle dev, uint32_t *handles,
                              unsigned num_handles, int64_t timeout_nsec,
                              unsigned flags, uint32_t *first_signaled)
{
   (void)dev;
   (void)handles;
   (void)num_handles;
   (void)timeout_nsec;
   (void)flags;
   (void)first_signaled;
   syncobj_polls++;
   if (external_error) return external_error;
   return external_complete ? 0 : -ETIME;
}

static void init_fence(struct loong_drm_fence *fence)
{
   memset(fence, 0, sizeof(*fence));
   simple_mtx_init(&fence->lock, mtx_plain);
}

struct fixed_call {
   struct loong_drm_winsys *ws;
   struct loong_bo *bo;
   struct loong_va *va;
   simple_mtx_t *lock;
   bool created;
   int ret;
};

static void *fixed_get_worker(void *data)
{
   struct fixed_call *call = data;
   call->ret = loong_drm_fixed_bo_get(&call->ws->base, 0x90000000,
      4096, 4096, &call->bo, &call->va, &call->lock, &call->created);
   return NULL;
}

static struct loong_drm_winsys *fixed_test_ws(void)
{
   struct loong_drm_winsys *ws = CALLOC_STRUCT(loong_drm_winsys);
   assert(ws);
   ws->fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   assert(ws->fd >= 0);
   ws->device = (loonggpu_device_handle)(uintptr_t)1;
   atomic_init(&ws->refs, 1);
   atomic_init(&ws->clients, 1);
   /* These tests count GEM closes; the reuse cache is exercised by its own
    * case below, so keep handle identity visible here. */
   ws->no_bo_cache = true;
   simple_mtx_init(&ws->bo_cache_lock, mtx_plain);
   simple_mtx_init(&ws->binding_lock, mtx_plain);
   pthread_mutex_init(&ws->cleanup_lock, NULL);
   pthread_cond_init(&ws->cleanup_cond, NULL);
   return ws;
}

static void drain_results(struct loong_drm_winsys *ws)
{
   for (unsigned i = 0; i < 1000; ++i) {
      pthread_mutex_lock(&ws->cleanup_lock);
      bool done = !ws->cleanup_worker_active;
      pthread_cond_signal(&ws->cleanup_cond);
      pthread_mutex_unlock(&ws->cleanup_lock);
      if (done) return;
      struct timespec delay = {.tv_nsec = 1000000};
      nanosleep(&delay, NULL);
   }
   assert(!"result worker failed to drain");
}

static pthread_mutex_t cleanup_tail_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cleanup_tail_cond = PTHREAD_COND_INITIALIZER;
static bool cleanup_tail_entered, cleanup_tail_release, cleanup_tail_returned;

static void *cleanup_delayed_tail(void *opaque)
{
   loong_drm_cleanup_worker(opaque);
   pthread_mutex_lock(&cleanup_tail_lock);
   cleanup_tail_entered = true;
   pthread_cond_broadcast(&cleanup_tail_cond);
   while (!cleanup_tail_release)
      pthread_cond_wait(&cleanup_tail_cond, &cleanup_tail_lock);
   cleanup_tail_returned = true;
   pthread_mutex_unlock(&cleanup_tail_lock);
   return NULL;
}

static void test_cleanup_thread_lifetime(void)
{
   loong_drm_cleanup_reap();
   struct loong_drm_winsys *ws = loong_drm_session_intern(fixed_test_ws());
   struct loong_drm_cleanup_thread *worker = CALLOC_STRUCT(loong_drm_cleanup_thread);
   assert(worker);
   worker->ws = ws;
   loong_drm_ws_ref(ws);
   pthread_mutex_lock(&ws->cleanup_lock);
   pthread_mutex_lock(&cleanup_threads_lock);
   assert(!pthread_create(&worker->thread, NULL, cleanup_delayed_tail, worker));
   worker->next = cleanup_threads;
   cleanup_threads = worker;
   ws->cleanup_worker_active = true;
   pthread_mutex_unlock(&cleanup_threads_lock);
   pthread_mutex_unlock(&ws->cleanup_lock);
   loong_drm_destroy(&ws->base);

   pthread_mutex_lock(&cleanup_tail_lock);
   while (!cleanup_tail_entered)
      pthread_cond_wait(&cleanup_tail_cond, &cleanup_tail_lock);
   /* The session is already gone, but the thread still executes driver code.
    * Its independent join handle must survive that final session unref.
    */
   assert(!loong_drm_sessions);
   pthread_mutex_lock(&cleanup_threads_lock);
   assert(cleanup_threads == worker && worker->ws == NULL);
   pthread_mutex_unlock(&cleanup_threads_lock);
   cleanup_tail_release = true;
   pthread_cond_broadcast(&cleanup_tail_cond);
   pthread_mutex_unlock(&cleanup_tail_lock);
   loong_drm_winsys_shutdown();
   assert(cleanup_tail_returned && !cleanup_threads);

   /* Unload also joins a worker still polling unresolved results. It must not
    * turn an unknown outcome into permission to free the deferred objects.
    */
   ws = fixed_test_ws();
   ws->pending_result_count = 1;
   pthread_mutex_lock(&ws->cleanup_lock);
   assert(!loong_drm_cleanup_start_locked(ws));
   pthread_mutex_unlock(&ws->cleanup_lock);
   loong_drm_winsys_shutdown();
   assert(!ws->cleanup_worker_active && !cleanup_threads);
   assert(ws->pending_result_count == 1 && atomic_load(&ws->refs) == 1);
   pthread_mutex_lock(&ws->cleanup_lock);
   assert(loong_drm_cleanup_start_locked(ws) == -ECANCELED);
   pthread_mutex_unlock(&ws->cleanup_lock);
   ws->pending_result_count = 0;
   loong_drm_destroy(&ws->base);
}

static void test_fixed_registry(void)
{
   for (unsigned fail = 0; fail < 2; ++fail) {
      struct loong_drm_winsys *a = fixed_test_ws(), *b = fixed_test_ws();
      struct fixed_call calls[2] = {{.ws = a}, {.ws = b}};
      pthread_t threads[2];
      unsigned allocated_before = allocated_bos, maps_before = fixed_maps;
      init_failure = fail ? -ENOMEM : 0;
      init_gate = true;
      init_entered = init_proceed = false;
      memset(fixed_storage, 0xa5, sizeof(fixed_storage));
      assert(!pthread_create(&threads[0], NULL, fixed_get_worker, &calls[0]));
      pthread_mutex_lock(&init_lock);
      while (!init_entered) pthread_cond_wait(&init_cond, &init_lock);
      pthread_mutex_unlock(&init_lock);
      assert(!pthread_create(&threads[1], NULL, fixed_get_worker, &calls[1]));
      /* Wait for the real second caller to join the published placeholder.
       * The bound is a test deadline, not evidence of GPU completion. */
      bool joined = false;
      for (unsigned n = 0; n < 2000 && !joined; ++n) {
         simple_mtx_lock(&loong_drm_fixed_lock);
         joined = loong_drm_fixed_list && loong_drm_fixed_list->waiters == 1;
         simple_mtx_unlock(&loong_drm_fixed_lock);
         if (!joined) {
            struct timespec delay = {.tv_nsec = 1000000};
            nanosleep(&delay, NULL);
         }
      }
      assert(joined);
      pthread_mutex_lock(&init_lock);
      init_proceed = true;
      pthread_cond_broadcast(&init_cond);
      pthread_mutex_unlock(&init_lock);
      assert(!pthread_join(threads[0], NULL));
      assert(!pthread_join(threads[1], NULL));
      init_gate = false;
      if (!fail) {
         assert(!calls[0].ret && !calls[1].ret);
         assert(calls[0].bo == calls[1].bo && calls[0].va == calls[1].va);
         assert(calls[0].lock == calls[1].lock);
         assert(calls[0].created && !calls[1].created);
         assert(allocated_bos == allocated_before + 1 && fixed_maps == maps_before + 1);
         for (unsigned n = 0; n < sizeof(fixed_storage); ++n) assert(!fixed_storage[n]);
         loong_drm_fixed_bo_put(&a->base, 0x90000000);
         loong_drm_ws_unref(a); /* Creator dies first; BO/VA still hold it. */
         assert(loong_drm_bo_get_size(calls[1].bo) == 4096);
         loong_drm_fixed_bo_put(&b->base, 0x90000000);
      } else {
         assert(calls[0].ret == -ENOMEM && calls[1].ret == -ENOMEM);
         assert(!calls[0].bo && !calls[1].bo && !loong_drm_fixed_list);
         init_failure = 0;
         fixed_get_worker(&calls[1]);
         assert(!calls[1].ret && calls[1].created);
         loong_drm_fixed_bo_put(&b->base, 0x90000000);
         loong_drm_ws_unref(a);
      }
      loong_drm_ws_unref(b);
      assert(!loong_drm_fixed_list);
   }
   /* Partial CPU-map, VA-allocation and binding failures unwind completely. */
   struct loong_drm_winsys *ws = fixed_test_ws();
   for (unsigned stage = 0; stage < 3; ++stage) {
      struct fixed_call call = {.ws = ws};
      map_failure = stage == 0 ? -EIO : 0;
      va_failure = stage == 1 ? -ENOMEM : 0;
      bind_failure = stage == 2 ? -EINVAL : 0;
      fixed_get_worker(&call);
      assert(call.ret < 0 && !call.bo && !call.va && !loong_drm_fixed_list);
   }
   map_failure = va_failure = bind_failure = 0;
   loong_drm_ws_unref(ws);
}

static void test_session_and_canonical_bo(void)
{
   struct loong_drm_winsys *a = loong_drm_session_intern(fixed_test_ws());
   struct loong_drm_winsys *b = loong_drm_session_intern(fixed_test_ws());
   assert(a == b && atomic_load(&a->clients) == 2 && a->session_id);
   struct loong_bo *first = NULL, *alias = NULL;
   assert(!loong_drm_bo_create(&a->base, 4096, 4096, LOONG_BO_DOMAIN_GTT,
                              LOONG_BO_CPU_ACCESS, &first));
   import_handle = ((struct loong_drm_bo *)first)->handle;
   uint64_t size = 0;
   assert(!loong_drm_bo_import(&b->base, LOONG_BO_HANDLE_KMS, 1, &alias, &size));
   assert(alias == first && size == 4096);
   assert(((struct loong_drm_bo *)alias)->flags == LOONG_BO_CPU_ACCESS);
   unsigned before = freed_bos;
   loong_drm_bo_destroy(first);
   assert(freed_bos == before && loong_drm_bo_get_size(alias) == 4096);
   loong_drm_destroy(&a->base); /* One screen cannot destroy the shared session. */
   assert(atomic_load(&b->clients) == 1);
   loong_drm_destroy(&b->base); /* Only the BO keeps it alive now. */
   struct loong_drm_winsys *again = loong_drm_session_intern(fixed_test_ws());
   assert(again == b && atomic_load(&again->clients) == 1);
   loong_drm_bo_destroy(alias);
   assert(!again->canonical_bos);

   assert(!loong_drm_bo_create(&again->base, 4096, 4096,
                              LOONG_BO_DOMAIN_GTT, 0, &first));
   import_handle = ((struct loong_drm_bo *)first)->handle;
   __atomic_store_n(&idle_result, -EINTR, __ATOMIC_RELAXED);
   loong_drm_bo_destroy(first);
   assert(loong_drm_bo_import(&again->base, LOONG_BO_HANDLE_KMS, 1,
                              &alias, &size) == -EAGAIN);
   assert(!alias && again->canonical_bos && again->canonical_bos->retiring);
   __atomic_store_n(&idle_result, 0, __ATOMIC_RELAXED);
   bool drained = false;
   for (unsigned n = 0; n < 3000 && !drained; ++n) {
      simple_mtx_lock(&again->bo_cache_lock);
      drained = !again->canonical_bos;
      simple_mtx_unlock(&again->bo_cache_lock);
      if (!drained) {
         struct timespec delay = {.tv_nsec = 1000000};
         nanosleep(&delay, NULL);
      }
   }
   assert(drained);
   struct loong_drm_winsys *different = fixed_test_ws();
   different->device = (loonggpu_device_handle)(uintptr_t)2;
   different = loong_drm_session_intern(different);
   assert(different != again && different->session_id != again->session_id);
   loong_drm_destroy(&different->base);
   loong_drm_destroy(&again->base);
}

struct map_call {
   struct loong_bo *bo;
   struct loong_drm_va va;
   pthread_barrier_t *barrier;
   int ret;
};

static void *map_worker(void *data)
{
   struct map_call *call = data;
   pthread_barrier_wait(call->barrier);
   call->ret = loong_drm_bo_va_map(call->bo, 0, 4096,
                                  (struct loong_va *)&call->va, LOONG_VA_READ);
   return NULL;
}

static void test_binding_and_list_ownership(void)
{
   struct loong_drm_winsys *ws = fixed_test_ws();
   struct loong_bo *bo = NULL, *other = NULL;
   assert(!loong_drm_bo_create(&ws->base, 4096, 4096,
                              LOONG_BO_DOMAIN_GTT, 0, &bo));
   struct loong_drm_bo *drm_bo = (struct loong_drm_bo *)bo;
   /* Canonical aliases race at the four-edge capacity boundary. Only the
    * four recordable MAPs may reach the kernel. */
   struct map_call calls[5];
   pthread_t threads[5];
   pthread_barrier_t barrier;
   assert(!pthread_barrier_init(&barrier, NULL, 5));
   unsigned before_maps = fixed_maps;
   for (unsigned i = 0; i < 5; ++i) {
      calls[i] = (struct map_call){.bo = bo, .barrier = &barrier,
         .va = {.ws = ws, .size = 4096, .address = 0xa0000000 + i * 4096}};
      assert(!pthread_create(&threads[i], NULL, map_worker, &calls[i]));
   }
   unsigned accepted = 0;
   for (unsigned i = 0; i < 5; ++i) {
      assert(!pthread_join(threads[i], NULL));
      assert(!calls[i].ret || calls[i].ret == -ENOSPC);
      accepted += !calls[i].ret;
   }
   pthread_barrier_destroy(&barrier);
   assert(accepted == 4 && fixed_maps == before_maps + 4);
   assert(drm_bo->mapping_count == 4);
   assert(loong_drm_bo_unmap_remaining(drm_bo));
   for (unsigned i = 0; i < 5; ++i)
      assert(!calls[i].va.mapped_bo && !calls[i].va.owner_bo);

   /* A successful UNMAP followed by failed allocator release still has an
    * owner. Releasing the VA a second time cannot free the worker's edge. */
   struct loong_va *va = NULL;
   assert(!loong_drm_va_alloc_fixed(&ws->base, 4096, 4096, 0x90002000, &va));
   assert(!loong_drm_bo_va_map(bo, 0, 4096, va, LOONG_VA_READ));
   assert(!loong_drm_va_free(va));
   range_free_result = -EIO;
   assert(loong_drm_bo_va_unmap(bo, 0, 4096, va) == -EIO);
   assert(!((struct loong_drm_va *)va)->mapped_bo);
   assert(((struct loong_drm_va *)va)->owner_bo == drm_bo);
   assert(drm_bo->mapping_count == 1 && !loong_drm_va_free(va));
   range_free_result = 0;
   assert(loong_drm_bo_unmap_remaining(drm_bo));

   /* Every IB must name a live executable binding owned by this exact list.
    * Provisional lease and generation close both sides of UNMAP's idle poll. */
   assert(!loong_drm_va_alloc_fixed(&ws->base, 4096, 4096, 0x90003000, &va));
   assert(!loong_drm_bo_va_map(bo, 0, 4096, va, LOONG_VA_READ | LOONG_VA_EXECUTE));
   struct loong_bo_list *sealed_list = NULL;
   assert(!loong_drm_bo_list_create(&ws->base, 1, &bo, NULL, &sealed_list));
   struct loong_drm_bo_list *drm_list = (struct loong_drm_bo_list *)sealed_list;
   struct loong_cs_submit submit = {.ib_address = 0x90003004, .ib_size = 64};
   assert(!loong_drm_submit_prepare(drm_list, &submit));
   assert(drm_bo->submit_leases == 1);
   unsigned before_unmaps = unmap_calls;
   assert(loong_drm_bo_va_unmap(bo, 0, 4096, va) == -EBUSY);
   assert(unmap_calls == before_unmaps);
   loong_drm_submit_publish_end(drm_list);
   assert(!drm_bo->submit_leases);
   submit.ib_address = 0x90003ffc;
   assert(loong_drm_submit_prepare(drm_list, &submit) == -EFAULT);
   submit.ib_address = UINT64_MAX - 3;
   assert(loong_drm_submit_prepare(drm_list, &submit) == -EINVAL);
   submit.ib_address = 0x90003004;
   struct loong_cs_ib ibs[] = {{.address = 0x90003004, .size = 64},
                               {.address = 0x90004000, .size = 4}};
   submit.ibs = ibs; submit.ib_count = 2;
   assert(loong_drm_submit_prepare(drm_list, &submit) == -EFAULT);
   assert(!drm_bo->submit_leases);
   submit.ib_count = 0;
   uint64_t generation = drm_bo->access_generation;
   drm_bo->access_generation = UINT64_MAX;
   assert(loong_drm_submit_prepare(drm_list, &submit) == -EOVERFLOW);
   assert(!drm_bo->submit_leases);
   drm_bo->access_generation = generation;
   idle_prepare_submit = submit;
   idle_prepare_list = drm_list;
   assert(loong_drm_bo_va_unmap(bo, 0, 4096, va) == -EAGAIN);
   assert(unmap_calls == before_unmaps && !drm_bo->submit_leases);
   assert(!loong_drm_bo_va_unmap(bo, 0, 4096, va));
   assert(!loong_drm_va_free(va));
   assert(!loong_drm_bo_list_destroy(sealed_list));

   /* Lists own wrappers, not just libdrm handles. Failed create/update/close
    * must preserve the old graph and release only provisional references. */
   struct loong_bo_list *list = NULL;
   list_result = -ENOMEM;
   assert(loong_drm_bo_list_create(&ws->base, 1, &bo, NULL, &list) == -ENOMEM);
   assert(!list && drm_bo->refs == 1);
   list_result = 0;
   assert(!loong_drm_bo_list_create(&ws->base, 1, &bo, NULL, &list));
   assert(drm_bo->refs == 2);
   assert(!loong_drm_bo_create(&ws->base, 4096, 4096,
                              LOONG_BO_DOMAIN_GTT, 0, &other));
   list_result = -EIO;
   assert(loong_drm_bo_list_update(list, 1, &other, NULL) == -EIO);
   assert(drm_bo->refs == 2 && ((struct loong_drm_bo *)other)->refs == 1);
   assert(loong_drm_bo_list_destroy(list) == -EIO);
   assert(drm_bo->refs == 2);
   list_result = 0;
   unsigned before_freed = freed_bos;
   loong_drm_bo_destroy(bo);
   assert(freed_bos == before_freed && drm_bo->refs == 1);
   assert(!loong_drm_bo_list_update(list, 1, &other, NULL));
   assert(freed_bos == before_freed + 1);
   loong_drm_bo_destroy(other);
   assert(freed_bos == before_freed + 1);
   assert(!loong_drm_bo_list_destroy(list));
   assert(freed_bos == before_freed + 2);
   loong_drm_destroy(&ws->base);
}

static void test_health_compatibility(void)
{
   struct loong_drm_cs_context ctx = {0};
   simple_mtx_init(&ctx.lock, mtx_plain);
   reset_flags = 0;
   health_error = 0;
   state3_error = -EINTR;
   assert(loong_drm_context_check_health(&ctx) == -EINTR);
   assert(!ctx.health_version && !ctx.lost && !ctx.epoch_initialized);
   state3_error = 0;
   assert(!loong_drm_context_check_health(&ctx));
   assert(ctx.health_version == 3 && ctx.reset_epoch == 17);
   admission_state = LOONGGPU_CTX_STATE3_ADMISSION_RESTORING;
   assert(loong_drm_context_check_health(&ctx) == -EAGAIN && !ctx.lost);
   admission_state = LOONGGPU_CTX_STATE3_ADMISSION_OPEN;
   assert(!loong_drm_context_check_health(&ctx));
   reset_epoch++;
   assert(loong_drm_context_check_health(&ctx) == -ECANCELED && ctx.lost);
   simple_mtx_destroy(&ctx.lock);
   memset(&ctx, 0, sizeof(ctx));
   simple_mtx_init(&ctx.lock, mtx_plain);
   state3_error = -ENOTTY;
   unsigned before = state3_queries;
   assert(!loong_drm_context_check_health(&ctx) && ctx.health_version == 2);
   assert(!loong_drm_context_check_health(&ctx) && state3_queries == before + 1);
   health_error = -EOPNOTSUPP;
   legacy_state = LOONGGPU_CTX_UNKNOWN_RESET;
   assert(loong_drm_context_check_health(&ctx) == -ECANCELED);
   assert(ctx.health_version == 1 && ctx.lost);
   legacy_state = LOONGGPU_CTX_NO_RESET; /* Consuming legacy query is latched. */
   assert(loong_drm_context_check_health(&ctx) == -ECANCELED);
   health_error = 0;
   simple_mtx_destroy(&ctx.lock);
}

static void test_queue_tokens(void)
{
   struct loong_drm_winsys *ws = loong_drm_session_intern(fixed_test_ws());
   struct loong_drm_cs_context context = {.ws = ws, .epoch_initialized = true,
                                         .reset_epoch = 19};
   struct loong_drm_cs_context other = {.ws = ws};
   simple_mtx_init(&context.lock, mtx_plain);
   simple_mtx_init(&other.lock, mtx_plain);
   struct loong_cs_submit submit = {.ip_type = LOONGGPU_HW_IP_GFX};
   struct loong_drm_queue *gfx, *same, *xdma, *other_context;
   assert(!loong_drm_queue_get(&context, &submit, &gfx));
   assert(!loong_drm_queue_get(&context, &submit, &same) && same == gfx);
   submit.ip_type = LOONGGPU_HW_IP_DMA;
   assert(!loong_drm_queue_get(&context, &submit, &xdma) && xdma != gfx);
   submit.ip_type = LOONGGPU_HW_IP_GFX;
   assert(!loong_drm_queue_get(&other, &submit, &other_context));
   assert(other_context->id != gfx->id && xdma->id != gfx->id);
   struct loong_submit_token a, b, next;
   simple_mtx_lock(&gfx->submit_lock);
   assert(!loong_drm_queue_reserve(&context, gfx, &a));
   simple_mtx_unlock(&gfx->submit_lock);
   simple_mtx_lock(&xdma->submit_lock);
   assert(!loong_drm_queue_reserve(&context, xdma, &b));
   simple_mtx_unlock(&xdma->submit_lock);
   simple_mtx_lock(&gfx->submit_lock);
   assert(!loong_drm_queue_reserve(&context, gfx, &next));
   assert(a.session_id == ws->session_id && a.epoch == 19 && a.epoch_known);
   assert(a.point == 1 && b.point == 1 && next.point == 2);
   assert(a.queue_id != b.queue_id && a.queue_id == next.queue_id);
   assert(a.submit_id < b.submit_id && b.submit_id < next.submit_id);
   uint64_t old_point = gfx->point;
   context.lost = true;
   assert(loong_drm_queue_reserve(&context, gfx, &next) == -ECANCELED);
   assert(gfx->point == old_point);
   context.lost = false;
   gfx->point = UINT64_MAX;
   assert(loong_drm_queue_reserve(&context, gfx, &next) == -EOVERFLOW);
   simple_mtx_unlock(&gfx->submit_lock);
   struct loong_drm_fence fence = {.token_valid = true, .token = a};
   assert(!loong_drm_fence_get_token((struct loong_fence *)&fence, &next));
   assert(next.point == a.point && next.submit_id == a.submit_id);
   fence.token_valid = false; /* External completion has no local queue token. */
   assert(loong_drm_fence_get_token((struct loong_fence *)&fence, &next) == -ENODATA);
   assert(!next.queue_id && !next.point);
   atomic_store(&ws->next_submit_id, UINT64_MAX);
   uint64_t id = 0;
   assert(loong_drm_next_id(&ws->next_submit_id, &id) == -EOVERFLOW);
   assert(atomic_load(&ws->next_submit_id) == UINT64_MAX && !id);
   loong_drm_queues_destroy(&context);
   loong_drm_queues_destroy(&other);
   simple_mtx_destroy(&context.lock);
   simple_mtx_destroy(&other.lock);
   loong_drm_destroy(&ws->base);
}

static void test_submit_receipt(void)
{
   struct loong_drm_winsys *ws = loong_drm_session_intern(fixed_test_ws());
   ws->info.has_syncobj = true;
   struct loong_drm_cs_context context = {.ws = ws};
   atomic_init(&context.reference, 1);
   simple_mtx_init(&context.lock, mtx_plain);
   simple_mtx_init(&context.pool_lock, mtx_plain);
   struct loong_bo *bo = NULL;
   struct loong_va *va = NULL;
   struct loong_bo_list *list = NULL;
   assert(!loong_drm_bo_create(&ws->base, 4096, 4096, LOONG_BO_DOMAIN_GTT, 0, &bo));
   assert(!loong_drm_va_alloc_fixed(&ws->base, 4096, 4096, 0x90005000, &va));
   assert(!loong_drm_bo_va_map(bo, 0, 4096, va, LOONG_VA_READ | LOONG_VA_EXECUTE));
   assert(!loong_drm_bo_list_create(&ws->base, 1, &bo, NULL, &list));
   struct loong_submit_receipt receipt;
   struct loong_cs_syncobj signal = {.handle = 23};
   struct loong_cs_submit submit = {.receipt = &receipt, .resources = list,
      .ib_address = 0x90006000, .ib_size = 64, .signal_syncobjs = &signal,
      .signal_syncobj_count = 1};
   unsigned before = raw_submits;
   assert(loong_drm_cs_submit((struct loong_cs_context *)&context, &submit, NULL) == -EFAULT);
   assert(receipt.acceptance == LOONG_SUBMIT_REJECTED && receipt.error == -EFAULT);
   assert(raw_submits == before && !context.lost);
   submit.ib_address = 0x90005000;
   submit.ibs = (void *)(uintptr_t)1; /* Single-IB form must ignore this. */
   assert(!loong_drm_cs_submit((struct loong_cs_context *)&context, &submit, NULL));
   assert(receipt.acceptance == LOONG_SUBMIT_ACCEPTED && receipt.token.point == 2);
   assert(!receipt.error && receipt.token.queue_id);
   assert(raw_submits == before + 1 && !context.lost);
   struct loong_fence *unused_dependency = NULL;
   submit.dependencies = &unused_dependency;
   submit.dependency_count = UINT32_MAX;
   submit.wait_syncobjs = &signal;
   submit.wait_syncobj_count = 1;
   assert(loong_drm_cs_submit((struct loong_cs_context *)&context, &submit, NULL) == -EOVERFLOW);
   assert(receipt.acceptance == LOONG_SUBMIT_REJECTED && raw_submits == before + 1);
   submit.dependency_count = submit.wait_syncobj_count = 0;
   /*
    * -EAGAIN is the kernel's pre-publication refusal.  The submission never
    * left the CPU, so the receipt says REJECTED, the context stays alive, and
    * the same submission can be issued again - which is what the admission
    * gate needs a caller to be able to do.
    */
   raw_submit_result = -EAGAIN;
   assert(loong_drm_cs_submit((struct loong_cs_context *)&context, &submit, NULL) == -EAGAIN);
   assert(receipt.acceptance == LOONG_SUBMIT_REJECTED && receipt.error == -EAGAIN);
   assert(raw_submits == before + 2 && !context.lost);
   raw_submit_result = 0;
   assert(!loong_drm_cs_submit((struct loong_cs_context *)&context, &submit, NULL));
   assert(receipt.acceptance == LOONG_SUBMIT_ACCEPTED && !receipt.error);
   assert(raw_submits == before + 3 && !context.lost);

   raw_submit_result = -EFAULT; /* Could be ioctl output copy after publish. */
   assert(loong_drm_cs_submit((struct loong_cs_context *)&context, &submit, NULL) == -EFAULT);
   assert(receipt.acceptance == LOONG_SUBMIT_ACCEPTANCE_UNKNOWN && receipt.error == -EFAULT);
   assert(context.lost && !((struct loong_drm_bo *)bo)->submit_leases);
   assert(raw_submits == before + 4);
   assert(loong_drm_cs_submit((struct loong_cs_context *)&context, &submit, NULL) == -ECANCELED);
   assert(receipt.acceptance == LOONG_SUBMIT_REJECTED && raw_submits == before + 4);
   raw_submit_result = 0;
   drain_results(ws);
   assert(atomic_load(&context.reference) == 1);
   assert(!loong_drm_bo_va_unmap(bo, 0, 4096, va));
   assert(!loong_drm_va_free(va));
   loong_drm_bo_destroy(bo);
   assert(!loong_drm_bo_list_destroy(list));
   loong_drm_queues_destroy(&context);
   simple_mtx_destroy(&context.pool_lock);
   simple_mtx_destroy(&context.lock);
   loong_drm_destroy(&ws->base);
}

static void test_queue_timeline_snapshots(void)
{
   struct loong_drm_winsys *ws = loong_drm_session_intern(fixed_test_ws());
   ws->info.has_syncobj = ws->info.has_timeline_syncobj = true;
   struct loong_drm_bo fence_bo = {.gem_handle = 999}; /* ioctl shim only */
   struct loong_drm_cs_context context = {.ws = ws, .fence_bo = &fence_bo};
   atomic_init(&context.reference, 1);
   simple_mtx_init(&context.lock, mtx_plain);
   simple_mtx_init(&context.pool_lock, mtx_plain);
   struct loong_bo *bo = NULL;
   struct loong_va *va = NULL;
   struct loong_bo_list *list = NULL;
   assert(!loong_drm_bo_create(&ws->base, 4096, 4096, LOONG_BO_DOMAIN_GTT, 0, &bo));
   assert(!loong_drm_va_alloc_fixed(&ws->base, 4096, 4096, 0x90007000, &va));
   assert(!loong_drm_bo_va_map(bo, 0, 4096, va, LOONG_VA_READ | LOONG_VA_EXECUTE));
   assert(!loong_drm_bo_list_create(&ws->base, 1, &bo, NULL, &list));
   struct loong_cs_submit submit = {.resources = list, .ib_address = 0x90007000,
                                   .ib_size = 64};
   struct loong_fence *a = NULL, *b = NULL;
   unsigned creates = syncobj_creates, destroys = timeline_destroys;
   assert(!loong_drm_cs_submit((struct loong_cs_context *)&context, &submit, &a));
   assert(syncobj_creates == creates + 1 && last_signal_point == 1);
   submit.dependencies = &a; submit.dependency_count = 1;
   assert(!loong_drm_cs_submit((struct loong_cs_context *)&context, &submit, &b));
   assert(syncobj_creates == creates + 1 && last_signal_point == 2 && last_wait_point == 1);
   struct loong_drm_fence *first = (struct loong_drm_fence *)a;
   struct loong_drm_fence *second = (struct loong_drm_fence *)b;
   assert(first->shared_timeline && second->shared_timeline &&
          first->syncobj == second->syncobj && first->timeline_point == 1 &&
          second->timeline_point == 2);
   int fd = -1;
   uint32_t timeline = first->syncobj;
   assert(!loong_drm_fence_export_fd(a, LOONG_FENCE_FD_SYNCOBJ, &fd));
   assert(fd == 42 && transfer_src == timeline && transfer_point == 1);
   assert(transfer_dst != timeline && last_export_handle == transfer_dst);
   assert(timeline_destroys == destroys + 1); /* transient snapshot handle */
   assert(!loong_drm_fence_export_fd(b, LOONG_FENCE_FD_SYNC_FILE, &fd));
   assert(transfer_src == timeline && transfer_point == 2);
   transfer_result = -EIO;
   assert(loong_drm_fence_export_fd(a, LOONG_FENCE_FD_SYNCOBJ, &fd) == -EIO);
   assert(fd == -1 && timeline_destroys == destroys + 2);
   transfer_result = 0;
   drain_results(ws);
   loong_drm_fence_reference(&a, NULL);
   loong_drm_fence_reference(&b, NULL);
   assert(timeline_destroys == destroys + 2 && context.pool_count == 0);
   loong_drm_queues_destroy(&context);
   assert(timeline_destroys == destroys + 3); /* exactly one shared owner */
   assert(atomic_load(&context.reference) == 1);
   assert(!loong_drm_bo_va_unmap(bo, 0, 4096, va));
   assert(!loong_drm_va_free(va));
   loong_drm_bo_destroy(bo);
   assert(!loong_drm_bo_list_destroy(list));
   simple_mtx_destroy(&context.pool_lock);
   simple_mtx_destroy(&context.lock);
   loong_drm_destroy(&ws->base);
}

static void test_result_retirement(void)
{
   struct loong_drm_winsys *ws = loong_drm_session_intern(fixed_test_ws());
   ws->info.has_syncobj = ws->info.has_timeline_syncobj = true;
   struct loong_drm_cs_context context = {.ws = ws};
   atomic_init(&context.reference, 1);
   simple_mtx_init(&context.lock, mtx_plain);
   simple_mtx_init(&context.pool_lock, mtx_plain);
   struct loong_bo *bo = NULL;
   struct loong_va *va = NULL;
   struct loong_bo_list *list = NULL;
   assert(!loong_drm_bo_create(&ws->base, 4096, 4096, LOONG_BO_DOMAIN_GTT, 0, &bo));
   assert(!loong_drm_va_alloc_fixed(&ws->base, 4096, 4096, 0x90009000, &va));
   assert(!loong_drm_bo_va_map(bo, 0, 4096, va, LOONG_VA_READ | LOONG_VA_EXECUTE));
   assert(!loong_drm_bo_list_create(&ws->base, 1, &bo, NULL, &list));
   struct loong_cs_ib ib = {.address = 0x90009000, .size = 64};
   struct loong_cs_submit submit = {.resources = list, .ibs = &ib, .ib_count = 1};
   struct loong_fence *fences[LOONG_DRM_QUEUE_RESULT_BUDGET] = {0};
   atomic_store(&raw_complete, false);
   for (unsigned i = 0; i < ARRAY_SIZE(fences); ++i)
      assert(!loong_drm_cs_submit((struct loong_cs_context *)&context, &submit, &fences[i]));
   unsigned submits = raw_submits;
   struct loong_fence *extra = NULL;
   struct loong_submit_receipt receipt;
   submit.receipt = &receipt;
   assert(loong_drm_cs_submit((struct loong_cs_context *)&context, &submit, &extra) == -EAGAIN);
   assert(!extra && raw_submits == submits && receipt.acceptance == LOONG_SUBMIT_REJECTED);
   assert(!context.lost && !((struct loong_drm_bo *)bo)->submit_leases);
   atomic_store(&raw_complete, true);
   /* No new submit/wait is needed to harvest the final point. */
   drain_results(ws);
   assert(!context.queues->pending_results && !ws->pending_result_count);
   raw_error = -EIO;
   reset_flags = LOONGGPU_CTX_QUERY2_FLAGS_DEVICE_LOST;
   for (unsigned i = 0; i < ARRAY_SIZE(fences); ++i) {
      struct loong_result result;
      assert(!loong_drm_fence_query(fences[i], 0, &result));
      assert(result.state == LOONG_RESULT_SUCCESS && !result.reclaim_safe);
      loong_drm_fence_reference(&fences[i], NULL);
   }
   raw_error = 0;
   reset_flags = 0;
   assert(atomic_load(&context.reference) == 1);
   assert(!loong_drm_bo_va_unmap(bo, 0, 4096, va));
   assert(!loong_drm_va_free(va));
   loong_drm_bo_destroy(bo);
   assert(!loong_drm_bo_list_destroy(list));
   loong_drm_queues_destroy(&context);
   simple_mtx_destroy(&context.pool_lock);
   simple_mtx_destroy(&context.lock);
   loong_drm_destroy(&ws->base);
}

static void test_cpu_access_leases(void)
{
   struct loong_drm_winsys *ws = loong_drm_session_intern(fixed_test_ws());
   struct loong_bo *bo = NULL;
   struct loong_va *va = NULL;
   struct loong_bo_list *list = NULL;
   assert(!loong_drm_bo_create(&ws->base, 4096, 4096, LOONG_BO_DOMAIN_GTT, 0, &bo));
   assert(!loong_drm_va_alloc_fixed(&ws->base, 4096, 4096, 0x9000b000, &va));
   assert(!loong_drm_bo_va_map(bo, 0, 4096, va, LOONG_VA_READ | LOONG_VA_EXECUTE));
   assert(!loong_drm_bo_list_create(&ws->base, 1, &bo, NULL, &list));
   struct loong_drm_bo *drm_bo = (struct loong_drm_bo *)bo;
   struct loong_drm_bo_list *drm_list = (struct loong_drm_bo_list *)list;
   struct loong_cs_submit submit = {.ib_address = 0x9000b000, .ib_size = 64};
   struct loong_cpu_lease *a = NULL, *b = NULL;
   assert(loong_drm_bo_cpu_access_begin(bo, UINT64_MAX, 4, LOONG_CPU_READ, 0, &a) == -EINVAL);
   unsigned refs = drm_bo->refs;
   idle_result = -EINTR;
   assert(loong_drm_bo_cpu_access_begin(bo, 0, 4, LOONG_CPU_READ, 0, &a) == -EINTR);
   assert(!a && drm_bo->refs == refs && !drm_bo->cpu_readers);
   idle_result = 0; idle_busy = true;
   assert(loong_drm_bo_cpu_access_begin(bo, 0, 4, LOONG_CPU_WRITE, 0, &a) == -ETIME);
   assert(!a && !drm_bo->cpu_writer && drm_bo->refs == refs);
   idle_busy = false;
   assert(!loong_drm_submit_prepare(drm_list, &submit));
   assert(loong_drm_bo_cpu_access_begin(bo, 0, 4, LOONG_CPU_WRITE, 0, &a) == -EBUSY);
   loong_drm_submit_publish_end(drm_list);
   cpu_race_list = drm_list;
   cpu_race_submit = submit;
   assert(!loong_drm_bo_cpu_access_begin(bo, 0, 4096, LOONG_CPU_READ, 0, &a));
   assert(cpu_race_result == -EBUSY); /* submit during the lock-free idle wait */
   assert(!loong_drm_bo_cpu_access_begin(bo, 0, 4, LOONG_CPU_READ, 0, &b));
   struct loong_cpu_lease *writer = NULL;
   assert(loong_drm_bo_cpu_access_begin(bo, 0, 4, LOONG_CPU_WRITE, 0, &writer) == -EBUSY);
   assert(loong_drm_bo_va_unmap(bo, 0, 4096, va) == -EBUSY);
   loong_drm_bo_cpu_access_end(a); loong_drm_bo_cpu_access_end(b);
   assert(!drm_bo->cpu_readers && drm_bo->refs == refs);
   /* UNSYNCHRONIZED carries ownership without imposing a lifetime-wide GPU
    * exclusion on persistent uploader maps. */
   assert(!loong_drm_bo_cpu_access_begin(bo, 0, 4,
      LOONG_CPU_WRITE | LOONG_CPU_UNSYNCHRONIZED, 0, &a));
   assert(!loong_drm_submit_prepare(drm_list, &submit));
   loong_drm_submit_publish_end(drm_list);
   loong_drm_bo_cpu_access_end(a);
   shared_cpu_bo = drm_bo->handle;
   unsigned starts = cpu_starts;
   assert(!loong_drm_bo_cpu_access_begin(bo, 0, 4, LOONG_CPU_WRITE, 0, &a));
   assert(cpu_starts == starts + 1 && a->dma_buf_fd >= 0);
   atomic_store(&cpu_end_error, 1);
   assert(loong_drm_bo_cpu_access_end(a) == -EIO);
   simple_mtx_lock(&ws->binding_lock);
   assert(drm_bo->cpu_writer && drm_bo->refs == refs + 1);
   simple_mtx_unlock(&ws->binding_lock);
   assert(loong_drm_submit_prepare(drm_list, &submit) == -EBUSY);
   assert(loong_drm_bo_cpu_access_begin(bo, 0, 4,
      LOONG_CPU_WRITE | LOONG_CPU_UNSYNCHRONIZED, 0, &b) == -EBUSY && !b);
   atomic_store(&cpu_end_error, 0);
   drain_results(ws);
   assert(!drm_bo->cpu_writer && drm_bo->refs == refs);
   shared_cpu_bo = NULL;
   assert(!loong_drm_bo_va_unmap(bo, 0, 4096, va));
   assert(!loong_drm_va_free(va));
   loong_drm_bo_destroy(bo);
   assert(!loong_drm_bo_list_destroy(list));
   loong_drm_destroy(&ws->base);
}

static void test_nonblocking_destroy(void)
{
   struct loong_drm_winsys *ws = loong_drm_session_intern(fixed_test_ws());
   struct loong_bo *bo = NULL;
   assert(!loong_drm_bo_create(&ws->base, 4096, 4096, LOONG_BO_DOMAIN_GTT, 0, &bo));
   unsigned waits = atomic_load(&positive_idle_waits);
   unsigned frees = __atomic_load_n(&freed_bos, __ATOMIC_RELAXED);
   atomic_store(&idle_busy, true);
   loong_drm_bo_destroy(bo);
   assert(atomic_load(&positive_idle_waits) == waits);
   assert(__atomic_load_n(&freed_bos, __ATOMIC_RELAXED) == frees);
   atomic_store(&idle_busy, false);
   drain_results(ws);
   assert(__atomic_load_n(&freed_bos, __ATOMIC_RELAXED) == frees + 1);
   loong_drm_destroy(&ws->base);
}

int main(void)
{
   struct loong_drm_winsys ws = {0};
   simple_mtx_init(&ws.binding_lock, mtx_plain);
   struct loong_drm_bo full_bo = {.ws = &ws, .size = 4096,
                                  .mapping_count = LOONG_BO_MAX_MAPPINGS};
   struct loong_drm_va new_va = {.ws = &ws, .size = 4096};
   assert(loong_drm_bo_va_map((struct loong_bo *)&full_bo, 0, 4096,
                              (struct loong_va *)&new_va, LOONG_VA_READ)
          == -ENOSPC);
   assert(new_va.mapped_bo == NULL);
   assert(full_bo.mapping_count == LOONG_BO_MAX_MAPPINGS);

   struct loong_drm_bo held_bo = {.ws = &ws, .size = 4096,
                                  .mapping_count = 1};
   struct loong_drm_va held_va = {.ws = &ws, .size = 4096,
                                  .mapped_bo = &held_bo,
                                  .mapped_size = 4096};
   held_bo.mappings[0] = &held_va;
   unmap_result = -EIO;
   assert(!loong_drm_bo_unmap_remaining(&held_bo));
   assert(held_bo.mapping_count == 1 && held_bo.mappings[0] == &held_va);
   assert(held_va.mapped_bo == &held_bo && held_va.mapped_size == 4096);
   unmap_result = 0;
   assert(loong_drm_bo_unmap_remaining(&held_bo));
   assert(unmap_calls == 2 && held_bo.mapping_count == 0);
   assert(held_va.mapped_bo == NULL && held_va.mapped_size == 0);

   held_bo.handle = (loonggpu_bo_handle)(uintptr_t)1;
   idle_result = -EINTR;
   assert(!loong_drm_bo_wait_retired(&held_bo));
   idle_result = 0;
   idle_busy = false;
   assert(loong_drm_bo_wait_retired(&held_bo));

   struct loong_drm_winsys *deferred_ws = CALLOC_STRUCT(loong_drm_winsys);
   struct loong_drm_bo *deferred_bo = CALLOC_STRUCT(loong_drm_bo);
   struct loong_drm_va *deferred_va = CALLOC_STRUCT(loong_drm_va);
   assert(deferred_ws && deferred_bo && deferred_va);
   deferred_ws->fd = -1;
   atomic_init(&deferred_ws->refs, 1);
   simple_mtx_init(&deferred_ws->bo_cache_lock, mtx_plain);
   simple_mtx_init(&deferred_ws->binding_lock, mtx_plain);
   pthread_mutex_init(&deferred_ws->cleanup_lock, NULL);
   pthread_cond_init(&deferred_ws->cleanup_cond, NULL);
   deferred_bo->ws = deferred_ws;
   loong_drm_bo_register(deferred_bo);
   deferred_bo->handle = (loonggpu_bo_handle)(uintptr_t)1;
   deferred_bo->mapping_count = 1;
   deferred_bo->mappings[0] = deferred_va;
   deferred_va->ws = deferred_ws;
   deferred_va->handle = (loonggpu_va_handle)(uintptr_t)1;
   deferred_va->mapped_bo = deferred_bo;
   deferred_va->mapped_size = 4096;
   deferred_va->release_requested = true;
   loong_drm_ws_ref(deferred_ws); /* BO */
   loong_drm_ws_ref(deferred_ws); /* VA */
   __atomic_store_n(&idle_result, -EINTR, __ATOMIC_RELAXED);
   loong_drm_bo_destroy((struct loong_bo *)deferred_bo);
   assert(__atomic_load_n(&freed_bos, __ATOMIC_RELAXED) == 0);
   loong_drm_ws_unref(deferred_ws); /* client */
   __atomic_store_n(&unmap_result, -EIO, __ATOMIC_RELAXED);
   __atomic_store_n(&idle_result, 0, __ATOMIC_RELAXED);
   for (unsigned i = 0; i < 300 &&
        __atomic_load_n(&unmap_calls, __ATOMIC_RELAXED) < 3; ++i) {
      struct timespec delay = {.tv_nsec = 10000000};
      nanosleep(&delay, NULL);
   }
   assert(__atomic_load_n(&unmap_calls, __ATOMIC_RELAXED) >= 3);
   assert(__atomic_load_n(&freed_bos, __ATOMIC_RELAXED) == 0);
   assert(deferred_va->mapped_bo == deferred_bo &&
          deferred_bo->mapping_count == 1);
   __atomic_store_n(&unmap_result, 0, __ATOMIC_RELAXED);
   for (unsigned i = 0; i < 300 &&
        __atomic_load_n(&freed_bos, __ATOMIC_RELAXED) == 0; ++i) {
      struct timespec delay = {.tv_nsec = 10000000};
      nanosleep(&delay, NULL);
   }
   assert(__atomic_load_n(&freed_bos, __ATOMIC_RELAXED) == 1);
   assert(__atomic_load_n(&freed_vas, __ATOMIC_RELAXED) == 1);

   struct loong_drm_winsys *cache_ws = CALLOC_STRUCT(loong_drm_winsys);
   assert(cache_ws);
   cache_ws->fd = -1;
   atomic_init(&cache_ws->refs, 1);
   atomic_init(&cache_ws->clients, 1); /* a live client: handles are reusable */
   simple_mtx_init(&cache_ws->bo_cache_lock, mtx_plain);
   simple_mtx_init(&cache_ws->binding_lock, mtx_plain);
   pthread_mutex_init(&cache_ws->cleanup_lock, NULL);
   struct loong_bo *first = NULL, *second = NULL;
   const unsigned allocs_before = allocated_bos;
   const unsigned frees_before = freed_bos;
   assert(loong_drm_bo_create(&cache_ws->base, 4096, 4096,
                              LOONG_BO_DOMAIN_GTT, 0, &first) == 0);
   uint64_t first_id = loong_drm_bo_get_id(first);
   loong_drm_bo_destroy(first);
   /* A private, never-shared backing keeps its handle for reuse.  The kernel
    * already reported it idle, so the pages are safe to hand out again;
    * skipping GEM_CREATE is what the cache exists for. */
   assert(cache_ws->bo_cache_count == 1);
   assert(freed_bos == frees_before);
   assert(loong_drm_bo_create(&cache_ws->base, 4096, 4096,
                              LOONG_BO_DOMAIN_GTT, 0, &second) == 0);
   assert(loong_drm_bo_get_id(second) == first_id);
   assert(allocated_bos == allocs_before + 1);
   assert(cache_ws->bo_cache_hits == 1 && cache_ws->bo_cache_misses == 1);
   loong_drm_bo_destroy(second);
   assert(cache_ws->bo_cache_count == 1);
   /* A BO that has been exported is never cached: its identity belongs to
    * whoever imported it, and local idleness says nothing about that. */
   struct loong_bo *shared = NULL;
   assert(loong_drm_bo_create(&cache_ws->base, 4096, 4096,
                              LOONG_BO_DOMAIN_VRAM, 0, &shared) == 0);
   __atomic_store_n(&((struct loong_drm_bo *)shared)->exported, true,
                    __ATOMIC_RELEASE);
   const unsigned freed_before_shared = freed_bos;
   loong_drm_bo_destroy(shared);
   assert(freed_bos == freed_before_shared + 1);
   assert(cache_ws->bo_cache_count == 1);
   loong_drm_ws_unref(cache_ws);
   struct loong_drm_cs_context context = {0};
   uint64_t one_shared_user_fence_word = 100;
   context.handle = (loonggpu_context_handle)(uintptr_t)1;
   context.fence_map = &one_shared_user_fence_word;
   simple_mtx_init(&context.lock, mtx_plain);

   struct loong_drm_fence dma;
   init_fence(&dma);
   dma.ws = &ws;
   dma.context = &context;
   dma.submitted = true;
   dma.ip_type = LOONG_CS_IP_DMA;
   dma.ring = 0;
   dma.sequence = 2;

   bool done = true;
   assert(loong_drm_fence_wait((struct loong_fence *)&dma, 0, &done) == 0);
   assert(!done && raw_polls == 1);
   assert(polled_ip == LOONG_CS_IP_DMA && polled_ring == 0);
   /* A GFX sequence of 100 in the shared user word cannot complete DMA 2. */
   raw_complete = true;
   assert(loong_drm_fence_wait((struct loong_fence *)&dma, 0, &done) == 0);
   assert(done && raw_polls == 2);
   /* A success already recorded stays immutable across a later reset. */
   reset_flags = LOONGGPU_CTX_QUERY2_FLAGS_RESET;
   assert(!loong_drm_fence_wait((struct loong_fence *)&dma, 0, &done) && done);
   assert(dma.result == LOONG_RESULT_SUCCESS && raw_polls == 2);
   reset_flags = 0;
   simple_mtx_destroy(&dma.lock);

   struct loong_drm_fence interrupted;
   init_fence(&interrupted);
   interrupted.ws = &ws;
   interrupted.context = &context;
   interrupted.submitted = true;
   raw_error = -EINTR;
   assert(loong_drm_fence_wait((struct loong_fence *)&interrupted, 0, &done) == -EINTR);
   assert(interrupted.result == LOONG_RESULT_PENDING && !done);
   raw_error = 0;
   health_error = -EAGAIN;
   assert(loong_drm_fence_wait((struct loong_fence *)&interrupted, 0, &done) == -EAGAIN);
   assert(interrupted.result == LOONG_RESULT_PENDING && !context.lost);
   health_error = 0;
   assert(!loong_drm_fence_wait((struct loong_fence *)&interrupted, 0, &done) && done);
   simple_mtx_destroy(&interrupted.lock);

   struct loong_drm_fence failed;
   init_fence(&failed);
   failed.ws = &ws;
   failed.context = &context;
   failed.submitted = true;
   failed.ip_type = LOONG_CS_IP_GFX;
   failed.sequence = 3;
   raw_error = -ECANCELED;
   done = true;
   assert(loong_drm_fence_wait((struct loong_fence *)&failed, 0, &done)
          == -ECANCELED);
   assert(!done && !failed.signaled);
   assert(failed.result == LOONG_RESULT_FAILED);
   assert(failed.error == -ECANCELED && !failed.reclaim_safe);
   struct loong_result outcome;
   assert(!loong_drm_fence_query((struct loong_fence *)&failed, 0, &outcome));
   assert(outcome.state == LOONG_RESULT_FAILED && outcome.error == -ECANCELED);
   assert(!outcome.reclaim_safe);
   raw_error = 0;
   context.lost = false;
   assert(loong_drm_fence_wait((struct loong_fence *)&failed, 0, &done) == -ECANCELED);
   simple_mtx_destroy(&failed.lock);

   raw_error = 0;
   reset_flags = LOONGGPU_CTX_QUERY2_FLAGS_RESET;
   struct loong_drm_fence reset;
   init_fence(&reset);
   reset.ws = &ws;
   reset.context = &context;
   reset.submitted = true;
   reset.sequence = 4;
   done = true;
   assert(loong_drm_fence_wait((struct loong_fence *)&reset, 0, &done)
          == -ECANCELED);
   assert(!done && !reset.signaled);
   assert(reset.result == LOONG_RESULT_FAILED);
   assert(reset.error == -ECANCELED && !reset.reclaim_safe);
   simple_mtx_destroy(&reset.lock);

   context.lost = false;
   reset_flags = LOONGGPU_CTX_QUERY2_FLAGS_RECOVERY_PENDING;
   init_fence(&reset);
   reset.ws = &ws;
   reset.context = &context;
   reset.submitted = true;
   assert(loong_drm_fence_query((struct loong_fence *)&reset, 0, &outcome) == -EAGAIN);
   assert(outcome.state == LOONG_RESULT_PENDING && !context.lost);
   reset_flags = LOONGGPU_CTX_QUERY2_FLAGS_DEVICE_LOST;
   assert(!loong_drm_fence_query((struct loong_fence *)&reset, 0, &outcome));
   assert(outcome.state == LOONG_RESULT_FAILED && context.lost);
   simple_mtx_destroy(&reset.lock);

   struct loong_drm_fence imported;
   init_fence(&imported);
   imported.ws = &ws;
   imported.syncobj = 7;
   external_complete = false;
   external_error = -EINTR;
   assert(loong_drm_fence_wait((struct loong_fence *)&imported, 0, &done) == -EINTR);
   assert(imported.result == LOONG_RESULT_PENDING && !imported.error);
   external_error = 0;
   done = true;
   assert(loong_drm_fence_wait((struct loong_fence *)&imported, 0, &done) == 0);
   assert(!done && syncobj_polls == 2);
   external_complete = true;
   assert(loong_drm_fence_wait((struct loong_fence *)&imported, 0, &done) == 0);
   assert(done && syncobj_polls == 3);
   assert(imported.result == LOONG_RESULT_EXTERNAL_DONE);
   assert(!imported.reclaim_safe);
   simple_mtx_destroy(&imported.lock);

   /* The confirmation watermark.
    *
    * A submission the 500 ms fallback timer ended reports no RETIRED of its
    * own.  Answering "not reclaimable" for ever would strand one buffer per
    * lost interrupt; answering it from the timer alone would rewrite memory the
    * pipe may still be reading.  The kernel's 'confirmed' is the third answer:
    * a later completion on the same ring proves this one drained, and it must
    * be usable as issued. */
   context.lost = false;
   reset_flags = 0;
   health_error = 0;
   state3_error = 0;   /* the watermark cache needs an epoch to belong to */
   struct loong_drm_queue lossy_queue = {0};
   struct loong_drm_fence late;
   init_fence(&late);
   late.ws = &ws;
   late.context = &context;
   late.submitted = true;
   late.queue = &lossy_queue;
   late.ip_type = LOONG_CS_IP_GFX;
   late.sequence = 9;
   fence_status_result = 0;
   fence_status_flags = 0;      /* neither retired nor failed: the timer spoke */
   fence_status_error = -ETIME;
   fence_status_confirmed = 8;  /* nothing later has confirmed it yet */
   fence_status_epoch = reset_epoch;
   assert(!loong_drm_fence_query((struct loong_fence *)&late, 0, &outcome));
   assert(outcome.state == LOONG_RESULT_PENDING && !outcome.reclaim_safe);
   /* Not signalled: "the timer ended it" is not "the engine finished it". */
   assert(!late.signaled);

   /* A later completion confirms it: the kernel folds that inference into
    * RETIRED, and the winsys reads the bit - it must not re-derive it from
    * 'confirmed', which is diagnostics. */
   fence_status_confirmed = 12;
   fence_status_flags = LOONGGPU_FENCE_RETIRED;
   assert(!loong_drm_fence_query((struct loong_fence *)&late, 0, &outcome));
   assert(outcome.state == LOONG_RESULT_SUCCESS && outcome.reclaim_safe);
   assert(late.signaled && !late.error);
   simple_mtx_destroy(&late.lock);

   /* Defence in depth: the two bits are mutually exclusive in the kernel, and
    * if a future one ever reports both, the failure wins.  Reusing memory a
    * failed submission named is a gamble the driver does not take. */
   struct loong_drm_fence both;
   init_fence(&both);
   both.ws = &ws;
   both.context = &context;
   both.submitted = true;
   both.ip_type = LOONG_CS_IP_GFX;
   both.sequence = 11;
   fence_status_flags = LOONGGPU_FENCE_RETIRED | LOONGGPU_FENCE_ERROR;
   fence_status_error = -ECANCELED;
   assert(!loong_drm_fence_query((struct loong_fence *)&both, 0, &outcome));
   assert(outcome.state == LOONG_RESULT_FAILED && !outcome.reclaim_safe);
   simple_mtx_destroy(&both.lock);

   fence_status_result = -ENOTTY;
   fence_status_flags = 0;
   fence_status_error = 0;
   fence_status_confirmed = 0;

   struct loong_drm_cs_context exported_context = {0};
   exported_context.ws = &ws;
   atomic_init(&exported_context.reference, 2);
   simple_mtx_init(&exported_context.pool_lock, mtx_plain);
   struct loong_drm_fence *exported = CALLOC_STRUCT(loong_drm_fence);
   assert(exported);
   init_fence(exported);
   exported->ws = &ws;
   exported->context = &exported_context;
   exported->syncobj = 23;
   exported->signaled = true;
   atomic_init(&ws.refs, 2); /* stack ws plus fence owner */
   int exported_fd = -1;
   assert(loong_drm_fence_export_fd((struct loong_fence *)exported,
                                    LOONG_FENCE_FD_SYNCOBJ, &exported_fd) == 0);
   assert(exported_fd == 42 && exported_syncobjs == 1);
   loong_drm_fence_destroy(exported);
   assert(exported_context.pool_count == 0 && destroyed_syncobjs == 1);
   simple_mtx_destroy(&exported_context.pool_lock);

   simple_mtx_destroy(&context.lock);

   test_fixed_registry();
   test_cleanup_thread_lifetime();
   test_session_and_canonical_bo();
   test_binding_and_list_ownership();
   test_health_compatibility();
   test_queue_tokens();
   test_submit_receipt();
   test_queue_timeline_snapshots();
   test_result_retirement();
   test_cpu_access_leases();
   test_nonblocking_destroy();

   return 0;
}
