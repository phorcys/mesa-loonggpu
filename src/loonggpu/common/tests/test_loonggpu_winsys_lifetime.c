/* SPDX-License-Identifier: MIT */
/* Actual winsys implementation, deterministic ioctl/completion boundary. */
#define LOONGGPU_WINSYS_LIFETIME_FIXTURE
#ifdef LOONGGPU_TEST_WINSYS_CALLOC
#define calloc LOONGGPU_TEST_WINSYS_CALLOC
#endif
#include "../loonggpu_winsys.c"
#ifdef LOONGGPU_TEST_WINSYS_CALLOC
#undef calloc
#endif
#include <assert.h>

/* This fixture exercises resource ownership without creating a job service. */
#ifndef LOONGGPU_TEST_WITH_SUBMIT
struct loonggpu_submit *loonggpu_submit_create(struct loonggpu_winsys *ws)
{ (void)ws; return NULL; }
void loonggpu_submit_destroy(struct loonggpu_submit *submit) { assert(!submit); }
#endif

static unsigned maps, unmaps, closes, waits, next_id = 100;
static uint64_t query_features = DRM_LOONGGPU_FEATURE_TIMELINE_SYNCS |
                                 DRM_LOONGGPU_FEATURE_VM_BIND;
static struct loonggpu_drm_info query_target;
static uint64_t query_gpu_base;
static uint64_t query_family = DRM_LOONGGPU_FAMILY_LG200;
static uint32_t query_va_bits = 40, query_page_size = 16384;
static int bind_error, wait_error;
static int query_error, vm_create_error;
static int (*gem_mmap_hook)(uint64_t size, int prot, void **map);
static uint32_t import_id;
static unsigned vm_creates, vm_destroys;
/* Optional modeled GEM/PRIME boundary for the actual Vulkan memory fixture. */
static int (*gem_create_hook)(uint64_t size, uint64_t flags, uint32_t *handle);
static int (*gem_close_hook)(uint32_t handle);
static int (*gem_map_handle_hook)(uint32_t handle, uint64_t size, int prot, void **map);
static int (*prime_import_hook)(int fd, uint32_t *handle);
#ifndef LOONGGPU_TEST_WITH_DMABUF
static int (*prime_export_hook)(uint32_t handle, uint32_t flags, int *fd);
#endif
static bool hold_wait, wait_entered;
static pthread_mutex_t gate = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;

#ifndef LOONGGPU_TEST_WITH_ICD_BIND
#endif
int loonggpu_drm_query(int fd, struct loonggpu_drm_info *info)
{
   assert(fd >= 0);
   if (query_error) return query_error;
   *info = query_target;
   info->family = query_family;
   info->va_bits = query_va_bits;
   info->gpu_page_size = query_page_size;
   info->features = query_features;
   return 0;
}
int loonggpu_drm_query_param(int fd, uint64_t param, uint64_t *value)
{
   (void)fd;
   (void)param;
   (void)value;
   return -ENOTTY;
}
int loonggpu_drm_query_timestamp(int fd, uint64_t *ticks)
{
   (void)fd;
   (void)ticks;
   return -ENOTTY;
}
int loonggpu_drm_vm_create(int fd, uint64_t flags, uint32_t *id,
                          uint64_t *base, uint64_t *size)
{
   (void)fd; (void)flags;
   if (vm_create_error) return vm_create_error;
   vm_creates++; *id = 1; *base = query_gpu_base; *size = 1ull << 30; return 0;
}
int loonggpu_drm_vm_destroy(int fd, uint32_t id)
{ (void)fd; assert(id == 1); vm_destroys++; return 0; }
/* VM lifecycle snapshot used by the common error classifier.  Tests set this
 * explicitly; the default is a live VM so classification falls through to the
 * errno/channel rule. */
static uint32_t vm_query_state = DRM_LOONGGPU_VM_STATE_LIVE;
static int32_t vm_query_reason, vm_query_last_error;
static uint64_t vm_query_last_op_id;
static int vm_query_error;
static unsigned vm_queries;
int loonggpu_drm_vm_query(int fd, uint32_t vm_id,
                          struct loonggpu_drm_vm_status *status)
{
   (void)fd; assert(vm_id == 1 && status);
   vm_queries++;
   if (vm_query_error)
      return vm_query_error;
   *status = (struct loonggpu_drm_vm_status){
      .state = vm_query_state, .reason = vm_query_reason,
      .last_error = vm_query_last_error, .last_op_id = vm_query_last_op_id};
   return 0;
}
#ifndef LOONGGPU_TEST_WITH_SUBMIT
int64_t loonggpu_drm_timeout_to_abs(uint64_t relative)
{
   struct timespec now;
   assert(!clock_gettime(CLOCK_MONOTONIC, &now));
   if (relative == UINT64_MAX)
      return INT64_MAX;
   if (!relative)
      return 0;
   uint64_t base = (uint64_t)now.tv_sec * 1000000000ull + now.tv_nsec;
   return base > (uint64_t)INT64_MAX - relative ? INT64_MAX :
          (int64_t)(base + relative);
}
#endif
int loonggpu_drm_gem_create(int fd, uint64_t size, uint64_t flags,
                          uint32_t mask, uint32_t preferred, uint64_t align, uint32_t *h)
{
   (void)fd; (void)size; (void)flags; (void)mask; (void)preferred; (void)align;
   if (gem_create_hook) return gem_create_hook(size, flags, h);
   *h = ++next_id; return 0;
}
int loonggpu_drm_gem_close(int fd, uint32_t h)
{ (void)fd; assert(h); closes++; return gem_close_hook ? gem_close_hook(h) : 0; }
int loonggpu_drm_gem_mmap(int fd, uint32_t h, uint64_t size, int prot, void **map)
{
   (void)fd; (void)h;
   if (gem_map_handle_hook) return gem_map_handle_hook(h, size, prot, map);
   return gem_mmap_hook ? gem_mmap_hook(size, prot, map) : -ENOMEM;
}
int loonggpu_drm_gem_mmap_at(int fd, uint32_t h, uint64_t size, int prot,
			    void *address, void **map)
{
   if (address)
      return -ENOTSUP;
   return loonggpu_drm_gem_mmap(fd, h, size, prot, map);
}
static uint32_t last_bind_flags;
static unsigned legacy_binds;
int loonggpu_drm_vm_bind(int fd, uint32_t vm, uint32_t flags,
                        const struct drm_loonggpu_vm_bind_op *op,
                        uint32_t count, const uint32_t *in, uint32_t ni,
                        const uint32_t *out, uint32_t no)
{
   (void)fd; (void)in;
   assert(vm == 1 && count <= LOONGGPU_WINSYS_BIND_MAX_OPS && !ni && no == 1 && *out);
   /* The ABI format bit belongs to the ioctl layer; request flags never carry it. */
   assert(!(flags & DRM_LOONGGPU_SUBMIT_SYNCS));
   assert(!(flags & ~DRM_LOONGGPU_VM_BIND_ASYNC));
   last_bind_flags = flags;
   legacy_binds++;
   for (unsigned i = 0; i < count; i++)
      assert(!(op[i].addr % 16384) && !(op[i].range % 16384));
   if (bind_error) return bind_error;
   for (unsigned i = 0; i < count; i++) {
      if (op[i].op == DRM_LOONGGPU_VM_BIND_OP_MAP) maps++;
      else { assert(op[i].op == DRM_LOONGGPU_VM_BIND_OP_UNMAP); unmaps++; }
   }
   return 0;
}
/* Sync descriptor validation is exercised with actual ioctl source separately. */
int loonggpu_drm_syncs_validate(const struct drm_loonggpu_sync *in, uint32_t ni,
                              const struct drm_loonggpu_sync *out, uint32_t no)
{ (void)in; (void)ni; (void)out; (void)no; return 0; }
static unsigned native_execs, native_binds;
static uint64_t native_point;
#ifndef LOONGGPU_TEST_WITH_SUBMIT
int loonggpu_drm_exec_syncs(int fd, uint32_t q, uint32_t exec_flags, const struct drm_loonggpu_exec_ib *ibs,
                          uint32_t n, const struct drm_loonggpu_sync *in, uint32_t ni,
                          const struct drm_loonggpu_sync *out, uint32_t no)
{
   (void)fd; (void)q; (void)ibs; (void)n; (void)in; (void)ni;
   native_execs++; assert(no == 1); native_point = out[0].point; return 0;
}
int loonggpu_drm_exec_syncs_scoped(int fd, uint32_t q, uint32_t exec_flags,
                                   const struct drm_loonggpu_exec_ib *ibs,
                                   uint32_t n, const struct drm_loonggpu_sync *in,
                                   uint32_t ni, const struct drm_loonggpu_sync *out,
                                   uint32_t no,
                                   const struct drm_loonggpu_exec_range *ranges,
                                   uint32_t range_count)
{
   assert(ranges && range_count &&
          range_count <= DRM_LOONGGPU_EXEC_SCOPE_MAX_RANGES);
   return loonggpu_drm_exec_syncs(fd, q, exec_flags, ibs, n, in, ni, out, no);
}
#endif
#ifndef LOONGGPU_TEST_WITH_SUBMIT
int loonggpu_drm_vm_bind_syncs(int fd, uint32_t vm, uint32_t flags,
                             const struct drm_loonggpu_vm_bind_op *op, uint32_t n,
                             const struct drm_loonggpu_sync *in, uint32_t ni,
                             const struct drm_loonggpu_sync *out, uint32_t no)
{
   (void)in; assert(!ni && no == 1 && !out[0].flags && !out[0].point);
   assert(!(flags & DRM_LOONGGPU_SUBMIT_SYNCS));
   native_binds++;
   return loonggpu_drm_vm_bind(fd, vm, flags, op, n, NULL, 0, &out[0].handle, 1);
}
#endif
int loonggpu_drm_queue_create(int fd, uint32_t vm, uint32_t type, uint32_t pri, uint32_t *id)
{ (void)fd; (void)vm; (void)type; (void)pri; *id = ++next_id; return 0; }
int loonggpu_drm_queue_destroy(int fd, uint32_t id) { (void)fd; (void)id; return 0; }
int loonggpu_drm_exec(int fd, uint32_t q, const struct drm_loonggpu_exec_ib *ibs,
                     uint32_t n, const uint32_t *in, uint32_t ni,
                     const uint32_t *out, uint32_t no)
{ (void)fd; (void)q; (void)ibs; (void)n; (void)in; (void)ni; (void)out; (void)no; return 0; }
#ifndef LOONGGPU_TEST_WITH_SUBMIT
int loonggpu_drm_exec_scoped(int fd, uint32_t q,
                             const struct drm_loonggpu_exec_ib *ibs,
                             uint32_t n, const uint32_t *in, uint32_t ni,
                             const uint32_t *out, uint32_t no,
                             const struct drm_loonggpu_exec_range *ranges,
                             uint32_t range_count)
{
   assert(ranges && range_count &&
          range_count <= DRM_LOONGGPU_EXEC_SCOPE_MAX_RANGES);
   return loonggpu_drm_exec(fd, q, ibs, n, in, ni, out, no);
}
#endif
#ifndef LOONGGPU_TEST_WITH_SUBMIT
int loonggpu_drm_syncobj_create(int fd, uint32_t *h) { (void)fd; *h = ++next_id; return 0; }
int loonggpu_drm_syncobj_destroy(int fd, uint32_t h) { (void)fd; (void)h; return 0; }
#endif
int loonggpu_drm_syncobj_wait(int fd, uint32_t h, uint64_t timeout, bool all)
{ (void)fd; (void)h; (void)timeout; (void)all; return 0; }
int loonggpu_drm_syncobj_wait_checked(int fd, uint32_t h, uint64_t timeout,
                                     bool *terminal)
{
   (void)fd; assert(h && timeout == 5000000000ull); waits++;
   pthread_mutex_lock(&gate);
   wait_entered = true;
   pthread_cond_broadcast(&changed);
   while (hold_wait) pthread_cond_wait(&changed, &gate);
   pthread_mutex_unlock(&gate);
   if (terminal)
      *terminal = true;
   return wait_error;
}
int drmPrimeFDToHandle(int fd, int prime_fd, uint32_t *h)
{ (void)fd; if (prime_import_hook) return prime_import_hook(prime_fd, h);
  *h = import_id; return 0; }
#ifndef LOONGGPU_TEST_WITH_DMABUF
int drmPrimeHandleToFD(int fd, uint32_t h, uint32_t flags, int *out)
{ (void)fd; return prime_export_hook ? prime_export_hook(h, flags, out) : -1; }
#endif

static struct loonggpu_winsys *make_ws(void)
{
   int fd = open("/dev/null", O_RDONLY);
   assert(fd >= 0);
   struct loonggpu_winsys *ws = loonggpu_winsys_create(fd);
   close(fd);
   assert(ws);
   /* Exercise the legacy binary-sync helpers after device admission.
    * Native cases opt back into timeline descriptors explicitly. */
   ws->info.features &= ~DRM_LOONGGPU_FEATURE_TIMELINE_SYNCS;
   maps = unmaps = closes = waits = 0;
   last_bind_flags = 0;
   legacy_binds = 0;
   bind_error = wait_error = 0;
   vm_queries = 0;
   vm_query_error = 0;
   vm_query_state = DRM_LOONGGPU_VM_STATE_LIVE;
   vm_query_reason = vm_query_last_error = 0;
   vm_query_last_op_id = 0;
   return ws;
}

/* Final caller puts are asynchronous. Tests asserting final close/reuse must
 * explicitly observe the idle worker drain, after releasing any modeled fence.
 * Job waits keep their separate exact retirement contract. */
static void drain_idle_retirement(struct loonggpu_winsys *ws)
{
   int64_t ns = loonggpu_drm_timeout_to_abs(2000000000);
   struct timespec deadline = {.tv_sec = ns / 1000000000, .tv_nsec = ns % 1000000000};
   pthread_mutex_lock(&ws->lock);
   while (ws->retire_pending)
      assert(!pthread_cond_timedwait(&ws->changed, &ws->lock, &deadline));
   pthread_mutex_unlock(&ws->lock);
}

static uint64_t bind_bo(struct loonggpu_winsys *ws, struct loonggpu_bo *bo, uint64_t offset)
{
   uint64_t va = loonggpu_winsys_va_alloc(ws, 1);
   assert(va != UINT64_MAX);
   assert(!loonggpu_winsys_bind_fixture(
      ws, bo, offset,
      (struct loonggpu_resource_view) {
         .va = va, .token = loonggpu_winsys_va_token(ws, va)}));
   return va;
}

/* Independent page bitmap oracle: every occupancy of an eight-page window,
 * exact and partial-page lengths, fixed and aligned first-fit placement. */
static bool pages_free(unsigned occupied, unsigned start, unsigned pages)
{
   if (start > 8 || pages > 8 - start)
      return false;
   for (unsigned p = start; p < start + pages; p++)
      if (occupied & (1u << p))
         return false;
   return true;
}

static void allocation_intervals(void)
{
   const uint64_t page = 16384;
   struct loonggpu_winsys *ws = make_ws();
   ws->va_size = 8 * page;
   unsigned checks = 0;
   for (unsigned occupied = 0; occupied < 256; occupied++) {
      uint64_t tokens[8] = {0};
      /* Reverse insertion exercises successor rather than append placement. */
      for (unsigned p = 8; p-- > 0;) {
         if (!(occupied & (1u << p))) continue;
         assert(loonggpu_winsys_va_alloc_fixed(ws, page, page, p * page) == p * page);
         tokens[p] = loonggpu_winsys_va_token(ws, p * page);
      }
      for (unsigned pages = 1; pages <= 9; pages++) {
         for (unsigned partial = 0; partial < 2; partial++) {
            uint64_t size = pages * page - (partial ? page - 1 : 0);
            for (unsigned start = 0; start <= 8; start++) {
               uint64_t serial = ws->next_va_token;
               uint64_t expected = pages_free(occupied, start, pages) ? start * page : UINT64_MAX;
               uint64_t actual = loonggpu_winsys_va_alloc_fixed(ws, size, page, start * page);
               assert(actual == expected);
               assert(ws->next_va_token == serial + (expected != UINT64_MAX));
               if (actual != UINT64_MAX)
                  loonggpu_winsys_va_free(ws, actual, size);
               checks++;
            }
            for (unsigned base = 1; base <= 7; base += 3) {
               ws->va_start = base * page;
               for (unsigned align = 1; align <= 4; align *= 2) {
                  uint64_t expected = UINT64_MAX;
                  for (unsigned p = base; p < 8; p++) {
                     if (!(p % align) && pages_free(occupied, p, pages)) {
                        expected = p * page;
                        break;
                     }
                  }
                  uint64_t serial = ws->next_va_token;
                  uint64_t actual = loonggpu_winsys_va_alloc_aligned(ws, size, align * page);
                  assert(actual == expected);
                  assert(ws->next_va_token == serial + (expected != UINT64_MAX));
                  if (actual != UINT64_MAX)
                     loonggpu_winsys_va_free(ws, actual, size);
                  checks++;
               }
            }
         }
      }
      for (unsigned p = 0; p < 8; p++) {
         if (!tokens[p]) continue;
         assert(loonggpu_winsys_va_token(ws, p * page) == tokens[p]);
         loonggpu_winsys_va_free_token(ws, p * page, page, tokens[p]);
      }
      assert(!ws->vas && !ws->error && !maps && !unmaps && !closes);
   }
   assert(checks == 82944);
   /* Arithmetic at the top of the address space, independent of the bitmap. */
   ws->va_size = UINT64_MAX;
   uint64_t top = UINT64_MAX & ~(page - 1);
   assert(loonggpu_winsys_va_alloc_fixed(ws, page, page, top) == UINT64_MAX);
   assert(loonggpu_winsys_va_alloc_fixed(ws, UINT64_MAX, page, 0) == UINT64_MAX);
   assert(loonggpu_winsys_va_alloc_fixed(ws, 0, page, 0) == UINT64_MAX);
   assert(loonggpu_winsys_va_alloc_fixed(ws, page, 0, 0) == UINT64_MAX);
   assert(loonggpu_winsys_va_alloc_fixed(ws, page, 3 * page, 0) == UINT64_MAX);
   assert(loonggpu_winsys_va_alloc_fixed(ws, page, page, 1) == UINT64_MAX);
   assert(loonggpu_winsys_va_alloc_fixed(ws, page, page, top - page) == top - page);
   uint64_t old = loonggpu_winsys_va_token(ws, top - page);
   loonggpu_winsys_va_free_token(ws, top - page, page, old);
   assert(loonggpu_winsys_va_alloc_fixed(ws, page, page, top - page) == top - page);
   uint64_t fresh = loonggpu_winsys_va_token(ws, top - page);
   assert(fresh > old);
   loonggpu_winsys_va_free_token(ws, top - page, page, old);
   assert(loonggpu_winsys_va_token(ws, top - page) == fresh);
   loonggpu_winsys_va_free_token(ws, top - page, page, fresh);
   ws->va_start = top;
   assert(loonggpu_winsys_va_alloc_aligned(ws, page, page) == UINT64_MAX);
   assert(loonggpu_winsys_va_alloc_aligned(ws, page, 2 * page) == UINT64_MAX);
   assert(!ws->vas && !ws->error);
   loonggpu_winsys_destroy(ws);
   assert(loonggpu_winsys_va_alloc(NULL, page) == UINT64_MAX);
   assert(loonggpu_winsys_va_alloc_aligned(NULL, page, page) == UINT64_MAX);
   assert(loonggpu_winsys_va_alloc_fixed(NULL, page, page, 0) == UINT64_MAX);
   printf("PASS: %u bitmap-oracle VA placements and NULL winsys rejection\n", checks);
}

static void allocation_and_views(void)
{
   struct loonggpu_winsys *ws = make_ws();
   assert(loonggpu_winsys_va_alloc(ws, 0) == UINT64_MAX);
   assert(loonggpu_winsys_va_alloc(ws, UINT64_MAX) == UINT64_MAX);
   uint64_t a = loonggpu_winsys_va_alloc(ws, 1);
   uint64_t b = loonggpu_winsys_va_alloc(ws, 16385);
   uint64_t c = loonggpu_winsys_va_alloc(ws, 1);
   assert(a == 16384 && b == 32768 && c == 65536);
   loonggpu_winsys_va_free(ws, b, 16385);
   assert(loonggpu_winsys_va_alloc(ws, 16385) == b);
   loonggpu_winsys_va_free(ws, a, 1);
   loonggpu_winsys_va_free(ws, b, 16385);
   assert(loonggpu_winsys_va_alloc(ws, 49152) == a);
   loonggpu_winsys_va_free(ws, a, 49152);
   a = loonggpu_winsys_va_alloc_aligned(ws, 1, 16384);
   assert(a == 16384);
   uint64_t aligned = loonggpu_winsys_va_alloc_aligned(ws, 16384, 1 << 20);
   assert(aligned != UINT64_MAX && !(aligned & ((1 << 20) - 1)));
   assert(loonggpu_winsys_va_alloc_aligned(ws, 1, 3) == UINT64_MAX);
   assert(loonggpu_winsys_va_alloc_aligned(ws, 1, 8192) == UINT64_MAX);
   loonggpu_winsys_va_free(ws, a, 1);
   loonggpu_winsys_va_free(ws, aligned, 16384);

   assert(loonggpu_winsys_va_alloc_fixed(ws, 1, 16384, 0x200000) == 0x200000);
   assert(loonggpu_winsys_va_alloc_fixed(ws, 1, 16384, 0x200000) == UINT64_MAX);
   assert(loonggpu_winsys_va_alloc_fixed(ws, 1, 8192, 0x400000) == UINT64_MAX);
   assert(loonggpu_winsys_va_alloc_fixed(ws, 1, 16384,
                                         (1ull << 30) - 8192) == UINT64_MAX);
   loonggpu_winsys_va_free(ws, 0x200000, 1);
   assert(loonggpu_winsys_va_alloc_fixed(ws, 1, 16384, 0) == 0);
   loonggpu_winsys_va_free(ws, 0, 1);

   const uint64_t shader_floor = UINT64_C(1) << 32;
   assert(loonggpu_winsys_va_alloc_shader_address(ws, 1) == UINT64_MAX);
   assert(errno == ENOSPC);
   ws->va_size = shader_floor + 32768;
   assert(loonggpu_winsys_va_alloc_fixed(ws, 1, 16384, shader_floor) == shader_floor);
   uint64_t shader_va = loonggpu_winsys_va_alloc_shader_address(ws, 1);
   assert(shader_va == shader_floor + 16384);
   a = loonggpu_winsys_va_alloc(ws, 1);
   assert(a == 16384);
   loonggpu_winsys_va_free(ws, shader_va, 1);
   loonggpu_winsys_va_free(ws, shader_floor, 1);
   loonggpu_winsys_va_free(ws, a, 1);
   ws->va_gpu_base = shader_floor - 32768;
   shader_va = loonggpu_winsys_va_alloc_shader_address(ws, 1);
   assert(shader_va == 32768 && loonggpu_winsys_gpu_va(ws, shader_va) == shader_floor);
   loonggpu_winsys_va_free(ws, shader_va, 1);
   loonggpu_winsys_destroy(ws);

   ws = make_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 32768, 0);
   a = bind_bo(ws, bo, 0);
   b = bind_bo(ws, bo, 16384);
   uint64_t old = loonggpu_winsys_va_token(ws, a);
   struct loonggpu_resource_view a_view =
      {.va = a, .token = loonggpu_winsys_va_token(ws, a)};
   assert(loonggpu_winsys_bind_fixture(ws, bo, UINT64_MAX - 16383, a_view) == -EINVAL);
   assert(loonggpu_winsys_bind_fixture(ws, bo, 0, a_view) == -EINVAL);
   loonggpu_winsys_bo_destroy(ws, bo);
   drain_idle_retirement(ws);
   assert(maps == 2 && unmaps == 2 && waits == 4 && closes == 1 && !ws->vas);
   bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   assert(bind_bo(ws, bo, 0) == a);
   loonggpu_winsys_va_free_token(ws, a, 1, old);
   assert(unmaps == 2 && ws->vas && ws->vas->bo == bo);
   loonggpu_winsys_va_free_token(ws, a, 1, loonggpu_winsys_va_token(ws, a));
   drain_idle_retirement(ws);
   assert(unmaps == 3 && !ws->vas && closes == 1);
   loonggpu_winsys_bo_destroy(ws, bo);
   assert(closes == 2);
   loonggpu_winsys_destroy(ws);
}

static void failures(void)
{
   /* A rejected MAP preserves an unbound reservation that can be released. */
   struct loonggpu_winsys *ws = make_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t a = loonggpu_winsys_va_alloc(ws, 1);
   bind_error = -ENOMEM;
   assert(loonggpu_winsys_bind_fixture(
      ws, bo, 0, (struct loonggpu_resource_view) {
         .va = a, .token = loonggpu_winsys_va_token(ws, a)}) == -ENOMEM);
   assert(!ws->vas->bo && !loonggpu_winsys_error(ws));
   loonggpu_winsys_va_free(ws, a, 1);
   assert(loonggpu_winsys_va_alloc(ws, 1) == a);
   bind_error = 0;
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_winsys_destroy(ws);
   /* Both synchronous UNMAP rejection and published fence failure quarantine. */
   for (unsigned failure = 0; failure < 4; failure++) {
      ws = make_ws(); bo = loonggpu_winsys_bo_create(ws, 16384, 0);
      if (failure == 2) wait_error = -EIO;
      if (failure == 3) bind_error = -EIO;
      a = loonggpu_winsys_va_alloc(ws, 1);
      int ret = loonggpu_winsys_bind_fixture(
         ws, bo, 0, (struct loonggpu_resource_view) {
            .va = a, .token = loonggpu_winsys_va_token(ws, a)});
      assert(ret == (failure >= 2 ? -EIO : 0));
      if (failure == 0) bind_error = -ENOMEM;
      if (failure == 1) wait_error = -ETIMEDOUT;
      loonggpu_winsys_bo_destroy(ws, bo);
      drain_idle_retirement(ws);
      assert(ws->vas && ws->bos && !closes);
      if (failure >= 2) {
         assert(loonggpu_winsys_error(ws) == -EIO);
         assert(loonggpu_winsys_va_alloc(ws, 1) == UINT64_MAX);
         assert(loonggpu_winsys_exec_arrays(ws, 1, NULL, 0, NULL, 0, NULL, 0) < 0);
      } else {
         assert(!loonggpu_winsys_error(ws));
         uint64_t other = loonggpu_winsys_va_alloc(ws, 1);
         assert(other != a && other != UINT64_MAX);
      }
      loonggpu_winsys_destroy(ws);
   }
}

struct release_arg { struct loonggpu_winsys *ws; uint64_t addr; struct loonggpu_bo *bo; };
static void *release_thread(void *arg)
{
   struct release_arg *a = arg;
   if (a->bo) loonggpu_winsys_bo_destroy(a->ws, a->bo);
   else loonggpu_winsys_va_free(a->ws, a->addr, 1);
   return NULL;
}
static void completion_before_reuse(void)
{
   struct loonggpu_winsys *ws = make_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t a = bind_bo(ws, bo, 0);
   struct release_arg arg = {.ws = ws, .addr = a};
   pthread_t thread;
   pthread_mutex_lock(&gate); hold_wait = true; wait_entered = false;
   pthread_mutex_unlock(&gate);
   assert(!pthread_create(&thread, NULL, release_thread, &arg));
   pthread_mutex_lock(&gate);
   while (!wait_entered) pthread_cond_wait(&changed, &gate);
   pthread_mutex_unlock(&gate);
   /* The wait holds neither the allocator lock nor a reusable address. */
   assert(loonggpu_winsys_va_alloc(ws, 1) == a + 16384);
   assert(!closes);
   pthread_mutex_lock(&gate); hold_wait = false;
   pthread_cond_broadcast(&changed); pthread_mutex_unlock(&gate);
   assert(!pthread_join(thread, NULL));
   drain_idle_retirement(ws);
   assert(loonggpu_winsys_va_alloc(ws, 1) == a);
   loonggpu_winsys_bo_destroy(ws, bo);
   loonggpu_winsys_destroy(ws);
}
static void prime_alias(void)
{
   struct loonggpu_winsys *ws = make_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   import_id = bo->handle;
   struct loonggpu_bo *alias = loonggpu_winsys_bo_import(ws, 7, 16384);
   assert(alias == bo && bo->references == 2);
   assert(!loonggpu_winsys_bo_import(ws, 7, 32768));
   assert(bo->references == 2);
   bind_bo(ws, bo, 0);
   loonggpu_winsys_bo_destroy(ws, bo);
   assert(!closes && !unmaps && ws->bos == alias);
   loonggpu_winsys_bo_destroy(ws, alias);
   drain_idle_retirement(ws);
   assert(closes == 1 && unmaps == 1 && !ws->bos);
   loonggpu_winsys_destroy(ws);
}
/* Let the pending UNMAP finish only after PRIME returns the old handle.
 * A second lookup after GEM_CLOSE returns the handle of the new import. */
static int import_across_close(int fd, uint32_t *handle)
{
   assert(fd == 7);
   *handle = import_id + closes;
   pthread_mutex_lock(&gate);
   hold_wait = false;
   pthread_cond_broadcast(&changed);
   pthread_mutex_unlock(&gate);
   return 0;
}
static void no_resurrection(void)
{
   struct loonggpu_winsys *ws = make_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t a = bind_bo(ws, bo, 0);
   import_id = bo->handle;
   struct release_arg arg = {.ws = ws, .addr = a, .bo = bo};
   pthread_t thread;
   pthread_mutex_lock(&gate); hold_wait = true; wait_entered = false;
   pthread_mutex_unlock(&gate);
   assert(!pthread_create(&thread, NULL, release_thread, &arg));
   pthread_mutex_lock(&gate);
   while (!wait_entered) pthread_cond_wait(&changed, &gate);
   pthread_mutex_unlock(&gate);
   assert(!loonggpu_winsys_bo_import(ws, 7, 16384));
   assert(!closes);
   prime_import_hook = import_across_close;
   struct loonggpu_bo *alias = loonggpu_winsys_bo_import_memory(ws, 7, 16384);
   prime_import_hook = NULL;
   assert(alias && alias->handle == import_id + 1 && closes == 1);
   assert(!pthread_join(thread, NULL));
   loonggpu_winsys_bo_destroy(ws, alias);
   drain_idle_retirement(ws);
   assert(closes == 2 && !ws->bos && !ws->vas);
   loonggpu_winsys_destroy(ws);
}
static void native_capability(void)
{
   struct loonggpu_winsys *ws = make_ws();
   struct drm_loonggpu_sync out = {.handle = 43,
      .flags = DRM_LOONGGPU_SYNC_TIMELINE, .point = (1ull << 48) + 3};
   assert(loonggpu_winsys_exec_syncs(ws, 1, false, NULL, 0, NULL, 0, &out, 1) == -EOPNOTSUPP);
   assert(!native_execs);
   ws->info.features |= DRM_LOONGGPU_FEATURE_TIMELINE_SYNCS;
   assert(!loonggpu_winsys_exec_syncs(ws, 1, false, NULL, 0, NULL, 0, &out, 1));
   assert(native_execs == 1 && native_point == out.point);
   uint32_t binary = 43;
   assert(!loonggpu_winsys_exec_arrays(ws, 1, NULL, 0, NULL, 0, &binary, 1));
   assert(native_execs == 1); /* Binary arrays retain the legacy ABI. */
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   bind_bo(ws, bo, 0);
   loonggpu_winsys_bo_destroy(ws, bo);
   drain_idle_retirement(ws);
   assert(native_binds == 2 && maps == 1 && unmaps == 1);
   ws->error = -ENODEV;
   assert(loonggpu_winsys_exec_syncs(ws, 1, false, NULL, 0, NULL, 0, &out, 1) == -ENODEV);
   assert(native_execs == 1);
   loonggpu_winsys_destroy(ws);
}

/* Per-request VM_BIND flags are a capability gate, not a mode switch: the async
 * bit names a request only when the device query advertised it, on both sync
 * ABIs, and the MAP/UNMAP operation itself does not change. */
static void bind_request_flags(void)
{
   struct loonggpu_winsys *ws = make_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   unsigned binds = legacy_binds, native = native_binds;
   uint64_t a;

   /* Asynchronous admission is not advertised: every request is synchronous. */
   a = bind_bo(ws, bo, 0);
   assert(legacy_binds == binds + 1 && native_binds == native);
   assert(!last_bind_flags && maps == 1 && !unmaps);
   loonggpu_winsys_va_free_token(ws, a, 1, loonggpu_winsys_va_token(ws, a));
   drain_idle_retirement(ws);
   assert(legacy_binds == binds + 2 && !last_bind_flags && unmaps == 1);

   /* With the capability, MAP opts into async on both ABIs. Final UNMAP
    * requests synchronous admission even on the same winsys. */
   ws->info.features |= DRM_LOONGGPU_FEATURE_ASYNC_BIND;
   a = bind_bo(ws, bo, 0);
   assert(legacy_binds == binds + 3 && native_binds == native);
   assert(last_bind_flags == DRM_LOONGGPU_VM_BIND_ASYNC && maps == 2);
   loonggpu_winsys_va_free_token(ws, a, 1, loonggpu_winsys_va_token(ws, a));
   drain_idle_retirement(ws);
   assert(!last_bind_flags && unmaps == 2);

   /* The descriptor ABI keeps the request flag; the output stays a binary
    * descriptor because a retirement fence is a bare completion. */
   ws->info.features |= DRM_LOONGGPU_FEATURE_TIMELINE_SYNCS;
   a = bind_bo(ws, bo, 0);
   assert(native_binds == native + 1);
   assert(last_bind_flags == DRM_LOONGGPU_VM_BIND_ASYNC && maps == 3);
   loonggpu_winsys_va_free_token(ws, a, 1, loonggpu_winsys_va_token(ws, a));
   drain_idle_retirement(ws);
   assert(native_binds == native + 2 && !last_bind_flags && unmaps == 3);

   /* Dropping the capability drops the flag from the identical request. */
   ws->info.features &= ~DRM_LOONGGPU_FEATURE_ASYNC_BIND;
   a = bind_bo(ws, bo, 0);
   assert(native_binds == native + 3 && !last_bind_flags && maps == 4);
   loonggpu_winsys_bo_destroy(ws, bo);
   drain_idle_retirement(ws);
   assert(unmaps == 4);
   loonggpu_winsys_destroy(ws);
   puts("PASS: VM_BIND flags follow request intent and capability on both sync ABIs");
}

/* A dead-VM classification keeps the kernel's VM_QUERY snapshot: the reason and
 * the canonical operation id are what a caller reports, while the published
 * status stays the stable LOONGGPU_ERROR_VM_DEAD.  The record is diagnostics, so
 * it must never become sticky winsys state. */
static void vm_failure_snapshot(void)
{
   struct loonggpu_winsys *ws = make_ws();
   struct loonggpu_vm_failure failure;

   assert(!loonggpu_winsys_vm_failure(ws, &failure));
   assert(!loonggpu_winsys_vm_failure(ws, NULL));
   assert(!loonggpu_winsys_vm_failure(NULL, &failure));
   /* A live VM pays for the probe and records nothing. */
   assert(loonggpu_winsys_error_status(ws, -ECANCELED,
            LOONGGPU_ERROR_COMPLETION_CHANNEL) == -ECANCELED);
   assert(vm_queries == 1 && !loonggpu_winsys_vm_failure(ws, &failure));
   loonggpu_winsys_destroy(ws);

   /* DEAD/RETIRED: the snapshot names the reason and the operation id. */
   ws = make_ws();
   vm_query_state = DRM_LOONGGPU_VM_STATE_RETIRED;
   vm_query_reason = 2;
   vm_query_last_error = -EIO;
   vm_query_last_op_id = 0x1234;
   assert(loonggpu_winsys_error_status(ws, -ETIMEDOUT,
            LOONGGPU_ERROR_COMPLETION_CHANNEL) == LOONGGPU_ERROR_VM_DEAD);
   assert(loonggpu_winsys_vm_failure(ws, &failure));
   assert(!failure.query_error && failure.state == DRM_LOONGGPU_VM_STATE_RETIRED);
   assert(failure.reason == 2 && failure.last_error == -EIO &&
          failure.last_op_id == 0x1234);
   /* Not sticky: no device loss, so allocation still works on this VM. */
   assert(!loonggpu_winsys_error(ws));
   assert(loonggpu_winsys_va_alloc(ws, 1) != UINT64_MAX);
   /* A later classification keeps the first observation. */
   vm_query_last_op_id = 0x9999;
   assert(loonggpu_winsys_error_status(ws, -ENOENT,
            LOONGGPU_ERROR_ADMISSION_CHANNEL) == LOONGGPU_ERROR_VM_DEAD);
   assert(loonggpu_winsys_vm_failure(ws, &failure) && failure.last_op_id == 0x1234);
   loonggpu_winsys_destroy(ws);

   /* The VM id this winsys owns is gone: no snapshot, only the observation. */
   ws = make_ws();
   vm_query_error = -ENOENT;
   assert(loonggpu_winsys_error_status(ws, -ENOENT,
            LOONGGPU_ERROR_ADMISSION_CHANNEL) == LOONGGPU_ERROR_VM_DEAD);
   assert(loonggpu_winsys_vm_failure(ws, &failure));
   assert(failure.query_error == -ENOENT && !failure.state && !failure.reason &&
          !failure.last_error && !failure.last_op_id);
   loonggpu_winsys_destroy(ws);

   /* A kernel without VM_QUERY leaves the state unknown: cannot claim a dead
    * VM, so an -ENOENT admission error keeps its own meaning. */
   ws = make_ws();
   vm_query_error = -EINVAL;
   assert(loonggpu_winsys_error_status(ws, -ENOENT,
            LOONGGPU_ERROR_ADMISSION_CHANNEL) == -ENOENT);
   assert(!loonggpu_winsys_vm_failure(ws, &failure) && ws->vm_query_unsupported);
   loonggpu_winsys_destroy(ws);
   puts("PASS: VM_QUERY failure snapshot (reason/op id) is recorded for a dead VM and never sticky");
}

static struct loonggpu_resource_view view(struct loonggpu_winsys *ws, uint64_t addr)
{
   return (struct loonggpu_resource_view){
      .va = addr, .token = loonggpu_winsys_va_token(ws, addr)};
}

static void resource_owners(void)
{
   struct loonggpu_winsys *ws = make_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 32768, 0);
   uint64_t a = bind_bo(ws, bo, 0), b = bind_bo(ws, bo, 16384);
   struct loonggpu_resource_view keys[] = {view(ws, b), view(ws, a), view(ws, b)};
   struct loonggpu_resources *first, *second, *invalid;
   assert(!loonggpu_winsys_resources_acquire(ws, keys, 3, &first));
   assert(bo->resource_references == 2);
   assert(!loonggpu_winsys_resources_acquire(ws, keys + 1, 1, &second));
   assert(bo->resource_references == 3);
   loonggpu_winsys_va_free_token(ws, a, 1, keys[1].token);
   loonggpu_winsys_va_free_token(ws, b, 1, keys[0].token);
   assert(!unmaps && !closes && !loonggpu_winsys_error(ws));
   assert(loonggpu_winsys_resources_acquire(ws, keys, 3, &invalid) == -EINVAL && !invalid);
   import_id = bo->handle;
   loonggpu_winsys_bo_destroy(ws, bo);
   assert(!bo->references && bo->resource_references == 3);
   assert(!loonggpu_winsys_bo_import(ws, 7, 32768));
   struct loonggpu_bo *alias = loonggpu_winsys_bo_import_memory(ws, 7, 32768);
   assert(alias == bo && alias->references == 1 && !closes);
   loonggpu_winsys_bo_destroy(ws, alias);
   uint64_t c = loonggpu_winsys_va_alloc(ws, 16384);
   assert(c != a && c != b);
   loonggpu_winsys_resources_release(first);
   assert(unmaps == 1 && !closes && bo->resource_references == 1);
   assert(loonggpu_winsys_va_token(ws, a) == keys[1].token);
   assert(!loonggpu_winsys_va_token(ws, b));
   loonggpu_winsys_resources_release(second);
   assert(unmaps == 2 && closes == 1 && !ws->bos && !ws->resources);
   uint64_t reused = loonggpu_winsys_va_alloc(ws, 16384);
   assert(reused == a);
   loonggpu_winsys_va_free_token(ws, a, 1, keys[1].token);
   assert(loonggpu_winsys_va_token(ws, a) != keys[1].token);
   loonggpu_winsys_destroy(ws);
}

static void resource_admission_and_cancel(void)
{
   struct loonggpu_winsys *ws = make_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 32768, 0);
   uint64_t a = bind_bo(ws, bo, 0), b = bind_bo(ws, bo, 16384);
   struct loonggpu_resource_view keys[] = {view(ws, a), view(ws, b)};
   struct loonggpu_resources *set;
   keys[1].token++;
   assert(loonggpu_winsys_resources_acquire(ws, keys, 2, &set) == -EINVAL && !set);
   assert(!bo->resource_references && !ws->vas->references && !ws->resources);
   keys[1] = view(ws, b);
   bo->resource_references = UINT_MAX - 1;
   assert(loonggpu_winsys_resources_acquire(ws, keys, 2, &set) == -EOVERFLOW && !set);
   assert(bo->resource_references == UINT_MAX - 1 && !ws->vas->references);
   bo->resource_references = 0;
   assert(loonggpu_winsys_resources_acquire(ws, NULL, 1, &set) == -EINVAL);
   assert(!loonggpu_winsys_resources_acquire(ws, keys, 2, &set));
   loonggpu_winsys_resources_release(set); /* Pre-submit cancellation. */
   assert(!unmaps && !closes && !bo->resource_references && !ws->resources);
   assert(!loonggpu_winsys_resources_acquire(ws, NULL, 0, &set));
   loonggpu_winsys_resources_release(set);
   ws->vas->busy = true;
   assert(loonggpu_winsys_resources_acquire(ws, keys, 2, &set) == -EINVAL);
   ws->vas->busy = false;
   uint64_t unbound = loonggpu_winsys_va_alloc(ws, 1);
   struct loonggpu_resource_view empty = view(ws, unbound);
   assert(loonggpu_winsys_resources_acquire(ws, &empty, 1, &set) == -EINVAL);
   empty = keys[0]; empty.token = 0;
   assert(loonggpu_winsys_resources_acquire(ws, &empty, 1, &set) == -EINVAL);
   loonggpu_winsys_bo_destroy(ws, bo);
   drain_idle_retirement(ws);
   assert(unmaps == 2 && closes == 1);
   loonggpu_winsys_destroy(ws);
}

static void *release_resources_thread(void *set)
{
   loonggpu_winsys_resources_release(set);
   return NULL;
}

static void resource_retirement_race(void)
{
   struct loonggpu_winsys *ws = make_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t a = bind_bo(ws, bo, 0);
   struct loonggpu_resource_view key = view(ws, a);
   struct loonggpu_resources *set;
   assert(!loonggpu_winsys_resources_acquire(ws, &key, 1, &set));
   loonggpu_winsys_va_free_token(ws, a, 1, key.token);
   pthread_t thread;
   pthread_mutex_lock(&gate); hold_wait = true; wait_entered = false;
   pthread_mutex_unlock(&gate);
   assert(!pthread_create(&thread, NULL, release_resources_thread, set));
   pthread_mutex_lock(&gate);
   while (!wait_entered) pthread_cond_wait(&changed, &gate);
   pthread_mutex_unlock(&gate);
   assert(!closes && bo->references == 1 && !bo->resource_references);
   /* Last user disappears while the resource retirement owns an UNMAP. */
   loonggpu_winsys_bo_destroy(ws, bo);
   assert(!closes && !bo->references && ws->vas->busy);
   assert(loonggpu_winsys_va_alloc(ws, 16384) != a); /* Metadata lock is free. */
   pthread_mutex_lock(&gate); hold_wait = false;
   pthread_cond_broadcast(&changed); pthread_mutex_unlock(&gate);
   assert(!pthread_join(thread, NULL));
   assert(closes == 1 && unmaps == 1 && !ws->bos && !ws->resources);
   assert(!loonggpu_winsys_error(ws));
   loonggpu_winsys_destroy(ws);
}

static void resource_retirement_error(void)
{
   struct loonggpu_winsys *ws = make_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   uint64_t a = bind_bo(ws, bo, 0);
   struct loonggpu_resource_view key = view(ws, a);
   struct loonggpu_resources *set;
   assert(!loonggpu_winsys_resources_acquire(ws, &key, 1, &set));
   loonggpu_winsys_bo_destroy(ws, bo);
   wait_error = -EIO;
   loonggpu_winsys_resources_release(set);
   assert(!closes && ws->bos == bo && ws->vas && !ws->resources);
   assert(loonggpu_winsys_error(ws) == -EIO);
   assert(loonggpu_winsys_resources_acquire(ws, &key, 1, &set) == -EIO && !set);
   loonggpu_winsys_destroy(ws);
   assert(closes == 1);
}

static void resource_teardown(void)
{
   struct loonggpu_winsys *ws = make_ws();
   struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 16384, 0);
   struct loonggpu_resource_view key = view(ws, bind_bo(ws, bo, 0));
   struct loonggpu_resources *set;
   assert(!loonggpu_winsys_resources_acquire(ws, &key, 1, &set));
   loonggpu_winsys_bo_destroy(ws, bo);
   assert(!closes && ws->resources == set);
   loonggpu_winsys_destroy(ws); /* All consumers stopped; kernel owns VM close. */
   assert(closes == 1 && !unmaps);
}
static void creation_errors(void)
{
   int fd = open("/dev/null", O_RDWR | O_CLOEXEC);
   assert(fd >= 0);
   const int errors[] = {-ENOSPC, -ENOMEM, -ENODEV, -EBUSY, -EIO};
   unsigned creates = vm_creates, destroys = vm_destroys;
   for (unsigned i = 0; i < sizeof(errors) / sizeof(errors[0]); i++) {
      for (unsigned stage = 0; stage < 2; stage++) {
         query_error = stage == 0 ? errors[i] : 0;
         vm_create_error = stage == 1 ? errors[i] : 0;
         errno = EDOM;
         assert(!loonggpu_winsys_create(fd));
         assert(errno == -errors[i]);
         assert(fcntl(fd, F_GETFD) >= 0);
         assert(vm_creates == creates && vm_destroys == destroys);
      }
   }
   query_error = vm_create_error = 0;
   const uint64_t required = query_features;
   for (unsigned i = 0; i < 5; i++) {
      query_family = i == 0 ? UINT64_MAX : DRM_LOONGGPU_FAMILY_LG200;
      query_va_bits = i == 1 ? 48 : 40;
      query_page_size = i == 2 ? 4096 : 16384;
      query_features = i == 3 ? DRM_LOONGGPU_FEATURE_VM_BIND :
                       i == 4 ? DRM_LOONGGPU_FEATURE_TIMELINE_SYNCS : required;
      assert(!loonggpu_winsys_create(fd) && errno == EOPNOTSUPP);
      assert(vm_creates == creates && vm_destroys == destroys);
   }
   query_features = required;

   const struct loonggpu_drm_info target = {
      .has_target = true, .chip_id = DRM_LOONGGPU_CHIP_LG200,
      .core_gen = DRM_LOONGGPU_CORE_LG200,
      .command_abi = DRM_LOONGGPU_COMMAND_ABI_LG200_V1,
      .shader_abi = DRM_LOONGGPU_SHADER_ABI_LG200_V1,
   };
   /* Change just one target selector at a time. No incompatible profile
    * may create a VM, even with a matching family and resource limits. */
   for (unsigned i = 0; i < 5; i++) {
      query_target = target;
      switch (i) {
      case 0: query_target.chip_id = 0x211; break;
      case 1: query_target.chip_id = UINT64_MAX; break;
      case 2: query_target.core_gen++; break;
      case 3: query_target.command_abi++; break;
      case 4: query_target.shader_abi++; break;
      }
      assert(!loonggpu_winsys_create(fd) && errno == EOPNOTSUPP);
      assert(vm_creates == creates && vm_destroys == destroys);
   }
   query_target = target;
   struct loonggpu_winsys *ws = loonggpu_winsys_create(fd);
   assert(ws);
   loonggpu_winsys_destroy(ws);
   assert(vm_creates == creates + 1 && vm_destroys == destroys + 1);
   query_target = (struct loonggpu_drm_info){0};
   close(fd);
   errno = EDOM;
   assert(!loonggpu_winsys_create(-1) && errno == EBADF);
   puts("PASS: query/VM admission errors survive cleanup; caller FD stays owned");
}

static void shared_replay_devices(void)
{
   int fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   assert(fd >= 0);
   unsigned creates = vm_creates, destroys = vm_destroys;
   struct loonggpu_winsys *ordinary = loonggpu_winsys_acquire_shared(fd, false);
   struct loonggpu_winsys *first = loonggpu_winsys_acquire_shared(fd, true);
   struct loonggpu_winsys *second = loonggpu_winsys_acquire_shared(fd, true);
   assert(ordinary && first == ordinary && second && first != second);
   vm_create_error = -ENOSPC;
   assert(!loonggpu_winsys_acquire_shared(fd, true) && errno == ENOSPC);
   struct loonggpu_winsys *extra = loonggpu_winsys_acquire_shared(fd, false);
   assert(extra == first || extra == second);
   loonggpu_winsys_release_shared(extra, false);
   loonggpu_winsys_release_shared(first, true);
   first = loonggpu_winsys_acquire_shared(fd, true);
   assert(first == ordinary);
   loonggpu_winsys_release_shared(ordinary, false);
   loonggpu_winsys_release_shared(second, true);
   loonggpu_winsys_release_shared(first, true);
   assert(vm_creates == creates + 2 && vm_destroys == destroys + 2);
   vm_create_error = 0;
   close(fd);
}

/* The three UUIDs the device reports must be stable across calls (applications
 * keep pipeline caches under them), distinct per label, and dependent on the
 * device rather than on the process. */
static void uuid_identity(void)
{
   struct loonggpu_drm_info info = {
      .num_cu = 2, .gpu_page_size = 16384, .max_queues = 8,
   };
   struct loonggpu_drm_info other = info;
   uint8_t device[16], device_again[16], driver[16], cache[16], wider[16];

   loonggpu_winsys_uuid(device, "loonggpu-device", &info);
   loonggpu_winsys_uuid(device_again, "loonggpu-device", &info);
   loonggpu_winsys_uuid(driver, "loonggpu-driver", &info);
   loonggpu_winsys_uuid(cache, "loonggpu-pipeline-cache", &info);
   assert(!memcmp(device, device_again, sizeof(device)));
   assert(memcmp(device, driver, sizeof(device)));
   assert(memcmp(device, cache, sizeof(device)));
   assert(memcmp(driver, cache, sizeof(device)));
   bool nonzero = false;
   for (unsigned i = 0; i < sizeof(device); i++)
      nonzero |= device[i] != 0;
   assert(nonzero);

   other.max_queues++;
   loonggpu_winsys_uuid(wider, "loonggpu-device", &other);
   assert(!memcmp(device, wider, sizeof(device)));
   other.pci_location++;
   loonggpu_winsys_uuid(wider, "loonggpu-pipeline-cache", &other);
   assert(!memcmp(cache, wider, sizeof(cache)));
   loonggpu_winsys_uuid(wider, "loonggpu-device", &other);
   assert(memcmp(device, wider, sizeof(device)));
   other = info;
   other.has_target = true;
   loonggpu_winsys_uuid(wider, "loonggpu-pipeline-cache", &other);
   assert(!memcmp(cache, wider, sizeof(cache)));
   uint64_t *selectors[] = {
      &other.core_gen, &other.command_abi, &other.shader_abi, &other.chip_id,
   };
   for (unsigned i = 0; i < sizeof(selectors) / sizeof(selectors[0]); i++) {
      other = info;
      (*selectors[i])++;
      loonggpu_winsys_uuid(wider, "loonggpu-pipeline-cache", &other);
      assert(memcmp(cache, wider, sizeof(cache)));
   }
   loonggpu_winsys_uuid(wider, "loonggpu-driver", &other);
   assert(!memcmp(driver, wider, sizeof(driver)));
   loonggpu_winsys_uuid(wider, "loonggpu-device", &other);
   assert(memcmp(device, wider, sizeof(device)));
   puts("PASS: device/driver UUIDs are stable, label-separated and device-dependent");
}

int main(void)
{
   alarm(15);
   unsetenv("LOONGVK_VA_OFFSET");
   uuid_identity();
   creation_errors();
   shared_replay_devices();
   allocation_intervals();
   allocation_and_views(); failures(); vm_failure_snapshot(); completion_before_reuse();
   prime_alias(); no_resurrection(); native_capability(); bind_request_flags();
   resource_owners(); resource_admission_and_cancel(); resource_retirement_race(); resource_retirement_error();
   resource_teardown();
   puts("PASS: VA/BO ownership, checked retirement, resource snapshots, PRIME and quarantine");
   return 0;
}
