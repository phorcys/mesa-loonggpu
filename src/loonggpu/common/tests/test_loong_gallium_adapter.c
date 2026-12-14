/* SPDX-License-Identifier: MIT */
/* Actual adapter + common resource/submit services. Model only the DRM edge. */
#define LOONGGPU_TEST_WITH_HAZARD
int submit_fixture_main(void);
#include "test_loonggpu_submit.c"
#include "../../../gallium/winsys/loong/drm/loong_drm_winsys.c"
#include "../loong_cmd.h"

static uint64_t captured_ib;
static void inspect_ib(const struct drm_loonggpu_exec_ib *ibs, uint32_t count)
{
   assert(count == 1 && ibs[0].size_dw == 16 && !ibs[0].flags);
   captured_ib = ibs[0].addr;
}
static struct loong_winsys *make_adapter_at(uint64_t base)
{
   registration_error = admission_error = 0;
   inline_complete = false;
   bind_accepted_hook = NULL;
   query_features = DRM_LOONGGPU_FEATURE_TIMELINE_SYNCS | DRM_LOONGGPU_FEATURE_VM_BIND;
   query_gpu_base = base;
   int fd = open("/dev/null", O_RDONLY);
   assert(fd >= 0);
   struct loong_winsys *ws = loong_drm_winsys_create(fd);
   close(fd);
   assert(ws && ws->get_info(ws)->min_alignment == 16384);
   return ws;
}
static struct loong_winsys *make_adapter(void)
{ return make_adapter_at(0x4000000); }
static void bind_completed(uint32_t sync) { signal_job(sync, 1, 0); }
static void create_pair(struct loong_winsys *ws, struct loong_bo **bo,
                         struct loong_va **va, uint64_t *gpu)
{
   assert(!ws->bo_create(ws, 2 * 16384, 4096, LOONG_BO_DOMAIN_GTT, LOONG_BO_CPU_ACCESS, bo));
   assert(!ws->va_alloc(ws, 2 * 16384, 16384, va, gpu));
   bind_accepted_hook = bind_completed;
   assert(!ws->bo_va_map(*bo, 0, 2 * 16384, *va,
                          LOONG_VA_READ | LOONG_VA_WRITE | LOONG_VA_EXECUTE));
}
static void basic_lifetime(bool fail)
{
   struct loong_winsys *ws = make_adapter();
   struct loong_drm_winsys *a = drm_ws(ws);
   struct loong_cs_context *ctx;
   struct loong_bo *bo;
   struct loong_va *va;
   uint64_t gpu;
   assert(!ws->cs_context_create(ws, &ctx));
   create_pair(ws, &bo, &va, &gpu);
   struct loong_bo_list *list;
   assert(!ws->bo_list_create(ws, 1, &bo, NULL, &list));
   uint32_t handle = bo->common->handle;
   uint64_t client = va->client, token = va->token;
   struct loong_submit_receipt receipt;
   struct loong_cs_submit submit = {.receipt = &receipt, .ib_address = gpu + 16384,
      .ib_size = 64, .resources = list};
   struct loong_fence *f;
   exec_ib_capture_hook = inspect_ib;
   assert(!ws->cs_submit(ctx, &submit, &f));
   exec_ib_capture_hook = NULL;
   assert(receipt.acceptance == LOONG_SUBMIT_ACCEPTED && !receipt.error);
   assert(captured_ib == client + 16384 && captured_ib != submit.ib_address);
   assert(f->job->resources->count == 1 &&
          f->job->resources->views[0].key.va == client &&
          f->job->resources->views[0].key.token == token);
   struct loong_result result;
   assert(!ws->fence_query(f, 0, &result) && result.state == LOONG_RESULT_PENDING);
   assert(!ws->bo_list_destroy(list));
   assert(!ws->va_free(va));
   ws->bo_destroy(bo);
   /* Caller wrappers are gone, but accepted work still owns common backing. */
   assert(a->common->bos && a->common->bos->handle == handle);
   assert(loonggpu_winsys_va_token(a->common, client) == token);
   signal_job(f->job->done, fail ? -EIO : 1, 0);
   assert(!ws->fence_query(f, 2000000000, &result));
   assert(result.state == (fail ? LOONG_RESULT_FAILED : LOONG_RESULT_SUCCESS));
   assert(result.reclaim_safe == !fail && result.error == (fail ? -EIO : 0));
   if (fail) assert(a->common->bos && loonggpu_winsys_va_token(a->common, client) == token);
   ws->fence_reference(&f, NULL);
   assert(!ws->cs_context_destroy(ctx));
   ws->destroy(ws);
}
static void reject_and_alias(void)
{
   struct loong_winsys *ws = make_adapter();
   struct loong_cs_context *ctx;
   struct loong_bo *bo;
   struct loong_va *va;
   uint64_t gpu;
   assert(!ws->cs_context_create(ws, &ctx));
   create_pair(ws, &bo, &va, &gpu);
   struct loong_bo_list *list;
   assert(!ws->bo_list_create(ws, 1, &bo, NULL, &list));
   struct loong_cs_submit s = {.ib_address = gpu, .ib_size = 64, .resources = list};
   struct loong_fence *f = NULL;
   unsigned before = exec_calls;
   s.ib_address++;
   assert(ws->cs_submit(ctx, &s, &f) == -EINVAL && !f && exec_calls == before);
   s.ib_address = gpu; s.ib_size = 65536;
   assert(ws->cs_submit(ctx, &s, &f) == -EINVAL && !f && exec_calls == before);
   s.ib_size = 64; s.ip_type = LOONG_CS_IP_DMA;
   assert(ws->cs_submit(ctx, &s, &f) == -EOPNOTSUPP && !f && exec_calls == before);
   s.ip_type = LOONG_CS_IP_GFX;
   struct loong_bo *bad[] = {bo, NULL};
   assert(ws->bo_list_update(list, 2, bad, NULL) == -EINVAL && list->count == 1 && list->bos[0] == bo);
   admission_error = -ENOMEM;
   assert(ws->cs_submit(ctx, &s, &f) == -ENOMEM && !f);
   admission_error = 0;
   inline_complete = true;
   assert(!ws->cs_submit(ctx, &s, &f));
   struct loong_result r;
   assert(!ws->fence_query(f, 2000000000, &r) && r.reclaim_safe);
   ws->fence_reference(&f, NULL);
   /* Imports use the common canonical BO, not a second GEM owner. */
   import_id = bo->common->handle;
   struct loong_bo *alias;
   uint64_t size;
   /* Real fstat metadata, modeled PRIME: this memfd is not a real dma-buf.
    * Kernel FD-type admission is deliberately outside this host fixture. */
   int import_fd = memfd_create("gallium-import-size", MFD_CLOEXEC);
   assert(import_fd >= 0 && !ftruncate(import_fd, 32768));
   assert(lseek(import_fd, 17, SEEK_SET) == 17);
   assert(!ws->bo_import(ws, LOONG_BO_HANDLE_FD, import_fd, 0, &alias, &size));
   assert(alias == bo && size == 32768 && ws->bo_get_id(alias) == ws->bo_get_id(bo));
   assert(lseek(import_fd, 0, SEEK_CUR) == 17);
   struct loong_bo *second = NULL;
   assert(!ws->bo_import(ws, LOONG_BO_HANDLE_FD, import_fd, 1, &second, &size));
   assert(second == bo && size == 32768); /* size hint is not object size */
   ws->bo_destroy(second);
   assert(!ftruncate(import_fd, 16384));
   assert(ws->bo_import(ws, LOONG_BO_HANDLE_FD, import_fd, 32768, &second, &size) == -EINVAL);
   assert(!second && !size && bo->common->size == 32768);
   assert(!ftruncate(import_fd, 0));
   assert(ws->bo_import(ws, LOONG_BO_HANDLE_FD, import_fd, 32768, &second, &size) == -EINVAL);
   assert(!second && !size);
   close(import_fd);
   assert(ws->bo_import(ws, LOONG_BO_HANDLE_FD, UINT32_MAX, 32768, &second, &size) == -EBADF);
   assert(!second && !size);
   assert(ws->bo_import(ws, LOONG_BO_HANDLE_KMS, import_id, 0, &second, &size) == -EINVAL);
   assert(!second && !size);
   before = exec_calls;
   assert(ws->cs_submit(ctx, &s, &f) == -EOPNOTSUPP && !f && exec_calls == before);
   struct loong_cpu_lease *lease = NULL;
   assert(ws->bo_cpu_access_begin(bo, 0, 16384, LOONG_CPU_READ, 0, &lease) == -EOPNOTSUPP && !lease);
   ws->bo_destroy(alias);
   assert(!ws->bo_list_destroy(list));
   assert(!ws->va_free(va)); ws->bo_destroy(bo);
   assert(!ws->cs_context_destroy(ctx)); ws->destroy(ws);
   inline_complete = false;
}
/* Model the two FD conversions, leaving snapshot ownership to the adapter. */
static uint32_t exported_snapshot;
int drmSyncobjExportSyncFile(int fd, uint32_t handle, int *out)
{
   assert(syncs[handle].alive);
   *out = dup(fd);
   return *out < 0 ? -1 : 0;
}
int drmSyncobjImportSyncFile(int fd, uint32_t handle, int file)
{
   assert(syncs[handle].alive && file >= 0);
   exported_snapshot = handle;
   return 0;
}
int drmSyncobjHandleToFD(int fd, uint32_t handle, int *out)
{
   assert(handle == exported_snapshot && syncs[handle].alive);
   *out = dup(fd);
   return *out < 0 ? -1 : 0;
}
static void external_completion(void)
{
   struct loong_winsys *ws = make_adapter();
   struct loong_fence *f = new_fence(drm_ws(ws), false);
   assert(f);
   struct loong_result r;
   assert(!ws->fence_query(f, 0, &r) && r.state == LOONG_RESULT_PENDING);
   pthread_mutex_lock(&sync_lock);
   syncs[f->sync].payload = 1;
   pthread_mutex_unlock(&sync_lock);
   assert(!ws->fence_query(f, 0, &r) && r.state == LOONG_RESULT_EXTERNAL_DONE && !r.reclaim_safe);
   int exported;
   assert(!ws->fence_export_fd(f, LOONG_FENCE_FD_SYNCOBJ, &exported));
   assert(exported >= 0 && exported_snapshot && exported_snapshot != f->sync);
   assert(!syncs[exported_snapshot].alive && !atomic_load(&drm_ws(ws)->spare_output));
   struct loong_fence *next = new_fence(drm_ws(ws), true);
   assert(next && next->sync != exported_snapshot);
   ws->fence_reference(&next, NULL);
   close(exported);
   pthread_mutex_lock(&sync_lock);
   syncs[f->sync].payload = -ETIME;
   pthread_mutex_unlock(&sync_lock);
   assert(!ws->fence_query(f, 0, &r) && r.state == LOONG_RESULT_FAILED && r.error == -ETIME && !r.reclaim_safe);
   ws->fence_reference(&f, NULL); ws->destroy(ws);
}
static uint32_t pending_unmap;
static void remember_unmap(uint32_t done) { pending_unmap = done; }
static void unmap_lifetime(bool fail)
{
   struct loong_winsys *ws = make_adapter();
   struct loong_drm_winsys *a = drm_ws(ws);
   struct loong_bo *bo;
   struct loong_va *va;
   uint64_t gpu;
   create_pair(ws, &bo, &va, &gpu);
   /* Signalling MAP in the mock does not retire its resource references.
    * Isolate UNMAP before asserting which job owns this BO and VA. */
   int64_t ns = loonggpu_drm_timeout_to_abs(2000000000);
   struct timespec deadline = {.tv_sec = ns / 1000000000, .tv_nsec = ns % 1000000000};
   pthread_mutex_lock(&a->common->lock);
   while (bo->common->resource_references)
      assert(!pthread_cond_timedwait(&a->common->changed, &a->common->lock, &deadline));
   pthread_mutex_unlock(&a->common->lock);
   unsigned refs = bo->references;
   uint64_t client = va->client, token = va->token;
   assert(ws->bo_va_unmap(bo, 16384, 32768, va) == -EINVAL);
   bind_error = -ENOMEM;
   assert(ws->bo_va_unmap(bo, 0, 32768, va) == -ENOSPC);
   assert(va->bo == bo && bo->references == refs && va->access);
   bind_error = 0;
   pending_unmap = 0;
   bind_accepted_hook = remember_unmap;
   assert(!ws->bo_va_unmap(bo, 0, 32768, va));
   assert(pending_unmap && captured_ops[0].op == DRM_LOONGGPU_VM_BIND_OP_UNMAP);
   pthread_mutex_lock(&a->common->submit->lock);
   struct loonggpu_job *job = a->common->submit->pending;
   while (job && job->done != pending_unmap) job = job->next;
   assert(job);
   atomic_fetch_add_explicit(&job->references, 1, memory_order_relaxed);
   pthread_mutex_unlock(&a->common->submit->lock);
   assert(!va->bo && !va->access && bo->references == refs - 1);
   assert(ws->bo_va_unmap(bo, 0, 32768, va) == -EINVAL);
   assert(!ws->va_free(va));
   ws->bo_destroy(bo);
   assert(a->common->bos && loonggpu_winsys_va_token(a->common, client) == token);
   signal_job(pending_unmap, fail ? -EIO : 1, 0);
   int status;
   assert(!loonggpu_job_wait_retired(job, 2000000000, &status));
   assert(status == (fail ? -EIO : 0));
   loonggpu_job_destroy(job);
   if (fail) {
      assert(a->common->error == -EIO && a->common->bos);
      assert(loonggpu_winsys_va_token(a->common, client) == token);
   } else {
      await_destroy(pending_unmap);
      drain_idle_retirement(a->common);
      assert(!a->common->bos && !a->common->vas);
   }
   bind_accepted_hook = NULL;
   ws->destroy(ws);
}
static int cpu_mapping(uint64_t size, int prot, void **out)
{
   *out = mmap(NULL, size, prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
   return *out == MAP_FAILED ? -errno : 0;
}
static void cpu_and_failures(void)
{
   struct loong_winsys *ws = make_adapter();
   struct loong_drm_winsys *a = drm_ws(ws);
   struct loong_bo *bo;
   assert(ws->bo_create(ws, UINT64_MAX, 4096, LOONG_BO_DOMAIN_GTT,
                         LOONG_BO_CPU_ACCESS, &bo) == -EOVERFLOW && !bo);
   assert(!ws->bo_create(ws, 1, 4096, LOONG_BO_DOMAIN_GTT, LOONG_BO_CPU_ACCESS, &bo));
   assert(ws->bo_get_size(bo) == 16384);
   void *map;
   gem_mmap_hook = cpu_mapping;
   assert(!ws->bo_map(bo, &map));
   struct loong_cpu_lease *lease;
   assert(!ws->bo_cpu_access_begin(bo, 0, 16384, LOONG_CPU_WRITE, 0, &lease));
   memset(map, 0xa5, 16384);
   ws->bo_destroy(bo);
   assert(a->common->bos && ((unsigned char *)map)[16383] == 0xa5);
   assert(!ws->bo_cpu_access_end(lease));
   drain_idle_retirement(a->common);
   assert(!a->common->bos);
   gem_mmap_hook = NULL;
   struct loong_va *va;
   assert(ws->va_alloc_fixed(ws, 16384, 16384, query_gpu_base - 16384, &va) == -EINVAL);
   assert(!ws->va_alloc_fixed(ws, 16384, 16384, query_gpu_base + 0x10000, &va));
   assert(va->client == 0x10000);
   assert(!ws->va_free(va));
   ws->destroy(ws);
}
static void vm_scoped_addresses(void)
{
   struct loong_winsys *ws[3] = {make_adapter_at(0), make_adapter_at(0),
                                make_adapter_at(UINT64_C(0x100000000))};
   struct loong_bo *bo[3];
   struct loong_va *va[3];
   uint64_t gpu[3];
   for (unsigned i = 0; i < 3; ++i) {
      assert(!loong_address_contains(ws[i]->address_space, 0x4000000, 1));
      create_pair(ws[i], &bo[i], &va[i], &gpu[i]);
      assert(loong_address_contains(ws[i]->address_space, gpu[i], 32768));
      assert(loong_address_contains(ws[i]->address_space, gpu[i] + 32767, 1));
      assert(!loong_address_contains(ws[i]->address_space, gpu[i] - 1, 1));
      assert(!loong_address_contains(ws[i]->address_space, gpu[i] + 32767, 2));
      assert(!loong_address_contains(ws[i]->address_space, UINT64_MAX, 2));
      assert(!loong_address_contains(ws[i]->address_space, gpu[i], 0));
   }
   assert(gpu[0] == gpu[1] && gpu[0] < UINT64_C(0x100000000) && gpu[2] > gpu[0]);
   /* Membership is not address-presence policy: the fixed allocator can own
    * zero in this host model. No zero-address GPU command is executed. */
   struct loong_va *zero;
   assert(!loong_address_contains(ws[0]->address_space, 0, 1));
   assert(!ws[0]->va_alloc_fixed(ws[0], 16384, 16384, 0, &zero));
   assert(!ws[0]->bo_va_map(bo[0], 0, 16384, zero, LOONG_VA_READ));
   assert(loong_address_contains(ws[0]->address_space, 0, 16384));
   assert(!loong_address_contains(ws[1]->address_space, 0, 1));
   assert(!ws[0]->bo_va_unmap(bo[0], 0, 16384, zero));
   assert(!ws[0]->va_free(zero));
   assert(!loong_address_contains(ws[0]->address_space, 0, 1));
   assert(!loong_address_contains(ws[2]->address_space, gpu[0], 1));
   assert(!loong_address_contains(ws[0]->address_space, gpu[2], 1));
   struct loong_cmd_draw_state state;
   loong_cmd_draw_state_init(&state);
   state.words[0x18c] = gpu[0]; state.words[0x18d] = gpu[0] >> 32;
   assert(!loong_cmd_audit_addresses(&state, ws[0]->address_space));
   assert(loong_cmd_audit_addresses(&state, ws[2]->address_space) == 1);
   assert(!ws[0]->bo_va_unmap(bo[0], 0, 32768, va[0]));
   assert(!loong_address_contains(ws[0]->address_space, gpu[0], 1));
   assert(loong_address_contains(ws[1]->address_space, gpu[0], 1));
   assert(loong_cmd_audit_addresses(&state, ws[0]->address_space) == 1);
   assert(!loong_cmd_audit_addresses(&state, ws[1]->address_space));
   assert(!ws[0]->va_free(va[0])); ws[0]->bo_destroy(bo[0]); ws[0]->destroy(ws[0]);
   /* Destroying one VM cannot erase a second VM's same numeric address. */
   assert(!loong_cmd_audit_addresses(&state, ws[1]->address_space));
   for (unsigned i = 1; i < 3; ++i) {
      assert(!ws[i]->va_free(va[i])); ws[i]->bo_destroy(bo[i]); ws[i]->destroy(ws[i]);
   }
}
int main(void)
{
   alarm(30); unsetenv("LOONGVK_VA_OFFSET");
   basic_lifetime(false); basic_lifetime(true);
   reject_and_alias(); external_completion(); cpu_and_failures();
   unmap_lifetime(false); unmap_lifetime(true); vm_scoped_addresses();
   for (uint32_t i = 1001; i <= next_sync; ++i) assert(!syncs[i].alive);
   puts("PASS: Gallium adapter uses common capture, client VA, retirement, import and error contracts");
   return 0;
}
