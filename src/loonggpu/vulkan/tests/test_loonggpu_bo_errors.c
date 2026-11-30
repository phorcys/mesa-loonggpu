/* SPDX-License-Identifier: MIT */
/* Actual common/vkcore/ICD allocation paths; modeled GEM and MAP admission. */
#include <stdlib.h>
static void *allocation_calloc(size_t count, size_t size);
#define LOONGGPU_TEST_WINSYS_CALLOC allocation_calloc
#define LOONGGPU_TEST_CPU_ACCESS
#include "test_loonggpu_memory_fd.c"

static size_t fail_size;
static unsigned allocations_failed;
static void *allocation_calloc(size_t count, size_t size)
{
   if (count == 1 && size == fail_size) {
      fail_size = 0; allocations_failed++; return NULL;
   }
   return calloc(count, size);
}

/* Fail before the backend MAP: actual local allocations and host syncobj
 * setup. This helper is also used for both descriptor storage positions and
 * Buffer/Image binding, so every Vulkan consumer sees the same contract. */
static void fail_bind_preparation(unsigned stage)
{
   switch (stage) {
   case 0: fail_size = sizeof(struct loonggpu_job); break;
   case 1: fail_size = sizeof(struct drm_loonggpu_vm_bind_op); break;
   case 2: fail_size = sizeof(struct loonggpu_completion); break;
   case 3: fail_size = sizeof(struct loonggpu_resources) +
                      sizeof(((struct loonggpu_resources *)0)->views[0]); break;
   case 4: sync_create_fail_handle = next_sync + 1; break;
   case 5: registration_error = -ENOMEM; break;
   default: assert(!"invalid preparation stage");
   }
}
static void clear_bind_preparation_failure(void)
{
   assert(!fail_size);
   sync_create_fail_handle = 0;
   registration_error = 0;
}

static void existing_loss(void)
{
   unsigned before = fd_count(); struct runtime_fixture f; memory_init(&f);
   loonggpu_winsys_set_error(f.core.ws, -EIO);
   assert(loonggpu_vk_memory_result(&f.core,-ENOMEM,VK_ERROR_OUT_OF_HOST_MEMORY) == VK_ERROR_DEVICE_LOST);
   struct loonggpu_vk_bo *bo = NULL;
   VkResult result = loonggpu_vk_bo_create(&f.core, 16384, 0, &bo);
   printf("existing loss: result=%d BO=%p created=%u\n", result, (void *)bo, created);
   assert(result == VK_ERROR_DEVICE_LOST && !bo && !created);
   memory_finish(&f, before);
}
static void allocation_stage(unsigned stage, int error)
{
   unsigned before = fd_count(); struct runtime_fixture f; memory_init(&f);
   struct loonggpu_winsys *ws = f.core.ws;
   struct loonggpu_vk_bo *bo = (void *)(uintptr_t)1;
   uint64_t original_size = ws->va_size;
   VkResult expected = VK_ERROR_DEVICE_LOST;
   if (stage == 0) { fail_size = sizeof(struct loonggpu_bo); expected = VK_ERROR_OUT_OF_HOST_MEMORY; }
   if (stage == 1) { fail_size = sizeof(struct loonggpu_va); expected = VK_ERROR_OUT_OF_HOST_MEMORY; }
   if (stage == 2) { create_error = error; if (error == ENOMEM || error == ENOSPC) expected = VK_ERROR_OUT_OF_DEVICE_MEMORY; }
   if (stage == 3) { ws->va_size = ws->va_start; expected = VK_ERROR_OUT_OF_DEVICE_MEMORY; }
   if (stage == 4) bind_error = -error;
   if (stage == 5) map_error = error;
   if (stage == 6) ws->next_va_token = UINT64_MAX;
   if (stage >= 7) {
      fail_bind_preparation(stage - 7);
      expected = VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   if (stage == 4 && (error == ENOMEM || error == ENOSPC)) expected = VK_ERROR_OUT_OF_DEVICE_MEMORY;
   if (stage == 5 && error == ENOMEM) expected = VK_ERROR_OUT_OF_HOST_MEMORY;
   /* The boundary separates an admission/operation error from device loss:
    * only EIO/ENODEV are device-level, so a single timeout or validation
    * errno must not become VK_ERROR_DEVICE_LOST or sticky state. */
   bool device_loss = expected == VK_ERROR_DEVICE_LOST &&
                      (error == EIO || error == ENODEV);
   if (expected == VK_ERROR_DEVICE_LOST && !device_loss)
      expected = VK_ERROR_UNKNOWN;
   errno = ERANGE; /* a stale thread errno must never choose the Vulkan result */
   uint32_t old_sync = next_sync;
   unsigned old_binds = native_binds;
   VkResult result = loonggpu_vk_bo_create(&f.core, 16384, 0, &bo);
   printf("stage=%u error=%d result=%d expected=%d created=%u closed=%u\n",stage,error,result,expected,created,closed);
   assert(result == expected && !bo && !fail_size);
   assert(!!loonggpu_winsys_error(ws) == device_loss);
   if (stage >= 7) {
      assert(native_binds == old_binds && !ws->resources && !ws->vas && !ws->bos);
      clear_bind_preparation_failure();
   }
   if (stage == 5) {
      /* MAP was accepted before mmap failed: the pending owner still pins BO
       * and VA even though the frontend returned no object. */
      assert(next_sync == old_sync + 1 && ws->bos && ws->vas && ws->resources);
      assert(!closed && !ws->bos->references && ws->bos->resource_references);
      if (!device_loss) {
         signal_job(next_sync, 1, 0); await_destroy(next_sync);
         drain_idle_retirement(ws);
         assert(!ws->bos && !ws->vas && closed == created);
      }
   }
   create_error = map_error = bind_error = 0; ws->va_size = original_size;
   if (stage == 6) ws->next_va_token = 0; /* retry the recovery allocation */
   if (!device_loss) {
      assert(loonggpu_vk_bo_create(&f.core, 16384, 0, &bo) == VK_SUCCESS && bo);
      uint32_t done = next_sync; loonggpu_vk_bo_destroy(&f.core, bo);
      signal_job(done, 1, 0); await_destroy(done); drain_idle_retirement(ws);
   } else {
      unsigned count = created;
      bo = (void *)(uintptr_t)1;
      assert(loonggpu_vk_bo_create(&f.core, 16384, 0, &bo) == VK_ERROR_DEVICE_LOST);
      assert(!bo && count == created);
   }
   memory_finish(&f, before);
   assert(closed == created);
}

static struct loonggpu_winsys *race_ws;
static int race_error;
static int fail_after_gem(uint64_t size, uint64_t flags, uint32_t *handle)
{
   int ret = model_create(size, flags, handle);
   assert(!ret); loonggpu_winsys_set_error(race_ws, -race_error);
   return 0;
}
static void publication_race(int error, bool common)
{
   unsigned before = fd_count(); struct runtime_fixture f; memory_init(&f);
   race_ws = f.core.ws; race_error = error; gem_create_hook = fail_after_gem;
   if (common) {
      errno = ERANGE;
      assert(!loonggpu_winsys_bo_create(f.core.ws,16384,0) && errno == error);
   } else {
      struct loonggpu_vk_bo *bo = (void *)(uintptr_t)1;
      assert(loonggpu_vk_bo_create(&f.core, 16384, 0, &bo) == VK_ERROR_DEVICE_LOST && !bo);
   }
   assert(created == 1 && closed == 1 && !f.core.ws->bos && !f.core.ws->vas);
   gem_create_hook = model_create; memory_finish(&f, before);
   puts("PASS loss between GEM creation and publication: unbound handle closed exactly once");
}

static void public_memory(unsigned stage, int error)
{
   unsigned before = fd_count(); struct runtime_fixture f; memory_init(&f);
   VkDeviceMemory memory = (VkDeviceMemory)(uintptr_t)1;
   if (stage == 0) fail_size = sizeof(struct loonggpu_bo);
   if (stage == 1) create_error = error;
   if (stage == 2) map_error = error;
   VkResult expected = VK_ERROR_UNKNOWN;
   if (!stage || (stage == 2 && error == ENOMEM)) expected = VK_ERROR_OUT_OF_HOST_MEMORY;
   if (stage == 1 && (error == ENOMEM || error == ENOSPC)) expected = VK_ERROR_OUT_OF_DEVICE_MEMORY;
   bool device_loss = (stage == 1 || stage == 2) && (error == EIO || error == ENODEV);
   VkResult result = allocate(&f,16384,1,0,0,-1,NULL,&memory);
   assert(result == expected && !memory);
   assert(!!loonggpu_winsys_error(f.core.ws) == device_loss);
   create_error = map_error = 0;
   if (!device_loss) {
      assert(allocate(&f,16384,1,0,0,-1,NULL,&memory) == VK_SUCCESS);
      loonggpu_FreeMemory(loonggpu_device_to_handle(f.device), memory, NULL);
   }
   memory_finish(&f,before); assert(closed == created);
   printf("PASS public AllocateMemory stage=%u error=%d result=%d\n",stage,error,result);
}

static void allocator_contract(void)
{
   unsigned before = fd_count(); struct runtime_fixture f; memory_init(&f);
   struct loonggpu_winsys *ws = f.core.ws;
   const uint64_t page = 16384;
   errno = 0; assert(!loonggpu_winsys_bo_create(NULL,page,0) && errno == EINVAL);
   errno = 0; assert(!loonggpu_winsys_bo_create(ws,0,0) && errno == EINVAL);
   errno = 0; assert(loonggpu_winsys_va_alloc(NULL,page) == UINT64_MAX && errno == EINVAL);
   errno = 0; assert(loonggpu_winsys_va_alloc_aligned(ws,page,3) == UINT64_MAX && errno == EINVAL);
   for (unsigned fixed = 0; fixed < 2; fixed++) {
      fail_size = sizeof(struct loonggpu_va); errno = ERANGE;
      uint64_t va = fixed ? loonggpu_winsys_va_alloc_fixed(ws,page,page,0) : loonggpu_winsys_va_alloc(ws,page);
      assert(va == UINT64_MAX && errno == ENOMEM);
      ws->next_va_token = UINT64_MAX; errno = ERANGE;
      va = fixed ? loonggpu_winsys_va_alloc_fixed(ws,page,page,0) : loonggpu_winsys_va_alloc(ws,page);
      assert(va == UINT64_MAX && errno == EOVERFLOW); ws->next_va_token = 0;
   }
   assert(loonggpu_winsys_va_alloc_fixed(ws,page,page,0) == 0);
   errno = ERANGE; assert(loonggpu_winsys_va_alloc_fixed(ws,page,page,0) == UINT64_MAX && errno == ENOSPC);
   loonggpu_winsys_va_free(ws,0,page);
   memory_finish(&f,before);
   puts("PASS common allocation errno: invalid, metadata, token exhaustion and occupied interval");
}

static void imported_failure(bool mapping, int error)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = memory_init(&f);
   VkDeviceMemory source, output = (VkDeviceMemory)(uintptr_t)1;
   assert(allocate(&f,16384,1,LOONGGPU_EXTERNAL_MEMORY_FD_TYPES,0,-1,NULL,&source) == VK_SUCCESS);
   int fd; assert(export_memory(&f,source,VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,&fd) == VK_SUCCESS);
   loonggpu_FreeMemory(dev,source,NULL);
   if (mapping) map_error = error; else import_error = error;
   VkResult result = allocate(&f,16384,2,0,VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,fd,NULL,&output);
   VkResult expected = error == ENOMEM ? VK_ERROR_OUT_OF_HOST_MEMORY :
                       error == EINVAL ? VK_ERROR_INVALID_EXTERNAL_HANDLE : VK_ERROR_UNKNOWN;
   assert(result == expected && !output); assert_open(fd);
   assert(!f.core.ws->bos);
   assert(!!loonggpu_winsys_error(f.core.ws) == (expected == VK_ERROR_UNKNOWN));
   import_error = map_error = 0; close(fd); memory_finish(&f,before);
   printf("PASS import mapping=%u error=%d result=%d: caller FD preserved\n",mapping,error,result);
}
static int lose_after_mmap(uint32_t handle, uint64_t size, int prot, void **map)
{
   int ret = model_map(handle,size,prot,map); assert(!ret);
   memset(*map,0x5a,size);
   loonggpu_winsys_set_error(race_ws,-EIO);
   return 0;
}
static void mapping_race(bool public)
{
   unsigned before = fd_count(); struct runtime_fixture f; memory_init(&f);
   race_ws = f.core.ws; gem_map_handle_hook = lose_after_mmap;
   if (public) {
      VkDeviceMemory memory = (VkDeviceMemory)(uintptr_t)1;
      assert(allocate(&f,16384,1,0,0,-1,NULL,&memory) == VK_ERROR_UNKNOWN && !memory);
      assert(!race_ws->bos && created == 1 && closed == 1);
   } else {
      struct loonggpu_vk_bo *bo = (void *)(uintptr_t)1;
      assert(loonggpu_vk_bo_create(&f.core,16384,0,&bo) == VK_ERROR_DEVICE_LOST && !bo);
      assert(race_ws->bos && race_ws->vas && race_ws->resources && !closed);
      assert(race_ws->bos->map && race_ws->bos->resource_references);
      for (unsigned i = 0; i < 16384; i++) assert(((uint8_t *)race_ws->bos->map)[i] == 0x5a);
   }
   gem_map_handle_hook = model_map; memory_finish(&f,before);
   assert(closed == created);
   printf("PASS loss after successful mmap public=%u: output withheld, accepted MAP owner retained\n",public);
}

#ifdef LOONGGPU_TEST_WITH_BINDING_ERRORS
int bo_errors_fixture_main(void);
int bo_errors_fixture_main(void)
#else
int main(void)
#endif
{
   alarm(40); setbuf(stdout, NULL);
   existing_loss(); allocator_contract(); publication_race(EIO,false); publication_race(ENOMEM,false);
   publication_race(EIO,true); publication_race(ENOMEM,true);
   mapping_race(false); mapping_race(true);
   allocation_stage(0,0); allocation_stage(1,0); allocation_stage(3,0); allocation_stage(6,0);
   const int errors[] = {ENOMEM, ENOSPC, EIO, ENODEV, ETIMEDOUT, EINVAL};
   for (unsigned stage = 2; stage <= 5; stage++) {
      if (stage == 3) continue;
      for (unsigned i = 0; i < ARRAY_SIZE(errors); i++) {
         if (stage == 5 && errors[i] == ENOSPC) continue;
         allocation_stage(stage,errors[i]);
      }
   }
   public_memory(0,0);
   for (unsigned stage = 1; stage <= 2; stage++)
      for (unsigned i = 0; i < ARRAY_SIZE(errors); i++) {
         if (stage == 2 && errors[i] == ENOSPC) continue;
         public_memory(stage,errors[i]);
      }
   const int import_errors[] = {ENOMEM, EINVAL, EIO, ENODEV, ETIMEDOUT};
   for (unsigned mapping = 0; mapping < 2; mapping++)
      for (unsigned i = 0; i < ARRAY_SIZE(import_errors); i++) imported_failure(mapping,import_errors[i]);
   assert(allocations_failed == 5);
   for (unsigned stage = 7; stage < 13; stage++) allocation_stage(stage, ENOMEM);
   assert(allocations_failed == 9);
   puts("PASS BO/VA/MAP/mmap error stages, recovery, sticky loss, output clearing and retained MAP ownership");
   return 0;
}
