/* SPDX-License-Identifier: MIT */
/* Actual ioctl wrapper; deterministic libdrm service, no device access. */
#include "../loonggpu_ioctl.c"
#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static uint64_t fail_param, capacity, wide_param;
static int query_error;
static unsigned queries;
static bool interrupt_next;
static unsigned vm_queries;
static int vm_query_error;
static uint32_t vm_query_id, vm_state;
static int32_t vm_reason, vm_last_error;
static uint64_t vm_last_op_id;

int ioctl(int fd, unsigned long request, ...)
{
   va_list ap;
   va_start(ap, request);
   void *data = va_arg(ap, void *);
   va_end(ap);
   assert(fd == 17);
   if (interrupt_next) {
      interrupt_next = false;
      errno = EINTR;
      return -1;
   }
   if (request == DRM_IOCTL_LOONGGPU_VM_QUERY) {
      struct drm_loonggpu_vm_query *vm = data;
      vm_queries++;
      if (vm_query_error) {
         errno = -vm_query_error;
         return -1;
      }
      assert(vm->vm_id == vm_query_id && vm->extensions == 0);
      vm->state = vm_state;
      vm->reason = vm_reason;
      vm->last_error = vm_last_error;
      vm->last_op_id = vm_last_op_id;
      return 0;
   }
   assert(request == DRM_IOCTL_LOONGGPU_DEVICE_QUERY);
   struct drm_loonggpu_device_query *args = data;
   queries++;
   assert(args->param == (queries <= 9 ? queries :
          DRM_LOONGGPU_PARAM_CHIP_ID + queries - 10) && args->value == 0);
   if (args->param == fail_param) {
      args->value = UINT64_MAX; /* Failure must not publish driver output. */
      errno = query_error;
      return -1;
   }
   if (args->param == wide_param) {
      args->value = (UINT64_C(1) << 32) | 40;
      return 0;
   }
   args->value = args->param == DRM_LOONGGPU_PARAM_FAMILY ? DRM_LOONGGPU_FAMILY_LG200 :
                 args->param == DRM_LOONGGPU_PARAM_MAX_VMS ? capacity :
                 args->param * 16;
   return 0;
}

static void check_success(void)
{
   struct loonggpu_drm_info info;
   memset(&info, 0xa5, sizeof(info));
   queries = 0;
   assert(!loonggpu_drm_query(17, &info));
   assert(queries == (fail_param == DRM_LOONGGPU_PARAM_CHIP_ID ? 10 : 13));
   assert(info.family == DRM_LOONGGPU_FAMILY_LG200 && info.num_cu == 32);
   assert(info.has_target == (fail_param != DRM_LOONGGPU_PARAM_CHIP_ID));
   if (!info.has_target)
      assert(info.chip_id == DRM_LOONGGPU_CHIP_LG200 &&
             info.shader_abi == DRM_LOONGGPU_SHADER_ABI_LG200_V1);
   assert(info.va_bits == 48 && info.gpu_page_size == 64);
   assert(info.vram_size == 80 && info.gtt_size == 96);
   assert(info.max_queues == 112 && info.features == 128);
   assert(info.max_vms == (fail_param == DRM_LOONGGPU_PARAM_MAX_VMS ? 0 : capacity));
}

/* VM_QUERY wrapper: one ioctl per call, exact field copy, no partial output on
 * failure and no ioctl for a NULL output pointer. */
static void check_vm_query(void)
{
   struct loonggpu_drm_vm_status status;
   vm_query_id = 7;
   vm_state = DRM_LOONGGPU_VM_STATE_DEAD;
   vm_reason = 2;
   vm_last_error = -EIO;
   vm_last_op_id = 0x1234;
   vm_queries = 0;
   memset(&status, 0xa5, sizeof(status));
   assert(!loonggpu_drm_vm_query(17, 7, &status));
   assert(vm_queries == 1);
   assert(status.state == vm_state && status.reason == vm_reason &&
          status.last_error == vm_last_error && status.last_op_id == vm_last_op_id);
   struct loonggpu_drm_vm_status before = status;
   vm_query_error = -ENOENT;
   assert(loonggpu_drm_vm_query(17, 7, &status) == -ENOENT);
   assert(vm_queries == 2 && !memcmp(&status, &before, sizeof(status)));
   assert(loonggpu_drm_vm_query(17, 7, NULL) == -EINVAL && vm_queries == 2);
   vm_query_error = 0;
}

int main(void)
{
   const uint64_t capacities[] = {6, 7, UINT64_C(1) << 40};
   for (unsigned i = 0; i < sizeof(capacities) / sizeof(capacities[0]); i++) {
      capacity = capacities[i];
      check_success(); /* Preserve the u64 query result, no hardware cap guess. */
   }
   interrupt_next = true;
   check_success();
   assert(!interrupt_next);
   fail_param = DRM_LOONGGPU_PARAM_MAX_VMS;
   query_error = EINVAL;
   check_success(); /* Old kernel: only the optional bound is unknown. */

   fail_param = DRM_LOONGGPU_PARAM_CHIP_ID;
   check_success();
   const int errors[] = {EINVAL, ENOMEM, ENOSPC, EIO, ENODEV, EACCES, EAGAIN};
   unsigned rejected = 0;
   for (fail_param = 1; fail_param <= DRM_LOONGGPU_PARAM_MAX_VMS; fail_param++) {
      for (unsigned i = 0; i < sizeof(errors) / sizeof(errors[0]); i++) {
         if (fail_param == DRM_LOONGGPU_PARAM_MAX_VMS && errors[i] == EINVAL)
            continue;
         struct loonggpu_drm_info info, before;
         memset(&info, 0xa5, sizeof(info));
         memcpy(&before, &info, sizeof(info));
         queries = 0;
         query_error = errors[i];
         assert(loonggpu_drm_query(17, &info) == -query_error);
         assert(queries == fail_param && !memcmp(&before, &info, sizeof(info)));
         rejected++;
      }
   }
   for (fail_param = DRM_LOONGGPU_PARAM_CHIP_ID;
        fail_param <= DRM_LOONGGPU_PARAM_SHADER_ABI; fail_param++) {
      struct loonggpu_drm_info info = {0};
      queries = 0;
      query_error = fail_param == DRM_LOONGGPU_PARAM_CHIP_ID ? EIO : EINVAL;
      assert(loonggpu_drm_query(17, &info) == -query_error);
      assert(!info.family && !info.has_target);
   }
   /* A wide VA_BITS value must never truncate to the accepted 40 bits. */
   fail_param = 0;
   const uint64_t narrow[] = {
      DRM_LOONGGPU_PARAM_NUM_CU, DRM_LOONGGPU_PARAM_VA_BITS,
      DRM_LOONGGPU_PARAM_GPU_PAGE_SIZE, DRM_LOONGGPU_PARAM_MAX_QUEUES,
   };
   for (unsigned i = 0; i < sizeof(narrow) / sizeof(narrow[0]); i++) {
      struct loonggpu_drm_info info, before;
      memset(&info, 0xa5, sizeof(info));
      memcpy(&before, &info, sizeof(info));
      queries = 0;
      wide_param = narrow[i];
      assert(loonggpu_drm_query(17, &info) == -EOVERFLOW);
      assert(queries == wide_param && !memcmp(&before, &info, sizeof(info)));
   }
   wide_param = 0;
   check_vm_query();
   printf("PASS: 3 capacities, old-kernel optional query, %u exact errors and VM_QUERY snapshot without partial output\n",
          rejected);
   return 0;
}
