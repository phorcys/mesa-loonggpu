/* SPDX-License-Identifier: MIT */
/* Actual ioctl producer; capture exactly what would cross the DRM boundary. */
#include "../loonggpu_ioctl.c"
#include <assert.h>
#include <stdarg.h>
#include <stdio.h>

static unsigned calls;
static int kernel_error;
static struct drm_loonggpu_vm_bind last_bind;
static struct drm_loonggpu_exec last_exec;
static struct drm_syncobj_eventfd last_event;
int drmIoctl(int fd, unsigned long request, void *arg)
{
   assert(fd == 17); calls++;
   if (request == DRM_IOCTL_LOONGGPU_VM_BIND)
      last_bind = *(struct drm_loonggpu_vm_bind *)arg;
   else if (request == DRM_IOCTL_SYNCOBJ_EVENTFD)
      last_event = *(struct drm_syncobj_eventfd *)arg;
   else {
      assert(request == DRM_IOCTL_LOONGGPU_EXEC);
      last_exec = *(struct drm_loonggpu_exec *)arg;
   }
   errno = kernel_error;
   return kernel_error ? -1 : 0;
}
int ioctl(int fd, unsigned long request, ...)
{
   va_list ap;
   va_start(ap, request);
   void *args = va_arg(ap, void *);
   va_end(ap);
   return drmIoctl(fd, request, args);
}
int main(void)
{
   _Static_assert(sizeof(struct drm_loonggpu_sync) == 16, "sync stride");
   _Static_assert(offsetof(struct drm_loonggpu_sync, point) == 8, "point alignment");
   struct drm_loonggpu_sync in[17], out[17];
   const uint64_t point = (1ull << 48) + 7;
   for (unsigned i = 0; i < 17; i++) {
      in[i] = (struct drm_loonggpu_sync){.handle = i + 1,
         .flags = DRM_LOONGGPU_SYNC_TIMELINE, .point = point + i};
      out[i] = (struct drm_loonggpu_sync){.handle = i + 1,
         .flags = DRM_LOONGGPU_SYNC_TIMELINE, .point = point + 32 + i};
   }
   /* Input/output reuse is legal; exactly sixteen entries must survive intact. */
   assert(!loonggpu_drm_vm_bind_syncs(17, 3, 0, NULL, 0, in, 16, out, 16));
   assert(last_bind.vm_id == 3 && last_bind.flags == DRM_LOONGGPU_SUBMIT_SYNCS);
   assert(!last_bind.pad && !last_bind.ops && !last_bind.op_count);
   assert(last_bind.in_syncobj_count == 16 && last_bind.out_syncobj_count == 16);
   assert(last_bind.in_syncobjs == (uintptr_t)in && last_bind.out_syncobjs == (uintptr_t)out);
   assert(((struct drm_loonggpu_sync *)(uintptr_t)last_bind.out_syncobjs)[15].point == point + 47);
   struct drm_loonggpu_exec_ib ib = {.addr = 0x4000, .size_dw = 16};
   assert(!loonggpu_drm_exec_syncs(17, 5, false, &ib, 1, in, 16, out, 16));
   assert(last_exec.queue_id == 5 && last_exec.flags == DRM_LOONGGPU_SUBMIT_SYNCS);
   assert(!last_exec.pad && last_exec.ib_count == 1 && last_exec.ibs == (uintptr_t)&ib);
   assert(last_exec.in_syncobjs == (uintptr_t)in && last_exec.out_syncobjs == (uintptr_t)out);
   assert(last_exec.in_syncobj_count == 16 && last_exec.out_syncobj_count == 16);
   assert(!loonggpu_drm_exec_syncs(17, 5, false, NULL, 0, NULL, 0, NULL, 0));
   assert(!loonggpu_drm_exec_syncs(17, 5, DRM_LOONGGPU_EXEC_DEP_ERROR_FENCE, &ib, 1, in, 1, out, 1));
   assert(last_exec.flags == (DRM_LOONGGPU_SUBMIT_SYNCS | DRM_LOONGGPU_EXEC_DEP_ERROR_FENCE));
   assert(!loonggpu_drm_exec_syncs(17, 5, DRM_LOONGGPU_EXEC_IMPLICIT_SYNC,
                                   &ib, 1, in, 1, out, 1));
   assert(last_exec.flags == (DRM_LOONGGPU_SUBMIT_SYNCS | DRM_LOONGGPU_EXEC_IMPLICIT_SYNC));
   struct drm_loonggpu_sync large[DRM_LOONGGPU_MAX_SYNC_INPUTS];
   for (unsigned i = 0; i < DRM_LOONGGPU_MAX_SYNC_INPUTS; i++)
      large[i] = (struct drm_loonggpu_sync){.handle = i + 1,
         .flags = DRM_LOONGGPU_SYNC_TIMELINE, .point = UINT64_MAX - i};
   const unsigned counts[] = {17, 33, 1024, DRM_LOONGGPU_MAX_SYNC_INPUTS};
   for (unsigned i = 0; i < sizeof(counts)/sizeof(counts[0]); i++) {
      unsigned n = counts[i];
      assert(!loonggpu_drm_vm_bind_syncs(17, 3, 0, NULL, 0, large, n, out, 1));
      assert(!loonggpu_drm_exec_syncs(17, 5, false, &ib, 1, large, n, out, 1));
      assert(last_bind.in_syncobj_count == n && last_exec.in_syncobj_count == n);
      assert(last_bind.in_syncobjs == (uintptr_t)large && last_exec.in_syncobjs == (uintptr_t)large);
      assert(large[n - 1].point == UINT64_MAX - n + 1);
   }
   large[DRM_LOONGGPU_MAX_SYNC_INPUTS - 1].flags = 2;
   unsigned count_before = calls;
   assert(loonggpu_drm_exec_syncs(17, 5, false, &ib, 1, large, DRM_LOONGGPU_MAX_SYNC_INPUTS,
                                 out, 1) == -EINVAL);
   assert(calls == count_before);
   unsigned before = calls;
   assert(loonggpu_drm_exec_syncs(17, 5, false, NULL, 1, in, 1, out, 1) == -EINVAL);
   assert(loonggpu_drm_vm_bind_syncs(17, 3, 0, NULL, 1, in, 1, out, 1) == -EINVAL);
   assert(loonggpu_drm_exec_syncs(17, 5, false, &ib, 1, in, DRM_LOONGGPU_MAX_SYNC_INPUTS + 1, out, 1) == -EINVAL);
   assert(loonggpu_drm_vm_bind_syncs(17, 3, 0, NULL, 0, in, 1, out, 17) == -EINVAL);
   assert(loonggpu_drm_exec_syncs(17, 5, false, &ib, 1, NULL, 1, out, 1) == -EINVAL);
   assert(loonggpu_drm_vm_bind_syncs(17, 3, 0, NULL, 0, in, 1, NULL, 1) == -EINVAL);
   const struct drm_loonggpu_sync invalid[] = {
      {.handle = 0}, {.handle = 1, .point = 1},
      {.handle = 1, .flags = DRM_LOONGGPU_SYNC_TIMELINE},
      {.handle = 1, .flags = 2},
   };
   for (unsigned i = 0; i < sizeof(invalid) / sizeof(invalid[0]); i++) {
      assert(loonggpu_drm_vm_bind_syncs(17, 3, 0, NULL, 0, &invalid[i], 1, out, 1) == -EINVAL);
      assert(loonggpu_drm_exec_syncs(17, 5, false, &ib, 1, in, 1, &invalid[i], 1) == -EINVAL);
   }
   out[1].handle = out[0].handle;
   assert(loonggpu_drm_exec_syncs(17, 5, false, &ib, 1, in, 1, out, 2) == -EINVAL);
   assert(calls == before);
   /* Mixed binary/timeline points and UINT64_MAX are transmitted without narrowing. */
   out[1] = (struct drm_loonggpu_sync){.handle = 99};
   out[0].point = UINT64_MAX;
   assert(!loonggpu_drm_exec_syncs(17, 5, false, &ib, 1, in, 1, out, 2));
   assert(((struct drm_loonggpu_sync *)(uintptr_t)last_exec.out_syncobjs)[0].point == UINT64_MAX);
   kernel_error = EAGAIN;
   before = calls;
   assert(loonggpu_drm_exec_syncs(17, 5, false, &ib, 1, in, 1, out, 2) == -EAGAIN);
   assert(calls == before + 1);
   kernel_error = ENOENT;
   assert(loonggpu_drm_exec_syncs(17, 5, false, &ib, 1, in, 1, out, 2) == -ENOENT);
   kernel_error = EIO;
   assert(loonggpu_drm_vm_bind_syncs(17, 3, 0, NULL, 0, in, 1, out, 2) == -EIO);
   kernel_error = 0;
   uint32_t binary = 42;
   assert(!loonggpu_drm_exec(17, 5, &ib, 1, &binary, 1, &binary, 1));
   assert(!last_exec.flags && last_exec.out_syncobjs == (uintptr_t)&binary);
   assert(!loonggpu_drm_vm_bind(17, 3, 0, NULL, 0, &binary, 1, &binary, 1));
   assert(!last_bind.flags && last_bind.in_syncobjs == (uintptr_t)&binary);
   /* A request flag reaches the kernel on both sync ABIs, and the format bit
    * stays this layer's own addition rather than part of the caller's flags. */
   assert(!loonggpu_drm_vm_bind(17, 3, DRM_LOONGGPU_VM_BIND_ASYNC, NULL, 0,
                                &binary, 1, &binary, 1));
   assert(last_bind.flags == DRM_LOONGGPU_VM_BIND_ASYNC);
   assert(!loonggpu_drm_vm_bind_syncs(17, 3, DRM_LOONGGPU_VM_BIND_ASYNC, NULL, 0,
                                     in, 1, out, 1));
   assert(last_bind.flags == (DRM_LOONGGPU_SUBMIT_SYNCS | DRM_LOONGGPU_VM_BIND_ASYNC));
   assert(loonggpu_drm_vm_bind_syncs(17, 3, DRM_LOONGGPU_VM_BIND_ASYNC, NULL, 0,
                                     NULL, 1, out, 1) == -EINVAL);
   assert(loonggpu_drm_vm_bind(17, 3, DRM_LOONGGPU_VM_BIND_ASYNC, NULL, 1,
                               &binary, 1, &binary, 1) == -EINVAL);
   assert(!loonggpu_drm_vm_bind(17, 3, 0, NULL, 0, &binary, 1, &binary, 1));
   assert(!last_bind.flags);
   assert(!loonggpu_drm_syncobj_eventfd(17, 42, 73));
   assert(last_event.handle == 42 && last_event.fd == 73 && !last_event.point &&
          !last_event.flags && !last_event.pad);
   kernel_error = EOPNOTSUPP;
   assert(loonggpu_drm_syncobj_eventfd(17, 42, 73) == -EOPNOTSUPP);
   puts("PASS: native sync ABI, 64-bit points, admission, errors and legacy layout");
}
