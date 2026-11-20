/* SPDX-License-Identifier: MIT */
#define ioctl checked_test_ioctl
#include "../loonggpu_ioctl.c"
#undef ioctl
#include <assert.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>

static int wait_error, export_error, info_error, payload, exported_fd = -1;
static unsigned exports, infos;
int drmSyncobjWait(int fd, uint32_t *handles, unsigned n, int64_t timeout,
                  unsigned flags, uint32_t *first)
{
   assert(fd == 17 && n == 1 && *handles == 42 && timeout > 0);
   assert(flags == DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL);
   *first = 0; errno = wait_error; return wait_error ? -1 : 0;
}
int drmSyncobjExportSyncFile(int fd, uint32_t h, int *out)
{
   assert(fd == 17 && h == 42); exports++;
   errno = export_error;
   if (export_error) return -1;
   exported_fd = *out = open("/dev/null", O_RDONLY);
   assert(exported_fd >= 0); return 0;
}
int checked_test_ioctl(int fd, unsigned long request, ...)
{
   assert(fd == exported_fd && request == SYNC_IOC_FILE_INFO); infos++;
   va_list args; va_start(args, request);
   struct sync_file_info *info = va_arg(args, struct sync_file_info *);
   va_end(args);
   assert(!info->flags && !info->num_fences && !info->sync_fence_info);
   info->status = payload; errno = info_error;
   return info_error ? -1 : 0;
}
int main(void)
{
   bool terminal;
   const int states[] = {1, -EIO, -ENODEV, -ETIME, 0};
   for (unsigned i = 0; i < sizeof(states) / sizeof(states[0]); i++) {
      payload = states[i];
      int expected = payload > 0 ? 0 : payload ? payload : -EAGAIN;
      assert(loonggpu_drm_syncobj_wait_checked(17, 42, 1000000, &terminal) == expected);
      assert(terminal == (payload != 0));
      assert(fcntl(exported_fd, F_GETFD) == -1 && errno == EBADF);
   }
   info_error = EINVAL;
   assert(loonggpu_drm_syncobj_wait_checked(17, 42, 1000000, &terminal) == -EINVAL);
   assert(!terminal);
   assert(fcntl(exported_fd, F_GETFD) == -1 && errno == EBADF);
   export_error = EMFILE;
   assert(loonggpu_drm_syncobj_wait_checked(17, 42, 1000000, &terminal) == -EMFILE);
   assert(!terminal && infos == 6);
   wait_error = ETIME;
   assert(loonggpu_drm_syncobj_wait_checked(17, 42, 1000000, &terminal) == -ETIME);
   assert(!terminal && exports == 7);
   wait_error = export_error = info_error = 0;
   /* Payload errno is separate from failure to inspect that payload. */
   const int exact[] = {0, 1, -ETIME, -EAGAIN, -ENOMEM, -EIO};
   for (unsigned i = 0; i < sizeof(exact) / sizeof(exact[0]); i++) {
      int status = 12345;
      payload = exact[i];
      assert(!loonggpu_drm_syncobj_status(17, 42, &status));
      assert(status == payload);
      assert(fcntl(exported_fd, F_GETFD) == -1 && errno == EBADF);
   }
   int status = 12345;
   info_error = ENOMEM;
   assert(loonggpu_drm_syncobj_status(17, 42, &status) == -ENOMEM && status == 12345);
   export_error = EMFILE;
   assert(loonggpu_drm_syncobj_status(17, 42, &status) == -EMFILE && status == 12345);
   assert(loonggpu_drm_syncobj_status(17, 42, NULL) == -EINVAL);
   puts("PASS: exact fence errors, pending status, syscall failures and fd cleanup");
}
