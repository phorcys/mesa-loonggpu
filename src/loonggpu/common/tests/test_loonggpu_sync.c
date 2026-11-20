/* SPDX-License-Identifier: MIT */
/* Actual common sync-file producer with a libdrm protocol/FD ownership fixture.
 * /dev/null descriptors model owned FDs, not kernel sync-file semantics. */
#define _GNU_SOURCE
#include "../loonggpu_sync.c"
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>

static const uint32_t user_handle = 9, temporary_handle = 71;
static bool exporting, timeline, temporary_live;
static uint64_t selected_point;
static int destination_payload, temporary_payload, issued_fd;
static char operations[16];
static unsigned operation_count, checks;
enum failure { NONE, CREATE, IMPORT, TRANSFER, EXPORT, EXPORT_FD, EXPORT_EMPTY };
static enum failure failure;

static void record(char op)
{
   assert(operation_count + 1 < sizeof(operations));
   operations[operation_count++] = op;
   operations[operation_count] = 0;
}

static int fail(int error)
{
   errno = error;
   return -1;
}

int64_t loonggpu_drm_timeout_to_abs(uint64_t timeout_nsec)
{ return (int64_t)timeout_nsec; }

int loonggpu_winsys_fd(struct loonggpu_winsys *ws)
{
   assert(ws == (struct loonggpu_winsys *)0x1);
   return 17;
}

int drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
   assert(fd == 17 && !flags && timeline && !temporary_live);
   record('C');
   if (failure == CREATE) return fail(ENOMEM);
   temporary_live = true;
   *handle = temporary_handle;
   return 0;
}
int drmSyncobjDestroy(int fd, uint32_t handle)
{
   assert(fd == 17 && handle == temporary_handle && temporary_live);
   record('D');
   temporary_live = false;
   temporary_payload = 0;
   /* Successful cleanup must not obscure the saved operation error. */
   errno = EUCLEAN;
   return 0;
}
int drmSyncobjWait(int fd, uint32_t *handles, unsigned count, int64_t timeout,
                  unsigned flags, uint32_t *first)
{ (void)fd; (void)handles; (void)count; (void)timeout; (void)flags; (void)first; return 0; }
int drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                           unsigned count, int64_t timeout, unsigned flags,
                           uint32_t *first)
{ (void)fd; (void)handles; (void)points; (void)count; (void)timeout; (void)flags; (void)first; return 0; }
int drmSyncobjSignal(int fd, const uint32_t *handles, uint32_t count)
{ (void)fd; (void)handles; (void)count; return 0; }
int drmSyncobjTimelineSignal(int fd, const uint32_t *handles, uint64_t *points,
                             uint32_t count)
{ (void)fd; (void)handles; (void)points; (void)count; return 0; }
int drmSyncobjReset(int fd, const uint32_t *handles, uint32_t count)
{ (void)fd; (void)handles; (void)count; return 0; }
int drmSyncobjTransfer(int fd, uint32_t dst, uint64_t dst_point,
                       uint32_t src, uint64_t src_point, uint32_t flags)
{
   assert(fd == 17 && !flags && timeline && temporary_live);
   record('T');
   if (exporting) {
      /* A requested old point must not silently select the current head. */
      assert(dst == temporary_handle && !dst_point);
      assert(src == user_handle && src_point == selected_point);
      if (failure == TRANSFER) return fail(ENOENT);
      temporary_payload = 22;
   } else {
      assert(dst == user_handle && dst_point == selected_point);
      assert(src == temporary_handle && !src_point && temporary_payload == 44);
      if (failure == TRANSFER) return fail(EINVAL);
      destination_payload = temporary_payload;
   }
   return 0;
}
int drmSyncobjImportSyncFile(int fd, uint32_t handle, int sync_file_fd)
{
   assert(fd == 17 && !exporting && fcntl(sync_file_fd, F_GETFD) >= 0);
   assert(handle == (timeline ? temporary_handle : user_handle));
   assert(!timeline || temporary_live);
   record('I');
   if (failure == IMPORT) return fail(EIO);
   if (timeline) temporary_payload = 44;
   else destination_payload = 44;
   return 0;
}
int drmSyncobjExportSyncFile(int fd, uint32_t handle, int *sync_file_fd)
{
   assert(fd == 17 && exporting);
   assert(handle == (timeline ? temporary_handle : user_handle));
   assert(!timeline || (temporary_live && temporary_payload == 22));
   record('E');
   if (failure == EXPORT) return fail(EMFILE);
   if (failure == EXPORT_EMPTY) return 0;
   issued_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   assert(issued_fd >= 0);
   *sync_file_fd = issued_fd;
   return failure == EXPORT_FD ? fail(EMFILE) : 0;
}

static void reset_fixture(bool export, bool is_timeline, uint64_t point,
                          enum failure error)
{
   assert(!temporary_live);
   exporting = export;
   timeline = is_timeline;
   selected_point = point;
   failure = error;
   issued_fd = -1;
   destination_payload = 11;
   temporary_payload = 0;
   operation_count = 0;
   operations[0] = 0;
}

static void check_call(bool export, bool is_timeline, uint64_t point,
                       enum failure error, int expected, const char *sequence)
{
   struct loonggpu_winsys *ws = (struct loonggpu_winsys *)0x1;
   /* Explicit point is independent of this mutable wrapper bookkeeping. */
   const struct loonggpu_sync sync = {
      .handle = user_handle, .timeline = is_timeline, .payload = 123};
   int input = open("/dev/null", O_RDONLY | O_CLOEXEC), output = 123;
   assert(input >= 0);
   reset_fixture(export, is_timeline, point, error);
   int result = export ? loonggpu_sync_export_sync_file(ws, &sync, point, &output) :
                         loonggpu_sync_import_sync_file(ws, &sync, point, input);
   assert(result == expected && !strcmp(operations, sequence));
   assert(!temporary_live && sync.payload == 123);
   assert(fcntl(input, F_GETFD) >= 0);
   if (export) {
      assert(destination_payload == 11);
      if (!expected) {
         assert(output == issued_fd && output >= 0);
         assert(fcntl(output, F_GETFD) & FD_CLOEXEC);
         assert(!close(output));
      } else {
         assert(output == -1);
         if (issued_fd >= 0) {
            assert(fcntl(issued_fd, F_GETFD) == -1 && errno == EBADF);
         }
      }
   } else {
      assert(destination_payload == (expected ? 11 : 44));
   }
   assert(!close(input));
   checks++;
}

int main(void)
{
   check_call(false, false, 0, NONE, 0, "I");
   check_call(false, false, 0, IMPORT, -EIO, "I");
   check_call(true, false, 0, NONE, 0, "E");
   check_call(true, false, 0, EXPORT, -EMFILE, "E");
   check_call(true, false, 0, EXPORT_FD, -EMFILE, "E");
   check_call(true, false, 0, EXPORT_EMPTY, -EBADF, "E");
   const uint64_t points[] = {1, (UINT64_C(1) << 48) + 7, UINT64_MAX};
   for (unsigned i = 0; i < sizeof(points) / sizeof(points[0]); i++) {
      check_call(false, true, points[i], NONE, 0, "CITD");
      check_call(false, true, points[i], CREATE, -ENOMEM, "C");
      check_call(false, true, points[i], IMPORT, -EIO, "CID");
      check_call(false, true, points[i], TRANSFER, -EINVAL, "CITD");
      check_call(true, true, points[i], NONE, 0, "CTED");
      check_call(true, true, points[i], CREATE, -ENOMEM, "C");
      check_call(true, true, points[i], TRANSFER, -ENOENT, "CTD");
      check_call(true, true, points[i], EXPORT, -EMFILE, "CTED");
      check_call(true, true, points[i], EXPORT_FD, -EMFILE, "CTED");
      check_call(true, true, points[i], EXPORT_EMPTY, -EBADF, "CTED");
   }
   check_call(false, true, 0, NONE, -EINVAL, "");
   check_call(true, true, 0, NONE, -EINVAL, "");
   check_call(false, false, 1, NONE, -EINVAL, "");
   check_call(true, false, 1, NONE, -EINVAL, "");
   struct loonggpu_winsys *ws = (struct loonggpu_winsys *)0x1;
   struct loonggpu_sync binary = {.handle = user_handle};
   int output = 123;
   reset_fixture(false, false, 0, NONE);
   assert(loonggpu_sync_import_sync_file(NULL, &binary, 0, 0) == -EINVAL);
   assert(loonggpu_sync_import_sync_file(ws, NULL, 0, 0) == -EINVAL);
   assert(loonggpu_sync_import_sync_file(ws, &binary, 0, -1) == -EINVAL);
   assert(loonggpu_sync_export_sync_file(NULL, &binary, 0, &output) == -EINVAL);
   assert(output == -1);
   assert(loonggpu_sync_export_sync_file(ws, NULL, 0, &output) == -EINVAL);
   assert(loonggpu_sync_export_sync_file(ws, &binary, 0, NULL) == -EINVAL);
   binary.handle = 0;
   assert(loonggpu_sync_import_sync_file(ws, &binary, 0, 0) == -EINVAL);
   assert(loonggpu_sync_export_sync_file(ws, &binary, 0, &output) == -EINVAL);
   assert(!operation_count && output == -1);
   printf("PASS: %u sync-file cases, explicit 64-bit points, FD ownership, failure cleanup and invalid arguments\n", checks);
}
