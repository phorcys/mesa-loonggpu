/* SPDX-License-Identifier: MIT */
/* Opt-in real Gallium/common server-wait test. No shader or command payload.
 * The independent producer is forked before any DRM file/thread exists. */
#include "loong_context.h"
#include "loong_context_error.h"
#include "loong_screen.h"
#include "loong_resource.h"
#include "loong_transfer.h"
#include "util/u_upload_mgr.h"
#include <string.h>
#include "loong/drm/loong_drm_public.h"
#include "pipe/p_state.h"
#include "util/u_inlines.h"
#include <errno.h>
#include <fcntl.h>
#include <linux/sync_file.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

/* Linux drivers/dma-buf/sw_sync.c debugfs test ABI, not GPU UAPI. */
struct test_sw_fence { uint32_t value; char name[32]; int32_t fence; };
_Static_assert(sizeof(struct test_sw_fence) == 40, "sw_sync fence ABI");
#define TEST_SW_CREATE _IOWR('W', 0, struct test_sw_fence)
#define TEST_SW_INC _IOW('W', 1, uint32_t)
#define REQUIRE(c) do { if (!(c)) { \
   fprintf(stderr, "FAIL line %d: %s (errno=%d)\n", __LINE__, #c, errno); exit(1); \
} } while (0)

static int fence_status(int fd)
{
   struct sync_file_info info = {0};
   REQUIRE(!ioctl(fd, SYNC_IOC_FILE_INFO, &info));
   return info.status;
}
static void signal_one(int fd)
{
   uint32_t one = 1;
   REQUIRE(!ioctl(fd, TEST_SW_INC, &one));
}
static void producer(int command, int ack, int timelines[2])
{
   alarm(25);
   unsigned mask = 0;
   while (mask != 3) {
      struct pollfd p = {.fd = command, .events = POLLIN};
      char value;
      int ret = poll(&p, 1, 20000);
      if (ret != 1 || read(command, &value, 1) != 1 || value < '0' || value > '1')
         break;
      unsigned i = value - '0';
      if (!(mask & (1u << i))) { signal_one(timelines[i]); mask |= 1u << i; }
      if (write(ack, &value, 1) != 1) break;
   }
   /* Even if the parent exits early, bound every admitted pending dependency. */
   for (unsigned i = 0; i < 2; ++i) {
      if (!(mask & (1u << i))) signal_one(timelines[i]);
      close(timelines[i]);
   }
   close(command); close(ack);
   _exit(0);
}
static void advance(int command, int ack, char value)
{
   REQUIRE(write(command, &value, 1) == 1);
   struct pollfd p = {.fd = ack, .events = POLLIN};
   REQUIRE(poll(&p, 1, 2000) == 1);
   char got;
   REQUIRE(read(ack, &got, 1) == 1 && got == value);
}
int main(int argc, char **argv)
{
   if (argc != 2) { fprintf(stderr, "usage: %s /dev/dri/renderD128\n", argv[0]); return 2; }
   alarm(35);
   int timelines[2], fences[2], command[2], ack[2];
   REQUIRE(!pipe2(command, O_CLOEXEC) && !pipe2(ack, O_CLOEXEC));
   for (unsigned i = 0; i < 2; ++i) {
      timelines[i] = open("/sys/kernel/debug/sync/sw_sync", O_RDWR | O_CLOEXEC);
      REQUIRE(timelines[i] >= 0);
      struct test_sw_fence f = {.value = 1, .name = "loong-server-wait", .fence = -1};
      REQUIRE(!ioctl(timelines[i], TEST_SW_CREATE, &f) && f.fence >= 0);
      fences[i] = f.fence;
   }
   pid_t child = fork();
   REQUIRE(child >= 0);
   if (!child) {
      close(command[1]); close(ack[0]); close(fences[0]); close(fences[1]);
      producer(command[0], ack[1], timelines);
   }
   close(command[0]); close(ack[1]); close(timelines[0]); close(timelines[1]);
   int fd = open(argv[1], O_RDWR | O_CLOEXEC);
   REQUIRE(fd >= 0);
   struct loong_winsys *ws = loong_drm_winsys_create(fd);
   close(fd); REQUIRE(ws);
   struct pipe_screen *screen = loong_screen_create(ws);
   REQUIRE(screen);
   struct pipe_context *ctx = screen->context_create(screen, NULL, 0);
   REQUIRE(ctx);
   struct pipe_resource desc = {.target = PIPE_BUFFER, .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 32768, .height0 = 1, .depth0 = 1, .array_size = 1,
      .bind = PIPE_BIND_VERTEX_BUFFER};
   struct pipe_resource *resource = screen->resource_create(screen, &desc);
   REQUIRE(resource);
   struct pipe_box box = {.width = 32768, .height = 1, .depth = 1};
   struct pipe_transfer *transfer = NULL;
   uint8_t *map = ctx->buffer_map(ctx, resource, 0, PIPE_MAP_WRITE, &box, &transfer);
   REQUIRE(map && transfer);
   for (unsigned i = 0; i < 32768; ++i) map[i] = (uint8_t)(i * 13 + 7);
   ctx->buffer_unmap(ctx, transfer);
   for (unsigned i = 0; i < 2; ++i) {
      struct pipe_fence_handle *input = NULL;
      REQUIRE(fence_status(fences[i]) == 0);
      ctx->create_fence_fd(ctx, &input, fences[i], PIPE_FD_TYPE_NATIVE_SYNC);
      close(fences[i]); REQUIRE(input);
      ctx->fence_server_sync(ctx, input, 0);
      REQUIRE(!loong_context_failed(loong_context(ctx)));
      screen->fence_reference(screen, &input, NULL);
   }
   /* Keep four upload generations captured behind the unresolved server wait.
    * No command payload executes; common still owns the entire captured BO. */
   struct loong_context *lctx = loong_context(ctx);
   struct pipe_resource *uploads[4] = {0};
   struct loong_fence *upload_done[4] = {0};
   unsigned upload_offsets[4] = {0};
   for (unsigned i = 0; i < 4; ++i) {
      uint8_t bytes[257];
      for (unsigned k = 0; k < sizeof(bytes); ++k) bytes[k] = (uint8_t)(k * 7 + i * 23);
      u_upload_data_ref(ctx->stream_uploader, 256, sizeof(bytes), 4, bytes,
                       &upload_offsets[i], &uploads[i]);
      REQUIRE(uploads[i] && !lctx->lost && !loong_context_failed(lctx));
      for (unsigned j = 0; j < i; ++j) REQUIRE(uploads[i] != uploads[j]);
      REQUIRE(loong_uploads_seal(lctx));
      struct loong_resource *res = loong_resource(uploads[i]);
      struct loong_bo_list *list = NULL;
      REQUIRE(!ws->bo_list_create(ws, 1, &res->bo, NULL, &list));
      struct loong_fence *dependency = i ? upload_done[i - 1] : lctx->last_fence;
      struct loong_submit_receipt receipt = {0};
      struct loong_cs_submit submit = {.receipt = &receipt, .ip_type = LOONG_CS_IP_GFX,
         .resources = list, .dependencies = &dependency, .dependency_count = 1};
      REQUIRE(!ws->cs_submit(lctx->cs, &submit, &upload_done[i]) && upload_done[i] &&
              receipt.acceptance == LOONG_SUBMIT_ACCEPTED);
      ws->bo_list_destroy(list);
      bool signaled = true;
      REQUIRE(!ws->fence_wait(upload_done[i], 0, &signaled) && !signaled);
      struct loong_cpu_lease *lease = NULL;
      REQUIRE(ws->bo_cpu_access_begin(res->bo, 0, res->alloc_size,
                                      LOONG_CPU_WRITE | LOONG_CPU_UNSYNCHRONIZED,
                                      0, &lease) == -EBUSY && !lease);
   }
   struct pipe_fence_handle *done = NULL;
   ctx->flush(ctx, &done, 0); REQUIRE(done);
   int completion = screen->fence_get_fd(screen, done);
   REQUIRE(completion >= 0 && fence_status(completion) == 0);
   transfer = NULL;
   REQUIRE(!ctx->buffer_map(ctx, resource, 0, PIPE_MAP_READ | PIPE_MAP_DONTBLOCK,
                            &box, &transfer) && !transfer);
   REQUIRE(!loong_context_failed(loong_context(ctx)));
   /* Complete the later input first: losing the earlier wait would finish. */
   advance(command[1], ack[0], '1');
   struct pollfd output = {.fd = completion, .events = POLLIN};
   REQUIRE(poll(&output, 1, 150) == 0 && fence_status(completion) == 0);
   advance(command[1], ack[0], '0');
   REQUIRE(screen->fence_finish(screen, ctx, done, UINT64_C(5000000000)));
   REQUIRE(fence_status(completion) == 1);
   for (unsigned i = 0; i < 4; ++i) {
      bool signaled = false;
      REQUIRE(!ws->fence_wait(upload_done[i], UINT64_C(5000000000), &signaled) && signaled);
      struct loong_cpu_map snapshot;
      REQUIRE(loong_cpu_map_begin(lctx, loong_resource(uploads[i]), LOONG_CPU_READ, &snapshot));
      for (unsigned k = 0; k < 257; ++k)
         REQUIRE(((uint8_t *)snapshot.ptr)[upload_offsets[i] + k] == (uint8_t)(k * 7 + i * 23));
      REQUIRE(loong_cpu_map_end(lctx, &snapshot));
      ws->fence_reference(&upload_done[i], NULL);
      pipe_resource_reference(&uploads[i], NULL);
   }
   puts("PASS: 4 distinct sealed uploader BOs while all consumers pending; busy old WRITE refused; 1028 bytes unchanged after retirement; zero IB only");
   map = ctx->buffer_map(ctx, resource, 0, PIPE_MAP_READ, &box, &transfer);
   REQUIRE(map && transfer);
   for (unsigned i = 0; i < 32768; ++i) REQUIRE(map[i] == (uint8_t)(i * 13 + 7));
   ctx->buffer_unmap(ctx, transfer);
   close(completion); close(command[1]); close(ack[0]);
   int status; REQUIRE(waitpid(child, &status, 0) == child && WIFEXITED(status) && !WEXITSTATUS(status));
   screen->fence_reference(screen, &done, NULL);
   pipe_resource_reference(&resource, NULL);
   ctx->destroy(ctx); screen->destroy(screen);
   puts("PASS: real Gallium; 2 zero-IB server waits plus 4 zero-IB upload captures; later input first still pending 150ms; exact completion; nonblocking CPU refusal; 32768 bytes; cleanup");
   return 0;
}
