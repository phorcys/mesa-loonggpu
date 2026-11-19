/* SPDX-License-Identifier: MIT */
/* Explicit submission bridged to implicit dma-buf reservation consumers. */
#include "loonggpu_winsys_private.h"
#include "loonggpu_sync.h"
#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <xf86drm.h>

static int dmabuf_ioctl(int fd, unsigned long request, void *arg)
{
   int ret;
   do {
      ret = ioctl(fd, request, arg);
   } while (ret < 0 && (errno == EINTR || errno == EAGAIN));
   return ret < 0 ? -errno : 0;
}

static uint32_t dmabuf_access(uint32_t access)
{
   return ((access & LOONGGPU_RESOURCE_ACCESS_READ) ? DMA_BUF_SYNC_READ : 0) |
          ((access & LOONGGPU_RESOURCE_ACCESS_WRITE) ? DMA_BUF_SYNC_WRITE : 0);
}

void loonggpu_dmabuf_finish(struct loonggpu_winsys *ws,
                            struct loonggpu_dmabuf_batch *batch)
{
   for (uint32_t i = 0; i < batch->count; i++) {
      if (batch->bos[i].input)
         loonggpu_winsys_syncobj_destroy(ws, batch->bos[i].input);
      if (batch->bos[i].fd >= 0)
         close(batch->bos[i].fd);
   }
   free(batch->bos);
   *batch = (struct loonggpu_dmabuf_batch){0};
}

int loonggpu_dmabuf_prepare(struct loonggpu_winsys *ws,
                            struct loonggpu_resources *resources,
                            struct loonggpu_dmabuf_batch *batch)
{
   int ret = loonggpu_winsys_resources_external(resources, &batch->bos, &batch->count);
   if (ret) return ret;
   for (uint32_t i = 0; i < batch->count; i++) {
      struct loonggpu_external_bo *bo = &batch->bos[i];
      if (drmPrimeHandleToFD(loonggpu_winsys_fd(ws), bo->handle,
                            DRM_CLOEXEC | DRM_RDWR, &bo->fd)) {
         ret = -errno;
         goto fail;
      }
      struct dma_buf_export_sync_file export = {
         .flags = dmabuf_access(bo->access), .fd = -1};
      ret = dmabuf_ioctl(bo->fd, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &export);
      if (ret) {
         if (export.fd >= 0) close(export.fd);
         goto fail;
      }
      if (export.fd < 0) { ret = -EBADF; goto fail; }
      /* SYNC_IOC_MERGE drops already-signaled fences, including errors.
       * Preserve each snapshot as an exact binary input; managed submission
       * folds large vectors through tracked jobs without discarding errors. */
      ret = loonggpu_winsys_syncobj_create(ws, &bo->input);
      if (!ret) {
         const struct loonggpu_sync sync = {.handle = bo->input};
         ret = loonggpu_sync_import_sync_file(ws, &sync, 0, export.fd);
      }
      close(export.fd);
      if (ret) goto fail;
   }
   return 0;
fail:
   loonggpu_dmabuf_finish(ws, batch);
   return ret;
}

int loonggpu_dmabuf_publish(struct loonggpu_winsys *ws,
                            struct loonggpu_dmabuf_batch *batch, uint32_t done)
{
   if (!batch->count) return 0;
   const struct loonggpu_sync sync = {.handle = done};
   int completion = -1;
   int ret = loonggpu_sync_export_sync_file(ws, &sync, 0, &completion);
   if (ret) return ret;
   /* EXEC is already accepted. Publish to every BO even if one import fails;
    * the caller still owns exclusion and receives the first publication error. */
   for (uint32_t i = 0; i < batch->count; i++) {
      struct dma_buf_import_sync_file import = {
         .flags = dmabuf_access(batch->bos[i].access), .fd = completion};
      int error = dmabuf_ioctl(batch->bos[i].fd, DMA_BUF_IOCTL_IMPORT_SYNC_FILE, &import);
      if (!ret) ret = error;
   }
   close(completion);
   return ret;
}
