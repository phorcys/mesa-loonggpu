/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loong_shader_upload.h"

#include "lco_compile.h"
#include "loong_winsys.h"

#include <errno.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

static void
loong_upload_error(char *error, size_t error_size, const char *operation,
                   int status)
{
   if (error && error_size)
      snprintf(error, error_size, "shader %s failed (%d)", operation, status);
}

/*
 * Shared body: allocate, map, copy @data_size bytes of @data, zero-fill the
 * padding, then create and map the VA.  Both public entry points differ only
 * in how they validate their source, so the allocation path stays in one
 * place.
 */
static int
loong_shader_upload_create_copy(struct loong_winsys *ws, const void *data,
                                size_t data_size,
                                struct loong_shader_upload *upload,
                                char *error, size_t error_size)
{
   if (upload)
      memset(upload, 0, sizeof(*upload));
   if (!ws || !data || !data_size || !upload) {
      loong_upload_error(error, error_size, "upload validation", -EINVAL);
      return -EINVAL;
   }

   const struct loong_winsys_info *info = ws->get_info(ws);
   uint64_t alignment = info->min_alignment;
   const uint64_t tail_pages = LOONG_SHADER_FETCH_TAIL_PAGES;
   if (!alignment || (alignment & (alignment - 1)) ||
       data_size > UINT64_MAX - (tail_pages + 1) * alignment + 1) {
      loong_upload_error(error, error_size, "alignment validation", -EINVAL);
      return -EINVAL;
   }

   /* The LG200 front-end streams instructions ahead of the program counter and
    * does not stop at the end of the code image.  A mapping that ends at the
    * image therefore makes the fetch read the first page past it and raises a
    * protection fault the kernel cannot resolve.  The overshoot is finite and
    * shorter than one alignment page, so keep LOONG_SHADER_FETCH_TAIL_PAGES
    * whole zeroed pages mapped after every image.  The tail is never
    * executed: every stage ends in its own terminator. */
   const uint64_t alloc_size =
      ((data_size + alignment - 1) & ~(alignment - 1)) +
      tail_pages * alignment;
   struct loong_bo *bo = NULL;
   struct loong_va *va = NULL;
   uint64_t gpu_address = 0;
   void *map = NULL;
   bool cpu_mapped = false;

   int ret = ws->bo_create(ws, alloc_size, alignment, LOONG_BO_DOMAIN_GTT,
                           LOONG_BO_CPU_ACCESS, &bo);
   if (ret || !bo || ws->bo_get_size(bo) < alloc_size) {
      ret = ret ? ret : -EIO;
      loong_upload_error(error, error_size, "BO allocation", ret);
      goto fail;
   }
   loong_bo_alloc_trace_used("shader-bin", data_size, alloc_size, bo);

   ret = ws->bo_map(bo, &map);
   cpu_mapped = ret == 0;
   if (ret || !map) {
      ret = ret ? ret : -EIO;
      loong_upload_error(error, error_size, "BO map", ret);
      goto fail;
   }
   memcpy(map, data, data_size);
   memset((uint8_t *)map + data_size, 0, alloc_size - data_size);
   ret = ws->bo_unmap(bo);
   cpu_mapped = false;
   map = NULL;
   if (ret) {
      loong_upload_error(error, error_size, "BO unmap", ret);
      goto fail;
   }

   ret = ws->va_alloc(ws, alloc_size, alignment, &va, &gpu_address);
   if (ret || !va) {
      ret = ret ? ret : -EIO;
      loong_upload_error(error, error_size, "VA allocation", ret);
      goto fail;
   }

   ret = ws->bo_va_map(bo, 0, alloc_size, va,
                       LOONG_VA_READ | LOONG_VA_EXECUTE);
   if (ret) {
      loong_upload_error(error, error_size, "VA map", ret);
      goto fail;
   }

   upload->bo = bo;
   upload->va = va;
   upload->gpu_address = gpu_address;
   upload->alloc_size = alloc_size;
   if (error && error_size)
      error[0] = '\0';
   return 0;

fail:
   if (cpu_mapped)
      ws->bo_unmap(bo);
   if (va)
      ws->va_free(va);
   if (bo)
      ws->bo_destroy(bo);
   return ret;
}

int
loong_shader_upload_create(struct loong_winsys *ws,
                           const struct lco_binary *binary,
                           struct loong_shader_upload *upload,
                           char *error, size_t error_size)
{
   if (upload)
      memset(upload, 0, sizeof(*upload));
   if (!binary || !binary->code || !binary->code_size ||
       !lco_target_is_lg200(binary->info.target) ||
       binary->info.binary_size != binary->code_size) {
      loong_upload_error(error, error_size, "upload validation", -EINVAL);
      return -EINVAL;
   }
   return loong_shader_upload_create_copy(ws, binary->code, binary->code_size,
                                          upload, error, error_size);
}

int
loong_shader_upload_create_data(struct loong_winsys *ws, const void *data,
                                size_t data_size,
                                struct loong_shader_upload *upload,
                                char *error, size_t error_size)
{
   return loong_shader_upload_create_copy(ws, data, data_size, upload, error,
                                          error_size);
}

void
loong_shader_upload_destroy(struct loong_winsys *ws,
                            struct loong_shader_upload *upload)
{
   if (!ws || !upload || !upload->bo)
      return;

   int ret = ws->bo_va_unmap(upload->bo, 0, upload->alloc_size, upload->va);
   if (ret) {
      fprintf(stderr,
              "loong: shader VA unmap failed (%d); retaining upload to avoid VA reuse\n",
              ret);
      return;
   }

   ret = ws->va_free(upload->va);
   if (ret) {
      fprintf(stderr,
              "loong: shader VA free failed (%d); retaining upload to avoid VA reuse\n",
              ret);
      return;
   }

   ws->bo_destroy(upload->bo);
   memset(upload, 0, sizeof(*upload));
}
