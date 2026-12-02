/* SPDX-License-Identifier: MIT */
/* Opt-in native adapter lifecycle. No shader, command payload or display IOCTL. */
#include "../loong_drm_public.h"
#include "loonggpu/common/loong_winsys.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define REQUIRE(c) do { if (!(c)) { \
   fprintf(stderr, "FAIL line %d: %s (errno=%d)\n", __LINE__, #c, errno); \
   exit(1); } } while (0)

int main(int argc, char **argv)
{
   if (argc != 2) {
      fprintf(stderr, "usage: %s /dev/dri/renderD128\n", argv[0]);
      return 2;
   }
   alarm(30);
   int fd = open(argv[1], O_RDWR | O_CLOEXEC);
   REQUIRE(fd >= 0);
   struct loong_winsys *ws = loong_drm_winsys_create(fd);
   close(fd);
   REQUIRE(ws);
   const struct loong_winsys_info *info = ws->get_info(ws);
   printf("adapter=%s page=%llu\n", info->name, (unsigned long long)info->min_alignment);
   struct loong_cs_context *ctx;
   REQUIRE(!ws->cs_context_create(ws, &ctx));
   struct loong_bo *bo;
   uint64_t size = 2 * info->min_alignment, address;
   REQUIRE(!ws->bo_create(ws, size, info->min_alignment,
                          LOONG_BO_DOMAIN_GTT, LOONG_BO_CPU_ACCESS, &bo));
   void *map;
   REQUIRE(!ws->bo_map(bo, &map));
   struct loong_cpu_lease *lease;
   REQUIRE(!ws->bo_cpu_access_begin(bo, 0, size, LOONG_CPU_WRITE, 5000000000, &lease));
   memset(map, 0xa5, size);
   REQUIRE(!ws->bo_cpu_access_end(lease));
   struct loong_va *va;
   REQUIRE(!ws->va_alloc(ws, size, info->min_alignment, &va, &address));
   REQUIRE(!ws->bo_va_map(bo, 0, size, va, LOONG_VA_READ | LOONG_VA_WRITE));
   struct loong_bo_list *list;
   REQUIRE(!ws->bo_list_create(ws, 1, &bo, NULL, &list));
   struct loong_submit_receipt receipt;
   struct loong_cs_submit s = {.receipt = &receipt, .resources = list};
   struct loong_fence *f;
   /* Zero IB: order/capture the mapping, publish a normal exact completion. */
   REQUIRE(!ws->cs_submit(ctx, &s, &f));
   REQUIRE(receipt.acceptance == LOONG_SUBMIT_ACCEPTED);
   struct loong_result result;
   REQUIRE(!ws->fence_query(f, 5000000000, &result));
   REQUIRE(loong_result_may_reclaim(&result));
   for (unsigned type = LOONG_FENCE_FD_SYNC_FILE; type <= LOONG_FENCE_FD_SYNCOBJ; ++type) {
      int exported;
      REQUIRE(!ws->fence_export_fd(f, type, &exported));
      REQUIRE(fcntl(exported, F_GETFD) & FD_CLOEXEC);
      struct loong_fence *imported;
      REQUIRE(!ws->fence_import_fd(ws, exported, type, &imported));
      close(exported);
      REQUIRE(!ws->fence_query(imported, 5000000000, &result));
      REQUIRE(result.state == LOONG_RESULT_EXTERNAL_DONE && !result.reclaim_safe);
      s.dependencies = &imported; s.dependency_count = 1;
      struct loong_fence *ordered;
      REQUIRE(!ws->cs_submit(ctx, &s, &ordered));
      REQUIRE(!ws->fence_query(ordered, 5000000000, &result));
      REQUIRE(loong_result_may_reclaim(&result));
      ws->fence_reference(&ordered, NULL);
      ws->fence_reference(&imported, NULL);
   }
   REQUIRE(!ws->bo_cpu_access_begin(bo, 0, size, LOONG_CPU_READ, 5000000000, &lease));
   for (uint64_t i = 0; i < size; ++i) REQUIRE(((unsigned char *)map)[i] == 0xa5);
   REQUIRE(!ws->bo_cpu_access_end(lease));
   REQUIRE(loong_address_contains(ws->address_space, address, size));
   REQUIRE(!loong_address_contains(ws->address_space, address + size - 1, 2));
   struct loong_winsys *other = loong_drm_winsys_create(ws->get_fd(ws));
   REQUIRE(other);
   REQUIRE(!loong_address_contains(other->address_space, address, 1));
   struct loong_bo *other_bo;
   struct loong_va *other_va;
   uint64_t other_address;
   REQUIRE(!other->bo_create(other, size, info->min_alignment,
                             LOONG_BO_DOMAIN_GTT, LOONG_BO_CPU_ACCESS, &other_bo));
   REQUIRE(!other->va_alloc(other, size, info->min_alignment, &other_va, &other_address));
   printf("VM GPU addresses: 0x%llx and 0x%llx\n",
          (unsigned long long)address, (unsigned long long)other_address);
   REQUIRE(!loong_address_contains(other->address_space, other_address, 1));
   REQUIRE(!other->bo_va_map(other_bo, 0, size, other_va, LOONG_VA_READ));
   REQUIRE(loong_address_contains(other->address_space, other_address, size));
   if (other_address != address) {
      REQUIRE(!loong_address_contains(ws->address_space, other_address, 1));
      REQUIRE(!loong_address_contains(other->address_space, address, 1));
   }
   REQUIRE(!ws->bo_list_destroy(list));
   REQUIRE(!ws->bo_va_unmap(bo, 0, size, va));
   REQUIRE(!loong_address_contains(ws->address_space, address, 1));
   REQUIRE(loong_address_contains(other->address_space, other_address, size));
   REQUIRE(!ws->va_free(va));
   REQUIRE(!other->bo_va_unmap(other_bo, 0, size, other_va));
   REQUIRE(!loong_address_contains(other->address_space, other_address, 1));
   REQUIRE(!other->va_free(other_va));
   bool other_busy = true;
   REQUIRE(!other->bo_wait_idle(other_bo, 5000000000, &other_busy) && !other_busy);
   other->bo_destroy(other_bo); other->destroy(other);
   bool busy = true;
   REQUIRE(!ws->bo_wait_idle(bo, 5000000000, &busy) && !busy);
   uint32_t kms_handle = 0;
   REQUIRE(!ws->bo_export(bo, LOONG_BO_HANDLE_KMS, &kms_handle));
   REQUIRE(kms_handle != 0);
   uint32_t dma_fd;
   REQUIRE(!ws->bo_export(bo, LOONG_BO_HANDLE_FD, &dma_fd));
   struct loong_bo *alias;
   uint64_t imported_size;
   REQUIRE(!ws->bo_import(ws, LOONG_BO_HANDLE_FD, dma_fd, 0, &alias, &imported_size));
   REQUIRE(imported_size == size && ws->bo_get_id(bo) == ws->bo_get_id(alias));
   ws->bo_destroy(alias);
   REQUIRE(!ws->bo_import(ws, LOONG_BO_HANDLE_FD, dma_fd, 1, &alias, &imported_size));
   close((int)dma_fd);
   REQUIRE(imported_size == size && ws->bo_get_id(bo) == ws->bo_get_id(alias));
   ws->bo_destroy(alias);
   /* A sized regular FD passes fstat but must fail real PRIME admission. */
   int regular = memfd_create("not-a-dmabuf", MFD_CLOEXEC);
   REQUIRE(regular >= 0 && !ftruncate(regular, size));
   REQUIRE(ws->bo_import(ws, LOONG_BO_HANDLE_FD, regular, 0, &alias, &imported_size) < 0);
   REQUIRE(!alias && !imported_size);
   close(regular);
   ws->bo_destroy(bo);
   ws->fence_reference(&f, NULL);
   REQUIRE(!ws->cs_context_destroy(ctx));
   ws->destroy(ws);
   printf("PASS: 3 zero-IB submissions; %llu unchanged CPU bytes; fence snapshots; PRIME exact size with absent/stale hints; regular FD rejected; two VM address scopes; cleanup\n",
          (unsigned long long)size);
   return 0;
}
