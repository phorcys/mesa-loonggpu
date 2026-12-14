/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Sparse resources own stable GPU and CPU address reservations. Backing
 * lifetime is tied to the kernel GPUVA and VMA references, never to a
 * borrowed VkDeviceMemory pointer after the submission has completed.
 */
#include "loonggpu_private.h"
#include "loonggpu_ioctl.h"
#include "util/u_math.h"
#include <sys/mman.h>

#define SPARSE_BATCH_MAX 1024

struct loonggpu_sparse {
   struct loonggpu_device_memory memory;
   uint64_t va;
   bool residency;
};

struct sparse_op {
   struct loonggpu_sparse *resource;
   struct drm_loonggpu_vm_bind_op bind;
   bool resident;
};

struct sparse_batch {
   struct sparse_op *ops;
   size_t count, capacity;
};

/* Only this backend needs a repeated GEM mapping. A native NULL PTE
 * backend can emit a different operation without changing API parsing. */
static VkResult
sparse_hole(struct loonggpu_device *device, struct loonggpu_sparse *resource,
            struct drm_loonggpu_vm_bind_op *op)
{
   if (!resource->residency) {
      op->op = DRM_LOONGGPU_VM_BIND_OP_UNMAP;
      return VK_SUCCESS;
   }
   struct loonggpu_winsys *ws = device->core->ws;
   /* Writable holes may alias across resources of this VkDevice. Their
    * contents are undefined after writes. Never advertise strict residency
    * or share this storage across devices. */
   if (!device->sparse_holes) {
      struct loonggpu_bo *bo = loonggpu_winsys_bo_create(ws, 2u << 20, 0);
      if (!bo)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      void *map;
      if (loonggpu_winsys_bo_map(ws, bo, &map)) {
         loonggpu_winsys_bo_destroy(ws, bo);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      memset(map, 0, bo->size);
      device->sparse_holes = bo;
   }
   const struct loonggpu_bo *bo = device->sparse_holes;
   op->offset = (op->addr - resource->va) % bo->size;
   op->range = MIN2(op->range, bo->size - op->offset);
   op->bo_handle = bo->handle;
   return VK_SUCCESS;
}

/* Only select a backend for a verified VM and image layout contract.
 * A native implementation can publish its own hole operation, block
 * geometry and residency guarantees independently of the product name. */
static const struct loonggpu_sparse_backend lg200_sparse = {
   .budget = LOONGGPU_SPARSE_BUDGET,
   .samples = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT,
   .properties.residencyAlignedMipSize = true,
   .software_feedback = true,
   .hole = sparse_hole,
   .format = loonggpu_sparse_format,
};

const struct loonggpu_sparse_backend *
loonggpu_sparse_backend_select(int fd, const struct loonggpu_drm_info *info)
{
   if (!(info->features & DRM_LOONGGPU_FEATURE_VM_BIND) ||
       info->gpu_page_size != (1u << LOONGGPU_RESIDENCY_PAGE_SHIFT) ||
       info->family != DRM_LOONGGPU_FAMILY_LG200 ||
       (info->has_target && info->core_gen != DRM_LOONGGPU_CORE_LG200))
      return NULL;
   uint64_t size;
   if (loonggpu_drm_query_param(fd, DRM_LOONGGPU_PARAM_VM_VA_SIZE, &size)) {
      /* Older v2 kernels only describe the VA window at VM creation. */
      uint32_t vm;
      uint64_t base;
      if (loonggpu_drm_vm_create(fd, 0, &vm, &base, &size))
         return NULL;
      if (loonggpu_drm_vm_destroy(fd, vm) || base)
         return NULL;
   }
   /* Reserve at least as much VA for ordinary memory and driver objects.
    * This also excludes the small identity window used for bring-up. */
   return size / 2 >= lg200_sparse.budget ? &lg200_sparse : NULL;
}

static VkResult
append_bind(struct loonggpu_device *device, struct sparse_batch *batch,
            struct loonggpu_device_memory *memory, const VkSparseMemoryBind *bind)
{
   struct loonggpu_winsys *ws = device->core->ws;
   struct loonggpu_sparse *resource = memory ? memory->sparse : NULL;
   VK_FROM_HANDLE(loonggpu_device_memory, backing, bind->memory);
   const uint64_t page = loonggpu_winsys_info(ws)->gpu_page_size;
   if (!resource || bind->flags || !bind->size ||
       (bind->resourceOffset | bind->size) % page ||
       bind->resourceOffset > memory->vk.size ||
       bind->size > memory->vk.size - bind->resourceOffset ||
       (backing && (!backing->bo || backing->bo->ws != ws ||
                    bind->memoryOffset % page ||
                    bind->memoryOffset > backing->vk.size ||
                    bind->size > backing->vk.size - bind->memoryOffset)))
      return VK_ERROR_UNKNOWN;

   for (uint64_t done = 0; done < bind->size;) {
      struct drm_loonggpu_vm_bind_op op = {
         .addr = resource->va + bind->resourceOffset + done,
         .range = bind->size - done,
         .op = DRM_LOONGGPU_VM_BIND_OP_REPLACE,
      };
      if (backing) {
         op.bo_handle = backing->bo->handle;
         op.offset = bind->memoryOffset + done;
      } else {
         VkResult result = device->sparse_backend->hole(device, resource, &op);
         if (result != VK_SUCCESS)
            return result;
      }
      if (op.bo_handle)
         op.flags = DRM_LOONGGPU_VM_BIND_READ | DRM_LOONGGPU_VM_BIND_WRITE;
      done += op.range;
      if (batch->count) {
         struct sparse_op *last = &batch->ops[batch->count - 1];
         if (last->resource == resource && last->bind.bo_handle == op.bo_handle &&
             last->resident == !!backing && last->bind.op == op.op && last->bind.addr + last->bind.range == op.addr &&
             (!op.bo_handle || last->bind.offset + last->bind.range == op.offset)) {
            last->bind.range += op.range;
            continue;
         }
      }
      if (batch->count == batch->capacity) {
         size_t capacity = batch->capacity ? batch->capacity * 2 : 16;
         if (capacity > SIZE_MAX / sizeof(struct sparse_op))
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         void *ops = realloc(batch->ops, capacity * sizeof(struct sparse_op));
         if (!ops)
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         batch->ops = ops;
         batch->capacity = capacity;
      }
      batch->ops[batch->count++] = (struct sparse_op){resource, op, !!backing};
   }
   return VK_SUCCESS;
}

/* GEM mmap expects the start of the VMA node. Move just the requested
 * subrange of a temporary mapping into the resource's private reservation. */
static int
alias_pages(int fd, const struct sparse_op *entry)
{
   const struct drm_loonggpu_vm_bind_op *op = &entry->bind;
   uint8_t *base = entry->resource->memory.map;
   void *dst = base + (op->addr - entry->resource->va);
   if (!op->bo_handle)
      return mmap(dst, op->range, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS |
                  MAP_NORESERVE | MAP_FIXED, -1, 0) == MAP_FAILED ? -errno : 0;
   void *map;
   int ret = loonggpu_drm_gem_mmap_at(fd, op->bo_handle, op->offset + op->range,
                                      PROT_READ | PROT_WRITE, op->offset ? NULL : dst, &map);
   if (ret || !op->offset)
      return ret;
   if (mremap((uint8_t *)map + op->offset, op->range, op->range,
              MREMAP_MAYMOVE | MREMAP_FIXED, dst) == MAP_FAILED) {
      ret = -errno;
      munmap(map, op->offset + op->range);
   } else {
      munmap(map, op->offset);
   }
   return ret;
}

static VkResult
apply_batch(struct loonggpu_device *device, const struct sparse_batch *batch)
{
   struct loonggpu_winsys *ws = device->core->ws;
   int fd = loonggpu_winsys_fd(ws);
   struct drm_loonggpu_vm_bind_op ops[SPARSE_BATCH_MAX];
   for (size_t i = 0; i < batch->count;) {
      unsigned count = MIN2(batch->count - i, ARRAY_SIZE(ops));
      for (unsigned j = 0; j < count; j++)
         ops[j] = batch->ops[i + j].bind;
      int ret = loonggpu_drm_vm_bind(fd, loonggpu_winsys_vm(ws), 0, ops, count,
                                      NULL, 0, NULL, 0);
      if (ret) {
         if (i)
            return vk_device_set_lost(&device->vk, "partial sparse VM_BIND: %d", ret);
         return loonggpu_vk_memory_result(device->core, ret, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
      /* The whole ioctl has committed, even if a CPU alias fails later. */
      for (unsigned j = 0; j < count; j++)
         batch->ops[i + j].resource->memory.bo->sparse_bound = true;
      for (unsigned j = 0; j < count; j++) {
         ret = alias_pages(fd, &batch->ops[i + j]);
         if (ret)
            return vk_device_set_lost(&device->vk, "sparse CPU alias: %d", ret);
         const struct sparse_op *op = &batch->ops[i + j];
         struct loonggpu_vk_bo *map = op->resource->memory.residency;
         if (map) {
            uint32_t *pages = (uint32_t *)((uint8_t *)map->map + LOONGGPU_RESIDENCY_HEADER);
            uint64_t first = (op->bind.addr - op->resource->va) >> LOONGGPU_RESIDENCY_PAGE_SHIFT;
            uint64_t count = op->bind.range >> LOONGGPU_RESIDENCY_PAGE_SHIFT;
            for (uint64_t page = first; page < first + count; page++)
               pages[page] = !op->resident;
         }
      }
      i += count;
   }
   return VK_SUCCESS;
}

/* A row of independent tile groups maps to a contiguous run of pages.
 * The memory side is densely packed in x, y, z order. The image side can
 * have padding between rows or slices. */
static VkResult
append_image_bind(struct loonggpu_device *device, struct sparse_batch *batch,
                  struct loonggpu_image *image, const VkSparseImageMemoryBind *bind)
{
   const VkSparseImageMemoryRequirements *req = &image->sparse_req;
   const VkExtent3D g = req->formatProperties.imageGranularity;
   const unsigned lod = bind->subresource.mipLevel;
   const unsigned layer = bind->subresource.arrayLayer;
   const VkOffset3D off = bind->offset;
   const VkExtent3D size = bind->extent;
   if (lod >= req->imageMipTailFirstLod || layer >= image->vk.array_layers ||
       bind->flags || bind->subresource.aspectMask != req->formatProperties.aspectMask ||
       off.x < 0 || off.y < 0 || off.z < 0 || !size.width || !size.height || !size.depth ||
       off.x % g.width || off.y % g.height ||
       (uint64_t)off.x + size.width > u_minify(image->vk.extent.width, lod) ||
       (uint64_t)off.y + size.height > u_minify(image->vk.extent.height, lod) ||
       (uint64_t)off.z + size.depth > u_minify(image->vk.extent.depth, lod))
      return VK_ERROR_UNKNOWN;

   const uint64_t page = loonggpu_winsys_info(device->core->ws)->gpu_page_size;
   const struct loonggpu_image_level *level = &image->levels[lod];
   /* Sparse binds always consume complete blocks, including a short
    * final extent. append_bind bounds the rounded run on both sides. */
   VkSparseMemoryBind row = {
      .size = DIV_ROUND_UP(size.width, g.width) * page,
      .memory = bind->memory, .memoryOffset = bind->memoryOffset,
   };
   for (unsigned z = 0; z < size.depth; z++) {
      const uint64_t base = layer * image->layer_stride + level->offset +
                            (off.z + z) * level->size + (off.x / g.width) * page;
      for (unsigned y = 0; y < size.height; y += g.height) {
         row.resourceOffset = base + (off.y + y) * level->row_pitch * image->vk.samples;
         VkResult result = append_bind(device, batch, image->memory, &row);
         if (result != VK_SUCCESS)
            return result;
         row.memoryOffset += row.size;
      }
   }
   return VK_SUCCESS;
}

VkResult
loonggpu_sparse_submit(struct loonggpu_device *device, const struct vk_queue_submit *submit)
{
   struct sparse_batch batch = {0};
   VkResult result = VK_SUCCESS;
   simple_mtx_lock(&device->sparse_lock);
   for (uint32_t i = 0; i < submit->buffer_bind_count; i++) {
      const VkSparseBufferMemoryBindInfo *info = &submit->buffer_binds[i];
      VK_FROM_HANDLE(loonggpu_buffer, buffer, info->buffer);
      for (uint32_t b = 0; b < info->bindCount; b++) {
         result = append_bind(device, &batch, buffer->memory, &info->pBinds[b]);
         if (result != VK_SUCCESS)
            goto out;
      }
   }
   for (uint32_t i = 0; i < submit->image_opaque_bind_count; i++) {
      const VkSparseImageOpaqueMemoryBindInfo *info = &submit->image_opaque_binds[i];
      VK_FROM_HANDLE(loonggpu_image, image, info->image);
      for (uint32_t b = 0; b < info->bindCount; b++) {
         result = append_bind(device, &batch, image->memory, &info->pBinds[b]);
         if (result != VK_SUCCESS)
            goto out;
      }
   }
   for (uint32_t i = 0; i < submit->image_bind_count; i++) {
      const VkSparseImageMemoryBindInfo *info = &submit->image_binds[i];
      VK_FROM_HANDLE(loonggpu_image, image, info->image);
      for (uint32_t b = 0; b < info->bindCount; b++) {
         result = append_image_bind(device, &batch, image, &info->pBinds[b]);
         if (result != VK_SUCCESS)
            goto out;
      }
   }
   result = apply_batch(device, &batch);
out:
   simple_mtx_unlock(&device->sparse_lock);
   free(batch.ops);
   return result;
}

VkResult
loonggpu_sparse_create(struct loonggpu_device *device, uint64_t size,
                       bool addressable, bool residency, uint64_t *va,
                       uint64_t *token, uint64_t *gpu_va,
                       struct loonggpu_device_memory **memory)
{
   struct loonggpu_winsys *ws = device->core->ws;
   if (!device->sparse_backend || !size || size > device->sparse_backend->budget)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   uint64_t range = ALIGN_POT(size, (uint64_t)loonggpu_winsys_info(ws)->gpu_page_size);
   struct loonggpu_sparse *resource = calloc(1, sizeof(*resource));
   if (!resource)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   simple_mtx_lock(&device->sparse_lock);
   VkResult result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
   if (range > device->sparse_backend->budget - device->sparse_bytes)
      goto fail;
   if (!*token) {
      *va = addressable ? loonggpu_winsys_va_alloc_shader_address(ws, size) :
                          loonggpu_winsys_va_alloc(ws, size);
      if (*va == UINT64_MAX)
         goto fail;
      *token = loonggpu_winsys_va_token(ws, *va);
   }
   resource->va = *va;
   resource->residency = residency;
   resource->memory.sparse = resource;
   resource->memory.vk.size = range;
   /* Until the BO takes ownership, DestroyBuffer / DestroyImage releases
    * the token on failure, including a capture-replay reservation. */
   resource->memory.bo = loonggpu_winsys_sparse_create(ws, *va, *token);
   if (!resource->memory.bo)
      goto fail;
   resource->memory.map = resource->memory.bo->map;
   if (residency && device->sparse_backend->software_feedback &&
       device->vk.enabled_features.shaderResourceResidency) {
      uint64_t bytes = LOONGGPU_RESIDENCY_HEADER + 4 * (range >> LOONGGPU_RESIDENCY_PAGE_SHIFT);
      result = loonggpu_vk_bo_create(device->core, bytes, 0, &resource->memory.residency);
      if (result != VK_SUCCESS) {
         loonggpu_winsys_bo_destroy(ws, resource->memory.bo);
         *token = 0;
         goto fail;
      }
      memset(resource->memory.residency->map, 0, LOONGGPU_RESIDENCY_HEADER);
   }
   if (residency) {
      struct sparse_batch batch = {0};
      result = append_bind(device, &batch, &resource->memory,
                           &(VkSparseMemoryBind){.size = range});
      if (result == VK_SUCCESS)
         result = apply_batch(device, &batch);
      free(batch.ops);
      if (result != VK_SUCCESS) {
         loonggpu_winsys_bo_destroy(ws, resource->memory.bo);
         *token = 0;
         goto fail;
      }
   }
   device->sparse_bytes += range;
   *gpu_va = loonggpu_winsys_gpu_va(ws, *va);
   *memory = &resource->memory;
   simple_mtx_unlock(&device->sparse_lock);
   return VK_SUCCESS;
fail:
   loonggpu_vk_bo_destroy(device->core, resource->memory.residency);
   simple_mtx_unlock(&device->sparse_lock);
   free(resource);
   return result;
}

void
loonggpu_sparse_destroy(struct loonggpu_device *device, struct loonggpu_device_memory *memory)
{
   simple_mtx_lock(&device->sparse_lock);
   device->sparse_bytes -= memory->vk.size;
   simple_mtx_unlock(&device->sparse_lock);
   loonggpu_winsys_bo_destroy(device->core->ws, memory->bo);
   loonggpu_vk_bo_destroy(device->core, memory->residency);
   free(memory->sparse);
}
