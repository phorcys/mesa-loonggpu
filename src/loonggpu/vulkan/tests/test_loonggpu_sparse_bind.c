/* SPDX-License-Identifier: MIT */
/* Private QueueBindSparse experiment. Only this executable
 * replaces driver_submit. The ICD does not advertise sparse resources.
 * The offline test runs by default. Both --lg200-* cases need a real render node.
 */
#include "../loonggpu_private.h"
#include "loonggpu_entrypoints.h"
#include "loonggpu_ioctl.h"
#include "loonggpu_xdma.h"
#include "loong_bpipe.h"
#include "vk_common_entrypoints.h"
#include "util/os_time.h"

#define PAGE_BYTES 16384u
#define TIMEOUT_NS 3000000000ull
#define CHECK(expr) do { int r = (expr); if (r) { \
   fprintf(stderr, "%s failed (%d) at %d\n", #expr, r, __LINE__); abort(); \
} } while (0)

static struct loonggpu_vk_device *core;
static VkBuffer buffer;
static VkImage image;
static uint64_t va;
static VkResult (*normal_submit)(struct vk_queue *, struct vk_queue_submit *);

static bool
valid_span(uint64_t offset, uint64_t bytes, uint64_t limit)
{
   return bytes && !((offset | bytes) % PAGE_BYTES) &&
          offset <= limit && bytes <= limit - offset;
}

static bool
make_op(const VkSparseMemoryBind *bind, struct drm_loonggpu_vm_bind_op *op)
{
   if (bind->flags || !valid_span(bind->resourceOffset, bind->size, 2 * PAGE_BYTES))
      return false;
   *op = (struct drm_loonggpu_vm_bind_op) {
      .op = DRM_LOONGGPU_VM_BIND_OP_UNMAP,
      .addr = va + bind->resourceOffset,
      .range = bind->size,
   };
   if (!bind->memory)
      return true;
   VK_FROM_HANDLE(loonggpu_device_memory, mem, bind->memory);
   if (!mem->bo || mem->bo->ws != core->ws ||
       !valid_span(bind->memoryOffset, bind->size, mem->vk.size))
      return false;
   op->op = DRM_LOONGGPU_VM_BIND_OP_REPLACE;
   op->flags = DRM_LOONGGPU_VM_BIND_READ | DRM_LOONGGPU_VM_BIND_WRITE;
   op->bo_handle = mem->bo->handle;
   op->offset = bind->memoryOffset;
   return true;
}

static struct drm_loonggpu_sync
native_sync(struct vk_sync *sync, uint64_t value)
{
   struct vk_drm_syncobj *drm = vk_sync_as_drm_syncobj(sync);
   assert(drm);
   bool timeline = sync->flags & VK_SYNC_IS_TIMELINE;
   return (struct drm_loonggpu_sync) {
      .handle = drm->syncobj,
      .flags = timeline ? DRM_LOONGGPU_SYNC_TIMELINE : 0,
      .point = timeline ? value : 0,
   };
}

/* Submit a single atomic VM_BIND per bind info. Include the queue's previous
 * serial and publish the next serial on the same completion as the fence. */
static VkResult
bind_submit(struct vk_queue *vk, struct vk_queue_submit *submit)
{
   if (!vk_queue_submit_has_bind(submit))
      return normal_submit(vk, submit);
   struct loonggpu_queue *queue = container_of(vk, struct loonggpu_queue, vk);
   const VkSparseMemoryBind *binds;
   uint32_t count;
   struct drm_loonggpu_vm_bind_op ops[2];
   struct drm_loonggpu_sync in[2], out[3];
   assert(!submit->image_bind_count);
   if (image) {
      const VkSparseImageOpaqueMemoryBindInfo *info = submit->image_opaque_binds;
      assert(!submit->buffer_bind_count && submit->image_opaque_bind_count == 1 &&
             info->image == image);
      count = info->bindCount;
      binds = info->pBinds;
   } else {
      const VkSparseBufferMemoryBindInfo *info = submit->buffer_binds;
      assert(!submit->image_opaque_bind_count && submit->buffer_bind_count == 1 &&
             info->buffer == buffer);
      count = info->bindCount;
      binds = info->pBinds;
   }
   assert(count && count <= ARRAY_SIZE(ops));
   assert(submit->wait_count <= 1 && submit->signal_count <= 2);
   for (unsigned i = 0; i < count; i++)
      assert(make_op(&binds[i], &ops[i]));
   unsigned ni = 0, no = 0;
   if (submit->wait_count)
      in[ni++] = native_sync(submit->waits[0].sync, submit->waits[0].wait_value);
   for (unsigned i = 0; i < submit->signal_count; i++)
      out[no++] = native_sync(submit->signals[i].sync, submit->signals[i].signal_value);
   struct drm_loonggpu_sync serial = {
      .handle = queue->serial, .flags = DRM_LOONGGPU_SYNC_TIMELINE,
      .point = queue->serial_point,
   };
   if (serial.point)
      in[ni++] = serial;
   serial.point++;
   out[no++] = serial;
   CHECK(loonggpu_drm_vm_bind_syncs(loonggpu_winsys_fd(core->ws),
         loonggpu_winsys_vm(core->ws), 0, ops, count, in, ni, out, no));
   queue->serial_point++;
   return VK_SUCCESS;
}

static uint32_t
pattern(unsigned id, unsigned word)
{
   return (id ? 0x934f0000u : 0x41ab0000u) ^ word;
}

/* Only read fully populated ranges. Two guard pages surround the copy.
 * All storage stays alive until the native fence has completed. */
static void
check_pages(unsigned first, bool bpipe)
{
   struct loonggpu_vk_bo *ib, *dst;
   CHECK(loonggpu_vk_bo_create(core, PAGE_BYTES, 0, &ib));
   CHECK(loonggpu_vk_bo_create(core, 4 * PAGE_BYTES, 0, &dst));
   memset(dst->map, 0xa5, 4 * PAGE_BYTES);
   uint64_t src = loonggpu_winsys_gpu_va(core->ws, va);
   uint64_t target = dst->gpu_va + PAGE_BYTES;
   uint32_t dw;
   if (bpipe) {
      assert(image && core->bpipe_queue);
      struct loong_bpipe_copy copy = {
         .src = {src, 2 * PAGE_BYTES, 128, 64, 128},
         .dst = {target, 2 * PAGE_BYTES, 128, 64, 128},
         .width = 128, .height = 64,
      };
      dw = loong_bpipe_copy_pack(ib->map, PAGE_BYTES / 4, &copy);
      assert(dw == LOON_BPIPE_FILL_DW);
   } else {
      dw = loonggpu_xdma_linear_size(src, target, 2 * PAGE_BYTES, false);
      assert(dw && dw <= PAGE_BYTES / 4);
      assert(loonggpu_xdma_linear_pack(ib->map, dw, src, target, 2 * PAGE_BYTES, 0, false));
   }
   struct drm_loonggpu_exec_ib exec = { .addr = ib->va, .size_dw = dw };
   int fd = loonggpu_winsys_fd(core->ws);
   struct drm_loonggpu_sync done = {0};
   CHECK(drmSyncobjCreate(fd, 0, &done.handle));
   uint32_t queue = bpipe ? core->bpipe_queue : core->xdma_queue;
   CHECK(loonggpu_drm_exec_syncs(fd, queue, 0, &exec, 1, NULL, 0, &done, 1));
   CHECK(drmSyncobjWait(fd, &done.handle, 1, os_time_get_nano() + TIMEOUT_NS, 0, NULL));
   CHECK(drmSyncobjDestroy(fd, done.handle));
   const uint32_t *words = dst->map;
   for (unsigned i = 0; i < PAGE_BYTES / 4; i++) {
      assert(words[i] == 0xa5a5a5a5 && words[3 * PAGE_BYTES / 4 + i] == 0xa5a5a5a5);
      assert(words[PAGE_BYTES / 4 + i] == pattern(first, i));
      assert(words[PAGE_BYTES / 2 + i] == pattern(first ^ 1, i));
   }
   loonggpu_vk_bo_destroy(core, dst);
   loonggpu_vk_bo_destroy(core, ib);
}

static void
check_mapping(unsigned first)
{
   check_pages(first, false);
   if (image)
      check_pages(first, true);
}

#define API(name) ((PFN_vk##name)loonggpu_GetInstanceProcAddr(instance, "vk" #name))

/* Keep the public capability checks separate from the private callback. */
static void
check_sparse_disabled(VkInstance instance, VkPhysicalDevice phys)
{
   VkPhysicalDeviceFeatures f;
   API(GetPhysicalDeviceFeatures)(phys, &f);
   assert(!f.sparseBinding && !f.sparseResidencyBuffer &&
          !f.sparseResidencyImage2D && !f.sparseResidencyImage3D &&
          !f.sparseResidency2Samples && !f.sparseResidency4Samples &&
          !f.sparseResidency8Samples && !f.sparseResidency16Samples &&
          !f.sparseResidencyAliased && !f.shaderResourceResidency);
   VkPhysicalDeviceProperties props;
   API(GetPhysicalDeviceProperties)(phys, &props);
   assert(!props.limits.sparseAddressSpaceSize);
   VkQueueFamilyProperties families[8];
   uint32_t count;
   API(GetPhysicalDeviceQueueFamilyProperties)(phys, &count, NULL);
   assert(count && count <= ARRAY_SIZE(families));
   API(GetPhysicalDeviceQueueFamilyProperties)(phys, &count, families);
   for (unsigned i = 0; i < count; i++)
      assert(!(families[i].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT));

   VkPhysicalDeviceImageFormatInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .format = VK_FORMAT_R8G8B8A8_UNORM, .type = VK_IMAGE_TYPE_2D,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   VkImageFormatProperties2 out = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
   };
   for (unsigned i = 0; i < 2; i++) {
      info.tiling = i ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL;
      info.flags = 0;
      CHECK(API(GetPhysicalDeviceImageFormatProperties2)(phys, &info, &out));
      info.flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
      assert(API(GetPhysicalDeviceImageFormatProperties2)(phys, &info, &out) ==
             VK_ERROR_FORMAT_NOT_SUPPORTED);
      const VkImageFormatProperties *p = &out.imageFormatProperties;
      assert(!p->maxExtent.width && !p->maxExtent.height && !p->maxExtent.depth &&
             !p->maxMipLevels && !p->maxArrayLayers && !p->sampleCounts && !p->maxResourceSize);
      count = UINT32_MAX;
      API(GetPhysicalDeviceSparseImageFormatProperties)(phys, info.format, info.type,
         VK_SAMPLE_COUNT_1_BIT, info.usage, info.tiling, &count, NULL);
      assert(!count);
   }
}

static void
run_bind_test(bool opaque)
{
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(loonggpu_CreateInstance(&ci, NULL, &instance));
   VkPhysicalDevice phys;
   uint32_t count = 1;
   CHECK(API(EnumeratePhysicalDevices)(instance, &count, &phys));
   assert(count == 1);
   check_sparse_disabled(instance, phys);
   float priority = 0.5f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1, .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceTimelineSemaphoreFeatures timeline = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
      .timelineSemaphore = true,
   };
   VkDeviceCreateInfo di = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &timeline,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
   };
   VkDevice device;
   CHECK(API(CreateDevice)(phys, &di, NULL, &device));
   VkQueue queue;
   API(GetDeviceQueue)(device, 0, 0, &queue);
   VK_FROM_HANDLE(vk_queue, q, queue);
   VK_FROM_HANDLE(loonggpu_device, dev, device);
   core = dev->core;
   struct loonggpu_winsys *ws = core->ws;
   assert(core->xdma_queue && loonggpu_winsys_info(ws)->gpu_page_size == PAGE_BYTES);
   /* The unbound object supplies identity and layout only. Keep the VA
    * reservation outside the ICD's single-BO resource tracking path. */
   const VkDeviceSize size = 2 * PAGE_BYTES;
   if (opaque) {
      VkImageCreateInfo ii = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
         .extent = {128, 64, 1}, .mipLevels = 1, .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_LINEAR,
         .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      };
      CHECK(API(CreateImage)(device, &ii, NULL, &image));
      VkMemoryRequirements req;
      API(GetImageMemoryRequirements)(device, image, &req);
      assert(req.size == size && req.alignment == PAGE_BYTES &&
             (req.memoryTypeBits & (1u << LOONGGPU_MEMORY_COHERENT)));
      VkImageSubresource sub = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT};
      VkSubresourceLayout layout;
      API(GetImageSubresourceLayout)(device, image, &sub, &layout);
      assert(!layout.offset && layout.rowPitch == 512 && layout.size == size);
   } else {
      VkBufferCreateInfo bi = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = size, .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };
      CHECK(API(CreateBuffer)(device, &bi, NULL, &buffer));
   }
   va = loonggpu_winsys_va_alloc(ws, size);
   assert(va != UINT64_MAX);
   uint64_t token = loonggpu_winsys_va_token(ws, va);
   assert(token && loonggpu_winsys_va_alloc_fixed(ws, size, PAGE_BYTES, va) == UINT64_MAX);
   VkDeviceMemory mem[2];
   VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = size, .memoryTypeIndex = LOONGGPU_MEMORY_COHERENT,
   };
   for (unsigned i = 0; i < 2; i++) {
      CHECK(API(AllocateMemory)(device, &alloc, NULL, &mem[i]));
      void *map;
      CHECK(API(MapMemory)(device, mem[i], 0, size, 0, &map));
      memset(map, 0xcc, size);
      for (unsigned j = 0; j < PAGE_BYTES / 4; j++)
         ((uint32_t *)map)[PAGE_BYTES / 4 + j] = pattern(i, j);
      API(UnmapMemory)(device, mem[i]);
   }
   VkSemaphoreTypeCreateInfo type = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE, .initialValue = 1,
   };
   VkSemaphoreCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &type,
   };
   VkSemaphore sem, gate;
   CHECK(API(CreateSemaphore)(device, &sci, NULL, &sem));
   type.initialValue = 0;
   CHECK(API(CreateSemaphore)(device, &sci, NULL, &gate));
   VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
   VkFence fence;
   CHECK(API(CreateFence)(device, &fci, NULL, &fence));
   normal_submit = q->driver_submit;
   q->driver_submit = bind_submit;
   for (unsigned round = 0; round < 3; round++) {
      VkSparseMemoryBind binds[2];
      for (unsigned i = 0; i < 2; i++) {
         binds[i] = (VkSparseMemoryBind) {
            .resourceOffset = i * PAGE_BYTES, .size = PAGE_BYTES,
            .memory = round == 2 ? VK_NULL_HANDLE : mem[i ^ round],
            .memoryOffset = round == 2 ? 0 : PAGE_BYTES,
         };
      }
      VkSparseBufferMemoryBindInfo buf = {buffer, 2, binds};
      VkSparseImageOpaqueMemoryBindInfo img = {image, 2, binds};
      uint64_t wait = round + 1, signal = wait + 1;
      VkTimelineSemaphoreSubmitInfo values = {
         .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
         .waitSemaphoreValueCount = 1, .pWaitSemaphoreValues = &wait,
         .signalSemaphoreValueCount = 1, .pSignalSemaphoreValues = &signal,
      };
      VkBindSparseInfo info = {
         .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, .pNext = &values,
         .bufferBindCount = !opaque, .pBufferBinds = opaque ? NULL : &buf,
         .imageOpaqueBindCount = opaque, .pImageOpaqueBinds = opaque ? &img : NULL,
         .waitSemaphoreCount = 1, .pWaitSemaphores = round ? &sem : &gate,
         .signalSemaphoreCount = 1, .pSignalSemaphores = &sem,
      };
      CHECK(API(ResetFences)(device, 1, &fence));
      CHECK(vk_common_QueueBindSparse(queue, 1, &info, fence));
      if (round == 0) {
         /* A submitted wait on a future point must hold both outputs. */
         assert(API(WaitForFences)(device, 1, &fence, true, 20000000) == VK_TIMEOUT);
         uint64_t before;
         CHECK(API(GetSemaphoreCounterValue)(device, sem, &before));
         assert(before == 1);
         VkSemaphoreSignalInfo release = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
            .semaphore = gate, .value = wait,
         };
         CHECK(API(SignalSemaphore)(device, &release));
      }
      CHECK(API(WaitForFences)(device, 1, &fence, true, TIMEOUT_NS));
      uint64_t actual;
      CHECK(API(GetSemaphoreCounterValue)(device, sem, &actual));
      assert(actual == signal);
      if (round == 2)
         break;
      check_mapping(round);
      if (round == 0) {
         /* First replace would change page 0. The conflicting MAP must
          * reject the batch without making that replacement visible. */
         struct drm_loonggpu_vm_bind_op bad[2];
         assert(make_op(&binds[1], &bad[1]));
         bad[0] = bad[1];
         bad[0].addr = va;
         bad[1].op = DRM_LOONGGPU_VM_BIND_OP_MAP;
         int ret = loonggpu_drm_vm_bind_syncs(loonggpu_winsys_fd(ws),
            loonggpu_winsys_vm(ws), 0, bad, 2, NULL, 0, NULL, 0);
         assert(ret == -EEXIST);
         check_mapping(0);
      }
   }
   CHECK(API(QueueWaitIdle)(queue));
   q->driver_submit = normal_submit;
   /* Prove that both pages are holes before returning the reservation.
    * An allocator token by itself says nothing about kernel mappings. */
   VkSparseMemoryBind full = {.memory = mem[0], .size = size};
   struct drm_loonggpu_vm_bind_op proof;
   assert(make_op(&full, &proof));
   proof.op = DRM_LOONGGPU_VM_BIND_OP_MAP;
   CHECK(loonggpu_drm_vm_bind_syncs(loonggpu_winsys_fd(ws), loonggpu_winsys_vm(ws),
                                    0, &proof, 1, NULL, 0, NULL, 0));
   full.memory = VK_NULL_HANDLE;
   assert(make_op(&full, &proof));
   CHECK(loonggpu_drm_vm_bind_syncs(loonggpu_winsys_fd(ws), loonggpu_winsys_vm(ws),
                                    0, &proof, 1, NULL, 0, NULL, 0));
   loonggpu_winsys_va_free_token(ws, va, size, token);
   assert(loonggpu_winsys_va_alloc_fixed(ws, size, PAGE_BYTES, va) == va);
   assert(loonggpu_winsys_va_token(ws, va) != token);
   loonggpu_winsys_va_free(ws, va, size);
   API(DestroyFence)(device, fence, NULL);
   API(DestroySemaphore)(device, gate, NULL);
   API(DestroySemaphore)(device, sem, NULL);
   if (opaque)
      API(DestroyImage)(device, image, NULL);
   else
      API(DestroyBuffer)(device, buffer, NULL);
   for (unsigned i = 0; i < 2; i++)
      API(FreeMemory)(device, mem[i], NULL);
   API(DestroyDevice)(device, NULL);
   API(DestroyInstance)(instance, NULL);
   puts(opaque ? "Opaque RGBA8 128x64, XDMA + BPIPE" : "Buffer, XDMA");
   puts("QueueBindSparse: two BOs, rollback, swap, unmap, timeline, fence and VA reuse PASS");
}

int
main(int argc, char **argv)
{
   struct drm_loonggpu_vm_bind_op op;
   VkSparseMemoryBind b = {.size = PAGE_BYTES, .resourceOffset = PAGE_BYTES};
   assert(make_op(&b, &op) && op.op == DRM_LOONGGPU_VM_BIND_OP_UNMAP);
   assert(op.addr == PAGE_BYTES && op.range == PAGE_BYTES && !op.flags && !op.bo_handle);
   b.flags = VK_SPARSE_MEMORY_BIND_METADATA_BIT;
   assert(!make_op(&b, &op));
   assert(!valid_span(0, 0, PAGE_BYTES));
   assert(!valid_span(1, PAGE_BYTES, 2 * PAGE_BYTES));
   assert(!valid_span(0, PAGE_BYTES - 1, PAGE_BYTES));
   assert(!valid_span(UINT64_MAX - PAGE_BYTES + 1, PAGE_BYTES, UINT64_MAX));
   assert(!valid_span(PAGE_BYTES, 2 * PAGE_BYTES, 2 * PAGE_BYTES));
   if (argc == 1)
      return 0;
   if (argc != 2 || (strcmp(argv[1], "--lg200-xdma") &&
                     strcmp(argv[1], "--lg200-opaque-image")))
      return 2;
   run_bind_test(!strcmp(argv[1], "--lg200-opaque-image"));
   return 0;
}
