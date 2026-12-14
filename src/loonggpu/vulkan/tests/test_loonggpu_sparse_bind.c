/* SPDX-License-Identifier: MIT */
/* Run the public binding path. The optional LG200 tests independently
 * verify the resulting GPU mappings with fenced XDMA / BPIPE reads. */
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

/* Fail after VA reservation but before the sparse BO takes ownership. */
static bool fail_sparse_create;
static uint64_t failed_va, failed_token;

__typeof__(loonggpu_winsys_sparse_create) __wrap_loonggpu_winsys_sparse_create;
__typeof__(loonggpu_winsys_sparse_create) __real_loonggpu_winsys_sparse_create;

struct loonggpu_bo *
__wrap_loonggpu_winsys_sparse_create(struct loonggpu_winsys *ws, uint64_t addr, uint64_t token)
{
   if (!fail_sparse_create)
      return __real_loonggpu_winsys_sparse_create(ws, addr, token);
   assert(token && loonggpu_winsys_va_token(ws, addr) == token);
   failed_va = addr;
   failed_token = token;
   fail_sparse_create = false;
   return NULL;
}

static void
check_failed_reservation(struct loonggpu_winsys *ws)
{
   assert(!fail_sparse_create);
   assert(loonggpu_winsys_va_token(ws, failed_va) != failed_token);
}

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

static uint32_t
pattern(unsigned id, unsigned word)
{
   return 0x41ab0000u ^ (id << 16) ^ word;
}

/* Only read fully populated ranges. Two guard pages surround the copy.
 * All storage stays alive until the native fence has completed. */
static void
read_pages(uint64_t addr, unsigned count, const unsigned *expected, bool bpipe)
{
   struct loonggpu_vk_bo *ib, *dst;
   CHECK(loonggpu_vk_bo_create(core, PAGE_BYTES, 0, &ib));
   CHECK(loonggpu_vk_bo_create(core, (count + 2) * PAGE_BYTES, 0, &dst));
   memset(dst->map, 0xa5, (count + 2) * PAGE_BYTES);
   uint64_t src = loonggpu_winsys_gpu_va(core->ws, addr);
   uint64_t target = dst->gpu_va + PAGE_BYTES;
   uint32_t dw;
   if (bpipe) {
      assert(image && count == 2 && core->bpipe_queue);
      struct loong_bpipe_copy copy = {
         .src = {src, 2 * PAGE_BYTES, 128, 64, 128},
         .dst = {target, 2 * PAGE_BYTES, 128, 64, 128},
         .width = 128, .height = 64,
      };
      dw = loong_bpipe_copy_pack(ib->map, PAGE_BYTES / 4, &copy);
      assert(dw == LOON_BPIPE_FILL_DW);
   } else {
      dw = loonggpu_xdma_linear_size(src, target, count * PAGE_BYTES, false);
      assert(dw && dw <= PAGE_BYTES / 4);
      assert(loonggpu_xdma_linear_pack(ib->map, dw, src, target, count * PAGE_BYTES, 0, false));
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
      assert(words[i] == 0xa5a5a5a5 && words[(count + 1) * PAGE_BYTES / 4 + i] == 0xa5a5a5a5);
      for (unsigned j = 0; j < count; j++)
         assert(words[(j + 1) * PAGE_BYTES / 4 + i] == pattern(expected[j], i));
   }
   loonggpu_vk_bo_destroy(core, dst);
   loonggpu_vk_bo_destroy(core, ib);
}

static void
check_pages(unsigned first, bool bpipe)
{
   read_pages(va, 2, (unsigned[]){first, first ^ 1}, bpipe);
}

static void
check_mapping(unsigned first)
{
   check_pages(first, false);
   if (image)
      check_pages(first, true);
}

#define API(name) ((PFN_vk##name)loonggpu_GetInstanceProcAddr(instance, "vk" #name))

static void
check_sparse_features(VkInstance instance, VkPhysicalDevice phys)
{
   VkPhysicalDeviceFeatures f;
   API(GetPhysicalDeviceFeatures)(phys, &f);
   assert(f.sparseBinding && f.sparseResidencyBuffer && f.sparseResidencyImage2D &&
          f.sparseResidencyImage3D && f.sparseResidency4Samples && f.sparseResidencyAliased);
   assert(!f.sparseResidency2Samples && !f.sparseResidency8Samples && !f.sparseResidency16Samples);
   VkPhysicalDeviceProperties props;
   API(GetPhysicalDeviceProperties)(phys, &props);
   assert(props.limits.sparseAddressSpaceSize >= (1ull << 31));
   assert(!props.sparseProperties.residencyNonResidentStrict);
   VkQueueFamilyProperties families[8];
   uint32_t count;
   API(GetPhysicalDeviceQueueFamilyProperties)(phys, &count, NULL);
   assert(count && count <= ARRAY_SIZE(families));
   API(GetPhysicalDeviceQueueFamilyProperties)(phys, &count, families);
   for (unsigned i = 0; i < count; i++)
      assert(families[i].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT);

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
      CHECK(API(GetPhysicalDeviceImageFormatProperties2)(phys, &info, &out));
      count = UINT32_MAX;
      API(GetPhysicalDeviceSparseImageFormatProperties)(phys, info.format, info.type,
         VK_SAMPLE_COUNT_1_BIT, info.usage, info.tiling, &count, NULL);
      assert(count == !i);
   }
}

/* These power-of-two images have no pitch padding. Check absolute block
 * positions with XDMA, independent of the driver's image offset helpers. */
static void
check_blocks(VkInstance instance, VkDevice device, VkQueue queue, VkFence fence,
             VkExtent3D extent)
{
   const bool volume = extent.depth > 1;
   VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT,
      .imageType = volume ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
      .format = volume ? VK_FORMAT_R32G32B32A32_UINT : VK_FORMAT_R8G8B8A8_UNORM,
      .extent = extent, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   VkImage img;
   CHECK(API(CreateImage)(device, &ci, NULL, &img));
   VkMemoryRequirements req;
   API(GetImageMemoryRequirements)(device, img, &req);
   VkSparseImageMemoryRequirements sparse;
   uint32_t count = 1;
   API(GetImageSparseMemoryRequirements)(device, img, &count, &sparse);
   assert(count == 1 && req.alignment == PAGE_BYTES);
   VkExtent3D block = sparse.formatProperties.imageGranularity;
   assert(block.width == (volume ? 256 : 1024) && block.height == 4 && block.depth == 1);
   const bool tail = extent.height % 4 || extent.width % block.width;
   assert(sparse.imageMipTailFirstLod == (tail ? 0 : 1));
   if (tail)
      assert(!sparse.imageMipTailOffset && sparse.imageMipTailSize == req.size);
   const unsigned pages = req.size / PAGE_BYTES;
   assert(pages && pages <= 8 && (req.memoryTypeBits & (1u << LOONGGPU_MEMORY_COHERENT)));
   VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size + PAGE_BYTES, .memoryTypeIndex = LOONGGPU_MEMORY_COHERENT,
   };
   VkDeviceMemory mem;
   CHECK(API(AllocateMemory)(device, &alloc, NULL, &mem));
   void *map;
   CHECK(API(MapMemory)(device, mem, 0, VK_WHOLE_SIZE, 0, &map));
   unsigned expected[8];
   for (unsigned i = 0; i <= pages; i++)
      for (unsigned j = 0; j < PAGE_BYTES / 4; j++)
         ((uint32_t *)map)[i * (PAGE_BYTES / 4) + j] = pattern(i, j);
   API(UnmapMemory)(device, mem);
   for (unsigned i = 0; i < pages; i++)
      expected[i] = i + 1;

   VkSparseMemoryBind opaque = {.size = req.size, .memory = mem, .memoryOffset = PAGE_BYTES};
   VkSparseImageOpaqueMemoryBindInfo opaque_info = {img, 1, &opaque};
   VkSparseImageMemoryBind binds[2] = {{
      .subresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .extent = extent, .memory = mem, .memoryOffset = PAGE_BYTES,
   }};
   VkSparseImageMemoryBindInfo blocks = {img, 1, binds};
   VkBindSparseInfo info = {
      .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
      .imageOpaqueBindCount = tail, .pImageOpaqueBinds = &opaque_info,
      .imageBindCount = !tail, .pImageBinds = &blocks,
   };
   for (unsigned pass = 0; pass < 2; pass++) {
      if (pass) {
         /* Swap opposite corners across bands and, for 3D, slices. */
         blocks.bindCount = 2;
         binds[0].extent = block;
         binds[1] = binds[0];
         binds[1].offset = (VkOffset3D){extent.width - block.width,
                                        extent.height - block.height, extent.depth - 1};
         binds[0].memoryOffset = pages * PAGE_BYTES;
         expected[0] = pages;
         expected[pages - 1] = 1;
      }
      if (!pass) {
         /* A bind without a signal must still be complete on queue idle. */
         CHECK(API(QueueBindSparse)(queue, 1, &info, VK_NULL_HANDLE));
         CHECK(API(QueueWaitIdle)(queue));
      } else {
         CHECK(API(ResetFences)(device, 1, &fence));
         CHECK(API(QueueBindSparse)(queue, 1, &info, fence));
         CHECK(API(WaitForFences)(device, 1, &fence, true, TIMEOUT_NS));
      }
      read_pages(loonggpu_image_from_handle(img)->va, pages, expected, false);
      if (tail || pages == 1)
         break;
   }
   API(DestroyImage)(device, img, NULL);
   API(FreeMemory)(device, mem, NULL);
}

static void
run_bind_test(bool opaque, bool tiled)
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
   check_sparse_features(instance, phys);
   float priority = 0.5f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1, .pQueuePriorities = &priority,
   };
   VkPhysicalDeviceTimelineSemaphoreFeatures timeline = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
      .timelineSemaphore = true,
      .pNext = &(VkPhysicalDeviceBufferDeviceAddressFeatures) {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
         .bufferDeviceAddress = true, .bufferDeviceAddressCaptureReplay = true,
      },
   };
   VkDeviceCreateInfo di = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &timeline,
      .pEnabledFeatures = &(VkPhysicalDeviceFeatures) {
         .sparseResidencyImage2D = tiled, .sparseResidencyImage3D = tiled,
         .sparseBinding = true, .sparseResidencyBuffer = true, .sparseResidencyAliased = true,
      },
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
   };
   VkDevice device;
   CHECK(API(CreateDevice)(phys, &di, NULL, &device));
   VkQueue queue;
   API(GetDeviceQueue)(device, 0, 0, &queue);
   VK_FROM_HANDLE(loonggpu_device, dev, device);
   core = dev->core;
   struct loonggpu_winsys *ws = core->ws;
   assert(core->xdma_queue && loonggpu_winsys_info(ws)->gpu_page_size == PAGE_BYTES);
   if (tiled) {
      VkFence fence;
      VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
      CHECK(API(CreateFence)(device, &fi, NULL, &fence));
      check_blocks(instance, device, queue, fence, (VkExtent3D){1024, 4, 1});
      check_blocks(instance, device, queue, fence, (VkExtent3D){4096, 8, 1});
      check_blocks(instance, device, queue, fence, (VkExtent3D){512, 8, 2});
      check_blocks(instance, device, queue, fence, (VkExtent3D){4096, 7, 1});
      check_blocks(instance, device, queue, fence, (VkExtent3D){512, 4, 1});
      API(DestroyFence)(device, fence, NULL);
      API(DestroyDevice)(device, NULL);
      API(DestroyInstance)(instance, NULL);
      puts("Optimal 2D/3D blocks, corner swaps and opaque mip tails PASS");
      return;
   }
   const VkDeviceSize size = 2 * PAGE_BYTES;
   if (opaque) {
      VkImageCreateInfo ii = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT,
         .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
         .extent = {128, 64, 1}, .mipLevels = 1, .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_LINEAR,
         .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      };
      fail_sparse_create = true;
      assert(API(CreateImage)(device, &ii, NULL, &image) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      check_failed_reservation(ws);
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
         .flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT,
         .size = size, .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      };
      fail_sparse_create = true;
      assert(API(CreateBuffer)(device, &bi, NULL, &buffer) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      check_failed_reservation(ws);
      CHECK(API(CreateBuffer)(device, &bi, NULL, &buffer));
   }
   va = opaque ? loonggpu_image_from_handle(image)->va : loonggpu_buffer_from_handle(buffer)->va;
   assert(va != UINT64_MAX);
   uint64_t token = loonggpu_winsys_va_token(ws, va);
   assert(token && loonggpu_winsys_va_alloc_fixed(ws, size, PAGE_BYTES, va) == UINT64_MAX);
   VkDeviceMemory mem[2];
   VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = size, .memoryTypeIndex = LOONGGPU_MEMORY_COHERENT,
      .pNext = &(VkMemoryAllocateFlagsInfo) {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
         .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
      },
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
   /* VUID-vkBindBufferMemory-buffer-01030 and vkBindImageMemory-image-01045.
    * Bypass validation layers and exercise the ICD's defensive rejection. */
   if (opaque) {
      VkBindImageMemoryInfo bind = {
         .sType = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO, .image = image, .memory = mem[0],
      };
      assert(API(BindImageMemory)(device, image, mem[0], 0) == VK_ERROR_INITIALIZATION_FAILED);
      assert(API(BindImageMemory2)(device, 1, &bind) == VK_ERROR_INITIALIZATION_FAILED);
   } else {
      VkBindBufferMemoryInfo bind = {
         .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO, .buffer = buffer, .memory = mem[0],
      };
      assert(API(BindBufferMemory)(device, buffer, mem[0], 0) == VK_ERROR_INITIALIZATION_FAILED);
      assert(API(BindBufferMemory2)(device, 1, &bind) == VK_ERROR_INITIALIZATION_FAILED);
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
      CHECK(API(QueueBindSparse)(queue, 1, &info, fence));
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
   CHECK(API(ResetFences)(device, 1, &fence));
   CHECK(API(QueueBindSparse)(queue, 0, NULL, fence));
   CHECK(API(WaitForFences)(device, 1, &fence, true, TIMEOUT_NS));
   CHECK(API(QueueWaitIdle)(queue));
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
   if (opaque)
      API(DestroyImage)(device, image, NULL);
   else
      API(DestroyBuffer)(device, buffer, NULL);
   /* The winsys retires the final UNMAP on a worker. */
   int64_t deadline = os_time_get_nano() + TIMEOUT_NS;
   while (loonggpu_winsys_va_alloc_fixed(ws, size, PAGE_BYTES, va) != va) {
      assert(os_time_get_nano() < deadline);
      os_time_sleep(1000);
   }
   assert(loonggpu_winsys_va_token(ws, va) != token);
   loonggpu_winsys_va_free(ws, va, size);
   if (!opaque) {
      /* Repeated aliases to two BOs cannot be coalesced. Cross the
       * per-ioctl limit and verify both ends of every logical batch. */
      VkBufferCreateInfo bi = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT |
                  VK_BUFFER_CREATE_SPARSE_ALIASED_BIT |
                  VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT,
         .size = PAGE_BYTES * 1025u - 1,
         .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      };
      CHECK(API(CreateBuffer)(device, &bi, NULL, &buffer));
      struct loonggpu_buffer *resource = loonggpu_buffer_from_handle(buffer);
      VkBufferDeviceAddressInfo address = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = buffer,
      };
      VkDeviceAddress bda = API(GetBufferDeviceAddress)(device, &address);
      uint64_t capture = API(GetBufferOpaqueCaptureAddress)(device, &address);
      assert(capture && bda && bda == resource->gpu_va);
      VkMemoryRequirements req;
      API(GetBufferMemoryRequirements)(device, buffer, &req);
      assert(req.size == PAGE_BYTES * 1025u && req.alignment == PAGE_BYTES);
      VkSparseMemoryBind binds[1025];
      for (unsigned count = 1023; count <= 1025; count++) {
         for (unsigned i = 0; i < count; i++)
            binds[i] = (VkSparseMemoryBind) {
               .resourceOffset = i * PAGE_BYTES, .size = PAGE_BYTES,
               .memory = mem[(i ^ count) & 1], .memoryOffset = PAGE_BYTES,
            };
         VkSparseBufferMemoryBindInfo buf = {buffer, count, binds};
         VkBindSparseInfo info = {
            .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
            .bufferBindCount = 1, .pBufferBinds = &buf,
         };
         CHECK(API(ResetFences)(device, 1, &fence));
         CHECK(API(QueueBindSparse)(queue, 1, &info, fence));
         CHECK(API(WaitForFences)(device, 1, &fence, true, TIMEOUT_NS));
         assert(API(GetBufferDeviceAddress)(device, &address) == bda);
         const uint32_t *words = resource->memory->map;
         for (unsigned i = 0; i < count; i++)
            assert(words[i * (PAGE_BYTES / 4)] == pattern((i ^ count) & 1, 0));
      }
      va = resource->va;
      check_pages(1, false);
      API(DestroyBuffer)(device, buffer, NULL);
      VkBufferOpaqueCaptureAddressCreateInfo replay = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO,
         .opaqueCaptureAddress = capture,
      };
      bi.pNext = &replay;
      fail_sparse_create = true;
      deadline = os_time_get_nano() + TIMEOUT_NS;
      VkResult result;
      while ((result = API(CreateBuffer)(device, &bi, NULL, &buffer)) ==
             VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS) {
         assert(os_time_get_nano() < deadline);
         os_time_sleep(1000);
      }
      assert(result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      check_failed_reservation(ws);
      CHECK(API(CreateBuffer)(device, &bi, NULL, &buffer));
      address.buffer = buffer;
      assert(API(GetBufferDeviceAddress)(device, &address) == bda);
      API(DestroyBuffer)(device, buffer, NULL);
   }
   API(DestroyFence)(device, fence, NULL);
   API(DestroySemaphore)(device, gate, NULL);
   API(DestroySemaphore)(device, sem, NULL);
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
   /* These checks exercise the real format predicate without a render node. */
   const VkFormat excluded[] = {
      VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(excluded); i++)
      assert(!loonggpu_sparse_format(excluded[i], VK_IMAGE_TYPE_2D, VK_SAMPLE_COUNT_1_BIT,
                                      VK_IMAGE_TILING_OPTIMAL, NULL));
   assert(!loonggpu_sparse_format(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
                                   VK_SAMPLE_COUNT_4_BIT, VK_IMAGE_TILING_OPTIMAL, NULL));
   if (argc == 1)
      return 0;
   if (argc != 2 || (strcmp(argv[1], "--lg200-xdma") &&
                     strcmp(argv[1], "--lg200-opaque-image") &&
                     strcmp(argv[1], "--lg200-tiled")))
      return 2;
   run_bind_test(!strcmp(argv[1], "--lg200-opaque-image"), !strcmp(argv[1], "--lg200-tiled"));
   return 0;
}
