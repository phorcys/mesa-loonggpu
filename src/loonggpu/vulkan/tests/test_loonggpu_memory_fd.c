/* SPDX-License-Identifier: MIT */
/* Actual ICD/runtime/common memory and managed resource paths.  GEM/PRIME
 * ioctls are modeled using real shared memfds; these are not real dma-bufs. */
#include "runtime_sync_fixture.h"
#include <dirent.h>

struct backing { ino_t inode; int fd; uint32_t handle; uint64_t size; };
static struct backing backing[128];
static unsigned backing_count, created, imported, exported, mapped, closed;
static int create_error, import_error, export_error, map_error;
static struct loonggpu_winsys *fd_error_ws;
static int fd_late_error;
static int model_fd_error(int error, bool locked)
{
   if (fd_late_error) {
      /* PRIME import is called under common's metadata lock; export and mmap
       * are not. The injection must obey the service boundary's lock owner. */
      if (locked) loonggpu_winsys_error_locked(fd_error_ws, fd_late_error);
      else loonggpu_winsys_set_error(fd_error_ws, fd_late_error);
   }
   errno = error;
   return -error;
}
static struct backing *by_handle(uint32_t h)
{
   for (unsigned i = 0; i < backing_count; i++)
      if (backing[i].handle == h && backing[i].fd >= 0) return &backing[i];
   assert(!"unknown live GEM handle"); return NULL;
}
static int model_create(uint64_t size, uint64_t flags, uint32_t *handle)
{
   (void)flags;
   if (create_error) return -create_error;
   assert(size && size <= UINT64_MAX - 16383 && backing_count < ARRAY_SIZE(backing));
   size = ALIGN_POT(size, 16384);
   int fd = memfd_create("modeled-gem", MFD_CLOEXEC); assert(fd >= 0);
   assert(!ftruncate(fd, size));
   struct stat st; assert(!fstat(fd, &st));
   *handle = ++next_id;
   backing[backing_count++] = (struct backing){st.st_ino, fd, *handle, size};
   created++; return 0;
}
static int model_close(uint32_t handle)
{
   struct backing *b = by_handle(handle); assert(!close(b->fd));
   b->fd = -1; b->handle = 0; closed++; return 0;
}
static int model_map(uint32_t handle, uint64_t size, int prot, void **map)
{
   if (map_error) return model_fd_error(map_error, false);
   struct backing *b = by_handle(handle); assert(size <= b->size);
   *map = mmap(NULL, size, prot, MAP_SHARED, b->fd, 0);
   assert(*map != MAP_FAILED); mapped++; return 0;
}
static int model_export(uint32_t handle, uint32_t flags, int *out)
{
   if (export_error) { model_fd_error(export_error, false); return -1; }
   assert((flags & (DRM_CLOEXEC | DRM_RDWR)) == (DRM_CLOEXEC | DRM_RDWR));
   *out = fcntl(by_handle(handle)->fd, F_DUPFD_CLOEXEC, 0); assert(*out >= 0);
   exported++; return 0;
}
static int model_import(int fd, uint32_t *handle)
{
   if (import_error) { model_fd_error(import_error, true); return -1; }
   struct stat st; assert(!fstat(fd, &st));
   for (unsigned i = 0; i < backing_count; i++) {
      struct backing *b = &backing[i];
      if (b->inode != st.st_ino) continue;
      if (b->fd < 0) {
         b->fd = fcntl(fd, F_DUPFD_CLOEXEC, 0); assert(b->fd >= 0);
         b->handle = ++next_id;
      }
      *handle = b->handle; imported++; return 0;
   }
   errno = EINVAL; return -1;
}
static unsigned fd_count(void)
{
   DIR *d = opendir("/proc/self/fd"); assert(d); unsigned count = 0;
   for (struct dirent *e; (e = readdir(d)); ) if (e->d_name[0] != '.') count++;
   closedir(d); return count;
}
static void assert_open(int fd)
{ int flags = fcntl(fd, F_GETFD); assert(flags >= 0 && (flags & FD_CLOEXEC)); }
static void assert_closed(int fd)
{ errno = 0; assert(fcntl(fd, F_GETFD) == -1 && errno == EBADF); }
static VkDevice memory_init(struct runtime_fixture *f)
{
   backing_count = created = imported = exported = mapped = closed = 0;
   create_error = import_error = export_error = map_error = fd_late_error = 0;
   gem_create_hook = model_create; gem_close_hook = model_close;
   gem_map_handle_hook = model_map; prime_export_hook = model_export; prime_import_hook = model_import;
   const char *extensions[] = {VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
                               VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME};
   runtime_init_extensions(f, true, extensions, ARRAY_SIZE(extensions));
   f->physical.info = *loonggpu_winsys_info(f->core.ws);
   fd_error_ws = f->core.ws;
   return loonggpu_device_to_handle(f->device);
}
static void memory_finish(struct runtime_fixture *f, unsigned before)
{
   runtime_finish(f);
   for (unsigned i = 0; i < backing_count; i++) assert(backing[i].fd == -1);
   gem_create_hook = NULL; gem_close_hook = NULL; gem_map_handle_hook = NULL;
   prime_export_hook = NULL; prime_import_hook = NULL;
   assert(fd_count() == before);
}
static VkResult allocate(struct runtime_fixture *f, uint64_t size, uint32_t type,
                         VkExternalMemoryHandleTypeFlags export_types,
                         VkExternalMemoryHandleTypeFlagBits import_type, int fd,
                         const VkAllocationCallbacks *alloc, VkDeviceMemory *out)
{
   VkImportMemoryFdInfoKHR import = {.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
      .handleType = import_type, .fd = fd};
   VkExportMemoryAllocateInfo export = {.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
      .pNext = &import, .handleTypes = export_types};
   VkMemoryAllocateInfo info = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &export, .allocationSize = size, .memoryTypeIndex = type};
   return f->device->vk.dispatch_table.AllocateMemory(loonggpu_device_to_handle(f->device), &info, alloc, out);
}
static VkResult export_memory(struct runtime_fixture *f, VkDeviceMemory mem,
                              VkExternalMemoryHandleTypeFlagBits type, int *fd)
{
   VkMemoryGetFdInfoKHR info = {.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR, .memory = mem, .handleType = type};
   return f->device->vk.dispatch_table.GetMemoryFdKHR(loonggpu_device_to_handle(f->device), &info, fd);
}
static void alias_and_size(bool opaque, bool destroy_exporter)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = memory_init(&f);
   VkDeviceMemory a, b;
   assert(allocate(&f, 37, 1, LOONGGPU_EXTERNAL_MEMORY_FD_TYPES, 0, -1, NULL, &a) == VK_SUCCESS);
   struct loonggpu_device_memory *ma = loonggpu_device_memory_from_handle(a);
   assert(ma->vk.size == 37 && ma->bo->size == 16384);
   void *address;
   assert(loonggpu_MapMemory(dev, a, 0, VK_WHOLE_SIZE, 0, &address) == VK_SUCCESS);
   memset(address, 0x5a, 37);
   int fd;
   VkExternalMemoryHandleTypeFlagBits type = opaque ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT : VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
   assert(export_memory(&f, a, type, &fd) == VK_SUCCESS); assert_open(fd);
   assert(lseek(fd, 17, SEEK_SET) == 17);
   if (destroy_exporter) loonggpu_FreeMemory(dev, a, NULL);
   else {
      VkMemoryFdPropertiesKHR props = {.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
      assert(loonggpu_GetMemoryFdPropertiesKHR(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &props) == VK_SUCCESS);
      assert(props.memoryTypeBits == 4 && lseek(fd, 0, SEEK_CUR) == 17); assert_open(fd);
   }
   assert(allocate(&f, 37, opaque ? 1 : 2, LOONGGPU_EXTERNAL_MEMORY_FD_TYPES, type, fd, NULL, &b) == VK_SUCCESS);
   assert_closed(fd);
   struct loonggpu_device_memory *mb = loonggpu_device_memory_from_handle(b);
   assert(mb->vk.size == 37 && mb->bo->size == 16384 && mb->vk.import_handle_type == type);
   if (!destroy_exporter) {
      assert(mb->bo == ma->bo && mb->map == address);
      loonggpu_FreeMemory(dev, a, NULL);
      /* Freeing one alias must not unmap a surviving allocation. */
      assert(mb->bo->map == address && mb->map == address);
   }
   for (unsigned i = 0; i < 37; i++) assert(((uint8_t *)mb->map)[i] == 0x5a);
   assert(export_memory(&f, b, type, &fd) == VK_SUCCESS);
   loonggpu_FreeMemory(dev, b, NULL);
   uint8_t bytes[37]; assert(pread(fd, bytes, sizeof(bytes), 0) == sizeof(bytes));
   for (unsigned i = 0; i < sizeof(bytes); i++) assert(bytes[i] == 0x5a);
   assert_open(fd); close(fd);
   memory_finish(&f, before);
   printf("PASS %s import: requested/object sizes, FD ownership, contents and exporter %s\n",
          opaque ? "opaque" : "dma-buf", destroy_exporter ? "destroyed before import" : "live alias mapping");
}
static void memory_failures(void)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = memory_init(&f);
   VkDeviceMemory memory;
   for (unsigned stage = 0; stage < 2; stage++) {
      create_error = stage == 0 ? ENOMEM : 0; map_error = stage == 1 ? ENOMEM : 0;
      memory = (VkDeviceMemory)(uintptr_t)1;
      assert(allocate(&f, 16384, 1, 0, 0, -1, NULL, &memory) != VK_SUCCESS && !memory);
      assert(!f.core.ws->bos);
   }
   create_error = map_error = 0;
   assert(allocate(&f, 16384, 1, LOONGGPU_EXTERNAL_MEMORY_FD_TYPES, 0, -1, NULL, &memory) == VK_SUCCESS);
   int fd = -42; export_error = EMFILE;
   assert(export_memory(&f, memory, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &fd) != VK_SUCCESS && fd == -42);
   export_error = 0;
   assert(export_memory(&f, memory, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &fd) == VK_SUCCESS);
   loonggpu_FreeMemory(dev, memory, NULL);
   for (unsigned stage = 0; stage < 4; stage++) {
      import_error = stage == 0 ? EINVAL : 0; map_error = stage == 1 ? ENOMEM : 0;
      memory = (VkDeviceMemory)(uintptr_t)1;
      uint64_t size = stage == 2 ? 32768 : 16384;
      VkExternalMemoryHandleTypeFlagBits type = stage == 3 ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT : VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
      assert(allocate(&f, size, 2, 0, type, fd, NULL, &memory) != VK_SUCCESS && !memory);
      assert_open(fd); assert(!f.core.ws->bos);
   }
   import_error = map_error = 0;
   VkMemoryFdPropertiesKHR props = {.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR, .memoryTypeBits = 0x12345678};
   assert(loonggpu_GetMemoryFdPropertiesKHR(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, fd, &props) == VK_ERROR_INVALID_EXTERNAL_HANDLE);
   assert(props.memoryTypeBits == 0x12345678); assert_open(fd);
   int bad = memfd_create("not-a-dmabuf", MFD_CLOEXEC); assert(bad >= 0 && !ftruncate(bad, 16384));
   assert(loonggpu_GetMemoryFdPropertiesKHR(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, bad, &props) == VK_ERROR_INVALID_EXTERNAL_HANDLE);
   assert(props.memoryTypeBits == 0x12345678); assert_open(bad); close(bad);
   assert(allocate(&f, 16384, 2, 0, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, NULL, &memory) == VK_SUCCESS);
   assert_closed(fd); fd = -42;
   assert(export_memory(&f, memory, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &fd) != VK_SUCCESS && fd == -42);
   loonggpu_FreeMemory(dev, memory, NULL);
   assert(allocate(&f, UINT64_MAX, 1, 0, 0, -1, NULL, &memory) != VK_SUCCESS && !memory);
   assert(allocate(&f, 1, 1, 0, 0, -1, NULL, &memory) == VK_SUCCESS);
   void *out = (void *)(uintptr_t)0x1234;
   assert(loonggpu_MapMemory(dev, memory, 1, VK_WHOLE_SIZE, 0, &out) == VK_ERROR_MEMORY_MAP_FAILED && out == (void *)(uintptr_t)0x1234);
   assert(loonggpu_MapMemory(dev, memory, 0, 2, 0, &out) == VK_ERROR_MEMORY_MAP_FAILED && out == (void *)(uintptr_t)0x1234);
   loonggpu_FreeMemory(dev, memory, NULL);
   memory_finish(&f, before);
   puts("PASS allocation/import/export/map failures: exact cleanup, caller FD/output preservation, bounds");
}
struct allocation_owner { unsigned live, calls, fail_at; };
struct allocation_header { struct allocation_owner *owner; void *base; };
static void *VKAPI_PTR memory_alloc(void *data, size_t size, size_t alignment, VkSystemAllocationScope scope)
{
   (void)scope; struct allocation_owner *owner = data;
   if (++owner->calls == owner->fail_at) return NULL;
   alignment = MAX2(alignment, sizeof(struct allocation_header));
   void *base = malloc(size + alignment + sizeof(struct allocation_header)); assert(base);
   uintptr_t address = ALIGN_POT((uintptr_t)base + sizeof(struct allocation_header), alignment);
   struct allocation_header *header = (void *)(address - sizeof(*header));
   *header = (struct allocation_header){owner, base}; owner->live++;
   return (void *)address;
}
static void VKAPI_PTR memory_free(void *data, void *ptr)
{
   if (!ptr) return;
   struct allocation_header *header = (void *)((uint8_t *)ptr - sizeof(struct allocation_header));
   struct allocation_owner *owner = data; assert(header->owner == owner && owner->live);
   owner->live--; free(header->base);
}
static void *VKAPI_PTR memory_realloc(void *data, void *ptr, size_t size, size_t alignment, VkSystemAllocationScope scope)
{
   assert(!ptr); return memory_alloc(data, size, alignment, scope);
}
static void allocators_and_loss(void)
{
   for (unsigned custom = 0; custom < 2; custom++) {
      unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = memory_init(&f);
      struct allocation_owner owner = {0};
      VkAllocationCallbacks cb = {.pUserData = &owner, .pfnAllocation = memory_alloc,
         .pfnReallocation = memory_realloc, .pfnFree = memory_free};
      VkAllocationCallbacks saved = f.device->vk.alloc;
      if (!custom) f.device->vk.alloc = cb;
      const VkAllocationCallbacks *alloc = custom ? &cb : NULL;
      VkDeviceMemory memory;
      owner.fail_at = 1;
      assert(allocate(&f, 16384, 1, 0, 0, -1, alloc, &memory) == VK_ERROR_OUT_OF_HOST_MEMORY && !memory);
      assert(!owner.live && !created);
      owner.fail_at = 0;
      assert(allocate(&f, 16384, 1, LOONGGPU_EXTERNAL_MEMORY_FD_TYPES, 0, -1, alloc, &memory) == VK_SUCCESS);
      assert(owner.live == 1);
      int fd; assert(export_memory(&f, memory, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &fd) == VK_SUCCESS);
      loonggpu_winsys_set_error(f.core.ws, -EIO);
      /* MR-043: the public memory/FD boundary reports UNKNOWN, the internal loss
       * state stays set, and non-loss results pass through unchanged. */
      assert(loonggpu_memory_api_result(VK_ERROR_DEVICE_LOST) == VK_ERROR_UNKNOWN);
      assert(loonggpu_memory_api_result(VK_ERROR_OUT_OF_HOST_MEMORY) == VK_ERROR_OUT_OF_HOST_MEMORY);
      assert(loonggpu_device_is_lost(f.device));
      VkDeviceMemory imported_memory;
      assert(allocate(&f, 16384, 2, 0, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, alloc, &imported_memory) == VK_ERROR_UNKNOWN && !imported_memory);
      assert_open(fd);
      VkMemoryFdPropertiesKHR props = {.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
         .memoryTypeBits = 0x12345678};
      assert(loonggpu_GetMemoryFdPropertiesKHR(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
         fd, &props) == VK_ERROR_UNKNOWN && props.memoryTypeBits == 0x12345678);
      close(fd); fd = -42;
      assert(export_memory(&f, memory, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &fd) == VK_ERROR_UNKNOWN && fd == -42);
      loonggpu_FreeMemory(dev, memory, alloc); assert(!owner.live);
      f.device->vk.alloc = saved;
      memory_finish(&f, before);
   }
   puts("PASS runtime memory allocator ownership/OOM and common loss before FD transfer");
}
static VkBuffer make_buffer(VkDevice dev, VkExternalMemoryHandleTypeFlags types)
{
   VkExternalMemoryBufferCreateInfo external = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, .handleTypes = types};
   VkBufferCreateInfo info = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &external,
      .size = 16384, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
   VkBuffer buffer; assert(loonggpu_CreateBuffer(dev, &info, NULL, &buffer) == VK_SUCCESS); return buffer;
}
static void managed_retirement(void)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = memory_init(&f);
   exec_capture_hook = NULL; exec_accepted_hook = NULL;
   VkBuffer buffer = make_buffer(dev, LOONGGPU_EXTERNAL_MEMORY_FD_TYPES);
   VkDeviceMemory a, b;
   assert(allocate(&f, 16384, 1, LOONGGPU_EXTERNAL_MEMORY_FD_TYPES, 0, -1, NULL, &a) == VK_SUCCESS);
   int fd; assert(export_memory(&f, a, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &fd) == VK_SUCCESS);
   assert(allocate(&f, 16384, 2, 0, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, NULL, &b) == VK_SUCCESS);
   struct loonggpu_device_memory *memory = loonggpu_device_memory_from_handle(b);
   struct loonggpu_bo *bo = memory->bo; void *map = memory->map;
   uint32_t bind_done = next_sync + 1;
   assert(loonggpu_BindBufferMemory(dev, buffer, b, 0) == VK_SUCCESS);
   struct loonggpu_resource_view resource = view(f.core.ws, loonggpu_buffer_from_handle(buffer)->va);
   struct drm_loonggpu_exec_ib ib = {.addr = resource.va, .size_dw = 8};
   struct loonggpu_job *job;
   assert(!loonggpu_winsys_submit(f.core.ws, 1, LOONGGPU_SUBMIT_IMPLICIT, &ib, 1, NULL, 0, NULL, 0, &resource, 1, &job));
   loonggpu_DestroyBuffer(dev, buffer, NULL);
   loonggpu_FreeMemory(dev, a, NULL); loonggpu_FreeMemory(dev, b, NULL);
   assert(!closed && !unmaps && bo->map == map && !waits);
   signal_job(bind_done, 1, 0); await_destroy(bind_done);
   assert(!closed && !unmaps);
   signal_job(job->done, 1, 0);
   assert(!wait_retired_result(job, 2000000000));
   assert(closed == 1 && unmaps == 1);
   loonggpu_job_destroy(job);
   memory_finish(&f, before);
   puts("PASS imported memory: caller release during pending MAP/EXEC, exact common retirement and final unmap");
}
static void contracts(void)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = memory_init(&f);
   VkPhysicalDevice physical = vk_physical_device_to_handle(&f.physical.vk);
   assert(loonggpu_device_extensions.KHR_external_memory_fd &&
          loonggpu_device_extensions.EXT_external_memory_dma_buf);
   assert(vk_device_get_proc_addr(&f.device->vk, "vkGetMemoryFdKHR"));
   assert(vk_device_get_proc_addr(&f.device->vk, "vkGetMemoryFdPropertiesKHR"));
   VkPhysicalDeviceExternalBufferInfo info = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
   VkExternalBufferProperties props = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
   const VkExternalMemoryFeatureFlags features = VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT |
                                                 VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT;
   const VkExternalMemoryHandleTypeFlagBits types[] = {
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(types); i++) {
      info.handleType = types[i];
      loonggpu_GetPhysicalDeviceExternalBufferProperties(physical, &info, &props);
      assert(props.externalMemoryProperties.externalMemoryFeatures == features);
      assert(props.externalMemoryProperties.compatibleHandleTypes == LOONGGPU_EXTERNAL_MEMORY_FD_TYPES);
      assert(props.externalMemoryProperties.exportFromImportedHandleTypes == LOONGGPU_EXTERNAL_MEMORY_FD_TYPES);
   }
   info.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT;
   loonggpu_GetPhysicalDeviceExternalBufferProperties(physical, &info, &props);
   assert(!props.externalMemoryProperties.externalMemoryFeatures);
   VkPhysicalDeviceExternalImageFormatInfo ei = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
   VkPhysicalDeviceImageFormatInfo2 fi = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .pNext = &ei, .format = VK_FORMAT_B8G8R8A8_UNORM, .type = VK_IMAGE_TYPE_2D,
      .tiling = VK_IMAGE_TILING_LINEAR, .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT};
   VkExternalImageFormatProperties ep = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES};
   VkImageFormatProperties2 fp = {.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2, .pNext = &ep};
   for (unsigned i = 0; i < ARRAY_SIZE(types); i++) {
      ei.handleType = types[i];
      assert(loonggpu_GetPhysicalDeviceImageFormatProperties2(physical, &fi, &fp) == VK_SUCCESS);
      assert(ep.externalMemoryProperties.externalMemoryFeatures == features);
      assert(ep.externalMemoryProperties.compatibleHandleTypes == LOONGGPU_EXTERNAL_MEMORY_FD_TYPES);
      assert(ep.externalMemoryProperties.exportFromImportedHandleTypes == LOONGGPU_EXTERNAL_MEMORY_FD_TYPES);
   }
   fi.format = VK_FORMAT_D32_SFLOAT;
   fi.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   ei.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
   assert(loonggpu_GetPhysicalDeviceImageFormatProperties2(physical, &fi, &fp) == VK_ERROR_FORMAT_NOT_SUPPORTED);
   ei.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
   assert(loonggpu_GetPhysicalDeviceImageFormatProperties2(physical, &fi, &fp) == VK_SUCCESS);
   assert(ep.externalMemoryProperties.compatibleHandleTypes == ei.handleType);
   fi.format = VK_FORMAT_B8G8R8A8_UNORM;
   fi.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   ei.handleType = 0;
   assert(loonggpu_GetPhysicalDeviceImageFormatProperties2(physical, &fi, &fp) == VK_SUCCESS);
   assert(!ep.externalMemoryProperties.externalMemoryFeatures);
   fi.tiling = VK_IMAGE_TILING_OPTIMAL;
   assert(loonggpu_GetPhysicalDeviceImageFormatProperties2(physical, &fi, &fp) == VK_SUCCESS);
   assert(fp.imageFormatProperties.maxExtent.width);
   assert(!ep.externalMemoryProperties.externalMemoryFeatures);
   VkImageFormatProperties depth;
   assert(loonggpu_GetPhysicalDeviceImageFormatProperties(
             physical, VK_FORMAT_D32_SFLOAT, VK_IMAGE_TYPE_2D,
             VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
             VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 0, &depth) == VK_SUCCESS);
   assert(depth.sampleCounts == (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT));
   assert(loonggpu_GetPhysicalDeviceImageFormatProperties(
             physical, VK_FORMAT_D32_SFLOAT, VK_IMAGE_TYPE_2D,
             VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
             VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 0, &depth) == VK_SUCCESS);
   assert(depth.sampleCounts == VK_SAMPLE_COUNT_1_BIT);
   assert(loonggpu_GetPhysicalDeviceImageFormatProperties(
             physical, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_IMAGE_TYPE_2D,
             VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT,
             0, &depth) == VK_SUCCESS);
   assert(depth.sampleCounts == (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT));
   assert(loonggpu_GetPhysicalDeviceImageFormatProperties(
             physical, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_IMAGE_TYPE_2D,
             VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_SAMPLED_BIT,
             0, &depth) == VK_ERROR_FORMAT_NOT_SUPPORTED);
   assert(!depth.maxExtent.width && !depth.maxExtent.height && !depth.maxExtent.depth);
   assert(!depth.maxMipLevels && !depth.maxArrayLayers && !depth.sampleCounts &&
          !depth.maxResourceSize);

   VkImageFormatProperties volume;
   assert(loonggpu_GetPhysicalDeviceImageFormatProperties(
             physical, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
             VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT,
             0, &volume) == VK_SUCCESS);
   assert(volume.maxArrayLayers == 1);
   assert(volume.maxResourceSize == (UINT64_C(1) << 31));
   assert(loonggpu_GetPhysicalDeviceImageFormatProperties(
             physical, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TYPE_3D,
             VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
             VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT,
             0, &volume) == VK_SUCCESS);
   VkBuffer buffer = make_buffer(dev, LOONGGPU_EXTERNAL_MEMORY_FD_TYPES), other = make_buffer(dev, 0);
   VkMemoryDedicatedRequirements dr = {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
      .prefersDedicatedAllocation = VK_TRUE, .requiresDedicatedAllocation = VK_TRUE};
   VkMemoryRequirements2 req = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, .pNext = &dr};
   VkBufferMemoryRequirementsInfo2 bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2, .buffer = buffer};
   loonggpu_GetBufferMemoryRequirements2(dev, &bi, &req);
   assert(!dr.prefersDedicatedAllocation && !dr.requiresDedicatedAllocation);
   VkExportMemoryAllocateInfo export = {.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, .handleTypes = LOONGGPU_EXTERNAL_MEMORY_FD_TYPES};
   VkMemoryDedicatedAllocateInfo di = {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, .pNext = &export, .buffer = buffer};
   VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &di, .allocationSize = 16384, .memoryTypeIndex = 1};
   VkDeviceMemory memory;
   assert(loonggpu_AllocateMemory(dev, &ai, NULL, &memory) == VK_SUCCESS);
   assert(loonggpu_BindBufferMemory(dev, other, memory, 0) == VK_ERROR_INVALID_EXTERNAL_HANDLE && !maps);
   assert(loonggpu_BindBufferMemory(dev, buffer, memory, UINT64_MAX - 16383) != VK_SUCCESS && !maps);
   loonggpu_FreeMemory(dev, memory, NULL);
   ai.allocationSize = req.memoryRequirements.size + 1;
   assert(loonggpu_AllocateMemory(dev, &ai, NULL, &memory) == VK_SUCCESS);
   loonggpu_FreeMemory(dev, memory, NULL);
   ai.allocationSize = req.memoryRequirements.size - 1;
   assert(loonggpu_AllocateMemory(dev, &ai, NULL, &memory) == VK_ERROR_INVALID_EXTERNAL_HANDLE && !memory);
   struct wsi_memory_allocate_info wsi = {.sType = VK_STRUCTURE_TYPE_WSI_MEMORY_ALLOCATE_INFO_MESA, .implicit_sync = true};
   ai.pNext = &wsi; ai.allocationSize = 16384;
   assert(loonggpu_AllocateMemory(dev, &ai, NULL, &memory) != VK_SUCCESS && !memory);
   loonggpu_DestroyBuffer(dev, buffer, NULL); loonggpu_DestroyBuffer(dev, other, NULL);
   memory_finish(&f, before);
   puts("PASS external memory capability gating, dedicated binding/size, unsupported WSI implicit sync");
}
static void image_layouts(void)
{
   const VkFormat formats[] = {VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
                               VK_FORMAT_D32_SFLOAT};
   /* Different descriptor widths, depth layout and an allocation-expanding
    * diagnostic pitch.  Every image is queried before binding. */
   for (unsigned variant = 0; variant < 4; variant++) {
      unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = memory_init(&f);
      if (variant == 3) assert(!setenv("LOONGGPU_TEX_PITCH", "8192", 1));
      else assert(!unsetenv("LOONGGPU_TEX_PITCH"));
      VkExternalMemoryImageCreateInfo external = {
         .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
         .handleTypes = variant == 2 ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT : LOONGGPU_EXTERNAL_MEMORY_FD_TYPES};
      VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = &external, .imageType = VK_IMAGE_TYPE_2D,
         .format = formats[variant % 3], .extent = {7, 3, 1}, .mipLevels = 1,
         .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_LINEAR, .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT};
      if (variant == 3) ci.format = VK_FORMAT_R8G8B8A8_UNORM;
      VkImage image;
      assert(loonggpu_CreateImage(dev, &ci, NULL, &image) == VK_SUCCESS);
      VkImageAspectFlags aspect = variant == 2 ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
      VkImageSubresource2 sub = {.sType = VK_STRUCTURE_TYPE_IMAGE_SUBRESOURCE_2,
         .imageSubresource = {.aspectMask = aspect}};
      VkSubresourceLayout before_bind;
      loonggpu_GetImageSubresourceLayout(dev, image, &sub.imageSubresource, &before_bind);
      /* A depth image (variant 2) lives in the hardware's tile-2 image-data
       * class: the pitch is the next power of two of the width with a 64-texel
       * floor and rows are padded to the 4-row tile height, so its subresource
       * is level_bytes (ALIGN_POT(row_pitch * ALIGN_POT(height, 4), 256)) and
       * not row_pitch * height.  Colour images keep their dense rows. */
      uint64_t expected_pitch = variant == 0 ? 7 : variant == 1 ? 28 : variant == 2 ? 256 : 32768;
      uint64_t expected_size = variant == 2 ? 1024 : expected_pitch * 3;
      assert(before_bind.offset == 0 && before_bind.rowPitch == expected_pitch);
      assert(before_bind.size == expected_size);
      VkDeviceImageSubresourceInfo query = {.sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_SUBRESOURCE_INFO,
         .pCreateInfo = &ci, .pSubresource = &sub};
      VkSubresourceLayout2 layout = {.sType = VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2};
      loonggpu_GetDeviceImageSubresourceLayout(dev, &query, &layout);
      assert(!memcmp(&layout.subresourceLayout, &before_bind, sizeof(before_bind)));
      VkMemoryDedicatedRequirements dedicated = {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
         .requiresDedicatedAllocation = VK_TRUE, .prefersDedicatedAllocation = VK_TRUE};
      VkMemoryRequirements2 req = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, .pNext = &dedicated};
      VkDeviceImageMemoryRequirements ri = {.sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS, .pCreateInfo = &ci};
      loonggpu_GetDeviceImageMemoryRequirements(dev, &ri, &req);
      assert(!dedicated.requiresDedicatedAllocation && !dedicated.prefersDedicatedAllocation);
      VkMemoryRequirements object_req;
      loonggpu_GetImageMemoryRequirements(dev, image, &object_req);
      assert(object_req.size == req.memoryRequirements.size && object_req.size >= before_bind.size);
      assert(object_req.alignment == 16384);
      /* Later environment changes must not change an existing image's size,
       * descriptor pitch, allocation retirement extent or layout. */
      assert(!setenv("LOONGGPU_TEX_PITCH", "64", 1));
      VkMemoryRequirements stable_req;
      loonggpu_GetImageMemoryRequirements(dev, image, &stable_req);
      assert(stable_req.size == object_req.size);
      VkDeviceMemory memory;
      assert(allocate(&f, object_req.size + 16384, 1, external.handleTypes,
                      0, -1, NULL, &memory) == VK_SUCCESS);
      /* Non-dedicated memory reaches the actual overflow bounds check. */
      assert(loonggpu_BindImageMemory(dev, image, memory, UINT64_MAX - 16383) != VK_SUCCESS && !maps);
      uint32_t bind_done = next_sync + 1;
      assert(loonggpu_BindImageMemory(dev, image, memory, 16384) == VK_SUCCESS);
      loonggpu_GetImageSubresourceLayout2(dev, image, &sub, &layout);
      assert(!memcmp(&layout.subresourceLayout, &before_bind, sizeof(before_bind)));
      assert(loonggpu_image_from_handle(image)->row_pitch == expected_pitch);
      struct loonggpu_device_memory *mem = loonggpu_device_memory_from_handle(memory);
      memset(mem->map, 0xa5, mem->vk.size);
      /* A consumer applies the binding offset exactly once. */
      uint8_t *data = (uint8_t *)mem->map + 16384 + layout.subresourceLayout.offset;
      for (unsigned row = 0; row < 3; row++)
         memset(data + row * expected_pitch, 0x63, 7 * (variant == 0 ? 1 : 4));
      for (unsigned i = 0; i < 16384; i++) assert(((uint8_t *)mem->map)[i] == 0xa5);
      assert(data[0] == 0x63 && data[2 * expected_pitch] == 0x63);
      signal_job(bind_done, 1, 0); await_destroy(bind_done);
      loonggpu_DestroyImage(dev, image, NULL); loonggpu_FreeMemory(dev, memory, NULL);
      memory_finish(&f, before);
   }
   assert(!unsetenv("LOONGGPU_TEX_PITCH"));
   puts("PASS image layouts: unbound/device queries, colour/depth pitch, immutable override, offset and allocation bounds");
}
static void dedicated_images(void)
{
   for (unsigned opaque = 0; opaque < 2; opaque++) {
      unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = memory_init(&f);
      VkExternalMemoryHandleTypeFlagBits type = opaque ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT : VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
      VkExternalMemoryImageCreateInfo external = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, .handleTypes = type};
      VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .pNext = &external,
         .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM, .extent = {7, 3, 1},
         .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_LINEAR, .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT};
      VkImage a, b, other;
      assert(loonggpu_CreateImage(dev, &ci, NULL, &a) == VK_SUCCESS);
      assert(loonggpu_CreateImage(dev, &ci, NULL, &b) == VK_SUCCESS);
      assert(loonggpu_CreateImage(dev, &ci, NULL, &other) == VK_SUCCESS);
      VkMemoryDedicatedRequirements dr = {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
         .prefersDedicatedAllocation = VK_TRUE, .requiresDedicatedAllocation = VK_TRUE};
      VkMemoryRequirements2 req = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, .pNext = &dr};
      VkImageMemoryRequirementsInfo2 ri = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, .image = a};
      loonggpu_GetImageMemoryRequirements2(dev, &ri, &req);
      assert(!dr.prefersDedicatedAllocation && !dr.requiresDedicatedAllocation);
      VkExportMemoryAllocateInfo ex = {.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, .handleTypes = type};
      VkMemoryDedicatedAllocateInfo di = {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, .pNext = &ex, .image = a};
      VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &di,
         .allocationSize = req.memoryRequirements.size, .memoryTypeIndex = 1};
      VkDeviceMemory mem;
      assert(loonggpu_AllocateMemory(dev, &ai, NULL, &mem) == VK_SUCCESS);
      memset(loonggpu_device_memory_from_handle(mem)->map, 0x3c, ai.allocationSize);
      int fd; assert(export_memory(&f, mem, type, &fd) == VK_SUCCESS);
      loonggpu_FreeMemory(dev, mem, NULL); loonggpu_DestroyImage(dev, a, NULL);
      VkImportMemoryFdInfoKHR im = {.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, .handleType = type, .fd = fd};
      di.image = b; di.pNext = &im; ai.memoryTypeIndex = opaque ? 1 : 2;
      assert(loonggpu_AllocateMemory(dev, &ai, NULL, &mem) == VK_SUCCESS); assert_closed(fd);
      assert(loonggpu_BindImageMemory(dev, other, mem, 0) == VK_ERROR_INVALID_EXTERNAL_HANDLE && !maps);
      uint32_t done = next_sync + 1;
      assert(loonggpu_BindImageMemory(dev, b, mem, 0) == VK_SUCCESS);
      VkImageSubresource sub = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT}; VkSubresourceLayout layout;
      loonggpu_GetImageSubresourceLayout(dev, b, &sub, &layout);
      assert(layout.rowPitch == 28 && layout.size == 84 && !layout.offset);
      uint8_t *data = loonggpu_device_memory_from_handle(mem)->map;
      for (unsigned i = 0; i < layout.size; i++) assert(data[i] == 0x3c);
      signal_job(done, 1, 0); await_destroy(done);
      loonggpu_DestroyImage(dev, b, NULL); loonggpu_DestroyImage(dev, other, NULL);
      loonggpu_FreeMemory(dev, mem, NULL);
      memory_finish(&f, before);
   }
   puts("PASS dedicated images: opaque/dma-buf import after exporter destruction, contents, layout and bind target");
}
static void import_errors(void)
{
   unsigned before = fd_count(); struct runtime_fixture f; VkDevice dev = memory_init(&f);
   VkDeviceMemory memory, imported_memory;
   assert(allocate(&f, 16384, 1, LOONGGPU_EXTERNAL_MEMORY_FD_TYPES, 0, -1, NULL, &memory) == VK_SUCCESS);
   int fd; assert(export_memory(&f, memory, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &fd) == VK_SUCCESS);
   import_error = ENOMEM;
   assert(allocate(&f, 16384, 2, 0, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, NULL, &imported_memory) == VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(!imported_memory); assert_open(fd);
   VkMemoryFdPropertiesKHR props = {.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR, .memoryTypeBits = 0x12345678};
   assert(loonggpu_GetMemoryFdPropertiesKHR(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &props) == VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(props.memoryTypeBits == 0x12345678); assert_open(fd);
   import_error = 0;
   struct loonggpu_bo *bo = loonggpu_device_memory_from_handle(memory)->bo;
   unsigned refs = bo->references;
   assert(!loonggpu_winsys_bo_import(f.core.ws, fd, 32768) && errno == EINVAL);
   assert(bo->references == refs && !closed);
   bo->references = UINT32_MAX;
   assert(!loonggpu_winsys_bo_import(f.core.ws, fd, 16384) && errno == EOVERFLOW);
   assert(bo->references == UINT32_MAX && !closed);
   bo->references = refs;
   close(fd); loonggpu_FreeMemory(dev, memory, NULL);
   memory_finish(&f, before);
   puts("PASS import errors: OOM classification, FD/output preservation, alias size and reference overflow");
}
/* Failure provenance matters: descriptor exhaustion, bad handles, transient
 * contention and terminal I/O are not interchangeable. Services use memfds,
 * so this verifies the actual ICD/common ownership path, not foreign DMA. */
static void fd_error_classification(void)
{
   const struct {
      int error;
      VkResult export_result, import_result;
   } cases[] = {
      {ENOMEM, VK_ERROR_OUT_OF_HOST_MEMORY, VK_ERROR_OUT_OF_HOST_MEMORY},
      {EMFILE, VK_ERROR_TOO_MANY_OBJECTS, VK_ERROR_UNKNOWN},
      {ENFILE, VK_ERROR_TOO_MANY_OBJECTS, VK_ERROR_UNKNOWN},
      {EINVAL, VK_ERROR_UNKNOWN, VK_ERROR_INVALID_EXTERNAL_HANDLE},
      {EBADF, VK_ERROR_UNKNOWN, VK_ERROR_INVALID_EXTERNAL_HANDLE},
      {ENOTTY, VK_ERROR_UNKNOWN, VK_ERROR_INVALID_EXTERNAL_HANDLE},
      {ENXIO, VK_ERROR_UNKNOWN, VK_ERROR_INVALID_EXTERNAL_HANDLE},
      {EOPNOTSUPP, VK_ERROR_UNKNOWN, VK_ERROR_INVALID_EXTERNAL_HANDLE},
      {EACCES, VK_ERROR_UNKNOWN, VK_ERROR_INVALID_EXTERNAL_HANDLE},
      {EBUSY, VK_ERROR_UNKNOWN, VK_ERROR_UNKNOWN},
      {ENOSPC, VK_ERROR_UNKNOWN, VK_ERROR_UNKNOWN},
      {EOVERFLOW, VK_ERROR_UNKNOWN, VK_ERROR_UNKNOWN},
      {EIO, VK_ERROR_UNKNOWN, VK_ERROR_UNKNOWN},
      {ENODEV, VK_ERROR_UNKNOWN, VK_ERROR_UNKNOWN},
      {ETIMEDOUT, VK_ERROR_UNKNOWN, VK_ERROR_UNKNOWN},
   };
   for (unsigned stage = 0; stage < 5; stage++) {
      for (unsigned i = 0; i <= ARRAY_SIZE(cases); i++) {
         unsigned index = i % ARRAY_SIZE(cases);
         unsigned before = fd_count(); struct runtime_fixture f;
         VkDevice dev = memory_init(&f);
         VkDeviceMemory memory;
         assert(allocate(&f, 16384, 1, LOONGGPU_EXTERNAL_MEMORY_FD_TYPES,
                         0, -1, NULL, &memory) == VK_SUCCESS);
         int fd;
         assert(export_memory(&f, memory, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &fd) == VK_SUCCESS);
         assert(lseek(fd, 17, SEEK_SET) == 17);
         if (stage) loonggpu_FreeMemory(dev, memory, NULL);
         unsigned open_fds = fd_count();
         VkResult expected = stage ? cases[index].import_result : cases[index].export_result;
         if (i == ARRAY_SIZE(cases)) {
            fd_late_error = -EIO;
            expected = VK_ERROR_UNKNOWN;
         }
         if (!stage) {
            int output = -42;
            export_error = cases[index].error;
            assert(export_memory(&f, memory, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &output) == expected);
            assert(output == -42);
         } else {
            import_error = stage == 1 || stage == 3 ? cases[index].error : 0;
            map_error = stage == 2 || stage == 4 ? cases[index].error : 0;
            if (stage >= 3) {
               VkDeviceMemory result_memory = (VkDeviceMemory)(uintptr_t)1;
               assert(allocate(&f, 16384, 2, 0, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                  fd, NULL, &result_memory) == expected);
               assert(!result_memory && !f.core.ws->bos);
            } else {
               VkMemoryFdPropertiesKHR props = {
                  .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
                  .memoryTypeBits = 0x12345678,
               };
               assert(loonggpu_GetMemoryFdPropertiesKHR(dev,
                  VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &props) == expected);
               assert(props.memoryTypeBits == 0x12345678 && !f.core.ws->bos);
            }
         }
         assert(fd_count() == open_fds && lseek(fd, 0, SEEK_CUR) == 17);
         assert_open(fd);
         bool terminal = fd_late_error || cases[index].error == EIO ||
                         cases[index].error == ENODEV || cases[index].error == ETIMEDOUT;
         assert(!!loonggpu_winsys_error(f.core.ws) == terminal);
         if (terminal)
            assert(loonggpu_winsys_error(f.core.ws) ==
                   (fd_late_error ? fd_late_error : -cases[index].error));
         export_error = import_error = map_error = fd_late_error = 0;
         if (!stage) loonggpu_FreeMemory(dev, memory, NULL);
         close(fd);
         memory_finish(&f, before);
      }
   }
   puts("PASS 80 FD/allocation error stages: precise classification, sticky I/O loss, unchanged output/offset and balanced FD/GEM references");
}

static void fd_export_during_cpu_lease(void)
{
   for (unsigned write = 0; write < 2; write++) {
      unsigned before = fd_count(); struct runtime_fixture f;
      VkDevice dev = memory_init(&f);
      VkDeviceMemory memory;
      assert(allocate(&f, 16384, 1, LOONGGPU_EXTERNAL_MEMORY_FD_TYPES,
                      0, -1, NULL, &memory) == VK_SUCCESS);
      struct loonggpu_bo *bo = loonggpu_device_memory_from_handle(memory)->bo;
      struct loonggpu_cpu_lease *lease;
      assert(!loonggpu_winsys_bo_cpu_access_begin(f.core.ws, bo, 0, 16384,
         write ? LOONGGPU_CPU_ACCESS_WRITE : LOONGGPU_CPU_ACCESS_READ, 0, &lease));
      unsigned refs = bo->references, fds = fd_count();
      int output = -42;
      /* Common creates then closes a PRIME fd on this real lease rejection. */
      assert(export_memory(&f, memory, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &output) == VK_ERROR_UNKNOWN);
      assert(output == -42 && fd_count() == fds && bo->references == refs);
      assert(!bo->external_users && !loonggpu_winsys_error(f.core.ws));
      assert(!loonggpu_winsys_bo_cpu_access_end(lease));
      assert(export_memory(&f, memory, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, &output) == VK_SUCCESS);
      assert_open(output); close(output);
      loonggpu_FreeMemory(dev, memory, NULL);
      memory_finish(&f, before);
   }
   puts("PASS read/write CPU lease export rejection: private fd closed, caller output and ownership unchanged, successful retry after END");
}

#ifdef LOONGGPU_TEST_CPU_ACCESS
int memory_fd_fixture_main(void);
int memory_fd_fixture_main(void)
#else
int main(void)
#endif
{
   alarm(40); setbuf(stdout, NULL);
   for (unsigned opaque = 0; opaque < 2; opaque++)
      for (unsigned destroyed = 0; destroyed < 2; destroyed++) alias_and_size(opaque, destroyed);
   memory_failures(); allocators_and_loss(); managed_retirement(); contracts(); image_layouts(); dedicated_images(); import_errors(); fd_error_classification(); fd_export_during_cpu_lease();
   return 0;
}
