/* SPDX-License-Identifier: MIT */
/* Actual Vulkan runtime/ICD, OS FD ownership, modeled DRM payloads.
 * These memfds are deliberately NOT Linux sync-files or hardware evidence. */
#include "runtime_sync_fixture.h"
#include <dirent.h>
#include <sys/stat.h>

struct fd_payload { ino_t inode; bool opaque; unsigned payload; };
static struct fd_payload fd_payloads[256];
static unsigned fd_count, imports, exports;
static int import_error, export_error, last_export_fd;

static struct fd_payload *fd_payload(int fd)
{
   struct stat st;
   if (fstat(fd, &st)) return NULL;
   for (unsigned i = 0; i < fd_count; i++)
      if (fd_payloads[i].inode == st.st_ino) return &fd_payloads[i];
   return NULL;
}
static int payload_fd(bool opaque, unsigned payload, int *out)
{
   if (export_error) return model_error(export_error);
   int fd = memfd_create("loonggpu-modeled-sync", MFD_CLOEXEC);
   assert(fd >= 0 && fd_count < ARRAY_SIZE(fd_payloads));
   struct stat st; assert(!fstat(fd, &st));
   fd_payloads[fd_count++] = (struct fd_payload){st.st_ino, opaque, payload};
   *out = last_export_fd = fd; exports++;
   return 0;
}
static int provider_handle_to_fd(struct util_sync_provider *p, uint32_t h, int *out)
{
   (void)p;
   pthread_mutex_lock(&model_lock);
   int ret = payload_fd(true, model_identity(h), out);
   pthread_mutex_unlock(&model_lock);
   return ret;
}
static int provider_fd_to_handle(struct util_sync_provider *p, int fd, uint32_t *h)
{
   if (import_error) return model_error(import_error);
   struct fd_payload *f = fd_payload(fd);
   if (!f || !f->opaque) return model_error(EINVAL);
   int ret = provider_create(p, 0, h);
   if (ret) return ret;
   pthread_mutex_lock(&model_lock);
   model_alias[*h] = f->payload;
   model_published(f->payload, model_lookup(*h, 0) != 0);
   imports++; pthread_mutex_unlock(&model_lock);
   return 0;
}
static int provider_import_file(struct util_sync_provider *p, uint32_t h, int fd)
{
   (void)p;
   if (import_error) return model_error(import_error);
   struct fd_payload *f = fd_payload(fd);
   if (!f || f->opaque) return model_error(EINVAL);
   pthread_mutex_lock(&model_lock);
   model_set(h, 0, f->payload); imports++; model_progress();
   pthread_mutex_unlock(&model_lock);
   return 0;
}
static int provider_export_file(struct util_sync_provider *p, uint32_t h, int *out)
{
   (void)p;
   pthread_mutex_lock(&model_lock);
   unsigned node = model_lookup(h, 0);
   int ret = node ? payload_fd(false, node, out) : model_error(EINVAL);
   pthread_mutex_unlock(&model_lock);
   return ret;
}
static unsigned open_fds(void)
{
   DIR *d = opendir("/proc/self/fd"); assert(d);
   unsigned count = 0;
   for (struct dirent *e; (e = readdir(d)); )
      if (e->d_name[0] != '.') count++;
   closedir(d); return count;
}
static void closed_fd(int fd)
{ errno = 0; assert(fcntl(fd, F_GETFD) == -1 && errno == EBADF); }
static void live_fd(int fd)
{ int flags = fcntl(fd, F_GETFD); assert(flags >= 0 && (flags & FD_CLOEXEC)); }
static VkDevice init_external(struct runtime_fixture *f)
{
   fd_count = imports = exports = 0; import_error = export_error = 0; last_export_fd = -1;
   provider.handle_to_fd = provider_handle_to_fd;
   provider.fd_to_handle = provider_fd_to_handle;
   provider.import_sync_file = provider_import_file;
   provider.export_sync_file = provider_export_file;
   const char *extensions[] = {VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME,
      VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME, VK_KHR_EXTERNAL_FENCE_EXTENSION_NAME,
      VK_KHR_EXTERNAL_FENCE_FD_EXTENSION_NAME};
   runtime_init_extensions(f, true, extensions, ARRAY_SIZE(extensions));
   return loonggpu_device_to_handle(f->device);
}
static VkSemaphore external_sem(struct runtime_fixture *f, bool timeline)
{
   VkSemaphoreTypeCreateInfo type = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = timeline ? VK_SEMAPHORE_TYPE_TIMELINE : VK_SEMAPHORE_TYPE_BINARY};
   VkExportSemaphoreCreateInfo export = {.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
      .pNext = &type, .handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT |
         (timeline ? 0 : VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT)};
   VkSemaphoreCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &export};
   VkSemaphore sem;
   assert(f->device->vk.dispatch_table.CreateSemaphore(loonggpu_device_to_handle(f->device), &ci, NULL, &sem) == VK_SUCCESS);
   return sem;
}
static VkFence external_fence(struct runtime_fixture *f)
{
   VkExportFenceCreateInfo export = {.sType = VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO,
      .handleTypes = VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT | VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT};
   VkFenceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .pNext = &export};
   VkFence fence;
   assert(f->device->vk.dispatch_table.CreateFence(loonggpu_device_to_handle(f->device), &ci, NULL, &fence) == VK_SUCCESS);
   return fence;
}
static VkResult sem_import(struct runtime_fixture *f, VkSemaphore sem, bool opaque, bool temp, int fd)
{
   VkImportSemaphoreFdInfoKHR info = {.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
      .semaphore = sem, .handleType = opaque ? VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT : VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
      .flags = temp ? VK_SEMAPHORE_IMPORT_TEMPORARY_BIT : 0, .fd = fd};
   return f->device->vk.dispatch_table.ImportSemaphoreFdKHR(loonggpu_device_to_handle(f->device), &info);
}
static VkResult sem_export(struct runtime_fixture *f, VkSemaphore sem, bool opaque, int *fd)
{
   VkSemaphoreGetFdInfoKHR info = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
      .semaphore = sem, .handleType = opaque ? VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT : VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT};
   return f->device->vk.dispatch_table.GetSemaphoreFdKHR(loonggpu_device_to_handle(f->device), &info, fd);
}
static VkResult fence_import(struct runtime_fixture *f, VkFence fence, bool opaque, bool temp, int fd)
{
   VkImportFenceFdInfoKHR info = {.sType = VK_STRUCTURE_TYPE_IMPORT_FENCE_FD_INFO_KHR,
      .fence = fence, .handleType = opaque ? VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT : VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
      .flags = temp ? VK_FENCE_IMPORT_TEMPORARY_BIT : 0, .fd = fd};
   return f->device->vk.dispatch_table.ImportFenceFdKHR(loonggpu_device_to_handle(f->device), &info);
}
static VkResult fence_export(struct runtime_fixture *f, VkFence fence, bool opaque, int *fd)
{
   VkFenceGetFdInfoKHR info = {.sType = VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR,
      .fence = fence, .handleType = opaque ? VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT : VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT};
   return f->device->vk.dispatch_table.GetFenceFdKHR(loonggpu_device_to_handle(f->device), &info, fd);
}
static uint32_t fence_handle(VkFence fence)
{ return vk_sync_as_drm_syncobj(vk_fence_get_active_sync(vk_fence_from_handle(fence)))->syncobj; }
static unsigned publish(uint32_t handle, uint64_t point, bool complete)
{
   pthread_mutex_lock(&model_lock);
   assert(++node_count < ARRAY_SIZE(nodes));
   unsigned n = node_count; nodes[n].complete = complete;
   model_set(handle, point, n); model_progress();
   pthread_mutex_unlock(&model_lock); return n;
}
static void complete(unsigned node)
{
   pthread_mutex_lock(&model_lock); nodes[node].complete = true; model_progress(); pthread_mutex_unlock(&model_lock);
}
static VkResult queue_wait(struct runtime_fixture *f, VkSemaphore sem, VkFence fence)
{
   VkSemaphoreSubmitInfo wait = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = sem, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
   VkSubmitInfo2 info = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .waitSemaphoreInfoCount = 1, .pWaitSemaphoreInfos = &wait};
   return f->device->vk.dispatch_table.QueueSubmit2(loonggpu_queue_to_handle(&f->queues[0]), 1, &info, fence);
}
static void reset_export_failure(bool semaphore)
{
   unsigned before = open_fds();
   struct runtime_fixture f; VkDevice dev = init_external(&f);
   VkSemaphore sem = external_sem(&f, false); VkFence fence = external_fence(&f);
   publish(semaphore ? runtime_sem_handle(sem) : fence_handle(fence), 0, true);
   unsigned after_init = open_fds();
   provider_reset_error = EIO;
   int fd = -42;
   VkResult r = semaphore ? sem_export(&f, sem, false, &fd) : fence_export(&f, fence, false, &fd);
   assert(r != VK_SUCCESS && exports == 1);
   /* No FD ownership can be transferred on an unsuccessful export. */
   assert(open_fds() == after_init);
   closed_fd(last_export_fd); assert(fd == -42);
   provider_reset_error = 0;
   loonggpu_DestroySemaphore(dev, sem, NULL); loonggpu_DestroyFence(dev, fence, NULL);
   runtime_finish(&f); assert(open_fds() == before);
   printf("PASS reset-after-export failure: %s FD closed, output unchanged\n", semaphore ? "semaphore" : "fence");
}
static void opaque_identity(void)
{
   unsigned before = open_fds();
   struct runtime_fixture f; VkDevice dev = init_external(&f);
   VkSemaphore a = external_sem(&f, true), b = runtime_sem(&f, true, 0), c = runtime_sem(&f, true, 0);
   int fd; assert(sem_export(&f, a, true, &fd) == VK_SUCCESS); live_fd(fd);
   int duplicate = fcntl(fd, F_DUPFD_CLOEXEC, 0); assert(duplicate >= 0);
   assert(sem_import(&f, b, true, false, fd) == VK_SUCCESS); closed_fd(fd);
   loonggpu_DestroySemaphore(dev, a, NULL);
   uint64_t point = (UINT64_C(1) << 48) + 77, value = 0;
   VkSemaphoreSignalInfo signal = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, .semaphore = b, .value = point};
   assert(loonggpu_SignalSemaphore(dev, &signal) == VK_SUCCESS);
   /* The FD retained the syncobj after exporter destruction and sees FUTURE signals. */
   assert(sem_import(&f, c, true, false, duplicate) == VK_SUCCESS); closed_fd(duplicate);
   assert(loonggpu_GetSemaphoreCounterValue(dev, c, &value) == VK_SUCCESS && value == point);
   signal.semaphore = c; signal.value++;
   assert(loonggpu_SignalSemaphore(dev, &signal) == VK_SUCCESS);
   assert(loonggpu_GetSemaphoreCounterValue(dev, b, &value) == VK_SUCCESS && value == point + 1);
   assert(sem_export(&f, b, false, &fd) == VK_ERROR_INVALID_EXTERNAL_HANDLE);
   assert(sem_export(&f, b, true, &fd) == VK_SUCCESS);
   assert(sem_import(&f, c, true, true, fd) != VK_SUCCESS); live_fd(fd); close(fd);
   loonggpu_DestroySemaphore(dev, b, NULL); loonggpu_DestroySemaphore(dev, c, NULL);
   runtime_finish(&f); assert(open_fds() == before);
   puts("PASS opaque timeline: shared identity, future high points, exporter destruction, invalid forms");
}
static void temporary_and_shared(bool opaque)
{
   unsigned before = open_fds();
   struct runtime_fixture f; VkDevice dev = init_external(&f);
   VkSemaphore source = external_sem(&f, false), target = runtime_sem(&f, false, 0);
   VkFence done = runtime_fence(&f);
   uint32_t permanent = runtime_sem_handle(target);
   unsigned node = publish(runtime_sem_handle(source), 0, false);
   int fd; assert(sem_export(&f, source, opaque, &fd) == VK_SUCCESS); live_fd(fd);
   assert(sem_import(&f, target, opaque, true, fd) == VK_SUCCESS); closed_fd(fd);
   uint32_t temporary = runtime_sem_handle(target);
   assert(temporary != permanent);
   int bad = memfd_create("not-a-sync-payload", MFD_CLOEXEC); assert(bad >= 0);
   assert(sem_import(&f, target, opaque, true, bad) != VK_SUCCESS);
   live_fd(bad); close(bad); assert(runtime_sem_handle(target) == temporary);
   assert(queue_wait(&f, target, done) == VK_SUCCESS);
   assert(runtime_sem_handle(target) == permanent);
   await_counter(&model_accepted, 1);
   assert(loonggpu_GetFenceStatus(dev, done) == VK_NOT_READY);
   loonggpu_DestroySemaphore(dev, source, NULL);
   complete(node);
   assert(loonggpu_WaitForFences(dev, 1, &done, true, 3000000000) == VK_SUCCESS);
   await_destroy(temporary);
   /* The permanent payload can be reused after consuming the temporary one. */
   assert(loonggpu_ResetFences(dev, 1, &done) == VK_SUCCESS);
   publish(permanent, 0, true);
   assert(queue_wait(&f, target, done) == VK_SUCCESS);
   assert(loonggpu_WaitForFences(dev, 1, &done, true, 3000000000) == VK_SUCCESS);
   loonggpu_DestroySemaphore(dev, target, NULL); loonggpu_DestroyFence(dev, done, NULL);
   runtime_finish(&f); assert(open_fds() == before);
   printf("PASS temporary %s: failed replacement, actual queue consumption, permanent restoration\n", opaque ? "opaque" : "sync-file");
}
static void shared_move(void)
{
   unsigned before = open_fds();
   struct runtime_fixture f; VkDevice dev = init_external(&f);
   VkSemaphore a = external_sem(&f, false), b = runtime_sem(&f, false, 0);
   VkFence done = runtime_fence(&f);
   int fd; assert(sem_export(&f, a, true, &fd) == VK_SUCCESS);
   assert(sem_import(&f, b, true, false, fd) == VK_SUCCESS);
   uint32_t ha = runtime_sem_handle(a), hb = runtime_sem_handle(b);
   unsigned node = publish(ha, 0, false), previous_exports = exports;
   assert(queue_wait(&f, b, done) == VK_SUCCESS);
   assert(runtime_sem_handle(b) == hb && exports == previous_exports + 1);
   pthread_mutex_lock(&model_lock); assert(!model_lookup(ha, 0) && !model_lookup(hb, 0)); pthread_mutex_unlock(&model_lock);
   await_counter(&model_accepted, 1);
   assert(loonggpu_GetFenceStatus(dev, done) == VK_NOT_READY);
   loonggpu_DestroySemaphore(dev, a, NULL); loonggpu_DestroySemaphore(dev, b, NULL);
   complete(node);
   assert(loonggpu_WaitForFences(dev, 1, &done, true, 3000000000) == VK_SUCCESS);
   loonggpu_DestroyFence(dev, done, NULL); runtime_finish(&f); assert(open_fds() == before);
   puts("PASS shared binary move: snapshot export/import, shared reset, captured pending node survives");
}

static void shared_move_failure(unsigned failure)
{
   unsigned before = open_fds();
   struct runtime_fixture f; VkDevice dev = init_external(&f);
   VkSemaphore sem = external_sem(&f, false); VkFence done = runtime_fence(&f);
   int fd; assert(sem_export(&f, sem, true, &fd) == VK_SUCCESS); close(fd);
   uint32_t handle = runtime_sem_handle(sem);
   unsigned node = publish(handle, 0, false), open_before_submit = open_fds();
   if (failure == 0) export_error = EMFILE;
   if (failure == 1) import_error = EINVAL;
   if (failure == 2) provider_reset_error = EIO;
   assert(queue_wait(&f, sem, done) != VK_SUCCESS);
   assert(open_fds() == open_before_submit);
   pthread_mutex_lock(&model_lock);
   assert(model_lookup(handle, 0) == node && model_accepted == 0);
   pthread_mutex_unlock(&model_lock);
   export_error = import_error = provider_reset_error = 0;
   loonggpu_DestroySemaphore(dev, sem, NULL); loonggpu_DestroyFence(dev, done, NULL);
   runtime_finish(&f); assert(open_fds() == before);
   printf("PASS shared binary move failure %u: internal FD/temporary cleanup, no submission\n", failure);
}

static void fence_payloads(void)
{
   unsigned before = open_fds();
   struct runtime_fixture f; VkDevice dev = init_external(&f);
   VkFence a = external_fence(&f), b = external_fence(&f);
   uint32_t permanent = fence_handle(b);
   unsigned node = publish(fence_handle(a), 0, false);
   int fd; assert(fence_export(&f, a, false, &fd) == VK_SUCCESS); live_fd(fd);
   assert(loonggpu_GetFenceStatus(dev, a) == VK_NOT_READY);
   loonggpu_DestroyFence(dev, a, NULL);
   assert(fence_import(&f, b, false, true, fd) == VK_SUCCESS); closed_fd(fd);
   assert(loonggpu_GetFenceStatus(dev, b) == VK_NOT_READY);
   complete(node); assert(loonggpu_GetFenceStatus(dev, b) == VK_SUCCESS);
   assert(fence_export(&f, b, false, &fd) == VK_SUCCESS);
   assert(fence_handle(b) == permanent && loonggpu_GetFenceStatus(dev, b) == VK_NOT_READY); close(fd);
   assert(fence_import(&f, b, false, true, -1) == VK_SUCCESS);
   assert(loonggpu_GetFenceStatus(dev, b) == VK_SUCCESS);
   assert(loonggpu_ResetFences(dev, 1, &b) == VK_SUCCESS && fence_handle(b) == permanent);
   assert(loonggpu_GetFenceStatus(dev, b) == VK_NOT_READY);
   a = external_fence(&f);
   assert(fence_export(&f, a, true, &fd) == VK_SUCCESS);
   assert(fence_import(&f, b, true, false, fd) == VK_SUCCESS); closed_fd(fd);
   publish(fence_handle(a), 0, true);
   assert(loonggpu_GetFenceStatus(dev, b) == VK_SUCCESS);
   loonggpu_DestroyFence(dev, a, NULL);
   assert(loonggpu_ResetFences(dev, 1, &b) == VK_SUCCESS);
   assert(loonggpu_GetFenceStatus(dev, b) == VK_NOT_READY);
   loonggpu_DestroyFence(dev, b, NULL); runtime_finish(&f); assert(open_fds() == before);
   puts("PASS fence: sync-file snapshot, temporary export/reset restoration, -1 sentinel, opaque alias");
}

static void properties_and_dispatch(void)
{
   struct runtime_fixture f; VkDevice dev = init_external(&f); (void)dev;
   VkPhysicalDevice physical = vk_physical_device_to_handle(&f.physical.vk);
   uint32_t count = 0;
   assert(f.physical.vk.dispatch_table.EnumerateDeviceExtensionProperties(physical, NULL, &count, NULL) == VK_SUCCESS);
   VkExtensionProperties *properties = calloc(count, sizeof(*properties));
   assert(properties);
   assert(f.physical.vk.dispatch_table.EnumerateDeviceExtensionProperties(physical, NULL, &count, properties) == VK_SUCCESS);
   const char *names[] = {VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
      VK_KHR_EXTERNAL_FENCE_EXTENSION_NAME, VK_KHR_EXTERNAL_FENCE_FD_EXTENSION_NAME};
   for (unsigned i = 0; i < ARRAY_SIZE(names); i++) {
      bool found = false;
      for (unsigned j = 0; j < count; j++) found |= !strcmp(names[i], properties[j].extensionName);
      assert(found);
   }
   free(properties);
   assert(vk_device_get_proc_addr(&f.device->vk, "vkImportSemaphoreFdKHR") == (PFN_vkVoidFunction)loonggpu_ImportSemaphoreFdKHR);
   assert(vk_device_get_proc_addr(&f.device->vk, "vkGetSemaphoreFdKHR") == (PFN_vkVoidFunction)loonggpu_GetSemaphoreFdKHR);
   assert(vk_device_get_proc_addr(&f.device->vk, "vkImportFenceFdKHR") == (PFN_vkVoidFunction)loonggpu_ImportFenceFdKHR);
   assert(vk_device_get_proc_addr(&f.device->vk, "vkGetFenceFdKHR") == (PFN_vkVoidFunction)loonggpu_GetFenceFdKHR);
   for (unsigned timeline = 0; timeline < 2; timeline++) {
      for (unsigned opaque = 0; opaque < 2; opaque++) {
         VkSemaphoreTypeCreateInfo type = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            .semaphoreType = timeline ? VK_SEMAPHORE_TYPE_TIMELINE : VK_SEMAPHORE_TYPE_BINARY};
         VkPhysicalDeviceExternalSemaphoreInfo info = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO,
            .pNext = &type, .handleType = opaque ? VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT : VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT};
         VkExternalSemaphoreProperties props = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
         f.physical.vk.dispatch_table.GetPhysicalDeviceExternalSemaphoreProperties(physical, &info, &props);
         unsigned expected = timeline && !opaque ? 0 : VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT | VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT;
         assert(props.externalSemaphoreFeatures == expected);
         assert((props.compatibleHandleTypes & info.handleType) == (expected ? info.handleType : 0));
         if (timeline) assert(!(props.compatibleHandleTypes & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT));
      }
   }
   for (unsigned opaque = 0; opaque < 2; opaque++) {
      VkPhysicalDeviceExternalFenceInfo info = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_FENCE_INFO,
         .handleType = opaque ? VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT : VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT};
      VkExternalFenceProperties props = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_FENCE_PROPERTIES};
      f.physical.vk.dispatch_table.GetPhysicalDeviceExternalFenceProperties(physical, &info, &props);
      assert(props.externalFenceFeatures == (VK_EXTERNAL_FENCE_FEATURE_EXPORTABLE_BIT | VK_EXTERNAL_FENCE_FEATURE_IMPORTABLE_BIT));
      assert(props.compatibleHandleTypes & info.handleType);
   }
   runtime_finish(&f);
   runtime_init(&f, false);
   assert(!vk_device_get_proc_addr(&f.device->vk, "vkImportSemaphoreFdKHR"));
   assert(!vk_device_get_proc_addr(&f.device->vk, "vkGetFenceFdKHR"));
   runtime_finish(&f);
   puts("PASS production extension enumeration, enabled/disabled dispatch, external handle properties");
}
static void failure_and_replacement(bool semaphore, bool opaque)
{
   unsigned before = open_fds();
   struct runtime_fixture f; VkDevice dev = init_external(&f);
   VkSemaphore sa = external_sem(&f, false), sb = external_sem(&f, false);
   VkFence fa = external_fence(&f), fb = external_fence(&f);
   uint32_t ha = semaphore ? runtime_sem_handle(sa) : fence_handle(fa);
   uint32_t hb = semaphore ? runtime_sem_handle(sb) : fence_handle(fb);
   publish(ha, 0, true);
   int fd = -42;
   export_error = EMFILE;
   VkResult r = semaphore ? sem_export(&f, sa, opaque, &fd) : fence_export(&f, fa, opaque, &fd);
   assert(r != VK_SUCCESS && fd == -42 && !exports);
   export_error = 0;
   assert((semaphore ? sem_export(&f, sa, opaque, &fd) : fence_export(&f, fa, opaque, &fd)) == VK_SUCCESS);
   for (unsigned fail = 0; fail < 2; fail++) {
      if (fail) import_error = EINVAL; else provider_create_error = ENOMEM;
      r = semaphore ? sem_import(&f, sb, opaque, true, fd) : fence_import(&f, fb, opaque, true, fd);
      assert(r != VK_SUCCESS); live_fd(fd);
      assert((semaphore ? runtime_sem_handle(sb) : fence_handle(fb)) == hb);
      provider_create_error = import_error = 0;
   }
   assert((semaphore ? sem_import(&f, sb, opaque, true, fd) : fence_import(&f, fb, opaque, true, fd)) == VK_SUCCESS);
   closed_fd(fd);
   uint32_t old_temp = semaphore ? runtime_sem_handle(sb) : fence_handle(fb);
   /* Re-exporting the temporary payload restores the permanent one. */
   assert((semaphore ? sem_export(&f, sb, opaque, &fd) : fence_export(&f, fb, opaque, &fd)) == VK_SUCCESS);
   assert((semaphore ? runtime_sem_handle(sb) : fence_handle(fb)) == hb);
   assert(!syncs[old_temp].alive); live_fd(fd);
   assert((semaphore ? sem_import(&f, sb, opaque, true, fd) : fence_import(&f, fb, opaque, true, fd)) == VK_SUCCESS);
   closed_fd(fd);
   old_temp = semaphore ? runtime_sem_handle(sb) : fence_handle(fb);
   /* Successful replacement closes the old temporary payload; -1 is signaled. */
   assert((semaphore ? sem_import(&f, sb, false, true, -1) : fence_import(&f, fb, false, true, -1)) == VK_SUCCESS);
   assert(!syncs[old_temp].alive);
   if (!semaphore) assert(loonggpu_GetFenceStatus(dev, fb) == VK_SUCCESS);
   loonggpu_DestroySemaphore(dev, sa, NULL); loonggpu_DestroySemaphore(dev, sb, NULL);
   loonggpu_DestroyFence(dev, fa, NULL); loonggpu_DestroyFence(dev, fb, NULL);
   runtime_finish(&f); assert(open_fds() == before);
   printf("PASS %s %s: export/create/import failures, temporary export/replacement and cleanup\n",
          semaphore ? "semaphore" : "fence", opaque ? "opaque" : "sync-file");
}
struct export_thread {
   struct runtime_fixture *f; bool semaphore; VkSemaphore sem; VkFence fence; int fd; VkResult result;
};
static void *export_main(void *data)
{
   struct export_thread *t = data;
   t->result = t->semaphore ? sem_export(t->f, t->sem, false, &t->fd) : fence_export(t->f, t->fence, false, &t->fd);
   return NULL;
}
static void export_publication(bool semaphore, bool lose)
{
   unsigned before = open_fds();
   struct runtime_fixture f; VkDevice dev = init_external(&f);
   VkSemaphore sem = external_sem(&f, false); VkFence fence = external_fence(&f);
   struct export_thread t = {.f = &f, .semaphore = semaphore, .sem = sem, .fence = fence, .fd = -42};
   unsigned entered = pending_waits;
   pthread_t thread; assert(!pthread_create(&thread, NULL, export_main, &t));
   await_counter(&pending_waits, entered + 1);
   pthread_mutex_lock(&model_lock); assert(exports == 0); pthread_mutex_unlock(&model_lock);
   unsigned node = 0;
   if (lose) loonggpu_winsys_set_error(f.core.ws, -EIO);
   else node = publish(semaphore ? runtime_sem_handle(sem) : fence_handle(fence), 0, false);
   struct timespec deadline; assert(!clock_gettime(CLOCK_REALTIME, &deadline)); deadline.tv_sec += 3;
   assert(!pthread_timedjoin_np(thread, NULL, &deadline));
   if (lose) {
      assert(t.result == VK_ERROR_DEVICE_LOST && t.fd == -42 && !exports);
   } else {
      assert(t.result == VK_SUCCESS); live_fd(t.fd);
      assert(fd_payload(t.fd)->payload == node && !nodes[node].complete);
      /* Export waits for publication, not completion.  The FD retains this node. */
      complete(node); close(t.fd);
   }
   loonggpu_DestroySemaphore(dev, sem, NULL); loonggpu_DestroyFence(dev, fence, NULL);
   runtime_finish(&f); assert(open_fds() == before);
   printf("PASS %s export waiting: %s\n", semaphore ? "semaphore" : "fence", lose ? "common loss interrupts" : "published but incomplete snapshot");
}
static void lost_device(bool common)
{
   unsigned before = open_fds();
   struct runtime_fixture f; VkDevice dev = init_external(&f);
   VkSemaphore sem = external_sem(&f, false); VkFence fence = external_fence(&f);
   int fd; assert(sem_export(&f, sem, true, &fd) == VK_SUCCESS);
   unsigned old_exports = exports, old_imports = imports;
   if (common) loonggpu_winsys_set_error(f.core.ws, -EIO);
   else assert(vk_device_set_lost(&f.device->vk, "external-sync fixture loss") == VK_ERROR_DEVICE_LOST);
   assert(sem_import(&f, sem, true, false, fd) == VK_ERROR_DEVICE_LOST); live_fd(fd);
   assert(fence_import(&f, fence, true, false, fd) == VK_ERROR_DEVICE_LOST); live_fd(fd);
   int out = -42;
   assert(sem_export(&f, sem, true, &out) == VK_ERROR_DEVICE_LOST && out == -42);
   assert(fence_export(&f, fence, true, &out) == VK_ERROR_DEVICE_LOST && out == -42);
   assert(exports == old_exports && imports == old_imports); close(fd);
   loonggpu_DestroySemaphore(dev, sem, NULL); loonggpu_DestroyFence(dev, fence, NULL);
   runtime_finish(&f); assert(open_fds() == before);
   printf("PASS %s loss before import/export: no FD or payload ownership changes\n", common ? "common" : "runtime");
}

int main(void)
{
   alarm(35); setbuf(stdout, NULL);
   reset_export_failure(true); reset_export_failure(false);
   opaque_identity(); temporary_and_shared(false); temporary_and_shared(true);
   shared_move(); fence_payloads(); properties_and_dispatch();
   for (unsigned sem = 0; sem < 2; sem++) {
      for (unsigned opaque = 0; opaque < 2; opaque++) failure_and_replacement(sem, opaque);
      export_publication(sem, false); export_publication(sem, true);
   }
   lost_device(false); lost_device(true);
   for (unsigned fail = 0; fail < 3; fail++) shared_move_failure(fail);
   return 0;
}
