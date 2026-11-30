/* SPDX-License-Identifier: MIT */
/* Actual runtime/ICD/common code, with a deterministic DRM fence graph.
 * Handles may move/reset/die without changing already captured fence nodes. */
#define LOONGGPU_TEST_NATIVE_QUEUE
#include "test_loonggpu_compute_submit.c"
#include "../loonggpu_semaphore.c"
#include "../loonggpu_fence.c"
#include "util/u_sync_provider.h"

static pthread_mutex_t model_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t model_changed = PTHREAD_COND_INITIALIZER;
#ifndef LOONGGPU_TEST_MODEL_INPUTS
#define LOONGGPU_TEST_MODEL_INPUTS 64
#endif
struct model_node { bool complete; int error; unsigned dependencies[LOONGGPU_TEST_MODEL_INPUTS], count; uint32_t done; };
struct model_point { uint32_t handle; uint64_t value; unsigned node; };
static struct model_node nodes[2048];
static struct model_point points[8192];
/* Opaque FD imports alias a syncobj identity, not its current fence.  The
 * identity survives handle destruction while an FD/another handle retains it. */
static uint32_t model_alias[8192];
static uint32_t model_identity(uint32_t handle)
{ return model_alias[handle] ? model_alias[handle] : handle; }
static void model_published(uint32_t object, bool published)
{
   pthread_mutex_lock(&sync_lock);
   for (uint32_t h = 1001; h <= next_sync; h++)
      if (syncs[h].alive && model_identity(h) == object)
         syncs[h].published = published;
   pthread_mutex_unlock(&sync_lock);
}
static unsigned node_count, point_count, model_execs, pending_waits, complete_waits;
static unsigned model_fail_exec, model_accepted;
/* Errno the modeled EXEC admission fails with; -ENOMEM by default so the
 * existing OOM cases keep their meaning. */
static int model_fail_exec_error = -ENOMEM;
static bool hold_completion;
static int provider_create_error, provider_signal_error, provider_reset_error, provider_query_error;
static pthread_t last_exec_thread;
static int model_error(int e) { errno = e; return -e; }
static unsigned model_lookup(uint32_t handle, uint64_t value)
{
   handle = model_identity(handle);
   unsigned found = 0; uint64_t selected = UINT64_MAX;
   for (unsigned i = 0; i < point_count; i++) {
      if (points[i].handle != handle) continue;
      if (!value) found = points[i].node;
      else if (points[i].value >= value && points[i].value <= selected) {
         selected = points[i].value; found = points[i].node;
      }
   }
   return found;
}
static void model_set(uint32_t handle, uint64_t value, unsigned node)
{
   handle = model_identity(handle);
   assert(point_count < ARRAY_SIZE(points));
   if (!value)
      for (unsigned i = 0; i < point_count; i++)
         if (points[i].handle == handle) points[i].handle = 0;
   points[point_count++] = (struct model_point){handle, value, node};
   model_published(handle, true);
}
static void model_progress(void)
{
   bool progress;
   do {
      progress = false;
      for (unsigned i = 1; i <= node_count; i++) {
         if (nodes[i].complete || !nodes[i].done || hold_completion) continue;
         bool ready = true;
         for (unsigned j = 0; j < nodes[i].count; j++)
            ready &= nodes[nodes[i].dependencies[j]].complete;
         if (!ready) continue;
         nodes[i].complete = true; progress = true;
         /* Managed exact completion remains distinct from application points. */
         signal_job(nodes[i].done, 1, 0);
      }
   } while (progress);
   pthread_cond_broadcast(&model_changed);
}
static int provider_create(struct util_sync_provider *p, uint32_t flags, uint32_t *h)
{
   (void)p;
   if (provider_create_error) return model_error(provider_create_error);
   int ret = loonggpu_drm_syncobj_create(-1, h);
   if (ret) return model_error(-ret);
   if (flags & DRM_SYNCOBJ_CREATE_SIGNALED) {
      pthread_mutex_lock(&model_lock);
      assert(++node_count < ARRAY_SIZE(nodes)); nodes[node_count].complete = true;
      model_set(*h, 0, node_count);
      pthread_mutex_unlock(&model_lock);
   }
   return 0;
}
static int provider_destroy(struct util_sync_provider *p, uint32_t h)
{
   (void)p;
   return loonggpu_drm_syncobj_destroy(-1, h);
}
static int provider_reset(struct util_sync_provider *p, const uint32_t *h, uint32_t count)
{
   (void)p;
   if (provider_reset_error) return model_error(provider_reset_error);
   pthread_mutex_lock(&model_lock);
   for (unsigned j = 0; j < count; j++) {
      for (unsigned i = 0; i < point_count; i++)
         if (points[i].handle == model_identity(h[j])) points[i].handle = 0;
      model_published(model_identity(h[j]), false);
   }
   pthread_mutex_unlock(&model_lock); return 0;
}
static int provider_timeline_signal(struct util_sync_provider *p, const uint32_t *h,
                                    uint64_t *values, uint32_t count)
{
   (void)p;
   if (provider_signal_error) return model_error(provider_signal_error);
   pthread_mutex_lock(&model_lock);
   assert(++node_count < ARRAY_SIZE(nodes)); nodes[node_count].complete = true;
   for (unsigned j = 0; j < count; j++) model_set(h[j], values ? values[j] : 0, node_count);
   model_progress(); pthread_mutex_unlock(&model_lock); return 0;
}
static int provider_signal(struct util_sync_provider *p, const uint32_t *h, uint32_t count)
{ return provider_timeline_signal(p, h, NULL, count); }
static int provider_timeline_wait(struct util_sync_provider *p, uint32_t *h, uint64_t *values,
                                  unsigned count, int64_t deadline, unsigned flags, uint32_t *first)
{
   (void)p;
   pthread_mutex_lock(&model_lock);
   bool available = flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE;
   if (available) pending_waits++; else complete_waits++;
   pthread_cond_broadcast(&model_changed);
   for (;;) {
      unsigned ready = 0;
      for (unsigned i = 0; i < count; i++) {
         unsigned node = model_lookup(h[i], values ? values[i] : 0);
         if (node && (available || nodes[node].complete)) {
            /* The status ioctl observes the same completed binary payload
             * as the provider wait, including through an imported alias. */
            if (!available && !values) {
               pthread_mutex_lock(&sync_lock);
               syncs[h[i]].payload = nodes[node].error ? nodes[node].error : 1;
               pthread_mutex_unlock(&sync_lock);
            }
            if (!ready && first) *first = i;
            ready++;
         }
      }
      if ((flags & DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL) ? ready == count : ready > 0) {
         pthread_mutex_unlock(&model_lock); return 0;
      }
      int64_t now = os_time_get_nano();
      if (now >= deadline) { pthread_mutex_unlock(&model_lock); return model_error(ETIME); }
      struct timespec realtime;
      assert(!clock_gettime(CLOCK_REALTIME, &realtime));
      uint64_t ns = (uint64_t)realtime.tv_nsec + MIN2((uint64_t)(deadline - now), UINT64_C(100000000));
      realtime.tv_sec += ns / 1000000000; realtime.tv_nsec = ns % 1000000000;
      int ret = pthread_cond_timedwait(&model_changed, &model_lock, &realtime);
      assert(!ret || ret == ETIMEDOUT);
   }
}
static int provider_wait(struct util_sync_provider *p, uint32_t *h, unsigned count,
                         int64_t deadline, unsigned flags, uint32_t *first)
{ return provider_timeline_wait(p, h, NULL, count, deadline, flags, first); }
static int provider_query(struct util_sync_provider *p, uint32_t *h, uint64_t *values,
                          uint32_t count, uint32_t flags)
{
   (void)p; (void)flags;
   pthread_mutex_lock(&model_lock);
   for (unsigned j = 0; j < count; j++) {
      values[j] = 0;
      for (unsigned i = 0; i < point_count; i++)
         if (points[i].handle == model_identity(h[j]) && nodes[points[i].node].complete)
            values[j] = MAX2(values[j], points[i].value);
   }
   pthread_mutex_unlock(&model_lock);
   return provider_query_error ? model_error(provider_query_error) : 0;
}
static void provider_finish(struct util_sync_provider *p) { (void)p; }
static struct util_sync_provider provider = {
   .create = provider_create, .destroy = provider_destroy, .reset = provider_reset,
   .signal = provider_signal, .timeline_signal = provider_timeline_signal,
   .wait = provider_wait, .timeline_wait = provider_timeline_wait, .query = provider_query,
   .finalize = provider_finish,
};
static void model_capture(uint32_t queue, uint32_t ibs)
{
   (void)queue; (void)ibs;
   pthread_mutex_lock(&model_lock);
   last_exec_thread = pthread_self();
   if (++model_execs == model_fail_exec) admission_error = model_fail_exec_error;
   pthread_cond_broadcast(&model_changed);
   pthread_mutex_unlock(&model_lock);
}
static void model_accept(void)
{
   pthread_mutex_lock(&model_lock);
   assert(++node_count < ARRAY_SIZE(nodes));
   struct model_node *n = &nodes[node_count];
   assert(exec_input_count <= ARRAY_SIZE(n->dependencies));
   for (unsigned i = 0; i < exec_input_count; i++) {
      unsigned dep = model_lookup(captured_exec_inputs[i].handle, captured_exec_inputs[i].point);
      assert(dep); n->dependencies[n->count++] = dep;
   }
   n->done = captured_exec_outputs[exec_output_count - 1].handle;
   for (unsigned i = 0; i < exec_output_count; i++)
      model_set(captured_exec_outputs[i].handle, captured_exec_outputs[i].point, node_count);
   model_accepted++; model_progress(); pthread_mutex_unlock(&model_lock);
}
struct runtime_fixture {
   struct loonggpu_instance instance;
   struct loonggpu_physical_device physical;
   struct loonggpu_device *device;
   struct loonggpu_vk_device core;
   struct loonggpu_queue queues[2];
   bool queues_finished;
};
static void runtime_init_extensions(struct runtime_fixture *f, bool threaded,
                                    const char *const *extensions, uint32_t count)
{
   memset(f, 0, sizeof(*f));
   memset(nodes, 0, sizeof(nodes)); memset(points, 0, sizeof(points));
   memset(model_alias, 0, sizeof(model_alias));
   node_count = point_count = model_execs = pending_waits = complete_waits = model_fail_exec = model_accepted = 0;
   model_fail_exec_error = -ENOMEM;
   hold_completion = false; admission_error = 0;
   provider_create_error = provider_signal_error = provider_reset_error = provider_query_error = 0;
   VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
   struct vk_instance_extension_table exts = {0}; struct vk_instance_dispatch_table idisp = {0};
   assert(vk_instance_init(&f->instance.vk, &exts, &idisp, &ici, vk_default_allocator()) == VK_SUCCESS);
   (void)vk_instance_to_handle(&f->instance.vk);
   struct vk_physical_device_dispatch_table pdisp = {0};
   assert(vk_physical_device_init(&f->physical.vk, &f->instance.vk, &loonggpu_device_extensions, NULL, NULL, &pdisp) == VK_SUCCESS);
   assert(loonggpu_init_sync_types(&f->physical, &provider) == VK_SUCCESS);
   f->device = calloc(1, sizeof(*f->device)); assert(f->device);
   struct vk_device_dispatch_table dispatch;
   vk_device_dispatch_table_from_entrypoints(&dispatch, &loonggpu_device_entrypoints, true);
   VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .enabledExtensionCount = count, .ppEnabledExtensionNames = extensions};
   assert(vk_device_init(&f->device->vk, &f->physical.vk, &dispatch, &dci, NULL) == VK_SUCCESS);
   f->device->vk.sync = &provider;
   f->device->vk.check_status = loonggpu_device_check_status;
   f->device->vk.command_buffer_ops = &loonggpu_cmd_buffer_ops;
   assert(f->device->vk.timeline_mode == VK_DEVICE_TIMELINE_MODE_ASSISTED);
   f->core.ws = make_submit_ws(); f->core.gfx_queue = 1; f->core.compute_queue = 2;
   f->core.ws->info.features |= DRM_LOONGGPU_FEATURE_LARGE_SYNC_INPUTS;
   assert(!pthread_mutex_init(&f->core.submit_lock, NULL));
   f->device->core = &f->core;
   vk_device_enable_threaded_submit(&f->device->vk);
   VkDeviceQueueCreateInfo qci = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 2};
   if (threaded) {
      f->device->queues = f->queues;
      VkDeviceCreateInfo queues = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci};
      assert(loonggpu_create_queues(f->device, &queues) == VK_SUCCESS);
      assert(f->device->queue_count == 2);
      for (unsigned i = 0; i < 2; i++) {
         assert(f->queues[i].vk.driver_submit == loonggpu_queue_submit);
         assert(f->queues[i].vk.submit.mode == VK_QUEUE_SUBMIT_MODE_THREADED);
      }
   } else {
      for (unsigned i = 0; i < 2; i++) {
         assert(vk_queue_init(&f->queues[i].vk, &f->device->vk, &qci, i) == VK_SUCCESS);
         assert(!loonggpu_winsys_syncobj_create(f->core.ws, &f->queues[i].serial));
         f->queues[i].vk.driver_submit = loonggpu_queue_submit;
      }
   }
   exec_capture_hook = model_capture; exec_accepted_hook = model_accept;
}
static void runtime_init(struct runtime_fixture *f, bool threaded)
{ runtime_init_extensions(f, threaded, NULL, 0); }
static void runtime_finish_queues(struct runtime_fixture *f)
{
   if (!f->queues_finished) {
      for (unsigned i = 0; i < 2; i++) {
         vk_queue_finish(&f->queues[i].vk);
         loonggpu_job_destroy(f->queues[i].last_submit);
      }
      f->queues_finished = true;
   }
}
static void runtime_finish(struct runtime_fixture *f)
{
   runtime_finish_queues(f);
   loonggpu_vk_device_wait_all(&f->core);
   assert(!f->core.submissions);
   for (unsigned i = 0; i < 2; i++) loonggpu_winsys_syncobj_destroy(f->core.ws, f->queues[i].serial);
   exec_capture_hook = NULL; exec_accepted_hook = NULL;
   loonggpu_winsys_destroy(f->core.ws); pthread_mutex_destroy(&f->core.submit_lock);
   vk_device_finish(&f->device->vk); free(f->device);
   vk_physical_device_finish(&f->physical.vk); vk_instance_finish(&f->instance.vk);
   for (unsigned i = 1001; i <= next_sync; i++) assert(!syncs[i].alive);
}
static VkSemaphore runtime_sem(struct runtime_fixture *f, bool timeline, uint64_t initial)
{
   VkSemaphoreTypeCreateInfo type = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = timeline ? VK_SEMAPHORE_TYPE_TIMELINE : VK_SEMAPHORE_TYPE_BINARY,
      .initialValue = initial};
   VkSemaphoreCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &type};
   VkSemaphore sem;
   assert(loonggpu_CreateSemaphore(loonggpu_device_to_handle(f->device), &ci, NULL, &sem) == VK_SUCCESS);
   return sem;
}
static uint32_t runtime_sem_handle(VkSemaphore sem)
{ return vk_sync_as_drm_syncobj(vk_semaphore_get_active_sync(vk_semaphore_from_handle(sem)))->syncobj; }
static VkFence runtime_fence(struct runtime_fixture *f)
{
   VkFenceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence;
   assert(loonggpu_CreateFence(loonggpu_device_to_handle(f->device), &ci, NULL, &fence) == VK_SUCCESS);
   return fence;
}
static void await_counter(unsigned *counter, unsigned target)
{
   struct timespec deadline; assert(!clock_gettime(CLOCK_REALTIME, &deadline)); deadline.tv_sec += 3;
   pthread_mutex_lock(&model_lock);
   while (*counter < target) assert(!pthread_cond_timedwait(&model_changed, &model_lock, &deadline));
   pthread_mutex_unlock(&model_lock);
}
