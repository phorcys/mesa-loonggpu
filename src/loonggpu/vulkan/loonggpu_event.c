/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Queue workers and host entrypoints share event state. GPU completion is
 * waited by the queue before changing/consuming state; the event itself owns
 * no BO, VA or submission lifetime.
 */
#include <time.h>

#include "loonggpu_private.h"
#include "loonggpu_entrypoints.h"
#include "vk_alloc.h"

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateEvent(VkDevice _device, const VkEventCreateInfo *pCreateInfo,
                     const VkAllocationCallbacks *pAllocator, VkEvent *pEvent)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   if (pCreateInfo->flags & ~VK_EVENT_CREATE_DEVICE_ONLY_BIT)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   struct loonggpu_event *event =
      vk_zalloc2(&device->vk.alloc, pAllocator, sizeof(*event), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!event)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (pthread_mutex_init(&event->mutex, NULL))
      goto fail_alloc;
   pthread_condattr_t attr;
   if (pthread_condattr_init(&attr))
      goto fail_mutex;
   int error = pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
   if (!error)
      error = pthread_cond_init(&event->changed, &attr);
   pthread_condattr_destroy(&attr);
   if (error)
      goto fail_mutex;

   vk_object_base_init(&device->vk, &event->base, VK_OBJECT_TYPE_EVENT);
   *pEvent = loonggpu_event_to_handle(event);
   return VK_SUCCESS;

fail_mutex:
   pthread_mutex_destroy(&event->mutex);
fail_alloc:
   vk_free2(&device->vk.alloc, pAllocator, event);
   return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyEvent(VkDevice _device, VkEvent _event,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_event, event, _event);
   if (!event)
      return;
   pthread_cond_destroy(&event->changed);
   pthread_mutex_destroy(&event->mutex);
   vk_object_base_finish(&event->base);
   vk_free2(&device->vk.alloc, pAllocator, event);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetEventStatus(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_event, event, _event);
   VkResult result = vk_device_check_status(&device->vk);
   if (result != VK_SUCCESS)
      return result;
   pthread_mutex_lock(&event->mutex);
   result = event->signaled ? VK_EVENT_SET : VK_EVENT_RESET;
   pthread_mutex_unlock(&event->mutex);
   return result;
}

VkResult
loonggpu_event_write(struct vk_device *device, struct loonggpu_event *event,
                     bool signaled)
{
   VkResult result = vk_device_check_status(device);
   if (result != VK_SUCCESS)
      return result;
   pthread_mutex_lock(&event->mutex);
   event->signaled = signaled;
   pthread_cond_broadcast(&event->changed);
   pthread_mutex_unlock(&event->mutex);
   return VK_SUCCESS;
}

VkResult
loonggpu_event_wait(struct vk_device *device, struct loonggpu_event *event)
{
   /* No device/common lock is held across this wait. A monotonic bounded
    * interval allows a lost device to drain its worker even without a signal.
    * This bounds the polling interval, not OS scheduling or exporter latency. */
   for (;;) {
      VkResult result = vk_device_check_status(device);
      if (result != VK_SUCCESS)
         return result;
      struct timespec deadline;
      if (clock_gettime(CLOCK_MONOTONIC, &deadline))
         return vk_device_set_lost(device, "event clock failed");
      deadline.tv_nsec += 100000000;
      if (deadline.tv_nsec >= 1000000000) {
         deadline.tv_sec++;
         deadline.tv_nsec -= 1000000000;
      }
      pthread_mutex_lock(&event->mutex);
      if (event->signaled) {
         pthread_mutex_unlock(&event->mutex);
         return vk_device_check_status(device);
      }
      int error = pthread_cond_timedwait(&event->changed, &event->mutex, &deadline);
      pthread_mutex_unlock(&event->mutex);
      if (error && error != ETIMEDOUT)
         return vk_device_set_lost(device, "event wait failed: %d", error);
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_SetEvent(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_event, event, _event);
   return loonggpu_event_write(&device->vk, event, true);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_ResetEvent(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_event, event, _event);
   return loonggpu_event_write(&device->vk, event, false);
}
