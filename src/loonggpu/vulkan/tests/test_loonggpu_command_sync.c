/* SPDX-License-Identifier: MIT */
/* Actual command recorder, Mesa normalization, runtime worker and events.
 * DRM completion/exporter bytes are modeled; no GPU cache semantics claimed. */
#define LOONGGPU_TEST_COMMAND_SYNC
#include "test_loonggpu_command_storage.c"

static atomic_uint event_wait_calls;
static atomic_int event_wait_error;
static pthread_cond_t *watched_events[2];
static atomic_uint event_wait_mask;
static int sync_event_cond_wait(pthread_cond_t *cond, pthread_mutex_t *mutex,
                                const struct timespec *deadline)
{
   struct timespec now;
   assert(!clock_gettime(CLOCK_MONOTONIC, &now));
   int64_t delta = (deadline->tv_sec - now.tv_sec) * INT64_C(1000000000) +
                   deadline->tv_nsec - now.tv_nsec;
   assert(delta <= 100000000 && delta > -1000000000);
   atomic_fetch_add(&event_wait_calls, 1);
   for (unsigned i=0;i<2;i++) if (cond==watched_events[i])
      atomic_fetch_or(&event_wait_mask,1u<<i);
   int error = atomic_exchange(&event_wait_error, 0);
   if (error) return error;
   return pthread_cond_timedwait(cond, mutex, deadline);
}
static unsigned event_init_failure;
static int sync_event_mutex_init(pthread_mutex_t *mutex, const pthread_mutexattr_t *attr)
{ return event_init_failure==1 ? ENOMEM : pthread_mutex_init(mutex,attr); }
static int sync_event_attr_init(pthread_condattr_t *attr)
{ return event_init_failure==2 ? ENOMEM : pthread_condattr_init(attr); }
static int sync_event_attr_clock(pthread_condattr_t *attr, clockid_t clock)
{ return event_init_failure==3 ? ENOMEM : pthread_condattr_setclock(attr,clock); }
static int sync_event_cond_init(pthread_cond_t *cond, const pthread_condattr_t *attr)
{ return event_init_failure==4 ? ENOMEM : pthread_cond_init(cond,attr); }
#define pthread_mutex_init sync_event_mutex_init
#define pthread_condattr_init sync_event_attr_init
#define pthread_condattr_setclock sync_event_attr_clock
#define pthread_cond_init sync_event_cond_init
#define pthread_cond_timedwait sync_event_cond_wait
#include "../loonggpu_event.c"
#undef pthread_cond_timedwait
#undef pthread_mutex_init
#undef pthread_condattr_init
#undef pthread_condattr_setclock
#undef pthread_cond_init

static const VkDependencyInfo empty_dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
static VkEvent sync_event(struct draw_fixture *d)
{
   VkEventCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
   VkEvent event;
   assert(loonggpu_CreateEvent(d->dev, &ci, NULL, &event) == VK_SUCCESS);
   assert(loonggpu_GetEventStatus(d->dev, event) == VK_EVENT_RESET);
   return event;
}
static void await_event_wait(unsigned count)
{
   for (unsigned i = 0; i < 3000 && event_wait_calls < count; i++) usleep(1000);
   assert(event_wait_calls >= count);
}
static void sync_finish_fence(struct draw_fixture *d, VkFence fence)
{
   assert(loonggpu_WaitForFences(d->dev, 1, &fence, true, 3000000000) == VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(d->dev) == VK_SUCCESS);
   loonggpu_DestroyFence(d->dev, fence, NULL);
}
static void normalized_dependencies(void)
{
   unsigned before = fd_count(); struct dispatch_fixture f; dispatch_init(&f);
   struct draw_fixture *d = &f.base.draw;
   struct loonggpu_cmd_buffer *cmd = loonggpu_cmd_buffer_from_handle(d->cmd);
   assert(d->runtime.device->vk.dispatch_table.CmdPipelineBarrier2 == loonggpu_CmdPipelineBarrier2);
   assert(d->runtime.device->vk.dispatch_table.CmdWaitEvents2 == loonggpu_CmdWaitEvents2);
   VkEvent event = sync_event(d);
   VkMemoryBarrier2 m = {.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask=VK_PIPELINE_STAGE_2_COPY_BIT, .srcAccessMask=VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask=VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT, .dstAccessMask=VK_ACCESS_2_INDEX_READ_BIT};
   VkBufferMemoryBarrier2 b = {.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask=VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask=VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask=VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT, .dstAccessMask=VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT,
      .srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,
      .buffer=d->args,.offset=64,.size=128};
   VkImageMemoryBarrier2 im = {.sType=VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask=VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,.srcAccessMask=VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask=VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,.dstAccessMask=VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,
      .oldLayout=VK_IMAGE_LAYOUT_UNDEFINED,.newLayout=VK_IMAGE_LAYOUT_GENERAL,.image=d->image,
      .subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1}};
   VkDependencyInfo dep = {.sType=VK_STRUCTURE_TYPE_DEPENDENCY_INFO,.dependencyFlags=VK_DEPENDENCY_BY_REGION_BIT,
      .memoryBarrierCount=1,.pMemoryBarriers=&m,.bufferMemoryBarrierCount=1,.pBufferMemoryBarriers=&b,
      .imageMemoryBarrierCount=1,.pImageMemoryBarriers=&im};
   loonggpu_CmdSetEvent2(d->cmd,event,&dep);
   assert(loonggpu_GetEventStatus(d->dev,event)==VK_EVENT_RESET);
   loonggpu_CmdWaitEvents2(d->cmd,1,&event,&dep);
   assert(cmd->commands_tail->kind==LOONGGPU_RECORDED_WAIT_EVENT);
   loonggpu_CmdPipelineBarrier2(d->cmd,&dep);
   for (struct loonggpu_recorded_command *n=cmd->commands;n;n=n->next) {
      assert(n->barrier_count==3 && n->dependency_flags==VK_DEPENDENCY_BY_REGION_BIT);
      assert(!memcmp(&n->barriers[0].memory,&m,sizeof(m)));
      assert(!memcmp(&n->barriers[1].buffer,&b,sizeof(b)));
      assert(!memcmp(&n->barriers[2].image,&im,sizeof(im)));
   }
   m.srcStageMask=0; b.offset=4096; im.newLayout=VK_IMAGE_LAYOUT_UNDEFINED;
   assert(cmd->commands->barriers[0].memory.srcStageMask==VK_PIPELINE_STAGE_2_COPY_BIT);
   assert(cmd->commands->barriers[1].buffer.offset==64);
   assert(cmd->commands->barriers[2].image.newLayout==VK_IMAGE_LAYOUT_GENERAL);
   loonggpu_CmdPipelineBarrier(d->cmd,VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
      VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,0,0,NULL,0,NULL,0,NULL);
   struct loonggpu_recorded_command *n=cmd->commands_tail;
   assert(n->kind==LOONGGPU_RECORDED_BARRIER && n->barrier_count==1);
   assert(n->barriers[0].memory.srcStageMask==VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT &&
          n->barriers[0].memory.dstStageMask==VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
   assert(!n->barriers[0].memory.srcAccessMask && !n->barriers[0].memory.dstAccessMask);
   loonggpu_CmdWaitEvents(d->cmd,0,NULL,0,0,0,NULL,0,NULL,0,NULL);
   assert(cmd->commands_tail==n);
   loonggpu_CmdResetEvent(d->cmd,event,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
   assert(cmd->commands_tail->kind==LOONGGPU_RECORDED_RESET_EVENT &&
          cmd->commands_tail->reset_stage_mask==VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
   assert(loonggpu_EndCommandBuffer(d->cmd)==VK_SUCCESS);
   storage_submit(d);
   assert(loonggpu_GetEventStatus(d->dev,event)==VK_EVENT_RESET);
   loonggpu_DestroyEvent(d->dev,event,NULL);
   dispatch_finish(&f,before);
   puts("PASS normalized dependencies: core 64-bit scopes/ranges/flags retained, immutable caller data, set/wait dependency kinds, runtime legacy conversion and zero-event no-op");
}
static void execution_barrier(void)
{
   unsigned before=fd_count(); struct dispatch_fixture f; dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;
   storage_draws(d,d->cmd,1,0);
   loonggpu_CmdPipelineBarrier(d->cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,0,NULL,0,NULL,0,NULL);
   storage_draws(d,d->cmd,1,1);
   assert(loonggpu_EndCommandBuffer(d->cmd)==VK_SUCCESS);
   pthread_mutex_lock(&model_lock);hold_completion=true;pthread_mutex_unlock(&model_lock);
   batches=0;exec_capture_hook=storage_capture;
   unsigned waits=complete_waits; VkFence fence=draw_submit(d,VK_NULL_HANDLE);
   await_counter(&model_accepted,1); await_counter(&complete_waits,waits+1);
   pthread_mutex_lock(&model_lock);
   assert(model_accepted==1 && batches==1 && storage_batch_counts[0]==1 && built_count==1);
   hold_completion=false;model_progress();pthread_mutex_unlock(&model_lock);
   sync_finish_fence(d,fence);
   assert(batches==2 && storage_batch_counts[1]==1 && built_count==2);
   dispatch_finish(&f,before);
   puts("PASS execution barrier: distinct GPU batches, prior completion required before later draw admission");
}
static void host_waits(bool legacy)
{
   unsigned before=fd_count();struct dispatch_fixture f;dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;
   VkEvent events[]={sync_event(d),sync_event(d)};
   VkDependencyInfo deps[]={empty_dep,empty_dep};
   for (unsigned i=0;i<2;i++) watched_events[i]=&loonggpu_event_from_handle(events[i])->changed;
   if (legacy) loonggpu_CmdWaitEvents(d->cmd,2,events,VK_PIPELINE_STAGE_HOST_BIT,
      VK_PIPELINE_STAGE_TRANSFER_BIT,0,NULL,0,NULL,0,NULL);
   else loonggpu_CmdWaitEvents2(d->cmd,2,events,deps);
   uint32_t word=0x1844abcd;
   loonggpu_CmdUpdateBuffer(d->cmd,d->args,64,4,&word);
   assert(loonggpu_EndCommandBuffer(d->cmd)==VK_SUCCESS);
   expected_access[0]=DMA_BUF_SYNC_RW;
   for (unsigned repeat=0;repeat<2;repeat++) {
      memset(device_bytes[0],0xa5,4096); unsigned old_starts=starts;
      event_wait_calls=event_wait_mask=0; VkFence fence=draw_submit(d,VK_NULL_HANDLE);
      await_event_wait(1);
      assert(!memcmp(device_bytes[0]+64,"\xa5\xa5\xa5\xa5",4) && starts==old_starts);
      assert(loonggpu_SetEvent(d->dev,events[repeat?0:1])==VK_SUCCESS);
      if (repeat) {
         for (unsigned i=0;i<3000 && !(event_wait_mask&2);i++) usleep(1000);
         assert(event_wait_mask&2);
      }
      assert(loonggpu_GetFenceStatus(d->dev,fence)==VK_NOT_READY);
      assert(loonggpu_SetEvent(d->dev,events[repeat?1:0])==VK_SUCCESS);
      sync_finish_fence(d,fence);
      for (unsigned byte=0;byte<4096;byte+=4)
         assert(read32(device_bytes[0]+byte)==(byte==64?word:0xa5a5a5a5));
      for (unsigned i=0;i<2;i++) assert(loonggpu_ResetEvent(d->dev,events[i])==VK_SUCCESS);
   }
   for (unsigned i=0;i<2;i++) { watched_events[i]=NULL; loonggpu_DestroyEvent(d->dev,events[i],NULL); }
   dispatch_finish(&f,before);
   printf("PASS %s host event waits: every event required, host signal wakes worker, no early transfer, reset and repeat execution, full canaries\n",legacy?"legacy":"sync2");
}
static void device_event_order(void)
{
   unsigned before=fd_count();struct dispatch_fixture f;dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;
   VkEvent event=sync_event(d),gate=sync_event(d);
   storage_draws(d,d->cmd,1,0);
   loonggpu_CmdSetEvent(d->cmd,event,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
   loonggpu_CmdWaitEvents2(d->cmd,1,&gate,&empty_dep);
   loonggpu_CmdResetEvent2(d->cmd,event,VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
   loonggpu_CmdFillBuffer(d->cmd,d->args,64,4,0x9812abcd);
   assert(loonggpu_EndCommandBuffer(d->cmd)==VK_SUCCESS);
   pthread_mutex_lock(&model_lock);hold_completion=true;pthread_mutex_unlock(&model_lock);
   event_wait_calls=0;expected_access[0]=DMA_BUF_SYNC_RW;
   unsigned waits=complete_waits;VkFence fence=draw_submit(d,VK_NULL_HANDLE);
   await_counter(&model_accepted,1);await_counter(&complete_waits,waits+1);
   assert(loonggpu_GetEventStatus(d->dev,event)==VK_EVENT_RESET && !event_wait_calls);
   pthread_mutex_lock(&model_lock);hold_completion=false;model_progress();pthread_mutex_unlock(&model_lock);
   await_event_wait(1);
   assert(loonggpu_GetEventStatus(d->dev,event)==VK_EVENT_SET && !starts);
   assert(loonggpu_SetEvent(d->dev,gate)==VK_SUCCESS);
   sync_finish_fence(d,fence);
   assert(loonggpu_GetEventStatus(d->dev,event)==VK_EVENT_RESET && read32(device_bytes[0]+64)==0x9812abcd);
   loonggpu_DestroyEvent(d->dev,event,NULL);loonggpu_DestroyEvent(d->dev,gate,NULL);
   dispatch_finish(&f,before);
   puts("PASS queued set/reset: source GPU completes before host observes set; later wait blocks reset and transfer");
}
static void wait_failure(bool error)
{
   unsigned before=fd_count();struct dispatch_fixture f;dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;VkEvent event=sync_event(d);
   loonggpu_CmdWaitEvents2(d->cmd,1,&event,&empty_dep);
   loonggpu_CmdFillBuffer(d->cmd,d->args,64,4,123);
   assert(loonggpu_EndCommandBuffer(d->cmd)==VK_SUCCESS);
   event_wait_calls=0;event_wait_error=error?EINVAL:0;
   VkFence fence=draw_submit(d,VK_NULL_HANDLE);await_event_wait(1);
   if (!error) vk_device_set_lost(&d->runtime.device->vk,"event fixture loss");
   assert(loonggpu_WaitForFences(d->dev,1,&fence,true,3000000000)==VK_ERROR_DEVICE_LOST);
   assert(loonggpu_DeviceWaitIdle(d->dev)==VK_ERROR_DEVICE_LOST);
   runtime_finish_queues(&d->runtime);
   assert(!starts && !model_accepted);
   assert(loonggpu_GetEventStatus(d->dev,event)==VK_ERROR_DEVICE_LOST);
   assert(loonggpu_SetEvent(d->dev,event)==VK_ERROR_DEVICE_LOST);
   assert(loonggpu_ResetEvent(d->dev,event)==VK_ERROR_DEVICE_LOST);
   loonggpu_DestroyFence(d->dev,fence,NULL);loonggpu_DestroyEvent(d->dev,event,NULL);
   dispatch_finish(&f,before);
   printf("PASS event wait %s: lost queue drains, no trailing work/signals, host APIs observe loss\n",error?"failure":"device loss");
}
static void dependency_ownership(void)
{
   unsigned before=fd_count();struct dispatch_fixture f;dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;VkCommandBuffer child=storage_secondary(d);
   struct loonggpu_cmd_buffer *p=loonggpu_cmd_buffer_from_handle(d->cmd),*c=loonggpu_cmd_buffer_from_handle(child);
   struct storage_allocator a={.lock=PTHREAD_MUTEX_INITIALIZER,.parent=p->vk.pool->alloc};
   p->vk.pool->alloc=storage_callbacks(&a);
   VkMemoryBarrier2 barriers[40];
   for (unsigned i=0;i<40;i++) barriers[i]=(VkMemoryBarrier2){.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask=VK_PIPELINE_STAGE_2_COPY_BIT,.dstStageMask=VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask=VK_ACCESS_2_TRANSFER_WRITE_BIT,.dstAccessMask=VK_ACCESS_2_SHADER_STORAGE_READ_BIT};
   VkDependencyInfo dep={.sType=VK_STRUCTURE_TYPE_DEPENDENCY_INFO,.memoryBarrierCount=40,.pMemoryBarriers=barriers};
   storage_begin(d,child,true);
   loonggpu_CmdFillBuffer(child,d->args,64,4,17);
   loonggpu_CmdPipelineBarrier2(child,&dep);
   assert(loonggpu_EndCommandBuffer(child)==VK_SUCCESS);
   unsigned child_live=a.count;
   for (unsigned fail=1;fail<=2;fail++) {
      storage_begin(d,d->cmd,false);
      loonggpu_CmdFillBuffer(d->cmd,d->args,128,4,19);
      a.fail_at=a.calls+fail;
      if (fail==1) loonggpu_CmdPipelineBarrier2(d->cmd,&dep);
      else {
         /* No transfer allocation is needed; copy one barrier node, then fail
          * the second copy, leaving the successful prefix owned by primary. */
         a.fail_at=a.calls+2;
         VkCommandBuffer twice[]={child,child};loonggpu_CmdExecuteCommands(d->cmd,2,twice);
      }
      a.fail_at=0;
      assert(loonggpu_EndCommandBuffer(d->cmd)==VK_ERROR_OUT_OF_HOST_MEMORY);
      assert(c->commands->barrier_count==40 && c->commands->barriers[39].memory.dstAccessMask==VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
      storage_begin(d,d->cmd,false);assert(a.count==child_live);
   }
   loonggpu_CmdFillBuffer(d->cmd,d->args,128,4,19);
   loonggpu_CmdExecuteCommands(d->cmd,1,&child);
   assert(p->commands!=c->commands && p->commands->transfers_before==2 && c->commands->transfers_before==1);
   assert(p->commands->barrier_count==40);
   for (unsigned i=0;i<40;i++) assert(!memcmp(&p->commands->barriers[i].memory,&barriers[i],sizeof(barriers[i])));
   assert(loonggpu_EndCommandBuffer(d->cmd)==VK_SUCCESS);
   expected_access[0]=DMA_BUF_SYNC_RW;storage_submit(d);
   assert(read32(device_bytes[0]+64)==17 && read32(device_bytes[0]+128)==19);
   assert(d->runtime.device->vk.dispatch_table.ResetCommandBuffer(child,0)==VK_SUCCESS);
   assert(p->commands->barriers[39].memory.srcStageMask==VK_PIPELINE_STAGE_2_COPY_BIT);
   storage_begin(d,d->cmd,false);assert(!a.count);
   /* Count overflow is checked before following any application array. */
   VkDependencyInfo huge={.sType=VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount=UINT32_MAX,.bufferMemoryBarrierCount=1};
   unsigned calls=a.calls;loonggpu_CmdPipelineBarrier2(d->cmd,&huge);
   assert(loonggpu_EndCommandBuffer(d->cmd)==VK_ERROR_OUT_OF_HOST_MEMORY && a.calls==calls);
   p->vk.pool->alloc=a.parent;pthread_mutex_destroy(&a.lock);
   dispatch_finish(&f,before);
   puts("PASS dependency ownership: 40 scopes, secondary deep copy/transfer offsets, caller and child lifetime, append/copy OOM cleanup, count overflow");
}
static void event_allocator_failures(void)
{
   unsigned before=fd_count();struct dispatch_fixture f;dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;
   struct storage_allocator a={.lock=PTHREAD_MUTEX_INITIALIZER,.parent=d->runtime.device->vk.alloc};
   VkAllocationCallbacks alloc=storage_callbacks(&a);
   VkEventCreateInfo ci={.sType=VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
   VkEvent event=(VkEvent)(uintptr_t)0x1234;
   for (unsigned failure=0;failure<=4;failure++) {
      a.fail_at=failure?0:a.calls+1;event_init_failure=failure;
      assert(loonggpu_CreateEvent(d->dev,&ci,&alloc,&event)==VK_ERROR_OUT_OF_HOST_MEMORY);
      assert(event==(VkEvent)(uintptr_t)0x1234 && !a.count);
   }
   a.fail_at=event_init_failure=0;
   ci.flags=0x80000000;
   assert(loonggpu_CreateEvent(d->dev,&ci,&alloc,&event)==VK_ERROR_FEATURE_NOT_PRESENT && !a.count);
   ci.flags=VK_EVENT_CREATE_DEVICE_ONLY_BIT;
   assert(loonggpu_CreateEvent(d->dev,&ci,&alloc,&event)==VK_SUCCESS && a.count==1);
   loonggpu_DestroyEvent(d->dev,event,&alloc);assert(!a.count);
   loonggpu_DestroyEvent(d->dev,VK_NULL_HANDLE,&alloc);
   pthread_mutex_destroy(&a.lock);dispatch_finish(&f,before);
   puts("PASS event allocator/init failures: unchanged output, mutex/attribute/clock/condition rollback, flags and exact callback ownership");
}
static void application_input_before_set(void)
{
   unsigned before=fd_count();struct dispatch_fixture f;dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;VkEvent event=sync_event(d);
   loonggpu_CmdSetEvent2(d->cmd,event,&empty_dep);
   assert(loonggpu_EndCommandBuffer(d->cmd)==VK_SUCCESS);
   VkSemaphore wait=runtime_sem(&d->runtime,true,0);
   pthread_mutex_lock(&model_lock);
   unsigned pending=++node_count;model_set(runtime_sem_handle(wait),9,pending);
   pthread_mutex_unlock(&model_lock);
   unsigned waits=complete_waits;VkFence fence=draw_submit(d,wait);
   await_counter(&complete_waits,waits+1);
   assert(loonggpu_GetEventStatus(d->dev,event)==VK_EVENT_RESET && !model_accepted);
   pthread_mutex_lock(&model_lock);nodes[pending].complete=true;model_progress();pthread_mutex_unlock(&model_lock);
   sync_finish_fence(d,fence);
   assert(loonggpu_GetEventStatus(d->dev,event)==VK_EVENT_SET);
   loonggpu_DestroyEvent(d->dev,event,NULL);loonggpu_DestroySemaphore(d->dev,wait,NULL);
   dispatch_finish(&f,before);
   puts("PASS event application dependency: already-published pending semaphore completes before event signal and output publication");
}
static void shared_host_event(void)
{
   unsigned before=fd_count();struct dispatch_fixture f;dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;VkEvent event=sync_event(d);
   VkCommandBufferAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool=d->pool,.commandBufferCount=1};VkCommandBuffer other;
   assert(d->runtime.device->vk.dispatch_table.AllocateCommandBuffers(d->dev,&ai,&other)==VK_SUCCESS);
   storage_begin(d,other,false);
   loonggpu_CmdWaitEvents2(d->cmd,1,&event,&empty_dep);
   loonggpu_CmdWaitEvents2(other,1,&event,&empty_dep);
   assert(loonggpu_EndCommandBuffer(d->cmd)==VK_SUCCESS && loonggpu_EndCommandBuffer(other)==VK_SUCCESS);
   event_wait_calls=0;VkFence fences[]={draw_submit(d,VK_NULL_HANDLE),runtime_fence(&d->runtime)};
   VkCommandBufferSubmitInfo cb={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,.commandBuffer=other};
   VkSubmitInfo2 info={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO_2,.commandBufferInfoCount=1,.pCommandBufferInfos=&cb};
   assert(d->runtime.device->vk.dispatch_table.QueueSubmit2(loonggpu_queue_to_handle(&d->runtime.queues[1]),1,&info,fences[1])==VK_SUCCESS);
   await_event_wait(2);
   assert(loonggpu_GetFenceStatus(d->dev,fences[0])==VK_NOT_READY && loonggpu_GetFenceStatus(d->dev,fences[1])==VK_NOT_READY);
   assert(loonggpu_SetEvent(d->dev,event)==VK_SUCCESS);
   sync_finish_fence(d,fences[0]);sync_finish_fence(d,fences[1]);
   loonggpu_DestroyEvent(d->dev,event,NULL);dispatch_finish(&f,before);
   puts("PASS shared host event: two queue workers wait independently, host broadcast releases both");
}
#ifndef LOONGGPU_TEST_IMAGE_RUNTIME
int main(void)
{
   alarm(60);setbuf(stdout,NULL);
   normalized_dependencies();execution_barrier();host_waits(false);host_waits(true);
   device_event_order();wait_failure(false);wait_failure(true);dependency_ownership();
   event_allocator_failures();application_input_before_set();shared_host_event();
   return 0;
}

#endif
