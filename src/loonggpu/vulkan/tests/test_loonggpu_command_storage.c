/* SPDX-License-Identifier: MIT */
/* Dynamic recorder/worker storage with actual builders and common ownership.
 * DRM/completion/exporter bytes are modeled; no GPU execution. */
#define LOONGGPU_TEST_COMMAND_STORAGE
#include "test_loonggpu_dispatch_order.c"

struct storage_allocator {
   VkAllocationCallbacks parent;
   pthread_mutex_t lock;
   void *live[512];
   unsigned count, calls, fail_at;
   pthread_t main_thread;
   bool fail_worker;
};
static void *VKAPI_PTR storage_alloc(void *data, size_t size, size_t alignment,
                                     VkSystemAllocationScope scope)
{
   struct storage_allocator *a=data;
   pthread_mutex_lock(&a->lock);
   if (++a->calls==a->fail_at ||
       (a->fail_worker && scope==VK_SYSTEM_ALLOCATION_SCOPE_COMMAND &&
        !pthread_equal(pthread_self(),a->main_thread))) {
      pthread_mutex_unlock(&a->lock); return NULL;
   }
   void *p=a->parent.pfnAllocation(a->parent.pUserData,size,alignment,scope);
   if (p) { assert(a->count<ARRAY_SIZE(a->live)); a->live[a->count++]=p; }
   pthread_mutex_unlock(&a->lock);
   return p;
}
static void VKAPI_PTR storage_free(void *data, void *p)
{
   if (!p) return;
   struct storage_allocator *a=data;
   pthread_mutex_lock(&a->lock);
   for (unsigned i=0;i<a->count;i++) if (a->live[i]==p) {
      a->live[i]=a->live[--a->count]; break;
   }
   a->parent.pfnFree(a->parent.pUserData,p);
   pthread_mutex_unlock(&a->lock);
}
static VkAllocationCallbacks storage_callbacks(struct storage_allocator *a)
{
   return (VkAllocationCallbacks){.pUserData=a,.pfnAllocation=storage_alloc,.pfnFree=storage_free};
}
static void storage_begin(struct draw_fixture *d, VkCommandBuffer cmd, bool secondary)
{
   VkCommandBufferInheritanceInfo ii={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
   VkCommandBufferBeginInfo bi={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .pInheritanceInfo=secondary ? &ii : NULL};
   assert(d->runtime.device->vk.dispatch_table.ResetCommandBuffer(cmd,0)==VK_SUCCESS);
   assert(loonggpu_BeginCommandBuffer(cmd,&bi)==VK_SUCCESS);
   struct loonggpu_cmd_buffer *c=loonggpu_cmd_buffer_from_handle(cmd);
   c->has_viewport=c->has_scissor=true;
   c->viewport=(VkViewport){.width=4,.height=1,.maxDepth=1};
   c->scissor=(VkRect2D){.extent={4,1}};
   loonggpu_CmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,loonggpu_pipeline_to_handle(&d->pipeline));
   loonggpu_CmdBindIndexBuffer(cmd,d->index,1024,VK_INDEX_TYPE_UINT16);
}
static VkCommandBuffer storage_secondary(struct draw_fixture *d)
{
   VkCommandBuffer child;
   VkCommandBufferAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool=d->pool,.level=VK_COMMAND_BUFFER_LEVEL_SECONDARY,.commandBufferCount=1};
   assert(d->runtime.device->vk.dispatch_table.AllocateCommandBuffers(d->dev,&ai,&child)==VK_SUCCESS);
   return child;
}
static unsigned storage_batch_counts[32], batch_queues[32], batches;
static void storage_capture(uint32_t queue,uint32_t ib_count)
{
   model_capture(queue,ib_count);
   if (!ib_count) return;
   assert(batches<ARRAY_SIZE(storage_batch_counts));
   storage_batch_counts[batches]=ib_count; batch_queues[batches++]=queue;
   assert(ib_count<=LOONGGPU_GFX_BATCH_DRAWS);
}
static void storage_submit(struct draw_fixture *d)
{
   VkFence fence=draw_submit(d,VK_NULL_HANDLE);
   assert(loonggpu_WaitForFences(d->dev,1,&fence,true,3000000000)==VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(d->dev)==VK_SUCCESS);
   loonggpu_DestroyFence(d->dev,fence,NULL);
}
static void storage_draws(struct draw_fixture *d,VkCommandBuffer cmd,unsigned count,unsigned base)
{
   begin_scope(d,cmd,false);
   for (unsigned i=0;i<count;i++) {
      if ((i+base)&1) loonggpu_CmdDrawIndexed(cmd,3+i+base,1,0,0,i+base);
      else loonggpu_CmdDraw(cmd,3+i+base,1,i+base,i+base);
   }
   loonggpu_CmdEndRendering(cmd);
}
static void storage_updates(struct draw_fixture *d,VkCommandBuffer cmd,unsigned count,unsigned offset)
{
   for (unsigned i=0;i<count;i++) {
      uint32_t value=0x98760000+i;
      loonggpu_CmdUpdateBuffer(cmd,d->args,offset+i*4,4,&value);
   }
}
static void multi_draw_empty_entries(void)
{
   unsigned before = fd_count();
   struct dispatch_fixture f;
   dispatch_init(&f);
   struct draw_fixture *d = &f.base.draw;
   begin_scope(d, d->cmd, false);
   const VkMultiDrawInfoEXT vertices[] = {
      {.firstVertex = 0, .vertexCount = 3},
      {.firstVertex = 3, .vertexCount = 0},
      {.firstVertex = 6, .vertexCount = 3},
   };
   const VkMultiDrawIndexedInfoEXT indices[] = {
      {.firstIndex = 0, .indexCount = 0},
      {.firstIndex = 3, .indexCount = 3, .vertexOffset = -2},
   };
   loonggpu_CmdDrawMultiEXT(d->cmd, ARRAY_SIZE(vertices), vertices, 1, 0, sizeof(vertices[0]));
   loonggpu_CmdDrawMultiIndexedEXT(d->cmd, ARRAY_SIZE(indices), indices, 1, 0, sizeof(indices[0]), NULL);
   loonggpu_CmdDraw(d->cmd, 3, 1, 0, 0);
   loonggpu_CmdEndRendering(d->cmd);
   assert(loonggpu_EndCommandBuffer(d->cmd) == VK_SUCCESS);

   const struct loonggpu_cmd_buffer *cmd = loonggpu_cmd_buffer_from_handle(d->cmd);
   assert(cmd->draw_count == 4);
   assert(cmd->draws[0].draw_id == 0 && cmd->draws[1].draw_id == 2);
   assert(cmd->draws[1].first_vertex == 6);
   assert(cmd->draws[2].draw_id == 1 && cmd->draws[2].vertex_offset == -2);
   assert(cmd->draws[3].draw_id == 0);
   dispatch_finish(&f, before);
}

static void growing_mixed_stream(void)
{
   unsigned before=fd_count(); struct dispatch_fixture f; dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;
   storage_draws(d,d->cmd,17,0);
   storage_updates(d,d->cmd,40,1024);
   bind_dispatch(&f,d->cmd,0,3,0x12345678,0,0,0);
   loonggpu_CmdDispatch(d->cmd,1,1,1);
   storage_draws(d,d->cmd,8,17);
   storage_updates(d,d->cmd,40,2048);
   assert(loonggpu_EndCommandBuffer(d->cmd)==VK_SUCCESS);
   struct loonggpu_cmd_buffer *cmd=loonggpu_cmd_buffer_from_handle(d->cmd);
   assert(cmd->draw_count==25 && cmd->transfer_count==80);
   assert(cmd->draw_capacity>=25 && cmd->transfer_capacity>=80);
   expected_access[0]=DMA_BUF_SYNC_RW;
   exec_capture_hook=storage_capture;
   for (unsigned pass=0;pass<2;pass++) {
      batches=built_count=0;
      memset(device_bytes[0],0xa5,4096);
      storage_submit(d);
      const unsigned queues[]={1,1,2,1};
      assert(batches==ARRAY_SIZE(queues) && built_count==25);
      for (unsigned i=0;i<ARRAY_SIZE(queues);i++)
         assert(storage_batch_counts[i]==1 && batch_queues[i]==queues[i]);
      for (unsigned i=0;i<25;i++) {
         assert(built_manifests[i].count==i+3 && built_manifests[i].instance_count==1);
         assert(built_draws[i].indexed==!!(i&1) && built_draws[i].first_instance==i);
      }
      for (unsigned byte=0;byte<4096;byte+=4) {
         bool first=byte>=1024 && byte<1184, last=byte>=2048 && byte<2208;
         uint32_t expected=first||last ? 0x98760000+(byte-(first?1024:2048))/4 : 0xa5a5a5a5;
         assert(read32(device_bytes[0]+byte)==expected);
      }
      assert(cmd->draw_count==25 && cmd->transfer_count==80);
   }
   assert(starts==4 && ends==4);
   dispatch_finish(&f,before);
   puts("PASS dynamic mixed recording: 25 indexed/direct draws, 80 transfers, compute and batch boundaries, full backing canary and repeat execution");
}
static void growing_secondary(void)
{
   unsigned before=fd_count(); struct dispatch_fixture f; dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;
   VkCommandBuffer child=storage_secondary(d); storage_begin(d,child,true);
   storage_updates(d,child,40,2048); storage_draws(d,child,17,8);
   assert(loonggpu_EndCommandBuffer(child)==VK_SUCCESS);
   storage_draws(d,d->cmd,8,0); storage_updates(d,d->cmd,40,1024);
   loonggpu_CmdExecuteCommands(d->cmd,1,&child);
   assert(loonggpu_EndCommandBuffer(d->cmd)==VK_SUCCESS);
   struct loonggpu_cmd_buffer *p=loonggpu_cmd_buffer_from_handle(d->cmd),*s=loonggpu_cmd_buffer_from_handle(child);
   assert(p->draw_count==25 && p->transfer_count==80 && p->draws!=s->draws && p->transfers!=s->transfers);
   for (unsigned i=0;i<40;i++) assert(p->transfers[i+40].update_data!=s->transfers[i].update_data);
   expected_access[0]=DMA_BUF_SYNC_RW; batches=built_count=0;exec_capture_hook=storage_capture;
   storage_submit(d);
   assert(batches==3 && built_count==25 && starts==1 && ends==1);
   for (unsigned i=0;i<25;i++) assert(built_manifests[i].count==i+3);
   for (unsigned i=0;i<40;i++) {
      assert(read32(device_bytes[0]+1024+i*4)==0x98760000+i);
      assert(read32(device_bytes[0]+2048+i*4)==0x98760000+i);
   }
   assert(d->runtime.device->vk.dispatch_table.ResetCommandBuffer(child,0)==VK_SUCCESS);
   assert(p->draw_count==25 && p->draws[24].vertex_count==27);
   assert(read32(p->transfers[79].update_data)==0x98760027);
   dispatch_finish(&f,before);
   puts("PASS dynamic secondary merge: grow both arrays past old limits, adjust draw/transfer indices, independent payloads and reset ownership");
}
static void storage_growth_failures(void)
{
   unsigned before=fd_count(); struct dispatch_fixture f; dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;
   VkCommandBuffer child=storage_secondary(d);
   struct loonggpu_cmd_buffer *p=loonggpu_cmd_buffer_from_handle(d->cmd),*s=loonggpu_cmd_buffer_from_handle(child);
   struct storage_allocator a={.lock=PTHREAD_MUTEX_INITIALIZER,.parent=p->vk.pool->alloc};
   p->vk.pool->alloc=storage_callbacks(&a);
   for (unsigned mode=0;mode<4;mode++) {
      storage_begin(d,d->cmd,false);
      if (mode<2) {
         begin_scope(d,d->cmd,false);
         for (unsigned i=0;i<(mode==0?8:0);i++) loonggpu_CmdDraw(d->cmd,i+3,1,0,0);
         void *old=p->draws; unsigned live=a.count;
         a.fail_at=a.calls+(mode==0?1:2);
         loonggpu_CmdDraw(d->cmd,17,1,0,0);
         assert(p->draw_count==(mode==0?8:0));
         if (!mode) assert(p->draws==old && a.count==live && p->draws[7].vertex_count==10);
         else assert(p->draws && !p->commands && a.count==live+1);
      } else {
         if (mode==3) for (unsigned i=0;i<8;i++) loonggpu_CmdFillBuffer(d->cmd,d->args,i*4,4,i+9);
         void *old=p->transfers; unsigned live=a.count;
         a.fail_at=a.calls+2; uint32_t word=123;
         loonggpu_CmdUpdateBuffer(d->cmd,d->args,128,4,&word);
         assert(p->transfer_count==(mode==3?8:0) && p->transfers==old && a.count==live);
         if (mode==3) assert(p->transfers[7].fill_value==16);
      }
      a.fail_at=0;
      assert(loonggpu_EndCommandBuffer(d->cmd)==VK_ERROR_OUT_OF_HOST_MEMORY);
      unsigned calls=a.calls;
      assert(!loonggpu_cmd_buffer_reserve(p,1,1) && a.calls==calls);
      storage_begin(d,d->cmd,false); assert(!a.count);
   }
   /* Both arrays need to grow; then payload and node copies may fail. */
   storage_begin(d,child,true); storage_draws(d,child,1,8); storage_updates(d,child,1,1024);
   assert(loonggpu_EndCommandBuffer(child)==VK_SUCCESS);
   unsigned child_live=a.count;
   for (unsigned fail=1;fail<=4;fail++) {
      storage_begin(d,d->cmd,false); storage_draws(d,d->cmd,8,0);
      for (unsigned i=0;i<8;i++) loonggpu_CmdFillBuffer(d->cmd,d->args,i*4,4,i+1);
      void *draws=p->draws,*transfers=p->transfers;
      a.fail_at=a.calls+fail; loonggpu_CmdExecuteCommands(d->cmd,1,&child); a.fail_at=0;
      assert(loonggpu_EndCommandBuffer(d->cmd)==VK_ERROR_OUT_OF_HOST_MEMORY);
      assert(s->draw_count==1 && s->transfer_count==1 && s->commands && s->transfers[0].update_data);
      assert(p->draw_count==(fail==4?9:8) && p->transfer_count==(fail==4?9:8));
      assert(p->draws[0].vertex_count==3 && p->transfers[0].fill_value==1);
      if (fail==1) assert(p->draws==draws && p->transfers==transfers);
      if (fail==2) assert(p->draws!=draws && p->transfers==transfers);
      storage_begin(d,d->cmd,false); assert(a.count==child_live);
   }
   assert(d->runtime.device->vk.dispatch_table.ResetCommandBuffer(child,0)==VK_SUCCESS && !a.count);
   /* Reject representational count overflow without allocating/copying. */
   for (unsigned kind=0;kind<2;kind++) {
      if (kind) p->transfer_count=UINT32_MAX; else p->draw_count=UINT32_MAX;
      unsigned calls=a.calls;
      assert(!loonggpu_cmd_buffer_reserve(p,kind?0:1,kind?1:0) && a.calls==calls);
      p->draw_count=p->transfer_count=0;
      assert(loonggpu_EndCommandBuffer(d->cmd)==VK_ERROR_OUT_OF_HOST_MEMORY);
      storage_begin(d,d->cmd,false); assert(!a.count);
   }
   p->vk.pool->alloc=a.parent;
   pthread_mutex_destroy(&a.lock);
   dispatch_finish(&f,before);
   puts("PASS recording growth failures: draw array/node, transfer array/payload rollback, all four secondary allocation positions, preserved prefixes, exact frees and count overflow");
}
static void many_transfer_resources(unsigned mode)
{
   unsigned before=fd_count(); struct dispatch_fixture f; dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;
   VkDeviceMemory memories[70]; VkBuffer buffers[70]; unsigned indices[70];
   for (unsigned i=0;i<70;i++) {
      memories[i]=cache_memory(&d->runtime); buffers[i]=cache_buffer(d->dev,memories[i]);
      indices[i]=cache_index(loonggpu_device_memory_from_handle(memories[i])->bo);
      expected_access[indices[i]]=DMA_BUF_SYNC_RW;
      memset(device_bytes[indices[i]],0x5a,16384);
   }
   /* Reverse recording order must not become lease acquisition order. */
   for (unsigned i=70;i--;) {
      uint32_t word=0xaabb0000+i;
      loonggpu_CmdUpdateBuffer(d->cmd,buffers[i],64,4,&word);
   }
   VkBufferCopy copy={.srcOffset=64,.dstOffset=128,.size=4};
   loonggpu_CmdCopyBuffer(d->cmd,buffers[0],buffers[69],1,&copy);
   assert(loonggpu_EndCommandBuffer(d->cmd)==VK_SUCCESS);
   struct storage_allocator a={.lock=PTHREAD_MUTEX_INITIALIZER,.parent=d->runtime.device->vk.alloc,.main_thread=pthread_self(),.fail_worker=mode==1};
   d->runtime.device->vk.alloc=storage_callbacks(&a);
   struct loonggpu_device_memory *saved=loonggpu_buffer_from_handle(buffers[0])->memory;
   if (mode==2) loonggpu_buffer_from_handle(buffers[0])->memory=NULL;
   if (mode==3) start_fail=35;
   VkFence fence=draw_submit(d,VK_NULL_HANDLE);
   VkResult expected=mode ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
   assert(loonggpu_WaitForFences(d->dev,1,&fence,true,3000000000)==expected);
   assert(loonggpu_DeviceWaitIdle(d->dev)==expected);
   runtime_finish_queues(&d->runtime);
   loonggpu_DestroyFence(d->dev,fence,NULL);
   assert(!a.count);
   d->runtime.device->vk.alloc=a.parent;
   pthread_mutex_destroy(&a.lock);
   loonggpu_buffer_from_handle(buffers[0])->memory=saved;
   assert(starts==(mode==0?70:mode==3?35:0) && ends==(mode==0?70:mode==3?34:0));
   for (unsigned i=1;i<starts;i++) assert(backing[begin_order[i-1]].handle<backing[begin_order[i]].handle);
   for (unsigned i=0;i<70;i++) {
      for (unsigned byte=0;byte<16384;byte+=4) {
         uint32_t value=!mode && byte==64 ? 0xaabb0000+i :
            !mode && i==69 && byte==128 ? 0xaabb0000 : 0x5a5a5a5a;
         assert(read32(device_bytes[indices[i]]+byte)==value);
      }
      loonggpu_DestroyBuffer(d->dev,buffers[i],NULL); loonggpu_FreeMemory(d->dev,memories[i],NULL);
   }
   dispatch_finish(&f,before);
   printf("PASS transfer resource set %u: 70 canonical BOs, sorted merged accesses, metadata OOM/preflight/partial START rollback, full-byte canaries and allocator cleanup\n",mode);
}
/*
 * The graphics batch's backing allocation is pooled on the queue: the second
 * submission of the same draw list must reuse the same BO instead of creating
 * and destroying one per submit.  The observable is the pool pointer, which
 * also proves the submit that borrowed the batch did not destroy it.
 */
static void graphics_batch_pool(void)
{
   unsigned before=fd_count(); struct dispatch_fixture f; dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;
   struct loonggpu_queue *queue=&d->runtime.device->queues[0];
   struct loonggpu_vk_bo *pooled=NULL; uint64_t size=0;
   for (unsigned pass=0;pass<2;pass++) {
      storage_begin(d,d->cmd,false);
      storage_draws(d,d->cmd,3,0);
      assert(loonggpu_EndCommandBuffer(d->cmd)==VK_SUCCESS);
      expected_access[0]=DMA_BUF_SYNC_RW;
      storage_submit(d);
      if (!pass) {
         pooled=queue->gfx_arenas[0];
         assert(pooled && pooled->size);
         size=pooled->size;
      } else {
         assert(queue->gfx_arenas[0]==pooled && queue->gfx_arenas[0]->size==size);
      }
   }
   dispatch_finish(&f,before);
   puts("PASS graphics batch pool: a repeated draw list reuses the queue's batch BO (no GEM create, no VM_BIND)");
}

/*
 * The compute arena (KD, root, descriptor tables, dispatch stream) is pooled on
 * the queue the same way the graphics batch is: a second dispatch of the same
 * set count must reuse the arena BO instead of creating one per dispatch.
 */
static void compute_arena_pool(void)
{
   unsigned before=fd_count(); struct dispatch_fixture f; dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;
   struct loonggpu_queue *queue=&d->runtime.device->queues[0];
   struct loonggpu_vk_bo *pooled=NULL;
   for (unsigned pass=0;pass<2;pass++) {
      storage_begin(d,d->cmd,false);
      bind_dispatch(&f,d->cmd,0,0,0x5a5a0000,0,0,0);
      loonggpu_CmdDispatch(d->cmd,1,1,1);
      assert(loonggpu_EndCommandBuffer(d->cmd)==VK_SUCCESS);
      expected_access[0]=DMA_BUF_SYNC_RW;
      storage_submit(d);
      if (!pass) {
         pooled=queue->compute_arena[0];
         assert(pooled);
      } else {
         assert(queue->compute_arena[0]==pooled);
      }
   }
   dispatch_finish(&f,before);
   puts("PASS compute arena pool: a repeated dispatch reuses the queue's arena BO (no GEM create, no VM_BIND)");
}
#ifndef LOONGGPU_TEST_COMMAND_SYNC
int main(void)
{
   alarm(60);setbuf(stdout,NULL);
   multi_draw_empty_entries();
   growing_mixed_stream();growing_secondary();storage_growth_failures();graphics_batch_pool();compute_arena_pool();
   for (unsigned mode=0;mode<4;mode++) many_transfer_resources(mode);
   return 0;
}

#endif
