/* SPDX-License-Identifier: MIT */
/* Actual recorders/worker, managed compute roots and graphics builder.
 * DRM, exporter bytes and completion are modeled; no shader execution. */
#define LOONGGPU_TEST_DISPATCH_ORDER
#include "test_loonggpu_descriptor_state.c"

struct dispatch_fixture {
   struct descriptor_fixture base;
   struct loonggpu_vk_compute_pipeline compute[2];
   struct loonggpu_pipeline pipelines[2];
};
struct expected_dispatch {
   bool graphics, bpipe;
   unsigned pipeline, set;
   uint32_t push, groups[3], offsets[3], producer;
   /* vkCmdDispatchBase first group; zero for ordinary dispatches. */
   int64_t base[3];
};
static struct dispatch_fixture *dispatch_active;
static struct expected_dispatch expected_commands[64];
static unsigned expected_count;
static atomic_uint observed_commands;

static void capture_dispatch_ib(const struct drm_loonggpu_exec_ib *ibs, uint32_t count)
{
   /* Shared graphics tests may submit multiple IBs. Only compute's single
    * IB is inspected by observe_dispatch, which asserts its queue/count. */
   compute_ib = (struct drm_loonggpu_exec_ib){0};
   if (count == 1) capture_compute_ib(ibs, count);
}

static void dispatch_init(struct dispatch_fixture *f)
{
   memset(f, 0, sizeof(*f)); descriptors_init(&f->base);
   struct draw_fixture *d = &f->base.draw;
   loonggpu_CmdEndRendering(d->cmd);
   loonggpu_DestroyPipelineLayout(d->dev, f->base.pipeline_layout, NULL);
   VkDescriptorSetLayout layouts[4] = {f->base.layout,f->base.layout,f->base.layout,f->base.layout};
   VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT,0,128};
   f->base.pipeline_layout = make_layout(&f->base,4,layouts,1,&range);
   for (unsigned i = 0; i < 2; i++) {
      f->compute[i] = (struct loonggpu_vk_compute_pipeline){
         .code = i ? d->fs.code : d->vs.code, .entry = i ? d->fs.entry : d->vs.entry,
         .num_sgprs = 32, .num_vgprs = 4};
      vk_object_base_init(&d->runtime.device->vk, &f->pipelines[i].base, VK_OBJECT_TYPE_PIPELINE);
      f->pipelines[i].compute = &f->compute[i];
      f->pipelines[i].local_size[0] = i ? 4 : 2;
      f->pipelines[i].local_size[1] = i ? 1 : 3;
      f->pipelines[i].local_size[2] = i ? 2 : 1;
   }
   expected_count = observed_commands = 0; dispatch_active = f;
   exec_ib_capture_hook = capture_dispatch_ib;
}
static void dispatch_finish(struct dispatch_fixture *f, unsigned before)
{
   runtime_finish_queues(&f->base.draw.runtime);
   exec_capture_hook = model_capture;
   exec_ib_capture_hook = NULL;
   for (unsigned i = 0; i < 2; i++) vk_object_base_finish(&f->pipelines[i].base);
   dispatch_active = NULL;
   descriptors_finish(&f->base, before);
}
static void bind_dispatch(struct dispatch_fixture *f, VkCommandBuffer cmd,
                          unsigned pipeline, unsigned set, uint32_t push,
                          uint32_t a, uint32_t b, uint32_t c)
{
   loonggpu_CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
      loonggpu_pipeline_to_handle(&f->pipelines[pipeline]));
   bind_set(&f->base, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, 0, set, a,b,c);
   loonggpu_CmdPushConstants(cmd,f->base.pipeline_layout,VK_SHADER_STAGE_COMPUTE_BIT,0,4,&push);
}
static uint64_t read64(const void *p) { uint64_t v; memcpy(&v,p,8); return v; }
static uint32_t read32(const void *p) { uint32_t v; memcpy(&v,p,4); return v; }
static unsigned caller_bo_references(struct loonggpu_winsys *ws)
{
   unsigned count=0;
   pthread_mutex_lock(&ws->lock);
   for (struct loonggpu_bo *bo=ws->bos; bo; bo=bo->next) count+=bo->references;
   pthread_mutex_unlock(&ws->lock);
   return count;
}
static uint8_t *mapped_gpu(struct loonggpu_winsys *ws, uint64_t address, size_t size)
{
   for (struct loonggpu_va *va = ws->vas; va; va = va->next) {
      uint64_t base = ws->va_gpu_base + va->addr;
      if (va->bo && va->bo->map && address >= base && address - base <= va->size &&
          size <= va->size - (address - base))
         return (uint8_t *)va->bo->map + address - base;
   }
   assert(!"GPU pointer has no live mapped owner"); return NULL;
}
static void observe_dispatch(uint32_t queue, uint32_t ib_count)
{
   model_capture(queue, ib_count);
   if (!ib_count) return;
   struct dispatch_fixture *f = dispatch_active; assert(f);
   unsigned ordinal = observed_commands;
   assert(ordinal < expected_count);
   const struct expected_dispatch *e = &expected_commands[ordinal];
   struct loonggpu_queue *q = &f->base.draw.runtime.queues[0];
   assert(captured_exec_outputs[0].handle == q->serial);
   assert(captured_exec_outputs[0].point == q->serial_point + 1);
   if (q->serial_point) {
      bool found = false;
      for (unsigned i = 0; i < exec_input_count; i++)
         found |= captured_exec_inputs[i].handle == q->serial &&
                  captured_exec_inputs[i].point == q->serial_point;
      assert(found);
   }
   if (e->graphics) { assert(queue == 1); observed_commands++; return; }
   if (e->bpipe) {
      assert(queue == f->base.draw.runtime.core.bpipe_queue && ib_count == 1);
      assert(read32(device_bytes[0]) == e->producer);
      observed_commands++;
      return;
   }
   assert(queue == 2 && ib_count == 1);
   assert(read32(device_bytes[0]) == e->producer);
   struct loonggpu_winsys *ws = f->base.draw.runtime.core.ws;
   pthread_mutex_lock(&ws->lock);
   struct loonggpu_bo *root = NULL;
   /* Repeated submissions may have identical push constants while an old
    * arena still awaits retirement. Resolve this EXEC's captured IB VA, not
    * a content search over every BO in the winsys. */
   for (struct loonggpu_va *va = ws->vas; va; va = va->next) {
      if (va->bo && va->bo->map && compute_ib.addr >= va->addr &&
          compute_ib.addr - va->addr <= va->size &&
          (uint64_t)compute_ib.size_dw * 4 <= va->size - (compute_ib.addr - va->addr)) {
         assert(!root); root = va->bo;
      }
   }
   assert(root && root->size >= LOONGGPU_CS_PUSH_CONSTANT_OFFSET + 128);
   assert(read32((uint8_t *)root->map + LOONGGPU_CS_PUSH_CONSTANT_OFFSET) == e->push);
   const uint8_t *bytes = root->map;
   for (unsigned i = 4; i < 128; i++) assert(!bytes[LOONGGPU_CS_PUSH_CONSTANT_OFFSET + i]);
   for (unsigned i = 0; i < 3; i++) {
      assert(read32(bytes + LOONGGPU_CS_IMPLICIT_ARG_OFFSET + i * 4) == e->groups[i]);
      uint16_t group; memcpy(&group,bytes + LOONGGPU_CS_IMPLICIT_ARG_OFFSET + 12 + i * 2,2);
      assert(group == f->pipelines[e->pipeline].local_size[i]);
      int64_t base;
      memcpy(&base, bytes + LOONGGPU_CS_IMPLICIT_ARG_OFFSET + 32 + i * 8, 8);
      assert(base == e->base[i]);
   }
   /* This fixture's set holds three one-element buffer bindings; the private
    * table is exactly that layout's slot span. */
   uint8_t *table = mapped_gpu(ws,read64(bytes),3 * LOONG_DESCRIPTOR_SLOT_SIZE);
   struct loonggpu_buffer *buffer = loonggpu_buffer_from_handle(f->base.buffers[e->set % 3]);
   const unsigned bases[] = {0,256,768}, sizes[] = {256,512,256};
   for (unsigned i = 0; i < 3; i++) {
      struct LG200_BUFFER_DESCRIPTOR decoded;
      assert(LG200_BUFFER_DESCRIPTOR_unpack((uint32_t *)(table + i * 64),&decoded));
      assert(decoded.base_address == buffer->gpu_va + bases[i] + e->offsets[i]);
      assert(decoded.byte_size == sizes[i]);
   }
   struct loonggpu_resources *owner = NULL;
   for (struct loonggpu_resources *r = ws->resources; r; r = r->next)
      for (unsigned i = 0; i < r->count; i++)
         if (r->views[i].bo == root && !r->views[i].binding) { assert(!owner); owner = r; }
   assert(owner);
   bool code = false, payload = false, kd = false;
   for (unsigned i = 0; i < owner->count; i++) {
      struct loonggpu_bo *bo = owner->views[i].bo;
      code |= bo == f->compute[e->pipeline].code->bo;
      assert(bo != f->compute[!e->pipeline].code->bo);
      if (bo == buffer->memory->bo) {
         payload = true; assert(owner->views[i].access & LOONGGPU_RESOURCE_ACCESS_WRITE);
      }
      if (bo == root && read64((uint8_t *)bo->map + 4096 + LOONGGPU_KD_OFF_ENTRY) == f->compute[e->pipeline].entry) {
         uint64_t root_address = read64((uint8_t *)bo->map + 4096 + LOONGGPU_KD_OFF_KERNARG);
         assert(mapped_gpu(ws,root_address,256) == root->map);
         for (unsigned axis = 0; axis < 3; axis++) {
            uint16_t local;
            memcpy(&local, (uint8_t *)bo->map + 4096 + 4 + axis * 2, sizeof(local));
            assert(local == f->pipelines[e->pipeline].local_size[axis]);
            assert(read32((uint8_t *)bo->map + 4096 + 12 + axis * 4) == e->groups[axis] * local);
         }
         kd = true;
      }
   }
   assert(code && payload && kd);
   pthread_mutex_unlock(&ws->lock);
   observed_commands++;
}
static void expect_compute(unsigned pipeline, unsigned set, uint32_t push,
                           uint32_t x, uint32_t y, uint32_t z,
                           uint32_t a, uint32_t b, uint32_t c, uint32_t producer)
{
   assert(expected_count < ARRAY_SIZE(expected_commands));
   expected_commands[expected_count++] = (struct expected_dispatch){
      .pipeline=pipeline,.set=set,.push=push,.groups={x,y,z},.offsets={a,b,c},.producer=producer};
}
static void finish_submission(struct dispatch_fixture *f)
{
   VkFence fence = draw_submit(&f->base.draw,VK_NULL_HANDLE);
   assert(loonggpu_WaitForFences(f->base.draw.dev,1,&fence,true,3000000000) == VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(f->base.draw.dev) == VK_SUCCESS);
   assert(observed_commands == expected_count);
   loonggpu_DestroyFence(f->base.draw.dev,fence,NULL);
}
static void mixed_order(bool secondary)
{
   unsigned before = fd_count(); struct dispatch_fixture f; dispatch_init(&f);
   struct draw_fixture *d = &f.base.draw;
   VkCommandBuffer target=d->cmd, child=VK_NULL_HANDLE;
   if (secondary) {
      VkCommandBufferAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool=d->pool,.level=VK_COMMAND_BUFFER_LEVEL_SECONDARY,.commandBufferCount=1};
      assert(d->runtime.device->vk.dispatch_table.AllocateCommandBuffers(d->dev,&ai,&child)==VK_SUCCESS);
      VkCommandBufferInheritanceInfo ii={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
      VkCommandBufferBeginInfo bi={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,.pInheritanceInfo=&ii};
      assert(loonggpu_BeginCommandBuffer(child,&bi)==VK_SUCCESS); target=child;
      struct loonggpu_cmd_buffer *cmd=loonggpu_cmd_buffer_from_handle(child);
      cmd->has_viewport=cmd->has_scissor=true;
      cmd->viewport=(VkViewport){.width=4,.height=1,.maxDepth=1};
      cmd->scissor=(VkRect2D){.extent={4,1}};
      loonggpu_CmdBindPipeline(child,VK_PIPELINE_BIND_POINT_GRAPHICS,loonggpu_pipeline_to_handle(&d->pipeline));
      begin_scope(d,d->cmd,false); loonggpu_CmdDraw(d->cmd,6,1,0,0); loonggpu_CmdEndRendering(d->cmd);
      expected_commands[expected_count++]=(struct expected_dispatch){.graphics=true};
      uint32_t prefix=0xaabbccdd;
      loonggpu_CmdUpdateBuffer(d->cmd,d->args,512,4,&prefix);
   }
   uint32_t producer=0x12345678;
   loonggpu_CmdUpdateBuffer(target,d->args,0,4,&producer);
   d->runtime.core.bpipe_queue = 3;
   const VkClearColorValue color = {.float32 = {1, 0, 0, 1}};
   const VkImageSubresourceRange range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1, .layerCount = 1,
   };
   loonggpu_CmdClearColorImage(target, d->image, VK_IMAGE_LAYOUT_GENERAL,
                              &color, 1, &range);
   expected_commands[expected_count++] = (struct expected_dispatch){
      .bpipe = true, .producer = producer,
   };
   bind_dispatch(&f,target,0,3,0xaced0001,256,512,768);
   loonggpu_CmdDispatch(target,3,2,1);
   expect_compute(0,3,0xaced0001,3,2,1,256,512,768,producer);
   begin_scope(d,target,false); loonggpu_CmdDraw(target,3,1,0,0); loonggpu_CmdEndRendering(target);
   expected_commands[expected_count++]=(struct expected_dispatch){.graphics=true};
   VkDispatchIndirectCommand args={7,2,3};
   loonggpu_CmdUpdateBuffer(target,d->args,0,sizeof(args),&args);
   bind_dispatch(&f,target,1,4,0xaced0002,0,256,512);
   d->runtime.device->vk.dispatch_table.CmdDispatchIndirect(target,d->args,0);
   expect_compute(1,4,0xaced0002,7,2,3,0,256,512,7);
   loonggpu_CmdDispatch(target,0,1,1);
   bind_dispatch(&f,target,0,5,0xdeadabcd,0,0,0); /* Final binding must not replace either dispatch. */
   uint32_t tail=0x55443322;
   loonggpu_CmdUpdateBuffer(target,d->args,512,4,&tail);
   assert(loonggpu_EndCommandBuffer(target)==VK_SUCCESS);
   if (secondary) {
      loonggpu_CmdExecuteCommands(d->cmd,1,&child);
      assert(loonggpu_EndCommandBuffer(d->cmd)==VK_SUCCESS);
      struct loonggpu_recorded_command *a=loonggpu_cmd_buffer_from_handle(d->cmd)->commands;
      struct loonggpu_recorded_command *b=loonggpu_cmd_buffer_from_handle(child)->commands;
      assert(a->kind==LOONGGPU_RECORDED_DRAW); a=a->next;
      for (;a && b;a=a->next,b=b->next) assert(a!=b && a->transfers_before==b->transfers_before+1);
      assert(!a && !b);
   }
   for (unsigned i=0;i<8;i++) cache_access_sequence[i]=DMA_BUF_SYNC_RW;
   cache_access_sequence[2]=DMA_BUF_SYNC_READ;
   uint8_t shared[6 * LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES]; struct loonggpu_descriptor_pool *pool=loonggpu_descriptor_pool_from_handle(f.base.pool);
   memcpy(shared,pool->table_map,sizeof(shared));
   exec_capture_hook=observe_dispatch; finish_submission(&f);
   assert(read32(device_bytes[0]+512)==tail && !memcmp(shared,pool->table_map,sizeof(shared)));
   assert(built_count==(secondary ? 2 : 1) && starts==4 && ends==starts);
   if (secondary) assert(built_manifests[0].count==6);
   assert(built_manifests[secondary ? 1 : 0].count==3);
   VkCommandBufferBeginInfo bi={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   assert(loonggpu_BeginCommandBuffer(d->cmd,&bi)==VK_SUCCESS);
   assert(!loonggpu_cmd_buffer_from_handle(d->cmd)->commands);
   if (secondary) assert(loonggpu_cmd_buffer_from_handle(child)->commands);
   dispatch_finish(&f,before);
   printf("PASS %s ordered compute/graphics: transfer-dispatch-draw-transfer-indirect-tail, exact pipeline/descriptors/dynamic offsets/push/root/KD/owners, queue points and independent secondary nodes\n",secondary?"secondary":"primary");
}

static void dispatch_burst(void)
{
   unsigned before=fd_count(); struct dispatch_fixture f; dispatch_init(&f);
   for (unsigned i=0;i<12;i++) {
      bind_dispatch(&f,f.base.draw.cmd,i%2,i%6,0xb0000000+i,0,256,512);
      loonggpu_CmdDispatch(f.base.draw.cmd,i+1,1,1);
      expect_compute(i%2,i%6,0xb0000000+i,i+1,1,1,0,256,512,0);
   }
   /* vkCmdDispatchBase writes the base group into the implicit block. */
   bind_dispatch(&f,f.base.draw.cmd,0,2,0xb0001000,0,0,0);
   loonggpu_CmdDispatchBase(f.base.draw.cmd,2,0,1,2,1,1);
   expected_commands[expected_count++]=(struct expected_dispatch){
      .pipeline=0,.set=2,.push=0xb0001000,.groups={2,1,1},
      .offsets={0,0,0},.base={2,0,1}};
   assert(loonggpu_EndCommandBuffer(f.base.draw.cmd)==VK_SUCCESS);
   exec_capture_hook=observe_dispatch; finish_submission(&f);
   assert(!starts && !ends);
   dispatch_finish(&f,before);
   puts("PASS twelve dispatches: no single-slot overwrite or fixed draw-count dispatch limit; distinct roots, captured code/payload and increasing queue dependency points");
}

static void indirect_late_and_repeat(void)
{
   unsigned before=fd_count(); struct dispatch_fixture f; dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;
   bind_dispatch(&f,d->cmd,1,4,0xca110001,0,256,512);
   loonggpu_CmdDispatchIndirect(d->cmd,d->args,64);
   assert(loonggpu_EndCommandBuffer(d->cmd)==VK_SUCCESS && !starts);
   expect_compute(1,4,0xca110001,9,3,2,0,256,512,0);
   exec_capture_hook=observe_dispatch;
   VkSemaphore wait=runtime_sem(&d->runtime,true,0);
   unsigned pending_base=pending_waits, complete_base=complete_waits;
   VkFence fence=draw_submit(d,wait);
   await_counter(&pending_waits,pending_base+1); assert(!starts && !observed_commands);
   pthread_mutex_lock(&model_lock);
   unsigned pending=++node_count; model_set(runtime_sem_handle(wait),9,pending);
   pthread_cond_broadcast(&model_changed); pthread_mutex_unlock(&model_lock);
   await_counter(&complete_waits,complete_base+1); assert(!starts && !observed_commands);
   VkDispatchIndirectCommand args={9,3,2}; memcpy(device_bytes[0]+64,&args,sizeof(args));
   pthread_mutex_lock(&model_lock); nodes[pending].complete=true; model_progress(); pthread_mutex_unlock(&model_lock);
   assert(loonggpu_WaitForFences(d->dev,1,&fence,true,3000000000)==VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(d->dev)==VK_SUCCESS && observed_commands==1 && starts==1);
   loonggpu_DestroyFence(d->dev,fence,NULL); loonggpu_DestroySemaphore(d->dev,wait,NULL);
   /* Another live allocation with identical root marker must not be mistaken
    * for the submitted arena, regardless of observer/reaper scheduling. */
   struct loonggpu_vk_bo *decoy;
   assert(loonggpu_vk_bo_create(&d->runtime.core, 16384, 0, &decoy) == VK_SUCCESS);
   uint32_t marker = 0xca110001;
   memcpy((uint8_t *)decoy->map + LOONGGPU_CS_PUSH_CONSTANT_OFFSET, &marker, 4);
   /* Resubmission must re-read, and a zero dimension must not emit a kernel. */
   args=(VkDispatchIndirectCommand){0,3,2}; memcpy(device_bytes[0]+64,&args,sizeof(args));
   expected_count=observed_commands=0; finish_submission(&f);
   assert(starts==2 && ends==2);
   args=(VkDispatchIndirectCommand){5,4,3}; memcpy(device_bytes[0]+64,&args,sizeof(args));
   expect_compute(1,4,0xca110001,5,4,3,0,256,512,0); finish_submission(&f);
   assert(starts==3 && ends==3);
   loonggpu_vk_bo_destroy(&d->runtime.core, decoy);
   const struct loonggpu_recorded_command *node=loonggpu_cmd_buffer_from_handle(d->cmd)->commands;
   assert(node->dispatch.indirect_buffer==loonggpu_buffer_from_handle(d->args));
   assert(!node->dispatch.group_count[0] && !node->dispatch.group_count[1] && !node->dispatch.group_count[2]);
   dispatch_finish(&f,before);
   puts("PASS DispatchIndirect late reads: future publication/completion, READ cache lease, zero dispatch, changed resubmission arguments and immutable recording");
}

static void pending_compute_producer(void)
{
   unsigned before=fd_count(); struct dispatch_fixture f; dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;
   /* Add the argument buffer as writable SSBO to the first dispatch. */
   VkDescriptorBufferInfo info={d->args,0,256};
   VkWriteDescriptorSet write={.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet=f.base.sets[0],.dstBinding=3,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
      .descriptorCount=1,.pBufferInfo=&info};
   loonggpu_UpdateDescriptorSets(d->dev,1,&write,0,NULL);
   bind_dispatch(&f,d->cmd,0,0,0xca120001,0,0,0);
   loonggpu_CmdDispatch(d->cmd,1,1,1);
   bind_dispatch(&f,d->cmd,1,4,0xca120002,0,256,512);
   loonggpu_CmdDispatchIndirect(d->cmd,d->args,64);
   assert(loonggpu_EndCommandBuffer(d->cmd)==VK_SUCCESS);
   /* Use the standard capture for the modeled writer; inspect the complete
    * resource snapshot explicitly while its completion is held. */
   pthread_mutex_lock(&model_lock); hold_completion=true; pthread_mutex_unlock(&model_lock);
   unsigned complete_base=complete_waits;
   VkFence fence=draw_submit(d,VK_NULL_HANDLE);
   await_counter(&complete_waits,complete_base+1);
   assert(!starts && !observed_commands);
   struct loonggpu_bo *arg=loonggpu_device_memory_from_handle(d->args_mem)->bo;
   bool writable=false;
   pthread_mutex_lock(&d->runtime.core.ws->lock);
   for (struct loonggpu_resources *r=d->runtime.core.ws->resources;r;r=r->next)
      for (unsigned i=0;i<r->count;i++)
         writable|=r->views[i].bo==arg && !r->views[i].binding &&
                   (r->views[i].access & LOONGGPU_RESOURCE_ACCESS_WRITE);
   pthread_mutex_unlock(&d->runtime.core.ws->lock);
   assert(writable);
   VkDispatchIndirectCommand args={11,2,1}; memcpy(device_bytes[0]+64,&args,sizeof(args));
   expect_compute(1,4,0xca120002,11,2,1,0,256,512,0); exec_capture_hook=observe_dispatch;
   pthread_mutex_lock(&model_lock); hold_completion=false; model_progress(); pthread_mutex_unlock(&model_lock);
   assert(loonggpu_WaitForFences(d->dev,1,&fence,true,3000000000)==VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(d->dev)==VK_SUCCESS && observed_commands==1 && starts==1);
   loonggpu_DestroyFence(d->dev,fence,NULL);
   dispatch_finish(&f,before);
   puts("PASS compute producer dependency: argument BO remains a writable managed owner, indirect CPU read waits for prior compute completion and sees producer bytes");
}

struct command_allocator {
   VkAllocationCallbacks parent;
   void *live[32]; unsigned count,calls,fail_at;
};
static void *VKAPI_PTR command_alloc(void *data,size_t size,size_t align,VkSystemAllocationScope scope)
{
   struct command_allocator *a=data;
   if (scope==VK_SYSTEM_ALLOCATION_SCOPE_COMMAND && ++a->calls==a->fail_at) return NULL;
   void *p=a->parent.pfnAllocation(a->parent.pUserData,size,align,scope); assert(p);
   if (scope==VK_SYSTEM_ALLOCATION_SCOPE_COMMAND) {
      assert(a->count<ARRAY_SIZE(a->live)); a->live[a->count++]=p;
   }
   return p;
}
static void VKAPI_PTR command_free(void *data,void *p)
{
   if (!p) return;
   struct command_allocator *a=data;
   for (unsigned i=0;i<a->count;i++) if (a->live[i]==p) { a->live[i]=a->live[--a->count]; break; }
   a->parent.pfnFree(a->parent.pUserData,p);
}
static void recording_oom_bounds(void)
{
   unsigned before=fd_count(); struct dispatch_fixture f; dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;
   struct loonggpu_cmd_buffer *primary=loonggpu_cmd_buffer_from_handle(d->cmd);
   struct command_allocator a={.parent=primary->vk.pool->alloc};
   primary->vk.pool->alloc=(VkAllocationCallbacks){.pUserData=&a,.pfnAllocation=command_alloc,.pfnFree=command_free};
   bind_dispatch(&f,d->cmd,0,3,0xcc000001,0,0,0);
   loonggpu_CmdDispatch(d->cmd,1,1,1); assert(a.count==1);
   struct loonggpu_recorded_command *first=primary->commands;
   a.fail_at=a.calls+1; loonggpu_CmdDispatch(d->cmd,2,1,1);
   assert(a.count==1 && primary->commands==first && !first->next);
   assert(loonggpu_EndCommandBuffer(d->cmd)==VK_ERROR_OUT_OF_HOST_MEMORY);
   VkCommandBufferBeginInfo bi={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   assert(loonggpu_BeginCommandBuffer(d->cmd,&bi)==VK_SUCCESS && !a.count);
   a.fail_at=0;
   VkCommandBuffer child;
   VkCommandBufferAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool=d->pool,.level=VK_COMMAND_BUFFER_LEVEL_SECONDARY,.commandBufferCount=1};
   assert(d->runtime.device->vk.dispatch_table.AllocateCommandBuffers(d->dev,&ai,&child)==VK_SUCCESS);
   VkCommandBufferInheritanceInfo ii={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
   VkCommandBufferBeginInfo ci={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,.pInheritanceInfo=&ii};
   for (unsigned failure=1;failure<=2;failure++) {
      assert(loonggpu_BeginCommandBuffer(child,&ci)==VK_SUCCESS);
      bind_dispatch(&f,child,1,4,0xcc000002,0,0,0);
      loonggpu_CmdDispatch(child,3,1,1); loonggpu_CmdDispatch(child,4,1,1);
      assert(loonggpu_EndCommandBuffer(child)==VK_SUCCESS);
      bind_dispatch(&f,d->cmd,0,3,0xcc000001,0,0,0); loonggpu_CmdDispatch(d->cmd,1,1,1);
      assert(a.count==3); first=primary->commands;
      a.fail_at=a.calls+failure; loonggpu_CmdExecuteCommands(d->cmd,1,&child);
      assert(loonggpu_EndCommandBuffer(d->cmd)==VK_ERROR_OUT_OF_HOST_MEMORY);
      assert(primary->commands==first && a.count==3+failure-1);
      struct loonggpu_recorded_command *source=loonggpu_cmd_buffer_from_handle(child)->commands;
      assert(source && source->next && !source->next->next);
      if (failure==2) assert(first->next!=source && first->next->dispatch.group_count[0]==3);
      a.fail_at=0;
      assert(loonggpu_BeginCommandBuffer(d->cmd,&bi)==VK_SUCCESS && a.count==2);
      assert(d->runtime.device->vk.dispatch_table.ResetCommandBuffer(child,0)==VK_SUCCESS && !a.count);
   }
   for (unsigned kind=0;kind<5;kind++) {
      bind_dispatch(&f,d->cmd,0,3,0xcc000003,0,0,0);
      if (kind==0) loonggpu_CmdDispatch(d->cmd,UINT32_MAX,1,1);
      if (kind==1) loonggpu_CmdDispatchIndirect(d->cmd,d->args,UINT64_MAX-3);
      if (kind==2) loonggpu_CmdDispatchIndirect(d->cmd,d->args,2);
      if (kind==3) loonggpu_CmdDispatchIndirect(d->cmd,d->args,loonggpu_buffer_from_handle(d->args)->size-8);
      if (kind==4) { primary->rendering_active=true; loonggpu_CmdDispatch(d->cmd,1,1,1); }
      assert(!a.count && !primary->commands && loonggpu_EndCommandBuffer(d->cmd)!=VK_SUCCESS);
      assert(loonggpu_BeginCommandBuffer(d->cmd,&bi)==VK_SUCCESS);
   }
   primary->vk.pool->alloc=a.parent;
   dispatch_finish(&f,before);
   puts("PASS command storage: append OOM, both secondary-node copy failures, retained primary prefix, independent reset/free ownership, indirect range/alignment and grid overflow rejection");
}

static void partial_submit_failure(void)
{
   unsigned before=fd_count(); struct dispatch_fixture f; dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;
   unsigned references=caller_bo_references(d->runtime.core.ws);
   for (unsigned i=0;i<2;i++) {
      bind_dispatch(&f,d->cmd,i,i+3,0xcd000001+i,0,256,512);
      loonggpu_CmdDispatch(d->cmd,i+1,1,1);
      expect_compute(i,i+3,0xcd000001+i,i+1,1,1,0,256,512,0);
   }
   uint32_t tail=0x98765432; loonggpu_CmdUpdateBuffer(d->cmd,d->args,512,4,&tail);
   assert(loonggpu_EndCommandBuffer(d->cmd)==VK_SUCCESS);
   exec_capture_hook=observe_dispatch; model_fail_exec=2;
   VkFence fence=draw_submit(d,VK_NULL_HANDLE);
   assert(loonggpu_WaitForFences(d->dev,1,&fence,true,3000000000)==VK_ERROR_DEVICE_LOST);
   /* Idle must observe live queues. vk_queue_finish removes their device links. */
   assert(loonggpu_DeviceWaitIdle(d->dev)==VK_ERROR_DEVICE_LOST);
   runtime_finish_queues(&d->runtime);
   assert(observed_commands==2 && model_accepted==1 && !starts && !read32(device_bytes[0]+512));
   /* Accepted work is pooled on its queue now: drop those pools so the count
    * measures what the failed submission left behind, not the BOs the accepted
    * one legitimately keeps for the next submit. */
   for (uint32_t q = 0; q < d->runtime.device->queue_count; q++) {
      for (unsigned a = 0; a < LOONGGPU_GFX_ARENA_SLOTS; a++) {
         loonggpu_vk_bo_destroy(&d->runtime.core, d->runtime.device->queues[q].gfx_arenas[a]);
         d->runtime.device->queues[q].gfx_arenas[a] = NULL;
      }
      for (unsigned a = 0; a < LOONGGPU_COMPUTE_ARENA_SLOTS; ++a) {
         loonggpu_vk_bo_destroy(&d->runtime.core, d->runtime.device->queues[q].compute_arena[a]);
         d->runtime.device->queues[q].compute_arena[a] = NULL;
      }
   }
   assert(caller_bo_references(d->runtime.core.ws)==references);
   loonggpu_DestroyFence(d->dev,fence,NULL);
   dispatch_finish(&f,before);
   puts("PASS partial compute admission: first accepted job remains owned, second rejection loses queue, trailing transfer/signals do not execute, teardown frees rejected resources");
}

static void dispatch_indirect_failure(unsigned mode)
{
   unsigned before=fd_count(); struct dispatch_fixture f; dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;
   bind_dispatch(&f,d->cmd,1,4,0xce000001,0,256,512);
   loonggpu_CmdDispatchIndirect(d->cmd,d->args,64);
   uint32_t tail=0x87654321;
   loonggpu_CmdUpdateBuffer(d->cmd,d->args,512,4,&tail);
   assert(loonggpu_EndCommandBuffer(d->cmd)==VK_SUCCESS);
   VkDispatchIndirectCommand args={mode==2 ? UINT32_MAX : 1,1,1};
   memcpy(device_bytes[0]+64,&args,sizeof(args));
   if (mode==0) start_fail=1;
   if (mode==1) end_fail=1;
   if (mode==3) lose_on_start=true;
   exec_capture_hook=observe_dispatch;
   VkFence fence=draw_submit(d,VK_NULL_HANDLE);
   assert(loonggpu_WaitForFences(d->dev,1,&fence,true,3000000000)==VK_ERROR_DEVICE_LOST);
   assert(loonggpu_DeviceWaitIdle(d->dev)==VK_ERROR_DEVICE_LOST);
   runtime_finish_queues(&d->runtime);
   assert(!observed_commands && !model_accepted && !read32(device_bytes[0]+512));
   assert(starts==1 && ends==(mode==0 ? 0 : 1));
   if (mode==1) assert(d->runtime.core.ws->failed_cpu_leases && loonggpu_winsys_error(d->runtime.core.ws));
   loonggpu_DestroyFence(d->dev,fence,NULL);
   dispatch_finish(&f,before);
   printf("PASS DispatchIndirect failure %u: START/END/grid-overflow/runtime-loss rejection, no GPU or tail side effects, lease and FD cleanup\n",mode);
}

#ifndef LOONGGPU_TEST_COMMAND_STORAGE
int main(void)
{
   alarm(35); setbuf(stdout,NULL);
   mixed_order(false); mixed_order(true); dispatch_burst();
   indirect_late_and_repeat(); pending_compute_producer(); recording_oom_bounds(); partial_submit_failure();
   for (unsigned mode=0;mode<4;mode++) dispatch_indirect_failure(mode);
   return 0;
}

#endif
