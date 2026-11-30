/* SPDX-License-Identifier: MIT */
/* Actual Vulkan object/VA/MAP failure handling; no GPU fault injection. */
#define LOONGGPU_TEST_WITH_BINDING_ERRORS
#include "test_loonggpu_bo_errors.c"

static void pool_baseline(void)
{
   unsigned before=fd_count(); struct runtime_fixture f; VkDevice dev=memory_init(&f);
   VkDescriptorPoolSize size={VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,2};
   VkDescriptorPoolCreateInfo ci={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets=2,.poolSizeCount=1,.pPoolSizes=&size};
   VkDescriptorPool pool=(VkDescriptorPool)(uintptr_t)1;
   create_error=EIO;
   assert(loonggpu_CreateDescriptorPool(dev,&ci,NULL,&pool)==VK_SUCCESS);
   VkDescriptorSet set=(VkDescriptorSet)(uintptr_t)1;
   VkResult result=allocate_empty_set(dev,pool,&set);
   printf("pool GEM EIO: result=%d output=%p\n",result,(void *)set);
   assert(result==VK_ERROR_UNKNOWN && !set);
   loonggpu_DestroyDescriptorPool(dev,pool,NULL);
   create_error=0; memory_finish(&f,before);
}
static struct loonggpu_winsys *binding_ws;
static unsigned pool_stage, pool_target, pool_gems, pool_binds;
static int pool_error;
static void lose_on_bind(uint32_t done)
{
   (void)done;
   if (++pool_binds==pool_target) loonggpu_winsys_set_error(binding_ws,-EIO);
}
static int pool_gem(uint64_t size,uint64_t flags,uint32_t *handle)
{
   unsigned n=++pool_gems;
   if (pool_stage==1 && n==pool_target) return -pool_error;
   int ret=model_create(size,flags,handle); assert(!ret);
   if (pool_stage==0 && n+1==pool_target) fail_size=sizeof(struct loonggpu_bo);
   if (n==pool_target) {
      if (pool_stage==2) fail_size=sizeof(struct loonggpu_va);
      if (pool_stage==3) binding_ws->va_size=binding_ws->va_start;
      if (pool_stage==4) bind_error=-pool_error;
      if (pool_stage==5) map_error=pool_error;
      if (pool_stage>=7) fail_bind_preparation(pool_stage-7);
   }
   return 0;
}
static VkDescriptorPoolCreateInfo pool_info(VkDescriptorPoolSize *size)
{
   *size=(VkDescriptorPoolSize){VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,2};
   return (VkDescriptorPoolCreateInfo){.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets=2,.poolSizeCount=1,.pPoolSizes=size};
}
static void pool_case(unsigned stage,unsigned target,int failure)
{
   unsigned before=fd_count(); struct runtime_fixture f; VkDevice dev=memory_init(&f);
   struct loonggpu_winsys *ws=f.core.ws; binding_ws=ws;
   uint64_t va_limit=ws->va_size;
   pool_stage=stage;pool_target=target;pool_error=failure;pool_gems=pool_binds=0;
   uint32_t first=next_sync+1;
   VkDescriptorPoolSize size; VkDescriptorPoolCreateInfo ci=pool_info(&size);
   VkDescriptorPool pool=(VkDescriptorPool)(uintptr_t)1;
   if (stage==0 && target==1) fail_size=sizeof(struct loonggpu_bo);
   gem_create_hook=pool_gem;
   if (stage==6) bind_accepted_hook=lose_on_bind;
   VkResult expected=VK_ERROR_UNKNOWN;
   if (stage==0 || stage==2 || stage>=7 || (stage==5 && failure==ENOMEM)) expected=VK_ERROR_OUT_OF_HOST_MEMORY;
   if (stage==3 || ((stage==1 || stage==4) && (failure==ENOMEM || failure==ENOSPC))) expected=VK_ERROR_OUT_OF_DEVICE_MEMORY;
   /* Only device-level errno and the explicit loss hook stick; a single
    * timeout or validation errno is an exact operation/admission result. */
   bool device_loss = stage==6 ||
      ((stage==1 || stage==4 || stage==5) && (failure==EIO || failure==ENODEV));
   assert(loonggpu_CreateDescriptorPool(dev,&ci,NULL,&pool)==VK_SUCCESS);
   VkDescriptorSet set=(VkDescriptorSet)(uintptr_t)1;
   VkResult result=allocate_empty_set(dev,pool,&set);
   printf("pool stage=%u target=%u errno=%d result=%d expected=%d\n",stage,target,failure,result,expected);
   assert(result==expected && !set && !fail_size);
   assert(!!loonggpu_winsys_error(ws)==device_loss);
   /* No object may escape while accepted MAP jobs still own its storage. */
   pthread_mutex_lock(&ws->lock);
   for (struct loonggpu_bo *bo=ws->bos;bo;bo=bo->next) {
      assert(!bo->references);
      assert(bo->resource_references || bo->retiring);
   }
   pthread_mutex_unlock(&ws->lock);
   if ((stage==5 && device_loss) || stage==6) assert(ws->resources && created>closed);
   if (stage==5 && !device_loss) {
      /* MAPs accepted before mmap failed: retire them so the boundary can
       * report its non-sticky result and the caller's owners are released. */
      assert(ws->resources);
      drain_maps(first,next_sync); drain_idle_retirement(ws);
   }
   clear_bind_preparation_failure();
   gem_create_hook=model_create; bind_error=map_error=0; bind_accepted_hook=NULL; ws->va_size=va_limit;
   if (!device_loss) {
      drain_maps(first,next_sync);drain_idle_retirement(ws);
      assert(!ws->bos && !ws->vas && closed==created);
      first=next_sync+1;
      assert(allocate_empty_set(dev,pool,&set)==VK_SUCCESS && set);
      struct loonggpu_descriptor_pool *p=loonggpu_descriptor_pool_from_handle(pool);
      assert(p->table_map && p->null_page->map);
      for (unsigned i=0;i<16384;i++) assert(((uint8_t *)p->null_page->map)[i]==0);
      loonggpu_DestroyDescriptorPool(dev,pool,NULL);
      drain_maps(first,next_sync);drain_idle_retirement(ws);
   } else {
      unsigned count=created;
      assert(allocate_empty_set(dev,pool,&set)==VK_ERROR_UNKNOWN && !set);
      loonggpu_DestroyDescriptorPool(dev,pool,NULL);
      assert(created==count);
   }
   memory_finish(&f,before); assert(created==closed);
}
static void pool_host_allocator(unsigned fail)
{
   unsigned before=fd_count();struct runtime_fixture f;VkDevice dev=memory_init(&f);
   struct allocation_owner owner={.fail_at=fail};
   VkAllocationCallbacks cb={.pUserData=&owner,.pfnAllocation=memory_alloc,
      .pfnReallocation=memory_realloc,.pfnFree=memory_free};
   VkDescriptorPoolSize size;VkDescriptorPoolCreateInfo ci=pool_info(&size);
   VkDescriptorPool pool=(VkDescriptorPool)(uintptr_t)1;
   uint32_t first=next_sync+1;
   assert(loonggpu_CreateDescriptorPool(dev,&ci,&cb,&pool)==VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(!pool && !owner.live && owner.calls==fail && !loonggpu_winsys_error(f.core.ws));
   drain_maps(first,next_sync);drain_idle_retirement(f.core.ws);
   memory_finish(&f,before);assert(created==closed);
   printf("PASS pool Vulkan allocator failure=%u: exact callback cleanup\n",fail);
}
static void *VKAPI_PTR late_pool_alloc(void *data,size_t size,size_t align,VkSystemAllocationScope scope)
{
   void *ptr=memory_alloc(data,size,align,scope);
   if (((struct allocation_owner *)data)->calls==3 && ptr)
      loonggpu_winsys_set_error(binding_ws,-EIO);
   return ptr;
}
static void pool_late_loss(void)
{
   unsigned before=fd_count();struct runtime_fixture f;VkDevice dev=memory_init(&f);
   binding_ws=f.core.ws;
   struct allocation_owner owner={0};
   VkAllocationCallbacks cb={.pUserData=&owner,.pfnAllocation=late_pool_alloc,
      .pfnReallocation=memory_realloc,.pfnFree=memory_free};
   VkDescriptorPoolSize size;VkDescriptorPoolCreateInfo ci=pool_info(&size);
   VkDescriptorPool pool=(VkDescriptorPool)(uintptr_t)1;
   assert(loonggpu_CreateDescriptorPool(dev,&ci,&cb,&pool)==VK_ERROR_UNKNOWN);
   assert(!pool && !owner.live && owner.calls==3 && !f.core.ws->resources && !created);
   memory_finish(&f,before);assert(created==closed);
   puts("PASS pool loss after final host allocation: no publication, callbacks balanced, no MAP");
}
static void object_bind(bool image,unsigned stage,int failure)
{
   unsigned before=fd_count();struct runtime_fixture f;VkDevice dev=memory_init(&f);
   struct loonggpu_winsys *ws=f.core.ws;binding_ws=ws;
   VkDeviceMemory memory;assert(allocate(&f,32768,1,0,0,-1,NULL,&memory)==VK_SUCCESS);
   struct loonggpu_device_memory *mem=loonggpu_device_memory_from_handle(memory);
   memset(mem->map,0x43,32768);
   VkBuffer buffer=VK_NULL_HANDLE;VkImage img=VK_NULL_HANDLE;
   if (!image) buffer=make_buffer(dev,0);
   else {
      VkImageCreateInfo ci={.sType=VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,.imageType=VK_IMAGE_TYPE_2D,
         .format=VK_FORMAT_R8G8B8A8_UNORM,.extent={4,1,1},.mipLevels=1,.arrayLayers=1,
         .samples=VK_SAMPLE_COUNT_1_BIT,.tiling=VK_IMAGE_TILING_LINEAR,.usage=VK_IMAGE_USAGE_TRANSFER_DST_BIT};
      assert(loonggpu_CreateImage(dev,&ci,NULL,&img)==VK_SUCCESS);
   }
   uint32_t old_sync=next_sync;unsigned old_binds=native_binds;uint64_t va_limit=ws->va_size;
   VkResult expected=VK_ERROR_UNKNOWN;
   if (stage==0) {fail_size=sizeof(struct loonggpu_va);expected=VK_ERROR_OUT_OF_HOST_MEMORY;}
   if (stage==1) {ws->va_size=ws->va_start;expected=VK_ERROR_OUT_OF_DEVICE_MEMORY;}
   if (stage==2) {bind_error=-failure;if (failure==ENOMEM || failure==ENOSPC) expected=VK_ERROR_OUT_OF_DEVICE_MEMORY;}
   if (stage==3) loonggpu_winsys_set_error(ws,-EIO);
   if (stage==4) {pool_binds=0;pool_target=1;bind_accepted_hook=lose_on_bind;}
   if (stage>=5) {fail_bind_preparation(stage-5);expected=VK_ERROR_OUT_OF_HOST_MEMORY;}
   bool device_loss = stage==3 || stage==4 ||
      (stage==2 && (failure==EIO || failure==ENODEV));
   VkResult result=image?loonggpu_BindImageMemory(dev,img,memory,0):loonggpu_BindBufferMemory(dev,buffer,memory,0);
   printf("bind image=%u stage=%u errno=%d result=%d expected=%d\n",image,stage,failure,result,expected);
   assert(result==expected && !fail_size);
   if (image) assert(!loonggpu_image_from_handle(img)->memory && !loonggpu_image_from_handle(img)->va_token);
   else assert(!loonggpu_buffer_from_handle(buffer)->memory && !loonggpu_buffer_from_handle(buffer)->va_token);
   for (unsigned i=0;i<32768;i++) assert(((uint8_t *)mem->map)[i]==0x43);
   if (stage==0 || stage==1 || stage==3) assert(old_sync==next_sync && old_binds==native_binds);
   assert(!!loonggpu_winsys_error(ws)==device_loss);
   if (stage>=5) assert(native_binds==old_binds);
   clear_bind_preparation_failure();
   ws->va_size=va_limit;bind_error=0;bind_accepted_hook=NULL;
   if (expected!=VK_ERROR_UNKNOWN) {
      assert(!ws->vas && !ws->resources);
      result=image?loonggpu_BindImageMemory(dev,img,memory,0):loonggpu_BindBufferMemory(dev,buffer,memory,0);
      assert(result==VK_SUCCESS);
      signal_job(next_sync,1,0);await_destroy(next_sync);
   }
   if (image) loonggpu_DestroyImage(dev,img,NULL);else loonggpu_DestroyBuffer(dev,buffer,NULL);
   loonggpu_FreeMemory(dev,memory,NULL);
   if (stage==4) assert(ws->resources && ws->bos && !closed);
   memory_finish(&f,before);assert(created==closed);
}
int main(int argc,char **argv)
{
   (void)argv;alarm(60);setbuf(stdout,NULL);
   if (argc==2) {pool_baseline();return 0;}
   const int errors[]={ENOMEM,ENOSPC,EIO,ENODEV,ETIMEDOUT,EINVAL};
   {
      const unsigned target=1; /* The null descriptor page is the GPU allocation. */
      for (unsigned stage=7;stage<13;stage++) pool_case(stage,target,ENOMEM);
      pool_case(0,target,ENOMEM);pool_case(2,target,ENOMEM);pool_case(3,target,ENOSPC);pool_case(6,target,EIO);
      for (unsigned stage=1;stage<=5;stage++) {
         if (stage==2 || stage==3) continue;
         for (unsigned e=0;e<ARRAY_SIZE(errors);e++) {
            if (stage==5 && errors[e]==ENOSPC) continue;
            pool_case(stage,target,errors[e]);
         }
      }
   }
   pool_host_allocator(1);pool_host_allocator(2);pool_host_allocator(3);pool_late_loss();
   for (unsigned image=0;image<2;image++) {
      for (unsigned stage=5;stage<11;stage++) object_bind(image,stage,ENOMEM);
      object_bind(image,0,ENOMEM);object_bind(image,1,ENOSPC);
      object_bind(image,3,EIO);object_bind(image,4,EIO);
      for (unsigned e=0;e<ARRAY_SIZE(errors);e++) object_bind(image,2,errors[e]);
   }
   puts("PASS descriptor storage and Buffer/Image binding: stage errors, no invalid VA submit, retry and retained MAP lifetime");
   return 0;
}
