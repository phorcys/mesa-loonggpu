/* SPDX-License-Identifier: MIT */
/* Actual recorder/queue worker and CPU cache leases; GPU/DRM/exporter modeled.
 * The oracle uses explicit pixel encodings and an independent weighted sum,
 * never the production Mesa format conversion routines. */
#define LOONGGPU_TEST_CACHE_BYTES 131072
#define LOONGGPU_TEST_MAPPED_MEMORY
#include "test_loonggpu_cpu_access.c"
#include <math.h>

struct blit_fixture {
   struct runtime_fixture runtime;
   unsigned before;
   VkDevice dev;
   VkDeviceMemory memory[2];
   VkImage image[2];
   VkCommandPool pool;
   VkCommandBuffer cmd;
};
static const VkImageSubresourceLayers blit_layer = {
   .aspectMask=VK_IMAGE_ASPECT_COLOR_BIT, .layerCount=1,
};
static VkImageBlit blit_region(int sx0,int sy0,int sx1,int sy1,int dx0,int dy0,int dx1,int dy1)
{
   return (VkImageBlit){.srcSubresource=blit_layer,.dstSubresource=blit_layer,
      .srcOffsets={{sx0,sy0,0},{sx1,sy1,1}},.dstOffsets={{dx0,dy0,0},{dx1,dy1,1}}};
}
static void blit_begin(struct blit_fixture *f)
{
   VkCommandBufferBeginInfo bi={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
   assert(loonggpu_BeginCommandBuffer(f->cmd,&bi)==VK_SUCCESS);
}
static void blit_init_images(struct blit_fixture *f, VkFormat src, VkFormat dst,
                             unsigned w, unsigned h, VkSampleCountFlagBits samples,
                             VkImageTiling tiling)
{
   memset(f,0,sizeof(*f));f->before=fd_count();f->dev=cache_init(&f->runtime);
   VkFormat formats[]={src,dst};
   for(unsigned i=0;i<2;i++) {
      const VkExternalMemoryHandleTypeFlagBits type = tiling == VK_IMAGE_TILING_LINEAR &&
         vk_format_is_depth_or_stencil(formats[i]) ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT :
                                                    VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
      assert(allocate(&f->runtime,131072,1,type,0,-1,NULL,&f->memory[i])==VK_SUCCESS);
      int fd;assert(export_memory(&f->runtime,f->memory[i],type,&fd)==VK_SUCCESS);close(fd);
      VkExternalMemoryImageCreateInfo ex={.sType=VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
         .handleTypes=type};
      VkImageCreateInfo ci={.sType=VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,.pNext=&ex,
         .imageType=VK_IMAGE_TYPE_2D,.format=formats[i],.extent={w,h,1},.mipLevels=1,.arrayLayers=1,
         .samples=samples,.tiling=tiling,
         .usage=VK_IMAGE_USAGE_TRANSFER_SRC_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT};
      setenv("LOONGGPU_TEX_PITCH",i?"16":"12",1);
      assert(loonggpu_CreateImage(f->dev,&ci,NULL,&f->image[i])==VK_SUCCESS);
      unsetenv("LOONGGPU_TEX_PITCH");
      uint32_t done=next_sync+1;
      assert(loonggpu_BindImageMemory(f->dev,f->image[i],f->memory[i],16384)==VK_SUCCESS);
      signal_job(done,1,0);await_destroy(done);
      memset(device_bytes[i],i?0x5a:0xa5,131072);
      memset(loonggpu_device_memory_from_handle(f->memory[i])->map,0xcc,131072);
   }
   expected_access[0]=DMA_BUF_SYNC_READ;expected_access[1]=DMA_BUF_SYNC_RW;
   VkCommandPoolCreateInfo pci={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
   assert(f->runtime.device->vk.dispatch_table.CreateCommandPool(f->dev,&pci,NULL,&f->pool)==VK_SUCCESS);
   VkCommandBufferAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool=f->pool,.commandBufferCount=1};
   assert(f->runtime.device->vk.dispatch_table.AllocateCommandBuffers(f->dev,&ai,&f->cmd)==VK_SUCCESS);
   blit_begin(f);
}

static void blit_init(struct blit_fixture *f, VkFormat src, VkFormat dst,
                      unsigned w, unsigned h)
{
   blit_init_images(f, src, dst, w, h, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_LINEAR);
}
static uint8_t *blit_pixel(struct blit_fixture *f,unsigned image,unsigned x,unsigned y)
{
   struct loonggpu_image *im=loonggpu_image_from_handle(f->image[image]);
   uint32_t bytes;assert(loonggpu_format_block_size(im->vk.format,&bytes));
   return device_bytes[image]+im->offset+y*im->row_pitch+x*bytes;
}

static void blit_record(struct blit_fixture *f,VkCommandBuffer cmd,VkImageBlit region,VkFilter filter,bool api2)
{
   if(api2) {
      VkImageBlit2 r={.sType=VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
         .srcSubresource=region.srcSubresource,.dstSubresource=region.dstSubresource};
      memcpy(r.srcOffsets,region.srcOffsets,sizeof(r.srcOffsets));
      memcpy(r.dstOffsets,region.dstOffsets,sizeof(r.dstOffsets));
      VkBlitImageInfo2 info={.sType=VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
         .srcImage=f->image[0],.srcImageLayout=VK_IMAGE_LAYOUT_GENERAL,
         .dstImage=f->image[1],.dstImageLayout=VK_IMAGE_LAYOUT_GENERAL,
         .regionCount=1,.pRegions=&r,.filter=filter};
      loonggpu_CmdBlitImage2(cmd,&info);
   } else loonggpu_CmdBlitImage(cmd,f->image[0],VK_IMAGE_LAYOUT_GENERAL,f->image[1],VK_IMAGE_LAYOUT_GENERAL,1,&region,filter);
}
static void blit_submit(struct blit_fixture *f,bool wait_input)
{
   VkFence fence=runtime_fence(&f->runtime);
   VkSemaphore wait=runtime_sem(&f->runtime,true,0);
   VkCommandBufferSubmitInfo cb={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,.commandBuffer=f->cmd};
   VkSemaphoreSubmitInfo wi={.sType=VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore=wait,.value=7,.stageMask=VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
   VkSubmitInfo2 submit={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO_2,.commandBufferInfoCount=1,.pCommandBufferInfos=&cb,
      .waitSemaphoreInfoCount=wait_input?1:0,.pWaitSemaphoreInfos=&wi};
   unsigned before_complete=complete_waits;
   assert(f->runtime.device->vk.dispatch_table.QueueSubmit2(loonggpu_queue_to_handle(&f->runtime.queues[0]),1,&submit,fence)==VK_SUCCESS);
   if(wait_input) {
      await_counter(&pending_waits,1);assert(!starts && !ends);
      pthread_mutex_lock(&model_lock);
      unsigned pending=++node_count;model_set(runtime_sem_handle(wait),7,pending);
      pthread_cond_broadcast(&model_changed);pthread_mutex_unlock(&model_lock);
      await_counter(&complete_waits,before_complete+1);assert(!starts && !ends);
      pthread_mutex_lock(&model_lock);nodes[pending].complete=true;
      model_progress();pthread_cond_broadcast(&model_changed);pthread_mutex_unlock(&model_lock);
   }
   assert(loonggpu_WaitForFences(f->dev,1,&fence,true,3000000000)==VK_SUCCESS);
   assert(loonggpu_DeviceWaitIdle(f->dev)==VK_SUCCESS);
   loonggpu_DestroyFence(f->dev,fence,NULL);loonggpu_DestroySemaphore(f->dev,wait,NULL);
}
static void blit_finish(struct blit_fixture *f)
{
   f->runtime.device->vk.dispatch_table.DestroyCommandPool(f->dev,f->pool,NULL);
   for(unsigned i=0;i<2;i++) {
      loonggpu_DestroyImage(f->dev,f->image[i],NULL);loonggpu_FreeMemory(f->dev,f->memory[i],NULL);
   }
   memory_finish(&f->runtime,f->before);active=NULL;
}
static uint64_t depth_4x_pixel_offset(const struct loonggpu_image *image,
                                     unsigned x, unsigned y, unsigned texel_bytes)
{
   static const unsigned tile_index[4][4] = {
      {0, 1, 4, 5}, {2, 3, 6, 7}, {8, 9, 12, 13}, {10, 11, 14, 15},
   };
   const uint64_t tiles_per_row = image->row_pitch / (4 * texel_bytes);
   const uint64_t tile = (y / 4) * tiles_per_row + x / 4;
   return image->offset + (tile * 16 + tile_index[y % 4][x % 4]) * 4 * texel_bytes;
}

static void copy_msaa_stencil_aspect(VkFormat format, unsigned texel_bytes,
                                    unsigned stencil_offset)
{
   struct blit_fixture f;
   blit_init_images(&f, format, format,
                    13, 9, VK_SAMPLE_COUNT_4_BIT, VK_IMAGE_TILING_OPTIMAL);
   const struct loonggpu_image *src = loonggpu_image_from_handle(f.image[0]);
   const struct loonggpu_image *dst = loonggpu_image_from_handle(f.image[1]);
   const VkImageSubresourceLayers stencil = {
      .aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT, .layerCount = 1,
   };
   const VkImageCopy copy = {
      .srcSubresource = stencil, .srcOffset = {3, 2, 0},
      .dstSubresource = stencil, .dstOffset = {5, 3, 0},
      .extent = {7, 5, 1},
   };
   uint8_t expected[LOONGGPU_TEST_CACHE_BYTES];
   memcpy(expected, device_bytes[1], sizeof(expected));
   for (unsigned y = 0; y < copy.extent.height; y++) {
      for (unsigned x = 0; x < copy.extent.width; x++) {
         const uint64_t from = depth_4x_pixel_offset(src, copy.srcOffset.x + x,
                                                     copy.srcOffset.y + y, texel_bytes);
         const uint64_t to = depth_4x_pixel_offset(dst, copy.dstOffset.x + x,
                                                   copy.dstOffset.y + y, texel_bytes);
         for (unsigned sample = 0; sample < 4; sample++) {
            const uint8_t value = (y * copy.extent.width + x) * 4 + sample;
            const unsigned stencil_byte = sample * texel_bytes + stencil_offset;
            device_bytes[0][from + stencil_byte] = value;
            expected[to + stencil_byte] = value;
         }
      }
   }

   loonggpu_CmdCopyImage(f.cmd, f.image[0], VK_IMAGE_LAYOUT_GENERAL,
                        f.image[1], VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
   assert(loonggpu_EndCommandBuffer(f.cmd) == VK_SUCCESS);
   blit_submit(&f, false);
   assert(!memcmp(device_bytes[1], expected, sizeof(expected)));
   blit_finish(&f);
}

static float grid_value(unsigned x,unsigned y)
{
   return (float)(x*x+7*y*y+3*x*y)/16.0f-2.0f;
}
static void transform_matrix(void)
{
   unsigned cases=0;
   /* All 16 independent source/destination X/Y orientations, each filter,
    * both magnification and minification, and both API entrypoints. */
   for(unsigned mode=0;mode<16;mode++)
   for(unsigned linear=0;linear<2;linear++)
   for(unsigned shrink=0;shrink<2;shrink++) {
      struct blit_fixture f;blit_init(&f,VK_FORMAT_R32_SFLOAT,VK_FORMAT_R32_SFLOAT,7,6);
      float values[6][7];
      for(unsigned y=0;y<6;y++) for(unsigned x=0;x<7;x++) {
         values[y][x]=grid_value(x,y);memcpy(blit_pixel(&f,0,x,y),&values[y][x],4);
      }
      VkImageBlit r=shrink?blit_region(1,1,7,6,2,2,4,4):blit_region(2,2,4,4,1,1,7,6);
      for(unsigned axis=0;axis<2;axis++) {
         if(mode&(1u<<axis)) {int32_t *a=axis?&r.srcOffsets[0].y:&r.srcOffsets[0].x;
            int32_t *b=axis?&r.srcOffsets[1].y:&r.srcOffsets[1].x;int32_t v=*a;*a=*b;*b=v;}
         if(mode&(4u<<axis)) {int32_t *a=axis?&r.dstOffsets[0].y:&r.dstOffsets[0].x;
            int32_t *b=axis?&r.dstOffsets[1].y:&r.dstOffsets[1].x;int32_t v=*a;*a=*b;*b=v;}
      }
      uint8_t expected[131072],original[131072];memcpy(expected,device_bytes[1],sizeof(expected));
      memcpy(original,device_bytes[0],sizeof(original));
      struct loonggpu_image *im=loonggpu_image_from_handle(f.image[1]);
      for(int y=MIN2(r.dstOffsets[0].y,r.dstOffsets[1].y);y<MAX2(r.dstOffsets[0].y,r.dstOffsets[1].y);y++)
      for(int x=MIN2(r.dstOffsets[0].x,r.dstOffsets[1].x);x<MAX2(r.dstOffsets[0].x,r.dstOffsets[1].x);x++) {
         double u=(x+0.5-r.dstOffsets[0].x)/(r.dstOffsets[1].x-r.dstOffsets[0].x);
         double v=(y+0.5-r.dstOffsets[0].y)/(r.dstOffsets[1].y-r.dstOffsets[0].y);
         double sx=(1-u)*r.srcOffsets[0].x+u*r.srcOffsets[1].x;
         double sy=(1-v)*r.srcOffsets[0].y+v*r.srcOffsets[1].y;
         float want;
         if(!linear) want=values[CLAMP((int)floor(sy),0,5)][CLAMP((int)floor(sx),0,6)];
         else {
            /* Sum independent tent-kernel contributions across the full
             * source image, including clamped virtual edge samples. */
            double sum=0;
            int ix=(int)floor(sx-0.5),iy=(int)floor(sy-0.5);
            for(int j=iy;j<=iy+1;j++) for(int i=ix;i<=ix+1;i++)
               sum+=values[CLAMP(j,0,5)][CLAMP(i,0,6)]*(1-fabs(sx-0.5-i))*(1-fabs(sy-0.5-j));
            want=sum;
         }
         memcpy(expected+im->offset+y*im->row_pitch+x*4,&want,4);
      }
      blit_record(&f,f.cmd,r,linear?VK_FILTER_LINEAR:VK_FILTER_NEAREST,mode&1);
      assert(loonggpu_EndCommandBuffer(f.cmd)==VK_SUCCESS);blit_submit(&f,cases==0);
      /* Float arithmetic permits a few ulps; bytes outside the rectangle
       * (including row padding and both sides of the binding) must be exact. */
      for(int y=MIN2(r.dstOffsets[0].y,r.dstOffsets[1].y);y<MAX2(r.dstOffsets[0].y,r.dstOffsets[1].y);y++)
      for(int x=MIN2(r.dstOffsets[0].x,r.dstOffsets[1].x);x<MAX2(r.dstOffsets[0].x,r.dstOffsets[1].x);x++) {
         float got,want;uint8_t *at=expected+im->offset+y*im->row_pitch+x*4;
         memcpy(&got,blit_pixel(&f,1,x,y),4);memcpy(&want,at,4);
         assert(fabsf(got-want)<0.00001f);memcpy(at,&got,4);
      }
      assert(!memcmp(expected,device_bytes[1],sizeof(expected)));
      assert(!memcmp(original,device_bytes[0],sizeof(original)) && starts==2 && ends==2);
      blit_finish(&f);cases++;
   }
   printf("PASS blit transform matrix: %u signed rectangle/filter/scale cases, center mapping, nonzero origins, full backing canaries and pending input visibility\n",cases);
}
static void conversion_cases(void)
{
   const VkFormat formats[]={VK_FORMAT_R8_UNORM,VK_FORMAT_R8G8_UNORM,
      VK_FORMAT_R8G8B8A8_UNORM,VK_FORMAT_B8G8R8A8_UNORM,VK_FORMAT_A8B8G8R8_UNORM_PACK32,
      VK_FORMAT_R8G8B8A8_SRGB,VK_FORMAT_B8G8R8A8_SRGB,VK_FORMAT_A8B8G8R8_SRGB_PACK32,
      VK_FORMAT_R16_SFLOAT,VK_FORMAT_R16G16_SFLOAT,VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_R32_SFLOAT,VK_FORMAT_R32G32_SFLOAT,VK_FORMAT_R32G32B32A32_SFLOAT};
   for(unsigned n=0;n<ARRAY_SIZE(formats);n++) for(unsigned reverse=0;reverse<2;reverse++) {
      /* Two source pixels: black/white color, alpha 0/1. Their linear
       * midpoint is exactly 0.5 (sRGB byte 188, alpha remains byte 128). */
      struct blit_fixture f;blit_init(&f,reverse?VK_FORMAT_R32G32B32A32_SFLOAT:formats[n],
         reverse?formats[n]:VK_FORMAT_R32G32B32A32_SFLOAT,2,1);
      for(unsigned x=0;x<2;x++) {
         if(reverse) {float v[4]={x,x,x,x};memcpy(blit_pixel(&f,0,x,0),v,16);}
         else {
            uint8_t *p=blit_pixel(&f,0,x,0);uint32_t bytes;
            assert(loonggpu_format_block_size(formats[n],&bytes));
            if(n<=7) memset(p,x?255:0,bytes);
            else if(n<=10) {uint16_t v=x?0x3c00:0;for(unsigned c=0;c<bytes/2;c++)memcpy(p+c*2,&v,2);}
            else {float v=x;for(unsigned c=0;c<bytes/4;c++)memcpy(p+c*4,&v,4);}
         }
      }
      uint8_t expected[131072];memcpy(expected,device_bytes[1],sizeof(expected));
      struct loonggpu_image *im=loonggpu_image_from_handle(f.image[1]);uint8_t *out=expected+im->offset;
      if(!reverse) {
         unsigned channels=(n==0||n==8||n==11)?1:(n==1||n==9||n==12)?2:4;
         float v[4]={0,0,0,1};for(unsigned c=0;c<channels;c++)v[c]=0.5f;memcpy(out,v,16);
      } else {
         uint32_t bytes;assert(loonggpu_format_block_size(formats[n],&bytes));
         if(n<=7) {memset(out,n>=5?188:128,bytes);if(bytes==4)out[3]=128;}
         else if(n<=10) {uint16_t v=0x3800;for(unsigned c=0;c<bytes/2;c++)memcpy(out+c*2,&v,2);}
         else {float v=0.5f;for(unsigned c=0;c<bytes/4;c++)memcpy(out+c*4,&v,4);}
      }
      blit_record(&f,f.cmd,blit_region(0,0,2,1,0,0,1,1),VK_FILTER_LINEAR,n&1);
      assert(loonggpu_EndCommandBuffer(f.cmd)==VK_SUCCESS);blit_submit(&f,false);
      assert(!memcmp(expected,device_bytes[1],sizeof(expected)));blit_finish(&f);
   }
   /* Channel order and sRGB decode use nontrivial, independently calculated
    * values as well as the black/white interpolation cases above. */
   for(unsigned srgb=0;srgb<2;srgb++) for(unsigned linear=0;linear<2;linear++) {
      struct blit_fixture f;blit_init(&f,srgb?VK_FORMAT_B8G8R8A8_SRGB:VK_FORMAT_B8G8R8A8_UNORM,
         VK_FORMAT_R32G32B32A32_SFLOAT,2,1);
      uint8_t pixel[]={32,64,128,96},other[]={128,96,64,32};
      memcpy(blit_pixel(&f,0,0,0),pixel,4);memcpy(blit_pixel(&f,0,1,0),other,4);
      blit_record(&f,f.cmd,blit_region(0,0,linear?2:1,1,0,0,1,1),linear?VK_FILTER_LINEAR:VK_FILTER_NEAREST,srgb);
      assert(loonggpu_EndCommandBuffer(f.cmd)==VK_SUCCESS);blit_submit(&f,false);
      float got[4];memcpy(got,blit_pixel(&f,1,0,0),16);
      const unsigned order[]={2,1,0,3};
      for(unsigned c=0;c<4;c++) {double v=pixel[order[c]]/255.0;
         if(srgb&&c<3)v=v<=0.04045?v/12.92:pow((v+0.055)/1.055,2.4);
         if(linear) {double w=other[order[c]]/255.0;
            if(srgb&&c<3)w=w<=0.04045?w/12.92:pow((w+0.055)/1.055,2.4);
            v=(v+w)/2;}
         assert(fabs(got[c]-v)<0.00001);}
      blit_finish(&f);
   }
   puts("PASS typed color conversion: 14 normalized/half/float/sRGB formats in both directions, unequal texel sizes, missing channels, BGRA order, linear-light filtering and alpha");
}
static void integers_and_specials(void)
{
   for(unsigned sign=0;sign<2;sign++) for(unsigned channels=1;channels<=4;channels*=2) {
      VkFormat formats[2][3]={{VK_FORMAT_R32_UINT,VK_FORMAT_R32G32_UINT,VK_FORMAT_R32G32B32A32_UINT},
         {VK_FORMAT_R32_SINT,VK_FORMAT_R32G32_SINT,VK_FORMAT_R32G32B32A32_SINT}};
      struct blit_fixture f;blit_init(&f,formats[sign][channels==1?0:channels==2?1:2],formats[sign][2],3,1);
      uint32_t data[3][4]={{0xffffffff,0x80000000,0x7fffffff,0x12345678},
         {0x01000001,0xf0000001,0x76543210,0xdeadbeef},{0x7ffffffe,0x80000001,17,9}};
      for(unsigned x=0;x<3;x++)memcpy(blit_pixel(&f,0,x,0),data[x],channels*4);
      uint8_t expected[131072];memcpy(expected,device_bytes[1],sizeof(expected));
      struct loonggpu_image *im=loonggpu_image_from_handle(f.image[1]);
      uint32_t value[4]={0,0,0,1};memcpy(value,data[1],channels*4);memcpy(expected+im->offset,value,16);
      blit_record(&f,f.cmd,blit_region(0,0,3,1,0,0,1,1),VK_FILTER_NEAREST,sign);
      assert(loonggpu_EndCommandBuffer(f.cmd)==VK_SUCCESS);blit_submit(&f,false);
      assert(!memcmp(expected,device_bytes[1],sizeof(expected)));blit_finish(&f);
   }
   struct blit_fixture f;blit_init(&f,VK_FORMAT_R32_SFLOAT,VK_FORMAT_R32_SFLOAT,4,1);
   uint32_t bits[]={0x80000000,0x7f800000,0xff800000,0x7fc12345};
   memcpy(blit_pixel(&f,0,0,0),bits,sizeof(bits));
   blit_record(&f,f.cmd,blit_region(0,0,4,1,0,0,4,1),VK_FILTER_NEAREST,false);
   assert(loonggpu_EndCommandBuffer(f.cmd)==VK_SUCCESS);blit_submit(&f,false);
   assert(!memcmp(blit_pixel(&f,1,0,0),bits,sizeof(bits)));
   assert(f.runtime.device->vk.dispatch_table.ResetCommandBuffer(f.cmd,0)==VK_SUCCESS);blit_begin(&f);
   blit_record(&f,f.cmd,blit_region(0,0,3,1,0,0,3,1),VK_FILTER_LINEAR,true);
   assert(loonggpu_EndCommandBuffer(f.cmd)==VK_SUCCESS);blit_submit(&f,false);
   assert(!memcmp(blit_pixel(&f,1,0,0),bits,12));blit_finish(&f);
   puts("PASS integer/special values: exact signed/unsigned 32-bit channels above float precision, default channels, nearest NaN payload and linear 1:1 infinity/negative-zero preservation");
}
static void boundaries_and_secondary(void)
{
   struct blit_fixture f;blit_init(&f,VK_FORMAT_R32_SFLOAT,VK_FORMAT_R32_SFLOAT,4,4);
   for(unsigned y=0;y<4;y++)for(unsigned x=0;x<4;x++) {float v=x+4*y;memcpy(blit_pixel(&f,0,x,y),&v,4);}
   VkCommandBuffer child;VkCommandBufferAllocateInfo ai={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool=f.pool,.level=VK_COMMAND_BUFFER_LEVEL_SECONDARY,.commandBufferCount=1};
   assert(f.runtime.device->vk.dispatch_table.AllocateCommandBuffers(f.dev,&ai,&child)==VK_SUCCESS);
   VkCommandBufferBeginInfo bi={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .pInheritanceInfo=&(VkCommandBufferInheritanceInfo){.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO}};
   assert(loonggpu_BeginCommandBuffer(child,&bi)==VK_SUCCESS);
   blit_record(&f,child,blit_region(4,4,0,0,0,0,4,4),VK_FILTER_LINEAR,true);
   assert(loonggpu_EndCommandBuffer(child)==VK_SUCCESS);
   loonggpu_CmdExecuteCommands(f.cmd,1,&child);assert(f.runtime.device->vk.dispatch_table.ResetCommandBuffer(child,0)==VK_SUCCESS);
   assert(loonggpu_EndCommandBuffer(f.cmd)==VK_SUCCESS);blit_submit(&f,false);
   for(unsigned y=0;y<4;y++)for(unsigned x=0;x<4;x++) {float got;memcpy(&got,blit_pixel(&f,1,x,y),4);assert(got==15-x-4*y);}
   /* Re-execution reads current image bytes, not recording-time contents. */
   for(unsigned y=0;y<4;y++)for(unsigned x=0;x<4;x++) {float v=31-x-4*y;memcpy(blit_pixel(&f,0,x,y),&v,4);}
   blit_submit(&f,false);
   for(unsigned y=0;y<4;y++)for(unsigned x=0;x<4;x++) {float got;memcpy(&got,blit_pixel(&f,1,x,y),4);assert(got==16+x+4*y);}
   assert(f.runtime.device->vk.dispatch_table.ResetCommandBuffer(f.cmd,0)==VK_SUCCESS);blit_begin(&f);
   /* Degenerate destination is a no-op; degenerate source samples its point
    * and clamps at the full image edge. */
   blit_record(&f,f.cmd,blit_region(0,0,4,4,0,0,0,4),VK_FILTER_LINEAR,false);
   assert(!loonggpu_cmd_buffer_from_handle(f.cmd)->transfer_count);
   blit_record(&f,f.cmd,blit_region(4,4,4,4,0,0,4,4),VK_FILTER_LINEAR,false);
   assert(loonggpu_EndCommandBuffer(f.cmd)==VK_SUCCESS);blit_submit(&f,false);
   for(unsigned y=0;y<4;y++)for(unsigned x=0;x<4;x++) {float got;memcpy(&got,blit_pixel(&f,1,x,y),4);assert(got==16);}
   blit_finish(&f);
   puts("PASS recording/execution: secondary owns reversed regions after child reset, repeat observes new bytes, zero destination no-op and degenerate source edge clamp");
}
static void rejection_and_properties(void)
{
   for(unsigned mode=0;mode<10;mode++) {
      struct blit_fixture f;blit_init(&f,mode<3?VK_FORMAT_R32_UINT:VK_FORMAT_R32_SFLOAT,
         mode==0?VK_FORMAT_R32_SINT:mode==1?VK_FORMAT_R32_SFLOAT:mode==2?VK_FORMAT_R32_UINT:VK_FORMAT_R32_SFLOAT,4,4);
      VkImageBlit r=blit_region(0,0,4,4,0,0,4,4);
      if(mode==3)r.srcOffsets[0].x=INT32_MIN;
      if(mode==4)r.dstOffsets[1].x=INT32_MAX;
      if(mode==5)r.srcOffsets[1].y=5;
      if(mode==6)r.srcSubresource.aspectMask=VK_IMAGE_ASPECT_DEPTH_BIT;
      if(mode==7)r.dstSubresource.mipLevel=1;
      if(mode==8)r.srcSubresource.layerCount=2;
      VkFilter filter=mode==2?VK_FILTER_LINEAR:mode==9?VK_FILTER_CUBIC_EXT:VK_FILTER_NEAREST;
      blit_record(&f,f.cmd,r,filter,mode&1);
      assert(loonggpu_EndCommandBuffer(f.cmd)==VK_ERROR_UNKNOWN);
      assert(!loonggpu_cmd_buffer_from_handle(f.cmd)->transfer_count && !starts && !ends);
      blit_finish(&f);
   }
   unsigned supported=0;
   for(unsigned format=0;format<=VK_FORMAT_ASTC_12x12_SRGB_BLOCK;format++) {
      struct loonggpu_image_format_info info;bool color=loonggpu_format_image_info(format,&info);
      const bool depth = format == VK_FORMAT_D16_UNORM || format == VK_FORMAT_D32_SFLOAT ||
         format == VK_FORMAT_X8_D24_UNORM_PACK32 || format == VK_FORMAT_S8_UINT ||
         format == VK_FORMAT_D16_UNORM_S8_UINT || format == VK_FORMAT_D24_UNORM_S8_UINT ||
         format == VK_FORMAT_D32_SFLOAT_S8_UINT;
      const bool storage_atomics = format == VK_FORMAT_R32_UINT || format == VK_FORMAT_R32_SINT;
      assert(loonggpu_blit_format_supported(format) == (color || depth));
      VkFormatProperties3 ext={.sType=VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3,
         .linearTilingFeatures=UINT64_MAX,.optimalTilingFeatures=UINT64_MAX,.bufferFeatures=UINT64_MAX};
      VkFormatProperties2 props={.sType=VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,.pNext=&ext};
      loonggpu_GetPhysicalDeviceFormatProperties2(VK_NULL_HANDLE,format,&props);
      VkFormatFeatureFlags mask=VK_FORMAT_FEATURE_BLIT_SRC_BIT|VK_FORMAT_FEATURE_BLIT_DST_BIT;
      const bool expanded = loonggpu_format_uses_expanded_color(format);
      assert((props.formatProperties.linearTilingFeatures & mask) ==
             ((color || depth) && !expanded ? mask : 0));
      const VkFormatFeatureFlags2 unformatted = VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
                                                VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
      const VkFormatFeatureFlags2 storage_images =
         (props.formatProperties.linearTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) ? unformatted : 0;
      const VkFormatFeatureFlags2 storage_buffers =
         (props.formatProperties.bufferFeatures & VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT) ? unformatted : 0;
      assert(ext.linearTilingFeatures == (props.formatProperties.linearTilingFeatures | storage_images));
      assert(ext.bufferFeatures == (props.formatProperties.bufferFeatures | storage_buffers));
      if (format >= VK_FORMAT_A8B8G8R8_UNORM_PACK32 && format <= VK_FORMAT_A8B8G8R8_SRGB_PACK32) {
         const bool storage_rgba8 = format == VK_FORMAT_A8B8G8R8_UNORM_PACK32 ||
                                    format == VK_FORMAT_A8B8G8R8_SNORM_PACK32 ||
                                    format == VK_FORMAT_A8B8G8R8_UINT_PACK32 ||
                                    format == VK_FORMAT_A8B8G8R8_SINT_PACK32;
         assert(!!(ext.bufferFeatures & VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT) == storage_rgba8);
         assert(!!(ext.linearTilingFeatures & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT) == storage_rgba8);
         assert(!!(ext.optimalTilingFeatures & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT) == storage_rgba8);
      }
      assert(!(ext.bufferFeatures & ~(unformatted | VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT |
                                     VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT |
                                     VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT |
                                     VK_FORMAT_FEATURE_2_VERTEX_BUFFER_BIT)));
      assert(!!(ext.bufferFeatures & VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT) ==
             storage_atomics);
      assert(!(ext.linearTilingFeatures & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT));
      if (format >= VK_FORMAT_BC1_RGB_UNORM_BLOCK &&
          format <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK) {
         assert(ext.linearTilingFeatures == 0 && ext.bufferFeatures == 0);
         assert(ext.optimalTilingFeatures == (VK_FORMAT_FEATURE_BLIT_SRC_BIT |
                VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
                VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT));
      } else if (expanded) {
         const bool attachment = format == VK_FORMAT_R4G4B4A4_UNORM_PACK16 ||
                                 format == VK_FORMAT_B4G4R4A4_UNORM_PACK16;
         const bool filter = !vk_format_is_uint(format) && !vk_format_is_sint(format);
         assert(ext.linearTilingFeatures == 0);
         assert(ext.optimalTilingFeatures == (mask | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
                VK_FORMAT_FEATURE_TRANSFER_DST_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                (filter ? VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT : 0) |
                (attachment ? VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT : 0)));
      } else {
         const VkFormatFeatureFlags2 depth_sampling = depth && format != VK_FORMAT_S8_UINT ?
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT : 0;
         assert(ext.optimalTilingFeatures == (props.formatProperties.linearTilingFeatures |
                (depth ? VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT : 0) |
                depth_sampling | storage_images |
                ((depth_sampling || (ext.linearTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) ?
                   VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT : 0) |
                (storage_atomics ? VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT : 0)));
      }
      const bool linear = format == VK_FORMAT_R8G8B8A8_UNORM ||
         format == VK_FORMAT_B8G8R8A8_UNORM ||
         format == VK_FORMAT_A8B8G8R8_UNORM_PACK32 ||
         format == VK_FORMAT_R8G8B8A8_SRGB ||
         format == VK_FORMAT_B8G8R8A8_SRGB ||
         format == VK_FORMAT_A8B8G8R8_SRGB_PACK32 ||
         format == VK_FORMAT_R8_SRGB ||
         format == VK_FORMAT_R8G8_SRGB ||
         format == VK_FORMAT_R16_UNORM ||
         format == VK_FORMAT_R16_SNORM ||
         format == VK_FORMAT_R16G16_UNORM ||
         format == VK_FORMAT_R16G16_SNORM ||
         format == VK_FORMAT_R16G16B16A16_UNORM ||
         format == VK_FORMAT_R16G16B16A16_SNORM ||
         format == VK_FORMAT_R8G8B8A8_SNORM ||
         format == VK_FORMAT_A8B8G8R8_SNORM_PACK32 ||
         format == VK_FORMAT_R8_SNORM ||
         format == VK_FORMAT_R8G8_SNORM ||
         format == VK_FORMAT_B8G8R8A8_SNORM ||
         format == VK_FORMAT_B5G6R5_UNORM_PACK16 ||
         format == VK_FORMAT_R5G6B5_UNORM_PACK16 ||
         format == VK_FORMAT_A1R5G5B5_UNORM_PACK16 ||
         format == VK_FORMAT_R5G5B5A1_UNORM_PACK16 ||
         format == VK_FORMAT_B5G5R5A1_UNORM_PACK16 ||
         format == VK_FORMAT_R8_UNORM ||
         format == VK_FORMAT_R8G8_UNORM ||
         format == VK_FORMAT_R16_SFLOAT ||
         format == VK_FORMAT_R16G16_SFLOAT ||
         format == VK_FORMAT_R16G16B16A16_SFLOAT ||
         format == VK_FORMAT_R32_SFLOAT ||
         format == VK_FORMAT_R32G32_SFLOAT ||
         format == VK_FORMAT_R32G32B32_SFLOAT ||
         format == VK_FORMAT_R32G32B32A32_SFLOAT ||
         format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
         format == VK_FORMAT_A2R10G10B10_UNORM_PACK32 ||
         format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
         format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
      assert(!!(props.formatProperties.linearTilingFeatures &
                VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) == linear);
      supported+=color;
   }
   assert(!loonggpu_blit_format_supported(VK_FORMAT_UNDEFINED));
   printf("PASS admission/properties: 10 invalid format/filter/range/aspect cases before execution; %u color formats expose matching BLIT_SRC/DST, linear sampler support matches the admitted formats\n",supported);
}
/* Two neighboring D32S8 samples with equal magnitudes, opposite signs
 * and opposite facing. Preserve the attachment's padding and failed depth. */
static void
signed_depth_commit(VkSampleCountFlagBits samples)
{
   struct blit_fixture f;
   const VkFormat format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   blit_init_images(&f, format, format, 2, 1, samples, VK_IMAGE_TILING_OPTIMAL);
   struct loonggpu_image *image = loonggpu_image_from_handle(f.image[1]);
   struct loonggpu_image_view view = {.image = image};
   view.vk.format = format;
   view.vk.extent = (VkExtent3D){2, 1, 1};
   struct loonggpu_recorded_draw draw = {
      .depth = &view, .depth_test_enable = true, .depth_compare_op = VK_COMPARE_OP_EQUAL, .stencil_test_enable = true,
      .stencil_front = {.op = {.compare = VK_COMPARE_OP_ALWAYS, .pass = VK_STENCIL_OP_REPLACE},
                        .write_mask = 0x0f, .reference = 0x0b},
      .stencil_back = {.op = {.compare = VK_COMPARE_OP_ALWAYS, .depth_fail = VK_STENCIL_OP_ZERO},
                       .write_mask = 0xf0},
   };
   struct loonggpu_device_memory *memory = loonggpu_device_memory_from_handle(f.memory[0]);
   struct loonggpu_vk_bo candidate = {.map = memory->map, .bo = memory->bo, .size = memory->vk.size};
   struct loonggpu_vk_bo *scratch = &candidate;
   uint32_t stored[] = {fui(3.0f), 0xabcdef72, fui(-3.0f), 0x12345689};
   const uint32_t raster[] = {fui(-3.0f), 0xabcdef73, fui(3.0f), 0x12345688};
   uint8_t *attachment = device_bytes[1] + image->offset;
   memcpy(attachment, stored, sizeof(stored));
   memcpy(device_bytes[0], raster, sizeof(raster));
   /* The same two addressed samples are adjacent pixels at 1x and
    * different slots of the first pixel at 4x. The other slots retain
    * identical stencil tags, so they must fail the coverage test. */
   if (samples == VK_SAMPLE_COUNT_4_BIT)
      memcpy(device_bytes[0] + sizeof(raster), attachment + sizeof(stored), sizeof(stored));
   const VkRect2D area = {.extent = {samples == VK_SAMPLE_COUNT_4_BIT ? 1u : 2u, 1}};
   uint8_t pass[2] = {0xff, 0xff};
   /* EQUAL must reject -3 against +3 and accept -3 against -3. */
   memcpy(device_bytes[0] + 2 * sizeof(uint32_t), &stored[2], sizeof(stored[2]));
   assert(loonggpu_signed_depth_mask(f.runtime.device, &draw, scratch, area, pass) == VK_SUCCESS);
   if (samples == VK_SAMPLE_COUNT_4_BIT)
      assert(pass[0] == 2);
   else
      assert(pass[0] == 0 && pass[1] == 1);

   draw.depth_compare_op = VK_COMPARE_OP_LESS;
   memcpy(attachment, stored, sizeof(stored));
   memcpy(device_bytes[0], raster, sizeof(raster));
   assert(loonggpu_signed_depth_mask(f.runtime.device, &draw, scratch, area, pass) == VK_SUCCESS);
   assert(pass[0] == 1 && pass[1] == (samples == VK_SAMPLE_COUNT_4_BIT ? 0xff : 0));
   assert(loonggpu_stage_depth_attachment(f.runtime.device, &draw, &view, &scratch, area, pass) == VK_SUCCESS);
   const uint32_t expected[] = {fui(-3.0f), 0xabcdef7b, fui(-3.0f), 0x12345609};
   assert(!memcmp(attachment, expected, sizeof(expected)));
   assert(attachment[sizeof(expected)] == 0x5a);
   /* On a second occurrence the capture starts one below the reference.
    * A front pass followed by another hit increments zero to one. A back
    * pass complements the reference. A first hit alone reaches the
    * reference without selecting anything. */
   uint64_t passed = 0;
   expected_access[0] = DMA_BUF_SYNC_WRITE;
   expected_access[1] = DMA_BUF_SYNC_READ;
   draw.outline_occurrence = 2;
   draw.signed_depth_samples = &passed;
   memcpy(attachment, stored, sizeof(stored));
   assert(loonggpu_stage_depth_attachment(f.runtime.device, &draw, &view, &scratch, area, NULL) == VK_SUCCESS);
   expected_access[0] = DMA_BUF_SYNC_READ;
   expected_access[1] = DMA_BUF_SYNC_RW;
   assert(device_bytes[0][4] == LOONGGPU_OUTLINE_STENCIL_REF - 1);
   assert(device_bytes[0][12] == LOONGGPU_OUTLINE_STENCIL_REF - 1);
   memcpy(device_bytes[0], raster, sizeof(raster));
   device_bytes[0][4] = 1;
   device_bytes[0][12] = UINT8_MAX ^ LOONGGPU_OUTLINE_STENCIL_REF;
   if (samples == VK_SAMPLE_COUNT_4_BIT)
      device_bytes[0][20] = LOONGGPU_OUTLINE_STENCIL_REF;
   assert(loonggpu_signed_depth_mask(f.runtime.device, &draw, scratch, area, pass) == VK_SUCCESS);
   assert(passed == 1 && pass[0] == 1);
   assert(loonggpu_stage_depth_attachment(f.runtime.device, &draw, &view, &scratch, area, pass) == VK_SUCCESS);
   assert(!memcmp(attachment, expected, sizeof(expected)));
   assert(attachment[sizeof(expected)] == 0x5a);
   /* The private linear record carries the primary alpha before alpha-to-one.
    * At each half-integer coverage count, only odd physical slots round up. */
   VkDeviceMemory records_memory;
   assert(allocate(&f.runtime, 4096, 1, LOONGGPU_EXTERNAL_MEMORY_FD_TYPES, 0, -1,
                   NULL, &records_memory) == VK_SUCCESS);
   int fd;
   assert(export_memory(&f.runtime, records_memory, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                        &fd) == VK_SUCCESS);
   close(fd);
   struct loonggpu_device_memory *records = loonggpu_device_memory_from_handle(records_memory);
   struct loonggpu_vk_bo output = {.map = records->map, .bo = records->bo, .size = records->vk.size};
   struct loonggpu_pipeline pipeline = {.storage_depth_export = true, .fs_binary.info.writes_depth = true};
   draw.pipeline = &pipeline;
   draw.outline_export = &output;
   expected_access[0] = DMA_BUF_SYNC_RW;
   expected_access[2] = DMA_BUF_SYNC_READ;
   unsigned n = samples == VK_SAMPLE_COUNT_4_BIT ? 4 : 2;
   for (unsigned i = 0; i < n; i++) {
      const struct lco_outline_depth_record record = {
         .depth_bits = fui(-3.0f),
         .coverage_alpha = samples == VK_SAMPLE_COUNT_4_BIT ? (i + 0.5f) / 4 :
                           (i ? nextafterf(0.5f, 1.0f) : 0.5f),
      };
      memcpy(device_bytes[2] + i * sizeof(record), &record, sizeof(record));
      uint32_t initial[] = {fui(3.0f), 0xabcdef72};
      uint32_t captured[] = {fui(4.0f), 0};
      memcpy(attachment + i * 8, initial, sizeof(initial));
      memcpy(device_bytes[0] + i * 8, captured, sizeof(captured));
   }
   passed = 0;
   assert(loonggpu_signed_depth_mask(f.runtime.device, &draw, scratch, area, pass) == VK_SUCCESS);
   assert(passed == n / 2);
   if (samples == VK_SAMPLE_COUNT_4_BIT)
      assert(pass[0] == 0xa);
   else
      assert(pass[0] == 0 && pass[1] == 1);
   expected_access[0] = DMA_BUF_SYNC_READ;
   assert(loonggpu_stage_depth_attachment(f.runtime.device, &draw, &view, &scratch, area, pass) == VK_SUCCESS);
   for (unsigned i = 0; i < n; i++) {
      const uint32_t result[] = {fui((i & 1) ? -3.0f : 3.0f), (i & 1) ? 0xabcdef7b : 0xabcdef72};
      assert(!memcmp(attachment + i * 8, result, sizeof(result)));
   }
   /* Bounds use the stored sample, precede stencil, and remain enabled
    * when the ordinary depth comparison is off. Include both endpoints. */
   draw.outline_export = NULL;
   draw.outline_occurrence = 0;
   draw.depth_test_enable = false;
   draw.depth_compare_op = VK_COMPARE_OP_NEVER;
   draw.depth_bounds_test_enable = true;
   draw.depth_bounds_min = -3.0f;
   draw.depth_bounds_max = -2.0f;
   const float bounds_values[] = {-3.0f, -2.0f, nextafterf(-2.0f, 0.0f), NAN};
   for (unsigned i = 0; i < n; i++) {
      const uint32_t initial[] = {fui(bounds_values[i]), 0xabcdef72};
      const uint32_t captured[] = {fui(1.0f), 0xabcdef73};
      memcpy(attachment + i * 8, initial, sizeof(initial));
      memcpy(device_bytes[0] + i * 8, captured, sizeof(captured));
   }
   passed = 0;
   assert(loonggpu_signed_depth_mask(f.runtime.device, &draw, scratch, area, pass) == VK_SUCCESS);
   assert(passed == 2);
   if (samples == VK_SAMPLE_COUNT_4_BIT)
      assert(pass[0] == 3);
   else
      assert(pass[0] == 1 && pass[1] == 1);
   for (unsigned i = 0; i < n; i++)
      assert(attachment[8 * i + 4] == (i < 2 ? 0x7b : 0x72));
   loonggpu_FreeMemory(f.dev, records_memory, NULL);
   blit_finish(&f);
}

int main(void)
{
   alarm(60);setbuf(stdout,NULL);
   signed_depth_commit(VK_SAMPLE_COUNT_1_BIT);
   signed_depth_commit(VK_SAMPLE_COUNT_4_BIT);
   transform_matrix();conversion_cases();integers_and_specials();boundaries_and_secondary();rejection_and_properties();
   copy_msaa_stencil_aspect(VK_FORMAT_D32_SFLOAT_S8_UINT, 8, 4);
   copy_msaa_stencil_aspect(VK_FORMAT_D16_UNORM_S8_UINT, 4, 0);
   copy_msaa_stencil_aspect(VK_FORMAT_S8_UINT, 4, 0);
   return 0;
}
