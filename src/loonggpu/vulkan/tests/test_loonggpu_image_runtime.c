/* SPDX-License-Identifier: MIT */
/* Runtime image/view metadata, recorded ranges and actual command execution.
 * DRM/exporter completion is modeled. Synthetic mip/layer metadata exercises
 * range math only; public multi-mip/layer support and GPU caches remain open. */
#define LOONGGPU_TEST_IMAGE_RUNTIME
#include "test_loonggpu_command_sync.c"
#include <drm_fourcc.h>

static VkImageCreateInfo image_info(VkFormat format)
{
   return (VkImageCreateInfo){.sType=VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType=VK_IMAGE_TYPE_2D,.format=format,.extent={4,2,1},.mipLevels=1,.arrayLayers=1,
      .samples=VK_SAMPLE_COUNT_1_BIT,.tiling=VK_IMAGE_TILING_LINEAR,
      .usage=VK_IMAGE_USAGE_TRANSFER_SRC_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_SAMPLED_BIT};
}
static VkImageViewCreateInfo view_info(VkImage image,VkFormat format,VkImageAspectFlags aspect)
{
   return (VkImageViewCreateInfo){.sType=VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image=image,.viewType=VK_IMAGE_VIEW_TYPE_2D,.format=format,
      .subresourceRange={aspect,0,VK_REMAINING_MIP_LEVELS,0,VK_REMAINING_ARRAY_LAYERS}};
}
static void runtime_metadata(void)
{
   unsigned before=fd_count();struct dispatch_fixture f;dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;
   const VkFormat formats[]={VK_FORMAT_R8G8B8A8_UNORM,VK_FORMAT_B8G8R8A8_SRGB,
      VK_FORMAT_D32_SFLOAT,VK_FORMAT_D24_UNORM_S8_UINT,VK_FORMAT_D32_SFLOAT_S8_UINT};
   for (unsigned i=0;i<ARRAY_SIZE(formats);i++) {
      VkImageCreateInfo ci=image_info(formats[i]);
      VkExternalMemoryImageCreateInfo ex={.sType=VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
         .handleTypes=i < 2 ? LOONGGPU_EXTERNAL_MEMORY_FD_TYPES : VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};ci.pNext=&ex;
      VkImage image;assert(loonggpu_CreateImage(d->dev,&ci,NULL,&image)==VK_SUCCESS);
      struct loonggpu_image *im=loonggpu_image_from_handle(image);
      assert(vk_image_from_handle(image)==&im->vk && im->vk.base.device==&d->runtime.device->vk);
      assert(im->vk.image_type==VK_IMAGE_TYPE_2D && im->vk.format==ci.format);
      assert(im->vk.extent.width==4 && im->vk.extent.height==2 && im->vk.extent.depth==1);
      assert(im->vk.mip_levels==1 && im->vk.array_layers==1 && im->vk.samples==VK_SAMPLE_COUNT_1_BIT);
      assert(im->vk.usage==ci.usage && im->vk.tiling==ci.tiling && im->vk.external_handle_types==ex.handleTypes);
      VkImageAspectFlags aspects=i<2?VK_IMAGE_ASPECT_COLOR_BIT:VK_IMAGE_ASPECT_DEPTH_BIT;
      if (i>2) aspects|=VK_IMAGE_ASPECT_STENCIL_BIT;
      assert(im->vk.aspects==aspects);
      VkImageViewCreateInfo vi=view_info(image,ci.format,i<2?VK_IMAGE_ASPECT_COLOR_BIT:VK_IMAGE_ASPECT_DEPTH_BIT);
      VkImageViewUsageCreateInfo usage={.sType=VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,.usage=VK_IMAGE_USAGE_SAMPLED_BIT};
      vi.pNext=&usage;VkImageView view;
      assert(loonggpu_CreateImageView(d->dev,&vi,NULL,&view)==VK_SUCCESS);
      struct loonggpu_image_view *v=loonggpu_image_view_from_handle(view);
      assert(vk_image_view_from_handle(view)==&v->vk && v->vk.image==&im->vk && v->image==im);
      assert(v->vk.aspects==vi.subresourceRange.aspectMask && v->vk.format==ci.format && v->vk.usage==usage.usage);
      assert(!v->vk.base_mip_level && v->vk.level_count==1 && !v->vk.base_array_layer && v->vk.layer_count==1);
      assert(v->vk.swizzle.r==VK_COMPONENT_SWIZZLE_R && v->vk.swizzle.g==VK_COMPONENT_SWIZZLE_G &&
             v->vk.swizzle.b==VK_COMPONENT_SWIZZLE_B && v->vk.swizzle.a==VK_COMPONENT_SWIZZLE_A);
      assert(v->vk.extent.width==4 && v->vk.extent.height==2);
      VkSubresourceLayout layout;VkImageSubresource sub={vi.subresourceRange.aspectMask,0,0};
      loonggpu_GetImageSubresourceLayout(d->dev,image,&sub,&layout);
      VkDeviceImageSubresourceInfo query={.sType=VK_STRUCTURE_TYPE_DEVICE_IMAGE_SUBRESOURCE_INFO,
         .pCreateInfo=&ci,.pSubresource=&(VkImageSubresource2){.sType=VK_STRUCTURE_TYPE_IMAGE_SUBRESOURCE_2,.imageSubresource=sub}};
      VkSubresourceLayout2 device_layout={.sType=VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2};
      loonggpu_GetDeviceImageSubresourceLayout(d->dev,&query,&device_layout);
      /* A depth image lives in the hardware's tile-2 image-data class: the
       * pitch is the next power of two of the width with a 64-texel floor and
       * the row count is padded to the 4-row tile height, so its single
       * subresource is level_bytes, not row_pitch * height.  This 4x2 image
       * therefore reports rowPitch 256 (64 tiles x 4 bytes) and size 1024 for
       * the 4-byte Z carriers, 512/2048 for the 8-byte combined format; the
       * colour images keep their dense rows. */
      const bool depth_tile=i>=2;
      const uint64_t expected_pitch=depth_tile?(i==4?512:256):im->row_pitch;
      const uint64_t expected_size=depth_tile?(i==4?2048:1024):im->row_pitch*2;
      assert(layout.rowPitch==expected_pitch && layout.size==expected_size);
      assert(!memcmp(&layout,&device_layout.subresourceLayout,sizeof(layout)));
      loonggpu_DestroyImageView(d->dev,view,NULL);loonggpu_DestroyImage(d->dev,image,NULL);
   }
   dispatch_finish(&f,before);
   puts("PASS runtime metadata: color/depth/stencil aspects, shared handle bases, usage narrowing, resolved view bounds/swizzle, external types and object/device layout agreement");
}
static void allocator_and_rejection(void)
{
   unsigned before=fd_count();struct dispatch_fixture f;dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;
   struct storage_allocator a={.lock=PTHREAD_MUTEX_INITIALIZER,.parent=d->runtime.device->vk.alloc};
   VkAllocationCallbacks alloc=storage_callbacks(&a);
   /* Default allocations must use device scope, not instance callbacks. */
   d->runtime.device->vk.alloc=alloc;
   VkImageCreateInfo ci=image_info(VK_FORMAT_R8G8B8A8_UNORM);VkImage image=(VkImage)(uintptr_t)0x1234;
   a.fail_at=a.calls+1;assert(loonggpu_CreateImage(d->dev,&ci,NULL,&image)==VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(image==(VkImage)(uintptr_t)0x1234 && !a.count);a.fail_at=0;
   assert(loonggpu_CreateImage(d->dev,&ci,NULL,&image)==VK_SUCCESS && a.count==1);
   VkImageViewCreateInfo vi=view_info(image,ci.format,VK_IMAGE_ASPECT_COLOR_BIT);VkImageView view=(VkImageView)(uintptr_t)0x5678;
   a.fail_at=a.calls+1;assert(loonggpu_CreateImageView(d->dev,&vi,NULL,&view)==VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(view==(VkImageView)(uintptr_t)0x5678 && a.count==1);a.fail_at=0;
   assert(loonggpu_CreateImageView(d->dev,&vi,NULL,&view)==VK_SUCCESS && a.count==2);
   loonggpu_DestroyImageView(d->dev,view,NULL);loonggpu_DestroyImage(d->dev,image,NULL);assert(!a.count);
   d->runtime.device->vk.alloc=a.parent;
   assert(loonggpu_CreateImage(d->dev,&ci,&alloc,&image)==VK_SUCCESS && a.count==1);
   vi.image=image;assert(loonggpu_CreateImageView(d->dev,&vi,&alloc,&view)==VK_SUCCESS && a.count==2);
   loonggpu_DestroyImageView(d->dev,view,&alloc);
   for (unsigned i=0;i<7;i++) {
      VkImageViewCreateInfo bad=vi;
      VkImageViewUsageCreateInfo usage={.sType=VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,.usage=VK_IMAGE_USAGE_STORAGE_BIT};
      if (i==0) bad.subresourceRange.baseMipLevel=UINT32_MAX;
      if (i==1) bad.subresourceRange.baseArrayLayer=UINT32_MAX;
      if (i==2) bad.subresourceRange.levelCount=0;
      if (i==3) bad.subresourceRange.layerCount=2;
      if (i==4) bad.subresourceRange.aspectMask=VK_IMAGE_ASPECT_DEPTH_BIT;
      if (i==5) bad.flags=VK_IMAGE_VIEW_CREATE_FRAGMENT_DENSITY_MAP_DYNAMIC_BIT_EXT;
      if (i==6) bad.pNext=&usage;
      unsigned calls=a.calls;view=(VkImageView)(uintptr_t)0x5678;
      assert(loonggpu_CreateImageView(d->dev,&bad,&alloc,&view)==VK_ERROR_INITIALIZATION_FAILED);
      assert(view==(VkImageView)(uintptr_t)0x5678 && a.count==1 && calls==a.calls);
   }
   loonggpu_DestroyImage(d->dev,image,&alloc);assert(!a.count);
   for (unsigned mode=0;mode<4;mode++) {
      VkImageCreateInfo bad=ci;
      VkImageCreateFlags2CreateInfoKHR flags={.sType=VK_STRUCTURE_TYPE_IMAGE_CREATE_FLAGS_2_CREATE_INFO_KHR,.flags=UINT64_C(1)<<63};
      VkImageUsageFlags2CreateInfoKHR usage={.sType=VK_STRUCTURE_TYPE_IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR,.usage=UINT64_C(1)<<63};
      if (mode==0) bad.pNext=&flags;
      if (mode==1) bad.pNext=&usage;
      if (mode==2) bad.mipLevels=2;
      if (mode==3) bad.arrayLayers=2;
      unsigned calls=a.calls;image=(VkImage)(uintptr_t)0x1234;
      assert(loonggpu_CreateImage(d->dev,&bad,&alloc,&image)==VK_ERROR_INITIALIZATION_FAILED);
      assert(image==(VkImage)(uintptr_t)0x1234 && a.calls==calls && !a.count);
   }
   pthread_mutex_destroy(&a.lock);dispatch_finish(&f,before);
   puts("PASS image/view ownership: device/default/custom callbacks, OOM untouched outputs, range/usage/flag rejection before allocation and no unsupported mip/layer enablement");
}
static void range_matrix(void)
{
   struct vk_image im={.aspects=VK_IMAGE_ASPECT_DEPTH_BIT|VK_IMAGE_ASPECT_STENCIL_BIT,.mip_levels=5,.array_layers=7};
   const uint32_t counts[]={0,1,2,4,7,VK_REMAINING_ARRAY_LAYERS,UINT32_MAX-1};
   unsigned accepted=0,rejected=0;
   for (unsigned aspect=0;aspect<8;aspect++)
   for (unsigned mip=0;mip<7;mip++)
   for (unsigned layer=0;layer<9;layer++)
   for (unsigned a=0;a<ARRAY_SIZE(counts);a++)
   for (unsigned b=0;b<ARRAY_SIZE(counts);b++) {
      VkImageSubresourceRange in={aspect,mip,counts[a],layer,counts[b]};
      VkImageSubresourceRange out={99,98,97,96,95},untouched=out;
      /* Independent endpoint oracle, including wide arithmetic before bounds.
       * This is metadata math, not public multi-mip image/storage admission. */
      uint64_t end_mip=counts[a]==UINT32_MAX?5:(uint64_t)mip+counts[a];
      uint64_t end_layer=counts[b]==UINT32_MAX?7:(uint64_t)layer+counts[b];
      bool expected=(aspect==2 || aspect==4 || aspect==6) && mip<end_mip && end_mip<=5 &&
                    layer<end_layer && end_layer<=7;
      bool ok=loonggpu_image_resolve_range(&im,&in,&out);assert(ok==expected);
      if (ok) {
         assert(out.aspectMask==aspect && out.baseMipLevel==mip && out.baseArrayLayer==layer);
         assert((uint64_t)out.baseMipLevel+out.levelCount==end_mip && (uint64_t)out.baseArrayLayer+out.layerCount==end_layer);
         accepted++;
      } else {assert(!memcmp(&out,&untouched,sizeof(out)));rejected++;}
   }
   assert(accepted && rejected);
   printf("PASS finite subresource matrix: %u accepted and %u rejected color/depth/stencil/bounds/remaining/overflow metadata ranges\n",accepted,rejected);
}
static VkImageMemoryBarrier2 image_barrier(VkImage image,VkImageLayout old,VkImageLayout next)
{
   return (VkImageMemoryBarrier2){.sType=VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask=VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,.dstStageMask=VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask=VK_ACCESS_2_MEMORY_WRITE_BIT,.dstAccessMask=VK_ACCESS_2_MEMORY_READ_BIT,
      .oldLayout=old,.newLayout=next,.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,.image=image,
      .subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,VK_REMAINING_MIP_LEVELS,0,VK_REMAINING_ARRAY_LAYERS}};
}
static void ordered_image_ranges(void)
{
   unsigned before=fd_count();struct dispatch_fixture f;dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;
   VkImage images[40];VkImageMemoryBarrier2 barriers[40];
   bind_accepted_hook=NULL;
   for (unsigned i=0;i<40;i++) {
      images[i]=cache_image(d->dev,d->color_mem,false);
      barriers[i]=image_barrier(images[i],VK_IMAGE_LAYOUT_UNDEFINED,VK_IMAGE_LAYOUT_GENERAL);
   }
   bind_accepted_hook=complete_bind;
   VkDependencyInfo dep={.sType=VK_STRUCTURE_TYPE_DEPENDENCY_INFO,.imageMemoryBarrierCount=40,.pImageMemoryBarriers=barriers};
   loonggpu_CmdPipelineBarrier2(d->cmd,&dep);
   struct loonggpu_cmd_buffer *p=loonggpu_cmd_buffer_from_handle(d->cmd);
   assert(p->commands->barrier_count==40);
   for (unsigned i=0;i<40;i++) {
      const VkImageMemoryBarrier2 *saved=&p->commands->barriers[i].image;
      assert(saved->image==images[i] && saved->subresourceRange.levelCount==1 && saved->subresourceRange.layerCount==1);
      assert(barriers[i].subresourceRange.levelCount==VK_REMAINING_MIP_LEVELS);
   }
   VkImageMemoryBarrier2 first=image_barrier(d->image,VK_IMAGE_LAYOUT_UNDEFINED,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
   dep.imageMemoryBarrierCount=1;dep.pImageMemoryBarriers=&first;loonggpu_CmdPipelineBarrier2(d->cmd,&dep);
   VkCommandBuffer child=storage_secondary(d);storage_begin(d,child,true);
   first=image_barrier(d->image,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   loonggpu_CmdPipelineBarrier2(child,&dep);
   assert(loonggpu_EndCommandBuffer(child)==VK_SUCCESS);
   loonggpu_CmdExecuteCommands(d->cmd,1,&child);
   struct loonggpu_recorded_command *copy=p->commands_tail;
   assert(copy!=loonggpu_cmd_buffer_from_handle(child)->commands && copy->barriers[0].image.newLayout==VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   storage_draws(d,d->cmd,1,0);
   assert(!p->draw_conflict && loonggpu_EndCommandBuffer(d->cmd)==VK_SUCCESS);
   storage_submit(d);assert(built_count==1);
   assert(copy->barriers[0].image.oldLayout==VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
   for (unsigned i=0;i<40;i++) loonggpu_DestroyImage(d->dev,images[i],NULL);
   dispatch_finish(&f,before);
   puts("PASS ordered image dependencies: 40 distinct bound images, remaining counts normalized without caller mutation, secondary transition followed by actual draw, no stale local layout rejection");
}
static void dependency_range_rejection(void)
{
   unsigned before=fd_count();struct dispatch_fixture f;dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;VkEvent event=sync_event(d);
   for (unsigned mode=0;mode<6;mode++) {
      storage_begin(d,d->cmd,false);
      VkImageMemoryBarrier2 im=image_barrier(d->image,VK_IMAGE_LAYOUT_UNDEFINED,VK_IMAGE_LAYOUT_GENERAL);
      if (mode==0) im.subresourceRange.aspectMask=VK_IMAGE_ASPECT_DEPTH_BIT;
      if (mode==1) im.subresourceRange.levelCount=0;
      if (mode==2) im.subresourceRange.baseMipLevel=UINT32_MAX;
      if (mode==3) im.subresourceRange.baseArrayLayer=1;
      if (mode==4) im.subresourceRange.layerCount=UINT32_MAX-1;
      if (mode==5) im.image=VK_NULL_HANDLE;
      VkDependencyInfo dep={.sType=VK_STRUCTURE_TYPE_DEPENDENCY_INFO,.imageMemoryBarrierCount=1,.pImageMemoryBarriers=&im};
      if (mode&1) loonggpu_CmdSetEvent2(d->cmd,event,&dep);else loonggpu_CmdPipelineBarrier2(d->cmd,&dep);
      assert(loonggpu_EndCommandBuffer(d->cmd)==VK_ERROR_UNKNOWN);
      assert(loonggpu_GetEventStatus(d->dev,event)==VK_EVENT_RESET);
   }
   loonggpu_DestroyEvent(d->dev,event,NULL);dispatch_finish(&f,before);
   puts("PASS dependency range preflight: null image, wrong aspect, zero/overflow/base rejection in barrier and set-event, no execution side effects");
}
static void swapchain_metadata(void)
{
   unsigned before=fd_count();struct dispatch_fixture f;dispatch_init(&f);
   struct draw_fixture *d=&f.base.draw;
   VkHeadlessSurfaceCreateInfoEXT sci={.sType=VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT};VkSurfaceKHR surface;
   VkInstance instance=loonggpu_instance_to_handle(&d->runtime.instance);
   assert(loonggpu_CreateHeadlessSurfaceEXT(instance,&sci,NULL,&surface)==VK_SUCCESS);
   VkPhysicalDeviceSurfaceInfo2KHR surface_info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR,
      .surface = surface,
   };
   VkSurfaceFormat2KHR surface_format = {.sType = VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR};
   uint32_t format_count = 1;
   assert(loonggpu_GetPhysicalDeviceSurfaceFormats2KHR(
             VK_NULL_HANDLE, &surface_info, &format_count, &surface_format) == VK_INCOMPLETE);
   assert(format_count == 1 && surface_format.surfaceFormat.format == VK_FORMAT_B8G8R8A8_UNORM);
   VkSwapchainCreateInfoKHR ci={.sType=VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,.surface=surface,
      .minImageCount=3,.imageFormat=VK_FORMAT_B8G8R8A8_UNORM,.imageColorSpace=VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
      .imageExtent={4,2},.imageArrayLayers=1,.imageUsage=VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT|VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .imageSharingMode=VK_SHARING_MODE_EXCLUSIVE,.preTransform=VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .compositeAlpha=VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,.presentMode=VK_PRESENT_MODE_FIFO_KHR};
   struct storage_allocator a={.lock=PTHREAD_MUTEX_INITIALIZER,.parent=d->runtime.device->vk.alloc};
   VkAllocationCallbacks alloc=storage_callbacks(&a);VkSwapchainKHR swapchain;
   for (unsigned fail=1;fail<=5;fail++) {
      a.fail_at=a.calls+fail;swapchain=(VkSwapchainKHR)(uintptr_t)0x1234;
      assert(loonggpu_CreateSwapchainKHR(d->dev,&ci,&alloc,&swapchain)!=VK_SUCCESS);
      assert(swapchain==(VkSwapchainKHR)(uintptr_t)0x1234 && !a.count);
   }
   a.fail_at=0;assert(loonggpu_CreateSwapchainKHR(d->dev,&ci,&alloc,&swapchain)==VK_SUCCESS && a.count==5);
   uint32_t count=3;VkImage images[3];
   assert(loonggpu_GetSwapchainImagesKHR(d->dev,swapchain,&count,images)==VK_SUCCESS && count==3);
   for (unsigned i=0;i<count;i++) {
      struct loonggpu_image *im=loonggpu_image_from_handle(images[i]);
      assert(im->vk.image_type==VK_IMAGE_TYPE_2D && im->vk.mip_levels==1 && im->vk.array_layers==1);
      assert(im->vk.format==ci.imageFormat && im->vk.aspects==VK_IMAGE_ASPECT_COLOR_BIT && im->vk.usage==ci.imageUsage);
      assert(im->vk.extent.width==4 && im->vk.extent.height==2 && im->owned_bo && im->gpu_va==im->owned_bo->gpu_va);
      VkImageViewCreateInfo vi=view_info(images[i],ci.imageFormat,VK_IMAGE_ASPECT_COLOR_BIT);VkImageView view;
      assert(loonggpu_CreateImageView(d->dev,&vi,&alloc,&view)==VK_SUCCESS);
      struct loonggpu_image_view *v=loonggpu_image_view_from_handle(view);
      assert(v->vk.image==&im->vk && v->vk.level_count==1 && v->vk.layer_count==1);
      loonggpu_DestroyImageView(d->dev,view,&alloc);
   }
   loonggpu_DestroySwapchainKHR(d->dev,swapchain,&alloc);assert(!a.count);
   loonggpu_DestroySurfaceKHR(instance,surface,NULL);pthread_mutex_destroy(&a.lock);
   dispatch_finish(&f,before);
   puts("PASS private headless image construction: runtime metadata and views, all five callback allocation failure positions, partial cleanup and exact ownership");
}
static void image_resource_size(void)
{
   unsigned before = fd_count();
   struct dispatch_fixture f;
   dispatch_init(&f);
   VkDevice device = f.base.draw.dev;

   VkImageCreateInfo create = image_info(VK_FORMAT_R32G32B32A32_UINT);
   create.tiling = VK_IMAGE_TILING_OPTIMAL;
   create.extent = (VkExtent3D){4096, 4096, 1};
   create.arrayLayers = 8;
   VkImage image;
   assert(loonggpu_CreateImage(device, &create, NULL, &image) == VK_SUCCESS);
   VkMemoryRequirements req;
   loonggpu_GetImageMemoryRequirements(device, image, &req);
   assert(req.size == (UINT64_C(1) << 31));
   loonggpu_DestroyImage(device, image, NULL);

   create.arrayLayers++;
   assert(loonggpu_CreateImage(device, &create, NULL, &image) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   create = image_info(VK_FORMAT_R8G8B8A8_UNORM);
   create.imageType = VK_IMAGE_TYPE_1D;
   create.extent = (VkExtent3D){4096, 1, 1};
   create.arrayLayers = 256;
   create.tiling = VK_IMAGE_TILING_OPTIMAL;
   const VkImageSubresource last = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 255};
   for (unsigned renderable = 0; renderable < 2; ++renderable) {
      create.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
         (renderable ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : 0);
      assert(loonggpu_CreateImage(device, &create, NULL, &image) == VK_SUCCESS);
      VkSubresourceLayout layout;
      loonggpu_GetImageSubresourceLayout(device, image, &last, &layout);
      assert(layout.rowPitch == 16384 && layout.arrayPitch == 16384);
      assert(layout.offset == 255 * 16384 && layout.size == 16384);
      loonggpu_GetImageMemoryRequirements(device, image, &req);
      assert(req.size == (256 + 3 * renderable) * 16384);
      VkDeviceImageMemoryRequirements query = {
         .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS, .pCreateInfo = &create,
      };
      VkMemoryRequirements2 queried = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
      loonggpu_GetDeviceImageMemoryRequirements(device, &query, &queried);
      assert(queried.memoryRequirements.size == req.size);
      loonggpu_DestroyImage(device, image, NULL);
   }
   create.format = VK_FORMAT_D32_SFLOAT;
   create.extent.width = 64;
   create.arrayLayers = 4;
   create.mipLevels = 2;
   const VkImageSubresource depth_mip = {VK_IMAGE_ASPECT_DEPTH_BIT, 1, 3};
   const VkImageUsageFlags usages[] = {
      VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
      VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(usages); ++i) {
      create.usage = usages[i];
      assert(loonggpu_CreateImage(device, &create, NULL, &image) == VK_SUCCESS);
      VkSubresourceLayout layout;
      loonggpu_GetImageSubresourceLayout(device, image, &depth_mip, &layout);
      assert(layout.rowPitch == 128);
      assert(layout.size == (i ? 512 : 256));
      assert(layout.arrayPitch == (i ? 1536 : 512));
      assert(layout.offset == 3 * layout.arrayPitch + (i ? 1024 : 256));
      loonggpu_DestroyImage(device, image, NULL);
   }
   dispatch_finish(&f, before);
}

static void
packed_image_layout(void)
{
   unsigned before = fd_count();
   struct dispatch_fixture f;
   dispatch_init(&f);
   VkDevice device = f.base.draw.dev;
   const VkFormat view_format = VK_FORMAT_R16_UINT;
   VkImageFormatListCreateInfo formats = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
      .viewFormatCount = 1,
      .pViewFormats = &view_format,
   };
   VkImageCreateInfo create = image_info(VK_FORMAT_R4G4B4A4_UNORM_PACK16);
   create.pNext = &formats;
   create.tiling = VK_IMAGE_TILING_OPTIMAL;
   create.flags = VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
   create.extent = (VkExtent3D){512, 64, 1};
   create.mipLevels = 2;
   create.arrayLayers = 2;
   create.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

   VkImage image;
   assert(loonggpu_CreateImage(device, &create, NULL, &image) == VK_SUCCESS);
   assert(loonggpu_image_from_handle(image)->packed_color);
   const VkImageSubresource subresource = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 1};
   VkSubresourceLayout layout;
   loonggpu_GetImageSubresourceLayout(device, image, &subresource, &layout);
   assert(layout.rowPitch == 512 && layout.size == 32 * 512);
   const VkDeviceImageSubresourceInfo subresource_query = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_SUBRESOURCE_INFO,
      .pCreateInfo = &create,
      .pSubresource = &(VkImageSubresource2){
         .sType = VK_STRUCTURE_TYPE_IMAGE_SUBRESOURCE_2,
         .imageSubresource = subresource,
      },
   };
   VkSubresourceLayout2 queried_layout = {.sType = VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2};
   loonggpu_GetDeviceImageSubresourceLayout(device, &subresource_query, &queried_layout);
   assert(!memcmp(&queried_layout.subresourceLayout, &layout, sizeof(layout)));

   VkMemoryRequirements requirements;
   loonggpu_GetImageMemoryRequirements(device, image, &requirements);
   const VkDeviceImageMemoryRequirements memory_query = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
      .pCreateInfo = &create,
   };
   VkMemoryRequirements2 queried_requirements = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
   loonggpu_GetDeviceImageMemoryRequirements(device, &memory_query, &queried_requirements);
   assert(queried_requirements.memoryRequirements.size == requirements.size);

   VkImageViewCreateInfo view_create = view_info(image, view_format, VK_IMAGE_ASPECT_COLOR_BIT);
   view_create.subresourceRange.baseMipLevel = 1;
   view_create.subresourceRange.baseArrayLayer = 1;
   VkImageView view;
   assert(loonggpu_CreateImageView(device, &view_create, NULL, &view) == VK_SUCCESS);
   loonggpu_DestroyImageView(device, view, NULL);
   loonggpu_DestroyImage(device, image, NULL);

   formats.pViewFormats = &create.format;
   assert(loonggpu_CreateImage(device, &create, NULL, &image) ==
          VK_ERROR_INITIALIZATION_FAILED);
   dispatch_finish(&f, before);
}

static void
mixed_packed_view_layout(bool rgba4, bool extended)
{
   const unsigned before = fd_count();
   struct dispatch_fixture f;
   dispatch_init(&f);
   VkDevice device = f.base.draw.dev;
   const VkFormat formats[] = {
      rgba4 ? VK_FORMAT_R4G4B4A4_UNORM_PACK16 : VK_FORMAT_R4G4_UNORM_PACK8,
      rgba4 ? VK_FORMAT_R16_UINT : VK_FORMAT_R8_UINT,
      VK_FORMAT_B4G4R4A4_UNORM_PACK16,
      VK_FORMAT_A4R4G4B4_UNORM_PACK16,
      VK_FORMAT_A4B4G4R4_UNORM_PACK16,
   };
   const unsigned format_count = rgba4 ? ARRAY_SIZE(formats) : 2;
   VkImageFormatListCreateInfo list = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
      .viewFormatCount = format_count, .pViewFormats = formats,
   };
   VkImageCreateInfo create = image_info(formats[0]);
   create.pNext = &list;
   create.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
   create.tiling = VK_IMAGE_TILING_OPTIMAL;
   create.extent = (VkExtent3D){15, 11, 1};
   create.mipLevels = create.arrayLayers = 2;
   if (extended) {
      create.flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
      create.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
   }
   for (unsigned i = 0; i < format_count; i++) {
      create.format = formats[i];
      VkImage handle;
      assert(loonggpu_CreateImage(device, &create, NULL, &handle) == VK_SUCCESS);
      struct loonggpu_image *image = loonggpu_image_from_handle(handle);
      struct loonggpu_image *shadow = image->packed_view_shadow;
      assert(shadow && image->packed_color == (i != 1));
      image->gpu_va = 0x100000;
      shadow->gpu_va = image->gpu_va + shadow->offset;
      const VkDeviceImageMemoryRequirements query = {
         .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS, .pCreateInfo = &create,
      };
      VkMemoryRequirements2 queried = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
      loonggpu_GetDeviceImageMemoryRequirements(device, &query, &queried);
      assert(queried.memoryRequirements.size == image->allocation_size);
      const VkImageViewUsageCreateInfo usage = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
         .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      for (unsigned j = 0; j < format_count; j++) {
         VkImageViewCreateInfo info = view_info(handle, formats[j], VK_IMAGE_ASPECT_COLOR_BIT);
         info.pNext = &usage;
         info.subresourceRange.baseMipLevel = info.subresourceRange.baseArrayLayer = 1;
         VkImageView view;
         assert(loonggpu_CreateImageView(device, &info, NULL, &view) == VK_SUCCESS);
         uint32_t words[8];
         struct LG200_IMAGE_DESCRIPTOR descriptor;
         assert(loonggpu_image_pack_descriptor(loonggpu_image_view_from_handle(view), words));
         assert(LG200_IMAGE_DESCRIPTOR_unpack(words, &descriptor));
         const struct loonggpu_image *surface = j == 1 ? image : shadow;
         assert(descriptor.base_address == surface->gpu_va + surface->layer_stride +
                                           surface->levels[1].offset);
         assert(descriptor.width == 7 && descriptor.height == 5);
         const unsigned native = rgba4 ? LG200_IMAGE_DATA_FORMAT_R16 : LG200_IMAGE_DATA_FORMAT_R8;
         assert(descriptor.data_format == (j == 1 ? native : LG200_IMAGE_DATA_FORMAT_RGBA8));
         if (rgba4 && j != 1) {
            /* High-to-low nibbles in memory are X, Y, Z, W in the shadow. */
            const unsigned order[][4] = {
               {0, 1, 2, 3}, {0}, {2, 1, 0, 3}, {1, 2, 3, 0}, {3, 2, 1, 0},
            };
            assert(descriptor.destination_select_x == LG200_DESCRIPTOR_CHANNEL_X + order[j][0]);
            assert(descriptor.destination_select_y == LG200_DESCRIPTOR_CHANNEL_X + order[j][1]);
            assert(descriptor.destination_select_z == LG200_DESCRIPTOR_CHANNEL_X + order[j][2]);
            assert(descriptor.destination_select_w == LG200_DESCRIPTOR_CHANNEL_X + order[j][3]);
         }
         loonggpu_DestroyImageView(device, view, NULL);
      }
      loonggpu_DestroyImage(device, handle, NULL);
   }
   if (!extended) {
      dispatch_finish(&f, before);
      return;
   }
   list.viewFormatCount = 1;
   list.pViewFormats = &formats[1];
   create.format = formats[1];
   VkImage handle;
   assert(loonggpu_CreateImage(device, &create, NULL, &handle) == VK_SUCCESS);
   assert(!loonggpu_image_from_handle(handle)->packed_view_shadow);
   loonggpu_DestroyImage(device, handle, NULL);
   VkPhysicalDeviceImageFormatInfo2 format_info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .pNext = &list, .format = formats[0], .type = create.imageType,
      .tiling = create.tiling, .usage = create.usage, .flags = create.flags,
   };
   VkImageFormatProperties2 properties = {.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2};
   assert(loonggpu_GetPhysicalDeviceImageFormatProperties2(VK_NULL_HANDLE, &format_info, &properties) == VK_SUCCESS);
   list.pViewFormats = formats;
   assert(loonggpu_GetPhysicalDeviceImageFormatProperties2(VK_NULL_HANDLE, &format_info, &properties) ==
          VK_ERROR_FORMAT_NOT_SUPPORTED);
   dispatch_finish(&f, before);
}

static void
block_texel_view_layout(bool renderable)
{
   unsigned before = fd_count();
   struct dispatch_fixture f;
   dispatch_init(&f);
   VkDevice device = f.base.draw.dev;
   const VkFormat formats[] = {
      VK_FORMAT_ASTC_5x4_UNORM_BLOCK, VK_FORMAT_R32G32B32A32_UINT,
   };
   VkImageCreateInfo create = image_info(formats[0]);
   create.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                  VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT |
                  VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
   create.tiling = VK_IMAGE_TILING_OPTIMAL;
   create.extent = (VkExtent3D){67, 51, 1};
   create.mipLevels = create.arrayLayers = 2;
   create.usage |= VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
   if (renderable)
      create.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   create.pNext = &(VkImageFormatListCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
      .viewFormatCount = ARRAY_SIZE(formats), .pViewFormats = formats,
   };
   VkImage handle;
   assert(loonggpu_CreateImage(device, &create, NULL, &handle) == VK_SUCCESS);
   VkMemoryRequirements requirements;
   loonggpu_GetImageMemoryRequirements(device, handle, &requirements);
   const VkDeviceImageMemoryRequirements query = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
      .pCreateInfo = &create,
   };
   VkMemoryRequirements2 queried = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
   loonggpu_GetDeviceImageMemoryRequirements(device, &query, &queried);
   assert(queried.memoryRequirements.size == requirements.size);
   struct loonggpu_image *image = loonggpu_image_from_handle(handle);
   image->gpu_va = 0x100000;
   VkImageViewCreateInfo info = view_info(handle, formats[1], VK_IMAGE_ASPECT_COLOR_BIT);
   info.subresourceRange.baseMipLevel = info.subresourceRange.baseArrayLayer = 1;
   VkImageView view;
   uint32_t words[8];
   struct LG200_IMAGE_DESCRIPTOR descriptor;
   assert(loonggpu_CreateImageView(device, &info, NULL, &view) == VK_SUCCESS);
   assert(loonggpu_image_pack_descriptor(loonggpu_image_view_from_handle(view), words));
   assert(LG200_IMAGE_DESCRIPTOR_unpack(words, &descriptor));
   /* The base level has 14x13 blocks and the mip has 7x7. Renderable levels
    * have a 64-block pitch and 16 and 8 rows respectively. */
   const uint64_t raw_mip_offset = renderable ? 16384 : 3072;
   const uint64_t raw_layer_stride = renderable ? 24576 : 4096;
   assert(requirements.size >= image->compressed_offset + 2 * raw_layer_stride);
   assert(descriptor.base_address == image->gpu_va + image->compressed_offset +
                                     raw_layer_stride + raw_mip_offset);
   assert(descriptor.width == 7 && descriptor.height == 7);
   assert(descriptor.pitch == (renderable ? 64 : 7));
   assert(descriptor.data_format == LG200_IMAGE_DATA_FORMAT_RGBA32);
   loonggpu_DestroyImageView(device, view, NULL);

   info.format = formats[0];
   const VkImageViewUsageCreateInfo sampled = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   info.pNext = &sampled;
   assert(loonggpu_CreateImageView(device, &info, NULL, &view) == VK_SUCCESS);
   assert(loonggpu_image_pack_descriptor(loonggpu_image_view_from_handle(view), words));
   assert(LG200_IMAGE_DESCRIPTOR_unpack(words, &descriptor));
   assert(descriptor.base_address == image->gpu_va + image->layer_stride + image->levels[1].offset);
   assert(descriptor.width == 33 && descriptor.height == 25);
   loonggpu_DestroyImageView(device, view, NULL);

   info.format = formats[1];
   info.pNext = NULL;
   info.subresourceRange.baseMipLevel = 0;
   assert(loonggpu_CreateImageView(device, &info, NULL, &view) == VK_ERROR_FORMAT_NOT_SUPPORTED);
   loonggpu_DestroyImage(device, handle, NULL);
   dispatch_finish(&f, before);
}

static void
modifier_plane_layout(void)
{
   unsigned before = fd_count();
   struct dispatch_fixture f;
   dispatch_init(&f);
   VkDevice device = f.base.draw.dev;
   VkImageCreateInfo create = image_info(VK_FORMAT_B8G8R8A8_UNORM);
   create.extent.width = 800;
   const uint64_t modifier = DRM_FORMAT_MOD_LINEAR;
   VkImageDrmFormatModifierListCreateInfoEXT modifiers = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
      .drmFormatModifierCount = 1,
      .pDrmFormatModifiers = &modifier,
   };
   VkImage linear, exported;
   assert(loonggpu_CreateImage(device, &create, NULL, &linear) == VK_SUCCESS);
   create.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
   create.pNext = &modifiers;
   assert(loonggpu_CreateImage(device, &create, NULL, &exported) == VK_SUCCESS);
   VkImageSubresource subresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT};
   VkSubresourceLayout expected, actual;
   loonggpu_GetImageSubresourceLayout(device, linear, &subresource, &expected);
   subresource.aspectMask = VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT;
   loonggpu_GetImageSubresourceLayout(device, exported, &subresource, &actual);
   assert(actual.rowPitch >= 800 * 4 && actual.rowPitch == expected.rowPitch);
   assert(actual.offset == expected.offset && actual.size == expected.size);
   loonggpu_DestroyImage(device, exported, NULL);
   loonggpu_DestroyImage(device, linear, NULL);
   dispatch_finish(&f, before);
}

int main(void)
{
   alarm(60);setbuf(stdout,NULL);
   runtime_metadata();allocator_and_rejection();range_matrix();ordered_image_ranges();dependency_range_rejection();swapchain_metadata();
   image_resource_size();
   modifier_plane_layout();
   packed_image_layout();
   mixed_packed_view_layout(false, true);
   mixed_packed_view_layout(true, true);
   mixed_packed_view_layout(true, false);
   block_texel_view_layout(false);
   block_texel_view_layout(true);
   return 0;
}
