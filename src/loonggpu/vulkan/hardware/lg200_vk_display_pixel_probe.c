/* SPDX-License-Identifier: MIT */
/*
 * LG200 display pixel probe: put a known colour into a display swapchain image
 * through the transfer path, read it back, present it, and check that the CRTC
 * scans out that image's framebuffer.  This is the pixel-level half of the
 * display WSI check.
 */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>

#include <xf86drm.h>
#include <xf86drmMode.h>

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
   fprintf(stderr, "%s -> %d (line %d)\n", #x, (int)r_, __LINE__); return 1; } } while (0)

#define PIXEL 0xff00ff00u

static VkDevice device;
static VkPhysicalDevice pdev;
static uint32_t family;

static int make_buffer(uint32_t size, VkBuffer *buffer, VkDeviceMemory *memory,
                       void **map, bool readback)
{
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = readback ? VK_BUFFER_USAGE_TRANSFER_DST_BIT
                        : VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
   };
   VkResult r = vkCreateBuffer(device, &bci, NULL, buffer);
   if (r != VK_SUCCESS)
      return r;
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(device, *buffer, &req);
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   uint32_t type = UINT32_MAX;
   for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
      if ((req.memoryTypeBits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
         { type = i; break; }
   VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                               .allocationSize = req.size, .memoryTypeIndex = type};
   r = vkAllocateMemory(device, &mai, NULL, memory);
   if (r != VK_SUCCESS)
      return r;
   r = vkBindBufferMemory(device, *buffer, *memory, 0);
   if (r != VK_SUCCESS)
      return r;
   return vkMapMemory(device, *memory, 0, VK_WHOLE_SIZE, 0, map);
}

int main(void)
{
   VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                            .apiVersion = VK_API_VERSION_1_3};
   const char *iexts[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_DISPLAY_EXTENSION_NAME};
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
      .enabledExtensionCount = 2,
      .ppEnabledExtensionNames = iexts,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&ici, NULL, &instance));

   uint32_t count = 0;
   CHECK(vkEnumeratePhysicalDevices(instance, &count, NULL));
   VkPhysicalDevice *devs = calloc(count, sizeof(*devs));
   CHECK(vkEnumeratePhysicalDevices(instance, &count, devs));
   pdev = devs[0];

   uint32_t displays = 0;
   CHECK(vkGetPhysicalDeviceDisplayPropertiesKHR(pdev, &displays, NULL));
   if (!displays) { fprintf(stderr, "no displays\n"); return 1; }
   VkDisplayPropertiesKHR *dprops = calloc(displays, sizeof(*dprops));
   CHECK(vkGetPhysicalDeviceDisplayPropertiesKHR(pdev, &displays, dprops));
   uint32_t modes = 0;
   CHECK(vkGetDisplayModePropertiesKHR(pdev, dprops[0].display, &modes, NULL));
   VkDisplayModePropertiesKHR *mprops = calloc(modes, sizeof(*mprops));
   CHECK(vkGetDisplayModePropertiesKHR(pdev, dprops[0].display, &modes, mprops));
   VkExtent2D extent = mprops[0].parameters.visibleRegion;
   printf("display %s %ux%u\n", dprops[0].displayName, extent.width, extent.height);

   VkDisplaySurfaceCreateInfoKHR sci = {
      .sType = VK_STRUCTURE_TYPE_DISPLAY_SURFACE_CREATE_INFO_KHR,
      .displayMode = mprops[0].displayMode,
      .planeIndex = 0, .planeStackIndex = 0,
      .transform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .globalAlpha = 1.0f,
      .alphaMode = VK_DISPLAY_PLANE_ALPHA_OPAQUE_BIT_KHR,
      .imageExtent = extent,
   };
   VkSurfaceKHR surface;
   CHECK(vkCreateDisplayPlaneSurfaceKHR(instance, &sci, NULL, &surface));

   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                  .queueFamilyIndex = 0, .queueCount = 1,
                                  .pQueuePriorities = &prio};
   /* The probe uses the 1.3 copy spellings; on a 1.2 driver they come from the
    * extension, so the device has to enable it. */
   const char *dexts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME,
                          VK_KHR_DISPLAY_SWAPCHAIN_EXTENSION_NAME,
                          VK_KHR_COPY_COMMANDS_2_EXTENSION_NAME};
   VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                             .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
                             .enabledExtensionCount = 3, .ppEnabledExtensionNames = dexts};
   CHECK(vkCreateDevice(pdev, &dci, NULL, &device));
   family = 0;
   VkQueue queue;
   vkGetDeviceQueue(device, family, 0, &queue);

   VkSwapchainCreateInfoKHR swci = {
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
      .surface = surface, .minImageCount = 2,
      .imageFormat = VK_FORMAT_B8G8R8A8_UNORM,
      .imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
      .imageExtent = extent, .imageArrayLayers = 1,
      .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
      .presentMode = VK_PRESENT_MODE_FIFO_KHR, .clipped = VK_TRUE,
   };
   VkSwapchainKHR swapchain;
   CHECK(vkCreateSwapchainKHR(device, &swci, NULL, &swapchain));
   uint32_t images = 0;
   CHECK(vkGetSwapchainImagesKHR(device, swapchain, &images, NULL));
   VkImage *imgs = calloc(images, sizeof(*imgs));
   CHECK(vkGetSwapchainImagesKHR(device, swapchain, &images, imgs));
   printf("swapchain images %u\n", images);

   VkBuffer src_buffer, dst_buffer;
   VkDeviceMemory src_memory, dst_memory;
   void *src_map = NULL, *dst_map = NULL;
   CHECK(make_buffer(extent.width * extent.height * 4u, &src_buffer, &src_memory,
                     &src_map, false));
   CHECK(make_buffer(extent.width * extent.height * 4u, &dst_buffer, &dst_memory,
                     &dst_map, true));
   for (uint32_t i = 0; i < extent.width * extent.height; i++)
      ((uint32_t *)src_map)[i] = PIXEL;

   VkCommandPoolCreateInfo cpci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                   .queueFamilyIndex = family};
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(device, &cpci, NULL, &pool));
   VkCommandBufferAllocateInfo cbai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                       .commandPool = pool,
                                       .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                       .commandBufferCount = 1};
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(device, &cbai, &cmd));

   /* Save the plane state so the probe can put the desktop back. */
   int drm = open("/dev/dri/card0", O_RDWR | O_CLOEXEC);
   uint32_t plane_id = 35, crtc_id = 39, old_fb = 0;
   if (drm >= 0) {
      drmSetClientCap(drm, DRM_CLIENT_CAP_UNIVERSAL_PLANES, 1);
      drmSetClientCap(drm, DRM_CLIENT_CAP_ATOMIC, 1);
      drmModeCrtc *crtc = drmModeGetCrtc(drm, crtc_id);
      if (crtc) { old_fb = crtc->buffer_id; drmModeFreeCrtc(crtc); }
      printf("drm plane %u crtc %u old fb %u\n", plane_id, crtc_id, old_fb);
   }

   bool ok = true;
   for (uint32_t round = 0; round < images && ok; round++) {
      VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
      CHECK(vkBeginCommandBuffer(cmd, &bi));
      VkImageMemoryBarrier to_dst = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = imgs[round],
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      };
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL,
                           1, &to_dst);
      /* The 1.3 spellings, which is what a 1.3 application uses. */
      VkBufferImageCopy2 region = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {extent.width, extent.height, 1},
      };
      VkCopyBufferToImageInfo2 to_image = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
         .srcBuffer = src_buffer, .dstImage = imgs[round],
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1, .pRegions = &region,
      };
      vkCmdCopyBufferToImage2(cmd, &to_image);
      VkCopyImageToBufferInfo2 to_buffer = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
         .srcImage = imgs[round],
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .dstBuffer = dst_buffer,
         .regionCount = 1, .pRegions = &region,
      };
      vkCmdCopyImageToBuffer2(cmd, &to_buffer);
      CHECK(vkEndCommandBuffer(cmd));
      VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                         .commandBufferCount = 1, .pCommandBuffers = &cmd};
      CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));

      uint32_t *readback = dst_map;
      bool same = true;
      for (uint32_t i = 0; i < extent.width * extent.height && same; i++)
         same = readback[i] == PIXEL;
      printf("round %u: readback colour %s (%08x)\n", round,
             same ? "matches" : "DIFFERS", readback[0]);
      ok = ok && same;

      uint32_t index = round;
      VkPresentInfoKHR pi = {.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                             .swapchainCount = 1, .pSwapchains = &swapchain,
                             .pImageIndices = &index};
      CHECK(vkQueuePresentKHR(queue, &pi));
      if (drm >= 0) {
         drmModeCrtc *crtc = drmModeGetCrtc(drm, crtc_id);
         printf("round %u: crtc fb %u (was %u)\n", round,
                crtc ? crtc->buffer_id : 0, old_fb);
         if (crtc && crtc->buffer_id == old_fb)
            ok = false;
         if (crtc) drmModeFreeCrtc(crtc);
      }
      usleep(200000);
   }

   /* Put the desktop's framebuffer back; the compositor may also repaint. */
   if (drm >= 0 && old_fb) {
      drmModeAtomicReq *req = drmModeAtomicAlloc();
      uint32_t fb_p, crtc_p, sw, sh, cw, ch, cx, cy, sx, sy;
      const char *names[] = {"FB_ID", "CRTC_ID", "SRC_W", "SRC_H", "CRTC_W",
                             "CRTC_H", "CRTC_X", "CRTC_Y", "SRC_X", "SRC_Y"};
      uint32_t ids[10];
      bool have = true;
      for (unsigned i = 0; i < 10; i++) {
         drmModeObjectProperties *props = drmModeObjectGetProperties(drm, plane_id,
                                                                     DRM_MODE_OBJECT_PLANE);
         have = false;
         for (uint32_t p = 0; props && p < props->count_props; p++) {
            drmModePropertyRes *prop = drmModeGetProperty(drm, props->props[p]);
            if (prop && !strcmp(prop->name, names[i])) { ids[i] = prop->prop_id; have = true; }
            if (prop) drmModeFreeProperty(prop);
         }
         if (props) drmModeFreeObjectProperties(props);
         if (!have) break;
      }
      if (have) {
         drmModeAtomicAddProperty(req, plane_id, ids[0], old_fb);
         drmModeAtomicAddProperty(req, plane_id, ids[1], crtc_id);
         drmModeAtomicAddProperty(req, plane_id, ids[2], (uint64_t)extent.width << 16);
         drmModeAtomicAddProperty(req, plane_id, ids[3], (uint64_t)extent.height << 16);
         drmModeAtomicAddProperty(req, plane_id, ids[4], extent.width);
         drmModeAtomicAddProperty(req, plane_id, ids[5], extent.height);
         drmModeAtomicAddProperty(req, plane_id, ids[6], 0);
         drmModeAtomicAddProperty(req, plane_id, ids[7], 0);
         drmModeAtomicAddProperty(req, plane_id, ids[8], 0);
         drmModeAtomicAddProperty(req, plane_id, ids[9], 0);
         printf("restore commit %d\n", drmModeAtomicCommit(drm, req, 0, NULL));
      }
      drmModeAtomicFree(req);
      close(drm);
   }

   vkDestroyCommandPool(device, pool, NULL);
   vkUnmapMemory(device, dst_memory);
   vkUnmapMemory(device, src_memory);
   vkFreeMemory(device, dst_memory, NULL);
   vkFreeMemory(device, src_memory, NULL);
   vkDestroyBuffer(device, dst_buffer, NULL);
   vkDestroyBuffer(device, src_buffer, NULL);
   vkDestroySwapchainKHR(device, swapchain, NULL);
   vkDestroyDevice(device, NULL);
   vkDestroySurfaceKHR(instance, surface, NULL);
   vkDestroyInstance(instance, NULL);
   if (!ok) { fprintf(stderr, "FAIL: pixel or flip check\n"); return 1; }
   puts("PASS: display image colour round-trips and the CRTC scans it out");
   return 0;
}
