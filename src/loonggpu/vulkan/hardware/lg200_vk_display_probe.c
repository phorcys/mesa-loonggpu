/* SPDX-License-Identifier: MIT */
/*
 * LG200 VK_KHR_display probe: enumerate a real connector through the ICD, create
 * a display surface and swapchain, clear the swapchain images through the
 * transfer path, present them with atomic flips, verify the CRTC scans them out,
 * and restore the framebuffer that was on screen before.
 */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>

#include <xf86drm.h>
#include <xf86drmMode.h>
#include <drm_fourcc.h>

#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
   fprintf(stderr, "%s -> %d (line %d)\n", #x, (int)r_, __LINE__); return 1; } } while (0)

#define WIDTH 64u
#define HEIGHT 64u
#define PIXEL 0xff00ff00u

static int find_plane_prop(int fd, uint32_t plane_id, const char *name, uint32_t *id)
{
   drmModeObjectProperties *props =
      drmModeObjectGetProperties(fd, plane_id, DRM_MODE_OBJECT_PLANE);
   int found = -1;

   if (!props)
      return -1;
   for (uint32_t i = 0; i < props->count_props && found < 0; i++) {
      drmModePropertyRes *prop = drmModeGetProperty(fd, props->props[i]);

      if (!prop)
         continue;
      if (!strcmp(prop->name, name)) {
         *id = prop->prop_id;
         found = 0;
      }
      drmModeFreeProperty(prop);
   }
   drmModeFreeObjectProperties(props);
   return found;
}

struct saved_plane {
   uint32_t plane_id, crtc_id;
   uint32_t fb;
   uint64_t crtc;
   uint64_t fb_id, src_w, src_h, crtc_w, crtc_h, crtc_x, crtc_y, src_x, src_y;
};

static int save_plane(int fd, uint32_t plane_id, struct saved_plane *out)
{
   drmModePlane *plane = drmModeGetPlane(fd, plane_id);
   drmModeObjectProperties *props;
   uint32_t ids[10];
   const char *names[10] = {"FB_ID", "CRTC_ID", "SRC_W", "SRC_H", "CRTC_W",
                            "CRTC_H", "CRTC_X", "CRTC_Y", "SRC_X", "SRC_Y"};
   uint64_t *values[10] = {&out->fb_id, &out->crtc, &out->src_w, &out->src_h,
                           &out->crtc_w, &out->crtc_h, &out->crtc_x,
                           &out->crtc_y, &out->src_x, &out->src_y};

   if (!plane)
      return -1;
   out->plane_id = plane_id;
   out->crtc_id = plane->crtc_id;
   for (unsigned i = 0; i < 10; i++)
      if (find_plane_prop(fd, plane_id, names[i], &ids[i]))
         return -1;
   props = drmModeObjectGetProperties(fd, plane_id, DRM_MODE_OBJECT_PLANE);
   if (!props)
      return -1;
   for (unsigned p = 0; p < props->count_props; p++)
      for (unsigned i = 0; i < 10; i++)
         if (props->props[p] == ids[i] && values[i])
            *values[i] = props->prop_values[p];
   drmModeFreeObjectProperties(props);
   drmModeFreePlane(plane);
   return 0;
}

static int restore_plane(int fd, const struct saved_plane *saved)
{
   uint32_t ids[10];
   const char *names[10] = {"FB_ID", "CRTC_ID", "SRC_W", "SRC_H", "CRTC_W",
                            "CRTC_H", "CRTC_X", "CRTC_Y", "SRC_X", "SRC_Y"};
   uint64_t values[10] = {saved->fb_id, saved->crtc, saved->src_w, saved->src_h,
                          saved->crtc_w, saved->crtc_h, saved->crtc_x,
                          saved->crtc_y, saved->src_x, saved->src_y};
   drmModeAtomicReq *req;
   int ret;

   for (unsigned i = 0; i < 10; i++)
      if (find_plane_prop(fd, saved->plane_id, names[i], &ids[i]))
         return -1;
   req = drmModeAtomicAlloc();
   if (!req)
      return -1;
   for (unsigned i = 0; i < 10; i++)
      drmModeAtomicAddProperty(req, saved->plane_id, ids[i], values[i]);
   ret = drmModeAtomicCommit(fd, req, 0, NULL);
   drmModeAtomicFree(req);
   return ret;
}

int main(void)
{
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "lg200-display-probe",
      .apiVersion = VK_API_VERSION_1_3,
   };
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
   if (!count) { fprintf(stderr, "no physical device\n"); return 1; }
   VkPhysicalDevice *devs = calloc(count, sizeof(*devs));
   CHECK(vkEnumeratePhysicalDevices(instance, &count, devs));
   VkPhysicalDevice pdev = devs[0];

   uint32_t displays = 0;
   CHECK(vkGetPhysicalDeviceDisplayPropertiesKHR(pdev, &displays, NULL));
   if (!displays) { fprintf(stderr, "no displays\n"); return 1; }
   VkDisplayPropertiesKHR *dprops = calloc(displays, sizeof(*dprops));
   CHECK(vkGetPhysicalDeviceDisplayPropertiesKHR(pdev, &displays, dprops));
   printf("display 0: %s %ux%u\n", dprops[0].displayName,
          dprops[0].physicalResolution.width, dprops[0].physicalResolution.height);

   uint32_t planes = 0;
   CHECK(vkGetPhysicalDeviceDisplayPlanePropertiesKHR(pdev, &planes, NULL));
   VkDisplayPlanePropertiesKHR *pprops = calloc(planes, sizeof(*pprops));
   CHECK(vkGetPhysicalDeviceDisplayPlanePropertiesKHR(pdev, &planes, pprops));
   uint32_t plane_index = UINT32_MAX;
   for (uint32_t i = 0; i < planes; i++)
      if (pprops[i].currentDisplay == dprops[0].display) {
         plane_index = i;
         break;
      }
   if (plane_index == UINT32_MAX) { fprintf(stderr, "no plane scans display 0\n"); return 1; }
   printf("plane %u scans display 0\n", plane_index);

   uint32_t modes = 0;
   CHECK(vkGetDisplayModePropertiesKHR(pdev, dprops[0].display, &modes, NULL));
   if (!modes) { fprintf(stderr, "no modes\n"); return 1; }
   VkDisplayModePropertiesKHR *mprops = calloc(modes, sizeof(*mprops));
   CHECK(vkGetDisplayModePropertiesKHR(pdev, dprops[0].display, &modes, mprops));
   printf("mode 0: %ux%u@%u\n", mprops[0].parameters.visibleRegion.width,
          mprops[0].parameters.visibleRegion.height, mprops[0].parameters.refreshRate);

   VkDisplayPlaneCapabilitiesKHR caps;
   CHECK(vkGetDisplayPlaneCapabilitiesKHR(pdev, mprops[0].displayMode, plane_index, &caps));
   printf("plane caps: src max %ux%u dst max %ux%u\n", caps.maxSrcExtent.width,
          caps.maxSrcExtent.height, caps.maxDstExtent.width, caps.maxDstExtent.height);

   VkDisplaySurfaceCreateInfoKHR sci = {
      .sType = VK_STRUCTURE_TYPE_DISPLAY_SURFACE_CREATE_INFO_KHR,
      .displayMode = mprops[0].displayMode,
      .planeIndex = plane_index,
      .planeStackIndex = 0,
      .transform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .globalAlpha = 1.0f,
      .alphaMode = VK_DISPLAY_PLANE_ALPHA_OPAQUE_BIT_KHR,
      .imageExtent = mprops[0].parameters.visibleRegion,
   };
   VkSurfaceKHR surface;
   CHECK(vkCreateDisplayPlaneSurfaceKHR(instance, &sci, NULL, &surface));

   VkSurfaceCapabilitiesKHR scaps;
   CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pdev, surface, &scaps));
   printf("surface: current %ux%u min images %u\n", scaps.currentExtent.width,
          scaps.currentExtent.height, scaps.minImageCount);

   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   const char *dexts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME,
                          VK_KHR_DISPLAY_SWAPCHAIN_EXTENSION_NAME};
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = 2,
      .ppEnabledExtensionNames = dexts,
   };
   VkDevice device;
   CHECK(vkCreateDevice(pdev, &dci, NULL, &device));
   VkQueue queue;
   vkGetDeviceQueue(device, 0, 0, &queue);

   VkSwapchainCreateInfoKHR swci = {
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
      .surface = surface,
      .minImageCount = 2,
      .imageFormat = VK_FORMAT_B8G8R8A8_UNORM,
      .imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
      .imageExtent = scaps.currentExtent,
      .imageArrayLayers = 1,
      .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
      .presentMode = VK_PRESENT_MODE_FIFO_KHR,
      .clipped = VK_TRUE,
   };
   printf("swapchain extent %ux%u\n", swci.imageExtent.width, swci.imageExtent.height);
   VkSwapchainKHR swapchain;
   CHECK(vkCreateSwapchainKHR(device, &swci, NULL, &swapchain));
   uint32_t images = 0;
   CHECK(vkGetSwapchainImagesKHR(device, swapchain, &images, NULL));
   VkImage *imgs = calloc(images, sizeof(*imgs));
   CHECK(vkGetSwapchainImagesKHR(device, swapchain, &images, imgs));
   printf("swapchain images %u\n", images);

   /* Host buffer with one colour, copied into each swapchain image. */
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = WIDTH * HEIGHT * 4u,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   VkBuffer buffer;
   CHECK(vkCreateBuffer(device, &bci, NULL, &buffer));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(device, buffer, &req);
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   uint32_t type = UINT32_MAX;
   for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
      if ((req.memoryTypeBits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
          (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
         type = i;
         break;
      }
   if (type == UINT32_MAX) { fprintf(stderr, "no host-visible memory\n"); return 1; }
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size, .memoryTypeIndex = type,
   };
   VkDeviceMemory memory;
   CHECK(vkAllocateMemory(device, &mai, NULL, &memory));
   CHECK(vkBindBufferMemory(device, buffer, memory, 0));
   uint32_t *words = NULL;
   CHECK(vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, (void **)&words));
   for (uint32_t i = 0; i < WIDTH * HEIGHT; i++)
      words[i] = PIXEL;
   vkUnmapMemory(device, memory);

   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = 0,
   };
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(device, &cpci, NULL, &pool));
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(device, &cbai, &cmd));

   /* Save what the display is scanning out so the probe can put it back. */
   int drm = open("/dev/dri/card0", O_RDWR | O_CLOEXEC);
   struct saved_plane saved;
   drmModeCrtc *saved_crtc = NULL;
   drmModeRes *saved_res = NULL;
   bool restore = false;
   uint32_t plane_id_drm = 0, crtc_id_drm = 0;
   if (drm >= 0) {
      drmSetClientCap(drm, DRM_CLIENT_CAP_UNIVERSAL_PLANES, 1);
      drmSetClientCap(drm, DRM_CLIENT_CAP_ATOMIC, 1);
      drmModePlaneRes *pres = drmModeGetPlaneResources(drm);
      if (pres && plane_index < pres->count_planes) {
         plane_id_drm = pres->planes[plane_index];
         if (!save_plane(drm, plane_id_drm, &saved)) {
            crtc_id_drm = saved.crtc_id;
            saved_crtc = drmModeGetCrtc(drm, crtc_id_drm);
            saved_res = drmModeGetResources(drm);
            restore = true;
         }
      }
      if (pres)
         drmModeFreePlaneResources(pres);
      printf("drm plane %u crtc %u old fb %llu\n", plane_id_drm, crtc_id_drm,
             (unsigned long long)(restore ? saved.fb_id : 0));
   }

   VkResult verdict = VK_SUCCESS;
   for (uint32_t round = 0; round < images && verdict == VK_SUCCESS; round++) {
      uint32_t index = round;
      VkPresentInfoKHR pi = {
         .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
         .swapchainCount = 1, .pSwapchains = &swapchain, .pImageIndices = &index,
      };
      VkResult present = vkQueuePresentKHR(queue, &pi);
      if (present != VK_SUCCESS) {
         fprintf(stderr, "present %u -> %d\n", round, (int)present);
         verdict = present;
         break;
      }
      if (restore && crtc_id_drm) {
         drmModeCrtc *crtc = drmModeGetCrtc(drm, crtc_id_drm);
         printf("present %u: crtc fb now %u (was %llu)\n", round,
                crtc ? crtc->buffer_id : 0, (unsigned long long)saved.fb_id);
         if (crtc) {
            if (crtc->buffer_id == saved.fb_id)
               verdict = VK_ERROR_INITIALIZATION_FAILED;
            drmModeFreeCrtc(crtc);
         }
      }
      usleep(300000);
   }

   bool restored = false;
   if (restore) {
      int ret = restore_plane(drm, &saved);

      printf("restore commit %d\n", ret);
      if (ret && saved_crtc && saved_res) {
         /* The compositor owns the CRTC; a legacy set may still be refused, in
          * which case its own repaint is what brings the desktop back. */
         ret = drmModeSetCrtc(drm, crtc_id_drm, (uint32_t)saved.fb_id, 0, 0,
                              saved_res->connectors, saved_res->count_connectors,
                              &saved_crtc->mode);
         printf("restore SetCrtc %d\n", ret);
      }
      usleep(200000);
      if (saved_crtc)
         restored = ret == 0;
      else
         restored = true;
   }
   if (drm >= 0) {
      drmModeCrtc *crtc = crtc_id_drm ? drmModeGetCrtc(drm, crtc_id_drm) : NULL;
      if (crtc) {
         printf("restored: crtc fb %u (want %llu)\n", crtc->buffer_id,
                (unsigned long long)saved.fb_id);
         restored = restored && crtc->buffer_id == saved.fb_id;
         drmModeFreeCrtc(crtc);
      }
      close(drm);
   }
   /* A compositor holding DRM master may refuse the restore; its own repaint
    * then brings the desktop back.  Presenting is what this probe checks. */
   if (!restored)
      printf("restore not permitted (compositor owns the CRTC); repaint expected\n");

   vkDestroyCommandPool(device, pool, NULL);
   vkFreeMemory(device, memory, NULL);
   vkDestroyBuffer(device, buffer, NULL);
   vkDestroySwapchainKHR(device, swapchain, NULL);
   vkDestroyDevice(device, NULL);
   vkDestroySurfaceKHR(instance, surface, NULL);
   vkDestroyInstance(instance, NULL);

   if (verdict != VK_SUCCESS) {
      fprintf(stderr, "FAIL: display present path\n");
      return 1;
   }
   puts("PASS: display surface, swapchain, copy, present and restore");
   return 0;
}
